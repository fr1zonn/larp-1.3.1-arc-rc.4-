//! Intel XeSS frame generation (XeSS-FG) and Intel's low latency mode
//! (XeLL), through Intel's own libraries (`libxess_fg.dll`, `libxell.dll`,
//! XeSS SDK 3.0.2): the fifth generator of [`crate::dlssfg`]
//! ([`crate::dlssfg::Generator::Xess`]), named with `LARP_FRAME_GENERATOR=xess`
//! or the layer's menu; never the default.
//!
//! XeSS-FG does not generate into pictures of ours as FSR's does: it owns
//! the swap chain (Intel's proxy, `xefgSwapChainD3D12InitFromSwapChainDesc`),
//! generates at each of our presents on our graphics queue, and paces what
//! it shows itself (on an Intel card, the driver does). So with it chosen
//! [`crate::dlssfg`] generates nothing; the host presents as it always did,
//! on the proxy, and around each present:
//!
//! - [`before_present`] tags the frame's depth and motion vectors (the
//!   copies [`crate::dlssfg`] takes at the title's upscaler dispatch, valid
//!   until the next present) and its constants (the title's camera, the
//!   same Streamline gets), sets how many frames are generated (the layer's
//!   setting, within what the card says) and the present's id;
//! - [`after_present`] reads what it showed.
//!
//! The proxy is made once frames are asked of it and the first frame with
//! inputs was submitted, since its flags (inverted depth, jittered or
//! output-size motion vectors) are given when it is made: the host's swap
//! chain is then made again through Intel's library ([`wants_swap_chain`],
//! [`make_swap_chain`]). It stays for the run; with no frames asked it only
//! passes the title's frames through (`xefgSwapChainSetEnabled(0)`).
//!
//! Intel's library compiles its shaders in each of three calls (the context,
//! its pipelines, the proxy), some 15 s each while the driver's cache has
//! none of them, whether asked to wait or not. The title ends itself when
//! its submitting thread stands that long, so a thread of our own goes
//! through all three first, on a hidden window ([`rehearse`]), from the
//! first present that frames are asked at; the proxy for the title's window
//! is made once it is done, out of the driver's cache.
//!
//! XeSS-FG needs XeLL: its markers and sleep stand where Reflex's do
//! ([`crate::reflex`], which uses XeLL in place of NVAPI while XeSS
//! generates), and the present's id is the frame's XeLL number.
//!
//! The libraries are in the folder `xess` beside `larp.exe`, or in
//! `LARP_XESS_PATH`, as for XeSS Super Resolution ([`crate::xess`]). Nothing
//! of Intel's is part of this program: they are loaded at run time.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3};
use windows::core::Interface;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

// The libraries' structures (`xefg_swapchain.h`, `xefg_swapchain_d3d12.h`,
// `xell.h`; packed to 8, which is `repr(C)`'s layout for these).

/// `xefg_swapchain_d3d12_init_params_t`.
#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: i32,
}

/// `xefg_swapchain_d3d12_resource_data_t`.
#[repr(C)]
struct ResourceData {
    kind: i32,
    validity: i32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

/// `xefg_swapchain_frame_constant_data_t`.
#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

/// `xefg_swapchain_properties_t`.
#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

/// `xefg_swapchain_present_status_t`.
#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

/// `xefg_swapchain_version_t` and `xell_version_t`.
#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

/// `xell_sleep_params_t`: the shortest frame in microseconds, then
/// low latency (bit 0) and boost (bit 1).
#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    modes: u32,
}

const _: () = assert!(
    size_of::<InitParams>() == 72
        && size_of::<ResourceData>() == 40
        && size_of::<FrameConstants>() == 152
        && size_of::<Properties>() == 40
        && size_of::<PresentStatus>() == 12
        && size_of::<SleepParams>() == 8
);

const SUCCESS: i32 = 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const USE_MAX_SUPPORTED: u32 = u32::MAX;
const RES_DEPTH: i32 = 1;
const RES_MOTION_VECTOR: i32 = 2;
const VALID_UNTIL_NEXT_PRESENT: i32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// [`crate::dlssfg`]'s input copies, the one Intel's guide asks for.
const INPUT_STATE: i32 = 0x40;
const LOG_DEBUG: i32 = 0;
const LOG_INFO: i32 = 1;
const LOG_WARNING: i32 = 2;

type Handle = *mut c_void;
type LogCallback = unsafe extern "C" fn(*const c_char, i32, *mut c_void);
type XellLogCallback = unsafe extern "C" fn(*const c_char, i32);

/// The functions of the two libraries.
struct Lib {
    fg_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    fg_set_logging: unsafe extern "C" fn(Handle, i32, LogCallback, *mut c_void) -> i32,
    fg_set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    fg_build: unsafe extern "C" fn(Handle, *mut c_void, u8, u32) -> i32,
    fg_init_from_desc: unsafe extern "C" fn(
        Handle,
        HWND,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const InitParams,
    ) -> i32,
    fg_swap_chain_ptr: unsafe extern "C" fn(Handle, *const windows::core::GUID, *mut *mut c_void) -> i32,
    fg_properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    fg_tag: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    fg_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    fg_enable: unsafe extern "C" fn(Handle, u32) -> i32,
    fg_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    fg_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    fg_count: unsafe extern "C" fn(Handle, u32) -> i32,
    fg_destroy: unsafe extern "C" fn(Handle) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_set_logging: unsafe extern "C" fn(Handle, i32, XellLogCallback) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, i32) -> i32,
    /// "XeSS-FG a.b.c, XeLL a.b.c".
    versions: String,
}

static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();

fn folder() -> Result<std::path::PathBuf, String> {
    match std::env::var("LARP_XESS_PATH").ok().filter(|p| !p.trim().is_empty()) {
        Some(folder) => Ok(folder.trim().into()),
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
            Ok(exe.parent().ok_or("the executable has no folder")?.join("xess"))
        }
    }
}

fn module(path: &std::path::Path) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    if !path.is_file() {
        return Err(format!("no {}", path.display()));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide_z();
    // SAFETY: a terminated path; the altered search finds what the library
    // loads from its own folder.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() { Err(format!("{} could not be loaded", path.display())) } else { Ok(module as usize) }
}

trait Wide {
    fn encode_wide_z(&self) -> Vec<u16>;
}

impl Wide for std::ffi::OsStr {
    fn encode_wide_z(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain(std::iter::once(0)).collect()
    }
}

fn export(module: usize, file: &str, name: &CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("{file} has no {}", name.to_string_lossy())),
    }
}

// Each export's type is the one of the field or variable it goes into.
#[allow(clippy::missing_transmute_annotations)]
fn load() -> Result<Lib, String> {
    let folder = folder()?;
    // XeLL first: XeSS-FG's library looks for it.
    let xell = module(&folder.join("libxell.dll"))?;
    let fg = module(&folder.join("libxess_fg.dll"))?;
    macro_rules! f {
        ($module:expr, $file:literal, $name:literal) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<usize, _>(export($module, $file, $name)?) }
        };
    }
    let fg_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, "libxess_fg.dll", c"xefgSwapChainGetVersion");
    let xell_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(xell, "libxell.dll", c"xellGetVersion");
    let said = |get: unsafe extern "C" fn(*mut Version) -> i32| {
        let mut v = Version::default();
        // SAFETY: a structure to fill.
        if unsafe { get(&mut v) } == SUCCESS { format!("{}.{}.{}", v.major, v.minor, v.patch) } else { "?".to_owned() }
    };
    let versions = format!("XeSS-FG {}, XeLL {}", said(fg_version), said(xell_version));
    Ok(Lib {
        fg_create: f!(fg, "libxess_fg.dll", c"xefgSwapChainD3D12CreateContext"),
        fg_set_logging: f!(fg, "libxess_fg.dll", c"xefgSwapChainSetLoggingCallback"),
        fg_set_latency: f!(fg, "libxess_fg.dll", c"xefgSwapChainSetLatencyReduction"),
        fg_build: f!(fg, "libxess_fg.dll", c"xefgSwapChainD3D12BuildPipelines"),
        fg_init_from_desc: f!(fg, "libxess_fg.dll", c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        fg_swap_chain_ptr: f!(fg, "libxess_fg.dll", c"xefgSwapChainD3D12GetSwapChainPtr"),
        fg_properties: f!(fg, "libxess_fg.dll", c"xefgSwapChainGetProperties"),
        fg_tag: f!(fg, "libxess_fg.dll", c"xefgSwapChainD3D12TagFrameResource"),
        fg_constants: f!(fg, "libxess_fg.dll", c"xefgSwapChainTagFrameConstants"),
        fg_enable: f!(fg, "libxess_fg.dll", c"xefgSwapChainSetEnabled"),
        fg_present_id: f!(fg, "libxess_fg.dll", c"xefgSwapChainSetPresentId"),
        fg_status: f!(fg, "libxess_fg.dll", c"xefgSwapChainGetLastPresentStatus"),
        fg_count: f!(fg, "libxess_fg.dll", c"xefgSwapChainSetNumInterpolatedFrames"),
        fg_destroy: f!(fg, "libxess_fg.dll", c"xefgSwapChainDestroy"),
        xell_create: f!(xell, "libxell.dll", c"xellD3D12CreateContext"),
        xell_set_logging: f!(xell, "libxell.dll", c"xellSetLoggingCallback"),
        xell_sleep_mode: f!(xell, "libxell.dll", c"xellSetSleepMode"),
        xell_sleep: f!(xell, "libxell.dll", c"xellSleep"),
        xell_marker: f!(xell, "libxell.dll", c"xellAddMarkerData"),
        versions,
    })
}

fn lib() -> Result<&'static Lib, String> {
    LIB.get_or_init(|| {
        let loaded = load();
        match &loaded {
            Ok(lib) => tracing::info!("XeSS frame generation: Intel's libraries loaded ({})", lib.versions),
            Err(why) => tracing::info!("XeSS frame generation: not there: {why}"),
        }
        loaded
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The most frames XeSS may generate to one of the title's before the card
/// says its own (at most 3 on Intel's cards, 1 on others), or why it is not
/// there: Intel's two libraries. For [`crate::dlssfg`]'s `prepare`.
pub(crate) fn available() -> Result<u32, String> {
    lib().map(|_| 3)
}

/// The frames XeSS generates to each of the title's on this card, once its
/// swap chain was made (0 before).
static MOST: AtomicU32 = AtomicU32::new(0);

// XeLL.

unsafe extern "C" fn xell_log(message: *const c_char, level: i32) {
    // SAFETY: a terminated message for the call.
    let text = if message.is_null() { String::new() } else { unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned() };
    match level {
        LOG_DEBUG | LOG_INFO => tracing::debug!("XeLL: {text}"),
        LOG_WARNING => tracing::warn!("XeLL: {text}"),
        _ => tracing::error!("XeLL: {text}"),
    }
}

/// The XeLL context on the host device, made the first time it is asked.
static XELL: OnceLock<Option<usize>> = OnceLock::new();

fn xell() -> Option<Handle> {
    let made = XELL.get_or_init(|| {
        let lib = lib().ok()?;
        let host = crate::host::host()?;
        let mut context: Handle = std::ptr::null_mut();
        // SAFETY: the host device and an out handle.
        let code = unsafe { (lib.xell_create)(host.device.as_raw(), &mut context) };
        if code != SUCCESS || context.is_null() {
            tracing::warn!(code, "XeLL: no context on this device; XeSS frame generation stays off");
            return None;
        }
        // SAFETY: a live context and a callback that lives for the run.
        unsafe { (lib.xell_set_logging)(context, LOG_WARNING, xell_log) };
        tracing::info!("XeLL: context made (Intel's low latency mode, which XeSS frame generation needs)");
        Some(context as usize)
    });
    made.map(|c| c as Handle)
}

/// Whether Intel's low latency mode stands in for Reflex
/// ([`crate::reflex`]): where XeSS can be the generator (an Intel card, or
/// XeSS named) and its libraries are there. Then the mode is on exactly
/// while XeSS is asked to generate.
pub(crate) fn takes_latency() -> bool {
    static NAMED: OnceLock<bool> = OnceLock::new();
    let named = *NAMED.get_or_init(|| {
        std::env::var("LARP_FRAME_GENERATOR").is_ok_and(|v| v.trim().eq_ignore_ascii_case("xess"))
    });
    (crate::host::is_intel() || named) && LIB.get().is_some_and(Result::is_ok)
}

/// The XeLL context for [`crate::reflex`], made now if it was not.
pub(crate) fn xell_for_reflex() -> Option<usize> {
    xell().map(|c| c as usize)
}

/// `xellSetSleepMode`: low latency on or off, with boost or not.
pub(crate) fn xell_set_mode(context: usize, on: bool, boost: bool) -> i32 {
    let Ok(lib) = lib() else { return -1 };
    let params = SleepParams { minimum_interval_us: 0, modes: u32::from(on) | u32::from(on && boost) << 1 };
    // SAFETY: a live context and filled parameters.
    unsafe { (lib.xell_sleep_mode)(context as Handle, &params) }
}

/// `xellSleep` before the game tick of frame `frame`.
pub(crate) fn xell_sleep(context: usize, frame: u64) -> i32 {
    let Ok(lib) = lib() else { return -1 };
    // SAFETY: a live context.
    unsafe { (lib.xell_sleep)(context as Handle, frame as u32) }
}

/// `xellAddMarkerData` of `kind` (Reflex's numbering, which is XeLL's).
pub(crate) fn xell_marker(context: usize, frame: u64, kind: u32) -> i32 {
    let Ok(lib) = lib() else { return -1 };
    // SAFETY: a live context.
    unsafe { (lib.xell_marker)(context as Handle, frame as u32, kind as i32) }
}

// XeSS-FG.

unsafe extern "C" fn fg_log(message: *const c_char, level: i32, _: *mut c_void) {
    // SAFETY: a terminated message for the call.
    let text = if message.is_null() { String::new() } else { unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned() };
    match level {
        LOG_DEBUG | LOG_INFO => tracing::debug!("XeSS-FG: {text}"),
        LOG_WARNING => tracing::warn!("XeSS-FG: {text}"),
        _ => tracing::error!("XeSS-FG: {text}"),
    }
}

/// A frame's constants, from [`crate::dlssfg`]'s inputs.
pub(crate) struct Constants {
    pub view: [f32; 16],
    pub projection: [f32; 16],
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub reset: bool,
}

#[derive(Default)]
struct State {
    /// The XeSS-FG context (0: none), and whether its proxy is our swap chain.
    context: usize,
    proxied: bool,
    /// The flags [`rehearse`] runs for now, and since when.
    rehearsing: Option<(u32, std::time::Instant)>,
    /// The flags the context (with no proxy yet) is ready for.
    ready: Option<u32>,
    /// Generation on, and the frames generated to each it was set to.
    enabled: bool,
    count: u32,
    /// The input copies tagged last: kept until a later present.
    kept: VecDeque<Box<dyn std::any::Any + Send>>,
    /// The depth and motion vector sizes of the last frame tagged.
    previous: Option<[u32; 2]>,
    /// The generation result last reported.
    result: i32,
}

static STATE: Mutex<State> = Mutex::new(State {
    context: 0,
    proxied: false,
    rehearsing: None,
    ready: None,
    enabled: false,
    count: 0,
    kept: VecDeque::new(),
    previous: None,
    result: 0,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Our swap chain is XeSS-FG's proxy.
static LIVE: AtomicBool = AtomicBool::new(false);
/// The flags the proxy is to be made with, and that one is to be made
/// ([`PENDING`] bit).
static FLAGS: AtomicU32 = AtomicU32::new(0);
const PENDING: u32 = 1 << 31;

// Since the last line.
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
/// Frames shown for each of the title's, as XeSS-FG last said.
static PER: AtomicU32 = AtomicU32::new(1);

/// Our swap chain is XeSS-FG's.
pub(crate) fn live() -> bool {
    LIVE.load(Acquire)
}

/// Whether the host's swap chain is to be made again through XeSS-FG now:
/// frames are asked of it, its proxy is not ours yet, a frame with inputs
/// was submitted (whose flags the proxy is made with), and Intel's shaders
/// are compiled for it ([`compiled`]). The host then lets its swap chain go
/// and calls [`make_swap_chain`]. `desc`: the swap chain it presents on.
pub(crate) fn wants_swap_chain(desc: &DXGI_SWAP_CHAIN_DESC1) -> bool {
    // While the layer's own generation still holds the swap chain (another
    // generator was on), it lets it go at this present first.
    if live() || crate::dlssfg::xess_wanted() == 0 || crate::dlssfg::generated_each() != 0 {
        return false;
    }
    let flags = crate::dlssfg::submitted_flags().map(|(inverted, jittered, at_output)| {
        (if inverted { INIT_INVERTED_DEPTH } else { 0 })
            | (if jittered { INIT_JITTERED_MV } else { 0 })
            | (if at_output { INIT_HIGH_RES_MV } else { 0 })
    });
    // (asked before the first inputs too: the shaders compile meanwhile)
    match (compiled(flags, desc), flags) {
        (true, Some(flags)) => {
            FLAGS.store(PENDING | flags, Release);
            true
        }
        _ => false,
    }
}

/// The XeSS-FG context on the host device, joined to XeLL's, or why there
/// is none.
fn context(lib: &Lib) -> Result<Handle, String> {
    let xell = xell().ok_or("no XeLL context")?;
    let host = crate::host::host().ok_or("no host device")?;
    let mut context: Handle = std::ptr::null_mut();
    // SAFETY: the host device and an out handle.
    let code = unsafe { (lib.fg_create)(host.device.as_raw(), &mut context) };
    if code != SUCCESS || context.is_null() {
        return Err(format!("xefgSwapChainD3D12CreateContext: {code} (this card or driver has none)"));
    }
    // SAFETY: a live context; the callback lives for the run.
    unsafe { (lib.fg_set_logging)(context, LOG_WARNING, fg_log, std::ptr::null_mut()) };
    // SAFETY: two live contexts; XeLL's outlives XeSS-FG's (it is never destroyed).
    let code = unsafe { (lib.fg_set_latency)(context, xell) };
    if code != SUCCESS {
        // SAFETY: the context just made, named nowhere else.
        unsafe { (lib.fg_destroy)(context) };
        return Err(format!("xefgSwapChainSetLatencyReduction: {code}"));
    }
    Ok(context)
}

/// What [`rehearse`] came to, until [`compiled`] takes it.
static REHEARSED: Mutex<Option<Result<usize, String>>> = Mutex::new(None);

/// Whether Intel's shaders are compiled for a proxy made with `flags`
/// (`None`: no frame with inputs yet) like `desc`. The first call starts
/// [`rehearse`], for the flags of this title's frames (inverted depth
/// alone); inputs with other flags start it again. Never waits.
fn compiled(flags: Option<u32>, desc: &DXGI_SWAP_CHAIN_DESC1) -> bool {
    let Ok(lib) = lib() else { return false };
    let mut state = state();
    if let Some((of, since)) = state.rehearsing {
        let Some(done) = REHEARSED.lock().unwrap_or_else(|e| e.into_inner()).take() else { return false };
        state.rehearsing = None;
        match done {
            Ok(context) => {
                state.context = context;
                state.ready = Some(of);
                tracing::info!(
                    flags = format_args!("{of:#x}"),
                    took_ms = since.elapsed().as_millis() as u64,
                    "XeSS frame generation: Intel's shaders are compiled"
                );
            }
            Err(why) => {
                drop(state);
                give_up(&why);
                return false;
            }
        }
    }
    if state.ready.is_some() && (flags.is_none() || flags == state.ready) {
        return true;
    }
    if state.context != 0 {
        // SAFETY: a live context with no proxy.
        unsafe { (lib.fg_destroy)(state.context as Handle) };
        *state = State::default();
    }
    let of = flags.unwrap_or(INIT_INVERTED_DEPTH);
    let desc = *desc;
    let started = std::thread::Builder::new().name("larp-xefg-rehearsal".into()).spawn(move || {
        let done = rehearse(of, &desc).map(|context| context as usize);
        *REHEARSED.lock().unwrap_or_else(|e| e.into_inner()) = Some(done);
    });
    if let Err(e) = started {
        drop(state);
        give_up(&format!("no thread for Intel's shaders: {e}"));
        return false;
    }
    state.rehearsing = Some((of, std::time::Instant::now()));
    tracing::info!(
        flags = format_args!("{of:#x}"),
        "XeSS frame generation: Intel's shaders compile in the background; the swap chain is made again once they are ready"
    );
    false
}

/// Goes through all that makes a proxy with `flags` like `desc`, on a hidden
/// window and a queue of its own, so that the driver has every shader of it;
/// then the context for the title's window, its pipelines built.
fn rehearse(flags: u32, desc: &DXGI_SWAP_CHAIN_DESC1) -> Result<Handle, String> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS};
    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_POPUP};

    let lib = lib()?;
    let host = crate::host::host().ok_or("no host device")?;
    let mut steps = Vec::new();
    let mut at = std::time::Instant::now();
    let mut step = |what: &'static str| {
        steps.push((what, at.elapsed().as_millis() as u64));
        at = std::time::Instant::now();
    };
    let build = |context: Handle| {
        // SAFETY: a live context with no proxy, no pipeline library, waiting.
        match unsafe { (lib.fg_build)(context, std::ptr::null_mut(), 1, flags) } {
            SUCCESS => Ok(()),
            code => {
                // SAFETY: the context just made, named nowhere else.
                unsafe { (lib.fg_destroy)(context) };
                Err(format!("xefgSwapChainD3D12BuildPipelines: {code}"))
            }
        }
    };
    let first = context(lib)?;
    step("context");
    build(first)?;
    step("pipelines");
    // SAFETY: a predefined window class; the window is destroyed on this
    // thread, after the proxy on it is gone with its context.
    unsafe {
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            windows::core::w!("STATIC"),
            windows::core::w!("larp XeSS-FG"),
            WS_POPUP,
            0,
            0,
            desc.Width as i32,
            desc.Height as i32,
            None,
            None,
            None,
            None,
        );
        let made = hwnd.clone().map_err(|e| e.to_string()).and_then(|hwnd| {
            let factory: IDXGIFactory2 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| e.to_string())?;
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let params = init_params(flags);
            match (lib.fg_init_from_desc)(first, hwnd, desc, std::ptr::null(), queue.as_raw(), factory.as_raw(), &params) {
                SUCCESS => Ok(()),
                code => Err(format!("xefgSwapChainD3D12InitFromSwapChainDesc: {code}")),
            }
        });
        step("proxy");
        (lib.fg_destroy)(first);
        if let Ok(hwnd) = hwnd {
            let _ = DestroyWindow(hwnd);
        }
        // Without it the title's own proxy may take long; it can be tried.
        if let Err(why) = made {
            tracing::warn!("XeSS frame generation: the proxy on a hidden window failed: {why}");
        }
    }
    let context = context(lib)?;
    build(context)?;
    step("context and pipelines again");
    tracing::debug!(?steps, "XeSS frame generation: milliseconds of each step in the background");
    Ok(context)
}

fn init_params(flags: u32) -> InitParams {
    InitParams {
        application_swap_chain: std::ptr::null_mut(),
        init_flags: flags,
        max_interpolated_frames: USE_MAX_SUPPORTED,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
        // The interface is interpolated with the picture (Intel's default
        // and recommendation): the title's interface is in what we present.
        ui_mode: 0,
    }
}

fn give_up(why: &str) {
    FLAGS.store(0, Release);
    crate::dlssfg::give_up_xess(why);
}

/// The proxy swap chain for `hwnd`, made by XeSS-FG for `desc` on `queue`
/// (ours: it generates there) through `factory`, where [`wants_swap_chain`]
/// asked for one; `None` where it did not, or where XeSS-FG failed (it is
/// then given up for the run, and the host makes its own as always).
pub(crate) fn make_swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let flags = FLAGS.swap(0, AcqRel);
    if flags & PENDING == 0 {
        return None;
    }
    let flags = flags & !PENDING;
    let lib = lib().ok()?;
    let mut state = state();
    // (made, and its shaders compiled, by [`compiled`] before a swap chain was asked for)
    if state.context == 0 {
        return None;
    }
    let context = state.context as Handle;
    let params = init_params(flags);
    let started = std::time::Instant::now();
    // SAFETY: a live context, the title's window (with no swap chain of
    // ours now), a filled description, our queue and factory.
    let code = unsafe {
        (lib.fg_init_from_desc)(context, hwnd, desc, std::ptr::null(), queue.as_raw(), factory.as_raw(), &params)
    };
    if code != SUCCESS {
        give_up(&format!("xefgSwapChainD3D12InitFromSwapChainDesc: {code}"));
        return None;
    }
    let mut raw = std::ptr::null_mut();
    // SAFETY: a live context; the proxy comes back with a reference of ours.
    let code = unsafe { (lib.fg_swap_chain_ptr)(context, &IDXGISwapChain3::IID, &mut raw) };
    if code != SUCCESS || raw.is_null() {
        give_up(&format!("xefgSwapChainD3D12GetSwapChainPtr: {code}"));
        return None;
    }
    // SAFETY: the reference the call added.
    let proxy = unsafe { IDXGISwapChain3::from_raw(raw) };
    let mut properties = Properties::default();
    // SAFETY: a live context and a structure to fill.
    let most = if unsafe { (lib.fg_properties)(context, &mut properties) } == SUCCESS {
        properties.max_supported_interpolations.max(1)
    } else {
        1
    };
    MOST.store(most, Relaxed);
    state.proxied = true;
    state.ready = None;
    state.enabled = false;
    state.count = 0;
    state.previous = None;
    LIVE.store(true, Release);
    tracing::info!(
        flags = format_args!("{flags:#x}"),
        most,
        took_ms = started.elapsed().as_millis() as u64,
        "XeSS frame generation: our swap chain is XeSS-FG's proxy; at most {most} generated to each frame ({}x)",
        most + 1
    );
    Some(proxy)
}

/// The host let its swap chain go (its window was destroyed): XeSS-FG's
/// context goes with it (the proxy is released), and a new one is made for
/// the next swap chain.
pub(crate) fn swap_chain_dropped() {
    if !LIVE.swap(false, AcqRel) {
        return;
    }
    let Ok(lib) = lib() else { return };
    let mut state = state();
    if state.context != 0 {
        // SAFETY: the context, which no reference of ours to its proxy names now.
        let code = unsafe { (lib.fg_destroy)(state.context as Handle) };
        tracing::info!(code, "XeSS frame generation: its swap chain was let go with the window");
    }
    *state = State::default();
    PER.store(1, Relaxed);
}

/// Before the present of frame `frame` (its XeLL number; 0: XeLL is not on
/// yet): the frame's tags and constants, the count and the switch as the
/// layer's setting asks, and the present's id. Only on XeSS-FG's swap
/// chain ([`live`]).
pub(crate) fn before_present(frame: u64) {
    if !live() {
        return;
    }
    let Ok(lib) = lib() else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let wanted = crate::dlssfg::xess_wanted();
    let mut state = state();
    let context = state.context as Handle;
    let id = frame as u32;
    let inputs = crate::dlssfg::for_streamline(wanted != 0 && frame != 0);
    let mut tagged = false;
    if let Some(f) = inputs {
        if f.render != f.vectors_size {
            once!(
                warn,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                "XeSS frame generation: depth and motion vectors are of different sizes, which XeSS-FG does not take; frames are not generated"
            );
        } else {
            let tag = |kind: i32, resource: &ID3D12Resource| {
                let data = ResourceData {
                    kind,
                    validity: VALID_UNTIL_NEXT_PRESENT,
                    base: [0, 0],
                    size: f.render,
                    resource: resource.as_raw(),
                    incoming_state: INPUT_STATE,
                };
                // SAFETY: a live context and a texture of ours in its state
                // of rest; the list that wrote it was submitted before this
                // present, and it is kept until a later one.
                unsafe { (lib.fg_tag)(context, std::ptr::null_mut(), id, &data) }
            };
            let constants = f.xess_constants(state.previous != Some(f.render));
            let constants = FrameConstants {
                view: constants.view,
                projection: constants.projection,
                jitter: constants.jitter,
                vectors_scale: constants.vectors_scale,
                reset_history: u32::from(constants.reset),
                frame_render_time: 0.0,
            };
            let codes = [
                tag(RES_DEPTH, &f.depth),
                tag(RES_MOTION_VECTOR, &f.vectors),
                // SAFETY: a live context and filled constants.
                unsafe { (lib.fg_constants)(context, id, &constants) },
            ];
            tagged = codes.iter().all(|&c| c == SUCCESS);
            if tagged {
                once!(
                    info,
                    size = ?f.render,
                    camera = f.has_camera(),
                    jitter = ?constants.jitter,
                    vectors_scale = ?constants.vectors_scale,
                    "XeSS frame generation: the first frame with depth, motion vectors and constants tagged"
                );
                state.previous = Some(f.render);
                TAGGED.fetch_add(1, Relaxed);
            } else {
                once!(warn, ?codes, "XeSS frame generation: a frame's tags were refused (depth, motion vectors, constants)");
            }
        }
        state.kept.push_back(f.keep);
        while state.kept.len() > 4 {
            state.kept.pop_front();
        }
    }
    let on = wanted != 0 && tagged;
    if on {
        let count = wanted.min(MOST.load(Relaxed).max(1));
        if count != state.count {
            // SAFETY: a live context.
            let code = unsafe { (lib.fg_count)(context, count) };
            tracing::info!(count, code, "XeSS frame generation: {count} generated to each frame ({}x)", count + 1);
            state.count = count;
        }
    }
    if on != state.enabled {
        // SAFETY: a live context.
        let code = unsafe { (lib.fg_enable)(context, u32::from(on)) };
        if on || wanted == 0 {
            tracing::info!(on, code, "XeSS frame generation switched");
        }
        state.enabled = on && code == SUCCESS;
        if !on {
            state.previous = None;
            PER.store(1, Relaxed);
        }
    }
    if frame != 0 {
        // SAFETY: a live context.
        unsafe { (lib.fg_present_id)(context, id) };
    }
}

/// After the present: what XeSS-FG says it showed.
pub(crate) fn after_present() {
    if !live() {
        return;
    }
    let Ok(lib) = lib() else { return };
    let mut state = state();
    if !state.enabled {
        return;
    }
    let mut status = PresentStatus::default();
    // SAFETY: a live context and a structure to fill.
    if unsafe { (lib.fg_status)(state.context as Handle, &mut status) } != SUCCESS {
        return;
    }
    PER.store(status.frames_presented.max(1), Relaxed);
    SHOWN.fetch_add(u64::from(status.frames_presented), Relaxed);
    if status.frame_gen_result != state.result {
        state.result = status.frame_gen_result;
        if status.frame_gen_result != SUCCESS {
            tracing::warn!(
                result = status.frame_gen_result,
                "XeSS frame generation: a present's result (2 old driver, 3 too few frames, 4 ids apart, 5 no present status, 6 sizes apart; below 0 errors)"
            );
        }
    }
}

/// Frames shown for each of the title's, as XeSS-FG last said (1: none
/// generated).
pub(crate) fn shown_per_frame() -> u32 {
    if live() { PER.load(Relaxed) } else { 1 }
}

/// For the layer's menu: what XeSS frame generation does, while it is the
/// generator asked for.
pub(crate) fn status() -> Option<String> {
    let wanted = crate::dlssfg::xess_wanted();
    if wanted == 0 {
        return None;
    }
    let state = state();
    Some(if state.enabled {
        larp_core::i18n::format("status.fg_xess_active", &[&state.count, &(state.count + 1)])
    } else {
        larp_core::i18n::format("status.fg_next_present", &[&"XeSS"])
    })
}

/// A line for the frame-rate report.
pub(crate) fn line(frames: f64) {
    if !live() {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::info!(
        "  XeSS frame generation: {presents} presents ({:.2} per title frame), {} tagged, {} frames shown by XeSS-FG",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structures_have_the_headers_offsets() {
        assert_eq!(std::mem::offset_of!(InitParams, temp_buffer_heap), 24);
        assert_eq!(std::mem::offset_of!(InitParams, pipeline_library), 56);
        assert_eq!(std::mem::offset_of!(InitParams, ui_mode), 64);
        assert_eq!(std::mem::offset_of!(ResourceData, resource), 24);
        assert_eq!(std::mem::offset_of!(ResourceData, incoming_state), 32);
        assert_eq!(std::mem::offset_of!(FrameConstants, jitter), 128);
        assert_eq!(std::mem::offset_of!(FrameConstants, reset_history), 144);
        assert_eq!(std::mem::offset_of!(Properties, max_supported_interpolations), 32);
    }

    /// On the card, by hand: Intel's libraries through the host's own path
    /// (the frame's XeLL numbers from [`crate::reflex`], the proxy made once
    /// a frame with inputs was submitted, tags, constants, presents), in a
    /// hidden window, with no title. Each present has to be answered without
    /// an error, and once generation settles each shows more than the one
    /// frame given. Needs the two DLLs (`LARP_XESS_PATH`). The driver keeps its
    /// compiled shaders by the executable's name: a copy of the test under a
    /// name not used before shows what a first run does.
    ///
    /// `LARP_XESS_PATH=<folder> cargo test --release -p larp-gpu
    /// xess_frame_generation_on_hardware -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a card and Intel's libraries (LARP_XESS_PATH)"]
    fn xess_frame_generation_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::UI::WindowsAndMessaging::*;

        const OUTPUT: [u32; 2] = [1280, 720];
        const RENDER: [u32; 2] = [848, 480];
        const FRAMES: u32 = 240;
        let count: u32 = std::env::var("XEFG_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);

        println!("{}", lib().expect("Intel's libraries").versions);
        let host = crate::host::host().expect("a host device");
        // SAFETY: a predefined window class; our device, queue and lists, each
        // used as D3D12 asks; the fence waits out every frame.
        unsafe {
            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                windows::core::w!("STATIC"),
                windows::core::w!("larp XeSS-FG test"),
                WS_POPUP,
                0,
                0,
                OUTPUT[0] as i32,
                OUTPUT[1] as i32,
                None,
                None,
                None,
                None,
            )
            .expect("a window");
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue");
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
            list.Close().expect("closed");
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("a heap");
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("a factory");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: OUTPUT[0],
                Height: OUTPUT[1],
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 3,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let mut swap_chain: Option<IDXGISwapChain3> = None;
            let (mut generated, mut errors, mut waited) = (0u32, Vec::new(), 0u64);
            let mut settled = std::time::Instant::now();
            for frame in 0..FRAMES {
                let mut message = MSG::default();
                while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
                    DispatchMessageW(&message);
                }
                if frame == FRAMES / 2 {
                    settled = std::time::Instant::now();
                }
                // The last frames are with generation off: passed through.
                let off = frame >= FRAMES - 30;
                crate::dlssfg::submit_for_xess_test(if off { 0 } else { count }, RENDER, frame as f32 * 0.05);
                if frame == FRAMES * 3 / 4
                    && let Some(swap_chain) = &swap_chain
                {
                    swap_chain
                        .ResizeBuffers(3, 1600, 900, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_CHAIN_FLAG(0))
                        .expect("the proxy's buffers made again for another size");
                }
                crate::reflex::tick_begin();
                crate::reflex::frame_built();
                crate::reflex::tick_end();
                crate::reflex::frame_posted(0);
                crate::reflex::submit_begin();
                let number = crate::reflex::present_begin();
                if swap_chain.is_none() {
                    // The shaders compile behind presents that go on: asking never waits for them.
                    let (asked, mut longest) = (std::time::Instant::now(), std::time::Duration::ZERO);
                    loop {
                        let called = std::time::Instant::now();
                        let wants = wants_swap_chain(&desc);
                        longest = longest.max(called.elapsed());
                        if wants {
                            break;
                        }
                        assert!(crate::dlssfg::xess_wanted() != 0, "given up");
                        assert!(asked.elapsed().as_secs() < 180, "Intel's shaders are not compiled after 180 s");
                        std::thread::sleep(std::time::Duration::from_millis(16));
                    }
                    println!("compiled after {:?}, the longest question {longest:?}", asked.elapsed());
                    assert!(longest.as_millis() < 2000, "asking stood {longest:?}");
                    let made = std::time::Instant::now();
                    swap_chain = Some(make_swap_chain(&factory, &queue, hwnd, &desc).expect("the proxy swap chain"));
                    println!("the proxy made in {:?}", made.elapsed());
                    assert!(made.elapsed().as_millis() < 2000, "the proxy took {:?}", made.elapsed());
                    println!("at most {} generated to each frame", MOST.load(Relaxed));
                }
                let swap_chain = swap_chain.as_ref().unwrap();
                let back: ID3D12Resource =
                    swap_chain.GetBuffer(swap_chain.GetCurrentBackBufferIndex()).expect("a back buffer");
                allocator.Reset().expect("reset");
                list.Reset(&allocator, None).expect("reset");
                let rtv = heap.GetCPUDescriptorHandleForHeapStart();
                host.device.CreateRenderTargetView(&back, None, rtv);
                let to = |before, after| list.ResourceBarrier(&[crate::host::transition(&back, before, after)]);
                to(D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
                list.ClearRenderTargetView(rtv, &[0.1, 0.1, 0.1, 1.0], None);
                let left = (frame * 8 % (OUTPUT[0] - 200)) as i32;
                let bar = windows::Win32::Foundation::RECT { left, top: 200, right: left + 200, bottom: 500 };
                list.ClearRenderTargetView(rtv, &[0.9, 0.5, 0.1, 1.0], Some(&[bar]));
                to(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
                list.Close().expect("closed");
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                drop(back);
                before_present(crate::reflex::presenting());
                let shown = swap_chain.Present(0, DXGI_PRESENT(0));
                assert!(shown.is_ok(), "present {frame}: {shown:?}");
                after_present();
                crate::reflex::present_end(number);
                let status = state().result;
                if status < 0 {
                    errors.push((frame, status));
                }
                if shown_per_frame() > 1 {
                    generated += 1;
                    assert!(!off, "present {frame} showed generated frames with generation off");
                }
                waited += 1;
                queue.Signal(&fence, waited).expect("signal");
                while fence.GetCompletedValue() < waited {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            println!("{:.1} ms a frame over the second half", settled.elapsed().as_secs_f64() * 2e3 / f64::from(FRAMES));
            println!("{generated} of {FRAMES} presents showed generated frames; last {}x; errors {errors:?}", shown_per_frame());
            drop(swap_chain);
            swap_chain_dropped();
            let _ = DestroyWindow(hwnd);
            assert!(errors.is_empty(), "{errors:?}");
            assert!(generated > FRAMES / 2, "generation ran on {generated} of {FRAMES} presents");
            host.device.GetDeviceRemovedReason().expect("the device stands");
        }
    }
}
