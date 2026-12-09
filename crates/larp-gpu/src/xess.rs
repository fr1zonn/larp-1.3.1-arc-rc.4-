//! Intel XeSS Super Resolution in place of the title's FidelityFX upscaler:
//! the fourth answer of [`crate::dlss`] ([`crate::dlss::XESS`]), whose four
//! entry points pass a context made for XeSS here. The title's descriptions
//! are FidelityFX's (`ffx_upscale.h`), so each is translated to XeSS's own
//! (`xess.h`, `xess_d3d12.h`, SDK 3.0.2):
//!
//! - the create description's flags become XeSS's init flags (inverted
//!   depth, jittered or output-size motion vectors, auto exposure, LDR
//!   colour where the title's is not HDR), its largest output size XeSS's
//!   output resolution, and the preset ([`preset`], `LARP_XESS_PRESET`)
//!   XeSS's quality setting;
//! - a dispatch becomes `xessD3D12Execute` on the title's host list where
//!   the dispatch stands: colour, motion vectors, depth and output; the
//!   jitter as given (XeSS and FidelityFX share its convention: pixels,
//!   added to the projection as `+2 jx / w`, `-2 jy / h`); the motion vectors'
//!   scale as XeSS's velocity scale (both take vectors from the current
//!   frame to the previous, in pixels once scaled); the title's
//!   pre-exposure as the exposure multiplier's inverse (XeSS's guide,
//!   "Color").
//!
//! The render size goes by the preset: while XeSS is taken, the part of the
//! output size the title renders at is the preset's ([`scale`]), so the
//! input size stays in the range XeSS takes for it.
//!
//! XeSS asks that its inputs be in `NON_PIXEL_SHADER_RESOURCE` and its
//! output in `UNORDERED_ACCESS`; each resource the title states without
//! that is moved for the execute and back, as FSR's are ([`crate::fsr`]).
//! XeSS binds descriptor heaps of its own on the list: the list's state is
//! set again after it ([`crate::list`] `after_foreign`).
//!
//! The library is `libxess.dll` in the folder `xess` beside `larp.exe`, or
//! in `LARP_XESS_PATH`. Nothing of Intel's is part of this program: it is
//! loaded at run time.

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use crate::ffx;
use crate::object::This;

/// `xess_context_handle_t`.
type Handle = *mut c_void;

/// `xess_2d_t`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct Size {
    x: u32,
    y: u32,
}

/// `xess_version_t`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

/// `xess_d3d12_init_params_t` (packed to 8, as the header asks).
#[repr(C, packed(8))]
struct InitParams {
    output: Size,
    quality: u32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

/// `xess_d3d12_execute_params_t` (packed to 8).
#[repr(C, packed(8))]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure_scale_texture: *mut c_void,
    responsive_mask: *mut c_void,
    output: *mut c_void,
    jitter: [f32; 2],
    exposure_scale: f32,
    reset_history: u32,
    input_width: u32,
    input_height: u32,
    color_base: Size,
    velocity_base: Size,
    depth_base: Size,
    responsive_base: Size,
    reserved0: Size,
    output_base: Size,
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 0x40);
    assert!(std::mem::offset_of!(InitParams, temp_buffer_heap) == 0x18);
    assert!(std::mem::offset_of!(ExecuteParams, jitter) == 0x30);
    assert!(std::mem::offset_of!(ExecuteParams, color_base) == 0x48);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 0x78);
    assert!(std::mem::size_of::<ExecuteParams>() == 0x88);
};

/// `xess_result_t`: success, and the two warnings (old driver, a folder
/// not there) that still made what was asked.
const SUCCESS: i32 = 0;
fn succeeded(result: i32) -> bool {
    result >= SUCCESS
}

/// `xess_init_flags_t`.
const INIT_HIGH_RES_MV: u32 = 1 << 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 1;
const INIT_LDR_INPUT_COLOR: u32 = 1 << 6;
const INIT_JITTERED_MV: u32 = 1 << 7;
const INIT_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

/// The FidelityFX description's resources by place: colour, depth, motion
/// vectors, (exposure, reactive, transparency), output.
const COLOR: usize = 0;
const DEPTH: usize = 1;
const VECTORS: usize = 2;
const OUTPUT: usize = 6;

/// `xess_quality_settings_t` and each one's fixed scaling (XeSS 1.3 and
/// later, the guide's "Resolution scaling (fixed)"), with the names
/// `LARP_XESS_PRESET` takes.
const PRESETS: [(u32, f64, &str, &[&str]); 7] = [
    (100, 3.0, "Ultra Performance", &["ultra performance", "ultra_performance", "up"]),
    (101, 2.3, "Performance", &["performance", "p"]),
    (102, 2.0, "Balanced", &["balanced", "b"]),
    (103, 1.7, "Quality", &["quality", "q"]),
    (104, 1.5, "Ultra Quality", &["ultra quality", "ultra_quality", "uq"]),
    (105, 1.3, "Ultra Quality Plus", &["ultra quality plus", "ultra_quality_plus", "uqp", "uq+"]),
    (106, 1.0, "Native AA", &["native", "aa", "native aa", "native_aa"]),
];
/// The default preset: Quality.
const DEFAULT_PRESET: usize = 3;

/// The preset `value` names (by name or by its `xess_quality_settings_t`
/// number), as its place in [`PRESETS`]; none for no value or one not known.
fn parse_preset(value: Option<&str>) -> Option<usize> {
    let v = value?.trim().to_ascii_lowercase();
    PRESETS.iter().position(|(n, _, _, names)| names.contains(&v.as_str()) || v == n.to_string())
}

/// The preset asked for (`LARP_XESS_PRESET`), as its place in [`PRESETS`].
fn preset_index() -> usize {
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| {
        let value = std::env::var("LARP_XESS_PRESET").ok();
        match parse_preset(value.as_deref()) {
            Some(i) => i,
            None => {
                if let Some(v) = value.filter(|v| !v.trim().is_empty()) {
                    tracing::warn!(value = %v, "XeSS: LARP_XESS_PRESET names no preset; Quality is used");
                }
                DEFAULT_PRESET
            }
        }
    })
}

/// The preset's name.
pub fn preset() -> &'static str {
    PRESETS[preset_index()].2
}

/// The part of the output size the title renders at while XeSS answers:
/// the preset's fixed scaling's inverse.
pub fn scale() -> f64 {
    1.0 / PRESETS[preset_index()].1
}

/// `LARP_XESS_JITTER_SCALE` (`x,y` or one number for both): XeSS's jitter
/// scale; 1 by default (the title's jitter is in render pixels).
fn jitter_scale() -> [f32; 2] {
    static S: OnceLock<[f32; 2]> = OnceLock::new();
    *S.get_or_init(|| parse_pair(std::env::var("LARP_XESS_JITTER_SCALE").ok().as_deref()).unwrap_or([1.0, 1.0]))
}

fn parse_pair(value: Option<&str>) -> Option<[f32; 2]> {
    let v = value?.trim();
    let mut parts = v.split([',', ' ']).filter(|p| !p.is_empty()).map(|p| p.parse::<f32>().ok().filter(|f| f.is_finite()));
    let x = parts.next()??;
    let y = match parts.next() {
        Some(y) => y?,
        None => x,
    };
    Some([x, y])
}

/// `LARP_XESS_AUTO_EXPOSURE=0` takes XeSS's auto exposure away where the
/// title asks for FidelityFX's (exposure is then the title's pre-exposure
/// alone).
fn without_auto_exposure() -> bool {
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("LARP_XESS_AUTO_EXPOSURE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

type CreateContext = unsafe extern "C" fn(device: *mut c_void, context: *mut Handle) -> i32;
type Init = unsafe extern "C" fn(context: Handle, params: *const InitParams) -> i32;
type Execute = unsafe extern "C" fn(context: Handle, list: *mut c_void, params: *const ExecuteParams) -> i32;
type DestroyContext = unsafe extern "C" fn(context: Handle) -> i32;
type GetVersion = unsafe extern "C" fn(version: *mut Version) -> i32;
type SetScale = unsafe extern "C" fn(context: Handle, x: f32, y: f32) -> i32;
type SetExposureMultiplier = unsafe extern "C" fn(context: Handle, scale: f32) -> i32;
type GetOptimalInputResolution =
    unsafe extern "C" fn(context: Handle, output: *const Size, quality: u32, optimal: *mut Size, min: *mut Size, max: *mut Size) -> i32;
type LogCallback = unsafe extern "C" fn(message: *const c_char, level: i32);
type SetLoggingCallback = unsafe extern "C" fn(context: Handle, level: i32, callback: LogCallback) -> i32;
type IsOptimalDriver = unsafe extern "C" fn(context: Handle) -> i32;

/// The library's entry points.
struct Api {
    create: CreateContext,
    init: Init,
    execute: Execute,
    destroy: DestroyContext,
    set_velocity_scale: SetScale,
    set_jitter_scale: SetScale,
    set_exposure_multiplier: SetExposureMultiplier,
    optimal_input: GetOptimalInputResolution,
    set_logging: SetLoggingCallback,
    is_optimal_driver: IsOptimalDriver,
}

static API: OnceLock<Api> = OnceLock::new();
/// [`prepare`]'s answer.
static PREPARED: OnceLock<Result<String, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("libxess.dll has no {}", name.to_string_lossy())),
    }
}

fn library_path() -> Result<String, String> {
    let folder = match std::env::var("LARP_XESS_PATH").ok().filter(|p| !p.trim().is_empty()) {
        Some(folder) => folder,
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
            exe.parent().map(|d| d.join("xess")).ok_or("the executable has no folder")?.display().to_string()
        }
    };
    Ok(format!(r"{}\libxess.dll", folder.trim_end_matches(['\\', '/'])))
}

fn load() -> Result<String, String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let path = library_path()?;
    if !std::path::Path::new(&path).is_file() {
        return Err(format!("no {path}"));
    }
    let w = wide(&path);
    // SAFETY: a terminated path; the altered search finds the libraries
    // XeSS loads from its own folder.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{path} could not be loaded"));
    }
    let module = module as usize;
    // SAFETY: the library's exports, of these signatures (`xess.h`,
    // `xess_d3d12.h`).
    let api = unsafe {
        Api {
            create: std::mem::transmute::<usize, CreateContext>(export(module, c"xessD3D12CreateContext")?),
            init: std::mem::transmute::<usize, Init>(export(module, c"xessD3D12Init")?),
            execute: std::mem::transmute::<usize, Execute>(export(module, c"xessD3D12Execute")?),
            destroy: std::mem::transmute::<usize, DestroyContext>(export(module, c"xessDestroyContext")?),
            set_velocity_scale: std::mem::transmute::<usize, SetScale>(export(module, c"xessSetVelocityScale")?),
            set_jitter_scale: std::mem::transmute::<usize, SetScale>(export(module, c"xessSetJitterScale")?),
            set_exposure_multiplier: std::mem::transmute::<usize, SetExposureMultiplier>(export(
                module,
                c"xessSetExposureMultiplier",
            )?),
            optimal_input: std::mem::transmute::<usize, GetOptimalInputResolution>(export(
                module,
                c"xessGetOptimalInputResolution",
            )?),
            set_logging: std::mem::transmute::<usize, SetLoggingCallback>(export(module, c"xessSetLoggingCallback")?),
            is_optimal_driver: std::mem::transmute::<usize, IsOptimalDriver>(export(module, c"xessIsOptimalDriver")?),
        }
    };
    // SAFETY: the export, of this signature.
    let get_version: GetVersion = unsafe { std::mem::transmute::<usize, GetVersion>(export(module, c"xessGetVersion")?) };
    let mut v = Version::default();
    // SAFETY: a version to fill.
    let version = if succeeded(unsafe { get_version(&mut v) }) {
        format!("{}.{}.{}", v.major, v.minor, v.patch)
    } else {
        "?".to_owned()
    };
    // A context made and destroyed: XeSS says here whether it runs on this
    // device and driver.
    let mut probe: Handle = std::ptr::null_mut();
    // SAFETY: the live host device and a handle to fill.
    let made = unsafe { (api.create)(host.device.as_raw(), &mut probe) };
    if !succeeded(made) || probe.is_null() {
        return Err(format!("{path} (XeSS {version}) makes no context on this device (result {made})"));
    }
    // SAFETY: the context just made.
    let driver = unsafe { (api.is_optimal_driver)(probe) };
    // SAFETY: as above, used by nothing.
    unsafe { (api.destroy)(probe) };
    let _ = VERSION.set(version.clone());
    let _ = API.set(api);
    let driver = if driver == SUCCESS { "" } else { "; the driver is older than XeSS asks for" };
    Ok(format!("XeSS {version} {path}; preset {} ({:.2}x){driver}", preset(), PRESETS[preset_index()].1))
}

/// Loads XeSS and checks that it makes a context on the host device.
/// Ok: the line to print; Err: why it is not used.
pub fn prepare() -> Result<String, String> {
    PREPARED.get_or_init(load).clone()
}

/// XeSS can answer: [`prepare`] loaded it.
pub fn ready() -> bool {
    PREPARED.get().is_some_and(Result::is_ok)
}

/// The library's version, once loaded.
pub fn version() -> Option<&'static str> {
    VERSION.get().map(String::as_str)
}

/// XeSS's messages, warnings and errors, the first 50.
unsafe extern "C" fn log(message: *const c_char, level: i32) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if message.is_null() || SAID.fetch_add(1, Relaxed) >= 50 {
        return;
    }
    // SAFETY: XeSS passes a terminated string, valid for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!("XeSS says (error): {}", text.trim_end());
    } else {
        tracing::info!(level, "XeSS says: {}", text.trim_end());
    }
}

/// An XeSS context. Destroyed when the last share goes: the title's
/// context's, and each host list's that recorded an execute of it, let go
/// once the list has run.
struct Runtime {
    /// One caller at a time.
    handle: Mutex<Handle>,
    /// The size XeSS was told the output is.
    output: [u32; 2],
}

// SAFETY: XeSS's handle, used under its lock.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = API.get() else { return };
        let handle = *self.handle.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a context XeSS made, used by nothing still to run.
        let result = unsafe { (api.destroy)(handle) };
        if !succeeded(result) {
            tracing::warn!(result, "XeSS: a context could not be destroyed");
        }
        DESTROYED.fetch_add(1, Relaxed);
    }
}

/// The XeSS side of a context the title made: XeSS's, if it made one.
pub(crate) struct Context {
    runtime: Option<Arc<Runtime>>,
}

/// Since the start: contexts made, destroyed and refused.
static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: executes recorded, failed, and with nothing
/// recorded (no host list, resource or context).
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// XeSS's init flags for the title's FidelityFX create flags.
fn init_flags(title: u32) -> u32 {
    let mut flags = 0;
    if title & FFX_DISPLAY_RESOLUTION_MV != 0 {
        flags |= INIT_HIGH_RES_MV;
    }
    if title & FFX_MV_JITTERED != 0 {
        flags |= INIT_JITTERED_MV;
    }
    if title & FFX_DEPTH_INVERTED != 0 {
        flags |= INIT_INVERTED_DEPTH;
    }
    if title & FFX_AUTO_EXPOSURE != 0 && !without_auto_exposure() {
        flags |= INIT_ENABLE_AUTOEXPOSURE;
    }
    if title & FFX_HDR == 0 {
        flags |= INIT_LDR_INPUT_COLOR;
    }
    flags
}

/// The title's `ffxCreateContextDescUpscale` (its flags at 0x10, its largest
/// render size at 0x14 and output size at 0x1C) made as an XeSS context.
/// Returns the context and FidelityFX's result; a refused context has no
/// XeSS context, and its dispatches record nothing.
pub(crate) fn create(desc: *const u8) -> (Context, u32) {
    let _zone = larp_tracy::zone!("upscaler: XeSS context");
    let read = |offset: usize| -> u32 {
        // SAFETY: a field of the title's create description.
        unsafe { desc.add(offset).cast::<u32>().read_unaligned() }
    };
    let title_flags = read(0x10);
    let max_render = [read(0x14), read(0x18)];
    let output = [read(0x1C), read(0x20)];
    let refused = |why: String, result: i32| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::error!(
            result,
            "XeSS: the title's upscaler context was not made: {why}; its dispatches record nothing and the output keeps what it had"
        );
        (Context { runtime: None }, ffx::ERROR)
    };
    let Some(api) = API.get() else { return refused("XeSS is not loaded".into(), 0) };
    let Some(host) = crate::host::host() else { return refused("no host device".into(), 0) };
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: the live host device and a handle to fill.
    let result = unsafe { (api.create)(host.device.as_raw(), &mut handle) };
    if !succeeded(result) || handle.is_null() {
        return refused("XeSS made no context".into(), result);
    }
    // SAFETY: the context just made.
    unsafe { (api.set_logging)(handle, 2, log) };
    let (quality, ratio, name, _) = PRESETS[preset_index()];
    let flags = init_flags(title_flags);
    let params = InitParams {
        output: Size { x: output[0], y: output[1] },
        quality,
        flags,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
    };
    if let Some(host) = crate::host::host() {
        host.log_video_memory("right before the upscaler's XeSS context is initialised");
    }
    // SAFETY: the context and parameters alive for the call. (Blocking: it
    // builds XeSS's pipelines.)
    let result = unsafe { (api.init)(handle, &params) };
    if let Some(host) = crate::host::host() {
        host.log_video_memory("right after the upscaler's XeSS context is initialised");
    }
    if !succeeded(result) {
        // SAFETY: made above, used by nothing.
        unsafe { (api.destroy)(handle) };
        return refused(format!("xessD3D12Init refused it (output {}x{}, quality {quality})", output[0], output[1]), result);
    }
    let [jx, jy] = jitter_scale();
    // SAFETY: the context made above.
    unsafe { (api.set_jitter_scale)(handle, jx, jy) };
    let (mut optimal, mut min, mut max) = (Size::default(), Size::default(), Size::default());
    // SAFETY: as above, with sizes to fill.
    let ranged = unsafe { (api.optimal_input)(handle, &params.output, quality, &mut optimal, &mut min, &mut max) };
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        preset = name,
        scaling = ratio,
        title_flags = format_args!("{title_flags:#x}"),
        xess_flags = format_args!("{flags:#x}"),
        max_render = format_args!("{}x{}", max_render[0], max_render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        input_optimal = format_args!("{}x{}", optimal.x, optimal.y),
        input_range = if succeeded(ranged) { format!("{}x{}..{}x{}", min.x, min.y, max.x, max.y) } else { format!("? ({ranged})") },
        jitter_scale = format_args!("{jx} {jy}"),
        version = version().unwrap_or("?"),
        "XeSS: the title's upscaler context made"
    );
    (Context { runtime: Some(Arc::new(Runtime { handle: Mutex::new(handle), output })) }, ffx::OK)
}

fn once_failed(result: i32, render: [u32; 2]) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            result,
            input = format_args!("{}x{}", render[0], render[1]),
            "XeSS: an execute failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// `ffxDispatch` on an XeSS context: the title's description executed by
/// XeSS into the title's host list where the dispatch stands, with host
/// resources in place of the title's.
pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: XeSS dispatch");
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<crate::fsr::DispatchUpscale>().read_unaligned() };
    let Some(runtime) = ctx.runtime.clone() else {
        SKIPPED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    };
    let Some(api) = API.get() else { return ffx::ERROR };
    let mut code = ffx::ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        crate::cardzones::own(list, "layer: upscaler (XeSS)");
        let named = title.resources.map(|r| r.resource as This);
        let used = [COLOR, DEPTH, VECTORS, OUTPUT];
        let needs = |i: usize| if i == OUTPUT { ffx::STATE_UNORDERED_ACCESS } else { ffx::STATE_COMPUTE_READ };
        let moved: Vec<(usize, u32, u32)> = used
            .into_iter()
            .filter(|&i| !named[i].is_null() && crate::resource::host_side(named[i]).is_some())
            .filter(|&i| title.resources[i].state & needs(i) == 0)
            .map(|i| (i, crate::fsr::legacy_state(title.resources[i].state), crate::fsr::legacy_state(needs(i))))
            .collect();
        for &(i, from, to) in &moved {
            crate::barriers::title_transition(list, named[i] as usize, u32::MAX, from, to);
        }
        let host = |i: usize| match i {
            OUTPUT => crate::dlss::output_resource(list, named[i]),
            _ => crate::dlss::input_resource(list, named[i]),
        };
        let (color, depth, vectors, output) = (host(COLOR), host(DEPTH), host(VECTORS), host(OUTPUT));
        let mut result = None;
        if let (Some(color), Some(depth), Some(vectors), Some(output)) = (color, depth, vectors, output) {
            crate::cardzones::own(list, "layer: XeSS upscaling");
            let pre_exposure = if title.pre_exposure.is_finite() && title.pre_exposure > 0.0 { title.pre_exposure } else { 1.0 };
            let params = ExecuteParams {
                color: color.as_raw(),
                velocity: vectors.as_raw(),
                depth: depth.as_raw(),
                exposure_scale_texture: std::ptr::null_mut(),
                responsive_mask: std::ptr::null_mut(),
                output: output.as_raw(),
                jitter: title.jitter,
                exposure_scale: 1.0,
                reset_history: u32::from(title.reset != 0),
                input_width: title.render[0],
                input_height: title.render[1],
                color_base: Size::default(),
                velocity_base: Size::default(),
                depth_base: Size::default(),
                responsive_base: Size::default(),
                reserved0: Size::default(),
                output_base: Size::default(),
                descriptor_heap: std::ptr::null_mut(),
                descriptor_heap_offset: 0,
            };
            let handle = runtime.handle.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: XeSS's context, an open host list and live host
            // resources.
            result = Some(unsafe {
                (api.set_velocity_scale)(*handle, title.vectors_scale[0], title.vectors_scale[1]);
                (api.set_exposure_multiplier)(*handle, 1.0 / pre_exposure);
                (api.execute)(*handle, list.list.as_raw(), &params)
            });
        } else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = color.is_some(),
                    depth = depth.is_some(),
                    motion_vectors = vectors.is_some(),
                    output = output.is_some(),
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy, and the output keeps what it had \
                     (said once; counted)"
                );
            }
        }
        for &(i, from, to) in &moved {
            crate::barriers::title_transition(list, named[i] as usize, u32::MAX, to, from);
        }
        let Some(result) = result else { return };
        // XeSS left the list with heaps and a pipeline of its own.
        state.after_foreign(list);
        // The list's run needs the context: destroyed only after it.
        list.hold(Box::new(runtime.clone()));
        if !succeeded(result) {
            once_failed(result, title.render);
            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            return;
        }
        if title.upscale != runtime.output {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    asked = format_args!("{}x{}", title.upscale[0], title.upscale[1]),
                    made_for = format_args!("{}x{}", runtime.output[0], runtime.output[1]),
                    "XeSS: a dispatch's output size is not the one its context was made for (said once)"
                );
            }
        }
        EVALUATED.fetch_add(1, Relaxed);
        code = ffx::OK;
        crate::dlssfg::dispatched(
            list,
            title_list,
            &crate::dlssfg::Dispatched {
                depth: named[DEPTH],
                vectors: named[VECTORS],
                render: title.render,
                upscale: title.upscale,
                vectors_scale: title.vectors_scale,
                jitter: title.jitter,
                reset: title.reset != 0,
                planes: title.planes,
                fov: title.fov,
                depth_inverted: ctx_flags & FFX_DEPTH_INVERTED != 0,
                vectors_jittered: ctx_flags & FFX_MV_JITTERED != 0,
                vectors_at_output: ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0,
            },
        );
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
    }
    code
}

/// The XeSS part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "XeSS {:.2} executed, {:.2} failed, {:.2} with nothing recorded; since the start {} contexts made, {} destroyed, {} refused",
        per(&EVALUATED),
        per(&FAILED),
        per(&SKIPPED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_by_name_and_number() {
        assert_eq!(parse_preset(Some("quality")), Some(3));
        assert_eq!(parse_preset(Some(" Ultra Quality ")), Some(4));
        assert_eq!(parse_preset(Some("ultra_quality_plus")), Some(5));
        assert_eq!(parse_preset(Some("UQP")), Some(5));
        assert_eq!(parse_preset(Some("105")), Some(5));
        assert_eq!(parse_preset(Some("ultra")), None);
        assert_eq!(parse_preset(None), None);
        assert_eq!(PRESETS[3].1, 1.7);
        assert_eq!(PRESETS[4].1, 1.5);
        assert_eq!(PRESETS[5].1, 1.3);
    }

    #[test]
    fn init_flags_follow_the_title() {
        // The title's: HDR, inverted depth, auto exposure.
        assert_eq!(init_flags(0x29), INIT_INVERTED_DEPTH | INIT_ENABLE_AUTOEXPOSURE);
        assert_eq!(init_flags(0x06), INIT_HIGH_RES_MV | INIT_JITTERED_MV | INIT_LDR_INPUT_COLOR);
    }

    #[test]
    fn jitter_scale_pairs() {
        assert_eq!(parse_pair(Some("-1")), Some([-1.0, -1.0]));
        assert_eq!(parse_pair(Some("1,-1")), Some([1.0, -1.0]));
        assert_eq!(parse_pair(Some("x")), None);
        assert_eq!(parse_pair(None), None);
    }
}
