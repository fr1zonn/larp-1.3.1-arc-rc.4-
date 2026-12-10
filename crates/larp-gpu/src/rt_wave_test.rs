//! Hardware probe, run by hand: does the host card finish an inline ray query
//! (`RayQuery::Proceed` loop over an empty top level) in a compute program at each
//! wave size? On the Intel Arc B580, every translated program that traces rays
//! hangs the card where the title enters its world, even against an empty top
//! level (`LARP_RT_EMPTY=1`) and with the hand-written replacements off; all of
//! them are forced to `[WaveSize(32)]`, while Intel's ray tracing runs natively
//! in SIMD16.
//!
//! `cargo test --release -p larp-gpu rayquery_wave_sizes -- --ignored --nocapture`
//! (needs `dxc.exe`: `DXC`, else the Windows Kits 10.0.26100.0). A wave size that
//! hangs the card ends in a device removal (TDR) after the system's `TdrDelay`.

use std::path::PathBuf;

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// The shape of the title's ray-traced programs (`CS_Primary_GatherVBuffer`'s replacement):
/// eight static queries, each traced on some lanes only, a `for (;;)` over `Proceed()` guarded
/// as the trace, a count that aborts, guarded committed reads, group-shared stores by lane
/// prefix, and a first-lane read.
const SHAPED: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outb : register(u0);
groupshared uint stack[512];
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q0;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q1;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q2;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q3;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q4;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q5;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q6;
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q7;
#define WALK(Q, ON, SALT)                                                             {                                                                                     bool on = ON;                                                                     if (on) {                                                                             RayDesc r = {float3(id.x, SALT, 0), 0.0f, float3(0, 0, 1), 1e9f};                 Q.TraceRayInline(tlas, 2u, 88u, r);                                           }                                                                                 uint count = 0;                                                                   for (;;) {                                                                            bool more = on ? Q.Proceed() : false;                                             if (!more) break;                                                                 count++;                                                                          if (count > 65534u) { Q.Abort(); break; }                                         if (Q.CandidateTriangleRayT() < 1e8f) Q.CommitNonOpaqueTriangleHit();         }                                                                                 if (on) {                                                                             total += Q.CommittedStatus() == COMMITTED_NOTHING ? 1u : 100u;                }                                                                             }
[RootSignature(RS)]
[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint first = WaveReadLaneFirst(gi);
    uint below = countbits(WaveGetLaneIndex() >= 32u ? 0xFFFFFFFFu : ((1u << (WaveGetLaneIndex() & 31u)) - 1u));
    stack[(below << 2u) >> 2u] = 0xFFFFFFFFu;
    uint total = 0;
    WALK(q0, (id.x & 1u) == 0u, 0)
    WALK(q1, (id.x & 3u) != 1u, 1)
    if (total != 0u) {
        WALK(q2, (id.x & 2u) == 0u, 2)
        WALK(q3, true, 3)
    }
    WALK(q4, (id.x % 3u) == 0u, 4)
    WALK(q5, (id.x % 5u) != 0u, 5)
    WALK(q6, total > 2u, 6)
    WALK(q7, (id.x & 7u) == 7u, 7)
    uint lanes = WaveActiveSum(1u);
    outb[id.x % 4096u] = total + first + stack[below] * 0u + lanes * 100000u;
}
"#;

const SOURCE: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outb : register(u0);
#ifdef STATIC_QUERY
static RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
#endif
[RootSignature(RS)]
#ifdef WAVE
[WaveSize(WAVE)]
#endif
[numthreads(GROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
#ifndef STATIC_QUERY
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
#endif
    RayDesc r;
    r.Origin = float3(id.x, 0, 0);
    r.Direction = float3(0, 0, 1);
    r.TMin = 0;
    r.TMax = 1e9;
    q.TraceRayInline(tlas, 2u, 0xFFu, r);
    uint n = 0;
    while (q.Proceed()) {
        n++;
        if (n >= 0xFFFFu) {
            q.Abort();
        }
    }
    uint lanes = WaveActiveSum(1u);
    outb[id.x % 4096u] = n + (q.CommittedStatus() == COMMITTED_NOTHING ? 1000u : 0u) + lanes * 100000u;
}
"#;

fn dxc() -> PathBuf {
    std::env::var_os("DXC").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe")
    })
}

fn compile(defines: &[&str]) -> Vec<u8> {
    compile_source(SOURCE, defines)
}

fn compile_source(source: &str, defines: &[&str]) -> Vec<u8> {
    compile_source_with(source, defines, false)
}

/// As [`compile_source`]; `native16`: with `-enable-16bit-types`.
fn compile_source_with(source: &str, defines: &[&str], native16: bool) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("larp-rt-wave-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("probe.hlsl");
    let out = dir.join(format!("probe-{}.dxil", defines.join("-").replace('=', "_")));
    std::fs::write(&src, source).unwrap();
    let mut cmd = std::process::Command::new(dxc());
    if native16 {
        cmd.arg("-enable-16bit-types");
    }
    cmd.args(["-T", "cs_6_6", "-E", "main", "-O3", "-Fo"]).arg(&out);
    for d in defines {
        cmd.arg("-D").arg(d);
    }
    cmd.arg(&src);
    let made = cmd.output().expect("run dxc");
    assert!(made.status.success(), "dxc: {}", String::from_utf8_lossy(&made.stderr));
    std::fs::read(&out).unwrap()
}

fn buffer(device: &ID3D12Device5, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }
        .expect("CreateCommittedResource");
    made.unwrap()
}

/// Runs the probe once; what each lane wrote, or why it did not finish.
fn run(device: &ID3D12Device5, queue: &ID3D12CommandQueue, code: &[u8], group: u32) -> Result<Vec<u32>, String> {
    run_groups(device, queue, code, 4096 / group)
}

fn run_groups(device: &ID3D12Device5, queue: &ID3D12CommandQueue, code: &[u8], groups: u32) -> Result<Vec<u32>, String> {
    run_mode(device, queue, code, groups, false)
}

/// As [`run_groups`]; `indirect`: the dispatch is an `ExecuteIndirect` of one record read from
/// a buffer, as the title's ray-traced programs are dispatched.
fn run_mode(device: &ID3D12Device5, queue: &ID3D12CommandQueue, code: &[u8], groups: u32, indirect: bool) -> Result<Vec<u32>, String> {
    const LANES: u32 = 4096;
    // SAFETY: plain D3D12 object creation, recording and execution, with a fence wait.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, code).map_err(|e| format!("root: {e}"))?;
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .map_err(|e| format!("pipeline: {e}"))?;
        // The empty top level.
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            ..Default::default()
        };
        let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut pre);
        let tlas = buffer(
            device,
            pre.ResultDataMaxSizeInBytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            true,
        );
        let scratch = buffer(device, pre.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
        let out = buffer(device, u64::from(LANES) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
        let back = buffer(device, u64::from(LANES) * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList4 =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::transmute_copy(&tlas) }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(&[uav]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetComputeRootShaderResourceView(0, tlas.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        // Kept alive until the wait below.
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let mut keep_sig: Option<ID3D12CommandSignature> = None;
        if indirect {
            let args = buffer(device, 12, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            let mut p = std::ptr::null_mut();
            args.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping([groups, 1u32, 1u32].as_ptr(), p.cast::<u32>(), 3);
            args.Unmap(0, None);
            let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let mut sig: Option<ID3D12CommandSignature> = None;
            device
                .CreateCommandSignature(
                    &D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 },
                    None,
                    &mut sig,
                )
                .map_err(|e| format!("signature: {e}"))?;
            let sig = sig.unwrap();
            list.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            keep.push(args);
            keep_sig = Some(sig);
        } else {
            list.Dispatch(groups, 1, 1);
        }
        list.CopyResource(&back, &out);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        let waited = WaitForSingleObject(event, 30_000);
        let _ = CloseHandle(event);
        if waited.0 != 0 {
            return Err(format!("not finished in 30 s; device: {:?}", device.GetDeviceRemovedReason()));
        }
        drop((keep, keep_sig));
        if let Err(e) = device.GetDeviceRemovedReason() {
            return Err(format!("device removed: {e}"));
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        let words = std::slice::from_raw_parts(p.cast::<u32>(), LANES as usize).to_vec();
        back.Unmap(0, None);
        Ok(words)
    }
}

fn device_and_queue() -> (ID3D12Device5, ID3D12CommandQueue) {
    let mut device: Option<ID3D12Device5> = None;
    // SAFETY: plain device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
    let device = device.unwrap();
    // SAFETY: plain queue creation.
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
    }
    .unwrap();
    (device, queue)
}

#[test]
#[ignore = "runs on the host card; may remove the device (TDR) where the shape hangs"]
fn rayquery_title_shape_on_hardware() {
    let code = compile_source(SHAPED, &[]);
    for groups in [128u32, 65_535] {
        let (device, queue) = device_and_queue();
        match run_groups(&device, &queue, &code, groups) {
            Ok(words) => println!("title shape, {groups} groups: finished; lane 0 wrote {}", words[0]),
            Err(why) => println!("title shape, {groups} groups: FAILED: {why}"),
        }
    }
}

#[test]
#[ignore = "runs on the host card; may remove the device (TDR) where a wave size hangs"]
fn rayquery_wave_sizes_on_hardware() {
    let variants: &[(&str, &[&str], u32)] = &[
        ("no WaveSize, group 64", &["GROUP=64"], 64),
        ("WaveSize(16), group 16", &["GROUP=16", "WAVE=16"], 16),
        ("WaveSize(32), group 32", &["GROUP=32", "WAVE=32"], 32),
        ("WaveSize(32), group 32, static query", &["GROUP=32", "WAVE=32", "STATIC_QUERY=1"], 32),
    ];
    for (name, defines, group) in variants {
        let code = compile(defines);
        let mut device: Option<ID3D12Device5> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.unwrap();
        // SAFETY: plain queue creation.
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        }
        .unwrap();
        match run(&device, &queue, &code, *group) {
            Ok(words) => {
                let first = words[0];
                let same = words.iter().all(|&w| w == first);
                println!("{name}: finished; lane 0 wrote {first} (lanes {} candidates {} nothing {}), all lanes equal {same}",
                    first / 100_000, first % 1000, (first % 100_000) / 1000);
            }
            Err(why) => println!("{name}: FAILED: {why}"),
        }
    }
}

#[test]
#[ignore = "runs on the host card; may remove the device (TDR) where the shape hangs"]
fn rayquery_indirect_on_hardware() {
    let shapes: [(&str, Vec<u8>); 2] = [
        ("title shape", compile_source(SHAPED, &[])),
        ("plain wave32", compile(&["GROUP=32", "WAVE=32", "STATIC_QUERY=1"])),
    ];
    for (name, code) in &shapes {
        for groups in [128u32, 65_535] {
            let (device, queue) = device_and_queue();
            match run_mode(&device, &queue, code, groups, true) {
                Ok(words) => println!("{name}, ExecuteIndirect {groups} groups: finished; lane 0 wrote {}", words[0]),
                Err(why) => println!("{name}, ExecuteIndirect {groups} groups: FAILED: {why}"),
            }
        }
    }
}

/// The largest shader-visible view heap the host card takes (binary search), against what the
/// title needs: its heap (1,245,184 views in the retail game) plus the lists' slots.
#[test]
#[ignore = "runs on the host card"]
fn view_heap_limit_on_hardware() {
    let (device, _queue) = device_and_queue();
    let fits = |n: u32| -> bool {
        // SAFETY: plain heap creation; released at once.
        let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: n,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        };
        made.is_ok()
    };
    let (mut lo, mut hi) = (1_000_000u32, 1u32 << 24);
    if fits(hi) {
        println!("view heap: takes {hi}");
        return;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) { lo = mid } else { hi = mid }
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain feature query.
    unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), size_of_val(&opts) as u32) }.unwrap();
    println!("view heap: largest shader-visible {lo}; binding tier {:?}; title needs 1245184 + 2 + {} + {} = {}",
        opts.ResourceBindingTier, 1u32 << 17, 1u32 << 18, 1_245_184u32 + 2 + (1 << 17) + (1 << 18));
}

/// The translation's f16 narrowing (`larp_shader` `lower.rs` `f16_bits`, to nearest even)
/// against the card's own `f32tof16`, over one sixteenth of all f32 bit patterns
/// (`CHUNK`). `outb[0]`: mismatches outside NaN; `outb[1]`: NaN mismatches; from
/// `outb[2]`: the first mismatches (input, card, reference).
const F16_SOURCE: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RWStructuredBuffer<uint> outb : register(u0);
uint reference(uint x) {
    uint sign = (x >> 16) & 0x8000u;
    uint a = x & 0x7FFFFFFFu;
    uint rebased = a - 0x38000000u;
    uint lsb = (rebased >> 13) & 1u;
    uint normal = (rebased + 0xFFFu + lsb) >> 13;
    if (normal >= 0x7C00u) normal = 0x7C00u;
    if (a == 0x7F800000u) normal = 0x7C00u;
    uint e = a >> 23;
    uint s = 126u - e;
    if (s > 31u) s = 31u;
    uint mant = (a & 0x7FFFFFu) | 0x800000u;
    if (e == 0u) mant = 0u;
    uint q = mant >> s;
    uint s1 = s - 1u;
    uint halfbit = (mant >> s1) & 1u;
    uint below = (1u << s1) - 1u;
    uint rest = (mant & below) != 0u ? 1u : 0u;
    uint tie = rest | (q & 1u);
    uint den = q + (halfbit & tie);
    uint r = a < 0x38800000u ? den : normal;
    if (a > 0x7F800000u) r = ((a >> 13) & 0x3FFu) | 0x7E00u;
    return r | sign;
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    // 4096 groups of 64 threads, 1024 values each: 2^28 values, the CHUNK-th sixteenth.
    uint base = (CHUNK << 28) + id.x * 1024u;
    for (uint i = 0; i < 1024u; i++) {
        uint x = base + i;
#ifdef NATIVE_HALF
        uint card = (uint)asuint16((half)asfloat(x));
#else
        uint card = f32tof16(asfloat(x)) & 0xFFFFu;
#endif
        uint want = reference(x);
        if (card != want) {
            bool nan = (x & 0x7FFFFFFFu) > 0x7F800000u;
            uint n;
            InterlockedAdd(outb[nan ? 1 : 0], 1u, n);
            if (!nan && n < 1300u) {
                outb[2 + n * 3] = x;
                outb[3 + n * 3] = card;
                outb[4 + n * 3] = want;
            }
        }
    }
}
"#;

#[test]
#[ignore = "runs on the host card"]
fn f16_narrowing_matches_the_card() {
    let (device, queue) = device_and_queue();
    let (mut other, mut nan) = (0u64, 0u64);
    for chunk in 0..16u32 {
        let chunk_define = format!("CHUNK={chunk}u");
        let native = std::env::var_os("F16_NATIVE").is_some();
        let defines: Vec<&str> = if native { vec![&chunk_define, "NATIVE_HALF=1"] } else { vec![&chunk_define] };
        let code = compile_source_with(F16_SOURCE, &defines, native);
        let words = run_groups(&device, &queue, &code, 4096).expect("ran");
        other += u64::from(words[0]);
        nan += u64::from(words[1]);
        for k in 0..(words[0].min(1300) as usize) {
            if k < 6 {
                println!("chunk {chunk}: {:#010x} card {:#06x} reference {:#06x}", words[2 + k * 3], words[3 + k * 3], words[4 + k * 3]);
            }
        }
        println!("chunk {chunk}: {} mismatches outside NaN, {} NaN mismatches", words[0], words[1]);
    }
    println!("all f32: {other} mismatches outside NaN, {nan} NaN mismatches");
    assert_eq!(other, 0, "the card's f32tof16 differs from the translation's narrowing outside NaN");
}

/// A raw view of 20 bytes (5 dwords, 1..5) read 4 dwords at a time at every dword
/// offset 0..8: whether the card bounds each component (the console's
/// `buffer_load_dwordx4` and `s_buffer_load_dwordx4` check each dword) or the whole
/// access. `outb[4 * k + i]`: component `i` of the load at byte `4 * k`.
const RAW_OOB_SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWStructuredBuffer<uint> outb : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint k = 0; k < 9; k++) {
        uint4 v = src.Load4(4 * k);
        outb[4 * k + 0] = v.x; outb[4 * k + 1] = v.y; outb[4 * k + 2] = v.z; outb[4 * k + 3] = v.w;
    }
}
"#;

#[test]
#[ignore = "runs on the host card"]
fn raw_vector_loads_bound_each_component() {
    let (device, queue) = device_and_queue();
    let code = compile_source(RAW_OOB_SOURCE, &[]);
    // SAFETY: plain D3D12 object creation, recording and execution, with a fence wait.
    let words = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .unwrap();
        let src = buffer(&device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        let mut p = std::ptr::null_mut();
        src.Map(0, None, Some(&mut p)).unwrap();
        let fill: Vec<u32> = (1..=64).collect();
        std::ptr::copy_nonoverlapping(fill.as_ptr(), p.cast::<u32>(), 64);
        src.Unmap(0, None);
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 5, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        device.CreateShaderResourceView(&src, Some(&view), heap.GetCPUDescriptorHandleForHeapStart());
        let out = buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
        let back = buffer(&device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.CopyResource(&back, &out);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, 30_000);
        let _ = CloseHandle(event);
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        let words = std::slice::from_raw_parts(p.cast::<u32>(), 36).to_vec();
        back.Unmap(0, None);
        words
    };
    for k in 0..9 {
        println!("Load4 at byte {:2}: {:?}", 4 * k, &words[4 * k..4 * k + 4]);
    }
    for k in 0..9usize {
        for i in 0..4usize {
            let dword = k + i;
            let want = if dword < 5 { dword as u32 + 1 } else { 0 };
            assert_eq!(words[4 * k + i], want, "load at byte {}, component {i}", 4 * k);
        }
    }
}

/// A long chain of D3D9 multiplies (`0 × anything = 0`, `v_mul_legacy_f32`) per lane, in
/// the form `FORM` picks: 0 the plain product (no legacy rule, a lower bound), 1 two
/// compares, `or`, select (the translation's), 2 `min(|a|, |b|) == 0`, select. Forms 6 and 7
/// compute the whole step with plain products and, behind a branch, again with form 1 when a
/// result is not finite (6: the bits of each result; 7: one sum of `result * 0`, NaN when any
/// of them is not finite); 8 checks once every 8 steps, as a long block of the title's would.
/// A zero's sign may differ there, which 6 alone looks at. Form 9 is 8 with `fma(a, b, +0)` in
/// place of the product, which has the legacy rule's zero too, and looks for a NaN alone
/// ([`fma_with_zero_is_the_legacy_multiply_of_finite_factors`]).
const LEGACY_MUL_SOURCE: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> outb : register(u0);
float lm(float a, float b) {
#if FORM == 0
    return a * b;
#elif FORM == 1 || FORM >= 6
    return ((a == 0.0f) | (b == 0.0f)) ? 0.0f : a * b;
#elif FORM == 2
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : a * b;
#elif FORM == 3
    return (a == 0.0f) ? 0.0f : ((b == 0.0f) ? 0.0f : a * b);
#elif FORM == 4
    float m = a * b;
    return (b == 0.0f) ? 0.0f : ((a == 0.0f) ? 0.0f : m);
#else
    return (a * b == 0.0f || a * b != a * b) ? (((a == 0.0f) | (b == 0.0f)) ? 0.0f : a * b) : a * b;
#endif
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    float x = asfloat(0x3F800000u + (id & 0xFFu));
    float y = asfloat(0x3F7F0000u + (id >> 8 & 0xFFu));
    float z = 1e-3f * float(id & 7u);
    float w = 0.999f;
    [loop] for (uint k = 0; k < ITER; k++) {
#if FORM >= 8
        precise float px = x, py = y, pz = z, pw = w;
        [unroll] for (uint s = 0; s < 8; s++) {
#if FORM == 8
            px = px * py + pz;
            py = py * pw + px * 1e-7f;
            pz = pz * px;
            pw = pw * py + 1e-6f;
#else
            px = mad(px, py, 0.0f) + pz;
            py = mad(py, pw, 0.0f) + px * 1e-7f;
            pz = mad(pz, px, 0.0f);
            pw = mad(pw, py, 0.0f) + 1e-6f;
#endif
        }
#if FORM == 8
        precise float sum = mad(pw, 0.0f, mad(pz, 0.0f, mad(py, 0.0f, px * 0.0f)));
        [branch] if (!(sum == 0.0f)) {
#else
        [branch] if (isnan(px) || isnan(py) || isnan(pz) || isnan(pw)) {
#endif
            px = x; py = y; pz = z; pw = w;
            [unroll] for (uint t = 0; t < 8; t++) {
                px = lm(px, py) + pz;
                py = lm(py, pw) + px * 1e-7f;
                pz = lm(pz, px);
                pw = lm(pw, py) + 1e-6f;
            }
        }
        x = px; y = py; z = pz; w = pw;
        k += 7;
#elif FORM >= 6
        precise float px = x * y + z;
        precise float py = y * w + px * 1e-7f;
        precise float pz = z * px;
        precise float pw = w * py + 1e-6f;
#if FORM == 6
        bool bad = ((asuint(px) & 0x7FFFFFFFu) - 1u >= 0x7F7FFFFFu) | ((asuint(py) & 0x7FFFFFFFu) - 1u >= 0x7F7FFFFFu)
            | ((asuint(pz) & 0x7FFFFFFFu) - 1u >= 0x7F7FFFFFu) | ((asuint(pw) & 0x7FFFFFFFu) - 1u >= 0x7F7FFFFFu);
#else
        precise float sum = mad(pw, 0.0f, mad(pz, 0.0f, mad(py, 0.0f, px * 0.0f)));
        bool bad = !(sum == 0.0f);
#endif
        [branch] if (bad) {
            px = lm(x, y) + z;
            py = lm(y, w) + px * 1e-7f;
            pz = lm(z, px);
            pw = lm(w, py) + 1e-6f;
        }
        x = px; y = py; z = pz; w = pw;
#else
        x = lm(x, y) + z;
        y = lm(y, w) + x * 1e-7f;
        z = lm(z, x);
        w = lm(w, y) + 1e-6f;
#endif
    }
    outb[id & 4095u] = asuint(x + y + z + w);
}
"#;

#[test]
#[ignore = "runs on the host card"]
fn legacy_mul_forms_cost() {
    let (device, queue) = device_and_queue();
    let mut words = Vec::new();
    for form in 0..10u32 {
        let defines = [format!("FORM={form}"), "ITER=100000u".to_owned()];
        let d: Vec<&str> = defines.iter().map(String::as_str).collect();
        let code = compile_source(LEGACY_MUL_SOURCE, &d);
        let _ = run_groups(&device, &queue, &code, 4096).expect("ran");
        let mut times = Vec::new();
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let got = run_groups(&device, &queue, &code, 4096).expect("ran");
            times.push(t.elapsed().as_secs_f64() * 1e3);
            words = got;
        }
        times.sort_by(f64::total_cmp);
        println!("form {form}: median {:.1} ms (min {:.1}), out[0] {:#010x}", times[2], times[0], words[0]);
    }
}

/// `fma(a, b, +0.0)` against the legacy multiply (`0 * anything = +0`): pairs of every class of
/// float (word 0: pairs where the two differ in bits and the fma is no NaN; word 1: pairs where
/// the fma is a NaN and no factor is a NaN or infinite; words 2 and 3: the first such pair;
/// word 4: NaNs given where the legacy rule gives +0, the pairs a block has to compute again;
/// word 5: negative products below the least float, -0 by the legacy rule and +0 here).
const LEGACY_FMA_SOURCE: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> outb : register(u0);
uint hash(uint x) {
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
uint pick(uint h, uint r) {
    uint sign = h << 31;
    switch (h >> 1 & 15u) {
        case 0: return sign;                                  // zeros
        case 1: return sign | 0x7F800000u;                    // infinities
        case 2: return sign | 0x7FC00000u | (r & 0x3FFFFFu);  // NaNs
        case 3: return sign | (r & 0x7FFFFFu);                // denormals
        case 4: return sign | 0x00800000u | (r & 0xFFFFFFu);  // least normals
        case 5: return sign | 0x7F000000u | (r & 0x7FFFFFu);  // greatest
        case 6: return sign | 0x1F800000u + (r & 0x1FFFFFFu); // products around the least normal
        case 7: return sign | 0x3F800000u;
        default: return r;
    }
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    uint different = 0, strange = 0, again = 0, under = 0;
    for (uint k = 0; k < 4096; k++) {
        uint n = id * 4096u + k;
        uint h = hash(n), r = hash(n ^ 0x9E3779B9u), q = hash(n + 0x3C6EF372u);
        float a = asfloat(pick(h, r)), b = asfloat(pick(h >> 8, q));
        precise float legacy = ((a == 0.0f) | (b == 0.0f)) ? 0.0f : a * b;
#if LOOSE
        // (as the translation's calls are: without the mark `precise` gives)
        float fused = mad(a, b, 0.0f);
#else
        precise float fused = mad(a, b, 0.0f);
#endif
        bool nan = (asuint(fused) & 0x7FFFFFFFu) > 0x7F800000u;
        bool legacy_nan = (asuint(legacy) & 0x7FFFFFFFu) > 0x7F800000u;
        bool finite = (asuint(a) & 0x7F800000u) != 0x7F800000u && (asuint(b) & 0x7F800000u) != 0x7F800000u;
        // a negative product too small for a float: -0 as a product, +0 once 0 is added to it
        bool least = asuint(legacy) == 0x80000000u && asuint(fused) == 0u && a != 0.0f && b != 0.0f;
        under += least;
        bool bad = !nan && !least && asuint(fused) != asuint(legacy), odd = nan && finite;
        different += bad; strange += odd; again += nan && !legacy_nan;
        if (bad || odd) {
            uint was;
            InterlockedCompareExchange(outb[2], 0u, asuint(a), was);
            if (was == 0u) outb[3] = asuint(b);
        }
    }
    uint _;
    InterlockedAdd(outb[0], different, _);
    InterlockedAdd(outb[1], strange, _);
    InterlockedAdd(outb[4], again, _);
    InterlockedAdd(outb[5], under, _);
}
"#;

#[test]
#[ignore = "runs on the host card"]
fn fma_with_zero_is_the_legacy_multiply_of_finite_factors() {
    let (device, queue) = device_and_queue();
    for loose in 0..2u32 {
    let define = format!("LOOSE={loose}");
    let code = compile_source(LEGACY_FMA_SOURCE, &[&define]);
    let words = run_groups(&device, &queue, &code, 1024).expect("ran");
    print!("loose {loose}: ");
    println!("different {}, strange {}, first {:#010x} x {:#010x}, to compute again {}, -0 of an underflow given as +0 {}", words[0], words[1], words[2], words[3], words[4], words[5]);
    assert_eq!(words[1], 0);
    // (unmarked, the compiler may take the zero away: the product, whose zero may be -0)
    assert!(loose == 1 || words[0] == 0);
    assert!(words[4] > 0, "no pair of a zero and an infinity was tried");
    }
}
