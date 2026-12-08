//! `XH_GPU_RT=metal`: the title's `CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`
//! (6d7fe7745ab9c6d8) as a hand-written Metal kernel on the host's own ray structures
//! (`rt_accel`). The kernel is `rt_vbuffer.metal`; what it was written from is
//! `analysis/decoded/work-rt/6d7fe774-part1.md` .. `-part4.md`. This file finds the title's
//! resources for it (the two tables of the program's root signature by the offsets the program
//! itself loads them from, its root constants, and the view heap its alpha test and surface
//! colour pick mesh buffers and textures from) and dispatches it in the title's place.
//!
//! The program traces one reflection ray a pixel of a group's pixel list: rays starting farther
//! than a radius from the camera on the far top level (t355), nearer ones on the near one (t354)
//! and, on a miss, again on the far one from where they leave the radius; near-structure hits
//! are traced once more on t356 for a flag. Root constant 0 picks path A (mode 2, instance mask
//! 0xC5) or path B (modes 0 and 1, mask 0xD5). It writes a record of three words a pixel (u41), a
//! packed side record (u43), the distance (u32.x), the bin image (u36) and the two bin
//! histograms (u42, u40), marks voxel cells (u10) and objects (u50), and in mode 0 the hit's
//! surface colour (u38).

use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceUsage, MTLTexture,
};

use super::draw::table;
use super::exec::Run;
use super::heaps;
use super::record::{DrawCall, RootArgument};
use super::rt_accel;
use super::rt_common::{buffer, is_depth, is_sint, is_stencil, is_uint, texture};
use super::{Buffer, Host, Texture};

pub(super) const HASH: &str = "6d7fe7745ab9c6d8";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_vbuffer.metal")
);

/// The kernel's group: the console's wave of 32, one dimension (v0 is the thread index).
const GROUP: [u32; 3] = [32, 1, 1];

/// Counters the kernel adds to (see `stats_line`).
const STATS: usize = 30;

/// The textures the program reads as one float that may be depth views on Metal, in the order
/// of the variant bits: t331, t59, t396, t101, t102 (the kernel's `D331` .. `D102`).
const DEPTH_DEFINES: [&str; 5] = ["D331", "D59", "D396", "D101", "D102"];

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Kernels {
    /// One pipeline a combination of depth views (compiled when first needed; None: it does not compile).
    pipelines: Mutex<HashMap<u32, Option<Pipeline>>>,
    stats: Buffer,
    /// One zero texel, bound where the title leaves a texture's descriptor empty because the
    /// path that reads it is switched off (the screen test's four textures with b500 dword 3 = 0).
    blank: Texture,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

fn compile(host: &Host, variant: u32) -> Option<Pipeline> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (The program tests origins and directions for NaN and infinity, and its arithmetic is
    // IEEE: no fast math.)
    opts.setMathMode(MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, text) = super::rt_common::prepare(SOURCE);
    opts.setMathMode(mode);
    let mut source = String::new();
    for (bit, name) in DEPTH_DEFINES.iter().enumerate() {
        if variant & (1 << bit) != 0 {
            source.push_str(&format!("#define {name} 1\n"));
        }
    }
    source.push_str(&super::direct::kernel_source(&text));
    let lib: Retained<ProtocolObject<dyn MTLLibrary>> = match host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
    {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: the vbuffer kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_raytrace_vbuffer"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the vbuffer kernel: {}",
                e.localizedDescription()
            );
            None
        }
    }
}

fn kernels(host: &Host) -> Option<&'static Kernels> {
    static CACHE: OnceLock<Option<Kernels>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let stats = super::Shared(host.device.newBufferWithLength_options(
                STATS * 4,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )?);
            // SAFETY: a plain 2D texture of one texel, filled from four bytes.
            let blank = unsafe {
                use objc2_metal::{
                    MTLOrigin, MTLPixelFormat, MTLRegion, MTLSize, MTLStorageMode,
                    MTLTextureDescriptor, MTLTextureUsage,
                };
                let d =
                    MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                        MTLPixelFormat::RGBA8Unorm,
                        1,
                        1,
                        false,
                    );
                d.setUsage(MTLTextureUsage::ShaderRead);
                d.setStorageMode(MTLStorageMode::Shared);
                let t = host.device.newTextureWithDescriptor(&d)?;
                let one = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                };
                let zero = [0u8; 4];
                t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    one,
                    0,
                    NonNull::new(zero.as_ptr().cast_mut().cast())?,
                    4,
                );
                super::Shared(t)
            };
            Some(Kernels {
                pipelines: Mutex::new(HashMap::new()),
                stats,
                blank,
            })
        })
        .as_ref()
}

fn pipeline(host: &Host, k: &Kernels, variant: u32) -> Option<Pipeline> {
    let mut map = k.pipelines.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(variant)
        .or_insert_with(|| compile(host, variant))
        .clone()
}

/// The kernel's `Args` (`rt_vbuffer.metal`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    rc0: u32,
    rc2: u32,
    rc3: u32,
    b405: u32,
    f405: u32,
    b408: u32,
    f408: u32,
    b16: u32,
    b17: u32,
    b12t: u32,
    n339: u32,
    b0: u32,
    n347: u32,
    n340: u32,
    n341: u32,
    n346: u32,
    bb12: u32,
    b13: u32,
    n10: u32,
    f10: u32,
    n50: u32,
    n41: u32,
    f41: u32,
    n43: u32,
    f43: u32,
    n42: u32,
    n40: u32,
    nheap: u32,
    nmeta355: u32,
    nmeta354: u32,
    ndbg: u32,
    pad: u32,
}

pub(crate) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// The DXGI format of the buffer view at `handle` (0: a structured or raw view).
fn view_format(handle: u64) -> Option<u32> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => Some(d[0]),
        View::Shader(_, None) | View::Unordered(_, _, None) => Some(0),
        View::Placed(_, _, d) => Some(d[0]),
        _ => None,
    }
}

/// Whether the view's dword loads / stores / 32-bit atomics are plain words: a structured or
/// raw view, or one 32-bit channel (R32_TYPELESS, R32_FLOAT, R32_UINT, R32_SINT).
fn one_word(handle: u64) -> bool {
    matches!(view_format(handle), Some(0 | 39 | 41 | 42 | 43))
}

/// The formats `rt_common.metal`'s `load_format_x` / `store_format_x` convert as the console does.
fn typed(handle: u64) -> Option<u32> {
    let f = view_format(handle)?;
    matches!(f, 0 | 39 | 41 | 42 | 43 | 54 | 56 | 57 | 61 | 62).then_some(f)
}

/// The bytes of an element of a view of DXGI format `format` (`load_format_x`'s formats).
fn element(format: u32) -> u64 {
    match format {
        54 | 56 | 57 => 2,
        61 | 62 => 1,
        _ => 4,
    }
}

/// The elements of `size` bytes the view at `handle` holds.
fn count(handle: u64, size: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = kernels(host).ok_or("vbuffer: the kernel is not there")?;
    let root = record.root();
    // T4 = user data 4 = root table 0; T5 = user data 5 = root table 1; b500 = user data 6 =
    // root constants (slot 2), dwords 0 (mode), 2 and 3 read; the ResourceHeap = user data 10
    // (part 1, inputs).
    let t4 = table(root, 0).ok_or("vbuffer: no root table 0")?;
    let t5 = table(root, 1).ok_or("vbuffer: no root table 1")?;
    let rc = match root.0.get(2) {
        Some(RootArgument::Constants(w)) if w.len() >= 4 => [w[0], w[2], w[3]],
        _ => return Err("vbuffer: no root constants b500 (4 dwords)"),
    };
    let heap = record.state.heaps[0];
    let h4 = |dword: u64| t4 + dword * 4;
    let h5 = |dword: u64| t5 + dword * 4;

    let tlas = |handle: u64,
                none: &'static str,
                unbuilt: &'static str|
     -> Result<std::sync::Arc<rt_accel::RtTlasEntry>, &'static str> {
        let va = rt_accel::tlas_va_from_handle(handle).ok_or(none)?;
        rt_accel::get_tlas(va).ok_or(unbuilt)
    };
    let t355 = tlas(
        h5(8),
        "vbuffer: no address of t355 (far)",
        "vbuffer: t355 (far) is not built yet",
    )?;
    let t354 = tlas(
        h5(32),
        "vbuffer: no address of t354 (near)",
        "vbuffer: t354 (near) is not built yet",
    )?;
    let t356 = tlas(
        h5(56),
        "vbuffer: no address of t356",
        "vbuffer: t356 is not built yet",
    )?;
    let meta355 = t355
        .instance_meta
        .clone()
        .ok_or("vbuffer: t355 has no instance records")?;
    let meta354 = t354
        .instance_meta
        .clone()
        .ok_or("vbuffer: t354 has no instance records")?;

    // Views read and written by whole dwords at an element (structured), atomics on words.
    for (handle, what) in [
        (
            h4(144),
            "vbuffer: t339 (materials) is not a structured view",
        ),
        (h5(40), "vbuffer: t340 is not a structured view"),
        (h5(0), "vbuffer: t341 is not a structured view"),
        (h4(8), "vbuffer: t346 is not a structured view"),
        (h5(104), "vbuffer: u50 is not a structured view"),
    ] {
        if view_format(handle) != Some(0) {
            return Err(what);
        }
    }
    for (handle, what) in [
        (h4(160), "vbuffer: t347 is not a buffer of 32-bit words"),
        (h5(88), "vbuffer: u42 is not a buffer of 32-bit words"),
        (h5(120), "vbuffer: u40 is not a buffer of 32-bit words"),
    ] {
        if !one_word(handle) {
            return Err(what);
        }
    }
    let ty = |handle: u64, what: &'static str| typed(handle).ok_or(what);
    let f405 = ty(
        h5(16),
        "vbuffer: t405 is a typed view of a format the kernel has no load for",
    )?;
    let f408 = ty(
        h5(24),
        "vbuffer: t408 is a typed view of a format the kernel has no load for",
    )?;
    let f10 = ty(
        h5(96),
        "vbuffer: u10 is a typed view of a format the kernel has no store for",
    )?;
    let f41 = ty(
        h5(128),
        "vbuffer: u41 is a typed view of a format the kernel has no store for",
    )?;
    let f43 = ty(
        h5(112),
        "vbuffer: u43 is a typed view of a format the kernel has no store for",
    )?;

    // The textures, all looked up before any is judged, so that one refusal names every one
    // that is missing. The four the screen test alone reads (0x9738-0x9b78, entered only with
    // b500 dword 3 != 0) may be left empty by the title while that test is off: the kernel
    // never reads them then, and gets the blank texel in their place.
    let screen_test = rc[2] != 0;
    let names = [
        "u37 (VBuffer)",
        "t331 (linear depth)",
        "t59 (depth)",
        "t410 (screen normals)",
        "t212 (motion)",
        "t396 (previous depth)",
        "t101",
        "t102",
        "u38 (colour)",
        "u32 (distance)",
        "u36 (bins)",
    ];
    let handles = [
        h5(160),
        h5(80),
        h4(752),
        h5(72),
        h4(528),
        h5(64),
        h4(1000),
        h4(608),
        h5(136),
        h5(144),
        h5(152),
    ];
    let screen_only = [
        false, false, true, true, true, true, false, false, false, false, false,
    ];
    let mut found: Vec<Option<Texture>> = handles.iter().map(|&h| texture(run, heap, h)).collect();
    // A texture the program only reads, at a slot the title has put no view in or a view of
    // no resource (the null view of Direct3D 12, which reads as zero: run gm_native8, t410 =
    // Shader(0, R32_UINT 2D) with the screen test on): the blank texel, said once in the log,
    // never silently. A slot with a view of a resource the host gives no texture for is a
    // refusal, with the view as the title described it.
    let reads_only = [
        false, true, true, true, true, true, true, true, false, false, false,
    ];
    let null_view = |handle: u64| {
        matches!(
            crate::descriptor::view(handle),
            None | Some(crate::descriptor::View::Shader(0, _))
        )
    };
    let empty_slot: Vec<bool> = (0..names.len())
        .map(|i| found[i].is_none() && reads_only[i] && null_view(handles[i]))
        .collect();
    let missing: Vec<String> = (0..names.len())
        .filter(|&i| found[i].is_none() && !empty_slot[i] && (screen_test || !screen_only[i]))
        .map(|i| format!("{} = {:x?}", names[i], crate::descriptor::view(handles[i])))
        .collect();
    let blanks: Vec<&str> = (0..names.len())
        .filter(|&i| empty_slot[i])
        .map(|i| names[i])
        .collect();
    if !missing.is_empty() || !blanks.is_empty() {
        static SAID: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        let line = format!(
            "no texture for {missing:?}; null views, read as zero: {blanks:?}; b500 = {rc:x?}"
        );
        let mut said = SAID
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if said.insert(line.clone()) {
            eprintln!("[xhost] rt-metal: vbuffer textures: {line}");
        }
    }
    if !missing.is_empty() {
        return Err("vbuffer: a texture the program reads is missing (named in the log)");
    }
    let mut next = found
        .iter_mut()
        .map(|t| t.take().unwrap_or_else(|| kernels.blank.clone()));
    let mut tex = || next.next().expect("eleven textures");
    let (u37, t331, t59, t410, t212, t396, t101, t102, u38, u32t, u36) = (
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
        tex(),
    );
    let int = |t: &Texture| {
        let f = t.pixelFormat();
        is_uint(f) || is_sint(f) || is_stencil(f)
    };
    if !is_uint(u37.pixelFormat()) || is_stencil(u37.pixelFormat()) {
        return Err("vbuffer: the VBuffer image u37 is no unsigned integer color texture");
    }
    if !is_uint(u38.pixelFormat())
        || !is_uint(u36.pixelFormat())
        || is_stencil(u38.pixelFormat())
        || is_stencil(u36.pixelFormat())
    {
        return Err(
            "vbuffer: the colour (u38) or bin (u36) image is no unsigned integer color texture",
        );
    }
    if [&t331, &t59, &t396, &t101, &t102].into_iter().any(int) {
        return Err(
            "vbuffer: a depth read as float (t331, t59, t396, t101, t102) is an integer texture",
        );
    }
    if [&t410, &t212, &u32t]
        .into_iter()
        .any(|t| int(t) || is_depth(t.pixelFormat()))
    {
        return Err("vbuffer: t410, t212 or u32 is no float color texture");
    }
    let mut variant = 0u32;
    for (bit, t) in [&t331, &t59, &t396, &t101, &t102].into_iter().enumerate() {
        if is_depth(t.pixelFormat()) {
            variant |= 1 << bit;
        }
    }
    let pipeline =
        pipeline(host, kernels, variant).ok_or("vbuffer: the kernel's variant does not compile")?;

    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes).ok_or(concat!("vbuffer: no buffer ", $what))?
        };
    }
    let b_t405 = buf!(h5(16), 4, false, "t405 (group headers)");
    let b_t408 = buf!(h5(24), 4, false, "t408 (pixels)");
    let b_t16 = buf!(h5(48), 288, false, "t16 (view)");
    let b_b17 = buf!(h4(1032), 780, false, "b17");
    let b_t12 = buf!(h4(200), 2044, false, "t12");
    let b_t339 = buf!(h4(144), 116, false, "t339 (materials)");
    let b_b0 = buf!(h5(168), 416, false, "b0");
    let b_t347 = buf!(h4(160), 4, false, "t347 (heights)");
    let b_t340 = buf!(h5(40), 64, false, "t340");
    let b_t341 = buf!(h5(0), 64, false, "t341");
    let b_t346 = buf!(h4(8), 68, false, "t346");
    let b_b12 = buf!(h4(1056), 2840, false, "b12");
    let b_t13 = buf!(h4(224), 884, false, "t13");
    let b_u10 = buf!(h5(96), 4, true, "u10 (grid B)");
    let b_u50 = buf!(h5(104), 8, true, "u50 (object marks)");
    let b_u41 = buf!(h5(128), 4, true, "u41 (ray records)");
    let b_u43 = buf!(h5(112), 4, true, "u43");
    let b_u42 = buf!(h5(88), 4, true, "u42 (list A histogram)");
    let b_u40 = buf!(h5(120), 4, true, "u40 (list B histogram)");

    let mut args = Args {
        rc0: rc[0],
        rc2: rc[1],
        rc3: rc[2],
        b405: count(h5(16), 1),
        f405,
        b408: count(h5(24), 1),
        f408,
        b16: count(h5(48), 1),
        b17: count(h4(1032), 1),
        b12t: count(h4(200), 1),
        n339: count(h4(144), 116),
        b0: count(h5(168), 1),
        n347: count(h4(160), 4),
        n340: count(h5(40), 64),
        n341: count(h5(0), 64),
        n346: count(h4(8), 68),
        bb12: count(h4(1056), 1),
        b13: count(h4(224), 1),
        n10: count(h5(96), element(f10)),
        f10,
        n50: count(h5(104), 8),
        n41: count(h5(128), element(f41)),
        f41,
        n43: count(h5(112), element(f43)),
        f43,
        n42: count(h5(88), 4),
        n40: count(h5(120), 4),
        nheap: 0,
        nmeta355: t355.instance_count,
        nmeta354: t354.instance_count,
        ndbg: 0,
        pad: 0,
    };

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(&call);
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    // The material records name mesh buffers and textures by heap index (the alpha test, the
    // mode-0 vertex colours): the heap's views made current and named for this pass.
    let Some(mirror) = run.native_heap(&encoder, record) else {
        run.end_native_pass(0);
        return Err("vbuffer: no view heap");
    };
    args.nheap = mirror.count();
    // The test hook's buffer: length 0 in the title's dispatch, never written.
    let dbg = &kernels.stats;
    let bound = Bound {
        tlases: [&t355, &t354, &t356],
        metas: [&meta355, &meta354],
        buffers: [
            &b_t405, &b_t408, &b_t16, &b_b17, &b_t12, &b_t339, &b_b0, &b_t347, &b_t340, &b_t341,
            &b_t346, &b_b12, &b_t13, &b_u10, &b_u50, &b_u41, &b_u43, &b_u42, &b_u40,
        ],
        heap: &mirror.buffer,
        dbg,
        textures: [
            &u37, &t331, &t59, &t410, &t212, &t396, &t101, &t102, &u38, &u32t, &u36,
        ],
        args,
    };
    encode(&encoder, &pipeline, kernels, &bound);
    call.dispatch(&encoder, GROUP);
    run.end_native_pass(super::exec::SCOPE_ALL);
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// How the title issued its last dispatch of the program (for the `rt-metal` line).
static LAST_CALL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn note_call(call: &super::draw::NativeCall) {
    use super::draw::NativeCall;
    let text = match call {
        NativeCall::Groups(list, threads) => {
            format!("{:?}{}", list, if *threads { " (threads)" } else { "" })
        }
        NativeCall::Indirect { commands, .. } => {
            format!("indirect, bounded on the GPU: {commands} record(s)")
        }
    };
    *LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

/// For the `[xhost] rt-metal` line: the kernel's own counters since the start.
pub(super) fn stats_line() -> String {
    use objc2_metal::MTLBuffer as _;
    let Some(host) = super::host() else {
        return String::new();
    };
    let Some(k) = kernels(host) else {
        return "no kernel".to_owned();
    };
    // SAFETY: the buffer holds STATS words; the GPU may be adding to them (a count read a little early).
    let w: [u32; STATS] = unsafe {
        k.stats
            .contents()
            .as_ptr()
            .cast::<[u32; STATS]>()
            .read_volatile()
    };
    let last = LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    format!(
        "last call {last}; dispatches={} lanes={} traced={} path_a_rays={} path_b_rays={} far={} far_hits={} near={} near_hits={} retries={} retry_hits={} not_finite={} non_opaque={} non_opaque_committed={} alpha_tests={} alpha_accepted={} screen_resolved={} t3_rays={} t3_commits={} t3_flags={} u41_ray_records={} u41_screen_records={} u43_stores={} u32_stores={} u36_stores={} u38_stores={} u10_water_marks={} u10_grid_marks={} u50_marks={} u42_adds={} u40_adds={}",
        DISPATCHES.load(Ordering::Relaxed),
        w[0],
        w[1],
        w[2],
        w[3],
        w[4],
        w[5],
        w[6],
        w[7],
        w[8],
        w[9],
        w[10],
        w[11],
        w[12],
        w[13],
        w[14],
        w[15],
        w[16],
        w[17],
        w[18],
        w[19],
        w[20],
        w[21],
        w[22],
        w[23],
        w[24],
        w[25],
        w[26],
        w[27],
        w[28],
        w[29]
    )
}

/// What the kernel is given, in the order of its arguments.
struct Bound<'a> {
    /// t355 (far), t354 (near), t356.
    tlases: [&'a rt_accel::RtTlasEntry; 3],
    /// The instance records of t355 and t354 (t356's hits are not read past their t and face).
    metas: [&'a Buffer; 2],
    /// t405, t408, t16, b17, t12, t339, b0, t347, t340, t341, t346, b12, t13, u10, u50, u41, u43,
    /// u42, u40: buffer and offset.
    buffers: [&'a (Buffer, usize); 19],
    /// The view heap's entries (`heaps::Mirror::buffer`).
    heap: &'a Buffer,
    /// The test hook's buffer (any buffer when `args.ndbg` is 0).
    dbg: &'a Buffer,
    /// u37, t331, t59, t410, t212, t396, t101, t102, u38, u32, u36.
    textures: [&'a Texture; 11],
    args: Args,
}

/// Sets the kernel and everything it reads and writes on `encoder` (the heap's resources are
/// named by `Run::native_heap`).
fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &Pipeline,
    kernels: &Kernels,
    bound: &Bound<'_>,
) {
    encoder.setComputePipelineState(pipeline);
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        for (index, t) in bound.tlases.into_iter().enumerate() {
            encoder.setAccelerationStructure_atBufferIndex(Some(&t.accel), index);
            encoder.useResource_usage(ProtocolObject::from_ref(&*t.accel), MTLResourceUsage::Read);
        }
        for (index, m) in bound.metas.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(m), 0, 3 + index);
        }
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, 5 + index);
        }
        encoder.setBuffer_offset_atIndex(Some(bound.heap), 0, 24);
        encoder.setBytes_length_atIndex(NonNull::from(&bound.args).cast(), size_of::<Args>(), 25);
        encoder.setBuffer_offset_atIndex(Some(&kernels.stats), 0, 26);
        encoder.setBuffer_offset_atIndex(Some(bound.dbg), 0, 27);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
    }
    for t in bound.tlases {
        t.use_blases(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::Shared;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLPixelFormat,
        MTLRegion, MTLResource, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor,
        MTLTextureUsage,
    };

    /// Serializes GPU tests that read deltas of the shared `kernels.stats` counter buffer.
    static STATS_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// The kernel is Metal: it compiles and makes a pipeline on this machine's GPU, with every
    /// float read a color texture and with every one a depth texture.
    #[test]
    fn rt_vbuffer_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(compile(host, 0).is_some(), "the kernel does not compile");
        assert!(
            compile(host, 31).is_some(),
            "the kernel's all-depth variant does not compile"
        );
    }

    fn buf(host: &Host, bytes: usize, set: &[(usize, u32)], fill: u32) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        // SAFETY: inside the buffer (whole words; the callers' offsets are below its length).
        unsafe {
            let p = b.contents().as_ptr().cast::<u32>();
            for i in 0..bytes.max(16) / 4 {
                p.add(i).write(fill);
            }
            for &(at, word) in set {
                b.contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<u32>()
                    .write_unaligned(word);
            }
        }
        (Shared(b), 0)
    }

    fn dword(b: &(Buffer, usize), index: usize) -> u32 {
        // SAFETY: inside the buffer.
        unsafe {
            b.0.contents()
                .as_ptr()
                .cast::<u32>()
                .add(index)
                .read_unaligned()
        }
    }

    /// An 8 x 8 2D texture of `size`-byte texels, texel (x, y) = `texel(x, y)`, readable and writable.
    fn tex(
        host: &Host,
        format: MTLPixelFormat,
        size: usize,
        texel: impl Fn(usize, usize) -> Vec<u8>,
    ) -> Texture {
        let (w, h) = (8usize, 8usize);
        // SAFETY: a plain 2D texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, w, h, false,
            )
        };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = host.device.newTextureWithDescriptor(&d).expect("a texture");
        let mut bytes = Vec::with_capacity(w * h * size);
        for y in 0..h {
            for x in 0..w {
                let b = texel(x, y);
                assert_eq!(b.len(), size);
                bytes.extend(b);
            }
        }
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: whole rows of the texel's size.
        unsafe {
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                all,
                0,
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                size * w,
            )
        };
        Shared(t)
    }

    /// The 8 x 8 texels of `t`, `words` 32-bit words each.
    fn texels(t: &Texture, words: usize) -> Vec<u32> {
        let mut out = vec![0u32; 64 * words];
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        };
        // SAFETY: the vector holds the whole level.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                8 * 4 * words,
                all,
                0,
            )
        };
        out
    }

    struct Mesh {
        verts: Vec<[f32; 3]>,
        indices: Vec<u32>,
        opaque: bool,
    }

    fn spec(m: &Mesh) -> RtGeometrySpec {
        RtGeometrySpec {
            kind: 0,
            flags: u32::from(m.opaque),
            transform_va: 0,
            index_format: 42,
            vertex_format: 6,
            index_count: m.indices.len() as u32,
            vertex_count: m.verts.len() as u32,
            index_va: m.indices.as_ptr() as u64,
            vertex_va: m.verts.as_ptr() as u64,
            vertex_stride: 12,
        }
    }

    /// The square x0..x1, y0..y1 in the plane z: vertices BL, TL, TR, BR. `up`: triangles
    /// (BL, TL, TR), (BL, TR, BR): normal -z, a front face for rays going +z (a back face for -z
    /// rays); else (BL, BR, TR) below the diagonal BL-TR and (BL, TR, TL) above it: normal +z, a
    /// front face for rays going -z (rt_accel's test: a front face's normal points back at the
    /// ray's origin).
    fn square(x0: f32, x1: f32, y0: f32, y1: f32, z: f32, up: bool, opaque: bool) -> Mesh {
        let verts = vec![[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]];
        let indices = if up {
            vec![0, 1, 2, 0, 2, 3]
        } else {
            vec![0, 3, 2, 0, 2, 1]
        };
        Mesh {
            verts,
            indices,
            opaque,
        }
    }

    /// One triangle (BL, TR, TL) = ((-1,-3), (3,1), (-1,1)) at z (normal +z), non-opaque.
    fn tri(z: f32) -> Mesh {
        Mesh {
            verts: vec![[-1.0, -3.0, z], [3.0, 1.0, z], [-1.0, 1.0, z]],
            indices: vec![0, 1, 2],
            opaque: false,
        }
    }

    /// An instance node: the 3x4 row-major ObjectToWorld `m`, InstanceID `id`, mask, contribution.
    fn instance(m: [f32; 12], id: u32, mask: u32, contrib: u32, blas: u64) -> [u8; 64] {
        let mut inst = [0u8; 64];
        for (i, f) in m.iter().enumerate() {
            inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(id | mask << 24).to_le_bytes());
        inst[52..56].copy_from_slice(&contrib.to_le_bytes());
        inst[56..64].copy_from_slice(&blas.to_le_bytes());
        inst
    }

    fn moved(tz: f32) -> [f32; 12] {
        [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., tz]
    }

    fn blas_build(va: u64, meshes: &[Mesh]) -> RtBuild {
        RtBuild {
            dest_va: va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: meshes.len() as u32,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: meshes.iter().map(spec).collect(),
            postbuild: Vec::new(),
        }
    }

    fn tlas_build(va: u64, instances: &[[u8; 64]]) -> RtBuild {
        RtBuild {
            dest_va: va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: instances.len() as u32,
            descs_layout: 0,
            instance_descs_va: instances.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        }
    }

    /// Seven lanes of one group (t405 header: count 7, base 0; lanes 7..31 have no entry), on a
    /// view (t16) that puts pixel x = 0 on the axis: dw19 = 1/4, dw4 = 2, dw6 = 1.5, dw12 = 1 give
    /// the view ray r = (2 ndcX + 1.5, 0, 1), ndcX = 0.5 (x + 0.5) - 1: r = (0, 0, 1) at x = 0,
    /// (1, 0, 1) at x = 1. b17's A and B words are equal (8.0) in every mode: no pixel scaling;
    /// the record index is p = 8 y + x. Every VBuffer word u37 is 0x80ffffff: bit 31 set, the
    /// octahedral corner (4095, 4095) -> ou = ov = 1 exactly (4095 * 0x39800801 rounds to 1.0),
    /// nz = -1, tt = 1: N = (0, 0, -1); bits 26-30 clear (alpha testing off: aflag = 0; T3 not
    /// gated off). V = -r / |r|; R = 2 (V . N) N - V.
    ///
    /// x = 0: V = (0, 0, -1), R = (0, 0, -1); P = (0, 0, depth), O = P - 5e-4 P.
    /// t12: R = 10 (dw498), grid B empty (no cells: no u10 marks).
    ///
    /// Scene. t355 (far): F0 the square (-1..3, -3..1) at z = 40 (contribution 5, mask 0xFF), F1
    /// the same at z = -20 (contribution 7), F2 the same at z = 45 with mask 0x02 (outside 0xC5 and
    /// 0xD5), F3 the rotated and scaled instance: rows (1,0,0,0), (0,0,-1,0), (0,2,0,13) over the
    /// triangle a (-1,1,2), b (3,1,-2), c (-1,1,-2): world a' (-1,-2,15), b' (3,2,15), c' (-1,2,15)
    /// (contribution 30). t354 (near): N0 the square at z = 2 (contribution 20), N1 (InstanceID
    /// 5, contribution 10) four non-opaque triangles (BL, TR, TL) at z = 3.5, 3.0, 2.5, 2.2,
    /// geometries 0..3: material words t339[10] = 0x200, [11] = 0x800, [12] = 0x4000 (0x3c000
    /// class), [13] = 0 (committed). t356: the square (-2..6, -2..2) at z = 3 wound for +z rays
    /// (a back face for -z rays) and at z = 2.5 wound for -z rays (a front face).
    ///
    /// Barycentrics: (0, 0) on (BL, TR, TL) is (-1,-3) + u (4,4) + v (0,4): u = 0.25, v = 0.5; on
    /// the squares (0, 0) is above the diagonal: triangle 1, the same (0.25, 0.5). On F3: (0, 0) =
    /// w a' + u b' + v c': y: -2w + 2u + 2v = 0, w = 0.5; x: -0.5 + 3u - (0.5 - u) = 0: u = v = 0.25.
    /// 2047 * 0.25 = 511.75 -> 511, 2047 * 0.5 = 1023.5 -> 1023.
    /// Normals (per-primitive data, cross(P0 - P2, P1 - P2)): every square / triangle hit: +z;
    /// F3: n = (0, 1, 0) (cross((0,0,4), (4,0,0))), world (rows) (0, 0, 2): not renormalised,
    /// facing back along the -z ray. Every hit is a front face (sign +1).
    ///
    /// lane 0, p0 (0,0) depth 50: O.z = 50 - 0.025 = 49.975 > 10: FAR on t355; F2 left out by the
    ///   mask; F0 hit at t = 9.975, triangle 1, InstanceIndex 0, geometry 0. v21 = 31 (no 0x200).
    ///   f16(9.975) = 9.9765625 = 0x48fd. A = 31 << 27 | 1023 << 16 | 0x48fd = 0xfbff48fd; B = 0;
    ///   C = hit | front | far | 1 << 11 | 511 = 0xe00009ff; u43 = 0. Bin: hg = 0 + 5, M = 0, b500
    ///   dw2 = 0: list B 5. t339[5].dw1 = 0x208 (bit 9, not 0x110): object mark from t341 (far)
    ///   [InstanceIndex 0].dw12 = 0x40000c00: bit 30, oi = bit 10.. = 3: u50[3] = (t346[3].dw6
    ///   0xabcd, b17 dw194 0x777). Mode 0: M1 & 0x130 = 0, M1 & 8: the constant K = t339[5].dw22
    ///   = 0xc0000100: e = 24 (scale 1), x magnitude 256: C = (256, 0, 0). Encoded: mx = 256, E =
    ///   (0x43800000 + 0x07804000) & 0x7f800000 = 0x4b000000, ex = (E << 4) + 0x10000000 =
    ///   0xc0000000, qx = bits(2^23 + 256) & 0x1fe = 0x100, qy = qz = 0: u38 = 0xc0000100.
    /// lane 1, p8 (0,1) depth 5: O.z = 4.9975, NEAR on t354: candidates (from O) 0x200 at 1.4975
    ///   (v21 = InstanceID 5), 0x800 at 1.9975 (id + 1 = 6), 0x4000 at 2.4975 (rec 10 + 2 = 12,
    ///   prim 0: packed 12 | 0x4000 = 0x400c), M = 0 at 2.7975: committed (N0 at 2.9975 behind).
    ///   All three records lie in front of the hit: v22 = 0x400c, v21 = 5, v42 = 6.
    ///   f16(2.7975) = 2.796875 = 0x4198. A = 5 << 27 | 1023 << 16 | 0x4198 = 0x2bff4198;
    ///   B = InstanceIndex 1 << 17 | 6 << 10 | geometry 3 = 0x00021803. T3 (near hit, bit 28
    ///   clear, depth < 500): back face at tB = 1.9975, front face at 2.4975 (or none, the order
    ///   the query meets them): (0.1 + 2.7975 > tF) && (2.6975 < 1.9975) fails; tB < tF and
    ///   1.9975 >= 2.7975 - 2: flag. C = hit | front | flag | 0 << 11 | 511 = 0xd00001ff.
    ///   Bin 10 + 3 = 13. Mode 0: K = t339[13].dw22 = 0xc8000007: sign x, magnitude 6, e = 25:
    ///   C = (-12, 0, 0): E = (0x41400000 + 0x07804000) & 0x7f800000 = 0x48800000, ex =
    ///   0x98000000, qx = bits(2^18 + 12) & 0x1fe = 0x180, sign 1: u38 = 0x98000181.
    /// lane 2, p16 (0,2) depth 1.5: O.z = 1.49925, NEAR: everything in t354 lies above: miss.
    ///   Sphere: od = -1.49925, |O|^2 - 100 = -97.75225, tsph = sqrt(2.24775 + 97.75225) + 1.49925
    ///   = 11.49925; retry on t355 from z = -10 over [0, 9988.5): F1 at t = 10. Distance tsph + t
    ///   = 21.49925, f16 21.5 = 0x4d60. A = 31 << 27 | 1023 << 16 | 0x4d60 = 0xfbff4d60; B = 1 << 17
    ///   = 0x00020000; C = hit | front | far (the retry) | 1 << 11 | 511 = 0xe00009ff (no T3: from
    ///   t355). Bin 7; u38 0 (K = 0).
    /// lane 3, p24 (0,3) depth 20: O.z = 19.99, FAR on t355: F3 at t = 4.99 (F0, F2 behind).
    ///   f16(4.99) = 4.98828125 = 0x44fd. A = 31 << 27 | 511 << 16 | 0x44fd = 0xf9ff44fd; B = 3 <<
    ///   17 = 0x00060000; C = hit | front | far | 0 | 511 = 0xe00001ff. Bin 30; u38 0. Normal (0, 0, 2).
    /// lane 4, p1 (1,0) depth 5: r = (1, 0, 1), R = (1, 0, -1) / sqrt 2, O = (4.9975, 0, 4.9975),
    ///   |O| = 7.07: NEAR; at z = 2 the ray is at x = 7.995: misses t354. Sphere exit
    ///   (10.0, 0, -0.005), the retry runs off to x = 30 at z = -20: misses. The miss record: A =
    ///   31 << 27 | f16(-1.0) & 0x7fff = 0xf8003c00 (path A v43 = (10000 <= retry t 9992.9): 0;
    ///   path B v43 = (10000 <= that t): 0), B = -1 << 17 | 0x3ff = 0xfffe03ff, C = (-1 << 11) &
    ///   0x0ffff800 = 0x0ffff800. Distance -1.0. Bin: b17 dw156 = 77.
    /// lane 5 (2,0): VBuffer word 0xffffffff: nothing. lane 6 (3,0): bit 29 set: nothing.
    ///
    /// Both paths give the same records here (path B tests 0x200 first, its masks 0x3fff: the
    /// same results for these materials); only mode 0 writes u38.
    #[test]
    fn rt_vbuffer_far_near_retry_miss_and_rotated_hits() {
        let _guard = STATS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernels = kernels(host).expect("the kernel");
        let pso = pipeline(host, kernels, 0).expect("the kernel's pipeline");

        let blas_s = [square(-1.0, 3.0, -3.0, 1.0, 0.0, false, true)];
        let blas_r = [Mesh {
            verts: vec![[-1.0, 1.0, 2.0], [3.0, 1.0, -2.0], [-1.0, 1.0, -2.0]],
            indices: vec![0, 1, 2],
            opaque: true,
        }];
        let blas_n = [tri(3.5), tri(3.0), tri(2.5), tri(2.2)];
        let blas_t = [
            square(-2.0, 6.0, -2.0, 2.0, 3.0, true, true),
            square(-2.0, 6.0, -2.0, 2.0, 2.5, false, true),
        ];
        let mut mem: Vec<Vec<u8>> = (0..7).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_s, va_r, va_n, va_t, va_far, va_near, va_356) =
            (va[0], va[1], va[2], va[3], va[4], va[5], va[6]);
        let far_inst = [
            instance(moved(40.0), 0x11, 0xff, 5, va_s),
            instance(moved(-20.0), 0x12, 0xff, 7, va_s),
            instance(moved(45.0), 0x13, 0x02, 9, va_s),
            instance(
                [1., 0., 0., 0., 0., 0., -1., 0., 0., 2., 0., 13.],
                0x14,
                0xff,
                30,
                va_r,
            ),
        ];
        let near_inst = [
            instance(moved(2.0), 0x21, 0xff, 20, va_s),
            instance(moved(0.0), 5, 0xff, 10, va_n),
        ];
        let t356_inst = [instance(moved(0.0), 0x31, 0x01, 0, va_t)];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_s, &blas_s),
            blas_build(va_r, &blas_r),
            blas_build(va_n, &blas_n),
            blas_build(va_t, &blas_t),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        for b in [
            tlas_build(va_far, &far_inst),
            tlas_build(va_near, &near_inst),
            tlas_build(va_356, &t356_inst),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        let t355 = rt_accel::get_tlas(va_far).unwrap();
        let t354 = rt_accel::get_tlas(va_near).unwrap();
        let t356 = rt_accel::get_tlas(va_356).unwrap();
        let (meta355, meta354) = (
            t355.instance_meta.clone().unwrap(),
            t354.instance_meta.clone().unwrap(),
        );

        let f = |x: f32| x.to_bits();
        let px = |x: u32, y: u32| x | y << 16;
        let t405 = buf(host, 16, &[(0, 7 << 27)], 0);
        let t408 = buf(
            host,
            64,
            &[
                (0, px(0, 0)),
                (4, px(0, 1)),
                (8, px(0, 2)),
                (12, px(0, 3)),
                (16, px(1, 0)),
                (20, px(2, 0)),
                (24, px(3, 0)),
                (28, px(5, 5)),
            ],
            0,
        );
        let t16 = buf(
            host,
            288,
            &[
                (0x4c, f(0.25)),
                (0x50, f(0.125)),
                (0x10, f(2.0)),
                (0x18, f(1.5)),
                (0x30, f(1.0)),
            ],
            0,
        );
        let b17 = buf(
            host,
            1024,
            &[
                (0, f(8.0)),
                (16, f(8.0)),
                (32, f(8.0)),
                (48, f(8.0)),
                (64, f(8.0)),
                (80, f(8.0)),
                (156 * 4, 77),
                (180 * 4, f(0.1)),
                (181 * 4, f(2.0)),
                (188 * 4, 88),
                (194 * 4, 0x777),
            ],
            0,
        );
        let t12 = buf(host, 2048, &[(0x7c8, f(10.0))], 0);
        let m = |r: usize, dw: usize| r * 116 + dw * 4;
        let t339 = buf(
            host,
            116 * 32,
            &[
                (m(5, 1), 0x208),
                (m(5, 22), 0xc000_0100),
                (m(7, 1), 8),
                (m(30, 1), 8),
                (m(20, 1), 8),
                (m(10, 0), 0x200),
                (m(11, 0), 0x800),
                (m(12, 0), 0x4000),
                (m(13, 1), 8),
                (m(13, 22), 0xc800_0007),
            ],
            0,
        );
        let b0 = buf(host, 512, &[], 0);
        let t347 = buf(host, 64, &[(5 * 4, 0x3c00)], 0);
        let t340 = buf(host, 64 * 4, &[], 0);
        let t341 = buf(host, 64 * 4, &[(12 * 4, 0x4000_0c00)], 0);
        let t346 = buf(host, 68 * 4, &[((3 * 17 + 6) * 4, 0xabcd)], 0);
        let b12 = buf(host, 4096, &[], 0);
        let t13 = buf(host, 2048, &[], 0);
        let heap = buf(host, 24, &[], 0);
        const SENTINEL: u32 = 0xdead_beef;

        let u37 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
            0x80ff_ffffu32.to_le_bytes().to_vec()
        });
        let u37 = {
            // (2, 0): 0xffffffff; (3, 0): bit 29.
            let t = u37;
            let set = |x: usize, w: u32| {
                let r = MTLRegion {
                    origin: MTLOrigin { x, y: 0, z: 0 },
                    size: MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                };
                // SAFETY: one texel.
                unsafe {
                    t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                        r,
                        0,
                        NonNull::new(w.to_le_bytes().as_ptr().cast_mut().cast()).unwrap(),
                        4,
                    )
                };
            };
            set(2, 0xffff_ffff);
            set(3, 0xa0ff_ffff);
            t
        };
        let depth = |x: usize, y: usize| -> f32 {
            match (x, y) {
                (0, 0) => 50.0,
                (0, 1) => 5.0,
                (0, 2) => 1.5,
                (0, 3) => 20.0,
                (1, 0) => 5.0,
                _ => 3.0,
            }
        };
        let t331 = tex(host, MTLPixelFormat::R32Float, 4, |x, y| {
            depth(x, y).to_le_bytes().to_vec()
        });
        let zero = || tex(host, MTLPixelFormat::R32Float, 4, |_, _| vec![0; 4]);
        let (t59, t396, t101, t102) = (zero(), zero(), zero(), zero());
        let t410 = tex(host, MTLPixelFormat::RGBA8Unorm, 4, |_, _| vec![0; 4]);
        let t212 = tex(host, MTLPixelFormat::RG32Float, 8, |_, _| vec![0; 8]);

        // (p, A, B, C, u43, distance, normal, bin, u38 in mode 0) per traced lane, worked out above.
        type Want = (usize, u32, u32, u32, u32, f32, [f32; 3], u32, Option<u32>);
        let want: [Want; 5] = [
            (
                0,
                0xfbff_48fd,
                0x0000_0000,
                0xe000_09ff,
                0,
                9.975,
                [0.0, 0.0, 1.0],
                5,
                Some(0xc000_0100),
            ),
            (
                8,
                0x2bff_4198,
                0x0002_1803,
                0xd000_01ff,
                0x400c,
                2.7975,
                [0.0, 0.0, 1.0],
                13,
                Some(0x9800_0181),
            ),
            (
                16,
                0xfbff_4d60,
                0x0002_0000,
                0xe000_09ff,
                0,
                21.49925,
                [0.0, 0.0, 1.0],
                7,
                Some(0),
            ),
            (
                24,
                0xf9ff_44fd,
                0x0006_0000,
                0xe000_01ff,
                0,
                4.99,
                [0.0, 0.0, 2.0],
                30,
                Some(0),
            ),
            (
                1,
                0xf800_3c00,
                0xfffe_03ff,
                0x0fff_f800,
                0,
                -1.0,
                [0.0, 0.0, 0.0],
                77,
                None,
            ),
        ];

        let mut failures = Vec::new();
        for mode in [2u32, 0] {
            let u10 = buf(host, 64, &[], 0);
            let u50 = buf(host, 8 * 8, &[], SENTINEL);
            let u41 = buf(host, 4 * 3 * 64, &[], SENTINEL);
            let u43 = buf(host, 4 * 64, &[], SENTINEL);
            let u42 = buf(host, 4 * 128, &[], 0);
            let u40 = buf(host, 4 * 128, &[], 0);
            let dbg = buf(host, 16 * 64, &[], SENTINEL);
            let u38 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
                SENTINEL.to_le_bytes().to_vec()
            });
            let u36 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
                SENTINEL.to_le_bytes().to_vec()
            });
            let u32t = tex(host, MTLPixelFormat::RGBA32Float, 16, |_, _| {
                [f(-7.0), f(1.0), f(2.0), f(3.0)]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect()
            });
            let args = Args {
                rc0: mode,
                rc2: 0,
                rc3: 0,
                b405: 16,
                f405: 0,
                b408: 64,
                f408: 0,
                b16: 288,
                b17: 1024,
                b12t: 2048,
                n339: 32,
                b0: 512,
                n347: 16,
                n340: 4,
                n341: 4,
                n346: 4,
                bb12: 4096,
                b13: 2048,
                n10: 16,
                f10: 0,
                n50: 8,
                n41: 3 * 64,
                f41: 0,
                n43: 64,
                f43: 0,
                n42: 128,
                n40: 128,
                nheap: 0,
                nmeta355: t355.instance_count,
                nmeta354: t354.instance_count,
                ndbg: 64,
                pad: 0,
            };
            let bound = Bound {
                tlases: [&t355, &t354, &t356],
                metas: [&meta355, &meta354],
                buffers: [
                    &t405, &t408, &t16, &b17, &t12, &t339, &b0, &t347, &t340, &t341, &t346, &b12,
                    &t13, &u10, &u50, &u41, &u43, &u42, &u40,
                ],
                heap: &heap.0,
                dbg: &dbg.0,
                textures: [
                    &u37, &t331, &t59, &t410, &t212, &t396, &t101, &t102, &u38, &u32t, &u36,
                ],
                args,
            };
            // SAFETY: the counters' buffer holds STATS words.
            let before: [u32; STATS] = unsafe {
                kernels
                    .stats
                    .contents()
                    .as_ptr()
                    .cast::<[u32; STATS]>()
                    .read_volatile()
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let encoder = cmd.computeCommandEncoder().unwrap();
            encode(&encoder, &pso, kernels, &bound);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            encoder.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
            // SAFETY: as above.
            let after: [u32; STATS] = unsafe {
                kernels
                    .stats
                    .contents()
                    .as_ptr()
                    .cast::<[u32; STATS]>()
                    .read_volatile()
            };
            let counted: Vec<u32> = (0..STATS)
                .map(|i| after[i].wrapping_sub(before[i]))
                .collect();

            let dist = texels(&u32t, 4);
            let bins = texels(&u36, 1);
            let colour = texels(&u38, 1);
            for &(p, ra, rb, rc, r43, d, n, bin, c38) in &want {
                let got = (
                    dword(&u41, 3 * p),
                    dword(&u41, 3 * p + 1),
                    dword(&u41, 3 * p + 2),
                    dword(&u43, p),
                );
                if got != (ra, rb, rc, r43) {
                    failures.push(format!(
                        "mode {mode} p{p}: got A {:#010x} B {:#010x} C {:#010x} u43 {:#x}, want A {ra:#010x} B {rb:#010x} C {rc:#010x} u43 {r43:#x}",
                        got.0, got.1, got.2, got.3
                    ));
                }
                let texel = (p / 8) * 8 + p % 8;
                let gd = f32::from_bits(dist[4 * texel]);
                if (gd - d).abs() > 1e-4 * d.abs().max(1.0)
                    || dist[4 * texel + 1..4 * texel + 4] != [f(1.0), f(2.0), f(3.0)]
                {
                    failures.push(format!(
                        "mode {mode} p{p}: u32 = {gd} ({:?}), want {d} (1, 2, 3)",
                        &dist[4 * texel + 1..4 * texel + 4]
                    ));
                }
                let gn = [
                    f32::from_bits(dword(&dbg, 4 * p)),
                    f32::from_bits(dword(&dbg, 4 * p + 1)),
                    f32::from_bits(dword(&dbg, 4 * p + 2)),
                ];
                if gn.iter().zip(n).any(|(g, w)| (g - w).abs() > 1e-5) {
                    failures.push(format!("mode {mode} p{p}: world normal {gn:?}, want {n:?}"));
                }
                if bins[texel] != bin {
                    failures.push(format!(
                        "mode {mode} p{p}: u36 = {:#x}, want {bin}",
                        bins[texel]
                    ));
                }
                let w38 = if mode == 0 {
                    c38.unwrap_or(SENTINEL)
                } else {
                    SENTINEL
                };
                if colour[texel] != w38 {
                    failures.push(format!(
                        "mode {mode} p{p}: u38 = {:#010x}, want {w38:#010x}",
                        colour[texel]
                    ));
                }
            }
            // Nothing else written: the untraced pixels (2,0), (3,0), the records of no lane.
            for p in 0..64usize {
                if want.iter().any(|w| w.0 == p) {
                    continue;
                }
                if (0..3).any(|k| dword(&u41, 3 * p + k) != SENTINEL)
                    || dword(&u43, p) != SENTINEL
                    || bins[p] != SENTINEL
                    || colour[p] != SENTINEL
                    || dist[4 * p] != f(-7.0)
                {
                    failures.push(format!("mode {mode} p{p}: written by no traced lane"));
                }
            }
            for i in 0..128usize {
                let want_n = u32::from([5, 13, 7, 30, 77].contains(&i));
                if dword(&u40, i) != want_n {
                    failures.push(format!(
                        "mode {mode}: u40[{i}] = {}, want {want_n}",
                        dword(&u40, i)
                    ));
                }
                if dword(&u42, i) != 0 {
                    failures.push(format!(
                        "mode {mode}: u42[{i}] = {}, want 0",
                        dword(&u42, i)
                    ));
                }
            }
            for i in 0..16usize {
                let want_m = if i == 6 {
                    0xabcd
                } else if i == 7 {
                    0x777
                } else {
                    SENTINEL
                };
                if dword(&u50, i) != want_m {
                    failures.push(format!(
                        "mode {mode}: u50 word {i} = {:#x}, want {want_m:#x}",
                        dword(&u50, i)
                    ));
                }
                if dword(&u10, i) != 0 {
                    failures.push(format!("mode {mode}: u10[{i}] written"));
                }
            }
            // Counters: lanes 7, traced 5, path A / B 5, far 2 (p0, p24) hits 2, near 3 (p8, p16,
            // p1) hits 1, retries 2 hits 1, not finite 0, non-opaque candidates 4 (p8; all in
            // front of everything committed), committed 1, alpha 0 / 0, screen 0, T3 rays 1,
            // commits 1, flags 1, ray records 5, screen records 0, u43 5, u32 5, u36 5, u38 4 in
            // mode 0, water marks 0 (p8's water plane, empty grid), grid marks 0, u50 1, u42 0, u40 5.
            let (a, b, c38) = if mode == 2 { (5, 0, 0) } else { (0, 5, 4) };
            let want_counts = [
                7, 5, a, b, 2, 2, 3, 1, 2, 1, 0, 4, 1, 0, 0, 0, 1, 1, 1, 5, 0, 5, 5, 5, c38, 0, 0,
                1, 0, 5,
            ];
            if counted != want_counts {
                failures.push(format!(
                    "mode {mode}: counters {counted:?}, want {want_counts:?}"
                ));
            }
        }
        eprintln!("rt_vbuffer: {} failure(s)", failures.len());
        for v in [va_s, va_r, va_n, va_t, va_far, va_near, va_356] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_s, blas_r, blas_n, blas_t, mem));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Tests all five previously untested rt_vbuffer paths:
    /// 1. Alpha testing (Path B `t339.dw21` threshold & `flip` bit `g1 >> 6`, plus Path A
    ///    `InstanceID` bit 23 gate) reading bindless heap 2D texture + UV buffer (`fmt=2` and
    ///    `16_16_SNORM`).
    /// 2. Screen-space reuse (`rc3 = 1`, `s13 = 0`): `t59`, `t410` screen normal, `t212` motion,
    ///    `t396` previous linear depth -> `u41` screen record, `b17.dw188` bin into `u36` / `u40`.
    /// 3. Mode-0 vertex colours (`M1 & 8 == 0`, `aIdx != 0`): both cluster (`d6 < 0`) and uint32
    ///    (`d6 >= 0`) index buffers + DEC-packed vertex colour interpolation into `u38`.
    /// 4. Water-plane mark (`S_U10_WATER`) and Grid-B hit mark (`S_U10_GRID`) written into `u10`.
    /// 5. Bin list A routing (`rc2 = 1`, `s2m = false`) writing `u36` without `0x8000` and
    ///    incrementing `u42` (`S_U42`).
    #[test]
    fn rt_vbuffer_alpha_screen_reuse_vertex_colours_grids_and_list_a() {
        let _guard = STATS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernels = kernels(host).expect("the kernel");
        let pso = pipeline(host, kernels, 0).expect("the kernel's pipeline");
        let f = |x: f32| x.to_bits();

        // Cluster-indexed mesh (format 53) used for non-opaque alpha test & cluster vertex colour.
        // Triangle 0 (indices [0, 2, 1] via prim_dw): (-1,-3, 3), (3,1, 3), (-1,1, 3) (CW looking +Z -> normal +Z).
        // With cluster_tri giving (0, 2, 1), vertex 0=(-1,-3), vertex 1=(-1,1), vertex 2=(3,1).
        let make_cluster_ib = || {
            let mut ib = vec![0u8; 64];
            ib[0..4].copy_from_slice(&1u32.to_le_bytes()); // cluster_count = 1
            ib[4..8].copy_from_slice(&1u32.to_le_bytes()); // prim_count = 1
            // prim_dw: iA=place 0, iB=place 1, iC=place 2 -> cluster_tri returns (idx[0], idx[1], idx[2])
            let prim_dw: u32 = (2u32 << 14) | (1u32 << 7) | 0u32;
            ib[28..32].copy_from_slice(&prim_dw.to_le_bytes());
            for (k, v) in [0u16, 1, 2].into_iter().enumerate() {
                ib[32 + 2 * k..34 + 2 * k].copy_from_slice(&v.to_le_bytes());
            }
            ib
        };
        let ib_cluster = make_cluster_ib();
        let ib_u32: [u32; 6] = [0, 1, 2, 0, 1, 2];

        // Near geometry:
        // - BLAS 0 (alpha test reject): non-opaque cluster triangle at z=0, plus opaque square behind at z=-2 (tri 1 of square).
        let alpha_verts: [[f32; 3]; 3] = [[-1.0, -3.0, 0.0], [3.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
        let back_sq = square(-1.0, 3.0, -3.0, 1.0, 0.0, false, true);
        // - BLAS 1 (screen reuse): huge front-facing triangle intersecting ray from O=(0,0,5) R=(0, 0.96, -0.28)
        //   at t=5 -> P=(0, 4.8, 3.6) with normal Nw=(0, -0.96, -0.28) so dot(R, Nw) < 0 and dot(Nw, V) = +0.28 >= 0.1.
        let sr_sq = [Mesh {
            verts: vec![[10.0, 3.4, 8.4], [-10.0, 3.4, 8.4], [0.0, 6.2, -1.2]],
            indices: vec![0, 1, 2],
            opaque: true,
        }];
        // - BLAS 2 (water 0x200 candidate in front of opaque hit): non-opaque tri at z=4 (hit from O=(0,0,5) along -Z at t=1)
        let water_tri = [tri(4.0)];

        let mut mem: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_alpha, va_back, va_sr, va_water, va_near, va_far, va_356) =
            (va[0], va[1], va[2], va[3], va[4], 0u64, 0u64);
        let mut mem_far = vec![0u8; 65536];
        let mut mem_356 = vec![0u8; 65536];
        let va_far = mem_far.as_mut_ptr() as u64;
        let va_356 = mem_356.as_mut_ptr() as u64;

        let b_alpha = RtBuild {
            dest_va: va_alpha,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![RtGeometrySpec {
                kind: 0,
                flags: 0, // non-opaque -> runs alpha test
                transform_va: 0,
                index_format: 53,
                vertex_format: 6,
                index_count: 3,
                vertex_count: 3,
                index_va: ib_cluster.as_ptr() as u64,
                vertex_va: alpha_verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        let near_inst = [
            // inst 0 (rec 10): alpha-rejected non-opaque tri at z=3 (t=2 from z=5) -> falls through to inst 1!
            instance(moved(3.0), 0x80_0001, 0x01, 10, va_alpha),
            // inst 1 (rec 11): opaque cluster-vcol / list-A tri at z=1 (t=4 from z=5), also masked in 0x01 and 0x04
            instance(moved(1.0), 0x02, 0x05, 11, va_back),
            // inst 2 (rec 12): alpha-accepted non-opaque tri at z=2 (t=3 from z=5), masked 0x02
            instance(moved(2.0), 0x80_0003, 0x02, 12, va_alpha),
            // inst 3 (rec 13): screen-reuse tilted tri (bit 0x08), opaque
            instance(moved(0.0), 0x04, 0x08, 13, va_sr),
            // inst 4 (rec 14): non-opaque 0x200 water blocker at z=4 (t=1 from z=5, InstanceID 4), masked 0x04
            instance(moved(0.0), 4, 0x04, 14, va_water),
        ];
        // Wait: mask in Path B (`s13 == 0`) is `MASK_B = 0xD5` (`0b1101_0101`), so mask bits 0x01, 0x04, 0x10, 0x40, 0x80 match `MASK_B`!
        // Put alpha-accept test on a separate instance offset or separate ray in x (say x=0 hits alpha-reject->back at x=0, while at x=10 we move accept to x=10 with mask 0x01!).
        let move_x = |tx: f32, tz: f32| [1., 0., 0., tx, 0., 1., 0., 0., 0., 0., 1., tz];
        let near_inst = [
            // p0 (x=0, y=0): O=(0,0,5) -> hits inst 0 (rec 10, z=3, alpha reject) -> hits inst 1 (rec 11, z=1, list-A + u38 u32 vcol)
            instance(move_x(0.0, 3.0), 0x80_0001, 0x01, 10, va_alpha),
            instance(move_x(0.0, 1.0), 0x02, 0x01, 11, va_back),
            // p1 (x=1, y=0): V=(0,0,-1) if x mapped? No: look below, pixel x=0 only vs mask! Better: shift inst 2 to +20 X for ray 2!
            // Actually inst 4 (water 0x200) is shifted to (0, 20, 0) for pixel (0, 2) where depth shifts, OR wait: O_x = rx * depth!
            // Let's keep O along X using t16 or put distinct triangles at distinct Z with screen-reuse on its own pixel!
            instance(move_x(10.0, 2.0), 0x80_0003, 0x01, 12, va_alpha),
            instance(move_x(20.0, 0.0), 0x04, 0x01, 13, va_sr),
            instance(move_x(30.0, 0.0), 4, 0x01, 14, va_water),
            instance(move_x(30.0, 2.0), 0x05, 0x01, 11, va_back),
        ];
        // Wait: screen-reuse pixel (x=2,y=0) has depth=5 and rx_world: in `t16`, `rx = dw4 * ndcX + dw5 * ndcY + dw6`.
        // Earlier test had dw19=0.25 -> at x=0 ndcX=-0.875, at x=1 ndcX=-0.625. Notice with `rx = 1`?
        // Look: `dw19 = 0.25 -> ndcX = 0.5*(x + 0.5) - 1 = 0.5*x - 0.75`. If `dw4 = 40.0, dw6 = 30.0`:
        // - x=0: ndcX = -0.75 -> rx = 0 -> O = (0, 0, 5)
        // - x=1: ndcX = -0.25 -> rx = 20 -> P = (20*0.5, 0, 0.5) = (10, 0, 0.5)? Wait if `V` is tilted, `R` tilts too!
        // Instead use Y for `depth`: keep `rx = 0` at `x=0`, or vary `u37` normal!
        // Wait: with `u37` keeping normal `(0, 0, -1)` (`0x80ff_ffff`), `V=(0,0,-1)` and `R=(0,0,-1)` for ALL `(x, y)` ONLY when `rx = ry = 0`!
        // And if `t16` has `dw4=0, dw5=0, dw6=0, dw7=0, dw8=0, dw9=0, dw10=0, dw11=0, dw12=1.0`, then `r=(0,0,1)`, `P=(0, 0, depth)` at `(0,0)`,
        // Wait: `P = r * depth`, so changing `x` alone won't shift X unless `u37` varies `R`, OR `depth` varies along Z!
        // Wait: at `x=0` (`r=(0,0,1)`): if `depth = 5` at `(0,0)` -> `O=(0,0,5)`; at `(0,1)` `depth = 20`... Wait: shifting along X with `rx != 0` IS super clean if `N = (0, 0, -1)` is unchanged and ONLY `x` changes depth? Wait: if `N = (0, 0, -1)`, reflecting `r = (x_slope, 0, 1)` gives `R = normalize(x_slope, 0, -1)`, wait: if we reflect `(x_slope, 0, 1)` around `(0, 0, 1)`? No: `P = depth * (x_slope, 0, 1)` already lies at `X = depth * x_slope`!
        // Even better: set `dw19 = 0.5` (`ndcX = x + 0.5 - 1`, wait `ndcX = (0.5*(x+0.5))*2 - 1 = x - 0.5`), `dw20 = 0.5` (`ndcY = 1 - (y + 0.5)*1 = 0.5 - y`). Wait: `rx = 0` for all `x` if we make `rx = 0`, OR set `dw4 = 2.0, dw6 = 1.0` with `x = 0` (`ndcX = -0.5 -> rx = 0`), wait: why not put `3` dispatches or `3` pixels at different `O = (X, Y, Z)`? Wait: if `O = (10, 0, 5)`, `R = (2, 0, -1)/sqrt(5)` hits `z = 2` at `X = 10 + 2*3 = 16`! Still completely disjoint from `x=0`!
        // Let's compute 4 pixel positions cleanly (`rx = dw4 * ndcX + dw6`, `ry = dw8 * ndcY + dw9`, `rz = 1`):
        // With `dw19 = 0.125`, `dw20 = 0.125` (8x8 image):
        //   `ndcX = 0.25 * x - 0.875`, `ndcY = 0.875 - 0.25 * y`.
        //   Choose `dw4 = 0`, `dw6 = 0`, `dw8 = 0`, `dw9 = 0` -> `r = (0, 0, 1)` for pixel `(0, 0)`!
        //   And for screen-reuse pixel `(1, 0)` with `depth = 5.0` and `u37` octahedral normal `u12=3218, v12=4095`:
        //     Still `r = (0, 0, 1)` (`rx = ry = 0`), `P = (0, 0, 5)`, `R = (0, 0.96, -0.28)`! Since screen-reuse ray travels along `+Y` to `(0, 4.8, 3.6)` (nowhere near `X=0, Y=0, Z=1..3`),Wait: `sr_sq` has X in `-10..10`, Y in `3.4..6.2`, `Z` in `-1.2..8.4`, wait `Y=0` is OUTSIDE `Y in 3.4..6.2`! So pixel `(0,0)` (ray at `X=0, Y=0` going `-Z`) NEVER hits `sr_sq`!
        //     Let's double check! `sr_sq` Y goes from `3.4` to `6.2`, so `(0, 0, z)` completely misses `sr_sq`!! ZERO X-shift needed for screen reuse!
        //   What about alpha accept vs alpha reject + water?
        //     In `t16`: put `dw4 = 4.0, dw6 = 3.5` (`ndcX = 0.25*x - 0.875`):
        //     - `x = 0`: `rx = 4*(-0.875) + 3.5 = 0.0`, `rz = 1`! So `R = (0, 0, -1)` at `O = (0, 0, Z0)`!
        //     - `x = 1`: `rx = 4*(-0.625) + 3.5 = +1.0`, `rz = 1`! Still `N = (0, 0, -1)` -> `R = normalize(1, 0, -1)` starting at `O = (Z1, 0, Z1)`! At `z = 2` (for `depth = 5`), `X = 5 + (5 - 2)*1 = 8.0` (so place alpha-accept mesh at `tx = 8.0, tz = 2.0`, wait for `b_alpha` the mesh goes `-1..3` in X so `8 + [-1..3] = [7..11]` covers `X=8.0`!).
        //     - And at `x = 2`: `rx = +2.0, rz = 1`, `depth = 5`: `O = (10, 0, 5)`, `R = normalize(2, 0, -1)`: at `z = 4` `X = 12`, at `z = 2` `X = 16`! Place water `0x200` tri at `(12, 0, 4)` and opaque hit at `(16, 0, 2)`!
        //     - And at `x = 3` (`y = 0` or `x = 0, y = 1`): `depth = 5`, `rx = 0, ry = 0` (set `dw8 = 0, dw9 = 0`), `u37` tilted normal `u12=3218, v12=4095`, `R = (0, 0.96, -0.28)` hits `sr_sq` at `(0, 4.8, 3.6)`!
        let _ = near_inst;
        let blas_far = [square(-1.0, 3.0, -3.0, 1.0, 0.0, false, true)];
        let near_inst = [
            // x=0, y=0 (O=(0,0,5), R=(0,0,-1)): hits inst 0 (alpha reject at z=3, u=0.25) -> commits inst 1 (rec 11, opaque u32-IB vertex colour at z=1)
            instance(move_x(0.0, 3.0), 0x80_0001, 0x01, 10, va_alpha),
            instance(move_x(0.0, 1.0), 0x02, 0x01, 11, va_back),
            // x=1, y=0 (O=(5,0,5), R=norm(1,0,-1)): hits z=2 at X=8 -> inst 2 (rec 12, alpha ACCEPT at u=0.75, cluster vcol!)
            instance(move_x(8.0, 2.0), 0x80_0003, 0x01, 12, va_alpha),
            // x=0, y=1 (O=(0,0,5), R=(0, 0.96, -0.28)): hits sr_sq at (0, 4.8, 3.6) -> screen reuse!
            instance(move_x(0.0, 0.0), 0x04, 0x01, 13, va_sr),
            // x=2, y=0 (O=(10,0,5), R=norm(2,0,-1)): hits water (0x200, z=4, X=12) then opaque hit (rec 14, z=2, X=16) -> water + grid u10 marks!
            instance(move_x(12.0, 0.0), 4, 0x01, 15, va_water),
            instance(move_x(16.0, 2.0), 0x05, 0x01, 14, va_back),
        ];

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b_alpha, 1).is_some()
        );
        for (va_b, meshes) in [
            (va_back, std::slice::from_ref(&back_sq)),
            (va_sr, &sr_sq[..]),
            (va_water, &water_tri[..]),
            (va_far, &blas_far[..]),
        ] {
            assert!(
                rt_accel::encode_build_on(
                    host,
                    &cmd,
                    &mut views,
                    &mut scratch,
                    &blas_build(va_b, meshes),
                    1
                )
                .is_some()
            );
        }
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(va_near, &near_inst),
                1
            )
            .is_some()
        );
        let far_inst = [instance(move_x(0.0, -50.0), 0x10, 0x01, 10, va_far)];
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(va_far, &far_inst),
                1
            )
            .is_some()
        );
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(
                    va_356,
                    &[instance(move_x(0.0, -50.0), 0x11, 0x01, 10, va_far)]
                ),
                1
            )
            .is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();

        let t355 = rt_accel::get_tlas(va_far).unwrap();
        let t354 = rt_accel::get_tlas(va_near).unwrap();
        let t356 = rt_accel::get_tlas(va_356).unwrap();
        let (meta355, meta354) = (
            t355.instance_meta.clone().unwrap(),
            t354.instance_meta.clone().unwrap(),
        );

        let px = |x: u32, y: u32| x | y << 16;
        // 4 pixels: (0,0), (1,0), (2,0), (0,1).
        let t405 = buf(host, 16, &[(0, 4 << 27)], 0);
        let t408 = buf(
            host,
            64,
            &[(0, px(0, 0)), (4, px(1, 0)), (8, px(2, 0)), (12, px(0, 1))],
            0,
        );
        let t16 = buf(
            host,
            288,
            &[
                (0x08, f(1.0)),
                (0x0c, f(0.0)), // lin = 1 / (1 - d)
                (0x10, f(4.0)),
                (0x18, f(3.5)), // rx = 4*ndcX + 3.5
                (0x30, f(1.0)), // rz = 1.0
                (17 * 4, f(8.0)),
                (18 * 4, f(8.0)), // screen W, H = 8, 8
                (19 * 4, f(0.0)),
                (20 * 4, f(0.0)), // motion scale = 0
                (0x4c, f(0.125)),
                (0x50, f(0.125)), // 1/W, 1/H = 1/8
            ],
            0,
        );
        let b17 = buf(
            host,
            1024,
            &[
                (0, f(8.0)),
                (16, f(8.0)),
                (32, f(8.0)),
                (48, f(8.0)),
                (64, f(8.0)),
                (80, f(8.0)),
                (43 * 4, f(0.1)),       // kL
                (154 * 4, 0x7),         // alpha test enabled for modes 0,1,2
                (156 * 4, 77),          // miss bin
                (170 * 4, 0),           // enable t212 + t396 check in mode 0
                (176 * 4, 0),           // list A selected when s2m=false & rc2!=0
                (177 * 4, 0x3c00_0202), // BW mode 0: lo=2, hi=2, H=1.0
                (180 * 4, f(0.1)),
                (181 * 4, f(2.0)),
                (188 * 4, 55),     // screen-reuse bin 55
                (191 * 4, f(2.0)), // pick = 2.0 > rnd1 (always true in mode 0)
                (193 * 4, f(0.0)), // t396 bias = 0
            ],
            0,
        );
        // t12: Rad = 100.0 (always near), plus 1 Grid B level covering [-20..20] in X,Y,Z mapped to NXY=2, NZ=2 (8 cells).
        let t12 = buf(
            host,
            2048,
            &[
                (0x58c, 2), // NXY = 2
                (0x590, 2), // NZ = 2
                (0x634, f(0.0)),
                (0x638, f(0.0)),
                (0x63c, f(0.0)),
                (0x640, f(0.05)),  // cx=0.05*x, cy=0.05*y
                (0x690, f(0.05)),  // cz = 0.05*z
                (0x730, 1),        // 1 Grid B level
                (0x7c8, f(100.0)), // Rad = 100 -> near
            ],
            0,
        );
        // Heap entries (24 bytes each):
        //   0: null
        //   1: cluster IB (`ib_cluster`)
        //   2: u32 IB (`ib_u32`: [0, 1, 2])
        //   3: alpha UV VB reject (`fmt=2`, `vbase=32`, `vstride=8`, u=0.25, v=0.5)
        //   4: alpha UV VB accept (`16_16_SNORM` + flip in rec 12: u=0.75, v=0.5, scale=1.0 at dw31)
        //   5: VA vertex colours buffer (DEC-packed red=(4,0,0), green=(0,4,0), blue=(0,0,4) -> interpolated ~ (1, 1, 2))
        //   6: alpha 2D texture (2x1 RGBA16Float: texel (0,0) a=0.05, texel (1,0) a=0.90)
        let mut vb_rej = vec![0u8; 128];
        vb_rej[12..16].copy_from_slice(&(((32u32) << 7) | (8u32 << 3) | 2u32).to_le_bytes());
        for v in 0..3usize {
            let off = 32 + v * 8;
            vb_rej[off..off + 4].copy_from_slice(&0.25f32.to_le_bytes());
            vb_rej[off + 4..off + 8].copy_from_slice(&0.5f32.to_le_bytes());
        }
        let mut vb_acc = vec![0u8; 160];
        vb_acc[12..16].copy_from_slice(&(((32u32) << 7) | (8u32 << 3) | 4u32).to_le_bytes()); // fmt != 2 -> 16_16_SNORM * dw31
        vb_acc[124..128].copy_from_slice(&1.0f32.to_le_bytes()); // sc = 1.0 at byte 124
        for v in 0..3usize {
            let off = 32 + v * 4;
            let sx = ((0.75f32 * 32767.0).round() as i16) as u16;
            let sy = ((0.5f32 * 32767.0).round() as i16) as u16;
            vb_acc[off..off + 4]
                .copy_from_slice(&(u32::from(sx) | (u32::from(sy) << 16)).to_le_bytes());
        }
        // DEC encoding helper for (x, y, z) all >= 0, e = 24 (scale 1.0), mag_word = round(val * 1.0) << shift
        let enc_dec_pos = |mx: u32, my: u32, mz: u32| -> u32 {
            (24u32 << 27) | ((mx & 0xff) << 1) | ((my & 0xff) << 10) | ((mz & 0xff) << 19)
        };
        let va_cols: [u32; 16] = [
            0,
            enc_dec_pos(4, 0, 0), // v0: stride 2 words, +1 word offset = dw1
            0,
            enc_dec_pos(0, 4, 0), // v1
            0,
            enc_dec_pos(0, 0, 4), // v2
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let mut va_bytes = vec![0u8; 64];
        for (i, w) in va_cols.iter().enumerate() {
            va_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let make_shared_buf = |bytes: &[u8]| -> Buffer {
            let b = host
                .device
                .newBufferWithLength_options(
                    bytes.len().max(16),
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr().cast::<u8>(),
                    bytes.len(),
                )
            };
            Shared(b)
        };
        let hb_cl = make_shared_buf(&ib_cluster);
        let hb_u32 = make_shared_buf(&bytemuck_u32(&ib_u32));
        let hb_vbrej = make_shared_buf(&vb_rej);
        let hb_vbacc = make_shared_buf(&vb_acc);
        let hb_va = make_shared_buf(&va_bytes);
        // 2x1 alpha texture: (0,0) alpha=0.05, (1,0) alpha=0.90
        let alpha_tex = {
            let d = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::RGBA16Float,
                    2,
                    1,
                    false,
                )
            };
            d.setUsage(MTLTextureUsage::ShaderRead);
            d.setStorageMode(MTLStorageMode::Shared);
            let t = host.device.newTextureWithDescriptor(&d).unwrap();
            let a_lo = half_bits(0.05f32).to_le_bytes();
            let a_hi = half_bits(0.90f32).to_le_bytes();
            let data: [u8; 16] = [
                0, 0, 0, 0, 0, 0, a_lo[0], a_lo[1], 0, 0, 0, 0, 0, 0, a_hi[0], a_hi[1],
            ];
            let r = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: 2,
                    height: 1,
                    depth: 1,
                },
            };
            unsafe {
                t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    r,
                    0,
                    NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
                    16,
                )
            };
            Shared(t)
        };
        let heap_entries: [[u64; 3]; 7] = [
            [0, 0, 0],
            [hb_cl.gpuAddress(), 0, ib_cluster.len() as u64],
            [hb_u32.gpuAddress(), 0, 24],
            [hb_vbrej.gpuAddress(), 0, vb_rej.len() as u64],
            [hb_vbacc.gpuAddress(), 0, vb_acc.len() as u64],
            [hb_va.gpuAddress(), 0, va_bytes.len() as u64],
            [0, alpha_tex.gpuResourceID().to_raw(), 0],
        ];
        let heap = make_shared_buf(unsafe {
            std::slice::from_raw_parts(
                heap_entries.as_ptr().cast::<u8>(),
                size_of_val(&heap_entries),
            )
        });

        let m = |r: usize, dw: usize| r * 116 + dw * 4;
        let t339 = buf(
            host,
            116 * 32,
            &[
                // rec 10: alpha reject (`dw21 = 0.5f > alpha 0.05f`), cluster IB=1, UV=3 (`fmt=2`), tex=6
                (m(10, 3), 1),
                (m(10, 4), 3),
                (m(10, 13), 6),
                (m(10, 17), f(1.0)),
                (m(10, 18), f(1.0)),
                (m(10, 21), f(0.5)),
                // rec 11: opaque u32-IB vertex colour (`M1 & 8 == 0`, `aIdx = 5`, `ibIdx = 2`, `d6 = 0`, `d7 = 0`, `d8 = 2`)
                (m(11, 3), 2),
                (m(11, 5), 5),
                (m(11, 6), 0),
                (m(11, 7), 0),
                (m(11, 8), 2),
                // rec 12: alpha accept (`dw21 = 0.5f <= alpha 0.90f`), flip bit (`dw1 = 1 << 6`), SNORM UV=4, ALSO cluster-IB vertex colour (`d6 = -1`)!
                (m(12, 1), 1 << 6),
                (m(12, 3), 1),
                (m(12, 4), 4),
                (m(12, 5), 5),
                (m(12, 6), u32::MAX),
                (m(12, 7), 0),
                (m(12, 8), 2),
                (m(12, 13), 6),
                (m(12, 17), f(1.0)),
                (m(12, 18), f(1.0)),
                (m(12, 21), f(0.5)),
                // rec 13: screen reuse (`M1 = 8` fallback colour K=0)
                (m(13, 1), 8),
                // rec 14: list-A + grid/water (`M1 = 8`)
                (m(14, 1), 8),
                // rec 15: M & 0x200 water blocker
                (m(15, 0), 0x200),
            ],
            0,
        );
        // Project H = (0, 4.8, 3.6) -> (cxp, cyp, czp, cwp) = (0, 0, 0.5, 1.0) -> su=0.5, sv=0.5, zw=0.5, lin=1.0
        let b0 = buf(host, 512, &[(102 * 4, f(0.5)), (103 * 4, f(1.0))], 0);
        // t347: water plane height at index 4 (`v21 = 4`): half(2.0f) = 0x4000 -> Pw.z = 2.0 -> cell inside Grid B!
        let t347 = buf(host, 68, &[(4 * 4, 0x4000)], 0);
        let t340 = buf(host, 64 * 4, &[], 0);
        let t341 = buf(host, 64 * 4, &[], 0);
        let t346 = buf(host, 68 * 4, &[], 0);
        let b12 = buf(host, 4096, &[], 0);
        let t13 = buf(host, 2048, &[], 0);
        const SENTINEL: u32 = 0xdead_beef;

        // VBuffer word:
        //   p(0,0), p(1,0), p(2,0): N=(0,0,-1) + bit31 + bit27(alpha_enable) -> 0x88ff_ffff (`T >> 30 == 2`, so `s2m == false` -> list A!)
        //   p(0,1): N=(0, 0.6, -0.8) (`u12=3218, v12=4095`) + bit31 -> 0x80ff_fc92
        let oct_sr = 0x8000_0000u32 | (4095u32 << 12) | 3218u32;
        let u37 = tex(host, MTLPixelFormat::R32Uint, 4, |x, y| {
            let w = if (x, y) == (0, 1) {
                oct_sr
            } else {
                0x88ff_ffff
            };
            w.to_le_bytes().to_vec()
        });
        let t331 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            5.0f32.to_le_bytes().to_vec()
        });
        // t59 = 0.0 -> dmin=0 -> lin = 1 / (0 + 1 - 0) = 1.0 == cwp!
        let t59 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            0.0f32.to_le_bytes().to_vec()
        });
        // t396 = 1.0 -> prev depth matches lin=1.0!
        let t396 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            1.0f32.to_le_bytes().to_vec()
        });
        let (t101, t102) = (
            tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
                0.0f32.to_le_bytes().to_vec()
            }),
            tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
                0.0f32.to_le_bytes().to_vec()
            }),
        );
        // t410 screen normal (0, 0, +1): w = (0x800 << 12) | 0x800 = 0x0080_0800 -> bytes [0x00, 0x08, 0x80, 0xff]
        let t410 = tex(host, MTLPixelFormat::RGBA8Unorm, 4, |_, _| {
            vec![0x00, 0x08, 0x80, 0xff]
        });
        let t212 = tex(host, MTLPixelFormat::RG32Float, 8, |_, _| vec![0; 8]);

        let u10 = buf(host, 64, &[], 0);
        let u50 = buf(host, 64, &[], 0);
        let u41 = buf(host, 4 * 3 * 64, &[], SENTINEL);
        let u43 = buf(host, 4 * 64, &[], SENTINEL);
        let u42 = buf(host, 4 * 128, &[], 0);
        let u40 = buf(host, 4 * 128, &[], 0);
        let dbg = buf(host, 16 * 64, &[], 0);
        let u38 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
            SENTINEL.to_le_bytes().to_vec()
        });
        let u36 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
            SENTINEL.to_le_bytes().to_vec()
        });
        let u32t = tex(host, MTLPixelFormat::RGBA32Float, 16, |_, _| {
            [f(-7.0); 4].iter().flat_map(|w| w.to_le_bytes()).collect()
        });

        let args = Args {
            rc0: 0,
            rc2: 1,
            rc3: 1,
            b405: 16,
            f405: 0,
            b408: 64,
            f408: 0,
            b16: 288,
            b17: 1024,
            b12t: 2048,
            n339: 32,
            b0: 512,
            n347: 17,
            n340: 4,
            n341: 4,
            n346: 4,
            bb12: 4096,
            b13: 2048,
            n10: 16,
            f10: 0,
            n50: 8,
            n41: 3 * 64,
            f41: 0,
            n43: 64,
            f43: 0,
            n42: 128,
            n40: 128,
            nheap: heap_entries.len() as u32,
            nmeta355: t355.instance_count,
            nmeta354: t354.instance_count,
            ndbg: 64,
            pad: 0,
        };
        let bound = Bound {
            tlases: [&t355, &t354, &t356],
            metas: [&meta355, &meta354],
            buffers: [
                &t405, &t408, &t16, &b17, &t12, &t339, &b0, &t347, &t340, &t341, &t346, &b12, &t13,
                &u10, &u50, &u41, &u43, &u42, &u40,
            ],
            heap: &heap,
            dbg: &dbg.0,
            textures: [
                &u37, &t331, &t59, &t410, &t212, &t396, &t101, &t102, &u38, &u32t, &u36,
            ],
            args,
        };
        let before: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let cmd = host.queue.commandBuffer().unwrap();
        let encoder = cmd.computeCommandEncoder().unwrap();
        for res in [&hb_cl, &hb_u32, &hb_vbrej, &hb_vbacc, &hb_va] {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*res.0),
                objc2_metal::MTLResourceUsage::Read,
            );
        }
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*alpha_tex.0),
            objc2_metal::MTLResourceUsage::Read,
        );
        encode(&encoder, &pso, kernels, &bound);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        encoder.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        let after: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let counted: Vec<u32> = (0..STATS)
            .map(|i| after[i].wrapping_sub(before[i]))
            .collect();

        let bins = texels(&u36, 1);
        let colour = texels(&u38, 1);
        // Check alpha tests: 2 total (`p(0,0)` rejected, `p(1,0)` accepted), 1 accepted (`S_U38` written)
        assert_eq!(counted[13], 2, "alpha_tests mismatch: {counted:?}");
        assert_eq!(counted[14], 1, "alpha_accepted mismatch: {counted:?}");
        // Check screen reuse (`p(0,1)` = index 8): `S_SCREEN` (15) == 1, `S_U41_SCREEN` (20) == 1, bin == 55 (no 0x8000!), u40[55] == 1!
        assert_eq!(counted[15], 1, "screen_resolved mismatch: {counted:?}");
        assert_eq!(counted[20], 1, "u41_screen_records mismatch: {counted:?}");
        assert_eq!(bins[8], 55, "screen-reuse bin must be 55 without 0x8000");
        assert_eq!(
            dword(&u40, 55),
            1,
            "screen-reuse u40[55] histogram must increment"
        );
        // Check list A (`rc2 = 1`, `s2m = false`): `p(0,0)` rec 11, `p(1,0)` rec 12, `p(2,0)` rec 14 -> u36 = bin | 0x8000 and u42[bin] == 1!
        for &(pix, bin) in &[(0usize, 11u32), (1usize, 12), (2usize, 14)] {
            assert_eq!(
                bins[pix],
                bin | 0x8000,
                "list A pixel {pix} u36 must have 0x8000"
            );
            assert_eq!(
                dword(&u42, bin as usize),
                1,
                "list A pixel {pix} u42[{bin}] must be 1"
            );
        }
        // Check mode-0 vertex colours (`u38`): `enc_dec_pos(4,0,0)` places `4` into bits `[8..1]`, so
        // `dec_mag` reads `8.0`: (w=0.25*(8,0,0), bi=0.25*(0,8,0), bj=0.5*(0,0,8)) = (2, 2, 4).
        let dec = |w: u32| -> [f32; 3] {
            let sc = 2.0f32.powi((w >> 27) as i32 - 24);
            let ch = |sh: u32| {
                let sg = if (w >> sh) & 1 != 0 { -1.0 } else { 1.0 };
                let mg = ((w >> sh) & 0x1fe) as f32;
                sg * mg * sc
            };
            [ch(0), ch(9), ch(18)]
        };
        for &(pix, label) in &[(0usize, "u32 IB"), (1usize, "cluster IB")] {
            assert_ne!(
                colour[pix], 0,
                "p{pix} mode-0 {label} vertex colour must be non-zero"
            );
            assert_ne!(colour[pix], SENTINEL);
            let rgb = dec(colour[pix]);
            for (got, want) in rgb.into_iter().zip([2.0f32, 2.0, 4.0]) {
                assert!(
                    (got - want).abs() < 0.04,
                    "p{pix} {label} u38 {rgb:?} want (2, 2, 4)"
                );
            }
        }
        // Check Grid B + Water u10 marks: p2 triggers both S_U10_WATER (25) and S_U10_GRID (26), and writes 64 (0x40) into u10!
        assert!(
            counted[25] >= 1,
            "water mark counter should increment: {counted:?}"
        );
        assert!(
            counted[26] >= 1,
            "grid mark counter should increment: {counted:?}"
        );
        assert!(
            (0..16).any(|i| dword(&u10, i) == 64),
            "u10 must receive mark value 64"
        );

        for v in [va_alpha, va_back, va_sr, va_water, va_near, va_far, va_356] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((mem, mem_far, mem_356));
    }

    /// Verifies two fixes:
    /// 1. Mode 0 non-clustered (`d6 >= 0`) `R16_UINT` typed buffer IB on the bindless heap
    ///    (`metadata` bit 63 set with a `texture_buffer<uint>`) reads 16-bit vertex indices via
    ///    `hld_fmt_x` instead of assuming 32-bit indices, producing exact `u38` vertex colours.
    /// 2. Mode 1 (`rc0 = 1, rc3 = 1`) with a null `t410` screen-normal view (`kernels.blank` =
    ///    zero) matches console ISA `0x97ec..0x98ec`: octahedral `(0,0,0)` decodes to `(0,0,-1)`,
    ///    so `ff = dot((0,0,-1), -R) = R.z` accepts screen reuse when `R.z > 0` and rejects it
    ///    when `R.z < 0` (when `rv > 0.01 * rnd1`).
    #[test]
    fn rt_vbuffer_typed_u16_ib_and_null_t410_screen_reuse() {
        let _guard = STATS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernels = kernels(host).expect("the kernel");
        let pso = pipeline(host, kernels, 0).expect("the kernel's pipeline");

        // Triangle at z = 2.0 hit by pixel (0,0) with R = (0, 0, -1), barycentrics (0.25, 0.5).
        let blas_hit = [tri(2.0)];
        // Tilted triangle hit by pixel (0,1) with R = (0, 0.96, 0.28): normal (0, -96, -16) faces both R (front) and V=(0,0,-1) (Nw.V = +16 >= 0.1).
        let blas_up = [Mesh {
            verts: vec![[-4.0, 4.8, 0.0], [4.0, 4.8, 0.0], [0.0, 2.8, 12.0]],
            indices: vec![0, 1, 2],
            opaque: true,
        }];
        let mut mem: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_hit, va_up, va_near, va_far, va_356) = (va[0], va[1], va[2], va[3], va[4]);
        let near_inst = [
            instance(moved(0.0), 1, 0xff, 10, va_hit),
            instance(moved(0.0), 2, 0xff, 11, va_up),
        ];
        let far_inst = [instance(moved(100.0), 3, 0xff, 12, va_hit)];
        let t356_inst = [instance(moved(100.0), 4, 0xff, 0, va_hit)];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [blas_build(va_hit, &blas_hit), blas_build(va_up, &blas_up)] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        for b in [
            tlas_build(va_near, &near_inst),
            tlas_build(va_far, &far_inst),
            tlas_build(va_356, &t356_inst),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        let t354 = rt_accel::get_tlas(va_near).unwrap();
        let t355 = rt_accel::get_tlas(va_far).unwrap();
        let t356 = rt_accel::get_tlas(va_356).unwrap();
        let (meta354, meta355) = (
            t354.instance_meta.clone().unwrap(),
            t355.instance_meta.clone().unwrap(),
        );

        let f = |x: f32| x.to_bits();
        let px = |x: u32, y: u32| x | (y << 16);
        let t405 = buf(host, 16, &[(0, 2 << 27)], 0);
        let t408 = buf(host, 64, &[(0, px(0, 0)), (4, px(0, 1))], 0);
        // Same view camera as the main test: at x=0, r=(0,0,1), V=(0,0,-1).
        let t16 = buf(
            host,
            288,
            &[
                (8, f(1.0)),
                (12, f(0.0)),
                (0x10, f(2.0)),
                (0x18, f(1.5)),
                (0x30, f(1.0)),
                (17 * 4, f(4.0)),
                (18 * 4, f(4.0)),
                (0x4c, f(0.25)),
                (0x50, f(0.125)),
            ],
            0,
        );
        let b17 = buf(
            host,
            1024,
            &[
                (0, f(8.0)),
                (16, f(8.0)),
                (32, f(8.0)),
                (48, f(8.0)),
                (64, f(8.0)),
                (80, f(8.0)),
                (156 * 4, 77),
                (188 * 4, 55),
                (191 * 4, f(1.0)),
            ],
            0,
        );
        let t12 = buf(host, 2048, &[(0x7c8, f(20.0))], 0);

        // R16_UINT typed buffer IB: [0u16, 1u16, 2u16] = 6 bytes, viewed via MTLPixelFormat::R16Uint texture_buffer.
        let make_shared_buf = |bytes: &[u8]| -> Buffer {
            let align = host
                .device
                .minimumTextureBufferAlignmentForPixelFormat(MTLPixelFormat::R16Uint)
                .max(16);
            let len = bytes.len().max(align).next_multiple_of(align);
            let b = host
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr().cast::<u8>(),
                    bytes.len(),
                )
            };
            Shared(b)
        };
        let ib_u16_bytes: [u8; 6] = [0, 0, 1, 0, 2, 0];
        let hb_ib16 = make_shared_buf(&ib_u16_bytes);
        let ib16_tbuf = unsafe {
            let align = host
                .device
                .minimumTextureBufferAlignmentForPixelFormat(MTLPixelFormat::R16Uint)
                .max(1);
            let bpr = 6usize.next_multiple_of(align);
            let desc = MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                MTLPixelFormat::R16Uint,
                3,
                hb_ib16.0.resourceOptions(),
                MTLTextureUsage::ShaderRead,
            );
            Shared(
                hb_ib16
                    .0
                    .newTextureWithDescriptor_offset_bytesPerRow(&desc, 0, bpr)
                    .unwrap(),
            )
        };
        let enc_dec_pos = |mx: u32, my: u32, mz: u32| -> u32 {
            (24u32 << 27) | ((mx & 0xff) << 1) | ((my & 0xff) << 10) | ((mz & 0xff) << 19)
        };
        let va_cols: [u32; 8] = [
            0,
            enc_dec_pos(4, 0, 0),
            0,
            enc_dec_pos(0, 4, 0),
            0,
            enc_dec_pos(0, 0, 4),
            0,
            0,
        ];
        let hb_va = make_shared_buf(&bytemuck_u32(&va_cols));
        let heap_entries: [[u64; 3]; 3] = [
            [0, 0, 0],
            [
                hb_ib16.gpuAddress(),
                ib16_tbuf.gpuResourceID().to_raw(),
                6u64 | (1u64 << 63),
            ],
            [hb_va.gpuAddress(), 0, (va_cols.len() * 4) as u64],
        ];
        let heap = make_shared_buf(unsafe {
            std::slice::from_raw_parts(
                heap_entries.as_ptr().cast::<u8>(),
                size_of_val(&heap_entries),
            )
        });

        let m = |r: usize, dw: usize| r * 116 + dw * 4;
        let t339 = buf(
            host,
            116 * 16,
            &[
                // rec 10: non-clustered (`d6 = 0`) R16_UINT IB at heap[1], VA at heap[2] (stride 2)
                (m(10, 3), 1),
                (m(10, 5), 2),
                (m(10, 6), 0),
                (m(10, 7), 0),
                (m(10, 8), 2),
                // rec 11: M1 = 8 (constant K = 0)
                (m(11, 1), 8),
            ],
            0,
        );
        // Project hits to su = 0.5, sv = 0.5, zw = 0.5, cwp = 1.0 (matching t59 = 0 -> lin = 1.0).
        let b0 = buf(host, 512, &[(102 * 4, f(0.5)), (103 * 4, f(1.0))], 0);
        let t347 = buf(host, 64, &[], 0);
        let t340 = buf(host, 64 * 4, &[], 0);
        let t341 = buf(host, 64 * 4, &[], 0);
        let t346 = buf(host, 68 * 4, &[], 0);
        let b12 = buf(host, 4096, &[], 0);
        let t13 = buf(host, 2048, &[], 0);

        // With V = (0, 0, -1), R = 2(V.N)N - V has rv = dot(R, V) = -Rz:
        // - pixel (0,0): N = (0, 0, -1) -> R = (0, 0, -1), rv = +1.0 > 0.01 -> samples null t410
        //   (sn = (0, 0, -1)) -> ff = Rz = -1.0 < 0 -> REJECTED from screen reuse (bin 10).
        // - pixel (0,1): N = (0, 0.8, -0.6) (ou = 0.42857 -> u12 = 2925, ov = 1.0 -> v12 = 4095)
        //   -> R = (0, 0.96, +0.28), rv = -0.28 <= 0 (skips t410) -> ACCEPTED as screen reuse (bin 55).
        let oct_up = 0x8000_0000u32 | (4095u32 << 12) | 2925u32;
        let u37 = tex(host, MTLPixelFormat::R32Uint, 4, |x, y| {
            let w = if (x, y) == (0, 1) {
                oct_up
            } else {
                0x80ff_ffff
            };
            w.to_le_bytes().to_vec()
        });
        let t331 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            5.0f32.to_le_bytes().to_vec()
        });
        let t59 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            0.0f32.to_le_bytes().to_vec()
        });
        let t396 = tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
            1.0f32.to_le_bytes().to_vec()
        });
        let (t101, t102) = (
            tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
                0.0f32.to_le_bytes().to_vec()
            }),
            tex(host, MTLPixelFormat::R32Float, 4, |_, _| {
                0.0f32.to_le_bytes().to_vec()
            }),
        );
        let t212 = tex(host, MTLPixelFormat::RG32Float, 8, |_, _| vec![0; 8]);
        const SENTINEL: u32 = 0xdead_beef;

        // Pass 1: Mode 0 (rc0 = 0, rc3 = 0) -> verifies R16_UINT IB vertex colours in u38 for pixel (0,0).
        // Pass 2: Mode 1 (rc0 = 1, rc3 = 1) with null t410 (`&kernels.blank`) -> pixel (0,0) rejected, pixel (0,1) accepted.
        for (rc0, rc3) in [(0u32, 0u32), (1u32, 1u32)] {
            let u10 = buf(host, 64, &[], 0);
            let u50 = buf(host, 64, &[], 0);
            let u41 = buf(host, 4 * 3 * 64, &[], SENTINEL);
            let u43 = buf(host, 4 * 64, &[], SENTINEL);
            let u42 = buf(host, 4 * 128, &[], 0);
            let u40 = buf(host, 4 * 128, &[], 0);
            let dbg = buf(host, 16 * 64, &[], 0);
            let u38 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
                SENTINEL.to_le_bytes().to_vec()
            });
            let u36 = tex(host, MTLPixelFormat::R32Uint, 4, |_, _| {
                SENTINEL.to_le_bytes().to_vec()
            });
            let u32t = tex(host, MTLPixelFormat::RGBA32Float, 16, |_, _| {
                [f(-7.0); 4].iter().flat_map(|w| w.to_le_bytes()).collect()
            });

            let args = Args {
                rc0,
                rc2: 0,
                rc3,
                b405: 16,
                f405: 0,
                b408: 64,
                f408: 0,
                b16: 288,
                b17: 1024,
                b12t: 2048,
                n339: 16,
                b0: 512,
                n347: 16,
                n340: 4,
                n341: 4,
                n346: 4,
                bb12: 4096,
                b13: 2048,
                n10: 16,
                f10: 0,
                n50: 8,
                n41: 3 * 64,
                f41: 0,
                n43: 64,
                f43: 0,
                n42: 128,
                n40: 128,
                nheap: heap_entries.len() as u32,
                nmeta355: t355.instance_count,
                nmeta354: t354.instance_count,
                ndbg: 64,
                pad: 0,
            };
            let bound = Bound {
                tlases: [&t355, &t354, &t356],
                metas: [&meta355, &meta354],
                buffers: [
                    &t405, &t408, &t16, &b17, &t12, &t339, &b0, &t347, &t340, &t341, &t346, &b12,
                    &t13, &u10, &u50, &u41, &u43, &u42, &u40,
                ],
                heap: &heap,
                dbg: &dbg.0,
                textures: [
                    &u37,
                    &t331,
                    &t59,
                    &kernels.blank,
                    &t212,
                    &t396,
                    &t101,
                    &t102,
                    &u38,
                    &u32t,
                    &u36,
                ],
                args,
            };
            let before: [u32; STATS] = unsafe {
                kernels
                    .stats
                    .contents()
                    .as_ptr()
                    .cast::<[u32; STATS]>()
                    .read_volatile()
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let encoder = cmd.computeCommandEncoder().unwrap();
            for res in [&hb_ib16, &hb_va] {
                encoder
                    .useResource_usage(ProtocolObject::from_ref(&*res.0), MTLResourceUsage::Read);
            }
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*ib16_tbuf.0),
                MTLResourceUsage::Read,
            );
            encode(&encoder, &pso, kernels, &bound);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            encoder.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
            let after: [u32; STATS] = unsafe {
                kernels
                    .stats
                    .contents()
                    .as_ptr()
                    .cast::<[u32; STATS]>()
                    .read_volatile()
            };
            let counted: Vec<u32> = (0..STATS)
                .map(|i| after[i].wrapping_sub(before[i]))
                .collect();

            if rc0 == 0 {
                let colour = texels(&u38, 1);
                let dec = |w: u32| -> [f32; 3] {
                    let sc = 2.0f32.powi((w >> 27) as i32 - 24);
                    let ch = |sh: u32| {
                        let sg = if (w >> sh) & 1 != 0 { -1.0 } else { 1.0 };
                        let mg = ((w >> sh) & 0x1fe) as f32;
                        sg * mg * sc
                    };
                    [ch(0), ch(9), ch(18)]
                };
                let rgb = dec(colour[0]);
                for (got, want) in rgb.into_iter().zip([2.0f32, 2.0, 4.0]) {
                    assert!(
                        (got - want).abs() < 0.04,
                        "R16_UINT IB u38 {rgb:?} want (2, 2, 4)"
                    );
                }
            } else {
                let bins = texels(&u36, 1);
                // Pixel (0,0) has rv = +1 > 0.01 and null t410 -> sn = (0,0,-1), ff = Rz = -1 < 0 -> rejected (bin 10).
                // Pixel (0,1) has rv < 0 (skips t410) -> accepted as screen reuse (bin 55).
                assert_eq!(
                    counted[15], 1,
                    "expected 1 screen_resolved with null t410: {counted:?}"
                );
                assert_eq!(
                    bins[0], 10,
                    "pixel (0,0) must be rejected by null t410 normal check"
                );
                assert_eq!(bins[8], 55, "pixel (0,1) must be accepted for screen reuse");
            }
        }

        for v in [va_hit, va_up, va_near, va_far, va_356] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop(mem);
    }

    fn bytemuck_u32(s: &[u32]) -> Vec<u8> {
        s.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn half_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let frac = (b >> 13) & 0x3ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (frac as u16)
        }
    }
}
