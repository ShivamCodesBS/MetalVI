//! `XH_GPU_RT=metal`: hand-written Metal 3 ray-tracing kernels replacing the title's twin
//! world-space GI probe V-buffer tracers:
//! - `b58eb3ca6ee46427` (`CS_IrradianceCache_GatherVBuffer_WithFar_cc76bb5a`)
//! - `3592426e3e9142d8` (`CS_Primary_GatherVBuffer_WithFar_cc76bb5a`)
//!
//! Both share `rt_gather_vbuffer.metal` (`PRIMARY` defined for `3592426e`, undefined for
//! `b58eb3ca`), compiled with `rt_common.metal` prepended.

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
use super::record::DrawCall;
use super::rt_accel;
use super::rt_common::{buffer, is_depth, is_sint, is_uint, texture};
use super::{Buffer, Host, Texture};

pub(super) const HASH_IRRADIANCE: &str = "b58eb3ca6ee46427";
pub(super) const HASH_PRIMARY: &str = "3592426e3e9142d8";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_gather_vbuffer.metal")
);

const GROUP_IRRADIANCE: [u32; 3] = [32, 1, 1];
const GROUP_PRIMARY: [u32; 3] = [8, 4, 1];
const STATS: usize = 16;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Kernels {
    irradiance: Option<Pipeline>,
    primary: Option<Pipeline>,
    stats_irradiance: Buffer,
    stats_primary: Buffer,
    blank: Texture,
    dummy: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

fn compile(host: &Host, primary: bool) -> Option<Pipeline> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    opts.setMathMode(MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, text) = super::rt_common::prepare(SOURCE);
    opts.setMathMode(mode);
    let mut source = String::with_capacity(text.len() + 32);
    if primary {
        source.push_str("#define PRIMARY 1\n");
    }
    source.push_str(&super::direct::kernel_source(&text));
    let lib: Retained<ProtocolObject<dyn MTLLibrary>> = match host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
    {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: gather_vbuffer ({}) does not compile: {}",
                if primary { "primary" } else { "irradiance" },
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_gather_vbuffer"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: gather_vbuffer ({}) pipeline failed: {}",
                if primary { "primary" } else { "irradiance" },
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
            use objc2_metal::{
                MTLOrigin, MTLPixelFormat, MTLRegion, MTLResourceOptions, MTLSize, MTLStorageMode,
                MTLTextureDescriptor, MTLTextureUsage,
            };
            let stats_irradiance =
                super::Shared(host.device.newBufferWithLength_options(
                    STATS * 4,
                    MTLResourceOptions::StorageModeShared,
                )?);
            let stats_primary =
                super::Shared(host.device.newBufferWithLength_options(
                    STATS * 4,
                    MTLResourceOptions::StorageModeShared,
                )?);
            let dummy = super::Shared(
                host.device
                    .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)?,
            );
            // SAFETY: 1x1 zero RGBA8Unorm texture used when prev-frame distance texture is null.
            let blank = unsafe {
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
                irradiance: compile(host, false),
                primary: compile(host, true),
                stats_irradiance,
                stats_primary,
                blank,
                dummy,
            })
        })
        .as_ref()
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GatherArgs {
    b339: u32,
    f339: u32,
    b12: u32,
    n340: u32,
    n348: u32,
    n347: u32,
    n341: u32,
    n64: u32,
    n65: u32,
    n358: u32,
    n7: u32,
    b_prev_idx: u32,
    f_prev_idx: u32,
    b0: u32,
    bb3: u32,
    n44: u32,
    f44: u32,
    n10: u32,
    f10: u32,
    n46: u32,
    n43: u32,
    f43: u32,
    n48: u32,
    n45: u32,
    n47: u32,
    f47: u32,
    n49: u32,
    f49: u32,
    n9: u32,
    f9: u32,
    nheap: u32,
    nmeta_near: u32,
    nmeta_far: u32,
    has_prev_tex: u32,
    _pad0: u32,
    _pad1: u32,
}

pub(crate) static DISPATCHES_IRRADIANCE: AtomicU64 = AtomicU64::new(0);
pub(crate) static DISPATCHES_PRIMARY: AtomicU64 = AtomicU64::new(0);

fn view_format(handle: u64) -> Option<u32> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => Some(d[0]),
        View::Shader(_, None) | View::Unordered(_, _, None) => Some(0),
        View::Placed(_, _, d) => Some(d[0]),
        _ => None,
    }
}

fn one_word(handle: u64) -> bool {
    matches!(view_format(handle), Some(0 | 39 | 41 | 42 | 43))
}

fn typed_x(handle: u64) -> Option<u32> {
    let f = view_format(handle)?;
    matches!(f, 0 | 39 | 41 | 42 | 43 | 54 | 56 | 57 | 61 | 62).then_some(f)
}

fn typed_xy(handle: u64) -> Option<u32> {
    let f = view_format(handle)?;
    matches!(f, 0 | 15 | 16 | 17 | 18 | 33 | 34 | 35 | 36 | 37).then_some(f)
}

fn element_x(format: u32) -> u64 {
    match format {
        54 | 56 | 57 => 2,
        61 | 62 => 1,
        _ => 4,
    }
}

fn count(handle: u64, size: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

fn optional_buf(
    run: &mut Run<'_>,
    handle: u64,
    least: usize,
    dummy: &Buffer,
) -> ((Buffer, usize), bool) {
    match buffer(run, handle, least, false) {
        Some(b) => (b, true),
        None => ((dummy.clone(), 0), false),
    }
}

pub(super) fn dispatch(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    primary: bool,
) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = kernels(host).ok_or("gather_vbuffer: kernels unavailable")?;
    let pipeline = if primary {
        kernels
            .primary
            .as_ref()
            .ok_or("gather_vbuffer: primary pipeline unavailable")?
    } else {
        kernels
            .irradiance
            .as_ref()
            .ok_or("gather_vbuffer: irradiance pipeline unavailable")?
    };

    let root = record.root();
    let t4 = table(root, 0).ok_or("gather_vbuffer: no root table 0")?;
    let t5 = table(root, 1).ok_or("gather_vbuffer: no root table 1")?;
    let h4 = |dword: u64| t4 + dword * 4;
    let h5 = |dword: u64| t5 + dword * 4;

    let heap = record.state.heaps[0];
    if heap == 0 {
        return Err("gather_vbuffer: no descriptor heap");
    }

    let tlas = |handle: u64,
                none: &'static str,
                unbuilt: &'static str|
     -> Result<std::sync::Arc<rt_accel::RtTlasEntry>, &'static str> {
        let va = rt_accel::tlas_va_from_handle(handle).ok_or(none)?;
        rt_accel::get_tlas(va).ok_or(unbuilt)
    };
    let t355 = tlas(
        h5(32),
        "gather_vbuffer: no t355 (near)",
        "gather_vbuffer: t355 not built",
    )?;
    let t356 = tlas(
        h5(16),
        "gather_vbuffer: no t356 (far)",
        "gather_vbuffer: t356 not built",
    )?;
    let t357 = tlas(
        h5(48),
        "gather_vbuffer: no t357 (vis)",
        "gather_vbuffer: t357 not built",
    )?;
    let meta_near = t355
        .instance_meta
        .clone()
        .ok_or("gather_vbuffer: t355 missing instance_meta")?;
    let meta_far = t356
        .instance_meta
        .clone()
        .ok_or("gather_vbuffer: t356 missing instance_meta")?;

    for (dw, why) in [
        (72, "gather_vbuffer: u46 is not 32-bit word"),
        (88, "gather_vbuffer: u48 is not 32-bit word"),
        (96, "gather_vbuffer: u45 is not 32-bit word"),
    ] {
        if !one_word(h5(dw)) {
            return Err(why);
        }
    }

    let f339 = typed_xy(h5(0)).ok_or("gather_vbuffer: unsupported t339 format")?;
    let f44 = typed_x(h5(56)).ok_or("gather_vbuffer: unsupported u44 format")?;
    let f10 = typed_x(h5(64)).ok_or("gather_vbuffer: unsupported u10 format")?;
    let f43 = typed_x(h5(80)).ok_or("gather_vbuffer: unsupported u43 format")?;
    let f47 = typed_x(h5(104)).ok_or("gather_vbuffer: unsupported u47 format")?;
    let f49 = typed_x(h5(112)).ok_or("gather_vbuffer: unsupported u49 format")?;
    let f9 = if primary {
        typed_x(h4(728)).unwrap_or(0)
    } else {
        0
    };
    let prev_idx_h = if primary { h4(40) } else { h4(16) };
    let prev_tex_h = if primary { h4(712) } else { h4(496) };
    let f_prev_idx = typed_x(prev_idx_h).unwrap_or(0);

    let u36 = texture(run, heap, h5(120)).ok_or("gather_vbuffer: missing u36 distance atlas")?;
    if is_uint(u36.pixelFormat()) || is_sint(u36.pixelFormat()) || is_depth(u36.pixelFormat()) {
        return Err("gather_vbuffer: u36 is not a float texture");
    }
    let (prev_tex, has_prev_tex) = match texture(run, heap, prev_tex_h) {
        Some(t)
            if !is_uint(t.pixelFormat())
                && !is_sint(t.pixelFormat())
                && !is_depth(t.pixelFormat()) =>
        {
            (t, 1u32)
        }
        _ => (kernels.blank.clone(), 0u32),
    };

    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes)
                .ok_or(concat!("gather_vbuffer: missing ", $what))?
        };
    }
    let b_t339 = buf!(h5(0), 8, false, "t339");
    let b_t12 = buf!(h4(160), 2044, false, "t12");
    let b_t340 = buf!(h4(104), 116, false, "t340");
    let (b_t348, has_348) = optional_buf(run, h4(120), 4, &kernels.dummy);
    let (b_t347, has_347) = optional_buf(run, h4(8), 68, &kernels.dummy);
    let (b_t341, has_341) = optional_buf(run, h5(40), 64, &kernels.dummy);
    let (b_t64, has_64) = optional_buf(run, h4(48), 32, &kernels.dummy);
    let (b_t65, has_65) = optional_buf(run, h4(232), 8, &kernels.dummy);
    let (b_t358, has_358) = optional_buf(run, h4(272), 100, &kernels.dummy);
    let (b_t7, has_7) = optional_buf(run, h4(288), 48, &kernels.dummy);
    let (b_prev_idx, has_prev_idx) = optional_buf(run, prev_idx_h, 4, &kernels.dummy);
    let b_b0 = buf!(h5(128), 416, false, "b0");
    let b_b3 = buf!(h5(136), 512, false, "b3");

    let b_u44 = buf!(h5(56), 12, true, "u44");
    let b_u10 = buf!(h5(64), 4, true, "u10");
    let b_u46 = buf!(h5(72), 4, true, "u46");
    let b_u43 = buf!(h5(80), 6, true, "u43");
    let b_u48 = buf!(h5(88), 4, true, "u48");
    let b_u45 = buf!(h5(96), 4, true, "u45");
    let b_u47 = buf!(h5(104), 2, true, "u47");
    let b_u49 = buf!(h5(112), 4, true, "u49");
    let (b_u9, n9) = if primary {
        match buffer(run, h4(728), 4, true) {
            Some(b) => (b, count(h4(728), element_x(f9))),
            None => ((kernels.dummy.clone(), 0), 0),
        }
    } else {
        ((kernels.dummy.clone(), 0), 0)
    };

    let mut args = GatherArgs {
        b339: count(h5(0), 1),
        f339,
        b12: count(h4(160), 1),
        n340: count(h4(104), 116),
        n348: if has_348 { count(h4(120), 4) } else { 0 },
        n347: if has_347 { count(h4(8), 68) } else { 0 },
        n341: if has_341 { count(h5(40), 64) } else { 0 },
        n64: if has_64 { count(h4(48), 32) } else { 0 },
        n65: if has_65 { count(h4(232), 8) } else { 0 },
        n358: if has_358 { count(h4(272), 100) } else { 0 },
        n7: if has_7 { count(h4(288), 48) } else { 0 },
        b_prev_idx: if has_prev_idx {
            count(prev_idx_h, 1)
        } else {
            0
        },
        f_prev_idx,
        b0: count(h5(128), 1),
        bb3: count(h5(136), 1),
        n44: count(h5(56), element_x(f44)),
        f44,
        n10: count(h5(64), element_x(f10)),
        f10,
        n46: count(h5(72), 4),
        n43: count(h5(80), element_x(f43)),
        f43,
        n48: count(h5(88), 4),
        n45: count(h5(96), 4),
        n47: count(h5(104), element_x(f47)),
        f47,
        n49: count(h5(112), element_x(f49)),
        f49,
        n9,
        f9,
        nheap: 0,
        nmeta_near: t355.instance_count,
        nmeta_far: t356.instance_count,
        has_prev_tex,
        _pad0: 0,
        _pad1: 0,
    };

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(primary, &call);
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    let Some(mirror) = run.native_heap(&encoder, record) else {
        run.end_native_pass(0);
        return Err("gather_vbuffer: no view heap");
    };
    args.nheap = mirror.count();

    let stats_buf = if primary {
        &kernels.stats_primary
    } else {
        &kernels.stats_irradiance
    };
    let bound = Bound {
        tlases: [&t355, &t356, &t357],
        metas: [&meta_near, &meta_far],
        buffers: [
            &b_t339,
            &b_t12,
            &b_t340,
            &b_t348,
            &b_t347,
            &b_t341,
            &b_t64,
            &b_t65,
            &b_t358,
            &b_t7,
            &b_prev_idx,
            &b_b0,
            &b_b3,
            &b_u44,
            &b_u10,
            &b_u46,
            &b_u43,
            &b_u48,
            &b_u45,
            &b_u47,
            &b_u49,
            &b_u9,
        ],
        heap: &mirror.buffer,
        stats: stats_buf,
        textures: [&prev_tex, &u36],
        args,
    };
    encode(&encoder, pipeline, &bound);
    call.dispatch(
        &encoder,
        if primary {
            GROUP_PRIMARY
        } else {
            GROUP_IRRADIANCE
        },
    );
    run.end_native_pass(super::exec::SCOPE_ALL);
    if primary {
        DISPATCHES_PRIMARY.fetch_add(1, Ordering::Relaxed);
    } else {
        DISPATCHES_IRRADIANCE.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

static LAST_CALL_IRR: Mutex<String> = Mutex::new(String::new());
static LAST_CALL_PRI: Mutex<String> = Mutex::new(String::new());

fn note_call(primary: bool, call: &super::draw::NativeCall) {
    use super::draw::NativeCall;
    let text = match call {
        NativeCall::Groups(list, threads) => {
            format!("{:?}{}", list, if *threads { " (threads)" } else { "" })
        }
        NativeCall::Indirect { commands, .. } => {
            format!("indirect, bounded on the GPU: {commands} record(s)")
        }
    };
    let slot = if primary {
        &LAST_CALL_PRI
    } else {
        &LAST_CALL_IRR
    };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

pub(super) fn stats_line(primary: bool) -> String {
    use objc2_metal::MTLBuffer as _;
    let Some(host) = super::host() else {
        return String::new();
    };
    let Some(k) = kernels(host) else {
        return "no kernel".to_owned();
    };
    let buf = if primary {
        &k.stats_primary
    } else {
        &k.stats_irradiance
    };
    // SAFETY: `buf` holds `STATS` u32 counters in shared memory.
    let w: [u32; STATS] = unsafe {
        buf.contents()
            .as_ptr()
            .cast::<[u32; STATS]>()
            .read_volatile()
    };
    let last = if primary {
        &LAST_CALL_PRI
    } else {
        &LAST_CALL_IRR
    }
    .lock()
    .unwrap_or_else(|e| e.into_inner())
    .clone();
    let dispatches = if primary {
        DISPATCHES_PRIMARY.load(Ordering::Relaxed)
    } else {
        DISPATCHES_IRRADIANCE.load(Ordering::Relaxed)
    };
    format!(
        "last call {last}; dispatches={dispatches} lanes={} near={} near_hits={} far={} far_hits={} retries={} phase2={} phase2_hits={} backface={} misses={} t357_flags={} mat_flags={} u45_adds={} u10_marks={} u9_marks={} not_finite={}",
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
        w[15]
    )
}

struct Bound<'a> {
    tlases: [&'a rt_accel::RtTlasEntry; 3],
    metas: [&'a Buffer; 2],
    buffers: [&'a (Buffer, usize); 22],
    heap: &'a Buffer,
    stats: &'a Buffer,
    textures: [&'a Texture; 2],
    args: GatherArgs,
}

fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    b: &Bound<'_>,
) {
    encoder.setComputePipelineState(pipeline);
    // SAFETY: buffer and texture slots match `cs_gather_vbuffer` in `rt_gather_vbuffer.metal`.
    unsafe {
        for (i, tlas) in b.tlases.iter().enumerate() {
            encoder.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), i);
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*tlas.accel),
                MTLResourceUsage::Read,
            );
            tlas.use_blases(encoder);
        }
        for (i, meta) in b.metas.iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(&meta.0), 0, 3 + i);
            encoder.useResource_usage(ProtocolObject::from_ref(&*meta.0), MTLResourceUsage::Read);
        }
        for (i, (buf, off)) in b.buffers.iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(&buf.0), *off, 5 + i);
            let usage = if i >= 13 {
                MTLResourceUsage::Read | MTLResourceUsage::Write
            } else {
                MTLResourceUsage::Read
            };
            encoder.useResource_usage(ProtocolObject::from_ref(&*buf.0), usage);
        }
        encoder.setBuffer_offset_atIndex(Some(&b.heap.0), 0, 27);
        encoder.useResource_usage(ProtocolObject::from_ref(&*b.heap.0), MTLResourceUsage::Read);
        encoder.setBytes_length_atIndex(
            NonNull::new((&b.args as *const GatherArgs).cast_mut().cast()).expect("non-null"),
            std::mem::size_of::<GatherArgs>(),
            28,
        );
        encoder.setBuffer_offset_atIndex(Some(&b.stats.0), 0, 29);
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*b.stats.0),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        encoder.setTexture_atIndex(Some(&b.textures[0].0), 0);
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*b.textures[0].0),
            MTLResourceUsage::Read,
        );
        encoder.setTexture_atIndex(Some(&b.textures[1].0), 1);
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*b.textures[1].0),
            MTLResourceUsage::Write,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{self, RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLPixelFormat,
        MTLRegion, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor,
        MTLTextureUsage,
    };

    fn make_buf(host: &Host, bytes: &[u8]) -> (Buffer, usize) {
        let len = bytes.len().max(64);
        let b = host
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                b.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        (super::super::Shared(b), 0)
    }

    fn zero_buf(host: &Host, len: usize) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(len.max(64), MTLResourceOptions::StorageModeShared)
            .unwrap();
        (super::super::Shared(b), 0)
    }

    fn read_u32s(buf: &Buffer, n: usize) -> Vec<u32> {
        let mut out = vec![0u32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.contents().as_ptr().cast::<u32>(),
                out.as_mut_ptr(),
                n,
            );
        }
        out
    }

    fn build_box_tlas(
        host: &Host,
        views: &mut Views,
        blas_va: u64,
        tlas_va: u64,
        z_plane: f32,
    ) -> std::sync::Arc<rt_accel::RtTlasEntry> {
        let verts: [[f32; 3]; 4] = [
            [-20.0, -20.0, z_plane],
            [20.0, 20.0, z_plane],
            [20.0, -20.0, z_plane],
            [-20.0, 20.0, z_plane],
        ];
        // Front-facing clockwise when viewed from origin (0,0,0) looking toward +Z:
        // (0, 2, 1) has edge0=(+40,0,0), edge1=(+40,+40,0) -> normal +Z away from origin (CCW);
        // (0, 1, 2) has normal -Z toward origin (CW = front-facing in D3D12/Metal default).
        let indices: [u32; 6] = [0, 1, 2, 0, 3, 1];
        let blas_build = RtBuild {
            dest_va: blas_va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![RtGeometrySpec {
                kind: 0,
                flags: 1,
                transform_va: 0,
                index_format: 42,
                vertex_format: 6,
                index_count: 6,
                vertex_count: 4,
                index_va: indices.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        let mut inst = [0u8; 64];
        for (i, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        // dw12: InstanceID=5 | InstanceMask=0x58<<24
        inst[48..52].copy_from_slice(&(5u32 | (0x58u32 << 24)).to_le_bytes());
        // dw13: Contribution=0 | flags=0
        inst[52..56].copy_from_slice(&0u32.to_le_bytes());
        // dw14..15: BLAS VA
        inst[56..64].copy_from_slice(&blas_va.to_le_bytes());
        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: inst.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };
        let cmd = host.queue.commandBuffer().unwrap();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, views, &mut scratch, &blas_build, 1).is_some()
        );
        assert!(
            rt_accel::encode_build_on(host, &cmd, views, &mut scratch, &tlas_build, 1).is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();
        rt_accel::get_tlas(tlas_va).expect("tlas built")
    }

    #[test]
    fn rt_gather_vbuffer_compiles_and_traces_both_variants() {
        let Some(host) = super::super::test_host() else {
            return;
        };
        let k = kernels(host).expect("gather_vbuffer kernels");
        let pipe_irr = k.irradiance.as_ref().expect("irradiance pipeline compiled");
        let pipe_pri = k.primary.as_ref().expect("primary pipeline compiled");

        let mut views = Views::default();
        let tlas = build_box_tlas(host, &mut views, 0x9001_0000, 0x9002_0000, 5.0);
        let meta = tlas.instance_meta.clone().unwrap();

        for primary in [false, true] {
            // t339: 1 probe at cell (0,0,0), cascade=0, bit31=0 (near only), probe_id=0.
            let t339 = make_buf(host, &[0u8; 8]);
            // t12 (2044 bytes): dim_xy=1, dim_z=1, center=(0,0,0), ext=(1,1), N=8 at 0x588, near_radius=100 at 0x7c8
            let mut t12_bytes = vec![0u8; 2044];
            let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes())
            };
            let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes())
            };
            put_u32(&mut t12_bytes, 0x408, 1);
            put_u32(&mut t12_bytes, 0x40c, 1);
            put_f32(&mut t12_bytes, 0x410 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x46c, 1.0);
            put_u32(&mut t12_bytes, 0x588, 8);
            put_u32(&mut t12_bytes, 0x58c, 1);
            put_u32(&mut t12_bytes, 0x590, 1);
            put_f32(&mut t12_bytes, 0x594 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x5f0, 1.0);
            put_f32(&mut t12_bytes, 0x7c8, 100.0);
            let t12 = make_buf(host, &t12_bytes);

            // t340: 1 material record (116 bytes), two-sided (M0=0x100) so the z=+5
            // plane commits regardless of winding when forced non-opaque.
            let mut t340_bytes = vec![0u8; 116];
            put_u32(&mut t340_bytes, 0, 0x100);
            let t340 = make_buf(host, &t340_bytes);

            let b0 = zero_buf(host, 512);
            let mut b3_bytes = vec![0u8; 512];
            put_f32(&mut b3_bytes, 0x40, 100.0);
            put_f32(&mut b3_bytes, 0x44, 100.0);
            let b3 = make_buf(host, &b3_bytes);
            let dummy = zero_buf(host, 256);

            let u44 = zero_buf(host, 64 * 3 * 4);
            let u10 = zero_buf(host, 64);
            let u46 = zero_buf(host, 64);
            let u43 = zero_buf(host, 64 * 6 * 4);
            let u48 = zero_buf(host, 64);
            let u45 = zero_buf(host, 64);
            let u47 = zero_buf(host, 64);
            let u49 = zero_buf(host, 64 * 4);
            let u9 = zero_buf(host, 64);
            let heap = zero_buf(host, 24);
            let stats = zero_buf(host, STATS * 4);

            // u36: 10x10 R32Float texture (1 probe of 8x8 + 1px border).
            let u36 = unsafe {
                let d =
                    MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                        MTLPixelFormat::R32Float,
                        10,
                        10,
                        false,
                    );
                d.setUsage(MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead);
                d.setStorageMode(MTLStorageMode::Shared);
                super::super::Shared(host.device.newTextureWithDescriptor(&d).unwrap())
            };

            let args = GatherArgs {
                b339: 8,
                f339: 17,
                b12: 2044,
                n340: 1,
                b0: 512,
                bb3: 512,
                n44: 64 * 3,
                f44: 42,
                n10: 16,
                f10: 42,
                n46: 16,
                n43: 64 * 6,
                f43: 42,
                n48: 16,
                n45: 16,
                n47: 16,
                f47: 57,
                n49: 64,
                f49: 42,
                n9: 16,
                f9: 42,
                nheap: 1,
                nmeta_near: 1,
                nmeta_far: 1,
                has_prev_tex: 0,
                ..Default::default()
            };

            let bound = Bound {
                tlases: [&tlas, &tlas, &tlas],
                metas: [&meta, &meta],
                buffers: [
                    &t339, &t12, &t340, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                    &dummy, &b0, &b3, &u44, &u10, &u46, &u43, &u48, &u45, &u47, &u49, &u9,
                ],
                heap: &heap.0,
                stats: &stats.0,
                textures: [&k.blank, &u36],
                args,
            };

            let cmd = host.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            encode(&enc, if primary { pipe_pri } else { pipe_irr }, &bound);
            let group = if primary {
                GROUP_PRIMARY
            } else {
                GROUP_IRRADIANCE
            };
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group[0] as usize,
                    height: group[1] as usize,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();

            let s = read_u32s(&stats.0, STATS);
            assert_eq!(s[0], 64, "all 64 probe rays ran (primary={primary})");
            assert_eq!(
                s[8], 0,
                "opaque geometry never triggers backface invalidation (primary={primary})"
            );
            assert!(
                s[2] >= 20 && s[2] <= 44,
                "upper hemisphere hits z=+5 plane: got {} hits (primary={primary})",
                s[2]
            );
            assert!(
                s[9] >= 20 && s[9] <= 44,
                "lower hemisphere misses: got {} misses (primary={primary})",
                s[9]
            );
            assert_eq!(s[2] + s[9], 64, "hits + misses == 64 (primary={primary})");

            let u45_val = read_u32s(&u45.0, 1)[0];
            let u46_val = read_u32s(&u46.0, 1)[0];
            assert_eq!(
                u45_val, s[2],
                "u45 bin histogram matches hit count (primary={primary})"
            );
            assert_eq!(
                u46_val, s[2],
                "u46 wave-reduced probe hit count matches hit count (primary={primary})"
            );

            // Verify u36 distance atlas wrote both finite hit distances (~5..25) and 10000.0 misses + borders.
            let mut dists = [0.0f32; 100];
            unsafe {
                u36.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    NonNull::new(dists.as_mut_ptr().cast()).unwrap(),
                    10 * 4,
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: 10,
                            height: 10,
                            depth: 1,
                        },
                    },
                    0,
                );
            }
            assert!(
                dists.iter().all(|&d| d > 0.0),
                "all 100 atlas texels (64 interior + 36 border) populated (primary={primary})"
            );
            assert!(
                dists.iter().any(|&d| d >= 4.9 && d <= 20.0),
                "contains real hit distances >= 5.0 (primary={primary})"
            );
            assert!(
                dists.iter().any(|&d| (d - 10000.0).abs() < 1.0),
                "contains 10000.0 miss distances (primary={primary})"
            );
        }
    }

    fn build_plane_tlas(
        host: &Host,
        views: &mut Views,
        blas_va: u64,
        tlas_va: u64,
        z_plane: f32,
        backface_from_origin: bool,
    ) -> std::sync::Arc<rt_accel::RtTlasEntry> {
        let verts: [[f32; 3]; 4] = [
            [-20.0, -20.0, z_plane],
            [20.0, 20.0, z_plane],
            [20.0, -20.0, z_plane],
            [-20.0, 20.0, z_plane],
        ];
        let indices: [u32; 6] = if backface_from_origin {
            [0, 2, 1, 0, 1, 3]
        } else {
            [0, 1, 2, 0, 3, 1]
        };
        let blas_build = RtBuild {
            dest_va: blas_va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![RtGeometrySpec {
                kind: 0,
                flags: 1,
                transform_va: 0,
                index_format: 42,
                vertex_format: 6,
                index_count: 6,
                vertex_count: 4,
                index_va: indices.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        let mut inst = [0u8; 64];
        for (i, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(5u32 | (0x58u32 << 24)).to_le_bytes());
        inst[52..56].copy_from_slice(&0u32.to_le_bytes());
        inst[56..64].copy_from_slice(&blas_va.to_le_bytes());
        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: inst.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };
        let cmd = host.queue.commandBuffer().unwrap();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, views, &mut scratch, &blas_build, 1).is_some()
        );
        assert!(
            rt_accel::encode_build_on(host, &cmd, views, &mut scratch, &tlas_build, 1).is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();
        rt_accel::get_tlas(tlas_va).expect("tlas built")
    }

    /// Verifies three gather_vbuffer fixes & paths:
    /// 1. `prev_dist == 0.0f` (from previous-frame backface invalidation) gives `tmax1 = 0.0f`:
    ///    Phase 1 cleanly misses without incrementing `GS_NOT_FINITE`, and Phase 2 extends & hits.
    /// 2. NEAR backface-only rays with `with_far_p1 = true` and `ext > 0` still run FAR retry
    ///    carrying `side.t_back` (matching ISA `b58eb3ca` 0x506c..0x9198) and finalize backface.
    /// 3. Primary `u9` Grid A water-plane marking (`M0 & 0x200` within 20m & inside frustum).
    #[test]
    fn rt_gather_vbuffer_zero_prev_dist_backface_retry_and_u9_water() {
        let Some(host) = super::super::test_host() else {
            return;
        };
        let k = kernels(host).expect("gather_vbuffer kernels");
        let pipe_irr = k.irradiance.as_ref().expect("irradiance pipeline compiled");
        let pipe_pri = k.primary.as_ref().expect("primary pipeline compiled");

        let mut views = Views::default();
        let tlas_front = build_plane_tlas(host, &mut views, 0x9011_0000, 0x9012_0000, 5.0, false);
        let tlas_back = build_plane_tlas(host, &mut views, 0x9013_0000, 0x9014_0000, 5.0, true);
        let tlas_far_miss =
            build_plane_tlas(host, &mut views, 0x9015_0000, 0x9016_0000, 500.0, false);
        let meta_front = tlas_front.instance_meta.clone().unwrap();
        let meta_back = tlas_back.instance_meta.clone().unwrap();
        let meta_far = tlas_far_miss.instance_meta.clone().unwrap();

        let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes())
        };
        let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes())
        };

        let make_tex_r32f = |val: f32| unsafe {
            let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Float,
                10,
                10,
                false,
            );
            d.setUsage(MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead);
            d.setStorageMode(MTLStorageMode::Shared);
            let t = host.device.newTextureWithDescriptor(&d).unwrap();
            let pixels = [val; 100];
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: 10,
                        height: 10,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(pixels.as_ptr().cast_mut().cast()).unwrap(),
                10 * 4,
            );
            super::super::Shared(t)
        };

        // ---- Case 1: prev_dist == 0.0f -> tmax1 = 0.0f must NOT count as GS_NOT_FINITE.
        for primary in [false, true] {
            let t339 = make_buf(host, &[0u8; 8]);
            let mut t12_bytes = vec![0u8; 2044];
            put_u32(&mut t12_bytes, 0x408, 1);
            put_u32(&mut t12_bytes, 0x40c, 1);
            put_f32(&mut t12_bytes, 0x410 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x46c, 1.0);
            put_u32(&mut t12_bytes, 0x588, 8);
            put_u32(&mut t12_bytes, 0x58c, 1);
            put_u32(&mut t12_bytes, 0x590, 1);
            put_f32(&mut t12_bytes, 0x594 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x5f0, 1.0);
            put_f32(&mut t12_bytes, 0x7c8, 100.0);
            let t12 = make_buf(host, &t12_bytes);
            let mut t340_bytes = vec![0u8; 116];
            put_u32(&mut t340_bytes, 0, 0x100);
            let t340 = make_buf(host, &t340_bytes);
            // prev_idx = 0 (valid probe at tile (0,0), bit 29 clear) + prev_tex filled with 0.0f.
            let prev_idx = zero_buf(host, 16);
            let prev_tex = make_tex_r32f(0.0f32);
            let u36 = make_tex_r32f(-1.0f32);
            let b0 = zero_buf(host, 512);
            let mut b3_bytes = vec![0u8; 512];
            put_f32(&mut b3_bytes, 0x40, 100.0);
            put_f32(&mut b3_bytes, 0x44, 100.0);
            let b3 = make_buf(host, &b3_bytes);
            let dummy = zero_buf(host, 256);
            let (u44, u10, u46, u43, u48, u45, u47, u49, u9) = (
                zero_buf(host, 64 * 3 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 6 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 4),
                zero_buf(host, 64),
            );
            let heap = zero_buf(host, 24);
            let stats = zero_buf(host, STATS * 4);
            let args = GatherArgs {
                b339: 8,
                f339: 17,
                b12: 2044,
                n340: 1,
                b_prev_idx: 16,
                f_prev_idx: 42,
                b0: 512,
                bb3: 512,
                n44: 64 * 3,
                f44: 42,
                n10: 16,
                f10: 42,
                n46: 16,
                n43: 64 * 6,
                f43: 42,
                n48: 16,
                n45: 16,
                n47: 16,
                f47: 57,
                n49: 64,
                f49: 42,
                n9: 16,
                f9: 42,
                nheap: 1,
                nmeta_near: 1,
                nmeta_far: 1,
                has_prev_tex: 1,
                ..Default::default()
            };
            let bound = Bound {
                tlases: [&tlas_front, &tlas_far_miss, &tlas_far_miss],
                metas: [&meta_front, &meta_far],
                buffers: [
                    &t339, &t12, &t340, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                    &prev_idx, &b0, &b3, &u44, &u10, &u46, &u43, &u48, &u45, &u47, &u49, &u9,
                ],
                heap: &heap.0,
                stats: &stats.0,
                textures: [&prev_tex, &u36],
                args,
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            encode(&enc, if primary { pipe_pri } else { pipe_irr }, &bound);
            let group = if primary {
                GROUP_PRIMARY
            } else {
                GROUP_IRRADIANCE
            };
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group[0] as usize,
                    height: group[1] as usize,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let s = read_u32s(&stats.0, STATS);
            assert_eq!(
                s[15], 0,
                "prev_dist==0.0 (tmax1==0.0) must not increment not_finite (primary={primary}): {s:?}"
            );
            assert_eq!(
                s[6], 64,
                "all 64 zero-tmax1 rays cleanly fall through to Phase 2 (primary={primary}): {s:?}"
            );
            assert!(
                s[7] >= 20 && s[7] <= 44,
                "Phase 2 hits z=+5 plane: got {} (primary={primary})",
                s[7]
            );
        }

        // ---- Case 2: NEAR backface-only with with_far_p1=true and ext > 0 retries FAR carrying side.t_back.
        {
            let mut t339_bytes = [0u8; 8];
            put_u32(&mut t339_bytes, 0, 0x8000_0000); // cascade=4, with_far_p1=true, linear=0
            let t339 = make_buf(host, &t339_bytes);
            let mut t12_bytes = vec![0u8; 2044];
            put_u32(&mut t12_bytes, 0x58c, 1);
            put_u32(&mut t12_bytes, 0x590, 1);
            put_f32(&mut t12_bytes, 0x594 + 4 * 16 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x5f0 + 4 * 16, 1.0);
            put_f32(&mut t12_bytes, 0x7c8, 10.0); // R = 10 -> tsph = 10, ext = 20 - 10 = 10 > 0
            let t12 = make_buf(host, &t12_bytes);
            let t340 = zero_buf(host, 116); // M0 = 0 (single-sided -> backfaces invalidate)
            let b0 = zero_buf(host, 512);
            let mut b3_bytes = vec![0u8; 512];
            put_f32(&mut b3_bytes, 0x40, 100.0);
            put_f32(&mut b3_bytes, 0x44, 100.0);
            let b3 = make_buf(host, &b3_bytes);
            let dummy = zero_buf(host, 256);
            let u36 = make_tex_r32f(-1.0f32);
            let (u44, u10, u46, u43, u48, u45, u47, u49, u9) = (
                zero_buf(host, 64 * 3 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 6 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 4),
                zero_buf(host, 64),
            );
            let heap = zero_buf(host, 24);
            let stats = zero_buf(host, STATS * 4);
            let args = GatherArgs {
                b339: 8,
                f339: 17,
                b12: 2044,
                n340: 1,
                b0: 512,
                bb3: 512,
                n44: 64 * 3,
                f44: 42,
                n10: 16,
                f10: 42,
                n46: 16,
                n43: 64 * 6,
                f43: 42,
                n48: 16,
                n45: 16,
                n47: 16,
                f47: 57,
                n49: 64,
                f49: 42,
                n9: 16,
                f9: 42,
                nheap: 1,
                nmeta_near: 1,
                nmeta_far: 1,
                has_prev_tex: 0,
                ..Default::default()
            };
            let bound = Bound {
                tlases: [&tlas_back, &tlas_far_miss, &tlas_far_miss],
                metas: [&meta_back, &meta_far],
                buffers: [
                    &t339, &t12, &t340, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                    &dummy, &b0, &b3, &u44, &u10, &u46, &u43, &u48, &u45, &u47, &u49, &u9,
                ],
                heap: &heap.0,
                stats: &stats.0,
                textures: [&k.blank, &u36],
                args,
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            encode(&enc, pipe_irr, &bound);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: GROUP_IRRADIANCE[0] as usize,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let s = read_u32s(&stats.0, STATS);
            assert_eq!(s[15], 0, "no not_finite in backface retry test: {s:?}");
            assert!(
                s[5] >= 64,
                "all 64 Phase 1 rays (including NEAR backfaces) must retry FAR when ext > 0: {s:?}"
            );
            assert!(
                s[8] >= 20 && s[8] <= 44,
                "carried NEAR backfaces must invalidate after FAR miss: got {} ({s:?})",
                s[8]
            );
        }

        // ---- Case 3: Primary u9 Grid A water-plane marking (M0 = 0x200, within 20m, inside frustum).
        {
            let t339 = make_buf(host, &[0u8; 8]);
            let mut t12_bytes = vec![0u8; 2044];
            put_u32(&mut t12_bytes, 0x408, 1);
            put_u32(&mut t12_bytes, 0x40c, 1);
            put_f32(&mut t12_bytes, 0x410 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x46c, 1.0);
            // Grid A cascade 0: scale_xy = 0.05 at 0x4bc, scale_z = 0.05 at 0x50c, cntA = 1 at 0x72c.
            put_f32(&mut t12_bytes, 0x4bc, 0.05);
            put_f32(&mut t12_bytes, 0x50c, 0.05);
            put_u32(&mut t12_bytes, 0x72c, 1);
            put_u32(&mut t12_bytes, 0x588, 8);
            put_u32(&mut t12_bytes, 0x58c, 1);
            put_u32(&mut t12_bytes, 0x590, 1);
            put_f32(&mut t12_bytes, 0x594 + 12, 1.0);
            put_f32(&mut t12_bytes, 0x5f0, 1.0);
            put_f32(&mut t12_bytes, 0x7c8, 100.0);
            let t12 = make_buf(host, &t12_bytes);
            let mut t340_bytes = vec![0u8; 116];
            put_u32(&mut t340_bytes, 0, 0x200); // water plane material
            let t340 = make_buf(host, &t340_bytes);
            // t348[5] = half(5.0f) = 0x4500 (water height z = 5 -> Ps within 20m for steep upward rays).
            let mut t348_bytes = vec![0u8; 32];
            put_u32(&mut t348_bytes, 5 * 4, 0x4500);
            let t348 = make_buf(host, &t348_bytes);
            // b0 clip matrix: r3 = (0, 0, 0.5, 1.0) so clip = (0, 0, 0.5, 1.0) -> ndc_z = 0.5 > 0, fu = fv = 0.5.
            let mut b0_bytes = vec![0u8; 512];
            put_f32(&mut b0_bytes, 0x198, 0.5);
            put_f32(&mut b0_bytes, 0x19c, 1.0);
            let b0 = make_buf(host, &b0_bytes);
            let mut b3_bytes = vec![0u8; 512];
            put_f32(&mut b3_bytes, 0x40, 100.0);
            put_f32(&mut b3_bytes, 0x44, 100.0);
            let b3 = make_buf(host, &b3_bytes);
            let dummy = zero_buf(host, 256);
            let u36 = make_tex_r32f(-1.0f32);
            let (u44, u10, u46, u43, u48, u45, u47, u49, u9) = (
                zero_buf(host, 64 * 3 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 6 * 4),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64),
                zero_buf(host, 64 * 4),
                zero_buf(host, 64),
            );
            let heap = zero_buf(host, 24);
            let stats = zero_buf(host, STATS * 4);
            let args = GatherArgs {
                b339: 8,
                f339: 17,
                b12: 2044,
                n340: 1,
                n348: 8,
                b0: 512,
                bb3: 512,
                n44: 64 * 3,
                f44: 42,
                n10: 16,
                f10: 42,
                n46: 16,
                n43: 64 * 6,
                f43: 42,
                n48: 16,
                n45: 16,
                n47: 16,
                f47: 57,
                n49: 64,
                f49: 42,
                n9: 16,
                f9: 42,
                nheap: 1,
                nmeta_near: 1,
                nmeta_far: 1,
                has_prev_tex: 0,
                ..Default::default()
            };
            let bound = Bound {
                tlases: [&tlas_front, &tlas_far_miss, &tlas_far_miss],
                metas: [&meta_front, &meta_far],
                buffers: [
                    &t339, &t12, &t340, &t348, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                    &dummy, &b0, &b3, &u44, &u10, &u46, &u43, &u48, &u45, &u47, &u49, &u9,
                ],
                heap: &heap.0,
                stats: &stats.0,
                textures: [&k.blank, &u36],
                args,
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            encode(&enc, pipe_pri, &bound);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: GROUP_PRIMARY[0] as usize,
                    height: GROUP_PRIMARY[1] as usize,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let s = read_u32s(&stats.0, STATS);
            assert_eq!(s[15], 0, "no not_finite in u9 water test: {s:?}");
            assert!(
                s[14] > 0,
                "Primary water plane within 20m inside frustum must mark u9: {s:?}"
            );
            assert_eq!(read_u32s(&u9.0, 1)[0], 2, "u9[0] must be marked with 2");
        }

        for va in [
            0x9011_0000,
            0x9012_0000,
            0x9013_0000,
            0x9014_0000,
            0x9015_0000,
            0x9016_0000,
        ] {
            rt_accel::mapping_replaced(va, 64);
        }
    }
}
