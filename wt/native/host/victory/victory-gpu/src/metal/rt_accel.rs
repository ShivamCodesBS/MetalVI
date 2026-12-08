//! `XH_GPU_RT=metal`: replaces `XboxBvhBuilder.dll` and Xbox software BVH
//! trees with native Metal 3 hardware acceleration structures
//! (`MTLPrimitiveAccelerationStructure` + `MTLInstanceAccelerationStructure`).
//!
//! Architecture:
//! - Guest exports of `XboxBvhBuilder.dll` are overridden in [`install`] via
//!   `xenora_host::module::set_export_override` (same mechanism as `ffx.rs`).
//! - Calls to `BuildRaytracingAccelerationStructure`, `Batched2X`, `Rehydrate*`,
//!   and `CopyRaytracingAccelerationStructure` snapshot the guest build/copy
//!   descriptions at call time and record [`Op::RtBuild`] / [`Op::RtCopy`] into
//!   the active command list.
//! - On replay (`exec.rs`), geometries that are not already tightly/4-byte-aligned
//!   `float3` with `U16`/`U32`/`None` indices (quantized `format 16`, cluster
//!   `format 53`, unaligned `index_va & 3 != 0`, `Transform3x4`, winding swap
//!   `stride & 0x8000`) are converted on the GPU by MSL compute shaders before
//!   encoding into `MTLAccelerationStructureCommandEncoder`.
//! - Built BLAS/TLAS objects are registered by guest VA in `SCENES`, updated on
//!   copies/refits, and invalidated automatically via `buffers::replaced`
//!   (`mapping_replaced`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder,
    MTLAccelerationStructureDescriptor, MTLAccelerationStructureGeometryDescriptor,
    MTLAccelerationStructureInstanceDescriptorType, MTLAccelerationStructureInstanceOptions,
    MTLAccelerationStructureTriangleGeometryDescriptor, MTLAccelerationStructureUsage,
    MTLAccelerationStructureUserIDInstanceDescriptor, MTLAttributeFormat, MTLBarrierScope,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLIndexType, MTLInstanceAccelerationStructureDescriptor, MTLLanguageVersion,
    MTLLibrary, MTLPrimitiveAccelerationStructureDescriptor, MTLResource, MTLResourceOptions,
    MTLResourceUsage, MTLSize,
};

use super::buffers::Views;
use super::stats::{C, add};
use super::{Buffer, Host, Shared};

mod compact;

const BUILDER_DLL: &str = "xboxbvhbuilder.dll";

/// Size written to post-build compacted size queries and reserved as the stub
/// guest AS header size.
const STUB_HEADER_BYTES: usize = 64;
const DEFAULT_COMPACTED_BYTES: u64 = 256;

/// `XH_GPU_RT=metal`: native Metal ray tracing active.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_RT").is_ok_and(|v| v.trim().eq_ignore_ascii_case("metal"))
    })
}

/// Install `XboxBvhBuilder.dll` export overrides when `XH_GPU_RT=metal`.
pub fn install() {
    if !on() {
        return;
    }
    let overrides: &[(&str, usize)] = &[
        (
            "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
            xh_guest::addr!(bvh_ctor),
        ),
        ("??1XboxBvhBuilder@@QEAA@XZ", xh_guest::addr!(bvh_dtor)),
        (
            "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
            xh_guest::addr!(bvh_set_morton),
        ),
        (
            "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
            xh_guest::addr!(bvh_prebuild_info),
        ),
        (
            "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z",
            xh_guest::addr!(bvh_build),
        ),
        (
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
            xh_guest::addr!(bvh_build_batched2x),
        ),
        (
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
            xh_guest::addr!(bvh_copy),
        ),
        (
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
            xh_guest::addr!(bvh_rehydrate_batched2x),
        ),
        (
            "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
            xh_guest::addr!(bvh_rehydrate_batchedx),
        ),
        (
            "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
            xh_guest::addr!(bvh_rehydrate_x),
        ),
    ];
    for &(name, host_fn) in overrides {
        xenora_host::module::set_export_override(BUILDER_DLL, name, host_fn);
    }
    tracing::info!("XH_GPU_RT=metal: installed native Metal overrides for XboxBvhBuilder.dll");
}

// ---------------------------------------------------------------------------
// Recorded build / copy descriptions (self-contained snapshot of guest args)
// ---------------------------------------------------------------------------

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (triangles or procedural AABBs).
#[derive(Clone, Debug)]
pub(crate) struct RtGeometrySpec {
    pub(crate) kind: u32,          // 0 = Triangles, 1 = AABBs
    pub(crate) flags: u32,         // bit 0 = OPAQUE
    pub(crate) transform_va: u64,  // 48-byte row-major float[3][4] or 0
    pub(crate) index_format: u32,  // 0 = none, 57 = U16, 42 = U32, 53 = cluster list
    pub(crate) vertex_format: u32, // DXGI_FORMAT (6, 2, 16, 10, 34, ...)
    pub(crate) index_count: u32,
    pub(crate) vertex_count: u32,
    pub(crate) index_va: u64,
    pub(crate) vertex_va: u64,
    pub(crate) vertex_stride: u32, // & 0x7fff = stride bytes; & 0x8000 = swap v0/v2 winding
}

#[derive(Clone, Debug)]
pub(crate) struct RtPostbuild {
    pub(crate) dest_va: u64,
    pub(crate) info_type: u32, // 0 = compacted size, 1 = current size, 2 = serialization
}

/// Snapshot of a `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` + postbuild.
#[derive(Clone, Debug)]
pub(crate) struct RtBuild {
    pub(crate) dest_va: u64,
    pub(crate) source_va: u64,
    pub(crate) kind: u32, // 0 = TopLevel, 1 = BottomLevel
    pub(crate) flags: u32,
    pub(crate) num_descs: u32,
    pub(crate) descs_layout: u32, // 0 = Array, 1 = ArrayOfPointers
    pub(crate) instance_descs_va: u64,
    pub(crate) instance_ptrs: Vec<u64>,
    pub(crate) geometries: Vec<RtGeometrySpec>,
    pub(crate) postbuild: Vec<RtPostbuild>,
}

fn read_bytes(at: u64, out: &mut [u8]) -> bool {
    at != 0 && crate::null::read_into(at as *const u8, out)
}

fn read_u32(at: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    read_bytes(at, &mut b).then(|| u32::from_le_bytes(b))
}

fn read_u64(at: u64) -> Option<u64> {
    let mut b = [0u8; 8];
    read_bytes(at, &mut b).then(|| u64::from_le_bytes(b))
}

fn u32_le(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(slice[off..off + 4].try_into().unwrap())
}

fn u64_le(slice: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(slice[off..off + 8].try_into().unwrap())
}

fn parse_build_desc(desc_va: u64, post_count: u32, post_va: u64) -> Option<RtBuild> {
    let mut hdr = [0u8; 48];
    if !read_bytes(desc_va, &mut hdr) {
        return None;
    }
    let dest_va = u64_le(&hdr, 0);
    let kind = u32_le(&hdr, 8);
    let flags = u32_le(&hdr, 12);
    let num_descs = u32_le(&hdr, 16);
    let descs_layout = u32_le(&hdr, 20);
    let descs_va = u64_le(&hdr, 24);
    let source_va = u64_le(&hdr, 32);

    let mut instance_descs_va = 0u64;
    let mut instance_ptrs = Vec::new();
    let mut geometries = Vec::new();

    if kind == 0 {
        if descs_layout == 0 {
            instance_descs_va = descs_va;
        } else if descs_va != 0 && num_descs != 0 {
            let n = (num_descs as usize).min(1 << 16);
            instance_ptrs.reserve(n);
            for i in 0..n {
                instance_ptrs.push(read_u64(descs_va + (i as u64) * 8).unwrap_or(0));
            }
        }
    } else if descs_va != 0 && num_descs != 0 {
        let n = (num_descs as usize).min(1 << 14);
        geometries.reserve(n);
        let mut gbuf = [0u8; 56];
        for i in 0..n {
            let g_va = if descs_layout == 0 {
                descs_va + (i as u64) * 56
            } else {
                read_u64(descs_va + (i as u64) * 8).unwrap_or(0)
            };
            if g_va == 0 || !read_bytes(g_va, &mut gbuf) {
                continue;
            }
            let g_kind = u32_le(&gbuf, 0);
            let g_flags = u32_le(&gbuf, 4);
            if g_kind == 0 {
                geometries.push(RtGeometrySpec {
                    kind: g_kind,
                    flags: g_flags,
                    transform_va: u64_le(&gbuf, 8),
                    index_format: u32_le(&gbuf, 16),
                    vertex_format: u32_le(&gbuf, 20),
                    index_count: u32_le(&gbuf, 24),
                    vertex_count: u32_le(&gbuf, 28),
                    index_va: u64_le(&gbuf, 32),
                    vertex_va: u64_le(&gbuf, 40),
                    vertex_stride: u64_le(&gbuf, 48) as u32,
                });
            } else {
                geometries.push(RtGeometrySpec {
                    kind: g_kind,
                    flags: g_flags,
                    transform_va: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: u64_le(&gbuf, 8) as u32,
                    index_va: 0,
                    vertex_va: u64_le(&gbuf, 16),
                    vertex_stride: u64_le(&gbuf, 24) as u32,
                });
            }
        }
    }

    let mut postbuild = Vec::new();
    if post_va != 0 && post_count != 0 {
        let pn = (post_count as usize).min(64);
        let mut pbuf = [0u8; 16];
        for i in 0..pn {
            if read_bytes(post_va + (i as u64) * 16, &mut pbuf) {
                let p_dst = u64_le(&pbuf, 0);
                let p_type = u32_le(&pbuf, 8);
                if p_dst != 0 {
                    postbuild.push(RtPostbuild {
                        dest_va: p_dst,
                        info_type: p_type,
                    });
                }
            }
        }
    }

    Some(RtBuild {
        dest_va,
        source_va,
        kind,
        flags,
        num_descs,
        descs_layout,
        instance_descs_va,
        instance_ptrs,
        geometries,
        postbuild,
    })
}

// ---------------------------------------------------------------------------
// Guest export overrides for XboxBvhBuilder.dll
// ---------------------------------------------------------------------------

#[xh_guest::guest]
extern "win64" fn bvh_ctor(this: u64, _device: u64, _track: u64) -> u64 {
    this
}

#[xh_guest::guest]
extern "win64" fn bvh_dtor(_this: u64) -> u64 {
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_set_morton(_this: u64, _enable: u64) -> u64 {
    0
}

/// `XH_GPU_RT_COMPACT_PREBUILD` (on by default; `0`: legacy estimate):
/// under `XH_GPU_RT=metal`, native Metal acceleration structures live on the host
/// and the guest destination buffer only holds a 64-byte stub (`STUB_HEADER_BYTES`,
/// `DEFAULT_COMPACTED_BYTES = 256`). Returning compact 4 KiB prebuild sizes saves
/// hundreds of MiB of unused guest physical RAM (`Untagged`) without affecting
/// Metal RT quality or VA uniqueness.
fn compact_prebuild_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_RT_COMPACT_PREBUILD")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

#[xh_guest::guest]
extern "win64" fn bvh_prebuild_info(
    _this: u64,
    inputs_va: u64,
    _stream_va: u64,
    out_va: u64,
) -> u64 {
    if out_va == 0 {
        return 0;
    }
    let (result_bytes, scratch_bytes, update_bytes) = if compact_prebuild_on() {
        (4096u64, 4096u64, 4096u64)
    } else {
        let mut hdr = [0u8; 24];
        if read_bytes(inputs_va, &mut hdr) {
            let kind = u32_le(&hdr, 0);
            let num_descs = u64::from(u32_le(&hdr, 8));
            let layout = u32_le(&hdr, 12);
            let p_descs = u64_le(&hdr, 16);
            let res = if kind == 0 {
                (num_descs * 128 + 4096)
                    .next_multiple_of(256)
                    .clamp(4096, 64 << 20)
            } else {
                let mut total_prims = 0u64;
                if p_descs != 0 && num_descs != 0 {
                    let mut gbuf = [0u8; 56];
                    for i in 0..num_descs.min(1 << 14) {
                        let g_va = if layout == 0 {
                            p_descs + i * 56
                        } else {
                            read_u64(p_descs + i * 8).unwrap_or(0)
                        };
                        if g_va != 0 && read_bytes(g_va, &mut gbuf) {
                            let g_kind = u32_le(&gbuf, 0);
                            if g_kind == 0 {
                                let idx_fmt = u32_le(&gbuf, 16);
                                let idx_cnt = u64::from(u32_le(&gbuf, 24));
                                let vtx_cnt = u64::from(u32_le(&gbuf, 28));
                                let idx_va = u64_le(&gbuf, 32);
                                let prims = if idx_fmt == 53 && idx_va != 0 {
                                    read_u32(idx_va + 4).map(u64::from).unwrap_or(idx_cnt / 3)
                                } else if idx_cnt > 0 {
                                    idx_cnt / 3
                                } else {
                                    vtx_cnt / 3
                                };
                                total_prims += prims.max(1);
                            } else {
                                total_prims += u64_le(&gbuf, 8).max(1);
                            }
                        }
                    }
                } else {
                    total_prims = 64;
                }
                (total_prims * 64 + 4096)
                    .next_multiple_of(256)
                    .clamp(4096, 64 << 20)
            };
            (res, 4096u64, 4096u64)
        } else {
            (4096u64, 4096u64, 4096u64)
        }
    };
    let mut out = [0u8; 24];
    out[0..8].copy_from_slice(&result_bytes.to_le_bytes());
    out[8..16].copy_from_slice(&scratch_bytes.to_le_bytes());
    out[16..24].copy_from_slice(&update_bytes.to_le_bytes());
    let _ = crate::null::write_from(out_va as *mut u8, &out);
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_build(
    _this: u64,
    list: u64,
    desc_va: u64,
    num_post: u64,
    post_va: u64,
) -> u64 {
    if list != 0
        && let Some(build) = parse_build_desc(desc_va, num_post as u32, post_va)
    {
        crate::list::record_rt_build(list as usize as crate::object::This, build);
    }
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_build_batched2x(_this: u64, list: u64, count: u64, descs_va: u64) -> u64 {
    if list == 0 || descs_va == 0 {
        return 0;
    }
    let n = count.min(1 << 16);
    for i in 0..n {
        let d_va = descs_va + i * 80;
        let num_post = read_u32(d_va + 0x30).unwrap_or(0);
        let post_va = read_u64(d_va + 0x38).unwrap_or(0);
        if let Some(build) = parse_build_desc(d_va, num_post, post_va) {
            crate::list::record_rt_build(list as usize as crate::object::This, build);
        }
    }
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_copy(_this: u64, list: u64, dst: u64, src: u64, mode: u64) -> u64 {
    if list != 0 && dst != 0 && src != 0 {
        crate::list::record_rt_copy(list as usize as crate::object::This, dst, src, mode as u32);
    }
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_rehydrate_batched2x(
    _this: u64,
    list: u64,
    count: u64,
    descs_va: u64,
    _stream_ptrs: u64,
) -> u64 {
    if list == 0 || descs_va == 0 {
        return 0;
    }
    let n = count.min(1 << 16);
    for i in 0..n {
        if let Some(build) = parse_build_desc(descs_va + i * 48, 0, 0) {
            crate::list::record_rt_build(list as usize as crate::object::This, build);
        }
    }
    0
}

#[xh_guest::guest]
extern "win64" fn bvh_rehydrate_batchedx(_this: u64, list: u64, count: u64, descs_va: u64) -> u64 {
    bvh_rehydrate_batched2x(_this, list, count, descs_va, 0)
}

#[xh_guest::guest]
extern "win64" fn bvh_rehydrate_x(_this: u64, _device: u64, desc_va: u64) -> u64 {
    let Some(build) = parse_build_desc(desc_va, 0, 0) else {
        return 0;
    };
    let Some(host) = super::host() else {
        return 0;
    };
    if let Some(cmd) = host.queue.commandBuffer() {
        let mut views = Views::default();
        let mut scratch = Vec::new();
        let ok = encode_build_on(host, &cmd, &mut views, &mut scratch, &build, 0);
        cmd.commit();
        cmd.waitUntilCompleted();
        let _ = (ok, scratch);
    }
    0
}

// ---------------------------------------------------------------------------
// Scene registry (BLAS and TLAS keyed by guest VA)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct RtGeomTopo {
    pub(crate) index_buf: Option<(Buffer, usize, MTLIndexType)>,
    pub(crate) tri_count: usize,
    pub(crate) flags: u32,
}

pub(crate) struct RtBlasEntry {
    pub(crate) va: u64,
    pub(crate) byte_span: u64,
    pub(crate) accel: Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
    pub(crate) allow_update: bool,
    pub(crate) geom_topo: Vec<RtGeomTopo>,
    pub(crate) built_frame: u32,
    /// Frame when this BLAS was last built, refit, copied, or referenced by any TLAS.
    pub(crate) last_tlas_frame: AtomicU64,
}

pub(crate) struct BlasPtrs(Vec<NonNull<ProtocolObject<dyn MTLResource>>>);
// SAFETY: pointers refer to immutable `MTLAccelerationStructure` objects retained in
// `RtTlasEntry::referenced_blases` for the full lifetime of the owning `RtTlasEntry`.
unsafe impl Send for BlasPtrs {}
unsafe impl Sync for BlasPtrs {}

pub(crate) struct RtTlasEntry {
    pub(crate) va: u64,
    pub(crate) byte_span: u64,
    pub(crate) accel: Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
    pub(crate) referenced_blases: Vec<Shared<ProtocolObject<dyn MTLAccelerationStructure>>>,
    /// Distinct guest BLAS VAs referenced by this TLAS (protects them from BLAS LRU eviction).
    referenced_blas_vas: Vec<u64>,
    blas_ptrs: BlasPtrs,
    /// Per-instance metadata: `[instance_id_24 | (mask << 24), hit_group_24 | (flags << 24), blas_va_lo, blas_va_hi]`.
    pub(crate) instance_meta: Option<Buffer>,
    pub(crate) instance_count: u32,
    pub(crate) built_frame: u32,
}

impl RtTlasEntry {
    fn make_blas_ptrs(blases: &[Shared<ProtocolObject<dyn MTLAccelerationStructure>>]) -> BlasPtrs {
        BlasPtrs(
            blases
                .iter()
                .map(|b| NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&*b.0)))
                .collect(),
        )
    }

    /// Declares all referenced BLASes to `encoder` in a single batched Obj-C call
    /// instead of thousands of per-BLAS `useResource_usage` calls.
    #[inline]
    pub(crate) fn use_blases(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let ptrs = &self.blas_ptrs.0;
        if let Some(first) = NonNull::new(ptrs.as_ptr().cast_mut())
            && !ptrs.is_empty()
        {
            // SAFETY: `ptrs` holds `ptrs.len()` valid live `MTLResource` pointers owned by `self.referenced_blases`.
            unsafe {
                encoder.useResources_count_usage(first, ptrs.len(), MTLResourceUsage::Read);
            }
        }
    }
}

#[derive(Default)]
struct SceneState {
    blas: BTreeMap<u64, Arc<RtBlasEntry>>,
    tlas: BTreeMap<u64, Arc<RtTlasEntry>>,
    dummy_blas: Option<Shared<ProtocolObject<dyn MTLAccelerationStructure>>>,
}

static SCENES: OnceLock<Mutex<SceneState>> = OnceLock::new();

pub(crate) static STAT_BLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_BLAS_REFITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_BLAS_COPIES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_TLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_EVICTIONS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_LRU_EVICTIONS: AtomicU64 = AtomicU64::new(0);

/// Retired acceleration structures (and their cached `geom_topo` Metal index buffers)
/// kept alive until every command buffer in flight or currently encoding at the time
/// of retirement has completed on the GPU (`done_through >= barrier`).
#[allow(dead_code)]
enum RetiredRt {
    Blas(Arc<RtBlasEntry>),
    Tlas(Arc<RtTlasEntry>),
}

static RT_GRAVEYARD: Mutex<VecDeque<(u64, u64, RetiredRt)>> = Mutex::new(VecDeque::new());
static RT_GRAVEYARD_LEN: AtomicU64 = AtomicU64::new(0);

fn bury_rt(items: Vec<RetiredRt>, frame: u64) {
    if items.is_empty() && RT_GRAVEYARD_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    let (done, _, barrier, _) = super::exec::in_flight::snapshot();
    let mut dropped = Vec::new();
    {
        let mut graves = RT_GRAVEYARD.lock().unwrap_or_else(|e| e.into_inner());
        for item in items {
            graves.push_back((barrier, frame, item));
        }
        while graves
            .front()
            .is_some_and(|(until, at, _)| done >= *until || at.saturating_add(64) <= frame)
        {
            if let Some((_, _, old)) = graves.pop_front() {
                dropped.push(old);
            }
        }
        RT_GRAVEYARD_LEN.store(graves.len() as u64, Ordering::Relaxed);
    }
    drop(dropped);
}

fn drain_rt_graveyard(frame: u64) {
    if RT_GRAVEYARD_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    bury_rt(Vec::new(), frame);
}

/// `XH_GPU_RT_BLAS_IDLE_FRAMES` (default 60; 0 disables idle BLAS eviction):
/// retire BLASes not referenced by any live TLAS for at least this many frames.
fn blas_idle_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_RT_BLAS_IDLE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(60)
    })
}

/// `XH_GPU_RT_BLAS_SOFT_CAP` (default 1000; 0 disables soft-cap eviction):
/// when live BLAS count exceeds this cap, retire oldest unreferenced BLASes
/// that have been idle for at least `BLAS_SOFT_MIN_IDLE_FRAMES`.
fn blas_soft_cap() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_RT_BLAS_SOFT_CAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    })
}

const BLAS_SOFT_MIN_IDLE_FRAMES: u64 = 30;
const BLAS_SWEEP_INTERVAL: u64 = 30;

impl SceneState {
    fn evict_stale_blases(
        &mut self,
        frame: u64,
        idle_frames: u64,
        soft_cap: usize,
        soft_min_idle: u64,
    ) -> Vec<RetiredRt> {
        if (idle_frames == 0 && soft_cap == 0) || self.blas.is_empty() {
            return Vec::new();
        }
        let mut live_tlas_blases: HashSet<u64> = HashSet::new();
        for tlas in self.tlas.values() {
            live_tlas_blases.extend(tlas.referenced_blas_vas.iter().copied());
        }
        let mut retired = Vec::new();

        if idle_frames > 0 {
            let stale_vas: Vec<u64> = self
                .blas
                .iter()
                .filter_map(|(&va, entry)| {
                    if live_tlas_blases.contains(&va) {
                        return None;
                    }
                    let last = entry.last_tlas_frame.load(Ordering::Relaxed);
                    (frame.saturating_sub(last) >= idle_frames).then_some(va)
                })
                .collect();
            for va in stale_vas {
                if let Some(entry) = self.blas.remove(&va) {
                    retired.push(RetiredRt::Blas(entry));
                }
            }
        }

        if soft_cap > 0 && self.blas.len() > soft_cap {
            let excess = self.blas.len() - soft_cap;
            let mut cands: Vec<(u64, u64)> = self
                .blas
                .iter()
                .filter_map(|(&va, entry)| {
                    if live_tlas_blases.contains(&va) {
                        return None;
                    }
                    let last = entry.last_tlas_frame.load(Ordering::Relaxed);
                    (frame.saturating_sub(last) >= soft_min_idle).then_some((last, va))
                })
                .collect();
            cands.sort_unstable_by_key(|&(last, va)| (last, va));
            for (_, va) in cands.into_iter().take(excess) {
                if let Some(entry) = self.blas.remove(&va) {
                    retired.push(RetiredRt::Blas(entry));
                }
            }
        }
        retired
    }
}

fn evict_stale_blases_with(
    frame: u64,
    idle_frames: u64,
    soft_cap: usize,
    soft_min_idle: u64,
) -> usize {
    let retired = {
        let mut st = scenes().lock().unwrap_or_else(|e| e.into_inner());
        st.evict_stale_blases(frame, idle_frames, soft_cap, soft_min_idle)
    };
    let count = retired.len();
    if count > 0 {
        STAT_EVICTIONS.fetch_add(count as u64, Ordering::Relaxed);
        STAT_LRU_EVICTIONS.fetch_add(count as u64, Ordering::Relaxed);
        bury_rt(retired, frame);
    }
    count
}

fn periodic_maintenance(frame: u64) {
    drain_rt_graveyard(frame);
    if frame == 0 {
        return;
    }
    static LAST_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
    let last = LAST_SWEEP_FRAME.load(Ordering::Relaxed);
    if frame < last.saturating_add(BLAS_SWEEP_INTERVAL)
        || LAST_SWEEP_FRAME
            .compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let _ = evict_stale_blases_with(
        frame,
        blas_idle_frames(),
        blas_soft_cap(),
        BLAS_SOFT_MIN_IDLE_FRAMES,
    );
    let _ = private_pool().trim(frame, POOL_IDLE_FRAMES, POOL_MAX_IDLE_BYTES);
    let _ = shared_pool().trim(frame, POOL_IDLE_FRAMES, POOL_MAX_IDLE_BYTES);
}

fn scenes() -> &'static Mutex<SceneState> {
    SCENES.get_or_init(|| Mutex::new(SceneState::default()))
}

pub(crate) fn get_tlas(va: u64) -> Option<Arc<RtTlasEntry>> {
    scenes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tlas
        .get(&va)
        .cloned()
}

/// Total live Metal GPU bytes owned by `rt_accel` (BLAS/TLAS acceleration
/// structures + retained refit index buffers + instance metadata + buffer pools).
pub(crate) fn allocated_bytes() -> u64 {
    let mut total = (private_pool().live_bytes() + shared_pool().live_bytes()) as u64;
    let Some(map) = SCENES.get() else {
        return total;
    };
    let Ok(st) = map.try_lock() else {
        return total;
    };
    let mut seen_accels = HashSet::with_capacity(st.blas.len() + st.tlas.len());
    for b in st.blas.values() {
        let p = Retained::as_ptr(&b.accel.0) as *const () as usize;
        if seen_accels.insert(p) {
            total += b.accel.0.size() as u64;
        }
        for g in &b.geom_topo {
            if let Some((buf, _, _)) = &g.index_buf {
                total += buf.length() as u64;
            }
        }
    }
    for t in st.tlas.values() {
        let p = Retained::as_ptr(&t.accel.0) as *const () as usize;
        if seen_accels.insert(p) {
            total += t.accel.0.size() as u64;
        }
        if let Some(meta) = &t.instance_meta {
            total += meta.length() as u64;
        }
    }
    total
}

pub(crate) fn get_blas(va: u64) -> Option<Arc<RtBlasEntry>> {
    scenes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .blas
        .get(&va)
        .cloned()
}

/// Extract TLAS guest VA from a D3D12 shader descriptor table handle.
pub(crate) fn tlas_va_from_handle(handle: u64) -> Option<u64> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Shader(_, Some(d)) if d[1] == 11 => {
            let va = u64::from(d[4]) | (u64::from(d[5]) << 32);
            (va != 0).then_some(va)
        }
        View::Placed(_, _, d) if d[1] == 11 => {
            let va = u64::from(d[4]) | (u64::from(d[5]) << 32);
            (va != 0).then_some(va)
        }
        _ => None,
    }
}

/// Evict any BLAS/TLAS whose guest span `[va, va + byte_span)` overlaps the
/// unmapped/replaced range `[at, at + len)`.
pub(crate) fn mapping_replaced(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let Some(map) = SCENES.get() else {
        return;
    };
    let end = (at as u64).saturating_add(len as u64);
    let start = at as u64;
    let mut retired: Vec<RetiredRt> = Vec::new();
    {
        let mut state = map.lock().unwrap_or_else(|e| e.into_inner());
        let drop_blas: Vec<u64> = state
            .blas
            .iter()
            .filter_map(|(&va, entry)| {
                let keep = va >= end || va.saturating_add(entry.byte_span.max(64)) <= start;
                (!keep).then_some(va)
            })
            .collect();
        for va in drop_blas {
            if let Some(entry) = state.blas.remove(&va) {
                retired.push(RetiredRt::Blas(entry));
            }
        }
        let drop_tlas: Vec<u64> = state
            .tlas
            .iter()
            .filter_map(|(&va, entry)| {
                let keep = va >= end || va.saturating_add(entry.byte_span.max(64)) <= start;
                (!keep).then_some(va)
            })
            .collect();
        for va in drop_tlas {
            if let Some(entry) = state.tlas.remove(&va) {
                retired.push(RetiredRt::Tlas(entry));
            }
        }
    }
    if !retired.is_empty() {
        STAT_EVICTIONS.fetch_add(retired.len() as u64, Ordering::Relaxed);
        bury_rt(retired, super::stats::C.frames.load(Ordering::Relaxed));
    }
}

/// Shared empty BLAS used as a placeholder slot in TLAS when an instance's
/// BLAS address isn't built or TLAS has 0 valid instances (mask = 0).
fn dummy_blas(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    scratch_keep: &mut Vec<Buffer>,
) -> Option<Shared<ProtocolObject<dyn MTLAccelerationStructure>>> {
    {
        let state = scenes().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = &state.dummy_blas {
            return Some(d.clone());
        }
    }
    let tri_buf = host
        .device
        .newBufferWithLength_options(36, MTLResourceOptions::StorageModeShared)?;
    let geom = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    geom.setVertexBuffer(Some(&tri_buf));
    geom.setVertexFormat(MTLAttributeFormat::Float3);
    unsafe {
        geom.setVertexStride(12);
        geom.setTriangleCount(1);
    }
    geom.setOpaque(true);
    let base_geom: Retained<MTLAccelerationStructureGeometryDescriptor> =
        Retained::into_super(geom);
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[base_geom])));
    let sizes = host.device.accelerationStructureSizesWithDescriptor(&desc);
    let accel = host
        .device
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize.max(256))?;
    let scratch = host.device.newBufferWithLength_options(
        sizes.buildScratchBufferSize.max(256),
        MTLResourceOptions::StorageModePrivate,
    )?;
    let enc = super::gputime::accel_encoder(commands, "dummy blas build")?;
    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &accel, &desc, &scratch, 0,
    );
    enc.endEncoding();
    scratch_keep.push(Shared(tri_buf));
    scratch_keep.push(Shared(scratch));
    let shared = Shared(accel);
    let mut state = scenes().lock().unwrap_or_else(|e| e.into_inner());
    Some(
        state
            .dummy_blas
            .get_or_insert_with(|| shared.clone())
            .clone(),
    )
}

// ---------------------------------------------------------------------------
// GPU geometry conversion MSL pipelines
// ---------------------------------------------------------------------------

const PREP_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VertexPrepArgs {
    uint vertex_count;
    uint format;
    uint stride;
    uint byte_offset;
    uint has_quant_hdr;
    uint has_transform;
    uint _pad0;
    uint _pad1;
};

constant float INV_U8_MAX = 1.0f / 255.0f;
constant float INV_S8_MAX = 1.0f / 127.0f;
constant float INV_U16_MAX = 1.0f / 65535.0f;
constant float INV_S16_MAX = 1.0f / 32767.0f;

inline uint load_u32_unaligned(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline uint load_u16_unaligned(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

inline float load_f32_unaligned(const device uchar *p) {
    return as_type<float>(load_u32_unaligned(p));
}

inline half load_f16_unaligned(const device uchar *p) {
    return as_type<half>(ushort(load_u16_unaligned(p)));
}

kernel void rt_convert_vertices(
    const device uchar *src [[buffer(0)]],
    const device float *quant_hdr [[buffer(1)]],
    const device float *transform3x4 [[buffer(2)]],
    device packed_float3 *dst [[buffer(3)]],
    constant VertexPrepArgs &args [[buffer(4)]],
    uint vid [[thread_position_in_grid]])
{
    if (vid >= args.vertex_count) return;
    const device uchar *p = src + args.byte_offset + ulong(vid) * ulong(args.stride);
    float3 pos = float3(0.0f);

    if (args.format == 16u && args.has_quant_hdr != 0u) {
        // Xbox quantized 24+24+16 (verified against LoadTriangles f6e47efa & LeafRehydration 5e687674):
        // hdr[0..2] = off_xyz, hdr[3] (uint bits) = swizzle, hdr[4..6] = scale_xyz.
        uint w0 = load_u32_unaligned(p);
        uint w1 = load_u32_unaligned(p + 4);
        uint x_q = w0 >> 8;
        uint y_q = ((w1 & 0xffffu) << 8) | (w0 & 0xffu);
        uint z_q = w1 >> 16;
        float fx = fma(float(x_q), quant_hdr[4], quant_hdr[0]);
        float fy = fma(float(y_q), quant_hdr[5], quant_hdr[1]);
        float fz = fma(float(z_q), quant_hdr[6], quant_hdr[2]);
        uint swizzle = as_type<uint>(quant_hdr[3]);
        if (swizzle == 0u) {
            pos = float3(fz, fy, fx);
        } else if (swizzle == 1u) {
            pos = float3(fy, fz, fx);
        } else {
            pos = float3(fx, fy, fz);
        }
    } else if (args.format == 6u || args.format == 2u) {
        pos = float3(load_f32_unaligned(p), load_f32_unaligned(p + 4), load_f32_unaligned(p + 8));
    } else if (args.format == 10u) {
        pos = float3(float(load_f16_unaligned(p)), float(load_f16_unaligned(p + 2)), float(load_f16_unaligned(p + 4)));
    } else if (args.format == 34u) {
        pos = float3(float(load_f16_unaligned(p)), float(load_f16_unaligned(p + 2)), 0.0f);
    } else if (args.format == 11u) {
        pos = float3(float(load_u16_unaligned(p)), float(load_u16_unaligned(p + 2)), float(load_u16_unaligned(p + 4))) * INV_U16_MAX;
    } else if (args.format == 13u) {
        short x = short(load_u16_unaligned(p));
        short y = short(load_u16_unaligned(p + 2));
        short z = short(load_u16_unaligned(p + 4));
        pos = max(float3(-1.0f), float3(float(x), float(y), float(z)) * INV_S16_MAX);
    } else if (args.format == 35u) {
        pos = float3(float(load_u16_unaligned(p)), float(load_u16_unaligned(p + 2)), 0.0f) * INV_U16_MAX;
    } else if (args.format == 37u) {
        short x = short(load_u16_unaligned(p));
        short y = short(load_u16_unaligned(p + 2));
        pos = float3(max(-1.0f, float(x) * INV_S16_MAX), max(-1.0f, float(y) * INV_S16_MAX), 0.0f);
    } else if (args.format == 28u) {
        pos = float3(float(p[0]), float(p[1]), float(p[2])) * INV_U8_MAX;
    } else if (args.format == 31u) {
        pos = max(float3(-1.0f), float3(float(char(p[0])), float(char(p[1])), float(char(p[2]))) * INV_S8_MAX);
    } else if (args.format == 24u) {
        // R10G10B10A2_UNORM (the builder's code 8)
        uint w = load_u32_unaligned(p);
        pos = float3(float(w & 0x3ffu), float((w >> 10) & 0x3ffu), float((w >> 20) & 0x3ffu)) * (1.0f / 1023.0f);
    } else if (args.format == 49u) {
        // R8G8_UNORM (code 10)
        pos = float3(float(p[0]), float(p[1]), 0.0f) * INV_U8_MAX;
    } else if (args.format == 51u) {
        // R8G8_SNORM (code 12)
        pos = float3(max(-1.0f, float(char(p[0])) * INV_S8_MAX), max(-1.0f, float(char(p[1])) * INV_S8_MAX), 0.0f);
    } else {
        pos = float3(load_f32_unaligned(p), load_f32_unaligned(p + 4), load_f32_unaligned(p + 8));
    }

    if (args.has_transform != 0u) {
        float x = pos.x * transform3x4[0] + pos.y * transform3x4[1] + pos.z * transform3x4[2]  + transform3x4[3];
        float y = pos.x * transform3x4[4] + pos.y * transform3x4[5] + pos.z * transform3x4[6]  + transform3x4[7];
        float z = pos.x * transform3x4[8] + pos.y * transform3x4[9] + pos.z * transform3x4[10] + transform3x4[11];
        pos = float3(x, y, z);
    }
    dst[vid] = packed_float3(pos);
}

struct IndexPrepArgs {
    uint tri_count;
    uint format;       // 0 = none, 57 = u16, 42 = u32, 53 = cluster
    uint byte_offset;  // src + byte_offset starts IndexBuffer
    uint swap_winding; // 1 = swap (i0, i2)
};

inline uint load_idx_u16(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

inline uint load_idx_u32(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

kernel void rt_convert_indices(
    const device uchar *src [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    constant IndexPrepArgs &args [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= args.tri_count) return;
    const device uchar *base = src + args.byte_offset;
    uint i0 = 0, i1 = 0, i2 = 0;

    if (args.format == 0u) {
        uint v = tid * 3u;
        i0 = v; i1 = v + 1u; i2 = v + 2u;
    } else if (args.format == 57u) {
        const device uchar *p = base + ulong(tid) * 6ul;
        i0 = load_idx_u16(p);
        i1 = load_idx_u16(p + 2);
        i2 = load_idx_u16(p + 4);
    } else if (args.format == 42u) {
        const device uchar *p = base + ulong(tid) * 12ul;
        i0 = load_idx_u32(p);
        i1 = load_idx_u32(p + 4);
        i2 = load_idx_u32(p + 8);
    } else if (args.format == 53u) {
        // Cluster index format (f6e47efa 0xa4c..0xb88):
        // @0: cluster_count (bits 0..16), @4: prim_count
        // @12: cluster_count * 16 bytes cluster headers
        // @12 + cluster_count * 16: prim_count * 4 bytes prim dwords
        // @12 + cluster_count * 16 + prim_count * 4: uint16 local vertex indices
        uint cluster_count = load_idx_u32(base) & 0x1ffffu;
        uint prim_count = load_idx_u32(base + 4);
        ulong prim_off = 12ul + ulong(cluster_count) * 16ul;
        ulong list_off = prim_off + ulong(prim_count) * 4ul;
        uint pd = load_idx_u32(base + prim_off + ulong(tid) * 4ul);
        uint cluster_idx = pd >> 21;
        ulong cl_off = 12ul + ulong(cluster_idx) * 16ul;
        uint d0 = load_idx_u32(base + cl_off);
        uint d1 = load_idx_u32(base + cl_off + 4ul);
        uint base_vtx = (((d0 >> 14) & 1u) << 16) | (d1 & 0xffffu);
        ulong vlist = list_off + ulong(base_vtx) * 2ul;
        uint l0 = pd & 0x7fu;
        uint l1 = (pd >> 7) & 0x7fu;
        uint l2 = (pd >> 14) & 0x7fu;
        i0 = load_idx_u16(base + vlist + ulong(l0) * 2ul);
        i1 = load_idx_u16(base + vlist + ulong(l1) * 2ul);
        i2 = load_idx_u16(base + vlist + ulong(l2) * 2ul);
    }

    if (args.swap_winding != 0u) {
        uint tmp = i0;
        i0 = i2;
        i2 = tmp;
    }

    ulong out_off = ulong(tid) * 3ul;
    dst[out_off] = i0;
    dst[out_off + 1ul] = i1;
    dst[out_off + 2ul] = i2;
}

struct NormalPrepArgs {
    uint tri_count;
    uint vertex_stride;
    uint index_bytes;  // 0 = no index list (i, i + 1, i + 2), 2 = u16, 4 = u32
    uint _pad;
};

inline float3 load_position(const device uchar *vertices, uint index, uint stride) {
    const device uchar *p = vertices + ulong(index) * ulong(stride);
    return float3(load_f32_unaligned(p), load_f32_unaligned(p + 4), load_f32_unaligned(p + 8));
}

// A triangle's geometric normal in object space, as the console's V-buffer tracer rebuilds it from a
// leaf's vertices (6d7fe774 0x1f8c-0x2010: both edges from the third vertex, each normalised, their
// cross product normalised). The console reads the three positions out of its own leaf layout and
// undoes that layout's per-axis scale and rotation; here the positions are the object's own, and the
// result rides with the triangle as the structure's per-primitive data.
kernel void rt_face_normals(
    const device uchar *vertices [[buffer(0)]],
    const device uchar *indices [[buffer(1)]],
    device packed_float3 *dst [[buffer(2)]],
    constant NormalPrepArgs &args [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= args.tri_count) return;
    uint i0 = tid * 3u, i1 = tid * 3u + 1u, i2 = tid * 3u + 2u;
    if (args.index_bytes == 2u) {
        const device uchar *p = indices + ulong(tid) * 6ul;
        i0 = load_idx_u16(p); i1 = load_idx_u16(p + 2); i2 = load_idx_u16(p + 4);
    } else if (args.index_bytes == 4u) {
        const device uchar *p = indices + ulong(tid) * 12ul;
        i0 = load_idx_u32(p); i1 = load_idx_u32(p + 4); i2 = load_idx_u32(p + 8);
    }
    float3 p0 = load_position(vertices, i0, args.vertex_stride);
    float3 p1 = load_position(vertices, i1, args.vertex_stride);
    float3 p2 = load_position(vertices, i2, args.vertex_stride);
    float3 e0 = p0 - p2, e1 = p1 - p2;
    e0 *= rsqrt(fma(e0.z, e0.z, fma(e0.x, e0.x, e0.y * e0.y)));
    e1 *= rsqrt(fma(e1.z, e1.z, fma(e1.x, e1.x, e1.y * e1.y)));
    float3 c = float3(fma(e0.y, e1.z, -(e0.z * e1.y)), fma(e0.z, e1.x, -(e0.x * e1.z)), fma(e0.x, e1.y, -(e0.y * e1.x)));
    c *= rsqrt(fma(c.z, c.z, fma(c.x, c.x, c.y * c.y)));
    dst[tid] = packed_float3(c);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct VertexPrepArgs {
    vertex_count: u32,
    format: u32,
    stride: u32,
    byte_offset: u32,
    has_quant_hdr: u32,
    has_transform: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IndexPrepArgs {
    tri_count: u32,
    format: u32,
    byte_offset: u32,
    swap_winding: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormalPrepArgs {
    tri_count: u32,
    vertex_stride: u32,
    index_bytes: u32,
    _pad: u32,
}

/// Bytes of per-primitive data a triangle carries in a bottom level: its object-space normal.
pub(crate) const PRIMITIVE_DATA_BYTES: usize = 12;

struct PrepPipelines {
    convert_vertices: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    convert_indices: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    face_normals: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

unsafe impl Send for PrepPipelines {}
unsafe impl Sync for PrepPipelines {}

fn prep_pipelines(host: &Host) -> Option<&'static PrepPipelines> {
    #[cfg(test)]
    static CACHE: OnceLock<Option<PrepPipelines>> = OnceLock::new();
    #[cfg(not(test))]
    static CACHE: OnceLock<Option<PrepPipelines>> = OnceLock::new();

    CACHE
        .get_or_init(|| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
            let lib: Retained<ProtocolObject<dyn MTLLibrary>> = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(PREP_MSL), Some(&opts))
                .ok()?;
            let make =
                |name: &str| -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
                    let func = lib.newFunctionWithName(&NSString::from_str(name))?;
                    host.device
                        .newComputePipelineStateWithFunction_error(&func)
                        .ok()
                };
            Some(PrepPipelines {
                convert_vertices: make("rt_convert_vertices")?,
                convert_indices: make("rt_convert_indices")?,
                face_normals: make("rt_face_normals")?,
            })
        })
        .as_ref()
}

fn dispatch_1d(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let width = pso.threadExecutionWidth().max(1).min(count);
    enc.setComputePipelineState(pso);
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width,
            height: 1,
            depth: 1,
        },
    );
}

/// Command-buffer-scoped Metal buffer pool: recycles scratch, prep, instance,
/// and staging buffers once the command buffer that last used them has
/// `Completed` (or `Error`), keeping GPU lifetimes exact across in-flight
/// frames while eliminating hundreds of per-frame Metal buffer allocations.
/// Cap completed idle retention per pool (8 MiB each = 16 MiB combined across
/// `PRIVATE_POOL` + `SHARED_POOL`) and drop completed buffers unused for >30 frames.
const POOL_MAX_IDLE_BYTES: usize = 8 << 20;
const POOL_IDLE_FRAMES: u64 = 30;

struct PoolSlot {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    buf: Buffer,
    last_used_frame: u64,
}
// SAFETY: `MTLCommandBuffer::status` and `MTLBuffer` are safe across threads.
unsafe impl Send for PoolSlot {}

struct BufferPool {
    slots: Mutex<Vec<PoolSlot>>,
    options: MTLResourceOptions,
}

impl BufferPool {
    fn new(options: MTLResourceOptions) -> Self {
        Self {
            slots: Mutex::new(Vec::new()),
            options,
        }
    }

    fn acquire(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        min_bytes: usize,
    ) -> Option<Buffer> {
        let frame = super::stats::C.frames.load(Ordering::Relaxed);
        let need = min_bytes.max(256);
        let max_keep = need.saturating_mul(4).max(256 * 1024);
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<(usize, usize)> = None;
        for (i, slot) in slots.iter().enumerate() {
            let st = slot.cmd.status();
            if st != MTLCommandBufferStatus::Completed && st != MTLCommandBufferStatus::Error {
                continue;
            }
            let len = slot.buf.length();
            if len >= need && len <= max_keep && best.is_none_or(|(_, bl)| len < bl) {
                best = Some((i, len));
            }
        }
        if let Some((idx, _)) = best {
            slots[idx].cmd = objc2::Message::retain(cmd);
            slots[idx].last_used_frame = frame;
            return Some(slots[idx].buf.clone());
        }
        // Keep idle completed pool memory bounded so peak-load RT scratch
        // buffers don't stay wired forever on 16 GiB Macs.
        let mut idle_bytes: usize = slots
            .iter()
            .filter(|s| {
                matches!(
                    s.cmd.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                )
            })
            .map(|s| s.buf.length())
            .sum();
        while idle_bytes > POOL_MAX_IDLE_BYTES || slots.len() >= 24 {
            let victim = slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    matches!(
                        s.cmd.status(),
                        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                    )
                })
                .max_by_key(|(_, s)| s.buf.length())
                .map(|(i, _)| i);
            let Some(pos) = victim else { break };
            idle_bytes = idle_bytes.saturating_sub(slots[pos].buf.length());
            slots.swap_remove(pos);
        }
        let alloc_bytes = need.next_power_of_two().max(4096);
        let buf = Shared(device.newBufferWithLength_options(alloc_bytes, self.options)?);
        slots.push(PoolSlot {
            cmd: objc2::Message::retain(cmd),
            buf: buf.clone(),
            last_used_frame: frame,
        });
        Some(buf)
    }

    /// Drops completed pool buffers that have been unused for more than
    /// `max_idle_frames`, and trims remaining completed idle bytes down to
    /// `max_idle_bytes` (largest buffers dropped first).
    fn trim(&self, frame: u64, max_idle_frames: u64, max_idle_bytes: usize) -> (usize, usize) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let mut dropped_count = 0usize;
        let mut dropped_bytes = 0usize;
        if max_idle_frames > 0 {
            slots.retain(|s| {
                let completed = matches!(
                    s.cmd.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                );
                let stale = completed && frame.saturating_sub(s.last_used_frame) > max_idle_frames;
                if stale {
                    dropped_count += 1;
                    dropped_bytes += s.buf.length();
                }
                !stale
            });
        }
        let mut idle_bytes: usize = slots
            .iter()
            .filter(|s| {
                matches!(
                    s.cmd.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                )
            })
            .map(|s| s.buf.length())
            .sum();
        while idle_bytes > max_idle_bytes {
            let victim = slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    matches!(
                        s.cmd.status(),
                        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                    )
                })
                .max_by_key(|(_, s)| s.buf.length())
                .map(|(i, _)| i);
            let Some(pos) = victim else { break };
            let len = slots[pos].buf.length();
            idle_bytes = idle_bytes.saturating_sub(len);
            dropped_count += 1;
            dropped_bytes += len;
            slots.swap_remove(pos);
        }
        (dropped_count, dropped_bytes)
    }

    fn live_bytes(&self) -> usize {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.iter().map(|s| s.buf.length()).sum()
    }
}

fn private_pool() -> &'static BufferPool {
    static POOL: OnceLock<BufferPool> = OnceLock::new();
    POOL.get_or_init(|| BufferPool::new(MTLResourceOptions::StorageModePrivate))
}

fn shared_pool() -> &'static BufferPool {
    static POOL: OnceLock<BufferPool> = OnceLock::new();
    POOL.get_or_init(|| BufferPool::new(MTLResourceOptions::StorageModeShared))
}

fn dummy_buffer(host: &Host) -> Option<Buffer> {
    static DUMMY: OnceLock<Option<Buffer>> = OnceLock::new();
    DUMMY
        .get_or_init(|| {
            host.device
                .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
                .map(Shared)
        })
        .clone()
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn stage_writes_batch(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    writes: &[(u64, [u8; STUB_HEADER_BYTES], usize)],
) {
    let _ = stage_writes_batch_fenced(host, commands, views, scratch, writes, &[], None);
}

fn stage_writes_batch_fenced(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    writes: &[(u64, [u8; STUB_HEADER_BYTES], usize)],
    wait_fences: &[Retained<ProtocolObject<dyn objc2_metal::MTLFence>>],
    out_fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
) -> bool {
    if writes.is_empty() {
        return false;
    }
    let mut copies: Vec<(usize, Buffer, usize, usize, usize)> = Vec::with_capacity(writes.len());
    let mut staging_bytes = 0usize;
    for (idx, &(dst_va, ref data, len)) in writes.iter().enumerate() {
        if dst_va == 0 || len == 0 {
            continue;
        }
        let slice = &data[..len];
        let Some(dst_view) = views.of(host, dst_va as usize, len, true) else {
            let _ = crate::null::write_from(dst_va as *mut u8, slice);
            continue;
        };
        if dst_view.copy {
            let _ = crate::null::write_from(dst_va as *mut u8, slice);
            continue;
        }
        let src_off = staging_bytes;
        staging_bytes = (staging_bytes + len + 15) & !15;
        copies.push((idx, dst_view.buffer, dst_view.offset, src_off, len));
    }
    if copies.is_empty() {
        return false;
    }
    let Some(src_buf) = shared_pool().acquire(&host.device, commands, staging_bytes.max(16)) else {
        return false;
    };
    let base = src_buf.contents().as_ptr().cast::<u8>();
    for &(idx, _, _, src_off, len) in &copies {
        unsafe {
            std::ptr::copy_nonoverlapping(writes[idx].1.as_ptr(), base.add(src_off), len);
        }
    }
    let mut signaled = false;
    if let Some(blit) = super::gputime::blit_encoder_lent(commands, "rt stubs") {
        for f in wait_fences {
            blit.waitForFence(f);
        }
        for (_, dst_buf, dst_off, src_off, len) in copies {
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &src_buf, src_off, &dst_buf, dst_off, len,
                );
            }
        }
        if let Some(f) = out_fence {
            blit.updateFence(f);
            signaled = true;
        }
        blit.endEncoding();
    }
    scratch.push(src_buf);
    signaled
}

fn stage_bytes_write(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    dst_va: u64,
    bytes: &[u8],
) {
    if dst_va == 0 || bytes.is_empty() || bytes.len() > STUB_HEADER_BYTES {
        return;
    }
    let mut buf = [0u8; STUB_HEADER_BYTES];
    buf[..bytes.len()].copy_from_slice(bytes);
    stage_writes_batch(
        host,
        commands,
        views,
        scratch,
        &[(dst_va, buf, bytes.len())],
    );
}

fn stub_header_bytes(is_tlas: bool) -> [u8; STUB_HEADER_BYTES] {
    let mut b = [0u8; STUB_HEADER_BYTES];
    let w0: u32 = if is_tlas { 0x8000_0000 } else { 0x8000_0006 };
    b[0..4].copy_from_slice(&w0.to_le_bytes());
    b[4..8].copy_from_slice(&3u32.to_le_bytes()); // total 64-byte nodes - 1 -> 256 bytes
    b[48..52].copy_from_slice(&0xffff_ffffu32.to_le_bytes()); // rootNodePtr = Invalid -> immediate miss
    b
}

// ---------------------------------------------------------------------------
// Metal RT UserID Instance Descriptor (matches MTLAccelerationStructureUserIDInstanceDescriptor)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalUserIdInstance {
    cols: [[f32; 3]; 4],
    options: u32,
    mask: u32,
    intersection_table_offset: u32,
    accel_index: u32,
    user_id: u32,
}

const _: () = assert!(
    size_of::<MetalUserIdInstance>()
        == size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>()
        && size_of::<MetalUserIdInstance>() == 68
);

fn transpose_row_major_3x4(rm: &[f32; 12]) -> [[f32; 3]; 4] {
    [
        [rm[0], rm[4], rm[8]],
        [rm[1], rm[5], rm[9]],
        [rm[2], rm[6], rm[10]],
        [rm[3], rm[7], rm[11]],
    ]
}

// ---------------------------------------------------------------------------
// BLAS & TLAS Execution on Metal
// ---------------------------------------------------------------------------

/// A cluster list's triangle count and its length in bytes: the header, the cluster records,
/// the triangle words, and the 16-bit vertex list up to the last entry a triangle names (each
/// triangle word names its cluster and three places in that cluster's part of the list).
///
/// The length is exact. It was an estimate once (128 entries a cluster), and a small mesh whose
/// list ended just before unmapped memory could then not be read at all and was left out of
/// its structure: one geometry every frame in the prologue's cell (runs gm_native6-9:
/// `no_memory` cluster list, 420 bytes asked for).
fn cluster_index_bytes(index_va: u64) -> Option<(u32, usize)> {
    let mut hdr = [0u8; 8];
    if !read_bytes(index_va, &mut hdr) {
        return None;
    }
    let cluster_count = (u32_le(&hdr, 0) & 0x1ffff) as usize;
    let prim_count = u32_le(&hdr, 4) as usize;
    if prim_count > (1 << 24) || cluster_count > (1 << 17) {
        return None;
    }
    let prims_off = cluster_count * 16;
    let list_off = 12usize + prims_off + prim_count * 4;
    let mut body = vec![0u8; list_off - 12];
    if !read_bytes(index_va + 12, &mut body) {
        return None;
    }
    // The entries each cluster's triangles reach into its part of the list.
    let mut reach = vec![0usize; cluster_count];
    for p in 0..prim_count {
        let pd = u32_le(&body, prims_off + p * 4);
        if let Some(r) = reach.get_mut((pd >> 21) as usize) {
            let last = (pd & 0x7f).max(pd >> 7 & 0x7f).max(pd >> 14 & 0x7f) as usize;
            *r = (*r).max(last + 1);
        }
    }
    let mut entries = 0usize;
    for (c, &r) in reach.iter().enumerate() {
        if r != 0 {
            let d0 = u32_le(&body, c * 16);
            let d1 = u32_le(&body, c * 16 + 4);
            let base_vtx = ((((d0 >> 14) & 1) << 16) | (d1 & 0xffff)) as usize;
            entries = entries.max(base_vtx + r);
        }
    }
    Some((prim_count as u32, list_off + entries * 2))
}

/// Title memory a geometry's vertices or indices are in, for the GPU.
struct Wrapped {
    buffer: Buffer,
    offset: usize,
}

/// `[at, at + len)` of title memory as a Metal buffer: the memory itself where Metal wraps it,
/// else a copy made now of what the CPU reads there (index lists and static vertices are the
/// CPU's; counted as `copied`), else nothing (counted, with the first address of the kind).
fn wrapped(
    host: &Host,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    at: usize,
    len: usize,
    what: &'static str,
) -> Option<Wrapped> {
    if let Some(v) = views.of(host, at, len, false) {
        return Some(Wrapped {
            buffer: v.buffer,
            offset: v.offset,
        });
    }
    let mut bytes = vec![0u8; len];
    if at != 0 && crate::null::read_into(at as *const u8, &mut bytes) {
        let b = host
            .device
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)?;
        // SAFETY: the new buffer holds `len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.contents().as_ptr().cast::<u8>(), len)
        };
        let b = Shared(b);
        scratch.push(b.clone());
        report::copied();
        return Some(Wrapped {
            buffer: b,
            offset: 0,
        });
    }
    report::no_memory(what, at as u64, len)
}

/// A geometry of one triangle without area: it keeps a geometry's index in its bottom level
/// where the geometry itself could not be given to Metal (a hit's geometry index is the
/// title's: `native-tracers.md`, section 4). No ray meets it.
fn placeholder_geometry(
    host: &Host,
) -> Option<Retained<MTLAccelerationStructureGeometryDescriptor>> {
    let tri = dummy_buffer(host)?;
    let geom = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    geom.setVertexBuffer(Some(&tri));
    geom.setVertexFormat(MTLAttributeFormat::Float3);
    // SAFETY: one triangle of three packed float3 in the zeroed 64-byte dummy buffer.
    unsafe {
        geom.setVertexStride(12);
        geom.setTriangleCount(1);
    }
    geom.setOpaque(true);
    // (Per-primitive data as every real geometry has: the same zero bytes.)
    geom.setPrimitiveDataBuffer(Some(&tri));
    geom.setPrimitiveDataStride(PRIMITIVE_DATA_BYTES);
    geom.setPrimitiveDataElementSize(PRIMITIVE_DATA_BYTES);
    Some(Retained::into_super(geom))
}

enum PosSource {
    Direct(Buffer, usize, u32),
    Slab(usize, u32),
}

enum IdxSource {
    None,
    Direct(Buffer, usize, MTLIndexType),
    Slab(usize, MTLIndexType),
}

enum IdxDest {
    Dedicated(Buffer),
    Slab(usize),
}

struct VertexJob {
    src: Buffer,
    quant_hdr: Option<(Buffer, usize)>,
    xform: Option<(Buffer, usize)>,
    out_slab_off: usize,
    args: VertexPrepArgs,
    count: usize,
}

struct IndexJob {
    src: Option<Buffer>,
    dst: IdxDest,
    args: IndexPrepArgs,
    tri_count: usize,
}

struct NormalJob {
    pos: PosSource,
    idx: IdxSource,
    out_slab_off: usize,
    args: NormalPrepArgs,
    tri_count: usize,
}

struct PlannedGeom {
    opaque: bool,
    tri_count: usize,
    pos: PosSource,
    idx: IdxSource,
    norm_slab_off: usize,
}

struct PlannedBlas<'a> {
    build: &'a RtBuild,
    is_refit: bool,
    allow_update: bool,
    existing_src: Option<Arc<RtBlasEntry>>,
    geoms: Vec<Option<PlannedGeom>>,
    new_topo: Vec<RtGeomTopo>,
}

fn plan_triangle_geometry(
    host: &Host,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    g: &RtGeometrySpec,
    cached_index: Option<&(Buffer, usize, MTLIndexType)>,
    keep_index: bool,
    prep_bytes: &mut usize,
    vtx_jobs: &mut Vec<VertexJob>,
    idx_jobs: &mut Vec<IndexJob>,
    norm_jobs: &mut Vec<NormalJob>,
) -> Option<(PlannedGeom, Option<(Buffer, usize, MTLIndexType)>)> {
    if g.kind != 0 {
        return None;
    }
    let stride_raw = g.vertex_stride & 0x7fff;
    // LoadTriangles (f6e47efa 0xd4..0x2b0, 0xa44..0xb88) swaps (i0, i2) only for cluster-packed index format 53.
    let swap_winding = g.index_format == 53 && (g.vertex_stride & 0x8000) != 0;
    // Scan cluster list once (previously scanned twice for tri_count and src_len).
    let cluster_info = (g.index_format == 53 && g.index_va != 0)
        .then(|| cluster_index_bytes(g.index_va))
        .flatten();
    let tri_count = if g.index_format == 53 && g.index_va != 0 {
        cluster_info
            .map(|(p, _)| p as usize)
            .unwrap_or((g.index_count / 3) as usize)
    } else if g.index_count > 0 {
        (g.index_count / 3) as usize
    } else {
        (g.vertex_count / 3) as usize
    };
    if tri_count == 0 || g.vertex_count == 0 || g.vertex_va == 0 {
        return None;
    }

    // 1) Resolve / plan vertex conversion
    let direct_vertices = matches!(g.vertex_format, 2 | 6)
        && g.transform_va == 0
        && (stride_raw >= 12)
        && (stride_raw & 3) == 0
        && (g.vertex_va & 3) == 0;

    let pos = if direct_vertices {
        let len = (g.vertex_count as usize).saturating_mul(stride_raw as usize);
        let v_view = wrapped(
            host,
            views,
            scratch,
            g.vertex_va as usize,
            len.max(12),
            "vertices",
        )?;
        PosSource::Direct(v_view.buffer, v_view.offset, stride_raw)
    } else {
        let is_quant = g.vertex_format == 16;
        let v_bytes = (g.vertex_count as usize).saturating_mul(stride_raw.max(8) as usize);
        let src_base = (g.vertex_va as usize) & !3;
        let byte_off = (g.vertex_va as usize) & 3;
        let v_view = wrapped(
            host,
            views,
            scratch,
            src_base,
            (byte_off + v_bytes).max(16),
            "vertices to convert",
        )?;
        let out_bytes = (g.vertex_count as usize) * 12;
        let out_off = *prep_bytes;
        *prep_bytes += align256(out_bytes.max(16));

        let quant_hdr = if is_quant && g.vertex_va >= 32 {
            views
                .of(host, (g.vertex_va - 32) as usize, 32, false)
                .map(|q| (q.buffer, q.offset))
        } else {
            None
        };
        let xform = if g.transform_va != 0 {
            views
                .of(host, g.transform_va as usize, 48, false)
                .map(|t| (t.buffer, t.offset))
        } else {
            None
        };
        let args = VertexPrepArgs {
            vertex_count: g.vertex_count,
            format: g.vertex_format,
            stride: stride_raw.max(4),
            byte_offset: (v_view.offset + byte_off) as u32,
            has_quant_hdr: u32::from(quant_hdr.is_some()),
            has_transform: u32::from(xform.is_some()),
            _pad0: 0,
            _pad1: 0,
        };
        vtx_jobs.push(VertexJob {
            src: v_view.buffer,
            quant_hdr,
            xform,
            out_slab_off: out_off,
            args,
            count: g.vertex_count as usize,
        });
        PosSource::Slab(out_off, 12)
    };

    // 2) Resolve / plan index conversion (reuse cached topology if refitting)
    let (idx, new_cached_idx) = if let Some((ibuf, ioff, itype)) = cached_index {
        (
            IdxSource::Direct(ibuf.clone(), *ioff, *itype),
            Some((ibuf.clone(), *ioff, *itype)),
        )
    } else if g.index_format == 0 || g.index_va == 0 {
        if swap_winding {
            let out_bytes = tri_count * 12;
            let args = IndexPrepArgs {
                tri_count: tri_count as u32,
                format: 0,
                byte_offset: 0,
                swap_winding: 1,
            };
            if keep_index {
                let out_ibuf = Shared(host.device.newBufferWithLength_options(
                    out_bytes,
                    MTLResourceOptions::StorageModePrivate,
                )?);
                idx_jobs.push(IndexJob {
                    src: None,
                    dst: IdxDest::Dedicated(out_ibuf.clone()),
                    args,
                    tri_count,
                });
                (
                    IdxSource::Direct(out_ibuf.clone(), 0, MTLIndexType::UInt32),
                    Some((out_ibuf, 0, MTLIndexType::UInt32)),
                )
            } else {
                let out_off = *prep_bytes;
                *prep_bytes += align256(out_bytes.max(16));
                idx_jobs.push(IndexJob {
                    src: None,
                    dst: IdxDest::Slab(out_off),
                    args,
                    tri_count,
                });
                (IdxSource::Slab(out_off, MTLIndexType::UInt32), None)
            }
        } else {
            (IdxSource::None, None)
        }
    } else {
        let direct_indices =
            !swap_winding && matches!(g.index_format, 42 | 57) && (g.index_va & 3) == 0;
        if direct_indices {
            let (elem_bytes, mtl_type) = if g.index_format == 42 {
                (4usize, MTLIndexType::UInt32)
            } else {
                (2usize, MTLIndexType::UInt16)
            };
            let i_len = tri_count * 3 * elem_bytes;
            let i_view = wrapped(
                host,
                views,
                scratch,
                g.index_va as usize,
                i_len.max(4),
                "indices",
            )?;
            let kept = keep_index.then(|| (i_view.buffer.clone(), i_view.offset, mtl_type));
            (
                IdxSource::Direct(i_view.buffer, i_view.offset, mtl_type),
                kept,
            )
        } else {
            let src_len = if g.index_format == 53 {
                cluster_info
                    .map(|(_, b)| b)
                    .unwrap_or(tri_count * 16 + 4096)
            } else if g.index_format == 42 {
                tri_count * 12
            } else {
                tri_count * 6
            };
            let src_base = (g.index_va as usize) & !3;
            let byte_off = (g.index_va as usize) & 3;
            let i_view = wrapped(
                host,
                views,
                scratch,
                src_base,
                (byte_off + src_len).max(16),
                if g.index_format == 53 {
                    "cluster list"
                } else {
                    "indices to convert"
                },
            )?;
            let out_bytes = tri_count * 12;
            let args = IndexPrepArgs {
                tri_count: tri_count as u32,
                format: g.index_format,
                byte_offset: (i_view.offset + byte_off) as u32,
                swap_winding: u32::from(swap_winding),
            };
            if keep_index {
                let out_ibuf = Shared(host.device.newBufferWithLength_options(
                    out_bytes,
                    MTLResourceOptions::StorageModePrivate,
                )?);
                idx_jobs.push(IndexJob {
                    src: Some(i_view.buffer),
                    dst: IdxDest::Dedicated(out_ibuf.clone()),
                    args,
                    tri_count,
                });
                (
                    IdxSource::Direct(out_ibuf.clone(), 0, MTLIndexType::UInt32),
                    Some((out_ibuf, 0, MTLIndexType::UInt32)),
                )
            } else {
                let out_off = *prep_bytes;
                *prep_bytes += align256(out_bytes.max(16));
                idx_jobs.push(IndexJob {
                    src: Some(i_view.buffer),
                    dst: IdxDest::Slab(out_off),
                    args,
                    tri_count,
                });
                (IdxSource::Slab(out_off, MTLIndexType::UInt32), None)
            }
        }
    };

    // 3) Plan per-triangle object-space normals in the shared prep slab
    let norm_off = *prep_bytes;
    *prep_bytes += align256((tri_count * PRIMITIVE_DATA_BYTES).max(16));
    let pos_for_norm = match &pos {
        PosSource::Direct(b, o, s) => PosSource::Direct(b.clone(), *o, *s),
        PosSource::Slab(o, s) => PosSource::Slab(*o, *s),
    };
    let (idx_for_norm, index_bytes) = match &idx {
        IdxSource::None => (IdxSource::None, 0u32),
        IdxSource::Direct(b, o, t) => (
            IdxSource::Direct(b.clone(), *o, *t),
            if *t == MTLIndexType::UInt16 { 2 } else { 4 },
        ),
        IdxSource::Slab(o, t) => (
            IdxSource::Slab(*o, *t),
            if *t == MTLIndexType::UInt16 { 2 } else { 4 },
        ),
    };
    let vertex_stride = match &pos {
        PosSource::Direct(_, _, s) | PosSource::Slab(_, s) => *s,
    };
    norm_jobs.push(NormalJob {
        pos: pos_for_norm,
        idx: idx_for_norm,
        out_slab_off: norm_off,
        args: NormalPrepArgs {
            tri_count: tri_count as u32,
            vertex_stride,
            index_bytes,
            _pad: 0,
        },
        tri_count,
    });

    Some((
        PlannedGeom {
            opaque: (g.flags & 1) != 0,
            tri_count,
            pos,
            idx,
            norm_slab_off: norm_off,
        },
        new_cached_idx,
    ))
}

pub(crate) fn encode_blas_batch_on(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    builds: &[&RtBuild],
    frame: u32,
    fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
) -> Option<()> {
    let wait: Vec<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>> =
        fence.into_iter().map(|f| Retained::from(f)).collect();
    encode_blas_batch_on_fenced(
        host,
        commands,
        views,
        scratch,
        builds,
        frame,
        &wait,
        &[],
        None,
        None,
    )
    .map(|_| ())
}

fn encode_blas_batch_on_fenced(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    builds: &[&RtBuild],
    frame: u32,
    wait_fences: &[Retained<ProtocolObject<dyn objc2_metal::MTLFence>>],
    blit_wait_fences: &[Retained<ProtocolObject<dyn objc2_metal::MTLFence>>],
    accel_out_fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
    blit_out_fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
) -> Option<(bool, bool)> {
    if builds.is_empty() {
        return Some((false, false));
    }
    let pipes = prep_pipelines(host)?;
    let dummy = dummy_buffer(host)?;

    // Snapshot existing BLAS entries for refits in one lock acquisition.
    let existing_srcs: Vec<Option<Arc<RtBlasEntry>>> = {
        let st = scenes().lock().unwrap_or_else(|e| e.into_inner());
        builds
            .iter()
            .map(|build| {
                let is_refit = (build.flags & 0x20) != 0;
                if is_refit {
                    let src_va = if build.source_va != 0 {
                        build.source_va
                    } else {
                        build.dest_va
                    };
                    st.blas
                        .get(&src_va)
                        .filter(|e| e.allow_update && e.geom_topo.len() == build.geometries.len())
                        .cloned()
                } else {
                    None
                }
            })
            .collect()
    };

    // 1) Plan all geometries across all BLAS builds in the batch.
    let mut prep_bytes = 0usize;
    let mut vtx_jobs: Vec<VertexJob> = Vec::new();
    let mut idx_jobs: Vec<IndexJob> = Vec::new();
    let mut norm_jobs: Vec<NormalJob> = Vec::new();
    let mut planned: Vec<PlannedBlas<'_>> = Vec::with_capacity(builds.len());

    for (build, existing_src) in builds.iter().zip(existing_srcs.into_iter()) {
        let is_refit = (build.flags & 0x20) != 0;
        let allow_update = (build.flags & 0x01) != 0;
        let keep_index = allow_update || is_refit;
        let mut geoms = Vec::with_capacity(build.geometries.len());
        let mut new_topo = Vec::with_capacity(build.geometries.len());

        for (gi, g) in build.geometries.iter().enumerate() {
            let cached = existing_src
                .as_ref()
                .and_then(|e| e.geom_topo[gi].index_buf.as_ref());
            let prepared = plan_triangle_geometry(
                host,
                views,
                scratch,
                g,
                cached,
                keep_index,
                &mut prep_bytes,
                &mut vtx_jobs,
                &mut idx_jobs,
                &mut norm_jobs,
            );
            report::geometry(g, prepared.as_ref().map(|(p, _)| p.tri_count));
            if let Some((pg, idx_cached)) = prepared {
                new_topo.push(RtGeomTopo {
                    index_buf: idx_cached,
                    tri_count: pg.tri_count,
                    flags: g.flags,
                });
                geoms.push(Some(pg));
            } else {
                new_topo.push(RtGeomTopo {
                    index_buf: None,
                    tri_count: 0,
                    flags: g.flags,
                });
                geoms.push(None);
            }
        }
        planned.push(PlannedBlas {
            build,
            is_refit,
            allow_update,
            existing_src,
            geoms,
            new_topo,
        });
    }

    // 2) Run ALL vertex/index conversions + face normals in ONE concurrent compute encoder!
    let mut fence_waited = false;
    let prep_slab = if prep_bytes > 0 {
        let slab = private_pool().acquire(&host.device, commands, prep_bytes)?;
        scratch.push(slab.clone());
        Some(slab)
    } else {
        None
    };

    if !vtx_jobs.is_empty() || !idx_jobs.is_empty() || !norm_jobs.is_empty() {
        let enc = super::gputime::compute_encoder_lent(commands, true, "rt prep")?;
        if !wait_fences.is_empty() {
            for f in wait_fences {
                enc.waitForFence(f);
            }
            fence_waited = true;
        }
        let slab_ref = prep_slab.as_ref();
        for job in &vtx_jobs {
            let slab = slab_ref?;
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&job.src), 0, 0);
                match &job.quant_hdr {
                    Some((q, off)) => enc.setBuffer_offset_atIndex(Some(q), *off, 1),
                    None => enc.setBuffer_offset_atIndex(Some(&dummy), 0, 1),
                }
                match &job.xform {
                    Some((t, off)) => enc.setBuffer_offset_atIndex(Some(t), *off, 2),
                    None => enc.setBuffer_offset_atIndex(Some(&dummy), 0, 2),
                }
                enc.setBuffer_offset_atIndex(Some(slab), job.out_slab_off, 3);
                enc.setBytes_length_atIndex(
                    NonNull::from(&job.args).cast(),
                    size_of::<VertexPrepArgs>(),
                    4,
                );
            }
            dispatch_1d(&enc, &pipes.convert_vertices, job.count);
        }
        for job in &idx_jobs {
            unsafe {
                match &job.src {
                    Some(src) => enc.setBuffer_offset_atIndex(Some(src), 0, 0),
                    None => enc.setBuffer_offset_atIndex(Some(&dummy), 0, 0),
                }
                match &job.dst {
                    IdxDest::Dedicated(buf) => enc.setBuffer_offset_atIndex(Some(buf), 0, 1),
                    IdxDest::Slab(off) => enc.setBuffer_offset_atIndex(Some(slab_ref?), *off, 1),
                }
                enc.setBytes_length_atIndex(
                    NonNull::from(&job.args).cast(),
                    size_of::<IndexPrepArgs>(),
                    2,
                );
            }
            dispatch_1d(&enc, &pipes.convert_indices, job.tri_count);
        }
        if (!vtx_jobs.is_empty() || !idx_jobs.is_empty()) && !norm_jobs.is_empty() {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        for job in &norm_jobs {
            let slab = slab_ref?;
            unsafe {
                match &job.pos {
                    PosSource::Direct(b, off, _) => enc.setBuffer_offset_atIndex(Some(b), *off, 0),
                    PosSource::Slab(off, _) => enc.setBuffer_offset_atIndex(Some(slab), *off, 0),
                }
                match &job.idx {
                    IdxSource::Direct(b, off, _) => enc.setBuffer_offset_atIndex(Some(b), *off, 1),
                    IdxSource::Slab(off, _) => enc.setBuffer_offset_atIndex(Some(slab), *off, 1),
                    IdxSource::None => match &job.pos {
                        PosSource::Direct(b, off, _) => {
                            enc.setBuffer_offset_atIndex(Some(b), *off, 1)
                        }
                        PosSource::Slab(off, _) => {
                            enc.setBuffer_offset_atIndex(Some(slab), *off, 1)
                        }
                    },
                }
                enc.setBuffer_offset_atIndex(Some(slab), job.out_slab_off, 2);
                enc.setBytes_length_atIndex(
                    NonNull::from(&job.args).cast(),
                    size_of::<NormalPrepArgs>(),
                    3,
                );
            }
            dispatch_1d(&enc, &pipes.face_normals, job.tri_count);
        }
        enc.endEncoding();
    }

    // 3) Build MTLPrimitiveAccelerationStructureDescriptors & encode ALL BLASes in ONE accel encoder!
    enum AccelOp {
        Refit {
            src: Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
            dst: Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
            desc: Retained<MTLPrimitiveAccelerationStructureDescriptor>,
            scratch_off: usize,
        },
        Build {
            dst: Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
            desc: Retained<MTLPrimitiveAccelerationStructureDescriptor>,
            scratch_off: usize,
        },
    }

    let mut accel_ops: Vec<AccelOp> = Vec::with_capacity(planned.len());
    let mut accel_scratch_bytes = 0usize;
    let mut entries: Vec<(u64, Arc<RtBlasEntry>)> = Vec::with_capacity(planned.len());
    let mut writes: Vec<(u64, [u8; STUB_HEADER_BYTES], usize)> =
        Vec::with_capacity(planned.len() * 2);
    let mut any_build = false;
    let mut any_refit = false;
    let stub = stub_header_bytes(false);
    let mut compact_asks: Vec<compact::Ask> = Vec::new();

    for pb in planned {
        let mut geom_descs: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> =
            Vec::with_capacity(pb.geoms.len());
        for g_opt in pb.geoms {
            if let Some(pg) = g_opt {
                let desc = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                desc.setOpaque(pg.opaque);
                unsafe { desc.setTriangleCount(pg.tri_count) };
                match pg.pos {
                    PosSource::Direct(b, off, stride) => {
                        desc.setVertexBuffer(Some(&b));
                        unsafe {
                            desc.setVertexBufferOffset(off);
                            desc.setVertexStride(stride as usize);
                        }
                    }
                    PosSource::Slab(off, stride) => {
                        let slab = prep_slab.as_ref()?;
                        desc.setVertexBuffer(Some(slab));
                        unsafe {
                            desc.setVertexBufferOffset(off);
                            desc.setVertexStride(stride as usize);
                        }
                    }
                }
                desc.setVertexFormat(MTLAttributeFormat::Float3);
                match pg.idx {
                    IdxSource::None => {}
                    IdxSource::Direct(b, off, itype) => {
                        desc.setIndexBuffer(Some(&b));
                        unsafe { desc.setIndexBufferOffset(off) };
                        desc.setIndexType(itype);
                    }
                    IdxSource::Slab(off, itype) => {
                        let slab = prep_slab.as_ref()?;
                        desc.setIndexBuffer(Some(slab));
                        unsafe { desc.setIndexBufferOffset(off) };
                        desc.setIndexType(itype);
                    }
                }
                let slab = prep_slab.as_ref()?;
                desc.setPrimitiveDataBuffer(Some(slab));
                unsafe { desc.setPrimitiveDataBufferOffset(pg.norm_slab_off) };
                desc.setPrimitiveDataStride(PRIMITIVE_DATA_BYTES);
                desc.setPrimitiveDataElementSize(PRIMITIVE_DATA_BYTES);
                geom_descs.push(Retained::into_super(desc));
            } else if let Some(empty) = placeholder_geometry(host) {
                geom_descs.push(empty);
            }
        }

        let entry = if geom_descs.is_empty() {
            let accel = dummy_blas(host, commands, scratch)?;
            Arc::new(RtBlasEntry {
                va: pb.build.dest_va,
                byte_span: DEFAULT_COMPACTED_BYTES,
                accel,
                allow_update: false,
                geom_topo: Vec::new(),
                built_frame: frame,
                last_tlas_frame: AtomicU64::new(u64::from(frame)),
            })
        } else {
            let prim_desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            prim_desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geom_descs)));
            let mut usage = MTLAccelerationStructureUsage::None;
            if pb.allow_update || pb.is_refit {
                usage |= MTLAccelerationStructureUsage::Refit;
            }
            if (pb.build.flags & 0x08) != 0 {
                usage |= MTLAccelerationStructureUsage::PreferFastBuild;
            }
            prim_desc.setUsage(usage);

            let sizes = host
                .device
                .accelerationStructureSizesWithDescriptor(&prim_desc);
            if let Some(ref src_entry) = pb.existing_src {
                let scratch_off = accel_scratch_bytes;
                accel_scratch_bytes += align256(sizes.refitScratchBufferSize.max(256));
                let dst_accel = if pb.build.dest_va == src_entry.va {
                    src_entry.accel.clone()
                } else {
                    Shared(host.device.newAccelerationStructureWithSize(
                        sizes.accelerationStructureSize.max(256),
                    )?)
                };
                accel_ops.push(AccelOp::Refit {
                    src: src_entry.accel.clone(),
                    dst: dst_accel.clone(),
                    desc: prim_desc,
                    scratch_off,
                });
                any_refit = true;
                STAT_BLAS_REFITS.fetch_add(1, Ordering::Relaxed);
                Arc::new(RtBlasEntry {
                    va: pb.build.dest_va,
                    byte_span: DEFAULT_COMPACTED_BYTES,
                    accel: dst_accel,
                    allow_update: true,
                    geom_topo: pb.new_topo,
                    built_frame: frame,
                    last_tlas_frame: AtomicU64::new(u64::from(frame)),
                })
            } else {
                let scratch_off = accel_scratch_bytes;
                accel_scratch_bytes += align256(sizes.buildScratchBufferSize.max(256));
                let accel =
                    Shared(host.device.newAccelerationStructureWithSize(
                        sizes.accelerationStructureSize.max(256),
                    )?);
                accel_ops.push(AccelOp::Build {
                    dst: accel.clone(),
                    desc: prim_desc,
                    scratch_off,
                });
                any_build = true;
                STAT_BLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
                Arc::new(RtBlasEntry {
                    va: pb.build.dest_va,
                    byte_span: DEFAULT_COMPACTED_BYTES,
                    accel,
                    allow_update: pb.allow_update || pb.is_refit,
                    geom_topo: pb.new_topo,
                    built_frame: frame,
                    last_tlas_frame: AtomicU64::new(u64::from(frame)),
                })
            }
        };

        if pb.build.dest_va != 0 {
            entries.push((pb.build.dest_va, entry.clone()));
            writes.push((pb.build.dest_va, stub, STUB_HEADER_BYTES));
        }
        for post in &pb.build.postbuild {
            let mut b = [0u8; STUB_HEADER_BYTES];
            b[..8].copy_from_slice(&entry.byte_span.to_le_bytes());
            writes.push((post.dest_va, b, 8));
        }
        compact::ask(
            &mut compact_asks,
            pb.build,
            pb.existing_src.is_some(),
            &entry,
        );
    }

    let mut signaled_accel = false;
    if !accel_ops.is_empty() {
        let accel_scratch =
            private_pool().acquire(&host.device, commands, accel_scratch_bytes.max(256))?;
        let label = match (any_build, any_refit) {
            (true, true) => "blas batch",
            (false, true) => "blas refit",
            _ => "blas build",
        };
        let enc = super::gputime::accel_encoder(commands, label)?;
        if !fence_waited {
            for f in wait_fences {
                enc.waitForFence(f);
            }
        }
        for op in &accel_ops {
            match op {
                AccelOp::Refit {
                    src,
                    dst,
                    desc,
                    scratch_off,
                } => unsafe {
                    enc.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                        src,
                        desc,
                        Some(dst),
                        Some(&accel_scratch),
                        *scratch_off,
                    );
                },
                AccelOp::Build {
                    dst,
                    desc,
                    scratch_off,
                } => {
                    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        dst,
                        desc,
                        &accel_scratch,
                        *scratch_off,
                    );
                }
            }
        }
        compact::encode_queries(host, commands, &enc, &compact_asks, frame);
        if let Some(f) = accel_out_fence {
            enc.updateFence(f);
            signaled_accel = true;
        }
        enc.endEncoding();
        scratch.push(accel_scratch);
    }

    if !entries.is_empty() {
        let mut replaced = Vec::new();
        {
            let mut st = scenes().lock().unwrap_or_else(|e| e.into_inner());
            for (va, entry) in entries {
                if let Some(old) = st.blas.insert(va, entry) {
                    replaced.push(RetiredRt::Blas(old));
                }
            }
        }
        if !replaced.is_empty() {
            bury_rt(replaced, u64::from(frame));
        }
    }

    // 4) Coalesce ALL stub headers + postbuild writes into ONE blit encoder!
    let signaled_blit = stage_writes_batch_fenced(
        host,
        commands,
        views,
        scratch,
        &writes,
        blit_wait_fences,
        blit_out_fence,
    );
    Some((signaled_accel, signaled_blit))
}

fn encode_tlas_build(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    build: &RtBuild,
    frame: u32,
    wait_fences: &[Retained<ProtocolObject<dyn objc2_metal::MTLFence>>],
    blit_wait_fences: &[Retained<ProtocolObject<dyn objc2_metal::MTLFence>>],
    accel_out_fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
    blit_out_fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
) -> Option<(bool, bool)> {
    let n = build.num_descs as usize;
    let mut raw_instances = Vec::with_capacity(n);
    if n > 0 {
        let mut buf = [0u8; 64];
        if build.descs_layout == 0 && build.instance_descs_va != 0 {
            let total = n.saturating_mul(64);
            let mut all = vec![0u8; total];
            if crate::null::read_into(build.instance_descs_va as *const u8, &mut all) {
                for chunk in all.chunks_exact(64) {
                    raw_instances.push(chunk.try_into().unwrap());
                }
            }
        } else {
            for &ptr in build.instance_ptrs.iter().take(n) {
                if ptr != 0 && read_bytes(ptr, &mut buf) {
                    raw_instances.push(buf);
                } else {
                    raw_instances.push([0u8; 64]);
                }
            }
        }
    }

    let mut blas_table: Vec<Shared<ProtocolObject<dyn MTLAccelerationStructure>>> = Vec::new();
    let mut blas_to_idx: HashMap<u64, u32> = HashMap::new();
    let mut metal_descs: Vec<MetalUserIdInstance> = Vec::with_capacity(raw_instances.len());
    let mut meta_words: Vec<[u32; 4]> = Vec::with_capacity(raw_instances.len());

    report::flush_maps(frame);
    let fallback_blas = dummy_blas(host, commands, scratch)?;
    // (Only the bottom levels this top level names, not a copy of the whole registry per build.)
    let frame_u64 = u64::from(frame);
    let blas_map: HashMap<u64, Shared<ProtocolObject<dyn MTLAccelerationStructure>>> = {
        let st = scenes().lock().unwrap_or_else(|e| e.into_inner());
        raw_instances
            .iter()
            .map(|i| u64_le(i, 56))
            .filter_map(|va| {
                st.blas.get(&va).map(|e| {
                    e.last_tlas_frame.store(frame_u64, Ordering::Relaxed);
                    (va, e.accel.clone())
                })
            })
            .collect()
    };
    let mut centres: Vec<[f32; 3]> = Vec::new();
    let (mut resolved, mut unresolved, mut null) = (0u64, 0u64, 0u64);

    for (idx, inst) in raw_instances.iter().enumerate() {
        let mut xform_rm = [0.0f32; 12];
        for (i, f) in xform_rm.iter_mut().enumerate() {
            *f = f32::from_bits(u32_le(inst, i * 4));
        }
        let id_mask = u32_le(inst, 48);
        let sbt_flags = u32_le(inst, 52);
        let blas_va = u64_le(inst, 56);

        let d3d_mask = (id_mask >> 24) & 0xff;
        let d3d_flags = (sbt_flags >> 24) & 0xff;
        let blas_entry = (blas_va != 0).then(|| blas_map.get(&blas_va)).flatten();

        let (accel_idx, mask) = if let Some(entry) = blas_entry {
            let accel_idx = *blas_to_idx.entry(blas_va).or_insert_with(|| {
                let i = blas_table.len() as u32;
                blas_table.push(entry.clone());
                i
            });
            resolved += 1;
            centres.push([xform_rm[3], xform_rm[7], xform_rm[11]]);
            (accel_idx, d3d_mask)
        } else {
            if blas_va == 0 {
                null += 1
            } else {
                unresolved += 1
            }
            // Reference placeholder slot with mask = 0 so instance is safely inactive.
            let accel_idx = *blas_to_idx.entry(0).or_insert_with(|| {
                let i = blas_table.len() as u32;
                blas_table.push(fallback_blas.clone());
                i
            });
            (accel_idx, 0u32)
        };

        let mut opt = MTLAccelerationStructureInstanceOptions::None;
        if (d3d_flags & 1) != 0 {
            opt |= MTLAccelerationStructureInstanceOptions::DisableTriangleCulling;
        }
        if (d3d_flags & 2) != 0 {
            opt |=
                MTLAccelerationStructureInstanceOptions::TriangleFrontFacingWindingCounterClockwise;
        }
        if (d3d_flags & 4) != 0 {
            opt |= MTLAccelerationStructureInstanceOptions::Opaque;
        }
        if (d3d_flags & 8) != 0 {
            opt |= MTLAccelerationStructureInstanceOptions::NonOpaque;
        }

        metal_descs.push(MetalUserIdInstance {
            cols: transpose_row_major_3x4(&xform_rm),
            options: opt.0,
            mask,
            intersection_table_offset: 0,
            accel_index: accel_idx,
            // (The title's InstanceID: what a query's committed instance id is to give. The
            // instance's place in the list is Metal's own `instance_id`.)
            user_id: id_mask & 0x00ff_ffff,
        });
        let _ = idx;
        meta_words.push([id_mask, sbt_flags, blas_va as u32, (blas_va >> 32) as u32]);
    }

    if blas_table.is_empty() {
        blas_table.push(fallback_blas);
    }

    let inst_stride = size_of::<MetalUserIdInstance>();
    let inst_bytes = (metal_descs.len().max(1)) * inst_stride;
    let inst_buf = shared_pool().acquire(&host.device, commands, inst_bytes)?;
    if !metal_descs.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                metal_descs.as_ptr().cast::<u8>(),
                inst_buf.contents().as_ptr().cast::<u8>(),
                metal_descs.len() * inst_stride,
            );
        }
    }

    let meta_bytes = (meta_words.len().max(1)) * 16;
    let meta_buf = Shared(
        host.device
            .newBufferWithLength_options(meta_bytes, MTLResourceOptions::StorageModeShared)?,
    );
    if !meta_words.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                meta_words.as_ptr().cast::<u8>(),
                meta_buf.contents().as_ptr().cast::<u8>(),
                meta_words.len() * 16,
            );
        }
    }

    let retained_blases: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> =
        blas_table.iter().map(|b| b.0.clone()).collect();
    let tlas_desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
    tlas_desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
    tlas_desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
    tlas_desc.setInstanceDescriptorBuffer(Some(&inst_buf));
    unsafe {
        tlas_desc.setInstanceDescriptorBufferOffset(0);
        tlas_desc.setInstanceDescriptorStride(inst_stride);
        tlas_desc.setInstanceCount(metal_descs.len());
    }
    tlas_desc
        .setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&retained_blases)));

    let sizes = host
        .device
        .accelerationStructureSizesWithDescriptor(&tlas_desc);
    let accel = Shared(
        host.device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize.max(256))?,
    );
    let build_scratch = private_pool().acquire(
        &host.device,
        commands,
        sizes.buildScratchBufferSize.max(256),
    )?;

    let enc = super::gputime::accel_encoder(commands, "tlas build")?;
    for f in wait_fences {
        enc.waitForFence(f);
    }
    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &accel,
        &tlas_desc,
        &build_scratch,
        0,
    );
    let mut signaled_accel = false;
    if let Some(f) = accel_out_fence {
        enc.updateFence(f);
        signaled_accel = true;
    }
    enc.endEncoding();

    scratch.push(inst_buf);
    scratch.push(build_scratch);
    STAT_TLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
    report::top_level(build.dest_va, resolved, unresolved, null);
    report::scene_map(
        host,
        commands,
        scratch,
        &accel,
        &blas_table,
        &centres,
        build.dest_va,
        frame,
    );

    let mut writes: Vec<(u64, [u8; STUB_HEADER_BYTES], usize)> =
        Vec::with_capacity(1 + build.postbuild.len());
    if build.dest_va != 0 {
        let referenced_blas_vas: Vec<u64> =
            blas_to_idx.keys().copied().filter(|&va| va != 0).collect();
        let blas_ptrs = RtTlasEntry::make_blas_ptrs(&blas_table);
        let entry = Arc::new(RtTlasEntry {
            va: build.dest_va,
            byte_span: DEFAULT_COMPACTED_BYTES,
            accel,
            referenced_blases: blas_table,
            referenced_blas_vas,
            blas_ptrs,
            instance_meta: Some(meta_buf),
            instance_count: metal_descs.len() as u32,
            built_frame: frame,
        });
        let old = scenes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tlas
            .insert(build.dest_va, entry);
        if let Some(old) = old {
            bury_rt(vec![RetiredRt::Tlas(old)], frame_u64);
        }
        writes.push((build.dest_va, stub_header_bytes(true), STUB_HEADER_BYTES));
    }
    periodic_maintenance(frame_u64);
    for post in &build.postbuild {
        let mut b = [0u8; STUB_HEADER_BYTES];
        b[..8].copy_from_slice(&DEFAULT_COMPACTED_BYTES.to_le_bytes());
        writes.push((post.dest_va, b, 8));
    }
    let signaled_blit = stage_writes_batch_fenced(
        host,
        commands,
        views,
        scratch,
        &writes,
        blit_wait_fences,
        blit_out_fence,
    );
    Some((signaled_accel, signaled_blit))
}

pub(crate) fn encode_build_on(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    build: &RtBuild,
    frame: u32,
) -> Option<()> {
    encode_build_on_fenced(host, commands, views, scratch, build, frame, None)
}

pub(crate) fn encode_build_on_fenced(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    views: &mut Views,
    scratch: &mut Vec<Buffer>,
    build: &RtBuild,
    frame: u32,
    fence: Option<&ProtocolObject<dyn objc2_metal::MTLFence>>,
) -> Option<()> {
    let wait: Vec<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>> =
        fence.into_iter().map(|f| Retained::from(f)).collect();
    if build.kind == 0 {
        encode_tlas_build(
            host,
            commands,
            views,
            scratch,
            build,
            frame,
            &wait,
            &[],
            None,
            None,
        )
        .map(|_| ())
    } else {
        encode_blas_batch_on_fenced(
            host,
            commands,
            views,
            scratch,
            &[build],
            frame,
            &wait,
            &[],
            None,
            None,
        )
        .map(|_| ())
    }
}

pub(super) fn encode_blas_batch(run: &mut super::exec::Run<'_>, builds: &[&RtBuild]) {
    if builds.is_empty() {
        return;
    }
    run.end_pass();
    compact::drain(run);
    let host = run.host;
    let frame = run.frame;
    let wait_mask = if super::untracked_buffers() {
        super::exec::FENCE_ACCEL | super::exec::FENCE_COMPUTE
    } else {
        super::exec::FENCE_ACCEL
    };
    let wait_fences = run.take_pending_fences(wait_mask);
    let blit_wait_fences = if super::untracked_buffers() {
        run.take_pending_fences(super::exec::FENCE_BLIT)
    } else {
        Vec::new()
    };
    let accel_out = super::untracked_buffers()
        .then(|| run.ensure_engine_fence(super::exec::ENG_ACCEL))
        .flatten();
    let blit_out = super::untracked_buffers()
        .then(|| run.ensure_engine_fence(super::exec::ENG_BLIT))
        .flatten();
    let mut views = std::mem::take(&mut run.views);
    let mut scratch = std::mem::take(&mut run.scratch);
    if let Some(commands) = run.commands_raw().cloned() {
        let built = super::gputime::lend_for_accel(&mut run.samples, &host.device, || {
            encode_blas_batch_on_fenced(
                host,
                &commands,
                &mut views,
                &mut scratch,
                builds,
                frame,
                &wait_fences,
                &blit_wait_fences,
                accel_out.as_deref(),
                blit_out.as_deref(),
            )
        });
        match built {
            Some((sig_accel, sig_blit)) => {
                if sig_accel {
                    run.fence_pending[super::exec::ENG_ACCEL] = super::exec::FENCE_ALL;
                }
                if sig_blit {
                    run.fence_pending[super::exec::ENG_BLIT] = super::exec::FENCE_ALL;
                }
            }
            None => {
                report::BUILD_FAILED.fetch_add(builds.len() as u64, Ordering::Relaxed);
            }
        }
    } else {
        report::BUILD_FAILED.fetch_add(builds.len() as u64, Ordering::Relaxed);
    }
    report::line(frame);
    run.views = views;
    run.scratch = scratch;
    run.gpu_writes_pending = true;
}

pub(super) fn encode_build(run: &mut super::exec::Run<'_>, build: &RtBuild) {
    run.end_pass();
    compact::drain(run);
    let host = run.host;
    let frame = run.frame;
    let wait_mask = if super::untracked_buffers() {
        super::exec::FENCE_ACCEL | super::exec::FENCE_COMPUTE
    } else {
        super::exec::FENCE_ACCEL
    };
    let wait_fences = run.take_pending_fences(wait_mask);
    let blit_wait_fences = if super::untracked_buffers() {
        run.take_pending_fences(super::exec::FENCE_BLIT)
    } else {
        Vec::new()
    };
    let accel_out = super::untracked_buffers()
        .then(|| run.ensure_engine_fence(super::exec::ENG_ACCEL))
        .flatten();
    let blit_out = super::untracked_buffers()
        .then(|| run.ensure_engine_fence(super::exec::ENG_BLIT))
        .flatten();
    let mut views = std::mem::take(&mut run.views);
    let mut scratch = std::mem::take(&mut run.scratch);
    if let Some(commands) = run.commands_raw().cloned() {
        let built = super::gputime::lend_for_accel(&mut run.samples, &host.device, || {
            if build.kind == 0 {
                encode_tlas_build(
                    host,
                    &commands,
                    &mut views,
                    &mut scratch,
                    build,
                    frame,
                    &wait_fences,
                    &blit_wait_fences,
                    accel_out.as_deref(),
                    blit_out.as_deref(),
                )
            } else {
                encode_blas_batch_on_fenced(
                    host,
                    &commands,
                    &mut views,
                    &mut scratch,
                    &[build],
                    frame,
                    &wait_fences,
                    &blit_wait_fences,
                    accel_out.as_deref(),
                    blit_out.as_deref(),
                )
            }
        });
        match built {
            Some((sig_accel, sig_blit)) => {
                if sig_accel {
                    run.fence_pending[super::exec::ENG_ACCEL] = super::exec::FENCE_ALL;
                }
                if sig_blit {
                    run.fence_pending[super::exec::ENG_BLIT] = super::exec::FENCE_ALL;
                }
            }
            None => {
                report::BUILD_FAILED.fetch_add(1, Ordering::Relaxed);
            }
        }
    } else {
        report::BUILD_FAILED.fetch_add(1, Ordering::Relaxed);
    }
    report::line(frame);
    run.views = views;
    run.scratch = scratch;
    run.gpu_writes_pending = true;
}

pub(super) fn encode_copy(run: &mut super::exec::Run<'_>, dst: u64, src: u64, mode: u32) {
    run.end_pass();
    compact::drain(run);
    let mut replaced: Option<RetiredRt> = None;
    let mut compact_now: Option<(Arc<RtBlasEntry>, u64)> = None;
    let copied = {
        let mut st = scenes().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.blas.get(&src).cloned() {
            let cloned = Arc::new(RtBlasEntry {
                va: dst,
                byte_span: entry.byte_span,
                accel: entry.accel.clone(),
                allow_update: entry.allow_update,
                geom_topo: entry.geom_topo.clone(),
                built_frame: run.frame,
                last_tlas_frame: AtomicU64::new(u64::from(run.frame)),
            });
            compact_now = compact::on_copy(mode, src, &entry, dst, &cloned, run.frame)
                .map(|bytes| (cloned.clone(), bytes));
            replaced = st.blas.insert(dst, cloned).map(RetiredRt::Blas);
            Some(false)
        } else if let Some(entry) = st.tlas.get(&src).cloned() {
            let blas_ptrs = RtTlasEntry::make_blas_ptrs(&entry.referenced_blases);
            let cloned = Arc::new(RtTlasEntry {
                va: dst,
                byte_span: entry.byte_span,
                accel: entry.accel.clone(),
                referenced_blases: entry.referenced_blases.clone(),
                referenced_blas_vas: entry.referenced_blas_vas.clone(),
                blas_ptrs,
                instance_meta: entry.instance_meta.clone(),
                instance_count: entry.instance_count,
                built_frame: run.frame,
            });
            replaced = st.tlas.insert(dst, cloned).map(RetiredRt::Tlas);
            Some(true)
        } else {
            None
        }
    };
    if let Some(old) = replaced {
        bury_rt(vec![old], u64::from(run.frame));
    }
    if let Some((home, bytes)) = compact_now {
        compact::encode_compactions(run, vec![(dst, home, bytes)]);
    }
    if let Some(is_tlas) = copied {
        STAT_BLAS_COPIES.fetch_add(1, Ordering::Relaxed);
        let host = run.host;
        let blit_wait = if super::untracked_buffers() {
            run.take_pending_fences(super::exec::FENCE_BLIT)
        } else {
            Vec::new()
        };
        let blit_out = super::untracked_buffers()
            .then(|| run.ensure_engine_fence(super::exec::ENG_BLIT))
            .flatten();
        let mut views = std::mem::take(&mut run.views);
        let mut scratch = std::mem::take(&mut run.scratch);
        let mut sig_blit = false;
        if let Some(commands) = run.commands_raw().cloned() {
            let stub = stub_header_bytes(is_tlas);
            sig_blit = stage_writes_batch_fenced(
                host,
                &commands,
                &mut views,
                &mut scratch,
                &[(dst, stub, STUB_HEADER_BYTES)],
                &blit_wait,
                blit_out.as_deref(),
            );
        }
        if sig_blit {
            run.fence_pending[super::exec::ENG_BLIT] = super::exec::FENCE_ALL;
        }
        run.views = views;
        run.scratch = scratch;
        run.gpu_writes_pending = true;
    } else {
        add(&C.unsupported, 0);
    }
}

// ---------------------------------------------------------------------------
// What a run says about the native structures (`[xhost] rt-metal` lines) and
// pictures of them from above (`XH_GPU_RT_MAP=<frames between pictures>`).
// Nothing here can fail a build or the host: every path that cannot do its
// work returns.
// ---------------------------------------------------------------------------

pub(crate) mod report {
    use super::*;

    pub(crate) static BUILD_FAILED: AtomicU64 = AtomicU64::new(0);
    static GEOMETRIES: AtomicU64 = AtomicU64::new(0);
    static SKIPPED_AABBS: AtomicU64 = AtomicU64::new(0);
    static SKIPPED_EMPTY: AtomicU64 = AtomicU64::new(0);
    static SKIPPED_NO_MEMORY: AtomicU64 = AtomicU64::new(0);
    static RESOLVED: AtomicU64 = AtomicU64::new(0);
    static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
    static NULL: AtomicU64 = AtomicU64::new(0);
    static NEXT_LINE: AtomicU64 = AtomicU64::new(0);

    /// (vertex format, stride word, index format, has a transform) -> (geometries, triangles).
    static FORMATS: Mutex<BTreeMap<(u32, u32, u32, bool), (u64, u64)>> =
        Mutex::new(BTreeMap::new());
    /// Top level address -> (builds, instances at the last build: with a bottom level, naming one
    /// the host has not built, naming none).
    static TOPS: Mutex<BTreeMap<u64, (u64, u64, u64, u64)>> = Mutex::new(BTreeMap::new());

    pub(super) fn geometry(g: &RtGeometrySpec, triangles: Option<usize>) {
        match triangles {
            Some(n) => {
                GEOMETRIES.fetch_add(1, Ordering::Relaxed);
                let mut f = FORMATS.lock().unwrap_or_else(|e| e.into_inner());
                let e = f
                    .entry((
                        g.vertex_format,
                        g.vertex_stride,
                        g.index_format,
                        g.transform_va != 0,
                    ))
                    .or_default();
                e.0 += 1;
                e.1 += n as u64;
            }
            None if g.kind != 0 => drop(SKIPPED_AABBS.fetch_add(1, Ordering::Relaxed)),
            None if g.vertex_count == 0
                || g.vertex_va == 0
                || (g.index_count < 3 && g.vertex_count < 3) =>
            {
                let _ = SKIPPED_EMPTY.fetch_add(1, Ordering::Relaxed);
            }
            None => drop(SKIPPED_NO_MEMORY.fetch_add(1, Ordering::Relaxed)),
        }
    }

    /// What could not be wrapped for a geometry: by kind, how often, and the first address and
    /// length of each kind (for the line).
    static NO_MEMORY: Mutex<BTreeMap<&'static str, (u64, u64, usize)>> =
        Mutex::new(BTreeMap::new());

    static COPIED: AtomicU64 = AtomicU64::new(0);

    /// A geometry's memory Metal would not wrap, copied for the build.
    pub(super) fn copied() {
        COPIED.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn no_memory<T>(what: &'static str, va: u64, len: usize) -> Option<T> {
        let mut m = NO_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry(what).or_insert((0, va, len));
        e.0 += 1;
        None
    }

    pub(super) fn top_level(va: u64, resolved: u64, unresolved: u64, null: u64) {
        RESOLVED.fetch_add(resolved, Ordering::Relaxed);
        UNRESOLVED.fetch_add(unresolved, Ordering::Relaxed);
        NULL.fetch_add(null, Ordering::Relaxed);
        let mut t = TOPS.lock().unwrap_or_else(|e| e.into_inner());
        let e = t.entry(va).or_default();
        *e = (e.0 + 1, resolved, unresolved, null);
    }

    fn every() -> u64 {
        static N: OnceLock<u64> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("XH_GPU_RT_LOG")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(300)
        })
    }

    /// One line every `XH_GPU_RT_LOG` frames (300; 0: none): totals since the start.
    pub(super) fn line(frame: u32) {
        let every = every();
        if every == 0 {
            return;
        }
        let frame = u64::from(frame);
        let next = NEXT_LINE.load(Ordering::Relaxed);
        if frame < next
            || NEXT_LINE
                .compare_exchange(next, frame + every, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        // (Live triangles, and of them those whose index list is kept for a refit: what the
        // per-triangle normals and the kept lists cost, 12 bytes each.)
        let (live_blas, live_tlas, live_triangles, kept_index_triangles) = {
            let st = scenes().lock().unwrap_or_else(|e| e.into_inner());
            let mut triangles = 0u64;
            let mut kept = 0u64;
            for g in st.blas.values().flat_map(|b| b.geom_topo.iter()) {
                triangles += g.tri_count as u64;
                if g.index_buf.is_some() {
                    kept += g.tri_count as u64;
                }
            }
            (st.blas.len(), st.tlas.len(), triangles, kept)
        };
        let formats = {
            let f = FORMATS.lock().unwrap_or_else(|e| e.into_inner());
            f.iter()
                .map(|(&(v, s, i, x), &(n, t))| {
                    format!("v{v}/s{:#x}/i{i}{}:{n}({t})", s, if x { "/x" } else { "" })
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let tops = {
            let t = TOPS.lock().unwrap_or_else(|e| e.into_inner());
            t.iter()
                .map(|(va, &(b, r, u, n))| {
                    format!("{va:#x}:builds={b},last={r}+{u}unbuilt+{n}null")
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let unwrapped = {
            let m = NO_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            m.iter()
                .map(|(what, &(n, va, len))| format!("{what}:{n} (first {va:#x}+{len:#x})"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let pool_mb = (private_pool().live_bytes() + shared_pool().live_bytes()) >> 20;
        eprintln!(
            "[xhost] rt-metal f={frame}: blas builds={} refits={} copies={} failed={} live={live_blas} evicted={} lru_evicted={} pool_mb={pool_mb} live_triangles={live_triangles} index_lists_kept_for={kept_index_triangles}; geometries ok={} skipped aabb={} empty={} no_memory={} [{unwrapped}] inputs_copied={}; tlas builds={} live={live_tlas}; instances with_blas={} unbuilt={} null={}; formats [{formats}]; tops [{tops}]; tracers [{}]; checkerboard shadows [{}]; reflection shadows [{}]; screen probes [{}]; distant shadows 32 [{}]; collision [{}]; distant shadows leak plug [{}]; distant shadows upsample [{}]; distant shadows leak plug upsample [{}]; vbuffer [{}]; gather irradiance [{}]; gather primary [{}]{}",
            l(&STAT_BLAS_BUILDS),
            l(&STAT_BLAS_REFITS),
            l(&STAT_BLAS_COPIES),
            l(&BUILD_FAILED),
            l(&STAT_EVICTIONS),
            l(&STAT_LRU_EVICTIONS),
            l(&GEOMETRIES),
            l(&SKIPPED_AABBS),
            l(&SKIPPED_EMPTY),
            l(&SKIPPED_NO_MEMORY),
            l(&COPIED),
            l(&STAT_TLAS_BUILDS),
            l(&RESOLVED),
            l(&UNRESOLVED),
            l(&NULL),
            super::super::rt_tracers::tally_line(),
            super::super::rt_shadow_rays::stats_line(),
            super::super::rt_reflection_shadows::stats_line(),
            super::super::rt_screen_probes::stats_line(),
            super::super::rt_distant_shadow_32::stats_line(),
            super::super::rt_collision::stats_line(),
            super::super::rt_distant_shadow_leak_plug::stats_line(),
            super::super::rt_distant_shadow_upsample::stats_line(),
            super::super::rt_distant_shadow_leak_plug_upsample::stats_line(),
            super::super::rt_vbuffer::stats_line(),
            super::super::rt_gather_vbuffer::stats_line(false),
            super::super::rt_gather_vbuffer::stats_line(true),
            super::compact::line(frame),
        );
    }

    // ---- pictures of a top level from above ----

    const MAP_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct MapArgs {
    float cx; float cy; float half_extent; float z_start;
    float t_max; float shade_range; uint width; uint height;
};

// Rays straight down (-Z) over a square of the world; a hit is shaded by its distance and
// tinted by its instance, a miss is dark blue. BGRA bytes.
kernel void rt_scene_map(
    instance_acceleration_structure scene [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant MapArgs &a [[buffer(2)]],
    uint2 p [[thread_position_in_grid]])
{
    if (p.x >= a.width || p.y >= a.height) return;
    float u = (float(p.x) + 0.5f) / float(a.width) * 2.0f - 1.0f;
    float v = 1.0f - (float(p.y) + 0.5f) / float(a.height) * 2.0f;
    float3 o = float3(a.cx + u * a.half_extent, a.cy + v * a.half_extent, a.z_start);
    intersector<triangle_data, instancing> inter;
    inter.force_opacity(forced_opacity::opaque);
    auto hit = inter.intersect(ray(o, float3(0.0f, 0.0f, -1.0f), 0.0f, a.t_max), scene, 0xffu);
    uint c = 0xff301008u;
    if (hit.type == intersection_type::triangle) {
        float d = clamp(1.0f - hit.distance / a.shade_range, 0.10f, 1.0f);
        uint h = (hit.instance_id + 1u) * 2654435761u;
        float3 tint = 0.55f + 0.45f * float3(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u)) / 255.0f;
        float3 col = clamp(d * tint, 0.0f, 1.0f) * 255.0f;
        c = 0xff000000u | (uint(col.x) << 16) | (uint(col.y) << 8) | uint(col.z);
    }
    out[p.y * a.width + p.x] = c;
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MapArgs {
        cx: f32,
        cy: f32,
        half_extent: f32,
        z_start: f32,
        t_max: f32,
        shade_range: f32,
        width: u32,
        height: u32,
    }

    struct MapPipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);
    unsafe impl Send for MapPipeline {}
    unsafe impl Sync for MapPipeline {}

    fn map_pipeline(host: &Host) -> Option<&'static MapPipeline> {
        static CACHE: OnceLock<Option<MapPipeline>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                let opts = MTLCompileOptions::new();
                opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
                let lib: Retained<ProtocolObject<dyn MTLLibrary>> = host
                    .device
                    .newLibraryWithSource_options_error(&NSString::from_str(MAP_MSL), Some(&opts))
                    .ok()?;
                let func = lib.newFunctionWithName(&NSString::from_str("rt_scene_map"))?;
                host.device
                    .newComputePipelineStateWithFunction_error(&func)
                    .ok()
                    .map(MapPipeline)
            })
            .as_ref()
    }

    /// `XH_GPU_RT_MAP=<n>`: every n frames each top level is pictured (0 or unset: never).
    fn map_every() -> u32 {
        static N: OnceLock<u32> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("XH_GPU_RT_MAP")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0)
        })
    }

    const MAP_SIDE: usize = 512;

    struct Pending {
        frame: u32,
        path: std::path::PathBuf,
        pixels: Buffer,
    }

    static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    static LAST_MAP: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

    fn median(v: &mut [f32]) -> f32 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    /// Three pictures of the top level just built, encoded behind its build: a wide one, a near
    /// one, and a near one that starts two metres above the middle instance (under the roofs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scene_map(
        host: &Host,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        scratch: &mut Vec<Buffer>,
        accel: &Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
        blases: &[Shared<ProtocolObject<dyn MTLAccelerationStructure>>],
        centres: &[[f32; 3]],
        va: u64,
        frame: u32,
    ) {
        let every = map_every();
        if every == 0 || centres.len() < 4 {
            return;
        }
        let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT").map(std::path::PathBuf::from) else {
            return;
        };
        {
            let mut last = LAST_MAP.lock().unwrap_or_else(|e| e.into_inner());
            match last.get(&va) {
                Some(&f) if frame < f.saturating_add(every) => return,
                _ => drop(last.insert(va, frame)),
            }
        }
        let Some(pipe) = map_pipeline(host) else {
            return;
        };
        let finite: Vec<[f32; 3]> = centres
            .iter()
            .copied()
            .filter(|c| c.iter().all(|f| f.is_finite()))
            .collect();
        if finite.len() < 4 {
            return;
        }
        let mut axis = |k: usize| -> (f32, f32, f32) {
            let mut v: Vec<f32> = finite.iter().map(|c| c[k]).collect();
            let m = median(&mut v);
            (m, v[v.len() / 20], v[v.len() - 1 - v.len() / 20])
        };
        let (cx, x0, x1) = axis(0);
        let (cy, y0, y1) = axis(1);
        let (cz, _, z1) = axis(2);
        let wide = ((x1 - x0).max(y1 - y0) * 0.55).clamp(60.0, 3000.0);
        let views = [
            ("wide", wide, z1.max(cz) + 400.0, 4000.0f32, 600.0f32),
            ("near", 40.0, cz + 80.0, 400.0, 120.0),
            ("slice", 12.0, cz + 2.0, 60.0, 8.0),
        ];
        for (name, half_extent, z_start, t_max, shade_range) in views {
            let args = MapArgs {
                cx,
                cy,
                half_extent,
                z_start,
                t_max,
                shade_range,
                width: MAP_SIDE as u32,
                height: MAP_SIDE as u32,
            };
            let Some(pixels) = encode_map(host, commands, pipe, accel, blases, args) else {
                return;
            };
            scratch.push(pixels.clone());
            eprintln!(
                "[xhost] rt-metal map f={frame} top {va:#x} {name}: centre ({cx:.1}, {cy:.1}) half {half_extent:.1} from z {z_start:.1}; {} instances, x {x0:.1}..{x1:.1} y {y0:.1}..{y1:.1} z median {cz:.1}",
                finite.len()
            );
            PENDING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Pending {
                    frame,
                    path: dir.join(format!("rtmap-{frame:06}-{va:x}-{name}.bmp")),
                    pixels,
                });
        }
    }

    /// One picture's dispatch; its pixels (BGRA, `MAP_SIDE` square) are there when `commands` is done.
    fn encode_map(
        host: &Host,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        pipe: &MapPipeline,
        accel: &Shared<ProtocolObject<dyn MTLAccelerationStructure>>,
        blases: &[Shared<ProtocolObject<dyn MTLAccelerationStructure>>],
        args: MapArgs,
    ) -> Option<Buffer> {
        let pixels = Shared(host.device.newBufferWithLength_options(
            MAP_SIDE * MAP_SIDE * 4,
            MTLResourceOptions::StorageModeShared,
        )?);
        let enc = commands.computeCommandEncoder()?;
        enc.setComputePipelineState(&pipe.0);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&**accel), 0);
            enc.setBuffer_offset_atIndex(Some(&pixels), 0, 1);
            enc.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of::<MapArgs>(), 2);
        }
        for b in blases {
            enc.useResource_usage(
                ProtocolObject::from_ref(&**b),
                objc2_metal::MTLResourceUsage::Read,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: MAP_SIDE,
                height: MAP_SIDE,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        );
        enc.endEncoding();
        Some(pixels)
    }

    /// Writes the pictures whose command buffers are long done (30 frames).
    pub(super) fn flush_maps(frame: u32) {
        let due: Vec<Pending> = {
            let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !p.iter().any(|m| frame >= m.frame.saturating_add(30)) {
                return;
            }
            let (due, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut *p)
                .into_iter()
                .partition(|m| frame >= m.frame.saturating_add(30));
            *p = keep;
            due
        };
        for m in due {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    m.pixels.contents().as_ptr().cast::<u8>(),
                    MAP_SIDE * MAP_SIDE * 4,
                )
            };
            let _ = std::fs::write(
                &m.path,
                super::super::present::bmp(bytes, MAP_SIDE as u32, MAP_SIDE as u32),
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use objc2_metal::MTLCommandQueue;

        /// The picture judges the case it is for: a 2 m square floor at z = 1 instanced at
        /// (0, 0) only is lit in the middle of the picture and dark 10 m away.
        #[test]
        fn rt_scene_map_shows_a_floor_where_it_is_and_nothing_beside_it() {
            let Some(host) = crate::metal::test_host() else {
                return;
            };
            let pipe = map_pipeline(host).expect("the map kernel compiles");
            let verts: [[f32; 3]; 4] = [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ];
            let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
            let mut blas_mem = vec![0u8; 65536];
            let mut tlas_mem = vec![0u8; 65536];
            let (blas_va, tlas_va) = (blas_mem.as_mut_ptr() as u64, tlas_mem.as_mut_ptr() as u64);
            let blas = RtBuild {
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
            for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
                .iter()
                .enumerate()
            {
                inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            inst[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
            inst[56..64].copy_from_slice(&blas_va.to_le_bytes());
            let tlas = RtBuild {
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
            let mut views = Views::default();
            let mut scratch = Vec::new();
            assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &blas, 1).is_some());
            assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &tlas, 1).is_some());
            let entry = get_tlas(tlas_va).unwrap();
            let args = MapArgs {
                cx: 0.0,
                cy: 0.0,
                half_extent: 12.0,
                z_start: 3.0,
                t_max: 60.0,
                shade_range: 8.0,
                width: MAP_SIDE as u32,
                height: MAP_SIDE as u32,
            };
            let pixels = encode_map(
                host,
                &cmd,
                pipe,
                &entry.accel,
                &entry.referenced_blases,
                args,
            )
            .unwrap();
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
            let px = unsafe {
                std::slice::from_raw_parts(
                    pixels.contents().as_ptr().cast::<u32>(),
                    MAP_SIDE * MAP_SIDE,
                )
            };
            let at = |x: f32, y: f32| {
                let col = ((x / 12.0 + 1.0) * 0.5 * MAP_SIDE as f32) as usize;
                let row = ((1.0 - y / 12.0) * 0.5 * MAP_SIDE as f32) as usize;
                px[row * MAP_SIDE + col]
            };
            assert_ne!(
                at(0.0, 0.0),
                0xff30_1008,
                "the floor under the middle is not in the picture"
            );
            assert_ne!(
                at(0.8, -0.8),
                0xff30_1008,
                "the floor's corner is not in the picture"
            );
            assert_eq!(at(10.0, 0.0), 0xff30_1008, "something where nothing is");
            assert_eq!(at(0.0, -5.0), 0xff30_1008, "something where nothing is");
            mapping_replaced(tlas_va as usize, 64);
            mapping_replaced(blas_va as usize, 64);
        }
    }
}

// ---------------------------------------------------------------------------
// Offline Real-Metal Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use objc2_metal::{MTLCommandQueue, MTLComputeCommandEncoder};

    /// Helper: quantize `(x, y, z)` into Xbox 8-byte `format 16` vertex + 32-byte header.
    pub(crate) fn pack_quantized_mesh(verts: &[[f32; 3]], swizzle: u32) -> Vec<u8> {
        // Compute unswizzled raw coordinates `(rx, ry, rz)` such that applying `swizzle`
        // recovers `(x, y, z)`:
        // swizzle == 0 -> out=(rz, ry, rx) => raw=(z, y, x)
        // swizzle == 1 -> out=(ry, rz, rx) => raw=(z, x, y)
        // swizzle == 2 -> out=(rx, ry, rz) => raw=(x, y, z)
        let raw: Vec<[f32; 3]> = verts
            .iter()
            .map(|&[x, y, z]| match swizzle {
                0 => [z, y, x],
                1 => [z, x, y],
                _ => [x, y, z],
            })
            .collect();
        let mut min_c = [f32::INFINITY; 3];
        let mut max_c = [f32::NEG_INFINITY; 3];
        for p in &raw {
            for k in 0..3 {
                min_c[k] = min_c[k].min(p[k]);
                max_c[k] = max_c[k].max(p[k]);
            }
        }
        let scale = [
            (max_c[0] - min_c[0]).max(1e-5) / ((1u32 << 24) - 1) as f32,
            (max_c[1] - min_c[1]).max(1e-5) / ((1u32 << 24) - 1) as f32,
            (max_c[2] - min_c[2]).max(1e-5) / ((1u32 << 16) - 1) as f32,
        ];
        let mut buf = vec![0u8; 32 + raw.len() * 8];
        for k in 0..3 {
            buf[k * 4..(k + 1) * 4].copy_from_slice(&min_c[k].to_le_bytes());
            buf[16 + k * 4..20 + k * 4].copy_from_slice(&scale[k].to_le_bytes());
        }
        buf[12..16].copy_from_slice(&swizzle.to_le_bytes());
        for (i, p) in raw.iter().enumerate() {
            let xq = (((p[0] - min_c[0]) / scale[0]).round() as u32).min(0xff_ffff);
            let yq = (((p[1] - min_c[1]) / scale[1]).round() as u32).min(0xff_ffff);
            let zq = (((p[2] - min_c[2]) / scale[2]).round() as u32).min(0xffff);
            let w0 = (xq << 8) | (yq & 0xff);
            let w1 = (zq << 16) | (yq >> 8);
            let off = 32 + i * 8;
            buf[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
        }
        buf
    }

    /// A cluster list that ends where mapped memory ends: its length is what its triangles
    /// reach (here 3 entries: 12 + 16 + 4 + 6 = 38 bytes), not an estimate past the end.
    #[test]
    fn rt_accel_cluster_list_length_is_exact_at_the_end_of_memory() {
        let page = 16384usize;
        // SAFETY: two fresh pages, the second made unreadable; unmapped below.
        unsafe {
            let base = libc::mmap(
                std::ptr::null_mut(),
                2 * page,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED);
            assert_eq!(
                libc::mprotect(base.cast::<u8>().add(page).cast(), page, libc::PROT_NONE),
                0
            );
            let len = 12 + 16 + 4 + 6;
            let at = base.cast::<u8>().add(page - len);
            let list = std::slice::from_raw_parts_mut(at, len);
            list[0..4].copy_from_slice(&1u32.to_le_bytes()); // one cluster
            list[4..8].copy_from_slice(&1u32.to_le_bytes()); // one triangle
            // (cluster record at 12: base entry 0) the triangle: cluster 0, places 0, 2, 1
            list[28..32].copy_from_slice(&((1u32 << 14) | (2 << 7)).to_le_bytes());
            for (i, v) in [0u16, 1, 2].iter().enumerate() {
                list[32 + 2 * i..34 + 2 * i].copy_from_slice(&v.to_le_bytes());
            }
            assert_eq!(cluster_index_bytes(at as u64), Some((1, len)));
            // The whole of it can be read; one byte more cannot.
            let mut all = vec![0u8; len];
            assert!(read_bytes(at as u64, &mut all));
            let mut more = vec![0u8; len + 1];
            assert!(!read_bytes(at as u64, &mut more));
            libc::munmap(base, 2 * page);
        }
    }

    #[test]
    fn rt_accel_builds_all_formats_refits_copies_and_evicts() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };

        // Page-backed buffers aligned for Views::of
        let mut blas_mem1 = vec![0u8; 65536];
        let mut blas_mem2 = vec![0u8; 65536];
        let mut blas_copy_mem = vec![0u8; 65536];
        let mut post_mem = vec![0u8; 4096];
        let mut tlas_mem = vec![0u8; 65536];

        let blas1_va = blas_mem1.as_mut_ptr() as u64;
        let blas2_va = blas_mem2.as_mut_ptr() as u64;
        let blas_copy_va = blas_copy_mem.as_mut_ptr() as u64;
        let post_va = post_mem.as_mut_ptr() as u64;
        let tlas_va = tlas_mem.as_mut_ptr() as u64;

        // Mesh 1A: quantized stride 8, swizzle=0, U16 unaligned (index_va & 3 == 2), CW viewed looking +Z
        let q0_verts = [[0.0f32, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]];
        let q0_buf = pack_quantized_mesh(&q0_verts, 0);
        let q0_vtx_va = (q0_buf.as_ptr() as u64) + 32;
        let mut u16_unaligned_buf = [0u16; 4]; // index_va at +2 bytes!
        u16_unaligned_buf[1] = 0;
        u16_unaligned_buf[2] = 2;
        u16_unaligned_buf[3] = 1;
        let u16_va = (u16_unaligned_buf.as_ptr() as u64) + 2;

        // Mesh 1B: quantized swizzle=1 & format 53 cluster list + Transform3x4 (+10 on X), CW looking +Z
        let q1_verts = [[0.0f32, 0.0, 4.0], [2.0, 0.0, 4.0], [0.0, 2.0, 4.0]];
        let q1_buf = pack_quantized_mesh(&q1_verts, 1);
        let q1_vtx_va = (q1_buf.as_ptr() as u64) + 32;
        let mut fmt53_buf = vec![0u8; 12 + 16 + 4 + 6];
        fmt53_buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // cluster_count = 1
        fmt53_buf[4..8].copy_from_slice(&1u32.to_le_bytes()); // prim_count = 1
        // cluster 0 header @12..28: base_vtx = 0
        let prim_dw: u32 = (0 << 21) | (1 << 14) | (2 << 7) | 0;
        fmt53_buf[28..32].copy_from_slice(&prim_dw.to_le_bytes());
        fmt53_buf[32..34].copy_from_slice(&0u16.to_le_bytes());
        fmt53_buf[34..36].copy_from_slice(&1u16.to_le_bytes());
        fmt53_buf[36..38].copy_from_slice(&2u16.to_le_bytes());
        let xform_1b: [f32; 12] = [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

        // Mesh 2: updateable float3 with U32 indices (CW viewed looking +Z: [0, 2, 1];
        // vertex_stride & 0x8000 does not swap non-cluster index formats, verified below).
        let mut m2_verts: [[f32; 3]; 3] = [[0.0, 0.0, 5.0], [2.0, 0.0, 5.0], [0.0, 2.0, 5.0]];
        let m2_idx: [u32; 3] = [0, 2, 1];

        let build1 = RtBuild {
            dest_va: blas1_va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 2,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![
                RtGeometrySpec {
                    kind: 0,
                    flags: 1,
                    transform_va: 0,
                    index_format: 57,
                    vertex_format: 16,
                    index_count: 3,
                    vertex_count: 3,
                    index_va: u16_va,
                    vertex_va: q0_vtx_va,
                    vertex_stride: 8,
                },
                RtGeometrySpec {
                    kind: 0,
                    flags: 1,
                    transform_va: xform_1b.as_ptr() as u64,
                    index_format: 53,
                    vertex_format: 16,
                    index_count: 3,
                    vertex_count: 3,
                    index_va: fmt53_buf.as_ptr() as u64,
                    vertex_va: q1_vtx_va,
                    vertex_stride: 8,
                },
            ],
            postbuild: vec![RtPostbuild {
                dest_va: post_va,
                info_type: 0,
            }],
        };

        let build2 = RtBuild {
            dest_va: blas2_va,
            source_va: 0,
            kind: 1,
            flags: 0x01, // ALLOW_UPDATE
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
                index_count: 3,
                vertex_count: 3,
                index_va: m2_idx.as_ptr() as u64,
                vertex_va: m2_verts.as_ptr() as u64,
                vertex_stride: 12 | 0x8000, // winding swap!
            }],
            postbuild: Vec::new(),
        };

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &build1, 1).is_some());
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &build2, 1).is_some());
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);

        // Verify postbuild size write & stub header write
        assert_eq!(u64::from_le_bytes(post_mem[0..8].try_into().unwrap()), 256);
        assert_eq!(
            u32::from_le_bytes(blas_mem1[0..4].try_into().unwrap()),
            0x8000_0006
        );
        assert_eq!(
            u32::from_le_bytes(blas_mem1[48..52].try_into().unwrap()),
            0xffff_ffff
        );

        // Copy blas1 -> blas_copy, refit blas2 with shifted Z=3.0, and build TLAS!
        m2_verts = [[0.0, 0.0, 3.0], [2.0, 0.0, 3.0], [0.0, 2.0, 3.0]];
        let refit2 = RtBuild {
            flags: 0x20,
            source_va: blas2_va,
            ..build2.clone()
        };

        // 2 instances: inst 0 = identity over blas_copy (mask 0x01), inst 1 = shifted -10 on X over refitted blas2 (mask 0x80, CULL_DISABLE)
        let mut inst_buf = [0u8; 128];
        let write_inst = |dst: &mut [u8], m: [f32; 12], id_mask: u32, sbt_flags: u32, va: u64| {
            for (i, f) in m.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            dst[48..52].copy_from_slice(&id_mask.to_le_bytes());
            dst[52..56].copy_from_slice(&sbt_flags.to_le_bytes());
            dst[56..64].copy_from_slice(&va.to_le_bytes());
        };
        write_inst(
            &mut inst_buf[0..64],
            [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
            0x0100_0007,
            0x0400_0000,
            blas_copy_va,
        );
        write_inst(
            &mut inst_buf[64..128],
            [1., 0., 0., -10., 0., 1., 0., 0., 0., 0., 1., 0.],
            0x8000_0009,
            0x0500_0000,
            blas2_va,
        );

        // Manually insert copied BLAS into registry just like encode_copy does.
        {
            let mut st = scenes().lock().unwrap();
            let b1 = st.blas.get(&blas1_va).unwrap().clone();
            st.blas.insert(
                blas_copy_va,
                Arc::new(RtBlasEntry {
                    va: blas_copy_va,
                    byte_span: b1.byte_span,
                    accel: b1.accel.clone(),
                    allow_update: false,
                    geom_topo: Vec::new(),
                    built_frame: 2,
                    last_tlas_frame: AtomicU64::new(2),
                }),
            );
        }

        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 2,
            descs_layout: 0,
            instance_descs_va: inst_buf.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let cmd2 = host.queue.commandBuffer().unwrap();
        let mut views2 = Views::default();
        let mut scratch2 = Vec::new();
        assert!(encode_build_on(host, &cmd2, &mut views2, &mut scratch2, &refit2, 2).is_some());
        assert!(encode_build_on(host, &cmd2, &mut views2, &mut scratch2, &tlas_build, 2).is_some());

        // Trace 4 test rays in Metal compute to verify geometry + refit + transforms + masks + cull!
        let trace_src = r#"
        #include <metal_stdlib>
        #include <metal_raytracing>
        using namespace metal;
        using namespace metal::raytracing;
        kernel void verify_rays(
            instance_acceleration_structure scene [[buffer(0)]],
            device float *out [[buffer(1)]],
            device packed_float3 *normals [[buffer(2)]],
            uint tid [[thread_position_in_grid]])
        {
            ray r;
            if (tid == 0) { r = ray(float3(0.25f, 0.25f, 0.0f), float3(0, 0, 1), 0.0f, 100.0f); } // hits q0 @ z=2
            else if (tid == 1) { r = ray(float3(10.25f, 0.25f, 0.0f), float3(0, 0, 1), 0.0f, 100.0f); } // hits q1 @ z=4
            else if (tid == 2) { r = ray(float3(-9.75f, 0.25f, 0.0f), float3(0, 0, 1), 0.0f, 100.0f); } // hits refitted & swapped m2 @ z=3 (mask 0x80, CULL_DISABLE)
            else { r = ray(float3(0.25f, 0.25f, 10.0f), float3(0, 0, -1), 0.0f, 100.0f); } // back-face of q0 -> culled! (miss)
            intersector<triangle_data, instancing> inter;
            inter.set_triangle_cull_mode(triangle_cull_mode::back);
            auto hit = inter.intersect(r, scene, 0xffu);
            out[tid] = (hit.type == intersection_type::triangle) ? hit.distance : -1.0f;
            // The same ray as a query, for the per-primitive data of what it hits.
            intersection_params params;
            params.set_triangle_cull_mode(triangle_cull_mode::back);
            params.force_opacity(forced_opacity::opaque);
            intersection_query<instancing, triangle_data> q;
            q.reset(r, scene, 0xffu, params);
            q.next();
            float3 n = float3(9.0f);
            if (q.get_committed_intersection_type() == intersection_type::triangle) {
                n = float3(*(const device packed_float3 *)q.get_committed_primitive_data());
            }
            normals[tid] = packed_float3(n);
        }
        "#;
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(trace_src), Some(&opts))
            .unwrap();
        let func = lib
            .newFunctionWithName(&NSString::from_str("verify_rays"))
            .unwrap();
        let pso = host
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .unwrap();
        let tlas = get_tlas(tlas_va).unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let normals_buf = host
            .device
            .newBufferWithLength_options(48, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let enc = cmd2.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), 0);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&normals_buf), 0, 2);
        }
        for blas in &tlas.referenced_blases {
            enc.useResource_usage(
                ProtocolObject::from_ref(&**blas),
                objc2_metal::MTLResourceUsage::Read,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 4,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 4,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cmd2.commit();
        cmd2.waitUntilCompleted();
        assert_eq!(
            cmd2.status(),
            objc2_metal::MTLCommandBufferStatus::Completed
        );

        let res =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr().cast::<f32>(), 4) };
        assert!((res[0] - 2.0).abs() < 1e-3, "q0 swizzle 0 hit = {}", res[0]);
        assert!(
            (res[1] - 4.0).abs() < 1e-3,
            "q1 swizzle 1 + fmt53 + xform hit = {}",
            res[1]
        );
        assert!(
            (res[2] - 3.0).abs() < 1e-3,
            "refit m2 transformed hit = {}",
            res[2]
        );
        assert_eq!(res[3], -1.0, "backface ray should cull, got {}", res[3]);

        // Each hit triangle carries its object-space normal, cross(P0 - P2, P1 - P2) of its index
        // order. A front face is clockwise seen from the ray's origin, so the normal of a front
        // face points back at the origin: -Z for these rays along +Z (the refit mesh's winding bit
        // is part of its index order). The ray that hits nothing leaves the marker.
        let n = unsafe {
            std::slice::from_raw_parts(normals_buf.contents().as_ptr().cast::<f32>(), 12)
        };
        for hit in 0..3 {
            let got = &n[3 * hit..3 * hit + 3];
            assert!(
                got[0].abs() < 1e-3 && got[1].abs() < 1e-3 && (got[2] + 1.0).abs() < 1e-3,
                "normal of hit {hit} = {got:?}"
            );
        }
        eprintln!("normals of the three hits: {:?}", &n[..9]);
        assert_eq!(&n[9..12], &[9.0, 9.0, 9.0]);

        // Verify mapping_replaced evicts overlapping structures cleanly
        mapping_replaced(blas1_va as usize, 64);
        assert!(get_blas(blas1_va).is_none());
        assert!(get_blas(blas_copy_va).is_some());
        mapping_replaced(tlas_va as usize, 64);
        assert!(get_tlas(tlas_va).is_none());
    }

    #[test]
    fn rt_accel_winding_bit_only_swaps_cluster_format_53() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };

        let mut blas53_mem = vec![0u8; 65536];
        let mut blas42_mem = vec![0u8; 65536];
        let mut tlas_mem = vec![0u8; 65536];
        let blas53_va = blas53_mem.as_mut_ptr() as u64;
        let blas42_va = blas42_mem.as_mut_ptr() as u64;
        let tlas_va = tlas_mem.as_mut_ptr() as u64;

        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]];
        let idx42: [u32; 3] = [0, 1, 2]; // CCW looking +Z -> normal +Z if unswapped

        let mut fmt53_buf = vec![0u8; 12 + 16 + 4 + 6];
        fmt53_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
        fmt53_buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        let prim_dw: u32 = (0 << 21) | (1 << 14) | (2 << 7) | 0; // (0, 2, 1) -> CW looking +Z -> normal -Z before swap, +Z after swap!
        fmt53_buf[28..32].copy_from_slice(&prim_dw.to_le_bytes());
        fmt53_buf[32..34].copy_from_slice(&0u16.to_le_bytes());
        fmt53_buf[34..36].copy_from_slice(&1u16.to_le_bytes());
        fmt53_buf[36..38].copy_from_slice(&2u16.to_le_bytes());

        let blas53 = RtBuild {
            dest_va: blas53_va,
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
                index_format: 53,
                vertex_format: 6,
                index_count: 3,
                vertex_count: 3,
                index_va: fmt53_buf.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12 | 0x8000, // cluster format -> MUST swap (0, 2, 1) to (1, 2, 0) -> normal +Z
            }],
            postbuild: Vec::new(),
        };
        let blas42 = RtBuild {
            dest_va: blas42_va,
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
                index_count: 3,
                vertex_count: 3,
                index_va: idx42.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12 | 0x8000, // non-cluster format -> MUST NOT swap [0, 1, 2] -> normal +Z
            }],
            postbuild: Vec::new(),
        };

        let mut inst_buf = [0u8; 128];
        let write_inst = |dst: &mut [u8], tx: f32, va: u64| {
            let m: [f32; 12] = [1., 0., 0., tx, 0., 1., 0., 0., 0., 0., 1., 0.];
            for (i, f) in m.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            dst[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
            dst[52..56].copy_from_slice(&0x0500_0000u32.to_le_bytes()); // CULL_DISABLE so we read primitive_data directly
            dst[56..64].copy_from_slice(&va.to_le_bytes());
        };
        write_inst(&mut inst_buf[0..64], 0.0, blas53_va);
        write_inst(&mut inst_buf[64..128], 10.0, blas42_va);
        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 2,
            descs_layout: 0,
            instance_descs_va: inst_buf.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &blas53, 1).is_some());
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &blas42, 1).is_some());
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &tlas_build, 1).is_some());
        cmd.commit();
        cmd.waitUntilCompleted();

        let src = r#"
        #include <metal_stdlib>
        #include <metal_raytracing>
        using namespace metal;
        using namespace metal::raytracing;
        kernel void check_normals(
            instance_acceleration_structure scene [[buffer(0)]],
            device float4 *out [[buffer(1)]],
            uint tid [[thread_position_in_grid]])
        {
            float3 o = float3(tid == 0 ? 0.25f : 10.25f, 0.25f, 0.0f);
            intersection_params params;
            params.set_triangle_cull_mode(triangle_cull_mode::none);
            params.force_opacity(forced_opacity::opaque);
            intersection_query<instancing, triangle_data> q;
            q.reset(ray(o, float3(0, 0, 1), 0.0f, 10.0f), scene, 0xffu, params);
            q.next();
            float3 n = float3(*(const device packed_float3 *)q.get_committed_primitive_data());
            out[tid] = float4(n, q.is_committed_triangle_front_facing() ? 1.0f : 0.0f);
        }
        "#;
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .unwrap();
        let func = lib
            .newFunctionWithName(&NSString::from_str("check_normals"))
            .unwrap();
        let pso = host
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .unwrap();
        let tlas = get_tlas(tlas_va).unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(32, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cmd2 = host.queue.commandBuffer().unwrap();
        let enc = cmd2.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), 0);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
        }
        for blas in &tlas.referenced_blases {
            enc.useResource_usage(
                ProtocolObject::from_ref(&**blas),
                objc2_metal::MTLResourceUsage::Read,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cmd2.commit();
        cmd2.waitUntilCompleted();
        let out =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr().cast::<f32>(), 8) };
        assert!(
            (out[2] - 1.0).abs() < 1e-3,
            "fmt53 + 0x8000 must swap (0,2,1)->(1,2,0) => +Z, got {:?}",
            &out[0..4]
        );
        assert!(
            (out[6] - 1.0).abs() < 1e-3,
            "fmt42 + 0x8000 must NOT swap [0,1,2] => +Z, got {:?}",
            &out[4..8]
        );
        for va in [blas53_va, blas42_va, tlas_va] {
            mapping_replaced(va as usize, 64);
        }
    }

    #[test]
    fn rt_accel_batched_blas_builds_and_pool_reuse() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };

        // 1) Verify BufferPool reuses buffers once the previous command buffer completes.
        let cmd_a = host.queue.commandBuffer().unwrap();
        let buf_a = private_pool().acquire(&host.device, &cmd_a, 8192).unwrap();
        let ptr_a = Retained::as_ptr(&buf_a.0) as usize;
        cmd_a.commit();
        cmd_a.waitUntilCompleted();
        let cmd_b = host.queue.commandBuffer().unwrap();
        let buf_b = private_pool().acquire(&host.device, &cmd_b, 8192).unwrap();
        let ptr_b = Retained::as_ptr(&buf_b.0) as usize;
        cmd_b.commit();
        cmd_b.waitUntilCompleted();
        assert_eq!(
            ptr_a, ptr_b,
            "completed private pool buffer should be reused"
        );

        // 2) Verify encode_blas_batch_on builds two BLASes in one prep+accel+blit batch and traces accurately.
        let mut blas_a_mem = vec![0u8; 4096];
        let mut blas_b_mem = vec![0u8; 4096];
        let mut tlas_mem = vec![0u8; 4096];
        let blas_a_va = blas_a_mem.as_mut_ptr() as u64;
        let blas_b_va = blas_b_mem.as_mut_ptr() as u64;
        let tlas_va = tlas_mem.as_mut_ptr() as u64;

        let verts_a: [[f32; 3]; 3] = [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]];
        let verts_b: [[f32; 3]; 3] = [[0.0, 0.0, 5.0], [2.0, 0.0, 5.0], [0.0, 2.0, 5.0]];
        let idx: [u32; 3] = [0, 1, 2];

        let blas_a = RtBuild {
            dest_va: blas_a_va,
            source_va: 0,
            kind: 1,
            flags: 0x01, // ALLOW_UPDATE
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
                index_count: 3,
                vertex_count: 3,
                index_va: idx.as_ptr() as u64,
                vertex_va: verts_a.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        let blas_b = RtBuild {
            dest_va: blas_b_va,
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
                index_count: 3,
                vertex_count: 3,
                index_va: idx.as_ptr() as u64,
                vertex_va: verts_b.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };

        let mut inst_buf = [0u8; 128];
        let write_inst = |dst: &mut [u8], tx: f32, va: u64| {
            let m: [f32; 12] = [1., 0., 0., tx, 0., 1., 0., 0., 0., 0., 1., 0.];
            for (i, f) in m.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            dst[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
            dst[52..56].copy_from_slice(&0x0500_0000u32.to_le_bytes());
            dst[56..64].copy_from_slice(&va.to_le_bytes());
        };
        write_inst(&mut inst_buf[0..64], 0.0, blas_a_va);
        write_inst(&mut inst_buf[64..128], 10.0, blas_b_va);

        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 2,
            descs_layout: 0,
            instance_descs_va: inst_buf.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            encode_blas_batch_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &[&blas_a, &blas_b],
                1,
                None
            )
            .is_some()
        );
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &tlas_build, 1).is_some());
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        let src = r#"
        #include <metal_stdlib>
        #include <metal_raytracing>
        using namespace metal;
        using namespace metal::raytracing;
        kernel void check_batch(
            instance_acceleration_structure scene [[buffer(0)]],
            device float4 *out [[buffer(1)]],
            uint tid [[thread_position_in_grid]])
        {
            float3 o = float3(tid == 0 ? 0.25f : 10.25f, 0.25f, 0.0f);
            intersection_params params;
            params.set_triangle_cull_mode(triangle_cull_mode::none);
            params.force_opacity(forced_opacity::opaque);
            intersection_query<instancing, triangle_data> q;
            q.reset(ray(o, float3(0, 0, 1), 0.0f, 20.0f), scene, 0xffu, params);
            q.next();
            float dist = (q.get_committed_intersection_type() == intersection_type::triangle) ? q.get_committed_distance() : -1.0f;
            float3 n = (dist > 0.0f) ? float3(*(const device packed_float3 *)q.get_committed_primitive_data()) : float3(0.0f);
            out[tid] = float4(n, dist);
        }
        "#;
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .unwrap();
        let func = lib
            .newFunctionWithName(&NSString::from_str("check_batch"))
            .unwrap();
        let pso = host
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .unwrap();
        let tlas = get_tlas(tlas_va).unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(32, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cmd2 = host.queue.commandBuffer().unwrap();
        let enc = cmd2.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), 0);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
        }
        for blas in &tlas.referenced_blases {
            enc.useResource_usage(
                ProtocolObject::from_ref(&**blas),
                objc2_metal::MTLResourceUsage::Read,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cmd2.commit();
        cmd2.waitUntilCompleted();
        let out =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr().cast::<f32>(), 8) };
        assert!(
            (out[3] - 2.0).abs() < 1e-3 && (out[2] - 1.0).abs() < 1e-3,
            "blas_a mismatch: {:?}",
            &out[0..4]
        );
        assert!(
            (out[7] - 5.0).abs() < 1e-3 && (out[6] - 1.0).abs() < 1e-3,
            "blas_b mismatch: {:?}",
            &out[4..8]
        );
        for va in [blas_a_va, blas_b_va, tlas_va] {
            mapping_replaced(va as usize, 64);
        }
    }

    #[test]
    fn rt_accel_blas_lru_eviction_protects_live_tlas_and_evicts_stale() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };

        let mut active_mem = vec![0u8; 4096];
        let mut stale_mem = vec![0u8; 4096];
        let mut recent_mem = vec![0u8; 4096];
        let mut tlas_mem = vec![0u8; 4096];
        let active_va = active_mem.as_mut_ptr() as u64;
        let stale_va = stale_mem.as_mut_ptr() as u64;
        let recent_va = recent_mem.as_mut_ptr() as u64;
        let tlas_va = tlas_mem.as_mut_ptr() as u64;

        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]];
        let idx: [u32; 3] = [0, 1, 2];
        let make_blas = |va: u64| RtBuild {
            dest_va: va,
            source_va: 0,
            kind: 1,
            flags: 0x01,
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
                index_count: 3,
                vertex_count: 3,
                index_va: idx.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };

        let mut inst_buf = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            inst_buf[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst_buf[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
        inst_buf[52..56].copy_from_slice(&0x0500_0000u32.to_le_bytes());
        inst_buf[56..64].copy_from_slice(&active_va.to_le_bytes());

        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: inst_buf.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        // Build at frame=1 so we never trigger global periodic_maintenance while other tests run in parallel.
        assert!(
            encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &make_blas(active_va),
                1
            )
            .is_some()
        );
        assert!(
            encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &make_blas(stale_va),
                1
            )
            .is_some()
        );
        assert!(
            encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &make_blas(recent_va),
                1
            )
            .is_some()
        );
        assert!(encode_build_on(host, &cmd, &mut views, &mut scratch, &tlas_build, 1).is_some());
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // Move our test entries into an isolated SceneState so parallel unit tests never interfere.
        let mut local = SceneState::default();
        for va in [active_va, stale_va, recent_va] {
            let entry = get_blas(va).unwrap();
            local.blas.insert(va, entry);
        }
        local.tlas.insert(tlas_va, get_tlas(tlas_va).unwrap());
        for va in [active_va, stale_va, recent_va, tlas_va] {
            mapping_replaced(va as usize, 64);
        }
        local.blas[&active_va]
            .last_tlas_frame
            .store(100, Ordering::Relaxed);
        local.blas[&stale_va]
            .last_tlas_frame
            .store(100, Ordering::Relaxed);
        local.blas[&recent_va]
            .last_tlas_frame
            .store(320, Ordering::Relaxed);

        // At frame 340 with idle_frames=240:
        // - active_va is referenced by live TLAS -> MUST survive.
        // - recent_va was touched at 320 (age 20 < 240) -> MUST survive.
        // - stale_va was touched at 100, not in any TLAS (age 240 >= 240) -> MUST be evicted.
        let retired = local.evict_stale_blases(340, 240, 3000, 30);
        assert_eq!(retired.len(), 1);
        assert!(
            local.blas.contains_key(&active_va),
            "active TLAS BLAS must be protected from LRU eviction"
        );
        assert!(
            local.blas.contains_key(&recent_va),
            "recently built BLAS must survive until idle_frames"
        );
        assert!(
            !local.blas.contains_key(&stale_va),
            "stale unreferenced BLAS must be evicted"
        );
        bury_rt(retired, 340);

        // At frame 360 with soft_cap=1 and soft_min_idle=30:
        // - recent_va (age 40 >= 30, not in live TLAS) -> MUST be evicted by soft cap.
        // - active_va (in live TLAS) -> MUST STILL survive.
        let retired2 = local.evict_stale_blases(360, 1000, 1, 30);
        assert_eq!(retired2.len(), 1);
        assert!(
            local.blas.contains_key(&active_va),
            "live TLAS BLAS must survive even under soft cap"
        );
        assert!(
            !local.blas.contains_key(&recent_va),
            "unreferenced BLAS older than soft_min_idle should evict under soft cap"
        );
        bury_rt(retired2, 360);
    }

    #[test]
    fn rt_accel_buffer_pool_trims_stale_and_oversized_buffers() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let pool = BufferPool::new(MTLResourceOptions::StorageModePrivate);

        let cmd1 = host.queue.commandBuffer().unwrap();
        let big = pool.acquire(&host.device, &cmd1, 2 << 20).unwrap();
        cmd1.commit();
        cmd1.waitUntilCompleted();
        let cmd2 = host.queue.commandBuffer().unwrap();
        let small = pool.acquire(&host.device, &cmd2, 16 << 10).unwrap();
        cmd2.commit();
        cmd2.waitUntilCompleted();
        drop((big, small));

        // Stamp explicit frames on the two pool slots so the test is independent of global frame counter.
        {
            let mut slots = pool.slots.lock().unwrap();
            assert_eq!(slots.len(), 2);
            slots[0].last_used_frame = 10; // 2 MiB
            slots[1].last_used_frame = 50; // 16 KiB
        }

        // At frame 60 with max_idle_frames=60 and max_idle_bytes=1 MiB:
        // neither is stale by age yet, but the 2 MiB buffer exceeds the 1 MiB cap and must be dropped.
        let (dropped, dropped_bytes) = pool.trim(60, 60, 1 << 20);
        assert_eq!(dropped, 1);
        assert!(dropped_bytes >= (2 << 20));
        assert_eq!(pool.live_bytes(), 16 << 10);

        // At frame 120 (age 70 > 60): the remaining 16 KiB idle buffer must be dropped.
        let (dropped2, dropped_bytes2) = pool.trim(120, 60, 1 << 20);
        assert_eq!(dropped2, 1);
        assert_eq!(dropped_bytes2, 16 << 10);
        assert_eq!(pool.live_bytes(), 0);
    }
}
