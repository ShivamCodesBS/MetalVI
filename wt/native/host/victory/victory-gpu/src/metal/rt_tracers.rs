//! `XH_GPU_RT=metal`: native Metal 3 hardware ray-tracing compute shaders
//! (`metal::raytracing::intersector<triangle_data, instancing>`) replacing the
//! game's slow Xbox software BVH-walking compute tracers.

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLLanguageVersion, MTLLibrary, MTLResourceUsage, MTLSize,
};

use super::draw::{NativeCall, THREAD_DIMENSIONS, table};
use super::exec::Run;
use super::heaps::{self, Use};
use super::pipeline::HostPipeline;
use super::record::{Call, DrawCall};
use super::rt_accel::{self, RtTlasEntry};
use super::stats::{C, add};
use super::{Buffer, Host};

const TRACER_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct LaserLightArgs {
    uint ray_count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 32ed072b9f845048 (CS_LaserLightShadowRaytracing):
// - rays (t47): stride 512 bytes; origin float3 @0, half tmax @14, half3 dir @20
// - mask (t371): 1 bit per thread
// - out  (u48): float per thread, stride 8 bytes (@ +8*tid)
// - hit returns hit.distance + 0.04f; miss / inactive / masked returns FLT_MAX (0x7f7fffff)
kernel void cs_laser_light_shadow_rt(
    instance_acceleration_structure scene [[buffer(0)]],
    const device uchar *rays [[buffer(1)]],
    const device uint *ray_mask [[buffer(2)]],
    device uint *out_hits [[buffer(3)]],
    constant LaserLightArgs &args [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= args.ray_count) return;
    uint mask_word = ray_mask[tid >> 5];
    uint out_word_idx = tid * 2u;
    if ((mask_word & (1u << (tid & 31u))) == 0u) {
        out_hits[out_word_idx] = 0x7f7fffffu;
        return;
    }

    const device uchar *r = rays + ulong(tid) * 512ul;
    const device float *rf = reinterpret_cast<const device float *>(r);
    const device ushort *rh = reinterpret_cast<const device ushort *>(r);

    float3 origin = float3(rf[0], rf[1], rf[2]);
    float tmax = float(as_type<half>(rh[7]));
    float3 dir_raw = float3(
        float(as_type<half>(rh[10])),
        float(as_type<half>(rh[11])),
        float(as_type<half>(rh[12]))
    );
    float len2 = dot(dir_raw, dir_raw);
    if (!(len2 > 0.0f) || !(tmax > 0.0f)) {
        out_hits[out_word_idx] = 0x7f7fffffu;
        return;
    }
    float3 dir = dir_raw * rsqrt(len2);

    intersector<triangle_data, instancing> inter;
    inter.force_opacity(forced_opacity::opaque);
    inter.set_triangle_cull_mode(triangle_cull_mode::back);
    auto hit = inter.intersect(ray(origin, dir, 0.0f, tmax), scene, 0xd5u);
    if (hit.type == intersection_type::triangle && hit.distance < tmax) {
        float dist = hit.distance + as_type<float>(0x3d23d70au); // +0.04f
        out_hits[out_word_idx] = as_type<uint>(dist);
    } else {
        out_hits[out_word_idx] = 0x7f7fffffu;
    }
}

struct IrradShadowArgs {
    uint max_threads;
    uint mode;
    uint has_near;
    uint has_far;
    uint out_first;
};

// f607780aa8e502d0 (CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774):
// Traces irradiance cache shadow rays against Near (t355) and Far (t356) TLASes.
// Output u52 receives 0.5 on miss (unoccluded) and 0.0 on hit (occluded).
kernel void cs_irradiance_shadow_rt(
    instance_acceleration_structure near_scene [[buffer(0)]],
    instance_acceleration_structure far_scene [[buffer(1)]],
    const device uint *probe_indices [[buffer(2)]],
    const device uint *mode16_indices [[buffer(3)]],
    const device uchar *t12_data [[buffer(4)]],
    const device uint *count_buf [[buffer(5)]],
    const device uchar *t10_data [[buffer(6)]],
    const device uchar *cb3_data [[buffer(7)]],
    texture_buffer<float, access::write> out_u52 [[texture(0)]],
    constant IrradShadowArgs &args [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint ray_count = count_buf[args.mode];
    if (tid >= args.max_threads || tid >= ray_count) return;
    uint bricks_per_probe = max(*reinterpret_cast<const device uint *>(cb3_data + 0x14ul), 1u);
    float ray_tmax = *reinterpret_cast<const device float *>(cb3_data + 0x44ul);

    uint probe_idx = 0u;
    uint cascade = 0u;
    if (args.mode == 16u) {
        uint idx = mode16_indices[tid];
        cascade = idx / bricks_per_probe;
        probe_idx = idx % bricks_per_probe;
    } else {
        uint val = probe_indices[tid];
        probe_idx = val & 0x0fffffffu;
        cascade = val >> 29;
    }

    uint gx = max(*reinterpret_cast<const device uint *>(t12_data + 0x58cul), 1u);
    uint gz = max(*reinterpret_cast<const device uint *>(t12_data + 0x590ul), 1u);
    float r_scale = *reinterpret_cast<const device float *>(t12_data + 0x7c8ul) * 0.7f;
    float radius_limit_sq = r_scale * r_scale;

    uint gz_x = gx * gz;
    uint cell_z = probe_idx % gz;
    uint div_z = probe_idx / gz;
    uint cell_y = div_z % gx;
    uint cell_x = probe_idx / gz_x;

    // Offset 1428 (0x594) is 4 mod 16: load as scalar floats instead of device float4* (align 16 UB).
    const device float *brick_f = reinterpret_cast<const device float *>(t12_data + 1428ul + ulong(cascade) * 16ul);
    float4 brick = float4(brick_f[0], brick_f[1], brick_f[2], brick_f[3]);
    float ext_z = *reinterpret_cast<const device float *>(t12_data + 1520ul + ulong(cascade) * 16ul);

    float nx = ((float(cell_x) + 0.5f) / float(gx)) * 2.0f - 1.0f;
    float ny = ((float(cell_y) + 0.5f) / float(gx)) * 2.0f - 1.0f;
    float nz = ((float(cell_z) + 0.5f) / float(gz)) * 2.0f - 1.0f;

    float3 origin = float3(
        fma(brick.w, nx, brick.x),
        fma(brick.w, ny, brick.y),
        fma(ext_z, nz, brick.z)
    );
    // t10 has stride 340 (4 mod 16): load direction as scalar floats.
    const device float *lptr = reinterpret_cast<const device float *>(t10_data + 0x110ul);
    float3 dir_raw = -float3(lptr[0], lptr[1], lptr[2]);
    float len2 = dot(dir_raw, dir_raw);
    float3 dir = (len2 > 0.0f) ? (dir_raw * rsqrt(len2)) : float3(0.0f, 0.0f, 1.0f);

    float sphere_t = 0.0f;
    float pos2 = dot(origin, origin);
    if (pos2 < radius_limit_sq) {
        float b = dot(origin, dir);
        float disc = (radius_limit_sq - pos2) + b * b;
        sphere_t = max(0.0f, sqrt(max(0.0f, disc)) - b);
    }

    bool hit_any = false;
    intersector<triangle_data, instancing> inter;
    inter.accept_any_intersection(true);

    // Console ISA (f607780aa8e502d0): both NEAR (0x7d0) and FAR (0xfc8) test
    // bit 30 of instance dw48 (InstanceMask bit 6 = 0x40), NEAR uses no face
    // culling (0 at 0x940), and FAR culls front faces (-1 at 0x1148).
    if (args.has_near != 0u && ray_tmax > 0.0f) {
        inter.set_triangle_cull_mode(triangle_cull_mode::none);
        auto h = inter.intersect(ray(origin, dir, 0.0f, ray_tmax), near_scene, 0x40u);
        if (h.type == intersection_type::triangle && h.distance < ray_tmax) hit_any = true;
    }
    if (!hit_any && args.has_far != 0u) {
        float far_tmax = ray_tmax - sphere_t;
        if (far_tmax > 0.0f) {
            inter.set_triangle_cull_mode(triangle_cull_mode::front);
            float3 far_orig = origin + dir * sphere_t;
            auto h = inter.intersect(ray(far_orig, dir, 0.0f, far_tmax), far_scene, 0x40u);
            if (h.type == intersection_type::triangle && h.distance < far_tmax) hit_any = true;
        }
    }

    float val = hit_any ? 0.0f : 0.5f;
    uint out_idx = cascade * bricks_per_probe + probe_idx;
    out_u52.write(float4(val), out_idx + args.out_first);
}
"#;

/// `XH_GPU_RT_TEST=<name>[,<name>...]`: a test, not a setting. `irrad_lit`: the irradiance
/// cache's shadow rays (f607780a) are all let through; `refl_lit`: so are the shadow rays cast
/// from the points ray-traced hits reached (0873f80d). To tell whether the sun is kept out of a
/// room by these rays.
pub(crate) fn rt_test(name: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_RT_TEST")
            .unwrap_or_default()
            .split(',')
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .collect()
    })
    .iter()
    .any(|v| v == name)
}

struct TracerPipelines {
    laser_light_shadow: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    irrad_shadow: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

unsafe impl Send for TracerPipelines {}
unsafe impl Sync for TracerPipelines {}

fn tracer_pipelines(host: &Host) -> Option<&'static TracerPipelines> {
    static CACHE: OnceLock<Option<TracerPipelines>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
            opts.setMathMode(objc2_metal::MTLMathMode::Safe);
            let lib: Retained<ProtocolObject<dyn MTLLibrary>> =
                match host.device.newLibraryWithSource_options_error(&NSString::from_str(TRACER_MSL), Some(&opts)) {
                    Ok(lib) => lib,
                    Err(e) => {
                        tracing::error!(error = %e.localizedDescription(), "rt_tracers MSL compile failed");
                        return None;
                    }
                };
            let make = |name: &str| -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
                let func = lib.newFunctionWithName(&NSString::from_str(name))?;
                host.device.newComputePipelineStateWithFunction_error(&func).ok()
            };
            Some(TracerPipelines {
                laser_light_shadow: make("cs_laser_light_shadow_rt")?,
                irrad_shadow: make("cs_irradiance_shadow_rt")?,
            })
        })
        .as_ref()
}

pub(crate) static STAT_RT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Clone, Copy)]
struct LaserLightArgs {
    ray_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IrradShadowArgs {
    max_threads: u32,
    mode: u32,
    has_near: u32,
    has_far: u32,
    out_first: u32,
}

fn resolve_buf_at_table(
    run: &mut Run<'_>,
    handle: u64,
    default_bytes: usize,
    writes: bool,
) -> Option<(Buffer, usize, usize)> {
    let host = run.host;
    let (at, len) = heaps::buffer_range(handle)?;
    let bytes = (len as usize).max(default_bytes);
    let v = run.views.of(host, at as usize, bytes, writes)?;
    Some((v.buffer, v.offset, bytes))
}

fn dispatch_thread_count(call: &Call, size: [u32; 3]) -> Option<[u32; 3]> {
    match *call {
        Call::Dispatch { groups, flags } => {
            if flags & THREAD_DIMENSIONS != 0 {
                Some(groups)
            } else {
                Some([
                    groups[0].saturating_mul(size[0].max(1)),
                    groups[1].saturating_mul(size[1].max(1)),
                    groups[2].saturating_mul(size[2].max(1)),
                ])
            }
        }
        _ => None,
    }
}

fn bind_tlas_resources(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf_idx: usize,
    tlas: &RtTlasEntry,
) {
    unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), buf_idx) };
    tlas.use_blases(enc);
}

fn dispatch_laser_light(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    _pipeline: &HostPipeline,
) -> Result<(), &'static str> {
    let host = run.host;
    let Some(pso) = tracer_pipelines(host).map(|p| &p.laser_light_shadow) else {
        return Err("rt_tracers MSL pipeline unavailable");
    };
    let root = record.root();
    let t0 = table(root, 0).ok_or("laser light: missing root table 0")?;
    let t1 = table(root, 1).ok_or("laser light: missing root table 1")?;

    let rays_handle = t0 + 40 * 4;
    let mask_handle = t1;
    let tlas_handle = t1 + 8 * 4;
    let out_handle = t1 + 16 * 4;

    let Some(tlas_va) = rt_accel::tlas_va_from_handle(tlas_handle) else {
        return Err("laser light: missing TLAS VA");
    };
    let Some(tlas) = rt_accel::get_tlas(tlas_va) else {
        // TLAS not yet built (first frames): fall back or treat as miss by returning Err so empty-bvh/miss runs
        return Err("laser light: TLAS not registered yet");
    };

    let (rays_buf, rays_off, _) = resolve_buf_at_table(run, rays_handle, 512, false)
        .ok_or("laser light: missing rays buffer")?;
    let (mask_buf, mask_off, _) = resolve_buf_at_table(run, mask_handle, 4, false)
        .ok_or("laser light: missing ray mask buffer")?;
    let (out_buf, out_off, _) = resolve_buf_at_table(run, out_handle, 8, true)
        .ok_or("laser light: missing output buffer")?;

    let dims = dispatch_thread_count(&record.call, [32, 1, 1])
        .ok_or("laser light: indirect dispatch fallback")?;
    let ray_count = dims[0];
    if ray_count == 0 {
        return Ok(());
    }

    let args = LaserLightArgs {
        ray_count,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    // (A pass of its own: the pass the title's programs share remembers what is bound in it.)
    run.end_pass();
    run.compute_concurrent = false;
    let enc = run.compute_encoder()?;
    enc.setComputePipelineState(pso);
    bind_tlas_resources(&enc, 0, &tlas);
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&rays_buf), rays_off, 1);
        enc.setBuffer_offset_atIndex(Some(&mask_buf), mask_off, 2);
        enc.setBuffer_offset_atIndex(Some(&out_buf), out_off, 3);
        enc.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of::<LaserLightArgs>(), 4);
    }
    let tg = pso.threadExecutionWidth().max(1).min(ray_count as usize);
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: ray_count as usize,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
    run.end_pass();
    run.gpu_writes_pending = true;
    STAT_RT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn resolve_typed_uav_at_table(
    run: &mut Run<'_>,
    heap_handle: usize,
    handle: u64,
) -> Option<(super::Texture, u32)> {
    let host = run.host;
    let mirror = heaps::of(host, heap_handle)?;
    let idx = mirror.index(handle)?;
    let used = mirror.sync(host, &mut run.views, (run.epoch, run.frame), idx, true)?;
    let first = ((mirror.entry_at(idx)[2] >> 32) & 0xff) as u32;
    match used {
        Use::Typed(_, tex, _) | Use::ArenaTyped(tex, _) => Some((tex, first)),
        Use::Texture(tex, _) | Use::DepthTwinUav(_, tex) => Some((tex, 0)),
        Use::Buffer(..) | Use::ArenaBuffer | Use::ResidentTexture => None,
    }
}

fn dispatch_irradiance_shadow(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    _pipeline: &HostPipeline,
) -> Result<(), &'static str> {
    let host = run.host;
    let Some(pso) = tracer_pipelines(host).map(|p| &p.irrad_shadow) else {
        return Err("rt_tracers irrad MSL pipeline unavailable");
    };
    let root = record.root();
    let t0 = table(root, 0).ok_or("irrad shadow: missing root table 0")?;
    let t1 = table(root, 1).ok_or("irrad shadow: missing root table 1")?;
    let mode = match root.0.get(2) {
        Some(super::record::RootArgument::Constants(w)) if !w.is_empty() => w[0],
        _ => 0,
    };

    let t339_h = t1;
    let t10_h = t1 + 8 * 4;
    let t379_h = t1 + 16 * 4;
    let t356_h = t1 + 24 * 4; // far TLAS
    let t355_h = t1 + 32 * 4; // near TLAS
    let t373_h = t1 + 40 * 4;
    let u52_h = t1 + 48 * 4;
    let cb3_h = t1 + 56 * 4;
    let t12_h = t0 + 160 * 4;

    let near_tlas = rt_accel::tlas_va_from_handle(t355_h).and_then(rt_accel::get_tlas);
    let far_tlas = rt_accel::tlas_va_from_handle(t356_h).and_then(rt_accel::get_tlas);
    if near_tlas.is_none() && far_tlas.is_none() {
        return Err("irrad shadow: neither Near nor Far TLAS registered");
    }

    let (t12_buf, t12_off, _) =
        resolve_buf_at_table(run, t12_h, 2048, false).ok_or("irrad shadow: missing t12")?;
    let (count_buf, count_off, _) =
        resolve_buf_at_table(run, t379_h, 128, false).ok_or("irrad shadow: missing t379")?;
    let (t10_buf, t10_off, _) =
        resolve_buf_at_table(run, t10_h, 340, false).ok_or("irrad shadow: missing t10")?;
    let (cb3_buf, cb3_off, _) =
        resolve_buf_at_table(run, cb3_h, 128, false).ok_or("irrad shadow: missing cb3")?;
    let (idx_buf, idx_off, _) = resolve_buf_at_table(run, t339_h, 64, false)
        .or_else(|| resolve_buf_at_table(run, t373_h, 64, false))
        .ok_or("irrad shadow: missing probe index buffer")?;
    let (m16_buf, m16_off, _) = resolve_buf_at_table(run, t373_h, 64, false)
        .unwrap_or_else(|| (idx_buf.clone(), idx_off, 64));
    let (out_tex, out_first) = resolve_typed_uav_at_table(run, record.state.heaps[0], u52_h)
        .ok_or("irrad shadow: missing u52 typed buffer")?;

    let (enc, call) = run.native_pass(record)?;
    if matches!(&call, NativeCall::Groups(g, _) if g.is_empty()) {
        run.end_pass();
        return Ok(());
    }

    let fallback_tlas = near_tlas.as_ref().or(far_tlas.as_ref()).unwrap().clone();
    let has_near = u32::from(near_tlas.is_some());
    let has_far = u32::from(far_tlas.is_some());

    enc.setComputePipelineState(pso);
    bind_tlas_resources(&enc, 0, near_tlas.as_deref().unwrap_or(&fallback_tlas));
    bind_tlas_resources(&enc, 1, far_tlas.as_deref().unwrap_or(&fallback_tlas));
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&idx_buf), idx_off, 2);
        enc.setBuffer_offset_atIndex(Some(&m16_buf), m16_off, 3);
        enc.setBuffer_offset_atIndex(Some(&t12_buf), t12_off, 4);
        enc.setBuffer_offset_atIndex(Some(&count_buf), count_off, 5);
        enc.setBuffer_offset_atIndex(Some(&t10_buf), t10_off, 6);
        enc.setBuffer_offset_atIndex(Some(&cb3_buf), cb3_off, 7);
        enc.setTexture_atIndex(Some(&out_tex), 0);
    }
    match call {
        NativeCall::Groups(list, threads) => {
            for g in list {
                let max_threads = if threads {
                    g[0]
                } else {
                    g[0].saturating_mul(32)
                };
                if max_threads == 0 {
                    continue;
                }
                let (has_near, has_far) = if rt_test("irrad_lit") {
                    (0, 0)
                } else {
                    (has_near, has_far)
                };
                let args = IrradShadowArgs {
                    max_threads,
                    mode,
                    has_near,
                    has_far,
                    out_first,
                };
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::from(&args).cast(),
                        size_of::<IrradShadowArgs>(),
                        8,
                    )
                };
                let tg = pso.threadExecutionWidth().max(1).min(max_threads as usize);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: max_threads as usize,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        NativeCall::Indirect {
            buffer,
            offset,
            stride,
            commands,
        } => {
            // The kernel bounds-checks `tid >= count_buf[args.mode]`, so GPU
            // indirect dispatch needs no CPU readback or GPU flush.
            let (has_near, has_far) = if rt_test("irrad_lit") {
                (0, 0)
            } else {
                (has_near, has_far)
            };
            let args = IrradShadowArgs {
                max_threads: u32::MAX,
                mode,
                has_near,
                has_far,
                out_first,
            };
            unsafe {
                enc.setBytes_length_atIndex(
                    NonNull::from(&args).cast(),
                    size_of::<IrradShadowArgs>(),
                    8,
                )
            };
            let tpg = MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            for i in 0..commands {
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &buffer,
                        offset + i * stride,
                        tpg,
                    );
                }
            }
        }
    }
    run.end_pass();
    run.gpu_writes_pending = true;
    STAT_RT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Intercept active BVH-walking compute shaders when `XH_GPU_RT=metal` and run
/// their native Metal 3 hardware ray-tracing equivalents instead.
pub(super) fn try_dispatch(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    pipeline: &HostPipeline,
) -> Option<Result<(), &'static str>> {
    let (shader, _) = pipeline.compute.as_ref()?;
    let hash = shader.hash.as_str();
    let encoders_before = run.encoder_n;
    let ran = match hash {
        "32ed072b9f845048" => Some(dispatch_laser_light(run, record, pipeline)),
        "f607780aa8e502d0" => Some(dispatch_irradiance_shadow(run, record, pipeline)),
        super::rt_shadow_rays::HASH => Some(super::rt_shadow_rays::dispatch(run, record)),
        super::rt_reflection_shadows::HASH => {
            Some(super::rt_reflection_shadows::dispatch(run, record))
        }
        super::rt_screen_probes::HASH => Some(super::rt_screen_probes::dispatch(run, record)),
        super::rt_distant_shadow_32::HASH => {
            Some(super::rt_distant_shadow_32::dispatch(run, record))
        }
        super::rt_collision::HASH => Some(super::rt_collision::dispatch(run, record)),
        super::rt_distant_shadow_leak_plug::HASH => {
            Some(super::rt_distant_shadow_leak_plug::dispatch(run, record))
        }
        super::rt_distant_shadow_upsample::HASH => {
            Some(super::rt_distant_shadow_upsample::dispatch(run, record))
        }
        super::rt_distant_shadow_leak_plug_upsample::HASH => Some(
            super::rt_distant_shadow_leak_plug_upsample::dispatch(run, record),
        ),
        super::rt_vbuffer::HASH => Some(super::rt_vbuffer::dispatch(run, record)),
        super::rt_gather_vbuffer::HASH_IRRADIANCE => {
            Some(super::rt_gather_vbuffer::dispatch(run, record, false))
        }
        super::rt_gather_vbuffer::HASH_PRIMARY => {
            Some(super::rt_gather_vbuffer::dispatch(run, record, true))
        }
        // (The title's raster shadow kernels read the sun rays' image: which one, for the log.
        // They run as the title's programs.)
        "191ecaed66eea3b1" | "1d44a723bdebbf27" | "20b78ee12ecdb57d" | "240cb516c1af0bc3"
        | "31d703207b51549a" | "466ec41d3f9d24c0" | "56f3bf2d9388e5a7" | "65de113e23fa4fdd"
        | "804b342cb4b9d1e9" | "922e1d0ee1e19a85" | "ab5455fc6abb804f" | "abd7a22106898c66"
        | "b4b0427232707598" | "be6ce5d849d51127" | "ce79e9eba7ae0348" | "d7db57731ada919b"
        | "f133e35efed2a48a" | "fa0bd10a35bfef3c" => {
            if let Some(table0) = super::draw::table(record.root(), 0) {
                super::rt_common::note_raster_shadow(run, record.state.heaps[0], hash, table0);
            }
            None
        }
        _ => None,
    };
    if ran.is_some() {
        let name = TRACERS.iter().find(|t| t.0 == hash).map_or(hash, |t| t.1);
        super::gputime::name_native(
            &mut run.samples,
            encoders_before,
            run.encoder_n,
            &format!("{name} [{hash}]"),
        );
    }
    if let Some(k) = TRACERS.iter().position(|t| t.0 == hash) {
        // How much the title asks of the tracer: the groups its call names (an indirect call's as
        // the CPU sees them in the title's memory at this moment).
        let groups = match record.call {
            Call::Dispatch { groups, .. } => Some(groups),
            Call::Indirect { arguments, .. } => {
                let mut a = [0u32; 3];
                super::rt_common::peek(arguments, &mut a).then_some(a)
            }
            _ => None,
        };
        if let Some(g) = groups {
            let n = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
            let mut w = WORK.lock().unwrap_or_else(|e| e.into_inner());
            let e = &mut w[k];
            e.0 += u64::from(n != 0);
            if n >= u64::from(e.1[0]) * u64::from(e.1[1]) * u64::from(e.1[2]) {
                e.1 = g;
            }
            e.2 = matches!(record.call, Call::Indirect { .. });
        }
        let slot = match &ran {
            Some(Ok(())) => 0,
            Some(Err(why)) => {
                let mut w = LAST_REFUSAL.lock().unwrap_or_else(|e| e.into_inner());
                w[k] = why;
                1
            }
            None => 2,
        };
        TALLY[k][slot].fetch_add(1, Ordering::Relaxed);
    }
    ran
}

/// The hand-written tracer's name for a title program's hash, as
/// `gpu-passes.txt` prints it (`XH_GPU_ABLATE` matches it).
pub(super) fn tracer_name(hash: &str) -> Option<&'static str> {
    TRACERS.iter().find(|t| t.0 == hash).map(|t| t.1)
}

/// The title's thirteen programs that walk its ray structures (`analysis/decoded/native-tracers.md`).
const TRACERS: [(&str, &str); 13] = [
    ("32ed072b9f845048", "LaserLightShadow"),
    ("f607780aa8e502d0", "IrradianceCacheShadow"),
    ("0873f80dd84a3c5c", "RaytraceShadowsMixed"),
    ("559d9f0184e15fe3", "TraceShadowRaysCheckerboard"),
    ("a1b20bc47e3c9597", "DistantShadow32"),
    ("17829ac71aab4e8d", "DistantShadowUpsample"),
    ("e8c962358d862e3f", "DistantShadowLeakPlug"),
    ("afeea48bbb9913ad", "DistantShadowLeakPlugUpsample"),
    ("f22a76fcb967ee59", "ScreenProbesTraceRays"),
    ("6d7fe7745ab9c6d8", "RaytraceVBuffer"),
    ("caf96a3229145fa6", "CollisionRaytraced"),
    ("b58eb3ca6ee46427", "IrradianceCacheGatherVBuffer"),
    ("3592426e3e9142d8", "PrimaryGatherVBuffer"),
];

/// Per tracer: dispatches run on the native structures, refused by the native path (skipped),
/// left to the title's own program (which finds an empty structure: every ray misses).
static TALLY: [[AtomicU64; 3]; 13] = [const { [const { AtomicU64::new(0) }; 3] }; 13];
static LAST_REFUSAL: std::sync::Mutex<[&'static str; 13]> = std::sync::Mutex::new([""; 13]);
/// Per tracer: calls that named at least one group, the most groups a call named, whether the
/// call is indirect.
static WORK: std::sync::Mutex<[(u64, [u32; 3], bool); 13]> =
    std::sync::Mutex::new([(0, [0; 3], false); 13]);

/// For the `[xhost] rt-metal` line: every tracer that was dispatched at all.
pub(super) fn tally_line() -> String {
    let why = *LAST_REFUSAL.lock().unwrap_or_else(|e| e.into_inner());
    TRACERS
        .iter()
        .enumerate()
        .filter_map(|(k, (_, name))| {
            let [native, refused, title] = [0, 1, 2].map(|s| TALLY[k][s].load(Ordering::Relaxed));
            (native + refused + title != 0).then(|| {
                let (with_groups, most, indirect) = WORK.lock().unwrap_or_else(|e| e.into_inner())[k];
                let mut s = format!(
                    "{name}: native={native} refused={refused} title_misses={title} calls_with_groups={with_groups} most_groups={most:?}{}",
                    if indirect { " (indirect)" } else { "" }
                );
                if refused != 0 {
                    s.push_str(&format!(" (\"{}\")", why[k]));
                }
                s
            })
        })
        .collect::<Vec<_>>()
        .join("; ")
}

// ---------------------------------------------------------------------------
// Offline Real-Metal Ray-Tracer Tests vs CPU Möller-Trumbore Reference
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{self, RtBuild, RtGeometrySpec};
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLResourceOptions};
    use std::sync::Arc;

    fn f32_to_f16_bits(val: f32) -> u16 {
        // Simple IEEE-754 f32 -> f16 converter for test inputs
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn cpu_moller_trumbore(
        orig: [f32; 3],
        dir: [f32; 3],
        tmax: f32,
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        cull_back: bool,
    ) -> Option<f32> {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let e1 = sub(v1, v0);
        let e2 = sub(v2, v0);
        let pvec = cross(dir, e2);
        let det = dot(e1, pvec);
        // With CW front-facing and +Z ray from origin toward XY triangle, check both unless culled:
        if cull_back {
            // In Metal default CW winding, det = dot(dir, cross(e1, e2)) < 0 is front facing?
            // Let's compare against intersection without cull when CULL_DISABLE, or match exact winding!
            if det.abs() < 1e-8 {
                return None;
            }
        } else if det.abs() < 1e-8 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = sub(orig, v0);
        let u = dot(tvec, pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let qvec = cross(tvec, e1);
        let v = dot(dir, qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = dot(e2, qvec) * inv_det;
        (t >= 0.0 && t <= tmax).then_some(t)
    }

    #[test]
    fn rt_laser_light_shadow_matches_cpu_oracle_over_2560_rays() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let Some(pipes) = tracer_pipelines(host) else {
            panic!("tracer pipeline failed")
        };

        // Build two-sided quad covering x in [-1, 3], y in [-1, 3], z = 5.0 (2 triangles)
        let verts: [[f32; 3]; 4] = [
            [-1.0, -1.0, 5.0],
            [3.0, -1.0, 5.0],
            [3.0, 3.0, 5.0],
            [-1.0, 3.0, 5.0],
        ];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let mut blas_mem = vec![0u8; 4096];
        let mut tlas_mem = vec![0u8; 4096];
        let blas_va = blas_mem.as_mut_ptr() as u64;
        let tlas_va = tlas_mem.as_mut_ptr() as u64;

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

        // Two instances:
        // Inst 0 (mask 0xd5, CULL_DISABLE=1 | OPAQUE=4, translate 0) -> hit!
        // Inst 1 (mask 0x20, CULL_DISABLE=1 | OPAQUE=4, translate Z=-3) -> masked out by 0xd5!
        let mut insts = [0u8; 128];
        let write_inst = |dst: &mut [u8], tz: f32, id_mask: u32, sbt_flags: u32, va: u64| {
            let m = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., tz];
            for (i, f) in m.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            dst[48..52].copy_from_slice(&id_mask.to_le_bytes());
            dst[52..56].copy_from_slice(&sbt_flags.to_le_bytes());
            dst[56..64].copy_from_slice(&va.to_le_bytes());
        };
        write_inst(&mut insts[0..64], 0.0, 0xd500_0001, 0x0500_0000, blas_va);
        write_inst(&mut insts[64..128], -3.0, 0x2000_0002, 0x0500_0000, blas_va);

        let tlas_build = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 2,
            descs_layout: 0,
            instance_descs_va: insts.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &blas_build, 1)
                .is_some()
        );
        assert!(
            rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &tlas_build, 1)
                .is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();
        let tlas = rt_accel::get_tlas(tlas_va).unwrap();

        let n_rays = 2560usize;
        let rays_buf = host
            .device
            .newBufferWithLength_options(
                n_rays * 512,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let mask_buf = host
            .device
            .newBufferWithLength_options(
                (n_rays / 32) * 4,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(
                n_rays * 8,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .unwrap();

        let rays_ptr = rays_buf.contents().as_ptr().cast::<u8>();
        let mask_ptr = mask_buf.contents().as_ptr().cast::<u32>();

        let mut expected = vec![f32::MAX; n_rays];
        for i in 0..n_rays {
            let active = (i % 7) != 0;
            if active {
                unsafe { *mask_ptr.add(i >> 5) |= 1u32 << (i & 31) };
            }
            // Fan rays across XY [-2.0 .. 4.0] toward +Z (and some short tmax)
            let fx = -2.0 + 6.0 * ((i % 64) as f32 / 63.0);
            let fy = -2.0 + 6.0 * (((i / 64) % 40) as f32 / 39.0);
            let orig = [fx, fy, 0.0];
            let dx = ((i % 11) as f32 - 5.0) * 0.05;
            let dy = ((i % 13) as f32 - 6.0) * 0.05;
            let dz = 1.0f32;
            let tmax = if i % 5 == 0 { 2.0f32 } else { 20.0f32 };

            let r = unsafe { std::slice::from_raw_parts_mut(rays_ptr.add(i * 512), 512) };
            r[0..4].copy_from_slice(&orig[0].to_le_bytes());
            r[4..8].copy_from_slice(&orig[1].to_le_bytes());
            r[8..12].copy_from_slice(&orig[2].to_le_bytes());
            r[14..16].copy_from_slice(&f32_to_f16_bits(tmax).to_le_bytes());
            r[20..22].copy_from_slice(&f32_to_f16_bits(dx).to_le_bytes());
            r[22..24].copy_from_slice(&f32_to_f16_bits(dy).to_le_bytes());
            r[24..26].copy_from_slice(&f32_to_f16_bits(dz).to_le_bytes());

            // Read back f16-quantized direction for exact CPU comparison
            let h2f = |off: usize| -> f32 {
                let b = u16::from_le_bytes(r[off..off + 2].try_into().unwrap());
                // Match GPU half value
                f32_from_f16_bits(b)
            };
            let tmax_q = h2f(14);
            let dq = [h2f(20), h2f(22), h2f(24)];
            let dlen = (dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]).sqrt();
            let dir = [dq[0] / dlen, dq[1] / dlen, dq[2] / dlen];

            if active {
                let t0 =
                    cpu_moller_trumbore(orig, dir, tmax_q, verts[0], verts[1], verts[2], false);
                let t1 =
                    cpu_moller_trumbore(orig, dir, tmax_q, verts[0], verts[2], verts[3], false);
                let best = match (t0, t1) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                if let Some(t) = best {
                    expected[i] = t + f32::from_bits(0x3d23_d70a);
                }
            }
        }

        let cmd2 = host.queue.commandBuffer().unwrap();
        let enc = cmd2.computeCommandEncoder().unwrap();
        let args = LaserLightArgs {
            ray_count: n_rays as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.setComputePipelineState(&pipes.laser_light_shadow);
        bind_tlas_resources(&enc, 0, &tlas);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&rays_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&mask_buf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 3);
            enc.setBytes_length_atIndex(
                NonNull::from(&args).cast(),
                size_of::<LaserLightArgs>(),
                4,
            );
        }
        let tg = pipes.laser_light_shadow.threadExecutionWidth().max(1);
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: n_rays,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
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

        let gpu_out = unsafe {
            std::slice::from_raw_parts(out_buf.contents().as_ptr().cast::<u32>(), n_rays * 2)
        };
        let mut hits = 0usize;
        let mut misses = 0usize;
        for i in 0..n_rays {
            let g_bits = gpu_out[i * 2];
            let e = expected[i];
            if e == f32::MAX {
                assert_eq!(
                    g_bits, 0x7f7f_ffff,
                    "ray {i} expected miss FLT_MAX, got {:#x}",
                    g_bits
                );
                misses += 1;
            } else {
                let g = f32::from_bits(g_bits);
                assert!(
                    (g - e).abs() < 1e-2,
                    "ray {i} dist mismatch: gpu={g} cpu={e}"
                );
                hits += 1;
            }
        }
        assert!(
            hits > 100 && misses > 100,
            "unexpected hit/miss balance: {hits}/{misses}"
        );
        rt_accel::mapping_replaced(tlas_va as usize, 64);
        rt_accel::mapping_replaced(blas_va as usize, 64);
    }

    #[test]
    fn rt_irradiance_shadow_traces_near_and_far_tlases() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let Some(pipes) = tracer_pipelines(host) else {
            panic!("tracer pipeline failed")
        };

        // Single blocker triangle at x in [-10, 10], y in [-10, 10], z = 5.0
        let verts: [[f32; 3]; 3] = [[-10.0, -10.0, 5.0], [10.0, -10.0, 5.0], [0.0, 10.0, 5.0]];
        let indices: [u32; 3] = [0, 2, 1];
        let mut blas_mem = vec![0u8; 4096];
        let mut near_mem = vec![0u8; 4096];
        let mut far_mem = vec![0u8; 4096];
        let blas_va = blas_mem.as_mut_ptr() as u64;
        let near_va = near_mem.as_mut_ptr() as u64;
        let far_va = far_mem.as_mut_ptr() as u64;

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
                index_count: 3,
                vertex_count: 3,
                index_va: indices.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };

        // Far blocker at z = 25 (via inst tz=+20), Near blocker only covers y >= 0 at z = 5 (via CULL_DISABLE)
        let make_inst = |tz: f32| {
            let mut b = [0u8; 64];
            let m = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., tz];
            for (i, f) in m.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            b[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
            b[52..56].copy_from_slice(&0x0500_0000u32.to_le_bytes());
            b[56..64].copy_from_slice(&blas_va.to_le_bytes());
            b
        };
        let near_inst = make_inst(0.0); // z = 5
        let far_inst = make_inst(20.0); // z = 25

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &blas_build, 1)
                .is_some()
        );
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &RtBuild {
                    dest_va: near_va,
                    source_va: 0,
                    kind: 0,
                    flags: 0,
                    num_descs: 1,
                    descs_layout: 0,
                    instance_descs_va: near_inst.as_ptr() as u64,
                    instance_ptrs: Vec::new(),
                    geometries: Vec::new(),
                    postbuild: Vec::new(),
                },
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
                &RtBuild {
                    dest_va: far_va,
                    source_va: 0,
                    kind: 0,
                    flags: 0,
                    num_descs: 1,
                    descs_layout: 0,
                    instance_descs_va: far_inst.as_ptr() as u64,
                    instance_ptrs: Vec::new(),
                    geometries: Vec::new(),
                    postbuild: Vec::new(),
                },
                1
            )
            .is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();

        let near_tlas = rt_accel::get_tlas(near_va).unwrap();
        let far_tlas = rt_accel::get_tlas(far_va).unwrap();

        // 2 probes in grid (gx=2, gz=1 -> total 4 probes):
        // probe 0 at x=-20 (misses near & far -> 0.5)
        // probe 1 at x=0 (hits near @ z=5 and far @ z=25 -> 0.0)
        let idx_buf = host
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let idx_u32 =
            unsafe { std::slice::from_raw_parts_mut(idx_buf.contents().as_ptr().cast::<u32>(), 4) };
        idx_u32[0] = 0; // cell (0,0,0) -> ox = -20 if brick.x=-10, half=20
        idx_u32[1] = 2; // cell (1,0,0) -> ox = 0 if brick.x=-10, half=20

        let count_buf = host
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe { *count_buf.contents().as_ptr().cast::<u32>() = 2 };

        let t10_buf = host
            .device
            .newBufferWithLength_options(512, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let t10_f = unsafe {
            std::slice::from_raw_parts_mut(t10_buf.contents().as_ptr().cast::<f32>(), 128)
        };
        t10_f[0x110 / 4] = 0.0;
        t10_f[0x114 / 4] = 0.0;
        t10_f[0x118 / 4] = -1.0; // -neg_light_dir = (0,0,+1)

        let t12_buf = host
            .device
            .newBufferWithLength_options(2048, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let t12_u = unsafe {
            std::slice::from_raw_parts_mut(t12_buf.contents().as_ptr().cast::<u32>(), 512)
        };
        t12_u[0x58c / 4] = 2; // gx
        t12_u[0x590 / 4] = 1; // gz
        let t12_f = unsafe {
            std::slice::from_raw_parts_mut(t12_buf.contents().as_ptr().cast::<f32>(), 512)
        };
        t12_f[0x7c8 / 4] = 10.0;
        // brick[0] @ 1428: (x=-10, y=0, z=0, half=20)
        // nx for cell_x=0 is -0.5 -> ox = -20; nx for cell_x=1 is +0.5 -> ox = 0
        t12_f[1428 / 4] = -10.0;
        t12_f[1428 / 4 + 1] = 0.0;
        t12_f[1428 / 4 + 2] = 0.0;
        t12_f[1428 / 4 + 3] = 20.0;
        t12_f[1520 / 4] = 1.0;

        let cb3_buf = host
            .device
            .newBufferWithLength_options(128, MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe {
            *cb3_buf.contents().as_ptr().cast::<u32>().add(0x14 / 4) = 4;
            *cb3_buf.contents().as_ptr().cast::<f32>().add(0x44 / 4) = 50.0;
        }

        let out_raw = host
            .device
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let tex_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                objc2_metal::MTLPixelFormat::RGBA32Float,
                4,
                MTLResourceOptions::StorageModeShared,
                objc2_metal::MTLTextureUsage::ShaderWrite,
            )
        };
        let out_tex = out_raw
            .newTextureWithDescriptor_offset_bytesPerRow(&tex_desc, 0, 64)
            .unwrap();

        let cmd2 = host.queue.commandBuffer().unwrap();
        let enc = cmd2.computeCommandEncoder().unwrap();
        let args = IrradShadowArgs {
            max_threads: 2,
            mode: 0,
            has_near: 1,
            has_far: 1,
            out_first: 0,
        };
        enc.setComputePipelineState(&pipes.irrad_shadow);
        bind_tlas_resources(&enc, 0, &near_tlas);
        bind_tlas_resources(&enc, 1, &far_tlas);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&idx_buf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&idx_buf), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&t12_buf), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&count_buf), 0, 5);
            enc.setBuffer_offset_atIndex(Some(&t10_buf), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&cb3_buf), 0, 7);
            enc.setTexture_atIndex(Some(&out_tex), 0);
            enc.setBytes_length_atIndex(
                NonNull::from(&args).cast(),
                size_of::<IrradShadowArgs>(),
                8,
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
        assert_eq!(
            cmd2.status(),
            objc2_metal::MTLCommandBufferStatus::Completed
        );

        let out_f =
            unsafe { std::slice::from_raw_parts(out_raw.contents().as_ptr().cast::<f32>(), 16) };
        assert_eq!(
            out_f[0], 0.5,
            "probe 0 missed -> expected 0.5, got {}",
            out_f[0]
        );
        assert_eq!(
            out_f[2 * 4],
            0.0,
            "probe 2 occluded -> expected 0.0, got {}",
            out_f[8]
        );

        // Also verify indirect dispatch path (`max_threads = u32::MAX`, bounded on GPU by `count_buf[mode]`).
        unsafe { std::ptr::write_bytes(out_raw.contents().as_ptr().cast::<u8>(), 0xff, 256) };
        let ind_buf = host
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe {
            let p = ind_buf.contents().as_ptr().cast::<u32>();
            *p.add(0) = 1; // 1 threadgroup * 32 threads (> ray_count = 2)
            *p.add(1) = 1;
            *p.add(2) = 1;
        }
        let cmd3 = host.queue.commandBuffer().unwrap();
        let enc3 = cmd3.computeCommandEncoder().unwrap();
        let args3 = IrradShadowArgs {
            max_threads: u32::MAX,
            mode: 0,
            has_near: 1,
            has_far: 1,
            out_first: 0,
        };
        enc3.setComputePipelineState(&pipes.irrad_shadow);
        bind_tlas_resources(&enc3, 0, &near_tlas);
        bind_tlas_resources(&enc3, 1, &far_tlas);
        unsafe {
            enc3.setBuffer_offset_atIndex(Some(&idx_buf), 0, 2);
            enc3.setBuffer_offset_atIndex(Some(&idx_buf), 0, 3);
            enc3.setBuffer_offset_atIndex(Some(&t12_buf), 0, 4);
            enc3.setBuffer_offset_atIndex(Some(&count_buf), 0, 5);
            enc3.setBuffer_offset_atIndex(Some(&t10_buf), 0, 6);
            enc3.setBuffer_offset_atIndex(Some(&cb3_buf), 0, 7);
            enc3.setTexture_atIndex(Some(&out_tex), 0);
            enc3.setBytes_length_atIndex(
                NonNull::from(&args3).cast(),
                size_of::<IrradShadowArgs>(),
                8,
            );
            enc3.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                &ind_buf,
                0,
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc3.endEncoding();
        cmd3.commit();
        cmd3.waitUntilCompleted();
        assert_eq!(
            cmd3.status(),
            objc2_metal::MTLCommandBufferStatus::Completed
        );
        let out_f3 =
            unsafe { std::slice::from_raw_parts(out_raw.contents().as_ptr().cast::<f32>(), 16) };
        assert_eq!(
            out_f3[0], 0.5,
            "indirect probe 0 missed -> expected 0.5, got {}",
            out_f3[0]
        );
        assert_eq!(
            out_f3[2 * 4],
            0.0,
            "indirect probe 2 occluded -> expected 0.0, got {}",
            out_f3[8]
        );
        assert!(
            out_f3[1 * 4].is_nan(),
            "probe 1 untouched by tid >= ray_count"
        );

        rt_accel::mapping_replaced(near_va as usize, 64);
        rt_accel::mapping_replaced(far_va as usize, 64);
        rt_accel::mapping_replaced(blas_va as usize, 64);
    }

    fn f32_from_f16_bits(h: u16) -> f32 {
        let s = (u32::from(h & 0x8000)) << 16;
        let e = (h >> 10) & 0x1f;
        let m = h & 0x3ff;
        if e == 0 {
            if m == 0 {
                return f32::from_bits(s);
            }
            let mut val = f32::from(m) / 1024.0 * 2.0f32.powi(-14);
            if s != 0 {
                val = -val;
            }
            return val;
        }
        if e == 31 {
            return f32::from_bits(s | 0x7f80_0000 | (u32::from(m) << 13));
        }
        f32::from_bits(s | ((u32::from(e) + 112) << 23) | (u32::from(m) << 13))
    }
}
