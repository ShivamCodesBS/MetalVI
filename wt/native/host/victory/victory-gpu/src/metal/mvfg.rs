//! Native Metal 2× / 3× / 4× Motion-Vector Frame Generation (`XH_GPU_FRAMEGEN=mvfg2x|mvfg3x|mvfg4x`).
//!
//! Ported from `larpcity/larp` (`crates/larp-gpu/src/mvfg.hlsl`), originally tuned against
//! real frames of the title. Runs entirely on Apple Silicon Metal compute shaders using
//! the title's render-resolution depth and motion vectors captured at `Op::Upscale` together
//! with the HUD-free 3D scene frames `(prev_scene, curr_scene)`.
//!
//! Unlike `MTLFXFrameInterpolator` (which only produces `t = 0.5`), MVFG generates arbitrary
//! fractional timestamps `t = k / factor` (`k = 1..factor`):
//! - `mvfg2x`: `t = 1/2` (2× displayed FPS)
//! - `mvfg3x`: `t = 1/3, 2/3` (3× displayed FPS)
//! - `mvfg4x`: `t = 1/4, 2/4, 3/4` (4× displayed FPS)
//!
//! Capri composites the crisp 4K Plane 1 HUD over each generated scene in `present.rs`,
//! so `mvfg.hlsl`'s pass 7 (`interface`) is not needed.

use std::ptr::NonNull;
use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLPixelFormat, MTLResource,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::record::Upscale;
use super::{Host, Shared, Texture};

const SCENE_FORMAT: MTLPixelFormat = MTLPixelFormat::BGRA8Unorm;
const PYRAMID_LEVELS: usize = 7;
/// Maximum generated intermediate frames per real frame (`larpcity/larp` `MOST = 5`, up to 6×).
pub(crate) const MAX_GENERATED: usize = 5;

const F_DEPTH_INVERTED: u32 = 1;
const F_HDR: u32 = 2;
const F_SHOW_B: u32 = 4;
const F_NOGAP: u32 = 8;
const F_NOEDGE: u32 = 16;
const F_NOSHADE: u32 = 32;
const F_NOCORE: u32 = 64;
const F_NOBOTH: u32 = 128;
const F_MVFLIP: u32 = 256;
const F_NOFRINGE: u32 = 0x8000_0000;

/// Optional runtime override `XH_GPU_MVFG_OFF` / `XH_GPU_MVFG_FLAGS`
/// (`mvflip,noedge,nogap,noshade,nocore,noboth,nofringe`, matching `larpcity/larp` `LARP_MVFG_OFF`).
fn extra_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let raw = std::env::var("XH_GPU_MVFG_OFF")
            .or_else(|_| std::env::var("XH_GPU_MVFG_FLAGS"))
            .unwrap_or_default();
        let mut f = 0u32;
        for tok in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
            match tok.as_str() {
                "mvflip" => f |= F_MVFLIP,
                "noedge" => f |= F_NOEDGE,
                "nogap" => f |= F_NOGAP,
                "noshade" => f |= F_NOSHADE,
                "nocore" => f |= F_NOCORE,
                "noboth" => f |= F_NOBOTH,
                "nofringe" => f |= F_NOFRINGE,
                _ => {}
            }
        }
        if f != 0 {
            tracing::info!(flags = format_args!("{f:#x}"), "MVFG: rules overridden via env ({raw})");
        }
        f
    })
}

/// Computes the active top-left render subrect `(rw, rh)` for MVFG, honoring dynamic
/// resolution (`up.render`) while clamping to the backing texture dimensions.
pub(crate) fn effective_render_size(render: [u32; 2], tex_w: usize, tex_h: usize) -> (usize, usize) {
    let w = if render[0] > 0 { (render[0] as usize).min(tex_w) } else { tex_w }.max(1);
    let h = if render[1] > 0 { (render[1] as usize).min(tex_h) } else { tex_h }.max(1);
    (w, h)
}

/// Converts FSR's motion-vector scale into render-pixel units for MVFG.
/// When `context_flags & (1 << 1)` (display-size motion) is set, divides by `osz / rsz`.
pub(crate) fn effective_vscale(up: &Upscale, rsz: (usize, usize), osz: (usize, usize)) -> [f32; 2] {
    let (_, mut s) = super::framegen::motion_and_jitter(up);
    if up.context_flags & (1 << 1) != 0 && osz.0 > 0 && osz.1 > 0 {
        s[0] *= rsz.0 as f32 / osz.0 as f32;
        s[1] *= rsz.1 as f32 / osz.1 as f32;
    }
    if !s[0].is_finite() { s[0] = 1.0; }
    if !s[1].is_finite() { s[1] = 1.0; }
    s
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    rsz: [u32; 2],
    rsz_a: [u32; 2],
    osz: [u32; 2],
    vscale: [f32; 2],
    vscale_a: [f32; 2],
    t: f32,
    flags: u32,
    nearp: f32,
    farp: f32,
}

const MVFG_SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Constants {
    uint2 rsz;
    uint2 rszA;
    uint2 osz;
    float2 vscale;
    float2 vscaleA;
    float t;
    uint flags;
    float nearp;
    float farp;
};

constant uint F_DEPTH_INVERTED = 1u;
constant uint F_HDR            = 2u;
constant uint F_SHOW_B         = 4u;
constant uint F_NOGAP          = 8u;
constant uint F_NOEDGE         = 16u;
constant uint F_NOSHADE        = 32u;
constant uint F_NOCORE         = 64u;
constant uint F_NOBOTH         = 128u;
constant uint F_MVFLIP         = 256u;
constant uint F_NOFRINGE       = 0x80000000u;

inline float rz_of(float d, uint flags) {
    return (flags & F_DEPTH_INVERTED) != 0u ? d : (1.0 - d);
}

inline float meters(float rz, float nearp, float farp) {
    const float n = min(nearp, farp);
    const float f = max(nearp, farp);
    const float far_inf = n / max(rz, 1e-9);
    const float finite = n * f / (n + max(rz, 0.0) * (f - n));
    return rz <= 0.0 ? 1e5 : ((f > 1e6 || f <= n) ? far_inf : finite);
}

inline bool mv_is_valid(float2 m, uint2 rsz) {
    if (!all(isfinite(m))) {
        return false;
    }
    // Reject engine sentinel / unrendered motion vectors (e.g. RAGE writes +/-10000.0
    // into cutscene letterbox bars and unrendered regions). Uses squared length to avoid sqrt.
    const float sentinel_lim = 0.75 * float(max(rsz.x, rsz.y));
    return dot(m, m) <= sentinel_lim * sentinel_lim;
}

inline float2 mv_decode(float2 m, uint2 rsz, uint flags, thread bool &valid) {
    if (!all(isfinite(m))) {
        valid = false;
        return float2(0.0, 0.0);
    }
    const float dim = float(max(rsz.x, rsz.y));
    const float len2 = dot(m, m);
    const float sentinel_lim = 0.75 * dim;
    if (len2 > sentinel_lim * sentinel_lim) {
        valid = false;
        return float2(0.0, 0.0);
    }
    valid = true;
    const float max_mv = 0.35 * dim;
    if (len2 > max_mv * max_mv) {
        m *= (max_mv * rsqrt(len2));
    }
    return (flags & F_MVFLIP) != 0u ? -m : m;
}

inline float2 mv_of(texture2d<float, access::read> tex, int2 q, float2 s, uint2 rsz, uint flags) {
    bool valid = false;
    return mv_decode(tex.read(uint2(q)).xy * s, rsz, flags, valid);
}

inline float rzB_at(texture2d<float, access::read> depthB, int2 q, uint2 rsz, uint flags) {
    int2 c = clamp(q, int2(0, 0), int2(rsz) - 1);
    return rz_of(depthB.read(uint2(c)).x, flags);
}

inline float rzA_at(texture2d<float, access::read> depthA, int2 q, uint2 rszA, uint flags) {
    int2 c = clamp(q, int2(0, 0), int2(rszA) - 1);
    return rz_of(depthA.read(uint2(c)).x, flags);
}

inline float2 mB_at(texture2d<float, access::read> mvB, int2 q, uint2 rsz, float2 vscale, uint flags) {
    int2 c = clamp(q, int2(0, 0), int2(rsz) - 1);
    return mv_of(mvB, c, vscale, rsz, flags);
}

inline float2 mA_at(texture2d<float, access::read> mvA, int2 q, uint2 rszA, float2 vscaleA, uint flags) {
    int2 c = clamp(q, int2(0, 0), int2(rszA) - 1);
    return mv_of(mvA, c, vscaleA, rszA, flags);
}

// Pass 1: dilate B's motion by nearest depth + object-edge disambiguation
// Fast path: reads each 3x3 neighbor once, tracks min depth inline, and skips
// the outer 8-tap silhouette ring on flat interior pixels (~85%+ of the frame).
kernel void mvfg_prep(
    constant Constants &C [[buffer(0)]],
    texture2d<float, access::read> depthB [[texture(0)]],
    texture2d<float, access::read> mvB [[texture(1)]],
    texture2d<float, access::write> dil [[texture(2)]],
    uint2 id [[thread_position_in_grid]])
{
    const int2 o = int2(id);
    if (o.x >= int(C.rsz.x) || o.y >= int(C.rsz.y)) return;

    // If this pixel itself holds a sentinel/invalid motion vector (e.g. cutscene letterbox
    // bar cleared to +/-10000 with near depth), emit an invalid dil entry so it never
    // scatters across the image or dilates into adjacent scene edges.
    bool center_valid = false;
    const float2 center_m = mv_decode(mvB.read(id).xy * C.vscale, C.rsz, C.flags, center_valid);
    if (!center_valid) {
        dil.write(float4(0.0, 0.0, 0.0, 0.0), id);
        return;
    }

    const int2 max_c = int2(C.rsz) - 1;
    const float center_d = rz_of(depthB.read(id).x, C.flags);
    float bd = center_d;
    float2 bm = center_m;
    float fd = 1e30;
    float2 fm = float2(0.0, 0.0);

    // 3x3 inner ring: single texture read per tap (reuses center tap).
    float2 inner_m[9];
    float inner_d[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 m;
            float d;
            bool ok;
            if (dx == 0 && dy == 0) {
                m = center_m;
                d = center_d;
                ok = true;
            } else {
                const int2 q = clamp(o + int2(dx, dy), int2(0, 0), max_c);
                m = mv_decode(mvB.read(uint2(q)).xy * C.vscale, C.rsz, C.flags, ok);
                d = rz_of(depthB.read(uint2(q)).x, C.flags);
                if (ok && d > bd) {
                    bd = d;
                    bm = m;
                }
                const float dc = max(d, 0.0);
                if (dc < fd) {
                    fd = dc;
                    fm = m;
                }
            }
            inner_m[idx] = m;
            inner_d[idx] = d;
            ++idx;
        }
    }

    if (bd > 0.0 && (C.flags & F_NOEDGE) == 0u) {
        const float zn = meters(bd, C.nearp, C.farp);
        // Only sample the outer radius-2 ring when a depth discontinuity exists nearby.
        float zf = meters(fd, C.nearp, C.farp);
        if (zf > zn * 1.2 + 0.1) {
            const int2 DIRS[8] = {
                int2(2, 0), int2(2, 2), int2(0, 2), int2(-2, 2),
                int2(-2, 0), int2(-2, -2), int2(0, -2), int2(2, -2)
            };
            float2 outer_m[8];
            float outer_d[8];
            for (int i = 0; i < 8; ++i) {
                const int2 q = clamp(o + DIRS[i], int2(0, 0), max_c);
                bool ok = false;
                outer_m[i] = mv_decode(mvB.read(uint2(q)).xy * C.vscale, C.rsz, C.flags, ok);
                outer_d[i] = rz_of(depthB.read(uint2(q)).x, C.flags);
                const float dc = max(outer_d[i], 0.0);
                if (dc < fd) {
                    fd = dc;
                    fm = outer_m[i];
                }
            }
            const float thresh = bd * 0.9;
            float best2 = -1.0;
            for (int j = 0; j < 9; ++j) {
                if (inner_d[j] > thresh) {
                    const float2 diff = inner_m[j] - fm;
                    const float e2 = dot(diff, diff);
                    if (e2 > best2) {
                        best2 = e2;
                        bm = inner_m[j];
                    }
                }
            }
            for (int j = 0; j < 8; ++j) {
                if (outer_d[j] > thresh) {
                    const float2 diff = outer_m[j] - fm;
                    const float e2 = dot(diff, diff);
                    if (e2 > best2) {
                        best2 = e2;
                        bm = outer_m[j];
                    }
                }
            }
        }
    }
    dil.write(float4(bm, max(bd, 0.0), 1.0), id);
}

// Pass 0: clear keys buffer and pyramid level 0
kernel void mvfg_clear(
    constant Constants &C [[buffer(0)]],
    device uint *keys [[buffer(1)]],
    texture2d<float, access::write> lvl0 [[texture(0)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= C.rsz.x || id.y >= C.rsz.y) return;
    keys[id.y * C.rsz.x + id.x] = 0u;
    lvl0.write(float4(0.0), id);
}

inline uint scatter_key(float4 v) {
    uint key = 1u;
    if (v.z > 0.0) {
        const int q = max(int(floor((log2(v.z) + 40.0) * 3.8018)), 0);
        key = ((uint(q) << 8) | uint(255 - min(int(length(v.xy)), 255))) + 1u;
    }
    return key;
}

// Pass 2: scatter keys (2x2 footprint, atomic max selects nearest)
kernel void mvfg_scatter_keys(
    constant Constants &C [[buffer(0)]],
    device atomic_uint *keys [[buffer(1)]],
    device const uint *cut_flag [[buffer(2)]],
    texture2d<float, access::read> dil [[texture(0)]],
    uint2 id [[thread_position_in_grid]])
{
    if (cut_flag[0] != 0u) return;
    const int2 o = int2(id);
    if (o.x >= int(C.rsz.x) || o.y >= int(C.rsz.y)) return;
    const float4 v = dil.read(id);
    if (v.w < 0.5) return;
    const uint key = scatter_key(v);
    const float2 pos = float2(o) + (1.0 - C.t) * v.xy;
    const int2 f = int2(floor(pos));
    for (int j = 0; j < 4; ++j) {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(C.rsz.x) || q.y >= int(C.rsz.y)) continue;
        const uint idx = uint(q.y) * C.rsz.x + uint(q.x);
        atomic_fetch_max_explicit(&keys[idx], key, memory_order_relaxed);
    }
}

// Pass 3: scatter motion winners into pyramid level 0
kernel void mvfg_scatter_motion(
    constant Constants &C [[buffer(0)]],
    device const uint *keys [[buffer(1)]],
    device const uint *cut_flag [[buffer(2)]],
    texture2d<float, access::read> dil [[texture(0)]],
    texture2d<float, access::write> lvl0 [[texture(1)]],
    uint2 id [[thread_position_in_grid]])
{
    if (cut_flag[0] != 0u) return;
    const int2 o = int2(id);
    if (o.x >= int(C.rsz.x) || o.y >= int(C.rsz.y)) return;
    const float4 v = dil.read(id);
    if (v.w < 0.5) return;
    const uint key = scatter_key(v);
    const float2 pos = float2(o) + (1.0 - C.t) * v.xy;
    const int2 f = int2(floor(pos));
    const float4 out_v = float4(v.xy, v.z, 1.0);
    for (int j = 0; j < 4; ++j) {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(C.rsz.x) || q.y >= int(C.rsz.y)) continue;
        const uint idx = uint(q.y) * C.rsz.x + uint(q.x);
        if (keys[idx] == key) {
            lvl0.write(out_v, uint2(q));
        }
    }
}

// Pass 4: pyramid down (each coarse cell takes its farthest valid child)
kernel void mvfg_pyr_down(
    texture2d<float, access::read> fine [[texture(0)]],
    texture2d<float, access::write> coarse [[texture(1)]],
    uint2 id [[thread_position_in_grid]])
{
    const uint sw = fine.get_width();
    const uint sh = fine.get_height();
    const uint dw = coarse.get_width();
    const uint dh = coarse.get_height();
    if (id.x >= dw || id.y >= dh) return;

    float4 best = float4(0.0);
    float bd = 1e30;
    for (int j = 0; j < 4; ++j) {
        const uint2 q = id * 2u + uint2(uint(j & 1), uint(j >> 1));
        if (q.x >= sw || q.y >= sh) continue;
        const float4 v = fine.read(q);
        if (v.w > 0.5 && v.z < bd) {
            bd = v.z;
            best = v;
        }
    }
    coarse.write(best, id);
}

// Pass 5: pyramid up (a hole takes its parent)
kernel void mvfg_pyr_up(
    texture2d<float, access::read_write> fine [[texture(0)]],
    texture2d<float, access::read> coarse [[texture(1)]],
    uint2 id [[thread_position_in_grid]])
{
    const uint fw = fine.get_width();
    const uint fh = fine.get_height();
    const uint pw = coarse.get_width();
    const uint ph = coarse.get_height();
    if (id.x >= fw || id.y >= fh) return;
    if (fine.read(id).w > 0.5) return;
    const uint2 pq = min(id / 2u, uint2(pw - 1u, ph - 1u));
    const float4 p = coarse.read(pq);
    if (p.w > 0.5) {
        fine.write(float4(p.xyz, 1.0), id);
    }
}

inline float3 pq_encode(float3 lin) {
    const float3 y = pow(max(lin * (80.0 / 10000.0), 0.0), 0.1593017578);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}

inline float3 pq_decode(float3 e) {
    const float3 p = pow(max(e, 0.0), 1.0 / 78.84375);
    return pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578) * (10000.0 / 80.0);
}

inline float4 enc_255(float4 c, uint flags) {
    return (flags & F_HDR) != 0u ? float4(pq_encode(c.rgb) * 255.0, c.a) : c * 255.0;
}

inline float4 out_of_255(float3 c, float a, uint flags) {
    if ((flags & F_HDR) != 0u) {
        return float4(pq_decode(c / 255.0), a);
    }
    return float4(saturate(c / 255.0), saturate(a / 255.0));
}

inline float4 fetch_255(texture2d<float, access::sample> s, int2 q, uint2 osz, uint flags) {
    int2 c = clamp(q, int2(0, 0), int2(osz) - 1);
    return enc_255(s.read(uint2(c)), flags);
}

inline float4 bilinear_255(texture2d<float, access::sample> s, sampler lin, float2 q, uint2 osz, uint flags) {
    const float2 lim = float2(osz);
    const float2 qc = clamp(q, float2(0.5), max(lim - float2(0.5), float2(0.5)));
    return enc_255(s.sample(lin, qc / lim, level(0.0)), flags);
}

inline float3 lp5(texture2d<float, access::sample> s, float2 q, uint2 osz, uint flags) {
    const int2 c = int2(q);
    float3 a = float3(0.0);
    for (int k = 0; k < 5; ++k) {
        const int2 off = k == 0 ? int2(0, 0) : int2((k & 1) != 0 ? 8 : -8, k > 2 ? 8 : -8);
        a += fetch_255(s, c + off, osz, flags).rgb;
    }
    return a / 5.0;
}

inline bool near_edge(
    bool inA_,
    int2 q,
    float zP,
    texture2d<float, access::read> depthA,
    texture2d<float, access::read> depthB,
    constant Constants &C)
{
    for (int k = 0; k < 4; ++k) {
        const int2 n = q + (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1));
        float d = inA_ ? rzA_at(depthA, n, C.rszA, C.flags) : rzB_at(depthB, n, C.rsz, C.flags);
        if (meters(d, C.nearp, C.farp) < zP * 0.8 - 0.1) return true;
    }
    return false;
}

// Cutscene / hard shot-cut detector: samples a 16x16 grid across frameA and frameB.
// If >= 60% of sampled pixels jumped by > 42/255 luma, sets cut_flag[0] = 1 so
// mvfg_resolve outputs clean frameB instead of smearing or flickering across cuts
// where the title did not set `reset`.
kernel void mvfg_cut_check(
    constant Constants &C [[buffer(0)]],
    device uint *cut_flag [[buffer(1)]],
    texture2d<float, access::sample> frameA [[texture(0)]],
    texture2d<float, access::sample> frameB [[texture(1)]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint big_diffs;
    if (lid.x == 0u && lid.y == 0u) {
        atomic_store_explicit(&big_diffs, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sample interior (15%..85% vertically to avoid cutscene letterbox bars).
    const float2 uv = float2((float(lid.x) + 0.5) / 16.0, 0.15 + 0.70 * ((float(lid.y) + 0.5) / 16.0));
    const uint2 p = clamp(uint2(uv * float2(C.osz)), uint2(0u), C.osz - 1u);
    const float3 a = enc_255(frameA.read(p), C.flags).rgb;
    const float3 b = enc_255(frameB.read(p), C.flags).rgb;
    const float3 d = abs(a - b);
    const float mx = max(d.r, max(d.g, d.b));
    if (mx > 30.0) {
        atomic_fetch_add_explicit(&big_diffs, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid.x == 0u && lid.y == 0u) {
        cut_flag[0] = (atomic_load_explicit(&big_diffs, memory_order_relaxed) >= 120u) ? 1u : 0u;
    }
}

// Pass 6: resolve generated frame at time t
kernel void mvfg_resolve(
    constant Constants &C [[buffer(0)]],
    device const uint *keys [[buffer(1)]],
    device const uint *cut_flag [[buffer(2)]],
    texture2d<float, access::sample> frameA [[texture(0)]],
    texture2d<float, access::sample> frameB [[texture(1)]],
    texture2d<float, access::read> depthB [[texture(2)]],
    texture2d<float, access::read> mvB [[texture(3)]],
    texture2d<float, access::read> depthA [[texture(4)]],
    texture2d<float, access::read> mvA [[texture(5)]],
    texture2d<float, access::read> lvl0 [[texture(6)]],
    texture2d<float, access::write> outImg [[texture(7)]],
    sampler linearClamp [[sampler(0)]],
    uint2 id [[thread_position_in_grid]])
{
    const int2 p = int2(id);
    if (p.x >= int(C.osz.x) || p.y >= int(C.osz.y)) return;
    if ((C.flags & F_SHOW_B) != 0u || cut_flag[0] != 0u) {
        outImg.write(frameB.read(id), id);
        return;
    }
    // Cutscene letterbox bar guard: if both frames are solid black here (top/bottom
    // letterbox bars), keep pure black without warping scene pixels into the bar.
    const float4 a0_pre = fetch_255(frameA, p, C.osz, C.flags);
    const float4 b0_pre = fetch_255(frameB, p, C.osz, C.flags);
    const bool in_bar_zone = (float(p.y) < float(C.osz.y) * 0.14) || (float(p.y) > float(C.osz.y) * 0.86);
    if (in_bar_zone && max(a0_pre.r, max(a0_pre.g, a0_pre.b)) < 1.5 && max(b0_pre.r, max(b0_pre.g, b0_pre.b)) < 1.5) {
        outImg.write(float4(0.0, 0.0, 0.0, 1.0), id);
        return;
    }

    const float2 sc = float2(C.osz) / float2(C.rsz);
    const float2 scA = float2(C.osz) / float2(C.rszA);
    const int2 r = clamp(int2(float2(p) / sc), int2(0, 0), int2(C.rsz) - 1);
    float4 v = lvl0.read(uint2(r));
    if (v.w < 0.5) {
        v = float4(mB_at(mvB, r, C.rsz, C.vscale, C.flags), rzB_at(depthB, r, C.rsz, C.flags), 1.0);
    }

    const bool hole = keys[uint(r.y) * C.rsz.x + uint(r.x)] == 0u;
    bool offB = false;
    if (hole && (C.flags & F_NOCORE) == 0u) {
        float2 M = v.xy;
        const float2 pr = (float2(p) + 0.5) / sc;
        const float2 rlim = float2(C.rsz);
        for (int it = 0; it < 4 && !offB; ++it) {
            const float2 d = (1.0 - C.t) * M;
            float2 q = pr - d;
            const bool out_ = !(all(q >= float2(0.0)) && all(q < rlim));
            if (out_) {
                float s = 1.0;
                if (q.x < 0.5) s = min(s, (pr.x - 0.5) / max(d.x, 1e-3));
                if (q.x > rlim.x - 0.5) s = min(s, (pr.x - (rlim.x - 0.5)) / min(d.x, -1e-3));
                if (q.y < 0.5) s = min(s, (pr.y - 0.5) / max(d.y, 1e-3));
                if (q.y > rlim.y - 0.5) s = min(s, (pr.y - (rlim.y - 0.5)) / min(d.y, -1e-3));
                q = pr - max(s, 0.0) * d;
            }
            const int2 iq = clamp(int2(q), int2(0, 0), int2(C.rsz) - 1);
            const float2 n = mB_at(mvB, iq, C.rsz, C.vscale, C.flags);
            if (out_ && length(n - M) < 0.25 * length(M) + 2.0) {
                offB = true;
                v.xyz = float3(n, rzB_at(depthB, iq, C.rsz, C.flags));
            }
            M = n;
        }
    }

    if (hole && !offB && (C.flags & F_NOGAP) == 0u) {
        float2 cm = v.xy;
        float3 best = v.xyz;
        float3 near_ = v.xyz;
        float best_z = -1.0;
        float near_r = 1e30;
        for (int it = 0; it < 5; ++it) {
            const float2 q = ((float2(p) + 0.5) / sc + C.t * cm) * (sc / scA);
            const bool in_ = all(q >= float2(0.0)) && all(q < float2(C.rszA));
            const int2 iq = clamp(int2(q), int2(0, 0), int2(C.rszA) - 1);
            const float2 am = mA_at(mvA, iq, C.rszA, C.vscaleA, C.flags);
            const float ad = rzA_at(depthA, iq, C.rszA, C.flags);
            const float rr = length(am - cm);
            if (in_ && rr < near_r) {
                near_r = rr;
                near_ = float3(cm, ad);
            }
            const float mz = meters(ad, C.nearp, C.farp);
            if (in_ && rr < max(2.0, 0.25 * length(cm)) && mz > best_z) {
                best_z = mz;
                best = float3(cm, ad);
            }
            cm = am;
        }
        v.xyz = best_z >= 0.0 ? best : near_;
    }

    const float2 m = v.xy * sc;
    const float2 c = float2(p) + 0.5;
    const float2 qA = c + C.t * m;
    const float2 qB = c - (1.0 - C.t) * m;
    const float4 cA = bilinear_255(frameA, linearClamp, qA, C.osz, C.flags);
    const float4 cB = bilinear_255(frameB, linearClamp, qB, C.osz, C.flags);
    const float2 lim = float2(C.osz);
    const bool inA = all(qA >= float2(0.0)) && all(qA < lim);
    const bool inB = all(qB >= float2(0.0)) && all(qB < lim);
    bool visA = inA;
    float softA = 1.0;
    float2 mA_land = float2(1e4, 1e4);
    const bool visB0 = !hole && inB;

    // Prevent cutscene letterbox black bars from bleeding/flickering into scene pixels.
    const float b0_luma = max(b0_pre.r, max(b0_pre.g, b0_pre.b));
    if (b0_luma > 4.0) {
        if (visA && (qA.y < lim.y * 0.14 || qA.y > lim.y * 0.86) && max(cA.r, max(cA.g, cA.b)) < 1.5) {
            visA = false;
        }
    }

    const float zP = meters(v.z, C.nearp, C.farp);
    if (visA) {
        const int2 ra = clamp(int2(qA / scA), int2(0, 0), int2(C.rszA) - 1);
        mA_land = mA_at(mvA, ra, C.rszA, C.vscaleA, C.flags);
        const float zA = meters(rzA_at(depthA, ra, C.rszA, C.flags), C.nearp, C.farp);
        const float far_k = (C.flags & F_NOCORE) == 0u ? length(m) / 150.0 : 0.0;
        visA = zA > zP * 0.97 - 0.05 && zA < zP * (1.3 + far_k) + 1.0;
        if (visA && visB0) {
            const float lim_m = max(4.0, 0.6 * length(v.xy));
            softA = 1.0 - saturate((length(mA_land - v.xy) - lim_m) / (0.5 * lim_m));
        }
    }

    bool visB = visB0;
    if (b0_luma > 4.0 && visB && (qB.y < lim.y * 0.14 || qB.y > lim.y * 0.86) && max(cB.r, max(cB.g, cB.b)) < 1.5) {
        visB = false;
    }
    if (visA && visB && (C.flags & F_NOFRINGE) == 0u) {
        const bool eA = near_edge(true, int2(qA / scA), zP, depthA, depthB, C);
        const bool eB = near_edge(false, int2(qB / sc), zP, depthA, depthB, C);
        if (eA && !eB) visA = false;
        else if (eB && !eA) visB = false;
    }

    const float few = (C.flags & F_NOCORE) == 0u ? 200.0 : 48.0;
    const float fA = saturate(min(min(qA.x, lim.x - qA.x), min(qA.y, lim.y - qA.y)) / few);
    const float fB = saturate(min(min(qB.x, lim.x - qB.x), min(qB.y, lim.y - qB.y)) / few);
    const float shA = visA ? (1.0 - C.t) * softA * max(fA, 0.02) : 0.0;
    const float shB = visB ? C.t * max(fB, 0.02) : 0.0;
    const float wNone = inA != inB ? (inA ? 1.0 : 0.0) : (1.0 - C.t);
    const float wA = (shA + shB) > 0.0 ? shA / (shA + shB) : wNone;
    float4 o = cA * wA + cB * (1.0 - wA);

    // Reuse the unwarped reads from the letterbox guard instead of re-fetching frameA/frameB.
    const float4 a0 = a0_pre;
    const float4 b0 = b0_pre;
    const float3 dd = abs(a0.rgb - b0.rgb);
    const float du = max(dd.r, max(dd.g, dd.b));
    const float3 dwv = abs(cA.rgb - cB.rgb);
    const float dw = max(dwv.r, max(dwv.g, dwv.b));

    if ((C.flags & F_NOSHADE) == 0u) {
        bool want = false;
        float kdis = 1.0;
        if (visA && visB && wA > 0.05 && wA < 0.95 && (C.flags & (F_NOCORE | F_NOBOTH)) == 0u) {
            kdis = saturate((dw - 10.0) / 10.0);
            if (min(fA, fB) < 1.0) {
                kdis = max(kdis, saturate((abs(wA - 0.5) * 2.0 - 0.1) / 0.8));
            }
            want = kdis > 0.0;
        } else if (wA <= 0.05 && !hole && inA && inB) {
            want = length(mA_land) * sc.x < 16.0;
        } else if (wA >= 0.95 && hole && inA) {
            want = !inB;
            if (inB) {
                const float2 mBq = mB_at(mvB, int2(qB / sc), C.rsz, C.vscale, C.flags);
                want = length(mBq - v.xy) < 0.35 * length(v.xy) + 2.0;
                if (!want && (C.flags & F_NOCORE) == 0u) {
                    const float2 u = c - (1.0 - C.t) * mBq * sc;
                    want = !(all(u >= float2(0.0)) && all(u < lim));
                }
            }
        }
        if (want) {
            const float3 A0 = lp5(frameA, float2(p), C.osz, C.flags);
            const float3 B0 = lp5(frameB, float2(p), C.osz, C.flags);
            const float3 d0 = abs(A0 - B0);
            const float kst = kdis * (1.0 - saturate((max(d0.r, max(d0.g, d0.b)) - 6.0) / 6.0));
            if (kst > 0.0 && (C.flags & F_NOCORE) == 0u) {
                o.rgb = mix(o.rgb, a0.rgb * (1.0 - C.t) + b0.rgb * C.t, kst);
            } else if (kst > 0.0) {
                const float3 Aw = lp5(frameA, qA, C.osz, C.flags);
                const float3 Bw = lp5(frameB, qB, C.osz, C.flags);
                o.rgb = clamp(o.rgb + kst * ((A0 * (1.0 - C.t) + B0 * C.t) - (Aw * wA + Bw * (1.0 - wA))), 0.0, 255.0);
            }
        }
    }

    if (offB && inA && length(mA_land) * sc.x < 24.0 && length(mA_land - v.xy) > 0.6 * length(v.xy)) {
        o = a0 * (1.0 - C.t) + b0 * C.t;
    }

    bool thin = false;
    if (visA && visB && (du < 2.5 || (du < 0.25 * dw && du < 24.0 && dw > 48.0))) {
        const float dA0 = rzA_at(depthA, int2(float2(p) / scA), C.rszA, C.flags);
        const float z0 = min(meters(dA0, C.nearp, C.farp), meters(rzB_at(depthB, r, C.rsz, C.flags), C.nearp, C.farp));
        thin = z0 > 15.0 && zP < z0 * 0.9;
    }
    bool text_here = false;
    if (du < 2.5 && dot(m, m) > 4.0 && !thin) {
        int ns = 0;
        for (int k = 0; k < 4; ++k) {
            const int2 n = p + (k == 0 ? int2(2, 0) : k == 1 ? int2(-2, 0) : k == 2 ? int2(0, 2) : int2(0, -2));
            const float3 dn = abs(fetch_255(frameA, n, C.osz, C.flags).rgb - fetch_255(frameB, n, C.osz, C.flags).rgb);
            ns += max(dn.r, max(dn.g, dn.b)) < 2.5 ? 1 : 0;
        }
        text_here = ns >= 3;
    }
    if (text_here) {
        o = (a0 + b0) * 0.5;
    } else if (visA && visB && !thin) {
        if (du < 0.25 * dw && du < 24.0 && dw > 48.0) {
            o = a0 * (1.0 - C.t) + b0 * C.t;
        }
    }

    // Disocclusion / double-image ghost suppression: when both warped samples disagree
    // strongly (common on fast-moving limbs at 8-15 real FPS), bias cleanly toward the
    // closer-in-time frame instead of averaging mismatched foreground + background colors.
    if (visA && visB && dw > 40.0) {
        const float ghost_k = saturate((dw - 40.0) / 40.0);
        const float4 prefer = (C.t >= 0.5) ? cB : cA;
        o = mix(o, prefer, ghost_k * 0.85);
    }

    if (!all(isfinite(o.rgb))) {
        o = a0 * (1.0 - C.t) + b0 * C.t;
    }

    outImg.write(out_of_255(o.rgb, b0.a, C.flags), id);
}

// Pass 7: interface composite (puts HUD/interface back over a generated frame)
kernel void mvfg_interface(
    constant Constants &C [[buffer(0)]],
    texture2d<float, access::read> shownTex [[texture(0)]],
    texture2d<float, access::read> bareTex [[texture(1)]],
    texture2d<float, access::read_write> outImg [[texture(2)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= C.osz.x || id.y >= C.osz.y) return;
    const float4 shown = shownTex.read(id);
    const float3 bare = bareTex.read(id).rgb;
    const float3 d = abs(shown.rgb - bare);
    float w = max(d.r, max(d.g, d.b));
    if ((C.flags & F_HDR) != 0u) {
        w /= max(1.0, max(max(shown.r, max(shown.g, shown.b)), max(bare.r, max(bare.g, bare.b))));
    }
    w = saturate(w * 64.0);
    if (w > 0.0) {
        outImg.write(mix(outImg.read(id), shown, w), id);
    }
}
"#;

struct Pipelines {
    prep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    clear: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    scatter_keys: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    scatter_motion: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pyr_down: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pyr_up: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    cut_check: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    resolve: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[allow(dead_code)]
    interface: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}
// SAFETY: Metal compute pipeline and sampler states are immutable and thread-safe.
unsafe impl Send for Pipelines {}
unsafe impl Sync for Pipelines {}

fn pipelines(host: &Host) -> Option<&'static Pipelines> {
    static PIPES: OnceLock<Option<Pipelines>> = OnceLock::new();
    PIPES
        .get_or_init(|| {
            let library = match host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(MVFG_SHADERS), None)
            {
                Ok(lib) => lib,
                Err(e) => {
                    tracing::error!(
                        error = %e.localizedDescription(),
                        "XH_GPU_FRAMEGEN=mvfg: compute shaders failed to compile"
                    );
                    #[cfg(test)]
                    eprintln!("MVFG shader compile error: {}", e.localizedDescription());
                    return None;
                }
            };
            let make = |name: &str| {
                let f = library.newFunctionWithName(&NSString::from_str(name))?;
                host.device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| {
                        tracing::error!(name, error = %e.localizedDescription(), "XH_GPU_FRAMEGEN=mvfg: compute pipeline failed");
                    })
                    .ok()
            };
            let samp_desc = MTLSamplerDescriptor::new();
            samp_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
            samp_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
            samp_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
            samp_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
            Some(Pipelines {
                prep: make("mvfg_prep")?,
                clear: make("mvfg_clear")?,
                scatter_keys: make("mvfg_scatter_keys")?,
                scatter_motion: make("mvfg_scatter_motion")?,
                pyr_down: make("mvfg_pyr_down")?,
                pyr_up: make("mvfg_pyr_up")?,
                cut_check: make("mvfg_cut_check")?,
                resolve: make("mvfg_resolve")?,
                interface: make("mvfg_interface")?,
                sampler: host.device.newSamplerStateWithDescriptor(&samp_desc)?,
            })
        })
        .as_ref()
}

/// Persistent GPU scratch textures & outputs owned by `framegen::State` for MVFG.
pub(crate) struct Resources {
    rsz: (usize, usize),
    osz: (usize, usize),
    dil: Option<Texture>,
    keys: Option<Shared<ProtocolObject<dyn MTLBuffer>>>,
    cut_flag: Option<Shared<ProtocolObject<dyn MTLBuffer>>>,
    lvl: [Option<Texture>; PYRAMID_LEVELS],
    outputs: [Option<Texture>; MAX_GENERATED],
}

impl Resources {
    pub(crate) const fn new() -> Self {
        Self {
            rsz: (0, 0),
            osz: (0, 0),
            dil: None,
            keys: None,
            cut_flag: None,
            lvl: [const { None }; PYRAMID_LEVELS],
            outputs: [const { None }; MAX_GENERATED],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.rsz = (0, 0);
        self.osz = (0, 0);
        self.dil = None;
        self.keys = None;
        self.cut_flag = None;
        self.lvl = [const { None }; PYRAMID_LEVELS];
        self.outputs = [const { None }; MAX_GENERATED];
    }

    fn ensure(&mut self, host: &Host, rsz: (usize, usize), osz: (usize, usize), count: usize) -> bool {
        let make_tex = |w: usize, h: usize, fmt: MTLPixelFormat, label: &str| -> Option<Texture> {
            // SAFETY: valid 2D dimensions and format.
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    fmt, w, h, false,
                )
            };
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            let raw = host.device.newTextureWithDescriptor(&desc)?;
            raw.setLabel(Some(&NSString::from_str(label)));
            Some(Shared(raw))
        };

        if self.cut_flag.is_none() {
            self.cut_flag = host
                .device
                .newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate)
                .map(Shared);
            if self.cut_flag.is_none() {
                return false;
            }
        }

        if self.rsz != rsz || self.dil.is_none() || self.keys.is_none() {
            let (rw, rh) = (rsz.0.max(1), rsz.1.max(1));
            self.dil = make_tex(rw, rh, MTLPixelFormat::RGBA16Float, "xh_mvfg_dil");
            let key_bytes = rw.saturating_mul(rh).saturating_mul(4).max(16);
            self.keys = host
                .device
                .newBufferWithLength_options(key_bytes, MTLResourceOptions::StorageModePrivate)
                .map(Shared);
            let (mut lw, mut lh) = (rw, rh);
            for i in 0..PYRAMID_LEVELS {
                if i > 0 {
                    lw = lw.div_ceil(2).max(1);
                    lh = lh.div_ceil(2).max(1);
                }
                let lbl = format!("xh_mvfg_lvl_{i}");
                self.lvl[i] = make_tex(lw, lh, MTLPixelFormat::RGBA16Float, &lbl);
            }
            if self.dil.is_none()
                || self.keys.is_none()
                || self.lvl.iter().any(Option::is_none)
            {
                self.clear();
                return false;
            }
            self.rsz = rsz;
        }

        let need = count.min(MAX_GENERATED);
        if self.osz != osz || (0..need).any(|i| self.outputs[i].is_none()) {
            let (ow, oh) = (osz.0.max(1), osz.1.max(1));
            for i in 0..MAX_GENERATED {
                if i < need {
                    let lbl = format!("xh_mvfg_out_{i}");
                    self.outputs[i] = make_tex(ow, oh, SCENE_FORMAT, &lbl);
                    if self.outputs[i].is_none() {
                        self.osz = (0, 0);
                        return false;
                    }
                } else {
                    self.outputs[i] = None;
                }
            }
            self.osz = osz;
        }
        true
    }
}

fn dispatch_2d(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    w: usize,
    h: usize,
) {
    // 16x8 (128 threads = 4 Apple Silicon SIMD32 groups) improves scanline texture
    // coalescing and ALU/memory latency hiding vs 8x8 without excessive register pressure.
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: w.div_ceil(16).max(1),
            height: h.div_ceil(8).max(1),
            depth: 1,
        },
        MTLSize { width: 16, height: 8, depth: 1 },
    );
}

fn set_constants(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, c: &Constants) {
    // SAFETY: `c` is a POD `#[repr(C)]` struct copied inline by Metal (`setBytes`).
    unsafe {
        enc.setBytes_length_atIndex(
            NonNull::new((c as *const Constants).cast_mut().cast()).unwrap(),
            std::mem::size_of::<Constants>(),
            0,
        );
    }
}

/// Encodes `factor - 1` interpolated scene frames (`t = 1/factor, ..., (factor-1)/factor`)
/// into `commands` (no encoder open) and returns their `BGRA8Unorm` textures in chronological order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    res: &mut Resources,
    frame_a: &Texture,
    frame_b: &Texture,
    depth_a: &Texture,
    mv_a: &Texture,
    depth_b: &Texture,
    mv_b: &Texture,
    up_a: &Upscale,
    up_b: &Upscale,
    osz: (usize, usize),
    factor: u8,
    show_b: bool,
) -> Option<Vec<Texture>> {
    let gen_count = (factor.saturating_sub(1) as usize).clamp(1, MAX_GENERATED);
    let pipes = pipelines(host)?;
    let rsz = effective_render_size(up_b.render, depth_b.0.width(), depth_b.0.height());
    let rsz_a = effective_render_size(up_a.render, depth_a.0.width(), depth_a.0.height());
    if !res.ensure(host, rsz, osz, gen_count) {
        return None;
    }

    let (nearp, farp) = super::framegen::sanitize_planes(up_b.camera_near, up_b.camera_far);
    let vscale = effective_vscale(up_b, rsz, osz);
    let vscale_a = effective_vscale(up_a, rsz_a, osz);
    let depth_inverted = up_b.context_flags & (1 << 3) != 0;
    let mut flags = (if depth_inverted { F_DEPTH_INVERTED } else { 0 }) | extra_flags();
    if show_b {
        flags |= F_SHOW_B;
    }

    let mut c = Constants {
        rsz: [rsz.0 as u32, rsz.1 as u32],
        rsz_a: [rsz_a.0 as u32, rsz_a.1 as u32],
        osz: [osz.0 as u32, osz.1 as u32],
        vscale,
        vscale_a,
        t: 0.5,
        flags,
        nearp,
        farp,
    };

    let dil = res.dil.as_ref()?;
    let keys = res.keys.as_ref()?;
    let cut_flag = res.cut_flag.as_ref()?;

    // Run all MVFG compute passes in a single serial compute command encoder
    // (cuts 34-82 separate encoder transitions down to 1 for higher MVFG factors).
    let enc = commands.computeCommandEncoder()?;
    enc.setLabel(Some(&NSString::from_str("XH_MVFG: all passes")));

    // Cutscene / hard shot-cut detector (1 threadgroup of 16x16 = 256 samples, <0.01 ms).
    if !show_b {
        enc.setComputePipelineState(&pipes.cut_check);
        set_constants(&enc, &c);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*cut_flag.0), 0, 1);
            enc.setTexture_atIndex(Some(&*frame_a.0), 0);
            enc.setTexture_atIndex(Some(&*frame_b.0), 1);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 16, height: 16, depth: 1 },
        );
    }

    // Pass 1: prep (dilate B's motion by nearest depth) — runs once per real frame.
    if !show_b {
        enc.setComputePipelineState(&pipes.prep);
        set_constants(&enc, &c);
        // SAFETY: valid texture indices matching `mvfg_prep`.
        unsafe {
            enc.setTexture_atIndex(Some(&*depth_b.0), 0);
            enc.setTexture_atIndex(Some(&*mv_b.0), 1);
            enc.setTexture_atIndex(Some(&*dil.0), 2);
        }
        dispatch_2d(&enc, rsz.0, rsz.1);
    }

    let mut out_textures = Vec::with_capacity(gen_count);
    for k in 0..gen_count {
        c.t = (k + 1) as f32 / f32::from(factor);
        let out_tex = res.outputs[k].as_ref()?.clone();
        let lvl0 = res.lvl[0].as_ref()?;

        if !show_b {
            // Pass 0: clear keys + lvl0
            enc.setComputePipelineState(&pipes.clear);
            set_constants(&enc, &c);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&*keys.0), 0, 1);
                enc.setTexture_atIndex(Some(&*lvl0.0), 0);
            }
            dispatch_2d(&enc, rsz.0, rsz.1);

            // Pass 2: scatter keys
            enc.setComputePipelineState(&pipes.scatter_keys);
            set_constants(&enc, &c);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&*keys.0), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&*cut_flag.0), 0, 2);
                enc.setTexture_atIndex(Some(&*dil.0), 0);
            }
            dispatch_2d(&enc, rsz.0, rsz.1);

            // Pass 3: scatter motion
            enc.setComputePipelineState(&pipes.scatter_motion);
            set_constants(&enc, &c);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&*keys.0), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&*cut_flag.0), 0, 2);
                enc.setTexture_atIndex(Some(&*dil.0), 0);
                enc.setTexture_atIndex(Some(&*lvl0.0), 1);
            }
            dispatch_2d(&enc, rsz.0, rsz.1);

            // Pass 4: pyramid down (0 -> 6)
            enc.setComputePipelineState(&pipes.pyr_down);
            for l in 0..(PYRAMID_LEVELS - 1) {
                let fine = res.lvl[l].as_ref()?;
                let coarse = res.lvl[l + 1].as_ref()?;
                unsafe {
                    enc.setTexture_atIndex(Some(&*fine.0), 0);
                    enc.setTexture_atIndex(Some(&*coarse.0), 1);
                }
                dispatch_2d(&enc, coarse.0.width(), coarse.0.height());
            }

            // Pass 5: pyramid up (5 -> 0)
            enc.setComputePipelineState(&pipes.pyr_up);
            for l in (0..(PYRAMID_LEVELS - 1)).rev() {
                let fine = res.lvl[l].as_ref()?;
                let coarse = res.lvl[l + 1].as_ref()?;
                unsafe {
                    enc.setTexture_atIndex(Some(&*fine.0), 0);
                    enc.setTexture_atIndex(Some(&*coarse.0), 1);
                }
                dispatch_2d(&enc, fine.0.width(), fine.0.height());
            }
        }

        // Pass 6: resolve at output resolution
        enc.setComputePipelineState(&pipes.resolve);
        set_constants(&enc, &c);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*keys.0), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*cut_flag.0), 0, 2);
            enc.setTexture_atIndex(Some(&*frame_a.0), 0);
            enc.setTexture_atIndex(Some(&*frame_b.0), 1);
            enc.setTexture_atIndex(Some(&*depth_b.0), 2);
            enc.setTexture_atIndex(Some(&*mv_b.0), 3);
            enc.setTexture_atIndex(Some(&*depth_a.0), 4);
            enc.setTexture_atIndex(Some(&*mv_a.0), 5);
            enc.setTexture_atIndex(Some(&*lvl0.0), 6);
            enc.setTexture_atIndex(Some(&*out_tex.0), 7);
            enc.setSamplerState_atIndex(Some(&pipes.sampler), 0);
        }
        dispatch_2d(&enc, osz.0, osz.1);

        out_textures.push(out_tex);
    }
    enc.endEncoding();

    Some(out_textures)
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBlitOption, MTLCommandBufferStatus, MTLCommandQueue, MTLOrigin,
    };

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let mant = b & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    #[test]
    fn mvfg_shaders_compile_on_metal() {
        let Some(host) = crate::metal::test_host() else { return };
        assert!(pipelines(host).is_some(), "all 7 MVFG Metal compute pipelines must compile");
    }

    #[test]
    fn drs_render_subrect_and_display_motion_scale_are_handled() {
        assert_eq!(effective_render_size([854, 480], 1145, 720), (854, 480));
        assert_eq!(effective_render_size([0, 0], 1145, 720), (1145, 720));
        assert_eq!(effective_render_size([2560, 1440], 1145, 720), (1145, 720));

        // Display-size motion vectors (`context_flags & (1 << 1)`) scale down to render pixels.
        let up_disp = Upscale {
            motion_scale: [1.0, 1.0],
            context_flags: 1 << 1,
            ..Default::default()
        };
        let s = effective_vscale(&up_disp, (960, 540), (1920, 1080));
        assert!((s[0] - 0.5).abs() < 1e-6 && (s[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mvfg_3x_places_moving_edge_at_thirds() {
        let Some(host) = crate::metal::test_host() else { return };
        let (in_w, in_h) = (320usize, 180usize);
        let (out_w, out_h) = (640usize, 360usize);
        let ratio = out_w / in_w;
        let bar_w_in = 24usize;
        let bar_w_out = bar_w_in * ratio;
        let shift_in = 18usize;
        let bx_a = 80usize;
        let bx_b = bx_a + shift_in;

        let make_tex = |w, h, fmt| -> Texture {
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    fmt, w, h, false,
                )
            };
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setUsage(MTLTextureUsage::ShaderRead);
            Shared(host.device.newTextureWithDescriptor(&desc).unwrap())
        };
        let upload = |bytes: &[u8], bpr: usize, dst: &Texture, opt: MTLBlitOption| {
            let buf = unsafe {
                host.device
                    .newBufferWithBytes_length_options(
                        NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                    .unwrap()
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            let (w, h) = (dst.0.width(), dst.0.height());
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &buf,
                    0,
                    bpr,
                    bytes.len(),
                    MTLSize { width: w, height: h, depth: 1 },
                    &*dst.0,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    opt,
                );
            }
            blit.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        };

        let make_scene = |bar_x: usize| -> Vec<u8> {
            let mut data = vec![0u8; out_w * out_h * 4];
            for y in 0..out_h {
                for x in 0..out_w {
                    let i = (y * out_w + x) * 4;
                    let v = if (bar_x..bar_x + bar_w_out).contains(&x) { 230u8 } else { 15u8 };
                    data[i..i + 4].copy_from_slice(&[v, v, v, 255]);
                }
            }
            data
        };
        let make_depth = |bar_x_in: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(in_w * in_h * 4);
            for _y in 0..in_h {
                for x in 0..in_w {
                    let d = if (bar_x_in..bar_x_in + bar_w_in).contains(&x) { 0.8f32 } else { 0.02f32 };
                    v.extend_from_slice(&d.to_le_bytes());
                }
            }
            v
        };
        let make_mv = |bar_x_in: usize, mvx: f32| -> Vec<u8> {
            let bx = f32_to_f16_bits(mvx);
            let zero = f32_to_f16_bits(0.0);
            let mut v = Vec::with_capacity(in_w * in_h * 4);
            for _y in 0..in_h {
                for x in 0..in_w {
                    let mx = if (bar_x_in..bar_x_in + bar_w_in).contains(&x) { bx } else { zero };
                    v.extend_from_slice(&mx.to_le_bytes());
                    v.extend_from_slice(&zero.to_le_bytes());
                }
            }
            v
        };

        let frame_a = make_tex(out_w, out_h, SCENE_FORMAT);
        let frame_b = make_tex(out_w, out_h, SCENE_FORMAT);
        let depth_a = make_tex(in_w, in_h, MTLPixelFormat::R32Float);
        let depth_b = make_tex(in_w, in_h, MTLPixelFormat::R32Float);
        let mv_a = make_tex(in_w, in_h, MTLPixelFormat::RG16Float);
        let mv_b = make_tex(in_w, in_h, MTLPixelFormat::RG16Float);

        upload(&make_scene(bx_a * ratio), out_w * 4, &frame_a, MTLBlitOption::None);
        upload(&make_scene(bx_b * ratio), out_w * 4, &frame_b, MTLBlitOption::None);
        upload(&make_depth(bx_a), in_w * 4, &depth_a, MTLBlitOption::None);
        upload(&make_depth(bx_b), in_w * 4, &depth_b, MTLBlitOption::None);
        upload(&make_mv(bx_a, -(shift_in as f32)), in_w * 4, &mv_a, MTLBlitOption::None);
        upload(&make_mv(bx_b, -(shift_in as f32)), in_w * 4, &mv_b, MTLBlitOption::None);

        let up = Upscale {
            motion_scale: [1.0, 1.0],
            render: [in_w as u32, in_h as u32],
            upscale: [out_w as u32, out_h as u32],
            frame_time_ms: 83.3,
            camera_near: f32::MAX,
            camera_far: 0.1,
            camera_fov: 1.0471976,
            reset: false,
            context_flags: 0x29,
            ..Default::default()
        };

        let mut res = Resources::new();
        let cmd = host.queue.commandBuffer().unwrap();
        let outputs = encode(
            host,
            &cmd,
            &mut res,
            &frame_a,
            &frame_b,
            &depth_a,
            &mv_a,
            &depth_b,
            &mv_b,
            &up,
            &up,
            (out_w, out_h),
            3,
            false,
        )
        .expect("mvfg 3x encode must succeed");
        assert_eq!(outputs.len(), 2, "3x mode must generate 2 intermediate frames");
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        let prev_c = (bx_a * ratio) as f32 + (bar_w_out as f32 - 1.0) * 0.5;
        let curr_c = (bx_b * ratio) as f32 + (bar_w_out as f32 - 1.0) * 0.5;
        for (idx, tex) in outputs.iter().enumerate() {
            let t = (idx + 1) as f32 / 3.0;
            let expected = prev_c + t * (curr_c - prev_c);
            let readback = host
                .device
                .newBufferWithLength_options(out_w * out_h * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let cmd_r = host.queue.commandBuffer().unwrap();
            let blit = cmd_r.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &*tex.0,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: out_w, height: out_h, depth: 1 },
                    &readback,
                    0,
                    out_w * 4,
                    out_w * out_h * 4,
                );
            }
            blit.endEncoding();
            cmd_r.commit();
            cmd_r.waitUntilCompleted();
            let bytes = unsafe {
                std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), out_w * out_h * 4)
            };
            let y = out_h / 2;
            let (mut wx, mut wsum) = (0.0f32, 0.0f32);
            for x in 0..out_w {
                let lum = (f32::from(bytes[(y * out_w + x) * 4 + 1]) - 30.0).max(0.0);
                wx += x as f32 * lum;
                wsum += lum;
            }
            let centroid = wx / wsum;
            assert!(
                (centroid - expected).abs() < 1.5,
                "mvfg 3x frame {idx} (t={t:.3}): centroid {centroid:.2} != expected {expected:.2}"
            );
        }
    }

    #[test]
    fn mvfg_3x_real_world_764x480_has_zero_black_bars_or_edge_garbage() {
        let Some(host) = crate::metal::test_host() else { return };
        let (in_w, in_h) = (764usize, 480usize);
        let (out_w, out_h) = (1718usize, 1080usize);

        let make_tex = |w, h, fmt| -> Texture {
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    fmt, w, h, false,
                )
            };
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setUsage(MTLTextureUsage::ShaderRead);
            Shared(host.device.newTextureWithDescriptor(&desc).unwrap())
        };
        let upload = |bytes: &[u8], bpr: usize, dst: &Texture| {
            let buf = unsafe {
                host.device
                    .newBufferWithBytes_length_options(
                        NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                    .unwrap()
            };
            let cmd = host.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            let (w, h) = (dst.0.width(), dst.0.height());
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &buf,
                    0,
                    bpr,
                    bytes.len(),
                    MTLSize { width: w, height: h, depth: 1 },
                    &*dst.0,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLBlitOption::None,
                );
            }
            blit.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        };

        // Bright warm scene (no pure black anywhere) with horizontal camera pan.
        let scene: Vec<u8> = (0..out_w * out_h).flat_map(|_| [140u8, 160u8, 180u8, 255u8]).collect();
        let depth: Vec<u8> = (0..in_w * in_h).flat_map(|_| 0.25f32.to_le_bytes()).collect();
        let mv_x = f32_to_f16_bits(-8.0);
        let mv_y = f32_to_f16_bits(0.5);
        let mv: Vec<u8> = (0..in_w * in_h)
            .flat_map(|_| [mv_x.to_le_bytes(), mv_y.to_le_bytes()].concat())
            .collect();

        let frame_a = make_tex(out_w, out_h, SCENE_FORMAT);
        let frame_b = make_tex(out_w, out_h, SCENE_FORMAT);
        let depth_a = make_tex(in_w, in_h, MTLPixelFormat::R32Float);
        let depth_b = make_tex(in_w, in_h, MTLPixelFormat::R32Float);
        let mv_a = make_tex(in_w, in_h, MTLPixelFormat::RG16Float);
        let mv_b = make_tex(in_w, in_h, MTLPixelFormat::RG16Float);

        upload(&scene, out_w * 4, &frame_a);
        upload(&scene, out_w * 4, &frame_b);
        upload(&depth, in_w * 4, &depth_a);
        upload(&depth, in_w * 4, &depth_b);
        upload(&mv, in_w * 4, &mv_a);
        upload(&mv, in_w * 4, &mv_b);

        let up = Upscale {
            motion_scale: [1.0, 1.0],
            render: [in_w as u32, in_h as u32],
            upscale: [out_w as u32, out_h as u32],
            frame_time_ms: 100.0,
            camera_near: 10000.0,
            camera_far: 0.15,
            camera_fov: 0.471,
            reset: false,
            context_flags: 0x29,
            ..Default::default()
        };

        let mut res = Resources::new();
        let cmd = host.queue.commandBuffer().unwrap();
        let outputs = encode(
            host,
            &cmd,
            &mut res,
            &frame_a,
            &frame_b,
            &depth_a,
            &mv_a,
            &depth_b,
            &mv_b,
            &up,
            &up,
            (out_w, out_h),
            3,
            false,
        )
        .expect("mvfg 3x 764x480->1718x1080 must succeed");
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        for (idx, tex) in outputs.iter().enumerate() {
            let readback = host
                .device
                .newBufferWithLength_options(out_w * out_h * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let cmd_r = host.queue.commandBuffer().unwrap();
            let blit = cmd_r.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &*tex.0,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: out_w, height: out_h, depth: 1 },
                    &readback,
                    0,
                    out_w * 4,
                    out_w * out_h * 4,
                );
            }
            blit.endEncoding();
            cmd_r.commit();
            cmd_r.waitUntilCompleted();
            let bytes = unsafe {
                std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), out_w * out_h * 4)
            };
            let mut dark_pixels = 0usize;
            for i in (0..bytes.len()).step_by(4) {
                if bytes[i] < 100 || bytes[i + 1] < 120 || bytes[i + 2] < 140 {
                    dark_pixels += 1;
                }
            }
            assert_eq!(
                dark_pixels, 0,
                "mvfg 3x frame {idx} produced {dark_pixels} dark/corrupt pixels in a uniform bright scene"
            );
        }
    }

    #[test]
    fn cutscene_letterbox_sentinel_mv_never_scatters_black_band() {
        let Some(host) = crate::metal::test_host() else { return };
        let make_tex = |host: &Host, fmt: MTLPixelFormat, w: usize, h: usize| -> Texture {
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w, h, false)
            };
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            Shared(host.device.newTextureWithDescriptor(&desc).unwrap())
        };
        let (ren_w, ren_h) = (160usize, 100usize);
        let (out_w, out_h) = (320usize, 200usize);

        // Build a bright cutscene interior (y in 10..90% of output) with solid black letterbox bars
        // at top and bottom (y < 10% or y >= 90%).
        let mut color_pixels = vec![0u8; out_w * out_h * 4];
        for y in 0..out_h {
            let in_bar = y < 20 || y >= out_h - 20;
            for x in 0..out_w {
                let o = (y * out_w + x) * 4;
                if in_bar {
                    color_pixels[o..o + 4].copy_from_slice(&[0, 0, 0, 255]);
                } else {
                    color_pixels[o..o + 4].copy_from_slice(&[180, 190, 200, 255]);
                }
            }
        }
        let make_bgra = || {
            let t = make_tex(host, MTLPixelFormat::BGRA8Unorm, out_w, out_h);
            let bytes = color_pixels.len();
            let buf = host.device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(color_pixels.as_ptr(), buf.contents().as_ptr().cast::<u8>(), bytes);
            }
            let cmd = host.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &buf, 0, out_w * 4, bytes, MTLSize { width: out_w, height: out_h, depth: 1 }, &*t.0, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            blit.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            t
        };

        // RAGE writes (-10000.0, -10000.0) sentinel motion vectors + near depth (1.0) into
        // cutscene letterbox bars. Verify that mvfg_prep + mv_of reject these sentinels so
        // they NEVER scatter a black horizontal band across the interior of the frame.
        let f32_to_f16 = |f: f32| -> u16 {
            let bits = f.to_bits();
            let s = ((bits >> 16) & 0x8000) as u16;
            let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let m = (bits >> 13) & 0x3ff;
            if e <= 0 { s } else if e >= 31 { s | 0x7c00 } else { s | ((e as u16) << 10) | (m as u16) }
        };
        let neg_10k = f32_to_f16(-10000.0);
        let zero_h = f32_to_f16(0.0);
        let mut mv_pixels = vec![0u16; ren_w * ren_h * 2];
        let mut depth_pixels = vec![0.1f32; ren_w * ren_h];
        for y in 0..ren_h {
            let in_bar = y < 10 || y >= ren_h - 10;
            for x in 0..ren_w {
                let idx = y * ren_w + x;
                if in_bar {
                    mv_pixels[idx * 2] = neg_10k;
                    mv_pixels[idx * 2 + 1] = neg_10k;
                    depth_pixels[idx] = 1.0; // nearest depth (inverted Z)
                } else {
                    mv_pixels[idx * 2] = zero_h;
                    mv_pixels[idx * 2 + 1] = zero_h;
                }
            }
        }
        let upload_r32 = |data: &[u8], fmt: MTLPixelFormat| {
            let t = make_tex(host, fmt, ren_w, ren_h);
            let buf = host.device.newBufferWithLength_options(data.len(), MTLResourceOptions::StorageModeShared).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents().as_ptr().cast::<u8>(), data.len());
            }
            let cmd = host.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &buf, 0, ren_w * 4, data.len(), MTLSize { width: ren_w, height: ren_h, depth: 1 }, &*t.0, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            blit.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            t
        };

        let frame_a = make_bgra();
        let frame_b = make_bgra();
        let depth_bytes = unsafe { std::slice::from_raw_parts(depth_pixels.as_ptr().cast::<u8>(), depth_pixels.len() * 4) };
        let mv_bytes = unsafe { std::slice::from_raw_parts(mv_pixels.as_ptr().cast::<u8>(), mv_pixels.len() * 2) };
        let depth_a = upload_r32(depth_bytes, MTLPixelFormat::R32Float);
        let depth_b = upload_r32(depth_bytes, MTLPixelFormat::R32Float);
        let mv_a = upload_r32(mv_bytes, MTLPixelFormat::RG16Float);
        let mv_b = upload_r32(mv_bytes, MTLPixelFormat::RG16Float);

        let up = Upscale {
            render: [ren_w as u32, ren_h as u32],
            upscale: [out_w as u32, out_h as u32],
            motion_scale: [1.0, 1.0],
            frame_time_ms: 33.3,
            camera_near: 10000.0,
            camera_far: 0.15,
            camera_fov: 0.471,
            reset: false,
            context_flags: 0x29,
            ..Default::default()
        };

        let mut res = Resources::new();
        let cmd = host.queue.commandBuffer().unwrap();
        let outputs = encode(
            host,
            &cmd,
            &mut res,
            &frame_a,
            &frame_b,
            &depth_a,
            &mv_a,
            &depth_b,
            &mv_b,
            &up,
            &up,
            (out_w, out_h),
            3,
            false,
        )
        .expect("mvfg 3x cutscene sentinel test must succeed");
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // Verify the entire cutscene interior (y = 24..out_h-24) has ZERO dark/corrupted pixels.
        for (idx, tex) in outputs.iter().enumerate() {
            let readback = host
                .device
                .newBufferWithLength_options(out_w * out_h * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let cmd_r = host.queue.commandBuffer().unwrap();
            let blit = cmd_r.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &*tex.0, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: out_w, height: out_h, depth: 1 },
                    &readback, 0, out_w * 4, out_w * out_h * 4,
                );
            }
            blit.endEncoding();
            cmd_r.commit();
            cmd_r.waitUntilCompleted();
            let bytes = unsafe {
                std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), out_w * out_h * 4)
            };
            let mut dark_interior = 0usize;
            for y in 24..(out_h - 24) {
                for x in 0..out_w {
                    let o = (y * out_w + x) * 4;
                    if bytes[o] < 140 || bytes[o + 1] < 150 || bytes[o + 2] < 160 {
                        dark_interior += 1;
                    }
                }
            }
            assert_eq!(
                dark_interior, 0,
                "cutscene frame {idx} leaked {dark_interior} dark pixels into interior from letterbox sentinel MVs"
            );
        }
    }
}
