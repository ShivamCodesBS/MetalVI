//! `PresentX`: the title's plane texture in the window.
//!
//! What is shown is the first plane's first resource as the host has it,
//! as it is: the part its source rectangle names, scaled to the window's
//! drawable keeping its shape (black bars for the rest), through a small
//! hand-written Metal shader that samples it and writes the texels. No
//! colour conversion, no tone mapping: the plane's colour space is logged
//! and otherwise ignored (shortcut).
//!
//! The title presents two planes: its scene (1920x1080 here) and, above
//! it, its interface (3840x2160). The planes above the first are drawn
//! over it over the same place, by their alpha, their colours taken as
//! already multiplied by it (the interface's own blending leaves them so;
//! assumed, not known, to be how the console's display composes planes:
//! shortcut). Their placement is not read.
//!
//! **Debug visualisation** (`XH_GPU_DEBUG=1`): four bars drawn over the
//! bottom-left corner by the same shader file's constant-colour function.
//! They are the backend's, not the title's, and are there to show that
//! frames are new and that the recorded work varies:
//! white advances four pixels a frame (frame number modulo 256), green is
//! the draws recorded for the frame, blue its dispatches, red the clears
//! run for it (each one pixel per count, capped at the drawable's width).
//!
//! Once a second the presented picture is sampled ([`sample`]): a few
//! texels of the plane texture, and the same places of the drawable after
//! the pass, read back from the GPU and logged; `XH_GPU_SCREENSHOT=<dir>`
//! also writes the whole drawable as a BMP file then.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::CGSize;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLDrawable, MTLLibrary, MTLLoadAction,
    MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerState, MTLScissorRect, MTLSize, MTLStoreAction, MTLTexture,
    MTLTextureType, MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use super::format::{self, Class};
use super::stats::{self, C, add};
use super::textures::{self, HostTexture};
use super::{Host, Shared};
use crate::object::This;

/// The shaders of the present pass, written by hand for it (they are not
/// translations of anything of the title's).
const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
    float2 uv;
};

struct Parameters {
    float4 source;  // u0, v0, u1, v1 of the plane's source rectangle
    float4 color;   // the constant colour of a debug bar
};

// One triangle over the viewport: uv runs 0..1 across it, top-left first.
vertex Corner xh_present_vertex(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    Corner out;
    out.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = float2(p.x, 1.0 - p.y);
    return out;
}

// The plane's texels as they are (alpha forced opaque: the window is).
// `color.x`: brightness * exposure gain (1.0 normally, 0.3 under XH_GPU_WIREFRAME).
// `color.y`: FidelityFX RCAS contrast-adaptive sharpening strength (0.0 = off, 0..1).
fragment float4 xh_present_plane(Corner in [[stage_in]], texture2d<float> plane [[texture(0)]], sampler s [[sampler(0)]],
                                 constant Parameters &parameters [[buffer(0)]]) {
    float2 uv = mix(parameters.source.xy, parameters.source.zw, in.uv);
    float3 e = plane.sample(s, uv).rgb;
    float sharp = parameters.color.y;
    if (sharp > 0.001) {
        float2 inv = float2(1.0 / max(float(plane.get_width()), 1.0), 1.0 / max(float(plane.get_height()), 1.0));
        float3 b = plane.sample(s, uv + float2(0.0, -inv.y)).rgb;
        float3 d = plane.sample(s, uv + float2(-inv.x, 0.0)).rgb;
        float3 f = plane.sample(s, uv + float2(inv.x, 0.0)).rgb;
        float3 h = plane.sample(s, uv + float2(0.0, inv.y)).rgb;
        float3 mn4 = min(e, min(min(b, d), min(f, h)));
        float3 mx4 = max(e, max(max(b, d), max(f, h)));
        // Luma-weighted RCAS lobe (capped at -0.1875 to prevent ringing on edges).
        float3 luma_w = float3(0.299, 0.587, 0.114);
        float mn_l = dot(mn4, luma_w);
        float mx_l = dot(mx4, luma_w);
        float hit_min = mn_l / max(4.0 * mx_l, 1e-4);
        float hit_max = (1.0 - mx_l) / max(4.0 * (1.0 - mn_l), 1e-4);
        float lobe = clamp(-min(hit_min, hit_max), -0.1875, 0.0) * sharp;
        e = clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0.0, 1.0);
    }
    return float4(clamp(e * parameters.color.x, 0.0, 1.0), 1.0);
}

// A plane above the first: its texels over what is below, by its alpha
// (its colours taken as already multiplied by it).
fragment float4 xh_present_over(Corner in [[stage_in]], texture2d<float> plane [[texture(0)]], sampler s [[sampler(0)]],
                                constant Parameters &parameters [[buffer(0)]]) {
    float2 uv = mix(parameters.source.xy, parameters.source.zw, in.uv);
    float4 c = plane.sample(s, uv);
    return float4(c.rgb * parameters.color.x, c.a);
}

// XH_GPU_WIREFRAME: the overlay's lines (blended by their alpha).
fragment float4 xh_present_overlay(Corner in [[stage_in]], texture2d<float> overlay [[texture(0)]], sampler s [[sampler(0)]],
                                   constant Parameters &parameters [[buffer(0)]]) {
    float2 uv = mix(parameters.source.xy, parameters.source.zw, in.uv);
    return overlay.sample(s, uv);
}

// The lit scene at `uv`. `mode` (`source.x`, XH_GPU_LIT_DESTIPPLE): 0, as
// sampled; 1, each pixel clamped to the range of its eight neighbours (a
// lone bright or dark pixel, the title's per-pixel stipple of hair and
// glass that its temporal resolve, bypassed here, would have averaged,
// takes its neighbours' level; edges, which have neighbours on both
// sides, keep theirs); 2, that and then half of it with the mean of its
// four direct neighbours (a checkerboard stipple becomes its average).
static float3 lit_scene(texture2d<float> scene, sampler s, float2 uv, float mode) {
    if (mode < 0.5) {
        return max(scene.sample(s, uv).rgb, 0.0);
    }
    int2 size = int2(scene.get_width(), scene.get_height());
    int2 p = clamp(int2(uv * float2(size)), int2(0), size - 1);
    float3 lo = float3(1e30);
    float3 hi = float3(0.0);
    float3 cross = float3(0.0);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            // (max: a NaN neighbour counts as 0.)
            float3 n = max(scene.read(uint2(clamp(p + int2(dx, dy), int2(0), size - 1))).rgb, 0.0);
            lo = min(lo, n);
            hi = max(hi, n);
            if (dx == 0 || dy == 0) {
                cross += n;
            }
        }
    }
    float3 c = clamp(max(scene.read(uint2(p)).rgb, 0.0), lo, hi);
    if (mode > 1.5) {
        c = 0.5 * c + 0.125 * cross;
    }
    return c;
}

// XH_GPU_LIT: the title's lit scene (16-bit float), scaled by
// `color.x`, through an ACES fit and a 2.2 gamma; opaque.
// `color.y`: the albedo (texture 1) at that level is added (a stand-in
// for the indirect light).
// `color.z`: when not 0, auto-exposure: the scene's mean (the last level
// of texture 2) brought to that level.
// `color.w`: when not 0, that mean is the geometric one of the texels of a
// level a few above the last (about 50 regions of the picture), not the
// plain one: a few pixels of huge value (lamps, the sparkles) no longer
// set the exposure for all the rest. When 2, it is the brightest of those
// regions that is brought to the level (`color.z`): the sunlit part of a
// picture keeps its shape instead of clipping to white when most of the
// picture is a dark room (whose own light here is the albedo term, which
// the exposure does not scale).
fragment float4 xh_present_lit(Corner in [[stage_in]], texture2d<float> scene [[texture(0)]], texture2d<float> albedo [[texture(1)]],
                               texture2d<float> mean [[texture(2)]],
                               sampler s [[sampler(0)]], constant Parameters &parameters [[buffer(0)]]) {
    float exposure = parameters.color.x;
    if (parameters.color.z > 0.0) {
        uint last = mean.get_num_mip_levels() - 1;
        float lum;
        if (parameters.color.w > 0.0) {
            uint level = last > 3 ? last - 3 : 0;
            uint w = max(mean.get_width(level), 1u), h = max(mean.get_height(level), 1u);
            float sum = 0.0;
            float n = 0.0;
            float most = 0.0;
            for (uint y = 0; y < h; y++) {
                for (uint x = 0; x < w; x++) {
                    float l = dot(mean.read(uint2(x, y), level).rgb, float3(0.2126, 0.7152, 0.0722));
                    if (isfinite(l)) {
                        sum += log(clamp(l, 1e-4, 6e4));
                        n += 1.0;
                        most = max(most, min(l, 6e4));
                    }
                }
            }
            lum = n > 0.0 ? exp(sum / n) : 1.0;
            if (parameters.color.w > 1.5) {
                // The geometric mean to 0.18, but the brightest region no
                // further over its own level than `over` times: a room
                // with a sunlit window is exposed for the room as far as
                // the window keeps its shape.
                float over = max((parameters.color.w - 2.0) * 100.0, 1.0);
                float by_mean = 0.18 / max(lum, 1e-5);
                float by_most = parameters.color.z / max(most, 1e-5);
                exposure *= clamp(min(by_mean, by_most * over), 0.05, 400.0);
                float3 c = lit_scene(scene, s, in.uv, parameters.source.x) * exposure + albedo.sample(s, in.uv).rgb * parameters.color.y;
                c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
                return float4(pow(c, 1.0 / 2.2), 1.0);
            }
        } else {
            float3 m = max(mean.read(uint2(0, 0), last).rgb, 0.0);
            lum = dot(m, float3(0.2126, 0.7152, 0.0722));
        }
        exposure *= clamp(parameters.color.z / max(lum, 1e-5), 0.05, 400.0);
    }
    float3 c = lit_scene(scene, s, in.uv, parameters.source.x) * exposure + albedo.sample(s, in.uv).rgb * parameters.color.y;
    c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
    return float4(pow(c, 1.0 / 2.2), 1.0);
}

// XH_GPU_DEBUG: a bar of one colour.
fragment float4 xh_debug_bar(Corner in [[stage_in]], constant Parameters &parameters [[buffer(0)]]) {
    return parameters.color;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Parameters {
    source: [f32; 4],
    color: [f32; 4],
}

const DRAWABLE_FORMAT: MTLPixelFormat = MTLPixelFormat::BGRA8Unorm;

struct Passes {
    plane: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    bar: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// A plane above the first, blended over it.
    over: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// `XH_GPU_WIREFRAME`: the overlay's lines blended over the planes.
    overlay: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// `XH_GPU_LIT`: the lit scene, tone-mapped, opaque.
    lit: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}
// SAFETY: pipeline and sampler states are immutable and free-threaded.
unsafe impl Send for Passes {}
// SAFETY: as above.
unsafe impl Sync for Passes {}

fn passes(host: &Host) -> Option<&'static Passes> {
    static PASSES: OnceLock<Option<Passes>> = OnceLock::new();
    PASSES
        .get_or_init(|| {
            let library = match host.device.newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None) {
                Ok(library) => library,
                Err(e) => {
                    tracing::error!(error = %e.localizedDescription(), "the present pass's own shaders do not compile");
                    #[cfg(test)]
                    eprintln!("{}", e.localizedDescription());
                    return None;
                }
            };
            let pipeline = |fragment: &str| {
                let descriptor = MTLRenderPipelineDescriptor::new();
                descriptor.setVertexFunction(library.newFunctionWithName(&NSString::from_str("xh_present_vertex")).as_deref());
                descriptor.setFragmentFunction(library.newFunctionWithName(&NSString::from_str(fragment)).as_deref());
                // SAFETY: attachment 0 exists.
                let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
                attachment.setPixelFormat(DRAWABLE_FORMAT);
                if fragment != "xh_present_plane" && fragment != "xh_debug_bar" && fragment != "xh_present_lit" {
                    use objc2_metal::MTLBlendFactor;
                    attachment.setBlendingEnabled(true);
                    attachment.setSourceRGBBlendFactor(if fragment == "xh_present_over" { MTLBlendFactor::One } else { MTLBlendFactor::SourceAlpha });
                    attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
                    attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
                    attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
                }
                host.device.newRenderPipelineStateWithDescriptor_error(&descriptor).map_err(|e| {
                    tracing::error!(fragment, error = %e.localizedDescription(), "no pipeline for the present pass");
                })
            };
            let sampler = MTLSamplerDescriptor::new();
            sampler.setMinFilter(MTLSamplerMinMagFilter::Linear);
            sampler.setMagFilter(MTLSamplerMinMagFilter::Linear);
            Some(Passes {
                plane: pipeline("xh_present_plane").ok()?,
                bar: pipeline("xh_debug_bar").ok()?,
                over: pipeline("xh_present_over").ok()?,
                overlay: pipeline("xh_present_overlay").ok()?,
                lit: pipeline("xh_present_lit").ok()?,
                sampler: host.device.newSamplerStateWithDescriptor(&sampler)?,
            })
        })
        .as_ref()
}

struct Window {
    layer: Shared<CAMetalLayer>,
    width: u32,
    height: u32,
}
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

pub(crate) fn vsync_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_VSYNC").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true"
            )
        })
    })
}

/// The window's layer, from the runtime (the main thread).
///
/// # Safety
/// `layer` is a valid `CAMetalLayer`.
pub(crate) unsafe fn attach(host: &Host, layer: *mut c_void, width: u32, height: u32) {
    // SAFETY: the caller's contract; we keep our own reference.
    let Some(layer) = (unsafe { Retained::retain(layer.cast::<CAMetalLayer>()) }) else {
        return;
    };
    layer.setDevice(Some(&host.device));
    layer.setPixelFormat(DRAWABLE_FORMAT);
    // Read back for the samples and screenshots.
    layer.setFramebufferOnly(false);
    let vsync = super::framegen::vsync_active();
    layer.setDisplaySyncEnabled(vsync);
    tracing::info!(vsync, "CAMetalLayer display synchronization");
    tracing::info!(width, height, format = ?DRAWABLE_FORMAT, "presenting to the window's CAMetalLayer (drawable size in pixels)");
    *WINDOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(Window {
        layer: Shared(layer),
        width,
        height,
    });
}

/// The start of `D3D12XBOX_PRESENT_PLANE_PARAMETERS` as the console's
/// header lays it out (64-bit): the frame token, the resources, their
/// source rectangles, where the plane is placed, colour space and scale
/// filter.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PlaneParameters {
    token: u64,
    count: u32,
    resources: u64,
    source_rects: u64,
    placement: u64,
    color_space: u32,
    scale_filter: u32,
    /// The rest of the structure: planes are 72 bytes apart (seen: the
    /// title presents two, their words nine apart).
    _rest: [u64; 3],
}
const _: () = assert!(size_of::<PlaneParameters>() == 72);

/// The plane's source rectangle in texels: left, top, right, bottom.
fn source_rect(plane: &PlaneParameters, width: u32, height: u32) -> ([u32; 4], bool) {
    let whole = [0, 0, width, height];
    if plane.source_rects == 0 {
        return (whole, false);
    }
    let mut raw = [0u8; 16];
    if !crate::null::read_into(plane.source_rects as *const u8, &mut raw) {
        return (whole, false);
    }
    let word = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap_or_default());
    let rect = [word(0), word(1), word(2), word(3)];
    // A rectangle that is not one inside the texture: not what we take
    // that field to be.
    if rect[0] < rect[2] && rect[1] < rect[3] && rect[2] <= width && rect[3] <= height {
        (rect, true)
    } else {
        (whole, false)
    }
}

/// Where a picture `w` by `h` goes in a drawable: as large as fits, in the
/// middle, keeping its shape. Left, top, width, height.
pub(crate) fn fit((w, h): (u32, u32), (dw, dh): (u32, u32)) -> [u32; 4] {
    if w == 0 || h == 0 || dw == 0 || dh == 0 {
        return [0, 0, dw, dh];
    }
    // Compare w/h with dw/dh without rounding.
    let (fw, fh) = if u64::from(w) * u64::from(dh) >= u64::from(dw) * u64::from(h) {
        (
            dw,
            ((u64::from(dw) * u64::from(h) + u64::from(w) / 2) / u64::from(w)) as u32,
        )
    } else {
        (
            ((u64::from(dh) * u64::from(w) + u64::from(h) / 2) / u64::from(h)) as u32,
            dh,
        )
    };
    let (fw, fh) = (fw.clamp(1, dw), fh.clamp(1, dh));
    [(dw - fw) / 2, (dh - fh) / 2, fw, fh]
}

/// Counters of the frame being presented, for the debug bars: taken (and
/// zeroed) at each present.
static BAR_LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn bars(frame: u64, width: u32) -> [(u32, [f32; 4]); 4] {
    let (draws, dispatches) = stats::calls_total();
    let clears = C.clears_color.load(Relaxed) + C.clears_depth.load(Relaxed);
    let since = |i: usize, now: u64| now.saturating_sub(BAR_LAST[i].swap(now, Relaxed));
    let cap = |n: u64| (n.min(u64::from(width))) as u32;
    [
        (cap((frame % 256) * 4), [1.0, 1.0, 1.0, 1.0]),
        (cap(since(0, draws)), [0.0, 1.0, 0.0, 1.0]),
        (cap(since(1, dispatches)), [0.0, 0.4, 1.0, 1.0]),
        (cap(since(2, clears)), [1.0, 0.0, 0.0, 1.0]),
    ]
}

/// Where the picture is sampled, as fractions of its width and height.
const SAMPLES: [(f32, f32); 5] = [
    (0.5, 0.5),
    (0.25, 0.25),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.75, 0.75),
];

/// Sequence number handed to the settling thread at the previous present,
/// so normal presents only wait for frame N-1 to settle (double-buffered
/// CPU/GPU overlap) while staying well inside the title's 3-frame streaming
/// reuse window.
static PREV_PRESENT_SEQ: AtomicU64 = AtomicU64::new(0);

fn present_drain_full() -> bool {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Default true: draining between frames lets Metal reclaim residency
    // sets cleanly on 16 GiB unified memory (0 forced removals, ~25-33%
    // faster CPU encoding than keeping 16 submissions in flight).
    // Set `XH_GPU_PRESENT_DRAIN=0` to opt into double-buffered async present.
    // (Read against the code, 2026-12-04, agent `overlap`: with `XH_GPU_ASYNC=1`
    // at most 8 runs wait for the settling thread plus the one it holds
    // (`behind_most`), whatever this switch says; "16" is not a bound of the
    // tree. With it off, the residency removals still wait for their command
    // buffers (`in_flight::barrier_serial`); only the direct-bind ids were
    // given back on a frame count, which `XH_GPU_RETIRE_SEQ=1` gates. The
    // runs of 2026-12-02 with it off (`ry_a1`, `ry_b1`, `al_s`, `al_x`) did not
    // shorten the frame: the wait moved into `behind_cap_wait` and between the
    // backend's calls. `analysis/host/agents/pathb/overlap/REPORT.md`.)
    // (2026-12-05, texture-flicker session, CHAT.md entries 260b to 264: play.sh and Capri
    // had this at 0 since Path B. The user watched city walks with stage 3: with 0
    // (`fl_g`) "immediately black textures"; with every present drained (`fl_d`, `fl_h`)
    // stable, and objects stopped coming and going. Stage 3 reads the title's memory in
    // place, and with the overlap the GPU runs a frame's reads after the title has begun
    // to rewrite that memory for the next frame. No entry is nulled by this, so no
    // counter of the binding sees it. The drain cost nothing that showed in the city's
    // frame time (115 to 128 ms either way). play.sh and Capri are back at 1; do not put
    // 0 into the play settings again without the user's eyes on a city walk.)
    *FULL.get_or_init(|| std::env::var("XH_GPU_PRESENT_DRAIN").map_or(true, |v| v.trim() != "0"))
}

fn present_sample() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_PRESENT_SAMPLE").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_SCREENSHOT_FRAMES=<first>-<last>` (with `XH_GPU_SCREENSHOT`; off by default):
/// every present of those frames also writes the drawable at an eighth of its size as
/// `f-<frame>.bmp`, for what one picture a second cannot show (a flicker, a video's
/// frames). Each such present waits for the GPU, as a screenshot's does.
fn shot_frames(frame: u64) -> bool {
    static RANGE: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    RANGE
        .get_or_init(|| {
            let v = std::env::var("XH_GPU_SCREENSHOT_FRAMES").ok()?;
            let (a, b) = v.trim().split_once('-')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .is_some_and(|(a, b)| (a..=b).contains(&frame))
}

/// `XH_GPU_SCREENSHOT_PAIR=1` (with `XH_GPU_SCREENSHOT`; off by default): see `present`.
static PAIR_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn shot_pair() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_SCREENSHOT_PAIR").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_SCREENSHOT_FROM_S=<seconds>` (with `XH_GPU_SCREENSHOT`; off by default): no
/// screenshot before that many seconds after the first present, so a timing run's measured
/// window has no present that waits for the GPU and its pictures come at the end.
fn shots_begun() -> bool {
    static START: OnceLock<(std::time::Instant, f64)> = OnceLock::new();
    let (start, from) = START.get_or_init(|| {
        (
            std::time::Instant::now(),
            std::env::var("XH_GPU_SCREENSHOT_FROM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0.0),
        )
    });
    *from <= 0.0 || start.elapsed().as_secs_f64() >= *from
}

/// Shows the first resource of the first plane. `frame` is the present's
/// number.
pub(crate) fn present(host: &Host, planes: u32, parameters: *const u8, frame: u64) {
    if super::is_closing() {
        return;
    }
    let _inside = super::exec::on_thread::enter(super::exec::on_thread::Call::Present);
    // (`XH_WORKGROUP=1`: a frame's work interval ends here and the next begins.)
    xenora_host::services::thread::workgroup::frame();
    // (`XH_GPU_ASYNC`: drain BEFORE `stats::frame()`, which runs `trim_pieces`,
    // so removed allocations are no longer held by in-flight command buffers
    // and leave the residency set cleanly instead of accumulating in `leaving`.)
    let drain_full = present_drain_full();
    if drain_full {
        super::exec::behind_drain();
        // Flush completed `residency.leaving` entries right at the quiet frame
        // boundary while no command buffer is open or in flight.
        super::heaps::commit_residency();
    }
    let tick = stats::frame();
    // Reclaim cold unpinned arena slabs right after `stats::frame()` (which may
    // have pruned dead heap pieces and unpinned their slabs) and commit any
    // resulting arena residency removal at the quiet frame boundary.
    super::arena::trim_cold_slabs(C.frames.load(Relaxed));
    if drain_full {
        super::arena::commit_residency();
        super::textures::commit_heap_residency();
    }
    let shots = screenshot_dir().is_some() && shots_begun();
    let small = !tick && shot_frames(frame) && shots;
    // (`XH_GPU_SCREENSHOT_PAIR=1`: the present after a second's screenshot is written whole
    // too, so two consecutive frames can be compared at full size.)
    let pair = !tick && !small && shot_pair() && PAIR_NEXT.swap(false, Relaxed);
    if tick && shots && shot_pair() {
        PAIR_NEXT.store(true, Relaxed);
    }
    let whole = (tick && shots) || small || pair;
    let sample_pixels = whole || (tick && present_sample());
    if !drain_full {
        let now_seq = super::exec::behind_seq();
        let prev_seq = PREV_PRESENT_SEQ.swap(now_seq, Relaxed);
        if sample_pixels || whole {
            // (A screenshot or a pixel sample reads the drawable back: the whole
            // frame first. Counted, `present_full_drains`: a timing run with
            // the present's wait off sets neither `XH_GPU_SCREENSHOT` nor
            // `XH_GPU_PRESENT_SAMPLE`, or one frame a second waits in full.)
            add(&C.present_drain_full_frames, 1);
            super::exec::behind_drain();
        } else {
            super::exec::behind_drain_through(prev_seq);
        }
    }
    if tick && !super::wire::enabled() {
        autoreleasepool(|_| textures::upload_some(host));
    }
    if let Some(shown) = show(
        host,
        planes,
        parameters,
        frame,
        Options {
            sampling: sample_pixels,
            whole,
            debug: host.debug,
        },
    ) {
        if small {
            write_small(frame, &shown);
        } else {
            log_sample(host, frame, &shown);
        }
    }
}

/// `XH_GPU_FRONT_HOLD_LOG=1`: a plane the present pass uploaded again from the title's
/// memory because it was marked stale (a picture the GPU drew holds nothing there): frame,
/// which plane, the texture, whether the host had written it, whether the upload ran.
fn present_upload_note(frame: u64, plane: u32, texture: &HostTexture, ok: bool) {
    static LINES: AtomicU64 = AtomicU64::new(0);
    if !super::heaps::front_hold::on() || LINES.fetch_add(1, Relaxed) >= 2000 {
        return;
    }
    tracing::info!(
        frame,
        plane,
        size = format_args!("{}x{}", texture.width, texture.height),
        dxgi = texture.dxgi,
        host_only = texture.host_only,
        host_written = texture.is_host_written(),
        uploaded = ok,
        picked = super::direct::ever_picked(),
        "present plane uploaded again (stale)"
    );
}

/// `XH_GPU_SCREENSHOT_FRAMES`: the drawable at an eighth of its size (one texel of each
/// 8 x 8 block), `f-<frame>.bmp`.
fn write_small(frame: u64, sampled: &Sampled) {
    let (Some(whole), Some((_, _, (dw, dh))), Some(dir)) =
        (&sampled.whole, &sampled.drawable, screenshot_dir())
    else {
        return;
    };
    let (w, h) = (*dw as usize / 8, *dh as usize / 8);
    if w == 0 || h == 0 || whole.len() < *dw as usize * *dh as usize * 4 {
        return;
    }
    // (`XH_GPU_FRONT_HOLD_LOG=1`: a drawable with no lit texel at all: what the plane held
    // at the sample places, to tell a black title picture from a black present.)
    let black = whole
        .chunks_exact(4)
        .all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0);
    super::direct::front_reads::report(frame, black);
    if super::heaps::front_hold::on() && black {
        let plane: Vec<String> = sampled
            .plane
            .iter()
            .map(|((x, y), b)| format!("({x},{y}) {:02x?}", &b[..b.len().min(8)]))
            .collect();
        tracing::info!(frame, plane_dxgi = sampled.plane_dxgi, plane = %plane.join(" "), above = %sampled.above.join(" | "), picked = super::direct::ever_picked(), "black drawable");
    } else if !sampled.above.is_empty() {
        static LINES: AtomicU64 = AtomicU64::new(0);
        if LINES.fetch_add(1, Relaxed) < 4000 {
            tracing::info!(frame, above = %sampled.above.join(" | "), "front above (lit drawable)");
        }
    }
    let mut small = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let row = &whole[(y * 8 + 4).min(*dh as usize - 1) * *dw as usize * 4..];
        for x in 0..w {
            small.extend_from_slice(&row[(x * 8 + 4).min(*dw as usize - 1) * 4..][..4]);
        }
    }
    let _ = std::fs::write(
        dir.join(format!("f-{frame:06}.bmp")),
        bmp(&small, w as u32, h as u32),
    );
}

/// What one present is asked to do besides showing the plane.
#[derive(Clone, Copy)]
struct Options {
    /// Read back the sample texels (waits for the GPU).
    sampling: bool,
    /// Read back the whole drawable too.
    whole: bool,
    /// Draw the debug bars.
    debug: bool,
}

/// What a sampling present read back.
struct Sampled {
    plane_dxgi: u32,
    plane_metal: MTLPixelFormat,
    /// Where each plane texel was read, and its bytes.
    plane: Vec<((u32, u32), Vec<u8>)>,
    /// The drawable's texels at the same places (BGRA), where it was shown
    /// and how large the drawable is; none without a window.
    drawable: Option<(Vec<[u8; 4]>, [u32; 4], (u32, u32))>,
    /// The whole drawable, BGRA rows, if asked for.
    whole: Option<Vec<u8>>,
    /// `XH_GPU_TITLE_SHOT`: the title's own picture at the drawable's size,
    /// BGRA rows.
    title: Option<Vec<u8>>,
    /// `XH_GPU_FRAMEGEN_SHOT`: the MetalFX-interpolated midpoint drawable,
    /// BGRA rows.
    fg_mid: Option<Vec<u8>>,
    /// `XH_GPU_FRONT_HOLD_LOG=1`, before the first heap picker: the planes above the
    /// first as the GPU left them after the present (each plane's texture, its source
    /// rectangle and its texels at the sample places).
    above: Vec<String>,
}

/// One present: shows the plane in the window's drawable, and returns what
/// it read back if it was a sampling one.
fn show(
    host: &Host,
    planes: u32,
    parameters: *const u8,
    frame: u64,
    options: Options,
) -> Option<Sampled> {
    let Options {
        sampling,
        whole: _,
        debug: overlay,
    } = options;
    autoreleasepool(|_| {
        let Some((plane, resource)) = first_plane(planes, parameters) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    planes,
                    "a present without a plane resource: nothing to show"
                )
            });
            return None;
        };
        let Some(texture) = textures::of(host, resource) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("the present plane's resource has no host texture: nothing to show")
            });
            return None;
        };
        let (source, named) = source_rect(&plane, texture.width, texture.height);
        // XH_GPU_WIREFRAME: passes over targets of this shape get an overlay.
        super::wire::plane_size(texture.width, texture.height);
        let wire_on = super::wire::enabled();
        let clay = super::wire::clay() && wire_on;
        let lines = if wire_on {
            super::wire::take_for_present()
        } else {
            Vec::new()
        };
        let wire_only = wire_on && !clay && (!lines.is_empty() || super::wire::world_started());
        // The planes above the first (the title presents its interface as
        // a second one), each with its source rectangle. Skipped in pure
        // wireframe-only mode so only wireframes are shown.
        let above: Vec<(Arc<HostTexture>, [u32; 4])> = if wire_only {
            Vec::new()
        } else {
            (1..planes.min(4))
                .filter_map(|i| {
                    let (plane, resource) = plane_at(planes, parameters, i)?;
                    let texture = textures::of(host, resource)?;
                    let ok = texture.format.class == Class::Color
                        && texture.samples == 1
                        && texture.texture().textureType() == MTLTextureType::Type2D
                        && !format::integer(texture.format.metal);
                    if texture.stale() {
                        let got = texture.upload();
                        present_upload_note(frame, i, &texture, got.is_ok());
                    }
                    let (source, _) = source_rect(&plane, texture.width, texture.height);
                    ok.then_some((texture, source))
                })
                .collect()
        };
        if super::heaps::front_hold::on() && !super::direct::ever_picked() {
            static LINES: AtomicU64 = AtomicU64::new(0);
            if LINES.fetch_add(1, Relaxed) < 6000 {
                let above_list: Vec<String> = above
                    .iter()
                    .map(|(t, _)| format!("{}x{} {:p}", t.width, t.height, Arc::as_ptr(t)))
                    .collect();
                super::heaps::front_hold::present(
                    frame,
                    format!(
                        "{}x{} {:p} above {}",
                        texture.width,
                        texture.height,
                        Arc::as_ptr(&texture),
                        above_list.join(" ")
                    ),
                );
            }
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                frame,
                planes,
                resources = plane.count,
                plane_format = format::name(texture.dxgi),
                plane_size = format_args!("{}x{}", texture.width, texture.height),
                source_rect = ?source,
                source_rect_named = named,
                color_space = plane.color_space,
                scale_filter = plane.scale_filter,
                placement = format_args!("{:#x}", plane.placement),
                debug_overlay = overlay,
                "first present: the first plane's texture is shown as it is, scaled to the window, and the planes above it over it by their alpha"
            );
            if overlay {
                tracing::warn!("XH_GPU_DEBUG=1: bars at the bottom-left of the window are DEBUG VISUALISATION drawn by the backend, not title output: white = frame number mod 256 (x4 px), green = draws recorded per frame, blue = dispatches, red = clears run (1 px each)");
            }
        });
        if !wire_only && texture.stale() {
            let got = texture.upload();
            present_upload_note(frame, 0, &texture, got.is_ok());
        }
        let showable = texture.format.class == Class::Color
            && texture.samples == 1
            && texture.texture().textureType() == MTLTextureType::Type2D
            && !format::integer(texture.format.metal);
        // What a sampling present reports when nothing reaches a window.
        let plane_only = || sampling.then(|| sample_plane(host, &texture, source, None, None));
        if super::framegen::on() {
            if wire_on {
                super::framegen::reset_history();
            } else {
                super::framegen::flush_pending_paced();
            }
        }
        let window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let Some(window) = window.as_ref() else {
            // No window (yet, or none wanted): the plane is still sampled.
            if super::framegen::on() {
                super::framegen::reset_history();
            }
            return plane_only();
        };
        let (Some(passes), true) = (passes(host), showable) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(format = format::name(texture.dxgi), samples = texture.samples, "the present plane is not a texture the present pass can sample: nothing is shown"));
            return plane_only();
        };
        // (Counted with the overlap counters: the layer hands out a drawable
        // only when one is free, which waits for the GPU and the display when
        // they are behind.)
        let drawable_started = super::exec::retire::counters_on().then(std::time::Instant::now);
        let drawable = window.layer.nextDrawable();
        if let Some(started) = drawable_started {
            add(
                &C.present_drawable_micros,
                started.elapsed().as_micros() as u64,
            );
        }
        let Some(drawable) = drawable else {
            static MISSED: AtomicU64 = AtomicU64::new(0);
            let n = MISSED.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(n, "no drawable from the window's layer: frame not shown");
            }
            return plane_only();
        };
        let target = drawable.texture();
        let (dw, dh) = (target.width() as u32, target.height() as u32);
        let place = fit((source[2] - source[0], source[3] - source[1]), (dw, dh));
        let commands = host.queue.commandBuffer()?;
        // XH_GPU_LIT: the scene's mean for auto-exposure, before the pass.
        let lit_mean = if !wire_on && super::lit::enabled() && super::lit::auto() && !show_title() {
            super::lit::latest().and_then(|scene| super::lit::average(host, &commands, &scene))
        } else {
            None
        };

        // XH_GPU_FRAMEGEN=metalfx: render Plane 0 (HUD-free 3D scene) into `curr_target`,
        // run `MTLFXFrameInterpolator` when consecutive world frames exist, and composite
        // Plane 1 (crisp 4K UI) cleanly over both `F_{N-0.5}` and `F_N`.
        if super::framegen::on() && !wire_on {
            let scene_size =
                super::framegen::target_scene_size((source[2] - source[0], source[3] - source[1]));
            if let Some(curr_target) = super::framegen::prepare_scene_target(host, scene_size) {
                let scene_pass = MTLRenderPassDescriptor::new();
                // SAFETY: attachment 0 exists.
                let scene_att =
                    unsafe { scene_pass.colorAttachments().objectAtIndexedSubscript(0) };
                scene_att.setTexture(Some(&*curr_target.0));
                scene_att.setLoadAction(MTLLoadAction::Clear);
                scene_att.setStoreAction(MTLStoreAction::Store);
                scene_att.setClearColor(MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                });
                let scene_enc = commands.renderCommandEncoderWithDescriptor(&scene_pass)?;
                scene_enc.setLabel(Some(&NSString::from_str("XH_GPU_FRAMEGEN: Plane 0 scene")));
                let full_scene = [0, 0, scene_size.0, scene_size.1];
                let (tw, th) = (texture.width as f32, texture.height as f32);
                // SAFETY: sampler and 2D colour texture at slot 0.
                unsafe {
                    scene_enc.setFragmentSamplerState_atIndex(Some(&passes.sampler), 0);
                    scene_enc.setFragmentTexture_atIndex(Some(&texture.texture()), 0);
                }
                quad(
                    &scene_enc,
                    &passes.plane,
                    full_scene,
                    Parameters {
                        source: [
                            source[0] as f32 / tw,
                            source[1] as f32 / th,
                            source[2] as f32 / tw,
                            source[3] as f32 / th,
                        ],
                        color: [1.0, 0.0, 0.0, 0.0],
                    },
                );
                draw_lit_scene_quad(&scene_enc, passes, full_scene, lit_mean.as_ref());
                scene_enc.endEncoding();

                if let Some(fg) =
                    super::framegen::finish_scene_and_interpolate(host, &commands, scene_size)
                {
                    let debug_bars = overlay.then(|| bars(frame, dw));
                    if let Some((interp_frames, ema_dt_s)) = fg.interpolated
                        && !interp_frames.is_empty()
                        && let Some(staged_batch) = super::framegen::acquire_staged_batch(
                            host,
                            (dw, dh),
                            interp_frames.len(),
                        )
                    {
                        composite_fg_target(
                            &commands,
                            passes,
                            &target,
                            (dw, dh),
                            place,
                            &interp_frames[0].0,
                            &above,
                            debug_bars.as_ref(),
                            "XH_GPU_FRAMEGEN: composite first generated frame",
                        )?;
                        for (idx, extra) in interp_frames[1..].iter().enumerate() {
                            composite_fg_target(
                                &commands,
                                passes,
                                &staged_batch[idx].0,
                                (dw, dh),
                                place,
                                &extra.0,
                                &above,
                                debug_bars.as_ref(),
                                "XH_GPU_FRAMEGEN: stage extra generated frame",
                            )?;
                        }
                        let staged_real = staged_batch.last().unwrap();
                        composite_fg_target(
                            &commands,
                            passes,
                            &staged_real.0,
                            (dw, dh),
                            place,
                            &fg.curr_scene.0,
                            &above,
                            debug_bars.as_ref(),
                            "XH_GPU_FRAMEGEN: stage real F_N",
                        )?;
                        let title = (options.whole && title_shot())
                            .then(|| {
                                title_picture(
                                    host,
                                    &commands,
                                    passes,
                                    &texture,
                                    source,
                                    &above,
                                    (dw, dh),
                                    place,
                                )
                            })
                            .flatten();
                        let shown = sampling
                            .then(|| {
                                read_drawable(host, &commands, &staged_real.0, place, options.whole)
                            })
                            .flatten();
                        let fg_mid_shot = (options.whole && super::framegen::shot_enabled())
                            .then(|| read_drawable(host, &commands, &target, place, true))
                            .flatten();
                        commands.presentDrawable(ProtocolObject::<dyn MTLDrawable>::from_ref(
                            &*drawable,
                        ));
                        super::detile::flush();
                        commands.commit();
                        super::detile::poll_fingerprints();
                        add(&C.presented, 1);
                        add(&C.interpolated, interp_frames.len() as u64);
                        super::framegen::schedule_paced_batch(
                            host,
                            window.layer.clone(),
                            commands.clone(),
                            staged_batch,
                            ema_dt_s,
                        );
                        if !sampling {
                            return None;
                        }
                        commands.waitUntilCompleted();
                        if commands.status() != MTLCommandBufferStatus::Completed {
                            tracing::warn!(error = ?commands.error().map(|e| e.localizedDescription().to_string()), "the present pass failed");
                            host.queue.renew(&host.device);
                        }
                        let mut sampled = sample_plane(
                            host,
                            &texture,
                            source,
                            shown.as_ref(),
                            Some((place, (dw, dh))),
                        );
                        // SAFETY: shared buffers of dw x dh BGRA texels written by the completed command buffer.
                        sampled.title = title.map(|buffer| {
                            unsafe {
                                std::slice::from_raw_parts(
                                    buffer.contents().as_ptr().cast::<u8>(),
                                    dw as usize * dh as usize * 4,
                                )
                            }
                            .to_vec()
                        });
                        sampled.fg_mid = fg_mid_shot.map(|s| unsafe {
                            std::slice::from_raw_parts(
                                s.buffer.contents().as_ptr().cast::<u8>(),
                                s.buffer.length(),
                            )[4 * SAMPLES.len()..]
                                .to_vec()
                        });
                        return Some(sampled);
                    }

                    composite_fg_target(
                        &commands,
                        passes,
                        &target,
                        (dw, dh),
                        place,
                        &fg.curr_scene.0,
                        &above,
                        debug_bars.as_ref(),
                        "XH_GPU_FRAMEGEN: composite real frame",
                    )?;
                    let title = (options.whole && title_shot())
                        .then(|| {
                            title_picture(
                                host,
                                &commands,
                                passes,
                                &texture,
                                source,
                                &above,
                                (dw, dh),
                                place,
                            )
                        })
                        .flatten();
                    let shown = sampling
                        .then(|| read_drawable(host, &commands, &target, place, options.whole))
                        .flatten();
                    commands
                        .presentDrawable(ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable));
                    super::detile::flush();
                    commands.commit();
                    super::detile::poll_fingerprints();
                    add(&C.presented, 1);
                    if !sampling {
                        return None;
                    }
                    commands.waitUntilCompleted();
                    if commands.status() != MTLCommandBufferStatus::Completed {
                        tracing::warn!(error = ?commands.error().map(|e| e.localizedDescription().to_string()), "the present pass failed");
                        host.queue.renew(&host.device);
                    }
                    let mut sampled = sample_plane(
                        host,
                        &texture,
                        source,
                        shown.as_ref(),
                        Some((place, (dw, dh))),
                    );
                    // SAFETY: a shared buffer of dw x dh BGRA texels the completed command buffer wrote.
                    sampled.title = title.map(|buffer| {
                        unsafe {
                            std::slice::from_raw_parts(
                                buffer.contents().as_ptr().cast::<u8>(),
                                dw as usize * dh as usize * 4,
                            )
                        }
                        .to_vec()
                    });
                    return Some(sampled);
                }
            }
        }

        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(&target));
        attachment.setLoadAction(MTLLoadAction::Clear);
        attachment.setStoreAction(MTLStoreAction::Store);
        attachment.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
        let encoder = commands.renderCommandEncoderWithDescriptor(&pass)?;
        let draw =
            |pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
             place: [u32; 4],
             parameters: Parameters| quad(&encoder, pipeline, place, parameters);
        // SAFETY: a sampler at slot 0.
        unsafe {
            encoder.setFragmentSamplerState_atIndex(Some(&passes.sampler), 0);
        }
        if !wire_only {
            let (tw, th) = (texture.width as f32, texture.height as f32);
            // SAFETY: a sampled 2D colour texture at slot 0.
            unsafe {
                encoder.setFragmentTexture_atIndex(Some(&texture.texture()), 0);
            }
            let brightness = if wire_on && !clay { 0.3 } else { 1.0 } * present_exposure_gain();
            let sharpen = if wire_on || clay {
                0.0
            } else {
                present_sharpen_strength()
            };
            let shown = Parameters {
                source: [
                    source[0] as f32 / tw,
                    source[1] as f32 / th,
                    source[2] as f32 / tw,
                    source[3] as f32 / th,
                ],
                color: [brightness, sharpen, 0.0, 0.0],
            };
            draw(&passes.plane, place, shown);
        }
        // (The clay view is the picture: the interface's planes go over it.)
        if clay {
            for lines in &lines {
                // SAFETY: a sampled 2D colour texture at its slot.
                unsafe { encoder.setFragmentTexture_atIndex(Some(&**lines), 0) };
                draw(
                    &passes.overlay,
                    place,
                    Parameters {
                        source: [0.0, 0.0, 1.0, 1.0],
                        color: [1.0, 0.0, 0.0, 0.0],
                    },
                );
            }
        }
        // XH_GPU_LIT: the lit scene in place of the title's picture, its
        // interface over it.
        if !wire_on {
            draw_lit_scene_quad(&encoder, passes, place, lit_mean.as_ref());
        }
        let brightness = if wire_on && !clay { 0.3 } else { 1.0 };
        for (texture, source) in &above {
            let (tw, th) = (texture.width as f32, texture.height as f32);
            // SAFETY: a sampled 2D colour texture at its slot.
            unsafe { encoder.setFragmentTexture_atIndex(Some(&texture.texture()), 0) };
            draw(
                &passes.over,
                place,
                Parameters {
                    source: [
                        source[0] as f32 / tw,
                        source[1] as f32 / th,
                        source[2] as f32 / tw,
                        source[3] as f32 / th,
                    ],
                    color: [brightness, 0.0, 0.0, 0.0],
                },
            );
        }
        for lines in lines.iter().filter(|_| !clay) {
            // DEBUG VISUALISATION, not title output (`wire`): the title's
            // geometry as lines, over the dimmed planes.
            // SAFETY: a sampled 2D colour texture at its slot.
            unsafe { encoder.setFragmentTexture_atIndex(Some(&**lines), 0) };
            draw(
                &passes.overlay,
                place,
                Parameters {
                    source: [0.0, 0.0, 1.0, 1.0],
                    color: [1.0, 0.0, 0.0, 0.0],
                },
            );
        }
        if overlay {
            // DEBUG VISUALISATION, not title output (see the module notes).
            const THICK: u32 = 12;
            for (i, (length, color)) in bars(frame, dw).into_iter().enumerate() {
                let y = dh.saturating_sub(THICK * (4 - i as u32));
                draw(
                    &passes.bar,
                    [0, y, length.min(dw), THICK.min(dh - y)],
                    Parameters {
                        source: [0.0; 4],
                        color,
                    },
                );
            }
        }
        encoder.endEncoding();
        // (`XH_GPU_TITLE_SHOT=1`, with a screenshot: the title's own
        // picture, its planes alone without the lit view, beside it.)
        let title = (options.whole && title_shot())
            .then(|| {
                title_picture(
                    host,
                    &commands,
                    passes,
                    &texture,
                    source,
                    &above,
                    (dw, dh),
                    place,
                )
            })
            .flatten();
        // The drawable's texels at the sample places, in the same command
        // buffer, before it is handed to the window server.
        let shown = sampling
            .then(|| read_drawable(host, &commands, &target, place, options.whole))
            .flatten();
        commands.presentDrawable(ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable));
        super::detile::flush();
        commands.commit();
        super::detile::poll_fingerprints();
        add(&C.presented, 1);
        if !sampling {
            return None;
        }
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            tracing::warn!(error = ?commands.error().map(|e| e.localizedDescription().to_string()), "the present pass failed");
            host.queue.renew(&host.device);
        }
        let mut sampled = sample_plane(
            host,
            &texture,
            source,
            shown.as_ref(),
            Some((place, (dw, dh))),
        );
        // SAFETY: a shared buffer of dw x dh BGRA texels the completed command buffer wrote.
        sampled.title = title.map(|buffer| {
            unsafe {
                std::slice::from_raw_parts(
                    buffer.contents().as_ptr().cast::<u8>(),
                    dw as usize * dh as usize * 4,
                )
            }
            .to_vec()
        });
        if options.whole && super::heaps::front_hold::on() && !super::direct::ever_picked() {
            sampled.above = above_texels(host, &above);
        }
        Some(sampled)
    })
}

/// `XH_GPU_FRONT_HOLD_LOG=1`: each plane above the first, read back at the sample places
/// of its source rectangle (after the present's command buffer completed).
fn above_texels(host: &Host, above: &[(Arc<HostTexture>, [u32; 4])]) -> Vec<String> {
    above
        .iter()
        .map(|(texture, source)| {
            let bytes = format::texel_bytes(texture.format.metal).unwrap_or(0) as usize;
            let mut out = format!(
                "{}x{} {:p} rect {:?} dxgi {}:",
                texture.width,
                texture.height,
                Arc::as_ptr(texture),
                source,
                texture.dxgi
            );
            if bytes == 0 {
                return out + " (no texel size)";
            }
            for (fx, fy) in SAMPLES {
                let x = (source[0] as f32 + fx * (source[2] - source[0]) as f32) as u32;
                let y = (source[1] as f32 + fy * (source[3] - source[1]) as f32) as u32;
                let at = (x.min(texture.width - 1), y.min(texture.height - 1));
                match textures::read_texels(host, &texture.texture(), 0, 0, at, (1, 1), bytes) {
                    Some(t) => {
                        out += &format!(" ({},{}) {:02x?}", at.0, at.1, &t[..t.len().min(8)])
                    }
                    None => out += &format!(" ({},{}) unread", at.0, at.1),
                }
            }
            out
        })
        .collect()
}

fn draw_lit_scene_quad(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    passes: &Passes,
    rect: [u32; 4],
    lit_mean: Option<&super::Texture>,
) {
    if !super::lit::enabled() || show_title() {
        return;
    }
    let Some(scene) = super::lit::latest() else {
        return;
    };
    // SAFETY: a sampled 2D colour texture at its slot.
    unsafe { encoder.setFragmentTexture_atIndex(Some(&*scene.0), 0) };
    let albedo = super::lit::albedo().filter(|_| super::lit::ambient() > 0.0);
    // SAFETY: as above (the scene again when there is no albedo: weighted 0).
    unsafe {
        encoder.setFragmentTexture_atIndex(Some(albedo.as_ref().map_or(&*scene.0, |a| &*a.0)), 1)
    };
    let ambient = if albedo.is_some() {
        super::lit::ambient()
    } else {
        0.0
    };
    // SAFETY: as above (the scene again without a mean: unused then).
    unsafe { encoder.setFragmentTexture_atIndex(Some(lit_mean.map_or(&*scene.0, |m| &*m.0)), 2) };
    static MODE: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    let (mode, level) =
        *MODE.get_or_init(
            || match std::env::var("XH_GPU_LIT_MEAN").as_deref().map(str::trim) {
                Ok("plain") => (0.0, super::lit::key()),
                Ok("geometric") => (1.0, super::lit::key()),
                _ => (
                    2.0 + std::env::var("XH_GPU_LIT_OVER")
                        .ok()
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(6.0)
                        .clamp(1.0, 40.0)
                        / 100.0,
                    std::env::var("XH_GPU_LIT_HIGH")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(1.0),
                ),
            },
        );
    let key = if lit_mean.is_some() { level } else { 0.0 };
    quad(
        encoder,
        &passes.lit,
        rect,
        Parameters {
            source: [super::lit::destipple(), 0.0, 1.0, 1.0],
            color: [super::lit::exposure(), ambient, key, mode],
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn composite_fg_target(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &Passes,
    target: &ProtocolObject<dyn MTLTexture>,
    (dw, dh): (u32, u32),
    place: [u32; 4],
    scene_tex: &ProtocolObject<dyn MTLTexture>,
    above: &[(Arc<HostTexture>, [u32; 4])],
    debug_bars: Option<&[(u32, [f32; 4]); 4]>,
    label: &str,
) -> Option<()> {
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: attachment 0 exists.
    let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setTexture(Some(target));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setStoreAction(MTLStoreAction::Store);
    attachment.setClearColor(MTLClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 1.0,
    });
    let encoder = commands.renderCommandEncoderWithDescriptor(&pass)?;
    encoder.setLabel(Some(&NSString::from_str(label)));
    // SAFETY: sampler and 2D scene texture at slot 0.
    unsafe {
        encoder.setFragmentSamplerState_atIndex(Some(&passes.sampler), 0);
        encoder.setFragmentTexture_atIndex(Some(scene_tex), 0);
    }
    quad(
        &encoder,
        &passes.plane,
        place,
        Parameters {
            source: [0.0, 0.0, 1.0, 1.0],
            color: [
                present_exposure_gain(),
                present_sharpen_strength(),
                0.0,
                0.0,
            ],
        },
    );
    for (ui_tex, ui_src) in above {
        let (tw, th) = (ui_tex.width as f32, ui_tex.height as f32);
        // SAFETY: sampled 2D UI texture at slot 0.
        unsafe { encoder.setFragmentTexture_atIndex(Some(&ui_tex.texture()), 0) };
        quad(
            &encoder,
            &passes.over,
            place,
            Parameters {
                source: [
                    ui_src[0] as f32 / tw,
                    ui_src[1] as f32 / th,
                    ui_src[2] as f32 / tw,
                    ui_src[3] as f32 / th,
                ],
                color: [1.0, 0.0, 0.0, 0.0],
            },
        );
    }
    if let Some(bars_now) = debug_bars {
        const THICK: u32 = 12;
        for (i, (length, color)) in bars_now.iter().copied().enumerate() {
            let y = dh.saturating_sub(THICK * (4 - i as u32));
            quad(
                &encoder,
                &passes.bar,
                [0, y, length.min(dw), THICK.min(dh - y)],
                Parameters {
                    source: [0.0; 4],
                    color,
                },
            );
        }
    }
    encoder.endEncoding();
    Some(())
}

/// One triangle over `[x, y, w, h]` of the target with `pipeline`.
fn quad(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
    [x, y, w, h]: [u32; 4],
    parameters: Parameters,
) {
    if w == 0 || h == 0 {
        return;
    }
    encoder.setRenderPipelineState(pipeline);
    encoder.setViewport(MTLViewport {
        originX: f64::from(x),
        originY: f64::from(y),
        width: f64::from(w),
        height: f64::from(h),
        znear: 0.0,
        zfar: 1.0,
    });
    encoder.setScissorRect(MTLScissorRect {
        x: x as usize,
        y: y as usize,
        width: w as usize,
        height: h as usize,
    });
    // SAFETY: the parameters are copied by Metal at this call; one
    // triangle from the vertex id alone.
    unsafe {
        encoder.setFragmentBytes_length_atIndex(
            NonNull::from(&parameters).cast(),
            size_of::<Parameters>(),
            0,
        );
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
}

/// `XH_GPU_TITLE_SHOT=1` (off by default; with `XH_GPU_SCREENSHOT`): each
/// screenshot also writes the title's own picture, `title-<frame>.bmp` (its
/// planes as it presents them, composed as the window would show them
/// without `XH_GPU_LIT`), and `pair-<frame>.bmp` (that on the left, the
/// window's picture on the right, each at half size), and logs how the two
/// differ. DEBUG ONLY: the measure of every departure from the title's frame.
fn title_shot() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_TITLE_SHOT").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_LIT_SHOW=title`: with `XH_GPU_LIT=1` the window shows the
/// title's own picture all the same (everything the lit view changes in
/// the frame stays: skipped upscaler, stand-ins), for looking at the
/// title's image live.
fn show_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_LIT_SHOW").is_ok_and(|v| v.trim() == "title"))
}

/// The title's planes composed into a texture of the drawable's size, as
/// the present pass does without the lit view, and copied into a shared
/// buffer (BGRA rows), in `commands`.
#[allow(clippy::too_many_arguments)]
fn title_picture(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &Passes,
    plane: &HostTexture,
    source: [u32; 4],
    above: &[(Arc<HostTexture>, [u32; 4])],
    (dw, dh): (u32, u32),
    place: [u32; 4],
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    use objc2_metal::{MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};
    static TARGET: Mutex<Option<super::Texture>> = Mutex::new(None);
    let mut kept = TARGET.lock().unwrap_or_else(|e| e.into_inner());
    if kept
        .as_ref()
        .is_none_or(|t| t.0.width() != dw as usize || t.0.height() != dh as usize)
    {
        // SAFETY: a plain 2D texture of the drawable's size and format.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                DRAWABLE_FORMAT,
                dw as usize,
                dh as usize,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        *kept = Some(Shared(host.device.newTextureWithDescriptor(&descriptor)?));
    }
    let target = &kept.as_ref()?.0;
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: attachment 0 exists.
    let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setTexture(Some(target));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setStoreAction(MTLStoreAction::Store);
    attachment.setClearColor(MTLClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 1.0,
    });
    let encoder = commands.renderCommandEncoderWithDescriptor(&pass)?;
    encoder.setLabel(Some(&NSString::from_str(
        "XH_GPU_TITLE_SHOT: the title's planes",
    )));
    let uv = |t: &HostTexture, s: [u32; 4]| {
        [
            s[0] as f32 / t.width as f32,
            s[1] as f32 / t.height as f32,
            s[2] as f32 / t.width as f32,
            s[3] as f32 / t.height as f32,
        ]
    };
    // SAFETY: sampled 2D colour textures and a sampler at their slots.
    unsafe {
        encoder.setFragmentTexture_atIndex(Some(&plane.texture()), 0);
        encoder.setFragmentSamplerState_atIndex(Some(&passes.sampler), 0);
    }
    quad(
        &encoder,
        &passes.plane,
        place,
        Parameters {
            source: uv(plane, source),
            color: [1.0, 0.0, 0.0, 0.0],
        },
    );
    for (texture, source) in above {
        // SAFETY: as above.
        unsafe { encoder.setFragmentTexture_atIndex(Some(&texture.texture()), 0) };
        quad(
            &encoder,
            &passes.over,
            place,
            Parameters {
                source: uv(texture, *source),
                color: [1.0, 0.0, 0.0, 0.0],
            },
        );
    }
    encoder.endEncoding();
    let (w, h) = (dw as usize, dh as usize);
    let buffer = host
        .device
        .newBufferWithLength_options(w * h * 4, MTLResourceOptions::StorageModeShared)?;
    let blit = commands.blitCommandEncoder()?;
    // SAFETY: the whole texture into a buffer of its size.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            target,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: w, height: h, depth: 1 },
            &buffer,
            0,
            w * 4,
            w * h * 4,
        );
    }
    blit.endEncoding();
    Some(buffer)
}

/// Of a BGRA picture: the mean luminance (0..1, of the stored values) and
/// the share of texels darker than 4 of 255 in all three channels.
fn picture_stats(bgra: &[u8]) -> (f64, f64) {
    let (mut sum, mut dark, mut n) = (0f64, 0u64, 0u64);
    for t in bgra.chunks_exact(4).step_by(7) {
        sum += (0.0722 * f64::from(t[0]) + 0.7152 * f64::from(t[1]) + 0.2126 * f64::from(t[2]))
            / 255.0;
        dark += u64::from(t[0] < 4 && t[1] < 4 && t[2] < 4);
        n += 1;
    }
    let n = n.max(1) as f64;
    (sum / n, dark as f64 / n)
}

/// Two BGRA pictures of one size side by side, each at half its size.
fn side_by_side(left: &[u8], right: &[u8], w: usize, h: usize) -> (Vec<u8>, u32, u32) {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = vec![0u8; hw * 2 * hh * 4];
    for y in 0..hh {
        for (side, picture) in [left, right].into_iter().enumerate() {
            for x in 0..hw {
                let from = ((y * 2) * w + x * 2) * 4;
                let to = (y * hw * 2 + side * hw + x) * 4;
                out[to..to + 4].copy_from_slice(&picture[from..from + 4]);
            }
        }
    }
    (out, (hw * 2) as u32, hh as u32)
}

fn first_plane(planes: u32, parameters: *const u8) -> Option<(PlaneParameters, This)> {
    plane_at(planes, parameters, 0)
}

/// Plane `index` of a present and its first resource.
fn plane_at(planes: u32, parameters: *const u8, index: u32) -> Option<(PlaneParameters, This)> {
    if index >= planes || parameters.is_null() {
        return None;
    }
    let mut raw = [0u8; size_of::<PlaneParameters>()];
    if !crate::null::read_into(
        parameters.wrapping_add(index as usize * size_of::<PlaneParameters>()),
        &mut raw,
    ) {
        return None;
    }
    // SAFETY: plain data of that size.
    let plane = unsafe { raw.as_ptr().cast::<PlaneParameters>().read_unaligned() };
    if plane.count == 0 || plane.resources == 0 {
        return None;
    }
    let mut first = [0u8; 8];
    if !crate::null::read_into(plane.resources as *const u8, &mut first) {
        return None;
    }
    let resource = u64::from_le_bytes(first) as usize as This;
    (!resource.is_null()).then_some((plane, resource))
}

/// What a sampling present read of the drawable.
struct Shown {
    /// One texel per sample place, 4 bytes each (BGRA), then (with
    /// `XH_GPU_SCREENSHOT`) the whole drawable.
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    whole: bool,
}

fn screenshot_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("XH_GPU_SCREENSHOT").map(std::path::PathBuf::from))
        .as_ref()
}

/// Encodes copies of the drawable's sample texels (and all of it for a
/// screenshot) into a buffer.
fn read_drawable(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    target: &ProtocolObject<dyn MTLTexture>,
    place: [u32; 4],
    whole: bool,
) -> Option<Shown> {
    let (dw, dh) = (target.width(), target.height());
    let len = 4 * SAMPLES.len() + if whole { dw * dh * 4 } else { 0 };
    let buffer = host
        .device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
    let blit = commands.blitCommandEncoder()?;
    for (i, (fx, fy)) in SAMPLES.iter().enumerate() {
        let x = (place[0] as f32 + fx * place[2] as f32) as usize;
        let y = (place[1] as f32 + fy * place[3] as f32) as usize;
        // SAFETY: a texel inside the drawable into four bytes of the buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                target,
                0,
                0,
                MTLOrigin { x: x.min(dw - 1), y: y.min(dh - 1), z: 0 },
                MTLSize { width: 1, height: 1, depth: 1 },
                &buffer,
                4 * i,
                4,
                4,
            );
        }
    }
    if whole {
        // SAFETY: the whole drawable into the rest of the buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                target,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: dw, height: dh, depth: 1 },
                &buffer,
                4 * SAMPLES.len(),
                dw * 4,
                dw * dh * 4,
            );
        }
    }
    blit.endEncoding();
    Some(Shown { buffer, whole })
}

/// Reads a few texels of what was presented: the plane texture's (the
/// title's back buffer as the host has it) and, if a window showed it, the
/// drawable's at the same places.
fn sample_plane(
    host: &Host,
    texture: &HostTexture,
    source: [u32; 4],
    shown: Option<&Shown>,
    placed: Option<([u32; 4], (u32, u32))>,
) -> Sampled {
    let bytes = format::texel_bytes(texture.format.metal).unwrap_or(0) as usize;
    let mut plane = Vec::new();
    if bytes > 0 && texture.format.class == Class::Color && texture.samples == 1 {
        for (fx, fy) in SAMPLES {
            let x = (source[0] as f32 + fx * (source[2] - source[0]) as f32) as u32;
            let y = (source[1] as f32 + fy * (source[3] - source[1]) as f32) as u32;
            let at = (x.min(texture.width - 1), y.min(texture.height - 1));
            if let Some(texel) =
                textures::read_texels(host, &texture.texture(), 0, 0, at, (1, 1), bytes)
            {
                plane.push((at, texel));
            }
        }
    }
    let mut sampled = Sampled {
        plane_dxgi: texture.dxgi,
        plane_metal: texture.format.metal,
        plane,
        drawable: None,
        whole: None,
        title: None,
        fg_mid: None,
        above: Vec::new(),
    };
    if let (Some(shown), Some((place, size))) = (shown, placed) {
        // SAFETY: a shared buffer the completed command buffer wrote.
        let data = unsafe {
            std::slice::from_raw_parts(
                shown.buffer.contents().as_ptr().cast::<u8>(),
                shown.buffer.length(),
            )
        };
        let texels = data[..4 * SAMPLES.len()]
            .chunks(4)
            .map(|t| [t[0], t[1], t[2], t[3]])
            .collect();
        sampled.drawable = Some((texels, place, size));
        sampled.whole = shown.whole.then(|| data[4 * SAMPLES.len()..].to_vec());
    }
    sampled
}

/// Logs what a sampling present read back (and writes the screenshot).
fn log_sample(host: &Host, frame: u64, sampled: &Sampled) {
    let plane: Vec<String> = sampled
        .plane
        .iter()
        .map(|((x, y), texel)| {
            format!(
                "({x},{y})={}",
                format::describe_texel(sampled.plane_metal, texel)
            )
        })
        .collect();
    let drawable = sampled.drawable.as_ref().map(|(texels, place, size)| {
        let texels: Vec<String> = texels
            .iter()
            .map(|t| format!("rgba({},{},{},{})", t[2], t[1], t[0], t[3]))
            .collect();
        (texels, *place, *size)
    });
    if let (Some(whole), Some((_, _, (dw, dh))), Some(dir)) =
        (&sampled.whole, &drawable, screenshot_dir())
    {
        let path = dir.join(format!("present-{frame:06}.bmp"));
        let _ = std::fs::create_dir_all(dir);
        match std::fs::write(&path, bmp(whole, *dw, *dh)) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "XH_GPU_SCREENSHOT: the presented drawable written")
            }
            Err(e) => tracing::warn!(error = %e, "XH_GPU_SCREENSHOT: not written"),
        }
        if let Some(fg_mid) = sampled.fg_mid.as_ref().filter(|m| m.len() == whole.len()) {
            let mid_path = dir.join(format!("fg-mid-{frame:06}.bmp"));
            if std::fs::write(&mid_path, bmp(fg_mid, *dw, *dh)).is_ok() {
                tracing::info!(path = %mid_path.display(), "XH_GPU_FRAMEGEN_SHOT: the interpolated midpoint drawable written");
            }
        }
        if let Some(title) = sampled.title.as_ref().filter(|t| t.len() == whole.len()) {
            let _ = std::fs::write(
                dir.join(format!("title-{frame:06}.bmp")),
                bmp(title, *dw, *dh),
            );
            let (pair, pw, ph) = side_by_side(title, whole, *dw as usize, *dh as usize);
            let _ = std::fs::write(dir.join(format!("pair-{frame:06}.bmp")), bmp(&pair, pw, ph));
            let ((title_mean, title_dark), (shown_mean, shown_dark)) =
                (picture_stats(title), picture_stats(whole));
            // (How far apart: the mean absolute difference per channel, 0..1.)
            let differ = title
                .chunks_exact(4)
                .zip(whole.chunks_exact(4))
                .step_by(7)
                .map(|(a, b)| (0..3).map(|c| f64::from(a[c].abs_diff(b[c]))).sum::<f64>() / 765.0)
                .sum::<f64>()
                / (title.len() / 28).max(1) as f64;
            tracing::warn!(
                frame,
                title_mean = format!("{title_mean:.4}"),
                title_dark_pct = format!("{:.1}", title_dark * 100.0),
                shown_mean = format!("{shown_mean:.4}"),
                shown_dark_pct = format!("{:.1}", shown_dark * 100.0),
                differ = format!("{differ:.4}"),
                lit_view = super::lit::enabled() && !show_title(),
                upscaler_skipped = super::lit::skips_upscaler(),
                "XH_GPU_TITLE_SHOT: the title's own picture (title-, left of pair-) against the window's (right)"
            );
        }
    }
    tracing::info!(
        frame,
        plane_format = format::name(sampled.plane_dxgi),
        plane_texels = ?plane,
        drawable_texels = ?drawable.as_ref().map(|d| &d.0),
        shown_at = ?drawable.as_ref().map(|d| d.1),
        drawable_size = ?drawable.as_ref().map(|d| d.2),
        debug_overlay = host.debug,
        "presented picture sampled (read back from the GPU): plane = the title's back buffer on the host; drawable = the window's contents at the same places (centre, then the four quarter points)"
    );
}

/// A 24-bit BMP of BGRA rows (top row first).
pub(crate) fn bmp(bgra: &[u8], width: u32, height: u32) -> Vec<u8> {
    let row = (width as usize * 3).next_multiple_of(4);
    let size = 54 + row * height as usize;
    let mut out = Vec::with_capacity(size);
    out.extend(b"BM");
    out.extend((size as u32).to_le_bytes());
    out.extend([0u8; 4]);
    out.extend(54u32.to_le_bytes());
    out.extend(40u32.to_le_bytes());
    out.extend((width as i32).to_le_bytes());
    // Negative: rows run top to bottom.
    out.extend((-(height as i32)).to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(24u16.to_le_bytes());
    out.extend([0u8; 24]);
    for y in 0..height as usize {
        let line = &bgra[y * width as usize * 4..][..width as usize * 4];
        for texel in line.chunks(4) {
            out.extend(&texel[..3]);
        }
        out.resize(54 + row * (y + 1), 0);
    }
    out
}

/// Before the process ends: nothing of ours is in flight (presents are
/// committed where they are made), so there is nothing to wait for but a
/// present that is being encoded right now.
pub(crate) fn wait_idle() {
    super::framegen::wait_idle();
    drop(WINDOW.lock().unwrap_or_else(|e| e.into_inner()).take());
}

/// Parses `XH_GPU_SHARPEN` (`0.0..=1.0`, ported from `larp-amd`'s `sharpen.rs`).
/// Defaults to `0.35` when MetalFX upscaling is active so lower render scales
/// stay crisp, and `0.0` otherwise.
fn parse_sharpen_strength(raw: Option<&str>, upscaler_metalfx: bool) -> f32 {
    match raw.map(str::trim) {
        Some(v) if v.is_empty() => {
            if upscaler_metalfx {
                0.35
            } else {
                0.0
            }
        }
        Some(v) if v.eq_ignore_ascii_case("off") => 0.0,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0),
        None => {
            if upscaler_metalfx {
                0.35
            } else {
                0.0
            }
        }
    }
}

fn present_sharpen_strength() -> f32 {
    if cfg!(test) {
        return 0.0;
    }
    static STRENGTH: OnceLock<f32> = OnceLock::new();
    *STRENGTH.get_or_init(|| {
        let metalfx = std::env::var("XH_GPU_UPSCALER")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("metalfx"));
        let s = parse_sharpen_strength(std::env::var("XH_GPU_SHARPEN").ok().as_deref(), metalfx);
        if s > 0.001 {
            tracing::info!(
                strength = s,
                "XH_GPU_SHARPEN: FidelityFX RCAS sharpening active in present pass"
            );
        }
        s
    })
}

/// Parses `XH_GPU_EXPOSURE_EV` (`-2.0..=+2.0` EV, ported from `larp-amd`'s
/// `Target::Exposure`), returning the linear multiplier `exp2(ev)`.
fn parse_exposure_gain(raw: Option<&str>) -> f32 {
    let ev = raw
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|x| x.is_finite())
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0);
    ev.exp2()
}

fn present_exposure_gain() -> f32 {
    if cfg!(test) {
        return 1.0;
    }
    static GAIN: OnceLock<f32> = OnceLock::new();
    *GAIN.get_or_init(|| parse_exposure_gain(std::env::var("XH_GPU_EXPOSURE_EV").ok().as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_puts_the_title_left_and_the_window_right_at_half_size() {
        // 4x2 pictures: the title all 10s, the window all 200s.
        let (title, window) = (vec![10u8; 4 * 2 * 4], vec![200u8; 4 * 2 * 4]);
        let (pair, w, h) = side_by_side(&title, &window, 4, 2);
        assert_eq!((w, h), (4, 1));
        assert_eq!(&pair[..8], &[10; 8]);
        assert_eq!(&pair[8..], &[200; 8]);
        let (mean, dark) = picture_stats(&[0, 0, 0, 255, 255, 255, 255, 255]);
        assert!(
            mean.abs() < 1e-9 && (dark - 1.0).abs() < 1e-9,
            "every seventh texel from the first: the black one"
        );
    }

    #[test]
    fn pictures_keep_their_shape_in_the_drawable() {
        // The same shape: all of it.
        assert_eq!(fit((1600, 900), (3200, 1800)), [0, 0, 3200, 1800]);
        assert_eq!(fit((1920, 1080), (1920, 1080)), [0, 0, 1920, 1080]);
        // Wider than the drawable: bars above and below.
        assert_eq!(fit((1920, 800), (1920, 1080)), [0, 140, 1920, 800]);
        // Narrower: bars left and right.
        assert_eq!(fit((1440, 1080), (1920, 1080)), [240, 0, 1440, 1080]);
        assert_eq!(fit((0, 0), (100, 50)), [0, 0, 100, 50]);
        assert_eq!(fit((1, 1000), (10, 10))[2], 1);
    }

    #[test]
    fn source_rectangles_are_checked() {
        let plane = |rect: &[u32; 4]| PlaneParameters {
            token: 1,
            count: 1,
            resources: 0,
            source_rects: rect.as_ptr() as u64,
            placement: 0,
            color_space: 0,
            scale_filter: 0,
            _rest: [0; 3],
        };
        assert_eq!(
            source_rect(&plane(&[0, 0, 1600, 900]), 1920, 1080),
            ([0, 0, 1600, 900], true)
        );
        // Not a rectangle inside the texture: the whole texture.
        assert_eq!(
            source_rect(&plane(&[0, 0, 4000, 900]), 1920, 1080),
            ([0, 0, 1920, 1080], false)
        );
        assert_eq!(
            source_rect(&plane(&[9, 9, 9, 9]), 1920, 1080),
            ([0, 0, 1920, 1080], false)
        );
        let none = PlaneParameters {
            source_rects: 0,
            ..plane(&[0; 4])
        };
        assert_eq!(source_rect(&none, 64, 64), ([0, 0, 64, 64], false));
        assert_eq!(std::mem::offset_of!(PlaneParameters, resources), 16);
        assert_eq!(std::mem::offset_of!(PlaneParameters, color_space), 40);
    }

    #[test]
    fn a_bmp_holds_its_rows_top_first() {
        let bgra = [1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
        let file = bmp(&bgra, 2, 2);
        assert_eq!(file.len(), 54 + 16);
        assert_eq!(&file[..2], b"BM");
        assert_eq!(i32::from_le_bytes(file[22..26].try_into().unwrap()), -2);
        assert_eq!(
            file[54..],
            [1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0]
        );
    }

    /// A present, end to end on a real device and a real `CAMetalLayer`
    /// (one that is in no window): the plane's source rectangle lands in
    /// the drawable scaled and centred, the rest is black, and the debug
    /// bars are drawn only when asked for.
    #[test]
    fn a_plane_is_shown_scaled_in_the_layers_drawable() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        crate::metal::on_in_this_test(true);
        // A 320x180 back buffer of which the left 160x180 is the picture.
        let desc = crate::resource::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 320,
            height: 180,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1,
        };
        let resource = crate::resource::test_texture_at(desc, 0x10000);
        let texture = textures::of(host, resource).unwrap();
        // Green on the left half, blue on the right, by the backend's clears.
        let target = textures::Target {
            texture: texture.clone(),
            view: texture.texture().clone(),
            format: texture.format.metal,
            level: 0,
            slice: 0,
            plane: 0,
        };
        autoreleasepool(|_| {
            let commands = host.queue.commandBuffer().unwrap();
            let rect = |left, right| {
                [crate::metal::record::Rect {
                    left,
                    top: 0,
                    right,
                    bottom: 180,
                }]
            };
            assert!(crate::metal::clear::color(
                host,
                &commands,
                &target,
                [0.0, 1.0, 0.0, 1.0],
                &rect(0, 160)
            ));
            assert!(crate::metal::clear::color(
                host,
                &commands,
                &target,
                [0.0, 0.0, 1.0, 1.0],
                &rect(160, 320)
            ));
            commands.commit();
        });
        let layer = CAMetalLayer::new();
        // SAFETY: a valid layer.
        unsafe { attach(host, Retained::as_ptr(&layer).cast_mut().cast(), 640, 480) };
        let resources = [resource];
        let source = [0u32, 0, 160, 180];
        let plane = PlaneParameters {
            token: 7,
            count: 1,
            resources: resources.as_ptr() as u64,
            source_rects: source.as_ptr() as u64,
            placement: 0,
            color_space: 0,
            scale_filter: 0,
            _rest: [0; 3],
        };
        let options = Options {
            sampling: true,
            whole: true,
            debug: false,
        };
        let shown = show(host, 1, (&raw const plane).cast(), 5, options)
            .expect("a sampling present reports");
        assert_eq!(shown.plane.len(), 5);
        assert!(
            shown
                .plane
                .iter()
                .all(|(_, texel)| texel == &[0, 255, 0, 255]),
            "the source rectangle is the green half"
        );
        let (texels, place, size) = shown.drawable.clone().expect("the layer gave a drawable");
        // 160x180 in 640x480: 427 wide, full height, centred.
        assert_eq!((place, size), ([106, 0, 427, 480], (640, 480)));
        assert!(texels.iter().all(|t| t == &[0, 255, 0, 255]), "{texels:?}");
        let whole = shown.whole.expect("the whole drawable was asked for");
        let at =
            |x: usize, y: usize| -> [u8; 4] { whole[(y * 640 + x) * 4..][..4].try_into().unwrap() };
        assert_eq!(
            [at(0, 0), at(105, 240), at(534, 240)],
            [[0, 0, 0, 255]; 3],
            "black beside the picture"
        );
        assert_eq!(
            [at(108, 2), at(531, 477), at(320, 240)],
            [[0, 255, 0, 255]; 3],
            "the picture, to its edges"
        );

        // The same present with the debug bars: white is 4 px per frame.
        let shown = show(
            host,
            1,
            (&raw const plane).cast(),
            5,
            Options {
                debug: true,
                ..options
            },
        )
        .unwrap();
        let whole = shown.whole.unwrap();
        let at =
            |x: usize, y: usize| -> [u8; 4] { whole[(y * 640 + x) * 4..][..4].try_into().unwrap() };
        assert_eq!(
            (at(10, 480 - 42), at(19, 480 - 37)),
            ([255, 255, 255, 255], [255, 255, 255, 255]),
            "the white bar: 20 px at frame 5"
        );
        assert_eq!(at(21, 480 - 42), [0, 0, 0, 255], "and no further");
        assert_eq!(
            at(320, 100),
            [0, 255, 0, 255],
            "the picture is under the bars, untouched elsewhere"
        );

        // No plane: nothing is shown and nothing reported.
        assert!(show(host, 0, std::ptr::null(), 6, options).is_none());
        wait_idle();
        // Without a window the plane is still sampled.
        let shown = show(host, 1, (&raw const plane).cast(), 7, options).unwrap();
        assert!(shown.drawable.is_none() && shown.plane.len() == 5);
        assert_eq!(crate::object::release(resource), 0);
        crate::metal::on_in_this_test(false);
    }

    /// The present pass's own shaders compile on this machine's Metal.
    #[test]
    fn the_present_shaders_compile() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(passes(host).is_some());
    }

    #[test]
    fn sharpen_and_exposure_parse_and_clamp() {
        assert!((parse_sharpen_strength(None, true) - 0.35).abs() < 1e-6);
        assert_eq!(parse_sharpen_strength(None, false), 0.0);
        assert_eq!(parse_sharpen_strength(Some("off"), true), 0.0);
        assert!((parse_sharpen_strength(Some("0.6"), false) - 0.6).abs() < 1e-6);
        assert_eq!(parse_sharpen_strength(Some("2.5"), false), 1.0);

        assert!((parse_exposure_gain(None) - 1.0).abs() < 1e-6);
        assert!((parse_exposure_gain(Some("1.0")) - 2.0).abs() < 1e-5);
        assert!((parse_exposure_gain(Some("-1.0")) - 0.5).abs() < 1e-5);
        assert!((parse_exposure_gain(Some("5.0")) - 4.0).abs() < 1e-5);
    }
}
