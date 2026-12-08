//! `XH_GPU_FRAMEGEN=metalfx`: Apple MetalFX Frame Generation (`MTLFXFrameInterpolator`)
//! with HUD-clean scene composition and non-blocking half-frame presentation pacing.
//!
//! How a frame runs when `XH_GPU_FRAMEGEN=metalfx` (or `1` / `on`) is active:
//!
//! 1. During command-list replay (`exec::upscale`), [`capture_upscale`] snapshots the
//!    title's render-resolution `depth` and `motion` textures right at `Op::Upscale`
//!    (before later passes in the same frame can overwrite or reuse them) into private
//!    GPU textures with `MTLFXFrameInterpolator`'s required `MTLTextureUsage` flags,
//!    and records the frame's `ffxDispatchDescUpscale` camera/jitter/reset metadata.
//! 2. At `PresentX` (`present::show`), Plane 0 (the 1920x1080 3D scene, without the
//!    3840x2160 Plane 1 HUD) is rendered into a ping-pong private `BGRA8Unorm` scene
//!    target (`color_pair[curr_idx]`).
//! 3. On consecutive 3D world frames without a camera cut (`!up.reset`),
//!    [`finish_scene_and_interpolate`] encodes `MTLFXFrameInterpolator` from
//!    `(prev_scene, curr_scene, depth_copy, motion_copy)` into `interp_output` (`F_{N-0.5}`).
//!    Menus, intro videos, loading screens (no `Op::Upscale`), and camera cuts (`up.reset`)
//!    bypass interpolation cleanly so there are never menu/video or cut artifacts.
//! 4. `present::show` composites `interp_output` + crisp 4K Plane 1 HUD onto the window's
//!    immediate drawable (`t = 0`), composites `curr_scene` + 4K Plane 1 HUD into a
//!    ping-pong `staged_real` texture in the same command buffer, commits without waiting,
//!    and hands `staged_real` to the background `xh-fg-pacer` thread to present at
//!    `t + 0.5 * ema_dt` (or immediately if Frame `N+1` arrives earlier).

use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlitOption, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLDrawable, MTLLibrary, MTLOrigin, MTLPixelFormat, MTLResource,
    MTLResourceOptions, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use super::record::Upscale;
use super::stats::{C, add};
use super::{Host, Shared, Texture};

const SCENE_FORMAT: MTLPixelFormat = MTLPixelFormat::BGRA8Unorm;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    MetalFx,
    /// Native Metal compute motion-vector frame generation (2x, 3x, or 4x).
    Mvfg(u32),
}

static LIVE_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
static LIVE_PACE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

fn mode_from_code(code: u8) -> Mode {
    match code {
        1 => Mode::MetalFx,
        2 => Mode::Mvfg(2),
        3 => Mode::Mvfg(3),
        4 => Mode::Mvfg(4),
        _ => Mode::Off,
    }
}

pub(crate) fn mode_code() -> u8 {
    let raw = LIVE_MODE.load(Relaxed);
    if raw != u8::MAX {
        return raw;
    }
    let init = if cfg!(test) {
        0
    } else {
        match std::env::var("XH_GPU_FRAMEGEN")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "metalfx" | "1" | "on" => 1,
            "mvfg" | "mvfg2" | "2x" => 2,
            "mvfg3" | "3x" => 3,
            "mvfg4" | "4x" => 4,
            _ => 0,
        }
    };
    let _ = LIVE_MODE.compare_exchange(u8::MAX, init, Relaxed, Relaxed);
    init
}

pub(crate) fn set_mode_code(code: u8) {
    let clamped = code.min(4);
    let prev = LIVE_MODE.swap(clamped, Relaxed);
    if prev != clamped {
        reset_history();
    }
}

pub(crate) fn mode() -> Mode {
    mode_from_code(mode_code())
}

/// `XH_GPU_FRAMEGEN`: `metalfx` (Apple MetalFX 2x) or `mvfg2` / `mvfg3` / `mvfg4` (native Metal MVFG).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Native Metal compute motion-vector frame interpolator (2x / 3x / 4x).
/// Dilates motion vectors by nearest depth across a 3x3 neighborhood and blends
/// bidirectional warped samples with color-consistency disocclusion weighting.
const MVFG_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MvfgParams {
    uint2 out_size;
    uint2 mv_size;
    float2 mv_scale;
    float t;
    uint depth_reversed;
};

static inline float depth_nearness(float d, uint reversed) {
    return reversed != 0u ? d : (1.0 - d);
}

kernel void xh_mvfg_interp(
    texture2d<float, access::sample> prev_tex [[texture(0)]],
    texture2d<float, access::sample> curr_tex [[texture(1)]],
    texture2d<float, access::read>   depth_tex [[texture(2)]],
    texture2d<float, access::read>   mv_tex [[texture(3)]],
    texture2d<float, access::write>  out_tex [[texture(4)]],
    constant MvfgParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_size.x || gid.y >= p.out_size.y) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5) / float2(p.out_size);
    int2 mv_max = int2(p.mv_size) - 1;
    int2 mcoord = clamp(int2(uv * float2(p.mv_size)), int2(0), mv_max);

    // 3x3 nearest-depth motion dilation to keep foreground silhouettes crisp.
    float best_d = -1.0;
    float2 best_mv = float2(0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(mcoord + int2(dx, dy), int2(0), mv_max);
            float d = depth_nearness(depth_tex.read(uint2(q)).x, p.depth_reversed);
            if (d > best_d) {
                best_d = d;
                best_mv = mv_tex.read(uint2(q)).xy;
            }
        }
    }

    // Convert motion vector from render-pixel / UV delta to normalized UV offset.
    float2 mv_px = best_mv * p.mv_scale;
    float2 mv_uv = mv_px / float2(max(p.mv_size.x, 1u), max(p.mv_size.y, 1u));
    // Clamp extreme outlier vectors to avoid wild screen-wide warps on disocclusions.
    float mv_len = length(mv_uv);
    if (!isfinite(mv_len) || mv_len > 0.25) {
        mv_uv = float2(0.0);
    }

    // Frame A (t=0, prev) and Frame B (t=1, curr): A(uv + mv) ~= B(uv).
    float2 uv_a = clamp(uv + mv_uv * (1.0 - p.t), float2(0.0), float2(1.0));
    float2 uv_b = clamp(uv - mv_uv * p.t, float2(0.0), float2(1.0));
    float3 ca = prev_tex.sample(s, uv_a).rgb;
    float3 cb = curr_tex.sample(s, uv_b).rgb;

    // Color-consistency disocclusion guard: when warped samples strongly disagree,
    // lean toward the closer temporal endpoint to suppress ghosting.
    float diff = length(ca - cb);
    float ghost = smoothstep(0.18, 0.55, diff);
    float w_b = mix(p.t, p.t >= 0.5 ? 1.0 : 0.0, ghost * 0.75);
    float3 out_c = mix(ca, cb, w_b);
    out_tex.write(float4(out_c, 1.0), gid);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct MvfgParams {
    out_size: [u32; 2],
    mv_size: [u32; 2],
    mv_scale: [f32; 2],
    t: f32,
    depth_reversed: u32,
}

/// `XH_GPU_FRAMEGEN_SHOT=1` (off by default): with `XH_GPU_SCREENSHOT`, also writes
/// `fg-mid-<frame>.bmp` of the MetalFX-interpolated midpoint frame alongside `present-<frame>.bmp`.
pub(crate) fn shot_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_FRAMEGEN_SHOT")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on"))
    })
}

/// `XH_GPU_FRAMEGEN_PACE` (default `true`; `0` or `off` presents immediately).
pub(crate) fn pace_enabled() -> bool {
    let raw = LIVE_PACE.load(Relaxed);
    if raw != u8::MAX {
        return raw != 0;
    }
    let init = u8::from(
        std::env::var("XH_GPU_FRAMEGEN_PACE")
            .map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off")),
    );
    let _ = LIVE_PACE.compare_exchange(u8::MAX, init, Relaxed, Relaxed);
    init != 0
}

pub(crate) fn set_pace_enabled(on: bool) {
    LIVE_PACE.store(u8::from(on), Relaxed);
}

/// Optional user multiplier `XH_GPU_FRAMEGEN_MV_SCALE=<sx>,<sy>` (default `[1.0, 1.0]`).
fn mv_scale_override() -> [f32; 2] {
    static SCALE: OnceLock<[f32; 2]> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let raw = std::env::var("XH_GPU_FRAMEGEN_MV_SCALE").unwrap_or_default();
        let mut s = [1.0f32, 1.0f32];
        for (to, part) in s.iter_mut().zip(raw.split(',')) {
            if let Ok(v) = part.trim().parse::<f32>()
                && v.is_finite()
            {
                *to = v;
            }
        }
        s
    })
}

/// Sanitizes FSR's `(cameraNear, cameraFar)` (which with reversed-Z often arrive as
/// `(FLT_MAX, 0.1)` or `(0.1, inf)`) into finite `(near, far)` with `0.01 <= near < far <= 100_000.0`
/// for `MTLFXFrameInterpolator` (`depthReversed` separately specifies reversed-Z).
pub(crate) fn sanitize_planes(camera_near: f32, camera_far: f32) -> (f32, f32) {
    let norm = |v: f32| -> Option<f32> {
        if v.is_nan() || v <= 1e-4 {
            None
        } else if !v.is_finite() || v > 100_000.0 {
            Some(100_000.0)
        } else {
            Some(v)
        }
    };
    match (norm(camera_near), norm(camera_far)) {
        (Some(a), Some(b)) => {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let near = lo.clamp(0.01, 100.0);
            let far = hi.max(near + 1.0).min(100_000.0);
            (near, far)
        }
        (Some(a), None) | (None, Some(a)) => {
            let near = a.clamp(0.01, 100.0);
            (near, (near * 10_000.0).max(near + 1.0).min(100_000.0))
        }
        (None, None) => (0.1, 10_000.0),
    }
}

/// Converts FSR's `cameraFovAngleVertical` (radians) to degrees for `MTLFXFrameInterpolator.fieldOfView`.
pub(crate) fn sanitize_fov_degrees(camera_fov_rad: f32) -> f32 {
    if camera_fov_rad.is_finite() && camera_fov_rad > 0.05 && camera_fov_rad < std::f32::consts::PI {
        camera_fov_rad.to_degrees().clamp(10.0, 160.0)
    } else {
        60.0
    }
}

/// Converts FSR's `frameTimeDelta` (milliseconds) to seconds, falling back to measured wall-clock `dt`.
pub(crate) fn sanitize_delta_time(frame_time_ms: f32, measured_dt_s: f32) -> f32 {
    if frame_time_ms.is_finite() && frame_time_ms > 0.5 && frame_time_ms < 1000.0 {
        (frame_time_ms / 1000.0).clamp(1.0 / 240.0, 0.5)
    } else if measured_dt_s.is_finite() && measured_dt_s > 0.0 {
        measured_dt_s.clamp(1.0 / 240.0, 0.5)
    } else {
        1.0 / 30.0
    }
}

/// Computes `(jitter_px, mv_scale)` for `MTLFXFrameInterpolator`.
///
/// Verified empirically on Apple M4 (`motion_vector_scale_places_moving_edge_at_midpoint`):
/// like `MTLFXTemporalScaler`, `MTLFXFrameInterpolator` expects `motionTexture * motionVectorScale`
/// in `inputWidth x inputHeight` (render-space) pixels and scales internally to `outputWidth x outputHeight`.
pub(crate) fn motion_and_jitter(up: &Upscale) -> ([f32; 2], [f32; 2]) {
    let (jitter_render, mv_render) = super::metalfx::parameters(up);
    let ov = mv_scale_override();
    (jitter_render, [mv_render[0] * ov[0], mv_render[1] * ov[1]])
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    color: MTLPixelFormat,
    output: MTLPixelFormat,
    depth: MTLPixelFormat,
    motion: MTLPixelFormat,
    input_size: (usize, usize),
    output_size: (usize, usize),
}

struct Interpolator {
    key: Key,
    object: Retained<AnyObject>,
    color_usage: MTLTextureUsage,
    output_usage: MTLTextureUsage,
    depth_usage: MTLTextureUsage,
    motion_usage: MTLTextureUsage,
}
// SAFETY: accessed only under `STATE` mutex.
unsafe impl Send for Interpolator {}

struct OwnedTex {
    tex: Texture,
    width: usize,
    height: usize,
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
}

impl OwnedTex {
    fn ensure(
        slot: &mut Option<Self>,
        host: &Host,
        width: usize,
        height: usize,
        format: MTLPixelFormat,
        required_usage: MTLTextureUsage,
        label: &str,
    ) -> Option<Texture> {
        if let Some(existing) = slot.as_ref()
            && existing.width == width
            && existing.height == height
            && existing.format == format
            && existing.usage.contains(required_usage)
        {
            return Some(existing.tex.clone());
        }
        let usage = required_usage;
        // SAFETY: valid 2D dimensions and format.
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, width, height, false,
            )
        };
        desc.setStorageMode(MTLStorageMode::Private);
        desc.setUsage(usage);
        let raw = host.device.newTextureWithDescriptor(&desc)?;
        raw.setLabel(Some(&NSString::from_str(label)));
        let tex = Shared(raw);
        *slot = Some(Self { tex: tex.clone(), width, height, format, usage });
        Some(tex)
    }
}

#[derive(Clone, Copy)]
struct Captured {
    up: Upscale,
    input_size: (usize, usize),
    depth_format: MTLPixelFormat,
    motion_format: MTLPixelFormat,
    frame: u32,
}

struct State {
    unsupported_logged: bool,
    interpolator: Option<Interpolator>,
    mvfg_pipeline: Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>,
    depth_copy: Option<OwnedTex>,
    depth_extract_buf: Option<(Shared<ProtocolObject<dyn MTLBuffer>>, usize)>,
    motion_copy: Option<OwnedTex>,
    color_pair: [Option<OwnedTex>; 2],
    interp_outputs: [Option<OwnedTex>; 3],
    staged_pool: [Option<OwnedTex>; 8],
    staged_idx: usize,
    curr_idx: usize,
    has_prev: bool,
    prev_size: (u32, u32),
    /// Calls encoded since the last history reset (`MTLFXFrameInterpolator` warms its
    /// internal optical-flow history across calls 1..=3 and interpolates from call 4 on).
    encoded_since_reset: u32,
    captured: Option<Captured>,
    last_present_at: Option<Instant>,
    ema_dt_s: f32,
}

impl State {
    const fn new() -> Self {
        Self {
            unsupported_logged: false,
            interpolator: None,
            mvfg_pipeline: None,
            depth_copy: None,
            depth_extract_buf: None,
            motion_copy: None,
            color_pair: [None, None],
            interp_outputs: [None, None, None],
            staged_pool: [None, None, None, None, None, None, None, None],
            staged_idx: 0,
            curr_idx: 0,
            has_prev: false,
            prev_size: (0, 0),
            encoded_since_reset: 0,
            captured: None,
            last_present_at: None,
            ema_dt_s: 1.0 / 12.0,
        }
    }
}

fn ensure_mvfg_pipeline(host: &Host, state: &mut State) -> Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>> {
    if let Some(p) = &state.mvfg_pipeline {
        return Some(p.clone());
    }
    let src = NSString::from_str(MVFG_SHADER);
    let lib = host.device.newLibraryWithSource_options_error(&src, None).ok()?;
    let name = NSString::from_str("xh_mvfg_interp");
    let func = lib.newFunctionWithName(&name)?;
    let pso = super::rt_common::make_compute_pipeline(host, &func, [16, 16, 1]).ok()?;
    let shared = Shared(pso);
    state.mvfg_pipeline = Some(shared.clone());
    tracing::info!(mode = ?mode(), "XH_GPU_FRAMEGEN: compiled native Metal MVFG compute interpolator");
    Some(shared)
}

static STATE: Mutex<State> = Mutex::new(State::new());

fn make_interpolator_with_key(host: &Host, key: &Key) -> Option<Interpolator> {
    // SAFETY: documented `MTLFXFrameInterpolatorDescriptor` / `MTLFXFrameInterpolator` selectors on a live device.
    unsafe {
        let device: &ProtocolObject<dyn MTLDevice> = &host.device;
        let supported: Bool = msg_send![class!(MTLFXFrameInterpolatorDescriptor), supportsDevice: device];
        if !supported.as_bool() {
            return None;
        }
        let d: Retained<AnyObject> = msg_send![class!(MTLFXFrameInterpolatorDescriptor), new];
        let _: () = msg_send![&*d, setColorTextureFormat: key.color];
        let _: () = msg_send![&*d, setOutputTextureFormat: key.output];
        let _: () = msg_send![&*d, setDepthTextureFormat: key.depth];
        let _: () = msg_send![&*d, setMotionTextureFormat: key.motion];
        let _: () = msg_send![&*d, setInputWidth: key.input_size.0];
        let _: () = msg_send![&*d, setInputHeight: key.input_size.1];
        let _: () = msg_send![&*d, setOutputWidth: key.output_size.0];
        let _: () = msg_send![&*d, setOutputHeight: key.output_size.1];
        let _: () = msg_send![&*d, setRequiresPrevColorTexture: Bool::YES];
        let object: Option<Retained<AnyObject>> = msg_send![&*d, newFrameInterpolatorWithDevice: device];
        let object = object?;
        let color_usage: MTLTextureUsage = msg_send![&*object, colorTextureUsage];
        let output_usage: MTLTextureUsage = msg_send![&*object, outputTextureUsage];
        let depth_usage: MTLTextureUsage = msg_send![&*object, depthTextureUsage];
        let motion_usage: MTLTextureUsage = msg_send![&*object, motionTextureUsage];
        Some(Interpolator { key: *key, object, color_usage, output_usage, depth_usage, motion_usage })
    }
}

fn ensure_interpolator<'a>(
    host: &Host,
    state: &'a mut State,
    src_depth_fmt: MTLPixelFormat,
    motion_fmt: MTLPixelFormat,
    input_size: (usize, usize),
    output_size: (usize, usize),
    frame: u32,
) -> Option<&'a Interpolator> {
    if let Some(ref interp) = state.interpolator
        && interp.key.color == SCENE_FORMAT
        && interp.key.output == SCENE_FORMAT
        && (interp.key.depth == src_depth_fmt
            || (src_depth_fmt == MTLPixelFormat::Depth32Float_Stencil8
                && interp.key.depth == MTLPixelFormat::Depth32Float))
        && interp.key.motion == motion_fmt
        && interp.key.input_size == input_size
        && interp.key.output_size == output_size
    {
        return state.interpolator.as_ref();
    }

    let primary = Key {
        color: SCENE_FORMAT,
        output: SCENE_FORMAT,
        depth: src_depth_fmt,
        motion: motion_fmt,
        input_size,
        output_size,
    };
    let made = make_interpolator_with_key(host, &primary).or_else(|| {
        if src_depth_fmt == MTLPixelFormat::Depth32Float_Stencil8 {
            let fallback = Key { depth: MTLPixelFormat::Depth32Float, ..primary };
            make_interpolator_with_key(host, &fallback)
        } else {
            None
        }
    });

    match made {
        Some(interp) => {
            tracing::warn!(
                frame,
                ?interp.key,
                color_usage = interp.color_usage.0,
                output_usage = interp.output_usage.0,
                depth_usage = interp.depth_usage.0,
                motion_usage = interp.motion_usage.0,
                "XH_GPU_FRAMEGEN=metalfx: created MTLFXFrameInterpolator"
            );
            state.encoded_since_reset = 0;
            state.interpolator = Some(interp);
            state.interpolator.as_ref()
        }
        None => {
            if !state.unsupported_logged {
                state.unsupported_logged = true;
                tracing::warn!(
                    frame,
                    ?primary,
                    "XH_GPU_FRAMEGEN=metalfx: MTLFXFrameInterpolator unavailable for these formats/device"
                );
            }
            state.interpolator = None;
            None
        }
    }
}

/// Snapshots `depth` and `motion` at `Op::Upscale` into private GPU textures owned by `framegen`.
/// `commands` must have no open encoder.
pub(crate) fn capture_upscale(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    up: &Upscale,
    depth: &Texture,
    motion: &Texture,
    frame: u32,
) {
    let (dw, dh, dfmt) = (depth.0.width(), depth.0.height(), depth.0.pixelFormat());
    let (mw, mh, mfmt) = (motion.0.width(), motion.0.height(), motion.0.pixelFormat());
    if dw == 0 || dh == 0 || dw != mw || dh != mh {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                depth = ?(dw, dh, dfmt),
                motion = ?(mw, mh, mfmt),
                "XH_GPU_FRAMEGEN=metalfx: depth and motion dimensions differ; skipping capture"
            );
        });
        return;
    }
    let out_w = if up.upscale[0] > 0 { up.upscale[0] as usize } else { dw };
    let out_h = if up.upscale[1] > 0 { up.upscale[1] as usize } else { dh };

    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(interp) = ensure_interpolator(host, &mut state, dfmt, mfmt, (dw, dh), (out_w, out_h), frame) else {
        return;
    };
    let target_depth_fmt = interp.key.depth;
    let depth_usage = interp.depth_usage | MTLTextureUsage::ShaderRead;
    let motion_usage = interp.motion_usage | MTLTextureUsage::ShaderRead;

    let Some(depth_dst) = OwnedTex::ensure(
        &mut state.depth_copy,
        host,
        dw,
        dh,
        target_depth_fmt,
        depth_usage,
        "xh_fg_depth_copy",
    ) else {
        return;
    };
    let Some(motion_dst) = OwnedTex::ensure(
        &mut state.motion_copy,
        host,
        mw,
        mh,
        mfmt,
        motion_usage,
        "xh_fg_motion_copy",
    ) else {
        return;
    };

    let Some(blit) = commands.blitCommandEncoder() else { return };
    blit.setLabel(Some(&NSString::from_str("XH_GPU_FRAMEGEN: snapshot depth & motion")));
    let size = MTLSize { width: dw, height: dh, depth: 1 };
    let zero = MTLOrigin { x: 0, y: 0, z: 0 };

    if target_depth_fmt == dfmt {
        // SAFETY: identical format and dimensions on private textures.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &*depth.0, 0, 0, zero, size, &*depth_dst.0, 0, 0, zero,
            );
        }
    } else {
        // `Depth32Float_Stencil8` -> `Depth32Float` extraction via private buffer.
        let row_bytes = dw * 4;
        let total_bytes = row_bytes * dh;
        if state.depth_extract_buf.as_ref().is_none_or(|(_, len)| *len < total_bytes) {
            let Some(buf) = host
                .device
                .newBufferWithLength_options(total_bytes, MTLResourceOptions::StorageModePrivate)
            else {
                blit.endEncoding();
                return;
            };
            state.depth_extract_buf = Some((Shared(buf), total_bytes));
        }
        let buf = &state.depth_extract_buf.as_ref().unwrap().0.0;
        // SAFETY: buffer holds `dw * dh * 4` bytes for 32-bit float depth plane.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                &*depth.0,
                0,
                0,
                zero,
                size,
                buf,
                0,
                row_bytes,
                total_bytes,
                MTLBlitOption::DepthFromDepthStencil,
            );
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                buf,
                0,
                row_bytes,
                total_bytes,
                size,
                &*depth_dst.0,
                0,
                0,
                zero,
            );
        }
    }

    // SAFETY: identical format and dimensions on private textures.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &*motion.0, 0, 0, zero, size, &*motion_dst.0, 0, 0, zero,
        );
    }
    blit.endEncoding();

    state.captured = Some(Captured {
        up: *up,
        input_size: (dw, dh),
        depth_format: target_depth_fmt,
        motion_format: mfmt,
        frame,
    });
}

/// Returns the `(scene_w, scene_h)` resolution to render the HUD-free 3D scene at for this present.
pub(crate) fn target_scene_size(fallback: (u32, u32)) -> (u32, u32) {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cap) = state.captured
        && cap.up.upscale[0] > 0
        && cap.up.upscale[1] > 0
    {
        (cap.up.upscale[0], cap.up.upscale[1])
    } else {
        (fallback.0.max(1), fallback.1.max(1))
    }
}

/// Allocates/reuses `color_pair[curr_idx]` so `present::show` can render Frame N's HUD-free 3D scene into it.
pub(crate) fn prepare_scene_target(host: &Host, (scene_w, scene_h): (u32, u32)) -> Option<Texture> {
    let (w, h) = (scene_w.max(1) as usize, scene_h.max(1) as usize);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let interp_color_usage = state.interpolator.as_ref().map_or(MTLTextureUsage::empty(), |i| i.color_usage);
    let usage = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead | interp_color_usage;
    let idx = state.curr_idx;
    let label = if idx == 0 { "xh_fg_scene_0" } else { "xh_fg_scene_1" };
    OwnedTex::ensure(&mut state.color_pair[idx], host, w, h, SCENE_FORMAT, usage, label)
}

pub(crate) struct SceneResult {
    /// Frame N's HUD-free 3D scene texture (`scene_w x scene_h`).
    pub(crate) curr_scene: Texture,
    /// Intermediate generated frames (0 when bypassed, 1 for 2x, 2 for 3x, 3 for 4x).
    pub(crate) interpolated: Vec<Texture>,
    /// Smoothed frame delta in seconds for pacing.
    pub(crate) ema_dt_s: f32,
}

/// Encodes either `MTLFXFrameInterpolator` (2x) or native Metal MVFG (2x/3x/4x) into `commands`
/// (no encoder open) when consecutive 3D world frames are available without a camera cut.
pub(crate) fn finish_scene_and_interpolate(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    (scene_w, scene_h): (u32, u32),
) -> Option<SceneResult> {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let measured_dt_s = state
        .last_present_at
        .replace(now)
        .map_or(state.ema_dt_s, |prev| now.duration_since(prev).as_secs_f32());
    if measured_dt_s.is_finite() && measured_dt_s > 0.002 && measured_dt_s < 1.0 {
        state.ema_dt_s = (0.8 * state.ema_dt_s + 0.2 * measured_dt_s).clamp(0.008, 0.25);
    }
    let ema_dt_s = state.ema_dt_s;

    let curr_idx = state.curr_idx;
    let curr_scene = state.color_pair[curr_idx].as_ref()?.tex.clone();
    let captured = state.captured.take();

    let Some(cap) = captured else {
        state.has_prev = false;
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    };

    let (w, h) = (scene_w.max(1) as usize, scene_h.max(1) as usize);

    // Native Metal MVFG 2x / 3x / 4x path.
    if let Mode::Mvfg(factor) = mode() {
        let Some(pso) = ensure_mvfg_pipeline(host, &mut state) else {
            state.has_prev = false;
            return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
        };
        let (Some(depth_tex), Some(motion_tex)) = (
            state.depth_copy.as_ref().map(|t| t.tex.clone()),
            state.motion_copy.as_ref().map(|t| t.tex.clone()),
        ) else {
            state.curr_idx ^= 1;
            state.prev_size = (scene_w, scene_h);
            return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
        };
        let prev_valid = state.has_prev
            && state.prev_size == (scene_w, scene_h)
            && !cap.up.reset
            && state.color_pair[curr_idx ^ 1]
                .as_ref()
                .is_some_and(|c| c.width == w && c.height == h);
        let prev_tex = prev_valid.then(|| state.color_pair[curr_idx ^ 1].as_ref().unwrap().tex.clone());

        let mut outputs = Vec::new();
        if let Some(prev_tex) = prev_tex {
            let gen_count = (factor.clamp(2, 4) - 1) as usize;
            let (_, mv_scale) = motion_and_jitter(&cap.up);
            let depth_reversed = u32::from(cap.up.context_flags & (1 << 3) != 0);
            let labels = ["xh_fg_mvfg_0", "xh_fg_mvfg_1", "xh_fg_mvfg_2"];
            for k in 0..gen_count {
                let Some(out_tex) = OwnedTex::ensure(
                    &mut state.interp_outputs[k],
                    host,
                    w,
                    h,
                    SCENE_FORMAT,
                    MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead,
                    labels[k],
                ) else {
                    break;
                };
                if let Some(enc) = commands.computeCommandEncoder() {
                    let t = (k as f32 + 1.0) / (factor as f32);
                    let params = MvfgParams {
                        out_size: [w as u32, h as u32],
                        mv_size: [cap.input_size.0 as u32, cap.input_size.1 as u32],
                        mv_scale,
                        t,
                        depth_reversed,
                    };
                    enc.setComputePipelineState(&*pso.0);
                    unsafe {
                        enc.setTexture_atIndex(Some(&*prev_tex.0), 0);
                        enc.setTexture_atIndex(Some(&*curr_scene.0), 1);
                        enc.setTexture_atIndex(Some(&*depth_tex.0), 2);
                        enc.setTexture_atIndex(Some(&*motion_tex.0), 3);
                        enc.setTexture_atIndex(Some(&*out_tex.0), 4);
                        enc.setBytes_length_atIndex(
                            std::ptr::NonNull::new((&raw const params).cast::<std::ffi::c_void>().cast_mut()).unwrap(),
                            std::mem::size_of::<MvfgParams>(),
                            0,
                        );
                    }
                    let tg = MTLSize { width: 16, height: 16, depth: 1 };
                    let grid = MTLSize { width: w.div_ceil(16), height: h.div_ceil(16), depth: 1 };
                    enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
                    enc.endEncoding();
                    outputs.push(out_tex);
                }
            }
        }
        state.curr_idx ^= 1;
        state.has_prev = true;
        state.prev_size = (scene_w, scene_h);
        return Some(SceneResult { curr_scene, interpolated: outputs, ema_dt_s });
    }

    // Apple MetalFX 2x path.
    let Some(_) = ensure_interpolator(
        host,
        &mut state,
        cap.depth_format,
        cap.motion_format,
        cap.input_size,
        (w, h),
        cap.frame,
    ) else {
        state.has_prev = false;
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    };

    let color_usage = state.interpolator.as_ref().unwrap().color_usage
        | MTLTextureUsage::RenderTarget
        | MTLTextureUsage::ShaderRead;
    let output_usage = state.interpolator.as_ref().unwrap().output_usage | MTLTextureUsage::ShaderRead;

    let curr_usage_ok = state.color_pair[curr_idx]
        .as_ref()
        .is_some_and(|c| c.usage.contains(color_usage));
    if !curr_usage_ok {
        state.has_prev = false;
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    }

    let Some(interp_tex) = OwnedTex::ensure(
        &mut state.interp_outputs[0],
        host,
        w,
        h,
        SCENE_FORMAT,
        output_usage,
        "xh_fg_interp_output",
    ) else {
        state.curr_idx ^= 1;
        state.prev_size = (scene_w, scene_h);
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    };

    let (Some(depth_tex), Some(motion_tex)) = (
        state.depth_copy.as_ref().map(|t| t.tex.clone()),
        state.motion_copy.as_ref().map(|t| t.tex.clone()),
    ) else {
        state.curr_idx ^= 1;
        state.prev_size = (scene_w, scene_h);
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    };

    if depth_tex.0.width() != cap.input_size.0 || depth_tex.0.height() != cap.input_size.1 {
        state.curr_idx ^= 1;
        state.encoded_since_reset = 0;
        return Some(SceneResult { curr_scene, interpolated: Vec::new(), ema_dt_s });
    }

    let prev_valid = state.has_prev
        && state.prev_size == (scene_w, scene_h)
        && !cap.up.reset
        && state.color_pair[curr_idx ^ 1]
            .as_ref()
            .is_some_and(|c| c.width == w && c.height == h && c.usage.contains(color_usage));

    let (prev_tex, reset_history) = if prev_valid {
        (state.color_pair[curr_idx ^ 1].as_ref().unwrap().tex.clone(), false)
    } else {
        state.encoded_since_reset = 0;
        (curr_scene.clone(), true)
    };

    let interp_obj = &*state.interpolator.as_ref().unwrap().object;
    encode_interpolator_object(
        interp_obj,
        commands,
        &prev_tex,
        &curr_scene,
        &depth_tex,
        &motion_tex,
        &interp_tex,
        &cap.up,
        (w, h),
        measured_dt_s,
        reset_history,
    );

    state.encoded_since_reset = state.encoded_since_reset.saturating_add(1);
    state.curr_idx ^= 1;
    state.has_prev = true;
    state.prev_size = (scene_w, scene_h);

    let interpolated = if state.encoded_since_reset >= 4 { vec![interp_tex] } else { Vec::new() };
    Some(SceneResult { curr_scene, interpolated, ema_dt_s })
}

#[allow(clippy::too_many_arguments)]
fn encode_interpolator_object(
    object: &AnyObject,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    prev_color: &Texture,
    curr_color: &Texture,
    depth: &Texture,
    motion: &Texture,
    output: &Texture,
    up: &Upscale,
    output_size: (usize, usize),
    measured_dt_s: f32,
    reset_history: bool,
) {
    let (near, far) = sanitize_planes(up.camera_near, up.camera_far);
    let fov_deg = sanitize_fov_degrees(up.camera_fov);
    let dt_s = sanitize_delta_time(up.frame_time_ms, measured_dt_s);
    let aspect = output_size.0.max(1) as f32 / output_size.1.max(1) as f32;
    let depth_reversed = up.context_flags & (1 << 3) != 0;
    let (jitter, mv_scale) = motion_and_jitter(up);

    // SAFETY: `object` was created for these exact formats and dimensions; no encoder is open on `commands`.
    unsafe {
        let _: () = msg_send![object, setColorTexture: &*curr_color.0];
        let _: () = msg_send![object, setPrevColorTexture: &*prev_color.0];
        let _: () = msg_send![object, setDepthTexture: &*depth.0];
        let _: () = msg_send![object, setMotionTexture: &*motion.0];
        let _: () = msg_send![object, setOutputTexture: &*output.0];
        let _: () = msg_send![object, setMotionVectorScaleX: mv_scale[0]];
        let _: () = msg_send![object, setMotionVectorScaleY: mv_scale[1]];
        let _: () = msg_send![object, setJitterOffsetX: jitter[0]];
        let _: () = msg_send![object, setJitterOffsetY: jitter[1]];
        let _: () = msg_send![object, setDeltaTime: dt_s];
        let _: () = msg_send![object, setNearPlane: near];
        let _: () = msg_send![object, setFarPlane: far];
        let _: () = msg_send![object, setFieldOfView: fov_deg];
        let _: () = msg_send![object, setAspectRatio: aspect];
        let _: () = msg_send![object, setDepthReversed: Bool::new(depth_reversed)];
        let _: () = msg_send![object, setShouldResetHistory: Bool::new(reset_history)];
        let _: () = msg_send![object, encodeToCommandBuffer: commands];
    }
}

/// Allocates/reuses a `dw x dh` private `BGRA8Unorm` texture from the ring pool to hold a
/// composited frame until `xh-fg-pacer` blits it to a drawable at its scheduled sub-frame time.
pub(crate) fn acquire_staged_real(host: &Host, (dw, dh): (u32, u32)) -> Option<Texture> {
    let (w, h) = (dw.max(1) as usize, dh.max(1) as usize);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let idx = state.staged_idx;
    state.staged_idx = (idx + 1) % state.staged_pool.len();
    OwnedTex::ensure(
        &mut state.staged_pool[idx],
        host,
        w,
        h,
        SCENE_FORMAT,
        MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        "xh_fg_staged_frame",
    )
}

/// Resets Frame Gen history when leaving the normal lit present path (e.g. wireframe mode).
pub(crate) fn reset_history() {
    flush_pending_paced();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.captured = None;
    state.has_prev = false;
    state.encoded_since_reset = 0;
}

// ============================================================================
// Non-blocking half-frame pacer (`xh-fg-pacer`)
// ============================================================================

struct CmdHandle(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
// SAFETY: only `status` and `waitUntilCompleted` are called from `xh-fg-pacer`.
unsafe impl Send for CmdHandle {}

struct PacedItem {
    layer: Shared<CAMetalLayer>,
    render_cmd: CmdHandle,
    staged: Texture,
    due_at: Instant,
}

struct PacerState {
    pending: VecDeque<PacedItem>,
    flush_now: bool,
    presenting: bool,
    closing: bool,
}

struct Pacer {
    state: Mutex<PacerState>,
    wake_cv: Condvar,
    done_cv: Condvar,
}

static PACER: OnceLock<Pacer> = OnceLock::new();

fn cmd_done(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    matches!(cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
}

fn ensure_pacer(host: &Host) -> Option<&'static Pacer> {
    if let Some(p) = PACER.get() {
        return Some(p);
    }
    let queue = Shared(host.device.newCommandQueue()?);
    let pacer = PACER.get_or_init(|| Pacer {
        state: Mutex::new(PacerState {
            pending: VecDeque::new(),
            flush_now: false,
            presenting: false,
            closing: false,
        }),
        wake_cv: Condvar::new(),
        done_cv: Condvar::new(),
    });
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("xh-fg-pacer".to_owned()).spawn(move || {
            pacer_loop(pacer, queue);
        });
    });
    Some(pacer)
}

fn pacer_loop(pacer: &'static Pacer, queue: Shared<ProtocolObject<dyn MTLCommandQueue>>) {
    let mut prev_blit_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;

    loop {
        let item = {
            let mut st = pacer.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.closing {
                    st.pending.clear();
                    st.presenting = false;
                    pacer.done_cv.notify_all();
                    return;
                }
                if let Some(front) = st.pending.front() {
                    let now = Instant::now();
                    if st.flush_now || now >= front.due_at {
                        let taken = st.pending.pop_front().unwrap();
                        if st.pending.is_empty() {
                            st.flush_now = false;
                        }
                        st.presenting = true;
                        break taken;
                    }
                    let wait = front.due_at.saturating_duration_since(now);
                    let (guard, _) = pacer.wake_cv.wait_timeout(st, wait).unwrap_or_else(|e| e.into_inner());
                    st = guard;
                } else {
                    st.flush_now = false;
                    st = pacer.wake_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
        };

        autoreleasepool(|_| {
            if let Some(prev) = prev_blit_cmd.take()
                && !cmd_done(&prev)
            {
                prev.waitUntilCompleted();
            }
            if !cmd_done(&item.render_cmd.0) {
                item.render_cmd.0.waitUntilCompleted();
            }
            if !super::is_closing()
                && item.render_cmd.0.status() == MTLCommandBufferStatus::Completed
                && let Some(drawable) = item.layer.nextDrawable()
            {
                let dst = drawable.texture();
                let (w, h) = (item.staged.0.width(), item.staged.0.height());
                if dst.width() == w
                    && dst.height() == h
                    && let Some(cmd) = queue.0.commandBuffer()
                {
                    cmd.setLabel(Some(&NSString::from_str("XH_GPU_FRAMEGEN: paced real frame")));
                    if let Some(blit) = cmd.blitCommandEncoder() {
                        // SAFETY: identical `BGRA8Unorm` dimensions checked right above.
                        unsafe {
                            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                                &*item.staged.0,
                                0,
                                0,
                                MTLOrigin { x: 0, y: 0, z: 0 },
                                MTLSize { width: w, height: h, depth: 1 },
                                &dst,
                                0,
                                0,
                                MTLOrigin { x: 0, y: 0, z: 0 },
                            );
                        }
                        blit.endEncoding();
                        cmd.presentDrawable(ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable));
                        cmd.commit();
                        add(&C.presented, 1);
                        prev_blit_cmd = Some(cmd);
                    }
                }
            }
        });

        let mut st = pacer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.presenting = false;
        if st.pending.is_empty() {
            pacer.done_cv.notify_all();
        }
    }
}

/// Schedules 1..=3 staged frames (remaining intermediate MVFG frames + real Frame `N`)
/// at evenly spaced sub-frame intervals across `ema_dt_s`.
pub(crate) fn schedule_paced_frames(
    host: &Host,
    layer: Shared<CAMetalLayer>,
    render_cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    staged_frames: Vec<Texture>,
    ema_dt_s: f32,
) {
    if staged_frames.is_empty() {
        return;
    }
    let Some(pacer) = ensure_pacer(host) else { return };
    let total_slots = (staged_frames.len() + 1) as f32; // +1 for the immediately presented frame
    let step_s = if pace_enabled() {
        (ema_dt_s / total_slots).clamp(0.003, 0.080)
    } else {
        0.0
    };
    let now = Instant::now();
    let mut st = pacer.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.closing {
        return;
    }
    st.pending.clear();
    for (idx, staged) in staged_frames.into_iter().enumerate() {
        let due_at = now + Duration::from_secs_f32(step_s * (idx + 1) as f32);
        st.pending.push_back(PacedItem {
            layer: layer.clone(),
            render_cmd: CmdHandle(render_cmd.clone()),
            staged,
            due_at,
        });
    }
    st.flush_now = !pace_enabled();
    pacer.wake_cv.notify_one();
}

/// Ensures any pending paced frames have been presented before Frame `N` acquires a
/// drawable, preserving strict monotonic frame order and preventing drawable starvation.
pub(crate) fn flush_pending_paced() {
    let Some(pacer) = PACER.get() else { return };
    let mut st = pacer.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.pending.is_empty() && !st.presenting {
        return;
    }
    if !st.pending.is_empty() {
        st.flush_now = true;
        pacer.wake_cv.notify_one();
    }
    while (!st.pending.is_empty() || st.presenting) && !st.closing {
        st = pacer.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

/// Stops `xh-fg-pacer` and releases cached GPU textures on shutdown (`present::wait_idle`).
pub(crate) fn wait_idle() {
    if let Some(pacer) = PACER.get() {
        let mut st = pacer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closing = true;
        st.pending.clear();
        pacer.wake_cv.notify_all();
        while st.presenting {
            st = pacer.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.interpolator = None;
    state.mvfg_pipeline = None;
    state.depth_copy = None;
    state.depth_extract_buf = None;
    state.motion_copy = None;
    state.color_pair = [None, None];
    state.interp_outputs = [None, None, None];
    state.staged_pool = [None, None, None, None, None, None, None, None];
    state.captured = None;
    state.has_prev = false;
    state.encoded_since_reset = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_planes_fov_and_delta_time_are_sanitized() {
        // Reversed-Z infinite far (`cameraNear = FLT_MAX`, `cameraFar = 0.1`):
        assert_eq!(sanitize_planes(f32::MAX, 0.1), (0.1, 100_000.0));
        assert_eq!(sanitize_planes(0.1, f32::INFINITY), (0.1, 100_000.0));
        assert_eq!(sanitize_planes(0.25, 2500.0), (0.25, 2500.0));
        assert_eq!(sanitize_planes(0.0, f32::NAN), (0.1, 10_000.0));

        // Radians -> degrees:
        let deg = sanitize_fov_degrees(std::f32::consts::FRAC_PI_3);
        assert!((deg - 60.0).abs() < 1e-3, "got {deg}");
        assert_eq!(sanitize_fov_degrees(0.0), 60.0);
        assert_eq!(sanitize_fov_degrees(f32::NAN), 60.0);

        // Milliseconds -> seconds:
        assert!((sanitize_delta_time(100.0, 0.05) - 0.1).abs() < 1e-6);
        assert!((sanitize_delta_time(0.0, 0.08) - 0.08).abs() < 1e-6);
    }

    #[test]
    fn frame_interpolator_runs_on_this_gpu() {
        let Some(host) = crate::metal::test_host() else { return };

        // Exercise both standard `Depth32Float` and the game's `Depth32Float_Stencil8` (format 260)!
        for depth_fmt in [MTLPixelFormat::Depth32Float, MTLPixelFormat::Depth32Float_Stencil8] {
            let key = Key {
                color: SCENE_FORMAT,
                output: SCENE_FORMAT,
                depth: depth_fmt,
                motion: MTLPixelFormat::RG16Float,
                input_size: (128, 72),
                output_size: (192, 108),
            };
            let interp = make_interpolator_with_key(host, &key)
                .or_else(|| {
                    (depth_fmt == MTLPixelFormat::Depth32Float_Stencil8).then(|| {
                        make_interpolator_with_key(
                            host,
                            &Key { depth: MTLPixelFormat::Depth32Float, ..key },
                        )
                    })?
                })
                .expect("M4 supports MTLFXFrameInterpolator");

            let mut s0 = None;
            let mut s1 = None;
            let mut out = None;
            let mut dtex = None;
            let mut mtex = None;
            let c0 = OwnedTex::ensure(
                &mut s0,
                host,
                192,
                108,
                SCENE_FORMAT,
                interp.color_usage | MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
                "test_c0",
            )
            .unwrap();
            let c1 = OwnedTex::ensure(
                &mut s1,
                host,
                192,
                108,
                SCENE_FORMAT,
                interp.color_usage | MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
                "test_c1",
            )
            .unwrap();
            let o = OwnedTex::ensure(
                &mut out,
                host,
                192,
                108,
                SCENE_FORMAT,
                interp.output_usage | MTLTextureUsage::ShaderRead,
                "test_out",
            )
            .unwrap();
            let d = OwnedTex::ensure(
                &mut dtex,
                host,
                128,
                72,
                interp.key.depth,
                interp.depth_usage | MTLTextureUsage::ShaderRead,
                "test_d",
            )
            .unwrap();
            let m = OwnedTex::ensure(
                &mut mtex,
                host,
                128,
                72,
                MTLPixelFormat::RG16Float,
                interp.motion_usage | MTLTextureUsage::ShaderRead,
                "test_m",
            )
            .unwrap();

            let up = Upscale {
                jitter: [-0.25, 0.25],
                motion_scale: [1.0, 1.0],
                render: [128, 72],
                upscale: [192, 108],
                frame_time_ms: 100.0,
                camera_near: f32::MAX,
                camera_far: 0.1,
                camera_fov: 1.0471976,
                context_flags: 0x29,
                ..Default::default()
            };

            let cmd = host.queue.commandBuffer().unwrap();
            encode_interpolator_object(
                &interp.object,
                &cmd,
                &c0,
                &c1,
                &d,
                &m,
                &o,
                &up,
                (192, 108),
                0.1,
                true,
            );
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "depth_fmt={depth_fmt:?}");
        }
    }

    /// Converts an `f32` to IEEE-754 binary16 (`f16`) bits for filling `RG16Float` test textures.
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
    fn motion_vector_scale_and_warmup_place_moving_edge_at_midpoint() {
        let Some(host) = crate::metal::test_host() else { return };
        wait_idle();

        let (in_w, in_h) = (640usize, 360usize);
        let (out_w, out_h) = (1280usize, 720usize);
        let ratio = out_w / in_w;
        let bar_w_in = 32usize;
        let bar_w_out = bar_w_in * ratio;
        let shift_in = 24usize;

        let make_src = |w, h, fmt| {
            let mut slot = None;
            OwnedTex::ensure(&mut slot, host, w, h, fmt, MTLTextureUsage::ShaderRead, "fg_e2e_src").unwrap()
        };
        // Use the title's exact `Depth32Float_Stencil8` (260) + `RG16Float` (65) formats!
        let src_depth = make_src(in_w, in_h, MTLPixelFormat::Depth32Float_Stencil8);
        let src_motion = make_src(in_w, in_h, MTLPixelFormat::RG16Float);

        let make_scene_bgra = |bar_x: usize| -> Vec<u8> {
            let mut data = vec![0u8; out_w * out_h * 4];
            for y in 0..out_h {
                for x in 0..out_w {
                    let i = (y * out_w + x) * 4;
                    let v = if (bar_x..bar_x + bar_w_out).contains(&x) {
                        220u8 + (((x + y) & 7) as u8 * 4)
                    } else {
                        12u8 + (((x ^ y) & 3) as u8 * 2)
                    };
                    data[i] = v;
                    data[i + 1] = v;
                    data[i + 2] = v;
                    data[i + 3] = 255;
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
        let make_motion = |bar_x_in: usize, mv_bar_x: f32| -> Vec<u8> {
            let bx = f32_to_f16_bits(mv_bar_x);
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
        let upload = |bytes: &[u8], bpr: usize, dst: &Texture, opt: MTLBlitOption| {
            let buf = unsafe {
                host.device
                    .newBufferWithBytes_length_options(
                        std::ptr::NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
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

        for step in 0..6usize {
            let is_cut = step == 5;
            let bx_in = if is_cut { 300 } else { 80 + step * shift_in };
            let bx_out = bx_in * ratio;
            upload(&make_depth(bx_in), in_w * 4, &src_depth, MTLBlitOption::DepthFromDepthStencil);
            let mv = if step == 0 || is_cut { 0.0 } else { -(shift_in as f32) };
            upload(&make_motion(bx_in, mv), in_w * 4, &src_motion, MTLBlitOption::None);

            let up = Upscale {
                motion_scale: [1.0, 1.0],
                render: [in_w as u32, in_h as u32],
                upscale: [out_w as u32, out_h as u32],
                frame_time_ms: 83.3,
                camera_near: f32::MAX,
                camera_far: 0.1,
                camera_fov: 1.0471976,
                reset: is_cut,
                context_flags: 0x29,
                ..Default::default()
            };

            let cmd_cap = host.queue.commandBuffer().unwrap();
            capture_upscale(host, &cmd_cap, &up, &src_depth, &src_motion, step as u32);
            cmd_cap.commit();

            let target = prepare_scene_target(host, (out_w as u32, out_h as u32)).unwrap();
            upload(&make_scene_bgra(bx_out), out_w * 4, &target, MTLBlitOption::None);

            let cmd_fg = host.queue.commandBuffer().unwrap();
            let res = finish_scene_and_interpolate(host, &cmd_fg, (out_w as u32, out_h as u32)).unwrap();
            cmd_fg.commit();
            cmd_fg.waitUntilCompleted();
            assert_eq!(cmd_fg.status(), MTLCommandBufferStatus::Completed);

            if step < 3 || is_cut {
                assert!(
                    res.interpolated.is_empty(),
                    "step {step} (is_cut={is_cut}) must suppress duplicate warmup/cut output"
                );
            } else {
                let interp_tex = res.interpolated.first().expect("step >= 3 must produce interpolated midpoint");
                let readback = host
                    .device
                    .newBufferWithLength_options(out_w * out_h * 4, MTLResourceOptions::StorageModeShared)
                    .unwrap();
                let cmd_r = host.queue.commandBuffer().unwrap();
                let blit = cmd_r.blitCommandEncoder().unwrap();
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        &*interp_tex.0,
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
                let prev_c = ((80 + (step - 1) * shift_in) * ratio) as f32 + (bar_w_out as f32 - 1.0) * 0.5;
                let curr_c = bx_out as f32 + (bar_w_out as f32 - 1.0) * 0.5;
                let expected_mid = 0.5 * (prev_c + curr_c);
                assert!(
                    (centroid - expected_mid).abs() < 1.0,
                    "step {step}: interpolated centroid {centroid:.2} != expected midpoint {expected_mid:.2}"
                );
            }
        }
        wait_idle();
    }
}
