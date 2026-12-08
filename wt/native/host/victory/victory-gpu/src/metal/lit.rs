//! `XH_GPU_LIT=1`: the window shows the title's lit scene as its deferred
//! lighting leaves it, tone-mapped by the backend, with the title's
//! interface over it. The title's own chain after that point (temporal
//! anti-aliasing, FSR, its tone mapping) is bypassed for the picture: on
//! this backend it turned a lit scene into a black one (run z5, world frame
//! 80: lighting output mean 0.03-0.15, presented picture black), and the
//! user wants Metal's own upscaling in its place later (MetalFX).
//!
//! The lit scene is the 16-bit float colour texture the title's
//! `CS_ApplyCombinedDeferred*` programs write (`XH_GPU_LIT_PROGRAMS=<hash>,...`
//! names others). `XH_GPU_LIT_EXPOSURE=<scale>` (default 24) multiplies it
//! before the tone curve.

use std::sync::{Mutex, OnceLock};

use objc2_metal::{MTLPixelFormat, MTLTexture};

use super::Texture;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !cfg!(test) && std::env::var("XH_GPU_LIT").is_ok_and(|v| v == "1"))
}

pub(crate) fn exposure() -> f32 {
    static E: OnceLock<f32> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var("XH_GPU_LIT_EXPOSURE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if auto() { 1.0 } else { 24.0 })
    })
}

/// Whether `hash` is a program that leaves the lit scene.
pub(crate) fn program(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| match std::env::var("XH_GPU_LIT_PROGRAMS") {
        Ok(list) => list
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect(),
        // CS_ApplyCombinedDeferred, CS_ApplyCombinedDeferredAddFogMod.
        Err(_) => vec!["577248728544d74b".to_owned(), "e9f044cc2135ac16".to_owned()],
    })
    .iter()
    .any(|h| h == hash)
}

/// `XH_GPU_LIT_DESTIPPLE=<0..2>` (default 0): how the present pass reads
/// the lit scene (`present.rs`, `lit_scene`): 0 as it is; 1 each pixel
/// clamped to its neighbours' range (the stipple of hair and glass, and lone
/// bright pixels, that the title's temporal resolve would have averaged);
/// 2 that and a blend with its four neighbours (checkerboards). It rides in
/// the lit pass's `source.x`, which that pass did not read.
pub(crate) fn destipple() -> f32 {
    static D: OnceLock<f32> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("XH_GPU_LIT_DESTIPPLE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 2.0)
    })
}

/// `XH_GPU_LIT_SKIP_UPSCALER` (on with the lit view; `0`: off): the title's
/// upscaler is not run. The lit view shows the scene from before it, and its
/// passes were the three most expensive programs of a frame: 29.5 of 137 ms
/// of GPU time (run pc2, `gpu-times.txt`: FSR 4's model passes 12, 10 and 4).
pub(crate) fn skips_upscaler() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var("XH_GPU_LIT_SKIP_UPSCALER").map_or(true, |v| v.trim() != "0")
        })
}

/// `XH_GPU_LIT_AUTO=0` turns the backend's auto-exposure off (then
/// `XH_GPU_LIT_EXPOSURE` alone, default 24, scales the scene).
pub(crate) fn auto() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_LIT_AUTO").map_or(true, |v| v != "0"))
}

/// `XH_GPU_LIT_KEY` (default 0.25): the level the scene's mean luminance is
/// brought to before the tone curve.
pub(crate) fn key() -> f32 {
    static K: OnceLock<f32> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("XH_GPU_LIT_KEY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0.25)
    })
}

/// The scene's mean (auto-exposure): `scene` copied into a texture of its
/// size with every mip level, and the levels made; its last level is the
/// mean. Encoded into `commands` ahead of the present pass.
pub(crate) fn average(
    host: &super::Host,
    commands: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    scene: &Texture,
) -> Option<Texture> {
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLOrigin, MTLSize,
        MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
    };
    static MEAN: Mutex<Option<Texture>> = Mutex::new(None);
    let (w, h) = (scene.0.width(), scene.0.height());
    let mut mean = MEAN.lock().unwrap_or_else(|e| e.into_inner());
    if mean
        .as_ref()
        .is_none_or(|m| m.0.width() != w || m.0.height() != h)
    {
        // SAFETY: a plain 2D texture of the scene's size, with its levels.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA16Float,
                w,
                h,
                true,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        *mean = Some(super::Shared(
            host.device.newTextureWithDescriptor(&descriptor)?,
        ));
    }
    let texture = mean.clone()?;
    let blit = commands.blitCommandEncoder()?;
    // SAFETY: level 0 of two textures of the same size and format.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &scene.0,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: w, height: h, depth: 1 },
            &texture.0,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.generateMipmapsForTexture(&texture.0);
    blit.endEncoding();
    Some(texture)
}

static LATEST: Mutex<Option<Texture>> = Mutex::new(None);
static ALBEDO: Mutex<Option<Texture>> = Mutex::new(None);

/// `XH_GPU_LIT_AMBIENT=<level>` (default 0.0 while `ambient::on()` or native
/// Metal RT + RT resolve supplies in-pipeline indirect light, else 0.35): the
/// surfaces' own colour (the G-buffer's albedo) at this level is added to the
/// lit scene. 0 turns it off.
pub(crate) fn ambient() -> f32 {
    static A: OnceLock<f32> = OnceLock::new();
    *A.get_or_init(|| {
        std::env::var("XH_GPU_LIT_AMBIENT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(
                if super::ambient::on()
                    || (super::rt_accel::on() && super::ambient::rt_resolve_enabled())
                {
                    0.0
                } else {
                    0.35
                },
            )
    })
}

/// The size of the view the lit picture is of, and the frame it was last
/// drawn in. The title draws other views with G-buffers and lit scenes of
/// their own (one of 1280x736 beside the main 1280x720 once the player's
/// long hair is drawn, run nn1: its albedo all zero, its lit scene a few
/// tiles of hair); taken for the picture because it came later in the
/// frame, and was larger, it left the window black. The first size seen
/// stays the picture's until it has not been drawn for a while.
static MAIN: Mutex<Option<((usize, usize), u64)>> = Mutex::new(None);

/// Frames without the main view before another size takes its place.
const MAIN_GONE: u64 = 30;

/// Whether a texture of this size is the main view's (and notes it drawn).
fn main_view(size: (usize, usize)) -> bool {
    let frame = super::stats::C
        .frames
        .load(std::sync::atomic::Ordering::Relaxed);
    let mut main = MAIN.lock().unwrap_or_else(|e| e.into_inner());
    match *main {
        Some((s, _)) if s == size => {
            *main = Some((size, frame));
            true
        }
        Some((_, seen)) if frame.saturating_sub(seen) < MAIN_GONE => false,
        _ => {
            *main = Some((size, frame));
            true
        }
    }
}

/// A G-buffer pass began: its first target is the surfaces' albedo.
pub(crate) fn note_albedo(texture: &Texture) {
    if main_view((texture.0.width(), texture.0.height())) {
        *ALBEDO.lock().unwrap_or_else(|e| e.into_inner()) = Some(texture.clone());
    }
}

pub(crate) fn albedo() -> Option<Texture> {
    ALBEDO.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// What such a program wrote: its largest 16-bit float colour texture is
/// the scene.
pub(crate) fn note(written: &[Texture]) {
    let scene = written
        .iter()
        .filter(|t| t.0.pixelFormat() == MTLPixelFormat::RGBA16Float)
        .max_by_key(|t| t.0.width() * t.0.height());
    if let Some(scene) = scene
        && main_view((scene.0.width(), scene.0.height()))
    {
        *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = Some(scene.clone());
    }
}

/// The last lit scene, for the present.
pub(crate) fn latest() -> Option<Texture> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `XH_GPU_SHADOW_MASK_FILL=<u32>` (decimal or 0x hex): after the title's
/// shadow-mask programs run, their 32-bit integer outputs are cleared to
/// this. The title computes its sun shadows from ray-traced results
/// (`CS_TraceShadowRays*`, not translated): its masks came out all zero,
/// the whole scene in shadow, run z5. A test of that, and a stand-in.
pub(crate) fn shadow_fill() -> Option<u32> {
    static F: OnceLock<Option<u32>> = OnceLock::new();
    *F.get_or_init(|| {
        let v = std::env::var("XH_GPU_SHADOW_MASK_FILL").ok()?;
        let v = v.trim();
        match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        }
    })
}

/// Whether `hash` is one of the title's shadow-mask programs.
pub(crate) fn shadow_program(hash: &str) -> bool {
    const ALL: [&str; 15] = [
        "04e36794ef6fdf63",
        "0a5ecfee6b79e13b",
        "0ea6fac38d096770",
        "12b0005a30bc18a9",
        "1963cfb471a3cf19",
        "208e39fafbdf639d",
        "2889c21328c69e58",
        "47608b6c13152cd1",
        "5cf00dc39042edaf",
        "888af37a584acf98",
        "a7ea75e2653e54d1",
        "b1eb5db361c10621",
        "b53dd5baea7ac7da",
        "bc76c37f9fa3672b",
        "c07823591d4c66c0",
    ];
    ALL.contains(&hash)
}

/// `XH_GPU_FILL_AFTER=<hash>:<value>,...`: a test: after the compute program
/// `hash` runs, the single-channel 8-bit and float textures it wrote are
/// cleared to `value` (what would the picture be if a mask the program
/// leaves at zero were one?).
pub(crate) fn fill_after(hash: &str) -> Option<f32> {
    static LIST: OnceLock<Vec<(String, f32)>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_FILL_AFTER")
            .unwrap_or_default()
            .split(',')
            .filter_map(|e| {
                let (hash, value) = e.trim().split_once(':')?;
                Some((hash.to_owned(), value.parse().ok()?))
            })
            .collect()
    })
    .iter()
    .find(|(h, _)| h == hash)
    .map(|(_, v)| *v)
}

/// `XH_GPU_FILL_SKIPPED=<hash>:<value>,...`: a stand-in for a compute
/// program that has no host side (not translated): when the title
/// dispatches `hash`, the 2D textures its tables name as unordered views are
/// cleared to `value` instead (decimal or 0x hex; a float for float and
/// normalized formats, the integer for integer ones). For the title's shadow
/// rays (`CS_TraceShadowRays_Checkerboard` 559d9f0184e15fe3, it reads the
/// ray-tracing structures): "no hit", so that the mask programs after it
/// combine the shadow maps they do have, in place of
/// `XH_GPU_SHADOW_MASK_FILL` lighting everything.
pub(crate) fn fill_skipped(hash: &str) -> Option<f64> {
    static LIST: OnceLock<Vec<(String, f64)>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_FILL_SKIPPED")
            .unwrap_or_default()
            .split(',')
            .filter_map(|e| {
                let (hash, value) = e.trim().split_once(':')?;
                let value = match value.trim().strip_prefix("0x") {
                    Some(hex) => f64::from(u32::from_str_radix(hex, 16).ok()?),
                    None => value.trim().parse().ok()?,
                };
                Some((hash.trim().to_owned(), value))
            })
            .collect()
    })
    .iter()
    .find(|(h, _)| h == hash)
    .map(|(_, v)| *v)
}

/// Clears every 2D colour texture among `written` that can be a render
/// target to `value` in all channels, as [`fill`].
pub(crate) fn fill_any(
    commands: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    written: &[Texture],
    value: f64,
) {
    use objc2_metal::{
        MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLLoadAction, MTLRenderPassDescriptor,
        MTLStoreAction, MTLTextureType, MTLTextureUsage,
    };
    let mut done: Vec<*const std::ffi::c_void> = Vec::new();
    for t in written {
        let key = objc2::rc::Retained::as_ptr(&t.0).cast();
        if done.contains(&key)
            || t.0.textureType() != MTLTextureType::Type2D
            || !t.0.usage().contains(MTLTextureUsage::RenderTarget)
        {
            continue;
        }
        done.push(key);
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&t.0));
        a.setLoadAction(MTLLoadAction::Clear);
        a.setStoreAction(MTLStoreAction::Store);
        a.setClearColor(MTLClearColor {
            red: value,
            green: value,
            blue: value,
            alpha: value,
        });
        if let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&pass) {
            encoder.endEncoding();
        }
    }
}

/// Clears the single-channel 8-bit and float textures among `written` to
/// `value`, as [`fill`].
pub(crate) fn fill_float(
    commands: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    written: &[Texture],
    value: f32,
) {
    use objc2_metal::{
        MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLLoadAction, MTLRenderPassDescriptor,
        MTLStoreAction, MTLTextureUsage,
    };
    for t in written {
        let format = t.0.pixelFormat();
        if !matches!(
            format,
            MTLPixelFormat::R8Unorm
                | MTLPixelFormat::R16Float
                | MTLPixelFormat::R32Float
                | MTLPixelFormat::R16Unorm
        ) || !t.0.usage().contains(MTLTextureUsage::RenderTarget)
        {
            continue;
        }
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&t.0));
        a.setLoadAction(MTLLoadAction::Clear);
        a.setStoreAction(MTLStoreAction::Store);
        let v = f64::from(value);
        a.setClearColor(MTLClearColor {
            red: v,
            green: v,
            blue: v,
            alpha: v,
        });
        if let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&pass) {
            encoder.endEncoding();
        }
    }
}

/// Clears the 32-bit integer textures among `written` to `value` (a render
/// pass that only clears), in `commands`.
pub(crate) fn fill(
    commands: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    written: &[Texture],
    value: u32,
) {
    use objc2_metal::{
        MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLLoadAction, MTLRenderPassDescriptor,
        MTLStoreAction, MTLTextureUsage,
    };
    for t in written {
        let format = t.0.pixelFormat();
        if !matches!(
            format,
            MTLPixelFormat::R32Uint | MTLPixelFormat::RG32Uint | MTLPixelFormat::RGBA32Uint
        ) || !t.0.usage().contains(MTLTextureUsage::RenderTarget)
        {
            continue;
        }
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&t.0));
        a.setLoadAction(MTLLoadAction::Clear);
        a.setStoreAction(MTLStoreAction::Store);
        let v = f64::from(value);
        a.setClearColor(MTLClearColor {
            red: v,
            green: v,
            blue: v,
            alpha: v,
        });
        if let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&pass) {
            encoder.endEncoding();
        }
    }
}
