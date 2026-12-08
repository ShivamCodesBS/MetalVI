//! `XH_GPU_DEPTH_TWIN` (on by default; `0`: off; `float`: the first form,
//! below): the class plane of the title's tiled lighting, made real on Metal.
//!
//! The title writes each pixel's material class into the depth plane of a
//! 16-bit depth-stencil texture of the console's (DXGI 118,
//! D16_UNORM_S8_UINT), through unordered views, from a compute program
//! (`CS_GenerateMaterialMasks`), then draws each class at depth
//! `class * as_float(0x37800080)` (about class / 65535) with the depth test
//! EQUAL (`VS_TiledLighting` + `TL_PS_*`, `PS_SSSResolve`). Metal gives a
//! depth texture no unordered access, and the host texture is
//! `Depth32Float_Stencil8`: the views were null and every tiled lighting
//! draw failed its test.
//!
//! Here such a texture (2D, one level, one sample) gets a twin: an
//! `R16Uint` texture of its size (and an `R16Unorm` view of it), which the
//! title's unordered views and its 16-bit shader views of the depth plane
//! name instead (`heaps.rs`, `unordered_view`, `texture_view`). Before a
//! render pass that has the texture as its depth target, a pass of ours
//! writes each twin texel's code into the depth plane as the vertex program
//! computes the depth it tests against (`float(code) * as_float(0x37800080)`,
//! the same single multiply, so EQUAL holds bit for bit on a 32-bit float
//! plane). The stencil plane is kept (loaded and stored, not written).
//! The smallest form of the Windows path's twin (`crate::resource::Twin`,
//! `HostList::pass_plane`).
//!
//! That first form (`XH_GPU_DEPTH_TWIN=float`) lit about 2% of the screen
//! (run ng1: 80 tiled lighting draws with work to do, the lit target 97.7%
//! zero after them): the depth a rasteriser gives a flat triangle is not
//! bit for bit the vertex program's on this GPU. The default form does what
//! the console does: the host texture of such a depth texture is
//! `Depth16Unorm` (the title uses its stencil plane for nothing: every draw
//! with it as depth target is one of these, EQUAL without write and without
//! stencil, run ng1), the pass writes `code / 65535`, and both sides of the
//! test are the same 16-bit code after the conversion to the plane's format.
//!
//! The stencil plane has a twin of its own (`R8Uint`): the program that
//! writes the classes into the depth plane writes a byte of flags for each
//! pixel into the stencil plane afterwards, through an R8_UINT view of
//! plane slice 1. Both views named the one 16-bit twin at first, the flags
//! went over the classes, and the plane came out all zero but for a hundred
//! texels (run nh1: codes 0: 921,491, 5: 67, 30: 42 of 921,600).
//!
//! shortcut: the plane is drawn from the twin before every pass with that
//! depth target, written since or not; depth the title draws or clears into
//! that plane is replaced by the twin's. The stencil twin is read and
//! written through views only: no draw's stencil test sees it (none tests
//! stencil with such a texture, run ng1).

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLCompareFunction,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDepthStencilDescriptor,
    MTLDepthStencilState, MTLDevice, MTLFence, MTLLibrary, MTLLoadAction, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLRenderStages, MTLSize, MTLStorageMode,
    MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use super::textures::{HostTexture, Target};
use super::{Host, Shared, Texture};

#[cfg(test)]
thread_local! {
    static TEST_DEPTH_TWIN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    /// A `Depth16Unorm` plane (the default).
    Sixteen,
    /// The stand-in `Depth32Float_Stencil8` plane, written as a float.
    Float,
}

fn mode() -> Mode {
    #[cfg(test)]
    if let Some(on) = TEST_DEPTH_TWIN.with(|c| c.get()) {
        return if on { Mode::Sixteen } else { Mode::Off };
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    if cfg!(test) {
        return Mode::Off;
    }
    *MODE.get_or_init(
        || match std::env::var("XH_GPU_DEPTH_TWIN").as_deref().map(str::trim) {
            Ok("0" | "off") => Mode::Off,
            Ok("float") => Mode::Float,
            _ => Mode::Sixteen,
        },
    )
}

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether a texture of DXGI format `dxgi` made with these flags and this
/// shape gets a twin.
fn wants(
    dxgi: u32,
    depth_and_unordered: bool,
    kind: MTLTextureType,
    mips: u32,
    samples: u32,
) -> bool {
    on() && depth_and_unordered
        && (118..=120).contains(&dxgi)
        && kind == MTLTextureType::Type2D
        && mips == 1
        && samples == 1
}

/// The host format of a depth texture that gets a twin, if it is not the
/// one its DXGI format has by itself: 16-bit depth, as on the console.
pub(crate) fn plane_format(
    dxgi: u32,
    depth_and_unordered: bool,
    two_d: bool,
    mips: u32,
    samples: u32,
) -> Option<super::format::Format> {
    let kind = if two_d {
        MTLTextureType::Type2D
    } else {
        MTLTextureType::Type3D
    };
    (mode() == Mode::Sixteen && wants(dxgi, depth_and_unordered, kind, mips, samples))
        .then(|| super::format::of(55, true))
        .flatten()
}

/// The twin of a depth texture the title also writes as unordered access:
/// the `R16Uint` texture, and an `R16Unorm` view of it.
pub(crate) struct Twin {
    pub(crate) uint: Texture,
    pub(crate) unorm: Texture,
    /// The stencil plane's: `R8Uint` (channel `.r` for plane-slice-1 R8_UINT views).
    pub(crate) stencil: Texture,
    /// Swizzled `R8Uint` view (`.r -> .g`) for D3D12 `X*_TYPELESS_G8*` stencil SRVs.
    pub(crate) stencil_g: Texture,
}

/// Lazily-allocated `R16Uint`/`R16Unorm` UAV twin for `DXGI_FORMAT_R16_TYPELESS`
/// (`dxgi == 53`) depth+UAV textures (such as local-light 6-face paraboloid/cubemap
/// shadow maps populated via `CS_DepthCopy`).
///
/// The title creates hundreds of `R16_TYPELESS` shadow maps, of which only a handful
/// are actively copied via compute UAV in any scene, so the backing Metal texture is
/// allocated strictly on first `unordered_r16_depth()` access (~15-30 MB instead of
/// ~900+ MB).
pub(crate) struct LazyDepthTwin {
    inner: OnceLock<Option<DepthUavTwin>>,
    /// True whenever the real `Depth16Unorm` texture was modified by a render
    /// pass, depth clear, or copy since the last compute UAV sync. When true,
    /// we seed `twin.unorm` from `Depth16Unorm` before compute writes so
    /// partial-slice dispatches (like `CS_DepthCopy` copying 1 face of a 6-face
    /// cubemap) never overwrite untouched rasterized slices with stale/zero data.
    depth_ahead: AtomicBool,
}

struct DepthUavTwin {
    uint: Texture,
    unorm: Texture,
    views: Mutex<HashMap<(usize, usize, u32, u32), Texture>>,
}

impl LazyDepthTwin {
    fn new() -> Self {
        Self {
            inner: OnceLock::new(),
            depth_ahead: AtomicBool::new(true),
        }
    }

    /// The twin's underlying Metal allocation (`R16Uint`), once materialized.
    pub(crate) fn uint(&self) -> Option<&Texture> {
        self.inner.get().and_then(|o| o.as_ref()).map(|t| &t.uint)
    }

    pub(crate) fn mark_depth_ahead(&self) {
        self.depth_ahead.store(true, Ordering::Relaxed);
    }

    fn take_depth_ahead(&self) -> bool {
        self.depth_ahead.swap(false, Ordering::Relaxed)
    }
}

/// Whether an `R16_TYPELESS` (`dxgi == 53`) depth+UAV texture gets a lazy UAV twin.
pub(crate) fn lazy_r16_depth(
    dxgi: u32,
    depth_and_unordered: bool,
    kind: MTLTextureType,
    mips: u32,
    samples: u32,
) -> Option<LazyDepthTwin> {
    if on()
        && depth_and_unordered
        && dxgi == 53
        && matches!(kind, MTLTextureType::Type2D | MTLTextureType::Type2DArray)
        && mips == 1
        && samples == 1
    {
        Some(LazyDepthTwin::new())
    } else {
        None
    }
}

/// For `heaps::unordered_view`: lazily materializes and returns an `R16Uint` or
/// `R16Unorm` view of a `DXGI_FORMAT_R16_TYPELESS` depth+UAV texture's twin.
pub(crate) fn unordered_r16_depth(
    host: &Host,
    texture: &HostTexture,
    desc: Option<&[u32; 10]>,
) -> Option<Texture> {
    let lazy = texture.depth_uav_twin.as_ref()?;
    if desc.is_some_and(|d| d[2] != 0) {
        return None;
    }
    // Materialize the backing `Depth16Unorm` texture too so any stand-in SRVs refresh
    // on their next sync to sample the live depth slices we flush into it.
    let backing = texture.texture();
    let own_kind = backing.textureType();
    let twin = lazy
        .inner
        .get_or_init(|| {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(own_kind);
            descriptor.setPixelFormat(MTLPixelFormat::R16Uint);
            // SAFETY: dimensions match the live backing Metal texture.
            unsafe {
                descriptor.setWidth(texture.width as usize);
                descriptor.setHeight(texture.height as usize);
                descriptor.setMipmapLevelCount(1);
                descriptor.setArrayLength(texture.slices as usize);
            }
            descriptor.setUsage(
                MTLTextureUsage::ShaderRead
                    | MTLTextureUsage::ShaderWrite
                    | MTLTextureUsage::PixelFormatView,
            );
            descriptor.setStorageMode(MTLStorageMode::Private);
            let uint = host.device.newTextureWithDescriptor(&descriptor)?;
            // SAFETY: single mip, full slice range, same-size format reinterpretation.
            let unorm = unsafe {
                uint.newTextureViewWithPixelFormat_textureType_levels_slices(
                    MTLPixelFormat::R16Unorm,
                    own_kind,
                    NSRange {
                        location: 0,
                        length: 1,
                    },
                    NSRange {
                        location: 0,
                        length: texture.slices as usize,
                    },
                )
            }?;
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                tracing::info!(
                    width = texture.width,
                    height = texture.height,
                    slices = texture.slices,
                    array = own_kind == MTLTextureType::Type2DArray,
                    "XH_GPU_DEPTH_TWIN: lazily allocated R16 depth UAV twin"
                );
            }
            Some(DepthUavTwin {
                uint: Shared(uint),
                unorm: Shared(unorm),
                views: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()?;
    let (req_kind, first_slice, req_slices) = match desc {
        None => (own_kind, 0, texture.slices),
        Some(d) => match d[1] {
            4 => (MTLTextureType::Type2D, 0, 1),
            5 => (MTLTextureType::Type2DArray, d[3], d[4]),
            _ => return None,
        },
    };
    if first_slice >= texture.slices {
        return None;
    }
    let req_slices = if req_kind == MTLTextureType::Type2D {
        1
    } else {
        req_slices.min(texture.slices - first_slice).max(1)
    };
    let pixel = if desc.is_some_and(|d| d[0] == 57) {
        MTLPixelFormat::R16Uint
    } else {
        MTLPixelFormat::R16Unorm
    };
    if req_kind == own_kind && first_slice == 0 && req_slices == texture.slices {
        return Some(if pixel == MTLPixelFormat::R16Uint {
            twin.uint.clone()
        } else {
            twin.unorm.clone()
        });
    }
    let key = (pixel.0, req_kind.0, first_slice, req_slices);
    let mut views = twin.views.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(view) = views.get(&key) {
        return Some(view.clone());
    }
    // SAFETY: slice range was checked against `texture.slices`, single mip, PixelFormatView set.
    let view = unsafe {
        twin.uint
            .newTextureViewWithPixelFormat_textureType_levels_slices(
                pixel,
                req_kind,
                NSRange {
                    location: 0,
                    length: 1,
                },
                NSRange {
                    location: first_slice as usize,
                    length: req_slices as usize,
                },
            )
    }?;
    let view = Shared(view);
    views.insert(key, view.clone());
    Some(view)
}

/// A twin for a texture of DXGI format `dxgi` made with these flags and
/// this shape, if it is one that gets one.
pub(crate) fn make(
    host: &Host,
    dxgi: u32,
    depth_and_unordered: bool,
    kind: MTLTextureType,
    (width, height): (u32, u32),
    mips: u32,
    samples: u32,
) -> Option<Twin> {
    if !wants(dxgi, depth_and_unordered, kind, mips, samples) {
        return None;
    }
    let descriptor = MTLTextureDescriptor::new();
    descriptor.setTextureType(MTLTextureType::Type2D);
    descriptor.setPixelFormat(MTLPixelFormat::R16Uint);
    // SAFETY: the size of a texture Metal made already.
    unsafe {
        descriptor.setWidth(width as usize);
        descriptor.setHeight(height as usize);
    }
    descriptor.setUsage(
        MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite
            | MTLTextureUsage::PixelFormatView,
    );
    descriptor.setStorageMode(MTLStorageMode::Private);
    let uint = host.device.newTextureWithDescriptor(&descriptor)?;
    // SAFETY: one level and one slice of a 2D texture made with the right
    // to be seen in another format of the same size.
    let unorm = unsafe {
        uint.newTextureViewWithPixelFormat_textureType_levels_slices(
            MTLPixelFormat::R16Unorm,
            MTLTextureType::Type2D,
            NSRange {
                location: 0,
                length: 1,
            },
            NSRange {
                location: 0,
                length: 1,
            },
        )
    }?;
    descriptor.setPixelFormat(MTLPixelFormat::R8Uint);
    descriptor.setUsage(
        MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite
            | MTLTextureUsage::PixelFormatView,
    );
    let stencil = host.device.newTextureWithDescriptor(&descriptor)?;
    let stencil_swizzle = objc2_metal::MTLTextureSwizzleChannels {
        red: objc2_metal::MTLTextureSwizzle::Zero,
        green: objc2_metal::MTLTextureSwizzle::Red,
        blue: objc2_metal::MTLTextureSwizzle::Zero,
        alpha: objc2_metal::MTLTextureSwizzle::One,
    };
    // SAFETY: 2D single-level/slice swizzled view of `stencil` (`R8Uint`, `PixelFormatView`).
    let stencil_g = unsafe {
        stencil.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
            MTLPixelFormat::R8Uint,
            MTLTextureType::Type2D,
            NSRange {
                location: 0,
                length: 1,
            },
            NSRange {
                location: 0,
                length: 1,
            },
            stencil_swizzle,
        )
    }?;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            dxgi,
            width,
            height,
            "XH_GPU_DEPTH_TWIN: a 16-bit twin for a depth texture the title writes as unordered access"
        );
    }
    Some(Twin {
        uint: Shared(uint),
        unorm: Shared(unorm),
        stencil: Shared(stencil),
        stencil_g: Shared(stencil_g),
    })
}

/// Whether DXGI format `dxgi` names the stencil plane of a depth-stencil
/// texture (X16_TYPELESS_G8_UINT, X24_TYPELESS_G8_UINT,
/// X32_TYPELESS_G8X24_UINT).
fn stencil_format(dxgi: u32) -> bool {
    matches!(dxgi, 120 | 22 | 47)
}

/// For `heaps::unordered_view`: an unordered view of a texture with a twin
/// is a twin: of plane slice 1 (or in a stencil format) the stencil one,
/// else the depth plane's, as `R16Uint` for R16_UINT and `R16Unorm`
/// otherwise. (`desc`: the view's words: format, dimension, level, plane
/// slice.)
pub(crate) fn unordered(texture: &HostTexture, desc: Option<&[u32; 10]>) -> Option<Texture> {
    let twin = texture.twin.as_ref()?;
    let Some(d) = desc else {
        return Some(twin.unorm.clone());
    };
    if d[2] != 0 {
        return None;
    }
    Some(if d[3] != 0 || stencil_format(d[0]) {
        twin.stencil.clone()
    } else if d[0] == 57 {
        twin.uint.clone()
    } else {
        twin.unorm.clone()
    })
}

/// For `heaps::texture_view`: a view of a texture with a twin that reads a
/// twin: of the stencil plane (a 2D view of plane slice 1, or in a stencil
/// format) the stencil one; a 16-bit view of the depth plane (R16_TYPELESS,
/// R16_UNORM, R16_UINT, R16_UNORM_X8_TYPELESS) the depth plane's. Its depth
/// views (D16, the texture's own format) read the plane itself.
pub(crate) fn shader(texture: &HostTexture, desc: Option<&[u32; 10]>) -> Option<Texture> {
    let twin = texture.twin.as_ref()?;
    let d = desc?;
    if stencil_format(d[0]) {
        return Some(twin.stencil_g.clone());
    }
    if d[1] == 4 && d[6] != 0 {
        return Some(twin.stencil.clone());
    }
    match d[0] {
        57 => Some(twin.uint.clone()),
        53 | 56 | 119 => Some(twin.unorm.clone()),
        _ => None,
    }
}

const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct PlaneCorner {
    float4 position [[position]];
};

vertex PlaneCorner xh_plane_vertex(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    PlaneCorner out;
    out.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

struct PlaneDepth {
    float depth [[depth(any)]];
};

// The depth `VS_TiledLighting` gives class `code`: the same one multiply.
fragment PlaneDepth xh_plane_fragment(PlaneCorner in [[stage_in]], texture2d<uint, access::read> twin [[texture(0)]]) {
    uint code = twin.read(uint2(in.position.xy)).r;
    PlaneDepth out;
    out.depth = float(code) * as_type<float>(0x37800080u);
    return out;
}

// For a 16-bit plane: the code itself once the depth is stored.
fragment PlaneDepth xh_plane_fragment16(PlaneCorner in [[stage_in]], texture2d<uint, access::read> twin [[texture(0)]]) {
    uint code = twin.read(uint2(in.position.xy)).r;
    PlaneDepth out;
    out.depth = float(code) / 65535.0;
    return out;
}

// For a 16-bit depth array plane (e.g. local-light 6-face shadow maps copied by compute).
fragment PlaneDepth xh_plane_fragment16_array(
    PlaneCorner in [[stage_in]],
    texture2d_array<uint, access::read> twin [[texture(0)]],
    constant uint &slice [[buffer(0)]]
) {
    uint code = twin.read(uint2(in.position.xy), slice).r;
    PlaneDepth out;
    out.depth = float(code) / 65535.0;
    return out;
}

// Seed the R16Unorm UAV twin from the live Depth16Unorm backing texture before
// partial-slice compute writes so untouched slices/texels are preserved.
kernel void xh_seed_r16_twin(
    depth2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < dst.get_width() && gid.y < dst.get_height()) {
        dst.write(float4(src.read(gid), 0.0, 0.0, 1.0), gid);
    }
}

kernel void xh_seed_r16_twin_array(
    depth2d_array<float, access::read> src [[texture(0)]],
    texture2d_array<float, access::write> dst [[texture(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x < dst.get_width() && gid.y < dst.get_height() && gid.z < dst.get_array_size()) {
        dst.write(float4(src.read(gid.xy, gid.z), 0.0, 0.0, 1.0), gid.xy, gid.z);
    }
}
"#;

struct Pass {
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
}
// SAFETY: pipeline and depth-stencil states are immutable and free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(host: &Host, sixteen: bool) -> Option<&'static Pass> {
    static PASS: [OnceLock<Option<Pass>>; 2] = [OnceLock::new(), OnceLock::new()];
    PASS[usize::from(sixteen)].get_or_init(|| {
        let library = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "the depth twin pass's own shaders do not compile"))
            .ok()?;
        let function = |name: &str| library.newFunctionWithName(&NSString::from_str(name));
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(function("xh_plane_vertex").as_deref());
        if sixteen {
            descriptor.setFragmentFunction(function("xh_plane_fragment16").as_deref());
            descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth16Unorm);
        } else {
            descriptor.setFragmentFunction(function("xh_plane_fragment").as_deref());
            descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float_Stencil8);
            descriptor.setStencilAttachmentPixelFormat(MTLPixelFormat::Depth32Float_Stencil8);
        }
        let pipeline = host
            .device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no pipeline for the depth twin pass"))
            .ok()?;
        let d = MTLDepthStencilDescriptor::new();
        d.setDepthCompareFunction(MTLCompareFunction::Always);
        d.setDepthWriteEnabled(true);
        let depth = host.device.newDepthStencilStateWithDescriptor(&d)?;
        Some(Pass { pipeline, depth })
    })
    .as_ref()
}

fn pass_array(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let library = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "the depth twin array pass's own shaders do not compile"))
            .ok()?;
        let function = |name: &str| library.newFunctionWithName(&NSString::from_str(name));
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(function("xh_plane_vertex").as_deref());
        descriptor.setFragmentFunction(function("xh_plane_fragment16_array").as_deref());
        descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth16Unorm);
        let pipeline = host
            .device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no pipeline for the depth twin array pass"))
            .ok()?;
        let d = MTLDepthStencilDescriptor::new();
        d.setDepthCompareFunction(MTLCompareFunction::Always);
        d.setDepthWriteEnabled(true);
        let depth = host.device.newDepthStencilStateWithDescriptor(&d)?;
        Some(Pass { pipeline, depth })
    })
    .as_ref()
}

struct SeedPipelines {
    plane_2d: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    plane_array: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}
// SAFETY: Metal compute pipeline states are immutable and thread-safe.
unsafe impl Send for SeedPipelines {}
unsafe impl Sync for SeedPipelines {}

fn seed_pipelines(host: &Host) -> Option<&'static SeedPipelines> {
    static SEED: OnceLock<Option<SeedPipelines>> = OnceLock::new();
    SEED.get_or_init(|| {
        let library = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "the depth twin seed shaders do not compile"))
            .ok()?;
        let f2d = library.newFunctionWithName(&NSString::from_str("xh_seed_r16_twin"))?;
        let farr = library.newFunctionWithName(&NSString::from_str("xh_seed_r16_twin_array"))?;
        let plane_2d = host
            .device
            .newComputePipelineStateWithFunction_error(&f2d)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no 2D seed pipeline for R16 depth twin"))
            .ok()?;
        let plane_array = host
            .device
            .newComputePipelineStateWithFunction_error(&farr)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no array seed pipeline for R16 depth twin"))
            .ok()?;
        Some(SeedPipelines { plane_2d, plane_array })
    })
    .as_ref()
}

/// Copies the live `Depth16Unorm` backing texture into the `R16Unorm` UAV twin
/// if the depth buffer was modified since the last UAV sync. Runs on the active
/// compute encoder right before the title's compute dispatch writes into the twin.
pub(crate) fn seed_r16_twin_if_needed(
    host: &Host,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    texture: &HostTexture,
    concurrent: bool,
) -> bool {
    let Some(lazy) = texture.depth_uav_twin.as_ref() else {
        return false;
    };
    let Some(twin) = lazy.inner.get().and_then(|o| o.as_ref()) else {
        return false;
    };
    if !lazy.take_depth_ahead() {
        return false;
    }
    let backing = texture.texture();
    if backing.pixelFormat() != MTLPixelFormat::Depth16Unorm {
        return false;
    }
    let Some(pipes) = seed_pipelines(host) else {
        return false;
    };
    let is_array = twin.unorm.textureType() == MTLTextureType::Type2DArray;
    encoder.setComputePipelineState(if is_array {
        &pipes.plane_array
    } else {
        &pipes.plane_2d
    });
    // SAFETY: `backing` (`Depth16Unorm`) and `twin.unorm` (`R16Unorm`) have identical dimensions and slice count.
    unsafe {
        encoder.setTexture_atIndex(Some(&*backing.0), 0);
        encoder.setTexture_atIndex(Some(&*twin.unorm.0), 1);
    }
    let w = texture.width.max(1) as usize;
    let h = texture.height.max(1) as usize;
    let d = if is_array {
        texture.slices.max(1) as usize
    } else {
        1
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: w.div_ceil(8),
            height: h.div_ceil(8),
            depth: d,
        },
        MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        },
    );
    if concurrent {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Textures);
    }
    true
}

/// Flushes all slices of a `DXGI_FORMAT_R16_TYPELESS` (`Depth16Unorm`) texture's
/// lazy UAV twin back into its real `Depth16Unorm` slices so subsequent dynamic
/// depth-render passes and `image_sample_c_lz` shadow reads see the compute output.
pub(crate) fn flush_r16_depth(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &HostTexture,
    wait_fence: Option<&ProtocolObject<dyn MTLFence>>,
) -> bool {
    let Some(twin) = texture
        .depth_uav_twin
        .as_ref()
        .and_then(|l| l.inner.get().and_then(|o| o.as_ref()))
    else {
        return false;
    };
    let backing = texture.texture();
    if backing.pixelFormat() != MTLPixelFormat::Depth16Unorm {
        return false;
    }
    let is_array = twin.uint.textureType() == MTLTextureType::Type2DArray;
    let Some(pass) = (if is_array {
        pass_array(host)
    } else {
        pass(host, true)
    }) else {
        return false;
    };
    for slice in 0..texture.slices {
        let descriptor = MTLRenderPassDescriptor::new();
        let depth = descriptor.depthAttachment();
        depth.setTexture(Some(&*backing.0));
        depth.setSlice(slice as usize);
        depth.setLoadAction(MTLLoadAction::DontCare);
        depth.setStoreAction(MTLStoreAction::Store);
        let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&descriptor) else {
            return false;
        };
        encoder.setLabel(Some(&NSString::from_str("depth r16 twin flush")));
        if slice == 0
            && let Some(fence) = wait_fence
        {
            encoder.waitForFence_beforeStages(fence, MTLRenderStages::Fragment);
        }
        encoder.setRenderPipelineState(&pass.pipeline);
        encoder.setDepthStencilState(Some(&pass.depth));
        // SAFETY: `twin.uint` is a live texture matching `backing`'s dimensions and slice count.
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(&*twin.uint.0), 0);
            if is_array {
                encoder.setFragmentBytes_length_atIndex(
                    NonNull::from(&slice).cast(),
                    std::mem::size_of::<u32>(),
                    0,
                );
            }
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        encoder.endEncoding();
    }
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            width = texture.width,
            height = texture.height,
            slices = texture.slices,
            "XH_GPU_DEPTH_TWIN: flushed R16 depth UAV twin to Depth16Unorm"
        );
    }
    true
}

/// Draws `target`'s twin into its depth plane, a render pass of its own in
/// `commands` (no other encoder may be open). False if there is nothing to
/// do or it could not be done.
pub(crate) fn draw(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    target: &Target,
) -> bool {
    let Some(twin) = target.texture.twin.as_ref() else {
        return false;
    };
    let sixteen = match target.texture.texture().pixelFormat() {
        MTLPixelFormat::Depth16Unorm => true,
        MTLPixelFormat::Depth32Float_Stencil8 => false,
        _ => return false,
    };
    if target.level != 0 {
        return false;
    }
    let Some(pass) = pass(host, sixteen) else {
        return false;
    };
    let descriptor = MTLRenderPassDescriptor::new();
    let depth = descriptor.depthAttachment();
    depth.setTexture(Some(&target.texture.texture()));
    depth.setSlice(target.slice as usize);
    depth.setLoadAction(MTLLoadAction::DontCare);
    depth.setStoreAction(MTLStoreAction::Store);
    if !sixteen {
        let stencil = descriptor.stencilAttachment();
        stencil.setTexture(Some(&target.texture.texture()));
        stencil.setSlice(target.slice as usize);
        stencil.setLoadAction(MTLLoadAction::Load);
        stencil.setStoreAction(MTLStoreAction::Store);
    }
    let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&descriptor) else {
        return false;
    };
    encoder.setLabel(Some(&NSString::from_str("depth twin into its plane")));
    encoder.setRenderPipelineState(&pass.pipeline);
    encoder.setDepthStencilState(Some(&pass.depth));
    // SAFETY: the twin is a live texture of the plane's size.
    unsafe {
        encoder.setFragmentTexture_atIndex(Some(&*twin.uint.0), 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    encoder.endEncoding();
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            width = target.texture.width,
            height = target.texture.height,
            "XH_GPU_DEPTH_TWIN: a depth plane drawn from its twin before a pass"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceDesc;
    use objc2_metal::{
        MTLBuffer, MTLCommandQueue, MTLComputeCommandEncoder, MTLResourceOptions, MTLSize,
    };

    #[test]
    fn r16_typeless_array_uav_twin_flushes_all_slices_to_depth16() {
        let Some(host) = Host::new() else {
            return;
        };
        TEST_DEPTH_TWIN.with(|c| c.set(Some(true)));
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_DEPTH_TWIN.with(|c| c.set(None));
            }
        }
        let _reset = Reset;

        let desc = ResourceDesc {
            dimension: 3, // TEXTURE_2D
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 6,
            mip_levels: 1,
            format: 53, // DXGI_FORMAT_R16_TYPELESS
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0x2 | 0x4, // DEPTH_STENCIL | UNORDERED_ACCESS
        };
        let tex = HostTexture::make(&host, &desc, 0).expect("make R16_TYPELESS 2D array depth+uav");
        assert!(
            tex.depth_uav_twin.is_some(),
            "should have lazy depth UAV twin"
        );
        assert!(
            tex.depth_uav_twin.as_ref().unwrap().uint().is_none(),
            "twin must be lazy until UAV access"
        );
        assert_eq!(tex.format.metal, MTLPixelFormat::Depth16Unorm);

        // Request an R16_UNORM Texture2DArray UAV (d[0]=56, d[1]=5, d[2]=0, d[3]=0, d[4]=6)
        let uav_desc = [56u32, 5, 0, 0, 6, 0, 0, 0, 0, 0];
        let uav =
            unordered_r16_depth(&host, &tex, Some(&uav_desc)).expect("lazy R16Unorm array UAV");
        assert_eq!(uav.pixelFormat(), MTLPixelFormat::R16Unorm);
        assert_eq!(uav.textureType(), MTLTextureType::Type2DArray);
        assert_eq!(uav.arrayLength(), 6);
        assert!(
            tex.depth_uav_twin.as_ref().unwrap().uint().is_some(),
            "twin materialized on UAV access"
        );

        // Write distinct depth values into all 6 slices via compute, flush to Depth16Unorm,
        // and read back all 6 slices from the real Depth16Unorm texture via a compute shader.
        let src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void write_slices(texture2d_array<float, access::write> out [[texture(0)]], uint3 gid [[thread_position_in_grid]]) {
            if (gid.x < 8 && gid.y < 8 && gid.z < 6) {
                float v = float((gid.z + 1) * 10000) / 65535.0;
                out.write(float4(v, 0.0, 0.0, 1.0), gid.xy, gid.z);
            }
        }
        kernel void read_depth(depth2d_array<float, access::read> depth [[texture(0)]], device float *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
            if (gid < 6) {
                out[gid] = depth.read(uint2(3, 4), gid);
            }
        }
        "#;
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .expect("compile test shaders");
        let w_pso = host
            .device
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("write_slices"))
                    .unwrap(),
            )
            .unwrap();
        let r_pso = host
            .device
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("read_depth"))
                    .unwrap(),
            )
            .unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(6 * 4, MTLResourceOptions::StorageModeShared)
            .unwrap();

        let cb = host.queue.commandBuffer().unwrap();
        {
            let ce = cb.computeCommandEncoder().unwrap();
            ce.setComputePipelineState(&w_pso);
            unsafe {
                ce.setTexture_atIndex(Some(&*uav.0), 0);
            }
            ce.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 6,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            ce.endEncoding();
        }
        assert!(
            flush_r16_depth(&host, &cb, &tex, None),
            "flush_r16_depth should succeed"
        );
        {
            let ce = cb.computeCommandEncoder().unwrap();
            ce.setComputePipelineState(&r_pso);
            unsafe {
                ce.setTexture_atIndex(Some(&*tex.texture().0), 0);
                ce.setBuffer_offset_atIndex(Some(&out_buf), 0, 0);
            }
            ce.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 6,
                    height: 1,
                    depth: 1,
                },
            );
            ce.endEncoding();
        }
        cb.commit();
        cb.waitUntilCompleted();

        let got =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const f32, 6) };
        for s in 0..6 {
            let expected = ((s + 1) * 10000) as f32 / 65535.0;
            assert!(
                (got[s] - expected).abs() < 1e-4,
                "slice {s}: got {}, expected {}",
                got[s],
                expected
            );
        }

        // Now simulate a partial-slice update: mark depth ahead (as after dynamic
        // rasterization into Depth16Unorm), seed the twin from Depth16Unorm, then
        // write ONLY slice 2 via compute and flush back. Untouched slices 0,1,3,4,5
        // must keep their previous Depth16Unorm values intact!
        let partial_src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void write_slice2(texture2d_array<float, access::write> out [[texture(0)]], uint2 gid [[thread_position_in_grid]]) {
            if (gid.x < 8 && gid.y < 8) {
                out.write(float4(55000.0 / 65535.0, 0.0, 0.0, 1.0), gid, 2);
            }
        }
        "#;
        let plib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(partial_src), None)
            .expect("compile partial test");
        let p_pso = host
            .device
            .newComputePipelineStateWithFunction_error(
                &plib
                    .newFunctionWithName(&NSString::from_str("write_slice2"))
                    .unwrap(),
            )
            .unwrap();
        // First zero out the twin to prove seeding genuinely restores slices 0,1,3,4,5 from Depth16Unorm.
        let clear_src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void zero_all(texture2d_array<float, access::write> out [[texture(0)]], uint3 gid [[thread_position_in_grid]]) {
            if (gid.x < 8 && gid.y < 8 && gid.z < 6) {
                out.write(float4(0.0, 0.0, 0.0, 1.0), gid.xy, gid.z);
            }
        }
        "#;
        let clib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(clear_src), None)
            .expect("compile zero test");
        let c_pso = host
            .device
            .newComputePipelineStateWithFunction_error(
                &clib
                    .newFunctionWithName(&NSString::from_str("zero_all"))
                    .unwrap(),
            )
            .unwrap();

        tex.mark_depth_ahead();
        let cb2 = host.queue.commandBuffer().unwrap();
        {
            let ce = cb2.computeCommandEncoder().unwrap();
            ce.setComputePipelineState(&c_pso);
            unsafe {
                ce.setTexture_atIndex(Some(&*uav.0), 0);
            }
            ce.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 6,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            assert!(
                seed_r16_twin_if_needed(&host, &ce, &tex, false),
                "seed_r16_twin_if_needed should run when depth_ahead is set"
            );
            assert!(
                !seed_r16_twin_if_needed(&host, &ce, &tex, false),
                "second seed should be a no-op"
            );
            ce.setComputePipelineState(&p_pso);
            unsafe {
                ce.setTexture_atIndex(Some(&*uav.0), 0);
            }
            ce.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            ce.endEncoding();
        }
        assert!(
            flush_r16_depth(&host, &cb2, &tex, None),
            "second flush should succeed"
        );
        {
            let ce = cb2.computeCommandEncoder().unwrap();
            ce.setComputePipelineState(&r_pso);
            unsafe {
                ce.setTexture_atIndex(Some(&*tex.texture().0), 0);
                ce.setBuffer_offset_atIndex(Some(&out_buf), 0, 0);
            }
            ce.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 6,
                    height: 1,
                    depth: 1,
                },
            );
            ce.endEncoding();
        }
        cb2.commit();
        cb2.waitUntilCompleted();

        let got2 =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const f32, 6) };
        for s in 0..6 {
            let expected = if s == 2 {
                55000.0 / 65535.0
            } else {
                ((s + 1) * 10000) as f32 / 65535.0
            };
            assert!(
                (got2[s] - expected).abs() < 1e-4,
                "partial slice {s}: got {}, expected {}",
                got2[s],
                expected
            );
        }
    }
}
