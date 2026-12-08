//! `XH_GPU_WIREFRAME=1`: a debug view of the title's geometry.
//!
//! **Debug visualisation, not title output.** Every draw runs the title's
//! own vertex or mesh stage, but its triangles are drawn as lines and its
//! pixel stage is replaced by a function of the backend's that writes one
//! flat colour (a colour per title pipeline) to every bound colour target.
//! Depth is tested and written as the title's pipeline says. Dispatches
//! run as usual.
//!
//! So that the geometry reaches the window whatever the title's later
//! passes make of those targets, the lines are also drawn into an
//! **overlay** texture of the backend's: a pass whose targets have the
//! shape of the plane the title presents (the same proportions, at
//! whatever resolution the title renders: one overlay per size) and one
//! sample gets the overlay as one more colour attachment, which the same
//! flat fragment function writes. `present` shows the overlays that were
//! drawn into over the title's planes (dimmed), stretched over the same
//! place, and they start anew for the next frame. Chosen over compositing
//! one of the title's targets because which target holds the scene is the
//! title's business and changes by pass, while an attachment added to the
//! title's own passes costs no second draw and is depth-tested by the
//! title's own depth buffer.
//!
//! shortcut: passes of another shape than the presented plane (shadow
//! maps, cube faces), of less than 480 texels across, and multisampled
//! passes are drawn as lines into the title's targets but not into an
//! overlay. A full-screen pass shows as its triangles' edges.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLDevice, MTLFunction, MTLLibrary, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor,
    MTLTextureUsage,
};

use super::{Host, Shared, Texture, format};

/// `XH_GPU_VIEW=solid` (or `clay`): the view fills the title's geometry, shaded light
/// grey by a fragment function of the backend's own (a normal from the
/// derivatives of the view position it reconstructs from the fragment's
/// position and 1/w, a light at the eye, some ambient), and is shown
/// opaque, the interface over it. No texture and no pixel stage of the
/// title's takes part. Draws that do not write depth (decals,
/// transparents) are left out. Without `XH_GPU_WIREFRAME=after:<s>` it
/// begins with the first frame of the world (over a thousand calls).
/// DEBUG VISUALISATION, not title output.
pub(crate) fn clay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test)
            && std::env::var("XH_GPU_VIEW")
                .is_ok_and(|v| v.split(',').any(|p| matches!(p.trim(), "clay" | "solid")))
    })
}

static WORLD_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a frame of the world was presented yet.
pub(crate) fn world_started() -> bool {
    WORLD_SEEN.load(Relaxed)
}

/// A frame of the world was presented.
pub(crate) fn world_seen() {
    WORLD_SEEN.store(true, Relaxed);
}

/// Whether the debug view is on.
pub(crate) fn enabled() -> bool {
    if clay() && std::env::var_os("XH_GPU_WIREFRAME").is_none() {
        return WORLD_SEEN.load(Relaxed);
    }
    // `1`: from the start; `after:<seconds>`: from that long after the
    // backend started (the front-end is then drawn as the title draws it,
    // and its video and loading screens cost what they cost without the
    // view).
    static MODE: OnceLock<(Option<f64>, std::time::Instant)> = OnceLock::new();
    let (after, started) = MODE.get_or_init(|| {
        let value = std::env::var("XH_GPU_WIREFRAME").unwrap_or_default();
        let after = match value.strip_prefix("after:") {
            Some(seconds) => seconds.trim().parse::<f64>().ok(),
            None => (!value.is_empty() && value != "0").then_some(0.0),
        };
        if after.is_some() {
            tracing::warn!(after_seconds = ?after, "XH_GPU_WIREFRAME: WIREFRAME-ONLY DEBUG VISUALISATION, not title output: only depth-tested 3D scene geometry (vertex/mesh stages) drawn as flat-coloured lines into a single wireframe overlay; pixel shading, Metal RT, MetalFX, shadow maps, post-processing, and bindless texture uploads are skipped");
        }
        (after, std::time::Instant::now())
    });
    after.is_some_and(|after| started.elapsed().as_secs_f64() >= after)
}

/// What a fragment function must write to an attachment of this format: 0
/// nothing (no attachment), 1 float, 2 unsigned integers, 3 signed.
pub(crate) fn kind(format: MTLPixelFormat) -> u8 {
    if format == MTLPixelFormat::Invalid {
        0
    } else if !format::integer(format) {
        1
    } else if format::signed(format) {
        3
    } else {
        2
    }
}

struct Function(Retained<ProtocolObject<dyn MTLFunction>>);
// SAFETY: functions are immutable and free-threaded.
unsafe impl Send for Function {}

/// The flat-colour fragment function for attachments of these kinds: the
/// backend's own, written here, compiled once per combination.
pub(crate) fn fragment(
    host: &Host,
    kinds: [u8; 8],
) -> Option<Retained<ProtocolObject<dyn MTLFunction>>> {
    static MADE: Mutex<Option<HashMap<[u8; 8], Option<Function>>>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    made.get_or_insert_with(HashMap::new)
        .entry(kinds)
        .or_insert_with(|| {
            let source = source(kinds, clay());
            let library = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
                .map_err(|e| tracing::error!(error = %e.localizedDescription(), ?kinds, "the wireframe view's own fragment function does not compile"))
                .ok()?;
            library.newFunctionWithName(&NSString::from_str("xh_wire")).map(Function)
        })
        .as_ref()
        .map(|f| f.0.clone())
}

/// The Metal source of the backend's fragment function for attachments of
/// these kinds: flat colour, or (`clay`) the clay shading.
fn source(kinds: [u8; 8], clay: bool) -> String {
    let mut fields = String::new();
    let mut writes = String::new();
    // (Clay: the constant is the pass's centre in pixels and a
    // focal length in pixels, not a colour.)
    let (input, shade) = if clay {
        (
            "float4 at [[position]], constant float4 &view [[buffer(0)]]",
            concat!(
                "    float d = 1.0 / max(at.w, 1e-6);\n",
                "    float3 p = float3((at.x - view.x) * d / view.z, (at.y - view.y) * d / view.z, d);\n",
                "    float3 n = normalize(cross(dfdx(p), dfdy(p)));\n",
                "    float3 e = normalize(p);\n",
                // (Facing the eye; y grows downwards on the screen.)
                "    if (dot(n, e) > 0.0) { n = -n; }\n",
                "    float3 sun = normalize(float3(0.35, -0.85, -0.4));\n",
                "    float lit = 0.30 + 0.50 * max(dot(n, sun), 0.0) + 0.20 * abs(dot(n, e)) + 0.08 * max(-n.y, 0.0);\n",
                "    float3 c = float3(0.86, 0.84, 0.80) * lit;\n",
                "    float fog = 1.0 - exp(-d * 0.0035);\n",
                "    c = mix(c, float3(0.62, 0.70, 0.78), clamp(fog, 0.0, 0.85));\n",
                "    float4 colour = float4(c, 1.0);\n",
            ),
        )
    } else {
        ("constant float4 &colour [[buffer(0)]]", "")
    };
    for (i, kind) in kinds.iter().enumerate() {
        let (ty, value) = match kind {
            1 => ("float4", "colour"),
            2 => ("uint4", "uint4(colour * 255.0)"),
            3 => ("int4", "int4(colour * 127.0)"),
            _ => continue,
        };
        fields.push_str(&format!("    {ty} c{i} [[color({i})]];\n"));
        writes.push_str(&format!("    out.c{i} = {value};\n"));
    }
    if fields.is_empty() {
        // Depth only: nothing to write.
        "#include <metal_stdlib>\nusing namespace metal;\nfragment void xh_wire() {}\n".to_owned()
    } else {
        format!(
            "#include <metal_stdlib>\nusing namespace metal;\nstruct WireOut {{\n{fields}}};\nfragment WireOut xh_wire({input}) {{\n    WireOut out;\n{shade}{writes}    return out;\n}}\n"
        )
    }
}

/// The flat colour of a title pipeline's lines: one of a few clearly
/// different ones, by the pipeline.
pub(crate) fn colour(pipeline: usize) -> [f32; 4] {
    const COLOURS: [[f32; 3]; 8] = [
        [1.0, 1.0, 1.0],
        [0.2, 1.0, 0.3],
        [1.0, 0.85, 0.1],
        [0.2, 0.8, 1.0],
        [1.0, 0.4, 0.2],
        [0.9, 0.3, 1.0],
        [0.5, 1.0, 0.9],
        [1.0, 0.6, 0.7],
    ];
    // (Pipelines are heap objects: the low bits are alike.)
    let [r, g, b] = COLOURS[(pipeline >> 4).wrapping_mul(0x9e37_79b9) >> 16 & 7];
    [r, g, b, 1.0]
}

struct Overlay {
    texture: Texture,
    /// Draws that went into it since it was last shown.
    draws: u64,
    /// Nothing was drawn into it since it was last shown (or made): the
    /// next pass that attaches it clears it.
    fresh: bool,
}

/// Which overlay a pass draws into: the size of its targets and, in the
/// clay view, its depth texture (0 otherwise).
pub(crate) type Key = (u32, u32, usize);

/// The overlays, by [`Key`].
static OVERLAYS: Mutex<Option<HashMap<Key, Overlay>>> = Mutex::new(None);
/// The size of the plane the title last presented (width in the high half).
static PLANE: AtomicU64 = AtomicU64::new(0);
/// Draws that went into an overlay.
pub(crate) static DRAWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) const OVERLAY_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA8Unorm;

/// `present` says what size the title's first plane has.
pub(crate) fn plane_size(width: u32, height: u32) {
    PLANE.store(u64::from(width) << 32 | u64::from(height), Relaxed);
}

/// Whether targets of `size` have the presented plane's shape: the passes
/// that draw the view the title shows (at whatever resolution it renders
/// it) and its interface do; shadow maps and such do not.
pub(crate) fn shaped_as_the_plane(size: (u32, u32)) -> bool {
    let plane = PLANE.load(Relaxed);
    let (pw, ph) = ((plane >> 32) as u32, plane as u32);
    // Within a texel of the same proportions, and not a small mip of a
    // blur chain.
    size.0 >= 480
        && pw != 0
        && ph != 0
        && (u64::from(size.0) * u64::from(ph)).abs_diff(u64::from(size.1) * u64::from(pw))
            <= u64::from(pw.max(ph))
}

/// The overlay for a pass over targets of `size` with the depth texture
/// `depth` (0: none), if they have the presented plane's shape; and
/// whether the pass must clear it first. Both wireframe and clay views keep
/// one overlay per `(size, depth)` (passes over different depth buffers do
/// not test against each other) and show only the scene's overlay (the one
/// most draws went into). Once the 3D world has started, passes without a
/// depth buffer (`depth == 0`) do not get an overlay.
pub(crate) fn attach(host: &Host, size: (u32, u32), depth: usize) -> Option<(Texture, bool, Key)> {
    if !shaped_as_the_plane(size) {
        return None;
    }
    if depth == 0 && (clay() || world_started()) {
        return None;
    }
    let key = (size.0, size.1, depth);
    let mut overlays = OVERLAYS.lock().unwrap_or_else(|e| e.into_inner());
    let overlays = overlays.get_or_insert_with(HashMap::new);
    if !overlays.contains_key(&key) {
        if overlays.len() >= 16 {
            // (Those not drawn into since the last present make room.)
            overlays.retain(|_, o| !o.fresh);
            if overlays.len() >= 16 {
                return None;
            }
        }
        // SAFETY: a plain 2D texture of a size the title's own targets have.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                OVERLAY_FORMAT,
                size.0 as usize,
                size.1 as usize,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = host.device.newTextureWithDescriptor(&descriptor)?;
        tracing::info!(
            width = size.0,
            height = size.1,
            depth,
            "XH_GPU_WIREFRAME: an overlay for passes over targets of this size"
        );
        overlays.insert(
            key,
            Overlay {
                texture: Shared(texture),
                draws: 0,
                fresh: true,
            },
        );
    }
    let overlay = overlays.get_mut(&key)?;
    let clear = std::mem::replace(&mut overlay.fresh, false);
    Some((overlay.texture.clone(), clear, key))
}

/// `count` draws went into the overlay of `key`.
pub(crate) fn drew(key: Key, count: u64) {
    if count == 0 {
        return;
    }
    if let Some(o) = OVERLAYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|all| all.get_mut(&key))
    {
        o.draws += count;
    }
}

/// The scene overlay to show at a present: the one most draws went into
/// since the last present (avoiding half-res depth or UI overlays drawing
/// over the 3D scene). All overlays start anew after.
pub(crate) fn take_for_present() -> Vec<Texture> {
    DRAWN[1].store(0, Relaxed);
    let mut overlays = OVERLAYS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(overlays) = overlays.as_mut() else {
        return Vec::new();
    };
    let mut drawn: Vec<(&Key, &mut Overlay)> =
        overlays.iter_mut().filter(|(_, o)| !o.fresh).collect();
    drawn.sort_by_key(|(key, _)| **key);
    // Pick the primary scene overlay (most draws; if draws were not flushed
    // separately, any drawn overlay).
    let scene = drawn
        .iter()
        .max_by_key(|(_, o)| o.draws)
        .map(|(key, _)| **key);
    let mut shown = Vec::new();
    for (key, overlay) in drawn {
        if scene == Some(*key) {
            shown.push(overlay.texture.clone());
        }
        overlay.fresh = true;
        overlay.draws = 0;
    }
    shown
}

/// Substrings of compute shader debug names that belong purely to ray tracing,
/// shadows, lighting/GI, volumetrics, post-processing, upscaling, or texture
/// mip/BC compression and never feed 3D geometry vertex/mesh stages, culling,
/// skinning, defrag, or CPU readbacks. Verified against `n1.gpu-flow.tsv`.
const SKIP_COMPUTE_NAMES: &[&str] = &[
    // Ray tracing, binning, hit shading, and resolve
    "CS_RaytracingResolve",
    "CS_DummyResolve",
    "CS_Raytrace",
    "CS_RayMiss",
    "CS_RayBudgeting",
    "CS_ClearRay",
    "CS_GenerateRay",
    "CS_SortRay",
    "CS_ClearShaderBin",
    "CS_GenerateShaderBin",
    "CS_ResolveScreenSpace",
    "GatherVBuffer",
    "TraceShadowRays",
    // Tiled/raytraced/cascade shadow evaluation & masks (excluding ParaboloidShadows cull & DensityShadow)
    "CS_Shadow",
    "CS_GenerateShadowMasks",
    "CS_DenoiseShadowMask",
    "CS_ResetShadowMask",
    "CS_SetShadowMask",
    "CS_ComputeShadowMask",
    // Global illumination, irradiance cache, screen probes, deferred/tiled lighting
    "CS_IrradianceCache",
    "CS_ScreenProbes",
    "CS_Primary_",
    "CS_FinalGather",
    "CS_TiledLighting",
    "CS_PrescalarizeLight",
    "CS_GatherRaymarchedLocalLights",
    "CS_Gather_Classified",
    "CS_GenerateDiffusionHierarchy",
    "CS_ApplyCombinedDeferred",
    "CS_IndirectApplyDiffusion",
    "CS_ReconstructRaymarch",
    "CS_ReconstructSurfaces",
    "CS_MaterialTiles",
    "CS_SetMaterialTileIndirectArgs",
    "cs_generate_material_tiles",
    "CS_GenerateMaterialMasks",
    "CS_VisHair",
    // Sky, clouds, fog, scattering, alpha transmission
    "CS_SkyView",
    "CS_SkyMain",
    "CS_SkyRadianceCache",
    "CS_Cloud",
    "CS_AerialPerspective",
    "CS_MultipleScattering",
    "CS_FogVolume",
    "CS_WorldSpaceFogVolume",
    "CS_ProcessScatteringVolume",
    "CS_AlphaTransmission",
    "CS_GeneratePrecisionVolume",
    "ptfx_CS_lightAtlas",
    // Post-processing, TAA, LUTs, bloom, DOF, motion blur, AO, UI compensation
    "CS_Bloom",
    "CS_MainBlur",
    "CS_VarianceFilterAlpha",
    "CS_DOF",
    "CS_MotionBlur",
    "CS_LUT3D",
    "CS_BakeLUT",
    "CS_BakeACES",
    "CS_ComputeLuminance",
    "CS_SceneColorTemporalResolve",
    "CS_TemporalResolve",
    "CS_Disocclusion",
    "CS_UpdateHistory",
    "CS_ScreenSpaceBentCones",
    "CS_SSSDilate",
    "CS_DepthProcessingHBO",
    "CS_DepthUpscale",
    "CS_UIOverlayAlphaCompensation",
    // Texture compression, mipmap generation, virtual-texture feedback/decoration
    "CS_CompressBC",
    "CS_Texture2DMipmap",
    "CS_GeneratePowerOfTwoMips",
    "CS_GenerateNonPowerOfTwo",
    "CS_ClearPageFeedback",
    "CS_Decoration",
];

fn skip_compute_name(name: &str) -> bool {
    SKIP_COMPUTE_NAMES.iter().any(|pat| name.contains(pat))
}

/// Whether a compute shader DXBC container is pure shading/lighting/RT/post/upscaler
/// work that can be skipped completely in wireframe mode.
pub(crate) fn skip_compute_container(container: &[u8]) -> bool {
    if let Some(end) = container.windows(8).position(|w| w == b"_Wrapped") {
        let start = container[..end]
            .iter()
            .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
            .map_or(0, |i| i + 1);
        if let Ok(name) = std::str::from_utf8(&container[start..end]) {
            return skip_compute_name(name);
        }
    }
    // Unnamed compute shaders (e.g. FSR4 neural upscaler passes).
    [&b"fsr4_model"[..], b"ffx_fsr"]
        .iter()
        .any(|pat| container.windows(pat.len()).any(|w| w == *pat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachments_are_written_by_kind() {
        assert_eq!(kind(MTLPixelFormat::Invalid), 0);
        assert_eq!(kind(MTLPixelFormat::RGBA16Float), 1);
        assert_eq!(kind(MTLPixelFormat::R32Uint), 2);
        assert_eq!(kind(MTLPixelFormat::RGBA8Sint), 3);
        assert_eq!(colour(0x7f00_1230)[3], 1.0);
    }

    #[test]
    fn wireframe_skips_shading_rt_post_and_keeps_geometry_compute() {
        // Must skip: RT, lighting, shadows, GI, post-processing, FSR4
        for blob in [
            b"foo\0CS_RaytracingResolve_abc12345_Wrapped\0".as_slice(),
            b"foo\0CS_ShadowRenderTiledCascadesCB_be6ce5d8_Wrapped\0",
            b"foo\0CS_ScreenProbes_TemporalResolve_34fb51b8_Wrapped\0",
            b"foo\0CS_IrradianceCache_Shade_11223344_Wrapped\0",
            b"foo\0CS_BloomDownsampleKaris_93cbd0fb_Wrapped\0",
            b"foo\0CS_GatherVBuffer_12345678_Wrapped\0",
            b"foo\0CS_TraceShadowRaysCheckerboard_12345678_Wrapped\0",
            b"foo\0fsr4_model_layer0\0",
            b"foo\0ffx_fsr_upscale\0",
        ] {
            assert!(
                skip_compute_container(blob),
                "expected wireframe to skip {:?}",
                std::str::from_utf8(blob)
            );
        }
        // Must keep: meshlet culling, skinning, hair sim, defrag, CPU readback
        for blob in [
            b"foo\0CS_BatchCullMeshlets_3b471c12_Wrapped\0".as_slice(),
            b"foo\0CS_BatchCullInitArgs_9146291b_Wrapped\0",
            b"foo\0CS_PedStandardSkinning_8_512416d9_Wrapped\0",
            b"foo\0CSComputeSkinningDefaultVelocity_3cf39f44_Wrapped\0",
            b"foo\0CS_InterpolateStrands_8080af82_Wrapped\0",
            b"foo\0CS_DefragHeap_ComputeRelocations_12345678_Wrapped\0",
            b"foo\0CS_CopyWindFieldToCpuReadableResource_12345678_Wrapped\0",
            b"foo\0CS_DepthPyramid1_823508a8_Wrapped\0",
            b"foo\0CS_VecMatMulAlignedOperation_7de0f9db_Wrapped\0",
        ] {
            assert!(
                !skip_compute_container(blob),
                "expected wireframe to keep {:?}",
                std::str::from_utf8(blob)
            );
        }
    }

    /// The flat function compiles for float, integer and absent
    /// attachments, and for none at all (a depth-only pass).
    #[test]
    fn the_flat_fragment_function_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(fragment(host, [1, 0, 2, 3, 0, 0, 0, 1]).is_some());
        assert!(fragment(host, [0; 8]).is_some());
    }

    /// The clay variant compiles too (`clay()` is off in tests).
    #[test]
    fn the_clay_fragment_function_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        for kinds in [[1, 2, 3, 1, 0, 0, 0, 0], [0; 8]] {
            let source = source(kinds, true);
            let made = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), None);
            assert!(
                made.is_ok(),
                "{:?}\n{source}",
                made.err().map(|e| e.localizedDescription().to_string())
            );
        }
    }
}
