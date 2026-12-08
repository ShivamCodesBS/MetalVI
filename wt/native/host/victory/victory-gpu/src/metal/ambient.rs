//! Empty-BVH bindings and a native Metal stand-in for ray-traced indirect
//! light, ported from `Belobug`'s `ambient.rs` (beloooo, VIctory-Belobug-AMD,
//! GPL-3.0-or-later).
//!
//! Two pieces work together while `XboxBvhBuilder` stays off:
//!
//! 1. **Empty ray-tracing directory** (`XH_GPU_EMPTY_BVH`, default `1`):
//!    read-only shaders that walk `SLOT_MEMORY` (`CS_ScreenProbes_TraceRays*`,
//!    `CS_*GatherVBuffer*`, `CS_IrradianceCache_*`, `CS_RaytraceShadows*`,
//!    `CS_RTDistantShadowTrace*`) run against a 16 MiB zeroed page directory
//!    (`SLOT_MEMORY`), a 16 KiB fault sink (`SLOT_FAULTS`), and a verified
//!    null descriptor slot (`USER_MEMORY_BASE`). Every `image_bvh*_intersect_ray`
//!    misses, so trace shaders take their miss path (sky radiance outdoors,
//!    unoccluded shadow rays) instead of leaving probe and shadow buffers dead.
//!
//! 2. **Screen-space bounce & crease AO stand-in** (`XH_GPU_AMBIENT`, default
//!    `0.8`; `0`/`off` disables; `constant:<level>` uses a constant level):
//!    - After `CS_CacheScreenSpaceRadiance`: downsamples visible surface
//!      radiance into 64x36 cells and updates a clock-settled room mean.
//!    - After `CS_ScreenProbes_TemporalResolve*`: reconstructs view-space
//!      positions/normals and crease occlusion (`XH_GPU_AMBIENT_SHADE`, default
//!      `1.0,0.6`) from depth, gathers first-order spherical harmonics at
//!      160x90 points, filters corrupted magenta probe texels, bounds stale
//!      room history, and raises the `R9G9B9E5` (`R32Uint`) diffuse light
//!      texture via `max(was, found)` before `CS_ApplyCombinedDeferred*`.
//!    - After `CS_AccumulateLocalLightInscatteringVolume`: optionally caps
//!      indoor air inscattering (`XH_GPU_AMBIENT_AIR`, default `0` = off).

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLOrigin, MTLPixelFormat, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};

use super::{Buffer, Host, Shared, Texture};

/// `XH_GPU_EMPTY_BVH` (default `1`): read-only `SLOT_MEMORY` shaders run
/// against an empty directory so every ray misses. (`real`: over the title's
/// own memory instead, `super::directory`.)
pub(crate) fn empty_bvh_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_EMPTY_BVH").map_or(true, |v| {
            v.trim() != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.trim().eq_ignore_ascii_case("real")
        })
    })
}

/// `XH_GPU_RT_RESOLVE`: whether the `CS_RaytracingResolve*` hit shaders (~1,000
/// compute pipelines; ~286–322 used in the cell) are compiled and run.
/// Defaults to `true` whenever `XH_GPU_RT=metal` is active so traced hits from
/// `rt_probes` / `rt_vbuffer` / `rt_irradiance` actually shade into GI and
/// reflections; set `XH_GPU_RT_RESOLVE=0` to force off or `=1` to force on.
fn rt_resolve_from(env: Option<&str>, rt_metal: bool) -> bool {
    match env.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            true
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            false
        }
        _ => rt_metal,
    }
}

pub(crate) fn rt_resolve_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        rt_resolve_from(
            std::env::var("XH_GPU_RT_RESOLVE").ok().as_deref(),
            super::rt_accel::on(),
        )
    })
}

/// Shared buffers backing `SLOT_MEMORY` (16 MiB of zeros) and `SLOT_FAULTS`
/// (16 KiB scratch sink) when no BVH builder runs.
pub(crate) struct EmptyBvh {
    pub(crate) directory: Buffer,
    pub(crate) faults: Buffer,
}

pub(crate) fn empty_bvh(host: &Host) -> Option<&'static EmptyBvh> {
    #[cfg(test)]
    {
        static TEST_BVH: OnceLock<Option<EmptyBvh>> = OnceLock::new();
        return TEST_BVH.get_or_init(|| make_empty_bvh(host)).as_ref();
    }
    #[cfg(not(test))]
    {
        static BVH: OnceLock<Option<EmptyBvh>> = OnceLock::new();
        BVH.get_or_init(|| make_empty_bvh(host)).as_ref()
    }
}

fn make_empty_bvh(host: &Host) -> Option<EmptyBvh> {
    let dir_bytes = (MEMORY_PAGES as usize) * 8;
    let fault_bytes = (MEMORY_FAULTS as usize) * 4;
    let directory = host
        .device
        .newBufferWithLength_options(dir_bytes, MTLResourceOptions::StorageModeShared)?;
    let faults = host
        .device
        .newBufferWithLength_options(fault_bytes, MTLResourceOptions::StorageModeShared)?;
    tracing::info!(
        directory_mb = dir_bytes >> 20,
        fault_kb = fault_bytes >> 10,
        "empty BVH directory ready: read-only ray-tracing shaders run with every ray missing"
    );
    Some(EmptyBvh {
        directory: Shared(directory),
        faults: Shared(faults),
    })
}

/// Finds a descriptor index in `mirror` that holds the null view entry (64 KiB
/// of zeros, length 0), scanning from the top of the heap so `USER_MEMORY_BASE`
/// never aliases a live title descriptor at slot 0.
pub(crate) fn empty_bvh_null_slot(host: &Host, mirror: Option<&super::heaps::Mirror>) -> u32 {
    let Some(mirror) = mirror else {
        return 0;
    };
    let Some(nulls) = super::heaps::nulls(host) else {
        return 0;
    };
    let want = nulls.view();
    let count = mirror.count() as usize;
    if count == 0 {
        return 0;
    }
    let base = mirror.buffer.contents().as_ptr().cast::<u64>();
    for i in (0..count).rev() {
        // SAFETY: `mirror.buffer` has `count.max(1)` entries of three `u64`
        // words in `StorageModeShared` memory; volatile reads avoid creating
        // slice references over concurrently mutated slots.
        let entry = unsafe {
            let p = base.add(i * 3);
            [
                p.read_volatile(),
                p.add(1).read_volatile(),
                p.add(2).read_volatile(),
            ]
        };
        if entry == want {
            return i as u32;
        }
    }
    0
}

/// Programs of the title the indirect-light stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// `CS_ScreenProbes_TemporalResolve*`: resolves screen-probe diffuse light.
    Resolve,
    /// `CS_CacheScreenSpaceRadiance`: caches visible surface radiance.
    Radiance,
    /// `CS_AccumulateLocalLightInscatteringVolume`: local-light air volume.
    Air,
}

/// Classifies a compute shader container by its embedded debug name.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else {
        None
    }
}

/// Root parameter and dword offset in its descriptor table.
///
/// Across the captured `CS_ScreenProbes_TemporalResolve*` variants, the packed
/// `R9G9B9E5` (`R32Uint`) primary diffuse GI UAV sits at `(1, 184)` (`SLOT_B(736)`)
/// in non-checkerboard variants (`34fb51b8`, `2fc5d11e`, `2bed88a0`, `5053352a`)
/// and `(1, 192)` (`SLOT_B(768)`) in `_CB` variants (`3b4f6eb5`, `cf766305`),
/// while `(1, 176)` is a legacy fallback. Scene depth (`SLOT_A(2752)`) is at
/// `(0, 688)` across all six variants (`(0, 464)` is a legacy fallback).
pub(crate) const LIGHT_CANDIDATES: &[(u8, u32)] = &[(1, 184), (1, 192), (1, 176)];
pub(crate) const DEPTH_CANDIDATES: &[(u8, u32)] = &[(0, 688), (0, 464)];
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
pub(crate) const AIR: (u8, u32) = (1, 32);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    if set.is_empty() || set == "0" || set.eq_ignore_ascii_case("off") {
        return Set::Off;
    }
    let number = |t: &str| {
        t.trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
    };
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn rt_real_active() -> bool {
    super::rt_accel::on() && rt_resolve_enabled()
}

fn set_from(env: Option<&str>, rt_real: bool) -> Set {
    match env {
        Some(raw) => parse(raw),
        // Under real Metal RT, `IrradianceCache` multi-bounce probe re-shading
        // (`CS_IrradianceCache_PropagateProbeShadingSignal`) is inactive indoors,
        // so diffuse GI collapses ~100x in rooms away from direct sunlight. Supply
        // a temporally stable, unclamped multi-bounce floor (`max(was, found)`)
        // calibrated for the `1/pi` irradiance-to-radiance factor in `TL_PS_*SKIN`
        // and `PS_SSSResolve`; set `XH_GPU_AMBIENT=0` to disable or `=<level>` to tune.
        None if rt_real => parse("3.8"),
        None => parse("0.8"),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| {
        set_from(
            std::env::var("XH_GPU_AMBIENT").ok().as_deref(),
            rt_real_active(),
        )
    })
}

fn knee_from(env: Option<&str>, rt_real: bool) -> f32 {
    env.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(if rt_real { 2.5 } else { 20.0 })
}

fn knee() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        knee_from(
            std::env::var("XH_GPU_AMBIENT_KNEE").ok().as_deref(),
            rt_real_active(),
        )
    })
}

/// `XH_GPU_AMBIENT_CAP`: smooth soft-shoulder ceiling (`rsqrt`) on the
/// stand-in's multi-bounce estimate before crease AO (`0` / `off` = uncapped).
/// Under real Metal RT defaults to `0.88` indoors (matching `GI5` irradiance
/// `~0.55–0.65` needed after `1/pi` BRDF division) while automatically tapering
/// down to `<= 0.24` outdoors when real sky-traced RT `was` is high.
fn cap_from(env: Option<&str>, rt_real: bool) -> f32 {
    match env.map(str::trim) {
        Some(v) if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") => 0.0,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .unwrap_or(0.0),
        None => {
            if rt_real {
                0.88
            } else {
                0.0
            }
        }
    }
}

fn cap() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        cap_from(
            std::env::var("XH_GPU_AMBIENT_CAP").ok().as_deref(),
            rt_real_active(),
        )
    })
}

/// `XH_GPU_AMBIENT_HOLD`: downward room-memory retention time constant in ms
/// (`0` / `off` = symmetric with `XH_GPU_AMBIENT_SETTLE`). Under real Metal RT
/// defaults to `120000.0` (120 s) so walking around the shaded back of a room
/// away from windows retains the room's warm multi-bounce light.
fn hold_from(env: Option<&str>, rt_real: bool) -> f32 {
    match env.map(str::trim) {
        Some(v) if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") => 0.0,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .unwrap_or(0.0),
        None => {
            if rt_real {
                120000.0
            } else {
                0.0
            }
        }
    }
}

fn hold_ms() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        hold_from(
            std::env::var("XH_GPU_AMBIENT_HOLD").ok().as_deref(),
            rt_real_active(),
        )
    })
}

/// What the estimate is multiplied by to be in the diffuse light image's
/// units. The estimate is made of the lit scene, which the title's lighting
/// programs multiply by two scalars at their end (the first two words of
/// the 16-byte buffer t90: with 2000 in the image, skin came out at about
/// 100, run nv1); the image is read before that multiply. So: 1 over their
/// product, taken from that buffer where `CS_CacheScreenSpaceRadiance` has
/// it bound ([`note_exposure`]). `XH_GPU_AMBIENT_GAIN=<x>` sets it by hand.
static GAIN: AtomicU32 = AtomicU32::new(0x3f80_0000);

fn gain() -> f32 {
    static BY_HAND: OnceLock<Option<f32>> = OnceLock::new();
    BY_HAND
        .get_or_init(|| {
            std::env::var("XH_GPU_AMBIENT_GAIN")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or_else(|| f32::from_bits(GAIN.load(Ordering::Relaxed)))
}

/// `XH_GPU_AMBIENT_TINT` (0.40 under real RT, 0.35 otherwise): how much of its
/// own colour the estimate keeps (0: grey, 1: all). The estimate is the colour
/// of what the picture shows brightest, a sky or a lamp, unsoftened by the
/// surfaces a real bounce passes over: at full colour a diner came out blue
/// all over (run oc1).
fn tint_from(env: Option<&str>, rt_real: bool) -> f32 {
    env.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(if rt_real { 0.40 } else { 0.35 })
        .clamp(0.0, 1.0)
}

fn tint() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        tint_from(
            std::env::var("XH_GPU_AMBIENT_TINT").ok().as_deref(),
            rt_real_active(),
        )
    })
}

/// The title's exposure: the first word of its exposure buffer. Decoded from
/// `CS_CacheScreenSpaceRadiance` (`e6d8226a6870f577`): the program multiplies
/// the scene image by this word to weight its 2x2 average by displayed luma,
/// then multiplies the average by the second word (its reciprocal). So the
/// scene image, the radiance cache and the diffuse light image are in the same
/// unexposed units, and this word is what the title's eye adaptation moves
/// (reset to 16 at world entry; about 140 in the cell, about 240 on the city
/// balcony in runs `gm_skin_perm_w3`, `gm_skin_perm_c1`). Zero until seen.
static EXPOSURE: AtomicU32 = AtomicU32::new(0);

fn exposure() -> f32 {
    f32::from_bits(EXPOSURE.load(Ordering::Relaxed))
}

/// `XH_GPU_AMBIENT_EXPOSURE=<reference exposure>` (off by default): the
/// stand-in's estimate is a level in unexposed units that hardly follows how
/// much light the scene has (`shape_indoor` lifts a dark measurement towards
/// a room level), so when the title's eye adaptation raises its exposure for
/// a dark scene, the screen shows the stand-in's light multiplied by it. With
/// a reference, above that exposure the estimate is scaled by
/// `reference / exposure`: what it adds on screen stays what it adds at the
/// reference. Below the reference it is unchanged.
fn exposure_ref_from(env: Option<&str>) -> f32 {
    env.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn exposure_ref() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| exposure_ref_from(std::env::var("XH_GPU_AMBIENT_EXPOSURE").ok().as_deref()))
}

fn exposure_scale_for(reference: f32, exposure: f32) -> f32 {
    if reference > 0.0 && exposure > reference && exposure.is_finite() {
        reference / exposure
    } else {
        1.0
    }
}

/// The bound the play build uses: the user judged it against the unbounded
/// lift on the prologue night street (runs `rb_pa`/`rb_pb`, CHAT.md 180).
const LIFT_DEFAULT: f32 = 1.5;

/// `XH_GPU_AMBIENT_LIFT=<ratio>` (default `LIFT_DEFAULT`, `0` = unbounded,
/// the `e0fe6908` behaviour): bounds `shape_indoor`, the
/// lift that raises a dark measured room towards a room level, to `ratio`
/// times the measured luminance. In a lamp-lit room the lift is small (the
/// cell's measured `0.21` comes out `1.13` times higher) and the bound changes
/// nothing; a night street measured at `0.002` to `0.01` is lifted 50 to 15
/// times, to the lit room's level, which the title's eye adaptation (16 at
/// world entry, about 130 three minutes later) then multiplies on screen.
/// Bounded, the stand-in's light follows the scene's own light, and the loop
/// through the lit scene it measures stays below a gain of one.
fn lift_from(env: Option<&str>) -> f32 {
    env.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(LIFT_DEFAULT)
}

/// Tests set the bound directly (under `GPU_TEST_LOCK`); `u32::MAX` = none.
#[cfg(test)]
static LIFT_FOR_TEST: AtomicU32 = AtomicU32::new(u32::MAX);

fn lift() -> f32 {
    #[cfg(test)]
    {
        let set = LIFT_FOR_TEST.load(Ordering::Relaxed);
        if set != u32::MAX {
            return f32::from_bits(set);
        }
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let lift = lift_from(std::env::var("XH_GPU_AMBIENT_LIFT").ok().as_deref());
        tracing::info!(lift, "ambient stand-in: indoor lift bounded to this ratio of the measured light (0 = unbounded)");
        lift
    })
}

/// The two scalars of the title's exposure buffer, as the program that
/// caches the lit scene has them.
pub(crate) fn note_exposure(first: f32, second: f32) {
    if first.is_finite() && first > 0.0 {
        EXPOSURE.store(first.to_bits(), Ordering::Relaxed);
    }
    let product = first * second;
    if !product.is_finite() || product <= 0.0 {
        return;
    }
    let gain = (1.0 / product).clamp(1e-3, 1e6);
    GAIN.store(gain.to_bits(), Ordering::Relaxed);
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) % 600 == 0 {
        tracing::info!(
            first,
            second,
            gain,
            "ambient stand-in: the title's exposure scalars (its estimate is multiplied by the gain)"
        );
    }
}

/// Whether the stand-in is active.
pub(crate) fn on() -> bool {
    !cfg!(test) && set() != Set::Off
}

fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("XH_GPU_AMBIENT_AIR").unwrap_or_default();
        raw.trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

#[derive(Clone, Copy)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("XH_GPU_AMBIENT_SETTLE")
            .unwrap_or_else(|_| if rt_real_active() { "1500,0" } else { "250,3" }.to_owned());
        let mut parts = raw.split(',').map(|p| p.trim().parse::<f32>().ok());
        let ms = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let jump = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(3.0);
        let fresh = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        Some(Settle { ms, jump, fresh })
    })
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn frame_ms(role: Role) -> f32 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    static ASKED: AtomicU64 = AtomicU64::new(0);
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Ordering::Relaxed));
    }
    let now = now_ms();
    if ASKED.swap(now, Ordering::Relaxed) == now {
        return f32::from_bits(DT.load(Ordering::Relaxed));
    }
    let last = LAST.swap(now, Ordering::Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Ordering::Relaxed);
    dt
}

fn follow(role: Role) -> f32 {
    match settle() {
        Some(s) if role == Role::Radiance => 1.0 - (-frame_ms(role) / s.ms).exp(),
        _ => 0.04,
    }
}

fn follow_down_for(role: Role, hold_ms: f32) -> f32 {
    if role == Role::Radiance && hold_ms > 0.0 {
        1.0 - (-frame_ms(role) / hold_ms).exp()
    } else {
        0.0
    }
}

fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut out = [1.0, 0.6];
        let raw = std::env::var("XH_GPU_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in out.iter_mut().zip(raw.split(',')) {
            if let Ok(parsed) = v.trim().parse() {
                *to = parsed;
            }
        }
        out
    })
}

pub(crate) fn note_mismatch(role: Role, why: &'static str) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::debug!(?role, why, "ambient stand-in skipped for this dispatch");
    }
}

const CX: usize = 64;
const CY: usize = 36;
const CELLS: usize = CX * CY;
const CELL_BYTES: usize = (2 * CELLS + 2) * 16;
const PX: usize = 160;
const PY: usize = 90;
const POINT_BYTES: usize = PX * PY * 48;

#[repr(C)]
#[derive(Clone, Copy)]
struct AmbientParams {
    level: f32,
    constant_val: f32,
    strength: f32,
    radius: f32,
    near_z: f32,
    tan_y: f32,
    width: u32,
    height: u32,
    follow: f32,
    most: f32,
    air: f32,
    probe: u32,
    jump: f32,
    fresh: f32,
    dt: f32,
    gain: f32,
    tint: f32,
    knee: f32,
    cap: f32,
    follow_down: f32,
    expo: f32,
    lift: f32,
}

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90

struct AmbientParams {
    float level;
    float constant_val;
    float strength;
    float radius;
    float near_z;
    float tan_y;
    uint width;
    uint height;
    float follow;
    float most;
    float air;
    uint probe;
    float jump;
    float fresh;
    float dt;
    float gain;
    float tint;
    float knee;
    float cap;
    float follow_down;
    float expo;
    float lift;
};

constant float3 LUMA = float3(0.2126f, 0.7152f, 0.0722f);

inline float3 shape_indoor(float3 c) {
    float nl = dot(c, LUMA);
    if (nl < 8e-4f) return 0.0f;
    float snl = 0.28f * sqrt(nl) / (sqrt(nl) + 0.08f);
    float3 out = c * (snl / nl);
    float il = dot(out, LUMA);
    if (out.b > out.r) {
        out = mix(float3(il), out, 0.15f);
    }
    return out * float3(1.06f, 0.99f, 0.90f);
}

// `shape_indoor` with its lift bounded: the shaped luminance at most `lift`
// times the measured one (`lift` <= 0: unbounded).
inline float3 shape_indoor_lim(float3 c, float lift) {
    float3 s = shape_indoor(c);
    if (lift > 0.0f) {
        float nl = dot(c, LUMA);
        float sl = dot(s, LUMA);
        if (sl > lift * nl) s *= (lift * nl) / max(sl, 1e-9f);
    }
    return s;
}

inline float raw_depth_depth(depth2d<float, access::read> depth, int2 p, constant AmbientParams &P) {
    int2 q = clamp(p, int2(0), int2(max(int(P.width) - 1, 0), max(int(P.height) - 1, 0)));
    return depth.read(uint2(q));
}

inline float raw_depth_color(texture2d<float, access::read> depth, int2 p, constant AmbientParams &P) {
    int2 q = clamp(p, int2(0), int2(max(int(P.width) - 1, 0), max(int(P.height) - 1, 0)));
    return depth.read(uint2(q)).x;
}

inline float3 seen_depth(depth2d<float, access::read> depth, int2 p, float2 size, constant AmbientParams &P) {
    int2 q = clamp(p, int2(0), int2(max(int(P.width) - 1, 0), max(int(P.height) - 1, 0)));
    float d = depth.read(uint2(q));
    float z = min(P.near_z / max(d, 1e-7f), 1000.0f);
    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;
    return float3(ndc.x * P.tan_y * size.x / size.y * z, -ndc.y * P.tan_y * z, z);
}

inline float3 seen_color(texture2d<float, access::read> depth, int2 p, float2 size, constant AmbientParams &P) {
    int2 q = clamp(p, int2(0), int2(max(int(P.width) - 1, 0), max(int(P.height) - 1, 0)));
    float d = depth.read(uint2(q)).x;
    float z = min(P.near_z / max(d, 1e-7f), 1000.0f);
    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;
    return float3(ndc.x * P.tan_y * size.x / size.y * z, -ndc.y * P.tan_y * z, z);
}

kernel void xh_ambient_keep(
    constant AmbientParams &P [[buffer(0)]],
    texture2d<float, access::read> radiance [[texture(1)]],
    device float4 *cells [[buffer(1)]],
    uint3 at [[thread_position_in_grid]]
) {
    if (at.x >= CX || at.y >= CY) return;
    uint w = radiance.get_width();
    uint h = radiance.get_height();
    if (w == 0 || h == 0) return;
    float knee = max(P.knee, 0.05f);
    float3 sum = 0.0f;
    for (uint y = 0; y < 5; y++) {
        for (uint x = 0; x < 5; x++) {
            uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5f) / 5.0f) * float2(w, h) / float2(CX, CY));
            p = min(p, uint2(w - 1, h - 1));
            float3 c = max(radiance.read(p).rgb, 0.0f);
            c = (any(isnan(c)) || any(isinf(c))) ? float3(0.0f) : c;
            float luma = dot(c, LUMA);
            sum += (P.most < 0.0f)
                ? (c * rsqrt(1.0f + (luma / knee) * (luma / knee)))
                : (c / max(1.0f, luma / knee));
        }
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);
}

kernel void xh_ambient_mean(
    constant AmbientParams &P [[buffer(0)]],
    device float4 *cells [[buffer(1)]],
    device atomic_uint *stats [[buffer(3)]]
) {
    uint rt_n = atomic_exchange_explicit(&stats[4], 0u, memory_order_relaxed);
    uint rt_s = atomic_exchange_explicit(&stats[5], 0u, memory_order_relaxed);
    float4 rt_state = cells[2 * CELLS + 1];
    if (rt_n >= 16u) {
        float rt_now = float(rt_s) / (256.0f * float(rt_n));
        float rt_mean = (rt_state.w > 0.0f) ? mix(rt_state.x, rt_now, 0.18f) : rt_now;
        // MSL `smoothstep` requires edge0 < edge1.
        float indoor = 1.0f - smoothstep(0.45f, 1.60f, rt_mean);
        rt_state = float4(rt_mean, indoor, 0.0f, 1.0f);
    } else if (rt_state.w <= 0.0f) {
        rt_state = float4(0.0f, 1.0f, 0.0f, 0.0f);
    }
    cells[2 * CELLS + 1] = rt_state;

    float3 sum = 0.0f;
    float wsum = 0.0f;
    for (uint i = 0; i < CELLS; i++) {
        float3 c = cells[i].rgb;
        float wt = (P.most < 0.0f) ? (1.0f + 3.0f * dot(c, LUMA)) : 1.0f;
        sum += c * wt;
        wsum += wt;
    }
    float4 was = cells[CELLS];
    float3 raw_now = sum / max(wsum, 1.0f);
    float raw_a = dot(raw_now, LUMA);
    cells[2 * CELLS + 1].z = raw_a;
    if (P.most < 0.0f && raw_a < 8e-4f) {
        float fade = saturate(max(P.dt, 0.016f) / 0.20f);
        cells[CELLS] = float4(was.a > 0.0f ? mix(was.rgb, 0.0f, fade) : 0.0f, 0.001f);
        return;
    }
    float3 now = raw_now;
    if (P.most < 0.0f) {
        float3 outdoor_now = raw_now * rsqrt(1.0f + (raw_a / 0.11f) * (raw_a / 0.11f));
        float3 indoor_now = shape_indoor_lim(raw_now, P.lift);
        now = mix(outdoor_now, indoor_now, rt_state.y);
    }
    float a = dot(now, LUMA);
    float b = max(dot(was.rgb, LUMA), 1e-5f);
    float ar = max(a, 1e-5f);
    bool jumped = P.jump > 0.0f && max(ar / b, b / ar) > P.jump;
    float rate = (a >= b || P.follow_down <= 0.0f) ? P.follow : P.follow_down;
    float age = (was.a > 0.0f && !jumped) ? (was.a + P.dt) : 0.001f;
    cells[CELLS] = float4(was.a > 0.0f ? mix(was.rgb, now, jumped ? 1.0f : rate) : now, age);
}

kernel void xh_ambient_place_depth(
    constant AmbientParams &P [[buffer(0)]],
    depth2d<float, access::read> depth [[texture(0)]],
    device float4 *cells [[buffer(1)]],
    uint3 at [[thread_position_in_grid]]
) {
    if (at.x >= CX || at.y >= CY) return;
    float2 size = float2(P.width, P.height);
    float3 p = seen_depth(depth, int2((float2(at.xy) + 0.5f) * size / float2(CX, CY)), size, P);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}

kernel void xh_ambient_place_color(
    constant AmbientParams &P [[buffer(0)]],
    texture2d<float, access::read> depth [[texture(0)]],
    device float4 *cells [[buffer(1)]],
    uint3 at [[thread_position_in_grid]]
) {
    if (at.x >= CX || at.y >= CY) return;
    float2 size = float2(P.width, P.height);
    float3 p = seen_color(depth, int2((float2(at.xy) + 0.5f) * size / float2(CX, CY)), size, P);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}

inline void gather_at(float3 p, device const float4 *cells, device float4 *points, uint3 at) {
    float r2 = 0.25f + 0.0025f * p.z * p.z;
    float whole = 0.0f;
    float3 toward = 0.0f, light = 0.0f, red = 0.0f, green = 0.0f, blue = 0.0f;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25f * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6f);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}

kernel void xh_ambient_gather_depth(
    constant AmbientParams &P [[buffer(0)]],
    depth2d<float, access::read> depth [[texture(0)]],
    device const float4 *cells [[buffer(1)]],
    device float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]
) {
    if (at.x >= PX || at.y >= PY) return;
    float2 size = float2(P.width, P.height);
    float3 p = seen_depth(depth, int2((float2(at.xy) + 0.5f) * size / float2(PX, PY)), size, P);
    gather_at(p, cells, points, at);
}

kernel void xh_ambient_gather_color(
    constant AmbientParams &P [[buffer(0)]],
    texture2d<float, access::read> depth [[texture(0)]],
    device const float4 *cells [[buffer(1)]],
    device float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]
) {
    if (at.x >= PX || at.y >= PY) return;
    float2 size = float2(P.width, P.height);
    float3 p = seen_color(depth, int2((float2(at.xy) + 0.5f) * size / float2(PX, PY)), size, P);
    gather_at(p, cells, points, at);
}

inline float3 unpack_rgb9e5(uint v) {
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * exp2(float(v >> 27) - 24.0f);
}

inline uint pack_rgb9e5(float3 c) {
    c = clamp(c, 0.0f, 65408.0f);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9f)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5f) {
        e = min(e + 1, 31);
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

#define DEFINE_RAISE(NAME, DEPTH_TY, SEEN_FN, RAW_DEPTH_FN)                                      \
kernel void NAME(                                                                                \
    constant AmbientParams &P [[buffer(0)]],                                                     \
    DEPTH_TY depth [[texture(0)]],                                                               \
    texture2d<uint, access::read_write> light [[texture(1)]],                                    \
    device const float4 *cells [[buffer(1)]],                                                    \
    device const float4 *points [[buffer(2)]],                                                   \
    device atomic_uint *stats [[buffer(3)]],                                                     \
    uint3 at [[thread_position_in_grid]]                                                         \
) {                                                                                              \
    if (at.x >= P.width || at.y >= P.height) return;                                             \
    int2 p = int2(at.xy);                                                                        \
    if (P.constant_val <= 0.0f && RAW_DEPTH_FN(depth, p, P) <= 0.0f) return;                     \
    float2 size = float2(P.width, P.height);                                                     \
    float3 c = SEEN_FN(depth, p, size, P);                                                       \
    float3 l = SEEN_FN(depth, p + int2(-1, 0), size, P);                                         \
    float3 r = SEEN_FN(depth, p + int2(1, 0), size, P);                                          \
    float3 u = SEEN_FN(depth, p + int2(0, -1), size, P);                                         \
    float3 d = SEEN_FN(depth, p + int2(0, 1), size, P);                                          \
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;                                 \
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;                                 \
    float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));                            \
    if (dot(n, c) > 0.0f) n = -n;                                                                \
    float open = 1.0f;                                                                           \
    float px = min(P.radius * size.y / (2.0f * P.tan_y * c.z), 128.0f);                          \
    float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));  \
    if (P.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {                                       \
        float sum = 0.0f;                                                                        \
        const int N = 12;                                                                        \
        for (int i = 0; i < N; i++) {                                                            \
            float a = float(i) * 2.399963f + noise * 6.2831853f;                                 \
            float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5f) / float(N)) * px);       \
            float3 v = SEEN_FN(depth, p + int2(rint(o)), size, P) - c;                           \
            float vv = dot(v, v);                                                                \
            float over = dot(v, n) - 0.004f * c.z - 0.005f;                                      \
            sum += max(over, 0.0f) / sqrt(vv + 1e-6f) * saturate(1.0f - vv / (P.radius * P.radius)); \
        }                                                                                        \
        open = saturate(1.0f - P.strength * 2.0f * sum / float(N));                              \
    }                                                                                            \
    if (P.constant_val > 0.0f) {                                                                 \
        float3 found = float3(1.0f, 0.98f, 0.94f) * P.constant_val * open;                       \
        light.write(uint4(pack_rgb9e5(found), 0u, 0u, 0u), uint2(p));                            \
        return;                                                                                  \
    }                                                                                            \
    float2 g = (float2(p) + 0.5f) / size * float2(PX, PY) - 0.5f + (noise - 0.5f) * 0.5f;        \
    int2 g0 = int2(floor(g));                                                                    \
    float2 f = g - float2(g0);                                                                   \
    float4 sr = 0.0f, sg = 0.0f, sb = 0.0f;                                                      \
    float sum = 0.0f;                                                                            \
    for (int k = 0; k < 4; k++) {                                                                \
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0), int2(PX - 1, PY - 1));                 \
        float z = SEEN_FN(depth, int2((float2(q) + 0.5f) * size / float2(PX, PY)), size, P).z;   \
        float2 b = float2((k & 1) ? f.x : (1.0f - f.x), (k >> 1) ? f.y : (1.0f - f.y));          \
        float w = (b.x * b.y + 1e-3f) / (0.02f + abs(z - c.z) / c.z);                            \
        uint at0 = uint(q.y * PX + q.x) * 3u;                                                    \
        sr += w * points[at0];                                                                   \
        sg += w * points[at0 + 1];                                                               \
        sb += w * points[at0 + 2];                                                               \
        sum += w;                                                                                \
    }                                                                                            \
    float3 all = float3(sr.w, sg.w, sb.w) / sum;                                                 \
    float3 dipole = float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;                \
    float3 found;                                                                                \
    if (P.most < 0.0f) {                                                                         \
        float indoor = (cells[2 * CELLS + 1].w > 0.0f) ? cells[2 * CELLS + 1].y : 1.0f;          \
        float dir_wrap = clamp(1.0f + 0.22f * dot(dipole, LUMA) / max(dot(all, LUMA), 1e-4f), 0.84f, 1.16f); \
        float3 room = cells[CELLS].rgb;                                                          \
        float3 all_eff = mix(all, shape_indoor_lim(all, P.lift), indoor);                         \
        float3 base = max(mix(all_eff, room, 0.82f), 0.90f * room) * dir_wrap * P.level * P.gain; \
        float cap_eff = (P.cap > 0.0f) ? mix(min(P.cap, 0.24f), P.cap, indoor) : 0.0f;           \
        if (cap_eff > 0.0f) {                                                                    \
            float bl = dot(base, LUMA);                                                          \
            base *= rsqrt(1.0f + (bl / cap_eff) * (bl / cap_eff));                               \
        }                                                                                        \
        found = base * mix(1.0f, open, 0.55f) * P.expo;                                          \
    } else {                                                                                     \
        found = clamp(all + 1.2f * dipole, 0.2f * all, 2.5f * all);                              \
        found = mix(found, cells[CELLS].rgb, 0.2f) * P.level * open * P.gain;                    \
    }                                                                                            \
    float tint_eff = (P.most < 0.0f && found.b > found.r) ? min(P.tint, 0.18f) : P.tint;         \
    found = mix(float3(dot(found, LUMA)), found, tint_eff);                                      \
    float3 was = unpack_rgb9e5(light.read(uint2(p)).x);                                          \
    if (was.g < 0.5f * min(was.r, was.b) && max(was.r, was.b) > 0.02f) was = 0.0f;               \
    float left = dot(was, LUMA);                                                                 \
    if (P.most < 0.0f && (at.x & 31u) == 16u && (at.y & 31u) == 16u) {                           \
        atomic_fetch_add_explicit(&stats[4], 1u, memory_order_relaxed);                          \
        atomic_fetch_add_explicit(&stats[5], uint(min(left, 64.0f) * 256.0f), memory_order_relaxed); \
    }                                                                                            \
    if (P.most >= 0.0f) {                                                                        \
        float bound = P.fresh > 0.0f ? mix(1.0f, P.most, saturate(cells[CELLS].a / P.fresh)) : P.most; \
        float top = max(dot(found, LUMA) * bound, 1e-6f);                                        \
        float has = dot(was, LUMA);                                                              \
        was *= min(1.0f, top / max(has, 1e-6f));                                                 \
    }                                                                                            \
    float3 written = max(was, found);                                                            \
    light.write(uint4(pack_rgb9e5(written), 0u, 0u, 0u), uint2(p));                              \
    if (P.probe != 0u && (at.x & 63u) == 0u && (at.y & 63u) == 0u) {                             \
        atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);                          \
        atomic_fetch_add_explicit(&stats[1], uint(min(left, 1000.0f) * 256.0f), memory_order_relaxed); \
        atomic_fetch_add_explicit(&stats[2], uint(min(dot(found, LUMA), 1000.0f) * 256.0f), memory_order_relaxed); \
        atomic_fetch_add_explicit(&stats[3], uint(min(dot(written, LUMA), 1000.0f) * 256.0f), memory_order_relaxed); \
    }                                                                                            \
}

using Depth2DRead = depth2d<float, access::read>;
using Color2DRead = texture2d<float, access::read>;
DEFINE_RAISE(xh_ambient_raise_depth, Depth2DRead, seen_depth, raw_depth_depth)
DEFINE_RAISE(xh_ambient_raise_color, Color2DRead, seen_color, raw_depth_color)

kernel void xh_ambient_clear_air(
    constant AmbientParams &P [[buffer(0)]],
    texture3d<float, access::read> scattered_in [[texture(1)]],
    texture3d<float, access::write> scattered_out [[texture(2)]],
    device const float4 *cells [[buffer(1)]],
    device const float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]
) {
    uint w = scattered_in.get_width();
    uint h = scattered_in.get_height();
    uint d = scattered_in.get_depth();
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3u;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far_t = float(at.z) / float(max(d, 1u));
    float cap = P.air * mix(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far_t);
    float4 c = scattered_in.read(at);
    float has = dot(c.rgb, LUMA);
    if (has > cap && has > 1e-6f) {
        c.rgb *= cap / has;
    }
    scattered_out.write(c, at);
}
"#;

struct Pass {
    keep: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mean: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    place_depth: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    place_color: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    gather_depth: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    gather_color: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    raise_depth: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    raise_color: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    air: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    cells: Buffer,
    points: Buffer,
    stats: Buffer,
    air_copy: Mutex<Option<Texture>>,
}

// SAFETY: Metal pipeline states and buffers are free-threaded; `air_copy` is
// synchronized by its own `Mutex`.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn build_pass(host: &Host) -> Option<Pass> {
    let options = MTLCompileOptions::new();
    // Preserve `isnan` / `isinf` in `xh_ambient_keep`.
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library: Retained<ProtocolObject<dyn MTLLibrary>> = match host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), Some(&options))
    {
        Ok(lib) => lib,
        Err(e) => {
            tracing::error!(error = %e.localizedDescription(), "ambient stand-in MSL shaders failed to compile");
            #[cfg(test)]
            panic!("ambient MSL compile failed: {}", e.localizedDescription());
            #[cfg(not(test))]
            return None;
        }
    };
    let pipe = |name: &str| -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let func = library.newFunctionWithName(&NSString::from_str(name))?;
        host.device
            .newComputePipelineStateWithFunction_error(&func)
            .inspect_err(|e| tracing::error!(kernel = name, error = %e.localizedDescription(), "no compute pipeline for ambient stand-in"))
            .ok()
    };
    let buf = |len: usize| -> Option<Buffer> {
        Some(Shared(host.device.newBufferWithLength_options(
            len,
            MTLResourceOptions::StorageModeShared,
        )?))
    };
    Some(Pass {
        keep: pipe("xh_ambient_keep")?,
        mean: pipe("xh_ambient_mean")?,
        place_depth: pipe("xh_ambient_place_depth")?,
        place_color: pipe("xh_ambient_place_color")?,
        gather_depth: pipe("xh_ambient_gather_depth")?,
        gather_color: pipe("xh_ambient_gather_color")?,
        raise_depth: pipe("xh_ambient_raise_depth")?,
        raise_color: pipe("xh_ambient_raise_color")?,
        air: pipe("xh_ambient_clear_air")?,
        cells: buf(CELL_BYTES)?,
        points: buf(POINT_BYTES)?,
        stats: buf(256)?,
        air_copy: Mutex::new(None),
    })
}

fn pass(host: &Host) -> Option<&'static Pass> {
    #[cfg(test)]
    {
        static TEST_PASS: OnceLock<Option<Pass>> = OnceLock::new();
        return TEST_PASS.get_or_init(|| build_pass(host)).as_ref();
    }
    #[cfg(not(test))]
    {
        static PASS: OnceLock<Option<Pass>> = OnceLock::new();
        PASS.get_or_init(|| build_pass(host)).as_ref()
    }
}

static KEPT: AtomicBool = AtomicBool::new(false);

/// Textures bound by the title's compute dispatch for [`after`].
pub(crate) struct Views {
    pub(crate) image: Texture,
    pub(crate) depth: Texture,
}

fn is_depth_format(fmt: MTLPixelFormat) -> bool {
    matches!(
        fmt,
        MTLPixelFormat::Depth16Unorm
            | MTLPixelFormat::Depth32Float
            | MTLPixelFormat::Depth32Float_Stencil8
    )
}

pub(crate) fn is_depth_or_r32f(fmt: MTLPixelFormat) -> bool {
    is_depth_format(fmt) || fmt == MTLPixelFormat::R32Float
}

/// Encodes the stand-in dispatches into `commands` right after `role` ran.
pub(crate) fn after(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    role: Role,
    views: &Views,
) -> bool {
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    let most = if rt_real_active() { -1.0 } else { 4.0 };
    after_with(
        host,
        commands,
        role,
        views,
        level,
        constant,
        air(),
        &KEPT,
        most,
        knee(),
        cap(),
        hold_ms(),
    )
}

/// `XH_GPU_AMBIENT_SKIPPED=1` (off by default): when a
/// `CS_ScreenProbes_TemporalResolve*` program is not run (on the skip list,
/// `XH_GPU_SKIP_SHADERS`, or skipped after a GPU hang), the stand-in still
/// writes the diffuse light image the program would have written, so the
/// title's own lighting passes (`TL_PS_*`, `CS_ApplyCombinedDeferred`) get an
/// indirect term instead of the zeros that image holds (run g1: the image,
/// R32Uint 1280x720, 100% zero after the skipped program). Then set
/// `XH_GPU_LIT_AMBIENT=0`, or the lit view adds its own albedo term on top.
pub(crate) fn instead_of_skipped(role: Role, hash: &str) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    role == Role::Resolve
        && *ON
            .get_or_init(|| std::env::var("XH_GPU_AMBIENT_SKIPPED").is_ok_and(|v| v.trim() == "1"))
        && super::blame::skipped(hash)
}

/// As [`after`], for a skipped program ([`instead_of_skipped`]): what the
/// image held (stale or zero, nothing wrote it this frame) is not kept.
pub(crate) fn instead(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    role: Role,
    views: &Views,
) -> bool {
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    // (`most` 0: the raise bounds what was there by 0 times the estimate.)
    after_with(
        host,
        commands,
        role,
        views,
        level,
        constant,
        air(),
        &KEPT,
        0.0,
        knee(),
        cap(),
        hold_ms(),
    )
}

#[allow(clippy::too_many_arguments)]
fn after_with(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    role: Role,
    views: &Views,
    level: f32,
    constant: f32,
    air_cap: f32,
    kept: &AtomicBool,
    most: f32,
    knee_val: f32,
    cap_val: f32,
    hold_val: f32,
) -> bool {
    let Some(pass) = pass(host) else {
        return false;
    };
    if role != Role::Radiance && constant == 0.0 && !kept.load(Ordering::Relaxed) {
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air_cap == 0.0) {
        return false;
    }
    let width = views.image.0.width() as u32;
    let height = views.image.0.height() as u32;
    let slices = views.image.0.depth() as u32;
    if width == 0 || height == 0 {
        return false;
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(
            ?role,
            width,
            height,
            level,
            constant,
            "ambient stand-in active on Metal"
        );
    }

    let air_snapshot = if role == Role::Air {
        let mut slot = pass.air_copy.lock().unwrap_or_else(|e| e.into_inner());
        let fmt = views.image.0.pixelFormat();
        if slot.as_ref().is_none_or(|t| {
            t.0.width() != width as usize
                || t.0.height() != height as usize
                || t.0.depth() != slices.max(1) as usize
                || t.0.pixelFormat() != fmt
        }) {
            let desc = MTLTextureDescriptor::new();
            desc.setTextureType(MTLTextureType::Type3D);
            desc.setPixelFormat(fmt);
            // SAFETY: non-zero dimensions from a live 3D texture.
            unsafe {
                desc.setWidth(width as usize);
                desc.setHeight(height as usize);
                desc.setDepth(slices.max(1) as usize);
            }
            desc.setUsage(MTLTextureUsage::ShaderRead);
            desc.setStorageMode(MTLStorageMode::Private);
            *slot = host.device.newTextureWithDescriptor(&desc).map(Shared);
        }
        let Some(copy) = slot.clone() else {
            return false;
        };
        let Some(blit) = commands.blitCommandEncoder() else {
            return false;
        };
        // SAFETY: identical 3D dimensions and pixel format.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &views.image.0,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: width as usize, height: height as usize, depth: slices.max(1) as usize },
                &copy.0,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
            );
        }
        blit.endEncoding();
        Some(copy)
    } else {
        None
    };

    let Some(encoder) = commands.computeCommandEncoder() else {
        return false;
    };
    encoder.setLabel(Some(&NSString::from_str("ambient")));
    let [strength, radius] = shade();
    let params = AmbientParams {
        level,
        constant_val: constant,
        strength,
        radius,
        near_z: 0.1,
        tan_y: 0.45,
        width,
        height,
        follow: follow(role),
        most,
        air: air_cap,
        probe: u32::from(probe()),
        jump: if most < 0.0 && std::env::var_os("XH_GPU_AMBIENT_SETTLE").is_none() {
            0.0
        } else {
            settle().map_or(0.0, |s| s.jump)
        },
        fresh: settle().map_or(0.0, |s| s.fresh),
        dt: frame_ms(role) / 1000.0,
        gain: gain(),
        tint: tint(),
        knee: knee_val,
        cap: cap_val,
        follow_down: follow_down_for(role, hold_val),
        expo: exposure_scale_for(exposure_ref(), exposure()),
        lift: lift(),
    };
    // SAFETY: `params` is copied by Metal; buffers are live `StorageModeShared`
    // allocations owned by `pass`.
    unsafe {
        encoder.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            size_of::<AmbientParams>(),
            0,
        );
        encoder.setBuffer_offset_atIndex(Some(&pass.cells.0), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(&pass.points.0), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(&pass.stats.0), 0, 3);
        encoder.setTexture_atIndex(Some(&views.depth.0), 0);
        encoder.setTexture_atIndex(Some(&views.image.0), 1);
    }

    let dispatch = |pso: &ProtocolObject<dyn MTLComputePipelineState>,
                    groups: (u32, u32, u32),
                    threads: (usize, usize, usize),
                    barrier_after: bool| {
        encoder.setComputePipelineState(pso);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups.0 as usize,
                height: groups.1 as usize,
                depth: groups.2 as usize,
            },
            MTLSize {
                width: threads.0,
                height: threads.1,
                depth: threads.2,
            },
        );
        if barrier_after {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    };

    let depth_tex = is_depth_format(views.depth.0.pixelFormat());
    match role {
        Role::Radiance => {
            dispatch(&pass.keep, (8, 9, 1), (8, 4, 1), true);
            dispatch(&pass.mean, (1, 1, 1), (1, 1, 1), false);
            kept.store(true, Ordering::Relaxed);
        }
        Role::Air => {
            if let Some(copy) = &air_snapshot {
                // SAFETY: valid textures for `scattered_in` (1) and `scattered_out` (2).
                unsafe {
                    encoder.setTexture_atIndex(Some(&copy.0), 1);
                    encoder.setTexture_atIndex(Some(&views.image.0), 2);
                }
                dispatch(
                    &pass.air,
                    (
                        width.div_ceil(8),
                        height.div_ceil(8),
                        slices.max(1).div_ceil(2),
                    ),
                    (8, 8, 2),
                    false,
                );
            }
        }
        Role::Resolve => {
            if constant == 0.0 {
                let place = if depth_tex {
                    &pass.place_depth
                } else {
                    &pass.place_color
                };
                let gather = if depth_tex {
                    &pass.gather_depth
                } else {
                    &pass.gather_color
                };
                dispatch(place, (8, 9, 1), (8, 4, 1), true);
                dispatch(gather, (20, 45, 1), (8, 2, 1), true);
            }
            let raise = if depth_tex {
                &pass.raise_depth
            } else {
                &pass.raise_color
            };
            dispatch(
                raise,
                (width.div_ceil(8), height.div_ceil(8), 1),
                (8, 8, 1),
                false,
            );
        }
    }
    encoder.endEncoding();
    if role == Role::Resolve && probe() {
        probe_line(pass, width, height);
    }
    true
}

/// `XH_GPU_AMBIENT_PROBE=1` (off by default): once a second, logs what the
/// raise did across sampled pixels (`1` in `4,096`): the mean luminance left
/// by `CS_ScreenProbes_TemporalResolve*`, the stand-in's estimate, and what
/// was written (`max(was, found)`).
fn probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_AMBIENT_PROBE").is_ok_and(|v| v.trim() == "1"))
}

fn probe_line(pass: &Pass, width: u32, height: u32) {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    CALLS.fetch_add(1, Ordering::Relaxed);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let words = pass.stats.0.contents().as_ptr().cast::<AtomicU32>();
    // SAFETY: `pass.stats` holds 64 u32 words in shared memory, accessed as atomics.
    let [n, was, found, written] =
        [0, 1, 2, 3].map(|i| unsafe { (*words.add(i)).swap(0, Ordering::Relaxed) });
    let calls = CALLS.swap(0, Ordering::Relaxed);
    if n == 0 {
        return;
    }
    let mean = |sum: u32| f64::from(sum) / 256.0 / f64::from(n);
    // SAFETY: `pass.cells` holds `2 * CELLS + 2` float4s; cell `CELLS` `.w` is
    // room mean age and `2 * CELLS + 1` `.xy` are `(rt_mean, indoor)`.
    // `CELLS` `.rgb` is the room mean the estimate starts from and
    // `2 * CELLS + 1` `.z` the measured mean before shaping (`xh_ambient_mean`).
    let (room_age, rt_mean, indoor, room, raw) = unsafe {
        let f = pass.cells.0.contents().as_ptr().cast::<f32>();
        let room = [0, 1, 2].map(|i| f.add(CELLS * 4 + i).read_volatile());
        (
            f.add(CELLS * 4 + 3).read_volatile(),
            f.add((2 * CELLS + 1) * 4).read_volatile(),
            f.add((2 * CELLS + 1) * 4 + 1).read_volatile(),
            0.2126 * room[0] + 0.7152 * room[1] + 0.0722 * room[2],
            f.add((2 * CELLS + 1) * 4 + 2).read_volatile(),
        )
    };
    let exposure = exposure();
    eprintln!(
        "[xhost] ambient probe: t={:.0}s {width}x{height} raises={calls} pixels={n} was={:.4} found={:.4} written={:.4} gain={:.3} room_mean_age={:.1}s rt_mean={:.4} indoor={:.2} exposure={:.2} expo_scale={:.3} room={:.4} raw={:.4} shown_found={:.2}",
        now as f64 / 1000.0,
        mean(was),
        mean(found),
        mean(written),
        gain(),
        room_age,
        rt_mean,
        indoor,
        exposure,
        exposure_scale_for(exposure_ref(), exposure),
        room,
        raw,
        mean(found) * f64::from(exposure),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandQueue, MTLRegion};

    #[test]
    fn settings_and_roles() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("OFF"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);

        assert_eq!(
            role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."),
            Some(Role::Resolve)
        );
        assert_eq!(
            role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."),
            Some(Role::Radiance)
        );
        assert_eq!(
            role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"),
            Some(Role::Air)
        );
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn pack_r11g11b10_cpu(r: f32, g: f32, b: f32) -> u32 {
        fn enc(v: f32, mant_bits: u32) -> u32 {
            if !v.is_finite() || v <= 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127;
            let mant = bits & 0x7f_ffff;
            let e = exp + 15;
            if e <= 0 {
                return 0;
            }
            if e >= 31 {
                return (31 << mant_bits) - 1;
            }
            ((e as u32) << mant_bits) | (mant >> (23 - mant_bits))
        }
        enc(r, 6) | (enc(g, 6) << 11) | (enc(b, 5) << 22)
    }

    #[test]
    fn empty_bvh_and_ambient_passes_execute_on_metal() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let bvh = empty_bvh(host).expect("empty BVH buffers");
        assert_eq!(bvh.directory.length(), (MEMORY_PAGES as usize) * 8);
        assert_eq!(bvh.faults.length(), (MEMORY_FAULTS as usize) * 4);
        assert_eq!(empty_bvh_null_slot(host, None), 0);

        let (w, h) = (64usize, 36usize);
        // 1. Radiance texture (`RG11B10Float`), filled with bright warm light.
        let rad_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RG11B10Float,
                w,
                h,
                false,
            )
        };
        rad_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let radiance = Shared(
            host.device
                .newTextureWithDescriptor(&rad_desc)
                .expect("radiance texture"),
        );
        // 0x3c00 in 11-bit float (~1.0): r=1.0 (0x3c0), g=1.0 (0x3c0 << 11), b=1.0 (0x1e0 << 22).
        let one_r11g11b10: u32 = 0x3c0 | (0x3c0 << 11) | (0x1e0 << 22);
        let rad_pixels = vec![one_r11g11b10; w * h];
        unsafe {
            radiance.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(rad_pixels.as_ptr().cast_mut()).unwrap().cast(),
                w * 4,
            );
        }

        // 2. Depth texture (`Depth32Float`) and diffuse light UAV (`R32Uint`, all zero).
        let depth_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                w,
                h,
                false,
            )
        };
        depth_desc.setUsage(MTLTextureUsage::ShaderRead);
        depth_desc.setStorageMode(MTLStorageMode::Shared);
        let depth = Shared(
            host.device
                .newTextureWithDescriptor(&depth_desc)
                .expect("depth texture"),
        );
        let depth_pixels = vec![0.02f32; w * h]; // z = 0.1 / 0.02 = 5m
        unsafe {
            depth.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(depth_pixels.as_ptr().cast_mut())
                    .unwrap()
                    .cast(),
                w * 4,
            );
        }

        let light_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                w,
                h,
                false,
            )
        };
        light_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        light_desc.setStorageMode(MTLStorageMode::Shared);
        let light = Shared(
            host.device
                .newTextureWithDescriptor(&light_desc)
                .expect("light texture"),
        );
        let zero_pixels = vec![0u32; w * h];
        unsafe {
            light.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(zero_pixels.as_ptr().cast_mut())
                    .unwrap()
                    .cast(),
                w * 4,
            );
        }

        let kept = AtomicBool::new(false);
        let commands = host.queue.commandBuffer().expect("command buffer");
        assert!(after_with(
            host,
            &commands,
            Role::Radiance,
            &Views {
                image: radiance.clone(),
                depth: radiance
            },
            0.8,
            0.0,
            0.0,
            &kept,
            4.0,
            20.0,
            0.0,
            0.0,
        ));
        assert!(after_with(
            host,
            &commands,
            Role::Resolve,
            &Views {
                image: light.clone(),
                depth
            },
            0.8,
            0.0,
            0.0,
            &kept,
            4.0,
            20.0,
            0.0,
            0.0,
        ));
        commands.commit();
        commands.waitUntilCompleted();

        let mut out = vec![0u32; w * h];
        unsafe {
            light.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr()).unwrap().cast(),
                w * 4,
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
            );
        }
        // Previously all-zero indoor diffuse texels must now hold non-zero R9G9B9E5 bounce light.
        assert!(
            out.iter().all(|&px| px != 0),
            "expected raised non-zero R9G9B9E5 diffuse light"
        );
    }

    fn unpack_rgb9e5_cpu(v: u32) -> [f32; 3] {
        let scale = f32::exp2(((v >> 27) as i32 - 24) as f32);
        [
            ((v & 511) as f32) * scale,
            (((v >> 9) & 511) as f32) * scale,
            (((v >> 18) & 511) as f32) * scale,
        ]
    }

    fn pack_rgb9e5_cpu(c: [f32; 3]) -> u32 {
        let top = c[0].max(c[1]).max(c[2]).clamp(0.0, 65408.0);
        let mut e = (top.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
        let mut scale = f32::exp2((24 - e) as f32);
        if top * scale >= 511.5 {
            e = (e + 1).min(31);
            scale = f32::exp2((24 - e) as f32);
        }
        let m = |x: f32| ((x.clamp(0.0, 65408.0) * scale + 0.5) as u32).min(511);
        m(c[0]) | (m(c[1]) << 9) | (m(c[2]) << 18) | ((e as u32) << 27)
    }

    #[test]
    fn rt_floor_preserves_bright_rt_and_skips_sky() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        if let Some(p) = pass(host) {
            // Reset room mean and RT stats so this test starts from a fresh state.
            unsafe {
                std::ptr::write_bytes(p.cells.0.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES);
                std::ptr::write_bytes(p.stats.0.contents().as_ptr().cast::<u8>(), 0, 256);
            }
        }
        let (w, h) = (64usize, 36usize);
        let rad_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RG11B10Float,
                w,
                h,
                false,
            )
        };
        rad_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let radiance = Shared(
            host.device
                .newTextureWithDescriptor(&rad_desc)
                .expect("radiance"),
        );
        let one_r11g11b10: u32 = 0x3c0 | (0x3c0 << 11) | (0x1e0 << 22);
        let rad_pixels = vec![one_r11g11b10; w * h];
        unsafe {
            radiance.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(rad_pixels.as_ptr().cast_mut()).unwrap().cast(),
                w * 4,
            );
        }

        let depth_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                w,
                h,
                false,
            )
        };
        depth_desc.setUsage(MTLTextureUsage::ShaderRead);
        depth_desc.setStorageMode(MTLStorageMode::Shared);
        let depth = Shared(
            host.device
                .newTextureWithDescriptor(&depth_desc)
                .expect("depth"),
        );
        let mut depth_pixels = vec![0.02f32; w * h];
        depth_pixels[10 * w + 30] = 0.0; // reversed-Z sky pixel at (30, 10)
        unsafe {
            depth.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(depth_pixels.as_ptr().cast_mut())
                    .unwrap()
                    .cast(),
                w * 4,
            );
        }

        let light_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                w,
                h,
                false,
            )
        };
        light_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        light_desc.setStorageMode(MTLStorageMode::Shared);
        let light = Shared(
            host.device
                .newTextureWithDescriptor(&light_desc)
                .expect("light"),
        );
        let mut init_light = vec![pack_rgb9e5_cpu([0.004, 0.002, 0.001]); w * h];
        init_light[10 * w + 10] = pack_rgb9e5_cpu([8.0, 6.0, 5.0]); // bright sunlit RT pixel
        init_light[10 * w + 30] = 0; // sky pixel cleared to 0
        unsafe {
            light.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(init_light.as_ptr().cast_mut()).unwrap().cast(),
                w * 4,
            );
        }

        let kept = AtomicBool::new(false);
        let commands = host.queue.commandBuffer().expect("command buffer");
        assert!(after_with(
            host,
            &commands,
            Role::Radiance,
            &Views {
                image: radiance.clone(),
                depth: radiance
            },
            3.8,
            0.0,
            0.0,
            &kept,
            -1.0,
            2.5,
            0.88,
            120000.0,
        ));
        assert!(after_with(
            host,
            &commands,
            Role::Resolve,
            &Views {
                image: light.clone(),
                depth
            },
            3.8,
            0.0,
            0.0,
            &kept,
            -1.0,
            2.5,
            0.88,
            120000.0,
        ));
        commands.commit();
        commands.waitUntilCompleted();

        let mut out = vec![0u32; w * h];
        unsafe {
            light.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr()).unwrap().cast(),
                w * 4,
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
            );
        }
        let bright = unpack_rgb9e5_cpu(out[10 * w + 10]);
        let shaded = unpack_rgb9e5_cpu(out[20 * w + 20]);
        assert!(
            bright[0] >= 7.9 && bright[1] >= 5.9,
            "bright RT pixel must stay unclamped: {bright:?}"
        );
        assert!(
            shaded[0] > 0.45 && shaded[0] <= 0.88,
            "shaded indoor pixel must rise within cap: {shaded:?}"
        );
        assert_eq!(out[10 * w + 30], 0, "reversed-Z sky pixel must stay zero");
    }

    #[test]
    fn rt_room_bounce_holds_steady_across_dark_pan_and_caps_window_surge() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let p = pass(host).expect("ambient pass");
        unsafe {
            std::ptr::write_bytes(p.cells.0.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES);
            std::ptr::write_bytes(p.stats.0.contents().as_ptr().cast::<u8>(), 0, 256);
        }

        let (w, h) = (64usize, 36usize);
        let rad_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RG11B10Float,
                w,
                h,
                false,
            )
        };
        rad_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let radiance = Shared(
            host.device
                .newTextureWithDescriptor(&rad_desc)
                .expect("radiance"),
        );

        let depth_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                w,
                h,
                false,
            )
        };
        depth_desc.setUsage(MTLTextureUsage::ShaderRead);
        depth_desc.setStorageMode(MTLStorageMode::Shared);
        let depth = Shared(
            host.device
                .newTextureWithDescriptor(&depth_desc)
                .expect("depth"),
        );
        let depth_pixels = vec![0.02f32; w * h];
        unsafe {
            depth.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(depth_pixels.as_ptr().cast_mut())
                    .unwrap()
                    .cast(),
                w * 4,
            );
        }

        let light_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                w,
                h,
                false,
            )
        };
        light_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        light_desc.setStorageMode(MTLStorageMode::Shared);
        let light = Shared(
            host.device
                .newTextureWithDescriptor(&light_desc)
                .expect("light"),
        );

        let run_step = |rad_pixels: &[u32], kept: &AtomicBool| -> [f32; 3] {
            let zero_light = vec![0u32; w * h];
            unsafe {
                radiance.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                    },
                    0,
                    NonNull::new(rad_pixels.as_ptr().cast_mut()).unwrap().cast(),
                    w * 4,
                );
                light.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                    },
                    0,
                    NonNull::new(zero_light.as_ptr().cast_mut()).unwrap().cast(),
                    w * 4,
                );
            }
            let commands = host.queue.commandBuffer().expect("command buffer");
            assert!(after_with(
                host,
                &commands,
                Role::Radiance,
                &Views {
                    image: radiance.clone(),
                    depth: radiance.clone()
                },
                3.8,
                0.0,
                0.0,
                kept,
                -1.0,
                2.5,
                0.88,
                120000.0,
            ));
            assert!(after_with(
                host,
                &commands,
                Role::Resolve,
                &Views {
                    image: light.clone(),
                    depth: depth.clone()
                },
                3.8,
                0.0,
                0.0,
                kept,
                -1.0,
                2.5,
                0.88,
                120000.0,
            ));
            commands.commit();
            commands.waitUntilCompleted();
            let mut out = vec![0u32; w * h];
            unsafe {
                light.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    NonNull::new(out.as_mut_ptr()).unwrap().cast(),
                    w * 4,
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                    },
                    0,
                );
            }
            unpack_rgb9e5_cpu(out[18 * w + 32])
        };

        // Restores the bound from the environment when the test ends, passing or not.
        struct LiftReset;
        impl Drop for LiftReset {
            fn drop(&mut self) {
                LIFT_FOR_TEST.store(u32::MAX, Ordering::Relaxed);
            }
        }
        let _lift_reset = LiftReset;
        let reset_cells = || unsafe {
            std::ptr::write_bytes(p.cells.0.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES);
            std::ptr::write_bytes(p.stats.0.contents().as_ptr().cast::<u8>(), 0, 256);
        };

        // 0. Cold start directly on a cool-blue dark steel door (no prior window memory).
        let dark_blue_door = vec![pack_r11g11b10_cpu(0.015, 0.015, 0.022); w * h];
        // 0a. Unbounded lift (`XH_GPU_AMBIENT_LIFT=0`, the `e0fe6908` behaviour): the
        // dim room is raised to a lit room's level.
        LIFT_FOR_TEST.store(0.0f32.to_bits(), Ordering::Relaxed);
        let cold_kept = AtomicBool::new(false);
        let cold = run_step(&dark_blue_door, &cold_kept);
        let cold_luma = 0.2126 * cold[0] + 0.7152 * cold[1] + 0.0722 * cold[2];
        assert!(
            cold_luma >= 0.40,
            "cold-start dim room must lift skin bounce >= 0.40: {cold:?} (luma={cold_luma})"
        );
        assert!(
            cold[0] >= cold[2],
            "cool-blue door walls must not turn bounce blue: {cold:?}"
        );

        // 0b. The default bound: the light follows the measured scene instead of
        // jumping to a lit room's level (the night-street brightening, CHAT.md
        // 178-180), but the dim room still gets some warm bounce.
        reset_cells();
        LIFT_FOR_TEST.store(LIFT_DEFAULT.to_bits(), Ordering::Relaxed);
        let bounded_kept = AtomicBool::new(false);
        let bounded = run_step(&dark_blue_door, &bounded_kept);
        let bounded_luma = 0.2126 * bounded[0] + 0.7152 * bounded[1] + 0.0722 * bounded[2];
        assert!(
            bounded_luma > 0.0 && bounded_luma <= 0.5 * cold_luma,
            "bounded cold start must follow the dim scene, well under the unbounded lift: {bounded:?} (luma={bounded_luma}, unbounded {cold_luma})"
        );
        assert!(
            bounded[0] >= bounded[2],
            "cool-blue door walls must not turn bounce blue: {bounded:?}"
        );

        // Reset before testing window -> pan -> black fade sequence.
        unsafe {
            std::ptr::write_bytes(p.cells.0.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES);
            std::ptr::write_bytes(p.stats.0.contents().as_ptr().cast::<u8>(), 0, 256);
        }
        let kept = AtomicBool::new(false);
        // 1. Sunlit room with a blazing 10.0 exterior window patch on half the screen.
        let mut window_rad = vec![pack_r11g11b10_cpu(0.15, 0.12, 0.09); w * h];
        for y in 0..h {
            for x in (w / 2)..w {
                window_rad[y * w + x] = pack_r11g11b10_cpu(10.0, 9.0, 8.0);
            }
        }
        let lit = run_step(&window_rad, &kept);
        let lit_luma = 0.2126 * lit[0] + 0.7152 * lit[1] + 0.0722 * lit[2];
        assert!(
            lit_luma > 0.48 && lit_luma <= 0.88,
            "window surge must stay within cap: {lit:?} (luma={lit_luma})"
        );

        // 2. Immediate camera pan to a cool-blue dark steel door — room bounce must hold >80% and stay warm (R >= B).
        let panned = run_step(&dark_blue_door, &kept);
        let panned_luma = 0.2126 * panned[0] + 0.7152 * panned[1] + 0.0722 * panned[2];
        assert!(
            panned_luma >= 0.80 * lit_luma,
            "dark-corner pan must retain >80% of room bounce: panned={panned_luma} vs lit={lit_luma}"
        );
        assert!(
            panned[0] >= panned[2],
            "panned bounce must stay warm/neutral (R >= B): {panned:?}"
        );

        // 3. True black screen / fade-to-black frames must decay room mean cleanly toward zero.
        let black_rad = vec![0u32; w * h];
        let mut faded = panned;
        for _ in 0..48 {
            faded = run_step(&black_rad, &kept);
        }
        let faded_luma = 0.2126 * faded[0] + 0.7152 * faded[1] + 0.0722 * faded[2];
        assert!(
            faded_luma < 0.02,
            "black fade must clear room bounce toward zero: {faded_luma}"
        );
    }

    #[test]
    fn rt_outdoor_high_was_scales_down_cap() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let p = pass(host).expect("ambient pass");
        unsafe {
            std::ptr::write_bytes(p.cells.0.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES);
            std::ptr::write_bytes(p.stats.0.contents().as_ptr().cast::<u8>(), 0, 256);
        }

        // 160x160 yields 5x5 = 25 sparse `32x32` RT probe samples (>= 16).
        let (w, h) = (160usize, 160usize);
        let rad_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RG11B10Float,
                w,
                h,
                false,
            )
        };
        rad_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let radiance = Shared(
            host.device
                .newTextureWithDescriptor(&rad_desc)
                .expect("radiance"),
        );
        let bright_rad = vec![pack_r11g11b10_cpu(4.0, 4.0, 4.0); w * h];
        unsafe {
            radiance.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(bright_rad.as_ptr().cast_mut()).unwrap().cast(),
                w * 4,
            );
        }

        let depth_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                w,
                h,
                false,
            )
        };
        depth_desc.setUsage(MTLTextureUsage::ShaderRead);
        depth_desc.setStorageMode(MTLStorageMode::Shared);
        let depth = Shared(
            host.device
                .newTextureWithDescriptor(&depth_desc)
                .expect("depth"),
        );
        let depth_pixels = vec![0.02f32; w * h];
        unsafe {
            depth.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
                NonNull::new(depth_pixels.as_ptr().cast_mut())
                    .unwrap()
                    .cast(),
                w * 4,
            );
        }

        let light_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                w,
                h,
                false,
            )
        };
        light_desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        light_desc.setStorageMode(MTLStorageMode::Shared);
        let light = Shared(
            host.device
                .newTextureWithDescriptor(&light_desc)
                .expect("light"),
        );

        let mut outdoor_light = vec![pack_rgb9e5_cpu([3.0, 3.0, 3.0]); w * h];
        outdoor_light[20 * w + 20] = pack_rgb9e5_cpu([0.05, 0.05, 0.05]);

        let kept = AtomicBool::new(false);
        for _ in 0..6 {
            unsafe {
                light.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                    },
                    0,
                    NonNull::new(outdoor_light.as_ptr().cast_mut())
                        .unwrap()
                        .cast(),
                    w * 4,
                );
            }
            let commands = host.queue.commandBuffer().expect("command buffer");
            assert!(after_with(
                host,
                &commands,
                Role::Radiance,
                &Views {
                    image: radiance.clone(),
                    depth: radiance.clone()
                },
                3.8,
                0.0,
                0.0,
                &kept,
                -1.0,
                2.5,
                0.88,
                120000.0,
            ));
            assert!(after_with(
                host,
                &commands,
                Role::Resolve,
                &Views {
                    image: light.clone(),
                    depth: depth.clone()
                },
                3.8,
                0.0,
                0.0,
                &kept,
                -1.0,
                2.5,
                0.88,
                120000.0,
            ));
            commands.commit();
            commands.waitUntilCompleted();
        }

        let mut out = vec![0u32; w * h];
        unsafe {
            light.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr()).unwrap().cast(),
                w * 4,
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                },
                0,
            );
        }
        let sky_lit = unpack_rgb9e5_cpu(out[80 * w + 80]);
        let shaded = unpack_rgb9e5_cpu(out[20 * w + 20]);
        let shaded_luma = 0.2126 * shaded[0] + 0.7152 * shaded[1] + 0.0722 * shaded[2];
        assert!(
            sky_lit[0] >= 2.95,
            "outdoor RT pixel must remain >= 2.95: {sky_lit:?}"
        );
        assert!(
            shaded_luma <= 0.26,
            "outdoor shaded pixel must stay capped <= 0.26 when rt_mean > 1.60: {shaded:?} (luma={shaded_luma})"
        );
    }

    #[test]
    fn rt_resolve_and_ambient_defaults() {
        assert!(rt_resolve_from(None, true));
        assert!(!rt_resolve_from(None, false));
        assert!(!rt_resolve_from(Some("0"), true));
        assert!(rt_resolve_from(Some("1"), false));

        assert_eq!(set_from(None, true), Set::Estimate(3.8));
        assert_eq!(set_from(None, false), Set::Estimate(0.8));
        assert_eq!(set_from(Some("0"), true), Set::Off);
        assert_eq!(set_from(Some("0.5"), true), Set::Estimate(0.5));
        assert_eq!(set_from(Some("off"), false), Set::Off);
        assert_eq!(knee_from(None, true), 2.5);
        assert_eq!(knee_from(None, false), 20.0);
        assert_eq!(knee_from(Some("5.5"), true), 5.5);
        assert_eq!(cap_from(None, true), 0.88);
        assert_eq!(cap_from(None, false), 0.0);
        assert_eq!(cap_from(Some("off"), true), 0.0);
        assert_eq!(cap_from(Some("0.3"), false), 0.3);
        assert_eq!(tint_from(None, true), 0.40);
        assert_eq!(tint_from(None, false), 0.35);
        assert_eq!(hold_from(None, true), 120000.0);
        assert_eq!(hold_from(None, false), 0.0);
        assert_eq!(hold_from(Some("0"), true), 0.0);
    }

    #[test]
    fn exposure_reference_scales_only_above_it() {
        assert_eq!(exposure_ref_from(None), 0.0);
        assert_eq!(exposure_ref_from(Some("off")), 0.0);
        assert_eq!(exposure_ref_from(Some("-3")), 0.0);
        assert_eq!(exposure_ref_from(Some(" 40 ")), 40.0);
        // Off, or the exposure not seen yet: unchanged.
        assert_eq!(exposure_scale_for(0.0, 140.0), 1.0);
        assert_eq!(exposure_scale_for(40.0, 0.0), 1.0);
        assert_eq!(exposure_scale_for(40.0, f32::NAN), 1.0);
        // At or below the reference: unchanged.
        assert_eq!(exposure_scale_for(40.0, 16.0), 1.0);
        assert_eq!(exposure_scale_for(40.0, 40.0), 1.0);
        // Above it, what reaches the screen (estimate times exposure) stays at the reference's.
        let s = exposure_scale_for(40.0, 160.0);
        assert!((s - 0.25).abs() < 1e-6);
        assert!((0.6 * s * 160.0 - 0.6 * 40.0).abs() < 1e-4);
        assert_eq!(lift_from(None), LIFT_DEFAULT);
        assert_eq!(LIFT_DEFAULT, 1.5);
        assert_eq!(lift_from(Some("0")), 0.0);
        assert_eq!(lift_from(Some("2")), 2.0);
        assert_eq!(lift_from(Some("-1")), LIFT_DEFAULT);
        assert_eq!(lift_from(Some("x")), LIFT_DEFAULT);
    }
}
