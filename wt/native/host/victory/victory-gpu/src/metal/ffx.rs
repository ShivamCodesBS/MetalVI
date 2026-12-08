//! `XH_GPU_UPSCALER=metalfx`: the title's upscaler replaced at its API.
//!
//! The title drives FSR through the FidelityFX API of
//! `amd_fidelityfx_loader_xbox.dll` (exports `ffxCreateContext`,
//! `ffxDispatch`, ...). Its `ffxDispatch` is replaced by the host's
//! ([`install`], through the module loader's export overrides): an upscale
//! dispatch (`FFX_API_DISPATCH_DESC_TYPE_UPSCALE`) is not passed to the
//! library; the resources and parameters it names are recorded into the
//! title's command list as one op ([`super::record::Op::Upscale`]), which
//! the replay turns into MetalFX ([`super::metalfx::temporal`]). Every other
//! call goes to the library untouched (its queries of the jitter phase,
//! configuration, other effects). `ffxCreateContext` is passed through too,
//! the upscale context's flags noted on the way (depth inverted, auto
//! exposure).
//!
//! Why at the API and not at the chain's dispatches: run wf3 showed the
//! library's own command-list calls do not reach the host's recording as
//! the title's do (its root tables never, its root view with index -1),
//! and the API's descriptor names the upscaler's inputs explicitly, by
//! role, for any scene and resolution.
//!
//! The descriptor's layout: FidelityFX SDK 4.1's `ffx_upscale.h` /
//! `ffx_api_types.h` (`GDK Files/Samples/Kits/FidelityFX`, MIT), x64:
//! header (type u64, next pointer) 0..16, the command list at 16, seven
//! `FfxApiResource`s of 48 bytes from 24 (pointer, an 8-word description,
//! the state, padding), then from 360 jitter, motion-vector scale, render
//! size, upscale size, sharpening (bool) and sharpness, frame time,
//! pre-exposure at 404, reset (bool) at 408, the camera's near, far and
//! field of view, the view-space factor, flags at 428.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::record::Upscale;

/// `FFX_API_DISPATCH_DESC_TYPE_UPSCALE`.
pub(crate) const DISPATCH_UPSCALE: u64 = 0x0001_0001;
/// `FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE`.
pub(crate) const CREATE_UPSCALE: u64 = 0x0001_0000;
const LOADER: &str = "amd_fidelityfx_loader_xbox.dll";

/// The flags of the last upscale context created.
static CONTEXT_FLAGS: AtomicU32 = AtomicU32::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Before the title loads the loader: its `ffxDispatch` and
/// `ffxCreateContext` become the host's (with `XH_GPU_UPSCALER=metalfx` or
/// `XH_GPU_FRAMEGEN=metalfx`).
pub fn install() {
    if !super::metalfx::on() && !super::metalfx::native() && !super::framegen::on() {
        return;
    }
    xenora_host::module::set_export_override(LOADER, "ffxDispatch", xh_guest::addr!(ffx_dispatch));
    xenora_host::module::set_export_override(
        LOADER,
        "ffxCreateContext",
        xh_guest::addr!(ffx_create_context),
    );
    xenora_host::module::set_export_override(LOADER, "ffxQuery", xh_guest::addr!(ffx_query));
}

/// `FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT`, `..._GETJITTEROFFSET`.
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER: u64 = 0x0001_0005;

/// FSR's jitter phase count for a scale between render and display width:
/// `8 * (display / render)^2`, rounded down (the SDK's formula).
pub(crate) fn phase_count(render: u32, display: u32) -> i32 {
    if render == 0 {
        return 1;
    }
    let ratio = display as f32 / render as f32;
    ((8.0 * ratio * ratio) as i32).max(1)
}

/// Element `index` (from 1) of the Halton sequence in `base`.
fn halton(mut index: i32, base: i32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// FSR's jitter offset for `index` of a sequence of `phases`: Halton(2, 3) of
/// `index mod phases + 1`, less a half, in render pixels (the SDK's formula).
pub(crate) fn jitter_offset(index: i32, phases: i32) -> (f32, f32) {
    let phases = phases.max(1);
    let i = index.rem_euclid(phases) + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

static QUERIES: AtomicU64 = AtomicU64::new(0);

/// `ffxQuery`: passed to the library; for the two jitter queries the answer
/// is the host's when the library gives none (run wf5: the title's jitter
/// was -0.0 in every frame with the library's dispatch no longer run), and
/// both are logged at first, then at powers of two.
#[xh_guest::guest]
extern "win64" fn ffx_query(context: u64, desc: u64) -> u32 {
    let mut d = [0u8; 40];
    if desc != 0 && crate::null::read_into(desc as *const u8, &mut d) {
        let u64_at = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
        let i32_at = |o: usize| i32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        match u64_at(0) {
            QUERY_PHASE_COUNT => {
                let n = QUERIES.fetch_add(1, Relaxed);
                let (render, wide, out) = (i32_at(16) as u32, i32_at(20) as u32, u64_at(24));
                // (`XH_GPU_UPSCALER=native`: one phase, no jitter: nothing gathers the jittered
                // frames into one picture, so each frame is drawn at the pixels' centres.)
                let host = if super::metalfx::native() {
                    1
                } else {
                    phase_count(render, wide)
                };
                if out != 0 {
                    let _ = crate::null::write_from(out as *mut u8, &host.to_le_bytes());
                }
                if n < 4 || n.is_power_of_two() {
                    tracing::warn!(
                        n,
                        render,
                        display_width = wide,
                        host,
                        "XH_GPU_UPSCALER=metalfx: native ARM64 jitter phase count query"
                    );
                }
                return if out != 0 { 0 } else { 1 };
            }
            QUERY_JITTER => {
                let n = QUERIES.fetch_add(1, Relaxed);
                let (index, phases, out_x, out_y) =
                    (i32_at(16), i32_at(20), u64_at(24), u64_at(32));
                let host = if super::metalfx::native() {
                    (0.0, 0.0)
                } else {
                    jitter_offset(index, phases)
                };
                if out_x != 0 && out_y != 0 {
                    let _ = crate::null::write_from(out_x as *mut u8, &host.0.to_le_bytes());
                    let _ = crate::null::write_from(out_y as *mut u8, &host.1.to_le_bytes());
                }
                if n < 4 || n.is_power_of_two() {
                    tracing::warn!(
                        n,
                        index,
                        phases,
                        ?host,
                        "XH_GPU_UPSCALER=metalfx: native ARM64 jitter offset query"
                    );
                }
                return if out_x != 0 && out_y != 0 { 0 } else { 1 };
            }
            kind => {
                let n = QUERIES.fetch_add(1, Relaxed);
                let own = xenora_host::module::original_export(LOADER, "ffxQuery");
                let rc = if own == 0 {
                    1
                } else {
                    unsafe { xenora_host::cpu::call2(own, context, desc) as u32 }
                };
                if n < 4 || n.is_power_of_two() {
                    tracing::info!(
                        n,
                        rc,
                        kind = format_args!("{kind:#x}"),
                        "XH_GPU_UPSCALER=metalfx: an ffxQuery passed to the library"
                    );
                }
                return rc;
            }
        }
    }
    let own = xenora_host::module::original_export(LOADER, "ffxQuery");
    if own == 0 {
        1
    } else {
        unsafe { xenora_host::cpu::call2(own, context, desc) as u32 }
    }
}

/// The fields of an upscale dispatch the host uses, read from the bytes of
/// the descriptor (432 of them): (command list, what to record).
pub(crate) fn parse(d: &[u8], context_flags: u32) -> Option<(u64, Upscale)> {
    if d.len() < 432 {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_bits(u32_at(o));
    if u64_at(0) != DISPATCH_UPSCALE {
        return None;
    }
    let resource = |i: usize| u64_at(24 + 48 * i) as usize;
    Some((
        u64_at(16),
        Upscale {
            color: resource(0),
            depth: resource(1),
            motion: resource(2),
            exposure: resource(3),
            output: resource(6),
            jitter: [f32_at(360), f32_at(364)],
            motion_scale: [f32_at(368), f32_at(372)],
            render: [u32_at(376), u32_at(380)],
            upscale: [u32_at(384), u32_at(388)],
            frame_time_ms: f32_at(400),
            pre_exposure: f32_at(404),
            reset: d[408] != 0,
            camera_near: f32_at(412),
            camera_far: f32_at(416),
            camera_fov: f32_at(420),
            view_space_to_meters: f32_at(424),
            flags: u32_at(428),
            context_flags,
        },
    ))
}

/// The description sizes the descriptor gives for its seven resources (width, height, format), for the log.
fn described(d: &[u8]) -> Vec<(u32, u32, u32)> {
    let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    (0..7)
        .map(|i| {
            (
                u32_at(24 + 48 * i + 16),
                u32_at(24 + 48 * i + 20),
                u32_at(24 + 48 * i + 12),
            )
        })
        .collect()
}

#[xh_guest::guest]
extern "win64" fn ffx_dispatch(context: u64, desc: u64) -> u32 {
    let mut bytes = [0u8; 432];
    let read = desc != 0 && crate::null::read_into(desc as *const u8, &mut bytes);
    if read && let Some((list, upscale)) = parse(&bytes, CONTEXT_FLAGS.load(Relaxed)) {
        let n = DISPATCHES.fetch_add(1, Relaxed);
        if n == 0 || n.is_power_of_two() {
            tracing::warn!(n, list = format_args!("{list:#x}"), ?upscale, described = ?described(&bytes), "XH_GPU_UPSCALER=metalfx: the title's upscale dispatch, recorded for MetalFX instead of FSR (described: width, height, format of colour, depth, motion, exposure, reactive, transparency, output)");
        }
        if list != 0 {
            crate::list::record_upscale(list as usize as crate::object::This, upscale);
        }
        return 0;
    }
    let own = xenora_host::module::original_export(LOADER, "ffxDispatch");
    if own == 0 {
        return 1;
    }
    // SAFETY: the library's own ffxDispatch with the title's arguments.
    unsafe { xenora_host::cpu::call2(own, context, desc) as u32 }
}

#[xh_guest::guest]
extern "win64" fn ffx_create_context(context: u64, desc: u64, memory: u64) -> u32 {
    // (The upscale context's flags, from its descriptor in the chain.)
    let mut at = desc;
    for _ in 0..8 {
        let mut head = [0u8; 24];
        if at == 0 || !crate::null::read_into(at as *const u8, &mut head) {
            break;
        }
        if u64::from_le_bytes(head[0..8].try_into().unwrap()) == CREATE_UPSCALE {
            let flags = u32::from_le_bytes(head[16..20].try_into().unwrap());
            CONTEXT_FLAGS.store(flags, Relaxed);
            tracing::warn!(
                flags = format_args!("{flags:#x}"),
                "XH_GPU_UPSCALER=metalfx: the title's upscale context (bit 0 HDR, 1 display-size motion, 3 depth inverted, 5 auto exposure)"
            );
            break;
        }
        at = u64::from_le_bytes(head[8..16].try_into().unwrap());
    }
    let own = xenora_host::module::original_export(LOADER, "ffxCreateContext");
    if own == 0 {
        return 1;
    }
    // SAFETY: the library's own ffxCreateContext with the title's arguments.
    unsafe { xenora_host::cpu::call3(own, context, desc, memory) as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_answers_are_fsr_s_halton_sequence() {
        // 1280 to 1920: 8 * 1.5^2 = 18 phases.
        assert_eq!(phase_count(1280, 1920), 18);
        assert_eq!(phase_count(1920, 1920), 8);
        // Index 0 is Halton element 1: 1/2 and 1/3, less a half.
        let (x, y) = jitter_offset(0, 18);
        assert!(x.abs() < 1e-6 && (y - (1.0 / 3.0 - 0.5)).abs() < 1e-6);
        // Element 2: 1/4 and 2/3; the sequence wraps at the phase count.
        let (x, y) = jitter_offset(1, 18);
        assert!((x - -0.25).abs() < 1e-6 && (y - (2.0 / 3.0 - 0.5)).abs() < 1e-6);
        assert_eq!(jitter_offset(18, 18), jitter_offset(0, 18));
    }

    #[test]
    fn an_upscale_descriptor_is_read_at_the_sdk_layout() {
        let mut d = vec![0u8; 432];
        let put64 =
            |d: &mut Vec<u8>, o: usize, v: u64| d[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let put32 =
            |d: &mut Vec<u8>, o: usize, v: u32| d[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put64(&mut d, 0, DISPATCH_UPSCALE);
        put64(&mut d, 16, 0x1111);
        for (i, r) in [0xc0, 0xd0, 0xe0, 0xe8, 0xf0, 0xf8, 0xa0]
            .into_iter()
            .enumerate()
        {
            put64(&mut d, 24 + 48 * i, r);
        }
        put32(&mut d, 360, 0.25f32.to_bits());
        put32(&mut d, 364, (-0.125f32).to_bits());
        put32(&mut d, 368, 1280f32.to_bits());
        put32(&mut d, 372, 720f32.to_bits());
        put32(&mut d, 376, 1280);
        put32(&mut d, 380, 720);
        put32(&mut d, 384, 1920);
        put32(&mut d, 388, 1080);
        put32(&mut d, 400, 16.67f32.to_bits());
        put32(&mut d, 404, 2f32.to_bits());
        d[408] = 1;
        put32(&mut d, 412, f32::MAX.to_bits());
        put32(&mut d, 416, 0.1f32.to_bits());
        put32(&mut d, 420, 1.0471976f32.to_bits());
        put32(&mut d, 424, 1.0f32.to_bits());
        put32(&mut d, 428, 2);
        let (list, u) = parse(&d, 8).unwrap();
        assert_eq!(list, 0x1111);
        assert_eq!(
            (u.color, u.depth, u.motion, u.exposure, u.output),
            (0xc0, 0xd0, 0xe0, 0xe8, 0xa0)
        );
        assert_eq!(
            (u.jitter, u.motion_scale, u.render, u.upscale),
            ([0.25, -0.125], [1280.0, 720.0], [1280, 720], [1920, 1080])
        );
        assert_eq!(
            (
                u.frame_time_ms,
                u.pre_exposure,
                u.reset,
                u.flags,
                u.context_flags
            ),
            (16.67, 2.0, true, 2, 8)
        );
        assert_eq!(
            (
                u.camera_near,
                u.camera_far,
                u.camera_fov,
                u.view_space_to_meters
            ),
            (f32::MAX, 0.1, 1.0471976, 1.0)
        );
        // Another type, or too short: not an upscale.
        put64(&mut d, 0, 0x0001_0002);
        assert!(parse(&d, 0).is_none());
        assert!(parse(&d[..400], 0).is_none());
    }
}
