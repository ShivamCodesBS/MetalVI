//! `XH_GPU_RT=metal`: the title's `CS_RTDistantShadowTraceLeakPlug32_Tiled` (e8c962358d862e3f)
//! as a hand-written Metal kernel. What it was written from is
//! `analysis/decoded/work-rt/e8c96235.md`, a difference against its sister
//! `CS_RTDistantShadowTrace32_Tiled` (`rt_distant_shadow_32`). The kernel is the sister's source
//! compiled with `#define LEAK_PLUG 1` (every difference is under that define in
//! `rt_distant_shadow_32.metal`); the host side is the sister's dispatch with the leak plug's
//! third top level (t357, root table 1 dword 40) bound at buffer 19, and this program's own
//! pipelines, counters, dispatch count and last-call note.
//!
//! The leak plug: before the sister's two traversals, a thread of a tile with bit 29 set (and a
//! pixel whose flags and material allow it) traces one short ray (20 units) from its surface
//! point toward the light on t357, instance mask 0x10, no face culling, opaque triangles only.
//! A hit gives visibility 0 (which the sister's traversals keep unless they hit themselves) and
//! sets bit 13 of the stored word.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::Host;
use super::exec::Run;
use super::record::DrawCall;
use super::rt_distant_shadow_32::{self as sister, Kernels};

pub(super) const HASH: &str = "e8c962358d862e3f";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    "#define LEAK_PLUG 1\n",
    include_str!("rt_distant_shadow_32.metal")
);

/// The sister's counters, then threads that traced the leak plug, leak-plug hits, texels stored
/// with bit 13 (the kernel's `stats` 16-18).
const STATS: usize = sister::STATS + 3;

fn kernels(host: &Host) -> Option<&'static Kernels> {
    static CACHE: OnceLock<Option<Kernels>> = OnceLock::new();
    sister::kernels_of(host, &CACHE, SOURCE, STATS)
}

pub(crate) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// How the title issued its last dispatch of the program (for the `rt-metal` line).
static LAST_CALL: Mutex<String> = Mutex::new(String::new());

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    sister::dispatch_variant(
        run,
        record,
        &sister::Variant {
            kernels,
            leak_plug: true,
            dispatches: &DISPATCHES,
            last_call: &LAST_CALL,
        },
    )
}

/// For the `[xhost] rt-metal` line: the kernel's own counters since the start.
pub(super) fn stats_line() -> String {
    use objc2_metal::MTLBuffer as _;
    let Some(host) = super::host() else {
        return String::new();
    };
    let Some(k) = kernels(host) else {
        return "no kernel".to_owned();
    };
    // SAFETY: the buffer holds STATS words; the GPU may be adding to them (a count read a little early).
    let w: [u32; STATS] = unsafe {
        k.stats
            .contents()
            .as_ptr()
            .cast::<[u32; STATS]>()
            .read_volatile()
    };
    let last = LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    format!(
        "last call {last}; dispatches={} in_view={} sky={} t1_rays={} t1_hits={} t2_rays={} t2_hits={} second_pass_groups={} t3_rays={} t3_hits={} t4_rays={} t4_hits={} non_opaque_by_material={} alpha_tested={} non_opaque_accepted={} history_reset={} history_blended={} lp_rays={} lp_hits={} stored_bit13={}",
        DISPATCHES.load(Ordering::Relaxed),
        w[0],
        w[1],
        w[2],
        w[3],
        w[4],
        w[5],
        w[6],
        w[7],
        w[8],
        w[9],
        w[10],
        w[11],
        w[12],
        w[13],
        w[14],
        w[15],
        w[16],
        w[17],
        w[18]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::buffers::Views;
    use crate::metal::heaps::Use;
    use crate::metal::rt_accel;
    use crate::metal::rt_distant_shadow_32::tests::{
        blas_build, buf, instance, square, tex, tlas_build, words,
    };
    use crate::metal::rt_distant_shadow_32::{Args, Bound, GROUP, encode, encode_leak_plug};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
        MTLPixelFormat, MTLSize,
    };

    /// The kernel is Metal: both depth variants compile and make pipelines on this machine's GPU.
    #[test]
    fn rt_distant_shadow_leak_plug_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(
            sister::compile_source(host, SOURCE, false).is_some(),
            "the kernel (depth as a color texture) does not compile"
        );
        assert!(
            sister::compile_source(host, SOURCE, true).is_some(),
            "the kernel (depth as a depth texture) does not compile"
        );
    }

    /// One square of the leak-plug structure t357, x from -2 to 62 (every pixel's P.x), y from
    /// `y0` to `y1`, at height `z`, in an instance of its own with mask `mask`.
    struct Blocker {
        mask: u32,
        y0: f32,
        y1: f32,
        z: f32,
        opaque: bool,
    }

    /// Group 0's pixels (P.y 0..28) and group 1's (P.y 32..60): see `run_leak`.
    const GROUP0: (f32, f32) = (-2.0, 30.0);
    const GROUP1: (f32, f32) = (30.0, 62.0);

    fn blocker(rows: (f32, f32), z: f32, mask: u32, opaque: bool) -> Blocker {
        Blocker {
            mask,
            y0: rows.0,
            y1: rows.1,
            z,
            opaque,
        }
    }

    /// One 16 x 16 tile, two groups (group 0: pixel rows 0-7, output rows hy 0-3; group 1: pixel
    /// rows 8-15, hy 4-7), every value worked out from the decodes (e8c96235.md, a1b20bc4 parts
    /// 1 and 2), not from the kernel:
    ///
    /// The view, depth, normal and light are the sister's `run_tile`'s: depth 0.5 everywhere
    /// (no sky quad), vs = 2, P = (4x, 4y, 2) for the chosen pixel (x, y), so P.x in 0..60, group
    /// 0's P.y in 0..28, group 1's in 32..60; N ~ (0, 0, 1); L = (0, 0, -1): the leak-plug ray's
    /// direction -L = (0 - 0, 0 - 0, 0 - (-1)) = (0, 0, 1), unit, so its t is a height difference.
    /// Flags t209 = 0 (st7 = 0 != 3), material 0 (!= 5): the leak-plug condition (C.2') is tile
    /// bit 29 alone, and no flip (flipped = 0). b33 dw52 = 0: b8 = 0, bb = 1e-4, h = 5e-5, normal
    /// offset off = 0.0625 h = 3.125e-6. Dither k = (0.25 ((x + y) & 3 + 0.5) + 1) 0.00125 is at
    /// most 0.00234375, pull = k |svs| <= 0.0046875 along O/|O|: the origin's z is in
    /// [2 - 0.0047, 2 + 3.2e-6] and x, y move by less than 0.005 (the squares have 2 to spare).
    /// So a square at height z is met at t in [z - 2.0000032, z - 1.9953]: z 10 -> t ~ 8 (hit),
    /// z 21.5 -> t in [19.4999, 19.505] < 20 (hit), z 22.5 -> t in [20.4999, 20.505] >= 20 (miss).
    ///
    /// Tile word: x 0, y 0, bit 18 (traced) | bit 29 when `bit29`. Traversals 1 and 2 (t355 = t356,
    /// one opaque square of mask 0x80 at x, y 1000..1004, under no pixel) never hit: flg = 0 for
    /// every thread (traced), vis = the leak plug's (no reset, E.2'): 0 on a leak-plug hit, else 1.
    /// b33 dw53 = 1, no flag: v13 = -1, so v14 = 1: history reset, count 0, no history read (N.1);
    /// the scenes keep each group's visibilities equal, so no group takes the second pass (F:
    /// with v13 = -1 the second pass is `any_diff`). Stored (O'): (0 << 8) | lpHit << 13 |
    /// trunc(255 sqrt(vis) + 0.5): vis 0, lpHit 1 -> 0x2000; vis 1, lpHit 0 -> 255 = 0xff.
    fn run_leak(blockers: &[Blocker], bit29: bool) -> (Vec<u32>, Vec<u32>) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernels = kernels(host).expect("the kernel");

        let blas_far = [square(1000.0, 1004.0, 1000.0, 1004.0, 10.0, true, true)];
        // (Wound as the sister's `facing_down`: the face its back-face culling keeps for -z rays,
        // so the back face for this +z ray: a hit also shows the leak plug's culling is off.)
        let blas_lp: Vec<_> = blockers
            .iter()
            .map(|b| [square(-2.0, 62.0, b.y0, b.y1, b.z, true, b.opaque)])
            .collect();
        let mut mem: Vec<Vec<u8>> = (0..blockers.len() + 3).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_far, va_main, va_lp) = (va[0], va[1], va[2]);
        let inst_main = [instance(1, 0x80, 0, va_far)];
        let inst_lp: Vec<[u8; 64]> = blockers
            .iter()
            .zip(&va[3..])
            .enumerate()
            .map(|(i, (b, &v))| instance(10 + i as u32, b.mask, 0, v))
            .collect();
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &blas_build(va_far, &blas_far),
                1
            )
            .is_some()
        );
        for (m, &v) in blas_lp.iter().zip(&va[3..]) {
            assert!(
                rt_accel::encode_build_on(
                    host,
                    &cmd,
                    &mut views,
                    &mut scratch,
                    &blas_build(v, m),
                    1
                )
                .is_some()
            );
        }
        for b in [tlas_build(va_main, &inst_main), tlas_build(va_lp, &inst_lp)] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        let t_main = rt_accel::get_tlas(va_main).unwrap();
        let t357 = rt_accel::get_tlas(va_lp).unwrap();
        let meta = t_main.instance_meta.clone().unwrap();

        let f = |x: f32| x.to_bits();
        let t364 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |_, _| {
            0.5f32.to_le_bytes().to_vec()
        });
        let t205 = tex(host, MTLPixelFormat::RGBA8Unorm, 16, 16, 4, |_, _| {
            vec![0, 0x00, 0x08, 0x80]
        });
        let t209 = tex(host, MTLPixelFormat::RG8Uint, 16, 16, 2, |_, _| vec![0, 0]);
        let t204 = tex(host, MTLPixelFormat::RGBA8Unorm, 16, 16, 4, |_, _| {
            vec![0, 0, 0, 0]
        });
        let t363 = tex(host, MTLPixelFormat::RG16Float, 16, 16, 4, |_, _| {
            vec![0, 0, 0, 0]
        });
        let t365 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |_, _| {
            2.0f32.to_le_bytes().to_vec()
        });
        let t366 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            (3u32 << 8 | 128).to_le_bytes().to_vec()
        });
        // (The output starts as 7: a texel the kernel does not write keeps it.)
        let u44 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            7u32.to_le_bytes().to_vec()
        });

        let t16 = buf(
            host,
            288,
            &[
                (0x04, f(1.0)),
                (0x08, f(1.0)),
                (0x0c, f(0.0)),
                (0x10, f(16.0)),
                (0x18, f(15.0)),
                (0x20, f(-16.0)),
                (0x24, f(15.0)),
                (0x30, f(1.0)),
                (0x44, f(16.0)),
                (0x48, f(16.0)),
                (0x4c, f(0.0625)),
                (0x50, f(0.0625)),
            ],
        );
        let b32 = buf(host, 16, &[(0, 0)]);
        let t362 = buf(host, 16, &[(0, 0)]);
        let u31 = buf(host, 16, &[(0, 1 << 18 | u32::from(bit29) << 29)]);
        let b33 = buf(
            host,
            256,
            &[
                (0x00, f(16.0)),
                (0x08, f(15.0)),
                (0x14, f(-16.0)),
                (0x18, f(15.0)),
                (0x28, f(1.0)),
                (0xd0, f(0.0)),
                (0xd4, 1),
                (0xdc, 0),
                (0xe4, 0),
            ],
        );
        let t13 = buf(host, 2048, &[(0x5f0, 0), (0x710, 0xdead)]);
        let t347 = buf(host, 68, &[]);
        let t340 = buf(host, 116, &[]);
        let t351 = buf(host, 32, &[]);
        let b17 = buf(host, 512, &[(0x100, f(0.0)), (0x104, f(100.0))]);
        let t10 = buf(host, 340, &[]);
        let b18 = buf(host, 48, &[(0x08, f(0.0)), (0x18, f(0.0)), (0x28, f(-1.0))]);
        // No candidate reaches the alpha test (t355 / t356 hold only an opaque square): an empty heap.
        let heap = buf(host, 48, &[]).0;

        let args = Args {
            b16: 288,
            b32: 16,
            b362: 16,
            b31: 16,
            f31: 0,
            b33: 256,
            b13: 2048,
            b347: 68,
            n340: 1,
            b351: 32,
            b17: 512,
            b10: 340,
            n355: 1,
            n356: 1,
            nheap: 0,
            stencil_in_x: 0,
            b18: 48,
            pad: [0; 3],
        };
        let bound = Bound {
            tlases: [&t_main, &t_main],
            metas: [&meta, &meta],
            buffers: [
                &t16, &b32, &t362, &u31, &b33, &t13, &t347, &t340, &t351, &b17, &t10, &b18,
            ],
            heap: &heap,
            textures: [&t364, &t205, &t209, &t204, &t363, &t365, &t366, &u44],
            args,
        };
        // SAFETY: the counters' buffer holds STATS words.
        let before: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let encoder = cmd.computeCommandEncoder().unwrap();
        encode(&encoder, kernels, &bound);
        encode_leak_plug(&encoder, &t357);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: GROUP[0] as usize,
                height: GROUP[1] as usize,
                depth: 1,
            },
        );
        encoder.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        // SAFETY: as above.
        let after: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let counted: Vec<u32> = (0..STATS).map(|i| after[i] - before[i]).collect();
        for &v in &va {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_far, blas_lp, inst_main, inst_lp, mem));
        (words(&u44, 8, 8), counted)
    }

    /// Every texel of group 0 (hy 0-3) must be `g0`, of group 1 (hy 4-7) `g1`.
    fn check(texels: &[u32], g0: u32, g1: u32) -> Vec<String> {
        let mut failures = Vec::new();
        for hy in 0..8 {
            for hx in 0..8 {
                let w = if hy < 4 { g0 } else { g1 };
                if texels[hy * 8 + hx] != w {
                    failures.push(format!(
                        "u44 ({hx}, {hy}) = {:#x}, want {w:#x}",
                        texels[hy * 8 + hx]
                    ));
                }
            }
        }
        failures
    }

    /// The counters of `run_leak`'s scenes, `lp` threads tracing the leak plug and `hits` of them
    /// hitting: 64 threads in view, no sky; traversal 1: 64 rays, no hit; traversal 2: 64 rays (no
    /// hit in 1), no hit; no second pass, nothing non-opaque met by traversals 1-4; 64 resets
    /// (v14 = 1), none blended; then lp, hits, and hits texels stored with bit 13.
    fn counts(lp: u32, hits: u32) -> Vec<u32> {
        vec![
            64, 0, 64, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, lp, hits, hits,
        ]
    }

    /// An opaque blocker of mask 0x10 in t357 within 20 units toward the light shadows the pixel
    /// (vis 0, bit 13: 0x2000) although traversals 1 and 2 find nothing: group 0 at z 10 (t ~ 8);
    /// group 1's blocker at z 22.5 (t >= 20.4999) is beyond the leak plug's reach: 0xff.
    #[test]
    fn rt_distant_shadow_leak_plug_blocker_within_20_shadows_beyond_does_not() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_leak(
            &[
                blocker(GROUP0, 10.0, 0x10, true),
                blocker(GROUP1, 22.5, 0x10, true),
            ],
            true,
        );
        let mut failures = check(&texels, 0x2000, 0xff);
        if counted != counts(64, 32) {
            failures.push(format!("counters {counted:?}, want {:?}", counts(64, 32)));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// The bound is near 20: group 0's blocker at z 21.5 (t <= 19.505 < 20) still shadows (0x2000),
    /// group 1's at z 22.5 (t >= 20.4999) does not (0xff).
    #[test]
    fn rt_distant_shadow_leak_plug_tmax_is_20() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_leak(
            &[
                blocker(GROUP0, 21.5, 0x10, true),
                blocker(GROUP1, 22.5, 0x10, true),
            ],
            true,
        );
        let mut failures = check(&texels, 0x2000, 0xff);
        if counted != counts(64, 32) {
            failures.push(format!("counters {counted:?}, want {:?}", counts(64, 32)));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Group 0's blocker is in an instance of mask 0xef (every bit but 0x10): the leak plug does
    /// not see it, the pixel stays lit with bit 13 clear (0xff). Group 1's blocker, the same at
    /// the same height with mask 0x10, shadows (0x2000): the ray reaches z 10 in this run.
    #[test]
    fn rt_distant_shadow_leak_plug_mask_without_0x10_does_not_block() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_leak(
            &[
                blocker(GROUP0, 10.0, 0xef, true),
                blocker(GROUP1, 10.0, 0x10, true),
            ],
            true,
        );
        let mut failures = check(&texels, 0xff, 0x2000);
        if counted != counts(64, 32) {
            failures.push(format!("counters {counted:?}, want {:?}", counts(64, 32)));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Tile bit 29 clear: no thread traces the leak plug (C.2'), the blocker that shadows group 0
    /// with the bit set is not looked at: every texel lit, bit 13 clear (0xff), no leak-plug ray.
    #[test]
    fn rt_distant_shadow_leak_plug_tile_bit_29_clear_traces_nothing() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_leak(
            &[
                blocker(GROUP0, 10.0, 0x10, true),
                blocker(GROUP1, 10.0, 0x10, true),
            ],
            false,
        );
        let mut failures = check(&texels, 0xff, 0xff);
        if counted != counts(0, 0) {
            failures.push(format!("counters {counted:?}, want {:?}", counts(0, 0)));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// A non-opaque blocker (geometry not flagged opaque, instance flags 0) of mask 0x10 in t357
    /// does not stop the leak-plug ray (LP.2.5: non-opaque triangles are never tested): group 0
    /// lit, bit 13 clear (0xff). Group 1's opaque twin at the same height shadows (0x2000).
    #[test]
    fn rt_distant_shadow_leak_plug_non_opaque_does_not_block() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_leak(
            &[
                blocker(GROUP0, 10.0, 0x10, false),
                blocker(GROUP1, 10.0, 0x10, true),
            ],
            true,
        );
        let mut failures = check(&texels, 0xff, 0x2000);
        if counted != counts(64, 32) {
            failures.push(format!("counters {counted:?}, want {:?}", counts(64, 32)));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
