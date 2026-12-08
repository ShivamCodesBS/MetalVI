//! `XH_GPU_RT=metal`: the title's `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled`
//! (afeea48bbb9913ad) as a hand-written Metal kernel. What it was written from is
//! `analysis/decoded/work-rt/afeea48b.md`, which describes it against its sisters
//! `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled` (`rt_distant_shadow_upsample`, 17829ac7)
//! and `CS_RTDistantShadowTraceLeakPlug32_Tiled` (`rt_distant_shadow_leak_plug`, e8c96235). The
//! kernel is the upsample sister's source compiled with `#define LEAK_PLUG 1` (every difference is
//! under that define in `rt_distant_shadow_upsample.metal`); the host side is the upsample
//! sister's dispatch with the leak plug's third top level (t357, root table 1 dword 40) bound at
//! buffer 19, and this program's own pipelines, counters, dispatch count and last-call note.
//!
//! The differences: before traversals B and C (the sister's two), a thread of a tile with bit 29
//! (and a pixel whose flags and material allow it) traces one short ray (20 units) from its
//! surface point toward the light on t357, instance mask 0x10, no face culling, opaque triangles
//! only; a hit gives visibility 0, which B and C keep unless they hit themselves. Untraced
//! threads' flg = !(tile bit 29). The history cap of a tile with bit 29 is at most 1 (0 when b33
//! dword 57 bit 1). Bit 13 of the four stored words = the thread's leak-plug hit.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::Host;
use super::exec::Run;
use super::record::DrawCall;
use super::rt_distant_shadow_upsample::{self as sister, Kernels};

pub(super) const HASH: &str = "afeea48bbb9913ad";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    "#define LEAK_PLUG 1\n",
    include_str!("rt_distant_shadow_upsample.metal")
);

/// The upsample sister's counters, then threads that traced the leak plug, leak-plug hits, texels
/// stored with bit 13 (the kernel's `stats` 16-18).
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
        "last call {last}; dispatches={} with_tile={} in_view={} t1_rays={} t1_hits={} t2_rays={} t2_hits={} non_opaque_by_material={} alpha_tested={} non_opaque_accepted={} history_reset={} texels_stored={} texels_blended={} texels_history_copied={} texels_filled_from_neighbour={} texels_filled_own={} texels_history_unusable={} lp_rays={} lp_hits={} stored_bit13={}",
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
    use crate::metal::rt_distant_shadow_32::encode_leak_plug;
    use crate::metal::rt_distant_shadow_upsample::tests::{
        blas_build, buf, instance, square, tex, tlas_build, words,
    };
    use crate::metal::rt_distant_shadow_upsample::{Args, Bound, GROUP, encode};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
        MTLPixelFormat, MTLSize,
    };

    /// The kernel is Metal: both depth variants compile and make pipelines on this machine's GPU.
    #[test]
    fn rt_distant_shadow_leak_plug_upsample_kernel_compiles() {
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

    /// The scene's raw depth, constant over each half-resolution texel (hx, hy) (so no pixel
    /// switch in B and no reference-pixel switch in T.2). vs = t16 dw2 / ((dw3 + 1) - d) =
    /// 1 / (1 - d): 0.5 -> 2 (exactly), 0.75 -> 4 (exactly). Lane 0's block (texels 0..1, 0..1)
    /// and texel (3, 0) of lane 1's block: 0.5; everything else 0.75.
    fn depth(x: usize, y: usize) -> f32 {
        match (x / 2, y / 2) {
            (0..=1, 0..=1) | (3, 0) => 0.5,
            _ => 0.75,
        }
    }

    /// One 16 x 16 tile, ONE group of 32 threads; every value worked out from afeea48b.md (and
    /// 17829ac7.md for the shared tail), not from the kernel:
    ///
    /// A: tile list k = 0 holds base 0, count 1: lanes 0-15 (entry 0) run, lanes 16-31 (entry 1)
    /// leave at 0x98 and write nothing. Lane i's block origin (bx, by) = (4 (i & 1) + 8 ((i >> 3)
    /// & 1), 4 ((i >> 1) & 1) + 8 ((i >> 2) & 1)); quad 0 = lanes 0 (0,0), 1 (4,0), 2 (0,4),
    /// 3 (4,4). b33 dw55 = 0: traced pixel = block origin, traced texel (s80, s79) = (0, 0) of
    /// each block, i.e. the half-res texels with hx and hy even.
    /// Tile word: x 0, y 0, bit 18 (B and C trace every thread) | bit 29 when `bit29`. thr0 (B):
    /// (tflg & 0x2004) = 0x2004 or 0x0004, never 0x2000: 0.025 in both scenes.
    /// View (t16) as the upsample sister's test: W = H = 16, the view ray at pixel (x, y) is
    /// (2x, 2y, 1), P = vs (2x, 2y, 1): lane 0 (0, 0, 2) (vs 2), lane 1 (32, 0, 4), lane 2
    /// (0, 32, 4), lane 3 (32, 32, 4), lanes 4-15 have P.x or P.y >= 64 (vs 4).
    /// C.2: t209 = 0 (st7 = 0 != 3, st3 = 0), material 0 (!= 5): no flip, flipped = 0, and the
    /// leak-plug condition is tile bit 29 alone. b33 dw52 = 0: b8 = 0, bb = 1e-4.
    /// Traversal A: L = (0, 0, -1), direction -L = (0 - 0, 0 - 0, 0 - (-1)) = (0, 0, 1), unit:
    /// t is a height difference. off = 0.03125 bb = 3.125e-6 along N ~ (2.4e-4, 2.4e-4, 1);
    /// j = ((x + y) & 3) + 0.5 = 0.5 (x, y multiples of 4), k = fma(0.5, 3.125e-4, 1.25e-3) =
    /// 1.40625e-3, pull = avs k <= 0.0057 along Q / |Q|: lane 0's origin is (~0, ~0, 1.9972..2),
    /// the others' x, y move by < 0.006. t357 holds one opaque square x, y -2..2 at z 10 in an
    /// instance of mask 0x10: lane 0 meets it at t ~ 8 in [0, 20) (hit); every other lane's ray
    /// starts at x >= 32 or y >= 32 and passes beside it. With bit 29: 16 leak-plug rays, 1 hit
    /// (lane 0: vis 0, hitA 1); the 15 others vis 1, hitA 0. Without: no ray, all vis 1.
    /// B, C: t355 = t356 = one opaque square (mask 0x80) at x, y 1000..1004: no hit anywhere, so
    /// flg = 0 (E.3) and vis keeps A's value (E.5: no reset).
    /// H: b33 dw53 = 0, b17 dw64 = 0, dw65 = 100: sf = avs / 100 (0.02 or 0.04), cap =
    /// trunc(12 sf + 4) = trunc(4.24) or trunc(4.48) = 4; with tile bit 29: min(1, 4) = 1, or
    /// min(0, 4) = 0 when b33 dw57 bit 1 (`dw57` = 2); without bit 29 dw57 is not read: 4.
    /// T.1: N ~ (2.4e-4, 2.4e-4, 1), dn ~ 1.00..1.01, g2 < 2e-4: thrD = fma(g2, 0.035 - 0.025,
    /// 0.025) ~ 0.025; tol = fma(5, g2, 1) ~ 1; st7 = 0 everywhere: anySt3 false.
    /// History (T.2): no motion; previous view rows (b33 dw0-10) = the current ones, no camera
    /// delta, t10 dw68-70 = 0, t365 = vs of the pixel: every distance ~ 0 < lim. The texel's own
    /// reference pixel (qx, qy) is even, so the half-res gather sits exactly on texel (qx/2, qy/2)
    /// (weight ww = 1, the others 0): `history` = t366 = (9 << 8) | 128 everywhere (valid: n = 9,
    /// hv = (128 * 0.003921569)^2 = 0.25196466) or 0 everywhere (count 0: sum 0, unusable).
    /// Store: (min(15, trunc(cnt + 0.5)) << 8) | hitA << 13 | trunc(255 sqrt(vis) + 0.5).
    fn run(bit29: bool, history: bool, dw57: u32) -> (Vec<u32>, Vec<u32>) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernels = kernels(host).expect("the kernel");

        let blas_far = [square(1000.0, 1004.0, 1000.0, 1004.0, 50.0)];
        let blas_lp = [square(-2.0, 2.0, -2.0, 2.0, 10.0)];
        let mut mem: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_far, va_lpb, va_main, va_lp) = (va[0], va[1], va[2], va[3]);
        let inst_main = [instance(1, 0x80, 0, va_far)];
        let inst_lp = [instance(10, 0x10, 0, va_lpb)];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_far, &blas_far),
            blas_build(va_lpb, &blas_lp),
            tlas_build(va_main, &inst_main),
            tlas_build(va_lp, &inst_lp),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        let t_main = rt_accel::get_tlas(va_main).unwrap();
        let t357 = rt_accel::get_tlas(va_lp).unwrap();
        let meta = t_main.instance_meta.clone().unwrap();

        let f = |x: f32| x.to_bits();
        let t364 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |x, y| {
            depth(x, y).to_le_bytes().to_vec()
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
        let t365 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |x, y| {
            (1.0f32 / (1.0 - depth(x, y))).to_le_bytes().to_vec()
        });
        let word = if history { 9u32 << 8 | 128 } else { 0 };
        let t366 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            word.to_le_bytes().to_vec()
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
        let t362 = buf(host, 16, &[(0, 0), (4, 1)]);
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
                (0xd4, 0),
                (0xdc, 0),
                (0xe4, dw57),
            ],
        );
        let t13 = buf(host, 2048, &[(0x5f0, 0), (0x710, 0xdead)]);
        let t347 = buf(host, 68, &[]);
        let t340 = buf(host, 116, &[]);
        let t351 = buf(host, 32, &[]);
        let b17 = buf(host, 512, &[(0x100, f(0.0)), (0x104, f(100.0))]);
        let t10 = buf(host, 340, &[]);
        let b18 = buf(host, 48, &[(0x08, f(0.0)), (0x18, f(0.0)), (0x28, f(-1.0))]);
        // No candidate reaches the alpha test (only opaque squares): an empty heap.
        let heap = buf(host, 48, &[]).0;
        // The test's own counters (tests may run side by side).
        let (stats, _) = buf(host, STATS * 4, &[]);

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
        let encoder = cmd.computeCommandEncoder().unwrap();
        encode(&encoder, kernels, &stats, &bound);
        encode_leak_plug(&encoder, &t357);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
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
        // SAFETY: the counters' buffer holds STATS words.
        let counted: [u32; STATS] = unsafe {
            stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        for &v in &va {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_far, blas_lp, inst_main, inst_lp, mem));
        (words(&u44, 8, 8), counted.to_vec())
    }

    fn check(
        texels: &[u32],
        counted: &[u32],
        want: impl Fn(usize, usize) -> u32,
        want_counts: [u32; STATS],
    ) -> Vec<String> {
        let mut failures = Vec::new();
        for hy in 0..8 {
            for hx in 0..8 {
                let w = want(hx, hy);
                if texels[hy * 8 + hx] != w {
                    failures.push(format!(
                        "u44 ({hx}, {hy}) = {:#x}, want {w:#x}",
                        texels[hy * 8 + hx]
                    ));
                }
            }
        }
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        for line in &failures {
            println!("rt_distant_shadow_leak_plug_upsample: {line}");
        }
        failures
    }

    /// No history (t366 = 0: every texel's history unusable), b33 dw57 = 0.
    ///
    /// Tile bit 29 set. Lane 0 (vis 0, hitA 1, cap 1), all four texels (0..1, 0..1):
    ///   traced (0, 0): history unusable, blend: outV = vis = 0, count = flg ? 0 : 1 = 1:
    ///     (1 << 8) | 0x2000 | 0 = 0x2100;
    ///   (1, 0), (0, 1), (1, 1): unusable, not blended, cap 1 != 0: the fill, svsR 2: own
    ///     eO = 1 - 2/2 = 0 first (X lane 1, D lane 3, Y lane 2: svs 4, e = 0.5, not < 0): own
    ///     vis 0, m = 0 < thrD: count 1: 0x2100.
    /// Lane 1 (vis 1, hitA 0: its leak-plug ray missed), texel (3, 0): svsR 2: eO = 1 - 2/4 =
    ///   0.5, eX (lane 0, svs 2) = 0 < 0.5: lane 0's vis 0; eD (lane 2), eY (lane 3) 0.5: not
    ///   < 0. m = 0 < thrD: count 1. Bit 13 is lane 1's own (0): (1 << 8) | 0 = 0x100.
    /// Every other texel: own vis 1 (traced texels blend to vis, the others fill from their own
    ///   thread, e = 0), count 1: 0x1ff.
    /// Counters: 16 with a tile, 16 in view, 16 B rays, 0 hits, 16 C rays, 0 hits, nothing
    /// non-opaque, no cap 0, 64 stored, none blended or copied, 1 filled from a neighbour, 47
    /// (48 untraced texels - 1) filled from their own thread, 64 unusable; 16 leak-plug rays, 1
    /// hit, 4 texels with bit 13.
    ///
    /// Tile bit 29 clear: no leak-plug ray, lane 0 vis 1, cap 4: texel (3, 0) takes lane 0's vis
    /// 1: every texel 0x1ff, bit 13 clear; counters the same but 0 leak-plug rays, hits, bit 13.
    #[test]
    fn rt_distant_shadow_leak_plug_upsample_blocker_shadows_traced_texel_and_fill() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run(true, false, 0);
        let mut failures = check(
            &texels,
            &counted,
            |hx, hy| match (hx, hy) {
                (0..=1, 0..=1) => 0x2100,
                (3, 0) => 0x100,
                _ => 0x1ff,
            },
            [
                16, 16, 16, 0, 16, 0, 0, 0, 0, 0, 64, 0, 0, 1, 47, 64, 16, 1, 4,
            ],
        );
        let (texels, counted) = run(false, false, 0);
        failures.extend(check(
            &texels,
            &counted,
            |_, _| 0x1ff,
            [
                16, 16, 16, 0, 16, 0, 0, 0, 0, 0, 64, 0, 0, 1, 47, 64, 0, 0, 0,
            ],
        ));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// History valid everywhere (n = 9, hv = 0.25196466, sqrt(hv) = 0.50196, 255 * 0.50196 + 0.5
    /// = 128.50 -> byte 128). Traced texels (hx, hy even) blend: c = min(n + 1, cap) = min(10,
    /// cap), outV = fma(1 / max(1, c), vis - hv, hv); the others copy the history: outV = hv,
    /// count n = 9 (no + 1, no cap): (9 << 8) | 128 = 0x980, with bit 13 in lane 0's: 0x2980.
    ///
    /// Bit 29, dw57 = 0: cap = min(1, 4) = 1: c = 1, outV = (vis - hv) + hv: lane 0 (vis 0):
    ///   -hv + hv = 0 exactly: (1 << 8) | 0x2000 = 0x2100; vis 1: 1 within an ulp, 255 * ~1 + 0.5
    ///   = ~255.5 -> 255: (1 << 8) | 255 = 0x1ff.
    /// Bit 29, dw57 = 2 (bit 1): cap = min(0, 4) = 0: c = min(10, 0) = 0, outV as with c = 1
    ///   (1 / max(1, 0) = 1), count 0: lane 0 0x2000, the other traced texels 0x0ff; the copies
    ///   unchanged; all 16 threads count as cap 0.
    /// Bit 29 clear, dw57 = 2: no clamp, cap 4 (dw57 is not read): c = 4, outV = hv + (1 - hv)/4 =
    ///   0.4389735, sqrt 0.662551, 255 * 0.662551 + 0.5 = 169.45 -> 169: (4 << 8) | 169 = 0x4a9;
    ///   no bit 13 anywhere.
    /// Counters: 16 B and C rays, no hit, 64 stored, 16 blended, 48 copied, no fill, none
    /// unusable; cap 0: 0 / 16 / 0; leak-plug rays, hits, bit-13 texels: 16, 1, 4 / 16, 1, 4 / 0.
    #[test]
    fn rt_distant_shadow_leak_plug_upsample_history_cap_of_leak_plug_tiles() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let lane0 = |hx: usize, hy: usize| hx < 2 && hy < 2;
        let traced = |hx: usize, hy: usize| hx % 2 == 0 && hy % 2 == 0;
        let copied = |hx: usize, hy: usize| if lane0(hx, hy) { 0x2980 } else { 0x980 };
        let (texels, counted) = run(true, true, 0);
        let mut failures = check(
            &texels,
            &counted,
            |hx, hy| match (traced(hx, hy), lane0(hx, hy)) {
                (true, true) => 0x2100,
                (true, false) => 0x1ff,
                _ => copied(hx, hy),
            },
            [
                16, 16, 16, 0, 16, 0, 0, 0, 0, 0, 64, 16, 48, 0, 0, 0, 16, 1, 4,
            ],
        );
        let (texels, counted) = run(true, true, 2);
        failures.extend(check(
            &texels,
            &counted,
            |hx, hy| match (traced(hx, hy), lane0(hx, hy)) {
                (true, true) => 0x2000,
                (true, false) => 0x0ff,
                _ => copied(hx, hy),
            },
            [
                16, 16, 16, 0, 16, 0, 0, 0, 0, 16, 64, 16, 48, 0, 0, 0, 16, 1, 4,
            ],
        ));
        let (texels, counted) = run(false, true, 2);
        failures.extend(check(
            &texels,
            &counted,
            |hx, hy| if traced(hx, hy) { 0x4a9 } else { 0x980 },
            [
                16, 16, 16, 0, 16, 0, 0, 0, 0, 0, 64, 16, 48, 0, 0, 0, 0, 0, 0,
            ],
        ));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
