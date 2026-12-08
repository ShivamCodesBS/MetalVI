//! `XH_GPU_COPY_IN_COMPUTE=1` (off by default): the title's small copies between buffers
//! stay inside the compute pass that is open, as a dispatch of the host's own kernel
//! `xh_copy_bytes`, instead of ending that pass for a blit pass of one copy and opening
//! another compute pass after it (`gpufloor/REPORT.md`: about 45 such pairs a frame at 37 to
//! 43 microseconds each). And the copies that still need a blit pass (no compute pass open,
//! or larger ones) share one blit pass while they come back to back: it is ended when any
//! other pass begins or the command buffer is committed (`Run::end_copy_blit`, called from
//! `commands_raw`, `split` and the run's drop).
//!
//! A child of `exec` (declared there with a path) so that it may use the run's own fields.
//!
//! The kernel copies byte-exactly for any offsets and length: thread `t` writes the
//! destination bytes of the 16-byte chunk `(dst & ~15) + 16 t` that lie in `[dst, dst +
//! len)`, as one 16-byte store where the whole chunk is inside and the source is as aligned,
//! else word by word (a 4-byte store where the word is whole and its source aligned) and
//! byte by byte at the unaligned head and tail. No two threads write one byte.
//!
//! Guards, each falling back to the blit pass for that copy and counted: no compute pass
//! open (or a render pass open), more than [`MOST`] bytes, overlapping ranges (in title
//! memory or in one Metal buffer), the kernel not made. Memory Metal would not wrap in place
//! never reaches here (`copy_memory_on_gpu` sends it to the CPU as before).
//!
//! Order: in a concurrent pass (`XH_GPU_CONCURRENT`) a barrier goes before the copy when
//! writes of the pass are not yet behind one (the source may be one of them), and always
//! after it (the destination is often an indirect dispatch's arguments, read by
//! the next dispatch). A serial pass runs its dispatches one after another. The copy sets
//! its own pipeline and buffers 0 to 2: the pass's memo of what is bound is forgotten
//! (`compute_set`), so the title's next dispatch sets all of its own again.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLLibrary, MTLResourceUsage, MTLSize,
};

use super::super::buffers::View;
use super::super::stats::{C, add};
use super::{Run, SCOPE_ALL, SCOPE_BUFFERS, barrier_scope};

/// The largest copy made in the compute pass: every indirect argument and counter copy.
pub(crate) const MOST: usize = 65536;

/// Copies made by the kernel in the open compute pass.
pub(crate) static COPIES_IN_COMPUTE: AtomicU64 = AtomicU64::new(0);
/// Copies made in a blit pass while the switch is on, and of those, the ones that went into
/// a blit pass left open by the copy before.
pub(crate) static COPIES_IN_BLIT: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLIT_KEPT: AtomicU64 = AtomicU64::new(0);
/// Why a copy went to a blit pass: no compute pass was open, it was longer than [`MOST`],
/// its ranges overlap, the kernel was not made.
pub(crate) static NOT_IN_COMPUTE_PASS: AtomicU64 = AtomicU64::new(0);
pub(crate) static TOO_LONG: AtomicU64 = AtomicU64::new(0);
pub(crate) static OVERLAPPING: AtomicU64 = AtomicU64::new(0);
pub(crate) static NO_KERNEL: AtomicU64 = AtomicU64::new(0);
/// Barriers put before and after copies in concurrent passes.
pub(crate) static BARRIERS_BEFORE: AtomicU64 = AtomicU64::new(0);
pub(crate) static BARRIERS_AFTER: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_COPY_IN_COMPUTE=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_COPY_IN_COMPUTE").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_GPU_COPY_IN_COMPUTE=1: copies between buffers of at most {MOST} bytes run in the open compute pass (xh_copy_bytes); back-to-back blit copies share one blit pass");
        }
        on
    })
}

/// The kernel's source: see the module's comment.
pub(crate) const COPY_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct XhCopy {
    ulong src;
    ulong dst;
    ulong len;
};

kernel void xh_copy_bytes(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]], constant XhCopy &c [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    ulong end = c.dst + c.len;
    ulong base = (c.dst & ~15ul) + 16ul * ulong(id);
    if (base >= end) {
        return;
    }
    ulong delta = c.src - c.dst;
    if (base >= c.dst && base + 16ul <= end && ((base + delta) & 15ul) == 0ul) {
        *(device uint4 *)(dst + base) = *(device const uint4 *)(src + base + delta);
        return;
    }
    for (ulong word = base; word < base + 16ul; word += 4ul) {
        ulong first = max(word, c.dst);
        ulong last = min(word + 4ul, end);
        if (first >= last) {
            continue;
        }
        if (first == word && last == word + 4ul && ((word + delta) & 3ul) == 0ul) {
            *(device uint *)(dst + word) = *(device const uint *)(src + word + delta);
        } else {
            for (ulong b = first; b < last; b++) {
                dst[b] = src[b + delta];
            }
        }
    }
}
"#;

/// The kernel's constants (`XhCopy`): byte offsets in the two buffers bound at offset 0,
/// and the length.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub(crate) src: u64,
    pub(crate) dst: u64,
    pub(crate) len: u64,
}

/// Threads of a copy of `len` bytes to byte `dst`: one per 16-byte chunk of the destination
/// it touches.
pub(crate) fn threads(dst: u64, len: u64) -> u64 {
    if len == 0 {
        0
    } else {
        ((dst & 15) + len).div_ceil(16)
    }
}

pub(crate) struct Kernel(pub(crate) Retained<ProtocolObject<dyn MTLComputePipelineState>>);
// SAFETY: pipeline states are immutable and free-threaded.
unsafe impl Send for Kernel {}
// SAFETY: as above.
unsafe impl Sync for Kernel {}

/// `xh_copy_bytes`'s pipeline state, made from its source by `device`.
pub(crate) fn make_kernel(device: &ProtocolObject<dyn MTLDevice>) -> Result<Kernel, String> {
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(COPY_KERNEL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let function = library
        .newFunctionWithName(&NSString::from_str("xh_copy_bytes"))
        .ok_or("no function xh_copy_bytes")?;
    let state = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| e.localizedDescription().to_string())?;
    Ok(Kernel(state))
}

/// Made once, at the first copy the switch sends here.
fn kernel(device: &ProtocolObject<dyn MTLDevice>) -> Option<&'static Kernel> {
    static STATE: OnceLock<Option<Kernel>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            make_kernel(device)
                .map_err(|e| tracing::error!(error = %e, "XH_GPU_COPY_IN_COMPUTE: the copy kernel does not compile: copies go to blit passes"))
                .ok()
        })
        .as_ref()
}

/// Encodes `params`' copy with `kernel` into `encoder`, `src` and `dst` bound at offset 0.
pub(crate) fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernel: &Kernel,
    src: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
    dst: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
    params: Params,
) {
    encoder.setComputePipelineState(&kernel.0);
    // SAFETY: live buffers bound at their start; the constants are copied by the call.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(src), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(dst), 0, 1);
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&params).cast(),
            size_of::<Params>(),
            2,
        );
    }
    let n = threads(params.dst, params.len) as usize;
    encoder.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: n,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: n.clamp(1, 64),
            height: 1,
            depth: 1,
        },
    );
}

impl Run<'_> {
    /// `XH_GPU_COPY_IN_COMPUTE=1`: the copy of `len` bytes from `from` to `to` as a dispatch
    /// in the open compute pass, which stays open. False where it is not made so (nothing
    /// was encoded; the caller makes it in a blit pass): the switch off, no compute pass
    /// open, too long, overlapping, no kernel.
    pub(super) fn copy_in_compute(
        &mut self,
        from: &View,
        to: &View,
        len: usize,
        overlapping: bool,
    ) -> bool {
        if !on() {
            return false;
        }
        if self.compute.is_none() || self.pass.is_some() {
            NOT_IN_COMPUTE_PASS.fetch_add(1, Relaxed);
            return false;
        }
        if len > MOST {
            TOO_LONG.fetch_add(1, Relaxed);
            return false;
        }
        let same = Retained::as_ptr(&from.buffer.0) == Retained::as_ptr(&to.buffer.0);
        if overlapping || (same && from.offset < to.offset + len && to.offset < from.offset + len) {
            OVERLAPPING.fetch_add(1, Relaxed);
            return false;
        }
        let Some(kernel) = kernel(&self.host.device) else {
            NO_KERNEL.fetch_add(1, Relaxed);
            return false;
        };
        let Some(encoder) = self.compute.clone() else {
            return false;
        };
        // (In a concurrent pass: after the writes before it, which may be the source; of both
        // scopes, as a typed view's writes may lie over the source's memory.)
        if (self.compute_concurrent || super::super::untracked_buffers())
            && self.compute_dirty_scope != 0
        {
            encoder.memoryBarrierWithScope(barrier_scope(self.compute_dirty_scope | SCOPE_BUFFERS));
            add(&C.concurrent_barriers, 1);
            BARRIERS_BEFORE.fetch_add(1, Relaxed);
            self.compute_dirty_scope = 0;
        }
        // (Its pipeline and buffers 0 to 2 replace what the dispatch before left: the next
        // one sets its own again.)
        self.compute_set = Default::default();
        encode(
            &encoder,
            kernel,
            &from.buffer,
            &to.buffer,
            Params {
                src: from.offset as u64,
                dst: to.offset as u64,
                len: len as u64,
            },
        );
        for (buffer, usage) in [
            (&from.buffer, MTLResourceUsage::Read),
            (&to.buffer, MTLResourceUsage::Read | MTLResourceUsage::Write),
        ] {
            if self
                .compute_resident
                .insert(Retained::as_ptr(&buffer.0) as usize)
            {
                encoder.useResource_usage(ProtocolObject::from_ref(&*buffer.0), usage);
            }
        }
        // (And before whatever reads the destination next: an indirect dispatch's arguments
        // as often as not, or a typed view over its memory: both scopes.)
        if self.compute_concurrent || super::super::untracked_buffers() {
            encoder.memoryBarrierWithScope(barrier_scope(SCOPE_ALL));
            add(&C.concurrent_barriers, 1);
            BARRIERS_AFTER.fetch_add(1, Relaxed);
            self.compute_dirty_scope = 0;
        }
        COPIES_IN_COMPUTE.fetch_add(1, Relaxed);
        true
    }

    /// The blit pass for a copy between buffers: as before (a new one, after whatever pass
    /// was open, which the caller ends after its copy), or with the switch on, the one the
    /// copy before left open.
    pub(super) fn copy_blit(
        &mut self,
    ) -> Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>> {
        if !on() {
            let blit = self.blit_encoder("copy between buffers")?;
            self.label(&*blit, "blit");
            return Some(blit);
        }
        COPIES_IN_BLIT.fetch_add(1, Relaxed);
        if let Some(blit) = &self.blit {
            BLIT_KEPT.fetch_add(1, Relaxed);
            return Some(blit.clone());
        }
        let blit = self.blit_encoder("copy between buffers")?;
        self.label(&*blit, "blit");
        self.blit = Some(blit.clone());
        Some(blit)
    }

    /// After a copy into [`Self::copy_blit`]'s pass: ended, unless the switch keeps it open.
    pub(super) fn copy_blit_done(
        &mut self,
        blit: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
    ) {
        if !on() {
            self.end_blit(&blit);
        }
    }

    /// Ends the blit pass copies left open, if there is one: before any other pass begins
    /// and before the command buffer is committed or let go.
    pub(super) fn end_copy_blit(&mut self) {
        if let Some(blit) = self.blit.take() {
            self.end_blit(&blit);
        }
    }
}

/// The stats line (`XH_STATS`), since the last one, while the switch is on.
pub(crate) fn stats_line(frames: u64) {
    if !on() {
        return;
    }
    let all = [
        &COPIES_IN_COMPUTE,
        &COPIES_IN_BLIT,
        &BLIT_KEPT,
        &NOT_IN_COMPUTE_PASS,
        &TOO_LONG,
        &OVERLAPPING,
        &NO_KERNEL,
        &BARRIERS_BEFORE,
        &BARRIERS_AFTER,
    ];
    static LAST: Mutex<[u64; 9]> = Mutex::new([0; 9]);
    let now: [u64; 9] = std::array::from_fn(|i| all[i].load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: [u64; 9] = std::array::from_fn(|i| now[i] - last[i]);
    *last = now;
    tracing::info!(
        frames,
        copies_in_compute = d[0],
        copies_in_blit = d[1],
        of_which_into_an_open_blit_pass = d[2],
        blit_no_compute_pass_open = d[3],
        blit_too_long = d[4],
        blit_overlapping = d[5],
        blit_no_kernel = d[6],
        barriers_before = d[7],
        barriers_after = d[8],
        "XH_GPU_COPY_IN_COMPUTE (since the last line): copies between buffers made in the open compute pass and in blit passes, those that went into a blit pass left open, why the others did not go into the compute pass, and the buffer barriers put around copies in concurrent passes"
    );
}

#[cfg(test)]
mod tests {
    use super::{Params, threads};

    /// What the kernel does, thread by thread, on the CPU: the same arithmetic.
    fn emulate(src: &[u8], dst: &mut [u8], c: Params) {
        let end = c.dst + c.len;
        let delta = c.src.wrapping_sub(c.dst);
        for id in 0..threads(c.dst, c.len) {
            let base = (c.dst & !15) + 16 * id;
            assert!(base < end, "a thread past the end");
            if base >= c.dst && base + 16 <= end && (base.wrapping_add(delta) & 15) == 0 {
                let s = base.wrapping_add(delta) as usize;
                dst[base as usize..base as usize + 16].copy_from_slice(&src[s..s + 16]);
                continue;
            }
            for word in (base..base + 16).step_by(4) {
                let (first, last) = (word.max(c.dst), (word + 4).min(end));
                if first >= last {
                    continue;
                }
                if first == word && last == word + 4 && (word.wrapping_add(delta) & 3) == 0 {
                    let s = word.wrapping_add(delta) as usize;
                    dst[word as usize..word as usize + 4].copy_from_slice(&src[s..s + 4]);
                } else {
                    for b in first..last {
                        dst[b as usize] = src[b.wrapping_add(delta) as usize];
                    }
                }
            }
        }
    }

    fn pattern(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    #[test]
    fn head_body_tail_split_is_byte_exact() {
        for src_off in 0..20u64 {
            for dst_off in 0..20u64 {
                for len in (0..80u64).chain([255, 256, 257, 4095, 4097]) {
                    let src = pattern(8192, 7);
                    let mut dst = pattern(8192, 200);
                    let mut want = dst.clone();
                    want[dst_off as usize..(dst_off + len) as usize]
                        .copy_from_slice(&src[src_off as usize..(src_off + len) as usize]);
                    emulate(
                        &src,
                        &mut dst,
                        Params {
                            src: src_off,
                            dst: dst_off,
                            len,
                        },
                    );
                    assert_eq!(dst, want, "src {src_off} dst {dst_off} len {len}");
                }
            }
        }
        assert_eq!(threads(0, 0), 0);
        assert_eq!(threads(0, 16), 1);
        assert_eq!(threads(15, 2), 2);
        assert_eq!(threads(3, 65536), 4097);
    }

    /// The kernel itself on this Mac's GPU, where there is one: odd ranges copied between two
    /// buffers and between two places of one buffer, compared with the CPU's copy.
    #[test]
    fn the_metal_kernel_copies_odd_ranges() {
        use objc2_metal::{
            MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
            MTLResourceOptions,
        };
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let kernel = super::make_kernel(&device).expect("the copy kernel compiles");
        let queue = device.newCommandQueue().expect("a queue");
        let size = 70_000usize;
        let make = |seed: u8| {
            let bytes = pattern(size, seed);
            // SAFETY: `bytes` holds `size` bytes, copied by the call.
            unsafe {
                device.newBufferWithBytes_length_options(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut _).unwrap(),
                    size,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .expect("a buffer")
        };
        let read = |b: &objc2::runtime::ProtocolObject<dyn MTLBuffer>| -> Vec<u8> {
            // SAFETY: a shared buffer of `size` bytes the GPU is done with.
            unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), size).to_vec() }
        };
        let cases: [(u64, u64, u64, bool); 10] = [
            (0, 0, 12, false),
            (1, 2, 1, false),
            (3, 5, 13, false),
            (16, 32, 4096, false),
            (7, 33, 65536, false),
            (13, 0, 3000, false),
            (0, 9, 65531, false),
            (4, 8, 12, false),
            (100, 5000, 777, true),
            (40_000, 3, 20_001, true),
        ];
        for (src_off, dst_off, len, one) in cases {
            let src = make(1);
            let dst = if one { src.clone() } else { make(99) };
            let mut want = read(&dst);
            let from = read(&src);
            want[dst_off as usize..(dst_off + len) as usize]
                .copy_from_slice(&from[src_off as usize..(src_off + len) as usize]);
            let commands = queue.commandBuffer().expect("a command buffer");
            let encoder = commands.computeCommandEncoder().expect("a compute pass");
            super::encode(
                &encoder,
                &kernel,
                &src,
                &dst,
                Params {
                    src: src_off,
                    dst: dst_off,
                    len,
                },
            );
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            assert_eq!(
                read(&dst),
                want,
                "src {src_off} dst {dst_off} len {len} one buffer {one}"
            );
        }
    }
}
