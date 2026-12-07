//! Interlocked singly linked lists (SLIST_HEADER, x64 layout), lock-free with cmpxchg16b.
//!
//! Header (16 bytes, 16-byte aligned):
//!   qword 0: Depth (bits 0..16) | Sequence (bits 16..64)
//!   qword 1: NextEntry pointer (entries are 16-byte aligned; low 4 bits reserved, kept 0)
//! Each entry's first qword is its `Next` pointer. As on Windows, `Pop` may read the `Next`
//! field of an entry another thread just popped; the sequence number defeats ABA.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::cmpxchg16b;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::Ordering;

use crate::registry::Registry;

const DEPTH_MASK: u64 = 0xFFFF;
const SEQ_ONE: u64 = 1 << 16;
const PTR_MASK: u64 = !0xF;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "cmpxchg16b")]
unsafe fn cas(h: *mut u128, old: u128, new: u128) -> u128 {
    unsafe { cmpxchg16b(h, old, new, Ordering::SeqCst, Ordering::SeqCst) }
}

/// shortcut: one lock for every list header instead of a 128-bit compare-and-swap (arm64
/// has one, CASP, but no stable Rust spelling). Right as long as every access to a header
/// goes through these services, which is how the title uses them; a title that inlined the
/// `lock cmpxchg16b` itself would race with this.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn cas(h: *mut u128, old: u128, new: u128) -> u128 {
    static ALL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _held = ALL.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the caller's pointer to a 16-byte header.
    unsafe {
        let now = h.read_unaligned();
        if now == old {
            h.write_unaligned(new);
        }
        now
    }
}

#[inline]
fn split(v: u128) -> (u64, u64) {
    (v as u64, (v >> 64) as u64)
}

#[inline]
fn join(lo: u64, hi: u64) -> u128 {
    lo as u128 | ((hi as u128) << 64)
}

/// A (possibly torn) snapshot of the header; the subsequent CAS validates it.
unsafe fn load(h: *mut u128) -> u128 {
    unsafe {
        let p = h as *const u64;
        let lo = std::ptr::read_volatile(p);
        let hi = std::ptr::read_volatile(p.add(1));
        join(lo, hi)
    }
}

pub unsafe fn push(h: *mut u128, entry: *mut u64) -> u64 {
    unsafe {
        let mut old = load(h);
        loop {
            let (lo, hi) = split(old);
            std::ptr::write_volatile(entry, hi & PTR_MASK);
            let depth = (lo + 1) & DEPTH_MASK;
            let seq = (lo & !DEPTH_MASK).wrapping_add(SEQ_ONE);
            let new = join(seq | depth, (entry as u64 & PTR_MASK) | (hi & 0xF));
            let seen = cas(h, old, new);
            if seen == old {
                return hi & PTR_MASK;
            }
            old = seen;
        }
    }
}

pub unsafe fn pop(h: *mut u128) -> u64 {
    unsafe {
        let mut old = load(h);
        loop {
            let (lo, hi) = split(old);
            let first = hi & PTR_MASK;
            if first == 0 {
                return 0;
            }
            let next = std::ptr::read_volatile(first as *const u64);
            let depth = lo.wrapping_sub(1) & DEPTH_MASK;
            let seq = (lo & !DEPTH_MASK).wrapping_add(SEQ_ONE);
            let new = join(seq | depth, (next & PTR_MASK) | (hi & 0xF));
            let seen = cas(h, old, new);
            if seen == old {
                return first;
            }
            old = seen;
        }
    }
}

pub unsafe fn flush(h: *mut u128) -> u64 {
    unsafe {
        let mut old = load(h);
        loop {
            let (lo, hi) = split(old);
            let first = hi & PTR_MASK;
            if first == 0 && lo & DEPTH_MASK == 0 {
                return 0;
            }
            let new = join((lo & !DEPTH_MASK).wrapping_add(SEQ_ONE), hi & 0xF);
            let seen = cas(h, old, new);
            if seen == old {
                return first;
            }
            old = seen;
        }
    }
}

guest_fn! {
    fn InitializeSListHead(h: *mut u128) {
        if !h.is_null() {
            unsafe { std::ptr::write_volatile(h as *mut [u64; 2], [0, 0]) };
        }
    }
}
guest_fn! { fn InterlockedPushEntrySList(h: *mut u128, e: *mut u64) -> u64 { unsafe { push(h, e) } } }
guest_fn! { fn InterlockedPopEntrySList(h: *mut u128) -> u64 { unsafe { pop(h) } } }
guest_fn! { fn InterlockedFlushSList(h: *mut u128) -> u64 { unsafe { flush(h) } } }
guest_fn! { fn QueryDepthSList(h: *mut u128) -> u16 { unsafe { std::ptr::read_volatile(h as *const u64) as u16 } } }

guest_fn! {
    /// Pushes the pre-linked chain `first..=last` (count entries) in one step.
    fn InterlockedPushListSListEx(h: *mut u128, first: *mut u64, last: *mut u64, count: u32) -> u64 {
        unsafe {
            let mut old = load(h);
            loop {
                let (lo, hi) = split(old);
                std::ptr::write_volatile(last, hi & PTR_MASK);
                let depth = (lo + count as u64) & DEPTH_MASK;
                let seq = (lo & !DEPTH_MASK).wrapping_add(SEQ_ONE);
                let new = join(seq | depth, (first as u64 & PTR_MASK) | (hi & 0xF));
                let seen = cas(h, old, new);
                if seen == old {
                    return hi & PTR_MASK;
                }
                old = seen;
            }
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        InitializeSListHead,
        InterlockedPushEntrySList,
        InterlockedPopEntrySList,
        InterlockedFlushSList,
        QueryDepthSList,
        InterlockedPushListSListEx,
    );
}
