//! The GPU working-set bound (`XH_GPU_WORKING_SET_PERCENT`, default 80; `0`: none, as
//! before). Three runs (we1, wa12, xa6) ended on "Insufficient Memory" command buffers
//! with the device's allocated size at 13.3-13.4 GB, of which 3.2-3.3 GB were the heap
//! mirrors' pieces: no-copy Metal buffers over title memory, kept while any heap slot
//! points into them, and grown with the heap's records. When the device's allocated size
//! passes the bound (that share of `recommendedMaxWorkingSetSize`), pieces no draw has
//! made current for `XH_GPU_PIECE_IDLE_FRAMES` frames (default 120) are let go, least
//! recently used first, until the excess is gone; their slots read null until a draw
//! reads them again, when they are wrapped again (cheap). Counted, never fatal.
//!
//! This file is the policy alone, without Metal: [`choose`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Pieces let go at the bound, and their bytes, and passes that found an excess.
pub(crate) static RELEASED: AtomicU64 = AtomicU64::new(0);
pub(crate) static RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static OVER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn percent() -> u64 {
    static P: OnceLock<u64> = OnceLock::new();
    *P.get_or_init(|| std::env::var("XH_GPU_WORKING_SET_PERCENT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(35))
}

pub(crate) fn idle_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XH_GPU_PIECE_IDLE_FRAMES").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n >= 8).unwrap_or(60))
}

/// A releasable thing as the policy sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub id: u64,
    pub bytes: u64,
    /// The frame it was last made current for a draw (bound).
    pub frame: u32,
}

/// Which entries to let go to take `excess` bytes off: least recently bound first, only
/// those not bound in the last `idle` frames before `now` (so none a command buffer still
/// in flight can read: they finish within a few frames), until the excess is covered.
pub(crate) fn choose(entries: &[Entry], excess: u64, now: u32, idle: u32) -> Vec<u64> {
    if excess == 0 {
        return Vec::new();
    }
    let mut old: Vec<&Entry> = entries.iter().filter(|e| now.wrapping_sub(e.frame) >= idle && now.wrapping_sub(e.frame) < u32::MAX / 2).collect();
    old.sort_by_key(|e| (e.frame, std::cmp::Reverse(e.bytes)));
    let mut freed = 0;
    let mut out = Vec::new();
    for e in old {
        if freed >= excess {
            break;
        }
        freed += e.bytes;
        out.push(e.id);
    }
    out
}

/// Explicit GPU working-set cap in MiB (`XH_GPU_BUDGET_MB`, 0 = use `XH_GPU_WORKING_SET_PERCENT`).
pub(crate) fn budget_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| std::env::var("XH_GPU_BUDGET_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The excess of `allocated` over the bound of `recommended` (or `XH_GPU_BUDGET_MB`), in bytes (0: none, or off).
pub(crate) fn excess(allocated: u64, recommended: u64) -> u64 {
    let mb = budget_mb();
    if mb > 0 {
        return allocated.saturating_sub(mb << 20);
    }
    let p = percent();
    if p == 0 || recommended == 0 {
        return 0;
    }
    allocated.saturating_sub(recommended / 100 * p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(id: u64, mb: u64, frame: u32) -> Entry {
        Entry { id, bytes: mb << 20, frame }
    }

    #[test]
    fn least_recently_bound_first_until_the_excess_is_covered() {
        let entries = [e(1, 2, 100), e(2, 2, 10), e(3, 4, 50), e(4, 2, 990)];
        // 5 MB over at frame 1000, idle 120: 2 (frame 10) then 3 (frame 50) cover it.
        assert_eq!(choose(&entries, 5 << 20, 1000, 120), vec![2, 3]);
        // Nothing over: nothing.
        assert!(choose(&entries, 0, 1000, 120).is_empty());
    }

    #[test]
    fn never_one_bound_recently() {
        let entries = [e(1, 64, 950), e(2, 64, 999), e(3, 1, 100)];
        // Much over, but only 3 has been idle long enough.
        assert_eq!(choose(&entries, 1 << 30, 1000, 120), vec![3]);
        // A frame from the future (wrapped) is not idle.
        assert!(choose(&[e(5, 1, 1005)], 1, 1000, 120).is_empty());
    }

    #[test]
    fn the_bound_is_a_share_of_the_recommended_working_set() {
        // (Default 35%.)
        let gb = 1u64 << 30;
        assert_eq!(excess(4 * gb, 12 * gb), 0);
        assert_eq!(excess(13 * gb, 12 * gb), 13 * gb - 12 * gb / 100 * 35);
        assert_eq!(excess(13 * gb, 0), 0);
    }
}
