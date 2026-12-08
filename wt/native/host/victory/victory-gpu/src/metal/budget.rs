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

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2_metal::MTLDevice;

/// Pieces let go at the bound, and their bytes, and passes that found an excess.
pub(crate) static RELEASED: AtomicU64 = AtomicU64::new(0);
pub(crate) static RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static OVER: AtomicU64 = AtomicU64::new(0);

/// Unified GPU budget (`cardmem`) telemetry counters.
pub(crate) static LOOKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOOKS_OVER: AtomicU64 = AtomicU64::new(0);
pub(crate) static PRESSURE_EVICTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PRESSURE_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Minimum safety margin between the GPU budget and the target (`256 MiB`,
/// matching `larp-amd`'s `cardmem.rs`).
pub(crate) const MARGIN_LEAST: u64 = 256 << 20;
/// Bounds of [`Figures::reserve`] (`256 MiB..=1 GiB`).
pub(crate) const RESERVE_LEAST: u64 = 256 << 20;
pub(crate) const RESERVE_MOST: u64 = 1 << 30;
/// Hold cached GPU memory figures for 50 ms when no frame advances (e.g. during loads).
const HELD: Duration = Duration::from_millis(50);

/// Optional explicit GPU memory budget cap in MiB (`XH_GPU_CARD_BUDGET_MB`,
/// equivalent to `larp run --card-budget`). `0` uses `recommendedMaxWorkingSetSize`.
pub(crate) fn card_budget_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("XH_GPU_CARD_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |mb| mb.saturating_mul(1 << 20))
    })
}

/// Unified GPU memory pressure tier derived from [`Figures`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum Pressure {
    /// Below 85% of [`Figures::target`]: keep 1 spare empty heap per bucket and
    /// use normal idle grace windows.
    Normal = 0,
    /// Between 85% and 100% of [`Figures::target`]: release all empty heaps and
    /// halve idle purge windows.
    High = 1,
    /// At or above [`Figures::target`]: release all empty heaps, quarter idle
    /// purge windows, and proactively evict cold LRU textures.
    Critical = 2,
}

impl Pressure {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::High,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }
}

/// Snapshot of Metal device memory for the current frame (ported from `larp-amd`
/// `cardmem::Figures`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Figures {
    /// Effective budget: `min(system, XH_GPU_CARD_BUDGET_MB)` when capped.
    pub(crate) budget: u64,
    /// `MTLDevice::recommendedMaxWorkingSetSize()`.
    pub(crate) system: u64,
    /// `MTLDevice::currentAllocatedSize()`.
    pub(crate) used: u64,
}

impl Figures {
    /// Build figures from raw device values and an optional cap (`0` = uncapped).
    pub(crate) fn from_raw(system: u64, used: u64, cap: u64) -> Self {
        let budget = if cap == 0 { system } else { system.min(cap) };
        Self {
            budget,
            system,
            used,
        }
    }

    /// What the layer aims to stay under: `budget - max(budget / 16, 256 MiB)`.
    pub(crate) fn target(&self) -> u64 {
        self.budget
            .saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// Free-space reserve kept in texture/buffer heaps when near target:
    /// `clamp(budget / 16, 256 MiB, 1 GiB)`.
    #[allow(dead_code)]
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }

    /// Bytes currently above [`Self::target`] (`0` if under target or budget is `0`).
    pub(crate) fn excess_over_target(&self) -> u64 {
        let t = self.target();
        if t == 0 {
            return 0;
        }
        self.used.saturating_sub(t)
    }

    /// Current GPU memory pressure tier.
    pub(crate) fn pressure(&self) -> Pressure {
        let t = self.target();
        if t == 0 {
            return Pressure::Normal;
        }
        if self.used >= t {
            Pressure::Critical
        } else if self.used >= t / 100 * 85 {
            Pressure::High
        } else {
            Pressure::Normal
        }
    }
}

struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
});
static LAST_PRESSURE: AtomicU8 = AtomicU8::new(0);

/// Sample (or return cached) GPU memory figures for `frame`. Queries the Metal
/// device at most once per frame (or after 50 ms during loading stalls).
pub(crate) fn sample(host: &super::Host, frame: u64) -> Option<Figures> {
    let mut l = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    if l.at
        .is_some_and(|at| l.frame == frame && at.elapsed() < HELD)
    {
        return l.figures;
    }
    let system = host.device.recommendedMaxWorkingSetSize();
    let used = host.device.currentAllocatedSize() as u64;
    let figs = (system != 0).then(|| Figures::from_raw(system, used, card_budget_bytes()));
    l.figures = figs;
    l.frame = frame;
    l.at = Some(Instant::now());
    LOOKS.fetch_add(1, Relaxed);
    let p = figs.map_or(Pressure::Normal, |f| f.pressure());
    let prev = Pressure::from_u8(LAST_PRESSURE.swap(p as u8, Relaxed));
    if prev == Pressure::Critical && p != Pressure::Critical {
        super::pipeline::wake_workers();
    }
    if figs.is_some_and(|f| f.excess_over_target() > 0) {
        LOOKS_OVER.fetch_add(1, Relaxed);
    }
    figs
}

/// Lock-free last observed [`Pressure`] tier for the current frame.
#[allow(dead_code)]
pub(crate) fn current_pressure() -> Pressure {
    Pressure::from_u8(LAST_PRESSURE.load(Relaxed))
}

/// Scales an idle-frame grace window according to GPU memory [`Pressure`]:
/// `Normal` keeps `base`, `High` halves it (min 16), `Critical` quarters it (min 8).
pub(crate) fn scaled_idle_frames(base: u32, pressure: Pressure) -> u32 {
    if base == 0 {
        return 0;
    }
    match pressure {
        Pressure::Normal => base,
        Pressure::High => (base / 2).max(16).min(base),
        Pressure::Critical => (base / 4).max(8).min(base),
    }
}

/// How many empty `MTLHeap`s to keep warm per size bucket (`larp-amd` `heaps.rs`
/// hysteresis): 1 spare under normal pressure to eliminate create/destroy thrashing,
/// 0 spares under `High`/`Critical` pressure to return every MiB to macOS.
pub(crate) fn spare_empty_heaps_per_bucket(pressure: Pressure) -> usize {
    match pressure {
        Pressure::Normal => 1,
        Pressure::High | Pressure::Critical => 0,
    }
}

pub(crate) fn percent() -> u64 {
    static P: OnceLock<u64> = OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("XH_GPU_WORKING_SET_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(35)
    })
}

pub(crate) fn idle_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_PIECE_IDLE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n >= 8)
            .unwrap_or(60)
    })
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
    let mut old: Vec<&Entry> = entries
        .iter()
        .filter(|e| now.wrapping_sub(e.frame) >= idle && now.wrapping_sub(e.frame) < u32::MAX / 2)
        .collect();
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

/// The excess of `allocated` over the bound of `recommended`, in bytes (0: none, or off).
pub(crate) fn excess(allocated: u64, recommended: u64) -> u64 {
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
        Entry {
            id,
            bytes: mb << 20,
            frame,
        }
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

    #[test]
    fn cardmem_figures_target_reserve_and_cap() {
        let gb = 1u64 << 30;
        let mb = 1u64 << 20;
        // 12 GiB system budget, uncapped: target = 12 GiB - 768 MiB = 11.25 GiB.
        let f = Figures::from_raw(12 * gb, 8 * gb, 0);
        assert_eq!(f.budget, 12 * gb);
        assert_eq!(f.target(), 12 * gb - 768 * mb);
        assert_eq!(f.reserve(), 768 * mb);
        assert_eq!(f.excess_over_target(), 0);
        assert_eq!(f.pressure(), Pressure::Normal);

        // Explicit cap lower than system (e.g. 6 GiB cap on 12 GiB Mac).
        let capped = Figures::from_raw(12 * gb, 6 * gb, 6 * gb);
        assert_eq!(capped.budget, 6 * gb);
        assert_eq!(capped.target(), 6 * gb - 384 * mb);
        assert_eq!(capped.excess_over_target(), 384 * mb);
        assert_eq!(capped.pressure(), Pressure::Critical);

        // Small budget (2 GiB): margin floors at MARGIN_LEAST (256 MiB).
        let small = Figures::from_raw(2 * gb, 1600 * mb, 0);
        assert_eq!(small.target(), 2 * gb - 256 * mb);
        assert_eq!(small.reserve(), 256 * mb);
        // 1600 MiB >= 85% of 1792 MiB (1523 MiB) => High pressure.
        assert_eq!(small.pressure(), Pressure::High);

        // Large budget (32 GiB): reserve clamps at RESERVE_MOST (1 GiB).
        let large = Figures::from_raw(32 * gb, 10 * gb, 0);
        assert_eq!(large.reserve(), gb);
    }

    #[test]
    fn pressure_scales_idle_windows_and_spare_heaps() {
        assert_eq!(scaled_idle_frames(60, Pressure::Normal), 60);
        assert_eq!(scaled_idle_frames(60, Pressure::High), 30);
        assert_eq!(scaled_idle_frames(60, Pressure::Critical), 15);
        assert_eq!(scaled_idle_frames(0, Pressure::Critical), 0);

        assert_eq!(spare_empty_heaps_per_bucket(Pressure::Normal), 1);
        assert_eq!(spare_empty_heaps_per_bucket(Pressure::High), 0);
        assert_eq!(spare_empty_heaps_per_bucket(Pressure::Critical), 0);
    }
}
