//! Gate G0 of `HANDOFF-BINDING-REDESIGN.md`: where a replay's time goes, and
//! the mode that takes the GPU's work away.
//!
//! `XH_GPU_G0=1` (off by default): the wall time the submitting thread spends
//! inside a replay of lists ([`LISTS`], the same span `lists_ms` counts) is
//! split into buckets that do not overlap: a scope entered inside another
//! stops the outer one's clock until it is left. The buckets therefore add up
//! to the replay's wall time, waits included (those have buckets of their
//! own). Each scope costs two clock reads; that cost is measured once at
//! start-up and said with the line (`scope_cost_ns`), with the number of
//! scopes each bucket had, so a bucket's own overhead can be taken off.
//! Scopes entered on a thread that is not inside a replay count nothing.
//!
//! `XH_GPU_NO_WORK=<frame>` (off by default; `1`: from the first frame): from
//! that frame of the host's count on, every list is still replayed, bound and
//! encoded into real command buffers that are committed, but the GPU is given
//! next to nothing to do: the title's draws go into a scissor of one texel
//! with at most three vertices, one instance or one mesh group (an indirect
//! draw becomes a direct one of three vertices: the encoder call stays, the
//! GPU's count is not read), and its dispatches (translated and hand-written)
//! are bound and not dispatched. The picture is wrong on purpose. What is left to measure is
//! the host's own cost of a frame (`lists_ms` then holds no wait for shader
//! work). Not encoded in this mode: the dispatch call itself (about a
//! microsecond each).
//!
//! `XH_GPU_BIND_TIMERS=1` (off by default since 2026-12-04; on before): the
//! per-call clock reads inside `bind`. Without them `binding_ms` and the `bind_*`
//! laps are not measured (the stats lines say `bind_timers=off`); the replay's
//! totals are measured either way.

#![allow(dead_code)]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! buckets {
    ($($name:ident = $text:literal),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum Index { $($name),*, COUNT }
        $(pub(crate) const $name: u8 = Index::$name as u8;)*
        const NAMES: &[&str] = &[$($text),*];
    };
}

buckets! {
    LISTS = "lists_other",
    BEHIND_DRAIN = "wait_behind_drain",
    FLUSH = "flush",
    PASS_OPEN = "pass_open",
    PASS_END = "pass_end",
    COMPUTE_OPEN = "compute_open",
    DRAW = "draw_other",
    DRAW_PIPELINE = "draw_pipeline",
    DRAW_STATE = "draw_state",
    DRAW_CALL = "draw_call",
    DISPATCH = "dispatch_other",
    DISPATCH_CALL = "dispatch_call",
    BIND = "bind_other",
    BIND_WALK = "bind_walk",
    BIND_VIEW_BATCH = "bind_view_batch_plain",
    BIND_AFTER_BATCH = "bind_after_batch",
    BIND_SAMPLERS = "bind_samplers",
    BIND_PICKS = "bind_picks",
    BIND_HEAP = "bind_heap_other",
    HEAP_SYNC = "heap_sync_other",
    LOOK_AT_KEPT = "heap_look_at_kept",
    DRAIN_WRITTEN = "heap_drain_written",
    BIND_ARGS = "bind_args",
    NAME_RESIDENT = "name_use_resource",
    RESOLVE = "slot_resolve",
    PIECE = "slot_piece",
    UPLOAD = "texture_for_draw",
    T_EQ_BUFFER = "table_eq_buffer",
    T_EQ_TEXTURE = "table_eq_texture",
    T_EQ_NULL = "table_eq_null",
    T_LAZY_UAV = "table_lazy_uav",
    T_MADE_TEXTURE = "table_made_texture",
    T_MADE_TYPED = "table_made_typed",
    T_MADE_PLAIN = "table_made_plain",
    T_MADE_NULL = "table_made_null",
    T_MADE_SAMPLER = "table_made_sampler",
    T_UNDECIDED = "table_slot_other",
    H_EQ_BUFFER = "heap_eq_buffer",
    H_EQ_TEXTURE = "heap_eq_texture",
    H_EQ_NULL = "heap_eq_null",
    H_LAZY_UAV = "heap_lazy_uav",
    H_MADE_TEXTURE = "heap_made_texture",
    H_MADE_TYPED = "heap_made_typed",
    H_MADE_PLAIN = "heap_made_plain",
    H_MADE_NULL = "heap_made_null",
    H_MADE_SAMPLER = "heap_made_sampler",
    H_UNDECIDED = "heap_slot_other",
    LIST_OPS = "list_ops",
    CALL = "call_other",
    CLEAR = "clears",
    CLAMP_AHEAD = "clamp_ahead",
    COPY_MEMORY = "copy_memory",
    COPY_TEXTURE = "copy_texture",
    OP_RESOLVE = "resolve",
    BARRIER = "barrier",
    UPSCALE = "upscale",
    RT = "rt_build_copy",
    RUN_NEW = "run_new",
    FINISH_BEHIND = "finish_behind_other",
    WAIT_BEHIND_MOST = "wait_behind_most",
    CAL_OUT = "calibration_outer",
    CAL_IN = "calibration_inner",
}

/// The slot kinds of [`T_EQ_BUFFER`].., as offsets from the first of a set.
pub(crate) const EQ_BUFFER: u8 = 0;
pub(crate) const EQ_TEXTURE: u8 = 1;
pub(crate) const EQ_NULL: u8 = 2;
pub(crate) const LAZY_UAV: u8 = 3;
pub(crate) const MADE_TEXTURE: u8 = 4;
pub(crate) const MADE_TYPED: u8 = 5;
pub(crate) const MADE_PLAIN: u8 = 6;
pub(crate) const MADE_NULL: u8 = 7;
pub(crate) const MADE_SAMPLER: u8 = 8;
pub(crate) const UNDECIDED: u8 = 9;

/// The bucket of a slot looked at for a table (`from_table`) or by a pass
/// over the heap.
pub(crate) fn slot(from_table: bool, kind: u8) -> u8 {
    (if from_table { T_EQ_BUFFER } else { H_EQ_BUFFER }) + kind
}

const K: usize = Index::COUNT as usize;
const NONE: u8 = u8::MAX;
static TICKS: [AtomicU64; K] = [const { AtomicU64::new(0) }; K];
static N: [AtomicU64; K] = [const { AtomicU64::new(0) }; K];
/// Ticks one scope costs (measured at start-up), times 1000.
static SCOPE_COST_MILLITICKS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The bucket whose clock runs on this thread (`NONE`: not in a replay).
    static CUR: Cell<u8> = const { Cell::new(NONE) };
    /// When it last started to run.
    static LAST: Cell<u64> = const { Cell::new(0) };
    /// What the running scope has had so far, apart from its inner scopes.
    static ACC: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: unprivileged Apple Silicon virtual counter register (same timebase as mach_absolute_time).
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack, preserves_flags)) };
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn mach_absolute_time() -> u64;
        }
        // SAFETY: a libc call without arguments.
        unsafe { mach_absolute_time() }
    }
}

fn timebase_cached() -> (u64, u64) {
    static TB: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *TB.get_or_init(timebase)
}

/// Nanoseconds per tick, as a fraction.
fn timebase() -> (u64, u64) {
    #[repr(C)]
    struct Info {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_timebase_info(info: *mut Info) -> i32;
    }
    let mut info = Info { numer: 1, denom: 1 };
    // SAFETY: the call fills the two numbers.
    unsafe { mach_timebase_info(&mut info) };
    (u64::from(info.numer.max(1)), u64::from(info.denom.max(1)))
}

#[inline]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_G0").is_ok_and(|v| v.trim() == "1");
        if on {
            calibrate();
        }
        on
    })
}

/// What a pair of scope enter and leave costs, measured as the outer scope's
/// share and the inner one's of a loop of empty scopes.
fn calibrate() {
    const ROUNDS: u64 = 200_000;
    let saved = (CUR.get(), LAST.get(), ACC.get());
    CUR.set(CAL_OUT);
    ACC.set(0);
    let started = ticks();
    LAST.set(started);
    for _ in 0..ROUNDS {
        let _scope = enter(CAL_IN);
    }
    let ended = ticks();
    CUR.set(saved.0);
    ACC.set(saved.2);
    LAST.set(if saved.0 == NONE { saved.1 } else { ticks() });
    SCOPE_COST_MILLITICKS.store((ended - started) * 1000 / ROUNDS, Relaxed);
}

/// A running scope: left when dropped.
pub(crate) struct Scope {
    prev: u8,
    prev_acc: u64,
    live: bool,
}

/// Enters `bucket` (nothing when the switch is off, or outside a replay:
/// only [`LISTS`] starts one).
#[inline]
pub(crate) fn scope(bucket: u8) -> Scope {
    if !on() {
        return Scope { prev: NONE, prev_acc: 0, live: false };
    }
    enter(bucket)
}

fn enter(bucket: u8) -> Scope {
    let cur = CUR.get();
    if cur == NONE && bucket != LISTS {
        return Scope { prev: NONE, prev_acc: 0, live: false };
    }
    let now = ticks();
    let prev_acc = if cur == NONE { 0 } else { ACC.get() + now.wrapping_sub(LAST.get()) };
    ACC.set(0);
    LAST.set(now);
    CUR.set(bucket);
    Scope { prev: cur, prev_acc, live: true }
}

impl Scope {
    /// The scope's time goes to `bucket` instead (decided on the way).
    #[inline]
    pub(crate) fn retag(&self, bucket: u8) {
        if self.live {
            CUR.set(bucket);
        }
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if !self.live {
            return;
        }
        let now = ticks();
        let cur = CUR.get() as usize;
        TICKS[cur].fetch_add(ACC.get() + now.wrapping_sub(LAST.get()), Relaxed);
        N[cur].fetch_add(1, Relaxed);
        ACC.set(self.prev_acc);
        LAST.set(now);
        CUR.set(self.prev);
    }
}

/// The line (totals of the run so far: `_us` microseconds, `_n` scopes),
/// said with the periodic counters.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let (numer, denom) = timebase();
    let mut out = format!("frame={} scope_cost_ns={:.1}", super::stats::C.frames.load(Relaxed), SCOPE_COST_MILLITICKS.load(Relaxed) as f64 * numer as f64 / denom as f64 / 1000.0);
    for (i, name) in NAMES.iter().enumerate() {
        if i as u8 == CAL_OUT || i as u8 == CAL_IN {
            continue;
        }
        let ns = TICKS[i].load(Relaxed) as u128 * u128::from(numer) / u128::from(denom);
        out += &format!(" {name}_us={} {name}_n={}", ns / 1000, N[i].load(Relaxed));
    }
    out += &format!(" no_work_draws={} no_work_dispatches={}", NO_WORK_DRAWS.load(Relaxed), NO_WORK_DISPATCHES.load(Relaxed));
    tracing::info!("Metal G0 split (totals of the run so far) {out}");
}

/// Draws scissored to one texel and dispatches left out by [`no_work`].
pub(crate) static NO_WORK_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static NO_WORK_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_NO_WORK=<frame>`: whether the GPU's work is taken away in the frame being replayed.
#[inline]
pub(crate) fn no_work() -> bool {
    static FROM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| {
        let from = std::env::var("XH_GPU_NO_WORK").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| *n != 0);
        if let Some(from) = from {
            tracing::warn!(from, "XH_GPU_NO_WORK: from that frame on draws go into a scissor of one texel and dispatches are bound and not dispatched; the picture is wrong on purpose");
        }
        from
    });
    from.is_some_and(|from| super::stats::C.frames.load(Relaxed) >= u64::from(from))
}

/// `XH_GPU_BIND_TIMERS=1` (sampled 1-in-16 frames via inline ARM64 `cntvct_el0`, <0.2 ms/frame)
/// or `XH_GPU_BIND_TIMERS=all` (every frame via `cntvct_el0`). Off by default.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BindTimerMode {
    Off,
    Sampled16,
    All,
}

#[inline]
fn bind_timer_mode() -> BindTimerMode {
    static MODE: std::sync::OnceLock<BindTimerMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_BIND_TIMERS").ok().as_deref().map(str::trim) {
        Some("1") | Some("sampled") => {
            tracing::info!("XH_GPU_BIND_TIMERS=1: sampled 1-in-16 frames via inline cntvct_el0 (<0.2 ms/frame overhead)");
            BindTimerMode::Sampled16
        }
        Some("all") | Some("full") => {
            tracing::info!("XH_GPU_BIND_TIMERS=all: every frame timed via inline cntvct_el0");
            BindTimerMode::All
        }
        _ => BindTimerMode::Off,
    })
}

#[inline]
pub(crate) fn bind_timers() -> bool {
    bind_timer_mode() != BindTimerMode::Off
}

/// A lightweight counter read for one of the bind's steps: `None` when off or on skipped sample frames.
#[inline]
pub(crate) fn bind_clock() -> Option<u64> {
    match bind_timer_mode() {
        BindTimerMode::Off => None,
        BindTimerMode::Sampled16 => ((super::stats::C.frames.load(Relaxed) & 15) == 0).then(ticks),
        BindTimerMode::All => Some(ticks()),
    }
}

/// Adds the time since [`bind_clock`]'s read to `counter` (nanoseconds; scales by 16x in sampled mode).
#[inline]
pub(crate) fn bind_lap(counter: &AtomicU64, since: Option<u64>) {
    if let Some(start) = since {
        let dt = ticks().wrapping_sub(start);
        let (numer, denom) = timebase_cached();
        let mult = if bind_timer_mode() == BindTimerMode::Sampled16 { 16 } else { 1 };
        let ns = (dt.saturating_mul(numer).saturating_mul(mult)) / denom;
        counter.fetch_add(ns, Relaxed);
    }
}

/// What the stats lines say about the bind's timers: "on (1-in-16 sampled)" / "on (all)",
/// or that their figures are not measured (zeros there are not "free").
pub(crate) fn bind_timers_said() -> &'static str {
    match bind_timer_mode() {
        BindTimerMode::Off => "off: binding_ms and the bind_*_ms figures are NOT measured and read 0 (XH_GPU_BIND_TIMERS=1 enables 1-in-16 sampled timing)",
        BindTimerMode::Sampled16 => "on (1-in-16 sampled via cntvct_el0)",
        BindTimerMode::All => "on (all frames via cntvct_el0)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_scopes_stop_the_outer_clock_and_the_buckets_add_up() {
        // (The statics are the process's: this test uses buckets no other test enters.)
        let spin = |n: u64| {
            let from = ticks();
            while ticks().wrapping_sub(from) < n {}
        };
        let before: Vec<u64> = [LISTS, DRAW, BIND].iter().map(|&b| TICKS[b as usize].load(Relaxed)).collect();
        let started = ticks();
        {
            let _lists = enter(LISTS);
            spin(2_000);
            {
                let _draw = enter(DRAW);
                spin(4_000);
                {
                    let bind = enter(T_UNDECIDED);
                    spin(8_000);
                    bind.retag(BIND);
                }
                spin(1_000);
            }
            spin(2_000);
        }
        let wall = ticks() - started;
        let got: Vec<u64> = [LISTS, DRAW, BIND].iter().zip(&before).map(|(&b, was)| TICKS[b as usize].load(Relaxed) - was).collect();
        assert!(got[0] >= 4_000 && got[0] < 6_000, "{got:?}");
        assert!(got[1] >= 5_000 && got[1] < 7_000, "{got:?}");
        assert!(got[2] >= 8_000 && got[2] < 10_000, "{got:?}");
        assert!(got.iter().sum::<u64>() <= wall && wall - got.iter().sum::<u64>() < 500, "{got:?} {wall}");
        // Outside a replay nothing is entered.
        assert!(!enter(DRAW).live);
    }
}
