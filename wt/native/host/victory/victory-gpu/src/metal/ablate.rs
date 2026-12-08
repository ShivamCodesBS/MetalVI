//! In-situ ablation (`XH_GPU_ABLATE`, with `XH_GPU_PASS_TIMES=1`; off by
//! default): in some world frames a family of programs is left out, and the
//! GPU time the frame loses is read from the pass samples.
//!
//! `XH_GPU_ABLATE="<class>;<class>;..."`, each class
//! `<label>=<mode>:<pattern>,<pattern>,...`; `mode` is `skip` or `scissor`.
//! A pattern names a program: its name without the trailing `_xxxxxxxx`
//! (eight hex digits) of the title's debug name, exactly, or as a prefix when
//! the pattern ends in `*`, or its 16-hex-digit hash. A compute program that a
//! hand-written tracer runs for (`rt_tracers`) is named by the tracer's name
//! too (`TraceShadowRaysCheckerboard`), as `gpu-passes.txt` prints it.
//!
//! World frames only (`stats::world()`): with K classes and
//! `XH_GPU_ABLATE_GAP=<g>` (default 1) the cycle is K*(g+1) world frames;
//! class k's frame is position (k-1)*(g+1)+g, every other position a control
//! frame (class 0); g = 1 is position 2k-1. In class k's frame, `skip`: a call whose program (any stage of
//! its pipeline) matches is not encoded at all (`exec::Run::call` returns
//! before `draw`/`dispatch`, the hand-written kernels and stand-ins
//! included); `scissor`: a matching draw is encoded with the scissor set to
//! one pixel at the origin (compute is unaffected).
//!
//! Each pass mark carries the frame it was encoded in and that frame's class
//! (`gputime::Mark`); settled samples are added up per frame and, when a
//! frame is old enough that its command buffers have all been settled, per
//! class: `gpu-ablate.txt` beside `gpu-passes.txt`.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::object::This;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Skip,
    Scissor,
}

enum Pattern {
    Exact(String),
    Prefix(String),
    Hash(String),
}

struct Class {
    label: String,
    mode: Mode,
    patterns: Vec<Pattern>,
    /// The class as written (mode and patterns), for the file.
    text: String,
}

fn parse(spec: &str) -> Vec<Class> {
    let mut out = Vec::new();
    for one in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let parsed = (|| {
            let (label, rest) = one.split_once('=')?;
            let (mode, patterns) = rest.split_once(':')?;
            let mode = match mode.trim() {
                "skip" => Mode::Skip,
                "scissor" => Mode::Scissor,
                _ => return None,
            };
            let patterns: Vec<Pattern> = patterns
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(|p| {
                    if p.len() == 16 && p.bytes().all(|b| b.is_ascii_hexdigit()) {
                        Pattern::Hash(p.to_ascii_lowercase())
                    } else if let Some(prefix) = p.strip_suffix('*') {
                        Pattern::Prefix(prefix.to_owned())
                    } else {
                        Pattern::Exact(p.to_owned())
                    }
                })
                .collect();
            let label = label.trim();
            (!label.is_empty() && !patterns.is_empty()).then(|| Class {
                label: label.to_owned(),
                mode,
                patterns,
                text: rest.trim().to_owned(),
            })
        })();
        match parsed {
            Some(c) => out.push(c),
            None => tracing::warn!(
                class = one,
                "XH_GPU_ABLATE: a class not of the form <label>=<skip|scissor>:<pattern>,...: left out"
            ),
        }
    }
    if out.len() > 63 {
        tracing::warn!(
            classes = out.len(),
            "XH_GPU_ABLATE: more than 63 classes: the first 63 kept"
        );
        out.truncate(63);
    }
    out
}

fn classes() -> &'static [Class] {
    static CLASSES: OnceLock<Vec<Class>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        let Ok(spec) = std::env::var("XH_GPU_ABLATE") else { return Vec::new() };
        if !super::gputime::pass_times() && !cb_union() {
            tracing::warn!("XH_GPU_ABLATE acts only with XH_GPU_PASS_TIMES=1 or XH_GPU_CB_UNION=1: off");
            return Vec::new();
        }
        let classes = parse(&spec);
        for (k, c) in classes.iter().enumerate() {
            tracing::info!(class = k + 1, label = %c.label, mode = ?c.mode, patterns = %c.text, "XH_GPU_ABLATE: a class (its frames: position {} of every {} world frames)", 2 * k + 1, 2 * classes.len());
        }
        classes
    })
}

/// The collector is on (and `XH_GPU_PASS_TIMES=1` or `XH_GPU_CB_UNION=1`).
pub(super) fn on() -> bool {
    !classes().is_empty()
}

/// `XH_GPU_CB_UNION=1`: each command buffer's `GPUStartTime..GPUEndTime` is
/// kept, and per world frame the union and the sum of its command buffers
/// go to `gpu-cb-union.txt` (mean and standard error over the run and per
/// 60 frames). It samples nothing and changes nothing that is encoded:
/// with `XH_GPU_PASS_TIMES` off it is the GPU time of the frame as played.
/// With it, `XH_GPU_ABLATE` works on that figure alone (`cb_union_ms`).
pub(super) fn cb_union() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cfg!(test)
        && *ON.get_or_init(|| {
            let on = std::env::var("XH_GPU_CB_UNION").is_ok_and(|v| v.trim() == "1");
            if on {
                tracing::info!(pass_sampling = super::gputime::pass_times(), "XH_GPU_CB_UNION=1: per world frame the union and the sum of its command buffers' GPUStartTime..GPUEndTime, to gpu-cb-union.txt every 60 world frames");
            }
            on
        })
}

/// The frame counter and class schedule run (`gputime::frame` calls
/// [`frame`]).
pub(super) fn counting() -> bool {
    super::gputime::pass_times() || cb_union()
}

/// A class number for a frame that is not measured (not of the world).
const NONE: u32 = u32::MAX;
/// The frame being encoded: presents counted (also without `XH_GPU_ABLATE`,
/// with `XH_GPU_PASS_TIMES`: `gpu-pass-raw.txt` numbers frames by it).
static SEQ: AtomicU32 = AtomicU32::new(0);
/// Its class: 0 control, k class k, or [`NONE`].
static CLASS: AtomicU32 = AtomicU32::new(NONE);

/// The number of the frame being encoded.
pub(super) fn seq() -> u32 {
    SEQ.load(Relaxed)
}

/// The frame being encoded and its class, for a pass mark; `None` when the
/// collector is off or the frame is not measured.
pub(super) fn tag() -> Option<(u32, u32)> {
    if !on() {
        return None;
    }
    let class = CLASS.load(Relaxed);
    (class != NONE).then(|| (SEQ.load(Relaxed), class))
}

/// A stage's program name without the title's `_xxxxxxxx` suffix.
fn stripped(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((head, tail))
            if !head.is_empty()
                && tail.len() == 8
                && tail.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            head
        }
        _ => name,
    }
}

fn matches(p: &Pattern, hash: &str, names: &[&str]) -> bool {
    match p {
        Pattern::Hash(h) => hash.eq_ignore_ascii_case(h),
        Pattern::Exact(e) => names.iter().any(|n| n == e),
        Pattern::Prefix(x) => names.iter().any(|n| n.starts_with(x.as_str())),
    }
}

/// Per pipeline: its stages' hashes (a pipeline freed and another made at
/// the same address is told apart by them) and the classes it matches.
struct Cached {
    hashes: Vec<String>,
    mask: u64,
}
static CACHE: Mutex<Option<HashMap<usize, Cached>>> = Mutex::new(None);

fn mask_of(pipeline: This) -> u64 {
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = cache.get_or_insert_with(HashMap::new);
    if let Some(c) = map.get(&(pipeline as usize))
        && c.hashes
            .iter()
            .map(String::as_str)
            .eq(crate::pipeline::stages(pipeline).map(|s| s.1))
    {
        return c.mask;
    }
    let mut mask = 0u64;
    let mut hashes = Vec::new();
    for (stage, hash, container) in crate::pipeline::stages(pipeline) {
        hashes.push(hash.to_owned());
        let full = crate::pipeline::program_name(container);
        let mut names: Vec<&str> = vec![stripped(&full), full.as_str()];
        if stage == "compute"
            && let Some(tracer) = super::rt_tracers::tracer_name(hash)
        {
            names.push(tracer);
        }
        for (k, class) in classes().iter().enumerate() {
            if class.patterns.iter().any(|p| matches(p, hash, &names)) {
                mask |= 1 << k;
            }
        }
    }
    map.insert(pipeline as usize, Cached { hashes, mask });
    mask
}

/// What to do with a call of `pipeline` in the frame being encoded: `None`
/// in control frames, unmeasured frames, or when nothing of it matches the
/// frame's class.
pub(super) fn verdict(pipeline: This) -> Option<Mode> {
    let class = CLASS.load(Relaxed);
    if class == 0 || class == NONE || pipeline.is_null() {
        return None;
    }
    let k = class as usize - 1;
    let c = classes().get(k)?;
    (mask_of(pipeline) >> k & 1 != 0).then_some(c.mode)
}

// Calls of the frame being encoded.
const DRAWS: usize = 0;
const DISPATCHES: usize = 1;
const SKIPPED: usize = 2;
const SCISSORED: usize = 3;
const UNHOSTED: usize = 4;
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A call was encoded (`exec::Run::call`, outcome ran).
pub(super) fn ran(compute: bool) {
    COUNTS[if compute { DISPATCHES } else { DRAWS }].fetch_add(1, Relaxed);
}

/// A call was left out. `hosted`: it had a host side or a hand-written
/// kernel (one without would not have run in a control frame either).
pub(super) fn skipped(hosted: bool) {
    COUNTS[if hosted { SKIPPED } else { UNHOSTED }].fetch_add(1, Relaxed);
}

/// A draw was encoded through the one-pixel scissor.
pub(super) fn scissored() {
    COUNTS[SCISSORED].fetch_add(1, Relaxed);
}

thread_local! {
    static SCISSOR: Cell<bool> = const { Cell::new(false) };
}

/// The draw being encoded on this thread is to go through the one-pixel
/// scissor (set by `exec::Run::call` around `draw`).
pub(super) fn set_scissor(on: bool) {
    SCISSOR.with(|s| s.set(on));
}

pub(super) fn scissor() -> bool {
    SCISSOR.with(Cell::get)
}

/// Frames are added up this many frames after their present: by then their
/// command buffers have been settled (the host keeps a few in flight).
const LAG: u32 = 16;

const METRICS: [&str; 17] = [
    "union_ms",
    "render_ms",
    "compute_ms",
    "compute_concurrent_ms",
    "accel_ms",
    "blit_ms",
    "passes",
    "draws",
    "dispatches",
    "calls_skipped",
    "calls_scissored",
    "skipped_without_host_side",
    "passes_dropped",
    "passes_clipped",
    "cb_union_ms",
    "cb_sum_ms",
    "command_buffers",
];
/// Metrics whose difference from control is printed: the passes' union, the
/// kinds' sums, and the command buffers' union and sum.
fn diffed(m: usize) -> bool {
    m < 6 || m == 14 || m == 15
}
/// Metrics measured in this run: those of the pass samples only with
/// `XH_GPU_PASS_TIMES=1`.
fn available(m: usize) -> bool {
    super::gputime::pass_times() || !(m <= 6 || m == 12 || m == 13)
}
/// `gputime::Kind` indices of the five timed kinds, in the order above
/// (render, compute, compute_concurrent, accel, blit; clear passes are not
/// sampled).
const KINDS: [usize; 5] = [0, 2, 3, 4, 5];

#[derive(Default)]
struct FrameAcc {
    class: u32,
    /// Its world frame number (the schedule's count), its distance in world
    /// frames since the last class frame (0: a class frame; `NONE`: a
    /// control frame before any class frame), and that class frame's class.
    world_n: u64,
    distance: u32,
    after: u32,
    ended: bool,
    world: bool,
    intervals: Vec<(u64, u64)>,
    kind_ticks: [u64; 6],
    passes: u64,
    dropped: u64,
    clipped: u64,
    counts: [u64; 5],
    /// Its command buffers' GPU start and end (host seconds).
    cbs: Vec<(f64, f64)>,
}

#[derive(Default, Clone)]
struct Totals {
    n: u64,
    sum: [f64; METRICS.len()],
    sumsq: [f64; METRICS.len()],
    /// Passes settled after their frame was added up (not in any frame).
    late: u64,
    /// Frames left out: not of the world when presented, or no pass of
    /// theirs settled (a settle while `stats::world()` was false).
    left_out: u64,
}

impl Totals {
    fn mean_se(&self, m: usize) -> (f64, f64) {
        let n = self.n as f64;
        if self.n == 0 {
            return (f64::NAN, f64::NAN);
        }
        let mean = self.sum[m] / n;
        if self.n < 2 {
            return (mean, f64::NAN);
        }
        let var = ((self.sumsq[m] - n * mean * mean) / (n - 1.0)).max(0.0);
        (mean, (var / n).sqrt())
    }
}

#[derive(Default)]
struct State {
    frames: HashMap<u32, FrameAcc>,
    /// Class 0 (control) and the classes.
    totals: Vec<Totals>,
    world_frames: u64,
    /// Frames below this one have been added up.
    done_below: u32,
    since_write: u32,
    /// The frame being encoded: world frame number, distance, class after.
    cur: (u64, u32, u32),
    /// The last class frame scheduled: its class, and world frames since.
    last_class: Option<(u32, u32)>,
    /// Control frames by parity of the world frame number.
    by_parity: [Totals; 2],
    /// Control frames by distance since the last class frame (index 0: none
    /// before them).
    by_distance: Vec<Totals>,
    /// Control frames at distance >= 2, by parity.
    far_by_parity: [Totals; 2],
    /// Per class (index k), its frames by parity.
    class_parity: Vec<[Totals; 2]>,
    /// Per class (index k), the control frames at distance 1..=g after its
    /// frames.
    after: Vec<Vec<Totals>>,
    /// Per class (index k): its frame minus the mean of the g control
    /// frames right before it, and the class frames without all g of those.
    own: Vec<Totals>,
    own_missing: Vec<u64>,
    /// The latest control frames added up: world frame number, metrics.
    recent: std::collections::VecDeque<(u64, [f64; METRICS.len()])>,
    /// `XH_GPU_CB_UNION`: command buffers by the frame they were committed
    /// in, and the figures.
    cb: CbUnion,
}

#[derive(Default)]
struct CbFrame {
    cbs: Vec<(f64, f64)>,
    ended: bool,
    world: bool,
}

#[derive(Default)]
struct CbUnion {
    frames: HashMap<u32, CbFrame>,
    done_below: u32,
    late: u64,
    left_out: u64,
    run: Totals,
    window: Totals,
    windows: Vec<String>,
}

/// Union and sum (ms) of intervals in seconds.
fn union_sum(v: &mut [(f64, f64)]) -> (f64, f64) {
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (mut union, mut sum) = (0.0, 0.0);
    let mut open: Option<(f64, f64)> = None;
    for &(a, b) in v.iter() {
        sum += b - a;
        open = match open {
            Some((oa, ob)) if a <= ob => Some((oa, ob.max(b))),
            Some((oa, ob)) => {
                union += ob - oa;
                Some((a, b))
            }
            None => Some((a, b)),
        };
    }
    if let Some((oa, ob)) = open {
        union += ob - oa;
    }
    (union * 1e3, sum * 1e3)
}

/// `XH_GPU_ABLATE_GAP=<g>` (default 1): control frames after each class
/// frame. The cycle is K*(g+1) world frames; class k's frame is position
/// (k-1)*(g+1)+g (g = 1: position 2k-1, the schedule without the variable;
/// for any g the sequence `class, g controls, class, ...` of the request,
/// begun g world frames later).
fn gap() -> u64 {
    static GAP: OnceLock<u64> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("XH_GPU_ABLATE_GAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
            .max(1)
    })
}

impl Totals {
    fn add(&mut self, v: &[f64; METRICS.len()]) {
        self.n += 1;
        for m in 0..METRICS.len() {
            self.sum[m] += v[m];
            self.sumsq[m] += v[m] * v[m];
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static NS_PER_TICK: AtomicU64 = AtomicU64::new(0);

fn state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = s.get_or_insert_with(|| State {
        totals: vec![Totals::default(); classes().len() + 1],
        cur: (0, NONE, NONE),
        by_distance: vec![Totals::default(); gap() as usize + 1],
        class_parity: vec![Default::default(); classes().len() + 1],
        after: vec![vec![Totals::default(); gap() as usize]; classes().len() + 1],
        own: vec![Totals::default(); classes().len() + 1],
        own_missing: vec![0; classes().len() + 1],
        ..Default::default()
    });
    f(s)
}

/// A command buffer the GPU finished (`exec::Run::settle`): the frame it
/// was committed in, that frame's class tag, and its GPU start and end.
pub(super) fn command_buffer(frame: u32, tag: Option<(u32, u32)>, start: f64, end: f64) {
    if !(start > 0.0 && end > start) {
        return;
    }
    let cb = cb_union();
    if !cb && tag.is_none() {
        return;
    }
    state(|s| {
        if cb {
            if frame < s.cb.done_below {
                s.cb.late += 1;
            } else {
                s.cb.frames.entry(frame).or_default().cbs.push((start, end));
            }
        }
        if let Some((frame, class)) = tag {
            if frame < s.done_below {
                return;
            }
            s.frames
                .entry(frame)
                .or_insert_with(|| FrameAcc {
                    class,
                    ..Default::default()
                })
                .cbs
                .push((start, end));
        }
    });
}

/// `XH_GPU_CB_UNION`: a frame ended; frames old enough are added up.
fn cb_frame(s: &mut State, ended: u32, world: bool) {
    s.cb.frames.entry(ended).or_default().ended = true;
    if let Some(f) = s.cb.frames.get_mut(&ended) {
        f.world = world;
    }
    let now = ended + 1;
    if now < LAG {
        return;
    }
    let below = now - LAG + 1;
    let mut ripe: Vec<u32> = s.cb.frames.keys().copied().filter(|&f| f < below).collect();
    ripe.sort_unstable();
    let mut wrote = false;
    for seq in ripe {
        let Some(mut f) = s.cb.frames.remove(&seq) else {
            continue;
        };
        if f.ended && !f.world {
            continue;
        }
        if !f.ended || f.cbs.is_empty() {
            s.cb.left_out += 1;
            continue;
        }
        let (union, sum) = union_sum(&mut f.cbs);
        let mut v = [0f64; METRICS.len()];
        v[0] = union;
        v[1] = sum;
        v[2] = f.cbs.len() as f64;
        s.cb.run.add(&v);
        s.cb.window.add(&v);
        if s.cb.window.n >= 60 {
            let w = std::mem::take(&mut s.cb.window);
            let ((u, use_), (m, mse), (c, _)) = (w.mean_se(0), w.mean_se(1), w.mean_se(2));
            // (When the window closed, as the log's timestamps count: seconds since 1970, UTC.)
            let at = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            s.cb.windows.push(format!(
                "{}\t{}\t{u:.3}\t{use_:.3}\t{m:.3}\t{mse:.3}\t{c:.1}\t{seq}\t{at:.1}",
                s.cb.windows.len() + 1,
                w.n
            ));
            tracing::info!(
                window = s.cb.windows.len(),
                frames = w.n,
                cb_union_ms = format_args!("{u:.2}"),
                cb_sum_ms = format_args!("{m:.2}"),
                command_buffers = format_args!("{c:.1}"),
                last_frame = seq,
                "Metal GPU time per world frame from its command buffers (XH_GPU_CB_UNION; means over the window)"
            );
            wrote = true;
        }
    }
    s.cb.done_below = s.cb.done_below.max(below);
    if wrote {
        let r = &s.cb.run;
        let ((u, use_), (m, mse), (c, _)) = (r.mean_se(0), r.mean_se(1), r.mean_se(2));
        let mut text = format!(
            "GPU time of the frame from its command buffers (XH_GPU_CB_UNION=1{}): {} world frames; per frame: command buffers {m:.3} ms (se {mse:.3}), their union {u:.3} ms (se {use_:.3}), {c:.1} command buffers\n",
            if super::gputime::pass_times() {
                ", WITH XH_GPU_PASS_TIMES: passes split as in the measuring mode"
            } else {
                ", pass sampling off: encoded as in play"
            },
            r.n
        );
        let _ = writeln!(
            text,
            "# A command buffer's GPUStartTime..GPUEndTime counts for the frame it was committed in (presents counted); frames are added up {LAG} presents later. Only the run's own command buffers (those exec::Run commits and settles), as gpu-passes.txt's first line; frames left out (world, none of its command buffers timed): {}; command buffers settled too late: {}. se: sd/sqrt(n) over frames.",
            s.cb.left_out, s.cb.late
        );
        text.push_str("# window\tframes\tunion_ms\tse\tsum_ms\tse\tcommand_buffers\tlast_frame (presents counted)\tclosed_unix_s (UTC, as the log's timestamps)\n");
        for line in &s.cb.windows {
            text.push_str(line);
            text.push('\n');
        }
        let _ = std::fs::write(
            xenora_host::paths::state_dir().join("gpu-cb-union.txt"),
            text,
        );
    }
}

/// A settled pass of a tagged frame (`gputime::settled`): its interval in GPU
/// ticks as kept by the existing rules (`clipped`: its start moved), or
/// `None` when the rules dropped it.
pub(super) fn pass(
    tag: Option<(u32, u32)>,
    kind: usize,
    span: Option<(u64, u64)>,
    clipped: bool,
    ns_per_tick: f64,
) {
    let Some((frame, class)) = tag else { return };
    NS_PER_TICK.store(ns_per_tick.to_bits(), Relaxed);
    state(|s| {
        if frame < s.done_below {
            if let Some(t) = s.totals.get_mut(class as usize) {
                t.late += 1;
            }
            return;
        }
        let f = s.frames.entry(frame).or_insert_with(|| FrameAcc {
            class,
            ..Default::default()
        });
        match span {
            Some((start, end)) => {
                f.intervals.push((start, end));
                f.kind_ticks[kind] += end - start;
                f.passes += 1;
                f.clipped += u64::from(clipped);
            }
            None => f.dropped += 1,
        }
    });
}

/// A frame was presented (`gputime::frame`, with `XH_GPU_PASS_TIMES`):
/// `world`: it was of the world. The next frame's class is chosen; frames
/// old enough are added up; every 60 the file is written.
pub(super) fn frame(world: bool) {
    let ended = SEQ.fetch_add(1, Relaxed);
    if cb_union() {
        state(|s| cb_frame(s, ended, world));
    }
    if !on() {
        return;
    }
    let class = CLASS.load(Relaxed);
    let counts: [u64; 5] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let k = classes().len() as u64;
    let write = state(|s| {
        if class != NONE && ended >= s.done_below {
            let (world_n, distance, after) = s.cur;
            let f = s.frames.entry(ended).or_insert_with(|| FrameAcc {
                class,
                ..Default::default()
            });
            f.ended = true;
            f.world = world;
            f.counts = counts;
            (f.world_n, f.distance, f.after) = (world_n, distance, after);
        }
        let next = if world {
            let g = gap();
            let w = s.world_frames;
            let pos = w % (k * (g + 1));
            s.world_frames += 1;
            let next = if pos % (g + 1) == g {
                (pos / (g + 1)) as u32 + 1
            } else {
                0
            };
            let (distance, after) = if next != 0 {
                s.last_class = Some((next, 0));
                (0, next)
            } else {
                match s.last_class.as_mut() {
                    Some((c, d)) => {
                        *d += 1;
                        (*d, *c)
                    }
                    None => (NONE, NONE),
                }
            };
            s.cur = (w, distance, after);
            next
        } else {
            s.cur = (0, NONE, NONE);
            NONE
        };
        CLASS.store(next, Relaxed);
        let now = ended + 1;
        if now < LAG {
            return false;
        }
        let below = now - LAG + 1;
        let npt = f64::from_bits(NS_PER_TICK.load(Relaxed));
        let mut ripe: Vec<u32> = s.frames.keys().copied().filter(|&f| f < below).collect();
        // (In order: a class frame's own preceding controls are added first.)
        ripe.sort_unstable();
        let passes = super::gputime::pass_times();
        for seq in ripe {
            let Some(mut f) = s.frames.remove(&seq) else {
                continue;
            };
            let class = f.class as usize;
            if class >= s.totals.len() {
                continue;
            }
            let measured = if passes {
                f.passes + f.dropped != 0 && npt > 0.0
            } else {
                !f.cbs.is_empty()
            };
            if !f.ended || !f.world || !measured {
                s.totals[class].left_out += 1;
                continue;
            }
            f.intervals.sort_unstable();
            let mut union = 0u64;
            let mut open: Option<(u64, u64)> = None;
            for &(a, b) in &f.intervals {
                open = match open {
                    Some((oa, ob)) if a <= ob => Some((oa, ob.max(b))),
                    Some((oa, ob)) => {
                        union += ob - oa;
                        Some((a, b))
                    }
                    None => Some((a, b)),
                };
            }
            if let Some((oa, ob)) = open {
                union += ob - oa;
            }
            let ms = |ticks: u64| ticks as f64 * npt / 1e6;
            let mut v = [0f64; METRICS.len()];
            v[0] = ms(union);
            for (i, &kind) in KINDS.iter().enumerate() {
                v[1 + i] = ms(f.kind_ticks[kind]);
            }
            v[6] = f.passes as f64;
            v[7] = f.counts[DRAWS] as f64;
            v[8] = f.counts[DISPATCHES] as f64;
            v[9] = f.counts[SKIPPED] as f64;
            v[10] = f.counts[SCISSORED] as f64;
            v[11] = f.counts[UNHOSTED] as f64;
            v[12] = f.dropped as f64;
            v[13] = f.clipped as f64;
            (v[14], v[15]) = union_sum(&mut f.cbs);
            v[16] = f.cbs.len() as f64;
            s.totals[class].add(&v);
            let g = gap();
            if class == 0 {
                s.recent.push_back((f.world_n, v));
                while s.recent.len() > 4 * g as usize + 8 {
                    s.recent.pop_front();
                }
            } else {
                // (Its own baseline: the g control frames right before it.)
                let before: Vec<&[f64; METRICS.len()]> = s
                    .recent
                    .iter()
                    .filter(|(w, _)| *w < f.world_n && *w + g >= f.world_n)
                    .map(|(_, v)| v)
                    .collect();
                if before.len() == g as usize {
                    let d: [f64; METRICS.len()] = std::array::from_fn(|m| {
                        v[m] - before.iter().map(|b| b[m]).sum::<f64>() / g as f64
                    });
                    s.own[class].add(&d);
                } else {
                    s.own_missing[class] += 1;
                }
            }
            let parity = (f.world_n % 2) as usize;
            if class == 0 {
                s.by_parity[parity].add(&v);
                let at = if f.distance == NONE {
                    0
                } else {
                    f.distance as usize
                };
                if let Some(t) = s.by_distance.get_mut(at) {
                    t.add(&v);
                }
                if f.distance != NONE && f.distance >= 2 {
                    s.far_by_parity[parity].add(&v);
                }
                if f.distance != NONE
                    && f.distance >= 1
                    && let Some(t) = s
                        .after
                        .get_mut(f.after as usize)
                        .and_then(|a| a.get_mut(f.distance as usize - 1))
                {
                    t.add(&v);
                }
            } else {
                s.class_parity[class][parity].add(&v);
            }
            s.since_write += 1;
        }
        s.done_below = s.done_below.max(below);
        if s.since_write >= 60 {
            s.since_write = 0;
            return true;
        }
        false
    });
    if write {
        state(write_file);
    }
}

fn write_file(s: &mut State) {
    let classes = classes();
    let g = gap();
    let mut text = format!(
        "GPU ablation (XH_GPU_ABLATE, {}): {} classes, XH_GPU_ABLATE_GAP={g}: a cycle of {} world frames, class k's frame at position (k-1)*{}+{g}, every other position a control frame (class 0); {} world frames scheduled\n",
        if super::gputime::pass_times() {
            "with XH_GPU_PASS_TIMES: pass samples and command buffers"
        } else {
            "XH_GPU_CB_UNION only: command buffers, no pass samples (union_ms, the kind sums, passes, passes_dropped, passes_clipped not measured, rows left out)"
        },
        classes.len(),
        classes.len() as u64 * (g + 1),
        g + 1,
        s.world_frames
    );
    text.push_str("# Per frame: means and standard errors (sd/sqrt(n) over the class's frames). Times from the stage-boundary samples of the host's passes, by the rules of gpu-passes.txt: a render pass longer than its command buffer (x1.05 + 50 us) and a pass with a sample not written are dropped (passes_dropped, in no sum); a compute, accel or blit pass longer than that has its start clipped (passes_clipped, in the sums with the clipped start). union_ms: the union of the frame's kept pass intervals. cb_union_ms / cb_sum_ms: the union and sum of the GPUStartTime..GPUEndTime of the command buffers committed in the frame (command_buffers of them). Clear-only passes are never sampled. draws/dispatches: title calls encoded (outcome ran); calls_skipped: left out by this collector; skipped_without_host_side: matched calls of programs with no host side or kernel (not run in a control frame either).\n");
    let _ = writeln!(
        text,
        "# class\tlabel\tmode\tframes\tframes_left_out\tpasses_late\tpatterns"
    );
    for (k, t) in s.totals.iter().enumerate() {
        let (label, mode, patterns) = match k {
            0 => ("control", "-".to_owned(), "-"),
            _ => match classes.get(k - 1) {
                Some(c) => (
                    c.label.as_str(),
                    format!("{:?}", c.mode).to_lowercase(),
                    c.text.split_once(':').map_or(c.text.as_str(), |(_, p)| p),
                ),
                None => ("?", "?".to_owned(), "?"),
            },
        };
        let _ = writeln!(
            text,
            "{k}\t{label}\t{mode}\t{}\t{}\t{}\t{patterns}",
            t.n, t.left_out, t.late
        );
    }
    // (Control frames: by parity of the world frame number, and by distance
    // in world frames since the last class frame.)
    let table = |text: &mut String, title: &str, cols: &[(String, &Totals)]| {
        let _ = writeln!(
            text,
            "\n## {title}\n# metric{}",
            cols.iter()
                .map(|(c, t)| format!("\t{c} mean (n={})\tse", t.n))
                .collect::<String>()
        );
        for (m, name) in METRICS.iter().enumerate().filter(|(m, _)| available(*m)) {
            let row: String = cols
                .iter()
                .map(|(_, t)| {
                    let (mean, se) = t.mean_se(m);
                    format!("\t{mean:.3}\t{se:.3}")
                })
                .collect();
            let _ = writeln!(text, "{name}{row}");
        }
    };
    table(
        &mut text,
        "control frames by parity of the world frame number",
        &[
            ("even".to_owned(), &s.by_parity[0]),
            ("odd".to_owned(), &s.by_parity[1]),
        ],
    );
    let by_distance: Vec<(String, &Totals)> = s
        .by_distance
        .iter()
        .enumerate()
        .skip(1)
        .map(|(d, t)| (format!("distance {d}"), t))
        .chain(std::iter::once((
            "before any class frame".to_owned(),
            &s.by_distance[0],
        )))
        .collect();
    table(
        &mut text,
        "control frames by distance (world frames) since the last class frame",
        &by_distance,
    );
    if g >= 2 {
        table(
            &mut text,
            "control frames at distance >= 2 by parity (the same-parity differences below are against these)",
            &[
                ("even".to_owned(), &s.far_by_parity[0]),
                ("odd".to_owned(), &s.far_by_parity[1]),
            ],
        );
    }
    let control = s.totals.first().cloned().unwrap_or_default();
    for (k, t) in s.totals.iter().enumerate() {
        let label = if k == 0 {
            "control"
        } else {
            classes.get(k - 1).map_or("?", |c| c.label.as_str())
        };
        if k == 0 {
            let _ = writeln!(
                text,
                "\n## class 0 control: {} frames (all control frames)\n# metric\tmean\tse",
                t.n
            );
        } else {
            let [even, odd] = &s.class_parity[k];
            let _ = writeln!(
                text,
                "\n## class {k} {label}: {} frames ({} on even world frames, {} on odd)\n# metric\tmean\tse\tdiff_from_all_control\tse\tdiff_from_same_parity_control_at_distance_ge_2\tse\t(even part, odd part)\tdiff_from_own_preceding_controls\tse",
                t.n, even.n, odd.n
            );
            let _ = writeln!(
                text,
                "# diff_from_own_preceding_controls: per class frame, minus the mean of the {g} control frames right before it; mean and se over the {} class frames that had all {g} ({} had not)",
                s.own[k].n, s.own_missing[k]
            );
        }
        for (m, name) in METRICS.iter().enumerate().filter(|(m, _)| available(*m)) {
            let (mean, se) = t.mean_se(m);
            if k == 0 {
                let _ = writeln!(text, "{name}\t{mean:.3}\t{se:.3}");
            } else if diffed(m) {
                let (c_mean, c_se) = control.mean_se(m);
                let same = if g >= 2 {
                    same_parity(&s.class_parity[k], &s.far_by_parity, m)
                } else {
                    "-\t-\t-".to_owned()
                };
                let (o_mean, o_se) = s.own[k].mean_se(m);
                let _ = writeln!(
                    text,
                    "{name}\t{mean:.3}\t{se:.3}\t{:+.3}\t{:.3}\t{same}\t{o_mean:+.3}\t{o_se:.3}",
                    mean - c_mean,
                    (se * se + c_se * c_se).sqrt()
                );
            } else {
                let _ = writeln!(text, "{name}\t{mean:.3}\t{se:.3}\t-\t-\t-\t-\t-\t-\t-");
            }
        }
        if k != 0
            && let Some(after) = s.after.get(k)
        {
            // (The decay: each of the g control frames after it.)
            let m = if super::gputime::pass_times() { 0 } else { 14 };
            let (c_mean, c_se) = control.mean_se(m);
            for (d, a) in after.iter().enumerate() {
                let (mean, se) = a.mean_se(m);
                let _ = writeln!(
                    text,
                    "after_effect distance {}: {} of the control frame {} after this class's frame: {mean:.3} se {se:.3} over {} frames; minus all control {:+.3} se {:.3}",
                    d + 1,
                    METRICS[m],
                    d + 1,
                    a.n,
                    mean - c_mean,
                    (se * se + c_se * c_se).sqrt()
                );
            }
        }
    }
    let _ = std::fs::write(xenora_host::paths::state_dir().join("gpu-ablate.txt"), text);
}

/// A class's difference from control frames of the same parity at distance
/// >= 2, for metric `m`: per parity, then the two weighted by the class's
/// frames of each (standard errors combined the same way).
fn same_parity(class: &[Totals; 2], control: &[Totals; 2], m: usize) -> String {
    let mut parts = Vec::new();
    let (mut weight, mut sum, mut var) = (0.0, 0.0, 0.0);
    for p in 0..2 {
        if class[p].n == 0 || control[p].n == 0 {
            parts.push("-".to_owned());
            continue;
        }
        let ((a, sa), (b, sb)) = (class[p].mean_se(m), control[p].mean_se(m));
        let w = class[p].n as f64;
        weight += w;
        sum += w * (a - b);
        var += w * w * (sa * sa + sb * sb);
        parts.push(format!("{:+.3}", a - b));
    }
    if weight == 0.0 {
        return format!("-\t-\t({})", parts.join(", "));
    }
    format!(
        "{:+.3}\t{:.3}\t({})",
        sum / weight,
        var.sqrt() / weight,
        parts.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_parse_and_names_lose_their_suffix() {
        let c = parse(
            "shadows=skip:TraceShadowRaysCheckerboard,CS_Shadow*,559d9f0184e15fe3; fog=scissor:PS_Fog; bad=maybe:x; =skip:y",
        );
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].label, "shadows");
        assert_eq!(c[0].mode, Mode::Skip);
        assert!(
            matches!(&c[0].patterns[0], Pattern::Exact(e) if e == "TraceShadowRaysCheckerboard")
        );
        assert!(matches!(&c[0].patterns[1], Pattern::Prefix(p) if p == "CS_Shadow"));
        assert!(matches!(&c[0].patterns[2], Pattern::Hash(h) if h == "559d9f0184e15fe3"));
        assert_eq!(c[1].mode, Mode::Scissor);
        assert_eq!(
            stripped("CS_TraceShadowRays_Checkerboard_1a2b3c4d"),
            "CS_TraceShadowRays_Checkerboard"
        );
        assert_eq!(stripped("CS_Foo_bar"), "CS_Foo_bar");
        assert_eq!(stripped("_1a2b3c4d"), "_1a2b3c4d");
        let names = ["CS_ShadowTileClassify", "CS_ShadowTileClassify_9991e29f"];
        assert!(matches(&c[0].patterns[1], "0000000000000000", &names));
        assert!(!matches(&c[0].patterns[0], "0000000000000000", &names));
        assert!(matches(&c[0].patterns[2], "559D9F0184E15FE3", &[]));
    }

    #[test]
    fn standard_error_of_a_class() {
        let mut t = Totals::default();
        for v in [1.0, 2.0, 3.0, 4.0] {
            t.n += 1;
            t.sum[0] += v;
            t.sumsq[0] += v * v;
        }
        let (mean, se) = t.mean_se(0);
        assert!((mean - 2.5).abs() < 1e-12);
        // sd = sqrt(5/3), se = sd / 2
        assert!((se - (5.0f64 / 3.0).sqrt() / 2.0).abs() < 1e-12);
    }
}
