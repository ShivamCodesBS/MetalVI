//! `XH_GPU_RT_COMPACT` (off by default): real compaction of the bottom levels the title compacts.
//!
//! The title builds a static bottom level with ALLOW_COMPACTION and a post-build request for its
//! compacted size, reads that size back, and at least two frames later issues a COMPACT copy into
//! a "compacted home" it allocated (`analysis/decoded/raytracing.md`, sections 3, 12.4, 15). Without
//! this switch the copy only names the source's full-size Metal structure under the home's address:
//! nothing shrinks, and the full structure is what holds the memory (the title's home is 256 bytes).
//!
//! - `count`: measure only. Every full build the title asks a compacted size for has Metal write the
//!   structure's real compacted size into a slot of a small shared buffer, in the build's own encoder
//!   after the build; once that command buffer has completed the size is read. The `rt-metal` line
//!   then says the measured full against compacted bytes, what each COMPACT copy would be answered
//!   with, and the live structures by kind. Nothing else changes.
//! - `1`: a COMPACT copy whose source is measured gets a structure of the compacted size and a
//!   `copyAndCompact` into it, in an acceleration-structure encoder of the run's own command buffer,
//!   and the home's entry then names the compact structure. The render thread never waits for a
//!   size: when the source's build has not completed yet, the home shares the full structure as
//!   before and the compaction is made by the first ray-tracing operation of a later run that finds
//!   the size known and the home's entry unchanged ([`drain`]; why that is safe is said there).
//! - `static`: as `1`, but structures built with ALLOW_UPDATE are left full.
//!
//! The full structure is never freed by this code: it goes when its last holder lets go, and the
//! holders are the source's entry (until the title's build address is rebuilt or the structure is
//! evicted as idle), every top level built against it (`referenced_blases`, kept until that top
//! level is rebuilt and has passed the graveyard), the home's previous entry (buried here), and
//! every command buffer that used it (retained references).
//!
//! ALLOW_UPDATE: `MTLAccelerationStructureCommandEncoder.h` (refit) allows refitting a compacted
//! structure, in place included ("the destination ... must be at least as large as the compacted
//! size of the source"). It does not say a refit keeps the compacted size, so an updateable
//! structure is compacted only when the size was measured on exactly its current state (no refit or
//! build at the source since), and never later (its home is refitted every frame).
//!
//! Bounds: 4,096 size slots (one 16 KiB shared buffer; a build that finds none free is counted and
//! left unmeasured), 16,384 measured sizes (about 64 bytes each), 1,024 pending compactions (a copy
//! that finds the list full keeps sharing), a pending compaction or an unharvested size older than
//! 600 frames is dropped.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLDevice, MTLFence, MTLResourceOptions,
};

use super::super::{Buffer, Host, Shared};
use super::{RetiredRt, RtBlasEntry, RtBuild, bury_rt, scenes};

type Accel = Shared<ProtocolObject<dyn MTLAccelerationStructure>>;

/// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.
const COPY_MODE_COMPACT: u32 = 1;
/// Size slots (u32 each) in the shared size buffer.
const SLOTS: usize = 4096;
const MAX_MEASURES: usize = 16384;
const MAX_PENDING: usize = 1024;
/// A pending compaction whose size has not come in this many frames is dropped (the home keeps sharing).
const PENDING_FRAMES: u64 = 600;
/// A size query whose command buffer was never committed in this many frames gives its slot back.
const ABANDON_FRAMES: u64 = 600;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Count,
    Static,
    On,
}

impl Mode {
    fn acts(self) -> bool {
        matches!(self, Mode::Static | Mode::On)
    }

    fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Count => "count",
            Mode::Static => "static",
            Mode::On => "1",
        }
    }
}

fn parse_mode(v: &str) -> Option<Mode> {
    match v.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => Some(Mode::Off),
        "count" | "measure" => Some(Mode::Count),
        "static" => Some(Mode::Static),
        "1" | "on" | "true" | "yes" => Some(Mode::On),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// The switch, read once (a value it does not know is said and taken as off).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|t| t.get()) {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("XH_GPU_RT_COMPACT").unwrap_or_default();
        match parse_mode(&raw) {
            Some(Mode::Off) => Mode::Off,
            Some(m) => {
                tracing::info!(
                    "XH_GPU_RT_COMPACT={}: {} bottom levels the title compacts ({} size slots, {} measured sizes, {} pending compactions at most; counters on the rt-metal line after compact[...])",
                    raw.trim(),
                    if m.acts() { "compacting" } else { "measuring only, not compacting," },
                    SLOTS,
                    MAX_MEASURES,
                    MAX_PENDING
                );
                m
            }
            None => {
                tracing::warn!("XH_GPU_RT_COMPACT={raw:?} is not one of count, static, 1, 0: taken as off");
                Mode::Off
            }
        }
    })
}

// ---- counters ----

const Q_STATIC: usize = 0;
const Q_UPDATEABLE: usize = 1;
const Q_REFIT: usize = 2;
const Q_EMPTY: usize = 3;
const Q_NO_SLOT: usize = 4;
const Q_NO_BUFFER: usize = 5;
const M_STATIC: usize = 6;
const M_UPDATEABLE: usize = 7;
const M_FAILED: usize = 8;
const M_ABANDONED: usize = 9;
const M_TABLE_FULL: usize = 10;
const M_BAD: usize = 11;
const B_FULL_S: usize = 12;
const B_COMPACT_S: usize = 13;
const B_FULL_U: usize = 14;
const B_COMPACT_U: usize = 15;
const C_COPIES: usize = 16;
const C_NOW: usize = 17;
const C_LATER: usize = 18;
const C_NOT_MEASURED: usize = 19;
const C_CHANGED: usize = 20;
const C_UPD_NOT_READY: usize = 21;
const C_UPD_OFF: usize = 22;
const C_NO_GAIN: usize = 23;
const C_BAD_SIZE: usize = 24;
const C_PENDING_FULL: usize = 25;
const C_OTHER_MODE: usize = 26;
const P_DONE: usize = 27;
const P_SUPERSEDED: usize = 28;
const P_EXPIRED: usize = 29;
const P_LOST: usize = 30;
const X_DONE: usize = 31;
const X_SAVED: usize = 32;
const X_ALLOC_FAILED: usize = 33;
const X_RACED: usize = 34;
const X_NO_ENCODER: usize = 35;
const COUNTERS: usize = 36;

static N: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn add(i: usize, n: u64) {
    N[i].fetch_add(n, Ordering::Relaxed);
}

fn get(i: usize) -> u64 {
    N[i].load(Ordering::Relaxed)
}

// ---- state ----

/// A compacted-size query encoded behind a build, waiting for its command buffer.
struct Query {
    slot: u32,
    /// `None` only in the bookkeeping tests.
    cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    va: u64,
    entry: Weak<RtBlasEntry>,
    full: u64,
    allow_update: bool,
    frame: u64,
}
// SAFETY: as `BufferPool`'s slots: the command buffer is only asked its status.
unsafe impl Send for Query {}

/// A measured compacted size: of the structure `entry` held when it was measured (an entry is
/// immutable and any build, refit or copy at its address makes a new one, so the same entry means
/// the same contents for a static structure, and no refit since for an updateable one).
struct Measure {
    entry: Weak<RtBlasEntry>,
    full: u64,
    compacted: u64,
    allow_update: bool,
}

/// A home that shares its source's full structure until the source's size is known.
struct Pending {
    dst_va: u64,
    dst: Weak<RtBlasEntry>,
    src_va: u64,
    src: Weak<RtBlasEntry>,
    frame: u64,
}

#[derive(Default)]
struct State {
    free: Vec<u32>,
    slots_made: bool,
    queries: Vec<Query>,
    measures: HashMap<u64, Measure>,
    pending: Vec<Pending>,
    /// Compact structures made here (by address), for the live census; pruned to the live ones.
    compact_objects: HashSet<usize>,
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE
        .get_or_init(|| Mutex::new(State::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Known {
    Measured {
        full: u64,
        compacted: u64,
    },
    InFlight,
    /// Measured or being measured, but for an earlier state of the address (rebuilt, refitted or copied onto since).
    Changed,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QState {
    Done,
    Failed,
    /// Committed and not done yet (never given up: the GPU will still write the slot).
    Waiting,
    /// Not committed yet (given up after `ABANDON_FRAMES`: a dropped command buffer never runs).
    NotCommitted,
}

impl State {
    fn take_slot(&mut self) -> Option<u32> {
        if !self.slots_made {
            self.free = (0..SLOTS as u32).rev().collect();
            self.slots_made = true;
        }
        self.free.pop()
    }

    fn give_slot(&mut self, slot: u32) {
        self.free.push(slot);
    }

    fn known(&self, va: u64, entry: *const RtBlasEntry) -> Known {
        if let Some(m) = self.measures.get(&va)
            && m.entry.as_ptr() == entry
        {
            return Known::Measured {
                full: m.full,
                compacted: m.compacted,
            };
        }
        if self
            .queries
            .iter()
            .any(|q| q.va == va && q.entry.as_ptr() == entry)
        {
            return Known::InFlight;
        }
        if self.measures.contains_key(&va) || self.queries.iter().any(|q| q.va == va) {
            return Known::Changed;
        }
        Known::Unknown
    }

    /// Reads the sizes of the queries whose command buffers are done (`read`: a slot's u32).
    fn harvest_with(
        &mut self,
        frame: u64,
        status: impl Fn(&Query) -> QState,
        read: impl Fn(u32) -> u32,
    ) {
        if self.queries.is_empty() {
            return;
        }
        let queries = std::mem::take(&mut self.queries);
        for q in queries {
            match status(&q) {
                QState::Waiting => self.queries.push(q),
                QState::NotCommitted if frame < q.frame.saturating_add(ABANDON_FRAMES) => {
                    self.queries.push(q)
                }
                QState::Failed => {
                    self.give_slot(q.slot);
                    add(M_FAILED, 1);
                }
                QState::NotCommitted => {
                    self.give_slot(q.slot);
                    add(M_ABANDONED, 1);
                }
                QState::Done => {
                    let compacted = u64::from(read(q.slot));
                    self.give_slot(q.slot);
                    self.measured(q, compacted);
                }
            }
        }
    }

    fn measured(&mut self, q: Query, compacted: u64) {
        if compacted == 0 || compacted > q.full {
            if get(M_BAD) == 0 {
                eprintln!(
                    "[xhost] rt-metal compact: the compacted size Metal wrote for the bottom level at {:#x} is {} bytes against {} built: not used (first such; counted as bad)",
                    q.va, compacted, q.full
                );
            }
            add(M_BAD, 1);
            return;
        }
        if q.allow_update {
            add(M_UPDATEABLE, 1);
            add(B_FULL_U, q.full);
            add(B_COMPACT_U, compacted);
        } else {
            add(M_STATIC, 1);
            add(B_FULL_S, q.full);
            add(B_COMPACT_S, compacted);
        }
        if self.measures.len() >= MAX_MEASURES && !self.measures.contains_key(&q.va) {
            // (Sizes of structures that are gone, and that no pending compaction waits for.)
            let waited: HashSet<u64> = self.pending.iter().map(|p| p.src_va).collect();
            self.measures
                .retain(|va, m| m.entry.strong_count() > 0 || waited.contains(va));
            if self.measures.len() >= MAX_MEASURES {
                add(M_TABLE_FULL, 1);
                return;
            }
        }
        self.measures.insert(
            q.va,
            Measure {
                entry: q.entry,
                full: q.full,
                compacted,
                allow_update: q.allow_update,
            },
        );
    }

    /// The pending compactions given back by [`take_pending`], judged: those whose size is in are
    /// returned as jobs `(home, its entry, compacted bytes)`, those still waiting go back on the list.
    /// `current`: the home's entry if it is still the one the copy made.
    fn settle_pending(
        &mut self,
        pending: Vec<Pending>,
        frame: u64,
        current: impl Fn(&Pending) -> Option<Arc<RtBlasEntry>>,
    ) -> Vec<(u64, Arc<RtBlasEntry>, u64)> {
        let mut jobs = Vec::new();
        for p in pending {
            let Some(home) = current(&p) else {
                add(P_SUPERSEDED, 1);
                continue;
            };
            match self.known(p.src_va, p.src.as_ptr()) {
                Known::Measured { full, compacted } => match judge(full, compacted) {
                    Ok(c) => jobs.push((p.dst_va, home, c)),
                    Err(skip) => count_skip(skip),
                },
                Known::InFlight if frame < p.frame.saturating_add(PENDING_FRAMES) => {
                    self.pending.push(p)
                }
                Known::InFlight => add(P_EXPIRED, 1),
                Known::Changed | Known::Unknown => add(P_LOST, 1),
            }
        }
        jobs
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Skip {
    NotMeasured,
    Changed,
    UpdateableNotReady,
    UpdateableOff,
    NoGain,
    BadSize,
    PendingFull,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Decision {
    Now(u64),
    Later,
    Share(Skip),
}

fn judge(full: u64, compacted: u64) -> Result<u64, Skip> {
    if compacted == 0 || compacted > full {
        Err(Skip::BadSize)
    } else if compacted == full {
        Err(Skip::NoGain)
    } else {
        Ok(compacted)
    }
}

/// What a title's COMPACT copy of a bottom level is answered with.
fn decide(known: Known, allow_update: bool, mode: Mode, pending_len: usize) -> Decision {
    if allow_update && mode == Mode::Static {
        return Decision::Share(Skip::UpdateableOff);
    }
    match known {
        Known::Measured { full, compacted } => match judge(full, compacted) {
            Ok(c) => Decision::Now(c),
            Err(s) => Decision::Share(s),
        },
        Known::InFlight if allow_update => Decision::Share(Skip::UpdateableNotReady),
        Known::InFlight if pending_len >= MAX_PENDING => Decision::Share(Skip::PendingFull),
        Known::InFlight => Decision::Later,
        Known::Changed => Decision::Share(Skip::Changed),
        Known::Unknown => Decision::Share(Skip::NotMeasured),
    }
}

fn count_skip(s: Skip) {
    add(
        match s {
            Skip::NotMeasured => C_NOT_MEASURED,
            Skip::Changed => C_CHANGED,
            Skip::UpdateableNotReady => C_UPD_NOT_READY,
            Skip::UpdateableOff => C_UPD_OFF,
            Skip::NoGain => C_NO_GAIN,
            Skip::BadSize => C_BAD_SIZE,
            Skip::PendingFull => C_PENDING_FULL,
        },
        1,
    );
}

/// The shared buffer the sizes are written to: `SLOTS` u32, made at the first query.
static SIZE_BUFFER: OnceLock<Option<Buffer>> = OnceLock::new();

fn size_buffer(host: &Host) -> Option<Buffer> {
    SIZE_BUFFER
        .get_or_init(|| {
            host.device
                .newBufferWithLength_options(SLOTS * 4, MTLResourceOptions::StorageModeShared)
                .map(Shared)
        })
        .clone()
}

fn harvest(st: &mut State, frame: u64) {
    if st.queries.is_empty() {
        return;
    }
    // (Queries exist only once the buffer was made.)
    let Some(buf) = SIZE_BUFFER.get().cloned().flatten() else {
        return;
    };
    let base = buf.contents().as_ptr().cast::<u32>();
    // (The queries of one batch share a command buffer, and are next to each other: each command
    // buffer is asked once.)
    let last: std::cell::Cell<(usize, QState)> = std::cell::Cell::new((0, QState::NotCommitted));
    st.harvest_with(
        frame,
        |q| {
            let Some(c) = q.cmd.as_ref() else {
                return QState::NotCommitted;
            };
            let at = Retained::as_ptr(c) as *const () as usize;
            if last.get().0 == at {
                return last.get().1;
            }
            let s = match c.status() {
                MTLCommandBufferStatus::Completed => QState::Done,
                MTLCommandBufferStatus::Error => QState::Failed,
                MTLCommandBufferStatus::NotEnqueued => QState::NotCommitted,
                // (Enqueued, committed, scheduled: never given up.)
                _ => QState::Waiting,
            };
            last.set((at, s));
            s
        },
        // SAFETY: slots are below `SLOTS`, the buffer holds `SLOTS` u32; the command buffer that
        // wrote this one has completed.
        |slot| unsafe { base.add(slot as usize).read_volatile() },
    );
}

// ---- the build side: size queries ----

/// A full build the title asked a compacted size for.
pub(super) struct Ask {
    va: u64,
    entry: Arc<RtBlasEntry>,
}

/// Notes a build of the batch the title asked a compacted size for (a post-build description of
/// type 0); `refit`: it is encoded as a refit (not measured: the title asks only on full builds).
pub(super) fn ask(asks: &mut Vec<Ask>, build: &RtBuild, refit: bool, entry: &Arc<RtBlasEntry>) {
    if mode() == Mode::Off
        || build.dest_va == 0
        || !build.postbuild.iter().any(|p| p.info_type == 0)
    {
        return;
    }
    if refit {
        add(Q_REFIT, 1);
    } else if entry.geom_topo.is_empty() {
        // (The shared empty structure: nothing to compact.)
        add(Q_EMPTY, 1);
    } else {
        asks.push(Ask {
            va: build.dest_va,
            entry: entry.clone(),
        });
    }
}

/// Encodes the size queries of `asks` into the batch's acceleration-structure encoder, after its
/// builds (the encoder orders them after the builds of the same structures).
pub(super) fn encode_queries(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
    asks: &[Ask],
    frame: u32,
) {
    if asks.is_empty() {
        return;
    }
    let Some(buf) = size_buffer(host) else {
        add(Q_NO_BUFFER, asks.len() as u64);
        return;
    };
    let mut st = state();
    harvest(&mut st, u64::from(frame));
    for a in asks {
        let Some(slot) = st.take_slot() else {
            add(Q_NO_SLOT, 1);
            continue;
        };
        enc.writeCompactedAccelerationStructureSize_toBuffer_offset(
            &a.entry.accel,
            &buf,
            slot as usize * 4,
        );
        add(
            if a.entry.allow_update {
                Q_UPDATEABLE
            } else {
                Q_STATIC
            },
            1,
        );
        st.queries.push(Query {
            slot,
            cmd: Some(objc2::Message::retain(commands)),
            va: a.va,
            entry: Arc::downgrade(&a.entry),
            full: a.entry.accel.size() as u64,
            allow_update: a.entry.allow_update,
            frame: u64::from(frame),
        });
    }
}

// ---- the copy side ----

/// A title's copy of the bottom level `src` (at `src_va`) to `dst_va`, whose new entry `home`
/// shares the source's structure. Returns the compacted size when the home is to be compacted
/// now; notes a pending compaction when it is to be compacted later. Called with the scene
/// registry locked (this takes only its own lock).
pub(super) fn on_copy(
    copy_mode: u32,
    src_va: u64,
    src: &Arc<RtBlasEntry>,
    dst_va: u64,
    home: &Arc<RtBlasEntry>,
    frame: u32,
) -> Option<u64> {
    let m = mode();
    if m == Mode::Off {
        return None;
    }
    if copy_mode != COPY_MODE_COMPACT {
        add(C_OTHER_MODE, 1);
        return None;
    }
    add(C_COPIES, 1);
    let mut st = state();
    let d = decide(
        st.known(src_va, Arc::as_ptr(src)),
        src.allow_update,
        m,
        st.pending.len(),
    );
    match d {
        Decision::Now(c) => {
            add(C_NOW, 1);
            m.acts().then_some(c)
        }
        Decision::Later => {
            add(C_LATER, 1);
            if m.acts() {
                st.pending.push(Pending {
                    dst_va,
                    dst: Arc::downgrade(home),
                    src_va,
                    src: Arc::downgrade(src),
                    frame: u64::from(frame),
                });
            }
            None
        }
        Decision::Share(s) => {
            count_skip(s);
            None
        }
    }
}

/// The pending compactions whose sizes are in and whose homes are unchanged, taken off the list.
fn take_ready(frame: u64) -> Vec<(u64, Arc<RtBlasEntry>, u64)> {
    let pending = {
        let mut st = state();
        harvest(&mut st, frame);
        std::mem::take(&mut st.pending)
    };
    if pending.is_empty() {
        return Vec::new();
    }
    let homes: Vec<Option<Arc<RtBlasEntry>>> = {
        let sc = scenes().lock().unwrap_or_else(|e| e.into_inner());
        pending
            .iter()
            .map(|p| {
                sc.blas
                    .get(&p.dst_va)
                    .filter(|e| Arc::as_ptr(e) == p.dst.as_ptr())
                    .cloned()
            })
            .collect()
    };
    let mut st = state();
    let by_home: HashMap<(u64, usize), Arc<RtBlasEntry>> = homes
        .into_iter()
        .flatten()
        .map(|e| ((e.va, Arc::as_ptr(&e) as usize), e))
        .collect();
    st.settle_pending(pending, frame, |p| {
        by_home.get(&(p.dst_va, p.dst.as_ptr() as usize)).cloned()
    })
}

/// Makes the pending compactions that can be made, in the run's command buffer. Called at the
/// start of every ray-tracing operation of a run (bottom-level batch, top-level build, copy), after
/// the run has ended its pass. Why there is safe:
/// - the compaction goes into the run's own command buffer, in an acceleration-structure encoder
///   encoded before the operation that called it and everything after it in the submission; with
///   untracked buffers it waits on the run's pending acceleration-structure (and compute) fences and
///   signals the run's acceleration-structure fence, as a build does;
/// - its source is the full structure the home shares: a static one (no refit is ever encoded on a
///   structure built without ALLOW_UPDATE), measured on the very entry it was copied from, and the
///   home's entry is still the one the copy made (else the pending one is dropped: superseded);
/// - top levels built after it name the compact structure (they look the home up), those built
///   before keep the full one in `referenced_blases` until they are rebuilt and retired.
pub(super) fn drain(run: &mut super::super::exec::Run<'_>) {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    if !m.acts() {
        harvest(&mut state(), u64::from(run.frame));
        return;
    }
    let jobs = take_ready(u64::from(run.frame));
    if !jobs.is_empty() {
        add(P_DONE, jobs.len() as u64);
        encode_compactions(run, jobs);
    }
}

/// Compacts the homes `jobs` (home address, its entry sharing a full structure, compacted bytes)
/// in the run's command buffer, then points each home at its compact structure.
pub(super) fn encode_compactions(
    run: &mut super::super::exec::Run<'_>,
    jobs: Vec<(u64, Arc<RtBlasEntry>, u64)>,
) {
    use super::super::exec::{ENG_ACCEL, FENCE_ACCEL, FENCE_ALL, FENCE_COMPUTE};
    let host = run.host;
    let made = allocate(host, jobs);
    if made.is_empty() {
        return;
    }
    let Some(commands) = run.commands_raw().cloned() else {
        add(X_NO_ENCODER, made.len() as u64);
        return;
    };
    let untracked = super::super::untracked_buffers();
    let wait_mask = if untracked {
        FENCE_ACCEL | FENCE_COMPUTE
    } else {
        FENCE_ACCEL
    };
    let before = run.fence_pending;
    let wait = run.take_pending_fences(wait_mask);
    let out = untracked
        .then(|| run.ensure_engine_fence(ENG_ACCEL))
        .flatten();
    let frame = run.frame;
    let encoded = super::super::gputime::lend_for_accel(&mut run.samples, &host.device, || {
        encode_compactions_on(&commands, &wait, out.as_deref(), made, frame)
    });
    match encoded {
        Some(signaled) => {
            if signaled {
                run.fence_pending[ENG_ACCEL] = FENCE_ALL;
            }
        }
        // (No encoder: the fences taken are put back for the next encoder to wait on.)
        None => {
            for (now, was) in run.fence_pending.iter_mut().zip(before) {
                *now |= was & wait_mask;
            }
        }
    }
}

struct Made {
    va: u64,
    home: Arc<RtBlasEntry>,
    compact: Accel,
    compacted: u64,
}

fn allocate(host: &Host, jobs: Vec<(u64, Arc<RtBlasEntry>, u64)>) -> Vec<Made> {
    let mut made = Vec::with_capacity(jobs.len());
    for (va, home, compacted) in jobs {
        match host
            .device
            .newAccelerationStructureWithSize(compacted as usize)
        {
            Some(a) => made.push(Made {
                va,
                home,
                compact: Shared(a),
                compacted,
            }),
            None => add(X_ALLOC_FAILED, 1),
        }
    }
    made
}

/// The copies and the swap, on `commands`; `Some(signaled out)` when encoded, `None` when no
/// encoder could be made (nothing swapped: the homes keep sharing).
fn encode_compactions_on(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    wait: &[Retained<ProtocolObject<dyn MTLFence>>],
    out: Option<&ProtocolObject<dyn MTLFence>>,
    made: Vec<Made>,
    frame: u32,
) -> Option<bool> {
    let Some(enc) = super::super::gputime::accel_encoder(commands, "blas compact") else {
        add(X_NO_ENCODER, made.len() as u64);
        return None;
    };
    for f in wait {
        enc.waitForFence(f);
    }
    for m in &made {
        enc.copyAndCompactAccelerationStructure_toAccelerationStructure(&m.home.accel, &m.compact);
    }
    let mut signaled = false;
    if let Some(f) = out {
        enc.updateFence(f);
        signaled = true;
    }
    enc.endEncoding();
    swap(made, frame);
    Some(signaled)
}

/// Points each home still holding the entry the copy made at its compact structure; the entry it
/// held goes to the graveyard (its full structure lives on in its other holders).
fn swap(made: Vec<Made>, frame: u32) {
    let mut retired = Vec::new();
    let mut done = Vec::new();
    {
        let mut sc = scenes().lock().unwrap_or_else(|e| e.into_inner());
        for m in made {
            if !sc.blas.get(&m.va).is_some_and(|e| Arc::ptr_eq(e, &m.home)) {
                // (Replaced between the check and now: the copy is encoded and harmless; its
                // structure goes when the command buffer that holds it is done.)
                add(X_RACED, 1);
                continue;
            }
            let h = &m.home;
            let full = h.accel.size() as u64;
            let entry = Arc::new(RtBlasEntry {
                va: h.va,
                byte_span: h.byte_span,
                accel: m.compact.clone(),
                allow_update: h.allow_update,
                geom_topo: h.geom_topo.clone(),
                built_frame: h.built_frame,
                last_tlas_frame: AtomicU64::new(h.last_tlas_frame.load(Ordering::Relaxed)),
            });
            if let Some(old) = sc.blas.insert(m.va, entry) {
                retired.push(RetiredRt::Blas(old));
            }
            done.push((
                Retained::as_ptr(&m.compact.0) as *const () as usize,
                full.saturating_sub(m.compacted),
            ));
        }
    }
    bury_rt(retired, u64::from(frame));
    if !done.is_empty() {
        let mut st = state();
        for &(ptr, saved) in &done {
            add(X_DONE, 1);
            add(X_SAVED, saved);
            if st.compact_objects.len() < MAX_MEASURES {
                st.compact_objects.insert(ptr);
            }
        }
    }
}

// ---- the report ----

/// The switch's part of the `rt-metal` line ("" when off).
pub(super) fn line(frame: u64) -> String {
    let m = mode();
    if m == Mode::Off {
        return String::new();
    }
    // (address, entry, structure, its bytes) of every live bottom level; the registry's lock first,
    // then this module's, never the other way round.
    let live: Vec<(u64, usize, usize, u64)> = {
        let sc = scenes().lock().unwrap_or_else(|e| e.into_inner());
        sc.blas
            .iter()
            .map(|(&va, e)| {
                (
                    va,
                    Arc::as_ptr(e) as usize,
                    Retained::as_ptr(&e.accel.0) as *const () as usize,
                    e.accel.size() as u64,
                )
            })
            .collect()
    };
    let mut st = state();
    harvest(&mut st, frame);
    // Each structure once: 0 compact (made here), 1 measured static, 2 measured updateable, 3 other.
    let mut kind: HashMap<usize, (u8, u64, u64)> = HashMap::with_capacity(live.len());
    for &(va, entry, accel, bytes) in &live {
        let k = if st.compact_objects.contains(&accel) {
            (0, bytes, bytes)
        } else if let Some(me) = st
            .measures
            .get(&va)
            .filter(|me| me.entry.as_ptr() as usize == entry)
        {
            (if me.allow_update { 2 } else { 1 }, bytes, me.compacted)
        } else {
            (3, bytes, bytes)
        };
        kind.entry(accel)
            .and_modify(|old| {
                if k.0 < old.0 {
                    *old = k
                }
            })
            .or_insert(k);
    }
    let live_objects: HashSet<usize> = kind.keys().copied().collect();
    st.compact_objects.retain(|p| live_objects.contains(p));
    let mut sum = [(0u64, 0u64, 0u64); 4];
    for &(k, full, compacted) in kind.values() {
        let s = &mut sum[k as usize];
        s.0 += 1;
        s.1 += full;
        s.2 += compacted;
    }
    let all_mb: u64 = sum.iter().map(|s| s.1).sum::<u64>() >> 20;
    let mb = |b: u64| b >> 20;
    let in_flight = st.queries.len();
    let pending = st.pending.len();
    drop(st);
    format!(
        "; compact[{}] measured static={} ({} -> {} MB) updateable={} ({} -> {} MB) in_flight={in_flight} failed={} abandoned={} bad={} table_full={}; not measured: refit={} empty={} no_slot={} no_buffer={}; copies={} now={} later={} done_later={} pending={pending} superseded={} expired={} lost={}; shared: not_measured={} changed={} updateable_not_ready={} updateable_off={} no_gain={} bad_size={} pending_full={} other_mode={}; compacted={} saved={} MB alloc_failed={} raced={} no_encoder={}; live structures {} = {all_mb} MB: compact {} ({} MB), measured static {} ({} -> {} MB), measured updateable {} ({} -> {} MB), unmeasured {} ({} MB)",
        m.name(),
        get(M_STATIC),
        mb(get(B_FULL_S)),
        mb(get(B_COMPACT_S)),
        get(M_UPDATEABLE),
        mb(get(B_FULL_U)),
        mb(get(B_COMPACT_U)),
        get(M_FAILED),
        get(M_ABANDONED),
        get(M_BAD),
        get(M_TABLE_FULL),
        get(Q_REFIT),
        get(Q_EMPTY),
        get(Q_NO_SLOT),
        get(Q_NO_BUFFER),
        get(C_COPIES),
        get(C_NOW),
        get(C_LATER),
        get(P_DONE),
        get(P_SUPERSEDED),
        get(P_EXPIRED),
        get(P_LOST),
        get(C_NOT_MEASURED),
        get(C_CHANGED),
        get(C_UPD_NOT_READY),
        get(C_UPD_OFF),
        get(C_NO_GAIN),
        get(C_BAD_SIZE),
        get(C_PENDING_FULL),
        get(C_OTHER_MODE),
        get(X_DONE),
        mb(get(X_SAVED)),
        get(X_ALLOC_FAILED),
        get(X_RACED),
        get(X_NO_ENCODER),
        kind.len(),
        sum[0].0,
        mb(sum[0].1),
        sum[1].0,
        mb(sum[1].1),
        mb(sum[1].2),
        sum[2].0,
        mb(sum[2].1),
        mb(sum[2].2),
        sum[3].0,
        mb(sum[3].1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::buffers::Views;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLLanguageVersion,
        MTLLibrary, MTLResourceUsage, MTLSize,
    };

    /// A registry entry over a fresh (empty) structure: for the bookkeeping, which only compares entries.
    fn entry(host: &Host, va: u64, allow_update: bool) -> Arc<RtBlasEntry> {
        Arc::new(RtBlasEntry {
            va,
            byte_span: 256,
            accel: Shared(host.device.newAccelerationStructureWithSize(256).unwrap()),
            allow_update,
            geom_topo: Vec::new(),
            built_frame: 0,
            last_tlas_frame: AtomicU64::new(0),
        })
    }

    fn query(slot: u32, va: u64, e: &Arc<RtBlasEntry>, full: u64, frame: u64) -> Query {
        Query {
            slot,
            cmd: None,
            va,
            entry: Arc::downgrade(e),
            full,
            allow_update: e.allow_update,
            frame,
        }
    }

    #[test]
    fn rt_compact_switch_values() {
        assert_eq!(parse_mode(""), Some(Mode::Off));
        assert_eq!(parse_mode("0"), Some(Mode::Off));
        assert_eq!(parse_mode(" count "), Some(Mode::Count));
        assert_eq!(parse_mode("static"), Some(Mode::Static));
        assert_eq!(parse_mode("1"), Some(Mode::On));
        assert_eq!(parse_mode("2"), None);
        assert!(!Mode::Count.acts() && Mode::Static.acts() && Mode::On.acts());
    }

    #[test]
    fn rt_compact_slots_are_bounded_and_given_back() {
        let mut st = State::default();
        let taken: Vec<u32> = (0..SLOTS).map(|_| st.take_slot().unwrap()).collect();
        assert_eq!(taken.iter().copied().collect::<HashSet<_>>().len(), SLOTS);
        assert!(taken.iter().all(|&s| (s as usize) < SLOTS));
        assert_eq!(st.take_slot(), None, "no slot past the bound");
        st.give_slot(17);
        assert_eq!(st.take_slot(), Some(17));
        assert_eq!(st.take_slot(), None);
    }

    #[test]
    fn rt_compact_decisions() {
        let measured = Known::Measured {
            full: 4096,
            compacted: 1024,
        };
        assert_eq!(decide(measured, false, Mode::On, 0), Decision::Now(1024));
        assert_eq!(
            decide(measured, true, Mode::On, 0),
            Decision::Now(1024),
            "updateable, measured on its current state"
        );
        assert_eq!(
            decide(measured, true, Mode::Static, 0),
            Decision::Share(Skip::UpdateableOff)
        );
        assert_eq!(
            decide(measured, false, Mode::Count, 0),
            Decision::Now(1024),
            "count says what 1 would do"
        );
        assert_eq!(decide(Known::InFlight, false, Mode::On, 0), Decision::Later);
        assert_eq!(
            decide(Known::InFlight, false, Mode::On, MAX_PENDING),
            Decision::Share(Skip::PendingFull)
        );
        assert_eq!(
            decide(Known::InFlight, true, Mode::On, 0),
            Decision::Share(Skip::UpdateableNotReady),
            "updateable: never later"
        );
        assert_eq!(
            decide(Known::Changed, false, Mode::On, 0),
            Decision::Share(Skip::Changed)
        );
        assert_eq!(
            decide(Known::Unknown, false, Mode::On, 0),
            Decision::Share(Skip::NotMeasured)
        );
        assert_eq!(
            decide(
                Known::Measured {
                    full: 4096,
                    compacted: 4096
                },
                false,
                Mode::On,
                0
            ),
            Decision::Share(Skip::NoGain)
        );
        assert_eq!(
            decide(
                Known::Measured {
                    full: 4096,
                    compacted: 0
                },
                false,
                Mode::On,
                0
            ),
            Decision::Share(Skip::BadSize)
        );
        assert_eq!(
            decide(
                Known::Measured {
                    full: 4096,
                    compacted: 8192
                },
                false,
                Mode::On,
                0
            ),
            Decision::Share(Skip::BadSize)
        );
    }

    #[test]
    fn rt_compact_harvest_never_gives_up_a_committed_slot() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let e = entry(host, 0x1000, false);
        let mut st = State::default();
        let slots: Vec<u32> = (0..4).map(|_| st.take_slot().unwrap()).collect();
        // 0 done, 1 failed, 2 committed long ago and still running, 3 never committed long ago.
        for (i, &s) in slots.iter().enumerate() {
            st.queries
                .push(query(s, 0x1000 + i as u64 * 0x100, &e, 8192, 10));
        }
        let free_before = st.free.len();
        let status = |q: &Query| match q.va {
            0x1000 => QState::Done,
            0x1100 => QState::Failed,
            0x1200 => QState::Waiting,
            _ => QState::NotCommitted,
        };
        // Young: the uncommitted one is kept too.
        st.harvest_with(20, status, |_| 2048);
        assert_eq!(st.queries.len(), 2);
        assert_eq!(st.free.len(), free_before + 2);
        assert_eq!(
            st.measures.get(&0x1000).map(|m| (m.full, m.compacted)),
            Some((8192, 2048))
        );
        assert!(
            !st.measures.contains_key(&0x1100),
            "a failed command buffer measures nothing"
        );
        // Old: only the uncommitted one is given up; the committed one keeps its slot however long.
        st.harvest_with(10 + ABANDON_FRAMES, status, |_| 2048);
        assert_eq!(st.queries.len(), 1);
        assert_eq!(st.queries[0].va, 0x1200);
        assert_eq!(st.free.len(), free_before + 3);
        // A size Metal could not have given (0, or more than built) is not kept.
        let s = st.take_slot().unwrap();
        st.queries.push(query(s, 0x2000, &e, 8192, 30));
        st.harvest_with(
            31,
            |q| {
                if q.va == 0x2000 {
                    QState::Done
                } else {
                    QState::Waiting
                }
            },
            |_| 9000,
        );
        assert!(!st.measures.contains_key(&0x2000));
    }

    #[test]
    fn rt_compact_known_follows_the_entry() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let built = entry(host, 0x5000, false);
        let rebuilt = entry(host, 0x5000, false);
        let mut st = State::default();
        st.measures.insert(
            0x5000,
            Measure {
                entry: Arc::downgrade(&built),
                full: 8192,
                compacted: 2048,
                allow_update: false,
            },
        );
        assert_eq!(
            st.known(0x5000, Arc::as_ptr(&built)),
            Known::Measured {
                full: 8192,
                compacted: 2048
            }
        );
        assert_eq!(
            st.known(0x5000, Arc::as_ptr(&rebuilt)),
            Known::Changed,
            "a later state of the address"
        );
        assert_eq!(st.known(0x6000, Arc::as_ptr(&built)), Known::Unknown);
        let s = st.take_slot().unwrap();
        st.queries.push(query(s, 0x5000, &rebuilt, 8192, 1));
        assert_eq!(st.known(0x5000, Arc::as_ptr(&rebuilt)), Known::InFlight);
    }

    #[test]
    fn rt_compact_pending_settles_only_on_an_unchanged_home() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let src = entry(host, 0x7000, false);
        let src_other = entry(host, 0x7100, false);
        let home_ok = entry(host, 0x8000, false);
        let home_gone = entry(host, 0x8100, false);
        let home_wait = entry(host, 0x8200, false);
        let home_old = entry(host, 0x8300, false);
        let home_lost = entry(host, 0x8400, false);
        let mut st = State::default();
        st.measures.insert(
            0x7000,
            Measure {
                entry: Arc::downgrade(&src),
                full: 8192,
                compacted: 2048,
                allow_update: false,
            },
        );
        let s = st.take_slot().unwrap();
        st.queries.push(query(s, 0x7100, &src_other, 8192, 100));
        let p =
            |home: &Arc<RtBlasEntry>, src_va: u64, src: &Arc<RtBlasEntry>, frame: u64| Pending {
                dst_va: home.va,
                dst: Arc::downgrade(home),
                src_va,
                src: Arc::downgrade(src),
                frame,
            };
        let rebuilt = entry(host, 0x7000, false);
        let pending = vec![
            p(&home_ok, 0x7000, &src, 100),
            p(&home_gone, 0x7000, &src, 100),
            p(&home_wait, 0x7100, &src_other, 100),
            p(&home_old, 0x7100, &src_other, 0),
            p(&home_lost, 0x7000, &rebuilt, 100),
        ];
        let current = |q: &Pending| {
            [&home_ok, &home_wait, &home_old, &home_lost]
                .into_iter()
                .find(|h| h.va == q.dst_va)
                .cloned()
        };
        let jobs = st.settle_pending(pending, PENDING_FRAMES + 50, current);
        assert_eq!(jobs.len(), 1);
        assert_eq!((jobs[0].0, jobs[0].2), (0x8000, 2048));
        assert!(Arc::ptr_eq(&jobs[0].1, &home_ok));
        // Kept: only the one whose size is still coming and that is young.
        assert_eq!(st.pending.len(), 1);
        assert_eq!(st.pending[0].dst_va, 0x8200);
    }

    #[test]
    fn rt_compact_measures_are_bounded() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let live = entry(host, 0x9000, false);
        let mut st = State::default();
        for i in 0..MAX_MEASURES as u64 {
            st.measures.insert(
                0x10_0000 + i,
                Measure {
                    entry: Weak::new(),
                    full: 8192,
                    compacted: 2048,
                    allow_update: false,
                },
            );
        }
        // One gone structure a pending compaction still waits for is kept through the pruning.
        st.pending.push(Pending {
            dst_va: 1,
            dst: Weak::new(),
            src_va: 0x10_0000,
            src: Weak::new(),
            frame: 0,
        });
        let s = st.take_slot().unwrap();
        st.queries.push(query(s, 0x9000, &live, 8192, 1));
        st.harvest_with(2, |_| QState::Done, |_| 1024);
        assert_eq!(
            st.measures.len(),
            2,
            "gone structures pruned, the waited-for one kept, the new one in"
        );
        assert!(st.measures.contains_key(&0x10_0000) && st.measures.contains_key(&0x9000));
    }

    // ---- on the GPU ----

    fn blas_build(
        dest_va: u64,
        verts: &[[f32; 3]; 3],
        idx: &[u32; 3],
        flags: u32,
        post_va: u64,
    ) -> RtBuild {
        RtBuild {
            dest_va,
            source_va: 0,
            kind: 1,
            flags,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![super::super::RtGeometrySpec {
                kind: 0,
                flags: 1,
                transform_va: 0,
                index_format: 42,
                vertex_format: 6,
                index_count: 3,
                vertex_count: 3,
                index_va: idx.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: vec![super::super::RtPostbuild {
                dest_va: post_va,
                info_type: 0,
            }],
        }
    }

    fn tlas_build(dest_va: u64, inst: &[u8; 64]) -> RtBuild {
        RtBuild {
            dest_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: inst.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        }
    }

    fn instance(blas_va: u64) -> [u8; 64] {
        let mut b = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            b[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        b[48..52].copy_from_slice(&0xff00_0001u32.to_le_bytes());
        b[52..56].copy_from_slice(&0x0500_0000u32.to_le_bytes());
        b[56..64].copy_from_slice(&blas_va.to_le_bytes());
        b
    }

    /// What the title's COMPACT copy does in `encode_copy`, without a run: the home first shares the
    /// source's structure, then is compacted on `commands` when its size is in.
    fn copy(
        host: &Host,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        dst: u64,
        src: u64,
        frame: u32,
    ) -> Option<u64> {
        let now = {
            let mut sc = scenes().lock().unwrap();
            let e = sc.blas.get(&src).cloned().unwrap();
            let home = Arc::new(RtBlasEntry {
                va: dst,
                byte_span: e.byte_span,
                accel: e.accel.clone(),
                allow_update: e.allow_update,
                geom_topo: e.geom_topo.clone(),
                built_frame: frame,
                last_tlas_frame: AtomicU64::new(u64::from(frame)),
            });
            let now =
                on_copy(COPY_MODE_COMPACT, src, &e, dst, &home, frame).map(|b| (home.clone(), b));
            sc.blas.insert(dst, home);
            now
        };
        let (home, bytes) = now?;
        let made = allocate(host, vec![(dst, home, bytes)]);
        encode_compactions_on(commands, &[], None, made, frame).unwrap();
        Some(bytes)
    }

    /// The distance along +Z from (0.25, 0.25, 0) to what the top level at `tlas_va` holds (-1: nothing).
    fn trace(
        host: &Host,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        tlas_va: u64,
        out: &ProtocolObject<dyn MTLBuffer>,
        at: usize,
    ) {
        let src = r#"
        #include <metal_stdlib>
        #include <metal_raytracing>
        using namespace metal;
        using namespace metal::raytracing;
        kernel void compact_probe(instance_acceleration_structure scene [[buffer(0)]], device float *out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
            intersector<triangle_data, instancing> inter;
            inter.set_triangle_cull_mode(triangle_cull_mode::none);
            auto hit = inter.intersect(ray(float3(0.25f, 0.25f, 0.0f), float3(0, 0, 1), 0.0f, 100.0f), scene, 0xffu);
            out[tid] = hit.type == intersection_type::triangle ? hit.distance : -1.0f;
        }
        "#;
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .unwrap();
        let pso = host
            .device
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("compact_probe"))
                    .unwrap(),
            )
            .unwrap();
        let tlas = super::super::get_tlas(tlas_va).unwrap();
        let enc = commands.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&tlas.accel), 0);
            enc.setBuffer_offset_atIndex(Some(out), at * 4, 1);
        }
        for blas in &tlas.referenced_blases {
            enc.useResource_usage(ProtocolObject::from_ref(&**blas), MTLResourceUsage::Read);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
    }

    fn ptr(a: &Accel) -> usize {
        Retained::as_ptr(&a.0) as *const () as usize
    }

    #[test]
    fn rt_compact_copy_gets_a_compact_structure_that_traces_the_same() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        TEST_MODE.with(|t| t.set(Some(Mode::On)));
        let mut mem = vec![0u8; 8 * 4096];
        let base = mem.as_mut_ptr() as u64;
        let va = |i: usize| base + (i * 4096) as u64;
        let cleanup = || {
            TEST_MODE.with(|t| t.set(None));
            for v in (0..8).map(va) {
                super::super::mapping_replaced(v as usize, 64);
            }
        };
        let (src, dst, tlas_full, tlas_compact, post) = (va(0), va(1), va(2), va(3), va(4));
        let (src2, dst2, tlas2) = (va(5), va(6), va(7));
        // A mesh big enough for compaction to have something to take.
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]];
        let idx: [u32; 3] = [0, 1, 2];
        let out = host
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();

        // 1) The title's build with its compacted-size request: Metal's size is measured behind it.
        let cmd = host.queue.commandBuffer().unwrap();
        let (mut views, mut scratch) = (Views::default(), Vec::new());
        assert!(
            super::super::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &blas_build(src, &verts, &idx, 0x02, post),
                1
            )
            .is_some()
        );
        let full_entry = super::super::get_blas(src).unwrap();
        assert_eq!(
            state().known(src, Arc::as_ptr(&full_entry)),
            Known::InFlight
        );
        cmd.commit();
        cmd.waitUntilCompleted();
        harvest(&mut state(), 2);
        let Known::Measured { full, compacted } = state().known(src, Arc::as_ptr(&full_entry))
        else {
            panic!("not measured")
        };
        eprintln!("bottom level: {full} bytes built, {compacted} compacted");
        assert_eq!(full, full_entry.accel.size() as u64);
        assert!(compacted > 0 && compacted <= full);

        // 2) A top level over the full structure, then the COMPACT copy, then a top level over the home.
        let inst_full = instance(src);
        let inst_home = instance(dst);
        let cmd = host.queue.commandBuffer().unwrap();
        assert!(
            super::super::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(tlas_full, &inst_full),
                3
            )
            .is_some()
        );
        let got = copy(host, &cmd, dst, src, 3);
        if compacted == full {
            // (Nothing to take: the copy shares as before.)
            assert_eq!(got, None);
            cleanup();
            return;
        }
        assert_eq!(got, Some(compacted));
        assert!(
            super::super::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(tlas_compact, &inst_home),
                3
            )
            .is_some()
        );
        trace(host, &cmd, tlas_full, &out, 0);
        trace(host, &cmd, tlas_compact, &out, 1);
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        let d = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<f32>(), 2) };
        assert!(
            (d[0] - 2.0).abs() < 1e-3 && (d[1] - 2.0).abs() < 1e-3,
            "full {} compact {}",
            d[0],
            d[1]
        );

        let home = super::super::get_blas(dst).unwrap();
        assert_eq!(
            home.accel.size() as u64,
            compacted,
            "the home holds a structure of the compacted size"
        );
        assert_ne!(ptr(&home.accel), ptr(&full_entry.accel));
        assert_eq!(
            ptr(&super::super::get_blas(src).unwrap().accel),
            ptr(&full_entry.accel),
            "the source keeps its own"
        );
        let t_full = super::super::get_tlas(tlas_full).unwrap();
        let t_home = super::super::get_tlas(tlas_compact).unwrap();
        assert!(
            t_full
                .referenced_blases
                .iter()
                .any(|b| ptr(b) == ptr(&full_entry.accel)),
            "the top level built before keeps the full one"
        );
        assert!(
            t_home
                .referenced_blases
                .iter()
                .any(|b| ptr(b) == ptr(&home.accel)),
            "the one built after names the compact one"
        );

        // 3) A copy whose size is not in yet: the home shares, and is compacted later on.
        let cmd_build = host.queue.commandBuffer().unwrap();
        assert!(
            super::super::encode_build_on(
                host,
                &cmd_build,
                &mut views,
                &mut scratch,
                &blas_build(src2, &verts, &idx, 0x02, post),
                4
            )
            .is_some()
        );
        let cmd = host.queue.commandBuffer().unwrap();
        assert_eq!(copy(host, &cmd, dst2, src2, 4), None, "size not in: shares");
        let shared = super::super::get_blas(dst2).unwrap();
        assert_eq!(
            ptr(&shared.accel),
            ptr(&super::super::get_blas(src2).unwrap().accel)
        );
        assert!(
            take_ready(5).is_empty(),
            "the build has not run: nothing yet"
        );
        cmd_build.commit();
        cmd_build.waitUntilCompleted();
        let jobs = take_ready(6);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].0, dst2);
        let made = allocate(host, jobs);
        encode_compactions_on(&cmd, &[], None, made, 6).unwrap();
        let inst2 = instance(dst2);
        assert!(
            super::super::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(tlas2, &inst2),
                6
            )
            .is_some()
        );
        trace(host, &cmd, tlas2, &out, 2);
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        let d = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<f32>(), 3) };
        assert!((d[2] - 2.0).abs() < 1e-3, "compacted later: {}", d[2]);
        let home2 = super::super::get_blas(dst2).unwrap();
        assert_ne!(ptr(&home2.accel), ptr(&shared.accel));
        assert!((home2.accel.size() as u64) < full);

        // 4) An updateable source refitted since it was measured is left sharing.
        let refit_src = va(5);
        let cmd = host.queue.commandBuffer().unwrap();
        assert!(
            super::super::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &blas_build(refit_src, &verts, &idx, 0x03, post),
                7
            )
            .is_some()
        );
        cmd.commit();
        cmd.waitUntilCompleted();
        harvest(&mut state(), 8);
        let refit = RtBuild {
            flags: 0x20 | 0x03,
            source_va: refit_src,
            ..blas_build(refit_src, &verts, &idx, 0x03, 0)
        };
        let cmd = host.queue.commandBuffer().unwrap();
        assert!(
            super::super::encode_build_on(host, &cmd, &mut views, &mut scratch, &refit, 8)
                .is_some()
        );
        assert_eq!(
            copy(host, &cmd, va(6), refit_src, 8),
            None,
            "refitted since measured: shares"
        );
        cmd.commit();
        cmd.waitUntilCompleted();

        cleanup();
        drop((scratch, mem));
    }
}
