//! What the backend did, counted, and said once a second (not per draw).

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use super::pipeline::Kind;
use super::record::Call;

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        /// Counters since the process started; the summary line shows what
        /// each gained since the line before.
        #[allow(non_snake_case)]
        pub(crate) struct Counters { $(pub(crate) $name: AtomicU64,)* }
        pub(crate) static C: Counters = Counters { $($name: AtomicU64::new(0),)* };
        const NAMES: &[&str] = &[$(stringify!($name),)*];
        fn snapshot() -> Vec<u64> { vec![$(C.$name.load(Relaxed),)*] }
    };
}

counters!(
    frames,
    presented,
    interpolated,
    submissions,
    lists,
    ops,
    command_buffers,
    passes,
    draw_passes,
    compute_passes,
    heap_syncs,
    heap_sync_micros,
    heap_pieces_micros,
    heap_scan_micros,
    heap_scan_find_micros,
    submissions_behind,
    behind_drains,
    behind_drain_micros,
    runner_submissions,
    runner_drains,
    runner_drain_micros,
    heap_written_micros,
    heap_kept_micros,
    kept_look_micros,
    heap_resident_micros,
    rectangles_expanded,
    rectangles_as_triangles,
    indirect_commands,
    indirect_counts_read,
    indirect_flushes,
    indirect_records,
    indirect_records_empty,
    indirect_records_invalid,
    indirect_mesh_not_along_x,
    indirect_instances_clamped,
    indirect_records_on_gpu,
    indirect_clamp_dispatches,
    splits,
    in_flight_waits,
    draw_wait_micros,
    root_views_copied,
    residency_commits,
    heap_scan_changed,
    heap_scan_left_to_tables,
    residency_commit_micros,
    copies_memory_on_gpu,
    compute_waited_micros,
    exec_micros,
    exec_cpu_micros,
    exec_fast_micros,
    exec_slow_micros,
    exec_fast_instructions,
    exec_slow_instructions,
    exec_fast_cycles,
    exec_slow_cycles,
    bind_micros,
    bind_calls,
    bind_prelude_nanos,
    bind_tables_nanos,
    bind_walk_nanos,
    bind_table_entries,
    bind_memo_hits,
    bind_heap_nanos,
    bind_args_nanos,
    bind_set_nanos,
    bind_resident_calls,
    bind_same_hits,
    bind_args_user_entries,
    bind_args_root_views,
    bind_args_null_slot_nanos,
    bind_args_null_slot_searches,
    bind_args_view_address_nanos,
    bind_args_note_nanos,
    heap_syncs_reused,
    wait_micros,
    gpu_micros,
    kernel_micros,
    state_micros,
    upload_micros,
    clears_color,
    concurrent_barriers,
    clears_depth,
    clears_of_rects,
    clears_of_rects_not_run,
    clears_without_texture,
    clears_unordered,
    target_sets,
    targets_without_texture,
    copies_memory,
    copies_memory_bytes,
    copies_memory_failed,
    copies_texture_to_texture,
    copies_between_formats,
    copies_memory_to_texture,
    copies_texture_to_memory,
    copies_not_run,
    resolves,
    resolves_not_run,
    writes,
    unsupported,
    waits_unmet,
    waits_waited_for,
    submissions_held,
    waits_given_up,
    page_mappings,
    page_mappings_held,
    value_wait_micros,
    queue_waits,
    queue_waits_unmet,
    host_errors,
    // (The overlap counters, kept with `exec::retire::counters_on`: the
    // `Metal overlap` line.)
    behind_cap_waits,
    behind_cap_wait_micros,
    behind_runs_deepest,
    title_between_micros,
    title_execute_micros,
    title_released_micros,
    title_present_micros,
    present_drawable_micros,
    present_drain_full_frames,
    settle_cpu_micros,
    in_flight_status_asks,
    dont_care_color,
    dont_care_depth,
    dont_care_stencil,
    textures_gpu_optimized,
);

pub(crate) fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Relaxed);
}

/// Draws and dispatches recorded, by pipeline kind and by call kind; those
/// of them that ran; and the others by why they did not.
static CALLS: [[AtomicU64; 6]; 6] = [const { [const { AtomicU64::new(0) }; 6] }; 6];
static RAN: [[AtomicU64; 6]; 6] = [const { [const { AtomicU64::new(0) }; 6] }; 6];
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// What became of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome<'a> {
    /// Encoded for the GPU with the title's translated shaders.
    Ran,
    /// Not run, and why: its pipeline has no host side (the reason its
    /// shaders or pipeline state gave), or the backend does not encode
    /// such a call yet.
    Skipped(&'a str),
}

/// Counts a call; true if it is the first skipped for its reason with
/// its kind of pipeline and call.
pub(crate) fn call(kind: Kind, call: &Call, outcome: Outcome<'_>) -> bool {
    if super::heaps::front_hold::on() {
        super::heaps::front_hold::call_end(match outcome {
            Outcome::Ran => "ran",
            Outcome::Skipped(why) => why,
        });
    }
    CALLS[kind.index()][call.index()].fetch_add(1, Relaxed);
    match outcome {
        Outcome::Ran => {
            RAN[kind.index()][call.index()].fetch_add(1, Relaxed);
            false
        }
        Outcome::Skipped(why) => {
            SKIPPED.fetch_add(1, Relaxed);
            let first = seen(|s| {
                let n = s
                    .skipped
                    .entry((kind, call.name(), why.to_owned()))
                    .or_insert(0);
                *n += 1;
                *n == 1
            });
            if first {
                tracing::warn!(
                    pipeline = kind.name(),
                    call = call.name(),
                    why,
                    "a draw or dispatch is skipped (first of its kind for this reason)"
                );
            }
            first
        }
    }
}

static FRAME_BEGAN: AtomicU64 = AtomicU64::new(0);

fn began() -> Instant {
    static BEGAN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *BEGAN.get_or_init(Instant::now)
}

/// How long ago the last frame was presented.
pub(crate) fn frame_seconds() -> f64 {
    (began().elapsed().as_micros() as u64).saturating_sub(FRAME_BEGAN.load(Relaxed)) as f64 / 1e6
}

/// Within a frame that takes long: where its time went so far, every few
/// seconds (the totals of the run; the lines of a frame differ by what the
/// frame cost).
pub(crate) fn progress() {
    // (Looked at every 64th call: a lock and a clock read per call cost
    // more than the line is worth.)
    static CALLS_SEEN: AtomicU64 = AtomicU64::new(0);
    if call_memo() && CALLS_SEEN.fetch_add(1, Relaxed) % 64 != 0 {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if last.is_some_and(|at| now.duration_since(at).as_secs() < 4) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    if first {
        return;
    }
    let ms = |c: &AtomicU64| c.load(Relaxed) / 1000;
    let (draws, dispatches) = calls_total();
    tracing::info!(
        frame = C.frames.load(Relaxed),
        submissions = C.submissions.load(Relaxed),
        ops = C.ops.load(Relaxed),
        draws,
        dispatches,
        skipped = SKIPPED.load(Relaxed),
        command_buffers = C.command_buffers.load(Relaxed),
        lists_ms = ms(&C.exec_micros),
        lists_cpu_ms = ms(&C.exec_cpu_micros),
        binding_ms = ms(&C.bind_micros),
        bind_timers = super::g0::bind_timers_said(),
        heap_sync_ms = ms(&C.heap_sync_micros),
        heap_syncs = C.heap_syncs.load(Relaxed),
        heap_pieces_ms = ms(&C.heap_pieces_micros),
        heap_scan_ms = ms(&C.heap_scan_micros),
        heap_scan_find_ms = ms(&C.heap_scan_find_micros),
        heap_scan_changed = C.heap_scan_changed.load(Relaxed),
        heap_written_ms = ms(&C.heap_written_micros),
        heap_kept_ms = ms(&C.heap_kept_micros),
        kept_look_ms = ms(&C.kept_look_micros),
        kept_textures = super::heaps::HELD.load(Relaxed),
        made_textures = super::heaps::MADE[0].load(Relaxed),
        made_buffers = super::heaps::MADE[1].load(Relaxed),
        made_null = super::heaps::MADE[3].load(Relaxed),
        made_typed = super::heaps::MADE[5].load(Relaxed),
        heap_resident_ms = ms(&C.heap_resident_micros),
        residency_commit_ms = ms(&C.residency_commit_micros),
        residency_leaving = super::heaps::LEAVING_N.load(Relaxed),
        residency_leaving_mb = super::heaps::LEAVING_BYTES.load(Relaxed) >> 20,
        residency_leaving_peak_mb = super::heaps::LEAVING_PEAK_BYTES.load(Relaxed) >> 20,
        residency_leaving_oldest_frames = super::heaps::LEAVING_OLDEST_FRAMES.load(Relaxed),
        residency_leaving_forced = super::heaps::LEAVING_FORCED.load(Relaxed),
        residency_leaving_capped = super::heaps::LEAVING_CAPPED.load(Relaxed),
        gpu_wait_ms = ms(&C.wait_micros),
        submissions_behind = C.submissions_behind.load(Relaxed),
        behind_drains = C.behind_drains.load(Relaxed),
        behind_drain_ms = ms(&C.behind_drain_micros),
        runner_submissions = C.runner_submissions.load(Relaxed),
        runner_drains = C.runner_drains.load(Relaxed),
        runner_drain_ms = ms(&C.runner_drain_micros),
        of_which_gpu_ran_ms = ms(&C.gpu_micros),
        scheduling_ms = ms(&C.kernel_micros),
        compute_pipelines_waited_ms = ms(&C.compute_waited_micros),
        pipeline_states_ms = ms(&C.state_micros),
        pipeline_archive_hits = super::archive::HITS.load(Relaxed),
        pipeline_archive_misses = super::archive::MISSES.load(Relaxed),
        pipeline_archive_writes = super::archive::WRITES.load(Relaxed),
        uploads_ms = ms(&C.upload_micros),
        submissions_held = C.submissions_held.load(Relaxed),
        value_waits_met_by_waiting = C.waits_waited_for.load(Relaxed),
        value_waits_unmet = C.waits_unmet.load(Relaxed),
        waits_given_up = C.waits_given_up.load(Relaxed),
        page_mappings = C.page_mappings.load(Relaxed),
        page_mappings_held = C.page_mappings_held.load(Relaxed),
        value_wait_ms = ms(&C.value_wait_micros),
        bvh_directory = %super::directory::progress(),
        queue_waits = C.queue_waits.load(Relaxed),
        queue_waits_unmet = C.queue_waits_unmet.load(Relaxed),
        indirect_flushes = C.indirect_flushes.load(Relaxed),
        splits = C.splits.load(Relaxed),
        in_flight_waits = C.in_flight_waits.load(Relaxed),
        draw_wait_ms = C.draw_wait_micros.load(Relaxed) / 1000,
        root_views_copied = C.root_views_copied.load(Relaxed),
        indirect_on_gpu = C.indirect_records_on_gpu.load(Relaxed),
        clamp_dispatches = C.indirect_clamp_dispatches.load(Relaxed),
        indirect_records = C.indirect_records.load(Relaxed),
        indirect_empty = C.indirect_records_empty.load(Relaxed),
        indirect_invalid = C.indirect_records_invalid.load(Relaxed),
        jobs_waiting = super::pipeline::jobs_waiting(),
        "Metal progress (totals of the run so far)"
    );
    // The pipelines' first draws (`XH_GPU_DRAWN_LIST`, `XH_GPU_FIRST_DRAW_ASYNC`,
    // `XH_GPU_URGENT_BOOST`, or `XH_GPU_FIRST_DRAW_STATS=1` alone): a line of its own.
    super::drawn::stats_line();
    // The system and bandwidth switches' own counts (`XH_GPU_DONT_CARE_STORE`,
    // `XH_GPU_OPTIMIZE_TEX`, `XH_WORKGROUP`): a line of its own, only with one of them on.
    if super::draw::dont_care_store_on()
        || super::detile::optimize_tex_on()
        || xenora_host::services::thread::workgroup::on()
    {
        tracing::info!(
            frame = C.frames.load(Relaxed),
            dont_care_color = C.dont_care_color.load(Relaxed),
            dont_care_depth = C.dont_care_depth.load(Relaxed),
            dont_care_stencil = C.dont_care_stencil.load(Relaxed),
            textures_gpu_optimized = C.textures_gpu_optimized.load(Relaxed),
            untracked_buffers = super::untracked_buffers(),
            workgroup = %xenora_host::services::thread::workgroup::counts(),
            "Metal sysbw (totals of the run so far)"
        );
    }
    // Where a frame's wait for the GPU goes with the present's wait off, and
    // what waits to be given back (`exec::retire`): a line of its own, only
    // with the overlap switches on (the progress line above is as before).
    if super::exec::retire::counters_on() {
        use super::exec::retire;
        tracing::info!(
            frame = C.frames.load(Relaxed),
            behind_drains = C.behind_drains.load(Relaxed),
            behind_drain_ms = ms(&C.behind_drain_micros),
            present_full_drains = C.present_drain_full_frames.load(Relaxed),
            behind_cap_waits = C.behind_cap_waits.load(Relaxed),
            behind_cap_wait_ms = ms(&C.behind_cap_wait_micros),
            behind_runs_deepest = C.behind_runs_deepest.load(Relaxed),
            title_between_ms = ms(&C.title_between_micros),
            title_execute_ms = ms(&C.title_execute_micros),
            title_released_ms = ms(&C.title_released_micros),
            title_present_ms = ms(&C.title_present_micros),
            present_drawable_ms = ms(&C.present_drawable_micros),
            lists_ms = ms(&C.exec_micros),
            lists_cpu_ms = ms(&C.exec_cpu_micros),
            lists_cpu_fast_ms = ms(&C.exec_fast_micros),
            lists_cpu_slow_ms = ms(&C.exec_slow_micros),
            lists_fast_instructions_m = C.exec_fast_instructions.load(Relaxed) / 1_000_000,
            lists_slow_instructions_m = C.exec_slow_instructions.load(Relaxed) / 1_000_000,
            lists_fast_cycles_m = C.exec_fast_cycles.load(Relaxed) / 1_000_000,
            lists_slow_cycles_m = C.exec_slow_cycles.load(Relaxed) / 1_000_000,
            gpu_wait_ms = ms(&C.wait_micros),
            in_flight_waits = C.in_flight_waits.load(Relaxed),
            retired = retire::RETIRED.load(Relaxed),
            retire_released = retire::RELEASED.load(Relaxed),
            retire_longest = retire::LONGEST.load(Relaxed),
            retire_oldest_frames = retire::OLDEST_FRAMES.load(Relaxed),
            retire_check_violations = retire::VIOLATIONS.load(Relaxed),
            retire_ids_named_again = retire::NAMED_AGAIN.load(Relaxed),
            retire_unkeep_waited = retire::UNKEEP_WAITED.load(Relaxed),
            mappings_at_once_under_work = retire::MAPPINGS_UNDER_WORK.load(Relaxed),
            residency_leaving_forced = super::heaps::LEAVING_FORCED.load(Relaxed),
            residency_leaving_capped = super::heaps::LEAVING_CAPPED.load(Relaxed),
            residency_leaving_peak_mb = super::heaps::LEAVING_PEAK_BYTES.load(Relaxed) >> 20,
            settle_cpu_ms = ms(&C.settle_cpu_micros),
            in_flight_status_asks = C.in_flight_status_asks.load(Relaxed),
            ops = C.ops.load(Relaxed),
            "Metal overlap (totals of the run so far)"
        );
        // What the looks at title textures cost on the replay's thread (`uploads_ms`
        // holds the draws' looks, `heap_kept_ms` the kept look's), and what
        // `XH_GPU_PIECEWISE_STRIPES` left out.
        {
            use super::textures::stripes;
            tracing::info!(
                frame = C.frames.load(Relaxed),
                looks_for_draws = stripes::LOOKS[0].load(Relaxed),
                looks_for_draws_ms = ms(&stripes::LOOK_MICROS[0]),
                looks_kept = stripes::LOOKS[1].load(Relaxed),
                looks_kept_ms = ms(&stripes::LOOK_MICROS[1]),
                fingerprinted_mb = super::heaps::cost::FINGERPRINTED.load(Relaxed) >> 20,
                stripe_looks = stripes::STRIPE_LOOKS.load(Relaxed),
                whole_reads_left_out = stripes::WHOLE_SKIPPED.load(Relaxed),
                whole_reads_left_out_mb = stripes::WHOLE_SKIPPED_BYTES.load(Relaxed) >> 20,
                stripes_missed = stripes::MISSED.load(Relaxed),
                uploads_ms = ms(&C.upload_micros),
                heap_kept_ms = ms(&C.heap_kept_micros),
                heap_sync_ms = ms(&C.heap_sync_micros),
                kept_look_parts = %super::heaps::kept_parts::line(),
                whole_looks = %super::textures::fast::line(),
                "Metal texture looks (totals of the run so far)"
            );
        }
    }
    // The per-call binding path by sub-step (`draw.rs` `bind_now`), on a
    // line of its own: nanosecond counters shown in ms.
    let ns = |c: &AtomicU64| c.load(Relaxed) / 1_000_000;
    tracing::info!(
        frame = C.frames.load(Relaxed),
        bind_calls = C.bind_calls.load(Relaxed),
        bind_timers = super::g0::bind_timers_said(),
        bind_prelude_ms = ns(&C.bind_prelude_nanos),
        bind_tables_ms = ns(&C.bind_tables_nanos) + ns(&C.bind_walk_nanos),
        bind_tables_walk_ms = ns(&C.bind_walk_nanos),
        bind_table_entries = C.bind_table_entries.load(Relaxed),
        bind_memo_hits = C.bind_memo_hits.load(Relaxed),
        bind_heap_ms = ns(&C.bind_heap_nanos),
        bind_args_ms = ns(&C.bind_args_nanos),
        bind_set_ms = ns(&C.bind_set_nanos),
        bind_resident_calls = C.bind_resident_calls.load(Relaxed),
        bind_same_hits = C.bind_same_hits.load(Relaxed),
        bind_args_user_entries = C.bind_args_user_entries.load(Relaxed),
        bind_args_root_views = C.bind_args_root_views.load(Relaxed),
        bind_args_null_slot_ms = ns(&C.bind_args_null_slot_nanos),
        bind_args_null_slot_searches = C.bind_args_null_slot_searches.load(Relaxed),
        bind_args_view_address_ms = ns(&C.bind_args_view_address_nanos),
        bind_args_note_ms = ns(&C.bind_args_note_nanos),
        heap_syncs = C.heap_syncs.load(Relaxed),
        heap_syncs_reused = C.heap_syncs_reused.load(Relaxed),
        piece_compactions = super::heaps::PIECE_COMPACTIONS.load(Relaxed),
        piece_compact_slots = super::heaps::PIECE_COMPACT_SLOTS.load(Relaxed),
        piece_compact_ms = ns(&super::heaps::PIECE_COMPACT_NANOS),
        piece_compact_longest = super::heaps::PIECE_COMPACT_LARGEST.load(Relaxed),
        slots_lock_waits = super::heaps::SLOTS_LOCK_WAITS.load(Relaxed),
        slots_lock_wait_ms = ns(&super::heaps::SLOTS_LOCK_WAIT_NANOS),
        "Metal binding (totals of the run so far)"
    );
    super::draw::split::line();
    super::g0::line();
    super::direct::line();
    super::heaps::unified_line();
    super::heaps::view_census::line();
}

/// A pipeline a worker is still making was used: it is new to the counts
/// again when it is used next.
pub(crate) fn pipeline_pending(pipeline: usize) {
    LAST_USED.store(0, Relaxed);
    seen(|s| {
        s.pipelines.remove(&pipeline);
    });
}

/// Draws (of every kind, indirect executions among them) and dispatches
/// recorded so far.
pub(crate) fn calls_total() -> (u64, u64) {
    let of = |c: usize| (0..6).map(|k| CALLS[k][c].load(Relaxed)).sum::<u64>();
    (of(0) + of(1) + of(2) + of(3) + of(5), of(4))
}

#[derive(Default)]
struct Seen {
    /// Pipelines a call used, with their kind.
    pipelines: HashMap<usize, Kind, super::pipeline::FxBuild>,
    /// Pipelines used since the last line.
    lately: HashMap<usize, Kind, super::pipeline::FxBuild>,
    /// Distinct target layouts draws ran with: colour formats and size,
    /// depth format.
    layouts: BTreeMap<String, u64>,
    unsupported: BTreeMap<&'static str, u64>,
    /// Calls not run: pipeline kind, call, reason.
    skipped: BTreeMap<(Kind, &'static str, String), u64>,
    /// Pipelines by kind: those with a host side, and the others by why.
    made: BTreeMap<Kind, usize>,
    not_made: BTreeMap<(Kind, String), usize>,
}
static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn seen<T>(f: impl FnOnce(&mut Seen) -> T) -> T {
    f(SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Seen::default))
}

/// `XH_GPU_CALL_MEMO=0`: the per-call bookkeeping looks everything up
/// every call (as before); by default what the call before looked up is
/// taken again when it is the same (the pipeline used, its pipeline state,
/// its depth-stencil state, the target layout said).
pub(crate) fn call_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_CALL_MEMO").map_or(true, |v| v.trim() != "0"))
}

/// The pipeline the last call used, while it is in both maps of [`Seen`].
static LAST_USED: AtomicUsize = AtomicUsize::new(0);

/// A call used `pipeline`; true the first time.
pub(crate) fn pipeline_used(pipeline: usize, kind: Kind) -> bool {
    if call_memo() && pipeline != 0 && LAST_USED.load(Relaxed) == pipeline {
        return false;
    }
    let first = seen(|s| {
        s.lately.insert(pipeline, kind);
        s.pipelines.insert(pipeline, kind).is_none()
    });
    LAST_USED.store(pipeline, Relaxed);
    first
}

/// A pipeline was first used: whether it has a host side, or why not.
pub(crate) fn pipeline_made(kind: Kind, why_not: Option<String>) {
    seen(|s| match why_not {
        None => *s.made.entry(kind).or_insert(0) += 1,
        Some(why) => *s.not_made.entry((kind, why)).or_insert(0) += 1,
    });
}

/// A graphics call ran with this target layout; logged the first time.
pub(crate) fn layout_used(layout: impl FnOnce() -> String, key: u64) {
    // The key (a hash of the layout) is checked first: the string is only
    // built for a layout not seen before.
    static KEYS: Mutex<Option<std::collections::HashSet<u64, super::pipeline::FxBuild>>> =
        Mutex::new(None);
    if !KEYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(key)
    {
        return;
    }
    let text = layout();
    let n = seen(|s| {
        s.layouts.insert(text.clone(), 1);
        s.layouts.len()
    });
    if n <= 96 {
        tracing::info!(n, layout = %text, "render target layout in use by draws (first draw with it)");
    }
}

pub(crate) fn unsupported(what: &'static str) {
    add(&C.unsupported, 1);
    let first = seen(|s| {
        let n = s.unsupported.entry(what).or_insert(0);
        *n += 1;
        *n == 1
    });
    if first {
        tracing::warn!(
            what,
            "recorded but not run by the Metal backend (first time)"
        );
    }
}

struct Last {
    at: Instant,
    counters: Vec<u64>,
    calls: [[u64; 6]; 6],
    ran: [[u64; 6]; 6],
    skipped: u64,
}
static LAST: Mutex<Option<Last>> = Mutex::new(None);

fn calls_now() -> [[u64; 6]; 6] {
    std::array::from_fn(|k| std::array::from_fn(|c| CALLS[k][c].load(Relaxed)))
}

fn ran_now() -> [[u64; 6]; 6] {
    std::array::from_fn(|k| std::array::from_fn(|c| RAN[k][c].load(Relaxed)))
}

fn by_kind(calls: &[[u64; 6]; 6], before: &[[u64; 6]; 6]) -> String {
    let mut out = Vec::new();
    for kind in Kind::ALL {
        let n: u64 = (0..6)
            .map(|c| calls[kind.index()][c] - before[kind.index()][c])
            .sum();
        if n > 0 {
            out.push(format!("{} {n}", kind.name()));
        }
    }
    if out.is_empty() {
        "none".to_owned()
    } else {
        out.join(", ")
    }
}

fn by_call(calls: &[[u64; 6]; 6], before: &[[u64; 6]; 6]) -> String {
    let mut out = Vec::new();
    for (c, name) in Call::NAMES.iter().enumerate() {
        let n: u64 = (0..6).map(|k| calls[k][c] - before[k][c]).sum();
        if n > 0 {
            out.push(format!("{name} {n}"));
        }
    }
    if out.is_empty() {
        "none".to_owned()
    } else {
        out.join(", ")
    }
}

/// Present-to-present times in tenths of a millisecond: of the front-end
/// (menus, videos, loading) and of the world; and the longest since the
/// last summary line.
static FRAME_TIMES: Mutex<(Vec<u32>, Vec<u32>, Option<Instant>, u32)> =
    Mutex::new((Vec::new(), Vec::new(), None, 0));

/// Latest present-to-present interval in microseconds (lock-free read for HUD).
static LAST_FRAME_US: AtomicU64 = AtomicU64::new(0);

/// Lightweight snapshot of live GPU/frame telemetry for the window title bar HUD.
#[derive(Clone, Copy, Default, Debug)]
pub struct HudSnapshot {
    pub frames: u64,
    pub presented: u64,
    pub interpolated: u64,
    pub last_frame_us: u64,
    pub gpu_micros: u64,
    pub vram_bytes: u64,
    pub vram_budget_bytes: u64,
    pub textures_bytes: u64,
}

/// Lock-free telemetry snapshot (safe to call from the AppKit main thread).
pub fn hud_snapshot() -> HudSnapshot {
    let (vram_bytes, vram_budget_bytes) = super::host().map_or((0, 0), |h| {
        (
            objc2_metal::MTLDevice::currentAllocatedSize(&*h.device) as u64,
            objc2_metal::MTLDevice::recommendedMaxWorkingSetSize(&*h.device),
        )
    });
    HudSnapshot {
        frames: C.frames.load(Relaxed),
        presented: C.presented.load(Relaxed),
        interpolated: C.interpolated.load(Relaxed),
        last_frame_us: LAST_FRAME_US.load(Relaxed),
        gpu_micros: C.gpu_micros.load(Relaxed),
        vram_bytes,
        vram_budget_bytes,
        textures_bytes: super::textures::LIVE_BYTES.load(Relaxed),
    }
}

fn frame_time() {
    let mut times = FRAME_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some(before) = times.2.replace(now) {
        let us = now
            .duration_since(before)
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        LAST_FRAME_US.store(us, Relaxed);
        let tenths = (us / 100).min(u64::from(u32::MAX)) as u32;
        times.3 = times.3.max(tenths);
        let of = if world() { &mut times.1 } else { &mut times.0 };
        if of.len() < 1 << 20 {
            of.push(tenths);
        }
    }
}

/// Median, 99th percentile and longest frame time in milliseconds, and how
/// many frames took over 50 ms, of the front-end and of the world; and the
/// longest frame since the last call.
fn frame_times() -> String {
    let mut times = FRAME_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let longest = std::mem::take(&mut times.3);
    let of = |all: &Vec<u32>| {
        if all.is_empty() {
            return "none".to_owned();
        }
        let mut sorted = all.clone();
        sorted.sort_unstable();
        let at = |q: f64| f64::from(sorted[((sorted.len() - 1) as f64 * q) as usize]) / 10.0;
        format!(
            "n={} median={:.1} p99={:.1} max={:.1} over_50ms={}",
            sorted.len(),
            at(0.5),
            at(0.99),
            at(1.0),
            sorted.iter().filter(|&&t| t > 500).count()
        )
    };
    format!(
        "longest_since_last_line={:.1} front_end[{}] world[{}]",
        f64::from(longest) / 10.0,
        of(&times.0),
        of(&times.1)
    )
}

static WORLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The frame before this one was one of the world (over a thousand calls).
pub(crate) fn world() -> bool {
    WORLD.load(Relaxed)
}

/// Called at every present: the summary line, once a second. True when a
/// line was written (the caller then samples the presented picture too).
pub(crate) fn frame() -> bool {
    add(&C.frames, 1);
    super::exec::retire::note_frame(C.frames.load(Relaxed));
    super::direct::sweep();
    // The working-set bound (`budget`), a few times a second; the device's figures once.
    let n = C.frames.load(Relaxed);
    if let Some(host) = super::host() {
        let figs = super::budget::sample(host, n);
        let pressure = figs.map_or(super::budget::Pressure::Normal, |f| f.pressure());
        if n == 1 {
            tracing::info!(
                allocated_mb = objc2_metal::MTLDevice::currentAllocatedSize(&*host.device) >> 20,
                recommended_working_set_mb =
                    objc2_metal::MTLDevice::recommendedMaxWorkingSetSize(&*host.device) >> 20,
                card_budget_mb = figs.map_or(0, |f| f.budget >> 20),
                card_target_mb = figs.map_or(0, |f| f.target() >> 20),
                bound_percent = super::budget::percent(),
                idle_frames = super::budget::idle_frames(),
                "the device's memory (XH_GPU_WORKING_SET_PERCENT / XH_GPU_CARD_BUDGET_MB)"
            );
        }
        let sweep_every = if pressure == super::budget::Pressure::Critical {
            10
        } else {
            30
        };
        if n % sweep_every == 0 {
            super::heaps::trim_pieces(host, n as u32);
            super::heaps::purge_idle_host_textures(n as u32, pressure);
            if let Some(f) = figs {
                super::heaps::evict_textures_under_pressure(host, n as u32, f);
            }
            super::textures::trim_empty_heaps(n, pressure);
            super::detile::trim_idle_scratch(n);
            super::shader::trim_idle_libraries(n as u32);
        }
    }
    {
        // (A frame of the world: more than a thousand calls. The measuring
        // modes count those only.)
        static BEFORE: AtomicU64 = AtomicU64::new(0);
        let (draws, dispatches) = calls_total();
        let calls = draws + dispatches;
        WORLD.store(calls - BEFORE.swap(calls, Relaxed) > 1000, Relaxed);
        if WORLD.load(Relaxed) {
            super::wire::world_seen();
            super::dump::world_frame(C.frames.load(Relaxed));
        }
    }
    super::gputime::frame();
    super::flow::frame();
    frame_time();
    FRAME_BEGAN.store(began().elapsed().as_micros() as u64, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(before) = last.as_ref() else {
        *last = Some(Last {
            at: now,
            counters: vec![0; NAMES.len()],
            calls: [[0; 6]; 6],
            ran: [[0; 6]; 6],
            skipped: 0,
        });
        return true;
    };
    let seconds = now.duration_since(before.at).as_secs_f64();
    if seconds < 1.0 {
        return false;
    }
    let (counters, calls, ran, skipped) =
        (snapshot(), calls_now(), ran_now(), SKIPPED.load(Relaxed));
    let d = |name: &str| {
        let i = NAMES.iter().position(|&n| n == name).unwrap_or(0);
        counters[i] - before.counters[i]
    };
    let frames = d("frames");
    let per_frame = |n: u64| {
        if frames > 0 {
            n as f64 / frames as f64
        } else {
            0.0
        }
    };
    let total: u64 = (0..6)
        .flat_map(|k| (0..6).map(move |c| (k, c)))
        .map(|(k, c)| calls[k][c] - before.calls[k][c])
        .sum();
    let (pipelines_lately, pipelines_ever) = seen(|s| {
        let lately = s.lately.len();
        s.lately.clear();
        LAST_USED.store(0, Relaxed);
        (lately, s.pipelines.len())
    });
    tracing::info!(frame_times_ms = %frame_times(), "Metal frame times (present to present, ms)");
    tracing::info!(
        fps = format_args!("{:.1}", frames as f64 / seconds),
        shown_fps = format_args!("{:.1}", d("presented") as f64 / seconds),
        frames,
        shown = d("presented"),
        interpolated = d("interpolated"),
        submissions = d("submissions"),
        lists = d("lists"),
        calls = total,
        calls_per_frame = format_args!("{:.0}", per_frame(total)),
        by_pipeline = %by_kind(&calls, &before.calls),
        by_call = %by_call(&calls, &before.calls),
        ran_by_pipeline = %by_kind(&ran, &before.ran),
        ran_by_call = %by_call(&ran, &before.ran),
        skipped = skipped - before.skipped,
        pipelines_used = pipelines_lately,
        pipelines_used_so_far = pipelines_ever,
        wireframe_overlay_draws = super::wire::DRAWN[0].load(Relaxed),
        "Metal frames (since the last line): draws and dispatches recorded, by pipeline kind and by call; those run with the title's translated shaders; the rest skipped (reasons in the totals)"
    );
    tracing::info!(
        target_sets = d("target_sets"),
        concurrent_barriers = d("concurrent_barriers"),
        clears_color = d("clears_color"),
        clears_depth = d("clears_depth"),
        of_which_rects = d("clears_of_rects"),
        clears_of_rects_not_run = d("clears_of_rects_not_run"),
        passes = d("passes"),
        of_which_for_draws = d("draw_passes"),
        compute_passes = d("compute_passes"),
        heap_syncs = d("heap_syncs"),
        heap_sync_ms = d("heap_sync_micros") / 1000,
        of_which_pieces_ms = d("heap_pieces_micros") / 1000,
        whole_scans_ms = d("heap_scan_micros") / 1000,
        whole_scan_records_made = d("heap_scan_changed"),
        whole_scan_records_left_to_tables = d("heap_scan_left_to_tables"),
        written_slots_ms = d("heap_written_micros") / 1000,
        kept_textures_look_ms = d("heap_kept_micros") / 1000,
        of_which_looking_at_textures_ms = d("kept_look_micros") / 1000,
        residency_ms = d("heap_resident_micros") / 1000,
        residency_set_commits = d("residency_commits"),
        residency_set_commits_ms = d("residency_commit_micros") / 1000,
        rectangles_expanded = d("rectangles_expanded"),
        rectangles_as_triangles = d("rectangles_as_triangles"),
        indirect_commands = d("indirect_commands"),
        indirect_counts_read = d("indirect_counts_read"),
        indirect_flushes = d("indirect_flushes"),
        indirect_records_bounded_on_gpu = d("indirect_records_on_gpu"),
        indirect_clamp_dispatches = d("indirect_clamp_dispatches"),
        indirect_records = d("indirect_records"),
        indirect_records_empty = d("indirect_records_empty"),
        indirect_records_invalid = d("indirect_records_invalid"),
        indirect_mesh_not_along_x = d("indirect_mesh_not_along_x"),
        indirect_instances_clamped = d("indirect_instances_clamped"),
        compute_pipelines_waited_for_ms = d("compute_waited_micros") / 1000,
        running_lists_ms = d("exec_micros") / 1000,
        of_which_binding_ms = d("bind_micros") / 1000,
        bind_timers = super::g0::bind_timers_said(),
        of_which_waiting_for_the_gpu_ms = d("wait_micros") / 1000,
        making_pipeline_states_ms = d("state_micros") / 1000,
        texture_uploads_and_checks_ms = d("upload_micros") / 1000,
        command_buffers = d("command_buffers"),
        of_which_committed_before_the_submissions_end = d("splits"),
        copies_memory_on_gpu = d("copies_memory_on_gpu"),
        copies_texture_to_texture = d("copies_texture_to_texture"),
        of_which_between_formats = d("copies_between_formats"),
        copies_memory_to_texture = d("copies_memory_to_texture"),
        copies_texture_to_memory = d("copies_texture_to_memory"),
        copies_memory = d("copies_memory"),
        copies_not_run = d("copies_not_run"),
        resolves = d("resolves"),
        bottom_of_pipe_writes = d("writes"),
        waits_unmet = d("waits_unmet"),
        unsupported = d("unsupported"),
        host_errors = d("host_errors"),
        "Metal work run on the host (since the last line): clears, copies and writes are real"
    );
    super::exec::copy_cs::stats_line(frames);
    super::draw::msaa_all::stats_line(frames);
    if let Some(line) = super::native_cs::line() {
        tracing::info!(programs = %line, "native-cs: hand-written kernels in place of the title's 64-lane programs (since the start)");
    }
    {
        use super::{buffers, textures};
        let created = |i: usize| textures::CREATED[i].load(Relaxed);
        tracing::info!(
            title_buffers = created(0),
            title_filled_textures = created(1),
            render_targets = created(2),
            depth_buffers = created(3),
            unordered_textures = created(4),
            released = textures::RELEASED.load(Relaxed),
            host_textures_live = textures::live(),
            host_textures_made = textures::MADE.load(Relaxed),
            host_texture_mb = textures::MADE_BYTES.load(Relaxed) >> 20,
            host_texture_live_mb = textures::LIVE_BYTES.load(Relaxed) >> 20,
            title_filled_live_mb = textures::FILLED_LIVE_BYTES.load(Relaxed) >> 20,
            kept_views = %format!("{}{}{}", buffers::kept_summary(), super::detile::summary(), textures::heap_pool_summary()),
            metal_allocated_mb = super::host().map_or(0, |h| objc2_metal::MTLDevice::currentAllocatedSize(&*h.device) >> 20),
            // (What that size is made of, and what waits for the settling thread:
            // a run that ends out of GPU memory names the bucket without a census run.)
            metal_allocated_parts = %allocated_parts(),
            behind = %super::exec::behind_report(),
            heap_mirror_pieces_mb = super::heaps::pieces_mb(),
            refused = textures::REFUSALS.load(Relaxed),
            uploads = textures::UPLOADS.load(Relaxed),
            of_which_again_after_title_writes = textures::REUPLOADS.load(Relaxed),
            uploads_failed = textures::UPLOADS_FAILED.load(Relaxed),
            uploaded_mb = textures::UPLOADED_BYTES.load(Relaxed) >> 20,
            made_stale_by_runtime_writes = textures::STALED.load(Relaxed),
            of_which_of_a_current_texture = textures::STALED_CURRENT.load(Relaxed),
            memory_views_wrapped = buffers::WRAPPED.load(Relaxed),
            kept_across_submissions = buffers::listening(),
            replaced_mappings_reported = buffers::REPORTS.load(Relaxed),
            kept_views_dropped = buffers::DROPPED.load(Relaxed),
            memory_views_shadowed = buffers::SHADOWED.load(Relaxed),
            memory_views_unreadable = buffers::UNREADABLE.load(Relaxed),
            "Metal resources (totals so far): the title's resources by kind, and their host side"
        );
    }
    {
        use super::textures;
        let mb = |i: usize| textures::CENSUS[i].load(Relaxed) >> 20;
        tracing::info!(
            live_now_mb = textures::FILLED_LIVE_BYTES.load(Relaxed) >> 20,
            if_cap_256_mb = mb(0),
            if_cap_512_mb = mb(1),
            if_cap_1024_mb = mb(2),
            if_cap_2048_mb = mb(3),
            if_uncapped_mb = mb(4),
            of_those_held_by_the_title_at_256_mb = textures::CENSUS_RESIDENT[0].load(Relaxed) >> 20,
            held_at_512_mb = textures::CENSUS_RESIDENT[1].load(Relaxed) >> 20,
            held_at_1024_mb = textures::CENSUS_RESIDENT[2].load(Relaxed) >> 20,
            held_at_2048_mb = textures::CENSUS_RESIDENT[3].load(Relaxed) >> 20,
            held_uncapped_mb = textures::CENSUS_RESIDENT[4].load(Relaxed) >> 20,
            textures_with_levels_over_256_held = textures::ABOVE_256.load(Relaxed),
            slot_looks_over_budget = textures::OVER_BUDGET.load(Relaxed),
            levels_left_out_as_zero = textures::ZEROED_LEVELS.load(Relaxed),
            uploads_cut_at_neighbour = textures::NEIGHBOUR_CUTS.load(Relaxed),
            reuploads_after_probe = textures::PROBED.load(Relaxed),
            entries_remade_for_levels = textures::CLAMPS_REMADE.load(Relaxed),
            held_when_released = textures::HELD_AFTER_RELEASE.load(Relaxed),
            entries_let_go_of_released = super::heaps::KEPT_GONE.load(Relaxed),
            placed_now = textures::PLACED_LIVE.load(Relaxed),
            placed_let_go = textures::PLACED_FREED.load(Relaxed),
            made_again_for_larger_levels = textures::OUTGROWN.load(Relaxed),
            looks_that_found_no_memory = textures::NOT_RESIDENT_LOOKS.load(Relaxed),
            slots_waiting_for_a_texture = super::heaps::WAITING.load(Relaxed),
            placed_views_of_host_written_textures = textures::ALIASES.load(Relaxed),
            uploads_put_off_to_a_later_frame = textures::UPLOADS_PUT_OFF.load(Relaxed),
            title_memory_read_for_uploads_mb = textures::UPLOAD_READ.load(Relaxed) >> 20,
            title_memory_of_left_out_levels_not_read_mb =
                textures::UPLOAD_NOT_READ.load(Relaxed) >> 20,
            made_with_levels_left_out_for_the_budget = textures::DEGRADED.load(Relaxed),
            made_again_for_the_cap_once_there_was_room = textures::UPGRADED.load(Relaxed),
            "Metal textures (census, estimated from the title's layout, texel bytes only; of the title-filled textures alive)"
        );
        // (Every tenth time: which textures the uploads since the last such line were of.)
        static EVERY: AtomicU64 = AtomicU64::new(0);
        if EVERY.fetch_add(1, Relaxed) % 10 == 9 {
            tracing::info!(most = %textures::most_uploaded(), "Metal texture uploads since the last such line (most bytes first)");
        }
    }
    *last = Some(Last {
        at: now,
        counters,
        calls,
        ran,
        skipped,
    });
    true
}

/// The run's totals, when the process ends.
pub(crate) fn final_line() {
    super::gputime::write();
    super::flow::write();
    let (calls, ran) = (calls_now(), ran_now());
    let zero = [[0; 6]; 6];
    let (pipelines, layouts, unsupported, skipped, made, not_made) = seen(|s| {
        let mut by_kind: BTreeMap<Kind, usize> = BTreeMap::new();
        for kind in s.pipelines.values() {
            *by_kind.entry(*kind).or_insert(0) += 1;
        }
        (
            by_kind,
            s.layouts.len(),
            s.unsupported.clone(),
            s.skipped.clone(),
            s.made.clone(),
            s.not_made.clone(),
        )
    });
    let total = |m: &[[u64; 6]; 6]| -> (u64, u64) {
        let of = |c: usize| (0..6).map(|k| m[k][c]).sum::<u64>();
        (of(0) + of(1) + of(2) + of(3) + of(5), of(4))
    };
    let ((draws, dispatches), (draws_ran, dispatches_ran)) = (total(&calls), total(&ran));
    tracing::info!(
        frames = C.frames.load(Relaxed),
        shown = C.presented.load(Relaxed),
        interpolated = C.interpolated.load(Relaxed),
        draws,
        draws_ran,
        dispatches,
        dispatches_ran,
        by_pipeline = %by_kind(&calls, &zero),
        by_call = %by_call(&calls, &zero),
        ran_by_pipeline = %by_kind(&ran, &zero),
        ran_by_call = %by_call(&ran, &zero),
        skipped = SKIPPED.load(Relaxed),
        skipped_why = ?skipped.iter().map(|((kind, call, why), n)| format!("{n} x {} {call}: {why}", kind.name())).collect::<Vec<_>>(),
        pipelines_used = ?pipelines.iter().map(|(k, n)| (k.name(), *n)).collect::<Vec<_>>(),
        pipelines_with_host_side = ?made.iter().map(|(k, n)| (k.name(), *n)).collect::<Vec<_>>(),
        pipelines_without = ?not_made.iter().map(|((kind, why), n)| format!("{n} x {}: {why}", kind.name())).collect::<Vec<_>>(),
        target_layouts = layouts,
        not_run = ?unsupported,
        "Metal backend totals for the run"
    );
    {
        use super::{heaps, pipeline, shader, wire};
        let load = |c: &AtomicU64| c.load(Relaxed);
        tracing::info!(
            shaders_translated = load(&shader::COUNTS[0]),
            shaders_from_cache = load(&shader::COUNTS[3]),
            shaders_failed = load(&shader::COUNTS[1]),
            shaders_clamped = load(&shader::CLAMP_COUNTS[0]),
            shaders_clamp_excluded = load(&shader::CLAMP_COUNTS[1]),
            draw_shaders_square_plain = load(&shader::CLAMP_COUNTS[2]),
            shader_ms = load(&shader::COUNTS[2]) / 1000,
            render_states_made = load(&pipeline::STATES_MADE[0]),
            render_states_refused = load(&pipeline::STATES_REFUSED[0]),
            mesh_states_made = load(&pipeline::STATES_MADE[1]),
            mesh_states_refused = load(&pipeline::STATES_REFUSED[1]),
            compute_states_made = load(&pipeline::STATES_MADE[2]),
            compute_states_refused = load(&pipeline::STATES_REFUSED[2]),
            heap_entries_textures = load(&heaps::MADE[0]),
            heap_entries_buffers = load(&heaps::MADE[1]),
            heap_entries_samplers = load(&heaps::MADE[2]),
            heap_entries_null = load(&heaps::MADE[3]),
            whole_heap_syncs = load(&heaps::MADE[4]),
            typed_buffer_views = load(&heaps::MADE[5]),
            draw_passes = load(&C.draw_passes),
            compute_passes = load(&C.compute_passes),
            rectangles_expanded = load(&C.rectangles_expanded),
            rectangles_as_triangles = load(&C.rectangles_as_triangles),
            indirect_commands = load(&C.indirect_commands),
            indirect_counts_read = load(&C.indirect_counts_read),
            host_errors = load(&C.host_errors),
            wireframe = wire::enabled(),
            wireframe_overlay_draws = load(&wire::DRAWN[0]),
            "Metal backend totals for the run: shaders (every pipeline the title created, used or not), pipeline states, descriptor entries"
        );
    }
    {
        use super::shader::{NEED_NAMES, NEEDS};
        let needs: Vec<String> = ["vertex", "pixel", "compute", "mesh"]
            .iter()
            .enumerate()
            .map(|(stage, name)| {
                let counts: Vec<String> = NEED_NAMES
                    .iter()
                    .enumerate()
                    .map(|(i, need)| format!("{} {need}", NEEDS[stage][i].load(Relaxed)))
                    .collect();
                format!("{name}: {}", counts.join(", "))
            })
            .collect();
        tracing::info!(
            ?needs,
            "what the title's translated shaders need of the backend, by stage"
        );
    }
    let formats: Vec<String> = super::textures::formats_seen()
        .iter()
        .map(|&(f, role, n)| format!("{} ({f}) {role} x{n}", super::format::name(f)))
        .collect();
    tracing::info!(formats = ?formats, "texture formats the title created, by role");
}

/// The backend's part of the host's memory census (`XH_MEM_CENSUS=1`, see
/// the host's `services/memory/census.rs`): live host textures by role and
/// their biggest formats, the heap mirrors' no-copy pieces (title memory,
/// already counted there; given so it is not counted twice) and what Metal
/// says the device has allocated. Cheap: atomics and one small map.
pub fn memory_census() -> String {
    use super::textures;
    use std::fmt::Write as _;
    let mb = |b: u64| b >> 20;
    let role = |i: usize| mb(textures::ROLE_LIVE[i].load(Relaxed));
    let mut out = format!(
        "gpu: textures live {} MB = title-filled {} + targets {} + depth {} + unordered {}",
        mb(textures::LIVE_BYTES.load(Relaxed)),
        role(0),
        role(1),
        role(2),
        role(3)
    );
    let mut formats: Vec<((u8, u64), (u64, u64))> = textures::ROLE_FORMAT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(k, v)| (*k, *v))
        .collect();
    formats.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    let _ = write!(out, " (largest:");
    for ((r, f), (n, bytes)) in formats.iter().take(6) {
        let name = ["filled", "target", "depth", "unordered"][*r as usize];
        let _ = write!(out, " {name} fmt{f} {n}x {} MB", mb(*bytes));
    }
    let _ = write!(
        out,
        "); heap mirror pieces {} MB (no-copy title memory); metal allocated {} MB of a recommended working set of {} MB (bound {}%: {} times over, {} pieces let go, {} MB) = {}; {}",
        super::heaps::pieces_mb(),
        super::host().map_or(0, |h| objc2_metal::MTLDevice::currentAllocatedSize(
            &*h.device
        ) >> 20),
        super::host().map_or(0, |h| objc2_metal::MTLDevice::recommendedMaxWorkingSetSize(
            &*h.device
        ) >> 20),
        super::budget::percent(),
        super::budget::OVER.load(Relaxed),
        super::budget::RELEASED.load(Relaxed),
        super::budget::RELEASED_BYTES.load(Relaxed) >> 20,
        allocated_parts(),
        textures::census_uses()
    );
    out
}

/// The title memory under the live host textures, by role (0 title-filled,
/// 1 render target, 2 depth, 3 unordered): for the host's memory census to
/// ask the kernel how much of it is resident, compressed or untouched.
pub fn memory_census_ranges() -> Vec<(u8, usize, usize)> {
    super::textures::census_ranges()
}

/// For the host's owner census (`XH_MEM_OWNERS=1`, `services/memory/owners.rs`,
/// whose codes these are): the title memory of every live host texture of both
/// tables, of the title's buffer resources, and under the no-copy buffers.
pub fn memory_owner_ranges() -> Vec<(u8, usize, usize)> {
    let mut out = super::textures::owner_ranges();
    out.extend(
        super::arena::slab_ranges()
            .into_iter()
            .map(|(resident, s, e)| (if resident { 14 } else { 15 }, s, e)),
    );
    out.extend(
        super::buffers::kept_ranges()
            .into_iter()
            .map(|(s, e)| (13, s, e)),
    );
    out
}

/// What the device's allocated size is made of, as far as the backend can count it: the
/// heap mirrors' pieces and own buffers, buffers kept across submissions, the ray
/// directory's mapped title memory, host textures, and the rest by subtraction (MetalFX's,
/// argument and per-submission buffers, pipelines, the driver's own). No-copy buffers over
/// the same title memory are counted once per buffer, as Metal counts them.
fn allocated_parts() -> String {
    let Some(host) = super::host() else {
        return String::new();
    };
    let mb = |b: u64| b >> 20;
    let all = objc2_metal::MTLDevice::currentAllocatedSize(&*host.device) as u64;
    let pieces = super::heaps::pieces_mb() << 20;
    let mirrors = super::heaps::mirror_buffer_bytes();
    let kept = super::buffers::kept_bytes() as u64;
    let directory = super::directory::wired_bytes(host) as u64;
    let rt_accel = super::rt_accel::allocated_bytes();
    let textures = super::textures::LIVE_BYTES.load(Relaxed);
    let counted = pieces + mirrors + kept + directory + rt_accel + textures;
    let (heap_members, heap_members_mb) = super::heaps::residency_members();
    let (arena_members, arena_members_mb) = super::arena::residency_members();
    let (tex_heap_members, tex_heap_members_mb) = super::textures::heap_residency_members();
    let (members, members_mb) = (
        heap_members + arena_members + tex_heap_members,
        heap_members_mb + arena_members_mb + tex_heap_members_mb,
    );
    format!(
        "pieces {} + mirror buffers {} + kept buffers {} + ray directory {} + rt accel {} + host textures {} + rest {} MB (the residency sets hold {members} allocations of {members_mb} MB, gone through at a commit {} times)",
        mb(pieces),
        mb(mirrors),
        mb(kept),
        mb(directory),
        mb(rt_accel),
        mb(textures),
        (all as i64 - counted as i64) >> 20,
        super::heaps::RECONCILED_AT_COMMIT.load(Relaxed)
    )
}
