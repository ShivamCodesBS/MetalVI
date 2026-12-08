//! GPU time by program and pass (`XH_GPU_TIMES=<seconds>`, a measuring
//! mode).
//!
//! Metal says how long the GPU took over a command buffer
//! (`GPUStartTime`..`GPUEndTime`), not over a pass. So in this mode every
//! encoder goes into a command buffer of its own, and a compute pass ends
//! where the program changes: a command buffer then holds the dispatches of
//! one compute program, or one render pass, or clears and copies. Each one's
//! time is added to its group's: a compute program by its hash, a render
//! pass by its targets (with the programs drawn in it, by draws). From
//! `<seconds>` after the start; the table is written to `gpu-times.txt` in
//! the state directory at every tenth frame counted and when the process
//! ends, as totals and per frame.
//!
//! The mode costs frame rate (some hundreds of command buffers a frame):
//! its figures rank the GPU's work, they are not the frame's time.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::exec::Encoded;
use super::record::DrawState;
use super::shader::Stage;

fn from() -> Option<(u64, std::time::Instant)> {
    static FROM: OnceLock<Option<(u64, std::time::Instant)>> = OnceLock::new();
    *FROM.get_or_init(|| {
        std::env::var("XH_GPU_TIMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map(|after| (after, std::time::Instant::now()))
    })
}

/// The mode is on: encoders get command buffers of their own.
pub(crate) fn enabled() -> bool {
    !cfg!(test) && from().is_some()
}

/// Times are being added up now.
fn collecting() -> bool {
    from().is_some_and(|(after, since)| since.elapsed().as_secs() >= after) && super::stats::world()
}

#[derive(Default)]
struct Group {
    micros: u64,
    command_buffers: u64,
    calls: u64,
    /// Render passes: draws by program.
    programs: HashMap<String, u64>,
}

#[derive(Default)]
struct Times {
    groups: HashMap<String, Group>,
    layouts: HashMap<u64, (u32, String)>,
    frames: u64,
    micros: u64,
}

static TIMES: Mutex<Option<Times>> = Mutex::new(None);
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// The number of a render pass's target layout (0 when the mode is off).
pub(crate) fn layout(state: &DrawState) -> u32 {
    use std::hash::{Hash, Hasher};
    if !enabled() {
        return 0;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for target in state.targets.color.iter().chain([&state.targets.depth]) {
        match target {
            Some(t) => (t.texture.dxgi, t.size(), t.texture.samples).hash(&mut hasher),
            None => 0u8.hash(&mut hasher),
        }
    }
    let key = hasher.finish();
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let times = times.get_or_insert_with(Default::default);
    let next = times.layouts.len() as u32 + 1;
    times
        .layouts
        .entry(key)
        .or_insert_with(|| {
            let one = |t: &Option<super::textures::Target>| match t {
                Some(t) => {
                    let (w, h) = t.size();
                    format!("{} {w}x{h}", super::format::name(t.texture.dxgi))
                }
                None => "none".to_owned(),
            };
            let color: Vec<String> = state.targets.color.iter().map(one).collect();
            (
                next,
                format!("[{}] depth {}", color.join(", "), one(&state.targets.depth)),
            )
        })
        .0
}

/// A command buffer has run: `micros` of GPU time for what it held.
pub(super) fn command_buffer(micros: u64, encoded: &[Encoded]) {
    if !enabled() || !collecting() {
        return;
    }
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let times = times.get_or_insert_with(Default::default);
    let key = match encoded.first() {
        None => "other (clears, copies, record bounding)".to_owned(),
        Some(first) if encoded.iter().all(|e| e.shader.stage == Stage::Compute) => {
            let others = encoded
                .iter()
                .filter(|e| e.shader.hash != first.shader.hash)
                .count();
            if others == 0 {
                format!("compute {}", first.shader.hash)
            } else {
                format!("compute {} (+{others} calls of others)", first.shader.hash)
            }
        }
        Some(_) => {
            let pass = encoded
                .iter()
                .map(|e| e.pass)
                .find(|&p| p != 0)
                .unwrap_or(0);
            let layout = times
                .layouts
                .values()
                .find(|(n, _)| *n == pass)
                .map_or("?", |(_, text)| text.as_str());
            format!("render {layout}")
        }
    };
    let render = key.starts_with("render");
    let group = times.groups.entry(key).or_default();
    group.micros += micros;
    group.command_buffers += 1;
    group.calls += encoded.len() as u64;
    if render {
        for e in encoded {
            *group
                .programs
                .entry(format!("{} {}", e.shader.stage.name(), e.shader.hash))
                .or_default() += 1;
        }
    }
    times.micros += micros;
}

/// A frame was presented.
pub(crate) fn frame() {
    if super::ablate::counting() {
        super::ablate::frame(super::stats::world());
    }
    if pass_times() && super::stats::world() {
        pass_frame();
    }
    if !enabled() || !collecting() {
        return;
    }
    let n = FRAMES.fetch_add(1, Relaxed) + 1;
    if let Some(times) = TIMES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        times.frames = n;
    }
    if n.is_multiple_of(10) {
        write();
    }
}

/// The table so far, to `gpu-times.txt` in the state directory.
pub(crate) fn write() {
    use std::fmt::Write;
    // (The run ends: the pipeline archive's new entries too.)
    super::archive::write_now();
    if !enabled() {
        return;
    }
    let times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(times) = times.as_ref() else { return };
    let frames = times.frames.max(1);
    let mut text = format!(
        "GPU time by program and pass: {} frames, {:.1} ms a frame in all (each encoder in a command buffer of its own)\n# ms_per_frame\tshare\tcommand_buffers_per_frame\tcalls_per_frame\tgroup\n",
        times.frames,
        times.micros as f64 / 1000.0 / frames as f64
    );
    let mut groups: Vec<(&String, &Group)> = times.groups.iter().collect();
    groups.sort_by_key(|(_, g)| std::cmp::Reverse(g.micros));
    for (key, g) in groups {
        let _ = writeln!(
            text,
            "{:.3}\t{:.1}%\t{:.1}\t{:.1}\t{key}",
            g.micros as f64 / 1000.0 / frames as f64,
            g.micros as f64 * 100.0 / times.micros.max(1) as f64,
            g.command_buffers as f64 / frames as f64,
            g.calls as f64 / frames as f64
        );
        let mut programs: Vec<(&String, &u64)> = g.programs.iter().collect();
        programs.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (program, n) in programs.iter().take(6) {
            let _ = writeln!(
                text,
                "\t\t\t\t    {:.1} draws a frame of {program}",
                **n as f64 / frames as f64
            );
        }
    }
    let path = xenora_host::paths::state_dir().join("gpu-times.txt");
    let _ = std::fs::write(path, text);
}

// ---------------------------------------------------------------------------
// Per-pass GPU time from counter samples (`XH_GPU_PASS_TIMES=1`, off by
// default; cheap enough to leave on in a normal run).
//
// Unlike `XH_GPU_TIMES` this changes nothing in how work is split: each
// render, compute and clear pass the host opens gets a timestamp sample at
// its stage boundaries (`MTLCounterSamplingPointAtStageBoundary`, what
// Apple-silicon GPUs support), written by the GPU into a counter sample
// buffer that goes with the command buffer and is read when the command
// buffer is settled. Work outside the host's passes (blits, clears of
// rectangles, the class plane, dumps) is not sampled: it shows as the
// difference between the command buffers' own GPU time and the passes'.
// Every 60 world frames one line `GPU passes` goes to the log (the last 60
// frames, per frame), and `gpu-passes.txt` in the state directory is
// rewritten with the run's totals by pass group.
// ---------------------------------------------------------------------------

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLComputePassDescriptor, MTLCounterSampleBuffer, MTLDevice, MTLRenderPassDescriptor,
};

/// Samples a pass takes: render start of vertex, end of vertex, start of
/// fragment, end of fragment; compute start and end (the other two unused).
const PER_PASS: usize = 4;
/// Passes sampled in one command buffer; later ones go unsampled (counted).
const PASSES: usize = 1024;
/// `MTLCounterDontSample`.
const DONT_SAMPLE: usize = usize::MAX;

/// The per-pass mode is on (and the older measuring mode, which splits
/// command buffers, is not).
pub(crate) fn pass_times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cfg!(test)
        && !enabled()
        && *ON.get_or_init(|| std::env::var("XH_GPU_PASS_TIMES").is_ok_and(|v| v.trim() == "1"))
}

/// What kind of pass the host opened.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Render,
    /// A render pass that only clears (`Run::empty_pass`).
    Clear,
    Compute,
    ComputeConcurrent,
    /// An acceleration structure pass (`rt_accel`: builds, refits).
    Accel,
    /// A blit pass of the title's copies (`Run::blit_encoder`).
    Blit,
}

impl Kind {
    const ALL: [Kind; 6] = [
        Kind::Render,
        Kind::Clear,
        Kind::Compute,
        Kind::ComputeConcurrent,
        Kind::Accel,
        Kind::Blit,
    ];
    fn index(self) -> usize {
        self as usize
    }
    fn name(self) -> &'static str {
        match self {
            Kind::Render => "render",
            Kind::Clear => "clear",
            Kind::Compute => "compute",
            Kind::ComputeConcurrent => "compute_concurrent",
            Kind::Accel => "accel",
            Kind::Blit => "blit",
        }
    }
}

struct Mark {
    /// The encoder number (`Run::label`) the pass's calls carry.
    encoder: u32,
    kind: Kind,
    /// Render passes: the targets, as `format WxH` words.
    targets: String,
    /// Clears folded into the pass's load actions (`XH_GPU_FOLD_CLEARS`).
    folded: u32,
    /// A compute pass of one program (a frame of `XH_GPU_PASS_PROGRAMS`):
    /// the frame it is of.
    program_frame: Option<u32>,
    /// A pass a hand-written kernel ran in (`rt_tracers`, `native_cs`):
    /// its name, since such a pass records no call of the title's.
    native: Option<String>,
    /// The frame it was encoded in (`ablate::seq`: presents counted).
    frame: u32,
    /// `XH_GPU_ABLATE`: that frame and its class, when it is measured.
    ablate: Option<(u32, u32)>,
}

/// A counter sample buffer, and the passes sampled into it.
pub(super) struct Samples {
    buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    marks: Vec<Mark>,
}

/// Sample buffers given back after their command buffer was read.
struct Pool(Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>);
// SAFETY: a counter sample buffer is a Metal object safe to use from any
// thread; one is only in the pool while no command buffer uses it.
unsafe impl Send for Pool {}
static POOL: Mutex<Pool> = Mutex::new(Pool(Vec::new()));
static UNSUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn new_buffer(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
    use objc2_metal::{
        MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint, MTLCounterSet as _,
        MTLStorageMode,
    };
    if UNSUPPORTED.load(Relaxed) {
        return None;
    }
    let fail = |why: &str| {
        if !UNSUPPORTED.swap(true, Relaxed) {
            tracing::warn!(
                why,
                "XH_GPU_PASS_TIMES: no per-pass GPU times on this device"
            );
        }
        None
    };
    if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return fail("no counter sampling at stage boundaries");
    }
    // SAFETY: a constant string of Metal's.
    let wanted = unsafe { objc2_metal::MTLCommonCounterSetTimestamp };
    let Some(set) = device.counterSets().and_then(|sets| {
        sets.iter()
            .find(|s| s.name().to_string() == wanted.to_string())
    }) else {
        return fail("no timestamp counter set");
    };
    let descriptor = MTLCounterSampleBufferDescriptor::new();
    descriptor.setCounterSet(Some(&set));
    descriptor.setStorageMode(MTLStorageMode::Shared);
    // SAFETY: a count within what the device allows (32 KiB samples).
    unsafe { descriptor.setSampleCount(PASSES * PER_PASS) };
    match device.newCounterSampleBufferWithDescriptor_error(&descriptor) {
        Ok(buffer) => Some(buffer),
        Err(e) => fail(&e.localizedDescription().to_string()),
    }
}

impl Samples {
    fn take(device: &ProtocolObject<dyn MTLDevice>) -> Option<Samples> {
        let buffer = POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .pop()
            .or_else(|| new_buffer(device))?;
        Some(Samples {
            buffer,
            marks: Vec::with_capacity(64),
        })
    }

    /// The first sample index for one more pass, if there is room.
    fn next(
        slot: &mut Option<Samples>,
        device: &ProtocolObject<dyn MTLDevice>,
        encoder: u32,
        kind: Kind,
        targets: String,
        folded: u32,
    ) -> Option<(usize, Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>)> {
        if slot.is_none() {
            *slot = Samples::take(device);
        }
        let samples = slot.as_mut()?;
        if samples.marks.len() >= PASSES {
            P_UNSAMPLED.fetch_add(1, Relaxed);
            return None;
        }
        let first = samples.marks.len() * PER_PASS;
        samples.marks.push(Mark {
            encoder,
            kind,
            targets,
            folded,
            program_frame: None,
            native: None,
            frame: super::ablate::seq(),
            ablate: super::ablate::tag(),
        });
        Some((first, samples.buffer.clone()))
    }
}

static P_UNSAMPLED: AtomicU64 = AtomicU64::new(0);

/// What the host waited for the GPU at (`Run::flush`, `Run::cap_in_flight`).
#[derive(Clone, Copy)]
pub(super) enum Wait {
    Flush,
    InFlightCap,
}

/// Waits for the GPU by kind and thread (the title's submitting thread,
/// or the settling thread of `XH_GPU_ASYNC`, whose waits hold no frame
/// back by themselves), and the title thread's flushes by the line that
/// asked for them: `gpu_wait_ms` adds all of them up.
static WAITS: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);
static WAIT_US: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

pub(super) fn waited(
    kind: Wait,
    settler: bool,
    micros: u64,
    caller: Option<&'static std::panic::Location<'static>>,
) {
    if !pass_times() {
        return;
    }
    WAIT_US[kind as usize * 2 + usize::from(settler)].fetch_add(micros, Relaxed);
    if let Some(at) = caller
        && !settler
    {
        let mut map = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let one = map
            .get_or_insert_with(HashMap::new)
            .entry(format!(
                "{}:{}",
                at.file().rsplit('/').next().unwrap_or(""),
                at.line()
            ))
            .or_default();
        one.0 += micros;
        one.1 += 1;
    }
}
static CLEAR_PASSES: AtomicU64 = AtomicU64::new(0);
static BAD_SAMPLES: AtomicU64 = AtomicU64::new(0);
static CLIPPED_SAMPLES: AtomicU64 = AtomicU64::new(0);
static STARTS_CLAMPED: AtomicU64 = AtomicU64::new(0);

/// A pass's group, as `gpu-passes.txt` prints it (its last column).
fn pass_key(mark: &Mark, calls: &[&Encoded]) -> String {
    match mark.kind {
        Kind::Clear => format!(
            "clear {}",
            if mark.targets.is_empty() {
                "-"
            } else {
                &mark.targets
            }
        ),
        Kind::Render => {
            let mut programs: HashMap<&str, u32> = HashMap::new();
            for e in calls {
                *programs.entry(e.shader.hash.as_str()).or_default() += 1;
            }
            let mut programs: Vec<(&str, u32)> = programs.into_iter().collect();
            programs.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
            let top: Vec<String> = programs
                .iter()
                .take(2)
                .map(|(h, n)| format!("{h}x{n}"))
                .collect();
            format!("render {} {}", mark.targets, top.join(" "))
        }
        Kind::Accel => format!("accel {}", mark.native.as_deref().unwrap_or("-")),
        Kind::Blit => format!("blit {}", mark.native.as_deref().unwrap_or("-")),
        Kind::Compute | Kind::ComputeConcurrent if mark.native.is_some() => {
            let name = mark.native.as_deref().unwrap_or_default();
            if calls.is_empty() {
                format!("{} native {name}", mark.kind.name())
            } else {
                format!(
                    "{} native {name} (+{} calls of the title's)",
                    mark.kind.name(),
                    calls.len()
                )
            }
        }
        Kind::Compute | Kind::ComputeConcurrent => match calls.first() {
            None => format!("{} (backend only: indirect clamps)", mark.kind.name()),
            Some(one) => {
                let others = calls
                    .iter()
                    .filter(|e| e.shader.hash != one.shader.hash)
                    .count();
                if others == 0 {
                    format!("{} {}", mark.kind.name(), one.shader.hash)
                } else {
                    format!(
                        "{} {} (+{others} calls of others)",
                        mark.kind.name(),
                        one.shader.hash
                    )
                }
            }
        },
    }
}

/// `XH_GPU_PASS_RAW=<substring>[:n]` (with the per-pass mode): the first n
/// (200 if not given) settled passes of world frames whose group contains
/// the substring are written one a line to `gpu-pass-raw.txt`, with their
/// raw samples and what the rules made of them.
fn pass_raw() -> Option<&'static (String, u64)> {
    static RAW: OnceLock<Option<(String, u64)>> = OnceLock::new();
    RAW.get_or_init(|| {
        let v = std::env::var("XH_GPU_PASS_RAW").ok()?;
        if !pass_times() {
            tracing::warn!("XH_GPU_PASS_RAW acts only with XH_GPU_PASS_TIMES=1: off");
            return None;
        }
        let (part, most) = match v.rsplit_once(':') {
            Some((part, n)) if n.trim().parse::<u64>().is_ok() => {
                (part.to_owned(), n.trim().parse().unwrap_or(200))
            }
            _ => (v, 200),
        };
        (!part.is_empty()).then_some((part, most))
    })
    .as_ref()
}
static RAW_LINES: AtomicU64 = AtomicU64::new(0);

/// Lines to `gpu-pass-raw.txt`, the header first.
fn raw_write(lines: &str) {
    use std::io::Write as _;
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let path = xenora_host::paths::state_dir().join("gpu-pass-raw.txt");
    if !STARTED.swap(true, Relaxed) {
        let (part, most) = pass_raw().cloned().unwrap_or_default();
        let header = format!(
            "Raw pass samples (XH_GPU_PASS_RAW={part}:{most}): the first {most} settled passes of world frames whose group contains \"{part}\".\n\
# Clocks: the samples are GPU timestamp-counter ticks; GPUStartTime/GPUEndTime are the command buffer's own times in host seconds (CFTimeInterval, the mach clock).\n\
# The backend never maps one onto the other: it compares durations only, ticks to ns by ns_per_tick, calibrated in pass_frame from MTLDevice.sampleTimestamps' GPU ticks against\n\
# the host's wall clock (Instant) over a frame or more; a pass longer than its command buffer (GPUEndTime - GPUStartTime) x1.05 + 50 us, in ticks, is dropped (render) or has its start clipped.\n\
# mapped_*_us try the mapping: a (cpu, gpu) pair from sampleTimestamps taken when the command buffer was settled, cpu taken as mach ticks (scaled by mach_timebase_info), gpu ticks scaled by ns_per_tick,\n\
# minus GPUStartTime. UNVERIFIED: if cpu_pair is not near mach_now (mach_absolute_time read beside it), the cpu value is in other units and the mapped columns are wrong.\n\
# start_after_cb_first_us: the pass's start after the earliest sample written in its command buffer (a start far before the passes around it, or before the command buffer's first, is suspect).\n\
# samples: start,end (compute, accel, blit) or vertex start,vertex end,fragment start,fragment end (render); 0 or max = not written. encoder '-': a pass made without the run's numbering (lent: accel, rt_accel compute).\n\
# frame\tencoder\tkind\tgroup\trule\tsamples\tduration_us\tstart_after_cb_first_us\tcb_gpu_start_s\tcb_gpu_end_s\tcb_us\tmapped_start_us\tmapped_end_us\tcpu_pair\tgpu_pair\tmach_now\tns_per_tick\tprev_group\tprev_samples\tnext_group\tnext_samples\n"
        );
        let _ = std::fs::write(&path, header);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
    {
        let _ = f.write_all(lines.as_bytes());
    }
}

/// `mach_absolute_time` now, and the mach timebase (numer, denom).
fn mach_clock() -> (u64, u32, u32) {
    #[repr(C)]
    struct Timebase {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut Timebase) -> i32;
    }
    let mut tb = Timebase { numer: 0, denom: 0 };
    // SAFETY: plain system calls; a valid out pointer.
    let now = unsafe {
        mach_timebase_info(&mut tb);
        mach_absolute_time()
    };
    (now, tb.numer, tb.denom)
}

/// `XH_GPU_PASS_PROGRAMS=<n>` (with the per-pass mode): every n-th frame
/// a compute pass ends where the program changes, so that frame's table
/// ranks programs (`gpu-programs.txt`); 0 or unset: never. Metal samples
/// at pass boundaries only on this GPU, so this is how a pass of a
/// thousand dispatches is taken apart; it costs that one frame some time.
pub(super) fn split_programs(frame: u32) -> bool {
    if enabled() {
        return true;
    }
    static EVERY: OnceLock<u32> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("XH_GPU_PASS_PROGRAMS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    pass_times() && every != 0 && frame.is_multiple_of(every) && super::stats::world()
}

/// A compute pass descriptor, sampled when the mode is on. `encoder`: the
/// number the pass's encoder will be labelled with.
pub(super) fn compute_pass(
    slot: &mut Option<Samples>,
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: u32,
    concurrent: bool,
    frame: u32,
) -> Retained<MTLComputePassDescriptor> {
    let descriptor = MTLComputePassDescriptor::new();
    descriptor.setDispatchType(if concurrent {
        objc2_metal::MTLDispatchType::Concurrent
    } else {
        objc2_metal::MTLDispatchType::Serial
    });
    let kind = if concurrent {
        Kind::ComputeConcurrent
    } else {
        Kind::Compute
    };
    if let Some((first, buffer)) = Samples::next(slot, device, encoder, kind, String::new(), 0) {
        if split_programs(frame)
            && let Some(mark) = slot.as_mut().and_then(|s| s.marks.last_mut())
        {
            mark.program_frame = Some(frame);
        }
        // SAFETY: attachment 0 exists; indices inside the buffer.
        unsafe {
            let a = descriptor
                .sampleBufferAttachments()
                .objectAtIndexedSubscript(0);
            a.setSampleBuffer(Some(&buffer));
            a.setStartOfEncoderSampleIndex(first);
            a.setEndOfEncoderSampleIndex(first + 1);
        }
    }
    descriptor
}

/// Programs' debug names by hash (`pipeline::note_program`), for the
/// programs table (`gpu-programs.txt`).
static NAMES: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

pub(crate) fn note_name(hash: &str, name: &str) {
    if pass_times() && !name.is_empty() {
        NAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(hash.to_owned(), name.to_owned());
    }
}

fn program_name(hash: &str) -> Option<String> {
    NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(hash)
        .cloned()
}

/// The groups an encoded call ran: a direct dispatch's as named; an
/// indirect one bounded on the GPU, read from its bounded records (shared
/// memory the GPU has written by the time the command buffer is settled).
fn ran_groups(e: &Encoded) -> u64 {
    use objc2_metal::MTLBuffer as _;
    let Some((buffer, offset)) = &e.bound else {
        return e.numbers.iter().map(|&n| u64::from(n)).product::<u64>()
            * u64::from(e.numbers != [0; 3]);
    };
    // SAFETY: a live shared buffer of `length()` bytes; the GPU finished
    // writing it before the command buffer was settled.
    unsafe {
        bounded_groups(
            buffer.contents().as_ptr().cast::<u8>(),
            buffer.length(),
            *offset,
            e.records as usize,
        )
    }
}

/// The groups of `records` bounded records (`indirect::SLOT` bytes each,
/// three group counts first) from byte `offset` of shared memory at `base`
/// of `length` bytes; records past the end count none.
///
/// # Safety
/// `base` points at `length` readable bytes.
pub(super) unsafe fn bounded_groups(
    base: *const u8,
    length: usize,
    offset: usize,
    records: usize,
) -> u64 {
    (0..records)
        .map(|r| {
            let at = offset + r * super::indirect::SLOT;
            if at + 12 > length {
                return 0;
            }
            // SAFETY: inside the `length` bytes (checked above).
            let w = unsafe { std::ptr::read_unaligned(base.add(at).cast::<[u32; 3]>()) };
            w.iter().map(|&n| u64::from(n)).product::<u64>()
        })
        .sum()
}

/// Run-wide, by program: GPU-bounded indirect dispatches, the groups they
/// ran in all, and the most in one (`gpu-indirect.txt`).
static INDIRECT: Mutex<Option<HashMap<String, (u64, u64, u64)>>> = Mutex::new(None);

/// Names the passes of encoders `after + 1..=last` that a hand-written
/// kernel ran in (`rt_tracers`, `native_cs`): without it they read as
/// "backend only" in `gpu-passes.txt`, the kernel not a call of the title's.
pub(super) fn name_native(slot: &mut Option<Samples>, after: u32, last: u32, name: &str) {
    if !pass_times() || last <= after {
        return;
    }
    let Some(samples) = slot.as_mut() else { return };
    for mark in samples.marks.iter_mut().rev() {
        if mark.encoder <= after {
            break;
        }
        if mark.encoder <= last
            && mark.native.is_none()
            && matches!(mark.kind, Kind::Compute | Kind::ComputeConcurrent)
        {
            mark.native = Some(name.to_owned());
        }
    }
}

thread_local! {
    /// The sample buffer of the command buffer an acceleration structure
    /// pass is being encoded into, lent by [`lend_for_accel`] for the time
    /// `rt_accel` encodes (its encoders are made deep inside, without the
    /// `Run`).
    static LENT: std::cell::RefCell<Option<(Option<Samples>, Retained<ProtocolObject<dyn MTLDevice>>)>> = const { std::cell::RefCell::new(None) };
}

/// Lends `slot` to [`accel_encoder`] while `f` runs.
pub(super) fn lend_for_accel<R>(
    slot: &mut Option<Samples>,
    device: &ProtocolObject<dyn MTLDevice>,
    f: impl FnOnce() -> R,
) -> R {
    if !pass_times() {
        return f();
    }
    LENT.with(|l| *l.borrow_mut() = Some((slot.take(), objc2::Message::retain(device))));
    let r = f();
    *slot = LENT.with(|l| l.borrow_mut().take()).and_then(|(s, _)| s);
    r
}

/// An acceleration structure encoder, its pass sampled (named `what`) when
/// a sample buffer is lent ([`lend_for_accel`]).
pub(super) fn accel_encoder(
    commands: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    what: &'static str,
) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLAccelerationStructureCommandEncoder>>> {
    use objc2_metal::MTLCommandBuffer as _;
    let reserved = LENT.with(|l| {
        let mut l = l.borrow_mut();
        let (slot, device) = l.as_mut()?;
        let (first, buffer) = Samples::next(slot, device, u32::MAX, Kind::Accel, String::new(), 0)?;
        if let Some(mark) = slot.as_mut().and_then(|s| s.marks.last_mut()) {
            mark.native = Some(what.to_owned());
        }
        Some((first, buffer))
    });
    let Some((first, buffer)) = reserved else {
        return commands.accelerationStructureCommandEncoder();
    };
    let descriptor = objc2_metal::MTLAccelerationStructurePassDescriptor::new();
    // SAFETY: attachment 0 exists; indices inside the buffer.
    unsafe {
        let a = descriptor
            .sampleBufferAttachments()
            .objectAtIndexedSubscript(0);
        a.setSampleBuffer(Some(&buffer));
        a.setStartOfEncoderSampleIndex(first);
        a.setEndOfEncoderSampleIndex(first + 1);
    }
    Some(commands.accelerationStructureCommandEncoderWithDescriptor(&descriptor))
}

/// A compute encoder (serial or concurrent), sampled and named `what` when a
/// sample buffer is lent ([`lend_for_accel`]).
pub(super) fn compute_encoder_lent(
    commands: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    concurrent: bool,
    what: &'static str,
) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>>> {
    use objc2_metal::{MTLCommandBuffer as _, MTLDispatchType};
    let kind = if concurrent {
        Kind::ComputeConcurrent
    } else {
        Kind::Compute
    };
    let reserved = LENT.with(|l| {
        let mut l = l.borrow_mut();
        let (slot, device) = l.as_mut()?;
        let (first, buffer) = Samples::next(slot, device, u32::MAX, kind, String::new(), 0)?;
        if let Some(mark) = slot.as_mut().and_then(|s| s.marks.last_mut()) {
            mark.native = Some(what.to_owned());
        }
        Some((first, buffer))
    });
    let dispatch = if concurrent {
        MTLDispatchType::Concurrent
    } else {
        MTLDispatchType::Serial
    };
    let Some((first, buffer)) = reserved else {
        return commands.computeCommandEncoderWithDispatchType(dispatch);
    };
    let descriptor = objc2_metal::MTLComputePassDescriptor::new();
    descriptor.setDispatchType(dispatch);
    // SAFETY: attachment 0 exists; indices inside the buffer.
    unsafe {
        let a = descriptor
            .sampleBufferAttachments()
            .objectAtIndexedSubscript(0);
        a.setSampleBuffer(Some(&buffer));
        a.setStartOfEncoderSampleIndex(first);
        a.setEndOfEncoderSampleIndex(first + 1);
    }
    commands.computeCommandEncoderWithDescriptor(&descriptor)
}

/// A blit encoder, sampled and named `what` when a sample buffer is lent
/// ([`lend_for_accel`]).
pub(super) fn blit_encoder_lent(
    commands: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    what: &'static str,
) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLBlitCommandEncoder>>> {
    use objc2_metal::MTLCommandBuffer as _;
    let reserved = LENT.with(|l| {
        let mut l = l.borrow_mut();
        let (slot, device) = l.as_mut()?;
        let (first, buffer) = Samples::next(slot, device, u32::MAX, Kind::Blit, String::new(), 0)?;
        if let Some(mark) = slot.as_mut().and_then(|s| s.marks.last_mut()) {
            mark.native = Some(what.to_owned());
        }
        Some((first, buffer))
    });
    let Some((first, buffer)) = reserved else {
        return commands.blitCommandEncoder();
    };
    let descriptor = objc2_metal::MTLBlitPassDescriptor::new();
    // SAFETY: attachment 0 exists; indices inside the buffer.
    unsafe {
        let a = descriptor
            .sampleBufferAttachments()
            .objectAtIndexedSubscript(0);
        a.setSampleBuffer(Some(&buffer));
        a.setStartOfEncoderSampleIndex(first);
        a.setEndOfEncoderSampleIndex(first + 1);
    }
    commands.blitCommandEncoderWithDescriptor(&descriptor)
}

/// A blit pass descriptor, sampled (named `what`) when the mode is on.
pub(super) fn blit_pass(
    slot: &mut Option<Samples>,
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: u32,
    what: &'static str,
) -> Retained<objc2_metal::MTLBlitPassDescriptor> {
    let descriptor = objc2_metal::MTLBlitPassDescriptor::new();
    if let Some((first, buffer)) =
        Samples::next(slot, device, encoder, Kind::Blit, String::new(), 0)
    {
        if let Some(mark) = slot.as_mut().and_then(|s| s.marks.last_mut()) {
            mark.native = Some(what.to_owned());
        }
        // SAFETY: attachment 0 exists; indices inside the buffer.
        unsafe {
            let a = descriptor
                .sampleBufferAttachments()
                .objectAtIndexedSubscript(0);
            a.setSampleBuffer(Some(&buffer));
            a.setStartOfEncoderSampleIndex(first);
            a.setEndOfEncoderSampleIndex(first + 1);
        }
    }
    descriptor
}

/// Samples a render pass (`kind` render or clear) when the mode is on.
pub(super) fn render_pass(
    slot: &mut Option<Samples>,
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: u32,
    kind: Kind,
    targets: String,
    folded: u32,
    descriptor: &MTLRenderPassDescriptor,
) {
    if !pass_times() {
        return;
    }
    // (A pass that only clears or resolves runs no vertex or fragment
    // work: its stage-boundary samples are not written, and what the
    // buffer held from before was read as its times (run tg3). Counted,
    // not timed.)
    if kind == Kind::Clear {
        CLEAR_PASSES.fetch_add(1, Relaxed);
        return;
    }
    if let Some((first, buffer)) = Samples::next(slot, device, encoder, kind, targets, folded) {
        // SAFETY: attachment 0 exists; indices inside the buffer.
        unsafe {
            let a = descriptor
                .sampleBufferAttachments()
                .objectAtIndexedSubscript(0);
            a.setSampleBuffer(Some(&buffer));
            a.setStartOfVertexSampleIndex(first);
            a.setEndOfVertexSampleIndex(first + 1);
            a.setStartOfFragmentSampleIndex(first + 2);
            a.setEndOfFragmentSampleIndex(first + 3);
        }
    }
}

/// Targets of a render pass as words for its group (only when the mode is
/// on: the string costs).
pub(super) fn targets_text(targets: &super::record::Targets) -> String {
    if !pass_times() {
        return String::new();
    }
    let one = |t: &super::textures::Target| {
        let (w, h) = t.size();
        format!("{} {w}x{h}", super::format::name(t.texture.dxgi))
    };
    let color: Vec<String> = targets
        .color
        .iter()
        .map(|t| t.as_ref().map_or_else(|| "-".to_owned(), one))
        .collect();
    format!(
        "[{}] depth {}",
        color.join(", "),
        targets.depth.as_ref().map_or_else(|| "-".to_owned(), one)
    )
}

#[derive(Default)]
struct PassGroup {
    ns: u64,
    passes: u64,
    calls: u64,
    /// Thread groups the direct dispatches named, and indirect records
    /// run (programs table only: what the time bought).
    groups: u64,
    records: u64,
    /// The part of `ns` no pass that began earlier was still running in
    /// ([`exclusive`]): a pass that waits (on a fence, for the one before)
    /// is not given that one's time again.
    excl_ns: u64,
    /// Passes whose start was clipped (see `settled`).
    clipped: u64,
    /// Compute, accel and blit passes whose start was before the end of
    /// the pass encoded before them in the command buffer: started there.
    starts_clamped: u64,
}

#[derive(Default)]
struct PassTimes {
    /// Since the last log line.
    window_frames: u64,
    window_ns: [u64; 6],
    window_passes: [u64; 6],
    window_span_ns: u64,
    window_command_ns: u64,
    window_folded: u64,
    /// Whole run.
    frames: u64,
    ns: [u64; 6],
    passes: [u64; 6],
    span_ns: u64,
    command_ns: u64,
    groups: HashMap<String, PassGroup>,
    /// Compute programs, from the frames of `XH_GPU_PASS_PROGRAMS`.
    programs: HashMap<String, PassGroup>,
    program_frames: std::collections::HashSet<u32>,
    /// This window's command buffers (GPU start and end, seconds) and
    /// passes (ticks): their unions are the time the GPU was busy.
    window_commands: Vec<(f64, f64)>,
    window_intervals: Vec<(u64, u64)>,
    /// The same passes with their group and (frames of
    /// `XH_GPU_PASS_PROGRAMS`) program, for exclusive times.
    window_owned: Vec<(u64, u64, String, Option<String>)>,
    window_commands_union_ns: u64,
    window_passes_union_ns: u64,
    commands_union_ns: u64,
    passes_union_ns: u64,
    /// GPU ticks to nanoseconds: a CPU instant and GPU timestamp pair.
    calibration: Option<(std::time::Instant, u64)>,
    ns_per_tick: f64,
}

static PASS_TIMES: Mutex<Option<PassTimes>> = Mutex::new(None);
/// The device, for calibration at frame time.
struct DeviceCell(Retained<ProtocolObject<dyn MTLDevice>>);
// SAFETY: an MTLDevice is safe to use from any thread.
unsafe impl Send for DeviceCell {}
unsafe impl Sync for DeviceCell {}
static DEVICE: OnceLock<DeviceCell> = OnceLock::new();

fn gpu_now(device: &ProtocolObject<dyn MTLDevice>) -> u64 {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    // SAFETY: two valid out pointers.
    unsafe {
        device.sampleTimestamps_gpuTimestamp(
            std::ptr::NonNull::from(&mut cpu),
            std::ptr::NonNull::from(&mut gpu),
        )
    };
    gpu
}

/// A settled command buffer: its samples are read and added up, and the
/// sample buffer goes back to the pool. `command_micros`: the command
/// buffer's own GPU time (0 if it did not complete: then nothing is read).
pub(super) fn settled(
    samples: Samples,
    encoded: &[Encoded],
    command_micros: u64,
    (gpu_start, gpu_end): (f64, f64),
    device: &ProtocolObject<dyn MTLDevice>,
) {
    let n = samples.marks.len();
    if command_micros == 0 || n == 0 || !super::stats::world() {
        POOL.lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .push(samples.buffer);
        return;
    }
    let _ = DEVICE.get_or_init(|| DeviceCell(objc2::Message::retain(device)));
    // SAFETY: the range is inside the buffer; it is shared storage.
    let data = unsafe {
        samples
            .buffer
            .resolveCounterRange(objc2_foundation::NSRange::new(0, n * PER_PASS))
    };
    let mut times = PASS_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let times = times.get_or_insert_with(|| PassTimes {
        ns_per_tick: 1.0,
        ..Default::default()
    });
    if let Some(data) = data {
        let bytes = data.to_vec();
        let stamp = |i: usize| -> Option<u64> {
            let b = bytes.get(i * 8..i * 8 + 8)?;
            let v = u64::from_ne_bytes(b.try_into().ok()?);
            (v != 0 && v != u64::MAX).then_some(v)
        };
        let (mut first, mut last) = (u64::MAX, 0u64);
        // (`XH_GPU_PASS_RAW`: each pass's group and what the rules made of
        // it, for the lines written after the loop.)
        let raw = pass_raw().filter(|(_, most)| RAW_LINES.load(Relaxed) < *most);
        let keys: Vec<String> = match raw {
            Some(_) => samples
                .marks
                .iter()
                .map(|m| {
                    pass_key(
                        m,
                        &encoded
                            .iter()
                            .filter(|e| e.encoder == m.encoder)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect(),
            None => Vec::new(),
        };
        let mut verdicts: Vec<String> = vec![String::new(); if raw.is_some() { n } else { 0 }];
        let mut say = |i: usize, what: String| {
            if let Some(v) = verdicts.get_mut(i) {
                *v = what;
            }
        };
        // (The end of the last pass kept, in encoding order, in this command
        // buffer: no compute, accel or blit pass starts before it.)
        let mut previous_end: Option<u64> = None;
        for (i, mark) in samples.marks.iter().enumerate() {
            let base = i * PER_PASS;
            let starts = [
                stamp(base),
                if mark.kind == Kind::Render || mark.kind == Kind::Clear {
                    stamp(base + 2)
                } else {
                    None
                },
            ];
            let ends = [
                stamp(base + 1),
                if mark.kind == Kind::Render || mark.kind == Kind::Clear {
                    stamp(base + 3)
                } else {
                    None
                },
            ];
            let (Some(mut start), Some(end)) = (
                starts.iter().flatten().min().copied(),
                ends.iter().flatten().max().copied(),
            ) else {
                if raw.is_some() {
                    say(
                        i,
                        "dropped: no start or no end sample written (0 or all ones)".to_owned(),
                    );
                }
                super::ablate::pass(
                    mark.ablate,
                    mark.kind.index(),
                    None,
                    false,
                    times.ns_per_tick,
                );
                continue;
            };
            // (A render pass longer than its command buffer took has a
            // sample left from before: dropped, counted. A compute, ray
            // structure or blit pass writes both of its samples; one that
            // reads longer began waiting (a fence) before the command
            // buffer's own start: its start is clipped to the command
            // buffer's length and its end, the real one, kept (runs hg5 to
            // hg8 dropped the heaviest shadow passes otherwise, and their
            // time went to the passes waiting behind them).)
            let longest = ((command_micros as f64 * 1000.0 * 1.05 + 50_000.0)
                / times.ns_per_tick.max(1e-9)) as u64;
            let mut clipped = false;
            let mut note = String::new();
            if end < start {
                BAD_SAMPLES.fetch_add(1, Relaxed);
                if raw.is_some() {
                    say(i, "dropped: end sample before start sample".to_owned());
                }
                super::ablate::pass(
                    mark.ablate,
                    mark.kind.index(),
                    None,
                    false,
                    times.ns_per_tick,
                );
                continue;
            }
            if end - start > longest {
                if matches!(mark.kind, Kind::Render | Kind::Clear) {
                    BAD_SAMPLES.fetch_add(1, Relaxed);
                    if raw.is_some() {
                        say(
                            i,
                            format!(
                                "dropped: a render pass longer than its command buffer x1.05 + 50 us ({longest} ticks)"
                            ),
                        );
                    }
                    super::ablate::pass(
                        mark.ablate,
                        mark.kind.index(),
                        None,
                        false,
                        times.ns_per_tick,
                    );
                    continue;
                }
                if raw.is_some() {
                    note = format!(
                        "clipped: longer than its command buffer x1.05 + 50 us ({longest} ticks): start {start} moved to {}",
                        end - longest
                    );
                }
                start = end - longest;
                clipped = true;
                CLIPPED_SAMPLES.fetch_add(1, Relaxed);
            } else if raw.is_some() {
                note = "kept".to_owned();
            }
            // (A start before the end of the pass encoded before it: such a
            // pass (`native TraceShadowRaysCheckerboard`, a serial pass whose
            // only dispatch is an indirect one of zero groups) read 10 to 27
            // ms early in every pass of run xq_a1, and took the passes before
            // it as its exclusive time. Its start becomes that end; never
            // past its own end. Render passes keep theirs: vertex and
            // fragment work of passes overlaps.)
            let mut start_clamped = false;
            if matches!(
                mark.kind,
                Kind::Compute | Kind::ComputeConcurrent | Kind::Accel | Kind::Blit
            ) && let Some(before) = previous_end
                && start < before
            {
                let to = before.min(end);
                if raw.is_some() {
                    note = format!(
                        "{note}; start {start} clamped to the end of the pass encoded before it ({to})"
                    );
                }
                start = to;
                start_clamped = true;
                STARTS_CLAMPED.fetch_add(1, Relaxed);
            }
            if raw.is_some() {
                say(i, note);
            }
            previous_end = Some(end);
            super::ablate::pass(
                mark.ablate,
                mark.kind.index(),
                Some((start, end)),
                clipped,
                times.ns_per_tick,
            );
            times.window_intervals.push((start, end));
            first = first.min(start);
            last = last.max(end);
            let ns = ((end - start) as f64 * times.ns_per_tick) as u64;
            times.window_ns[mark.kind.index()] += ns;
            times.window_passes[mark.kind.index()] += 1;
            times.window_folded += u64::from(mark.folded);
            let calls: Vec<&Encoded> = encoded
                .iter()
                .filter(|e| e.encoder == mark.encoder)
                .collect();
            let key = pass_key(mark, &calls);
            let mut program_key = None;
            if let Some(frame) = mark.program_frame
                && matches!(mark.kind, Kind::Compute | Kind::ComputeConcurrent)
            {
                times.program_frames.insert(frame);
                let program = match &mark.native {
                    Some(name) => format!("native {name}"),
                    None => calls.first().map_or_else(
                        || "(backend only: indirect clamps)".to_owned(),
                        |e| e.shader.hash.clone(),
                    ),
                };
                program_key = Some(program.clone());
                let one = times.programs.entry(program).or_default();
                one.ns += ns;
                one.passes += 1;
                one.calls += calls.len() as u64;
                one.groups += calls.iter().map(|e| ran_groups(e)).sum::<u64>();
                one.records += calls.iter().map(|e| u64::from(e.records)).sum::<u64>();
                one.clipped += u64::from(clipped);
            }
            times
                .window_owned
                .push((start, end, key.clone(), program_key));
            let group = times.groups.entry(key).or_default();
            group.clipped += u64::from(clipped);
            group.starts_clamped += u64::from(start_clamped);
            group.ns += ns;
            group.passes += 1;
            group.calls += calls.len() as u64;
        }
        if last > first {
            times.window_span_ns += ((last - first) as f64 * times.ns_per_tick) as u64;
        }
        if let Some((part, most)) = raw {
            let raw_of = |i: usize| -> Vec<u64> {
                (0..PER_PASS)
                    .map(|j| {
                        bytes
                            .get((i * PER_PASS + j) * 8..(i * PER_PASS + j) * 8 + 8)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u64::from_ne_bytes)
                    })
                    .collect()
            };
            let words = |i: usize| -> String {
                let used = if matches!(samples.marks[i].kind, Kind::Render | Kind::Clear) {
                    PER_PASS
                } else {
                    2
                };
                raw_of(i)
                    .iter()
                    .take(used)
                    .map(|&v| {
                        if v == u64::MAX {
                            "max".to_owned()
                        } else {
                            v.to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            };
            // (The command buffer's earliest written sample, ticks.)
            let cb_first = samples
                .marks
                .iter()
                .enumerate()
                .flat_map(|(i, m)| {
                    (0..if matches!(m.kind, Kind::Render | Kind::Clear) {
                        PER_PASS
                    } else {
                        2
                    })
                        .map(move |j| i * PER_PASS + j)
                })
                .filter_map(|k| stamp(k))
                .min()
                .unwrap_or(0);
            let (mut cpu, mut gpu) = (0u64, 0u64);
            // SAFETY: two valid out pointers.
            unsafe {
                device.sampleTimestamps_gpuTimestamp(
                    std::ptr::NonNull::from(&mut cpu),
                    std::ptr::NonNull::from(&mut gpu),
                )
            };
            let (mach_now, numer, denom) = mach_clock();
            let npt = times.ns_per_tick;
            // A tick mapped to host seconds through the pair (cpu taken as mach ticks).
            let host_s = |t: u64| {
                (cpu as f64 * f64::from(numer) / f64::from(denom.max(1))) / 1e9
                    + (t as f64 - gpu as f64) * npt / 1e9
            };
            let us = |ticks: f64| ticks * npt / 1e3;
            let mut lines = String::new();
            for (i, mark) in samples.marks.iter().enumerate() {
                if !keys[i].contains(part.as_str()) || RAW_LINES.load(Relaxed) >= *most {
                    continue;
                }
                RAW_LINES.fetch_add(1, Relaxed);
                // (As the rules take them: the earliest start and latest end
                // written, a render pass's vertex and fragment samples both.)
                let r = raw_of(i);
                let written = |v: u64| v != 0 && v != u64::MAX;
                let render = matches!(mark.kind, Kind::Render | Kind::Clear);
                let start = [Some(r[0]), render.then_some(r[2])]
                    .into_iter()
                    .flatten()
                    .filter(|&v| written(v))
                    .min()
                    .unwrap_or(0);
                let end = [Some(r[1]), render.then_some(r[3])]
                    .into_iter()
                    .flatten()
                    .filter(|&v| written(v))
                    .max()
                    .unwrap_or(0);
                let neighbour = |j: Option<usize>| {
                    j.filter(|&j| j < n).map_or_else(
                        || "-\t-".to_owned(),
                        |j| format!("{}\t{}", keys[j], words(j)),
                    )
                };
                let encoder = if mark.encoder == u32::MAX {
                    "-".to_owned()
                } else {
                    mark.encoder.to_string()
                };
                let mapped = |t: u64| {
                    if t == 0 || t == u64::MAX {
                        "-".to_owned()
                    } else {
                        format!("{:.1}", (host_s(t) - gpu_start) * 1e6)
                    }
                };
                let _ = std::fmt::Write::write_fmt(
                    &mut lines,
                    format_args!(
                        "{}\t{encoder}\t{}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{gpu_start:.6}\t{gpu_end:.6}\t{:.1}\t{}\t{}\t{cpu}\t{gpu}\t{mach_now}\t{npt:.4}\t{}\t{}\n",
                        mark.frame,
                        mark.kind.name(),
                        keys[i],
                        verdicts[i],
                        words(i),
                        if end > start && start != 0 && end != u64::MAX {
                            us((end - start) as f64)
                        } else {
                            f64::NAN
                        },
                        if start != 0 && start != u64::MAX && cb_first != 0 {
                            us(start as f64 - cb_first as f64)
                        } else {
                            f64::NAN
                        },
                        (gpu_end - gpu_start) * 1e6,
                        mapped(start),
                        mapped(end),
                        neighbour(i.checked_sub(1)),
                        neighbour(Some(i + 1)),
                    ),
                );
            }
            if !lines.is_empty() {
                raw_write(&lines);
            }
        }
    }
    {
        let mut map = INDIRECT.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        for e in encoded.iter().filter(|e| e.bound.is_some()) {
            let g = ran_groups(e);
            let one = map.entry(e.shader.hash.clone()).or_default();
            one.0 += 1;
            one.1 += g;
            one.2 = one.2.max(g);
        }
    }
    if gpu_start > 0.0 && gpu_end > gpu_start {
        times.window_command_ns += command_micros * 1000;
        times.window_commands.push((gpu_start, gpu_end));
    }
    POOL.lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .push(samples.buffer);
}

/// For passes `(start, end)` (GPU ticks), the ticks of each that no pass
/// which began earlier (ties: listed earlier) was still running in: every
/// instant the GPU was busy counts once, for the oldest pass running then.
/// The sum is the passes' union.
fn exclusive(spans: &[(u64, u64)]) -> Vec<u64> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| (spans[i].0, i));
    let mut points: Vec<u64> = spans.iter().flat_map(|&(s, e)| [s, e]).collect();
    points.sort_unstable();
    points.dedup();
    let mut owned = vec![0u64; spans.len()];
    // (Running passes by start, oldest on top; ended ones dropped lazily.)
    let mut running: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut next = 0;
    for w in points.windows(2) {
        let (from, to) = (w[0], w[1]);
        while next < order.len() && spans[order[next]].0 <= from {
            running.push(Reverse((spans[order[next]].0, order[next])));
            next += 1;
        }
        while let Some(&Reverse((_, i))) = running.peek() {
            if spans[i].1 <= from {
                running.pop();
            } else {
                break;
            }
        }
        if let Some(&Reverse((_, i))) = running.peek() {
            owned[i] += to - from;
        }
    }
    owned
}

/// A world frame was presented: every 60, the line and the file.
fn pass_frame() {
    let mut guard = PASS_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(times) = guard.as_mut() else { return };
    // (Calibration: GPU ticks over wall time since the last one.)
    if let Some(device) = DEVICE.get() {
        let now = (std::time::Instant::now(), gpu_now(&device.0));
        if let Some((at, ticks)) = times.calibration {
            let wall = now.0.duration_since(at).as_nanos() as f64;
            if now.1 > ticks && wall > 1e8 {
                times.ns_per_tick = wall / (now.1 - ticks) as f64;
                times.calibration = Some(now);
            }
        } else {
            times.calibration = Some(now);
        }
    }
    times.window_frames += 1;
    if times.window_frames < 60 {
        return;
    }
    fn union<T: Copy + PartialOrd + std::ops::Sub<Output = T>>(
        v: &mut [(T, T)],
        zero: T,
        add: impl Fn(T, T) -> T,
    ) -> T {
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut total = zero;
        let mut open: Option<(T, T)> = None;
        for &(s, e) in v.iter() {
            open = match open {
                Some((os, oe)) if s <= oe => Some((os, if e > oe { e } else { oe })),
                Some((os, oe)) => {
                    total = add(total, oe - os);
                    Some((s, e))
                }
                None => Some((s, e)),
            };
        }
        if let Some((os, oe)) = open {
            total = add(total, oe - os);
        }
        total
    }
    let commands_union = union(&mut times.window_commands, 0.0f64, |a, b| a + b);
    let ticks_union = union(&mut times.window_intervals, 0u64, |a, b| a + b);
    times.window_commands_union_ns = (commands_union * 1e9) as u64;
    times.window_passes_union_ns = (ticks_union as f64 * times.ns_per_tick) as u64;
    times.window_commands.clear();
    times.window_intervals.clear();
    {
        let owned = std::mem::take(&mut times.window_owned);
        let spans: Vec<(u64, u64)> = owned.iter().map(|o| (o.0, o.1)).collect();
        for ((_, _, key, program), ticks) in owned.into_iter().zip(exclusive(&spans)) {
            let ns = (ticks as f64 * times.ns_per_tick) as u64;
            if let Some(g) = times.groups.get_mut(&key) {
                g.excl_ns += ns;
            }
            if let Some(p) = program.and_then(|p| times.programs.get_mut(&p)) {
                p.excl_ns += ns;
            }
        }
    }
    let f = times.window_frames as f64;
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    let per = |n: u64| n as f64 / f;
    let sampled: u64 = times.window_ns.iter().sum();
    tracing::info!(
        frames = times.window_frames,
        command_buffers_ms = format!("{:.1}", ms(times.window_command_ns)),
        command_buffers_union_ms = format!("{:.1}", ms(times.window_commands_union_ns)),
        passes_union_ms = format!("{:.1}", ms(times.window_passes_union_ns)),
        bad_samples = BAD_SAMPLES.load(Relaxed),
        clipped_samples = CLIPPED_SAMPLES.load(Relaxed),
        starts_clamped = STARTS_CLAMPED.load(Relaxed),
        wait_flush_title_ms = format!("{:.1}", WAIT_US[0].swap(0, Relaxed) as f64 / 1e3 / f),
        wait_flush_settler_ms = format!("{:.1}", WAIT_US[1].swap(0, Relaxed) as f64 / 1e3 / f),
        wait_in_flight_title_ms = format!("{:.1}", WAIT_US[2].swap(0, Relaxed) as f64 / 1e3 / f),
        wait_in_flight_settler_ms = format!("{:.1}", WAIT_US[3].swap(0, Relaxed) as f64 / 1e3 / f),
        title_flushes_by_line = {
            let mut map = WAITS.lock().unwrap_or_else(|e| e.into_inner());
            let mut v: Vec<(String, (u64, u64))> =
                map.take().unwrap_or_default().into_iter().collect();
            v.sort_by_key(|(_, (us, _))| std::cmp::Reverse(*us));
            v.iter()
                .take(6)
                .map(|(at, (us, n))| {
                    format!("{at}={:.1}ms/{:.1}", *us as f64 / 1e3 / f, *n as f64 / f)
                })
                .collect::<Vec<_>>()
                .join(",")
        },
        passes_span_ms = format!("{:.1}", ms(times.window_span_ns)),
        passes_sum_ms = format!("{:.1}", ms(sampled)),
        render_ms = format!("{:.1}", ms(times.window_ns[0])),
        render_passes = format!("{:.0}", per(times.window_passes[0])),
        clear_passes_untimed = CLEAR_PASSES.load(Relaxed),
        compute_ms = format!("{:.1}", ms(times.window_ns[2])),
        compute_passes = format!("{:.0}", per(times.window_passes[2])),
        concurrent_ms = format!("{:.1}", ms(times.window_ns[3])),
        concurrent_passes = format!("{:.0}", per(times.window_passes[3])),
        accel_ms = format!("{:.1}", ms(times.window_ns[4])),
        accel_passes = format!("{:.0}", per(times.window_passes[4])),
        blit_ms = format!("{:.1}", ms(times.window_ns[5])),
        blit_passes = format!("{:.0}", per(times.window_passes[5])),
        folded_clears = format!("{:.0}", per(times.window_folded)),
        unsampled_passes = P_UNSAMPLED.load(Relaxed),
        ns_per_tick = format!("{:.3}", times.ns_per_tick),
        "GPU passes (per frame, the last frames)"
    );
    times.frames += times.window_frames;
    for k in 0..6 {
        times.ns[k] += times.window_ns[k];
        times.passes[k] += times.window_passes[k];
    }
    times.span_ns += times.window_span_ns;
    times.command_ns += times.window_command_ns;
    times.commands_union_ns += times.window_commands_union_ns;
    times.passes_union_ns += times.window_passes_union_ns;
    times.window_frames = 0;
    times.window_ns = [0; 6];
    times.window_passes = [0; 6];
    times.window_span_ns = 0;
    times.window_command_ns = 0;
    times.window_folded = 0;
    write_passes(times);
}

fn write_passes(times: &PassTimes) {
    use std::fmt::Write;
    let f = times.frames.max(1) as f64;
    let total: u64 = times.ns.iter().sum();
    let mut text = format!(
        "GPU time by pass (counter samples, XH_GPU_PASS_TIMES): {} world frames; per frame: command buffers {:.1} ms (their union {:.1}), passes' union {:.1} ms, passes' span {:.1} ms, passes' sum {:.1} ms\n",
        times.frames,
        times.command_ns as f64 / 1e6 / f,
        times.commands_union_ns as f64 / 1e6 / f,
        times.passes_union_ns as f64 / 1e6 / f,
        times.span_ns as f64 / 1e6 / f,
        total as f64 / 1e6 / f
    );
    for k in Kind::ALL {
        let _ = writeln!(
            text,
            "# {}: {:.1} ms, {:.1} passes a frame",
            k.name(),
            times.ns[k.index()] as f64 / 1e6 / f,
            times.passes[k.index()] as f64 / f
        );
    }
    let excl_all: u64 = times.groups.values().map(|g| g.excl_ns).sum();
    let _ = writeln!(
        text,
        "# exclusive: each instant the GPU was busy counted once, for the oldest pass running then ({:.1} ms a frame); sorted by it",
        excl_all as f64 / 1e6 / f
    );
    text.push_str("# starts_clamped: compute, accel and blit passes whose start sample was before the end of the pass encoded before them in their command buffer; their start was set to that end (before the exclusive rule)\n");
    text.push_str("# exclusive_ms_per_frame\tshare_of_exclusive\tms_per_frame\tpasses_per_frame\tcalls_per_frame\tclipped_passes\tstarts_clamped\tgroup\n");
    let mut groups: Vec<(&String, &PassGroup)> = times.groups.iter().collect();
    groups.sort_by_key(|(_, g)| std::cmp::Reverse(g.excl_ns));
    for (key, g) in groups.iter().take(400) {
        let _ = writeln!(
            text,
            "{:.3}\t{:.1}%\t{:.3}\t{:.1}\t{:.1}\t{}\t{}\t{key}",
            g.excl_ns as f64 / 1e6 / f,
            g.excl_ns as f64 * 100.0 / excl_all.max(1) as f64,
            g.ns as f64 / 1e6 / f,
            g.passes as f64 / f,
            g.calls as f64 / f,
            g.clipped,
            g.starts_clamped
        );
    }
    let _ = std::fs::write(xenora_host::paths::state_dir().join("gpu-passes.txt"), text);
    if let Some(map) = INDIRECT.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let mut rows: Vec<(&String, &(u64, u64, u64))> = map.iter().collect();
        rows.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
        let mut text = format!(
            "Indirect dispatches bounded on the GPU, by program: groups that ran (read back from the bounded records), per world frame ({} frames)\n# dispatches_per_frame\tgroups_per_frame\tmost_groups_in_one\tprogram\n",
            times.frames
        );
        for (hash, (n, g, most)) in rows.iter().take(400) {
            let name = program_name(hash).map_or(String::new(), |t| format!(" {t}"));
            let _ = writeln!(
                text,
                "{:.2}\t{:.0}\t{most}\t{hash}{name}",
                *n as f64 / f,
                *g as f64 / f
            );
        }
        let _ = std::fs::write(
            xenora_host::paths::state_dir().join("gpu-indirect.txt"),
            text,
        );
    }
    if !times.programs.is_empty() {
        let n = times.program_frames.len().max(1) as f64;
        let all: u64 = times.programs.values().map(|g| g.ns).sum();
        let mut text = format!(
            "GPU time by compute program (XH_GPU_PASS_PROGRAMS: {} frames, each compute pass one program); {:.1} ms of compute a frame; sorted by exclusive time\n# ms_per_frame\tshare\tpasses_per_frame\tdispatches_per_frame\tgroups_per_frame\tindirect_records_per_frame\texclusive_ms_per_frame\tclipped_passes\tprogram\n",
            times.program_frames.len(),
            all as f64 / 1e6 / n
        );
        let mut programs: Vec<(&String, &PassGroup)> = times.programs.iter().collect();
        programs.sort_by_key(|(_, g)| std::cmp::Reverse(g.excl_ns));
        for (program, g) in programs.iter().take(400) {
            let name = program_name(program).map_or(String::new(), |t| format!(" {t}"));
            let _ = writeln!(
                text,
                "{:.3}\t{:.1}%\t{:.1}\t{:.1}\t{:.0}\t{:.1}\t{:.3}\t{}\t{program}{name}",
                g.ns as f64 / 1e6 / n,
                g.ns as f64 * 100.0 / all.max(1) as f64,
                g.passes as f64 / n,
                g.calls as f64 / n,
                g.groups as f64 / n,
                g.records as f64 / n,
                g.excl_ns as f64 / 1e6 / n,
                g.clipped
            );
        }
        let _ = std::fs::write(
            xenora_host::paths::state_dir().join("gpu-programs.txt"),
            text,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::NSArray;
    use objc2_metal::{
        MTLAccelerationStructureCommandEncoder as _, MTLAccelerationStructureGeometryDescriptor,
        MTLAccelerationStructureTriangleGeometryDescriptor, MTLAttributeFormat, MTLBuffer as _,
        MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _,
        MTLPrimitiveAccelerationStructureDescriptor, MTLResourceOptions,
    };

    /// Exclusive time: overlap goes to the pass that began first, a pass
    /// that only waits inside an earlier one gets nothing, gaps count for
    /// none, and the total is the union.
    #[test]
    fn exclusive_time_counts_each_instant_once_for_the_oldest_pass() {
        // A long pass 0..100; one waiting inside it 10..90 (zero work of
        // its own); one that outlasts it 50..130; a lone one 200..210; two
        // that begin together 300..320 and 300..310.
        let spans = [
            (0, 100),
            (10, 90),
            (50, 130),
            (200, 210),
            (300, 320),
            (300, 310),
        ];
        let owned = exclusive(&spans);
        assert_eq!(owned, vec![100, 0, 30, 10, 20, 0]);
        let mut v: Vec<(u64, u64)> = spans.to_vec();
        v.sort();
        assert_eq!(owned.iter().sum::<u64>(), 130 + 10 + 20);
        assert!(exclusive(&[]).is_empty());
    }

    /// A blit pass from `blit_pass` gets real timestamps on this GPU.
    #[test]
    fn blit_passes_are_sampled() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let mut slot = Samples::take(&host.device);
        assert!(slot.is_some(), "no counter sample buffer on this GPU");
        let buffer = slot.as_ref().unwrap().buffer.clone();
        let a = host
            .device
            .newBufferWithLength_options(64 << 20, MTLResourceOptions::StorageModePrivate)
            .unwrap();
        let b = host
            .device
            .newBufferWithLength_options(64 << 20, MTLResourceOptions::StorageModePrivate)
            .unwrap();
        let commands = host.queue.commandBuffer().unwrap();
        let blit = commands
            .blitCommandEncoderWithDescriptor(&blit_pass(
                &mut slot,
                &host.device,
                1,
                "copy between buffers",
            ))
            .unwrap();
        // SAFETY: both buffers hold the range.
        unsafe {
            objc2_metal::MTLBlitCommandEncoder::copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&*blit, &a, 0, &b, 0, 64 << 20)
        };
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        let marks = &slot.as_ref().unwrap().marks;
        assert!(
            marks.len() == 1
                && marks[0].kind == Kind::Blit
                && marks[0].native.as_deref() == Some("copy between buffers")
        );
        // SAFETY: the first two samples, shared storage.
        let data = unsafe { buffer.resolveCounterRange(objc2_foundation::NSRange::new(0, 2)) }
            .expect("resolved samples");
        let bytes = data.to_vec();
        let stamp = |i: usize| u64::from_ne_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        let (start, end) = (stamp(0), stamp(1));
        eprintln!(
            "blit pass stamps: start {start} end {end} ticks {}",
            end.wrapping_sub(start)
        );
        assert!(
            start != 0 && start != u64::MAX && end != 0 && end != u64::MAX && end > start,
            "stamps {start} {end}"
        );
    }

    /// An acceleration structure pass made by `accel_encoder` with a lent
    /// sample buffer gets real start and end timestamps on this GPU (what
    /// `accel` rows of `gpu-passes.txt` are read from), and a mark named
    /// for it.
    #[test]
    fn accel_passes_are_sampled() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let Some(buffer) = new_buffer(&host.device) else {
            panic!("no counter sample buffer on this GPU")
        };
        // 4096 triangles of a grid: enough work to take measurable time.
        let n = 4096usize;
        let vertices = host
            .device
            .newBufferWithLength_options(n * 36, MTLResourceOptions::StorageModeShared)
            .unwrap();
        for i in 0..n {
            let (x, y) = ((i % 64) as f32, (i / 64) as f32);
            let v: [f32; 9] = [x, y, 0.0, x + 1.0, y, 0.0, x, y + 1.0, 0.0];
            // SAFETY: triangle `i` of `n`, 36 bytes each.
            unsafe {
                vertices
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(i * 36)
                    .cast::<[f32; 9]>()
                    .write_unaligned(v)
            };
        }
        let geom = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        geom.setVertexBuffer(Some(&vertices));
        geom.setVertexFormat(MTLAttributeFormat::Float3);
        // SAFETY: stride and count describe the buffer above.
        unsafe {
            geom.setVertexStride(12);
            geom.setTriangleCount(n);
        }
        let base: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geom);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[base])));
        let sizes = host.device.accelerationStructureSizesWithDescriptor(&desc);
        let accel = host
            .device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
            .unwrap();
        let scratch = host
            .device
            .newBufferWithLength_options(
                sizes.buildScratchBufferSize.max(256),
                MTLResourceOptions::StorageModePrivate,
            )
            .unwrap();
        let commands = host.queue.commandBuffer().unwrap();
        LENT.with(|l| {
            *l.borrow_mut() = Some((
                Some(Samples {
                    buffer: buffer.clone(),
                    marks: Vec::new(),
                }),
                objc2::Message::retain(&*host.device),
            ))
        });
        let enc = accel_encoder(&commands, "blas build").unwrap();
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &accel, &desc, &scratch, 0,
        );
        enc.endEncoding();
        let samples = LENT
            .with(|l| l.borrow_mut().take())
            .and_then(|(s, _)| s)
            .unwrap();
        commands.commit();
        commands.waitUntilCompleted();
        assert!(commands.error().is_none(), "{:?}", commands.error());
        assert_eq!(samples.marks.len(), 1);
        assert!(
            samples.marks[0].kind == Kind::Accel
                && samples.marks[0].native.as_deref() == Some("blas build")
        );
        // SAFETY: the first two samples, shared storage.
        let data = unsafe { buffer.resolveCounterRange(objc2_foundation::NSRange::new(0, 2)) }
            .expect("resolved samples");
        let bytes = data.to_vec();
        let stamp = |i: usize| u64::from_ne_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        let (start, end) = (stamp(0), stamp(1));
        eprintln!(
            "accel pass stamps: start {start} end {end} ticks {}",
            end.wrapping_sub(start)
        );
        assert!(
            start != 0 && start != u64::MAX && end != 0 && end != u64::MAX,
            "stamps not written: {start} {end}"
        );
        assert!(end > start, "end {end} not after start {start}");
    }
}
