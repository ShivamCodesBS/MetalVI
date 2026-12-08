//! Where the audio endpoint's sound goes: the Mac's default output device.
//!
//! Every render stream of the endpoint (`mmdevice`) is a [`Source`]: a ring of stereo
//! frames the title's audio thread fills one 10 ms period at a time. The device pulls:
//! its render callback ([`Output::render`]) takes what it needs from every started
//! source, adds them up, applies the gain and hands the result to the hardware. Taking
//! frames out is what asks the title for more: a source that holds less than the target
//! gets its period event signalled ([`Output::pace`]), so the title renders exactly as
//! fast as the device plays and the two cannot drift apart.
//!
//! A title's own mixer can be late: asked for a period it fetches its buffers and writes
//! nothing. Such a period is not queued as 10 ms of silence; it is asked for again two
//! milliseconds later ([`Output::not_ready`]), and the queue (50 ms by default) covers
//! the wait. Only when the queue runs dry does the device get silence: an underrun,
//! which is counted.
//!
//! The callback runs on CoreAudio's realtime thread. It touches only atomics and the
//! rings, takes no lock, allocates nothing and prints nothing; signalling the title's
//! events (which takes the wait lock) is left to a thread of ours it wakes with a
//! semaphore.
//!
//! * `XH_AUDIO=0`: no device. A timer plays the part of the hardware (10 ms every 10 ms
//!   of wall time) and the sound is dropped, as before this module existed.
//! * `XH_AUDIO_GAIN=<0..1>`: output gain, default 1.
//! * `XH_AUDIO_LATENCY_MS=<20..200>`: how much sound is kept queued for the device,
//!   default 50.
//! * `XH_AUDIO_DUMP=<path>`: what is handed to the device is also written to a WAV file
//!   (48 kHz, stereo, 16 bit). The header is brought up to date every second, so the
//!   file of a killed process is whole.
//! * `XH_AUDIO_LOG=1`: a line every second: audio played against wall time, peak and RMS
//!   level, underruns, how full the sources are.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::handles;

pub const RATE: u32 = 48_000;
/// Frames in one processing period (10 ms).
pub const PERIOD: usize = (RATE / 100) as usize;
/// Frames a source holds before the device is given any of them, and the level the title
/// is asked to keep it at, when nothing else is said: 50 ms. That is the output's latency
/// and what covers a title whose mixer delivers a period late (`not_ready`): measured on
/// a machine busy with other work, the title in hand was up to 20 ms and more late a few
/// times a minute. `XH_AUDIO_LATENCY_MS=<20..200>` sets it.
const DEFAULT_TARGET: usize = 5 * PERIOD;
/// Capacity of a source's ring (a third of a second).
const RING_FRAMES: usize = 1 << 14;
const MAX_SOURCES: usize = 8;

/// A ring of interleaved stereo frames for one writer thread and one reader thread.
pub struct Ring {
    samples: UnsafeCell<Box<[f32]>>,
    /// Frames written and frames read since the start (they only grow).
    written: AtomicUsize,
    read: AtomicUsize,
}

// SAFETY: the writer only touches the frames between `read` and `read + capacity` it has
// not yet published through `written`, the reader only frames below `written`.
unsafe impl Sync for Ring {}
unsafe impl Send for Ring {}

impl Ring {
    pub fn new(frames: usize) -> Ring {
        assert!(frames.is_power_of_two());
        Ring {
            samples: UnsafeCell::new(vec![0.0; frames * 2].into_boxed_slice()),
            written: AtomicUsize::new(0),
            read: AtomicUsize::new(0),
        }
    }

    fn capacity(&self) -> usize {
        unsafe { (&*self.samples.get()).len() / 2 }
    }

    /// Frames waiting to be read.
    pub fn len(&self) -> usize {
        self.written
            .load(Ordering::Acquire)
            .wrapping_sub(self.read.load(Ordering::Acquire))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writer: appends whole frames, as many as fit. Returns the frames taken.
    pub fn push(&self, frames: &[f32]) -> usize {
        let cap = self.capacity();
        let written = self.written.load(Ordering::Relaxed);
        let free = cap - written.wrapping_sub(self.read.load(Ordering::Acquire));
        let n = (frames.len() / 2).min(free);
        // SAFETY: see the `Sync` note; these frames are not visible to the reader yet.
        let buf = unsafe { &mut *self.samples.get() };
        for i in 0..n {
            let at = (written.wrapping_add(i) & (cap - 1)) * 2;
            buf[at] = frames[i * 2];
            buf[at + 1] = frames[i * 2 + 1];
        }
        self.written
            .store(written.wrapping_add(n), Ordering::Release);
        n
    }

    /// Reader: takes up to `out.len() / 2` frames and hands each sample to `f` with the
    /// place it goes to. Returns the frames taken.
    fn pop_with(&self, out: &mut [f32], f: impl Fn(&mut f32, f32)) -> usize {
        let cap = self.capacity();
        let read = self.read.load(Ordering::Relaxed);
        let n = (out.len() / 2).min(self.written.load(Ordering::Acquire).wrapping_sub(read));
        // SAFETY: frames below `written` are no longer touched by the writer.
        let buf = unsafe { &*self.samples.get() };
        for i in 0..n {
            let at = (read.wrapping_add(i) & (cap - 1)) * 2;
            f(&mut out[i * 2], buf[at]);
            f(&mut out[i * 2 + 1], buf[at + 1]);
        }
        self.read.store(read.wrapping_add(n), Ordering::Release);
        n
    }

    /// Reader: adds up to `out.len() / 2` frames into `out`.
    pub fn pop_add(&self, out: &mut [f32]) -> usize {
        self.pop_with(out, |o, s| *o += s)
    }

    /// Reader: copies up to `out.len() / 2` frames into `out`.
    pub fn pop(&self, out: &mut [f32]) -> usize {
        self.pop_with(out, |o, s| *o = s)
    }

    /// Reader: forgets everything waiting.
    fn discard(&self) {
        self.read
            .store(self.written.load(Ordering::Acquire), Ordering::Release);
    }
}

/// One render stream as the device sees it.
pub struct Source {
    ring: Ring,
    /// The title's period event (it owns the handle and may close it first); 0: none.
    event: u64,
    started: AtomicBool,
    /// Asked by the writer's side (Stop, Reset), done by the reader at its next turn.
    flush: AtomicBool,
    /// Reader's: the ring has filled up since it started or last ran dry, so it is
    /// played; and whether it has run dry before (it then starts again at half the
    /// target: the hole is shorter, and the title fills the rest while it plays).
    primed: AtomicBool,
    ran_dry: AtomicBool,
    /// A period has been asked for and not delivered yet (when, in ms; 0: none).
    asked_at: AtomicU64,
    /// Periods asked for, periods the title answered with nothing (see
    /// [`Output::not_ready`]), and frames that did not fit the ring.
    pub periods: AtomicU64,
    pub not_ready: AtomicU64,
    pub overflowed: AtomicU64,
}

/// A request the title has not answered within this many milliseconds is made again:
/// one period, as a device's clock would signal it. (The title in hand restarts its
/// stream when its event stays unsignalled for a tenth of a second, and it does take
/// a signal now and then without rendering.)
const ASK_AGAIN_MS: u64 = 10;
/// How long after a period the title had nothing for it is asked again.
const RETRY_MS: u64 = 2;

impl Source {
    pub fn started(&self) -> bool {
        self.started.load(Ordering::SeqCst)
    }

    /// Frames delivered and not yet played.
    pub fn queued(&self) -> usize {
        self.ring.len()
    }

    /// Takes queued frames as the device would (tests of the endpoint, which have no
    /// device, look at what a stream produced).
    #[cfg(test)]
    pub fn take_for_test(&self, out: &mut [f32]) -> usize {
        self.ring.pop(out)
    }
}

/// Levels and counters over a stretch of time (the last second, for the logs).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Levels {
    pub frames: u64,
    /// Largest absolute sample and root mean square, of both channels, after the gain
    /// and before the limit; 1.0 is full scale.
    pub peak: f32,
    pub rms: f32,
}

pub fn dbfs(level: f32) -> f32 {
    if level <= 0.0 {
        -120.0
    } else {
        (20.0 * level.log10()).max(-120.0)
    }
}

/// What the device has been given since it started, and how that went.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Totals {
    /// Frames handed to the device, and those of them that came from a source.
    pub frames: u64,
    pub fed: u64,
    /// Times a started, primed source had fewer frames than the device asked for, and
    /// the frames of silence that went out instead.
    pub underruns: u64,
    pub underrun_frames: u64,
    /// Samples beyond full scale, limited to it.
    pub clipped: u64,
    pub callbacks: u64,
    pub largest_callback: u64,
}

pub struct Output {
    sources: [AtomicPtr<Source>; MAX_SOURCES],
    gain: AtomicU32,
    /// The least a source is kept at, in frames.
    least: AtomicUsize,
    /// Tests: the time in milliseconds, in place of the clock (0: the clock).
    time: AtomicU64,
    frames: AtomicU64,
    fed: AtomicU64,
    underruns: AtomicU64,
    underrun_frames: AtomicU64,
    clipped: AtomicU64,
    callbacks: AtomicU64,
    largest_callback: AtomicU64,
    /// Since the levels were last taken: frames, the peak (bits of a non-negative f32,
    /// which order like the numbers) and the sum of squares in units of 2^-32.
    level_frames: AtomicU64,
    level_peak: AtomicU32,
    level_squares: AtomicU64,
    /// The copy for the WAV file, when one is written.
    tap: OnceLock<Ring>,
    tap_lost: AtomicU64,
    /// Wakes the pacing thread after the device took frames.
    wake: OnceLock<Wake>,
    /// Sources taken out of the table, each with the callback count at that moment: the
    /// device may still be in the callback that saw it.
    retired: Mutex<Vec<(usize, u64)>>,
    /// Held for reading by our own threads while they walk the table (`pace`, `fill`),
    /// for writing while removed sources are let go. The device's callback does not
    /// take it: the callback count is what protects it.
    walkers: RwLock<()>,
}

struct Wake(*mut c_void);
// SAFETY: a dispatch semaphore may be signalled and waited on from any thread.
unsafe impl Send for Wake {}
unsafe impl Sync for Wake {}

unsafe extern "C" {
    fn dispatch_semaphore_create(value: isize) -> *mut c_void;
    fn dispatch_semaphore_signal(sem: *mut c_void) -> isize;
    fn dispatch_semaphore_wait(sem: *mut c_void, timeout: u64) -> isize;
    fn dispatch_time(when: u64, delta: i64) -> u64;
}

/// Milliseconds on a clock of ours that starts well above zero (times are compared with
/// times a little in the past, and 0 means "none").
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1_000_000
}

impl Default for Output {
    fn default() -> Self {
        Self::new()
    }
}

impl Output {
    pub fn new() -> Output {
        Output {
            sources: [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_SOURCES],
            gain: AtomicU32::new(1.0f32.to_bits()),
            least: AtomicUsize::new(DEFAULT_TARGET),
            time: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            fed: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            underrun_frames: AtomicU64::new(0),
            clipped: AtomicU64::new(0),
            callbacks: AtomicU64::new(0),
            largest_callback: AtomicU64::new(0),
            level_frames: AtomicU64::new(0),
            level_peak: AtomicU32::new(0),
            level_squares: AtomicU64::new(0),
            tap: OnceLock::new(),
            tap_lost: AtomicU64::new(0),
            wake: OnceLock::new(),
            retired: Mutex::new(Vec::new()),
            walkers: RwLock::new(()),
        }
    }

    pub fn set_gain(&self, gain: f32) {
        self.gain
            .store(gain.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    fn now(&self) -> u64 {
        match self.time.load(Ordering::Relaxed) {
            0 => now_ms(),
            t => t,
        }
    }

    /// The latency: how much sound is kept queued, in milliseconds (20 to 200).
    pub fn set_latency_ms(&self, ms: u32) {
        self.least.store(
            ms.clamp(20, 200) as usize * RATE as usize / 1000,
            Ordering::Relaxed,
        );
    }

    /// A new source for a stream, or `None` when the table is full.
    pub fn add_source(&self, event: u64) -> Option<Arc<Source>> {
        let s = Arc::new(Source {
            ring: Ring::new(RING_FRAMES),
            event,
            started: AtomicBool::new(false),
            flush: AtomicBool::new(false),
            primed: AtomicBool::new(false),
            ran_dry: AtomicBool::new(false),
            asked_at: AtomicU64::new(0),
            periods: AtomicU64::new(0),
            not_ready: AtomicU64::new(0),
            overflowed: AtomicU64::new(0),
        });
        // The table holds a reference of its own.
        let raw = Arc::into_raw(s.clone()) as *mut Source;
        for slot in &self.sources {
            if slot
                .compare_exchange(
                    std::ptr::null_mut(),
                    raw,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                return Some(s);
            }
        }
        // SAFETY: the reference made above, which no slot took.
        unsafe { drop(Arc::from_raw(raw)) };
        None
    }

    /// The stream is gone: the device stops looking at its source.
    pub fn remove_source(&self, s: &Arc<Source>) {
        s.started.store(false, Ordering::SeqCst);
        let raw = Arc::as_ptr(s) as *mut Source;
        for slot in &self.sources {
            if slot
                .compare_exchange(
                    raw,
                    std::ptr::null_mut(),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
                retired.push((raw as usize, self.callbacks.load(Ordering::SeqCst)));
            }
        }
        self.reclaim();
    }

    /// Drops the table's reference to removed sources once no callback can still hold
    /// one: a callback that began after the removal has begun, or none ever ran.
    fn reclaim(&self) {
        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let _nobody_walks = self.walkers.write().unwrap_or_else(|e| e.into_inner());
        let now = self.callbacks.load(Ordering::SeqCst);
        retired.retain(|&(raw, at)| {
            if now > at + 1 || now == 0 {
                // SAFETY: the reference `add_source` gave the table.
                unsafe { drop(Arc::from_raw(raw as *const Source)) };
                false
            } else {
                true
            }
        });
    }

    pub fn start(&self, s: &Source) {
        s.asked_at.store(0, Ordering::SeqCst);
        s.started.store(true, Ordering::SeqCst);
        self.pace();
    }

    /// What is queued stays queued (and is played after the next start) unless `flush`.
    pub fn stop(&self, s: &Source, flush: bool) {
        s.started.store(false, Ordering::SeqCst);
        if flush {
            s.flush.store(true, Ordering::SeqCst);
        }
    }

    /// The title's side: one period (or the rest of one) of interleaved stereo frames.
    pub fn deliver(&self, s: &Source, frames: &[f32]) {
        let taken = s.ring.push(frames);
        s.overflowed
            .fetch_add((frames.len() / 2 - taken) as u64, Ordering::Relaxed);
        s.asked_at.store(0, Ordering::SeqCst);
        self.pace();
    }

    /// The title's side: it was asked for a period and had no audio ready (it fetched
    /// its buffers and wrote none of them). Nothing is queued; the period is asked for
    /// again shortly, and what is already queued covers the wait. Queuing the silence
    /// instead would put a 10 ms hole into the sound each time the title's mixer is a
    /// few milliseconds late.
    pub fn not_ready(&self, s: &Source) {
        s.not_ready.fetch_add(1, Ordering::Relaxed);
        s.asked_at
            .store(self.now() - (ASK_AGAIN_MS - RETRY_MS), Ordering::SeqCst);
    }

    /// The level sources are kept at: the latency asked for, and at least what the
    /// device takes at once and two periods more.
    pub fn target(&self) -> usize {
        let least = self.least.load(Ordering::Relaxed);
        least
            .max(self.largest_callback.load(Ordering::Relaxed) as usize + 2 * PERIOD)
            .min(RING_FRAMES * 3 / 4)
    }

    /// Asks the title for a period on every started stream when the emptiest of them is
    /// below the target (the streams of one title are rendered together, so they are
    /// asked together). One request at a time: the next is made when the period arrives.
    /// Returns the number of events signalled.
    pub fn pace(&self) -> usize {
        let _walking = self.walkers.read().unwrap_or_else(|e| e.into_inner());
        let started: Vec<&Source> = self
            .sources
            .iter()
            .map(|slot| slot.load(Ordering::SeqCst))
            .filter(|p| !p.is_null())
            // SAFETY: a source found in the table is not let go while `walkers` is held
            // for reading.
            .map(|p| unsafe { &*p })
            .filter(|s| s.started())
            .collect();
        let Some(least) = started.iter().map(|s| s.queued()).min() else {
            return 0;
        };
        if least >= self.target() {
            return 0;
        }
        let now = self.now();
        let mut signalled = 0;
        for s in started {
            let asked = s.asked_at.load(Ordering::SeqCst);
            if asked != 0 && now.saturating_sub(asked) < ASK_AGAIN_MS {
                continue;
            }
            s.asked_at.store(now, Ordering::SeqCst);
            s.periods.fetch_add(1, Ordering::Relaxed);
            if let Some(e) = handles::get(s.event) {
                e.set_signaled();
                signalled += 1;
            }
        }
        signalled
    }

    /// The device's side: fills `out` (interleaved stereo) with the next frames.
    /// Realtime-safe: atomics and the rings only.
    pub fn render(&self, out: &mut [f32]) {
        let frames = out.len() / 2;
        out.fill(0.0);
        self.callbacks.fetch_add(1, Ordering::SeqCst);
        self.largest_callback
            .fetch_max(frames as u64, Ordering::Relaxed);
        let target = self.target();
        let mut fed = 0;
        for slot in &self.sources {
            let p = slot.load(Ordering::SeqCst);
            if p.is_null() {
                continue;
            }
            // SAFETY: a source stays allocated until a later callback than the one that
            // last saw it in the table has begun (`reclaim`).
            let s = unsafe { &*p };
            if s.flush.swap(false, Ordering::SeqCst) {
                s.ring.discard();
                s.primed.store(false, Ordering::Relaxed);
                s.ran_dry.store(false, Ordering::Relaxed);
            }
            if !s.started() {
                continue;
            }
            if !s.primed.load(Ordering::Relaxed) {
                let enough = if s.ran_dry.load(Ordering::Relaxed) {
                    (target / 2).max(frames)
                } else {
                    target
                };
                if s.ring.len() < enough {
                    continue;
                }
                s.primed.store(true, Ordering::Relaxed);
            }
            let got = s.ring.pop_add(out);
            fed = fed.max(got);
            if got < frames {
                // Ran dry: one gap now, and no more until the title has caught up.
                self.underruns.fetch_add(1, Ordering::Relaxed);
                self.underrun_frames
                    .fetch_add((frames - got) as u64, Ordering::Relaxed);
                s.primed.store(false, Ordering::Relaxed);
                s.ran_dry.store(true, Ordering::Relaxed);
            }
        }
        let gain = f32::from_bits(self.gain.load(Ordering::Relaxed));
        let (mut peak, mut squares, mut clipped) = (0.0f32, 0.0f64, 0u64);
        for v in out.iter_mut() {
            let x = *v * gain;
            let a = x.abs();
            peak = peak.max(a);
            squares += f64::from(x) * f64::from(x);
            if a > 1.0 {
                clipped += 1;
            }
            // Not-a-number (a title's bad sample) must not reach the device.
            *v = if x.is_finite() {
                x.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        if peak.is_finite() {
            self.level_peak.fetch_max(peak.to_bits(), Ordering::Relaxed);
        }
        if squares.is_finite() {
            self.level_squares
                .fetch_add((squares * 4_294_967_296.0) as u64, Ordering::Relaxed);
        }
        self.level_frames
            .fetch_add(frames as u64, Ordering::Relaxed);
        self.clipped.fetch_add(clipped, Ordering::Relaxed);
        self.fed.fetch_add(fed as u64, Ordering::Relaxed);
        self.frames.fetch_add(frames as u64, Ordering::Relaxed);
        if let Some(tap) = self.tap.get() {
            let taken = tap.push(out);
            self.tap_lost
                .fetch_add((frames - taken) as u64, Ordering::Relaxed);
        }
        if let Some(w) = self.wake.get() {
            // SAFETY: a semaphore made by `dispatch_semaphore_create`, never released.
            unsafe { dispatch_semaphore_signal(w.0) };
        }
    }

    pub fn totals(&self) -> Totals {
        Totals {
            frames: self.frames.load(Ordering::Relaxed),
            fed: self.fed.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            underrun_frames: self.underrun_frames.load(Ordering::Relaxed),
            clipped: self.clipped.load(Ordering::Relaxed),
            callbacks: self.callbacks.load(Ordering::Relaxed),
            largest_callback: self.largest_callback.load(Ordering::Relaxed),
        }
    }

    /// The levels since the last call.
    pub fn take_levels(&self) -> Levels {
        let frames = self.level_frames.swap(0, Ordering::Relaxed);
        let peak = f32::from_bits(self.level_peak.swap(0, Ordering::Relaxed));
        let squares = self.level_squares.swap(0, Ordering::Relaxed) as f64 / 4_294_967_296.0;
        let rms = if frames == 0 {
            0.0
        } else {
            (squares / (frames * 2) as f64).sqrt() as f32
        };
        Levels { frames, peak, rms }
    }

    /// Periods the title had nothing ready for, over the sources now in the table.
    pub fn not_ready_periods(&self) -> u64 {
        let _walking = self.walkers.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `pace`.
        self.sources
            .iter()
            .map(|slot| slot.load(Ordering::SeqCst))
            .filter(|p| !p.is_null())
            .map(|p| unsafe { (*p).not_ready.load(Ordering::Relaxed) })
            .sum()
    }

    /// Started sources and the frames queued in the emptiest and the fullest.
    fn fill(&self) -> (usize, usize, usize) {
        let _walking = self.walkers.read().unwrap_or_else(|e| e.into_inner());
        let queued: Vec<usize> = self
            .sources
            .iter()
            .map(|slot| slot.load(Ordering::SeqCst))
            .filter(|p| !p.is_null())
            // SAFETY: as in `pace`.
            .map(|p| unsafe { &*p })
            .filter(|s| s.started())
            .map(|s| s.queued())
            .collect();
        (
            queued.len(),
            queued.iter().copied().min().unwrap_or(0),
            queued.iter().copied().max().unwrap_or(0),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// The WAV file
// ---------------------------------------------------------------------------------------------

/// A 16-bit stereo WAV file that is valid after every [`Wav::finish_header`].
pub struct Wav<W: Write + Seek> {
    file: W,
    frames: u64,
}

impl<W: Write + Seek> Wav<W> {
    pub fn new(mut file: W) -> std::io::Result<Wav<W>> {
        file.write_all(&Self::header(0))?;
        Ok(Wav { file, frames: 0 })
    }

    fn header(frames: u64) -> [u8; 44] {
        let data = (frames * 4).min(u64::from(u32::MAX - 36)) as u32;
        let mut h = [0u8; 44];
        h[0..4].copy_from_slice(b"RIFF");
        h[4..8].copy_from_slice(&(36 + data).to_le_bytes());
        h[8..16].copy_from_slice(b"WAVEfmt ");
        h[16..20].copy_from_slice(&16u32.to_le_bytes());
        h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
        h[22..24].copy_from_slice(&2u16.to_le_bytes());
        h[24..28].copy_from_slice(&RATE.to_le_bytes());
        h[28..32].copy_from_slice(&(RATE * 4).to_le_bytes());
        h[32..34].copy_from_slice(&4u16.to_le_bytes());
        h[34..36].copy_from_slice(&16u16.to_le_bytes());
        h[36..40].copy_from_slice(b"data");
        h[40..44].copy_from_slice(&data.to_le_bytes());
        h
    }

    /// Appends interleaved stereo frames (full scale 1.0).
    pub fn write(&mut self, frames: &[f32]) -> std::io::Result<()> {
        let mut bytes = Vec::with_capacity(frames.len() * 2);
        for &s in frames {
            bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        }
        self.frames += (frames.len() / 2) as u64;
        self.file.write_all(&bytes)
    }

    /// Writes the sizes of what has been appended so far into the header.
    pub fn finish_header(&mut self) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&Self::header(self.frames))?;
        self.file.seek(SeekFrom::End(0))?;
        self.file.flush()
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn into_inner(self) -> W {
        self.file
    }
}

// ---------------------------------------------------------------------------------------------
// The process's output: device, pacing thread, logs
// ---------------------------------------------------------------------------------------------

static OUTPUT: OnceLock<Output> = OnceLock::new();
/// What the device is, for the logs: `None` until it is started.
static DEVICE: OnceLock<String> = OnceLock::new();
static DEVICE_STARTED: OnceLock<Instant> = OnceLock::new();
static LAST_SECOND: Mutex<Option<Levels>> = Mutex::new(None);

/// The process's output. The device behind it starts with [`start_device`].
pub fn output() -> &'static Output {
    OUTPUT.get_or_init(Output::new)
}

/// Starts the device and the pacing thread, once (the first stream does it, so a process
/// that never renders opens no device). Not in unit tests: they play the device's part
/// themselves.
pub fn start_device() {
    static ONCE: Once = Once::new();
    if cfg!(test) {
        return;
    }
    ONCE.call_once(|| {
        let out = output();
        if let Some(gain) = std::env::var("XH_AUDIO_GAIN").ok().and_then(|v| v.parse::<f32>().ok()) {
            out.set_gain(gain);
        }
        if let Some(ms) = std::env::var("XH_AUDIO_LATENCY_MS").ok().and_then(|v| v.parse::<u32>().ok()) {
            out.set_latency_ms(ms);
        }
        let dump = std::env::var_os("XH_AUDIO_DUMP").and_then(|path| match std::fs::File::create(&path).and_then(Wav::new) {
            Ok(wav) => {
                let _ = out.tap.set(Ring::new(1 << 16));
                eprintln!("[xhost] audio: what is played is written to {}", path.to_string_lossy());
                Some(wav)
            }
            Err(e) => {
                eprintln!("[xhost] audio: XH_AUDIO_DUMP={}: {e}", path.to_string_lossy());
                None
            }
        });
        // SAFETY: plain creation call; the semaphore lives as long as the process.
        let _ = out.wake.set(Wake(unsafe { dispatch_semaphore_create(0) }));
        let wanted = std::env::var("XH_AUDIO").map_or(true, |v| v != "0");
        let device = if wanted {
            match unsafe { coreaudio::start() } {
                Ok(what) => what,
                Err(why) => {
                    eprintln!("[xhost] audio: no output device ({why}): the title's sound is dropped");
                    timer_device();
                    "none (timer)".to_string()
                }
            }
        } else {
            timer_device();
            "none (XH_AUDIO=0, timer)".to_string()
        };
        let gain = f32::from_bits(out.gain.load(Ordering::Relaxed));
        eprintln!("[xhost] audio: output device: {device}; {RATE} Hz stereo, gain {gain}, {} ms kept queued", out.target() * 1000 / RATE as usize);
        let _ = DEVICE.set(device);
        let _ = DEVICE_STARTED.set(Instant::now());
        let _ = std::thread::Builder::new().name("xhost-audio".into()).spawn(move || pacing_thread(dump));
    });
}

/// The audio threads of ours ask for the scheduler's interactive class: a request to the
/// title that waits behind ordinary work is a hole in the sound.
fn urgent_thread() {
    // SAFETY: sets the calling thread's own class; a failure changes nothing.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
}

/// Stands in for the hardware: 10 ms of audio every 10 ms of wall time, thrown away.
fn timer_device() {
    let _ = std::thread::Builder::new()
        .name("xhost-audio-timer".into())
        .spawn(|| {
            urgent_thread();
            let period = Duration::from_millis(10);
            let mut next = Instant::now() + period;
            let mut buf = [0.0f32; PERIOD * 2];
            loop {
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                } else if now - next > period * 10 {
                    next = now; // far behind (the process was stopped): no replay of the backlog
                }
                next += period;
                output().render(&mut buf);
            }
        });
}

/// Signals the title's events as the device takes frames, feeds the WAV file, and once a
/// second takes the levels (and prints them with `XH_AUDIO_LOG=1`).
fn pacing_thread(mut dump: Option<Wav<std::fs::File>>) {
    urgent_thread();
    let out = output();
    let log = std::env::var("XH_AUDIO_LOG").is_ok_and(|v| v == "1");
    let wake = out.wake.get().map(|w| w.0);
    let mut chunk = vec![0.0f32; 4096];
    let mut second = Instant::now();
    let mut before = out.totals();
    let mut not_ready_before = 0;
    loop {
        match wake {
            // SAFETY: the process's semaphore. At most 2 ms: a period the title had
            // nothing for is asked for again after that long.
            Some(w) => unsafe {
                dispatch_semaphore_wait(w, dispatch_time(0, 2_000_000));
            },
            None => std::thread::sleep(Duration::from_millis(2)),
        }
        out.pace();
        out.reclaim();
        if let (Some(wav), Some(tap)) = (dump.as_mut(), out.tap.get()) {
            loop {
                let n = tap.pop(&mut chunk);
                if n == 0 || wav.write(&chunk[..n * 2]).is_err() {
                    break;
                }
            }
        }
        let elapsed = second.elapsed();
        if elapsed >= Duration::from_secs(1) {
            second = Instant::now();
            let levels = out.take_levels();
            *LAST_SECOND.lock().unwrap_or_else(|e| e.into_inner()) = Some(levels);
            if let Some(wav) = dump.as_mut() {
                let _ = wav.finish_header();
            }
            let t = out.totals();
            if log {
                let (streams, least, most) = out.fill();
                let not_ready = out.not_ready_periods();
                eprintln!(
                    "[xhost] audio: {:.3} s played in {:.3} s; peak {:.1} dBFS, rms {:.1} dBFS; {} underruns ({} frames), {} clipped; {} periods not ready; {streams} streams started, {least}..{most} frames queued (target {}); device takes up to {} frames",
                    (t.frames - before.frames) as f64 / f64::from(RATE),
                    elapsed.as_secs_f64(),
                    dbfs(levels.peak),
                    dbfs(levels.rms),
                    t.underruns - before.underruns,
                    t.underrun_frames - before.underrun_frames,
                    t.clipped - before.clipped,
                    not_ready.saturating_sub(not_ready_before),
                    out.target(),
                    t.largest_callback,
                );
                not_ready_before = not_ready;
            }
            before = t;
        }
    }
}

/// For the stats line: what the device has played against wall time, and what went
/// wrong. `None` before the device has started.
pub fn stats() -> Option<String> {
    let started = DEVICE_STARTED.get()?;
    let t = output().totals();
    let wall = started.elapsed().as_secs_f64();
    let played = t.frames as f64 / f64::from(RATE);
    let levels = LAST_SECOND
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .unwrap_or_default();
    Some(format!(
        "audio: {played:.2} s played in {wall:.2} s ({:+.0} ppm), {:.2} s from the title; {} underruns ({} frames), {} clipped; last second peak {:.1} dBFS, rms {:.1} dBFS",
        (played / wall.max(1e-9) - 1.0) * 1e6,
        t.fed as f64 / f64::from(RATE),
        t.underruns,
        t.underrun_frames,
        t.clipped,
        dbfs(levels.peak),
        dbfs(levels.rms),
    ))
}

// ---------------------------------------------------------------------------------------------
// CoreAudio: the default output unit, pulling through `Output::render`
// ---------------------------------------------------------------------------------------------

mod coreaudio {
    use super::{RATE, output};
    use std::ffi::c_void;

    #[repr(C)]
    struct ComponentDescription {
        kind: u32,
        sub_kind: u32,
        manufacturer: u32,
        flags: u32,
        flags_mask: u32,
    }

    /// `AudioStreamBasicDescription`.
    #[repr(C)]
    #[derive(Default)]
    struct StreamDescription {
        sample_rate: f64,
        format_id: u32,
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels_per_frame: u32,
        bits_per_channel: u32,
        reserved: u32,
    }

    #[repr(C)]
    struct Buffer {
        channels: u32,
        byte_size: u32,
        data: *mut c_void,
    }

    /// `AudioBufferList` with its one (interleaved) buffer.
    #[repr(C)]
    struct BufferList {
        count: u32,
        buffers: [Buffer; 1],
    }

    type RenderCallback = unsafe extern "C" fn(
        *mut c_void,
        *mut u32,
        *const c_void,
        u32,
        u32,
        *mut BufferList,
    ) -> i32;

    #[repr(C)]
    struct CallbackStruct {
        proc_: RenderCallback,
        context: *mut c_void,
    }

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn AudioComponentFindNext(
            after: *mut c_void,
            description: *const ComponentDescription,
        ) -> *mut c_void;
        fn AudioComponentInstanceNew(component: *mut c_void, out: *mut *mut c_void) -> i32;
        fn AudioUnitSetProperty(
            unit: *mut c_void,
            id: u32,
            scope: u32,
            element: u32,
            data: *const c_void,
            size: u32,
        ) -> i32;
        fn AudioUnitGetProperty(
            unit: *mut c_void,
            id: u32,
            scope: u32,
            element: u32,
            data: *mut c_void,
            size: *mut u32,
        ) -> i32;
        fn AudioUnitInitialize(unit: *mut c_void) -> i32;
        fn AudioOutputUnitStart(unit: *mut c_void) -> i32;
    }

    const fn four(code: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*code)
    }
    const TYPE_OUTPUT: u32 = four(b"auou");
    const SUBTYPE_DEFAULT_OUTPUT: u32 = four(b"def ");
    const MANUFACTURER_APPLE: u32 = four(b"appl");
    const FORMAT_LINEAR_PCM: u32 = four(b"lpcm");
    const FLAG_FLOAT_PACKED: u32 = 1 | 8;
    const PROPERTY_STREAM_FORMAT: u32 = 8;
    const PROPERTY_SET_RENDER_CALLBACK: u32 = 23;
    const SCOPE_INPUT: u32 = 1;
    const SCOPE_OUTPUT: u32 = 2;

    /// The device asks for `frames` frames. Runs on CoreAudio's realtime thread.
    unsafe extern "C" fn render(
        _context: *mut c_void,
        _flags: *mut u32,
        _time: *const c_void,
        _bus: u32,
        frames: u32,
        data: *mut BufferList,
    ) -> i32 {
        unsafe {
            if data.is_null() || (*data).count == 0 {
                return 0;
            }
            let b = &mut (*data).buffers[0];
            let samples = (frames as usize * 2).min(b.byte_size as usize / 4);
            if !b.data.is_null() {
                output().render(std::slice::from_raw_parts_mut(b.data as *mut f32, samples));
            }
        }
        0
    }

    /// Opens the default output unit with our format on its input side (the unit converts
    /// to whatever the hardware runs at) and starts it. Returns a description of it.
    pub unsafe fn start() -> Result<String, String> {
        unsafe {
            let description = ComponentDescription {
                kind: TYPE_OUTPUT,
                sub_kind: SUBTYPE_DEFAULT_OUTPUT,
                manufacturer: MANUFACTURER_APPLE,
                flags: 0,
                flags_mask: 0,
            };
            let component = AudioComponentFindNext(std::ptr::null_mut(), &description);
            if component.is_null() {
                return Err("no default output unit".to_string());
            }
            let mut unit = std::ptr::null_mut();
            let check = |status: i32, what: &str| {
                if status == 0 {
                    Ok(())
                } else {
                    Err(format!("{what}: status {status}"))
                }
            };
            check(
                AudioComponentInstanceNew(component, &mut unit),
                "AudioComponentInstanceNew",
            )?;
            let format = StreamDescription {
                sample_rate: f64::from(RATE),
                format_id: FORMAT_LINEAR_PCM,
                format_flags: FLAG_FLOAT_PACKED,
                bytes_per_packet: 8,
                frames_per_packet: 1,
                bytes_per_frame: 8,
                channels_per_frame: 2,
                bits_per_channel: 32,
                reserved: 0,
            };
            check(
                AudioUnitSetProperty(
                    unit,
                    PROPERTY_STREAM_FORMAT,
                    SCOPE_INPUT,
                    0,
                    (&raw const format).cast(),
                    size_of::<StreamDescription>() as u32,
                ),
                "stream format",
            )?;
            let callback = CallbackStruct {
                proc_: render,
                context: std::ptr::null_mut(),
            };
            check(
                AudioUnitSetProperty(
                    unit,
                    PROPERTY_SET_RENDER_CALLBACK,
                    SCOPE_INPUT,
                    0,
                    (&raw const callback).cast(),
                    size_of::<CallbackStruct>() as u32,
                ),
                "render callback",
            )?;
            check(AudioUnitInitialize(unit), "AudioUnitInitialize")?;
            // What the hardware side runs at, for the log.
            let mut hardware = StreamDescription::default();
            let mut size = size_of::<StreamDescription>() as u32;
            let known = AudioUnitGetProperty(
                unit,
                PROPERTY_STREAM_FORMAT,
                SCOPE_OUTPUT,
                0,
                (&raw mut hardware).cast(),
                &mut size,
            ) == 0;
            check(AudioOutputUnitStart(unit), "AudioOutputUnitStart")?;
            Ok(if known {
                format!(
                    "the system's default output ({} Hz, {} channels)",
                    hardware.sample_rate, hardware.channels_per_frame
                )
            } else {
                "the system's default output".to_string()
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::sync::{CreateEventA, WaitForSingleObject};

    fn period(value: f32) -> Vec<f32> {
        vec![value; PERIOD * 2]
    }

    #[test]
    fn ring_keeps_frames_in_order_and_refuses_what_does_not_fit() {
        let r = Ring::new(8);
        assert_eq!(r.push(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]), 3);
        let mut out = [10.0f32; 4];
        assert_eq!(r.pop_add(&mut out), 2);
        assert_eq!(out, [11.0, 9.0, 12.0, 8.0]);
        // Six free frames (one still waiting): seven do not fit, and the ring wraps.
        let more: Vec<f32> = (0..14).map(|i| i as f32).collect();
        assert_eq!(r.push(&more), 7);
        assert_eq!(r.len(), 8);
        assert_eq!(r.push(&[9.0, 9.0]), 0, "full");
        let mut all = [0.0f32; 20];
        assert_eq!(r.pop(&mut all), 8);
        assert_eq!(&all[..6], &[3.0, -3.0, 0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&all[14..16], &[12.0, 13.0]);
        assert!(r.is_empty());
    }

    #[test]
    fn a_source_is_played_once_it_holds_the_target_and_the_device_asks_for_more() {
        unsafe { crate::teb::setup_thread() };
        let out = Output::new();
        out.set_latency_ms(30);
        out.time.store(5_000, Ordering::Relaxed);
        let event = unsafe { CreateEventA(0, 0, 0, std::ptr::null()) };
        let waiting = || unsafe { WaitForSingleObject(event, 0) } == 0;
        let s = out.add_source(event).unwrap();
        assert_eq!(out.pace(), 0, "a stream that is not started is not asked");
        out.start(&s);
        assert!(waiting(), "Start asks for the first period");

        // Two periods are below the target: nothing is played yet, and each delivery
        // asks for the next period.
        let mut buf = [9.0f32; PERIOD * 2];
        out.deliver(&s, &period(0.25));
        assert!(waiting());
        out.deliver(&s, &period(0.25));
        assert!(waiting());
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.0), "not primed: silence");
        assert_eq!(
            out.totals().underruns,
            0,
            "waiting for the first periods is not an underrun"
        );
        out.deliver(&s, &period(0.25));
        assert!(!waiting(), "three periods queued: the title is left alone");
        assert_eq!(s.queued(), 3 * PERIOD);

        // The device takes a period: it gets the title's samples, and the title is asked
        // for one more period, once.
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.25));
        assert_eq!(out.pace(), 1);
        assert_eq!(out.pace(), 0, "one request at a time");
        assert!(waiting());
        assert!(!waiting(), "an auto-reset event, signalled once");
        // A request not answered within a period is made again, as a device's clock
        // would; one the title answered with nothing, two milliseconds later.
        out.time.store(5_009, Ordering::Relaxed);
        assert_eq!(out.pace(), 0);
        out.time.store(5_010, Ordering::Relaxed);
        assert_eq!(out.pace(), 1);
        assert!(waiting());
        out.not_ready(&s);
        assert_eq!(
            s.queued(),
            2 * PERIOD,
            "nothing is queued for a period that was not ready"
        );
        out.time.store(5_011, Ordering::Relaxed);
        assert_eq!(out.pace(), 0);
        out.time.store(5_012, Ordering::Relaxed);
        assert_eq!(out.pace(), 1);
        assert!(waiting());
        out.deliver(&s, &period(0.5));
        assert_eq!(s.queued(), 3 * PERIOD);
        let t = out.totals();
        assert_eq!(
            (t.frames, t.fed, t.underruns),
            (2 * PERIOD as u64, PERIOD as u64, 0)
        );
        let levels = out.take_levels();
        assert_eq!(levels.frames, 2 * PERIOD as u64);
        assert_eq!(levels.peak, 0.25);
        assert!(
            (levels.rms - 0.25 / 2f32.sqrt()).abs() < 1e-4,
            "half of the frames were silence: {}",
            levels.rms
        );
        assert_eq!(out.take_levels(), Levels::default());

        // The title falls behind: the device plays what there is, counts one underrun,
        // and waits for the target again before it plays more.
        let mut big = [0.0f32; 4 * PERIOD * 2];
        out.render(&mut big);
        assert_eq!(big[0], 0.25);
        assert_eq!(big[2 * PERIOD * 2], 0.5);
        assert_eq!(big[3 * PERIOD * 2], 0.0);
        let t = out.totals();
        assert_eq!((t.underruns, t.underrun_frames), (1, PERIOD as u64));
        // The device now takes four periods at once, so the target is six; after running
        // dry a source is played again from half of that.
        assert_eq!(out.target(), 6 * PERIOD);
        out.deliver(&s, &period(0.5));
        out.deliver(&s, &period(0.5));
        out.render(&mut buf);
        assert!(
            buf.iter().all(|&v| v == 0.0),
            "two periods are not half the target"
        );
        assert_eq!(
            out.totals().underruns,
            1,
            "no second underrun while it catches up"
        );
        out.deliver(&s, &period(0.5));
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.5), "three are");
        out.render(&mut buf);

        // Stop keeps what is queued, a flush drops it at the device's next turn.
        out.stop(&s, false);
        assert_eq!(out.pace(), 0);
        out.render(&mut buf);
        assert_eq!(s.queued(), PERIOD);
        out.stop(&s, true);
        out.render(&mut buf);
        assert_eq!(s.queued(), 0);

        out.remove_source(&s);
        assert_eq!(
            Arc::strong_count(&s),
            2,
            "the device may still be looking at it"
        );
        out.render(&mut buf);
        out.render(&mut buf);
        out.reclaim();
        assert_eq!(Arc::strong_count(&s), 1);
        crate::handles::close(event);
    }

    #[test]
    fn sources_are_added_up_gained_and_limited() {
        let out = Output::new();
        out.set_latency_ms(30);
        let (a, b) = (out.add_source(0).unwrap(), out.add_source(0).unwrap());
        out.start(&a);
        out.start(&b);
        for _ in 0..3 {
            out.deliver(&a, &period(0.5));
            out.deliver(&b, &period(0.25));
        }
        let mut buf = [0.0f32; PERIOD * 2];
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.75));
        out.set_gain(0.5);
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.375));
        assert_eq!(out.totals().clipped, 0);

        // Beyond full scale: limited and counted; not-a-number becomes silence.
        out.set_gain(4.0); // clamped to 1
        out.render(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.75), "the last queued period");
        let mut loud = period(0.9);
        loud[0] = f32::NAN;
        out.deliver(&a, &loud);
        out.deliver(&b, &period(0.9));
        out.take_levels();
        out.render(&mut buf);
        assert_eq!(buf[0], 0.0);
        assert!(buf[1..].iter().all(|&v| v == 1.0));
        assert_eq!(out.totals().clipped, PERIOD as u64 * 2 - 1);
        assert!((out.take_levels().peak - 1.8).abs() < 1e-6);

        // The table has eight places.
        let more: Vec<_> = (0..MAX_SOURCES).map(|_| out.add_source(0)).collect();
        assert_eq!(more.iter().filter(|s| s.is_some()).count(), MAX_SOURCES - 2);
    }

    #[test]
    fn streams_of_one_title_are_asked_together() {
        unsafe { crate::teb::setup_thread() };
        let out = Output::new();
        out.set_latency_ms(30);
        out.time.store(5_000, Ordering::Relaxed);
        let events = unsafe {
            [
                CreateEventA(0, 0, 0, std::ptr::null()),
                CreateEventA(0, 0, 0, std::ptr::null()),
            ]
        };
        let waiting = |e: u64| unsafe { WaitForSingleObject(e, 0) } == 0;
        let (a, b) = (
            out.add_source(events[0]).unwrap(),
            out.add_source(events[1]).unwrap(),
        );
        out.start(&a);
        assert!(waiting(events[0]));
        for _ in 0..3 {
            out.deliver(&a, &period(0.1));
        }
        while waiting(events[0]) {}
        // The second stream starts empty: both are asked, though the first is full.
        out.start(&b);
        assert!(waiting(events[0]) && waiting(events[1]));
        for e in events {
            crate::handles::close(e);
        }
        // Closed events are skipped, not an error.
        out.deliver(&a, &period(0.1));
        out.deliver(&b, &period(0.1));
        assert_eq!(out.pace(), 0);
    }

    #[test]
    fn the_wav_file_is_whole_after_every_header_update() {
        let mut wav = Wav::new(std::io::Cursor::new(Vec::new())).unwrap();
        wav.write(&[0.0, 1.0, -1.0, 0.5, 2.0, -2.0]).unwrap();
        wav.finish_header().unwrap();
        wav.write(&[0.25, -0.25]).unwrap();
        assert_eq!(wav.frames(), 4);
        let bytes = wav.into_inner().into_inner();
        assert_eq!(bytes.len(), 44 + 16);
        assert_eq!(&bytes[0..4], b"RIFF");
        // The header says three frames (the last update), the samples follow it.
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 12);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 48);
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            48_000
        );
        let sample =
            |i: usize| i16::from_le_bytes(bytes[44 + 2 * i..46 + 2 * i].try_into().unwrap());
        assert_eq!(
            [
                sample(0),
                sample(1),
                sample(2),
                sample(3),
                sample(4),
                sample(5)
            ],
            [0, 32767, -32767, 16384, 32767, -32767]
        );
    }

    #[test]
    fn levels_in_decibels() {
        assert_eq!(dbfs(1.0), 0.0);
        assert!((dbfs(0.5) + 6.0206).abs() < 1e-3);
        assert_eq!(dbfs(0.0), -120.0);
    }
}
