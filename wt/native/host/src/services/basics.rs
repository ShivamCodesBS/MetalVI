//! The handful of kernel32 calls the CRT's `__security_init_cookie` makes
//! before anything else, used to prove the loader/binder plumbing end to end.

use crate::registry::Registry;
use crate::{guest_fn, reg, teb};

guest_fn! { fn GetCurrentProcessId() -> u32 { teb::PROCESS_ID } }
guest_fn! { fn GetCurrentThreadId() -> u32 { teb::current_thread_id() } }

guest_fn! {
    /// 100 ns intervals since 1601-01-01.
    fn GetSystemTimeAsFileTime(out: *mut u64) {
        let mut tv: libc::timeval = unsafe { std::mem::zeroed() };
        unsafe { libc::gettimeofday(&mut tv, std::ptr::null_mut()) };
        let t = (tv.tv_sec as u64 + 11_644_473_600) * 10_000_000 + tv.tv_usec as u64 * 10;
        unsafe { out.write_unaligned(t) };
    }
}

guest_fn! {
    /// 10 MHz counter, matching `QueryPerformanceFrequency` below.
    fn QueryPerformanceCounter(out: *mut i64) -> i32 {
        unsafe { out.write_unaligned(title_clock_100ns()) };
        1
    }
}

/// The monotonic clock in 100 ns units.
fn real_100ns() -> i64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts) };
    ts.tv_sec * 10_000_000 + ts.tv_nsec / 100
}

/// `XH_CLOCK_PACE_MS=<ms>` (off by default: the title's clock is real time): a
/// presented frame lets the title's clock (`QueryPerformanceCounter`, `GetTickCount64`)
/// run on at most that long, and between frames it runs at `XH_CLOCK_FLOOR=<percent>`
/// (default 25) of real time. At the console's frame rates nothing changes (a frame is
/// shorter than its allowance); in a frame of 1-2 s, as at every change of scene here,
/// the title sees about `pace + floor` instead, so what it times by this clock (its
/// frame step, a cutscene not tied to the sound) goes on slowly but in every frame,
/// instead of being over before its first frames are drawn. The floor keeps time
/// passing when nothing is presented (loading, waits for a time-out, the watchdog).
/// `XH_CLOCK_LOG=1`: a line every 5 s: real and title time, frames.
///
/// shortcut: the sound device plays in real time; a title that times by the sound it
/// played is not paced by this, and with it on sound can run ahead of the picture.
/// `GetSystemTimeAsFileTime` (the calendar) stays real.
struct Paced {
    real: i64,
    frames: u64,
    shown: i64,
    credit: i64,
    logged: i64,
    real_start: i64,
    shown_start: i64,
}

fn pace() -> Option<(i64, i64)> {
    static PACE: std::sync::OnceLock<Option<(i64, i64)>> = std::sync::OnceLock::new();
    *PACE.get_or_init(|| {
        let ms = std::env::var("XH_CLOCK_PACE_MS").ok()?.trim().parse::<i64>().ok().filter(|&ms| ms > 0)?;
        let floor = std::env::var("XH_CLOCK_FLOOR").ok().and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(25).clamp(1, 100);
        eprintln!("[xhost] title clock paced by frames: at most {ms} ms a frame, {floor}% of real time between frames (XH_CLOCK_PACE_MS)");
        Some((ms * 10_000, floor))
    })
}

/// What the title's clocks read, in 100 ns units: real time, or paced (`XH_CLOCK_PACE_MS`).
pub(crate) fn title_clock_100ns() -> i64 {
    let real = real_100ns();
    let (Some((pace, floor)), Some(frames)) = (pace(), crate::dbg::FRAME_HOOK.get()) else {
        return real;
    };
    let frames = frames();
    static PACED: std::sync::Mutex<Option<Paced>> = std::sync::Mutex::new(None);
    let mut paced = PACED.lock().unwrap_or_else(|e| e.into_inner());
    let p = paced.get_or_insert(Paced {
        real,
        frames,
        shown: real,
        credit: pace,
        logged: real,
        real_start: real,
        shown_start: real,
    });
    let elapsed = (real - p.real).max(0);
    // A frame presented buys `pace` of time (not saved up beyond one frame's worth).
    p.credit = (p.credit + frames.saturating_sub(p.frames) as i64 * pace).min(pace);
    let base = elapsed * floor / 100;
    let step = elapsed.min(base + p.credit);
    p.credit -= (step - base).max(0);
    p.shown += step;
    p.real = real;
    p.frames = frames;
    // `XH_CLOCK_LOG` is read once. It was asked of the environment here, with this lock
    // held, at every clock read of every title thread once five seconds had passed with the
    // log off: the title's workers stood in line for the lock 2.5 to 3.8 % of the time (run
    // bd_new3). The host never sets a variable of its own environment (the title's
    // `SetEnvironmentVariable` writes the guest's own block), so reading once loses nothing.
    // (`XH_CPU_OLD=clock`: the read at every clock read again, for measuring only.)
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if real - p.logged >= 50_000_000 && crate::guest::cpu_old("clock") {
        let _ = std::env::var("XH_CLOCK_LOG");
    }
    if real - p.logged >= 50_000_000
        && *LOG.get_or_init(|| std::env::var("XH_CLOCK_LOG").is_ok_and(|v| v == "1"))
    {
        p.logged = real;
        eprintln!(
            "[xhost] title clock: real {} ms, title {} ms (behind by {} ms), frames presented {frames}",
            (real - p.real_start) / 10_000,
            (p.shown - p.shown_start) / 10_000,
            (real - p.shown) / 10_000
        );
    }
    p.shown
}

guest_fn! {
    fn QueryPerformanceFrequency(out: *mut i64) -> i32 {
        unsafe { out.write_unaligned(10_000_000) };
        1
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        GetCurrentProcessId,
        GetCurrentThreadId,
        GetSystemTimeAsFileTime,
        QueryPerformanceCounter,
        QueryPerformanceFrequency
    );
}
