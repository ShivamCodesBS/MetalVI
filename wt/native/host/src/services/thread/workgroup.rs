//! `XH_WORKGROUP=1` (off by default): the threads that replay command lists and the thread
//! that presents join one work interval, and each present tells the system that a frame's
//! work ended and the next began, with a deadline (`XH_WORKGROUP_MS`, default 33).
//!
//! Why: the scheduler class alone (`XH_QOS_SPLIT`) does not hold the replay on the
//! performance cores once the machine is warm (the cell, run `pc_g2_cell_b`: 15 % of its
//! time there). A work interval whose deadline is missed is the one request for cores and
//! clock a plain process can make. Measured outside the game on 2026-12-04
//! (`analysis/host/agents/sysbw/wg_probe.c`, macOS 27.2, no entitlement):
//! - `AudioWorkIntervalCreate` (public, AudioToolbox) gives a work interval; so does the
//!   private `os_workgroup_interval_create` with no type or the default type; every
//!   display type (Core Animation, frame compositor, ...) is refused (`EPERM`);
//! - a thread doing 6 ms of work every 33 ms, in the utility or the interactive class:
//!   alone, 0 to 3 % of its time on performance cores at 1.5 GHz; in the audio interval
//!   with a missed deadline, 100 % at 4.4 GHz; with a deadline it meets, 67 % at 3.5 GHz;
//!   in the private default-type interval, no change. So the public call is the one used;
//! - a thread that exits while joined ends the process (`SIGTRAP` from the system's own
//!   check): every joined thread leaves in its thread-local destructor.
//!
//! Nothing here is linked: the calls are looked up at run time (`dlopen`, `dlsym`) and the
//! switch is a no-op where any of them is missing or refuses.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Counters for the stats line (`counts`).
pub static JOINED: AtomicU64 = AtomicU64::new(0);
pub static JOIN_FAILED: AtomicU64 = AtomicU64::new(0);
pub static LEFT: AtomicU64 = AtomicU64::new(0);
pub static FRAMES: AtomicU64 = AtomicU64::new(0);
pub static START_FAILED: AtomicU64 = AtomicU64::new(0);
pub static FINISH_FAILED: AtomicU64 = AtomicU64::new(0);

type Create = unsafe extern "C" fn(*const c_char, u32, *mut c_void) -> *mut c_void;
type Join = unsafe extern "C" fn(*mut c_void, *mut Token) -> c_int;
type Leave = unsafe extern "C" fn(*mut c_void, *mut Token);
type Start = unsafe extern "C" fn(*mut c_void, u64, u64, *mut c_void) -> c_int;
type Finish = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;

/// `os_workgroup_join_token_s`: 4 bytes of signature and 36 opaque ones in the SDK;
/// kept larger and 8-aligned.
#[repr(C, align(8))]
pub struct Token([u8; 64]);

unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut u32) -> c_int;
}

/// `OS_CLOCK_MACH_ABSOLUTE_TIME` of `<os/clock.h>`.
const CLOCK_MACH_ABSOLUTE_TIME: u32 = 32;

struct Group {
    /// The `os_workgroup_interval_t`, kept for the life of the process.
    group: usize,
    join: Join,
    leave: Leave,
    start: Start,
    finish: Finish,
    /// The deadline after a frame's start, in Mach time units.
    deadline: u64,
    /// Whether an interval is open (started and not finished).
    open: Mutex<bool>,
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `XH_WORKGROUP=1` (read once).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(|t| t.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_WORKGROUP").is_ok_and(|v| v.trim() == "1"))
}

/// The deadline in milliseconds (`XH_WORKGROUP_MS`, 4 to 200; default 33).
pub fn deadline_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(33, |v| v.clamp(4, 200))
}

fn symbol(handle: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    // SAFETY: a lookup by name in images that stay loaded; a null answer is "absent".
    let at = unsafe { libc::dlsym(handle, name.as_ptr()) };
    (!at.is_null()).then_some(at)
}

fn make() -> Option<Group> {
    // SAFETY: a system framework that stays loaded; a null answer is handled.
    let audio = unsafe {
        libc::dlopen(
            c"/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox".as_ptr(),
            libc::RTLD_LAZY,
        )
    };
    if audio.is_null() {
        eprintln!("[xhost] XH_WORKGROUP=1: AudioToolbox could not be loaded: off");
        return None;
    }
    let found = (|| {
        Some((
            symbol(audio, c"AudioWorkIntervalCreate")?,
            symbol(libc::RTLD_DEFAULT, c"os_workgroup_join")?,
            symbol(libc::RTLD_DEFAULT, c"os_workgroup_leave")?,
            symbol(libc::RTLD_DEFAULT, c"os_workgroup_interval_start")?,
            symbol(libc::RTLD_DEFAULT, c"os_workgroup_interval_finish")?,
        ))
    })();
    let Some((create, join, leave, start, finish)) = found else {
        eprintln!("[xhost] XH_WORKGROUP=1: this system lacks one of the work-interval calls: off");
        return None;
    };
    // SAFETY: the five functions' C signatures as the SDK's headers give them
    // (`AudioToolbox/AudioWorkInterval.h`, `os/workgroup_object.h`, `os/workgroup_interval.h`).
    let (create, join, leave, start, finish) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Create>(create),
            std::mem::transmute::<*mut c_void, Join>(join),
            std::mem::transmute::<*mut c_void, Leave>(leave),
            std::mem::transmute::<*mut c_void, Start>(start),
            std::mem::transmute::<*mut c_void, Finish>(finish),
        )
    };
    // SAFETY: a name the call copies, the clock the timestamps below are in, no attributes.
    let group = unsafe {
        create(
            c"xhost-frame".as_ptr(),
            CLOCK_MACH_ABSOLUTE_TIME,
            std::ptr::null_mut(),
        )
    };
    if group.is_null() {
        eprintln!("[xhost] XH_WORKGROUP=1: the system gave no work interval: off");
        return None;
    }
    let ms = deadline_ms(std::env::var("XH_WORKGROUP_MS").ok().as_deref());
    let mut base = [0u32; 2];
    // SAFETY: fills the given record (numerator, denominator).
    unsafe { mach_timebase_info(base.as_mut_ptr()) };
    let (numer, denom) = (u64::from(base[0].max(1)), u64::from(base[1].max(1)));
    eprintln!(
        "[xhost] XH_WORKGROUP=1: replaying and presenting threads join one work interval (the public audio kind); each present ends a frame's interval and starts the next with a deadline of {ms} ms (XH_WORKGROUP_MS)"
    );
    Some(Group {
        group: group as usize,
        join,
        leave,
        start,
        finish,
        deadline: ms * 1_000_000 * denom / numer,
        open: Mutex::new(false),
    })
}

fn group() -> Option<&'static Group> {
    static GROUP: OnceLock<Option<Group>> = OnceLock::new();
    GROUP.get_or_init(make).as_ref()
}

/// A thread's membership: left when the thread ends (the system ends the process if a
/// joined thread exits).
struct Member {
    token: Box<Token>,
    state: State,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Never,
    Joined,
    Refused,
}

impl Drop for Member {
    fn drop(&mut self) {
        if self.state == State::Joined
            && let Some(g) = group()
        {
            // SAFETY: the token this thread's join filled, on the thread that joined.
            unsafe { (g.leave)(g.group as *mut c_void, &mut *self.token) };
            LEFT.fetch_add(1, Relaxed);
        }
    }
}

thread_local! {
    static MEMBER: RefCell<Member> = RefCell::new(Member { token: Box::new(Token([0; 64])), state: State::Never });
}

/// The calling thread joins the work interval if it has not (and the switch is on and the
/// system has one). Whether it is a member now. `what` names the thread in the log.
pub fn join_current(what: &str) -> bool {
    if !on() {
        return false;
    }
    let Some(g) = group() else { return false };
    MEMBER
        .try_with(|m| {
            let Ok(mut m) = m.try_borrow_mut() else { return false };
            match m.state {
                State::Joined => return true,
                State::Refused => return false,
                State::Never => {}
            }
            // SAFETY: the calling thread joins; the token lives as long as the thread.
            let said = unsafe { (g.join)(g.group as *mut c_void, &mut *m.token) };
            if said == 0 {
                m.state = State::Joined;
                if JOINED.fetch_add(1, Relaxed) < 12 {
                    eprintln!("[xhost] XH_WORKGROUP: a thread ({what}) joined the work interval");
                }
                true
            } else {
                m.state = State::Refused;
                if JOIN_FAILED.fetch_add(1, Relaxed) < 8 {
                    eprintln!("[xhost] XH_WORKGROUP: a thread ({what}) could not join the work interval (answer {said})");
                }
                false
            }
        })
        .unwrap_or(false)
}

/// A frame ends and the next begins (called by the presenting thread at each present):
/// the open interval is finished and a new one started, due `XH_WORKGROUP_MS` from now.
pub fn frame() {
    if !join_current("present") {
        return;
    }
    let Some(g) = group() else { return };
    let mut open = g.open.lock().unwrap_or_else(|e| e.into_inner());
    if *open {
        // SAFETY: a member thread ends the interval a member started; no data record.
        if unsafe { (g.finish)(g.group as *mut c_void, std::ptr::null_mut()) } != 0 {
            FINISH_FAILED.fetch_add(1, Relaxed);
        }
        *open = false;
    }
    // SAFETY: plain system call.
    let now = unsafe { mach_absolute_time() };
    // SAFETY: a member thread starts an interval; timestamps in the group's clock.
    if unsafe {
        (g.start)(
            g.group as *mut c_void,
            now,
            now + g.deadline,
            std::ptr::null_mut(),
        )
    } == 0
    {
        *open = true;
        FRAMES.fetch_add(1, Relaxed);
    } else {
        START_FAILED.fetch_add(1, Relaxed);
    }
}

/// For the stats line.
pub fn counts() -> String {
    let n = |c: &AtomicU64| c.load(Relaxed);
    format!(
        "workgroup_joined={} workgroup_join_failed={} workgroup_left={} workgroup_frames={} workgroup_start_failed={} workgroup_finish_failed={}",
        n(&JOINED),
        n(&JOIN_FAILED),
        n(&LEFT),
        n(&FRAMES),
        n(&START_FAILED),
        n(&FINISH_FAILED)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_deadline_is_bounded() {
        assert_eq!(deadline_ms(None), 33);
        assert_eq!(deadline_ms(Some("16")), 16);
        assert_eq!(deadline_ms(Some(" 50 ")), 50);
        assert_eq!(deadline_ms(Some("0")), 4);
        assert_eq!(deadline_ms(Some("9999")), 200);
        assert_eq!(deadline_ms(Some("x")), 33);
    }

    #[test]
    fn off_does_nothing() {
        TEST_ON.with(|t| t.set(Some(false)));
        assert!(!join_current("test"));
        frame();
        TEST_ON.with(|t| t.set(None));
    }

    /// The case that ends the process if it is wrong: threads join, signal frames and
    /// exit; their thread-local destructors must leave first.
    #[test]
    fn threads_join_signal_frames_and_leave_at_exit() {
        let before = (
            JOINED.load(Relaxed),
            LEFT.load(Relaxed),
            FRAMES.load(Relaxed),
        );
        let threads: Vec<_> = (0..4)
            .map(|i| {
                std::thread::spawn(move || {
                    TEST_ON.with(|t| t.set(Some(true)));
                    let member = join_current("test");
                    assert!(
                        join_current("test") == member,
                        "a second call answers the same"
                    );
                    for _ in 0..(5 + i) {
                        frame();
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    member
                })
            })
            .collect();
        let members: Vec<bool> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        if members.iter().all(|m| !m) {
            eprintln!("this system gives no work interval: only the no-op path was run");
            return;
        }
        assert!(members.iter().all(|m| *m));
        assert_eq!(JOINED.load(Relaxed) - before.0, 4);
        assert_eq!(
            LEFT.load(Relaxed) - before.1,
            4,
            "every thread left before it ended"
        );
        assert_eq!(FRAMES.load(Relaxed) - before.2, 5 + 6 + 7 + 8);
        assert_eq!(START_FAILED.load(Relaxed), 0);
        assert_eq!(FINISH_FAILED.load(Relaxed), 0);
    }
}
