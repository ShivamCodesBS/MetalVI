//! Kernel-object handle table and the shared wait machinery.
//!
//! Every object the guest holds by HANDLE implements `KObject` and lives in
//! this table. Waitable objects (events, mutexes, semaphores, threads, ...)
//! report their state through `is_signaled`/`acquire`; all changes to that
//! state must go through `signal_state_change` so blocked waiters re-check.
//! One global lock keeps wait-any / wait-all correct across object types; a
//! state change wakes exactly the waiters it satisfies (see `signal_state_change`).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::registry::Registry;
use crate::{guest_fn, reg, teb};

pub const INVALID_HANDLE_VALUE: u64 = u64::MAX;
pub const CURRENT_PROCESS: u64 = u64::MAX; // (HANDLE)-1
pub const CURRENT_THREAD: u64 = u64::MAX - 1; // (HANDLE)-2

pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_TIMEOUT: u32 = 258;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;

pub const ERROR_INVALID_HANDLE: u32 = 6;

pub trait KObject: Any + Send + Sync {
    fn type_name(&self) -> &'static str;
    /// True if this object can be passed to the wait functions.
    fn waitable(&self) -> bool {
        false
    }
    /// Called with the wait lock held. `tid` is the waiting guest thread id (for mutex ownership).
    fn is_signaled(&self, _tid: u32) -> bool {
        false
    }
    /// Called with the wait lock held, immediately after `is_signaled` returned true:
    /// consume the signal (auto-reset event, semaphore count, mutex ownership).
    fn acquire(&self, _tid: u32) {}
    /// SetEvent-style "make signaled", used by other families without knowing the concrete
    /// type (e.g. file I/O completion signalling `OVERLAPPED.hEvent`). The implementation
    /// must go through `signal_state_change`. Default: not supported.
    fn set_signaled(&self) -> bool {
        false
    }
    /// ResetEvent-style "make non-signaled". Default: not supported.
    fn reset_signaled(&self) -> bool {
        false
    }
    /// Called when the last handle to the object is closed.
    fn on_close(&self) {}
    /// The object's state in a few words, for the thread dump.
    fn debug_state(&self) -> String {
        String::new()
    }
}

static TABLE: RwLock<Option<HashMap<u64, Arc<dyn KObject>>>> = RwLock::new(None);
static NEXT: AtomicU64 = AtomicU64::new(0x100);
/// A thread blocked in [`wait`]. It lives on that thread's stack and is reachable through
/// [`WAITERS`] only while the thread is parked; every field is read and written under the
/// wait lock.
struct Waiter {
    objs: *const [Arc<dyn KObject>],
    all: bool,
    tid: u32,
    /// `WAITING`, `PARKED` or `GRANTED`. Whoever makes the wait come true consumes the
    /// signal on the waiter's behalf (`acquire`), stores the wait's return value in
    /// `result` and sets `GRANTED`, all under the wait lock; a waiter that was `PARKED` is
    /// then unparked, one still `WAITING` (spinning) sees the state change by itself.
    state: AtomicU32,
    result: AtomicU32,
    /// When the grant was made ([`clock_ns`]), for the wake-latency counters; 0 unless
    /// they are on.
    granted_at: AtomicU64,
    thread: std::thread::Thread,
}

/// Wait counters for the `XH_STATS` line: waits, those satisfied at once, polls that
/// found nothing (timeout 0), those granted before the waiter parked, those that parked,
/// those that timed out, and for the parked ones the time from the grant to the waiter
/// running again (sum in ns, count over 1 ms, largest in ns, count).
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const C_POLLED: usize = 8;
const C_WOKEN: usize = 9;
const C_WAITS: usize = 0;
const C_AT_ONCE: usize = 1;
const C_SPUN: usize = 2;
const C_PARKED: usize = 3;
const C_TIMED_OUT: usize = 4;
const C_WAKE_NS: usize = 5;
const C_WAKE_LATE: usize = 6;
const C_WAKE_MAX: usize = 7;

fn counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XH_STATS").is_some())
}

fn count(i: usize) {
    COUNTS[i].fetch_add(1, Ordering::Relaxed);
}

fn clock_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

/// A parked waiter is running again after its grant.
fn count_wake(w: &Waiter) {
    let at = w.granted_at.load(Ordering::Relaxed);
    if at != 0 {
        let ns = clock_ns().saturating_sub(at);
        count(C_WOKEN);
        COUNTS[C_WAKE_NS].fetch_add(ns, Ordering::Relaxed);
        COUNTS[C_WAKE_MAX].fetch_max(ns, Ordering::Relaxed);
        if ns > 1_000_000 {
            count(C_WAKE_LATE);
        }
    }
}

/// The wait counters since the last call, as text.
pub fn wait_stats() -> String {
    let c: Vec<u64> = COUNTS
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed))
        .collect();
    format!(
        "waits {} ({} at once, {} empty polls, {} before parking, {} parked, {} timed out); wake after grant: mean {} us, {} over 1 ms, longest {} us",
        c[C_WAITS],
        c[C_AT_ONCE],
        c[C_POLLED],
        c[C_SPUN],
        c[C_PARKED],
        c[C_TIMED_OUT],
        c[C_WAKE_NS] / c[C_WOKEN].max(1) / 1000,
        c[C_WAKE_LATE],
        c[C_WAKE_MAX] / 1000
    )
}

const WAITING: u32 = 0;
const PARKED: u32 = 1;
const GRANTED: u32 = 2;

/// How long a waiter looks for its grant before it parks, in microseconds
/// (`XH_WAIT_SPIN_US`; the default 0 parks at once). An experiment kept as a switch: the
/// one measurement of 100 us (title in its world, some 30,000 waits a second parking)
/// took the frame rate from 7 to 3 frames a second, but it was made while the system had
/// the process napping on the efficiency cores (see `platform`), so it says little
/// about a process that runs normally; there a woken thread runs after 30 to 60 us.
fn spin_time() -> Duration {
    static SPIN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *SPIN.get_or_init(|| {
        Duration::from_micros(
            std::env::var("XH_WAIT_SPIN_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        )
    })
}

/// The blocked waiters, oldest first.
struct Waiters(Vec<*mut Waiter>);
// SAFETY: the pointers are only dereferenced under the lock that holds the list, while the
// threads they belong to are parked in `wait`.
unsafe impl Send for Waiters {}

/// The wait lock: object state changes and wait decisions happen under it.
static WAITERS: Mutex<Waiters> = Mutex::new(Waiters(Vec::new()));

/// If the objects satisfy the wait for thread `tid`, consumes the signals and returns the
/// wait's result. Called with the wait lock held.
fn try_acquire(objs: &[Arc<dyn KObject>], all: bool, tid: u32) -> Option<u32> {
    if all {
        objs.iter().all(|o| o.is_signaled(tid)).then(|| {
            objs.iter().for_each(|o| o.acquire(tid));
            WAIT_OBJECT_0
        })
    } else {
        objs.iter().position(|o| o.is_signaled(tid)).map(|i| {
            objs[i].acquire(tid);
            WAIT_OBJECT_0 + i as u32
        })
    }
}

pub fn insert(obj: Arc<dyn KObject>) -> u64 {
    let h = NEXT.fetch_add(4, Ordering::SeqCst);
    TABLE
        .write()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(h, obj);
    h
}

pub fn get(h: u64) -> Option<Arc<dyn KObject>> {
    TABLE.read().unwrap().as_ref()?.get(&h).cloned()
}

/// Look a handle up and downcast it to a concrete object type.
pub fn get_as<T: KObject>(h: u64) -> Option<Arc<T>> {
    let obj: Arc<dyn Any + Send + Sync> = get(h)?;
    obj.downcast::<T>().ok()
}

pub fn close(h: u64) -> bool {
    let removed = TABLE.write().unwrap().as_mut().and_then(|t| t.remove(&h));
    match removed {
        Some(obj) => {
            if Arc::strong_count(&obj) == 1 {
                obj.on_close();
            }
            true
        }
        None => false,
    }
}

/// A second handle to the same object.
pub fn duplicate(h: u64) -> Option<u64> {
    get(h).map(insert)
}

/// Run `f` (which changes some object's signaled state) under the wait lock, then hand the
/// new state to the waiters it satisfies.
///
/// Each blocked waiter is looked at in arrival order: one whose wait has come true gets
/// the signal consumed on its behalf right here (so the next waiter sees what is left)
/// and is the only kind of thread woken. A state change that satisfies nobody wakes
/// nobody; with some sixty title threads parked on their own events and semaphores, the
/// earlier "wake everyone to look again" made every `SetEvent` a stampede through this
/// lock.
pub fn signal_state_change<R>(f: impl FnOnce() -> R) -> R {
    let mut woken: Vec<std::thread::Thread> = Vec::new();
    let r = {
        let mut waiters = WAITERS.lock().unwrap_or_else(|e| e.into_inner());
        let r = f();
        let mut i = 0;
        while i < waiters.0.len() {
            // SAFETY: registered waiters are parked in `wait` and stay valid until they
            // are removed from the list, which only happens under this lock.
            let w = unsafe { &*waiters.0[i] };
            match try_acquire(unsafe { &*w.objs }, w.all, w.tid) {
                Some(result) => {
                    // Everything needed from the record is taken before `GRANTED` is
                    // set: the waiter may return (and drop the record) as soon as it is.
                    let thread = w.thread.clone();
                    w.result.store(result, Ordering::Relaxed);
                    if counting() {
                        w.granted_at.store(clock_ns(), Ordering::Relaxed);
                    }
                    if w.state.swap(GRANTED, Ordering::SeqCst) == PARKED {
                        woken.push(thread);
                    }
                    waiters.0.remove(i);
                }
                None => i += 1,
            }
        }
        r
    };
    // Outside the lock, so that a woken thread does not run straight into it.
    for t in woken {
        t.unpark();
    }
    r
}

/// Core of WaitForSingleObject / WaitForMultipleObjects.
/// Returns WAIT_OBJECT_0 + index, WAIT_TIMEOUT, or WAIT_FAILED.
pub fn wait(objs: &[Arc<dyn KObject>], wait_all: bool, timeout_ms: u32) -> u32 {
    if objs.is_empty() || objs.iter().any(|o| !o.waitable()) {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    }
    // (`XH_QOS_SPLIT`: a class another thread asked for this one is taken here.)
    crate::services::thread::qos_catch_up();
    let tid = teb::current_thread_id();
    let me = {
        let mut waiters = WAITERS.lock().unwrap_or_else(|e| e.into_inner());
        count(C_WAITS);
        if let Some(result) = try_acquire(objs, wait_all, tid) {
            count(C_AT_ONCE);
            return result;
        }
        if timeout_ms == 0 {
            count(C_POLLED);
            return WAIT_TIMEOUT;
        }
        let me = Box::new(Waiter {
            objs: objs as *const _,
            all: wait_all,
            tid,
            state: AtomicU32::new(WAITING),
            result: AtomicU32::new(0),
            granted_at: AtomicU64::new(0),
            thread: std::thread::current(),
        });
        waiters.0.push(&raw const *me as *mut Waiter);
        me
    };
    let deadline =
        (timeout_ms != INFINITE).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
    // First look for the grant without sleeping.
    let spin = spin_time();
    if !spin.is_zero() {
        let until = Instant::now() + spin;
        let mut n = 0u32;
        loop {
            if me.state.load(Ordering::SeqCst) == GRANTED {
                count(C_SPUN);
                return me.result.load(Ordering::Relaxed);
            }
            n += 1;
            if n % 16 == 0 && Instant::now() >= until {
                break;
            }
            std::hint::spin_loop();
        }
    }
    if me
        .state
        .compare_exchange(WAITING, PARKED, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        count(C_SPUN);
        return me.result.load(Ordering::Relaxed);
    }
    count(C_PARKED);
    loop {
        let timed_out = match deadline {
            None => {
                std::thread::park();
                false
            }
            Some(d) => {
                let now = Instant::now();
                if now < d {
                    std::thread::park_timeout(d - now);
                }
                Instant::now() >= d
            }
        };
        // A park may return for no reason, and an unpark may be one left over from an
        // earlier wait: only the state counts.
        if me.state.load(Ordering::SeqCst) == GRANTED {
            count_wake(&me);
            return me.result.load(Ordering::Relaxed);
        }
        if timed_out {
            let mut waiters = WAITERS.lock().unwrap_or_else(|e| e.into_inner());
            // Granted while we were on our way here: the signal is already ours.
            if me.state.load(Ordering::SeqCst) == GRANTED {
                return me.result.load(Ordering::Relaxed);
            }
            let at = &raw const *me as *mut Waiter;
            waiters.0.retain(|&w| w != at);
            count(C_TIMED_OUT);
            return WAIT_TIMEOUT;
        }
    }
}

guest_fn! {
    fn CloseHandle(h: u64) -> i32 {
        if h == CURRENT_PROCESS || h == CURRENT_THREAD || close(h) {
            1
        } else {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

guest_fn! {
    fn DuplicateHandle(_src_proc: u64, h: u64, _dst_proc: u64, out: *mut u64, _access: u32, _inherit: i32, _options: u32) -> i32 {
        // The current-thread pseudo-handle duplicates to a real handle on the thread object.
        let dup = if h == CURRENT_PROCESS {
            Some(h)
        } else if h == CURRENT_THREAD {
            Some(insert(crate::services::thread::current_thread_object()))
        } else {
            duplicate(h)
        };
        match dup {
            Some(d) => {
                if !out.is_null() {
                    unsafe { out.write_unaligned(d) };
                }
                1
            }
            None => {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, CloseHandle, DuplicateHandle);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicUsize};

    /// A counting semaphore as the sync family's.
    struct Sem(AtomicI32);
    impl KObject for Sem {
        fn type_name(&self) -> &'static str {
            "TestSemaphore"
        }
        fn waitable(&self) -> bool {
            true
        }
        fn is_signaled(&self, _tid: u32) -> bool {
            self.0.load(Ordering::Relaxed) > 0
        }
        fn acquire(&self, _tid: u32) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    fn release(s: &Arc<Sem>, n: i32) {
        signal_state_change(|| s.0.fetch_add(n, Ordering::Relaxed));
    }
    /// Threads parked in `wait` on `s` (other tests have waiters of their own in the list).
    fn blocked_on(s: &Arc<Sem>) -> usize {
        let at = Arc::as_ptr(s) as *const u8;
        let waiters = WAITERS.lock().unwrap();
        // SAFETY: under the wait lock, as `signal_state_change` reads them.
        waiters
            .0
            .iter()
            .filter(|&&w| unsafe {
                (&*(*w).objs)
                    .iter()
                    .any(|o| Arc::as_ptr(o) as *const u8 == at)
            })
            .count()
    }
    /// Waits (bounded) until `n` threads are parked on `s`.
    fn until_blocked(s: &Arc<Sem>, n: usize) {
        let start = Instant::now();
        while blocked_on(s) < n {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "waiters did not block"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_unit_goes_to_one_waiter_and_the_others_stay_blocked() {
        let (a, b) = (
            Arc::new(Sem(AtomicI32::new(0))),
            Arc::new(Sem(AtomicI32::new(0))),
        );
        let done = Arc::new(AtomicUsize::new(0));
        let spawn = |s: &Arc<Sem>| {
            let (s, done) = (s.clone(), done.clone());
            std::thread::spawn(move || {
                let obj: Arc<dyn KObject> = s;
                let r = wait(&[obj], false, INFINITE);
                done.fetch_add(1, Ordering::SeqCst);
                r
            })
        };
        let on_a: Vec<_> = (0..3).map(|_| spawn(&a)).collect();
        let on_b = spawn(&b);
        until_blocked(&a, 3);
        until_blocked(&b, 1);
        // One unit on `a`: exactly one of its three waiters returns; `b`'s is not disturbed.
        release(&a, 1);
        let start = Instant::now();
        while done.load(Ordering::SeqCst) < 1 {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(done.load(Ordering::SeqCst), 1);
        assert_eq!(
            a.0.load(Ordering::Relaxed),
            0,
            "the unit was consumed for the waiter"
        );
        assert_eq!((blocked_on(&a), blocked_on(&b)), (2, 1));
        // Two more: the rest of `a`'s waiters; then `b`'s.
        release(&a, 2);
        for t in on_a {
            assert_eq!(t.join().unwrap(), WAIT_OBJECT_0);
        }
        release(&b, 1);
        assert_eq!(on_b.join().unwrap(), WAIT_OBJECT_0);
        assert_eq!(
            (
                a.0.load(Ordering::Relaxed),
                b.0.load(Ordering::Relaxed),
                blocked_on(&a),
                blocked_on(&b)
            ),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn wait_any_and_wait_all_are_granted_by_whoever_completes_them() {
        let (a, b) = (
            Arc::new(Sem(AtomicI32::new(0))),
            Arc::new(Sem(AtomicI32::new(0))),
        );
        let objs =
            |a: &Arc<Sem>, b: &Arc<Sem>| -> Vec<Arc<dyn KObject>> { vec![a.clone(), b.clone()] };
        let (o1, o2) = (objs(&a, &b), objs(&a, &b));
        let all = std::thread::spawn(move || wait(&o1, true, INFINITE));
        until_blocked(&a, 1);
        // Half of a wait-all satisfies nothing and consumes nothing.
        release(&a, 1);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!((a.0.load(Ordering::Relaxed), blocked_on(&a)), (1, 1));
        release(&b, 1);
        assert_eq!(all.join().unwrap(), WAIT_OBJECT_0);
        assert_eq!(
            (a.0.load(Ordering::Relaxed), b.0.load(Ordering::Relaxed)),
            (0, 0)
        );
        // Wait-any reports which object, and takes only that one.
        let any = std::thread::spawn(move || wait(&o2, false, INFINITE));
        until_blocked(&b, 1);
        release(&b, 1);
        assert_eq!(any.join().unwrap(), WAIT_OBJECT_0 + 1);
        assert_eq!(
            wait(&objs(&a, &b), false, 0),
            WAIT_TIMEOUT,
            "a poll does not block"
        );
        assert_eq!(wait(&objs(&a, &b), false, 20), WAIT_TIMEOUT);
        assert_eq!(blocked_on(&a), 0, "a timed-out waiter leaves the list");
    }

    #[test]
    fn no_unit_is_lost_or_doubled_when_waits_time_out_under_load() {
        const UNITS: i32 = 20_000;
        let s = Arc::new(Sem(AtomicI32::new(0)));
        let taken = Arc::new(AtomicI32::new(0));
        let consumers: Vec<_> = (0..8)
            .map(|i| {
                let (s, taken) = (s.clone(), taken.clone());
                std::thread::spawn(move || {
                    let obj: [Arc<dyn KObject>; 1] = [s];
                    // Short timeouts of different lengths, so that grants and time-outs cross.
                    while taken.load(Ordering::SeqCst) < UNITS {
                        if wait(&obj, false, 1 + i % 3) == WAIT_OBJECT_0 {
                            taken.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                })
            })
            .collect();
        let producers: Vec<_> = (0..2)
            .map(|_| {
                let s = s.clone();
                std::thread::spawn(move || {
                    for n in 0..UNITS / 2 {
                        release(&s, 1);
                        if n % 64 == 0 {
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();
        for t in producers {
            t.join().unwrap();
        }
        for t in consumers {
            t.join().unwrap();
        }
        assert_eq!(taken.load(Ordering::SeqCst), UNITS);
        assert_eq!(s.0.load(Ordering::Relaxed), 0);
    }
}
