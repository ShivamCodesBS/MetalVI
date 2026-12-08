//! Thread pool: work objects and timers, run on a small on-demand pool of host worker
//! threads (each has a TEB). Callback environments are accepted and ignored: there is
//! one process-wide pool, no cleanup groups.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::ERROR_INVALID_PARAMETER;
use crate::registry::Registry;
use crate::{cpu, teb};

const MAX_WORKERS: usize = 32;

#[derive(Default)]
struct Counts {
    queued: u32,
    running: u32,
}

/// Outstanding-callback bookkeeping shared by work and timer objects.
#[derive(Default)]
struct Tracker {
    counts: Mutex<Counts>,
    idle: Condvar,
}

impl Tracker {
    fn finish(&self) {
        let mut c = self.counts.lock().unwrap();
        c.running -= 1;
        if c.queued == 0 && c.running == 0 {
            self.idle.notify_all();
        }
    }
    fn wait_idle(&self) {
        let mut c = self.counts.lock().unwrap();
        while c.queued != 0 || c.running != 0 {
            c = self.idle.wait(c).unwrap();
        }
    }
}

struct Work {
    callback: u64,
    context: u64,
    track: Tracker,
}

struct TimerState {
    due: Option<Instant>,
    period_ms: u32,
}

struct Timer {
    callback: u64,
    context: u64,
    track: Tracker,
    state: Mutex<TimerState>,
}

#[derive(Clone)]
enum Task {
    Work(Arc<Work>),
    Timer(Arc<Timer>),
}

impl Task {
    fn tracker(&self) -> &Tracker {
        match self {
            Task::Work(w) => &w.track,
            Task::Timer(t) => &t.track,
        }
    }
}

/// Live objects by the pointer value handed to the guest.
static WORKS: Mutex<Option<HashMap<u64, Arc<Work>>>> = Mutex::new(None);
static TIMERS: Mutex<Option<HashMap<u64, Arc<Timer>>>> = Mutex::new(None);
static TIMER_CV: Condvar = Condvar::new();
static TIMER_THREAD: Once = Once::new();

struct Queue {
    tasks: VecDeque<Task>,
    idle: usize,
    total: usize,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    tasks: VecDeque::new(),
    idle: 0,
    total: 0,
});
static QUEUE_CV: Condvar = Condvar::new();

fn enqueue(task: Task) {
    task.tracker().counts.lock().unwrap().queued += 1;
    let mut q = QUEUE.lock().unwrap();
    q.tasks.push_back(task);
    if q.tasks.len() > q.idle && q.total < MAX_WORKERS {
        let spawned = std::thread::Builder::new()
            .name("xhost-threadpool".into())
            .stack_size(super::stack_size_for(0, 0))
            .spawn(worker);
        if spawned.is_ok() {
            q.total += 1;
        }
    }
    drop(q);
    QUEUE_CV.notify_one();
}

/// The PTP_CALLBACK_INSTANCE handed to callbacks: lives on the worker's stack.
#[repr(C)]
struct Instance {
    magic: u64,
    released: AtomicBool,
    task: Task,
}

const INSTANCE_MAGIC: u64 = 0x5450_4349_4E53_5431; // "TPCINST1"

impl Instance {
    fn release(&self) {
        if !self.released.swap(true, Ordering::SeqCst) {
            self.task.tracker().finish();
        }
    }
}

thread_local! {
    static CURRENT_INSTANCE: Cell<usize> = const { Cell::new(0) };
}

/// The instance if `p` is the callback instance running on this thread.
fn this_instance(p: u64) -> Option<&'static Instance> {
    let cur = CURRENT_INSTANCE.try_with(|c| c.get()).unwrap_or(0);
    if p == 0 || p as usize != cur {
        return None;
    }
    let inst = unsafe { &*(p as *const Instance) };
    (inst.magic == INSTANCE_MAGIC).then_some(inst)
}

fn worker() {
    unsafe { teb::setup_thread() };
    loop {
        let task = {
            let mut q = QUEUE.lock().unwrap();
            loop {
                if let Some(t) = q.tasks.pop_front() {
                    break t;
                }
                q.idle += 1;
                q = QUEUE_CV.wait(q).unwrap();
                q.idle -= 1;
            }
        };
        {
            let mut c = task.tracker().counts.lock().unwrap();
            c.queued -= 1;
            c.running += 1;
        }
        let inst = Instance {
            magic: INSTANCE_MAGIC,
            released: AtomicBool::new(false),
            task: task.clone(),
        };
        let ip = &inst as *const Instance as u64;
        let _ = CURRENT_INSTANCE.try_with(|c| c.set(ip as usize));
        unsafe {
            match &task {
                Task::Work(w) => {
                    cpu::call3(w.callback as usize, ip, w.context, Arc::as_ptr(w) as u64)
                }
                Task::Timer(t) => {
                    cpu::call3(t.callback as usize, ip, t.context, Arc::as_ptr(t) as u64)
                }
            };
        }
        let _ = CURRENT_INSTANCE.try_with(|c| c.set(0));
        inst.release();
    }
}

guest_fn! {
    fn CreateThreadpoolWork(callback: u64, context: u64, _env: u64) -> u64 {
        if callback == 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let w = Arc::new(Work { callback, context, track: Tracker::default() });
        let p = Arc::as_ptr(&w) as u64;
        WORKS.lock().unwrap().get_or_insert_with(HashMap::new).insert(p, w);
        p
    }
}

fn work(p: u64) -> Option<Arc<Work>> {
    WORKS.lock().unwrap().as_ref()?.get(&p).cloned()
}

guest_fn! {
    fn SubmitThreadpoolWork(w: u64) {
        match work(w) {
            Some(w) => enqueue(Task::Work(w)),
            None => eprintln!("[xhost] SubmitThreadpoolWork: unknown work object {w:#x}"),
        }
    }
}

guest_fn! {
    fn WaitForThreadpoolWorkCallbacks(w: u64, cancel_pending: i32) {
        let Some(w) = work(w) else { return };
        if cancel_pending != 0 {
            let mut q = QUEUE.lock().unwrap();
            let before = q.tasks.len();
            q.tasks.retain(|t| !matches!(t, Task::Work(x) if Arc::ptr_eq(x, &w)));
            let removed = (before - q.tasks.len()) as u32;
            drop(q);
            let mut c = w.track.counts.lock().unwrap();
            c.queued -= removed;
            if c.queued == 0 && c.running == 0 {
                w.track.idle.notify_all();
            }
        }
        w.track.wait_idle();
    }
}

guest_fn! {
    /// Outstanding callbacks keep the object alive until they finish.
    fn CloseThreadpoolWork(w: u64) {
        if let Some(m) = WORKS.lock().unwrap().as_mut() {
            m.remove(&w);
        }
    }
}

fn now_filetime() -> i64 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (d.as_secs() as i64 + 11_644_473_600) * 10_000_000 + d.subsec_nanos() as i64 / 100
}

/// FILETIME due time: negative = relative (100 ns units), positive = absolute, 0 = now.
fn due_instant(ft: i64) -> Instant {
    let now = Instant::now();
    let rel_100ns = if ft < 0 {
        ft.unsigned_abs()
    } else {
        (ft - now_filetime()).max(0) as u64
    };
    now + Duration::from_nanos(rel_100ns.saturating_mul(100).min(u64::MAX / 2))
}

fn timer_thread() {
    let mut g = TIMERS.lock().unwrap();
    loop {
        let now = Instant::now();
        let mut next: Option<Instant> = None;
        let mut fire = Vec::new();
        if let Some(m) = g.as_ref() {
            for t in m.values() {
                let mut s = t.state.lock().unwrap();
                let Some(due) = s.due else { continue };
                if due <= now {
                    fire.push(t.clone());
                    s.due = if s.period_ms == 0 {
                        None
                    } else {
                        let p = Duration::from_millis(s.period_ms as u64);
                        let n = due + p;
                        Some(if n <= now { now + p } else { n })
                    };
                }
                if let Some(d) = s.due {
                    next = Some(next.map_or(d, |x| x.min(d)));
                }
            }
        }
        if !fire.is_empty() {
            drop(g);
            fire.into_iter().for_each(|t| enqueue(Task::Timer(t)));
            g = TIMERS.lock().unwrap();
            continue;
        }
        g = match next {
            None => TIMER_CV.wait(g).unwrap(),
            Some(d) => {
                TIMER_CV
                    .wait_timeout(g, d.saturating_duration_since(Instant::now()))
                    .unwrap()
                    .0
            }
        };
    }
}

guest_fn! {
    fn CreateThreadpoolTimer(callback: u64, context: u64, _env: u64) -> u64 {
        if callback == 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        TIMER_THREAD.call_once(|| {
            std::thread::Builder::new().name("xhost-tptimer".into()).spawn(timer_thread).expect("timer thread");
        });
        let t = Arc::new(Timer {
            callback,
            context,
            track: Tracker::default(),
            state: Mutex::new(TimerState { due: None, period_ms: 0 }),
        });
        let p = Arc::as_ptr(&t) as u64;
        TIMERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(p, t);
        p
    }
}

guest_fn! {
    fn SetThreadpoolTimer(timer: u64, due: *const i64, period_ms: u32, _window_ms: u32) {
        let g = TIMERS.lock().unwrap();
        let Some(t) = g.as_ref().and_then(|m| m.get(&timer)).cloned() else {
            eprintln!("[xhost] SetThreadpoolTimer: unknown timer object {timer:#x}");
            return;
        };
        let mut s = t.state.lock().unwrap();
        if due.is_null() {
            s.due = None;
        } else {
            s.due = Some(due_instant(unsafe { due.read_unaligned() }));
            s.period_ms = period_ms;
        }
        drop(s);
        drop(g);
        TIMER_CV.notify_all();
    }
}

guest_fn! {
    fn IsThreadpoolTimerSet(timer: u64) -> i32 {
        let g = TIMERS.lock().unwrap();
        g.as_ref().and_then(|m| m.get(&timer)).is_some_and(|t| t.state.lock().unwrap().due.is_some()) as i32
    }
}

guest_fn! {
    fn WaitForThreadpoolTimerCallbacks(timer: u64, cancel_pending: i32) {
        let Some(t) = TIMERS.lock().unwrap().as_ref().and_then(|m| m.get(&timer)).cloned() else { return };
        if cancel_pending != 0 {
            let mut q = QUEUE.lock().unwrap();
            let before = q.tasks.len();
            q.tasks.retain(|x| !matches!(x, Task::Timer(y) if Arc::ptr_eq(y, &t)));
            let removed = (before - q.tasks.len()) as u32;
            drop(q);
            let mut c = t.track.counts.lock().unwrap();
            c.queued -= removed;
            if c.queued == 0 && c.running == 0 {
                t.track.idle.notify_all();
            }
        }
        t.track.wait_idle();
    }
}

guest_fn! {
    /// Cancels the timer; callbacks already queued still run.
    fn CloseThreadpoolTimer(timer: u64) {
        if let Some(t) = TIMERS.lock().unwrap().as_mut().and_then(|m| m.remove(&timer)) {
            t.state.lock().unwrap().due = None;
        }
    }
}

guest_fn! {
    /// Workers are spawned on demand, so another thread is always available.
    fn CallbackMayRunLong(instance: u64) -> i32 {
        this_instance(instance).is_some() as i32
    }
}

guest_fn! {
    fn DisassociateCurrentThreadFromCallback(instance: u64) {
        if let Some(i) = this_instance(instance) {
            i.release();
        }
    }
}

static FREELIB_STUB: Once = Once::new();

guest_fn! {
    fn FreeLibraryWhenCallbackReturns(_instance: u64, _module: u64) {
        FREELIB_STUB.call_once(|| {
            eprintln!("[xhost] STUB FreeLibraryWhenCallbackReturns: module is not unloaded when the callback returns");
        });
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CreateThreadpoolWork,
        SubmitThreadpoolWork,
        WaitForThreadpoolWorkCallbacks,
        CloseThreadpoolWork,
        CreateThreadpoolTimer,
        SetThreadpoolTimer,
        IsThreadpoolTimerSet,
        WaitForThreadpoolTimerCallbacks,
        CloseThreadpoolTimer,
        CallbackMayRunLong,
        DisassociateCurrentThreadFromCallback,
        FreeLibraryWhenCallbackReturns,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static WORK_SUM: AtomicU64 = AtomicU64::new(0);
    static WORK_TID_OK: AtomicBool = AtomicBool::new(true);

    extern "win64" fn work_cb(instance: u64, ctx: u64, w: u64) {
        if teb::current_thread_id() == 0 || w == 0 {
            WORK_TID_OK.store(false, Ordering::SeqCst);
        }
        if unsafe { CallbackMayRunLong(instance) } != 1 {
            WORK_TID_OK.store(false, Ordering::SeqCst);
        }
        std::thread::sleep(Duration::from_millis(5));
        WORK_SUM.fetch_add(ctx, Ordering::SeqCst);
    }

    #[test]
    fn pool_work() {
        unsafe { teb::setup_thread() };
        let w = unsafe { CreateThreadpoolWork(work_cb as *const () as u64, 3, 0) };
        assert_ne!(w, 0);
        for _ in 0..10 {
            unsafe { SubmitThreadpoolWork(w) };
        }
        unsafe { WaitForThreadpoolWorkCallbacks(w, 0) };
        assert_eq!(WORK_SUM.load(Ordering::SeqCst), 30);
        assert!(WORK_TID_OK.load(Ordering::SeqCst));
        unsafe { CloseThreadpoolWork(w) };
        assert_eq!(unsafe { CreateThreadpoolWork(0, 0, 0) }, 0);
    }

    static RELEASED: AtomicBool = AtomicBool::new(false);
    static GATE: AtomicBool = AtomicBool::new(false);

    extern "win64" fn disassociate_cb(instance: u64, _ctx: u64, _w: u64) {
        unsafe { DisassociateCurrentThreadFromCallback(instance) };
        RELEASED.store(true, Ordering::SeqCst);
        while !GATE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn pool_disassociate() {
        unsafe { teb::setup_thread() };
        let w = unsafe { CreateThreadpoolWork(disassociate_cb as *const () as u64, 0, 0) };
        unsafe { SubmitThreadpoolWork(w) };
        // Returns although the callback is still running.
        unsafe { WaitForThreadpoolWorkCallbacks(w, 0) };
        assert!(RELEASED.load(Ordering::SeqCst));
        GATE.store(true, Ordering::SeqCst);
        unsafe { CloseThreadpoolWork(w) };
    }

    static TICKS: AtomicU64 = AtomicU64::new(0);
    static ONESHOT: AtomicU64 = AtomicU64::new(0);

    extern "win64" fn tick_cb(_i: u64, ctx: u64, _t: u64) {
        unsafe { &*(ctx as *const AtomicU64) }.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn pool_timers() {
        unsafe { teb::setup_thread() };
        let t = unsafe {
            CreateThreadpoolTimer(tick_cb as *const () as u64, &TICKS as *const _ as u64, 0)
        };
        assert_ne!(t, 0);
        assert_eq!(unsafe { IsThreadpoolTimerSet(t) }, 0);
        let due: i64 = -20 * 10_000; // 20 ms relative
        unsafe { SetThreadpoolTimer(t, &due, 10, 0) };
        assert_eq!(unsafe { IsThreadpoolTimerSet(t) }, 1);
        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(TICKS.load(Ordering::SeqCst), 0, "fired before its due time");
        std::thread::sleep(Duration::from_millis(150));
        let n = TICKS.load(Ordering::SeqCst);
        assert!(n >= 3, "periodic timer fired {n} times");
        unsafe { SetThreadpoolTimer(t, std::ptr::null(), 0, 0) };
        unsafe { WaitForThreadpoolTimerCallbacks(t, 1) };
        let n = TICKS.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            TICKS.load(Ordering::SeqCst),
            n,
            "cancelled timer kept firing"
        );
        unsafe { CloseThreadpoolTimer(t) };

        // One-shot with an absolute due time.
        let t = unsafe {
            CreateThreadpoolTimer(tick_cb as *const () as u64, &ONESHOT as *const _ as u64, 0)
        };
        let due = now_filetime() + 20 * 10_000;
        unsafe { SetThreadpoolTimer(t, &due, 0, 0) };
        std::thread::sleep(Duration::from_millis(120));
        unsafe { WaitForThreadpoolTimerCallbacks(t, 0) };
        assert_eq!(ONESHOT.load(Ordering::SeqCst), 1);
        assert_eq!(unsafe { IsThreadpoolTimerSet(t) }, 0);
        unsafe { CloseThreadpoolTimer(t) };
    }
}
