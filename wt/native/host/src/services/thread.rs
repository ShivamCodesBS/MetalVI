//! Service family: thread. See services/mod.rs for conventions.
//!
//! Threads, thread objects (waitable `KObject`s signaled on exit), suspend/resume,
//! priorities, process pseudo-handle queries and termination. FLS lives in
//! `thread/fls.rs`, the thread pool in `thread/pool.rs`, processor topology,
//! affinity and feature queries in `thread/topology.rs`.

mod fls;
mod pool;
pub mod qos;
mod topology;
pub mod workgroup;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::handles::{self, CURRENT_PROCESS, CURRENT_THREAD, ERROR_INVALID_HANDLE, KObject};
use crate::registry::Registry;
use crate::{cpu, module, teb};

pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_SIGNAL_REFUSED: u32 = 156;
pub const ERROR_NO_MORE_ITEMS: u32 = 259;

pub const STILL_ACTIVE: u32 = 259;
const CREATE_SUSPENDED: u32 = 0x4;
const STACK_SIZE_PARAM_IS_A_RESERVATION: u32 = 0x1_0000;
const MAXIMUM_SUSPEND_COUNT: u32 = 127;
const MIN_STACK: usize = 256 << 10;
const STACK_ROUND: usize = 16 << 10;

const THREAD_PRIORITY_ERROR_RETURN: i32 = 0x7FFF_FFFF;
const THREAD_MODE_BACKGROUND_BEGIN: i32 = 0x1_0000;
const THREAD_MODE_BACKGROUND_END: i32 = 0x2_0000;

unsafe extern "C" {
    fn thread_suspend(target: u32) -> i32;
    fn thread_resume(target: u32) -> i32;
}

struct Ctl {
    /// Windows suspend count.
    suspend_count: u32,
    /// False while a CREATE_SUSPENDED thread is held before running guest code.
    started: bool,
    /// Mach thread port of the underlying pthread (0 until known).
    port: u32,
}

/// A guest thread. Waitable; signaled once the thread has exited.
pub struct ThreadObj {
    tid: AtomicU32,
    exited: AtomicBool,
    exit_code: AtomicU32,
    priority: AtomicI32,
    boost_disabled: AtomicBool,
    /// The scheduling override held while the thread is time-critical (0: none).
    urgent: Mutex<usize>,
    /// `XH_QOS_SPLIT`: the class the thread's priority asks for, the class the thread
    /// last set on itself (`qos::NONE`: unknown), its background mode, and whether the
    /// title renders sound on it.
    qos_want: AtomicU8,
    qos_have: AtomicU8,
    qos_background: AtomicBool,
    qos_audio: AtomicBool,
    pub(crate) affinity: AtomicU64,
    pub(crate) ideal: AtomicU32,
    ctl: Mutex<Ctl>,
    gate: Condvar,
}

impl ThreadObj {
    fn new(started: bool, suspend_count: u32) -> Self {
        ThreadObj {
            tid: AtomicU32::new(0),
            exited: AtomicBool::new(false),
            exit_code: AtomicU32::new(STILL_ACTIVE),
            priority: AtomicI32::new(0),
            boost_disabled: AtomicBool::new(false),
            urgent: Mutex::new(0),
            qos_want: AtomicU8::new(qos::NONE),
            qos_have: AtomicU8::new(qos::NONE),
            qos_background: AtomicBool::new(false),
            qos_audio: AtomicBool::new(false),
            affinity: AtomicU64::new(topology::all_processors()),
            ideal: AtomicU32::new(0),
            ctl: Mutex::new(Ctl {
                suspend_count,
                started,
                port: 0,
            }),
            gate: Condvar::new(),
        }
    }

    pub fn thread_id(&self) -> u32 {
        self.tid.load(Ordering::SeqCst)
    }

    fn set_tid(&self, tid: u32) {
        self.tid.store(tid, Ordering::SeqCst);
        self.ideal
            .store((tid / 4) % teb::logical_processors(), Ordering::Relaxed);
    }
}

impl KObject for ThreadObj {
    fn type_name(&self) -> &'static str {
        "Thread"
    }
    fn waitable(&self) -> bool {
        true
    }
    fn is_signaled(&self, _tid: u32) -> bool {
        self.exited.load(Ordering::SeqCst)
    }
}

/// Live threads by guest thread id (for OpenThread).
static THREADS: Mutex<Option<HashMap<u32, Arc<ThreadObj>>>> = Mutex::new(None);

fn threads_insert(tid: u32, obj: Arc<ThreadObj>) {
    if tid != 0 {
        THREADS
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(tid, obj);
    }
}

fn threads_remove(tid: u32) {
    if let Some(m) = THREADS.lock().unwrap().as_mut() {
        m.remove(&tid);
    }
}

fn threads_get(tid: u32) -> Option<Arc<ThreadObj>> {
    THREADS.lock().unwrap().as_ref()?.get(&tid).cloned()
}

thread_local! {
    static CUR: RefCell<Option<Arc<ThreadObj>>> = const { RefCell::new(None) };
}

/// The calling thread's object. Threads not created by CreateThread (the guest main
/// thread, pool workers) are adopted on first use.
pub fn current_thread() -> Arc<ThreadObj> {
    let tid = teb::current_thread_id();
    let cached = CUR.try_with(|c| c.borrow().clone()).ok().flatten();
    if let Some(o) = cached {
        if o.thread_id() == 0 && tid != 0 {
            o.set_tid(tid);
            threads_insert(tid, o.clone());
        }
        return o;
    }
    let o = Arc::new(ThreadObj::new(true, 0));
    o.set_tid(tid);
    o.ctl.lock().unwrap().port = unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) };
    threads_insert(tid, o.clone());
    let _ = CUR.try_with(|c| *c.borrow_mut() = Some(o.clone()));
    o
}

/// Hook for `DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), ...)`: the object a
/// real handle to the current thread should refer to.
#[allow(dead_code)] // until handles.rs calls it
pub fn current_thread_object() -> Arc<dyn KObject> {
    current_thread()
}

/// The priority the title has given the calling thread (`SetThreadPriority`; 0: normal).
pub fn current_priority() -> i32 {
    current_thread().priority.load(Ordering::Relaxed)
}

/// Resolve a thread handle (including the `CURRENT_THREAD` pseudo-handle).
pub fn thread_from_handle(h: u64) -> Option<Arc<ThreadObj>> {
    if h == CURRENT_THREAD {
        Some(current_thread())
    } else {
        handles::get_as::<ThreadObj>(h)
    }
}

fn thread_or_err(h: u64) -> Option<Arc<ThreadObj>> {
    let t = thread_from_handle(h);
    if t.is_none() {
        teb::set_last_error(ERROR_INVALID_HANDLE);
    }
    t
}

fn default_stack() -> usize {
    module::main_module()
        .map(|m| m.stack_reserve)
        .filter(|&s| s > 0)
        .unwrap_or(1 << 20)
}

fn stack_size_for(requested: u64, flags: u32) -> usize {
    let def = default_stack();
    let req = requested.min(1 << 32) as usize;
    let size = if req == 0 {
        def
    } else if flags & STACK_SIZE_PARAM_IS_A_RESERVATION != 0 {
        req
    } else {
        req.max(def)
    };
    size.max(MIN_STACK).div_ceil(STACK_ROUND) * STACK_ROUND
}

struct StartInfo {
    obj: Arc<ThreadObj>,
    start: u64,
    param: u64,
    ready: Arc<(Mutex<bool>, Condvar)>,
}

extern "C" fn thread_main(arg: *mut libc::c_void) -> *mut libc::c_void {
    let (start, param) = {
        let info = unsafe { Box::from_raw(arg as *mut StartInfo) };
        unsafe { teb::setup_thread() };
        let obj = info.obj.clone();
        let tid = teb::current_thread_id();
        obj.set_tid(tid);
        obj.ctl.lock().unwrap().port =
            unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) };
        threads_insert(tid, obj.clone());
        let _ = CUR.try_with(|c| *c.borrow_mut() = Some(obj.clone()));
        {
            let (m, cv) = &*info.ready;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        // CREATE_SUSPENDED: hold here until ResumeThread brings the count to zero.
        let mut c = obj.ctl.lock().unwrap();
        while !c.started {
            c = obj.gate.wait(c).unwrap();
        }
        drop(c);
        // (`XH_QOS_SPLIT`: the class a priority set before the start asks for.)
        if qos::split_on() {
            qos_start(&obj);
        }
        (info.start, info.param)
    };
    // No owned values live in this frame while guest code runs (ExitThread uses pthread_exit).
    let code = unsafe { cpu::call1(start as usize, param) };
    finish_thread(code as u32);
    std::ptr::null_mut()
}

/// Thread exit: FLS callbacks, then record the exit code and signal the thread object.
fn finish_thread(code: u32) {
    fls::run_thread_exit_callbacks();
    let obj = current_thread();
    if obj.exited.load(Ordering::SeqCst) {
        return;
    }
    handles::signal_state_change(|| {
        let _c = obj.ctl.lock().unwrap();
        obj.exit_code.store(code, Ordering::SeqCst);
        obj.exited.store(true, Ordering::SeqCst);
    });
    // An exiting thread gives up what made it urgent.
    apply_priority(&obj, 0);
    threads_remove(obj.thread_id());
}

fn exit_current_thread(code: u32) -> ! {
    finish_thread(code);
    unsafe { libc::pthread_exit(std::ptr::null_mut()) }
}

/// Create a thread. Returns (handle, tid) or None with last-error set.
fn create_thread(stack_size: u64, start: u64, param: u64, flags: u32) -> Option<(u64, u32)> {
    if start == 0 {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    let suspended = flags & CREATE_SUSPENDED != 0;
    let obj = Arc::new(ThreadObj::new(!suspended, suspended as u32));
    let ready = Arc::new((Mutex::new(false), Condvar::new()));
    let info = Box::into_raw(Box::new(StartInfo {
        obj: obj.clone(),
        start,
        param,
        ready: ready.clone(),
    }));
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        libc::pthread_attr_init(&mut attr);
        libc::pthread_attr_setstacksize(&mut attr, stack_size_for(stack_size, flags));
        libc::pthread_attr_setdetachstate(&mut attr, libc::PTHREAD_CREATE_DETACHED);
        let mut t: libc::pthread_t = std::mem::zeroed();
        let r = libc::pthread_create(&mut t, &attr, thread_main, info as *mut libc::c_void);
        libc::pthread_attr_destroy(&mut attr);
        if r != 0 {
            drop(Box::from_raw(info));
            teb::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return None;
        }
    }
    let (m, cv) = &*ready;
    let mut g = m.lock().unwrap();
    while !*g {
        g = cv.wait(g).unwrap();
    }
    drop(g);
    let tid = obj.thread_id();
    Some((handles::insert(obj), tid))
}

guest_fn! {
    fn CreateThread(_attrs: u64, stack_size: u64, start: u64, param: u64, flags: u32, tid_out: *mut u32) -> u64 {
        match create_thread(stack_size, start, param, flags) {
            Some((h, tid)) => {
                if !tid_out.is_null() {
                    unsafe { tid_out.write_unaligned(tid) };
                }
                h
            }
            None => 0,
        }
    }
}

guest_fn! {
    /// UCRT `_beginthreadex`; on failure returns 0 (errno is left to the CRT family).
    fn _beginthreadex(_security: u64, stack_size: u32, start: u64, arg: u64, initflag: u32, thrdaddr: *mut u32) -> u64 {
        match create_thread(stack_size as u64, start, arg, initflag) {
            Some((h, tid)) => {
                if !thrdaddr.is_null() {
                    unsafe { thrdaddr.write_unaligned(tid) };
                }
                h
            }
            None => 0,
        }
    }
}

guest_fn! { fn ExitThread(code: u32) { exit_current_thread(code) } }
guest_fn! { fn _endthreadex(code: u32) { exit_current_thread(code) } }

guest_fn! { fn GetCurrentThread() -> u64 { CURRENT_THREAD } }
guest_fn! { fn GetCurrentProcess() -> u64 { CURRENT_PROCESS } }

guest_fn! {
    fn GetThreadId(h: u64) -> u32 {
        thread_or_err(h).map(|t| t.thread_id()).unwrap_or(0)
    }
}

guest_fn! {
    fn GetExitCodeThread(h: u64, code: *mut u32) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        if code.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        unsafe { code.write_unaligned(t.exit_code.load(Ordering::SeqCst)) };
        1
    }
}

guest_fn! {
    fn OpenThread(_access: u32, _inherit: i32, tid: u32) -> u64 {
        match threads_get(tid) {
            Some(t) => handles::insert(t),
            None => {
                teb::set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }
}

guest_fn! {
    fn SuspendThread(h: u64) -> u32 {
        let Some(t) = thread_or_err(h) else { return u32::MAX };
        let mut c = t.ctl.lock().unwrap();
        if t.exited.load(Ordering::SeqCst) {
            teb::set_last_error(ERROR_ACCESS_DENIED);
            return u32::MAX;
        }
        if c.suspend_count >= MAXIMUM_SUSPEND_COUNT {
            teb::set_last_error(ERROR_SIGNAL_REFUSED);
            return u32::MAX;
        }
        let prev = c.suspend_count;
        c.suspend_count += 1;
        if c.started {
            let port = c.port;
            let is_self = t.thread_id() == teb::current_thread_id();
            if is_self {
                drop(c);
                unsafe { thread_suspend(port) };
            } else if unsafe { thread_suspend(port) } != 0 {
                c.suspend_count -= 1;
                teb::set_last_error(ERROR_ACCESS_DENIED);
                return u32::MAX;
            }
        }
        prev
    }
}

guest_fn! {
    fn ResumeThread(h: u64) -> u32 {
        let Some(t) = thread_or_err(h) else { return u32::MAX };
        let mut c = t.ctl.lock().unwrap();
        let prev = c.suspend_count;
        if prev == 0 {
            return 0;
        }
        c.suspend_count -= 1;
        if c.started {
            if !t.exited.load(Ordering::SeqCst) {
                unsafe { thread_resume(c.port) };
            }
        } else if c.suspend_count == 0 {
            c.started = true;
            t.gate.notify_all();
        }
        prev
    }
}

guest_fn! {
    fn SwitchToThread() -> i32 {
        unsafe { libc::sched_yield() };
        1
    }
}

fn valid_priority(p: i32) -> bool {
    matches!(
        p,
        -15 | -2..=2 | 15 | THREAD_MODE_BACKGROUND_BEGIN | THREAD_MODE_BACKGROUND_END
    )
}

guest_fn! {
    fn GetThreadPriority(h: u64) -> i32 {
        match thread_or_err(h) {
            Some(t) => t.priority.load(Ordering::Relaxed),
            None => THREAD_PRIORITY_ERROR_RETURN,
        }
    }
}

const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

unsafe extern "C" {
    fn pthread_override_qos_class_start_np(
        thread: libc::pthread_t,
        class: libc::qos_class_t,
        relative_priority: libc::c_int,
    ) -> *mut libc::c_void;
    fn pthread_override_qos_class_end_np(held: *mut libc::c_void) -> libc::c_int;
}

/// What a priority means to the host's scheduler. One level is honoured: a thread the
/// title makes time-critical (its audio threads are, among ten or so) runs in the
/// interactive class for as long as it stays that, so that it is not kept waiting by
/// ordinary work; without that the title's mixer misses its 10 ms periods on a busy
/// machine. Other levels are only stored. `XH_THREAD_PRIORITY=0`: none is honoured.
fn apply_priority(t: &ThreadObj, priority: i32) {
    static HONOURED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*HONOURED.get_or_init(|| std::env::var("XH_THREAD_PRIORITY").map_or(true, |v| v != "0")) {
        return;
    }
    if qos::split_on() {
        qos_apply(t, priority);
        return;
    }
    let port = t.ctl.lock().unwrap().port;
    let mut held = t.urgent.lock().unwrap();
    if priority == THREAD_PRIORITY_TIME_CRITICAL && !t.exited.load(Ordering::SeqCst) {
        if *held == 0 && port != 0 {
            // SAFETY: the port is of a thread of ours; a thread that has gone gives null.
            unsafe {
                let thread = libc::pthread_from_mach_thread_np(port);
                if thread != 0 {
                    *held = pthread_override_qos_class_start_np(
                        thread,
                        libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                        0,
                    ) as usize;
                }
            }
        }
    } else if *held != 0 {
        // SAFETY: an override started above and not ended yet.
        unsafe { pthread_override_qos_class_end_np(*held as *mut libc::c_void) };
        *held = 0;
    }
}

/// `XH_QOS_SPLIT`: whether `t` is the calling thread's object.
fn is_current(t: &ThreadObj) -> bool {
    CUR.try_with(|c| c.borrow().as_ref().is_some_and(|o| std::ptr::eq(&**o, t)))
        .unwrap_or(false)
}

/// `XH_QOS_SPLIT`: ends the override another thread started on `t`, if one is held.
fn qos_end_override(t: &ThreadObj) {
    let mut held = t.urgent.lock().unwrap();
    if *held != 0 {
        // SAFETY: an override started by `qos_apply` and not ended yet.
        unsafe { pthread_override_qos_class_end_np(*held as *mut libc::c_void) };
        *held = 0;
    }
}

/// `XH_QOS_SPLIT`: the calling thread takes the class its priority asks for (the thread
/// that replays lists keeps the interactive class whatever the title asks).
fn qos_self(t: &ThreadObj) {
    let want = t.qos_want.load(Ordering::Relaxed);
    if want == qos::NONE {
        return;
    }
    qos_end_override(t);
    if qos::pinned() {
        qos::PINNED_KEPT.fetch_add(1, Ordering::Relaxed);
        t.qos_have.store(qos::USER_INTERACTIVE, Ordering::Relaxed);
        return;
    }
    qos::set_self(want);
    t.qos_have.store(want, Ordering::Relaxed);
}

/// `XH_QOS_SPLIT`: a thread made by `CreateThread` begins title code (it set the utility
/// class on itself in `teb::setup_thread`), in the class a priority set before asks for.
fn qos_start(t: &ThreadObj) {
    t.qos_have.store(qos::UTILITY, Ordering::Relaxed);
    let want = t.qos_want.load(Ordering::Relaxed);
    if want != qos::NONE && want != qos::UTILITY {
        qos_self(t);
    }
}

/// `XH_QOS_SPLIT`: `priority` (with the thread's background mode and whether it renders
/// sound) as a class. The calling thread sets it on itself; a thread not started yet
/// takes it as it starts; another running thread is lifted at once by an override when
/// the class is higher than its own, and lowers itself at its next wait or sleep
/// ([`qos_catch_up`]) when it is lower (a class is lowered only by its thread).
fn qos_apply(t: &ThreadObj, priority: i32) {
    let want = qos::class_for(
        priority,
        t.qos_background.load(Ordering::Relaxed),
        t.qos_audio.load(Ordering::Relaxed),
    );
    t.qos_want.store(want, Ordering::Relaxed);
    if t.exited.load(Ordering::SeqCst) {
        qos_end_override(t);
        return;
    }
    if is_current(t) {
        qos_self(t);
        return;
    }
    let (port, started) = {
        let c = t.ctl.lock().unwrap();
        (c.port, c.started)
    };
    if !started {
        return;
    }
    let have = match t.qos_have.load(Ordering::Relaxed) {
        qos::NONE => qos::UTILITY,
        have => have,
    };
    qos_end_override(t);
    if want > have && port != 0 {
        // SAFETY: the port is of a thread of ours; a thread that has gone gives null.
        unsafe {
            let thread = libc::pthread_from_mach_thread_np(port);
            if thread != 0 {
                let held =
                    pthread_override_qos_class_start_np(thread, qos::libc_class(want), 0) as usize;
                *t.urgent.lock().unwrap() = held;
                qos::OVERRIDES.fetch_add(1, Ordering::Relaxed);
            }
        }
    } else if want != have {
        qos::DEFERRED.fetch_add(1, Ordering::Relaxed);
    }
}

/// `XH_QOS_SPLIT`: a title thread about to wait or sleep takes the class another thread
/// asked for it, if it has not yet (nothing without the split; a few loads otherwise).
pub fn qos_catch_up() {
    if !qos::split_on() {
        return;
    }
    let _ = CUR.try_with(|c| {
        if let Ok(c) = c.try_borrow()
            && let Some(t) = c.as_ref()
        {
            let want = t.qos_want.load(Ordering::Relaxed);
            if want != qos::NONE && want != t.qos_have.load(Ordering::Relaxed) && !qos::pinned() {
                qos::CAUGHT_UP.fetch_add(1, Ordering::Relaxed);
                qos_self(t);
            }
        }
    });
}

/// The calling thread replays command lists (`XH_QOS_SPLIT=1` or `XH_GPU_REPLAY_QOS=1`):
/// an override another thread holds on it is ended, and it asks for the interactive
/// class, which it keeps from now on under the split. Returns the call's answer and the
/// scheduler's priority of the thread after it; `None` if the thread did so before.
pub fn replay_thread_enter() -> Option<(i32, i32)> {
    if !qos::pin() {
        return None;
    }
    qos::REPLAY_THREADS.fetch_add(1, Ordering::Relaxed);
    let me = CUR
        .try_with(|c| c.try_borrow().ok().and_then(|c| c.clone()))
        .ok()
        .flatten();
    if let Some(t) = &me {
        qos_end_override(t);
        t.qos_have.store(qos::USER_INTERACTIVE, Ordering::Relaxed);
    }
    let said = qos::set_self(qos::USER_INTERACTIVE);
    Some((said, qos::mach_priority()))
}

/// The title renders sound on the calling thread (the audio endpoint says so): under
/// `XH_QOS_SPLIT` it never goes below the utility class.
pub fn mark_audio_current() {
    if !qos::split_on() {
        return;
    }
    let t = current_thread();
    if !t.qos_audio.swap(true, Ordering::Relaxed) {
        apply_priority(&t, t.priority.load(Ordering::Relaxed));
        eprintln!(
            "[xhost] XH_QOS_SPLIT: the title renders sound on thread {:#x} (priority {}): class {}, never below utility",
            teb::current_thread_id(),
            t.priority.load(Ordering::Relaxed),
            qos::name(t.qos_want.load(Ordering::Relaxed))
        );
    }
}

guest_fn! {
    /// Stored and reported back; of the levels only time-critical changes how the host
    /// schedules the thread (`apply_priority`).
    fn SetThreadPriority(h: u64, priority: i32) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        if !valid_priority(priority) {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if priority != THREAD_MODE_BACKGROUND_BEGIN && priority != THREAD_MODE_BACKGROUND_END {
            t.priority.store(priority, Ordering::Relaxed);
            apply_priority(&t, priority);
        } else if qos::split_on() {
            // (`XH_QOS_SPLIT`: the background mode is the background class until it ends.)
            t.qos_background.store(priority == THREAD_MODE_BACKGROUND_BEGIN, Ordering::Relaxed);
            apply_priority(&t, t.priority.load(Ordering::Relaxed));
        }
        1
    }
}

guest_fn! {
    fn SetThreadPriorityBoost(h: u64, disable: i32) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        t.boost_disabled.store(disable != 0, Ordering::Relaxed);
        1
    }
}

static PROCESS_BOOST_DISABLED: AtomicBool = AtomicBool::new(false);

guest_fn! {
    fn SetProcessPriorityBoost(h: u64, disable: i32) -> i32 {
        if h != CURRENT_PROCESS {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        PROCESS_BOOST_DISABLED.store(disable != 0, Ordering::Relaxed);
        1
    }
}

guest_fn! {
    fn GetProcessId(h: u64) -> u32 {
        if h == CURRENT_PROCESS {
            teb::PROCESS_ID
        } else {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

guest_fn! {
    fn TerminateProcess(h: u64, code: u32) -> i32 {
        if h != CURRENT_PROCESS {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        use std::io::Write;
        eprintln!("[xhost] TerminateProcess({code:#x})");
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        std::process::exit(code as i32)
    }
}

guest_fn! {
    fn GetCurrentThreadStackLimits(low: *mut u64, high: *mut u64) {
        let t = teb::current();
        let (lo, hi) = if t.is_null() {
            let me = unsafe { libc::pthread_self() };
            let base = unsafe { libc::pthread_get_stackaddr_np(me) } as u64;
            (base - unsafe { libc::pthread_get_stacksize_np(me) } as u64, base)
        } else {
            unsafe { ((t.add(teb::TEB_STACK_LIMIT) as *const u64).read(), (t.add(teb::TEB_STACK_BASE) as *const u64).read()) }
        };
        if !low.is_null() {
            unsafe { low.write_unaligned(lo) };
        }
        if !high.is_null() {
            unsafe { high.write_unaligned(hi) };
        }
    }
}

/// STARTUPINFOW is 104 bytes on x64.
const STARTUPINFOW_SIZE: usize = 104;

guest_fn! {
    fn GetStartupInfoW(si: *mut u8) {
        if si.is_null() {
            return;
        }
        unsafe {
            std::ptr::write_bytes(si, 0, STARTUPINFOW_SIZE);
            (si as *mut u32).write_unaligned(STARTUPINFOW_SIZE as u32);
        }
    }
}

guest_fn! { fn DisableThreadLibraryCalls(_module: u64) -> i32 { 1 } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CreateThread,
        _beginthreadex,
        ExitThread,
        _endthreadex,
        GetCurrentThread,
        GetCurrentProcess,
        GetThreadId,
        GetExitCodeThread,
        OpenThread,
        SuspendThread,
        ResumeThread,
        SwitchToThread,
        GetThreadPriority,
        SetThreadPriority,
        SetThreadPriorityBoost,
        SetProcessPriorityBoost,
        GetProcessId,
        TerminateProcess,
        GetCurrentThreadStackLimits,
        GetStartupInfoW,
        DisableThreadLibraryCalls,
    );
    fls::register(r);
    pool::register(r);
    topology::register(r);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use std::time::Duration;

    fn setup() {
        unsafe { teb::setup_thread() };
    }

    fn wait_handle(h: u64, ms: u32) -> u32 {
        handles::wait(&[handles::get(h).unwrap()], false, ms)
    }

    extern "win64" fn ret_param(p: u64) -> u64 {
        p
    }

    extern "win64" fn exit_via_endthreadex(p: u64) -> u64 {
        unsafe { _endthreadex(p as u32 + 1) };
        0xDEAD
    }

    #[test]
    fn thread_create_join_exit_code() {
        setup();
        let mut tid = 0u32;
        let h = unsafe { CreateThread(0, 0, ret_param as *const () as u64, 42, 0, &mut tid) };
        assert_ne!(h, 0);
        assert_ne!(tid, 0);
        assert_eq!(wait_handle(h, 5000), WAIT_OBJECT_0);
        let mut code = 0;
        assert_eq!(unsafe { GetExitCodeThread(h, &mut code) }, 1);
        assert_eq!(code, 42);
        assert_eq!(unsafe { GetThreadId(h) }, tid);
        assert_eq!(unsafe { handles::CloseHandle(h) }, 1);

        let h = unsafe {
            _beginthreadex(
                0,
                0,
                exit_via_endthreadex as *const () as u64,
                7,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_ne!(h, 0);
        assert_eq!(wait_handle(h, 5000), WAIT_OBJECT_0);
        unsafe { GetExitCodeThread(h, &mut code) };
        assert_eq!(code, 8);
        unsafe { handles::CloseHandle(h) };
    }

    #[test]
    fn suspended_start() {
        setup();
        let mut tid = 0u32;
        let h = unsafe {
            CreateThread(
                0,
                64 << 10,
                ret_param as *const () as u64,
                5,
                CREATE_SUSPENDED,
                &mut tid,
            )
        };
        assert_ne!(h, 0);
        assert_eq!(wait_handle(h, 100), WAIT_TIMEOUT);
        let mut code = 0;
        unsafe { GetExitCodeThread(h, &mut code) };
        assert_eq!(code, STILL_ACTIVE);
        // OpenThread finds it by id.
        let h2 = unsafe { OpenThread(0x1F03FF, 0, tid) };
        assert_ne!(h2, 0);
        assert_eq!(unsafe { SuspendThread(h2) }, 1);
        assert_eq!(unsafe { ResumeThread(h) }, 2);
        assert_eq!(wait_handle(h, 100), WAIT_TIMEOUT);
        assert_eq!(unsafe { ResumeThread(h) }, 1);
        assert_eq!(wait_handle(h2, 5000), WAIT_OBJECT_0);
        unsafe { GetExitCodeThread(h2, &mut code) };
        assert_eq!(code, 5);
        assert_eq!(unsafe { OpenThread(0, 0, tid) }, 0);
        unsafe { handles::CloseHandle(h) };
        unsafe { handles::CloseHandle(h2) };
    }

    static SPIN_COUNT: AtomicU64 = AtomicU64::new(0);
    static SPIN_STOP: AtomicBool = AtomicBool::new(false);

    extern "win64" fn spin(_p: u64) -> u64 {
        while !SPIN_STOP.load(Ordering::Relaxed) {
            SPIN_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        3
    }

    #[test]
    fn suspend_resume_running_thread() {
        setup();
        let h = unsafe { CreateThread(0, 0, spin as *const () as u64, 0, 0, std::ptr::null_mut()) };
        assert_ne!(h, 0);
        std::thread::sleep(Duration::from_millis(30));
        assert!(SPIN_COUNT.load(Ordering::Relaxed) > 0);
        assert_eq!(unsafe { SuspendThread(h) }, 0);
        assert_eq!(unsafe { SuspendThread(h) }, 1);
        std::thread::sleep(Duration::from_millis(30));
        let a = SPIN_COUNT.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(80));
        let b = SPIN_COUNT.load(Ordering::Relaxed);
        assert_eq!(a, b, "thread kept running while suspended");
        assert_eq!(unsafe { ResumeThread(h) }, 2);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(SPIN_COUNT.load(Ordering::Relaxed), b, "resumed too early");
        assert_eq!(unsafe { ResumeThread(h) }, 1);
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            SPIN_COUNT.load(Ordering::Relaxed) > b,
            "thread did not resume"
        );
        assert_eq!(unsafe { ResumeThread(h) }, 0);
        SPIN_STOP.store(true, Ordering::Relaxed);
        assert_eq!(wait_handle(h, 5000), WAIT_OBJECT_0);
        assert_eq!(unsafe { SuspendThread(h) }, u32::MAX);
        unsafe { handles::CloseHandle(h) };
    }

    /// The scheduler's current priority of a thread by its Mach port (31 is the default
    /// class, 46 to 47 the interactive one).
    fn scheduled_priority(port: u32) -> i32 {
        unsafe extern "C" {
            fn thread_info(thread: u32, flavor: u32, out: *mut i32, count: *mut u32) -> i32;
        }
        const THREAD_EXTENDED_INFO: u32 = 5;
        // Two 64-bit times, then eight 32-bit fields of which the sixth is the current
        // priority, then the name.
        let mut info = [0i32; 28];
        let mut count = info.len() as u32;
        // The scheduler brings the figure up to date when the thread next comes on.
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(
            unsafe { thread_info(port, THREAD_EXTENDED_INFO, info.as_mut_ptr(), &mut count) },
            0
        );
        info[4 + 5]
    }

    #[test]
    fn a_time_critical_thread_runs_in_the_interactive_class() {
        setup();
        // A thread that tells who it is and then idles, as a title's thread would between
        // jobs; its priority is set by another thread, as the title does it.
        let (tell, told) = std::sync::mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            setup();
            let me = current_thread();
            let port = me.ctl.lock().unwrap().port;
            tell.send((teb::current_thread_id(), port)).unwrap();
            while !stopped.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let (tid, port) = told.recv().unwrap();
        let h = unsafe { OpenThread(0, 0, tid) };
        assert_ne!(h, 0);
        let object = thread_from_handle(h).unwrap();
        let held = || *object.urgent.lock().unwrap() != 0;
        let normal = scheduled_priority(port);
        assert_eq!(unsafe { SetThreadPriority(h, 2) }, 1);
        assert!(!held(), "other levels are only stored");
        assert_eq!(unsafe { SetThreadPriority(h, 15) }, 1);
        assert!(held());
        let urgent = scheduled_priority(port);
        assert_eq!(unsafe { SetThreadPriority(h, 15) }, 1, "twice is once");
        assert_eq!(unsafe { SetThreadPriority(h, 0) }, 1);
        assert!(!held(), "and back");
        let after = scheduled_priority(port);
        // What the scheduler makes of it shows only in a process that is allowed the
        // interactive class: one started by a build tool or a test runner may be held to
        // its launcher's class, and then every thread stays where it was (in the running
        // title, `ps -M` shows these threads at 46 or 47 against 31).
        let probe = std::thread::spawn(|| {
            let port = unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) };
            unsafe {
                libc::pthread_set_qos_class_self_np(
                    libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                    0,
                )
            };
            scheduled_priority(port)
        });
        if probe.join().unwrap() >= 45 {
            assert!(
                urgent >= 45 && after == normal,
                "normal {normal}, time-critical {urgent}, after {after}"
            );
        } else {
            eprintln!(
                "this process is held below the interactive class: the scheduler's side was not checked (normal {normal}, time-critical {urgent})"
            );
        }
        stop.store(true, Ordering::SeqCst);
        thread.join().unwrap();
        unsafe { handles::CloseHandle(h) };
    }

    #[test]
    fn pseudo_handles_and_priority() {
        setup();
        assert_eq!(unsafe { GetCurrentThread() }, CURRENT_THREAD);
        assert_eq!(
            unsafe { GetThreadId(CURRENT_THREAD) },
            teb::current_thread_id()
        );
        let mut code = 0;
        assert_eq!(unsafe { GetExitCodeThread(CURRENT_THREAD, &mut code) }, 1);
        assert_eq!(code, STILL_ACTIVE);
        assert_eq!(unsafe { GetThreadPriority(CURRENT_THREAD) }, 0);
        assert_eq!(unsafe { SetThreadPriority(CURRENT_THREAD, 2) }, 1);
        assert_eq!(unsafe { GetThreadPriority(CURRENT_THREAD) }, 2);
        assert_eq!(unsafe { SetThreadPriority(CURRENT_THREAD, 15) }, 1);
        assert_eq!(unsafe { SetThreadPriority(CURRENT_THREAD, 7) }, 0);
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            unsafe { GetThreadPriority(0x1234_5670) },
            THREAD_PRIORITY_ERROR_RETURN
        );
        assert_eq!(unsafe { SetProcessPriorityBoost(CURRENT_PROCESS, 1) }, 1);
        assert_eq!(
            unsafe { GetProcessId(GetCurrentProcess()) },
            teb::PROCESS_ID
        );
        let h = unsafe { OpenThread(0, 0, teb::current_thread_id()) };
        assert_ne!(h, 0);
        assert_eq!(unsafe { GetThreadId(h) }, teb::current_thread_id());
        assert_eq!(wait_handle(h, 0), WAIT_TIMEOUT);
        unsafe { handles::CloseHandle(h) };
        assert!(Arc::ptr_eq(&current_thread(), &current_thread()));
    }

    #[test]
    fn stack_limits_and_startup_info() {
        setup();
        let (mut lo, mut hi) = (0u64, 0u64);
        unsafe { GetCurrentThreadStackLimits(&mut lo, &mut hi) };
        let here = &lo as *const u64 as u64;
        assert!(lo < here && here < hi);
        let mut si = [0xAAu8; STARTUPINFOW_SIZE];
        unsafe { GetStartupInfoW(si.as_mut_ptr()) };
        assert_eq!(u32::from_le_bytes(si[0..4].try_into().unwrap()), 104);
        assert!(si[4..].iter().all(|&b| b == 0));
        assert_eq!(stack_size_for(0, 0), 1 << 20);
        assert_eq!(stack_size_for(4096, 0), 1 << 20);
        assert_eq!(
            stack_size_for(4096, STACK_SIZE_PARAM_IS_A_RESERVATION),
            MIN_STACK
        );
        assert_eq!(stack_size_for(3 << 20, 0), 3 << 20);
    }
}
