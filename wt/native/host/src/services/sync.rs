//! Service family: sync. See services/mod.rs for conventions.
//!
//! * `locks`  — CRITICAL_SECTION, SRWLOCK, CONDITION_VARIABLE, INIT_ONCE, WaitOnAddress
//!   (state kept entirely inside the guest object, built on `futex`).
//! * `slist`  — interlocked SLists.
//! * here     — events / mutexes / semaphores (`KObject`s in the shared handle table),
//!   WaitFor*, Sleep*, ETW provider no-ops, and threadpool-callback waits (delegated).

mod futex;
mod locks;
mod slist;

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Once, OnceLock};
use std::time::Duration;

use crate::handles::{
    self, CURRENT_PROCESS, CURRENT_THREAD, ERROR_INVALID_HANDLE, INFINITE, KObject, WAIT_FAILED,
};
use crate::registry::Registry;
use crate::teb;

use locks::ERROR_INVALID_PARAMETER;

const ERROR_NOT_OWNER: u32 = 288;
const ERROR_TOO_MANY_POSTS: u32 = 298;
const MAXIMUM_WAIT_OBJECTS: u32 = 64;

// ---------------------------------------------------------------------------------------------
// Kernel objects
// ---------------------------------------------------------------------------------------------

pub struct Event {
    manual: bool,
    state: AtomicBool,
}

impl KObject for Event {
    fn type_name(&self) -> &'static str {
        "Event"
    }
    fn waitable(&self) -> bool {
        true
    }
    fn is_signaled(&self, _tid: u32) -> bool {
        self.state.load(Relaxed)
    }
    fn acquire(&self, _tid: u32) {
        if !self.manual {
            self.state.store(false, Relaxed);
        }
    }
    fn set_signaled(&self) -> bool {
        handles::signal_state_change(|| self.state.store(true, Relaxed));
        true
    }
    fn reset_signaled(&self) -> bool {
        handles::signal_state_change(|| self.state.store(false, Relaxed));
        true
    }
    fn debug_state(&self) -> String {
        format!(
            "{} {}",
            if self.manual {
                "manual-reset"
            } else {
                "auto-reset"
            },
            if self.state.load(Relaxed) {
                "set"
            } else {
                "clear"
            }
        )
    }
}

pub struct Mutex {
    owner: AtomicU32,
    count: AtomicU32,
}

impl KObject for Mutex {
    fn type_name(&self) -> &'static str {
        "Mutex"
    }
    fn waitable(&self) -> bool {
        true
    }
    fn is_signaled(&self, tid: u32) -> bool {
        let o = self.owner.load(Relaxed);
        o == 0 || o == tid
    }
    fn acquire(&self, tid: u32) {
        self.owner.store(tid, Relaxed);
        self.count.fetch_add(1, Relaxed);
    }
    fn debug_state(&self) -> String {
        format!(
            "owner {:x} depth {}",
            self.owner.load(Relaxed),
            self.count.load(Relaxed)
        )
    }
}

pub struct Semaphore {
    count: AtomicI32,
    max: i32,
}

impl KObject for Semaphore {
    fn type_name(&self) -> &'static str {
        "Semaphore"
    }
    fn waitable(&self) -> bool {
        true
    }
    fn is_signaled(&self, _tid: u32) -> bool {
        self.count.load(Relaxed) > 0
    }
    fn acquire(&self, _tid: u32) {
        self.count.fetch_sub(1, Relaxed);
    }
    fn debug_state(&self) -> String {
        format!("count {} of {}", self.count.load(Relaxed), self.max)
    }
}

/// Stand-in for the current-process / current-thread pseudo-handles: never signaled while
/// we are running, so waits on them time out (or block forever) exactly as on Windows.
struct NeverSignaled;

impl KObject for NeverSignaled {
    fn type_name(&self) -> &'static str {
        "PseudoHandle"
    }
    fn waitable(&self) -> bool {
        true
    }
}

fn log_named(api: &str, named: bool) {
    static ONCE: Once = Once::new();
    if named {
        ONCE.call_once(|| eprintln!("[xhost] note: {api}: object names are ignored (every create makes a new anonymous object)"));
    }
}

fn create_event(manual: bool, initial: bool) -> u64 {
    teb::set_last_error(0);
    handles::insert(Arc::new(Event {
        manual,
        state: AtomicBool::new(initial),
    }))
}

guest_fn! {
    fn CreateEventW(_attrs: u64, manual: i32, initial: i32, name: *const u16) -> u64 {
        log_named("CreateEventW", !name.is_null());
        create_event(manual != 0, initial != 0)
    }
}

guest_fn! {
    fn CreateEventA(_attrs: u64, manual: i32, initial: i32, name: *const u8) -> u64 {
        log_named("CreateEventA", !name.is_null());
        create_event(manual != 0, initial != 0)
    }
}

const CREATE_EVENT_MANUAL_RESET: u32 = 1;
const CREATE_EVENT_INITIAL_SET: u32 = 2;

guest_fn! {
    fn CreateEventExW(_attrs: u64, name: *const u16, flags: u32, _access: u32) -> u64 {
        log_named("CreateEventExW", !name.is_null());
        if flags & !(CREATE_EVENT_MANUAL_RESET | CREATE_EVENT_INITIAL_SET) != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        create_event(flags & CREATE_EVENT_MANUAL_RESET != 0, flags & CREATE_EVENT_INITIAL_SET != 0)
    }
}

guest_fn! {
    fn CreateEventExA(_attrs: u64, name: *const u8, flags: u32, _access: u32) -> u64 {
        log_named("CreateEventExA", !name.is_null());
        if flags & !(CREATE_EVENT_MANUAL_RESET | CREATE_EVENT_INITIAL_SET) != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        create_event(flags & CREATE_EVENT_MANUAL_RESET != 0, flags & CREATE_EVENT_INITIAL_SET != 0)
    }
}

guest_fn! {
    /// Works on any object that supports `set_signaled` (events, including ones made elsewhere).
    fn SetEvent(h: u64) -> i32 {
        match handles::get(h) {
            Some(o) if o.set_signaled() => 1,
            _ => {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        }
    }
}

guest_fn! {
    fn ResetEvent(h: u64) -> i32 {
        match handles::get(h) {
            Some(o) if o.reset_signaled() => 1,
            _ => {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        }
    }
}

fn create_mutex(initial_owner: bool) -> u64 {
    let tid = teb::current_thread_id();
    let m = if initial_owner {
        Mutex {
            owner: AtomicU32::new(tid),
            count: AtomicU32::new(1),
        }
    } else {
        Mutex {
            owner: AtomicU32::new(0),
            count: AtomicU32::new(0),
        }
    };
    teb::set_last_error(0);
    handles::insert(Arc::new(m))
}

guest_fn! {
    fn CreateMutexA(_attrs: u64, initial_owner: i32, name: *const u8) -> u64 {
        log_named("CreateMutexA", !name.is_null());
        create_mutex(initial_owner != 0)
    }
}

guest_fn! {
    fn CreateMutexW(_attrs: u64, initial_owner: i32, name: *const u16) -> u64 {
        log_named("CreateMutexW", !name.is_null());
        create_mutex(initial_owner != 0)
    }
}

guest_fn! {
    fn CreateMutexExW(_attrs: u64, name: *const u16, flags: u32, _access: u32) -> u64 {
        log_named("CreateMutexExW", !name.is_null());
        if flags & !1 != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        create_mutex(flags & 1 != 0) // CREATE_MUTEX_INITIAL_OWNER
    }
}

guest_fn! {
    fn ReleaseMutex(h: u64) -> i32 {
        let Some(m) = handles::get_as::<Mutex>(h) else {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let tid = teb::current_thread_id();
        let ok = handles::signal_state_change(|| {
            if m.owner.load(Relaxed) != tid || m.count.load(Relaxed) == 0 {
                return false;
            }
            if m.count.fetch_sub(1, Relaxed) == 1 {
                m.owner.store(0, Relaxed);
            }
            true
        });
        if !ok {
            teb::set_last_error(ERROR_NOT_OWNER);
        }
        ok as i32
    }
}

fn create_semaphore(initial: i32, max: i32) -> u64 {
    if max <= 0 || initial < 0 || initial > max {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    teb::set_last_error(0);
    handles::insert(Arc::new(Semaphore {
        count: AtomicI32::new(initial),
        max,
    }))
}

guest_fn! {
    fn CreateSemaphoreW(_attrs: u64, initial: i32, max: i32, name: *const u16) -> u64 {
        log_named("CreateSemaphoreW", !name.is_null());
        create_semaphore(initial, max)
    }
}

guest_fn! {
    fn CreateSemaphoreA(_attrs: u64, initial: i32, max: i32, name: *const u8) -> u64 {
        log_named("CreateSemaphoreA", !name.is_null());
        create_semaphore(initial, max)
    }
}

guest_fn! {
    fn CreateSemaphoreExW(_attrs: u64, initial: i32, max: i32, name: *const u16, flags: u32, _access: u32) -> u64 {
        log_named("CreateSemaphoreExW", !name.is_null());
        if flags != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        create_semaphore(initial, max)
    }
}

guest_fn! {
    fn ReleaseSemaphore(h: u64, n: i32, prev: *mut i32) -> i32 {
        let Some(s) = handles::get_as::<Semaphore>(h) else {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if n <= 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let r = handles::signal_state_change(|| {
            let c = s.count.load(Relaxed);
            if c.checked_add(n).is_none_or(|v| v > s.max) {
                return None;
            }
            s.count.store(c + n, Relaxed);
            Some(c)
        });
        match r {
            Some(c) => {
                if !prev.is_null() {
                    unsafe { prev.write_unaligned(c) };
                }
                1
            }
            None => {
                teb::set_last_error(ERROR_TOO_MANY_POSTS);
                0
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Waits
// ---------------------------------------------------------------------------------------------

fn resolve(h: u64) -> Option<Arc<dyn KObject>> {
    static PSEUDO: OnceLock<Arc<dyn KObject>> = OnceLock::new();
    if h == CURRENT_PROCESS || h == CURRENT_THREAD {
        return Some(PSEUDO.get_or_init(|| Arc::new(NeverSignaled)).clone());
    }
    handles::get(h)
}

fn wait_single(h: u64, ms: u32) -> u32 {
    match resolve(h) {
        Some(o) => {
            let _note = crate::dbg::WaitNote::new(&[h]);
            handles::wait(&[o], false, ms)
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            WAIT_FAILED
        }
    }
}

fn wait_multiple(count: u32, hs: *const u64, all: bool, ms: u32) -> u32 {
    if count == 0 || count > MAXIMUM_WAIT_OBJECTS || hs.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let mut objs = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let h = unsafe { hs.add(i).read_unaligned() };
        match resolve(h) {
            Some(o) => objs.push(o),
            None => {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                return WAIT_FAILED;
            }
        }
    }
    if all {
        // Windows rejects the same object twice in a wait-all.
        for i in 0..objs.len() {
            for j in 0..i {
                if Arc::ptr_eq(&objs[i], &objs[j]) {
                    teb::set_last_error(ERROR_INVALID_PARAMETER);
                    return WAIT_FAILED;
                }
            }
        }
    }
    let _note =
        crate::dbg::WaitNote::new(unsafe { std::slice::from_raw_parts(hs, count.min(3) as usize) });
    handles::wait(&objs, all, ms)
}

// No APCs exist yet, so alertable waits behave as non-alertable ones.
guest_fn! { fn WaitForSingleObject(h: u64, ms: u32) -> u32 { wait_single(h, ms) } }
guest_fn! { fn WaitForSingleObjectEx(h: u64, ms: u32, _alertable: i32) -> u32 { wait_single(h, ms) } }
guest_fn! {
    fn WaitForMultipleObjects(count: u32, hs: *const u64, all: i32, ms: u32) -> u32 { wait_multiple(count, hs, all != 0, ms) }
}
guest_fn! {
    fn WaitForMultipleObjectsEx(count: u32, hs: *const u64, all: i32, ms: u32, _alertable: i32) -> u32 {
        wait_multiple(count, hs, all != 0, ms)
    }
}

fn sleep_ms(ms: u32) {
    // (`XH_QOS_SPLIT`: a class another thread asked for this one is taken here.)
    crate::services::thread::qos_catch_up();
    match ms {
        0 => std::thread::yield_now(),
        INFINITE => loop {
            std::thread::sleep(Duration::from_secs(3600));
        },
        n => std::thread::sleep(Duration::from_millis(n as u64)),
    }
}

guest_fn! { fn Sleep(ms: u32) { sleep_ms(ms) } }
guest_fn! { fn SleepEx(ms: u32, _alertable: i32) -> u32 { sleep_ms(ms); 0 } }

// ---------------------------------------------------------------------------------------------
// ETW (advapi32). There is no trace session in this process, so a registered provider is
// simply never enabled: registration hands out a handle, writes are dropped, and the enable
// callback is never invoked — the same observable behaviour as Windows with no listener.
// ---------------------------------------------------------------------------------------------

static NEXT_ETW_HANDLE: AtomicU64 = AtomicU64::new(1);

guest_fn! {
    fn EventRegister(provider: *const u8, _cb: usize, _ctx: u64, out: *mut u64) -> u32 {
        if provider.is_null() || out.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        unsafe { out.write_unaligned(NEXT_ETW_HANDLE.fetch_add(1, Relaxed)) };
        0
    }
}
guest_fn! { fn EventUnregister(_h: u64) -> u32 { 0 } }
guest_fn! { fn EventSetInformation(_h: u64, _class: u32, _info: *const u8, _len: u32) -> u32 { 0 } }
guest_fn! { fn EventEnabled(_h: u64, _desc: *const u8) -> u8 { 0 } }
guest_fn! { fn EventProviderEnabled(_h: u64, _level: u8, _kw: u64) -> u8 { 0 } }
guest_fn! { fn EventWrite(_h: u64, _desc: *const u8, _n: u32, _data: *const u8) -> u32 { 0 } }
guest_fn! {
    fn EventWriteTransfer(_h: u64, _desc: *const u8, _act: *const u8, _rel: *const u8, _n: u32, _data: *const u8) -> u32 { 0 }
}

pub fn register(r: &mut Registry) {
    locks::register(r);
    slist::register(r);
    reg!(
        r,
        CreateEventW,
        CreateEventA,
        CreateEventExW,
        CreateEventExA,
        SetEvent,
        ResetEvent,
        CreateMutexA,
        CreateMutexW,
        CreateMutexExW,
        ReleaseMutex,
        CreateSemaphoreW,
        CreateSemaphoreA,
        CreateSemaphoreExW,
        ReleaseSemaphore,
        WaitForSingleObject,
        WaitForSingleObjectEx,
        WaitForMultipleObjects,
        WaitForMultipleObjectsEx,
        Sleep,
        SleepEx,
        EventRegister,
        EventUnregister,
        EventSetInformation,
        EventEnabled,
        EventProviderEnabled,
        EventWrite,
        EventWriteTransfer,
    );
}

#[cfg(test)]
mod tests;
