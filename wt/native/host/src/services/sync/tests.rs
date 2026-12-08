use super::locks::*;
use super::slist::*;
use super::*;
use crate::handles::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use std::sync::atomic::AtomicUsize;
use std::thread::JoinHandle;
use std::time::Instant;

fn spawn<F: FnOnce() + Send + 'static>(f: F) -> JoinHandle<()> {
    std::thread::spawn(move || {
        unsafe { teb::setup_thread() };
        f()
    })
}

fn setup() {
    unsafe { teb::setup_thread() };
}

/// Guest-memory-like zeroed, 16-byte aligned block that outlives the test threads.
fn block(n: usize) -> usize {
    let mut p: *mut libc::c_void = std::ptr::null_mut();
    unsafe {
        libc::posix_memalign(&mut p, 16, n);
        std::ptr::write_bytes(p as *mut u8, 0, n);
    }
    p as usize
}

struct Racy(std::cell::UnsafeCell<u64>);
unsafe impl Sync for Racy {}

#[test]
fn critical_section_recursion_and_layout() {
    setup();
    let cs = block(40) as *mut u8;
    unsafe {
        InitializeCriticalSection(cs);
        EnterCriticalSection(cs);
        EnterCriticalSection(cs);
        assert_eq!(TryEnterCriticalSection(cs), 1);
        assert_eq!((cs.add(12) as *const i32).read(), 3);
        assert_eq!(
            (cs.add(16) as *const u64).read(),
            teb::current_thread_id() as u64
        );
        LeaveCriticalSection(cs);
        LeaveCriticalSection(cs);
        LeaveCriticalSection(cs);
        assert_eq!((cs.add(16) as *const u64).read(), 0);
        DeleteCriticalSection(cs);
    }
}

#[test]
fn critical_section_contention() {
    setup();
    let cs = block(40);
    unsafe { assert_eq!(InitializeCriticalSectionEx(cs as *mut u8, 100, 0), 1) };
    let counter: &'static Racy = Box::leak(Box::new(Racy(std::cell::UnsafeCell::new(0))));
    let ts: Vec<_> = (0..6)
        .map(|_| {
            spawn(move || {
                for _ in 0..20_000 {
                    unsafe {
                        EnterCriticalSection(cs as *mut u8);
                        EnterCriticalSection(cs as *mut u8); // recursive
                        let v = counter.0.get().read_volatile();
                        counter.0.get().write_volatile(v + 1);
                        LeaveCriticalSection(cs as *mut u8);
                        LeaveCriticalSection(cs as *mut u8);
                    }
                }
            })
        })
        .collect();
    ts.into_iter().for_each(|t| t.join().unwrap());
    assert_eq!(unsafe { *counter.0.get() }, 120_000);
}

#[test]
fn critical_section_try_enter_other_thread_and_zero_init() {
    setup();
    let cs = block(40); // never initialised: all-zero must work
    unsafe { EnterCriticalSection(cs as *mut u8) };
    spawn(move || assert_eq!(unsafe { TryEnterCriticalSection(cs as *mut u8) }, 0))
        .join()
        .unwrap();
    unsafe { LeaveCriticalSection(cs as *mut u8) };
    spawn(move || unsafe {
        assert_eq!(TryEnterCriticalSection(cs as *mut u8), 1);
        LeaveCriticalSection(cs as *mut u8);
    })
    .join()
    .unwrap();
}

#[test]
fn srw_exclusive_contention() {
    setup();
    let l = block(8);
    let counter: &'static Racy = Box::leak(Box::new(Racy(std::cell::UnsafeCell::new(0))));
    let ts: Vec<_> = (0..6)
        .map(|_| {
            spawn(move || {
                for i in 0..20_000 {
                    unsafe {
                        if i % 7 == 0 {
                            while TryAcquireSRWLockExclusive(l as *mut u64) == 0 {}
                        } else {
                            AcquireSRWLockExclusive(l as *mut u64);
                        }
                        let v = counter.0.get().read_volatile();
                        counter.0.get().write_volatile(v + 1);
                        ReleaseSRWLockExclusive(l as *mut u64);
                    }
                }
            })
        })
        .collect();
    ts.into_iter().for_each(|t| t.join().unwrap());
    assert_eq!(unsafe { *counter.0.get() }, 120_000);
    assert_eq!(unsafe { (l as *const u64).read() }, 0);
}

#[test]
fn srw_shared_and_exclusive() {
    setup();
    let l = block(8);
    let readers_in = Arc::new(AtomicU32::new(0));
    let max_readers = Arc::new(AtomicU32::new(0));
    let writer_in = Arc::new(AtomicBool::new(false));
    let bad = Arc::new(AtomicBool::new(false));
    let mut ts = Vec::new();
    for t in 0..8 {
        let (ri, mr, wi, bad) = (
            readers_in.clone(),
            max_readers.clone(),
            writer_in.clone(),
            bad.clone(),
        );
        ts.push(spawn(move || {
            for _ in 0..2000 {
                unsafe {
                    if t < 2 {
                        AcquireSRWLockExclusive(l as *mut u64);
                        wi.store(true, SeqCst);
                        if ri.load(SeqCst) != 0 {
                            bad.store(true, SeqCst);
                        }
                        std::hint::spin_loop();
                        wi.store(false, SeqCst);
                        ReleaseSRWLockExclusive(l as *mut u64);
                    } else {
                        AcquireSRWLockShared(l as *mut u64);
                        let n = ri.fetch_add(1, SeqCst) + 1;
                        mr.fetch_max(n, SeqCst);
                        if wi.load(SeqCst) {
                            bad.store(true, SeqCst);
                        }
                        for _ in 0..50 {
                            std::hint::spin_loop();
                        }
                        ri.fetch_sub(1, SeqCst);
                        ReleaseSRWLockShared(l as *mut u64);
                    }
                }
            }
        }));
    }
    ts.into_iter().for_each(|t| t.join().unwrap());
    assert!(!bad.load(SeqCst), "reader and writer overlapped");
    assert_eq!(unsafe { (l as *const u64).read() }, 0);
    // Two readers can hold it together, and a writer is excluded meanwhile.
    unsafe {
        assert_eq!(TryAcquireSRWLockShared(l as *mut u64), 1);
        assert_eq!(TryAcquireSRWLockShared(l as *mut u64), 1);
        assert_eq!(TryAcquireSRWLockExclusive(l as *mut u64), 0);
        ReleaseSRWLockShared(l as *mut u64);
        ReleaseSRWLockShared(l as *mut u64);
        assert_eq!(TryAcquireSRWLockExclusive(l as *mut u64), 1);
        assert_eq!(TryAcquireSRWLockShared(l as *mut u64), 0);
        ReleaseSRWLockExclusive(l as *mut u64);
    }
    let _ = max_readers.load(SeqCst);
}

#[test]
fn condvar_cs_producer_consumer() {
    setup();
    let cs = block(40);
    let cv = block(8);
    let queue = block(8); // item count guarded by cs
    unsafe { InitializeCriticalSection(cs as *mut u8) };
    let consumed = Arc::new(AtomicU32::new(0));
    let mut ts = Vec::new();
    for _ in 0..4 {
        let consumed = consumed.clone();
        ts.push(spawn(move || unsafe {
            for _ in 0..500 {
                EnterCriticalSection(cs as *mut u8);
                while (queue as *const u64).read_volatile() == 0 {
                    assert_eq!(
                        SleepConditionVariableCS(cv as *mut u64, cs as *mut u8, INFINITE),
                        1
                    );
                }
                let q = queue as *mut u64;
                q.write_volatile(q.read_volatile() - 1);
                LeaveCriticalSection(cs as *mut u8);
                consumed.fetch_add(1, SeqCst);
            }
        }));
    }
    for i in 0..2000 {
        unsafe {
            EnterCriticalSection(cs as *mut u8);
            let q = queue as *mut u64;
            q.write_volatile(q.read_volatile() + 1);
            LeaveCriticalSection(cs as *mut u8);
            if i % 3 == 0 {
                WakeAllConditionVariable(cv as *mut u64)
            } else {
                WakeConditionVariable(cv as *mut u64)
            }
        }
    }
    unsafe { WakeAllConditionVariable(cv as *mut u64) };
    ts.into_iter().for_each(|t| t.join().unwrap());
    assert_eq!(consumed.load(SeqCst), 2000);
}

#[test]
fn condvar_srw_wake_and_timeout() {
    setup();
    let l = block(8);
    let cv = block(8);
    let flag = Arc::new(AtomicBool::new(false));
    // Timeout path: FALSE + ERROR_TIMEOUT, lock re-acquired.
    unsafe {
        AcquireSRWLockExclusive(l as *mut u64);
        let t = Instant::now();
        assert_eq!(
            SleepConditionVariableSRW(cv as *mut u64, l as *mut u64, 40, 0),
            0
        );
        assert_eq!(teb::last_error(), ERROR_TIMEOUT);
        assert!(t.elapsed() >= Duration::from_millis(39));
        assert_eq!(
            TryAcquireSRWLockShared(l as *mut u64),
            0,
            "lock must be held again"
        );
        ReleaseSRWLockExclusive(l as *mut u64);
    }
    // Shared-mode sleepers get woken by WakeAll.
    let mut ts = Vec::new();
    for _ in 0..3 {
        let flag = flag.clone();
        ts.push(spawn(move || unsafe {
            AcquireSRWLockShared(l as *mut u64);
            while !flag.load(SeqCst) {
                SleepConditionVariableSRW(cv as *mut u64, l as *mut u64, INFINITE, 1);
            }
            ReleaseSRWLockShared(l as *mut u64);
        }));
    }
    std::thread::sleep(Duration::from_millis(30));
    unsafe {
        AcquireSRWLockExclusive(l as *mut u64);
        flag.store(true, SeqCst);
        ReleaseSRWLockExclusive(l as *mut u64);
        WakeAllConditionVariable(cv as *mut u64);
    }
    ts.into_iter().for_each(|t| t.join().unwrap());
    // CS timeout with recursion restores the depth.
    let cs = block(40) as *mut u8;
    unsafe {
        InitializeCriticalSection(cs);
        EnterCriticalSection(cs);
        EnterCriticalSection(cs);
        assert_eq!(SleepConditionVariableCS(cv as *mut u64, cs, 10), 0);
        assert_eq!(teb::last_error(), ERROR_TIMEOUT);
        assert_eq!((cs.add(12) as *const i32).read(), 2);
        LeaveCriticalSection(cs);
        LeaveCriticalSection(cs);
    }
}

#[test]
fn events_auto_and_manual() {
    setup();
    unsafe {
        let auto = CreateEventW(0, 0, 0, std::ptr::null());
        assert_ne!(auto, 0);
        assert_eq!(WaitForSingleObject(auto, 0), WAIT_TIMEOUT);
        let woke = Arc::new(AtomicU32::new(0));
        let ts: Vec<_> = (0..4)
            .map(|_| {
                let woke = woke.clone();
                spawn(move || {
                    if WaitForSingleObject(auto, 300) == WAIT_OBJECT_0 {
                        woke.fetch_add(1, SeqCst);
                    }
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(SetEvent(auto), 1);
        ts.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(
            woke.load(SeqCst),
            1,
            "auto-reset releases exactly one waiter"
        );

        let manual = CreateEventA(0, 1, 0, std::ptr::null());
        let woke = Arc::new(AtomicU32::new(0));
        let ts: Vec<_> = (0..4)
            .map(|_| {
                let woke = woke.clone();
                spawn(move || {
                    assert_eq!(WaitForSingleObjectEx(manual, INFINITE, 1), WAIT_OBJECT_0);
                    woke.fetch_add(1, SeqCst);
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(30));
        SetEvent(manual);
        ts.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(woke.load(SeqCst), 4);
        assert_eq!(WaitForSingleObject(manual, 0), WAIT_OBJECT_0);
        assert_eq!(ResetEvent(manual), 1);
        assert_eq!(WaitForSingleObject(manual, 0), WAIT_TIMEOUT);
        let ex = CreateEventExW(0, std::ptr::null(), 3, 0);
        assert_eq!(WaitForSingleObject(ex, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(ex, 0), WAIT_OBJECT_0);
        assert_eq!(SetEvent(0xDEAD_0000), 0);
        assert_eq!(teb::last_error(), ERROR_INVALID_HANDLE);
        assert_eq!(WaitForSingleObject(0xDEAD_0000, 0), WAIT_FAILED);
    }
}

#[test]
fn wait_any_and_wait_all() {
    setup();
    unsafe {
        let hs = [
            CreateEventW(0, 0, 0, std::ptr::null()),
            CreateEventW(0, 0, 0, std::ptr::null()),
            CreateEventW(0, 1, 0, std::ptr::null()),
        ];
        let hp = hs.as_ptr() as usize;
        // Wait-any reports the index of the signaled object.
        let h1 = hs[1];
        let t = spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            SetEvent(h1);
        });
        assert_eq!(
            WaitForMultipleObjects(3, hp as *const u64, 0, 2000),
            WAIT_OBJECT_0 + 1
        );
        t.join().unwrap();
        // Wait-all needs every object; partially signaled times out without consuming.
        SetEvent(hs[0]);
        assert_eq!(
            WaitForMultipleObjects(3, hp as *const u64, 1, 30),
            WAIT_TIMEOUT
        );
        assert_eq!(WaitForSingleObject(hs[0], 0), WAIT_OBJECT_0); // still signaled, consumed now
        let hs2 = hs;
        let t = spawn(move || {
            assert_eq!(
                WaitForMultipleObjectsEx(3, hs2.as_ptr(), 1, 3000, 0),
                WAIT_OBJECT_0
            );
        });
        for h in hs {
            std::thread::sleep(Duration::from_millis(10));
            SetEvent(h);
        }
        t.join().unwrap();
        assert_eq!(
            WaitForSingleObject(hs[0], 0),
            WAIT_TIMEOUT,
            "auto-reset consumed by wait-all"
        );
        assert_eq!(
            WaitForSingleObject(hs[2], 0),
            WAIT_OBJECT_0,
            "manual stays set"
        );
        // Parameter validation.
        assert_eq!(
            WaitForMultipleObjects(0, hp as *const u64, 0, 0),
            WAIT_FAILED
        );
        let dup = [hs[0], hs[0]];
        assert_eq!(WaitForMultipleObjects(2, dup.as_ptr(), 1, 0), WAIT_FAILED);
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        // Pseudo-handles are waitable and never signaled.
        let t = Instant::now();
        assert_eq!(WaitForSingleObject(CURRENT_THREAD, 20), WAIT_TIMEOUT);
        assert!(t.elapsed() >= Duration::from_millis(19));
    }
}

#[test]
fn mutex_recursive_and_contended() {
    setup();
    unsafe {
        let m = CreateMutexA(0, 1, std::ptr::null());
        assert_eq!(WaitForSingleObject(m, 0), WAIT_OBJECT_0); // recursive
        spawn(move || {
            assert_eq!(WaitForSingleObject(m, 10), WAIT_TIMEOUT);
            assert_eq!(ReleaseMutex(m), 0);
            assert_eq!(teb::last_error(), ERROR_NOT_OWNER);
        })
        .join()
        .unwrap();
        assert_eq!(ReleaseMutex(m), 1);
        assert_eq!(ReleaseMutex(m), 1);
        assert_eq!(ReleaseMutex(m), 0);
        let counter: &'static Racy = Box::leak(Box::new(Racy(std::cell::UnsafeCell::new(0))));
        let ts: Vec<_> = (0..4)
            .map(|_| {
                spawn(move || {
                    for _ in 0..500 {
                        assert_eq!(WaitForSingleObject(m, INFINITE), WAIT_OBJECT_0);
                        let v = counter.0.get().read_volatile();
                        counter.0.get().write_volatile(v + 1);
                        assert_eq!(ReleaseMutex(m), 1);
                    }
                })
            })
            .collect();
        ts.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(*counter.0.get(), 2000);
        let mx = CreateMutexExW(0, std::ptr::null(), 0, 0);
        assert_eq!(WaitForSingleObject(mx, 0), WAIT_OBJECT_0);
        assert_eq!(ReleaseMutex(mx), 1);
    }
}

#[test]
fn semaphores() {
    setup();
    unsafe {
        assert_eq!(CreateSemaphoreW(0, 3, 2, std::ptr::null()), 0);
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        let s = CreateSemaphoreExW(0, 2, 3, std::ptr::null(), 0, 0);
        assert_eq!(WaitForSingleObject(s, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(s, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(s, 0), WAIT_TIMEOUT);
        let mut prev = -1;
        assert_eq!(ReleaseSemaphore(s, 3, &mut prev), 1);
        assert_eq!(prev, 0);
        assert_eq!(ReleaseSemaphore(s, 1, &mut prev), 0);
        assert_eq!(teb::last_error(), ERROR_TOO_MANY_POSTS);
        // Contention: 6 workers share 3 permits.
        let s2 = CreateSemaphoreW(0, 0, 100, std::ptr::null());
        let got = Arc::new(AtomicU32::new(0));
        let ts: Vec<_> = (0..6)
            .map(|_| {
                let got = got.clone();
                spawn(move || {
                    for _ in 0..10 {
                        assert_eq!(WaitForSingleObject(s2, 5000), WAIT_OBJECT_0);
                        got.fetch_add(1, SeqCst);
                    }
                })
            })
            .collect();
        for _ in 0..30 {
            assert_eq!(ReleaseSemaphore(s2, 2, std::ptr::null_mut()), 1);
        }
        ts.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(got.load(SeqCst), 60);
    }
}

#[test]
fn wait_on_address() {
    setup();
    unsafe {
        let a = block(16);
        let cmp: u32 = 0;
        // Mismatch returns immediately.
        (a as *mut u32).write(5);
        assert_eq!(
            WaitOnAddress(a as *const u8, &cmp as *const u32 as *const u8, 4, INFINITE),
            1
        );
        // Timeout.
        (a as *mut u32).write(0);
        let t = Instant::now();
        assert_eq!(
            WaitOnAddress(a as *const u8, &cmp as *const u32 as *const u8, 4, 30),
            0
        );
        assert_eq!(teb::last_error(), ERROR_TIMEOUT);
        assert!(t.elapsed() >= Duration::from_millis(29));
        assert_eq!(
            WaitOnAddress(a as *const u8, &cmp as *const u32 as *const u8, 3, 0),
            0
        );
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        // Wake-ups for every size, including a 1-byte value at an odd address.
        for (off, size) in [(0usize, 4usize), (3, 1), (6, 2), (8, 8)] {
            let p = a + off;
            let ts: Vec<_> = (0..3)
                .map(|_| {
                    spawn(move || {
                        let zero = 0u64;
                        while read(p, size) == 0 {
                            WaitOnAddress(
                                p as *const u8,
                                &zero as *const u64 as *const u8,
                                size,
                                INFINITE,
                            );
                        }
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_millis(20));
            write(p, size, 1);
            WakeByAddressAll(p as *const u8);
            ts.into_iter().for_each(|t| t.join().unwrap());
        }
        // WakeByAddressSingle wakes a single waiter that is blocked.
        let p = a + 12;
        (p as *mut u32).write(0);
        let t = spawn(move || {
            let zero = 0u32;
            while (p as *const u32).read_volatile() == 0 {
                WaitOnAddress(
                    p as *const u8,
                    &zero as *const u32 as *const u8,
                    4,
                    INFINITE,
                );
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        (p as *mut u32).write_volatile(1);
        WakeByAddressSingle(p as *const u8);
        t.join().unwrap();
    }

    unsafe fn read(p: usize, size: usize) -> u64 {
        unsafe {
            match size {
                1 => (p as *const u8).read_volatile() as u64,
                2 => (p as *const u16).read_volatile() as u64,
                4 => (p as *const u32).read_volatile() as u64,
                _ => (p as *const u64).read_volatile(),
            }
        }
    }
    unsafe fn write(p: usize, size: usize, v: u64) {
        unsafe {
            match size {
                1 => (p as *mut u8).write_volatile(v as u8),
                2 => (p as *mut u16).write_volatile(v as u16),
                4 => (p as *mut u32).write_volatile(v as u32),
                _ => (p as *mut u64).write_volatile(v),
            }
        }
    }
}

static INIT_CALLS: AtomicU32 = AtomicU32::new(0);

guest_fn! {
    fn test_init_cb(io: *mut u64, param: u64, ctx: *mut u64) -> i32 {
        assert!(!io.is_null());
        INIT_CALLS.fetch_add(1, SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        unsafe { ctx.write(param) };
        1
    }
}

guest_fn! {
    fn test_init_fail(_io: *mut u64, _param: u64, _ctx: *mut u64) -> i32 { 0 }
}

#[test]
fn init_once() {
    setup();
    let io = block(8);
    let results = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ts: Vec<_> = (0..6)
        .map(|_| {
            let results = results.clone();
            spawn(move || {
                let mut ctx = 0u64;
                let ok = unsafe {
                    InitOnceExecuteOnce(
                        io as *mut u64,
                        test_init_cb as *const () as usize,
                        0x1230,
                        &mut ctx,
                    )
                };
                results.lock().unwrap().push((ok, ctx));
            })
        })
        .collect();
    ts.into_iter().for_each(|t| t.join().unwrap());
    assert_eq!(INIT_CALLS.load(SeqCst), 1);
    assert!(results.lock().unwrap().iter().all(|&r| r == (1, 0x1230)));
    unsafe {
        // Failing callback leaves it uninitialised so a later call retries.
        let io2 = block(8) as *mut u64;
        assert_eq!(
            InitOnceExecuteOnce(
                io2,
                test_init_fail as *const () as usize,
                0,
                std::ptr::null_mut()
            ),
            0
        );
        assert_eq!(io2.read(), 0);
        // Begin / Complete.
        let mut pending = 0;
        let mut ctx = 0u64;
        assert_eq!(InitOnceBeginInitialize(io2, 1, &mut pending, &mut ctx), 0); // check-only, not done
        assert_eq!(InitOnceBeginInitialize(io2, 0, &mut pending, &mut ctx), 1);
        assert_eq!(pending, 1);
        assert_eq!(InitOnceComplete(io2, 0, 0x40), 1);
        assert_eq!(InitOnceBeginInitialize(io2, 0, &mut pending, &mut ctx), 1);
        assert_eq!((pending, ctx), (0, 0x40));
        assert_eq!(InitOnceComplete(io2, 0, 0x40), 0);
    }
}

#[test]
fn slist_concurrent() {
    setup();
    let h = block(16);
    const PER: usize = 5000;
    const THREADS: usize = 4;
    let entries = block(16 * PER * THREADS);
    unsafe { InitializeSListHead(h as *mut u128) };
    let popped = Arc::new(AtomicUsize::new(0));
    let ts: Vec<_> = (0..THREADS)
        .map(|t| {
            let popped = popped.clone();
            spawn(move || unsafe {
                for i in 0..PER {
                    let e = (entries + 16 * (t * PER + i)) as *mut u64;
                    InterlockedPushEntrySList(h as *mut u128, e);
                    if i % 2 == 1 && InterlockedPopEntrySList(h as *mut u128) != 0 {
                        popped.fetch_add(1, SeqCst);
                    }
                }
            })
        })
        .collect();
    ts.into_iter().for_each(|t| t.join().unwrap());
    let left = THREADS * PER - popped.load(SeqCst);
    unsafe {
        assert_eq!(QueryDepthSList(h as *mut u128) as usize, left);
        let mut n = 0;
        let mut p = InterlockedFlushSList(h as *mut u128);
        while p != 0 {
            n += 1;
            p = (p as *const u64).read();
        }
        assert_eq!(n, left);
        assert_eq!(QueryDepthSList(h as *mut u128), 0);
        assert_eq!(InterlockedPopEntrySList(h as *mut u128), 0);
        let e = entries as *mut u64;
        assert_eq!(InterlockedPushEntrySList(h as *mut u128, e), 0);
        assert_eq!(
            InterlockedPushEntrySList(h as *mut u128, e.add(2)),
            e as u64
        );
        assert_eq!(InterlockedPopEntrySList(h as *mut u128), e.add(2) as u64);
    }
}

#[test]
fn sleep_and_etw() {
    setup();
    unsafe {
        let t = Instant::now();
        Sleep(25);
        assert!(t.elapsed() >= Duration::from_millis(25));
        Sleep(0);
        assert_eq!(SleepEx(1, 1), 0);
        let guid = [0u8; 16];
        let mut h = 0u64;
        assert_eq!(EventRegister(guid.as_ptr(), 0, 0, &mut h), 0);
        assert_ne!(h, 0);
        assert_eq!(
            EventWriteTransfer(
                h,
                guid.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null()
            ),
            0
        );
        assert_eq!(EventUnregister(h), 0);
    }
}
