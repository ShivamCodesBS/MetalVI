//! User-mode locks that live entirely in guest memory: CRITICAL_SECTION, SRWLOCK,
//! CONDITION_VARIABLE, INIT_ONCE, and WaitOnAddress / WakeByAddress*.
//!
//! No side tables: every lock's whole state is inside the guest object, so objects that are
//! freed without a Delete call (or never initialised beyond zero) neither leak nor go stale.

use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering::*};

use super::futex::{self, Wait, deadline_ms};
use crate::registry::Registry;
use crate::{cpu, teb};

pub const ERROR_TIMEOUT: u32 = 1460;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_GEN_FAILURE: u32 = 31;

/// Reinterpret guest memory at `p + off` as an atomic.
#[inline]
unsafe fn at<'a, T>(p: *mut u8, off: usize) -> &'a T {
    unsafe { &*(p.add(off) as *const T) }
}

/// Owner identity for recursive locks: the guest thread id (what Windows stores in
/// `CRITICAL_SECTION.OwningThread`), or a host fallback for threads without a TEB.
#[inline]
fn owner_id() -> u64 {
    match teb::current_thread_id() {
        0 => unsafe { libc::pthread_self() as u64 },
        t => t as u64,
    }
}

// ---------------------------------------------------------------------------------------------
// CRITICAL_SECTION (40 bytes, Windows x64 layout)
//   +0  DebugInfo      *     (-1 = no debug info, as Windows 8+ does)
//   +8  LockCount      i32   (-1 free, -2 held; informational, like Windows)
//   +12 RecursionCount i32
//   +16 OwningThread   u64   (guest thread id of the owner, 0 = free)
//   +24 LockSemaphore  u64   (low dword used as futex word: 0 free, 1 held, 2 held+waiters)
//   +32 SpinCount      u64   (low 24 bits spin count; high bits are init flags)
// ---------------------------------------------------------------------------------------------

const CS_LOCK_COUNT: usize = 8;
const CS_RECURSION: usize = 12;
const CS_OWNER: usize = 16;
const CS_FUTEX: usize = 24;
const CS_SPIN: usize = 32;
const MAX_SPIN: u64 = 4000;
const DEFAULT_SPIN: u64 = 256;

unsafe fn cs_init(cs: *mut u8, spin: u32) {
    unsafe {
        (cs as *mut u64).write_unaligned(u64::MAX);
        at::<AtomicI32>(cs, CS_LOCK_COUNT).store(-1, Relaxed);
        at::<AtomicI32>(cs, CS_RECURSION).store(0, Relaxed);
        at::<AtomicU64>(cs, CS_OWNER).store(0, Relaxed);
        at::<AtomicU64>(cs, CS_FUTEX).store(0, Relaxed);
        at::<AtomicU64>(cs, CS_SPIN).store(spin as u64, Release);
    }
}

/// Lock the futex word (no recursion handling).
unsafe fn cs_lock_word(cs: *mut u8) {
    let f: &AtomicU32 = unsafe { at(cs, CS_FUTEX) };
    if f.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
        return;
    }
    let spin = match unsafe { at::<AtomicU64>(cs, CS_SPIN) }.load(Relaxed) & 0x00FF_FFFF {
        0 => DEFAULT_SPIN,
        n => n.min(MAX_SPIN),
    };
    for _ in 0..spin {
        if f.load(Relaxed) == 0 && f.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
            return;
        }
        std::hint::spin_loop();
    }
    while f.swap(2, Acquire) != 0 {
        futex::wait32(f, 2, None);
    }
}

unsafe fn cs_set_owner(cs: *mut u8, me: u64, recursion: i32) {
    unsafe {
        at::<AtomicU64>(cs, CS_OWNER).store(me, Relaxed);
        at::<AtomicI32>(cs, CS_RECURSION).store(recursion, Relaxed);
        at::<AtomicI32>(cs, CS_LOCK_COUNT).store(-2, Relaxed);
    }
}

/// Release the futex word entirely (caller has cleared ownership).
unsafe fn cs_unlock_word(cs: *mut u8) {
    unsafe {
        at::<AtomicU64>(cs, CS_OWNER).store(0, Relaxed);
        at::<AtomicI32>(cs, CS_RECURSION).store(0, Relaxed);
        at::<AtomicI32>(cs, CS_LOCK_COUNT).store(-1, Relaxed);
        let f: &AtomicU32 = at(cs, CS_FUTEX);
        if f.swap(0, Release) == 2 {
            futex::wake32(f, false);
        }
    }
}

pub(super) unsafe fn cs_enter(cs: *mut u8) {
    let me = owner_id();
    unsafe {
        let rec: &AtomicI32 = at(cs, CS_RECURSION);
        if at::<AtomicU64>(cs, CS_OWNER).load(Relaxed) == me {
            rec.store(rec.load(Relaxed).wrapping_add(1), Relaxed);
            return;
        }
        cs_lock_word(cs);
        cs_set_owner(cs, me, 1);
    }
}

pub(super) unsafe fn cs_leave(cs: *mut u8) {
    let me = owner_id();
    unsafe {
        if at::<AtomicU64>(cs, CS_OWNER).load(Relaxed) != me {
            return; // not the owner: Windows corrupts the section here; we ignore it instead
        }
        let rec: &AtomicI32 = at(cs, CS_RECURSION);
        let r = rec.load(Relaxed) - 1;
        if r > 0 {
            rec.store(r, Relaxed);
            return;
        }
        cs_unlock_word(cs);
    }
}

guest_fn! { fn InitializeCriticalSection(cs: *mut u8) { if !cs.is_null() { unsafe { cs_init(cs, 0) } } } }

guest_fn! {
    fn InitializeCriticalSectionAndSpinCount(cs: *mut u8, spin: u32) -> i32 {
        if cs.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        unsafe { cs_init(cs, spin) };
        1
    }
}

guest_fn! {
    fn InitializeCriticalSectionEx(cs: *mut u8, spin: u32, flags: u32) -> i32 {
        if cs.is_null() || spin & 0xFF00_0000 != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        unsafe { cs_init(cs, spin | (flags & 0xFF00_0000)) };
        1
    }
}

guest_fn! {
    fn SetCriticalSectionSpinCount(cs: *mut u8, spin: u32) -> u32 {
        if cs.is_null() {
            return 0;
        }
        let s: &AtomicU64 = unsafe { at(cs, CS_SPIN) };
        let old = s.load(Relaxed);
        s.store((old & !0x00FF_FFFF) | (spin as u64 & 0x00FF_FFFF), Relaxed);
        (old & 0x00FF_FFFF) as u32
    }
}

guest_fn! { fn EnterCriticalSection(cs: *mut u8) { if !cs.is_null() { unsafe { cs_enter(cs) } } } }
guest_fn! { fn LeaveCriticalSection(cs: *mut u8) { if !cs.is_null() { unsafe { cs_leave(cs) } } } }

guest_fn! {
    fn TryEnterCriticalSection(cs: *mut u8) -> i32 {
        if cs.is_null() {
            return 0;
        }
        let me = owner_id();
        unsafe {
            let rec: &AtomicI32 = at(cs, CS_RECURSION);
            if at::<AtomicU64>(cs, CS_OWNER).load(Relaxed) == me {
                rec.store(rec.load(Relaxed).wrapping_add(1), Relaxed);
                return 1;
            }
            if at::<AtomicU32>(cs, CS_FUTEX).compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
                cs_set_owner(cs, me, 1);
                return 1;
            }
        }
        0
    }
}

guest_fn! {
    fn DeleteCriticalSection(cs: *mut u8) {
        // Nothing is allocated per section; just return it to a clean state.
        if !cs.is_null() {
            unsafe {
                at::<AtomicU64>(cs, CS_OWNER).store(0, Relaxed);
                at::<AtomicI32>(cs, CS_RECURSION).store(0, Relaxed);
                at::<AtomicI32>(cs, CS_LOCK_COUNT).store(-1, Relaxed);
                at::<AtomicU64>(cs, CS_FUTEX).store(0, Release);
                (cs as *mut u64).write_unaligned(0);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// SRWLOCK: one 64-bit word, zero = unlocked.
//   bit 0 writer holds it, bit 1 someone is waiting, bits 2.. reader count.
// Readers may enter whenever no writer holds the lock (reader preference).
// ---------------------------------------------------------------------------------------------

const SRW_WRITER: u64 = 1;
const SRW_WAITERS: u64 = 2;
const SRW_READER: u64 = 4;

pub(super) fn srw_try_exclusive(l: &AtomicU64) -> bool {
    let s = l.load(Relaxed);
    s & !SRW_WAITERS == 0
        && l.compare_exchange(s, s | SRW_WRITER, Acquire, Relaxed)
            .is_ok()
}

pub(super) fn srw_exclusive(l: &AtomicU64) {
    let mut spins = 0;
    loop {
        let s = l.load(Relaxed);
        if s & !SRW_WAITERS == 0 {
            if l.compare_exchange_weak(s, s | SRW_WRITER, Acquire, Relaxed)
                .is_ok()
            {
                return;
            }
            continue;
        }
        if spins < 100 {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        if s & SRW_WAITERS != 0
            || l.compare_exchange_weak(s, s | SRW_WAITERS, Relaxed, Relaxed)
                .is_ok()
        {
            futex::wait64(l, s | SRW_WAITERS, None);
        }
    }
}

pub(super) fn srw_release_exclusive(l: &AtomicU64) {
    // While a writer holds the lock there are no readers, so the word is WRITER [| WAITERS].
    if l.swap(0, Release) & SRW_WAITERS != 0 {
        futex::wake64(l, true);
    }
}

pub(super) fn srw_try_shared(l: &AtomicU64) -> bool {
    let mut s = l.load(Relaxed);
    while s & SRW_WRITER == 0 {
        match l.compare_exchange_weak(s, s + SRW_READER, Acquire, Relaxed) {
            Ok(_) => return true,
            Err(v) => s = v,
        }
    }
    false
}

pub(super) fn srw_shared(l: &AtomicU64) {
    let mut spins = 0;
    loop {
        if srw_try_shared(l) {
            return;
        }
        let s = l.load(Relaxed);
        if s & SRW_WRITER == 0 {
            continue;
        }
        if spins < 100 {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        if s & SRW_WAITERS != 0
            || l.compare_exchange_weak(s, s | SRW_WAITERS, Relaxed, Relaxed)
                .is_ok()
        {
            futex::wait64(l, s | SRW_WAITERS, None);
        }
    }
}

pub(super) fn srw_release_shared(l: &AtomicU64) {
    let mut s = l.load(Relaxed);
    loop {
        if s < SRW_READER {
            return; // not held shared: ignore rather than corrupt
        }
        let mut n = s - SRW_READER;
        let last_with_waiters = n < SRW_READER && n & SRW_WAITERS != 0;
        if last_with_waiters {
            n &= !SRW_WAITERS;
        }
        match l.compare_exchange_weak(s, n, Release, Relaxed) {
            Ok(_) => {
                if last_with_waiters {
                    futex::wake64(l, true);
                }
                return;
            }
            Err(v) => s = v,
        }
    }
}

#[inline]
unsafe fn word<'a>(p: *mut u64) -> &'a AtomicU64 {
    unsafe { &*(p as *const AtomicU64) }
}

guest_fn! { fn InitializeSRWLock(l: *mut u64) { if !l.is_null() { unsafe { word(l) }.store(0, Release) } } }
guest_fn! { fn AcquireSRWLockExclusive(l: *mut u64) { srw_exclusive(unsafe { word(l) }) } }
guest_fn! { fn ReleaseSRWLockExclusive(l: *mut u64) { srw_release_exclusive(unsafe { word(l) }) } }
guest_fn! { fn AcquireSRWLockShared(l: *mut u64) { srw_shared(unsafe { word(l) }) } }
guest_fn! { fn ReleaseSRWLockShared(l: *mut u64) { srw_release_shared(unsafe { word(l) }) } }
guest_fn! { fn TryAcquireSRWLockExclusive(l: *mut u64) -> u8 { srw_try_exclusive(unsafe { word(l) }) as u8 } }
guest_fn! { fn TryAcquireSRWLockShared(l: *mut u64) -> u8 { srw_try_shared(unsafe { word(l) }) as u8 } }

// ---------------------------------------------------------------------------------------------
// CONDITION_VARIABLE: one 64-bit word = (sequence << 1) | has_waiters.
// A sleeper snapshots the word after setting has_waiters, drops the lock, and futex-waits on
// that snapshot; any wake bumps the sequence, so a wake between unlock and wait is never lost.
// ---------------------------------------------------------------------------------------------

const CV_WAITERS: u64 = 1;
const CV_SEQ: u64 = 2;
const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 1;

fn cv_prepare(cv: &AtomicU64) -> u64 {
    cv.fetch_or(CV_WAITERS, SeqCst) | CV_WAITERS
}

fn cv_wake(cv: &AtomicU64, all: bool) {
    if all {
        let mut old = cv.load(Relaxed);
        while let Err(v) =
            cv.compare_exchange_weak(old, old.wrapping_add(CV_SEQ) & !CV_WAITERS, SeqCst, Relaxed)
        {
            old = v;
        }
        if old & CV_WAITERS != 0 {
            futex::wake64(cv, true);
        }
    } else {
        let old = cv.fetch_add(CV_SEQ, SeqCst);
        if old & CV_WAITERS != 0 {
            futex::wake64(cv, false);
        }
    }
}

guest_fn! { fn InitializeConditionVariable(cv: *mut u64) { if !cv.is_null() { unsafe { word(cv) }.store(0, Release) } } }
guest_fn! { fn WakeConditionVariable(cv: *mut u64) { cv_wake(unsafe { word(cv) }, false) } }
guest_fn! { fn WakeAllConditionVariable(cv: *mut u64) { cv_wake(unsafe { word(cv) }, true) } }

guest_fn! {
    fn SleepConditionVariableCS(cv: *mut u64, cs: *mut u8, ms: u32) -> i32 {
        let cv = unsafe { word(cv) };
        let me = owner_id();
        let deadline = deadline_ms(ms);
        let snap = cv_prepare(cv);
        // Release the section completely (saving the recursion depth) and restore it afterwards.
        let depth = unsafe {
            if at::<AtomicU64>(cs, CS_OWNER).load(Relaxed) != me {
                teb::set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let d = at::<AtomicI32>(cs, CS_RECURSION).load(Relaxed).max(1);
            cs_unlock_word(cs);
            d
        };
        let r = futex::wait64(cv, snap, deadline);
        unsafe {
            cs_lock_word(cs);
            cs_set_owner(cs, me, depth);
        }
        if r == Wait::TimedOut {
            teb::set_last_error(ERROR_TIMEOUT);
            return 0;
        }
        1
    }
}

guest_fn! {
    fn SleepConditionVariableSRW(cv: *mut u64, l: *mut u64, ms: u32, flags: u32) -> i32 {
        let cv = unsafe { word(cv) };
        let l = unsafe { word(l) };
        let shared = flags & CONDITION_VARIABLE_LOCKMODE_SHARED != 0;
        let deadline = deadline_ms(ms);
        let snap = cv_prepare(cv);
        if shared { srw_release_shared(l) } else { srw_release_exclusive(l) }
        let r = futex::wait64(cv, snap, deadline);
        if shared { srw_shared(l) } else { srw_exclusive(l) }
        if r == Wait::TimedOut {
            teb::set_last_error(ERROR_TIMEOUT);
            return 0;
        }
        1
    }
}

// ---------------------------------------------------------------------------------------------
// INIT_ONCE: one 64-bit word. 0 = not started, 1 = in progress (synchronous),
// (context | 2) = done. Context values must have their low two bits clear
// (INIT_ONCE_CTX_RESERVED_BITS), exactly as on Windows.
// ---------------------------------------------------------------------------------------------

const IO_BUSY: u64 = 1;
const IO_DONE: u64 = 2;
const INIT_ONCE_CHECK_ONLY: u32 = 1;
const INIT_ONCE_ASYNC: u32 = 2;
const INIT_ONCE_INIT_FAILED: u32 = 4;

guest_fn! { fn InitOnceInitialize(io: *mut u64) { if !io.is_null() { unsafe { word(io) }.store(0, Release) } } }

/// Ok(Some(ctx)) = already done; Ok(None) = caller now owns initialisation; Err = failure code.
fn init_once_begin(io: &AtomicU64, check_only: bool) -> Result<Option<u64>, u32> {
    loop {
        let s = io.load(Acquire);
        if s & IO_DONE != 0 {
            return Ok(Some(s & !3));
        }
        if check_only {
            return Err(ERROR_GEN_FAILURE);
        }
        if s == 0 {
            if io.compare_exchange(0, IO_BUSY, Acquire, Acquire).is_ok() {
                return Ok(None);
            }
            continue;
        }
        futex::wait64(io, s, None);
    }
}

fn init_once_complete(io: &AtomicU64, failed: bool, ctx: u64) -> Result<(), u32> {
    if !failed && ctx & 3 != 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let new = if failed { 0 } else { ctx | IO_DONE };
    io.compare_exchange(IO_BUSY, new, Release, Relaxed)
        .map_err(|_| ERROR_GEN_FAILURE)?;
    futex::wake64(io, true);
    Ok(())
}

guest_fn! {
    fn InitOnceBeginInitialize(io: *mut u64, flags: u32, pending: *mut i32, ctx: *mut u64) -> i32 {
        if io.is_null() || flags & !(INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC) != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if flags & INIT_ONCE_ASYNC != 0 {
            eprintln!("[xhost] STUB InitOnceBeginInitialize: INIT_ONCE_ASYNC not supported");
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match init_once_begin(unsafe { word(io) }, flags & INIT_ONCE_CHECK_ONLY != 0) {
            Ok(done) => {
                unsafe {
                    if !pending.is_null() {
                        pending.write_unaligned(done.is_none() as i32);
                    }
                    if let (Some(c), false) = (done, ctx.is_null()) {
                        ctx.write_unaligned(c);
                    }
                }
                1
            }
            Err(e) => {
                teb::set_last_error(e);
                0
            }
        }
    }
}

guest_fn! {
    fn InitOnceComplete(io: *mut u64, flags: u32, ctx: u64) -> i32 {
        if io.is_null() || flags & !(INIT_ONCE_ASYNC | INIT_ONCE_INIT_FAILED) != 0 || flags & INIT_ONCE_ASYNC != 0 {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match init_once_complete(unsafe { word(io) }, flags & INIT_ONCE_INIT_FAILED != 0, ctx) {
            Ok(()) => 1,
            Err(e) => {
                teb::set_last_error(e);
                0
            }
        }
    }
}

guest_fn! {
    /// `InitFn` is `BOOL CALLBACK(PINIT_ONCE, PVOID Parameter, PVOID *Context)`.
    fn InitOnceExecuteOnce(io: *mut u64, init_fn: usize, param: u64, ctx: *mut u64) -> i32 {
        if io.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let w = unsafe { word(io) };
        match init_once_begin(w, false) {
            Ok(Some(c)) => {
                if !ctx.is_null() {
                    unsafe { ctx.write_unaligned(c) };
                }
                1
            }
            Ok(None) => {
                let mut out: u64 = 0;
                let ok = init_fn != 0 && unsafe { cpu::call3(init_fn, io as u64, param, &raw mut out as u64) } as u32 != 0;
                if !ok {
                    let _ = init_once_complete(w, true, 0);
                    return 0;
                }
                if init_once_complete(w, false, out).is_err() {
                    // Callback returned a context with reserved bits set: fail like Windows.
                    let _ = init_once_complete(w, true, 0);
                    teb::set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                if !ctx.is_null() {
                    unsafe { ctx.write_unaligned(out) };
                }
                1
            }
            Err(e) => {
                teb::set_last_error(e);
                0
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// WaitOnAddress / WakeByAddress*: hashed parking lot of sequence counters. A wake bumps the
// bucket's sequence and wakes everyone parked on that bucket; waiters on other addresses that
// hash to the same bucket see a spurious wake-up, which WaitOnAddress permits.
// ---------------------------------------------------------------------------------------------

#[repr(align(64))]
struct Bucket {
    seq: AtomicU32,
    waiters: AtomicU32,
}

const BUCKETS: usize = 256;
static LOT: [Bucket; BUCKETS] = [const {
    Bucket {
        seq: AtomicU32::new(0),
        waiters: AtomicU32::new(0),
    }
}; BUCKETS];

fn bucket(addr: usize) -> &'static Bucket {
    let h = (addr as u64 >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    &LOT[(h >> 56) as usize % BUCKETS]
}

unsafe fn read_sized(p: *const u8, size: usize) -> u64 {
    unsafe {
        match size {
            1 => std::ptr::read_volatile(p) as u64,
            2 => std::ptr::read_volatile(p as *const u16) as u64,
            4 => std::ptr::read_volatile(p as *const u32) as u64,
            _ => std::ptr::read_volatile(p as *const u64),
        }
    }
}

guest_fn! {
    fn WaitOnAddress(addr: *const u8, cmp: *const u8, size: usize, ms: u32) -> i32 {
        if addr.is_null() || cmp.is_null() || !matches!(size, 1 | 2 | 4 | 8) {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let deadline = deadline_ms(ms);
        let b = bucket(addr as usize);
        b.waiters.fetch_add(1, SeqCst);
        let seq = b.seq.load(SeqCst);
        let r = if unsafe { read_sized(addr, size) != read_sized(cmp, size) } {
            Wait::Woken
        } else {
            futex::wait32(&b.seq, seq, deadline)
        };
        b.waiters.fetch_sub(1, SeqCst);
        if r == Wait::TimedOut {
            teb::set_last_error(ERROR_TIMEOUT);
            return 0;
        }
        1
    }
}

fn wake_address(addr: usize) {
    let b = bucket(addr);
    b.seq.fetch_add(1, SeqCst);
    if b.waiters.load(SeqCst) != 0 {
        futex::wake32(&b.seq, true);
    }
}

guest_fn! { fn WakeByAddressSingle(addr: *const u8) { wake_address(addr as usize) } }
guest_fn! { fn WakeByAddressAll(addr: *const u8) { wake_address(addr as usize) } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        InitializeCriticalSection,
        InitializeCriticalSectionAndSpinCount,
        InitializeCriticalSectionEx,
        SetCriticalSectionSpinCount,
        EnterCriticalSection,
        LeaveCriticalSection,
        TryEnterCriticalSection,
        DeleteCriticalSection,
        InitializeSRWLock,
        AcquireSRWLockExclusive,
        ReleaseSRWLockExclusive,
        AcquireSRWLockShared,
        ReleaseSRWLockShared,
        TryAcquireSRWLockExclusive,
        TryAcquireSRWLockShared,
        InitializeConditionVariable,
        WakeConditionVariable,
        WakeAllConditionVariable,
        SleepConditionVariableCS,
        SleepConditionVariableSRW,
        InitOnceInitialize,
        InitOnceBeginInitialize,
        InitOnceComplete,
        InitOnceExecuteOnce,
        WaitOnAddress,
        WakeByAddressSingle,
        WakeByAddressAll,
    );
}
