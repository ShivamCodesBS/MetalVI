//! Futex-style primitives on top of macOS `os_sync_wait_on_address` (libSystem, macOS 14.4+).
//! Verified under Rosetta by the `futex_*` tests in this module.
//!
//! Every waiter here tolerates spurious wake-ups, so a wait returning early is always safe.

use std::sync::atomic::{AtomicU32, AtomicU64};
use std::time::{Duration, Instant};

const OS_CLOCK_MACH_ABSOLUTE_TIME: u32 = 32;

unsafe extern "C" {
    fn os_sync_wait_on_address(
        addr: *mut libc::c_void,
        value: u64,
        size: usize,
        flags: u32,
    ) -> libc::c_int;
    fn os_sync_wait_on_address_with_timeout(
        addr: *mut libc::c_void,
        value: u64,
        size: usize,
        flags: u32,
        clockid: u32,
        timeout_ns: u64,
    ) -> libc::c_int;
    fn os_sync_wake_by_address_any(addr: *mut libc::c_void, size: usize, flags: u32)
    -> libc::c_int;
    fn os_sync_wake_by_address_all(addr: *mut libc::c_void, size: usize, flags: u32)
    -> libc::c_int;
}

/// Result of a single futex wait.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Wait {
    /// Woken, value already differed, or spurious: the caller re-checks its condition.
    Woken,
    /// The deadline passed.
    TimedOut,
}

/// A deadline derived from a Win32 millisecond timeout (`None` = INFINITE).
pub fn deadline_ms(ms: u32) -> Option<Instant> {
    (ms != u32::MAX).then(|| Instant::now() + Duration::from_millis(ms as u64))
}

unsafe fn wait_raw(
    addr: *mut libc::c_void,
    value: u64,
    size: usize,
    deadline: Option<Instant>,
) -> Wait {
    if (addr as usize) % size != 0 {
        // Misaligned guest object: the kernel refuses it, so poll instead.
        if let Some(d) = deadline {
            if Instant::now() >= d {
                return Wait::TimedOut;
            }
        }
        std::thread::sleep(Duration::from_micros(50));
        return Wait::Woken;
    }
    let ret = match deadline {
        None => unsafe { os_sync_wait_on_address(addr, value, size, 0) },
        Some(d) => {
            let now = Instant::now();
            if now >= d {
                return Wait::TimedOut;
            }
            let ns = (d - now).as_nanos().clamp(1, u64::MAX as u128) as u64;
            unsafe {
                os_sync_wait_on_address_with_timeout(
                    addr,
                    value,
                    size,
                    0,
                    OS_CLOCK_MACH_ABSOLUTE_TIME,
                    ns,
                )
            }
        }
    };
    if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ETIMEDOUT) {
        return Wait::TimedOut;
    }
    if let Some(d) = deadline {
        if Instant::now() >= d {
            return Wait::TimedOut;
        }
    }
    Wait::Woken
}

/// Block while `*a == value` (or until woken / deadline).
pub fn wait32(a: &AtomicU32, value: u32, deadline: Option<Instant>) -> Wait {
    unsafe { wait_raw(a.as_ptr() as *mut _, value as u64, 4, deadline) }
}

pub fn wait64(a: &AtomicU64, value: u64, deadline: Option<Instant>) -> Wait {
    unsafe { wait_raw(a.as_ptr() as *mut _, value, 8, deadline) }
}

unsafe fn wake_raw(addr: *mut libc::c_void, size: usize, all: bool) {
    if (addr as usize) % size != 0 {
        return; // waiters on a misaligned address poll
    }
    unsafe {
        if all {
            os_sync_wake_by_address_all(addr, size, 0);
        } else {
            os_sync_wake_by_address_any(addr, size, 0);
        }
    }
}

pub fn wake32(a: &AtomicU32, all: bool) {
    unsafe { wake_raw(a.as_ptr() as *mut _, 4, all) }
}

pub fn wake64(a: &AtomicU64, all: bool) {
    unsafe { wake_raw(a.as_ptr() as *mut _, 8, all) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    #[test]
    fn futex_timeout_under_rosetta() {
        let a = AtomicU32::new(7);
        let t = Instant::now();
        let r = wait32(&a, 7, Some(Instant::now() + Duration::from_millis(30)));
        assert_eq!(r, Wait::TimedOut);
        assert!(
            t.elapsed() >= Duration::from_millis(29),
            "{:?}",
            t.elapsed()
        );
        // Value mismatch returns immediately.
        let t = Instant::now();
        assert_eq!(
            wait32(&a, 8, Some(Instant::now() + Duration::from_secs(5))),
            Wait::Woken
        );
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn futex_wake_under_rosetta() {
        let a = Arc::new(AtomicU64::new(0));
        let b = a.clone();
        let h = std::thread::spawn(move || {
            while b.load(Ordering::SeqCst) == 0 {
                wait64(&b, 0, None);
            }
        });
        std::thread::sleep(Duration::from_millis(30));
        a.store(1, Ordering::SeqCst);
        wake64(&a, true);
        h.join().unwrap();
    }
}
