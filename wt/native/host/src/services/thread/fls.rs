//! Fiber-local storage. There are no fibers yet, so FLS is per thread.
//!
//! Slot allocation state is lock-free to read (FlsGetValue is hot: the CRT calls it on
//! every errno / per-thread-data access). Each thread's values live in a small
//! mutex-protected vector that is also registered globally so FlsFree can run the
//! slot's callback for every thread's value.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::{ERROR_INVALID_PARAMETER, ERROR_NO_MORE_ITEMS};
use crate::registry::Registry;
use crate::{cpu, teb};

/// FLS_MAXIMUM_AVAILABLE on Windows 10.
const FLS_MAX: usize = 4080;
const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

static USED: [AtomicU8; FLS_MAX] = [const { AtomicU8::new(0) }; FLS_MAX];
static CALLBACK: [AtomicU64; FLS_MAX] = [const { AtomicU64::new(0) }; FLS_MAX];
/// Serialises allocation/free and the per-thread registry.
static REGISTRY: Mutex<Option<HashMap<u64, Arc<Mutex<Vec<u64>>>>>> = Mutex::new(None);
static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

struct ThreadSlots {
    key: u64,
    values: Arc<Mutex<Vec<u64>>>,
}

impl Drop for ThreadSlots {
    fn drop(&mut self) {
        if let Ok(mut r) = REGISTRY.lock()
            && let Some(m) = r.as_mut()
        {
            m.remove(&self.key);
        }
    }
}

thread_local! {
    static MINE: RefCell<Option<ThreadSlots>> = const { RefCell::new(None) };
}

fn my_values() -> Option<Arc<Mutex<Vec<u64>>>> {
    MINE.try_with(|m| {
        let mut m = m.borrow_mut();
        if m.is_none() {
            let key = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
            let values = Arc::new(Mutex::new(Vec::new()));
            REGISTRY
                .lock()
                .unwrap()
                .get_or_insert_with(HashMap::new)
                .insert(key, values.clone());
            *m = Some(ThreadSlots { key, values });
        }
        m.as_ref().unwrap().values.clone()
    })
    .ok()
}

fn valid(index: u32) -> bool {
    (index as usize) < FLS_MAX && USED[index as usize].load(Ordering::Acquire) != 0
}

guest_fn! {
    fn FlsAlloc(callback: u64) -> u32 {
        let _g = REGISTRY.lock().unwrap();
        // Index 0 is reserved, as on Windows.
        for i in 1..FLS_MAX {
            if USED[i].load(Ordering::Relaxed) == 0 {
                CALLBACK[i].store(callback, Ordering::Relaxed);
                USED[i].store(1, Ordering::Release);
                return i as u32;
            }
        }
        teb::set_last_error(ERROR_NO_MORE_ITEMS);
        FLS_OUT_OF_INDEXES
    }
}

guest_fn! {
    /// Frees the slot and runs its callback for every thread's non-NULL value.
    fn FlsFree(index: u32) -> i32 {
        let (cb, values) = {
            let r = REGISTRY.lock().unwrap();
            if !valid(index) {
                teb::set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let i = index as usize;
            let mut values = Vec::new();
            if let Some(m) = r.as_ref() {
                for slots in m.values() {
                    let mut s = slots.lock().unwrap();
                    if let Some(v) = s.get_mut(i)
                        && *v != 0
                    {
                        values.push(std::mem::take(v));
                    }
                }
            }
            USED[i].store(0, Ordering::Release);
            (CALLBACK[i].swap(0, Ordering::Relaxed), values)
        };
        if cb != 0 {
            for v in values {
                unsafe { cpu::call1(cb as usize, v) };
            }
        }
        1
    }
}

guest_fn! {
    fn FlsGetValue(index: u32) -> u64 {
        if !valid(index) {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match my_values() {
            Some(v) => v.lock().unwrap().get(index as usize).copied().unwrap_or(0),
            None => 0,
        }
    }
}

guest_fn! {
    fn FlsSetValue(index: u32, value: u64) -> i32 {
        if !valid(index) {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(v) = my_values() else {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let mut v = v.lock().unwrap();
        let i = index as usize;
        if v.len() <= i {
            v.resize(i + 1, 0);
        }
        v[i] = value;
        1
    }
}

/// Run the callbacks for the calling thread's non-NULL values (thread exit).
/// One slot at a time without holding locks, since callbacks may use FLS themselves.
pub fn run_thread_exit_callbacks() {
    let Some(values) = my_values() else { return };
    let n = values.lock().unwrap().len();
    for i in 0..n {
        let (cb, v) = {
            let _g = REGISTRY.lock().unwrap();
            let mut s = values.lock().unwrap();
            let v = s.get_mut(i).map(std::mem::take).unwrap_or(0);
            (
                if valid(i as u32) {
                    CALLBACK[i].load(Ordering::Relaxed)
                } else {
                    0
                },
                v,
            )
        };
        if v != 0 && cb != 0 {
            unsafe { cpu::call1(cb as usize, v) };
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, FlsAlloc, FlsFree, FlsGetValue, FlsSetValue);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles;
    use crate::services::thread::CreateThread;
    use std::sync::atomic::AtomicU32;

    static FREED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static IDX: AtomicU32 = AtomicU32::new(0);

    extern "win64" fn record(v: u64) {
        FREED.lock().unwrap().push(v);
    }

    extern "win64" fn set_and_return(p: u64) -> u64 {
        unsafe { FlsSetValue(IDX.load(Ordering::SeqCst), p) };
        0
    }

    #[test]
    fn fls_basic_and_invalid() {
        unsafe { teb::setup_thread() };
        let i = unsafe { FlsAlloc(0) };
        assert_ne!(i, FLS_OUT_OF_INDEXES);
        assert_ne!(i, 0);
        assert_eq!(unsafe { FlsGetValue(i) }, 0);
        assert_eq!(unsafe { FlsSetValue(i, 0x1234) }, 1);
        assert_eq!(unsafe { FlsGetValue(i) }, 0x1234);
        // Values are per thread.
        let other = std::thread::spawn(move || unsafe { FlsGetValue(i) })
            .join()
            .unwrap();
        assert_eq!(other, 0);
        assert_eq!(unsafe { FlsFree(i) }, 1);
        teb::set_last_error(0);
        assert_eq!(unsafe { FlsGetValue(i) }, 0);
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(unsafe { FlsSetValue(i, 1) }, 0);
        assert_eq!(unsafe { FlsFree(i) }, 0);
        assert_eq!(unsafe { FlsGetValue(FLS_MAX as u32 + 5) }, 0);
        assert_eq!(unsafe { FlsFree(0) }, 0);
    }

    #[test]
    fn fls_callbacks_at_exit_and_free() {
        unsafe { teb::setup_thread() };
        let i = unsafe { FlsAlloc(record as *const () as u64) };
        IDX.store(i, Ordering::SeqCst);
        let h = unsafe {
            CreateThread(
                0,
                0,
                set_and_return as *const () as u64,
                0xABC0,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(
            handles::wait(&[handles::get(h).unwrap()], false, 5000),
            handles::WAIT_OBJECT_0
        );
        assert!(FREED.lock().unwrap().contains(&0xABC0));
        // A NULL value gets no callback.
        let h2 = unsafe {
            CreateThread(
                0,
                0,
                set_and_return as *const () as u64,
                0,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(
            handles::wait(&[handles::get(h2).unwrap()], false, 5000),
            handles::WAIT_OBJECT_0
        );
        assert_eq!(FREED.lock().unwrap().len(), 1);
        // FlsFree runs the callback for live values.
        unsafe { FlsSetValue(i, 0xF00D) };
        assert_eq!(unsafe { FlsFree(i) }, 1);
        assert!(FREED.lock().unwrap().contains(&0xF00D));
        unsafe { handles::CloseHandle(h) };
        unsafe { handles::CloseHandle(h2) };
    }
}
