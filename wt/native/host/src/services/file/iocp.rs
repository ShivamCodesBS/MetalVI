//! I/O completion ports.
//!
//! The handle-table object is `Port`; its queue lives in a separate `PortInner` so that blocked
//! getters and associated files never hold a reference to the `Port` itself. Dropping the last
//! `Port` (closing its last handle) closes the queue and wakes every getter with
//! ERROR_ABANDONED_WAIT_0.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::{FileObj, err, fail, nt, nt_to_win32};
use crate::handles::{self, INFINITE, INVALID_HANDLE_VALUE, KObject};
use crate::registry::Registry;

#[derive(Clone, Copy, Debug)]
pub struct Packet {
    pub key: u64,
    pub overlapped: u64,
    pub bytes: u32,
    /// NTSTATUS of the operation (0 for posted packets).
    pub status: u32,
}

#[derive(Default)]
struct State {
    packets: VecDeque<Packet>,
    closed: bool,
}

#[derive(Default)]
pub struct PortInner {
    state: Mutex<State>,
    cv: Condvar,
}

impl PortInner {
    pub fn post(&self, p: Packet) {
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return;
        }
        s.packets.push_back(p);
        drop(s);
        self.cv.notify_one();
    }

    fn close(&self) {
        let mut s = self.state.lock().unwrap();
        s.closed = true;
        s.packets.clear();
        drop(s);
        self.cv.notify_all();
    }

    /// Up to `max` packets; Err(win32 error) on timeout or a closed port.
    fn dequeue(&self, max: usize, timeout_ms: u32) -> Result<Vec<Packet>, u32> {
        let deadline = (timeout_ms != INFINITE)
            .then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
        let mut s = self.state.lock().unwrap();
        loop {
            if s.closed {
                return Err(err::ABANDONED_WAIT_0);
            }
            if !s.packets.is_empty() {
                let n = max.min(s.packets.len());
                return Ok(s.packets.drain(..n).collect());
            }
            match deadline {
                None => s = self.cv.wait(s).unwrap(),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Err(err::WAIT_TIMEOUT);
                    }
                    s = self.cv.wait_timeout(s, d - now).unwrap().0;
                }
            }
        }
    }
}

pub struct Port {
    inner: Arc<PortInner>,
}

impl KObject for Port {
    fn type_name(&self) -> &'static str {
        "IoCompletionPort"
    }
    fn on_close(&self) {
        self.inner.close();
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        self.inner.close();
    }
}

fn port_inner(h: u64) -> Option<Arc<PortInner>> {
    // Clone the queue and drop the `Port` reference straight away (see module docs).
    handles::get_as::<Port>(h).map(|p| p.inner.clone())
}

guest_fn! {
    fn CreateIoCompletionPort(file: u64, existing: u64, key: u64, _threads: u32) -> u64 {
        if file == INVALID_HANDLE_VALUE {
            if existing != 0 {
                return fail(err::INVALID_PARAMETER, 0);
            }
            return handles::insert(Arc::new(Port { inner: Arc::default() }));
        }
        let Some(f) = handles::get_as::<FileObj>(file) else { return fail(err::INVALID_HANDLE, 0) };
        let (inner, h, created) = if existing == 0 {
            let inner: Arc<PortInner> = Arc::default();
            let h = handles::insert(Arc::new(Port { inner: inner.clone() }));
            (inner, h, true)
        } else {
            match port_inner(existing) {
                Some(i) => (i, existing, false),
                None => return fail(err::INVALID_PARAMETER, 0),
            }
        };
        let mut slot = f.port.lock().unwrap();
        if slot.is_some() {
            drop(slot);
            if created {
                handles::close(h);
            }
            return fail(err::INVALID_PARAMETER, 0);
        }
        *slot = Some((inner, key));
        h
    }
}

guest_fn! {
    fn PostQueuedCompletionStatus(port: u64, bytes: u32, key: u64, ov: u64) -> i32 {
        let Some(p) = port_inner(port) else { return fail(err::INVALID_HANDLE, 0) };
        p.post(Packet { key, overlapped: ov, bytes, status: nt::SUCCESS });
        1
    }
}

guest_fn! {
    fn GetQueuedCompletionStatus(port: u64, bytes: *mut u32, key: *mut u64, ov: *mut u64, timeout_ms: u32) -> i32 {
        let clear = || {
            if !ov.is_null() {
                unsafe { ov.write_unaligned(0) };
            }
        };
        let Some(p) = port_inner(port) else {
            clear();
            return fail(err::INVALID_HANDLE, 0);
        };
        match p.dequeue(1, timeout_ms) {
            Ok(v) => {
                let pk = v[0];
                unsafe {
                    if !bytes.is_null() {
                        bytes.write_unaligned(pk.bytes);
                    }
                    if !key.is_null() {
                        key.write_unaligned(pk.key);
                    }
                    if !ov.is_null() {
                        ov.write_unaligned(pk.overlapped);
                    }
                }
                if (pk.status as i32) < 0 { fail(nt_to_win32(pk.status), 0) } else { 1 }
            }
            Err(e) => {
                clear();
                fail(e, 0)
            }
        }
    }
}

/// OVERLAPPED_ENTRY (32 bytes).
#[repr(C)]
pub struct OverlappedEntry {
    pub key: u64,
    pub overlapped: u64,
    pub internal: u64,
    pub bytes: u32,
    pub _pad: u32,
}

guest_fn! {
    fn GetQueuedCompletionStatusEx(port: u64, entries: *mut OverlappedEntry, count: u32, removed: *mut u32, timeout_ms: u32, _alertable: i32) -> i32 {
        if !removed.is_null() {
            unsafe { removed.write_unaligned(0) };
        }
        if entries.is_null() || count == 0 || removed.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        let Some(p) = port_inner(port) else { return fail(err::INVALID_HANDLE, 0) };
        match p.dequeue(count as usize, timeout_ms) {
            Ok(v) => {
                for (i, pk) in v.iter().enumerate() {
                    let e = OverlappedEntry { key: pk.key, overlapped: pk.overlapped, internal: pk.status as u64, bytes: pk.bytes, _pad: 0 };
                    unsafe { entries.add(i).write_unaligned(e) };
                }
                unsafe { removed.write_unaligned(v.len() as u32) };
                1
            }
            Err(e) => fail(e, 0),
        }
    }
}

const _: () = assert!(std::mem::size_of::<OverlappedEntry>() == 32);

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CreateIoCompletionPort,
        PostQueuedCompletionStatus,
        GetQueuedCompletionStatus,
        GetQueuedCompletionStatusEx
    );
}
