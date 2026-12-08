//! `XH_MEM_SPILL=1` (off by default; unset or `0`: as before): bytes the host
//! keeps for the life of the process but reads rarely (the title's shader
//! containers, the metallibs Metal's libraries hold on to) go to a file of
//! their own, read back through a read-only mapping of it. File pages that
//! have been written are clean cache pages: the system can drop them and read
//! them again, and they are not in the process's footprint, unlike the
//! anonymous copies they replace (run wb1, sampled: 435 MB of metallib copies
//! under `newLibraryWithData`, 235 MB of containers in `pipeline::shader`).
//!
//! The file is made in the temporary directory and unlinked at once: it goes
//! with the process. One mapping of `CAP` bytes of address space; what does not
//! fit stays where it was. What it gives up: a read of spilled bytes that the
//! system dropped costs a disk read (shader translation and library making
//! only); about as much disk as is spilled.

use std::sync::{Mutex, OnceLock};

const CAP: usize = 8 << 30;

struct Store {
    fd: i32,
    base: usize,
    used: usize,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);
static BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_SPILL").is_ok_and(|v| v.trim() == "1"))
}

fn open() -> Option<Store> {
    let path = std::env::temp_dir().join(format!("xhost-spill-{}", std::process::id()));
    let c = std::ffi::CString::new(path.to_string_lossy().as_bytes()).ok()?;
    // SAFETY: plain file calls on a path of ours; the mapping is read-only and shared.
    unsafe {
        let fd = libc::open(
            c.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC,
            0o600,
        );
        if fd < 0 {
            return None;
        }
        libc::unlink(c.as_ptr());
        if libc::ftruncate(fd, CAP as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        let p = libc::mmap(
            std::ptr::null_mut(),
            CAP,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if p == libc::MAP_FAILED {
            libc::close(fd);
            return None;
        }
        Some(Store {
            fd,
            base: p as usize,
            used: 0,
        })
    }
}

/// `bytes`, kept in the file for the rest of the process; `None` when off, the
/// file could not be made or it is full.
pub fn keep(bytes: &[u8]) -> Option<&'static [u8]> {
    if !on() || bytes.is_empty() {
        return None;
    }
    let mut g = STORE.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        *g = Some(open()?);
    }
    let s = g.as_mut()?;
    let at = s.used.next_multiple_of(64);
    if at + bytes.len() > CAP {
        return None;
    }
    let mut done = 0;
    while done < bytes.len() {
        // SAFETY: writes from a slice of ours into our file.
        let n = unsafe {
            libc::pwrite(
                s.fd,
                bytes[done..].as_ptr().cast(),
                bytes.len() - done,
                (at + done) as libc::off_t,
            )
        };
        if n <= 0 {
            return None;
        }
        done += n as usize;
    }
    s.used = at + bytes.len();
    BYTES.fetch_add(bytes.len(), std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the mapping lives as long as the process and shows what was written.
    Some(unsafe { std::slice::from_raw_parts((s.base + at) as *const u8, bytes.len()) })
}

/// For the census line.
pub fn summary() -> String {
    if !on() {
        return "spill: off".into();
    }
    format!(
        "spill: {} MB in the file",
        BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20
    )
}
