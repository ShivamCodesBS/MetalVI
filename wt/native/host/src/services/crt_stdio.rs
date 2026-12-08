//! Service family: crt_stdio — UCRT stdio, low-level I/O, filesystem calls, printf/scanf engines.
//! See services/mod.rs for conventions.
//!
//! Layout:
//!   * this file: errno cell, fd table (`_open`/`_read`/...), `FILE` streams, stdio entry points;
//!   * `format`: the printf engine (`pub unsafe fn format`, `format_narrow`, `format_wide`);
//!   * `scan`: the scanf engine; `fs`: `_wstat64`, `remove`, `_wrename`, ...
//!
//! errno: the per-thread errno location belongs to the crt_core family (`_errno`). Until it is
//! unified, this family keeps its own thread-local cell behind `set_errno(i32)` below; after the
//! merge `set_errno` must write through crt_core's `_errno` location instead.
//!
//! Guest `FILE*` is a pointer to our own `Stream`. Files in the game folder are never opened
//! for writing (EACCES) except under the state directory (`xhost-state`).

use std::cell::Cell;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Condvar, LazyLock, Mutex};

use crate::registry::Registry;
use crate::util;

pub mod format;
mod fs;
mod scan;

// Windows CRT errno values.
pub(crate) const ENOENT: i32 = 2;
pub(crate) const EBADF: i32 = 9;
pub(crate) const ENOMEM: i32 = 12;
pub(crate) const EACCES: i32 = 13;
pub(crate) const EEXIST: i32 = 17;
pub(crate) const EINVAL: i32 = 22;
pub(crate) const EMFILE: i32 = 24;
pub(crate) const ENOSPC: i32 = 28;
pub(crate) const ESPIPE: i32 = 29;
pub(crate) const ERANGE: i32 = 34;
pub(crate) const ENOTEMPTY: i32 = 41;

// Windows `_O_*` flags.
pub(crate) const O_RDONLY: i32 = 0;
pub(crate) const O_WRONLY: i32 = 1;
pub(crate) const O_RDWR: i32 = 2;
pub(crate) const O_APPEND: i32 = 8;
pub(crate) const O_TEMPORARY: i32 = 0x40;
pub(crate) const O_CREAT: i32 = 0x100;
pub(crate) const O_TRUNC: i32 = 0x200;
pub(crate) const O_EXCL: i32 = 0x400;
pub(crate) const O_TEXT: i32 = 0x4000;
pub(crate) const O_BINARY: i32 = 0x8000;
pub(crate) const O_WTEXT: i32 = 0x10000;
pub(crate) const O_U16TEXT: i32 = 0x20000;
pub(crate) const O_U8TEXT: i32 = 0x40000;

const EOF: i32 = -1;
const WEOF: u32 = 0xFFFF;

thread_local! {
    static ERRNO: Cell<i32> = const { Cell::new(0) };
}

/// Set the Windows-CRT errno of the calling thread. MUST be unified with crt_core's `_errno` after merge.
pub(crate) fn set_errno(e: i32) {
    // One errno per thread for the whole C runtime: the cell lives in crt_core (`_errno`).
    crate::services::crt_core::set_errno(e);
}

#[allow(dead_code)]
pub(crate) fn get_errno() -> i32 {
    crate::services::crt_core::get_errno()
}

/// Map a host (macOS) errno to the Windows CRT value.
pub(crate) fn win_errno(host: i32) -> i32 {
    match host {
        libc::ENOENT | libc::ENOTDIR => ENOENT,
        libc::EBADF => EBADF,
        libc::ENOMEM => ENOMEM,
        libc::EACCES | libc::EPERM | libc::EISDIR | libc::EROFS | libc::EBUSY | libc::ETXTBSY => {
            EACCES
        }
        libc::EEXIST => EEXIST,
        libc::EMFILE | libc::ENFILE => EMFILE,
        libc::ENOSPC | libc::EFBIG => ENOSPC,
        libc::ESPIPE => ESPIPE,
        libc::ENOTEMPTY => ENOTEMPTY,
        libc::ERANGE => ERANGE,
        _ => EINVAL,
    }
}

fn host_errno() -> i32 {
    win_errno(
        std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EINVAL),
    )
}

/// Code unit abstraction so the printf buffer paths are shared between narrow and wide.
pub(crate) trait Unit: Copy {
    const WIDE: bool;
    fn to_u16(self) -> u16;
    fn from_u16(u: u16) -> Self;
}
impl Unit for u8 {
    const WIDE: bool = false;
    fn to_u16(self) -> u16 {
        self as u16
    }
    fn from_u16(u: u16) -> Self {
        u as u8
    }
}
impl Unit for u16 {
    const WIDE: bool = true;
    fn to_u16(self) -> u16 {
        self
    }
    fn from_u16(u: u16) -> Self {
        u
    }
}

// ---------------------------------------------------------------------------------------------
// paths

static CWD: Mutex<String> = Mutex::new(String::new());

pub(crate) fn guest_cwd() -> String {
    let c = CWD.lock().unwrap();
    if c.is_empty() {
        "G:\\".to_string()
    } else {
        c.clone()
    }
}

pub(crate) fn set_guest_cwd(s: String) {
    *CWD.lock().unwrap() = s;
}

/// Resolve a guest path (relative paths against the guest cwd) to a host path, matching
/// existing path components case-insensitively as Windows does.
pub(crate) fn resolve(guest: &str) -> PathBuf {
    let b = guest.as_bytes();
    let has_drive = b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic();
    let abs = has_drive || guest.starts_with('\\') || guest.starts_with('/');
    let full;
    let g = if abs {
        guest
    } else {
        let mut c = guest_cwd();
        if !c.ends_with('\\') {
            c.push('\\');
        }
        full = format!("{c}{guest}");
        &full
    };
    fix_case(crate::paths::to_host(g))
}

fn fix_case(p: PathBuf) -> PathBuf {
    if p.symlink_metadata().is_ok() {
        return p;
    }
    let mut cur = PathBuf::new();
    let mut missing = false;
    for comp in p.components() {
        let next = cur.join(comp);
        if missing || next.symlink_metadata().is_ok() {
            cur = next;
            continue;
        }
        let name = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        let mut found = None;
        if let Ok(rd) = std::fs::read_dir(&cur) {
            for e in rd.flatten() {
                if e.file_name().to_string_lossy().to_ascii_lowercase() == name {
                    found = Some(e.path());
                    break;
                }
            }
        }
        match found {
            Some(f) => cur = f,
            None => {
                missing = true;
                cur = next;
            }
        }
    }
    cur
}

/// True when writing to `p` would modify the pristine game dump.
pub(crate) fn is_protected(p: &Path) -> bool {
    p.starts_with(crate::module::game_dir()) && !p.starts_with(crate::paths::state_dir())
}

pub(crate) fn deny_write(p: &Path) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[xhost] crt_stdio: refusing write access inside the game folder ({}); only xhost-state is writable (logged once)",
            p.display()
        );
    }
    set_errno(EACCES);
}

fn cpath(p: &Path) -> CString {
    use std::os::unix::ffi::OsStrExt;
    CString::new(p.as_os_str().as_bytes()).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// fd table

struct FdEntry {
    host: i32,
    text: bool,
    unicode: u8, // 0 ANSI, 1 UTF-16LE, 2 UTF-8 (ccs / _O_U16TEXT ...)
    eof: bool,
    temp: Option<PathBuf>,
}

const MAX_FDS: usize = 8192;

static FDS: LazyLock<Mutex<Vec<Option<FdEntry>>>> = LazyLock::new(|| {
    let mut v = Vec::new();
    for h in 0..3 {
        v.push(Some(FdEntry {
            host: h,
            text: true,
            unicode: 0,
            eof: false,
            temp: None,
        }));
    }
    Mutex::new(v)
});

static FMODE: AtomicI32 = AtomicI32::new(O_TEXT);
static COMMODE: AtomicI32 = AtomicI32::new(0);

fn lookup(fd: i32) -> Option<(i32, bool)> {
    let t = FDS.lock().unwrap();
    t.get(usize::try_from(fd).ok()?)?
        .as_ref()
        .map(|e| (e.host, e.text))
}

fn alloc_fd(e: FdEntry) -> Result<i32, i32> {
    let mut t = FDS.lock().unwrap();
    let slot = t.iter().skip(3).position(|s| s.is_none()).map(|i| i + 3);
    match slot {
        Some(i) => {
            t[i] = Some(e);
            Ok(i as i32)
        }
        None if t.len() < MAX_FDS => {
            t.push(Some(e));
            Ok(t.len() as i32 - 1)
        }
        None => {
            if e.host > 2 {
                unsafe { libc::close(e.host) };
            }
            Err(EMFILE)
        }
    }
}

fn fd_close(fd: i32) -> bool {
    let e = {
        let mut t = FDS.lock().unwrap();
        match usize::try_from(fd)
            .ok()
            .and_then(|i| t.get_mut(i))
            .and_then(|s| s.take())
        {
            Some(e) => e,
            None => return false,
        }
    };
    if e.host > 2 {
        unsafe { libc::close(e.host) };
    }
    if let Some(p) = e.temp {
        let _ = std::fs::remove_file(p);
    }
    true
}

fn open_fd(path: &str, oflag: i32, _pmode: i32) -> Result<i32, i32> {
    let acc = oflag & 3;
    let write_intent = acc != O_RDONLY || oflag & (O_CREAT | O_TRUNC | O_APPEND) != 0;
    let upper = path.to_ascii_uppercase();
    let hp = if upper == "NUL" {
        PathBuf::from("/dev/null")
    } else {
        resolve(path)
    };
    if write_intent && hp != Path::new("/dev/null") && is_protected(&hp) {
        deny_write(&hp);
        return Err(EACCES);
    }
    let mut hf = match acc {
        O_WRONLY => libc::O_WRONLY,
        O_RDWR => libc::O_RDWR,
        _ => libc::O_RDONLY,
    };
    if oflag & O_APPEND != 0 {
        hf |= libc::O_APPEND;
    }
    if oflag & O_CREAT != 0 {
        hf |= libc::O_CREAT;
    }
    if oflag & O_TRUNC != 0 {
        hf |= libc::O_TRUNC;
    }
    if oflag & O_EXCL != 0 {
        hf |= libc::O_EXCL;
    }
    let c = cpath(&hp);
    let h = unsafe { libc::open(c.as_ptr(), hf | libc::O_CLOEXEC, 0o666 as libc::c_uint) };
    if h < 0 {
        return Err(host_errno());
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(h, &mut st) } == 0 && st.st_mode & libc::S_IFMT == libc::S_IFDIR {
        unsafe { libc::close(h) };
        return Err(EACCES);
    }
    let unicode = if oflag & O_U16TEXT != 0 || oflag & O_WTEXT != 0 {
        1
    } else if oflag & O_U8TEXT != 0 {
        2
    } else {
        0
    };
    let text = if unicode != 0 || oflag & O_BINARY != 0 {
        false
    } else if oflag & O_TEXT != 0 {
        true
    } else {
        FMODE.load(Ordering::Relaxed) != O_BINARY
    };
    let temp = (oflag & O_TEMPORARY != 0).then(|| hp.clone());
    alloc_fd(FdEntry {
        host: h,
        text,
        unicode,
        eof: false,
        temp,
    })
    .inspect_err(|_| {})
}

static CONSOLE_STATE: Mutex<[bool; 3]> = Mutex::new([true; 3]);

/// Guest stdout/stderr go to the host's stderr, one `[guest] ` prefix per line.
fn console_write(fd: i32, data: &[u8]) {
    let mut st = CONSOLE_STATE.lock().unwrap();
    let at_start = &mut st[fd as usize];
    let mut out = Vec::with_capacity(data.len() + 16);
    for &b in data {
        if *at_start {
            out.extend_from_slice(b"[guest] ");
            *at_start = false;
        }
        out.push(b);
        if b == b'\n' {
            *at_start = true;
        }
    }
    let mut off = 0;
    while off < out.len() {
        let n = unsafe { libc::write(2, out[off..].as_ptr().cast(), out.len() - off) };
        if n <= 0 {
            break;
        }
        off += n as usize;
    }
}

fn host_write_all(h: i32, data: &[u8]) -> Result<(), i32> {
    let mut off = 0;
    while off < data.len() {
        let n = unsafe { libc::write(h, data[off..].as_ptr().cast(), data.len() - off) };
        if n < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(host_errno());
        }
        off += n as usize;
    }
    Ok(())
}

/// Write through the fd layer (text translation, console redirection). Returns source bytes written.
fn fd_write(fd: i32, data: &[u8]) -> Result<usize, i32> {
    let (h, text) = lookup(fd).ok_or(EBADF)?;
    if fd == 1 || fd == 2 {
        console_write(fd, data);
        return Ok(data.len());
    }
    if text && data.contains(&b'\n') {
        let mut v = Vec::with_capacity(data.len() + 16);
        for &b in data {
            if b == b'\n' {
                v.push(b'\r');
            }
            v.push(b);
        }
        host_write_all(h, &v)?;
    } else {
        host_write_all(h, data)?;
    }
    Ok(data.len())
}

fn host_read(h: i32, buf: &mut [u8]) -> Result<usize, i32> {
    loop {
        let n = unsafe { libc::read(h, buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(host_errno());
        }
        return Ok(n as usize);
    }
}

/// `_read` semantics: text mode folds CRLF to LF and stops at Ctrl-Z.
fn fd_read(fd: i32, buf: &mut [u8]) -> Result<usize, i32> {
    let (h, text) = lookup(fd).ok_or(EBADF)?;
    let n = host_read(h, buf)?;
    if n == 0 {
        if let Some(Some(e)) = FDS.lock().unwrap().get_mut(fd as usize) {
            e.eof = true;
        }
        return Ok(0);
    }
    if !text {
        return Ok(n);
    }
    let mut out = Vec::with_capacity(n);
    let mut k = 0;
    while k < n {
        let b = buf[k];
        if b == 0x1A {
            if let Some(Some(e)) = FDS.lock().unwrap().get_mut(fd as usize) {
                e.eof = true;
            }
            break;
        }
        if b == b'\r' {
            if k + 1 < n {
                if buf[k + 1] == b'\n' {
                    k += 1;
                    continue;
                }
            } else {
                let mut one = [0u8; 1];
                if host_read(h, &mut one).unwrap_or(0) == 1 {
                    if one[0] == b'\n' {
                        out.push(b'\n');
                        break;
                    }
                    unsafe { libc::lseek(h, -1, libc::SEEK_CUR) };
                }
            }
        }
        out.push(b);
        k += 1;
    }
    buf[..out.len()].copy_from_slice(&out);
    Ok(out.len())
}

guest_fn! { fn _open(path: *const u8, oflag: i32, pmode: i32) -> i32 {
    if path.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    match open_fd(&unsafe { util::cstr(path) }, oflag, pmode) {
        Ok(fd) => fd,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
} }

guest_fn! { fn _wopen(path: *const u16, oflag: i32, pmode: i32) -> i32 {
    if path.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    match open_fd(&unsafe { util::wstr(path) }, oflag, pmode) {
        Ok(fd) => fd,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
} }

guest_fn! { fn _close(fd: i32) -> i32 {
    if fd_close(fd) {
        0
    } else {
        set_errno(EBADF);
        -1
    }
} }

guest_fn! { fn _read(fd: i32, buf: *mut u8, count: u32) -> i32 {
    if count > i32::MAX as u32 || (buf.is_null() && count != 0) {
        set_errno(EINVAL);
        return -1;
    }
    if count == 0 {
        return if lookup(fd).is_some() { 0 } else { set_errno(EBADF); -1 };
    }
    let s = unsafe { std::slice::from_raw_parts_mut(buf, count as usize) };
    match fd_read(fd, s) {
        Ok(n) => n as i32,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
} }

guest_fn! { fn _write(fd: i32, buf: *const u8, count: u32) -> i32 {
    if count > i32::MAX as u32 || (buf.is_null() && count != 0) {
        set_errno(EINVAL);
        return -1;
    }
    if count == 0 {
        return if lookup(fd).is_some() { 0 } else { set_errno(EBADF); -1 };
    }
    let s = unsafe { std::slice::from_raw_parts(buf, count as usize) };
    match fd_write(fd, s) {
        Ok(n) => n as i32,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
} }

guest_fn! { fn _lseeki64(fd: i32, off: i64, origin: i32) -> i64 {
    if !(0..=2).contains(&origin) {
        set_errno(EINVAL);
        return -1;
    }
    let Some((h, _)) = lookup(fd) else {
        set_errno(EBADF);
        return -1;
    };
    let r = unsafe { libc::lseek(h, off, origin) };
    if r < 0 {
        set_errno(host_errno());
        return -1;
    }
    if let Some(Some(e)) = FDS.lock().unwrap().get_mut(fd as usize) {
        e.eof = false;
    }
    r
} }

guest_fn! { fn _set_fmode(mode: i32) -> i32 {
    if mode == O_TEXT || mode == O_BINARY || mode == O_WTEXT {
        FMODE.store(mode, Ordering::Relaxed);
        0
    } else {
        set_errno(EINVAL);
        EINVAL
    }
} }

guest_fn! { fn __p__commode() -> *mut i32 { COMMODE.as_ptr() } }

// ---------------------------------------------------------------------------------------------
// streams

const MAGIC: u64 = 0x5848_5354_5245_414D;

struct SInner {
    fd: i32,
    rbuf: Vec<u8>,
    rpos: usize,
    eof: bool,
    err: bool,
    rd: bool,
    wr: bool,
    text: bool,
    unicode: u8,
}

#[repr(C)]
pub struct Stream {
    magic: u64,
    inner: Mutex<SInner>,
    glock: Mutex<(u64, u32)>,
    gcv: Condvar,
    // for `_get_stream_buffer_pointers`: always "no buffered data" so inline fast paths fall through to calls
    base: *mut u8,
    ptr: *mut u8,
    cnt: i32,
}
unsafe impl Sync for Stream {}
unsafe impl Send for Stream {}

impl Stream {
    const fn new(fd: i32, rd: bool, wr: bool, text: bool, unicode: u8) -> Stream {
        Stream {
            magic: MAGIC,
            inner: Mutex::new(SInner {
                fd,
                rbuf: Vec::new(),
                rpos: 0,
                eof: false,
                err: false,
                rd,
                wr,
                text,
                unicode,
            }),
            glock: Mutex::new((0, 0)),
            gcv: Condvar::new(),
            base: std::ptr::null_mut(),
            ptr: std::ptr::null_mut(),
            cnt: 0,
        }
    }
}

static STD_STREAMS: [Stream; 3] = [
    Stream::new(0, true, false, true, 0),
    Stream::new(1, false, true, false, 0),
    Stream::new(2, false, true, false, 0),
];

fn stream<'a>(p: *const Stream) -> Option<&'a Stream> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { &*p };
    (s.magic == MAGIC).then_some(s)
}

macro_rules! with_stream {
    ($p:expr, $fail:expr, |$s:ident| $body:expr) => {{
        match stream($p as *const Stream) {
            None => {
                set_errno(EINVAL);
                $fail
            }
            Some(st) => {
                #[allow(unused_mut)]
                let mut $s = st.inner.lock().unwrap();
                $body
            }
        }
    }};
}

impl SInner {
    fn unread(&self) -> usize {
        self.rbuf.len() - self.rpos
    }

    fn fill(&mut self) -> bool {
        if self.rpos >= self.rbuf.len() {
            self.rbuf.clear();
            self.rpos = 0;
        }
        let Some((h, _)) = lookup(self.fd) else {
            self.err = true;
            set_errno(EBADF);
            return false;
        };
        let mut tmp = [0u8; 4096];
        match host_read(h, &mut tmp) {
            Ok(0) => {
                self.eof = true;
                false
            }
            Ok(n) => {
                self.rbuf.extend_from_slice(&tmp[..n]);
                true
            }
            Err(e) => {
                self.err = true;
                set_errno(e);
                false
            }
        }
    }

    /// Drop buffered input, moving the host file position back to the logical one.
    fn discard_unread(&mut self) {
        let u = self.unread();
        if u > 0 && self.fd > 2 {
            if let Some((h, _)) = lookup(self.fd) {
                unsafe { libc::lseek(h, -(u as i64), libc::SEEK_CUR) };
            }
        }
        self.rbuf.clear();
        self.rpos = 0;
    }

    fn getc(&mut self) -> i32 {
        if !self.rd {
            self.err = true;
            set_errno(EBADF);
            return EOF;
        }
        if self.rpos >= self.rbuf.len() && !self.fill() {
            return EOF;
        }
        let b = self.rbuf[self.rpos];
        self.rpos += 1;
        if self.text {
            if b == 0x1A {
                self.eof = true;
                return EOF;
            }
            if b == b'\r' {
                if self.rpos >= self.rbuf.len() {
                    // keep the CR in the buffer while peeking
                    let (h, _) = lookup(self.fd).unwrap_or((-1, false));
                    let mut tmp = [0u8; 1];
                    if h >= 0 && host_read(h, &mut tmp).unwrap_or(0) == 1 {
                        self.rbuf.push(tmp[0]);
                    }
                }
                if self.rpos < self.rbuf.len() && self.rbuf[self.rpos] == b'\n' {
                    self.rpos += 1;
                    return b'\n' as i32;
                }
            }
        }
        b as i32
    }

    fn write_bytes(&mut self, d: &[u8]) -> bool {
        if !self.wr {
            self.err = true;
            set_errno(EBADF);
            return false;
        }
        self.discard_unread();
        match fd_write(self.fd, d) {
            Ok(_) => true,
            Err(e) => {
                self.err = true;
                set_errno(e);
                false
            }
        }
    }

    fn tell(&mut self) -> i64 {
        let Some((h, _)) = lookup(self.fd) else {
            set_errno(EBADF);
            return -1;
        };
        let p = unsafe { libc::lseek(h, 0, libc::SEEK_CUR) };
        if p < 0 {
            set_errno(host_errno());
            return -1;
        }
        p - self.unread() as i64
    }

    fn seek(&mut self, off: i64, whence: i32) -> bool {
        if !(0..=2).contains(&whence) {
            set_errno(EINVAL);
            return false;
        }
        let Some((h, _)) = lookup(self.fd) else {
            set_errno(EBADF);
            return false;
        };
        let off = if whence == 1 {
            off - self.unread() as i64
        } else {
            off
        };
        self.rbuf.clear();
        self.rpos = 0;
        self.eof = false;
        if unsafe { libc::lseek(h, off, whence) } < 0 {
            set_errno(host_errno());
            return false;
        }
        true
    }

    fn unget(&mut self, b: u8) {
        if self.rpos > 0 && self.rbuf[self.rpos - 1] == b {
            self.rpos -= 1;
        } else {
            self.rbuf.insert(self.rpos, b);
        }
        self.eof = false;
    }
}

fn parse_mode(m: &str) -> Option<i32> {
    let mut it = m.trim_start().chars();
    let mut o = match it.next()? {
        'r' => O_RDONLY,
        'w' => O_WRONLY | O_CREAT | O_TRUNC,
        'a' => O_WRONLY | O_CREAT | O_APPEND,
        _ => return None,
    };
    let rest: String = it.collect();
    let (flags, ccs) = match rest.to_ascii_lowercase().split_once("ccs=") {
        Some((f, c)) => (f.to_string(), Some(c.trim().to_string())),
        None => (rest.to_ascii_lowercase(), None),
    };
    for c in flags.chars() {
        match c {
            '+' => o = (o & !3) | O_RDWR,
            'b' => o |= O_BINARY,
            't' => o |= O_TEXT,
            'x' => o |= O_EXCL,
            'd' => o |= O_TEMPORARY,
            'c' | 'n' | 's' | 'r' | 'u' | ' ' | 'i' | 'm' | ',' => {}
            _ => return None,
        }
    }
    if let Some(c) = ccs {
        o |= match c.as_str() {
            "utf-8" => O_U8TEXT,
            "utf-16le" | "unicode" => O_U16TEXT,
            _ => return None,
        };
    }
    Some(o)
}

/// `ccs=` streams: write a BOM to a new file, skip one when reading from the start.
fn unicode_bom(fd: i32, wr: bool, rd: bool, unicode: u8) {
    let Some((h, _)) = lookup(fd) else { return };
    let bom: &[u8] = if unicode == 1 {
        &[0xFF, 0xFE]
    } else {
        &[0xEF, 0xBB, 0xBF]
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(h, &mut st) } != 0 {
        return;
    }
    if wr && st.st_size == 0 {
        let _ = host_write_all(h, bom);
    } else if rd && !wr {
        let mut b = [0u8; 3];
        let n = unsafe { libc::pread(h, b.as_mut_ptr().cast(), bom.len(), 0) };
        if n == bom.len() as isize && &b[..bom.len()] == bom {
            unsafe { libc::lseek(h, bom.len() as i64, libc::SEEK_SET) };
        }
    }
}

fn open_stream(path: &str, mode: &str) -> *mut Stream {
    let Some(oflag) = parse_mode(mode) else {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    };
    let fd = match open_fd(path, oflag, 0) {
        Ok(fd) => fd,
        Err(e) => {
            set_errno(e);
            return std::ptr::null_mut();
        }
    };
    let (text, unicode) = {
        let t = FDS.lock().unwrap();
        let e = t[fd as usize].as_ref().unwrap();
        (e.text, e.unicode)
    };
    let acc = oflag & 3;
    if unicode != 0 {
        unicode_bom(fd, acc != O_RDONLY, acc != O_WRONLY, unicode);
    }
    Box::into_raw(Box::new(Stream::new(
        fd,
        acc != O_WRONLY,
        acc != O_RDONLY,
        text,
        unicode,
    )))
}

guest_fn! { fn __acrt_iob_func(idx: u32) -> *const Stream {
    STD_STREAMS.get(idx as usize).map_or(std::ptr::null(), |s| s as *const Stream)
} }

guest_fn! { fn fopen(path: *const u8, mode: *const u8) -> *mut Stream {
    if path.is_null() || mode.is_null() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    open_stream(&unsafe { util::cstr(path) }, &unsafe { util::cstr(mode) })
} }
guest_fn! { fn _fsopen(path: *const u8, mode: *const u8, _shflag: i32) -> *mut Stream {
    if path.is_null() || mode.is_null() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    open_stream(&unsafe { util::cstr(path) }, &unsafe { util::cstr(mode) })
} }
guest_fn! { fn _wfopen(path: *const u16, mode: *const u16) -> *mut Stream {
    if path.is_null() || mode.is_null() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    open_stream(&unsafe { util::wstr(path) }, &unsafe { util::wstr(mode) })
} }
guest_fn! { fn _wfsopen(path: *const u16, mode: *const u16, _shflag: i32) -> *mut Stream {
    if path.is_null() || mode.is_null() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    open_stream(&unsafe { util::wstr(path) }, &unsafe { util::wstr(mode) })
} }

guest_fn! { fn fclose(f: *mut Stream) -> i32 {
    let Some(st) = stream(f) else {
        set_errno(EINVAL);
        return EOF;
    };
    if std::ptr::eq(st, &STD_STREAMS[0]) || std::ptr::eq(st, &STD_STREAMS[1]) || std::ptr::eq(st, &STD_STREAMS[2]) {
        return 0;
    }
    let fd = st.inner.lock().unwrap().fd;
    let ok = fd_close(fd);
    unsafe {
        (*f).magic = 0;
        drop(Box::from_raw(f));
    }
    if ok { 0 } else { EOF }
} }

guest_fn! { fn fflush(f: *mut Stream) -> i32 {
    if f.is_null() {
        return 0; // all streams: we never buffer output
    }
    with_stream!(f, EOF, |s| {
        let _ = &mut s;
        0
    })
} }

guest_fn! { fn setvbuf(f: *mut Stream, _buf: *mut u8, mode: i32, size: usize) -> i32 {
    const IOFBF: i32 = 0;
    const IOLBF: i32 = 0x40;
    const IONBF: i32 = 4;
    if stream(f).is_none() || !matches!(mode, IOFBF | IOLBF | IONBF) || (mode != IONBF && !(2..=i32::MAX as usize).contains(&size)) {
        set_errno(EINVAL);
        return -1;
    }
    0
} }

guest_fn! { fn ferror(f: *mut Stream) -> i32 {
    with_stream!(f, 1, |s| s.err as i32)
} }
guest_fn! { fn feof(f: *mut Stream) -> i32 {
    with_stream!(f, 1, |s| s.eof as i32)
} }
guest_fn! { fn clearerr(f: *mut Stream) {
    if let Some(st) = stream(f) {
        let mut s = st.inner.lock().unwrap();
        s.err = false;
        s.eof = false;
    }
} }
guest_fn! { fn _fileno(f: *mut Stream) -> i32 {
    with_stream!(f, -1, |s| s.fd)
} }

guest_fn! { fn fgetc(f: *mut Stream) -> i32 {
    with_stream!(f, EOF, |s| s.getc())
} }

guest_fn! { fn fgets(buf: *mut u8, n: i32, f: *mut Stream) -> *mut u8 {
    if buf.is_null() || n <= 0 {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    with_stream!(f, std::ptr::null_mut(), |s| {
        let mut i = 0usize;
        while (i as i32) < n - 1 {
            let c = s.getc();
            if c == EOF {
                break;
            }
            unsafe { buf.add(i).write(c as u8) };
            i += 1;
            if c == b'\n' as i32 {
                break;
            }
        }
        if i == 0 || (s.err && i == 0) {
            return std::ptr::null_mut();
        }
        unsafe { buf.add(i).write(0) };
        buf
    })
} }

guest_fn! { fn ungetc(c: i32, f: *mut Stream) -> i32 {
    if c == EOF {
        return EOF;
    }
    with_stream!(f, EOF, |s| {
        if !s.rd {
            set_errno(EBADF);
            return EOF;
        }
        s.unget(c as u8);
        c & 0xFF
    })
} }

guest_fn! { fn fputc(c: i32, f: *mut Stream) -> i32 {
    with_stream!(f, EOF, |s| if s.write_bytes(&[c as u8]) { c & 0xFF } else { EOF })
} }

guest_fn! { fn fputs(p: *const u8, f: *mut Stream) -> i32 {
    if p.is_null() {
        set_errno(EINVAL);
        return EOF;
    }
    let bytes = unsafe { std::ffi::CStr::from_ptr(p.cast()) }.to_bytes();
    with_stream!(f, EOF, |s| if s.write_bytes(bytes) { 0 } else { EOF })
} }

guest_fn! { fn fread(buf: *mut u8, size: usize, count: usize, f: *mut Stream) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_errno(EINVAL);
        return 0;
    };
    if buf.is_null() {
        set_errno(EINVAL);
        return 0;
    }
    with_stream!(f, 0, |s| {
        let mut got = 0usize;
        if !s.rd {
            s.err = true;
            set_errno(EBADF);
            return 0;
        }
        while got < total {
            if s.text {
                let c = s.getc();
                if c == EOF {
                    break;
                }
                unsafe { buf.add(got).write(c as u8) };
                got += 1;
            } else {
                if s.rpos >= s.rbuf.len() && !s.fill() {
                    break;
                }
                let n = s.unread().min(total - got);
                unsafe { std::ptr::copy_nonoverlapping(s.rbuf.as_ptr().add(s.rpos), buf.add(got), n) };
                s.rpos += n;
                got += n;
            }
        }
        got / size
    })
} }

guest_fn! { fn fwrite(buf: *const u8, size: usize, count: usize, f: *mut Stream) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_errno(EINVAL);
        return 0;
    };
    if buf.is_null() {
        set_errno(EINVAL);
        return 0;
    }
    let data = unsafe { std::slice::from_raw_parts(buf, total) };
    with_stream!(f, 0, |s| if s.write_bytes(data) { count } else { 0 })
} }

fn do_fseek(f: *mut Stream, off: i64, whence: i32) -> i32 {
    with_stream!(f, -1, |s| if s.seek(off, whence) { 0 } else { -1 })
}

guest_fn! { fn fseek(f: *mut Stream, off: i32, whence: i32) -> i32 { do_fseek(f, off as i64, whence) } }
guest_fn! { fn _fseeki64(f: *mut Stream, off: i64, whence: i32) -> i32 { do_fseek(f, off, whence) } }

guest_fn! { fn ftell(f: *mut Stream) -> i32 {
    let p = with_stream!(f, -1, |s| s.tell());
    if p > i32::MAX as i64 {
        set_errno(EINVAL);
        return -1;
    }
    p as i32
} }
guest_fn! { fn _ftelli64(f: *mut Stream) -> i64 { with_stream!(f, -1, |s| s.tell()) } }

guest_fn! { fn fgetpos(f: *mut Stream, pos: *mut i64) -> i32 {
    if pos.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    let p = with_stream!(f, -1, |s| s.tell());
    if p < 0 {
        return get_errno();
    }
    unsafe { pos.write_unaligned(p) };
    0
} }
guest_fn! { fn fsetpos(f: *mut Stream, pos: *const i64) -> i32 {
    if pos.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    do_fseek(f, unsafe { pos.read_unaligned() }, 0)
} }
guest_fn! { fn rewind(f: *mut Stream) {
    if let Some(st) = stream(f) {
        let mut s = st.inner.lock().unwrap();
        s.seek(0, 0);
        s.err = false;
    }
} }

guest_fn! { fn _get_stream_buffer_pointers(f: *mut Stream, base: *mut *mut *mut u8, ptr: *mut *mut *mut u8, cnt: *mut *mut i32) -> i32 {
    let Some(st) = stream(f) else {
        set_errno(EINVAL);
        return 0;
    };
    let st = st as *const Stream as *mut Stream;
    unsafe {
        if !base.is_null() {
            base.write_unaligned(&raw mut (*st).base);
        }
        if !ptr.is_null() {
            ptr.write_unaligned(&raw mut (*st).ptr);
        }
        if !cnt.is_null() {
            cnt.write_unaligned(&raw mut (*st).cnt);
        }
    }
    1
} }

guest_fn! { fn _lock_file(f: *mut Stream) {
    if let Some(st) = stream(f) {
        let me = unsafe { libc::pthread_self() } as usize as u64;
        let mut g = st.glock.lock().unwrap();
        while g.1 != 0 && g.0 != me {
            g = st.gcv.wait(g).unwrap();
        }
        g.0 = me;
        g.1 += 1;
    }
} }
guest_fn! { fn _unlock_file(f: *mut Stream) {
    if let Some(st) = stream(f) {
        let me = unsafe { libc::pthread_self() } as usize as u64;
        let mut g = st.glock.lock().unwrap();
        if g.0 == me && g.1 > 0 {
            g.1 -= 1;
            if g.1 == 0 {
                st.gcv.notify_all();
            }
        }
    }
} }

// ---- wide-character stream I/O --------------------------------------------------------------

fn utf8_encode_unit(u: u16, out: &mut Vec<u8>) {
    let c = char::from_u32(u as u32).unwrap_or('?');
    let mut b = [0u8; 4];
    out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
}

/// Wide units to the byte form of this stream (UTF-16LE for unicode streams, UTF-8 otherwise).
fn wide_to_bytes(unicode: u8, units: &[u16]) -> Vec<u8> {
    let mut v = Vec::with_capacity(units.len() * 2);
    if unicode == 1 {
        for &u in units {
            v.extend_from_slice(&u.to_le_bytes());
        }
    } else if unicode == 2 {
        for c in char::decode_utf16(units.iter().copied()) {
            let mut b = [0u8; 4];
            v.extend_from_slice(c.unwrap_or('?').encode_utf8(&mut b).as_bytes());
        }
    } else {
        for &u in units {
            if u < 0x80 {
                v.push(u as u8);
            } else {
                utf8_encode_unit(u, &mut v);
            }
        }
    }
    v
}

guest_fn! { fn fputwc(c: u16, f: *mut Stream) -> u32 {
    with_stream!(f, WEOF, |s| {
        let b = wide_to_bytes(s.unicode, &[c]);
        if s.write_bytes(&b) { c as u32 } else { WEOF }
    })
} }

guest_fn! { fn fgetwc(f: *mut Stream) -> u32 {
    with_stream!(f, WEOF, |s| {
        let a = s.getc();
        if a == EOF {
            return WEOF;
        }
        if s.unicode == 1 {
            let b = s.getc();
            if b == EOF {
                return WEOF;
            }
            return (a as u32 & 0xFF) | ((b as u32 & 0xFF) << 8);
        }
        let a = a as u32 & 0xFF;
        let extra = if s.unicode == 2 || s.unicode == 0 {
            match a {
                0xC0..=0xDF => 1,
                0xE0..=0xEF => 2,
                0xF0..=0xF7 => 3,
                _ => 0,
            }
        } else {
            0
        };
        if extra == 0 {
            return a;
        }
        let mut v = vec![a as u8];
        for _ in 0..extra {
            let n = s.getc();
            if n == EOF {
                break;
            }
            v.push(n as u8);
        }
        match std::str::from_utf8(&v).ok().and_then(|t| t.chars().next()) {
            Some(ch) => {
                let mut u = [0u16; 2];
                ch.encode_utf16(&mut u)[0] as u32
            }
            None => {
                set_errno(42);
                WEOF
            }
        }
    })
} }

guest_fn! { fn ungetwc(c: u32, f: *mut Stream) -> u32 {
    if c & 0xFFFF == WEOF {
        return WEOF;
    }
    with_stream!(f, WEOF, |s| {
        if !s.rd {
            set_errno(EBADF);
            return WEOF;
        }
        let b = wide_to_bytes(s.unicode, &[c as u16]);
        for &x in b.iter().rev() {
            s.unget(x);
        }
        c & 0xFFFF
    })
} }

// ---- printf to streams ------------------------------------------------------------------------

guest_fn! { fn __stdio_common_vfprintf(options: u64, f: *mut Stream, fmt: *const u8, _locale: usize, args: *const u64) -> i32 {
    if fmt.is_null() || stream(f).is_none() {
        set_errno(EINVAL);
        return -1;
    }
    let mut fu = Vec::new();
    let mut i = 0;
    loop {
        let b = unsafe { fmt.add(i).read_unaligned() };
        if b == 0 {
            break;
        }
        fu.push(b as u16);
        i += 1;
    }
    let r = unsafe { format::format(false, options, &fu, args) };
    let bytes: Vec<u8> = r.out.iter().map(|&u| u as u8).collect();
    let ok = with_stream!(f, false, |s| s.write_bytes(&bytes));
    if ok && r.ok { bytes.len() as i32 } else { -1 }
} }

guest_fn! { fn __stdio_common_vfwprintf(options: u64, f: *mut Stream, fmt: *const u16, _locale: usize, args: *const u64) -> i32 {
    if fmt.is_null() || stream(f).is_none() {
        set_errno(EINVAL);
        return -1;
    }
    let fu = unsafe { util::wstr(fmt) }.encode_utf16().collect::<Vec<u16>>();
    let r = unsafe { format::format(true, options, &fu, args) };
    let ok = with_stream!(f, false, |s| {
        let b = wide_to_bytes(s.unicode, &r.out);
        s.write_bytes(&b)
    });
    if ok && r.ok { r.out.len() as i32 } else { -1 }
} }

pub fn register(r: &mut Registry) {
    format::register(r);
    scan::register(r);
    fs::register(r);
    reg!(
        r,
        _open,
        _wopen,
        _close,
        _read,
        _write,
        _lseeki64,
        _set_fmode,
        __p__commode,
        __acrt_iob_func,
        fopen,
        _fsopen,
        _wfopen,
        _wfsopen,
        fclose,
        fflush,
        setvbuf,
        ferror,
        feof,
        clearerr,
        _fileno,
        fgetc,
        fgets,
        ungetc,
        fputc,
        fputs,
        fread,
        fwrite,
        fseek,
        _fseeki64,
        ftell,
        _ftelli64,
        fgetpos,
        fsetpos,
        rewind,
        _get_stream_buffer_pointers,
        _lock_file,
        _unlock_file,
        fputwc,
        fgetwc,
        ungetwc,
        __stdio_common_vfprintf,
        __stdio_common_vfwprintf
    );
}

#[cfg(test)]
mod tests;
