//! Service family: file — Win32 file I/O over the host file system.
//!
//! * Guest paths go through `paths::to_host` (`G:\` game folder, `T:\`/`D:\` state dirs).
//! * Files are `FileObj` kernel objects in the shared handle table (not waitable).
//!   Synchronous I/O uses pread/pwrite at 64-bit offsets and honours the per-object file
//!   pointer. Handles opened with FILE_FLAG_OVERLAPPED complete on a small worker pool
//!   (`pool`): the OVERLAPPED gets its NTSTATUS/byte count, its event is signalled and a
//!   packet is posted to an associated completion port (`iocp`).
//! * The game folder must stay pristine: anything that would modify it (other than its
//!   `xhost-state` directory) fails with ERROR_ACCESS_DENIED. Writes are checked after
//!   resolving symlinks, so a link under `T:\` cannot be used to reach the dump.
//! * errno -> Win32 error mapping lives in `errno_to_win32` only.

use std::ffi::CString;
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::handles::{self, INVALID_HANDLE_VALUE, KObject};
use crate::registry::Registry;
use crate::{paths, teb, util};

mod find;
mod iocp;
mod ops;
#[cfg(test)]
mod tests;
mod time;

/// `XH_DSTORAGE_NOCACHE=1` (off by default): bypasses XNU's Unified Buffer Cache
/// (`F_NOCACHE=1`, `F_RDAHEAD=0`) on DirectStorage archive descriptors and read-only
/// `.rpf` files so multi-gigabyte asset streaming does not evict guest RAM into
/// `vm_compressor` on 16 GB unified-memory Macs.
pub fn dstorage_nocache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_DSTORAGE_NOCACHE").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_DSTORAGE_NOCACHE=1: bypassing XNU unified buffer cache (F_NOCACHE=1, F_RDAHEAD=0) on .rpf and DirectStorage archives");
        }
        on
    })
}

/// Applies `F_NOCACHE=1` and `F_RDAHEAD=0` to `file` when [`dstorage_nocache`] is active.
pub fn apply_nocache_if_enabled(file: &File) {
    if !dstorage_nocache() {
        return;
    }
    let fd = file.as_raw_fd();
    // SAFETY: `fd` belongs to a live open `File`.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
        libc::fcntl(fd, libc::F_RDAHEAD, 0);
    }
}

/// Win32 error codes used by this family.
#[allow(dead_code)]
pub mod err {
    pub const SUCCESS: u32 = 0;
    pub const INVALID_FUNCTION: u32 = 1;
    pub const FILE_NOT_FOUND: u32 = 2;
    pub const PATH_NOT_FOUND: u32 = 3;
    pub const TOO_MANY_OPEN_FILES: u32 = 4;
    pub const ACCESS_DENIED: u32 = 5;
    pub const INVALID_HANDLE: u32 = 6;
    pub const NOT_ENOUGH_MEMORY: u32 = 8;
    pub const NOT_SAME_DEVICE: u32 = 17;
    pub const NO_MORE_FILES: u32 = 18;
    pub const WRITE_PROTECT: u32 = 19;
    pub const GEN_FAILURE: u32 = 31;
    pub const SHARING_VIOLATION: u32 = 32;
    pub const HANDLE_EOF: u32 = 38;
    pub const NOT_SUPPORTED: u32 = 50;
    pub const FILE_EXISTS: u32 = 80;
    pub const INVALID_PARAMETER: u32 = 87;
    pub const DISK_FULL: u32 = 112;
    pub const INSUFFICIENT_BUFFER: u32 = 122;
    pub const INVALID_NAME: u32 = 123;
    pub const MOD_NOT_FOUND: u32 = 126;
    pub const NEGATIVE_SEEK: u32 = 131;
    pub const DIR_NOT_EMPTY: u32 = 145;
    pub const BUSY: u32 = 170;
    pub const ALREADY_EXISTS: u32 = 183;
    pub const FILENAME_EXCED_RANGE: u32 = 206;
    pub const FILE_TOO_LARGE: u32 = 223;
    pub const WAIT_TIMEOUT: u32 = 258;
    pub const DIRECTORY: u32 = 267;
    pub const ABANDONED_WAIT_0: u32 = 735;
    pub const OPERATION_ABORTED: u32 = 995;
    pub const IO_INCOMPLETE: u32 = 996;
    pub const IO_PENDING: u32 = 997;
    pub const NOACCESS: u32 = 998;
    pub const IO_DEVICE: u32 = 1117;
    pub const REQUEST_ABORTED: u32 = 1235;
    pub const CANT_RESOLVE_FILENAME: u32 = 1921;
}

/// NTSTATUS values stored in OVERLAPPED.Internal / completion packets.
#[allow(dead_code)]
pub mod nt {
    pub const SUCCESS: u32 = 0;
    pub const PENDING: u32 = 0x103;
    pub const INVALID_HANDLE: u32 = 0xC000_0008;
    pub const INVALID_PARAMETER: u32 = 0xC000_000D;
    pub const INVALID_DEVICE_REQUEST: u32 = 0xC000_0010;
    pub const END_OF_FILE: u32 = 0xC000_0011;
    pub const ACCESS_DENIED: u32 = 0xC000_0022;
    pub const DISK_FULL: u32 = 0xC000_007F;
    pub const CANCELLED: u32 = 0xC000_0120;
    pub const UNSUCCESSFUL: u32 = 0xC000_0001;
}

// Access rights.
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_EXECUTE: u32 = 0x2000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
const FILE_READ_DATA: u32 = 0x1;
const FILE_WRITE_DATA: u32 = 0x2;
const FILE_APPEND_DATA: u32 = 0x4;
const FILE_WRITE_EA: u32 = 0x10;
const FILE_EXECUTE: u32 = 0x20;
const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
const DELETE: u32 = 0x1_0000;
const WRITE_DAC: u32 = 0x4_0000;
const WRITE_OWNER: u32 = 0x8_0000;

// Creation dispositions.
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

// Flags.
const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

// Attributes.
pub const FILE_ATTRIBUTE_READONLY: u32 = 0x1;
pub const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
pub const FILE_ATTRIBUTE_SYSTEM: u32 = 0x4;
pub const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
pub const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x20;
pub const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// The one place host errno values become Win32 error codes.
pub fn errno_to_win32(e: i32) -> u32 {
    use err::*;
    match e {
        0 => SUCCESS,
        libc::ENOENT => FILE_NOT_FOUND,
        libc::ENOTDIR => PATH_NOT_FOUND,
        libc::EACCES | libc::EPERM | libc::EISDIR => ACCESS_DENIED,
        libc::EEXIST => FILE_EXISTS,
        libc::ENOTEMPTY => DIR_NOT_EMPTY,
        libc::ENOSPC | libc::EDQUOT => DISK_FULL,
        libc::EBADF => INVALID_HANDLE,
        libc::EINVAL | libc::ESPIPE => INVALID_PARAMETER,
        libc::EMFILE | libc::ENFILE => TOO_MANY_OPEN_FILES,
        libc::ENAMETOOLONG => FILENAME_EXCED_RANGE,
        libc::EROFS => WRITE_PROTECT,
        libc::EXDEV => NOT_SAME_DEVICE,
        libc::EBUSY => BUSY,
        libc::ETXTBSY => SHARING_VIOLATION,
        libc::ELOOP => CANT_RESOLVE_FILENAME,
        libc::EIO => IO_DEVICE,
        libc::ENOMEM => NOT_ENOUGH_MEMORY,
        libc::EFBIG => FILE_TOO_LARGE,
        libc::ENOTSUP | libc::EOPNOTSUPP => NOT_SUPPORTED,
        _ => GEN_FAILURE,
    }
}

fn io_code(e: &std::io::Error) -> u32 {
    e.raw_os_error()
        .map(errno_to_win32)
        .unwrap_or(err::GEN_FAILURE)
}

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Win32 error for a missing path: FILE_NOT_FOUND if the parent directory exists, else PATH_NOT_FOUND.
fn not_found(host: &Path) -> u32 {
    if host.parent().is_some_and(|p| p.is_dir()) {
        err::FILE_NOT_FOUND
    } else {
        err::PATH_NOT_FOUND
    }
}

/// errno from an operation on `host`, with ENOENT refined into FILE/PATH_NOT_FOUND.
fn path_errno(e: i32, host: &Path) -> u32 {
    if e == libc::ENOENT {
        not_found(host)
    } else {
        errno_to_win32(e)
    }
}

pub fn win32_to_nt(e: u32) -> u32 {
    match e {
        err::SUCCESS => nt::SUCCESS,
        err::HANDLE_EOF => nt::END_OF_FILE,
        err::ACCESS_DENIED => nt::ACCESS_DENIED,
        err::INVALID_PARAMETER => nt::INVALID_PARAMETER,
        err::DISK_FULL => nt::DISK_FULL,
        err::INVALID_HANDLE => nt::INVALID_HANDLE,
        err::OPERATION_ABORTED => nt::CANCELLED,
        err::INVALID_FUNCTION => nt::INVALID_DEVICE_REQUEST,
        e => 0xC007_0000 | (e & 0xFFFF), // FACILITY_NTWIN32
    }
}

pub fn nt_to_win32(s: u32) -> u32 {
    match s {
        nt::SUCCESS => err::SUCCESS,
        nt::PENDING => err::IO_PENDING,
        nt::END_OF_FILE => err::HANDLE_EOF,
        nt::ACCESS_DENIED => err::ACCESS_DENIED,
        nt::INVALID_PARAMETER => err::INVALID_PARAMETER,
        nt::DISK_FULL => err::DISK_FULL,
        nt::INVALID_HANDLE => err::INVALID_HANDLE,
        nt::CANCELLED => err::OPERATION_ABORTED,
        nt::INVALID_DEVICE_REQUEST => err::INVALID_FUNCTION,
        s if s & 0xFFFF_0000 == 0xC007_0000 => s & 0xFFFF,
        s if (s as i32) >= 0 => err::SUCCESS,
        _ => err::GEN_FAILURE,
    }
}

fn fail<T>(code: u32, ret: T) -> T {
    teb::set_last_error(code);
    ret
}

fn log_once(flag: &AtomicBool, msg: impl FnOnce() -> String) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("[xhost] {}", msg());
    }
}

// ---------------------------------------------------------------------------------------------
// Paths, stat, the game-folder guard
// ---------------------------------------------------------------------------------------------

fn cpath(p: &Path) -> CString {
    // Guest strings end at the first NUL, so an interior NUL cannot occur; be defensive anyway.
    CString::new(p.as_os_str().as_bytes()).unwrap_or_default()
}

fn stat_path(p: &Path) -> Result<libc::stat, i32> {
    let c = cpath(p);
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::stat(c.as_ptr(), &mut st) } == 0 {
        Ok(st)
    } else {
        Err(last_errno())
    }
}

fn lstat_path(p: &Path) -> Result<libc::stat, i32> {
    let c = cpath(p);
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::lstat(c.as_ptr(), &mut st) } == 0 {
        Ok(st)
    } else {
        Err(last_errno())
    }
}

fn fstat_fd(fd: i32) -> Result<libc::stat, i32> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } == 0 {
        Ok(st)
    } else {
        Err(last_errno())
    }
}

fn is_dir(st: &libc::stat) -> bool {
    st.st_mode & libc::S_IFMT == libc::S_IFDIR
}

fn is_readonly(st: &libc::stat) -> bool {
    st.st_mode & 0o222 == 0
}

/// Windows attributes for a host stat result.
pub fn attributes_of(st: &libc::stat) -> u32 {
    let mut a = if is_dir(st) {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_ARCHIVE
    };
    if is_readonly(st) {
        a |= FILE_ATTRIBUTE_READONLY;
    }
    a
}

/// Creation, last-access, last-write FILETIMEs.
pub fn times_of(st: &libc::stat) -> (u64, u64, u64) {
    (
        time::unix_to_filetime(st.st_birthtime, st.st_birthtime_nsec),
        time::unix_to_filetime(st.st_atime, st.st_atime_nsec),
        time::unix_to_filetime(st.st_mtime, st.st_mtime_nsec),
    )
}

/// Case-insensitive `Path::starts_with` (the data volume is case-insensitive).
fn ci_starts_with(p: &Path, base: &Path) -> bool {
    let mut pc = p.components();
    for b in base.components() {
        match pc.next() {
            Some(c)
                if c.as_os_str().to_string_lossy().to_lowercase()
                    == b.as_os_str().to_string_lossy().to_lowercase() => {}
            _ => return false,
        }
    }
    true
}

/// Absolute path with every symlink in it resolved, also for paths that do not exist yet
/// (the longest existing prefix is canonicalized, dangling links are followed by hand).
fn resolve(p: &Path) -> PathBuf {
    fn go(p: &Path, depth: u32) -> PathBuf {
        let p = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        let mut cur = p.clone();
        let mut rest: Vec<std::ffi::OsString> = Vec::new();
        loop {
            if let Ok(c) = std::fs::canonicalize(&cur) {
                let mut out = c;
                for r in rest.iter().rev() {
                    out.push(r);
                }
                return out;
            }
            if depth < 8
                && let Ok(target) = std::fs::read_link(&cur)
            {
                let t = match cur.parent() {
                    Some(par) if target.is_relative() => par.join(target),
                    _ => target,
                };
                let mut out = go(&t, depth + 1);
                for r in rest.iter().rev() {
                    out.push(r);
                }
                return out;
            }
            match (cur.parent(), cur.file_name()) {
                (Some(par), Some(n)) => {
                    rest.push(n.to_os_string());
                    cur = par.to_path_buf();
                }
                _ => return p,
            }
        }
    }
    go(p, 0)
}

struct Roots {
    game: PathBuf,
    state: PathBuf,
    game_state: PathBuf,
}

fn roots() -> &'static Roots {
    static R: OnceLock<Roots> = OnceLock::new();
    R.get_or_init(|| {
        let game = resolve(crate::module::game_dir());
        Roots {
            game_state: game.join("xhost-state"),
            state: resolve(paths::state_dir()),
            game,
        }
    })
}

/// True if `host` lies inside the game folder and outside its state directory.
fn pristine(host: &Path) -> bool {
    let r = roots();
    let p = resolve(host);
    ci_starts_with(&p, &r.game)
        && !ci_starts_with(&p, &r.state)
        && !ci_starts_with(&p, &r.game_state)
}

static DENY_LOGGED: AtomicBool = AtomicBool::new(false);

/// If `host` is in the pristine game folder: log once, set ERROR_ACCESS_DENIED and return true.
fn deny_if_pristine(host: &Path, op: &str) -> bool {
    if !pristine(host) {
        return false;
    }
    log_once(&DENY_LOGGED, || {
        format!(
            "file: refusing to modify the game folder ({op} {}); later refusals are not logged",
            host.display()
        )
    });
    teb::set_last_error(err::ACCESS_DENIED);
    true
}

/// Host path of the root of the drive a guest path names (`X:\`, or the current directory's drive).
fn drive_root(guest: &str) -> PathBuf {
    let b = guest.as_bytes();
    if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
        paths::to_host(&format!("{}:\\", b[0] as char))
    } else {
        paths::to_host("G:\\")
    }
}

fn is_drive_root(guest: &str, host: &Path) -> bool {
    let root = drive_root(guest);
    host == root
}

unsafe fn guest_wpath(p: *const u16) -> String {
    unsafe { util::wstr(p) }
}

// ---------------------------------------------------------------------------------------------
// File objects
// ---------------------------------------------------------------------------------------------

pub(crate) enum Kind {
    Disk(File),
    Dir(File),
    /// Host console: fd 0, 1 or 2.
    Console(i32),
    /// `NUL`: reads hit EOF, writes are discarded.
    Null,
}

pub(crate) struct FileObj {
    kind: Kind,
    host: PathBuf,
    can_read: bool,
    can_write: bool,
    /// FILE_APPEND_DATA without FILE_WRITE_DATA: every write goes to the end.
    append_only: bool,
    write_attrs: bool,
    overlapped: bool,
    pos: Mutex<u64>,
    delete_on_close: bool,
    port: Mutex<Option<(Arc<iocp::PortInner>, u64)>>,
}

impl KObject for FileObj {
    fn type_name(&self) -> &'static str {
        "File"
    }
}

impl Drop for FileObj {
    // Drop rather than on_close: an overlapped operation in flight keeps the object alive
    // past the last CloseHandle, and Windows deletes the file only after that, too.
    fn drop(&mut self) {
        if self.delete_on_close {
            let r = match self.kind {
                Kind::Dir(_) => std::fs::remove_dir(&self.host),
                _ => std::fs::remove_file(&self.host),
            };
            if let Err(e) = r {
                eprintln!(
                    "[xhost] file: delete-on-close of {} failed: {e}",
                    self.host.display()
                );
            }
        }
    }
}

impl FileObj {
    fn console(fd: i32) -> FileObj {
        FileObj {
            kind: Kind::Console(fd),
            host: PathBuf::new(),
            can_read: fd == 0,
            can_write: fd != 0,
            append_only: false,
            write_attrs: false,
            overlapped: false,
            pos: Mutex::new(0),
            delete_on_close: false,
            port: Mutex::new(None),
        }
    }

    fn fd(&self) -> Option<i32> {
        match &self.kind {
            Kind::Disk(f) | Kind::Dir(f) => Some(f.as_raw_fd()),
            _ => None,
        }
    }

    fn stat(&self) -> Result<libc::stat, u32> {
        match self.fd() {
            Some(fd) => fstat_fd(fd).map_err(errno_to_win32),
            None => Err(err::INVALID_FUNCTION),
        }
    }

    fn size(&self) -> Result<u64, u32> {
        match &self.kind {
            Kind::Disk(_) | Kind::Dir(_) => self.stat().map(|s| s.st_size as u64),
            Kind::Null => Ok(0),
            Kind::Console(_) => Err(err::INVALID_FUNCTION),
        }
    }

    /// Read up to `n` bytes at `off`. Ok(0) for `n > 0` on a disk file means end of file.
    fn read_at(&self, buf: usize, n: u32, off: u64) -> Result<u32, u32> {
        if n == 0 {
            return Ok(0);
        }
        // (`XH_TRACK_LOADS`: the kernel does not fault into the trap's read-only pages.)
        crate::services::memory::track::open(buf, n as usize);
        let dst = unsafe { std::slice::from_raw_parts_mut(buf as *mut u8, n as usize) };
        match &self.kind {
            Kind::Disk(f) => {
                let mut done = 0usize;
                while done < dst.len() {
                    match f.read_at(&mut dst[done..], off + done as u64) {
                        Ok(0) => break,
                        Ok(k) => done += k,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) if done > 0 => break,
                        Err(e) => return Err(io_code(&e)),
                    }
                }
                Ok(done as u32)
            }
            Kind::Console(fd) => loop {
                let r =
                    unsafe { libc::read(*fd, dst.as_mut_ptr() as *mut libc::c_void, dst.len()) };
                if r >= 0 {
                    return Ok(r as u32);
                }
                let e = last_errno();
                if e != libc::EINTR {
                    return Err(errno_to_win32(e));
                }
            },
            Kind::Null => Ok(0),
            Kind::Dir(_) => Err(err::INVALID_FUNCTION),
        }
    }

    /// Write `n` bytes at `off` (`None` = at the current end of file). Returns (written, end offset).
    fn write_at(&self, buf: usize, n: u32, off: Option<u64>) -> Result<(u32, u64), u32> {
        let src = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(buf as *const u8, n as usize) }
        };
        match &self.kind {
            Kind::Disk(f) => {
                let off = match off {
                    Some(o) => o,
                    None => self.size()?,
                };
                if src.is_empty() {
                    return Ok((0, off));
                }
                let mut done = 0usize;
                while done < src.len() {
                    match f.write_at(&src[done..], off + done as u64) {
                        Ok(0) => return Err(err::DISK_FULL),
                        Ok(k) => done += k,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(io_code(&e)),
                    }
                }
                Ok((done as u32, off + done as u64))
            }
            Kind::Console(fd) => {
                let mut done = 0usize;
                while done < src.len() {
                    let r = unsafe {
                        libc::write(
                            *fd,
                            src[done..].as_ptr() as *const libc::c_void,
                            src.len() - done,
                        )
                    };
                    if r < 0 {
                        let e = last_errno();
                        if e == libc::EINTR {
                            continue;
                        }
                        return Err(errno_to_win32(e));
                    }
                    done += r as usize;
                }
                Ok((done as u32, 0))
            }
            Kind::Null => Ok((n, 0)),
            Kind::Dir(_) => Err(err::INVALID_FUNCTION),
        }
    }
}

/// Look up a file handle, setting ERROR_INVALID_HANDLE if it is not one.
fn file(h: u64) -> Option<Arc<FileObj>> {
    let f = handles::get_as::<FileObj>(h);
    if f.is_none() {
        teb::set_last_error(err::INVALID_HANDLE);
    }
    f
}

/// Console handles for GetStdHandle (owned elsewhere): STD_INPUT_HANDLE (-10), STD_OUTPUT_HANDLE (-11),
/// STD_ERROR_HANDLE (-12). The objects are created on first use and live for the process.
pub fn std_handle(which: u32) -> u64 {
    static H: OnceLock<[u64; 3]> = OnceLock::new();
    let hs = H.get_or_init(|| [0, 1, 2].map(|fd| handles::insert(Arc::new(FileObj::console(fd)))));
    match which as i32 {
        -10 => hs[0],
        -11 => hs[1],
        -12 => hs[2],
        _ => INVALID_HANDLE_VALUE,
    }
}

/// `SetStdHandle` overrides, indexed like `STD_INPUT_HANDLE`, `STD_OUTPUT_HANDLE`, `STD_ERROR_HANDLE`.
static STD_OVERRIDES: Mutex<[Option<u64>; 3]> = Mutex::new([None; 3]);

fn std_index(which: u32) -> Option<usize> {
    match which as i32 {
        -10 => Some(0),
        -11 => Some(1),
        -12 => Some(2),
        _ => None,
    }
}

guest_fn! {
    /// The handle `SetStdHandle` stored, else the console's. A bad id is INVALID_HANDLE_VALUE
    /// with ERROR_INVALID_HANDLE.
    fn GetStdHandle(which: u32) -> u64 {
        let Some(i) = std_index(which) else {
            teb::set_last_error(err::INVALID_HANDLE);
            return INVALID_HANDLE_VALUE;
        };
        let stored = STD_OVERRIDES.lock().unwrap_or_else(|e| e.into_inner())[i];
        stored.unwrap_or_else(|| std_handle(which))
    }
}

guest_fn! {
    /// Like Windows, stores any value (an invalid handle is only found when it is used).
    fn SetStdHandle(which: u32, handle: u64) -> i32 {
        let Some(i) = std_index(which) else {
            teb::set_last_error(err::INVALID_HANDLE);
            return 0;
        };
        STD_OVERRIDES.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(handle);
        1
    }
}

const FILE_TYPE_UNKNOWN: u32 = 0;
const FILE_TYPE_DISK: u32 = 1;
const FILE_TYPE_CHAR: u32 = 2;

guest_fn! {
    /// Files and directories are DISK; the console and `NUL` are CHAR. Anything that is not
    /// a file handle is UNKNOWN with ERROR_INVALID_HANDLE.
    fn GetFileType(h: u64) -> u32 {
        match file(h) {
            Some(f) => match f.kind {
                Kind::Disk(_) | Kind::Dir(_) => FILE_TYPE_DISK,
                Kind::Console(_) | Kind::Null => FILE_TYPE_CHAR,
            },
            None => FILE_TYPE_UNKNOWN,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// CreateFile
// ---------------------------------------------------------------------------------------------

enum Special {
    Null,
    Con(i32),
    Con2,
    Pipe,
    Device,
}

fn special_name(guest: &str) -> Option<Special> {
    let g = guest.replace('/', "\\");
    let lower = g.to_ascii_lowercase();
    if lower.starts_with("\\\\.\\pipe\\") || lower.starts_with("\\\\?\\pipe\\") {
        return Some(Special::Pipe);
    }
    let last = g
        .rsplit('\\')
        .next()
        .unwrap_or(&g)
        .trim_end_matches([' ', '.'])
        .to_ascii_uppercase();
    match last.as_str() {
        "NUL" => return Some(Special::Null),
        "CONIN$" => return Some(Special::Con(0)),
        "CONOUT$" => return Some(Special::Con(1)),
        "CON" => return Some(Special::Con2),
        _ => {}
    }
    if let Some(rest) = lower.strip_prefix("\\\\.\\") {
        let b = rest.as_bytes();
        let drive_path = b.len() >= 2
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && (b.len() == 2 || b[2] == b'\\');
        if !drive_path || b.len() == 2 {
            return Some(Special::Device);
        }
    }
    None
}

static PIPE_LOGGED: AtomicBool = AtomicBool::new(false);
static DEVICE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Common body of CreateFileW / CreateFileA / CreateFile2.
fn create_file(guest: &str, access: u32, disposition: u32, attrs: u32, flags: u32) -> u64 {
    const BAD: u64 = INVALID_HANDLE_VALUE;
    if guest.is_empty() {
        return fail(err::PATH_NOT_FOUND, BAD);
    }
    if !(CREATE_NEW..=TRUNCATE_EXISTING).contains(&disposition) {
        return fail(err::INVALID_PARAMETER, BAD);
    }

    // Effective rights.
    let mut access = access;
    if access & MAXIMUM_ALLOWED != 0 {
        access |= GENERIC_READ;
    }
    if flags & FILE_FLAG_DELETE_ON_CLOSE != 0 {
        access |= DELETE;
    }
    let all = access & GENERIC_ALL != 0;
    let can_read =
        all || access & (GENERIC_READ | GENERIC_EXECUTE | FILE_READ_DATA | FILE_EXECUTE) != 0;
    let write_data = all || access & (GENERIC_WRITE | FILE_WRITE_DATA) != 0;
    let append = all || access & (GENERIC_WRITE | FILE_APPEND_DATA) != 0;
    let can_write = write_data || append;
    let write_attrs = all || access & (GENERIC_WRITE | FILE_WRITE_ATTRIBUTES | FILE_WRITE_EA) != 0;
    let modifying_rights =
        can_write || write_attrs || access & (DELETE | WRITE_DAC | WRITE_OWNER) != 0;

    if disposition == TRUNCATE_EXISTING && !write_data {
        return fail(err::INVALID_PARAMETER, BAD);
    }

    match special_name(guest) {
        Some(Special::Pipe) => {
            log_once(&PIPE_LOGGED, || {
                format!("STUB CreateFile: named pipes are not supported ({guest})")
            });
            return fail(err::NOT_SUPPORTED, BAD);
        }
        Some(Special::Device) => {
            log_once(&DEVICE_LOGGED, || {
                format!("STUB CreateFile: device paths are not supported ({guest})")
            });
            return fail(err::FILE_NOT_FOUND, BAD);
        }
        Some(Special::Null) => {
            let o = FileObj {
                kind: Kind::Null,
                host: PathBuf::new(),
                can_read,
                can_write,
                append_only: false,
                write_attrs: false,
                overlapped: false,
                pos: Mutex::new(0),
                delete_on_close: false,
                port: Mutex::new(None),
            };
            teb::set_last_error(0);
            return handles::insert(Arc::new(o));
        }
        Some(Special::Con(fd)) => {
            teb::set_last_error(0);
            return handles::insert(Arc::new(FileObj::console(fd)));
        }
        Some(Special::Con2) => {
            teb::set_last_error(0);
            let fd = if can_write && !can_read { 1 } else { 0 };
            return handles::insert(Arc::new(FileObj::console(fd)));
        }
        None => {}
    }

    let host = paths::to_host(guest);
    let existing = match stat_path(&host) {
        Ok(st) => Some(st),
        Err(libc::ENOENT) => None,
        Err(e) => return fail(path_errno(e, &host), BAD),
    };
    let truncating = matches!(disposition, CREATE_ALWAYS | TRUNCATE_EXISTING);

    let mut last_error = 0;
    let kind = match existing {
        Some(st) if is_dir(&st) => {
            match disposition {
                CREATE_NEW => return fail(err::FILE_EXISTS, BAD),
                CREATE_ALWAYS | TRUNCATE_EXISTING => return fail(err::ACCESS_DENIED, BAD),
                _ => {}
            }
            if flags & FILE_FLAG_BACKUP_SEMANTICS == 0 {
                return fail(err::ACCESS_DENIED, BAD);
            }
            if modifying_rights && deny_if_pristine(&host, "open directory for modification") {
                return BAD;
            }
            if disposition == OPEN_ALWAYS {
                last_error = err::ALREADY_EXISTS;
            }
            match File::open(&host) {
                Ok(f) => Kind::Dir(f),
                Err(e) => return fail(io_code(&e), BAD),
            }
        }
        _ => {
            match (existing.is_some(), disposition) {
                (true, CREATE_NEW) => return fail(err::FILE_EXISTS, BAD),
                (false, OPEN_EXISTING | TRUNCATE_EXISTING) => return fail(not_found(&host), BAD),
                (true, CREATE_ALWAYS | OPEN_ALWAYS) => last_error = err::ALREADY_EXISTS,
                _ => {}
            }
            let creating = existing.is_none();
            if (creating || truncating || modifying_rights)
                && deny_if_pristine(&host, "open for writing")
            {
                return BAD;
            }
            let host_write = can_write || truncating;
            let host_read = can_read || !host_write;
            let mut oflags = match (host_read, host_write) {
                (true, true) => libc::O_RDWR,
                (false, true) => libc::O_WRONLY,
                _ => libc::O_RDONLY,
            } | libc::O_CLOEXEC;
            oflags |= match disposition {
                CREATE_NEW => libc::O_CREAT | libc::O_EXCL,
                CREATE_ALWAYS => libc::O_CREAT | libc::O_TRUNC,
                OPEN_ALWAYS => libc::O_CREAT,
                TRUNCATE_EXISTING => libc::O_TRUNC,
                _ => 0,
            };
            let mode: libc::c_uint = if creating && attrs & FILE_ATTRIBUTE_READONLY != 0 {
                0o444
            } else {
                0o666
            };
            let c = cpath(&host);
            let fd = unsafe { libc::open(c.as_ptr(), oflags, mode) };
            if fd < 0 {
                let e = last_errno();
                let code = match e {
                    libc::EEXIST => err::FILE_EXISTS,
                    libc::EISDIR => err::ACCESS_DENIED,
                    e => path_errno(e, &host),
                };
                return fail(code, BAD);
            }
            let nocache_rpf = !host_write
                && dstorage_nocache()
                && host
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("rpf"));
            unsafe {
                if flags & FILE_FLAG_NO_BUFFERING != 0 || nocache_rpf {
                    libc::fcntl(fd, libc::F_NOCACHE, 1);
                }
                if nocache_rpf {
                    libc::fcntl(fd, libc::F_RDAHEAD, 0);
                } else if flags & FILE_FLAG_SEQUENTIAL_SCAN != 0 {
                    libc::fcntl(fd, libc::F_RDAHEAD, 1);
                } else if flags & FILE_FLAG_RANDOM_ACCESS != 0 {
                    libc::fcntl(fd, libc::F_RDAHEAD, 0);
                }
            }
            Kind::Disk(unsafe { File::from_raw_fd(fd) })
        }
    };

    let overlapped = flags & FILE_FLAG_OVERLAPPED != 0 && matches!(kind, Kind::Disk(_));
    let obj = FileObj {
        kind,
        host,
        can_read,
        can_write,
        append_only: append && !write_data,
        write_attrs,
        overlapped,
        pos: Mutex::new(0),
        delete_on_close: flags & FILE_FLAG_DELETE_ON_CLOSE != 0,
        port: Mutex::new(None),
    };
    let h = handles::insert(Arc::new(obj));
    teb::set_last_error(last_error);
    h
}

guest_fn! {
    fn CreateFileW(name: *const u16, access: u32, _share: u32, _sa: u64, disposition: u32, flags_attrs: u32, _template: u64) -> u64 {
        let g = unsafe { guest_wpath(name) };
        note_failed_open(&g, create_file(&g, access, disposition, flags_attrs & 0xFFFF, flags_attrs & 0xFFFF_0000))
    }
}

guest_fn! {
    fn CreateFileA(name: *const u8, access: u32, _share: u32, _sa: u64, disposition: u32, flags_attrs: u32, _template: u64) -> u64 {
        let g = unsafe { util::cstr(name) };
        note_failed_open(&g, create_file(&g, access, disposition, flags_attrs & 0xFFFF, flags_attrs & 0xFFFF_0000))
    }
}

/// CREATEFILE2_EXTENDED_PARAMETERS
#[repr(C)]
pub struct CreateFile2Params {
    size: u32,
    attributes: u32,
    flags: u32,
    security_qos: u32,
    sa: u64,
    template: u64,
}

guest_fn! {
    fn CreateFile2(name: *const u16, access: u32, _share: u32, disposition: u32, params: *const CreateFile2Params) -> u64 {
        let g = unsafe { guest_wpath(name) };
        let (attrs, flags) = if params.is_null() {
            (0, 0)
        } else {
            let p = unsafe { params.read_unaligned() };
            if (p.size as usize) < std::mem::size_of::<CreateFile2Params>() {
                return fail(err::INVALID_PARAMETER, INVALID_HANDLE_VALUE);
            }
            (p.attributes, p.flags)
        };
        note_failed_open(&g, create_file(&g, access, disposition, attrs, flags))
    }
}

/// Every distinct path the title fails to open is said once, with the error
/// it gets (a missing data file shows here, not only as a title fallback).
fn note_failed_open(path: &str, handle: u64) -> u64 {
    if handle == INVALID_HANDLE_VALUE {
        static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen
            .get_or_insert_with(Default::default)
            .insert(path.to_owned())
        {
            eprintln!(
                "[xhost] file: the title could not open {path:?} (error {})",
                teb::last_error()
            );
        }
    }
    handle
}

// ---------------------------------------------------------------------------------------------
// ReadFile / WriteFile, OVERLAPPED
// ---------------------------------------------------------------------------------------------

/// OVERLAPPED (32 bytes).
#[repr(C)]
pub struct Overlapped {
    pub internal: u64,
    pub internal_high: u64,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: u64,
}

unsafe fn ov_offset(ov: *const Overlapped) -> u64 {
    unsafe {
        let lo = (&raw const (*ov).offset).read_unaligned() as u64;
        let hi = (&raw const (*ov).offset_high).read_unaligned() as u64;
        (hi << 32) | lo
    }
}

unsafe fn ov_event(ov: *const Overlapped) -> u64 {
    unsafe { (&raw const (*ov).h_event).read_unaligned() }
}

pub(crate) unsafe fn ov_status(ov: *const Overlapped) -> u32 {
    unsafe { std::ptr::read_volatile(&raw const (*ov).internal) as u32 }
}

unsafe fn ov_set(ov: *mut Overlapped, status: u32, bytes: u64) {
    unsafe {
        std::ptr::write_volatile(&raw mut (*ov).internal_high, bytes);
        fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*ov).internal, status as u64);
    }
}

fn event_obj(ev: u64) -> Option<Arc<dyn KObject>> {
    let h = ev & !1;
    if h == 0 { None } else { handles::get(h) }
}

static IO_LOCK: Mutex<()> = Mutex::new(());
static IO_CV: Condvar = Condvar::new();

/// Publish a finished operation: OVERLAPPED status/bytes, the event, the completion port and
/// GetOverlappedResult waiters. `ev` is the hEvent captured when the operation started (the
/// guest may reuse the OVERLAPPED as soon as Internal changes).
unsafe fn complete(f: &FileObj, ov: *mut Overlapped, ev: u64, status: u32, bytes: u32) {
    // Status and event change together under IO_LOCK, so a GetOverlappedResult waiter
    // never observes "complete" before the event the guest associated with it is set.
    let g = IO_LOCK.lock().unwrap();
    unsafe { ov_set(ov, status, bytes as u64) };
    if let Some(e) = event_obj(ev) {
        e.set_signaled();
    }
    IO_CV.notify_all();
    drop(g);
    if ev & 1 == 0 {
        let port = f.port.lock().unwrap().clone();
        if let Some((p, key)) = port {
            p.post(iocp::Packet {
                key,
                overlapped: ov as u64,
                bytes,
                status,
            });
        }
    }
}

/// The worker pool that runs I/O for FILE_FLAG_OVERLAPPED handles.
mod pool {
    use std::sync::{Arc, Mutex, OnceLock, mpsc};
    type Job = Box<dyn FnOnce() + Send>;
    const WORKERS: usize = 8;

    pub fn submit(job: Job) {
        static TX: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();
        let tx = TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Job>();
            let rx = Arc::new(Mutex::new(rx));
            for i in 0..WORKERS {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name(format!("xhost-fileio-{i}"))
                    .spawn(move || {
                        unsafe { crate::teb::setup_thread() };
                        loop {
                            let job = match rx.lock().unwrap().recv() {
                                Ok(j) => j,
                                Err(_) => return,
                            };
                            job();
                        }
                    })
                    .expect("spawn file I/O worker");
            }
            Mutex::new(tx)
        });
        let _ = tx.lock().unwrap().send(job);
    }
}

#[derive(Clone, Copy)]
enum Op {
    Read {
        buf: usize,
        n: u32,
        off: u64,
    },
    Write {
        buf: usize,
        n: u32,
        off: Option<u64>,
    },
}

/// Start an operation on an overlapped handle: always returns FALSE / ERROR_IO_PENDING
/// unless it fails immediately.
unsafe fn start_async(f: Arc<FileObj>, ov: *mut Overlapped, op: Op) -> i32 {
    let ev = unsafe { ov_event(ov) };
    unsafe { ov_set(ov, nt::PENDING, 0) };
    if let Some(e) = event_obj(ev) {
        e.reset_signaled();
    }
    if let Op::Read { n, off, .. } = op
        && n > 0
        && f.size().is_ok_and(|s| off >= s)
    {
        unsafe { ov_set(ov, nt::END_OF_FILE, 0) };
        let _g = IO_LOCK.lock().unwrap();
        IO_CV.notify_all();
        return fail(err::HANDLE_EOF, 0);
    }
    let ovp = ov as usize;
    pool::submit(Box::new(move || {
        let ov = ovp as *mut Overlapped;
        let (status, bytes) = match op {
            Op::Read { buf, n, off } => match f.read_at(buf, n, off) {
                Ok(0) if n > 0 => (nt::END_OF_FILE, 0),
                Ok(k) => (nt::SUCCESS, k),
                Err(e) => (win32_to_nt(e), 0),
            },
            Op::Write { buf, n, off } => match f.write_at(buf, n, off) {
                Ok((k, _)) => (nt::SUCCESS, k),
                Err(e) => (win32_to_nt(e), 0),
            },
        };
        unsafe { complete(&f, ov, ev, status, bytes) };
    }));
    fail(err::IO_PENDING, 0)
}

guest_fn! {
    fn ReadFile(h: u64, buf: *mut u8, n: u32, read: *mut u32, ov: *mut Overlapped) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if !read.is_null() {
            unsafe { read.write_unaligned(0) };
        }
        if !f.can_read {
            return fail(err::ACCESS_DENIED, 0);
        }
        if n > 0 && buf.is_null() {
            return fail(err::NOACCESS, 0);
        }
        if read.is_null() && ov.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        if f.overlapped {
            if ov.is_null() {
                return fail(err::INVALID_PARAMETER, 0);
            }
            let off = unsafe { ov_offset(ov) };
            return unsafe { start_async(f, ov, Op::Read { buf: buf as usize, n, off }) };
        }
        // Synchronous handle: serialized like Windows does for FO_SYNCHRONOUS_IO.
        let mut pos = f.pos.lock().unwrap();
        let ev = if ov.is_null() { 0 } else { unsafe { ov_event(ov) } };
        if !ov.is_null()
            && let Some(e) = event_obj(ev)
        {
            e.reset_signaled();
        }
        let off = if ov.is_null() { *pos } else { unsafe { ov_offset(ov) } };
        match f.read_at(buf as usize, n, off) {
            Ok(got) => {
                if matches!(f.kind, Kind::Disk(_)) {
                    *pos = off + got as u64;
                }
                drop(pos);
                if !read.is_null() {
                    unsafe { read.write_unaligned(got) };
                }
                if !ov.is_null() {
                    if got == 0 && n > 0 && matches!(f.kind, Kind::Disk(_)) {
                        // NtReadFile reports STATUS_END_OF_FILE; only the no-OVERLAPPED form maps it to TRUE.
                        unsafe { ov_set(ov, nt::END_OF_FILE, 0) };
                        return fail(err::HANDLE_EOF, 0);
                    }
                    unsafe { complete(&f, ov, ev, nt::SUCCESS, got) };
                }
                1
            }
            Err(e) => {
                drop(pos);
                if !ov.is_null() {
                    unsafe { ov_set(ov, win32_to_nt(e), 0) };
                }
                fail(e, 0)
            }
        }
    }
}

guest_fn! {
    fn WriteFile(h: u64, buf: *const u8, n: u32, written: *mut u32, ov: *mut Overlapped) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if !written.is_null() {
            unsafe { written.write_unaligned(0) };
        }
        if !f.can_write {
            return fail(err::ACCESS_DENIED, 0);
        }
        if n > 0 && buf.is_null() {
            return fail(err::NOACCESS, 0);
        }
        if written.is_null() && ov.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        // Offset 0xFFFFFFFF:0xFFFFFFFF means "append".
        let explicit = |ov: *mut Overlapped| {
            let o = unsafe { ov_offset(ov) };
            if o == u64::MAX || f.append_only { None } else { Some(o) }
        };
        if f.overlapped {
            if ov.is_null() {
                return fail(err::INVALID_PARAMETER, 0);
            }
            let off = explicit(ov);
            return unsafe { start_async(f.clone(), ov, Op::Write { buf: buf as usize, n, off }) };
        }
        let mut pos = f.pos.lock().unwrap();
        let ev = if ov.is_null() { 0 } else { unsafe { ov_event(ov) } };
        if !ov.is_null()
            && let Some(e) = event_obj(ev)
        {
            e.reset_signaled();
        }
        let off = if ov.is_null() {
            if f.append_only { None } else { Some(*pos) }
        } else {
            explicit(ov)
        };
        match f.write_at(buf as usize, n, off) {
            Ok((k, end)) => {
                if matches!(f.kind, Kind::Disk(_)) {
                    *pos = end;
                }
                drop(pos);
                if !written.is_null() {
                    unsafe { written.write_unaligned(k) };
                }
                if !ov.is_null() {
                    unsafe { complete(&f, ov, ev, nt::SUCCESS, k) };
                }
                1
            }
            Err(e) => {
                drop(pos);
                if !ov.is_null() {
                    unsafe { ov_set(ov, win32_to_nt(e), 0) };
                }
                fail(e, 0)
            }
        }
    }
}

/// Shared body of GetOverlappedResult(Ex). `timeout_ms` 0 = poll, INFINITE = wait forever.
unsafe fn overlapped_result(ov: *mut Overlapped, bytes: *mut u32, timeout_ms: u32) -> i32 {
    if ov.is_null() {
        return fail(err::INVALID_PARAMETER, 0);
    }
    if unsafe { ov_status(ov) } == nt::PENDING {
        if timeout_ms == 0 {
            return fail(err::IO_INCOMPLETE, 0);
        }
        let deadline = (timeout_ms != handles::INFINITE)
            .then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
        let mut g = IO_LOCK.lock().unwrap();
        while unsafe { ov_status(ov) } == nt::PENDING {
            match deadline {
                None => g = IO_CV.wait(g).unwrap(),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return fail(err::WAIT_TIMEOUT, 0);
                    }
                    g = IO_CV.wait_timeout(g, d - now).unwrap().0;
                }
            }
        }
    }
    fence(Ordering::Acquire);
    let status = unsafe { ov_status(ov) };
    let n = unsafe { std::ptr::read_volatile(&raw const (*ov).internal_high) } as u32;
    if !bytes.is_null() {
        unsafe { bytes.write_unaligned(n) };
    }
    if (status as i32) < 0 {
        fail(nt_to_win32(status), 0)
    } else {
        1
    }
}

guest_fn! {
    fn GetOverlappedResult(_h: u64, ov: *mut Overlapped, bytes: *mut u32, wait: i32) -> i32 {
        unsafe { overlapped_result(ov, bytes, if wait != 0 { handles::INFINITE } else { 0 }) }
    }
}

guest_fn! {
    fn GetOverlappedResultEx(_h: u64, ov: *mut Overlapped, bytes: *mut u32, timeout_ms: u32, _alertable: i32) -> i32 {
        unsafe { overlapped_result(ov, bytes, timeout_ms) }
    }
}

// ---------------------------------------------------------------------------------------------
// File pointer, size, flush, information
// ---------------------------------------------------------------------------------------------

const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

fn seek(f: &FileObj, dist: i64, method: u32) -> Result<u64, u32> {
    match f.kind {
        Kind::Console(_) => return Err(err::INVALID_FUNCTION),
        Kind::Null => return Ok(0),
        _ => {}
    }
    let mut pos = f.pos.lock().unwrap();
    let base: i128 = match method {
        FILE_BEGIN => 0,
        FILE_CURRENT => *pos as i128,
        FILE_END => f.size()? as i128,
        _ => return Err(err::INVALID_PARAMETER),
    };
    let new = base + dist as i128;
    if new < 0 {
        return Err(err::NEGATIVE_SEEK);
    }
    if new > i64::MAX as i128 {
        return Err(err::INVALID_PARAMETER);
    }
    *pos = new as u64;
    Ok(new as u64)
}

guest_fn! {
    fn SetFilePointer(h: u64, dist_low: i32, dist_high: *mut i32, method: u32) -> u32 {
        const INVALID_SET_FILE_POINTER: u32 = u32::MAX;
        let Some(f) = file(h) else { return INVALID_SET_FILE_POINTER };
        let dist = if dist_high.is_null() {
            dist_low as i64
        } else {
            ((unsafe { dist_high.read_unaligned() } as i64) << 32) | (dist_low as u32 as i64)
        };
        match seek(&f, dist, method) {
            Ok(p) => {
                if !dist_high.is_null() {
                    unsafe { dist_high.write_unaligned((p >> 32) as i32) };
                }
                if p as u32 == INVALID_SET_FILE_POINTER {
                    teb::set_last_error(0);
                }
                p as u32
            }
            Err(e) => fail(e, INVALID_SET_FILE_POINTER),
        }
    }
}

guest_fn! {
    fn SetFilePointerEx(h: u64, dist: i64, new_pos: *mut i64, method: u32) -> i32 {
        let Some(f) = file(h) else { return 0 };
        match seek(&f, dist, method) {
            Ok(p) => {
                if !new_pos.is_null() {
                    unsafe { new_pos.write_unaligned(p as i64) };
                }
                1
            }
            Err(e) => fail(e, 0),
        }
    }
}

guest_fn! {
    fn GetFileSizeEx(h: u64, size: *mut i64) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if size.is_null() {
            return fail(err::NOACCESS, 0);
        }
        match f.size() {
            Ok(s) => {
                unsafe { size.write_unaligned(s as i64) };
                1
            }
            Err(e) => fail(e, 0),
        }
    }
}

guest_fn! {
    fn SetEndOfFile(h: u64) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if !f.can_write {
            return fail(err::ACCESS_DENIED, 0);
        }
        let Kind::Disk(file) = &f.kind else { return fail(err::INVALID_FUNCTION, 0) };
        let pos = *f.pos.lock().unwrap();
        match file.set_len(pos) {
            Ok(()) => 1,
            Err(e) => fail(io_code(&e), 0),
        }
    }
}

guest_fn! {
    fn FlushFileBuffers(h: u64) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if !f.can_write {
            return fail(err::ACCESS_DENIED, 0);
        }
        match &f.kind {
            Kind::Disk(file) | Kind::Dir(file) => match file.sync_all() {
                Ok(()) => 1,
                Err(e) => fail(io_code(&e), 0),
            },
            Kind::Console(_) | Kind::Null => 1,
        }
    }
}

/// BY_HANDLE_FILE_INFORMATION (52 bytes).
#[repr(C)]
pub struct ByHandleFileInformation {
    attributes: u32,
    creation: [u32; 2],
    access: [u32; 2],
    write: [u32; 2],
    volume_serial: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
}

fn ft(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

guest_fn! {
    fn GetFileInformationByHandle(h: u64, out: *mut ByHandleFileInformation) -> i32 {
        let Some(f) = file(h) else { return 0 };
        if out.is_null() {
            return fail(err::NOACCESS, 0);
        }
        let st = match f.stat() {
            Ok(s) => s,
            Err(e) => return fail(e, 0),
        };
        let (c, a, w) = times_of(&st);
        let size = st.st_size as u64;
        let ino = st.st_ino;
        let info = ByHandleFileInformation {
            attributes: attributes_of(&st),
            creation: ft(c),
            access: ft(a),
            write: ft(w),
            volume_serial: st.st_dev as u32,
            size_high: (size >> 32) as u32,
            size_low: size as u32,
            links: st.st_nlink as u32,
            index_high: (ino >> 32) as u32,
            index_low: ino as u32,
        };
        unsafe { out.write_unaligned(info) };
        1
    }
}

guest_fn! {
    fn GetFileTime(h: u64, creation: *mut u64, access: *mut u64, write: *mut u64) -> i32 {
        let Some(f) = file(h) else { return 0 };
        let st = match f.stat() {
            Ok(s) => s,
            Err(e) => return fail(e, 0),
        };
        let (c, a, w) = times_of(&st);
        for (p, v) in [(creation, c), (access, a), (write, w)] {
            if !p.is_null() {
                unsafe { p.write_unaligned(v) };
            }
        }
        1
    }
}

guest_fn! {
    fn SetFileTime(h: u64, creation: *const u64, access: *const u64, write: *const u64) -> i32 {
        let Some(f) = file(h) else { return 0 };
        let Some(fd) = f.fd() else { return fail(err::INVALID_FUNCTION, 0) };
        if !f.write_attrs && !f.can_write {
            return fail(err::ACCESS_DENIED, 0);
        }
        // NULL, 0 and the "suspend/resume updates" markers (0xFFFFFFFF_FFFFFFFF / _FFFFFFFE) leave a time unchanged.
        let get = |p: *const u64| -> Option<u64> {
            if p.is_null() {
                return None;
            }
            let v = unsafe { p.read_unaligned() };
            if v == 0 || v >= 0xFFFF_FFFF_FFFF_FFFE { None } else { Some(v) }
        };
        let ts = |v: Option<u64>| match v {
            Some(v) => {
                let (s, ns) = time::filetime_to_unix(v);
                libc::timespec { tv_sec: s, tv_nsec: ns }
            }
            None => libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        };
        let (a, w) = (get(access), get(write));
        if a.is_some() || w.is_some() {
            let times = [ts(a), ts(w)];
            if unsafe { libc::futimens(fd, times.as_ptr()) } != 0 {
                return fail(errno_to_win32(last_errno()), 0);
            }
        }
        if let Some(c) = get(creation) {
            let mut al = libc::attrlist {
                bitmapcount: libc::ATTR_BIT_MAP_COUNT,
                reserved: 0,
                commonattr: libc::ATTR_CMN_CRTIME,
                volattr: 0,
                dirattr: 0,
                fileattr: 0,
                forkattr: 0,
            };
            let mut t = ts(Some(c));
            let r = unsafe {
                libc::fsetattrlist(
                    fd,
                    &mut al as *mut _ as *mut libc::c_void,
                    &mut t as *mut _ as *mut libc::c_void,
                    std::mem::size_of::<libc::timespec>(),
                    0,
                )
            };
            if r != 0 {
                return fail(errno_to_win32(last_errno()), 0);
            }
        }
        1
    }
}

// ---------------------------------------------------------------------------------------------
// Path-based attribute queries
// ---------------------------------------------------------------------------------------------

fn path_attributes(guest: &str) -> u32 {
    if guest.is_empty() {
        return fail(err::PATH_NOT_FOUND, INVALID_FILE_ATTRIBUTES);
    }
    let host = paths::to_host(guest);
    match stat_path(&host) {
        Ok(st) => attributes_of(&st),
        Err(e) => fail(path_errno(e, &host), INVALID_FILE_ATTRIBUTES),
    }
}

guest_fn! {
    fn GetFileAttributesW(name: *const u16) -> u32 {
        path_attributes(&unsafe { guest_wpath(name) })
    }
}

guest_fn! {
    fn GetFileAttributesA(name: *const u8) -> u32 {
        path_attributes(&unsafe { util::cstr(name) })
    }
}

/// WIN32_FILE_ATTRIBUTE_DATA (36 bytes).
#[repr(C)]
pub struct FileAttributeData {
    attributes: u32,
    creation: [u32; 2],
    access: [u32; 2],
    write: [u32; 2],
    size_high: u32,
    size_low: u32,
}

guest_fn! {
    fn GetFileAttributesExW(name: *const u16, level: u32, out: *mut FileAttributeData) -> i32 {
        if level != 0 {
            return fail(err::INVALID_PARAMETER, 0); // only GetFileExInfoStandard exists
        }
        if out.is_null() {
            return fail(err::NOACCESS, 0);
        }
        let guest = unsafe { guest_wpath(name) };
        if guest.is_empty() {
            return fail(err::PATH_NOT_FOUND, 0);
        }
        let host = paths::to_host(&guest);
        let st = match stat_path(&host) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &host), 0),
        };
        let (c, a, w) = times_of(&st);
        let size = if is_dir(&st) { 0 } else { st.st_size as u64 };
        let d = FileAttributeData {
            attributes: attributes_of(&st),
            creation: ft(c),
            access: ft(a),
            write: ft(w),
            size_high: (size >> 32) as u32,
            size_low: size as u32,
        };
        unsafe { out.write_unaligned(d) };
        1
    }
}

static ATTR_LOGGED: AtomicBool = AtomicBool::new(false);

guest_fn! {
    fn SetFileAttributesW(name: *const u16, attrs: u32) -> i32 {
        let guest = unsafe { guest_wpath(name) };
        if guest.is_empty() {
            return fail(err::PATH_NOT_FOUND, 0);
        }
        let host = paths::to_host(&guest);
        let st = match stat_path(&host) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &host), 0),
        };
        if deny_if_pristine(&host, "SetFileAttributes") {
            return 0;
        }
        if attrs & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM) != 0 {
            log_once(&ATTR_LOGGED, || "file: SetFileAttributesW keeps only FILE_ATTRIBUTE_READONLY; hidden/system are not stored".into());
        }
        let mode = st.st_mode & 0o7777;
        let new = if attrs & FILE_ATTRIBUTE_READONLY != 0 {
            mode & !0o222
        } else if mode & 0o222 == 0 {
            mode | 0o200
        } else {
            mode
        };
        if new != mode {
            let c = cpath(&host);
            if unsafe { libc::chmod(c.as_ptr(), new as libc::mode_t) } != 0 {
                return fail(errno_to_win32(last_errno()), 0);
            }
        }
        1
    }
}

// ---------------------------------------------------------------------------------------------
// Named pipes (not supported)
// ---------------------------------------------------------------------------------------------

guest_fn! {
    fn SetNamedPipeHandleState(_h: u64, _mode: *mut u32, _max_collection: *mut u32, _timeout: *mut u32) -> i32 {
        log_once(&PIPE_LOGGED, || "STUB SetNamedPipeHandleState: named pipes are not supported".into());
        fail(err::NOT_SUPPORTED, 0)
    }
}

guest_fn! {
    fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> i32 {
        log_once(&PIPE_LOGGED, || "STUB WaitNamedPipeW: named pipes are not supported".into());
        fail(err::NOT_SUPPORTED, 0)
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CreateFileW,
        CreateFileA,
        CreateFile2,
        ReadFile,
        WriteFile,
        GetOverlappedResult,
        GetOverlappedResultEx,
        SetFilePointer,
        SetFilePointerEx,
        GetFileSizeEx,
        SetEndOfFile,
        FlushFileBuffers,
        GetFileInformationByHandle,
        GetFileTime,
        SetFileTime,
        GetFileAttributesW,
        GetFileAttributesA,
        GetFileAttributesExW,
        SetFileAttributesW,
        SetNamedPipeHandleState,
        WaitNamedPipeW,
        GetStdHandle,
        SetStdHandle,
        GetFileType,
    );
    find::register(r);
    iocp::register(r);
    ops::register(r);
    time::register(r);
}
