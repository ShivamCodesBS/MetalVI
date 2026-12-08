//! Path operations (directories, delete, move, copy, links), volume queries, temp path,
//! module file names and WER file registration.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use super::{
    cpath, deny_if_pristine, err, errno_to_win32, fail, guest_wpath, io_code, is_dir,
    is_drive_root, is_readonly, last_errno, log_once, lstat_path, not_found, path_errno, pristine,
    stat_path,
};
use crate::registry::Registry;
use crate::{module, paths, teb, util};

/// Translate a guest path argument; empty/NULL names are ERROR_PATH_NOT_FOUND.
fn host_of(guest: &str) -> Option<PathBuf> {
    if guest.is_empty() {
        teb::set_last_error(err::PATH_NOT_FOUND);
        None
    } else {
        Some(paths::to_host(guest))
    }
}

guest_fn! {
    fn CreateDirectoryW(name: *const u16, _sa: u64) -> i32 {
        let guest = unsafe { guest_wpath(name) };
        let Some(host) = host_of(&guest) else { return 0 };
        if lstat_path(&host).is_ok() {
            return fail(err::ALREADY_EXISTS, 0);
        }
        if deny_if_pristine(&host, "CreateDirectory") {
            return 0;
        }
        let c = cpath(&host);
        if unsafe { libc::mkdir(c.as_ptr(), 0o777) } != 0 {
            let code = match last_errno() {
                libc::EEXIST => err::ALREADY_EXISTS,
                libc::ENOENT => err::PATH_NOT_FOUND,
                e => errno_to_win32(e),
            };
            return fail(code, 0);
        }
        1
    }
}

guest_fn! {
    fn RemoveDirectoryW(name: *const u16) -> i32 {
        let guest = unsafe { guest_wpath(name) };
        let Some(host) = host_of(&guest) else { return 0 };
        let st = match lstat_path(&host) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &host), 0),
        };
        if !is_dir(&st) {
            return fail(err::DIRECTORY, 0);
        }
        if is_drive_root(&guest, &host) || deny_if_pristine(&host, "RemoveDirectory") {
            return fail(err::ACCESS_DENIED, 0);
        }
        let c = cpath(&host);
        if unsafe { libc::rmdir(c.as_ptr()) } != 0 {
            return fail(path_errno(last_errno(), &host), 0);
        }
        1
    }
}

guest_fn! {
    fn DeleteFileW(name: *const u16) -> i32 {
        let guest = unsafe { guest_wpath(name) };
        let Some(host) = host_of(&guest) else { return 0 };
        let st = match lstat_path(&host) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &host), 0),
        };
        if is_dir(&st) || is_readonly(&st) {
            return fail(err::ACCESS_DENIED, 0);
        }
        if deny_if_pristine(&host, "DeleteFile") {
            return 0;
        }
        let c = cpath(&host);
        if unsafe { libc::unlink(c.as_ptr()) } != 0 {
            return fail(path_errno(last_errno(), &host), 0);
        }
        1
    }
}

const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
const MOVEFILE_COPY_ALLOWED: u32 = 0x2;
const MOVEFILE_DELAY_UNTIL_REBOOT: u32 = 0x4;

static DELAY_LOGGED: AtomicBool = AtomicBool::new(false);

fn same_file(a: &libc::stat, b: &libc::stat) -> bool {
    a.st_dev == b.st_dev && a.st_ino == b.st_ino
}

/// Copy file contents and timestamps (used by CopyFile2 and cross-volume moves).
fn copy_file(src: &Path, dst: &Path) -> Result<(), u32> {
    std::fs::copy(src, dst).map_err(|e| io_code(&e))?;
    if let Ok(m) = std::fs::metadata(src)
        && let Ok(f) = std::fs::OpenOptions::new().write(true).open(dst)
    {
        let mut t = std::fs::FileTimes::new();
        if let Ok(w) = m.modified() {
            t = t.set_modified(w);
        }
        if let Ok(a) = m.accessed() {
            t = t.set_accessed(a);
        }
        let _ = f.set_times(t);
    }
    Ok(())
}

guest_fn! {
    fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32 {
        if flags & MOVEFILE_DELAY_UNTIL_REBOOT != 0 {
            log_once(&DELAY_LOGGED, || "STUB MoveFileExW: MOVEFILE_DELAY_UNTIL_REBOOT is not supported".into());
            return fail(err::NOT_SUPPORTED, 0);
        }
        if dst.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        let (gs, gd) = unsafe { (guest_wpath(src), guest_wpath(dst)) };
        let Some(hs) = host_of(&gs) else { return 0 };
        let Some(hd) = host_of(&gd) else { return 0 };
        let ss = match lstat_path(&hs) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &hs), 0),
        };
        if deny_if_pristine(&hs, "MoveFile (source)") || deny_if_pristine(&hd, "MoveFile (target)") {
            return 0;
        }
        let ds = lstat_path(&hd).ok();
        let case_rename = ds.as_ref().is_some_and(|d| same_file(&ss, d));
        if let Some(d) = ds.as_ref().filter(|_| !case_rename) {
            if flags & MOVEFILE_REPLACE_EXISTING == 0 {
                return fail(err::ALREADY_EXISTS, 0);
            }
            if is_dir(d) || is_dir(&ss) || is_readonly(d) {
                return fail(err::ACCESS_DENIED, 0);
            }
        }
        let (cs, cd) = (cpath(&hs), cpath(&hd));
        let r = if case_rename || flags & MOVEFILE_REPLACE_EXISTING != 0 {
            unsafe { libc::rename(cs.as_ptr(), cd.as_ptr()) }
        } else {
            unsafe { libc::renamex_np(cs.as_ptr(), cd.as_ptr(), libc::RENAME_EXCL) }
        };
        if r == 0 {
            return 1;
        }
        match last_errno() {
            libc::EEXIST => fail(err::ALREADY_EXISTS, 0),
            libc::ENOENT => fail(err::PATH_NOT_FOUND, 0),
            libc::EXDEV if flags & MOVEFILE_COPY_ALLOWED != 0 && !is_dir(&ss) => match copy_file(&hs, &hd) {
                Ok(()) => {
                    let _ = std::fs::remove_file(&hs);
                    1
                }
                Err(e) => fail(e, 0),
            },
            e => fail(errno_to_win32(e), 0),
        }
    }
}

/// COPYFILE2_EXTENDED_PARAMETERS
#[repr(C)]
pub struct CopyFile2Params {
    pub size: u32,
    pub copy_flags: u32,
    pub cancel: *const i32,
    pub progress: u64,
    pub context: u64,
}

const COPY_FILE_FAIL_IF_EXISTS: u32 = 0x1;

fn hresult_from_win32(e: u32) -> i32 {
    if e == 0 {
        0
    } else {
        (0x8007_0000 | (e & 0xFFFF)) as i32
    }
}

static PROGRESS_LOGGED: AtomicBool = AtomicBool::new(false);

fn copy_file2(gs: &str, gd: &str, params: *const CopyFile2Params) -> u32 {
    let mut flags = 0;
    if !params.is_null() {
        let p = unsafe { params.read_unaligned() };
        if (p.size as usize) < std::mem::size_of::<CopyFile2Params>() {
            return err::INVALID_PARAMETER;
        }
        flags = p.copy_flags;
        if !p.cancel.is_null() && unsafe { p.cancel.read_unaligned() } != 0 {
            return err::REQUEST_ABORTED;
        }
        if p.progress != 0 {
            log_once(&PROGRESS_LOGGED, || {
                "file: CopyFile2 progress routines are not called (partial)".into()
            });
        }
    }
    if gs.is_empty() || gd.is_empty() {
        return err::PATH_NOT_FOUND;
    }
    let (hs, hd) = (paths::to_host(gs), paths::to_host(gd));
    let ss = match stat_path(&hs) {
        Ok(s) => s,
        Err(e) => return path_errno(e, &hs),
    };
    if is_dir(&ss) {
        return err::ACCESS_DENIED;
    }
    if pristine(&hd) {
        deny_if_pristine(&hd, "CopyFile (target)");
        return err::ACCESS_DENIED;
    }
    if let Ok(ds) = stat_path(&hd) {
        if flags & COPY_FILE_FAIL_IF_EXISTS != 0 {
            return err::FILE_EXISTS;
        }
        if same_file(&ss, &ds) {
            return err::SHARING_VIOLATION;
        }
        if is_dir(&ds) || is_readonly(&ds) {
            return err::ACCESS_DENIED;
        }
    } else if !hd.parent().is_some_and(|p| p.is_dir()) {
        return err::PATH_NOT_FOUND;
    }
    match copy_file(&hs, &hd) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

guest_fn! {
    fn CopyFile2(src: *const u16, dst: *const u16, params: *const CopyFile2Params) -> i32 {
        let (gs, gd) = unsafe { (guest_wpath(src), guest_wpath(dst)) };
        let e = copy_file2(&gs, &gd, params);
        teb::set_last_error(e);
        hresult_from_win32(e)
    }
}

guest_fn! {
    fn CreateHardLinkW(new: *const u16, existing: *const u16, _sa: u64) -> i32 {
        let (gn, ge) = unsafe { (guest_wpath(new), guest_wpath(existing)) };
        let Some(hn) = host_of(&gn) else { return 0 };
        let Some(he) = host_of(&ge) else { return 0 };
        let st = match lstat_path(&he) {
            Ok(s) => s,
            Err(e) => return fail(path_errno(e, &he), 0),
        };
        if is_dir(&st) {
            return fail(err::ACCESS_DENIED, 0);
        }
        // A hard link to a game file would let later writes through the link modify the dump.
        if deny_if_pristine(&hn, "CreateHardLink") || deny_if_pristine(&he, "CreateHardLink (link to game file)") {
            return 0;
        }
        if lstat_path(&hn).is_ok() {
            return fail(err::ALREADY_EXISTS, 0);
        }
        match std::fs::hard_link(&he, &hn) {
            Ok(()) => 1,
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => fail(not_found(&hn), 0),
            Err(e) => fail(io_code(&e), 0),
        }
    }
}

guest_fn! {
    fn CreateSymbolicLinkW(link: *const u16, target: *const u16, _flags: u32) -> u8 {
        let (gl, gt) = unsafe { (guest_wpath(link), guest_wpath(target)) };
        let Some(hl) = host_of(&gl) else { return 0 };
        if gt.is_empty() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        if deny_if_pristine(&hl, "CreateSymbolicLink") {
            return 0;
        }
        if lstat_path(&hl).is_ok() {
            return fail(err::ALREADY_EXISTS, 0);
        }
        let b = gt.as_bytes();
        let absolute = (b.len() >= 2 && b[1] == b':') || gt.starts_with(['\\', '/']);
        let host_target = if absolute { paths::to_host(&gt) } else { PathBuf::from(gt.replace('\\', "/")) };
        match std::os::unix::fs::symlink(&host_target, &hl) {
            Ok(()) => 1,
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => fail(err::PATH_NOT_FOUND, 0),
            Err(e) => fail(io_code(&e), 0),
        }
    }
}

guest_fn! {
    fn GetDiskFreeSpaceExW(dir: *const u16, free_to_caller: *mut u64, total: *mut u64, total_free: *mut u64) -> i32 {
        let guest = if dir.is_null() { "G:\\".to_string() } else { unsafe { guest_wpath(dir) } };
        let host = paths::to_host(if guest.is_empty() { "G:\\" } else { &guest });
        match stat_path(&host) {
            Ok(st) if !is_dir(&st) => return fail(err::DIRECTORY, 0),
            Ok(_) => {}
            Err(_) => return fail(err::PATH_NOT_FOUND, 0),
        }
        let c = cpath(&host);
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
            return fail(errno_to_win32(last_errno()), 0);
        }
        let unit = s.f_frsize as u64;
        for (p, v) in [(free_to_caller, s.f_bavail as u64 * unit), (total, s.f_blocks as u64 * unit), (total_free, s.f_bfree as u64 * unit)] {
            if !p.is_null() {
                unsafe { p.write_unaligned(v) };
            }
        }
        1
    }
}

guest_fn! {
    fn GetTempPathW(len: u32, buf: *mut u16) -> u32 {
        const TEMP: &str = "T:\\";
        let need = TEMP.len() as u32 + 1;
        if buf.is_null() || len < need {
            return need;
        }
        unsafe { util::write_wstr(buf, len as usize, TEMP) as u32 }
    }
}

/// Guest path of a loaded module (`hmod` 0 = the executable).
fn module_path(hmod: u64) -> Option<String> {
    let m = if hmod == 0 {
        module::main_module()
    } else {
        module::all().into_iter().find(|m| m.base as u64 == hmod)
    }?;
    let p = std::path::absolute(&m.path).unwrap_or_else(|_| m.path.clone());
    let game = std::path::absolute(module::game_dir())
        .unwrap_or_else(|_| module::game_dir().to_path_buf());
    Some(match p.strip_prefix(&game) {
        Ok(rel) => format!("G:\\{}", rel.to_string_lossy().replace('/', "\\")),
        Err(_) => paths::to_guest(&p),
    })
}

/// Shared truncation rule: copy what fits (NUL-terminated); if truncated, return `size`
/// with ERROR_INSUFFICIENT_BUFFER, else the length without the terminator.
fn module_file_name(
    hmod: u64,
    size: u32,
    put: impl FnOnce(&str, usize) -> usize,
    units: impl Fn(&str) -> usize,
) -> u32 {
    let Some(p) = module_path(hmod) else {
        return fail(err::MOD_NOT_FOUND, 0);
    };
    if size == 0 {
        return fail(err::INSUFFICIENT_BUFFER, 0);
    }
    let n = put(&p, size as usize);
    if units(&p) >= size as usize {
        return fail(err::INSUFFICIENT_BUFFER, size);
    }
    n as u32
}

guest_fn! {
    fn GetModuleFileNameW(hmod: u64, buf: *mut u16, size: u32) -> u32 {
        if buf.is_null() && size > 0 {
            return fail(err::NOACCESS, 0);
        }
        module_file_name(hmod, size, |s, cap| unsafe { util::write_wstr(buf, cap, s) }, |s| s.encode_utf16().count())
    }
}

guest_fn! {
    fn GetModuleFileNameA(hmod: u64, buf: *mut u8, size: u32) -> u32 {
        if buf.is_null() && size > 0 {
            return fail(err::NOACCESS, 0);
        }
        module_file_name(hmod, size, |s, cap| unsafe { util::write_cstr(buf, cap, s) }, |s| s.len())
    }
}

static WER_LOGGED: AtomicBool = AtomicBool::new(false);

guest_fn! {
    fn WerRegisterFile(_path: *const u16, _file_type: u32, _flags: u32) -> i32 {
        log_once(&WER_LOGGED, || "STUB WerRegisterFile: there is no Windows Error Reporting on the host".into());
        0x8000_4001u32 as i32 // E_NOTIMPL
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CreateDirectoryW,
        RemoveDirectoryW,
        DeleteFileW,
        MoveFileExW,
        CopyFile2,
        CreateHardLinkW,
        CreateSymbolicLinkW,
        GetDiskFreeSpaceExW,
        GetTempPathW,
        GetModuleFileNameW,
        GetModuleFileNameA,
        WerRegisterFile,
    );
}
