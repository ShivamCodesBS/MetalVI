//! Filesystem calls of the UCRT `filesystem` API set: `_wstat64`, `remove`, `_wremove`,
//! `_wrename`, `_wrmdir`, `_wchdir`. Writes inside the game folder (outside `xhost-state`) are refused.

use super::{
    EACCES, EEXIST, EINVAL, ENOENT, cpath, deny_write, host_errno, is_protected, resolve,
    set_errno, set_guest_cwd,
};
use crate::registry::Registry;
use crate::util;
use std::path::Path;

/// Windows `struct _stat64`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Stat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub st_rdev: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

pub const S_IFDIR: u16 = 0x4000;
pub const S_IFCHR: u16 = 0x2000;
pub const S_IFREG: u16 = 0x8000;
pub const S_IREAD: u16 = 0x0100;
pub const S_IWRITE: u16 = 0x0080;
pub const S_IEXEC: u16 = 0x0040;

/// Stat a host path the way the Windows CRT reports it. `drive_letter` feeds `st_dev`.
pub fn stat_host(p: &Path, drive: u8) -> Result<Stat64, i32> {
    let c = cpath(p);
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::stat(c.as_ptr(), &mut st) } != 0 {
        return Err(host_errno());
    }
    let kind = st.st_mode & libc::S_IFMT;
    let mut mode: u16 = if kind == libc::S_IFDIR {
        S_IFDIR
    } else if kind == libc::S_IFCHR {
        S_IFCHR
    } else {
        S_IFREG
    };
    // Windows reports the owner bits replicated to group and other.
    let mut perm = S_IREAD;
    if st.st_mode & libc::S_IWUSR != 0 {
        perm |= S_IWRITE;
    }
    let ext = p
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if kind == libc::S_IFDIR || matches!(ext.as_str(), "exe" | "com" | "bat" | "cmd") {
        perm |= S_IEXEC;
    }
    mode |= perm | (perm >> 3) | (perm >> 6);
    let dev = drive.to_ascii_uppercase().saturating_sub(b'A') as u32;
    Ok(Stat64 {
        st_dev: dev,
        st_ino: 0,
        st_mode: mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: dev,
        st_size: if kind == libc::S_IFDIR { 0 } else { st.st_size },
        st_atime: st.st_atime,
        st_mtime: st.st_mtime,
        st_ctime: st.st_ctime,
    })
}

fn drive_of(guest: &str) -> u8 {
    let b = guest.as_bytes();
    if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
        b[0]
    } else {
        b'G'
    }
}

pub(super) fn wstat64_impl(path: &str, out: *mut Stat64) -> i32 {
    if path.is_empty() || out.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    match stat_host(&resolve(path), drive_of(path)) {
        Ok(s) => {
            unsafe { out.write_unaligned(s) };
            0
        }
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

fn remove_impl(path: &str) -> i32 {
    if path.is_empty() {
        set_errno(EINVAL);
        return -1;
    }
    let hp = resolve(path);
    if is_protected(&hp) {
        deny_write(&hp);
        return -1;
    }
    match std::fs::symlink_metadata(&hp) {
        Err(_) => {
            set_errno(ENOENT);
            return -1;
        }
        Ok(m) if m.is_dir() => {
            set_errno(EACCES);
            return -1;
        }
        Ok(_) => {}
    }
    if unsafe { libc::unlink(cpath(&hp).as_ptr()) } != 0 {
        set_errno(host_errno());
        return -1;
    }
    0
}

fn rename_impl(old: &str, new: &str) -> i32 {
    if old.is_empty() || new.is_empty() {
        set_errno(EINVAL);
        return -1;
    }
    let (o, n) = (resolve(old), resolve(new));
    for p in [&o, &n] {
        if is_protected(p) {
            deny_write(p);
            return -1;
        }
    }
    if o.symlink_metadata().is_err() {
        set_errno(ENOENT);
        return -1;
    }
    if n.symlink_metadata().is_ok() {
        set_errno(EEXIST);
        return -1;
    }
    if unsafe { libc::rename(cpath(&o).as_ptr(), cpath(&n).as_ptr()) } != 0 {
        set_errno(host_errno());
        return -1;
    }
    0
}

fn rmdir_impl(path: &str) -> i32 {
    let hp = resolve(path);
    if is_protected(&hp) {
        deny_write(&hp);
        return -1;
    }
    if unsafe { libc::rmdir(cpath(&hp).as_ptr()) } != 0 {
        set_errno(host_errno());
        return -1;
    }
    0
}

fn chdir_impl(path: &str) -> i32 {
    let hp = resolve(path);
    if !hp.is_dir() {
        set_errno(ENOENT);
        return -1;
    }
    set_guest_cwd(crate::paths::to_guest(&hp));
    0
}

macro_rules! chk {
    ($p:expr) => {
        if $p.is_null() {
            set_errno(EINVAL);
            return -1;
        }
    };
}

guest_fn! { fn _wstat64(path: *const u16, out: *mut Stat64) -> i32 { chk!(path); wstat64_impl(&unsafe { util::wstr(path) }, out) } }
guest_fn! { fn remove(path: *const u8) -> i32 { chk!(path); remove_impl(&unsafe { util::cstr(path) }) } }
guest_fn! { fn _wremove(path: *const u16) -> i32 { chk!(path); remove_impl(&unsafe { util::wstr(path) }) } }
guest_fn! { fn _wrename(old: *const u16, new: *const u16) -> i32 { chk!(old); chk!(new); rename_impl(&unsafe { util::wstr(old) }, &unsafe { util::wstr(new) }) } }
guest_fn! { fn _wrmdir(path: *const u16) -> i32 { chk!(path); rmdir_impl(&unsafe { util::wstr(path) }) } }
guest_fn! { fn _wchdir(path: *const u16) -> i32 { chk!(path); chdir_impl(&unsafe { util::wstr(path) }) } }

pub fn register(r: &mut Registry) {
    reg!(r, _wstat64, remove, _wremove, _wrename, _wrmdir, _wchdir);
}
