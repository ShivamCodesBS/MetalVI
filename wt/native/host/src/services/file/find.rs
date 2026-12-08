//! FindFirstFile / FindNextFile / FindClose.
//!
//! The directory listing is snapshotted at FindFirstFile time (sorted case-insensitively, `.`
//! and `..` first for non-root directories, as NTFS returns them); each entry is stat'ed when
//! it is returned. Wildcards: `*` and `?`, case-insensitive, with the DOS rules that `*.*`
//! matches names without a dot and a trailing `.` matches names without an extension.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::{
    attributes_of, err, fail, guest_wpath, is_dir, is_drive_root, lstat_path, path_errno,
    stat_path, times_of,
};
use crate::handles::{self, INVALID_HANDLE_VALUE, KObject};
use crate::registry::Registry;
use crate::{paths, util};

/// WIN32_FIND_DATAW (592 bytes).
#[repr(C)]
pub struct FindDataW {
    pub attributes: u32,
    pub creation: [u32; 2],
    pub access: [u32; 2],
    pub write: [u32; 2],
    pub size_high: u32,
    pub size_low: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub file_name: [u16; 260],
    pub alternate_file_name: [u16; 14],
}
const _: () = assert!(std::mem::size_of::<FindDataW>() == 592);

struct FindObj {
    dir: PathBuf,
    entries: Vec<String>,
    next: Mutex<usize>,
    dirs_only: bool,
}

impl KObject for FindObj {
    fn type_name(&self) -> &'static str {
        "Find"
    }
}

/// Case-insensitive `*` / `?` match.
fn glob(pat: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while n < name.len() {
        if p < pat.len() && (pat[p] == '?' || pat[p] == name[n]) {
            p += 1;
            n += 1;
        } else if p < pat.len() && pat[p] == '*' {
            star = Some(p);
            mark = n;
            p += 1;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            n = mark;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

fn lower(s: &str) -> Vec<char> {
    s.chars().flat_map(|c| c.to_lowercase()).collect()
}

pub fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p = lower(pattern);
    let n = lower(name);
    if glob(&p, &n) {
        return true;
    }
    // DOS compatibility: "x.*" also matches "x"; "x." matches "x" (names without an extension).
    if let Some(stem) = pattern.strip_suffix(".*") {
        return glob(&lower(stem), &n);
    }
    if let Some(stem) = pattern.strip_suffix('.')
        && !name.contains('.')
    {
        return glob(&lower(stem), &n);
    }
    false
}

impl FindObj {
    /// Fill `out` with the next entry that still exists. False when exhausted.
    fn next_into(&self, out: *mut FindDataW) -> bool {
        let mut i = self.next.lock().unwrap();
        while *i < self.entries.len() {
            let name = &self.entries[*i];
            *i += 1;
            let path = match name.as_str() {
                "." => self.dir.clone(),
                ".." => self
                    .dir
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| self.dir.clone()),
                n => self.dir.join(n),
            };
            let Ok(st) = stat_path(&path).or_else(|_| lstat_path(&path)) else {
                continue;
            };
            if self.dirs_only && !is_dir(&st) {
                continue;
            }
            let (c, a, w) = times_of(&st);
            let size = if is_dir(&st) { 0 } else { st.st_size as u64 };
            let mut d = FindDataW {
                attributes: attributes_of(&st),
                creation: [c as u32, (c >> 32) as u32],
                access: [a as u32, (a >> 32) as u32],
                write: [w as u32, (w >> 32) as u32],
                size_high: (size >> 32) as u32,
                size_low: size as u32,
                reserved0: 0,
                reserved1: 0,
                file_name: [0; 260],
                alternate_file_name: [0; 14],
            };
            unsafe { util::write_wstr(d.file_name.as_mut_ptr(), 260, name) };
            unsafe { out.write_unaligned(d) };
            return true;
        }
        false
    }
}

const FIND_EX_INFO_STANDARD: u32 = 0;
const FIND_EX_INFO_BASIC: u32 = 1;
const FIND_EX_SEARCH_NAME_MATCH: u32 = 0;
const FIND_EX_SEARCH_LIMIT_TO_DIRECTORIES: u32 = 1;
const FIND_EX_SEARCH_LIMIT_TO_DEVICES: u32 = 2;

fn find_first(guest: &str, out: *mut FindDataW, dirs_only: bool) -> u64 {
    const BAD: u64 = INVALID_HANDLE_VALUE;
    if out.is_null() {
        return fail(err::NOACCESS, BAD);
    }
    if guest.is_empty() {
        return fail(err::PATH_NOT_FOUND, BAD);
    }
    let g = guest.replace('/', "\\");
    let (dir_part, pattern) = match g.rfind('\\') {
        Some(i) => (&g[..=i], &g[i + 1..]),
        None if g.len() >= 2 && g.as_bytes()[1] == b':' => (&g[..2], &g[2..]),
        None => ("", g.as_str()),
    };
    if dir_part.contains(['*', '?']) {
        return fail(err::INVALID_NAME, BAD);
    }
    if pattern.is_empty() {
        return fail(err::FILE_NOT_FOUND, BAD);
    }
    let dir_guest = if dir_part.is_empty() {
        "G:\\"
    } else {
        dir_part
    };
    let dir = paths::to_host(dir_guest);
    match stat_path(&dir) {
        Ok(st) if is_dir(&st) => {}
        Ok(_) => return fail(err::PATH_NOT_FOUND, BAD),
        Err(e) => return fail(path_errno(e, &dir.join("x")), BAD),
    }
    let rd = match std::fs::read_dir(&dir) {
        Ok(r) => r,
        Err(e) => return fail(super::io_code(&e), BAD),
    };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| wildcard_match(pattern, n))
        .collect();
    names.sort_by_key(|n| n.to_uppercase());
    if !is_drive_root(dir_guest, &dir) {
        for dot in ["..", "."] {
            if wildcard_match(pattern, dot) {
                names.insert(0, dot.to_string());
            }
        }
    }
    let obj = FindObj {
        dir,
        entries: names,
        next: Mutex::new(0),
        dirs_only,
    };
    if !obj.next_into(out) {
        return fail(err::FILE_NOT_FOUND, BAD);
    }
    handles::insert(Arc::new(obj))
}

guest_fn! {
    fn FindFirstFileW(name: *const u16, out: *mut FindDataW) -> u64 {
        find_first(&unsafe { guest_wpath(name) }, out, false)
    }
}

guest_fn! {
    fn FindFirstFileExW(name: *const u16, level: u32, out: *mut FindDataW, search_op: u32, filter: u64, _flags: u32) -> u64 {
        if level != FIND_EX_INFO_STANDARD && level != FIND_EX_INFO_BASIC {
            return fail(err::INVALID_PARAMETER, INVALID_HANDLE_VALUE);
        }
        if filter != 0 {
            return fail(err::INVALID_PARAMETER, INVALID_HANDLE_VALUE);
        }
        let dirs_only = match search_op {
            FIND_EX_SEARCH_NAME_MATCH => false,
            FIND_EX_SEARCH_LIMIT_TO_DIRECTORIES => true,
            FIND_EX_SEARCH_LIMIT_TO_DEVICES => return fail(err::NOT_SUPPORTED, INVALID_HANDLE_VALUE),
            _ => return fail(err::INVALID_PARAMETER, INVALID_HANDLE_VALUE),
        };
        // FindExInfoBasic only omits cAlternateFileName, which is always empty here.
        find_first(&unsafe { guest_wpath(name) }, out, dirs_only)
    }
}

guest_fn! {
    fn FindNextFileW(h: u64, out: *mut FindDataW) -> i32 {
        let Some(f) = handles::get_as::<FindObj>(h) else { return fail(err::INVALID_HANDLE, 0) };
        if out.is_null() {
            return fail(err::NOACCESS, 0);
        }
        if f.next_into(out) { 1 } else { fail(err::NO_MORE_FILES, 0) }
    }
}

guest_fn! {
    fn FindClose(h: u64) -> i32 {
        if handles::get_as::<FindObj>(h).is_none() {
            return fail(err::INVALID_HANDLE, 0);
        }
        handles::close(h);
        1
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        FindFirstFileW,
        FindFirstFileExW,
        FindNextFileW,
        FindClose
    );
}
