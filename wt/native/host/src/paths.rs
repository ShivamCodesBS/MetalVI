//! Guest (Windows) path <-> host path translation.
//!
//! Drive layout presented to the guest (matches what the console gives a title):
//!   G:\  the installed package (the game folder; also the current directory)
//!   T:\  temporary storage        -> <state>/T
//!   D:\  persistent local storage -> <state>/D
//! Any other drive letter maps to <state>/<letter>. The state directory is
//! `$XH_STATE_DIR`, or `xhost-state` next to the game executable.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static STATE_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn state_dir() -> &'static Path {
    STATE_DIR.get_or_init(|| {
        let d = std::env::var_os("XH_STATE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::module::game_dir().join("xhost-state"));
        for sub in ["T", "D"] {
            let _ = std::fs::create_dir_all(d.join(sub));
        }
        d
    })
}

/// Translate a guest path to a host path. Does not check existence.
pub fn to_host(guest: &str) -> PathBuf {
    let mut s = guest.replace('\\', "/");
    for prefix in ["//?/", "//./"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
        }
    }
    let bytes = s.as_bytes();
    let (root, rest): (PathBuf, &str) =
        if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            let letter = (bytes[0] as char).to_ascii_uppercase();
            let rest = s[2..].trim_start_matches('/');
            match letter {
                'G' => (crate::module::game_dir().to_path_buf(), rest),
                l => (state_dir().join(l.to_string()), rest),
            }
        } else {
            (
                crate::module::game_dir().to_path_buf(),
                s.trim_start_matches('/'),
            )
        };
    let mut out = root;
    for comp in rest.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

/// Translate a host path back to a guest path (`G:\...` for files in the game folder).
pub fn to_guest(host: &Path) -> String {
    let rel = |base: &Path, drive: &str| {
        host.strip_prefix(base)
            .ok()
            .map(|r| format!("{drive}:\\{}", r.to_string_lossy().replace('/', "\\")))
    };
    if let Some(p) = rel(&state_dir().join("T"), "T") {
        return p;
    }
    if let Some(p) = rel(&state_dir().join("D"), "D") {
        return p;
    }
    if let Some(p) = rel(crate::module::game_dir(), "G") {
        return p;
    }
    format!("Z:{}", host.to_string_lossy().replace('/', "\\"))
}
