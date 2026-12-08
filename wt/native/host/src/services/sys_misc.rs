//! Service family: sys_misc — modules (LoadLibrary/GetProcAddress), registry, COM basics,
//! locale/string conversion, system info/time, debug output, BCrypt RNG, app-state
//! notifications and inert window stubs. See services/mod.rs for conventions.
#![allow(unsafe_op_in_unsafe_fn, dead_code)] // pub API (fire_*, window accessors) is for later layers

use std::collections::HashSet;
use std::sync::Mutex;

use crate::registry::Registry;
use crate::teb::set_last_error;

mod audio_out;
mod com;
mod locale;
mod mmdevice;
mod modules;
mod reg_api;
mod sysinfo;
mod text;
mod window;

pub use audio_out::stats as audio_stats;
#[allow(unused_imports)]
pub use modules::{host_module_name, is_host_dll};
#[allow(unused_imports)]
pub use reg_api::console_mode;
#[allow(unused_imports)]
pub use sysinfo::{fire_app_constrained_change, fire_app_state_change};
#[allow(unused_imports)]
pub use window::{
    MOUSE_LEFT, MOUSE_MIDDLE, MOUSE_RIGHT, WindowInfo, add_mouse_motion, app_active, mouse_buttons,
    mouse_captured, mouse_look_on, registered_wndproc, set_app_active, set_mouse_button,
    set_mouse_captured, take_mouse_motion, window_info, window_size, window_title, windows,
};

pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_INVALID_FLAGS: u32 = 1004;
pub const ERROR_NO_UNICODE_TRANSLATION: u32 = 1113;

static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Print `msg` to stderr the first time `key` is seen. Returns true when it printed.
pub(crate) fn log_once(key: &str, msg: impl FnOnce() -> String) -> bool {
    let mut g = LOGGED.lock().unwrap();
    if g.get_or_insert_with(HashSet::new).insert(key.to_string()) {
        eprintln!("{}", msg());
        true
    } else {
        false
    }
}

/// Windows-style output of `out` into `dst` (capacity `cap` elements): size query when
/// `cap == 0`, truncation + ERROR_INSUFFICIENT_BUFFER when too small. Returns element count.
pub(crate) unsafe fn emit<T: Copy>(out: &[T], dst: *mut T, cap: i32) -> i32 {
    if cap < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let n = out.len();
    if cap == 0 {
        return n as i32;
    }
    if dst.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let k = n.min(cap as usize);
    std::ptr::copy_nonoverlapping(out.as_ptr(), dst, k);
    if n > cap as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    n as i32
}

/// UTF-16 length of the NUL-terminated string at `p` (excluding the NUL).
pub(crate) unsafe fn wlen(p: *const u16) -> usize {
    let mut n = 0;
    while p.add(n).read_unaligned() != 0 {
        n += 1;
    }
    n
}

pub(crate) unsafe fn clen(p: *const u8) -> usize {
    let mut n = 0;
    while p.add(n).read() != 0 {
        n += 1;
    }
    n
}

pub fn register(r: &mut Registry) {
    modules::register(r);
    reg_api::register(r);
    com::register(r);
    text::register(r);
    locale::register(r);
    sysinfo::register(r);
    window::register(r);
}
