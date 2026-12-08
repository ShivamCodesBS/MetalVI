//! Inert window/message stubs (ext-ms-win-rtcore-ntuser-*). A real window layer can read the
//! recorded class/window state through the pub accessors re-exported from `sys_misc`.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use super::{ERROR_INVALID_PARAMETER, log_once};
use crate::registry::Registry;
use crate::teb::set_last_error;
use crate::util::cstr;

const ERROR_CANNOT_FIND_WND_CLASS: u32 = 1407;
const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;
const SYSTEM_CLASSES: &[&str] = &[
    "button",
    "static",
    "edit",
    "listbox",
    "combobox",
    "scrollbar",
];

#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub hwnd: usize,
    pub class: String,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub style: u32,
    pub ex_style: u32,
    pub wndproc: usize,
    pub visible: bool,
}

struct Class {
    atom: u16,
    wndproc: usize,
}

#[derive(Default)]
struct State {
    classes: HashMap<String, Class>,
    windows: Vec<WindowInfo>,
    next_atom: u16,
    next_hwnd: usize,
}
static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        next_atom: 0xC000,
        next_hwnd: 0x0001_0010,
        ..Default::default()
    })
});

/// All windows created so far.
pub fn windows() -> Vec<WindowInfo> {
    STATE.lock().unwrap().windows.clone()
}
pub fn window_info(hwnd: usize) -> Option<WindowInfo> {
    STATE
        .lock()
        .unwrap()
        .windows
        .iter()
        .find(|w| w.hwnd == hwnd)
        .cloned()
}
/// (width, height) of a created window.
pub fn window_size(hwnd: usize) -> Option<(i32, i32)> {
    window_info(hwnd).map(|w| (w.width, w.height))
}
pub fn window_title(hwnd: usize) -> Option<String> {
    window_info(hwnd).map(|w| w.title)
}
/// WNDPROC registered for the class of this window (or for a class name).
pub fn registered_wndproc(hwnd_or_class: &str) -> Option<usize> {
    let s = STATE.lock().unwrap();
    s.classes
        .get(&hwnd_or_class.to_ascii_lowercase())
        .map(|c| c.wndproc)
}

unsafe fn class_name(p: *const u8) -> String {
    if (p as usize) < 0x10000 {
        format!("#{}", p as usize)
    } else {
        cstr(p).to_ascii_lowercase()
    }
}

guest_fn! {
    /// WNDCLASSEXA: cbSize@0 style@4 lpfnWndProc@8 ... lpszClassName@64.
    fn RegisterClassExA(wc: *const u8) -> u16 {
        if wc.is_null() || (wc as *const u32).read_unaligned() != 80 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let wndproc = (wc.add(8) as *const usize).read_unaligned();
        let name_p = (wc.add(64) as *const *const u8).read_unaligned();
        if name_p.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let name = class_name(name_p);
        let mut s = STATE.lock().unwrap();
        if s.classes.contains_key(&name) {
            set_last_error(ERROR_CLASS_ALREADY_EXISTS);
            return 0;
        }
        let atom = s.next_atom;
        s.next_atom += 1;
        s.classes.insert(name, Class { atom, wndproc });
        atom
    }
}

guest_fn! {
    fn CreateWindowExA(ex_style: u32, class: *const u8, title: *const u8, style: u32, x: i32, y: i32, w: i32, h: i32,
                       _parent: usize, _menu: usize, _inst: usize, _param: usize) -> usize {
        if class.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let name = class_name(class);
        let mut s = STATE.lock().unwrap();
        let (wndproc, known) = match s.classes.get(&name) {
            Some(c) => (c.wndproc, c.atom != 0),
            None => (0, SYSTEM_CLASSES.contains(&name.as_str())),
        };
        if !known {
            drop(s);
            log_once(&format!("cw:{name}"), || format!("[xhost] CreateWindowExA: window class {name} not registered"));
            set_last_error(ERROR_CANNOT_FIND_WND_CLASS);
            return 0;
        }
        let hwnd = s.next_hwnd;
        s.next_hwnd += 0x10;
        let title = if title.is_null() { String::new() } else { cstr(title) };
        log_once(&format!("cwok:{name}"), || format!("[xhost] CreateWindowExA class {name} title {title:?} {w}x{h} -> {hwnd:#x}"));
        if let Some(note) = crate::patch::output_note() {
            eprintln!("[xhost] CreateWindowExA: {note}");
        }
        s.windows.push(WindowInfo { hwnd, class: name, title, x, y, width: w, height: h, style, ex_style, wndproc, visible: false });
        hwnd
    }
}

guest_fn! {
    /// Returns whether the window was previously visible.
    fn ShowWindow(hwnd: usize, cmd: i32) -> i32 {
        let mut s = STATE.lock().unwrap();
        match s.windows.iter_mut().find(|w| w.hwnd == hwnd) {
            Some(w) => {
                let was = w.visible;
                w.visible = cmd != 0;
                was as i32
            }
            None => 0,
        }
    }
}

guest_fn! { fn DefWindowProcA(_hwnd: usize, _msg: u32, _wparam: usize, _lparam: isize) -> isize { 0 } }
guest_fn! { fn PeekMessageA(_msg: *mut u8, _hwnd: usize, _min: u32, _max: u32, _remove: u32) -> i32 { 0 } }
guest_fn! { fn TranslateMessage(_msg: *const u8) -> i32 { 0 } }
guest_fn! { fn DispatchMessageA(_msg: *const u8) -> isize { 0 } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        RegisterClassExA,
        CreateWindowExA,
        ShowWindow,
        DefWindowProcA,
        PeekMessageA,
        TranslateMessage,
        DispatchMessageA
    );
}

/// Whether our application is the active (frontmost) one; the window layer keeps it up
/// to date, and host input reads the keyboard only while it is true.
static APP_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_app_active(active: bool) {
    APP_ACTIVE.store(active, std::sync::atomic::Ordering::Relaxed);
}

pub fn app_active() -> bool {
    APP_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Mouse look (`XH_MOUSE_LOOK`, default on; `0` turns it off): while our application is the
/// active one and its window has the keyboard, the window layer takes the pointer (hidden,
/// kept in place) and hands its motion and buttons here; host input turns them into the
/// right stick and the triggers of the keyboard's stand-in pad.
pub fn mouse_look_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !std::env::var("XH_MOUSE_LOOK").is_ok_and(|v| v.trim() == "0"));
    *ON
}

/// Motion in points since it was last taken (x right, y down), and whether the pointer is taken.
static MOUSE_MOTION: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((0.0, 0.0));
static MOUSE_BUTTONS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static MOUSE_CAPTURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mouse buttons in `mouse_buttons`.
pub const MOUSE_LEFT: u8 = 1;
pub const MOUSE_RIGHT: u8 = 2;
pub const MOUSE_MIDDLE: u8 = 4;

pub fn add_mouse_motion(dx: f64, dy: f64) {
    if let Ok(mut m) = MOUSE_MOTION.lock() {
        m.0 += dx;
        m.1 += dy;
    }
}

/// The motion since the last call.
pub fn take_mouse_motion() -> (f64, f64) {
    MOUSE_MOTION
        .lock()
        .map(|mut m| std::mem::take(&mut *m))
        .unwrap_or_default()
}

pub fn set_mouse_button(button: u8, down: bool) {
    if down {
        MOUSE_BUTTONS.fetch_or(button, std::sync::atomic::Ordering::Relaxed);
    } else {
        MOUSE_BUTTONS.fetch_and(!button, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn mouse_buttons() -> u8 {
    MOUSE_BUTTONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The window layer took (`true`) or let go of the pointer; letting go drops held buttons
/// and motion not yet taken.
pub fn set_mouse_captured(captured: bool) {
    MOUSE_CAPTURED.store(captured, std::sync::atomic::Ordering::Relaxed);
    if !captured {
        MOUSE_BUTTONS.store(0, std::sync::atomic::Ordering::Relaxed);
        take_mouse_motion();
    }
}

pub fn mouse_captured() -> bool {
    MOUSE_CAPTURED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_window_lifecycle() {
        unsafe {
            crate::teb::setup_thread();
            let mut wc = [0u8; 80];
            wc[..4].copy_from_slice(&80u32.to_le_bytes());
            wc[8..16].copy_from_slice(&0xABCD_usize.to_le_bytes());
            let name = c"TestWndClass";
            wc[64..72].copy_from_slice(&(name.as_ptr() as usize).to_le_bytes());
            let atom = RegisterClassExA(wc.as_ptr());
            assert!(atom >= 0xC000);
            assert_eq!(RegisterClassExA(wc.as_ptr()), 0);
            assert_eq!(crate::teb::last_error(), ERROR_CLASS_ALREADY_EXISTS);
            assert_eq!(registered_wndproc("testwndclass"), Some(0xABCD));
            let p = std::ptr::null::<u8>();
            let h = CreateWindowExA(
                0,
                name.as_ptr() as *const u8,
                c"Title".as_ptr() as *const u8,
                0,
                0,
                0,
                1280,
                720,
                0,
                0,
                0,
                0,
            );
            assert_ne!(h, 0);
            assert_eq!(window_size(h), Some((1280, 720)));
            assert_eq!(window_title(h).as_deref(), Some("Title"));
            assert_eq!(window_info(h).unwrap().wndproc, 0xABCD);
            assert_eq!(ShowWindow(h, 5), 0);
            assert_eq!(ShowWindow(h, 5), 1);
            assert_eq!(
                CreateWindowExA(
                    0,
                    c"Nope".as_ptr() as *const u8,
                    p,
                    0,
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    0,
                    0
                ),
                0
            );
            assert_eq!(crate::teb::last_error(), ERROR_CANNOT_FIND_WND_CLASS);
            assert_eq!(PeekMessageA(std::ptr::null_mut(), 0, 0, 0, 1), 0);
            assert_eq!(DefWindowProcA(h, 1, 0, 0), 0);
        }
    }
}
