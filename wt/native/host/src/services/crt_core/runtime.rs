//! api-ms-win-crt-runtime: startup/shutdown, errno, argv, invalid-parameter plumbing.

use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{EINVAL, errno_ptr, get_errno, set_errno};
use crate::cpu;
use crate::registry::Registry;

// ---------------------------------------------------------------- initterm

guest_fn! {
    /// Calls every non-NULL function pointer in `[first, last)`.
    fn _initterm(first: *const usize, last: *const usize) {
        let mut p = first;
        while !first.is_null() && p < last {
            let f = unsafe { p.read_unaligned() };
            if f != 0 {
                unsafe { cpu::call0(f) };
            }
            p = unsafe { p.add(1) };
        }
    }
}

guest_fn! {
    /// Like `_initterm` but stops at, and returns, the first non-zero result.
    fn _initterm_e(first: *const usize, last: *const usize) -> i32 {
        let mut p = first;
        while !first.is_null() && p < last {
            let f = unsafe { p.read_unaligned() };
            if f != 0 {
                let r = unsafe { cpu::call0(f) } as u32 as i32;
                if r != 0 {
                    return r;
                }
            }
            p = unsafe { p.add(1) };
        }
        0
    }
}

// ---------------------------------------------------------------- onexit tables

/// `_onexit_table_t`: three pointers in guest memory. The UCRT stores them encoded; we store
/// them raw (the guest never decodes them).
#[repr(C)]
pub struct OnexitTable {
    first: usize,
    last: usize,
    end: usize,
}

const GLOBAL_TABLE: usize = usize::MAX;
const INITIAL_ENTRIES: usize = 32;

static ATEXIT: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static QUICK_EXIT: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn is_global(t: &OnexitTable) -> bool {
    t.first == GLOBAL_TABLE && t.last == GLOBAL_TABLE && t.end == GLOBAL_TABLE
}

guest_fn! {
    fn _initialize_onexit_table(table: *mut OnexitTable) -> i32 {
        if table.is_null() {
            return -1;
        }
        let t = unsafe { &mut *table };
        if t.first != t.end {
            return 0; // already initialised
        }
        t.first = 0;
        t.last = 0;
        t.end = 0;
        0
    }
}

guest_fn! {
    fn _register_onexit_function(table: *mut OnexitTable, func: usize) -> i32 {
        if table.is_null() {
            return -1;
        }
        let t = unsafe { &mut *table };
        if is_global(t) {
            ATEXIT.lock().unwrap().push(func);
            return 0;
        }
        unsafe {
            if t.last == t.end {
                let old_n = (t.last - t.first) / 8;
                let new_n = if old_n == 0 { INITIAL_ENTRIES } else { old_n * 2 };
                let p = libc::realloc(t.first as *mut c_void, new_n * 8) as usize;
                if p == 0 {
                    return -1;
                }
                t.first = p;
                t.last = p + old_n * 8;
                t.end = p + new_n * 8;
            }
            (t.last as *mut usize).write(func);
            t.last += 8;
        }
        0
    }
}

/// Run and clear a host-side list, newest first. Handlers registered while running are run too.
fn run_list(list: &Mutex<Vec<usize>>) {
    loop {
        let f = list.lock().unwrap().pop();
        match f {
            Some(0) => {}
            Some(f) => unsafe {
                cpu::call0(f);
            },
            None => break,
        }
    }
}

guest_fn! {
    fn _execute_onexit_table(table: *mut OnexitTable) -> i32 {
        if table.is_null() {
            return -1;
        }
        let t = unsafe { &mut *table };
        if is_global(t) {
            run_list(&ATEXIT);
            return 0;
        }
        unsafe {
            if t.first == 0 {
                return 0;
            }
            // Handlers may register more handlers, so re-read the bounds each time.
            while t.last > t.first {
                t.last -= 8;
                let f = (t.last as *const usize).read();
                if f != 0 {
                    cpu::call0(f);
                }
            }
            libc::free(t.first as *mut c_void);
        }
        t.first = 0;
        t.last = 0;
        t.end = 0;
        0
    }
}

guest_fn! {
    fn _crt_atexit(func: usize) -> i32 {
        ATEXIT.lock().unwrap().push(func);
        0
    }
}

guest_fn! {
    fn _crt_at_quick_exit(func: usize) -> i32 {
        QUICK_EXIT.lock().unwrap().push(func);
        0
    }
}

static TLS_EXE_ATEXIT: AtomicUsize = AtomicUsize::new(0);

guest_fn! {
    /// The callback runs thread-local destructors; the host has no thread-exit hook for it yet.
    fn _register_thread_local_exe_atexit_callback(cb: usize) {
        TLS_EXE_ATEXIT.store(cb, Ordering::SeqCst);
    }
}

// ---------------------------------------------------------------- exit / abort

fn fatal(why: &str, code: i32) -> ! {
    eprintln!("[xhost] {why}");
    std::process::exit(code)
}

guest_fn! {
    /// Runs atexit handlers (newest first) without ending the process.
    fn _cexit() {
        run_list(&ATEXIT);
    }
}

guest_fn! {
    fn _c_exit() {}
}

guest_fn! {
    fn exit(code: i32) {
        run_list(&ATEXIT);
        std::process::exit(code)
    }
}

guest_fn! {
    fn _exit(code: i32) {
        std::process::exit(code)
    }
}

guest_fn! {
    fn abort() {
        fatal("abort() called by guest", 3)
    }
}

guest_fn! {
    fn terminate() {
        fatal("terminate() called by guest", 3)
    }
}

guest_fn! {
    fn _wassert(msg: *const u16, file: *const u16, line: u32) {
        let (m, f) = unsafe { (crate::util::wstr(msg), crate::util::wstr(file)) };
        fatal(&format!("Assertion failed: {m}, file {f}, line {line}"), 3)
    }
}

// ---------------------------------------------------------------- invalid parameter

static INVALID_HANDLER: AtomicUsize = AtomicUsize::new(0);

guest_fn! {
    fn _set_invalid_parameter_handler(h: usize) -> usize {
        INVALID_HANDLER.swap(h, Ordering::SeqCst)
    }
}

fn invalid_parameter() {
    let h = INVALID_HANDLER.load(Ordering::SeqCst);
    if h != 0 {
        unsafe { cpu::call5(h, 0, 0, 0, 0, 0) };
    }
}

guest_fn! {
    /// With no handler installed the UCRT fails fast; so do we.
    fn _invalid_parameter_noinfo() {
        invalid_parameter();
        if INVALID_HANDLER.load(Ordering::SeqCst) == 0 {
            fatal("invalid parameter passed to a C runtime function (no handler installed)", 3);
        }
    }
}

guest_fn! {
    fn _invalid_parameter_noinfo_noreturn() {
        invalid_parameter();
        fatal("invalid parameter passed to a C runtime function", 3)
    }
}

guest_fn! {
    fn _invoke_watson(_expr: usize, _func: usize, _file: usize, _line: u32, _reserved: usize) {
        invalid_parameter();
        fatal("fast-fail (_invoke_watson) raised by guest", 3)
    }
}

// SEH filters used by the CRT's `__try/__except` around main: let the exception continue to search.
guest_fn! { fn _seh_filter_exe(_code: u32, _ptrs: usize) -> i32 { 0 } }
guest_fn! { fn _seh_filter_dll(_code: u32, _ptrs: usize) -> i32 { 0 } }

static APP_TYPE: AtomicI32 = AtomicI32::new(0);
guest_fn! { fn _set_app_type(t: i32) { APP_TYPE.store(t, Ordering::SeqCst); } }

// ---------------------------------------------------------------- errno

guest_fn! { fn _errno() -> *mut i32 { errno_ptr() } }

guest_fn! {
    fn _get_errno(out: *mut i32) -> i32 {
        if out.is_null() {
            return EINVAL;
        }
        unsafe { out.write_unaligned(get_errno()) };
        0
    }
}

guest_fn! {
    fn _set_errno(v: i32) -> i32 {
        set_errno(v);
        0
    }
}

const ERRNO_TEXT: [&str; 43] = [
    "No error",
    "Operation not permitted",
    "No such file or directory",
    "No such process",
    "Interrupted function call",
    "Input/output error",
    "No such device or address",
    "Arg list too long",
    "Exec format error",
    "Bad file descriptor",
    "No child processes",
    "Resource temporarily unavailable",
    "Not enough space",
    "Permission denied",
    "Bad address",
    "Unknown error",
    "Resource device",
    "File exists",
    "Improper link",
    "No such device",
    "Not a directory",
    "Is a directory",
    "Invalid argument",
    "Too many open files in system",
    "Too many open files",
    "Inappropriate I/O control operation",
    "Unknown error",
    "File too large",
    "No space left on device",
    "Invalid seek",
    "Read-only file system",
    "Too many links",
    "Broken pipe",
    "Domain error",
    "Result too large",
    "Unknown error",
    "Resource deadlock avoided",
    "Unknown error",
    "Filename too long",
    "No locks available",
    "Function not implemented",
    "Directory not empty",
    "Illegal byte sequence",
];

guest_fn! {
    /// Returns a pointer to a static message (the UCRT uses a per-thread buffer; static text is equivalent).
    fn strerror(e: i32) -> *const u8 {
        static TEXTS: OnceLock<Vec<CString>> = OnceLock::new();
        let t = TEXTS.get_or_init(|| {
            let mut v: Vec<CString> = ERRNO_TEXT.iter().map(|s| CString::new(*s).unwrap()).collect();
            v.push(CString::new("Unknown error").unwrap());
            v
        });
        let i = if (0..ERRNO_TEXT.len() as i32).contains(&e) { e as usize } else { ERRNO_TEXT.len() };
        t[i].as_ptr() as *const u8
    }
}

// ---------------------------------------------------------------- argv / command line

struct ArgBlock {
    argc: usize,     // *mut i32
    argv_var: usize, // *mut *mut *mut u8
    cmdline: usize,  // *const u8 (after the program name)
}

fn args() -> &'static ArgBlock {
    static ARGS: OnceLock<ArgBlock> = OnceLock::new();
    ARGS.get_or_init(|| {
        let exe = crate::module::main_module()
            .map(|m| crate::paths::to_guest(&m.path))
            .unwrap_or_else(|| "G:\\game_scarlett_master.exe".to_string());
        let raw = std::env::var("XH_GUEST_ARGS").unwrap_or_default();
        let mut list = vec![exe];
        list.extend(raw.split_whitespace().map(str::to_string));
        let mut ptrs: Vec<usize> = list
            .iter()
            .map(|s| CString::new(s.replace('\0', "")).unwrap().into_raw() as usize)
            .collect();
        ptrs.push(0);
        let argv = Box::leak(ptrs.into_boxed_slice()).as_ptr() as usize;
        ArgBlock {
            argc: Box::leak(Box::new(list.len() as i32)) as *mut i32 as usize,
            argv_var: Box::leak(Box::new(argv)) as *mut usize as usize,
            cmdline: CString::new(raw.trim().replace('\0', ""))
                .unwrap()
                .into_raw() as usize,
        }
    })
}

guest_fn! { fn __p___argc() -> *mut i32 { args().argc as *mut i32 } }
guest_fn! { fn __p___argv() -> *mut usize { args().argv_var as *mut usize } }
guest_fn! { fn _configure_narrow_argv(_mode: i32) -> i32 { args(); 0 } }
guest_fn! { fn _initialize_narrow_environment() -> i32 { 0 } }
guest_fn! { fn _get_narrow_winmain_command_line() -> *const u8 { args().cmdline as *const u8 } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        _initterm,
        _initterm_e,
        _initialize_onexit_table,
        _register_onexit_function,
        _execute_onexit_table,
        _crt_atexit,
        _crt_at_quick_exit,
        _register_thread_local_exe_atexit_callback,
        _cexit,
        _c_exit,
        exit,
        _exit,
        abort,
        terminate,
        _wassert,
        _set_invalid_parameter_handler,
        _invalid_parameter_noinfo,
        _invalid_parameter_noinfo_noreturn,
        _invoke_watson,
        _seh_filter_exe,
        _seh_filter_dll,
        _set_app_type,
        _errno,
        _get_errno,
        _set_errno,
        strerror,
        __p___argc,
        __p___argv,
        _configure_narrow_argv,
        _initialize_narrow_environment,
        _get_narrow_winmain_command_line
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static LOG: AtomicU32 = AtomicU32::new(0);
    unsafe extern "win64" fn push1() {
        LOG.store(LOG.load(Ordering::SeqCst) * 10 + 1, Ordering::SeqCst)
    }
    unsafe extern "win64" fn push2() {
        LOG.store(LOG.load(Ordering::SeqCst) * 10 + 2, Ordering::SeqCst)
    }
    unsafe extern "win64" fn ok() -> i32 {
        0
    }
    unsafe extern "win64" fn fail7() -> i32 {
        7
    }
    unsafe extern "win64" fn never() -> i32 {
        panic!("must not run")
    }

    #[test]
    fn initterm_skips_null_and_initterm_e_stops() {
        unsafe {
            LOG.store(0, Ordering::SeqCst);
            let t = [push1 as *const () as usize, 0, push2 as *const () as usize];
            _initterm(t.as_ptr(), t.as_ptr().add(3));
            assert_eq!(LOG.load(Ordering::SeqCst), 12);
            let t = [
                ok as *const () as usize,
                0,
                fail7 as *const () as usize,
                never as *const () as usize,
            ];
            assert_eq!(_initterm_e(t.as_ptr(), t.as_ptr().add(4)), 7);
            assert_eq!(_initterm_e(t.as_ptr(), t.as_ptr().add(2)), 0);
        }
    }

    #[test]
    fn onexit_table_round_trip() {
        unsafe {
            let mut t = OnexitTable {
                first: 5,
                last: 5,
                end: 5,
            };
            assert_eq!(_initialize_onexit_table(&mut t), 0);
            assert_eq!((t.first, t.last, t.end), (0, 0, 0));
            LOG.store(0, Ordering::SeqCst);
            for i in 0..40 {
                // grows past the initial 32 entries
                assert_eq!(
                    _register_onexit_function(
                        &mut t,
                        if i == 0 {
                            push1 as *const () as usize
                        } else if i == 39 {
                            push2 as *const () as usize
                        } else {
                            0
                        }
                    ),
                    0
                );
            }
            assert_eq!((t.last - t.first) / 8, 40);
            assert!(t.end >= t.last);
            assert_eq!(_execute_onexit_table(&mut t), 0);
            assert_eq!(LOG.load(Ordering::SeqCst), 21); // newest first
            assert_eq!((t.first, t.last, t.end), (0, 0, 0));
            assert_eq!(_initialize_onexit_table(std::ptr::null_mut()), -1);
        }
    }

    #[test]
    fn global_table_and_atexit() {
        unsafe {
            LOG.store(0, Ordering::SeqCst);
            let mut t = OnexitTable {
                first: usize::MAX,
                last: usize::MAX,
                end: usize::MAX,
            };
            assert_eq!(
                _register_onexit_function(&mut t, push1 as *const () as usize),
                0
            );
            assert_eq!(_crt_atexit(push2 as *const () as usize), 0);
            _cexit();
            assert_eq!(LOG.load(Ordering::SeqCst), 21);
            assert_eq!(
                (t.first, t.last, t.end),
                (usize::MAX, usize::MAX, usize::MAX)
            );
        }
    }

    #[test]
    fn errno_and_strerror() {
        unsafe {
            crate::teb::setup_thread();
            assert_eq!(_set_errno(34), 0);
            let mut v = 0;
            assert_eq!(_get_errno(&mut v), 0);
            assert_eq!(v, 34);
            assert_eq!(*_errno(), 34);
            assert_eq!(_get_errno(std::ptr::null_mut()), EINVAL);
            assert_eq!(crate::util::cstr(strerror(2)), "No such file or directory");
            assert_eq!(crate::util::cstr(strerror(999)), "Unknown error");
            let other = std::thread::spawn(|| *_errno() as i64).join().unwrap();
            assert_eq!(other, 0);
        }
    }

    #[test]
    fn argv_block() {
        unsafe {
            assert_eq!(*__p___argc(), 1);
            let argv = *__p___argv() as *const *const u8;
            assert!(crate::util::cstr(*argv).ends_with("game_scarlett_master.exe"));
            assert!((*argv.add(1)).is_null());
            assert_eq!(_configure_narrow_argv(1), 0);
        }
    }
}
