//! api-ms-win-crt-locale: only the "C" locale exists.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, Ordering};

use super::string::ctype_table;
use crate::registry::Registry;

/// Narrow strings are UTF-8 throughout this runtime.
const CODEPAGE: u32 = 65001;

fn leak_c(s: &str) -> usize {
    std::ffi::CString::new(s).unwrap().into_raw() as usize
}

fn leak_w(s: &str) -> usize {
    let v: Vec<u16> = s.encode_utf16().chain([0]).collect();
    Box::leak(v.into_boxed_slice()).as_ptr() as usize
}

guest_fn! { fn ___lc_codepage_func() -> u32 { CODEPAGE } }
guest_fn! { fn ___lc_collate_cp_func() -> u32 { CODEPAGE } }
guest_fn! { fn ___mb_cur_max_func() -> i32 { 1 } }
guest_fn! { fn __pctype_func() -> *const u16 { ctype_table() } }
guest_fn! { fn _lock_locales() {} }
guest_fn! { fn _unlock_locales() {} }

guest_fn! {
    /// `wchar_t*[6]`, one name per category (ALL, COLLATE, CTYPE, MONETARY, NUMERIC, TIME).
    /// All NULL in the "C" locale, as in the UCRT (`__acrt_initial_locale_data`): msvcp140's
    /// `_Getctype`/`_Tolower`/`_Toupper` test the entry for NULL and then use the C tables,
    /// and `_Getdateorder` (msvcp140+0x2efd0) hands entry 5 straight to
    /// `GetLocaleInfoEx(name, LOCALE_ILDATE, ...)`, where NULL is the user default locale.
    /// (A name "C" there is not a Windows locale name and GetLocaleInfoEx rightly rejects it.)
    fn ___lc_locale_name_func() -> *const usize {
        static NAMES: OnceLock<usize> = OnceLock::new();
        *NAMES.get_or_init(|| Box::leak(Box::new([0usize; 6])).as_ptr() as usize) as *const usize
    }
}

static THREAD_LOCALE: AtomicI32 = AtomicI32::new(0);

guest_fn! {
    /// 0 query, 1 enable per-thread locale, 2 disable, -1 (_ENABLE_PER_THREAD_LOCALE_NEW) treated as 1. Returns the previous state.
    fn _configthreadlocale(mode: i32) -> i32 {
        match mode {
            0 => THREAD_LOCALE.load(Ordering::SeqCst),
            1 | 2 | -1 => THREAD_LOCALE.swap(if mode == 2 { 2 } else { 1 }, Ordering::SeqCst),
            _ => {
                super::set_errno(super::EINVAL);
                -1
            }
        }
    }
}

fn c_name() -> *const u8 {
    static C: OnceLock<usize> = OnceLock::new();
    *C.get_or_init(|| leak_c("C")) as *const u8
}

guest_fn! {
    /// Accepts "", "C", "en*", "English*", ".UTF-8"/".65001"-style names (all map to the C locale); NULL queries.
    fn setlocale(_category: i32, name: *const u8) -> *const u8 {
        if name.is_null() {
            return c_name();
        }
        let s = unsafe { crate::util::cstr(name) };
        let l = s.to_ascii_lowercase();
        if l.is_empty() || l == "c" || l == "posix" || l.starts_with("en") || l.starts_with("english") || l.starts_with('.') {
            c_name()
        } else {
            std::ptr::null()
        }
    }
}

/// Windows `struct lconv` (x64, 152 bytes): ten narrow strings, eight chars, eight wide strings.
#[repr(C)]
struct Lconv {
    narrow: [usize; 10],
    chars: [i8; 8],
    wide: [usize; 8],
}

guest_fn! {
    fn localeconv() -> *const u8 {
        static L: OnceLock<usize> = OnceLock::new();
        *L.get_or_init(|| {
            let (dot, empty) = (leak_c("."), leak_c(""));
            let (wdot, wempty) = (leak_w("."), leak_w(""));
            let l = Lconv {
                // decimal_point, thousands_sep, grouping, int_curr_symbol, currency_symbol,
                // mon_decimal_point, mon_thousands_sep, mon_grouping, positive_sign, negative_sign
                narrow: [dot, empty, empty, empty, empty, empty, empty, empty, empty, empty],
                chars: [127; 8],
                // _W_decimal_point, _W_thousands_sep, _W_int_curr_symbol, _W_currency_symbol,
                // _W_mon_decimal_point, _W_mon_thousands_sep, _W_positive_sign, _W_negative_sign
                wide: [wdot, wempty, wempty, wempty, wempty, wempty, wempty, wempty],
            };
            Box::leak(Box::new(l)) as *const Lconv as usize
        }) as *const u8
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        ___lc_codepage_func,
        ___lc_collate_cp_func,
        ___mb_cur_max_func,
        __pctype_func,
        _lock_locales,
        _unlock_locales,
        ___lc_locale_name_func,
        _configthreadlocale,
        setlocale,
        localeconv
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::cstr;

    #[test]
    fn locale_behaviour() {
        unsafe {
            assert_eq!(cstr(setlocale(0, std::ptr::null())), "C");
            assert_eq!(cstr(setlocale(0, c"".as_ptr() as *const u8)), "C");
            assert_eq!(cstr(setlocale(6, c"en-US".as_ptr() as *const u8)), "C");
            assert_eq!(cstr(setlocale(6, c".UTF-8".as_ptr() as *const u8)), "C");
            assert!(setlocale(6, c"de-DE".as_ptr() as *const u8).is_null());
            assert_eq!(___mb_cur_max_func(), 1);
            assert_eq!(___lc_codepage_func(), 65001);
            let lc = localeconv() as *const Lconv;
            assert_eq!(std::mem::size_of::<Lconv>(), 152);
            assert_eq!(cstr((*lc).narrow[0] as *const u8), ".");
            assert_eq!((*lc).chars[0], 127);
            assert_eq!(crate::util::wstr((*lc).wide[0] as *const u16), ".");
            let names = ___lc_locale_name_func();
            assert!(
                (0..6).all(|i| *names.add(i) == 0),
                "no locale names in the C locale"
            );
            assert_eq!(_configthreadlocale(0), 0);
            assert_eq!(_configthreadlocale(1), 0);
            assert_eq!(_configthreadlocale(0), 1);
            assert_eq!(_configthreadlocale(2), 1);
        }
    }
}
