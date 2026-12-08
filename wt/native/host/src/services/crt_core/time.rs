//! api-ms-win-crt-time: 64-bit time_t, `struct tm` (nine ints, 36 bytes), strftime. Local time is UTC.
//!
//! Guest `struct tm` pointers are never handed to host libc; everything is converted field by field.

use std::cell::UnsafeCell;
use std::time::{SystemTime, UNIX_EPOCH};

use super::{EINVAL, ENOMEM, ERANGE, set_errno};
use crate::registry::Registry;

/// Last second the UCRT accepts: 23:59:59 December 31, 3000 UTC.
const MAX_TIME: i64 = 32_535_215_999;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
}

const DAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

// Howard Hinnant's civil-date algorithms.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}

fn gmtime(t: i64) -> Option<Tm> {
    if !(0..=MAX_TIME).contains(&t) {
        return None;
    }
    let days = t.div_euclid(86_400);
    let rem = t.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    Some(Tm {
        sec: (rem % 60) as i32,
        min: (rem / 60 % 60) as i32,
        hour: (rem / 3600) as i32,
        mday: d as i32,
        mon: (m - 1) as i32,
        year: (y - 1900) as i32,
        wday: (days + 4).rem_euclid(7) as i32,
        yday: (days - days_from_civil(y, 1, 1)) as i32,
        isdst: 0,
    })
}

/// Normalising conversion shared by `_mktime64` and `_mkgmtime64`.
fn mk(tm: &mut Tm) -> i64 {
    let year = tm.year as i64 + 1900 + (tm.mon as i64).div_euclid(12);
    let mon = (tm.mon as i64).rem_euclid(12);
    let days = days_from_civil(year, mon + 1, 1) + tm.mday as i64 - 1;
    let t = days * 86_400 + tm.hour as i64 * 3600 + tm.min as i64 * 60 + tm.sec as i64;
    match gmtime(t) {
        Some(n) => {
            *tm = n;
            t
        }
        None => -1,
    }
}

unsafe fn read_tm(p: *const Tm) -> Tm {
    unsafe { p.read_unaligned() }
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

guest_fn! {
    fn _time64(out: *mut i64) -> i64 {
        let t = now();
        if !out.is_null() {
            unsafe { out.write_unaligned(t) };
        }
        t
    }
}

guest_fn! { fn _difftime64(a: i64, b: i64) -> f64 { (a - b) as f64 } }

guest_fn! {
    /// `struct __timeb64 { __time64_t time; unsigned short millitm; short timezone; short dstflag; }`
    fn _ftime64(tb: *mut u8) {
        if tb.is_null() {
            return;
        }
        let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        unsafe {
            (tb as *mut i64).write_unaligned(d.as_secs() as i64);
            (tb.add(8) as *mut u16).write_unaligned(d.subsec_millis() as u16);
            (tb.add(10) as *mut i16).write_unaligned(0);
            (tb.add(12) as *mut i16).write_unaligned(0);
        }
    }
}

struct TmBuf(UnsafeCell<Tm>);
thread_local! {
    static TM_BUF: TmBuf = const { TmBuf(UnsafeCell::new(Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0 })) };
}

guest_fn! {
    /// Returns a per-thread static `struct tm`, or NULL (EINVAL) for times outside 1970..3000.
    fn _gmtime64(t: *const i64) -> *mut Tm {
        if t.is_null() {
            set_errno(EINVAL);
            return std::ptr::null_mut();
        }
        match gmtime(unsafe { t.read_unaligned() }) {
            Some(tm) => TM_BUF.with(|b| {
                unsafe { b.0.get().write(tm) };
                b.0.get()
            }),
            None => {
                set_errno(EINVAL);
                std::ptr::null_mut()
            }
        }
    }
}

unsafe fn tm_s(out: *mut Tm, t: *const i64) -> i32 {
    if out.is_null() {
        set_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        out.write_unaligned(Tm {
            sec: -1,
            min: -1,
            hour: -1,
            mday: -1,
            mon: -1,
            year: -1,
            wday: -1,
            yday: -1,
            isdst: -1,
        })
    };
    if t.is_null() {
        set_errno(EINVAL);
        return EINVAL;
    }
    match gmtime(unsafe { t.read_unaligned() }) {
        Some(tm) => {
            unsafe { out.write_unaligned(tm) };
            0
        }
        None => {
            set_errno(EINVAL);
            EINVAL
        }
    }
}

guest_fn! { fn _gmtime64_s(out: *mut Tm, t: *const i64) -> i32 { unsafe { tm_s(out, t) } } }
guest_fn! { fn _localtime64_s(out: *mut Tm, t: *const i64) -> i32 { unsafe { tm_s(out, t) } } }

unsafe fn mk_common(p: *mut Tm) -> i64 {
    if p.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    let mut tm = unsafe { read_tm(p) };
    let t = mk(&mut tm);
    if t == -1 {
        set_errno(EINVAL);
        return -1;
    }
    unsafe { p.write_unaligned(tm) };
    t
}

guest_fn! { fn _mktime64(p: *mut Tm) -> i64 { unsafe { mk_common(p) } } }
guest_fn! { fn _mkgmtime64(p: *mut Tm) -> i64 { unsafe { mk_common(p) } } }

// ---------------------------------------------------------------- strftime

fn valid_tm(t: &Tm) -> bool {
    (0..=61).contains(&t.sec)
        && (0..=59).contains(&t.min)
        && (0..=23).contains(&t.hour)
        && (1..=31).contains(&t.mday)
        && (0..=11).contains(&t.mon)
        && (-1900..=8099).contains(&t.year)
        && (0..=6).contains(&t.wday)
        && (0..=365).contains(&t.yday)
}

fn weeks_in_year(y: i64) -> i64 {
    let p = |y: i64| (y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400)).rem_euclid(7);
    if p(y) == 4 || p(y - 1) == 3 { 53 } else { 52 }
}

/// ISO 8601 (year, week).
fn iso_week(t: &Tm) -> (i64, i64) {
    let y = t.year as i64 + 1900;
    let wd = if t.wday == 0 { 7 } else { t.wday as i64 };
    let w = (t.yday as i64 + 1 - wd + 10) / 7;
    if w < 1 {
        (y - 1, weeks_in_year(y - 1))
    } else if w > weeks_in_year(y) {
        (y + 1, 1)
    } else {
        (y, w)
    }
}

/// Format `fmt` (code units) against `t`; `None` on an unknown conversion.
fn format_time(fmt: &[u32], t: &Tm) -> Option<Vec<u32>> {
    let mut out: Vec<u32> = Vec::new();
    let push = |out: &mut Vec<u32>, s: &str| out.extend(s.chars().map(|c| c as u32));
    let mut i = 0;
    while i < fmt.len() {
        let c = fmt[i];
        i += 1;
        if c != b'%' as u32 {
            out.push(c);
            continue;
        }
        let mut strip = false;
        if i < fmt.len() && fmt[i] == b'#' as u32 {
            strip = true;
            i += 1;
        }
        let spec = char::from_u32(*fmt.get(i)?)?;
        i += 1;
        let z2 = |v: i64| {
            if strip {
                v.to_string()
            } else {
                format!("{v:02}")
            }
        };
        let hour12 = if t.hour % 12 == 0 { 12 } else { t.hour % 12 } as i64;
        let (iso_y, iso_w) = iso_week(t);
        let wday = t.wday as usize;
        let mon = t.mon as usize;
        match spec {
            'a' => push(&mut out, &DAYS[wday][..3]),
            'A' => push(&mut out, DAYS[wday]),
            'b' | 'h' => push(&mut out, &MONTHS[mon][..3]),
            'B' => push(&mut out, MONTHS[mon]),
            'c' => {
                let s = if strip {
                    format!(
                        "{}, {} {:02}, {} {:02}:{:02}:{:02}",
                        DAYS[wday],
                        MONTHS[mon],
                        t.mday,
                        t.year + 1900,
                        t.hour,
                        t.min,
                        t.sec
                    )
                } else {
                    format!(
                        "{:02}/{:02}/{:02} {:02}:{:02}:{:02}",
                        t.mon + 1,
                        t.mday,
                        (t.year + 1900) % 100,
                        t.hour,
                        t.min,
                        t.sec
                    )
                };
                push(&mut out, &s)
            }
            'C' => push(&mut out, &z2(((t.year + 1900) / 100) as i64)),
            'd' => push(&mut out, &z2(t.mday as i64)),
            'D' | 'x' => {
                let s = if strip && spec == 'x' {
                    format!(
                        "{}, {} {:02}, {}",
                        DAYS[wday],
                        MONTHS[mon],
                        t.mday,
                        t.year + 1900
                    )
                } else {
                    format!(
                        "{:02}/{:02}/{:02}",
                        t.mon + 1,
                        t.mday,
                        (t.year + 1900) % 100
                    )
                };
                push(&mut out, &s)
            }
            'e' => push(
                &mut out,
                &if strip {
                    t.mday.to_string()
                } else {
                    format!("{:2}", t.mday)
                },
            ),
            'F' => push(
                &mut out,
                &format!("{}-{:02}-{:02}", t.year + 1900, t.mon + 1, t.mday),
            ),
            'g' => push(&mut out, &z2(iso_y.rem_euclid(100))),
            'G' => push(&mut out, &iso_y.to_string()),
            'H' => push(&mut out, &z2(t.hour as i64)),
            'I' => push(&mut out, &z2(hour12)),
            'j' => push(
                &mut out,
                &if strip {
                    (t.yday + 1).to_string()
                } else {
                    format!("{:03}", t.yday + 1)
                },
            ),
            'm' => push(&mut out, &z2(t.mon as i64 + 1)),
            'M' => push(&mut out, &z2(t.min as i64)),
            'n' => out.push(10),
            'p' => push(&mut out, if t.hour < 12 { "AM" } else { "PM" }),
            'r' => push(
                &mut out,
                &format!(
                    "{:02}:{:02}:{:02} {}",
                    hour12,
                    t.min,
                    t.sec,
                    if t.hour < 12 { "AM" } else { "PM" }
                ),
            ),
            'R' => push(&mut out, &format!("{:02}:{:02}", t.hour, t.min)),
            'S' => push(&mut out, &z2(t.sec as i64)),
            't' => out.push(9),
            'T' | 'X' => push(
                &mut out,
                &format!("{:02}:{:02}:{:02}", t.hour, t.min, t.sec),
            ),
            'u' => push(
                &mut out,
                &(if t.wday == 0 { 7 } else { t.wday }).to_string(),
            ),
            'U' => push(&mut out, &z2((t.yday + 7 - t.wday) as i64 / 7)),
            'V' => push(&mut out, &z2(iso_w)),
            'w' => push(&mut out, &t.wday.to_string()),
            'W' => push(&mut out, &z2((t.yday + 7 - (t.wday + 6) % 7) as i64 / 7)),
            'y' => push(&mut out, &z2(((t.year + 1900) % 100) as i64)),
            'Y' => push(&mut out, &(t.year + 1900).to_string()),
            'z' => push(&mut out, "+0000"),
            'Z' => push(&mut out, "UTC"),
            '%' => out.push(b'%' as u32),
            _ => return None,
        }
    }
    Some(out)
}

/// Common front end: validates, formats, and reports the units to store (None = failure).
unsafe fn ftime_units(
    buf_null: bool,
    max: usize,
    fmt_null: bool,
    tm: *const Tm,
    fmt: &[u32],
) -> Option<Vec<u32>> {
    if buf_null || max == 0 || fmt_null || tm.is_null() {
        set_errno(EINVAL);
        return None;
    }
    let t = unsafe { read_tm(tm) };
    if !valid_tm(&t) {
        set_errno(EINVAL);
        return None;
    }
    let r = format_time(fmt, &t);
    if r.is_none() {
        set_errno(EINVAL);
    }
    r
}

unsafe fn narrow_strftime(buf: *mut u8, max: usize, fmt: *const u8, tm: *const Tm) -> usize {
    let f: Vec<u32> = if fmt.is_null() {
        vec![]
    } else {
        unsafe { std::ffi::CStr::from_ptr(fmt as *const libc::c_char) }
            .to_bytes()
            .iter()
            .map(|b| *b as u32)
            .collect()
    };
    let Some(units) = (unsafe { ftime_units(buf.is_null(), max, fmt.is_null(), tm, &f) }) else {
        if !buf.is_null() && max > 0 {
            unsafe { buf.write(0) };
        }
        return 0;
    };
    if units.len() + 1 > max {
        unsafe { buf.write(0) };
        set_errno(ERANGE);
        return 0;
    }
    for (k, u) in units.iter().enumerate() {
        unsafe { buf.add(k).write(*u as u8) };
    }
    unsafe { buf.add(units.len()).write(0) };
    units.len()
}

unsafe fn wide_strftime(buf: *mut u16, max: usize, fmt: *const u16, tm: *const Tm) -> usize {
    let f: Vec<u32> = if fmt.is_null() {
        vec![]
    } else {
        let n = unsafe { super::string::wlen(fmt) };
        (0..n)
            .map(|i| unsafe { fmt.add(i).read_unaligned() } as u32)
            .collect()
    };
    let Some(units) = (unsafe { ftime_units(buf.is_null(), max, fmt.is_null(), tm, &f) }) else {
        if !buf.is_null() && max > 0 {
            unsafe { buf.write_unaligned(0) };
        }
        return 0;
    };
    if units.len() + 1 > max {
        unsafe { buf.write_unaligned(0) };
        set_errno(ERANGE);
        return 0;
    }
    for (k, u) in units.iter().enumerate() {
        unsafe { buf.add(k).write_unaligned(*u as u16) };
    }
    unsafe { buf.add(units.len()).write_unaligned(0) };
    units.len()
}

guest_fn! { fn strftime(buf: *mut u8, max: usize, fmt: *const u8, tm: *const Tm) -> usize { unsafe { narrow_strftime(buf, max, fmt, tm) } } }
guest_fn! {
    fn _Strftime(buf: *mut u8, max: usize, fmt: *const u8, tm: *const Tm, _lc_time: usize) -> usize {
        unsafe { narrow_strftime(buf, max, fmt, tm) }
    }
}
guest_fn! {
    fn _Wcsftime(buf: *mut u16, max: usize, fmt: *const u16, tm: *const Tm, _lc_time: usize) -> usize {
        unsafe { wide_strftime(buf, max, fmt, tm) }
    }
}

// ---------------------------------------------------------------- locale name tables (malloc'ed, caller frees)

fn name_table() -> String {
    let mut s = String::new();
    for d in DAYS {
        s.push_str(&format!(":{}:{}", &d[..3], d));
    }
    s
}

fn month_table() -> String {
    let mut s = String::new();
    for m in MONTHS {
        s.push_str(&format!(":{}:{}", &m[..3], m));
    }
    s
}

unsafe fn malloc_cstr(s: &str) -> *mut u8 {
    unsafe {
        let p = libc::malloc(s.len() + 1) as *mut u8;
        if p.is_null() {
            set_errno(ENOMEM);
            return p;
        }
        std::ptr::copy_nonoverlapping(s.as_ptr(), p, s.len());
        p.add(s.len()).write(0);
        p
    }
}

unsafe fn malloc_wstr(s: &str) -> *mut u16 {
    unsafe {
        let w: Vec<u16> = s.encode_utf16().chain([0]).collect();
        let p = libc::malloc(w.len() * 2) as *mut u16;
        if p.is_null() {
            set_errno(ENOMEM);
            return p;
        }
        std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
        p
    }
}

guest_fn! { fn _Getdays() -> *mut u8 { unsafe { malloc_cstr(&name_table()) } } }
guest_fn! { fn _Getmonths() -> *mut u8 { unsafe { malloc_cstr(&month_table()) } } }
guest_fn! { fn _W_Getdays() -> *mut u16 { unsafe { malloc_wstr(&name_table()) } } }
guest_fn! { fn _W_Getmonths() -> *mut u16 { unsafe { malloc_wstr(&month_table()) } } }
guest_fn! {
    /// Opaque token (the UCRT returns a copy of its time-names struct); only ever passed back to `_Strftime`/`_free_base`.
    fn _Gettnames() -> *mut u8 { unsafe { libc::calloc(1, 64) as *mut u8 } }
}
guest_fn! { fn _W_Gettnames() -> *mut u8 { unsafe { libc::calloc(1, 64) as *mut u8 } } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        _time64,
        _difftime64,
        _ftime64,
        _gmtime64,
        _gmtime64_s,
        _localtime64_s,
        _mktime64,
        _mkgmtime64,
        strftime,
        _Strftime,
        _Wcsftime,
        _Getdays,
        _Getmonths,
        _W_Getdays,
        _W_Getmonths,
        _Gettnames,
        _W_Gettnames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tm_layout() {
        assert_eq!(std::mem::size_of::<Tm>(), 36);
    }

    #[test]
    fn gmtime_conversions() {
        unsafe {
            let t = 1_000_000_000i64; // 2001-09-09 01:46:40 UTC, a Sunday
            let mut tm = Tm::default();
            assert_eq!(_gmtime64_s(&mut tm, &t), 0);
            assert_eq!(
                tm,
                Tm {
                    sec: 40,
                    min: 46,
                    hour: 1,
                    mday: 9,
                    mon: 8,
                    year: 101,
                    wday: 0,
                    yday: 251,
                    isdst: 0
                }
            );
            let p = _gmtime64(&0);
            assert_eq!((*p).year, 70);
            assert_eq!((*p).wday, 4);
            // leap day
            let t = 951_782_400i64; // 2000-02-29
            assert_eq!(_localtime64_s(&mut tm, &t), 0);
            assert_eq!((tm.year, tm.mon, tm.mday, tm.yday), (100, 1, 29, 59));
            // out of range
            assert_eq!(_gmtime64_s(&mut tm, &-1), EINVAL);
            assert_eq!(tm.year, -1);
            assert!(_gmtime64(&(MAX_TIME + 1)).is_null());
            assert_eq!(_gmtime64_s(&mut tm, &MAX_TIME), 0);
            assert_eq!(tm.year, 1100);
            assert_eq!(_gmtime64_s(std::ptr::null_mut(), &0), EINVAL);
        }
    }

    #[test]
    fn mktime_normalises() {
        unsafe {
            let mut tm = Tm {
                sec: 40,
                min: 46,
                hour: 1,
                mday: 9,
                mon: 8,
                year: 101,
                wday: 0,
                yday: 0,
                isdst: -1,
            };
            assert_eq!(_mkgmtime64(&mut tm), 1_000_000_000);
            assert_eq!((tm.yday, tm.wday, tm.isdst), (251, 0, 0));
            // 31 Feb 2001 25:61:61 normalises to 4 Mar 2001 02:02:01
            let mut tm = Tm {
                sec: 61,
                min: 61,
                hour: 25,
                mday: 31,
                mon: 1,
                year: 101,
                ..Default::default()
            };
            let t = _mktime64(&mut tm);
            assert_eq!(
                (tm.mon, tm.mday, tm.hour, tm.min, tm.sec, tm.year),
                (2, 4, 2, 2, 1, 101)
            );
            assert_eq!(t, 983_671_321);
            // month overflow rolls the year
            let mut tm = Tm {
                mday: 1,
                mon: 14,
                year: 99,
                ..Default::default()
            };
            assert!(_mktime64(&mut tm) > 0);
            assert_eq!((tm.year, tm.mon), (100, 2));
            let mut tm = Tm {
                mday: 1,
                mon: 0,
                year: 50,
                ..Default::default()
            };
            assert_eq!(_mktime64(&mut tm), -1);
            assert_eq!(_mktime64(std::ptr::null_mut()), -1);
        }
    }

    fn fmt(f: &str, tm: &Tm, max: usize) -> (usize, String) {
        let mut buf = vec![0xAAu8; max.max(1)];
        let c = std::ffi::CString::new(f).unwrap();
        let n = unsafe { strftime(buf.as_mut_ptr(), max, c.as_ptr() as *const u8, tm) };
        (n, unsafe { crate::util::cstr(buf.as_ptr()) })
    }

    #[test]
    fn strftime_formats() {
        let tm = Tm {
            sec: 40,
            min: 46,
            hour: 13,
            mday: 9,
            mon: 8,
            year: 101,
            wday: 0,
            yday: 251,
            isdst: 0,
        };
        assert_eq!(
            fmt("%Y-%m-%d %H:%M:%S", &tm, 64),
            (19, "2001-09-09 13:46:40".into())
        );
        assert_eq!(
            fmt("%a %A %b %B %p %I %j %%", &tm, 64).1,
            "Sun Sunday Sep September PM 01 252 %"
        );
        assert_eq!(fmt("%c", &tm, 64).1, "09/09/01 13:46:40");
        assert_eq!(
            fmt("%x|%X|%D|%F|%T|%R", &tm, 80).1,
            "09/09/01|13:46:40|09/09/01|2001-09-09|13:46:40|13:46"
        );
        assert_eq!(
            fmt("%e|%#d|%#I|%u|%w|%U|%W|%V|%G|%g|%C|%y", &tm, 80).1,
            " 9|9|1|7|0|36|36|36|2001|01|20|01"
        );
        assert_eq!(fmt("%z %Z", &tm, 20).1, "+0000 UTC");
        // overflow returns 0
        assert_eq!(fmt("%Y-%m-%d", &tm, 10).0, 0);
        assert_eq!(fmt("%Y-%m-%d", &tm, 11).0, 10);
        // unknown conversion and bad tm
        assert_eq!(fmt("%Q", &tm, 10).0, 0);
        let bad = Tm { mon: 12, ..tm };
        assert_eq!(fmt("%Y", &bad, 10).0, 0);
        // ISO week at year boundaries: 2021-01-01 is Friday, ISO 2020-W53
        let jan1 = Tm {
            sec: 0,
            min: 0,
            hour: 0,
            mday: 1,
            mon: 0,
            year: 121,
            wday: 5,
            yday: 0,
            isdst: 0,
        };
        assert_eq!(fmt("%G-W%V", &jan1, 20).1, "2020-W53");
    }

    #[test]
    fn wide_and_tables() {
        unsafe {
            let tm = Tm {
                sec: 1,
                min: 2,
                hour: 3,
                mday: 4,
                mon: 5,
                year: 120,
                wday: 4,
                yday: 155,
                isdst: 0,
            };
            let f: Vec<u16> = "%H:%M:%S %b".encode_utf16().chain([0]).collect();
            let mut b = [0u16; 16];
            assert_eq!(_Wcsftime(b.as_mut_ptr(), 16, f.as_ptr(), &tm, 0), 12);
            assert_eq!(crate::util::wstr(b.as_ptr()), "03:02:01 Jun");
            let d = _Getdays();
            assert!(crate::util::cstr(d).starts_with(":Sun:Sunday:Mon:Monday"));
            libc::free(d as *mut libc::c_void);
            let m = _W_Getmonths();
            assert!(crate::util::wstr(m).ends_with(":Dec:December"));
            libc::free(m as *mut libc::c_void);
            libc::free(_Gettnames() as *mut libc::c_void);
        }
    }

    #[test]
    fn clock_functions() {
        unsafe {
            let mut t = 0i64;
            let r = _time64(&mut t);
            assert_eq!(r, t);
            assert!(t > 1_700_000_000);
            assert_eq!(_difftime64(10, 4), 6.0);
            let mut tb = [0u8; 16];
            _ftime64(tb.as_mut_ptr());
            assert!((*(tb.as_ptr() as *const i64) - t).abs() <= 1);
            assert!(*(tb.as_ptr().add(8) as *const u16) < 1000);
        }
    }
}
