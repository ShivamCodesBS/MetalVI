//! en-US locale answers, date/time formatting, FormatMessageA.

use super::sysinfo::SystemTime;
use super::{ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, clen, emit, log_once, wlen};
use crate::registry::Registry;
use crate::teb::set_last_error;
use crate::util::{cstr, wstr};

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

fn is_en_us(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(n) => {
            let n = n.to_ascii_lowercase();
            n.is_empty() || n == "en-us" || n == "en" || n == "!x-sys-default-locale"
        }
    }
}

unsafe fn opt_name(p: *const u16) -> Option<String> {
    if p.is_null() { None } else { Some(wstr(p)) }
}

fn locale_string(t: u32) -> Option<String> {
    let s = match t {
        0x1 => "0409",
        0x2 | 0x72 | 0x73 => "English (United States)",
        0x3 => "ENU",
        0x4 | 0x1001 => "English",
        0x5 => "1",
        0x7 => "USA",
        0x8 | 0x1002 => "United States",
        0xB => "437",
        0xC => ",",
        0xD => "1",
        0xE => ".",
        0xF => ",",
        0x10 | 0x18 => "3;0",
        0x11 | 0x19 => "2",
        0x12 => "1",
        0x13 => "0123456789",
        0x14 => "$",
        0x15 => "USD",
        0x16 => ".",
        0x17 => ",",
        0x1B => "0",
        0x1C => "0",
        0x1D => "/",
        0x1E => ":",
        0x1F => "M/d/yyyy",
        0x20 => "dddd, MMMM d, yyyy",
        0x21 => "0",
        0x22 => "0", // ILDATE: "dddd, MMMM d, yyyy" is month-day-year
        0x23 => "0",
        0x24 => "1",
        0x25 | 0x26 | 0x27 => "0",
        0x28 => "AM",
        0x29 => "PM",
        0x50 => "",
        0x51 => "-",
        0x59 => "en",
        0x5A => "US",
        0x5C => "en-US",
        0x6D => "en",
        0x67 => "eng",
        0x68 => "USA",
        0x78 => "MMMM d",
        0x79 => "h:mm tt",
        0x1003 => "h:mm:ss tt",
        0x1004 => "1252",
        0x1005 => "0",
        0x1006 => "MMMM yyyy",
        0x1009 => "1",
        0x100A => "1",
        0x100C => "6",
        0x100D => "0",
        0x100E | 0x100F => "",
        0x1010 => "1",
        0x1011 => "10000",
        0x1012 => "37",
        0x1014 => "1",
        0x2A..=0x30 => return Some(DAYS[((t - 0x2A + 1) % 7) as usize].to_string()),
        0x31..=0x37 => return Some(DAYS[((t - 0x31 + 1) % 7) as usize][..3].to_string()),
        0x38..=0x43 => return Some(MONTHS[(t - 0x38) as usize].to_string()),
        0x44..=0x4F => return Some(MONTHS[(t - 0x44) as usize][..3].to_string()),
        _ => return None,
    };
    Some(s.to_string())
}

unsafe fn out_wstr(s: &str, dst: *mut u16, cap: i32) -> i32 {
    let v: Vec<u16> = s.encode_utf16().chain([0]).collect();
    emit(&v, dst, cap)
}

guest_fn! {
    fn GetLocaleInfoEx(name: *const u16, lctype: u32, buf: *mut u16, cch: i32) -> i32 {
        let nm = opt_name(name);
        if !is_en_us(nm.as_deref()) {
            log_once(&format!("gli:{nm:?}"), || format!("[xhost] GetLocaleInfoEx: unsupported locale {nm:?}"));
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let t = lctype & 0x0FFF_FFFF;
        let Some(s) = locale_string(t) else {
            log_once(&format!("gli:t{t:#x}"), || format!("[xhost] GetLocaleInfoEx: unknown LCTYPE {t:#x}"));
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if lctype & 0x2000_0000 != 0 {
            let v = if t == 1 { Some(0x409) } else { s.parse::<u32>().ok() };
            let Some(v) = v else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if cch == 0 {
                return 2;
            }
            if cch < 2 || buf.is_null() {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            (buf as *mut u32).write_unaligned(v);
            return 2;
        }
        out_wstr(&s, buf, cch)
    }
}

guest_fn! { fn GetUserDefaultLocaleName(buf: *mut u16, cch: i32) -> i32 { out_wstr("en-US", buf, cch) } }
guest_fn! { fn GetUserDefaultGeoName(buf: *mut u16, cch: i32) -> i32 { out_wstr("US", buf, cch) } }

guest_fn! {
    fn LocaleNameToLCID(name: *const u16, _flags: u32) -> u32 {
        match opt_name(name).map(|n| n.to_ascii_lowercase()).as_deref() {
            None | Some("en-us") | Some("!x-sys-default-locale") => 0x409,
            Some("") => 0x7F,
            Some("en") => 0x9,
            Some(n) => {
                log_once(&format!("l2l:{n}"), || format!("[xhost] LocaleNameToLCID: unsupported locale {n}"));
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }
}

fn dow(y: i32, m: i32, d: i32) -> usize {
    const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if m < 3 { y - 1 } else { y };
    ((y + y / 4 - y / 100 + y / 400 + T[(m - 1) as usize] + d) % 7) as usize
}

fn valid_date(st: &SystemTime) -> bool {
    let leap = (st.year % 4 == 0 && st.year % 100 != 0) || st.year % 400 == 0;
    let dim = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    (1601..=30827).contains(&st.year)
        && (1..=12).contains(&st.month)
        && st.day >= 1
        && st.day <= dim[(st.month - 1) as usize].max(1)
}

fn valid_time(st: &SystemTime) -> bool {
    st.hour < 24 && st.minute < 60 && st.second < 60 && st.millis < 1000
}

/// Expand a Windows picture; `f` maps (letter, run length) to replacement text, or None for a literal run.
fn picture(pic: &str, f: impl Fn(char, usize) -> Option<String>) -> String {
    let cs: Vec<char> = pic.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c == '\'' {
            i += 1;
            while i < cs.len() {
                if cs[i] == '\'' {
                    if cs.get(i + 1) == Some(&'\'') {
                        out.push('\'');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(cs[i]);
                i += 1;
            }
            continue;
        }
        let mut n = 1;
        while cs.get(i + n) == Some(&c) {
            n += 1;
        }
        match f(c, n) {
            Some(s) => {
                out.push_str(&s);
                i += n;
            }
            None => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

pub fn format_date(pic: &str, st: &SystemTime) -> String {
    let wd = dow(st.year as i32, st.month as i32, st.day as i32);
    picture(pic, |c, n| match c {
        'd' => Some(match n {
            1 => st.day.to_string(),
            2 => format!("{:02}", st.day),
            3 => DAYS[wd][..3].to_string(),
            _ => DAYS[wd].to_string(),
        }),
        'M' => Some(match n {
            1 => st.month.to_string(),
            2 => format!("{:02}", st.month),
            3 => MONTHS[(st.month - 1) as usize][..3].to_string(),
            _ => MONTHS[(st.month - 1) as usize].to_string(),
        }),
        'y' => Some(match n {
            1 => (st.year % 100).to_string(),
            2 => format!("{:02}", st.year % 100),
            _ => format!("{:04}", st.year),
        }),
        'g' => Some("A.D.".to_string()),
        _ => None,
    })
}

pub fn format_time(pic: &str, st: &SystemTime) -> String {
    let h12 = if st.hour % 12 == 0 { 12 } else { st.hour % 12 };
    picture(pic, |c, n| match c {
        'h' => Some(if n == 1 {
            h12.to_string()
        } else {
            format!("{h12:02}")
        }),
        'H' => Some(if n == 1 {
            st.hour.to_string()
        } else {
            format!("{:02}", st.hour)
        }),
        'm' => Some(if n == 1 {
            st.minute.to_string()
        } else {
            format!("{:02}", st.minute)
        }),
        's' => Some(if n == 1 {
            st.second.to_string()
        } else {
            format!("{:02}", st.second)
        }),
        't' => {
            let s = if st.hour < 12 { "AM" } else { "PM" };
            Some(if n == 1 {
                s[..1].to_string()
            } else {
                s.to_string()
            })
        }
        _ => None,
    })
}

guest_fn! {
    fn GetDateFormatEx(locale: *const u16, flags: u32, date: *const SystemTime, format: *const u16, buf: *mut u16, cch: i32, _cal: *const u16) -> i32 {
        if !is_en_us(opt_name(locale).as_deref()) || cch < 0 || (!format.is_null() && flags & 0x8B != 0) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let st = if date.is_null() { SystemTime::now_local() } else { date.read_unaligned() };
        if !valid_date(&st) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let pic = if !format.is_null() {
            wstr(format)
        } else if flags & 0x2 != 0 {
            "dddd, MMMM d, yyyy".into()
        } else if flags & 0x8 != 0 {
            "MMMM yyyy".into()
        } else if flags & 0x80 != 0 {
            "MMMM d".into()
        } else {
            "M/d/yyyy".into()
        };
        out_wstr(&format_date(&pic, &st), buf, cch)
    }
}

guest_fn! {
    fn GetTimeFormatEx(locale: *const u16, flags: u32, time: *const SystemTime, format: *const u16, buf: *mut u16, cch: i32) -> i32 {
        if !is_en_us(opt_name(locale).as_deref()) || cch < 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let st = if time.is_null() { SystemTime::now_local() } else { time.read_unaligned() };
        if !valid_time(&st) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let pic: String = if !format.is_null() {
            wstr(format)
        } else {
            let h = if flags & 0x8 != 0 { "HH" } else { "h" };
            let mut p = if flags & 0x1 != 0 {
                h.to_string()
            } else if flags & 0x2 != 0 {
                format!("{h}:mm")
            } else {
                format!("{h}:mm:ss")
            };
            if flags & (0x4 | 0x8) == 0 {
                p.push_str(" tt");
            }
            p
        };
        out_wstr(&format_time(&pic, &st), buf, cch)
    }
}

/// Expand FormatMessage `%n` inserts. `args` is an array of 64-bit slots (also the x64 va_list layout).
unsafe fn expand_inserts(msg: &[u8], args: *const u64) -> Result<Vec<u8>, u32> {
    let mut out = Vec::with_capacity(msg.len());
    let mut i = 0;
    while i < msg.len() {
        if msg[i] != b'%' {
            out.push(msg[i]);
            i += 1;
            continue;
        }
        i += 1;
        let Some(&c) = msg.get(i) else { break };
        i += 1;
        match c {
            b'0' => break,
            b'1'..=b'9' => {
                let mut n = (c - b'0') as usize;
                if let Some(d) = msg.get(i).filter(|d| d.is_ascii_digit()) {
                    n = n * 10 + (d - b'0') as usize;
                    i += 1;
                }
                let mut fmt = "s".to_string();
                if msg.get(i) == Some(&b'!') {
                    if let Some(end) = msg[i + 1..].iter().position(|&b| b == b'!') {
                        fmt = String::from_utf8_lossy(&msg[i + 1..i + 1 + end]).into_owned();
                        i += end + 2;
                    }
                }
                if args.is_null() {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                let a = args.add(n - 1).read_unaligned();
                let width: usize = fmt
                    .trim_start_matches('0')
                    .trim_end_matches(|c: char| c.is_alphabetic())
                    .parse()
                    .unwrap_or(0);
                let zero = fmt.starts_with('0');
                let s = match fmt.trim_start_matches(|c: char| c.is_ascii_digit()) {
                    "d" | "i" => (a as i32).to_string(),
                    "u" => (a as u32).to_string(),
                    "x" => format!("{:x}", a as u32),
                    "X" => format!("{:X}", a as u32),
                    "c" => ((a as u8) as char).to_string(),
                    "p" => format!("{a:016X}"),
                    "ls" | "S" | "ws" => {
                        if a == 0 {
                            "(null)".into()
                        } else {
                            wstr(a as *const u16)
                        }
                    }
                    _ => {
                        if a == 0 {
                            "(null)".into()
                        } else {
                            cstr(a as *const u8)
                        }
                    }
                };
                let pad = width.saturating_sub(s.chars().count());
                if pad > 0 {
                    out.extend(std::iter::repeat_n(if zero { b'0' } else { b' ' }, pad));
                }
                out.extend_from_slice(s.as_bytes());
            }
            b'n' => out.extend_from_slice(b"\r\n"),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            other => out.push(other),
        }
    }
    Ok(out)
}

guest_fn! {
    fn FormatMessageA(flags: u32, source: *const u8, msgid: u32, _lang: u32, buf: *mut u8, size: u32, args: *const u64) -> u32 {
        const ALLOC: u32 = 0x100;
        const IGNORE: u32 = 0x200;
        const FROM_STRING: u32 = 0x400;
        const FROM_SYSTEM: u32 = 0x1000;
        let raw: Vec<u8> = if flags & FROM_STRING != 0 {
            if source.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            std::slice::from_raw_parts(source, clen(source)).to_vec()
        } else if flags & FROM_SYSTEM != 0 {
            format!("Error 0x{msgid:08X}").into_bytes()
        } else {
            log_once("fm:other", || "[xhost] STUB FormatMessageA: only FROM_STRING and FROM_SYSTEM are supported".into());
            set_last_error(1813); // ERROR_RESOURCE_TYPE_NOT_FOUND
            return 0;
        };
        let mut msg = if flags & IGNORE != 0 || flags & FROM_STRING == 0 {
            raw
        } else {
            match expand_inserts(&raw, args) {
                Ok(m) => m,
                Err(e) => {
                    set_last_error(e);
                    return 0;
                }
            }
        };
        let len = msg.len();
        msg.push(0);
        if flags & ALLOC != 0 {
            if buf.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let p = libc::malloc((len + 1).max(size as usize)) as *mut u8;
            if p.is_null() {
                set_last_error(8); // ERROR_NOT_ENOUGH_MEMORY
                return 0;
            }
            std::ptr::copy_nonoverlapping(msg.as_ptr(), p, len + 1);
            (buf as *mut usize).write_unaligned(p as usize);
            return len as u32;
        }
        if buf.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if len + 1 > size as usize {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        std::ptr::copy_nonoverlapping(msg.as_ptr(), buf, len + 1);
        len as u32
    }
}

pub fn register(r: &mut Registry) {
    let _ = wlen;
    reg!(
        r,
        GetLocaleInfoEx,
        GetUserDefaultLocaleName,
        GetUserDefaultGeoName,
        LocaleNameToLCID,
        GetDateFormatEx,
        GetTimeFormatEx,
        FormatMessageA
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    fn rd(b: &[u16]) -> String {
        let n = b.iter().position(|&u| u == 0).unwrap_or(b.len());
        String::from_utf16_lossy(&b[..n])
    }
    fn st(y: u16, mo: u16, d: u16, h: u16, mi: u16, s: u16) -> SystemTime {
        SystemTime {
            year: y,
            month: mo,
            day_of_week: 0,
            day: d,
            hour: h,
            minute: mi,
            second: s,
            millis: 0,
        }
    }

    #[test]
    fn locale_info() {
        unsafe {
            crate::teb::setup_thread();
            let mut b = [0u16; 32];
            assert_eq!(GetUserDefaultLocaleName(b.as_mut_ptr(), 32), 6);
            assert_eq!(rd(&b), "en-US");
            assert_eq!(GetUserDefaultLocaleName(b.as_mut_ptr(), 3), 0);
            assert_eq!(crate::teb::last_error(), 122);
            assert_eq!(GetUserDefaultGeoName(std::ptr::null_mut(), 0), 3);
            assert_eq!(
                GetLocaleInfoEx(w("en-US").as_ptr(), 0x5C, b.as_mut_ptr(), 32),
                6
            );
            assert_eq!(
                GetLocaleInfoEx(std::ptr::null(), 0x0E, b.as_mut_ptr(), 32),
                2
            );
            assert_eq!(rd(&b), ".");
            let mut n = [0u16; 2];
            assert_eq!(
                GetLocaleInfoEx(std::ptr::null(), 0x2000_0000 | 0x1004, n.as_mut_ptr(), 2),
                2
            );
            assert_eq!(n[0], 1252);
            assert_eq!(
                GetLocaleInfoEx(std::ptr::null(), 0x2A, b.as_mut_ptr(), 32),
                7
            );
            assert_eq!(rd(&b), "Monday");
            assert_eq!(
                GetLocaleInfoEx(std::ptr::null(), 0xDEAD, b.as_mut_ptr(), 32),
                0
            );
            assert_eq!(crate::teb::last_error(), 87);
            assert_eq!(LocaleNameToLCID(w("en-US").as_ptr(), 0), 0x409);
        }
    }

    /// msvcp140's `_Getdateorder`: `GetLocaleInfoEx(___lc_locale_name_func()[5], LOCALE_ILDATE, buf, 2)`
    /// with the name NULL in the C locale; "0" (month-day-year) for en-US.
    #[test]
    fn long_date_order_with_the_c_locales_null_name() {
        unsafe {
            crate::teb::setup_thread();
            let mut b = [0xffffu16; 2];
            assert_eq!(
                GetLocaleInfoEx(std::ptr::null(), 0x22, b.as_mut_ptr(), 2),
                2
            );
            assert_eq!(rd(&b), "0");
            // "C" is not a Windows locale name.
            assert_eq!(GetLocaleInfoEx(w("C").as_ptr(), 0x22, b.as_mut_ptr(), 2), 0);
            assert_eq!(crate::teb::last_error(), 87);
        }
    }

    #[test]
    fn date_time() {
        let d = st(2024, 3, 5, 14, 7, 9);
        assert_eq!(format_date("M/d/yyyy", &d), "3/5/2024");
        assert_eq!(
            format_date("dddd, MMMM d, yyyy", &d),
            "Tuesday, March 5, 2024"
        );
        assert_eq!(
            format_date("ddd dd-MMM-yy 'on' 'it''s'", &d),
            "Tue 05-Mar-24 on it's"
        );
        assert_eq!(format_time("h:mm:ss tt", &d), "2:07:09 PM");
        assert_eq!(format_time("HH:mm t", &d), "14:07 P");
        unsafe {
            let mut b = [0u16; 32];
            assert_eq!(
                GetDateFormatEx(
                    std::ptr::null(),
                    2,
                    &d,
                    std::ptr::null(),
                    b.as_mut_ptr(),
                    32,
                    std::ptr::null()
                ),
                23
            );
            assert_eq!(
                GetTimeFormatEx(
                    std::ptr::null(),
                    0,
                    &d,
                    std::ptr::null(),
                    b.as_mut_ptr(),
                    32
                ),
                11
            );
            assert_eq!(rd(&b), "2:07:09 PM");
            assert_eq!(
                GetTimeFormatEx(
                    std::ptr::null(),
                    2 | 4,
                    &d,
                    std::ptr::null(),
                    b.as_mut_ptr(),
                    32
                ),
                5
            );
            assert_eq!(rd(&b), "2:07");
            assert_eq!(
                GetTimeFormatEx(
                    std::ptr::null(),
                    0,
                    &d,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0
                ),
                11
            );
            let bad = st(2024, 13, 1, 0, 0, 0);
            assert_eq!(
                GetDateFormatEx(
                    std::ptr::null(),
                    0,
                    &bad,
                    std::ptr::null(),
                    b.as_mut_ptr(),
                    32,
                    std::ptr::null()
                ),
                0
            );
        }
    }

    #[test]
    fn format_message() {
        unsafe {
            crate::teb::setup_thread();
            let mut b = [0u8; 64];
            let n = FormatMessageA(
                0x1000,
                std::ptr::null(),
                5,
                0,
                b.as_mut_ptr(),
                64,
                std::ptr::null(),
            );
            assert_eq!(&b[..n as usize], b"Error 0x00000005");
            assert_eq!(
                FormatMessageA(
                    0x1000,
                    std::ptr::null(),
                    5,
                    0,
                    b.as_mut_ptr(),
                    4,
                    std::ptr::null()
                ),
                0
            );
            assert_eq!(crate::teb::last_error(), 122);
            let n = FormatMessageA(
                0x400 | 0x200,
                c"hi %1 %%".as_ptr() as *const u8,
                0,
                0,
                b.as_mut_ptr(),
                64,
                std::ptr::null(),
            );
            assert_eq!(&b[..n as usize], b"hi %1 %%");
            let args = [c"bob".as_ptr() as u64, 42u64];
            let n = FormatMessageA(
                0x400,
                c"hi %1, %2!03d!%n".as_ptr() as *const u8,
                0,
                0,
                b.as_mut_ptr(),
                64,
                args.as_ptr(),
            );
            assert_eq!(&b[..n as usize], b"hi bob, 042\r\n");
            let mut p = 0usize;
            let n = FormatMessageA(
                0x100 | 0x400,
                c"abc".as_ptr() as *const u8,
                0,
                0,
                &mut p as *mut usize as *mut u8,
                0,
                std::ptr::null(),
            );
            assert_eq!(n, 3);
            assert_eq!(cstr(p as *const u8), "abc");
            libc::free(p as *mut libc::c_void);
        }
    }
}
