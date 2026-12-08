//! FILETIME (100 ns since 1601-01-01 UTC) and SYSTEMTIME conversions.

use super::{err, fail};
use crate::registry::Registry;

/// Seconds between 1601-01-01 and 1970-01-01.
const EPOCH_DIFF: i64 = 11_644_473_600;
const TICKS: i64 = 10_000_000;

pub fn unix_to_filetime(sec: i64, nsec: i64) -> u64 {
    let t = (sec as i128 + EPOCH_DIFF as i128) * TICKS as i128 + (nsec as i128) / 100;
    t.clamp(0, i64::MAX as i128) as u64
}

pub fn filetime_to_unix(ft: u64) -> (i64, i64) {
    let ft = ft.min(i64::MAX as u64) as i64;
    (ft / TICKS - EPOCH_DIFF, (ft % TICKS) * 100)
}

/// SYSTEMTIME (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub milliseconds: u16,
}

/// Days since 1970-01-01 for a proleptic Gregorian date (H. Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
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
    (
        if m <= 2 {
            yoe + era * 400 + 1
        } else {
            yoe + era * 400
        },
        m,
        d,
    )
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub fn filetime_to_systemtime(ft: u64) -> Option<SystemTime> {
    if ft >= 0x8000_0000_0000_0000 {
        return None;
    }
    let ft = ft as i64;
    let total_secs = ft / TICKS - EPOCH_DIFF;
    let ms = (ft % TICKS) / 10_000;
    let days = total_secs.div_euclid(86_400);
    let sod = total_secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    Some(SystemTime {
        year: y as u16,
        month: m as u16,
        day_of_week: (days + 4).rem_euclid(7) as u16, // 1970-01-01 was a Thursday
        day: d as u16,
        hour: (sod / 3600) as u16,
        minute: (sod / 60 % 60) as u16,
        second: (sod % 60) as u16,
        milliseconds: ms as u16,
    })
}

pub fn systemtime_to_filetime(st: &SystemTime) -> Option<u64> {
    let (y, m, d) = (st.year as i64, st.month as i64, st.day as i64);
    if !(1601..=30827).contains(&y)
        || !(1..=12).contains(&m)
        || st.hour > 23
        || st.minute > 59
        || st.second > 59
        || st.milliseconds > 999
    {
        return None;
    }
    let mdays = [
        31,
        if is_leap(y) { 29 } else { 28 },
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
    if d < 1 || d > mdays[(m - 1) as usize] {
        return None;
    }
    let secs = days_from_civil(y, m, d) * 86_400
        + st.hour as i64 * 3600
        + st.minute as i64 * 60
        + st.second as i64;
    Some(((secs + EPOCH_DIFF) * TICKS + st.milliseconds as i64 * 10_000) as u64)
}

/// Current offset of local time from UTC, in seconds (Windows applies today's bias to any FILETIME).
fn local_bias_secs() -> i64 {
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            0
        } else {
            tm.tm_gmtoff as i64
        }
    }
}

fn shift(ft: u64, secs: i64) -> Option<u64> {
    let v = ft as i128 + secs as i128 * TICKS as i128;
    (0..=u64::MAX as i128).contains(&v).then_some(v as u64)
}

guest_fn! {
    fn FileTimeToLocalFileTime(utc: *const u64, local: *mut u64) -> i32 {
        if utc.is_null() || local.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        match shift(unsafe { utc.read_unaligned() }, local_bias_secs()) {
            Some(v) => {
                unsafe { local.write_unaligned(v) };
                1
            }
            None => fail(err::INVALID_PARAMETER, 0),
        }
    }
}

guest_fn! {
    fn LocalFileTimeToFileTime(local: *const u64, utc: *mut u64) -> i32 {
        if utc.is_null() || local.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        match shift(unsafe { local.read_unaligned() }, -local_bias_secs()) {
            Some(v) => {
                unsafe { utc.write_unaligned(v) };
                1
            }
            None => fail(err::INVALID_PARAMETER, 0),
        }
    }
}

guest_fn! {
    fn FileTimeToSystemTime(ft: *const u64, st: *mut SystemTime) -> i32 {
        if ft.is_null() || st.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        match filetime_to_systemtime(unsafe { ft.read_unaligned() }) {
            Some(s) => {
                unsafe { st.write_unaligned(s) };
                1
            }
            None => fail(err::INVALID_PARAMETER, 0),
        }
    }
}

guest_fn! {
    fn SystemTimeToFileTime(st: *const SystemTime, ft: *mut u64) -> i32 {
        if ft.is_null() || st.is_null() {
            return fail(err::INVALID_PARAMETER, 0);
        }
        match systemtime_to_filetime(&unsafe { st.read_unaligned() }) {
            Some(v) => {
                unsafe { ft.write_unaligned(v) };
                1
            }
            None => fail(err::INVALID_PARAMETER, 0),
        }
    }
}

guest_fn! {
    fn GetSystemTimePreciseAsFileTime(out: *mut u64) {
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
        if !out.is_null() {
            unsafe { out.write_unaligned(unix_to_filetime(ts.tv_sec, ts.tv_nsec)) };
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        FileTimeToLocalFileTime,
        LocalFileTimeToFileTime,
        FileTimeToSystemTime,
        SystemTimeToFileTime,
        GetSystemTimePreciseAsFileTime
    );
}
