//! api-ms-win-crt-math: forwards to the host libm. `long double` is `double` on Windows; `long` is 32-bit.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::registry::Registry;

unsafe extern "C" {
    #[link_name = "frexp"]
    fn frexp_c(x: f64, e: *mut i32) -> f64;
    #[link_name = "ldexp"]
    fn ldexp_c(x: f64, e: i32) -> f64;
    #[link_name = "erff"]
    fn erff_c(x: f32) -> f32;
    #[link_name = "nextafterf"]
    fn nextafterf_c(x: f32, y: f32) -> f32;
    #[link_name = "remainderf"]
    fn remainderf_c(x: f32, y: f32) -> f32;
}

macro_rules! unary {
    ($($name:ident: $t:ty => $f:ident),* $(,)?) => {
        $( guest_fn! { fn $name(x: $t) -> $t { x.$f() } } )*
    };
}

unary! {
    acos: f64 => acos, acosf: f32 => acos, asin: f64 => asin, asinf: f32 => asin,
    atan: f64 => atan, atanf: f32 => atan, cos: f64 => cos, cosf: f32 => cos,
    sin: f64 => sin, sinf: f32 => sin, tan: f64 => tan, tanf: f32 => tan,
    exp: f64 => exp, expf: f32 => exp, exp2: f64 => exp2, exp2f: f32 => exp2,
    log: f64 => ln, logf: f32 => ln, log2: f64 => log2, log2f: f32 => log2,
    log10f: f32 => log10, cbrtf: f32 => cbrt, ceilf: f32 => ceil, sinhf: f32 => sinh,
}

guest_fn! { fn atan2(y: f64, x: f64) -> f64 { y.atan2(x) } }
guest_fn! { fn atan2f(y: f32, x: f32) -> f32 { y.atan2(x) } }
guest_fn! { fn pow(x: f64, y: f64) -> f64 { x.powf(y) } }
guest_fn! { fn powf(x: f32, y: f32) -> f32 { x.powf(y) } }
guest_fn! { fn fmod(x: f64, y: f64) -> f64 { x % y } }
guest_fn! { fn fmodf(x: f32, y: f32) -> f32 { x % y } }
guest_fn! { fn erff(x: f32) -> f32 { unsafe { self::erff_c(x) } } }
guest_fn! { fn remainderf(x: f32, y: f32) -> f32 { unsafe { self::remainderf_c(x, y) } } }
guest_fn! { fn nextafterf(x: f32, y: f32) -> f32 { unsafe { self::nextafterf_c(x, y) } } }

// `long double` is 64-bit on Windows, so the second argument arrives as a double.
guest_fn! {
    fn nexttowardf(x: f32, y: f64) -> f32 {
        if x.is_nan() || y.is_nan() {
            return f32::NAN;
        }
        let xd = x as f64;
        if xd == y {
            return y as f32;
        }
        unsafe { self::nextafterf_c(x, if y > xd { f32::INFINITY } else { f32::NEG_INFINITY }) }
    }
}

guest_fn! {
    fn frexp(x: f64, e: *mut i32) -> f64 {
        let mut ex = 0;
        let m = unsafe { self::frexp_c(x, &mut ex) };
        if !e.is_null() {
            unsafe { e.write_unaligned(ex) };
        }
        m
    }
}

guest_fn! { fn ldexp(x: f64, e: i32) -> f64 { unsafe { self::ldexp_c(x, e) } } }

guest_fn! {
    fn modf(x: f64, ip: *mut f64) -> f64 {
        let i = x.trunc();
        if !ip.is_null() {
            unsafe { ip.write_unaligned(i) };
        }
        if x.is_infinite() { 0.0f64.copysign(x) } else { (x - i).copysign(x) }
    }
}

guest_fn! {
    fn modff(x: f32, ip: *mut f32) -> f32 {
        let i = x.trunc();
        if !ip.is_null() {
            unsafe { ip.write_unaligned(i) };
        }
        if x.is_infinite() { 0.0f32.copysign(x) } else { (x - i).copysign(x) }
    }
}

guest_fn! {
    /// Rounds half away from zero into a 32-bit `long`; out-of-range and NaN give LONG_MIN (as the x86 hardware does).
    fn lroundf(x: f32) -> i32 {
        let r = x.round();
        if r.is_nan() || r >= 2147483648.0 || r < -2147483648.0 { i32::MIN } else { r as i32 }
    }
}

// FP classification: FP_NAN=2, FP_INFINITE=1, FP_NORMAL=-1, FP_SUBNORMAL=-2, FP_ZERO=0.
fn classify_d(x: f64) -> i16 {
    use std::num::FpCategory::*;
    match x.classify() {
        Nan => 2,
        Infinite => 1,
        Normal => -1,
        Subnormal => -2,
        Zero => 0,
    }
}

guest_fn! { fn _dtest(p: *const f64) -> i16 { classify_d(unsafe { p.read_unaligned() }) } }
guest_fn! {
    fn _fdtest(p: *const f32) -> i16 { classify_d(unsafe { p.read_unaligned() } as f64) }
}
guest_fn! { fn _fdsign(x: f32) -> i32 { if x.is_sign_negative() { 0x8000 } else { 0 } } }
guest_fn! { fn _isnan(x: f64) -> i32 { x.is_nan() as i32 } }

static USER_MATHERR: AtomicUsize = AtomicUsize::new(0);

guest_fn! {
    /// Stored but never invoked: the host libm does not report `_exception` records.
    fn __setusermatherr(h: usize) {
        USER_MATHERR.store(h, Ordering::SeqCst);
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        acos,
        acosf,
        asin,
        asinf,
        atan,
        atanf,
        atan2,
        atan2f,
        cos,
        cosf,
        sin,
        sinf,
        tan,
        tanf,
        exp,
        expf,
        exp2,
        exp2f,
        log,
        logf,
        log2,
        log2f,
        log10f,
        cbrtf,
        ceilf,
        sinhf,
        pow,
        powf,
        fmod,
        fmodf,
        erff,
        remainderf,
        nextafterf,
        nexttowardf,
        frexp,
        ldexp,
        modf,
        modff,
        lroundf,
        _dtest,
        _fdtest,
        _fdsign,
        _isnan,
        __setusermatherr
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_semantics() {
        unsafe {
            assert_eq!(pow(2.0, 10.0), 1024.0);
            assert_eq!(powf(2.0, 0.5), 2f32.sqrt());
            assert_eq!(atan2(1.0, 1.0), std::f64::consts::FRAC_PI_4);
            assert_eq!(fmod(-5.5, 2.0), -1.5);
            assert_eq!(fmodf(5.5, 2.0), 1.5);
            let mut e = 0;
            assert_eq!(frexp(8.0, &mut e), 0.5);
            assert_eq!(e, 4);
            assert_eq!(ldexp(0.5, 4), 8.0);
            let mut ip = 0.0;
            assert_eq!(modf(-3.25, &mut ip), -0.25);
            assert_eq!(ip, -3.0);
            let mut ipf = 0.0f32;
            assert_eq!(modff(2.5, &mut ipf), 0.5);
            assert_eq!(ipf, 2.0);
            assert_eq!(lroundf(2.5), 3);
            assert_eq!(lroundf(-2.5), -3);
            assert_eq!(lroundf(1e20), i32::MIN);
            assert_eq!(remainderf(5.0, 3.0), -1.0);
            assert_eq!(nextafterf(1.0, 2.0), f32::from_bits(0x3F80_0001));
            assert_eq!(nexttowardf(1.0, 0.5), f32::from_bits(0x3F7F_FFFF));
            assert_eq!(nexttowardf(1.0, 1.0), 1.0);
            assert_eq!(ceilf(1.2), 2.0);
            assert!((erff(0.5) - 0.5204999).abs() < 1e-6);
            assert_eq!(cbrtf(27.0), 3.0);
            assert_eq!(log2(8.0), 3.0);
            assert_eq!(exp2f(3.0), 8.0);
            assert_eq!(
                (
                    _dtest(&f64::NAN),
                    _dtest(&f64::INFINITY),
                    _dtest(&1.0),
                    _dtest(&5e-324),
                    _dtest(&0.0)
                ),
                (2, 1, -1, -2, 0)
            );
            assert_eq!(_fdtest(&1.0f32), -1);
            assert_eq!(
                (_fdsign(-1.0), _fdsign(1.0), _isnan(f64::NAN), _isnan(1.0)),
                (0x8000, 0, 1, 0)
            );
        }
    }
}
