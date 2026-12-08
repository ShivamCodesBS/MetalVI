use super::format::{self, format as fmt_core};
use super::fs::{self, Stat64};
use super::*;
use std::ffi::CString;

fn init() {
    crate::module::test_game_dir();
}

fn d(x: f64) -> u64 {
    x.to_bits()
}
fn w(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}
fn pw(v: &[u16]) -> u64 {
    v.as_ptr() as u64
}
fn cs(s: &str) -> CString {
    CString::new(s).unwrap()
}
fn pc(c: &CString) -> u64 {
    c.as_ptr() as u64
}

const WIDE_LEGACY: u64 = format::OPT_LEGACY_WIDE;

fn fmt_n(opts: u64, f: &str, args: &[u64]) -> Option<String> {
    let fu: Vec<u16> = f.bytes().map(|b| b as u16).collect();
    let r = unsafe { fmt_core(false, opts, &fu, args.as_ptr()) };
    r.ok.then(|| {
        String::from_utf8_lossy(&r.out.iter().map(|&u| u as u8).collect::<Vec<u8>>()).into_owned()
    })
}
fn fmt_w(opts: u64, f: &str, args: &[u64]) -> Option<String> {
    let fu: Vec<u16> = f.encode_utf16().collect();
    let r = unsafe { fmt_core(true, opts, &fu, args.as_ptr()) };
    r.ok.then(|| String::from_utf16_lossy(&r.out))
}

#[test]
fn printf_integers_and_strings() {
    let hello = cs("hello");
    let abc = cs("abc");
    let cases: Vec<(&str, Vec<u64>, &str)> = vec![
        ("%d", vec![42], "42"),
        ("%d", vec![(-42i32) as u32 as u64], "-42"),
        ("%5d|", vec![42], "   42|"),
        ("%-5d|", vec![42], "42   |"),
        ("%05d", vec![(-42i32) as u32 as u64], "-0042"),
        ("%+d % d", vec![5, 5], "+5  5"),
        ("%x %X %#x %#X", vec![255, 255, 255, 255], "ff FF 0xff 0XFF"),
        ("%#x", vec![0], "0"),
        ("%o %#o", vec![8, 8], "10 010"),
        ("%.3d", vec![5], "005"),
        ("%8.3d|", vec![5], "     005|"),
        ("%.0d|", vec![0], "|"),
        ("%u", vec![u64::MAX], "4294967295"),
        ("%lu", vec![u64::MAX], "4294967295"),
        ("%lld", vec![i64::MIN as u64], "-9223372036854775808"),
        ("%llu", vec![u64::MAX], "18446744073709551615"),
        ("%I64d", vec![(-1i64) as u64], "-1"),
        ("%I64u", vec![u64::MAX], "18446744073709551615"),
        ("%I32d", vec![0x1_0000_0005], "5"),
        ("%Id", vec![(-7i64) as u64], "-7"),
        ("%Iu", vec![u64::MAX], "18446744073709551615"),
        (
            "%zu %ju %tu",
            vec![1 << 40, 1 << 41, 1 << 42],
            "1099511627776 2199023255552 4398046511104",
        ),
        ("%hd", vec![0x12345], "9029"),
        ("%hu", vec![0x1ffff], "65535"),
        ("%hhd", vec![300], "44"),
        ("%hhu", vec![0x1ff], "255"),
        ("%*d|", vec![5, 42], "   42|"),
        ("%-*d|", vec![5, 42], "42   |"),
        ("%*d|", vec![(-5i32) as u32 as u64, 42], "42   |"),
        ("%.*d", vec![4, 7], "0007"),
        ("%c%c", vec![b'o' as u64, b'k' as u64], "ok"),
        ("%3c|%-3c|", vec![b'a' as u64, b'b' as u64], "  a|b  |"),
        (
            "%s|%10s|%-10s|%.2s",
            vec![pc(&hello), pc(&abc), pc(&abc), pc(&hello)],
            "hello|       abc|abc       |he",
        ),
        ("%.*s", vec![3, pc(&hello)], "hel"),
        ("%s", vec![0], "(null)"),
        ("%10s|", vec![0], "    (null)|"),
        ("%p", vec![0x1234], "0000000000001234"),
        ("%p", vec![0xdead_beef_cafe_f00d], "DEADBEEFCAFEF00D"),
        ("%%|%5%|", vec![], "%|%|"),
        ("100%", vec![], "100"),
        ("no args", vec![], "no args"),
    ];
    for (f, a, want) in cases {
        let got = fmt_n(WIDE_LEGACY, f, &a);
        // "%5%" pads nothing in our engine: accept the plain form
        assert_eq!(got.as_deref(), Some(want), "format {f:?}");
    }
}

#[test]
fn printf_floats() {
    let cases: Vec<(&str, Vec<u64>, &str)> = vec![
        ("%f", vec![d(3.14159)], "3.141590"),
        ("%.2f", vec![d(3.14159)], "3.14"),
        ("%.0f", vec![d(2.5)], "3"),
        ("%.0f", vec![d(0.5)], "1"),
        ("%.2f", vec![d(0.125)], "0.13"),
        ("%.2f", vec![d(2.675)], "2.67"),
        ("%10.3f|", vec![d(3.14159)], "     3.142|"),
        ("%-10.1f|", vec![d(3.14159)], "3.1       |"),
        ("%+.1f", vec![d(3.14159)], "+3.1"),
        ("% .1f", vec![d(3.14159)], " 3.1"),
        ("%010.2f", vec![d(-3.14159)], "-000003.14"),
        ("%#.0f", vec![d(3.0)], "3."),
        ("%f", vec![d(0.0)], "0.000000"),
        ("%f", vec![d(-0.0)], "-0.000000"),
        ("%f", vec![d(1e10)], "10000000000.000000"),
        ("%.3f", vec![d(0.0004)], "0.000"),
        ("%.3f", vec![d(0.0005)], "0.001"),
        ("%.0f", vec![d(0.4)], "0"),
        ("%.1f", vec![d(9.96)], "10.0"),
        ("%.20f", vec![d(0.1)], "0.10000000000000000555"),
        ("%e", vec![d(12345.678)], "1.234568e+04"),
        ("%E", vec![d(0.00012)], "1.200000E-04"),
        ("%.0e", vec![d(5.5)], "6e+00"),
        ("%#.0e", vec![d(5.0)], "5.e+00"),
        ("%e", vec![d(0.0)], "0.000000e+00"),
        ("%g", vec![d(100000.0)], "100000"),
        ("%g", vec![d(1000000.0)], "1e+06"),
        ("%g", vec![d(0.0001)], "0.0001"),
        ("%g", vec![d(0.00001)], "1e-05"),
        ("%g", vec![d(3.14)], "3.14"),
        ("%G", vec![d(1e-10)], "1E-10"),
        ("%.3g", vec![d(1234.5)], "1.23e+03"),
        ("%#g", vec![d(1.5)], "1.50000"),
        ("%g", vec![d(0.0)], "0"),
        ("%.10g", vec![d(0.1)], "0.1"),
        ("%.17g", vec![d(0.1)], "0.10000000000000001"),
        ("%a", vec![d(1.0)], "0x1.0000000000000p+0"),
        ("%.1a", vec![d(1.5)], "0x1.8p+0"),
        ("%f", vec![d(f64::INFINITY)], "inf"),
        ("%f", vec![d(f64::NEG_INFINITY)], "-inf"),
        ("%F", vec![d(f64::INFINITY)], "INF"),
        ("%5.1f|", vec![d(f64::NAN)], "  nan|"),
        ("%010f", vec![d(f64::INFINITY)], "       inf"),
        ("%f", vec![0xFFF8_0000_0000_0000], "-nan(ind)"),
        ("%lf %Lf", vec![d(1.5), d(2.5)], "1.500000 2.500000"),
    ];
    for (f, a, want) in cases {
        assert_eq!(
            fmt_n(WIDE_LEGACY, f, &a).as_deref(),
            Some(want),
            "format {f:?}"
        );
    }
    // option bits
    assert_eq!(
        fmt_n(
            format::OPT_STD_ROUNDING,
            "%.0f %.2f %.0f",
            &[d(0.5), d(0.125), d(2.5)]
        )
        .as_deref(),
        Some("0 0.12 2")
    );
    assert_eq!(
        fmt_n(format::OPT_STD_ROUNDING, "%.20f", &[d(0.1)]).as_deref(),
        Some("0.10000000000000000555")
    );
    assert_eq!(
        fmt_n(
            format::OPT_THREE_DIGIT_EXP,
            "%e|%E|%g",
            &[d(1e5), d(1e-5), d(1e20)]
        )
        .as_deref(),
        Some("1.000000e+005|1.000000E-005|1e+020")
    );
}

#[test]
fn printf_wide_and_narrow_specifiers() {
    let n = cs("nar");
    let wd = w("wid");
    let eacute = w("\u{e9}");
    // narrow functions
    assert_eq!(
        fmt_n(0, "%s %ls %ws %hs", &[pc(&n), pw(&wd), pw(&wd), pc(&n)]).as_deref(),
        Some("nar wid wid nar")
    );
    assert_eq!(fmt_n(0, "%S", &[pw(&wd)]).as_deref(), Some("wid"));
    assert_eq!(
        fmt_n(0, "%lc|%C|%wc", &[b'x' as u64, b'y' as u64, b'z' as u64]).as_deref(),
        Some("x|y|z")
    );
    assert_eq!(fmt_n(0, "%ls", &[pw(&eacute)]).as_deref(), Some("\u{e9}")); // UTF-8 bytes, decoded by the helper
    assert_eq!(
        fmt_n(0, "%.2ls|%6ls|", &[pw(&wd), pw(&wd)]).as_deref(),
        Some("wi|   wid|")
    );
    // wide functions, legacy (MS) specifiers: %s wide, %S narrow
    assert_eq!(
        fmt_w(
            WIDE_LEGACY,
            "%s %S %hs %ls",
            &[pw(&wd), pc(&n), pc(&n), pw(&wd)]
        )
        .as_deref(),
        Some("wid nar nar wid")
    );
    assert_eq!(
        fmt_w(WIDE_LEGACY, "%c%C", &[b'a' as u64, b'b' as u64]).as_deref(),
        Some("ab")
    );
    assert_eq!(
        fmt_w(WIDE_LEGACY, "%s", &[pw(&eacute)]).as_deref(),
        Some("\u{e9}")
    );
    assert_eq!(
        fmt_w(WIDE_LEGACY, "%d|%5.2f|%-4s|", &[7, d(1.0), pw(&wd)]).as_deref(),
        Some("7| 1.00|wid |")
    );
    // ISO wide specifiers: %s narrow
    assert_eq!(
        fmt_w(0, "%s %S %ls", &[pc(&n), pw(&wd), pw(&wd)]).as_deref(),
        Some("nar wid wid")
    );
    // narrow string with UTF-8 into wide output
    let u = cs("\u{e9}t\u{e9}");
    assert_eq!(fmt_w(0, "%s", &[pc(&u)]).as_deref(), Some("\u{e9}t\u{e9}"));
    // wide-format literal text
    assert_eq!(
        fmt_w(WIDE_LEGACY, "caf\u{e9} %d", &[1]).as_deref(),
        Some("caf\u{e9} 1")
    );
}

#[test]
fn printf_invalid_formats() {
    set_errno(0);
    let mut x = 0i32;
    assert_eq!(fmt_n(0, "ab%ncd", &[&mut x as *mut i32 as u64]), None);
    assert_eq!(get_errno(), EINVAL);
    assert_eq!(fmt_n(0, "%y", &[1]), None);
    // the output before the error is retained
    let fu: Vec<u16> = "ab%n".bytes().map(|b| b as u16).collect();
    let r = unsafe { fmt_core(false, 0, &fu, [0u64].as_ptr()) };
    assert!(!r.ok);
    assert_eq!(r.out, vec![b'a' as u16, b'b' as u16]);
}

#[test]
fn sprintf_return_values_and_truncation() {
    use format::*;
    unsafe {
        let args: [u64; 0] = [];
        let f = cs("abcdef");
        let call = |opts: u64, count: usize, buf: &mut [u8]| {
            __stdio_common_vsprintf(
                opts,
                buf.as_mut_ptr(),
                count,
                f.as_ptr().cast(),
                0,
                args.as_ptr(),
            )
        };
        // legacy _vsnprintf (bit 1)
        let mut b = [0xFFu8; 16];
        assert_eq!(call(1, 16, &mut b), 6);
        assert_eq!(&b[..7], b"abcdef\0");
        let mut b = [0xFFu8; 16];
        assert_eq!(call(1, 6, &mut b), 6);
        assert_eq!(&b[..7], b"abcdef\xFF"); // exactly full: no terminator
        let mut b = [0xFFu8; 16];
        assert_eq!(call(1, 3, &mut b), -1);
        assert_eq!(&b[..4], b"abc\xFF");
        // C99 snprintf behaviour (bit 2)
        let mut b = [0xFFu8; 16];
        assert_eq!(call(2, 3, &mut b), 6);
        assert_eq!(&b[..4], b"ab\0\xFF");
        assert_eq!(
            __stdio_common_vsprintf(
                2,
                std::ptr::null_mut(),
                0,
                f.as_ptr().cast(),
                0,
                args.as_ptr()
            ),
            6
        );
        let mut b = [0xFFu8; 16];
        assert_eq!(call(2, 0, &mut b), 6);
        assert_eq!(b[0], 0xFF);
        // neither: terminated, -1 on truncation
        let mut b = [0xFFu8; 16];
        assert_eq!(call(0, 4, &mut b), -1);
        assert_eq!(&b[..5], b"abc\0\xFF");
        let mut b = [0xFFu8; 16];
        assert_eq!(call(0, usize::MAX, &mut b), 6);
        assert_eq!(&b[..7], b"abcdef\0");

        // _s
        let s_call = |count: usize, buf: &mut [u8]| {
            __stdio_common_vsprintf_s(
                0,
                buf.as_mut_ptr(),
                count,
                f.as_ptr().cast(),
                0,
                args.as_ptr(),
            )
        };
        let mut b = [0xFFu8; 16];
        assert_eq!(s_call(7, &mut b), 6);
        assert_eq!(&b[..7], b"abcdef\0");
        set_errno(0);
        let mut b = [0xFFu8; 16];
        assert_eq!(s_call(6, &mut b), -1);
        assert_eq!(b[0], 0);
        assert_eq!(get_errno(), ERANGE);
        set_errno(0);
        assert_eq!(s_call(0, &mut b), -1);
        assert_eq!(get_errno(), EINVAL);

        // vsnprintf_s
        let sn = |count: usize, max: usize, buf: &mut [u8]| {
            __stdio_common_vsnprintf_s(
                0,
                buf.as_mut_ptr(),
                count,
                max,
                f.as_ptr().cast(),
                0,
                args.as_ptr(),
            )
        };
        let mut b = [0xFFu8; 16];
        assert_eq!(sn(16, 3, &mut b), -1);
        assert_eq!(&b[..5], b"abc\0\xFF");
        let mut b = [0xFFu8; 16];
        assert_eq!(sn(16, 6, &mut b), 6);
        assert_eq!(&b[..7], b"abcdef\0");
        let mut b = [0xFFu8; 16];
        assert_eq!(sn(4, usize::MAX, &mut b), -1); // _TRUNCATE
        assert_eq!(&b[..5], b"abc\0\xFF");
        let mut b = [0xFFu8; 16];
        assert_eq!(sn(8, usize::MAX, &mut b), 6);
        set_errno(0);
        let mut b = [0xFFu8; 16];
        assert_eq!(sn(3, 5, &mut b), -1);
        assert_eq!(b[0], 0);
        assert_eq!(get_errno(), ERANGE);

        // wide
        let wf = w("ab%d");
        let a = [12u64];
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vswprintf(
                WIDE_LEGACY | 2,
                wb.as_mut_ptr(),
                8,
                wf.as_ptr(),
                0,
                a.as_ptr()
            ),
            4
        );
        assert_eq!(
            &wb[..5],
            &[b'a' as u16, b'b' as u16, b'1' as u16, b'2' as u16, 0]
        );
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vswprintf(
                WIDE_LEGACY | 2,
                wb.as_mut_ptr(),
                3,
                wf.as_ptr(),
                0,
                a.as_ptr()
            ),
            4
        );
        assert_eq!(&wb[..4], &[b'a' as u16, b'b' as u16, 0, 0xFFFF]);
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vswprintf_s(WIDE_LEGACY, wb.as_mut_ptr(), 4, wf.as_ptr(), 0, a.as_ptr()),
            -1
        );
        assert_eq!(wb[0], 0);
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vswprintf_s(WIDE_LEGACY, wb.as_mut_ptr(), 5, wf.as_ptr(), 0, a.as_ptr()),
            4
        );
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vsnwprintf_s(
                WIDE_LEGACY,
                wb.as_mut_ptr(),
                8,
                usize::MAX,
                wf.as_ptr(),
                0,
                a.as_ptr()
            ),
            4
        );
        assert_eq!(wb[4], 0);
        let mut wb = [0xFFFFu16; 8];
        assert_eq!(
            __stdio_common_vsnwprintf_s(
                WIDE_LEGACY,
                wb.as_mut_ptr(),
                3,
                usize::MAX,
                wf.as_ptr(),
                0,
                a.as_ptr()
            ),
            -1
        );
        assert_eq!(&wb[..3], &[b'a' as u16, b'b' as u16, 0]);
    }
}

// ---- scanf ---------------------------------------------------------------------------------

fn sscanf(opts: u64, input: &str, f: &str, args: &[u64]) -> i32 {
    let i = cs(input);
    let ff = cs(f);
    unsafe {
        scan::sscanf_narrow(
            opts,
            i.as_ptr().cast(),
            usize::MAX,
            ff.as_ptr().cast(),
            args.as_ptr(),
        )
    }
}
fn p<T>(x: &mut T) -> u64 {
    x as *mut T as u64
}

#[test]
fn scanf_cases() {
    unsafe {
        let (mut a, mut f, mut s) = (0i32, 0f64, [0u8; 16]);
        assert_eq!(
            sscanf(
                0,
                "42 hello 2.5",
                "%d %s %lf",
                &[p(&mut a), s.as_mut_ptr() as u64, p(&mut f)]
            ),
            3
        );
        assert_eq!((a, f), (42, 2.5));
        assert_eq!(&s[..6], b"hello\0");

        let (mut x, mut o, mut i) = (0u32, 0u32, 0i32);
        assert_eq!(
            sscanf(
                0,
                "ff 17 0x1F",
                "%x %o %i",
                &[p(&mut x), p(&mut o), p(&mut i)]
            ),
            3
        );
        assert_eq!((x, o, i), (255, 15, 31));
        assert_eq!(sscanf(0, "010", "%i", &[p(&mut i)]), 1);
        assert_eq!(i, 8);

        let (mut l1, mut l2) = (0i64, 0i64);
        assert_eq!(
            sscanf(
                0,
                "-9000000000 123456789012",
                "%lld %I64d",
                &[p(&mut l1), p(&mut l2)]
            ),
            2
        );
        assert_eq!((l1, l2), (-9_000_000_000, 123_456_789_012));

        let (mut h, mut hh) = (0i16, 0i8);
        assert_eq!(sscanf(0, "123 -5", "%hd %hhd", &[p(&mut h), p(&mut hh)]), 2);
        assert_eq!((h, hh), (123, -5));

        let mut u = 0u32;
        assert_eq!(sscanf(0, "4000000000", "%u", &[p(&mut u)]), 1);
        assert_eq!(u, 4_000_000_000);

        let (mut c1, mut c2) = (0u8, 0u8);
        assert_eq!(sscanf(0, "ab", "%c%c", &[p(&mut c1), p(&mut c2)]), 2);
        assert_eq!((c1, c2), (b'a', b'b'));
        let mut c3 = [0u8; 4];
        assert_eq!(sscanf(0, "xyz!", "%3c", &[c3.as_mut_ptr() as u64]), 1);
        assert_eq!(&c3[..3], b"xyz");

        let (mut s1, mut s2) = ([0u8; 16], [0u8; 16]);
        assert_eq!(
            sscanf(
                0,
                "abcabcxyz,rest",
                "%[abc]%[^,],",
                &[s1.as_mut_ptr() as u64, s2.as_mut_ptr() as u64]
            ),
            2
        );
        assert_eq!(&s1[..7], b"abcabc\0");
        assert_eq!(&s2[..4], b"xyz\0");
        assert_eq!(sscanf(0, "a-z]B", "%[]a-z-]", &[s1.as_mut_ptr() as u64]), 1);
        assert_eq!(&s1[..5], b"a-z]\0");

        let mut b = 0;
        assert_eq!(sscanf(0, "1 2", "%*d %d", &[p(&mut b)]), 1);
        assert_eq!(b, 2);

        let mut n = 0i32;
        assert_eq!(
            sscanf(0, "12 34", "%d %d%n", &[p(&mut a), p(&mut b), p(&mut n)]),
            2
        );
        assert_eq!((a, b, n), (12, 34, 5));

        assert_eq!(sscanf(0, "1234567", "%5d%d", &[p(&mut a), p(&mut b)]), 2);
        assert_eq!((a, b), (12345, 67));
        assert_eq!(sscanf(0, "50%", "%d%%", &[p(&mut a)]), 1);
        assert_eq!(sscanf(0, "x=7", "x=%d", &[p(&mut a)]), 1);
        assert_eq!(a, 7);

        // return values
        assert_eq!(sscanf(0, "", "%d", &[p(&mut a)]), -1);
        assert_eq!(sscanf(0, "   ", "%d", &[p(&mut a)]), -1);
        assert_eq!(sscanf(0, "abc", "%d", &[p(&mut a)]), 0);
        assert_eq!(sscanf(0, "1 x", "%d %d", &[p(&mut a), p(&mut b)]), 1);
        assert_eq!(sscanf(0, "1", "%d %d", &[p(&mut a), p(&mut b)]), 1);

        // floats
        let (mut f32v, mut d1, mut d2) = (0f32, 0f64, 0f64);
        assert_eq!(
            sscanf(
                0,
                "1.5 -2e3 inf",
                "%f %lf %lg",
                &[p(&mut f32v), p(&mut d1), p(&mut d2)]
            ),
            3
        );
        assert_eq!((f32v, d1), (1.5, -2000.0));
        assert!(d2.is_infinite());
        assert_eq!(sscanf(0, "3.25abc", "%lf", &[p(&mut d1)]), 1);
        assert_eq!(d1, 3.25);

        // secure CRT: sizes follow the destination
        let mut small = [0xFFu8; 4];
        assert_eq!(sscanf(1, "hi", "%s", &[small.as_mut_ptr() as u64, 4]), 1);
        assert_eq!(&small[..3], b"hi\0");
        set_errno(0);
        let mut small = [0xFFu8; 4];
        assert_eq!(sscanf(1, "hello", "%s", &[small.as_mut_ptr() as u64, 4]), 0);
        assert_eq!(small[0], 0);
        assert_eq!(get_errno(), ERANGE);
        let mut one = [0u8; 2];
        assert_eq!(sscanf(1, "q", "%c", &[one.as_mut_ptr() as u64, 1]), 1);
        assert_eq!(one[0], b'q');

        // wide input
        let wi = w("17 wide");
        let wf = w("%d %ls");
        let mut ws = [0u16; 8];
        assert_eq!(
            scan::sscanf_wide(
                0,
                wi.as_ptr(),
                usize::MAX,
                wf.as_ptr(),
                [p(&mut a), ws.as_mut_ptr() as u64].as_ptr()
            ),
            2
        );
        assert_eq!(a, 17);
        assert_eq!(&ws[..5], &w("wide")[..]);
        let wf2 = w("%d %s");
        let mut ws = [0u16; 8];
        assert_eq!(
            scan::sscanf_wide(
                scan::SCANF_LEGACY_WIDE,
                wi.as_ptr(),
                usize::MAX,
                wf2.as_ptr(),
                [p(&mut a), ws.as_mut_ptr() as u64].as_ptr()
            ),
            2
        );
        assert_eq!(&ws[..5], &w("wide")[..]);
        // via the guest entry point with an explicit count
        let ci = cs("5 6 7");
        let cf = cs("%d %d %d");
        assert_eq!(
            scan::__stdio_common_vsscanf(
                0,
                ci.as_ptr().cast(),
                3,
                cf.as_ptr().cast(),
                0,
                [p(&mut a), p(&mut b), p(&mut n)].as_ptr()
            ),
            2
        );
    }
}

// ---- stat layout -----------------------------------------------------------------------------

#[test]
fn stat_layout() {
    use std::mem::{offset_of, size_of};
    assert_eq!(offset_of!(Stat64, st_dev), 0);
    assert_eq!(offset_of!(Stat64, st_ino), 4);
    assert_eq!(offset_of!(Stat64, st_mode), 6);
    assert_eq!(offset_of!(Stat64, st_nlink), 8);
    assert_eq!(offset_of!(Stat64, st_uid), 10);
    assert_eq!(offset_of!(Stat64, st_gid), 12);
    assert_eq!(offset_of!(Stat64, st_rdev), 16);
    assert_eq!(offset_of!(Stat64, st_size), 24);
    assert_eq!(offset_of!(Stat64, st_atime), 32);
    assert_eq!(offset_of!(Stat64, st_mtime), 40);
    assert_eq!(offset_of!(Stat64, st_ctime), 48);
    assert_eq!(size_of::<Stat64>(), 56);
}

fn read_host(guest: &str) -> Vec<u8> {
    std::fs::read(resolve(guest)).unwrap()
}

#[test]
fn stat_remove_rename() {
    init();
    unsafe {
        let path = "T:\\statme.txt";
        std::fs::write(resolve(path), b"12345").unwrap();
        let wp = w(path);
        let mut st = Stat64::default();
        assert_eq!(fs::_wstat64(wp.as_ptr(), &mut st), 0);
        assert_eq!(st.st_size, 5);
        assert_eq!(st.st_mode, 0x81B6);
        assert_eq!(st.st_nlink, 1);
        assert_eq!(st.st_dev, 19); // T:
        assert!(st.st_mtime > 1_000_000_000);
        let wd = w("T:\\");
        assert_eq!(fs::_wstat64(wd.as_ptr(), &mut st), 0);
        assert_eq!(st.st_mode, 0x41FF);
        // case-insensitive lookup
        let wu = w("t:\\STATME.TXT");
        assert_eq!(fs::_wstat64(wu.as_ptr(), &mut st), 0);
        set_errno(0);
        let wn = w("T:\\nope.txt");
        assert_eq!(fs::_wstat64(wn.as_ptr(), &mut st), -1);
        assert_eq!(get_errno(), ENOENT);

        let wnew = w("T:\\renamed.txt");
        assert_eq!(fs::_wrename(wp.as_ptr(), wnew.as_ptr()), 0);
        std::fs::write(resolve(path), b"x").unwrap();
        set_errno(0);
        assert_eq!(fs::_wrename(wp.as_ptr(), wnew.as_ptr()), -1);
        assert_eq!(get_errno(), EEXIST);
        assert_eq!(fs::_wremove(wnew.as_ptr()), 0);
        assert_eq!(fs::remove(cs("T:\\statme.txt").as_ptr().cast()), 0);
        set_errno(0);
        assert_eq!(fs::_wremove(wnew.as_ptr()), -1);
        assert_eq!(get_errno(), ENOENT);

        std::fs::create_dir_all(resolve("T:\\sub\\inner")).unwrap();
        assert_eq!(fs::_wchdir(w("T:\\sub").as_ptr()), 0);
        std::fs::write(resolve("inner\\f.txt"), b"abc").unwrap();
        assert_eq!(fs::_wstat64(w("inner\\f.txt").as_ptr(), &mut st), 0);
        assert_eq!(st.st_size, 3);
        assert_eq!(fs::_wchdir(w("nonexistent").as_ptr()), -1);
        assert_eq!(fs::_wchdir(w("G:\\").as_ptr()), 0);
        assert_eq!(fs::_wrmdir(w("T:\\sub").as_ptr()), -1); // not empty
        assert_eq!(get_errno(), ENOTEMPTY);
        let _ = std::fs::remove_dir_all(resolve("T:\\sub"));
    }
}

#[test]
fn game_folder_is_read_only() {
    init();
    unsafe {
        let g = crate::module::game_dir().join("dump.bin");
        std::fs::write(&g, b"orig").unwrap();
        set_errno(0);
        assert!(fopen(cs("G:\\dump.bin").as_ptr().cast(), cs("w").as_ptr().cast()).is_null());
        assert_eq!(get_errno(), EACCES);
        assert!(fopen(cs("G:\\dump.bin").as_ptr().cast(), cs("r+").as_ptr().cast()).is_null());
        assert_eq!(_open(cs("G:\\dump.bin").as_ptr().cast(), O_WRONLY, 0), -1);
        assert_eq!(fs::remove(cs("G:\\dump.bin").as_ptr().cast()), -1);
        assert_eq!(get_errno(), EACCES);
        assert_eq!(std::fs::read(&g).unwrap(), b"orig");
        // reading is fine
        let f = fopen(cs("G:\\dump.bin").as_ptr().cast(), cs("rb").as_ptr().cast());
        assert!(!f.is_null());
        assert_eq!(fclose(f), 0);
        let _ = std::fs::remove_file(&g);
    }
}

// ---- fd table ----------------------------------------------------------------------------------

#[test]
fn fd_round_trip() {
    init();
    unsafe {
        let path = cs("T:\\fd.bin");
        let fd = _open(
            path.as_ptr().cast(),
            O_CREAT | O_RDWR | O_BINARY | O_TRUNC,
            0,
        );
        assert!(fd >= 3, "fd {fd}");
        assert_eq!(_write(fd, b"hello\nworld".as_ptr(), 11), 11);
        assert_eq!(_lseeki64(fd, 0, 0), 0);
        let mut buf = [0u8; 32];
        assert_eq!(_read(fd, buf.as_mut_ptr(), 32), 11);
        assert_eq!(&buf[..11], b"hello\nworld");
        assert_eq!(_read(fd, buf.as_mut_ptr(), 32), 0);
        assert_eq!(_lseeki64(fd, -5, 2), 6);
        assert_eq!(_read(fd, buf.as_mut_ptr(), 32), 5);
        assert_eq!(&buf[..5], b"world");
        assert_eq!(_lseeki64(fd, 0, 7), -1);
        assert_eq!(_close(fd), 0);
        set_errno(0);
        assert_eq!(_close(fd), -1);
        assert_eq!(get_errno(), EBADF);
        assert_eq!(_read(fd, buf.as_mut_ptr(), 1), -1);
        assert_eq!(get_errno(), EBADF);
        // the lowest free descriptor is reused
        let fd2 = _wopen(w("T:\\fd.bin").as_ptr(), O_RDONLY | O_BINARY, 0);
        assert_eq!(fd2, fd);
        assert_eq!(_close(fd2), 0);
        // missing file / EXCL
        set_errno(0);
        assert_eq!(_open(cs("T:\\absent.bin").as_ptr().cast(), O_RDONLY, 0), -1);
        assert_eq!(get_errno(), ENOENT);
        assert_eq!(
            _open(path.as_ptr().cast(), O_CREAT | O_EXCL | O_WRONLY, 0),
            -1
        );
        assert_eq!(get_errno(), EEXIST);

        // text mode fd
        let fd = _open(path.as_ptr().cast(), O_CREAT | O_RDWR | O_TEXT | O_TRUNC, 0);
        assert_eq!(_write(fd, b"a\nb\n".as_ptr(), 4), 4);
        assert_eq!(read_host("T:\\fd.bin"), b"a\r\nb\r\n");
        assert_eq!(_lseeki64(fd, 0, 0), 0);
        let mut buf = [0u8; 16];
        assert_eq!(_read(fd, buf.as_mut_ptr(), 16), 4);
        assert_eq!(&buf[..4], b"a\nb\n");
        assert_eq!(_close(fd), 0);
        // default mode follows _set_fmode
        assert_eq!(_set_fmode(O_BINARY), 0);
        let fd = _open(path.as_ptr().cast(), O_RDONLY, 0);
        assert_eq!(_read(fd, buf.as_mut_ptr(), 16), 6);
        assert_eq!(_close(fd), 0);
        assert_eq!(_set_fmode(O_TEXT), 0);
        assert_eq!(_set_fmode(123), EINVAL);
        let fd = _open(path.as_ptr().cast(), O_RDONLY, 0);
        assert_eq!(_read(fd, buf.as_mut_ptr(), 16), 4);
        assert_eq!(_close(fd), 0);
        assert_eq!(_write(99, b"x".as_ptr(), 1), -1);
        assert_eq!(*__p__commode(), 0);
        let _ = std::fs::remove_file(resolve("T:\\fd.bin"));
    }
}

// ---- streams ------------------------------------------------------------------------------------

#[test]
fn text_mode_translation_and_streams() {
    init();
    unsafe {
        let path = cs("T:\\text.txt");
        let wr = fopen(path.as_ptr().cast(), cs("w").as_ptr().cast());
        assert!(!wr.is_null());
        assert_eq!(fputs(cs("line1\nline2\n").as_ptr().cast(), wr), 0);
        assert_eq!(fputc(b'x' as i32, wr), b'x' as i32);
        assert_eq!(fputc(b'\n' as i32, wr), b'\n' as i32);
        assert_eq!(fwrite(b"ab\n".as_ptr(), 1, 3, wr), 3);
        assert_eq!(fclose(wr), 0);
        assert_eq!(read_host("T:\\text.txt"), b"line1\r\nline2\r\nx\r\nab\r\n");

        // text read
        let rd = fopen(path.as_ptr().cast(), cs("r").as_ptr().cast());
        let mut line = [0u8; 64];
        assert!(!fgets(line.as_mut_ptr(), 64, rd).is_null());
        assert_eq!(&line[..7], b"line1\n\0");
        assert_eq!(ftell(rd), 7); // raw file offset
        assert_eq!(fgetc(rd), b'l' as i32);
        assert_eq!(ungetc(b'l' as i32, rd), b'l' as i32);
        let mut rest = [0u8; 64];
        let n = fread(rest.as_mut_ptr(), 1, 64, rd);
        assert_eq!(&rest[..n], b"line2\nx\nab\n");
        assert_eq!(feof(rd), 1);
        assert_eq!(fgetc(rd), -1);
        // seek / pos
        assert_eq!(fseek(rd, 0, 0), 0);
        assert_eq!(feof(rd), 0);
        assert_eq!(fseek(rd, 7, 0), 0);
        assert_eq!(fgetc(rd), b'l' as i32);
        assert_eq!(ftell(rd), 8);
        assert_eq!(fseek(rd, 2, 1), 0);
        assert_eq!(ftell(rd), 10);
        assert_eq!(_fseeki64(rd, -2, 2), 0);
        assert_eq!(_ftelli64(rd), 19);
        let mut pos = 0i64;
        assert_eq!(fgetpos(rd, &mut pos), 0);
        assert_eq!(pos, 19);
        rewind(rd);
        assert_eq!(ftell(rd), 0);
        assert_eq!(fsetpos(rd, &pos), 0);
        assert_eq!(fgetc(rd), 10); // the CRLF at 19 reads as LF
        assert_eq!(ferror(rd), 0);
        // writing to a read-only stream fails
        set_errno(0);
        assert_eq!(fputc(b'x' as i32, rd), -1);
        assert_eq!(ferror(rd), 1);
        assert_eq!(get_errno(), EBADF);
        clearerr(rd);
        assert_eq!(ferror(rd), 0);
        assert_eq!(fclose(rd), 0);

        // binary read sees the CRs
        let rb = fopen(path.as_ptr().cast(), cs("rb").as_ptr().cast());
        let mut all = [0u8; 64];
        let n = fread(all.as_mut_ptr(), 1, 64, rb);
        assert_eq!(&all[..n], b"line1\r\nline2\r\nx\r\nab\r\n");
        assert_eq!(fclose(rb), 0);

        // binary write does not translate; append keeps content
        let wb = _wfopen(w("T:\\bin.txt").as_ptr(), w("wb").as_ptr());
        assert_eq!(fwrite(b"a\nb".as_ptr(), 1, 3, wb), 3);
        assert_eq!(fclose(wb), 0);
        let ap = _fsopen(
            cs("T:\\bin.txt").as_ptr().cast(),
            cs("ab").as_ptr().cast(),
            0x40,
        );
        assert_eq!(fwrite(b"!".as_ptr(), 1, 1, ap), 1);
        assert_eq!(fclose(ap), 0);
        assert_eq!(read_host("T:\\bin.txt"), b"a\nb!");

        // r+ : read then write
        let rp = fopen(cs("T:\\bin.txt").as_ptr().cast(), cs("r+b").as_ptr().cast());
        assert_eq!(fgetc(rp), b'a' as i32);
        assert_eq!(fwrite(b"ZZ".as_ptr(), 1, 2, rp), 2);
        assert_eq!(fclose(rp), 0);
        assert_eq!(read_host("T:\\bin.txt"), b"aZZ!");

        // Ctrl-Z ends text reads
        std::fs::write(resolve("T:\\ctrlz.txt"), b"ab\x1acd").unwrap();
        let cz = fopen(cs("T:\\ctrlz.txt").as_ptr().cast(), cs("r").as_ptr().cast());
        let n = fread(all.as_mut_ptr(), 1, 64, cz);
        assert_eq!(&all[..n], b"ab");
        assert_eq!(fclose(cz), 0);

        // failures
        set_errno(0);
        assert!(fopen(cs("T:\\none.txt").as_ptr().cast(), cs("r").as_ptr().cast()).is_null());
        assert_eq!(get_errno(), ENOENT);
        assert!(fopen(path.as_ptr().cast(), cs("q").as_ptr().cast()).is_null());
        assert_eq!(get_errno(), EINVAL);
        assert_eq!(
            setvbuf(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0),
            -1
        );

        for f in ["text.txt", "bin.txt", "ctrlz.txt"] {
            let _ = std::fs::remove_file(resolve(&format!("T:\\{f}")));
        }
    }
}

#[test]
fn std_streams_and_misc() {
    unsafe {
        let (i, o, e) = (__acrt_iob_func(0), __acrt_iob_func(1), __acrt_iob_func(2));
        assert!(!i.is_null() && !o.is_null() && !e.is_null());
        assert!(i != o && o != e);
        assert!(__acrt_iob_func(3).is_null());
        assert_eq!(_fileno(o as *mut Stream), 1);
        assert_eq!(
            fputs(cs("[test] stdout line\n").as_ptr().cast(), o as *mut Stream),
            0
        );
        assert_eq!(fflush(o as *mut Stream), 0);
        assert_eq!(fflush(std::ptr::null_mut()), 0);
        let (mut b, mut pp, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(
            _get_stream_buffer_pointers(o as *mut Stream, &mut b, &mut pp, &mut c),
            1
        );
        assert_eq!(*c, 0);
        _lock_file(o as *mut Stream);
        _lock_file(o as *mut Stream);
        _unlock_file(o as *mut Stream);
        _unlock_file(o as *mut Stream);
        assert_eq!(fclose(o as *mut Stream), 0); // std streams stay usable
        assert_eq!(fputc(b'\n' as i32, o as *mut Stream), 10);
    }
}

#[test]
fn vfprintf_to_stream_and_wide_chars() {
    init();
    unsafe {
        let f = fopen(cs("T:\\pf.txt").as_ptr().cast(), cs("wb").as_ptr().cast());
        let s = cs("str");
        let args = [7u64, pc(&s), d(1.5)];
        let fm = cs("%d %s %.1f\n");
        assert_eq!(
            __stdio_common_vfprintf(0, f, fm.as_ptr().cast(), 0, args.as_ptr()),
            10
        );
        let wfm = w("w%d");
        assert_eq!(
            __stdio_common_vfwprintf(WIDE_LEGACY, f, wfm.as_ptr(), 0, [5u64].as_ptr()),
            2
        );
        assert_eq!(fputwc(0xE9, f), 0xE9);
        assert_eq!(fclose(f), 0);
        assert_eq!(read_host("T:\\pf.txt"), "7 str 1.5\nw5\u{e9}".as_bytes());

        let f = fopen(cs("T:\\pf.txt").as_ptr().cast(), cs("rb").as_ptr().cast());
        let mut line = [0u8; 32];
        fgets(line.as_mut_ptr(), 32, f);
        assert_eq!(fgetwc(f), b'w' as u32);
        assert_eq!(ungetwc(b'w' as u32, f), b'w' as u32);
        assert_eq!(fgetwc(f), b'w' as u32);
        assert_eq!(fgetwc(f), b'5' as u32);
        assert_eq!(fgetwc(f), 0xE9);
        assert_eq!(fgetwc(f), 0xFFFF);
        assert_eq!(fclose(f), 0);

        // UTF-16 stream
        let f = fopen(
            cs("T:\\u16.txt").as_ptr().cast(),
            cs("wb,ccs=UNICODE").as_ptr().cast(),
        );
        assert!(!f.is_null());
        assert_eq!(fputwc(0x41, f), 0x41);
        assert_eq!(fclose(f), 0);
        assert_eq!(read_host("T:\\u16.txt"), [0xFF, 0xFE, 0x41, 0]); // BOM + unit
        let f = fopen(
            cs("T:\\u16.txt").as_ptr().cast(),
            cs("rb,ccs=UNICODE").as_ptr().cast(),
        );
        assert_eq!(fgetwc(f), 0x41);
        assert_eq!(fclose(f), 0);
        let _ = std::fs::remove_file(resolve("T:\\pf.txt"));
        let _ = std::fs::remove_file(resolve("T:\\u16.txt"));
    }
}
