//! How FEXCore takes a real program's code: lays a PE32+ image's sections out in memory (the
//! file is only read), takes its functions' first addresses from the exception directory
//! (.pdata: every non-leaf function of an x64 image has an entry), and translates the block at
//! every `step`-th of them without running anything. Prints how many, how fast, and how many
//! messages FEXCore logged (an instruction it does not know is one).
//!   cargo run --release --target aarch64-apple-darwin --example translate -- <image.exe> [step, default 97] [most, default all]
use fexbridge::{CALLBACK_RETURN, Call, Thread};

fn le(bytes: &[u8], at: usize, n: usize) -> u64 {
    let mut v = 0u64;
    for i in (0..n).rev() {
        v = v << 8 | u64::from(bytes[at + i]);
    }
    v
}

fn nothing(_: &mut Call<'_>) {}

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn getrusage(who: i32, usage: *mut [u64; 18]) -> i32;
}

fn resident_mb() -> u64 {
    let mut usage = [0u64; 18];
    // SAFETY: the buffer is as large as struct rusage (144 bytes); ru_maxrss is its fifth word.
    unsafe { getrusage(0, &mut usage) };
    usage[4] >> 20
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an image");
    let step: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(97);
    let most: usize = args
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let file = std::fs::read(&path).expect("the image reads");
    let pe = le(&file, 0x3c, 4) as usize;
    assert_eq!(&file[pe..pe + 4], b"PE\0\0", "a PE image");
    let sections = le(&file, pe + 6, 2) as usize;
    let optional = pe + 24;
    assert_eq!(le(&file, optional, 2), 0x20b, "PE32+");
    let image_size = le(&file, optional + 56, 4) as usize;
    let (pdata_rva, pdata_size) = (
        le(&file, optional + 112 + 3 * 8, 4) as usize,
        le(&file, optional + 112 + 3 * 8 + 4, 4) as usize,
    );
    let table = optional + le(&file, pe + 20, 2) as usize;
    // SAFETY: a fresh anonymous mapping for the image and a little beyond it.
    let base = unsafe {
        mmap(
            std::ptr::null_mut(),
            image_size + (1 << 20),
            1 | 2,
            0x0002 | 0x1000,
            -1,
            0,
        )
    } as usize;
    assert!(base as isize != -1, "mmap");
    let mut code = 0usize;
    for s in 0..sections {
        let h = table + s * 40;
        let (vsize, rva, raw_size, raw) = (
            le(&file, h + 8, 4) as usize,
            le(&file, h + 12, 4) as usize,
            le(&file, h + 16, 4) as usize,
            le(&file, h + 20, 4) as usize,
        );
        let n = raw_size
            .min(vsize.max(raw_size))
            .min(file.len().saturating_sub(raw));
        // SAFETY: inside the mapping (rva + n is within the image's size).
        unsafe {
            std::ptr::copy_nonoverlapping(
                file[raw..raw + n].as_ptr(),
                (base + rva) as *mut u8,
                n.min(image_size - rva),
            )
        };
        if le(&file, h + 36, 4) & 0x2000_0000 != 0 {
            code += vsize;
        }
    }
    let functions = pdata_size / 12;
    println!(
        "{path}: image {} MiB, executable sections {} MiB, {functions} functions in .pdata",
        image_size >> 20,
        code >> 20
    );

    let callback_return = base + image_size + 0x1000;
    // SAFETY: inside the mapping.
    unsafe {
        std::ptr::copy_nonoverlapping(CALLBACK_RETURN.as_ptr(), callback_return as *mut u8, 2)
    };
    fexbridge::init(true, nothing, callback_return as u64).expect("the translator starts");
    let thread =
        Thread::new((base + image_size + (1 << 20) - 0x100) as u64).expect("a guest thread");

    let before = resident_mb();
    let start = std::time::Instant::now();
    let (mut done, mut bytes) = (0usize, 0u64);
    for f in (0..functions).step_by(step).take(most) {
        // SAFETY: the table lies in the image as laid out.
        let (begin, end) = unsafe {
            (
                ((base + pdata_rva + f * 12) as *const u32).read_unaligned(),
                ((base + pdata_rva + f * 12 + 4) as *const u32).read_unaligned(),
            )
        };
        if begin == 0 || begin as usize >= image_size {
            continue;
        }
        // SAFETY: code of the image, on this thread.
        unsafe { thread.compile((base + begin as usize) as u64) };
        done += 1;
        bytes += u64::from(end.saturating_sub(begin));
    }
    let took = start.elapsed().as_secs_f64();
    println!(
        "translated the first block of {done} functions ({} KiB of functions behind them) in {took:.2} s: {:.0} us each; FEXCore logged {} messages; peak resident memory {} MiB (was {before} MiB)",
        bytes >> 10,
        took * 1e6 / done.max(1) as f64,
        fexbridge::messages(),
        resident_mb()
    );
}
