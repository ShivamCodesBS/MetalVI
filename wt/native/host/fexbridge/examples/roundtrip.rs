//! The two crossings of the CPU seam on arm64, end to end:
//! Rust calls x86-64 code, which calls a Rust service through a stub, which calls x86-64
//! code again; then an AVX2 function, a call with seven arguments and a timing of the
//! crossing.
//!   cargo run --release --target aarch64-apple-darwin --example roundtrip
use fexbridge::{CALLBACK_RETURN, Call, SERVICE_STUB, Thread};

/// fn f(a, b, stub): `stub(a + 3 * b, 7) + 1`.
const CALLS_OUT: &[u8] = &[
    0x48, 0x8d, 0x04, 0x52, // lea rax, [rdx + rdx*2]
    0x48, 0x01, 0xc8, // add rax, rcx
    0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
    0x48, 0x89, 0xc1, // mov rcx, rax
    0xba, 0x07, 0x00, 0x00, 0x00, // mov edx, 7
    0x41, 0xff, 0xd0, // call r8
    0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
    0x48, 0xff, 0xc0, // inc rax
    0xc3, // ret
];
/// fn g(x: u32) -> u32: x broadcast to eight lanes, doubled, read back from the high half.
const AVX2: &[u8] = &[
    0xc5, 0xf9, 0x6e, 0xc1, // vmovd xmm0, ecx
    0xc4, 0xe2, 0x7d, 0x58, 0xc0, // vpbroadcastd ymm0, xmm0
    0xc5, 0xfd, 0xfe, 0xc0, // vpaddd ymm0, ymm0, ymm0
    0xc4, 0xe3, 0x7d, 0x39, 0xc0, 0x01, // vextracti128 xmm0, ymm0, 1
    0xc5, 0xf9, 0x7e, 0xc0, // vmovd eax, xmm0
    0xc5, 0xf8, 0x77, // vzeroupper
    0xc3, // ret
];
/// fn h(a, b, c, d, e, f, g): `a + e + f + g` (the fifth to seventh arguments from the stack).
const SEVEN: &[u8] = &[
    0x48, 0x8b, 0x44, 0x24, 0x28, // mov rax, [rsp + 0x28]
    0x48, 0x03, 0x44, 0x24, 0x30, // add rax, [rsp + 0x30]
    0x48, 0x03, 0x44, 0x24, 0x38, // add rax, [rsp + 0x38]
    0x48, 0x01, 0xc8, // add rax, rcx
    0xc3, // ret
];
/// fn triple(x): `3 * x` (called back from the service).
const TRIPLE: &[u8] = &[0x48, 0x8d, 0x04, 0x49, 0xc3]; // lea rax, [rcx + rcx*2]; ret

static mut TRIPLE_AT: u64 = 0;

/// The service behind the stub: `triple(a) + b`, by calling back into the guest.
fn service(call: &mut Call<'_>) {
    let (a, b) = (call.arg(0), call.arg(1));
    // SAFETY: guest code laid down in `main`; the handler runs on the guest's thread.
    let tripled = unsafe { call.thread.call(TRIPLE_AT, &[a]) };
    call.ret(tripled + b);
}

fn main() {
    const SIZE: usize = 1 << 20;
    // SAFETY: an anonymous mapping for the guest: code, stubs and a stack.
    let memory = unsafe { libc_mmap(SIZE) };
    let lay = |at: usize, bytes: &[u8]| {
        // SAFETY: inside the mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (memory + at) as *mut u8, bytes.len())
        };
        (memory + at) as u64
    };
    let calls_out = lay(0x000, CALLS_OUT);
    let avx2 = lay(0x100, AVX2);
    let seven = lay(0x200, SEVEN);
    let triple = lay(0x300, TRIPLE);
    let callback_return = lay(0x400, &CALLBACK_RETURN);
    let stub = lay(0x410, &SERVICE_STUB);
    // SAFETY: written once before any guest code runs.
    unsafe { TRIPLE_AT = triple };

    let tso = std::env::args().nth(1).is_none_or(|a| a != "0");
    fexbridge::init(tso, service, callback_return).expect("the translator starts");
    let thread = Thread::new((memory + SIZE - 0x100) as u64).expect("a guest thread");

    // SAFETY (all calls below): the code laid down above, on this thread.
    let r = unsafe { thread.call(calls_out, &[5, 4, stub]) };
    println!(
        "host -> guest -> host -> guest: f(5, 4) = {r} (expected {})",
        (5 + 3 * 4) * 3 + 7 + 1
    );
    assert_eq!(r, (5 + 3 * 4) * 3 + 7 + 1);
    let r = unsafe { thread.call(avx2, &[21]) } as u32;
    println!("AVX2 over NEON: g(21) = {r} (expected 42)");
    assert_eq!(r, 42);
    let r = unsafe { thread.call(seven, &[1, 0, 0, 0, 10, 100, 1000]) };
    println!("seven arguments: h = {r} (expected 1111)");
    assert_eq!(r, 1111);

    const N: u64 = 1_000_000;
    let start = std::time::Instant::now();
    let mut sum = 0u64;
    for i in 0..N {
        sum = sum.wrapping_add(unsafe { thread.call(calls_out, &[i, 1, stub]) });
    }
    let each = start.elapsed().as_nanos() as f64 / N as f64;
    println!(
        "{N} round trips (host -> guest -> host -> guest and back): {each:.0} ns each, sum {sum}, {} service calls, store order emulated: {tso}",
        fexbridge::service_calls()
    );
    println!("ok");
}

/// A private anonymous read-write mapping (no libc crate: two constants of macOS).
unsafe fn libc_mmap(size: usize) -> usize {
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    }
    const PROT_READ_WRITE: i32 = 1 | 2;
    const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;
    // SAFETY: a fresh mapping.
    let at = unsafe {
        mmap(
            std::ptr::null_mut(),
            size,
            PROT_READ_WRITE,
            MAP_PRIVATE_ANON,
            -1,
            0,
        )
    };
    assert!(at as isize != -1, "mmap");
    at as usize
}
