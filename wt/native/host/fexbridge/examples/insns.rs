//! Every instruction the x86-64 host has to emulate or patch for Rosetta (`host/src/insn.rs`,
//! `host/src/patch.rs`), translated and run by FEXCore, each result compared with one computed
//! here; then what CPUID tells the title.
//!   cargo run --release --target aarch64-apple-darwin --example insns [ud2|tpause]
//! With `ud2` or `tpause` last, a block that cannot run: the bridge's fault report, exit 91.
use std::sync::atomic::{AtomicU32, Ordering};

use fexbridge::{CALLBACK_RETURN, Call, Thread};

static WAITS: AtomicU32 = AtomicU32::new(0);

fn service(_: &mut Call<'_>) {
    panic!("no service in this example");
}

fn wait(_ecx: u32, _ebx: u32) {
    WAITS.fetch_add(1, Ordering::Relaxed);
    std::thread::yield_now();
}

fn fault(f: fexbridge::Fault) -> Option<u64> {
    let mut bytes = [0u8; 8];
    let n = fexbridge::read_bytes(f.rip(), &mut bytes);
    println!("fault hook: {f:x?}, bytes {:02x?}", &bytes[..n]);
    std::process::exit(91);
}

struct Guest {
    memory: usize,
    next: usize,
    thread: Thread,
}

impl Guest {
    fn lay(&mut self, bytes: &[u8]) -> u64 {
        let at = self.memory + self.next;
        // SAFETY: inside the mapping.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        self.next += bytes.len().div_ceil(64) * 64;
        at as u64
    }
    fn run(&mut self, code: &[u8], args: &[u64]) -> u64 {
        let at = self.lay(code);
        // SAFETY: the code just laid down, on this thread.
        unsafe { self.thread.call(at, args) }
    }
}

fn check(name: &str, got: u64, want: u64) {
    let ok = got == want;
    println!(
        "{:<34} {got:#018x}  expected {want:#018x}  {}",
        name,
        if ok { "ok" } else { "WRONG" }
    );
    assert!(ok, "{name}");
}

fn main() {
    const SIZE: usize = 1 << 20;
    // SAFETY: an anonymous mapping for the guest: code, data, a TEB and a stack.
    let memory = unsafe { libc_mmap(SIZE) };
    let callback_return = memory + 0x8_0000;
    // SAFETY: inside the mapping.
    unsafe {
        std::ptr::copy_nonoverlapping(CALLBACK_RETURN.as_ptr(), callback_return as *mut u8, 2)
    };
    fexbridge::init(true, service, callback_return as u64).expect("the translator starts");
    fexbridge::set_hooks(wait, fault);
    let thread = Thread::new((memory + SIZE - 0x100) as u64).expect("a guest thread");
    // A TEB with only its thread id (0x48): what RDPID and RDTSCP report comes from it.
    let teb = memory + 0x9_0000;
    // SAFETY: inside the mapping.
    unsafe { ((teb + 0x48) as *mut u64).write(0x1234) };
    thread.set_gs(teb as u64);
    let processor = (0x1234 >> 2) & 15;
    let mut g = Guest {
        memory,
        next: 0,
        thread,
    };
    let data = memory + 0xA_0000; // 64-byte aligned scratch

    // ADCX rax, rdx (66 REX.W 0F 38 F6 /r) with CF=1 in; then CF out of a sum that wraps.
    let (a, b) = (0x1234_5678_9abc_def0u64, 0x0fed_cba9_8765_4321u64);
    check(
        "adcx: a + b + CF",
        g.run(
            &[
                0xf9, 0x48, 0x89, 0xc8, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc2, 0xc3,
            ],
            &[a, b],
        ),
        a.wrapping_add(b) + 1,
    );
    check(
        "adcx: CF out",
        g.run(
            &[
                0xf9, 0x48, 0x89, 0xc8, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc2, 0xb8, 0, 0, 0, 0, 0x0f,
                0x92, 0xc0, 0xc3,
            ],
            &[u64::MAX, 0],
        ),
        1,
    );
    // ADOX rax, rdx (F3 REX.W 0F 38 F6 /r) with OF=1 (0x7f + 1), CF=0 in.
    check(
        "adox: a + b + OF",
        g.run(
            &[
                0xb0, 0x7f, 0x04, 0x01, 0x48, 0x89, 0xc8, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc2, 0xc3,
            ],
            &[a, b],
        ),
        a.wrapping_add(b) + 1,
    );
    // ADOX leaves CF alone: CF=1 (stc), OF=0 (stc does not set it), adox, setc.
    check(
        "adox: CF untouched",
        g.run(
            &[
                0x31, 0xc0, 0xf9, 0x48, 0x89, 0xc8, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc2, 0xb8, 0, 0,
                0, 0, 0x0f, 0x92, 0xc0, 0xc3,
            ],
            &[1, 2],
        ),
        1,
    );

    // CLWB [rcx] and CLFLUSHOPT [rcx]: no architectural effect; the line still reads back.
    // SAFETY: inside the mapping.
    unsafe { (data as *mut u64).write(0xfeed_f00d) };
    check(
        "clwb [rcx]",
        g.run(
            &[0x66, 0x0f, 0xae, 0x31, 0x48, 0x8b, 0x01, 0xc3],
            &[data as u64],
        ),
        0xfeed_f00d,
    );
    check(
        "clflushopt [rcx]",
        g.run(
            &[0x66, 0x0f, 0xae, 0x39, 0x48, 0x8b, 0x01, 0xc3],
            &[data as u64],
        ),
        0xfeed_f00d,
    );

    // CLZERO: the 64-byte line holding rax (rcx + 5) is zeroed, the next line is not.
    // SAFETY: inside the mapping.
    unsafe { std::ptr::write_bytes(data as *mut u8, 0xab, 128) };
    let lea_clzero = [0x48, 0x8d, 0x41, 0x05, 0x0f, 0x01, 0xfc];
    let mut code = lea_clzero.to_vec();
    code.extend([0x48, 0x8b, 0x41, 0x38, 0xc3]); // mov rax, [rcx + 56]
    check(
        "clzero: last word of the line",
        g.run(&code, &[data as u64]),
        0,
    );
    // SAFETY: inside the mapping.
    check(
        "clzero: next line untouched",
        unsafe { ((data + 64) as *const u64).read() },
        0xabab_abab_abab_abab,
    );
    check(
        "clzero: first word of the line",
        unsafe { (data as *const u64).read() },
        0,
    );

    // EXTRQ xmm0, 12, 8 (66 0F 78 /0 ib ib) and INSERTQ xmm0, xmm1, 12, 8 (F2 0F 78 /r ib ib).
    let v = 0x0123_4567_89ab_cdefu64;
    let movq_x0_rcx = [0x66, 0x48, 0x0f, 0x6e, 0xc1];
    let movq_x1_rdx = [0x66, 0x48, 0x0f, 0x6e, 0xca];
    let movq_rax_x0 = [0x66, 0x48, 0x0f, 0x7e, 0xc0, 0xc3];
    let code = [
        &movq_x0_rcx[..],
        &[0x66, 0x0f, 0x78, 0xc0, 0x0c, 0x08],
        &movq_rax_x0,
    ]
    .concat();
    check("extrq xmm0, 12, 8", g.run(&code, &[v]), (v >> 8) & 0xfff);
    let code = [
        &movq_x0_rcx[..],
        &movq_x1_rdx,
        &[0xf2, 0x0f, 0x78, 0xc1, 0x0c, 0x08],
        &movq_rax_x0,
    ]
    .concat();
    check(
        "insertq xmm0, xmm1, 12, 8",
        g.run(&code, &[v, 0xabc]),
        (v & !(0xfff << 8)) | (0xabc << 8),
    );
    // The register forms: EXTRQ xmm0, xmm1 (66 0F 79 /r: length and index in xmm1's low bytes).
    let code = [
        &movq_x0_rcx[..],
        &movq_x1_rdx,
        &[0x66, 0x0f, 0x79, 0xc1],
        &movq_rax_x0,
    ]
    .concat();
    check(
        "extrq xmm0, xmm1 (len 12, idx 8)",
        g.run(&code, &[v, 0x080c]),
        (v >> 8) & 0xfff,
    );

    // RDPID rax (F3 0F C7 /7) and RDTSCP's ECX: the TEB's thread id >> 2, 0..15 (patch 0003).
    check(
        "rdpid rax",
        g.run(&[0xf3, 0x0f, 0xc7, 0xf8, 0xc3], &[]),
        processor,
    );
    check(
        "rdtscp: ecx",
        g.run(&[0x0f, 0x01, 0xf9, 0x48, 0x89, 0xc8, 0xc3], &[]),
        processor,
    );
    let tsc = [
        0x0f, 0x01, 0xf9, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0xc3,
    ];
    let (t1, t2) = (g.run(&tsc, &[]), g.run(&tsc, &[]));
    check("rdtscp: edx:eax counts up", (t2 > t1) as u64, 1);

    // MONITORX (records nothing) and MWAITX (calls the wait hook; RCX and R11 survive, unlike
    // a SYSCALL).
    let before = WAITS.load(Ordering::Relaxed);
    let code = [
        0x48, 0x8d, 0x01, // lea rax, [rcx]
        0x31, 0xc9, 0x31, 0xd2, // xor ecx, ecx; xor edx, edx
        0x0f, 0x01, 0xfa, // monitorx
        0xb9, 0x55, 0, 0, 0, // mov ecx, 0x55
        0x41, 0xbb, 0x66, 0, 0, 0, // mov r11d, 0x66
        0x0f, 0x01, 0xfb, // mwaitx
        0x0f, 0x01, 0xfb, // mwaitx
        0x48, 0x89, 0xc8, // mov rax, rcx
        0x4c, 0x01, 0xd8, // add rax, r11
        0xc3,
    ];
    check(
        "monitorx, mwaitx x2: rcx + r11",
        g.run(&code, &[data as u64]),
        0x55 + 0x66,
    );
    check(
        "mwaitx: wait hook calls",
        (WAITS.load(Ordering::Relaxed) - before) as u64,
        2,
    );

    // RDPRU (0F 01 FD): ECX 0/1 the counter with CF=1, ECX 2 zero with CF=0.
    let rdpru_value = [
        0x0f, 0x01, 0xfd, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0xc3,
    ];
    let rdpru_cf = [0x0f, 0x01, 0xfd, 0xb8, 0, 0, 0, 0, 0x0f, 0x92, 0xc0, 0xc3];
    let (m1, m2) = (g.run(&rdpru_value, &[0]), g.run(&rdpru_value, &[1]));
    check(
        "rdpru ecx=0 then 1: counts up",
        (m2 > m1 && m1 != 0) as u64,
        1,
    );
    check("rdpru ecx=0: CF", g.run(&rdpru_cf, &[0]), 1);
    check("rdpru ecx=1: CF", g.run(&rdpru_cf, &[1]), 1);
    check("rdpru ecx=2: value", g.run(&rdpru_value, &[2]), 0);
    check("rdpru ecx=2: CF", g.run(&rdpru_cf, &[2]), 0);
    // ZF is cleared (xor sets it first; setz after rdpru).
    check(
        "rdpru: ZF cleared",
        g.run(
            &[
                0x31, 0xc0, 0x0f, 0x01, 0xfd, 0xb8, 0, 0, 0, 0, 0x0f, 0x94, 0xc0, 0xc3,
            ],
            &[0],
        ),
        0,
    );

    // The patched sites' replacements (patch.rs) are plain x86-64; one: the clzero loop routine's
    // shape, `and r11, -64; mov qword [r11 + 8k], 0` (no special instruction): run it.
    let code = [
        0x41, 0x53, // push r11
        0x49, 0x89, 0xcb, // mov r11, rcx
        0x49, 0x83, 0xe3, 0xc0, // and r11, -64
        0x49, 0xc7, 0x43, 0x08, 0, 0, 0, 0, // mov qword [r11 + 8], 0
        0x49, 0x8b, 0x43, 0x08, // mov rax, [r11 + 8]
        0x41, 0x5b, 0xc3, // pop r11; ret
    ];
    // SAFETY: inside the mapping.
    unsafe { std::ptr::write_bytes(data as *mut u8, 0xab, 64) };
    check("clzero routine stores", g.run(&code, &[data as u64 + 9]), 0);

    // CPUID as the title sees it.
    let cpuid = [
        0x53, 0x89, 0xc8, 0x89, 0xd1, 0x0f, 0xa2, 0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41,
        0x89, 0x48, 0x08, 0x41, 0x89, 0x50, 0x0c, 0x5b, 0xc3,
    ];
    let at = g.lay(&cpuid);
    let out = data + 0x400;
    let leaf = |eax: u32, ecx: u32| -> [u32; 4] {
        // SAFETY: the code above; `out` in the mapping.
        unsafe {
            g.thread.call(at, &[eax as u64, ecx as u64, out as u64]);
            std::ptr::read(out as *const [u32; 4])
        }
    };
    let l0 = leaf(0, 0);
    let vendor: Vec<u8> = [l0[1], l0[3], l0[2]]
        .iter()
        .flat_map(|r| r.to_le_bytes())
        .collect();
    let l1 = leaf(1, 0);
    let l7 = leaf(7, 0);
    let e1 = leaf(0x8000_0001, 0);
    let bit = |r: u32, b: u32| (r >> b) & 1;
    let family = ((l1[0] >> 8) & 15) + ((l1[0] >> 20) & 0xff);
    let model = ((l1[0] >> 4) & 15) | (((l1[0] >> 16) & 15) << 4);
    let brand: Vec<u8> = (0..3)
        .flat_map(|i| leaf(0x8000_0002 + i, 0))
        .flat_map(|r| r.to_le_bytes())
        .collect();
    println!(
        "cpuid: vendor {:?}, max leaf {:#x}, family {family:#x} model {model:#x}, brand {:?}",
        String::from_utf8_lossy(&vendor),
        l0[0],
        String::from_utf8_lossy(&brand).trim_end_matches('\0')
    );
    println!(
        "cpuid: logical processors {}, sse3 {} ssse3 {} sse4.1 {} sse4.2 {} popcnt {} aes {} pclmul {} avx {} fma {} f16c {} xsave/osxsave {}/{} rdrand {} movbe {} hypervisor {}",
        (l1[1] >> 16) & 0xff,
        bit(l1[2], 0),
        bit(l1[2], 9),
        bit(l1[2], 19),
        bit(l1[2], 20),
        bit(l1[2], 23),
        bit(l1[2], 25),
        bit(l1[2], 1),
        bit(l1[2], 28),
        bit(l1[2], 12),
        bit(l1[2], 29),
        bit(l1[2], 26),
        bit(l1[2], 27),
        bit(l1[2], 30),
        bit(l1[2], 22),
        bit(l1[2], 31)
    );
    println!(
        "cpuid: leaf 7: bmi1 {} avx2 {} bmi2 {} erms {} adx {} sha {} clflushopt {} clwb {} rdseed {} avx512f {} rdpid {}; 0x80000001: lzcnt {} sse4a {} prefetchw {} rdtscp {} monitorx {}",
        bit(l7[1], 3),
        bit(l7[1], 5),
        bit(l7[1], 8),
        bit(l7[1], 9),
        bit(l7[1], 19),
        bit(l7[1], 29),
        bit(l7[1], 23),
        bit(l7[1], 24),
        bit(l7[1], 18),
        bit(l7[1], 16),
        bit(l7[2], 22),
        bit(e1[2], 5),
        bit(e1[2], 6),
        bit(e1[2], 8),
        bit(e1[3], 27),
        bit(e1[2], 29)
    );
    check(
        "cpuid: avx2, fma, bmi1, bmi2",
        (bit(l7[1], 5) & bit(l1[2], 12) & bit(l7[1], 3) & bit(l7[1], 8)) as u64,
        1,
    );
    check("cpuid: no avx512f", bit(l7[1], 16) as u64, 0);
    check(
        "cpuid: 16 logical processors",
        ((l1[1] >> 16) & 0xff) as u64,
        16,
    );

    // Thread states made and freed (what translated.rs does at every guest thread's end): 500
    // short-lived threads, one at a time, each running a function; resident memory must not climb.
    let add = g.lay(&[0x48, 0x8d, 0x04, 0x11, 0xc3]) as usize; // lea rax, [rcx + rdx]; ret
    let stack_top = memory + 0x7_0000;
    let round = |n: usize| {
        for i in 0..n {
            std::thread::spawn(move || {
                let t = Thread::new(stack_top as u64).expect("a thread state");
                // SAFETY: the code above, on this thread; freed after its last call.
                unsafe {
                    assert_eq!(t.call(add as u64, &[i as u64, 1]), i as u64 + 1);
                    t.free();
                }
            })
            .join()
            .unwrap();
        }
    };
    round(50);
    let before = resident_mb();
    round(500);
    let after = resident_mb();
    println!(
        "500 thread states made, run and freed: resident {before} MiB before, {after} MiB after"
    );
    assert!(after <= before + 16, "thread states leak");

    match std::env::args().nth(1).as_deref() {
        // A #UD: the block's code raises it; the bridge's fault hook names the address.
        Some("ud2") => {
            g.run(&[0x90, 0x0f, 0x0b], &[]);
        }
        // TPAUSE (66 0F AE /6, register form): FEXCore leaves it unimplemented without WFxT.
        Some("tpause") => {
            g.run(&[0x66, 0x0f, 0xae, 0xf1, 0xc3], &[]);
        }
        _ => {}
    }
    println!("ok: {} messages from FEXCore", fexbridge::messages());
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

/// Resident memory now (task_info's resident size, MiB).
fn resident_mb() -> u64 {
    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(task: u32, flavor: u32, out: *mut u64, count: *mut u32) -> i32;
    }
    // MACH_TASK_BASIC_INFO (20): virtual_size, resident_size, resident_size_max, ... (u64 words).
    let mut info = [0u64; 8];
    let mut count = 12u32;
    // SAFETY: a buffer as large as the count says (12 natural words of 4 bytes).
    unsafe { task_info(mach_task_self(), 20, info.as_mut_ptr(), &mut count) };
    info[1] >> 20
}
