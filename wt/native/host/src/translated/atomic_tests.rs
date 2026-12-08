//! The title's interlocked forms, translated and run by FEXCore on several threads at once.
//!
//! What the title's streaming code stands on (decoded: `analysis/decoded/streaming.md`):
//!   - `lock xadd word`: the sparse pools' use count of a 64 KiB slot page (image +0x4c030
//!     adds 1 and maps the page for the first user, +0x189080 takes 1 away);
//!   - `lock cmpxchg word`: the pools' trimming (a page whose count is exactly 0x100 goes to
//!     0 and is unmapped, +0xb18ce0), the 16-bit list heads (+0x51a2a70);
//!   - `lock cmpxchg dword`: the pools' free lists (index below, a change count above);
//!   - `lock cmpxchg qword`: the lists a request record travels on between the update's
//!     workers, the loader and the main thread (+0x258b150, +0x2593560);
//!   - `lock xadd dword`: the update's 503 partitions handed to its workers, each once
//!     (+0x9d93f0);
//!   - `lock or` / `lock and` on bytes and dwords: the pools' and the loader's bitmaps;
//!   - `lock cmpxchg16b`: not on that path; here because a pair that tears is the same defect.
//! Each is run at its natural alignment and at placements where the arm64 instruction
//! FEXCore emits cannot be used as it is (an odd address, across a 16-byte boundary, across a
//! cache line, across a host page): there the access faults and the bridge repairs it
//! (`fexb_unaligned`), and the repair has to be as atomic as the instruction.
//! A lost or doubled update shows as a wrong total; a store wider than the operand as a
//! changed neighbour.

use std::sync::atomic::{AtomicUsize, Ordering};

const THREADS: usize = 4;

/// `rcx` the word, `rdx` how many times: `lock xadd word [rcx], ax` with ax = 1.
const XADD16: &[u8] = &[
    0xB8, 1, 0, 0, 0, 0x66, 0xF0, 0x0F, 0xC1, 0x01, 0x48, 0xFF, 0xCA, 0x75, 0xF1, 0xC3,
];
/// `lock xadd dword [rcx], eax` with eax = 1.
const XADD32: &[u8] = &[
    0xB8, 1, 0, 0, 0, 0xF0, 0x0F, 0xC1, 0x01, 0x48, 0xFF, 0xCA, 0x75, 0xF2, 0xC3,
];
/// Read, add 1, `lock cmpxchg word [rcx], r8w`, again until it took.
const CMPXCHG16: &[u8] = &[
    0x0F, 0xB7, 0x01, 0x44, 0x8D, 0x40, 0x01, 0x66, 0xF0, 0x44, 0x0F, 0xB1, 0x01, 0x75, 0xF4, 0x48,
    0xFF, 0xCA, 0x75, 0xEC, 0xC3,
];
/// The same with `lock cmpxchg dword [rcx], r8d`.
const CMPXCHG32: &[u8] = &[
    0x8B, 0x01, 0x44, 0x8D, 0x40, 0x01, 0xF0, 0x44, 0x0F, 0xB1, 0x01, 0x75, 0xF5, 0x48, 0xFF, 0xCA,
    0x75, 0xEE, 0xC3,
];
/// The same with `lock cmpxchg qword [rcx], r8`.
const CMPXCHG64: &[u8] = &[
    0x48, 0x8B, 0x01, 0x4C, 0x8D, 0x40, 0x01, 0xF0, 0x4C, 0x0F, 0xB1, 0x01, 0x75, 0xF5, 0x48, 0xFF,
    0xCA, 0x75, 0xED, 0xC3,
];
/// Both halves of the 16 bytes at `rcx` read, 1 added to each, `lock cmpxchg16b`, again
/// until it took.
const CMPXCHG16B: &[u8] = &[
    0x53, 0x49, 0x89, 0xC9, 0x49, 0x89, 0xD2, // push rbx; mov r9, rcx; mov r10, rdx
    0x49, 0x8B, 0x01, 0x49, 0x8B, 0x51, 0x08, // mov rax, [r9]; mov rdx, [r9+8]
    0x48, 0x8D, 0x58, 0x01, 0x48, 0x8D, 0x4A, 0x01, // lea rbx, [rax+1]; lea rcx, [rdx+1]
    0xF0, 0x49, 0x0F, 0xC7, 0x09, 0x75, 0xF1, // lock cmpxchg16b [r9]; jnz the leas
    0x49, 0xFF, 0xCA, 0x75, 0xE5, 0x5B, 0xC3, // dec r10; jnz the reads; pop rbx; ret
];
/// `r8b` a bit of the byte at `rcx`: `lock or` sets it, it must then read set (only this
/// thread clears it), `lock and` clears it; returns how often it did not read set.
const BITS8: &[u8] = &[
    0x31, 0xC0, 0x45, 0x89, 0xC1, 0x41, 0xF6, 0xD1, // xor eax, eax; mov r9d, r8d; not r9b
    0xF0, 0x44, 0x08, 0x01, 0x44, 0x84, 0x01, 0x75, 0x02, 0xFF,
    0xC0, // lock or [rcx], r8b; test [rcx], r8b; jnz; inc eax
    0xF0, 0x44, 0x20, 0x09, 0x48, 0xFF, 0xCA, 0x75, 0xEC,
    0xC3, // lock and [rcx], r9b; dec rdx; jnz; ret
];
/// The same on a dword with `r8d` (the bitmaps' `lock or dword` / `lock and dword`).
const BITS32: &[u8] = &[
    0x31, 0xC0, 0x45, 0x89, 0xC1, 0x41, 0xF7, 0xD1, // xor eax, eax; mov r9d, r8d; not r9d
    0xF0, 0x44, 0x09, 0x01, 0x44, 0x85, 0x01, 0x75, 0x02, 0xFF,
    0xC0, // lock or [rcx], r8d; test [rcx], r8d; jnz; inc eax
    0xF0, 0x44, 0x21, 0x09, 0x48, 0xFF, 0xCA, 0x75, 0xEC,
    0xC3, // lock and [rcx], r9d; dec rdx; jnz; ret
];

struct Guest {
    base: usize,
    next: AtomicUsize,
}

const CODE: usize = 0x1_0000;
/// Data: three host pages, the tests' words round the boundary of the first two.
const DATA: usize = 3 * 0x4000;

impl Guest {
    fn new() -> Guest {
        // SAFETY: a fresh anonymous mapping: guest code, then data.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                CODE + DATA,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED);
        Guest {
            base: base as usize,
            next: AtomicUsize::new(0),
        }
    }
    fn lay(&self, code: &[u8]) -> usize {
        let at = self.base
            + self
                .next
                .fetch_add(code.len().next_multiple_of(64), Ordering::Relaxed);
        assert!(at + code.len() <= self.base + CODE);
        // SAFETY: inside the mapping, not yet run.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
        at
    }
    /// The first byte of the second host page of the data (64 KiB-aligned mapping + 64 KiB
    /// + 16 KiB): `boundary() - n` puts an operand across every boundary there is.
    fn boundary(&self) -> usize {
        self.base + CODE + 0x4000
    }
}

/// `code(word, count, extra)` on [`THREADS`] threads at once; what each returned.
fn together(code: usize, word: usize, count: u64, extra: impl Fn(usize) -> u64 + Sync) -> Vec<u64> {
    let start = std::sync::Barrier::new(THREADS);
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let (start, extra) = (&start, &extra);
                s.spawn(move || {
                    start.wait();
                    // SAFETY: the code laid above, of the Win64 convention; the word is mapped.
                    unsafe { xenora_host::guest::call(code, &[word as u64, count, extra(t)]) }
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a guest thread"))
            .collect()
    })
}

/// Sets the 16 bytes before and after an operand, and says afterwards whether they stand.
struct Fence {
    at: usize,
    len: usize,
}

impl Fence {
    fn new(at: usize, len: usize) -> Fence {
        // SAFETY: inside the data pages.
        unsafe {
            std::ptr::write_bytes((at - 16) as *mut u8, 0xA5, 16);
            std::ptr::write_bytes(at as *mut u8, 0, len);
            std::ptr::write_bytes((at + len) as *mut u8, 0x5A, 16);
        }
        Fence { at, len }
    }
    fn stands(&self) -> bool {
        // SAFETY: as above.
        unsafe {
            (0..16).all(|i| {
                ((self.at - 16 + i) as *const u8).read() == 0xA5
                    && ((self.at + self.len + i) as *const u8).read() == 0x5A
            })
        }
    }
}

/// Offsets below a 16 KiB host page boundary (which is a 64-byte line and a 16-byte
/// boundary too) for an operand of `size`: its natural alignment, an odd address inside 16
/// bytes, across 16 bytes only, across a cache line only, across the page.
fn placements(g: &Guest, size: usize) -> Vec<(&'static str, usize)> {
    let b = g.boundary();
    let mut v = vec![
        ("aligned", b - 0x400),
        ("odd address, inside 16 bytes", b - 0x400 + 1),
    ];
    if size > 1 {
        v.push(("across a 16-byte boundary", b - 0x400 + 16 - size / 2));
        v.push(("across a cache line", b - 0x400 + 64 - size / 2));
        v.push(("across a host page", b - size / 2));
    }
    v
}

#[test]
fn the_titles_interlocked_forms_are_atomic_under_translation() {
    super::seh_tests::translator();
    let g = Guest::new();
    let mut wrong = Vec::new();
    let mut note = |what: &str, place: &str, got: u64, want: u64, fence: &Fence| {
        let repaired = fexbridge::repairs().len();
        eprintln!(
            "{what:<22} {place:<30} {got:#x} (expected {want:#x}) neighbours {} (repairs noted so far: {repaired})",
            if fence.stands() { "stand" } else { "CHANGED" }
        );
        if got != want || !fence.stands() {
            wrong.push(format!(
                "{what}, {place}: {got:#x}, expected {want:#x}, neighbours {}",
                if fence.stands() { "stand" } else { "changed" }
            ));
        }
    };
    // (Repaired placements take a fault for every access until the instruction is patched,
    // and some forms are emulated in the handler every time: fewer rounds there.)
    let rounds = |place: &str| {
        if place == "aligned" {
            200_000u64
        } else {
            20_000
        }
    };
    let total = |n: u64| n * THREADS as u64;

    for (name, code, size) in [
        ("lock xadd word", XADD16, 2),
        ("lock cmpxchg word", CMPXCHG16, 2),
        ("lock xadd dword", XADD32, 4),
        ("lock cmpxchg dword", CMPXCHG32, 4),
        ("lock cmpxchg qword", CMPXCHG64, 8),
    ] {
        let code = g.lay(code);
        for (place, at) in placements(&g, size) {
            let fence = Fence::new(at, size);
            together(code, at, rounds(place), |_| 0);
            let mut bytes = [0u8; 8];
            // SAFETY: the operand, inside the data pages.
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), size) };
            let mask = if size == 8 {
                u64::MAX
            } else {
                (1u64 << (size * 8)) - 1
            };
            note(
                name,
                place,
                u64::from_le_bytes(bytes),
                total(rounds(place)) & mask,
                &fence,
            );
        }
    }

    // The pair: both halves move together, on a 16-byte boundary as the instruction wants.
    {
        let code = g.lay(CMPXCHG16B);
        let at = g.boundary() - 0x800;
        let fence = Fence::new(at, 16);
        together(code, at, 200_000, |_| 0);
        // SAFETY: the operand.
        let (lo, hi) = unsafe { ((at as *const u64).read(), ((at + 8) as *const u64).read()) };
        note(
            "lock cmpxchg16b (low)",
            "aligned",
            lo,
            total(200_000),
            &fence,
        );
        note(
            "lock cmpxchg16b (high)",
            "aligned",
            hi,
            total(200_000),
            &fence,
        );
    }

    // The bitmaps: a bit a thread set stays set until that thread clears it, whatever the
    // others do to the bits beside it.
    for (name, code, size) in [
        ("lock or/and byte", BITS8, 1),
        ("lock or/and dword", BITS32, 4),
    ] {
        let code = g.lay(code);
        for (place, at) in placements(&g, size) {
            let fence = Fence::new(at, size);
            let lost: u64 = together(code, at, rounds(place), |t| 1 << (t * 2))
                .iter()
                .sum();
            let mut bytes = [0u8; 8];
            // SAFETY: the operand.
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), size) };
            note(
                name,
                place,
                lost << 32 | u64::from_le_bytes(bytes),
                0,
                &fence,
            );
        }
    }

    assert!(
        wrong.is_empty(),
        "interlocked forms that are not atomic under translation:\n  {}",
        wrong.join("\n  ")
    );
}
