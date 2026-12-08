use super::vm::*;
use super::xmem::*;
use super::*;

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;
const P64: usize = phys::PAGE64K;
/// Fixed addresses no other test (nor the kernel's own placement) uses: tests run in
/// parallel, so a freed address may be handed to another test at once.
const FIXED_A: usize = 0x5A00_0000_0000;
const FIXED_B: usize = 0x5B00_0000_0000;

fn setup() {
    unsafe { teb::setup_thread() };
}

fn q(addr: usize) -> MemoryBasicInformation {
    let mut m = MemoryBasicInformation::default();
    assert_eq!(
        unsafe { VirtualQuery(addr, &mut m, size_of::<MemoryBasicInformation>()) },
        48
    );
    m
}

#[test]
fn memory_page_size_is_4k_under_rosetta() {
    assert_eq!(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }, 4096);
}

#[test]
fn memory_huge_reservations_cost_nothing() {
    setup();
    let before = footprint();
    // As the title does at startup: 64 KiB-page reservations of 24 GiB, twice, then more.
    let a = unsafe { XMemVirtualAlloc(0, 0x6_0000_0000, 0x2040_2000, 0, 0x21) };
    let b = unsafe { XMemVirtualAlloc(0, 0x6_0000_0000, 0x2040_2000, 0, 0x21) };
    let c = unsafe { XMemVirtualAlloc(0, 0x4940_0000, 0x2040_2000, 0, 0x21) };
    assert!(a != 0 && b != 0 && c != 0);
    for p in [a, b, c] {
        assert_eq!(p % GRANULARITY, 0);
        assert!(
            p >= 1 << 32 && p + 0x6_0000_0000 <= 1 << 40,
            "{p:#x} outside the 40-bit window"
        );
    }
    let m = q(a + 5 * GIB);
    assert_eq!(
        (m.state, m.allocation_base, m.base_address),
        (MEM_RESERVE, a as u64, (a + 5 * GIB) as u64)
    );
    assert_eq!(m.region_size, (0x6_0000_0000 - 5 * GIB) as u64);
    // Committing 8 GiB touches nothing either.
    let d = unsafe { VirtualAlloc(0, 8 * GIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(d != 0 && d < USER_MAX);
    unsafe { (d as *mut u8).add(4 * GIB).write(1) };
    let grown = footprint().saturating_sub(before);
    assert!(grown < 64 * MIB, "footprint grew by {grown:#x}");
    for p in [a, b, c, d] {
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    }
}

#[test]
fn memory_commit_decommit_zero_fill() {
    setup();
    let base = unsafe { VirtualAlloc(0, MIB, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(base != 0 && base % GRANULARITY == 0);
    assert_eq!(q(base).state, MEM_RESERVE);
    assert_eq!(q(base).allocation_protect, PAGE_NOACCESS);
    // Commit inside the reservation (address rounded down to the page).
    assert_eq!(
        unsafe { VirtualAlloc(base + 0x10010, 0x2000, MEM_COMMIT, PAGE_READWRITE) },
        base + 0x10000
    );
    let p = (base + 0x10000) as *mut u64;
    unsafe {
        assert_eq!(p.read(), 0);
        p.write(0xdead_beef);
        p.add(1024).write(7); // second page (0x10010 + 0x2000 spans pages 0x10000..0x13000)
    }
    let m = q(base + 0x10000);
    assert_eq!(
        (m.state, m.protect, m.region_size, m.typ),
        (MEM_COMMIT, PAGE_READWRITE, 0x3000, MEM_PRIVATE)
    );
    // Commit again: contents stay.
    assert_eq!(
        unsafe { VirtualAlloc(base + 0x10000, 0x1000, MEM_COMMIT, PAGE_READWRITE) },
        base + 0x10000
    );
    assert_eq!(unsafe { p.read() }, 0xdead_beef);
    // Decommit discards; a later commit reads zero.
    assert_eq!(
        unsafe { VirtualFree(base + 0x10000, 0x1000, MEM_DECOMMIT) },
        1
    );
    assert_eq!(q(base + 0x10000).state, MEM_RESERVE);
    assert_eq!(q(base + 0x11000).state, MEM_COMMIT);
    assert_ne!(
        unsafe { VirtualAlloc(base + 0x10000, 0x1000, MEM_COMMIT, PAGE_READWRITE) },
        0
    );
    assert_eq!(unsafe { p.read() }, 0);
    assert_eq!(unsafe { p.add(1024).read() }, 7);
    // Decommit with size 0 needs the base and takes everything.
    assert_eq!(unsafe { VirtualFree(base + 0x10000, 0, MEM_DECOMMIT) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(unsafe { VirtualFree(base, 0, MEM_DECOMMIT) }, 1);
    let m = q(base);
    assert_eq!((m.state, m.region_size), (MEM_RESERVE, MIB as u64));
    // Commit with no address implies a reservation.
    let c = unsafe { VirtualAlloc(0, 100, MEM_COMMIT, PAGE_READWRITE) };
    assert!(c != 0 && c % GRANULARITY == 0);
    assert_eq!(unsafe { (c as *const u8).read() }, 0);
    assert_eq!((q(c).state, q(c).region_size), (MEM_COMMIT, 0x1000));
    // Committing outside any reservation fails.
    assert_eq!(
        unsafe { VirtualAlloc(FIXED_B, 0x1000, MEM_COMMIT, PAGE_READWRITE) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    // Bad protections / types.
    assert_eq!(
        unsafe { VirtualAlloc(0, 0x1000, MEM_COMMIT, PAGE_READWRITE | PAGE_READONLY) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(unsafe { VirtualAlloc(0, 0, MEM_COMMIT, PAGE_READWRITE) }, 0);
    assert_eq!(unsafe { VirtualAlloc(0, 0x1000, 0x40, PAGE_READWRITE) }, 0);
    // Accepted modifiers and flags.
    let w = unsafe {
        VirtualAlloc(
            0,
            0x1000,
            MEM_COMMIT | MEM_TOP_DOWN | MEM_LARGE_PAGES,
            PAGE_READWRITE | PAGE_WRITECOMBINE,
        )
    };
    assert_ne!(w, 0);
    assert_eq!(
        unsafe { VirtualAlloc(w, 0x1000, MEM_RESET, PAGE_NOACCESS) },
        w
    );
    for p in [base, c, w] {
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    }
}

#[test]
fn memory_protect_and_query_runs() {
    setup();
    let base = unsafe { VirtualAlloc(0, 16 * PAGE, MEM_RESERVE, PAGE_READWRITE) };
    assert_ne!(
        unsafe { VirtualAlloc(base, 8 * PAGE, MEM_COMMIT, PAGE_READWRITE) },
        0
    );
    let mut old = 0;
    assert_eq!(
        unsafe { VirtualProtect(base + 2 * PAGE, 2 * PAGE, PAGE_READONLY, &mut old) },
        1
    );
    assert_eq!(old, PAGE_READWRITE);
    assert_eq!(
        unsafe { VirtualProtect(base + 3 * PAGE, 1, PAGE_EXECUTE_READ, &mut old) },
        1
    );
    assert_eq!(old, PAGE_READONLY);
    let runs: Vec<(usize, u32, u32)> = {
        let mut v = Vec::new();
        let mut at = base;
        while at < base + 16 * PAGE {
            let m = q(at);
            assert_eq!(m.allocation_base, base as u64);
            v.push((m.region_size as usize / PAGE, m.state, m.protect));
            at += m.region_size as usize;
        }
        v
    };
    assert_eq!(
        runs,
        vec![
            (2, MEM_COMMIT, PAGE_READWRITE),
            (1, MEM_COMMIT, PAGE_READONLY),
            (1, MEM_COMMIT, PAGE_EXECUTE_READ),
            (4, MEM_COMMIT, PAGE_READWRITE),
            (8, MEM_RESERVE, 0),
        ]
    );
    // The host protection really changed.
    let mut info = [0i32; 16];
    let (mut a, mut s, mut cnt, mut obj) = ((base + 2 * PAGE) as u64, 0u64, 9u32, 0u32);
    unsafe extern "C" {
        fn mach_vm_region(
            t: u32,
            a: *mut u64,
            s: *mut u64,
            f: i32,
            i: *mut i32,
            c: *mut u32,
            o: *mut u32,
        ) -> i32;
    }
    assert_eq!(
        unsafe {
            mach_vm_region(
                task_self(),
                &mut a,
                &mut s,
                9,
                info.as_mut_ptr(),
                &mut cnt,
                &mut obj,
            )
        },
        0
    );
    assert_eq!((a as usize, info[0]), (base + 2 * PAGE, libc::PROT_READ));
    // Back to read-write merges the runs again.
    assert_eq!(
        unsafe { VirtualProtect(base + 2 * PAGE, 2 * PAGE, PAGE_READWRITE, &mut old) },
        1
    );
    assert_eq!(q(base).region_size as usize, 8 * PAGE);
    // Reserved pages cannot be protected; ranges must stay in the allocation.
    assert_eq!(
        unsafe { VirtualProtect(base + 7 * PAGE, 2 * PAGE, PAGE_READONLY, &mut old) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        unsafe { VirtualProtect(base, PAGE, PAGE_READONLY, std::ptr::null_mut()) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_NOACCESS);
    assert_eq!(unsafe { VirtualProtect(base, PAGE, 0x3, &mut old) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    // Guard pages are accepted (with the base protection).
    assert_eq!(
        unsafe { VirtualProtect(base, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) },
        1
    );
    assert_eq!(q(base).protect, PAGE_READWRITE | PAGE_GUARD);
    // Buffer too small.
    let mut m = MemoryBasicInformation::default();
    assert_eq!(unsafe { VirtualQueryEx(u64::MAX, base, &mut m, 47) }, 0);
    assert_eq!(teb::last_error(), ERROR_BAD_LENGTH);
    assert_eq!(
        unsafe { VirtualQueryEx(u64::MAX, MAX_APP_ADDRESS + 1, &mut m, 48) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 1);
}

#[test]
fn memory_host_memory_is_described_and_protectable() {
    setup();
    let local = 5u64;
    let m = q(&local as *const u64 as usize);
    assert_eq!(
        (m.state, m.protect, m.typ),
        (MEM_COMMIT, PAGE_READWRITE, MEM_PRIVATE)
    );
    // Host heap pages (not tracked here) can be protected like any committed page.
    let v = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            2 * PAGE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as usize;
    let mut old = 0;
    assert_eq!(
        unsafe { VirtualProtect(v, PAGE, PAGE_READONLY, &mut old) },
        1
    );
    assert_eq!(old, PAGE_READWRITE);
    assert_eq!(q(v).protect, PAGE_READONLY);
    unsafe { libc::munmap(v as *mut _, 2 * PAGE) };
    // Below 4 GiB is the host's __PAGEZERO: not a VM entry, but nothing can be mapped there.
    assert_eq!(
        unsafe { VirtualAlloc(0x10000, GRANULARITY, MEM_RESERVE, PAGE_READWRITE) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
}

#[test]
fn memory_release_rules_and_fixed_addresses() {
    setup();
    let base = unsafe {
        VirtualAlloc(
            FIXED_A + 0x1234,
            4 * GRANULARITY,
            MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    assert_eq!(base, FIXED_A);
    assert_eq!(
        q(base).region_size as usize,
        0x42000,
        "rounded down to 64 KiB, end rounded up to the page"
    );
    assert_eq!(unsafe { VirtualFree(base, 0x1000, MEM_RELEASE) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(unsafe { VirtualFree(base + PAGE, 0, MEM_RELEASE) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        unsafe { VirtualFree(base, 0, MEM_RELEASE | MEM_DECOMMIT) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(unsafe { VirtualFree(base, 0, 0) }, 0);
    // A reservation over an existing one fails.
    assert_eq!(
        unsafe { VirtualAlloc(base + GRANULARITY, GRANULARITY, MEM_RESERVE, PAGE_READWRITE) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 1);
    assert_eq!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(q(base).state, MEM_FREE);
    // The freed address can be asked for explicitly (rounded down to 64 KiB).
    let again = unsafe {
        VirtualAlloc(
            base + 0x1234,
            GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    assert_eq!(again, base);
    assert_eq!(
        q(base).state,
        MEM_RESERVE,
        "only the asked pages are committed"
    );
    assert_eq!(q(base + 0x1000).state, MEM_COMMIT);
    assert_eq!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 1);
    // An address the host already uses is never handed out.
    let host = Box::new([0u8; 1 << 17]);
    let hp = (host.as_ptr() as usize + GRANULARITY) & !(GRANULARITY - 1);
    assert_eq!(
        unsafe { VirtualAlloc(hp, GRANULARITY, MEM_RESERVE, PAGE_READWRITE) },
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_ADDRESS);
    drop(host);
}

#[test]
fn memory_placeholders_split_and_coalesce() {
    setup();
    let a = unsafe { XMemVirtualAlloc(0, 4 * P64, 0x2040_2000, 0, PAGE_NOACCESS) };
    assert_ne!(a, 0);
    assert_eq!(
        unsafe { VirtualFree(a + P64, P64, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
        1
    );
    assert_eq!(q(a).region_size as usize, P64);
    assert_eq!(q(a + P64).allocation_base as usize, a + P64);
    assert_eq!(q(a + 2 * P64).allocation_base as usize, a + 2 * P64);
    // The split part replaced as a 64 KiB-page reservation: stays itself.
    assert_eq!(
        unsafe { XMemVirtualAlloc(a + P64, P64, 0x2040_6000, 0, PAGE_READWRITE) },
        a + P64
    );
    assert_eq!(
        unsafe { VirtualFree(a, 4 * P64, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) },
        1
    );
    assert_eq!(
        (
            q(a + 3 * P64).allocation_base as usize,
            q(a).region_size as usize
        ),
        (a, 4 * P64)
    );
    assert_eq!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 1);
}

/// The title's descriptor setup (game+0x1e86440): an explicit MEM_RESERVE_PLACEHOLDER
/// reservation (without 64 KiB pages), split with VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).
#[test]
fn memory_explicit_placeholder_reservation_title_sequence() {
    setup();
    let a = unsafe { XMemVirtualAlloc(0, 4 * P64, 0x42000, GRAPHICS, PAGE_NOACCESS) };
    assert_ne!(a, 0);
    assert_eq!(q(a).region_size as usize, 4 * P64);
    // Split the middle out: three placeholders.
    assert_eq!(unsafe { VirtualFree(a + P64, 2 * P64, 0x8002) }, 1);
    assert_eq!(q(a).region_size as usize, P64);
    assert_eq!(q(a + P64).allocation_base as usize, a + P64);
    assert_eq!(q(a + P64).region_size as usize, 2 * P64);
    assert_eq!(q(a + 3 * P64).allocation_base as usize, a + 3 * P64);
    // Splitting a whole placeholder is invalid, as is a range outside any allocation.
    assert_eq!(unsafe { VirtualFree(a + P64, 2 * P64, 0x8002) }, 0);
    assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(unsafe { VirtualFree(FIXED_B, P64, 0x8002) }, 0);
    // Replace the middle with committed memory, then free it back to a placeholder.
    let m = unsafe {
        XMemVirtualAlloc(
            a + P64,
            2 * P64,
            0x2000_0000 | 0x40_0000 | 0x1000 | 0x4000,
            GRAPHICS,
            PAGE_READWRITE,
        )
    };
    assert_eq!(m, a + P64);
    assert_eq!(q(m).state, MEM_COMMIT);
    unsafe { (m as *mut u8).write(7) };
    assert_eq!(
        unsafe { VirtualFree(m, 2 * P64, 0x8002) },
        1,
        "an allocation freed back to a placeholder"
    );
    assert_eq!(
        (q(m).state, q(m).region_size as usize),
        (MEM_RESERVE, 2 * P64)
    );
    // It is a placeholder again (can be split), and everything coalesces back.
    assert_eq!(unsafe { VirtualFree(m, P64, 0x8002) }, 1);
    assert_eq!(
        unsafe { VirtualFree(a, 4 * P64, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) },
        1
    );
    assert_eq!(
        (
            q(a + 3 * P64).allocation_base as usize,
            q(a).region_size as usize
        ),
        (a, 4 * P64)
    );
    // One placeholder alone cannot be coalesced.
    assert_eq!(
        unsafe { VirtualFree(a, 4 * P64, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) },
        0
    );
    // A placeholder cannot be committed in the same call.
    assert_eq!(
        unsafe { XMemVirtualAlloc(0, P64, 0x43000, GRAPHICS, PAGE_NOACCESS) },
        0
    );
    assert_eq!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 1);
}

#[test]
fn memory_free_to_placeholder_keeps_the_rest_of_an_allocation() {
    setup();
    let a = unsafe { VirtualAlloc(0, 4 * P64, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert_ne!(a, 0);
    // Not a placeholder: the middle goes back to a placeholder, the ends stay committed.
    assert_eq!(unsafe { VirtualFree(a + P64, 2 * P64, 0x8002) }, 1);
    assert_eq!((q(a).state, q(a).region_size as usize), (MEM_COMMIT, P64));
    assert_eq!(
        (q(a + P64).state, q(a + P64).region_size as usize),
        (MEM_RESERVE, 2 * P64)
    );
    assert_eq!(q(a + 3 * P64).state, MEM_COMMIT);
    assert_eq!(unsafe { VirtualFree(a + P64, P64, 0x8002) }, 1);
    for at in [a, a + P64, a + 2 * P64, a + 3 * P64] {
        assert_eq!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 1);
    }
}

/// The page-alias function behind the GPU's `CopyPageMappingsBatchX`.
#[test]
fn memory_alias_pages_between_ranges() {
    setup();
    let mut pages = [0usize; 2];
    let mut n = 2usize;
    assert_eq!(
        unsafe { XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()) },
        1
    );
    let reserve = || unsafe { XMemVirtualAlloc(0, 4 * P64, 0x2040_2000, 0, PAGE_READWRITE) };
    let (pool, heap) = (reserve(), reserve());
    assert_eq!(
        unsafe { XMemMapPhysicalPages(pool, 2, pages.as_ptr()) },
        pool
    );
    unsafe { (pool as *mut u8).write(0x11) };
    unsafe { ((pool + P64) as *mut u8).write(0x22) };
    // Two pages of the pool at the heap's pages 1 and 2.
    phys::alias(heap + P64, pool, 2 * P64).unwrap();
    unsafe {
        assert_eq!(((heap + P64) as *const u8).read(), 0x11);
        assert_eq!(((heap + 2 * P64) as *const u8).read(), 0x22);
        ((heap + 2 * P64) as *mut u8).add(5).write(0x33);
        assert_eq!(
            ((pool + P64) as *const u8).add(5).read(),
            0x33,
            "the views alias each other"
        );
    }
    assert_eq!(
        (q(heap + P64).state, q(heap + P64).region_size as usize),
        (MEM_COMMIT, 2 * P64)
    );
    assert_eq!(q(heap).state, MEM_RESERVE);
    // The same page twice (one constant page), then replaced in place.
    phys::alias(heap, pool, P64).unwrap();
    phys::alias(heap + 3 * P64, pool, P64).unwrap();
    assert_eq!(unsafe { ((heap + 3 * P64) as *const u8).read() }, 0x11);
    // A source that is not physical memory fails and leaves the target alone.
    let plain = unsafe { VirtualAlloc(0, P64, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(
        phys::alias(heap + P64, plain, P64),
        Err(ERROR_INVALID_ADDRESS)
    );
    assert_eq!(unsafe { ((heap + P64) as *const u8).read() }, 0x11);
    // Bad arguments.
    assert_eq!(
        phys::alias(heap + 0x1000, pool, P64),
        Err(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(phys::alias(pool, pool, P64), Err(ERROR_INVALID_PARAMETER));
    // from == 0 unmaps.
    phys::alias(heap + P64, 0, 2 * P64).unwrap();
    assert_eq!(q(heap + P64).state, MEM_RESERVE);
    assert_eq!(
        unsafe { (pool as *const u8).read() },
        0x11,
        "the pool keeps its page"
    );
    assert_eq!(unsafe { VirtualFree(plain, 0, MEM_RELEASE) }, 1);
    unsafe { XMemFreePhysicalPages(2, pages.as_ptr()) };
    for p in [pool, heap] {
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    }
}

#[test]
fn memory_xmem_alloc_alignment() {
    setup();
    for (field, align) in [
        (0u64, 16usize),
        (4, 16),
        (0xc, 4096),
        (0x10, 64 * 1024),
        (0x15, 2 * MIB),
    ] {
        let attributes = field << 24 | 1 << 29;
        let p = unsafe { XMemAlloc(100, attributes) };
        assert_ne!(p, 0);
        assert_eq!(p % align, 0, "field {field:#x}");
        unsafe { std::ptr::write_bytes(p as *mut u8, 0xab, 100) };
        unsafe { XMemFree(p, attributes) };
    }
    let p = unsafe { XMemAllocDefault(1 << 20, 0) };
    assert_ne!(p, 0);
    unsafe { XMemFreeDefault(p, 0) };
    unsafe { XMemFree(0, 0) };
    // 32-bit memory needs room below 4 GiB, which the host's __PAGEZERO takes today.
    let p = unsafe { XMemAlloc(4096, 1 << 33) };
    if p != 0 {
        assert!(p < 1 << 32);
        unsafe { XMemFree(p, 1 << 33) };
    }
    assert_eq!(unsafe { XMemIsToolsMemAvailable() }, 0);
}

#[test]
fn memory_xmem_virtual_alloc_constraints() {
    setup();
    let p = unsafe {
        XMemVirtualAlloc(
            0,
            4 * MIB,
            0x2000_0000 | MEM_RESERVE | MEM_COMMIT,
            3 | 7 << 12,
            PAGE_READWRITE | 0x2000,
        )
    };
    assert_ne!(p, 0);
    assert_eq!(p % (2 * MIB), 0);
    assert!(p < 1 << 40);
    let mut x = XMemBasicInformation::default();
    assert_eq!(unsafe { XMemVirtualQuery(u64::MAX, p, &mut x) }, 1);
    assert_eq!(
        (x.mbi.state, x.mbi.protect, x.flags & GRAPHICS),
        (MEM_COMMIT, PAGE_READWRITE, GRAPHICS)
    );
    assert_eq!(size_of::<XMemBasicInformation>(), 0x40);
    // (The console header's 120 bytes: `xmem.h` XMEM_WORKING_SET_STATISTICS.)
    assert_eq!(size_of::<WorkingSet>(), 120);
    assert_eq!(std::mem::offset_of!(WorkingSet, title_used_peak), 0x58);
    assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    assert_eq!(
        unsafe { XMemVirtualQuery(u64::MAX, FIXED_B + 0x10, &mut x) },
        1
    );
    assert_eq!(
        (x.mbi.state, x.mbi.base_address, x.flags),
        (MEM_FREE, FIXED_B as u64, 0)
    );
    // Address field 0x6 (41 bits).
    let p = unsafe { XMemVirtualAlloc(0, 16 * GIB, MEM_RESERVE, 6 << 12, PAGE_NOACCESS) };
    assert!(p >= 1 << 32 && p + 16 * GIB <= 1 << 41, "{p:#x}");
    assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    // Working set and transfers.
    let mut ws = WorkingSet::default();
    assert_eq!(
        unsafe { XMemGetWorkingSetStatistics(0x2000_0001, &mut ws) },
        1
    );
    assert!(ws.title_used > 0 && ws.title_limit > 0);
    assert_eq!(unsafe { XMemTransferMemory(2, MIB) }, 0);
    assert_eq!(unsafe { XMemTransferMemory(0, 0) }, 1);
}

#[test]
fn memory_physical_pages_alias() {
    setup();
    let mut pages = [0usize; 3];
    let mut n = 3usize;
    assert_eq!(
        unsafe { XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()) },
        1
    );
    assert_eq!(n, 3);
    for p in pages {
        assert_eq!(
            (p >> 4 & 0x1f_ffff) << 4,
            p,
            "page numbers pack into 21 bits"
        );
    }
    let reserve = || unsafe { XMemVirtualAlloc(0, 3 * P64, 0x2040_2000, 0, PAGE_READWRITE) };
    let (a, b) = (reserve(), reserve());
    assert!(a != 0 && b != 0);
    let at = |base: usize, page: usize| base + page * P64;
    assert_eq!(unsafe { XMemMapPhysicalPages(a, 3, pages.as_ptr()) }, a);
    assert_eq!(
        unsafe { XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()) },
        at(b, 1)
    );
    unsafe {
        assert_eq!((at(a, 2) as *const u8).read(), 0);
        (at(a, 2) as *mut u8).write(7);
        assert_eq!((at(b, 1) as *const u8).read(), 7);
        (at(b, 1) as *mut u8).add(0x1234).write(9);
        assert_eq!((at(a, 2) as *const u8).add(0x1234).read(), 9);
        (a as *mut u8).write(1);
    }
    let m = q(a);
    assert_eq!(
        (m.state, m.protect, m.region_size as usize),
        (MEM_COMMIT, PAGE_READWRITE, 3 * P64)
    );
    // Unmapping the middle page keeps its neighbours.
    assert_eq!(
        unsafe { XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()) },
        at(a, 1)
    );
    assert_eq!(q(at(a, 1)).state, MEM_RESERVE);
    assert_eq!(q(a).state, MEM_COMMIT);
    assert_eq!(unsafe { (at(a, 2) as *const u8).read() }, 7);
    // A scattered page lands in the hole; page number 0 unmaps.
    let addrs = [at(a, 1)];
    assert_eq!(
        unsafe { XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, pages.as_ptr()) },
        1
    );
    assert_eq!(unsafe { (at(a, 1) as *const u8).read() }, 1);
    assert_eq!(
        unsafe { XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, [0usize].as_ptr()) },
        1
    );
    assert_eq!(q(at(a, 1)).state, MEM_RESERVE);
    // Unknown pages and committed private memory are refused.
    assert_eq!(
        unsafe { XMemMapPhysicalPages(b, 1, [0x1230usize].as_ptr()) },
        0
    );
    let priv_ = unsafe { VirtualAlloc(0, P64, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(unsafe { XMemMapPhysicalPages(priv_, 1, pages.as_ptr()) }, 0);
    // VirtualProtect works on mapped pages and keeps the alias.
    let mut old = 0;
    assert_eq!(
        unsafe { VirtualProtect(at(b, 1), P64, PAGE_READONLY, &mut old) },
        1
    );
    assert_eq!(unsafe { (at(b, 1) as *const u8).read() }, 7);
    // Freed pages stay readable where mapped; reallocated they read zero.
    assert_eq!(unsafe { XMemFreePhysicalPages(3, pages.as_ptr()) }, 1);
    assert_eq!(unsafe { (at(a, 2) as *const u8).read() }, 7);
    let mut again = [0usize; 3];
    let mut n = 3;
    assert_eq!(
        unsafe { XMemAllocatePhysicalPages(0, &mut n, again.as_mut_ptr()) },
        1
    );
    let c = reserve();
    assert_eq!(unsafe { XMemMapPhysicalPages(c, 3, again.as_ptr()) }, c);
    for k in 0..3 {
        assert_eq!(unsafe { (at(c, k) as *const u8).read() }, 0);
        assert_eq!(unsafe { (at(c, k) as *const u8).add(0x1234).read() }, 0);
    }
    assert_eq!(unsafe { XMemFreePhysicalPages(3, again.as_ptr()) }, 1);
    for p in [a, b, c, priv_] {
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    }
}

#[test]
fn memory_heaps() {
    setup();
    let h = unsafe { GetProcessHeap() };
    assert_ne!(h, 0);
    let p = unsafe { HeapAlloc(h, 0x8, 100) };
    assert!(p != 0 && p % 16 == 0);
    assert!((0..100).all(|i| unsafe { (p as *const u8).add(i).read() } == 0));
    assert_eq!(unsafe { HeapSize(h, 0, p) }, 100);
    unsafe { std::ptr::write_bytes(p as *mut u8, 0xcc, 100) };
    let p = unsafe { HeapReAlloc(h, 0x8, p, 300) };
    assert_ne!(p, 0);
    assert_eq!(unsafe { HeapSize(h, 0, p) }, 300);
    assert_eq!(unsafe { (p as *const u8).add(99).read() }, 0xcc);
    assert!((100..300).all(|i| unsafe { (p as *const u8).add(i).read() } == 0));
    assert_eq!(unsafe { HeapReAlloc(h, 0x10, p, 1 << 20) }, 0);
    assert_eq!(unsafe { HeapFree(h, 0, p) }, 1);
    assert_eq!(unsafe { HeapFree(h, 0, 0) }, 1);
    let l = unsafe { LocalAlloc(0x40, 64) };
    assert!(l != 0 && unsafe { (l as *const u64).read() } == 0);
    assert_eq!(unsafe { LocalFree(l) }, 0);
    let g = unsafe { GlobalAlloc(0, 64) };
    assert_eq!(unsafe { GlobalFree(g) }, 0);
    let bogus = [0u64; 4];
    let bp = (bogus.as_ptr() as usize + 31) & !15;
    assert_eq!(unsafe { LocalFree(bp) }, bp);
    assert_eq!(teb::last_error(), crate::handles::ERROR_INVALID_HANDLE);
    assert_eq!(unsafe { HeapSize(h, 0, bp) }, usize::MAX);
}

#[test]
fn memory_threads_share_the_manager() {
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                setup();
                for _ in 0..200 {
                    let p = unsafe {
                        VirtualAlloc(0, 3 * GRANULARITY, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                    };
                    assert_ne!(p, 0);
                    unsafe { (p as *mut u32).write(1) };
                    assert_eq!(unsafe { VirtualFree(p + PAGE, PAGE, MEM_DECOMMIT) }, 1);
                    assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

/// The listener for replaced mappings hears of a decommit (the pages are
/// exchanged for fresh ones) and of a release, with ranges that cover what
/// was freed; and not of a commit or a change of protection, which leave the
/// pages what they were.
#[test]
fn memory_replaced_mappings_are_reported() {
    use std::sync::Mutex;
    static HEARD: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    fn listener(at: usize, len: usize) {
        HEARD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, len));
    }
    setup();
    // (One listener per process: other tests' mappings are heard too, so
    // only what covers this test's own range is looked at.)
    assert!(on_mapping_replaced(listener));
    assert!(
        !on_mapping_replaced(listener),
        "a second registration is refused"
    );
    let base = unsafe { VirtualAlloc(0, MIB, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(base != 0);
    let heard = |at: usize, len: usize| {
        HEARD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, l)| a <= at && a + l >= at + len && a >= base && a + l <= base + MIB)
            .count()
    };
    assert_eq!(
        unsafe { VirtualAlloc(base + 0x10000, 0x3000, MEM_COMMIT, PAGE_READWRITE) },
        base + 0x10000
    );
    let mut old = 0;
    assert_ne!(
        unsafe { VirtualProtect(base + 0x10000, 0x1000, PAGE_READONLY, &mut old) },
        0
    );
    assert_eq!(
        heard(base + 0x10000, 0x1000),
        0,
        "committing and protecting replace nothing"
    );
    assert_ne!(
        unsafe { VirtualFree(base + 0x11000, 0x1000, MEM_DECOMMIT) },
        0
    );
    assert_eq!(
        (heard(base + 0x11000, 0x1000), heard(base + 0x10000, 0x1000)),
        (1, 0),
        "the decommitted page, and it alone"
    );
    // What is managed here is what such reports cover.
    assert!(
        manages(base, MIB)
            && manages(base + 0x1234, 0x100)
            && !manages(base, MIB + GRANULARITY * 4096)
    );
    let mine = [0u8; 64];
    assert!(
        !manages(mine.as_ptr() as usize, 64),
        "the host's own memory is not"
    );
    assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    assert_eq!(heard(base, MIB), 1, "the released allocation, whole");
    assert!(!manages(base, 0x1000));
}
