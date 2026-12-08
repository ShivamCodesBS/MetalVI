//! The memory census and the zero-page cut, on the arm64 host (an integration
//! test: the library's own unit tests hold x86-64-only code).

use xenora_host::services::memory::{census, phys, vm};

const P64: usize = phys::PAGE64K;

fn mapped_twice(n: usize) -> (Vec<usize>, usize, usize) {
    let pages = phys::allocate(n).expect("pages");
    let pool = phys::resolve(pages[0]).expect("pool address");
    let opts = vm::ReserveOpts::default();
    let a = vm::reserve(None, n * P64, vm::PAGE_READWRITE, &opts).expect("reserve");
    let b = vm::reserve(None, n * P64, vm::PAGE_READWRITE, &opts).expect("reserve");
    vm::map_physical(a, n * P64, Some(pool)).expect("map a");
    vm::map_physical(b, n * P64, Some(pool)).expect("map b");
    (pages, a, b)
}

// (One test, run in order: the census walks the whole process, and the zero pass
// changes mappings meanwhile if both run at once.)
#[test]
fn census_then_zero_pages() {
    census_sees_pool_pages_once_and_their_aliases();
    zero_physical_pages_under_ranges_are_given_back_and_stay_aliased();
    // The pages given back are the pool's again: nothing detached.
    assert_eq!(census::take().detached.charged(), 0);
}

fn zero_physical_pages_under_ranges_are_given_back_and_stay_aliased() {
    let (_pages, a, b) = mapped_twice(3);
    unsafe {
        // Page 0: touched, zeros. Page 1: data. Page 2: never touched.
        std::ptr::write_bytes(a as *mut u8, 0, P64);
        ((a + P64) as *mut u8).add(100).write(5);
    }
    let r = vm::drop_zero_pages(&[(a, a + 3 * P64)]);
    assert_eq!((r.looked, r.untouched, r.data, r.dropped), (3, 1, 1, 1));
    unsafe {
        assert_eq!(((b + P64) as *const u8).add(100).read(), 5);
        assert_eq!((a as *const u8).read(), 0);
        // Both views show the same fresh page again.
        (a as *mut u8).add(8).write(3);
        assert_eq!((b as *const u8).add(8).read(), 3);
    }
    let r = vm::drop_zero_pages(&[(a, a + 3 * P64)]);
    assert_eq!(r.dropped, 0);
}

fn census_sees_pool_pages_once_and_their_aliases() {
    let (_pages, a, _b) = mapped_twice(16);
    unsafe { std::ptr::write_bytes(a as *mut u8, 0x5a, 16 * P64) };
    let c = census::take();
    assert!(c.pool.charged() >= (16 * P64) as u64, "pool {}", c.pool);
    assert!(c.shown >= (32 * P64) as u64, "shown {}", c.shown);
    assert_eq!(c.detached.charged(), 0);
}

#[test]
fn mincore_tells_touched_from_untouched() {
    let len = 64 * 16384;
    let at = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as usize;
    unsafe { std::ptr::write_bytes(at as *mut u8, 1, len / 2) };
    let mut ranges = vec![(at, at + len), (at + 16384, at + 3 * 16384)];
    let (span, res, paged, unmapped) = census::under(&mut ranges, 16384);
    assert_eq!((span, unmapped), (len as u64, 0));
    assert!(res + paged >= (len / 2) as u64 && res + paged < len as u64);
}

#[test]
fn malloc_sites_sample_a_large_block_and_forget_it() {
    // SAFETY: setting an environment variable before the hook reads it, in this test process.
    unsafe { std::env::set_var("XH_MEM_SITES", "1") };
    xenora_host::services::memory::sites::start();
    let v: Vec<u8> = Vec::with_capacity(8 << 20);
    let s = xenora_host::services::memory::sites::summary();
    assert!(s.contains("malloc sites"), "{s}");
    let live = |s: &str| {
        s.split(" MB live")
            .next()
            .and_then(|h| h.rsplit(' ').next())
            .and_then(|n| n.parse::<i64>().ok())
            .unwrap_or(-1)
    };
    let with = live(&s);
    assert!(with >= 8, "{s}");
    drop(v);
    let without = live(&xenora_host::services::memory::sites::summary());
    assert!(without <= with - 8, "{with} then {without}");
}

#[test]
fn spill_keeps_bytes_in_a_file_mapping() {
    // SAFETY: set before the switch is read, in this test process.
    unsafe { std::env::set_var("XH_MEM_SPILL", "1") };
    let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
    let kept = xenora_host::services::memory::spill::keep(&data).expect("kept");
    assert_eq!(kept, &data[..]);
    let other = xenora_host::services::memory::spill::keep(b"second").expect("kept");
    assert_eq!(other, b"second");
    assert_eq!(kept, &data[..]);
}
