//! The census's counting allocator, installed as this test's global allocator.

use xenora_host::services::memory::{census::Counting, footprint};

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn zeroed_blocks_are_not_touched_and_blocks_keep_their_contents() {
    let before = footprint();
    let big = vec![0u8; 256 << 20];
    let grown = footprint().saturating_sub(before);
    assert!(
        grown < 16 << 20,
        "a zeroed 256 MB block took {} MB",
        grown >> 20
    );
    assert!(big.iter().step_by(4096).all(|&b| b == 0));
    let mut v: Vec<u64> = (0..1000).collect();
    v.reserve(1 << 20);
    assert_eq!(v[999], 999);
    let aligned = std::alloc::Layout::from_size_align(100, 4096).unwrap();
    // SAFETY: a layout of non-zero size, freed with the same layout.
    unsafe {
        let p = std::alloc::alloc_zeroed(aligned);
        assert_eq!(p as usize % 4096, 0);
        assert_eq!(*p.add(99), 0);
        std::alloc::dealloc(p, aligned);
    }
}
