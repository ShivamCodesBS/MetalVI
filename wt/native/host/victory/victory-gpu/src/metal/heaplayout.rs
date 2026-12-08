//! Where the title's view heap changes without the host being told.
//!
//! Decoded from the title's code (`analysis/decoded/replay.md`, part A.1;
//! functions by address there). The title reserves one stretch of memory
//! and places its one view heap at its start (0x141E86440, 0x145CABB00).
//! The heap is two parts:
//!
//! - **persistent** slots first (a pool of single slots with a free list,
//!   0x1455AC240 / 0x144FB0580, and tables that live as long as their
//!   object): a record gets there through a device method (a view created,
//!   `CopyDescriptorsSimple`), which the host sees
//!   (`descriptor::record`, `copy_simple` -> `heaps::written`), because the
//!   host's device says "out of line" (`device.rs` `out_of_line`) and the
//!   console header's only inline descriptor writers honour that. The one
//!   write the host does not see there is the free list's link, which
//!   overwrites the first dword of a slot given back;
//! - **transient** chunks after them (32 of 256 KiB unless the title's
//!   settings say otherwise): handed to recording threads, filled from the
//!   front with the tables of single draws and dispatches *and* with their
//!   constants, by the title's own 32-byte copies of persistent records
//!   (0x144D9EFD0), which the host never sees, and used again some frames
//!   later.
//!
//! A program that picks from the heap by an index reads persistent slots:
//! the title makes such an index from a resource's own persistent record
//! (`(record - heap start) >> 5`, the same expression at 312 sites).
//!
//! So only the transient part has to be looked at to find what changed
//! (`heaps.rs` `XH_GPU_HEAP_REGIONS`).

/// The title's globals, as offsets from its image's base (preferred base
/// 0x140000000: 0x1475DF188 and so on in the decoded description): the
/// start of the reservation, the bytes of the persistent parts before the
/// chunks, the number of chunks and the bytes of one (set by 0x141E86440
/// and 0x145C5FF00 before the heap is made). The image is NOT always at
/// its preferred base on this host (run wp3: the reader, then using the
/// preferred addresses as they stand, read code bytes): the loader's base
/// for the main module is taken at each read.
const PREFERRED_BASE: usize = 0x1_4000_0000;
const RESERVATION: usize = 0x1475DF188 - PREFERRED_BASE;
const PERSISTENT_BYTES: usize = 0x1475DF190 - PREFERRED_BASE;
const CHUNKS: usize = 0x1475DF158 - PREFERRED_BASE;
const CHUNK_BYTES: usize = 0x1475DF160 - PREFERRED_BASE;

/// Where the four words are in an image of `size` bytes loaded at `base`;
/// `None` if the image is too small to hold them (not this title).
pub(crate) fn addresses(base: usize, size: usize) -> Option<[usize; 4]> {
    let at = [RESERVATION, PERSISTENT_BYTES, CHUNKS, CHUNK_BYTES];
    at.iter()
        .all(|rva| rva + 8 <= size)
        .then(|| at.map(|rva| base + rva))
}

/// [`addresses`] in the title's image as the loader placed it.
fn loaded() -> Option<[usize; 4]> {
    let image = xenora_host::module::main_module()?;
    addresses(image.base, image.size)
}

/// Bytes of a view heap's slot.
const SLOT: u64 = 32;

/// The first transient slot of the heap of `count` slots at `start`, from
/// the title's four words; `None` unless they describe exactly that heap
/// (another title, another build, words not set yet): the caller then
/// looks at every slot, as before.
pub(crate) fn split(
    reservation: u64,
    persistent: u64,
    chunks: u64,
    chunk: u64,
    start: u64,
    count: u32,
) -> Option<u32> {
    let transient = chunks.checked_mul(chunk)?;
    if reservation != start
        || persistent == 0
        || transient == 0
        || !persistent.is_multiple_of(SLOT)
        || !transient.is_multiple_of(SLOT)
    {
        return None;
    }
    (persistent.checked_add(transient)? == u64::from(count) * SLOT)
        .then_some((persistent / SLOT) as u32)
}

/// The four words as they are now (reservation, persistent bytes, chunks,
/// bytes of a chunk), each `None` where the kernel would not read it.
///
/// Read through the kernel, not through the memory service's table of
/// allocations: that table learns of a loaded image only when a lookup
/// misses or a reservation names an address (`vm.rs` `sync_modules`), and
/// until then says "not readable" of the title's own data section. Run wp1
/// refused the split for that reason: the title's code shows the words set
/// before the heap is made and cleared only on the failure and teardown
/// paths (0x145C5FF00, 0x142481C30, 0x14248B570), and the heap of that run
/// had the slot count they give.
pub(crate) fn words_at(at: [usize; 4]) -> [Option<u64>; 4] {
    at.map(|at| {
        let mut word = [0u8; 8];
        crate::null::read_into(at as *const u8, &mut word).then(|| u64::from_le_bytes(word))
    })
}

/// What [`first_transient`] found when it refused: the words, for the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Refused(pub(crate) [Option<u64>; 4]);

/// The title's words as they are now, for the log.
pub(crate) fn words() -> [Option<u64>; 4] {
    loaded().map_or([None; 4], words_at)
}

/// [`split`] of the title's words as they are now.
pub(crate) fn first_transient(start: u64, count: u32) -> Result<u32, Refused> {
    first_transient_from(words(), start, count)
}

fn first_transient_from(words: [Option<u64>; 4], start: u64, count: u32) -> Result<u32, Refused> {
    let [
        Some(reservation),
        Some(persistent),
        Some(chunks),
        Some(chunk),
    ] = words
    else {
        return Err(Refused(words));
    };
    split(reservation, persistent, chunks, chunk, start, count).ok_or(Refused(words))
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn the_split_is_taken_only_for_the_heap_the_titles_words_describe() {
        // The heap of the logs: 1,245,184 slots, of which 32 chunks of
        // 256 KiB are transient.
        let (start, count) = (0x80_0000_0000u64, 1_245_184u32);
        let persistent = (u64::from(count) - 262_144) * 32;
        assert_eq!(
            split(start, persistent, 32, 0x40000, start, count),
            Some(983_040)
        );
        // Another heap (the sampler heap, a heap of another size), words
        // not set, sizes that are no whole slots: no split.
        assert_eq!(
            split(start, persistent, 32, 0x40000, start + 32, count),
            None
        );
        assert_eq!(
            split(start, persistent, 32, 0x40000, start, count - 1),
            None
        );
        assert_eq!(split(start, persistent, 0, 0x40000, start, count), None);
        assert_eq!(split(start, 0, 32, 0x40000, start, 262_144), None);
        assert_eq!(
            split(start, persistent + 8, 32, 0x40000, start, count),
            None
        );
        assert_eq!(split(start, persistent, u64::MAX, 2, start, count), None);
    }

    /// The words are found from the image's base as loaded, not from the
    /// preferred addresses (run wp3: the image was elsewhere, and code bytes
    /// were read). An image standing in for the title's, at a base of our
    /// own: the words written at their offsets are the words read.
    #[test]
    fn the_words_follow_the_image_to_wherever_it_is_loaded() {
        assert_eq!(
            super::addresses(0x1_4000_0000, 0x8000_0000),
            Some([0x1475DF188, 0x1475DF190, 0x1475DF158, 0x1475DF160]),
            "at the preferred base: the decoded addresses"
        );
        assert_eq!(
            super::addresses(0x1_43e0_4000, 0x8000_0000),
            Some([0x14B3E3188, 0x14B3E3190, 0x14B3E3158, 0x14B3E3160]),
            "moved by 0x3e04000, as in an earlier run's log"
        );
        assert_eq!(
            super::addresses(0x1_4000_0000, 0x1000),
            None,
            "an image too small to be the title's"
        );
        // A stand-in image: only the page of the words needs to exist.
        let (start, count) = (0x71_f981_0000u64, 1_245_184u32);
        let image = vec![0u64; 64];
        let low = super::CHUNKS;
        let base = image.as_ptr() as usize - low;
        let at = super::addresses(base, low + 512).expect("the words lie in it");
        let put = |address: usize, value: u64| unsafe { (address as *mut u64).write(value) };
        put(at[0], start);
        put(at[1], 360_448 * 32);
        put(at[2], 108);
        put(at[3], 0x40000);
        let read = super::words_at(at);
        assert_eq!(
            super::first_transient_from(read, start, count),
            Ok(360_448),
            "wp2's split: 884,736 transient slots"
        );
        drop(image);
    }

    /// The words are read where they are, whatever the memory service
    /// knows of that memory (run wp1: it did not know the title's image,
    /// and the split was refused though the words were there). Here: words
    /// in this test's own memory, which the service does not manage, with
    /// the values of that run's heap (start and slot count from its log;
    /// 32 chunks of 256 KiB, the title's defaults).
    #[test]
    fn the_words_are_read_from_memory_the_memory_service_does_not_know() {
        let (start, count) = (0x72_024a_0000u64, 1_245_184u32);
        let words: [u64; 4] = [start, (u64::from(count) - 262_144) * 32, 32, 0x40000];
        let at = std::array::from_fn(|i| &words[i] as *const u64 as usize);
        assert!(
            !xenora_host::services::memory::vm::readable(at[0], 8),
            "the service does not manage this memory: the reader before this refused here"
        );
        let read = super::words_at(at);
        assert_eq!(read, words.map(Some));
        assert_eq!(super::first_transient_from(read, start, count), Ok(983_040));
        // Words that are there and do not fit are handed back for the log;
        // so are words that cannot be read.
        assert_eq!(
            super::first_transient_from(read, start + 0x10000, count),
            Err(super::Refused(read))
        );
        let gone = super::words_at([8, at[1], at[2], at[3]]);
        assert_eq!(gone[0], None);
        assert_eq!(
            super::first_transient_from(gone, start, count),
            Err(super::Refused(gone))
        );
    }
}
