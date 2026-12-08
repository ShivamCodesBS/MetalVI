//! `XH_MEM_CENSUS=1`: where the process's footprint is, a line with every
//! `[xhost] stats at` line (`XH_STATS=<seconds>`), from the stats thread.
//!
//! Asked of the kernel from inside the process, nothing attaches to it: one
//! walk of this task's own map (`mach_vm_region_recurse`, the submap-info
//! flavour: resident and compressed-or-swapped pages and the VM object of
//! every entry), told apart by owner with what the memory manager knows
//! (`vm::census_ranges`: the title's committed segments, their xmem flags,
//! which show physical pages) and where the physical page pool is
//! (`phys::pool_range`); malloc's own statistics; the graphics ledger of
//! `TASK_VM_INFO`; and the GPU backend's live textures by role (`GPU`, set
//! by the binary).
//!
//! Owners:
//! * `pool`: the title's physical pages, as the pool's own view of them (each
//!   page once, whatever the title maps where).
//! * `shown`: bytes of title addresses that show pool pages (aliases: no
//!   memory of their own, not added).
//! * `detached`: title addresses that the manager says show physical pages,
//!   but whose pages are no longer the pool's (freed and handed out again:
//!   `phys::free` gives the pool fresh memory and the old pages live on in
//!   these mappings). Each VM object range counted once.
//! * `title private`: the title's other committed memory, by xmem flags
//!   (`virtual`: Win32 VirtualAlloc, no xmem flags; `image`: its executables).
//! * `malloc`: every malloc zone (the host's Rust heap and the title's
//!   XMemAlloc and Heap* blocks, of which `xmem heap` is XMemAlloc's).
//! * `stacks`, `untagged` (anonymous memory outside the title's ranges with no
//!   VM tag: FEXCore's code buffers and caches, other mmaps), other tags by
//!   number (21 IOKit, 79-ish graphics drivers' mappings), and `files`
//!   (file-backed, resident: not in the footprint unless written).
//!
//! The footprint is what the kernel charges: resident plus compressed (or
//! swapped) anonymous pages of the walk, plus graphics memory not mapped into
//! the process (the ledger), plus what is held but mapped nowhere (pages kept
//! only by a Metal no-copy buffer after their mapping was replaced): `rest`.
//!
//! Cost: one kernel call per map entry, a few microseconds each, on the stats
//! thread; the line says how many entries and how long. If one walk takes
//! more than half a second, the census runs on every sixth stats line only.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::{phys, vm, xmem};

/// The GPU backend's part of the line (`victory_gpu::metal::memory_census`),
/// set by the binary.
pub static GPU: OnceLock<fn() -> String> = OnceLock::new();

/// The title memory under the backend's live host textures by role
/// (`victory_gpu::metal::memory_census_ranges`), set by the binary.
pub static GPU_RANGES: OnceLock<fn() -> Vec<(u8, usize, usize)>> = OnceLock::new();

/// Whether the census was asked for (`XH_MEM_CENSUS=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_CENSUS").is_ok_and(|v| v.trim() == "1"))
}

/// `vm_region_submap_info_64` (`<mach/vm_region.h>`, 4-byte packed).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
struct Submap {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    offset: u64,
    user_tag: u32,
    pages_resident: u32,
    pages_shared_now_private: u32,
    pages_swapped_out: u32,
    pages_dirtied: u32,
    ref_count: u32,
    shadow_depth: u16,
    external_pager: u8,
    share_mode: u8,
    is_submap: i32,
    behavior: i32,
    object_id: u32,
    user_wired_count: u16,
    pages_reusable: u32,
    object_id_full: u64,
}

const _: () = assert!(size_of::<Submap>() == 76);
/// `VM_REGION_SUBMAP_INFO_V2_COUNT_64`.
const SUBMAP_COUNT: u32 = 19;

unsafe extern "C" {
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
}

#[repr(C)]
#[derive(Default)]
struct MallocStats {
    blocks_in_use: u32,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
}

unsafe extern "C" {
    fn malloc_zone_statistics(zone: *mut std::ffi::c_void, stats: *mut MallocStats);
}

/// Mapped, resident and compressed-or-swapped bytes of a set of entries.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally {
    pub mapped: u64,
    pub resident: u64,
    pub compressed: u64,
}

impl Tally {
    fn add(&mut self, size: u64, resident: u64, compressed: u64) {
        self.mapped += size;
        self.resident += resident;
        self.compressed += compressed;
    }

    /// What it costs in the footprint (anonymous memory: resident + compressed).
    pub fn charged(&self) -> u64 {
        self.resident + self.compressed
    }
}

impl std::fmt::Display for Tally {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} MB (res {} cmp {} of {} mapped)",
            self.charged() >> 20,
            self.resident >> 20,
            self.compressed >> 20,
            self.mapped >> 20
        )
    }
}

/// One entry of the map, as the census needs it.
#[derive(Clone, Copy)]
pub struct Region {
    pub addr: u64,
    pub size: u64,
    pub resident: u64,
    pub compressed: u64,
    pub tag: u32,
    pub file: bool,
    pub object: u64,
    pub offset: u64,
}

/// VM tags of graphics memory mapped into the process (`VM_MEMORY_IOSURFACE`,
/// `VM_MEMORY_IOACCELERATOR`: Metal's shared-storage textures and buffers):
/// already in the graphics ledger, so shown apart and not added (run te1:
/// adding them made `rest` negative).
const GRAPHICS_TAGS: [u32; 2] = [88, 100];

/// Walk `[from, to)` of this task's map, calling `f` for every entry that is
/// not a submap. Returns the number of entries.
fn walk(from: u64, to: u64, page: u64, mut f: impl FnMut(&Region)) -> u64 {
    let task = vm::task_self();
    let (mut addr, mut depth, mut n) = (from, 0u32, 0u64);
    while addr < to {
        let (mut size, mut count) = (0u64, SUBMAP_COUNT);
        let mut info = Submap::default();
        // SAFETY: `info` holds `count` 32-bit words of the flavour asked for.
        let kr = unsafe {
            mach_vm_region_recurse(
                task,
                &mut addr,
                &mut size,
                &mut depth,
                (&raw mut info).cast(),
                &mut count,
            )
        };
        if kr != 0 || addr >= to {
            break;
        }
        if info.is_submap != 0 {
            depth += 1;
            continue;
        }
        // (Reusable pages, ones malloc gave back with MADV_FREE_REUSABLE, are
        // resident but not charged.)
        let (resident, swapped) = (
            info.pages_resident.saturating_sub(info.pages_reusable),
            info.pages_swapped_out,
        );
        f(&Region {
            addr,
            size,
            resident: u64::from(resident) * page,
            compressed: u64::from(swapped) * page,
            tag: info.user_tag,
            file: info.external_pager != 0,
            object: info.object_id_full,
            offset: info.offset,
        });
        n += 1;
        addr = addr.saturating_add(size.max(page));
    }
    n
}

/// The title's committed segments (see `vm::census_ranges`).
type Segs = [(usize, usize, u64, bool, bool)];

fn segment_of(segs: &Segs, addr: u64) -> Option<&(usize, usize, u64, bool, bool)> {
    let i = segs
        .partition_point(|s| s.0 as u64 <= addr)
        .checked_sub(1)?;
    let s = &segs[i];
    (addr < s.1 as u64).then_some(s)
}

/// What one census finds.
#[derive(Default)]
pub struct Census {
    pub pool: Tally,
    pub shown: u64,
    pub detached: Tally,
    /// Title private memory by label ("xmem 0x..", "virtual", "image").
    pub title: BTreeMap<String, Tally>,
    pub malloc: Tally,
    pub stacks: Tally,
    pub untagged: Tally,
    pub tags: BTreeMap<u32, Tally>,
    pub graphics_mapped: Tally,
    pub files: Tally,
    pub regions: u64,
}

impl Census {
    /// Anonymous memory the walk found, each page once.
    pub fn charged(&self) -> u64 {
        self.pool.charged()
            + self.detached.charged()
            + self.title.values().map(Tally::charged).sum::<u64>()
            + self.malloc.charged()
            + self.stacks.charged()
            + self.untagged.charged()
            + self.tags.values().map(Tally::charged).sum::<u64>()
    }

    /// Sort one region into its owner. `pool` is the pool's range, `pool_objects`
    /// the VM objects its own view holds (filled by the first pass).
    pub fn sort(
        &mut self,
        r: &Region,
        segs: &Segs,
        pool: (u64, u64),
        pool_objects: &HashSet<u64>,
        seen: &mut HashSet<(u64, u64)>,
    ) {
        if r.addr >= pool.0 && r.addr < pool.1 {
            self.pool.add(r.size, r.resident, r.compressed);
            return;
        }
        if r.file {
            self.files.add(r.size, r.resident, 0);
            return;
        }
        if let Some(&(_, _, xflags, image, physical)) = segment_of(segs, r.addr) {
            if physical || pool_objects.contains(&r.object) {
                if pool_objects.contains(&r.object) {
                    self.shown += r.size;
                } else if seen.insert((r.object, r.offset)) {
                    self.detached.add(r.size, r.resident, r.compressed);
                }
                return;
            }
            let label = if image {
                "image".to_string()
            } else if xflags == 0 {
                "virtual".to_string()
            } else {
                format!("xmem {xflags:#x}")
            };
            self.title
                .entry(label)
                .or_default()
                .add(r.size, r.resident, r.compressed);
            return;
        }
        match r.tag {
            1..=9 | 11..=13 => self.malloc.add(r.size, r.resident, r.compressed),
            30 => self.stacks.add(r.size, r.resident, r.compressed),
            0 => self.untagged.add(r.size, r.resident, r.compressed),
            t if GRAPHICS_TAGS.contains(&t) => {
                self.graphics_mapped.add(r.size, r.resident, r.compressed)
            }
            t => self
                .tags
                .entry(t)
                .or_default()
                .add(r.size, r.resident, r.compressed),
        }
    }
}

/// How much of `ranges` (merged, each byte once) is resident, compressed or
/// swapped out, and never touched (or discarded), by `mincore` (no faults).
/// Returns (span, resident, paged out, unmapped) in bytes.
pub fn under(ranges: &mut Vec<(usize, usize)>, page: usize) -> (u64, u64, u64, u64) {
    const INCORE: u8 = 0x1;
    const PAGED_OUT: u8 = 0x20;
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(s, e) in ranges.iter() {
        let (s, e) = (s & !(page - 1), (e + page - 1) & !(page - 1));
        match merged.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ if e > s => merged.push((s, e)),
            _ => {}
        }
    }
    let (mut span, mut res, mut out, mut unmapped) = (0u64, 0u64, 0u64, 0u64);
    let mut vec = Vec::new();
    for (s, e) in merged {
        let mut at = s;
        while at < e {
            let len = (e - at).min(64 << 20);
            vec.clear();
            vec.resize(len / page, 0u8);
            // SAFETY: `vec` has a byte for each page of the range.
            if unsafe { libc::mincore(at as *const libc::c_void, len, vec.as_mut_ptr().cast()) }
                == 0
            {
                res += vec.iter().filter(|&&v| v & INCORE != 0).count() as u64 * page as u64;
                out += vec
                    .iter()
                    .filter(|&&v| v & INCORE == 0 && v & PAGED_OUT != 0)
                    .count() as u64
                    * page as u64;
            } else {
                unmapped += len as u64;
            }
            span += len as u64;
            at += len;
        }
    }
    (span, res, out, unmapped)
}

/// The machine's compressor: pages stored in it and pages it occupies (16 KiB
/// kernel pages), from `HOST_VM_INFO64`.
fn compressor() -> (u64, u64) {
    // SAFETY: an out-parameter call with a correctly sized buffer.
    unsafe {
        let mut vm: libc::vm_statistics64 = std::mem::zeroed();
        let mut n = (size_of::<libc::vm_statistics64>() / size_of::<libc::integer_t>())
            as libc::mach_msg_type_number_t;
        #[allow(deprecated)]
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&raw mut vm).cast(),
            &mut n,
        );
        (
            vm.total_uncompressed_pages_in_compressor * 16384,
            u64::from(vm.compressor_page_count) * 16384,
        )
    }
}

fn page_size() -> u64 {
    // SAFETY: no arguments beyond the name.
    (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as u64
}

/// Take the census of this process now.
pub fn take() -> Census {
    let page = page_size();
    let segs = vm::census_ranges();
    let pool = phys::pool_range().map_or((0, 0), |(b, l)| (b as u64, (b + l) as u64));
    let mut census = Census::default();
    // First the pool, to know its VM objects; then everything below and above it.
    let mut pool_objects = HashSet::new();
    let mut pool_tally = Tally::default();
    let mut regions = 0;
    if pool.1 > pool.0 {
        regions += walk(pool.0, pool.1, page, |r| {
            pool_objects.insert(r.object);
            pool_tally.add(r.size, r.resident, r.compressed);
        });
    }
    let mut seen = HashSet::new();
    let (below, above) = if pool.1 > pool.0 {
        (pool.0, pool.1)
    } else {
        (u64::MAX, u64::MAX)
    };
    regions += walk(0, below, page, |r| {
        census.sort(r, &segs, pool, &pool_objects, &mut seen)
    });
    regions += walk(above, u64::MAX, page, |r| {
        census.sort(r, &segs, pool, &pool_objects, &mut seen)
    });
    census.pool = pool_tally;
    census.regions = regions;
    census
}

/// The footprint, and the graphics ledger (`TASK_VM_INFO`), in bytes.
fn footprint_and_graphics() -> (u64, u64) {
    unsafe extern "C" {
        fn task_info(task: u32, flavor: u32, info: *mut u64, count: *mut u32) -> i32;
    }
    let mut words = [0u64; 96];
    let mut count = 192u32;
    // SAFETY: the buffer holds `count` 32-bit units; the kernel fills what it has.
    if unsafe { task_info(vm::task_self(), 22, words.as_mut_ptr(), &mut count) } != 0 {
        return (0, 0);
    }
    (words[18], words[34] + words[35])
}

/// The footprint's own internal (resident anonymous) and compressed ledgers.
fn ledgers() -> (u64, u64) {
    unsafe extern "C" {
        fn task_info(task: u32, flavor: u32, info: *mut u64, count: *mut u32) -> i32;
    }
    let mut words = [0u64; 96];
    let mut count = 192u32;
    // SAFETY: as in `footprint_and_graphics`.
    if unsafe { task_info(vm::task_self(), 22, words.as_mut_ptr(), &mut count) } != 0 {
        return (0, 0);
    }
    (words[6], words[15])
}

fn mb(b: u64) -> u64 {
    b >> 20
}

static PEAK: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
static SLOW: AtomicU64 = AtomicU64::new(0);

fn all_compressed(c: &Census) -> u64 {
    c.pool.compressed
        + c.detached.compressed
        + c.title.values().map(|t| t.compressed).sum::<u64>()
        + c.malloc.compressed
        + c.stacks.compressed
        + c.untagged.compressed
        + c.tags.values().map(|t| t.compressed).sum::<u64>()
}

/// The cheap line: footprint, ledgers, malloc, the Rust heap by thread, the GPU part.
fn light(ms: u32, footprint: u64) -> String {
    let (_, graphics) = footprint_and_graphics();
    let (internal, compressed) = ledgers();
    let mut m = MallocStats::default();
    // SAFETY: as in `line`.
    unsafe { malloc_zone_statistics(std::ptr::null_mut(), &mut m) };
    let mut out = format!(
        "[xhost] census (light) at {ms} ms: footprint {} MB, internal {} compressed {} graphics {} MB; malloc in use {} MB of {} MB; {}; {}",
        mb(footprint),
        mb(internal),
        mb(compressed),
        mb(graphics),
        mb(m.size_in_use as u64),
        mb(m.size_allocated as u64),
        heap_by_thread(),
        super::zeros::summary()
    );
    let _ = write!(out, "; {}", super::spill::summary());
    let sites = super::sites::summary();
    if !sites.is_empty() {
        let _ = write!(out, "; {sites}");
    }
    if let Some(gpu) = GPU.get() {
        let _ = write!(out, "; {}", gpu());
    }
    out
}

/// The census line, or `None` when it is off or thinned out this time.
pub fn line(ms: u32) -> Option<String> {
    if !on() {
        return None;
    }
    let call = CALLS.fetch_add(1, Relaxed);
    let (now, _) = footprint_and_graphics();
    // The walk runs on every sixth line (and the first two), and whenever the
    // footprint is 256 MB above the highest seen; other lines are the cheap parts
    // only (te1: a walk took 322 ms at the peak and 945 ms at the end).
    let walk_now = call < 2
        || call % 6 == 0
        || now > PEAK.load(Relaxed) + (256 << 20)
        || SLOW.load(Relaxed) == 0 && call % 3 == 0;
    if !walk_now {
        return Some(light(ms, now));
    }
    let began = Instant::now();
    let c = take();
    let walk_ms = began.elapsed().as_millis() as u64;
    SLOW.store(u64::from(walk_ms > 200), Relaxed);
    let (footprint, graphics) = footprint_and_graphics();
    let peak = footprint > PEAK.fetch_max(footprint, Relaxed);
    let walked = c.charged();
    let rest = footprint as i64 - walked as i64 - graphics as i64;
    let mut out = format!(
        "[xhost] census at {ms} ms{}: footprint {} MB = walked {} + graphics {} + rest {} MB; title: pool {} ({} pages handed out), shown at title addresses {} MB, detached old pages {}",
        if peak { " (new peak)" } else { "" },
        mb(footprint),
        mb(walked),
        mb(graphics),
        rest >> 20,
        c.pool,
        phys::allocated(),
        mb(c.shown),
        c.detached
    );
    let mut title: Vec<_> = c.title.iter().collect();
    title.sort_by(|a, b| b.1.charged().cmp(&a.1.charged()));
    for (label, t) in title.iter().take(8) {
        let _ = write!(out, ", {label} {t}");
    }
    let mut m = MallocStats::default();
    // SAFETY: a null zone asks for all zones; the out-parameter is the struct it fills.
    unsafe { malloc_zone_statistics(std::ptr::null_mut(), &mut m) };
    let _ = write!(
        out,
        "; host: malloc {} (in use {} MB of {} MB, xmem heap {} MB), stacks {}, untagged {}",
        c.malloc,
        mb(m.size_in_use as u64),
        mb(m.size_allocated as u64),
        mb(xmem::HEAP_BYTES.load(Relaxed) as u64),
        c.stacks,
        c.untagged
    );
    let mut tags: Vec<_> = c.tags.iter().collect();
    tags.sort_by(|a, b| b.1.charged().cmp(&a.1.charged()));
    for (tag, t) in tags.iter().take(5) {
        let _ = write!(out, ", tag {tag} {t}");
    }
    let _ = write!(
        out,
        ", files resident {} MB; graphics mapped into the process {} (in the ledger)",
        mb(c.files.resident),
        c.graphics_mapped
    );
    let (internal, compressed) = ledgers();
    let walked_res: u64 = walked - all_compressed(&c);
    let _ = write!(
        out,
        "; ledgers internal {} MB compressed {} MB against walked res {} cmp {}",
        mb(internal),
        mb(compressed),
        mb(walked_res),
        mb(all_compressed(&c))
    );
    let _ = write!(out, "; {}", heap_by_thread());
    let _ = write!(
        out,
        "; {}; {}",
        super::zeros::summary(),
        super::spill::summary()
    );
    if let Some(ranges) = GPU_RANGES.get() {
        let mut by_role: [Vec<(usize, usize)>; 4] = Default::default();
        for (role, s, e) in ranges() {
            by_role[usize::from(role.min(3))].push((s, e));
        }
        let _ = write!(out, "; title memory under host textures:");
        for (name, mut list) in ["filled", "targets", "depth", "unordered"]
            .into_iter()
            .zip(by_role)
        {
            let (span, res, paged, unmapped) = under(&mut list, page_size() as usize);
            let untouched = span.saturating_sub(res + paged + unmapped);
            let _ = write!(
                out,
                " {name} {} MB (res {} cmp {} untouched {} unmapped {})",
                mb(span),
                mb(res),
                mb(paged),
                mb(untouched),
                mb(unmapped)
            );
        }
    }
    let _ = write!(out, "; {}", super::freed::summary());
    let _ = write!(out, "; {}", super::filed::summary());
    let owners = super::owners::line();
    if !owners.is_empty() {
        let _ = write!(out, "; {owners}");
    }
    let (stored, occupied) = compressor();
    let _ = write!(
        out,
        "; machine compressor holds {} MB in {} MB",
        mb(stored),
        mb(occupied)
    );
    if let Some(gpu) = GPU.get() {
        let _ = write!(out, "; {}", gpu());
    }
    let _ = write!(out, "; walk {} entries in {walk_ms} ms", c.regions);
    let sites = super::sites::summary();
    if !sites.is_empty() {
        let _ = write!(out, "; {sites}");
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_counts_written_physical_pages_once() {
        let pages = phys::allocate(64).expect("pages");
        let at = phys::resolve(pages[0]).expect("pool address");
        let len = 64 * phys::PAGE64K;
        // SAFETY: the pool slice of 64 allocated, contiguous pages.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x5a, len) };
        let c = take();
        assert!(c.pool.charged() >= len as u64, "pool {}", c.pool);
        assert!(c.regions > 0);
        assert!(c.charged() >= c.pool.charged());
        // Malloc's own zones are seen too.
        let v = vec![1u8; 8 << 20];
        let c2 = take();
        assert!(c2.malloc.charged() >= 8 << 20, "malloc {}", c2.malloc);
        drop(v);
        phys::free(&pages);
    }

    #[test]
    fn mincore_tells_touched_from_untouched_and_merges_overlaps() {
        let page = page_size() as usize;
        let len = 64 * page;
        // SAFETY: a fresh private anonymous mapping, written in its first half only.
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
        assert_ne!(at, libc::MAP_FAILED as usize);
        unsafe { std::ptr::write_bytes(at as *mut u8, 1, len / 2) };
        // Overlapping ranges count once.
        let mut ranges = vec![(at, at + len), (at + page, at + 3 * page)];
        let (span, res, paged, unmapped) = under(&mut ranges, page);
        assert_eq!(span, len as u64);
        assert_eq!(unmapped, 0);
        assert!(
            res + paged >= (len / 2) as u64 && res + paged < len as u64,
            "res {res} paged {paged}"
        );
        unsafe { libc::munmap(at as *mut libc::c_void, len) };
    }

    #[test]
    fn submap_info_layout() {
        assert_eq!(std::mem::offset_of!(Submap, offset), 12);
        assert_eq!(std::mem::offset_of!(Submap, object_id_full), 68);
    }
}

// ---------------------------------------------------------------------------------
// Who holds the Rust heap: a counting global allocator (the binary installs it).
//
// Every block carries a 16-byte prefix (or one of its alignment) with the class of
// the thread that made it; the class is the thread's name without trailing digits
// and separators ("gpu-worker-3" and "gpu-worker-7" are one), at most 31 classes
// (the rest share slot 0, "other"; nameless threads are "unnamed"). Bytes are
// counted to the making thread's class and taken back from it when freed, wherever
// that happens. Only Rust's allocations: FEXCore's C++ heap, Objective-C and Metal
// allocate with malloc directly and are malloc's in-use bytes minus these.
// shortcut: 16 bytes more per block (about 1-2% of the heap).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8};

const CLASSES: usize = 32;
static HELD: [AtomicI64; CLASSES] = [const { AtomicI64::new(0) }; CLASSES];
static NAMES: [[AtomicU8; 24]; CLASSES] = [const { [const { AtomicU8::new(0) }; 24] }; CLASSES];
static NAMING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CLASS: Cell<u8> = const { Cell::new(u8::MAX) };
}

/// This thread's class, worked out once without allocating.
fn class() -> usize {
    let c = CLASS.try_with(Cell::get).unwrap_or(0);
    if c != u8::MAX {
        return c as usize;
    }
    let mut buf = [0u8; 64];
    // SAFETY: the buffer is as long as said.
    unsafe { libc::pthread_getname_np(libc::pthread_self(), buf.as_mut_ptr().cast(), buf.len()) };
    let len = buf.iter().position(|&b| b == 0).unwrap_or(0);
    let mut key = &buf[..len];
    while let [rest @ .., last] = key
        && (last.is_ascii_digit()
            || *last == b'-'
            || *last == b'_'
            || *last == b' '
            || *last == b'#')
    {
        key = rest;
    }
    let key: &[u8] = if key.is_empty() {
        b"unnamed"
    } else {
        &key[..key.len().min(23)]
    };
    let slot = name_slot(key);
    let _ = CLASS.try_with(|c| c.set(slot as u8));
    slot
}

fn name_slot(key: &[u8]) -> usize {
    while NAMING.swap(true, Relaxed) {
        std::hint::spin_loop();
    }
    let mut found = 0;
    for (i, name) in NAMES.iter().enumerate().skip(1) {
        let first = name[0].load(Relaxed);
        if first == 0 {
            for (j, &b) in key.iter().enumerate() {
                name[j].store(b, Relaxed);
            }
            found = i;
            break;
        }
        let len = name.iter().position(|b| b.load(Relaxed) == 0).unwrap_or(24);
        if len == key.len() && name.iter().zip(key).all(|(a, &b)| a.load(Relaxed) == b) {
            found = i;
            break;
        }
    }
    NAMING.store(false, Relaxed);
    found
}

/// The counting allocator over the system's.
pub struct Counting;

fn prefix(layout: Layout) -> usize {
    layout.align().max(16)
}

// SAFETY: every block handed out is the system's block moved on by `prefix`, which
// keeps the alignment asked for; the prefix's last word holds the class.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pre = prefix(layout);
        let Ok(outer) = Layout::from_size_align(layout.size() + pre, layout.align().max(16)) else {
            return std::ptr::null_mut();
        };
        let base = unsafe { System.alloc(outer) };
        if base.is_null() {
            return base;
        }
        let c = class();
        HELD[c].fetch_add(layout.size() as i64, Relaxed);
        unsafe {
            let user = base.add(pre);
            user.sub(8).cast::<u64>().write(c as u64);
            user
        }
    }

    // (Its own, not the default alloc-then-zero: the system's zeroed allocation
    // of a large block is fresh pages that cost nothing until touched, and the
    // default wrote every byte. Run wb1: the title's audio heap, 253 MB from
    // `alloc_zeroed`, all resident or compressed.)
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pre = prefix(layout);
        let Ok(outer) = Layout::from_size_align(layout.size() + pre, layout.align().max(16)) else {
            return std::ptr::null_mut();
        };
        let base = unsafe { System.alloc_zeroed(outer) };
        if base.is_null() {
            return base;
        }
        let c = class();
        HELD[c].fetch_add(layout.size() as i64, Relaxed);
        unsafe {
            let user = base.add(pre);
            user.sub(8).cast::<u64>().write(c as u64);
            user
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let pre = prefix(layout);
        unsafe {
            let c = ptr.sub(8).cast::<u64>().read() as usize % CLASSES;
            HELD[c].fetch_sub(layout.size() as i64, Relaxed);
            System.dealloc(
                ptr.sub(pre),
                Layout::from_size_align_unchecked(layout.size() + pre, layout.align().max(16)),
            );
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let pre = prefix(layout);
        unsafe {
            let c = ptr.sub(8).cast::<u64>().read() as usize % CLASSES;
            let outer =
                Layout::from_size_align_unchecked(layout.size() + pre, layout.align().max(16));
            let base = System.realloc(ptr.sub(pre), outer, new_size + pre);
            if base.is_null() {
                return base;
            }
            HELD[c].fetch_add(new_size as i64 - layout.size() as i64, Relaxed);
            base.add(pre)
        }
    }
}

/// The Rust heap by the class of the thread that made it, largest first, in MB.
fn heap_by_thread() -> String {
    let mut rows: Vec<(i64, String)> = Vec::new();
    for (i, held) in HELD.iter().enumerate() {
        let bytes = held.load(Relaxed);
        if bytes >> 20 == 0 {
            continue;
        }
        let name: Vec<u8> = NAMES[i]
            .iter()
            .map(|b| b.load(Relaxed))
            .take_while(|&b| b != 0)
            .collect();
        let name = if i == 0 {
            "other".to_string()
        } else {
            String::from_utf8_lossy(&name).into_owned()
        };
        rows.push((bytes, name));
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let total: i64 = HELD.iter().map(|h| h.load(Relaxed)).sum();
    let mut out = format!("rust heap {} MB by thread:", total >> 20);
    for (bytes, name) in rows.iter().take(10) {
        let _ = write!(out, " {name} {}", bytes >> 20);
    }
    out
}

/// For a fatal fault's report: the map entry at or after `addr` (one kernel call): whether it
/// holds `addr`, its protection and maximum, share mode, VM object offset, tag, file-backed,
/// resident and swapped pages.
pub fn region_line(addr: usize) -> String {
    let (mut at, mut size, mut depth, mut count) = (addr as u64, 0u64, 0u32, SUBMAP_COUNT);
    let mut info = Submap::default();
    loop {
        // SAFETY: as in `walk`.
        let kr = unsafe {
            mach_vm_region_recurse(
                vm::task_self(),
                &mut at,
                &mut size,
                &mut depth,
                (&raw mut info).cast(),
                &mut count,
            )
        };
        if kr != 0 {
            return format!("no region at or after {addr:#x} (kr {kr})");
        }
        if info.is_submap != 0 {
            depth += 1;
            count = SUBMAP_COUNT;
            continue;
        }
        break;
    }
    let (prot, max, share, offset, tag, file, res, swapped) = (
        info.protection,
        info.max_protection,
        info.share_mode,
        info.offset,
        info.user_tag,
        info.external_pager,
        info.pages_resident,
        info.pages_swapped_out,
    );
    format!(
        "{} region {at:#x}..{:#x} prot {prot:#x} max {max:#x} share mode {share} offset {offset:#x} tag {tag} file {file} resident {res} swapped {swapped}",
        if at <= addr as u64 && (addr as u64) < at + size {
            "in"
        } else {
            "NOT in: the next"
        },
        at + size
    )
}
