//! The console's "physical pages" (64 KiB frames a title maps into its own
//! reservations, at several addresses if it likes), on macOS.
//!
//! One large anonymous region, the *pool*, stands for physical memory: page
//! number N is the 64 KiB slice at index `(N - PFN_BASE) / FRAMES`. Mapping a
//! page = `mach_vm_remap(copy = FALSE)` of its slice over the target range,
//! which shares the underlying VM object, so every mapping of a page aliases
//! every other (and the pool's own view). Untouched pages cost nothing.
//!
//! Freeing a page replaces its pool slice with fresh anonymous memory: the
//! pool drops its reference, mappings still showing the old page keep its
//! contents until they are unmapped (as on the reference implementation), the
//! memory is returned once the last mapping goes, and the page number reads
//! zero when it is handed out again. (Verified under Rosetta: aliasing works at
//! 4 KiB offsets and granularity; neither madvise nor msync can discard pages of
//! a shared object on macOS, and a POSIX shm object can be sized only once,
//! which is why the pool is anonymous memory plus remap instead of shm_open.)

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

pub const PAGE64K: usize = 0x1_0000;
/// 64 GiB of address space for "physical" memory (sparse; the console has 16 GiB in all).
pub const POOL_PAGES: usize = 1 << 20;
/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of 16; titles
/// keep them packed as 21-bit `number >> 4` (see the reference xmem.rs).
const FRAMES: usize = PAGE64K >> 12;
/// Page numbers are opaque to titles; small values stay unused (0 means "none").
const PFN_BASE: usize = 0x10_0000;

struct Pool {
    base: usize,
    /// Free runs of page indices: start -> length, coalesced.
    free: BTreeMap<usize, usize>,
    nfree: usize,
    used: Vec<u64>,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn pool() -> MutexGuard<'static, Option<Pool>> {
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        let len = POOL_PAGES * PAGE64K;
        // Keep it out of the low 40 bits the console's title memory uses.
        let p = unsafe {
            libc::mmap(
                (1usize << 44) as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            eprintln!("[xhost] memory: cannot reserve the physical page pool ({len:#x} bytes)");
            return g;
        }
        let mut free = BTreeMap::new();
        free.insert(0, POOL_PAGES);
        *g = Some(Pool {
            base: p as usize,
            free,
            nfree: POOL_PAGES,
            used: vec![0; POOL_PAGES / 64],
        });
    }
    g
}

fn number_of(index: usize) -> usize {
    PFN_BASE + index * FRAMES
}

fn index_of(number: usize) -> Option<usize> {
    let off = number.checked_sub(PFN_BASE)?;
    (off % FRAMES == 0 && off / FRAMES < POOL_PAGES).then_some(off / FRAMES)
}

impl Pool {
    fn is_used(&self, i: usize) -> bool {
        self.used[i / 64] >> (i % 64) & 1 != 0
    }

    fn set_used(&mut self, i: usize, on: bool) {
        if on {
            self.used[i / 64] |= 1 << (i % 64);
        } else {
            self.used[i / 64] &= !(1 << (i % 64));
        }
    }

    fn take(&mut self, start: usize, n: usize) {
        let len = self.free.remove(&start).expect("free run");
        debug_assert!(n <= len);
        if n < len {
            self.free.insert(start + n, len - n);
        }
        self.nfree -= n;
        for i in start..start + n {
            self.set_used(i, true);
        }
    }

    fn give_back(&mut self, start: usize, n: usize) {
        let (mut s, mut len) = (start, n);
        if let Some((&ps, &pl)) = self.free.range(..start).next_back()
            && ps + pl == start
        {
            self.free.remove(&ps);
            s = ps;
            len += pl;
        }
        if let Some(&nl) = self.free.get(&(start + n)) {
            self.free.remove(&(start + n));
            len += nl;
        }
        self.free.insert(s, len);
        self.nfree += n;
    }
}

/// Allocate `n` pages (all or nothing), preferring one contiguous run.
pub fn allocate(n: usize) -> Option<Vec<usize>> {
    let mut g = pool();
    let p = g.as_mut()?;
    if n == 0 || n > p.nfree {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    if let Some((&s, _)) = p.free.iter().find(|&(_, &l)| l >= n) {
        p.take(s, n);
        out.extend((s..s + n).map(number_of));
        return Some(out);
    }
    while out.len() < n {
        let (&s, &l) = p.free.iter().next()?;
        let k = l.min(n - out.len());
        p.take(s, k);
        out.extend((s..s + k).map(number_of));
    }
    Some(out)
}

/// Free pages. Returns how many of `numbers` were not allocated pages.
pub fn free(numbers: &[usize]) -> usize {
    let mut g = pool();
    let Some(p) = g.as_mut() else {
        return numbers.len();
    };
    let mut unknown = 0;
    let mut idx: Vec<usize> = Vec::with_capacity(numbers.len());
    for &n in numbers {
        match index_of(n) {
            Some(i) if p.is_used(i) => {
                p.set_used(i, false);
                idx.push(i);
            }
            _ => unknown += 1,
        }
    }
    idx.sort_unstable();
    let mut k = 0;
    while k < idx.len() {
        let s = idx[k];
        let mut e = s + 1;
        while k + (e - s) < idx.len() && idx[k + (e - s)] == e {
            e += 1;
        }
        // Detach the old contents: mappings keep them, the pool slice reads zero again.
        let at = p.base + s * PAGE64K;
        let r = unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                (e - s) * PAGE64K,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if r as usize != at {
            eprintln!("[xhost] memory: could not discard freed physical pages at {at:#x}");
        }
        p.give_back(s, e - s);
        k += e - s;
    }
    unknown
}

/// Host address of an allocated page's slice in the pool.
pub fn resolve(number: usize) -> Option<usize> {
    let g = pool();
    let p = g.as_ref()?;
    let i = index_of(number)?;
    p.is_used(i).then_some(p.base + i * PAGE64K)
}

/// For the memory census: where the pool is (base, length), if it was made.
pub fn pool_range() -> Option<(usize, usize)> {
    pool().as_ref().map(|p| (p.base, POOL_PAGES * PAGE64K))
}

/// For the owner census (`owners.rs`): the pool's allocated pages as runs of
/// (pool address, bytes), in address order.
pub fn allocated_runs() -> Vec<(usize, usize)> {
    let g = pool();
    let Some(p) = g.as_ref() else {
        return Vec::new();
    };
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    // (The free runs are the gaps between the allocated ones.)
    for (&s, &l) in &p.free {
        if s > at {
            out.push((p.base + at * PAGE64K, (s - at) * PAGE64K));
        }
        at = s + l;
    }
    if at < POOL_PAGES {
        out.push((p.base + at * PAGE64K, (POOL_PAGES - at) * PAGE64K));
    }
    out
}

/// Pages currently allocated.
pub fn allocated() -> usize {
    pool().as_ref().map_or(0, |p| POOL_PAGES - p.nfree)
}

/// Show at `[to, to+len)` the pages `[from, from+len)` shows, at 64 KiB granularity
/// (see [`super::vm::alias_pages`]); `from == 0` unmaps `to`. Rust-callable form of
/// what a title does with `XMemMapPhysicalPages` plus a GPU page-mapping copy.
pub fn alias(to: usize, from: usize, len: usize) -> super::vm::Result<()> {
    super::vm::alias_pages(to, from, len)
}
