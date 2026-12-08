//! xmem.dll: the console's memory API.
//!
//! Console semantics adapted from the GPL-3.0-or-later VIctory loader,
//! `reference/VIctory-7900XTX/crates/victory-hle/src/modules/xmem.rs`
//! (attribute layout, allocation hooks, XMemVirtualAlloc kind/flag bits and
//! address windows, physical page numbering, working-set layout, transfer
//! budget). The host side is new: it sits on this crate's VM manager (`vm.rs`)
//! and physical page pool (`phys.rs`) instead of Windows placeholders.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{phys, vm};
use crate::{cpu, module, teb};

const GIB: usize = 1 << 30;
const MIB: usize = 1 << 20;

// ---------------------------------------------------------------------------
// XMemVirtualAlloc

/// Console addition to the allocation type: 2 MiB pages (the host's MEM_LARGE_PAGES bit).
const PAGES_2M: u32 = 0x2000_0000;
/// With PAGES_2M: 64 KiB pages (the host's MEM_PHYSICAL bit).
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// Host protection bits and PAGE_GUARD; the console adds GPU access bits above.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags: memory both processors reach (all of it here, unified memory).
pub const GRAPHICS: u64 = 3;
/// XMem flag: a 32-bit address.
const ADDRESS_32BIT: u64 = 4;

/// The window XMem `flags` allow (first, exclusive end): the low 4 GiB for 32-bit
/// memory; else from 4 GiB to 2^(47 - field at bit 12), or 2^40 without one (from the
/// reference: the console keeps title memory there, and its ray-tracing structures
/// must lie below 2^40).
fn address_window(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field as u32,
        _ => return (vm::GRANULARITY, 1 << 32),
    };
    (1 << 32, 1usize << bits)
}

fn mem_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_WATCH").is_ok_and(|v| v == "1"))
}

fn xmem_virtual_alloc(
    base: usize,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> vm::Result<usize> {
    let pages64k = kind & PAGES_64K == PAGES_64K;
    let align = if kind & PAGES_64K == PAGES_2M {
        2 * MIB
    } else {
        vm::GRANULARITY
    };
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    let replace = kind & vm::MEM_REPLACE_PLACEHOLDER != 0;
    // An explicit MEM_RESERVE_PLACEHOLDER makes a placeholder whatever the page size;
    // 64 KiB-page reservations are placeholders implicitly (the reference's rule).
    let explicit_placeholder = kind & vm::MEM_RESERVE_PLACEHOLDER != 0 && !replace;
    if explicit_placeholder && kind & vm::MEM_COMMIT != 0 {
        return Err(vm::ERROR_INVALID_PARAMETER); // a placeholder cannot be committed
    }
    kind &= !(vm::MEM_REPLACE_PLACEHOLDER | vm::MEM_RESERVE_PLACEHOLDER | vm::MEM_TOP_DOWN);
    if kind & !(vm::MEM_COMMIT | vm::MEM_RESERVE) != 0 || kind == 0 && !replace {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            eprintln!("[xhost] STUB XMemVirtualAlloc: allocation type {kind:#x} not supported");
        }
        return Err(vm::ERROR_INVALID_PARAMETER);
    }
    let protect = match protect & HOST_PROTECTION {
        0 => vm::PAGE_NOACCESS,
        p => p,
    };
    let commit = kind & vm::MEM_COMMIT != 0;
    if replace {
        if base == 0 {
            return Err(vm::ERROR_INVALID_PARAMETER);
        }
        let at = vm::replace_placeholder(base, size, pages64k && !commit)?;
        if commit {
            let (win, host) = vm::parse_protect_lenient(protect)?;
            vm::commit_parsed(at, size, win, host)?;
        }
        return Ok(at);
    }
    let parsed = if commit {
        Some(vm::parse_protect_lenient(protect)?)
    } else {
        None
    };
    let at = if base == 0 || kind & vm::MEM_RESERVE != 0 {
        let (lo, hi) = address_window(flags);
        let opts = vm::ReserveOpts {
            placement: vm::Placement { align, lo, hi },
            placeholder: explicit_placeholder || pages64k && !commit,
            xflags: flags,
        };
        let at = vm::reserve((base != 0).then_some(base), size, protect, &opts).inspect_err(|_| {
            if base == 0 && flags & ADDRESS_32BIT != 0 {
                static ONCE: AtomicBool = AtomicBool::new(false);
                if !ONCE.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[xhost] STUB XMemVirtualAlloc: 32-bit address requested, but the host's 4 GiB __PAGEZERO leaves nothing below 4 GiB"
                    );
                }
            }
        })?;
        if let Some((win, host)) = parsed
            && let Err(e) = vm::commit_parsed(at, size, win, host)
        {
            let _ = vm::release(at);
            return Err(e);
        }
        at
    } else {
        let (win, host) = parsed.unwrap();
        vm::commit_parsed(base, size, win, host)?
    };
    Ok(at)
}

guest_fn! {
    fn XMemVirtualAlloc(base: usize, size: usize, kind: u32, flags: u64, protect: u32) -> usize {
        match xmem_virtual_alloc(base, size, kind, flags, protect) {
            Ok(at) => {
                // (`XH_MEM_WATCH=1`: the large ones and those below 4 GiB.)
                if mem_watch() && (at < 1 << 32 || size >= 8 * MIB) {
                    eprintln!("[xhost] XH_MEM_WATCH XMemVirtualAlloc({base:#x}, {size:#x}, kind {kind:#x}, flags {flags:#x}, protect {protect:#x}) = {at:#x} at {} ms", vm::now_ms());
                }
                at
            }
            Err(e) => {
                eprintln!(
                    "[xhost] XMemVirtualAlloc({base:#x}, {size:#x}, kind {kind:#x}, flags {flags:#x}, protect {protect:#x}) failed: error {e}"
                );
                teb::set_last_error(e);
                0
            }
        }
    }
}

/// `MEMORY_BASIC_INFORMATION` (0x30 bytes), then the XMem flags and tag.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct XMemBasicInformation {
    pub mbi: super::MemoryBasicInformation,
    pub flags: u64,
    pub tag_code: u32,
    pub tag: [u8; 4],
}

guest_fn! {
    fn XMemVirtualQuery(_process: u64, addr: usize, out: *mut XMemBasicInformation) -> i32 {
        if out.is_null() {
            teb::set_last_error(vm::ERROR_NOACCESS);
            return 0;
        }
        match vm::query(addr) {
            Ok(info) => {
                // Unified memory: every committed page is GPU-reachable; xmem
                // allocations report the flags they were made with.
                let flags = match (info.state == vm::MEM_COMMIT, info.xflags) {
                    (false, _) => 0,
                    (true, 0) => GRAPHICS,
                    (true, f) => f,
                };
                let v = XMemBasicInformation { mbi: super::MemoryBasicInformation::from(&info), flags, tag_code: 0, tag: [0; 4] };
                unsafe { out.write_unaligned(v) };
                1
            }
            Err(e) => {
                teb::set_last_error(e);
                0
            }
        }
    }
}

// ---------------------------------------------------------------------------
// XMemAlloc

/// Attributes: alignment as log2 in 5 bits at 24 (16 bytes at least), ..., bit 33: a
/// 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Block header below the pointer handed out: raw malloc pointer, size.
const HEADER: usize = 16;

fn alignment(attributes: u64) -> usize {
    1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4)
}

/// Bytes the title holds from XMemAlloc's default allocator (malloc), for the census.
pub static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);

pub fn alloc_default(size: usize, attributes: u64) -> usize {
    if attributes & ALLOC_32BIT != 0 {
        return xmem_virtual_alloc(
            0,
            size.max(1),
            vm::MEM_RESERVE | vm::MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            vm::PAGE_READWRITE,
        )
        .unwrap_or(0);
    }
    let align = alignment(attributes);
    let Some(total) = size.checked_add(align).and_then(|t| t.checked_add(HEADER)) else {
        return 0;
    };
    let raw = unsafe { libc::malloc(total) } as usize;
    if raw == 0 {
        return 0;
    }
    let user = (raw + HEADER + align - 1) & !(align - 1);
    unsafe { ((user - HEADER) as *mut [usize; 2]).write([raw, size]) };
    HEAP_BYTES.fetch_add(size, Ordering::Relaxed);
    user
}

pub fn free_default(addr: usize, attributes: u64) {
    if addr == 0 {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        let _ = vm::release(addr);
        return;
    }
    let [raw, size] = unsafe { ((addr - HEADER) as *const [usize; 2]).read() };
    let _ = HEAP_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
        Some(v.saturating_sub(size))
    });
    unsafe { libc::free(raw as *mut libc::c_void) };
}

/// `__XMemAllocationHooks__`, exported by the title's executable: two routine pointers
/// (alloc, free) that XMemAlloc/XMemFree call. 0 when the title has none or none is loaded.
fn hooks() -> [usize; 2] {
    static AT: OnceLock<usize> = OnceLock::new();
    let at = match AT.get() {
        Some(&a) => a,
        None => match module::main_module() {
            Some(m) => *AT.get_or_init(|| {
                m.exports
                    .get("__XMemAllocationHooks__")
                    .copied()
                    .unwrap_or(0)
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    unsafe { (at as *const [usize; 2]).read_volatile() }
}

guest_fn! {
    fn XMemAlloc(size: usize, attributes: u64) -> usize {
        match hooks()[0] {
            0 => alloc_default(size, attributes),
            hook => unsafe { cpu::call2(hook, size as u64, attributes) as usize },
        }
    }
}

guest_fn! {
    fn XMemFree(addr: usize, attributes: u64) {
        match hooks()[1] {
            0 => free_default(addr, attributes),
            hook => {
                unsafe { cpu::call2(hook, addr as u64, attributes) };
            }
        }
    }
}

guest_fn! { fn XMemAllocDefault(size: usize, attributes: u64) -> usize { alloc_default(size, attributes) } }
guest_fn! { fn XMemFreeDefault(addr: usize, attributes: u64) { free_default(addr, attributes) } }

guest_fn! {
    /// A retail console has no tools memory.
    fn XMemIsToolsMemAvailable() -> i32 { 0 }
}

// ---------------------------------------------------------------------------
// Physical pages

guest_fn! {
    /// `count` is in and out (pages wanted, pages given); all or nothing.
    fn XMemAllocatePhysicalPages(_flags: u64, count: *mut usize, pages: *mut usize) -> i32 {
        if count.is_null() || pages.is_null() {
            teb::set_last_error(vm::ERROR_INVALID_PARAMETER);
            return 0;
        }
        let n = unsafe { count.read_unaligned() };
        if mem_watch() {
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            let c = CALLS.fetch_add(1, Ordering::Relaxed);
            if c < 12 || c.is_power_of_two() {
                eprintln!("[xhost] XH_MEM_WATCH XMemAllocatePhysicalPages #{c}: {n} pages ({} in use) at {} ms", phys::allocated(), vm::now_ms());
            }
        }
        match phys::allocate(n) {
            Some(numbers) => {
                for (i, &p) in numbers.iter().enumerate() {
                    unsafe { pages.add(i).write_unaligned(p) };
                }
                1
            }
            None => {
                eprintln!("[xhost] XMemAllocatePhysicalPages({n}) failed: {} pages in use", phys::allocated());
                unsafe { count.write_unaligned(0) };
                teb::set_last_error(vm::ERROR_NOT_ENOUGH_MEMORY);
                0
            }
        }
    }
}

guest_fn! {
    /// Pages still mapped stay readable through those mappings until they are unmapped.
    fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
        if pages.is_null() {
            teb::set_last_error(vm::ERROR_INVALID_PARAMETER);
            return 0;
        }
        let numbers: Vec<usize> = (0..n).map(|i| unsafe { pages.add(i).read_unaligned() }).collect();
        if mem_watch() {
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            let c = CALLS.fetch_add(1, Ordering::Relaxed);
            if c < 12 || c.is_power_of_two() {
                eprintln!("[xhost] XH_MEM_WATCH XMemFreePhysicalPages #{c}: {n} pages, first {:#x} at {} ms", numbers.first().copied().unwrap_or(0), vm::now_ms());
            }
        }
        let unknown = phys::free(&numbers);
        if unknown != 0 {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                eprintln!("[xhost] XMemFreePhysicalPages: {unknown} of {n} page numbers were not allocated (ignored)");
            }
        }
        1
    }
}

/// Map `numbers` (64 KiB each) at `base`, one remap per run of consecutive pool slices.
fn map_pages(base: usize, numbers: &[usize]) -> vm::Result<()> {
    let slices: Vec<usize> = numbers
        .iter()
        .map(|&n| phys::resolve(n))
        .collect::<Option<_>>()
        .ok_or(vm::ERROR_INVALID_PARAMETER)?;
    let mut i = 0;
    while i < slices.len() {
        let mut run = 1;
        while i + run < slices.len() && slices[i + run] == slices[i] + run * phys::PAGE64K {
            run += 1;
        }
        vm::map_physical(
            base + i * phys::PAGE64K,
            run * phys::PAGE64K,
            Some(slices[i]),
        )?;
        i += run;
    }
    Ok(())
}

guest_fn! {
    /// Map `n` pages at `addr`, replacing what is there; null `pages` unmaps. Returns `addr`, or null.
    fn XMemMapPhysicalPages(addr: usize, n: usize, pages: *const usize) -> usize {
        let Some(len) = n.checked_mul(phys::PAGE64K) else {
            teb::set_last_error(vm::ERROR_INVALID_PARAMETER);
            return 0;
        };
        if n == 0 {
            return addr;
        }
        if mem_watch() && addr < 1 << 32 && n >= 16 {
            eprintln!("[xhost] XH_MEM_WATCH XMemMapPhysicalPages({addr:#x}, {n} pages = {len:#x} bytes{}) at {} ms", if pages.is_null() { ", unmap" } else { "" }, vm::now_ms());
        }
        let r = if pages.is_null() {
            vm::map_physical(addr, len, None)
        } else {
            // Read the guest's array before any lock is taken.
            let numbers: Vec<usize> = (0..n).map(|i| unsafe { pages.add(i).read_unaligned() }).collect();
            map_pages(addr, &numbers)
        };
        match r {
            Ok(()) => addr,
            Err(e) => {
                eprintln!("[xhost] XMemMapPhysicalPages({addr:#x}, {n}) failed: error {e}");
                teb::set_last_error(e);
                0
            }
        }
    }
}

guest_fn! {
    /// One page at each address; null `pages`, or page number 0, unmaps.
    fn XMemMapPhysicalPagesScatter(addresses: *const usize, n: usize, pages: *const usize) -> i32 {
        if addresses.is_null() {
            teb::set_last_error(vm::ERROR_INVALID_PARAMETER);
            return 0;
        }
        for i in 0..n {
            let at = unsafe { addresses.add(i).read_unaligned() };
            let page = if pages.is_null() { 0 } else { unsafe { pages.add(i).read_unaligned() } };
            let r = if page == 0 { vm::map_physical(at, phys::PAGE64K, None) } else { map_pages(at, &[page]) };
            if let Err(e) = r {
                eprintln!("[xhost] XMemMapPhysicalPagesScatter: page {page:#x} at {at:#x} failed: error {e}");
                teb::set_last_error(e);
                return 0;
            }
        }
        1
    }
}

// ---------------------------------------------------------------------------
// Budget

/// Title memory (GPU-optimal, standard) reported to the title: a Series X's in its Advanced
/// mode (10 GiB + 3.5 GiB, as the reference had it and every run so far), although the title
/// is told it runs on a Series S. `XH_XMEM_BUDGET=s` reports the Series S's documented figures
/// (7,904 + 94 MiB: the GDK's `system-memory-overview.md`). Not the default: of three runs
/// with it (rw1, rx1, rx2) one ended in the title's fault at world entry and one in a GPU
/// address fault 100 s into the world, against none of rw2 beside them; the memory left on
/// the Mac was the same either way (the title asks once, at start).
fn budget() -> (usize, usize) {
    static BUDGET: OnceLock<(usize, usize)> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        if std::env::var("XH_XMEM_BUDGET").is_ok_and(|v| v.trim() == "s") {
            (7904 * MIB, 94 * MIB)
        } else {
            (10 * GIB, 7 * GIB / 2)
        }
    })
}
/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

/// `XMEM_WORKING_SET_STATISTICS` as the console's header has it (`xmem.h`): 120 bytes. (The
/// reference's layout stopped after the kernel pool fields, 80 bytes, and left the rest of the
/// title's structure as the stack had it.)
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
    pub direct_storage_used: u32,
    pub frame_preserve_buffer_size: u32,
    pub title_used_peak: usize,
    pub gpu_page_table_size: u32,
    pub cpu_page_table_size: u32,
    pub reserved: [usize; 2],
}
const _: () = assert!(size_of::<WorkingSet>() == 120);

guest_fn! {
    fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> i32 {
        if out.is_null() {
            teb::set_last_error(vm::ERROR_INVALID_PARAMETER);
            return 0;
        }
        // "Used" is the whole process's footprint (host included): an over-estimate.
        // `XH_XMEM_USED=pages`: the title's physical pages alone (64 KiB each), so a
        // title that budgets its streaming from this does not count Metal's heaps and
        // the shader cache as its own. Default: the footprint, as before.
        static PAGES: OnceLock<bool> = OnceLock::new();
        let pages = *PAGES.get_or_init(|| std::env::var("XH_XMEM_USED").is_ok_and(|v| v.trim() == "pages"));
        let used = if pages { phys::allocated() * phys::PAGE64K } else { super::footprint() };
        let (gpu_optimal, standard) = budget();
        static PEAK: AtomicUsize = AtomicUsize::new(0);
        let stats = WorkingSet {
            title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
            title_used: used,
            physical_pages: phys::allocated() as u32,
            gpu_optimal_limit: gpu_optimal,
            title_used_peak: PEAK.fetch_max(used, Ordering::Relaxed).max(used),
            ..Default::default()
        };
        // What the title is told, at the first asking and every 1,024th: whether it
        // asks at all, and how near its limit it believes it is.
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        let asked = ASKED.fetch_add(1, Ordering::Relaxed);
        if asked.is_multiple_of(1024) {
            eprintln!(
                "[xhost] XMemGetWorkingSetStatistics: asked {} which {_which:#x} limit {} MB used {} MB (footprint {} MB, physical pages {})",
                asked + 1,
                stats.title_limit >> 20,
                used >> 20,
                super::footprint() >> 20,
                phys::allocated()
            );
        }
        unsafe { out.write_unaligned(stats) };
        1
    }
}

guest_fn! {
    /// Hand title memory (standard, in 2 MiB pages) to the system. Other transfers involve
    /// tools memory, which a retail console has none of.
    fn XMemTransferMemory(kind: u32, size: usize) -> i32 {
        const TITLE_TO_SYSTEM: u32 = 0;
        if size == 0 {
            return 1;
        }
        let Some(size) = size.checked_next_multiple_of(2 * MIB) else { return 0 };
        if kind != TITLE_TO_SYSTEM {
            return 0;
        }
        let mut cur = TRANSFERRED.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(size).filter(|&t| t <= budget().1) else { return 0 };
            match TRANSFERRED.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return 1,
                Err(c) => cur = c,
            }
        }
    }
}

pub fn register(r: &mut crate::registry::Registry) {
    reg!(
        r,
        XMemAlloc,
        XMemAllocDefault,
        XMemAllocatePhysicalPages,
        XMemFree,
        XMemFreeDefault,
        XMemFreePhysicalPages,
        XMemGetWorkingSetStatistics,
        XMemIsToolsMemAvailable,
        XMemMapPhysicalPages,
        XMemMapPhysicalPagesScatter,
        XMemTransferMemory,
        XMemVirtualAlloc,
        XMemVirtualQuery,
    );
}
