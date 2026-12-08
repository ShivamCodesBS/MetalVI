//! Virtual memory manager with Windows semantics over mmap, shared by the
//! Win32 Virtual* calls and xmem.dll.
//!
//! Model:
//!   * An *allocation* is one reservation (VirtualAlloc MEM_RESERVE), 64 KiB
//!     aligned (or more), mapped in the host as anonymous `PROT_NONE` memory.
//!     Reserving costs address space only, never memory.
//!   * Inside an allocation, page state lives in a sparse interval map of
//!     coalesced segments (committed?, Windows protection, physical backing),
//!     so a 24 GiB reservation is a handful of map entries, not 6 M pages.
//!   * Commit = `mprotect` to the requested protection. Reserved pages are
//!     always untouched anonymous memory (decommit replaces them with a fresh
//!     `MAP_FIXED|MAP_ANON PROT_NONE` mapping), so a commit reads zero without
//!     touching or zeroing anything eagerly.
//!   * Release = `munmap` of the whole allocation.
//!   * Loaded PE images (`module::all()`) are registered lazily as `MEM_IMAGE`
//!     allocations whose page protections come from the section table, so
//!     VirtualQuery/VirtualProtect work on them too.
//!   * Addresses nobody here tracks (host heap, thread stacks, ...) are
//!     described from the kernel's map (`mach_vm_region`).
//!
//! Placement: a guest-chosen address is used only if the kernel hands out
//! exactly that address for a non-`MAP_FIXED` mapping (never clobbering a host
//! mapping); `MAP_FIXED` is used only inside ranges reserved here. Addresses
//! chosen here come from the kernel (optionally bounded by a [lo, hi) window
//! and aligned by over-allocating and trimming), always below `USER_MAX`.
//!
//! Verified on this machine (x86-64 under Rosetta 2, macOS arm64 kernel):
//! `sysconf(_SC_PAGESIZE)` is 4096 for the translated process, and mprotect,
//! MAP_FIXED replacement and `mach_vm_remap` all work at 4 KiB granularity
//! even though the native kernel page is 16 KiB. The x86-64 host binary has a
//! 4 GiB `__PAGEZERO`, so nothing below 4 GiB can be mapped (32-bit address
//! requests fail until the link uses a smaller `-pagezero_size`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::module;

#[path = "lockgen.rs"]
mod lockgen;

pub const PAGE: usize = 0x1000;
pub const GRANULARITY: usize = 0x1_0000;
/// Exclusive end of the address space handed to the guest.
pub const USER_MAX: usize = 0x7FFF_FFFF_0000;
/// `SYSTEM_INFO.lpMaximumApplicationAddress`.
pub const MAX_APP_ADDRESS: usize = 0x7FFF_FFFE_FFFF;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_RESET: u32 = 0x8_0000;
pub const MEM_TOP_DOWN: u32 = 0x10_0000;
pub const MEM_WRITE_WATCH: u32 = 0x20_0000;
pub const MEM_PHYSICAL: u32 = 0x40_0000;
pub const MEM_RESET_UNDO: u32 = 0x100_0000;
pub const MEM_IMAGE: u32 = 0x100_0000;
pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
pub const PAGE_NOCACHE: u32 = 0x200;
pub const PAGE_WRITECOMBINE: u32 = 0x400;
/// PAGE_TARGETS_INVALID / PAGE_TARGETS_NO_UPDATE (CFG; same bit, meaning depends on the call).
pub const PAGE_TARGETS: u32 = 0x4000_0000;

pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_BAD_LENGTH: u32 = 24;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INVALID_ADDRESS: u32 = 487;
pub const ERROR_NOACCESS: u32 = 998;

pub type Result<T> = std::result::Result<T, u32>;

#[inline]
pub fn page_down(v: usize) -> usize {
    v & !(PAGE - 1)
}

#[inline]
pub fn page_up(v: usize) -> Option<usize> {
    v.checked_add(PAGE - 1).map(|x| x & !(PAGE - 1))
}

fn round_up(v: usize, a: usize) -> Option<usize> {
    v.checked_add(a - 1).map(|x| x & !(a - 1))
}

// ---------------------------------------------------------------------------
// Protection mapping

fn stub_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("[xhost] STUB {msg}");
    }
}

fn host_of_base(base: u32) -> Option<i32> {
    use libc::{PROT_EXEC as X, PROT_NONE, PROT_READ as R, PROT_WRITE as W};
    Some(match base {
        PAGE_NOACCESS => PROT_NONE,
        PAGE_READONLY => R,
        PAGE_READWRITE | PAGE_WRITECOPY => R | W,
        // x86 cannot execute without reading.
        PAGE_EXECUTE | PAGE_EXECUTE_READ => R | X,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => R | W | X,
        _ => return None,
    })
}

/// Windows `PAGE_*` value -> host `PROT_*`, with Windows' validation rules.
/// The returned Windows value is what the region tracking records.
pub fn parse_protect(p: u32) -> Result<(u32, i32)> {
    static GUARD: AtomicBool = AtomicBool::new(false);
    let base = p & 0xff;
    let modifiers = p & !0xff & !PAGE_TARGETS;
    if modifiers & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE) != 0
        || (modifiers & PAGE_NOCACHE != 0 && modifiers & PAGE_WRITECOMBINE != 0)
        || (base == PAGE_NOACCESS && modifiers != 0)
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let host = host_of_base(base).ok_or(ERROR_INVALID_PARAMETER)?;
    if modifiers & PAGE_GUARD != 0 {
        stub_once(
            &GUARD,
            "PAGE_GUARD: guard pages get the base protection; no one-shot STATUS_GUARD_PAGE_VIOLATION",
        );
    }
    // NOCACHE / WRITECOMBINE change nothing for CPU access on the host: accepted silently.
    Ok((p & !PAGE_TARGETS, host))
}

/// Like `parse_protect`, but a value with several base bits (seen from console
/// titles through xmem) gets the union of their accesses instead of failing.
pub fn parse_protect_lenient(p: u32) -> Result<(u32, i32)> {
    if let Ok(v) = parse_protect(p) {
        return Ok(v);
    }
    static ODD: AtomicBool = AtomicBool::new(false);
    let base = p & 0xff;
    if base == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut host = 0;
    for bit in 0..8 {
        if base & (1 << bit) != 0 {
            host |= host_of_base(1 << bit).unwrap_or(0);
        }
    }
    if !ODD.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[xhost] memory: protection {p:#x} has several base bits; using the union of their accesses"
        );
    }
    let win = win_of_host(host);
    Ok((
        win | (p & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE)),
        host,
    ))
}

/// Host `PROT_*` -> the Windows protection that describes it.
pub fn win_of_host(prot: i32) -> u32 {
    let (r, w, x) = (
        prot & libc::PROT_READ != 0,
        prot & libc::PROT_WRITE != 0,
        prot & libc::PROT_EXEC != 0,
    );
    match (r, w, x) {
        (false, false, false) => PAGE_NOACCESS,
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
    }
}

// ---------------------------------------------------------------------------
// Host primitives

const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_NONE: u32 = 2;
const VM_REGION_BASIC_INFO_64: i32 = 9;

#[repr(C, packed(4))]
#[derive(Default, Clone, Copy)]
struct RegionBasicInfo64 {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    shared: u32,
    reserved: u32,
    offset: u64,
    behavior: i32,
    user_wired_count: u16,
    _pad: u16,
}

unsafe extern "C" {
    static mach_task_self_: libc::mach_port_t;
    fn mach_vm_remap(
        target_task: libc::mach_port_t,
        target_address: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_task: libc::mach_port_t,
        src_address: u64,
        copy: i32,
        cur_protection: *mut i32,
        max_protection: *mut i32,
        inheritance: u32,
    ) -> i32;
    fn mach_vm_region(
        task: libc::mach_port_t,
        address: *mut u64,
        size: *mut u64,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
        object_name: *mut libc::mach_port_t,
    ) -> i32;
}

/// This task's port (what `mach_task_self()` returns).
pub fn task_self() -> libc::mach_port_t {
    unsafe { mach_task_self_ }
}

/// The host region containing `addr` or the first one after it: (start, end, prot).
fn host_region(addr: usize) -> Option<(usize, usize, i32)> {
    let mut a = addr as u64;
    let mut size = 0u64;
    let mut info = RegionBasicInfo64::default();
    let mut count = (size_of::<RegionBasicInfo64>() / 4) as u32;
    let mut obj: libc::mach_port_t = 0;
    let kr = unsafe {
        mach_vm_region(
            task_self(),
            &mut a,
            &mut size,
            VM_REGION_BASIC_INFO_64,
            &mut info as *mut _ as *mut i32,
            &mut count,
            &mut obj,
        )
    };
    if kr != 0 {
        return None;
    }
    Some((a as usize, (a + size) as usize, info.protection))
}

unsafe fn mmap_anon(hint: usize, len: usize, prot: i32, fixed: bool) -> Option<usize> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON | if fixed { libc::MAP_FIXED } else { 0 };
    let p = unsafe { libc::mmap(hint as *mut libc::c_void, len, prot, flags, -1, 0) };
    if p == libc::MAP_FAILED {
        None
    } else {
        Some(p as usize)
    }
}

unsafe fn munmap(at: usize, len: usize) {
    if len != 0 {
        unsafe { libc::munmap(at as *mut libc::c_void, len) };
        mapping_replaced(at, len);
    }
}

/// The host's page size where it is larger than the guest's 4 KiB (a native arm64 process on
/// macOS: 16 KiB; an x86-64 process under Rosetta is given 4 KiB pages).
#[cfg(not(target_arch = "x86_64"))]
const HOST_PAGE: usize = 0x4000;

/// `mprotect` for guest memory. On x86-64 just that. On a host with larger pages a
/// protection cannot follow the guest's 4 KiB pages exactly, so it is widened:
///   * any access asked for becomes read and write on every host page the range touches (a
///     neighbour on the same host page may be writable data; nothing of the guest is ever
///     executed by the processor, so "execute" means nothing here);
///   * no access is applied only to the host pages the range covers whole.
/// So nothing that was accessible becomes inaccessible by a neighbour's change, at the price
/// of what a title might expect from a read-only or inaccessible 4 KiB page (a fault on
/// writing a constant, a guard page).
///
/// shortcut: the union of read and write for every host page, instead of the union of what
/// its 4 KiB pages actually have; a title that waits for a fault on a 4 KiB page gets none.
///
/// # Safety
/// As `mprotect`: the range is guest memory this process mapped.
pub unsafe fn host_protect(start: usize, len: usize, prot: i32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let r = libc::mprotect(start as *mut libc::c_void, len, prot);
        protection_changed(start, len, prot & libc::PROT_READ != 0);
        r
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let end = start + len;
        let (lo, hi, prot) = if prot == libc::PROT_NONE {
            (
                (start + HOST_PAGE - 1) & !(HOST_PAGE - 1),
                end & !(HOST_PAGE - 1),
                libc::PROT_NONE,
            )
        } else {
            (
                start & !(HOST_PAGE - 1),
                (end + HOST_PAGE - 1) & !(HOST_PAGE - 1),
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if hi <= lo {
            return 0;
        }
        let r = libc::mprotect(lo as *mut libc::c_void, hi - lo, prot);
        protection_changed(lo, hi - lo, prot != libc::PROT_NONE);
        r
    }
}

static PROTECTION_LISTENER: std::sync::OnceLock<fn(usize, usize, bool)> =
    std::sync::OnceLock::new();

/// Registers the process's one listener for changes of protection made through
/// [`host_protect`] (every commit and every `VirtualProtect`; the one place they reach
/// the kernel): `listener(addr, len, readable)` is called right after the kernel call
/// with the range as the kernel was given it (widened to host pages) and whether it
/// can be read from now on. The pages stay what they were (no mapping is replaced:
/// that is [`on_mapping_replaced`]); whoever remembers how far memory is readable
/// hears here that the answer may have changed. False if a listener was registered
/// before (it stays).
///
/// The listener runs with the memory service's lock held when the change is the
/// title's (commit, protect), and without it for an image's sections at load: it
/// must return quickly and must not call into this module. Not reported: the write
/// watch's own changes (`track.rs`), which never take read access away or give it.
pub fn on_protection_changed(listener: fn(usize, usize, bool)) -> bool {
    PROTECTION_LISTENER.set(listener).is_ok()
}

fn protection_changed(at: usize, len: usize, readable: bool) {
    if let Some(listener) = PROTECTION_LISTENER.get() {
        listener(at, len, readable);
    }
    if !readable {
        MAP_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Counts the changes of the title's address space a view of its memory made earlier
/// may not survive: mappings replaced or released (decommit, release, physical pages
/// mapped, aliased or unmapped) and read access taken away. Counted after the
/// listeners were told ([`on_mapping_replaced`], [`on_protection_changed`]), so that
/// whoever sees the count move has already been told of the range.
static MAP_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`MAP_GENERATION`] (the Metal backend's view cache, `XH_GPU_VIEW_CACHE`).
pub fn map_generation() -> u64 {
    MAP_GENERATION.load(std::sync::atomic::Ordering::SeqCst)
}

/// Make `[at, at+len)` (inside a range reserved here) fresh, untouched, inaccessible memory.
unsafe fn wipe(at: usize, len: usize) -> bool {
    op(OP_WIPE, at, len);
    #[cfg(target_arch = "x86_64")]
    let wiped = unsafe { mmap_anon(at, len, libc::PROT_NONE, true) == Some(at) };
    // (Larger host pages: the host pages covered whole are exchanged for fresh ones; the
    // 4 KiB pages at the edges, which share a host page with memory that stays, are zeroed
    // where they can be written and stay accessible.)
    #[cfg(not(target_arch = "x86_64"))]
    let wiped = unsafe {
        let end = at + len;
        let (lo, hi) = (
            (at + HOST_PAGE - 1) & !(HOST_PAGE - 1),
            end & !(HOST_PAGE - 1),
        );
        let zero = |from: usize, to: usize| {
            if to > from
                && libc::mprotect(
                    (from & !(HOST_PAGE - 1)) as *mut libc::c_void,
                    ((to + HOST_PAGE - 1) & !(HOST_PAGE - 1)) - (from & !(HOST_PAGE - 1)),
                    libc::PROT_READ | libc::PROT_WRITE,
                ) == 0
            {
                std::ptr::write_bytes(from as *mut u8, 0, to - from);
            }
        };
        if hi > lo {
            zero(at, lo);
            zero(hi, end);
            mmap_anon(lo, hi - lo, libc::PROT_NONE, true) == Some(lo)
        } else {
            zero(at, end);
            true
        }
    };
    mapping_replaced(at, len);
    wiped
}

static MAPPING_LISTENER: std::sync::OnceLock<fn(usize, usize)> = std::sync::OnceLock::new();

/// Registers the process's one listener for mappings replaced or released:
/// `listener(addr, len)` is called after the pages shown at `[addr, addr+len)`
/// were exchanged for others or unmapped (decommit, release, physical pages
/// mapped, aliased or unmapped there). Whoever holds another view of the pages
/// that were there (a GPU buffer made over that memory) holds the old pages from
/// then on. False if a listener was registered before (it stays).
///
/// The listener runs with the memory service's lock held, on whatever thread
/// changed the mapping: it must return quickly and must not call into this
/// module. It may be told of ranges no title ever saw (the slack of a fresh
/// reservation being trimmed). A change of protection alone is not reported.
pub fn on_mapping_replaced(listener: fn(usize, usize)) -> bool {
    MAPPING_LISTENER.set(listener).is_ok()
}

/// Whether all of `[addr, addr+len)` lies in address space this module manages
/// (one allocation, or several that adjoin): the memory whose replaced mappings
/// [`on_mapping_replaced`] reports. Memory from elsewhere (the host allocator's)
/// can be exchanged without a report.
pub fn manages(addr: usize, len: usize) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let vm = look(Who::Query);
    let mut at = addr;
    while at < end {
        match vm.allocs.range(..=at).next_back() {
            Some((_, a)) if a.end() > at => at = a.end(),
            _ => return false,
        }
    }
    true
}

/// Where the address space this module manages ends, going on from `addr` through
/// allocations that adjoin; `None` when `addr` is in none. (What [`manages`] says
/// of a range, for a range whose end is not known beforehand.)
pub fn managed_end(addr: usize) -> Option<usize> {
    let vm = look(Who::Query);
    let mut at = addr;
    loop {
        match vm.allocs.range(..=at).next_back() {
            Some((_, a)) if a.end() > at => at = a.end(),
            _ => break,
        }
    }
    (at > addr).then_some(at)
}

/// Result of querying VM-managed readability at an address without touching the kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VmReadable {
    /// Address is outside any VM-managed allocation.
    Unmanaged,
    /// Address lies inside a VM-managed allocation, but is uncommitted or `PAGE_NOACCESS`.
    Unreadable,
    /// Contiguous committed & readable span `[lo, hi)` containing the queried address.
    /// `stops` is true when an unreadable segment inside a VM-managed allocation begins at `hi`.
    Readable { lo: usize, hi: usize, stops: bool },
}

#[inline]
fn seg_readable(st: &PState) -> bool {
    let base = st.prot & 0xff;
    st.commit && base != 0 && base != PAGE_NOACCESS
}

/// If all of `[at, end)` lies inside committed, readable segments of VM-managed
/// allocations (one allocation or adjoining ones), returns `(run_lo, run_hi)`:
/// the maximal contiguous committed & readable span containing `[at, end)`,
/// bounded within `max_margin` bytes on each side of `[at, end)`.
///
/// Never calls `mach_vm_region`; reads `VM`'s exact segment map directly.
pub fn committed_run(at: usize, end: usize) -> Option<(usize, usize)> {
    if at >= end {
        return None;
    }
    let mut vm = look(Who::Query);
    if vm.base_of(at).is_none() {
        drop(vm);
        sync_modules_now();
        vm = look(Who::Query);
    }
    let base = vm.base_of(at)?;
    let (mut run_lo, mut run_hi) = {
        let a = &vm.allocs[&base];
        let (s, seg) = a.seg_at(at);
        if !seg_readable(&seg.st) {
            return None;
        }
        (s, seg.end)
    };
    // Walk forward across readable segments and adjoining allocations.
    const MARGIN: usize = 64 << 20;
    let hi_cap = end.saturating_add(MARGIN);
    let mut cur_base = base;
    'fwd: while run_hi < hi_cap {
        let a = &vm.allocs[&cur_base];
        if run_hi < a.end() {
            for (&s, seg) in a.segs.range(run_hi..) {
                if s != run_hi || !seg_readable(&seg.st) {
                    break 'fwd;
                }
                run_hi = seg.end;
                if run_hi >= hi_cap {
                    break 'fwd;
                }
            }
        }
        if run_hi == a.end() {
            if let Some(next) = vm.allocs.get(&run_hi) {
                cur_base = next.base;
                for (&s, seg) in &next.segs {
                    if s != run_hi || !seg_readable(&seg.st) {
                        break 'fwd;
                    }
                    run_hi = seg.end;
                    if run_hi >= hi_cap {
                        break 'fwd;
                    }
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    if run_hi < end {
        return None;
    }
    // Walk backward across readable segments and adjoining allocations.
    let lo_cap = at.saturating_sub(MARGIN);
    let mut cur_base = base;
    'bwd: while run_lo > lo_cap {
        let a = &vm.allocs[&cur_base];
        if run_lo > a.base {
            for (&s, seg) in a.segs.range(..run_lo).rev() {
                if seg.end != run_lo || !seg_readable(&seg.st) {
                    break 'bwd;
                }
                run_lo = s;
                if run_lo <= lo_cap {
                    break 'bwd;
                }
            }
        }
        if run_lo == a.base {
            if let Some((&pb, prev)) = vm.allocs.range(..cur_base).next_back()
                && prev.end() == run_lo
            {
                cur_base = pb;
                for (&s, seg) in prev.segs.iter().rev() {
                    if seg.end != run_lo || !seg_readable(&seg.st) {
                        break 'bwd;
                    }
                    run_lo = s;
                    if run_lo <= lo_cap {
                        break 'bwd;
                    }
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    Some((run_lo, run_hi))
}

/// Queries how far VM-managed committed & readable memory extends from `at`
/// (up to `at + most`), without calling `mach_vm_region`.
pub fn readable_run(at: usize, most: usize) -> VmReadable {
    let limit = at.saturating_add(most);
    let mut vm = look(Who::Query);
    if vm.base_of(at).is_none() {
        drop(vm);
        sync_modules_now();
        vm = look(Who::Query);
    }
    let Some(base) = vm.base_of(at) else {
        return VmReadable::Unmanaged;
    };
    let (lo, mut hi) = {
        let a = &vm.allocs[&base];
        let (s, seg) = a.seg_at(at);
        if !seg_readable(&seg.st) {
            return VmReadable::Unreadable;
        }
        (s, seg.end)
    };
    let mut stops = false;
    let mut cur_base = base;
    'fwd: while hi < limit {
        let a = &vm.allocs[&cur_base];
        if hi < a.end() {
            for (&s, seg) in a.segs.range(hi..) {
                if s != hi || !seg_readable(&seg.st) {
                    stops = true;
                    break 'fwd;
                }
                hi = seg.end;
                if hi >= limit {
                    break 'fwd;
                }
            }
        }
        if hi == a.end() {
            if let Some(next) = vm.allocs.get(&hi) {
                cur_base = next.base;
                for (&s, seg) in &next.segs {
                    if s != hi || !seg_readable(&seg.st) {
                        stops = true;
                        break 'fwd;
                    }
                    hi = seg.end;
                    if hi >= limit {
                        break 'fwd;
                    }
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    VmReadable::Readable {
        lo,
        hi: hi.min(limit),
        stops,
    }
}

fn mapping_replaced(at: usize, len: usize) {
    if let Some(listener) = MAPPING_LISTENER.get() {
        listener(at, len);
    }
    MAP_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Alias `[src, src+len)` at `dst` (replacing what `dst` shows), sharing the pages.
pub(super) unsafe fn alias(dst: usize, src: usize, len: usize) -> bool {
    let mut t = dst as u64;
    let (mut cur, mut max) = (0, 0);
    let kr = unsafe {
        mach_vm_remap(
            task_self(),
            &mut t,
            len as u64,
            0,
            VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
            task_self(),
            src as u64,
            0,
            &mut cur,
            &mut max,
            VM_INHERIT_NONE,
        )
    };
    mapping_replaced(dst, len);
    kr == 0 && t as usize == dst
}

/// Where a new allocation may go.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub align: usize,
    /// Lowest acceptable start.
    pub lo: usize,
    /// Exclusive bound on the end.
    pub hi: usize,
}

impl Default for Placement {
    fn default() -> Self {
        Placement {
            align: GRANULARITY,
            lo: 0,
            hi: USER_MAX,
        }
    }
}

const LOW_4G: usize = 1 << 32;
static LOW_ASKED: AtomicU64 = AtomicU64::new(0);

fn no_low_4g() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (A native arm64 process has nothing below 4 GiB to give: its `__PAGEZERO` covers it.)
    *ON.get_or_init(|| {
        cfg!(not(target_arch = "x86_64")) || std::env::var("XH_NO_LOW_4G").is_ok_and(|v| v == "1")
    })
}

/// `XH_PAGE16_LOG=1`: a protection change, decommit or reset whose range is not
/// a whole number of 16 KiB pages is counted by kind, and the first few of each
/// logged: what a host with 16 KiB pages could not do exactly.
fn page16(kind: &'static str, start: usize, end: usize, detail: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XH_PAGE16_LOG").is_ok_and(|v| v == "1"))
        || (start | end) & 0x3fff == 0
    {
        return;
    }
    static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let slot = match kind {
        "protect" => 0,
        "decommit" => 1,
        "reset" => 2,
        _ => 3,
    };
    let n = SEEN[slot].fetch_add(1, Ordering::Relaxed);
    if n < 12 || (n + 1).is_power_of_two() {
        eprintln!(
            "[xhost] XH_PAGE16_LOG: {kind} of {start:#x}..{end:#x} ({:#x} bytes, protection {detail:#x}) is not on 16 KiB pages, #{} of its kind",
            end - start,
            n + 1
        );
    }
}

/// Reserve `size` bytes somewhere the kernel has room, honouring `pl`.
unsafe fn map_anywhere(size: usize, pl: &Placement) -> Option<usize> {
    // (`XH_NO_LOW_4G=1`: nothing is placed below 4 GiB, as in a native arm64
    // process, whose `__PAGEZERO` covers it: a window that ends there becomes
    // the one above it, and each such request is logged, the first few in full.)
    let moved;
    let pl = if no_low_4g() && pl.lo < LOW_4G {
        if pl.hi <= LOW_4G {
            let n = LOW_ASKED.fetch_add(1, Ordering::Relaxed);
            if n < 24 || (n + 1).is_power_of_two() {
                eprintln!(
                    "[xhost] XH_NO_LOW_4G: {size:#x} bytes asked below 4 GiB (window {:#x}..{:#x}) are placed above, request #{}",
                    pl.lo,
                    pl.hi,
                    n + 1
                );
            }
            moved = Placement {
                align: pl.align,
                lo: LOW_4G,
                hi: 1 << 40,
            };
        } else {
            moved = Placement {
                align: pl.align,
                lo: LOW_4G,
                hi: pl.hi,
            };
        }
        &moved
    } else {
        pl
    };
    let align = pl.align.max(PAGE).next_power_of_two();
    let len = size.checked_add(align - PAGE)?;
    let hi = pl.hi.min(USER_MAX);
    // The kernel searches upwards from a hint; start at the bottom of the window.
    let hints = if pl.lo == 0 {
        vec![0]
    } else {
        vec![round_up(pl.lo, align)?, 0]
    };
    for hint in hints {
        let Some(p) = (unsafe { mmap_anon(hint, len, libc::PROT_NONE, false) }) else {
            continue;
        };
        let a = round_up(p, align)?;
        if a < pl.lo || a.checked_add(size).is_none_or(|e| e > hi) {
            unsafe { munmap(p, len) };
            continue;
        }
        unsafe {
            munmap(p, a - p);
            munmap(a + size, p + len - (a + size));
        }
        return Some(a);
    }
    None
}

/// Map exactly `[base, base+len)` if, and only if, all of it is free in the host.
unsafe fn map_exact(base: usize, len: usize) -> bool {
    if no_low_4g() && base < LOW_4G {
        let n = LOW_ASKED.fetch_add(1, Ordering::Relaxed);
        if n < 24 || (n + 1).is_power_of_two() {
            eprintln!(
                "[xhost] XH_NO_LOW_4G: {len:#x} bytes asked at {base:#x}, below 4 GiB: refused, request #{}",
                n + 1
            );
        }
        return false;
    }
    match unsafe { mmap_anon(base, len, libc::PROT_NONE, false) } {
        Some(p) if p == base => true,
        Some(p) => {
            unsafe { munmap(p, len) };
            false
        }
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Region tracking

/// State of a run of pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PState {
    pub commit: bool,
    /// Windows protection (0 while reserved).
    pub prot: u32,
    /// Host address in the physical-page pool shown at the segment's start, if any.
    pub phys: Option<usize>,
}

const RESERVED: PState = PState {
    commit: false,
    prot: 0,
    phys: None,
};

impl PState {
    fn shifted(self, by: usize) -> PState {
        PState {
            phys: self.phys.map(|p| p + by),
            ..self
        }
    }
}

#[derive(Clone, Copy)]
struct Seg {
    end: usize,
    st: PState,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Private,
    Image,
}

struct Alloc {
    base: usize,
    size: usize,
    protect: u32,
    kind: Kind,
    /// An xmem 64 KiB-page reservation (Windows placeholder semantics for split/coalesce).
    placeholder: bool,
    /// xmem flags it was made with (reported by XMemVirtualQuery).
    xflags: u64,
    segs: BTreeMap<usize, Seg>,
}

impl Alloc {
    fn new(base: usize, size: usize, protect: u32, kind: Kind, st: PState) -> Alloc {
        let mut segs = BTreeMap::new();
        segs.insert(
            base,
            Seg {
                end: base + size,
                st,
            },
        );
        Alloc {
            base,
            size,
            protect,
            kind,
            placeholder: false,
            xflags: 0,
            segs,
        }
    }

    fn end(&self) -> usize {
        self.base + self.size
    }

    fn contains(&self, start: usize, end: usize) -> bool {
        start >= self.base && end <= self.end() && start < end
    }

    fn seg_at(&self, addr: usize) -> (usize, Seg) {
        let (&s, &seg) = self
            .segs
            .range(..=addr)
            .next_back()
            .expect("segments cover the allocation");
        (s, seg)
    }

    /// Make `at` a segment boundary.
    fn split(&mut self, at: usize) {
        if at <= self.base || at >= self.end() {
            return;
        }
        let (s, seg) = self.seg_at(at);
        if s == at {
            return;
        }
        self.segs.insert(
            s,
            Seg {
                end: at,
                st: seg.st,
            },
        );
        self.segs.insert(
            at,
            Seg {
                end: seg.end,
                st: seg.st.shifted(at - s),
            },
        );
    }

    fn compatible(a_start: usize, a: &Seg, b_start: usize, b: &Seg) -> bool {
        a.end == b_start
            && a.st.commit == b.st.commit
            && a.st.prot == b.st.prot
            && match (a.st.phys, b.st.phys) {
                (None, None) => true,
                (Some(x), Some(y)) => x + (b_start - a_start) == y,
                _ => false,
            }
    }

    /// Merge compatible neighbours from the segment before `start` through the one at `end`.
    fn coalesce(&mut self, start: usize, end: usize) {
        let lo = self
            .segs
            .range(..start)
            .next_back()
            .map(|(k, _)| *k)
            .unwrap_or(start);
        let keys: Vec<usize> = self.segs.range(lo..=end).map(|(k, _)| *k).collect();
        let Some((&first, rest)) = keys.split_first() else {
            return;
        };
        let mut cur = first;
        for &k in rest {
            let a = self.segs[&cur];
            let b = self.segs[&k];
            if Self::compatible(cur, &a, k, &b) {
                self.segs.remove(&k);
                self.segs.get_mut(&cur).unwrap().end = b.end;
            } else {
                cur = k;
            }
        }
    }

    fn assign(&mut self, start: usize, end: usize, st: PState) {
        self.split(start);
        self.split(end);
        if lockgen::touches_phys(
            self.segs.range(start..end).map(|(_, seg)| seg.st.phys),
            st.phys,
        ) {
            phys_changed();
        }
        let keys: Vec<usize> = self.segs.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            self.segs.remove(&k);
        }
        self.segs.insert(start, Seg { end, st });
        self.coalesce(start, end);
    }

    fn modify(&mut self, start: usize, end: usize, f: impl Fn(&mut PState)) {
        self.split(start);
        self.split(end);
        let before = lockgen::touches_phys(
            self.segs.range(start..end).map(|(_, seg)| seg.st.phys),
            None,
        );
        for (_, seg) in self.segs.range_mut(start..end) {
            f(&mut seg.st);
        }
        if before
            || lockgen::touches_phys(
                self.segs.range(start..end).map(|(_, seg)| seg.st.phys),
                None,
            )
        {
            phys_changed();
        }
        self.coalesce(start, end);
    }

    fn all(&self, start: usize, end: usize, f: impl Fn(&PState) -> bool) -> bool {
        let (s0, _) = self.seg_at(start);
        self.segs.range(s0..end).all(|(_, seg)| f(&seg.st))
    }

    /// Pieces cut off when an allocation is split at `at` (segments partitioned).
    fn split_off(&mut self, at: usize) -> Alloc {
        self.split(at);
        let segs = self.segs.split_off(&at);
        let right = Alloc {
            base: at,
            size: self.end() - at,
            protect: self.protect,
            kind: self.kind,
            placeholder: self.placeholder,
            xflags: self.xflags,
            segs,
        };
        self.size = at - self.base;
        right
    }

    fn image(m: &module::Module) -> Alloc {
        let committed = |prot| PState {
            commit: true,
            prot,
            phys: None,
        };
        // module.rs maps the image read-write, then protects headers and sections.
        let mut a = Alloc::new(
            m.base,
            m.size,
            PAGE_EXECUTE_WRITECOPY,
            Kind::Image,
            committed(PAGE_READWRITE),
        );
        let clamp = |v: usize| v.min(m.base + m.size);
        if let Some(h) = page_up(m.info.size_of_headers as usize) {
            a.assign(
                m.base,
                clamp(m.base + h.max(PAGE)),
                committed(PAGE_READONLY),
            );
        }
        for s in &m.info.sections {
            let mut prot = 0;
            if s.chars & crate::pe::SCN_MEM_READ != 0 {
                prot |= libc::PROT_READ;
            }
            if s.chars & crate::pe::SCN_MEM_WRITE != 0 {
                prot |= libc::PROT_READ | libc::PROT_WRITE;
            }
            if s.chars & crate::pe::SCN_MEM_EXECUTE != 0 {
                prot |= libc::PROT_READ | libc::PROT_EXEC;
            }
            let start = clamp(m.base + (s.rva as usize & !0xFFF));
            let Some(len) = page_up(s.vsize.max(s.raw_size) as usize + (s.rva as usize & 0xFFF))
            else {
                continue;
            };
            let end = clamp(start + len);
            if start < end {
                a.assign(start, end, committed(win_of_host(prot)));
            }
        }
        a
    }
}

#[derive(Default)]
struct Vm {
    allocs: BTreeMap<usize, Alloc>,
}

/// The manager's state, behind one lock. Every change takes it to write. Without
/// `XH_MEM_VM_SHORT_LOCK=1` everything takes it to write, as when it was a mutex.
static VM: RwLock<Vm> = RwLock::new(Vm {
    allocs: BTreeMap::new(),
});

fn vm() -> RwLockWriteGuard<'static, Vm> {
    VM.write().unwrap_or_else(|e| e.into_inner())
}

/// How many times the title's physical mappings changed (which pool page is shown at
/// which address): raised under the write lock by every change that shows or stops
/// showing pool pages (`lockgen::touches_phys`). A pass that found candidates at one
/// count acts on them later only if the count is the same (`XH_MEM_VM_SHORT_LOCK`).
static PHYS_GEN: AtomicU64 = AtomicU64::new(0);

fn phys_changed() {
    PHYS_GEN.fetch_add(1, Ordering::Relaxed);
}

/// `XH_MEM_VM_SHORT_LOCK=1` (off by default): the renderer's questions to the manager
/// (`pool_frames`, `committed_run`, `readable_run`, `readable`, `manages`,
/// `managed_end`) and the background passes take the lock to READ, so a pass no longer
/// keeps the renderer waiting (only the title's own map, unmap, commit and protect
/// exclude them); and the passes hold it for less: the walk over all mappings is copied
/// out and worked through outside the lock, `mincore` is asked outside it, a pass acts
/// in batches of 64 pages, and a batch does not walk again unless the mappings changed
/// since (`PHYS_GEN`). Read once.
pub fn short_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_MEM_VM_SHORT_LOCK").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_MEM_VM_SHORT_LOCK=1: the renderer's questions and the give-back passes read the memory manager's state under a shared lock; passes hold it in short batches");
        }
        on
    })
}

/// `XH_MEM_VM_TIMES=1` (off by default): how long each background pass HELD the lock
/// and how long the renderer's questions WAITED for it, one line with the stats line
/// ([`times_line`]). Two clock reads per lock taken on those paths only when on.
pub fn times_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_MEM_VM_TIMES").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_MEM_VM_TIMES=1: the memory manager's lock is timed (held by passes, waited for by the renderer's questions)");
        }
        on
    })
}

/// Who takes the lock on a timed path.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Who {
    /// The renderer's questions (waits counted).
    Query = 0,
    /// The file-backed give-back pass (`filed.rs`).
    Filed = 1,
    /// The free-list give-back pass (`freed.rs`).
    Freed = 2,
    /// The zero-page give-back pass (`zeros.rs`; always exclusive).
    Zero = 3,
    /// The census walks (`census.rs`, `owners.rs`, `filed.rs`).
    Census = 4,
}

const WHO: [&str; 5] = [
    "renderer questions",
    "file-backed pass",
    "free-list pass",
    "zero-page pass",
    "census",
];
static HELD: [lockgen::Times; 5] = [const { lockgen::Times::new() }; 5];
static WAITED: [lockgen::Times; 5] = [const { lockgen::Times::new() }; 5];
/// Batches of a pass that found their candidates again because the mappings had changed.
static FOUND_AGAIN: AtomicU64 = AtomicU64::new(0);

enum Guard {
    Read(RwLockReadGuard<'static, Vm>),
    Write(RwLockWriteGuard<'static, Vm>),
}

/// The lock taken by a timed path: to read with `XH_MEM_VM_SHORT_LOCK=1` (or to write
/// when `exclusive`), else to write. Reads only.
struct Look {
    guard: Guard,
    who: Who,
    since: Option<std::time::Instant>,
}

impl std::ops::Deref for Look {
    type Target = Vm;
    fn deref(&self) -> &Vm {
        match &self.guard {
            Guard::Read(g) => g,
            Guard::Write(g) => g,
        }
    }
}

impl Drop for Look {
    fn drop(&mut self) {
        if let Some(t) = self.since
            && self.who != Who::Query
        {
            HELD[self.who as usize].add(t.elapsed().as_nanos() as u64);
        }
    }
}

fn look_as(who: Who, exclusive: bool) -> Look {
    let asked = times_on().then(std::time::Instant::now);
    let guard = if short_lock() && !exclusive {
        Guard::Read(VM.read().unwrap_or_else(|e| e.into_inner()))
    } else {
        Guard::Write(vm())
    };
    let since = asked.map(|t| {
        let now = std::time::Instant::now();
        WAITED[who as usize].add(now.duration_since(t).as_nanos() as u64);
        now
    });
    Look { guard, who, since }
}

fn look(who: Who) -> Look {
    look_as(who, false)
}

/// The lock for a question that never waits (fault reports, `pool_of`): `None` while it
/// is held to write (and, without `XH_MEM_VM_SHORT_LOCK=1`, while held at all).
fn try_look() -> Option<Look> {
    let guard = if short_lock() {
        Guard::Read(VM.try_read().ok()?)
    } else {
        Guard::Write(VM.try_write().ok()?)
    };
    Some(Look {
        guard,
        who: Who::Query,
        since: None,
    })
}

/// With `XH_MEM_VM_TIMES=1`: the lock's times since the last call, one line; else `None`.
/// Also the file-backed refills by who asked (`filed::refill_times`).
pub fn times_line() -> Option<String> {
    use std::fmt::Write as _;
    if !times_on() {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut out = format!(
        "[xhost] memory manager lock (since the last line; XH_MEM_VM_SHORT_LOCK={}):",
        u8::from(short_lock())
    );
    for (i, name) in WHO.iter().enumerate() {
        let (ht, hl, hn) = HELD[i].take();
        let (wt, wl, wn) = WAITED[i].take();
        if i == Who::Query as usize {
            let _ = write!(
                out,
                " {name}: waited {:.1} ms in all, longest {:.2} ms, {wn} asked;",
                ms(wt),
                ms(wl)
            );
        } else if hn != 0 || wn != 0 {
            let _ = write!(
                out,
                " {name}: held {:.1} ms in all, longest {:.2} ms, {hn} times (waited {:.1} ms);",
                ms(ht),
                ms(hl),
                ms(wt)
            );
        }
    }
    let _ = write!(
        out,
        " batches that found their pages again (mappings changed): {}; {}",
        FOUND_AGAIN.swap(0, Ordering::Relaxed),
        super::filed::refill_times()
    );
    Some(out)
}

/// `sync_modules` under the write lock (a question that met an address in no allocation).
fn sync_modules_now() {
    vm().sync_modules();
}

impl Vm {
    fn base_of(&self, addr: usize) -> Option<usize> {
        let (&b, a) = self.allocs.range(..=addr).next_back()?;
        (addr < a.end()).then_some(b)
    }

    /// The allocation containing `addr`, registering loaded images on a miss.
    fn find(&mut self, addr: usize) -> Option<&mut Alloc> {
        let b = match self.base_of(addr) {
            Some(b) => b,
            None => {
                self.sync_modules();
                self.base_of(addr)?
            }
        };
        self.allocs.get_mut(&b)
    }

    fn sync_modules(&mut self) {
        for m in module::all() {
            if self.allocs.contains_key(&m.base) || self.overlaps(m.base, m.base + m.size) {
                continue;
            }
            self.allocs.insert(m.base, Alloc::image(&m));
        }
    }

    fn overlaps(&self, start: usize, end: usize) -> bool {
        if let Some((_, a)) = self.allocs.range(..start).next_back()
            && a.end() > start
        {
            return true;
        }
        self.allocs.range(start..end).next().is_some()
    }
}

/// Range `[page_down(addr), page_up(addr+size))`, or ERROR_INVALID_PARAMETER.
fn page_range(addr: usize, size: usize) -> Result<(usize, usize)> {
    if size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let end = addr
        .checked_add(size)
        .and_then(page_up)
        .ok_or(ERROR_INVALID_PARAMETER)?;
    Ok((page_down(addr), end))
}

// ---------------------------------------------------------------------------
// Public API

/// Options of a reservation beyond Win32's.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReserveOpts {
    pub placement: Placement,
    pub placeholder: bool,
    pub xflags: u64,
}

/// Reserve address space (no memory). `addr` (rounded down to 64 KiB) must be
/// entirely free, or `None` to let the manager choose. Returns the base.
pub fn reserve(
    addr: Option<usize>,
    size: usize,
    protect: u32,
    opts: &ReserveOpts,
) -> Result<usize> {
    if size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut vm = vm();
    let (base, len) = match addr {
        Some(a) => {
            let base = a & !(GRANULARITY - 1);
            let end = a
                .checked_add(size)
                .and_then(page_up)
                .ok_or(ERROR_INVALID_PARAMETER)?;
            if base == 0 || end > USER_MAX {
                return Err(ERROR_INVALID_ADDRESS);
            }
            if vm.overlaps(base, end) {
                return Err(ERROR_INVALID_ADDRESS);
            }
            vm.sync_modules();
            if vm.overlaps(base, end) || !unsafe { map_exact(base, end - base) } {
                return Err(ERROR_INVALID_ADDRESS);
            }
            (base, end - base)
        }
        None => {
            let len = page_up(size).ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
            if len >= USER_MAX {
                return Err(ERROR_NOT_ENOUGH_MEMORY);
            }
            let base =
                unsafe { map_anywhere(len, &opts.placement) }.ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
            (base, len)
        }
    };
    let mut a = Alloc::new(base, len, protect, Kind::Private, RESERVED);
    a.placeholder = opts.placeholder;
    a.xflags = opts.xflags;
    vm.allocs.insert(base, a);
    Ok(base)
}

/// Commit pages of an existing reservation with a parsed protection (see `parse_protect`).
/// Newly committed pages read zero; committed ones keep their contents and get the protection.
pub fn commit_parsed(addr: usize, size: usize, win: u32, host: i32) -> Result<usize> {
    op(OP_COMMIT, addr, size);
    let (start, end) = page_range(addr, size)?;
    let mut vm = vm();
    let a = vm.find(start).ok_or(ERROR_INVALID_ADDRESS)?;
    if a.kind != Kind::Private || !a.contains(start, end) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if unsafe { host_protect(start, end - start, host) } != 0 {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    a.modify(start, end, |st| {
        st.commit = true;
        st.prot = win;
    });
    Ok(start)
}

/// Commit with a Windows protection value.
#[allow(dead_code)] // internal API for other families
pub fn commit(addr: usize, size: usize, protect: u32) -> Result<usize> {
    let (win, host) = parse_protect(protect)?;
    commit_parsed(addr, size, win, host)
}

/// Decommit: contents are discarded and later commits read zero.
/// `size == 0` decommits the whole allocation (then `addr` must be its base).
pub fn decommit(addr: usize, size: usize) -> Result<()> {
    op(OP_DECOMMIT, addr, size);
    let mut vm = vm();
    let a = vm.find(addr).ok_or(ERROR_INVALID_ADDRESS)?;
    if a.kind != Kind::Private {
        return Err(ERROR_INVALID_ADDRESS);
    }
    let (start, end) = if size == 0 {
        if addr != a.base {
            return Err(ERROR_INVALID_ADDRESS);
        }
        (a.base, a.end())
    } else {
        page_range(addr, size)?
    };
    page16("decommit", start, end, 0);
    if !a.contains(start, end) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if !unsafe { wipe(start, end - start) } {
        return Err(ERROR_INVALID_ADDRESS);
    }
    a.assign(start, end, RESERVED);
    Ok(())
}

/// Release a whole allocation; `addr` must be its base.
pub fn release(addr: usize) -> Result<()> {
    let mut vm = vm();
    match vm.allocs.get(&addr) {
        Some(a) if a.kind == Kind::Private => {
            let a = vm.allocs.remove(&addr).unwrap();
            if lockgen::touches_phys(a.segs.values().map(|seg| seg.st.phys), None) {
                phys_changed();
            }
            op(OP_RELEASE, a.base, a.size);
            unsafe { munmap(a.base, a.size) };
            Ok(())
        }
        _ => Err(ERROR_INVALID_ADDRESS),
    }
}

/// MEM_RESET: the contents of committed pages are no longer needed.
pub fn reset(addr: usize, size: usize) -> Result<usize> {
    op(OP_RESET, addr, size);
    let (start, end) = page_range(addr, size)?;
    page16("reset", start, end, 0);
    let mut vm = vm();
    let a = vm.find(start).ok_or(ERROR_INVALID_ADDRESS)?;
    if a.kind != Kind::Private || !a.contains(start, end) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // Only private pages: physical pages are shared and must keep their contents.
    let ranges: Vec<(usize, usize)> = {
        let (s0, _) = a.seg_at(start);
        a.segs
            .range(s0..end)
            .filter(|(_, s)| {
                s.st.commit && s.st.phys.is_none() && s.st.prot & 0xff != PAGE_NOACCESS
            })
            .map(|(&s, seg)| (s.max(start), seg.end.min(end)))
            .collect()
    };
    // `XH_MEM_RESET=0` (an experiment): the hint is not passed on. `=16k`: only
    // the whole 16 KiB hardware pages inside each range are named (this process
    // has 4 KiB pages under Rosetta: if the kernel widens a range to hardware
    // pages, a reset frees what lies beside it). `XH_MEM_WATCH=1` says the first
    // calls and counts them.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("XH_MEM_RESET").as_deref() {
        Ok("0") => 0,
        Ok("16k") => 2,
        _ => 1,
    });
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if (n < 12 || n.is_power_of_two()) && std::env::var("XH_MEM_WATCH").is_ok_and(|v| v == "1") {
        let bytes: usize = ranges.iter().map(|(s, e)| e - s).sum();
        let ragged = ranges
            .iter()
            .filter(|(s, e)| s % 0x4000 != 0 || e % 0x4000 != 0)
            .count();
        eprintln!(
            "[xhost] XH_MEM_WATCH MEM_RESET #{n} at {addr:#x} +{size:#x}: {} ranges, {bytes:#x} bytes, {ragged} not on 16 KiB bounds (mode {mode}) at {} ms",
            ranges.len(),
            now_ms()
        );
    }
    for (s, e) in ranges {
        let (s, e) = match mode {
            0 => continue,
            2 => (s.next_multiple_of(0x4000), e & !0x3fff),
            _ => (s, e),
        };
        if s < e {
            super::pin::before_give_back(s, e - s);
            unsafe { libc::madvise(s as *mut libc::c_void, e - s, libc::MADV_FREE) };
        }
    }
    Ok(start)
}

/// Change the protection of committed pages; returns the old protection of the first page.
pub fn protect(addr: usize, size: usize, new: u32) -> Result<u32> {
    op(OP_PROTECT | (new as u64 & 0xffff) << 8, addr, size);
    let (win, host) = parse_protect(new)?;
    let (start, end) = page_range(addr, size)?;
    page16("protect", start, end, new);
    let mut vm = vm();
    if let Some(a) = vm.find(start) {
        if !a.contains(start, end) || !a.all(start, end, |st| st.commit) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let old = a.seg_at(start).1.st.prot;
        if unsafe { host_protect(start, end - start, host) } != 0 {
            return Err(ERROR_INVALID_ADDRESS);
        }
        a.modify(start, end, |st| st.prot = win);
        return Ok(old);
    }
    // Memory nobody here tracks (host heap, stacks): must be mapped throughout and
    // not cross into a tracked allocation.
    if vm.allocs.range(start..end).next().is_some() {
        return Err(ERROR_INVALID_ADDRESS);
    }
    drop(vm);
    let (_, mut e, p0) = host_region(start)
        .filter(|r| r.0 <= start)
        .ok_or(ERROR_INVALID_ADDRESS)?;
    while e < end {
        match host_region(e) {
            Some((s, e2, _)) if s == e => e = e2,
            _ => return Err(ERROR_INVALID_ADDRESS),
        }
    }
    if unsafe { host_protect(start, end - start, host) } != 0 {
        return Err(ERROR_INVALID_ADDRESS);
    }
    Ok(win_of_host(p0))
}

/// What VirtualQuery reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Info {
    pub base: usize,
    pub alloc_base: usize,
    pub alloc_protect: u32,
    pub size: usize,
    pub state: u32,
    pub protect: u32,
    pub typ: u32,
    /// xmem flags of the allocation (0 for others).
    pub xflags: u64,
    /// Tracked by this manager (or an image), not only known from the host map.
    pub tracked: bool,
}

pub fn query(addr: usize) -> Result<Info> {
    if addr > MAX_APP_ADDRESS {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let p = page_down(addr);
    let mut vm = vm();
    if let Some(a) = vm.find(p) {
        let (_, seg) = a.seg_at(p);
        return Ok(Info {
            base: p,
            alloc_base: a.base,
            alloc_protect: a.protect,
            size: seg.end - p,
            state: if seg.st.commit {
                MEM_COMMIT
            } else {
                MEM_RESERVE
            },
            protect: if seg.st.commit { seg.st.prot } else { 0 },
            typ: if a.kind == Kind::Image {
                MEM_IMAGE
            } else {
                MEM_PRIVATE
            },
            xflags: a.xflags,
            tracked: true,
        });
    }
    let next_tracked = vm
        .allocs
        .range(p..)
        .next()
        .map(|(&b, _)| b)
        .unwrap_or(USER_MAX);
    drop(vm);
    let limit = next_tracked.min(USER_MAX);
    match host_region(p) {
        Some((s, e, prot)) if s <= p => Ok(Info {
            base: p,
            alloc_base: s,
            alloc_protect: win_of_host(prot),
            size: e.min(limit) - p,
            state: if prot == 0 { MEM_RESERVE } else { MEM_COMMIT },
            protect: if prot == 0 { 0 } else { win_of_host(prot) },
            typ: MEM_PRIVATE,
            xflags: 0,
            tracked: false,
        }),
        r => {
            let end = r.map(|r| r.0).unwrap_or(USER_MAX).min(limit);
            Ok(Info {
                base: p,
                size: end.saturating_sub(p).max(PAGE),
                state: MEM_FREE,
                protect: PAGE_NOACCESS,
                ..Default::default()
            })
        }
    }
}

/// Map pool pages (`src` = host address in the pool) at `addr`, or unmap (`src` None)
/// back to reserved. `[addr, addr+len)` must be page-aligned, inside one private
/// allocation, and hold only reserved pages or other physical mappings.
pub fn map_physical(addr: usize, len: usize, src: Option<usize>) -> Result<()> {
    map_physical_locked(&mut vm(), addr, len, src)
}

fn map_physical_locked(vm: &mut Vm, addr: usize, len: usize, src: Option<usize>) -> Result<()> {
    op(if src.is_some() { OP_MAP } else { OP_UNMAP }, addr, len);
    if addr % PAGE != 0 || len % PAGE != 0 || len == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let end = addr.checked_add(len).ok_or(ERROR_INVALID_PARAMETER)?;
    let a = vm.find(addr).ok_or(ERROR_INVALID_ADDRESS)?;
    if a.kind != Kind::Private || !a.contains(addr, end) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if !a.all(addr, end, |st| !st.commit || st.phys.is_some()) {
        static ONCE: AtomicBool = AtomicBool::new(false);
        stub_once(
            &ONCE,
            "XMemMapPhysicalPages over committed (non-physical) memory: refused",
        );
        return Err(ERROR_INVALID_ADDRESS);
    }
    note_mapped(addr, len, src.unwrap_or(0));
    match src {
        Some(src) => {
            if !unsafe { alias(addr, src, len) } {
                return Err(ERROR_NOT_ENOUGH_MEMORY);
            }
            a.assign(
                addr,
                end,
                PState {
                    commit: true,
                    prot: PAGE_READWRITE,
                    phys: Some(src),
                },
            );
            // (`filed.rs`: pool pages shown at a new address were committed for something new.)
            super::filed::mapped(src, len);
        }
        None => {
            if !unsafe { wipe(addr, len) } {
                return Err(ERROR_INVALID_ADDRESS);
            }
            a.assign(addr, end, RESERVED);
        }
    }
    Ok(())
}

/// `f` over title memory `[at, at+len)` read where it is, with this module's lock
/// held to READ for as long as `f` runs (`XH_MEM_VM_SHORT_LOCK=1` only; agent
/// `overlap`, the in-place texture look). What it rests on:
/// - every change that can make title memory unreadable (unmap, decommit, `wipe`,
///   a change of protection, a physical mapping or unmapping, the zero-page pass)
///   takes this lock to WRITE, so none runs while `f` does;
/// - the passes that hold it to read beside `f` (the file-backed give-back,
///   `replace_quiet`, and the free-list drop, `drop_free_pages`) replace a view's
///   pages in one kernel call each (a fixed mapping of the pool slice, then a remap
///   over the view): the view stays mapped and readable throughout; what `f` reads
///   may become zeros, as a kernel copy taken at that moment would;
/// - readability is the manager's own state, read under the lock: one allocation,
///   every segment committed and not inaccessible (a readable guest page makes its
///   whole host page readable: `host_protect`).
///
/// `f` must not ask this module anything (the read side is not taken twice: a
/// writer waiting between would deadlock both), and what is to be asked first
/// (`filed::ensure`) is asked by the caller before. `Err`: why not, and `f` did not
/// run (the lock off, memory this module does not manage, or not all readable).
pub fn with_readable<R>(
    at: usize,
    len: usize,
    f: impl FnOnce(&[u8]) -> R,
) -> std::result::Result<R, &'static str> {
    if !short_lock() {
        return Err("short lock off");
    }
    let end = at.checked_add(len).filter(|_| len != 0).ok_or("empty")?;
    let vm = look(Who::Query);
    let Some(b) = vm.base_of(at) else {
        return Err("unmanaged");
    };
    let a = &vm.allocs[&b];
    if !(a.contains(at, end) && a.all(at, end, seg_readable)) {
        return Err("not readable");
    }
    // SAFETY: committed, readable memory of one managed allocation, which nothing
    // can unmap or protect while the lock is held (above).
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let r = f(bytes);
    drop(vm);
    Ok(r)
}

/// Whether all of `[addr, addr+len)` is committed, readable memory of one
/// allocation this module manages (a check before a plain read of title
/// memory by the host).
pub fn readable(addr: usize, len: usize) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let vm = look(Who::Query);
    let Some(b) = vm.base_of(addr) else {
        return false;
    };
    let a = &vm.allocs[&b];
    a.contains(addr, end) && a.all(addr, end, |st| st.commit && st.prot & 0xFF != PAGE_NOACCESS)
}

/// The latest physical-page mappings and unmappings (`XMemMapPhysicalPages`
/// and the aliasing copies): when (milliseconds since the first), where,
/// how long, and the pool address shown there (0: unmapped). For the report
/// of a fault in the title ([`page_report`]): pool pages that are shown at
/// one address, unmapped and shown at another keep whatever a GPU buffer
/// made over the first address still writes into them.
static MAPPED: Mutex<std::collections::VecDeque<(u32, usize, usize, usize)>> =
    Mutex::new(std::collections::VecDeque::new());

/// Milliseconds since this module's clock started (its first use).
pub fn now_ms() -> u32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u32
}

fn note_mapped(addr: usize, len: usize, src: usize) {
    let mut mapped = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    if mapped.len() >= 1 << 20 {
        mapped.pop_front();
    }
    mapped.push_back((now_ms(), addr, len, src));
}

/// For a fatal-fault report: whether `addr` shows physical (pool) pages now.
/// Never waits: `false` while the service's lock is held.
pub fn is_physical(addr: usize) -> bool {
    let Some(vm) = try_look() else { return false };
    let Some(b) = vm.base_of(addr) else {
        return false;
    };
    vm.allocs[&b].seg_at(addr).1.st.phys.is_some()
}

/// For a fatal-fault report: what kind of memory `addr` is, the pool pages
/// it shows if it is mapped physical memory, and the history of those pages
/// and of that address. Also returns the other addresses the same bytes
/// were shown at before (newest first, at most eight).
pub fn page_report(addr: usize) -> (String, Vec<usize>) {
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut former = Vec::new();
    let Some(vm) = try_look() else {
        return (out, former);
    };
    let Some(b) = vm.base_of(addr) else {
        return (out, former);
    };
    let a = &vm.allocs[&b];
    let (s, seg) = a.seg_at(addr);
    let phys = seg.st.phys.map(|p| p + (addr - s));
    let _ = writeln!(
        out,
        "[xhost] {addr:#x} lies in a {:?} allocation at {:#x} of {:#x} bytes, segment from {s:#x} to {:#x} (commit {}, {})",
        a.kind,
        a.base,
        a.size,
        seg.end,
        seg.st.commit,
        match phys {
            Some(p) => format!("physical pages: pool address {p:#x}"),
            None => "not physical pages".to_string(),
        }
    );
    drop(vm);
    let Ok(mapped) = MAPPED.try_lock() else {
        return (out, former);
    };
    let _ = writeln!(
        out,
        "[xhost]   physical mappings kept: {} (now {} ms)",
        mapped.len(),
        now_ms()
    );
    let mut said = 0;
    for &(ms, at, len, src) in mapped.iter().rev() {
        let here = addr >= at && addr < at + len;
        let same = phys.is_some_and(|p| src != 0 && p >= src && p < src + len);
        if !here && !same {
            continue;
        }
        if said < 24 {
            let _ = writeln!(
                out,
                "[xhost]   at {ms} ms: {at:#x} +{len:#x} {}{}",
                if src == 0 {
                    "unmapped".to_string()
                } else {
                    format!("shows pool {src:#x}")
                },
                match (here, same) {
                    (true, true) => " (this address, these pages)",
                    (true, false) => " (this address, other pages)",
                    _ => " (THESE PAGES at another address)",
                }
            );
        }
        said += 1;
        if same && !here && former.len() < 8 {
            let other = at + (phys.unwrap_or(0) - src);
            if !former.contains(&other) {
                former.push(other);
            }
        }
    }
    if said > 24 {
        let _ = writeln!(out, "[xhost]   ({said} in all)");
    }
    (out, former)
}

/// The pool address the title address `addr` shows now, if it is mapped physical memory.
pub fn pool_of(addr: usize) -> Option<usize> {
    let vm = try_look()?;
    let b = vm.base_of(addr)?;
    let a = &vm.allocs[&b];
    let (s, seg) = a.seg_at(addr);
    seg.st.phys.map(|p| p + (addr - s))
}

/// For diagnostics: the title addresses the pool address `pool` was shown at,
/// newest first (some may show other pages since), at most six.
pub fn shown_at(pool: usize) -> Vec<usize> {
    let Ok(mapped) = MAPPED.try_lock() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &(_, at, len, src) in mapped.iter().rev() {
        if src != 0 && pool >= src && pool < src + len {
            let a = at + (pool - src);
            if !out.contains(&a) {
                out.push(a);
                if out.len() == 6 {
                    break;
                }
            }
        }
    }
    out
}

/// For diagnostics: the pool address `[addr, addr+len)` begins to show, if it is
/// mapped physical memory, and every other range of title memory that shows any
/// of the same pool pages now (address, length, pool address), at most `most`.
pub fn other_views(
    addr: usize,
    len: usize,
    most: usize,
) -> (Option<usize>, Vec<(usize, usize, usize)>) {
    let Some(vm) = try_look() else {
        return (None, Vec::new());
    };
    let Some(b) = vm.base_of(addr) else {
        return (None, Vec::new());
    };
    // The pool ranges the range shows.
    let mut mine: Vec<(usize, usize, usize)> = Vec::new();
    {
        let a = &vm.allocs[&b];
        let (s0, _) = a.seg_at(addr);
        for (&s, seg) in a.segs.range(s0..addr.saturating_add(len).min(a.end())) {
            if let Some(p) = seg.st.phys {
                let (lo, hi) = (s.max(addr), seg.end.min(addr + len));
                if lo < hi {
                    mine.push((p + (lo - s), p + (hi - s), lo));
                }
            }
        }
    }
    let first = mine.first().map(|m| m.0);
    let mut others = Vec::new();
    if mine.is_empty() {
        return (first, others);
    }
    'all: for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            let Some(p) = seg.st.phys else { continue };
            let n = seg.end - s;
            for &(lo, hi, at) in &mine {
                if p < hi && lo < p + n {
                    let from = lo.max(p);
                    let shown_at = s + (from - p);
                    if shown_at != at + (from - lo) {
                        others.push((shown_at, hi.min(p + n) - from, from));
                        if others.len() >= most {
                            break 'all;
                        }
                    }
                }
            }
        }
    }
    (first, others)
}

/// Every range of title memory that shows bytes `[lo, lo + len)` of the pool now
/// (address, bytes), in address order: where the title sees what a write into the
/// pool (the storage layer filling physical pages) put there.
pub fn views_of_pool(lo: usize, len: usize) -> Vec<(usize, usize)> {
    let hi = lo.saturating_add(len);
    let vm = vm();
    let mut out = Vec::new();
    for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            let Some(p) = seg.st.phys else { continue };
            let n = seg.end - s;
            if p < hi && lo < p + n {
                let from = lo.max(p);
                out.push((s + (from - p), hi.min(p + n) - from));
            }
        }
    }
    out.sort_unstable();
    out
}

/// [`views_of_pool`] for several ranges of the pool (start, bytes) in one pass over
/// the mappings: the storage layer's writes of the last moments, asked about together
/// (asked one by one, each pass under this module's lock, they held up the title's own
/// mapping calls until the world never left its loading screen).
pub fn views_of_pool_many(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.1 != 0)
        .map(|&(lo, len)| (lo, lo.saturating_add(len)))
        .collect();
    sorted.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (lo, hi) in sorted {
        match joined.last_mut() {
            Some((_, end)) if lo <= *end => *end = (*end).max(hi),
            _ => joined.push((lo, hi)),
        }
    }
    let mut out = Vec::new();
    if joined.is_empty() {
        return out;
    }
    let vm = vm();
    for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            let Some(p) = seg.st.phys else { continue };
            let n = seg.end - s;
            let mut i = joined.partition_point(|&(_, hi)| hi <= p);
            while let Some(&(lo, hi)) = joined.get(i) {
                if lo >= p + n {
                    break;
                }
                let from = lo.max(p);
                out.push((s + (from - p), hi.min(p + n) - from));
                i += 1;
            }
        }
    }
    out
}

/// For diagnostics: the allocations that overlap `[lo, hi)`, a line each (base,
/// size, kind, whether a placeholder, xmem flags, and how many of its bytes are
/// reserved, committed private memory, and physical pages), and the gaps.
pub fn describe_range(lo: usize, hi: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let Some(vm) = try_look() else { return out };
    let mut at = lo;
    let first = vm
        .allocs
        .range(..=lo)
        .next_back()
        .filter(|(_, a)| a.end() > lo)
        .map_or(lo, |(&b, _)| b);
    for (_, a) in vm.allocs.range(first..hi) {
        if a.base > at {
            let _ = writeln!(
                out,
                "[xhost]   {at:#x}..{:#x} not an allocation ({:#x} bytes)",
                a.base,
                a.base - at
            );
        }
        let (mut reserved, mut private, mut physical) = (0usize, 0usize, 0usize);
        for (&s, seg) in &a.segs {
            let n = seg.end - s;
            match (seg.st.commit, seg.st.phys.is_some()) {
                (false, _) => reserved += n,
                (true, false) => private += n,
                (true, true) => physical += n,
            }
        }
        let _ = writeln!(
            out,
            "[xhost]   {:#x}..{:#x} ({:#x} bytes) {:?}{} xflags {:#x} protect {:#x}: reserved {reserved:#x}, private {private:#x}, physical {physical:#x}, {} segments",
            a.base,
            a.end(),
            a.size,
            a.kind,
            if a.placeholder { " placeholder" } else { "" },
            a.xflags,
            a.protect,
            a.segs.len()
        );
        at = a.end();
    }
    if at < hi {
        let _ = writeln!(out, "[xhost]   {at:#x}..{hi:#x} not an allocation");
    }
    out
}

/// For the memory census (`census.rs`): the committed segments as (start,
/// end, xmem flags of their allocation, whether an image, whether they show
/// physical pages), in address order.
pub fn census_ranges() -> Vec<(usize, usize, u64, bool, bool)> {
    let vm = look(Who::Census);
    let mut out = Vec::with_capacity(vm.allocs.len() * 2);
    for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            if seg.st.commit {
                out.push((
                    s,
                    seg.end,
                    a.xflags,
                    a.kind == Kind::Image,
                    seg.st.phys.is_some(),
                ));
            }
        }
    }
    out
}

/// For the owner census (`owners.rs`): the committed segments that show physical
/// pages as (title start, end, pool address), and the other committed segments
/// (private memory, images) as (start, end), each in address order.
pub fn owner_maps() -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let vm = look(Who::Census);
    let (mut physical, mut private) = (Vec::new(), Vec::new());
    for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            if !seg.st.commit {
                continue;
            }
            match seg.st.phys {
                Some(p) => physical.push((s, seg.end, p)),
                None => private.push((s, seg.end)),
            }
        }
    }
    (physical, private)
}

/// What [`drop_zero_pages`] did: 64 KiB pool pages looked at, never touched
/// (left), holding data (left), all zero and given back.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroPass {
    pub looked: usize,
    pub untouched: usize,
    pub data: usize,
    pub dropped: usize,
    /// Of those dropped, how many had been given back by an earlier pass
    /// (something wrote them again since: the title, or the GPU through a
    /// buffer over that memory).
    pub again: usize,
}

/// Pool pages [`drop_zero_pages`] has given back, to tell pages written again.
static GIVEN_BACK: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Give back the physical pages under the title ranges `ranges` that hold only
/// zeros (`zeros.rs`, `XH_MEM_DROP_ZERO_TARGETS`): the pool slice gets fresh
/// memory (which reads zero, as the page did) and every title address that
/// shows the page is mapped to the fresh slice again, as `phys::free` and
/// `map_physical` do. Only whole 64 KiB pages of read-write physical mappings;
/// pages never touched are not read (they cost nothing). Under the manager's
/// lock, so no mapping changes meanwhile.
/// shortcut: a title thread writing the page between the zero check and the
/// remap (microseconds) loses that write; meant for memory the title's own
/// code does not write (under host-only render targets, depth buffers and
/// unordered textures, which live in Metal).
pub fn drop_zero_pages(ranges: &[(usize, usize)]) -> ZeroPass {
    use super::phys::PAGE64K;
    let mut out = ZeroPass::default();
    // Physical mappings: title start, end, pool address, protection.
    fn maps(vm: &Vm) -> Vec<(usize, usize, usize, u32)> {
        let mut v = Vec::new();
        for a in vm.allocs.values() {
            for (&s, seg) in &a.segs {
                if seg.st.commit
                    && let Some(p) = seg.st.phys
                {
                    v.push((s, seg.end, p, seg.st.prot));
                }
            }
        }
        v
    }
    fn zero(q: usize) -> bool {
        // SAFETY: a pool slice: the pool stays mapped read-write for the process's life.
        let words = unsafe { std::slice::from_raw_parts(q as *const u64, PAGE64K / 8) };
        words.iter().all(|&w| w == 0)
    }
    // 1. (locked, cheap) the pool pages AND private committed RW pages under the ranges.
    let mut pages = std::collections::BTreeSet::new();
    let mut priv_pages = std::collections::BTreeSet::new();
    {
        let v = look_as(Who::Zero, true);
        let by_title = maps(&v);
        let mut priv_segs: Vec<(usize, usize, u32)> = Vec::new();
        for a in v.allocs.values() {
            for (&s, seg) in &a.segs {
                if seg.st.commit && seg.st.phys.is_none() && seg.st.prot & 0xff == PAGE_READWRITE {
                    priv_segs.push((s, seg.end, seg.st.prot));
                }
            }
        }
        priv_segs.sort_unstable();
        for &(s, e) in ranges {
            let mut at = s.div_ceil(PAGE64K) * PAGE64K;
            while at + PAGE64K <= e {
                let i = by_title.partition_point(|m| m.0 <= at);
                if let Some(&(ms, me, p, prot)) = i.checked_sub(1).map(|i| &by_title[i])
                    && at + PAGE64K <= me
                    && prot & 0xff == PAGE_READWRITE
                {
                    let q = p + (at - ms);
                    if q % PAGE64K == 0 {
                        pages.insert(q);
                    }
                } else {
                    let j = priv_segs.partition_point(|m| m.0 <= at);
                    if let Some(&(_, me, _)) = j.checked_sub(1).map(|j| &priv_segs[j])
                        && at + PAGE64K <= me
                    {
                        priv_pages.insert(at);
                    }
                }
                at += PAGE64K;
            }
        }
    }
    // 2. (unlocked: reads, maybe of compressed pages) which hold only zeros.
    let host_page = 16384usize.max(unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize);
    let n = PAGE64K / host_page;
    let mut zeros = Vec::new();
    for q in pages {
        out.looked += 1;
        let mut vec = [0u8; 16];
        // SAFETY: `vec` has a byte for each host page of the 64 KiB page.
        let ok =
            unsafe { libc::mincore(q as *const libc::c_void, PAGE64K, vec.as_mut_ptr().cast()) }
                == 0;
        if ok && vec[..n].iter().all(|&v| v & (0x1 | 0x20) == 0) {
            out.untouched += 1;
        } else if zero(q) {
            zeros.push(q);
        } else {
            out.data += 1;
        }
    }
    // 2b. Filter private committed pages with `mincore` unlocked (cannot fault),
    // then verify and reclaim all-zero pages under `vm()` in small 256-page batches
    // so no concurrent unmap/decommit/protect can race our read.
    let mut priv_touched = Vec::new();
    for at in priv_pages {
        out.looked += 1;
        let mut vec = [0u8; 16];
        // SAFETY: `mincore` safely returns ENOMEM if unmapped concurrently.
        let ok =
            unsafe { libc::mincore(at as *const libc::c_void, PAGE64K, vec.as_mut_ptr().cast()) }
                == 0;
        if ok && vec[..n].iter().all(|&v| v & (0x1 | 0x20) == 0) {
            out.untouched += 1;
        } else if ok {
            priv_touched.push(at);
        }
    }
    for chunk in priv_touched.chunks(256) {
        let v = look_as(Who::Zero, true);
        for &at in chunk {
            let valid = v
                .allocs
                .range(..=at)
                .next_back()
                .and_then(|(_, a)| a.segs.range(..=at).next_back())
                .is_some_and(|(_, seg)| {
                    seg.end >= at + PAGE64K
                        && seg.st.commit
                        && seg.st.phys.is_none()
                        && seg.st.prot & 0xff == PAGE_READWRITE
                });
            if !valid {
                continue;
            }
            if !zero(at) {
                out.data += 1;
                continue;
            }
            // SAFETY: `at..at+PAGE64K` is verified committed RW private memory under `vm()` lock.
            if unsafe { mmap_anon(at, PAGE64K, libc::PROT_READ | libc::PROT_WRITE, true) }
                != Some(at)
            {
                continue;
            }
            mapping_replaced(at, PAGE64K);
            op(OP_ZERO_DROP, at, PAGE64K);
            let noted = super::zeros::given(at);
            out.dropped += 1;
            if !GIVEN_BACK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .insert(at)
            {
                out.again += 1;
                super::zeros::again(noted);
            }
        }
    }
    if zeros.is_empty() {
        return out;
    }
    // 3. (locked) check again, and give each back with all its views shown again.
    let vm = look_as(Who::Zero, true);
    let mut by_pool: Vec<(usize, usize, usize, u32)> = maps(&vm)
        .into_iter()
        .map(|(s, e, p, prot)| (p, p + (e - s), s, prot))
        .collect();
    by_pool.sort_unstable();
    let longest = by_pool.iter().map(|&(p, e, _, _)| e - p).max().unwrap_or(0);
    for q in zeros {
        let lo = by_pool.partition_point(|m| m.0 + longest <= q);
        let views: Vec<(usize, u32)> = by_pool[lo..]
            .iter()
            .take_while(|m| m.0 <= q)
            .filter(|m| q < m.1)
            .map(|m| (m.2 + (q - m.0), m.3))
            .collect();
        if views.is_empty()
            || views.iter().any(|&(_, prot)| prot & 0xff != PAGE_READWRITE)
            || !zero(q)
        {
            out.data += 1;
            continue;
        }
        // SAFETY: replaces the pool's slice q (64 KiB, ours) with fresh memory.
        if unsafe { mmap_anon(q, PAGE64K, libc::PROT_READ | libc::PROT_WRITE, true) } != Some(q) {
            continue;
        }
        let mut noted = 0;
        for &(view, _) in &views {
            // SAFETY: a title view of q, read-write physical memory, shown again.
            unsafe { alias(view, q, PAGE64K) };
            mapping_replaced(view, PAGE64K);
            op(OP_ZERO_DROP, view, PAGE64K);
            // (`XH_MEM_TOUCH=1`: what the host noted on the view since it was last
            // given back; `XH_MEM_ZERO_WATCH=1`: read-only until its first CPU write,
            // which is counted with its pc: `zeros::write_fault`.)
            noted |= super::zeros::given(view);
        }
        out.dropped += 1;
        if !GIVEN_BACK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(q)
        {
            out.again += 1;
            super::zeros::again(noted);
        }
    }
    out
}

/// What [`drop_free_pages`] did, in 64 KiB pool pages: shown in a page pool only;
/// of those never touched (nothing to give back), seen so for the first time
/// (left for the next pass), under a range the backend names (left), given back,
/// and of those given back how many were resident and how many had been given
/// back before (used and released again since).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreePass {
    pub single: usize,
    pub untouched: usize,
    pub first_seen: usize,
    pub refused: usize,
    pub dropped: usize,
    pub dropped_resident: usize,
    pub again: usize,
}

/// Pool pages found shown in a page pool only at the last pass, and pages given back so far.
static FREE_SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
static FREE_GIVEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// The pool pages (64 KiB) that exactly one title mapping shows, with that view,
/// for the views that lie in `pools`.
fn shown_once_in(vm: &Vm, pools: &[(usize, usize)]) -> Vec<(usize, usize)> {
    super::owners::shown_once(&phys_maps(vm), pools)
}

/// (start in the pool, end, title address) of every committed mapping of pool pages.
fn phys_maps(vm: &Vm) -> Vec<(usize, usize, usize)> {
    let mut maps: Vec<(usize, usize, usize)> = Vec::new();
    for a in vm.allocs.values() {
        for (&s, seg) in &a.segs {
            if seg.st.commit
                && let Some(p) = seg.st.phys
            {
                maps.push((p, p + (seg.end - s), s));
            }
        }
    }
    maps
}

/// Give back the pool pages that are shown in one of `pools` only (`freed.rs`,
/// `XH_MEM_DROP_FREE_PAGES`: the title's registered page pools show every page
/// of its streaming pool for good, and a page with no other view is on the
/// title's free list). Each gets fresh memory under its pool slice and is shown
/// again where it was, as `drop_zero_pages` does for a zero page, whatever it
/// held. A page is given back only at the second pass in a row that finds it so,
/// not when it was never touched, and not when its view lies under one of `named`
/// (title ranges the GPU backend names). In batches under the manager's lock,
/// each page looked at again inside the lock.
pub fn drop_free_pages(pools: &[(usize, usize)], named: &[(usize, usize)]) -> FreePass {
    use super::phys::PAGE64K;
    let mut out = FreePass::default();
    let mut named: Vec<(usize, usize)> = named.iter().copied().filter(|r| r.0 < r.1).collect();
    named.sort_unstable();
    let longest = named.iter().map(|r| r.1 - r.0).max().unwrap_or(0);
    let is_named = |view: usize| {
        let lo = named.partition_point(|r| r.0 + longest <= view);
        named[lo..]
            .iter()
            .take_while(|r| r.0 < view + PAGE64K)
            .any(|r| r.1 > view)
    };
    // 1. (locked, a sweep) the pages shown in a page pool only. (`XH_MEM_VM_SHORT_LOCK`:
    // only the mappings are copied under the lock, at the count `stamp`; the sweep is not.)
    let short = short_lock();
    let (candidates, stamp) = if short {
        let (maps, stamp) = {
            let vm = look(Who::Freed);
            (phys_maps(&vm), PHYS_GEN.load(Ordering::Relaxed))
        };
        (super::owners::shown_once(&maps, pools), stamp)
    } else {
        (shown_once_in(&look(Who::Freed), pools), 0)
    };
    let mut found = short.then(|| {
        lockgen::Known::new(
            stamp,
            candidates
                .iter()
                .copied()
                .collect::<std::collections::HashSet<(usize, usize)>>(),
        )
    });
    out.single = candidates.len();
    let host_page = 16384usize.max(unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize);
    let n = PAGE64K / host_page;
    // 2. (unlocked: the kernel is asked, nothing is read) which were touched, and seen so before.
    let mut seen_now = std::collections::HashSet::new();
    let mut due: Vec<(usize, usize, bool)> = Vec::new();
    {
        let before = FREE_SEEN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        for (q, view) in candidates {
            let mut vec = [0u8; 16];
            // SAFETY: `vec` has a byte for each host page of the 64 KiB pool page.
            let ok = unsafe {
                libc::mincore(q as *const libc::c_void, PAGE64K, vec.as_mut_ptr().cast())
            } == 0;
            if !ok || vec[..n].iter().all(|&v| v & (0x1 | 0x20) == 0) {
                out.untouched += 1;
                continue;
            }
            if is_named(view) {
                out.refused += 1;
                continue;
            }
            seen_now.insert(q);
            if before.contains(&q) {
                due.push((q, view, vec[..n].iter().any(|&v| v & 0x1 != 0)));
            } else {
                out.first_seen += 1;
            }
        }
    }
    // 3. (locked, in batches) each still shown there only: fresh memory, shown again.
    // (`XH_MEM_VM_SHORT_LOCK`: batches of 64 under the shared lock, which no map, unmap
    // or commit can hold meanwhile; the sweep is made again only if the mappings changed
    // since it was made: same count, same mappings, same pages shown in a pool only.)
    let mut walked;
    for chunk in due.chunks(if short { 64 } else { 512 }) {
        let vm = look(Who::Freed);
        let still: &std::collections::HashSet<(usize, usize)> = match found.as_mut() {
            Some(known) => {
                let now = PHYS_GEN.load(Ordering::Relaxed);
                if now != known.stamp {
                    FOUND_AGAIN.fetch_add(1, Ordering::Relaxed);
                }
                known.current(now, || shown_once_in(&vm, pools).into_iter().collect())
            }
            None => {
                walked = shown_once_in(&vm, pools).into_iter().collect();
                &walked
            }
        };
        for &(q, view, resident) in chunk {
            if !still.contains(&(q, view)) {
                seen_now.remove(&q);
                continue;
            }
            // SAFETY: replaces the pool's slice q (64 KiB, ours) with fresh memory.
            if unsafe { mmap_anon(q, PAGE64K, libc::PROT_READ | libc::PROT_WRITE, true) } != Some(q)
            {
                continue;
            }
            // SAFETY: the one title view of q, a read-write physical mapping, shown again.
            unsafe { alias(view, q, PAGE64K) };
            op(OP_FREE_DROP, view, PAGE64K);
            out.dropped += 1;
            out.dropped_resident += usize::from(resident);
            if !FREE_GIVEN
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .insert(q)
            {
                out.again += 1;
            }
        }
    }
    *FREE_SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(seen_now);
    out
}

/// The pool pages (their pool addresses, 64 KiB each, each once) that title memory
/// `[at, at + len)` shows now (`filed.rs`).
pub fn pool_frames(at: usize, len: usize) -> Vec<usize> {
    use super::phys::PAGE64K;
    let end = at.saturating_add(len);
    let vm = look(Who::Query);
    let mut out: Vec<usize> = Vec::new();
    let mut x = at;
    while x < end {
        let Some(b) = vm.base_of(x) else { break };
        let a = &vm.allocs[&b];
        let (s0, _) = a.seg_at(x);
        for (&s, seg) in a.segs.range(s0..end.min(a.end())) {
            let Some(p) = seg.st.phys else { continue };
            let (lo, hi) = (s.max(x), seg.end.min(end));
            let mut y = lo;
            while y < hi {
                let q = (p + (y - s)) & !(PAGE64K - 1);
                if out.last() != Some(&q) {
                    out.push(q);
                }
                y = (y & !(PAGE64K - 1)) + PAGE64K;
            }
        }
        x = a.end();
    }
    out
}

/// (pool address, its view in a page pool, its view in a GPU window) of every
/// pool page that exactly those two title mappings show.
fn gpu_only_in(
    vm: &Vm,
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
) -> Vec<(usize, usize, usize)> {
    super::owners::shown_in_both(&phys_maps(vm), pools, windows)
}

/// See [`gpu_only_in`] (`filed.rs`, a pass's first look).
pub fn gpu_only_pages(
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
) -> Vec<(usize, usize, usize)> {
    gpu_only_in(&look(Who::Filed), pools, windows)
}

/// Runs `f` on the set of [`gpu_only_pages`] with this module's lock held: nothing
/// is mapped or unmapped while it runs.
pub fn with_gpu_only<R>(
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
    f: impl FnOnce(&std::collections::HashSet<(usize, usize, usize)>) -> R,
) -> R {
    let vm = look(Who::Filed);
    let set: std::collections::HashSet<(usize, usize, usize)> =
        gpu_only_in(&vm, pools, windows).into_iter().collect();
    let r = f(&set);
    drop(vm);
    r
}

/// The set of [`gpu_only_pages`] and the mapping count it was found at
/// (`XH_MEM_VM_SHORT_LOCK`).
pub struct GpuOnly(lockgen::Known<std::collections::HashSet<(usize, usize, usize)>>);

/// [`gpu_only_pages`] with only the copy of the mappings under the lock (the sweep
/// outside it), and the count it stands at, for [`with_gpu_only_found`].
pub fn gpu_only_found(
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
) -> (Vec<(usize, usize, usize)>, GpuOnly) {
    let (maps, stamp) = {
        let vm = look(Who::Filed);
        (phys_maps(&vm), PHYS_GEN.load(Ordering::Relaxed))
    };
    let list = super::owners::shown_in_both(&maps, pools, windows);
    let set = list.iter().copied().collect();
    (list, GpuOnly(lockgen::Known::new(stamp, set)))
}

/// As [`with_gpu_only`], under the lock taken to read (no map, unmap or commit runs
/// meanwhile), with the set found before if the mappings have not changed since (the
/// count is the same), else found again under this lock.
pub fn with_gpu_only_found<R>(
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
    found: &mut GpuOnly,
    f: impl FnOnce(&std::collections::HashSet<(usize, usize, usize)>) -> R,
) -> R {
    let vm = look(Who::Filed);
    let now = PHYS_GEN.load(Ordering::Relaxed);
    if now != found.0.stamp {
        FOUND_AGAIN.fetch_add(1, Ordering::Relaxed);
    }
    let set = found.0.current(now, || {
        gpu_only_in(&vm, pools, windows).into_iter().collect()
    });
    let r = f(set);
    drop(vm);
    r
}

/// Fresh zero memory under the pool page at `q`, shown again at `views`; no
/// listener is told (the pages hold what the files hold: `filed.rs` reads them
/// again before anything of the host reads them). False if the pool slice could
/// not be replaced (nothing changed then).
///
/// # Safety
/// `views` are all the title addresses that show `q`, read-write physical
/// mappings, and the caller holds this module's lock through [`with_gpu_only`] or
/// [`with_gpu_only_found`].
pub unsafe fn replace_quiet(q: usize, views: &[usize]) -> bool {
    use super::phys::PAGE64K;
    if unsafe { mmap_anon(q, PAGE64K, libc::PROT_READ | libc::PROT_WRITE, true) } != Some(q) {
        return false;
    }
    for &view in views {
        let mut t = view as u64;
        let (mut cur, mut max) = (0, 0);
        unsafe {
            mach_vm_remap(
                task_self(),
                &mut t,
                PAGE64K as u64,
                0,
                VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                task_self(),
                q as u64,
                0,
                &mut cur,
                &mut max,
                VM_INHERIT_NONE,
            );
        }
        op(OP_FILE_DROP, view, PAGE64K);
    }
    true
}

/// Show at `[to, to+len)` the physical pages that `[from, from+len)` shows, replacing
/// what `to` shows (both 64 KiB-aligned, `len` a multiple of 64 KiB); the two ranges
/// then alias each other and the pool. `from == 0` unmaps `to` back to reserved. Every
/// page of `from` must be mapped physical memory (else ERROR_INVALID_ADDRESS, and
/// `to` is untouched); the ranges must not overlap.
pub fn alias_pages(to: usize, from: usize, len: usize) -> Result<()> {
    if to % GRANULARITY != 0 || from % GRANULARITY != 0 || len % GRANULARITY != 0 || len == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let (to_end, from_end) = (to.checked_add(len), from.checked_add(len));
    let (Some(to_end), Some(from_end)) = (to_end, from_end) else {
        return Err(ERROR_INVALID_PARAMETER);
    };
    let mut vm = vm();
    if from == 0 {
        return map_physical_locked(&mut vm, to, len, None);
    }
    if to < from_end && from < to_end {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // (`filed.rs`: the allocation the GPU's page-mapping copy maps into is a GPU window.)
    if let Some(a) = vm.find(to) {
        super::filed::gpu_window(a.base, a.base + a.size, a.protect);
    }
    // The pool slice each run of `from` shows (read before `to` changes).
    let runs: Vec<(usize, usize, usize)> = {
        let a = vm.find(from).ok_or(ERROR_INVALID_ADDRESS)?;
        if a.kind != Kind::Private || !a.contains(from, from_end) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let (s0, _) = a.seg_at(from);
        let mut runs = Vec::new();
        for (&s, seg) in a.segs.range(s0..from_end) {
            let Some(p) = seg.st.phys else {
                return Err(ERROR_INVALID_ADDRESS);
            };
            let (lo, hi) = (s.max(from), seg.end.min(from_end));
            runs.push((lo - from, hi - lo, p + (lo - s)));
        }
        runs
    };
    for (off, n, src) in runs {
        map_physical_locked(&mut vm, to + off, n, Some(src))?;
    }
    Ok(())
}

/// VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), both documented uses:
///   * `[addr, addr+size)` lies inside a placeholder and is smaller than it: the
///     placeholder is split, the range becoming a placeholder of its own;
///   * it lies inside an ordinary private allocation (one a placeholder was replaced
///     by): its pages are decommitted and the range goes back to being a placeholder
///     (the rest of the allocation, if any, stays an ordinary allocation).
/// Freeing a whole placeholder this way is ERROR_INVALID_PARAMETER.
pub fn split_placeholder(addr: usize, size: usize) -> Result<()> {
    let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
    if size == 0 || addr % PAGE != 0 || size % PAGE != 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut vm = vm();
    let b = vm.base_of(addr).ok_or(ERROR_INVALID_ADDRESS)?;
    let a = vm.allocs.get_mut(&b).unwrap();
    if a.kind != Kind::Private || !a.contains(addr, end) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // (Cutting an allocation keeps what every address shows; counted anyway: rare.)
    phys_changed();
    let was_placeholder = a.placeholder;
    if was_placeholder && a.base == addr && a.end() == end {
        return Err(ERROR_INVALID_PARAMETER); // already its own placeholder
    }
    if !was_placeholder {
        if !unsafe { wipe(addr, end - addr) } {
            return Err(ERROR_INVALID_ADDRESS);
        }
        a.assign(addr, end, RESERVED);
    }
    let mut pieces = Vec::new();
    if end < a.end() {
        pieces.push(a.split_off(end));
    }
    if addr > a.base {
        pieces.push(a.split_off(addr));
    }
    if !was_placeholder {
        // The requested range is the last piece cut off, or what is left of `a`.
        match pieces.last_mut() {
            Some(p) if addr > b => p.placeholder = true,
            _ => a.placeholder = true,
        }
    }
    for p in pieces {
        vm.allocs.insert(p.base, p);
    }
    Ok(())
}

/// VirtualFree(MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS): join adjacent placeholders
/// (at least two) that exactly cover `[addr, addr+size)`.
pub fn coalesce_placeholders(addr: usize, size: usize) -> Result<()> {
    let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
    let mut vm = vm();
    let mut at = addr;
    let mut bases = Vec::new();
    while at < end {
        match vm.allocs.get(&at) {
            Some(a) if a.placeholder && a.end() <= end => {
                bases.push(at);
                at = a.end();
            }
            _ => return Err(ERROR_INVALID_ADDRESS),
        }
    }
    if at != end || bases.len() < 2 {
        return Err(ERROR_INVALID_ADDRESS);
    }
    phys_changed();
    let mut first = vm.allocs.remove(&bases[0]).unwrap();
    for b in &bases[1..] {
        let next = vm.allocs.remove(b).unwrap();
        first.size += next.size;
        first.segs.extend(next.segs);
    }
    let e = first.end();
    first.coalesce(first.base, e);
    vm.allocs.insert(first.base, first);
    Ok(())
}

/// Make `[addr, addr+size)` its own allocation if it lies in a placeholder
/// (MEM_REPLACE_PLACEHOLDER). `keep_placeholder`: it stays a 64 KiB-page placeholder.
pub fn replace_placeholder(addr: usize, size: usize, keep_placeholder: bool) -> Result<usize> {
    {
        let vm = vm();
        let b = vm.base_of(addr).ok_or(ERROR_INVALID_ADDRESS)?;
        let a = &vm.allocs[&b];
        let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
        if !a.placeholder || !a.contains(addr, end) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let exact = a.base == addr && a.end() == end;
        drop(vm);
        if !exact {
            split_placeholder(addr, size)?;
        }
    }
    let mut vm = vm();
    let a = vm.allocs.get_mut(&addr).ok_or(ERROR_INVALID_ADDRESS)?;
    a.placeholder = keep_placeholder;
    Ok(addr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::{PeInfo, SCN_MEM_EXECUTE, SCN_MEM_READ, SCN_MEM_WRITE, Section};

    #[test]
    fn memory_image_protections_follow_sections() {
        let sec = |name: &str, rva, vsize, chars| Section {
            name: name.into(),
            rva,
            vsize,
            raw_off: 0,
            raw_size: 0,
            chars,
        };
        let info = PeInfo {
            image_base: 0x1_4000_0000,
            size_of_image: 0x5000,
            size_of_headers: 0x400,
            entry_rva: 0,
            is_dll: true,
            stack_reserve: 0,
            sections: vec![
                sec(".text", 0x1000, 0x1800, SCN_MEM_READ | SCN_MEM_EXECUTE),
                sec(".rdata", 0x3000, 0x10, SCN_MEM_READ),
                sec(".data", 0x4000, 0x900, SCN_MEM_READ | SCN_MEM_WRITE),
            ],
            dirs: [(0, 0); 16],
        };
        let m = module::Module {
            name: "t.dll".into(),
            path: "t.dll".into(),
            base: 0x1_4000_0000,
            size: 0x5000,
            entry: 0,
            is_dll: true,
            stack_reserve: 0,
            exports: Default::default(),
            ordinals: Default::default(),
            forwards: Default::default(),
            pdata: 0,
            pdata_count: 0,
            tls: None,
            info,
        };
        let a = Alloc::image(&m);
        let runs: Vec<(usize, usize, u32)> = a
            .segs
            .iter()
            .map(|(&s, g)| (s - m.base, g.end - s, g.st.prot))
            .collect();
        assert_eq!(
            runs,
            vec![
                (0, 0x1000, PAGE_READONLY),
                (0x1000, 0x2000, PAGE_EXECUTE_READ),
                (0x3000, 0x1000, PAGE_READONLY),
                (0x4000, 0x1000, PAGE_READWRITE),
            ]
        );
        assert!(a.segs.values().all(|g| g.st.commit) && a.kind == Kind::Image);
    }

    #[test]
    fn memory_protection_mapping() {
        assert_eq!(
            parse_protect(PAGE_EXECUTE_READWRITE),
            Ok((
                PAGE_EXECUTE_READWRITE,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
            ))
        );
        assert_eq!(
            parse_protect(PAGE_WRITECOPY).map(|p| p.1),
            Ok(libc::PROT_READ | libc::PROT_WRITE)
        );
        assert_eq!(
            parse_protect(PAGE_READWRITE | PAGE_NOCACHE).map(|p| p.1),
            Ok(libc::PROT_READ | libc::PROT_WRITE)
        );
        assert_eq!(
            parse_protect(PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert_eq!(
            parse_protect(PAGE_NOACCESS | PAGE_GUARD),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert_eq!(parse_protect(0), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(
            parse_protect_lenient(0x21).map(|p| p.1),
            Ok(libc::PROT_READ | libc::PROT_EXEC)
        );
        assert_eq!(
            win_of_host(libc::PROT_READ | libc::PROT_EXEC),
            PAGE_EXECUTE_READ
        );
    }

    #[test]
    fn committed_and_readable_runs_match_segments() {
        let base = reserve(
            None,
            6 * GRANULARITY,
            PAGE_READWRITE,
            &ReserveOpts::default(),
        )
        .expect("reserve");
        // Reserved only: not committed, unreadable.
        assert_eq!(committed_run(base, base + GRANULARITY), None);
        assert_eq!(readable_run(base, GRANULARITY), VmReadable::Unreadable);

        // Commit pages [1..3) RW and [3..4) RO -> contiguous readable run [1..4).
        commit(base + GRANULARITY, 2 * GRANULARITY, PAGE_READWRITE).expect("commit rw");
        commit(base + 3 * GRANULARITY, GRANULARITY, PAGE_READONLY).expect("commit ro");
        assert_eq!(
            committed_run(base + GRANULARITY + 0x100, base + 2 * GRANULARITY),
            Some((base + GRANULARITY, base + 4 * GRANULARITY))
        );
        assert_eq!(
            committed_run(base + 2 * GRANULARITY, base + 4 * GRANULARITY + 1),
            None
        );
        assert_eq!(
            readable_run(base + GRANULARITY + 0x100, 5 * GRANULARITY),
            VmReadable::Readable {
                lo: base + GRANULARITY,
                hi: base + 4 * GRANULARITY,
                stops: true
            }
        );

        // Protect middle page [2..3) to PAGE_NOACCESS -> splits run into [1..2) and [3..4).
        protect(base + 2 * GRANULARITY, GRANULARITY, PAGE_NOACCESS).expect("noaccess");
        assert_eq!(
            committed_run(base + GRANULARITY, base + 2 * GRANULARITY),
            Some((base + GRANULARITY, base + 2 * GRANULARITY))
        );
        assert_eq!(
            committed_run(base + 2 * GRANULARITY, base + 3 * GRANULARITY),
            None
        );
        assert_eq!(
            committed_run(base + 3 * GRANULARITY, base + 4 * GRANULARITY),
            Some((base + 3 * GRANULARITY, base + 4 * GRANULARITY))
        );
        assert_eq!(
            readable_run(base + 2 * GRANULARITY, GRANULARITY),
            VmReadable::Unreadable
        );

        // Unmanaged heap address returns Unmanaged / None.
        let heap = vec![0u8; 4096];
        assert_eq!(
            committed_run(heap.as_ptr() as usize, heap.as_ptr() as usize + 64),
            None
        );
        assert_eq!(
            readable_run(heap.as_ptr() as usize, 4096),
            VmReadable::Unmanaged
        );

        release(base).expect("release");
    }
}

// ---------------------------------------------------------------------------------
// The last memory operations, for a fatal fault's report (`crash.rs`): a ring of 4,096
// (kind, address, length, milliseconds), written with atomics and read without a lock,
// so a signal handler can ask which of them covered the faulting address.

use std::sync::atomic::AtomicUsize;

pub const OP_COMMIT: u64 = 1;
pub const OP_DECOMMIT: u64 = 2;
pub const OP_RESET: u64 = 3;
pub const OP_PROTECT: u64 = 4;
pub const OP_MAP: u64 = 5;
pub const OP_UNMAP: u64 = 6;
pub const OP_WIPE: u64 = 7;
pub const OP_RELEASE: u64 = 8;
pub const OP_ZERO_DROP: u64 = 9;
pub const OP_FREE_DROP: u64 = 10;
pub const OP_FILE_DROP: u64 = 11;

const OPS: usize = 4096;
static OP_RING: [(AtomicU64, AtomicUsize, AtomicUsize); OPS] =
    [const { (AtomicU64::new(0), AtomicUsize::new(0), AtomicUsize::new(0)) }; OPS];
static OP_NEXT: AtomicUsize = AtomicUsize::new(0);

fn op(kind: u64, at: usize, len: usize) {
    let i = OP_NEXT.fetch_add(1, Ordering::Relaxed) % OPS;
    let (k, a, l) = &OP_RING[i];
    a.store(at, Ordering::Relaxed);
    l.store(len, Ordering::Relaxed);
    k.store(kind | u64::from(now_ms()) << 32, Ordering::Relaxed);
}

/// The newest operations (at most `out.len()`) whose range covers `addr`: (kind with its
/// argument in bits 8..24, address, length, milliseconds). Lock-free; returns how many.
pub fn ops_covering(addr: usize, out: &mut [(u64, usize, usize, u32)]) -> usize {
    let next = OP_NEXT.load(Ordering::Relaxed);
    let mut n = 0;
    for back in 1..=OPS.min(next) {
        let (k, a, l) = &OP_RING[(next - back) % OPS];
        let (kind, at, len) = (
            k.load(Ordering::Relaxed),
            a.load(Ordering::Relaxed),
            l.load(Ordering::Relaxed),
        );
        if kind != 0 && addr >= at && addr < at.saturating_add(len.max(1)) {
            out[n] = (kind & 0xffff_ffff, at, len, (kind >> 32) as u32);
            n += 1;
            if n == out.len() {
                break;
            }
        }
    }
    n
}

pub fn op_name(kind: u64) -> &'static str {
    match kind & 0xff {
        OP_COMMIT => "commit",
        OP_DECOMMIT => "decommit",
        OP_RESET => "reset",
        OP_PROTECT => "protect",
        OP_MAP => "map physical",
        OP_UNMAP => "unmap physical",
        OP_WIPE => "wipe",
        OP_RELEASE => "release",
        OP_ZERO_DROP => "zero page given back",
        OP_FREE_DROP => "page of the title's free list given back",
        OP_FILE_DROP => "page its file can give again given back",
        _ => "?",
    }
}
