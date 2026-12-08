//! Service family: memory. See services/mod.rs for conventions.
//!
//! * `vm`   — the virtual memory manager (reserve/commit/decommit/release/protect/query),
//!            shared by the Win32 Virtual* functions here and by xmem.dll. Its `pub fn`s
//!            are the internal API for other families.
//! * `phys` — the console's physical pages (aliasable 64 KiB frames).
//! * `xmem` — xmem.dll.
//! * here   — Virtual*, the process heap (Heap*), Local* and Global*.

pub mod census;
pub mod filed;
pub mod freed;
pub mod owners;
pub mod phys;
pub mod pin;
pub mod sites;
pub mod spill;
pub mod track;
pub mod vm;
pub mod xmem;
pub mod zeros;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::registry::Registry;
use crate::teb;

use vm::Info;

/// Windows x64 `MEMORY_BASIC_INFORMATION` (48 bytes).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBasicInformation {
    pub base_address: u64,
    pub allocation_base: u64,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _pad0: u16,
    pub region_size: u64,
    pub state: u32,
    pub protect: u32,
    pub typ: u32,
    pub _pad1: u32,
}

const _: () = assert!(size_of::<MemoryBasicInformation>() == 48);
const _: () = assert!(std::mem::offset_of!(MemoryBasicInformation, region_size) == 24);
const _: () = assert!(std::mem::offset_of!(MemoryBasicInformation, typ) == 40);

impl From<&Info> for MemoryBasicInformation {
    fn from(i: &Info) -> Self {
        MemoryBasicInformation {
            base_address: i.base as u64,
            allocation_base: i.alloc_base as u64,
            allocation_protect: i.alloc_protect,
            region_size: i.size as u64,
            state: i.state,
            protect: i.protect,
            typ: i.typ,
            ..Default::default()
        }
    }
}

/// The process's physical footprint in bytes (what macOS charges it for memory).
pub fn footprint() -> usize {
    const TASK_VM_INFO: u32 = 22;
    const PHYS_FOOTPRINT_OFFSET: usize = 144;
    let mut buf = [0u32; 256];
    let mut count = buf.len() as u32;
    let kr = unsafe {
        libc::task_info(
            vm::task_self(),
            TASK_VM_INFO,
            buf.as_mut_ptr() as *mut i32,
            &mut count,
        )
    };
    if kr != 0 || (count as usize) * 4 < PHYS_FOOTPRINT_OFFSET + 8 {
        return 0;
    }
    unsafe {
        (buf.as_ptr() as *const u8)
            .add(PHYS_FOOTPRINT_OFFSET)
            .cast::<u64>()
            .read_unaligned() as usize
    }
}

// ---------------------------------------------------------------------------
// Virtual*

fn fail<T>(e: u32, v: T) -> T {
    teb::set_last_error(e);
    v
}

/// VirtualAlloc with Win32 rules.
pub fn virtual_alloc(addr: usize, size: usize, typ: u32, protect: u32) -> vm::Result<usize> {
    use vm::{
        ERROR_INVALID_PARAMETER, MEM_COMMIT, MEM_LARGE_PAGES, MEM_PHYSICAL, MEM_RESERVE, MEM_RESET,
        MEM_RESET_UNDO, MEM_TOP_DOWN, MEM_WRITE_WATCH, ReserveOpts, commit_parsed, parse_protect,
        release, reserve, reset,
    };
    const KNOWN: u32 = MEM_COMMIT
        | MEM_RESERVE
        | MEM_RESET
        | MEM_RESET_UNDO
        | MEM_TOP_DOWN
        | MEM_WRITE_WATCH
        | MEM_PHYSICAL
        | MEM_LARGE_PAGES;
    if typ & !KNOWN != 0 || size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if typ & MEM_RESET != 0 {
        if typ & !MEM_RESET != 0 || addr == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        return reset(addr, size);
    }
    if typ & MEM_RESET_UNDO != 0 {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[xhost] STUB VirtualAlloc(MEM_RESET_UNDO): contents of reset pages cannot be guaranteed"
            );
        }
        return Err(ERROR_INVALID_PARAMETER);
    }
    if typ & MEM_WRITE_WATCH != 0 {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[xhost] STUB VirtualAlloc(MEM_WRITE_WATCH): write watching is not implemented"
            );
        }
        return Err(ERROR_INVALID_PARAMETER);
    }
    let commit = typ & MEM_COMMIT != 0;
    let reserve_ = typ & MEM_RESERVE != 0 || addr == 0;
    if !commit && !reserve_ {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if typ & MEM_PHYSICAL != 0 && (commit || typ & MEM_RESERVE == 0) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // Validate the protection even for reservations, as Windows does.
    let (win, host) = parse_protect(protect)?;
    if !reserve_ {
        return commit_parsed(addr, size, win, host);
    }
    // MEM_TOP_DOWN and MEM_LARGE_PAGES are accepted and change nothing.
    let at = reserve(
        (addr != 0).then_some(addr),
        size,
        win,
        &ReserveOpts::default(),
    )?;
    if commit && let Err(e) = commit_parsed(if addr != 0 { addr } else { at }, size, win, host) {
        let _ = release(at);
        return Err(e);
    }
    // A reservation returns the base rounded down to the allocation granularity.
    Ok(at)
}

guest_fn! {
    fn VirtualAlloc(addr: usize, size: usize, typ: u32, protect: u32) -> usize {
        match virtual_alloc(addr, size, typ, protect) {
            Ok(a) => a,
            Err(e) => fail(e, 0),
        }
    }
}

/// VirtualFree with Win32 rules (including placeholder split/coalesce).
pub fn virtual_free(addr: usize, size: usize, typ: u32) -> vm::Result<()> {
    use vm::{
        ERROR_INVALID_PARAMETER, MEM_COALESCE_PLACEHOLDERS, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER,
        MEM_RELEASE, coalesce_placeholders, decommit, release, split_placeholder,
    };
    match typ {
        MEM_RELEASE => {
            if size != 0 {
                return Err(ERROR_INVALID_PARAMETER);
            }
            release(addr)
        }
        MEM_DECOMMIT => decommit(addr, size),
        t if t == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER => split_placeholder(addr, size),
        t if t == MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS => coalesce_placeholders(addr, size),
        _ => Err(ERROR_INVALID_PARAMETER),
    }
}

guest_fn! {
    fn VirtualFree(addr: usize, size: usize, typ: u32) -> i32 {
        match virtual_free(addr, size, typ) {
            Ok(()) => 1,
            Err(e) => fail(e, 0),
        }
    }
}

guest_fn! {
    fn VirtualProtect(addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        if old.is_null() {
            return fail(vm::ERROR_NOACCESS, 0);
        }
        match vm::protect(addr, size, new) {
            Ok(o) => {
                unsafe { old.write_unaligned(o) };
                1
            }
            Err(e) => fail(e, 0),
        }
    }
}

guest_fn! {
    fn VirtualProtectEx(_process: u64, addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        unsafe { VirtualProtect(addr, size, new, old) }
    }
}

/// VirtualQuery into a guest buffer; returns bytes written (0 on failure).
fn query_into(addr: usize, buf: *mut MemoryBasicInformation, len: usize) -> usize {
    if len < size_of::<MemoryBasicInformation>() {
        return fail(vm::ERROR_BAD_LENGTH, 0);
    }
    if buf.is_null() {
        return fail(vm::ERROR_NOACCESS, 0);
    }
    match vm::query(addr) {
        Ok(info) => {
            unsafe { buf.write_unaligned(MemoryBasicInformation::from(&info)) };
            size_of::<MemoryBasicInformation>()
        }
        Err(e) => fail(e, 0),
    }
}

guest_fn! {
    fn VirtualQuery(addr: usize, buf: *mut MemoryBasicInformation, len: usize) -> usize {
        query_into(addr, buf, len)
    }
}

guest_fn! {
    /// There is one process; every process handle names it.
    fn VirtualQueryEx(_process: u64, addr: usize, buf: *mut MemoryBasicInformation, len: usize) -> usize {
        query_into(addr, buf, len)
    }
}

// ---------------------------------------------------------------------------
// Heaps: the process heap, LocalAlloc and GlobalAlloc share one allocator on the
// host malloc, like Windows' (LocalFree can free GlobalAlloc memory, HeapFree on
// GetProcessHeap can free LocalAlloc'd fixed memory). Each block carries a 16-byte
// header (requested size, magic) so HeapSize is exact and bad frees are refused.
// Moveable Local/Global memory is returned as a fixed pointer (its "handle").

const HEAP_GENERATE_EXCEPTIONS: u32 = 0x4;
const HEAP_ZERO_MEMORY: u32 = 0x8;
const HEAP_REALLOC_IN_PLACE_ONLY: u32 = 0x10;
const LMEM_ZEROINIT: u32 = 0x40;
const HEADER: usize = 16;
const MAGIC: u64 = 0x5848_4541_5042_4C4B; // "XHEAPBLK"
const MAX_BLOCK: usize = 1 << 46;

static PROCESS_HEAP: u64 = 0;

fn process_heap() -> usize {
    &PROCESS_HEAP as *const u64 as usize
}

/// Allocate a heap block; `zero` clears it.
pub fn heap_alloc(size: usize, zero: bool) -> usize {
    if size > MAX_BLOCK {
        return 0;
    }
    let total = size + HEADER;
    let raw = unsafe {
        if zero {
            libc::calloc(1, total)
        } else {
            libc::malloc(total)
        }
    } as usize;
    if raw == 0 {
        return 0;
    }
    unsafe { (raw as *mut [u64; 2]).write([size as u64, MAGIC]) };
    raw + HEADER
}

/// Requested size of a live block, or None if `p` is not one.
pub fn heap_size(p: usize) -> Option<usize> {
    if p < HEADER || p % 16 != 0 {
        return None;
    }
    let [size, magic] = unsafe { ((p - HEADER) as *const [u64; 2]).read() };
    (magic == MAGIC).then_some(size as usize)
}

/// Free a block; false if `p` is not a live block.
pub fn heap_free(p: usize) -> bool {
    if heap_size(p).is_none() {
        return false;
    }
    unsafe {
        ((p - HEADER) as *mut [u64; 2]).write([0, 0]);
        libc::free((p - HEADER) as *mut libc::c_void);
    }
    true
}

pub fn heap_realloc(p: usize, size: usize, flags: u32) -> usize {
    let Some(old) = heap_size(p) else { return 0 };
    if size > MAX_BLOCK {
        return 0;
    }
    let raw = p - HEADER;
    let zero_tail = |q: usize| {
        if flags & HEAP_ZERO_MEMORY != 0 && size > old {
            unsafe { std::ptr::write_bytes((q + old) as *mut u8, 0, size - old) };
        }
    };
    if flags & HEAP_REALLOC_IN_PLACE_ONLY != 0 {
        let usable =
            unsafe { libc::malloc_size(raw as *const libc::c_void) }.saturating_sub(HEADER);
        if size > usable {
            return 0;
        }
        unsafe { (raw as *mut u64).write(size as u64) };
        zero_tail(p);
        return p;
    }
    let n = unsafe { libc::realloc(raw as *mut libc::c_void, size + HEADER) } as usize;
    if n == 0 {
        return 0;
    }
    unsafe { (n as *mut u64).write(size as u64) };
    zero_tail(n + HEADER);
    n + HEADER
}

fn heap_failure(flags: u32, what: &str) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if flags & HEAP_GENERATE_EXCEPTIONS != 0 && !ONCE.swap(true, Ordering::Relaxed) {
        eprintln!("[xhost] STUB {what}: HEAP_GENERATE_EXCEPTIONS does not raise; returning NULL");
    }
}

guest_fn! { fn GetProcessHeap() -> usize { process_heap() } }

guest_fn! {
    fn HeapAlloc(_heap: usize, flags: u32, size: usize) -> usize {
        let p = heap_alloc(size, flags & HEAP_ZERO_MEMORY != 0);
        if p == 0 {
            heap_failure(flags, "HeapAlloc");
        }
        p
    }
}

guest_fn! {
    fn HeapFree(_heap: usize, _flags: u32, p: usize) -> i32 {
        if p == 0 || heap_free(p) {
            1
        } else {
            fail(vm::ERROR_INVALID_PARAMETER, 0)
        }
    }
}

guest_fn! {
    fn HeapReAlloc(_heap: usize, flags: u32, p: usize, size: usize) -> usize {
        if heap_size(p).is_none() {
            return fail(vm::ERROR_INVALID_PARAMETER, 0);
        }
        let n = heap_realloc(p, size, flags);
        if n == 0 {
            heap_failure(flags, "HeapReAlloc");
            teb::set_last_error(vm::ERROR_NOT_ENOUGH_MEMORY);
        }
        n
    }
}

guest_fn! {
    fn HeapSize(_heap: usize, _flags: u32, p: usize) -> usize {
        heap_size(p).unwrap_or(usize::MAX)
    }
}

fn local_alloc(flags: u32, size: usize) -> usize {
    let p = heap_alloc(size, flags & LMEM_ZEROINIT != 0);
    if p == 0 {
        teb::set_last_error(vm::ERROR_NOT_ENOUGH_MEMORY);
    }
    p
}

fn local_free(h: usize) -> usize {
    if h == 0 || heap_free(h) {
        0
    } else {
        fail(crate::handles::ERROR_INVALID_HANDLE, h)
    }
}

guest_fn! { fn LocalAlloc(flags: u32, size: usize) -> usize { local_alloc(flags, size) } }
guest_fn! { fn LocalFree(h: usize) -> usize { local_free(h) } }
guest_fn! { fn GlobalAlloc(flags: u32, size: usize) -> usize { local_alloc(flags, size) } }
guest_fn! { fn GlobalFree(h: usize) -> usize { local_free(h) } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        VirtualAlloc,
        VirtualFree,
        VirtualProtect,
        VirtualProtectEx,
        VirtualQuery,
        VirtualQueryEx,
        GetProcessHeap,
        HeapAlloc,
        HeapFree,
        HeapReAlloc,
        HeapSize,
        LocalAlloc,
        LocalFree,
        GlobalAlloc,
        GlobalFree,
    );
    xmem::register(r);
}

#[cfg(test)]
mod tests;
