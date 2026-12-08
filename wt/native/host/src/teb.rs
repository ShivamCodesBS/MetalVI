//! Thread Environment Block, PEB and implicit (static) TLS for guest threads.
//!
//! macOS will not let a process move the GS base, but libpthread leaves thread
//! slots 6 and 11 (`%gs:0x30`, `%gs:0x58`) unused — the same two fields Windows
//! x64 code reads directly (TEB self pointer and the TLS vector). Verified on
//! this machine by spikes/rosetta_probe.c and gs_probe.c. Every guest thread
//! must call `setup_thread` before running guest code.

#[cfg(target_arch = "x86_64")]
use std::arch::asm;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use crate::module::Module;

pub const TEB_SIZE: usize = 0x2000;
pub const TEB_STACK_BASE: usize = 0x08;
pub const TEB_STACK_LIMIT: usize = 0x10;
pub const TEB_SELF: usize = 0x30;
pub const TEB_PROCESS_ID: usize = 0x40;
pub const TEB_THREAD_ID: usize = 0x48;
pub const TEB_TLS_POINTER: usize = 0x58;
pub const TEB_PEB: usize = 0x60;
pub const TEB_LAST_ERROR: usize = 0x68;
pub const TEB_TLS_SLOTS: usize = 0x1480;
/// Ours, beyond everything Windows defines: what the thread is waiting on, for the thread
/// dump (`dbg.rs`): a count, then up to three handles.
pub const TEB_WAIT_NOTE: usize = 0x1F00;

pub const PROCESS_ID: u32 = 0x1000;
/// Logical processors reported to the guest. The console has 8 cores with SMT;
/// every query (PEB, GetSystemInfo, GetLogicalProcessorInformation, affinity masks) must agree.
pub const LOGICAL_PROCESSORS: u32 = 16;
pub const PHYSICAL_CORES: u32 = 8;
const TLS_VECTOR_ENTRIES: usize = 256;

/// Sanitizes an `XH_GUEST_CORES` setting into an even logical processor count in `2..=16`
/// (preserving 2-way SMT sibling pairs).
pub fn clamp_guest_cores(raw: u32) -> u32 {
    let clamped = raw.clamp(2, LOGICAL_PROCESSORS);
    ((clamped + 1) & !1).min(LOGICAL_PROCESSORS)
}

/// Logical processors reported to the guest (`XH_GUEST_CORES`, even `2..=16`, default `16`).
/// Clamping to `6` or `8` on fanless Apple Silicon stops the guest's job system from spawning
/// 16 worker threads that thrash the 6 E-cores and their 4 MB L2 cache.
pub fn logical_processors() -> u32 {
    #[cfg(test)]
    {
        return LOGICAL_PROCESSORS;
    }
    #[cfg(not(test))]
    {
        static CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CORES.get_or_init(|| {
            let n = std::env::var("XH_GUEST_CORES")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map(clamp_guest_cores)
                .unwrap_or(LOGICAL_PROCESSORS);
            if n != LOGICAL_PROCESSORS {
                eprintln!(
                    "[xhost] XH_GUEST_CORES: reporting {} logical processors ({} physical cores)",
                    n,
                    n / 2
                );
            }
            n
        })
    }
}

/// Physical cores reported to the guest (`logical_processors() / 2`).
#[inline]
pub fn physical_cores() -> u32 {
    logical_processors() / 2
}

static NEXT_THREAD_ID: AtomicU32 = AtomicU32::new(0x2000);
static TLS_MODULES: RwLock<Vec<Arc<Module>>> = RwLock::new(Vec::new());
/// The TLS vector of every thread set up so far (vectors are never freed), so a module
/// loaded later can be given its block on threads that already run. Lock order:
/// `TLS_MODULES`, then this.
static TLS_VECTORS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static mut PEB: [u64; 0x200] = [0; 0x200];

/// Called by the loader for every module that has a TLS directory; returns its index.
pub fn register_tls_module(m: Arc<Module>) -> u32 {
    let mut v = TLS_MODULES.write().unwrap();
    v.push(m.clone());
    let index = v.len() - 1;
    // Threads that exist already get the module's block now, as Windows does for a DLL
    // loaded at run time (its code reads `gs:[0x58][index]` on whatever thread calls it).
    if let Some(tls) = &m.tls
        && index < TLS_VECTOR_ENTRIES
    {
        for &vector in TLS_VECTORS.lock().unwrap().iter() {
            unsafe {
                (vector as *mut usize)
                    .add(index)
                    .write(new_tls_block(tls) as usize)
            };
        }
    }
    index as u32
}

/// A thread's copy of a module's TLS template.
unsafe fn new_tls_block(tls: &crate::module::TlsInfo) -> *mut u8 {
    unsafe {
        let total = tls.raw_size + tls.zero_fill;
        let mut b: *mut libc::c_void = std::ptr::null_mut();
        libc::posix_memalign(&mut b, 64, total.max(64));
        std::ptr::copy_nonoverlapping(tls.raw_start as *const u8, b as *mut u8, tls.raw_size);
        std::ptr::write_bytes((b as *mut u8).add(tls.raw_size), 0, tls.zero_fill);
        b as *mut u8
    }
}

pub fn next_tls_index() -> u32 {
    TLS_MODULES.read().unwrap().len() as u32
}

pub fn init_peb(image_base: usize) {
    unsafe {
        let peb = &raw mut PEB as *mut u8;
        (peb.add(0x10) as *mut usize).write(image_base); // ImageBaseAddress
        (peb.add(0xB8) as *mut u32).write(logical_processors()); // NumberOfProcessors
        (peb.add(0x118) as *mut u32).write(10); // OSMajorVersion
        (peb.add(0x11C) as *mut u32).write(0); // OSMinorVersion
        (peb.add(0x120) as *mut u16).write(26100); // OSBuildNumber
        (peb.add(0x124) as *mut u32).write(2); // OSPlatformId = VER_PLATFORM_WIN32_NT
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn current() -> *mut u8 {
    let v: usize;
    unsafe { asm!("mov {}, gs:[0x30]", out(reg) v, options(nostack, preserves_flags, readonly)) };
    v as *mut u8
}

// Where the guest's code is translated its GS base is the translator's (set to the TEB when
// the thread's guest state is made: `guest::Backend`), and the host keeps the pointer in a
// thread-local of its own.
#[cfg(not(target_arch = "x86_64"))]
thread_local! {
    static CURRENT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn current() -> *mut u8 {
    CURRENT.with(|c| c.get()) as *mut u8
}

#[inline]
pub fn current_thread_id() -> u32 {
    let t = current();
    if t.is_null() {
        0
    } else {
        unsafe { (t.add(TEB_THREAD_ID) as *const u32).read() }
    }
}

#[inline]
pub fn set_last_error(e: u32) {
    let t = current();
    if !t.is_null() {
        unsafe { (t.add(TEB_LAST_ERROR) as *mut u32).write(e) }
    }
}

#[inline]
pub fn last_error() -> u32 {
    let t = current();
    if t.is_null() {
        0
    } else {
        unsafe { (t.add(TEB_LAST_ERROR) as *const u32).read() }
    }
}

/// Allocate and install the TEB and static TLS blocks for the calling thread.
/// Returns the TEB pointer. Safe to call once per thread.
pub unsafe fn setup_thread() -> *mut u8 {
    unsafe {
        let me = libc::pthread_self();
        let stack_base = libc::pthread_get_stackaddr_np(me) as usize;
        let stack_size = libc::pthread_get_stacksize_np(me);

        let mut p: *mut libc::c_void = std::ptr::null_mut();
        libc::posix_memalign(&mut p, 4096, TEB_SIZE);
        let teb = p as *mut u8;
        std::ptr::write_bytes(teb, 0, TEB_SIZE);
        (teb.add(TEB_STACK_BASE) as *mut usize).write(stack_base);
        (teb.add(TEB_STACK_LIMIT) as *mut usize).write(stack_base - stack_size);
        (teb.add(TEB_SELF) as *mut usize).write(teb as usize);
        (teb.add(TEB_PROCESS_ID) as *mut u64).write(PROCESS_ID as u64);
        (teb.add(TEB_THREAD_ID) as *mut u64)
            .write(NEXT_THREAD_ID.fetch_add(4, Ordering::SeqCst) as u64);
        (teb.add(TEB_PEB) as *mut usize).write(&raw mut PEB as usize);

        let vector = libc::calloc(TLS_VECTOR_ENTRIES, 8) as *mut usize;
        {
            let modules = TLS_MODULES.read().unwrap();
            for (i, m) in modules.iter().enumerate() {
                let Some(tls) = &m.tls else { continue };
                vector.add(i).write(new_tls_block(tls) as usize);
            }
            // Under the modules lock: a module registered from now on finds this vector.
            TLS_VECTORS.lock().unwrap().push(vector as usize);
        }
        (teb.add(TEB_TLS_POINTER) as *mut usize).write(vector as usize);

        title_thread_qos();
        #[cfg(target_arch = "x86_64")]
        {
            asm!("mov gs:[0x30], {}", in(reg) teb as usize, options(nostack, preserves_flags));
            asm!("mov gs:[0x58], {}", in(reg) vector as usize, options(nostack, preserves_flags));
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // (The guest reads gs:[0x30] and gs:[0x58] out of the TEB itself.)
            (teb.add(0x30) as *mut usize).write(teb as usize);
            CURRENT.with(|c| c.set(teb as usize));
            crate::guest::thread_block(teb as usize);
        }
        teb
    }
}

/// `XH_QOS=1`: threads that run title code ask for the scheduler's interactive class
/// (priority 46 instead of 31 in `ps -M`). Off by default: measured once on the null
/// backend with the title in its world it changed little (the frame rate stayed on the
/// title's cap of 30 while other processes used two to four cores, where it dipped to 28
/// without; a woken thread ran after 30 to 40 us instead of 45 to 100), and what sixty
/// title threads above the Metal backend's own threads do to a run that draws has not
/// been measured. It does not lift a process the system has put to nap (`platform`).
/// `XH_QOS_SPLIT=1` comes first: such a thread starts in the utility class instead
/// (`services::thread::qos`).
fn title_thread_qos() {
    if crate::services::thread::qos::split_on() {
        crate::services::thread::qos::set_self(crate::services::thread::qos::UTILITY);
        return;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("XH_QOS").is_ok_and(|v| v == "1")) {
        // SAFETY: sets the calling thread's own class; a failure changes nothing.
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
        };
    }
}
