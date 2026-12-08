//! Opt-in debugging aids: a dump of every thread's state (host frames, guest return
//! addresses found on its stack) and guest-memory peeks.
//!
//! Environment:
//!   XH_DUMP_THREADS=1   dump all threads when the process dies of a guest fault, and
//!                       whenever it receives SIGUSR1 (`kill -USR1 <pid>`); a number
//!                       greater than 1 also dumps every that many seconds
//!   XH_PEEK=<items>     with every dump, print guest memory. Items are comma-separated:
//!                       `ADDR:LEN` (LEN bytes at ADDR), `*ADDR+OFF:LEN` (LEN bytes at
//!                       OFF past the pointer stored at ADDR), `**A+O1+O2:LEN` (two
//!                       dereferences, an offset after each); numbers are hex.
//!   XH_STATS=<seconds>  a line of counters that often (frames presented, signals, cores
//!                       used by this process and by others, waits and how late woken
//!                       threads ran, audio played against wall time, probe totals)
//!                       without interrupting any thread
//!   XH_SAMPLE=<hz>[,<from>[,<seconds>[,<addr>=<value>]]]   a sampling profile of all
//!                       threads (prof.rs)
//!   XH_PROBE=<addrs>    count calls of guest functions (comma-separated hex addresses of
//!                       functions whose first instruction is `push r64`); the first calls
//!                       are logged with thread, caller and the first three arguments
//!                       (XH_PROBE_LOG=<n> calls per probe, default 3), totals come with
//!                       every dump
//!
//! How it works: every other thread is sent SIGUSR2; its handler only copies registers,
//! the frame-pointer chain and the top of its stack into a slot prepared beforehand (no
//! allocation, no locks), and the requesting thread does all formatting afterwards.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::{crash, module, teb};

const MAX_THREADS: usize = 512;
const HOST_FRAMES: usize = 40;
const STACK_WORDS: usize = 8192;
const GUEST_FRAMES: usize = 28;

#[repr(C)]
pub(crate) struct Slot {
    pub(crate) tid: u32,
    pub(crate) rip: usize,
    pub(crate) rsp: usize,
    pub(crate) rbp: usize,
    pub(crate) name: [u8; 32],
    pub(crate) host_n: usize,
    pub(crate) host: [usize; HOST_FRAMES],
    pub(crate) stack_n: usize,
    pub(crate) stack: [usize; STACK_WORDS],
    /// Copy of the thread's wait note: a count, then up to three handles.
    wait: [u64; 4],
    /// Where the copied stack words begin when they are the guest's own stack (a translated
    /// guest); 0: none found.
    pub(crate) guest_rsp: usize,
}

/// The guest's stack pointer of a thread stopped at a host pc, where the guest is translated:
/// the first candidate that lies on the stack the TEB names (`limit..base`). In translated
/// code the register FEXCore keeps RSP in (`x8`); otherwise the translator's state (a host
/// service runs with the guest's registers spilled there), then `x8` all the same (the
/// dispatcher between blocks).
pub fn guest_stack_start(
    base: usize,
    limit: usize,
    in_jit: bool,
    x8: usize,
    state_rsp: usize,
) -> Option<usize> {
    let inside = |v: usize| v >= limit && v < base;
    [if in_jit { x8 } else { state_rsp }, state_rsp, x8]
        .into_iter()
        .find(|&v| inside(v))
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static REQUESTED: AtomicBool = AtomicBool::new(false);
static BUSY: AtomicBool = AtomicBool::new(false);
static SLOTS: AtomicPtr<Slot> = AtomicPtr::new(std::ptr::null_mut());
static CLAIMED: AtomicUsize = AtomicUsize::new(0);
static DONE: AtomicU32 = AtomicU32::new(0);
/// How many stack words a capture copies (the profiler asks for fewer than a dump).
static CAPTURE_WORDS: AtomicUsize = AtomicUsize::new(STACK_WORDS);

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(
        task: u32,
        addr: u64,
        size: u64,
        data: u64,
        out_size: *mut u64,
    ) -> i32;
    fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
    fn vm_deallocate(task: u32, addr: usize, size: usize) -> i32;
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

extern "C" fn on_capture(_sig: libc::c_int, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    unsafe {
        let slots = SLOTS.load(Ordering::SeqCst);
        let i = CLAIMED.fetch_add(1, Ordering::SeqCst);
        if !slots.is_null() && i < MAX_THREADS {
            let s = &mut *slots.add(i);
            let uc = uc as *mut libc::ucontext_t;
            let ss = &(*(*uc).uc_mcontext).__ss;
            s.tid = teb::current_thread_id();
            let t = teb::current();
            if !t.is_null() {
                s.wait = (t.add(teb::TEB_WAIT_NOTE) as *const [u64; 4]).read();
            }
            #[cfg(target_arch = "x86_64")]
            {
                (s.rip, s.rsp, s.rbp) = (ss.__rip as usize, ss.__rsp as usize, ss.__rbp as usize);
            }
            // (The host's own program counter, stack and frame pointers: the guest's are in
            // the translator's state.)
            #[cfg(target_arch = "aarch64")]
            {
                (s.rip, s.rsp, s.rbp) = (ss.__pc as usize, ss.__sp as usize, ss.__fp as usize);
            }
            let me = libc::pthread_self();
            libc::pthread_getname_np(me, s.name.as_mut_ptr() as *mut libc::c_char, s.name.len());
            let top = libc::pthread_get_stackaddr_np(me) as usize;
            let size = libc::pthread_get_stacksize_np(me);
            let on_stack = |p: usize| p >= top.saturating_sub(size) && p + 16 <= top;
            // Host frames: the frame-pointer chain (guest code keeps none, so it ends there).
            let (mut fp, mut n) = (s.rbp, 0);
            while n < HOST_FRAMES && fp & 7 == 0 && on_stack(fp) && fp >= s.rsp {
                let next = (fp as *const usize).read();
                s.host[n] = (fp as *const usize).add(1).read();
                n += 1;
                if next <= fp {
                    break;
                }
                fp = next;
            }
            s.host_n = n;
            let mut words = 0;
            let mut p = s.rsp & !7;
            // (Where the guest is translated its stack is not the host thread's: the words
            // that hold its return addresses are on the stack the TEB names, from the
            // guest's RSP: in translated code FEXCore keeps it in x8, inside a host service
            // it is in the translator's state. Without this a dump named no guest frame.)
            #[cfg(target_arch = "aarch64")]
            let (mut p, top, on_stack) = {
                let _ = (p, top, on_stack);
                let (mut from, mut end) = (0usize, 0usize);
                if !t.is_null() {
                    let (base, limit) = (
                        (t.add(teb::TEB_STACK_BASE) as *const usize).read(),
                        (t.add(teb::TEB_STACK_LIMIT) as *const usize).read(),
                    );
                    let (in_jit, state_rsp) = crash::JIT_INFO.get().map_or((false, 0), |j| {
                        ((j.is_jit)(ss.__pc), (j.guest_rsp)() as usize)
                    });
                    let x8 = ss.__x[8] as usize;
                    if let Some(g) = guest_stack_start(base, limit, in_jit, x8, state_rsp) {
                        (from, end) = (g & !7, base);
                    }
                }
                s.guest_rsp = from;
                (from, end, move |q: usize| q != 0 && q + 8 <= end)
            };
            if on_stack(p) {
                let limit = CAPTURE_WORDS.load(Ordering::Relaxed).min(STACK_WORDS);
                while words < limit && p + 8 <= top {
                    s.stack[words] = (p as *const usize).read();
                    words += 1;
                    p += 8;
                }
            }
            s.stack_n = words;
        }
        DONE.fetch_add(1, Ordering::SeqCst);
    }
}

/// The host's own code: the `__TEXT` segments of the images loaded outside the dyld shared
/// cache when [`note_host_images`] ran (the executable, any bundled library), and the shared
/// cache as one range. Start and end addresses.
static HOST_TEXT: OnceLock<Vec<(usize, usize)>> = OnceLock::new();

/// Lists the host's images, once, at start (ordinary code, never a signal handler).
pub fn note_host_images() {
    HOST_TEXT.get_or_init(|| {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_header(index: u32) -> *const u32;
            fn _dyld_get_shared_cache_range(length: *mut usize) -> *const libc::c_void;
        }
        let mut ranges = Vec::new();
        // SAFETY: dyld's own tables; the headers are mapped images' and stay so.
        unsafe {
            let mut len = 0usize;
            let cache = _dyld_get_shared_cache_range(&mut len) as usize;
            if cache != 0 && len != 0 {
                ranges.push((cache, cache + len));
            }
            for i in 0.._dyld_image_count() {
                let header = _dyld_get_image_header(i);
                if header.is_null() {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(header.cast::<u8>(), 32);
                // (MH_DYLIB_IN_CACHE: covered by the cache's range.)
                if u32::from_le_bytes(bytes[24..28].try_into().unwrap()) & 0x8000_0000 != 0 {
                    continue;
                }
                let (ncmds, sizeofcmds) = (*header.add(4) as usize, *header.add(5) as usize);
                let commands = std::slice::from_raw_parts(
                    header.cast::<u8>().add(32),
                    sizeofcmds.min(1 << 20),
                );
                if let Some(size) = text_size(commands, ncmds) {
                    ranges.push((header as usize, header as usize + size));
                }
            }
        }
        ranges
    });
}

/// The `vmsize` of the `__TEXT` segment among a 64-bit Mach-O's `ncmds` load commands.
fn text_size(commands: &[u8], ncmds: usize) -> Option<usize> {
    let mut at = 0;
    for _ in 0..ncmds {
        let head = commands.get(at..at + 8)?;
        let (cmd, size) = (
            u32::from_le_bytes(head[..4].try_into().unwrap()),
            u32::from_le_bytes(head[4..].try_into().unwrap()) as usize,
        );
        if size < 8 {
            return None;
        }
        // (LC_SEGMENT_64: segname at +8, vmaddr at +24, vmsize at +32.)
        if cmd == 0x19 && commands.get(at + 8..at + 24)?.starts_with(b"__TEXT\0") {
            return Some(
                u64::from_le_bytes(commands.get(at + 32..at + 40)?.try_into().unwrap()) as usize,
            );
        }
        at += size;
    }
    None
}

/// Whether `pc` is code of a host image known at start.
pub fn in_host_image(pc: usize) -> bool {
    HOST_TEXT
        .get()
        .is_some_and(|r| r.iter().any(|&(a, e)| a <= pc && pc < e))
}

/// `dladdr`, only for an address inside a host image known at start. For any other address
/// dyld looks for a Mach-O header at the start of the mapping that holds it: a read of
/// memory that is not the host's to read. Run wa24 died so in the middle of a thread dump:
/// a bus error inside dyld at the first page of a file-backed r-x mapping
/// (0x760010c000+0x1180000) that a captured stack word pointed into. Every address a dump,
/// a profile or a fatal report names goes through here.
pub fn dladdr_host(pc: usize) -> Option<libc::Dl_info> {
    if !in_host_image(pc) {
        return None;
    }
    // SAFETY: an out-parameter call, for an address inside a loaded image.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        (libc::dladdr(pc as *const libc::c_void, &mut info) != 0).then_some(info)
    }
}

fn host_symbol(pc: usize) -> String {
    if let Some(info) = dladdr_host(pc)
        && !info.dli_sname.is_null()
    {
        // SAFETY: dladdr gave a C string.
        let name = unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_string_lossy();
        return format!("{name}+{:#x}", pc - info.dli_saddr as usize);
    }
    format!("{pc:#x}")
}

fn describe_pc(pc: usize) -> String {
    if module::find_by_addr(pc).is_some() {
        module::describe(pc)
    } else {
        host_symbol(pc)
    }
}

/// Synchronous signals taken so far, by kind (SIGILL, SIGSEGV/SIGBUS, SIGTRAP, other), and
/// where the latest of each kind was raised. Each one costs a signal round trip, so a hot
/// loop that keeps raising them (an emulated instruction, a guest exception) shows up here.
static SIGNALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SIGNAL_RIP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// SIGILL and SIGSEGV counts by the address that raised them: an open-addressed table
/// filled from the signal handler without locks (a full table just stops taking new
/// addresses).
const TRAP_SLOTS: usize = 4096;
static TRAP_AT: [AtomicU64; TRAP_SLOTS] = [const { AtomicU64::new(0) }; TRAP_SLOTS];
static TRAP_COUNT: [AtomicU64; TRAP_SLOTS] = [const { AtomicU64::new(0) }; TRAP_SLOTS];

fn count_trap_site(rip: u64) {
    let mut i = (rip.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % TRAP_SLOTS;
    for _ in 0..64 {
        let at = TRAP_AT[i].load(Ordering::Relaxed);
        if at == rip
            || (at == 0
                && TRAP_AT[i]
                    .compare_exchange(0, rip, Ordering::Relaxed, Ordering::Relaxed)
                    .map_or_else(|now| now == rip, |_| true))
        {
            TRAP_COUNT[i].fetch_add(1, Ordering::Relaxed);
            return;
        }
        i = (i + 1) % TRAP_SLOTS;
    }
}

/// The trap sites with the most signals so far, most first.
pub fn trap_sites(most: usize) -> Vec<(u64, u64)> {
    let mut all: Vec<(u64, u64)> = (0..TRAP_SLOTS)
        .map(|i| {
            (
                TRAP_AT[i].load(Ordering::Relaxed),
                TRAP_COUNT[i].load(Ordering::Relaxed),
            )
        })
        .filter(|s| s.0 != 0)
        .collect();
    all.sort_by_key(|s| std::cmp::Reverse(s.1));
    all.truncate(most);
    all
}

/// Total signals of each kind so far: SIGILL, SIGSEGV/SIGBUS, SIGTRAP, other.
pub fn signal_totals() -> [u64; 4] {
    std::array::from_fn(|i| SIGNALS[i].load(Ordering::Relaxed))
}

pub fn count_signal(sig: libc::c_int, rip: u64) {
    let i = match sig {
        libc::SIGILL => 0,
        libc::SIGSEGV | libc::SIGBUS => 1,
        libc::SIGTRAP => 2,
        _ => 3,
    };
    SIGNALS[i].fetch_add(1, Ordering::Relaxed);
    SIGNAL_RIP[i].store(rip, Ordering::Relaxed);
    if i < 2 {
        count_trap_site(rip);
    }
}

fn signal_report(out: &mut String) {
    for (i, name) in ["SIGILL", "SIGSEGV/SIGBUS", "SIGTRAP", "other"]
        .iter()
        .enumerate()
    {
        let n = SIGNALS[i].load(Ordering::Relaxed);
        if n != 0 {
            let _ = writeln!(
                out,
                "[xhost] signals: {n} {name}, latest at {}",
                describe_pc(SIGNAL_RIP[i].load(Ordering::Relaxed) as usize)
            );
        }
    }
    let spurious = SPURIOUS_TRAPS.load(Ordering::Relaxed);
    if spurious != 0 {
        let _ = writeln!(
            out,
            "[xhost] signals: {spurious} SIGILL arrived inside a capture's delivery and were returned from"
        );
    }
    for (at, n) in trap_sites(12) {
        let _ = writeln!(out, "[xhost] trap site {}: {n}", describe_pc(at as usize));
    }
}

/// The run of zero bytes around `at` (16-byte aligned), in 16-byte steps and whole pages
/// where it can, at most 256 MiB each way; `None` if the 16 bytes at `at` are not all zero
/// or cannot be read.
fn zero_run(at: usize) -> Option<(usize, usize)> {
    const REACH: usize = 256 << 20;
    let zero = |a: usize, len: usize| read_mem(a, len).is_some_and(|b| b.iter().all(|&x| x == 0));
    if !zero(at, 16) {
        return None;
    }
    let (mut lo, mut hi) = (at, at + 16);
    while at - lo < REACH && lo >= 4096 {
        if lo & 0xFFF == 0 && zero(lo - 4096, 4096) {
            lo -= 4096;
        } else if zero(lo - 16, 16) {
            lo -= 16;
        } else {
            break;
        }
    }
    while hi - at < REACH {
        if hi & 0xFFF == 0 && zero(hi, 4096) {
            hi += 4096;
        } else if zero(hi, 16) {
            hi += 16;
        } else {
            break;
        }
    }
    Some((lo, hi))
}

/// A line of counters from another layer for dumps and profiles (the GPU layer: frames
/// presented).
pub static COUNTER_HOOK: OnceLock<fn() -> String> = OnceLock::new();

/// Frames presented so far, from the GPU layer (set by the binary, which links both):
/// what the paced clock (`XH_CLOCK_PACE_MS`, services/basics.rs) counts frames by.
pub static FRAME_HOOK: OnceLock<fn() -> u64> = OnceLock::new();

/// The counters line, empty without a hook.
pub fn counters() -> String {
    COUNTER_HOOK.get().map(|f| f()).unwrap_or_default()
}

/// What another layer has to say about the register values at a fatal fault (the GPU
/// backend: its writes into title memory near them).
pub static FATAL_HOOK: OnceLock<fn(&[u64]) -> String> = OnceLock::new();

/// At a fatal signal: the GPU backend's note about the fault address (its title memory
/// directory's last operations on pieces); lock-free, no allocation.
pub static FAULT_NOTE: OnceLock<fn(usize)> = OnceLock::new();

/// At an unhandled title access violation: the GPU backend's note on a faulting pointer
/// that is float data (which builder ranges cover the memory around the registers).
pub static FLOAT_POINTER_NOTE: OnceLock<fn(u64, &[u64; 16])> = OnceLock::new();

/// At a trap the title's code raised itself (a failed assertion): the GPU backend's note on
/// which structure-builder ranges share a 64 KiB page with what the guest's registers
/// (RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8-R15) point at.
pub static BUILDER_NOTE: OnceLock<fn(&[u64; 16])> = OnceLock::new();

/// For a fault report: the values among `words` (a stretch of the faulting thread's stack,
/// from its stack pointer up) that `wanted` says are worth asking about, with the offset of
/// each from the stack pointer: one a 64 KiB page, none in a page one of `known` (the
/// register values already asked about) lies in, at most `most`. A damaged object's address
/// is often in no register at the fault (run wa26: lost in r8) but still in a slot of the
/// frames above.
pub fn stack_pointers(
    words: &[u64],
    known: &[u64],
    wanted: impl Fn(u64) -> bool,
    most: usize,
) -> Vec<(usize, u64)> {
    let mut pages: Vec<u64> = known.iter().map(|v| v >> 16).collect();
    let mut found = Vec::new();
    for (i, &v) in words.iter().enumerate() {
        if found.len() >= most {
            break;
        }
        if v < 0x1_0000 || pages.contains(&(v >> 16)) || !wanted(v) {
            continue;
        }
        pages.push(v >> 16);
        found.push((i * 8, v));
    }
    found
}

/// At a fatal fault: what each register points at, and how far zeroed memory extends
/// around it (a null pointer read from an object is often part of a larger cleared or
/// never-filled range, whose bounds say who owns it).
pub fn dump_register_memory(regs: &[(&str, u64)]) {
    let mut out = String::new();
    if let Some(hook) = FATAL_HOOK.get() {
        let values: Vec<u64> = regs
            .iter()
            .map(|r| r.1)
            .filter(|&v| v > 0x10000 && module::find_by_addr(v as usize).is_none())
            .collect();
        eprintln!(
            "[xhost] fault report: asking the GPU backend about {} register values",
            values.len()
        );
        eprint!("{}", hook(&values));
    }
    // The 64 KiB around what each register points at, as files beside the
    // run's pictures (`XH_GPU_SCREENSHOT`): how far damaged memory reaches.
    if let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
        let mut blocks: Vec<usize> = Vec::new();
        for &(name, value) in regs {
            let block = value as usize & !0xFFFF;
            if value < 0x10000
                || module::find_by_addr(value as usize).is_some()
                || blocks.contains(&block)
                || blocks.len() >= 10
            {
                continue;
            }
            let mut bytes = Vec::with_capacity(0x10000);
            let mut any = false;
            for page in (block..block + 0x10000).step_by(0x1000) {
                match read_mem(page, 0x1000) {
                    Some(b) => {
                        any = true;
                        bytes.extend_from_slice(&b);
                    }
                    None => bytes.extend_from_slice(&[0xEE; 0x1000]),
                }
            }
            if !any {
                continue;
            }
            blocks.push(block);
            let path = std::path::PathBuf::from(&dir).join(format!("fault-{name}-{block:x}.bin"));
            if std::fs::write(&path, &bytes).is_ok() {
                let _ = writeln!(
                    out,
                    "[xhost] {name}: the block from {block:#x} written to {}",
                    path.display()
                );
            }
        }
    }
    {
        let values: Vec<u64> = regs.iter().map(|r| r.1).filter(|&v| v > 0x10000).collect();
        out.push_str(&crate::services::memory::track::at_fault(&values));
    }
    for &(name, value) in regs {
        let at = value as usize & !0xF;
        if module::find_by_addr(at).is_some() {
            continue;
        }
        let Some(bytes) = read_mem(at, 0x60) else {
            continue;
        };
        let _ = write!(out, "[xhost] {name} -> {at:#x}:");
        for (i, b) in bytes.iter().enumerate() {
            let _ = write!(out, "{}{b:02x}", if i % 8 == 0 { " " } else { "" });
        }
        let _ = writeln!(out);
        if let Some((lo, hi)) = zero_run(at) {
            let _ = writeln!(
                out,
                "[xhost]   zero from {lo:#x} to {hi:#x} ({} bytes)",
                hi - lo
            );
        }
    }
    eprint!("{out}");
}

/// While alive, records in the TEB which handles the calling thread waits on.
pub struct WaitNote(*mut [u64; 4]);

impl WaitNote {
    pub fn new(handles: &[u64]) -> WaitNote {
        let t = teb::current();
        if t.is_null() {
            return WaitNote(std::ptr::null_mut());
        }
        let p = unsafe { t.add(teb::TEB_WAIT_NOTE) } as *mut [u64; 4];
        let mut note = [0u64; 4];
        note[0] = handles.len().min(3) as u64;
        for (slot, h) in note[1..].iter_mut().zip(handles) {
            *slot = *h;
        }
        unsafe { p.write(note) };
        WaitNote(p)
    }
}

impl Drop for WaitNote {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { (*self.0)[0] = 0 };
        }
    }
}

/// The pointer-sized value at `addr`, 0 when it cannot be read (probe logs show what an
/// argument points at, e.g. an object's vtable).
fn read_ptr(addr: u64) -> u64 {
    read_mem(addr as usize, 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// Read guest memory without faulting on unmapped addresses.
pub fn read_mem(addr: usize, len: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; len];
    let mut got = 0u64;
    let kr = unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            addr as u64,
            len as u64,
            buf.as_mut_ptr() as u64,
            &mut got,
        )
    };
    (kr == 0 && got as usize == len).then_some(buf)
}

/// Resolve one XH_PEEK item to (address, length). `k` leading stars dereference `k` times:
/// with `**A+o1+o2` the address is `read(read(A) + o1) + o2`.
fn peek_target(item: &str, read_ptr: &dyn Fn(usize) -> Option<usize>) -> Option<(usize, usize)> {
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let (place, len) = item.rsplit_once(':').unwrap_or((item, "8"));
    let len = hex(len)?.min(0x400);
    let stars = place.chars().take_while(|&c| c == '*').count();
    let mut parts = place[stars..].split('+');
    let mut addr = hex(parts.next()?)?;
    let offsets: Vec<usize> = parts.map(hex).collect::<Option<_>>()?;
    if offsets.len() > stars.max(1) || (stars == 0 && !offsets.is_empty()) {
        return None;
    }
    for i in 0..stars {
        addr = read_ptr(addr)?.wrapping_add(offsets.get(i).copied().unwrap_or(0));
    }
    Some((addr, len))
}

fn peek(out: &mut String) {
    let Ok(spec) = std::env::var("XH_PEEK") else {
        return;
    };
    let read_ptr = |a: usize| read_mem(a, 8).map(|b| usize::from_le_bytes(b.try_into().unwrap()));
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let _ = write!(out, "[xhost] peek {item} ");
        match peek_target(item, &read_ptr).and_then(|(a, len)| read_mem(a, len).map(|b| (a, b))) {
            Some((a, bytes)) => {
                let _ = write!(out, "@{a:#x}:");
                for (i, b) in bytes.iter().enumerate() {
                    let _ = write!(out, "{}{b:02x}", if i % 4 == 0 { " " } else { "" });
                }
                let _ = writeln!(out);
            }
            None => {
                let _ = writeln!(out, "unreadable");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Call probes: an int3 over the `push r64` that opens a guest function; the trap handler
// counts the call, performs the push itself and resumes after it.
// ---------------------------------------------------------------------------------------------

struct Probe {
    addr: usize,
    /// Length of the replaced `push` (1, or 2 with a REX prefix) and the register it pushes.
    len: usize,
    reg: usize,
    hits: AtomicU64,
    last_tid: AtomicU32,
    last_ms: AtomicU64,
}

static PROBES: OnceLock<Vec<Probe>> = OnceLock::new();
/// How many calls of each probe are logged (XH_PROBE_LOG, default 3).
static PROBE_LOG: AtomicU64 = AtomicU64::new(3);
static START: OnceLock<std::time::Instant> = OnceLock::new();

pub(crate) fn now_ms() -> u64 {
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Decode `push r64` at `p`: (instruction length, register number).
unsafe fn decode_push(p: *const u8) -> Option<(usize, usize)> {
    match (*p, *p.add(1)) {
        (b @ 0x50..=0x57, _) => Some((1, (b - 0x50) as usize)),
        (0x41, b @ 0x50..=0x57) => Some((2, (b - 0x50) as usize + 8)),
        _ => None,
    }
}

/// Place the probes named by XH_PROBE. Call after the images are mapped and before guest code runs.
pub fn arm_probes() {
    let Ok(spec) = std::env::var("XH_PROBE") else {
        return;
    };
    now_ms();
    if let Some(n) = std::env::var("XH_PROBE_LOG")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        PROBE_LOG.store(n, Ordering::Relaxed);
    }
    let mut probes = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Ok(addr) = usize::from_str_radix(item.trim_start_matches("0x"), 16) else {
            continue;
        };
        if module::find_by_addr(addr).is_none() {
            eprintln!("[xhost] probe {addr:#x}: not in a guest image");
            continue;
        }
        unsafe {
            let Some((len, reg)) = decode_push(addr as *const u8) else {
                eprintln!("[xhost] probe {addr:#x}: the function does not start with `push r64`");
                continue;
            };
            let page = addr & !0xFFF;
            let span = if (addr & 0xFFF) + len <= 0x1000 {
                0x1000
            } else {
                0x2000
            };
            if libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE,
            ) != 0
            {
                eprintln!("[xhost] probe {addr:#x}: cannot make the page writable");
                continue;
            }
            (addr as *mut u8).write(0xCC);
            libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_EXEC,
            );
            probes.push(Probe {
                addr,
                len,
                reg,
                hits: AtomicU64::new(0),
                last_tid: AtomicU32::new(0),
                last_ms: AtomicU64::new(0),
            });
        }
    }
    eprintln!("[xhost] {} call probes armed", probes.len());
    let _ = PROBES.set(probes);
}

/// SIGTRAP entry: true if the trap was one of our probes (the thread state then resumes
/// after the replaced `push`).
#[cfg(target_arch = "x86_64")]
pub unsafe fn probe_hit(ss: &mut libc::__darwin_x86_thread_state64) -> bool {
    let Some(probes) = PROBES.get() else {
        return false;
    };
    let at = (ss.__rip as usize).wrapping_sub(1);
    let Some(p) = probes.iter().find(|p| p.addr == at) else {
        return false;
    };
    let n = p.hits.fetch_add(1, Ordering::Relaxed) + 1;
    let tid = teb::current_thread_id();
    p.last_tid.store(tid, Ordering::Relaxed);
    p.last_ms.store(now_ms(), Ordering::Relaxed);
    if n <= PROBE_LOG.load(Ordering::Relaxed) {
        let ret = (ss.__rsp as *const usize).read();
        eprintln!(
            "[xhost] probe {} call {n} on thread {tid:x} from {} at {} ms (rcx {:#x} -> {:#x}, rdx {:#x} -> {:#x}, r8 {:#x})",
            module::describe(at),
            module::describe(ret),
            now_ms(),
            ss.__rcx,
            read_ptr(ss.__rcx),
            ss.__rdx,
            read_ptr(ss.__rdx),
            ss.__r8
        );
    }
    let regs = [
        ss.__rax, ss.__rcx, ss.__rdx, ss.__rbx, ss.__rsp, ss.__rbp, ss.__rsi, ss.__rdi, ss.__r8,
        ss.__r9, ss.__r10, ss.__r11, ss.__r12, ss.__r13, ss.__r14, ss.__r15,
    ];
    ss.__rsp -= 8;
    (ss.__rsp as *mut u64).write(regs[p.reg]);
    ss.__rip = (at + p.len) as u64;
    true
}

fn probe_report(out: &mut String) {
    let Some(probes) = PROBES.get() else { return };
    for p in probes {
        let _ = writeln!(
            out,
            "[xhost] probe {}: {} calls, last on thread {:x} at {} ms (now {} ms)",
            module::describe(p.addr),
            p.hits.load(Ordering::Relaxed),
            p.last_tid.load(Ordering::Relaxed),
            p.last_ms.load(Ordering::Relaxed),
            now_ms()
        );
    }
}

/// One capture of every other thread for the profiler: `f` sees each thread's slot. Uses a
/// block kept for the purpose and copies only `words` stack words per thread. Returns
/// false when a dump is in progress (nothing captured).
pub(crate) fn capture_round(words: usize, mut f: impl FnMut(&Slot)) -> bool {
    static BLOCK: std::sync::atomic::AtomicPtr<Slot> = AtomicPtr::new(std::ptr::null_mut());
    if BUSY.swap(true, Ordering::SeqCst) {
        return false;
    }
    unsafe {
        let mut slots = BLOCK.load(Ordering::SeqCst);
        if slots.is_null() {
            slots =
                std::alloc::alloc_zeroed(std::alloc::Layout::array::<Slot>(MAX_THREADS).unwrap())
                    as *mut Slot;
            BLOCK.store(slots, Ordering::SeqCst);
        }
        CAPTURE_WORDS.store(words, Ordering::SeqCst);
        CLAIMED.store(0, Ordering::SeqCst);
        DONE.store(0, Ordering::SeqCst);
        SLOTS.store(slots, Ordering::SeqCst);
        let mut list: *mut u32 = std::ptr::null_mut();
        let mut count = 0u32;
        let mut sent = 0u32;
        if task_threads(mach_task_self_, &mut list, &mut count) == 0 {
            let me = libc::pthread_self();
            for i in 0..count as usize {
                let pt = libc::pthread_from_mach_thread_np(*list.add(i));
                if pt != 0 && pt != me && libc::pthread_kill(pt, libc::SIGUSR2) == 0 {
                    sent += 1;
                }
            }
            vm_deallocate(mach_task_self_, list as usize, count as usize * 4);
        }
        let start = std::time::Instant::now();
        // Not long: a thread that is slow to take the signal is sampled when it does (its
        // slot shows up in a later round).
        while DONE.load(Ordering::SeqCst) < sent && start.elapsed().as_millis() < 12 {
            libc::usleep(100);
        }
        let got = (DONE.load(Ordering::SeqCst) as usize)
            .min(CLAIMED.load(Ordering::SeqCst))
            .min(MAX_THREADS);
        SLOTS.store(std::ptr::null_mut(), Ordering::SeqCst);
        CAPTURE_WORDS.store(STACK_WORDS, Ordering::SeqCst);
        for i in 0..got {
            f(&*slots.add(i));
        }
    }
    BUSY.store(false, Ordering::SeqCst);
    true
}

/// A host address as a symbol with its offset (profiler and dumps).
pub(crate) fn host_symbol_of(pc: usize) -> String {
    host_symbol(pc)
}

/// Print the state of every thread but the caller. Safe to call from the fatal-signal path.
pub fn dump_all_threads(why: &str) {
    if BUSY.swap(true, Ordering::SeqCst) {
        return;
    }
    unsafe {
        let layout = std::alloc::Layout::array::<Slot>(MAX_THREADS).unwrap();
        let slots = std::alloc::alloc_zeroed(layout) as *mut Slot;
        CLAIMED.store(0, Ordering::SeqCst);
        DONE.store(0, Ordering::SeqCst);
        SLOTS.store(slots, Ordering::SeqCst);

        let mut list: *mut u32 = std::ptr::null_mut();
        let mut count = 0u32;
        let mut sent = 0u32;
        if task_threads(mach_task_self_, &mut list, &mut count) == 0 {
            let me = libc::pthread_self();
            for i in 0..count as usize {
                let pt = libc::pthread_from_mach_thread_np(*list.add(i));
                if pt != 0 && pt != me && libc::pthread_kill(pt, libc::SIGUSR2) == 0 {
                    sent += 1;
                }
            }
            vm_deallocate(mach_task_self_, list as usize, count as usize * 4);
        }
        let start = std::time::Instant::now();
        while DONE.load(Ordering::SeqCst) < sent && start.elapsed().as_millis() < 3000 {
            libc::usleep(1000);
        }
        let got = (DONE.load(Ordering::SeqCst) as usize)
            .min(CLAIMED.load(Ordering::SeqCst))
            .min(MAX_THREADS);

        let mut out = String::new();
        let _ = writeln!(
            out,
            "\n[xhost] ===== thread dump ({why}): {got} of {sent} threads answered ====="
        );
        let mut order: Vec<usize> = (0..got).collect();
        order.sort_by_key(|&i| ((*slots.add(i)).tid == 0, (*slots.add(i)).tid));
        for i in order {
            let s = &*slots.add(i);
            let name = std::ffi::CStr::from_bytes_until_nul(&s.name)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            let kind = if s.tid != 0 {
                format!("guest thread {:x}", s.tid)
            } else {
                "host thread".to_string()
            };
            let _ = writeln!(
                out,
                "[xhost] --- {kind} \"{name}\" at {} (rsp {:#x})",
                describe_pc(s.rip),
                s.rsp
            );
            if s.guest_rsp != 0 {
                let _ = writeln!(
                    out,
                    "[xhost]     guest rsp {:#x} ({} stack words read)",
                    s.guest_rsp, s.stack_n
                );
            }
            for (n, &pc) in s.host[..s.host_n].iter().enumerate() {
                let _ = writeln!(out, "[xhost]     h{n:<2} {}", describe_pc(pc));
            }
            for &h in &s.wait[1..1 + (s.wait[0] as usize).min(3)] {
                let what = match crate::handles::get(h) {
                    Some(o) => format!("{} ({})", o.type_name(), o.debug_state()),
                    None => "not a handle".to_string(),
                };
                let _ = writeln!(out, "[xhost]     waiting on handle {h:#x}: {what}");
            }
            if s.tid != 0 {
                let mut shown = 0;
                for &v in &s.stack[..s.stack_n] {
                    if shown >= GUEST_FRAMES {
                        break;
                    }
                    if crash::is_guest_return_address(v) {
                        let _ = writeln!(out, "[xhost]     g{shown:<2} {}", module::describe(v));
                        shown += 1;
                    }
                }
            }
        }
        peek(&mut out);
        probe_report(&mut out);
        signal_report(&mut out);
        let _ = writeln!(out, "[xhost] counters: {} at {} ms", counters(), now_ms());
        let _ = writeln!(out, "[xhost] ===== end of thread dump =====");
        eprint!("{out}");

        SLOTS.store(std::ptr::null_mut(), Ordering::SeqCst);
        // A straggler may still be writing into its slot: leak the block instead of freeing it
        // unless every thread answered.
        if DONE.load(Ordering::SeqCst) >= sent {
            std::alloc::dealloc(slots as *mut u8, layout);
        }
    }
    BUSY.store(false, Ordering::SeqCst);
}

/// SIGILL faults taken at the entry of one of our capture signal's deliveries (below).
static SPURIOUS_TRAPS: AtomicU64 = AtomicU64::new(0);

/// True for a SIGILL that is not an instruction's fault at all: under Rosetta, when a
/// capture signal is delivered to a thread at the moment it reaches an instruction that
/// has to be emulated, the SIGILL for that instruction arrives first thing inside the
/// capture's delivery, with the registers of the signal trampoline's entry (`rdi` our
/// handler, `rdx` the capture's signal number) instead of the instruction's. Nothing is
/// wrong then: the handler runs, returns to the instruction, and the instruction traps
/// again with its own context. So such a SIGILL is simply returned from. (Seen as a
/// fatal "SIGILL at 0x7ff8..." in two runs that trapped 20,000 times a second while dumps
/// were taken.)
#[cfg(target_arch = "x86_64")]
pub fn spurious_trap_in_capture(ss: &libc::__darwin_x86_thread_state64) -> bool {
    let sig = ss.__rdx as libc::c_int;
    let handler = ss.__rdi as usize;
    let ours = (sig == libc::SIGUSR2 && handler == on_capture as *const () as usize)
        || (sig == libc::SIGUSR1 && handler == on_request as *const () as usize);
    if ours && module::find_by_addr(ss.__rip as usize).is_none() {
        SPURIOUS_TRAPS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

extern "C" fn on_request(_sig: libc::c_int) {
    REQUESTED.store(true, Ordering::SeqCst);
}

/// Processor time used since the last call, in cores: by this process, by everything
/// else on the machine, and left idle. A frame rate measured while other work competes
/// for the cores says little, so the stats line carries this next to it.
struct CpuUse {
    at: std::time::Instant,
    ours: f64,
    busy: u64,
    idle: u64,
}

impl CpuUse {
    fn read() -> (f64, u64, u64) {
        // SAFETY: plain out-parameter calls with correctly sized buffers.
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_SELF, &mut ru);
            let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
            let mut load: libc::host_cpu_load_info = std::mem::zeroed();
            let mut n = libc::HOST_CPU_LOAD_INFO_COUNT;
            #[allow(deprecated)]
            libc::host_statistics(
                libc::mach_host_self(),
                libc::HOST_CPU_LOAD_INFO,
                (&raw mut load).cast(),
                &mut n,
            );
            let t = load.cpu_ticks;
            (
                secs(ru.ru_utime) + secs(ru.ru_stime),
                t[0] as u64 + t[1] as u64 + t[3] as u64,
                t[2] as u64,
            )
        }
    }

    fn new() -> CpuUse {
        let (ours, busy, idle) = Self::read();
        CpuUse {
            at: std::time::Instant::now(),
            ours,
            busy,
            idle,
        }
    }

    fn since_last(&mut self) -> String {
        let (ours, busy, idle) = Self::read();
        let secs = self.at.elapsed().as_secs_f64().max(1e-3);
        // Ticks are hundredths of a second, summed over the processors; the counters wrap.
        let all = busy.wrapping_sub(self.busy) as u32 as f64 / 100.0 / secs;
        let free = idle.wrapping_sub(self.idle) as u32 as f64 / 100.0 / secs;
        let mine = (ours - self.ours) / secs;
        *self = CpuUse {
            at: std::time::Instant::now(),
            ours,
            busy,
            idle,
        };
        format!(
            "cores: {mine:.1} this process, {:.1} others, {free:.1} idle",
            (all - mine).max(0.0)
        )
    }
}

/// Memory, for the stats line: this process's resident size and physical footprint (what
/// the system charges it: resident, compressed and swapped pages of its own), asked of the
/// kernel from inside the process (`proc_pid_rusage`; nothing attaches to it), and the
/// machine's free memory, swap in use and paging since the last line.
struct MemUse {
    swapouts: u64,
    swapins: u64,
    pageins: u64,
    compressions: u64,
}

impl MemUse {
    /// Free pages, swap-outs, swap-ins, page-ins, compressions; bytes of swap in use.
    fn machine() -> ([u64; 5], u64) {
        // SAFETY: plain out-parameter calls with correctly sized buffers.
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
            let mut swap: libc::xsw_usage = std::mem::zeroed();
            let mut len = size_of::<libc::xsw_usage>();
            libc::sysctlbyname(
                c"vm.swapusage".as_ptr(),
                (&raw mut swap).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            );
            (
                [
                    u64::from(vm.free_count) + u64::from(vm.speculative_count),
                    vm.swapouts,
                    vm.swapins,
                    vm.pageins,
                    vm.compressions,
                ],
                swap.xsu_used,
            )
        }
    }

    fn new() -> MemUse {
        let ([_, swapouts, swapins, pageins, compressions], _) = Self::machine();
        MemUse {
            swapouts,
            swapins,
            pageins,
            compressions,
        }
    }

    fn since_last(&mut self) -> String {
        // SAFETY: an out-parameter call with the buffer of the flavour asked for.
        let (resident, footprint, peak) = unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut info).cast());
            (
                info.ri_resident_size,
                info.ri_phys_footprint,
                info.ri_lifetime_max_phys_footprint,
            )
        };
        // What the footprint is made of (`task_info`, `TASK_VM_INFO`: 64-bit words; anonymous
        // memory resident and compressed, and what the ledgers tag as graphics and as
        // purgeable-but-kept, where Metal's allocations are charged).
        let parts = {
            unsafe extern "C" {
                fn task_info(task: u32, flavor: u32, info: *mut u64, count: *mut u32) -> i32;
            }
            let mut words = [0u64; 96];
            let mut count = 192u32;
            // SAFETY: the buffer holds `count` 32-bit units; the kernel fills what it has.
            let ok =
                unsafe { task_info(libc::mach_task_self(), 22, words.as_mut_ptr(), &mut count) }
                    == 0;
            if ok {
                format!(
                    " = internal {} + compressed {} + purgeable kept {} + graphics {} MB (+ the rest)",
                    words[6] >> 20,
                    words[15] >> 20,
                    (words[22] + words[23]) >> 20,
                    (words[34] + words[35]) >> 20
                )
            } else {
                String::new()
            }
        };
        let ([free, swapouts, swapins, pageins, compressions], swap) = Self::machine();
        // (The kernel counts in its own pages: 16 KiB on this hardware, whatever the
        // page size this process is shown.)
        let page = 16384u64;
        let out = format!(
            "memory: rss {} MB, footprint {} MB (peak {}){parts}; machine: free {} MB, swap used {} MB, since last: swapped out {} MB, in {} MB, paged in {} MB, compressed {} MB",
            resident >> 20,
            footprint >> 20,
            peak >> 20,
            (free * page) >> 20,
            swap >> 20,
            (swapouts.wrapping_sub(self.swapouts) * page) >> 20,
            (swapins.wrapping_sub(self.swapins) * page) >> 20,
            (pageins.wrapping_sub(self.pageins) * page) >> 20,
            (compressions.wrapping_sub(self.compressions) * page) >> 20,
        );
        *self = MemUse {
            swapouts,
            swapins,
            pageins,
            compressions,
        };
        out
    }
}

/// The machine's thermal state as macOS reports it to apps (`NSProcessInfo.thermalState`:
/// 0 nominal, 1 fair, 2 serious, 3 critical); `None` where the class is not there. On this
/// fanless machine a run at 1 took up to twice the processor time for the same work, so each
/// stats line says it. Through the Objective-C runtime's C functions: this crate has no
/// Objective-C crate of its own, and adding one would change the lock file. The binary links
/// Foundation (objc2-foundation); the link line below makes sure of it.
#[cfg(target_os = "macos")]
fn thermal_state() -> Option<i64> {
    use std::ffi::c_void;
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const std::ffi::c_char) -> *mut c_void;
        fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}
    // SAFETY: `objc_msgSend` is called through the exact type of each method
    // (`+[NSProcessInfo processInfo]` returns the shared object, `-thermalState` an
    // `NSInteger`), as arm64 requires; the pool collects anything Foundation autoreleases.
    unsafe {
        let class = objc_getClass(c"NSProcessInfo".as_ptr());
        if class.is_null() {
            return None;
        }
        let pool = objc_autoreleasePoolPush();
        let send_object: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let send_integer: unsafe extern "C" fn(*mut c_void, *mut c_void) -> isize =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let info = send_object(class, sel_registerName(c"processInfo".as_ptr()));
        let state = (!info.is_null())
            .then(|| send_integer(info, sel_registerName(c"thermalState".as_ptr())) as i64);
        objc_autoreleasePoolPop(pool);
        state
    }
}
#[cfg(not(target_os = "macos"))]
fn thermal_state() -> Option<i64> {
    None
}

/// `XH_STATS=<seconds>`: a line of counters that often, from a thread of its own: frames
/// presented, signals by kind, processor time (ours, everyone else's, idle), the wait
/// counters of `handles`, probe totals. Unlike a dump it interrupts no thread.
fn stats_ticker() {
    let Some(every) = std::env::var("XH_STATS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
    else {
        return;
    };
    now_ms();
    let _ = std::thread::Builder::new().name("xhost-stats".into()).spawn(move || {
        let mut cpu = CpuUse::new();
        let mut memory = MemUse::new();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(every));
            let t = signal_totals();
            let mut out = format!(
                "[xhost] stats at {} ms: {}; signals {} SIGILL {} SIGSEGV {} SIGTRAP; {}; {}; {}",
                now_ms(),
                counters(),
                t[0],
                t[1],
                t[2],
                cpu.since_last(),
                memory.since_last(),
                crate::handles::wait_stats()
            );
            if let Some(audio) = crate::services::sys_misc::audio_stats() {
                let _ = write!(out, "; {audio}");
            }
            if let Some(probes) = PROBES.get() {
                for p in probes {
                    let _ = write!(out, "; probe {:#x} {}", p.addr, p.hits.load(Ordering::Relaxed));
                }
            }
            // (Last, so no reader of the fields before it is moved.)
            if let Some(thermal) = thermal_state() {
                let _ = write!(out, "; thermal={thermal}");
            }
            eprintln!("{out}");
            // `XH_MEM_CENSUS=1`: where that footprint is (services/memory/census.rs).
            if let Some(census) = crate::services::memory::census::line(now_ms() as u32) {
                eprintln!("{census}");
            }
            // `XH_MEM_VM_TIMES=1`: the memory manager's lock (services/memory/vm.rs).
            if let Some(times) = crate::services::memory::vm::times_line() {
                eprintln!("{times}");
            }
        }
    });
}

/// Read the environment and install the handlers and tickers that were asked for.
pub fn install() {
    note_host_images();
    crate::services::memory::pin::start();
    let dumps = std::env::var("XH_DUMP_THREADS").ok();
    let sampling = std::env::var("XH_SAMPLE").ok();
    if dumps.is_none() && sampling.is_none() {
        stats_ticker();
        return;
    }
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_capture as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigaction(libc::SIGUSR2, &sa, std::ptr::null_mut());
    }
    if let Some(spec) = sampling {
        crate::prof::start(&spec);
    }
    stats_ticker();
    let Some(v) = dumps else { return };
    ENABLED.store(true, Ordering::SeqCst);
    let every = v.parse::<u64>().ok().filter(|&n| n > 1);
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_request as *const () as usize;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGUSR1, &sa, std::ptr::null_mut());
    }
    let _ = std::thread::Builder::new()
        .name("xhost-dbg".into())
        .spawn(move || {
            let mut last = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                let periodic = every.is_some_and(|n| last.elapsed().as_secs() >= n);
                if REQUESTED.swap(false, Ordering::SeqCst) || periodic {
                    last = std::time::Instant::now();
                    dump_all_threads(if periodic { "periodic" } else { "SIGUSR1" });
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_items() {
        // A fake memory: [0x100] = 0x200, [0x210] = 0x300.
        let mem = |a: usize| match a {
            0x100 => Some(0x200),
            0x210 => Some(0x300),
            _ => None,
        };
        assert_eq!(peek_target("1234:10", &mem), Some((0x1234, 0x10)));
        assert_eq!(peek_target("0x1234", &mem), Some((0x1234, 8)));
        assert_eq!(peek_target("*100+10:4", &mem), Some((0x210, 4)));
        assert_eq!(peek_target("*100:4", &mem), Some((0x200, 4)));
        assert_eq!(peek_target("**100+10+8:20", &mem), Some((0x308, 0x20)));
        assert_eq!(peek_target("*999+10:4", &mem), None, "unreadable pointer");
        assert_eq!(
            peek_target("100+10:4", &mem),
            None,
            "an offset needs a dereference"
        );
        assert_eq!(
            peek_target("*100+1+2:4", &mem),
            None,
            "more offsets than dereferences"
        );
        assert_eq!(peek_target("zz:4", &mem), None);
        assert_eq!(
            peek_target("100:fffff", &mem),
            Some((0x100, 0x400)),
            "length is capped"
        );
    }

    #[test]
    fn zero_runs_are_measured_both_ways() {
        // Three pages: data, then zeros from 0x30 before the middle page's end... laid out as
        // [0x5A x 4096+0x100][zeros x 4096+0x200][0x5A ...].
        let mut block = vec![0x5Au8; 4 * 4096];
        let base = (block.as_mut_ptr() as usize + 4095) & !4095;
        let (lo, hi) = (base + 4096 + 0x100, base + 2 * 4096 + 0x300);
        unsafe { std::ptr::write_bytes(lo as *mut u8, 0, hi - lo) };
        assert_eq!(zero_run(lo + 0x40), Some((lo, hi)));
        assert_eq!(zero_run(hi - 16), Some((lo, hi)));
        assert_eq!(zero_run(lo - 16), None, "not zero there");
        assert_eq!(zero_run(16), None, "unreadable");
    }

    #[test]
    fn push_decoding() {
        unsafe {
            assert_eq!(decode_push([0x56u8, 0x48].as_ptr()), Some((1, 6))); // push rsi
            assert_eq!(decode_push([0x41u8, 0x57].as_ptr()), Some((2, 15))); // push r15
            assert_eq!(decode_push([0x55u8, 0x00].as_ptr()), Some((1, 5))); // push rbp
            assert_eq!(decode_push([0x48u8, 0x83].as_ptr()), None); // sub rsp, imm8
            assert_eq!(decode_push([0x41u8, 0x8B].as_ptr()), None);
        }
    }

    #[test]
    fn read_mem_is_fault_free() {
        let v = [1u8, 2, 3, 4];
        assert_eq!(read_mem(v.as_ptr() as usize, 4), Some(vec![1, 2, 3, 4]));
        assert_eq!(read_mem(8, 4), None, "the zero page is not mapped");
    }

    #[test]
    fn probe_pushes_and_resumes() {
        // A probe over `push rsi` at the start of a private code buffer, hit by hand:
        // the handler must count, perform the push and skip the instruction.
        unsafe {
            let code = Box::leak(Box::new([0x56u8, 0xC3]));
            let addr = code.as_ptr() as usize;
            let _ = PROBES.set(vec![Probe {
                addr,
                len: 1,
                reg: 6,
                hits: AtomicU64::new(0),
                last_tid: AtomicU32::new(0),
                last_ms: AtomicU64::new(0),
            }]);
            let Some(p) = PROBES.get().and_then(|v| v.iter().find(|p| p.addr == addr)) else {
                return;
            };
            let mut stack = [0u64; 8];
            let mut ss: libc::__darwin_x86_thread_state64 = std::mem::zeroed();
            ss.__rsp = stack.as_mut_ptr().add(4) as u64;
            ss.__rsi = 0x1122_3344_5566_7788;
            ss.__rip = addr as u64 + 1; // after the int3
            stack[4] = addr as u64; // "return address" the first-call log reads
            assert!(probe_hit(&mut ss));
            assert_eq!(ss.__rip, addr as u64 + 1);
            assert_eq!(ss.__rsp, stack.as_ptr().add(3) as u64);
            assert_eq!(stack[3], 0x1122_3344_5566_7788);
            assert_eq!(p.hits.load(Ordering::Relaxed), 1);
            ss.__rip = 0x1234;
            assert!(!probe_hit(&mut ss), "a trap elsewhere is not ours");
        }
    }
}

#[cfg(test)]
mod host_image_tests {
    #[test]
    fn only_addresses_in_host_images_are_given_to_dyld() {
        super::note_host_images();
        // This function is the test executable's own code; libc's `getpid` is the shared cache's.
        assert!(super::in_host_image(
            only_addresses_in_host_images_are_given_to_dyld as usize
        ));
        assert!(super::in_host_image(libc::getpid as usize));
        assert!(super::dladdr_host(libc::getpid as usize).is_some());
        // A mapping of our own (as a title image, a file view or translated code is): never.
        // SAFETY: a fresh anonymous page.
        let page = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                0x4000,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as usize;
        assert!(!super::in_host_image(page + 8) && super::dladdr_host(page + 8).is_none());
        assert!(!super::in_host_image(0) && !super::in_host_image(usize::MAX));
        assert_eq!(super::host_symbol(page + 8), format!("{:#x}", page + 8));
    }

    #[test]
    fn text_segment_is_found_among_load_commands() {
        let mut c = Vec::new();
        let mut seg = |name: &[u8], vmsize: u64| {
            let mut s = vec![0u8; 72];
            s[..4].copy_from_slice(&0x19u32.to_le_bytes());
            s[4..8].copy_from_slice(&72u32.to_le_bytes());
            s[8..8 + name.len()].copy_from_slice(name);
            s[32..40].copy_from_slice(&vmsize.to_le_bytes());
            c.extend_from_slice(&s);
        };
        seg(b"__PAGEZERO", 0x1_0000_0000);
        seg(b"__TEXT", 0x8000);
        seg(b"__TEXT_EXEC", 0x4000);
        assert_eq!(super::text_size(&c, 3), Some(0x8000));
        assert_eq!(super::text_size(&c, 1), None);
        assert_eq!(super::text_size(&c[..80], 3), None);
    }
}
