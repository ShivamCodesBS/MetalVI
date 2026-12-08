//! Runtime-generated import stubs.
//!
//! Two pools of 16-byte stubs are generated once at startup and then sealed
//! read+execute (Rosetta caches translations, so executed code is never
//! rewritten). Each stub loads its index into r10d and jumps to a shared
//! handler; everything variable lives in data tables indexed by that number.
//!
//!   * unimplemented pool: logs `dll!name` and aborts or returns 0;
//!   * trace pool: logs the call, then tail-jumps to the real target.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const POOL_STUBS: usize = 16384;
#[cfg(target_arch = "x86_64")]
const STUB_SIZE: usize = 16;

pub struct StubInfo {
    pub dll: String,
    pub name: String,
    pub target: usize,
    pub calls: AtomicU64,
}

struct Pool {
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    base: usize,
    next: AtomicUsize,
    infos: Mutex<Vec<&'static StubInfo>>,
    by_key: Mutex<HashMap<String, usize>>,
    /// Where the guest's code is translated a stub is one of `guest.rs`'s, with this
    /// marshaller behind it, and its record is found by the stub's address.
    #[cfg(not(target_arch = "x86_64"))]
    marshal: crate::guest::Marshal,
    #[cfg(not(target_arch = "x86_64"))]
    by_addr: Mutex<HashMap<usize, &'static StubInfo>>,
}

static UNIMPL: OnceLock<Pool> = OnceLock::new();
static TRACE: OnceLock<Pool> = OnceLock::new();
pub static TRACE_ENABLED: AtomicBool = AtomicBool::new(false);
/// `XH_CALL_COUNT=1`: imports go through the trace pool to be counted, without
/// the log (how many times a frame the guest calls the host: what a backend that
/// pays for each crossing, a translator or a virtual machine, must carry).
pub static COUNT_ONLY: AtomicBool = AtomicBool::new(false);
/// 0 = abort on first unimplemented call, 1 = log and return 0.
pub static UNIMPL_RETURNS_ZERO: AtomicBool = AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
unsafe fn make_pool(handler: usize) -> Pool {
    let bytes = 4096 + POOL_STUBS * STUB_SIZE;
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert!(p != libc::MAP_FAILED, "stub pool mmap failed");
    let base = p as usize;
    unsafe {
        // Slot 0 of the header page holds the shared handler address.
        *(base as *mut usize) = handler;
        let stubs = base + 4096;
        for i in 0..POOL_STUBS {
            let s = (stubs + i * STUB_SIZE) as *mut u8;
            // mov r10d, imm32
            *s = 0x41;
            *s.add(1) = 0xBA;
            (s.add(2) as *mut u32).write_unaligned(i as u32);
            // jmp qword ptr [rip+disp32]
            *s.add(6) = 0xFF;
            *s.add(7) = 0x25;
            let disp = base as i64 - (s as i64 + 12);
            (s.add(8) as *mut i32).write_unaligned(disp as i32);
            for k in 12..16 {
                *s.add(k) = 0xCC;
            }
        }
        let r = libc::mprotect(p, bytes, libc::PROT_READ | libc::PROT_EXEC);
        assert_eq!(r, 0, "stub pool mprotect failed");
    }
    Pool {
        base: base + 4096,
        next: AtomicUsize::new(0),
        infos: Mutex::new(Vec::new()),
        by_key: Mutex::new(HashMap::new()),
    }
}

impl Pool {
    fn alloc(&self, dll: &str, name: &str, target: usize) -> usize {
        let key = format!("{dll}!{name}");
        let mut by_key = self.by_key.lock().unwrap();
        if let Some(&a) = by_key.get(&key) {
            return a;
        }
        let i = self.next.fetch_add(1, Ordering::SeqCst);
        assert!(i < POOL_STUBS, "stub pool exhausted");
        let info: &'static StubInfo = Box::leak(Box::new(StubInfo {
            dll: dll.to_string(),
            name: name.to_string(),
            target,
            calls: AtomicU64::new(0),
        }));
        self.infos.lock().unwrap().push(info);
        #[cfg(target_arch = "x86_64")]
        let addr = self.base + i * STUB_SIZE;
        #[cfg(not(target_arch = "x86_64"))]
        let addr = {
            let addr = crate::guest::stub_unique(self.marshal);
            self.by_addr.lock().unwrap().insert(addr, info);
            addr
        };
        by_key.insert(key, addr);
        addr
    }
    #[cfg(target_arch = "x86_64")]
    fn info(&self, idx: u32) -> Option<&'static StubInfo> {
        self.infos.lock().unwrap().get(idx as usize).copied()
    }
}

#[cfg(target_arch = "x86_64")]
pub fn init() {
    unsafe {
        let _ = UNIMPL.set(make_pool(unimpl_common as *const () as usize));
        let _ = TRACE.set(make_pool(trace_common as *const () as usize));
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn init() {
    let pool = |marshal| Pool {
        base: 0,
        next: AtomicUsize::new(0),
        infos: Mutex::new(Vec::new()),
        by_key: Mutex::new(HashMap::new()),
        marshal,
        by_addr: Mutex::new(HashMap::new()),
    };
    let _ = UNIMPL.set(pool(unimplemented_marshal));
    let _ = TRACE.set(pool(trace_marshal));
}

/// An unimplemented import was called (the translated guest's side of `on_unimplemented`).
#[cfg(not(target_arch = "x86_64"))]
unsafe fn unimplemented_marshal(frame: &mut crate::guest::Frame) {
    let info = UNIMPL
        .get()
        .and_then(|p| p.by_addr.lock().unwrap().get(&frame.stub).copied());
    let (dll, name, first) = match info {
        Some(i) => (
            i.dll.as_str(),
            i.name.as_str(),
            i.calls.fetch_add(1, Ordering::Relaxed) == 0,
        ),
        None => ("?", "?", true),
    };
    let zero = UNIMPL_RETURNS_ZERO.load(Ordering::Relaxed);
    if first || !zero {
        // SAFETY: the frame of a call the guest made.
        let (a, ret) = unsafe {
            (
                [frame.int(0), frame.int(1), frame.int(2), frame.int(3)],
                frame.return_address(),
            )
        };
        eprintln!(
            "[xhost] UNIMPLEMENTED {dll}!{name}({:#x}, {:#x}, {:#x}, {:#x}) called from {}",
            a[0],
            a[1],
            a[2],
            a[3],
            crate::module::describe(ret as usize)
        );
    }
    if zero {
        frame.set_rax(0);
        return;
    }
    std::process::exit(86);
}

/// A traced or counted import was called: counted, logged if tracing, then its own
/// marshaller runs on the same frame.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn trace_marshal(frame: &mut crate::guest::Frame) {
    let Some(info) = TRACE
        .get()
        .and_then(|p| p.by_addr.lock().unwrap().get(&frame.stub).copied())
    else {
        eprintln!("[xhost] trace stub {:#x} has no record", frame.stub);
        std::process::abort();
    };
    let n = info.calls.fetch_add(1, Ordering::Relaxed);
    if TRACE_ENABLED.load(Ordering::Relaxed) && (n < 4 || (n + 1).is_power_of_two()) {
        // SAFETY: the frame of a call the guest made.
        let (a0, a1, ret) = unsafe { (frame.int(0), frame.int(1), frame.return_address()) };
        eprintln!(
            "[trace t{:x}] {}!{}({a0:#x}, {a1:#x}, ..) #{} <- {}",
            crate::teb::current_thread_id(),
            info.dll,
            info.name,
            n + 1,
            crate::module::describe(ret as usize)
        );
    }
    let Some(target) = crate::guest::marshal_of(info.target) else {
        eprintln!(
            "[xhost] traced import {}!{} is not a host function ({:#x})",
            info.dll, info.name, info.target
        );
        std::process::abort();
    };
    frame.stub = info.target;
    // SAFETY: the target's own marshaller on the frame of the call meant for it.
    unsafe { target(frame) };
}

/// Address of a stub that reports `dll!name` as unimplemented when called.
pub fn unimplemented(dll: &str, name: &str) -> usize {
    UNIMPL.get().expect("thunk::init").alloc(dll, name, 0)
}

/// Wrap `target` in a logging stub when tracing is on; otherwise return it unchanged.
pub fn traced(dll: &str, name: &str, target: usize) -> usize {
    if !TRACE_ENABLED.load(Ordering::Relaxed) && !COUNT_ONLY.load(Ordering::Relaxed) {
        return target;
    }
    TRACE.get().expect("thunk::init").alloc(dll, name, target)
}

/// Calls through the trace pool so far: the total, and the imports called most.
pub fn call_report(most: usize) -> (u64, Vec<(String, u64)>) {
    let Some(pool) = TRACE.get() else {
        return (0, Vec::new());
    };
    let infos = pool.infos.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<(String, u64)> = infos
        .iter()
        .map(|i| {
            (
                format!("{}!{}", i.dll, i.name),
                i.calls.load(Ordering::Relaxed),
            )
        })
        .filter(|(_, n)| *n != 0)
        .collect();
    let total = all.iter().map(|(_, n)| n).sum();
    all.sort_by(|a, b| b.1.cmp(&a.1));
    all.truncate(most);
    (total, all)
}

/// Names of every unimplemented import that has been bound, with call counts.
pub fn unimplemented_report() -> Vec<(String, u64)> {
    let Some(p) = UNIMPL.get() else {
        return Vec::new();
    };
    p.infos
        .lock()
        .unwrap()
        .iter()
        .map(|i| {
            (
                format!("{}!{}", i.dll, i.name),
                i.calls.load(Ordering::Relaxed),
            )
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
extern "win64" fn on_unimplemented(idx: u32, a0: u64, a1: u64, a2: u64, a3: u64, ret: u64) -> u64 {
    let info = UNIMPL.get().and_then(|p| p.info(idx));
    let (dll, name, first) = match info {
        Some(i) => (
            i.dll.as_str(),
            i.name.as_str(),
            i.calls.fetch_add(1, Ordering::Relaxed) == 0,
        ),
        None => ("?", "?", true),
    };
    let zero = UNIMPL_RETURNS_ZERO.load(Ordering::Relaxed);
    if first || !zero {
        eprintln!(
            "[xhost] UNIMPLEMENTED {dll}!{name}({a0:#x}, {a1:#x}, {a2:#x}, {a3:#x}) called from {}",
            crate::module::describe(ret as usize)
        );
    }
    if zero {
        return 0;
    }
    crate::crash::guest_backtrace_here("unimplemented import");
    std::process::exit(86);
}

#[cfg(target_arch = "x86_64")]
extern "win64" fn on_trace(idx: u32, ret: u64, a0: u64, a1: u64) -> usize {
    let Some(info) = TRACE.get().and_then(|p| p.info(idx)) else {
        eprintln!("[xhost] trace stub {idx} has no record");
        std::process::abort();
    };
    let n = info.calls.fetch_add(1, Ordering::Relaxed);
    // Log the first few calls of each import in full, then only powers of two.
    if TRACE_ENABLED.load(Ordering::Relaxed) && (n < 4 || (n + 1).is_power_of_two()) {
        eprintln!(
            "[trace t{:x}] {}!{}({a0:#x}, {a1:#x}, ..) #{} <- {}",
            crate::teb::current_thread_id(),
            info.dll,
            info.name,
            n + 1,
            crate::module::describe(ret as usize)
        );
    }
    info.target
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn unimpl_common() {
    core::arch::naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "sub rsp, 0x30",
        "mov rax, [rbp + 8]",
        "mov [rsp + 0x28], rax",
        "mov [rsp + 0x20], r9",
        "mov r9, r8",
        "mov r8, rdx",
        "mov rdx, rcx",
        "mov ecx, r10d",
        "call {handler}",
        "leave",
        "ret",
        handler = sym on_unimplemented,
    )
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn trace_common() {
    core::arch::naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "sub rsp, 0xA0",
        "mov [rbp - 0x08], rcx",
        "mov [rbp - 0x10], rdx",
        "mov [rbp - 0x18], r8",
        "mov [rbp - 0x20], r9",
        "movdqu [rbp - 0x30], xmm0",
        "movdqu [rbp - 0x40], xmm1",
        "movdqu [rbp - 0x50], xmm2",
        "movdqu [rbp - 0x60], xmm3",
        "mov r9, rdx",
        "mov r8, rcx",
        "mov rdx, [rbp + 8]",
        "mov ecx, r10d",
        "call {hook}",
        "movdqu xmm3, [rbp - 0x60]",
        "movdqu xmm2, [rbp - 0x50]",
        "movdqu xmm1, [rbp - 0x40]",
        "movdqu xmm0, [rbp - 0x30]",
        "mov r9, [rbp - 0x20]",
        "mov r8, [rbp - 0x18]",
        "mov rdx, [rbp - 0x10]",
        "mov rcx, [rbp - 0x08]",
        "leave",
        "jmp rax",
        hook = sym on_trace,
    )
}
