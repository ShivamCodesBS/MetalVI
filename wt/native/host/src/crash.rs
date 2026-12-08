//! Fault reporting for guest code: register dump and a heuristic guest backtrace.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{module, teb};

static IN_CRASH: AtomicBool = AtomicBool::new(false);
/// The thread that reports the first fatal fault.
static REPORTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// True if the bytes before `ret` look like a call instruction.
unsafe fn after_call(ret: usize) -> bool {
    unsafe {
        let b = |o: usize| *((ret - o) as *const u8);
        b(5) == 0xE8
            || (b(2) == 0xFF && (b(1) & 0x38) == 0x10)
            || (b(3) == 0xFF && (b(2) & 0x38) == 0x10)
            || (b(6) == 0xFF && (b(5) & 0x38) == 0x10)
            || (b(7) == 0xFF && (b(6) & 0x38) == 0x10)
            || (b(4) == 0xFF && (b(3) & 0x38) == 0x10)
    }
}

/// True if `v` points into the code of a guest module, just after a call instruction.
pub fn is_guest_return_address(v: usize) -> bool {
    let Some(m) = module::find_by_addr(v).filter(|m| v > m.base + 0x1000) else {
        return false;
    };
    let executable = m.info.sections.iter().any(|s| {
        s.chars & crate::pe::SCN_MEM_EXECUTE != 0
            && v >= m.base + s.rva as usize
            && v < m.base + s.rva as usize + s.vsize as usize
    });
    executable && unsafe { after_call(v) }
}

/// Scan the stack upwards from `sp` for values that are return addresses into guest modules.
pub unsafe fn stack_scan(sp: usize, max_frames: usize) {
    let t = teb::current();
    let top = if t.is_null() {
        sp + 0x4000
    } else {
        unsafe { (t.add(teb::TEB_STACK_BASE) as *const usize).read() }
    };
    let mut p = sp & !7;
    let mut shown = 0;
    // (Each page is probed before it is read: a thread whose TEB does not name this stack,
    // or names none, must not end the report with a fault of the scan's own.)
    let mut probed = usize::MAX;
    while p + 8 <= top && shown < max_frames {
        if (p + 7) & !0xFFF != probed {
            probed = (p + 7) & !0xFFF;
            if crate::dbg::read_mem(p, 8).is_none() {
                break;
            }
        }
        let v = unsafe { (p as *const usize).read() };
        if is_guest_return_address(v) {
            eprintln!("[xhost]   #{shown:<2} {}", module::describe(v));
            shown += 1;
        }
        p += 8;
    }
}

/// One thread reports the end of the process: a thread that reaches a fatal path while
/// another is already reporting waits here for that one's `_exit` (the other threads keep
/// running until then, and several die of the same damage within the same millisecond:
/// their interleaved reports were what followed every fatal line in runs wa2, wa16, xa9).
pub fn only_the_first_dies() {
    static DYING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    // SAFETY: plain calls.
    let me = unsafe { libc::pthread_self() } as u64;
    match DYING.compare_exchange(
        0,
        me,
        std::sync::atomic::Ordering::SeqCst,
        std::sync::atomic::Ordering::SeqCst,
    ) {
        Ok(_) => {}
        Err(first) if first == me => {}
        Err(_) => loop {
            // SAFETY: plain call; the first thread ends the process.
            unsafe { libc::pause() };
        },
    }
}

/// `XH_DUMP_THREADS`: every thread's host frames and guest return addresses, once, when the
/// process dies of the title (an unhandled guest exception, guest code that cannot be
/// translated, a fatal signal), before anything is torn down. (On the translated host only
/// the periodic dump came out before: no fatal path asked for this one.)
pub fn dump_threads_once(why: &str) {
    static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if crate::dbg::enabled() && !DUMPED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        crate::dbg::dump_all_threads(why);
    }
}

/// The end of the process after a fatal report: what was written is flushed and the process
/// ends at once. Not `std::process::exit`, which runs the C library's exit handlers and the
/// static destructors of the linked C++ (the translator's among them) while every other
/// thread still runs guest code: those threads then fault in host code and bury the report
/// under faults of their own (runs wa2, wa16, xa9: "FATAL signal 11 ... host pc" lines after
/// the title's breakpoint).
pub fn end(code: i32) -> ! {
    use std::io::Write as _;
    only_the_first_dies();
    dump_threads_once("the process ends on a fault of the title's");
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    // SAFETY: plain system call.
    unsafe { libc::_exit(code) }
}

#[inline(never)]
pub fn guest_backtrace_here(why: &str) {
    let marker = 0usize;
    eprintln!(
        "[xhost] guest backtrace ({why}), thread {:x}:",
        teb::current_thread_id()
    );
    unsafe { stack_scan(&marker as *const usize as usize, 24) };
}

/// The translator's answers for a fault's report: whether a pc is translated code, and what
/// the last unaligned-access repair on this thread answered (`fexbridge::last_unaligned`).
/// Set by the binary.
pub static JIT_INFO: std::sync::OnceLock<JitInfo> = std::sync::OnceLock::new();

/// See [`JIT_INFO`].
pub struct JitInfo {
    pub is_jit: fn(u64) -> bool,
    pub last_repair: fn() -> i32,
    pub last_repair_pc: fn() -> u64,
    pub repairs: fn() -> Vec<(u64, u32, u32)>,
    /// The calling thread's guest RSP as the translator's state has it (0: no state).
    /// Signal-safe.
    pub guest_rsp: fn() -> u64,
}

/// The translator's last repairs, and whether `pc` (if given) is one of them: for fatal
/// reports.
pub fn repairs_report(pc: Option<u64>) -> String {
    use std::fmt::Write as _;
    let Some(j) = JIT_INFO.get() else {
        return String::new();
    };
    let list = (j.repairs)();
    let mut out = format!(
        "[xhost]   the translator's last {} unaligned-access repairs (host pc: word before -> after), newest first:",
        list.len()
    );
    for (at, before, after) in list.iter().take(16) {
        let _ = write!(
            out,
            " {at:#x}: {before:#010x}->{after:#010x}{}",
            if Some(*at) == pc { " (THIS PC)" } else { "" }
        );
    }
    if let Some(pc) = pc
        && list.iter().any(|r| r.0 <= pc && pc < r.0 + 16)
    {
        out.push_str(" -- the pc is within 16 bytes of a repaired instruction");
    }
    out
}

/// Before a fatal SIGBUS/SIGSEGV's lines: the faulting instruction, whether the pc is
/// translated code, the repair's answer, the map entries of the pc and of the address, and
/// the memory service's last operations over the address. (Formatting allocates, as the
/// rest of this fatal path does: the process ends after it.)
#[cfg(not(target_arch = "x86_64"))]
fn fault_report(pc: usize, addr: usize) {
    let word = crate::dbg::read_mem(pc, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let (jit, repair, repair_pc) = JIT_INFO.get().map_or((None, None, 0), |j| {
        (
            Some((j.is_jit)(pc as u64)),
            Some((j.last_repair)()),
            (j.last_repair_pc)(),
        )
    });
    // (The answer is the thread's last repair, which may be of another fault.)
    let repair = match repair {
        Some(_) if repair_pc != pc as u64 && repair_pc != 0 => {
            "the thread's last repair was at another pc (not this fault)"
        }
        Some(1) => "repaired at this pc, and it faulted again",
        Some(0) => {
            "attempted: FEXCore does not repair this instruction (not an atomic or ordered access: no alignment fault)"
        }
        Some(-1) => "not attempted: the pc is not translated code",
        Some(-2) => "not attempted: no translator state on this thread",
        Some(_) => "none on this thread yet",
        None => "unknown",
    };
    eprintln!(
        "\n[xhost] fault report: instruction {} at pc {pc:#x}; pc in translated code: {jit:?}; unaligned repair: {repair}",
        word.map_or("unreadable".to_string(), |w| format!("{w:#010x}"))
    );
    eprintln!(
        "[xhost]   pc: {}",
        crate::services::memory::census::region_line(pc)
    );
    // The host instruction words around the pc.
    if let Some(words) = crate::dbg::read_mem(pc.saturating_sub(16), 36) {
        let w: Vec<String> = words
            .chunks(4)
            .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        eprintln!("[xhost]   host words pc-16..pc+20: {}", w.join(" "));
    }
    eprintln!("{}", repairs_report(Some(pc as u64)));
    eprintln!(
        "[xhost]   fault address {addr:#x}: {}",
        crate::services::memory::census::region_line(addr)
    );
    let mut ops = [(0u64, 0usize, 0usize, 0u32); 8];
    let n = crate::services::memory::vm::ops_covering(addr, &mut ops);
    eprintln!(
        "[xhost]   the memory service's last {n} operations over it (newest first; now {} ms):",
        crate::services::memory::vm::now_ms()
    );
    for &(kind, at, len, ms) in &ops[..n] {
        eprintln!(
            "[xhost]     {} {at:#x}+{len:#x} (arg {:#x}) at {ms} ms",
            crate::services::memory::vm::op_name(kind),
            kind >> 8
        );
    }
}

/// A fault on a host that translates the guest: reported with the host's registers, and the
/// process ends. (Not yet: the guest's own exception handlers, which need the guest state
/// rebuilt from the translator's.)
#[cfg(not(target_arch = "x86_64"))]
extern "C" fn on_fault(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    // SAFETY: the kernel's arguments to a SA_SIGINFO handler.
    unsafe {
        let uc = uc as *mut libc::ucontext_t;
        // (`XH_GPU_HEAP_WATCH`: the first write to a watched page of a descriptor
        // heap is marked and let through: `memory::track::watch_fault`. First of
        // all: macOS reports a store to a read-only page as SIGBUS, and the
        // translator's unaligned-access repair below takes an atomic or ordered
        // store there as misaligned and sends the thread back to it, for ever:
        // runs ua1, ub1 stalled at world entry.)
        if sig == libc::SIGSEGV || sig == libc::SIGBUS {
            let addr = (*info).si_addr as usize;
            let pc = (*(*uc).uc_mcontext).__ss.__pc;
            if crate::services::memory::zeros::write_fault(addr, pc as usize) {
                return;
            }
            if crate::services::memory::track::watch_fault(addr) {
                crate::services::memory::track::watch_said(true, sig, addr, pc);
                return;
            }
            crate::services::memory::track::watch_said(false, sig, addr, pc);
        }
        // (Translated code reaching an address not aligned for an atomic or store-ordered
        // instruction: the translator repairs its own code and the thread goes on.)
        if sig == libc::SIGBUS {
            let ss = &mut (*(*uc).uc_mcontext).__ss;
            if let Some(adjust) = crate::guest::unaligned(ss.__pc, ss.__x.as_mut_ptr()) {
                ss.__pc = ss.__pc.wrapping_add(adjust as i64 as u64);
                return;
            }
        }
        if crate::services::seh::dispatch_signal(sig, info, uc) {
            return;
        }
        only_the_first_dies();
        let ss = &(*(*uc).uc_mcontext).__ss;
        if sig == libc::SIGBUS || sig == libc::SIGSEGV {
            fault_report(ss.__pc as usize, (*info).si_addr as usize);
        }
        eprintln!(
            "\n[xhost] FATAL signal {sig} on thread {:x}: host pc={:#x} lr={:#x} sp={:#x} fault_addr={:#x} (the guest's state is the translator's)",
            teb::current_thread_id(),
            ss.__pc,
            ss.__lr,
            ss.__sp,
            (*info).si_addr as usize
        );
        if let Some(note) = crate::dbg::FAULT_NOTE.get() {
            note((*info).si_addr as usize);
        }
        // The guest's registers, if the fault is in translated code or its dispatcher: FEXCore
        // keeps them in fixed host registers there (its SRA table: RAX x4, RCX x7, RDX x5, RBX
        // x6, RSP x8, RBP x9, RSI x10, RDI x11, R8 to R13 x12 to x17, R14 x19, R15 x29).
        let x = &ss.__x;
        eprintln!(
            "[xhost]  if in translated code: rax={:x} rcx={:x} rdx={:x} rbx={:x} rsp={:x} rbp={:x} rsi={:x} rdi={:x} r8={:x} r9={:x} r10={:x} r11={:x} r12={:x} r13={:x} r14={:x} r15={:x}",
            x[4],
            x[7],
            x[5],
            x[6],
            x[8],
            x[9],
            x[10],
            x[11],
            x[12],
            x[13],
            x[14],
            x[15],
            x[16],
            x[17],
            x[19],
            ss.__fp
        );
        // (The top of the guest's stack: after a call to a bad address the first word is the
        // return address, the caller.)
        for i in 0..12usize {
            let at = x[8] as usize + i * 8;
            let mut word = [0u8; 8];
            if !crate::dbg::read_mem(at, 8).is_some_and(|b| {
                word.copy_from_slice(&b);
                true
            }) {
                break;
            }
            let v = usize::from_le_bytes(word);
            eprintln!(
                "[xhost]   [rsp+{:#04x}] {v:#018x} {}",
                i * 8,
                if module::find_by_addr(v).is_some() {
                    module::describe(v)
                } else {
                    String::new()
                }
            );
        }
        // The host's frames from the faulting context on (frame pointers: translated code
        // keeps none, so the walk ends where the translator was entered), named by dyld.
        unsafe extern "C" {
            fn backtrace_symbols_fd(addrs: *const *mut libc::c_void, n: i32, fd: i32);
        }
        let mut frames = [std::ptr::null_mut::<libc::c_void>(); 40];
        let (mut n, mut fp) = (0usize, ss.__fp as usize);
        frames[n] = ss.__pc as *mut libc::c_void;
        n += 1;
        frames[n] = ss.__lr as *mut libc::c_void;
        n += 1;
        while n < frames.len()
            && fp != 0
            && fp % 8 == 0
            && crate::services::memory::vm::readable(fp, 16)
        {
            let (next, ret) = (*(fp as *const usize), *((fp + 8) as *const usize));
            if ret == 0 || next <= fp {
                break;
            }
            frames[n] = ret as *mut libc::c_void;
            n += 1;
            fp = next;
        }
        // (Named by dyld only when inside a host image known at start: for any other address
        // dyld reads the mapping that holds it, `dbg::dladdr_host`; those are printed bare.)
        for (i, f) in frames[..n].iter().enumerate() {
            if crate::dbg::in_host_image(*f as usize) {
                backtrace_symbols_fd(f, 1, 2);
            } else {
                eprintln!(
                    "{i:<3} ???  {:#018x} (not a host image: {})",
                    *f as usize,
                    module::describe(*f as usize)
                );
            }
        }
        dump_threads_once("fatal signal");
        libc::_exit(88);
    }
}

#[cfg(target_arch = "x86_64")]
extern "C" fn on_fault(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    unsafe {
        let uc = uc as *mut libc::ucontext_t;
        let ss = &mut (*(*uc).uc_mcontext).__ss;
        if sig == libc::SIGILL && crate::dbg::spurious_trap_in_capture(ss) {
            return;
        }
        // (`XH_TRACK_LOADS`: the first write to a guarded page of a loaded chunk is
        // noted and let through.)
        if (sig == libc::SIGBUS || sig == libc::SIGSEGV)
            && crate::services::memory::track::fault((*info).si_addr as usize, ss.__rip as usize)
        {
            return;
        }
        crate::dbg::count_signal(sig, ss.__rip);
        if sig == libc::SIGILL && crate::insn::emulate(ss, &mut (*(*uc).uc_mcontext).__fs) {
            return;
        }
        if sig == libc::SIGTRAP && crate::dbg::probe_hit(ss) {
            return;
        }
        // Faults raised inside guest images go through Windows-style exception dispatch
        // first (guest __try/__except and vectored handlers); it runs on the faulting
        // thread's own stack, as on Windows.
        if crate::services::seh::dispatch_signal(sig, info, uc) {
            return;
        }
        if IN_CRASH.swap(true, Ordering::SeqCst) {
            // Another thread's fault while the first is being reported waits
            // (title threads often fault in a row, and ending here cut the
            // first report short, run f4); a fault of the reporting thread
            // itself ends the process.
            if REPORTER.load(Ordering::SeqCst) == libc::pthread_self() as usize {
                libc::_exit(87);
            }
            loop {
                libc::sleep(60);
            }
        }
        REPORTER.store(libc::pthread_self() as usize, Ordering::SeqCst);
        let name = match sig {
            libc::SIGSEGV => "SIGSEGV",
            libc::SIGBUS => "SIGBUS",
            libc::SIGILL => "SIGILL",
            libc::SIGTRAP => "SIGTRAP",
            libc::SIGFPE => "SIGFPE",
            libc::SIGABRT => "SIGABRT",
            _ => "signal",
        };
        eprintln!(
            "\n[xhost] FATAL {name} on thread {:x}: rip={} fault_addr={:#x}",
            teb::current_thread_id(),
            module::describe(ss.__rip as usize),
            (*info).si_addr as usize
        );
        eprintln!(
            "[xhost]  rax={:016x} rbx={:016x} rcx={:016x} rdx={:016x}",
            ss.__rax, ss.__rbx, ss.__rcx, ss.__rdx
        );
        eprintln!(
            "[xhost]  rsi={:016x} rdi={:016x} rbp={:016x} rsp={:016x}",
            ss.__rsi, ss.__rdi, ss.__rbp, ss.__rsp
        );
        eprintln!(
            "[xhost]  r8 ={:016x} r9 ={:016x} r10={:016x} r11={:016x}",
            ss.__r8, ss.__r9, ss.__r10, ss.__r11
        );
        eprintln!(
            "[xhost]  r12={:016x} r13={:016x} r14={:016x} r15={:016x}",
            ss.__r12, ss.__r13, ss.__r14, ss.__r15
        );
        let rip = ss.__rip as usize;
        if module::find_by_addr(rip).is_some() {
            let bytes: Vec<String> = (0..16)
                .map(|i| format!("{:02x}", *((rip + i) as *const u8)))
                .collect();
            eprintln!("[xhost]  code at rip: {}", bytes.join(" "));
        }
        eprintln!("[xhost] guest backtrace (stack scan):");
        stack_scan(ss.__rsp as usize, 24);
        if crate::dbg::enabled() {
            crate::dbg::dump_register_memory(&[
                ("rax", ss.__rax),
                ("rbx", ss.__rbx),
                ("rcx", ss.__rcx),
                ("rdx", ss.__rdx),
                ("rsi", ss.__rsi),
                ("rdi", ss.__rdi),
                ("rbp", ss.__rbp),
                ("r8", ss.__r8),
                ("r9", ss.__r9),
                ("r10", ss.__r10),
                ("r11", ss.__r11),
                ("r12", ss.__r12),
                ("r13", ss.__r13),
                ("r14", ss.__r14),
                ("r15", ss.__r15),
            ]);
            crate::dbg::dump_all_threads("fatal signal");
        }
        libc::_exit(88);
    }
}

extern "C" fn on_abort(_sig: libc::c_int) {
    const LINE: &[u8] = b"[xhost] FATAL: abort (a failed assertion or a Rust abort; its message is above); exit 134\n";
    // SAFETY: `write` and `_exit` are async-signal-safe.
    unsafe {
        libc::write(2, LINE.as_ptr().cast(), LINE.len());
        libc::_exit(134);
    }
}

pub fn install() {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_fault as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        // The debugging aids' signals wait until a fault has been handled: a capture
        // delivered inside a fault's delivery has been seen to end in a SIGILL at a
        // system address under Rosetta.
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaddset(&mut sa.sa_mask, libc::SIGUSR1);
        libc::sigaddset(&mut sa.sa_mask, libc::SIGUSR2);
        for s in [
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGTRAP,
            libc::SIGFPE,
        ] {
            libc::sigaction(s, &sa, std::ptr::null_mut());
        }
        // An abort (a failed assertion in a system library, such as Metal's "Command encoder
        // released without endEncoding"; a Rust abort) ends the process here with a line of
        // its own and the abort's usual exit code, rather than by the default action, which
        // makes macOS write a crash report and show its "quit unexpectedly" dialog. The
        // assertion's own text is already on stderr, above this line.
        let mut abort: libc::sigaction = std::mem::zeroed();
        abort.sa_sigaction = on_abort as *const () as usize;
        libc::sigemptyset(&mut abort.sa_mask);
        libc::sigaction(libc::SIGABRT, &abort, std::ptr::null_mut());
    }
    crate::dbg::install();
}
