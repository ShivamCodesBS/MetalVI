//! The translated backend of the arm64 host: FEXCore (`host/fexbridge`) runs the guest's
//! x86-64 code, and this file joins it to the host's CPU seam (`xh-guest`):
//!   * the guest calls the host: FEXCore reports the `syscall` of a stub, and
//!     `guest::dispatch` finds the function behind it;
//!   * the host calls the guest (`cpu::call*`, `guest::call!`): on the calling host
//!     thread's guest state, made at its first call with a guest stack of its own.
//!
//! Guest threads: a thread's guest stack is as large as its host thread's stack, which
//! `services/thread.rs` sizes from CreateThread's request or the image's stack reserve (the
//! main guest thread: the reserve, at least 8 MiB; a host-made thread that calls the guest: at
//! least 1 MiB). It is mapped whole (only touched pages cost memory), with a guard page range
//! below and above, and the TEB names it (base, limit, allocation base) from the thread's
//! first guest instruction on. Stack and thread state are freed when the host thread ends
//! (return from the start routine, ExitThread's `pthread_exit`: both run thread-local
//! destructors). The title has no fibers (no fiber import; `fls.rs` is per thread) and its
//! own stack switching, if any, is only RSP changes, which the translator does not mind.
//!
//! shortcut: the guest stack is committed whole (the TEB's limit is its lowest address: no
//! guard-page growth); faults in translated code are not carried to the guest (`crash.rs`,
//! and [`fault`] ends the process).

use std::cell::Cell;

use xenora_host::guest;

const GUARD: usize = 64 << 10;
/// The least guest stack a thread gets (a host-made thread calling a guest callback).
const MIN_STACK: usize = 1 << 20;

/// One host thread's guest state: freed with the thread.
struct State {
    thread: fexbridge::Thread,
    /// The guest stack: its lowest and highest address.
    low: usize,
    high: usize,
}

impl Drop for State {
    fn drop(&mut self) {
        // SAFETY: the thread is ending: no guest code of it runs any more; the mapping is ours.
        unsafe {
            self.thread.free();
            libc::munmap(
                (self.low - GUARD) as *mut libc::c_void,
                self.high - self.low + 2 * GUARD,
            );
        }
        LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Guest thread states alive now (a count to read from a debugger-free probe; nothing reads it yet).
static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// The calling host thread's guest state, once it has run guest code.
    static STATE: std::cell::OnceCell<State> = const { std::cell::OnceCell::new() };
    /// Its TEB, told by `teb::setup_thread` (before or after the state is made).
    static BLOCK: Cell<usize> = const { Cell::new(0) };
}

/// The guest stack a new state of the calling thread gets: its host stack's size.
fn stack_size() -> usize {
    // SAFETY: queries of the calling thread.
    let host = unsafe { libc::pthread_get_stacksize_np(libc::pthread_self()) };
    host.max(MIN_STACK).div_ceil(16 << 10) * (16 << 10)
}

fn with_state<R>(f: impl FnOnce(&State) -> R) -> R {
    let made = STATE.try_with(|slot| {
        let mut fresh = false;
        let state = slot.get_or_init(|| {
            fresh = true;
            let size = stack_size();
            // SAFETY: a fresh anonymous mapping: a guard below, the stack, a guard above.
            let low = unsafe {
                let base = libc::mmap(
                    std::ptr::null_mut(),
                    size + 2 * GUARD,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                );
                assert!(base != libc::MAP_FAILED, "no memory for a guest stack");
                libc::mprotect(base.add(GUARD), size, libc::PROT_READ | libc::PROT_WRITE);
                base as usize + GUARD
            };
            let thread = fexbridge::Thread::new((low + size - 0x100) as u64)
                .expect("FEXCore makes a thread state");
            LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            State {
                thread,
                low,
                high: low + size,
            }
        });
        if fresh {
            let block = BLOCK.with(Cell::get);
            if block != 0 {
                name_stack(state, block);
            }
        }
        f(state)
    });
    made.unwrap_or_else(|_| {
        eprintln!("[xhost] guest code was called on a thread whose guest state is already freed (thread exit)");
        std::process::exit(92);
    })
}

/// The TEB names the guest stack and the state has the TEB as its GS base.
fn name_stack(state: &State, teb: usize) {
    state.thread.set_gs(teb as u64);
    // SAFETY: the calling thread's TEB, made by `teb::setup_thread`: its stack base, stack
    // limit and (at 0x1478) the base of the stack's allocation.
    unsafe {
        ((teb + xenora_host::teb::TEB_STACK_BASE) as *mut usize).write(state.high);
        ((teb + xenora_host::teb::TEB_STACK_LIMIT) as *mut usize).write(state.low);
        ((teb + 0x1478) as *mut usize).write(state.low);
    }
}

/// [`guest::Backend::call`].
unsafe fn call(address: usize, args: &[u64]) -> u64 {
    let thread = with_state(|state| state.thread);
    // SAFETY: the caller's: guest code of the Win64 convention; the state is this thread's.
    unsafe { thread.call(address as u64, args) }
}

/// [`guest::Backend::thread_block`].
fn thread_block(teb: usize) {
    BLOCK.with(|b| b.set(teb));
    // (The guest state is made here if the thread has none: the TEB must name the guest's
    // stack before any guest code reads it. The compiler's stack probe walks down from the
    // TEB's stack limit, and with the host thread's limit there it walked into the host
    // stack's guard page: the first arm64 run of the title ended so.)
    with_state(|state| name_stack(state, teb));
}

/// [`guest::Backend::unaligned`].
unsafe fn unaligned(pc: u64, gprs: *mut u64) -> Option<i32> {
    // (In a signal handler: no state is made here.)
    let thread = STATE
        .try_with(|slot| slot.get().map(|s| s.thread))
        .ok()
        .flatten()?;
    // SAFETY: the caller's: the fault's signal handler on this thread.
    unsafe { thread.unaligned(pc, gprs) }
}

/// `XH_MWAITX_SLEEP_US=<max_us>` (default `0` = legacy `sched_yield`): replaces busy-spin
/// `sched_yield()` loops on guest `MWAITX` (`0F 01 FB`) with hardware clock-gated `wfet`
/// (`<= 20 us`) or bounded `usleep` (`> 20 us`, capped at `max_us` in `1..=2000`) so idle
/// RAGE worker threads stop burning E-core watts and L2 cache bandwidth.
fn mwaitx_sleep_us() -> u32 {
    static MAX_US: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX_US.get_or_init(|| {
        let us = std::env::var("XH_MWAITX_SLEEP_US")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|v| if v == 0 { 0 } else { v.clamp(1, 2000) })
            .unwrap_or(0);
        if us > 0 {
            eprintln!("[xhost] XH_MWAITX_SLEEP_US={us}: MWAITX uses wfet/usleep instead of sched_yield spin");
        }
        us
    })
}

/// Cached `(has_wfxt, cntfrq_hz)` for `aarch64` `WFET` hardware sleep.
fn wfxt_timer_info() -> (bool, u64) {
    static INFO: std::sync::OnceLock<(bool, u64)> = std::sync::OnceLock::new();
    *INFO.get_or_init(|| {
        let mut flag: libc::c_int = 0;
        let mut len = std::mem::size_of::<libc::c_int>();
        let name = c"hw.optional.arm.FEAT_WFxT";
        let has_wfxt = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut flag).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            ) == 0
                && flag != 0
        };
        let freq: u64;
        // SAFETY: `cntfrq_el0` is always readable at EL0 on AArch64.
        unsafe {
            std::arch::asm!("mrs {0}, cntfrq_el0", out(reg) freq, options(nomem, nostack, preserves_flags));
        }
        (has_wfxt && freq > 0, freq)
    })
}

/// Clock-gates the core via `WFET x9` (`0xd5031009`) until `cntvct_el0` reaches `us`
/// microseconds ahead (bounded to 64 wakeups in case periodic system events fire early).
#[inline]
fn wfet_us(us: u32, freq_hz: u64) {
    let ticks = (u64::from(us) * freq_hz) / 1_000_000;
    if ticks == 0 {
        return;
    }
    let start: u64;
    // SAFETY: `cntvct_el0` is readable at EL0 on AArch64.
    unsafe {
        std::arch::asm!("mrs {0}, cntvct_el0", out(reg) start, options(nomem, nostack, preserves_flags));
    }
    let deadline = start.saturating_add(ticks);
    for _ in 0..64 {
        // SAFETY: `0xd5031009` is `wfet x9` (`FEAT_WFxT`, checked in `wfxt_timer_info`).
        unsafe {
            std::arch::asm!(
                ".inst 0xd5031009",
                in("x9") deadline,
                options(nomem, nostack, preserves_flags),
            );
        }
        let now: u64;
        unsafe {
            std::arch::asm!("mrs {0}, cntvct_el0", out(reg) now, options(nomem, nostack, preserves_flags));
        }
        if now >= deadline {
            break;
        }
    }
}

/// MWAITX: the x86-64 host's emulation (`insn.rs`): a store to the monitored line cannot be
/// seen, so wait a short bounded time and let the guest's loop re-check. With a short timeout
/// (ECX bit 1, EBX under 4096 TSC ticks) a few spins; otherwise the thread yields or sleeps.
fn wait(ecx: u32, ebx: u32) {
    let max_us = mwaitx_sleep_us();
    if max_us == 0 {
        for _ in 0..32 {
            std::hint::spin_loop();
        }
        if !(ecx & 2 != 0 && ebx < 4096) {
            // SAFETY: plain system call.
            unsafe { libc::sched_yield() };
        }
        return;
    }
    // Console Zen 2 TSC ticks at ~3.6 GHz (3600 ticks/us).
    let target_us = if ecx & 2 != 0 {
        if ebx < 1800 {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            return;
        }
        (ebx / 3600).max(1).min(max_us)
    } else {
        max_us.min(50)
    };
    let (has_wfxt, freq_hz) = wfxt_timer_info();
    if target_us <= 20 && has_wfxt {
        wfet_us(target_us, freq_hz);
    } else {
        // SAFETY: bounded microsecond sleep (`<= 2000 us`).
        unsafe { libc::usleep(target_us) };
    }
}

/// Guest code the translator cannot run, or that raises a fault of its own (an `int3`, an
/// invalid instruction). The second kind in a guest image is the guest's exception, as on
/// Windows: kept for the seh service's fault entry, where the thread goes on (`Some`: the
/// title's handlers see its failed assertions, and the first few are reported with the
/// guest's registers, frames and return addresses). Anything else: where, what is there,
/// the guest's registers and return addresses if the thread has a state, and the end of the
/// process (`None`), at once ([`xenora_host::crash::end`]).
fn fault(fault: fexbridge::Fault) -> Option<u64> {
    let rip = fault.rip();
    let state = current_thread().map(|t| to_guest(t.state()));
    if let (fexbridge::Fault::Raises { trap, .. }, Some(state)) = (fault, &state)
        && let Some(next) = xenora_host::services::seh::synchronous_fault(state, trap)
    {
        return Some(next);
    }
    let mut bytes = [0u8; 16];
    let n = fexbridge::read_bytes(rip, &mut bytes);
    // (A #BP's rip is the instruction after the int3: FEXCore sets it to the next.)
    let mut before = [0u8; 16];
    let m = fexbridge::read_bytes(rip.saturating_sub(16), &mut before);
    if m == 16 {
        let hex: Vec<String> = before.iter().map(|b| format!("{b:02x}")).collect();
        eprintln!(
            "[xhost] the guest's bytes before {rip:#x}: {}{}",
            hex.join(" "),
            if before[15] == 0xcc {
                " -- an int3 right before rip: the guest's own breakpoint (an assertion of the title's that failed)"
            } else {
                ""
            }
        );
    }
    eprintln!("{}", xenora_host::crash::repairs_report(None));
    let hex: Vec<String> = bytes[..n].iter().map(|b| format!("{b:02x}")).collect();
    let what = match fault {
        fexbridge::Fault::NoCode { .. } => "FEXCore made no code for its block (an instruction its dispatcher refused, or one behind a host feature the bridge leaves off)".to_string(),
        fexbridge::Fault::Raises { signal, trap, address, .. } => {
            let name = match trap {
                6 => "#UD invalid or unimplemented instruction",
                13 => "#GP",
                14 => "#PF (not executable or partly decoded)",
                3 => "#BP breakpoint",
                _ => "x86 fault",
            };
            format!("its translation raises {name} (signal {signal}, trap {trap}, address {address:#x})")
        }
    };
    eprintln!(
        "[xhost] FATAL: the guest's code at {rip:#x} ({}) cannot be translated: {what}; bytes there: {}",
        xenora_host::module::describe(rip as usize),
        if hex.is_empty() {
            "(unreadable)".to_string()
        } else {
            hex.join(" ")
        }
    );
    // (For a block that was never made the state is the guest's at the jump to it: its
    // return addresses name who jumped there.)
    if let Some(state) = &state {
        let names = xenora_host::services::seh::REGISTER_NAMES;
        let regs: Vec<String> = names
            .iter()
            .zip(&state.gregs)
            .map(|(n, v)| format!("{n}={v:x}"))
            .collect();
        eprintln!("[xhost]   the guest's registers: {}", regs.join(" "));
        eprintln!("[xhost] guest backtrace (stack scan):");
        let rsp = state.gregs[4] as usize;
        let mut probe = [0u8; 8];
        if fexbridge::read_bytes(rsp as u64, &mut probe) == 8 {
            // SAFETY: the guest's stack, readable at its top; the scan ends at the TEB's stack base.
            unsafe { xenora_host::crash::stack_scan(rsp, 16) };
        }
    }
    xenora_host::crash::end(91)
}

/// The guest executed a `syscall`: a stub of a host function, or nothing the host knows.
fn service(call: &mut fexbridge::Call<'_>) {
    let mut frame = guest::Frame {
        gregs: &raw mut *call.gregs,
        xmm: &raw mut *call.xmm,
        stub: 0,
    };
    // SAFETY: the frame is the calling guest thread's state for the length of the call.
    if !unsafe { guest::dispatch(call.at as usize, &mut frame) } {
        eprintln!(
            "[xhost] the guest executed a syscall instruction at {:#x} that is no host function's stub",
            call.at
        );
        std::process::exit(90);
    }
}

/// Starts the translator and makes it the host's way into guest code. Before anything of
/// the guest runs. `XH_TSO=0`: x86's store order is not emulated (faster; wrong for code that
/// shares memory between threads without locks, which a game engine is full of).
pub fn install() {
    let _ = xenora_host::crash::JIT_INFO.set(xenora_host::crash::JitInfo {
        is_jit: fexbridge::is_jit,
        last_repair: fexbridge::last_unaligned,
        last_repair_pc: fexbridge::last_unaligned_pc,
        repairs: fexbridge::repairs,
        // SAFETY: the calling thread's own live state.
        guest_rsp: || current_thread().map_or(0, |t| unsafe { (*t.gregs())[4] }),
    });
    /// Where a guest function called by the host returns to.
    static RETURN: [u8; 2] = fexbridge::CALLBACK_RETURN;
    let tso = std::env::var("XH_TSO").map_or(true, |v| v.trim() != "0");
    if let Err(why) = fexbridge::init(tso, service, &raw const RETURN as u64) {
        eprintln!("[xhost] the translator did not start: {why}");
        std::process::exit(1);
    }
    fexbridge::set_hooks(wait, fault);
    guest::set_backend(guest::Backend {
        call,
        thread_block,
        unaligned,
    });
    install_exceptions();
    unsafe extern "C" {
        fn _dyld_get_image_vmaddr_slide(index: u32) -> isize;
    }
    // (The slide: to name a host address from a log, `atos -o xhost -s <slide> <address>`. A
    // guest that jumps to one was handed a function's own address instead of its stub.)
    // SAFETY: image 0 is this executable.
    let slide = unsafe { _dyld_get_image_vmaddr_slide(0) };
    eprintln!(
        "[xhost] the guest runs translated (FEXCore), store order emulated: {tso}; host image slide {slide:#x}"
    );
}

// ---------------------------------------------------------------------------------------------
// Guest exceptions (`services/seh`, `fexbridge/shim/context.cpp`)
// ---------------------------------------------------------------------------------------------

/// The calling thread's translator state if it has one (none is made: also from a signal handler).
fn current_thread() -> Option<fexbridge::Thread> {
    STATE
        .try_with(|slot| slot.get().map(|s| s.thread))
        .ok()
        .flatten()
}

fn to_guest(s: fexbridge::State) -> guest::State {
    guest::State {
        gregs: s.gregs,
        rip: s.rip,
        eflags: s.eflags,
        mxcsr: s.mxcsr,
        fcw: s.fcw,
        pad: s.pad,
        xmm: s.xmm,
    }
}

fn to_bridge(s: &guest::State) -> fexbridge::State {
    fexbridge::State {
        gregs: s.gregs,
        rip: s.rip,
        eflags: s.eflags,
        mxcsr: s.mxcsr,
        fcw: s.fcw,
        pad: s.pad,
        xmm: s.xmm,
    }
}

fn exc_state() -> Option<guest::State> {
    current_thread().map(|t| to_guest(t.state()))
}

unsafe fn exc_resume(state: &guest::State) {
    if let Some(thread) = current_thread() {
        // SAFETY: the caller's: from inside a service on this thread.
        unsafe { thread.resume(&to_bridge(state)) };
    }
}

fn exc_resume_frame(rsp: u64) -> Option<u64> {
    current_thread()?.resume_frame(rsp)
}

fn exc_call_return_rsp(count: usize) -> u64 {
    with_state(|s| s.thread.call_return_rsp(count))
}

unsafe fn exc_fault_state(
    pc: u64,
    x: &[u64; 31],
    cpsr: u64,
    v: *const [u8; 16],
) -> Option<guest::State> {
    let thread = current_thread()?;
    // SAFETY: the caller's: the fault's signal handler on this thread.
    unsafe { thread.fault_state(pc, x, cpsr, v) }.then(|| to_guest(thread.state()))
}

unsafe fn exc_fault_redirect(rip: u64, pc: &mut u64, sp: &mut u64, x: &mut [u64; 31]) -> bool {
    let Some(thread) = current_thread() else {
        return false;
    };
    // SAFETY: the caller's.
    unsafe { thread.fault_redirect(rip, pc, sp, x) }
}

fn install_exceptions() {
    guest::set_exceptions(guest::Exceptions {
        state: exc_state,
        resume: exc_resume,
        resume_frame: exc_resume_frame,
        call_return_rsp: exc_call_return_rsp,
        fault_state: exc_fault_state,
        fault_redirect: exc_fault_redirect,
    });
}

#[cfg(test)]
#[path = "translated/seh_tests.rs"]
mod seh_tests;

#[cfg(test)]
#[path = "translated/atomic_tests.rs"]
mod atomic_tests;
