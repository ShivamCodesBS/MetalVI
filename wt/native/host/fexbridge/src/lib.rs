//! FEXCore as the guest CPU of a native arm64 host.
//!
//! The host's CPU seam (`host/src/cpu.rs`, `guest_fn!`) has two crossings, and this crate
//! gives both on arm64:
//!   * host calls guest: [`Thread::call`] (Win64 convention, any number of integer
//!     arguments), which returns when the guest function returns;
//!   * guest calls host: a six-byte stub in guest memory ([`SERVICE_STUB`]); each call of it
//!     arrives at the [`Service`] handler given to [`init`] with the stub's address, which
//!     names the service, and the guest's registers.
//! Guest memory is identity-mapped: guest addresses are host addresses.
//!
//! shortcut: FEXCore is linked from a local build (see `build.rs`); everything of the guest is
//! treated as executable and unchanging unless [`Thread::invalidate`] is told otherwise; no
//! faults are carried from translated code to the guest yet.

use std::ffi::c_void;

/// A guest-to-host stub: `mov r10, rcx; syscall; ret`. (`syscall` overwrites RCX and R11, so
/// the first argument travels in R10, as in an NT system-call stub.)
pub const SERVICE_STUB: [u8; 6] = [0x4c, 0x8b, 0xd1, 0x0f, 0x05, 0xc3];
/// What a guest function called from the host returns to: FEXCore's callback return.
pub const CALLBACK_RETURN: [u8; 2] = [0x0f, 0x3e];
/// From the address the handler is given (the stub's `syscall`) back to the stub's start.
pub const SYSCALL_IN_STUB: u64 = 3;

/// Indices into [`Call::gregs`] (FEXCore's order of the general registers).
pub mod reg {
    pub const RAX: usize = 0;
    pub const RCX: usize = 1;
    pub const RDX: usize = 2;
    pub const RBX: usize = 3;
    pub const RSP: usize = 4;
    pub const RBP: usize = 5;
    pub const RSI: usize = 6;
    pub const RDI: usize = 7;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
    pub const R10: usize = 10;
    pub const R11: usize = 11;
}

/// One guest-to-host call, as the handler sees it.
pub struct Call<'a> {
    /// The address of the stub that was called (its first byte), for a plain stub
    /// ([`SERVICE_STUB`]).
    pub stub: u64,
    /// The address of the `syscall` instruction itself (stubs of other shapes put it elsewhere).
    pub at: u64,
    pub gregs: &'a mut [u64; 16],
    /// The low 128 bits of the sixteen vector registers.
    pub xmm: &'a mut [[u64; 2]; 16],
    /// The guest thread that called (for a call back into the guest).
    pub thread: Thread,
}

impl Call<'_> {
    /// Integer argument `i` of a Win64 call: R10 (the stub moved RCX there), RDX, R8, R9, then
    /// the guest stack above the return address and the 32 bytes of home space.
    pub fn arg(&self, i: usize) -> u64 {
        match i {
            0 => self.gregs[reg::R10],
            1 => self.gregs[reg::RDX],
            2 => self.gregs[reg::R8],
            3 => self.gregs[reg::R9],
            // SAFETY: the guest stack is identity-mapped memory the caller laid these
            // arguments on; [rsp] is the stub's return address.
            _ => unsafe {
                ((self.gregs[reg::RSP] + 0x28 + (i as u64 - 4) * 8) as *const u64).read_unaligned()
            },
        }
    }

    pub fn ret(&mut self, value: u64) {
        self.gregs[reg::RAX] = value;
    }
}

/// The host's side of every guest-to-host call.
pub type Service = fn(&mut Call<'_>);

unsafe extern "C" {
    fn fexb_init(
        tso: i32,
        service: unsafe extern "C" fn(*mut c_void, u64, *mut u64, *mut c_void, *mut c_void),
        user: *mut c_void,
        callback_return: u64,
    ) -> i32;
    fn fexb_thread_new(stack_top: u64) -> *mut c_void;
    fn fexb_thread_free(thread: *mut c_void);
    fn fexb_set_hooks(
        wait: Option<unsafe extern "C" fn(u32, u32)>,
        fault: Option<unsafe extern "C" fn(i32, u64, i32, i32, u64) -> u64>,
    );
    fn fexb_call(thread: *mut c_void, rip: u64, args: *const u64, count: i32) -> u64;
    fn fexb_gregs(thread: *mut c_void) -> *mut u64;
    fn fexb_set_gs(thread: *mut c_void, base: u64);
    fn fexb_invalidate(thread: *mut c_void, start: u64, length: u64);
    fn fexb_service_calls() -> u64;
    fn fexb_compile(thread: *mut c_void, rip: u64);
    fn fexb_unaligned(thread: *mut c_void, pc: u64, gprs: *mut u64, adjust: *mut i32) -> i32;
    fn fexb_is_jit(pc: u64) -> i32;
    fn fexb_last_unaligned() -> i32;
    fn fexb_last_unaligned_pc() -> u64;
    fn fexb_repairs(pcs: *mut u64, words: *mut u64, most: u64) -> u64;
    fn fexb_messages() -> u64;
}

static SERVICE: std::sync::OnceLock<Service> = std::sync::OnceLock::new();

unsafe extern "C" fn on_service(
    _user: *mut c_void,
    at: u64,
    gregs: *mut u64,
    xmm: *mut c_void,
    thread: *mut c_void,
) {
    let Some(service) = SERVICE.get() else { return };
    // SAFETY: FEXCore hands the guest state of the calling thread, alive for the call.
    let mut call = unsafe {
        Call {
            stub: at - SYSCALL_IN_STUB,
            at,
            gregs: &mut *gregs.cast(),
            xmm: &mut *xmm.cast(),
            thread: Thread(thread),
        }
    };
    service(&mut call);
}

/// Starts the translator, once a process. `tso`: x86's store order is emulated (slower; needed
/// for guest code that shares memory between threads without locks). `callback_return`: the
/// address of guest memory holding [`CALLBACK_RETURN`].
pub fn init(tso: bool, service: Service, callback_return: u64) -> Result<(), &'static str> {
    SERVICE
        .set(service)
        .map_err(|_| "the translator was started already")?;
    // SAFETY: the handler and the address outlive the process's guest.
    match unsafe {
        fexb_init(
            i32::from(tso),
            on_service,
            std::ptr::null_mut(),
            callback_return,
        )
    } {
        0 => Ok(()),
        _ => Err("FEXCore did not start"),
    }
}

/// Guest code the translator cannot run.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    /// FEXCore made no code for the block at this guest address (an instruction its dispatcher
    /// refused, or one behind a host feature the bridge leaves off).
    NoCode { rip: u64 },
    /// The block's code raises an x86 fault: `signal` (4 SIGILL, 11 SIGSEGV...), `trap` the x86
    /// trap number (6 #UD, 13 #GP, 14 #PF), `address` the faulting address where there is one.
    Raises {
        rip: u64,
        signal: i32,
        trap: i32,
        address: u64,
    },
}

impl Fault {
    pub fn rip(self) -> u64 {
        match self {
            Fault::NoCode { rip } | Fault::Raises { rip, .. } => rip,
        }
    }
}

/// MWAITX ran with these ECX (hints; bit 1: EBX is a timeout) and EBX (the timeout in TSC ticks).
pub type Wait = fn(ecx: u32, ebx: u32);
/// Guest code cannot run. `None`: the process ends when this returns. `Some(rip)`, for a
/// [`Fault::Raises`] only: the thread goes on at that guest address instead (the guest state
/// at the fault is the thread's [`Thread::state`] while the handler runs; the embedder keeps
/// the fault and names a stub of its own that raises it as a guest exception).
pub type FaultHandler = fn(Fault) -> Option<u64>;

static WAIT: std::sync::OnceLock<Wait> = std::sync::OnceLock::new();
static FAULT: std::sync::OnceLock<FaultHandler> = std::sync::OnceLock::new();

unsafe extern "C" fn on_wait(ecx: u32, ebx: u32) {
    if let Some(wait) = WAIT.get() {
        wait(ecx, ebx);
    }
}

unsafe extern "C" fn on_fault(kind: i32, rip: u64, signal: i32, trap: i32, address: u64) -> u64 {
    let fault = if kind == 0 {
        Fault::NoCode { rip }
    } else {
        Fault::Raises {
            rip,
            signal,
            trap,
            address,
        }
    };
    FAULT.get().and_then(|handler| handler(fault)).unwrap_or(0)
}

/// The embedder's side of MWAITX and of guest code that cannot run. Once, before guest code
/// runs (later calls change nothing). Without it MWAITX only steps over itself and a fault is
/// printed with its address alone before the process ends.
pub fn set_hooks(wait: Wait, fault: FaultHandler) {
    let _ = WAIT.set(wait);
    let _ = FAULT.set(fault);
    // SAFETY: plain function pointers that live as long as the process.
    unsafe { fexb_set_hooks(Some(on_wait), Some(on_fault)) }
}

/// Reads up to `out.len()` bytes of memory at `address` without faulting: how many could be read.
pub fn read_bytes(address: u64, out: &mut [u8]) -> usize {
    // (write(2) from an unmapped address fails with EFAULT instead of a signal.)
    let mut fds = [0i32; 2];
    // SAFETY: a pipe of our own, closed below.
    if unsafe { libc_pipe(fds.as_mut_ptr()) } != 0 {
        return 0;
    }
    let mut n = 0;
    while n < out.len() {
        // SAFETY: the kernel checks the source address.
        if unsafe { libc_write(fds[1], (address as usize + n) as *const c_void, 1) } != 1 {
            break;
        }
        // SAFETY: one byte into our buffer.
        unsafe { libc_read(fds[0], out[n..].as_mut_ptr().cast(), 1) };
        n += 1;
    }
    // SAFETY: ours.
    unsafe {
        libc_close(fds[0]);
        libc_close(fds[1]);
    }
    n
}

unsafe extern "C" {
    #[link_name = "pipe"]
    fn libc_pipe(fds: *mut i32) -> i32;
    #[link_name = "write"]
    fn libc_write(fd: i32, buf: *const c_void, n: usize) -> isize;
    #[link_name = "read"]
    fn libc_read(fd: i32, buf: *mut c_void, n: usize) -> isize;
    #[link_name = "close"]
    fn libc_close(fd: i32) -> i32;
}

/// The guest state of one host thread. Not `Send`: FEXCore's thread state belongs to the
/// thread that made it.
#[derive(Clone, Copy)]
pub struct Thread(*mut c_void);

impl Thread {
    /// A guest thread for the calling host thread, with its guest stack's top.
    pub fn new(stack_top: u64) -> Option<Thread> {
        // SAFETY: after `init`.
        let thread = unsafe { fexb_thread_new(stack_top) };
        (!thread.is_null()).then_some(Thread(thread))
    }

    /// Frees the state (and its call-return stack).
    ///
    /// # Safety
    /// On the thread that made it, with no guest code of it running or to run again.
    pub unsafe fn free(self) {
        // SAFETY: the caller's.
        unsafe { fexb_thread_free(self.0) }
    }

    /// Calls guest code at `rip` with integer arguments and returns RAX.
    ///
    /// # Safety
    /// `rip` is x86-64 code in mapped memory that follows the Win64 convention, and the
    /// calling thread is the one this state was made on.
    pub unsafe fn call(self, rip: u64, args: &[u64]) -> u64 {
        // SAFETY: the caller's.
        unsafe { fexb_call(self.0, rip, args.as_ptr(), args.len() as i32) }
    }

    /// The guest's general registers between calls.
    pub fn gregs(self) -> *mut [u64; 16] {
        // SAFETY: a live thread state.
        unsafe { fexb_gregs(self.0).cast() }
    }

    /// The GS base: the thread's TEB under Windows.
    pub fn set_gs(self, base: u64) {
        // SAFETY: a live thread state.
        unsafe { fexb_set_gs(self.0, base) }
    }

    /// A bus error at host `pc` (registers x0 to x30 at `gprs`, from the signal context): if it
    /// is translated code's access to an address not aligned for an atomic or store-ordered
    /// instruction, FEXCore repairs it and this returns what to add to the host pc.
    ///
    /// # Safety
    /// Called from the fault's signal handler on the thread this state belongs to, with that
    /// signal's registers.
    pub unsafe fn unaligned(self, pc: u64, gprs: *mut u64) -> Option<i32> {
        let mut adjust = 0i32;
        // SAFETY: the caller's.
        (unsafe { fexb_unaligned(self.0, pc, gprs, &mut adjust) } != 0).then_some(adjust)
    }

    /// Translates the block of guest code at `rip` without running it.
    ///
    /// # Safety
    /// `rip` is in mapped memory, on the thread this state was made on.
    pub unsafe fn compile(self, rip: u64) {
        // SAFETY: the caller's.
        unsafe { fexb_compile(self.0, rip) }
    }

    /// Guest code in the range changed: its translations are dropped.
    pub fn invalidate(self, start: u64, length: u64) {
        // SAFETY: a live thread state.
        unsafe { fexb_invalidate(self.0, start, length) }
    }
}

/// Guest-to-host calls handled so far.
pub fn service_calls() -> u64 {
    // SAFETY: reads a counter.
    unsafe { fexb_service_calls() }
}

/// Messages FEXCore has logged so far (the first sixty are printed).
pub fn messages() -> u64 {
    // SAFETY: reads a counter.
    unsafe { fexb_messages() }
}

// Guest exceptions: the state, resumes, faults (`shim/context.cpp`).
mod context;
pub use context::State;

/// Whether `pc` lies in FEXCore's translated code (anonymous executable memory). Signal-safe.
pub fn is_jit(pc: u64) -> bool {
    // SAFETY: one kernel query.
    unsafe { fexb_is_jit(pc) != 0 }
}

/// What the last unaligned-access repair on this thread answered: 1 repaired, 0 not an
/// instruction FEXCore repairs, -1 the pc is not translated code, -2 no state, -3 none yet.
pub fn last_unaligned() -> i32 {
    // SAFETY: reads a thread-local.
    unsafe { fexb_last_unaligned() }
}

/// The host pc of the last unaligned-access repair on this thread (0: none).
pub fn last_unaligned_pc() -> u64 {
    // SAFETY: reads a thread-local.
    unsafe { fexb_last_unaligned_pc() }
}

/// The newest repairs (at most 64), newest first: host pc, and the instruction word there
/// before (high 32 bits) and after (low 32 bits) the repair.
pub fn repairs() -> Vec<(u64, u32, u32)> {
    let (mut pcs, mut words) = ([0u64; 64], [0u64; 64]);
    // SAFETY: two buffers of 64.
    let n = unsafe { fexb_repairs(pcs.as_mut_ptr(), words.as_mut_ptr(), 64) } as usize;
    (0..n)
        .map(|i| (pcs[i], (words[i] >> 32) as u32, words[i] as u32))
        .collect()
}
