//! The context module's names where the guest's code is translated (a native arm64 host).
//!
//! On x86-64 these are assembly: they capture the caller's registers before any Rust code
//! runs, and resume a context by loading it into the processor. With a translator the guest's
//! registers are in its state when a service is called (`guest::Frame`, and the rest through
//! `guest::exceptions()`), so the capturing entries are ordinary services that build the
//! caller's context from that state, and resuming means loading a context into the state and
//! returning to the translator from the service that runs in the translator entry owning the
//! context's stack (`fexbridge/shim/context.cpp`: every host frame deeper than that service,
//! nested translator entries included, is left with a jump).
//!
//! A fault in translated code (`dispatch::dispatch_signal`) is carried here too: the signal
//! handler rebuilds the guest state at the faulting instruction, keeps it as the thread's
//! pending fault and sends the thread back into the translator at `FaultEntry`'s `syscall`;
//! that service then dispatches the fault like a raised exception, outside the signal handler.

use std::cell::UnsafeCell;

use super::dispatch;
use super::*;
use crate::guest::{self, Frame, State};

const R10: usize = 10;
const R11: usize = 11;

/// EFLAGS bits a resumed context sets: the status flags and the direction flag.
const EFLAGS_RESTORED: u32 = 0x0CD5;

fn exceptions() -> &'static guest::Exceptions {
    guest::exceptions()
        .expect("no exception backend: the binary that links the translator sets one")
}

/// The Windows context of a guest state.
pub(super) fn context_from_state(ctx: &mut Context, s: &State) {
    capture_segments(ctx);
    ctx.context_flags = CONTEXT_CAPTURED;
    ctx.gpr = s.gregs;
    ctx.rip = s.rip;
    ctx.eflags = s.eflags;
    ctx.mx_csr = s.mxcsr;
    ctx.flt_save.mx_csr = s.mxcsr;
    ctx.flt_save.mx_csr_mask = 0xFFFF;
    ctx.flt_save.control_word = s.fcw;
    ctx.flt_save.xmm = s.xmm;
}

/// The guest state of a Windows context.
fn state_from_context(ctx: &Context) -> State {
    State {
        gregs: ctx.gpr,
        rip: ctx.rip,
        eflags: ctx.eflags & EFLAGS_RESTORED,
        mxcsr: ctx.mx_csr & 0xFFFF,
        fcw: ctx.flt_save.control_word,
        pad: [0; 3],
        xmm: ctx.flt_save.xmm,
    }
}

/// The context of a service's caller as `RtlCaptureContext` reports it: Rip the return
/// address, Rsp as it is after the return. The stub moved RCX to R10 and its `syscall` put the
/// return rip in RCX and the flags in R11: RCX is taken back from R10 and EFLAGS from R11.
///
/// # Safety
/// The frame of a call the guest made.
unsafe fn capture_caller(frame: &Frame, ctx: &mut Context) {
    let mut s = (exceptions().state)().unwrap_or_default();
    // SAFETY: the frame's registers are the live state of the call.
    unsafe {
        s.gregs = *frame.gregs;
        s.xmm = *frame.xmm;
        s.eflags = s.gregs[R11] as u32;
        s.gregs[RCX] = s.gregs[R10];
        s.rip = frame.return_address();
    }
    s.gregs[RSP] += 8;
    context_from_state(ctx, &s);
}

/// `VOID RtlCaptureContext(PCONTEXT)`. Like Windows it writes the control, integer, segment and
/// floating-point parts and leaves the home-space, debug and extended fields alone.
#[allow(non_snake_case)]
pub mod RtlCaptureContext {
    use super::*;
    /// # Safety
    /// The frame of a call the guest made.
    pub unsafe fn marshal(frame: &mut Frame) {
        let mut full = AlignedContext::zeroed();
        // SAFETY: the caller's; the record is the guest's, 8-byte aligned at least.
        unsafe {
            capture_caller(frame, &mut full.0);
            let out = frame.int(0) as *mut Context;
            if out.is_null() {
                return;
            }
            let c = &full.0;
            (*out).context_flags = c.context_flags;
            (*out).mx_csr = c.mx_csr;
            (
                (*out).seg_cs,
                (*out).seg_ds,
                (*out).seg_es,
                (*out).seg_fs,
                (*out).seg_gs,
                (*out).seg_ss,
            ) = (c.seg_cs, c.seg_ds, c.seg_es, c.seg_fs, c.seg_gs, c.seg_ss);
            (*out).eflags = c.eflags;
            (*out).gpr = c.gpr;
            (*out).rip = c.rip;
            (*out).flt_save = c.flt_save;
        }
    }
    pub static ENTRY: guest::Entry = guest::Entry::new(marshal, std::ptr::null());
}

/// The entries that capture their caller's context and hand it to a body in `dispatch`, as the
/// x86-64 build's assembly stubs do. A body that returns gives RAX.
macro_rules! capturing {
    ($($name:ident => $body:path),* $(,)?) => {$(
        #[allow(non_snake_case)]
        pub mod $name {
            use super::*;
            /// # Safety
            /// The frame of a call the guest made.
            pub unsafe fn marshal(frame: &mut Frame) {
                let mut ctx = AlignedContext::zeroed();
                // SAFETY: the caller's.
                let r = unsafe {
                    capture_caller(frame, &mut ctx.0);
                    $body(&raw mut ctx.0)
                };
                frame.set_rax(r);
            }
            pub static ENTRY: guest::Entry = guest::Entry::new(marshal, std::ptr::null());
        }
    )*};
}
capturing! {
    RaiseException => dispatch::raise_exception_entry,
    RtlUnwindEx => dispatch::unwind_ex_entry,
    RtlUnwind => dispatch::unwind_entry,
    RtlCaptureStackBackTrace => dispatch::backtrace_entry,
}

/// Transfer control to `ctx` and never come back: the context is loaded into the guest state
/// and the thread returns to the guest from the service that runs in the translator entry
/// owning the context's stack. Host frames between are abandoned without running destructors,
/// as on x86-64.
///
/// # Safety
/// Called from inside a service (directly, or from a host function a service called).
pub unsafe fn restore_context(ctx: &Context) -> ! {
    let ex = exceptions();
    if let Some(frame) = (ex.resume_frame)(ctx.rsp()) {
        // SAFETY: the gaps below that host frame are about to be left.
        unsafe {
            dispatch::drop_gaps_below(frame);
            (ex.resume)(&state_from_context(ctx));
        }
    }
    eprintln!(
        "[xhost] a guest context was to be resumed outside every host service: cannot be done"
    );
    crate::crash::end(EXIT_UNHANDLED_EXCEPTION);
}

/// The segment selectors a 64-bit Windows thread has (what the x86-64 build reads from the
/// processor under Rosetta is the host's; the guest only compares them with these).
pub fn capture_segments(ctx: &mut Context) {
    (
        ctx.seg_cs, ctx.seg_ds, ctx.seg_es, ctx.seg_fs, ctx.seg_gs, ctx.seg_ss,
    ) = (0x33, 0x2b, 0x2b, 0x53, 0x2b, 0x2b);
}

/// The guest stack pointer at which a walk out of the outermost frame of the next guest call
/// (four arguments) arrives: what a gap records (`dispatch::call_through_gap`).
pub(super) fn call_return_rsp() -> u64 {
    (exceptions().call_return_rsp)(4)
}

// ---------------------------------------------------------------------------------------------
// Faults in translated code
// ---------------------------------------------------------------------------------------------

/// A fault taken by the signal handler and waiting for `FaultEntry` on this thread.
struct Pending {
    armed: bool,
    ctx: AlignedContext,
    rec: ExceptionRecord,
}

thread_local! {
    static PENDING: UnsafeCell<Pending> = const {
        UnsafeCell::new(Pending {
            armed: false,
            // SAFETY: plain data; all zeroes is a valid value of both.
            ctx: unsafe { std::mem::zeroed() },
            rec: unsafe { std::mem::zeroed() },
        })
    };
}

/// Keep a fault for `FaultEntry` (from the signal handler of the faulting thread).
pub(super) fn arm_fault(ctx: &Context, rec: &ExceptionRecord) {
    PENDING.with(|p| {
        // SAFETY: this thread's own record; the service that reads it runs after the signal.
        let p = unsafe { &mut *p.get() };
        p.ctx = AlignedContext(*ctx);
        p.rec = *rec;
        p.armed = true;
    });
}

/// Where the fault's thread goes from the signal handler: `FaultEntry`'s `syscall`. (Its first
/// instruction would overwrite R10; the guest's registers at the fault are the pending ones.)
pub(super) fn fault_entry_rip() -> u64 {
    guest::addr!(FaultEntry) as u64 + 3
}

/// The service a faulting thread is sent to: the pending fault is dispatched as an exception
/// raised at the faulting instruction (vectored handlers, the frames' handlers, the top-level
/// filter); it resumes the thread at the handler's choice or ends the process.
#[allow(non_snake_case)]
pub mod FaultEntry {
    use super::*;
    /// # Safety
    /// Only reached from `dispatch_signal`'s redirection, on the faulting thread.
    pub unsafe fn marshal(_frame: &mut Frame) {
        let (mut ctx, mut rec, armed) = PENDING.with(|p| {
            // SAFETY: this thread's own record.
            let p = unsafe { &mut *p.get() };
            let armed = std::mem::replace(&mut p.armed, false);
            (p.ctx, p.rec, armed)
        });
        if !armed {
            eprintln!("[xhost] the fault entry was called with no fault pending");
            crate::crash::end(EXIT_UNHANDLED_EXCEPTION);
        }
        // SAFETY: a service of the faulting thread; the context is the guest's at the fault.
        unsafe { dispatch::raise(&raw mut rec, &raw mut ctx.0) }
    }
    pub static ENTRY: guest::Entry = guest::Entry::new(marshal, std::ptr::null());
}
