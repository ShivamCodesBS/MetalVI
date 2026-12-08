//! Service family: seh. See services/mod.rs for conventions.
//!
//! Windows x64 structured exception handling for guest code: table-based
//! unwinding (`.pdata` / UNWIND_INFO), exception dispatch and the unwind pass.
//! The language handlers themselves (`__CxxFrameHandler3/4`,
//! `__C_specific_handler`, MinGW's `__gxx_personality_seh0`) are guest code;
//! this file provides the operating-system half they call back into.
//!
//! * `lookup`   — image and function-table lookup (`RtlPcToFileHeader`, `RtlLookupFunctionEntry`).
//! * `unwind`   — `RtlVirtualUnwind`: unwind-code interpretation, epilogue detection, chained info.
//! * `context`  — the assembly: `RtlCaptureContext`, the context-capturing entry stubs,
//!   the context restore and the trampoline every language handler is called through.
//! * `dispatch` — `RaiseException`, the handler search, `RtlUnwindEx`, unhandled-exception
//!   reporting, hardware faults (`dispatch_fault`) and `RtlCaptureStackBackTrace`.
//! * here       — the structure layouts, vectored handlers and the top-level filter.
//!
//! # Host frames (the one structural limitation)
//!
//! On Windows every frame on a thread's stack is described by unwind tables.
//! Here only guest frames are: host (Rust) frames have no Windows unwind data
//! and are never interpreted. A walk therefore stops at the first return
//! address outside every guest image, with two exceptions that are bridged
//! exactly: the host frames of an exception dispatch or unwind already in
//! progress on the thread (see `dispatch::Gap`), which is what makes
//! throw → handler → `RtlUnwindEx` → catch work. Consequences:
//!
//! * An exception cannot propagate through a host service that called back
//!   into the guest (a `qsort` comparator, a thread start routine, a thread
//!   pool callback). At that boundary the search ends and the exception is
//!   reported as unhandled, even if a guest frame further out has a handler.
//! * Hardware faults are only dispatched when they happen in guest code; a
//!   fault inside a host service called with a bad guest pointer is a host crash.
//!
//! Where the guest is translated (arm64) the dispatcher and unwinder are the same; capturing
//! and resuming a context go through the translator's state (`seh/context_translated.rs`), and
//! a fault in translated code is rebuilt into the guest's state and dispatched from a service
//! (`dispatch::dispatch_signal`). The tests of that are in the binary (`translated/seh_tests.rs`).

#[cfg(target_arch = "x86_64")]
mod context;
#[cfg(not(target_arch = "x86_64"))]
#[path = "seh/context_translated.rs"]
mod context;
mod dispatch;
mod lookup;
mod unwind;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cpu;
use crate::registry::Registry;

#[cfg(target_arch = "x86_64")]
pub use context::RtlCaptureContext;
#[cfg(not(target_arch = "x86_64"))]
pub use dispatch::{REGISTER_NAMES, synchronous_fault};
#[cfg(target_arch = "x86_64")]
pub use dispatch::{dispatch_fault, dispatch_fault_with_access};
pub use dispatch::{dispatch_signal, signal_code};
pub use lookup::{
    RtlLookupFunctionEntry, RtlPcToFileHeader, add_function_table, remove_function_table,
};
pub use unwind::RtlVirtualUnwind;

// ---------------------------------------------------------------------------------------------
// Structure layouts (Windows x64)
// ---------------------------------------------------------------------------------------------

/// RUNTIME_FUNCTION: one `.pdata` entry (image-relative addresses).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin: u32,
    pub end: u32,
    pub unwind: u32,
}

/// Indices into `Context::gpr`, in the encoding order unwind codes use.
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

pub const CONTEXT_AMD64: u32 = 0x0010_0000;
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x1;
pub const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x2;
pub const CONTEXT_SEGMENTS: u32 = CONTEXT_AMD64 | 0x4;
pub const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x8;
/// What `RtlCaptureContext` reports: CONTEXT_FULL plus the segment registers.
pub const CONTEXT_CAPTURED: u32 =
    CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_SEGMENTS | CONTEXT_FLOATING_POINT;

/// XMM_SAVE_AREA32, the FXSAVE image inside CONTEXT.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FltSave {
    pub control_word: u16,
    pub status_word: u16,
    pub tag_word: u8,
    pub reserved1: u8,
    pub error_opcode: u16,
    pub error_offset: u32,
    pub error_selector: u16,
    pub reserved2: u16,
    pub data_offset: u32,
    pub data_selector: u16,
    pub reserved3: u16,
    pub mx_csr: u32,
    pub mx_csr_mask: u32,
    pub float_registers: [[u64; 2]; 8],
    pub xmm: [[u64; 2]; 16],
    pub reserved4: [u8; 96],
}

/// CONTEXT for AMD64: 0x4D0 bytes. Windows aligns it to 16 bytes; this type
/// only requires 8 so that references to guest-supplied records are always
/// valid, and `AlignedContext` is used for the ones the host allocates.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Context {
    pub p_home: [u64; 6],
    pub context_flags: u32,
    pub mx_csr: u32,
    pub seg_cs: u16,
    pub seg_ds: u16,
    pub seg_es: u16,
    pub seg_fs: u16,
    pub seg_gs: u16,
    pub seg_ss: u16,
    pub eflags: u32,
    pub dr: [u64; 6],
    /// Rax, Rcx, Rdx, Rbx, Rsp, Rbp, Rsi, Rdi, R8..R15.
    pub gpr: [u64; 16],
    pub rip: u64,
    pub flt_save: FltSave,
    pub vector_register: [[u64; 2]; 26],
    pub vector_control: u64,
    pub debug_control: u64,
    pub last_branch_to_rip: u64,
    pub last_branch_from_rip: u64,
    pub last_exception_to_rip: u64,
    pub last_exception_from_rip: u64,
}

impl Context {
    pub fn zeroed() -> Context {
        unsafe { std::mem::zeroed() }
    }
    #[inline]
    pub fn rsp(&self) -> u64 {
        self.gpr[RSP]
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct AlignedContext(pub Context);

impl AlignedContext {
    pub fn zeroed() -> AlignedContext {
        AlignedContext(Context::zeroed())
    }
}

pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;

/// EXCEPTION_RECORD (0x98 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExceptionRecord {
    pub code: u32,
    pub flags: u32,
    pub record: *mut ExceptionRecord,
    pub address: u64,
    pub nparams: u32,
    pub _pad: u32,
    pub info: [u64; EXCEPTION_MAXIMUM_PARAMETERS],
}

impl ExceptionRecord {
    pub fn new(code: u32, flags: u32, address: u64) -> ExceptionRecord {
        ExceptionRecord {
            code,
            flags,
            record: std::ptr::null_mut(),
            address,
            nparams: 0,
            _pad: 0,
            info: [0; 15],
        }
    }
}

/// DISPATCHER_CONTEXT (0x50 bytes), the fourth argument of a language handler.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DispatcherContext {
    pub control_pc: u64,
    pub image_base: u64,
    pub function_entry: *const RuntimeFunction,
    pub establisher_frame: u64,
    pub target_ip: u64,
    pub context_record: *mut Context,
    pub language_handler: u64,
    pub handler_data: u64,
    pub history_table: u64,
    pub scope_index: u32,
    pub fill0: u32,
}

/// KNONVOLATILE_CONTEXT_POINTERS: where each register of an unwound context was read from.
#[repr(C)]
pub struct ContextPointers {
    pub floating: [*mut [u64; 2]; 16],
    pub integer: [*mut u64; 16],
}

/// EXCEPTION_POINTERS.
#[repr(C)]
pub struct ExceptionPointers {
    pub record: *mut ExceptionRecord,
    pub context: *mut Context,
}

pub const EXCEPTION_NONCONTINUABLE: u32 = 0x01;
pub const EXCEPTION_UNWINDING: u32 = 0x02;
pub const EXCEPTION_EXIT_UNWIND: u32 = 0x04;
pub const EXCEPTION_STACK_INVALID: u32 = 0x08;
pub const EXCEPTION_NESTED_CALL: u32 = 0x10;
pub const EXCEPTION_TARGET_UNWIND: u32 = 0x20;
pub const EXCEPTION_COLLIDED_UNWIND: u32 = 0x40;

pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
pub const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const EXCEPTION_INT_OVERFLOW: u32 = 0xC000_0095;
pub const EXCEPTION_FLT_DIVIDE_BY_ZERO: u32 = 0xC000_008E;
pub const EXCEPTION_FLT_INVALID_OPERATION: u32 = 0xC000_0090;
pub const EXCEPTION_FLT_OVERFLOW: u32 = 0xC000_0091;
pub const EXCEPTION_FLT_UNDERFLOW: u32 = 0xC000_0093;
pub const EXCEPTION_FLT_INEXACT_RESULT: u32 = 0xC000_008F;
pub const STATUS_NONCONTINUABLE_EXCEPTION: u32 = 0xC000_0025;
pub const STATUS_INVALID_DISPOSITION: u32 = 0xC000_0026;
pub const STATUS_UNWIND: u32 = 0xC000_0027;
pub const STATUS_BAD_STACK: u32 = 0xC000_0028;
pub const STATUS_LONGJUMP: u32 = 0x8000_0026;
pub const STATUS_UNWIND_CONSOLIDATE: u32 = 0x8000_0029;
/// The Microsoft C++ exception code ("msc" | 0xE0000000).
pub const EXCEPTION_CPP: u32 = 0xE06D_7363;

pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;

/// Process exit code used when a guest exception has no handler.
pub const EXIT_UNHANDLED_EXCEPTION: i32 = 89;

// ---------------------------------------------------------------------------------------------
// Vectored handlers and the top-level filter
// ---------------------------------------------------------------------------------------------

struct Vectored {
    id: usize,
    handler: usize,
}

static VECTORED: Mutex<Vec<Vectored>> = Mutex::new(Vec::new());
static NEXT_VECTORED_ID: AtomicUsize = AtomicUsize::new(0x5E40_0010);
static TOP_LEVEL_FILTER: AtomicUsize = AtomicUsize::new(0);

/// More vectored handlers than this are registered but not called.
pub(crate) const MAX_VECTORED: usize = 64;

/// Snapshot of the vectored exception handlers, in calling order; returns how many.
/// A fixed array, not a `Vec`: a handler may leave through an unwind, which
/// abandons the host frames between without running destructors.
pub(crate) fn vectored_snapshot(out: &mut [usize; MAX_VECTORED]) -> usize {
    let v = VECTORED.lock().unwrap();
    let n = v.len().min(MAX_VECTORED);
    for (slot, e) in out.iter_mut().zip(v.iter()) {
        *slot = e.handler;
    }
    n
}

pub(crate) fn top_level_filter() -> usize {
    TOP_LEVEL_FILTER.load(Ordering::SeqCst)
}

guest_fn! {
    /// `PVOID AddVectoredExceptionHandler(ULONG First, PVECTORED_EXCEPTION_HANDLER Handler)`.
    /// The returned handle is opaque; it is only ever passed back to the remove call.
    fn AddVectoredExceptionHandler(first: u32, handler: usize) -> usize {
        if handler == 0 {
            return 0;
        }
        let id = NEXT_VECTORED_ID.fetch_add(0x10, Ordering::SeqCst);
        let mut v = VECTORED.lock().unwrap();
        if first != 0 {
            v.insert(0, Vectored { id, handler });
        } else {
            v.push(Vectored { id, handler });
        }
        id
    }
}

guest_fn! {
    /// `ULONG RemoveVectoredExceptionHandler(PVOID Handle)`: nonzero when the handle was registered.
    fn RemoveVectoredExceptionHandler(handle: usize) -> u32 {
        let mut v = VECTORED.lock().unwrap();
        match v.iter().position(|e| e.id == handle) {
            Some(i) => {
                v.remove(i);
                1
            }
            None => 0,
        }
    }
}

guest_fn! {
    /// Installs the process-wide filter and returns the previous one.
    fn SetUnhandledExceptionFilter(filter: usize) -> usize {
        TOP_LEVEL_FILTER.swap(filter, Ordering::SeqCst)
    }
}

guest_fn! {
    /// `LONG UnhandledExceptionFilter(EXCEPTION_POINTERS*)`: the result of the installed
    /// top-level filter, or EXCEPTION_CONTINUE_SEARCH when there is none. (Windows goes on
    /// to error reporting and the debugger here; neither exists in this process.)
    fn UnhandledExceptionFilter(pointers: *mut ExceptionPointers) -> i32 {
        match top_level_filter() {
            0 => EXCEPTION_CONTINUE_SEARCH,
            f => unsafe { cpu::call1(f, pointers as u64) as i32 },
        }
    }
}

/// The guest address of one of the entries that are services of their own where the guest is
/// translated (for the translated backend's tests, which call them from hand-written guest code).
#[cfg(not(target_arch = "x86_64"))]
pub fn translated_entry(name: &str) -> Option<usize> {
    use crate::guest::addr;
    Some(match name {
        "RtlCaptureContext" => addr!(context::RtlCaptureContext),
        "RaiseException" => addr!(context::RaiseException),
        "RtlUnwindEx" => addr!(context::RtlUnwindEx),
        "RtlUnwind" => addr!(context::RtlUnwind),
        "RtlCaptureStackBackTrace" => addr!(context::RtlCaptureStackBackTrace),
        _ => return None,
    })
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        RtlPcToFileHeader,
        RtlLookupFunctionEntry,
        RtlVirtualUnwind,
        AddVectoredExceptionHandler,
        RemoveVectoredExceptionHandler,
        SetUnhandledExceptionFilter,
        UnhandledExceptionFilter,
    );
    // These capture the caller's register state before any Rust code runs, so they are
    // assembly entry points rather than `guest_fn!` bodies.
    #[cfg(target_arch = "x86_64")]
    {
        r.add(
            "RtlCaptureContext",
            context::RtlCaptureContext as *const () as usize,
        );
        r.add(
            "RaiseException",
            context::RaiseException as *const () as usize,
        );
        r.add("RtlUnwindEx", context::RtlUnwindEx as *const () as usize);
        r.add("RtlUnwind", context::RtlUnwind as *const () as usize);
        r.add(
            "RtlCaptureStackBackTrace",
            context::RtlCaptureStackBackTrace as *const () as usize,
        );
    }
    // (Where the guest is translated they are services that read the caller's registers out of
    // the translator's state: see `seh/context_translated.rs`.)
    #[cfg(not(target_arch = "x86_64"))]
    {
        use context::{
            RaiseException, RtlCaptureContext, RtlCaptureStackBackTrace, RtlUnwind, RtlUnwindEx,
        };
        reg!(
            r,
            RtlCaptureContext,
            RaiseException,
            RtlUnwindEx,
            RtlUnwind,
            RtlCaptureStackBackTrace
        );
    }
}
