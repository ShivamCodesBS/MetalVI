//! Exception dispatch (the handler search), the unwind pass, and everything
//! that starts one: `RaiseException`, hardware faults, `RtlUnwindEx`.
//!
//! The two loops follow the documented Windows algorithm: for each frame,
//! `RtlLookupFunctionEntry` + `RtlVirtualUnwind`, then call the frame's
//! language handler with a DISPATCHER_CONTEXT and act on its disposition.
//!
//! # Gaps
//!
//! A language handler is guest code called from this file, and it calls back
//! into this file (`RtlUnwindEx`, or `RaiseException` for a nested throw). So
//! the thread's stack interleaves guest frames with host frames, and a walk
//! that starts inside a handler reaches a host return address after the
//! handler's outermost frame. Windows has real frames there
//! (`RtlpExecuteHandlerForException`, `RtlpExecuteHandlerForUnwind`,
//! `KiUserExceptionDispatcher`, `RcConsolidateFrames`) whose unwind data and
//! handlers produce the nested-exception and collided-unwind behaviour. Here
//! each such call goes through `context::gap_trampoline`, which records its
//! stack pointer in a `Gap` kept in a per-thread list. A walk whose context
//! has a non-guest Rip and exactly a recorded stack pointer has arrived at
//! that gap and continues the way Windows would:
//!
//! * `Search`  — a handler called by the search pass. A search arriving here
//!   is a nested exception; any walk then continues from the context the outer
//!   exception was raised in.
//! * `Unwind`  — a handler called by the unwind pass. Arriving here is a
//!   collided unwind: the walk takes over the frame that unwind was working on.
//! * `Resume`  — a vectored handler or a consolidation callback (a C++ catch
//!   block): the walk continues from a fixed context.
//!
//! Any other host return address ends the walk (see the module docs in
//! `seh.rs`): host frames are never interpreted with Windows unwind rules.

use std::cell::Cell;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use super::context::{self, restore_context};
use super::lookup;
use super::unwind::{UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, virtual_unwind};
use super::*;
use crate::{crash, module, teb};

/// A walk longer than this is a corrupt stack, not a deep one.
const MAX_FRAMES: usize = 1 << 20;

const DISPOSITION_CONTINUE_EXECUTION: u32 = 0;
const DISPOSITION_CONTINUE_SEARCH: u32 = 1;
const DISPOSITION_NESTED_EXCEPTION: u32 = 2;

fn trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XH_SEH_TRACE").is_some())
}

// ---------------------------------------------------------------------------------------------
// Gaps
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GapKind {
    Search,
    Unwind,
    Resume,
}

/// One host frame of exception machinery that is currently calling guest code.
#[repr(C)]
pub struct Gap {
    /// Stack pointer at the call into the guest; written by `gap_trampoline` (must be first).
    sp: u64,
    prev: *mut Gap,
    kind: GapKind,
    /// `Search`: establisher frame of the handler being run.
    establisher: u64,
    /// `Search` / `Resume`: the context a walk continues from.
    resume: *const Context,
    /// `Unwind`: the dispatcher context of the frame being unwound.
    disp: *mut DispatcherContext,
}

thread_local! {
    static GAPS: Cell<*mut Gap> = const { Cell::new(null_mut()) };
    static UNHANDLED_DEPTH: Cell<u32> = const { Cell::new(0) };
}

impl Gap {
    fn new(
        kind: GapKind,
        establisher: u64,
        resume: *const Context,
        disp: *mut DispatcherContext,
    ) -> Gap {
        Gap {
            sp: 0,
            prev: null_mut(),
            kind,
            establisher,
            resume,
            disp,
        }
    }
}

/// Call guest code at `target` with four arguments, with `gap` describing this call to walks.
unsafe fn call_through_gap(gap: &mut Gap, target: u64, a: u64, b: u64, c: u64, d: u64) -> u64 {
    let gp = gap as *mut Gap;
    (*gp).prev = GAPS.get();
    GAPS.set(gp);
    #[cfg(target_arch = "x86_64")]
    let r = crate::cpu::call6(
        context::gap_trampoline as *const () as usize,
        a,
        b,
        c,
        d,
        target,
        gp as u64,
    );
    // (A translated guest has a stack of its own: the call goes straight in, no trampoline on the
    // stack: what a walk out of the callee's outermost frame arrives at is computed instead.)
    #[cfg(not(target_arch = "x86_64"))]
    let r = {
        (*gp).sp = context::call_return_rsp();
        crate::cpu::call4(target as usize, a, b, c, d)
    };
    GAPS.set((*gp).prev);
    r
}

unsafe fn find_gap(sp: u64) -> *mut Gap {
    let mut g = GAPS.get();
    while !g.is_null() && (*g).sp != sp {
        g = (*g).prev;
    }
    g
}

/// Forget the gaps whose host frames lie below `sp`: they are about to be
/// abandoned by a context restore to a frame at `sp`.
pub(super) unsafe fn drop_gaps_below(sp: u64) {
    let mut g = GAPS.get();
    while !g.is_null() && (g as u64) < sp {
        g = (*g).prev;
    }
    GAPS.set(g);
}

/// Forget gaps that are deeper in the stack than the caller. Their frames are
/// gone: guest code left them without our help (a `longjmp` that restores
/// registers directly instead of unwinding). Called before every walk.
#[inline(never)]
unsafe fn drop_dead_gaps() {
    let here = 0u8;
    drop_gaps_below(&raw const here as u64);
}

// ---------------------------------------------------------------------------------------------
// Frame classification
// ---------------------------------------------------------------------------------------------

enum Frame {
    /// Guest code with a function table entry.
    Function {
        image_base: usize,
        fe: *const RuntimeFunction,
    },
    /// Guest code without one: a leaf function, the return address is at [rsp].
    Leaf,
    Gap(*mut Gap),
    /// Host code that is not exception machinery. Walks stop here.
    Host,
}

unsafe fn locate(ctx: &Context) -> Frame {
    match lookup::function_entry(ctx.rip as usize) {
        Some((image_base, fe)) if !fe.is_null() => Frame::Function { image_base, fe },
        Some(_) => Frame::Leaf,
        None => {
            let g = find_gap(ctx.rsp());
            if g.is_null() {
                Frame::Host
            } else {
                Frame::Gap(g)
            }
        }
    }
}

unsafe fn pop_return_address(ctx: &mut Context) {
    ctx.rip = (ctx.gpr[RSP] as *const u64).read_unaligned();
    ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(8);
}

/// Unwinding a frame must move the stack pointer towards the stack base.
fn stack_moved_up(before: u64, ctx: &Context) -> bool {
    ctx.rsp() > before && ctx.rsp() & 7 == 0
}

// ---------------------------------------------------------------------------------------------
// The search pass
// ---------------------------------------------------------------------------------------------

pub(super) enum Outcome {
    /// A handler asked for execution to continue from the (possibly modified) context.
    Continue,
    /// No handler took the exception; `stopped_at` is where the search ended.
    Unhandled { stopped_at: u64 },
}

/// First-chance dispatch: vectored handlers, then the frame-based search from
/// `ctx` outwards. Does not return when a handler unwinds (catches).
pub(super) unsafe fn dispatch_exception(rec: *mut ExceptionRecord, ctx: *mut Context) -> Outcome {
    // What the walk resumes from when a nested walk comes back through one of
    // our handler calls. Handlers get `ctx` itself and may edit it.
    let pristine = AlignedContext(*ctx);
    drop_dead_gaps();
    if trace() {
        eprintln!(
            "[seh t{:x}] dispatch {:#010x} flags {:#x} at {}",
            teb::current_thread_id(),
            (*rec).code,
            (*rec).flags,
            module::describe((*ctx).rip as usize)
        );
    }

    let mut handlers = [0usize; MAX_VECTORED];
    let count = vectored_snapshot(&mut handlers);
    for &handler in &handlers[..count] {
        let mut pointers = ExceptionPointers {
            record: rec,
            context: ctx,
        };
        let mut gap = Gap::new(GapKind::Resume, 0, &pristine.0, null_mut());
        let r =
            call_through_gap(&mut gap, handler as u64, &raw mut pointers as u64, 0, 0, 0) as i32;
        if r == EXCEPTION_CONTINUE_EXECUTION {
            return Outcome::Continue;
        }
    }

    let mut cur = pristine;
    // UNWIND_HISTORY_TABLE (0xD8 bytes): a lookup cache on Windows, passed through untouched here.
    let mut history = [0u64; 27];
    let mut flags = (*rec).flags & EXCEPTION_NONCONTINUABLE;
    let mut nested_frame = 0u64;

    for _ in 0..MAX_FRAMES {
        let mut pending: Option<DispatcherContext> = None;
        match locate(&cur.0) {
            Frame::Function { image_base, fe } => {
                let control_pc = cur.0.rip;
                let sp = cur.0.rsp();
                let (mut data, mut frame) = (0u64, 0u64);
                let handler = virtual_unwind(
                    UNW_FLAG_EHANDLER,
                    image_base,
                    control_pc as usize,
                    fe,
                    &mut cur.0,
                    &mut data,
                    &mut frame,
                    null_mut(),
                );
                if !stack_moved_up(sp, &cur.0) {
                    eprintln!(
                        "[xhost] exception dispatch: stack is corrupt above {}",
                        module::describe(control_pc as usize)
                    );
                    return Outcome::Unhandled {
                        stopped_at: control_pc,
                    };
                }
                if handler != 0 {
                    pending = Some(DispatcherContext {
                        control_pc,
                        image_base: image_base as u64,
                        function_entry: fe,
                        establisher_frame: frame,
                        target_ip: 0,
                        context_record: &raw mut cur.0,
                        language_handler: handler,
                        handler_data: data,
                        history_table: history.as_mut_ptr() as u64,
                        scope_index: 0,
                        fill0: 0,
                    });
                }
            }
            Frame::Leaf => pop_return_address(&mut cur.0),
            Frame::Gap(g) => match (*g).kind {
                // An exception raised inside a handler of an outer search and not
                // handled there: a nested exception. Frames up to that handler's
                // are searched again with EXCEPTION_NESTED_CALL set.
                GapKind::Search => {
                    flags |= EXCEPTION_NESTED_CALL;
                    nested_frame = nested_frame.max((*g).establisher);
                    cur.0 = *(*g).resume;
                }
                GapKind::Resume => cur.0 = *(*g).resume,
                // An exception raised inside an unwind handler: collided unwind.
                // The frames that unwind had already passed are gone; the search
                // continues with the frame it was working on, whose handler is
                // called again (now for this exception) with the dispatcher state
                // the unwind had reached.
                GapKind::Unwind => {
                    let d = *(*g).disp;
                    cur.0 = *d.context_record;
                    let (mut data, mut frame) = (0u64, 0u64);
                    virtual_unwind(
                        UNW_FLAG_NHANDLER,
                        d.image_base as usize,
                        d.control_pc as usize,
                        d.function_entry,
                        &mut cur.0,
                        &mut data,
                        &mut frame,
                        null_mut(),
                    );
                    pending = Some(DispatcherContext {
                        target_ip: 0,
                        context_record: &raw mut cur.0,
                        history_table: history.as_mut_ptr() as u64,
                        ..d
                    });
                }
            },
            Frame::Host => {
                return Outcome::Unhandled {
                    stopped_at: cur.0.rip,
                };
            }
        }

        let Some(mut disp) = pending else { continue };
        (*rec).flags = flags;
        let mut gap = Gap::new(
            GapKind::Search,
            disp.establisher_frame,
            &pristine.0,
            null_mut(),
        );
        let disposition = call_through_gap(
            &mut gap,
            disp.language_handler,
            rec as u64,
            disp.establisher_frame,
            ctx as u64,
            &raw mut disp as u64,
        ) as u32;
        if trace() {
            eprintln!(
                "[seh t{:x}]   search: frame {:#x} pc {} handler {} -> {disposition}",
                teb::current_thread_id(),
                disp.establisher_frame,
                module::describe(disp.control_pc as usize),
                module::describe(disp.language_handler as usize)
            );
        }
        flags |= (*rec).flags & EXCEPTION_NONCONTINUABLE;
        if nested_frame == disp.establisher_frame {
            flags &= !EXCEPTION_NESTED_CALL;
            nested_frame = 0;
        }
        match disposition {
            DISPOSITION_CONTINUE_EXECUTION => {
                if flags & EXCEPTION_NONCONTINUABLE != 0 {
                    return raise_status(STATUS_NONCONTINUABLE_EXCEPTION, rec, ctx);
                }
                return Outcome::Continue;
            }
            DISPOSITION_CONTINUE_SEARCH => {}
            DISPOSITION_NESTED_EXCEPTION => {
                flags |= EXCEPTION_NESTED_CALL;
                nested_frame = nested_frame.max(disp.establisher_frame);
            }
            _ => return raise_status(STATUS_INVALID_DISPOSITION, rec, ctx),
        }
    }
    Outcome::Unhandled {
        stopped_at: cur.0.rip,
    }
}

/// A handler broke the protocol; Windows raises a second, noncontinuable
/// exception that links to the first.
unsafe fn raise_status(status: u32, inner: *mut ExceptionRecord, ctx: *mut Context) -> Outcome {
    if (*inner).code == status {
        return Outcome::Unhandled {
            stopped_at: (*ctx).rip,
        };
    }
    let mut rec = ExceptionRecord::new(status, EXCEPTION_NONCONTINUABLE, (*ctx).rip);
    rec.record = inner;
    match dispatch_exception(&raw mut rec, ctx) {
        Outcome::Continue => Outcome::Unhandled {
            stopped_at: (*ctx).rip,
        },
        unhandled => {
            eprintln!(
                "[xhost] exception handler protocol violation: status {status:#010x} raised for exception {:#010x}",
                (*inner).code
            );
            unhandled
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Raising
// ---------------------------------------------------------------------------------------------

guest_fn! {
    /// Body of `RaiseException`; `ctx` is the caller's context captured by the entry stub.
    /// As on Windows the record's address is that of `RaiseException` itself, not the caller's.
    fn raise_exception_entry(ctx: *mut Context) -> u64 {
        let c = unsafe { &*ctx };
        let args = c.gpr[R9] as *const u64;
        let mut rec = ExceptionRecord::new(c.gpr[RCX] as u32, c.gpr[RDX] as u32 & EXCEPTION_NONCONTINUABLE, raise_exception_address());
        if !args.is_null() {
            let n = (c.gpr[R8] as u32 as usize).min(EXCEPTION_MAXIMUM_PARAMETERS);
            rec.nparams = n as u32;
            for (i, slot) in rec.info.iter_mut().enumerate().take(n) {
                *slot = unsafe { args.add(i).read_unaligned() };
            }
        }
        unsafe { raise(&raw mut rec, ctx) }
    }
}

/// Dispatch `rec` from `ctx`. Comes back only by resuming `ctx` (continuable
/// exception, handler said continue); otherwise control leaves through an
/// unwind or the process ends.
pub(super) unsafe fn raise(rec: *mut ExceptionRecord, ctx: *mut Context) -> ! {
    match dispatch_exception(rec, ctx) {
        Outcome::Continue => restore_context(&*ctx),
        Outcome::Unhandled { stopped_at } => {
            if unhandled(rec, ctx, stopped_at) {
                restore_context(&*ctx)
            }
            eprintln!(
                "[xhost] terminating: unhandled guest exception {:#010x}",
                (*rec).code
            );
            crate::crash::end(EXIT_UNHANDLED_EXCEPTION)
        }
    }
}

/// Last-chance handling: report, then give the top-level filter its say.
/// True when the filter asked for execution to continue.
unsafe fn unhandled(rec: *mut ExceptionRecord, ctx: *mut Context, stopped_at: u64) -> bool {
    report_unhandled(&*rec, &*ctx, stopped_at);
    let filter = top_level_filter();
    if filter == 0 {
        return false;
    }
    if UNHANDLED_DEPTH.get() != 0 {
        eprintln!("[xhost]   (raised inside the top-level exception filter; not calling it again)");
        return false;
    }
    UNHANDLED_DEPTH.set(1);
    eprintln!(
        "[xhost]   calling the top-level exception filter {}",
        module::describe(filter)
    );
    let mut pointers = ExceptionPointers {
        record: rec,
        context: ctx,
    };
    let r = crate::cpu::call1(filter, &raw mut pointers as u64) as i32;
    UNHANDLED_DEPTH.set(0);
    eprintln!("[xhost]   top-level exception filter returned {r}");
    r == EXCEPTION_CONTINUE_EXECUTION && (*rec).flags & EXCEPTION_NONCONTINUABLE == 0
}

fn code_name(code: u32) -> &'static str {
    match code {
        EXCEPTION_CPP => "Microsoft C++ exception",
        EXCEPTION_ACCESS_VIOLATION => "access violation",
        EXCEPTION_ILLEGAL_INSTRUCTION => "illegal instruction",
        EXCEPTION_BREAKPOINT => "breakpoint",
        EXCEPTION_INT_DIVIDE_BY_ZERO => "integer divide by zero",
        EXCEPTION_INT_OVERFLOW => "integer overflow",
        STATUS_NONCONTINUABLE_EXCEPTION => "noncontinuable exception continued",
        STATUS_INVALID_DISPOSITION => "invalid handler disposition",
        STATUS_BAD_STACK => "bad stack",
        0xC000_0409 => "stack buffer overrun / fast fail",
        0xC000_00FD => "stack overflow",
        0x2047_4343 => "GCC C++ exception",
        0x2147_4343 => "GCC forced unwind",
        0x406D_1388 => "set thread name",
        _ => "exception",
    }
}

/// `.?AVruntime_error@std@@` -> `std::runtime_error`; None for anything fancier (templates).
fn undecorate(name: &str) -> Option<String> {
    let body = name.strip_prefix(".?A")?.get(1..)?.strip_suffix("@@")?;
    if body.is_empty() || body.contains(['?', '$']) {
        return None;
    }
    let mut parts: Vec<&str> = body.split('@').collect();
    parts.reverse();
    Some(parts.join("::"))
}

/// The decorated names of the types a Microsoft C++ exception can be caught as
/// (most derived first), read from its ThrowInfo. Empty when anything on the
/// way is not inside a loaded guest image.
unsafe fn cpp_type_names(rec: &ExceptionRecord) -> Vec<String> {
    let mut names = Vec::new();
    if rec.code != EXCEPTION_CPP || rec.nparams < 4 || rec.info[2] == 0 {
        return names;
    }
    let readable = |addr: u64, len: u64| {
        lookup::image_for(addr as usize)
            .is_some_and(|i| addr.saturating_add(len) <= (i.base + i.size) as u64)
    };
    let rd32 = |addr: u64| (addr as *const u32).read_unaligned() as u64;
    let (throw_info, base) = (rec.info[2], rec.info[3]);
    if !readable(throw_info, 16) {
        return names;
    }
    let array = base + rd32(throw_info + 12);
    if !readable(array, 4) {
        return names;
    }
    let count = rd32(array).min(16);
    for i in 0..count {
        if !readable(array + 4 + i * 4, 4) {
            break;
        }
        let catchable = base + rd32(array + 4 + i * 4);
        if !readable(catchable, 8) {
            break;
        }
        // TypeDescriptor: vftable pointer, spare pointer, then the decorated name.
        let name = base + rd32(catchable + 4) + 16;
        let mut bytes = Vec::new();
        while bytes.len() < 512 && readable(name + bytes.len() as u64, 1) {
            let b = *((name + bytes.len() as u64) as *const u8);
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        names.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    names
}

/// The guest's frames by the unwinder, each with the nonvolatile registers it holds (a
/// caller's object pointers survive there when the faulting function has overwritten its
/// own). Returns the pointers of the callers' frames that the faulting frame no longer has
/// ("f<frame>.<register>"), for the memory report.
unsafe fn frames_report(ctx: &Context, most: usize) -> Vec<(String, u64)> {
    const KEPT: [usize; 8] = [RBX, 5, 6, 7, 12, 13, 14, 15];
    eprintln!("[xhost] guest frames (unwinder; with each frame's nonvolatile registers):");
    let mut extra: Vec<(String, u64)> = Vec::new();
    let mut n = 0;
    walk_frames_ctx(ctx, |c| {
        let regs: Vec<String> = KEPT
            .iter()
            .map(|&r| format!("{}={:x}", REGISTER_NAMES[r], c.gpr[r]))
            .collect();
        eprintln!(
            "[xhost]   #{n:<2} {}  [{}]",
            module::describe(c.rip as usize),
            regs.join(" ")
        );
        if (1..=8).contains(&n) {
            for &r in &KEPT {
                let v = c.gpr[r];
                if v >= 0x1_0000_0000
                    && extra.len() < 16
                    && !ctx.gpr.contains(&v)
                    && !extra.iter().any(|e| e.1 == v)
                    && module::find_by_addr(v as usize).is_none()
                {
                    extra.push((format!("f{n}.{}", REGISTER_NAMES[r]), v));
                }
            }
        }
        n += 1;
        n < most
    });
    extra
}

unsafe fn report_unhandled(rec: &ExceptionRecord, ctx: &Context, stopped_at: u64) {
    let thread = teb::current_thread_id();
    eprintln!(
        "\n[xhost] UNHANDLED guest exception {:#010x} ({}) on thread {thread:x}",
        rec.code,
        code_name(rec.code)
    );
    if rec.code == EXCEPTION_CPP {
        let names = cpp_type_names(rec);
        match names.first() {
            Some(first) => {
                let pretty = undecorate(first)
                    .map(|p| format!("{p}  "))
                    .unwrap_or_default();
                eprintln!("[xhost]   C++ type: {pretty}[{}]", names.join(", "));
            }
            None if rec.nparams >= 3 && rec.info[1] == 0 && rec.info[2] == 0 => eprintln!(
                "[xhost]   C++ rethrow (`throw;`) with no exception in flight being handled"
            ),
            None => eprintln!(
                "[xhost]   C++ type: not readable (ThrowInfo {:#x})",
                rec.info.get(2).copied().unwrap_or(0)
            ),
        }
    }
    if rec.code == EXCEPTION_ACCESS_VIOLATION && rec.nparams >= 2 {
        let what = match rec.info[0] {
            0 => "reading",
            1 => "writing",
            8 => "executing",
            _ => "accessing",
        };
        eprintln!("[xhost]   {what} address {:#x}", rec.info[1]);
        if let Some(note) = crate::dbg::FLOAT_POINTER_NOTE.get() {
            note(rec.info[1], &ctx.gpr);
        }
    }
    let params: Vec<String> = rec.info[..(rec.nparams as usize).min(15)]
        .iter()
        .map(|p| format!("{p:#x}"))
        .collect();
    eprintln!(
        "[xhost]   flags {:#x}, parameters [{}]",
        rec.flags,
        params.join(", ")
    );
    eprintln!(
        "[xhost]   raised at {} (rsp {:#x})",
        module::describe(ctx.rip as usize),
        ctx.rsp()
    );
    eprintln!("{}", register_lines(ctx));
    if lookup::image_for(stopped_at as usize).is_none() {
        eprintln!(
            "[xhost]   handler search ended at host frame {stopped_at:#x}: the guest was entered from host code there \
             (thread start or a callback), and exceptions do not propagate through host frames"
        );
    } else {
        eprintln!(
            "[xhost]   handler search ended at {}",
            module::describe(stopped_at as usize)
        );
    }
    let extra = frames_report(ctx, 48);
    eprintln!("[xhost] guest backtrace (stack scan):");
    crash::stack_scan(ctx.rsp() as usize, 24);
    let _ = &extra;
    // (Once: a fault raised again inside the top-level filter is not reported at length.)
    #[cfg(not(target_arch = "x86_64"))]
    {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::SeqCst) {
            host_memory_report(ctx, &extra);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The unwind pass
// ---------------------------------------------------------------------------------------------

/// `_JUMP_BUFFER` as `setjmp` fills it on x64.
#[repr(C)]
struct JumpBuffer {
    frame: u64,
    rbx: u64,
    rsp: u64,
    rbp: u64,
    rsi: u64,
    rdi: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rip: u64,
    mx_csr: u32,
    fp_csr: u16,
    spare: u16,
    xmm: [[u64; 2]; 10],
}

guest_fn! {
    /// Body of `RtlUnwindEx`. The fifth argument (OriginalContext) is scratch space on
    /// Windows; it is deliberately not written here because guest handlers pass the
    /// dispatcher's own context record for it. The sixth is the history table.
    fn unwind_ex_entry(ctx: *mut Context) -> u64 {
        let c = unsafe { &*ctx };
        let history = unsafe { ((c.rsp() + 0x28) as *const u64).read_unaligned() };
        unsafe { unwind_ex(c, c.gpr[RCX], c.gpr[RDX], c.gpr[R8] as *mut ExceptionRecord, c.gpr[R9], history) }
    }
}

guest_fn! {
    /// Body of `RtlUnwind`: `RtlUnwindEx` without a caller-supplied context or history table.
    fn unwind_entry(ctx: *mut Context) -> u64 {
        let c = unsafe { &*ctx };
        unsafe { unwind_ex(c, c.gpr[RCX], c.gpr[RDX], c.gpr[R8] as *mut ExceptionRecord, c.gpr[R9], 0) }
    }
}

unsafe fn unwind_failed(why: &str, rec: &ExceptionRecord, start: &Context, at: &Context) -> ! {
    eprintln!(
        "\n[xhost] FATAL unwind failure on thread {:x}: {why}",
        teb::current_thread_id()
    );
    eprintln!(
        "[xhost]   exception record {:#010x} ({}), flags {:#x}",
        rec.code,
        code_name(rec.code),
        rec.flags
    );
    eprintln!(
        "[xhost]   unwind requested from {}",
        module::describe(start.rip as usize)
    );
    eprintln!(
        "[xhost]   walk stopped at {} (rsp {:#x})",
        module::describe(at.rip as usize),
        at.rsp()
    );
    eprintln!("[xhost] guest backtrace (stack scan):");
    crash::stack_scan(start.rsp() as usize, 24);
    crate::crash::end(EXIT_UNHANDLED_EXCEPTION)
}

/// The second pass: call the unwind handler of every frame from `start` (the
/// context of `RtlUnwindEx`'s caller) up to `target_frame`, then continue
/// execution in that frame at `target_ip` with Rax = `retval`.
pub(super) unsafe fn unwind_ex(
    start: &Context,
    target_frame: u64,
    target_ip: u64,
    rec: *mut ExceptionRecord,
    retval: u64,
    history: u64,
) -> ! {
    let mut local_rec = ExceptionRecord::new(STATUS_UNWIND, 0, start.rip);
    let rec = if rec.is_null() {
        &raw mut local_rec
    } else {
        rec
    };
    let mut flags = EXCEPTION_UNWINDING
        | if target_frame == 0 {
            EXCEPTION_EXIT_UNWIND
        } else {
            0
        };
    drop_dead_gaps();
    if trace() {
        eprintln!(
            "[seh t{:x}] unwind to frame {target_frame:#x} ip {} record {:#010x} from {}",
            teb::current_thread_id(),
            module::describe(target_ip as usize),
            (*rec).code,
            module::describe(start.rip as usize)
        );
    }

    // `cur` is the context inside the frame being worked on (what its handler
    // sees and may edit); `prev` is that frame's caller.
    let mut cur = AlignedContext(*start);
    let mut prev;
    let mut collided: Option<DispatcherContext> = None;

    for _ in 0..MAX_FRAMES {
        let (control_pc, image_base, fe, handler, handler_data, frame, scope_index);
        if let Some(d) = collided.take() {
            // This unwind ran into an earlier one that is still calling a
            // handler. Take over the frame it was unwinding, and call that
            // frame's handler again with the dispatcher state it had reached.
            cur.0 = *d.context_record;
            prev = cur;
            let (mut data, mut f) = (0u64, 0u64);
            virtual_unwind(
                UNW_FLAG_NHANDLER,
                d.image_base as usize,
                d.control_pc as usize,
                d.function_entry,
                &mut prev.0,
                &mut data,
                &mut f,
                null_mut(),
            );
            (control_pc, image_base, fe) = (d.control_pc, d.image_base, d.function_entry);
            (handler, handler_data, frame, scope_index) = (
                d.language_handler,
                d.handler_data,
                d.establisher_frame,
                d.scope_index,
            );
            flags |= EXCEPTION_COLLIDED_UNWIND;
        } else {
            match locate(&cur.0) {
                Frame::Function {
                    image_base: base,
                    fe: entry,
                } => {
                    prev = cur;
                    let (mut data, mut f) = (0u64, 0u64);
                    let h = virtual_unwind(
                        UNW_FLAG_UHANDLER,
                        base,
                        cur.0.rip as usize,
                        entry,
                        &mut prev.0,
                        &mut data,
                        &mut f,
                        null_mut(),
                    );
                    if !stack_moved_up(cur.0.rsp(), &prev.0) {
                        unwind_failed("the stack is corrupt", &*rec, start, &cur.0);
                    }
                    (control_pc, image_base, fe) = (cur.0.rip, base as u64, entry);
                    (handler, handler_data, frame, scope_index) = (h, data, f, 0);
                }
                Frame::Leaf => {
                    pop_return_address(&mut cur.0);
                    continue;
                }
                Frame::Gap(g) => {
                    match (*g).kind {
                        GapKind::Search | GapKind::Resume => cur.0 = *(*g).resume,
                        GapKind::Unwind => collided = Some(*(*g).disp),
                    }
                    continue;
                }
                Frame::Host => unwind_failed(
                    "the target frame was not reached before a host frame. The guest was entered from host code there \
                     (thread start or a callback) and unwinding does not continue through host frames",
                    &*rec,
                    start,
                    &cur.0,
                ),
            }
        }
        if target_frame != 0 && target_frame < frame {
            unwind_failed(
                "the target frame is below the frame being unwound (STATUS_BAD_STACK)",
                &*rec,
                start,
                &cur.0,
            );
        }

        if handler != 0 {
            let mut disp = DispatcherContext {
                control_pc,
                image_base,
                function_entry: fe,
                establisher_frame: frame,
                target_ip,
                context_record: &raw mut cur.0,
                language_handler: handler,
                handler_data,
                history_table: history,
                scope_index,
                fill0: 0,
            };
            if frame == target_frame {
                flags |= EXCEPTION_TARGET_UNWIND;
            }
            (*rec).flags = flags;
            // In case the handler continues execution in this frame itself.
            cur.0.gpr[RAX] = retval;
            let mut gap = Gap::new(GapKind::Unwind, frame, null(), &raw mut disp);
            let disposition = call_through_gap(
                &mut gap,
                handler,
                rec as u64,
                frame,
                &raw mut cur.0 as u64,
                &raw mut disp as u64,
            ) as u32;
            if trace() {
                eprintln!(
                    "[seh t{:x}]   unwind: frame {frame:#x} pc {} handler {} flags {flags:#x} -> {disposition}",
                    teb::current_thread_id(),
                    module::describe(control_pc as usize),
                    module::describe(handler as usize)
                );
            }
            flags &= !(EXCEPTION_COLLIDED_UNWIND | EXCEPTION_TARGET_UNWIND);
            if disposition != DISPOSITION_CONTINUE_SEARCH {
                unwind_failed(
                    "an unwind handler returned an invalid disposition (STATUS_INVALID_DISPOSITION)",
                    &*rec,
                    start,
                    &cur.0,
                );
            }
        }
        if frame == target_frame {
            cur.0.gpr[RAX] = retval;
            if (*rec).code != STATUS_UNWIND_CONSOLIDATE {
                cur.0.rip = target_ip;
            }
            finish_unwind(&mut cur, rec)
        }
        cur = prev;
    }
    unwind_failed("the walk did not terminate", &*rec, start, &cur.0)
}

/// `RtlRestoreContext(ContextRecord, ExceptionRecord)`: the special record
/// codes, then the jump.
unsafe fn finish_unwind(cur: &mut AlignedContext, rec: *mut ExceptionRecord) -> ! {
    let r = &*rec;
    if r.code == STATUS_LONGJUMP && r.nparams == 1 && r.info[0] != 0 {
        // longjmp: the nonvolatile state comes from the jump buffer.
        let jb = (r.info[0] as *const JumpBuffer).read_unaligned();
        let c = &mut cur.0;
        c.gpr[RBX] = jb.rbx;
        c.gpr[RSP] = jb.rsp;
        c.gpr[RBP] = jb.rbp;
        c.gpr[RSI] = jb.rsi;
        c.gpr[RDI] = jb.rdi;
        c.gpr[12] = jb.r12;
        c.gpr[13] = jb.r13;
        c.gpr[14] = jb.r14;
        c.gpr[15] = jb.r15;
        c.rip = jb.rip;
        c.mx_csr = jb.mx_csr;
        c.flt_save.xmm[6..16].copy_from_slice(&jb.xmm);
        let control_word = jb.fp_csr;
        #[cfg(target_arch = "x86_64")]
        std::arch::asm!("fnclex", "fldcw word ptr [{}]", in(reg) &raw const control_word, options(nostack));
        #[cfg(not(target_arch = "x86_64"))]
        let _ = control_word;
    } else if r.code == STATUS_UNWIND_CONSOLIDATE && r.nparams >= 1 {
        // Frame consolidation: the callback (for C++, the code that runs the
        // catch block) is called while the unwound frames are still on the
        // stack, and returns the address at which the target frame continues.
        // An exception that leaves the callback continues in the target frame.
        let target = *cur;
        let mut gap = Gap::new(GapKind::Resume, 0, &target.0, null_mut());
        if trace() {
            eprintln!(
                "[seh t{:x}]   consolidate: callback {}",
                teb::current_thread_id(),
                module::describe(r.info[0] as usize)
            );
        }
        cur.0.rip = call_through_gap(&mut gap, r.info[0], rec as u64, 0, 0, 0);
    }
    if trace() {
        eprintln!(
            "[seh t{:x}]   continue at {} rsp {:#x}",
            teb::current_thread_id(),
            module::describe(cur.0.rip as usize),
            cur.0.rsp()
        );
    }
    restore_context(&cur.0)
}

// ---------------------------------------------------------------------------------------------
// Back traces
// ---------------------------------------------------------------------------------------------

/// Call `f` with the program counter of each guest frame from `start`
/// outwards (return addresses, except possibly the first) until it returns
/// false or the walk reaches host code.
pub(super) unsafe fn walk_frames(start: &Context, mut f: impl FnMut(u64) -> bool) {
    walk_frames_ctx(start, |c| f(c.rip))
}

/// [`walk_frames`] with each frame's whole context: its nonvolatile registers are the
/// frame's own, as the unwinder restored them (what a caller kept in RBX, RSI, RDI, R12 to
/// R15 across the call that faulted).
pub(super) unsafe fn walk_frames_ctx(start: &Context, mut f: impl FnMut(&Context) -> bool) {
    let mut cur = AlignedContext(*start);
    drop_dead_gaps();
    for _ in 0..MAX_FRAMES {
        match locate(&cur.0) {
            Frame::Function { image_base, fe } => {
                if !f(&cur.0) {
                    return;
                }
                let sp = cur.0.rsp();
                let (mut data, mut frame) = (0u64, 0u64);
                virtual_unwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    cur.0.rip as usize,
                    fe,
                    &mut cur.0,
                    &mut data,
                    &mut frame,
                    null_mut(),
                );
                if !stack_moved_up(sp, &cur.0) {
                    return;
                }
            }
            Frame::Leaf => {
                if !f(&cur.0) {
                    return;
                }
                pop_return_address(&mut cur.0);
            }
            Frame::Gap(g) => match (*g).kind {
                GapKind::Search | GapKind::Resume => cur.0 = *(*g).resume,
                GapKind::Unwind => cur.0 = *(*(*g).disp).context_record,
            },
            Frame::Host => return,
        }
    }
}

guest_fn! {
    /// Body of `RtlCaptureStackBackTrace(FramesToSkip, FramesToCapture, BackTrace, BackTraceHash)`.
    /// Frame 0 is the return address into the function that called it. Only guest frames
    /// are reported; the trace ends where the guest was entered from host code.
    fn backtrace_entry(ctx: *mut Context) -> u64 {
        let c = unsafe { &*ctx };
        let (skip, want) = (c.gpr[RCX] as u32, (c.gpr[RDX] as u32).min(u16::MAX as u32));
        let (out, hash_out) = (c.gpr[R8] as *mut u64, c.gpr[R9] as *mut u32);
        let (mut index, mut count, mut hash) = (0u32, 0u32, 0u32);
        if want != 0 && !out.is_null() {
            unsafe {
                walk_frames(c, |pc| {
                    if index >= skip {
                        out.add(count as usize).write_unaligned(pc);
                        hash = hash.wrapping_add(pc as u32);
                        count += 1;
                    }
                    index += 1;
                    count < want
                });
            }
        }
        if !hash_out.is_null() {
            unsafe { hash_out.write_unaligned(hash) };
        }
        count as u64
    }
}

// ---------------------------------------------------------------------------------------------
// Hardware faults
// ---------------------------------------------------------------------------------------------

/// The Windows exception code for a fault signal, 0 when there is none.
pub fn signal_code(sig: libc::c_int, si_code: libc::c_int) -> u32 {
    match sig {
        libc::SIGSEGV | libc::SIGBUS => EXCEPTION_ACCESS_VIOLATION,
        libc::SIGILL => EXCEPTION_ILLEGAL_INSTRUCTION,
        libc::SIGTRAP => EXCEPTION_BREAKPOINT,
        // <sys/signal.h>: FPE_FLTDIV 1, FLTOVF 2, FLTUND 3, FLTRES 4, FLTINV 5, FLTSUB 6, INTDIV 7, INTOVF 8.
        libc::SIGFPE => match si_code {
            1 => EXCEPTION_FLT_DIVIDE_BY_ZERO,
            2 => EXCEPTION_FLT_OVERFLOW,
            3 => EXCEPTION_FLT_UNDERFLOW,
            4 => EXCEPTION_FLT_INEXACT_RESULT,
            5 | 6 => EXCEPTION_FLT_INVALID_OPERATION,
            8 => EXCEPTION_INT_OVERFLOW,
            _ => EXCEPTION_INT_DIVIDE_BY_ZERO,
        },
        _ => 0,
    }
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(
        task: u32,
        address: u64,
        size: u64,
        data: u64,
        out_size: *mut u64,
    ) -> i32;
}

/// True when the instruction at `rip` writes to its memory operand. Covers
/// the store forms compilers emit (moves, read-modify-write arithmetic, SSE
/// and VEX stores, string stores, pushes and calls); anything else counts as a read.
#[cfg(target_arch = "x86_64")]
unsafe fn instruction_stores(
    rip: u64,
    fault_addr: u64,
    ss: &libc::__darwin_x86_thread_state64,
) -> bool {
    let mut p = rip as *const u8;
    let mut rep_f3 = false;
    for _ in 0..14 {
        match *p {
            0xF3 => rep_f3 = true,
            0x66 | 0x67 | 0xF2 | 0xF0 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {}
            0x40..=0x4F => {}
            _ => break,
        }
        p = p.add(1);
    }
    let near = |a: u64| fault_addr.wrapping_sub(a.wrapping_sub(64)) < 128;
    let reg = |modrm: u8| (modrm >> 3) & 7;
    // 0F 7E is a store (movd/movq r/m, xmm) except with F3, where it loads.
    let sse_store = |op: u8, f3: bool| {
        matches!(op, 0x11 | 0x13 | 0x17 | 0x29 | 0x2B | 0x7F | 0xD6 | 0xE7) || (op == 0x7E && !f3)
    };
    match *p {
        0x88 | 0x89 | 0xC6 | 0xC7 | 0xA2 | 0xA3 | 0xAA | 0xAB | 0x86 | 0x87 => true,
        0xA4 | 0xA5 => near(ss.__rdi),
        0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29
        | 0x30 | 0x31 => true,
        0x80 | 0x81 | 0x83 => reg(*p.add(1)) != 7,
        0xC0 | 0xC1 | 0xD0..=0xD3 | 0x8F => true,
        0xF6 | 0xF7 => matches!(reg(*p.add(1)), 2 | 3),
        0xFE => reg(*p.add(1)) < 2,
        0xFF => match reg(*p.add(1)) {
            0 | 1 => true,
            2 | 6 => near(ss.__rsp),
            _ => false,
        },
        0x50..=0x57 | 0x68 | 0x6A | 0xE8 => near(ss.__rsp),
        0x0F => {
            let op = *p.add(1);
            sse_store(op, rep_f3)
                || matches!(
                    op,
                    0x90..=0x9F | 0xAB | 0xB0 | 0xB1 | 0xB3 | 0xBB | 0xC0 | 0xC1 | 0xC3
                )
        }
        // VEX: only opcode map 1 (the 0F map) has the plain stores.
        0xC5 => sse_store(*p.add(2), *p.add(1) & 3 == 2),
        0xC4 => *p.add(1) & 0x1F == 1 && sse_store(*p.add(3), *p.add(2) & 3 == 2),
        _ => false,
    }
}

/// ExceptionInformation[0] of an access violation: 0 read, 1 write, 8 execute.
/// Used when the caller cannot say; see `dispatch_fault_with_access`.
#[cfg(target_arch = "x86_64")]
unsafe fn infer_access(fault_addr: u64, ss: &libc::__darwin_x86_thread_state64) -> u64 {
    if fault_addr == ss.__rip {
        return 8;
    }
    // A fault on a readable page can only have been a write.
    let (mut byte, mut got) = (0u8, 0u64);
    if mach_vm_read_overwrite(
        mach_task_self_,
        fault_addr,
        1,
        &raw mut byte as u64,
        &mut got,
    ) == 0
    {
        return 1;
    }
    instruction_stores(ss.__rip, fault_addr, ss) as u64
}

/// The FXSAVE image inside `__darwin_x86_float_state64` (after two reserved ints).
const FLOAT_STATE_FXSAVE: usize = 8;
/// x87 header, eight x87 registers and sixteen XMM registers.
const FXSAVE_USED: usize = 32 + 8 * 16 + 16 * 16;
/// EFLAGS bits a handler may change: the status flags, the direction flag and the trap flag.
const EFLAGS_WRITABLE: u64 = 0x0DD5;

#[cfg(target_arch = "x86_64")]
unsafe fn context_from_thread_state(
    ctx: &mut Context,
    ss: &libc::__darwin_x86_thread_state64,
    fs: &libc::__darwin_x86_float_state64,
) {
    // Segment registers the signal frame does not carry are the thread's current ones.
    context::capture_segments(ctx);
    ctx.context_flags = CONTEXT_CAPTURED;
    ctx.gpr = [
        ss.__rax, ss.__rcx, ss.__rdx, ss.__rbx, ss.__rsp, ss.__rbp, ss.__rsi, ss.__rdi, ss.__r8,
        ss.__r9, ss.__r10, ss.__r11, ss.__r12, ss.__r13, ss.__r14, ss.__r15,
    ];
    ctx.rip = ss.__rip;
    ctx.eflags = ss.__rflags as u32;
    ctx.seg_cs = ss.__cs as u16;
    ctx.seg_fs = ss.__fs as u16;
    ctx.seg_gs = ss.__gs as u16;
    let fx = (fs as *const libc::__darwin_x86_float_state64 as *const u8).add(FLOAT_STATE_FXSAVE);
    std::ptr::copy_nonoverlapping(fx, &raw mut ctx.flt_save as *mut u8, FXSAVE_USED);
    ctx.mx_csr = ctx.flt_save.mx_csr;
}

#[cfg(target_arch = "x86_64")]
unsafe fn thread_state_from_context(
    ctx: &Context,
    ss: &mut libc::__darwin_x86_thread_state64,
    fs: &mut libc::__darwin_x86_float_state64,
) {
    let g = &ctx.gpr;
    (
        ss.__rax, ss.__rcx, ss.__rdx, ss.__rbx, ss.__rsp, ss.__rbp, ss.__rsi, ss.__rdi,
    ) = (g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
    (
        ss.__r8, ss.__r9, ss.__r10, ss.__r11, ss.__r12, ss.__r13, ss.__r14, ss.__r15,
    ) = (g[8], g[9], g[10], g[11], g[12], g[13], g[14], g[15]);
    ss.__rip = ctx.rip;
    ss.__rflags = (ss.__rflags & !EFLAGS_WRITABLE) | (ctx.eflags as u64 & EFLAGS_WRITABLE);
    let mask = if fs.__fpu_mxcsrmask != 0 {
        fs.__fpu_mxcsrmask
    } else {
        0xFFBF
    };
    fs.__fpu_mxcsr = ctx.mx_csr & mask;
    let fx = (fs as *mut libc::__darwin_x86_float_state64 as *mut u8).add(FLOAT_STATE_FXSAVE);
    std::ptr::copy_nonoverlapping(
        &raw const ctx.flt_save.xmm as *const u8,
        fx.add(32 + 8 * 16),
        16 * 16,
    );
}

/// Turn a fault signal taken in guest code into a Windows exception and
/// dispatch it. `code` is the exception code (`signal_code`), 0 meaning "not a
/// guest-visible fault". Returns true when a handler asked for execution to
/// continue: `ss`/`fs` then hold the state to resume with and the signal
/// handler should simply return. Returns false when the fault is not the
/// guest's (not in a guest image) or nobody handled it; the caller reports it.
/// Does not return at all when a guest handler catches the exception: control
/// then leaves the signal handler through the unwind.
///
/// This runs inside the signal handler, on the faulting thread's own stack
/// below the faulting frame, which is where Windows runs its dispatcher too.
/// What that implies:
///
/// * It must not be entered on an alternate signal stack. Handlers are called
///   on the current stack and a catch abandons the signal frame with a plain
///   jump, which leaves the kernel's on-alternate-stack state set; the gap
///   bookkeeping also assumes one stack. A fault taken on another stack is refused.
/// * The fault signals are unblocked before any handler runs, so a fault inside
///   a handler is delivered and dispatched as a nested exception.
/// * Faults are only dispatched when the faulting instruction is guest code,
///   so the thread is known not to be inside a host lock or the allocator.
/// * Stack overflow cannot be dispatched (there is no stack left to do it on).
///
/// # Safety
/// Must be called from the signal handler of the faulting thread, with `ss` and
/// `fs` referring to the machine state in that signal's context.
#[cfg(target_arch = "x86_64")]
pub unsafe fn dispatch_fault(
    code: u32,
    fault_addr: usize,
    ss: &mut libc::__darwin_x86_thread_state64,
    fs: &mut libc::__darwin_x86_float_state64,
) -> bool {
    dispatch_fault_with_access(code, fault_addr, None, ss, fs)
}

/// `dispatch_fault` with the access type of an access violation supplied by
/// the caller: `Some(true)` for a write. The page-fault error code in the
/// signal context (`__es.__err`, bit 1) carries it; without it the type is
/// inferred from the page protection and the faulting instruction.
///
/// # Safety
/// As for `dispatch_fault`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn dispatch_fault_with_access(
    code: u32,
    fault_addr: usize,
    write: Option<bool>,
    ss: &mut libc::__darwin_x86_thread_state64,
    fs: &mut libc::__darwin_x86_float_state64,
) -> bool {
    if code == 0 {
        return false;
    }
    // After a breakpoint trap Rip is past the int3; Windows reports the int3 itself.
    let pc = if code == EXCEPTION_BREAKPOINT {
        ss.__rip.wrapping_sub(1)
    } else {
        ss.__rip
    };
    if lookup::image_for(pc as usize).is_none() {
        return false;
    }
    let here = &raw const pc as u64;
    if here >= ss.__rsp || ss.__rsp - here > 1 << 20 {
        eprintln!(
            "[xhost] guest fault {code:#010x} not dispatched: the signal handler is not running on the faulting stack"
        );
        return false;
    }
    let mut set: libc::sigset_t = std::mem::zeroed();
    libc::sigemptyset(&mut set);
    for s in [
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGTRAP,
        libc::SIGFPE,
    ] {
        libc::sigaddset(&mut set, s);
    }
    libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, null_mut());

    let mut ctx = AlignedContext::zeroed();
    context_from_thread_state(&mut ctx.0, ss, fs);
    ctx.0.rip = pc;
    let mut rec = ExceptionRecord::new(code, 0, pc);
    match code {
        EXCEPTION_ACCESS_VIOLATION => {
            rec.nparams = 2;
            rec.info[0] = match write {
                _ if fault_addr as u64 == pc => 8,
                Some(w) => w as u64,
                None => infer_access(fault_addr as u64, ss),
            };
            rec.info[1] = fault_addr as u64;
        }
        EXCEPTION_BREAKPOINT => rec.nparams = 1,
        _ => {}
    }
    let resume = match dispatch_exception(&raw mut rec, &raw mut ctx.0) {
        Outcome::Continue => true,
        Outcome::Unhandled { stopped_at } => unhandled(&raw mut rec, &raw mut ctx.0, stopped_at),
    };
    if resume {
        thread_state_from_context(&ctx.0, ss, fs);
    }
    resume
}

/// The whole signal-handler hook in one call: maps the signal to an exception
/// code, takes the access type of a page fault from the context's error code
/// (bit 1 = write; verified to be reported under Rosetta), and dispatches.
/// Same contract as `dispatch_fault`.
///
/// # Safety
/// `info` and `uc` must be the arguments the signal handler was called with.
#[cfg(target_arch = "x86_64")]
pub unsafe fn dispatch_signal(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uc: *mut libc::ucontext_t,
) -> bool {
    let mc = (*uc).uc_mcontext;
    let write = matches!(sig, libc::SIGSEGV | libc::SIGBUS).then(|| (*mc).__es.__err & 2 != 0);
    dispatch_fault_with_access(
        signal_code(sig, (*info).si_code),
        (*info).si_addr as usize,
        write,
        &mut (*mc).__ss,
        &mut (*mc).__fs,
    )
}

/// Where the guest's code is translated a hardware fault arrives with the translator's host
/// context. When the faulting pc is translated code of a guest image, the guest state at the
/// faulting instruction is rebuilt (`fexbridge` `fault_state`: rip from the block's table, the
/// registers FEXCore keeps in host registers, the flags), kept as the thread's pending fault,
/// and the signal returns into the translator at a service (`context::FaultEntry`) that
/// dispatches it outside the signal handler. True when the thread was so redirected.
///
/// Only access violations (SIGSEGV, SIGBUS) are carried; the access is a write when the
/// syndrome says so (a data abort with WnR), an execution when the address is the rip.
///
/// # Safety
/// `info` and `uc` must be the arguments the signal handler was called with.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn dispatch_signal(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uc: *mut libc::ucontext_t,
) -> bool {
    if !matches!(sig, libc::SIGSEGV | libc::SIGBUS) {
        return false;
    }
    let Some(ex) = crate::guest::exceptions() else {
        return false;
    };
    let mc = (*uc).uc_mcontext;
    let ss = &mut (*mc).__ss;
    let mut x = [0u64; 31];
    x[..29].copy_from_slice(&ss.__x);
    (x[29], x[30]) = (ss.__fp, ss.__lr);
    let v = (*mc).__ns.__v.as_ptr().cast::<[u8; 16]>();
    let Some(state) = (ex.fault_state)(ss.__pc, &x, u64::from(ss.__cpsr), v) else {
        return false;
    };
    let pc = state.rip;
    if lookup::image_for(pc as usize).is_none() {
        return false;
    }
    let fault_addr = (*info).si_addr as u64;
    let esr = u64::from((*mc).__es.__esr);
    // (ESR_EL1: exception class 0x24/0x25 is a data abort, bit 6 its WnR.)
    let data_abort = matches!(esr >> 26, 0x24 | 0x25);
    let mut ctx = AlignedContext::zeroed();
    context::context_from_state(&mut ctx.0, &state);
    let mut rec = ExceptionRecord::new(EXCEPTION_ACCESS_VIOLATION, 0, pc);
    rec.nparams = 2;
    rec.info[0] = if fault_addr == pc {
        8
    } else {
        u64::from(data_abort && esr & (1 << 6) != 0)
    };
    rec.info[1] = fault_addr;
    if trace() {
        eprintln!(
            "[seh t{:x}] fault at {} address {fault_addr:#x} access {}",
            teb::current_thread_id(),
            module::describe(pc as usize),
            rec.info[0]
        );
    }
    let (mut new_pc, mut sp) = (ss.__pc, ss.__sp);
    context::arm_fault(&ctx.0, &rec);
    if !(ex.fault_redirect)(context::fault_entry_rip(), &mut new_pc, &mut sp, &mut x) {
        eprintln!(
            "[xhost] guest fault at {} not dispatched: the translator's block could not be left",
            module::describe(pc as usize)
        );
        return false;
    }
    ss.__pc = new_pc;
    ss.__sp = sp;
    ss.__x.copy_from_slice(&x[..29]);
    true
}

/// A fault the guest's translated code raises itself, with no hardware fault (the
/// translator's block for an `int3`, an invalid instruction or a division by zero jumps to
/// its synchronous-fault handler with the guest state whole: `fexbridge` `Fault::Raises`).
/// `state` is the guest's at that point, `trap` the x86 trap number. When the instruction is
/// a guest image's the fault is kept as the thread's pending one, as a hardware fault is, and
/// the answer is the guest address the thread must go on at: `FaultEntry`, which raises it
/// as Windows does (EXCEPTION_BREAKPOINT at the `int3` itself, vectored handlers, the frames'
/// handlers, the top-level filter; unhandled, the report with the guest's frames and the
/// end of the process). `None`: not carried (the caller reports and ends the process).
///
/// The title's failed assertions are `int3`s: the first few are reported in full here,
/// before any handler runs ([`trap_report`]), whatever the handlers then decide.
#[cfg(not(target_arch = "x86_64"))]
pub fn synchronous_fault(state: &crate::guest::State, trap: i32) -> Option<u64> {
    let (code, pc) = match trap {
        // (After an int3 the translator's rip is past it; Windows reports the int3 itself.)
        3 => (EXCEPTION_BREAKPOINT, state.rip.wrapping_sub(1)),
        6 => (EXCEPTION_ILLEGAL_INSTRUCTION, state.rip),
        0 => (EXCEPTION_INT_DIVIDE_BY_ZERO, state.rip),
        _ => return None,
    };
    lookup::image_for(pc as usize)?;
    crate::guest::exceptions()?;
    let mut ctx = AlignedContext::zeroed();
    context::context_from_state(&mut ctx.0, state);
    ctx.0.rip = pc;
    let mut rec = ExceptionRecord::new(code, 0, pc);
    if code == EXCEPTION_BREAKPOINT {
        rec.nparams = 1;
    }
    static REPORTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = REPORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < TRAP_REPORTS {
        // SAFETY: the guest's own state on its own thread; its stack is mapped.
        unsafe { trap_report(&rec, &ctx.0) };
    } else if n == TRAP_REPORTS {
        eprintln!(
            "[xhost] guest trap reports: {TRAP_REPORTS} written, further traps are raised without one"
        );
    }
    context::arm_fault(&ctx.0, &rec);
    Some(context::fault_entry_rip())
}

/// How many traps of the guest's own are reported in full (a title whose handlers continue
/// past its assertions could raise them every frame).
const TRAP_REPORTS: u32 = 4;

/// The general registers in a context's order.
pub const REGISTER_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// The guest's registers of `ctx` on two lines.
fn register_lines(ctx: &Context) -> String {
    let mut out = String::new();
    for (i, name) in REGISTER_NAMES.iter().enumerate() {
        use std::fmt::Write as _;
        if i % 8 == 0 {
            out.push_str(if i == 0 { "[xhost]  " } else { "\n[xhost]  " });
        }
        let _ = write!(out, " {name}={:x}", ctx.gpr[i]);
    }
    out
}

/// For a report of the title's fault: what the host did to the memory the guest's registers
/// point at (the memory service's last operations over each target, the structure-builder
/// ranges sharing a 64 KiB page with it, the GPU backend's writes and writable ranges near
/// it), and the bytes there (`dbg::dump_register_memory`: 0x60 bytes at each register, zero
/// runs, the 64 KiB blocks beside the run's pictures).
#[cfg(not(target_arch = "x86_64"))]
fn host_memory_report(ctx: &Context, extra: &[(String, u64)]) {
    // What the host did to the memory the registers point at (the faulting frame's, then
    // the pointers its callers kept).
    let regs: Vec<(&str, u64)> = REGISTER_NAMES
        .iter()
        .copied()
        .zip(ctx.gpr.iter().copied())
        .filter(|r| r.0 != "rsp")
        .chain(extra.iter().map(|e| (e.0.as_str(), e.1)))
        .collect();
    for &(name, r) in &regs {
        if r < 0x1_0000 || module::find_by_addr(r as usize).is_some() {
            continue;
        }
        let mut ops = [(0u64, 0usize, 0usize, 0u32); 4];
        let n = crate::services::memory::vm::ops_covering(r as usize, &mut ops);
        if n == 0 {
            continue;
        }
        eprintln!(
            "[xhost]   {name}={r:#x}: {}",
            crate::services::memory::census::region_line(r as usize)
        );
        for &(kind, at, len, ms) in &ops[..n] {
            eprintln!(
                "[xhost]     memory service: {} {at:#x}+{len:#x} (arg {:#x}) at {ms} ms",
                crate::services::memory::vm::op_name(kind),
                kind >> 8
            );
        }
    }
    if let Some(note) = crate::dbg::BUILDER_NOTE.get() {
        note(&ctx.gpr);
    }
    // The pointers into physical pages that the frames above still hold on the stack (the
    // 4 KiB from the stack pointer up): the damaged object is often in none of the registers.
    let known: Vec<u64> = regs.iter().map(|r| r.1).collect();
    let slots: Vec<(String, u64)> = crate::dbg::read_mem(ctx.rsp() as usize & !7, 0x1000)
        .map(|bytes| {
            let words: Vec<u64> = bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            crate::dbg::stack_pointers(
                &words,
                &known,
                |v| crate::services::memory::vm::is_physical(v as usize),
                16,
            )
        })
        .unwrap_or_default()
        .into_iter()
        .map(|(at, v)| (format!("sp+{at:#x}"), v))
        .collect();
    if !slots.is_empty() {
        eprintln!(
            "[xhost]   {} more pointers into physical pages in the 4 KiB of stack above rsp: asked about too",
            slots.len()
        );
    }
    let regs: Vec<(&str, u64)> = regs
        .iter()
        .copied()
        .chain(slots.iter().map(|e| (e.0.as_str(), e.1)))
        .collect();
    crate::dbg::dump_register_memory(&regs);
}

/// The report of a trap of the guest's own (a failed assertion of the title's most often):
/// where, the code before and after, the guest's registers, its frames by the unwinder and
/// its return addresses by a scan of the stack (which names the callers), what the registers
/// point at, and what the host did to that memory: the memory service's last operations over
/// each register's target, the GPU backend's writes and writable ranges near them, and the
/// structure-builder ranges that share a 64 KiB page with them. One run that happens to stop
/// on an assertion then says whose data failed the check and whether the host wrote it.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn trap_report(rec: &ExceptionRecord, ctx: &Context) {
    let pc = rec.address as usize;
    eprintln!(
        "\n[xhost] GUEST TRAP {:#010x} ({}) on thread {:x} at {} (rsp {:#x}; frame {}; {} ms): raised as a guest exception",
        rec.code,
        code_name(rec.code),
        teb::current_thread_id(),
        module::describe(pc),
        ctx.rsp(),
        crate::dbg::FRAME_HOOK.get().map_or(0, |f| f()),
        crate::services::memory::vm::now_ms(),
    );
    if let Some(b) = crate::dbg::read_mem(pc.saturating_sub(32), 56) {
        let hex = |r: &[u8]| {
            r.iter()
                .map(|b| format!("{b:02x}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!(
            "[xhost]   code before it: {} | at it: {}",
            hex(&b[..32]),
            hex(&b[32..])
        );
    }
    eprintln!("{}", register_lines(ctx));
    eprintln!("{}", crash::repairs_report(None));
    let extra = frames_report(ctx, 32);
    eprintln!("[xhost] guest backtrace (stack scan):");
    crash::stack_scan(ctx.rsp() as usize, 24);
    host_memory_report(ctx, &extra);
    use std::io::Write as _;
    let _ = std::io::stderr().flush();
}

/// The address an exception record names as `RaiseException`'s.
#[cfg(target_arch = "x86_64")]
fn raise_exception_address() -> u64 {
    context::RaiseException as *const () as u64
}
#[cfg(not(target_arch = "x86_64"))]
fn raise_exception_address() -> u64 {
    crate::guest::addr!(context::RaiseException) as u64
}
