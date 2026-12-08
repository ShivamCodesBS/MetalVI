//! The assembly half of exception handling.
//!
//! Everything here is about register state that Rust code cannot observe or
//! set from inside a normal function: the caller's registers at the moment it
//! called us, and the jump that installs a CONTEXT.
//!
//! CONTEXT offsets used below: Rax 0x78, Rcx 0x80, Rdx 0x88, Rbx 0x90, Rsp 0x98,
//! Rbp 0xA0, Rsi 0xA8, Rdi 0xB0, R8..R15 0xB8..0xF0, Rip 0xF8, ContextFlags 0x30,
//! MxCsr 0x34, segment selectors 0x38..0x42, EFlags 0x44, FltSave 0x100
//! (control word 0x100, MxCsr 0x118), Xmm0..Xmm15 0x1A0..0x290.

use core::arch::naked_asm;

use super::dispatch;
use super::{AlignedContext, Context, RSP};
use crate::cpu;

/// Store the caller's register state into the CONTEXT at `$b`, exactly as
/// `RtlCaptureContext` does. `$ret` is the operand holding the return address
/// (which becomes Rip) and `$sp` the address expression of the caller's stack
/// pointer after that return. Leaves every register as it found it.
macro_rules! capture_asm {
    ($b:literal, $ret:literal, $sp:literal) => {
        concat!(
            "mov [",
            $b,
            " + 0x78], rax\n",
            "mov [",
            $b,
            " + 0x80], rcx\n",
            "mov [",
            $b,
            " + 0x88], rdx\n",
            "mov [",
            $b,
            " + 0x90], rbx\n",
            "lea rax, ",
            $sp,
            "\n",
            "mov [",
            $b,
            " + 0x98], rax\n",
            "mov [",
            $b,
            " + 0xA0], rbp\n",
            "mov [",
            $b,
            " + 0xA8], rsi\n",
            "mov [",
            $b,
            " + 0xB0], rdi\n",
            "mov [",
            $b,
            " + 0xB8], r8\n",
            "mov [",
            $b,
            " + 0xC0], r9\n",
            "mov [",
            $b,
            " + 0xC8], r10\n",
            "mov [",
            $b,
            " + 0xD0], r11\n",
            "mov [",
            $b,
            " + 0xD8], r12\n",
            "mov [",
            $b,
            " + 0xE0], r13\n",
            "mov [",
            $b,
            " + 0xE8], r14\n",
            "mov [",
            $b,
            " + 0xF0], r15\n",
            "mov rax, ",
            $ret,
            "\n",
            "mov [",
            $b,
            " + 0xF8], rax\n",
            "pushfq\n",
            "pop rax\n",
            "mov [",
            $b,
            " + 0x44], eax\n",
            "mov word ptr [",
            $b,
            " + 0x38], cs\n",
            "mov word ptr [",
            $b,
            " + 0x3A], ds\n",
            "mov word ptr [",
            $b,
            " + 0x3C], es\n",
            "mov word ptr [",
            $b,
            " + 0x3E], fs\n",
            "mov word ptr [",
            $b,
            " + 0x40], gs\n",
            "mov word ptr [",
            $b,
            " + 0x42], ss\n",
            "mov dword ptr [",
            $b,
            " + 0x30], 0x10000F\n",
            "stmxcsr [",
            $b,
            " + 0x34]\n",
            "stmxcsr [",
            $b,
            " + 0x118]\n",
            "fnstcw [",
            $b,
            " + 0x100]\n",
            "mov word ptr [",
            $b,
            " + 0x102], 0\n",
            "movups [",
            $b,
            " + 0x1A0], xmm0\n",
            "movups [",
            $b,
            " + 0x1B0], xmm1\n",
            "movups [",
            $b,
            " + 0x1C0], xmm2\n",
            "movups [",
            $b,
            " + 0x1D0], xmm3\n",
            "movups [",
            $b,
            " + 0x1E0], xmm4\n",
            "movups [",
            $b,
            " + 0x1F0], xmm5\n",
            "movups [",
            $b,
            " + 0x200], xmm6\n",
            "movups [",
            $b,
            " + 0x210], xmm7\n",
            "movups [",
            $b,
            " + 0x220], xmm8\n",
            "movups [",
            $b,
            " + 0x230], xmm9\n",
            "movups [",
            $b,
            " + 0x240], xmm10\n",
            "movups [",
            $b,
            " + 0x250], xmm11\n",
            "movups [",
            $b,
            " + 0x260], xmm12\n",
            "movups [",
            $b,
            " + 0x270], xmm13\n",
            "movups [",
            $b,
            " + 0x280], xmm14\n",
            "movups [",
            $b,
            " + 0x290], xmm15\n",
            "mov rax, [",
            $b,
            " + 0x78]\n",
        )
    };
}

/// `VOID RtlCaptureContext(PCONTEXT ContextRecord)` — guest calling convention, rcx = record.
/// Rip is the return address, Rsp the caller's stack pointer after the return, and
/// ContextFlags is CONTEXT_FULL | CONTEXT_SEGMENTS (0x10000F), which is what Windows stores.
/// Like Windows it does not touch the home-space, debug or vector fields.
#[unsafe(naked)]
#[allow(non_snake_case, clippy::missing_safety_doc)]
pub unsafe extern "C" fn RtlCaptureContext() {
    naked_asm!(capture_asm!("rcx", "[rsp]", "[rsp + 8]"), "ret")
}

/// An entry point that captures its caller's context on its own stack and
/// hands it to `$target(ctx: *mut Context) -> u64`. The original arguments are
/// read back out of the captured record (Rcx, Rdx, R8, R9 and the caller's
/// stack). Frame: 0x30 bytes of home space and slack, then the 0x4D0-byte CONTEXT,
/// 16-byte aligned.
macro_rules! capturing_entry {
    ($(#[$m:meta])* $name:ident => $target:path) => {
        $(#[$m])*
        #[unsafe(naked)]
        #[allow(non_snake_case, clippy::missing_safety_doc)]
        pub unsafe extern "C" fn $name() {
            naked_asm!(
                "sub rsp, 0x508",
                capture_asm!("rsp + 0x30", "[rsp + 0x508]", "[rsp + 0x510]"),
                "lea rcx, [rsp + 0x30]",
                "call {target}",
                "add rsp, 0x508",
                "ret",
                target = sym $target,
            )
        }
    };
}

capturing_entry! {
    /// `VOID RaiseException(DWORD code, DWORD flags, DWORD nargs, const ULONG_PTR *args)`.
    RaiseException => dispatch::raise_exception_entry
}
capturing_entry! {
    /// `VOID RtlUnwindEx(PVOID TargetFrame, PVOID TargetIp, PEXCEPTION_RECORD, PVOID ReturnValue,
    /// PCONTEXT OriginalContext, PUNWIND_HISTORY_TABLE)`.
    RtlUnwindEx => dispatch::unwind_ex_entry
}
capturing_entry! {
    /// `VOID RtlUnwind(PVOID TargetFrame, PVOID TargetIp, PEXCEPTION_RECORD, PVOID ReturnValue)`.
    RtlUnwind => dispatch::unwind_entry
}
capturing_entry! {
    /// `USHORT RtlCaptureStackBackTrace(ULONG skip, ULONG capture, PVOID *trace, PULONG hash)`.
    RtlCaptureStackBackTrace => dispatch::backtrace_entry
}

/// Guest-ABI trampoline every language handler, filter and consolidation
/// callback is called through: `(a, b, c, d, target, gap)`. It records its
/// stack pointer at the call in `gap.sp` (first field). A virtual unwind out
/// of the callee's outermost frame arrives at exactly that stack pointer, which
/// is how a walk recognises "this host frame is exception machinery" and which
/// in-progress dispatch or unwind it belongs to.
#[unsafe(naked)]
pub unsafe extern "C" fn gap_trampoline() {
    naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "sub rsp, 0x20",
        "mov rax, [rbp + 0x30]",
        "mov r10, [rbp + 0x38]",
        "mov [r10], rsp",
        "call rax",
        "mov rsp, rbp",
        "pop rbp",
        "ret",
    )
}

/// Install a CONTEXT: rcx = record. Restores MxCsr, xmm0-15, every integer
/// register, EFlags, Rsp and jumps to Rip. The last four values are staged in
/// the 32 bytes below the target stack pointer so that nothing is read from
/// below rsp once the stack has been switched.
#[unsafe(naked)]
unsafe extern "C" fn restore_context_raw() {
    naked_asm!(
        "ldmxcsr [rcx + 0x34]",
        "movups xmm0, [rcx + 0x1A0]",
        "movups xmm1, [rcx + 0x1B0]",
        "movups xmm2, [rcx + 0x1C0]",
        "movups xmm3, [rcx + 0x1D0]",
        "movups xmm4, [rcx + 0x1E0]",
        "movups xmm5, [rcx + 0x1F0]",
        "movups xmm6, [rcx + 0x200]",
        "movups xmm7, [rcx + 0x210]",
        "movups xmm8, [rcx + 0x220]",
        "movups xmm9, [rcx + 0x230]",
        "movups xmm10, [rcx + 0x240]",
        "movups xmm11, [rcx + 0x250]",
        "movups xmm12, [rcx + 0x260]",
        "movups xmm13, [rcx + 0x270]",
        "movups xmm14, [rcx + 0x280]",
        "movups xmm15, [rcx + 0x290]",
        "mov rax, [rcx + 0x98]",
        "mov rdx, [rcx + 0xF8]",
        "mov [rax - 0x08], rdx",
        "mov edx, [rcx + 0x44]",
        "mov [rax - 0x10], rdx",
        "mov rdx, [rcx + 0x78]",
        "mov [rax - 0x18], rdx",
        "mov rdx, [rcx + 0x80]",
        "mov [rax - 0x20], rdx",
        "mov rdx, [rcx + 0x88]",
        "mov rbx, [rcx + 0x90]",
        "mov rbp, [rcx + 0xA0]",
        "mov rsi, [rcx + 0xA8]",
        "mov rdi, [rcx + 0xB0]",
        "mov r8, [rcx + 0xB8]",
        "mov r9, [rcx + 0xC0]",
        "mov r10, [rcx + 0xC8]",
        "mov r11, [rcx + 0xD0]",
        "mov r12, [rcx + 0xD8]",
        "mov r13, [rcx + 0xE0]",
        "mov r14, [rcx + 0xE8]",
        "mov r15, [rcx + 0xF0]",
        "lea rsp, [rax - 0x20]",
        "pop rcx",
        "pop rax",
        "popfq",
        "ret",
    )
}

/// Status flags and the direction flag; everything else in EFLAGS is left alone.
const EFLAGS_RESTORED: u32 = 0x0CD5;

/// Transfer control to `ctx` and never come back.
///
/// The host frames between here and the target are abandoned without running
/// destructors (this is a `longjmp`), so callers must not hold locks or own
/// heap memory across guest calls that can end here. The record is copied
/// first: the staging area below the target stack pointer may overlap the
/// original, but never this function's own frame, which is the innermost one.
pub unsafe fn restore_context(ctx: &Context) -> ! {
    let mut local = AlignedContext(*ctx);
    local.0.mx_csr &= 0xFFFF;
    local.0.eflags &= EFLAGS_RESTORED;
    dispatch::drop_gaps_below(local.0.gpr[RSP]);
    cpu::call1(
        restore_context_raw as *const () as usize,
        &raw const local as u64,
    );
    std::process::abort()
}

/// Fill in the segment selectors of the calling thread.
pub fn capture_segments(ctx: &mut Context) {
    let (cs, ds, es, fs, gs, ss): (u16, u16, u16, u16, u16, u16);
    unsafe {
        core::arch::asm!(
            "mov {0:x}, cs", "mov {1:x}, ds", "mov {2:x}, es", "mov {3:x}, fs", "mov {4:x}, gs", "mov {5:x}, ss",
            out(reg) cs, out(reg) ds, out(reg) es, out(reg) fs, out(reg) gs, out(reg) ss,
            options(nomem, nostack, preserves_flags),
        );
    }
    (
        ctx.seg_cs, ctx.seg_ds, ctx.seg_es, ctx.seg_fs, ctx.seg_gs, ctx.seg_ss,
    ) = (cs, ds, es, fs, gs, ss);
}

/// Capture the register state of the host caller (Rip/Rsp are host values).
/// Only useful as a scratch record; host frames are never unwound.
#[cfg(test)]
pub unsafe fn capture_here(ctx: &mut Context) {
    cpu::call1(
        RtlCaptureContext as *const () as usize,
        ctx as *mut Context as u64,
    );
}
