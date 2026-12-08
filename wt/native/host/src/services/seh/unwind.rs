//! `RtlVirtualUnwind`: undo one guest frame using its UNWIND_INFO.
//!
//! Layout of UNWIND_INFO (versions 1 and 2):
//!   byte 0   version (bits 0-2), flags (bits 3-7)
//!   byte 1   size of prologue
//!   byte 2   count of unwind code slots
//!   byte 3   frame register (bits 0-3), frame offset / 16 (bits 4-7)
//!   then     `count` 2-byte slots {offset in prologue, op (bits 0-3) | info (bits 4-7)}
//!   then, after padding to an even slot count, either
//!            the handler RVA followed by language-specific data (EHANDLER / UHANDLER), or
//!            a RUNTIME_FUNCTION this one is chained to (CHAININFO).

use std::sync::atomic::{AtomicBool, Ordering};

use super::lookup;
use super::{Context, ContextPointers, RSP, RuntimeFunction};

pub const UNW_FLAG_NHANDLER: u32 = 0;
pub const UNW_FLAG_EHANDLER: u32 = 1;
pub const UNW_FLAG_UHANDLER: u32 = 2;
pub const UNW_FLAG_CHAININFO: u32 = 4;

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_NONVOL_FAR: u8 = 5;
/// Version 2 only. In version 1 the value was UWOP_SAVE_XMM, which no toolchain emits.
const UWOP_EPILOG: u8 = 6;
/// Version 2: reserved. Version 1: UWOP_SAVE_XMM_FAR, equally unused.
const UWOP_SPARE_CODE: u8 = 7;
const UWOP_SAVE_XMM128: u8 = 8;
const UWOP_SAVE_XMM128_FAR: u8 = 9;
const UWOP_PUSH_MACHFRAME: u8 = 10;

/// Chained unwind info deeper than this is treated as corrupt.
const MAX_CHAIN: usize = 32;

#[derive(Clone, Copy)]
struct UnwindInfo(*const u8);

#[derive(Clone, Copy)]
struct Code {
    offset: u8,
    op: u8,
    info: u8,
}

impl UnwindInfo {
    unsafe fn version(self) -> u8 {
        *self.0 & 7
    }
    unsafe fn flags(self) -> u32 {
        (*self.0 >> 3) as u32
    }
    unsafe fn prolog_size(self) -> u32 {
        *self.0.add(1) as u32
    }
    unsafe fn count(self) -> usize {
        *self.0.add(2) as usize
    }
    unsafe fn frame_register(self) -> usize {
        (*self.0.add(3) & 0xF) as usize
    }
    unsafe fn frame_offset(self) -> u64 {
        (*self.0.add(3) >> 4) as u64 * 16
    }
    unsafe fn code(self, i: usize) -> Code {
        let p = self.0.add(4 + i * 2);
        Code {
            offset: *p,
            op: *p.add(1) & 0xF,
            info: *p.add(1) >> 4,
        }
    }
    unsafe fn slot_u16(self, i: usize) -> u64 {
        (self.0.add(4 + i * 2) as *const u16).read_unaligned() as u64
    }
    unsafe fn slot_u32(self, i: usize) -> u64 {
        (self.0.add(4 + i * 2) as *const u32).read_unaligned() as u64
    }
    /// What follows the (even-padded) code array: handler RVA or chained entry.
    unsafe fn tail(self) -> *const u8 {
        self.0.add(4 + ((self.count() + 1) & !1) * 2)
    }
    /// Number of slots the code at `i` occupies.
    unsafe fn slots(self, i: usize) -> usize {
        let c = self.code(i);
        match c.op {
            UWOP_ALLOC_LARGE => {
                if c.info == 0 {
                    2
                } else {
                    3
                }
            }
            UWOP_SAVE_NONVOL | UWOP_SAVE_XMM128 => 2,
            UWOP_SAVE_NONVOL_FAR | UWOP_SAVE_XMM128_FAR => 3,
            UWOP_EPILOG => {
                if self.version() >= 2 {
                    1
                } else {
                    2
                }
            }
            UWOP_SPARE_CODE => {
                if self.version() >= 2 {
                    2
                } else {
                    3
                }
            }
            _ => 1,
        }
    }
}

unsafe fn rd64(addr: u64) -> u64 {
    (addr as *const u64).read_unaligned()
}

unsafe fn restore_integer(ctx: &mut Context, ptrs: *mut ContextPointers, reg: usize, addr: u64) {
    ctx.gpr[reg] = rd64(addr);
    if !ptrs.is_null() {
        (*ptrs).integer[reg] = addr as *mut u64;
    }
}

unsafe fn restore_xmm(ctx: &mut Context, ptrs: *mut ContextPointers, reg: usize, addr: u64) {
    ctx.flt_save.xmm[reg] = (addr as *const [u64; 2]).read_unaligned();
    if !ptrs.is_null() {
        (*ptrs).floating[reg] = addr as *mut [u64; 2];
    }
}

/// Follow CHAININFO links to the entry that describes the start of the function.
unsafe fn primary_entry(
    image_base: usize,
    mut fe: *const RuntimeFunction,
) -> *const RuntimeFunction {
    for _ in 0..MAX_CHAIN {
        let info = UnwindInfo((image_base + fe.read_unaligned().unwind as usize) as *const u8);
        if info.flags() & UNW_FLAG_CHAININFO == 0 {
            break;
        }
        fe = info.tail() as *const RuntimeFunction;
    }
    fe
}

/// The frame base of the function at `prolog_offset`: the value its handler is
/// given as establisher frame and the base of UWOP_SAVE_* offsets.
unsafe fn establisher_frame(info: UnwindInfo, prolog_offset: u32, ctx: &Context) -> u64 {
    let reg = info.frame_register();
    if reg == 0 {
        return ctx.gpr[RSP];
    }
    let via_frame_register = ctx.gpr[reg].wrapping_sub(info.frame_offset());
    if prolog_offset >= info.prolog_size() || info.flags() & UNW_FLAG_CHAININFO != 0 {
        return via_frame_register;
    }
    // Inside the prologue: the frame register only counts once it has been set.
    let count = info.count();
    let mut i = 0;
    while i < count {
        let c = info.code(i);
        if c.op == UWOP_SET_FPREG {
            return if prolog_offset >= c.offset as u32 {
                via_frame_register
            } else {
                ctx.gpr[RSP]
            };
        }
        i += info.slots(i);
    }
    ctx.gpr[RSP]
}

/// Version 2 lists its epilogues explicitly with UWOP_EPILOG slots at the
/// front of the code array: the first gives the epilogue size (and, with info
/// bit 0, says one sits at the very end of the function); each further slot
/// is the distance of an epilogue's start from the end of the function
/// (12 bits; zero is padding). Returns None when the info has no such slots.
unsafe fn in_listed_epilogue(info: UnwindInfo, func: &RuntimeFunction, rva: u32) -> Option<bool> {
    let count = info.count();
    if info.version() < 2 || count == 0 || info.code(0).op != UWOP_EPILOG {
        return None;
    }
    let first = info.code(0);
    let size = first.offset as u32;
    let inside = |start: u32| rva >= start && rva - start < size;
    if first.info & 1 != 0 && inside(func.end.wrapping_sub(size)) {
        return Some(true);
    }
    let mut i = 1;
    while i < count {
        let c = info.code(i);
        if c.op != UWOP_EPILOG {
            break;
        }
        let distance = c.offset as u32 | ((c.info as u32) << 8);
        if distance != 0 && inside(func.end.wrapping_sub(distance)) {
            return Some(true);
        }
        i += 1;
    }
    Some(false)
}

/// Length of the stack-deallocation instruction an epilogue may start with:
/// `add rsp, imm8`, `add rsp, imm32`, or `lea rsp, disp[frame register]`.
unsafe fn epilogue_dealloc_len(p: *const u8, frame_register: usize) -> usize {
    let b = |i: usize| *p.add(i);
    if b(0) == 0x48 && b(1) == 0x83 && b(2) == 0xC4 {
        return 4;
    }
    if b(0) == 0x48 && b(1) == 0x81 && b(2) == 0xC4 {
        return 7;
    }
    if b(0) & 0xFE == 0x48 && b(1) == 0x8D {
        let reg = (((b(0) & 1) << 3) | (b(2) & 7)) as usize;
        if reg != 0 && reg == frame_register {
            if b(2) & 0xF8 == 0x60 {
                return 4;
            }
            if b(2) & 0xF8 == 0xA0 {
                return 7;
            }
        }
    }
    0
}

/// Length of a `pop reg` at `p` (0 if it is not one) and the register popped.
unsafe fn pop_at(p: *const u8) -> (usize, usize) {
    let b0 = *p;
    if b0 & 0xF8 == 0x58 {
        return (1, (b0 & 7) as usize);
    }
    if b0 & 0xF0 == 0x40 && *p.add(1) & 0xF8 == 0x58 {
        return (2, (((b0 & 1) << 3) | (*p.add(1) & 7)) as usize);
    }
    (0, 0)
}

/// The instruction scan Windows uses for version 1 unwind info: control is in
/// an epilogue when the code at `pc` is an optional stack deallocation, any
/// number of register pops, and then a return or a jump out of the function.
unsafe fn scan_epilogue(
    image_base: usize,
    pc: usize,
    fe: *const RuntimeFunction,
    info: UnwindInfo,
) -> bool {
    let func = fe.read_unaligned();
    let mut p = pc as *const u8;
    p = p.add(epilogue_dealloc_len(p, info.frame_register()));
    loop {
        let (len, _) = pop_at(p);
        if len == 0 {
            break;
        }
        p = p.add(len);
    }
    let b = |i: usize| *p.add(i);
    // ret, ret imm16, rep ret
    if b(0) == 0xC3 || b(0) == 0xC2 || (b(0) == 0xF3 && b(1) == 0xC3) {
        return true;
    }
    // jmp rel8 / jmp rel32: a tail call when the target is outside this function,
    // or is its own first instruction.
    if b(0) == 0xEB || b(0) == 0xE9 {
        let next = p as usize - image_base;
        let target = if b(0) == 0xEB {
            (next + 2).wrapping_add(b(1) as i8 as isize as usize)
        } else {
            (next + 5).wrapping_add((p.add(1) as *const i32).read_unaligned() as isize as usize)
        } as u32;
        if target < func.begin || target >= func.end {
            // Possibly another fragment of the same function (chained info).
            let other = match lookup::function_entry(image_base + target as usize) {
                Some((base, entry)) if base == image_base && !entry.is_null() => entry,
                _ => return true,
            };
            let mine = primary_entry(image_base, fe);
            let theirs = primary_entry(image_base, other);
            return mine != theirs || target == theirs.read_unaligned().begin;
        }
        return target == func.begin && info.flags() & UNW_FLAG_CHAININFO == 0;
    }
    // jmp qword ptr [rip + disp32]
    if b(0) == 0xFF && b(1) == 0x25 {
        return true;
    }
    // rex.w jmp r/m64
    if b(0) & 0xF8 == 0x48 && b(1) == 0xFF && b(2) & 0x38 == 0x20 {
        return true;
    }
    false
}

/// Execute the rest of an epilogue: deallocation, pops, then the return (a
/// tail jump is treated as a return to this function's caller).
unsafe fn run_epilogue(pc: usize, info: UnwindInfo, ctx: &mut Context, ptrs: *mut ContextPointers) {
    let mut p = pc as *const u8;
    let frame_register = info.frame_register();
    match epilogue_dealloc_len(p, frame_register) {
        4 if *p.add(1) == 0x83 => {
            ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(*p.add(3) as i8 as i64 as u64)
        }
        7 if *p.add(1) == 0x81 => {
            ctx.gpr[RSP] =
                ctx.gpr[RSP].wrapping_add((p.add(3) as *const i32).read_unaligned() as i64 as u64)
        }
        4 => ctx.gpr[RSP] = ctx.gpr[frame_register].wrapping_add(*p.add(3) as i8 as i64 as u64),
        7 => {
            ctx.gpr[RSP] = ctx.gpr[frame_register]
                .wrapping_add((p.add(3) as *const i32).read_unaligned() as i64 as u64)
        }
        _ => {}
    }
    p = p.add(epilogue_dealloc_len(p, frame_register));
    loop {
        let (len, reg) = pop_at(p);
        if len == 0 {
            break;
        }
        let sp = ctx.gpr[RSP];
        restore_integer(ctx, ptrs, reg, sp);
        ctx.gpr[RSP] = sp.wrapping_add(8);
        p = p.add(len);
    }
    ctx.rip = rd64(ctx.gpr[RSP]);
    ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(8);
}

/// Undo the prologue (as far as it had run) of `fe` and of everything it is
/// chained to, then pop the return address. Returns the primary entry.
unsafe fn unwind_prologue(
    image_base: usize,
    control_pc: usize,
    frame_base: u64,
    mut fe: *const RuntimeFunction,
    ctx: &mut Context,
    ptrs: *mut ContextPointers,
) -> *const RuntimeFunction {
    let mut machine_frame = false;
    for _ in 0..MAX_CHAIN {
        let func = fe.read_unaligned();
        let info = UnwindInfo((image_base + func.unwind as usize) as *const u8);
        // For a chained parent this is far outside its prologue, so every code applies.
        let prolog_offset = control_pc.wrapping_sub(image_base + func.begin as usize) as u32;
        let count = info.count();
        let mut i = 0;
        while i < count {
            let c = info.code(i);
            let n = info.slots(i);
            if prolog_offset >= c.offset as u32 {
                match c.op {
                    UWOP_PUSH_NONVOL => {
                        let sp = ctx.gpr[RSP];
                        restore_integer(ctx, ptrs, c.info as usize, sp);
                        ctx.gpr[RSP] = sp.wrapping_add(8);
                    }
                    UWOP_ALLOC_LARGE => {
                        let size = if c.info == 0 {
                            info.slot_u16(i + 1) * 8
                        } else {
                            info.slot_u32(i + 1)
                        };
                        ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(size);
                    }
                    UWOP_ALLOC_SMALL => {
                        ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(c.info as u64 * 8 + 8)
                    }
                    UWOP_SET_FPREG => {
                        ctx.gpr[RSP] =
                            ctx.gpr[info.frame_register()].wrapping_sub(info.frame_offset());
                    }
                    UWOP_SAVE_NONVOL => restore_integer(
                        ctx,
                        ptrs,
                        c.info as usize,
                        frame_base.wrapping_add(info.slot_u16(i + 1) * 8),
                    ),
                    UWOP_SAVE_NONVOL_FAR => restore_integer(
                        ctx,
                        ptrs,
                        c.info as usize,
                        frame_base.wrapping_add(info.slot_u32(i + 1)),
                    ),
                    UWOP_SAVE_XMM128 => restore_xmm(
                        ctx,
                        ptrs,
                        c.info as usize,
                        frame_base.wrapping_add(info.slot_u16(i + 1) * 16),
                    ),
                    UWOP_SAVE_XMM128_FAR => restore_xmm(
                        ctx,
                        ptrs,
                        c.info as usize,
                        frame_base.wrapping_add(info.slot_u32(i + 1)),
                    ),
                    UWOP_PUSH_MACHFRAME => {
                        // Interrupt frame: [error code], Rip, Cs, EFlags, Rsp, Ss.
                        let base = ctx.gpr[RSP].wrapping_add(if c.info != 0 { 8 } else { 0 });
                        ctx.rip = rd64(base);
                        ctx.gpr[RSP] = rd64(base.wrapping_add(0x18));
                        machine_frame = true;
                    }
                    // UWOP_EPILOG describes epilogues, not the prologue; the
                    // other values have no meaning in either version.
                    _ => {}
                }
            }
            i += n;
        }
        if info.flags() & UNW_FLAG_CHAININFO == 0 {
            break;
        }
        fe = info.tail() as *const RuntimeFunction;
    }
    if !machine_frame {
        ctx.rip = rd64(ctx.gpr[RSP]);
        ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(8);
    }
    fe
}

/// See `RtlVirtualUnwind`, whose parameter list this mirrors.
#[allow(clippy::too_many_arguments)]
pub unsafe fn virtual_unwind(
    handler_type: u32,
    image_base: usize,
    control_pc: usize,
    fe: *const RuntimeFunction,
    ctx: &mut Context,
    handler_data: &mut u64,
    establisher: &mut u64,
    ptrs: *mut ContextPointers,
) -> u64 {
    let func = fe.read_unaligned();
    let info = UnwindInfo((image_base + func.unwind as usize) as *const u8);
    if !(1..=2).contains(&info.version()) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[xhost] STUB RtlVirtualUnwind: UNWIND_INFO version {} at {:#x} is not supported; frame treated as a leaf",
                info.version(),
                image_base + func.unwind as usize
            );
        }
        *establisher = ctx.gpr[RSP];
        ctx.rip = rd64(ctx.gpr[RSP]);
        ctx.gpr[RSP] = ctx.gpr[RSP].wrapping_add(8);
        return 0;
    }
    let prolog_offset = control_pc.wrapping_sub(image_base + func.begin as usize) as u32;
    *establisher = establisher_frame(info, prolog_offset, ctx);

    if prolog_offset >= info.prolog_size() {
        let rva = control_pc.wrapping_sub(image_base) as u32;
        let in_epilogue = match in_listed_epilogue(info, &func, rva) {
            Some(listed) => listed,
            None => scan_epilogue(image_base, control_pc, fe, info),
        };
        if in_epilogue {
            // The frame is already being torn down: no handler is reported for it.
            run_epilogue(control_pc, info, ctx, ptrs);
            return 0;
        }
    }

    let primary = unwind_prologue(image_base, control_pc, *establisher, fe, ctx, ptrs);
    let func = primary.read_unaligned();
    let info = UnwindInfo((image_base + func.unwind as usize) as *const u8);
    let prolog_offset = control_pc.wrapping_sub(image_base + func.begin as usize) as u32;
    if prolog_offset >= info.prolog_size()
        && info.flags() & handler_type & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0
    {
        let tail = info.tail();
        *handler_data = tail.add(4) as u64;
        return (image_base + (tail as *const u32).read_unaligned() as usize) as u64;
    }
    0
}

guest_fn! {
    /// `PEXCEPTION_ROUTINE RtlVirtualUnwind(ULONG HandlerType, ULONG64 ImageBase, ULONG64 ControlPc,
    /// PRUNTIME_FUNCTION FunctionEntry, PCONTEXT ContextRecord, PVOID *HandlerData,
    /// PULONG64 EstablisherFrame, PKNONVOLATILE_CONTEXT_POINTERS ContextPointers)`.
    ///
    /// Updates the context to that of the caller of the function `ControlPc` is in and
    /// returns that function's language handler when it has one of the requested type.
    fn RtlVirtualUnwind(
        handler_type: u32,
        image_base: usize,
        control_pc: usize,
        function_entry: *const RuntimeFunction,
        context: *mut Context,
        handler_data: *mut u64,
        establisher_frame: *mut u64,
        context_pointers: *mut ContextPointers,
    ) -> u64 {
        if function_entry.is_null() || context.is_null() {
            return 0;
        }
        let (mut data, mut frame) = (0u64, 0u64);
        let handler = unsafe {
            virtual_unwind(handler_type, image_base, control_pc, function_entry, &mut *context, &mut data, &mut frame, context_pointers)
        };
        unsafe {
            if handler != 0 && !handler_data.is_null() {
                handler_data.write_unaligned(data);
            }
            if !establisher_frame.is_null() {
                establisher_frame.write_unaligned(frame);
            }
        }
        handler
    }
}
