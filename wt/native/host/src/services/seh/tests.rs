//! Unit tests for the seh family.
//!
//! Two kinds:
//! * data tests — `RtlVirtualUnwind` over hand-built RUNTIME_FUNCTION / UNWIND_INFO
//!   records and a fake stack; nothing is executed. Expected values are derived by
//!   hand from the published x64 unwind-data format.
//! * execution tests — a small "guest image" written in assembly below (functions,
//!   a language handler, their unwind info and function table, all in one block of
//!   static code that is never modified), registered with `add_function_table` and
//!   really run: exceptions are raised, searched, unwound and caught through the
//!   same entry points guest code uses.

use std::cell::{Cell, RefCell};
use std::mem::{offset_of, size_of};
use std::ptr::null_mut;
use std::sync::Once;

use super::context;
use super::dispatch::{self, Outcome};
use super::lookup;
use super::unwind::{
    UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, virtual_unwind,
};
use super::*;
use crate::cpu;

// ---------------------------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------------------------

#[test]
fn structure_layouts_match_windows() {
    assert_eq!(size_of::<Context>(), 0x4D0);
    assert_eq!(size_of::<AlignedContext>(), 0x4D0);
    assert_eq!(std::mem::align_of::<AlignedContext>(), 16);
    assert_eq!(offset_of!(Context, context_flags), 0x30);
    assert_eq!(offset_of!(Context, mx_csr), 0x34);
    assert_eq!(offset_of!(Context, seg_cs), 0x38);
    assert_eq!(offset_of!(Context, seg_ss), 0x42);
    assert_eq!(offset_of!(Context, eflags), 0x44);
    assert_eq!(offset_of!(Context, dr), 0x48);
    assert_eq!(offset_of!(Context, gpr), 0x78);
    assert_eq!(offset_of!(Context, rip), 0xF8);
    assert_eq!(offset_of!(Context, flt_save), 0x100);
    assert_eq!(size_of::<FltSave>(), 512);
    assert_eq!(
        offset_of!(Context, flt_save) + offset_of!(FltSave, mx_csr),
        0x118
    );
    assert_eq!(
        offset_of!(Context, flt_save) + offset_of!(FltSave, float_registers),
        0x120
    );
    assert_eq!(
        offset_of!(Context, flt_save) + offset_of!(FltSave, xmm),
        0x1A0
    );
    assert_eq!(offset_of!(Context, vector_register), 0x300);
    assert_eq!(offset_of!(Context, vector_control), 0x4A0);
    assert_eq!(offset_of!(Context, last_exception_from_rip), 0x4C8);

    assert_eq!(size_of::<ExceptionRecord>(), 0x98);
    assert_eq!(offset_of!(ExceptionRecord, record), 0x08);
    assert_eq!(offset_of!(ExceptionRecord, address), 0x10);
    assert_eq!(offset_of!(ExceptionRecord, nparams), 0x18);
    assert_eq!(offset_of!(ExceptionRecord, info), 0x20);

    assert_eq!(size_of::<DispatcherContext>(), 0x50);
    assert_eq!(offset_of!(DispatcherContext, establisher_frame), 0x18);
    assert_eq!(offset_of!(DispatcherContext, target_ip), 0x20);
    assert_eq!(offset_of!(DispatcherContext, context_record), 0x28);
    assert_eq!(offset_of!(DispatcherContext, language_handler), 0x30);
    assert_eq!(offset_of!(DispatcherContext, handler_data), 0x38);
    assert_eq!(offset_of!(DispatcherContext, history_table), 0x40);
    assert_eq!(offset_of!(DispatcherContext, scope_index), 0x48);

    assert_eq!(size_of::<RuntimeFunction>(), 12);
    assert_eq!(size_of::<ContextPointers>(), 0x100);
    assert_eq!(offset_of!(ContextPointers, integer), 0x80);
    assert_eq!(size_of::<ExceptionPointers>(), 16);

    // The FXSAVE image inside the Mach float state starts after two reserved ints.
    assert_eq!(
        offset_of!(libc::__darwin_x86_float_state64, __fpu_mxcsr),
        8 + 24
    );
    assert_eq!(
        offset_of!(libc::__darwin_x86_float_state64, __fpu_stmm0),
        8 + 32
    );
    assert_eq!(
        offset_of!(libc::__darwin_x86_float_state64, __fpu_xmm0),
        8 + 160
    );
}

// ---------------------------------------------------------------------------------------------
// Data tests: a fake image and a fake stack
// ---------------------------------------------------------------------------------------------

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_NONVOL_FAR: u8 = 5;
const UWOP_EPILOG: u8 = 6;
const UWOP_SAVE_XMM128: u8 = 8;
const UWOP_SAVE_XMM128_FAR: u8 = 9;
const UWOP_PUSH_MACHFRAME: u8 = 10;

/// One unwind code slot: offset in prologue, operation, operation info.
fn code(offset: u8, op: u8, info: u8) -> u16 {
    offset as u16 | ((op | (info << 4)) as u16) << 8
}

/// A page of memory standing in for a PE image: code bytes, unwind info and a function table.
struct Image {
    mem: Box<[u64; 0x400]>,
    entries: usize,
}

const TABLE_RVA: usize = 0x1800;

impl Image {
    fn new() -> Image {
        Image {
            mem: Box::new([0; 0x400]),
            entries: 0,
        }
    }
    fn base(&self) -> usize {
        self.mem.as_ptr() as usize
    }
    fn bytes(&mut self, rva: usize, b: &[u8]) {
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), (self.base() + rva) as *mut u8, b.len())
        };
    }
    /// Write an UNWIND_INFO at `rva`; `tail` follows the padded code array
    /// (handler RVA + data, or a chained RUNTIME_FUNCTION).
    fn unwind_info(
        &mut self,
        rva: usize,
        version: u8,
        flags: u32,
        prolog: u8,
        frame_reg: u8,
        frame_off16: u8,
        codes: &[u16],
        tail: &[u32],
    ) {
        let mut b = vec![
            version | (flags as u8) << 3,
            prolog,
            codes.len() as u8,
            frame_reg | frame_off16 << 4,
        ];
        for c in codes {
            b.extend_from_slice(&c.to_le_bytes());
        }
        if codes.len() % 2 == 1 {
            b.extend_from_slice(&[0, 0]);
        }
        for t in tail {
            b.extend_from_slice(&t.to_le_bytes());
        }
        self.bytes(rva, &b);
    }
    /// Append a function table entry (callers add them in address order).
    fn function(&mut self, begin: u32, end: u32, unwind: u32) -> *const RuntimeFunction {
        let p = (self.base() + TABLE_RVA + self.entries * 12) as *mut RuntimeFunction;
        unsafe { p.write(RuntimeFunction { begin, end, unwind }) };
        self.entries += 1;
        p
    }
    fn table(&self) -> *const RuntimeFunction {
        (self.base() + TABLE_RVA) as *const RuntimeFunction
    }
}

struct Unwound {
    ctx: Context,
    handler: u64,
    handler_data: u64,
    frame: u64,
}

fn unwind_one(
    handler_type: u32,
    img: &Image,
    fe: *const RuntimeFunction,
    rva: usize,
    ctx: &Context,
    ptrs: *mut ContextPointers,
) -> Unwound {
    let mut c = *ctx;
    let (mut data, mut frame) = (0u64, 0u64);
    let handler = unsafe {
        virtual_unwind(
            handler_type,
            img.base(),
            img.base() + rva,
            fe,
            &mut c,
            &mut data,
            &mut frame,
            ptrs,
        )
    };
    Unwound {
        ctx: c,
        handler,
        handler_data: data,
        frame,
    }
}

/// A context with recognisable junk in every register.
fn junk_context() -> Context {
    let mut c = Context::zeroed();
    for (i, r) in c.gpr.iter_mut().enumerate() {
        *r = 0xAAAA_0000 + i as u64;
    }
    for (i, x) in c.flt_save.xmm.iter_mut().enumerate() {
        *x = [0xBBBB_0000 + i as u64, 0];
    }
    c
}

fn addr<T>(slot: &T) -> u64 {
    slot as *const T as u64
}

const RET: u64 = 0x0000_7777_1234_5678;

/// `push rbx; push rsi; sub rsp, 0x28` — prologue offsets 1, 2, 6.
fn simple_function(img: &mut Image, flags: u32, tail: &[u32]) -> *const RuntimeFunction {
    img.unwind_info(
        0x1000,
        1,
        flags,
        6,
        0,
        0,
        &[
            code(6, UWOP_ALLOC_SMALL, 4),
            code(2, UWOP_PUSH_NONVOL, RSI as u8),
            code(1, UWOP_PUSH_NONVOL, RBX as u8),
        ],
        tail,
    );
    img.function(0x100, 0x200, 0x1000)
}

/// Stack of `simple_function` in its body: 5 slots of locals, rsi, rbx, return address.
fn simple_stack() -> [u64; 12] {
    [1, 2, 3, 4, 5, 0x5151, 0xB0B0, RET, 0xCA11, 0, 0, 0]
}

#[test]
fn unwind_push_and_alloc_small_in_body() {
    let mut img = Image::new();
    let fe = simple_function(&mut img, 0, &[]);
    // Body bytes that are not an epilogue.
    img.bytes(0x120, &[0x90, 0x90, 0x90, 0x90]);
    let stack = simple_stack();
    let mut ctx = junk_context();
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x120, &ctx, null_mut());
    assert_eq!(u.ctx.gpr[RSI], 0x5151);
    assert_eq!(u.ctx.gpr[RBX], 0xB0B0);
    assert_eq!(u.ctx.rip, RET);
    assert_eq!(u.ctx.gpr[RSP], addr(&stack[8]));
    assert_eq!(u.frame, addr(&stack[0]));
    assert_eq!(u.handler, 0);
    // Untouched registers keep their values.
    assert_eq!(u.ctx.gpr[RDI], 0xAAAA_0007);
    assert_eq!(u.ctx.gpr[15], 0xAAAA_000F);
}

#[test]
fn unwind_inside_prologue_applies_only_executed_codes() {
    let mut img = Image::new();
    let fe = simple_function(&mut img, 0, &[]);
    let stack = simple_stack();
    let mut ctx = junk_context();

    // After both pushes, before the allocation.
    ctx.gpr[RSP] = addr(&stack[5]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x102, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[RSI], u.ctx.gpr[RBX], u.ctx.rip, u.ctx.gpr[RSP]),
        (0x5151, 0xB0B0, RET, addr(&stack[8]))
    );
    assert_eq!(u.frame, addr(&stack[5]));

    // After `push rbx` only: rsi has not been saved yet.
    ctx.gpr[RSP] = addr(&stack[6]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x101, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[RSI], u.ctx.gpr[RBX], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xAAAA_0006, 0xB0B0, RET, addr(&stack[8]))
    );

    // At the first instruction: only the return address is on the stack.
    ctx.gpr[RSP] = addr(&stack[7]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x100, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[RSI], u.ctx.gpr[RBX], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xAAAA_0006, 0xAAAA_0003, RET, addr(&stack[8]))
    );
}

#[test]
fn unwind_alloc_large_and_register_saves() {
    let mut img = Image::new();
    // sub rsp, 0x1008 ; mov [rsp+0x10], rdi ; mov [rsp+0x18], r14 ; movaps [rsp+0x20], xmm7 ; movaps [rsp+0x30], xmm15
    img.unwind_info(
        0x1000,
        1,
        0,
        0x20,
        0,
        0,
        &[
            code(0x20, UWOP_SAVE_XMM128_FAR, 15),
            0x30,
            0,
            code(0x18, UWOP_SAVE_XMM128, 7),
            2,
            code(0x12, UWOP_SAVE_NONVOL_FAR, 14),
            0x18,
            0,
            code(0x0C, UWOP_SAVE_NONVOL, RDI as u8),
            2,
            code(7, UWOP_ALLOC_LARGE, 0),
            0x201,
        ],
        &[],
    );
    let fe = img.function(0x100, 0x200, 0x1000);
    let mut stack = vec![0u64; 0x201 + 4];
    stack[2] = 0xD1D1;
    stack[3] = 0xE14E;
    stack[4] = 0x7070;
    stack[5] = 0x7171;
    stack[6] = 0xF0F0;
    stack[7] = 0xF1F1;
    stack[0x201] = RET;
    let mut ctx = junk_context();
    ctx.gpr[RSP] = addr(&stack[0]);
    let mut ptrs: ContextPointers = unsafe { std::mem::zeroed() };
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x180, &ctx, &mut ptrs);
    assert_eq!(u.ctx.gpr[RDI], 0xD1D1);
    assert_eq!(u.ctx.gpr[14], 0xE14E);
    assert_eq!(u.ctx.flt_save.xmm[7], [0x7070, 0x7171]);
    assert_eq!(u.ctx.flt_save.xmm[15], [0xF0F0, 0xF1F1]);
    assert_eq!(u.ctx.rip, RET);
    assert_eq!(u.ctx.gpr[RSP], addr(&stack[0x202]));
    // Context pointers say where each value came from.
    assert_eq!(ptrs.integer[RDI] as u64, addr(&stack[2]));
    assert_eq!(ptrs.integer[14] as u64, addr(&stack[3]));
    assert_eq!(ptrs.floating[7] as u64, addr(&stack[4]));
    assert_eq!(ptrs.floating[15] as u64, addr(&stack[6]));
    assert!(ptrs.integer[RBX].is_null());

    // Before the saves have run (offset 7: only the allocation is done) nothing is restored.
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x107, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[RDI], u.ctx.gpr[14], u.ctx.rip),
        (0xAAAA_0007, 0xAAAA_000E, RET)
    );
    assert_eq!(u.ctx.flt_save.xmm[7], [0xBBBB_0007, 0]);

    // The 32-bit form of UWOP_ALLOC_LARGE (unscaled size in two slots).
    let mut img = Image::new();
    img.unwind_info(
        0x1000,
        1,
        0,
        7,
        0,
        0,
        &[code(7, UWOP_ALLOC_LARGE, 1), 0x1238, 0x0000],
        &[],
    );
    let fe = img.function(0x100, 0x200, 0x1000);
    let mut stack = vec![0u64; 0x1238 / 8 + 2];
    stack[0x1238 / 8] = RET;
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x150, &ctx, null_mut());
    assert_eq!(
        (u.ctx.rip, u.ctx.gpr[RSP]),
        (RET, addr(&stack[0x1238 / 8 + 1]))
    );
}

/// `push rbp; sub rsp, 0x40; lea rbp, [rsp+0x20]; mov [rsp+0x30], rbx` — offsets 1, 5, 10, 15.
fn frame_pointer_function(img: &mut Image) -> *const RuntimeFunction {
    img.unwind_info(
        0x1000,
        1,
        0,
        15,
        RBP as u8,
        2,
        &[
            code(15, UWOP_SAVE_NONVOL, RBX as u8),
            6,
            code(10, UWOP_SET_FPREG, 0),
            code(5, UWOP_ALLOC_SMALL, 7),
            code(1, UWOP_PUSH_NONVOL, RBP as u8),
        ],
        &[],
    );
    img.function(0x100, 0x200, 0x1000)
}

#[test]
fn unwind_frame_pointer_function() {
    let mut img = Image::new();
    let fe = frame_pointer_function(&mut img);
    // [0..8) the 0x40-byte allocation (rbx saved at +0x30), [8] saved rbp, [9] return address.
    let stack: [u64; 12] = [0, 0, 0, 0, 0, 0, 0xB0B0, 0, 0xB9B9, RET, 0, 0];
    let mut ctx = junk_context();
    // The body has moved rsp further down (alloca); only rbp still identifies the frame.
    ctx.gpr[RSP] = 0x1000;
    ctx.gpr[RBP] = addr(&stack[0]) + 0x20;
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x150, &ctx, null_mut());
    assert_eq!(u.frame, addr(&stack[0]));
    assert_eq!(u.ctx.gpr[RBX], 0xB0B0);
    assert_eq!(u.ctx.gpr[RBP], 0xB9B9);
    assert_eq!(u.ctx.rip, RET);
    assert_eq!(u.ctx.gpr[RSP], addr(&stack[10]));

    // In the prologue before `lea rbp`: the frame is still described by rsp.
    ctx.gpr[RSP] = addr(&stack[0]);
    ctx.gpr[RBP] = 0xAAAA_0005;
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x105, &ctx, null_mut());
    assert_eq!(u.frame, addr(&stack[0]));
    assert_eq!(
        (u.ctx.gpr[RBP], u.ctx.gpr[RBX], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xB9B9, 0xAAAA_0003, RET, addr(&stack[10]))
    );
}

#[test]
fn unwind_machine_frame() {
    let mut img = Image::new();
    // An interrupt-style frame followed by `sub rsp, 0x18`.
    img.unwind_info(
        0x1000,
        1,
        0,
        4,
        0,
        0,
        &[
            code(4, UWOP_ALLOC_SMALL, 2),
            code(0, UWOP_PUSH_MACHFRAME, 0),
        ],
        &[],
    );
    img.unwind_info(
        0x1040,
        1,
        0,
        4,
        0,
        0,
        &[
            code(4, UWOP_ALLOC_SMALL, 2),
            code(0, UWOP_PUSH_MACHFRAME, 1),
        ],
        &[],
    );
    let plain = img.function(0x100, 0x200, 0x1000);
    let with_error_code = img.function(0x200, 0x300, 0x1040);
    let mut ctx = junk_context();

    // locals x3, then Rip, Cs, EFlags, Rsp, Ss
    let stack: [u64; 8] = [0, 0, 0, 0x4000_1111, 0x33, 0x246, 0x7FFF_0000, 0x2B];
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, plain, 0x150, &ctx, null_mut());
    assert_eq!((u.ctx.rip, u.ctx.gpr[RSP]), (0x4000_1111, 0x7FFF_0000));

    // The same with an error code below the frame.
    let stack: [u64; 9] = [0, 0, 0, 0xE44, 0x4000_2222, 0x33, 0x246, 0x7FFF_8000, 0x2B];
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(
        UNW_FLAG_NHANDLER,
        &img,
        with_error_code,
        0x250,
        &ctx,
        null_mut(),
    );
    assert_eq!((u.ctx.rip, u.ctx.gpr[RSP]), (0x4000_2222, 0x7FFF_8000));
}

#[test]
fn unwind_chained_info_and_handler_lookup() {
    let mut img = Image::new();
    // Parent: push rdi; sub rsp, 0x30, with an exception handler at RVA 0x900 and data after it.
    img.unwind_info(
        0x1000,
        1,
        UNW_FLAG_EHANDLER,
        5,
        0,
        0,
        &[
            code(5, UWOP_ALLOC_SMALL, 5),
            code(1, UWOP_PUSH_NONVOL, RDI as u8),
        ],
        &[0x900, 0xDA7A_DA7A],
    );
    // Child fragment: saves rsi at [rsp+0x20], then chains to the parent's entry.
    img.unwind_info(
        0x1040,
        1,
        UNW_FLAG_CHAININFO,
        5,
        0,
        0,
        &[code(5, UWOP_SAVE_NONVOL, RSI as u8), 4],
        &[0x200, 0x280, 0x1000],
    );
    let parent = img.function(0x200, 0x280, 0x1000);
    let child = img.function(0x300, 0x340, 0x1040);
    // 0x30 bytes of locals (rsi at +0x20), saved rdi, return address.
    let stack: [u64; 9] = [0, 0, 0, 0, 0x5151, 0, 0xD1D1, RET, 0];
    let mut ctx = junk_context();
    ctx.gpr[RSP] = addr(&stack[0]);

    let u = unwind_one(UNW_FLAG_EHANDLER, &img, child, 0x320, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[RSI], u.ctx.gpr[RDI], u.ctx.rip, u.ctx.gpr[RSP]),
        (0x5151, 0xD1D1, RET, addr(&stack[8]))
    );
    assert_eq!(u.handler, (img.base() + 0x900) as u64);
    // Handler data starts right after the handler RVA: 4 header bytes + 2 slots + 4.
    assert_eq!(u.handler_data, (img.base() + 0x1000 + 4 + 4 + 4) as u64);
    assert_eq!(
        unsafe { (u.handler_data as *const u32).read_unaligned() },
        0xDA7A_DA7A
    );

    // The parent only has an exception handler: asking for an unwind handler finds none.
    let u = unwind_one(UNW_FLAG_UHANDLER, &img, child, 0x320, &ctx, null_mut());
    assert_eq!(u.handler, 0);
    assert_eq!(u.ctx.rip, RET);

    // Directly in the parent's body: same handler; inside its prologue: none.
    let u = unwind_one(UNW_FLAG_EHANDLER, &img, parent, 0x240, &ctx, null_mut());
    assert_eq!(u.handler, (img.base() + 0x900) as u64);
    let mut in_prologue = ctx;
    in_prologue.gpr[RSP] = addr(&stack[6]);
    let u = unwind_one(
        UNW_FLAG_EHANDLER,
        &img,
        parent,
        0x201,
        &in_prologue,
        null_mut(),
    );
    assert_eq!(u.handler, 0);
    assert_eq!((u.ctx.gpr[RDI], u.ctx.rip), (0xD1D1, RET));
}

#[test]
fn handler_is_reported_only_for_the_requested_type() {
    for (flags, wants_e, wants_u) in [
        (UNW_FLAG_EHANDLER, true, false),
        (UNW_FLAG_UHANDLER, false, true),
        (3, true, true),
        (0, false, false),
    ] {
        let mut img = Image::new();
        let tail: &[u32] = if flags != 0 { &[0x940, 7] } else { &[] };
        let fe = simple_function(&mut img, flags, tail);
        img.bytes(0x120, &[0x90; 8]);
        let stack = simple_stack();
        let mut ctx = junk_context();
        ctx.gpr[RSP] = addr(&stack[0]);
        let handler = (img.base() + 0x940) as u64;
        assert_eq!(
            unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x120, &ctx, null_mut()).handler,
            if wants_e { handler } else { 0 }
        );
        assert_eq!(
            unwind_one(UNW_FLAG_UHANDLER, &img, fe, 0x120, &ctx, null_mut()).handler,
            if wants_u { handler } else { 0 }
        );
        assert_eq!(
            unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x120, &ctx, null_mut()).handler,
            0
        );
    }
}

#[test]
fn epilogue_is_detected_and_emulated_version_1() {
    let mut img = Image::new();
    let fe = simple_function(&mut img, 3, &[0x940, 0]);
    // add rsp, 0x28 ; pop rsi ; pop rbx ; ret
    img.bytes(0x1F0, &[0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5B, 0xC3]);
    let stack = simple_stack();
    let done = (0x5151, 0xB0B0, RET, addr(&stack[8]));
    let state = |u: &Unwound| (u.ctx.gpr[RSI], u.ctx.gpr[RBX], u.ctx.rip, u.ctx.gpr[RSP]);
    let mut ctx = junk_context();

    // At each instruction of the epilogue, with the stack as that instruction finds it.
    for (rva, sp) in [(0x1F0, 0usize), (0x1F4, 5), (0x1F5, 6), (0x1F6, 7)] {
        let mut c = ctx;
        c.gpr[RSP] = addr(&stack[sp]);
        // Registers already popped hold their restored values.
        if sp > 5 {
            c.gpr[RSI] = 0x5151;
        }
        if sp > 6 {
            c.gpr[RBX] = 0xB0B0;
        }
        let u = unwind_one(UNW_FLAG_EHANDLER, &img, fe, rva, &c, null_mut());
        assert_eq!(state(&u), done, "epilogue at {rva:#x}");
        assert_eq!(
            u.handler, 0,
            "no handler is reported from inside an epilogue"
        );
    }

    // `add rsp` not followed by pops and a return is ordinary body code.
    img.bytes(0x150, &[0x48, 0x83, 0xC4, 0x28, 0x90, 0x90]);
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x150, &ctx, null_mut());
    assert_eq!(state(&u), done);
    assert_eq!(u.handler, (img.base() + 0x940) as u64);

    // Other terminators: ret imm16, rep ret, pops of r8-r15 (rex.b), indirect tail jumps.
    for tail in [
        &[0xC2u8, 0x10, 0x00][..],
        &[0xF3, 0xC3],
        &[0xFF, 0x25, 0, 0, 0, 0],
        &[0x48, 0xFF, 0x20],
        &[0x48, 0xFF, 0xE0],
    ] {
        img.bytes(0x160, &[0x5E, 0x5B]);
        img.bytes(0x162, tail);
        let mut c = ctx;
        c.gpr[RSP] = addr(&stack[5]);
        let u = unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x160, &c, null_mut());
        assert_eq!(state(&u), done, "terminator {tail:02x?}");
        assert_eq!(u.handler, 0);
    }
    // An indirect jump without rex.w is not an epilogue terminator.
    img.bytes(0x160, &[0xFF, 0x20, 0x90]);
    ctx.gpr[RSP] = addr(&stack[0]);
    assert_ne!(
        unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x160, &ctx, null_mut()).handler,
        0
    );

    // jmp rel32 leaving the function is a tail call; staying inside it is a branch.
    lookup::add_function_table(img.base(), 0x2000, img.table(), img.entries);
    let jmp = |from: u32, to: u32| {
        let mut b = vec![0xE9];
        b.extend_from_slice(&(to.wrapping_sub(from + 5) as i32).to_le_bytes());
        b
    };
    img.bytes(0x170, &jmp(0x170, 0x400));
    let mut c = ctx;
    c.gpr[RSP] = addr(&stack[7]);
    let u = unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x170, &c, null_mut());
    assert_eq!(
        (u.ctx.rip, u.ctx.gpr[RSP], u.handler),
        (RET, addr(&stack[8]), 0)
    );
    img.bytes(0x170, &jmp(0x170, 0x1C0));
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x170, &ctx, null_mut());
    assert_eq!(state(&u), done);
    assert_ne!(u.handler, 0);
    // jmp rel8 back to the function's own first instruction (self tail call).
    img.bytes(0x170, &[0xEB, (0x100i32 - 0x172) as u8]);
    assert_eq!(
        unwind_one(UNW_FLAG_EHANDLER, &img, fe, 0x170, &c, null_mut()).handler,
        0
    );
    assert!(lookup::remove_function_table(img.table()));

    // pop r12 ; ret — in a function that pushed r12.
    let mut img = Image::new();
    img.unwind_info(0x1000, 1, 0, 2, 0, 0, &[code(2, UWOP_PUSH_NONVOL, 12)], &[]);
    let fe = img.function(0x100, 0x200, 0x1000);
    img.bytes(0x180, &[0x41, 0x5C, 0xC3]);
    let stack: [u64; 3] = [0xC12C, RET, 0];
    ctx.gpr[RSP] = addr(&stack[0]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x180, &ctx, null_mut());
    assert_eq!(
        (u.ctx.gpr[12], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xC12C, RET, addr(&stack[2]))
    );
}

#[test]
fn epilogue_with_frame_pointer_deallocation() {
    let mut img = Image::new();
    let fe = frame_pointer_function(&mut img);
    // lea rsp, [rbp+0x20] ; pop rbp ; ret
    img.bytes(0x1F0, &[0x48, 0x8D, 0x65, 0x20, 0x5D, 0xC3]);
    // lea rsp, [rbp+0x00000020] ; pop rbp ; ret
    img.bytes(0x1E0, &[0x48, 0x8D, 0xA5, 0x20, 0, 0, 0, 0x5D, 0xC3]);
    let stack: [u64; 12] = [0, 0, 0, 0, 0, 0, 0xB0B0, 0, 0xB9B9, RET, 0, 0];
    let mut ctx = junk_context();
    ctx.gpr[RSP] = 0x1000;
    ctx.gpr[RBP] = addr(&stack[0]) + 0x20;
    for rva in [0x1F0, 0x1E0] {
        let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, rva, &ctx, null_mut());
        assert_eq!(
            (u.ctx.gpr[RBP], u.ctx.rip, u.ctx.gpr[RSP]),
            (0xB9B9, RET, addr(&stack[10]))
        );
        // rbx was restored by the body before the epilogue; the epilogue does not touch it.
        assert_eq!(u.ctx.gpr[RBX], 0xAAAA_0003);
    }
    // `lea rsp, [rsi+0x20]` uses the wrong register: not an epilogue of this function.
    img.bytes(0x1D0, &[0x48, 0x8D, 0x66, 0x20, 0x5D, 0xC3]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x1D0, &ctx, null_mut());
    assert_eq!(u.ctx.gpr[RBX], 0xB0B0);
}

#[test]
fn version_2_epilogues_come_from_the_unwind_codes() {
    // The shape of the two version-2 records in vcruntime140.dll: a 16-byte
    // function, `push rsi; push rdi; ...; pop rdi; pop rsi; ret`, one epilogue
    // of 3 bytes at the end of the function.
    let mut img = Image::new();
    img.unwind_info(
        0x1000,
        2,
        0,
        2,
        0,
        0,
        &[
            code(3, UWOP_EPILOG, 1),
            code(0, UWOP_EPILOG, 0),
            code(2, UWOP_PUSH_NONVOL, RDI as u8),
            code(1, UWOP_PUSH_NONVOL, RSI as u8),
        ],
        &[],
    );
    let fe = img.function(0x400, 0x410, 0x1000);
    img.bytes(
        0x400,
        &[
            0x56, 0x57, 0x90, 0x90, 0x90, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x5F,
            0x5E, 0xC3,
        ],
    );
    let stack: [u64; 4] = [0xD1D1, 0x5151, RET, 0];
    let done = (0xD1D1, 0x5151, RET, addr(&stack[3]));
    let state = |u: &Unwound| (u.ctx.gpr[RDI], u.ctx.gpr[RSI], u.ctx.rip, u.ctx.gpr[RSP]);
    let mut ctx = junk_context();

    // Body. The byte at 0x405 is a `ret` opcode, which the version 1 scan would
    // take for an epilogue; version 2 says the only epilogue is the last 3 bytes.
    ctx.gpr[RSP] = addr(&stack[0]);
    assert_eq!(
        state(&unwind_one(
            UNW_FLAG_NHANDLER,
            &img,
            fe,
            0x405,
            &ctx,
            null_mut()
        )),
        done
    );
    // In the epilogue: before `pop rdi`, before `pop rsi`, at `ret`.
    assert_eq!(
        state(&unwind_one(
            UNW_FLAG_NHANDLER,
            &img,
            fe,
            0x40D,
            &ctx,
            null_mut()
        )),
        done
    );
    let mut c = ctx;
    c.gpr[RSP] = addr(&stack[1]);
    c.gpr[RDI] = 0xD1D1;
    assert_eq!(
        state(&unwind_one(
            UNW_FLAG_NHANDLER,
            &img,
            fe,
            0x40E,
            &c,
            null_mut()
        )),
        done
    );
    c.gpr[RSP] = addr(&stack[2]);
    c.gpr[RSI] = 0x5151;
    assert_eq!(
        state(&unwind_one(
            UNW_FLAG_NHANDLER,
            &img,
            fe,
            0x40F,
            &c,
            null_mut()
        )),
        done
    );

    // An epilogue that is not at the end: size 2 (`pop rdi; ret`), starting 10 bytes before the end.
    let mut img = Image::new();
    img.unwind_info(
        0x1000,
        2,
        0,
        1,
        0,
        0,
        &[
            code(2, UWOP_EPILOG, 0),
            code(10, UWOP_EPILOG, 0),
            code(1, UWOP_PUSH_NONVOL, RDI as u8),
        ],
        &[],
    );
    let fe = img.function(0x400, 0x420, 0x1000);
    img.bytes(0x416, &[0x5F, 0xC3]);
    let stack: [u64; 3] = [0xD1D1, RET, 0];
    let mut c = ctx;
    c.gpr[RSP] = addr(&stack[1]);
    c.gpr[RDI] = 0xD1D1;
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x417, &c, null_mut());
    assert_eq!(
        (u.ctx.gpr[RDI], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xD1D1, RET, addr(&stack[2]))
    );
    // One byte past that epilogue the function is in its body again.
    c.gpr[RSP] = addr(&stack[0]);
    c.gpr[RDI] = 0xAAAA_0007;
    img.bytes(0x418, &[0xC3]);
    let u = unwind_one(UNW_FLAG_NHANDLER, &img, fe, 0x418, &c, null_mut());
    assert_eq!(
        (u.ctx.gpr[RDI], u.ctx.rip, u.ctx.gpr[RSP]),
        (0xD1D1, RET, addr(&stack[2]))
    );
}

#[test]
fn function_table_lookup() {
    let mut img = Image::new();
    img.unwind_info(0x1000, 1, 0, 0, 0, 0, &[], &[]);
    let a = img.function(0x100, 0x180, 0x1000);
    let b = img.function(0x200, 0x280, 0x1000);
    // An indirect entry: bit 0 of the unwind field set, the rest is the RVA of another entry.
    let _c = img.function(0x300, 0x380, (TABLE_RVA as u32 + 12) | 1);
    let d = img.function(0x400, 0x480, 0x1000);
    let base = img.base();
    lookup::add_function_table(base, 0x2000, img.table(), img.entries);

    let find = |rva: usize| {
        let mut image_base = 0xDEAD_usize;
        let fe = unsafe { RtlLookupFunctionEntry(base + rva, &mut image_base, 0) };
        (fe, image_base)
    };
    assert_eq!(find(0x100), (a, base));
    assert_eq!(find(0x17F), (a, base));
    assert_eq!(find(0x240), (b, base));
    assert_eq!(find(0x47F), (d, base));
    assert_eq!(
        find(0x340),
        (b, base),
        "indirect entries resolve to their target"
    );
    // Between functions, before the first, after the last: no entry, image base untouched.
    for rva in [0x180, 0x0FF, 0x480, 0x1FFF] {
        assert_eq!(find(rva), (std::ptr::null(), 0xDEAD));
    }
    assert!(unsafe { RtlLookupFunctionEntry(base + 0x100, null_mut(), 0) } == a);

    let mut out = 1usize;
    assert_eq!(unsafe { RtlPcToFileHeader(base + 0x1234, &mut out) }, base);
    assert_eq!(out, base);
    // Host code, and anything else outside the registered range, belongs to no image.
    for pc in [
        function_table_lookup as *const () as usize,
        base + 0x2000,
        0,
        8,
    ] {
        out = 1;
        assert_eq!(unsafe { RtlPcToFileHeader(pc, &mut out) }, 0);
        assert_eq!(out, 0);
        assert!(unsafe { RtlLookupFunctionEntry(pc, null_mut(), 0) }.is_null());
    }
    assert_eq!(unsafe { RtlPcToFileHeader(base + 0x100, null_mut()) }, base);

    assert!(lookup::remove_function_table(img.table()));
    assert_eq!(find(0x100), (std::ptr::null(), 0xDEAD));
    assert!(!lookup::remove_function_table(img.table()));
}

#[test]
fn rtl_virtual_unwind_guest_entry_point() {
    let mut img = Image::new();
    let fe = simple_function(&mut img, UNW_FLAG_EHANDLER, &[0x940, 0x1234_5678]);
    img.bytes(0x120, &[0x90; 4]);
    let stack = simple_stack();
    let mut ctx = junk_context();
    ctx.gpr[RSP] = addr(&stack[0]);
    let (mut data, mut frame) = (0u64, 0u64);
    let handler = unsafe {
        RtlVirtualUnwind(
            UNW_FLAG_EHANDLER,
            img.base(),
            img.base() + 0x120,
            fe,
            &mut ctx,
            &mut data,
            &mut frame,
            null_mut(),
        )
    };
    assert_eq!(handler, (img.base() + 0x940) as u64);
    assert_eq!(
        unsafe { (data as *const u32).read_unaligned() },
        0x1234_5678
    );
    assert_eq!(frame, addr(&stack[0]));
    assert_eq!(
        (ctx.rip, ctx.gpr[RSP], ctx.gpr[RBX]),
        (RET, addr(&stack[8]), 0xB0B0)
    );
    // No handler of the requested type: the handler-data out-parameter is left alone.
    let mut ctx = junk_context();
    ctx.gpr[RSP] = addr(&stack[0]);
    data = 0x5555;
    let handler = unsafe {
        RtlVirtualUnwind(
            UNW_FLAG_UHANDLER,
            img.base(),
            img.base() + 0x120,
            fe,
            &mut ctx,
            &mut data,
            &mut frame,
            null_mut(),
        )
    };
    assert_eq!((handler, data), (0, 0x5555));
    // Null entry or context: nothing to do.
    assert_eq!(
        unsafe {
            RtlVirtualUnwind(
                0,
                img.base(),
                img.base() + 0x120,
                std::ptr::null(),
                &mut ctx,
                &mut data,
                &mut frame,
                null_mut(),
            )
        },
        0
    );
}

#[test]
fn search_stops_at_a_host_return_address() {
    // A guest frame whose caller is host code (this test function's own address
    // stands in for the return address): the search must end there and never
    // read the host frame as if it were a Windows leaf function.
    let mut img = Image::new();
    let _ = simple_function(&mut img, 0, &[]);
    img.bytes(0x120, &[0x90; 4]);
    lookup::add_function_table(img.base(), 0x2000, img.table(), img.entries);
    let host_return = search_stops_at_a_host_return_address as *const () as usize as u64;
    let stack: [u64; 12] = [1, 2, 3, 4, 5, 0x5151, 0xB0B0, host_return, 0xCA11, 0, 0, 0];
    let mut ctx = AlignedContext(junk_context());
    ctx.0.gpr[RSP] = addr(&stack[0]);
    ctx.0.rip = (img.base() + 0x120) as u64;
    let mut rec = ExceptionRecord::new(0xE000_0001, 0, ctx.0.rip);
    match unsafe { dispatch::dispatch_exception(&mut rec, &mut ctx.0) } {
        Outcome::Unhandled { stopped_at } => assert_eq!(stopped_at, host_return),
        Outcome::Continue => panic!("nobody could have handled this"),
    }
    assert!(lookup::remove_function_table(img.table()));
}

#[test]
fn vectored_handler_registration() {
    unsafe {
        assert_eq!(AddVectoredExceptionHandler(0, 0), 0);
        let a = AddVectoredExceptionHandler(0, quiet_vectored_handler as *const () as usize);
        let b = AddVectoredExceptionHandler(1, quiet_vectored_handler as *const () as usize);
        assert!(a != 0 && b != 0 && a != b);
        assert_eq!(RemoveVectoredExceptionHandler(a), 1);
        assert_eq!(
            RemoveVectoredExceptionHandler(a),
            0,
            "a handle can be removed once"
        );
        assert_eq!(RemoveVectoredExceptionHandler(0x1234), 0);
        assert_eq!(RemoveVectoredExceptionHandler(b), 1);
    }
}

guest_fn! {
    fn quiet_vectored_handler(_pointers: *mut ExceptionPointers) -> i32 {
        EXCEPTION_CONTINUE_SEARCH
    }
}

// ---------------------------------------------------------------------------------------------
// Execution tests: the assembly image
// ---------------------------------------------------------------------------------------------
//
// Everything between `_xh_seh_test_image` and `Lxhs_image_end` is one image:
// a header of offsets (so Rust can find the labels), the code, the unwind
// info and the function table. All offsets are relative to the image symbol,
// which is the image base handed to `add_function_table`.
//
// The functions:
//   outer(code, flags)   frame-pointer function with an alloca-style body; sets every
//                        nonvolatile register, calls middle, and has landing pads that
//                        verify those registers. Handler marker 2.
//   middle               saves and clobbers rbx, r12, xmm6; calls inner. Handler marker 1.
//   inner                calls RaiseException(code, flags, 0, NULL); no handler.
//   handler              the language handler of all of them. Asks `test_decide` (Rust)
//                        what to do and then does it *from guest code*: return a
//                        disposition, call RtlUnwindEx, call RtlUnwindEx with a
//                        consolidation record, or raise another exception.
//   callback             consolidation callback; may raise, returns the continuation address.
//   fault(kind, ptr)     faults in four ways (read, write, int3, divide). Handler marker 3.
//   bt_outer / bt_inner  call RtlCaptureStackBackTrace.
//   capture              loads known values into every register and calls RtlCaptureContext.

core::arch::global_asm!(
    r#"
    .section __TEXT,__text,regular,pure_instructions
    .p2align 4
    .globl _xh_seh_test_image
_xh_seh_test_image:
    .long Lxhs_pdata - _xh_seh_test_image            // 0
    .long Lxhs_pdata_end - _xh_seh_test_image        // 1
    .long Lxhs_image_end - _xh_seh_test_image        // 2
    .long Lxhs_outer - _xh_seh_test_image            // 3
    .long Lxhs_outer_after_call - _xh_seh_test_image // 4
    .long Lxhs_outer_landing - _xh_seh_test_image    // 5
    .long Lxhs_middle_after_call - _xh_seh_test_image // 6
    .long Lxhs_inner_after_raise - _xh_seh_test_image // 7
    .long Lxhs_callback - _xh_seh_test_image         // 8
    .long Lxhs_fault - _xh_seh_test_image            // 9
    .long Lxhs_fault_read - _xh_seh_test_image       // 10
    .long Lxhs_fault_write - _xh_seh_test_image      // 11
    .long Lxhs_fault_bp - _xh_seh_test_image         // 12
    .long Lxhs_fault_div - _xh_seh_test_image        // 13
    .long Lxhs_fault_landing - _xh_seh_test_image    // 14
    .long Lxhs_bt_outer - _xh_seh_test_image         // 15
    .long Lxhs_bt_outer_ret - _xh_seh_test_image     // 16
    .long Lxhs_bt_inner_ret - _xh_seh_test_image     // 17
    .long Lxhs_capture - _xh_seh_test_image          // 18
    .long Lxhs_capture_ret - _xh_seh_test_image      // 19
    .long Lxhs_handler_after_raise - _xh_seh_test_image // 20
    .long Lxhs_callback_after_raise - _xh_seh_test_image // 21
    .long Lxhs_fault_idiv - _xh_seh_test_image       // 22

    // ---- inner(code ecx, flags edx) ----
    .p2align 4
Lxhs_inner:
    sub rsp, 0x28
Lxhs_inner_p1:
    xor r8d, r8d
    xor r9d, r9d
    call {raise}
Lxhs_inner_after_raise:
    nop
    mov eax, 0x55
    add rsp, 0x28
    ret
Lxhs_inner_end:

    // ---- middle(code, flags) ----
    .p2align 4
Lxhs_middle:
    push rbx
Lxhs_middle_p1:
    push r12
Lxhs_middle_p2:
    sub rsp, 0x38
Lxhs_middle_p3:
    movaps [rsp + 0x20], xmm6
Lxhs_middle_p4:
    mov ebx, 0x0BAD0001
    mov r12d, 0x0BAD0002
    pxor xmm6, xmm6
    call Lxhs_inner
Lxhs_middle_after_call:
    nop
    movaps xmm6, [rsp + 0x20]
    add rsp, 0x38
    pop r12
    pop rbx
    ret
Lxhs_middle_end:

    // ---- outer(code, flags) ----
    .p2align 4
Lxhs_outer:
    push rbp
Lxhs_outer_p1:
    push rbx
Lxhs_outer_p2:
    push rsi
Lxhs_outer_p3:
    push rdi
Lxhs_outer_p4:
    push r12
Lxhs_outer_p5:
    push r13
Lxhs_outer_p6:
    push r14
Lxhs_outer_p7:
    push r15
Lxhs_outer_p8:
    sub rsp, 0x48
Lxhs_outer_p9:
    lea rbp, [rsp + 0x20]
Lxhs_outer_p10:
    movaps [rbp + 0x10], xmm6
Lxhs_outer_p11:
    sub rsp, 0x40                  // alloca: from here on only rbp identifies the frame
    mov ebx, 0x11110001
    mov esi, 0x11110002
    mov edi, 0x11110003
    mov r12d, 0x11110004
    mov r13d, 0x11110005
    mov r14d, 0x11110006
    mov r15d, 0x11110007
    mov eax, 0x11110008
    movd xmm6, eax
    call Lxhs_middle
Lxhs_outer_after_call:
    nop
    add rax, 0x1000                // normal return: inner's 0x55 + 0x1000
    jmp Lxhs_outer_exit
Lxhs_outer_landing:                // an unwind lands here with rax = the unwind's return value
    xor r10d, r10d
    mov r11d, 0x11110001
    xor r11, rbx
    or r10, r11
    mov r11d, 0x11110002
    xor r11, rsi
    or r10, r11
    mov r11d, 0x11110003
    xor r11, rdi
    or r10, r11
    mov r11d, 0x11110004
    xor r11, r12
    or r10, r11
    mov r11d, 0x11110005
    xor r11, r13
    or r10, r11
    mov r11d, 0x11110006
    xor r11, r14
    or r10, r11
    mov r11d, 0x11110007
    xor r11, r15
    or r10, r11
    movq r11, xmm6
    xor r11, 0x11110008
    or r10, r11
    lea r11, [rbp - 0x60]          // rsp must be the body's (post-alloca) stack pointer
    xor r11, rsp
    or r10, r11
    test r10, r10
    jz Lxhs_outer_exit
    mov eax, 0xBAD
Lxhs_outer_exit:
    movaps xmm6, [rbp + 0x10]
    lea rsp, [rbp + 0x28]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    pop rbp
    ret
Lxhs_outer_end:

    // ---- handler(record rcx, frame rdx, context r8, dispatcher r9) ----
    // Frame: 0x30 outgoing area, EXCEPTION_RECORD at +0x30, saved arguments at +0xD0.
    .p2align 4
Lxhs_handler:
    sub rsp, 0x1D8
Lxhs_handler_p1:
    mov [rsp + 0xD0], rcx
    mov [rsp + 0xD8], rdx
    mov [rsp + 0xE0], r8
    mov [rsp + 0xE8], r9
    call {decide}
    mov r10, rax                   // request: action, target ip, return value, code, flags, callback
    mov [rsp + 0xF0], r10
    mov rax, [r10]
    cmp rax, 0x10
    jb Lxhs_handler_ret            // a plain disposition
    je Lxhs_handler_unwind
    cmp rax, 0x11
    je Lxhs_handler_consolidate
    mov ecx, [r10 + 0x18]          // 0x12: raise another exception from inside the handler
    mov edx, [r10 + 0x20]
    xor r8d, r8d
    xor r9d, r9d
    call {raise}
Lxhs_handler_after_raise:
    nop
    mov eax, 1
    jmp Lxhs_handler_ret
Lxhs_handler_unwind:
    mov rcx, [rsp + 0xD8]
    mov rdx, [r10 + 0x08]
    mov r8, [rsp + 0xD0]
    mov r9, [r10 + 0x10]
    mov rax, [rsp + 0xE0]
    mov [rsp + 0x20], rax
    mov rax, [rsp + 0xE8]
    mov rax, [rax + 0x40]
    mov [rsp + 0x28], rax
    call {unwind_ex}
    int3
Lxhs_handler_consolidate:
    lea r8, [rsp + 0x30]
    mov dword ptr [r8], 0x80000029
    mov dword ptr [r8 + 0x04], 1
    mov qword ptr [r8 + 0x08], 0
    mov qword ptr [r8 + 0x10], 0
    mov dword ptr [r8 + 0x18], 1
    mov rax, [r10 + 0x28]
    mov [r8 + 0x20], rax
    mov rcx, [rsp + 0xD8]
    mov rdx, [r10 + 0x08]
    mov r9, [r10 + 0x10]
    mov rax, [rsp + 0xE0]
    mov [rsp + 0x20], rax
    mov rax, [rsp + 0xE8]
    mov rax, [rax + 0x40]
    mov [rsp + 0x28], rax
    call {unwind_ex}
    int3
Lxhs_handler_ret:
    add rsp, 0x1D8
    ret
Lxhs_handler_end:

    // ---- callback(record rcx) -> continuation address ----
    .p2align 4
Lxhs_callback:
    sub rsp, 0x28
Lxhs_callback_p1:
    call {callback_decide}
    mov r10, rax
    cmp qword ptr [r10], 0x12
    jne Lxhs_callback_ret
    mov [rsp + 0x20], r10
    mov ecx, [r10 + 0x18]
    mov edx, [r10 + 0x20]
    xor r8d, r8d
    xor r9d, r9d
    call {raise}
Lxhs_callback_after_raise:
    nop
    mov r10, [rsp + 0x20]
Lxhs_callback_ret:
    mov rax, [r10 + 0x08]
    add rsp, 0x28
    ret
Lxhs_callback_end:

    // ---- fault(kind rcx, pointer rdx) ----
    .p2align 4
Lxhs_fault:
    push rbx
Lxhs_fault_p1:
    sub rsp, 0x20
Lxhs_fault_p2:
    mov ebx, 0x77770000
    cmp ecx, 1
    je Lxhs_fault_write
    cmp ecx, 2
    je Lxhs_fault_bp
    cmp ecx, 3
    je Lxhs_fault_div
Lxhs_fault_read:
    mov eax, [rdx]
    jmp Lxhs_fault_done
Lxhs_fault_write:
    mov [rdx], ecx
    mov eax, 0x11
    jmp Lxhs_fault_done
Lxhs_fault_bp:
    int3
    mov eax, 0x33
    jmp Lxhs_fault_done
    nop
Lxhs_fault_div:
    mov eax, 100
    xor edx, edx
    xor r8d, r8d
Lxhs_fault_idiv:
    idiv r8d
    jmp Lxhs_fault_done
Lxhs_fault_landing:
    nop
Lxhs_fault_done:
    add rax, rbx
    add rsp, 0x20
    pop rbx
    ret
Lxhs_fault_end:

    // ---- bt_inner(buffer rcx, hash rdx), bt_outer(buffer, hash) ----
    .p2align 4
Lxhs_bt_inner:
    sub rsp, 0x28
Lxhs_bt_inner_p1:
    mov r8, rcx
    mov r9, rdx
    xor ecx, ecx
    mov edx, 8
    call {backtrace}
Lxhs_bt_inner_ret:
    nop
    add rsp, 0x28
    ret
Lxhs_bt_inner_end:
    .p2align 4
Lxhs_bt_outer:
    push rsi
Lxhs_bt_outer_p1:
    sub rsp, 0x20
Lxhs_bt_outer_p2:
    call Lxhs_bt_inner
Lxhs_bt_outer_ret:                 // the return address is the first byte of the epilogue
    add rsp, 0x20
    pop rsi
    ret
Lxhs_bt_outer_end:

    // ---- capture(context rcx, rsp_out rdx) ----
    .p2align 4
Lxhs_capture:
    push rbx
Lxhs_capture_p1:
    push rsi
Lxhs_capture_p2:
    push rdi
Lxhs_capture_p3:
    push r12
Lxhs_capture_p4:
    push r13
Lxhs_capture_p5:
    push r14
Lxhs_capture_p6:
    push r15
Lxhs_capture_p7:
    push rbp
Lxhs_capture_p8:
    sub rsp, 0x28
Lxhs_capture_p9:
    mov ebx, 0x101
    mov esi, 0x102
    mov edi, 0x103
    mov r12d, 0x104
    mov r13d, 0x105
    mov r14d, 0x106
    mov r15d, 0x107
    mov ebp, 0x108
    mov [rdx], rsp
    mov r8d, 0x109
    mov r9d, 0x10A
    mov r10d, 0x10B
    mov r11d, 0x10C
    mov eax, 0x10E
    movd xmm0, eax
    mov eax, 0x10F
    movd xmm15, eax
    mov eax, 0x10D
    stc
    call {capture}
Lxhs_capture_ret:
    nop
    add rsp, 0x28
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
Lxhs_capture_end:

    // ---- unwind info ----
    .p2align 2
Lxhs_ui_inner:
    .byte 0x01, Lxhs_inner_p1 - Lxhs_inner, 1, 0
    .byte Lxhs_inner_p1 - Lxhs_inner, 0x42          // UWOP_ALLOC_SMALL 0x28
    .byte 0, 0
    .p2align 2
Lxhs_ui_middle:
    .byte 0x19, Lxhs_middle_p4 - Lxhs_middle, 5, 0  // version 1, EHANDLER | UHANDLER
    .byte Lxhs_middle_p4 - Lxhs_middle, 0x68        // UWOP_SAVE_XMM128 xmm6
    .short 2                                        //   at [rsp + 0x20]
    .byte Lxhs_middle_p3 - Lxhs_middle, 0x62        // UWOP_ALLOC_SMALL 0x38
    .byte Lxhs_middle_p2 - Lxhs_middle, 0xC0        // UWOP_PUSH_NONVOL r12
    .byte Lxhs_middle_p1 - Lxhs_middle, 0x30        // UWOP_PUSH_NONVOL rbx
    .byte 0, 0
    .long Lxhs_handler - _xh_seh_test_image
    .long 1                                         // handler data: frame marker
    .p2align 2
Lxhs_ui_outer:
    .byte 0x19, Lxhs_outer_p11 - Lxhs_outer, 12, 0x25 // frame register rbp, offset 0x20
    .byte Lxhs_outer_p11 - Lxhs_outer, 0x68         // UWOP_SAVE_XMM128 xmm6
    .short 3                                        //   at [frame + 0x30]
    .byte Lxhs_outer_p10 - Lxhs_outer, 0x03         // UWOP_SET_FPREG
    .byte Lxhs_outer_p9 - Lxhs_outer, 0x82          // UWOP_ALLOC_SMALL 0x48
    .byte Lxhs_outer_p8 - Lxhs_outer, 0xF0          // push r15
    .byte Lxhs_outer_p7 - Lxhs_outer, 0xE0          // push r14
    .byte Lxhs_outer_p6 - Lxhs_outer, 0xD0          // push r13
    .byte Lxhs_outer_p5 - Lxhs_outer, 0xC0          // push r12
    .byte Lxhs_outer_p4 - Lxhs_outer, 0x70          // push rdi
    .byte Lxhs_outer_p3 - Lxhs_outer, 0x60          // push rsi
    .byte Lxhs_outer_p2 - Lxhs_outer, 0x30          // push rbx
    .byte Lxhs_outer_p1 - Lxhs_outer, 0x50          // push rbp
    .long Lxhs_handler - _xh_seh_test_image
    .long 2
    .p2align 2
Lxhs_ui_handler:
    .byte 0x01, Lxhs_handler_p1 - Lxhs_handler, 2, 0
    .byte Lxhs_handler_p1 - Lxhs_handler, 0x01      // UWOP_ALLOC_LARGE, 16-bit scaled size
    .short 0x3B                                     //   0x1D8 / 8
    .p2align 2
Lxhs_ui_callback:
    .byte 0x01, Lxhs_callback_p1 - Lxhs_callback, 1, 0
    .byte Lxhs_callback_p1 - Lxhs_callback, 0x42
    .byte 0, 0
    .p2align 2
Lxhs_ui_fault:
    .byte 0x19, Lxhs_fault_p2 - Lxhs_fault, 2, 0
    .byte Lxhs_fault_p2 - Lxhs_fault, 0x32          // UWOP_ALLOC_SMALL 0x20
    .byte Lxhs_fault_p1 - Lxhs_fault, 0x30          // push rbx
    .long Lxhs_handler - _xh_seh_test_image
    .long 3
    .p2align 2
Lxhs_ui_bt_inner:
    .byte 0x01, Lxhs_bt_inner_p1 - Lxhs_bt_inner, 1, 0
    .byte Lxhs_bt_inner_p1 - Lxhs_bt_inner, 0x42
    .byte 0, 0
    .p2align 2
Lxhs_ui_bt_outer:
    .byte 0x01, Lxhs_bt_outer_p2 - Lxhs_bt_outer, 2, 0
    .byte Lxhs_bt_outer_p2 - Lxhs_bt_outer, 0x32
    .byte Lxhs_bt_outer_p1 - Lxhs_bt_outer, 0x60    // push rsi
    .p2align 2
Lxhs_ui_capture:
    .byte 0x01, Lxhs_capture_p9 - Lxhs_capture, 9, 0
    .byte Lxhs_capture_p9 - Lxhs_capture, 0x42
    .byte Lxhs_capture_p8 - Lxhs_capture, 0x50      // push rbp
    .byte Lxhs_capture_p7 - Lxhs_capture, 0xF0
    .byte Lxhs_capture_p6 - Lxhs_capture, 0xE0
    .byte Lxhs_capture_p5 - Lxhs_capture, 0xD0
    .byte Lxhs_capture_p4 - Lxhs_capture, 0xC0
    .byte Lxhs_capture_p3 - Lxhs_capture, 0x70
    .byte Lxhs_capture_p2 - Lxhs_capture, 0x60
    .byte Lxhs_capture_p1 - Lxhs_capture, 0x30
    .byte 0, 0

    // ---- function table (sorted by address) ----
    .p2align 2
Lxhs_pdata:
    .long Lxhs_inner - _xh_seh_test_image, Lxhs_inner_end - _xh_seh_test_image, Lxhs_ui_inner - _xh_seh_test_image
    .long Lxhs_middle - _xh_seh_test_image, Lxhs_middle_end - _xh_seh_test_image, Lxhs_ui_middle - _xh_seh_test_image
    .long Lxhs_outer - _xh_seh_test_image, Lxhs_outer_end - _xh_seh_test_image, Lxhs_ui_outer - _xh_seh_test_image
    .long Lxhs_handler - _xh_seh_test_image, Lxhs_handler_end - _xh_seh_test_image, Lxhs_ui_handler - _xh_seh_test_image
    .long Lxhs_callback - _xh_seh_test_image, Lxhs_callback_end - _xh_seh_test_image, Lxhs_ui_callback - _xh_seh_test_image
    .long Lxhs_fault - _xh_seh_test_image, Lxhs_fault_end - _xh_seh_test_image, Lxhs_ui_fault - _xh_seh_test_image
    .long Lxhs_bt_inner - _xh_seh_test_image, Lxhs_bt_inner_end - _xh_seh_test_image, Lxhs_ui_bt_inner - _xh_seh_test_image
    .long Lxhs_bt_outer - _xh_seh_test_image, Lxhs_bt_outer_end - _xh_seh_test_image, Lxhs_ui_bt_outer - _xh_seh_test_image
    .long Lxhs_capture - _xh_seh_test_image, Lxhs_capture_end - _xh_seh_test_image, Lxhs_ui_capture - _xh_seh_test_image
Lxhs_pdata_end:
Lxhs_image_end:
    .p2align 4
"#,
    raise = sym context::RaiseException,
    unwind_ex = sym context::RtlUnwindEx,
    backtrace = sym context::RtlCaptureStackBackTrace,
    capture = sym context::RtlCaptureContext,
    decide = sym test_decide,
    callback_decide = sym test_callback_decide,
);

unsafe extern "C" {
    static xh_seh_test_image: [u32; 23];
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum Label {
    Outer = 3,
    OuterAfterCall,
    OuterLanding,
    MiddleAfterCall,
    InnerAfterRaise,
    Callback,
    Fault,
    FaultRead,
    FaultWrite,
    FaultBp,
    FaultDiv,
    FaultLanding,
    BtOuter,
    BtOuterRet,
    BtInnerRet,
    Capture,
    CaptureRet,
    HandlerAfterRaise,
    CallbackAfterRaise,
    FaultIdiv,
}

fn image_base() -> usize {
    &raw const xh_seh_test_image as usize
}

/// Address of a label; registers the image's function table on first use.
fn label(l: Label) -> u64 {
    static REGISTER: Once = Once::new();
    let header = unsafe { &*&raw const xh_seh_test_image };
    REGISTER.call_once(|| {
        let table = (image_base() + header[0] as usize) as *const RuntimeFunction;
        let count = (header[1] - header[0]) as usize / 12;
        assert_eq!(count, 9);
        lookup::add_function_table(image_base(), header[2] as usize, table, count);
    });
    (image_base() + header[l as usize] as usize) as u64
}

// What the assembly handler is told to do.
const ACT_CONTINUE_EXECUTION: u64 = 0;
const ACT_CONTINUE_SEARCH: u64 = 1;
const ACT_UNWIND: u64 = 0x10;
const ACT_CONSOLIDATE: u64 = 0x11;
const ACT_RAISE: u64 = 0x12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Request {
    action: u64,
    target_ip: u64,
    retval: u64,
    code: u64,
    flags: u64,
    callback: u64,
}

impl Request {
    fn plain(action: u64) -> Request {
        Request {
            action,
            ..Default::default()
        }
    }
    fn unwind(target_ip: u64, retval: u64) -> Request {
        Request {
            action: ACT_UNWIND,
            target_ip,
            retval,
            ..Default::default()
        }
    }
    fn raise(code: u32, flags: u32) -> Request {
        Request {
            action: ACT_RAISE,
            code: code as u64,
            flags: flags as u64,
            ..Default::default()
        }
    }
}

/// One call of the language handler (or, with marker 0, of the consolidation callback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    marker: u32,
    code: u32,
    flags: u32,
}

struct Call {
    event: Event,
    rec: *mut ExceptionRecord,
    frame: u64,
    ctx: *mut Context,
    disp: *mut DispatcherContext,
}

type Script = fn(&Call, usize) -> Request;

thread_local! {
    static SCRIPT: Cell<Option<Script>> = const { Cell::new(None) };
    static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
    static REQUEST: Cell<Request> = const { Cell::new(Request { action: 1, target_ip: 0, retval: 0, code: 0, flags: 0, callback: 0 }) };
    static NOTES: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static VECTORED_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

fn note(v: u64) {
    NOTES.with(|n| n.borrow_mut().push(v));
}

fn answer(call: &Call) -> u64 {
    let index = EVENTS.with(|e| {
        e.borrow_mut().push(call.event);
        e.borrow().len() - 1
    });
    let script = SCRIPT
        .get()
        .expect("a handler ran on a thread with no script");
    REQUEST.set(script(call, index));
    REQUEST.with(|r| r.as_ptr() as u64)
}

guest_fn! {
    fn test_decide(rec: *mut ExceptionRecord, frame: u64, ctx: *mut Context, disp: *mut DispatcherContext) -> u64 {
        let marker = unsafe { ((*disp).handler_data as *const u32).read_unaligned() };
        let event = unsafe { Event { marker, code: (*rec).code, flags: (*rec).flags } };
        answer(&Call { event, rec, frame, ctx, disp })
    }
}

guest_fn! {
    fn test_callback_decide(rec: *mut ExceptionRecord) -> u64 {
        let event = unsafe { Event { marker: 0, code: (*rec).code, flags: (*rec).flags } };
        answer(&Call { event, rec, frame: 0, ctx: null_mut(), disp: null_mut() })
    }
}

/// Run `outer(code, flags)` under `script`; returns its result and the handler calls made.
fn run_outer(script: Script, code: u32, flags: u32) -> (u64, Vec<Event>) {
    SCRIPT.set(Some(script));
    EVENTS.with(|e| e.borrow_mut().clear());
    NOTES.with(|n| n.borrow_mut().clear());
    let r = unsafe { cpu::call2(label(Label::Outer) as usize, code as u64, flags as u64) };
    SCRIPT.set(None);
    (r, EVENTS.with(|e| e.borrow().clone()))
}

fn notes() -> Vec<u64> {
    NOTES.with(|n| n.borrow().clone())
}

const MIDDLE: u32 = 1;
const OUTER: u32 = 2;
const FAULT: u32 = 3;
const CALLBACK: u32 = 0;
const NC: u32 = EXCEPTION_NONCONTINUABLE;
const UNW: u32 = EXCEPTION_UNWINDING;
const TARGET: u32 = EXCEPTION_TARGET_UNWIND;

fn ev(marker: u32, code: u32, flags: u32) -> Event {
    Event {
        marker,
        code,
        flags,
    }
}

#[test]
fn rtl_capture_context_reports_the_callers_state() {
    let mut ctx = AlignedContext::zeroed();
    // Windows leaves these fields alone; so must we.
    ctx.0.p_home[0] = 0x1D1D;
    ctx.0.dr[0] = 0x2D2D;
    ctx.0.vector_control = 0x3D3D;
    let mut sp = 0u64;
    unsafe {
        cpu::call2(
            label(Label::Capture) as usize,
            &raw mut ctx.0 as u64,
            &raw mut sp as u64,
        )
    };
    let c = &ctx.0;
    assert_eq!(c.context_flags, 0x0010_000F);
    assert_eq!(c.context_flags, CONTEXT_CAPTURED);
    assert_eq!(c.rip, label(Label::CaptureRet), "Rip is the return address");
    assert_eq!(
        c.gpr[RSP], sp,
        "Rsp is the caller's stack pointer after the return"
    );
    assert_eq!(c.gpr[RAX], 0x10D);
    assert_eq!(c.gpr[RCX], &raw const ctx.0 as u64);
    assert_eq!(c.gpr[RDX], &raw const sp as u64);
    assert_eq!(c.gpr[RBX], 0x101);
    assert_eq!(c.gpr[RBP], 0x108);
    assert_eq!(c.gpr[RSI], 0x102);
    assert_eq!(c.gpr[RDI], 0x103);
    assert_eq!(
        c.gpr[8..16],
        [0x109, 0x10A, 0x10B, 0x10C, 0x104, 0x105, 0x106, 0x107]
    );
    assert_eq!(c.flt_save.xmm[0], [0x10E, 0]);
    assert_eq!(c.flt_save.xmm[15], [0x10F, 0]);
    assert_eq!(c.eflags & 1, 1, "carry flag was set by the caller");
    assert_ne!(c.seg_cs, 0);
    assert_eq!(c.seg_cs & 3, 3, "user-mode code selector");
    let mut mxcsr = 0u32;
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut mxcsr, options(nostack)) };
    assert_eq!(c.mx_csr, mxcsr);
    assert_eq!(c.flt_save.mx_csr, mxcsr);
    assert_eq!(
        c.flt_save.control_word & 0x3F,
        0x3F,
        "x87 exceptions masked in the captured control word"
    );
    assert_eq!(
        (c.p_home[0], c.dr[0], c.vector_control),
        (0x1D1D, 0x2D2D, 0x3D3D)
    );

    // Called from host code it still describes its caller, which is just not a guest frame.
    let mut here = AlignedContext::zeroed();
    unsafe { context::capture_here(&mut here.0) };
    assert_eq!(here.0.context_flags, CONTEXT_CAPTURED);
    assert!(lookup::image_for(here.0.rip as usize).is_none());
    let local = 0u8;
    assert!(here.0.gpr[RSP].abs_diff(&raw const local as u64) < 0x10000);
}

#[test]
fn first_handler_can_continue_execution() {
    let (r, events) = run_outer(
        |_, _| Request::plain(ACT_CONTINUE_EXECUTION),
        0xE000_0010,
        0,
    );
    assert_eq!(r, 0x1055);
    // Search order is innermost first; the first handler asked ends the search.
    assert_eq!(events, [ev(MIDDLE, 0xE000_0010, 0)]);
}

#[test]
fn continuable_exception_resumes_after_raise() {
    fn script(call: &Call, _: usize) -> Request {
        if call.event.marker == OUTER {
            // The record's address is RaiseException itself; the context is the raiser's.
            unsafe {
                assert_eq!(
                    (*call.rec).address,
                    context::RaiseException as *const () as u64
                );
                assert_eq!((*call.ctx).rip, label(Label::InnerAfterRaise));
                assert_eq!((*call.rec).nparams, 0);
                assert_eq!((*call.disp).control_pc, label(Label::OuterAfterCall));
                assert_eq!((*call.disp).image_base, image_base() as u64);
                assert_eq!((*call.disp).establisher_frame, call.frame);
                assert_ne!((*call.disp).history_table, 0);
                assert_eq!((*call.disp).scope_index, 0);
                // The dispatcher's context record is the caller of this frame: its
                // stack pointer is above the establisher frame.
                assert!((*(*call.disp).context_record).gpr[RSP] > call.frame);
            }
            return Request::plain(ACT_CONTINUE_EXECUTION);
        }
        Request::plain(ACT_CONTINUE_SEARCH)
    }
    let (r, events) = run_outer(script, 0xE000_0011, 0);
    assert_eq!(
        r, 0x1055,
        "execution continued after the RaiseException call"
    );
    assert_eq!(
        events,
        [ev(MIDDLE, 0xE000_0011, 0), ev(OUTER, 0xE000_0011, 0)]
    );
}

#[test]
fn handler_can_edit_the_context_it_continues_with() {
    fn script(call: &Call, _: usize) -> Request {
        // Continue somewhere else than after the raise: as if inner had already
        // returned 0x77 to middle (its 0x28-byte frame and return address popped).
        unsafe {
            let c = &mut *call.ctx;
            c.gpr[RAX] = 0x77;
            c.rip = label(Label::MiddleAfterCall);
            c.gpr[RSP] += 0x28 + 8;
        }
        Request::plain(ACT_CONTINUE_EXECUTION)
    }
    let (r, _) = run_outer(script, 0xE000_0012, 0);
    assert_eq!(r, 0x1077);
}

#[test]
fn catch_unwinds_to_the_target_frame_and_restores_registers() {
    fn script(call: &Call, _: usize) -> Request {
        match (call.event.marker, call.event.flags & UNW != 0) {
            (OUTER, false) => Request::unwind(label(Label::OuterLanding), 0x4242),
            (OUTER, true) => unsafe {
                // Second pass, target frame: the dispatcher context describes this frame,
                // its context record is the context *inside* it, and carries the target.
                assert_eq!((*call.disp).target_ip, label(Label::OuterLanding));
                assert_eq!((*call.disp).control_pc, label(Label::OuterAfterCall));
                assert_eq!(
                    (*(*call.disp).context_record).rip,
                    label(Label::OuterAfterCall)
                );
                assert_eq!((*(*call.disp).context_record).gpr[RAX], 0x4242);
                assert_eq!((*call.disp).context_record, call.ctx);
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            },
            (MIDDLE, true) => unsafe {
                assert_eq!((*call.disp).control_pc, label(Label::MiddleAfterCall));
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            },
            _ => {
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            }
        }
    }
    let (r, events) = run_outer(script, 0xE000_0020, NC);
    assert_eq!(
        r, 0x4242,
        "landed with the unwind's return value and every nonvolatile register intact"
    );
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0020, NC),
            ev(OUTER, 0xE000_0020, NC),
            ev(MIDDLE, 0xE000_0020, UNW),
            ev(OUTER, 0xE000_0020, UNW | TARGET),
        ]
    );
    // Establisher frames: the same frame is named in both passes, middle below outer.
    let frames = notes();
    assert_eq!(frames[0], frames[1]);
    assert!(frames[1] < frames[2]);

    // And again, many times: the stack really is unwound, nothing accumulates.
    for i in 0..500u64 {
        let (r, events) = run_outer(script, 0xE000_0021, 0);
        assert_eq!(r, 0x4242, "iteration {i}");
        assert_eq!(events.len(), 4);
    }
}

#[test]
fn noncontinuable_exception_cannot_be_continued() {
    fn script(call: &Call, _: usize) -> Request {
        match (call.event.marker, call.event.code) {
            // Illegal: continue a noncontinuable exception.
            (MIDDLE, 0xE000_0030) => Request::plain(ACT_CONTINUE_EXECUTION),
            // Windows answers with STATUS_NONCONTINUABLE_EXCEPTION, linked to the original.
            (OUTER, STATUS_NONCONTINUABLE_EXCEPTION) if call.event.flags & UNW == 0 => unsafe {
                assert_eq!((*(*call.rec).record).code, 0xE000_0030);
                Request::unwind(label(Label::OuterLanding), 0x99)
            },
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0030, NC);
    assert_eq!(r, 0x99);
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0030, NC),
            ev(MIDDLE, STATUS_NONCONTINUABLE_EXCEPTION, NC),
            ev(OUTER, STATUS_NONCONTINUABLE_EXCEPTION, NC),
            ev(MIDDLE, STATUS_NONCONTINUABLE_EXCEPTION, UNW),
            ev(OUTER, STATUS_NONCONTINUABLE_EXCEPTION, UNW | TARGET),
        ]
    );
}

guest_fn! {
    fn test_vectored_handler(pointers: *mut ExceptionPointers) -> i32 {
        if !VECTORED_ACTIVE.get() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rec = unsafe { &*(*pointers).record };
        note(rec.code as u64);
        match rec.code {
            0xE000_0040 => EXCEPTION_CONTINUE_EXECUTION,
            _ => EXCEPTION_CONTINUE_SEARCH,
        }
    }
}

#[test]
fn vectored_handlers_run_before_frame_handlers() {
    let handle =
        unsafe { AddVectoredExceptionHandler(1, test_vectored_handler as *const () as usize) };
    VECTORED_ACTIVE.set(true);
    // Taken by the vectored handler: no frame handler is consulted.
    let (r, events) = run_outer(|_, _| Request::plain(ACT_CONTINUE_SEARCH), 0xE000_0040, 0);
    let seen = notes();
    assert_eq!(r, 0x1055);
    assert_eq!(events, []);
    assert_eq!(seen, [0xE000_0040]);
    // Passed on by the vectored handler: the frame handlers see it afterwards.
    let (r, events) = run_outer(
        |call, _| {
            if call.event.marker == OUTER {
                Request::plain(ACT_CONTINUE_EXECUTION)
            } else {
                Request::plain(ACT_CONTINUE_SEARCH)
            }
        },
        0xE000_0041,
        0,
    );
    assert_eq!(r, 0x1055);
    assert_eq!(notes(), [0xE000_0041]);
    assert_eq!(events.len(), 2);
    VECTORED_ACTIVE.set(false);
    assert_eq!(unsafe { RemoveVectoredExceptionHandler(handle) }, 1);
    // Removed: not called any more.
    VECTORED_ACTIVE.set(true);
    let (_, events) = run_outer(
        |_, _| Request::plain(ACT_CONTINUE_EXECUTION),
        0xE000_0040,
        0,
    );
    VECTORED_ACTIVE.set(false);
    assert_eq!(events.len(), 1);
    assert_eq!(notes(), []);
}

#[test]
fn consolidation_runs_the_callback_before_the_frames_are_popped() {
    fn script(call: &Call, _: usize) -> Request {
        match (call.event.marker, call.event.flags & UNW != 0) {
            (OUTER, false) => Request {
                action: ACT_CONSOLIDATE,
                target_ip: 0xDEAD,
                retval: 0x6161,
                callback: label(Label::Callback),
                ..Default::default()
            },
            (CALLBACK, _) => unsafe {
                // Called with the consolidation record, on the stack of the unwinding
                // code: the frames being unwound are still below the target frame.
                assert_eq!((*call.rec).info[0], label(Label::Callback));
                let here = 0u8;
                note(&raw const here as u64);
                Request {
                    action: 0,
                    target_ip: label(Label::OuterLanding),
                    ..Default::default()
                }
            },
            (OUTER, true) => {
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            }
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0050, NC);
    // Continues at the address the callback returned (not the target ip passed to
    // RtlUnwindEx, which a consolidation unwind ignores), with the return value.
    assert_eq!(r, 0x6161);
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0050, NC),
            ev(OUTER, 0xE000_0050, NC),
            ev(MIDDLE, STATUS_UNWIND_CONSOLIDATE, UNW),
            ev(OUTER, STATUS_UNWIND_CONSOLIDATE, UNW | TARGET),
            // the record still carries the flags of the last handler call
            ev(CALLBACK, STATUS_UNWIND_CONSOLIDATE, UNW | TARGET),
        ]
    );
    let n = notes();
    assert!(
        n[1] < n[0],
        "the callback ran deeper in the stack than the target frame"
    );
}

#[test]
fn exception_from_a_consolidation_callback_continues_in_the_target_frame() {
    // The shape of a C++ `throw` inside a catch block: the callback raises, and
    // the search must go from the callback straight to the frame that owns the
    // catch (outer), skipping the dead frames (middle, inner) in between.
    fn script(call: &Call, _: usize) -> Request {
        match (
            call.event.marker,
            call.event.code,
            call.event.flags & UNW != 0,
        ) {
            (OUTER, 0xE000_0060, false) => Request {
                action: ACT_CONSOLIDATE,
                retval: 1,
                callback: label(Label::Callback),
                ..Default::default()
            },
            (CALLBACK, _, _) => Request::raise(0xE000_0061, NC),
            (OUTER, 0xE000_0061, false) => unsafe {
                assert_eq!((*call.ctx).rip, label(Label::CallbackAfterRaise));
                // The target frame is seen at the place it was when the first exception passed.
                assert_eq!((*call.disp).control_pc, label(Label::OuterAfterCall));
                Request::unwind(label(Label::OuterLanding), 0x6262)
            },
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0060, NC);
    assert_eq!(r, 0x6262);
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0060, NC),
            ev(OUTER, 0xE000_0060, NC),
            ev(MIDDLE, STATUS_UNWIND_CONSOLIDATE, UNW),
            ev(OUTER, STATUS_UNWIND_CONSOLIDATE, UNW | TARGET),
            // the record still carries the flags of the last handler call
            ev(CALLBACK, STATUS_UNWIND_CONSOLIDATE, UNW | TARGET),
            // The second exception: middle is not searched again.
            ev(OUTER, 0xE000_0061, NC),
            ev(OUTER, 0xE000_0061, UNW | TARGET),
        ]
    );
}

#[test]
fn exception_inside_a_search_handler_is_a_nested_exception() {
    fn script(call: &Call, index: usize) -> Request {
        match (
            call.event.marker,
            call.event.code,
            call.event.flags & UNW != 0,
        ) {
            // While searching for the first exception, outer's handler raises a second one.
            (OUTER, 0xE000_0070, false) => Request::raise(0xE000_0071, 0),
            // The second search starts in the handler, passes the dispatcher and walks
            // the first exception's frames again with EXCEPTION_NESTED_CALL set, up to
            // and including the frame whose handler raised it.
            (OUTER, 0xE000_0071, false) => unsafe {
                assert_eq!((*call.ctx).rip, label(Label::HandlerAfterRaise));
                assert_eq!(index, 3);
                Request::unwind(label(Label::OuterLanding), 0x7171)
            },
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0070, 0);
    assert_eq!(r, 0x7171);
    let nested = EXCEPTION_NESTED_CALL;
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0070, 0),
            ev(OUTER, 0xE000_0070, 0),
            ev(MIDDLE, 0xE000_0071, nested),
            ev(OUTER, 0xE000_0071, nested),
            ev(MIDDLE, 0xE000_0071, UNW),
            ev(OUTER, 0xE000_0071, UNW | TARGET),
        ]
    );
}

#[test]
fn nested_exception_can_be_continued_back_into_the_handler() {
    fn script(call: &Call, _: usize) -> Request {
        match (call.event.marker, call.event.code) {
            (MIDDLE, 0xE000_0078) => Request::raise(0xE000_0079, 0),
            // Continue the nested exception: the first handler's raise returns, and
            // the assembly handler then answers "continue search" for the first one.
            (OUTER, 0xE000_0079) => Request::plain(ACT_CONTINUE_EXECUTION),
            (OUTER, 0xE000_0078) => Request::plain(ACT_CONTINUE_EXECUTION),
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0078, 0);
    assert_eq!(r, 0x1055);
    let nested = EXCEPTION_NESTED_CALL;
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0078, 0),
            // Nested search: middle's own frame is the nested frame, so the flag is
            // still set for it and cleared after it.
            ev(MIDDLE, 0xE000_0079, nested),
            ev(OUTER, 0xE000_0079, 0),
            ev(OUTER, 0xE000_0078, 0),
        ]
    );
}

#[test]
fn exception_inside_an_unwind_handler_is_a_collided_unwind() {
    fn script(call: &Call, index: usize) -> Request {
        let unwinding = call.event.flags & UNW != 0;
        match (call.event.marker, call.event.code, unwinding) {
            (OUTER, 0xE000_0080, false) => Request::unwind(label(Label::OuterLanding), 0x8080),
            // During that unwind, middle's handler (think: a __finally block or a
            // destructor) raises a second exception. This happens once.
            (MIDDLE, 0xE000_0080, true) if index == 2 => Request::raise(0xE000_0081, NC),
            // Search for the second exception: it starts in the handler, collides
            // with the unwind in progress and takes over at middle's frame.
            (MIDDLE, 0xE000_0081, false) => unsafe {
                assert_eq!((*call.disp).control_pc, label(Label::MiddleAfterCall));
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            },
            (OUTER, 0xE000_0081, false) => Request::unwind(label(Label::OuterLanding), 0x8181),
            (MIDDLE, 0xE000_0081, true) => {
                note(call.frame);
                Request::plain(ACT_CONTINUE_SEARCH)
            }
            _ => Request::plain(ACT_CONTINUE_SEARCH),
        }
    }
    let (r, events) = run_outer(script, 0xE000_0080, NC);
    assert_eq!(
        r, 0x8181,
        "the second unwind completed and the registers of the target frame were intact"
    );
    assert_eq!(
        events,
        [
            ev(MIDDLE, 0xE000_0080, NC),
            ev(OUTER, 0xE000_0080, NC),
            ev(MIDDLE, 0xE000_0080, UNW),
            // the second exception, raised from inside the call above
            ev(MIDDLE, 0xE000_0081, NC),
            ev(OUTER, 0xE000_0081, NC),
            // its unwind collides with the first one at middle's frame
            ev(MIDDLE, 0xE000_0081, UNW | EXCEPTION_COLLIDED_UNWIND),
            ev(OUTER, 0xE000_0081, UNW | TARGET),
        ]
    );
    let n = notes();
    assert_eq!(
        n[0], n[1],
        "both passes of the second exception name middle's frame"
    );
}

#[test]
fn stack_back_trace_lists_guest_return_addresses() {
    let mut trace = [0u64; 8];
    let mut hash = 0u32;
    let n = unsafe {
        cpu::call2(
            label(Label::BtOuter) as usize,
            trace.as_mut_ptr() as u64,
            &raw mut hash as u64,
        )
    };
    // Two guest frames, then the host caller, where the trace ends.
    assert_eq!(n, 2);
    assert_eq!(trace[0], label(Label::BtInnerRet));
    assert_eq!(trace[1], label(Label::BtOuterRet));
    assert_eq!(trace[2], 0);
    assert_eq!(hash, (trace[0] as u32).wrapping_add(trace[1] as u32));
}

// ---------------------------------------------------------------------------------------------
// Hardware faults: real signals, dispatched through `dispatch_fault`
// ---------------------------------------------------------------------------------------------

thread_local! {
    /// Use `dispatch_signal` (access type from the signal context), or plain
    /// `dispatch_fault`, which has to infer it.
    static PASS_ACCESS: Cell<bool> = const { Cell::new(true) };
}

extern "C" fn fault_signal(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    unsafe {
        let uc = uc as *mut libc::ucontext_t;
        let handled = if PASS_ACCESS.get() {
            // What the hook in crash.rs is meant to be.
            dispatch_signal(sig, info, uc)
        } else {
            let mc = (*uc).uc_mcontext;
            dispatch_fault(
                signal_code(sig, (*info).si_code),
                (*info).si_addr as usize,
                &mut (*mc).__ss,
                &mut (*mc).__fs,
            )
        };
        if !handled {
            // Not a guest fault: put the default action back and let it happen again.
            libc::signal(sig, libc::SIG_DFL);
        }
    }
}

fn install_fault_signals() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = fault_signal as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        for s in [libc::SIGSEGV, libc::SIGBUS, libc::SIGTRAP, libc::SIGFPE] {
            libc::sigaction(s, &sa, null_mut());
        }
    });
}

fn run_fault(script: Script, kind: u64, pointer: u64) -> (u64, Vec<Event>) {
    install_fault_signals();
    SCRIPT.set(Some(script));
    EVENTS.with(|e| e.borrow_mut().clear());
    NOTES.with(|n| n.borrow_mut().clear());
    let r = unsafe { cpu::call2(label(Label::Fault) as usize, kind, pointer) };
    SCRIPT.set(None);
    (r, EVENTS.with(|e| e.borrow().clone()))
}

fn unmapped_page() -> u64 {
    unsafe {
        libc::mmap(
            null_mut(),
            4096,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        ) as u64
    }
}

fn read_only_page() -> u64 {
    unsafe {
        libc::mmap(
            null_mut(),
            4096,
            libc::PROT_READ,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        ) as u64
    }
}

static GOOD_VALUE: u32 = 0x0000_0321;

#[test]
fn access_violation_read_is_dispatched_and_can_be_fixed_up() {
    fn script(call: &Call, _: usize) -> Request {
        unsafe {
            let (rec, ctx) = (&*call.rec, &mut *call.ctx);
            assert_eq!(rec.code, EXCEPTION_ACCESS_VIOLATION);
            assert_eq!(rec.flags, 0);
            assert_eq!(rec.nparams, 2);
            assert_eq!(rec.info[0], 0, "a read");
            assert_eq!(rec.info[1], ctx.gpr[RDX], "the faulting address");
            assert_eq!(rec.address, label(Label::FaultRead));
            assert_eq!(ctx.rip, label(Label::FaultRead));
            assert_eq!(ctx.gpr[RBX], 0x7777_0000);
            assert_eq!(ctx.context_flags, CONTEXT_CAPTURED);
            // Point the instruction at readable memory and run it again.
            ctx.gpr[RDX] = &raw const GOOD_VALUE as u64;
        }
        Request::plain(ACT_CONTINUE_EXECUTION)
    }
    for pass_access in [true, false] {
        PASS_ACCESS.set(pass_access);
        let page = unmapped_page();
        let (r, events) = run_fault(script, 0, page + 0x10);
        assert_eq!(r, 0x7777_0000 + 0x321, "pass_access {pass_access}");
        assert_eq!(events, [ev(FAULT, EXCEPTION_ACCESS_VIOLATION, 0)]);
    }
    PASS_ACCESS.set(true);
}

#[test]
fn access_violation_write_can_be_caught() {
    fn script(call: &Call, _: usize) -> Request {
        unsafe {
            let rec = &*call.rec;
            if call.event.flags & UNW == 0 {
                assert_eq!(rec.info[0], 1, "a write");
                assert_eq!(rec.info[1], (*call.ctx).gpr[RDX]);
                assert_eq!((*call.ctx).rip, label(Label::FaultWrite));
                return Request::unwind(label(Label::FaultLanding), 0x0A0A);
            }
        }
        Request::plain(ACT_CONTINUE_SEARCH)
    }
    // Twice for each kind of page and each way of learning the access type: after
    // a catch has left the signal handler through the unwind, the next fault must
    // still be delivered.
    for pass_access in [true, false] {
        PASS_ACCESS.set(pass_access);
        for page in [read_only_page(), unmapped_page(), read_only_page()] {
            let (r, events) = run_fault(script, 1, page + 0x20);
            assert_eq!(
                r,
                0x7777_0000 + 0x0A0A,
                "caught, rbx restored (pass_access {pass_access})"
            );
            assert_eq!(
                events,
                [
                    ev(FAULT, EXCEPTION_ACCESS_VIOLATION, 0),
                    ev(FAULT, EXCEPTION_ACCESS_VIOLATION, UNW | TARGET)
                ]
            );
        }
    }
    PASS_ACCESS.set(true);
}

#[test]
fn breakpoint_reports_the_int3_address() {
    fn script(call: &Call, _: usize) -> Request {
        unsafe {
            let (rec, ctx) = (&*call.rec, &mut *call.ctx);
            assert_eq!(rec.code, EXCEPTION_BREAKPOINT);
            assert_eq!(rec.address, label(Label::FaultBp));
            assert_eq!(
                ctx.rip,
                label(Label::FaultBp),
                "Rip points at the int3, as on Windows"
            );
            assert_eq!(rec.nparams, 1);
            ctx.rip += 1;
        }
        Request::plain(ACT_CONTINUE_EXECUTION)
    }
    let (r, events) = run_fault(script, 2, 0);
    assert_eq!(r, 0x7777_0000 + 0x33);
    assert_eq!(events, [ev(FAULT, EXCEPTION_BREAKPOINT, 0)]);
}

#[test]
fn integer_divide_by_zero_is_dispatched() {
    fn script(call: &Call, _: usize) -> Request {
        unsafe {
            let (rec, ctx) = (&*call.rec, &mut *call.ctx);
            assert_eq!(rec.code, EXCEPTION_INT_DIVIDE_BY_ZERO);
            assert_eq!(
                ctx.rip,
                label(Label::FaultIdiv),
                "Rip is the idiv instruction"
            );
            assert_eq!(rec.address, label(Label::FaultIdiv));
            assert_eq!(ctx.gpr[RAX], 100);
            ctx.gpr[R8] = 5;
        }
        Request::plain(ACT_CONTINUE_EXECUTION)
    }
    let (r, events) = run_fault(script, 3, 0);
    assert_eq!(r, 0x7777_0000 + 20);
    assert_eq!(events, [ev(FAULT, EXCEPTION_INT_DIVIDE_BY_ZERO, 0)]);
}

#[test]
fn faults_outside_guest_images_are_not_dispatched() {
    let mut ss: libc::__darwin_x86_thread_state64 = unsafe { std::mem::zeroed() };
    let mut fs: libc::__darwin_x86_float_state64 = unsafe { std::mem::zeroed() };
    ss.__rip = faults_outside_guest_images_are_not_dispatched as *const () as usize as u64;
    ss.__rsp = &raw const ss as u64 + 0x1000;
    assert!(!unsafe { dispatch_fault(EXCEPTION_ACCESS_VIOLATION, 0x10, &mut ss, &mut fs) });
    // No Windows equivalent for the signal: nothing to dispatch even in guest code.
    ss.__rip = label(Label::FaultRead);
    assert!(!unsafe { dispatch_fault(0, 0x10, &mut ss, &mut fs) });
    assert_eq!(signal_code(libc::SIGSEGV, 0), EXCEPTION_ACCESS_VIOLATION);
    assert_eq!(signal_code(libc::SIGBUS, 0), EXCEPTION_ACCESS_VIOLATION);
    assert_eq!(signal_code(libc::SIGILL, 0), EXCEPTION_ILLEGAL_INSTRUCTION);
    assert_eq!(signal_code(libc::SIGTRAP, 0), EXCEPTION_BREAKPOINT);
    assert_eq!(signal_code(libc::SIGFPE, 7), EXCEPTION_INT_DIVIDE_BY_ZERO);
    assert_eq!(signal_code(libc::SIGUSR1, 0), 0);
}

#[test]
fn top_level_filter_is_stored_and_called() {
    guest_fn! {
        fn filter(pointers: *mut ExceptionPointers) -> i32 {
            unsafe { (*(*pointers).record).code as i32 + 1 }
        }
    }
    // Other tests never reach the unhandled path, so the process-wide filter is free.
    unsafe {
        let mut rec = ExceptionRecord::new(41, 0, 0);
        let mut pointers = ExceptionPointers {
            record: &mut rec,
            context: null_mut(),
        };
        assert_eq!(SetUnhandledExceptionFilter(0), 0);
        assert_eq!(
            UnhandledExceptionFilter(&mut pointers),
            EXCEPTION_CONTINUE_SEARCH
        );
        assert_eq!(SetUnhandledExceptionFilter(filter as *const () as usize), 0);
        assert_eq!(UnhandledExceptionFilter(&mut pointers), 42);
        assert_eq!(SetUnhandledExceptionFilter(0), filter as *const () as usize);
        assert_eq!(
            UnhandledExceptionFilter(&mut pointers),
            EXCEPTION_CONTINUE_SEARCH
        );
    }
}
