//! Emulation of instructions the guest uses but Rosetta 2 does not translate.
//!
//! Called from the SIGILL handler with the faulting thread's register state.
//! Returns true when the instruction was emulated and `rip` advanced past it;
//! false leaves the context untouched (the caller then reports the fault).
//!
//! Known to raise SIGILL under Rosetta on this machine (spikes/rosetta_probe.c and the tests below):
//! adcx, adox, clwb, insertq, extrq, clzero, monitorx, mwaitx, rdpid, rdpru.
//! clflushopt translates fine; its encoding is handled here anyway in case another Rosetta build differs.
//!
//! Measured facts this relies on (see the tests): the general-purpose registers, rflags and the
//! XMM registers in the signal context are the live values at the faulting instruction, and edits
//! to them take effect when the handler returns. Each emulated instruction costs a full signal
//! round trip (about 16 us on this machine). The cache-line loops around CLZERO and CLWB, which
//! are hot (whole buffers, a line per iteration), are therefore run a whole loop per trap
//! (`fused_line_loop`); other hot sites may later need load-time patching.
//!
//! Semantics follow the AMD64 Architecture Programmer's Manual (vol. 3 and 4) and the Intel SDM.

use std::sync::atomic::{AtomicU64, Ordering};

use libc::{__darwin_x86_float_state64, __darwin_x86_thread_state64};

/// Number of instructions emulated so far (all threads). Tests use it to prove the handler ran.
pub static EMULATED: AtomicU64 = AtomicU64::new(0);

const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const OF: u64 = 1 << 11;

/// Architectural limit on instruction length.
const MAX_LEN: usize = 15;

pub unsafe fn emulate(
    ss: &mut __darwin_x86_thread_state64,
    fs: &mut __darwin_x86_float_state64,
) -> bool {
    let code = ss.__rip as usize as *const u8;
    match unsafe { decode_and_run(ss, fs, code) } {
        Some(len) => {
            ss.__rip = ss.__rip.wrapping_add(len as u64);
            EMULATED.fetch_add(1, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// Legacy prefixes and REX in front of the opcode.
#[derive(Default)]
struct Prefixes {
    /// 0x66 seen.
    opsize: bool,
    /// 0x67 seen.
    addr32: bool,
    /// Last of 0xF2/0xF3 seen, or 0.
    rep: u8,
    /// Last segment override seen, or 0.
    seg: u8,
    /// REX byte directly before the opcode, or 0.
    rex: u8,
    len: usize,
}

impl Prefixes {
    fn w(&self) -> bool {
        self.rex & 8 != 0
    }
    fn r(&self) -> u8 {
        (self.rex >> 2) & 1
    }
    fn x(&self) -> u8 {
        (self.rex >> 1) & 1
    }
    fn b(&self) -> u8 {
        self.rex & 1
    }
}

unsafe fn prefixes(code: *const u8) -> Option<Prefixes> {
    let mut p = Prefixes::default();
    loop {
        if p.len >= MAX_LEN {
            return None;
        }
        let b = unsafe { *code.add(p.len) };
        match b {
            0x66 => p.opsize = true,
            0x67 => p.addr32 = true,
            0xF2 | 0xF3 => p.rep = b,
            0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => p.seg = b,
            // LOCK is #UD on everything emulated here.
            0xF0 => return None,
            0x40..=0x4F => {
                p.rex = b;
                p.len += 1;
                continue;
            }
            _ => return Some(p),
        }
        // A REX prefix only counts when it directly precedes the opcode.
        p.rex = 0;
        p.len += 1;
    }
}

/// Decoded ModRM operand.
enum Rm {
    /// Register number 0..15 (REX.B applied).
    Reg(u8),
    Mem(Ea),
}

enum Ea {
    /// base + index*scale + disp; registers 0..15, scale as a shift count.
    Abs {
        base: Option<u8>,
        index: Option<(u8, u8)>,
        disp: i64,
    },
    /// Relative to the address of the next instruction.
    Rip { disp: i64 },
}

struct ModRm {
    md: u8,
    /// ModRM.reg with REX.R applied.
    reg: u8,
    rm: Rm,
    /// Bytes of ModRM + SIB + displacement.
    len: usize,
}

unsafe fn modrm(code: *const u8, p: &Prefixes) -> ModRm {
    let at = |i: usize| unsafe { *code.add(i) };
    let m = at(0);
    let md = m >> 6;
    let reg = ((m >> 3) & 7) | (p.r() << 3);
    let rm = m & 7;
    if md == 3 {
        return ModRm {
            md,
            reg,
            rm: Rm::Reg(rm | (p.b() << 3)),
            len: 1,
        };
    }
    let mut len = 1;
    let mut disp32 = md == 2;
    let ea_base;
    let mut index = None;
    let mut rip = false;
    if rm == 4 {
        let sib = at(1);
        len = 2;
        let idx = ((sib >> 3) & 7) | (p.x() << 3);
        if idx != 4 {
            index = Some((idx, sib >> 6));
        }
        let b = sib & 7;
        if b == 5 && md == 0 {
            ea_base = None;
            disp32 = true;
        } else {
            ea_base = Some(b | (p.b() << 3));
        }
    } else if rm == 5 && md == 0 {
        ea_base = None;
        rip = true;
        disp32 = true;
    } else {
        ea_base = Some(rm | (p.b() << 3));
    }
    let disp = if disp32 {
        let d = i32::from_le_bytes([at(len), at(len + 1), at(len + 2), at(len + 3)]) as i64;
        len += 4;
        d
    } else if md == 1 {
        let d = at(len) as i8 as i64;
        len += 1;
        d
    } else {
        0
    };
    let ea = if rip {
        Ea::Rip { disp }
    } else {
        Ea::Abs {
            base: ea_base,
            index,
            disp,
        }
    };
    ModRm {
        md,
        reg,
        rm: Rm::Mem(ea),
        len,
    }
}

fn gpr(ss: &mut __darwin_x86_thread_state64, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut ss.__rax,
        1 => &mut ss.__rcx,
        2 => &mut ss.__rdx,
        3 => &mut ss.__rbx,
        4 => &mut ss.__rsp,
        5 => &mut ss.__rbp,
        6 => &mut ss.__rsi,
        7 => &mut ss.__rdi,
        8 => &mut ss.__r8,
        9 => &mut ss.__r9,
        10 => &mut ss.__r10,
        11 => &mut ss.__r11,
        12 => &mut ss.__r12,
        13 => &mut ss.__r13,
        14 => &mut ss.__r14,
        _ => &mut ss.__r15,
    }
}

fn effective_address(
    ss: &mut __darwin_x86_thread_state64,
    ea: &Ea,
    next_rip: u64,
    addr32: bool,
) -> u64 {
    let a = match *ea {
        Ea::Rip { disp } => next_rip.wrapping_add(disp as u64),
        Ea::Abs { base, index, disp } => {
            let mut a = disp as u64;
            if let Some(b) = base {
                a = a.wrapping_add(*gpr(ss, b));
            }
            if let Some((i, s)) = index {
                a = a.wrapping_add(gpr(ss, i).wrapping_shl(s as u32));
            }
            a
        }
    };
    if addr32 { a & 0xFFFF_FFFF } else { a }
}

/// Pointer to the 16 bytes of XMM register `n` in the signal context.
fn xmm(fs: &mut __darwin_x86_float_state64, n: u8) -> *mut u64 {
    let base = &raw mut fs.__fpu_xmm0 as *mut u8;
    // __fpu_xmm0..15 are consecutive 16-byte fields.
    unsafe { base.add((n as usize & 15) * 16) as *mut u64 }
}

unsafe fn xmm_get(fs: &mut __darwin_x86_float_state64, n: u8, half: usize) -> u64 {
    unsafe { xmm(fs, n).add(half).read_unaligned() }
}

unsafe fn xmm_set_low(fs: &mut __darwin_x86_float_state64, n: u8, v: u64) {
    unsafe { xmm(fs, n).write_unaligned(v) }
}

/// SSE4a field descriptor: length 0 means 64; both taken modulo 64.
fn field(len: u64, idx: u64) -> (u64, u32) {
    let len = (len & 63) as u32;
    let mask = if len == 0 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    (mask, (idx & 63) as u32)
}

/// EXTRQ: dest[63:0] = (src >> idx) masked to len bits. Results for idx + len > 64 are undefined
/// on hardware; here bits shifted past 63 read as zero. dest[127:64] is left unchanged.
fn extrq(v: u64, len: u64, idx: u64) -> u64 {
    let (mask, idx) = field(len, idx);
    (v >> idx) & mask
}

/// INSERTQ: dest[idx+len-1:idx] = src[len-1:0]. Bits that would land past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u64, idx: u64) -> u64 {
    let (mask, idx) = field(len, idx);
    let m = mask << idx;
    (dst & !m) | ((src & mask) << idx)
}

/// Decode the instruction at `code`; if it is one we emulate, apply it and return its length.
/// Longest stretch one fused loop emulation covers, in cache lines (4 MiB); a longer loop
/// traps again at its head and continues from there.
const FUSE_LINES: u64 = 1 << 16;

/// Flags of `cmp a, b` (64-bit).
fn cmp_flags(a: u64, b: u64) -> u64 {
    let r = a.wrapping_sub(b);
    let mut f = 0;
    if a < b {
        f |= CF;
    }
    if r == 0 {
        f |= ZF;
    }
    if r >> 63 != 0 {
        f |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        f |= OF;
    }
    if (r as u8).count_ones() % 2 == 0 {
        f |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        f |= AF;
    }
    f
}

/// The cache-line loops compilers emit around CLZERO and CLWB:
///
/// ```text
/// head: clzero            (or clwb [R])
///       add  R, 0x40
///       cmp  R, L
///       jb   head         (or jbe)
/// ```
///
/// A trap per line makes such a loop thousands of times slower than the hardware (the
/// title flushes whole video planes this way), so when the instruction at `code`
/// (`op_len` bytes, working on the line at register `reg`) is the head of exactly this
/// loop, the loop is run here: up to `FUSE_LINES` iterations per trap, leaving the
/// registers, flags and memory as that many iterations leave them. Returns how far `rip`
/// moves: past the loop when it finished, 0 (still at the head) when iterations remain.
unsafe fn fused_line_loop(
    ss: &mut __darwin_x86_thread_state64,
    code: *const u8,
    op_len: usize,
    reg: u8,
    zero: bool,
) -> Option<usize> {
    let q = |i: usize| unsafe { *code.add(op_len + i) };
    // add R, 0x40: REX.W(+B) 83 /0 ib
    if q(0) & 0xFE != 0x48 || q(1) != 0x83 || q(2) & 0xF8 != 0xC0 || q(3) != 0x40 {
        return None;
    }
    if (q(2) & 7) | ((q(0) & 1) << 3) != reg {
        return None;
    }
    // cmp R, L: REX.W 39 /r (r/m, r) or REX.W 3B /r (r, r/m), register forms
    let (rex, m) = (q(4), q(6));
    if rex & 0xFA != 0x48 || m >> 6 != 3 {
        return None;
    }
    let (reg_field, rm_field) = (
        ((m >> 3) & 7) | ((rex & 4) << 1),
        (m & 7) | ((rex & 1) << 3),
    );
    let (first, limit) = match q(5) {
        0x39 => (rm_field, reg_field),
        0x3B => (reg_field, rm_field),
        _ => return None,
    };
    if first != reg || limit == reg {
        return None;
    }
    // jb / jbe back to the head
    let inclusive = match q(7) {
        0x72 => false,
        0x76 => true,
        _ => return None,
    };
    let total = op_len + 9;
    if (total as isize + q(8) as i8 as isize) != 0 {
        return None;
    }

    let r0 = *gpr(ss, reg);
    let l = *gpr(ss, limit);
    // Iterations the loop runs from here: at least one, then while R < L (or R <= L).
    let n = if inclusive {
        if l < r0 { 1 } else { (l - r0) / 64 + 1 }
    } else if l <= r0 {
        1
    } else {
        (l - r0).checked_add(63)? / 64
    };
    let run = n.min(FUSE_LINES);
    let end = r0.checked_add(run.checked_mul(64)?)?;
    if zero {
        // Each iteration clears the line containing R; R moves a line at a time.
        unsafe { std::ptr::write_bytes((r0 & !63) as usize as *mut u8, 0, (run * 64) as usize) };
    }
    *gpr(ss, reg) = end;
    ss.__rflags = (ss.__rflags & !(CF | PF | AF | ZF | SF | OF)) | cmp_flags(end, l);
    Some(if run == n { total } else { 0 })
}

unsafe fn decode_and_run(
    ss: &mut __darwin_x86_thread_state64,
    fs: &mut __darwin_x86_float_state64,
    code: *const u8,
) -> Option<usize> {
    let p = unsafe { prefixes(code) }?;
    let at = |i: usize| unsafe { *code.add(i) };
    let op = p.len;
    if at(op) != 0x0F {
        return None;
    }
    match at(op + 1) {
        // ADCX / ADOX: 66|F3 [REX] 0F 38 F6 /r
        0x38 if at(op + 2) == 0xF6 => {
            let ox = match p.rep {
                0xF3 => true,
                0 if p.opsize => false,
                _ => return None,
            };
            let m = unsafe { modrm(code.add(op + 3), &p) };
            let len = op + 3 + m.len;
            if len > MAX_LEN {
                return None;
            }
            let src = match m.rm {
                Rm::Reg(r) => *gpr(ss, r),
                Rm::Mem(ref ea) => {
                    // fs:/gs: would need the guest segment bases; not expected with these instructions.
                    if p.seg == 0x64 || p.seg == 0x65 {
                        return None;
                    }
                    let next_rip = ss.__rip.wrapping_add(len as u64);
                    let a = effective_address(ss, ea, next_rip, p.addr32);
                    if p.w() {
                        unsafe { (a as usize as *const u64).read_unaligned() }
                    } else {
                        unsafe { (a as usize as *const u32).read_unaligned() as u64 }
                    }
                }
            };
            let bit = if ox { OF } else { CF };
            let cin = (ss.__rflags & bit != 0) as u64;
            let dst = gpr(ss, m.reg);
            let (res, cout) = if p.w() {
                let (s1, c1) = dst.overflowing_add(src);
                let (s2, c2) = s1.overflowing_add(cin);
                (s2, c1 | c2)
            } else {
                let sum = (*dst as u32 as u64) + (src as u32 as u64) + cin;
                (sum & 0xFFFF_FFFF, sum >> 32 != 0)
            };
            *dst = res;
            ss.__rflags = (ss.__rflags & !bit) | if cout { bit } else { 0 };
            Some(len)
        }
        // CLWB m8 (66 0F AE /6) and CLFLUSHOPT m8 (66 0F AE /7): no architectural effect.
        0xAE if p.opsize && p.rep == 0 => {
            let m = unsafe { modrm(code.add(op + 2), &p) };
            let len = op + 2 + m.len;
            // mod == 3 encodes other instructions (TPAUSE and friends).
            if m.md == 3 || !(m.reg & 7 == 6 || m.reg & 7 == 7) || len > MAX_LEN {
                return None;
            }
            // `clwb [R]` at the head of a line loop: run the loop (nothing to do per line).
            if let Rm::Mem(Ea::Abs {
                base: Some(b),
                index: None,
                disp: 0,
            }) = m.rm
                && p.seg == 0
                && !p.addr32
                && let Some(moved) = unsafe { fused_line_loop(ss, code, len, b, false) }
            {
                return Some(moved);
            }
            Some(len)
        }
        // SSE4a EXTRQ xmm, imm8, imm8 (66 0F 78 /0 ib ib) / INSERTQ xmm, xmm, imm8, imm8 (F2 0F 78 /r ib ib)
        // and the register-controlled forms EXTRQ (66 0F 79 /r) / INSERTQ (F2 0F 79 /r).
        o @ (0x78 | 0x79) => {
            let insert = match p.rep {
                0xF2 => true,
                0 if p.opsize => false,
                _ => return None,
            };
            let m = unsafe { modrm(code.add(op + 2), &p) };
            let Rm::Reg(rm) = m.rm else { return None };
            let imm = o == 0x78;
            let len = op + 2 + m.len + if imm { 2 } else { 0 };
            if len > MAX_LEN {
                return None;
            }
            let i0 = op + 2 + m.len;
            match (insert, imm) {
                (false, true) => {
                    if m.reg & 7 != 0 {
                        return None;
                    }
                    let v = unsafe { xmm_get(fs, rm, 0) };
                    unsafe { xmm_set_low(fs, rm, extrq(v, at(i0) as u64, at(i0 + 1) as u64)) };
                }
                (false, false) => {
                    let ctl = unsafe { xmm_get(fs, rm, 0) };
                    let v = unsafe { xmm_get(fs, m.reg, 0) };
                    unsafe { xmm_set_low(fs, m.reg, extrq(v, ctl, ctl >> 8)) };
                }
                (true, true) => {
                    let s = unsafe { xmm_get(fs, rm, 0) };
                    let d = unsafe { xmm_get(fs, m.reg, 0) };
                    unsafe {
                        xmm_set_low(fs, m.reg, insertq(d, s, at(i0) as u64, at(i0 + 1) as u64))
                    };
                }
                (true, false) => {
                    let s = unsafe { xmm_get(fs, rm, 0) };
                    let ctl = unsafe { xmm_get(fs, rm, 1) };
                    let d = unsafe { xmm_get(fs, m.reg, 0) };
                    unsafe { xmm_set_low(fs, m.reg, insertq(d, s, ctl, ctl >> 8)) };
                }
            }
            Some(len)
        }
        // RDPID r64: F3 [REX] 0F C7 /7 (register form). Returns TSC_AUX, which Windows loads with
        // the processor number; we report a stable per-thread processor in 0..LOGICAL_PROCESSORS.
        0xC7 if p.rep == 0xF3 => {
            let m = unsafe { modrm(code.add(op + 2), &p) };
            let len = op + 2 + m.len;
            let Rm::Reg(rm) = m.rm else { return None };
            if m.reg & 7 != 7 || len > MAX_LEN {
                return None;
            }
            *gpr(ss, rm) =
                (crate::teb::current_thread_id() % crate::teb::logical_processors()) as u64;
            Some(len)
        }
        0x01 if p.rep == 0 => {
            let len = op + 3;
            match at(op + 2) {
                // CLZERO: zero the 64-byte line containing ds:rAX.
                0xFC => {
                    if p.seg == 0x64 || p.seg == 0x65 {
                        return None;
                    }
                    if !p.addr32
                        && p.seg == 0
                        && let Some(moved) = unsafe { fused_line_loop(ss, code, len, 0, true) }
                    {
                        return Some(moved);
                    }
                    let a = if p.addr32 {
                        ss.__rax & 0xFFFF_FFFF
                    } else {
                        ss.__rax
                    };
                    unsafe { std::ptr::write_bytes((a & !63) as usize as *mut u8, 0, 64) };
                }
                // MONITORX: arming the address monitor has no observable effect for us.
                0xFA => {}
                // MWAITX: wake-up on a store to the monitored line cannot be detected, so wait a
                // short bounded time. ECX bit 1 enables the EBX timeout (in TSC ticks).
                0xFB => {
                    let short = ss.__rcx & 2 != 0 && (ss.__rbx as u32) < 4096;
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                    if !short {
                        unsafe { libc::sched_yield() };
                    }
                }
                // RDPRU: ECX=0 MPERF, ECX=1 APERF into EDX:EAX, CF=1; other ECX values return 0
                // with CF=0. OF, SF, ZF, AF, PF are cleared. Both counters tick with the TSC here,
                // so APERF/MPERF reads as nominal frequency.
                0xFD => {
                    let ok = (ss.__rcx as u32) < 2;
                    let v = if ok {
                        unsafe { core::arch::x86_64::_rdtsc() }
                    } else {
                        0
                    };
                    ss.__rax = v & 0xFFFF_FFFF;
                    ss.__rdx = v >> 32;
                    ss.__rflags =
                        (ss.__rflags & !(CF | PF | AF | ZF | SF | OF)) | if ok { CF } else { 0 };
                }
                _ => return None,
            }
            Some(len)
        }
        _ => None,
    }
}

/// Tests that execute trapping instructions and read `EMULATED` take this lock (with the
/// fault handler installed), in this module and in `patch`.
#[cfg(test)]
pub(crate) fn test_serial() -> std::sync::MutexGuard<'static, ()> {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    INSTALL.call_once(crate::crash::install);
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    //! Every test executes real machine code from a fresh RX page with the SIGILL handler
    //! installed, and checks through `EMULATED` that the handler actually emulated it.
    //! Instruction encodings were produced with llvm-mc (`-show-encoding`), not by our decoder.
    use super::*;
    use std::sync::{Mutex, MutexGuard, Once};

    fn setup() -> MutexGuard<'static, ()> {
        super::test_serial()
    }

    fn emulated() -> u64 {
        EMULATED.load(Ordering::SeqCst)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            // xorshift64*
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Random operand, biased towards carry edge cases.
        fn operand(&mut self) -> u64 {
            const EDGE: [u64; 8] = [
                0,
                1,
                u64::MAX,
                u64::MAX - 1,
                0xFFFF_FFFF,
                0x1_0000_0000,
                0x8000_0000_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
            ];
            let r = self.next();
            if r % 4 == 0 {
                EDGE[(r >> 8) as usize % 8]
            } else {
                self.next()
            }
        }
    }

    /// Register file loaded before and stored after the instruction under test.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Ctx {
        gpr: [u64; 16],
        flags: u64,
        xmm: [[u64; 2]; 16],
        saved_rsp: u64,
    }
    const OFF_FLAGS: i32 = 128;
    const OFF_XMM: i32 = 136;
    const OFF_SAVED_RSP: i32 = 392;
    const ARITH: u64 = CF | PF | AF | ZF | SF | OF;
    const RSP: usize = 4;

    struct Snip {
        page: *mut u8,
        ctx: *mut Ctx,
        insn_off: usize,
        insn_len: usize,
    }

    fn ld64(c: &mut Vec<u8>, reg: u8, off: i32) {
        c.extend([0x48 | ((reg >> 3) << 2), 0x8B, 0x80 | ((reg & 7) << 3)]);
        c.extend(off.to_le_bytes());
    }
    fn st64(c: &mut Vec<u8>, reg: u8, off: i32) {
        c.extend([0x48 | ((reg >> 3) << 2), 0x89, 0x80 | ((reg & 7) << 3)]);
        c.extend(off.to_le_bytes());
    }
    fn xmm_mov(c: &mut Vec<u8>, x: u8, off: i32, store: bool) {
        if x >= 8 {
            c.push(0x44);
        }
        c.extend([0x0F, if store { 0x11 } else { 0x10 }, 0x80 | ((x & 7) << 3)]);
        c.extend(off.to_le_bytes());
    }

    /// Build a snippet: load all GPRs, rflags and XMM registers from a context block, run `insn`,
    /// store them back. `data` is written into the page (before it becomes RX) at the given offsets.
    fn build_with(insn: &[u8], data: impl FnOnce(usize) -> Vec<(usize, Vec<u8>)>) -> Snip {
        let ctx = Box::into_raw(Box::new(Ctx {
            gpr: [0; 16],
            flags: 0,
            xmm: [[0; 2]; 16],
            saved_rsp: 0,
        }));
        let b = (ctx as u64).to_le_bytes();
        let mut c = Vec::new();
        c.extend([0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]); // push rbx,rbp,r12..r15
        c.extend([0x48, 0xB8]); // movabs rax, ctx
        c.extend(b);
        st64(&mut c, 4, OFF_SAVED_RSP);
        for x in 0..16 {
            xmm_mov(&mut c, x, OFF_XMM + 16 * x as i32, false);
        }
        ld64(&mut c, 4, 8 * RSP as i32);
        c.extend([0xFF, 0xB0]); // push qword [rax+flags]
        c.extend(OFF_FLAGS.to_le_bytes());
        c.push(0x9D); // popfq
        for r in 1..16u8 {
            if r as usize != RSP {
                ld64(&mut c, r, 8 * r as i32);
            }
        }
        c.extend([0x48, 0x8B, 0x00]); // mov rax, [rax]
        let insn_off = c.len();
        c.extend(insn);
        c.push(0x9C); // pushfq
        c.extend([0x48, 0xA3]); // mov [ctx], rax
        c.extend(b);
        c.extend([0x48, 0xB8]); // movabs rax, ctx
        c.extend(b);
        c.extend([0x8F, 0x80]); // pop qword [rax+flags]
        c.extend(OFF_FLAGS.to_le_bytes());
        for r in 1..16u8 {
            st64(&mut c, r, 8 * r as i32);
        }
        for x in 0..16 {
            xmm_mov(&mut c, x, OFF_XMM + 16 * x as i32, true);
        }
        ld64(&mut c, 4, OFF_SAVED_RSP);
        c.extend([
            0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3,
        ]);
        unsafe {
            let page = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            ) as *mut u8;
            assert_ne!(page as *mut libc::c_void, libc::MAP_FAILED);
            std::ptr::write_bytes(page, 0xCC, 4096);
            std::ptr::copy_nonoverlapping(c.as_ptr(), page, c.len());
            for (off, bytes) in data(insn_off) {
                assert!(
                    off >= c.len() && off + bytes.len() <= 4096,
                    "data overlaps code"
                );
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), page.add(off), bytes.len());
            }
            assert_eq!(
                libc::mprotect(page as *mut _, 4096, libc::PROT_READ | libc::PROT_EXEC),
                0
            );
            // Pages are never unmapped or rewritten: Rosetta caches translations by address.
            Snip {
                page,
                ctx,
                insn_off,
                insn_len: insn.len(),
            }
        }
    }

    fn build(insn: &[u8]) -> Snip {
        build_with(insn, |_| Vec::new())
    }

    fn run(s: &Snip, input: &Ctx) -> Ctx {
        unsafe {
            *s.ctx = *input;
            (*s.ctx).saved_rsp = 0;
            let f: extern "sysv64" fn() = std::mem::transmute(s.page);
            f();
            let mut out = *s.ctx;
            out.saved_rsp = 0;
            out
        }
    }

    /// 128 KiB scratch area: stack top at +64 KiB, data at +68 KiB.
    struct Scratch(Box<[u8]>);
    impl Scratch {
        fn new() -> Self {
            Scratch(vec![0u8; 128 << 10].into_boxed_slice())
        }
        fn stack(&self) -> u64 {
            self.0.as_ptr() as u64 + (64 << 10)
        }
        fn data(&mut self) -> *mut u8 {
            unsafe { self.0.as_mut_ptr().add(68 << 10) }
        }
    }

    fn random_ctx(rng: &mut Rng, scratch: &Scratch) -> Ctx {
        let mut c = Ctx {
            gpr: [0; 16],
            flags: 0x202 | (rng.next() & ARITH),
            xmm: [[0; 2]; 16],
            saved_rsp: 0,
        };
        for r in 0..16 {
            c.gpr[r] = rng.operand();
        }
        for x in 0..16 {
            c.xmm[x] = [rng.next(), rng.next()];
        }
        c.gpr[RSP] = scratch.stack();
        c
    }

    fn check_flags(out: &Ctx, input: &Ctx, expect_arith: u64, what: &str) {
        assert_eq!(
            out.flags & ARITH,
            expect_arith,
            "{what}: flags in {:#x} out {:#x}",
            input.flags,
            out.flags
        );
    }

    // ---------------------------------------------------------------- ADCX / ADOX

    #[derive(Clone, Copy)]
    enum Src {
        Reg(usize),
        /// Set up registers so that the operand address equals `t` (`r` is a random value).
        Mem(fn(&mut [u64; 16], u64, u64)),
        /// RIP-relative with this displacement.
        Rip(i64),
    }

    struct Adx {
        name: &'static str,
        bytes: &'static [u8],
        ox: bool,
        wide: bool,
        dst: usize,
        src: Src,
    }

    fn expect_adx(c: &Adx, input: &Ctx, src: u64) -> Ctx {
        let bit = if c.ox { OF } else { CF };
        let cin = (input.flags & bit != 0) as u128;
        let d = input.gpr[c.dst];
        let (res, cout) = if c.wide {
            let s = d as u128 + src as u128 + cin;
            (s as u64, s >> 64 != 0)
        } else {
            let s = (d as u32) as u128 + (src as u32) as u128 + cin;
            (s as u32 as u64, s >> 32 != 0)
        };
        let mut e = *input;
        e.gpr[c.dst] = res;
        e.flags = (input.flags & !bit) | if cout { bit } else { 0 };
        e
    }

    fn adx_cases() -> Vec<Adx> {
        use Src::*;
        vec![
            Adx {
                name: "adcx eax,ecx",
                bytes: &[0x66, 0x0f, 0x38, 0xf6, 0xc1],
                ox: false,
                wide: false,
                dst: 0,
                src: Reg(1),
            },
            Adx {
                name: "adcx rax,rcx",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1],
                ox: false,
                wide: true,
                dst: 0,
                src: Reg(1),
            },
            Adx {
                name: "adcx r9,r14",
                bytes: &[0x66, 0x4d, 0x0f, 0x38, 0xf6, 0xce],
                ox: false,
                wide: true,
                dst: 9,
                src: Reg(14),
            },
            Adx {
                name: "adcx r15d,eax",
                bytes: &[0x66, 0x44, 0x0f, 0x38, 0xf6, 0xf8],
                ox: false,
                wide: false,
                dst: 15,
                src: Reg(0),
            },
            Adx {
                name: "adcx rbx,rbx",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xdb],
                ox: false,
                wide: true,
                dst: 3,
                src: Reg(3),
            },
            Adx {
                name: "adox r8,rdx",
                bytes: &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0xc2],
                ox: true,
                wide: true,
                dst: 8,
                src: Reg(2),
            },
            Adx {
                name: "adox eax,r11d",
                bytes: &[0xf3, 0x41, 0x0f, 0x38, 0xf6, 0xc3],
                ox: true,
                wide: false,
                dst: 0,
                src: Reg(11),
            },
            Adx {
                name: "adox r13,r13",
                bytes: &[0xf3, 0x4d, 0x0f, 0x38, 0xf6, 0xed],
                ox: true,
                wide: true,
                dst: 13,
                src: Reg(13),
            },
            // Prefix handling: repeated legacy prefixes, and a REX that does not directly precede
            // the opcode (ignored, so this is the 32-bit form).
            Adx {
                name: "66 66 adcx rax,rcx",
                bytes: &[0x66, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1],
                ox: false,
                wide: true,
                dst: 0,
                src: Reg(1),
            },
            Adx {
                name: "REX 66 adcx eax,ecx",
                bytes: &[0x48, 0x66, 0x0f, 0x38, 0xf6, 0xc1],
                ox: false,
                wide: false,
                dst: 0,
                src: Reg(1),
            },
            Adx {
                name: "66 F3 adox rax,rcx",
                bytes: &[0x66, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc1],
                ox: true,
                wide: true,
                dst: 0,
                src: Reg(1),
            },
            // Memory operands.
            Adx {
                name: "adcx rax,[rbx]",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adcx rax,[rsi+rdi*4+0x10]",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x44, 0xbe, 0x10],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, r| {
                    g[7] = r;
                    g[6] = t.wrapping_sub(r.wrapping_mul(4)).wrapping_sub(0x10);
                }),
            },
            Adx {
                name: "adcx rax,[r12+0x1000]",
                bytes: &[
                    0x66, 0x49, 0x0f, 0x38, 0xf6, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00,
                ],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[12] = t.wrapping_sub(0x1000)),
            },
            Adx {
                name: "adcx rax,[r13]",
                bytes: &[0x66, 0x49, 0x0f, 0x38, 0xf6, 0x45, 0x00],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[13] = t),
            },
            Adx {
                name: "adcx rax,[rbp+0x7f]",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x45, 0x7f],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[5] = t.wrapping_sub(0x7f)),
            },
            Adx {
                name: "adcx rax,[r8+r15*8-0x80]",
                bytes: &[0x66, 0x4b, 0x0f, 0x38, 0xf6, 0x44, 0xf8, 0x80],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, r| {
                    g[15] = r;
                    g[8] = t.wrapping_sub(r.wrapping_mul(8)).wrapping_add(0x80);
                }),
            },
            Adx {
                name: "adcx rax,[rsp+0x40]",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x44, 0x24, 0x40],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[RSP] = t - 0x40),
            },
            Adx {
                name: "adcx rax,[rip+0x7c0]",
                bytes: &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x05, 0xc0, 0x07, 0x00, 0x00],
                ox: false,
                wide: true,
                dst: 0,
                src: Rip(0x7c0),
            },
            Adx {
                name: "adcx rax,[r9*2+0x100]",
                bytes: &[
                    0x66, 0x4a, 0x0f, 0x38, 0xf6, 0x04, 0x4d, 0x00, 0x01, 0x00, 0x00,
                ],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[9] = (t - 0x100) / 2),
            },
            Adx {
                name: "adcx rax,[rax+r12*2+8]",
                bytes: &[0x66, 0x4a, 0x0f, 0x38, 0xf6, 0x44, 0x60, 0x08],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, r| {
                    g[12] = r;
                    g[0] = t.wrapping_sub(r.wrapping_mul(2)).wrapping_sub(8);
                }),
            },
            Adx {
                name: "adcx rax,ds:[rbx]",
                bytes: &[0x3e, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adcx rax,cs:ds:[rbx]",
                bytes: &[0x2e, 0x3e, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03],
                ox: false,
                wide: true,
                dst: 0,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adcx r10d,[rbx]",
                bytes: &[0x66, 0x44, 0x0f, 0x38, 0xf6, 0x13],
                ox: false,
                wide: false,
                dst: 10,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adcx r10d,[rsi+rdi*4+0x10]",
                bytes: &[0x66, 0x44, 0x0f, 0x38, 0xf6, 0x54, 0xbe, 0x10],
                ox: false,
                wide: false,
                dst: 10,
                src: Mem(|g, t, r| {
                    g[7] = r;
                    g[6] = t.wrapping_sub(r.wrapping_mul(4)).wrapping_sub(0x10);
                }),
            },
            Adx {
                name: "adcx r10d,[rip+0x7c0]",
                bytes: &[0x66, 0x44, 0x0f, 0x38, 0xf6, 0x15, 0xc0, 0x07, 0x00, 0x00],
                ox: false,
                wide: false,
                dst: 10,
                src: Rip(0x7c0),
            },
            Adx {
                name: "adcx r10d,[r12+0x1000]",
                bytes: &[
                    0x66, 0x45, 0x0f, 0x38, 0xf6, 0x94, 0x24, 0x00, 0x10, 0x00, 0x00,
                ],
                ox: false,
                wide: false,
                dst: 10,
                src: Mem(|g, t, _| g[12] = t.wrapping_sub(0x1000)),
            },
            Adx {
                name: "adox r14,[rbx]",
                bytes: &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x33],
                ox: true,
                wide: true,
                dst: 14,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adox r14,[rsi+rdi*4+0x10]",
                bytes: &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x74, 0xbe, 0x10],
                ox: true,
                wide: true,
                dst: 14,
                src: Mem(|g, t, r| {
                    g[7] = r;
                    g[6] = t.wrapping_sub(r.wrapping_mul(4)).wrapping_sub(0x10);
                }),
            },
            Adx {
                name: "adox r14,[rip+0x7c0]",
                bytes: &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x35, 0xc0, 0x07, 0x00, 0x00],
                ox: true,
                wide: true,
                dst: 14,
                src: Rip(0x7c0),
            },
            Adx {
                name: "adox r14,[r13]",
                bytes: &[0xf3, 0x4d, 0x0f, 0x38, 0xf6, 0x75, 0x00],
                ox: true,
                wide: true,
                dst: 14,
                src: Mem(|g, t, _| g[13] = t),
            },
            Adx {
                name: "adox ecx,[rbx]",
                bytes: &[0xf3, 0x0f, 0x38, 0xf6, 0x0b],
                ox: true,
                wide: false,
                dst: 1,
                src: Mem(|g, t, _| g[3] = t),
            },
            Adx {
                name: "adox ecx,[rsp+0x40]",
                bytes: &[0xf3, 0x0f, 0x38, 0xf6, 0x4c, 0x24, 0x40],
                ox: true,
                wide: false,
                dst: 1,
                src: Mem(|g, t, _| g[RSP] = t - 0x40),
            },
            Adx {
                name: "adox ecx,[r9*2+0x100]",
                bytes: &[
                    0xf3, 0x42, 0x0f, 0x38, 0xf6, 0x0c, 0x4d, 0x00, 0x01, 0x00, 0x00,
                ],
                ox: true,
                wide: false,
                dst: 1,
                src: Mem(|g, t, _| g[9] = (t - 0x100) / 2),
            },
        ]
    }

    #[test]
    fn insn_adcx_adox() {
        let _g = setup();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut scratch = Scratch::new();
        for c in adx_cases() {
            let before = emulated();
            let mut runs = 0u64;
            match c.src {
                Src::Rip(disp) => {
                    // The operand lives in the (read-only) code page, so use one page per value.
                    for _ in 0..12 {
                        let val = rng.operand();
                        let tail = rng.next();
                        let s = build_with(c.bytes, |off| {
                            let at = (off + c.bytes.len()) as i64 + disp;
                            vec![(
                                at as usize,
                                [val.to_le_bytes(), tail.to_le_bytes()].concat(),
                            )]
                        });
                        assert_eq!(
                            s.insn_off + s.insn_len + 0x7c0,
                            s.insn_off + c.bytes.len() + disp as usize
                        );
                        for i in 0..4 {
                            let mut input = random_ctx(&mut rng, &scratch);
                            input.flags = (input.flags & !(CF | OF))
                                | if i & 1 != 0 { CF } else { 0 }
                                | if i & 2 != 0 { OF } else { 0 };
                            let out = run(&s, &input);
                            let e = expect_adx(&c, &input, val);
                            assert_eq!(out.gpr, e.gpr, "{}", c.name);
                            check_flags(&out, &input, e.flags & ARITH, c.name);
                            runs += 1;
                        }
                    }
                }
                _ => {
                    let s = build(c.bytes);
                    for i in 0..256 {
                        let mut input = random_ctx(&mut rng, &scratch);
                        // Walk through every CF/OF carry-in combination; other flags random.
                        input.flags = (input.flags & !(CF | OF))
                            | if i & 1 != 0 { CF } else { 0 }
                            | if i & 2 != 0 { OF } else { 0 };
                        let src = match c.src {
                            Src::Reg(r) => input.gpr[r],
                            Src::Mem(place) => {
                                // Unaligned (even) target inside the data area; neighbours random.
                                let off = 64 + 2 * (rng.next() as usize % 64);
                                let base = scratch.data();
                                for k in 0..256 {
                                    unsafe { *base.add(k) = rng.next() as u8 };
                                }
                                let val = rng.operand();
                                unsafe { (base.add(off) as *mut u64).write_unaligned(val) };
                                let t = base as u64 + off as u64;
                                let r = rng.next();
                                place(&mut input.gpr, t, r);
                                val
                            }
                            Src::Rip(_) => unreachable!(),
                        };
                        let out = run(&s, &input);
                        let e = expect_adx(&c, &input, src);
                        assert_eq!(out.gpr, e.gpr, "{}: input {:x?}", c.name, input.gpr);
                        check_flags(&out, &input, e.flags & ARITH, c.name);
                        assert_eq!(out.xmm, input.xmm, "{}", c.name);
                        runs += 1;
                    }
                }
            }
            assert_eq!(
                emulated() - before,
                runs,
                "{}: handler not entered for every execution",
                c.name
            );
        }
    }

    // ---------------------------------------------------------------- CLWB / CLFLUSHOPT

    #[test]
    fn insn_clwb_lengths() {
        let _g = setup();
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let scratch = Scratch::new();
        let forms: &[(&str, &[u8])] = &[
            ("clwb [rax]", &[0x66, 0x0f, 0xae, 0x30]),
            ("clwb [rsp+8]", &[0x66, 0x0f, 0xae, 0x74, 0x24, 0x08]),
            (
                "clwb [r12+r13*8+0x12345678]",
                &[0x66, 0x43, 0x0f, 0xae, 0xb4, 0xec, 0x78, 0x56, 0x34, 0x12],
            ),
            (
                "clwb [rip+0x100]",
                &[0x66, 0x0f, 0xae, 0x35, 0x00, 0x01, 0x00, 0x00],
            ),
            ("clwb [rbp]", &[0x66, 0x0f, 0xae, 0x75, 0x00]),
            (
                "clwb [r13+0x80]",
                &[0x66, 0x41, 0x0f, 0xae, 0xb5, 0x80, 0x00, 0x00, 0x00],
            ),
        ];
        for (name, bytes) in forms {
            let s = build(bytes);
            let before = emulated();
            for _ in 0..8 {
                let input = random_ctx(&mut rng, &scratch);
                let out = run(&s, &input);
                assert_eq!(out, input, "{name}");
            }
            assert_eq!(emulated() - before, 8, "{name}");
        }
        // clflushopt is translated by Rosetta; it must run either way.
        let s = build(&[0x66, 0x0f, 0xae, 0x3c, 0x4b]);
        let mut input = random_ctx(&mut rng, &scratch);
        input.gpr[3] = scratch.stack();
        input.gpr[1] = 4;
        let before = emulated();
        assert_eq!(run(&s, &input), input);
        eprintln!("clflushopt faulted: {}", emulated() != before);
    }

    // ---------------------------------------------------------------- SSE4a

    fn ref_extract(src: u64, len: u32, idx: u32) -> u64 {
        let mut r = 0u64;
        for b in 0..len {
            if idx + b < 64 && (src >> (idx + b)) & 1 == 1 {
                r |= 1 << b;
            }
        }
        r
    }

    fn ref_insert(dst: u64, src: u64, len: u32, idx: u32) -> u64 {
        let mut r = dst;
        for b in 0..len {
            if idx + b < 64 {
                let bit = (src >> b) & 1;
                r = (r & !(1u64 << (idx + b))) | (bit << (idx + b));
            }
        }
        r
    }

    /// Random (length field, index) with the effective length (0 means 64) + index <= 64.
    fn defined_field(rng: &mut Rng) -> (u8, u8) {
        loop {
            let l = (rng.next() % 64) as u8;
            let i = (rng.next() % 64) as u8;
            let eff = if l == 0 { 64 } else { l as u32 };
            if eff + i as u32 <= 64 {
                return (l, i);
            }
        }
    }

    fn eff(l: u64) -> u32 {
        if l & 63 == 0 { 64 } else { (l & 63) as u32 }
    }

    #[test]
    fn insn_sse4a() {
        let _g = setup();
        let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
        let scratch = Scratch::new();
        // (name, encoding with placeholder immediates, insert?, dest xmm, src xmm)
        let imm_forms: &[(&str, &[u8], bool, usize, usize)] = &[
            (
                "extrq xmm0,i,i",
                &[0x66, 0x0f, 0x78, 0xc0, 0x05, 0x03],
                false,
                0,
                0,
            ),
            (
                "extrq xmm9,i,i",
                &[0x66, 0x41, 0x0f, 0x78, 0xc1, 0x00, 0x00],
                false,
                9,
                9,
            ),
            (
                "insertq xmm0,xmm1,i,i",
                &[0xf2, 0x0f, 0x78, 0xc1, 0x07, 0x09],
                true,
                0,
                1,
            ),
            (
                "insertq xmm8,xmm15,i,i",
                &[0xf2, 0x45, 0x0f, 0x78, 0xc7, 0x00, 0x00],
                true,
                8,
                15,
            ),
        ];
        for &(name, enc, insert, d, sx) in imm_forms {
            let before = emulated();
            let mut runs = 0;
            for k in 0..24 {
                let (l, i) = if k == 0 {
                    (0, 0)
                } else if k == 1 {
                    (enc[enc.len() - 2], enc[enc.len() - 1])
                } else {
                    defined_field(&mut rng)
                };
                // Garbage in the unused immediate bits must be ignored.
                let (lb, ib) = if k > 1 {
                    (l | (rng.next() as u8 & 0xC0), i | (rng.next() as u8 & 0xC0))
                } else {
                    (l, i)
                };
                let mut bytes = enc.to_vec();
                let n = bytes.len();
                bytes[n - 2] = lb;
                bytes[n - 1] = ib;
                let s = build(&bytes);
                for _ in 0..6 {
                    let input = random_ctx(&mut rng, &scratch);
                    let out = run(&s, &input);
                    let mut e = input;
                    e.xmm[d][0] = if insert {
                        ref_insert(input.xmm[d][0], input.xmm[sx][0], eff(l as u64), i as u32)
                    } else {
                        ref_extract(input.xmm[d][0], eff(l as u64), i as u32)
                    };
                    assert_eq!(out, e, "{name} len={l} idx={i}");
                    runs += 1;
                }
            }
            assert_eq!(emulated() - before, runs, "{name}");
        }
        // Register-controlled forms: (name, encoding, insert?, dest, src/control)
        let reg_forms: &[(&str, &[u8], bool, usize, usize)] = &[
            ("extrq xmm2,xmm3", &[0x66, 0x0f, 0x79, 0xd3], false, 2, 3),
            (
                "extrq xmm12,xmm1",
                &[0x66, 0x44, 0x0f, 0x79, 0xe1],
                false,
                12,
                1,
            ),
            ("insertq xmm1,xmm2", &[0xf2, 0x0f, 0x79, 0xca], true, 1, 2),
            (
                "insertq xmm11,xmm3",
                &[0xf2, 0x44, 0x0f, 0x79, 0xdb],
                true,
                11,
                3,
            ),
        ];
        for &(name, enc, insert, d, sx) in reg_forms {
            let s = build(enc);
            let before = emulated();
            for _ in 0..200 {
                let mut input = random_ctx(&mut rng, &scratch);
                let (l, i) = defined_field(&mut rng);
                // Control fields with garbage in every bit the instruction ignores.
                let ctl = (rng.next() & !0x3F3F) | l as u64 | ((i as u64) << 8);
                if insert {
                    input.xmm[sx][1] = ctl;
                } else {
                    input.xmm[sx][0] = ctl;
                }
                let out = run(&s, &input);
                let mut e = input;
                e.xmm[d][0] = if insert {
                    ref_insert(input.xmm[d][0], input.xmm[sx][0], eff(l as u64), i as u32)
                } else {
                    ref_extract(input.xmm[d][0], eff(l as u64), i as u32)
                };
                assert_eq!(out, e, "{name} len={l} idx={i}");
            }
            assert_eq!(emulated() - before, 200, "{name}");
        }
        // Undefined field (len + idx > 64): only dest[63:0] may change, nothing may crash.
        let s = build(&[0xf2, 0x0f, 0x78, 0xc1, 40, 40]);
        let input = random_ctx(&mut rng, &scratch);
        let mut out = run(&s, &input);
        out.xmm[0][0] = input.xmm[0][0];
        assert_eq!(out, input);
    }

    // ---------------------------------------------------------------- CLZERO / MONITORX / MWAITX

    #[test]
    fn insn_clzero() {
        let _g = setup();
        let mut rng = Rng(42);
        let mut scratch = Scratch::new();
        let s = build(&[0x0f, 0x01, 0xfc]);
        let before = emulated();
        for _ in 0..64 {
            let base = scratch.data();
            unsafe { std::ptr::write_bytes(base, 0xAA, 512) };
            let mut input = random_ctx(&mut rng, &scratch);
            let a = base as u64 + 64 + rng.next() % 384;
            input.gpr[0] = a;
            let out = run(&s, &input);
            assert_eq!(out, input);
            let line = (a & !63) - base as u64;
            for k in 0..512u64 {
                let v = unsafe { *base.add(k as usize) };
                let inside = k >= line && k < line + 64;
                assert_eq!(v, if inside { 0 } else { 0xAA }, "rax={a:#x} byte {k}");
            }
        }
        assert_eq!(emulated() - before, 64);
    }

    /// `op; add R,0x40; cmp R,L; jcc head` with the given encodings.
    fn line_loop(op: &[u8], add: [u8; 4], cmp: [u8; 3], jcc: u8) -> Vec<u8> {
        let mut c = op.to_vec();
        c.extend(add);
        c.extend(cmp);
        let len = c.len() + 2;
        c.extend([jcc, (-(len as i8)) as u8]);
        c
    }

    /// The loops as the title has them, against the same loop with a NOP for the trapping
    /// instruction (which the processor runs natively): registers and flags must come out
    /// the same, memory as the instruction defines, with one trap for the whole loop.
    #[test]
    fn insn_line_loops_run_whole() {
        let _g = setup();
        let mut rng = Rng(7);
        let mut scratch = Scratch::new();
        const NOP3: [u8; 3] = [0x0f, 0x1f, 0x00];
        const NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];
        const NOP5: [u8; 5] = [0x0f, 0x1f, 0x44, 0x00, 0x00];
        struct Case {
            name: &'static str,
            op: &'static [u8],
            nop: &'static [u8],
            add: [u8; 4],
            cmp: [u8; 3],
            jcc: u8,
            reg: usize,
            limit: usize,
            zero: bool,
        }
        let cases = [
            // clzero; add rax,0x40; cmp rax,r8; jb   (game+0x4e8aad0)
            Case {
                name: "clzero/r8",
                op: &[0x0f, 0x01, 0xfc],
                nop: &NOP3,
                add: [0x48, 0x83, 0xc0, 0x40],
                cmp: [0x4c, 0x39, 0xc0],
                jcc: 0x72,
                reg: 0,
                limit: 8,
                zero: true,
            },
            // clzero; add rax,0x40; cmp rax,rdx; jb
            Case {
                name: "clzero/rdx",
                op: &[0x0f, 0x01, 0xfc],
                nop: &NOP3,
                add: [0x48, 0x83, 0xc0, 0x40],
                cmp: [0x48, 0x39, 0xd0],
                jcc: 0x72,
                reg: 0,
                limit: 2,
                zero: true,
            },
            // clwb [rax]; add rax,0x40; cmp rax,rcx; jbe   (game+0x532f1b0)
            Case {
                name: "clwb/rax",
                op: &[0x66, 0x0f, 0xae, 0x30],
                nop: &NOP4,
                add: [0x48, 0x83, 0xc0, 0x40],
                cmp: [0x48, 0x39, 0xc8],
                jcc: 0x76,
                reg: 0,
                limit: 1,
                zero: false,
            },
            // clwb [r9]; add r9,0x40; cmp r9,rax; jbe
            Case {
                name: "clwb/r9",
                op: &[0x66, 0x41, 0x0f, 0xae, 0x31],
                nop: &NOP5,
                add: [0x49, 0x83, 0xc1, 0x40],
                cmp: [0x49, 0x39, 0xc1],
                jcc: 0x76,
                reg: 9,
                limit: 0,
                zero: false,
            },
            // clwb [r8]; add r8,0x40; cmp r8,r9 (3B form); jbe
            Case {
                name: "clwb/r8 3B",
                op: &[0x66, 0x41, 0x0f, 0xae, 0x30],
                nop: &NOP5,
                add: [0x49, 0x83, 0xc0, 0x40],
                cmp: [0x4d, 0x3b, 0xc1],
                jcc: 0x76,
                reg: 8,
                limit: 9,
                zero: false,
            },
        ];
        for c in &cases {
            let s = build(&line_loop(c.op, c.add, c.cmp, c.jcc));
            let reference = build(&line_loop(c.nop, c.add, c.cmp, c.jcc));
            // Lengths in bytes from the start register to the limit: one line, exact
            // multiples, ragged ends, a limit at or below the start (the loop still runs once).
            for (i, span) in [1i64, 63, 64, 65, 128, 1000, 4096, 4097, 0, -64, -1]
                .into_iter()
                .enumerate()
            {
                let base = scratch.data();
                unsafe { std::ptr::write_bytes(base, 0xAA, 8192) };
                let mut input = random_ctx(&mut rng, &scratch);
                let start = base as u64 + 1024 + if i % 2 == 0 { 0 } else { rng.next() % 64 };
                input.gpr[c.reg] = start;
                input.gpr[c.limit] = start.wrapping_add(span as u64);
                let expect = run(&reference, &input);
                unsafe { std::ptr::write_bytes(base, 0xAA, 8192) };
                let before = emulated();
                let out = run(&s, &input);
                assert_eq!(emulated() - before, 1, "{} span {span}: traps", c.name);
                assert_eq!(out, expect, "{} span {span}: registers and flags", c.name);
                let lines = (expect.gpr[c.reg] - start) / 64;
                let first = (start & !63) - base as u64;
                for k in 0..8192u64 {
                    let v = unsafe { *base.add(k as usize) };
                    let cleared = c.zero && k >= first && k < first + lines * 64;
                    assert_eq!(
                        v,
                        if cleared { 0 } else { 0xAA },
                        "{} span {span}: byte {k}",
                        c.name
                    );
                }
            }
        }
    }

    /// Loops longer than one fused stretch continue with further traps and end the same.
    #[test]
    fn insn_line_loop_continues_past_one_stretch() {
        let _g = setup();
        let lines = FUSE_LINES * 2 + 3;
        let mut big = vec![0xAAu8; (lines as usize + 2) * 64];
        let base = (big.as_mut_ptr() as u64 + 63) & !63;
        let scratch = Scratch::new();
        let mut rng = Rng(11);
        let s = build(&line_loop(
            &[0x0f, 0x01, 0xfc],
            [0x48, 0x83, 0xc0, 0x40],
            [0x4c, 0x39, 0xc0],
            0x72,
        ));
        let mut input = random_ctx(&mut rng, &scratch);
        input.gpr[0] = base;
        input.gpr[8] = base + lines * 64;
        let before = emulated();
        let out = run(&s, &input);
        assert_eq!(emulated() - before, 3, "two full stretches and the rest");
        assert_eq!(out.gpr[0], base + lines * 64);
        assert_eq!(
            out.flags & ARITH,
            cmp_flags(base + lines * 64, base + lines * 64)
        );
        let off = (base - big.as_ptr() as u64) as usize;
        assert!(big[off..off + lines as usize * 64].iter().all(|&b| b == 0));
        assert!(
            big[..off].iter().all(|&b| b == 0xAA)
                && big[off + lines as usize * 64..].iter().all(|&b| b == 0xAA)
        );
    }

    /// What is not exactly the loop is emulated an instruction at a time, as before.
    #[test]
    fn insn_line_loop_needs_the_exact_shape() {
        let _g = setup();
        let mut rng = Rng(13);
        let mut scratch = Scratch::new();
        // add rax,0x7f instead of 0x40; jb back to the head.
        let odd_step = line_loop(
            &[0x0f, 0x01, 0xfc],
            [0x48, 0x83, 0xc0, 0x7f],
            [0x4c, 0x39, 0xc0],
            0x72,
        );
        // The branch does not go back to the instruction: jb +0 (falls through either way).
        let mut no_loop = line_loop(
            &[0x0f, 0x01, 0xfc],
            [0x48, 0x83, 0xc0, 0x40],
            [0x4c, 0x39, 0xc0],
            0x72,
        );
        *no_loop.last_mut().unwrap() = 0;
        // clwb [rax] but the loop advances rcx.
        let other_reg = line_loop(
            &[0x66, 0x0f, 0xae, 0x30],
            [0x48, 0x83, 0xc1, 0x40],
            [0x48, 0x39, 0xd1],
            0x76,
        );
        for (name, code, traps) in [
            ("odd step", odd_step, 2u64),
            ("no loop", no_loop, 1),
            ("other register", other_reg, 2),
        ] {
            let s = build(&code);
            let base = scratch.data();
            unsafe { std::ptr::write_bytes(base, 0xAA, 1024) };
            let mut input = random_ctx(&mut rng, &scratch);
            input.gpr[0] = base as u64 + 256;
            input.gpr[1] = base as u64 + 256;
            // Limits that make each loop body run `traps` times.
            input.gpr[8] = base as u64 + 256 + 0x80;
            input.gpr[2] = base as u64 + 256 + 0x40;
            let before = emulated();
            run(&s, &input);
            assert_eq!(emulated() - before, traps, "{name}");
        }
    }

    #[test]
    fn cmp_flags_match_the_processor() {
        let _g = setup();
        let mut rng = Rng(17);
        let scratch = Scratch::new();
        let s = build(&[0x4c, 0x39, 0xc0]); // cmp rax, r8
        for _ in 0..500 {
            let mut input = random_ctx(&mut rng, &scratch);
            if rng.next() % 5 == 0 {
                input.gpr[8] = input.gpr[0].wrapping_add(rng.next() % 3).wrapping_sub(1);
            }
            let out = run(&s, &input);
            assert_eq!(
                out.flags & ARITH,
                cmp_flags(input.gpr[0], input.gpr[8]),
                "cmp {:#x}, {:#x}",
                input.gpr[0],
                input.gpr[8]
            );
        }
    }

    #[test]
    fn insn_monitorx_mwaitx() {
        let _g = setup();
        let mut rng = Rng(7);
        let scratch = Scratch::new();
        let mon = build(&[0x0f, 0x01, 0xfa]);
        let wait = build(&[0x0f, 0x01, 0xfb]);
        let before = emulated();
        for k in 0..8u64 {
            let mut input = random_ctx(&mut rng, &scratch);
            input.gpr[0] = scratch.stack();
            input.gpr[1] = 0;
            input.gpr[2] = 0;
            assert_eq!(run(&mon, &input), input);
            input.gpr[1] = if k & 1 == 0 { 0 } else { 2 };
            input.gpr[3] = 100 + k * 10000;
            assert_eq!(run(&wait, &input), input);
        }
        assert_eq!(emulated() - before, 16);
    }

    // ---------------------------------------------------------------- RDPID / RDPRU

    #[test]
    fn insn_rdpid_rdpru() {
        let _g = setup();
        unsafe { crate::teb::setup_thread() };
        let mut rng = Rng(99);
        let scratch = Scratch::new();
        for (name, bytes, reg) in [
            ("rdpid rax", &[0xf3u8, 0x0f, 0xc7, 0xf8][..], 0usize),
            ("rdpid r10", &[0xf3, 0x41, 0x0f, 0xc7, 0xfa][..], 10),
        ] {
            let s = build(bytes);
            let before = emulated();
            let input = random_ctx(&mut rng, &scratch);
            let out = run(&s, &input);
            let mut e = input;
            e.gpr[reg] = out.gpr[reg];
            assert_eq!(out, e, "{name}");
            assert!(
                out.gpr[reg] < crate::teb::LOGICAL_PROCESSORS as u64,
                "{name}: {}",
                out.gpr[reg]
            );
            assert_eq!(run(&s, &input).gpr[reg], out.gpr[reg], "{name}: not stable");
            assert_eq!(emulated() - before, 2, "{name}");
        }
        let s = build(&[0x0f, 0x01, 0xfd]);
        let before = emulated();
        let mut last = [0u64; 2];
        for k in 0..12u64 {
            let mut input = random_ctx(&mut rng, &scratch);
            let sel = k % 3;
            input.gpr[1] = (rng.next() << 32) | sel;
            input.flags |= ARITH;
            let out = run(&s, &input);
            let v = (out.gpr[2] << 32) | out.gpr[0];
            assert!(out.gpr[0] >> 32 == 0 && out.gpr[2] >> 32 == 0);
            if sel < 2 {
                assert_eq!(out.flags & ARITH, CF, "rdpru ecx={sel}");
                assert!(v > last[sel as usize], "rdpru ecx={sel} not increasing");
                last[sel as usize] = v;
            } else {
                assert_eq!(out.flags & ARITH, 0);
                assert_eq!(v, 0);
            }
            let mut e = input;
            e.gpr[0] = out.gpr[0];
            e.gpr[2] = out.gpr[2];
            e.flags = out.flags;
            assert_eq!(out, e);
        }
        assert_eq!(emulated() - before, 12);
    }

    // ---------------------------------------------------------------- rejection (direct calls)

    #[test]
    fn insn_rejects_unknown() {
        // Holds the lock too: the accepted case below bumps EMULATED.
        let _g = setup();
        let cases: &[(&str, &[u8])] = &[
            ("gs: adcx", &[0x65, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03]),
            ("fs: adcx", &[0x64, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03]),
            ("F2 0F 38 F6", &[0xf2, 0x48, 0x0f, 0x38, 0xf6, 0xc1]),
            (
                "no mandatory prefix 0F 38 F6",
                &[0x48, 0x0f, 0x38, 0xf6, 0xc1],
            ),
            ("lock adcx", &[0xf0, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03]),
            ("tpause (66 0F AE /6 reg)", &[0x66, 0x0f, 0xae, 0xf0]),
            ("66 0F AE /5 mem", &[0x66, 0x0f, 0xae, 0x28]),
            ("extrq imm with reg!=0", &[0x66, 0x0f, 0x78, 0xc8, 1, 1]),
            ("insertq with memory operand", &[0xf2, 0x0f, 0x79, 0x08]),
            ("extrq without prefix", &[0x0f, 0x79, 0xc1]),
            ("rdpid memory form", &[0xf3, 0x0f, 0xc7, 0x38]),
            ("ud2", &[0x0f, 0x0b]),
            (
                "16 bytes",
                &[
                    0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x66, 0x48, 0x0f,
                    0x38, 0xf6, 0x03,
                ],
            ),
            ("15 prefixes", &[0x66; 16]),
        ];
        for (name, bytes) in cases {
            let mut buf = bytes.to_vec();
            buf.resize(32, 0);
            let mut ss: __darwin_x86_thread_state64 = unsafe { std::mem::zeroed() };
            let mut fs: __darwin_x86_float_state64 = unsafe { std::mem::zeroed() };
            ss.__rip = buf.as_ptr() as u64;
            ss.__rbx = buf.as_ptr() as u64;
            let before = ss.__rip;
            assert!(!unsafe { emulate(&mut ss, &mut fs) }, "{name} was accepted");
            assert_eq!(ss.__rip, before, "{name}");
        }
        // 15 bytes exactly is still legal.
        let mut buf = vec![0x2eu8; 9];
        buf.extend([0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03]);
        assert_eq!(buf.len(), 15);
        let v = 5u64;
        let mut ss: __darwin_x86_thread_state64 = unsafe { std::mem::zeroed() };
        let mut fs: __darwin_x86_float_state64 = unsafe { std::mem::zeroed() };
        ss.__rip = buf.as_ptr() as u64;
        ss.__rbx = &v as *const u64 as u64;
        ss.__rax = 1;
        ss.__rflags = CF;
        assert!(unsafe { emulate(&mut ss, &mut fs) });
        assert_eq!(
            (ss.__rax, ss.__rflags, ss.__rip - buf.as_ptr() as u64),
            (7, 0, 15)
        );
    }

    // ---------------------------------------------------------------- cost

    #[test]
    fn insn_roundtrip_cost() {
        let _g = setup();
        const N: u32 = 20_000;
        // mov ecx, N; L: adcx rax, rdx; dec ecx; jnz L
        let mut code = vec![0xB9];
        code.extend(N.to_le_bytes());
        code.extend([0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc2, 0xFF, 0xC9, 0x75, 0xF6]);
        let s = build(&code);
        let scratch = Scratch::new();
        let mut input = random_ctx(&mut Rng(3), &scratch);
        input.gpr[0] = 0;
        input.gpr[2] = 1;
        input.flags &= !CF;
        let before = emulated();
        let t = std::time::Instant::now();
        let out = run(&s, &input);
        let ns = t.elapsed().as_nanos() as f64 / N as f64;
        assert_eq!(emulated() - before, N as u64);
        assert_eq!(out.gpr[0], N as u64);
        eprintln!("emulated adcx round trip: {ns:.0} ns per instruction");
    }
}
