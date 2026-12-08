//! Load-time replacement of instructions Rosetta 2 does not translate.
//!
//! Each such instruction costs a SIGILL round trip when it runs (`insn.rs` emulates it).
//! Where an exact equivalent exists, the mapped image is changed once, after mapping and
//! relocation and before any title code has run: Rosetta caches translations by address,
//! so code is never rewritten after it has executed. The file on disk is not touched.
//!
//! Sites come from a checked-in list (`patch_sites.tsv`) made from the full disassembly,
//! so they are real instruction boundaries; the list names the image it is for, and the
//! bytes at every site are compared before anything is written. A site that differs is
//! left alone and logged. `XH_PATCH=0` turns all of it off; the emulation stays as the
//! fallback either way.
//!
//! * `clwb m8` (cache-line write-back, no architectural effect): a NOP of the same length.
//! * `clzero; add rax,0x40; cmp rax,L; jb <clzero>` (12 bytes): a call to a routine that
//!   runs the same loop with plain stores (below), followed by a 7-byte NOP. Registers,
//!   flags and memory after it are what the loop leaves; the two words the call and the
//!   routine use lie below the stack pointer, which the Windows x64 ABI leaves to the
//!   system (there is no red zone, and the function these loops are in is a leaf).
//! * `insertq xmmD, xmmS, len, idx` (SSE4a, immediate form): a call to a routine that does
//!   the same bit-field insertion with SSE2 (shift, two masks, or), followed by NOPs. It
//!   changes no general register and no flag; bits 127:64 of the destination, which the
//!   instruction leaves undefined, stay as they are (as the trap emulation leaves them).

use crate::module;

const SITES: &str = include_str!("patch_sites.tsv");
/// The image the list was made from.
const IMAGE_NAME: &str = "game_scarlett_master.exe";
const IMAGE_TIMESTAMP: u32 = 0x6af7_83d4;
const IMAGE_SIZE: u32 = 0x0b06_d000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Clwb,
    ClzeroLoop,
    Insertq,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    pub rva: u32,
    pub kind: Kind,
    /// The bytes the site must hold.
    pub bytes: Vec<u8>,
}

/// The list's lines: `rva <tab> kind <tab> hex bytes <tab> text`; `#` starts a comment.
pub fn parse_sites(text: &str) -> Vec<Site> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let mut f = l.split('\t');
            let rva = u32::from_str_radix(f.next()?, 16).ok()?;
            let kind = match f.next()? {
                "clwb" => Kind::Clwb,
                "clzero-loop" => Kind::ClzeroLoop,
                "insertq" => Kind::Insertq,
                _ => return None,
            };
            let hex = f.next()?;
            let bytes = (0..hex.len() / 2)
                .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok())
                .collect::<Option<Vec<u8>>>()?;
            Some(Site { rva, kind, bytes })
        })
        .collect()
}

/// A NOP sequence of exactly `len` bytes (the recommended multi-byte forms).
pub fn nops(len: usize) -> Vec<u8> {
    const FORMS: [&[u8]; 9] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    let mut out = Vec::with_capacity(len);
    let mut left = len;
    while left > 0 {
        let n = left.min(9);
        out.extend_from_slice(FORMS[n - 1]);
        left -= n;
    }
    out
}

/// True if `b` is exactly one `clwb m8` (66 [REX] 0F AE /6, memory operand).
fn is_clwb(b: &[u8]) -> bool {
    let rest = match b {
        [0x66, 0x0F, 0xAE, rest @ ..] => rest,
        [0x66, rex, 0x0F, 0xAE, rest @ ..] if rex & 0xF0 == 0x40 => rest,
        _ => return false,
    };
    matches!(rest.first(), Some(m) if (m >> 3) & 7 == 6 && m >> 6 != 3)
}

/// For `clzero; add rax,0x40; cmp rax,L; jb -12`: the three `cmp` bytes, if that is what
/// `b` is and L is a register the routine may compare with (not rax, rsp or r11).
fn clzero_loop_cmp(b: &[u8]) -> Option<[u8; 3]> {
    if b.len() != 12
        || b[..7] != [0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40]
        || b[10..] != [0x72, 0xF4]
    {
        return None;
    }
    let (rex, op, modrm) = (b[7], b[8], b[9]);
    // cmp r/m64, r64 with r/m = rax: REX.W (+R), 39, mod 11, rm 000.
    if rex & 0xFB != 0x48 || op != 0x39 || modrm & 0xC7 != 0xC0 {
        return None;
    }
    let limit = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    (!matches!(limit, 0 | 4 | 11)).then_some([rex, op, modrm])
}

/// The routine a patched clzero loop calls: the loop itself with stores for `clzero`.
///
/// ```text
///       push r11
/// next: mov  r11, rax
///       and  r11, -64
///       mov  qword [r11 + 0..56], 0      ; 8 stores: the line containing rax
///       add  rax, 0x40
///       cmp  rax, L                      ; the site's own bytes
///       jb   next
///       pop  r11
///       ret
/// ```
///
/// On return rax and the flags are as the original loop leaves them (the flags of its
/// last `cmp`), every other register is unchanged and the same lines are zero.
pub fn clzero_routine(cmp: [u8; 3]) -> Vec<u8> {
    let mut c = vec![0x41, 0x53]; // push r11
    let next = c.len();
    c.extend([0x49, 0x89, 0xC3]); // mov r11, rax
    c.extend([0x49, 0x83, 0xE3, 0xC0]); // and r11, -64
    c.extend([0x49, 0xC7, 0x03, 0, 0, 0, 0]); // mov qword [r11], 0
    for k in 1..8u8 {
        c.extend([0x49, 0xC7, 0x43, 8 * k, 0, 0, 0, 0]); // mov qword [r11 + 8k], 0
    }
    c.extend([0x48, 0x83, 0xC0, 0x40]); // add rax, 0x40
    c.extend(cmp);
    let back = next as isize - (c.len() as isize + 2);
    c.extend([0x72, back as i8 as u8]); // jb next
    c.extend([0x41, 0x5B]); // pop r11
    c.push(0xC3); // ret
    c
}

/// `insertq xmmD, xmmS, len, idx` (F2 [REX] 0F 78 /r ib ib, register operands) with a
/// field that lies inside the low quadword: (D, S, len, idx).
fn insertq_operands(b: &[u8]) -> Option<(u8, u8, u8, u8)> {
    let (rex, rest) = match b {
        [0xF2, rex, 0x0F, 0x78, rest @ ..] if rex & 0xF0 == 0x40 => (*rex, rest),
        [0xF2, 0x0F, 0x78, rest @ ..] => (0, rest),
        _ => return None,
    };
    let &[modrm, len, idx] = rest else {
        return None;
    };
    if modrm >> 6 != 3 || rex & 0x0A != 0 {
        return None;
    }
    let d = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    let s = (modrm & 7) | ((rex & 1) << 3);
    // Only the 6 low bits of each immediate count; a length of 0 means 64. Fields that
    // would run past bit 63 are undefined: left to the emulation.
    let (len, idx) = (len & 63, idx & 63);
    (len != 0 && u32::from(len) + u32::from(idx) <= 64).then_some((d, s, len, idx))
}

/// An SSE instruction with two register operands: `prefix [REX] 0F op /r` (mod 11).
fn sse_rr(c: &mut Vec<u8>, prefix: u8, op: u8, reg: u8, rm: u8) {
    c.push(prefix);
    let rex = 0x40 | ((reg >> 3) << 2) | (rm >> 3);
    if rex != 0x40 {
        c.push(rex);
    }
    c.extend([0x0F, op, 0xC0 | ((reg & 7) << 3) | (rm & 7)]);
}

/// An SSE instruction with a register and `[rsp]`.
fn sse_rsp(c: &mut Vec<u8>, prefix: u8, op: u8, reg: u8) {
    c.push(prefix);
    if reg >= 8 {
        c.push(0x44);
    }
    c.extend([0x0F, op, 0x04 | ((reg & 7) << 3), 0x24]);
}

/// The routine a patched `insertq xmmD, xmmS, len, idx` calls, for placement at address
/// `at` (16-byte aligned: its two masks follow the code, aligned for `pand`).
///
/// ```text
///   lea    rsp, [rsp-24]         ; no flags
///   movdqu [rsp], xmmT           ; T: a scratch register, neither D nor S
///   movdqa xmmT, xmmS
///   psllq  xmmT, idx
///   pand   xmmT, [field]         ; the field's bits of the low quadword
///   pand   xmmD, [rest]          ; everything else, the high quadword included
///   por    xmmD, xmmT
///   movdqu xmmT, [rsp]
///   lea    rsp, [rsp+24]
///   ret
/// ```
pub fn insertq_routine(at: usize, d: u8, s: u8, len: u8, idx: u8) -> Vec<u8> {
    let t = (0..16u8).find(|&r| r != d && r != s).unwrap_or(2);
    let field: u64 = (if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    }) << idx;
    let build = |field_at: usize| {
        let mut c = vec![0x48, 0x8D, 0x64, 0x24, 0xE8]; // lea rsp, [rsp-24]
        sse_rsp(&mut c, 0xF3, 0x7F, t); // movdqu [rsp], xmmT
        sse_rr(&mut c, 0x66, 0x6F, t, s); // movdqa xmmT, xmmS
        if idx != 0 {
            // psllq xmmT, idx: 66 [REX.B] 0F 73 /6 ib
            c.push(0x66);
            if t >= 8 {
                c.push(0x41);
            }
            c.extend([0x0F, 0x73, 0xF0 | (t & 7), idx]);
        }
        // pand xmm, [rip + disp32]: 66 [REX.R] 0F DB /r (mod 00, rm 101)
        for (reg, target) in [(t, field_at), (d, field_at + 16)] {
            c.push(0x66);
            if reg >= 8 {
                c.push(0x44);
            }
            c.extend([0x0F, 0xDB, 0x05 | ((reg & 7) << 3)]);
            let next = at + c.len() + 4;
            c.extend(((target as i64 - next as i64) as i32).to_le_bytes());
        }
        sse_rr(&mut c, 0x66, 0xEB, d, t); // por xmmD, xmmT
        sse_rsp(&mut c, 0xF3, 0x6F, t); // movdqu xmmT, [rsp]
        c.extend([0x48, 0x8D, 0x64, 0x24, 0x18]); // lea rsp, [rsp+24]
        c.push(0xC3);
        c
    };
    // The code's length does not depend on where the masks are: measure, then place them.
    let code_len = build(0).len();
    let field_at = (at + code_len + 15) & !15;
    let mut c = build(field_at);
    c.resize(field_at - at, 0xCC);
    c.extend(field.to_le_bytes());
    c.extend(0u64.to_le_bytes());
    c.extend((!field).to_le_bytes());
    c.extend(u64::MAX.to_le_bytes());
    c
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub clwb: usize,
    pub clzero_loops: usize,
    pub insertq: usize,
    /// Sites whose bytes were not the listed ones (or not what their kind says).
    pub mismatched: usize,
    /// clzero loops left alone because no routine could be placed within reach.
    pub out_of_reach: usize,
}

/// Room for routines: `len` bytes at `at`, writable until `apply` returns.
pub struct Routines {
    pub at: *mut u8,
    pub len: usize,
    pub used: usize,
}

/// Writes `bytes` over the code at `at`, restoring read+execute afterwards.
unsafe fn write_code(at: usize, bytes: &[u8]) -> bool {
    unsafe {
        let page = at & !0xFFF;
        let span = ((at + bytes.len() + 0xFFF) & !0xFFF) - page;
        if libc::mprotect(
            page as *mut libc::c_void,
            span,
            libc::PROT_READ | libc::PROT_WRITE,
        ) != 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        libc::mprotect(
            page as *mut libc::c_void,
            span,
            libc::PROT_READ | libc::PROT_EXEC,
        ) == 0
    }
}

/// Patches the listed sites of the image at `base` (`size` bytes mapped). Must run before
/// any code of the image has executed.
pub unsafe fn apply(
    base: usize,
    size: usize,
    sites: &[Site],
    mut routines: Option<&mut Routines>,
) -> Counts {
    let mut counts = Counts::default();
    for site in sites {
        let at = base + site.rva as usize;
        let len = site.bytes.len();
        if site.rva as usize + len > size
            || unsafe { std::slice::from_raw_parts(at as *const u8, len) } != site.bytes.as_slice()
        {
            counts.mismatched += 1;
            eprintln!(
                "[xhost] patch: the bytes at image+{:#x} are not the listed ones; left as they are",
                site.rva
            );
            continue;
        }
        match site.kind {
            Kind::Clwb => {
                if is_clwb(&site.bytes) && unsafe { write_code(at, &nops(len)) } {
                    counts.clwb += 1;
                } else {
                    counts.mismatched += 1;
                    eprintln!(
                        "[xhost] patch: image+{:#x} is listed as clwb but is not one; left as it is",
                        site.rva
                    );
                }
            }
            Kind::ClzeroLoop | Kind::Insertq => {
                // The routine's code for a given address, if the bytes are what the kind says.
                let make: Option<Box<dyn Fn(usize) -> Vec<u8>>> = match site.kind {
                    Kind::ClzeroLoop => clzero_loop_cmp(&site.bytes).map(|cmp| {
                        Box::new(move |_at: usize| clzero_routine(cmp))
                            as Box<dyn Fn(usize) -> Vec<u8>>
                    }),
                    _ => insertq_operands(&site.bytes).map(|(d, s, l, i)| {
                        Box::new(move |at: usize| insertq_routine(at, d, s, l, i))
                            as Box<dyn Fn(usize) -> Vec<u8>>
                    }),
                };
                let Some(make) = make else {
                    counts.mismatched += 1;
                    eprintln!(
                        "[xhost] patch: image+{:#x} is not what the list says ({:?}); left as it is",
                        site.rva, site.kind
                    );
                    continue;
                };
                let placed = routines.as_deref_mut().and_then(|r| {
                    // Routines start 16-byte aligned (some carry aligned constants).
                    let start = (r.used + 15) & !15;
                    let target = r.at as usize + start;
                    let code = make(target);
                    let rel = target as i64 - (at as i64 + 5);
                    (start + code.len() <= r.len && i32::try_from(rel).is_ok()).then(|| {
                        // SAFETY: room checked; the area is writable until we return.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                code.as_ptr(),
                                target as *mut u8,
                                code.len(),
                            )
                        };
                        r.used = start + code.len();
                        rel as i32
                    })
                });
                let Some(rel) = placed else {
                    counts.out_of_reach += 1;
                    continue;
                };
                let mut call = vec![0xE8];
                call.extend(rel.to_le_bytes());
                call.extend(nops(len - 5));
                if unsafe { write_code(at, &call) } {
                    match site.kind {
                        Kind::ClzeroLoop => counts.clzero_loops += 1,
                        _ => counts.insertq += 1,
                    }
                } else {
                    counts.mismatched += 1;
                }
            }
        }
    }
    counts
}

/// Writes `bytes` over the title's code or data at `base + rva` (whole host pages made writable
/// for it). Code goes back readable, not executable, on arm64: it is data to the host's
/// translator there; data pages stay writable as the title's `.data` is.
///
/// # Safety
/// As [`apply`]; the span lies inside the mapped image.
unsafe fn write_title(base: usize, rva: usize, bytes: &[u8], code: bool) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let page_size = libc::sysconf(libc::_SC_PAGESIZE).max(0x1000) as usize;
        let page = (base + rva) & !(page_size - 1);
        let span = ((base + rva + bytes.len() + page_size - 1) & !(page_size - 1)) - page;
        if libc::mprotect(
            page as *mut libc::c_void,
            span,
            libc::PROT_READ | libc::PROT_WRITE,
        ) != 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + rva) as *mut u8, bytes.len());
        if code {
            let back = if cfg!(target_arch = "x86_64") {
                libc::PROT_READ | libc::PROT_EXEC
            } else {
                libc::PROT_READ
            };
            libc::mprotect(page as *mut libc::c_void, span, back);
        }
        true
    }
}

/// A place in the title's code: its image offset, the bytes it must hold, what is written there.
type CodeSite = (usize, &'static [u8], &'static [u8]);

/// `xor eax, eax; ret`: a function that answers false (all its callers test `al`).
const FALSE: &[u8] = &[0x31, 0xC0, 0xC3];
/// Every ray scene "not usable" (`0`): `rtScene__slot_usable` (image+0x4FD8570), the common test.
const RT_ALL: [CodeSite; 1] = [(
    0x4FD_8570,
    &[
        0x48, 0x8B, 0x41, 0x08, 0x89, 0xD2, 0x48, 0x83, 0x3C, 0xD0, 0x00, 0x0F, 0x85, 0x0F, 0x00,
        0x00, 0x00, 0x31, 0xC0, 0xC3,
    ],
    FALSE,
)];
/// The sun's ray scene off (`no_sun`): its gate (image+0x5374FF0, which otherwise falls back to the
/// indirect-light scene), the GI-based gate that picks the traced sun image for the lighting
/// (image+0x6B6EB0: the fixed resource instead), and the filler's loop (image+0x22A7B5: `jle` to
/// the filler's end becomes `jmp` there, the same target).
const RT_SUN: [CodeSite; 3] = [
    (
        0x537_4FF0,
        &[0x48, 0x83, 0xEC, 0x28, 0xF6, 0xC1, 0x01],
        FALSE,
    ),
    (
        0x6B_6EB0,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
        FALSE,
    ),
    (
        0x22_A7B5,
        &[0x0F, 0x8E, 0x90, 0x00, 0x00, 0x00],
        &[0xE9, 0x91, 0x00, 0x00, 0x00, 0x90],
    ),
];
/// The local lights' ray scene not traced (`no_local`): `rtSceneShadows__usable` (image+0x49BE10).
const RT_LOCAL: [CodeSite; 1] = [(
    0x49_BE10,
    &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x0D],
    FALSE,
)];
/// ... and not filled, so not built (`no_local` with `no_sun`): the filler's test of the
/// `rtDynamicShadows` setting (image+0x10783AA) jumps always to the end it takes when the setting
/// is off (begin the frame, add nothing, clear the frame's lists).
const RT_LOCAL_FILL: [CodeSite; 1] = [(
    0x107_83AA,
    &[0x0F, 0x84, 0xA3, 0x03, 0x00, 0x00],
    &[0xE9, 0xA4, 0x03, 0x00, 0x00, 0x90],
)];

/// What `XH_TITLE_RT_SCENES` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtScenes {
    /// `0`: every scene "not usable".
    pub all: bool,
    pub no_sun: bool,
    pub no_local: bool,
}

/// `XH_TITLE_RT_SCENES`'s comma list; the names it does not know, for the log.
pub fn parse_rt_scenes(spec: &str) -> (RtScenes, Vec<String>) {
    let mut s = RtScenes::default();
    let mut unknown = Vec::new();
    for name in spec.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match name {
            "0" => s.all = true,
            "no_sun" => s.no_sun = true,
            "no_local" => s.no_local = true,
            _ => unknown.push(name.to_owned()),
        }
    }
    (s, unknown)
}

/// `XH_TITLE_RT_SCENES=<0|no_sun|no_local,...>` (an experiment, off by default): of the title's
/// three ray scenes (indirect light, the sun's shadows, the local lights' shadows), the ones named
/// are not traced and, where it is safe, not filled and so not built (the title builds only a scene
/// with instances). Decoded in `analysis/decoded/rt-scenes-pathb.md` and
/// `analysis/host/agents/xq/scenes/REPORT.md`.
/// * `0`: the common test "is this ray scene usable this frame" (image+0x4FD8570) answers no,
///   always: no tracing program and no hit shading anywhere, 16 of the 19 indirect-light sites
///   simply not written (`analysis/decoded/rt-miss/title-no-rays.md`; run `xq_t2`: black shade).
/// * `no_sun`: [`RT_SUN`]. The cascades still give the sun's shadow; lost are the shadows past
///   them. The sun scene may still be built from the instances the indirect-light scene shares
///   with it (the decode, section 2).
/// * `no_local`: [`RT_LOCAL`]; with `no_sun` also [`RT_LOCAL_FILL`]. Alone the scene stays filled
///   and built, because the sun's bind helper binds its top level for the leak-plug tracers without
///   asking whether it is usable, and the host's tracer refuses a top level never built (its image
///   then not written).
/// Each group is written whole or not at all, after every site's bytes are compared.
///
/// # Safety
/// As [`apply`].
unsafe fn rt_scenes(base: usize, size: usize) {
    let Ok(spec) = std::env::var("XH_TITLE_RT_SCENES") else {
        return;
    };
    let (asked, unknown) = parse_rt_scenes(&spec);
    for name in unknown {
        eprintln!(
            "[xhost] patch: XH_TITLE_RT_SCENES: {name} is not one of 0, no_sun, no_local; ignored"
        );
    }
    let mut groups: Vec<(&str, &[CodeSite])> = Vec::new();
    if asked.all {
        groups.push(("0 (every scene not usable)", &RT_ALL));
    }
    if asked.no_sun {
        groups.push(("no_sun (gate, image selector, filler)", &RT_SUN));
    }
    if asked.no_local {
        groups.push(("no_local (gate)", &RT_LOCAL));
        if asked.no_sun {
            groups.push(("no_local (filler, with no_sun)", &RT_LOCAL_FILL));
        } else {
            eprintln!(
                "[xhost] patch: XH_TITLE_RT_SCENES: no_local without no_sun: the local scene is still filled and built (the sun's leak-plug tracers bind it)"
            );
        }
    }
    for (what, sites) in groups {
        // SAFETY: inside the mapped image (checked first).
        let found = |rva: usize, len: usize| {
            (rva + len <= size)
                .then(|| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) })
        };
        if let Some(&(rva, was, _)) = sites
            .iter()
            .find(|&&(rva, was, _)| found(rva, was.len()) != Some(was))
        {
            let hex = |b: &[u8]| {
                b.iter()
                    .map(|x| format!("{x:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            eprintln!(
                "[xhost] patch: XH_TITLE_RT_SCENES={what}: image+{rva:#x} holds [{}], not the decoded [{}]; nothing of it changed",
                found(rva, was.len()).map_or_else(|| "outside the image".to_owned(), hex),
                hex(was)
            );
            continue;
        }
        let mut done = 0;
        for &(rva, _, now) in sites {
            // SAFETY: the caller's; checked inside the image.
            done += usize::from(unsafe { write_title(base, rva, now, true) });
        }
        let at = sites
            .iter()
            .map(|s| format!("{:#x}", s.0))
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!(
            "[xhost] patch: XH_TITLE_RT_SCENES={what}: {done} of {} sites patched (image+{at})",
            sites.len()
        );
    }
}

/// Switches of the title's own that are set by changing its code or its tables (`XH_TITLE_GI`,
/// `XH_TITLE_RT_SCENES`, `XH_TITLE_RENDER_SCALE`), on every host architecture. Call after the
/// images are mapped and before any title code runs.
pub fn apply_title_switches() {
    let Some(m) = module::main_module() else {
        return;
    };
    // SAFETY: the loader mapped the image's headers at its base.
    let timestamp = unsafe {
        let pe = (m.base as *const u8)
            .add(0x3C)
            .cast::<u32>()
            .read_unaligned() as usize;
        if pe + 12 <= m.info.size_of_headers as usize {
            (m.base as *const u8)
                .add(pe + 8)
                .cast::<u32>()
                .read_unaligned()
        } else {
            0
        }
    };
    if m.name != IMAGE_NAME || timestamp != IMAGE_TIMESTAMP || m.info.size_of_image != IMAGE_SIZE {
        return;
    }
    // SAFETY: the image is mapped, it is the image the addresses are for, none of its code has run.
    unsafe {
        gi_budgets(m.base, m.size);
        rt_scenes(m.base, m.size);
        output_size(m.base, m.size);
        render_scale(m.base, m.size);
    }
}

/// `XH_TITLE_OUTPUT=<w>x<h>` or `XH_TITLE_OUTPUT=screen`, read once: the size the title is to
/// put out (its back buffers, its screen size, what its upscaler scales to). Any even size
/// from 640x360 to 7680x4320, of any shape; `screen` is the shape of this Mac's full-screen
/// area at the title's own 1080 lines ([`screen_output`]), so that full screen is filled.
/// `None` without it (the title's own 1920x1080), when `screen` comes to 1920x1080, or when it
/// is not such a size (said once).
pub fn asked_output() -> Option<(u32, u32)> {
    static ASKED: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let spec = std::env::var("XH_TITLE_OUTPUT").ok().filter(|s| !s.trim().is_empty())?;
        if spec.trim().eq_ignore_ascii_case("screen") {
            let Some(&shape) = SCREEN_AREA.get() else {
                eprintln!("[xhost] patch: XH_TITLE_OUTPUT=screen: no screen to take the shape of; the output stays 1920x1080");
                return None;
            };
            let size = screen_output(shape);
            match size {
                Some((w, h)) => eprintln!("[xhost] patch: XH_TITLE_OUTPUT=screen: the full-screen area is {:.0}x{:.0} points, the output {w}x{h}", shape.0, shape.1),
                None => eprintln!("[xhost] patch: XH_TITLE_OUTPUT=screen: the full-screen area is {:.0}x{:.0} points, 16:9 as the title's own 1920x1080; nothing changed", shape.0, shape.1),
            }
            return size;
        }
        let size = parse_output(&spec);
        if size.is_none() {
            eprintln!("[xhost] patch: XH_TITLE_OUTPUT={spec}: expected <width>x<height> (both even, 640x360 to 7680x4320) or `screen`; nothing changed");
        }
        size
    })
}

/// The main screen's full-screen area (width, height; any unit), told by the window code
/// before the title's switches are applied.
static SCREEN_AREA: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();

/// Tells [`asked_output`] the main screen's full-screen area, for `XH_TITLE_OUTPUT=screen`.
/// Call before [`apply_title_switches`]; later calls change nothing.
pub fn offer_screen_area(area: (f64, f64)) {
    let _ = SCREEN_AREA.set(area);
}

/// The output for a full-screen area of the shape `area`: 1080 lines, as the title's own, and
/// as wide as the shape makes them (even, at least 640x360 and at most 7680 wide). `None`
/// where that is the title's own 1920x1080 or the area is no shape at all.
pub fn screen_output(area: (f64, f64)) -> Option<(u32, u32)> {
    if !(area.0.is_finite() && area.1.is_finite() && area.0 >= 1.0 && area.1 >= 1.0) {
        return None;
    }
    let width = ((1080.0 * area.0 / area.1 / 2.0).round() as u32 * 2).clamp(640, 7680);
    (width != 1920).then_some((width, 1080))
}

/// `<w>x<h>` as [`asked_output`] takes it.
pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    ((640..=7680).contains(&w) && (360..=4320).contains(&h) && w % 2 == 0 && h % 2 == 0)
        .then_some((w, h))
}

/// The size the title puts out: [`asked_output`], else its own 1920x1080.
pub fn title_output() -> (u32, u32) {
    asked_output().unwrap_or((1920, 1080))
}

/// Whether the upscaler is left out altogether (`XH_GPU_UPSCALER=native`): the title then
/// renders at its output size and its picture is copied across as it is.
pub fn native_output() -> bool {
    std::env::var("XH_GPU_UPSCALER").is_ok_and(|v| v.trim() == "native")
}

/// With `XH_TITLE_OUTPUT`: the title's screen size now (image+0xA9438CC, +0xA9438D0) and the
/// first bytes of [`OUTPUT`], for a line in the log where the title makes its window.
pub fn output_note() -> Option<String> {
    let asked = asked_output()?;
    let m = module::main_module()?;
    if m.name != IMAGE_NAME || SCREEN_HEIGHT + 4 > m.size {
        return None;
    }
    // SAFETY: inside the mapped image (checked): its data and its code.
    let (w, h, code) = unsafe {
        (
            ((m.base + SCREEN_HEIGHT - 4) as *const u32).read_unaligned(),
            ((m.base + SCREEN_HEIGHT) as *const u32).read_unaligned(),
            std::slice::from_raw_parts((m.base + OUTPUT) as *const u8, 12).to_vec(),
        )
    };
    Some(format!(
        "XH_TITLE_OUTPUT={}x{}: the title's screen size is {}x{} now; image+{OUTPUT:#x} holds {code:02x?}",
        asked.0, asked.1, w as i32, h as i32
    ))
}

/// The title's block that applies its settings' output size (image+0x224352b, in its settings
/// function image+0x22434a0), decoded in `reference/Belobug/crates/victory-loader/src/resolution.rs`
/// and checked against this image: the settings' width and height (+0x204, +0x208 of them) go
/// to the one writer of the screen size (image+0x2478130, two stores into image+0xA9438CC and
/// +0xA9438D0), and image+0xD8C3A0 is called when the height changed. The title computes its
/// picture's shape from that screen size right after (image+0x5A38690 over image+0x5C92E70
/// into image+0xA943960), so a size of another shape than 16:9 is drawn in that shape.
const OUTPUT: usize = 0x224_352B;
const OUTPUT_WAS: [u8; 61] = [
    0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, 0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, 0x39, 0xc1, 0x75, 0x0d,
    0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, 0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, 0x8b, 0xbe, 0x08,
    0x02, 0x00, 0x00, 0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, 0x89, 0xc1, 0x89, 0xfa, 0xe8, 0xd3, 0x4b,
    0x23, 0x00, 0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, 0xe8, 0x38, 0x8e, 0xb4, 0xfe,
];
const SET_SCREEN_SIZE: usize = 0x247_8130;
const SCREEN_HEIGHT: usize = 0xA94_38D0;
const HEIGHT_CHANGED: usize = 0xD8_C3A0;
/// The back buffers' pool (image+0x247AD10): its size on this console (`mov eax, 5200000h`,
/// 82 MB) and, after the buffers are made in it, the title's check that less than 2 MB of it
/// is left over (`int3` otherwise). The buffers are placed by a bump allocator
/// (image+0x56A2A60) that stops (`int3`) past the pool's end.
const POOL_SIZE: usize = 0x247_AD45;
const POOL_SIZE_WAS: [u8; 5] = [0xb8, 0x00, 0x00, 0x20, 0x05];
const POOL_CHECK: usize = 0x247_AF25;
const POOL_CHECK_WAS: [u8; 9] = [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc];
/// The settings' own default size (image+0x5B37A20, called when the settings are made,
/// image+0x5B37870): `mov rax, 43800000780h ; mov [rcx+204h], rax ; ret`, 1920 and 1080 into
/// +0x204 and +0x208 of them. This is what the title starts with: its device parameters
/// (image+0x1E0FB30) copy the two from the settings, and the device's set-up (image+0x19F4DF0)
/// copies those parameters whole (0x1E8 bytes at image+0xA9437B8) over the screen size
/// before the window is made, without the setter [`OUTPUT`] hands to. Seen in run `disp_c`:
/// with [`OUTPUT`] alone the window was still asked for at 1920x1080.
const DEFAULT_SIZE: usize = 0x5B3_7A20;
const DEFAULT_SIZE_WAS: [u8; 18] = [
    0x48, 0xb8, 0x80, 0x07, 0x00, 0x00, 0x38, 0x04, 0x00, 0x00, 0x48, 0x89, 0x81, 0x04, 0x02, 0x00,
    0x00, 0xc3,
];

/// The title's own list of display modes (image+0x615C0C0, made into the device's list by
/// image+0x5A38910): five entries of width, height, 60, 1 (1280x720, 1664x936, 1920x1080,
/// 2560x1440, 3840x2160). The device parameters (image+0x1E0FB30) look the settings' size up
/// in it (image+0x5C46EB0) and take the nearest entry when none is equal, so a size that is
/// not in the list would come out as one that is. The 1920x1080 entry (the third) is made the
/// size asked for.
const MODE_ENTRY: usize = 0x615_C0E0;
const MODE_ENTRY_WAS: [u8; 16] = [
    0x80, 0x07, 0x00, 0x00, 0x38, 0x04, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
];

/// What goes at [`MODE_ENTRY`] for `width` x `height`: that size, at the same 60 Hz.
fn mode_entry(width: u32, height: u32) -> [u8; 16] {
    let mut c = MODE_ENTRY_WAS;
    c[..4].copy_from_slice(&width.to_le_bytes());
    c[4..8].copy_from_slice(&height.to_le_bytes());
    c
}

/// What goes at [`DEFAULT_SIZE`] for `width` x `height`: the same code, the two numbers changed.
fn default_size_code(width: u32, height: u32) -> [u8; 18] {
    let mut c = DEFAULT_SIZE_WAS;
    c[2..6].copy_from_slice(&width.to_le_bytes());
    c[6..10].copy_from_slice(&height.to_le_bytes());
    c
}

/// What goes at [`OUTPUT`] for `width` x `height`: the size is written into the settings, then
/// the title's own path for a changed size runs (the setter, and the call for a changed height).
fn output_code(width: u32, height: u32) -> [u8; 61] {
    let rel = |to: usize, next: usize| ((to as i64 - next as i64) as i32).to_le_bytes();
    let mut c = Vec::with_capacity(61);
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, OUTPUT + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, OUTPUT + c.len() + 4));
    c.extend([0x39, 0xfd, 0x74, (61 - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, OUTPUT + c.len() + 4));
    c.extend([0xeb, (61 - (c.len() + 2)) as u8]); // jmp end
    c.resize(61, 0xcc);
    c.try_into().expect("61 bytes")
}

/// The pool's size for an output of `width` x `height`: the title's own 82 MB up to
/// 1920x1080 (what it fills at that size, the check for 2 MB left over passing), and in
/// proportion to the pixels above it, a quarter more and whole 64 KiB.
fn pool_bytes(width: u32, height: u32) -> u32 {
    const OWN: u64 = 0x520_0000;
    let (pixels, own) = (u64::from(width) * u64::from(height), 1920 * 1080);
    if pixels <= own {
        return OWN as u32;
    }
    let wanted = OWN * pixels / own * 5 / 4;
    (((wanted + 0xFFFF) & !0xFFFF).min(0xF000_0000)) as u32
}

/// Writes `now` over the image's bytes at `rva` (code: it goes back readable, it is data to the
/// arm64 host's translator).
///
/// # Safety
/// As [`apply`]; `rva + now.len()` is inside the image.
unsafe fn write_site(base: usize, rva: usize, now: &[u8]) -> bool {
    // SAFETY: the caller's; whole pages of the mapped image.
    unsafe {
        let page_size = libc::sysconf(libc::_SC_PAGESIZE).max(0x1000) as usize;
        let page = (base + rva) & !(page_size - 1);
        let span = ((base + rva + now.len() + page_size - 1) & !(page_size - 1)) - page;
        if libc::mprotect(
            page as *mut libc::c_void,
            span,
            libc::PROT_READ | libc::PROT_WRITE,
        ) != 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(now.as_ptr(), (base + rva) as *mut u8, now.len());
        let back = if cfg!(target_arch = "x86_64") {
            libc::PROT_READ | libc::PROT_EXEC
        } else {
            libc::PROT_READ
        };
        libc::mprotect(page as *mut libc::c_void, span, back);
        true
    }
}

/// `XH_TITLE_OUTPUT=<w>x<h>` (off by default): the title's output size, see [`asked_output`]
/// and [`OUTPUT`]. All five places or none: the settings' default size (what the title starts
/// with), its entry in the title's list of display modes, the block that applies a size later,
/// the pool's size and its check.
///
/// # Safety
/// As [`apply`].
unsafe fn output_size(base: usize, size: usize) {
    let Some((width, height)) = asked_output() else {
        return;
    };
    let pool = pool_bytes(width, height);
    let mut pool_code = POOL_SIZE_WAS;
    pool_code[1..].copy_from_slice(&pool.to_le_bytes());
    let mut check = POOL_CHECK_WAS;
    check[6] = 0xeb; // jbe +1 -> jmp +1, over the int3
    let sites: [(&str, usize, &[u8], &[u8]); 5] = [
        (
            "the settings' default size",
            DEFAULT_SIZE,
            &DEFAULT_SIZE_WAS,
            &default_size_code(width, height),
        ),
        (
            "the display mode of that size",
            MODE_ENTRY,
            &MODE_ENTRY_WAS,
            &mode_entry(width, height),
        ),
        (
            "the settings' output size",
            OUTPUT,
            &OUTPUT_WAS,
            &output_code(width, height),
        ),
        (
            "the back buffers' pool size",
            POOL_SIZE,
            &POOL_SIZE_WAS,
            &pool_code,
        ),
        (
            "the pool's left-over check",
            POOL_CHECK,
            &POOL_CHECK_WAS,
            &check,
        ),
    ];
    // SAFETY: inside the mapped image (checked).
    let fits = sites.iter().all(|&(_, rva, was, _)| {
        rva + was.len() <= size
            && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, was.len()) } == was
    });
    if !fits {
        eprintln!(
            "[xhost] patch: XH_TITLE_OUTPUT={width}x{height}: the title's bytes are not the decoded ones; nothing changed (the output stays 1920x1080)"
        );
        return;
    }
    let mut done = 0;
    for &(_, rva, _, now) in &sites {
        // SAFETY: the caller's; inside the image (checked above).
        done += usize::from(unsafe { write_site(base, rva, now) });
    }
    eprintln!(
        "[xhost] patch: XH_TITLE_OUTPUT={width}x{height}: {done} of {} sites patched (image+{DEFAULT_SIZE:#x} the size the title starts with, image+{MODE_ENTRY:#x} its display mode, image+{OUTPUT:#x} the size it applies later, image+{POOL_SIZE:#x} the back buffers' pool at {} MB, image+{POOL_CHECK:#x} its check)",
        sites.len(),
        pool >> 20
    );
}

/// `XH_TITLE_GI=<p1,p2,...>` (an experiment, off by default): the title's own budgets for its
/// ray-traced indirect light, lowered. Decoded in `analysis/host/agents/xq/budgets/REPORT.md`
/// (the 4-row quality table at image+0x6B4D760, 256 bytes a row; rows 1 and 2 are the tier the
/// title runs). `p1`: the caches' per-frame gather and shade budgets 256 -> 128 (the reading
/// code, since the stored values are re-read by name at load). `p2`: the screen probes' ray
/// budget fraction 1.0 -> 0.5. `p3`: screen probes per 32-pixel tile 4 -> 2 (row 0's value).
/// `p4`: the caches' clip levels 5 -> 3 (row 0's value). `p5`: the whole of row 0 for every
/// row index. `p6`: the reflection ray budget fractions 1.0 -> 0.5.
///
/// # Safety
/// As [`apply`].
unsafe fn gi_budgets(base: usize, size: usize) {
    type Site = (usize, &'static [u8], &'static [u8], bool);
    const MOV128: &[u8] = &[0xB8, 0x80, 0x00, 0x00, 0x00, 0x90];
    const ONE: &[u8] = &[0x00, 0x00, 0x80, 0x3F];
    const HALF: &[u8] = &[0x00, 0x00, 0x00, 0x3F];
    // (`p2a`, `p2b`, `p2c`: the screen probes' ray budget fraction at 0.25, 0.125, 0.0625 in
    // place of `p2`'s 0.5: with `p3` the budget of 0.5 is not reached, the run xq_q3 showed.)
    const QUARTER: &[u8] = &[0x00, 0x00, 0x80, 0x3E];
    const EIGHTH: &[u8] = &[0x00, 0x00, 0x00, 0x3E];
    const SIXTEENTH: &[u8] = &[0x00, 0x00, 0x80, 0x3D];
    const ONE3: &[u8] = &[
        0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F,
    ];
    const HALF3: &[u8] = &[
        0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x3F,
    ];
    const SETS: &[(&str, &[Site])] = &[
        (
            "p1",
            &[
                (
                    0x357_7032,
                    &[0x8B, 0x05, 0xD4, 0x6D, 0x5D, 0x03],
                    MOV128,
                    true,
                ),
                (
                    0x357_7048,
                    &[0x8B, 0x05, 0xC2, 0x6D, 0x5D, 0x03],
                    MOV128,
                    true,
                ),
                (
                    0x358_A94A,
                    &[0x8B, 0x05, 0x30, 0x34, 0x5C, 0x03],
                    MOV128,
                    true,
                ),
                (
                    0x358_A960,
                    &[0x8B, 0x05, 0x1E, 0x34, 0x5C, 0x03],
                    MOV128,
                    true,
                ),
            ],
        ),
        (
            "p2",
            &[
                (0x6B4_D768, ONE, HALF, false),
                (0x6B4_D868, ONE, HALF, false),
                (0x6B4_D968, ONE, HALF, false),
                (0x6B4_DA68, ONE, HALF, false),
            ],
        ),
        (
            "p2a",
            &[
                (0x6B4_D768, ONE, QUARTER, false),
                (0x6B4_D868, ONE, QUARTER, false),
                (0x6B4_D968, ONE, QUARTER, false),
                (0x6B4_DA68, ONE, QUARTER, false),
            ],
        ),
        (
            "p2b",
            &[
                (0x6B4_D768, ONE, EIGHTH, false),
                (0x6B4_D868, ONE, EIGHTH, false),
                (0x6B4_D968, ONE, EIGHTH, false),
                (0x6B4_DA68, ONE, EIGHTH, false),
            ],
        ),
        (
            "p2c",
            &[
                (0x6B4_D768, ONE, SIXTEENTH, false),
                (0x6B4_D868, ONE, SIXTEENTH, false),
                (0x6B4_D968, ONE, SIXTEENTH, false),
                (0x6B4_DA68, ONE, SIXTEENTH, false),
            ],
        ),
        (
            "p3",
            &[
                (0x6B4_D864, &[4, 0, 0, 0], &[2, 0, 0, 0], false),
                (0x6B4_D964, &[4, 0, 0, 0], &[2, 0, 0, 0], false),
            ],
        ),
        (
            "p4",
            &[
                (0x6B4_D958, &[5, 0, 0, 0], &[3, 0, 0, 0], false),
                (0x6B4_DA58, &[5, 0, 0, 0], &[3, 0, 0, 0], false),
                (0x6B4_DB58, &[5, 0, 0, 0], &[3, 0, 0, 0], false),
            ],
        ),
        (
            "p5",
            &[(
                0x545_1E10,
                &[0x83, 0xF9, 0x03, 0xB8, 0x03, 0x00, 0x00, 0x00],
                &[0x48, 0x8D, 0x05, 0x49, 0xB9, 0x6F, 0x01, 0xC3],
                true,
            )],
        ),
        // The volumetrics (the ray-marched clouds and fog), `analysis/host/agents/xq/budgets/REPORT.md`
        // part 2: `v1` the march's step-length scale of the row in use 200 -> 400 (read-only data the
        // title's initializer reads once); `v2` the most sun-cascade taps along a step 8 -> 4 (the
        // read of the tunable replaced by a load of 4.0); `v3` the title's own low volumetrics row
        // (the index setter always stores 0).
        (
            "v1",
            &[(
                0x616_D77C,
                &[0x00, 0x00, 0x48, 0x43],
                &[0x00, 0x00, 0xC8, 0x43],
                true,
            )],
        ),
        (
            "v2",
            &[(
                0x545_D1E4,
                &[0xC5, 0xD2, 0x2A, 0x05, 0x4C, 0x06, 0x68, 0x01],
                &[0xC5, 0xFA, 0x10, 0x05, 0x94, 0x05, 0xD1, 0x00],
                true,
            )],
        ),
        (
            "v3",
            &[(
                0x5ED_7BA0,
                &[
                    0x89, 0x0D, 0x92, 0x31, 0x5C, 0x02, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC,
                ],
                &[
                    0xC7, 0x05, 0x8E, 0x31, 0x5C, 0x02, 0x00, 0x00, 0x00, 0x00, 0xC3,
                ],
                true,
            )],
        ),
        (
            "p6",
            &[
                (0x6B4_D810, ONE3, HALF3, false),
                (0x6B4_D910, ONE3, HALF3, false),
                (0x6B4_DA10, ONE3, HALF3, false),
                (0x6B4_DB10, ONE3, HALF3, false),
            ],
        ),
    ];
    let Ok(spec) = std::env::var("XH_TITLE_GI") else {
        return;
    };
    for name in spec.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let Some((_, sites)) = SETS.iter().find(|(n, _)| *n == name) else {
            eprintln!(
                "[xhost] patch: XH_TITLE_GI: {name} is not one of p1..p6, p2a, p2b, p2c, v1, v2, v3; ignored"
            );
            continue;
        };
        // All of a set or none of it: check every site's bytes first.
        // SAFETY: inside the mapped image (checked).
        let fits = sites.iter().all(|&(rva, was, _, _)| {
            rva + was.len() <= size
                && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, was.len()) }
                    == was
        });
        if !fits {
            eprintln!(
                "[xhost] patch: XH_TITLE_GI={name}: the bytes are not the decoded ones; nothing of {name} changed"
            );
            continue;
        }
        let mut done = 0;
        for &(rva, _, now, code) in *sites {
            // SAFETY: the caller's; whole pages of the mapped image. Code goes back readable (it is
            // data to the arm64 host's translator), data stays writable as the title's .data is.
            unsafe {
                let page_size = libc::sysconf(libc::_SC_PAGESIZE).max(0x1000) as usize;
                let page = (base + rva) & !(page_size - 1);
                let span = ((base + rva + now.len() + page_size - 1) & !(page_size - 1)) - page;
                if libc::mprotect(
                    page as *mut libc::c_void,
                    span,
                    libc::PROT_READ | libc::PROT_WRITE,
                ) == 0
                {
                    std::ptr::copy_nonoverlapping(now.as_ptr(), (base + rva) as *mut u8, now.len());
                    if code {
                        let back = if cfg!(target_arch = "x86_64") {
                            libc::PROT_READ | libc::PROT_EXEC
                        } else {
                            libc::PROT_READ
                        };
                        libc::mprotect(page as *mut libc::c_void, span, back);
                    }
                    done += 1;
                }
            }
        }
        eprintln!(
            "[xhost] patch: XH_TITLE_GI={name}: {done} of {} sites patched",
            sites.len()
        );
    }
}

/// `XH_TITLE_RENDER_SCALE=<s>` (off by default; 0.25 to 1.0): the size the title renders at, as
/// a fraction of its output's width and height (1920x1080, or `XH_TITLE_OUTPUT`'s). Without it the title, told it
/// is a Series S, renders at 2/3 (1280x720); `0.3334` gives 640x360, `0.5` 960x540. The sites are
/// the ones `reference/Belobug/crates/victory-loader/src/resolution.rs` documents, checked
/// against this image on disk: FidelityFX's render-size method (image+0x28EF680: both of its
/// loads of the scale, 1.0 and 2/3, are pointed at a constant written into the method's own
/// padding) and the title's own upscaler's scale (image+0x28F1E78, the Series X path). That
/// fork crashed at 0.5 because the FidelityFX library answered a jitter phase count of 0; here
/// the host answers that query itself (`victory-gpu` `metal/ffx.rs` `phase_count`).
///
/// # Safety
/// As [`apply`].
unsafe fn render_scale(base: usize, size: usize) {
    const FFX: usize = 0x28E_F680;
    const FFX_WAS: [u8; 104] = [
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xcb, 0x4c, 0x89, 0xc6,
        0x48, 0x89, 0xd7, 0x49, 0x89, 0xce, 0xe8, 0xa6, 0x5a, 0x78, 0xfd, 0x0f, 0xb6, 0xc0, 0x41,
        0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a, 0xc5, 0xfa, 0x10, 0x05, 0x28,
        0x78, 0x6d, 0x03, 0xeb, 0x08, 0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, 0xc5, 0xf2,
        0x2a, 0x54, 0x24, 0x70, 0xc5, 0xf2, 0x2a, 0xcb, 0xc5, 0xfa, 0x59, 0xc9, 0xc5, 0xfa, 0x2c,
        0xc1, 0x89, 0x07, 0xc5, 0xfa, 0x59, 0xc2, 0xc5, 0xfa, 0x2c, 0xc0, 0x89, 0x06, 0x48, 0x83,
        0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
    ];
    const OWN: usize = 0x28F_1E78;
    const OWN_WAS: [u8; 10] = [0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f];
    // (`XH_GPU_UPSCALER=native`: nothing scales the picture, so the title renders at its output's size.)
    let spec = if native_output() {
        if let Ok(asked) = std::env::var("XH_TITLE_RENDER_SCALE")
            && asked.trim().parse::<f32>().ok() != Some(1.0)
        {
            eprintln!(
                "[xhost] patch: XH_GPU_UPSCALER=native: XH_TITLE_RENDER_SCALE={asked} is not used; the title renders at its output's size"
            );
        }
        "1.0".to_owned()
    } else {
        let Ok(spec) = std::env::var("XH_TITLE_RENDER_SCALE") else {
            return;
        };
        spec
    };
    let Some(scale) = spec
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|s| (0.25..=1.0).contains(s))
    else {
        eprintln!(
            "[xhost] patch: XH_TITLE_RENDER_SCALE={spec}: expected 0.25 to 1.0; nothing changed"
        );
        return;
    };
    let out = title_output();
    let ffx = ffx_scale_code(&FFX_WAS, scale);
    let mut own = OWN_WAS;
    own[6..].copy_from_slice(&scale.to_le_bytes());
    for (what, rva, was, now) in [
        ("FidelityFX's render size", FFX, &FFX_WAS[..], &ffx[..]),
        (
            "the title's own upscaler's scale",
            OWN,
            &OWN_WAS[..],
            &own[..],
        ),
    ] {
        // SAFETY: inside the mapped image (checked).
        if rva + was.len() > size
            || unsafe { std::slice::from_raw_parts((base + rva) as *const u8, was.len()) } != was
        {
            eprintln!(
                "[xhost] patch: XH_TITLE_RENDER_SCALE={scale}: the bytes at image+{rva:#x} ({what}) are not the decoded ones; not changed"
            );
            continue;
        }
        // SAFETY: the caller's; whole pages of the mapped image; the code goes back readable (it
        // is data to the arm64 host's translator).
        let done = unsafe {
            let page_size = libc::sysconf(libc::_SC_PAGESIZE).max(0x1000) as usize;
            let page = (base + rva) & !(page_size - 1);
            let span = ((base + rva + now.len() + page_size - 1) & !(page_size - 1)) - page;
            if libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE,
            ) != 0
            {
                false
            } else {
                std::ptr::copy_nonoverlapping(now.as_ptr(), (base + rva) as *mut u8, now.len());
                let back = if cfg!(target_arch = "x86_64") {
                    libc::PROT_READ | libc::PROT_EXEC
                } else {
                    libc::PROT_READ
                };
                libc::mprotect(page as *mut libc::c_void, span, back);
                true
            }
        };
        eprintln!(
            "[xhost] patch: XH_TITLE_RENDER_SCALE={scale}: {what} (image+{rva:#x}): {} ({}x{} of {}x{})",
            if done {
                "patched"
            } else {
                "NOT patched (the page could not be written)"
            },
            (out.0 as f32 * scale) as u32,
            (out.1 as f32 * scale) as u32,
            out.0,
            out.1
        );
    }
}

/// FidelityFX's render-size method with both loads of its scale reading `scale`, written into
/// the padding after its `ret` (+0x64).
fn ffx_scale_code(was: &[u8; 104], scale: f32) -> [u8; 104] {
    const SLOT: usize = 0x64;
    let mut c = *was;
    c[SLOT..SLOT + 4].copy_from_slice(&scale.to_le_bytes());
    for load in [0x28usize, 0x32] {
        // `vmovss xmm0, [rip+d]`: 4 bytes of instruction, then the displacement from its end.
        c[load + 4..load + 8].copy_from_slice(&((SLOT as i32) - (load as i32 + 8)).to_le_bytes());
    }
    c
}

/// Patches the title's executable if it is the image the list was made for. Call after
/// the images are mapped and before any title code runs.
pub fn apply_to_main_image() {
    if std::env::var("XH_PATCH").is_ok_and(|v| v == "0") {
        eprintln!(
            "[xhost] patch: off (XH_PATCH=0); untranslated instructions are emulated by traps"
        );
        return;
    }
    let Some(m) = module::main_module() else {
        return;
    };
    // The COFF header's TimeDateStamp, from the mapped headers.
    // SAFETY: the loader mapped the image's headers at its base.
    let timestamp = unsafe {
        let pe = (m.base as *const u8)
            .add(0x3C)
            .cast::<u32>()
            .read_unaligned() as usize;
        if pe + 12 <= m.info.size_of_headers as usize {
            (m.base as *const u8)
                .add(pe + 8)
                .cast::<u32>()
                .read_unaligned()
        } else {
            0
        }
    };
    if m.name != IMAGE_NAME || timestamp != IMAGE_TIMESTAMP || m.info.size_of_image != IMAGE_SIZE {
        eprintln!(
            "[xhost] patch: {} (timestamp {timestamp:#x}, size {:#x}) is not the image the site list is for; nothing patched",
            m.name, m.info.size_of_image
        );
        return;
    }
    let sites = parse_sites(SITES);
    // Routines must be within reach of a 32-bit call: just above the image.
    const ROOM: usize = 0x2000;
    let hint = (m.base + m.size + 0xFFFF) & !0xFFFF;
    // SAFETY: an anonymous mapping of our own; the hint is only a wish.
    let area = unsafe {
        libc::mmap(
            hint as *mut libc::c_void,
            ROOM,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    let mut routines = (area != libc::MAP_FAILED).then(|| Routines {
        at: area as *mut u8,
        len: ROOM,
        used: 0,
    });
    // SAFETY: the image is mapped and none of its code has run yet.
    let counts = unsafe { apply(m.base, m.size, &sites, routines.as_mut()) };
    if let Some(r) = &routines {
        // SAFETY: our own mapping; from now on it only executes.
        unsafe {
            libc::mprotect(
                r.at as *mut libc::c_void,
                r.len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
    }
    eprintln!(
        "[xhost] patch: {} of {} listed sites replaced before the title runs: {} clwb (NOP), {} clzero loops and {} insertq (routines at {:#x}); {} mismatched, {} out of reach",
        counts.clwb + counts.clzero_loops + counts.insertq,
        sites.len(),
        counts.clwb,
        counts.clzero_loops,
        counts.insertq,
        routines.as_ref().map_or(0, |r| r.at as usize),
        counts.mismatched,
        counts.out_of_reach
    );
}

/// The start-time switches' sites, read as instructions (pure: no image needed).
#[cfg(test)]
mod title_switch_tests {
    use super::*;

    /// Where a `jcc rel32` (`0F 8x`) or `jmp rel32` (`E9`) at `rva` goes.
    fn jump_target(rva: usize, code: &[u8]) -> usize {
        let (len, rel) = match code {
            [0x0F, 0x80..=0x8F, d @ ..] => (6, &d[..4]),
            [0xE9, d @ ..] => (5, &d[..4]),
            _ => panic!("not a jump: {code:02x?}"),
        };
        (rva as i64 + len + i64::from(i32::from_le_bytes(rel.try_into().unwrap()))) as usize
    }

    #[test]
    fn the_filler_skips_jump_where_the_decoded_branch_went() {
        for (rva, was, now) in [RT_SUN[2], RT_LOCAL_FILL[0]] {
            assert_eq!(was.len(), now.len());
            assert_eq!(
                jump_target(rva, now),
                jump_target(rva, was),
                "image+{rva:#x}"
            );
            assert_eq!(now[5], 0x90, "the byte after the 5-byte jmp is a NOP");
        }
        // The ends the decode names: the sun filler's unlock, the local filler's list clearing.
        assert_eq!(jump_target(RT_SUN[2].0, RT_SUN[2].2), 0x22_A84B);
        assert_eq!(
            jump_target(RT_LOCAL_FILL[0].0, RT_LOCAL_FILL[0].2),
            0x107_8753
        );
    }

    #[test]
    fn the_gates_answer_false_from_their_first_bytes() {
        for (rva, was, now) in [RT_ALL[0], RT_SUN[0], RT_SUN[1], RT_LOCAL[0]] {
            assert_eq!(now, FALSE, "image+{rva:#x}");
            assert!(was.len() >= now.len());
        }
    }

    #[test]
    fn the_scene_list_is_read_as_documented() {
        assert_eq!(
            parse_rt_scenes("0"),
            (
                RtScenes {
                    all: true,
                    ..Default::default()
                },
                vec![]
            )
        );
        assert_eq!(
            parse_rt_scenes(" no_sun , no_local,"),
            (
                RtScenes {
                    no_sun: true,
                    no_local: true,
                    ..Default::default()
                },
                vec![]
            )
        );
        assert_eq!(
            parse_rt_scenes("gi,no_local"),
            (
                RtScenes {
                    no_local: true,
                    ..Default::default()
                },
                vec!["gi".to_owned()]
            )
        );
        assert_eq!(parse_rt_scenes(""), (RtScenes::default(), vec![]));
    }

    /// The calls and loads of the title's block are the ones the replacement keeps.
    #[test]
    fn the_output_code_keeps_the_titles_path_for_a_changed_size() {
        let target = |code: &[u8], op_end: usize| {
            (OUTPUT + op_end) as i64
                + i64::from(i32::from_le_bytes(
                    code[op_end - 4..op_end].try_into().unwrap(),
                ))
        };
        let b = OUTPUT_WAS;
        assert_eq!(target(&b, 27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(&b, 50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(&b, 61), HEIGHT_CHANGED as i64);
        assert_eq!(target(&b, 41), SCREEN_HEIGHT as i64);
        let c = output_code(2560, 1600);
        assert_eq!((c[0], &c[1..5]), (0xb8, &2560u32.to_le_bytes()[..]));
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!((c[11], &c[12..16]), (0xbf, &1600u32.to_le_bytes()[..]));
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        assert_eq!(target(&c, 28), SCREEN_HEIGHT as i64);
        assert_eq!((c[32], target(&c, 37)), (0xe8, SET_SCREEN_SIZE as i64));
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the block's end");
        assert_eq!((c[43], target(&c, 48)), (0xe8, HEIGHT_CHANGED as i64));
        assert_eq!(
            (c[48], 50 + c[49] as usize),
            (0xeb, 61),
            "jmp lands at the block's end"
        );
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn the_default_size_code_changes_the_two_numbers_only() {
        assert_eq!(default_size_code(1920, 1080), DEFAULT_SIZE_WAS);
        let c = default_size_code(2560, 1600);
        assert_eq!(
            u64::from_le_bytes(c[2..10].try_into().unwrap()),
            2560 | 1600 << 32
        );
        assert_eq!(
            (&c[..2], &c[10..]),
            (&DEFAULT_SIZE_WAS[..2], &DEFAULT_SIZE_WAS[10..])
        );
    }

    #[test]
    fn the_mode_entry_keeps_its_rate_and_the_screen_gives_1080_lines() {
        assert_eq!(mode_entry(1920, 1080), MODE_ENTRY_WAS);
        let m = mode_entry(1728, 1080);
        assert_eq!(
            (
                u32::from_le_bytes(m[..4].try_into().unwrap()),
                u32::from_le_bytes(m[4..8].try_into().unwrap())
            ),
            (1728, 1080)
        );
        assert_eq!(m[8..], MODE_ENTRY_WAS[8..]);
        assert_eq!(
            screen_output((1470.0, 919.0)),
            Some((1728, 1080)),
            "16:10 below the camera housing"
        );
        assert_eq!(screen_output((1512.0, 945.0)), Some((1728, 1080)));
        assert_eq!(screen_output((1920.0, 1080.0)), None, "the title's own");
        assert_eq!(screen_output((3440.0, 1440.0)), Some((2580, 1080)));
        assert_eq!(screen_output((0.0, 0.0)), None);
        assert_eq!(screen_output((f64::NAN, 900.0)), None);
    }

    #[test]
    fn output_sizes_are_read_and_the_pool_grows_with_them() {
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1600 "), Some((2560, 1600)));
        assert_eq!(parse_output("1728x1080"), Some((1728, 1080)));
        assert_eq!(parse_output("1727x1080"), None, "odd");
        assert_eq!(parse_output("320x200"), None);
        assert_eq!(parse_output("1080p"), None);
        assert_eq!(pool_bytes(1280, 720), 0x520_0000);
        assert_eq!(pool_bytes(1920, 1080), 0x520_0000);
        let big = pool_bytes(2560, 1600);
        assert!(big > 0x520_0000 * 2 && big % 0x1_0000 == 0, "{big:#x}");
        assert!(pool_bytes(3840, 2160) >= 0x520_0000 * 5);
    }

    #[test]
    fn the_render_scale_loads_read_the_constant_in_the_padding() {
        let mut was = [0u8; 104];
        // Only the two loads' displacements and the padding matter here.
        let code = ffx_scale_code(&was, 0.4448);
        for load in [0x28usize, 0x32] {
            let disp = i32::from_le_bytes(code[load + 4..load + 8].try_into().unwrap());
            assert_eq!(load as i32 + 8 + disp, 0x64);
        }
        assert_eq!(
            f32::from_le_bytes(code[0x64..0x68].try_into().unwrap()),
            0.4448
        );
        was[0] = 1;
        assert_eq!(
            ffx_scale_code(&was, 0.5)[0],
            1,
            "the rest is left as it was"
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::insn::EMULATED;
    use std::sync::atomic::Ordering;

    #[test]
    fn the_checked_in_list_is_well_formed() {
        let sites = parse_sites(SITES);
        assert_eq!(sites.iter().filter(|s| s.kind == Kind::Clwb).count(), 8);
        assert_eq!(
            sites.iter().filter(|s| s.kind == Kind::ClzeroLoop).count(),
            6
        );
        assert_eq!(sites.iter().filter(|s| s.kind == Kind::Insertq).count(), 19);
        for s in &sites {
            match s.kind {
                Kind::Clwb => assert!(is_clwb(&s.bytes), "{:#x}", s.rva),
                Kind::ClzeroLoop => assert!(clzero_loop_cmp(&s.bytes).is_some(), "{:#x}", s.rva),
                Kind::Insertq => assert!(
                    insertq_operands(&s.bytes).is_some() && s.bytes.len() >= 5,
                    "{:#x}",
                    s.rva
                ),
            }
            assert!(u64::from(s.rva) + s.bytes.len() as u64 <= u64::from(IMAGE_SIZE));
        }
        // Sorted and not overlapping.
        assert!(
            sites
                .windows(2)
                .all(|w| w[0].rva as usize + w[0].bytes.len() <= w[1].rva as usize)
        );
    }

    #[test]
    fn nops_have_the_asked_length_and_are_the_documented_forms() {
        for len in 1..=24 {
            assert_eq!(nops(len).len(), len);
        }
        assert_eq!(nops(4), [0x0F, 0x1F, 0x40, 0x00]);
        assert_eq!(nops(5), [0x0F, 0x1F, 0x44, 0x00, 0x00]);
        assert_eq!(nops(7), [0x0F, 0x1F, 0x80, 0, 0, 0, 0]);
        assert_eq!(&nops(10)[9..], [0x90]);
    }

    #[test]
    fn kinds_are_recognised_exactly() {
        assert!(is_clwb(&[0x66, 0x0F, 0xAE, 0x31])); // clwb [rcx]
        assert!(is_clwb(&[0x66, 0x41, 0x0F, 0xAE, 0x30])); // clwb [r8]
        assert!(
            !is_clwb(&[0x66, 0x0F, 0xAE, 0x39]),
            "clflushopt [rcx] is /7"
        );
        assert!(
            !is_clwb(&[0x66, 0x0F, 0xAE, 0xF1]),
            "register form is another instruction"
        );
        assert!(!is_clwb(&[0x0F, 0xAE, 0x31]), "without 66 it is xsaveopt");
        let good = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4,
        ];
        assert_eq!(clzero_loop_cmp(&good), Some([0x4C, 0x39, 0xD0]));
        let mut bad = good;
        bad[11] = 0xF0; // does not jump back to the clzero
        assert_eq!(clzero_loop_cmp(&bad), None);
        let mut r11 = good;
        r11[9] = 0xD8; // cmp rax, r11: the routine's scratch register
        assert_eq!(clzero_loop_cmp(&r11), None);
        let mut other = good;
        other[9] = 0xD1; // cmp rcx, r10
        assert_eq!(clzero_loop_cmp(&other), None);
    }

    /// An "image": two pages, code written into the first, the second for routines.
    unsafe fn image(code: &[u8]) -> *mut u8 {
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                0x2000,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            ) as *mut u8;
            assert_ne!(p as *mut libc::c_void, libc::MAP_FAILED);
            std::ptr::write_bytes(p, 0xCC, 0x2000);
            std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            assert_eq!(
                libc::mprotect(
                    p as *mut libc::c_void,
                    0x1000,
                    libc::PROT_READ | libc::PROT_EXEC
                ),
                0
            );
            p
        }
    }

    /// `fn(start, limit) -> (final rax, flags)`: mov rax,rdi; mov L,rsi; <loop>; pushfq; pop rdx; ret.
    fn clzero_function(cmp: [u8; 3], load_limit: &[u8]) -> (Vec<u8>, u32) {
        let mut c = vec![0x48, 0x89, 0xF8]; // mov rax, rdi
        c.extend(load_limit);
        let at = c.len() as u32;
        c.extend([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40]);
        c.extend(cmp);
        c.extend([0x72, 0xF4]);
        c.extend([0x9C, 0x5A, 0xC3]); // pushfq; pop rdx; ret
        (c, at)
    }

    #[test]
    fn a_patched_clzero_loop_does_what_the_emulated_one_does_without_traps() {
        let _serial = crate::insn::test_serial();
        const ARITH: u64 = 0x8D5; // CF PF AF ZF SF OF
        // cmp rax, r8 (mov r8, rsi) and cmp rax, rdx (mov rdx, rsi).
        for (cmp, load) in [
            ([0x4C, 0x39, 0xC0], [0x49, 0x89, 0xF0]),
            ([0x48, 0x39, 0xD0], [0x48, 0x89, 0xF2]),
        ] {
            let (code, at) = clzero_function(cmp, &load);
            unsafe {
                // The same code twice: one copy stays as it is (emulated), one is patched.
                let (plain, patched) = (image(&code), image(&code));
                let site = Site {
                    rva: at,
                    kind: Kind::ClzeroLoop,
                    bytes: code[at as usize..at as usize + 12].to_vec(),
                };
                let mut routines = Routines {
                    at: patched.add(0x1000),
                    len: 0x1000,
                    used: 0,
                };
                let counts = apply(
                    patched as usize,
                    0x1000,
                    std::slice::from_ref(&site),
                    Some(&mut routines),
                );
                assert_eq!(
                    counts,
                    Counts {
                        clzero_loops: 1,
                        ..Counts::default()
                    }
                );
                assert_eq!(
                    libc::mprotect(
                        patched.add(0x1000) as *mut libc::c_void,
                        0x1000,
                        libc::PROT_READ | libc::PROT_EXEC
                    ),
                    0
                );
                let f = |p: *mut u8| {
                    std::mem::transmute::<*mut u8, extern "sysv64" fn(u64, u64) -> u128>(p)
                };
                for span in [1u64, 64, 65, 200, 4096, 4097, 0] {
                    for offset in [0u64, 8, 63] {
                        let mut a = vec![0xAAu8; 3 * 4096];
                        let mut b = a.clone();
                        let start =
                            |v: &mut Vec<u8>| ((v.as_mut_ptr() as u64 + 4096 + 63) & !63) + offset;
                        let (sa, sb) = (start(&mut a), start(&mut b));
                        let ra = f(plain)(sa, sa + span);
                        let before = EMULATED.load(Ordering::SeqCst);
                        let rb = f(patched)(sb, sb + span);
                        assert_eq!(
                            EMULATED.load(Ordering::SeqCst),
                            before,
                            "the patched loop traps"
                        );
                        // rax relative to its start, and the arithmetic flags.
                        assert_eq!(
                            ra as u64 - sa,
                            rb as u64 - sb,
                            "span {span} offset {offset}: rax"
                        );
                        assert_eq!(
                            (ra >> 64) as u64 & ARITH,
                            (rb >> 64) as u64 & ARITH,
                            "span {span} offset {offset}: flags"
                        );
                        assert_eq!(a, b, "span {span} offset {offset}: memory");
                        assert!(a.iter().any(|&x| x == 0), "something was cleared");
                    }
                }
            }
        }
    }

    #[test]
    fn a_patched_clwb_is_a_nop_and_other_bytes_are_left_alone() {
        let _serial = crate::insn::test_serial();
        // fn(p) -> p: mov rax, rdi; clwb [rax]; clwb [rdi+8] (not listed); ret
        let code = [
            0x48, 0x89, 0xF8, 0x66, 0x0F, 0xAE, 0x30, 0x66, 0x0F, 0xAE, 0x77, 0x08, 0xC3,
        ];
        unsafe {
            let p = image(&code);
            let sites = [
                Site {
                    rva: 3,
                    kind: Kind::Clwb,
                    bytes: vec![0x66, 0x0F, 0xAE, 0x30],
                },
                // Wrong expectation: must be skipped.
                Site {
                    rva: 7,
                    kind: Kind::Clwb,
                    bytes: vec![0x66, 0x0F, 0xAE, 0x31],
                },
                // Past the image.
                Site {
                    rva: 0xFFE,
                    kind: Kind::Clwb,
                    bytes: vec![0x66, 0x0F, 0xAE, 0x30],
                },
                // Listed as clwb, but the bytes (matching) are a mov.
                Site {
                    rva: 0,
                    kind: Kind::Clwb,
                    bytes: vec![0x48, 0x89, 0xF8],
                },
            ];
            let counts = apply(p as usize, 0x1000, &sites, None);
            assert_eq!(
                counts,
                Counts {
                    clwb: 1,
                    mismatched: 3,
                    ..Counts::default()
                }
            );
            let now = std::slice::from_raw_parts(p, code.len());
            assert_eq!(&now[..3], &code[..3]);
            assert_eq!(&now[3..7], nops(4).as_slice());
            assert_eq!(&now[7..], &code[7..], "the unlisted clwb is untouched");
            let f: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(p);
            let mut word = 7u64;
            let before = EMULATED.load(Ordering::SeqCst);
            assert_eq!(f(&raw mut word as u64), &raw mut word as u64);
            assert_eq!(
                EMULATED.load(Ordering::SeqCst) - before,
                1,
                "only the unlisted clwb still traps"
            );
            assert_eq!(word, 7);
        }
    }

    /// `fn(in: *const [u64; 2 * 16], out: *mut [u64; 2 * 16])`: loads xmm0-xmm15 from `in`,
    /// runs `insn`, stores them to `out`, and returns rflags after the instruction.
    fn xmm_function(insn: &[u8]) -> (Vec<u8>, u32) {
        let mut c = Vec::new();
        let mov = |c: &mut Vec<u8>, store: bool, x: u8, base_rsi: bool| {
            // movdqu xmmX, [rdi + 16x]  /  movdqu [rsi + 16x], xmmX
            c.push(0xF3);
            if x >= 8 {
                c.push(0x44);
            }
            c.extend([
                0x0F,
                if store { 0x7F } else { 0x6F },
                0x80 | ((x & 7) << 3) | if base_rsi { 6 } else { 7 },
            ]);
            c.extend((16 * u32::from(x)).to_le_bytes());
        };
        for x in 0..16 {
            mov(&mut c, false, x, false);
        }
        c.extend([0x31, 0xC0, 0x48, 0x83, 0xE8, 0x01]); // xor eax,eax; sub rax,1 (CF, SF, AF, PF set)
        let at = c.len() as u32;
        c.extend(insn);
        c.extend([0x9C, 0x58]); // pushfq; pop rax
        for x in 0..16 {
            mov(&mut c, true, x, true);
        }
        c.push(0xC3);
        (c, at)
    }

    #[test]
    fn a_patched_insertq_does_what_the_emulated_one_does_without_traps() {
        let _serial = crate::insn::test_serial();
        // The forms the title has: different registers (some needing REX), the same
        // register twice, byte and word fields at several places.
        let forms: [&[u8]; 8] = [
            &[0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10], // insertq xmm0, xmm1, 16, 16
            &[0xF2, 0x44, 0x0F, 0x78, 0xC7, 0x18, 0x00], // insertq xmm8, xmm7, 24, 0
            &[0xF2, 0x44, 0x0F, 0x78, 0xCF, 0x08, 0x00], // insertq xmm9, xmm7, 8, 0
            &[0xF2, 0x45, 0x0F, 0x78, 0xF5, 0x10, 0x10], // insertq xmm14, xmm13, 16, 16
            &[0xF2, 0x0F, 0x78, 0xE5, 0x10, 0x30], // insertq xmm4, xmm5, 16, 48
            &[0xF2, 0x0F, 0x78, 0xC0, 0x08, 0x18], // insertq xmm0, xmm0, 8, 24
            &[0xF2, 0x0F, 0x78, 0xC9, 0x08, 0x10], // insertq xmm1, xmm1, 8, 16
            &[0xF2, 0x0F, 0x78, 0xD0, 0x20, 0x20], // insertq xmm2, xmm0, 32, 32
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for insn in forms {
            let (code, at) = xmm_function(insn);
            unsafe {
                let (plain, patched) = (image(&code), image(&code));
                // The flags an instruction that touches none leaves: the same function with
                // a NOP in its place, run natively. (The trap emulation is not the reference
                // for flags: under Rosetta they are not reliably carried across a trap when
                // nothing before the instruction consumed them.)
                let untouched = image(&xmm_function(&nops(insn.len())).0);
                let site = Site {
                    rva: at,
                    kind: Kind::Insertq,
                    bytes: insn.to_vec(),
                };
                let mut routines = Routines {
                    at: patched.add(0x1000),
                    len: 0x1000,
                    used: 0,
                };
                let counts = apply(
                    patched as usize,
                    0x1000,
                    std::slice::from_ref(&site),
                    Some(&mut routines),
                );
                assert_eq!(
                    counts,
                    Counts {
                        insertq: 1,
                        ..Counts::default()
                    },
                    "{insn:02x?}"
                );
                assert_eq!(
                    libc::mprotect(
                        patched.add(0x1000) as *mut libc::c_void,
                        0x1000,
                        libc::PROT_READ | libc::PROT_EXEC
                    ),
                    0
                );
                let f = |p: *mut u8| {
                    std::mem::transmute::<
                        *mut u8,
                        extern "sysv64" fn(*const [u64; 32], *mut [u64; 32]) -> u64,
                    >(p)
                };
                for _ in 0..50 {
                    let input: [u64; 32] = std::array::from_fn(|_| next());
                    let (mut a, mut b) = ([0u64; 32], [0u64; 32]);
                    f(plain)(&input, &mut a);
                    let mut c = [0u64; 32];
                    let flags = f(untouched)(&input, &mut c);
                    let before = EMULATED.load(Ordering::SeqCst);
                    let fb = f(patched)(&input, &mut b);
                    assert_eq!(
                        EMULATED.load(Ordering::SeqCst),
                        before,
                        "the patched instruction traps"
                    );
                    assert_eq!(a, b, "{insn:02x?}: registers");
                    assert_eq!(fb, flags, "{insn:02x?}: flags");
                    assert_eq!(c, input, "the reference changes no register");
                    assert_ne!(a, input, "{insn:02x?}: something was inserted");
                }
            }
        }
        // Fields that run past bit 63, and the register-controlled form, are not taken.
        assert_eq!(
            insertq_operands(&[0xF2, 0x0F, 0x78, 0xC1, 0x20, 0x30]),
            None
        );
        assert_eq!(insertq_operands(&[0xF2, 0x0F, 0x79, 0xC1]), None);
        assert_eq!(
            insertq_operands(&[0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10]),
            Some((0, 1, 16, 16))
        );
        assert_eq!(
            insertq_operands(&[0xF2, 0x45, 0x0F, 0x78, 0xF5, 0x10, 0x10]),
            Some((14, 13, 16, 16))
        );
    }

    #[test]
    fn a_clzero_loop_without_room_for_its_routine_is_left_alone() {
        let (code, at) = clzero_function([0x4C, 0x39, 0xC0], &[0x49, 0x89, 0xF0]);
        unsafe {
            let p = image(&code);
            let site = Site {
                rva: at,
                kind: Kind::ClzeroLoop,
                bytes: code[at as usize..at as usize + 12].to_vec(),
            };
            let counts = apply(p as usize, 0x1000, std::slice::from_ref(&site), None);
            assert_eq!(
                counts,
                Counts {
                    out_of_reach: 1,
                    ..Counts::default()
                }
            );
            assert_eq!(std::slice::from_raw_parts(p, code.len()), code.as_slice());
            let mut tiny = Routines {
                at: p.add(0x1000),
                len: 8,
                used: 0,
            };
            assert_eq!(
                apply(
                    p as usize,
                    0x1000,
                    std::slice::from_ref(&site),
                    Some(&mut tiny)
                )
                .out_of_reach,
                1
            );
        }
    }
}
