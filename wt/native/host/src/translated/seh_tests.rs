//! Guest exceptions through the translator, end to end: a small guest image of hand-assembled
//! x86-64 code with its unwind data and function table runs in FEXCore on the real backend
//! (`install`), and raises, catches, continues and faults through the same services and entry
//! points the title's code uses.
//!
//! The image (offsets from its base):
//!   0x000 outer       push rbx; sub rsp, 0x20; rbx = 0xB0B0; RaiseException(0xE0000002,
//!                     noncontinuable); a landing pad that returns rax + 0x1000 if rbx is
//!                     0xB0B0 again, else 0xBAD. Handler: `handler`, data: the landing's offset.
//!   0x080 outer3      the same frame, but a read of address 0x2000 instead of the raise.
//!   0x100 outer2      RaiseException(0xE0000001) that a vectored handler continues with
//!                     RBX = 0x4242; returns ebx.
//!   0x180 handler     language handler: in the search pass `RtlUnwindEx(frame, landing,
//!                     record, 0x77, context)`, from guest code; in the unwind pass "continue
//!                     search".
//!   0x200 vectored    0xE0000001: RBX = 0x4242, continue. An access violation at 0x1000:
//!                     RAX = address + 0x100 * access, Rip += 2, continue. Else search.
//!   0x280 capture     known values in rbx, rsi, r12, CF set; RtlCaptureContext(rcx).
//!   0x300 fault       `mov eax, [rcx]` (edx 0) or `mov [rcx], eax`, then eax + 5.
//!   0x380 backtrace   RtlCaptureStackBackTrace(0, 8, rcx, NULL) from a frame of its own.
//!   0x400 assertion   a leaf with a failed assertion as the title's compiler leaves them:
//!                     `xor eax, eax; int3; add eax, 5; ret`. The vectored handler continues
//!                     a breakpoint whose record address is the context's Rip (the int3
//!                     itself) with RAX = 0x30 and Rip past the int3.

use std::sync::Once;

use xenora_host::services::seh::{self, Context, RuntimeFunction};

const OUTER: usize = 0x000;
const OUTER3: usize = 0x080;
const OUTER2: usize = 0x100;
const HANDLER: usize = 0x180;
const VECTORED: usize = 0x200;
const CAPTURE: usize = 0x280;
const FAULT: usize = 0x300;
const BACKTRACE: usize = 0x380;
const ASSERTION: usize = 0x400;
const UNWIND: usize = 0x800;
const TABLE: usize = 0xC00;
const SIZE: usize = 0x1000;

/// A few bytes of x86-64 with forward 8-bit jumps to labels.
struct Asm {
    bytes: Vec<u8>,
    labels: Vec<(usize, &'static str)>,
    fixups: Vec<(usize, &'static str)>,
}

impl Asm {
    fn new() -> Asm {
        Asm {
            bytes: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }
    fn b(&mut self, bytes: &[u8]) -> &mut Asm {
        self.bytes.extend_from_slice(bytes);
        self
    }
    fn imm64(&mut self, v: u64) -> &mut Asm {
        self.b(&v.to_le_bytes())
    }
    /// `mov rax, address; call rax`.
    fn call(&mut self, address: usize) -> &mut Asm {
        self.b(&[0x48, 0xB8]).imm64(address as u64).b(&[0xFF, 0xD0])
    }
    fn label(&mut self, name: &'static str) -> &mut Asm {
        self.labels.push((self.bytes.len(), name));
        self
    }
    /// A short jump (`op` its opcode) to a label.
    fn jump(&mut self, op: u8, to: &'static str) -> &mut Asm {
        self.b(&[op, 0]);
        self.fixups.push((self.bytes.len() - 1, to));
        self
    }
    fn at(&self, name: &str) -> usize {
        self.labels.iter().find(|l| l.1 == name).expect("label").0
    }
    fn done(&mut self) -> Vec<u8> {
        for &(at, to) in &self.fixups {
            let rel = self.at(to) as isize - (at as isize + 1);
            assert!((-128..128).contains(&rel));
            self.bytes[at] = rel as i8 as u8;
        }
        self.bytes.clone()
    }
}

fn entry(name: &str) -> usize {
    seh::translated_entry(name).expect("a translated seh entry")
}

/// The frame shared by `outer` and `outer3`: `body` between the prologue and the landing.
fn frame_function(body: impl FnOnce(&mut Asm)) -> (Vec<u8>, usize) {
    let mut a = Asm::new();
    a.b(&[0x53]) // push rbx
        .b(&[0x48, 0x83, 0xEC, 0x20]) // sub rsp, 0x20
        .b(&[0xBB, 0xB0, 0xB0, 0x00, 0x00]); // mov ebx, 0xB0B0
    body(&mut a);
    a.b(&[0xB8, 0x01, 0x00, 0x00, 0x00]) // mov eax, 1 (not reached)
        .jump(0xEB, "exit")
        .label("landing")
        .b(&[0x05, 0x00, 0x10, 0x00, 0x00]) // add eax, 0x1000
        .b(&[0x81, 0xFB, 0xB0, 0xB0, 0x00, 0x00]) // cmp ebx, 0xB0B0
        .jump(0x74, "exit")
        .b(&[0xB8, 0xAD, 0x0B, 0x00, 0x00]) // mov eax, 0xBAD
        .label("exit")
        .b(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]); // add rsp, 0x20; pop rbx; ret
    let landing = a.at("landing");
    (a.done(), landing)
}

struct Image {
    base: usize,
}

impl Image {
    fn put(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= SIZE);
        // SAFETY: inside the image's mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + at) as *mut u8, bytes.len())
        };
    }
    fn addr(&self, at: usize) -> usize {
        self.base + at
    }
}

fn build() -> Image {
    // SAFETY: a fresh anonymous mapping for the image.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert!(base != libc::MAP_FAILED);
    let img = Image {
        base: base as usize,
    };

    let (outer, landing) = frame_function(|a| {
        a.b(&[0xB9, 0x02, 0x00, 0x00, 0xE0]) // mov ecx, 0xE0000002
            .b(&[0xBA, 0x01, 0x00, 0x00, 0x00]) // mov edx, 1 (EXCEPTION_NONCONTINUABLE)
            .b(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]) // xor r8d, r8d; xor r9d, r9d
            .call(entry("RaiseException"));
    });
    img.put(OUTER, &outer);
    let (outer3, landing3) = frame_function(|a| {
        a.b(&[0xB9, 0x00, 0x20, 0x00, 0x00]) // mov ecx, 0x2000
            .b(&[0x8B, 0x01]); // mov eax, [rcx]: faults
    });
    img.put(OUTER3, &outer3);

    let mut a = Asm::new();
    a.b(&[0x53, 0x48, 0x83, 0xEC, 0x20]) // push rbx; sub rsp, 0x20
        .b(&[0x31, 0xDB]) // xor ebx, ebx
        .b(&[0xB9, 0x01, 0x00, 0x00, 0xE0]) // mov ecx, 0xE0000001
        .b(&[0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]) // xor edx, edx; xor r8d, r8d; xor r9d, r9d
        .call(entry("RaiseException"))
        .b(&[0x89, 0xD8]) // mov eax, ebx
        .b(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]); // add rsp, 0x20; pop rbx; ret
    img.put(OUTER2, &a.done());

    let mut a = Asm::new();
    a.b(&[0x48, 0x83, 0xEC, 0x38]) // sub rsp, 0x38
        .b(&[0xF6, 0x41, 0x04, 0x06]) // test byte [rcx + 4], EXCEPTION_UNWINDING | EXIT_UNWIND
        .jump(0x75, "search")
        .b(&[0x4C, 0x89, 0x44, 0x24, 0x20]) // mov [rsp + 0x20], r8: the context
        .b(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]) // mov qword [rsp + 0x28], 0: no history
        .b(&[0x49, 0x8B, 0x41, 0x38]) // mov rax, [r9 + 0x38]: HandlerData
        .b(&[0x8B, 0x00]) // mov eax, [rax]: the landing's offset
        .b(&[0x49, 0x03, 0x41, 0x08]) // add rax, [r9 + 8]: + ImageBase
        .b(&[0x49, 0x89, 0xC8]) // mov r8, rcx: the record
        .b(&[0x48, 0x89, 0xD1]) // mov rcx, rdx: the target frame
        .b(&[0x48, 0x89, 0xC2]) // mov rdx, rax: the target ip
        .b(&[0x41, 0xB9, 0x77, 0x00, 0x00, 0x00]) // mov r9d, 0x77: the return value
        .call(entry("RtlUnwindEx"))
        .b(&[0xCC]) // int3: RtlUnwindEx does not return
        .label("search")
        .b(&[0xB8, 0x01, 0x00, 0x00, 0x00]) // mov eax, ExceptionContinueSearch
        .b(&[0x48, 0x83, 0xC4, 0x38, 0xC3]); // add rsp, 0x38; ret
    img.put(HANDLER, &a.done());

    let mut a = Asm::new();
    a.b(&[0x48, 0x8B, 0x01]) // mov rax, [rcx]: the record
        .b(&[0x48, 0x8B, 0x51, 0x08]) // mov rdx, [rcx + 8]: the context
        .b(&[0x81, 0x38, 0x01, 0x00, 0x00, 0xE0]) // cmp dword [rax], 0xE0000001
        .jump(0x75, "av")
        .b(&[0x48, 0xC7, 0x82, 0x90, 0, 0, 0, 0x42, 0x42, 0, 0]) // mov qword [rdx + 0x90], 0x4242: Rbx
        .jump(0xEB, "continue")
        .label("av")
        .b(&[0x81, 0x38, 0x05, 0x00, 0x00, 0xC0]) // cmp dword [rax], 0xC0000005
        .jump(0x75, "breakpoint")
        .b(&[0x48, 0x81, 0x78, 0x28, 0x00, 0x10, 0x00, 0x00]) // cmp qword [rax + 0x28], 0x1000
        .jump(0x75, "search")
        .b(&[0x48, 0x8B, 0x48, 0x28]) // mov rcx, [rax + 0x28]: the address
        .b(&[0x48, 0x8B, 0x40, 0x20]) // mov rax, [rax + 0x20]: the access
        .b(&[0x48, 0xC1, 0xE0, 0x08]) // shl rax, 8
        .b(&[0x48, 0x01, 0xC8]) // add rax, rcx
        .b(&[0x48, 0x89, 0x42, 0x78]) // mov [rdx + 0x78], rax: Rax
        .b(&[0x48, 0x83, 0x82, 0xF8, 0, 0, 0, 0x02]) // add qword [rdx + 0xF8], 2: Rip past the access
        .label("continue")
        .b(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3]) // mov eax, EXCEPTION_CONTINUE_EXECUTION; ret
        .label("search")
        .b(&[0x31, 0xC0, 0xC3]) // xor eax, eax; ret
        .label("breakpoint")
        .b(&[0x81, 0x38, 0x03, 0x00, 0x00, 0x80]) // cmp dword [rax], 0x80000003
        .jump(0x75, "search")
        .b(&[0x48, 0x8B, 0x40, 0x10]) // mov rax, [rax + 0x10]: the record's address
        .b(&[0x48, 0x3B, 0x82, 0xF8, 0, 0, 0]) // cmp rax, [rdx + 0xF8]: Rip, the int3 itself
        .jump(0x75, "search")
        .b(&[0x48, 0xC7, 0x42, 0x78, 0x30, 0, 0, 0]) // mov qword [rdx + 0x78], 0x30: Rax
        .b(&[0x48, 0x83, 0x82, 0xF8, 0, 0, 0, 0x01]) // add qword [rdx + 0xF8], 1: Rip past the int3
        .jump(0xEB, "continue");
    let vectored = a.done();
    assert!(
        vectored.len() <= CAPTURE - VECTORED,
        "the vectored handler runs into `capture`: {} bytes",
        vectored.len()
    );
    img.put(VECTORED, &vectored);

    let mut a = Asm::new();
    a.b(&[0x48, 0xC7, 0xC3, 0x11, 0x11, 0x00, 0x00]) // mov rbx, 0x1111
        .b(&[0x48, 0xC7, 0xC6, 0x22, 0x22, 0x00, 0x00]) // mov rsi, 0x2222
        .b(&[0x49, 0xC7, 0xC4, 0x33, 0x33, 0x00, 0x00]) // mov r12, 0x3333
        .b(&[0x48, 0xB8])
        .imm64(entry("RtlCaptureContext") as u64)
        .b(&[0xF9]) // stc
        .b(&[0xFF, 0xD0]) // call rax
        .label("ret")
        .b(&[0xC3]);
    let capture_ret = a.at("ret");
    img.put(CAPTURE, &a.done());

    let mut a = Asm::new();
    a.b(&[0x85, 0xD2]) // test edx, edx
        .jump(0x75, "write")
        .b(&[0x8B, 0x01]) // mov eax, [rcx]
        .b(&[0x83, 0xC0, 0x05, 0xC3]) // add eax, 5; ret
        .label("write")
        .b(&[0x89, 0x01]) // mov [rcx], eax
        .b(&[0x83, 0xC0, 0x05, 0xC3]); // add eax, 5; ret
    img.put(FAULT, &a.done());

    let mut a = Asm::new();
    a.b(&[0x48, 0x83, 0xEC, 0x28]) // sub rsp, 0x28
        .b(&[0x49, 0x89, 0xC8]) // mov r8, rcx
        .b(&[0x31, 0xC9]) // xor ecx, ecx
        .b(&[0xBA, 0x08, 0x00, 0x00, 0x00]) // mov edx, 8
        .b(&[0x45, 0x31, 0xC9]) // xor r9d, r9d
        .call(entry("RtlCaptureStackBackTrace"))
        .label("ret")
        .b(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret
    let backtrace_ret = a.at("ret");
    img.put(BACKTRACE, &a.done());

    // (No unwind data: a leaf, as the title's small helpers with assertions are.)
    img.put(ASSERTION, &[0x31, 0xC0, 0xCC, 0x83, 0xC0, 0x05, 0xC3]); // xor eax, eax; int3; add eax, 5; ret

    // UNWIND_INFO: version 1 | flags << 3, prologue size, code count, frame register; codes
    // (offset, op | info << 4); the handler's offset and its data.
    let frame_info = |landing: usize| -> Vec<u8> {
        let mut v = vec![1 | (3 << 3), 5, 2, 0, 5, 2 | (3 << 4), 1, 3 << 4]; // alloc 0x20 at 5, push rbx at 1
        v.extend_from_slice(&(HANDLER as u32).to_le_bytes());
        v.extend_from_slice(&(landing as u32).to_le_bytes());
        v
    };
    img.put(UNWIND, &frame_info(OUTER + landing));
    img.put(UNWIND + 0x40, &frame_info(OUTER3 + landing3));
    img.put(UNWIND + 0x80, &[1, 4, 1, 0, 4, 2 | (6 << 4), 0, 0]); // handler: alloc 0x38 at 4
    img.put(UNWIND + 0xC0, &[1, 4, 1, 0, 4, 2 | (4 << 4), 0, 0]); // backtrace: alloc 0x28 at 4
    let table = [
        RuntimeFunction {
            begin: OUTER as u32,
            end: OUTER3 as u32,
            unwind: UNWIND as u32,
        },
        RuntimeFunction {
            begin: OUTER3 as u32,
            end: OUTER2 as u32,
            unwind: (UNWIND + 0x40) as u32,
        },
        RuntimeFunction {
            begin: HANDLER as u32,
            end: VECTORED as u32,
            unwind: (UNWIND + 0x80) as u32,
        },
        RuntimeFunction {
            begin: BACKTRACE as u32,
            end: (BACKTRACE + 0x80) as u32,
            unwind: (UNWIND + 0xC0) as u32,
        },
    ];
    for (i, f) in table.iter().enumerate() {
        let mut b = Vec::new();
        for v in [f.begin, f.end, f.unwind] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        img.put(TABLE + i * 12, &b);
    }
    seh::add_function_table(
        img.base,
        SIZE,
        img.addr(TABLE) as *const RuntimeFunction,
        table.len(),
    );
    CAPTURE_RET.set(capture_ret).unwrap();
    BACKTRACE_RET.set(backtrace_ret).unwrap();
    img
}

static CAPTURE_RET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static BACKTRACE_RET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn setup() -> &'static Image {
    static ONCE: Once = Once::new();
    static mut IMAGE: Option<Image> = None;
    ONCE.call_once(|| {
        super::install();
        xenora_host::crash::install();
        let img = build();
        // SAFETY: (vectored handler registration is the service's own body, called directly.)
        unsafe { seh::AddVectoredExceptionHandler(1, img.addr(VECTORED)) };
        // SAFETY: written once, before any reader.
        unsafe { IMAGE = Some(img) };
    });
    // SAFETY: set above, never written again.
    unsafe { (*(&raw const IMAGE)).as_ref().unwrap() }
}

/// The translator and the fault handlers, for the other test modules of this binary (it
/// starts once a process).
pub(super) fn translator() {
    setup();
}

fn call(img: &Image, at: usize, args: &[u64]) -> u64 {
    // SAFETY: the image's own code, on this thread's guest state.
    unsafe { xenora_host::guest::call(img.addr(at), args) }
}

#[test]
fn translated_guest_exceptions_end_to_end() {
    let img = setup();

    // 1. RtlCaptureContext reports the caller's registers, Rip the return address.
    let mut ctx = seh::AlignedContext::zeroed();
    call(img, CAPTURE, &[&raw mut ctx.0 as u64]);
    let c: &Context = &ctx.0;
    assert_eq!(
        c.rip,
        img.addr(CAPTURE + CAPTURE_RET.get().unwrap()) as u64,
        "capture: rip"
    );
    assert_eq!(
        (c.gpr[seh::RBX], c.gpr[seh::RSI], c.gpr[12]),
        (0x1111, 0x2222, 0x3333),
        "capture: nonvolatile registers"
    );
    assert_eq!(c.gpr[seh::RCX], &raw const ctx.0 as u64, "capture: rcx");
    assert_eq!(c.eflags & 1, 1, "capture: CF");
    assert_eq!(c.rsp() % 16, 8, "capture: rsp after the return");
    assert_eq!(c.context_flags, seh::CONTEXT_CAPTURED);

    // 2. RtlCaptureStackBackTrace: one guest frame, the return address into `backtrace`.
    let mut trace = [0u64; 8];
    let n = call(img, BACKTRACE, &[trace.as_mut_ptr() as u64]) as u16;
    assert_eq!(n, 1, "back trace: frames {trace:x?}");
    assert_eq!(
        trace[0],
        img.addr(BACKTRACE + BACKTRACE_RET.get().unwrap()) as u64
    );

    // 3. A vectored handler continues a raised exception with a context it edited.
    assert_eq!(
        call(img, OUTER2, &[]),
        0x4242,
        "raise -> vectored handler -> continue"
    );

    // 4. A noncontinuable exception caught by a frame handler written in guest code, which
    //    unwinds to the landing pad itself (RtlUnwindEx from a nested translator entry).
    assert_eq!(
        call(img, OUTER, &[]),
        0x77 + 0x1000,
        "raise -> frame handler -> RtlUnwindEx -> landing"
    );
    // (Twice: nothing of the first one is left behind on either stack.)
    assert_eq!(call(img, OUTER, &[]), 0x77 + 0x1000, "the same again");

    // 5. Hardware faults in translated code: continued by the vectored handler with the
    //    address and the access it was told, read then write.
    assert_eq!(
        call(img, FAULT, &[0x1000, 0]),
        0x1000 + 5,
        "read fault -> vectored handler -> continue"
    );
    assert_eq!(
        call(img, FAULT, &[0x1000, 1]),
        0x1100 + 5,
        "write fault -> vectored handler -> continue"
    );

    // 6. A fault caught by a frame handler and unwound to the landing pad.
    assert_eq!(
        call(img, OUTER3, &[]),
        0x77 + 0x1000,
        "fault -> frame handler -> RtlUnwindEx -> landing"
    );

    // 7. A failed assertion's int3 in translated code is the guest's EXCEPTION_BREAKPOINT at
    //    the int3 itself (not the end of the process): the vectored handler continues past
    //    it. More often than the full reports are written, and from a nested frame.
    for _ in 0..8 {
        assert_eq!(
            call(img, ASSERTION, &[]),
            0x30 + 5,
            "int3 -> vectored handler -> continue past it"
        );
    }

    // 8. Raising and faulting still work after all of that (no state left behind).
    assert_eq!(call(img, OUTER, &[]), 0x77 + 0x1000);
    assert_eq!(call(img, FAULT, &[0x1000, 0]), 0x1005);
}

/// (Here because the library's own tests are x86-64 code and do not build on this host.)
#[test]
fn only_addresses_in_host_images_are_given_to_dyld() {
    use xenora_host::dbg;
    dbg::note_host_images();
    // This function is the executable's own code; libc's `getpid` is the shared cache's.
    assert!(dbg::in_host_image(
        only_addresses_in_host_images_are_given_to_dyld as usize
    ));
    assert!(dbg::in_host_image(libc::getpid as usize));
    assert!(dbg::dladdr_host(libc::getpid as usize).is_some());
    // A mapping of our own (as a title image, a file view or translated code is): never.
    // SAFETY: a fresh anonymous page.
    let page = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            0x4000,
            libc::PROT_READ,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as usize;
    assert!(!dbg::in_host_image(page + 8) && dbg::dladdr_host(page + 8).is_none());
    assert!(!dbg::in_host_image(0) && !dbg::in_host_image(usize::MAX));
}

#[test]
fn a_thread_dump_finds_the_guests_stack_pointer() {
    use xenora_host::dbg::guest_stack_start as start;
    let (limit, base) = (0x7000_0000usize, 0x7010_0000usize);
    // In translated code: the register FEXCore keeps RSP in, not a stale state.
    assert_eq!(
        start(base, limit, true, 0x700f_f000, 0x700f_e000),
        Some(0x700f_f000)
    );
    // In a host service: the state's (x8 is whatever the host left there).
    assert_eq!(
        start(base, limit, false, 0x1234, 0x700f_e000),
        Some(0x700f_e000)
    );
    // In the dispatcher between blocks (not block code, the state stale or empty): x8 if it is on the stack.
    assert_eq!(start(base, limit, false, 0x700f_f000, 0), Some(0x700f_f000));
    // Neither on the guest's stack (a host thread's signal, a thread with no guest yet): none.
    assert_eq!(start(base, limit, true, base, limit - 8), None);
}

/// The invariant the title's sparse pools stand on (its streaming stores keep their slots in
/// 64 KiB pages mapped with `XMemMapPhysicalPages` from a small list of physical pages:
/// image +0x2216940 maps, +0x2216a60 and +0xb18ce0 unmap): a physical page shows the same
/// bytes at every address it is mapped at, at every moment; also while the host reads title
/// memory through the kernel (`mach_vm_read_overwrite`: the GPU backend's reads, the fault
/// reports), which makes the kernel set up a copy of the range, and while another thread
/// writes.
#[test]
fn a_physical_page_shows_the_same_bytes_at_every_mapping_while_the_host_reads_it() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use xenora_host::dbg::read_mem;
    use xenora_host::services::memory::{phys, vm};
    const P: usize = phys::PAGE64K;
    const N: usize = 4;
    let pages = phys::allocate(N).expect("physical pages");
    let pool: Vec<usize> = pages
        .iter()
        .map(|&p| phys::resolve(p).expect("a pool slice"))
        .collect();
    let reserve = || {
        vm::reserve(None, N * P, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("a reservation")
    };
    let (a, b) = (reserve(), reserve());
    for i in 0..N {
        vm::map_physical(a + i * P, P, Some(pool[i])).expect("mapped at a");
        vm::map_physical(b + i * P, P, Some(pool[i])).expect("mapped at b");
    }
    let word = |base: usize, i: usize, at: usize| (base + i * P + at) as *mut u64;
    // In turn: a write at one mapping, a kernel read of the whole page at one of the three
    // views, a second write; the other views show both.
    for (round, &read_at) in [a, b, pool[0]].iter().enumerate() {
        for i in 0..N {
            // SAFETY: mapped, writable pages of this test.
            unsafe {
                word(a, i, 0x100).write(0x1111 + round as u64);
                let whole = if read_at == pool[0] {
                    pool[i]
                } else {
                    read_at + i * P
                };
                assert!(read_mem(whole, P).is_some());
                word(a, i, 0x108).write(0x2222 + round as u64);
                word(b, i, 0x110).write(0x3333 + round as u64);
                for view in [word(a, i, 0), word(b, i, 0), pool[i] as *mut u64] {
                    let at = |o: usize| view.cast::<u8>().add(o).cast::<u64>().read();
                    assert_eq!(
                        (at(0x100), at(0x108), at(0x110)),
                        (
                            0x1111 + round as u64,
                            0x2222 + round as u64,
                            0x3333 + round as u64
                        ),
                        "round {round} page {i}"
                    );
                }
            }
        }
    }
    // Together: one thread counts up through mapping a (an interlocked add, as the title's
    // pools and reference counts do), another reads the pages through the kernel at mapping b
    // and at a, for a second. Every view then holds every increment.
    static STOP: AtomicBool = AtomicBool::new(false);
    static READS: AtomicU64 = AtomicU64::new(0);
    let reader = std::thread::spawn(move || {
        while !STOP.load(Ordering::Relaxed) {
            for i in 0..N {
                assert!(read_mem(b + i * P, P).is_some() && read_mem(a + i * P, P).is_some());
                READS.fetch_add(2, Ordering::Relaxed);
            }
        }
    });
    let started = std::time::Instant::now();
    let mut writes = 0u64;
    while started.elapsed() < std::time::Duration::from_millis(1000) {
        for i in 0..N {
            // SAFETY: as above; the word is only ever touched atomically from here on.
            unsafe { (*(word(a, i, 0x200) as *const AtomicU64)).fetch_add(1, Ordering::SeqCst) };
        }
        writes += 1;
        if writes % 4096 == 0 {
            for i in 0..N {
                // SAFETY: as above.
                let (at_a, at_b) = unsafe {
                    (
                        (*(word(a, i, 0x200) as *const AtomicU64)).load(Ordering::SeqCst),
                        (*(word(b, i, 0x200) as *const AtomicU64)).load(Ordering::SeqCst),
                    )
                };
                assert_eq!(
                    at_a,
                    at_b,
                    "page {i} after {writes} writes and {} kernel reads: the mappings came apart",
                    READS.load(Ordering::Relaxed)
                );
            }
        }
    }
    STOP.store(true, Ordering::Relaxed);
    reader.join().unwrap();
    for i in 0..N {
        // SAFETY: as above.
        let seen = unsafe {
            [
                word(a, i, 0x200).read(),
                word(b, i, 0x200).read(),
                ((pool[i] + 0x200) as *const u64).read(),
            ]
        };
        assert_eq!(
            seen,
            [writes; 3],
            "page {i}: {writes} increments, {} kernel reads",
            READS.load(Ordering::Relaxed)
        );
    }
    eprintln!(
        "alias test: {writes} increments a page, {} kernel reads of 64 KiB",
        READS.load(Ordering::Relaxed)
    );
    // The title's own sequence: unmapped at one address, mapped at another: the bytes go along.
    vm::map_physical(a, P, None).expect("unmapped");
    let c = reserve();
    vm::map_physical(c, P, Some(pool[0])).expect("mapped at c");
    // SAFETY: mapped pages of this test.
    unsafe {
        assert_eq!(
            (word(c, 0, 0x200).read(), word(b, 0, 0x200).read()),
            (writes, writes)
        )
    };
}
