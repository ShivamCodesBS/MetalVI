//! The guest calling convention where the guest's code is translated (a native arm64 host).
//!
//! On x86-64 under Rosetta a guest-callable function simply has the Microsoft x64 calling
//! convention and its address goes into import tables as it is. A native host cannot do
//! that: the guest's code runs in a translator (FEXCore, `host/fexbridge`), and what the
//! guest calls is a stub of guest code, `mov r10, rcx; syscall; ret`, whose `syscall`
//! lands in the host with the guest's registers. This module is the host's side of it:
//!   * [`Frame`]: the guest's registers at such a call;
//!   * [`Arg`] and [`Ret`]: one Win64 argument taken out of a frame, a result put into it
//!     (integers and pointers in R10, RDX, R8, R9 then the stack; floats in XMM0 to XMM3
//!     by position; the result in RAX or XMM0);
//!   * [`Entry`]: a host function as the guest sees it, a static record that begins with the
//!     stub (`guest_fn!` and `#[guest]` write one beside a function: `name::ENTRY`);
//!     [`addr!`] and [`slot!`] are the address to hand the guest on either architecture,
//!     and [`call!`] how the host calls a function it holds such an address of;
//!   * [`dispatch`]: the translator's handler calls it with the stub's address;
//!   * [`Backend`]: how the host calls guest code, set once by the binary that links the
//!     translator.
//!
//! Compiled on both architectures (so the Rosetta build checks it); only the arm64 build
//! uses it. A crate of its own because the host's services and the vendored console-API
//! crates (which do not depend on each other) both hand functions to the guest.

use std::sync::{Mutex, OnceLock};

/// `#[guest]` on a hand-written `extern "win64" fn`: see the macro crate. (`guest_fn!` in the
/// host's services does the same for a function written inside it.)
pub use xh_guest_macros::guest;

/// The guest's registers at a call into the host.
pub struct Frame {
    /// RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15 (the translator's order).
    pub gregs: *mut [u64; 16],
    /// The low 128 bits of XMM0 to XMM15.
    pub xmm: *mut [[u64; 2]; 16],
    /// The stub that was called (its address): [`dispatch`] fills it in. What a marshaller
    /// shared by many stubs (the unimplemented imports') tells them apart by.
    pub stub: usize,
}

const RAX: usize = 0;
const RDX: usize = 2;
const RSP: usize = 4;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;

impl Frame {
    /// The 64 bits of integer argument `slot` (the stub moved RCX to R10; from the fifth on,
    /// above the return address and the 32 bytes of home space).
    ///
    /// # Safety
    /// The frame is the one the translator handed over, and the guest laid out that many
    /// arguments.
    pub unsafe fn int(&self, slot: usize) -> u64 {
        let gregs = unsafe { &*self.gregs };
        match slot {
            0 => gregs[R10],
            1 => gregs[RDX],
            2 => gregs[R8],
            3 => gregs[R9],
            _ => unsafe {
                ((gregs[RSP] + 0x28 + (slot as u64 - 4) * 8) as *const u64).read_unaligned()
            },
        }
    }

    /// The address the stub returns to in the guest: the caller.
    ///
    /// # Safety
    /// As [`Frame::int`].
    pub unsafe fn return_address(&self) -> u64 {
        unsafe { ((*self.gregs)[RSP] as *const u64).read_unaligned() }
    }

    /// The 64 bits of floating-point argument `slot` (XMM0 to XMM3 by position, then the
    /// stack like any other argument).
    ///
    /// # Safety
    /// As [`Frame::int`].
    pub unsafe fn float(&self, slot: usize) -> u64 {
        match slot {
            0..=3 => unsafe { (*self.xmm)[slot][0] },
            _ => unsafe { self.int(slot) },
        }
    }

    pub fn set_rax(&mut self, value: u64) {
        // SAFETY: the translator's live register array.
        unsafe { (*self.gregs)[RAX] = value };
    }

    pub fn set_xmm0(&mut self, bits: u64) {
        // SAFETY: the translator's live register array.
        unsafe { (*self.xmm)[0] = [bits, 0] };
    }
}

/// A type a guest-callable function takes: read out of argument slot `*slot`, which it
/// advances.
pub trait Arg: Sized {
    /// # Safety
    /// As [`Frame::int`].
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self;
}

/// A type a guest-callable function returns.
pub trait Ret {
    fn put(self, frame: &mut Frame);
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Arg for $t {
            unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
                let v = unsafe { frame.int(*slot) };
                *slot += 1;
                v as $t
            }
        }
        impl Ret for $t {
            fn put(self, frame: &mut Frame) {
                // (Sign- or zero-extended as the type says: the guest reads the low bits.)
                frame.set_rax(self as i64 as u64);
            }
        }
    )*};
}
integers!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

impl Arg for bool {
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
        let v = unsafe { frame.int(*slot) };
        *slot += 1;
        v as u8 != 0
    }
}
impl Ret for bool {
    fn put(self, frame: &mut Frame) {
        frame.set_rax(u64::from(self));
    }
}
impl<T> Arg for *const T {
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
        let v = unsafe { frame.int(*slot) };
        *slot += 1;
        v as usize as *const T
    }
}
impl<T> Arg for *mut T {
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
        let v = unsafe { frame.int(*slot) };
        *slot += 1;
        v as usize as *mut T
    }
}
impl<T> Ret for *const T {
    fn put(self, frame: &mut Frame) {
        frame.set_rax(self as usize as u64);
    }
}
impl<T> Ret for *mut T {
    fn put(self, frame: &mut Frame) {
        frame.set_rax(self as usize as u64);
    }
}
impl Arg for f32 {
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
        let v = unsafe { frame.float(*slot) };
        *slot += 1;
        f32::from_bits(v as u32)
    }
}
impl Arg for f64 {
    unsafe fn take(frame: &Frame, slot: &mut usize) -> Self {
        let v = unsafe { frame.float(*slot) };
        *slot += 1;
        f64::from_bits(v)
    }
}
impl Ret for f32 {
    fn put(self, frame: &mut Frame) {
        frame.set_xmm0(u64::from(self.to_bits()));
    }
}
impl Ret for f64 {
    fn put(self, frame: &mut Frame) {
        frame.set_xmm0(self.to_bits());
    }
}
impl Ret for () {
    fn put(self, _: &mut Frame) {}
}
/// A function that does not return to the guest (ExitThread, abort).
impl Ret for std::convert::Infallible {
    fn put(self, _: &mut Frame) {}
}

/// What `guest_fn!` writes beside a service: its arguments out of the frame, the call, the
/// result into the frame.
pub type Marshal = unsafe fn(&mut Frame);

/// A host function as the guest sees it: eight bytes of guest code (the stub) followed by what
/// the host needs when the stub's `syscall` arrives. `#[guest]` and `guest_fn!` put one in a
/// static beside each function (`name::ENTRY`), so the address to hand the guest is a
/// link-time constant (interface tables are statics) and nothing has to be registered: the
/// handler reads the record at the address the guest called.
#[repr(C, align(8))]
pub struct Entry {
    pub code: [u8; 8],
    pub marshal: Marshal,
    /// The function's own address, for a host caller that holds the stub ([`native_of`]).
    pub native: *const (),
}
// SAFETY: immutable after link; the pointer is a function's address.
unsafe impl Sync for Entry {}

impl Entry {
    /// `mov r10, rcx; syscall; ret`, then two bytes that mark a record of this kind.
    pub const CODE: [u8; 8] = [0x4c, 0x8b, 0xd1, 0x0f, 0x05, 0xc3, b'X', b'G'];

    pub const fn new(marshal: Marshal, native: *const ()) -> Entry {
        Entry {
            code: Entry::CODE,
            marshal,
            native,
        }
    }
}

/// A stub that carries a number instead of a record: `mov r10, rcx; mov eax, id; syscall;
/// ret`. For a family of functions too many or too generic for a record each (an interface's
/// unwritten slots): the handler registered for the id's top byte ([`set_special`]) gets the
/// id. In a static's initialiser `&special(id)` is a constant address.
pub const fn special(id: u32) -> [u8; 12] {
    let b = id.to_le_bytes();
    [
        0x4c, 0x8b, 0xd1, 0xb8, b[0], b[1], b[2], b[3], 0x0f, 0x05, 0xc3, 0xcc,
    ]
}
/// Where in a special stub its `syscall` is.
const SPECIAL_SYSCALL_AT: usize = 8;

static SPECIAL: [OnceLock<fn(u32, &mut Frame)>; 256] = [const { OnceLock::new() }; 256];

/// The handler of the special stubs whose id has `kind` as its top byte.
pub fn set_special(kind: u8, handler: fn(u32, &mut Frame)) {
    let _ = SPECIAL[kind as usize].set(handler);
}

/// A stub: `mov r10, rcx; syscall; ret`, padded to eight bytes. (`syscall` overwrites RCX and
/// R11, so the first argument travels in R10, as in an NT system-call stub.)
const STUB: [u8; 8] = [0x4c, 0x8b, 0xd1, 0x0f, 0x05, 0xc3, 0xcc, 0xcc];
/// Where in a stub the `syscall` is: the address the translator reports.
const SYSCALL_AT: usize = 3;
const STUBS: usize = 1 << 16;

struct Stubs {
    base: usize,
    /// A stub's marshaller, and the function's own address (0: none of its own, a marshaller
    /// shared by many stubs).
    marshals: Vec<(Marshal, usize)>,
}

static POOL: OnceLock<Mutex<Stubs>> = OnceLock::new();
static POOL_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn pool() -> &'static Mutex<Stubs> {
    POOL.get_or_init(|| {
        let bytes = STUBS * STUB.len();
        // SAFETY: a fresh anonymous mapping, filled below.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED, "the stub pool does not map");
        for i in 0..STUBS {
            // SAFETY: inside the mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    STUB.as_ptr(),
                    (base as usize + i * STUB.len()) as *mut u8,
                    STUB.len(),
                )
            };
        }
        // (Read-only from here: the translator reads the stubs as code and must never see
        // them change.)
        // SAFETY: the mapping made above.
        unsafe { libc::mprotect(base, bytes, libc::PROT_READ) };
        POOL_BASE.store(base as usize, std::sync::atomic::Ordering::Release);
        Mutex::new(Stubs {
            base: base as usize,
            marshals: Vec::new(),
        })
    })
}

/// A stub made at run time for `marshal`, one more each call: for a marshaller that serves
/// many stubs and tells them apart by [`Frame::stub`] (the unimplemented imports).
pub fn stub_unique(marshal: Marshal) -> usize {
    let mut pool = pool().lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        pool.marshals.len() < STUBS,
        "more host functions than stubs"
    );
    let at = pool.base + pool.marshals.len() * STUB.len();
    pool.marshals.push((marshal, 0));
    at
}

/// The record at a guest address, if the address is a host function's stub.
fn entry_at(address: usize) -> Option<&'static Entry> {
    if address == 0 || address % 8 != 0 {
        return None;
    }
    // SAFETY: eight readable bytes are asked of the kernel first (the address may be any
    // number a caller holds); a record's code bytes are then followed by its fields.
    unsafe {
        let mut code = [0u8; 8];
        if !readable(address, &mut code) || code != Entry::CODE {
            return None;
        }
        Some(&*(address as *const Entry))
    }
}

/// Reads `out.len()` bytes at `address` through the kernel: false where nothing is mapped.
unsafe fn readable(address: usize, out: &mut [u8]) -> bool {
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
    let mut got = 0u64;
    // SAFETY: the kernel copies into `out` or reports failure.
    unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            address as u64,
            out.len() as u64,
            out.as_mut_ptr() as u64,
            &mut got,
        ) == 0
            && got == out.len() as u64
    }
}

/// The marshaller of a stub made at run time ([`stub_unique`]).
fn pooled(address: usize) -> Option<Marshal> {
    let base = POOL_BASE.load(std::sync::atomic::Ordering::Acquire);
    if base == 0 || address < base || address >= base + STUBS * STUB.len() {
        return None;
    }
    let offset = address - base;
    if offset % STUB.len() != 0 {
        return None;
    }
    let pool = POOL.get()?.lock().unwrap_or_else(|e| e.into_inner());
    pool.marshals.get(offset / STUB.len()).map(|m| m.0)
}

/// Fast path for [`dispatch`]: `at` is the live `syscall` instruction address
/// FEXCore just fetched (`at = start + SYSCALL_AT`). When `start` is 8-byte
/// aligned, `[start..start+8)` lies in the exact same 8-byte aligned quadword
/// (and therefore the exact same readable page) as `at`, so we can compare
/// `Entry::CODE` directly without an XNU `mach_vm_read_overwrite` kernel trap.
unsafe fn entry_at_live(address: usize) -> Option<&'static Entry> {
    if address < 4096 || address % 8 != 0 {
        return None;
    }
    // SAFETY: `address..address+8` contains the live `syscall` instruction at
    // `address + 3` on an 8-byte aligned boundary (same page); if its 8 bytes
    // match `Entry::CODE`, it is a static `Entry` stub.
    unsafe {
        let code = *(address as *const [u8; 8]);
        if code != Entry::CODE {
            return None;
        }
        Some(&*(address as *const Entry))
    }
}

/// The marshaller behind a guest address, if the address is a stub (a function's record or
/// one made at run time).
pub fn marshal_of(address: usize) -> Option<Marshal> {
    pooled(address).or_else(|| entry_at(address).map(|e| e.marshal))
}

/// The host function behind a guest address, if the address is the stub of one: a host
/// caller holding such an address (a COM object's vtable slot, a callback the host itself
/// registered) calls the function directly.
pub fn native_of(address: usize) -> Option<usize> {
    if pooled(address).is_some() {
        return None;
    }
    entry_at(address)
        .map(|e| e.native as usize)
        .filter(|&native| native != 0)
}

/// The translator's handler: the guest executed the `syscall` at `at`. False if the address
/// is no stub's (a `syscall` of the title's own: none is expected).
///
/// # Safety
/// `frame` holds the calling guest thread's registers.
pub unsafe fn dispatch(at: usize, frame: &mut Frame) -> bool {
    let stub = at.wrapping_sub(SYSCALL_AT);
    if let Some(marshal) =
        pooled(stub).or_else(|| unsafe { entry_at_live(stub) }.map(|e| e.marshal))
    {
        frame.stub = stub;
        unsafe { marshal(frame) };
        return true;
    }
    // A special stub: `mov eax, id` before the `syscall`.
    let start = at.wrapping_sub(SPECIAL_SYSCALL_AT);
    let head = if start >= 4096 && (start >> 12) == (at >> 12) {
        // SAFETY: `start..start+8` is on the same 4 KiB page as the live `syscall` at `at`.
        Some(unsafe { std::ptr::read_unaligned(start as *const [u8; 8]) })
    } else {
        let mut buf = [0u8; 8];
        unsafe { readable(start, &mut buf) }.then_some(buf)
    };
    if let Some(head) = head
        && head[..4] == [0x4c, 0x8b, 0xd1, 0xb8]
    {
        let id = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        if let Some(handler) = SPECIAL[(id >> 24) as usize].get() {
            frame.stub = start;
            handler(id, frame);
            return true;
        }
    }
    false
}

/// How the host runs guest code: set once by the binary that links the translator.
pub struct Backend {
    /// Calls the guest function at an address with Win64 integer arguments on the calling
    /// host thread, and returns RAX.
    pub call: unsafe fn(usize, &[u64]) -> u64,
    /// The calling host thread's guest state gets this GS base (its TEB), being made first
    /// if the thread has none yet.
    pub thread_block: fn(usize),
    /// A bus error on the calling thread at a host pc, with the host's registers x0 to x30:
    /// what to add to the pc if the translator repaired its own code's access, else `None`.
    pub unaligned: unsafe fn(u64, *mut u64) -> Option<i32>,
}

static BACKEND: OnceLock<Backend> = OnceLock::new();

pub fn set_backend(backend: Backend) {
    assert!(
        BACKEND.set(backend).is_ok(),
        "the guest backend is set once"
    );
}

/// The guest images' address ranges (start, end), in the order they were loaded. Slots are
/// filled once and never change; `IMAGE_COUNT` is raised after a slot is whole.
static IMAGES: [[std::sync::atomic::AtomicUsize; 2]; 64] =
    [const { [const { std::sync::atomic::AtomicUsize::new(0) }; 2] }; 64];
static IMAGE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static IMAGE_LOCK: Mutex<()> = Mutex::new(());

/// A guest image was mapped at `base` for `size` bytes (beyond the 64th: not noted, and its
/// addresses take the stub test in [`call`], as before).
pub fn note_image(base: usize, size: usize) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let _one = IMAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n = IMAGE_COUNT.load(Acquire);
    if n < IMAGES.len() && size != 0 {
        IMAGES[n][0].store(base, Release);
        IMAGES[n][1].store(base + size, Release);
        IMAGE_COUNT.store(n + 1, Release);
    }
}

/// Whether `address` lies in a guest image ([`note_image`]). No lock, no kernel call.
pub fn in_image(address: usize) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let n = IMAGE_COUNT.load(Acquire);
    IMAGES[..n]
        .iter()
        .any(|r| r[0].load(Relaxed) <= address && address < r[1].load(Relaxed))
}

/// `XH_CPU_OLD=<list>`, read once: the old, slower paths named in the comma-separated list
/// come back, for measuring only (`stub` here; `clock` in the host's title clock).
pub fn cpu_old(what: &str) -> bool {
    static OLD: OnceLock<Vec<String>> = OnceLock::new();
    OLD.get_or_init(|| {
        let list: Vec<String> = std::env::var("XH_CPU_OLD")
            .map(|v| {
                v.split(',')
                    .map(|w| w.trim().to_string())
                    .filter(|w| !w.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if !list.is_empty() {
            eprintln!(
                "[xhost] XH_CPU_OLD={}: these old paths are back, for measuring only",
                list.join(",")
            );
        }
        list
    })
    .iter()
    .any(|w| w == what)
}

/// Calls guest code (see [`Backend::call`]).
///
/// # Safety
/// `address` is guest code following the Win64 convention with that many arguments.
pub unsafe fn call(address: usize, args: &[u64]) -> u64 {
    // Code of a guest image goes straight to the translator. The stub test below asks the
    // kernel twice whether the address is readable (`mach_vm_read_overwrite` takes the
    // address space's lock); the title's sort comparators came through it at every
    // comparison: 0.34 of a thread in run pf_1, and with the renderer off the city went
    // from 16-20 to 30 frames a second without it (runs cr_os, cr_oc). Host stubs live in
    // host statics and the anonymous stub pool, never in an image; and were one ever
    // written into an image, the translator would still run it to its `syscall`, which
    // `dispatch` hands to the same host function: slower, not wrong.
    // (`XH_CPU_OLD=stub`: the stub test for every address again.)
    if in_image(address) && !cpu_old("stub") {
        let backend = BACKEND
            .get()
            .expect("no guest backend: the binary that links the translator sets one");
        return unsafe { (backend.call)(address, args) };
    }
    // A stub of the host's own (a marshaller shared by many stubs, an interface's unwritten
    // slot) is run here, on a frame laid out as the guest would: the translator has nothing
    // to add to a host function calling a host function.
    if let Some(result) = unsafe { call_stub(address, args) } {
        return result;
    }
    let backend = BACKEND
        .get()
        .expect("no guest backend: the binary that links the translator sets one");
    unsafe { (backend.call)(address, args) }
}

/// Runs the host function behind a stub with Win64 integer arguments on a scratch frame;
/// `None` if the address is no stub.
///
/// # Safety
/// As [`call`].
pub unsafe fn call_stub(address: usize, args: &[u64]) -> Option<u64> {
    let mut head = [0u8; 4];
    let at = if marshal_of(address).is_some() {
        address + SYSCALL_AT
    } else if unsafe { readable(address, &mut head) } && head == [0x4c, 0x8b, 0xd1, 0xb8] {
        address + SPECIAL_SYSCALL_AT
    } else {
        return None;
    };
    // The guest's stack at the `syscall`: the return address, 32 bytes of home space, then
    // the fifth argument on.
    let mut stack = vec![0u64; 5 + args.len().saturating_sub(4)];
    for (i, &a) in args.iter().enumerate().skip(4) {
        stack[5 + i - 4] = a;
    }
    let mut gregs = [0u64; 16];
    for (i, &a) in args.iter().take(4).enumerate() {
        gregs[[R10, RDX, R8, R9][i]] = a;
    }
    gregs[RSP] = stack.as_ptr() as u64;
    let mut xmm = [[0u64; 2]; 16];
    let mut frame = Frame {
        gregs: &mut gregs,
        xmm: &mut xmm,
        stub: 0,
    };
    unsafe { dispatch(at, &mut frame) }.then_some(gregs[RAX])
}

/// See [`Backend::unaligned`]; `None` without a backend.
///
/// # Safety
/// From the fault's signal handler, with that signal's pc and registers.
pub unsafe fn unaligned(pc: u64, gprs: *mut u64) -> Option<i32> {
    let backend = BACKEND.get()?;
    unsafe { (backend.unaligned)(pc, gprs) }
}

/// The calling thread's TEB is at `teb` (see [`Backend::thread_block`]); nothing without a
/// backend (the unit tests).
pub fn thread_block(teb: usize) {
    if let Some(backend) = BACKEND.get() {
        (backend.thread_block)(teb);
    }
}

/// An argument the host passes when it calls guest code through the translator: its 64 bits
/// in an integer register or stack slot. (No floats: none of the host's calls into the guest
/// passes one.)
pub trait IntoGuest {
    fn bits(self) -> u64;
}
/// What such a call returns, out of RAX.
pub trait FromGuest {
    fn from_rax(rax: u64) -> Self;
}
macro_rules! through_rax {
    ($($t:ty),*) => {$(
        impl IntoGuest for $t {
            fn bits(self) -> u64 {
                self as i64 as u64
            }
        }
        impl FromGuest for $t {
            fn from_rax(rax: u64) -> Self {
                rax as $t
            }
        }
    )*};
}
through_rax!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);
impl IntoGuest for bool {
    fn bits(self) -> u64 {
        u64::from(self)
    }
}
impl FromGuest for bool {
    fn from_rax(rax: u64) -> Self {
        rax as u8 != 0
    }
}
impl<T> IntoGuest for *const T {
    fn bits(self) -> u64 {
        self as usize as u64
    }
}
impl<T> IntoGuest for *mut T {
    fn bits(self) -> u64 {
        self as usize as u64
    }
}
impl<T> FromGuest for *const T {
    fn from_rax(rax: u64) -> Self {
        rax as usize as *const T
    }
}
impl<T> FromGuest for *mut T {
    fn from_rax(rax: u64) -> Self {
        rax as usize as *mut T
    }
}
impl FromGuest for () {
    fn from_rax(_: u64) -> Self {}
}

/// The address to hand the guest for a function marked `#[guest]` (or written in
/// `guest_fn!`): the function's own on x86-64, its record's where the guest is translated.
/// `addr!(name)` is a `usize`; `slot!(name)` a `*const ()` and a constant (for an interface
/// table in a static).
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! slot {
    ($($p:ident)::+) => {
        $($p)::+ as *const ()
    };
}
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! slot {
    ($($p:ident)::+) => {
        (&raw const $($p)::+::ENTRY).cast::<()>()
    };
}
#[macro_export]
macro_rules! addr {
    ($($p:ident)::+) => {
        $crate::slot!($($p)::+) as usize
    };
}

/// The type of a pointer to a host function of the guest's convention that only the host
/// calls (never read out of guest memory): `fn_ty!(fn(A, B) -> R)`.
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! fn_ty {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { unsafe extern "win64" fn($($t),*) $(-> $r)? };
}
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! fn_ty {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { unsafe extern "C" fn($($t),*) $(-> $r)? };
}

/// The host calls a function of the guest's convention it holds the guest address of (a
/// vtable slot of a COM object, an import, a callback): `call!(address, fn(A, B) -> R, a, b)`.
/// On x86-64 the address is the function. Where the guest is translated it is a stub of a
/// host function, called directly, or guest code, called through the translator.
///
/// Unsafe: the address is such a function with that signature.
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! call {
    ($address:expr, fn($($t:ty),* $(,)?) $(-> $r:ty)? $(, $arg:expr)* $(,)?) => {{
        let function: unsafe extern "win64" fn($($t),*) $(-> $r)? = ::core::mem::transmute::<usize, _>($address as usize);
        function($($arg),*)
    }};
}
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! call {
    ($address:expr, fn($($t:ty),* $(,)?) $(-> $r:ty)? $(, $arg:expr)* $(,)?) => {{
        let address = $address as usize;
        match $crate::native_of(address) {
            Some(native) => {
                let function: unsafe extern "C" fn($($t),*) $(-> $r)? = ::core::mem::transmute::<usize, _>(native);
                function($($arg),*)
            }
            None => {
                let args: &[u64] = &[$(<$t as $crate::IntoGuest>::bits($arg)),*];
                $crate::FromGuest::from_rax($crate::call(address, args))
            }
        }
    }};
}

/// A guest thread's whole register state, as exceptions read and write it where the guest is
/// translated: x86 EFLAGS, MXCSR, the x87 control word, the low 128 bits of each vector
/// register. (The same layout as the translator's.)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15.
    pub gregs: [u64; 16],
    pub rip: u64,
    pub eflags: u32,
    pub mxcsr: u32,
    pub fcw: u16,
    pub pad: [u16; 3],
    pub xmm: [[u64; 2]; 16],
}

/// What exceptions need of the translator, on the calling host thread's guest state: set once
/// by the binary that links it (beside [`Backend`]).
pub struct Exceptions {
    /// The registers (inside a service: as the guest had them at the stub's `syscall`).
    pub state: fn() -> Option<State>,
    /// From inside a service: load the state and return to the guest at its rip, leaving every
    /// host frame down to the service that runs in the translator entry owning the state's
    /// stack. Returns only when that cannot be done.
    pub resume: unsafe fn(&State),
    /// The host frame address of the service `resume` would go back to for a guest stack
    /// pointer (host frames below it are left).
    pub resume_frame: fn(u64) -> Option<u64>,
    /// The guest stack pointer at which a walk out of the outermost frame of the next
    /// [`call`] with that many arguments arrives (just above its return address).
    pub call_return_rsp: fn(usize) -> u64,
    /// A fault in the signal handler: host pc, x0 to x30, cpsr, the 32 vector registers.
    /// `Some(state)`, the guest's at the faulting instruction, when it is in translated code.
    pub fault_state: unsafe fn(u64, &[u64; 31], u64, *const [u8; 16]) -> Option<State>,
    /// After `fault_state`: the signal returns into the translator, which goes on at the given
    /// guest rip with that state. Rewrites pc, sp and the registers; false: it cannot.
    pub fault_redirect: unsafe fn(u64, &mut u64, &mut u64, &mut [u64; 31]) -> bool,
}

static EXCEPTIONS: OnceLock<Exceptions> = OnceLock::new();

pub fn set_exceptions(exceptions: Exceptions) {
    assert!(
        EXCEPTIONS.set(exceptions).is_ok(),
        "the exception backend is set once"
    );
}

/// The exception backend, if the binary set one.
pub fn exceptions() -> Option<&'static Exceptions> {
    EXCEPTIONS.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn sample(a: u32, b: f32, c: *const u8, d: i64, e: u16, f: f64) -> i32 {
        a as i32 + b as i32 + c as usize as i32 + d as i32 + i32::from(e) + f as i32
    }

    unsafe fn sample_marshal(frame: &mut Frame) {
        let mut slot = 0;
        let r = unsafe {
            sample(
                Arg::take(frame, &mut slot),
                Arg::take(frame, &mut slot),
                Arg::take(frame, &mut slot),
                Arg::take(frame, &mut slot),
                Arg::take(frame, &mut slot),
                Arg::take(frame, &mut slot),
            )
        };
        r.put(frame);
    }

    #[test]
    fn arguments_come_from_their_win64_places() {
        // The guest stack at the `syscall`: [rsp] the return address, 32 bytes of home
        // space, then the fifth and sixth arguments.
        let stack: [u64; 8] = [0xdead, 0, 0, 0, 0, 16, 32.0f64.to_bits(), 0];
        let mut gregs = [0u64; 16];
        gregs[R10] = 1;
        gregs[R8] = 4;
        gregs[R9] = 8u64.wrapping_neg(); // d = -8
        gregs[RSP] = stack.as_ptr() as u64;
        let mut xmm = [[0u64; 2]; 16];
        xmm[1][0] = u64::from(2.0f32.to_bits());
        let mut frame = Frame {
            gregs: &mut gregs,
            xmm: &mut xmm,
            stub: 0,
        };
        static ENTRY: Entry = Entry::new(sample_marshal, sample as *const ());
        let at = &raw const ENTRY as usize;
        assert_eq!(native_of(at), Some(sample as *const () as usize));
        assert!(unsafe { dispatch(at + SYSCALL_AT, &mut frame) });
        assert_eq!(gregs[RAX] as i32, 1 + 2 + 4 - 8 + 16 + 32);
        assert!(!unsafe {
            dispatch(
                at + 1,
                &mut Frame {
                    gregs: &mut gregs,
                    xmm: &mut xmm,
                    stub: 0,
                },
            )
        });

        // A stub made at run time, and a special one.
        let unique = stub_unique(sample_marshal);
        assert_ne!(stub_unique(sample_marshal), unique);
        gregs[RAX] = 0;
        assert!(unsafe {
            dispatch(
                unique + SYSCALL_AT,
                &mut Frame {
                    gregs: &mut gregs,
                    xmm: &mut xmm,
                    stub: 0,
                },
            )
        });
        assert_eq!(gregs[RAX] as i32, 1 + 2 + 4 - 8 + 16 + 32);
        // (And the same stub called by the host itself, seven arguments.)
        assert_eq!(
            unsafe {
                call_stub(
                    unique,
                    &[1, 0, 4, 8u64.wrapping_neg(), 16, 32.0f64.to_bits(), 0],
                )
            }
            .map(|r| r as i32),
            Some(1 + 0 + 4 - 8 + 16 + 32)
        );
        static SPECIAL_STUB: [u8; 12] = special(0xfe00_1234);
        set_special(0xfe, |id, frame| frame.set_rax(u64::from(id)));
        assert!(unsafe {
            dispatch(
                &raw const SPECIAL_STUB as usize + SPECIAL_SYSCALL_AT,
                &mut Frame {
                    gregs: &mut gregs,
                    xmm: &mut xmm,
                    stub: 0,
                },
            )
        });
        assert_eq!(gregs[RAX], 0xfe00_1234);
    }

    #[test]
    fn image_ranges() {
        // (Addresses no real image of the test process can have.)
        assert!(!in_image(0x7000_1000));
        note_image(0x7000_0000, 0x2000);
        note_image(0x7100_0000, 0);
        assert!(in_image(0x7000_0000) && in_image(0x7000_1fff));
        assert!(!in_image(0x6fff_ffff) && !in_image(0x7000_2000) && !in_image(0x7100_0000));
    }
}
