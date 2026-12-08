//! `XH_MEM_FILE_BACKED=1` (off by default): the game's files are the second copy
//! of streamed data, so the pool pages that hold it need not be.
//!
//! What it rests on (decoded, `analysis/decoded/texture-memory.md`): every
//! streamed byte reaches the title's page pool through a DirectStorage request
//! that THIS host executes (file, offset, sizes, how it is unpacked, which pool
//! pages it lands in), and the pages of streamed textures are shown in the
//! title's GPU window only (reserved no-access for the CPU, mapped with the
//! queue's `CopyPageMappingsBatchX`) besides the page pool's own view, which
//! title code never reads. So nothing but a later request can change such a
//! page, and what a request wrote can be written again from the file.
//!
//! Kept here, per 64 KiB pool page: the pieces requests wrote (which bytes, from
//! which request). A page shown at a new title address forgets its pieces (the
//! title committed it for something new). A page is given back (fresh zero
//! memory under its pool slice, shown again at both addresses, nobody told)
//! when: it is shown in a page pool and in a GPU window and nowhere else; it
//! holds pieces and nothing unrecorded was written to it by the host; no request
//! is writing it; nothing read it through [`ensure`] or wrote it for
//! `XH_MEM_FILE_BACKED_SECS` (default 10); no no-copy buffer, target or buffer
//! resource of the backend lies over it; and every piece is texture data (a
//! BCPack request, or under a texture the backend names).
//!
//! Every host read of title memory that may be such a page calls [`ensure`]
//! first (the arena's and the buffers' no-copy wraps, the kernel reads of
//! `null::read_into`, the in-place fingerprint): the gone pieces of the pages
//! under the range are run again from their files into the pool, before the
//! read. A request that writes a page with gone pieces makes only its own bytes
//! present; the rest stays gone until asked for.
//!
//! With `XH_MEM_OWNERS=1` alone the pieces are recorded and counted and nothing
//! is given back: the census says what file every pool page was last filled
//! from, by owner, and what the switch would take.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use super::phys::PAGE64K;
use super::{freed, owners, phys, vm};

/// 1: pages are given back.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test) && std::env::var("XH_MEM_FILE_BACKED").is_ok_and(|v| v.trim() == "1")
    })
}

/// Whether requests are recorded (the switch, or the owner census).
pub fn recording() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() || owners::on())
}

/// `XH_MEM_FILE_BACKED_KEEP_REFILLED=1` (off by default): a page that had to be read
/// again from its file (someone read it after it was given back) is not given back
/// again while it shows the same thing (until it is shown at a new title address).
/// The give-back's age test sees host reads only through [`ensure`] in the last
/// `XH_MEM_FILE_BACKED_SECS`; a page the renderer reads every few seconds falls out
/// of it and is read again from its file on the replay thread, over and over.
fn keep_refilled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && std::env::var("XH_MEM_FILE_BACKED_KEEP_REFILLED").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] file-backed memory: XH_MEM_FILE_BACKED_KEEP_REFILLED=1: pages read again from their files are not given back again");
        }
        on
    })
}

fn age() -> u32 {
    static SECS: OnceLock<u32> = OnceLock::new();
    *SECS.get_or_init(|| {
        std::env::var("XH_MEM_FILE_BACKED_SECS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(10)
    })
}

/// A read request that can be run again: the file (an id of [`file`]), the
/// request's options, where in the file, the sizes, and how many bytes it wrote.
#[derive(Debug)]
pub struct Req {
    pub file: u32,
    pub options: u64,
    pub offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub len: u32,
}

/// Bits 1-4 of a request's options: BCPack data (texture blocks).
const BCPACK: u64 = 0xf << 1;

/// Runs a request again into a buffer of its `len` bytes (set by the storage layer).
pub static REFILL: OnceLock<fn(&Req, &mut [u8]) -> bool> = OnceLock::new();

/// Bytes `[lo, hi)` of a pool page hold bytes `[at, at + hi - lo)` of what `req` wrote.
#[derive(Clone, Debug)]
struct Piece {
    lo: u32,
    hi: u32,
    at: u32,
    req: Arc<Req>,
    gone: bool,
}

const F_BC: u8 = 1;
const F_PLAIN: u8 = 2;
const F_ADDRESS: u8 = 4;

#[derive(Default)]
struct Frame {
    pieces: Vec<Piece>,
    writers: u16,
    refilling: bool,
    /// Something the records cannot give again was written here.
    opaque: bool,
    /// Seconds ([`now`]) of the last write or [`ensure`].
    touched: u32,
    /// The file of the last request that wrote here, plus one (0: none).
    file: u8,
    flags: u8,
    /// Read again from its file since it was shown at its title address.
    refilled: bool,
}

struct State {
    frames: BTreeMap<u32, Frame>,
    files: Vec<String>,
}

static STATE: Mutex<State> = Mutex::new(State {
    frames: BTreeMap::new(),
    files: Vec::new(),
});
static CHANGED: Condvar = Condvar::new();
/// The pool's base (0 until a request was recorded).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Pool pages with gone pieces.
static GONE: AtomicU64 = AtomicU64::new(0);

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn base() -> Option<usize> {
    match BASE.load(Relaxed) {
        0 => {
            let b = phys::pool_range()?.0;
            BASE.store(b, Relaxed);
            Some(b)
        }
        b => Some(b),
    }
}

fn index(base: usize, q: usize) -> u32 {
    ((q - base) / PAGE64K) as u32
}

fn now() -> u32 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs() as u32
        + 1
}

/// A file the storage layer opened: its id for [`Req::file`].
pub fn file(name: &str) -> u32 {
    let mut s = state();
    let short = name.rsplit(['\\', '/']).next().unwrap_or(name);
    s.files.push(short.to_owned());
    s.files.len() as u32 - 1
}

// The title's GPU windows: the allocations the queue's page-mapping copy maps into,
// when they were reserved without CPU access.
const WINDOWS: usize = 8;
static WINDOW: [(AtomicUsize, AtomicUsize); WINDOWS] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; WINDOWS];
static WINDOW_COUNT: AtomicUsize = AtomicUsize::new(0);
static WINDOW_ODD: AtomicU64 = AtomicU64::new(0);

/// The page-mapping copy mapped pool pages into the allocation `[lo, hi)`, reserved
/// with `protect` (called under the memory manager's lock).
pub fn gpu_window(lo: usize, hi: usize, protect: u32) {
    if !recording() || in_gpu_window(lo, 1) {
        return;
    }
    if protect & 0xff != vm::PAGE_NOACCESS {
        // (An allocation the CPU may read: never taken for a GPU window.)
        if WINDOW_ODD.fetch_add(1, Relaxed) < 4 {
            eprintln!(
                "[xhost] file-backed memory: page mappings copied into {lo:#x}..{hi:#x}, reserved with protection {protect:#x}: not a GPU-only window"
            );
        }
        return;
    }
    let n = WINDOW_COUNT.load(Relaxed);
    if n < WINDOWS {
        WINDOW[n].0.store(lo, Relaxed);
        WINDOW[n].1.store(hi, Relaxed);
        WINDOW_COUNT.store(n + 1, Relaxed);
        eprintln!(
            "[xhost] file-backed memory: GPU window {lo:#x}..{hi:#x} ({} MB of addresses, protection {protect:#x})",
            (hi - lo) >> 20
        );
    }
}

/// Whether `[at, at + len)` touches a GPU window.
pub fn in_gpu_window(at: usize, len: usize) -> bool {
    let n = WINDOW_COUNT.load(Relaxed);
    WINDOW[..n]
        .iter()
        .any(|w| at < w.1.load(Relaxed) && w.0.load(Relaxed) < at.saturating_add(len))
}

fn windows() -> Vec<(usize, usize)> {
    let n = WINDOW_COUNT.load(Relaxed);
    WINDOW[..n]
        .iter()
        .map(|w| (w.0.load(Relaxed), w.1.load(Relaxed) - w.0.load(Relaxed)))
        .collect()
}

/// Takes `[lo, hi)` out of the pieces (a new write covers it).
fn cut(pieces: &mut Vec<Piece>, lo: u32, hi: u32) {
    let mut tails = Vec::new();
    pieces.retain_mut(|p| {
        if p.hi <= lo || p.lo >= hi {
            return true;
        }
        if p.lo < lo && p.hi > hi {
            tails.push(Piece {
                lo: hi,
                hi: p.hi,
                at: p.at + (hi - p.lo),
                req: p.req.clone(),
                gone: p.gone,
            });
            p.hi = lo;
            return true;
        }
        if p.lo < lo {
            p.hi = lo;
            return true;
        }
        if p.hi > hi {
            p.at += hi - p.lo;
            p.lo = hi;
            return true;
        }
        false
    });
    pieces.extend(tails);
}

/// Held while a request writes pool pages: no refill writes them meanwhile, and
/// they are not given back.
pub struct Writing(Vec<u32>);

impl Drop for Writing {
    fn drop(&mut self) {
        let mut s = state();
        for i in &self.0 {
            if let Some(f) = s.frames.get_mut(i) {
                f.writers = f.writers.saturating_sub(1);
            }
        }
        drop(s);
        CHANGED.notify_all();
    }
}

/// A request is about to write the pool pages at `pages` (pool addresses).
pub fn begin_write(pages: &[usize]) -> Option<Writing> {
    if !recording() {
        return None;
    }
    let b = base()?;
    let idx: Vec<u32> = pages
        .iter()
        .filter(|&&q| q >= b)
        .map(|&q| index(b, q))
        .collect();
    let mut s = state();
    while idx
        .iter()
        .any(|i| s.frames.get(i).is_some_and(|f| f.refilling))
    {
        s = CHANGED.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    for &i in &idx {
        s.frames.entry(i).or_default().writers += 1;
    }
    Some(Writing(idx))
}

static WRITES_INTO_GONE: AtomicU64 = AtomicU64::new(0);

/// A request wrote `len` bytes from `offset` into the first of `pages` (pool
/// addresses of consecutive 64 KiB pieces of its destination). `req`: how to do it
/// again; `None` if it cannot be (a source in memory).
pub fn written(pages: &[usize], offset: usize, len: usize, req: Option<Req>) {
    let Some(b) = base() else { return };
    let req = req.map(Arc::new);
    let t = now();
    let mut s = state();
    let mut done = 0usize;
    for (i, &q) in pages.iter().enumerate() {
        let lo = if i == 0 { offset } else { 0 };
        let hi = (offset + len).saturating_sub(i * PAGE64K).min(PAGE64K);
        if hi <= lo || q < b {
            break;
        }
        let f = s.frames.entry(index(b, q)).or_default();
        f.touched = t;
        let had_gone = f.pieces.iter().any(|p| p.gone);
        cut(&mut f.pieces, lo as u32, hi as u32);
        match &req {
            Some(r) => {
                f.pieces.push(Piece {
                    lo: lo as u32,
                    hi: hi as u32,
                    at: done as u32,
                    req: r.clone(),
                    gone: false,
                });
                f.file = (r.file.min(254) + 1) as u8;
                f.flags |= if r.options & BCPACK != 0 {
                    F_BC
                } else {
                    F_PLAIN
                };
            }
            None => f.opaque = true,
        }
        if had_gone {
            WRITES_INTO_GONE.fetch_add(1, Relaxed);
            if !f.pieces.iter().any(|p| p.gone) {
                GONE.fetch_sub(1, Relaxed);
            }
        }
        done += hi - lo;
    }
}

/// A request wrote `[at, at + len)` through a title address (CPU-visible memory):
/// noted for the census; what the pages held before cannot be given again.
pub fn written_at(at: usize, len: usize, file: Option<u32>, bcpack: bool) {
    if !recording() || len == 0 {
        return;
    }
    let Some(b) = base() else { return };
    let frames = vm::pool_frames(at, len);
    let t = now();
    let mut s = state();
    for q in frames {
        if q < b {
            continue;
        }
        let f = s.frames.entry(index(b, q)).or_default();
        f.touched = t;
        f.opaque = true;
        f.file = file.map_or(0, |i| (i.min(254) + 1) as u8);
        f.flags |= F_ADDRESS | if bcpack { F_BC } else { F_PLAIN };
    }
}

/// The host wrote title memory `[at, at + len)` itself (a read-back, a value a
/// submission leaves): if that is a GPU window's, its pages cannot be given again.
pub fn host_wrote(at: usize, len: usize) {
    if !recording() || len == 0 || !in_gpu_window(at, len) {
        return;
    }
    let Some(b) = base() else { return };
    // (The same range said many times a frame: looked up once a second.)
    {
        static SAID: Mutex<(u32, Vec<(usize, usize)>)> = Mutex::new((0, Vec::new()));
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let t = now();
        if said.0 != t {
            said.0 = t;
            said.1.clear();
        }
        if said.1.contains(&(at, len)) {
            return;
        }
        if said.1.len() < 4096 {
            said.1.push((at, len));
        }
    }
    let frames = vm::pool_frames(at, len);
    let mut s = state();
    for q in frames {
        if q >= b
            && let Some(f) = s.frames.get_mut(&index(b, q))
        {
            f.opaque = true;
        }
    }
}

/// Pool pages `[q, q + len)` are shown at a new title address (called under the
/// memory manager's lock): the title committed them for something new, what was
/// recorded for them is over. Waits for a refill of such a page to end first.
pub fn mapped(q: usize, len: usize) {
    let b = BASE.load(Relaxed);
    if b == 0 || q < b {
        return;
    }
    let (first, end) = (index(b, q), index(b, q + len));
    let mut s = state();
    loop {
        if !s.frames.range(first..end).any(|(_, f)| f.refilling) {
            break;
        }
        s = CHANGED.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    let keys: Vec<u32> = s.frames.range(first..end).map(|(&k, _)| k).collect();
    for k in keys {
        let Some(f) = s.frames.get_mut(&k) else {
            continue;
        };
        if f.pieces.iter().any(|p| p.gone) {
            GONE.fetch_sub(1, Relaxed);
        }
        if f.writers == 0 {
            s.frames.remove(&k);
        } else {
            *f = Frame {
                writers: f.writers,
                ..Frame::default()
            };
        }
    }
}

static REFILLS: AtomicU64 = AtomicU64::new(0);
static REFILLED_PAGES: AtomicU64 = AtomicU64::new(0);
static REFILLED_BYTES: AtomicU64 = AtomicU64::new(0);
static REFILL_REQUESTS: AtomicU64 = AtomicU64::new(0);
static REFILL_DECODED: AtomicU64 = AtomicU64::new(0);
static REFILL_US: AtomicU64 = AtomicU64::new(0);
static REFILL_FAILED: AtomicU64 = AtomicU64::new(0);
static ENSURES: AtomicU64 = AtomicU64::new(0);

/// Who asks [`ensure`]: the arena's wrap, a kept no-copy wrap, the memory
/// directory's, a kernel read, the in-place fingerprint.
pub const SITES: [&str; 5] = [
    "arena slab",
    "kept buffer",
    "directory",
    "kernel read",
    "fingerprint in place",
];
static SITE_ASKED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static SITE_PAGES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the last [`refill_times`]: by site, the calls of [`ensure`] that read pages
/// again, the pages, and the microseconds those calls took on the asking thread (the
/// manager's lookup, waits for a refill already running, the reads and unpacking).
static SITE_REFILL_CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static SITE_REFILL_PAGES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static SITE_REFILL_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static PASS_KEPT: AtomicU64 = AtomicU64::new(0);

/// Before the host reads title memory `[at, at + len)`: what was given back of it
/// is there again when this returns, and it is not given back for a while.
pub fn ensure(site: usize, at: usize, len: usize) {
    if !on() || len == 0 || !in_gpu_window(at, len) {
        return;
    }
    let Some(b) = base() else { return };
    ENSURES.fetch_add(1, Relaxed);
    SITE_ASKED[site].fetch_add(1, Relaxed);
    let began = std::time::Instant::now();
    let frames = vm::pool_frames(at, len);
    let pages = refill(b, &frames);
    SITE_PAGES[site].fetch_add(pages, Relaxed);
    if pages > 0 {
        SITE_REFILL_CALLS[site].fetch_add(1, Relaxed);
        SITE_REFILL_PAGES[site].fetch_add(pages, Relaxed);
        SITE_REFILL_US[site].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// For `vm::times_line` (`XH_MEM_VM_TIMES=1`): the reads again from files on the
/// asking threads since the last call, by who asked.
pub fn refill_times() -> String {
    if !on() {
        return "file-backed pages: off".to_owned();
    }
    let mut out = String::from(
        "reads again from files on the asking threads (calls of ensure that read some; pages; ms):",
    );
    for (i, name) in SITES.iter().enumerate() {
        let n = SITE_REFILL_CALLS[i].swap(0, Relaxed);
        let p = SITE_REFILL_PAGES[i].swap(0, Relaxed);
        let us = SITE_REFILL_US[i].swap(0, Relaxed);
        if n > 0 {
            let _ = write!(
                out,
                " [{name}: {n}, {p} pages, {:.1} ms]",
                us as f64 / 1000.0
            );
        }
    }
    if keep_refilled() {
        let _ = write!(
            out,
            "; kept as read again: {} pages in the last pass",
            PASS_KEPT.load(Relaxed)
        );
    }
    out
}

/// For a no-copy buffer that is to be made over `[win_lo, win_hi)` because of a
/// view of `[page_lo, page_hi)` inside it: the range without the 64 KiB pages
/// beside the view that are given back (and those beyond them), so that making
/// the buffer does not read back what nobody asked for.
pub fn trim(win_lo: usize, page_lo: usize, page_hi: usize, win_hi: usize) -> (usize, usize) {
    if !on()
        || GONE.load(Relaxed) == 0
        || win_hi <= win_lo
        || !in_gpu_window(win_lo, win_hi - win_lo)
    {
        return (win_lo, win_hi);
    }
    let mut lo = (page_lo & !(PAGE64K - 1)).max(win_lo);
    while lo > win_lo {
        let s = lo.saturating_sub(PAGE64K).max(win_lo);
        if any_gone(s, lo - s) {
            break;
        }
        lo = s;
    }
    let mut hi = page_hi.next_multiple_of(PAGE64K).min(win_hi).max(page_hi);
    while hi < win_hi {
        let e = (hi + PAGE64K).min(win_hi);
        if any_gone(hi, e - hi) {
            break;
        }
        hi = e;
    }
    (lo, hi)
}

/// Whether any of `[at, at + len)` is given back now (its bytes are as they were
/// when last read: a look for changes can be skipped).
pub fn any_gone(at: usize, len: usize) -> bool {
    if GONE.load(Relaxed) == 0 || len == 0 || !in_gpu_window(at, len) {
        return false;
    }
    let Some(b) = base() else { return false };
    let frames = vm::pool_frames(at, len);
    let s = state();
    frames.iter().any(|&q| {
        q >= b
            && s.frames
                .get(&index(b, q))
                .is_some_and(|f| f.pieces.iter().any(|p| p.gone))
    })
}

type Wanted = (u32, usize, Vec<(u32, u32, u32, Arc<Req>)>);

fn refill(b: usize, pages: &[usize]) -> u64 {
    let t = now();
    let mut s = state();
    let mut refilled = 0u64;
    loop {
        let mut mine: Vec<Wanted> = Vec::new();
        let mut busy = false;
        for &q in pages {
            if q < b {
                continue;
            }
            let i = index(b, q);
            let Some(f) = s.frames.get_mut(&i) else {
                continue;
            };
            f.touched = t;
            if !f.pieces.iter().any(|p| p.gone) {
                continue;
            }
            if f.refilling || f.writers > 0 {
                busy = true;
                continue;
            }
            f.refilling = true;
            mine.push((
                i,
                q,
                f.pieces
                    .iter()
                    .filter(|p| p.gone)
                    .map(|p| (p.lo, p.hi, p.at, p.req.clone()))
                    .collect(),
            ));
        }
        if mine.is_empty() {
            if !busy {
                return refilled;
            }
            s = CHANGED.wait(s).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        drop(s);
        let began = std::time::Instant::now();
        let mut decoded: Vec<(*const Req, Option<Vec<u8>>)> = Vec::new();
        let mut good = Vec::with_capacity(mine.len());
        let mut bytes = 0u64;
        for (_, q, pieces) in &mine {
            let mut ok = true;
            for (lo, hi, at, req) in pieces {
                let key = Arc::as_ptr(req);
                let pos = decoded.iter().position(|d| d.0 == key).unwrap_or_else(|| {
                    let mut out = vec![0u8; req.len as usize];
                    let done = REFILL.get().is_some_and(|run| run(req, &mut out));
                    REFILL_REQUESTS.fetch_add(1, Relaxed);
                    REFILL_DECODED.fetch_add(u64::from(req.len), Relaxed);
                    decoded.push((key, done.then_some(out)));
                    decoded.len() - 1
                });
                let n = (hi - lo) as usize;
                match &decoded[pos].1 {
                    Some(out) if out.len() >= *at as usize + n => {
                        // SAFETY: `n` bytes inside the 64 KiB pool page at `q`, which is the
                        // pool's own memory; `refilling` keeps requests and the give-back off it.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                out.as_ptr().add(*at as usize),
                                (q + *lo as usize) as *mut u8,
                                n,
                            )
                        };
                        bytes += n as u64;
                    }
                    _ => ok = false,
                }
            }
            good.push(ok);
        }
        REFILLS.fetch_add(1, Relaxed);
        REFILLED_PAGES.fetch_add(mine.len() as u64, Relaxed);
        refilled += mine.len() as u64;
        REFILLED_BYTES.fetch_add(bytes, Relaxed);
        REFILL_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        s = state();
        for ((i, q, pieces), ok) in mine.iter().zip(good) {
            let Some(f) = s.frames.get_mut(i) else {
                continue;
            };
            f.refilling = false;
            f.refilled |= ok;
            if !ok {
                // (Said, and not tried again: the bytes stay zero.)
                if REFILL_FAILED.fetch_add(1, Relaxed) < 8 {
                    eprintln!(
                        "[xhost] file-backed memory: a pool page at {q:#x} could not be read again from its file ({} pieces)",
                        pieces.len()
                    );
                }
            }
            for p in f.pieces.iter_mut() {
                if p.gone
                    && pieces
                        .iter()
                        .any(|x| x.0 == p.lo && x.1 == p.hi && Arc::ptr_eq(&x.3, &p.req))
                {
                    p.gone = false;
                }
            }
            if !f.pieces.iter().any(|p| p.gone) {
                GONE.fetch_sub(1, Relaxed);
            }
        }
        CHANGED.notify_all();
    }
}

/// What one pass did (pool pages).
#[derive(Default, Clone, Copy)]
struct Pass {
    shown: usize,
    no_pieces: usize,
    opaque: usize,
    busy: usize,
    young: usize,
    blocked: usize,
    not_texture: usize,
    untouched: usize,
    gone_already: usize,
    dropped: usize,
    dropped_resident: usize,
    kept: usize,
    ms: u64,
}

static PASSES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static DROPPED_RESIDENT: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<Pass> = Mutex::new(Pass {
    shown: 0,
    no_pieces: 0,
    opaque: 0,
    busy: 0,
    young: 0,
    blocked: 0,
    not_texture: 0,
    untouched: 0,
    gone_already: 0,
    dropped: 0,
    dropped_resident: 0,
    kept: 0,
    ms: 0,
});

/// Sorted, joined ranges of the backend's names with these codes.
fn names(all: &[(u8, usize, usize)], pick: impl Fn(u8) -> bool) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = all
        .iter()
        .filter(|r| pick(r.0) && r.1 < r.2)
        .map(|r| (r.1, r.2))
        .collect();
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
    for (s, e) in v {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Whether any of the joined `ranges` touches `[s, e)`; whether one holds all of it.
fn touches(ranges: &[(usize, usize)], s: usize, e: usize) -> bool {
    let i = ranges.partition_point(|r| r.1 <= s);
    ranges.get(i).is_some_and(|r| r.0 < e)
}

fn holds(ranges: &[(usize, usize)], s: usize, e: usize) -> bool {
    let i = ranges.partition_point(|r| r.1 <= s);
    ranges.get(i).is_some_and(|r| r.0 <= s && r.1 >= e)
}

/// Host pages of the pool page at `q` that are resident, and compressed or swapped out.
fn in_core(q: usize) -> (usize, usize) {
    let mut vec = [0u8; 16];
    let n = PAGE64K / 16384;
    // SAFETY: `vec` has a byte for each 16 KiB host page of the 64 KiB pool page.
    if unsafe { libc::mincore(q as *const libc::c_void, PAGE64K, vec.as_mut_ptr().cast()) } != 0 {
        return (0, 0);
    }
    (
        vec[..n].iter().filter(|&&v| v & 0x1 != 0).count(),
        vec[..n]
            .iter()
            .filter(|&&v| v & 0x1 == 0 && v & 0x20 != 0)
            .count(),
    )
}

/// Why the page at `view` (its GPU-window address) is not to be given back, or
/// `None` if it may be.
fn refusal(
    f: &Frame,
    view: usize,
    t: u32,
    blockers: &[(usize, usize)],
    textures: &[(usize, usize)],
    out: &mut Pass,
) -> bool {
    if f.pieces.is_empty() {
        out.no_pieces += 1;
    } else if f.opaque {
        out.opaque += 1;
    } else if f.writers > 0 || f.refilling {
        out.busy += 1;
    } else if !f.pieces.iter().any(|p| !p.gone) {
        out.gone_already += 1;
    } else if t.saturating_sub(f.touched) < age() {
        out.young += 1;
    } else if f.refilled && keep_refilled() {
        out.kept += 1;
    } else if touches(blockers, view, view + PAGE64K) {
        out.blocked += 1;
    } else if !f.pieces.iter().filter(|p| !p.gone).all(|p| {
        p.req.options & BCPACK != 0 || holds(textures, view + p.lo as usize, view + p.hi as usize)
    }) {
        out.not_texture += 1;
    } else {
        return false;
    }
    true
}

/// One pass: the pages that may be given back are.
pub fn pass() {
    let pools = freed::pools();
    let wins = windows();
    let Some(b) = base() else { return };
    if pools.is_empty() || wins.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let all = owners::GPU_OWNERS
        .get()
        .map_or(Vec::new(), |ranges| ranges());
    let blockers = names(&all, |c| (3..=6).contains(&c) || c >= 13);
    let textures = names(&all, |c| c <= 2);
    let mut out = Pass::default();
    // 1. (the manager's lock inside) the pages shown in a pool and a GPU window only.
    // (`XH_MEM_VM_SHORT_LOCK`: the mappings are copied under the lock, the sweep is
    // made outside it, and the count of mapping changes it stands at is kept.)
    let short = vm::short_lock();
    let (shown, mut found) = if short {
        let (shown, found) = vm::gpu_only_found(&pools, &wins);
        (shown, Some(found))
    } else {
        (vm::gpu_only_pages(&pools, &wins), None)
    };
    out.shown = shown.len();
    // 2. (unlocked) those that may go, as things stand.
    let t = now();
    let mut due: Vec<(usize, usize, usize)> = Vec::new();
    {
        let s = state();
        for &(q, pool_view, view) in &shown {
            match s.frames.get(&index(b, q)) {
                None => out.no_pieces += 1,
                Some(f) => {
                    if !refusal(f, view, t, &blockers, &textures, &mut out) {
                        due.push((q, pool_view, view));
                    }
                }
            }
        }
    }
    // (`XH_MEM_VM_SHORT_LOCK`: the kernel is asked which were ever touched here,
    // outside both locks: a page untouched now that is touched by the time it is
    // given back loses nothing, the pieces' records make it again; one touched now
    // that is given back is what the pass does anyway.)
    if short {
        due.retain(|&(q, _, _)| {
            let (resident, packed) = in_core(q);
            if resident + packed == 0 {
                out.untouched += 1;
            }
            resident + packed != 0
        });
    }
    // 3. (both locks, in batches) each looked at again, and given back.
    // (`XH_MEM_VM_SHORT_LOCK`: batches of 64 under the manager's lock taken to read,
    // which no map, unmap or commit can hold meanwhile; the set of step 1 stands
    // while the count of mapping changes is the same, else it is found again under
    // this lock. Each page is still checked against it and the records here.)
    let mut scratch = Pass::default();
    for chunk in due.chunks(if short { 64 } else { 512 }) {
        let give = |still: &std::collections::HashSet<(usize, usize, usize)>| {
            let mut s = state();
            for &(q, pool_view, view) in chunk {
                if !still.contains(&(q, pool_view, view)) {
                    continue;
                }
                let Some(f) = s.frames.get_mut(&index(b, q)) else {
                    continue;
                };
                if refusal(f, view, t, &blockers, &textures, &mut scratch) {
                    continue;
                }
                let (resident, packed) = in_core(q);
                if resident + packed == 0 && !short {
                    out.untouched += 1;
                    continue;
                }
                // SAFETY: the pool page at `q` is shown at these two addresses only (looked
                // at under the manager's lock, held), and no request or refill writes it
                // (looked at under this module's lock, held).
                if !unsafe { vm::replace_quiet(q, &[pool_view, view]) } {
                    continue;
                }
                if !f.pieces.iter().any(|p| p.gone) {
                    GONE.fetch_add(1, Relaxed);
                }
                for p in f.pieces.iter_mut() {
                    p.gone = true;
                }
                out.dropped += 1;
                out.dropped_resident += usize::from(resident != 0);
            }
        };
        match found.as_mut() {
            Some(found) => vm::with_gpu_only_found(&pools, &wins, found, give),
            None => vm::with_gpu_only(&pools, &wins, give),
        }
    }
    PASS_KEPT.store(out.kept as u64, Relaxed);
    out.ms = began.elapsed().as_millis() as u64;
    PASSES.fetch_add(1, Relaxed);
    DROPPED.fetch_add(out.dropped as u64, Relaxed);
    DROPPED_RESIDENT.fetch_add(out.dropped_resident as u64, Relaxed);
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = out;
}

/// Started when the title registers a page pool.
pub fn start() {
    if !on() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("xhost-filed".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    pass();
                }
            });
    });
}

const VIEWS: [&str; 3] = [
    "pool view only (free list)",
    "GPU window only",
    "shown to the CPU",
];
const KINDS: [&str; 5] = [
    "no request",
    "BCPack requests",
    "other requests",
    "both",
    "not recorded",
];

/// For the census line: the counters, and (with the owner census) every allocated
/// pool page by where it is shown, who the backend says owns it, what lies over
/// it, the file it was last filled from and how; MB resident / compressed / never
/// touched. Then what the switch would take as things stand.
pub fn summary() -> String {
    if !recording() {
        return "file-backed pages: off".to_owned();
    }
    let mb = |pages: u64| (pages * 64) >> 10;
    let last = *LAST.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::new();
    {
        let s = state();
        let pieces: usize = s.frames.values().map(|f| f.pieces.len()).sum();
        let _ = write!(
            out,
            "file-backed pages ({}): {} pool pages with records, {} pieces, {} files; {} pages gone now",
            if on() {
                "XH_MEM_FILE_BACKED=1"
            } else {
                "recording only"
            },
            s.frames.len(),
            pieces,
            s.files.len(),
            GONE.load(Relaxed)
        );
    }
    let _ = write!(
        out,
        "; given back {} MB in all ({} MB resident then) in {} passes; read again: {} MB into {} pages in {} refills, {} requests run again ({} MB unpacked), {} ms, {} failed; {} reads asked; {} requests wrote into pages with gone pieces; last pass: {} pages GPU-window only, {} without pieces, {} not recorded whole, {} busy, {} gone already, {} young, {} under a buffer or target, {} not texture data, {} never touched, {} given back ({} resident), {} ms",
        mb(DROPPED.load(Relaxed)),
        mb(DROPPED_RESIDENT.load(Relaxed)),
        PASSES.load(Relaxed),
        REFILLED_BYTES.load(Relaxed) >> 20,
        REFILLED_PAGES.load(Relaxed),
        REFILLS.load(Relaxed),
        REFILL_REQUESTS.load(Relaxed),
        REFILL_DECODED.load(Relaxed) >> 20,
        REFILL_US.load(Relaxed) / 1000,
        REFILL_FAILED.load(Relaxed),
        ENSURES.load(Relaxed),
        WRITES_INTO_GONE.load(Relaxed),
        last.shown,
        last.no_pieces,
        last.opaque,
        last.busy,
        last.gone_already,
        last.young,
        last.blocked,
        last.not_texture,
        last.untouched,
        last.dropped,
        last.dropped_resident,
        last.ms
    );
    out.push_str("; reads asked and pages read again by who asked:");
    for (i, name) in SITES.iter().enumerate() {
        let _ = write!(
            out,
            " [{name}: {} asked, {} pages]",
            SITE_ASKED[i].load(Relaxed),
            SITE_PAGES[i].load(Relaxed)
        );
    }
    if owners::on() {
        out.push_str(&cube());
    }
    out
}

/// The pool's allocated pages by (view, owner, what lies over, file, kind).
fn cube() -> String {
    let Some(b) = base() else {
        return String::new();
    };
    let pools = freed::pools();
    let wins = windows();
    let (physical, _) = vm::owner_maps();
    let all = owners::GPU_OWNERS
        .get()
        .map_or(Vec::new(), |ranges| ranges());
    let by_owner: Vec<Vec<(usize, usize)>> = (0..7u8).map(|c| names(&all, |x| x == c)).collect();
    let resident_slabs = names(&all, |c| c == owners::SLAB_RESIDENT);
    let other_slabs = names(&all, |c| c == owners::SLAB_OTHER || c == owners::KEPT);
    let blockers = names(&all, |c| (3..=6).contains(&c) || c >= 13);
    let textures = names(&all, |c| c <= 2);
    // Every view of every pool page: (pool address, title address).
    let mut views: Vec<(usize, usize)> = Vec::new();
    for &(s, e, p) in &physical {
        let mut at = s;
        while at < e {
            views.push(((p + (at - s)) & !(PAGE64K - 1), at & !(PAGE64K - 1)));
            at = (at & !(PAGE64K - 1)) + PAGE64K;
        }
    }
    views.sort_unstable();
    views.dedup();
    let in_ranges =
        |ranges: &[(usize, usize)], a: usize| ranges.iter().any(|r| a >= r.0 && a < r.0 + r.1);
    // 1. (no lock) every allocated pool page: where it is shown, whose it is, what lies over it.
    let mut pages: Vec<(usize, u8, u8, u8, usize)> = Vec::new();
    for run in phys::allocated_runs() {
        let mut q = run.0;
        while q < run.0 + run.1 {
            let lo = views.partition_point(|v| v.0 < q);
            let outside: Vec<usize> = views[lo..]
                .iter()
                .take_while(|v| v.0 == q)
                .map(|v| v.1)
                .filter(|&a| !in_ranges(&pools, a))
                .collect();
            let view = match outside.len() {
                0 => 0u8,
                1 if in_ranges(&wins, outside[0]) => 1,
                _ => 2,
            };
            let owner = (0..7u8)
                .find(|&c| {
                    outside
                        .iter()
                        .any(|&a| touches(&by_owner[c as usize], a, a + PAGE64K))
                })
                .unwrap_or(owners::NONE);
            let over = if outside
                .iter()
                .any(|&a| touches(&resident_slabs, a, a + PAGE64K))
            {
                1u8
            } else if outside
                .iter()
                .any(|&a| touches(&other_slabs, a, a + PAGE64K))
            {
                2
            } else {
                0
            };
            pages.push((q, view, owner, over, outside.first().copied().unwrap_or(0)));
            q += PAGE64K;
        }
    }
    // 2. (this module's lock, briefly) what was recorded for each.
    let t = now();
    let mut scratch = Pass::default();
    let (noted, files): (Vec<(u8, u8, u8)>, Vec<String>) = {
        let s = state();
        let noted = pages
            .iter()
            .map(
                |&(q, view, _, _, outside)| match s.frames.get(&index(b, q)) {
                    None => (0u8, 0u8, 0u8),
                    Some(f) => {
                        let kind = if f.flags & F_ADDRESS != 0 || f.opaque {
                            4
                        } else {
                            f.flags & 3
                        };
                        // What the switch would take (the age left out), and every recorded
                        // page that only a GPU window shows.
                        let mut take = 0u8;
                        if view == 1 && !f.pieces.is_empty() && !f.opaque {
                            take = 1;
                            let old = Frame {
                                pieces: f.pieces.clone(),
                                ..Frame::default()
                            };
                            if !refusal(
                                &old,
                                outside,
                                t.max(age() + 1),
                                &blockers,
                                &textures,
                                &mut scratch,
                            ) {
                                take = 2;
                            }
                        }
                        (f.file, kind, take)
                    }
                },
            )
            .collect();
        (noted, s.files.clone())
    };
    // 3. (no lock) the kernel is asked about each.
    let mut rows: BTreeMap<(u8, u8, u8, u8, u8), [u64; 3]> = BTreeMap::new();
    let mut take = [[0u64; 3]; 2];
    let n = PAGE64K / 16384;
    for (&(q, view, owner, over, _), &(file, kind, taken)) in pages.iter().zip(&noted) {
        let (resident, packed) = in_core(q);
        let add = [
            resident as u64 * 16,
            packed as u64 * 16,
            (n - resident - packed) as u64 * 16,
        ];
        let row = rows.entry((view, owner, over, file, kind)).or_default();
        for k in 0..3 {
            row[k] += add[k];
            if taken >= 1 {
                take[1][k] += add[k];
            }
            if taken == 2 {
                take[0][k] += add[k];
            }
        }
    }
    let mut out = String::from("; pool pages by view | owner | under | file | filled by:");
    let mut sorted: Vec<_> = rows.into_iter().collect();
    sorted.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
    let mut small = [0u64; 3];
    for ((view, owner, over, file, kind), v) in sorted {
        if v.iter().sum::<u64>() < 4 << 10 {
            for k in 0..3 {
                small[k] += v[k];
            }
            continue;
        }
        let name = if file == 0 {
            "-"
        } else {
            files.get(file as usize - 1).map_or("?", |f| f.as_str())
        };
        let _ = write!(
            out,
            " [{} | {} | {} | {} | {}: {} MB = res {} cmp {} untouched {}]",
            VIEWS[view as usize],
            owners::OWNERS[owner as usize],
            ["nothing", "a resident slab", "another no-copy buffer"][over as usize],
            name,
            KINDS[kind as usize],
            v.iter().sum::<u64>() >> 10,
            v[0] >> 10,
            v[1] >> 10,
            v[2] >> 10
        );
    }
    let _ = write!(
        out,
        " [rows under 4 MB: {} MB = res {} cmp {} untouched {}]",
        small.iter().sum::<u64>() >> 10,
        small[0] >> 10,
        small[1] >> 10,
        small[2] >> 10
    );
    let _ = write!(
        out,
        "; the switch would take (age left out): {} MB = res {} cmp {} untouched {}; every recorded page only a GPU window shows: {} MB = res {} cmp {} untouched {}",
        take[0].iter().sum::<u64>() >> 10,
        take[0][0] >> 10,
        take[0][1] >> 10,
        take[0][2] >> 10,
        take[1].iter().sum::<u64>() >> 10,
        take[1][0] >> 10,
        take[1][1] >> 10,
        take[1][2] >> 10
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(lo: u32, hi: u32, at: u32, req: &Arc<Req>) -> Piece {
        Piece {
            lo,
            hi,
            at,
            req: req.clone(),
            gone: false,
        }
    }

    #[test]
    fn a_new_write_cuts_what_it_covers_out_of_the_older_pieces() {
        let r = Arc::new(Req {
            file: 0,
            options: 0,
            offset: 0,
            source_size: 0,
            intermediate_size: 0,
            len: 0x10000,
        });
        // Inside one piece: it is split, the tail's bytes of the request move on.
        let mut p = vec![piece(0x1000, 0x9000, 0x40, &r)];
        cut(&mut p, 0x3000, 0x5000);
        p.sort_by_key(|x| x.lo);
        assert_eq!(
            p.iter().map(|x| (x.lo, x.hi, x.at)).collect::<Vec<_>>(),
            [(0x1000, 0x3000, 0x40), (0x5000, 0x9000, 0x4040)]
        );
        // Over a piece's end, over one's start, and one covered whole.
        let mut p = vec![
            piece(0, 0x2000, 0, &r),
            piece(0x2000, 0x3000, 0x2000, &r),
            piece(0x3000, 0x8000, 0x3000, &r),
        ];
        cut(&mut p, 0x1000, 0x4000);
        p.sort_by_key(|x| x.lo);
        assert_eq!(
            p.iter().map(|x| (x.lo, x.hi, x.at)).collect::<Vec<_>>(),
            [(0, 0x1000, 0), (0x4000, 0x8000, 0x4000)]
        );
        // Beside: untouched.
        let mut p = vec![piece(0, 0x1000, 0, &r)];
        cut(&mut p, 0x1000, 0x2000);
        assert_eq!((p[0].lo, p[0].hi), (0, 0x1000));
    }

    #[test]
    fn joined_names_answer_touch_and_hold() {
        let n = names(&[(0, 10, 20), (1, 20, 30), (5, 0, 100), (0, 50, 60)], |c| {
            c <= 1
        });
        assert_eq!(n, [(10, 30), (50, 60)]);
        assert!(touches(&n, 29, 40) && !touches(&n, 30, 50) && touches(&n, 0, 11));
        assert!(holds(&n, 12, 28) && !holds(&n, 12, 31) && !holds(&n, 40, 45));
    }
}
