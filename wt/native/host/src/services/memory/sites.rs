//! `XH_MEM_SITES=1`: who holds malloc, by allocation site, sampled.
//!
//! malloc's zones do not name owners, and most of this process's malloc is not
//! Rust (run uc1: 2,149 MB in use, the Rust heap 763 MB): FEXCore's C++ heap,
//! Metal, Objective-C. libmalloc calls the process's `malloc_logger` hook (what
//! MallocStackLogging uses) on every allocation and free; this sets it, from
//! inside the process. About one allocation in each `PERIOD` bytes allocated (and
//! every one larger than that) is sampled: the return addresses of its first
//! frames (the frame-pointer chain) name its site, and it is remembered by address
//! until freed. Each live sample stands for `max(PERIOD, size)` bytes: the line
//! gives the sites holding most, as image+offset of each frame (symbolize with
//! `atos -o <image> -l <load address> <address>`, offline, or read the
//! `xhost+0x...` offsets against `nm -n`).
//!
//! Never allocates in the hook: fixed tables, atomics, a spin lock for new sites.
//! shortcut: samples that do not fit the table (65,536 live) are not taken, and
//! a site table of 4,096 entries; both are reported when full.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed};

const PERIOD: u64 = 256 << 10;
const FRAMES: usize = 7;
const LIVE: usize = 1 << 16;
const SITES: usize = 1 << 12;
const TOMB: usize = 1;

struct Sample {
    ptr: AtomicUsize,
    weight: AtomicU64,
    site: AtomicUsize,
}

struct Site {
    key: AtomicU64,
    frames: [AtomicUsize; FRAMES],
    live: AtomicI64,
    count: AtomicI64,
}

static SAMPLES: [Sample; LIVE] = [const {
    Sample {
        ptr: AtomicUsize::new(0),
        weight: AtomicU64::new(0),
        site: AtomicUsize::new(0),
    }
}; LIVE];
static SITE_TABLE: [Site; SITES] = [const {
    Site {
        key: AtomicU64::new(0),
        frames: [const { AtomicUsize::new(0) }; FRAMES],
        live: AtomicI64::new(0),
        count: AtomicI64::new(0),
    }
}; SITES];
static SITE_LOCK: AtomicBool = AtomicBool::new(false);
static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| std::env::var("XH_MEM_SITES").is_ok_and(|v| v.trim() == "1"))
}

type Logger = unsafe extern "C" fn(u32, usize, usize, usize, usize, u32);

const ALLOCATE: u32 = 2;
const DEALLOCATE: u32 = 4;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

/// The return addresses of the calling frames, by the frame-pointer chain.
#[inline(always)]
fn frames(out: &mut [usize; FRAMES]) {
    let mut fp: usize;
    // SAFETY: reads the frame pointer register.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("mov {}, x29", out(reg) fp)
    };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("mov {}, rbp", out(reg) fp)
    };
    // SAFETY: no arguments that can be wrong; no allocation.
    let top = unsafe { libc::pthread_get_stackaddr_np(libc::pthread_self()) } as usize;
    // Skip this hook's caller frames inside libmalloc (two), then take FRAMES.
    let mut skip = 2;
    let mut i = 0;
    while i < FRAMES && fp != 0 && fp % 16 == 0 && fp < top && top - fp < (64 << 20) {
        // SAFETY: fp lies in this thread's stack, below its top.
        let (next, ret) = unsafe { (*(fp as *const usize), *((fp + 8) as *const usize)) };
        if skip > 0 {
            skip -= 1;
        } else {
            out[i] = ret & 0x0000_ffff_ffff_ffff;
            i += 1;
        }
        if next <= fp {
            break;
        }
        fp = next;
    }
}

fn site_of(f: &[usize; FRAMES]) -> Option<usize> {
    let key = f.iter().fold(0x9e37_79b9u64, |h, &a| mix(h ^ a as u64)) | 1;
    let mut i = key as usize % SITES;
    for _ in 0..SITES {
        let k = SITE_TABLE[i].key.load(Relaxed);
        if k == key {
            return Some(i);
        }
        if k == 0 {
            while SITE_LOCK.swap(true, Relaxed) {
                std::hint::spin_loop();
            }
            let k = SITE_TABLE[i].key.load(Relaxed);
            if k == 0 {
                for (slot, &a) in SITE_TABLE[i].frames.iter().zip(f) {
                    slot.store(a, Relaxed);
                }
                SITE_TABLE[i].key.store(key, Relaxed);
            }
            SITE_LOCK.store(false, Relaxed);
            if SITE_TABLE[i].key.load(Relaxed) == key {
                return Some(i);
            }
        }
        i = (i + 1) % SITES;
    }
    None
}

fn record(ptr: usize, size: u64) {
    let before = ALLOCATED.fetch_add(size, Relaxed);
    if size < PERIOD && before / PERIOD == (before + size) / PERIOD {
        return;
    }
    let mut f = [0usize; FRAMES];
    frames(&mut f);
    let Some(site) = site_of(&f) else {
        DROPPED.fetch_add(1, Relaxed);
        return;
    };
    let weight = size.max(PERIOD);
    let mut i = mix(ptr as u64) as usize % LIVE;
    for _ in 0..64 {
        let s = &SAMPLES[i];
        let cur = s.ptr.load(Relaxed);
        if (cur == 0 || cur == TOMB)
            && s.ptr
                .compare_exchange(cur, usize::MAX, Relaxed, Relaxed)
                .is_ok()
        {
            s.weight.store(weight, Relaxed);
            s.site.store(site, Relaxed);
            s.ptr.store(ptr, Relaxed);
            SITE_TABLE[site].live.fetch_add(weight as i64, Relaxed);
            SITE_TABLE[site].count.fetch_add(1, Relaxed);
            return;
        }
        i = (i + 1) % LIVE;
    }
    DROPPED.fetch_add(1, Relaxed);
}

fn forget(ptr: usize) {
    if ptr == 0 {
        return;
    }
    let mut i = mix(ptr as u64) as usize % LIVE;
    for _ in 0..64 {
        let s = &SAMPLES[i];
        let cur = s.ptr.load(Relaxed);
        if cur == 0 {
            return;
        }
        if cur == ptr
            && s.ptr
                .compare_exchange(ptr, usize::MAX, Relaxed, Relaxed)
                .is_ok()
        {
            let site = s.site.load(Relaxed);
            let weight = s.weight.load(Relaxed);
            SITE_TABLE[site].live.fetch_sub(weight as i64, Relaxed);
            SITE_TABLE[site].count.fetch_sub(1, Relaxed);
            s.ptr.store(TOMB, Relaxed);
            return;
        }
        i = (i + 1) % LIVE;
    }
}

unsafe extern "C" fn logger(
    ty: u32,
    _zone: usize,
    arg2: usize,
    arg3: usize,
    result: usize,
    _skip: u32,
) {
    if ty & DEALLOCATE != 0 {
        // A free (arg2 the block) or the old block of a realloc.
        forget(arg2);
    }
    if ty & ALLOCATE != 0 && result != 0 {
        // A realloc's new size is arg3; an allocation's size is arg2.
        let size = if ty & DEALLOCATE != 0 { arg3 } else { arg2 };
        record(result, size as u64);
    }
}

/// Set the hook (once; nothing when off or when libmalloc has no hook).
pub fn start() {
    if !on() || ON.swap(true, Relaxed) {
        return;
    }
    // SAFETY: looking up a data symbol of libmalloc; it is a pointer to a logger.
    let at = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"malloc_logger".as_ptr()) }
        as *mut Option<Logger>;
    if at.is_null() {
        eprintln!("[xhost] XH_MEM_SITES: libmalloc has no malloc_logger here; off");
        return;
    }
    // SAFETY: the hook's own pointer, written once.
    unsafe {
        if (*at).is_some() {
            eprintln!(
                "[xhost] XH_MEM_SITES: malloc_logger is already set (MallocStackLogging?); off"
            );
            return;
        }
        *at = Some(logger);
    }
    eprintln!(
        "[xhost] XH_MEM_SITES: sampling malloc every {} KB by site",
        PERIOD >> 10
    );
}

fn place(addr: usize) -> String {
    // (Only host addresses are given to dyld: `dbg::dladdr_host`.)
    let Some(info) = crate::dbg::dladdr_host(addr).filter(|i| !i.dli_fname.is_null()) else {
        return format!("{addr:#x}");
    };
    // SAFETY: dladdr gave a C string.
    let path = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    let image = path.rsplit('/').next().unwrap_or("?").to_string();
    format!("{image}+{:#x}", addr - info.dli_fbase as usize)
}

/// The sites holding most, for the census line.
pub fn summary() -> String {
    if !ON.load(Relaxed) {
        return String::new();
    }
    let mut rows: Vec<(i64, i64, usize)> = (0..SITES)
        .filter(|&i| SITE_TABLE[i].key.load(Relaxed) != 0)
        .map(|i| {
            (
                SITE_TABLE[i].live.load(Relaxed),
                SITE_TABLE[i].count.load(Relaxed),
                i,
            )
        })
        .collect();
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let total: i64 = rows.iter().map(|r| r.0).sum();
    let mut out = format!(
        "malloc sites (sampled, {} MB live estimated, {} samples dropped):",
        total >> 20,
        DROPPED.load(Relaxed)
    );
    for &(live, count, i) in rows.iter().take(16) {
        let frames: Vec<String> = SITE_TABLE[i]
            .frames
            .iter()
            .map(|f| f.load(Relaxed))
            .filter(|&f| f != 0)
            .map(place)
            .collect();
        let _ = write!(out, " [{} MB {count}x {}]", live >> 20, frames.join(" < "));
    }
    out
}
