//! `XH_MEM_DROP_ZERO_TARGETS=1` (off by default; `0` or unset: as before): give
//! back the title's physical pages under host-only textures (render targets,
//! depth buffers, unordered-access textures) that hold only zeros.
//!
//! Those textures live in Metal; the title's memory under them is never what the
//! picture is made of, yet run te1's census found 1.1 GB of it charged (targets
//! res 802 + cmp 105 MB, depth 144, unordered 170): the title clears or touches
//! its heaps once and the pages stay. Zero pages are given back
//! (`vm::drop_zero_pages`): they read zero afterwards as before, so nothing the
//! title or the host reads changes. Pages with data are left alone. A thread of
//! its own looks every `XH_MEM_DROP_ZERO_SECS` seconds (default 30; run wb1 at 5: 57 passes of 0.3 s gave back 5.6 GB, mostly the same pages written again); pages once
//! given back and not touched again are not read again (mincore).
//! What it gives up: see `vm::drop_zero_pages`'s shortcut (a CPU write racing
//! the remap of a zero page is lost); some CPU time a pass (a 64 KiB read per
//! touched page, the first pass the largest).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{census, vm};

static LOOKED: AtomicU64 = AtomicU64::new(0);
static DATA: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
static LAST_MS: AtomicU64 = AtomicU64::new(0);

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test)
            && std::env::var("XH_MEM_DROP_ZERO_TARGETS")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// One pass over the title memory under the live host-only textures.
pub fn pass() -> vm::ZeroPass {
    let Some(ranges) = census::GPU_RANGES.get() else {
        return vm::ZeroPass::default();
    };
    let list: Vec<(usize, usize)> = ranges()
        .into_iter()
        .filter(|&(role, _, _)| role != 0)
        .map(|(_, s, e)| (s, e))
        .collect();
    let began = std::time::Instant::now();
    let r = vm::drop_zero_pages(&list);
    LAST_MS.store(began.elapsed().as_millis() as u64, Relaxed);
    PASSES.fetch_add(1, Relaxed);
    LOOKED.store(r.looked as u64, Relaxed);
    DATA.store(r.data as u64, Relaxed);
    DROPPED.fetch_add(r.dropped as u64, Relaxed);
    AGAIN.fetch_add(r.again as u64, Relaxed);
    r
}

/// Start the thread (once; nothing when off).
pub fn start() {
    if !on() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let secs = std::env::var("XH_MEM_DROP_ZERO_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(20);
        let _ = std::thread::Builder::new()
            .name("xhost-zeros".into())
            .spawn(move || {
                // Reclaim early startup/world-entry zero target heaps promptly before
                // settling into the steady-state cadence (`mincore` skips untouched pages).
                std::thread::sleep(std::time::Duration::from_secs(secs.min(10)));
                loop {
                    pass();
                    std::thread::sleep(std::time::Duration::from_secs(secs));
                }
            });
    });
}

/// For the census line.
pub fn summary() -> String {
    if !on() {
        return "zero target pages: off".into();
    }
    let watch = watch_summary();
    let watch = if watch.is_empty() {
        watch
    } else {
        format!("; {watch}")
    };
    format!(
        "zero target pages: {} MB given back in all ({} MB of them given back before: written again), last pass {} pages looked at, {} with data, {} ms ({} passes)",
        (DROPPED.load(Relaxed) * 64) >> 10,
        (AGAIN.load(Relaxed) * 64) >> 10,
        LOOKED.load(Relaxed),
        DATA.load(Relaxed),
        LAST_MS.load(Relaxed),
        PASSES.load(Relaxed)
    ) + &watch
}

// ---------------------------------------------------------------------------------
// Who brings the pages back (with the cut on; diagnostics, both off by default).
//
// `XH_MEM_TOUCH=1`: every title view of a page given back is remembered
// ([`given`]), and every way the host itself reaches title memory says so
// ([`touched`]: a no-copy Metal buffer made over it, a range given to the GPU to
// write, a read or a write through the kernel). When a page is found touched
// again at a later pass, what was noted on its views since it was given back is
// counted ([`again`]): the summary says of the pages that came back how many
// had which kind of host access noted, and how many had none (then the toucher
// is the title's own code, or a host path that notes nothing: the storage
// layer's writes through the pool's own view, the services' direct stores).
//
// `XH_MEM_ZERO_WATCH=1` (implies the above): each title view of a page given
// back is also made read-only; its first CPU write faults, is counted with the
// writer's pc and made writable again (`write_fault`, from the fault handler: no
// locks, no allocation). Writers' pcs inside an image are the host's (symbolize
// offline); pcs in no image are the title's translated code. A view is made
// writable again BEFORE the host wraps it in a Metal buffer or writes it through
// the kernel ([`touched`]), which is what the first form of this switch lacked:
// a read-only page under a new no-copy buffer was refused by the GPU (run
// hn_watch: four GPU address faults at world entry). CPU READS are not seen
// (they do not fault), and a read of a page given back makes it resident too.

use std::sync::atomic::{AtomicU8, AtomicUsize};

/// What [`touched`] can say (a mask; the names in [`KINDS`]).
pub const T_ARENA_VIEW: u8 = 1;
pub const T_ARENA_ROUND: u8 = 2;
pub const T_NOCOPY: u8 = 4;
pub const T_GPU_WRITE: u8 = 8;
/// A read or a write through the kernel.
pub const T_KERNEL: u8 = 16;
/// A slab made for a view longer than a slab's cell (2 MiB): a root view "to
/// the end of its buffer", mostly.
pub const T_ARENA_LONG: u8 = 32;
const T_CPU_WRITE: u8 = 64;
/// The view is read-only now (`XH_MEM_ZERO_WATCH`).
const WATCHED: u8 = 128;
const KINDS: [&str; 7] = [
    "a slab made for a view over it",
    "a slab's rounding beside a view",
    "another no-copy buffer",
    "given to the GPU to write",
    "read or written through the kernel",
    "a slab made for a view of more than 2 MiB over it",
    "a CPU write (fault)",
];

const VIEWS: usize = 1 << 17;
/// Title views (64 KiB) of pages given back: the view, what was noted on it
/// since, and how many more faults on it are let through after it was made
/// writable again (two threads may fault on one page at once).
static VIEW: [AtomicUsize; VIEWS] = [const { AtomicUsize::new(0) }; VIEWS];
static MASK: [AtomicU8; VIEWS] = [const { AtomicU8::new(0) }; VIEWS];
static GRACE: [AtomicU8; VIEWS] = [const { AtomicU8::new(0) }; VIEWS];
static PCS: [(AtomicUsize, AtomicU64); 64] =
    [const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 64];
static CPU_WRITES: AtomicU64 = AtomicU64::new(0);
static WATCH_FULL: AtomicU64 = AtomicU64::new(0);
/// Pages given back again, by the mask noted on their views since.
static AGAIN_BY: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];
/// Views made writable again for a host access, by kind (bit number).
static UNWATCHED_BY: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub fn watching() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var("XH_MEM_ZERO_WATCH").is_ok_and(|v| v.trim() == "1"))
}

/// Whether accesses are noted (`XH_MEM_TOUCH=1`, or the watch).
pub fn noting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() && (watching() || std::env::var("XH_MEM_TOUCH").is_ok_and(|v| v.trim() == "1"))
    })
}

/// The slot of `view` (a 64 KiB title page), taking a free one if asked.
/// Lock-free and allocation-free: the fault handler asks too.
fn find(view: usize, insert: bool) -> Option<usize> {
    let mut i = (view >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - 17);
    for _ in 0..64 {
        let cur = VIEW[i].load(Relaxed);
        if cur == view {
            return Some(i);
        }
        if cur == 0 {
            if !insert {
                return None;
            }
            match VIEW[i].compare_exchange(0, view, Relaxed, Relaxed) {
                Ok(_) => return Some(i),
                Err(now) if now == view => return Some(i),
                Err(_) => {}
            }
        }
        i = (i + 1) % VIEWS;
    }
    None
}

fn writable_again(view: usize, i: usize) {
    GRACE[i].store(8, Relaxed);
    // SAFETY: a view this module made read-only.
    unsafe {
        libc::mprotect(
            view as *mut libc::c_void,
            super::phys::PAGE64K,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    };
}

/// From `vm::drop_zero_pages`, for each title view of a page just given back
/// (shown again, read-write): what was noted on it since it was last given back
/// (0 the first time). With the watch on, the view is read-only from here.
pub fn given(view: usize) -> u8 {
    if !noting() {
        return 0;
    }
    let Some(i) = find(view, true) else {
        WATCH_FULL.fetch_add(1, Relaxed);
        return 0;
    };
    let was = MASK[i].swap(if watching() { WATCHED } else { 0 }, Relaxed);
    if watching() {
        // SAFETY: the view just mapped; made writable again at its first write or host access.
        unsafe {
            libc::mprotect(
                view as *mut libc::c_void,
                super::phys::PAGE64K,
                libc::PROT_READ,
            )
        };
    }
    was & !WATCHED
}

/// From `vm::drop_zero_pages`: a page given back before was found touched and
/// is given back again; `mask` is what its views had noted.
pub fn again(mask: u8) {
    AGAIN_BY[usize::from(mask & 127)].fetch_add(1, Relaxed);
}

/// The host is about to reach title memory `[at, at + len)` in the way `kind`
/// says (one of the `T_` bits). Views of pages given back in it remember the
/// kind, and a watched one is made writable first. Cheap when nothing is noted
/// (one flag); else a table probe per 64 KiB.
pub fn touched(kind: u8, at: usize, len: usize) {
    if len == 0 || !noting() {
        return;
    }
    let page = super::phys::PAGE64K;
    let mut view = at & !(page - 1);
    let end = at.saturating_add(len);
    while view < end {
        if let Some(i) = find(view, false) {
            let was = MASK[i].fetch_or(kind, Relaxed);
            if was & WATCHED != 0 && MASK[i].fetch_and(!WATCHED, Relaxed) & WATCHED != 0 {
                writable_again(view, i);
                UNWATCHED_BY[kind.trailing_zeros().min(6) as usize].fetch_add(1, Relaxed);
            }
        }
        view += page;
    }
}

/// Title memory `[at, at + len)` stops being what it was given back as (the
/// host-only texture over it was released): watched views in it are made
/// writable again, so that whatever the title puts there next is written as on
/// any other memory (a system call that writes into a read-only page fails
/// instead of faulting, and the watch would not see it).
pub fn unwatch(at: usize, len: usize) {
    if len == 0 || !watching() {
        return;
    }
    let page = super::phys::PAGE64K;
    let mut view = at & !(page - 1);
    let end = at.saturating_add(len);
    while view < end {
        if let Some(i) = find(view, false)
            && MASK[i].fetch_and(!WATCHED, Relaxed) & WATCHED != 0
        {
            writable_again(view, i);
            UNWATCHED_RELEASED.fetch_add(1, Relaxed);
        }
        view += page;
    }
}
static UNWATCHED_RELEASED: AtomicU64 = AtomicU64::new(0);

/// [`touched`] for a range given to the GPU to write, with what it is (`name`:
/// "unordered view", "root view (to the end of its buffer)", ...): the views of
/// pages given back in it are counted by name, with the longest such range.
pub fn touched_as(kind: u8, at: usize, len: usize, name: &'static str) {
    if len == 0 || !noting() {
        return;
    }
    touched(kind, at, len);
    let page = super::phys::PAGE64K;
    let (mut view, end, mut hit) = (at & !(page - 1), at.saturating_add(len), 0u64);
    while view < end {
        hit += u64::from(find(view, false).is_some());
        view += page;
    }
    if hit == 0 {
        return;
    }
    let key = name.as_ptr() as usize;
    for (i, (ptr, views, longest)) in NAMED.iter().enumerate() {
        let was = ptr.load(Relaxed);
        if was == key
            || (was == 0
                && ptr
                    .compare_exchange(0, key, Relaxed, Relaxed)
                    .map_or_else(|now| now == key, |_| true))
        {
            // (The name's length beside it: the summary reads the string back.)
            NAMED_LEN[i].store(name.len(), Relaxed);
            views.fetch_add(hit, Relaxed);
            longest.fetch_max(len as u64, Relaxed);
            return;
        }
    }
}
static NAMED: [(AtomicUsize, AtomicU64, AtomicU64); 16] =
    [const { (AtomicUsize::new(0), AtomicU64::new(0), AtomicU64::new(0)) }; 16];
static NAMED_LEN: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];

/// From the fault handler: whether `addr` was in a watched view (now writable again).
pub fn write_fault(addr: usize, pc: usize) -> bool {
    if !watching() {
        return false;
    }
    let view = addr & !(super::phys::PAGE64K - 1);
    let Some(i) = find(view, false) else {
        return false;
    };
    if MASK[i].fetch_and(!WATCHED, Relaxed) & WATCHED == 0 {
        // (Made writable a moment ago by another thread's fault or by a host
        // access: let the instruction try again, a few times at most.)
        return GRACE[i]
            .fetch_update(Relaxed, Relaxed, |g| g.checked_sub(1))
            .is_ok();
    }
    writable_again(view, i);
    MASK[i].fetch_or(T_CPU_WRITE, Relaxed);
    CPU_WRITES.fetch_add(1, Relaxed);
    let mut j = (pc >> 2).wrapping_mul(0x9e37_79b9) % PCS.len();
    for _ in 0..PCS.len() {
        let (at, n) = &PCS[j];
        let was = at.load(Relaxed);
        if was == pc || (was == 0 && at.compare_exchange(0, pc, Relaxed, Relaxed).is_ok()) {
            n.fetch_add(1, Relaxed);
            break;
        }
        j = (j + 1) % PCS.len();
    }
    true
}

/// For the census line: the pages that came back by what was noted on them, and
/// CPU writes to given-back pages by writer.
pub fn watch_summary() -> String {
    if !noting() {
        return String::new();
    }
    let by: Vec<u64> = AGAIN_BY.iter().map(|n| n.load(Relaxed)).collect();
    let all: u64 = by.iter().sum();
    let mut out = format!(
        "pages given back again, by what the host noted on them since ({all} pages of 64 KiB; a page under each kind noted):"
    );
    for (bit, name) in KINDS.iter().enumerate() {
        let n: u64 = by
            .iter()
            .enumerate()
            .filter(|(mask, _)| mask >> bit & 1 != 0)
            .map(|(_, n)| n)
            .sum();
        if n != 0 {
            out.push_str(&format!(" {name} {n},"));
        }
    }
    out.push_str(&format!(" nothing noted {}", by[0]));
    let mut combos: Vec<(u64, usize)> = by
        .iter()
        .enumerate()
        .filter(|&(mask, &n)| n != 0 && mask != 0)
        .map(|(mask, &n)| (n, mask))
        .collect();
    combos.sort_by(|a, b| b.cmp(a));
    if !combos.is_empty() {
        out.push_str("; by combination (mask: pages):");
        for (n, mask) in combos.iter().take(8) {
            out.push_str(&format!(" {mask:#x}: {n}"));
        }
    }
    if WATCH_FULL.load(Relaxed) != 0 {
        out.push_str(&format!(
            "; {} views not remembered (table full)",
            WATCH_FULL.load(Relaxed)
        ));
    }
    let named: Vec<String> = NAMED
        .iter()
        .zip(&NAMED_LEN)
        .filter(|(n, len)| n.0.load(Relaxed) != 0 && len.load(Relaxed) != 0)
        .map(|(n, len)| {
            // SAFETY: the pointer and length of a `&'static str` given to `touched_as`.
            let name = unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                    n.0.load(Relaxed) as *const u8,
                    len.load(Relaxed),
                ))
            };
            format!(
                "{name} {} (longest range {} KiB)",
                n.1.load(Relaxed),
                n.2.load(Relaxed) >> 10
            )
        })
        .collect();
    if !named.is_empty() {
        out.push_str(&format!("; views of pages given back in ranges given to the GPU to write, by kind (a view each time): {}", named.join(", ")));
    }
    if !watching() {
        return out;
    }
    let unwatched: Vec<String> = KINDS
        .iter()
        .enumerate()
        .map(|(i, name)| (UNWATCHED_BY[i].load(Relaxed), name))
        .filter(|r| r.0 != 0)
        .map(|(n, name)| format!("{name} {n}"))
        .collect();
    out.push_str(&format!(
        "; zero watch: views made writable again for a host access: {}",
        if unwatched.is_empty() {
            "none".to_string()
        } else {
            unwatched.join(", ")
        }
    ));
    out.push_str(&format!(
        ", for a released texture {}",
        UNWATCHED_RELEASED.load(Relaxed)
    ));
    let mut rows: Vec<(u64, usize)> = PCS
        .iter()
        .map(|(a, n)| (n.load(Relaxed), a.load(Relaxed)))
        .filter(|r| r.1 != 0)
        .collect();
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    out.push_str(&format!(
        "; {} first CPU writes to pages given back:",
        CPU_WRITES.load(Relaxed)
    ));
    let (mut title, mut host) = (0u64, 0u64);
    for &(n, pc) in &rows {
        // (Only host addresses are given to dyld: `dbg::dladdr_host`.)
        let info = crate::dbg::dladdr_host(pc).filter(|i| !i.dli_fname.is_null());
        if info.is_none() {
            title += n;
        } else if let Some(info) = info {
            host += n;
            // SAFETY: dladdr gave a C string.
            let path = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy();
            out.push_str(&format!(
                " [{n}x {}+{:#x}]",
                path.rsplit('/').next().unwrap_or("?"),
                pc - info.dli_fbase as usize
            ));
        }
    }
    out.push_str(&format!(" title's translated code {title}, host {host}"));
    out
}
