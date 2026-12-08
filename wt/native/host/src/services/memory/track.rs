//! `XH_TRACK_LOADS=<megabytes>` (an audit): what the storage service wrote
//! into the title's physical pages is kept as written (small requests, the
//! newest up to that many megabytes) and looked at again five times a
//! second. Reported: a chunk decoded with a long run of odd words, and a
//! chunk in which words later come to be what they were with one more bit
//! set. The title faults on streamed resources where every 32-bit word of
//! whole chunks has bit 0 (or bit 1) set (runs qb3, qc1): this says when
//! that happens, to a fifth of a second, and that it was not so when loaded.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Entry {
    /// In the pool (the host's own view of the pages: always there).
    at: usize,
    ms: u32,
    was: Vec<u8>,
    reported: bool,
    /// When its views were last made read-only (0: not yet), and when it was
    /// last found as loaded but for the title's own changes.
    guarded: u32,
    clean: u32,
}

// ---------------------------------------------------------------------------------
// The write trap (`XH_TRACK_LOADS_TRAP=1`; off by default: with it the title's
// save at the start of play failed and it left the world, runs qe1, qe3, qf1). A second and a half after a chunk
// was loaded, and every second from then on, the title's views of its pages are
// made read-only; the first write to each page faults, is noted here (who, where)
// and let through. When the damage shows, the notes of its pages say which code
// wrote there: a write that left no note did not go through the title's views by
// the CPU (the GPU's go through Metal's own mapping, the storage service's through
// the pool's).
// ---------------------------------------------------------------------------------

const SLOTS: usize = 1 << 17;
/// Guarded 4 KiB pages by title address (0: empty, 1: let through since), and the pool page each shows.
static GUARDED: [std::sync::atomic::AtomicUsize; SLOTS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; SLOTS];
static GUARDED_POOL: [std::sync::atomic::AtomicUsize; SLOTS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; SLOTS];
const NOTES: usize = 1 << 15;
/// The latest trapped writes: milliseconds, thread, code address, address written, pool address.
static NOTE: [[AtomicU64; 5]; NOTES] = [const { [const { AtomicU64::new(0) }; 5] }; NOTES];
static NOTED: AtomicU64 = AtomicU64::new(0);

fn trap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        budget() != 0 && std::env::var("XH_TRACK_LOADS_TRAP").is_ok_and(|v| v == "1")
    })
}

fn slot(page: usize) -> usize {
    (page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 17)
}

/// Makes the 4 KiB page at `page` (a title address showing pool `pool`) read-only and trapped.
fn guard(page: usize, pool: usize, again: bool) {
    let mut i = slot(page);
    for _ in 0..64 {
        let k = GUARDED[i].load(Relaxed);
        // (Still guarded, and for these pages: nothing wrote it since.)
        if k == page && !again && GUARDED_POOL[i].load(Relaxed) == pool {
            return;
        }
        if k == page || k <= 1 {
            GUARDED_POOL[i].store(pool, Relaxed);
            GUARDED[i].store(page, Relaxed);
            // SAFETY: a page of title memory the memory service mapped; reading stays allowed.
            unsafe { libc::mprotect(page as *mut libc::c_void, 4096, libc::PROT_READ) };
            return;
        }
        i = (i + 1) % SLOTS;
    }
}

/// From the fault handler: true if `addr` is a guarded page (the write is noted, the
/// page opened, and the instruction is to be run again). Takes no lock.
pub fn fault(addr: usize, rip: usize) -> bool {
    if addr == 0 || !TRAPPING.load(Relaxed) {
        return false;
    }
    let page = addr & !0xFFF;
    let mut i = slot(page);
    for _ in 0..64 {
        let k = GUARDED[i].load(Relaxed);
        if k == 0 {
            return false;
        }
        if k == page {
            // (Once: a fault there that opening does not cure goes on as any other.)
            if GUARDED[i]
                .compare_exchange(page, 1, Relaxed, Relaxed)
                .is_err()
            {
                return false;
            }
            let pool = GUARDED_POOL[i].load(Relaxed);
            let n = (NOTED.fetch_add(1, Relaxed) as usize) % NOTES;
            let ms = u64::from(super::vm::now_ms());
            let values = [
                ms,
                u64::from(crate::teb::current_thread_id()),
                rip as u64,
                addr as u64,
                (pool + (addr & 0xFFF)) as u64,
            ];
            for (cell, v) in NOTE[n].iter().zip(values) {
                cell.store(v, Relaxed);
            }
            // SAFETY: the page was read-write before it was guarded.
            unsafe {
                libc::mprotect(
                    page as *mut libc::c_void,
                    4096,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            return true;
        }
        i = (i + 1) % SLOTS;
    }
    false
}

/// Before the kernel writes `[addr, addr + len)` of title memory for us (a file
/// read): a system call into a read-only page fails instead of faulting, so the
/// trap's pages there are opened first (and noted as written by the host).
pub fn open(addr: usize, len: usize) {
    watch_open(addr, len);
    if !TRAPPING.load(Relaxed) || len == 0 {
        return;
    }
    let mut page = addr & !0xFFF;
    while page < addr + len {
        fault(page, 1);
        page += 4096;
    }
}

static TRAPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The trapped writes into pool `[at, at + len)` since `since` ms, by code address.
fn notes(at: usize, len: usize, since: u32) -> String {
    use std::fmt::Write as _;
    let mut by: std::collections::BTreeMap<u64, (u32, u64, u64, u64, u64)> =
        std::collections::BTreeMap::new();
    for note in NOTE.iter() {
        let [ms, tid, rip, addr, pool] = [0, 1, 2, 3, 4].map(|k| note[k].load(Relaxed));
        if rip == 0 || (pool as usize) < at || pool as usize >= at + len || ms < u64::from(since) {
            continue;
        }
        let e = by.entry(rip).or_insert((0, ms, tid, addr, pool));
        e.0 += 1;
    }
    let mut out = format!(
        "[xhost] TRACK   writes trapped in it since {since} ms: {} places\n",
        by.len()
    );
    let mut list: Vec<_> = by.into_iter().collect();
    list.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
    for (rip, (n, ms, tid, addr, pool)) in list.into_iter().take(24) {
        let _ = writeln!(
            out,
            "[xhost] TRACK     {n} pages first written by {} (thread {tid:x}, at {ms} ms, address {addr:#x}, pool offset {:#x})",
            crate::module::describe(rip as usize),
            pool as usize - at
        );
    }
    out
}

static ENTRIES: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
static EVENTS: AtomicU64 = AtomicU64::new(0);

fn budget() -> usize {
    static MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("XH_TRACK_LOADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    }) << 20
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
}

/// The longest run of odd words.
fn odd_run(bytes: &[u8]) -> usize {
    let (mut most, mut run) = (0, 0);
    for w in words(bytes) {
        run = if w & 1 != 0 { run + 1 } else { 0 };
        most = most.max(run);
    }
    most
}

/// Loads seen: in place, through a buffer, to a title address, of those into
/// physical pages, and tracked.
static SEEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The storage service has just written `len` bytes at the title address
/// `addr` (a destination given by address): tracked where it shows physical
/// pages, by 64 KiB.
pub fn loaded_at(addr: usize, len: usize, options: u64) {
    if budget() == 0 {
        return;
    }
    SEEN[2].fetch_add(1, Relaxed);
    let mut at = addr;
    let mut first = true;
    while at < addr + len {
        let end = ((at | 0xFFFF) + 1).min(addr + len);
        if let Some(pool) = super::vm::pool_of(at) {
            if std::mem::take(&mut first) {
                SEEN[3].fetch_add(1, Relaxed);
            }
            loaded(pool, end - at, options | 0x4000);
        }
        at = end;
    }
}

/// The storage service has just written `len` bytes at `at` (a pool
/// address) for a request with `options`.
pub fn loaded(at: usize, len: usize, options: u64) {
    match options & 0x7000 {
        0x1000 => drop(SEEN[0].fetch_add(1, Relaxed)),
        0x2000 => drop(SEEN[1].fetch_add(1, Relaxed)),
        _ => {}
    }
    let budget = budget();
    // (Up to 64 KiB: the chunks of structures. Larger ones are texels.)
    if budget == 0 || !(256..=1 << 16).contains(&len) {
        return;
    }
    // SAFETY: pool pages the service has just written.
    let was = unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec();
    let odd = odd_run(&was);
    static ODD: AtomicU64 = AtomicU64::new(0);
    if odd >= 96 {
        // What the run is made of: the words in it that are not all ones
        // or a small count (tables of -1 and of counts are odd by nature).
        let (mut run, mut plain, mut sample) = (0usize, 0usize, Vec::new());
        for w in words(&was) {
            if w & 1 == 0 {
                run = 0;
                continue;
            }
            run += 1;
            if w != u32::MAX && w > 0xFFFF && w < 0xFFFF_0000 {
                plain += 1;
                if sample.len() < 12 && run > 4 {
                    sample.push(w);
                }
            }
        }
        let n = ODD.fetch_add(1, Relaxed);
        if n < 40 && plain >= 64 {
            let mut where_ = String::new();
            if let (true, Some(dir)) = (n < 12, std::env::var_os("XH_GPU_SCREENSHOT")) {
                let path =
                    std::path::PathBuf::from(dir).join(format!("track-odd-{n:02}-{at:x}.bin"));
                let _ = std::fs::write(&path, &was);
                where_ = format!(", written to {}", path.display());
            }
            eprintln!(
                "[xhost] TRACK: a chunk was decoded with {odd} odd words in a row ({plain} odd words that are neither -1 nor small, e.g. {sample:x?}): pool {at:#x} +{len:#x}, options {options:#x}, at {} ms{where_}",
                super::vm::now_ms()
            );
        }
    }
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    // What lay there before has new bytes now.
    entries.retain(|e| e.at + e.was.len() <= at || e.at >= at + len);
    SEEN[4].fetch_add(1, Relaxed);
    entries.push_back(Entry {
        at,
        ms: super::vm::now_ms(),
        was,
        reported: false,
        guarded: 0,
        clean: 0,
    });
    let mut total: usize = entries.iter().map(|e| e.was.len()).sum();
    while total > budget {
        match entries.pop_front() {
            Some(e) => total -= e.was.len(),
            None => break,
        }
    }
    drop(entries);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        eprintln!("[xhost] TRACK: XH_TRACK_LOADS on: loaded chunks kept ({} MB at most) and looked at again five times a second", budget >> 20);
        let _ = std::thread::Builder::new().name("xh-track".to_owned()).spawn(look);
    });
}

/// Whether loads are tracked at all.
pub fn on() -> bool {
    budget() != 0
}

/// The first 256 bytes of every kept chunk against what was loaded: called by
/// the GPU backend before a submission's first command buffer and when the
/// submission has run. A chunk in whose head six words or more have come to
/// have bit 0 or bit 1 set (and nothing else of them changed) is reported once,
/// with `what` (the caller's account of the moment: the submission and its
/// programs). Returns how many were found.
pub fn heads(what: &dyn Fn() -> String) -> u32 {
    if budget() == 0 {
        return 0;
    }
    static FOUND: AtomicU64 = AtomicU64::new(0);
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut found = 0;
    let mut said: Option<String> = None;
    for e in entries.iter_mut() {
        if e.reported {
            continue;
        }
        let n = e.was.len().min(256);
        // SAFETY: the pool's own mapping.
        let now = unsafe { std::slice::from_raw_parts(e.at as *const u8, n) };
        if now == &e.was[..n] {
            continue;
        }
        let mut marked = 0;
        for (was, now) in words(&e.was[..n]).zip(words(now)) {
            let diff = was ^ now;
            // (Words that were zero do not count: the title sets counts and
            // flags in what it has loaded, front end and world alike.)
            if was != 0 && diff != 0 && diff & !3 == 0 && now & diff == diff {
                marked += 1;
            }
        }
        if marked < 6 {
            continue;
        }
        // (Pages given other contents altogether, by another way than the
        // storage service: not looked at again.)
        // SAFETY: the pool's own mapping.
        let whole = unsafe { std::slice::from_raw_parts(e.at as *const u8, e.was.len()) };
        let other = words(&e.was)
            .zip(words(whole))
            .filter(|(was, now)| {
                let d = was ^ now;
                d != 0 && !(d & !3 == 0 && now & d == d)
            })
            .count();
        e.reported = true;
        if other > e.was.len() / 64 {
            continue;
        }
        found += 1;
        let k = FOUND.fetch_add(1, Relaxed);
        if k >= 40 {
            continue;
        }
        let text = said.get_or_insert_with(what);
        let hex = |b: &[u8]| {
            words(&b[..b.len().min(64)])
                .map(|w| format!("{w:08x}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut out = format!(
            "[xhost] TRACK HEAD: a loaded chunk's head has {marked} words with bit 0 or 1 set since it was last looked at: pool {:#x} +{:#x}, loaded at {} ms, now {} ms, shown at {:x?}\n[xhost] TRACK HEAD   was {}\n[xhost] TRACK HEAD   now {}\n[xhost] TRACK HEAD   {text}\n",
            e.at,
            e.was.len(),
            e.ms,
            super::vm::now_ms(),
            super::vm::shown_at(e.at),
            hex(&e.was),
            hex(now),
        );
        if let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
            let base = std::path::PathBuf::from(dir).join(format!("track-head-{k:02}-{:x}", e.at));
            // SAFETY: the pool's own mapping.
            let all = unsafe { std::slice::from_raw_parts(e.at as *const u8, e.was.len()) };
            let _ = std::fs::write(base.with_extension("was"), &e.was);
            let _ = std::fs::write(base.with_extension("now"), all);
            out.push_str(&format!(
                "[xhost] TRACK HEAD   written to {}.was and .now\n",
                base.display()
            ));
        }
        eprint!("{out}");
    }
    found
}

/// For a fault report: the loaded chunks that hold what `addresses` (title
/// addresses) point at, against what was loaded: how many words differ by one
/// more bit set, and by anything else; the loaded bytes written out beside the
/// run's pictures.
pub fn at_fault(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if budget() == 0 {
        return out;
    }
    // (The looks hold the list for a moment at a time: waited for, not for ever.)
    let started = std::time::Instant::now();
    let entries = loop {
        match ENTRIES.try_lock() {
            Ok(entries) => break entries,
            Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(_) if started.elapsed() > std::time::Duration::from_millis(500) => {
                let _ = writeln!(
                    out,
                    "[xhost] TRACK: the list of loaded chunks is in use: not looked at for this fault"
                );
                return out;
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    };
    let _ = writeln!(
        out,
        "[xhost] TRACK: loads seen so far: in place {} ({} tracked), through a buffer {}, to a title address {} ({} of them into physical pages)",
        SEEN[0].load(Relaxed),
        SEEN[4].load(Relaxed),
        SEEN[1].load(Relaxed),
        SEEN[2].load(Relaxed),
        SEEN[3].load(Relaxed),
    );
    let mut said: Vec<usize> = Vec::new();
    for &a in addresses {
        let Some(pool) = super::vm::pool_of(a as usize) else {
            continue;
        };
        for e in entries.iter().filter(|e| {
            pool >= (e.at & !0xFFFF) && pool < ((e.at + e.was.len() + 0xFFFF) & !0xFFFF)
        }) {
            if said.contains(&e.at) {
                continue;
            }
            said.push(e.at);
            // SAFETY: the pool's own mapping.
            let now = unsafe { std::slice::from_raw_parts(e.at as *const u8, e.was.len()) };
            let (mut set, mut other) = ([0u32; 32], 0u32);
            for (was, now) in words(&e.was).zip(words(now)) {
                let diff = was ^ now;
                if diff != 0 && diff.is_power_of_two() && now & diff != 0 {
                    set[diff.trailing_zeros() as usize] += 1;
                } else if diff != 0 {
                    other += 1;
                }
            }
            let bits: Vec<String> = set
                .iter()
                .enumerate()
                .filter(|(_, n)| **n != 0)
                .map(|(b, n)| format!("bit {b}: {n}"))
                .collect();
            let _ = writeln!(
                out,
                "[xhost] TRACK: {a:#x} is in the block of a chunk loaded at {} ms: pool {:#x} +{:#x} (the address is pool {pool:#x}); against what was loaded: words with one more bit set [{}], other changed words {other}, odd words in a row as loaded {}, now {}",
                e.ms,
                e.at,
                e.was.len(),
                bits.join(", "),
                odd_run(&e.was),
                odd_run(now),
            );
            if let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
                let path =
                    std::path::PathBuf::from(dir).join(format!("track-fault-{:x}.was", e.at));
                if std::fs::write(&path, &e.was).is_ok() {
                    let _ = writeln!(out, "[xhost] TRACK   as loaded: {}", path.display());
                }
            }
        }
    }
    if said.is_empty() {
        let _ = writeln!(
            out,
            "[xhost] TRACK: no loaded chunk kept for what the registers point at ({} kept)",
            entries.len()
        );
    }
    out
}

/// The pages at `[at, at + len)` of the pool were given back: nothing of
/// theirs is looked at any more.
pub fn freed(at: usize, len: usize) {
    if budget() == 0 {
        return;
    }
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    entries.retain(|e| e.at + e.was.len() <= at || e.at >= at + len);
}

fn look() {
    let mut ticks = 0u64;
    let mut passes = 0u64;
    loop {
        // Every 20 ms what was loaded in the last three seconds (the damage has
        // been found on chunks the title had not fixed up yet, run qf4); every
        // fifth of a second all of it.
        std::thread::sleep(std::time::Duration::from_millis(20));
        ticks += 1;
        let all = ticks % 10 == 0;
        passes += u64::from(all);
        let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
        let (mut live, mut bytes) = (0usize, 0usize);
        let fresh = super::vm::now_ms().saturating_sub(3000);
        for e in entries.iter_mut().rev() {
            if !all && e.ms < fresh {
                break;
            }
            live += 1;
            bytes += e.was.len();
            if e.reported {
                continue;
            }
            // The trap: its views read-only, anew every second (before the look, so
            // that what is found clean now and damaged later was written under it).
            let t = super::vm::now_ms();
            if trap() && t.saturating_sub(e.ms) >= 1500 && t.saturating_sub(e.guarded) >= 1000 {
                TRAPPING.store(true, Relaxed);
                e.guarded = t;
                let first = e.at & !0xFFF;
                let end = (e.at + e.was.len() + 0xFFF) & !0xFFF;
                // (A mapping another took the place of is read-write again: every
                // eighth time all of them are made read-only whatever the notes say.)
                let again = passes % 40 < 5;
                for view in super::vm::shown_at(first) {
                    if super::vm::pool_of(view) != Some(first)
                        || super::vm::pool_of(view + (end - first) - 4096) != Some(end - 4096)
                    {
                        continue;
                    }
                    for off in (0..end - first).step_by(4096) {
                        guard(view + off, first + off, again);
                    }
                }
            }
            // SAFETY: the pool's own mapping of its pages stays for the process's life.
            let now = unsafe { std::slice::from_raw_parts(e.at as *const u8, e.was.len()) };
            if now == &e.was[..] {
                e.clean = t;
                continue;
            }
            // Words that are what they were with one more bit set, by the
            // bit; other changed words; and the densest sixteen words.
            let (mut set, mut other) = ([0u32; 32], 0u32);
            let (mut first, mut last) = (usize::MAX, 0usize);
            let mut recent = 0u16;
            let mut dense = 0u32;
            let mut low = 0u32;
            for (i, (was, now)) in words(&e.was).zip(words(now)).enumerate() {
                let diff = was ^ now;
                let one = diff != 0 && diff.is_power_of_two() && now & diff != 0;
                low += u32::from(was != 0 && diff != 0 && diff & !3 == 0 && now & diff == diff);
                recent = recent << 1 | u16::from(one);
                dense = dense.max(recent.count_ones());
                if one {
                    set[diff.trailing_zeros() as usize] += 1;
                    first = first.min(i * 4);
                    last = i * 4;
                } else if diff != 0 {
                    other += 1;
                }
            }
            // (Pages given other contents by another way differ in most
            // words, a few of them by one bit: not that. The damage sets
            // one bit in nearly every word of a stretch and leaves the
            // rest but for what the title fixed up.)
            let most = set.iter().copied().max().unwrap_or(0);
            // (And of words that were not zero, with bit 0 or 1: the title's own
            // counts and flags, and its marks in file pointers, are not that.)
            if dense < 12 || most < 24 || most * 2 < other || low < 16 {
                // (Other contents altogether: not looked at again. The title's own
                // changes to a resource: clean as far as this goes.)
                if other as usize > e.was.len() / 16 {
                    e.reported = true;
                } else {
                    e.clean = t;
                }
                continue;
            }
            e.reported = true;
            let n = EVENTS.fetch_add(1, Relaxed);
            if n >= 200 {
                continue;
            }
            let bits: Vec<String> = set
                .iter()
                .enumerate()
                .filter(|(_, n)| **n != 0)
                .map(|(b, n)| format!("bit {b}: {n}"))
                .collect();
            let views = super::vm::shown_at(e.at);
            let frame = crate::dbg::FRAME_HOOK.get().map_or(0, |f| f());
            let mut out = format!(
                "[xhost] TRACK: a loaded chunk has words with one more bit set: pool {:#x} +{:#x}, loaded at {} ms, seen at {} ms (frame {frame}), words with a bit set [{}] from {first:#x} to {last:#x}, other changed words {other}, shown at {:x?}\n",
                e.at,
                e.was.len(),
                e.ms,
                super::vm::now_ms(),
                bits.join(", "),
                views,
            );
            if let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
                let base = std::path::PathBuf::from(dir).join(format!("track-{n:02}-{:x}", e.at));
                let _ = std::fs::write(base.with_extension("was"), &e.was);
                let _ = std::fs::write(base.with_extension("now"), now);
                out.push_str(&format!(
                    "[xhost] TRACK   written to {}.was and .now\n",
                    base.display()
                ));
            }
            out.push_str(&format!("[xhost] TRACK   last found without it at {} ms, its views last made read-only at {} ms\n", e.clean, e.guarded));
            out.push_str(&notes(e.at, e.was.len(), e.clean.saturating_sub(1500)));
            if n < 6 {
                if let Some(hook) = crate::dbg::FATAL_HOOK.get() {
                    let values: Vec<u64> = views.iter().map(|&v| (v + first) as u64).collect();
                    out.push_str(&hook(&values));
                }
            }
            eprint!("{out}");
        }
        drop(entries);
        if all && passes % 150 == 1 {
            eprintln!(
                "[xhost] TRACK: {live} chunks kept, {} MB, events {}",
                bytes >> 20,
                EVENTS.load(Relaxed)
            );
        }
    }
}

// ---------------------------------------------------------------------------------
// Watched ranges (`XH_GPU_HEAP_WATCH`, the GPU backend's descriptor heaps): which
// host pages of a range were written since they were last taken, known from write
// protection instead of by reading the range again. `take_dirty` makes each page
// it hands out read-only before the caller reads it; the first write to it after
// that faults, is marked here ([`watch_fault`], from the fault handler: atomics and
// one `mprotect`, no lock) and let through, and the instruction runs again. So a
// write is either seen by the read that follows `take_dirty` or marks the page for
// the next one: none is missed.
// ---------------------------------------------------------------------------------

const WATCHES: usize = 8;

struct Watch {
    /// The first host page and how many (0: the slot is free).
    start: AtomicUsize,
    pages: AtomicUsize,
    /// One bit a page: written since last taken (all set at first: unprotected).
    dirty: std::sync::atomic::AtomicPtr<AtomicU64>,
}

use std::sync::atomic::AtomicUsize;

static WATCH: [Watch; WATCHES] = [const {
    Watch {
        start: AtomicUsize::new(0),
        pages: AtomicUsize::new(0),
        dirty: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
    }
}; WATCHES];
/// Faults taken in watched ranges, and pages handed out dirty.
pub static WATCH_FAULTS: AtomicU64 = AtomicU64::new(0);
pub static WATCH_TAKEN: AtomicU64 = AtomicU64::new(0);

/// The host's page size (16 KiB on Apple silicon).
pub fn host_page() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: a plain query.
    *N.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize)
}

/// Watches `[at, at + len)` (widened to whole host pages: writes to what else
/// lies on its first and last page fault once too, and are let through).
/// Returns the watch's number, or `None` if all are taken. Nothing is
/// protected until [`take_dirty`].
pub fn watch(at: usize, len: usize) -> Option<usize> {
    let page = host_page();
    let start = at & !(page - 1);
    let pages = (at + len).next_multiple_of(page).checked_sub(start)? / page;
    for (i, w) in WATCH.iter().enumerate() {
        if w.pages.load(Relaxed) != 0 {
            continue;
        }
        let words = pages.div_ceil(64);
        let bits: Box<[AtomicU64]> = (0..words).map(|_| AtomicU64::new(u64::MAX)).collect();
        let old = w.dirty.swap(Box::leak(bits).as_mut_ptr(), Relaxed);
        // shortcut: a bitmap of a watch let go is leaked (a fault handler may
        // still read it): a few hundred bytes per heap the title releases.
        let _ = old;
        w.start.store(start, Relaxed);
        w.pages.store(pages, std::sync::atomic::Ordering::Release);
        return Some(i);
    }
    None
}

/// Lets go of watch `id`: its pages writable again.
pub fn unwatch(id: usize) {
    let Some(w) = WATCH.get(id) else { return };
    let (start, pages) = (w.start.load(Relaxed), w.pages.swap(0, Relaxed));
    if pages != 0 {
        // SAFETY: pages of a range this module made read-only.
        unsafe {
            libc::mprotect(
                start as *mut libc::c_void,
                pages * host_page(),
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
    }
}

/// From the fault handler: true if `addr` lies on a watched page (marked
/// written, made writable again; the instruction is to run again).
pub fn watch_fault(addr: usize) -> bool {
    let page = host_page();
    for w in &WATCH {
        let pages = w.pages.load(std::sync::atomic::Ordering::Acquire);
        let start = w.start.load(Relaxed);
        if pages == 0 || addr < start || addr >= start + pages * page {
            continue;
        }
        let p = (addr - start) / page;
        // Writable first, then marked: a `take_dirty` between the two leaves
        // the page writable and marked, taken next time.
        // SAFETY: a page of a range this module made read-only.
        unsafe {
            libc::mprotect(
                (start + p * page) as *mut libc::c_void,
                page,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        let bits = w.dirty.load(Relaxed);
        if !bits.is_null() {
            // SAFETY: `pages` bits were allocated for this watch.
            unsafe { &*bits.add(p / 64) }.fetch_or(1 << (p % 64), Relaxed);
        }
        WATCH_FAULTS.fetch_add(1, Relaxed);
        return true;
    }
    false
}

/// The pages of watch `id` written since they were last taken (all of them
/// the first time), each made read-only before it is handed out: page
/// numbers from the watch's first page, which is returned with them.
pub fn take_dirty(id: usize, out: &mut Vec<u32>) -> Option<usize> {
    let w = WATCH.get(id)?;
    let (start, pages) = (w.start.load(Relaxed), w.pages.load(Relaxed));
    let bits = w.dirty.load(Relaxed);
    if pages == 0 || bits.is_null() {
        return None;
    }
    let page = host_page();
    for word in 0..pages.div_ceil(64) {
        // SAFETY: `pages` bits were allocated for this watch.
        let mut set = unsafe { &*bits.add(word) }.swap(0, Relaxed);
        while set != 0 {
            let b = set.trailing_zeros() as usize;
            set &= set - 1;
            let p = word * 64 + b;
            if p >= pages {
                break;
            }
            out.push(p as u32);
        }
    }
    // Read-only, in runs of adjacent pages.
    let mut i = 0;
    while i < out.len() {
        let mut j = i + 1;
        while j < out.len() && out[j] == out[j - 1] + 1 {
            j += 1;
        }
        // SAFETY: pages of the watched range (mapped by its owner).
        unsafe {
            libc::mprotect(
                (start + out[i] as usize * page) as *mut libc::c_void,
                (j - i) * page,
                libc::PROT_READ,
            )
        };
        i = j;
    }
    WATCH_TAKEN.fetch_add(out.len() as u64, Relaxed);
    Some(start)
}

/// Before the kernel writes `[addr, addr + len)` for us: watched pages there
/// opened first (a system call into a read-only page fails, it does not fault).
pub fn watch_open(addr: usize, len: usize) {
    let page = host_page();
    let overlaps = WATCH.iter().any(|w| {
        let (start, pages) = (w.start.load(Relaxed), w.pages.load(Relaxed));
        pages != 0 && addr < start + pages * page && addr + len > start
    });
    if !overlaps || len == 0 {
        return;
    }
    let mut at = addr & !(page - 1);
    while at < addr + len {
        watch_fault(at);
        at += page;
    }
}

/// Whether a page of watch `id` was written since it was last taken (true
/// for a watch that is not there: nothing is known of it).
pub fn any_dirty(id: usize) -> bool {
    let Some(w) = WATCH.get(id) else { return true };
    let (pages, bits) = (w.pages.load(Relaxed), w.dirty.load(Relaxed));
    if pages == 0 || bits.is_null() {
        return true;
    }
    // SAFETY: `pages` bits were allocated for this watch.
    (0..pages.div_ceil(64)).any(|word| unsafe { &*bits.add(word) }.load(Relaxed) != 0)
}

/// From the fault handler: a line (by `write(2)`, no lock, no allocation)
/// the first 20 times the watch takes a fault and every 4,096th after, and
/// each of the first 64 times a fault near a watched range is not taken
/// (`taken` false: said only when `addr` lies within 64 KiB of one).
pub fn watch_said(taken: bool, sig: i32, addr: usize, pc: u64) {
    use std::fmt::Write as _;
    static TAKEN: AtomicU64 = AtomicU64::new(0);
    static NOT: AtomicU64 = AtomicU64::new(0);
    let page = host_page();
    if !taken {
        let near = WATCH.iter().any(|w| {
            let (start, pages) = (w.start.load(Relaxed), w.pages.load(Relaxed));
            pages != 0 && addr + (64 << 10) >= start && addr < start + pages * page + (64 << 10)
        });
        if !near || NOT.fetch_add(1, Relaxed) >= 64 {
            return;
        }
    } else {
        let n = TAKEN.fetch_add(1, Relaxed);
        if n >= 20 && n % 4096 != 0 {
            return;
        }
    }
    struct Buf([u8; 200], usize);
    impl std::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let n = s.len().min(self.0.len() - self.1);
            self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
            self.1 += n;
            Ok(())
        }
    }
    let mut b = Buf([0; 200], 0);
    let _ = writeln!(
        b,
        "[xhost] WATCH fault {} sig={sig} addr={addr:#x} pc={pc:#x} faults={} taken={}",
        if taken {
            "taken"
        } else {
            "NOT taken (near a watched range)"
        },
        WATCH_FAULTS.load(Relaxed),
        TAKEN.load(Relaxed)
    );
    // SAFETY: a write of a local buffer to standard error.
    unsafe { libc::write(2, b.0.as_ptr().cast(), b.1) };
}
