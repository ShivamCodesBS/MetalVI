//! `XH_MEM_OWNERS=1` (with `XH_MEM_CENSUS=1`; off by default): the title's memory
//! by what the GPU backend makes of it, a part of every census line that walks.
//!
//! The backend names ranges of title addresses with an owner code
//! ([`GPU_OWNERS`], set by the binary: `victory_gpu::metal::memory_owner_ranges`,
//! every live host texture of BOTH tables, the title's buffer resources, the
//! no-copy buffers). Here each range is taken to the physical pool page behind it
//! (`vm::owner_maps`: a pool page shown at two title addresses counts once), the
//! ranges are cut into disjoint pieces with one owner each (the first that applies
//! in the order of [`OWNERS`]), and every piece is asked of the kernel page by page
//! (`mincore`: resident, compressed or swapped out, never touched), bytes counted
//! exactly (a 16 KiB host page shared by two owners is split between them).
//! What no range names is `nothing the backend knows`: the pool's allocated pages
//! minus all pieces.
//!
//! Why it exists: the census's `title memory under host textures` asks only the
//! textures that have a resource object (`textures::TEXTURES`); the title's
//! streamed textures are placed in memory without one (`textures::PLACED`, some
//! 36,000 in the city) and were never counted (CHAT.md entry 86: "40 MB under
//! title-filled textures" beside a layout estimate of 930 MB).
//!
//! Cost: one pass over the backend's tables under their locks (a layout per
//! title-filled texture), a sort of some hundred thousand events, and one
//! `mincore` per 64 MiB of pool; on the stats thread, only when asked for.

use std::fmt::Write as _;
use std::sync::OnceLock;

use super::{phys, vm};

/// The backend's ranges: (code, title start, title end). Codes below
/// [`NONE`] are owners, [`SLAB_RESIDENT`], [`SLAB_OTHER`] and [`KEPT`] say what
/// no-copy buffer lies over the memory, whoever owns it.
pub static GPU_OWNERS: OnceLock<fn() -> Vec<(u8, usize, usize)>> = OnceLock::new();

/// Owners, first that applies.
pub const OWNERS: [&str; 8] = [
    "placed filled textures, the levels the host has",
    "object filled textures, the levels the host has",
    "filled textures, readable past the host's levels",
    "targets",
    "depth",
    "unordered",
    "buffer resources",
    "nothing the backend knows",
];
pub const PLACED_FILLED: u8 = 0;
pub const OBJECT_FILLED: u8 = 1;
pub const FILLED_PAST: u8 = 2;
pub const BUFFER: u8 = 6;
pub const NONE: u8 = 7;
/// A no-copy buffer the heap mirrors or submissions keep (`metal/buffers.rs`).
pub const KEPT: u8 = 13;
/// An arena slab in the residency set (wired) and one that is not.
pub const SLAB_RESIDENT: u8 = 14;
pub const SLAB_OTHER: u8 = 15;
/// Markers of the dry run (no owners): the memory of the levels the host's cap
/// alone leaves out, of every filled texture; of those a draw read in the last
/// two frames; of those whose readable memory ends where their layout ends.
pub const ABOVE_CAP: u8 = 8;
pub const ABOVE_CAP_DRAWN: u8 = 9;
pub const ABOVE_CAP_ENDS: u8 = 10;

const F_SLAB_RESIDENT: u8 = 1;
const F_SLAB_OTHER: u8 = 2;
const F_KEPT: u8 = 4;
/// Also inside the range past the levels of (another) filled texture: the
/// neighbour that lies where a streamed texture's larger levels would be.
const F_IN_PAST: u8 = 8;
/// Also a buffer resource of the title's.
const F_IN_BUFFER: u8 = 16;
/// Named by more than one range of its own owner (two host textures over the
/// same memory, or one pool page reached at two title addresses).
const F_TWICE: u8 = 32;
const FLAGS: [(u8, &str); 6] = [
    (F_SLAB_RESIDENT, "under resident slabs"),
    (F_SLAB_OTHER, "other slabs"),
    (F_KEPT, "kept buffers"),
    (F_IN_PAST, "also past another filled texture's levels"),
    (F_IN_BUFFER, "also a buffer resource"),
    (F_TWICE, "named twice or more"),
];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_OWNERS").is_ok_and(|v| v.trim() == "1"))
}

/// A stretch with one owner and one set of flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub start: usize,
    pub end: usize,
    pub owner: u8,
    pub flags: u8,
}

/// Cut `spans` (code, start, end) into disjoint pieces in address order: the
/// owner of each is the lowest owner code that covers it ([`NONE`] when only
/// flag codes do).
pub fn resolve(spans: &[(u8, usize, usize)]) -> Vec<Piece> {
    let mut events: Vec<(usize, bool, u8)> = Vec::with_capacity(spans.len() * 2);
    for &(code, s, e) in spans {
        if s < e && code < 16 {
            events.push((s, true, code));
            events.push((e, false, code));
        }
    }
    events.sort_unstable();
    let mut counts = [0u32; 16];
    let mut out: Vec<Piece> = Vec::new();
    let mut at = 0usize;
    let mut i = 0;
    while i < events.len() {
        let pos = events[i].0;
        if pos > at && counts.iter().any(|&c| c != 0) {
            let owner = (0..NONE).find(|&c| counts[c as usize] != 0).unwrap_or(NONE);
            let mut flags = 0;
            for (code, flag) in [
                (SLAB_RESIDENT, F_SLAB_RESIDENT),
                (SLAB_OTHER, F_SLAB_OTHER),
                (KEPT, F_KEPT),
            ] {
                if counts[code as usize] != 0 {
                    flags |= flag;
                }
            }
            if owner < FILLED_PAST && counts[FILLED_PAST as usize] != 0 {
                flags |= F_IN_PAST;
            }
            if owner < BUFFER && counts[BUFFER as usize] != 0 {
                flags |= F_IN_BUFFER;
            }
            if owner < NONE && counts[owner as usize] > 1 {
                flags |= F_TWICE;
            }
            match out.last_mut() {
                Some(last) if last.end == at && last.owner == owner && last.flags == flags => {
                    last.end = pos
                }
                _ => out.push(Piece {
                    start: at,
                    end: pos,
                    owner,
                    flags,
                }),
            }
        }
        while i < events.len() && events[i].0 == pos {
            let (_, begins, code) = events[i];
            if begins {
                counts[code as usize] += 1;
            } else {
                counts[code as usize] -= 1;
            }
            i += 1;
        }
        at = pos;
    }
    out
}

/// The parts of `[s, e)` that lie in `maps` (start, end, target; disjoint, by
/// start), as (target address, bytes, map end in target addresses); returns the
/// bytes that lie in none.
fn through(
    maps: &[(usize, usize, usize)],
    s: usize,
    e: usize,
    mut f: impl FnMut(usize, usize),
) -> usize {
    let mut outside = e - s;
    let mut i = maps.partition_point(|m| m.1 <= s);
    while let Some(&(ms, me, target)) = maps.get(i) {
        if ms >= e {
            break;
        }
        let (lo, hi) = (s.max(ms), e.min(me));
        if lo < hi {
            f(target + (lo - ms), hi - lo);
            outside -= hi - lo;
        }
        i += 1;
    }
    outside
}

const RESIDENT: usize = 0;
const PAGED: usize = 1;
const UNTOUCHED: usize = 2;
const NO_ANSWER: usize = 3;

/// What the kernel says of pages, asked a window at a time.
struct States {
    page: usize,
    start: usize,
    vec: Vec<u8>,
    ok: bool,
    calls: u32,
}

impl States {
    fn new() -> States {
        // SAFETY: no arguments beyond the name.
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize;
        States {
            page,
            start: 0,
            vec: Vec::new(),
            ok: false,
            calls: 0,
        }
    }

    /// The state of the page at `at`; `limit` is where the mapped memory that
    /// holds it ends (a window never reaches past it).
    fn of(&mut self, at: usize, limit: usize) -> usize {
        const WINDOW: usize = 64 << 20;
        let p = at & !(self.page - 1);
        if p < self.start || p >= self.start + self.vec.len() * self.page {
            let end = ((limit + self.page - 1) & !(self.page - 1))
                .min(p + WINDOW)
                .max(p + self.page);
            self.vec.clear();
            self.vec.resize((end - p) / self.page, 0);
            self.start = p;
            self.calls += 1;
            // SAFETY: `vec` has a byte for each page of the range; `mincore` writes nothing else and fails on memory that is not mapped.
            self.ok = unsafe {
                libc::mincore(
                    p as *const libc::c_void,
                    end - p,
                    self.vec.as_mut_ptr().cast(),
                )
            } == 0;
        }
        if !self.ok {
            return NO_ANSWER;
        }
        match self.vec[(p - self.start) / self.page] {
            v if v & 0x1 != 0 => RESIDENT,
            v if v & 0x20 != 0 => PAGED,
            _ => UNTOUCHED,
        }
    }

    /// Bytes of `[s, e)` by state, added to `into`.
    fn add(&mut self, s: usize, e: usize, limit: usize, into: &mut [u64; 4]) {
        let mut at = s;
        while at < e {
            let next = ((at & !(self.page - 1)) + self.page).min(e);
            into[self.of(at, limit)] += (next - at) as u64;
            at = next;
        }
    }
}

/// Bytes by owner and state, and of each owner the bytes under each flag.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub by: [[u64; 4]; 8],
    pub flagged: [[u64; 6]; 8],
    /// Everything of the kind (the pool's allocated pages; the committed private
    /// memory), by state.
    pub all: [u64; 4],
}

impl Table {
    fn piece(&mut self, states: &mut States, p: &Piece, s: usize, e: usize, limit: usize) {
        let mut got = [0u64; 4];
        states.add(s, e, limit, &mut got);
        let row = &mut self.by[p.owner as usize];
        for (a, b) in row.iter_mut().zip(got) {
            *a += b;
        }
        for (i, (flag, _)) in FLAGS.iter().enumerate() {
            if p.flags & flag != 0 {
                self.flagged[p.owner as usize][i] += (e - s) as u64;
            }
        }
    }

    /// "Nothing the backend knows": all minus what has an owner (its flag
    /// columns are the flagged pieces without an owner, as counted).
    fn settle(&mut self) {
        for state in 0..4 {
            let owned: u64 = self.by[..NONE as usize].iter().map(|r| r[state]).sum();
            self.by[NONE as usize][state] = self.all[state].saturating_sub(owned);
        }
    }

    fn write(&self, out: &mut String) {
        let mb = |b: u64| (b + (1 << 19)) >> 20;
        for (owner, name) in OWNERS.iter().enumerate() {
            let r = &self.by[owner];
            let total: u64 = r.iter().sum();
            let _ = write!(
                out,
                " [{name}: {} MB = res {} cmp {} untouched {}",
                mb(total),
                mb(r[RESIDENT]),
                mb(r[PAGED]),
                mb(r[UNTOUCHED])
            );
            if r[NO_ANSWER] != 0 {
                let _ = write!(out, " no answer {}", mb(r[NO_ANSWER]));
            }
            for (i, (_, flag)) in FLAGS.iter().enumerate() {
                if self.flagged[owner][i] >> 19 != 0 {
                    let _ = write!(out, "; {flag} {}", mb(self.flagged[owner][i]));
                }
            }
            out.push(']');
        }
    }
}

/// What giving back a set of pool ranges would give: all of it (each byte
/// once); what is left when everything another owner names or a no-copy buffer
/// lies over is taken out, and what is shown at more than one title address;
/// and of that the whole 16 KiB host pages and the whole 64 KiB pool pages, by
/// state (resident, compressed, never touched, no answer).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct DryRun {
    pub all: u64,
    pub free: u64,
    pub in_16k: [u64; 4],
    pub in_64k: [u64; 4],
}

/// `a` without `b` (both merged, disjoint, by start).
fn subtract(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(a.len());
    let mut j = 0;
    for &(s, e) in a {
        let mut at = s;
        while j < b.len() && b[j].1 <= at {
            j += 1;
        }
        let mut k = j;
        while at < e {
            match b.get(k) {
                Some(&(bs, be)) if bs < e => {
                    if bs > at {
                        out.push((at, bs));
                    }
                    at = at.max(be);
                    k += 1;
                }
                _ => {
                    out.push((at, e));
                    at = e;
                }
            }
        }
    }
    out
}

/// The ranges of `spans` with one of `codes`, merged.
fn merged(spans: &[(u8, usize, usize)], codes: &[u8]) -> Vec<(usize, usize)> {
    let of: Vec<(u8, usize, usize)> = spans
        .iter()
        .filter(|s| codes.contains(&s.0))
        .map(|&(_, s, e)| (0, s, e))
        .collect();
    resolve(&of).iter().map(|p| (p.start, p.end)).collect()
}

/// The 64 KiB pool pages that exactly two of `maps` show (each: start in the pool,
/// end, title address of the start), one view lying in one of `pools` and the
/// other in one of `windows` (address, bytes): (pool address, the view in the
/// pool, the view in the window). `filed.rs`: pages only the GPU's window shows.
pub fn shown_in_both(
    maps: &[(usize, usize, usize)],
    pools: &[(usize, usize)],
    windows: &[(usize, usize)],
) -> Vec<(usize, usize, usize)> {
    const PAGE: usize = 0x1_0000;
    let mut views: Vec<(usize, usize)> = Vec::new();
    for &(p, e, s) in maps {
        let mut q = p & !(PAGE - 1);
        while q < e {
            views.push((q, (s.wrapping_add(q.wrapping_sub(p))) & !(PAGE - 1)));
            q += PAGE;
        }
    }
    views.sort_unstable();
    views.dedup();
    let inside = |ranges: &[(usize, usize)], a: usize| {
        ranges.iter().any(|r| a >= r.0 && a + PAGE <= r.0 + r.1)
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < views.len() {
        let mut j = i + 1;
        while j < views.len() && views[j].0 == views[i].0 {
            j += 1;
        }
        if j - i == 2 {
            let (a, b) = (views[i].1, views[i + 1].1);
            if inside(pools, a) && inside(windows, b) {
                out.push((views[i].0, a, b));
            } else if inside(pools, b) && inside(windows, a) {
                out.push((views[i].0, b, a));
            }
        }
        i = j;
    }
    out
}

/// The 64 KiB pool pages that exactly one of `maps` shows (each: start in the
/// pool, end, title address of the start), with the title address of that one
/// view, for the views that lie whole in one of `pools` (address, bytes): the
/// pages of the title's streaming pool that are on its free list (`freed.rs`).
pub fn shown_once(maps: &[(usize, usize, usize)], pools: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const PAGE: usize = 0x1_0000;
    let mut events: Vec<(usize, bool, usize)> = Vec::with_capacity(maps.len() * 2);
    for &(p, e, s) in maps {
        if p < e {
            events.push((p, true, s.wrapping_sub(p)));
            events.push((e, false, s.wrapping_sub(p)));
        }
    }
    events.sort_unstable();
    let mut out = Vec::new();
    // (The mappings open now, as title address minus pool address: a handful.)
    let mut open: Vec<usize> = Vec::new();
    let (mut at, mut i) = (0usize, 0);
    while i < events.len() {
        let pos = events[i].0;
        if open.len() == 1 && pos > at {
            let delta = open[0];
            let mut q = at.next_multiple_of(PAGE);
            while q + PAGE <= pos {
                let view = q.wrapping_add(delta);
                if pools
                    .iter()
                    .any(|&(base, len)| view >= base && view + PAGE <= base + len)
                {
                    out.push((q, view));
                }
                q += PAGE;
            }
        }
        while i < events.len() && events[i].0 == pos {
            let (_, begins, delta) = events[i];
            if begins {
                open.push(delta);
            } else if let Some(k) = open.iter().position(|&d| d == delta) {
                open.swap_remove(k);
            }
            i += 1;
        }
        at = pos;
    }
    out
}

/// What one owner census found.
#[derive(Default, Clone, Debug)]
pub struct Owners {
    pub pool: Table,
    pub private: Table,
    /// Ranges named, by code, and their bytes in no committed memory.
    pub spans: [u32; 16],
    pub outside: [u64; 16],
    pub pieces: usize,
    pub mincores: u32,
    /// Each owner by itself, whatever else names the same memory: the title
    /// addresses its ranges span (merged: what the census before this one
    /// asked the kernel about), and the pool pages and the private memory
    /// behind them, each byte once, by state.
    /// The dry run of giving back the levels above the cap ([`DryRun`]), for the
    /// three markers and for "drawn and ends".
    pub dry: [DryRun; 4],
    /// The pool's allocated pages by how many title addresses show them (none,
    /// one, two or more), by state; and the longest mapping (title start, bytes).
    /// The title shows its whole pool once at a range its code never reads
    /// (`analysis/decoded/texture-memory.md`: P) and a page in use also in its CPU
    /// window, its GPU window or both: a page shown ONCE is on the title's free list.
    pub shown: [[u64; 4]; 3],
    pub longest_map: (usize, usize),
    pub alone_span: [u64; 8],
    pub alone_pool: [[u64; 4]; 8],
    pub alone_private: [[u64; 4]; 8],
}

/// Sort `spans` (title addresses) over the mappings and ask the kernel.
/// `physical`: (title start, end, pool address); `private`: (start, end);
/// `allocated`: the pool's allocated runs (pool address, bytes); all by start.
pub fn count(
    spans: &[(u8, usize, usize)],
    physical: &[(usize, usize, usize)],
    private: &[(usize, usize)],
    allocated: &[(usize, usize)],
    pool_end: usize,
) -> Owners {
    let mut o = Owners::default();
    let private_maps: Vec<(usize, usize, usize)> =
        private.iter().map(|&(s, e)| (s, e, s)).collect();
    let (mut in_pool, mut in_private) = (Vec::with_capacity(spans.len()), Vec::new());
    for &(code, s, e) in spans {
        if s >= e || code >= 16 {
            continue;
        }
        o.spans[code as usize] += 1;
        let left = through(physical, s, e, |at, n| in_pool.push((code, at, at + n)));
        // (What is left may lie in private memory; ranges are small, so the walk
        // over the whole of `[s, e)` again is cheap.)
        let outside = if left == 0 {
            0
        } else {
            through(&private_maps, s, e, |at, n| {
                in_private.push((code, at, at + n))
            }) + left
                - (e - s)
        };
        o.outside[code as usize] += outside as u64;
    }
    let mut states = States::new();
    // The pool: its allocated pages, and of those the pieces.
    let runs: Vec<(usize, usize, usize)> =
        allocated.iter().map(|&(at, n)| (at, at + n, at)).collect();
    for &(s, e, _) in &runs {
        states.add(s, e, pool_end, &mut o.pool.all);
    }
    let pieces = resolve(&in_pool);
    o.pieces = pieces.len();
    for p in &pieces {
        let mut table = std::mem::take(&mut o.pool);
        through(&runs, p.start, p.end, |at, n| {
            table.piece(&mut states, p, at, at + n, pool_end)
        });
        o.pool = table;
    }
    o.pool.settle();
    // Private committed memory.
    for &(s, e) in private {
        states.add(s, e, e, &mut o.private.all);
    }
    let pieces = resolve(&in_private);
    o.pieces += pieces.len();
    for p in &pieces {
        let mut table = std::mem::take(&mut o.private);
        through(&private_maps, p.start, p.end, |at, n| {
            let limit = private_maps[private_maps.partition_point(|m| m.1 <= at)].1;
            table.piece(&mut states, p, at, at + n, limit);
        });
        o.private = table;
    }
    o.private.settle();
    for code in 0..NONE {
        let of = |list: &[(u8, usize, usize)]| -> Vec<(u8, usize, usize)> {
            list.iter().filter(|s| s.0 == code).copied().collect()
        };
        o.alone_span[code as usize] = resolve(&of(spans))
            .iter()
            .map(|p| (p.end - p.start) as u64)
            .sum();
        for p in resolve(&of(&in_pool)) {
            let mut got = [0u64; 4];
            through(&runs, p.start, p.end, |at, n| {
                states.add(at, at + n, pool_end, &mut got)
            });
            for (a, b) in o.alone_pool[code as usize].iter_mut().zip(got) {
                *a += b;
            }
        }
        for p in resolve(&of(&in_private)) {
            let mut got = [0u64; 4];
            through(&private_maps, p.start, p.end, |at, n| {
                let limit = private_maps[private_maps.partition_point(|m| m.1 <= at)].1;
                states.add(at, at + n, limit, &mut got);
            });
            for (a, b) in o.alone_private[code as usize].iter_mut().zip(got) {
                *a += b;
            }
        }
    }
    // The dry run: pool ranges of each marker, less what anything else names or
    // wraps, less what the title shows at more than one address.
    let blocked = merged(
        &in_pool,
        &[
            PLACED_FILLED,
            OBJECT_FILLED,
            3,
            4,
            5,
            BUFFER,
            KEPT,
            SLAB_RESIDENT,
            SLAB_OTHER,
        ],
    );
    let shown: Vec<(u8, usize, usize)> = physical
        .iter()
        .map(|&(s, e, p)| (0, p, p + (e - s)))
        .collect();
    let shown_twice: Vec<(usize, usize)> = resolve(&shown)
        .iter()
        .filter(|p| p.flags & F_TWICE != 0)
        .map(|p| (p.start, p.end))
        .collect();
    o.longest_map = physical
        .iter()
        .map(|&(s, e, _)| (s, e - s))
        .max_by_key(|m| m.1)
        .unwrap_or((0, 0));
    let mut at = 0;
    let shown_pieces = resolve(&shown);
    for &(rs, re, _) in &runs {
        // (What no mapping shows: the gaps between the pieces.)
        let mut cursor = rs;
        while at < shown_pieces.len() && shown_pieces[at].end <= rs {
            at += 1;
        }
        let mut k = at;
        while let Some(p) = shown_pieces.get(k).filter(|p| p.start < re) {
            let (lo, hi) = (p.start.max(rs), p.end.min(re));
            if lo > cursor {
                states.add(cursor, lo, pool_end, &mut o.shown[0]);
            }
            states.add(
                lo,
                hi,
                pool_end,
                &mut o.shown[if p.flags & F_TWICE != 0 { 2 } else { 1 }],
            );
            cursor = hi;
            k += 1;
        }
        if cursor < re {
            states.add(cursor, re, pool_end, &mut o.shown[0]);
        }
    }
    let drawn = merged(&in_pool, &[ABOVE_CAP_DRAWN]);
    let ends = merged(&in_pool, &[ABOVE_CAP_ENDS]);
    let not_ends = subtract(&drawn, &ends);
    let sets = [
        merged(&in_pool, &[ABOVE_CAP]),
        drawn.clone(),
        ends,
        subtract(&drawn, &not_ends),
    ];
    for (dry, set) in o.dry.iter_mut().zip(sets) {
        dry.all = set.iter().map(|&(s, e)| (e - s) as u64).sum();
        let free = subtract(&subtract(&set, &blocked), &shown_twice);
        dry.free = free.iter().map(|&(s, e)| (e - s) as u64).sum();
        for (unit, into) in [
            (states.page.max(16384), &mut dry.in_16k),
            (0x1_0000, &mut dry.in_64k),
        ] {
            for &(s, e) in &free {
                let (lo, hi) = (s.next_multiple_of(unit), e & !(unit - 1));
                if lo < hi {
                    through(&runs, lo, hi, |at, n| {
                        states.add(at, at + n, pool_end, into)
                    });
                }
            }
        }
    }
    o.mincores = states.calls;
    o
}

/// The owner part of the census line (empty when off or the backend is not there).
pub fn line() -> String {
    if !on() {
        return String::new();
    }
    let Some(ranges) = GPU_OWNERS.get() else {
        return String::new();
    };
    let began = std::time::Instant::now();
    let spans = ranges();
    let asked_ms = began.elapsed().as_millis();
    let (physical, private) = vm::owner_maps();
    let allocated = phys::allocated_runs();
    let pool_end = phys::pool_range().map_or(0, |(b, l)| b + l);
    let o = count(&spans, &physical, &private, &allocated, pool_end);
    let mut out = String::from(
        "title memory by owner (each byte once, the first owner that applies); the pool's allocated pages:",
    );
    o.pool.write(&mut out);
    out.push_str("; private committed memory:");
    o.private.write(&mut out);
    let _ = write!(
        out,
        "; ranges named: placed filled {}, object filled {}, past the host's levels {}, targets {}, depth {}, unordered {}, buffers {}, resident slabs {}, other slabs {}, kept buffers {}",
        o.spans[0],
        o.spans[1],
        o.spans[2],
        o.spans[3],
        o.spans[4],
        o.spans[5],
        o.spans[6],
        o.spans[SLAB_RESIDENT as usize],
        o.spans[SLAB_OTHER as usize],
        o.spans[KEPT as usize]
    );
    out.push_str("; each owner by itself (title addresses spanned -> pool pages each once = res/cmp/untouched + private memory = res/cmp/untouched, MB):");
    let mb = |b: u64| (b + (1 << 19)) >> 20;
    for (code, name) in OWNERS.iter().enumerate().take(NONE as usize) {
        let (p, v) = (o.alone_pool[code], o.alone_private[code]);
        let _ = write!(
            out,
            " [{name}: {} -> {} = {}/{}/{} + {} = {}/{}/{}]",
            mb(o.alone_span[code]),
            mb(p.iter().sum()),
            mb(p[RESIDENT]),
            mb(p[PAGED]),
            mb(p[UNTOUCHED]),
            mb(v.iter().sum()),
            mb(v[RESIDENT]),
            mb(v[PAGED]),
            mb(v[UNTOUCHED])
        );
    }
    out.push_str("; dry run, the levels above the cap given back (pool, MB: all each byte once -> not named or wrapped by anything else and shown at one address only -> of that in whole 16 KiB pages = res/cmp/untouched | in whole 64 KiB pages = res/cmp/untouched):");
    for (name, d) in [
        "every filled texture",
        "those a draw read in the last two frames",
        "those whose readable memory ends with the layout",
        "drawn and ends",
    ]
    .iter()
    .zip(o.dry)
    {
        let _ = write!(
            out,
            " [{name}: {} -> {} -> {} = {}/{}/{} | {} = {}/{}/{}]",
            mb(d.all),
            mb(d.free),
            mb(d.in_16k.iter().sum()),
            mb(d.in_16k[RESIDENT]),
            mb(d.in_16k[PAGED]),
            mb(d.in_16k[UNTOUCHED]),
            mb(d.in_64k.iter().sum()),
            mb(d.in_64k[RESIDENT]),
            mb(d.in_64k[PAGED]),
            mb(d.in_64k[UNTOUCHED])
        );
    }
    let _ = write!(
        out,
        "; the pool's allocated pages by the title addresses that show them (MB = res/cmp/untouched):"
    );
    for (name, r) in ["none", "one", "two or more"].iter().zip(o.shown) {
        let _ = write!(
            out,
            " [{name}: {} = {}/{}/{}]",
            mb(r.iter().sum()),
            mb(r[RESIDENT]),
            mb(r[PAGED]),
            mb(r[UNTOUCHED])
        );
    }
    let _ = write!(
        out,
        " (longest mapping {:#x} + {} MB)",
        o.longest_map.0,
        o.longest_map.1 >> 20
    );
    let outside: u64 = o.outside.iter().sum();
    let _ = write!(
        out,
        "; not in the memory manager's committed memory {} MB (filled {}, past {}, host-only {}, buffers {}); {} pieces, {} mincore calls, backend {asked_ms} ms, all {} ms",
        outside >> 20,
        (o.outside[0] + o.outside[1]) >> 20,
        o.outside[2] >> 20,
        (o.outside[3] + o.outside[4] + o.outside[5]) >> 20,
        o.outside[6] >> 20,
        o.pieces,
        o.mincores,
        began.elapsed().as_millis()
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lowest_owner_wins_and_pieces_are_disjoint() {
        // A placed texture's levels at 100..200, the range past another's at
        // 150..400, a target at 300..500, a resident slab over 0..250.
        let pieces = resolve(&[
            (PLACED_FILLED, 100, 200),
            (FILLED_PAST, 150, 400),
            (3, 300, 500),
            (SLAB_RESIDENT, 0, 250),
        ]);
        assert_eq!(
            pieces,
            vec![
                Piece {
                    start: 0,
                    end: 100,
                    owner: NONE,
                    flags: F_SLAB_RESIDENT
                },
                Piece {
                    start: 100,
                    end: 150,
                    owner: PLACED_FILLED,
                    flags: F_SLAB_RESIDENT
                },
                Piece {
                    start: 150,
                    end: 200,
                    owner: PLACED_FILLED,
                    flags: F_SLAB_RESIDENT | F_IN_PAST
                },
                Piece {
                    start: 200,
                    end: 250,
                    owner: FILLED_PAST,
                    flags: F_SLAB_RESIDENT
                },
                Piece {
                    start: 250,
                    end: 400,
                    owner: FILLED_PAST,
                    flags: 0
                },
                Piece {
                    start: 400,
                    end: 500,
                    owner: 3,
                    flags: 0
                },
            ]
        );
        // Every byte once.
        assert_eq!(pieces.iter().map(|p| p.end - p.start).sum::<usize>(), 500);
    }

    #[test]
    fn two_ranges_of_one_owner_over_the_same_bytes_count_once_and_are_flagged() {
        let pieces = resolve(&[
            (OBJECT_FILLED, 0, 100),
            (OBJECT_FILLED, 50, 150),
            (BUFFER, 120, 130),
        ]);
        assert_eq!(
            pieces,
            vec![
                Piece {
                    start: 0,
                    end: 50,
                    owner: OBJECT_FILLED,
                    flags: 0
                },
                Piece {
                    start: 50,
                    end: 100,
                    owner: OBJECT_FILLED,
                    flags: F_TWICE
                },
                Piece {
                    start: 100,
                    end: 120,
                    owner: OBJECT_FILLED,
                    flags: 0
                },
                Piece {
                    start: 120,
                    end: 130,
                    owner: OBJECT_FILLED,
                    flags: F_IN_BUFFER
                },
                Piece {
                    start: 130,
                    end: 150,
                    owner: OBJECT_FILLED,
                    flags: 0
                },
            ]
        );
    }

    /// The collector on memory whose state is known: a "pool" of 64 host pages
    /// shown at two "title" addresses (one map entry each), half of it written;
    /// a texture named through each view counts once, by the bytes it has.
    #[test]
    fn a_pool_page_named_through_two_views_counts_once_by_state() {
        let page = States::new().page;
        let len = 64 * page;
        // SAFETY: a fresh private anonymous mapping, written in its first half only.
        let pool = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as usize;
        assert_ne!(pool, libc::MAP_FAILED as usize);
        unsafe { std::ptr::write_bytes(pool as *mut u8, 1, len / 2) };
        // Two title views of the whole pool (made-up addresses: only the maps say where they lead).
        let (view_a, view_b) = (0x10_0000_0000usize, 0x20_0000_0000usize);
        let physical = [(view_a, view_a + len, pool), (view_b, view_b + len, pool)];
        let allocated = [(pool, len)];
        // A filled texture over pages 8..40 through view A (its last quarter page left out),
        // the same memory again through view B, a target over pages 36..48, and a range
        // that reaches 3 pages past the view's end.
        let spans = [
            (
                PLACED_FILLED,
                view_a + 8 * page,
                view_a + 40 * page - page / 4,
            ),
            (
                PLACED_FILLED,
                view_b + 8 * page,
                view_b + 40 * page - page / 4,
            ),
            (3, view_b + 36 * page, view_b + 48 * page),
            (BUFFER, view_a + 62 * page, view_a + 67 * page),
        ];
        let o = count(&spans, &physical, &[], &allocated, pool + len);
        let p = page as u64;
        assert_eq!(
            o.pool.all[RESIDENT] + o.pool.all[PAGED],
            32 * p,
            "{:?}",
            o.pool.all
        );
        assert_eq!(o.pool.all[UNTOUCHED], 32 * p);
        let filled = o.pool.by[PLACED_FILLED as usize];
        assert_eq!(filled[RESIDENT] + filled[PAGED], 24 * p);
        assert_eq!(filled[UNTOUCHED], 8 * p - p / 4);
        assert_eq!(
            o.pool.flagged[PLACED_FILLED as usize][5],
            32 * p - p / 4,
            "named twice"
        );
        let target = o.pool.by[3];
        assert_eq!(
            (target[RESIDENT] + target[PAGED], target[UNTOUCHED]),
            (0, 8 * p + p / 4)
        );
        assert_eq!(o.pool.by[BUFFER as usize][UNTOUCHED], 2 * p);
        assert_eq!(o.outside[BUFFER as usize], 3 * p);
        let none = o.pool.by[NONE as usize];
        assert_eq!(none[RESIDENT] + none[PAGED], 8 * p);
        assert_eq!(
            none[UNTOUCHED],
            32 * p - (8 * p - p / 4) - (8 * p + p / 4) - 2 * p
        );
        // By itself the target has all its 12 pages, and the texture's two views are one stretch of pool.
        assert_eq!(o.alone_pool[3].iter().sum::<u64>(), 12 * p);
        assert_eq!(o.alone_span[PLACED_FILLED as usize], 2 * (32 * p - p / 4));
        assert_eq!(
            o.alone_pool[PLACED_FILLED as usize].iter().sum::<u64>(),
            32 * p - p / 4
        );
        // All rows together are the pool.
        assert_eq!(o.pool.by.iter().flatten().sum::<u64>(), len as u64);
        unsafe { libc::munmap(pool as *mut libc::c_void, len) };
    }

    #[test]
    fn pages_shown_in_the_page_pool_only_are_the_free_ones() {
        const K: usize = 0x1_0000;
        let (pool, p, a, b) = (
            0x1000_0000_0000usize,
            0x70_0000_0000usize,
            0x20_0000_0000usize,
            0x30_0000_0000usize,
        );
        // P shows pool pages 0..16. Page 2 is also in window A, pages 4..6 in window B,
        // page 5 in both, half of page 9 in B (a 32 KiB mapping), and page 12 is shown
        // once but by a mapping outside every page pool.
        let maps = [
            (pool, pool + 12 * K, p),
            (pool + 13 * K, pool + 16 * K, p + 13 * K),
            (pool + 2 * K, pool + 3 * K, a),
            (pool + 4 * K, pool + 6 * K, b),
            (pool + 5 * K, pool + 6 * K, a + K),
            (pool + 9 * K, pool + 9 * K + K / 2, b + 8 * K),
            (pool + 12 * K, pool + 13 * K, a + 5 * K),
        ];
        let free = shown_once(&maps, &[(p, 16 * K)]);
        let pages: Vec<usize> = free.iter().map(|&(q, _)| (q - pool) / K).collect();
        assert_eq!(pages, vec![0, 1, 3, 6, 7, 8, 10, 11, 13, 14, 15]);
        // Each with its view in P.
        assert!(free.iter().all(|&(q, view)| view - p == q - pool));
        // No page pool registered: nothing is free.
        assert!(shown_once(&maps, &[]).is_empty());
        // A page pool that ends inside a page: that page is not its.
        assert_eq!(shown_once(&maps, &[(p, K + K / 2)]).len(), 1);
    }

    #[test]
    fn subtracting_ranges() {
        assert_eq!(
            subtract(
                &[(0, 100), (200, 300)],
                &[(10, 20), (90, 210), (250, 260), (400, 500)]
            ),
            vec![(0, 10), (20, 90), (210, 250), (260, 300)]
        );
        assert_eq!(subtract(&[(0, 100)], &[]), vec![(0, 100)]);
        assert_eq!(subtract(&[(0, 100), (150, 160)], &[(0, 200)]), vec![]);
        assert_eq!(
            merged(&[(8, 0, 10), (9, 5, 20), (8, 10, 12), (8, 30, 40)], &[8]),
            vec![(0, 12), (30, 40)]
        );
    }

    /// The dry run on memory whose state is known: above-cap memory over pool pages
    /// 4..20 (ending a quarter page into page 20), with a texture's own levels over
    /// page 6 and the pool's pages 16.. shown at a second address.
    #[test]
    fn the_dry_run_counts_whole_free_pages_only() {
        let page = States::new().page;
        let len = 64 * page;
        // SAFETY: a fresh private anonymous mapping, its first 8 pages written.
        let pool = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as usize;
        unsafe { std::ptr::write_bytes(pool as *mut u8, 1, 8 * page) };
        let (view_a, view_b) = (0x10_0000_0000usize, 0x20_0000_0000usize);
        let physical = [
            (view_a, view_a + len, pool),
            (view_b, view_b + 48 * page, pool + 16 * page),
        ];
        let spans = [
            (ABOVE_CAP, view_a + 4 * page, view_a + 20 * page + page / 4),
            (
                ABOVE_CAP_DRAWN,
                view_a + 4 * page,
                view_a + 20 * page + page / 4,
            ),
            (PLACED_FILLED, view_a + 6 * page, view_a + 7 * page - 1),
        ];
        let o = count(&spans, &physical, &[], &[(pool, len)], pool + len);
        let p = page as u64;
        let d = o.dry[0];
        assert_eq!(d.all, 16 * p + p / 4);
        // Less the texture's own levels (page 6 but its last byte) and what is shown twice (16..).
        assert_eq!(d.free, 12 * p - (p - 1));
        // Whole host pages: 4, 5, 7..16: eleven; 4..8 were written.
        assert_eq!(d.in_16k.iter().sum::<u64>(), 11 * p);
        assert_eq!(d.in_16k[RESIDENT] + d.in_16k[PAGED], 3 * p);
        assert_eq!(o.dry[1], d);
        // Pages 0..16 are shown once, 16..64 twice.
        assert_eq!(o.shown[1].iter().sum::<u64>(), 16 * p);
        assert_eq!(o.shown[1][RESIDENT] + o.shown[1][PAGED], 8 * p);
        assert_eq!(o.shown[2].iter().sum::<u64>(), 48 * p);
        assert_eq!(o.shown[0].iter().sum::<u64>(), 0);
        assert_eq!(o.longest_map, (view_a, len));
        assert_eq!(o.dry[2], DryRun::default());
        unsafe { libc::munmap(pool as *mut libc::c_void, len) };
    }

    #[test]
    fn private_memory_is_counted_apart_and_a_freed_pool_run_is_left_out() {
        let page = States::new().page;
        let len = 16 * page;
        // SAFETY: fresh private anonymous mappings.
        let private = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as usize;
        let pool = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as usize;
        unsafe { std::ptr::write_bytes(private as *mut u8, 1, 4 * page) };
        unsafe { std::ptr::write_bytes(pool as *mut u8, 1, len) };
        let view = 0x30_0000_0000usize;
        // Only the pool's first 8 pages are allocated; the view still shows all 16.
        let o = count(
            &[
                (OBJECT_FILLED, private, private + 6 * page),
                (4, view, view + len),
            ],
            &[(view, view + len, pool)],
            &[(private, private + len)],
            &[(pool, 8 * page)],
            pool + len,
        );
        let p = page as u64;
        let filled = o.private.by[OBJECT_FILLED as usize];
        assert_eq!(
            (filled[RESIDENT] + filled[PAGED], filled[UNTOUCHED]),
            (4 * p, 2 * p)
        );
        assert_eq!(o.private.by[NONE as usize].iter().sum::<u64>(), 10 * p);
        assert_eq!(o.pool.by[4].iter().sum::<u64>(), 8 * p);
        assert_eq!(o.pool.all.iter().sum::<u64>(), 8 * p);
        unsafe {
            libc::munmap(private as *mut libc::c_void, len);
            libc::munmap(pool as *mut libc::c_void, len);
        }
    }
    #[test]
    fn pages_shown_in_a_pool_and_a_window_only_are_found() {
        const P: usize = 0x1_0000;
        let pool = 0x1000_0000_0000;
        // Pool view of four pages; the window shows pages 1 and 2; the CPU shows page 2 too.
        let maps = [
            (pool, pool + 4 * P, 0x7000_0000),
            (pool + P, pool + 3 * P, 0x9000_0000),
            (pool + 2 * P, pool + 3 * P, 0x5000_0000),
        ];
        let got = shown_in_both(&maps, &[(0x7000_0000, 4 * P)], &[(0x9000_0000, 0x100 * P)]);
        assert_eq!(got, [(pool + P, 0x7000_0000 + P, 0x9000_0000)]);
        // Shown twice but the second view is no window: not found.
        assert!(shown_in_both(&maps, &[(0x7000_0000, 4 * P)], &[(0x5000_0000, P)]).is_empty());
    }
}
