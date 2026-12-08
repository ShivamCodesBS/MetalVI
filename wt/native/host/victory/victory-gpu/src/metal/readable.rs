//! `XH_GPU_ROOT_MAP`: what the kernel said of title memory a root view
//! points into (how far it is readable from an address), kept until the
//! memory service says the answer may have changed.
//!
//! A root view is an address without a length: the backend asks the kernel
//! how far the memory is mapped from there (`draw.rs` `root_memory_now`).
//! Run wk1 asked 437 times a frame in the cell with 4 replaced mappings a
//! frame reported: the same questions again and again, because the tables
//! before this one (`buffers::STRETCHES`, the thread's `WINDOWS`) keep an
//! answer only when 64 KiB are left behind the address, and no answer "not
//! readable" at all.
//!
//! What is kept here, for memory the memory service manages
//! (`vm::manages`) and only for it:
//!   * stretches known readable, each with whether readable memory was seen
//!     to STOP at its end (the kernel's next mapping unreadable or absent)
//!     or the walk merely stopped there;
//!   * 4 KiB pages known unreadable.
//! What drops it, each called by the memory service under its lock, right
//! after the kernel call and before the service returns to the title:
//!   * a replaced mapping (`vm.rs` `munmap`, `wipe`, `alias` ->
//!     `buffers::replaced` -> [`replaced`]): the range is cut out of the
//!     stretches (what lies beside it stays known), a stretch that stopped
//!     at the range's start no longer "stops", unreadable pages in it are
//!     forgotten. A remap that keeps address and size is such a report: the
//!     report is by range, not by content;
//!   * a change of protection (`vm.rs` `host_protect`, the one place a
//!     commit or `VirtualProtect` reaches the kernel -> [`protected`]): to
//!     no access as a replaced mapping; to some access the unreadable pages
//!     in it are forgotten and a stretch that stopped there no longer stops.
//! A kernel answer obtained while either ran is not kept ([`SEQ`]).
//!
//! Lock order: the listeners take [`KNOWN`] with the memory service's lock
//! held and call nothing; the encoding thread never holds [`KNOWN`] while
//! it asks the memory service (`vm::managed_end`) or the kernel.
//!
//! shortcut: memory the service does not manage (the host allocator's) is
//! left to the path before this one, unchanged (`Found::Unmanaged`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    /// The kernel is asked every time as well; its answer is used and
    /// answers of this table that differ are counted.
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_ROOT_MAP").as_deref().map(str::trim) {
        Ok("check") => {
            tracing::warn!("XH_GPU_ROOT_MAP=check: root-view memory is asked of the kernel every time, beside the kept answers (root_map_check_wrong counts kept answers that differ)");
            Mode::Check
        }
        Ok("1") => {
            tracing::warn!("XH_GPU_ROOT_MAP=1: what the kernel said of root-view memory is kept until the memory service reports the mapping replaced or its protection changed");
            Mode::On
        }
        _ => Mode::Off,
    })
}

const PAGE: usize = 4096;
/// More stretches or pages than this and all is forgotten (a net; the
/// title's root views lie in a few dozen mappings).
const MOST: usize = 8192;

/// What is known of one address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Answer {
    /// Readable from the address to here; either `need` bytes are there,
    /// or readable memory stops here.
    Readable(usize),
    Unreadable,
    /// In a known stretch, with less than `need` behind it and no word
    /// that the memory stops there.
    Short,
    Cold,
}

#[derive(Default)]
pub(crate) struct Known {
    /// By first byte: end, and whether readable memory stops there.
    ok: BTreeMap<usize, (usize, bool)>,
    /// 4 KiB pages (their first byte) known unreadable.
    no: BTreeSet<usize>,
}

impl Known {
    pub(crate) fn answer(&self, at: usize, need: usize) -> Answer {
        if let Some((_, &(hi, stops))) = self.ok.range(..=at).next_back()
            && hi > at
        {
            return if stops || at.checked_add(need).is_some_and(|end| hi >= end) {
                Answer::Readable(hi)
            } else {
                Answer::Short
            };
        }
        if self.no.contains(&(at & !(PAGE - 1))) {
            Answer::Unreadable
        } else {
            Answer::Cold
        }
    }

    /// `[lo, hi)` is readable; `stops`: and what follows `hi` is not.
    pub(crate) fn learn(&mut self, mut lo: usize, mut hi: usize, mut stops: bool) {
        if hi <= lo {
            return;
        }
        if self.ok.len() >= MOST {
            self.ok.clear();
        }
        // Joined with every stretch it overlaps or touches; the word on
        // the end is that of whichever reaches furthest (the new one's when
        // both end together: it is the later look).
        let joined: Vec<(usize, (usize, bool))> = self
            .ok
            .range(..=hi)
            .rev()
            .take_while(|(_, (end, _))| *end >= lo)
            .map(|(a, b)| (*a, *b))
            .collect();
        for (start, (end, end_stops)) in joined {
            self.ok.remove(&start);
            lo = lo.min(start);
            if end > hi {
                (hi, stops) = (end, end_stops);
            }
        }
        self.ok.insert(lo, (hi, stops));
        // (Nothing readable is also listed unreadable.)
        let gone: Vec<usize> = self
            .no
            .range(lo & !(PAGE - 1)..hi)
            .copied()
            .filter(|p| *p >= lo)
            .collect();
        for p in gone {
            self.no.remove(&p);
        }
    }

    pub(crate) fn learn_unreadable(&mut self, at: usize) {
        if self.no.len() >= MOST {
            self.no.clear();
        }
        self.no.insert(at & !(PAGE - 1));
    }

    /// Nothing is known of `[at, at + len)` any more. Returns how many
    /// stretches and pages that touched.
    pub(crate) fn forget(&mut self, at: usize, len: usize) -> usize {
        let Some(end) = at.checked_add(len) else {
            return 0;
        };
        if len == 0 {
            return 0;
        }
        let mut touched = 0;
        // (Stretches are disjoint and do not touch, so in order of start
        // they are in order of end: those with `hi >= at` are the last.)
        let hit: Vec<(usize, (usize, bool))> = self
            .ok
            .range(..end)
            .rev()
            .take_while(|(_, (hi, _))| *hi >= at)
            .map(|(a, b)| (*a, *b))
            .collect();
        for (lo, (hi, stops)) in hit {
            touched += 1;
            self.ok.remove(&lo);
            if lo < at {
                // (What follows is the range itself: unknown now.)
                self.ok.insert(lo, (hi.min(at), false));
            }
            if hi > end {
                self.ok.insert(end, (hi, stops));
            }
        }
        let gone: Vec<usize> = self.no.range(at & !(PAGE - 1)..end).copied().collect();
        touched += gone.len();
        for p in gone {
            self.no.remove(&p);
        }
        touched
    }

    /// `[at, at + len)` was given some access: pages in it are not known
    /// unreadable any more, and a stretch that stopped in it (at its first
    /// byte, usually) is not known to stop.
    pub(crate) fn opened(&mut self, at: usize, len: usize) -> usize {
        let Some(end) = at.checked_add(len) else {
            return 0;
        };
        let mut touched = 0;
        for (_, (hi, stops)) in self.ok.range_mut(..end).rev() {
            if *hi < at {
                break;
            }
            if *stops && *hi < end {
                *stops = false;
                touched += 1;
            }
        }
        let gone: Vec<usize> = self.no.range(at & !(PAGE - 1)..end).copied().collect();
        touched += gone.len();
        for p in gone {
            self.no.remove(&p);
        }
        touched
    }

    #[cfg(test)]
    fn len(&self) -> (usize, usize) {
        (self.ok.len(), self.no.len())
    }
}

static KNOWN: std::sync::Mutex<Known> = std::sync::Mutex::new(Known {
    ok: BTreeMap::new(),
    no: BTreeSet::new(),
});
/// Counts reports ([`replaced`], [`protected`]): a kernel answer obtained
/// while one came in is not kept.
static SEQ: AtomicU64 = AtomicU64::new(0);
/// Whether anything is kept (the listeners' early way out: they run under
/// the memory service's lock on the title's threads).
static HOLDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) static HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HITS_UNREADABLE: AtomicU64 = AtomicU64::new(0);
pub(crate) static ASKED_COLD: AtomicU64 = AtomicU64::new(0);
pub(crate) static ASKED_SHORT: AtomicU64 = AtomicU64::new(0);
pub(crate) static UNMANAGED: AtomicU64 = AtomicU64::new(0);
pub(crate) static NOT_KEPT: AtomicU64 = AtomicU64::new(0);
pub(crate) static FORGOTTEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static CHECKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CHECK_WRONG: AtomicU64 = AtomicU64::new(0);
pub(crate) static CHECK_SHORTER: AtomicU64 = AtomicU64::new(0);

/// The counters, for the "Metal binding split" line.
pub(crate) fn counters() -> String {
    format!(
        " root_map_hits={} root_map_hits_unreadable={} root_map_asked_cold={} root_map_asked_short={} root_map_unmanaged={} root_map_not_kept={} root_map_forgotten={} root_map_checked={} root_map_check_wrong={} root_map_check_shorter={}",
        HITS.load(Relaxed),
        HITS_UNREADABLE.load(Relaxed),
        ASKED_COLD.load(Relaxed),
        ASKED_SHORT.load(Relaxed),
        UNMANAGED.load(Relaxed),
        NOT_KEPT.load(Relaxed),
        FORGOTTEN.load(Relaxed),
        CHECKED.load(Relaxed),
        CHECK_WRONG.load(Relaxed),
        CHECK_SHORTER.load(Relaxed),
    )
}

/// The memory service replaced or released the mapping at
/// `[at, at + len)` (from `buffers::replaced`, under the service's lock).
pub(crate) fn replaced(at: usize, len: usize) {
    SEQ.fetch_add(1, SeqCst);
    if !HOLDS.load(SeqCst) {
        return;
    }
    let n = KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .forget(at, len);
    FORGOTTEN.fetch_add(n as u64, Relaxed);
}

/// The memory service changed the protection of `[at, at + len)`
/// (`vm::on_protection_changed`; under the service's lock or none).
pub(crate) fn protected(at: usize, len: usize, readable: bool) {
    SEQ.fetch_add(1, SeqCst);
    if !readable {
        super::arena::invalidate(at, len);
    }
    if !HOLDS.load(SeqCst) {
        return;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let n = if readable {
        known.opened(at, len)
    } else {
        known.forget(at, len)
    };
    FORGOTTEN.fetch_add(n as u64, Relaxed);
}

/// Registers [`protected`] with the memory service (once; [`replaced`] is
/// reached through `buffers::replaced`). False when neither report can
/// arrive: nothing is kept then.
pub(crate) fn listen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // (Replaced mappings arrive when `buffers::listen` registered
        // `buffers::replaced`; a test registers it itself.)
        let on = xenora_host::services::memory::vm::on_protection_changed(protected) && (cfg!(test) || super::buffers::listening());
        if !on {
            tracing::warn!("XH_GPU_ROOT_MAP: the memory service's reports do not arrive here (another listener, or XH_GPU_KEEP_VIEWS=0): nothing is kept");
        }
        on
    })
}

/// How the kernel's mappings read from `at` on, no further than `most`:
/// the first byte of the mapping holding `at`, where readable memory ends,
/// and whether it was seen to stop there. `None`: `at` is not readable.
fn walk(at: usize, most: usize) -> Option<(usize, usize, bool)> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(
            task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            count: *mut u32,
            object: *mut u32,
        ) -> i32;
    }
    const BASIC_INFO_64: i32 = 9;
    const READ: i32 = 1;
    let limit = at.checked_add(most)?;
    let (mut lo, mut end, mut stops) = (at, at, false);
    while end < limit {
        let (mut address, mut size, mut info, mut count, mut object) =
            (end as u64, 0u64, [0i32; 9], 9u32, 0u32);
        // SAFETY: a query of this task's own address space into locals of
        // the sizes the flavour has.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut address,
                &mut size,
                BASIC_INFO_64,
                info.as_mut_ptr(),
                &mut count,
                &mut object,
            )
        };
        // (The kernel answers with the next mapping when there is none at
        // the address.)
        if kr != 0 || address as usize > end || info[0] & READ == 0 {
            stops = true;
            break;
        }
        if end == at {
            lo = address as usize;
        }
        end = (address + size) as usize;
    }
    (end > at).then_some((lo, end, stops && end <= limit))
}

pub(crate) enum Found {
    /// A kept answer: readable to here (no further than asked), or not.
    Kept(Option<usize>),
    /// The kernel's answer, just asked.
    Asked(Option<usize>),
    /// Not memory the service manages: nothing is kept of it.
    Unmanaged,
}

/// How far title memory is readable from `at`, no further than `most`;
/// a kept answer serves when `need` bytes are known behind `at` or the
/// memory is known to stop sooner.
pub(crate) fn end(at: usize, most: usize, need: usize) -> Found {
    if !listen() {
        return Found::Unmanaged;
    }
    let cap = at.saturating_add(most);
    let known = KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .answer(at, need);
    match known {
        Answer::Readable(hi) => {
            HITS.fetch_add(1, Relaxed);
            return Found::Kept(Some(hi.min(cap)));
        }
        Answer::Unreadable => {
            HITS_UNREADABLE.fetch_add(1, Relaxed);
            return Found::Kept(None);
        }
        Answer::Short | Answer::Cold => {}
    }
    let seq = SEQ.load(SeqCst);
    // (Before the kernel: where the managed memory around `at` ends. Read
    // first, so that a release between the two is caught by `SEQ`.)
    let Some(managed) = xenora_host::services::memory::vm::managed_end(at) else {
        UNMANAGED.fetch_add(1, Relaxed);
        return Found::Unmanaged;
    };
    if known == Answer::Short {
        &ASKED_SHORT
    } else {
        &ASKED_COLD
    }
    .fetch_add(1, Relaxed);
    let walked = walk(at, most);
    // Kept: the part in managed memory. Below `at` the mapping's start is
    // taken when the service manages down to it (one look, made here:
    // the memory service is never asked with `KNOWN` held, its listeners
    // take `KNOWN` under its lock).
    let walked = walked.map(|(lo, end, stops)| {
        let lo = if lo < at
            && xenora_host::services::memory::vm::managed_end(lo).is_some_and(|e| e > at)
        {
            lo
        } else {
            at
        };
        (lo, end, stops)
    });
    let mut all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    // (First "something is kept", then the look at `SEQ`; a listener
    // counts in `SEQ` first and then looks at the flag: one of the two
    // sees the other, whichever way they fall.)
    HOLDS.store(true, SeqCst);
    if SEQ.load(SeqCst) != seq {
        NOT_KEPT.fetch_add(1, Relaxed);
        return Found::Asked(walked.map(|(_, end, _)| end.min(cap)));
    }
    match walked {
        None => {
            all.learn_unreadable(at);
            Found::Asked(None)
        }
        Some((lo, end, stops)) => {
            // (Past the managed end nothing is said: so not "stops" either.)
            if end <= managed {
                all.learn(lo, end, stops);
            } else {
                all.learn(lo, managed, false);
            }
            Found::Asked(Some(end.min(cap)))
        }
    }
}

/// Check mode: this table's answer against the kernel's, both for `at`
/// with `need`; `kept`: the answer came from the table.
pub(crate) fn check(
    at: usize,
    need: usize,
    kept: bool,
    ours: Option<usize>,
    kernel: Option<usize>,
) {
    CHECKED.fetch_add(1, Relaxed);
    let wrong = match (ours, kernel) {
        (None, None) => false,
        (Some(a), Some(b)) if a == b => false,
        // (Shorter than the kernel's with `need` there: the rule of the
        // tables before this one too; not an error.)
        (Some(a), Some(b)) if a < b && a >= at.saturating_add(need) => {
            CHECK_SHORTER.fetch_add(1, Relaxed);
            false
        }
        _ => true,
    };
    if wrong && CHECK_WRONG.fetch_add(1, Relaxed) < 32 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            kept,
            ours = format_args!("{ours:x?}"),
            kernel = format_args!("{kernel:x?}"),
            "XH_GPU_ROOT_MAP=check: the answer for a root view's memory differs from the kernel's"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K64: usize = 64 << 10;

    /// The table alone: what an answer needs, what a report cuts.
    #[test]
    fn a_kept_answer_is_cut_by_the_report_that_covers_it() {
        let mut k = Known::default();
        assert_eq!(k.answer(0x10_0000, K64), Answer::Cold);
        k.learn(0x10_0000, 0x50_0000, false);
        assert_eq!(k.answer(0x10_0000, K64), Answer::Readable(0x50_0000));
        assert_eq!(k.answer(0x4f_0000, K64), Answer::Readable(0x50_0000));
        // Less than 64 KiB behind it and no word that memory stops there.
        assert_eq!(k.answer(0x4f_8000, K64), Answer::Short);
        // The kernel said it stops: the short answer is an answer.
        k.learn(0x4f_8000, 0x50_0000, true);
        assert_eq!(
            (k.len(), k.answer(0x4f_8000, K64)),
            ((1, 0), Answer::Readable(0x50_0000))
        );

        // A remap in the middle, address and size as before: the range is
        // unknown, what lies beside it stays, and the part before it does
        // not "stop" at the range (the new pages may be readable).
        assert_eq!(k.forget(0x20_0000, 0x1_0000), 1);
        assert_eq!(k.answer(0x20_0000, K64), Answer::Cold);
        assert_eq!(k.answer(0x20_8000, K64), Answer::Cold);
        assert_eq!(k.answer(0x10_0000, K64), Answer::Readable(0x20_0000));
        assert_eq!(k.answer(0x1f_8000, K64), Answer::Short);
        assert_eq!(k.answer(0x21_0000, K64), Answer::Readable(0x50_0000));
        assert_eq!(
            k.answer(0x4f_8000, K64),
            Answer::Readable(0x50_0000),
            "the far end still stops"
        );
        // Asked again, the same range joins what is beside it.
        k.learn(0x20_0000, 0x21_0000, false);
        assert_eq!(
            (k.len(), k.answer(0x10_0000, K64)),
            ((1, 0), Answer::Readable(0x50_0000))
        );

        // A report of exactly a whole stretch drops it.
        assert_eq!(k.forget(0x10_0000, 0x40_0000), 1);
        assert_eq!((k.len(), k.answer(0x30_0000, K64)), ((0, 0), Answer::Cold));

        // Unreadable pages: kept, dropped by a report over them, and by
        // the page being given access.
        k.learn_unreadable(0x60_0123);
        assert_eq!(k.answer(0x60_0fff, K64), Answer::Unreadable);
        assert_eq!(k.answer(0x60_1000, K64), Answer::Cold);
        assert_eq!(k.opened(0x60_0000, 0x4000), 1);
        assert_eq!(k.answer(0x60_0123, K64), Answer::Cold);
        k.learn_unreadable(0x60_0123);
        assert_eq!(k.forget(0x60_0000, 0x1000), 1);
        assert_eq!(k.answer(0x60_0123, K64), Answer::Cold);

        // A stretch that stops, and the memory behind it committed: it
        // does not stop any more; one that ends elsewhere is untouched.
        k.learn(0x70_0000, 0x70_4000, true);
        k.learn(0x80_0000, 0x80_4000, true);
        assert_eq!(k.answer(0x70_0000, K64), Answer::Readable(0x70_4000));
        assert_eq!(k.opened(0x70_4000, 0x1_0000), 1);
        assert_eq!(k.answer(0x70_0000, K64), Answer::Short);
        assert_eq!(k.answer(0x80_0000, K64), Answer::Readable(0x80_4000));
        // A replaced mapping that begins where a stretch stopped: the same.
        assert_eq!(k.forget(0x80_4000, 0x1000), 1);
        assert_eq!(k.answer(0x80_0000, K64), Answer::Short);
        // Learning a readable stretch over a page listed unreadable.
        k.learn_unreadable(0x90_1000);
        k.learn(0x90_0000, 0x92_0000, false);
        assert_eq!(k.answer(0x90_1000, K64), Answer::Readable(0x92_0000));
    }

    /// Through the memory service and the kernel: a kept answer goes when
    /// the service replaces the mapping under it (address and size kept),
    /// when the memory behind a stretch's end is committed, and when an
    /// unreadable page is committed.
    #[test]
    fn the_memory_services_reports_drop_kept_answers() {
        use xenora_host::services::memory::vm;
        const RW: u32 = 4;
        const NONE: u32 = 1;
        // (One listener of each kind per process; this crate has no other.)
        let _ = vm::on_mapping_replaced(crate::metal::buffers::replaced);
        assert!(listen());
        let asked = || ASKED_COLD.load(Relaxed) + ASKED_SHORT.load(Relaxed);
        let base = vm::reserve(None, 8 << 20, NONE, &Default::default()).expect("a reservation");
        vm::commit(base, 1 << 20, RW).expect("commit");
        let most = 4 << 20;

        // Asked once, then kept: 64 KiB behind the address.
        let before = asked();
        assert!(
            matches!(end(base + 0x1000, most, K64), Found::Asked(Some(e)) if e == base + (1 << 20))
        );
        assert!(
            matches!(end(base + 0x2000, most, K64), Found::Kept(Some(e)) if e == base + (1 << 20))
        );
        // The last 64 KiB: kept too, because the kernel said memory stops.
        assert!(
            matches!(end(base + (1 << 20) - 0x1000, most, K64), Found::Kept(Some(e)) if e == base + (1 << 20))
        );
        assert_eq!(asked() - before, 1);

        // The memory behind is committed: the stop is no longer known, the
        // question is asked again and the answer is the longer one.
        vm::commit(base + (1 << 20), 1 << 20, RW).expect("commit");
        assert!(
            matches!(end(base + (1 << 20) - 0x1000, most, K64), Found::Asked(Some(e)) if e == base + (2 << 20))
        );
        assert!(
            matches!(end(base + 0x1000, most, K64), Found::Kept(Some(e)) if e == base + (2 << 20))
        );

        // A page not readable: kept as such, until it is committed.
        let hole = base + (4 << 20);
        assert!(matches!(end(hole + 0x10, most, K64), Found::Asked(None)));
        assert!(matches!(end(hole + 0x20, most, K64), Found::Kept(None)));
        vm::commit(hole, 0x10000, RW).expect("commit");
        assert!(
            matches!(end(hole + 0x20, most, K64), Found::Asked(Some(e)) if e == hole + 0x10000)
        );

        // The mapping replaced with address and size as they were (the
        // pages exchanged: a decommit and a commit of the same range): the
        // kept answer for it is gone, the answers beside it are not.
        let mid = base + 0x8_0000;
        assert!(matches!(end(mid, most, K64), Found::Kept(Some(_))));
        vm::decommit(mid, 0x1_0000).expect("decommit");
        assert!(
            matches!(end(mid, most, K64), Found::Asked(None)),
            "decommitted: not readable, and asked, not remembered"
        );
        assert!(
            matches!(end(base + 0x1000, most, K64), Found::Kept(Some(e)) if e == mid),
            "what lies before the range is still known, to the range"
        );
        assert!(
            matches!(end(mid + 0x1_0000, most, K64), Found::Kept(Some(e)) if e == base + (2 << 20))
        );
        vm::commit(mid, 0x1_0000, RW).expect("commit");
        assert!(
            matches!(end(mid, most, K64), Found::Asked(Some(e)) if e == base + (2 << 20)),
            "committed again at the same address and size: asked again"
        );
        assert!(
            matches!(end(base + 0x1000, most, K64), Found::Kept(Some(e)) if e == base + (2 << 20)),
            "and the stretches are one again"
        );

        // Physical pages mapped over a range twice at the same address
        // (`XMemMapPhysicalPages`, the title's remap): each is reported.
        {
            let pages = xenora_host::services::memory::phys::allocate(2)
                .expect("two pages of the physical pool");
            let src: Vec<usize> = pages
                .iter()
                .filter_map(|p| xenora_host::services::memory::phys::resolve(*p))
                .collect();
            assert_eq!(src.len(), 2);
            let at = base + (6 << 20);
            vm::map_physical(at, K64, Some(src[0])).expect("map");
            assert!(matches!(end(at, most, K64), Found::Asked(Some(e)) if e == at + K64));
            assert!(matches!(end(at + 0x100, most, K64), Found::Kept(Some(e)) if e == at + K64));
            vm::map_physical(at, K64, Some(src[1])).expect("remap, same address and size");
            assert!(
                matches!(end(at + 0x100, most, K64), Found::Asked(Some(e)) if e == at + K64),
                "a remap that keeps address and size drops the kept answer"
            );
            vm::map_physical(at, K64, None).expect("unmap");
            assert!(matches!(end(at + 0x100, most, K64), Found::Asked(None)));
        }

        // Memory the service does not manage: nothing kept, nothing asked here.
        let mine = vec![0u8; 1 << 20];
        assert!(matches!(
            end(mine.as_ptr() as usize, most, K64),
            Found::Unmanaged
        ));

        // Released: all of it forgotten.
        vm::release(base).expect("release");
        assert!(matches!(end(base + 0x1000, most, K64), Found::Unmanaged));
    }
}
