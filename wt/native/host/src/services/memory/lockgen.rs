//! The pure parts of `XH_MEM_VM_SHORT_LOCK` (`vm.rs`), apart so a stand-alone harness can
//! test them (`rustc --edition 2024 --test lockgen.rs`; the crate's own tests do not build
//! on arm64).
//!
//! The rule they serve: a background pass (the file-backed and the free-list give-backs)
//! may act on a page only on the strength of the CURRENT state of the title's physical
//! mappings. The manager counts every change of those mappings (`PHYS_GEN`, raised under
//! its write lock by any change that shows or stops showing pool pages anywhere); a pass
//! that found its candidates at one count may act on them later, under the lock, only if
//! the count is the same then, and otherwise finds them again under that lock.

/// Whether a change of the segments `[start, end)` of an allocation can change which pool
/// pages are shown where: some segment there showed pool pages before (`old`, each
/// segment's pool address or `None`), or the range shows pool pages after (`new`).
/// Splitting and joining segments change nothing (the address-to-pool mapping is the
/// same), so only the states before and after matter.
pub fn touches_phys<I: IntoIterator<Item = Option<usize>>>(old: I, new: Option<usize>) -> bool {
    new.is_some() || old.into_iter().any(|p| p.is_some())
}

/// A pass's candidates (`set`) and the mapping count (`stamp`) they were found at.
pub struct Known<T> {
    pub stamp: u64,
    pub set: T,
    /// How many times they had to be found again (the count had moved).
    pub found_again: u64,
}

impl<T> Known<T> {
    pub fn new(stamp: u64, set: T) -> Known<T> {
        Known {
            stamp,
            set,
            found_again: 0,
        }
    }

    /// The candidates as things stand at count `now` (read under the lock the caller
    /// holds): the ones known if the count has not moved since, else `again()`'s.
    pub fn current(&mut self, now: u64, again: impl FnOnce() -> T) -> &T {
        if now != self.stamp {
            self.set = again();
            self.stamp = now;
            self.found_again += 1;
        }
        &self.set
    }
}

/// Lock times of one kind of holder or waiter, in nanoseconds, since the last read.
#[derive(Default)]
pub struct Times {
    pub total: std::sync::atomic::AtomicU64,
    pub longest: std::sync::atomic::AtomicU64,
    pub count: std::sync::atomic::AtomicU64,
}

impl Times {
    pub const fn new() -> Times {
        use std::sync::atomic::AtomicU64;
        Times {
            total: AtomicU64::new(0),
            longest: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn add(&self, ns: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.total.fetch_add(ns, Relaxed);
        self.longest.fetch_max(ns, Relaxed);
        self.count.fetch_add(1, Relaxed);
    }

    /// (total, longest, count) since the last call, set back to zero.
    pub fn take(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.total.swap(0, Relaxed),
            self.longest.swap(0, Relaxed),
            self.count.swap(0, Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_changes_of_shown_pool_pages_count() {
        // Commit or protect of private memory: nothing shown before or after.
        assert!(!touches_phys([None, None], None));
        assert!(!touches_phys(std::iter::empty(), None));
        // Mapping pool pages over reserved memory.
        assert!(touches_phys([None], Some(0x1000_0000_0000)));
        // Unmapping, decommitting, protecting or releasing a range that showed some.
        assert!(touches_phys([None, Some(0x1000_0001_0000)], None));
    }

    #[test]
    fn candidates_are_found_again_only_when_the_count_moved() {
        let mut k = Known::new(7, vec![(1usize, 2usize)]);
        let mut asked = 0;
        assert_eq!(
            k.current(7, || {
                asked += 1;
                vec![]
            }),
            &vec![(1, 2)]
        );
        assert_eq!(asked, 0, "same count: the known candidates stand");
        assert_eq!(
            k.current(9, || {
                asked += 1;
                vec![(3, 4)]
            }),
            &vec![(3, 4)]
        );
        assert_eq!((asked, k.stamp, k.found_again), (1, 9, 1));
        // A candidate that is no longer in the set found again is skipped by the caller.
        assert!(!k.current(9, Vec::new).contains(&(1, 2)));
    }

    #[test]
    fn times_keep_total_longest_and_count_until_taken() {
        let t = Times::new();
        t.add(5);
        t.add(30);
        t.add(1);
        assert_eq!(t.take(), (36, 30, 3));
        assert_eq!(t.take(), (0, 0, 0));
    }
}
