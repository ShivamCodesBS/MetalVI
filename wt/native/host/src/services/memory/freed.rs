//! `XH_MEM_DROP_FREE_PAGES=1` (off by default): give back the pages of the
//! title's streaming pool that are on the title's own free list.
//!
//! The title allocates its streaming pool once (64 KiB physical pages) and never
//! frees a page of it to the system (`analysis/decoded/texture-memory.md`,
//! `strPool__init` 0x141e6c110). The whole pool is mapped for good at one range,
//! P, which the title hands to the GPU as its page pool (`RegisterPagePoolX`) and
//! which no title code reads; a page in USE is shown a second time, in the
//! title's CPU window, its GPU window or both (page operations: one
//! `XMemMapPhysicalPagesScatter` and one `CopyPageMappingsBatchX` a batch). A
//! page it releases loses those views and goes on the tail of its free list
//! with its bytes as they were: on the console that costs nothing, here every
//! such page stays resident or compressed (run um_dry1: 890 MB of the pool were
//! shown at one address only, 310 MB resident and 574 MB compressed).
//!
//! So: a pool page whose ONLY title view lies in a registered page pool is free
//! by the title's own rule, and what it holds is nobody's. A thread of its own
//! (`XH_MEM_DROP_FREE_SECS`, default 5) gives such pages fresh memory
//! (`vm::drop_free_pages`): the page reads zero until its next owner is read in
//! from the file. A page is given back at the second pass in a row that finds it
//! so, and never while a range the GPU backend names lies over its view.
//!
//! What it gives up: the title's next owner of a page finds zeros where the
//! console leaves the last owner's bytes (the title fills every page it commits:
//! a read from the file, or the loader); a storage write into a page that is on
//! the free list would be lost if it raced the exchange (the title reads only
//! into pages it has committed, which are shown twice).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::{owners, vm};

/// The page pools the title registered with the GPU: (address, bytes).
static POOLS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

static PASSES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static DROPPED_RESIDENT: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<vm::FreePass> = Mutex::new(vm::FreePass {
    single: 0,
    untouched: 0,
    first_seen: 0,
    refused: 0,
    dropped: 0,
    dropped_resident: 0,
    again: 0,
});
static LAST_MS: AtomicU64 = AtomicU64::new(0);

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test) && std::env::var("XH_MEM_DROP_FREE_PAGES").is_ok_and(|v| v.trim() == "1")
    })
}

/// The title registered `[address, address + bytes)` as a page pool of the GPU's
/// (`RegisterPagePoolX`): the range that shows every page of its pool for good.
pub fn page_pool(address: usize, bytes: usize) {
    if address == 0 || bytes == 0 {
        return;
    }
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if !pools.contains(&(address, bytes)) {
        pools.push((address, bytes));
    }
    drop(pools);
    start();
    super::filed::start();
}

/// The page pools registered so far (address, bytes).
pub fn pools() -> Vec<(usize, usize)> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// One pass.
pub fn pass() -> vm::FreePass {
    let pools = POOLS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if pools.is_empty() {
        return vm::FreePass::default();
    }
    // What the GPU backend names (textures, buffers, no-copy buffers; the dry
    // run's markers left out): no page under any of it is given back.
    let named: Vec<(usize, usize)> = owners::GPU_OWNERS.get().map_or(Vec::new(), |ranges| {
        ranges()
            .into_iter()
            .filter(|r| r.0 < 8 || r.0 >= 13)
            .map(|(_, s, e)| (s, e))
            .collect()
    });
    let began = std::time::Instant::now();
    let r = vm::drop_free_pages(&pools, &named);
    LAST_MS.store(began.elapsed().as_millis() as u64, Relaxed);
    PASSES.fetch_add(1, Relaxed);
    DROPPED.fetch_add(r.dropped as u64, Relaxed);
    DROPPED_RESIDENT.fetch_add(r.dropped_resident as u64, Relaxed);
    AGAIN.fetch_add(r.again as u64, Relaxed);
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = r;
    r
}

fn start() {
    if !on() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let secs = std::env::var("XH_MEM_DROP_FREE_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(5);
        let _ = std::thread::Builder::new()
            .name("xhost-freed".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(secs));
                    pass();
                }
            });
    });
}

/// For the census line.
pub fn summary() -> String {
    let pools = POOLS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let pool_mb: usize = pools.iter().map(|p| p.1 >> 20).sum();
    if !on() {
        return format!(
            "free pool pages: off ({} page pools registered, {pool_mb} MB)",
            pools.len()
        );
    }
    let last = *LAST.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |pages: u64| (pages * 64) >> 10;
    format!(
        "free pool pages: {} MB given back in all ({} MB of it resident then; {} MB given back a second time or more), {} passes over {} page pools of {pool_mb} MB; last pass: {} pages shown in a page pool only, {} never touched, {} first seen so, {} under a range the backend names, {} given back ({} resident), {} ms",
        mb(DROPPED.load(Relaxed)),
        mb(DROPPED_RESIDENT.load(Relaxed)),
        mb(AGAIN.load(Relaxed)),
        PASSES.load(Relaxed),
        pools.len(),
        last.single,
        last.untouched,
        last.first_seen,
        last.refused,
        last.dropped,
        last.dropped_resident,
        LAST_MS.load(Relaxed)
    )
}
