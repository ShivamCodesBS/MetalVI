//! `XH_WATCH_STORES=1` (an audit): the title's three asset stores (pools
//! of pointers to streamed resources: drawables, fragments, dictionaries;
//! title+0xa92e700, +0xa92e7d0, +0xa92e8a0, looked up by fn 0x3b530) are
//! walked after every submission the GPU has run, and a resource whose head
//! changes while its slot still points at it is reported with the programs
//! of that submission. The title faults on such resources some tens of
//! seconds into the world (runs f2, f5, f8), only with GPU compute on.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const POOLS: [usize; 3] = [0x14A92E700, 0x14A92E7D0, 0x14A92E8A0];
const IMAGE: std::ops::Range<u64> = 0x1_4000_0000..0x1_5000_0000;
const HEAD: usize = 9;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_WATCH_STORES").is_ok_and(|v| v == "1"))
}

struct Seen {
    at: u64,
    head: [u64; HEAD],
    /// Times reported, and the frame of the latest.
    reported: u8,
    frame: u32,
}

/// Whether what changed between two heads is small counts added to the
/// halves of words (the damage of runs oc1, nd1, y5: every 32-bit word of
/// part of a resource one or two larger): the words changed, and the
/// largest step.
fn counted(was: &[u64; HEAD], now: &[u64; HEAD]) -> Option<(u32, u32)> {
    let (mut words, mut most) = (0u32, 0u32);
    for k in 0..HEAD {
        if was[k] == now[k] {
            continue;
        }
        let low = (now[k] as u32).wrapping_sub(was[k] as u32);
        let high = ((now[k] >> 32) as u32).wrapping_sub((was[k] >> 32) as u32);
        if low > 8 || high > 8 {
            return None;
        }
        words += 1;
        most = most.max(low).max(high);
    }
    (words >= 2).then_some((words, most))
}

/// The 64 KiB of title memory around `at`, as a file beside the run's
/// pictures (`XH_GPU_SCREENSHOT`): how far the damage reaches.
fn keep_block(n: u64, at: usize) -> String {
    let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") else {
        return String::new();
    };
    let block = at & !0xFFFF;
    let mut bytes = Vec::with_capacity(0x10000);
    for page in (block..block + 0x10000).step_by(0x1000) {
        if readable(page, 0x1000) {
            // SAFETY: checked readable; title memory may change under the
            // read (the bytes are only written out).
            bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts(page as *const u8, 0x1000)
            });
        } else {
            bytes.extend_from_slice(&[0xEE; 0x1000]);
        }
    }
    let path = std::path::PathBuf::from(dir).join(format!("watch-{n:02}-{block:x}.bin"));
    match std::fs::write(&path, &bytes) {
        Ok(()) => format!(
            "[xhost] WATCH   the block from {block:#x} written to {}\n",
            path.display()
        ),
        Err(e) => format!("[xhost] WATCH   the block from {block:#x} not written: {e}\n"),
    }
}

static SEEN: Mutex<Option<HashMap<(u8, u32), Seen>>> = Mutex::new(None);
static EVENTS: AtomicU64 = AtomicU64::new(0);
/// Resources by store and head at first sight: a vtable, zero, something else.
static FIRST: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
static ODD: AtomicU64 = AtomicU64::new(0);

fn readable(at: usize, len: usize) -> bool {
    xenora_host::services::memory::vm::readable(at, len)
}

/// SAFETY: `at` was checked readable just before; title memory may still
/// change under the read (the values are only compared and printed).
unsafe fn qword(at: usize) -> u64 {
    unsafe { (at as *const u64).read_volatile() }
}

fn head(at: usize) -> Option<[u64; HEAD]> {
    if at < 0x10000 || at % 8 != 0 || !readable(at, HEAD * 8) {
        return None;
    }
    // SAFETY: checked readable.
    Some(std::array::from_fn(|i| unsafe { qword(at + i * 8) }))
}

/// After a submission has run (`phase` says so), and before the next
/// one's first command buffer is made (what changed then changed while the
/// GPU had nothing of ours): `programs` are the shaders of its calls.
pub(crate) fn check(frame: u32, submission: u64, phase: &str, programs: &dyn Fn() -> Vec<String>) {
    if !on() || !super::stats::world() {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    let (mut live, mut tracked) = (0u32, 0u32);
    for (p, &pool) in POOLS.iter().enumerate() {
        // SAFETY: the stores are objects in the title's image data.
        let (storage, stride, capacity, bitmap) = unsafe {
            (
                qword(pool + 0x38) as usize,
                *((pool + 0x40) as *const u32) as usize,
                *((pool + 0x44) as *const u32) as usize,
                qword(pool + 0x60) as usize,
            )
        };
        static SAID: [std::sync::atomic::AtomicBool; 3] =
            [const { std::sync::atomic::AtomicBool::new(false) }; 3];
        if !SAID[p].swap(true, Relaxed) {
            // SAFETY: as above.
            let words: Vec<String> = (0..26)
                .map(|i| format!("{:#x}", unsafe { qword(pool + i * 8) }))
                .collect();
            tracing::warn!(
                pool = format_args!("{pool:#x}"),
                storage = format_args!("{storage:#x}"),
                stride,
                capacity,
                bitmap = format_args!("{bitmap:#x}"),
                ?words,
                "XH_WATCH_STORES: a store"
            );
        }
        if storage == 0 || bitmap == 0 || stride < 8 || capacity == 0 || capacity > 1 << 22 {
            continue;
        }
        if !readable(bitmap, capacity.div_ceil(8)) || !readable(storage, capacity * stride) {
            continue;
        }
        for i in 0..capacity {
            // SAFETY: both ranges were checked readable.
            let (bits, at) = unsafe {
                (
                    *((bitmap + i / 8) as *const u8),
                    qword(storage + i * stride),
                )
            };
            let key = (p as u8, i as u32);
            if bits & (1 << (i % 8)) == 0 || at == 0 {
                seen.remove(&key);
                continue;
            }
            live += 1;
            let Some(now) = head(at as usize) else {
                seen.remove(&key);
                continue;
            };
            match seen.get_mut(&key) {
                Some(was) if was.at == at => {
                    tracked += 1;
                    if was.reported >= 4 || now == was.head {
                        continue;
                    }
                    let vtable_lost = IMAGE.contains(&was.head[0]) && !IMAGE.contains(&now[0]);
                    let changed = (0..HEAD).filter(|&k| now[k] != was.head[k]).count();
                    let counts = counted(&was.head, &now);
                    if !(vtable_lost || changed >= 5 || counts.is_some()) {
                        was.head = now;
                        continue;
                    }
                    let (again, since) = (was.reported, frame.saturating_sub(was.frame));
                    was.reported += 1;
                    was.frame = frame;
                    let before = std::mem::replace(&mut was.head, now);
                    let was = Seen {
                        at,
                        head: before,
                        reported: 0,
                        frame: 0,
                    };
                    let n = EVENTS.fetch_add(1, Relaxed);
                    if n >= 48 {
                        continue;
                    }
                    let hex = |h: &[u64; HEAD]| {
                        h.iter()
                            .map(|w| format!("{w:016x}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    };
                    let (mut pages, former) =
                        xenora_host::services::memory::vm::page_report(at as usize);
                    for f in &former {
                        pages.push_str(&format!("[xhost]   the same bytes are also at {f:#x}\n"));
                    }
                    let mut all = vec![at];
                    all.extend(former.iter().map(|&f| f as u64));
                    let writable = super::buffers::writable_report(&all)
                        + &(if n < 6 {
                            super::buffers::writable_covering(&all, frame, 2)
                        } else {
                            String::new()
                        })
                        + &super::buffers::kept_covering(&all)
                        + &super::heaps::pieces_covering(&all)
                        + &keep_block(n, at as usize);
                    let ran = if n < 16 {
                        programs().join(",")
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "[xhost] WATCH: store {p} slot {i:#x}: the resource at {at:#x} changed under its slot ({phase}; frame {frame}, submission {submission}, at {} ms; vtable lost: {vtable_lost}, {changed} of {HEAD} words, small counts added: {counts:?}, reported {again} times before, {since} frames since)\n[xhost] WATCH   was {}\n[xhost] WATCH   now {}\n{pages}{writable}[xhost] WATCH   programs of the submission: {ran}",
                        xenora_host::services::memory::vm::now_ms(),
                        hex(&was.head),
                        hex(&now),
                    );
                }
                _ => {
                    // First sight: what kind of head it has (a resource
                    // that is wrong from the start was loaded wrong).
                    let class = if IMAGE.contains(&now[0]) {
                        0
                    } else if now[0] == 0 {
                        1
                    } else {
                        2
                    };
                    FIRST[p][class].fetch_add(1, Relaxed);
                    if class != 0 && ODD.fetch_add(1, Relaxed) < 16 {
                        let (pages, _) =
                            xenora_host::services::memory::vm::page_report(at as usize);
                        eprintln!(
                            "[xhost] WATCH: store {p} slot {i:#x}: a resource at {at:#x} without a vtable at first sight (frame {frame}, at {} ms)\n[xhost] WATCH   head {}\n{pages}",
                            xenora_host::services::memory::vm::now_ms(),
                            now.iter()
                                .map(|w| format!("{w:016x}"))
                                .collect::<Vec<_>>()
                                .join(" "),
                        );
                    }
                    seen.insert(
                        key,
                        Seen {
                            at,
                            head: now,
                            reported: 0,
                            frame,
                        },
                    );
                }
            }
        }
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) % 500 == 0 {
        let first: Vec<[u64; 3]> = FIRST
            .iter()
            .map(|f| std::array::from_fn(|k| f[k].load(Relaxed)))
            .collect();
        tracing::warn!(
            frame,
            live,
            tracked,
            events = EVENTS.load(Relaxed),
            ?first,
            "XH_WATCH_STORES: resources watched (first sights by store: with a vtable, zero, other)"
        );
    }
}
