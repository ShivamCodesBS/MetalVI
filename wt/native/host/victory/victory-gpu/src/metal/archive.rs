//! The host's own store of compiled compute pipelines: one `MTLBinaryArchive`
//! per compute shader-cache key beside the converted shaders
//! (`XH_SHADER_METAL_CACHE`, else `shader-metal` under the state
//! directory), so a run does not depend on the system's shared Metal
//! cache, which runs of two shader variants evict from each other (run
//! sy1: 377 s making pipeline states against about 2 s warm).
//!
//! Compute pipeline descriptors are given the archive and first made with
//! `FailOnBinaryArchiveMiss`: a hit takes the compiled code from it. On a
//! miss the state is made as before and its function is added to the archive
//! (up to `XH_GPU_PIPELINE_ARCHIVE_MAX_MB`, default 256 MiB). Added entries
//! are written to disk by a background thread every 30 s (to a new file, then
//! renamed over the old one), and when the process ends (`write_now`).
//! `XH_GPU_PIPELINE_ARCHIVE=0`: off (states made as before).
//!
//! Only compute pipelines are archived (Apple's `gpuarchiver` intermittently
//! rejects AIR render/mesh pipelines with `"expecting 'fragment'/'mesh' stage"`,
//! and mixed archives grew to 528 MB–2 GB); scoping the filename to
//! `pipelines-compute-*` keeps the archive compact and clean across launches.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSError, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLDevice, MTLPipelineOption};

/// Cumulative count of archive hits/misses/writes and idle release state.
pub(crate) static HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADD_FAILED: AtomicU64 = AtomicU64::new(0);
static DIRTY: AtomicU64 = AtomicU64::new(0);
/// The size of the file the archive was loaded from (0: begun empty).
static LOADED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Conservative estimate of bytes added since the last `write_now()` (~160 KiB
/// per compute PSO), preventing a fresh archive from blowing past `max_bytes()`
/// in the first 30 s before serialization and then getting discarded on restart.
static ADDED_EST_BYTES: AtomicU64 = AtomicU64::new(0);
const EST_BYTES_PER_COMPUTE_PSO: u64 = 160 * 1024;
pub(crate) static WRITES: AtomicU64 = AtomicU64::new(0);
static CONSECUTIVE_WRITE_FAILS: AtomicU64 = AtomicU64::new(0);
static WRITE_DISABLED: AtomicBool = AtomicBool::new(false);
/// Seconds since process start when the archive was last queried/modified.
static LAST_TOUCH_SECS: AtomicU64 = AtomicU64::new(0);
static START_TIME: OnceLock<std::time::Instant> = OnceLock::new();

fn elapsed_secs() -> u64 {
    START_TIME.get_or_init(std::time::Instant::now).elapsed().as_secs()
}

struct LiveArchive {
    archive: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    /// As an array, for the descriptors.
    list: Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>,
}

pub(crate) struct Archive {
    live: Mutex<Option<LiveArchive>>,
    path: std::path::PathBuf,
}
// SAFETY: Metal objects usable from any thread; changes under `live`.
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

fn on() -> bool {
    if cfg!(test) {
        return false;
    }
    match std::env::var("XH_GPU_PIPELINE_ARCHIVE").as_deref().map(str::trim) {
        Ok("0" | "off" | "false") => false,
        Ok("1" | "on" | "true") => true,
        _ => true,
    }
}

/// Soft upper bound on archive size in bytes (`XH_GPU_PIPELINE_ARCHIVE_MAX_MB`,
/// default 160 MiB; `0`: unlimited) so a compute archive can never bloat unified RAM.
fn max_bytes() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("XH_GPU_PIPELINE_ARCHIVE_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(160);
        mb.saturating_mul(1024 * 1024)
    })
}

/// Seconds after startup after which the in-memory `MTLBinaryArchive` (~160-200 MB
/// of `Malloc Large`) is released once `DIRTY == 0` (`XH_GPU_PIPELINE_ARCHIVE_UNLOAD_SECS`,
/// default 75 s; `0` disables timed unload and only unloads after 45 s idle).
fn unload_secs() -> u64 {
    static SECS: OnceLock<u64> = OnceLock::new();
    *SECS.get_or_init(|| {
        std::env::var("XH_GPU_PIPELINE_ARCHIVE_UNLOAD_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(75)
    })
}

fn path(device: &ProtocolObject<dyn MTLDevice>) -> std::path::PathBuf {
    let dir = std::env::var_os("XH_SHADER_METAL_CACHE").map(std::path::PathBuf::from).unwrap_or_else(|| xenora_host::paths::state_dir().join("shader-metal"));
    let flag = |name: &str, default: u32| std::env::var(name).ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(default);
    let backend = std::env::var("XH_SHADER_BACKEND")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "msc".to_owned());
    let opt = if backend == "air" && std::env::var("XH_AIR_OPT").map_or(true, |v| v.trim() != "0") {
        "-opt2"
    } else {
        ""
    };
    let gpu: String = device.name().to_string().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    dir.join(format!(
        "pipelines-compute-{backend}{opt}-c{}-{gpu}.metalar",
        flag("XH_SHADER_METAL_COMPAT", 1),
    ))
}

/// The archive, opened (or begun) at first use; none when off or refused.
static ARCHIVE: OnceLock<Option<Archive>> = OnceLock::new();

pub(crate) fn get(device: &ProtocolObject<dyn MTLDevice>) -> Option<&'static Archive> {
    ARCHIVE
        .get_or_init(|| {
            if !on() {
                return None;
            }
            let path = path(device);
            let _ = std::fs::create_dir_all(path.parent()?);
            let open = |from: Option<&std::path::Path>| -> Result<Retained<ProtocolObject<dyn MTLBinaryArchive>>, String> {
                let d = MTLBinaryArchiveDescriptor::new();
                if let Some(p) = from {
                    d.setUrl(Some(&*NSURL::from_file_path(p).ok_or("no file URL for the path")?));
                }
                device.newBinaryArchiveWithDescriptor_error(&d).map_err(|e| e.localizedDescription().to_string())
            };
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            let limit = max_bytes();
            // Allow +25% slack on load so an archive that landed right around
            // the soft cap is kept and used read-only instead of discarded.
            let oversized = limit != 0 && bytes > limit.saturating_add(limit / 4);
            let existing = if oversized {
                let aside = path.with_extension(format!("metalar.oversized-{}", std::process::id()));
                let _ = std::fs::rename(&path, &aside);
                tracing::warn!(
                    path = %path.display(),
                    bytes,
                    limit,
                    aside = %aside.display(),
                    "pipeline archive exceeds XH_GPU_PIPELINE_ARCHIVE_MAX_MB: moved aside and starting a fresh compute archive"
                );
                None
            } else {
                match path.exists().then(|| open(Some(&path))) {
                    Some(Ok(a)) => Some(a),
                    Some(Err(error)) => {
                        // (Kept aside, not written over: a later run, or the
                        // lead, can look at it.)
                        let aside = path.with_extension(format!("metalar.unloadable-{}", std::process::id()));
                        let _ = std::fs::rename(&path, &aside);
                        tracing::warn!(path = %path.display(), bytes, %error, aside = %aside.display(), "the pipeline archive did not load: begun anew (the old file kept aside)");
                        None
                    }
                    None => None,
                }
            };
            let loaded = existing.is_some();
            let archive = match existing {
                Some(a) => a,
                None => open(None).map_err(|error| tracing::warn!(%error, "no pipeline archive could be made: pipelines made as before")).ok()?,
            };
            LOADED_BYTES.store(if loaded { bytes } else { 0 }, Relaxed);
            LAST_TOUCH_SECS.store(elapsed_secs(), Relaxed);
            // (Metal gives no count of an archive's entries: its size, and
            // the hits and misses in the progress line, say what it holds.)
            tracing::info!(path = %path.display(), loaded, bytes, "pipeline archive (XH_GPU_PIPELINE_ARCHIVE)");
            std::thread::Builder::new()
                .name("pipeline-archive".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(15));
                        if !WRITE_DISABLED.load(Relaxed) && DIRTY.load(Relaxed) != 0 {
                            write_now();
                        }
                        // Once startup compute PSO compilation settles (either
                        // 20s idle or >= unload_secs() after launch with nothing
                        // dirty), release the in-memory MTLBinaryArchive to
                        // reclaim ~160-200 MB of Malloc Large unified RAM.
                        let now = elapsed_secs();
                        let idle = now.saturating_sub(LAST_TOUCH_SECS.load(Relaxed));
                        let max_age = unload_secs();
                        let ready = (max_age != 0 && now >= max_age) || idle >= 20;
                        if ready && DIRTY.load(Relaxed) == 0 && release_if_idle() {
                            break;
                        }
                    }
                })
                .ok()?;
            let list = NSArray::from_retained_slice(&[archive.clone()]);
            Some(Archive { live: Mutex::new(Some(LiveArchive { archive, list })), path })
        })
        .as_ref()
}

/// Drops the in-memory `MTLBinaryArchive` once startup compilation is idle and
/// flushed, freeing ~160-200 MB of Malloc unified RAM.
fn release_if_idle() -> bool {
    let Some(Some(a)) = ARCHIVE.get() else { return false };
    let mut guard = a.live.lock().unwrap_or_else(|e| e.into_inner());
    if DIRTY.load(Relaxed) != 0 {
        return false;
    }
    if guard.take().is_some() {
        tracing::info!(
            bytes = LOADED_BYTES.load(Relaxed),
            hits = HITS.load(Relaxed),
            misses = MISSES.load(Relaxed),
            "released idle in-memory MTLBinaryArchive after startup warmup"
        );
        return true;
    }
    false
}

impl Archive {
    /// The state from the archive (`make` with `FailOnBinaryArchiveMiss`),
    /// else made anew and its functions added (`add`).
    /// Once the in-memory archive has been released after warmup, compiles
    /// directly without reloading the ~160 MB archive into RAM.
    pub(crate) fn make_with<T>(
        &self,
        make: impl Fn(Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, MTLPipelineOption) -> Result<T, Retained<NSError>>,
        add: impl FnOnce(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), Retained<NSError>>,
    ) -> Result<T, Retained<NSError>> {
        let list_opt = {
            let g = self.live.lock().unwrap_or_else(|e| e.into_inner());
            g.as_ref().map(|l| l.list.clone())
        };
        let Some(list) = list_opt else {
            return make(None, MTLPipelineOption::None);
        };
        LAST_TOUCH_SECS.store(elapsed_secs(), Relaxed);
        if let Ok(made) = make(Some(&list), MTLPipelineOption::FailOnBinaryArchiveMiss) {
            HITS.fetch_add(1, Relaxed);
            return Ok(made);
        }
        MISSES.fetch_add(1, Relaxed);
        let made = make(Some(&list), MTLPipelineOption::None)?;
        let limit = max_bytes();
        let est_total = LOADED_BYTES.load(Relaxed).saturating_add(ADDED_EST_BYTES.load(Relaxed));
        if WRITE_DISABLED.load(Relaxed) || (limit != 0 && est_total >= limit) {
            return Ok(made);
        }
        let guard = self.live.lock().unwrap_or_else(|e| e.into_inner());
        let Some(live) = guard.as_ref() else {
            return Ok(made);
        };
        match add(&live.archive) {
            Ok(()) => {
                DIRTY.fetch_add(1, Relaxed);
                ADDED_EST_BYTES.fetch_add(EST_BYTES_PER_COMPUTE_PSO, Relaxed);
            }
            Err(e) => {
                if ADD_FAILED.fetch_add(1, Relaxed) < 4 {
                    tracing::warn!(error = %e.localizedDescription(), "a pipeline was not added to the pipeline archive");
                }
            }
        }
        Ok(made)
    }
}

/// Writes what was added since the last write (if anything was).
pub(crate) fn write_now() {
    let Some(Some(a)) = ARCHIVE.get() else { return };
    if WRITE_DISABLED.load(Relaxed) {
        return;
    }
    // Acquire `a.live` before checking `DIRTY` so a shutdown `write_now()`
    // synchronizes with any in-flight background serialization instead of
    // returning early while `.metalar.new-<pid>` is still being written.
    let guard = a.live.lock().unwrap_or_else(|e| e.into_inner());
    let Some(live) = guard.as_ref() else {
        return;
    };
    if DIRTY.swap(0, Relaxed) == 0 {
        return;
    }
    autoreleasepool(|_| {
        // (A file of this process's own: two processes, or a write the process
        // did not live to finish, never leave a part-written file at the
        // archive's name. Renamed over it only when complete.)
        let new = a.path.with_extension(format!("metalar.new-{}", std::process::id()));
        let Some(url) = NSURL::from_file_path(&new) else { return };
        if let Err(e) = live.archive.serializeToURL_error(&url) {
            let _ = std::fs::remove_file(&new);
            let fails = CONSECUTIVE_WRITE_FAILS.fetch_add(1, Relaxed) + 1;
            if fails >= 3 {
                WRITE_DISABLED.store(true, Relaxed);
                tracing::warn!(fails, error = %e.localizedDescription(), "pipeline archive serialization failed repeatedly: disabling archive writes for this run");
            } else {
                DIRTY.fetch_add(1, Relaxed);
                tracing::warn!(fails, error = %e.localizedDescription(), "the pipeline archive was not written");
            }
            return;
        }
        CONSECUTIVE_WRITE_FAILS.store(0, Relaxed);
        let written = std::fs::metadata(&new).map_or(0, |m| m.len());
        let there = std::fs::metadata(&a.path).map_or(0, |m| m.len());
        // Never a smaller archive than the one this process loaded (an archive
        // only grows; run tm2 loaded 162 MB and, after four failed command
        // buffers, wrote 1 MB over it), nor over a larger one another process
        // wrote since.
        let loaded = LOADED_BYTES.load(Relaxed);
        if written == 0 || written < loaded || (there > written && there != loaded) {
            let _ = std::fs::remove_file(&new);
            tracing::warn!(written, there, loaded, "the pipeline archive was not replaced: what was written is smaller than what was loaded or than the file there");
            return;
        }
        match std::fs::rename(&new, &a.path) {
            Ok(()) => {
                LOADED_BYTES.store(written, Relaxed);
                ADDED_EST_BYTES.store(0, Relaxed);
                WRITES.fetch_add(1, Relaxed);
                if WRITES.load(Relaxed) <= 3 {
                    tracing::info!(bytes = written, "pipeline archive written");
                }
            }
            Err(e) => tracing::warn!(error = %e, "the pipeline archive was not renamed into place"),
        }
    });
}

/// Removes Metal's internal `archiveUsage.db` LMDB file when it exceeds 768 KiB.
///
/// Metal creates `archiveUsage.db` with a fixed 1 MiB LMDB map that it never
/// trims; once full, Metal logs `MDB_MAP_FULL` on every subsequent shader cache
/// write across future runs. Pruning it before `MTLCreateSystemDefaultDevice()`
/// prevents permanent shader-cache degradation.
pub(crate) fn prune_usage_db() {
    const LIMIT: u64 = 768 * 1024;
    fn scan(dir: &std::path::Path, depth: u8) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if entry.file_name() == "archiveUsage.db" {
                let bytes = entry.metadata().map_or(0, |m| m.len());
                if bytes > LIMIT {
                    if std::fs::remove_file(&path).is_ok() {
                        let _ = std::fs::remove_file(path.with_file_name("archiveUsage.db-lock"));
                        tracing::info!(path = %path.display(), bytes, "removed oversized Metal archiveUsage.db (>768 KiB) to prevent MDB_MAP_FULL");
                    }
                }
            } else if depth > 0 && entry.file_type().is_ok_and(|t| t.is_dir()) {
                scan(&path, depth - 1);
            }
        }
    }
    let mut buf = vec![0u8; 1024];
    // SAFETY: `confstr` writes at most `buf.len()` NUL-terminated bytes into `buf`.
    let n = unsafe { libc::confstr(libc::_CS_DARWIN_USER_CACHE_DIR, buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) };
    if n > 1 && n <= buf.len() {
        if let Ok(s) = std::str::from_utf8(&buf[..n - 1]) {
            let metal_cache = std::path::PathBuf::from(s).join("com.apple.metal");
            if metal_cache.is_dir() {
                scan(&metal_cache, 4);
            }
        }
    }
    let shader_cache = std::env::var_os("XH_SHADER_METAL_CACHE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| xenora_host::paths::state_dir().join("shader-metal"));
    if shader_cache.is_dir() {
        scan(&shader_cache, 2);
    }
}
