//! Which of the title's programs were in a command buffer the GPU did not
//! finish.
//!
//! A translated program can fail to end on the host (a loop whose exit the
//! console's data would have given it): the command buffer it is in never
//! completes, the ones behind it wait, and the title's own watchdog ends
//! the process. The GPU does not say which program it is in, so it is
//! found in two steps, kept in two files in the state directory:
//!
//! * `gpu-suspects.txt`: the vertex, mesh and compute programs of a command
//!   buffer that did not finish. A suspect is run **alone** from then on
//!   (and in later runs): a command buffer of its own, waited for.
//! * `gpu-skip.txt`: a suspect whose own command buffer did not finish. Its
//!   draws and dispatches are skipped and counted from then on (and in
//!   later runs). A suspect that finishes alone is no suspect any more.
//!
//! `XH_GPU_SKIP_SHADERS=<hash>,...` adds to the skipped ones by hand;
//! `XH_GPU_ISOLATE=1` runs every dispatch alone (slow: for finding out
//! which programs take long).

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

struct Lists {
    suspects: HashSet<String>,
    skipped: HashSet<String>,
}

fn file(name: &str) -> std::path::PathBuf {
    xenora_host::paths::state_dir().join(name)
}

fn lists() -> &'static Mutex<Lists> {
    static LISTS: OnceLock<Mutex<Lists>> = OnceLock::new();
    LISTS.get_or_init(|| {
        let read = |name: &str| -> HashSet<String> {
            // (This crate's own tests have no state directory.)
            if cfg!(test) {
                return HashSet::new();
            }
            std::fs::read_to_string(file(name)).unwrap_or_default().split_whitespace().map(str::to_owned).collect()
        };
        let mut skipped = read("gpu-skip.txt");
        skipped.extend(std::env::var("XH_GPU_SKIP_SHADERS").unwrap_or_default().split(',').filter(|h| !h.is_empty()).map(str::to_owned));
        let suspects = read("gpu-suspects.txt");
        if !skipped.is_empty() || !suspects.is_empty() {
            tracing::warn!(?skipped, suspects = suspects.len(), "programs once in a command buffer the GPU did not finish: the skipped ones are not run, the suspects run alone");
        }
        Mutex::new(Lists { suspects, skipped })
    })
}

fn write(name: &str, hashes: &HashSet<String>) {
    if !cfg!(test) {
        let mut sorted: Vec<&str> = hashes.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        let _ = std::fs::write(file(name), sorted.join("\n"));
    }
}

/// Whether any program is skipped or a suspect (mostly none is: the
/// lists are not looked through for every call then).
static ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn any(lists: &Lists) {
    ANY.store(
        !lists.skipped.is_empty() || !lists.suspects.is_empty(),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Whether the program is not run any more.
pub(crate) fn skipped(hash: &str) -> bool {
    if !ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    lists()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .skipped
        .contains(hash)
}

/// Whether the program runs in a command buffer of its own.
pub(crate) fn alone(hash: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var("XH_GPU_ISOLATE").is_ok_and(|v| v == "1")) {
        return true;
    }
    if !ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let lists = lists().lock().unwrap_or_else(|e| e.into_inner());
    any(&lists);
    lists.suspects.contains(hash)
}

/// A command buffer holding these programs did not finish; `alone`: it
/// held that one program only.
pub(crate) fn unfinished(programs: &[String], alone: Option<&str>) {
    let mut lists = lists().lock().unwrap_or_else(|e| e.into_inner());
    match alone {
        Some(hash) => {
            lists.skipped.insert(hash.to_owned());
            lists.suspects.remove(hash);
            tracing::error!(
                hash,
                "the GPU did not finish this program run alone: it is skipped from now on (gpu-skip.txt)"
            );
            write("gpu-skip.txt", &lists.skipped);
        }
        None => {
            lists.suspects.extend(programs.iter().cloned());
            tracing::error!(
                programs = programs.len(),
                ?programs,
                "the GPU did not finish a command buffer with these programs: each runs alone from now on (gpu-suspects.txt)"
            );
        }
    }
    write("gpu-suspects.txt", &lists.suspects);
    ANY.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Programs whose next call is logged whole (`exec::trace_call`): those of
/// the encoder the GPU was in when the run's first command buffer failed.
static TRACE: Mutex<Option<std::collections::HashMap<String, u32>>> = Mutex::new(None);
static TRACING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn trace_next(programs: &[String]) {
    let mut trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    if trace.is_none() {
        *trace = Some(programs.iter().take(48).map(|p| (p.clone(), 1)).collect());
        TRACING.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether this call of the program is to be logged.
pub(crate) fn trace(hash: &str) -> bool {
    if !TRACING.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let mut trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    match trace.as_mut().and_then(|t| t.get_mut(hash)) {
        Some(left) if *left > 0 => {
            *left -= 1;
            true
        }
        _ => false,
    }
}

/// A suspect's own command buffer finished.
pub(crate) fn finished_alone(hash: &str) {
    let mut lists = lists().lock().unwrap_or_else(|e| e.into_inner());
    if lists.suspects.remove(hash) {
        write("gpu-suspects.txt", &lists.suspects);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_suspect_that_does_not_finish_alone_is_skipped() {
        assert!(!alone("aa11") && !skipped("aa11"));
        unfinished(&["aa11".to_owned(), "bb22".to_owned()], None);
        assert!(alone("aa11") && alone("bb22") && !skipped("aa11"));
        finished_alone("bb22");
        unfinished(&[], Some("aa11"));
        assert!(skipped("aa11") && !alone("aa11") && !alone("bb22") && !skipped("bb22"));
    }
}
