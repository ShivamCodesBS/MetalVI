//! `XH_GPU_DRAWN_LIST=<file>` (off unless set): the pipelines the title really
//! drew with, remembered from run to run, so that a later run has them made
//! before their first draw.
//!
//! The title creates more than thirty thousand graphics pipelines when it
//! starts and draws with a few thousand of them, so the backend leaves a
//! graphics pipeline until its first draw ([`super::pipeline::State::host`]):
//! its stages are then translated (or read from the shader cache) and its
//! Metal state compiled while the frame waits. When the view turns, the frame
//! in which new materials come into sight took seconds (the user's play of
//! 2026-12-04, 16:09: frames of 0.75 to 3.3 s, each with pipelines first
//! bound in it).
//!
//! With the list: each (pipeline, pass shape) a draw first needed is written
//! to the file, and the pipelines of the file are handed to the shader
//! workers when the title creates them ([`super::pipeline::State::prepare`]),
//! behind every job a draw or dispatch is waiting for. A pipeline is named by
//! its stages' hashes and its graphics state, which do not change from run to
//! run.
//!
//! `XH_GPU_DRAWN_PREBUILD_MAX` (default 6000): at most so many states are made
//! ahead in a run (each is memory the run would otherwise spend only on
//! reaching that place).

use std::collections::HashMap;
use std::hash::Hasher;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::pipeline::{Description, Fx, Variant};

/// What a draw or dispatch first needed of a pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entry {
    /// A render state for a pass of this shape.
    Render(Variant),
    /// The pipeline itself (a compute program left for its first dispatch).
    Compute,
}

/// Entries read from the file at start; entries noted in this run; pipelines
/// and states made ahead, the time that took, and states left out by the cap.
pub(crate) static LISTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static NOTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREBUILT_PIPELINES: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREBUILT_STATES: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREBUILT_REFUSED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREBUILD_MICROS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREBUILD_CAPPED: AtomicU64 = AtomicU64::new(0);
/// Render states no worker had made or begun when a draw first needed them
/// (with or without the list).
pub(crate) static STATES_ASKED_BY_A_DRAW: AtomicU64 = AtomicU64::new(0);

struct List {
    path: std::path::PathBuf,
    known: Mutex<HashMap<u64, Vec<Entry>>>,
    fresh: Mutex<Vec<(u64, Entry)>>,
}

/// Resolves the persistent drawn-pipelines list path:
/// - `"0" | "off" | "false"` -> disabled (`None`)
/// - unset, empty, or `"1" | "on" | "true"` -> `<XH_SHADER_METAL_CACHE>/drawn-pipelines.list`
///   (falling back to `<XH_STATE_DIR>/drawn-pipelines.list`)
/// - any other value -> used as an explicit file path.
fn resolve_list_path(raw: Option<&str>, cache_dir: Option<&std::path::Path>, state_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    match raw.map(str::trim) {
        Some("0" | "off" | "false") => None,
        None | Some("" | "1" | "on" | "true") => {
            let base = cache_dir.unwrap_or(state_dir);
            Some(base.join("drawn-pipelines.list"))
        }
        Some(explicit) => Some(std::path::PathBuf::from(explicit)),
    }
}

fn reserve(taken: &AtomicU64, cap: u64, entries: &[Entry]) -> (Vec<Entry>, usize) {
    let mut current = taken.load(Relaxed);
    loop {
        let available = cap.saturating_sub(current).min(usize::MAX as u64) as usize;
        let allowed = entries.len().min(available);
        match taken.compare_exchange_weak(current, current + allowed as u64, Relaxed, Relaxed) {
            Ok(_) => return (entries.iter().take(allowed).copied().collect(), entries.len() - allowed),
            Err(now) => current = now,
        }
    }
}

fn list() -> Option<&'static List> {
    static LIST: OnceLock<Option<List>> = OnceLock::new();
    static WRITER: std::sync::Once = std::sync::Once::new();
    let list = LIST
        .get_or_init(|| {
            if cfg!(test) {
                return None;
            }
            let raw = std::env::var("XH_GPU_DRAWN_LIST").ok();
            let cache_dir = std::env::var_os("XH_SHADER_METAL_CACHE").map(std::path::PathBuf::from);
            let path = resolve_list_path(raw.as_deref(), cache_dir.as_deref(), &xenora_host::paths::state_dir())?;
            let known = std::fs::read_to_string(&path).map(|text| parse(&text)).unwrap_or_default();
            let entries: usize = known.values().map(Vec::len).sum();
            LISTED.store(entries as u64, Relaxed);
            tracing::info!(path = %path.display(), pipelines = known.len(), entries, "XH_GPU_DRAWN_LIST: prewarming pipelines from earlier runs ahead of first draw");
            Some(List { path, known: Mutex::new(known), fresh: Mutex::new(Vec::new()) })
        })
        .as_ref()?;
    WRITER.call_once(|| {
        let _ = std::thread::Builder::new().name("xh-drawn".to_owned()).spawn(move || {
            xenora_host::services::thread::qos::helper_thread("xh-drawn");
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                flush(list);
            }
        });
    });
    Some(list)
}

/// Whether the list is kept in this run.
pub(crate) fn on() -> bool {
    list().is_some()
}

fn flush(list: &List) {
    let fresh = std::mem::take(&mut *list.fresh.lock().unwrap_or_else(|e| e.into_inner()));
    if fresh.is_empty() {
        return;
    }
    let text: String = fresh.iter().map(|(key, entry)| line(*key, entry)).collect();
    if let Some(dir) = list.path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    match std::fs::OpenOptions::new().create(true).append(true).open(&list.path) {
        Ok(mut file) => {
            if let Err(e) = file.write_all(text.as_bytes()) {
                tracing::warn!(error = %e, path = %list.path.display(), "XH_GPU_DRAWN_LIST: entries not written");
            }
        }
        Err(e) => tracing::warn!(error = %e, path = %list.path.display(), "XH_GPU_DRAWN_LIST: the file cannot be opened for appending"),
    }
}

fn line(key: u64, entry: &Entry) -> String {
    match entry {
        Entry::Compute => format!("c {key:016x}\n"),
        Entry::Render(v) => {
            let c = v.color;
            format!(
                "r {key:016x} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
                c[0],
                c[1],
                c[2],
                c[3],
                c[4],
                c[5],
                c[6],
                c[7],
                v.title_targets,
                v.depth,
                v.stencil,
                v.samples,
                u8::from(v.continuation)
            )
        }
    }
}

/// The file's lines as entries by pipeline; a line that does not read is left out.
fn parse(text: &str) -> HashMap<u64, Vec<Entry>> {
    let mut known: HashMap<u64, Vec<Entry>> = HashMap::new();
    for l in text.lines() {
        let mut words = l.split_ascii_whitespace();
        let (Some(tag), Some(key)) = (words.next(), words.next().and_then(|k| u64::from_str_radix(k, 16).ok())) else { continue };
        let entry = match tag {
            "c" => Entry::Compute,
            "r" => {
                let n: Vec<usize> = words.map_while(|w| w.parse().ok()).collect();
                if n.len() != 13 || n[8] > 8 || n[12] > 1 {
                    continue;
                }
                Entry::Render(Variant {
                    color: [n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]],
                    title_targets: n[8] as u8,
                    depth: n[9],
                    stencil: n[10],
                    samples: n[11] as u32,
                    wireframe: false,
                    continuation: n[12] == 1,
                })
            }
            _ => continue,
        };
        let entries = known.entry(key).or_default();
        if !entries.contains(&entry) {
            entries.push(entry);
        }
    }
    known
}

/// A pipeline's name in the list: its stages (kind and hash, in the
/// description's order) and its graphics state.
pub(crate) fn key<'a>(description: &Description, stages: impl Iterator<Item = (&'a str, &'a str)>) -> u64 {
    let mut h = Fx::default();
    for (stage, hash) in stages {
        h.write(stage.as_bytes());
        h.write_u8(0xff);
        h.write(hash.as_bytes());
        h.write_u8(0xfe);
    }
    if let Some(g) = &description.graphics {
        h.write(format!("{g:?}").as_bytes());
    }
    h.finish()
}

/// A draw or dispatch first needed `entry` of the pipeline `key`: it goes to
/// the file unless it is there.
pub(crate) fn note(key: u64, entry: Entry) {
    let Some(list) = list() else { return };
    if matches!(entry, Entry::Render(v) if v.wireframe) {
        return;
    }
    {
        let mut known = list.known.lock().unwrap_or_else(|e| e.into_inner());
        let entries = known.entry(key).or_default();
        if entries.contains(&entry) {
            return;
        }
        entries.push(entry);
    }
    NOTED.fetch_add(1, Relaxed);
    list.fresh.lock().unwrap_or_else(|e| e.into_inner()).push((key, entry));
}

/// What the file of the earlier runs lists for the pipeline `key`, up to the
/// remaining budget for this run's prebuild cap.
pub(crate) fn listed(key: u64) -> Vec<Entry> {
    let Some(list) = list() else { return Vec::new() };
    let entries = list.known.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned().unwrap_or_default();
    if entries.is_empty() {
        return entries;
    }
    static CAP: OnceLock<u64> = OnceLock::new();
    static TAKEN: AtomicU64 = AtomicU64::new(0);
    let cap = *CAP.get_or_init(|| std::env::var("XH_GPU_DRAWN_PREBUILD_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000));
    let (allowed, capped) = reserve(&TAKEN, cap, &entries);
    PREBUILD_CAPPED.fetch_add(capped as u64, Relaxed);
    allowed
}

/// The list's counts, for the stats (a line of its own, only with the list
/// or one of the first-draw switches on).
pub(crate) fn stats_line() {
    let lazy = super::pipeline::LAZY_MADE_MICROS.load(Relaxed);
    let handed = super::pipeline::FIRST_DRAW_HANDED.load(Relaxed);
    let boosted = super::pipeline::URGENT_BOOSTED.load(Relaxed);
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !on() && handed == 0 && boosted == 0 && !std::env::var("XH_GPU_FIRST_DRAW_STATS").is_ok_and(|v| v.trim() == "1") && !SAID.load(Relaxed) {
        return;
    }
    SAID.store(true, Relaxed);
    tracing::info!(
        frame = super::stats::C.frames.load(Relaxed),
        listed = LISTED.load(Relaxed),
        noted = NOTED.load(Relaxed),
        prebuilt_pipelines = PREBUILT_PIPELINES.load(Relaxed),
        prebuilt_states = PREBUILT_STATES.load(Relaxed),
        prebuilt_refused = PREBUILT_REFUSED.load(Relaxed),
        prebuild_ms = PREBUILD_MICROS.load(Relaxed) / 1000,
        prebuild_capped = PREBUILD_CAPPED.load(Relaxed),
        prebuild_jobs_waiting = super::pipeline::prebuild_jobs_waiting(),
        states_asked_by_a_draw = STATES_ASKED_BY_A_DRAW.load(Relaxed),
        first_draw_made_on_the_replay = super::pipeline::LAZY_MADE_AT_DRAW.load(Relaxed),
        first_draw_made_on_the_replay_ms = lazy / 1000,
        first_draw_handed_to_a_worker = handed,
        first_draw_handed_ready_in_the_frame = super::pipeline::FIRST_DRAW_HANDED_READY.load(Relaxed),
        first_draw_wait_ms = super::pipeline::FIRST_DRAW_WAIT_MICROS.load(Relaxed) / 1000,
        urgent_jobs_boosted = boosted,
        urgent_jobs_boosted_ms = super::pipeline::URGENT_BOOSTED_MICROS.load(Relaxed) / 1000,
        "Metal first draws (totals of the run so far)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variant() -> Variant {
        Variant { color: [80, 0, 70, 0, 0, 0, 0, 0], title_targets: 3, depth: 260, stencil: 260, samples: 4, wireframe: false, continuation: true }
    }

    #[test]
    fn lines_read_back_as_written() {
        let text = format!("{}{}{}garbage\nr zz 1\nr 00000000000000aa 1 2 3\n", line(0xdead_beef, &Entry::Render(variant())), line(7, &Entry::Compute), line(0xdead_beef, &Entry::Render(variant())));
        let known = parse(&text);
        assert_eq!(known.len(), 2);
        assert_eq!(known[&0xdead_beef], vec![Entry::Render(variant())]);
        assert_eq!(known[&7], vec![Entry::Compute]);
    }

    #[test]
    fn key_follows_stages_and_state() {
        let d = |graphics| Description { kind: super::super::pipeline::Kind::Mesh, stages: vec!["mesh", "pixel"], root: None, graphics };
        let g = super::super::pipeline::Graphics::default();
        let mut other = g.clone();
        other.blend[0].enable = true;
        let a = key(&d(Some(g.clone())), [("mesh", "aa"), ("pixel", "bb")].into_iter());
        assert_eq!(a, key(&d(Some(g.clone())), [("mesh", "aa"), ("pixel", "bb")].into_iter()));
        assert_ne!(a, key(&d(Some(g.clone())), [("mesh", "aa"), ("pixel", "bc")].into_iter()));
        assert_ne!(a, key(&d(Some(g.clone())), [("mesh", "aab"), ("pixel", "b")].into_iter()));
        assert_ne!(a, key(&d(Some(other)), [("mesh", "aa"), ("pixel", "bb")].into_iter()));
        assert_ne!(a, key(&d(None), [("mesh", "aa"), ("pixel", "bb")].into_iter()));
    }

    #[test]
    fn prebuild_budget_never_exceeds_cap_and_returns_partial_batch() {
        let taken = AtomicU64::new(0);
        let cap = 5;
        let batch = [Entry::Compute, Entry::Compute, Entry::Compute];
        let (first, first_capped) = reserve(&taken, cap, &batch);
        let (second, second_capped) = reserve(&taken, cap, &batch);
        let (third, third_capped) = reserve(&taken, cap, &[Entry::Compute]);

        assert_eq!(first.len(), 3);
        assert_eq!(first_capped, 0);
        assert_eq!(second.len(), 2);
        assert_eq!(second_capped, 1);
        assert!(third.is_empty());
        assert_eq!(third_capped, 1);
        assert_eq!(taken.load(Relaxed), cap);
    }

    #[test]
    fn prebuild_budget_handles_zero_and_exact_cap() {
        let taken = AtomicU64::new(0);
        let (none, capped) = reserve(&taken, 0, &[Entry::Compute]);
        assert!(none.is_empty());
        assert_eq!(capped, 1);

        let entries = [Entry::Compute, Entry::Compute];
        let (all, capped) = reserve(&taken, 2, &entries);
        assert_eq!(all, entries);
        assert_eq!(capped, 0);
        let (none, capped) = reserve(&taken, 2, &entries);
        assert!(none.is_empty());
        assert_eq!(capped, 2);
        assert_eq!(taken.load(Relaxed), 2);
    }

    #[test]
    fn resolves_drawn_list_path_defaults_and_overrides() {
        let cache = std::path::Path::new("/tmp/cache");
        let state = std::path::Path::new("/tmp/state");
        assert_eq!(resolve_list_path(None, Some(cache), state), Some(cache.join("drawn-pipelines.list")));
        assert_eq!(resolve_list_path(Some("1"), Some(cache), state), Some(cache.join("drawn-pipelines.list")));
        assert_eq!(resolve_list_path(Some("1"), None, state), Some(state.join("drawn-pipelines.list")));
        assert_eq!(resolve_list_path(Some("0"), Some(cache), state), None);
        assert_eq!(resolve_list_path(Some("off"), Some(cache), state), None);
        assert_eq!(resolve_list_path(Some("/custom/play.list"), Some(cache), state), Some(std::path::PathBuf::from("/custom/play.list")));
    }
}
