//! `XH_QOS_SPLIT=1` (off by default): the scheduler classes the host gives its threads, so
//! that the title's sixty or so threads stay off the four performance cores and those are
//! left to the thread that replays command lists.
//!
//! Measured on 2026-12-04 (`CHAT.md` entry 225, runs `pb_r0` to `pb_r5`): about 100 s
//! into the world the fanless machine holds its performance cores at 1.5 GHz instead of
//! 3.9 and the replaying thread spends 70 to 98 % of its time on efficiency cores, while
//! every title thread is of the default class (31) and ten time-critical ones are lifted
//! to the interactive class (46), level with the replay. With the split:
//! - a title thread starts in the utility class (efficiency cores preferred);
//! - the title's priorities map to classes: below normal, lowest, idle and the
//!   background mode to the background class; normal to utility; above normal, highest
//!   and time-critical to user-initiated, never to the interactive class;
//! - the thread that replays lists asks for the interactive class (`replay_thread_enter`)
//!   and keeps it whatever the title sets for that thread later;
//! - the host's helper threads (the settle thread, the shader workers) are of the utility
//!   class (`helper_thread`);
//! - the thread the title renders its sound on (told by the audio endpoint) never goes
//!   below the utility class, so the mixer's 10 ms periods are not left to the background
//!   band; with no thread told, the cap at user-initiated for raised levels is the rule.
//!
//! The class a thread sets on itself is what holds (a class can be lowered only by the
//! thread itself). A priority the title sets on another running thread is applied at
//! once when it raises the class (an override held until the next change) and by the
//! thread itself at its next wait or sleep when it lowers it (`thread::qos_catch_up`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// No class known or asked for.
pub const NONE: u8 = 0;
pub const BACKGROUND: u8 = 1;
pub const UTILITY: u8 = 2;
pub const USER_INITIATED: u8 = 3;
pub const USER_INTERACTIVE: u8 = 4;

/// Counters for the stats line (`counts`).
pub static SELF_SETS: AtomicU64 = AtomicU64::new(0);
pub static SELF_SET_FAILED: AtomicU64 = AtomicU64::new(0);
pub static OVERRIDES: AtomicU64 = AtomicU64::new(0);
pub static DEFERRED: AtomicU64 = AtomicU64::new(0);
pub static CAUGHT_UP: AtomicU64 = AtomicU64::new(0);
pub static PINNED_KEPT: AtomicU64 = AtomicU64::new(0);
pub static AUDIO_FLOORED: AtomicU64 = AtomicU64::new(0);
pub static HELPERS: AtomicU64 = AtomicU64::new(0);
pub static REPLAY_THREADS: AtomicU64 = AtomicU64::new(0);
/// Title threads by the class last set or asked for them: background, utility,
/// user-initiated, interactive.
pub static BY_CLASS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether `XH_QOS_SPLIT=1` (read once; said once at start).
pub fn split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_QOS_SPLIT").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!(
                "[xhost] XH_QOS_SPLIT=1: title threads in the utility class (below normal, lowest, idle and background mode: background; above normal to time-critical: user-initiated, never interactive); the replaying thread interactive; settle thread and shader workers utility; the title's sound thread not below utility"
            );
        }
        on
    })
}

/// The class a title thread is given for its priority (`SetThreadPriority` levels), its
/// background mode and whether it is the thread the title renders sound on.
pub fn class_for(priority: i32, background: bool, audio: bool) -> u8 {
    let class = if background {
        BACKGROUND
    } else {
        match priority {
            0 => UTILITY,
            p if p > 0 => USER_INITIATED,
            _ => BACKGROUND,
        }
    };
    if audio && class < UTILITY {
        AUDIO_FLOORED.fetch_add(1, Relaxed);
        return UTILITY;
    }
    class
}

pub fn libc_class(class: u8) -> libc::qos_class_t {
    use libc::qos_class_t::*;
    match class {
        BACKGROUND => QOS_CLASS_BACKGROUND,
        UTILITY => QOS_CLASS_UTILITY,
        USER_INITIATED => QOS_CLASS_USER_INITIATED,
        USER_INTERACTIVE => QOS_CLASS_USER_INTERACTIVE,
        _ => QOS_CLASS_DEFAULT,
    }
}

pub fn name(class: u8) -> &'static str {
    match class {
        BACKGROUND => "background",
        UTILITY => "utility",
        USER_INITIATED => "user-initiated",
        USER_INTERACTIVE => "interactive",
        _ => "default",
    }
}

thread_local! {
    /// This thread replays command lists: it keeps the interactive class.
    static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread replays command lists (`replay_thread_enter`).
pub fn pinned() -> bool {
    PINNED.try_with(|p| p.get()).unwrap_or(false)
}

pub(super) fn pin() -> bool {
    PINNED.try_with(|p| !p.replace(true)).unwrap_or(false)
}

/// Sets the calling thread's own class; the call's answer (0: done).
pub fn set_self(class: u8) -> i32 {
    // SAFETY: sets the calling thread's own class; a failure changes nothing.
    let said = unsafe { libc::pthread_set_qos_class_self_np(libc_class(class), 0) };
    SELF_SETS.fetch_add(1, Relaxed);
    if said != 0 {
        let n = SELF_SET_FAILED.fetch_add(1, Relaxed);
        if n < 8 {
            eprintln!(
                "[xhost] XH_QOS_SPLIT: a thread could not set its own class to {} (answer {said})",
                name(class)
            );
        }
    }
    if (BACKGROUND..=USER_INTERACTIVE).contains(&class) {
        BY_CLASS[usize::from(class - 1)].fetch_add(1, Relaxed);
    }
    said
}

/// The scheduler's current priority of the calling thread (31: the default class, 46 to
/// 47 the interactive one, 4 the background band); -1 if it cannot be read.
pub fn mach_priority() -> i32 {
    unsafe extern "C" {
        fn thread_info(thread: u32, flavor: u32, out: *mut i32, count: *mut u32) -> i32;
    }
    const THREAD_EXTENDED_INFO: u32 = 5;
    // Two 64-bit times, then eight 32-bit fields of which the sixth is the current
    // priority, then the name.
    let mut info = [0i32; 28];
    let mut count = info.len() as u32;
    // SAFETY: the calling thread's own port (not a new reference) and a buffer of
    // `count` words.
    let port = unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) };
    if unsafe { thread_info(port, THREAD_EXTENDED_INFO, info.as_mut_ptr(), &mut count) } != 0 {
        return -1;
    }
    info[4 + 5]
}

/// A host helper thread (the settle thread, a shader worker): of the utility class
/// under the split, nothing otherwise. Called by the thread itself as it starts.
pub fn helper_thread(what: &str) {
    if !split_on() {
        return;
    }
    let said = set_self(UTILITY);
    let n = HELPERS.fetch_add(1, Relaxed);
    if n < 12 {
        eprintln!(
            "[xhost] XH_QOS_SPLIT: helper thread {what} in the utility class (answer {said})"
        );
    }
}

/// A helper thread raises its own class to user-initiated for a job the thread that
/// replays lists is waiting for (`on`), and goes back to the utility class after it.
/// Only under the split (without it a helper has no class to go back to); not counted
/// with the title's threads.
pub fn helper_boost(on: bool) {
    if !split_on() {
        return;
    }
    // SAFETY: sets the calling thread's own class; a failure changes nothing.
    unsafe {
        libc::pthread_set_qos_class_self_np(
            libc_class(if on { USER_INITIATED } else { UTILITY }),
            0,
        )
    };
}

/// For the stats line.
pub fn counts() -> String {
    let n = |c: &AtomicU64| c.load(Relaxed);
    format!(
        "qos_self_sets={} qos_self_set_failed={} qos_overrides={} qos_deferred={} qos_caught_up={} qos_pinned_kept={} qos_audio_floored={} qos_helpers={} qos_replay_threads={} qos_by_class(bg,util,init,inter)={:?}",
        n(&SELF_SETS),
        n(&SELF_SET_FAILED),
        n(&OVERRIDES),
        n(&DEFERRED),
        n(&CAUGHT_UP),
        n(&PINNED_KEPT),
        n(&AUDIO_FLOORED),
        n(&HELPERS),
        n(&REPLAY_THREADS),
        BY_CLASS.iter().map(n).collect::<Vec<_>>()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_never_gives_the_interactive_class() {
        for p in [-15, -2, -1, 0, 1, 2, 15] {
            for bg in [false, true] {
                for audio in [false, true] {
                    let c = class_for(p, bg, audio);
                    assert!(c < USER_INTERACTIVE);
                    if audio {
                        assert!(c >= UTILITY, "a sound thread is never background");
                    }
                }
            }
        }
        assert_eq!(class_for(0, false, false), UTILITY);
        assert_eq!(class_for(-1, false, false), BACKGROUND);
        assert_eq!(class_for(-2, false, false), BACKGROUND);
        assert_eq!(class_for(-15, false, false), BACKGROUND);
        assert_eq!(class_for(1, false, false), USER_INITIATED);
        assert_eq!(class_for(2, false, false), USER_INITIATED);
        assert_eq!(class_for(15, false, false), USER_INITIATED);
        assert_eq!(class_for(15, true, false), BACKGROUND);
        assert_eq!(class_for(15, true, true), UTILITY);
    }
}
