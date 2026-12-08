//! A sampling profiler for the whole process, without a debugger.
//!
//! `XH_SAMPLE=<hz>[,<from>[,<seconds>]]`: from `from` seconds after start (default 0),
//! for `seconds` (default 20), every thread is interrupted `hz` times a second
//! (`dbg::capture_round`: SIGUSR2, the thread notes where it is) and each sample is put in
//! one of these classes:
//!
//! * guest: the thread runs title code (the function is named by its start address);
//! * host: it runs our code or a system library on the title's behalf (named by the host
//!   symbol and by the guest function that called in, found on its stack);
//! * signal: it is in a signal's delivery or in our fault handler (an emulated
//!   instruction, a guest exception): the cost of traps;
//! * blocked: it waits in the kernel (a lock, a wait, a sleep, a file read, an idle
//!   worker).
//!
//! At the end of the window the profile is printed: per thread how its samples divide
//! (the title's main thread first), how many threads ran at once, what ran while the main
//! thread waited at each of its places, running time by part of the runtime, and tables
//! of where running and blocked samples were, most first, with the number of traps taken
//! during the window by address.
//!
//! A fourth field, `<hex address>=<hex value>`, makes `from` count from the moment the
//! dword at the address takes the value (after having held another): a state variable of
//! the title reaching the state to profile.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::dbg::{self, Slot};
use crate::{crash, module};

/// Kernel entry points a thread sits in while it waits for something (a file read counts:
/// the title's data comes off a disk, and a sample cannot tell the copy from the wait).
const BLOCKING: [&str; 25] = [
    "pread",
    "read",
    "__pread_nocancel",
    "__read_nocancel",
    "semaphore_timedwait_trap",
    "semaphore_wait_signal_trap",
    "__semwait_signal_nocancel",
    "__psynch_cvwait_nocancel",
    "__sigsuspend",
    "__psynch_cvwait",
    "__psynch_mutexwait",
    "__psynch_rw_rdlock",
    "__psynch_rw_wrlock",
    "__semwait_signal",
    "__ulock_wait",
    "__ulock_wait2",
    "kevent",
    "kevent_id",
    "kevent64",
    "mach_msg2_trap",
    "mach_msg_trap",
    "__workq_kernreturn",
    "__select",
    "poll",
    "semaphore_wait_trap",
];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Class {
    Guest,
    Host,
    Signal,
    Blocked,
}

/// The readable path of a Rust symbol (legacy or v0 mangling), or the name as it is.
/// Crude on purpose: the identifiers in the order they appear, generic arguments and all.
pub fn short_symbol(name: &str) -> String {
    let name = name.split('+').next().unwrap_or(name);
    if !(name.starts_with("_R")
        || name.starts_with("__R")
        || name.starts_with("_ZN")
        || name.starts_with("__ZN"))
    {
        return name.to_string();
    }
    let b = name.as_bytes();
    let mut parts: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        // A crate disambiguator (`Cs<base62>_`) holds digits that are not lengths.
        if b[i] == b'C' && b.get(i + 1) == Some(&b's') {
            while i < b.len() && b[i] != b'_' {
                i += 1;
            }
            i += 1;
            continue;
        }
        if b[i].is_ascii_digit() {
            let start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let len: usize = name[start..i].parse().unwrap_or(0);
            let from = if b.get(i) == Some(&b'_') { i + 1 } else { i };
            if len > 0
                && from + len <= b.len()
                && (b[from].is_ascii_alphabetic() || b[from] == b'_')
                && name.is_char_boundary(from + len)
            {
                let ident = &name[from..from + len];
                if ident
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'$' || c == b'.')
                {
                    // Legacy hashes (`17h0123456789abcdef`) are not part of the path.
                    if !(len == 17 && ident.starts_with('h')) {
                        parts.push(ident);
                    }
                    i = from + len;
                    continue;
                }
            }
            continue;
        }
        i += 1;
    }
    if parts.is_empty() {
        name.to_string()
    } else {
        parts.join("::")
    }
}

/// A guest address as `module+0x<function start>`.
fn guest_function(pc: usize) -> Option<String> {
    let m = module::find_by_addr(pc)?;
    let rva = pc - m.base;
    let start = m.function_start(rva as u32).map_or(rva, |f| f as usize);
    let name = if m.is_dll { m.name.as_str() } else { "game" };
    Some(format!("{name}+{start:#x}"))
}

/// The part of the runtime a running host sample is charged to, from its name in the
/// tables: the console layer's module, the format decoder, the GPU layer, one of our
/// services, or `system` for a library frame with none of ours above it.
pub fn host_part(what: &str) -> String {
    let after = |prefix: &str| {
        what.find(prefix).map(|i| {
            let rest = &what[i + prefix.len()..];
            rest[..rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len())]
                .to_string()
        })
    };
    if let Some(m) = after("victory_hle::modules::") {
        return format!("console layer: {m}");
    }
    if let Some(m) = after("victory_formats::") {
        return format!("formats: {m}");
    }
    if what.contains("victory_gpu") {
        return "gpu layer".to_string();
    }
    if let Some(m) = after("xenora_host::services::") {
        return format!("services: {m}");
    }
    if let Some(m) = after("xenora_host::") {
        return format!("runtime: {m}");
    }
    "system".to_string()
}

thread_local! {
    /// Host symbols by address: looking one up is slow, and a profile asks for the same
    /// few thousand addresses again and again.
    static SYMBOLS: std::cell::RefCell<HashMap<usize, String>> = std::cell::RefCell::new(HashMap::new());
}

fn symbol(pc: usize) -> String {
    SYMBOLS.with(|c| {
        c.borrow_mut()
            .entry(pc)
            .or_insert_with(|| dbg::host_symbol_of(pc))
            .clone()
    })
}

/// Where a sample was: its class and the name it is counted under.
fn classify(s: &Slot) -> (Class, String) {
    if let Some(f) = guest_function(s.rip) {
        return (Class::Guest, f);
    }
    let leaf = symbol(s.rip);
    let leaf_name = leaf
        .split('+')
        .next()
        .unwrap_or("")
        .trim_start_matches('_')
        .to_string();
    // The guest function that called into host code: the first return address on the stack.
    let caller = (s.tid != 0)
        .then(|| {
            s.stack[..s.stack_n]
                .iter()
                .find(|&&v| v > 0x1_0000_0000 && crash::is_guest_return_address(v))
                .and_then(|&v| guest_function(v))
        })
        .flatten()
        .unwrap_or_else(|| "(no guest caller)".to_string());
    let frames: Vec<String> = s.host[..s.host_n.min(10)]
        .iter()
        .map(|&pc| symbol(pc))
        .collect();
    if leaf_name == "sigtramp"
        || frames
            .iter()
            .any(|f| f.contains("on_fault") || f.contains("_sigtramp"))
    {
        return (Class::Signal, format!("signal <- {caller}"));
    }
    if BLOCKING
        .iter()
        .any(|b| b.trim_start_matches('_') == leaf_name)
    {
        // Name the host function that waits (the first of ours on the stack).
        let ours = frames
            .iter()
            .map(|f| short_symbol(f))
            .find(|f| f.contains("xenora_host") || f.contains("victory_"));
        return (
            Class::Blocked,
            format!("{} <- {caller}", ours.unwrap_or(leaf_name)),
        );
    }
    // Running host code: the leaf, and the first frame of ours if the leaf is a library's.
    let short = short_symbol(&leaf);
    let ours = frames
        .iter()
        .map(|f| short_symbol(f))
        .find(|f| f.contains("xenora_host") || f.contains("victory_"));
    let what = match ours {
        Some(o) if !short.contains("xenora_host") && !short.contains("victory_") => {
            format!("{short} in {o}")
        }
        _ => short,
    };
    (Class::Host, format!("{what} <- {caller}"))
}

/// The guest thread id of the title's main thread (the first one made).
const MAIN_THREAD: u32 = 0x2000;

#[derive(Default)]
struct Profile {
    rounds: u64,
    /// Per thread (guest thread id, or the host thread's name): samples by class.
    threads: HashMap<String, [u64; 4]>,
    /// Per thread: where its running samples were.
    thread_top: HashMap<String, HashMap<String, u64>>,
    running: HashMap<String, u64>,
    blocked: HashMap<String, u64>,
    /// Guest samples by exact address (a sample taken in a trap's delivery shows at the
    /// trapping instruction or the one after it).
    guest_at: HashMap<usize, u64>,
    /// Rounds by the number of threads found running in them (the last entry: that many
    /// or more).
    at_once: [u64; 17],
    /// By what the title's main thread was doing (its blocked place, or "running"):
    /// rounds, threads running in them, and where those ran.
    while_main: HashMap<String, (u64, u64, HashMap<String, u64>)>,
    /// The round being added: the main thread's state and the running places.
    round_main: Option<String>,
    round_running: Vec<String>,
}

impl Profile {
    fn add(&mut self, s: &Slot) {
        let thread = if s.tid != 0 {
            format!("{:x}", s.tid)
        } else {
            let name = std::ffi::CStr::from_bytes_until_nul(&s.name)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            format!("host:{name}")
        };
        let (class, what) = classify(s);
        self.threads.entry(thread.clone()).or_default()[class as usize] += 1;
        let key = format!("{:<7} {what}", format!("{class:?}").to_lowercase());
        *self
            .thread_top
            .entry(thread)
            .or_default()
            .entry(key.clone())
            .or_default() += 1;
        if s.tid == MAIN_THREAD {
            self.round_main = Some(if class == Class::Blocked {
                format!("blocked in {what}")
            } else {
                "running".to_string()
            });
        }
        if class == Class::Blocked {
            *self.blocked.entry(what).or_default() += 1;
        } else {
            self.round_running.push(key.clone());
            *self.running.entry(key).or_default() += 1;
        }
        if class == Class::Guest {
            *self.guest_at.entry(s.rip).or_default() += 1;
        }
    }

    /// All threads of a round have been added.
    fn end_round(&mut self) {
        self.rounds += 1;
        let n = self.round_running.len();
        self.at_once[n.min(self.at_once.len() - 1)] += 1;
        let places = std::mem::take(&mut self.round_running);
        if let Some(main) = self.round_main.take() {
            let e = self.while_main.entry(main).or_default();
            e.0 += 1;
            e.1 += n as u64;
            for p in places {
                *e.2.entry(p).or_default() += 1;
            }
        }
    }

    fn report(
        &self,
        seconds: f64,
        traps_before: [u64; 4],
        sites_before: &HashMap<u64, u64>,
    ) -> String {
        let mut out = String::new();
        let rounds = self.rounds.max(1);
        let _ = writeln!(
            out,
            "\n[xhost] ===== profile: {} rounds over {seconds:.1} s =====",
            self.rounds
        );
        let totals = dbg::signal_totals();
        let _ = writeln!(
            out,
            "[xhost] traps in the window: {} SIGILL ({:.0}/s), {} SIGSEGV/SIGBUS, {} SIGTRAP",
            totals[0] - traps_before[0],
            (totals[0] - traps_before[0]) as f64 / seconds,
            totals[1] - traps_before[1],
            totals[2] - traps_before[2]
        );
        let mut sites: Vec<(u64, u64)> = dbg::trap_sites(4096)
            .into_iter()
            .map(|(at, n)| (at, n - sites_before.get(&at).copied().unwrap_or(0)))
            .filter(|s| s.1 != 0)
            .collect();
        sites.sort_by_key(|s| std::cmp::Reverse(s.1));
        for (at, n) in sites.iter().take(12) {
            let _ = writeln!(
                out,
                "[xhost]   trap site {}: {n} ({:.0}/s)",
                module::describe(*at as usize),
                *n as f64 / seconds
            );
        }
        // Threads by running samples; one "core" is a thread running in every round.
        let mut threads: Vec<(&String, &[u64; 4])> = self.threads.iter().collect();
        threads.sort_by_key(|t| std::cmp::Reverse(t.1[0] + t.1[1] + t.1[2]));
        let running_all: u64 = threads.iter().map(|t| t.1[0] + t.1[1] + t.1[2]).sum();
        let by_class: [u64; 4] = std::array::from_fn(|c| threads.iter().map(|t| t.1[c]).sum());
        let _ = writeln!(
            out,
            "[xhost] running samples: {running_all} = {:.2} cores (guest {:.2}, host {:.2}, signal {:.2}); {} threads",
            running_all as f64 / rounds as f64,
            by_class[0] as f64 / rounds as f64,
            by_class[1] as f64 / rounds as f64,
            by_class[2] as f64 / rounds as f64,
            threads.len()
        );
        let _ = writeln!(
            out,
            "[xhost] busiest threads (share of rounds: guest / host / signal / blocked), with where each ran most:"
        );
        // The title's main thread first, whatever its share.
        threads.sort_by_key(|t| {
            (
                t.0.as_str() != "2000",
                std::cmp::Reverse(t.1[0] + t.1[1] + t.1[2]),
            )
        });
        for (name, c) in threads.iter().take(12) {
            let pct = |n: u64| 100.0 * n as f64 / rounds as f64;
            let _ = writeln!(
                out,
                "[xhost]   thread {name}: {:.0}% / {:.0}% / {:.0}% / {:.0}%",
                pct(c[0]),
                pct(c[1]),
                pct(c[2]),
                pct(c[3])
            );
            if let Some(top) = self.thread_top.get(*name) {
                let mut top: Vec<(&String, &u64)> = top.iter().collect();
                top.sort_by_key(|t| std::cmp::Reverse(*t.1));
                for (what, n) in top.iter().take(8) {
                    let _ = writeln!(out, "[xhost]       {:>5.1}%  {what}", pct(**n));
                }
            }
        }
        let table = |out: &mut String, title: &str, map: &HashMap<String, u64>, most: usize| {
            let mut rows: Vec<(&String, &u64)> = map.iter().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(*r.1));
            let total: u64 = rows.iter().map(|r| *r.1).sum();
            let _ = writeln!(
                out,
                "[xhost] {title} ({total} samples, {:.2} threads on average):",
                total as f64 / rounds as f64
            );
            for (what, n) in rows.iter().take(most) {
                let _ = writeln!(
                    out,
                    "[xhost]   {:>6} {:>5.1}%  {what}",
                    n,
                    100.0 * **n as f64 / total.max(1) as f64
                );
            }
        };
        // How parallel the process was: a frame that is a chain of hand-offs shows as
        // rounds with one or two threads running however many workers there are.
        let _ = write!(out, "[xhost] threads running at once, share of rounds:");
        for (n, r) in self.at_once.iter().enumerate().filter(|(_, r)| **r != 0) {
            let _ = write!(
                out,
                " {n}{}: {:.0}%",
                if n + 1 == self.at_once.len() { "+" } else { "" },
                100.0 * *r as f64 / rounds as f64
            );
        }
        let _ = writeln!(out);
        let mut states: Vec<(&String, &(u64, u64, HashMap<String, u64>))> =
            self.while_main.iter().collect();
        states.sort_by_key(|s| std::cmp::Reverse(s.1.0));
        for (state, (n, running, places)) in states.iter().take(6) {
            let _ = writeln!(
                out,
                "[xhost] while the main thread was {state} ({:.1}% of rounds): {:.2} threads running on average, most in:",
                100.0 * *n as f64 / rounds as f64,
                *running as f64 / *n as f64
            );
            let mut rows: Vec<(&String, &u64)> = places.iter().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(*r.1));
            for (what, k) in rows.iter().take(14) {
                let _ = writeln!(
                    out,
                    "[xhost]   {:>6} {:>5.1}%  {what}",
                    k,
                    100.0 * **k as f64 / (*running).max(1) as f64
                );
            }
        }
        // Running time by who it belongs to: title code, or the part of the runtime.
        let mut parts: HashMap<String, u64> = HashMap::new();
        for (key, n) in &self.running {
            let part = match key.split_whitespace().next() {
                Some("guest") => "title code".to_string(),
                Some("signal") => "traps".to_string(),
                _ => host_part(key),
            };
            *parts.entry(part).or_default() += n;
        }
        table(&mut out, "running, by part", &parts, 20);
        table(&mut out, "running, by place", &self.running, 45);
        let mut at: Vec<(&usize, &u64)> = self.guest_at.iter().collect();
        at.sort_by_key(|a| std::cmp::Reverse(*a.1));
        let _ = writeln!(out, "[xhost] guest samples by exact address, most first:");
        for (pc, n) in at.iter().take(15) {
            let _ = writeln!(out, "[xhost]   {:>6}  {}", n, module::describe(**pc));
        }
        table(&mut out, "blocked, by place", &self.blocked, 25);
        let _ = writeln!(out, "[xhost] ===== end of profile =====");
        out
    }
}

/// `<hz>[,<from>[,<seconds>[,<address>=<value>]]]`: rate, seconds to wait, length of the
/// window, and optionally the condition the wait starts from (see [`start`]).
pub fn parse(spec: &str) -> Option<(u64, u64, u64, Option<(usize, u32)>)> {
    let fields: Vec<&str> = spec.split(',').map(str::trim).collect();
    let num = |i: usize| fields.get(i).and_then(|p| p.parse::<u64>().ok());
    let hz = num(0).filter(|&h| (1..=1000).contains(&h))?;
    let when = match fields.get(3) {
        None => None,
        Some(w) => {
            let (addr, value) = w.split_once('=')?;
            let hex = |t: &str| usize::from_str_radix(t.trim_start_matches("0x"), 16).ok();
            Some((hex(addr)?, hex(value)? as u32))
        }
    };
    Some((hz, num(1).unwrap_or(0), num(2).unwrap_or(20).max(1), when))
}

/// Start the profiler thread (the SIGUSR2 handler is installed by `dbg::install`).
pub fn start(spec: &str) {
    let Some((hz, from, seconds, when)) = parse(spec) else {
        eprintln!(
            "[xhost] XH_SAMPLE={spec}: expected <hz>[,<from seconds>[,<seconds>[,<hex address>=<hex value>]]]"
        );
        return;
    };
    let _ = std::thread::Builder::new().name("xhost-prof".into()).spawn(move || {
        // With a condition, `from` counts from the moment the dword at the address takes
        // the value after having held another one (a title's state variable reaching the
        // state to profile: how long it takes to get there differs from run to run).
        if let Some((addr, value)) = when {
            let mut other_seen = false;
            loop {
                std::thread::sleep(Duration::from_millis(250));
                // Read through the kernel: an address not mapped yet is not a fault.
                let Some(v) = dbg::read_mem(addr, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) else { continue };
                if v != value {
                    other_seen = true;
                } else if other_seen {
                    eprintln!("[xhost] profile: {addr:#x} is {value:#x} at {} ms", dbg::now_ms());
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_secs(from));
        let traps_before = dbg::signal_totals();
        let counters_before = dbg::counters();
        let sites_before: HashMap<u64, u64> = dbg::trap_sites(4096).into_iter().collect();
        let mut profile = Profile::default();
        let start = Instant::now();
        let period = Duration::from_micros(1_000_000 / hz);
        let mut next = start + period;
        while start.elapsed() < Duration::from_secs(seconds) {
            if dbg::capture_round(256, |s| profile.add(s)) {
                profile.end_round();
            } else {
                profile.round_running.clear();
                profile.round_main = None;
            }
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            }
            next += period;
        }
        let report = profile.report(start.elapsed().as_secs_f64(), traps_before, &sites_before);
        eprint!("{report}[xhost] profile counters: before: {counters_before}; after: {} ({:.1} s)\n", dbg::counters(), start.elapsed().as_secs_f64());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_symbols_are_shortened_to_their_path() {
        assert_eq!(
            short_symbol("_RNvNtNtCsasnHpvGQxHi_11xenora_host8services4sync5Sleep+0x6f"),
            "xenora_host::services::sync::Sleep"
        );
        assert_eq!(
            short_symbol("_RNvNtCsasnHpvGQxHi_11xenora_host7handles4wait+0x26e"),
            "xenora_host::handles::wait"
        );
        assert_eq!(short_symbol("__psynch_cvwait+0xa"), "__psynch_cvwait");
        assert_eq!(
            short_symbol("_ZN3std6thread5sleep17h0123456789abcdefE"),
            "std::thread::sleep"
        );
        assert_eq!(
            short_symbol("mach_vm_read_overwrite+0x77"),
            "mach_vm_read_overwrite"
        );
    }

    #[test]
    fn host_samples_are_charged_to_a_part_of_the_runtime() {
        assert_eq!(
            host_part(
                "host    zlib_rs::inflate::inflate_fast_help_avx2 in Nt::std::thread::local::LocalKey::victory_hle::modules::dstorage::inflate <- (no guest caller)"
            ),
            "console layer: dstorage"
        );
        assert_eq!(
            host_part("host    Nt::victory_formats::bcpack::Lane::step <- (no guest caller)"),
            "formats: bcpack"
        );
        assert_eq!(
            host_part(
                "host    alloc::collections::btree::search::find_key_index::B::victory_gpu <- game+0x4d9f200"
            ),
            "gpu layer"
        );
        assert_eq!(
            host_part("host    swtch_pri in xenora_host::services::sync::Sleep <- game+0x43adc40"),
            "services: sync"
        );
        assert_eq!(
            host_part(
                "host    semaphore_signal_trap in xenora_host::handles::signal_state_change::services::sync::Event <- game+0x4da4240"
            ),
            "runtime: handles"
        );
        assert_eq!(
            host_part("host    _platform_memmove$VARIANT$Rosetta <- game+0x43adf30"),
            "system"
        );
    }

    #[test]
    fn spec_parses() {
        assert_eq!(parse("50"), Some((50, 0, 20, None)));
        assert_eq!(parse("100, 120, 30"), Some((100, 120, 30, None)));
        assert_eq!(
            parse("50,20,30,1498f828c=0"),
            Some((50, 20, 30, Some((0x1498f828c, 0))))
        );
        assert_eq!(parse("50,20,30,world"), None);
        assert_eq!(parse("0"), None);
        assert_eq!(parse("fast"), None);
    }
}
