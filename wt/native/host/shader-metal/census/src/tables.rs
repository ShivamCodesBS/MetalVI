//! `xsm-tables <capture dir> [--out <tsv>] [--jobs <n>]`: analysis only.
//! For every captured container: the descriptor loads from a root
//! descriptor TABLE whose address has a computed term (table base +
//! constant + a value the program computes), and where that term comes
//! from. The Metal backend makes a table's entries at the bind only at the
//! offsets fixed in the code (`metal/draw.rs` `bind_fresh`); an entry read
//! at a computed offset is current today only because the whole-heap pass
//! makes every changed slot. This census says how many programs that is
//! and whether the CPU can know the offset at the bind (a root constant, a
//! constant buffer field) or not (GPU data).
//!
//! It lives in this crate, not in victory-shader, on purpose: the shader
//! cache key hashes every file under `victory-shader/src` (and the
//! workspace's Cargo.lock), so an analysis added there, or a new crate,
//! would cost a re-warm of the cache. This file touches neither: it uses
//! victory-shader's public analysis (`resource::track`) and IR.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_shader::ir::{Program, Reg, Value};
use victory_shader::resource::{self, Address, Resources, Role, Site, Source};
use victory_shader::{HwStage, RootParam, RootType};

/// Gate G2 of the binding redesign (`--g2`): how programs use descriptors.
mod g2;

/// Where a computed term comes from, as bits (a term may mix several).
const ROOT_CONSTANT: u32 = 1;
/// A root parameter's dword that is no root constant (a table's or the
/// heap's address, a root view's address).
const ROOT_OTHER: u32 = 2;
/// A register set by the hardware (thread ids and the like).
const SYSTEM: u32 = 4;
/// `s_buffer_load_dword`: a constant buffer read through its descriptor.
const CONSTANT_BUFFER: u32 = 8;
/// `s_load_dword` from a root view's memory by address.
const ROOT_VIEW_MEMORY: u32 = 16;
/// `s_load_dword` from the program's own constant table.
const CODE_TABLE: u32 = 32;
/// `s_load_dword` from a table or the heap (a descriptor's own dwords) or
/// from memory by a computed address.
const LOADED_OTHER: u32 = 64;
/// Per-lane data: a first-lane read, a vector register, anything computed
/// by a vector instruction.
const LANE: u32 = 128;
/// An instruction this census does not follow.
const UNKNOWN: u32 = 256;

fn class(bits: u32) -> &'static str {
    if bits & (LANE | UNKNOWN | LOADED_OTHER) != 0 {
        "gpu_data"
    } else if bits & ROOT_VIEW_MEMORY != 0 {
        "root_view_memory"
    } else if bits & CONSTANT_BUFFER != 0 {
        "constant_buffer"
    } else if bits & ROOT_CONSTANT != 0 {
        "root_constant"
    } else if bits & (ROOT_OTHER | SYSTEM) != 0 {
        "root_other_or_system"
    } else {
        "fixed"
    }
}

struct Trace<'a> {
    p: &'a Program,
    layout: &'a [RootParam],
    stage: HwStage,
    res: &'a Resources,
    defs: HashMap<Value, Site>,
    phis: HashMap<Value, (usize, usize)>,
    inputs: HashMap<Value, Reg>,
}

impl<'a> Trace<'a> {
    fn new(p: &'a Program, layout: &'a [RootParam], stage: HwStage, res: &'a Resources) -> Self {
        let (mut defs, mut phis) = (HashMap::new(), HashMap::new());
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let inputs = p.inputs.iter().map(|&(r, v)| (v, r)).collect();
        Trace {
            p,
            layout,
            stage,
            res,
            defs,
            phis,
            inputs,
        }
    }

    fn param_of(&self, reg: Reg) -> Option<&'a RootParam> {
        let Reg::S(code) = reg else { return None };
        self.layout.iter().find(|p| {
            let first = self.stage.user_sgpr(p.user_data);
            u32::from(code)
                .checked_sub(first.into())
                .is_some_and(|dword| dword < p.sgprs)
        })
    }

    fn origin(&self, v: Value, seen: &mut HashSet<Value>) -> u32 {
        if !seen.insert(v) {
            return 0;
        }
        if let Some(&reg) = self.inputs.get(&v) {
            return match (reg, self.param_of(reg)) {
                (_, Some(p)) if p.root == RootType::Constants => ROOT_CONSTANT,
                (_, Some(_)) => ROOT_OTHER,
                (Reg::V(_), None) => LANE,
                _ => SYSTEM,
            };
        }
        if let Some(&(b, i)) = self.phis.get(&v) {
            return self.p.blocks[b].phis[i]
                .args
                .iter()
                .fold(0, |bits, &a| bits | self.origin(a, seen));
        }
        let Some(&site) = self.defs.get(&v) else {
            return UNKNOWN;
        };
        let inst = &self.p.blocks[site.0].insts[site.1];
        let name = inst.name();
        if name.starts_with("s_buffer_load_dword") {
            return CONSTANT_BUFFER;
        }
        if name.starts_with("s_load_dword") {
            return match self
                .res
                .scalar
                .iter()
                .find(|s| s.0 == site)
                .map(|s| s.1.param)
            {
                Some(resource::CODE) => CODE_TABLE,
                Some(param)
                    if self
                        .layout
                        .get(param)
                        .is_some_and(|p| p.root == RootType::Descriptor) =>
                {
                    ROOT_VIEW_MEMORY
                }
                _ => LOADED_OTHER,
            };
        }
        if name == "v_readfirstlane_b32" || !name.starts_with("s_") {
            return LANE;
        }
        // Scalar arithmetic and moves: whatever their operands are.
        inst.reads
            .iter()
            .fold(0, |bits, &(_, r)| bits | self.origin(r, seen))
    }
}

struct Load {
    site: Site,
    table_slot: u8,
    offset: u32,
    role: &'static str,
    vector: bool,
    waterfall: bool,
    bits: u32,
    /// victory-shader's own `root_indexed_views` has it.
    root_indexed: bool,
}

enum Outcome {
    /// Not a program this census reads, or its analysis failed (the reason).
    Skipped(String),
    /// `by_param`: every memory access of the program by what its address
    /// is based on, [without, with] a computed term (the census's own
    /// control: by-index heap picks are known to exist and must show).
    ///
    /// `uncovered`: table accesses at a fixed offset (root slot, byte
    /// offset, whether the access feeds a sampler operand) that no entry of
    /// the container's own list of used resources covers. The Metal bind
    /// makes one heap entry per listed resource (`bind_fresh`: the slot at
    /// table + `table_offset_dwords` x 4): an access outside the list reads
    /// an entry only the whole-heap pass makes.
    Loads {
        dynamic: Vec<Load>,
        fixed: usize,
        other_dynamic_table_loads: usize,
        by_param: BTreeMap<&'static str, [usize; 2]>,
        uncovered: Vec<(u8, u32, bool)>,
        covered: usize,
    },
}

fn census(container: &[u8]) -> Outcome {
    let Ok(c) = victory_shader::Container::parse(container) else {
        return Outcome::Skipped("not a container".into());
    };
    let Some(part) = c
        .part(victory_shader::FourCC::DXIL)
        .or(c.part(victory_shader::FourCC::ACCC))
    else {
        return Outcome::Skipped("no code part".into());
    };
    let native = match victory_shader::native_programs(part.data) {
        Ok(all) => all.into_iter().find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        }),
        Err(e) => return Outcome::Skipped(format!("native: {e}")),
    };
    let Some(native) = native else {
        return Outcome::Skipped("no vertex, pixel, compute or mesh program".into());
    };
    let p = match victory_shader::spill::build(&native) {
        Ok(p) => p,
        Err(e) => return Outcome::Skipped(format!("build: {e}")),
    };
    let st = victory_shader::structure::structure(&p);
    let res = match resource::track(&p, &native.layout, native.stage, st.as_ref().ok()) {
        Ok(res) => res,
        Err(e) => return Outcome::Skipped(format!("track: {e}")),
    };
    let t = Trace::new(&p, &native.layout, native.stage, &res);
    let address =
        |site: Site| -> Option<Address> { res.scalar.iter().find(|s| s.0 == site).map(|s| s.1) };
    let table = |a: &Address| {
        native
            .layout
            .get(a.param)
            .filter(|p| p.root == RootType::Table)
    };
    let mut seen_sites = HashSet::new();
    let (mut dynamic, mut fixed) = (Vec::new(), 0);
    for d in &res.descriptors {
        for leaf in d.source.leaves() {
            let (load, vector) = match leaf {
                Source::Loaded { load, .. } => (*load, false),
                Source::Fetched { load, .. } => (*load, true),
                _ => continue,
            };
            let Some(a) = address(load) else { continue };
            let Some(param) = table(&a) else { continue };
            if !seen_sites.insert(load) {
                continue;
            }
            let Some(term) = a.dynamic else {
                fixed += 1;
                continue;
            };
            let waterfall = res.waterfall.loads.contains(&load);
            let bits = if vector || waterfall {
                LANE
            } else {
                t.origin(term, &mut HashSet::new())
            };
            let root_indexed = res
                .root_indexed_views
                .iter()
                .any(|v| v.table_slot == param.slot && v.byte_offset & !31 == a.offset & !31);
            dynamic.push(Load {
                site: load,
                table_slot: param.slot,
                offset: a.offset,
                role: if d.role == Role::Sampler {
                    "sampler"
                } else {
                    "resource"
                },
                vector,
                waterfall,
                bits,
                root_indexed,
            });
        }
    }
    // Loads from a table at a computed offset that feed no descriptor
    // operand this analysis saw (said, not classified).
    let other = res
        .scalar
        .iter()
        .filter(|(site, a)| a.dynamic.is_some() && table(a).is_some() && !seen_sites.contains(site))
        .count();
    let mut by_param: BTreeMap<&'static str, [usize; 2]> = BTreeMap::new();
    for (_, a) in &res.scalar {
        let base = match (a.param, native.layout.get(a.param).map(|p| p.root)) {
            (resource::CODE, _) => "the code's constant table",
            (resource::MEMORY, _) => "memory by address",
            (_, Some(RootType::Table)) => "a root table",
            (_, Some(RootType::ResourceHeap)) => "the resource heap",
            (_, Some(RootType::SamplerHeap)) => "the sampler heap",
            (_, Some(RootType::Descriptor)) => "a root view's memory",
            (_, Some(RootType::Constants)) => "root constants",
            _ => "other",
        };
        by_param.entry(base).or_default()[usize::from(a.dynamic.is_some())] += 1;
    }
    // Every table access at a fixed offset against the list of used
    // resources: the same root slot and the same record (32 bytes a view,
    // 16 a sampler; a sampler's table is the sampler heap's).
    let sampler_sites: HashSet<Site> = res
        .descriptors
        .iter()
        .filter(|d| d.role == Role::Sampler)
        .flat_map(|d| d.source.leaves())
        .filter_map(|leaf| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => Some(*load),
            _ => None,
        })
        .collect();
    let (mut uncovered, mut covered) = (Vec::new(), 0usize);
    for (site, a) in &res.scalar {
        let Some(param) = table(a) else { continue };
        if a.dynamic.is_some() {
            continue;
        }
        let sampler = sampler_sites.contains(site);
        let record = if sampler { 16 } else { 32 };
        let listed = native.used.iter().any(|u| {
            u.root == RootType::Table
                && u.slot == param.slot
                && (u.kind == victory_shader::ResourceType::Sampler) == sampler
                && u.table_offset_dwords * 4 / record == a.offset / record
        });
        if listed {
            covered += 1;
        } else {
            uncovered.push((param.slot, a.offset, sampler));
        }
    }
    Outcome::Loads {
        dynamic,
        fixed,
        other_dynamic_table_loads: other,
        by_param,
        uncovered,
        covered,
    }
}

fn main() {
    if std::env::args().any(|a| a == "--g2") {
        return g2::main();
    }
    let mut capture = None;
    let mut out = None;
    let mut closed_list = None;
    let mut jobs = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = it.next().map(PathBuf::from),
            "--closed-list" => closed_list = it.next().map(PathBuf::from),
            "--jobs" => {
                jobs = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(jobs)
                    .max(1)
            }
            _ => capture = Some(PathBuf::from(&a)),
        }
    }
    let Some(capture) = capture else {
        eprintln!(
            "usage: xsm-tables <capture dir> [--out <tsv>] [--closed-list <file>] [--jobs <n>]"
        );
        std::process::exit(2);
    };
    // (As the host on Apple GPUs: what `track` is given does not depend on
    // these, but the same settings as the census beside this one.)
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_doubles(false);
    let mut files: Vec<(String, String, PathBuf)> = std::fs::read_dir(capture.join("shaders"))
        .map(|d| {
            d.flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let mut parts = name.strip_suffix(".dxbc")?.split('.');
                    Some((parts.next()?.to_owned(), parts.next()?.to_owned(), e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    eprintln!("{} containers, {jobs} jobs", files.len());
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((hash, stage, path)) = files.get(i) else {
                        break;
                    };
                    let bytes = std::fs::read(path).unwrap_or_default();
                    // (An analysis that panics on one container must not
                    // end the census.)
                    let outcome = std::panic::catch_unwind(|| census(&bytes))
                        .unwrap_or_else(|_| Outcome::Skipped("panicked".into()));
                    rows.lock()
                        .unwrap()
                        .push((hash.clone(), stage.clone(), outcome));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));

    let mut tsv = String::from(
        "hash\tstage\tblock\tinst\ttable_slot\tbyte_offset\trole\tclass\torigin_bits\tvector\twaterfall\troot_indexed_by_translator\n",
    );
    // By stage: programs read, skipped, with any computed table load; then
    // per class, programs and loads.
    let mut programs: BTreeMap<&str, [usize; 4]> = BTreeMap::new();
    let mut by_class: BTreeMap<(&str, &str, &str), (usize, usize, String)> = BTreeMap::new();
    let mut worst: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
    let (mut fixed_loads, mut others, mut not_by_translator) = (0usize, 0usize, 0usize);
    let mut control: BTreeMap<&str, [usize; 4]> = BTreeMap::new();
    let mut cover = [0usize; 4];
    let mut examples: Vec<String> = Vec::new();
    const ORDER: [&str; 6] = [
        "fixed",
        "root_other_or_system",
        "root_constant",
        "constant_buffer",
        "root_view_memory",
        "gpu_data",
    ];
    for (hash, stage, outcome) in &rows {
        let counts = programs.entry(stage).or_default();
        match outcome {
            Outcome::Skipped(why) => {
                counts[1] += 1;
                // (Without the code offset: reasons group.)
                let why = why.split(" at 0x").next().unwrap_or(why).to_owned();
                *skipped.entry(why).or_default() += 1;
            }
            Outcome::Loads {
                dynamic,
                fixed,
                other_dynamic_table_loads,
                by_param,
                uncovered,
                covered,
            } => {
                counts[0] += 1;
                cover[0] += covered;
                for &(slot, offset, sampler) in uncovered {
                    cover[if sampler { 2 } else { 1 }] += 1;
                    let _ = writeln!(
                        tsv,
                        "{hash}\t{stage}\t\t\t{slot}\t{offset}\t{}\tnot_in_used_list\t\t\t\t",
                        if sampler { "sampler" } else { "resource" }
                    );
                }
                if uncovered.iter().any(|u| !u.2) {
                    cover[3] += 1;
                    if examples.len() < 8 {
                        examples.push(format!("{hash}.{stage}"));
                    }
                }
                for (base, n) in by_param {
                    let e = control.entry(base).or_insert([0usize; 4]);
                    e[0] += n[0];
                    e[1] += n[1];
                    e[2] += usize::from(n[0] != 0);
                    e[3] += usize::from(n[1] != 0);
                }
                fixed_loads += fixed;
                others += other_dynamic_table_loads;
                counts[3] += usize::from(*other_dynamic_table_loads != 0);
                if dynamic.is_empty() {
                    continue;
                }
                counts[2] += 1;
                let mut classes_here: HashSet<(&str, &str)> = HashSet::new();
                let mut top = 0;
                for l in dynamic {
                    let c = class(l.bits);
                    let _ = writeln!(
                        tsv,
                        "{hash}\t{stage}\t{}\t{}\t{}\t{}\t{}\t{c}\t{:#x}\t{}\t{}\t{}",
                        l.site.0,
                        l.site.1,
                        l.table_slot,
                        l.offset,
                        l.role,
                        l.bits,
                        l.vector,
                        l.waterfall,
                        l.root_indexed
                    );
                    let e = by_class
                        .entry((stage, l.role, c))
                        .or_insert((0, 0, hash.clone()));
                    e.1 += 1;
                    if classes_here.insert((l.role, c)) {
                        e.0 += 1;
                    }
                    if l.role == "resource" {
                        top = top.max(ORDER.iter().position(|o| *o == c).unwrap_or(0));
                        not_by_translator += usize::from(c == "root_constant" && !l.root_indexed);
                    }
                }
                if dynamic.iter().any(|l| l.role == "resource") {
                    *worst.entry((stage, ORDER[top])).or_default() += 1;
                }
            }
        }
    }
    let mut summary = format!(
        "descriptor loads from a root table at a computed offset, {} ({} containers)\n\n",
        capture.display(),
        rows.len()
    );
    let _ = writeln!(
        summary,
        "{:<8} {:>8} {:>8} {:>22} {:>30}",
        "stage", "read", "skipped", "with a computed load", "with other computed table loads"
    );
    for (stage, c) in &programs {
        let _ = writeln!(
            summary,
            "{stage:<8} {:>8} {:>8} {:>22} {:>30}",
            c[0], c[1], c[2], c[3]
        );
    }
    let _ = writeln!(
        summary,
        "\ntable descriptor loads at a fixed offset: {fixed_loads}; computed table loads that feed no descriptor operand: {others}"
    );
    let _ = writeln!(
        summary,
        "\nby stage, role and where the computed term comes from: programs, loads (an example)"
    );
    for ((stage, role, c), (n, loads, example)) in &by_class {
        let _ = writeln!(
            summary,
            "{stage:<8} {role:<9} {c:<22} {n:>6} {loads:>7}  [{example}]"
        );
    }
    let _ = writeln!(
        summary,
        "\nprograms by the least knowable term among their computed RESOURCE loads"
    );
    for ((stage, c), n) in &worst {
        let _ = writeln!(summary, "{stage:<8} {c:<22} {n:>6}");
    }
    let _ = writeln!(
        summary,
        "\nroot-constant resource loads the translator's own root_indexed_views does not list: {not_by_translator}"
    );
    let _ = writeln!(
        summary,
        "\ntable accesses at a fixed offset against the container's list of used resources (what the Metal bind makes entries for): covered {}, view records not covered {} (in {} programs: {}), sampler records not covered {}",
        cover[0],
        cover[1],
        cover[3],
        examples.join(" "),
        cover[2]
    );
    let _ = writeln!(
        summary,
        "\ncontrol: every memory access by what its address is based on (accesses at a fixed offset, at a computed one; programs with each)"
    );
    for (base, n) in &control {
        let _ = writeln!(
            summary,
            "{base:<28} {:>8} {:>8} {:>7} {:>7}",
            n[0], n[1], n[2], n[3]
        );
    }
    let _ = writeln!(summary, "\nskipped, by reason");
    for (why, n) in &skipped {
        let _ = writeln!(summary, "{n:>6}  {why}");
    }
    // `--closed-list <file>`: the hashes of the programs whose table reads
    // the binds cover (nothing computed, nothing unlisted), under a first
    // line naming the translator's source (the first 32 characters of its
    // fingerprint): the host takes the list (`tables-closed.list` beside
    // its shader cache) in place of analysing each of them when it is made.
    if let Some(path) = closed_list {
        let print = victory_shader::emit::translation_fingerprint();
        let mut list = format!(
            "# victory-shader {}\n",
            String::from_utf8_lossy(&print[..32.min(print.len())])
        );
        let mut n = 0;
        for (hash, _, outcome) in &rows {
            if let Outcome::Loads {
                dynamic,
                other_dynamic_table_loads: 0,
                uncovered,
                ..
            } = outcome
                && dynamic.is_empty()
                && uncovered.is_empty()
            {
                list.push_str(hash);
                list.push('\n');
                n += 1;
            }
        }
        match std::fs::write(&path, list) {
            Ok(()) => {
                let _ = writeln!(summary, "\nclosed list: {n} programs -> {}", path.display());
            }
            Err(e) => eprintln!("{}: {e}", path.display()),
        }
    }
    print!("{summary}");
    if let Some(out) = out {
        if let Err(e) = std::fs::write(&out, tsv) {
            eprintln!("{}: {e}", out.display());
        }
        let path = out.with_extension("summary.txt");
        if let Err(e) = std::fs::write(&path, &summary) {
            eprintln!("{}: {e}", path.display());
        }
    }
}
