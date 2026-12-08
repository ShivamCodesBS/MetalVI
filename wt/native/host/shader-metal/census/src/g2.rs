//! `xsm-tables --g2 <capture dir> --out <dir> [--jobs <n>] [--names <tsv>] [--no-emit]
//! [--only <hash prefix>] [--limit <n>]`: analysis only.
//!
//! Gate G2 of the binding redesign (`HANDOFF-BINDING-REDESIGN.md`, section 5): for every
//! captured container, how its program uses descriptors, in two layers.
//!
//! - The console's code (`hw`): victory-shader's own IR and `resource::track`. Every
//!   instruction with a descriptor operand by what it is (image, buffer, typed buffer,
//!   scalar buffer load, sampler), where its descriptor comes from (a table at a fixed
//!   offset, the heap at a computed index, a root view), what the container's list of
//!   used resources declares for it, and for buffer accesses their width and what the
//!   code fixes about their offset. Also every load of descriptor memory whose dwords the
//!   code reads as numbers.
//! - What the translator emits for it today (`em`): `translate_msl` (the source form;
//!   the AIR form walks the same module) scanned as text for texture operations by type,
//!   size queries, the side buffer's reads (`SLOT_STRIDES`, `VIEW_ADDRESSES`), and the
//!   user-data words the host computes (`USER_VIEW_ADDRESS` and the like).
//!
//! Like `tables.rs` it lives here, not in victory-shader: the shader cache key hashes
//! victory-shader's sources. It uses only victory-shader's public API.
//!
//! Output (in `--out`): `g2-events.tsv` (every counted key: events, programs, examples),
//! `g2-programs.tsv` (one row a container), `g2-exceptions.tsv`, `g2-by-program.tsv`
//! (the rarer keys by program).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::resource::{self, Address, Role, Site, Source};
use victory_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

#[derive(Default)]
struct Out {
    ev: BTreeMap<String, u32>,
    exc: Vec<(String, String)>,
    view_records: u32,
    sampler_records: u32,
    tables: u32,
    root_views: u32,
    used_table_entries: u32,
    pick_sites: u32,
    pick_values: u32,
    spick_sites: u32,
    hw: String,
    em: String,
}

impl Out {
    fn add(&mut self, key: String) {
        *self.ev.entry(key).or_default() += 1;
    }
    fn add_n(&mut self, key: String, n: usize) {
        if n != 0 {
            *self.ev.entry(key).or_default() += n as u32;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Base {
    Code,
    Memory,
    Table,
    Heap,
    SamplerHeap,
    RootView,
    Constants,
    Other,
}

fn base(a: &Address, layout: &[RootParam]) -> Base {
    match a.param {
        resource::CODE => Base::Code,
        resource::MEMORY => Base::Memory,
        i => match layout.get(i).map(|p| p.root) {
            Some(RootType::Table) => Base::Table,
            Some(RootType::ResourceHeap) => Base::Heap,
            Some(RootType::SamplerHeap) => Base::SamplerHeap,
            Some(RootType::Descriptor) => Base::RootView,
            Some(RootType::Constants) => Base::Constants,
            _ => Base::Other,
        },
    }
}

struct Ctx<'a> {
    native: &'a NativeProgram,
    scalar: HashMap<Site, Address>,
    waterfall: HashSet<Site>,
}

impl Ctx<'_> {
    fn leaf_class(&self, l: &Source) -> String {
        match l {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                let Some(a) = self.scalar.get(load) else {
                    return "loaded:untracked".into();
                };
                let fixed = a.dynamic.is_none();
                let b = match base(a, &self.native.layout) {
                    Base::Table if fixed => "table@fixed",
                    Base::Table => "table@computed",
                    Base::Heap if fixed => "heap@fixed",
                    Base::Heap => "heap@computed",
                    Base::SamplerHeap if fixed => "sampler_heap@fixed",
                    Base::SamplerHeap => "sampler_heap@computed",
                    Base::RootView => "loaded_from_root_view_memory",
                    Base::Code => "loaded_from_code",
                    Base::Memory => "loaded_from_memory",
                    Base::Constants => "loaded_from_constants",
                    Base::Other => "loaded_from_other",
                };
                let lane = if matches!(l, Source::Fetched { .. }) {
                    "/per-lane-load"
                } else if self.waterfall.contains(load) {
                    "/waterfall"
                } else {
                    ""
                };
                format!("{b}{lane}")
            }
            Source::Built { address, .. } => match base(address, &self.native.layout) {
                Base::RootView => "root_view".into(),
                b => format!("built_around_{b:?}"),
            },
            Source::Constant(_) => "constant".into(),
            _ => "composite".into(),
        }
    }

    fn src_class(&self, s: &Source) -> String {
        let set: BTreeSet<String> = s.leaves().iter().map(|l| self.leaf_class(l)).collect();
        let shape = match s {
            Source::Phi { .. } => "phi:",
            Source::Select { .. } => "select:",
            Source::Lanes { .. } => "lanes:",
            Source::LanePhi { .. } => "lanephi:",
            _ => "",
        };
        format!("{shape}{}", set.into_iter().collect::<Vec<_>>().join("+"))
    }

    /// As `lower.rs` `used_kind`: the used-resource entry a descriptor falls in.
    fn used_of(&self, s: &Source) -> Option<&UsedResource> {
        match s {
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
                self.used_of(args.first()?)
            }
            Source::LanePhi { args, .. } => args.iter().flatten().find_map(|a| self.used_of(a)),
            Source::Built { address, .. } => {
                let rp = self.native.layout.get(address.param)?;
                self.native
                    .used
                    .iter()
                    .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
            }
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let a = self.scalar.get(load)?;
                let rp = self.native.layout.get(a.param)?;
                if rp.root != RootType::Table {
                    return None;
                }
                let dword = a.offset / 4 + u32::from(*first);
                self.native
                    .used
                    .iter()
                    .filter(|u| {
                        u.root == RootType::Table
                            && u.user_data == rp.user_data
                            && u.table_offset_dwords <= dword
                    })
                    .max_by_key(|u| u.table_offset_dwords)
            }
            Source::Constant(_) => None,
        }
    }
}

/// Coarse: where the descriptor is.
fn group(sc: &str) -> &'static str {
    let heap = sc.contains("heap@") && !sc.contains("sampler_heap@");
    let table = sc.contains("table@");
    let root = sc.contains("root_view");
    match (table, heap, root) {
        (true, false, false) => "table",
        (false, true, false) => "heap pick",
        (false, false, true) => "root view",
        (true, true, _) => "table or heap pick",
        _ if sc.contains("sampler_heap@") => "sampler heap",
        _ if sc.contains("constant") => "constant",
        _ => "other",
    }
}

struct Op {
    family: &'static str,
    op: &'static str,
    write: bool,
}

fn classify(inst: &Inst, role: Role) -> Op {
    let name = inst.name();
    if role == Role::Sampler {
        return Op {
            family: "sampler",
            op: "sampler",
            write: false,
        };
    }
    match &inst.fields {
        Fields::Image { .. } if name.starts_with("image_bvh") => Op {
            family: "bvh",
            op: "node_test",
            write: false,
        },
        Fields::Image { .. } => {
            let (op, write) = if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_lod"
            {
                ("sample", false)
            } else if name.starts_with("image_load") {
                ("load", false)
            } else if name.starts_with("image_store") {
                ("store", true)
            } else if name.starts_with("image_atomic") {
                ("atomic", true)
            } else if name == "image_get_resinfo" {
                ("resinfo", false)
            } else {
                ("other", false)
            };
            Op {
                family: "texture",
                op,
                write,
            }
        }
        Fields::Buffer { .. } => {
            if name.starts_with("tbuffer_load_format") {
                Op {
                    family: "buffer",
                    op: "load_static_format",
                    write: false,
                }
            } else if name.starts_with("buffer_load_format") {
                Op {
                    family: "typed",
                    op: "load",
                    write: false,
                }
            } else if name.starts_with("buffer_store_format") {
                Op {
                    family: "typed",
                    op: "store",
                    write: true,
                }
            } else if name.starts_with("buffer_atomic") {
                Op {
                    family: "buffer",
                    op: "atomic",
                    write: true,
                }
            } else if matches!(name, "buffer_load_ubyte" | "buffer_load_sbyte") {
                Op {
                    family: "buffer",
                    op: "load8",
                    write: false,
                }
            } else if matches!(name, "buffer_load_ushort" | "buffer_load_sshort") {
                Op {
                    family: "buffer",
                    op: "load16",
                    write: false,
                }
            } else if name == "buffer_store_byte" {
                Op {
                    family: "buffer",
                    op: "store8",
                    write: true,
                }
            } else if name == "buffer_store_short" {
                Op {
                    family: "buffer",
                    op: "store16",
                    write: true,
                }
            } else if name.starts_with("buffer_load_dword") {
                Op {
                    family: "buffer",
                    op: "load",
                    write: false,
                }
            } else if name.starts_with("buffer_store_dword") {
                Op {
                    family: "buffer",
                    op: "store",
                    write: true,
                }
            } else {
                Op {
                    family: "buffer",
                    op: "other",
                    write: name.contains("store"),
                }
            }
        }
        Fields::Smem { .. } => Op {
            family: "cbuf",
            op: "scalar_load",
            write: false,
        },
        _ => Op {
            family: "other",
            op: "other",
            write: false,
        },
    }
}

/// The scalar registers an instruction reads as descriptors: (first code, dwords).
fn descriptor_regs(inst: &Inst) -> Vec<(u8, u8)> {
    let range = |o: &Operand, n: u8| match *o {
        Operand::Scalar { code, dwords } => Some((code, dwords.max(n))),
        _ => None,
    };
    match &inst.fields {
        Fields::Image { rsrc, sampler, .. } => range(rsrc, 8)
            .into_iter()
            .chain(sampler.as_ref().and_then(|s| range(s, 4)))
            .collect(),
        Fields::Buffer { rsrc, .. } => range(rsrc, 4).into_iter().collect(),
        Fields::Smem { base, .. } if inst.name().starts_with("s_buffer_") => {
            range(base, 4).into_iter().collect()
        }
        _ => Vec::new(),
    }
}

/// The smallest power of two A (4 to 65536) such that an access of `bytes` at
/// `index * stride + konst` from a view whose first byte is on a multiple of A can never
/// cross a multiple of A (so never a 64 KiB boundary): A divides the stride and
/// `konst mod A + bytes <= A`. `index`: none, a known stride, or a stride only the
/// descriptor has.
fn min_align(bytes: u32, index: Option<Option<u32>>, konst: i64, dynamic: bool) -> String {
    if dynamic {
        return "none: an offset computed at run time".into();
    }
    let g = match index {
        None => 65536,
        Some(None) => return "none: the stride is only in the descriptor".into(),
        Some(Some(0)) => return "none: no stride declared".into(),
        Some(Some(1)) => return "none: the index is a byte offset".into(),
        Some(Some(s)) => (1u32 << s.trailing_zeros()).min(65536),
    };
    let mut a = 4u32;
    while a <= g {
        if (konst.rem_euclid(i64::from(a)) as u32) + bytes <= a {
            return format!("{a}");
        }
        a *= 2;
    }
    "none: the stride and offset do not keep it in an aligned block".into()
}

fn no_soffset(o: &Operand) -> bool {
    matches!(o, Operand::Scalar { code: NULL, .. } | Operand::Const(128))
}

fn hw(container: &[u8], st: &str, o: &mut Out) -> Result<(), String> {
    let c = victory_shader::Container::parse(container).map_err(|e| format!("container: {e}"))?;
    let part = c
        .part(victory_shader::FourCC::DXIL)
        .or(c.part(victory_shader::FourCC::ACCC))
        .ok_or("no code part")?;
    let native = victory_shader::native_programs(part.data)
        .map_err(|e| format!("native: {e}"))?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or("no vertex, pixel, compute or mesh program")?;
    let p = victory_shader::spill::build(&native).map_err(|e| format!("build: {e}"))?;
    let stt = victory_shader::structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, stt.as_ref().ok())
        .map_err(|e| format!("track: {e}"))?;
    let layout = &native.layout;
    let cx = Ctx {
        native: &native,
        scalar: res.scalar.iter().copied().collect(),
        waterfall: res.waterfall.loads.iter().copied().collect(),
    };
    let inst_at = |s: Site| &p.blocks[s.0].insts[s.1];

    // The container's own list.
    for u in &native.used {
        o.add(format!(
            "used\t{st}\t{:?}\t{:?}\tdescriptor dwords={}\tstride={}",
            u.root, u.kind, u.dwords, u.stride
        ));
        o.used_table_entries += u32::from(u.root == RootType::Table);
    }

    // Every memory access by what its address is based on (the control of `tables.rs`).
    for (site, a) in &res.scalar {
        let b = base(a, layout);
        let name = inst_at(*site).name();
        let kind = if name.starts_with("s_") {
            "scalar"
        } else {
            "per-lane"
        };
        o.add(format!(
            "base\t{st}\t{b:?}\t{}\t{kind}",
            if a.dynamic.is_some() {
                "computed"
            } else {
                "fixed"
            }
        ));
        if b == Base::Memory || b == Base::RootView {
            o.add(format!("byaddress\t{st}\t{b:?}\t{name}"));
        }
    }

    // Which loads are a descriptor's, and a sampler's.
    let mut leaf_sites: HashSet<Site> = HashSet::new();
    let mut sampler_sites: HashSet<Site> = HashSet::new();
    for d in &res.descriptors {
        for l in d.source.leaves() {
            if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = l {
                leaf_sites.insert(*load);
                if d.role == Role::Sampler {
                    sampler_sites.insert(*load);
                }
            }
        }
    }

    // What each record (a table's, by root slot and place) and each heap pick (by its
    // load) is used as.
    let mut record_uses: BTreeMap<(u8, u32, bool), BTreeSet<String>> = BTreeMap::new();
    let mut pick_uses: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    // (The IR copies blocks to give every loop one entry: a machine instruction counts once.)
    let mut seen_use: HashSet<(usize, bool)> = HashSet::new();

    for d in &res.descriptors {
        let inst = inst_at(d.site);
        let name = inst.name();
        let op = classify(inst, d.role);
        let sc = cx.src_class(&d.source);
        let g = group(&sc);
        let used = cx.used_of(&d.source);
        let at = inst.machine.offset;

        // What the use is, per record and per pick.
        let tag = match &inst.fields {
            Fields::Image { dim, .. } if op.family == "texture" => format!("texture:dim{dim}"),
            _ => op.family.to_owned(),
        };
        for l in d.source.leaves() {
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = l else {
                continue;
            };
            let Some(a) = cx.scalar.get(load) else {
                continue;
            };
            match base(a, layout) {
                Base::Table if a.dynamic.is_none() => {
                    let sampler = d.role == Role::Sampler;
                    let rec = (a.offset + 4 * u32::from(*first)) / if sampler { 16 } else { 32 };
                    record_uses
                        .entry((layout[a.param].slot, rec, sampler))
                        .or_default()
                        .insert(tag.clone());
                }
                Base::Heap | Base::SamplerHeap => {
                    pick_uses
                        .entry(inst_at(*load).machine.offset)
                        .or_default()
                        .insert(tag.clone());
                }
                _ => {}
            }
        }
        if !seen_use.insert((at, d.role == Role::Sampler)) {
            o.add(format!(
                "ircopy\t{st}\ta descriptor use in a copied block (not counted again)"
            ));
            continue;
        }
        o.add(format!("use\t{st}\t{}.{}\t{sc}", op.family, op.op));

        if d.role == Role::Sampler {
            if let Some(u) = used
                && u.kind != ResourceType::Sampler
            {
                o.exc.push((
                    "declared_kind_disagrees".into(),
                    format!(
                        "sampler operand of {name} at {at:#x}: the used list says {:?} ({sc})",
                        u.kind
                    ),
                ));
            }
            continue;
        }

        // Read or write, against what the container declares.
        let access = match (op.write, used.map(|u| u.kind)) {
            (true, Some(ResourceType::Uav)) => "write, declared UAV",
            (true, Some(_)) => "write, declared something else",
            (true, None) => "write, no declaration: a UAV by its use",
            (false, Some(ResourceType::Uav)) => "read, declared UAV",
            (false, Some(ResourceType::Srv)) => "read, declared SRV",
            (false, Some(ResourceType::Cbv)) => "read, declared CBV",
            (false, Some(_)) => "read, declared something else",
            (false, None) => "read, no declaration: SRV or UAV not said",
        };
        o.add(format!("access\t{st}\t{}\t{g}\t{access}", op.family));
        if access.ends_with("something else") {
            o.exc.push((
                "declared_kind_disagrees".into(),
                format!(
                    "{}.{} {name} at {at:#x}: the used list says {:?} ({sc})",
                    op.family,
                    op.op,
                    used.map(|u| u.kind)
                ),
            ));
        }
        if let Some(u) = used {
            let fits = match op.family {
                _ if u.root == RootType::Descriptor => true,
                "texture" => {
                    u.dwords == 8 && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
                }
                "typed" | "buffer" => {
                    u.dwords == 4
                        && matches!(
                            u.kind,
                            ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv
                        )
                }
                "cbuf" => {
                    u.dwords == 4
                        && matches!(
                            u.kind,
                            ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv
                        )
                }
                _ => true,
            };
            o.add(format!(
                "declared\t{st}\t{}\t{:?}\tdescriptor dwords={}\t{}",
                op.family,
                u.kind,
                u.dwords,
                if fits { "fits" } else { "DOES NOT FIT" }
            ));
            if !fits {
                o.exc.push((
                    "declared_shape_disagrees".into(),
                    format!(
                        "{}.{} {name} at {at:#x}: the used list says {:?} of {} dwords ({sc})",
                        op.family, op.op, u.kind, u.dwords
                    ),
                ));
            }
        }
        if op.write && g != "table" && g != "root view" {
            o.add(format!(
                "write_not_through_table\t{st}\t{}.{}\t{sc}",
                op.family, op.op
            ));
            o.exc.push((
                "write_through_computed_index".into(),
                format!("{}.{} {name} at {at:#x} ({sc})", op.family, op.op),
            ));
        }

        match &inst.fields {
            Fields::Image {
                dim,
                dmask,
                d16,
                a16,
                ..
            } if op.family == "texture" => {
                o.add(format!("tex\t{st}\t{}\tdim={dim}\t{g}\t{access}", op.op));
                if op.op == "atomic" || op.op == "store" || op.op == "resinfo" {
                    o.add(format!(
                        "texdetail\t{st}\t{name}\tdim={dim}\tdmask={dmask:#x}\td16={d16}\ta16={a16}"
                    ));
                }
            }
            Fields::Buffer {
                offset,
                offen,
                idxen,
                format,
                soffset,
                cache,
                ..
            } => {
                let stride = used.map(|u| {
                    if u.kind == ResourceType::Cbv {
                        16
                    } else {
                        u.stride
                    }
                });
                let dynamic = *offen || !no_soffset(soffset);
                if op.family == "typed" {
                    let ch = name.rsplit('_').next().unwrap_or("");
                    let d16 = name.contains("_d16_");
                    o.add(format!(
                        "typed\t{st}\t{}\tchannels={ch}\td16={d16}\tidxen={idxen}\toffset={}\t{g}\tdeclared={}",
                        op.op,
                        if dynamic { "computed".to_owned() } else { offset.to_string() },
                        used.map_or("-".to_owned(), |u| format!("{:?}/stride {}", u.kind, u.stride)),
                    ));
                    continue;
                }
                let n = match name.rsplit('_').next().unwrap_or("") {
                    "dwordx2" => 2,
                    "dwordx3" => 3,
                    "dwordx4" => 4,
                    "x" => 1,
                    "xy" => 2,
                    "xyz" => 3,
                    "xyzw" => 4,
                    _ => 1,
                };
                let index = idxen.then_some(stride);
                let how = match index {
                    None => "no index".to_owned(),
                    Some(None) => "index x the descriptor's stride".to_owned(),
                    Some(Some(s)) => format!("index x {s}"),
                };
                let bytes = match op.op {
                    "load8" | "store8" => 1,
                    "load16" | "store16" => 2,
                    _ => 4 * n,
                };
                let align = if bytes < 4 {
                    "a part of one or two dwords".to_owned()
                } else {
                    min_align(bytes, index, i64::from(*offset), dynamic)
                };
                let fmt = format.map_or(String::new(), |f| format!(" format {f}"));
                o.add(format!(
                    "bufacc\t{st}\t{}.{}{fmt}\tdwords={n}\t{how}\t{}\t{g}\talign={align}",
                    op.family,
                    op.op,
                    if dynamic {
                        "offset computed"
                    } else {
                        "offset fixed"
                    }
                ));
                if op.op == "atomic" {
                    o.add(format!(
                        "bufatomic\t{st}\t{name}\t{how}\t{g}\treturns={}\tdeclared={}",
                        cache.glc,
                        used.map_or("-".to_owned(), |u| format!(
                            "{:?}/stride {}",
                            u.kind, u.stride
                        ))
                    ));
                }
            }
            Fields::Smem {
                offset, soffset, ..
            } => {
                let n: u32 = match name.strip_prefix("s_buffer_load_dword") {
                    Some("x2") => 2,
                    Some("x4") => 4,
                    Some("x8") => 8,
                    Some("x16") => 16,
                    _ => 1,
                };
                let dynamic = !no_soffset(soffset);
                let align = min_align(4 * n, None, i64::from(*offset), dynamic);
                o.add(format!(
                    "bufacc\t{st}\tcbuf.scalar_load\tdwords={n}\tno index\t{}\t{g}\talign={align}",
                    if dynamic {
                        "offset computed"
                    } else {
                        "offset fixed"
                    }
                ));
            }
            _ => {}
        }
    }

    // A record or a pick used as more than one class.
    let class_of = |tag: &str| match tag {
        "sampler" => "sampler",
        t if t.starts_with("texture") => "texture",
        _ => "buffer",
    };
    for ((slot, rec, sampler), tags) in &record_uses {
        let classes: BTreeSet<&str> = tags.iter().map(|t| class_of(t)).collect();
        let dims = tags.iter().filter(|t| t.starts_with("texture")).count();
        let list = tags.iter().cloned().collect::<Vec<_>>().join("+");
        o.add(format!("record\t{st}\t{list}"));
        if classes.len() > 1 {
            o.exc.push((
                "record_of_two_classes".into(),
                format!(
                    "root slot {slot} record {rec}{}: {list}",
                    if *sampler { " (sampler)" } else { "" }
                ),
            ));
        }
        if dims > 1 {
            o.exc.push((
                "record_of_two_texture_shapes".into(),
                format!("root slot {slot} record {rec}: {list}"),
            ));
        }
    }
    for (load, tags) in &pick_uses {
        let classes: BTreeSet<&str> = tags.iter().map(|t| class_of(t)).collect();
        let dims = tags.iter().filter(|t| t.starts_with("texture")).count();
        let list = tags.iter().cloned().collect::<Vec<_>>().join("+");
        o.add(format!("pick\t{st}\t{list}"));
        if classes.len() > 1 {
            o.exc.push((
                "pick_of_two_classes".into(),
                format!("load at {load:#x}: {list}"),
            ));
        }
        if dims > 1 {
            o.exc.push((
                "pick_of_two_texture_shapes".into(),
                format!("load at {load:#x}: {list}"),
            ));
        }
    }

    // Loads of descriptor memory, and their dwords read as numbers.
    let mut readers: HashMap<Value, Vec<(Site, Reg)>> = HashMap::new();
    let mut phi_readers: HashMap<Value, u32> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            for a in &phi.args {
                *phi_readers.entry(*a).or_default() += 1;
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                readers.entry(v).or_default().push(((b, i), reg));
            }
        }
    }
    let no_readers: Vec<(Site, Reg)> = Vec::new();
    let leaf_offsets: HashSet<usize> = leaf_sites
        .iter()
        .map(|s| inst_at(*s).machine.offset)
        .collect();
    let sampler_offsets: HashSet<usize> = sampler_sites
        .iter()
        .map(|s| inst_at(*s).machine.offset)
        .collect();
    let mut seen_load: HashSet<usize> = HashSet::new();
    // (Copies and joins carry a dword on; what reads it after them is not followed.)
    let carrier = |n: &str| matches!(n, "s_mov_b32" | "s_mov_b64" | "v_mov_b32");
    for (site, a) in &res.scalar {
        let b = base(a, layout);
        if !matches!(b, Base::Table | Base::Heap | Base::SamplerHeap) {
            continue;
        }
        let inst = inst_at(*site);
        let name = inst.name();
        let here = inst.machine.offset;
        if !seen_load.insert(here) {
            continue;
        }
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            o.add(format!(
                "descload\t{st}\t{b:?}\t{name}\tper-lane load\t{}",
                if leaf_offsets.contains(&here) {
                    "used as a descriptor"
                } else {
                    "NOT used as a descriptor"
                }
            ));
            continue;
        };
        let leaf = leaf_offsets.contains(&here);
        let twin = !leaf
            && res.scalar.iter().any(|(s, x)| {
                inst_at(*s).machine.offset != here
                    && x == a
                    && inst_at(*s).name() == name
                    && leaf_offsets.contains(&inst_at(*s).machine.offset)
            });
        let sampler = sampler_offsets.contains(&here);
        let mut carried = false;
        let rec = if sampler { 16 } else { 32 };
        let mut numbers: BTreeMap<u32, BTreeSet<&'static str>> = BTreeMap::new();
        for &(reg, v) in &inst.writes {
            let Reg::S(c) = reg else { continue };
            let k = (a.offset % rec) / 4 + u32::from(c.wrapping_sub(code));
            for &(rs, rreg) in readers.get(&v).unwrap_or(&no_readers) {
                let ri = inst_at(rs);
                let as_descriptor = matches!(rreg, Reg::S(rc) if descriptor_regs(ri).iter().any(|&(first, n)| rc >= first && rc < first.saturating_add(n)));
                if as_descriptor {
                } else if carrier(ri.name()) {
                    carried = true;
                } else {
                    numbers.entry(k).or_default().insert(ri.name());
                }
            }
            carried |= phi_readers.contains_key(&v);
        }
        let state = if res.lane_copied.contains(site) {
            "kept per lane and compared"
        } else if leaf {
            "used as a descriptor"
        } else if twin {
            "not used itself; a load of the same address is"
        } else {
            "NOT used as a descriptor anywhere"
        };
        o.add(format!(
            "descload\t{st}\t{b:?}\t{name}\t{}\t{state}",
            if !numbers.is_empty() {
                "dwords computed with"
            } else if carried {
                "dwords only copied or joined"
            } else {
                "no dword read as a number"
            }
        ));
        for (k, by) in &numbers {
            for r in by {
                o.add(format!(
                    "descdata\t{st}\t{b:?}\t{}\t{state}\tdword {k}\t{r}",
                    if sampler { "sampler" } else { "view" }
                ));
            }
        }
        if !numbers.is_empty() {
            let set: Vec<String> = numbers.keys().map(|k| k.to_string()).collect();
            o.add(format!(
                "descfields\t{st}\t{b:?}\t{}\t{name}\t{state}\tdwords computed with: {}",
                if sampler { "sampler" } else { "view" },
                set.join(",")
            ));
        }
        if !leaf && !twin && !res.lane_copied.contains(site) {
            let dwords: Vec<String> = numbers
                .iter()
                .map(|(k, by)| format!("{k}:{}", by.iter().copied().collect::<Vec<_>>().join("/")))
                .collect();
            o.exc.push((
                "descriptor_load_with_no_descriptor_use".into(),
                format!(
                    "{name} at {:#x} from {b:?} offset {}{}: dwords read [{}]",
                    inst.machine.offset,
                    a.offset,
                    if a.dynamic.is_some() {
                        " + computed"
                    } else {
                        ""
                    },
                    dwords.join(", ")
                ),
            ));
        }
    }

    // Sizes for the per-draw cost.
    let mut recs: BTreeSet<(u8, u32, bool)> = BTreeSet::new();
    let mut root_views: BTreeSet<usize> = BTreeSet::new();
    let mut pick_values: BTreeSet<Value> = BTreeSet::new();
    let (mut pick_offsets, mut spick_offsets) = (BTreeSet::new(), BTreeSet::new());
    for (site, a) in &res.scalar {
        match base(a, layout) {
            Base::Table if a.dynamic.is_none() => {
                let sampler = sampler_sites.contains(site);
                recs.insert((
                    layout[a.param].slot,
                    a.offset / if sampler { 16 } else { 32 },
                    sampler,
                ));
            }
            // (The title's samplers: read from the sampler heap itself at fixed places.)
            Base::SamplerHeap if a.dynamic.is_none() => {
                recs.insert((255, a.offset / 16, true));
            }
            Base::Heap => {
                pick_offsets.insert(inst_at(*site).machine.offset);
                if let Some(v) = a.dynamic {
                    pick_values.insert(v);
                }
            }
            Base::SamplerHeap => {
                spick_offsets.insert(inst_at(*site).machine.offset);
            }
            Base::RootView => {
                root_views.insert(a.param);
            }
            _ => {}
        }
    }
    for d in &res.descriptors {
        for l in d.source.leaves() {
            if let Source::Built { address, .. } = l
                && base(address, layout) == Base::RootView
            {
                root_views.insert(address.param);
            }
        }
    }
    o.view_records = recs.iter().filter(|r| !r.2).count() as u32;
    o.sampler_records = recs.iter().filter(|r| r.2).count() as u32;
    o.tables = recs
        .iter()
        .filter(|r| !r.2)
        .map(|r| r.0)
        .collect::<BTreeSet<_>>()
        .len() as u32;
    o.pick_sites = pick_offsets.len() as u32;
    o.spick_sites = spick_offsets.len() as u32;
    o.root_views = root_views.len() as u32;
    o.pick_values = pick_values.len() as u32;

    // Where each heap pick's index comes from (victory-shader's own analysis).
    if o.pick_sites != 0
        && let Ok(picks) = resource::heap_picks(&p, layout, native.stage, stt.as_ref().ok())
    {
        let mut seen_pick: HashSet<usize> = HashSet::new();
        for pick in picks {
            if !seen_pick.insert(inst_at(pick.site).machine.offset) {
                continue;
            }
            let from = match pick.index {
                resource::PickIndex::Fixed => "fixed",
                resource::PickIndex::RootConstant { .. } => "a root constant",
                resource::PickIndex::TableConstantBuffer { .. } => "a constant buffer field",
                resource::PickIndex::Computed(_) => {
                    "computed from root constants and table buffers"
                }
                resource::PickIndex::Gpu => "GPU data",
            };
            o.add(format!("pickindex\t{st}\t{from}\tdwords={}", pick.dwords));
        }
    }
    Ok(())
}

/// A refusal without its code offset (reasons group).
fn why(e: &str) -> String {
    match e.split_once(" at 0x") {
        Some((head, tail)) => format!("{head}{}", tail.split_once(':').map_or("", |x| x.1)),
        None => e.to_owned(),
    }
}

fn count(t: &str, pat: &str) -> usize {
    t.matches(pat).count()
}

/// The translator's source for the program, as text.
fn scan(src: &str, st: &str, o: &mut Out) {
    let mut temps: HashMap<String, String> = HashMap::new();
    for line in src.lines() {
        let t = line.trim_start();
        if t.starts_with("#define")
            || t.starts_with("static inline")
            || t.starts_with("typedef")
            || t.starts_with("struct ")
            || t.starts_with("//")
            || t.starts_with("template")
        {
            continue;
        }
        let mut rest = t;
        while let Some(at) = rest.find("_TEX(") {
            let after = &rest[at + 5..];
            let alias = after.split(',').next().unwrap_or("").trim().to_owned();
            let mut depth = 1;
            let mut end = None;
            for (i, ch) in after.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let Some(end) = end else { break };
            let tail = &after[end + 1..];
            if let Some(m) = tail.strip_prefix('.') {
                let method: String = m
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                o.add(format!("e.tex\t{st}\t{alias}\t{method}"));
            } else if tail.starts_with(';') && t.starts_with(&alias) {
                let name = t[alias.len()..]
                    .trim_start()
                    .split(' ')
                    .next()
                    .unwrap_or("")
                    .to_owned();
                temps.insert(name, alias.clone());
                o.add(format!("e.tex\t{st}\t{alias}\tsize_query"));
            } else {
                o.add(format!("e.tex\t{st}\t{alias}\tother_form"));
            }
            rest = tail;
        }
        if let Some(at) = t.find("is_null_texture(") {
            let name: String = t[at + 16..].chars().take_while(|c| *c != ')').collect();
            let alias = temps.get(&name).cloned().unwrap_or_else(|| "?".into());
            for what in [
                "get_width",
                "get_height",
                "get_depth",
                "get_array_size",
                "get_num_mip_levels",
                "get_num_samples",
            ] {
                if t.contains(&format!("{name}.{what}(")) {
                    o.add(format!("e.size\t{st}\t{alias}\t{what}"));
                }
            }
        }
        o.add_n(
            format!("e.buf\t{st}\tview picked by heap index (_BUF)"),
            count(t, "_BUF("),
        );
        o.add_n(
            format!("e.buf\t{st}\tdword load, checked"),
            count(t, "_ldc("),
        );
        o.add_n(
            format!("e.buf\t{st}\tdword load, unchecked"),
            count(t, "_ld("),
        );
        o.add_n(
            format!("e.buf\t{st}\tdword store, checked"),
            count(t, "_stc("),
        );
        o.add_n(
            format!("e.buf\t{st}\tdword store, unchecked"),
            count(t, "_st("),
        );
        o.add_n(
            format!("e.buf\t{st}\tatomic on buffer memory"),
            count(t, "reinterpret_cast<device atomic_"),
        );
        o.add_n(
            format!("e.smp\t{st}\tsampler from the sampler heap (_SMP)"),
            count(t, "_SMP("),
        );
        o.add_n(
            format!("e.smp\t{st}\timmediate sampler"),
            count(t, "_ab.ss["),
        );
        // The side buffer (root SRV 255): one dword a line is a slot's stride word, two a
        // view's address.
        let side = count(t, "_ab.sv255") + count(t, "_ab.st255->p");
        if side == 1 {
            o.add(format!(
                "e.side\t{st}\tSLOT_STRIDES word (stride, integer flags)"
            ));
        } else if side >= 2 {
            o.add(format!("e.side\t{st}\tVIEW_ADDRESSES pair"));
        }
        o.add_n(
            format!("e.side\t{st}\tSLOT_MEMORY directory read"),
            count(t, "_ab.sv254") + count(t, "_ab.st254->p"),
        );
        // A buffer's size asked: `uint(<length>)` outside a checked access.
        let mut from = 0;
        while let Some(at) = t[from..].find("->meta)") {
            let upto = from + at;
            let head = &t[..upto];
            let start = head
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                .map_or(0, |i| i + 1);
            if head[..start].ends_with("uint(") {
                let structured = t[upto + 7..].starts_with(" / ");
                let what = if head[start..].starts_with("_ab.") {
                    "a root view bound as a table"
                } else {
                    "a view in the heap (a table's entry or a pick)"
                };
                o.add(format!(
                    "e.bufsize\t{st}\t{what}\t{}",
                    if structured {
                        "bytes / a fixed stride"
                    } else {
                        "bytes"
                    }
                ));
            }
            from = upto + 7;
        }
    }
}

fn em(container: &[u8], st: &str, o: &mut Out) -> Result<(), String> {
    use victory_shader::emit::{MslConfig, translate_msl};
    let compute = st == "compute";
    let config = MslConfig {
        bounds_check: compute,
        position_invariant: !compute,
        ..MslConfig::default()
    };
    let (host, out) = translate_msl(container, &config).map_err(|e| why(&e.to_string()))?;
    use victory_shader::emit::{
        SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, USER_DISPATCH_THREADS_X, USER_MEMORY_BASE,
        USER_MEMORY_PAGE0, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    };
    let mut words: BTreeSet<String> = BTreeSet::new();
    for u in &host.user_data {
        let what = match u.root {
            RootType::Other(c) if c == USER_VIEW_ADDRESS || c == USER_VIEW_ADDRESS + 1 => {
                "USER_VIEW_ADDRESS (a table view's title address)".to_owned()
            }
            RootType::Other(c) if c == USER_ROOT_ADDRESS || c == USER_ROOT_ADDRESS + 1 => {
                "USER_ROOT_ADDRESS (a root view's title address)".to_owned()
            }
            RootType::Other(USER_VIEW_BIAS) => {
                "USER_VIEW_BIAS (a root UAV's bytes before its address)".to_owned()
            }
            RootType::Other(USER_MEMORY_BASE) => "USER_MEMORY_BASE".to_owned(),
            RootType::Other(USER_MEMORY_PAGE0) => "USER_MEMORY_PAGE0".to_owned(),
            RootType::Other(USER_DISPATCH_THREADS_X) => "USER_DISPATCH_THREADS_X".to_owned(),
            RootType::Other(c) => format!("other host word {c:#x}"),
            r => format!("title: {r:?}"),
        };
        o.add(format!("e.userword\t{st}\t{what}"));
        words.insert(what);
    }
    for w in words {
        o.add(format!("e.userword_programs\t{st}\t{w}"));
    }
    for &s in &host.root_srvs {
        let what = if s == SLOT_STRIDES {
            "SLOT_STRIDES (255)"
        } else if s == SLOT_MEMORY {
            "SLOT_MEMORY (254)"
        } else {
            "a title root SRV"
        };
        o.add(format!("e.root\t{st}\tSRV\t{what}"));
    }
    for &s in &host.root_uavs {
        let what = if s == SLOT_FAULTS {
            "SLOT_FAULTS (253)"
        } else {
            "a title root UAV"
        };
        o.add(format!("e.root\t{st}\tUAV\t{what}"));
    }
    o.add_n(
        format!("e.root\t{st}\tCBV\ta title root CBV"),
        host.root_cbvs.len(),
    );
    scan(&out.source, st, o);
    Ok(())
}

struct Agg {
    events: u64,
    programs: u32,
    examples: Vec<String>,
}

pub fn main() {
    let mut capture = None;
    let mut out = None;
    let mut names_path = None;
    let mut only = None;
    let mut limit = usize::MAX;
    let mut emit = true;
    let mut jobs = 3usize;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--g2" => {}
            "--out" => out = it.next().map(PathBuf::from),
            "--names" => names_path = it.next().map(PathBuf::from),
            "--only" => only = it.next(),
            "--limit" => limit = it.next().and_then(|v| v.parse().ok()).unwrap_or(limit),
            "--no-emit" => emit = false,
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
    let (Some(capture), Some(out)) = (capture, out) else {
        eprintln!(
            "usage: xsm-tables --g2 <capture dir> --out <dir> [--jobs <n>] [--names <tsv>] [--no-emit] [--only <hash prefix>] [--limit <n>]"
        );
        std::process::exit(2);
    };
    // (As the game on Apple GPUs: `shader-metal/src/lib.rs` `with_cache`.)
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_doubles(false);
    let names: HashMap<String, String> = names_path
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| {
            text.lines()
                .filter_map(|l| {
                    let mut f = l.split('\t');
                    let (_, hash, name) = (f.next()?, f.next()?, f.next()?);
                    (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default();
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
    if let Some(only) = &only {
        files.retain(|f| f.0.starts_with(only.as_str()));
    }
    files.truncate(limit);
    eprintln!(
        "{} containers, {jobs} jobs, emitted source {}",
        files.len(),
        if emit { "scanned" } else { "not made" }
    );
    // (The panics of one container's analysis are counted, not printed.)
    std::panic::set_hook(Box::new(|_| {}));
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<(usize, Out)>> = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|s| {
        for _ in 0..jobs {
            // (deep recursion in the structured emitter on long programs, as `xsm-msl`)
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((_, stage, path)) = files.get(i) else {
                            break;
                        };
                        let bytes = std::fs::read(path).unwrap_or_default();
                        let mut o = Out::default();
                        o.hw = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            hw(&bytes, stage, &mut o)
                        })) {
                            Ok(Ok(())) => "ok".into(),
                            Ok(Err(e)) => why(&e),
                            Err(_) => "panicked".into(),
                        };
                        if emit {
                            o.em =
                                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    em(&bytes, stage, &mut o)
                                })) {
                                    Ok(Ok(())) => "ok".into(),
                                    Ok(Err(e)) => e,
                                    Err(_) => "panicked".into(),
                                };
                        }
                        if (i + 1) % 1000 == 0 {
                            eprintln!("{} done", i + 1);
                        }
                        rows.lock().unwrap().push((i, o));
                    }
                })
                .expect("a thread");
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);

    let mut agg: BTreeMap<String, Agg> = BTreeMap::new();
    let mut programs = String::from(
        "hash\tstage\tname\thw\tem\tview_records\tsampler_records\ttables\troot_views\tused_table_entries\tpick_sites\tpick_values\tsampler_pick_sites\n",
    );
    let mut exceptions = String::from("hash\tstage\tname\tkind\tdetail\n");
    let mut by_program = String::from("hash\tstage\tname\tcount\tkey\n");
    const BY_PROGRAM: [&str; 13] = [
        "descfields\t",
        "typed\t",
        "bufatomic\t",
        "texdetail\t",
        "write_not_through_table\t",
        "e.side\t",
        "e.userword_programs\t",
        "e.bufsize\t",
        "e.size\t",
        "byaddress\t",
        "e.root\t",
        "pick\t",
        "pickindex\t",
    ];
    for (i, o) in &rows {
        let (hash, stage, _) = &files[*i];
        let name = names.get(hash).map_or("", |n| n.as_str());
        let _ = writeln!(
            programs,
            "{hash}\t{stage}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            o.hw,
            o.em,
            o.view_records,
            o.sampler_records,
            o.tables,
            o.root_views,
            o.used_table_entries,
            o.pick_sites,
            o.pick_values,
            o.spick_sites
        );
        for (kind, detail) in &o.exc {
            let _ = writeln!(exceptions, "{hash}\t{stage}\t{name}\t{kind}\t{detail}");
        }
        let status = [
            format!("status\t{stage}\thw\t{}", o.hw),
            format!(
                "status\t{stage}\tem\t{}",
                if o.em.is_empty() { "not made" } else { &o.em }
            ),
        ];
        for (key, n) in
            o.ev.iter()
                .map(|(k, n)| (k, *n))
                .chain(status.iter().map(|k| (k, 1)))
        {
            let a = agg.entry(key.clone()).or_insert(Agg {
                events: 0,
                programs: 0,
                examples: Vec::new(),
            });
            a.events += u64::from(n);
            a.programs += 1;
            if a.examples.len() < 4 {
                a.examples.push(hash.clone());
            }
            if BY_PROGRAM.iter().any(|p| key.starts_with(p)) || key.contains("_Tb") {
                let _ = writeln!(
                    by_program,
                    "{hash}\t{stage}\t{name}\t{n}\t{}",
                    key.replace('\t', " | ")
                );
            }
        }
    }
    let mut events = String::from("events\tprograms\texamples\tkey...\n");
    for (key, a) in &agg {
        let _ = writeln!(
            events,
            "{}\t{}\t{}\t{key}",
            a.events,
            a.programs,
            a.examples.join(",")
        );
    }
    let _ = std::fs::create_dir_all(&out);
    for (name, text) in [
        ("g2-events.tsv", &events),
        ("g2-programs.tsv", &programs),
        ("g2-exceptions.tsv", &exceptions),
        ("g2-by-program.tsv", &by_program),
    ] {
        if let Err(e) = std::fs::write(out.join(name), text) {
            eprintln!("{name}: {e}");
        }
    }
    let failed = |f: fn(&Out) -> &str| rows.iter().filter(|r| f(&r.1) != "ok").count();
    println!(
        "{} containers; console-code analysis failed for {}, emitted source not made for {}; {} keys, {} exception rows -> {}",
        rows.len(),
        failed(|o| &o.hw),
        failed(|o| &o.em),
        agg.len(),
        exceptions.lines().count() - 1,
        out.display()
    );
}
