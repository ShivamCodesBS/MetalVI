//! A translated program as Metal's intermediate form (AIR), written as LLVM text for the
//! Metal toolchain's `air-as` (`XH_SHADER_BACKEND=air`).
//!
//! The lowered module is LLVM-shaped already (it is what `finish` writes as DXIL), so it is
//! printed block for block and value for value: the same branches, the same phis. Only the
//! `dx.op` calls change, each into the AIR call or the few instructions Apple's Metal
//! Shader Converter makes of it, and the function gets AIR's description of its arguments.
//! Nothing restructures the control flow, which is the point: the same program printed as
//! Metal Shading Language source (`msl.rs`) came back from Apple's source compiler with
//! five times the merges and a switch in its loops, and ran its compute passes in 118 ms a
//! frame where the converter's ran in 65 (run pm4 against gm_native9).
//!
//! Everything here is copied from something Apple's tools printed, not from a description:
//! the calls, their attributes and the argument metadata from the converter's output for
//! 400 of the title's shaders (`analysis/shaders/msl/airref`) and, for what those do not
//! use, from the `metal` compiler's `-S -emit-llvm` of source written for the purpose.
//! The bindings are the converter's (`msl.rs` describes them).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use super::bitcode::{Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V, pred};
use super::container::SigElement;
use super::msl::{
    Handle, MSL_ENTRY, MSL_ENTRY_DIRECT, MslConfig, MslOutput, Source, Stage, comp_type, direct,
    user_name,
};
use super::shader::{
    ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, Shader, USER_DATA_SPACE,
};

type R<T> = Result<T, &'static str>;

/// Attribute groups of the declarations, as the converter and the compiler give them.
const PURE: u8 = 0; // nounwind readnone
const READS: u8 = 1; // argmemonly nounwind readonly
const WAVE: u8 = 2; // convergent nounwind
const SAMPLES: u8 = 3; // argmemonly convergent nounwind readonly
const PLAIN: u8 = 4; // nounwind
const WRITES: u8 = 5; // argmemonly nounwind writeonly
const MEMORY: u8 = 6; // argmemonly nounwind
const NONE: u8 = 7;

/// Packed stage-interface slot for `kind == 0` elements (vertex/mesh outputs and
/// fragment inputs). Elements sharing a register `row` with uniform component class
/// (all float or all integer) and 16-bit flag (`half`) pack into one `user(row{r})`
/// slot spanning `0..cols` (`cols = max(e.col + e.cols)`). Mixed-class rows or
/// rowless elements remain unmerged as `user({user_name(e)})`.
#[derive(Clone)]
struct StageSlot {
    name: String,
    scalar: &'static str,
    ty: String,
    type_name: String,
    cols: usize,
    half: bool,
    is_float: bool,
    is_signed: bool,
    interp: u8,
    /// `(element_id, slot_col_offset)` for each member element.
    members: Vec<(usize, usize)>,
}

/// Whether a buffer access to several dwords in a row is checked once ([`Em::dwords`]);
/// `VICTORY_AIR_LOADS=0`: each dword on its own, the form before.
fn merged_loads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AIR_LOADS").is_none_or(|v| v != "0"))
}

/// Direct bind: whether a view at a fixed place of a root table that a loop reads is
/// resolved before the loop ([`Em::before_loop`]). `VICTORY_DIRECT_HOIST=0`: where it is
/// read, as a pick is.
fn hoist_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_HOIST").is_none_or(|v| v != "0"))
}

/// Whether a checked buffer LOAD selects its value instead of its address
/// ([`Em::dwords_load`]); `VICTORY_AIR_CLAMP_LOADS=1`. Off: the form before, byte for byte.
fn clamp_loads() -> bool {
    clamp_level() != 0
}

/// `VICTORY_AIR_CLAMP_LOADS`: 0 (unset) the form before; 1 [`Em::dwords_load`]; 2 the same, and
/// every load of the argument buffer, of a heap entry or of a table entry (constant memory, which
/// nothing in a dispatch writes) tagged `!invariant.load`, so that the optimiser computes a
/// view's address, length and null choice once where it can instead of once an access; and a
/// zero-wins product of a value with itself a plain product (`lower.rs` `legacy_mul`: exact).
pub(super) fn clamp_level() -> u8 {
    // (the host's choice for this program first: `lower.rs` `with_load_form`)
    if let Some((level, _)) = super::lower::load_form() {
        return level;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(
        || match std::env::var("VICTORY_AIR_CLAMP_LOADS").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        },
    )
}

/// Ablation switches for timing ceilings only (`HANDOFF-TRANSLATOR.md` gate 1), WRONG on purpose.
/// `VICTORY_ABL_CB=1`: constant-buffer loads marked `!invariant.load` (the optimiser may merge
/// and hoist them across stores). `VICTORY_ABL_SYNC=1`: no group barriers, and read-modify-writes
/// of group memory as plain loads and stores.
fn ablate_air(which: &str) -> bool {
    static CB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = |v: Option<std::ffi::OsString>| v.is_some_and(|v| v == "1");
    match which {
        "cb" => *CB.get_or_init(|| on(std::env::var_os("VICTORY_ABL_CB"))),
        "sync" => *SYNC.get_or_init(|| on(std::env::var_os("VICTORY_ABL_SYNC"))),
        _ => false,
    }
}

fn slot_types(
    is_float: bool,
    is_signed: bool,
    half: bool,
    cols: usize,
) -> (&'static str, String, String) {
    let (scalar, base) = match (is_float, half) {
        (true, false) => ("float", "float"),
        (true, true) => ("half", "half"),
        (false, false) => ("i32", if is_signed { "int" } else { "uint" }),
        (false, true) => ("i16", if is_signed { "short" } else { "ushort" }),
    };
    let n = cols.clamp(1, 4);
    let ty = if n == 1 {
        scalar.to_owned()
    } else {
        format!("<{n} x {scalar}>")
    };
    let type_name = if n == 1 {
        base.to_owned()
    } else {
        format!("{base}{n}")
    };
    (scalar, ty, type_name)
}

fn pack_stage_slots(
    elements: &[SigElement],
    filter_used: bool,
) -> (Vec<StageSlot>, HashMap<usize, (usize, usize)>) {
    let mut slots: Vec<StageSlot> = Vec::new();
    let mut map: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut by_row: BTreeMap<u32, Vec<(usize, &SigElement)>> = BTreeMap::new();
    let mut ungrouped: Vec<(usize, &SigElement)> = Vec::new();
    for (id, e) in elements.iter().enumerate() {
        if e.kind != 0 || (filter_used && e.usage == 0) {
            continue;
        }
        match e.row {
            Some(r) => by_row.entry(r).or_default().push((id, e)),
            None => ungrouped.push((id, e)),
        }
    }
    let push_single = |slots: &mut Vec<StageSlot>,
                       map: &mut HashMap<usize, (usize, usize)>,
                       id: usize,
                       e: &SigElement| {
        let is_float = e.comp == 9;
        let is_signed = e.comp == 4;
        let cols = usize::from(e.cols.clamp(1, 4));
        let (scalar, ty, type_name) = slot_types(is_float, is_signed, e.half, cols);
        let slot_idx = slots.len();
        slots.push(StageSlot {
            name: user_name(e),
            scalar,
            ty,
            type_name,
            cols,
            half: e.half,
            is_float,
            is_signed,
            interp: e.interp,
            members: vec![(id, 0)],
        });
        map.insert(id, (slot_idx, 0));
    };
    for (r, es) in by_row {
        let first_float = es[0].1.comp == 9;
        let first_half = es[0].1.half;
        let uniform = es
            .iter()
            .all(|(_, e)| (e.comp == 9) == first_float && e.half == first_half);
        if uniform {
            let is_signed = !first_float && es.iter().any(|(_, e)| e.comp == 4);
            let cols = es
                .iter()
                .map(|(_, e)| usize::from(e.col) + usize::from(e.cols.clamp(1, 4)))
                .max()
                .unwrap_or(1)
                .clamp(1, 4);
            let interp = if !first_float {
                1
            } else {
                es.iter()
                    .map(|(_, e)| e.interp)
                    .find(|&m| m != 0)
                    .unwrap_or(2)
            };
            let (scalar, ty, type_name) = slot_types(first_float, is_signed, first_half, cols);
            let slot_idx = slots.len();
            let mut members = Vec::with_capacity(es.len());
            for (id, e) in es {
                let col_off = usize::from(e.col).min(3);
                members.push((id, col_off));
                map.insert(id, (slot_idx, col_off));
            }
            slots.push(StageSlot {
                name: format!("row{r}"),
                scalar,
                ty,
                type_name,
                cols,
                half: first_half,
                is_float: first_float,
                is_signed,
                interp,
                members,
            });
        } else {
            for (id, e) in es {
                push_single(&mut slots, &mut map, id, e);
            }
        }
    }
    for (id, e) in ungrouped {
        push_single(&mut slots, &mut map, id, e);
    }
    (slots, map)
}

/// Order mesh output slots by alignment descending, then byte size descending
/// (`float4`/`uint4` -> `float2`/`half4` -> `float3` -> `float`/`uint`/`half2` -> `half3`/`half`).
/// Metal lays out `air.mesh_vertex_data` / `air.mesh_primitive_data` in declaration
/// order with natural vector alignment padding; sorting eliminates inter-slot padding
/// so 128-vertex mesh shaders fit within Metal's 32 KiB total mesh output limit
/// without changing any `user(...)` name, type, or precision.
fn sort_mesh_slots(slots: &mut [StageSlot], map: &mut HashMap<usize, (usize, usize)>) {
    fn layout_key(s: &StageSlot) -> (usize, usize) {
        let elem = if s.half { 2 } else { 4 };
        // In Metal AIR mesh records, 4-comp aligns to 4*elem (16/8), 2-comp to 2*elem (8/4),
        // and 3-comp / 1-comp to elem (4/2) with no trailing padding between consecutive vec3s.
        let align = if s.cols == 3 { elem } else { elem * s.cols };
        let size = elem * s.cols;
        (align, size)
    }
    slots.sort_by(|a, b| layout_key(b).cmp(&layout_key(a)));
    for (slot_idx, slot) in slots.iter().enumerate() {
        for &(elem_id, col_off) in &slot.members {
            map.insert(elem_id, (slot_idx, col_off));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeshPending {
    /// Packed `kind == 0` stage slot (`primitive`, `slot_idx`).
    Slot(bool, usize),
    /// System-value output (`primitive`, `element_id`).
    Sys(bool, usize),
}

struct Em<'a> {
    s: &'a Shader,
    m: &'a Module,
    cfg: MslConfig,
    stage: Stage,
    live: Vec<bool>,
    reached: Vec<bool>,
    /// Reachable blocks in reverse postorder (dominator-first, so `mesh_dom_comp` sees every dominator).
    order: Vec<usize>,
    /// Per block: its predecessors, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (for carrying mesh packed-slot components across branches).
    idom: Vec<usize>,
    handles: HashMap<u32, Handle>,
    /// An instruction that is another value under a new name.
    alias: HashMap<u32, String>,
    /// The members of an aggregate result that something reads.
    members: HashMap<u32, u8>,
    /// The instructions of the block being written.
    out: String,
    /// The entry block's instructions (arguments unpacked) and stack slots.
    entry: String,
    tmp: u32,
    declares: BTreeMap<String, (String, u8)>,
    types: BTreeSet<String>,
    /// Byte offsets in the argument buffer.
    root: HashMap<(u32, u8), u32>,
    samplers_at: u32,
    top: Vec<(u32, u32, u32, u32, u64, &'static str)>,
    /// Packed `kind == 0` stage interface slots & element-to-slot maps.
    vtx_out_slots: Vec<StageSlot>,
    vtx_out_map: HashMap<usize, (usize, usize)>,
    prim_out_slots: Vec<StageSlot>,
    prim_out_map: HashMap<usize, (usize, usize)>,
    frag_in_slots: Vec<StageSlot>,
    frag_in_map: HashMap<usize, (usize, usize)>,
    /// Output components stored: per (primitive?, element, column), per block the value
    /// last stored there.
    stores: HashMap<(bool, usize, usize), HashMap<usize, String>>,
    /// Phis made for outputs, per block.
    out_phis: Vec<Vec<String>>,
    out_memo: HashMap<(bool, usize, usize, usize), String>,
    /// A mesh stage's stores of the block not yet handed to the mesh.
    pending: Vec<(MeshPending, String, [Option<String>; 4])>,
    /// Per block, packed mesh slot components stored for `(primitive, slot_idx, index)`.
    mesh_written: Vec<HashMap<(bool, usize, String), [Option<String>; 4]>>,
    discards: bool,
    uses_lane: bool,
    /// The block being written.
    cur_block: usize,
    /// Per block, the header of the outermost loop it lies in (itself for a header).
    outer_loop: Vec<Option<usize>>,
    /// Per block, instructions put at its end by a block it dominates ([`Em::before_loop`]).
    tails: Vec<String>,
    /// Direct bind: the views at fixed places of root tables that a loop reads, resolved
    /// before the loop ([`Em::before_loop`]): by the block they are resolved in, the
    /// user-data dword's offset and the constant.
    direct_buffers: HashMap<(usize, u32, u32), (String, Option<String>)>,
    /// The same for textures, by kind and type as well: the entry's address, the texture.
    direct_textures: HashMap<(usize, u32, u32, u32, String), (String, String)>,
}

pub(super) fn emit(s: &Shader, cfg: &MslConfig) -> R<MslOutput> {
    if s.geometry.is_some() {
        return Err("a geometry stage, which Metal does not have");
    }
    let host_wave = super::lower::host_max_wave();
    if host_wave != 0 && s.wave_size.is_some_and(|lanes| lanes > host_wave) {
        return Err("a wave of more lanes than the host's");
    }
    let stage = if s.mesh.is_some() {
        Stage::Mesh
    } else if s.threads.is_some() {
        Stage::Compute
    } else if s.pixel {
        Stage::Fragment
    } else {
        Stage::Vertex
    };
    let m = &s.m;
    if m.blocks.is_empty() {
        return Err("a program without code");
    }
    let live = m.live();
    for (i, inst) in m.insts.iter().enumerate() {
        if live[i] && matches!(m.types[inst.ty.0 as usize], TypeDef::Double) {
            return Err("64-bit floats, which Metal does not have");
        }
    }
    let tree = m.dominator_tree();
    let mut reached = vec![false; m.blocks.len()];
    for &b in &tree.order {
        reached[b] = true;
    }
    let (mut vtx_out_slots, mut vtx_out_map) = match stage {
        Stage::Vertex | Stage::Mesh => pack_stage_slots(&s.outputs, false),
        _ => (Vec::new(), HashMap::new()),
    };
    let (mut prim_out_slots, mut prim_out_map) = match stage {
        Stage::Mesh => pack_stage_slots(&s.prims, false),
        _ => (Vec::new(), HashMap::new()),
    };
    if stage == Stage::Mesh {
        sort_mesh_slots(&mut vtx_out_slots, &mut vtx_out_map);
        sort_mesh_slots(&mut prim_out_slots, &mut prim_out_map);
    }
    let (frag_in_slots, frag_in_map) = match stage {
        Stage::Fragment => pack_stage_slots(&s.inputs, true),
        _ => (Vec::new(), HashMap::new()),
    };
    let mut e = Em {
        s,
        m,
        cfg: *cfg,
        stage,
        live,
        reached,
        order: tree.order,
        preds: tree.preds,
        idom: tree.idom,
        handles: HashMap::new(),
        alias: HashMap::new(),
        members: HashMap::new(),
        out: String::new(),
        entry: String::new(),
        tmp: 0,
        declares: BTreeMap::new(),
        types: BTreeSet::new(),
        root: HashMap::new(),
        samplers_at: 0,
        top: Vec::new(),
        vtx_out_slots,
        vtx_out_map,
        prim_out_slots,
        prim_out_map,
        frag_in_slots,
        frag_in_map,
        stores: HashMap::new(),
        out_phis: vec![Vec::new(); m.blocks.len()],
        out_memo: HashMap::new(),
        pending: Vec::new(),
        mesh_written: vec![HashMap::new(); m.blocks.len()],
        discards: false,
        uses_lane: false,
        cur_block: 0,
        outer_loop: Vec::new(),
        tails: vec![String::new(); m.blocks.len()],
        direct_buffers: HashMap::new(),
        direct_textures: HashMap::new(),
    };
    e.outer_loop = e.outermost_loops();
    e.layout();
    e.prepare()?;
    e.write()
}

/// A float as LLVM writes one: the bits of the double of the same value.
fn float(bits: u32) -> String {
    format!("0x{:016X}", f64::from(f32::from_bits(bits)).to_bits())
}

/// The LLVM type of a signature element's components and of the element.
fn sig_types(e: &SigElement) -> (&'static str, String, String) {
    let (scalar, name) = match comp_type(e) {
        "float" => ("float", "float"),
        "int" => ("i32", "int"),
        _ => ("i32", "uint"),
    };
    let cols = e.cols.clamp(1, 4);
    if cols == 1 {
        (scalar, scalar.to_owned(), name.to_owned())
    } else {
        (
            scalar,
            format!("<{cols} x {scalar}>"),
            format!("{name}{cols}"),
        )
    }
}

impl<'a> Em<'a> {
    fn tdef(&self, t: Ty) -> &TypeDef {
        &self.m.types[t.0 as usize]
    }

    fn tname(&self, t: Ty) -> R<&'static str> {
        Ok(match self.tdef(t) {
            TypeDef::Float => "float",
            TypeDef::Int(1) => "i1",
            TypeDef::Int(8) => "i8",
            TypeDef::Int(16) => "i16",
            TypeDef::Int(32) => "i32",
            TypeDef::Int(64) => "i64",
            TypeDef::Void => "void",
            _ => return Err("a value of a type the AIR emitter does not print"),
        })
    }

    fn vt(&self, v: V) -> R<&'static str> {
        self.tname(self.m.type_of(v))
    }

    fn is_float(&self, v: V) -> bool {
        matches!(self.tdef(self.m.type_of(v)), TypeDef::Float)
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.m.consts[c as usize].1, Const::Undef))
    }

    fn val(&self, v: V) -> String {
        match v {
            V::Inst(i) => self
                .alias
                .get(&i)
                .cloned()
                .unwrap_or_else(|| format!("%v{i}")),
            V::Const(c) => {
                let (ty, c) = &self.m.consts[c as usize];
                match (c, self.tdef(*ty)) {
                    (Const::Int(x), TypeDef::Int(1)) => {
                        if *x != 0 { "true" } else { "false" }.to_owned()
                    }
                    (Const::Int(x), TypeDef::Int(8)) => format!("{}", *x as i8),
                    (Const::Int(x), TypeDef::Int(16)) => format!("{}", *x as i16),
                    (Const::Int(x), TypeDef::Int(64)) => format!("{x}"),
                    (Const::Int(x), _) => format!("{}", *x as i32),
                    (Const::Float(bits), _) => float(*bits),
                    _ => "undef".to_owned(),
                }
            }
            V::Global(g) => format!("@g{g}"),
            V::Func(_) => "undef".to_owned(),
        }
    }

    /// `v` with its type in front.
    fn tv(&self, v: V) -> R<String> {
        Ok(format!("{} {}", self.vt(v)?, self.val(v)))
    }

    /// `v` as an i32 (its bits, if it is a float).
    fn bits(&mut self, v: V) -> R<String> {
        if self.is_float(v) {
            if self.is_undef(v) {
                return Ok("0".to_owned());
            }
            let x = self.val(v);
            Ok(self.ins(&format!("bitcast float {x} to i32")))
        } else if self.is_undef(v) {
            Ok("0".to_owned())
        } else {
            Ok(self.val(v))
        }
    }

    /// `v` as a float (from its bits, if it is an integer).
    fn as_float(&mut self, v: V) -> String {
        if self.is_undef(v) {
            return float(0);
        }
        let x = self.val(v);
        if self.is_float(v) {
            x
        } else {
            self.ins(&format!("bitcast i32 {x} to float"))
        }
    }

    fn fresh(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }

    /// Writes `%tN = <text>` and gives the name.
    fn ins(&mut self, text: &str) -> String {
        let name = self.fresh();
        let _ = writeln!(self.out, "  {name} = {text}");
        name
    }

    fn line(&mut self, text: &str) {
        let _ = writeln!(self.out, "  {text}");
    }

    /// Declares `name` (its return type, parameters, attribute group) and gives `@name`.
    fn declare(&mut self, name: &str, ret: &str, params: &str, attrs: u8) -> String {
        self.declares
            .entry(name.to_owned())
            .or_insert_with(|| (format!("declare {ret} @{name}({params})"), attrs));
        format!("@{name}")
    }

    fn aggregate(&self, v: V) -> Option<Vec<i64>> {
        let V::Const(c) = v else { return None };
        let Const::Aggregate(elems) = &self.m.consts[c as usize].1 else {
            return None;
        };
        elems
            .iter()
            .map(|&id| self.m.int_value(V::Const(id)))
            .collect()
    }

    fn handle(&mut self, v: V) -> R<Handle> {
        let V::Inst(i) = v else {
            return Err("a resource handle that is not made by the program");
        };
        if let Some(h) = self.handles.get(&i) {
            return Ok(*h);
        }
        let Op::Call(f, args) = &self.m.insts[i as usize].op else {
            return Err(
                "a resource handle chosen at run time, which the AIR emitter does not print",
            );
        };
        let h = match self.m.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let base = self.handle(args[1])?;
                let props = self
                    .aggregate(args[2])
                    .ok_or("resource properties that are not constant")?;
                Handle {
                    source: base.source,
                    props0: props.first().copied().unwrap_or(0) as u32,
                    props1: props.get(1).copied().unwrap_or(0) as u32,
                }
            }
            "dx.op.createHandleFromHeap" => Handle {
                source: Source::Heap {
                    index: args[1],
                    sampler: self.m.int_value(args[2]).unwrap_or(0) != 0,
                },
                props0: 0,
                props1: 0,
            },
            "dx.op.createHandleFromBinding" => {
                let bind = self
                    .aggregate(args[1])
                    .ok_or("a resource binding that is not constant")?;
                if bind.len() < 4 {
                    return Err("a resource binding of an unknown shape");
                }
                let (register, space, class) =
                    (bind[0] as u32, bind[2] as u32, bind[3] as u32 & 0xff);
                let source = match (class, space) {
                    (2, USER_DATA_SPACE) if register == 0 => Source::UserData,
                    (2, ROOT_CBV_SPACE) => Source::RootCbv(register as u8),
                    (0, ROOT_CBV_SPACE) => Source::RootSrv(register as u8),
                    (1, ROOT_CBV_SPACE) => Source::RootUav(register as u8),
                    (3, SAMPLER_SPACE) => Source::StaticSampler(register),
                    _ => return Err("a resource binding the AIR emitter does not know"),
                };
                Handle {
                    source,
                    props0: 0,
                    props1: 0,
                }
            }
            _ => {
                return Err(
                    "a resource handle chosen at run time, which the AIR emitter does not print",
                );
            }
        };
        self.handles.insert(i, h);
        Ok(h)
    }

    fn as_table(&self, uav: bool, slot: u8) -> bool {
        let ours = if uav {
            slot == SLOT_FAULTS
        } else {
            slot == SLOT_STRIDES || slot == SLOT_MEMORY
        };
        self.cfg.root_views_tables && !ours
    }

    /// The argument buffer, as `msl.rs` lays it out.
    fn layout(&mut self) {
        let s = self.s;
        let mut offset = 0u32;
        let dwords = s.user_data.next_multiple_of(4);
        if dwords > 0 {
            self.top.push((
                1,
                USER_DATA_SPACE,
                0,
                offset,
                u64::from(dwords) * 4,
                "Constant",
            ));
            offset += dwords * 4;
        }
        for (kind, slots) in [(2u32, &s.root_cbvs), (3, &s.root_srvs), (4, &s.root_uavs)] {
            for &(slot, _) in slots {
                let table = kind != 2 && self.as_table(kind == 4, slot);
                let name = match (kind, table) {
                    (_, true) => "Table",
                    (2, _) => "CBV",
                    (3, _) => "SRV",
                    _ => "UAV",
                };
                self.root.insert((kind, slot), offset);
                self.top.push((
                    if table { 0 } else { kind },
                    ROOT_CBV_SPACE,
                    u32::from(slot),
                    offset,
                    8,
                    name,
                ));
                offset += 8;
            }
        }
        if s.samplers > 0 {
            self.samplers_at = offset;
            self.top.push((0, u32::MAX, u32::MAX, offset, 8, "Table"));
        }
    }

    /// Which members of aggregates are read, which extracts are other values renamed, and
    /// where outputs are stored.
    fn prepare(&mut self) -> R<()> {
        let m = self.m;
        for (i, inst) in m.insts.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            if let Op::Extract(V::Inst(agg), k) = inst.op {
                if k > 4 {
                    return Err("a member past the fifth");
                }
                let result = matches!(self.tdef(m.insts[agg as usize].ty), TypeDef::Struct(Some(n), _) if n.contains("ResRet"));
                if result && k == 4 {
                    self.alias.insert(i as u32, "0".to_owned());
                    continue;
                }
                if k > 3 {
                    return Err("a member past the fourth");
                }
                *self.members.entry(agg).or_default() |= 1 << k;
                // (a member is kept as bits; a float is made of it where it is read as one)
                if !matches!(self.tdef(inst.ty), TypeDef::Float) {
                    self.alias.insert(i as u32, format!("%v{agg}.{k}"));
                }
            }
            if let Op::Call(f, args) = &inst.op {
                let name = m.funcs[*f as usize].name.as_str();
                self.uses_lane |= name == "dx.op.waveGetLaneIndex";
                let _ = args;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Memory

    /// The address of 24-byte entry `index` of a heap.
    fn entry_of(&mut self, heap: &str, index: &str) -> String {
        let at = self.ins(&format!("mul nuw i32 {index}, 24"));
        let at = self.ins(&format!("zext i32 {at} to i64"));
        self.ins(&format!(
            "getelementptr inbounds i8, i8 addrspace(2)* {heap}, i64 {at}"
        ))
    }

    /// The tag of a load of constant memory (the argument buffer, the heaps' entries, the
    /// root block, the title's records, the page table, the texture table): nothing a
    /// draw or a dispatch does writes it, so the optimiser may compute a view's address,
    /// length and null choice once instead of once an access, also across stores.
    /// With `VICTORY_AIR_CLAMP_LOADS=2` for the old binding (where the host chooses the
    /// form per program); ALWAYS for direct bind, which reads five or six words a view
    /// where the old binding read two, in every stage and every program.
    fn invariant(&self) -> &'static str {
        if self.cfg.direct_bind || clamp_level() == 2 {
            ", !invariant.load !97"
        } else {
            ""
        }
    }

    /// The name of the function this program is.
    fn entry_name(&self) -> &'static str {
        if self.cfg.direct_bind {
            MSL_ENTRY_DIRECT
        } else {
            MSL_ENTRY
        }
    }

    /// Direct bind: the address of the title's 32-byte record at view-heap slot `index`
    /// ([`direct`]).
    fn record_of(&mut self, index: &str) -> String {
        let at = self.ins(&format!("zext i32 {index} to i64"));
        let at = self.ins(&format!("shl nuw nsw i64 {at}, 5"));
        self.ins(&format!(
            "getelementptr inbounds i8, i8 addrspace(2)* %rh, i64 {at}"
        ))
    }

    /// Direct bind: whether the record at `r` is a view record of `kind` (i1), and its
    /// dword 3.
    fn record_is(&mut self, r: &str, kind: u32) -> (String, String) {
        let tag = self.constant_load(r, 0, "i32", false);
        let d3 = self.constant_load(r, 12, "i32", false);
        let tagged = self.ins(&format!("icmp eq i32 {tag}, {}", direct::TAG));
        let k = self.ins(&format!("and i32 {d3}, {}", direct::KIND_MASK));
        let kind = self.ins(&format!("icmp eq i32 {k}, {kind}"));
        (self.ins(&format!("and i1 {tagged}, {kind}")), d3)
    }

    /// Direct bind: the buffer view at view-heap slot `index`: where its first byte is
    /// for the GPU, and its length. The record's title address is looked up once in the
    /// page table (a view lies in one host buffer, so every offset into it is added to
    /// that address). A record that is no buffer view and a view whose page is not
    /// mapped are the host's buffer of zeros with length 0: a pointer
    /// the GPU has, since the stages emitted without checks test no length.
    fn direct_buffer(&mut self, index: &str) -> (String, Option<String>) {
        let r = self.record_of(index);
        let (is, _) = self.record_is(&r, direct::KIND_BUFFER);
        let lo = self.constant_load(&r, 16, "i32", false);
        let len = self.constant_load(&r, 24, "i32", false);
        // (Which page-table entry: the host worked it out when it wrote the record. What
        // is no record of the host's reads the entry never filled.)
        let at = self.constant_load(&r, 28, "i32", false);
        let at = self.ins(&format!(
            "select i1 {is}, i32 {at}, i32 {}",
            direct::NO_PAGE
        ));
        let at = self.ins(&format!("zext i32 {at} to i64"));
        let entry = self.ins(&format!(
            "getelementptr inbounds i64, i64 addrspace(2)* %pt, i64 {at}"
        ));
        // (The page table is constant memory to a dispatch, as the records are.)
        let inv = self.invariant();
        let entry = self.ins(&format!(
            "load i64, i64 addrspace(2)* {entry}, align 8{inv}"
        ));
        // (A view of no length keeps its address, as its 24-byte entry did: the stages
        // emitted without checks, and kernels that test no length, read through it.)
        let ok = self.ins(&format!("icmp ne i64 {entry}, 0"));
        let inside = self.ins(&format!("and i32 {lo}, 65535"));
        let inside = self.ins(&format!("zext i32 {inside} to i64"));
        let address = self.ins(&format!("add i64 {entry}, {inside}"));
        let p = self.ins(&format!("inttoptr i64 {address} to i8 addrspace(1)*"));
        let p = self.ins(&format!(
            "select i1 {ok}, i8 addrspace(1)* {p}, i8 addrspace(1)* %nullb"
        ));
        let len = self.ins(&format!("select i1 {ok}, i32 {len}, i32 0"));
        (p, Some(len))
    }

    /// Direct bind: the address of the texture table's entry for the texture view (or,
    /// `kind` 10, the typed buffer view) at view-heap slot `index`; the null entry of the
    /// kind where the record is no such view.
    fn direct_texture_entry(&mut self, index: &str, kind: u32) -> String {
        let r = self.record_of(index);
        let id = if kind == 10 {
            // (A typed buffer: a buffer record with a format; its texture-buffer
            // object's id is the high half of dword 5.)
            let (is, d3) = self.record_is(&r, direct::KIND_BUFFER);
            let format = self.ins(&format!("and i32 {d3}, {}", 255 << direct::FORMAT_SHIFT));
            let typed = self.ins(&format!("icmp ne i32 {format}, 0"));
            let is = self.ins(&format!("and i1 {is}, {typed}"));
            let id = self.constant_load(&r, 20, "i32", false);
            let id = self.ins(&format!("lshr i32 {id}, 16"));
            self.ins(&format!(
                "select i1 {is}, i32 {id}, i32 {}",
                direct::null_id(kind)
            ))
        } else {
            let (is, _) = self.record_is(&r, direct::KIND_TEXTURE);
            let id = self.constant_load(&r, 16, "i32", false);
            let id = self.ins(&format!("and i32 {id}, {}", direct::TEXTURE_IDS - 1));
            self.ins(&format!(
                "select i1 {is}, i32 {id}, i32 {}",
                direct::null_id(kind)
            ))
        };
        let at = self.ins(&format!("zext i32 {id} to i64"));
        let at = self.ins(&format!("shl nuw nsw i64 {at}, 4"));
        self.ins(&format!(
            "getelementptr inbounds i8, i8 addrspace(2)* %tt, i64 {at}"
        ))
    }

    /// Direct bind: a load from the host's side buffer of the view heap's slots
    /// (`shader::SLOT_STRIDES`) at byte `offset`, answered from the slot's record. The
    /// lowering reads it in two forms: the stride word of slot `s` at `4 * s` (the stride,
    /// with `VIEW_INTEGER` and `VIEW_SIGNED`; 0 for what is no buffer view), and the title
    /// address of the view at slot `s` in the two dwords at `VIEW_ADDRESSES + 8 * s`
    /// (0 for what is no buffer view). Which one is in the offset's own form: the
    /// constant added last.
    fn direct_slot_words(&mut self, i: usize, offset: V) -> R<()> {
        use super::shader::{VIEW_ADDRESSES, VIEW_INTEGER, VIEW_SIGNED};
        let address = match offset {
            V::Inst(o) => match &self.m.insts[o as usize].op {
                Op::Bin(super::bitcode::Bin::Add, a, b) => [*a, *b]
                    .iter()
                    .any(|v| self.m.int_value(*v) == Some(i64::from(VIEW_ADDRESSES))),
                _ => false,
            },
            _ => self
                .m
                .int_value(offset)
                .is_some_and(|c| c as u64 >= u64::from(VIEW_ADDRESSES)),
        };
        let at = self.val(offset);
        let slot = if address {
            let inside = self.ins(&format!("sub i32 {at}, {VIEW_ADDRESSES}"));
            self.ins(&format!("lshr i32 {inside}, 3"))
        } else {
            self.ins(&format!("lshr i32 {at}, 2"))
        };
        let r = self.record_of(&slot);
        let (is, d3) = self.record_is(&r, direct::KIND_BUFFER);
        if address {
            let lo = self.constant_load(&r, 16, "i32", false);
            let hi = self.constant_load(&r, 20, "i32", false);
            let hi = self.ins(&format!("and i32 {hi}, 65535"));
            let lo = self.ins(&format!("select i1 {is}, i32 {lo}, i32 0"));
            let hi = self.ins(&format!("select i1 {is}, i32 {hi}, i32 0"));
            return self.members_from(i, |_, k| {
                Ok(match k {
                    0 => lo.clone(),
                    1 => hi.clone(),
                    _ => "0".to_owned(),
                })
            });
        }
        let stride = self.ins(&format!("lshr i32 {d3}, {}", direct::STRIDE_SHIFT));
        let int = self.ins(&format!("and i32 {d3}, {}", direct::FLAG_INTEGER));
        let int = self.ins(&format!("icmp ne i32 {int}, 0"));
        let int = self.ins(&format!("select i1 {int}, i32 {VIEW_INTEGER}, i32 0"));
        let signed = self.ins(&format!("and i32 {d3}, {}", direct::FLAG_SIGNED));
        let signed = self.ins(&format!("icmp ne i32 {signed}, 0"));
        let signed = self.ins(&format!("select i1 {signed}, i32 {VIEW_SIGNED}, i32 0"));
        let word = self.ins(&format!("or i32 {stride}, {int}"));
        let word = self.ins(&format!("or i32 {word}, {signed}"));
        let word = self.ins(&format!("select i1 {is}, i32 {word}, i32 0"));
        self.members_from(i, |_, k| {
            Ok(if k == 0 { word.clone() } else { "0".to_owned() })
        })
    }

    /// Direct bind: if `index` is the slot of a root table's entry at a fixed place (the
    /// table's byte offset, a dword of the user data, plus a constant, over 32), the byte
    /// offset of that dword in the argument buffer and the constant.
    fn table_slot(&mut self, index: V) -> Option<(u32, u32)> {
        use super::bitcode::Bin;
        let m = self.m;
        let V::Inst(i) = index else { return None };
        let Op::Bin(Bin::LShr, sum, by) = m.insts[i as usize].op else {
            return None;
        };
        if m.int_value(by) != Some(5) {
            return None;
        }
        let (word, plus) = match sum {
            V::Inst(a) => match m.insts[a as usize].op {
                Op::Bin(Bin::Add, x, c) if m.int_value(c).is_some() => (x, m.int_value(c)? as u32),
                Op::Bin(Bin::Add, c, x) if m.int_value(c).is_some() => (x, m.int_value(c)? as u32),
                _ => (sum, 0),
            },
            _ => return None,
        };
        let V::Inst(e) = word else { return None };
        let Op::Extract(V::Inst(agg), k) = m.insts[e as usize].op else {
            return None;
        };
        let Op::Call(f, args) = &m.insts[agg as usize].op else {
            return None;
        };
        if !m.funcs[*f as usize]
            .name
            .starts_with("dx.op.cbufferLoadLegacy")
        {
            return None;
        }
        let (handle, row) = (args[1], m.int_value(args[2])? as u32);
        if self.handle(handle).ok()?.source != Source::UserData
            || row * 4 + k >= self.s.user_data.next_multiple_of(4)
        {
            return None;
        }
        Some(((row * 4 + k) * 4, plus))
    }

    /// Whether block `a` dominates block `b`.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            let up = self.idom[b];
            if up == b {
                return false;
            }
            b = up;
        }
    }

    /// Per block, the header of the outermost natural loop it lies in: a loop is the
    /// header `h` of an edge `p -> h` where `h` dominates `p`, with every block that
    /// reaches `p` without passing `h`.
    fn outermost_loops(&self) -> Vec<Option<usize>> {
        let n = self.preds.len();
        let mut outer: Vec<Option<usize>> = vec![None; n];
        for h in 0..n {
            if !self.reached[h] {
                continue;
            }
            let latches: Vec<usize> = self.preds[h]
                .iter()
                .copied()
                .filter(|&p| self.reached[p] && self.dominates(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut inside = vec![false; n];
            inside[h] = true;
            let mut work = latches;
            while let Some(b) = work.pop() {
                if std::mem::replace(&mut inside[b], true) {
                    continue;
                }
                work.extend(self.preds[b].iter().copied().filter(|&p| self.reached[p]));
            }
            for b in (0..n).filter(|&b| inside[b]) {
                if outer[b].is_none_or(|was| self.dominates(h, was)) {
                    outer[b] = Some(h);
                }
            }
        }
        outer
    }

    /// Direct bind: where a view at a fixed place of a root table is resolved when the
    /// block being written lies in a loop: the block that dominates the outermost such
    /// loop's header (it is run once before the loop; a thread that never comes near
    /// the loop does not pay). None outside loops: resolved where it is read, and the
    /// optimiser merges what one read dominates.
    fn loop_entry(&self) -> Option<usize> {
        let h = self.outer_loop[self.cur_block]?;
        let before = self.idom[h];
        (before != h).then_some(before)
    }

    /// Direct bind: `resolve`, given the slot's number, written at the END of block
    /// `before` (it reads constant memory only: the slot is a dword of the user data
    /// plus a constant), for the blocks `before` dominates.
    fn before_loop<T>(
        &mut self,
        before: usize,
        (word, plus): (u32, u32),
        resolve: impl FnOnce(&mut Self, &str) -> T,
    ) -> T {
        let body = std::mem::take(&mut self.out);
        let base = self.constant_load("%ab", word, "i32", false);
        let sum = if plus == 0 {
            base
        } else {
            self.ins(&format!("add i32 {base}, {plus}"))
        };
        let slot = self.ins(&format!("lshr i32 {sum}, 5"));
        let made = resolve(self, &slot);
        let text = std::mem::replace(&mut self.out, body);
        self.tails[before].push_str(&text);
        made
    }

    /// The least level a texture's entry states (a float).
    fn least_level(&mut self, tex_entry: &str) -> String {
        self.constant_load(
            tex_entry,
            if self.cfg.direct_bind { 8 } else { 16 },
            "float",
            false,
        )
    }

    /// Loads a `ty` at byte `offset` of constant memory `base`.
    fn constant_load(&mut self, base: &str, offset: u32, ty: &str, entry: bool) -> String {
        let mut text = String::new();
        let (a, b, c) = (self.fresh(), self.fresh(), self.fresh());
        let _ = writeln!(
            text,
            "  {a} = getelementptr inbounds i8, i8 addrspace(2)* {base}, i64 {offset}"
        );
        let _ = writeln!(
            text,
            "  {b} = bitcast i8 addrspace(2)* {a} to {ty} addrspace(2)*"
        );
        let inv = self.invariant();
        let _ = writeln!(
            text,
            "  {c} = load {ty}, {ty} addrspace(2)* {b}, align {}{inv}",
            if ty == "i32" { 4 } else { 8 }
        );
        if entry {
            self.entry.push_str(&text)
        } else {
            self.out.push_str(&text)
        }
        c
    }

    /// A buffer a handle names: its address (`i8 addrspace(1)*`) and, where the binding
    /// has one, its length in bytes (i32).
    fn buffer(&mut self, h: &Handle) -> R<(String, Option<String>)> {
        let direct = |e: &mut Self, kind: u32, slot: u8| -> R<(String, Option<String>)> {
            let at = *e
                .root
                .get(&(kind, slot))
                .ok_or("a root view the program does not declare")?;
            Ok((e.constant_load("%ab", at, "i8 addrspace(1)*", false), None))
        };
        let table = |e: &mut Self, kind: u32, slot: u8| -> R<(String, Option<String>)> {
            let at = *e
                .root
                .get(&(kind, slot))
                .ok_or("a root view the program does not declare")?;
            let t = e.constant_load("%ab", at, "i8 addrspace(2)*", false);
            let p = e.constant_load(&t, 0, "i8 addrspace(1)*", false);
            let len = e.constant_load(&t, 16, "i64", false);
            let len = e.ins(&format!("trunc i64 {len} to i32"));
            Ok((p, Some(len)))
        };
        match h.source {
            Source::RootCbv(slot) => direct(self, 2, slot),
            Source::RootSrv(slot) if self.as_table(false, slot) => table(self, 3, slot),
            Source::RootSrv(slot) => direct(self, 3, slot),
            Source::RootUav(slot) if self.as_table(true, slot) => table(self, 4, slot),
            Source::RootUav(slot) => direct(self, 4, slot),
            Source::Heap {
                index,
                sampler: false,
            } if self.cfg.direct_bind => {
                if let Some(before) = self.loop_entry().filter(|_| hoist_tables())
                    && let Some(slot) = self.table_slot(index)
                {
                    let key = (before, slot.0, slot.1);
                    if let Some(known) = self.direct_buffers.get(&key) {
                        return Ok(known.clone());
                    }
                    let made = self.before_loop(before, slot, |e, index| e.direct_buffer(index));
                    self.direct_buffers.insert(key, made.clone());
                    return Ok(made);
                }
                let index = self.val(index);
                Ok(self.direct_buffer(&index))
            }
            Source::Heap {
                index,
                sampler: false,
            } => {
                let index = self.val(index);
                let e = self.entry_of("%rh", &index);
                let p = self.constant_load(&e, 0, "i8 addrspace(1)*", false);
                let len = self.constant_load(&e, 16, "i64", false);
                let len = self.ins(&format!("trunc i64 {len} to i32"));
                Ok((p, Some(len)))
            }
            _ => Err("a buffer access through something that is not a buffer"),
        }
    }

    /// The address of the dword at byte `offset` of a buffer; with a length and the
    /// checks on, the address a checked access uses instead when it is past the end (a
    /// load reads through null, a store goes to 1024: the converter's own two).
    fn dword(&mut self, buffer: &(String, Option<String>), offset: &str, store: bool) -> String {
        self.dwords(buffer, offset, 0, store)
    }

    /// The address of the first of the dwords `0..=last` at byte `offset` of a buffer, for
    /// an access to several of them in a row ([`Self::dword_of`] gives the others): ONE
    /// check, of the last dword, where [`Self::dword`] for each would check each. So an
    /// access that crosses the buffer's end reads zero in all its dwords, or stores none,
    /// where a check a dword kept the ones before the end. (Apple's compiler writes a packed
    /// vector's load as these scalar loads off one address; a vector load at an alignment
    /// of 4 is a form it never emits.) `VICTORY_AIR_LOADS=0`: a check a dword, as before.
    fn dwords(
        &mut self,
        buffer: &(String, Option<String>),
        offset: &str,
        last: u32,
        store: bool,
    ) -> String {
        let index = self.ins(&format!("lshr i32 {offset}, 2"));
        let wide = self.ins(&format!("zext i32 {index} to i64"));
        let base = self.ins(&format!(
            "bitcast i8 addrspace(1)* {} to i32 addrspace(1)*",
            buffer.0
        ));
        match (&buffer.1, self.cfg.bounds_check) {
            (Some(len), true) => {
                let count = self.ins(&format!("lshr i32 {len}, 2"));
                // (an index is below 2^30: adding at most 3 does not wrap)
                let end = if last == 0 {
                    index.clone()
                } else {
                    self.ins(&format!("add i32 {index}, {last}"))
                };
                let ok = self.ins(&format!("icmp ult i32 {end}, {count}"));
                let p = self.ins(&format!(
                    "getelementptr i32, i32 addrspace(1)* {base}, i64 {wide}"
                ));
                if store {
                    self.ins(&format!("select i1 {ok}, i32 addrspace(1)* {p}, i32 addrspace(1)* inttoptr (i64 1024 to i32 addrspace(1)*)"))
                } else {
                    self.ins(&format!(
                        "select i1 {ok}, i32 addrspace(1)* {p}, i32 addrspace(1)* null"
                    ))
                }
            }
            _ => self.ins(&format!(
                "getelementptr i32, i32 addrspace(1)* {base}, i64 {wide}"
            )),
        }
    }

    /// [`Self::dwords`] for a LOAD, and the condition its loaded values are kept under
    /// ([`Self::kept`]): with `VICTORY_AIR_CLAMP_LOADS=1` and a checked view, the address is
    /// not chosen lane by lane between the element and null. It is the view's base (or null
    /// for a view shorter than the access: the same choice for every lane that reads that view)
    /// plus the index, or plus 0 where the access is past the end; the value is then 0 there.
    /// Every address read is one today's form reads (an element of the view) or one it reads
    /// past the end (null + at most 3 dwords): no load reaches memory today's form does not.
    /// In the view the same element is read; past the end the result is 0, as today's
    /// read through null gives. Stores keep [`Self::dwords`].
    fn dwords_load(
        &mut self,
        buffer: &(String, Option<String>),
        offset: &str,
        last: u32,
    ) -> (String, Option<String>) {
        let Some(len) = buffer
            .1
            .as_ref()
            .filter(|_| clamp_loads() && self.cfg.bounds_check)
        else {
            return (self.dwords(buffer, offset, last, false), None);
        };
        let index = self.ins(&format!("lshr i32 {offset}, 2"));
        let count = self.ins(&format!("lshr i32 {len}, 2"));
        let end = if last == 0 {
            index.clone()
        } else {
            self.ins(&format!("add i32 {index}, {last}"))
        };
        let ok = self.ins(&format!("icmp ult i32 {end}, {count}"));
        // (a view of `last` dwords or fewer: no lane's access fits, every lane reads null as today)
        let short = self.ins(&format!("icmp ule i32 {count}, {last}"));
        let base = self.ins(&format!(
            "bitcast i8 addrspace(1)* {} to i32 addrspace(1)*",
            buffer.0
        ));
        let base = self.ins(&format!(
            "select i1 {short}, i32 addrspace(1)* null, i32 addrspace(1)* {base}"
        ));
        let at = self.ins(&format!("select i1 {ok}, i32 {index}, i32 0"));
        let wide = self.ins(&format!("zext i32 {at} to i64"));
        (
            self.ins(&format!(
                "getelementptr i32, i32 addrspace(1)* {base}, i64 {wide}"
            )),
            Some(ok),
        )
    }

    /// A value [`Self::dwords_load`] loaded: 0 where its access was past the view's end.
    fn kept(&mut self, ok: &Option<String>, v: String) -> String {
        match ok {
            Some(ok) => self.ins(&format!("select i1 {ok}, i32 {v}, i32 0")),
            None => v,
        }
    }

    /// Dword `k` after the address [`Self::dwords`] gave. (Not `inbounds`: the address may
    /// be the null or the 1024 of a refused access.)
    fn dword_of(&mut self, first: &str, k: u32) -> String {
        if k == 0 {
            first.to_owned()
        } else {
            self.ins(&format!(
                "getelementptr i32, i32 addrspace(1)* {first}, i64 {k}"
            ))
        }
    }

    /// The highest of the members `mask` names that aggregate `i` is read for.
    fn last_member(&self, i: usize, mask: u32) -> Option<u32> {
        let used = u32::from(self.members.get(&(i as u32)).copied().unwrap_or(0)) & mask & 15;
        (used != 0).then(|| 31 - used.leading_zeros())
    }

    /// The byte offset of an access by (index, offset) through `h`.
    fn offset(&mut self, h: &Handle, a: V, b: V) -> String {
        if h.kind() == 12 && h.props1 != 0 {
            let x = self.val(a);
            let at = self.ins(&format!("mul i32 {x}, {}", h.props1));
            if self.is_undef(b) {
                at
            } else {
                let y = self.val(b);
                self.ins(&format!("add i32 {at}, {y}"))
            }
        } else {
            self.val(a)
        }
    }

    /// Names the members of aggregate `i` that are read: `%v<i>.<k>`, each an i32.
    fn members_from(
        &mut self,
        i: usize,
        mut member: impl FnMut(&mut Self, u32) -> R<String>,
    ) -> R<()> {
        let used = self.members.get(&(i as u32)).copied().unwrap_or(0);
        for k in 0..4 {
            if used >> k & 1 != 0 {
                let x = member(self, k)?;
                // (a name of its own: an add of nothing)
                self.line(&format!("%v{i}.{k} = or i32 {x}, 0"));
            }
        }
        Ok(())
    }

    /// The same from a `<4 x float>` or `<4 x i32>` value.
    fn members_of_vector(&mut self, i: usize, vector: &str, floats: bool) -> R<()> {
        let v = if floats {
            self.ins(&format!("bitcast <4 x float> {vector} to <4 x i32>"))
        } else {
            vector.to_owned()
        };
        let used = self.members.get(&(i as u32)).copied().unwrap_or(0);
        for k in 0..4 {
            if used >> k & 1 != 0 {
                self.line(&format!(
                    "%v{i}.{k} = extractelement <4 x i32> {v}, i64 {k}"
                ));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Textures

    /// AIR's name of a texture shape and the type of its handle.
    fn shape(&mut self, kind: u32, depth: bool) -> R<(&'static str, String)> {
        let name = match (kind, depth) {
            (1, false) => "texture_1d",
            (2, false) => "texture_2d",
            (3, false) => "texture_2d_ms",
            (4, false) => "texture_3d",
            (5, false) => "texture_cube",
            (6, false) => "texture_1d_array",
            (7, false) => "texture_2d_array",
            (8, false) => "texture_2d_ms_array",
            (9, false) => "texture_cube_array",
            (10, false) => "texture_buffer_1d",
            (2, true) => "depth_2d",
            (5, true) => "depth_cube",
            (7, true) => "depth_2d_array",
            (9, true) => "depth_cube_array",
            _ => return Err("a texture of a shape the AIR emitter does not know"),
        };
        let ty = format!("%struct._{name}_t");
        self.types.insert(ty.clone());
        Ok((name, format!("{ty} addrspace(1)*")))
    }

    /// The texture a handle names: AIR's shape name, its type, its value, and
    /// its 24-byte view-heap entry pointer (offset +16 holds `min_lod` for
    /// textures or `len | (first << 32) | (1 << 63)` for typed buffers).
    fn texture(&mut self, h: &Handle, depth: bool) -> R<(&'static str, String, String, String)> {
        let Source::Heap {
            index,
            sampler: false,
        } = h.source
        else {
            return Err("a texture that is not in the view heap");
        };
        let (name, ty) = self.shape(h.kind(), depth)?;
        let index = self.val(index);
        if self.cfg.direct_bind {
            let Source::Heap { index: at, .. } = h.source else {
                unreachable!()
            };
            if let Some(before) = self.loop_entry().filter(|_| hoist_tables())
                && let Some(slot) = self.table_slot(at)
            {
                let key = (before, slot.0, slot.1, h.kind(), ty.clone());
                if let Some((e, t)) = self.direct_textures.get(&key) {
                    return Ok((name, ty, t.clone(), e.clone()));
                }
                let kind = h.kind();
                let (e, t) = self.before_loop(before, slot, |em, index| {
                    let e = em.direct_texture_entry(index, kind);
                    let t = em.constant_load(&e, 0, &ty, false);
                    (e, t)
                });
                self.direct_textures.insert(key, (e.clone(), t.clone()));
                return Ok((name, ty, t, e));
            }
            let e = self.direct_texture_entry(&index, h.kind());
            let t = self.constant_load(&e, 0, &ty, false);
            return Ok((name, ty, t, e));
        }
        let e = self.entry_of("%rh", &index);
        let t = self.constant_load(&e, 8, &ty, false);
        Ok((name, ty, t, e))
    }

    /// The sampler a handle names and its `MipLODBias` float from entry offset +16.
    fn sampler(&mut self, h: &Handle) -> R<(String, String)> {
        self.types.insert("%struct._sampler_t".to_owned());
        let ty = "%struct._sampler_t addrspace(2)*";
        Ok(match h.source {
            Source::StaticSampler(n) => {
                let table = self.constant_load("%ab", self.samplers_at, "i8 addrspace(2)*", false);
                let s = self.constant_load(&table, n * 24, ty, false);
                let bias = self.constant_load(&table, n * 24 + 16, "float", false);
                (s, bias)
            }
            Source::Heap {
                index,
                sampler: true,
            } => {
                let index = self.val(index);
                let e = self.entry_of("%sh", &index);
                let s = self.constant_load(&e, 0, ty, false);
                let bias = self.constant_load(&e, 16, "float", false);
                (s, bias)
            }
            _ => return Err("a sampler that is neither immediate nor in the sampler heap"),
        })
    }

    /// Typed `texture_buffer_1d` element offset `first = (entry[2] >> 32) & 0xff`.
    fn typed_buffer_first(&mut self, entry: &str) -> String {
        let hi = self.constant_load(
            entry,
            if self.cfg.direct_bind { 12 } else { 20 },
            "i32",
            false,
        );
        self.ins(&format!("and i32 {hi}, 255"))
    }

    fn fmax_f32(&mut self, a: &str, b: &str) -> String {
        let f = self.declare("air.fast_fmax.f32", "float", "float, float", PURE);
        self.ins(&format!("call fast float {f}(float {a}, float {b})"))
    }

    /// A vector of `n` `ty`s of the given operands.
    fn vector(&mut self, ty: &str, parts: &[String]) -> String {
        if parts.len() == 1 {
            return parts[0].clone();
        }
        let n = parts.len();
        let mut v = "undef".to_owned();
        for (k, p) in parts.iter().enumerate() {
            v = self.ins(&format!(
                "insertelement <{n} x {ty}> {v}, {ty} {p}, i64 {k}"
            ));
        }
        v
    }

    fn vector_type(ty: &str, n: usize) -> String {
        if n == 1 {
            ty.to_owned()
        } else {
            format!("<{n} x {ty}>")
        }
    }

    /// Integer coordinates of a texel access: the vector's type and value.
    fn texel_at(&mut self, kind: u32, c: &[V]) -> R<(String, String)> {
        let n = match kind {
            1 | 6 | 10 => 1,
            2 | 3 | 7 | 8 => 2,
            4 => 3,
            _ => return Err("texel coordinates of a texture shape the AIR emitter does not know"),
        };
        let parts: Vec<String> = c[..n]
            .iter()
            .map(|&v| {
                if self.is_undef(v) {
                    "0".to_owned()
                } else {
                    self.val(v)
                }
            })
            .collect();
        Ok((Self::vector_type("i32", n), self.vector("i32", &parts)))
    }

    /// The suffix and vector type of a texel of `elem`s.
    fn texel_type(elem: &str) -> (&'static str, &'static str) {
        match elem {
            "uint" => ("u.v4i32", "<4 x i32>"),
            "int" => ("s.v4i32", "<4 x i32>"),
            _ => ("v4f32", "<4 x float>"),
        }
    }

    fn sample(&mut self, i: usize, base: &str, args: &[V]) -> R<()> {
        let (h, sm) = (self.handle(args[1])?, self.handle(args[2])?);
        let kind = h.kind();
        let compare = matches!(base, "sampleCmp" | "sampleCmpLevelZero");
        let (name, ty, t, tex_entry) = self.texture(&h, compare)?;
        let (s, smp_bias) = self.sampler(&sm)?;
        let min_lod = if base == "textureGather" {
            String::new()
        } else {
            self.least_level(&tex_entry)
        };
        let st = "%struct._sampler_t addrspace(2)*";
        let n = match kind {
            1 | 6 => 1,
            2 | 7 => 2,
            4 | 5 | 9 => 3,
            _ => return Err("a sample of a texture shape the AIR emitter does not know"),
        };
        let parts: Vec<String> = args[3..3 + n].iter().map(|&v| self.as_float(v)).collect();
        let (ct, coord) = (Self::vector_type("float", n), self.vector("float", &parts));
        // (the slice is the coordinate rounded, as the converter takes it)
        let array = match kind {
            6 | 7 | 9 => {
                let x = self.as_float(args[3 + n]);
                let f = self.declare("air.fast_rint.f32", "float", "float", PURE);
                let r = self.ins(&format!("call fast float {f}(float {x})"));
                let fmax = self.declare("air.fast_fmax.f32", "float", "float, float", PURE);
                let r = self.ins(&format!("call fast float {fmax}(float {r}, float 0.0)"));
                let r = self.ins(&format!("fptoui float {r} to i32"));
                format!(", i32 {r}")
            }
            _ => String::new(),
        };
        let array_type = if array.is_empty() { "" } else { ", i32" };
        if base == "calculateLOD" {
            let clamped = self.m.int_value(args[6]).unwrap_or(1) != 0;
            let f = self.declare(
                &format!(
                    "air.calculate_{}_lod_{name}",
                    if clamped { "clamped" } else { "unclamped" }
                ),
                "float",
                &format!("{ty}, {st}, {ct}, i32"),
                SAMPLES,
            );
            let lod = self.ins(&format!(
                "call float {f}({ty} {t}, {st} {s}, {ct} {coord}, i32 0)"
            ));
            let biased = self.ins(&format!("fadd float {lod}, {smp_bias}"));
            if clamped {
                let fmax = self.declare("air.fast_fmax.f32", "float", "float, float", PURE);
                self.line(&format!(
                    "%v{i} = call fast float {fmax}(float {biased}, float {min_lod})"
                ));
            } else {
                self.line(&format!(
                    "%v{i} = fadd float {biased}, {}",
                    float(0x8000_0000)
                ));
            }
            return Ok(());
        }
        // Texel offsets: a vector of as many integers as the texture has dimensions; cubes take none.
        let offsets = match kind {
            1 | 6 => 1,
            2 | 7 => 2,
            4 => 3,
            _ => 0,
        };
        let (ot, offset) = if offsets > 0 {
            let parts: Vec<String> = args[7..7 + offsets]
                .iter()
                .map(|&v| {
                    if self.is_undef(v) {
                        "0".to_owned()
                    } else {
                        self.val(v)
                    }
                })
                .collect();
            let ot = Self::vector_type("i32", offsets);
            let v = self.vector("i32", &parts);
            (format!(", i1, {ot}"), format!(", i1 true, {ot} {v}"))
        } else {
            (String::new(), String::new())
        };
        let clamp_lod = |e: &mut Self, at: usize| -> String {
            if e.is_undef(args[at]) {
                min_lod.clone()
            } else {
                let given = e.as_float(args[at]);
                e.fmax_f32(&given, &min_lod)
            }
        };
        let (ret, call) = match base {
            "sample" | "sampleBias" | "sampleLevel" => {
                let (level, value, clamp) = match base {
                    "sample" => ("false", smp_bias.clone(), clamp_lod(self, 10)),
                    "sampleBias" => {
                        let bias = if self.is_undef(args[10]) {
                            smp_bias.clone()
                        } else {
                            let given = self.as_float(args[10]);
                            self.ins(&format!("fadd float {given}, {smp_bias}"))
                        };
                        ("false", bias, clamp_lod(self, 11))
                    }
                    _ => ("true", clamp_lod(self, 10), float(0)),
                };
                let f = self.declare(
                    &format!("air.sample_{name}.v4f32"),
                    "{ <4 x float>, i8 }",
                    &format!("{ty}, {st}, {ct}{array_type}{ot}, i1, float, float, i32"),
                    SAMPLES,
                );
                (
                    "{ <4 x float>, i8 }",
                    format!(
                        "{f}({ty} {t}, {st} {s}, {ct} {coord}{array}{offset}, i1 {level}, float {value}, float {clamp}, i32 0)"
                    ),
                )
            }
            "sampleGrad" => {
                let g: Vec<String> = args[10..16].iter().map(|&v| self.as_float(v)).collect();
                let (dx, dy) = (
                    self.vector("float", &g[..n]),
                    self.vector("float", &g[3..3 + n]),
                );
                let clamp = clamp_lod(self, 16);
                let f = self.declare(
                    &format!("air.sample_{name}_grad.v4f32"),
                    "{ <4 x float>, i8 }",
                    &format!("{ty}, {st}, {ct}{array_type}, {ct}, {ct}, float{ot}, i32"),
                    SAMPLES,
                );
                (
                    "{ <4 x float>, i8 }",
                    format!(
                        "{f}({ty} {t}, {st} {s}, {ct} {coord}{array}, {ct} {dx}, {ct} {dy}, float {clamp}{offset}, i32 0)"
                    ),
                )
            }
            "sampleCmp" | "sampleCmpLevelZero" => {
                let reference = self.as_float(args[10]);
                let (level, value, clamp) = if base == "sampleCmpLevelZero" {
                    ("true", min_lod.clone(), float(0))
                } else {
                    ("false", smp_bias.clone(), clamp_lod(self, 11))
                };
                let f = self.declare(
                    &format!("air.sample_compare_{name}.f32"),
                    "{ float, i8 }",
                    &format!("{ty}, {st}, i32, {ct}{array_type}, float{ot}, i1, float, float, i32"),
                    SAMPLES,
                );
                (
                    "{ float, i8 }",
                    format!(
                        "{f}({ty} {t}, {st} {s}, i32 0, {ct} {coord}{array}, float {reference}{offset}, i1 {level}, float {value}, float {clamp}, i32 0)"
                    ),
                )
            }
            "textureGather" => {
                let component = self.m.int_value(args[9]).unwrap_or(0).clamp(0, 3);
                if !matches!(kind, 2 | 5 | 7) {
                    return Err("a gather of a texture shape the AIR emitter does not know");
                }
                let f = self.declare(
                    &format!("air.gather_{name}.v4f32"),
                    "{ <4 x float>, i8 }",
                    &format!("{ty}, {st}, {ct}{array_type}{ot}, i32, i32"),
                    READS,
                );
                (
                    "{ <4 x float>, i8 }",
                    format!(
                        "{f}({ty} {t}, {st} {s}, {ct} {coord}{array}{offset}, i32 {component}, i32 0)"
                    ),
                )
            }
            _ => return Err("a sample of a kind the AIR emitter does not know"),
        };
        let r = self.ins(&format!("call {ret} {call}"));
        if compare {
            let x = self.ins(&format!("extractvalue {{ float, i8 }} {r}, 0"));
            let x = self.ins(&format!("bitcast float {x} to i32"));
            self.members_from(i, |_, _| Ok(x.clone()))
        } else {
            let x = self.ins(&format!("extractvalue {{ <4 x float>, i8 }} {r}, 0"));
            self.members_of_vector(i, &x, true)
        }
    }

    // -----------------------------------------------------------------------------------
    // Outputs

    /// What output component `key` holds at the end of block `b`.
    fn output_at_end(&mut self, key: (bool, usize, usize), b: usize, ty: &'static str) -> String {
        if let Some(v) = self.stores.get(&key).and_then(|s| s.get(&b)) {
            return v.clone();
        }
        self.output_at_start(key, b, ty)
    }

    fn output_at_start(&mut self, key: (bool, usize, usize), b: usize, ty: &'static str) -> String {
        if let Some(v) = self.out_memo.get(&(key.0, key.1, key.2, b)) {
            return v.clone();
        }
        let preds = self.preds[b].clone();
        let value = if preds.is_empty() {
            // (nothing stored on the way: zero, as a cleared output)
            if ty == "float" {
                float(0)
            } else {
                "0".to_owned()
            }
        } else if preds.len() == 1 {
            self.output_at_end(key, preds[0], ty)
        } else {
            let name = format!("%o{}.{}.{}.{b}", u8::from(key.0), key.1, key.2);
            self.out_memo.insert((key.0, key.1, key.2, b), name.clone());
            let incoming: Vec<String> = preds
                .iter()
                .map(|&p| format!("[ {}, %b{p} ]", self.output_at_end(key, p, ty)))
                .collect();
            self.out_phis[b].push(format!("  {name} = phi {ty} {}", incoming.join(", ")));
            name
        };
        self.out_memo
            .insert((key.0, key.1, key.2, b), value.clone());
        value
    }

    /// Narrow a 32-bit float/i32 component into a `StageSlot`'s scalar type (`half`/`i16` if `half`).
    fn narrow_for_slot(&mut self, slot: &StageSlot, v: String) -> String {
        if !slot.half {
            v
        } else if slot.is_float {
            self.ins(&format!("fptrunc float {v} to half"))
        } else {
            self.ins(&format!("trunc i32 {v} to i16"))
        }
    }

    fn zero_for_slot(slot: &StageSlot) -> String {
        match slot.scalar {
            "float" => float(0),
            "half" => "0xH0000".to_owned(),
            _ => "0".to_owned(),
        }
    }

    /// Look up any component of a packed mesh slot stored in a dominating block with the same `index`.
    fn mesh_dom_comp(
        &self,
        b: usize,
        primitive: bool,
        slot_idx: usize,
        index: &str,
        col: usize,
    ) -> Option<String> {
        let mut cur = b;
        let key = (primitive, slot_idx, index.to_owned());
        loop {
            let parent = self.idom[cur];
            if parent == cur || parent == usize::MAX {
                return None;
            }
            cur = parent;
            if let Some(prev) = self.mesh_written[cur].get(&key) {
                if let Some(v) = &prev[col] {
                    return Some(v.clone());
                }
            }
        }
    }

    /// A mesh stage's stores of block `b` go to the mesh, one packed slot at a time.
    fn mesh_flush(&mut self, b: usize) -> R<()> {
        let pending = std::mem::take(&mut self.pending);
        let mt = "%struct._mesh_t addrspace(7)*";
        for (which, index, mut comps) in pending {
            match which {
                MeshPending::Slot(primitive, slot_idx) => {
                    let slot = if primitive {
                        self.prim_out_slots[slot_idx].clone()
                    } else {
                        self.vtx_out_slots[slot_idx].clone()
                    };
                    for k in 0..slot.cols {
                        if comps[k].is_none() {
                            comps[k] = self.mesh_dom_comp(b, primitive, slot_idx, &index, k);
                        }
                    }
                    self.mesh_written[b]
                        .insert((primitive, slot_idx, index.clone()), comps.clone());
                    let zero = Self::zero_for_slot(&slot);
                    let mut parts = Vec::with_capacity(slot.cols);
                    for k in 0..slot.cols {
                        let c = match comps[k].clone() {
                            Some(v) => self.narrow_for_slot(&slot, v),
                            None => zero.clone(),
                        };
                        parts.push(c);
                    }
                    let v = self.vector(slot.scalar, &parts);
                    let suffix = match (slot.scalar, slot.cols) {
                        ("float", 1) => "f32".to_owned(),
                        ("float", n) => format!("v{n}f32"),
                        ("half", 1) => "f16".to_owned(),
                        ("half", n) => format!("v{n}f16"),
                        ("i16", 1) => "i16".to_owned(),
                        ("i16", n) => format!("v{n}i16"),
                        (_, 1) => "i32".to_owned(),
                        (_, n) => format!("v{n}i32"),
                    };
                    let what = if primitive { "primitive" } else { "vertex" };
                    let f = self.declare(
                        &format!("air.set_{what}_data_mesh.{suffix}"),
                        "void",
                        &format!("{mt}, i32, i32, {}", slot.ty),
                        NONE,
                    );
                    self.line(&format!(
                        "call void {f}({mt} %mesh, i32 {slot_idx}, i32 {index}, {} {v})",
                        slot.ty
                    ));
                }
                MeshPending::Sys(primitive, id) => {
                    let e = if primitive {
                        &self.s.prims[id]
                    } else {
                        &self.s.outputs[id]
                    };
                    let (kind, cols) = (e.kind, usize::from(e.cols.clamp(1, 4)));
                    let (scalar, _, _) = sig_types(e);
                    let zero = if scalar == "float" {
                        float(0)
                    } else {
                        "0".to_owned()
                    };
                    let part = |k: usize| comps[k].clone().unwrap_or_else(|| zero.clone());
                    match kind {
                        3 => {
                            let parts: Vec<String> = (0..4).map(part).collect();
                            let v = self.vector("float", &parts);
                            let f = self.declare(
                                "air.set_position_mesh",
                                "void",
                                &format!("{mt}, i32, <4 x float>"),
                                NONE,
                            );
                            self.line(&format!(
                                "call void {f}({mt} %mesh, i32 {index}, <4 x float> {v})"
                            ));
                        }
                        6 => {
                            let before: usize = self.s.outputs[..id]
                                .iter()
                                .filter(|o| o.kind == 6)
                                .map(|o| usize::from(o.cols))
                                .sum();
                            let f = self.declare(
                                "air.set_clip_distance_mesh",
                                "void",
                                &format!("{mt}, i32, i32, float"),
                                NONE,
                            );
                            for k in 0..cols {
                                if let Some(v) = &comps[k] {
                                    self.line(&format!(
                                        "call void {f}({mt} %mesh, i32 {}, i32 {index}, float {v})",
                                        before + k
                                    ));
                                }
                            }
                        }
                        4 => {
                            let f = self.declare(
                                "air.set_render_target_array_index_mesh.i32",
                                "void",
                                &format!("{mt}, i32, i32"),
                                NONE,
                            );
                            self.line(&format!(
                                "call void {f}({mt} %mesh, i32 {index}, i32 {})",
                                part(0)
                            ));
                        }
                        _ => return Err("a mesh output the AIR emitter does not know"),
                    }
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Instructions

    fn inst(&mut self, b: usize, i: usize) -> R<()> {
        let m = self.m;
        let inst = &m.insts[i];
        match &inst.op {
            Op::Phi(_) => Ok(()),
            Op::Bin(op, x, y) => {
                let ty = self.tname(inst.ty)?;
                let name = match (op, ty == "float") {
                    (Bin::Add, true) => "fadd",
                    (Bin::Sub, true) => "fsub",
                    (Bin::Mul, true) => "fmul",
                    (Bin::SDiv, true) => "fdiv",
                    (_, true) => return Err("a float operation the AIR emitter does not know"),
                    (Bin::Add, _) => "add",
                    (Bin::Sub, _) => "sub",
                    (Bin::Mul, _) => "mul",
                    (Bin::UDiv, _) => "udiv",
                    (Bin::SDiv, _) => "sdiv",
                    (Bin::URem, _) => "urem",
                    (Bin::Shl, _) => "shl",
                    (Bin::LShr, _) => "lshr",
                    (Bin::AShr, _) => "ashr",
                    (Bin::And, _) => "and",
                    (Bin::Or, _) => "or",
                    (Bin::Xor, _) => "xor",
                };
                self.line(&format!(
                    "%v{i} = {name} {ty} {}, {}",
                    self.val(*x),
                    self.val(*y)
                ));
                Ok(())
            }
            Op::Cast(op, x) => {
                let name = match op {
                    Cast::Trunc => "trunc",
                    Cast::ZExt => "zext",
                    Cast::SExt => "sext",
                    Cast::FpToUi => "fptoui",
                    Cast::FpToSi => "fptosi",
                    Cast::UiToFp => "uitofp",
                    Cast::SiToFp => "sitofp",
                    Cast::Bitcast => "bitcast",
                };
                self.line(&format!(
                    "%v{i} = {name} {} to {}",
                    self.tv(*x)?,
                    self.tname(inst.ty)?
                ));
                Ok(())
            }
            Op::Cmp(p, x, y) => {
                let (kind, name) = match *p {
                    pred::FALSE => ("fcmp", "false"),
                    pred::OEQ => ("fcmp", "oeq"),
                    pred::OGT => ("fcmp", "ogt"),
                    pred::OGE => ("fcmp", "oge"),
                    pred::OLT => ("fcmp", "olt"),
                    pred::OLE => ("fcmp", "ole"),
                    pred::ONE => ("fcmp", "one"),
                    pred::ORD => ("fcmp", "ord"),
                    pred::UNO => ("fcmp", "uno"),
                    pred::UEQ => ("fcmp", "ueq"),
                    pred::UGT => ("fcmp", "ugt"),
                    pred::UGE => ("fcmp", "uge"),
                    pred::ULT => ("fcmp", "ult"),
                    pred::ULE => ("fcmp", "ule"),
                    pred::UNE => ("fcmp", "une"),
                    pred::TRUE => ("fcmp", "true"),
                    pred::EQ => ("icmp", "eq"),
                    pred::NE => ("icmp", "ne"),
                    pred::IUGT => ("icmp", "ugt"),
                    pred::IUGE => ("icmp", "uge"),
                    pred::IULT => ("icmp", "ult"),
                    pred::IULE => ("icmp", "ule"),
                    pred::SGT => ("icmp", "sgt"),
                    pred::SGE => ("icmp", "sge"),
                    pred::SLT => ("icmp", "slt"),
                    pred::SLE => ("icmp", "sle"),
                    _ => return Err("a comparison the AIR emitter does not know"),
                };
                self.line(&format!(
                    "%v{i} = {kind} {name} {}, {}",
                    self.tv(*x)?,
                    self.val(*y)
                ));
                Ok(())
            }
            Op::Select(c, t, f) => {
                self.line(&format!(
                    "%v{i} = select i1 {}, {}, {}",
                    self.val(*c),
                    self.tv(*t)?,
                    self.tv(*f)?
                ));
                Ok(())
            }
            Op::Extract(agg, k) => {
                // (the others are the member itself: `prepare`)
                if !self.alias.contains_key(&(i as u32)) {
                    let V::Inst(a) = agg else {
                        return Err("a member of a constant");
                    };
                    self.line(&format!("%v{i} = bitcast i32 %v{a}.{k} to float"));
                }
                Ok(())
            }
            Op::Gep(arr, p, idx) => {
                let V::Global(g) = p else {
                    return Err("an address that is not an element of a table");
                };
                let TypeDef::Array(n, elem) = self.tdef(*arr) else {
                    return Err("an address into something that is not a table");
                };
                let space = if m.globals[*g as usize].init.is_some() {
                    2
                } else {
                    3
                };
                let index = self.val(*idx.last().ok_or("an address without an index")?);
                self.line(&format!("%v{i} = getelementptr inbounds [{n} x {0}], [{n} x {0}] addrspace({space})* @g{g}, i32 0, i32 {index}", self.tname(*elem)?));
                Ok(())
            }
            Op::Load(p) => {
                let (ty, space) = self.pointee(*p)?;
                self.line(&format!(
                    "%v{i} = load {ty}, {ty} addrspace({space})* {}, align 4",
                    self.val(*p)
                ));
                Ok(())
            }
            Op::Store(p, v) => {
                let (ty, space) = self.pointee(*p)?;
                self.line(&format!(
                    "store {}, {ty} addrspace({space})* {}, align 4",
                    self.tv(*v)?,
                    self.val(*p)
                ));
                Ok(())
            }
            Op::AtomicRmw(op, p, v) => {
                let (ty, space) = self.pointee(*p)?;
                let name = match op {
                    Rmw::Xchg => "xchg",
                    Rmw::Add => "add",
                    Rmw::Sub => "sub",
                    Rmw::And => "and",
                    Rmw::Or => "or",
                    Rmw::Xor => "xor",
                    Rmw::Max => "max",
                    Rmw::Min => "min",
                    Rmw::UMax => "umax",
                    Rmw::UMin => "umin",
                };
                if space == 3 && ablate_air("sync") {
                    let (ptr, x) = (self.val(*p), self.val(*v));
                    self.line(&format!(
                        "%v{i} = load {ty}, {ty} addrspace(3)* {ptr}, align 4"
                    ));
                    let new = match op {
                        Rmw::Xchg => x,
                        Rmw::Add | Rmw::Sub | Rmw::And | Rmw::Or | Rmw::Xor => {
                            self.ins(&format!("{name} {ty} %v{i}, {x}"))
                        }
                        Rmw::Max | Rmw::Min | Rmw::UMax | Rmw::UMin => {
                            let cmp = match op {
                                Rmw::Max => "sgt",
                                Rmw::Min => "slt",
                                Rmw::UMax => "ugt",
                                _ => "ult",
                            };
                            let t = self.ins(&format!("icmp {cmp} {ty} %v{i}, {x}"));
                            self.ins(&format!("select i1 {t}, {ty} %v{i}, {ty} {x}"))
                        }
                    };
                    self.line(&format!(
                        "store {ty} {new}, {ty} addrspace(3)* {ptr}, align 4"
                    ));
                    return Ok(());
                }
                self.line(&format!(
                    "%v{i} = atomicrmw {name} {ty} addrspace({space})* {}, {} seq_cst",
                    self.val(*p),
                    self.tv(*v)?
                ));
                Ok(())
            }
            Op::CmpXchg(p, expected, new) => {
                let (ty, space) = self.pointee(*p)?;
                let pair = self.ins(&format!(
                    "cmpxchg {ty} addrspace({space})* {}, {}, {} seq_cst seq_cst",
                    self.val(*p),
                    self.tv(*expected)?,
                    self.tv(*new)?
                ));
                let used = self.members.get(&(i as u32)).copied().unwrap_or(0);
                if used & 1 != 0 {
                    self.line(&format!("%v{i}.0 = extractvalue {{ {ty}, i1 }} {pair}, 0"));
                }
                if used & 2 != 0 {
                    self.line(&format!("%v{i}.1 = extractvalue {{ {ty}, i1 }} {pair}, 1"));
                }
                Ok(())
            }
            Op::Call(f, args) => self.call(b, i, *f, args),
        }
    }

    /// What an address of the program points at: the element's type and address space.
    fn pointee(&self, p: V) -> R<(&'static str, u32)> {
        let V::Inst(i) = p else {
            return Err("an address that is not an element of a table");
        };
        let Op::Gep(arr, V::Global(g), _) = &self.m.insts[i as usize].op else {
            return Err("an address that is not an element of a table");
        };
        let TypeDef::Array(_, elem) = self.tdef(*arr) else {
            return Err("an address into something that is not a table");
        };
        Ok((
            self.tname(*elem)?,
            if self.m.globals[*g as usize].init.is_some() {
                2
            } else {
                3
            },
        ))
    }

    /// A call of a one-result AIR function over scalars.
    fn simple(&mut self, i: usize, name: &str, ty: &str, args: &[String], attrs: u8, fast: bool) {
        let params = vec![ty; args.len()].join(", ");
        let f = self.declare(name, ty, &params, attrs);
        let list: Vec<String> = args.iter().map(|a| format!("{ty} {a}")).collect();
        self.line(&format!(
            "%v{i} = call {}{ty} {f}({})",
            if fast { "fast " } else { "" },
            list.join(", ")
        ));
    }

    fn call(&mut self, b: usize, i: usize, f: u32, args: &[V]) -> R<()> {
        let m = self.m;
        let name = m.funcs[f as usize].name.as_str();
        let Some(op) = name.strip_prefix("dx.op.") else {
            return Err("a call of something that is not a dx.op");
        };
        let (base, overload) = op.split_once('.').unwrap_or((op, ""));
        let code = m.int_value(args[0]).unwrap_or(0);
        let void = matches!(self.tdef(m.insts[i].ty), TypeDef::Void);
        match base {
            "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" => Ok(()),
            "threadIdInGroup" | "groupId" | "threadId" => {
                let c = m
                    .int_value(args[1])
                    .ok_or("a thread id's component chosen at run time")?
                    .clamp(0, 2);
                match base {
                    "threadIdInGroup" => {
                        self.line(&format!("%v{i} = extractelement <3 x i32> %lid, i64 {c}"))
                    }
                    "groupId" => {
                        self.line(&format!("%v{i} = extractelement <3 x i32> %gid, i64 {c}"))
                    }
                    _ => {
                        let size = self
                            .s
                            .threads
                            .ok_or("a thread id outside a compute program")?
                            [c as usize];
                        let g = self.ins(&format!("extractelement <3 x i32> %gid, i64 {c}"));
                        let l = self.ins(&format!("extractelement <3 x i32> %lid, i64 {c}"));
                        let g = self.ins(&format!("mul i32 {g}, {size}"));
                        self.line(&format!("%v{i} = add i32 {g}, {l}"));
                    }
                }
                Ok(())
            }
            "flattenedThreadIdInGroup" => {
                self.line(&format!("%v{i} = or i32 %flat, 0"));
                Ok(())
            }
            "waveGetLaneIndex" => {
                self.line(&format!("%v{i} = or i32 %lane, 0"));
                Ok(())
            }
            "isHelperLane" => {
                let f = self.declare("air.simd_is_helper_thread", "i1", "", WAVE);
                self.line(&format!("%v{i} = call i1 {f}()"));
                Ok(())
            }
            "primitiveID" => {
                self.line(&format!("%v{i} = or i32 %prim, 0"));
                Ok(())
            }
            "waveAnyTrue" | "waveAllTrue" => {
                let x = self.val(args[1]);
                self.simple(
                    i,
                    if base == "waveAnyTrue" {
                        "air.simd_any"
                    } else {
                        "air.simd_all"
                    },
                    "i1",
                    &[x],
                    WAVE,
                    false,
                );
                Ok(())
            }
            "waveActiveBallot" => {
                let x = self.val(args[1]);
                let f = self.declare("air.simd_ballot.i32", "i32", "i1", WAVE);
                let r = self.ins(&format!("call i32 {f}(i1 {x})"));
                // (the host's waves are 32 lanes: the upper words are empty)
                self.members_from(i, |_, k| {
                    Ok(if k == 0 { r.clone() } else { "0".to_owned() })
                })
            }
            "waveReadLaneFirst" | "waveReadLaneAt" | "quadReadLaneAt" | "quadOp" => {
                let ty = self.vt(args[1])?;
                let suffix = if ty == "float" { "f32" } else { "u.i32" };
                let x = self.val(args[1]);
                if base == "waveReadLaneFirst" {
                    self.simple(
                        i,
                        &format!("air.simd_broadcast_first.{suffix}"),
                        ty,
                        &[x],
                        WAVE,
                        false,
                    );
                    return Ok(());
                }
                let lane = match base {
                    "quadOp" => format!(
                        "{}",
                        m.int_value(args[2])
                            .ok_or("a quad operation chosen at run time")?
                            + 1
                    ),
                    _ => {
                        let l = self.val(args[2]);
                        self.ins(&format!("trunc i32 {l} to i16"))
                    }
                };
                let name = match base {
                    "waveReadLaneAt" => "simd_shuffle",
                    "quadReadLaneAt" => "quad_shuffle",
                    _ => "quad_shuffle_xor",
                };
                let f = self.declare(
                    &format!("air.{name}.{suffix}"),
                    ty,
                    &format!("{ty}, i16"),
                    WAVE,
                );
                self.line(&format!("%v{i} = call {ty} {f}({ty} {x}, i16 {lane})"));
                Ok(())
            }
            "waveActiveBit" => {
                let name = match m.int_value(args[2]) {
                    Some(0) => "air.simd_and.u.i32",
                    Some(1) => "air.simd_or.u.i32",
                    Some(2) => "air.simd_xor.u.i32",
                    _ => return Err("a wave bit operation the AIR emitter does not know"),
                };
                let x = self.val(args[1]);
                self.simple(i, name, "i32", &[x], WAVE, false);
                Ok(())
            }
            "waveActiveOp" | "wavePrefixOp" => {
                let ty = self.vt(args[1])?;
                let signed = m.int_value(args[3]) == Some(0);
                let name = match (base, m.int_value(args[2])) {
                    ("waveActiveOp", Some(0)) => "simd_sum",
                    ("waveActiveOp", Some(1)) => "simd_product",
                    ("waveActiveOp", Some(2)) => "simd_min",
                    ("waveActiveOp", Some(3)) => "simd_max",
                    ("wavePrefixOp", Some(0)) => "simd_prefix_exclusive_sum",
                    ("wavePrefixOp", Some(1)) => "simd_prefix_exclusive_product",
                    _ => return Err("a wave operation the AIR emitter does not know"),
                };
                let suffix = match (ty, signed && matches!(name, "simd_min" | "simd_max")) {
                    ("float", _) => "f32",
                    ("i32", true) => "s.i32",
                    ("i32", false) => "u.i32",
                    _ => return Err("a wave operation on a type the AIR emitter does not know"),
                };
                let x = self.val(args[1]);
                self.simple(i, &format!("air.{name}.{suffix}"), ty, &[x], WAVE, false);
                Ok(())
            }
            "barrier" => {
                // 1: the group's threads meet; 8: with what they wrote to shared memory seen;
                // 2, 4: with what they wrote to buffers seen. A fence without a meeting has
                // no form here and needs none.
                let mode = m.int_value(args[1]).unwrap_or(1);
                if mode & 1 != 0 && !ablate_air("sync") {
                    let flags =
                        (if mode & 8 != 0 { 2 } else { 0 }) | (if mode & 6 != 0 { 1 } else { 0 });
                    let f = self.declare("air.wg.barrier", "void", "i32, i32", WAVE);
                    self.line(&format!("call void {f}(i32 {flags}, i32 1)"));
                }
                Ok(())
            }
            "discard" => {
                self.discards = true;
                self.line(&format!("call void @xh_discard(i1 {})", self.val(args[1])));
                Ok(())
            }
            "unary" | "unaryBits" => {
                let x = self.val(args[1]);
                let name = match code {
                    6 => "fabs",
                    7 => "saturate",
                    12 => "cos",
                    13 => "sin",
                    14 => "tan",
                    15 => "acos",
                    16 => "asin",
                    17 => "atan",
                    21 => "exp2",
                    22 => "fract",
                    23 => "log2",
                    24 => "sqrt",
                    25 => "rsqrt",
                    26 => "rint",
                    27 => "floor",
                    28 => "ceil",
                    29 => "trunc",
                    30 => {
                        self.simple(i, "air.reverse_bits.i32", "i32", &[x], PURE, false);
                        return Ok(());
                    }
                    31 => {
                        self.simple(i, "air.popcount.i32", "i32", &[x], PURE, false);
                        return Ok(());
                    }
                    32..=34 => {
                        // The first set bit from the bottom (32), from the top (33), or the
                        // first that differs from the sign (34); all ones for none.
                        let y = if code == 34 {
                            let negative = self.ins(&format!("icmp slt i32 {x}, 0"));
                            let not = self.ins(&format!("xor i32 {x}, -1"));
                            self.ins(&format!("select i1 {negative}, i32 {not}, i32 {x}"))
                        } else {
                            x
                        };
                        let f = self.declare(
                            if code == 32 {
                                "air.ctz.i32"
                            } else {
                                "air.clz.i32"
                            },
                            "i32",
                            "i32, i1",
                            PLAIN,
                        );
                        let n = self.ins(&format!("call i32 {f}(i32 {y}, i1 false)"));
                        let none = self.ins(&format!("icmp eq i32 {y}, 0"));
                        self.line(&format!("%v{i} = select i1 {none}, i32 -1, i32 {n}"));
                        return Ok(());
                    }
                    _ => return Err("a unary dx.op the AIR emitter does not know"),
                };
                self.simple(
                    i,
                    &format!("air.fast_{name}.f32"),
                    "float",
                    &[x],
                    PURE,
                    true,
                );
                Ok(())
            }
            "binary" => {
                let (x, y) = (self.val(args[1]), self.val(args[2]));
                let (name, ty, fast) = match (code, overload) {
                    (35, "f32") => ("air.fast_fmax.f32", "float", true),
                    (36, "f32") => ("air.fast_fmin.f32", "float", true),
                    (37, "i32") => ("air.max.s.i32", "i32", false),
                    (38, "i32") => ("air.min.s.i32", "i32", false),
                    (39, "i32") => ("air.max.u.i32", "i32", false),
                    (40, "i32") => ("air.min.u.i32", "i32", false),
                    _ => return Err("a binary dx.op the AIR emitter does not know"),
                };
                self.simple(i, name, ty, &[x, y], PURE, fast);
                Ok(())
            }
            "tertiary" => {
                let (x, y, z) = (self.val(args[1]), self.val(args[2]), self.val(args[3]));
                match code {
                    46 | 47 => self.simple(i, "air.fma.f32", "float", &[x, y, z], PURE, true),
                    48 | 49 => {
                        let p = self.ins(&format!("mul i32 {x}, {y}"));
                        self.line(&format!("%v{i} = add i32 {p}, {z}"));
                    }
                    _ => return Err("a ternary dx.op the AIR emitter does not know"),
                }
                Ok(())
            }
            "legacyF16ToF32" => {
                let x = self.val(args[1]);
                let h = self.ins(&format!("trunc i32 {x} to i16"));
                let h = self.ins(&format!("bitcast i16 {h} to half"));
                let f = self.declare("air.convert.f.f32.f.f16", "float", "half", PURE);
                self.line(&format!("%v{i} = call fast float {f}(half {h})"));
                Ok(())
            }
            "legacyF32ToF16" => {
                let x = self.val(args[1]);
                let h = self.ins(&format!("fptrunc float {x} to half"));
                let h = self.ins(&format!("bitcast half {h} to i16"));
                self.line(&format!("%v{i} = zext i16 {h} to i32"));
                Ok(())
            }
            "dot4AddPacked" => {
                let (mut sum, x, y) = (self.val(args[1]), self.val(args[2]), self.val(args[3]));
                for k in 0..4 {
                    let byte = |e: &mut Self, v: &str| {
                        if code == 163 {
                            let up = e.ins(&format!("shl i32 {v}, {}", 24 - 8 * k));
                            e.ins(&format!("ashr i32 {up}, 24"))
                        } else {
                            let down = e.ins(&format!("lshr i32 {v}, {}", 8 * k));
                            e.ins(&format!("and i32 {down}, 255"))
                        }
                    };
                    let (p, q) = (byte(self, &x), byte(self, &y));
                    let product = self.ins(&format!("mul i32 {p}, {q}"));
                    sum = self.ins(&format!("add i32 {sum}, {product}"));
                }
                self.line(&format!("%v{i} = or i32 {sum}, 0"));
                Ok(())
            }
            "cbufferLoadLegacy" => {
                let h = self.handle(args[1])?;
                if h.source == Source::UserData {
                    let dwords = self.s.user_data.next_multiple_of(4);
                    let row = m.int_value(args[2]);
                    let dynamic = self.val(args[2]);
                    return self.members_from(i, |e, k| {
                        Ok(match row {
                            Some(row) if (row as u32) * 4 + k < dwords => {
                                e.constant_load("%ab", (row as u32 * 4 + k) * 4, "i32", false)
                            }
                            Some(_) => "0".to_owned(),
                            None => {
                                let at = e.ins(&format!("shl i32 {dynamic}, 2"));
                                let at = e.ins(&format!("or i32 {at}, {k}"));
                                let f = e.declare("air.min.u.i32", "i32", "i32, i32", PURE);
                                let at = e.ins(&format!(
                                    "call i32 {f}(i32 {at}, i32 {})",
                                    dwords.saturating_sub(1)
                                ));
                                let at = e.ins(&format!("zext i32 {at} to i64"));
                                let base =
                                    e.ins("bitcast i8 addrspace(2)* %ab to i32 addrspace(2)*");
                                let p = e.ins(&format!(
                                    "getelementptr inbounds i32, i32 addrspace(2)* {base}, i64 {at}"
                                ));
                                let inv = e.invariant();
                                e.ins(&format!("load i32, i32 addrspace(2)* {p}, align 4{inv}"))
                            }
                        })
                    });
                }
                let buffer = self.buffer(&h)?;
                let row = self.val(args[2]);
                let at = self.ins(&format!("shl i32 {row}, 4"));
                let inv = if ablate_air("cb") {
                    ", !invariant.load !98"
                } else {
                    ""
                };
                if !merged_loads() {
                    return self.members_from(i, |e, k| {
                        let at = e.ins(&format!("add i32 {at}, {}", 4 * k));
                        let (p, ok) = e.dwords_load(&buffer, &at, 0);
                        let v = e.ins(&format!("load i32, i32 addrspace(1)* {p}, align 4{inv}"));
                        Ok(e.kept(&ok, v))
                    });
                }
                let first = self
                    .last_member(i, 15)
                    .map(|last| self.dwords_load(&buffer, &at, last));
                self.members_from(i, |e, k| {
                    let Some((first, ok)) = &first else {
                        return Ok("0".to_owned());
                    };
                    let p = e.dword_of(first, k);
                    let v = e.ins(&format!("load i32, i32 addrspace(1)* {p}, align 4{inv}"));
                    Ok(e.kept(ok, v))
                })
            }
            "rawBufferLoad" => {
                let h = self.handle(args[1])?;
                // Direct bind: what the host's side buffer of strides and view addresses
                // holds for a slot is in the slot's own record.
                if self.cfg.direct_bind
                    && self.cfg.direct_strides
                    && h.source == Source::RootSrv(SLOT_STRIDES)
                {
                    return self.direct_slot_words(i, args[2]);
                }
                let at = self.offset(&h, args[2], args[3]);
                let mask = m.int_value(args[4]).unwrap_or(15) as u32;
                let buffer = self.buffer(&h)?;
                if !merged_loads() {
                    return self.members_from(i, |e, k| {
                        if mask >> k & 1 == 0 {
                            return Ok("0".to_owned());
                        }
                        let at = if k == 0 {
                            at.clone()
                        } else {
                            e.ins(&format!("add i32 {at}, {}", 4 * k))
                        };
                        let (p, ok) = e.dwords_load(&buffer, &at, 0);
                        let v = e.ins(&format!("load i32, i32 addrspace(1)* {p}, align 4"));
                        Ok(e.kept(&ok, v))
                    });
                }
                let first = self
                    .last_member(i, mask)
                    .map(|last| self.dwords_load(&buffer, &at, last));
                self.members_from(i, |e, k| {
                    let Some((first, ok)) = first.as_ref().filter(|_| mask >> k & 1 != 0) else {
                        return Ok("0".to_owned());
                    };
                    let p = e.dword_of(first, k);
                    let v = e.ins(&format!("load i32, i32 addrspace(1)* {p}, align 4"));
                    Ok(e.kept(ok, v))
                })
            }
            "rawBufferStore" => {
                let h = self.handle(args[1])?;
                let at = self.offset(&h, args[2], args[3]);
                let mask = m.int_value(args[8]).unwrap_or(15) as u32;
                let buffer = self.buffer(&h)?;
                let stored = mask & 15;
                let first = (merged_loads() && stored != 0)
                    .then(|| self.dwords(&buffer, &at, 31 - stored.leading_zeros(), true));
                for k in 0..4u32 {
                    if mask >> k & 1 == 0 {
                        continue;
                    }
                    let x = self.bits(args[4 + k as usize])?;
                    let p = match &first {
                        Some(first) => self.dword_of(first, k),
                        None => {
                            let to = if k == 0 {
                                at.clone()
                            } else {
                                self.ins(&format!("add i32 {at}, {}", 4 * k))
                            };
                            self.dword(&buffer, &to, true)
                        }
                    };
                    self.line(&format!("store i32 {x}, i32 addrspace(1)* {p}, align 4"));
                }
                Ok(())
            }
            "atomicBinOp" | "atomicCompareExchange" => self.atomic(i, base, overload, args, void),
            "bufferLoad" | "textureLoad" => {
                let h = self.handle(args[1])?;
                let kind = h.kind();
                let (name, ty, t, tex_entry) = self.texture(&h, false)?;
                let (suffix, vt) = Self::texel_type(h.elem());
                let access = if h.uav() { 3 } else { 0 };
                if h.uav() {
                    // (what this thread stored through the view is seen: the converter's fence)
                    let f = self.declare(&format!("air.fence_{name}"), "void", &ty, PLAIN);
                    self.line(&format!("call void {f}({ty} {t})"));
                }
                let level = if base == "bufferLoad" || self.is_undef(args[2]) {
                    "0".to_owned()
                } else {
                    self.val(args[2])
                };
                let coords = if base == "bufferLoad" {
                    &args[2..3]
                } else {
                    &args[3..6]
                };
                let (ct, mut at) = self.texel_at(kind, coords)?;
                if kind == 10 {
                    let first = self.typed_buffer_first(&tex_entry);
                    at = self.ins(&format!("add i32 {at}, {first}"));
                }
                let slice = |e: &Self, v: V| {
                    if e.is_undef(v) {
                        "0".to_owned()
                    } else {
                        e.val(v)
                    }
                };
                let (params, list) = match kind {
                    10 => (
                        format!("{ty}, i32, i32"),
                        format!("{ty} {t}, i32 {at}, i32 {access}"),
                    ),
                    1 | 2 | 3 | 4 => (
                        format!("{ty}, {ct}, i32, i32"),
                        format!("{ty} {t}, {ct} {at}, i32 {level}, i32 {access}"),
                    ),
                    6 => (
                        format!("{ty}, i32, i32, i32, i32"),
                        format!(
                            "{ty} {t}, i32 {at}, i32 {}, i32 {level}, i32 {access}",
                            slice(self, args[4])
                        ),
                    ),
                    7 | 8 => (
                        format!("{ty}, {ct}, i32, i32, i32"),
                        format!(
                            "{ty} {t}, {ct} {at}, i32 {}, i32 {level}, i32 {access}",
                            slice(self, args[5])
                        ),
                    ),
                    _ => {
                        return Err(
                            "a texel read of a texture shape the AIR emitter does not know",
                        );
                    }
                };
                let ret = format!("{{ {vt}, i8 }}");
                let f = self.declare(&format!("air.read_{name}.{suffix}"), &ret, &params, READS);
                let r = self.ins(&format!("call {ret} {f}({list})"));
                let x = self.ins(&format!("extractvalue {ret} {r}, 0"));
                self.members_of_vector(i, &x, vt == "<4 x float>")
            }
            "bufferStore" | "textureStore" => {
                let h = self.handle(args[1])?;
                let kind = h.kind();
                let (name, ty, t, tex_entry) = self.texture(&h, false)?;
                let (suffix, vt) = Self::texel_type(h.elem());
                let (coords, values) = if base == "bufferStore" {
                    (&args[2..3], &args[4..8])
                } else {
                    (&args[2..5], &args[5..9])
                };
                let parts: Vec<String> = if vt == "<4 x float>" {
                    values.iter().map(|&v| self.as_float(v)).collect()
                } else {
                    values.iter().map(|&v| self.bits(v)).collect::<R<_>>()?
                };
                let texel = self.vector(if vt == "<4 x float>" { "float" } else { "i32" }, &parts);
                let (ct, mut at) = self.texel_at(kind, coords)?;
                if kind == 10 {
                    let first = self.typed_buffer_first(&tex_entry);
                    at = self.ins(&format!("add i32 {at}, {first}"));
                }
                let slice = |e: &Self, v: V| {
                    if e.is_undef(v) {
                        "0".to_owned()
                    } else {
                        e.val(v)
                    }
                };
                let (params, list) = match kind {
                    10 => (
                        format!("{ty}, i32, {vt}, i32"),
                        format!("{ty} {t}, i32 {at}, {vt} {texel}, i32 3"),
                    ),
                    1 | 2 | 4 => (
                        format!("{ty}, {ct}, {vt}, i32, i32"),
                        format!("{ty} {t}, {ct} {at}, {vt} {texel}, i32 0, i32 3"),
                    ),
                    6 => (
                        format!("{ty}, i32, i32, {vt}, i32, i32"),
                        format!(
                            "{ty} {t}, i32 {at}, i32 {}, {vt} {texel}, i32 0, i32 3",
                            slice(self, args[3])
                        ),
                    ),
                    7 => (
                        format!("{ty}, {ct}, i32, {vt}, i32, i32"),
                        format!(
                            "{ty} {t}, {ct} {at}, i32 {}, {vt} {texel}, i32 0, i32 3",
                            slice(self, args[4])
                        ),
                    ),
                    _ => {
                        return Err(
                            "a texel store to a texture shape the AIR emitter does not know",
                        );
                    }
                };
                let f = self.declare(
                    &format!("air.write_{name}.{suffix}"),
                    "void",
                    &params,
                    WRITES,
                );
                self.line(&format!("call void {f}({list})"));
                Ok(())
            }
            "getDimensions" => {
                let h = self.handle(args[1])?;
                let kind = h.kind();
                if matches!(kind, 11 | 12 | 13) {
                    let buffer = self.buffer(&h)?;
                    let len = buffer.1.ok_or("the size of a root view, which has none")?;
                    let size = if kind == 12 && h.props1 != 0 {
                        self.ins(&format!("udiv i32 {len}, {}", h.props1))
                    } else {
                        len
                    };
                    return self.members_from(i, |_, k| {
                        Ok(if k == 0 { size.clone() } else { "0".to_owned() })
                    });
                }
                let (name, ty, t, tex_entry) = self.texture(&h, false)?;
                let level = if self.is_undef(args[2]) {
                    "0".to_owned()
                } else {
                    self.val(args[2])
                };
                let f = self.declare(&format!("air.is_null_{name}"), "i1", &ty, READS);
                let none = self.ins(&format!("call i1 {f}({ty} {t})"));
                let first = (kind == 10).then(|| self.typed_buffer_first(&tex_entry));
                // What each of the four numbers is, by shape (0: nothing).
                let (levelled, what): (bool, [&str; 4]) = match kind {
                    1 => (true, ["width", "", "", ""]),
                    2 | 5 => (true, ["width", "height", "", "num_mip_levels"]),
                    4 => (true, ["width", "height", "depth", "num_mip_levels"]),
                    7 | 9 => (true, ["width", "height", "array_size", "num_mip_levels"]),
                    10 => (false, ["width", "", "", ""]),
                    _ => return Err("the size of a texture shape the AIR emitter does not know"),
                };
                self.members_from(i, |e, k| {
                    let w = what[k as usize];
                    if w.is_empty() {
                        return Ok("0".to_owned());
                    }
                    let with_level = levelled && matches!(w, "width" | "height" | "depth");
                    let f = e.declare(
                        &format!("air.get_{w}_{name}"),
                        "i32",
                        &if with_level {
                            format!("{ty}, i32")
                        } else {
                            ty.clone()
                        },
                        READS,
                    );
                    let mut n = e.ins(&if with_level {
                        format!("call i32 {f}({ty} {t}, i32 {level})")
                    } else {
                        format!("call i32 {f}({ty} {t})")
                    });
                    if let Some(first) = &first {
                        n = e.ins(&format!("sub i32 {n}, {first}"));
                    }
                    // (no texture there: every size 0, as the converter has it)
                    Ok(e.ins(&format!("select i1 {none}, i32 0, i32 {n}")))
                })
            }
            "sample" | "sampleBias" | "sampleLevel" | "sampleGrad" | "sampleCmp"
            | "sampleCmpLevelZero" | "textureGather" | "calculateLOD" => self.sample(i, base, args),
            "loadInput" => {
                let id = m.int_value(args[1]).ok_or("an input chosen at run time")? as usize;
                let col = m
                    .int_value(args[3])
                    .ok_or("an input's column chosen at run time")?
                    as usize;
                let e = self
                    .s
                    .inputs
                    .get(id)
                    .ok_or("an input the signature does not have")?;
                let (scalar, ty, _) = sig_types(e);
                let part = |em: &mut Self, vector: &str, ty: &str, n: usize, idx: usize| {
                    if n <= 1 {
                        vector.to_owned()
                    } else {
                        em.ins(&format!(
                            "extractelement {ty} {vector}, i64 {}",
                            idx.min(n - 1)
                        ))
                    }
                };
                // The value and its type.
                let (x, have) = match (self.stage, e.kind) {
                    (Stage::Vertex, 0) => (
                        part(self, &format!("%in{id}"), &ty, usize::from(e.cols), col),
                        scalar,
                    ),
                    (Stage::Fragment, 0) => {
                        let &(slot_idx, col_off) = self
                            .frag_in_map
                            .get(&id)
                            .ok_or("a fragment input not in any packed slot")?;
                        let slot = self.frag_in_slots[slot_idx].clone();
                        let raw = part(
                            self,
                            &format!("%ins{slot_idx}"),
                            &slot.ty,
                            slot.cols,
                            col_off + col,
                        );
                        match slot.scalar {
                            "half" => (self.ins(&format!("fpext half {raw} to float")), "float"),
                            "i16" => {
                                let ext = if slot.is_signed { "sext" } else { "zext" };
                                (self.ins(&format!("{ext} i16 {raw} to i32")), "i32")
                            }
                            other => (raw, other),
                        }
                    }
                    (Stage::Vertex, 1) => ("%svid".to_owned(), "i32"),
                    (Stage::Vertex, 2) => ("%siid".to_owned(), "i32"),
                    (Stage::Fragment, 3) => (part(self, "%pos", "<4 x float>", 4, col), "float"),
                    (Stage::Fragment, 4) => ("%rt".to_owned(), "i32"),
                    (Stage::Fragment, 10) => ("%prim".to_owned(), "i32"),
                    (Stage::Fragment, 13) => ("%front".to_owned(), "i1"),
                    (Stage::Fragment, 14) => ("%cov".to_owned(), "i32"),
                    (Stage::Fragment, 15) => ("%sid".to_owned(), "i32"),
                    (Stage::Fragment, 28) => (part(self, "%bary", "<3 x float>", 3, col), "float"),
                    _ => return Err("an input the AIR emitter does not know"),
                };
                let want = self.tname(m.insts[i].ty)?;
                let text = match (have, want) {
                    ("float", "float") => format!("fadd float {x}, {}", float(0x8000_0000)),
                    ("i32", "i32") => format!("or i32 {x}, 0"),
                    ("i1", "i1") => format!("or i1 {x}, false"),
                    ("i1", "i32") => format!("zext i1 {x} to i32"),
                    ("i32", "i1") => format!("icmp ne i32 {x}, 0"),
                    ("float", "i32") | ("i32", "float") => format!("bitcast {have} {x} to {want}"),
                    _ => return Err("an input of a type the AIR emitter does not convert"),
                };
                self.line(&format!("%v{i} = {text}"));
                Ok(())
            }
            "attributeAtVertex" => {
                Err("an input read at a named vertex, which Metal does not have")
            }
            "storeOutput" | "storeVertexOutput" | "storePrimitiveOutput" => {
                let id = m.int_value(args[1]).ok_or("an output chosen at run time")? as usize;
                let col = m
                    .int_value(args[3])
                    .ok_or("an output's column chosen at run time")?
                    as usize;
                let primitive = base == "storePrimitiveOutput";
                let e = if primitive {
                    self.s.prims.get(id)
                } else {
                    self.s.outputs.get(id)
                }
                .ok_or("an output the signature does not have")?;
                // (Metal has no cull distances: such a store is left out)
                if e.kind == 7 {
                    return Ok(());
                }
                let scalar = match e.kind {
                    3 | 6 | 17..=19 => "float",
                    4 | 5 | 14 | 20 => "i32",
                    _ => sig_types(e).0,
                };
                let x = if scalar == "float" {
                    self.as_float(args[4])
                } else {
                    self.bits(args[4])?
                };
                if self.stage == Stage::Mesh {
                    let index = self.val(args[5]);
                    let (key, dst_col) = if e.kind == 0 {
                        let map = if primitive {
                            &self.prim_out_map
                        } else {
                            &self.vtx_out_map
                        };
                        let &(slot_idx, col_off) =
                            map.get(&id).ok_or("a mesh output not in any packed slot")?;
                        (
                            MeshPending::Slot(primitive, slot_idx),
                            (col_off + col).min(3),
                        )
                    } else {
                        (MeshPending::Sys(primitive, id), col.min(3))
                    };
                    let at = match self.pending.iter().position(|p| p.0 == key && p.1 == index) {
                        Some(at) => at,
                        None => {
                            self.pending.push((key, index, [None, None, None, None]));
                            self.pending.len() - 1
                        }
                    };
                    self.pending[at].2[dst_col] = Some(x);
                } else {
                    self.stores
                        .entry((false, id, col.min(3)))
                        .or_default()
                        .insert(b, x);
                }
                Ok(())
            }
            "setMeshOutputCounts" => {
                let n = self.val(args[2]);
                let mt = "%struct._mesh_t addrspace(7)*";
                let f = self.declare(
                    "air.set_primitive_count_mesh",
                    "void",
                    &format!("{mt}, i32"),
                    NONE,
                );
                self.line(&format!("call void {f}({mt} %mesh, i32 {n})"));
                Ok(())
            }
            "emitIndices" => {
                let p = self.val(args[1]);
                let per = if self.s.mesh.is_some_and(|ms| ms.topology == 1) {
                    2
                } else {
                    3
                };
                let mt = "%struct._mesh_t addrspace(7)*";
                let f = self.declare(
                    "air.set_index_mesh",
                    "void",
                    &format!("{mt}, i32, i8"),
                    NONE,
                );
                let first = self.ins(&format!("mul i32 {p}, {per}"));
                for k in 0..per {
                    let at = if k == 0 {
                        first.clone()
                    } else {
                        self.ins(&format!("add i32 {first}, {k}"))
                    };
                    let v = self.val(args[2 + k]);
                    let v = self.ins(&format!("trunc i32 {v} to i8"));
                    self.line(&format!("call void {f}({mt} %mesh, i32 {at}, i8 {v})"));
                }
                Ok(())
            }
            _ => Err("a dx.op the AIR emitter does not know"),
        }
    }

    fn atomic(&mut self, i: usize, base: &str, overload: &str, args: &[V], void: bool) -> R<()> {
        let m = self.m;
        let h = self.handle(args[1])?;
        let exchange = base == "atomicCompareExchange";
        let coords = if exchange { 2 } else { 3 };
        let op = if exchange {
            None
        } else {
            Some(
                m.int_value(args[2])
                    .ok_or("an atomic operation chosen at run time")?,
            )
        };
        // (name, signed)
        let named = |op: i64| -> R<(&'static str, bool)> {
            Ok(match op {
                0 => ("add", false),
                1 => ("and", false),
                2 => ("or", false),
                3 => ("xor", false),
                4 => ("min", true),
                5 => ("max", true),
                6 => ("min", false),
                7 => ("max", false),
                8 => ("xchg", false),
                _ => return Err("an atomic operation the AIR emitter does not know"),
            })
        };
        if matches!(h.kind(), 11 | 12) {
            if overload == "i64" {
                return Err("a 64-bit atomic on a buffer, which Metal does not have");
            }
            let at = self.offset(&h, args[coords], args[coords + 1]);
            let buffer = self.buffer(&h)?;
            let p = self.dword(&buffer, &at, true);
            let pt = "i32 addrspace(1)*";
            let old = match op {
                None => {
                    let slot = self.fresh();
                    let _ = writeln!(self.entry, "  {slot} = alloca i32, align 4");
                    let (expected, new) = (self.val(args[5]), self.val(args[6]));
                    self.line(&format!("store i32 {expected}, i32* {slot}, align 4"));
                    let f = self.declare(
                        "air.atomic.global.cmpxchg.weak.i32",
                        "i32",
                        &format!("{pt}, i32*, i32, i32, i32, i32, i1"),
                        MEMORY,
                    );
                    self.ins(&format!("call i32 {f}({pt} {p}, i32* {slot}, i32 {new}, i32 0, i32 0, i32 2, i1 true)"));
                    self.ins(&format!("load i32, i32* {slot}, align 4"))
                }
                Some(op) => {
                    let (name, signed) = named(op)?;
                    let v = self.val(args[6]);
                    let full = if name == "xchg" {
                        "air.atomic.global.xchg.i32".to_owned()
                    } else {
                        format!(
                            "air.atomic.global.{name}.{}.i32",
                            if signed { "s" } else { "u" }
                        )
                    };
                    let f = self.declare(&full, "i32", &format!("{pt}, i32, i32, i32, i1"), MEMORY);
                    self.ins(&format!(
                        "call i32 {f}({pt} {p}, i32 {v}, i32 0, i32 2, i1 true)"
                    ))
                }
            };
            if !void {
                self.line(&format!("%v{i} = or i32 {old}, 0"));
            }
            return Ok(());
        }
        // A texel of a typed view (Metal has these for 32-bit integer texels, and the
        // greater or lesser of a 64-bit one).
        let (name, ty, t, _) = self.texture(&h, false)?;
        let (ct, at) = self.texel_at(h.kind(), &args[coords..coords + 3])?;
        let (slice_type, slice) = match h.kind() {
            2 | 4 => ("", String::new()),
            7 => (", i32", format!(", i32 {}", self.val(args[coords + 2]))),
            _ => return Err("an atomic on a texture shape the AIR emitter does not know"),
        };
        if overload == "i64" {
            let f = match op {
                Some(7) => "max",
                Some(6) => "min",
                _ => {
                    return Err(
                        "a 64-bit atomic other than the unsigned maximum and minimum, which Metal does not have",
                    );
                }
            };
            let v = self.val(args[6]);
            let texel = self.vector("i64", &[v.clone(), v.clone(), v.clone(), v]);
            let f = self.declare(
                &format!("air.atomic_{f}_explicit_{name}.u.v4i64"),
                "void",
                &format!("{ty}, {ct}{slice_type}, <4 x i64>, i32, i32"),
                MEMORY,
            );
            self.line(&format!(
                "call void {f}({ty} {t}, {ct} {at}{slice}, <4 x i64> {texel}, i32 0, i32 3)"
            ));
            // (what the program gets back: nothing reads it where the title uses these)
            if !void {
                self.line(&format!("%v{i} = or i64 0, 0"));
            }
            return Ok(());
        }
        let old = match op {
            None => {
                let slot = self.fresh();
                let _ = writeln!(self.entry, "  {slot} = alloca <4 x i32>, align 16");
                let (expected, new) = (self.val(args[5]), self.val(args[6]));
                let e4 = self.vector(
                    "i32",
                    &[
                        expected.clone(),
                        expected.clone(),
                        expected.clone(),
                        expected,
                    ],
                );
                let n4 = self.vector("i32", &[new.clone(), new.clone(), new.clone(), new]);
                self.line(&format!(
                    "store <4 x i32> {e4}, <4 x i32>* {slot}, align 16"
                ));
                let f = self.declare(
                    &format!("air.atomic_compare_exchange_weak_explicit_{name}.u.v4i32"),
                    "i1",
                    &format!("{ty}, {ct}{slice_type}, <4 x i32>*, <4 x i32>, i32, i32, i32"),
                    MEMORY,
                );
                self.ins(&format!("call i1 {f}({ty} {t}, {ct} {at}{slice}, <4 x i32>* {slot}, <4 x i32> {n4}, i32 0, i32 0, i32 3)"));
                self.ins(&format!("load <4 x i32>, <4 x i32>* {slot}, align 16"))
            }
            Some(op) => {
                let (op, signed) = named(op)?;
                let v = self.val(args[6]);
                let texel = self.vector("i32", &[v.clone(), v.clone(), v.clone(), v]);
                let full = if op == "xchg" {
                    format!("air.atomic_exchange_explicit_{name}.u.v4i32")
                } else {
                    format!(
                        "air.atomic_fetch_{op}_explicit_{name}.{}.v4i32",
                        if signed { "s" } else { "u" }
                    )
                };
                let f = self.declare(
                    &full,
                    "<4 x i32>",
                    &format!("{ty}, {ct}{slice_type}, <4 x i32>, i32, i32"),
                    MEMORY,
                );
                self.ins(&format!("call <4 x i32> {f}({ty} {t}, {ct} {at}{slice}, <4 x i32> {texel}, i32 0, i32 3)"))
            }
        };
        if !void {
            self.line(&format!("%v{i} = extractelement <4 x i32> {old}, i64 0"));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // The module

    fn write(mut self) -> R<MslOutput> {
        let s = self.s;
        let m = self.m;
        // The blocks' instructions first: what they need of the entry block, the
        // declarations and the outputs' phis is known only then.
        let mut bodies: Vec<String> = vec![String::new(); m.blocks.len()];
        for b in self.order.clone() {
            self.out.clear();
            self.cur_block = b;
            for k in 0..m.blocks[b].body.len() {
                let i = m.blocks[b].body[k] as usize;
                if self.live[i] {
                    self.inst(b, i)?;
                }
            }
            self.mesh_flush(b)?;
            bodies[b] = std::mem::take(&mut self.out);
        }
        // What each stage takes and gives: parameters with their metadata, the returned
        // structure with its metadata.
        #[derive(Clone, Copy)]
        enum RetField {
            Element(usize, usize, &'static str),
            Slot(usize),
            Clip,
        }
        let mut params: Vec<(String, String)> = Vec::new();
        let mut md: Vec<String> = Vec::new();
        let mut outputs: Vec<String> = Vec::new();
        let mut ret_types: Vec<String> = Vec::new();
        let mut ret_fields: Vec<RetField> = Vec::new();
        let named = |ty: &str, name: &str| {
            format!(r#"!"air.arg_type_name", !"{ty}", !"air.arg_name", !"{name}""#)
        };
        let push = |params: &mut Vec<(String, String)>,
                    md: &mut Vec<String>,
                    ty: &str,
                    name: &str,
                    what: &str,
                    type_name: &str| {
            let n = params.len();
            params.push((ty.to_owned(), name.to_owned()));
            md.push(format!(
                "!{{i32 {n}, {what}, {}}}",
                named(type_name, &name[1..])
            ));
        };
        let threads = s.threads.unwrap_or([1, 1, 1]);
        let buffers = |params: &mut Vec<(String, String)>, md: &mut Vec<String>| {
            for (ty, name, at) in [
                ("top_level_global_ab", "%a_ab", 2),
                ("res_desc_heap_ab", "%a_rh", 0),
                ("smp_desc_heap_ab", "%a_sh", 1),
            ] {
                let n = params.len();
                params.push((format!("%struct.{ty} addrspace(2)*"), name.to_owned()));
                md.push(format!(r#"!{{i32 {n}, !"air.indirect_buffer", !"air.location_index", i32 {at}, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !{{}}, !"air.arg_type_name", !"struct.{ty}", !"air.arg_name", !"struct.{ty}"}}"#));
            }
        };
        let kind_md = match self.stage {
            Stage::Compute | Stage::Mesh => {
                if self.stage == Stage::Mesh {
                    params.push((
                        "%struct._mesh_t addrspace(7)*".to_owned(),
                        "%mesh".to_owned(),
                    ));
                    self.types.insert("%struct._mesh_t".to_owned());
                    md.push(String::new());
                }
                push(
                    &mut params,
                    &mut md,
                    "<3 x i32>",
                    "%lid",
                    r#"!"air.thread_position_in_threadgroup""#,
                    "uint3",
                );
                push(
                    &mut params,
                    &mut md,
                    "<3 x i32>",
                    "%gid",
                    r#"!"air.threadgroup_position_in_grid""#,
                    "uint3",
                );
                push(
                    &mut params,
                    &mut md,
                    "i32",
                    "%flat",
                    r#"!"air.thread_index_in_threadgroup""#,
                    "uint",
                );
                if self.uses_lane {
                    push(
                        &mut params,
                        &mut md,
                        "i32",
                        "%lane",
                        r#"!"air.thread_index_in_simdgroup""#,
                        "uint",
                    );
                }
                buffers(&mut params, &mut md);
                if self.stage == Stage::Mesh {
                    "air.mesh"
                } else {
                    "air.kernel"
                }
            }
            Stage::Vertex => {
                let mut location = 11;
                for (id, e) in s.inputs.iter().enumerate() {
                    if e.kind == 0 {
                        let (_, ty, type_name) = sig_types(e);
                        push(
                            &mut params,
                            &mut md,
                            &ty,
                            &format!("%in{id}"),
                            &format!(
                                r#"!"air.vertex_input", !"air.location_index", i32 {location}, i32 1"#
                            ),
                            &type_name,
                        );
                        location += 1;
                    }
                }
                push(
                    &mut params,
                    &mut md,
                    "i32",
                    "%vid",
                    r#"!"air.vertex_id""#,
                    "uint",
                );
                push(
                    &mut params,
                    &mut md,
                    "i32",
                    "%iid",
                    r#"!"air.instance_id""#,
                    "uint",
                );
                push(
                    &mut params,
                    &mut md,
                    "i32",
                    "%bv",
                    r#"!"air.base_vertex""#,
                    "uint",
                );
                push(
                    &mut params,
                    &mut md,
                    "i32",
                    "%bi",
                    r#"!"air.base_instance""#,
                    "uint",
                );
                let _ = writeln!(
                    self.entry,
                    "  %svid = sub i32 %vid, %bv\n  %siid = sub i32 %iid, %bi"
                );
                buffers(&mut params, &mut md);
                // (a vertex stage's position is invariant in every conversion of the converter's that was read)
                outputs.push(format!(
                    r#"!{{!"air.position", !"air.invariant", {}}}"#,
                    named("float4", "sv_position0")
                ));
                ret_types.push("<4 x float>".to_owned());
                let position = s
                    .outputs
                    .iter()
                    .position(|e| e.kind == 3)
                    .unwrap_or(usize::MAX);
                ret_fields.push(RetField::Element(position, 4, "float"));
                for (slot_idx, slot) in self.vtx_out_slots.iter().enumerate() {
                    outputs.push(format!(
                        r#"!{{!"air.vertex_output", !"user({})", {}}}"#,
                        slot.name,
                        named(&slot.type_name, &slot.name)
                    ));
                    ret_types.push(slot.ty.clone());
                    ret_fields.push(RetField::Slot(slot_idx));
                }
                for (id, e) in s.outputs.iter().enumerate() {
                    match e.kind {
                        4 => {
                            outputs.push(format!(
                                r#"!{{!"air.render_target_array_index", {}}}"#,
                                named("uint", "rt")
                            ));
                            ret_types.push("i32".to_owned());
                            ret_fields.push(RetField::Element(id, 1, "i32"));
                        }
                        5 => {
                            outputs.push(format!(
                                r#"!{{!"air.viewport_array_index", {}}}"#,
                                named("uint", "vp")
                            ));
                            ret_types.push("i32".to_owned());
                            ret_fields.push(RetField::Element(id, 1, "i32"));
                        }
                        _ => {}
                    }
                }
                // Clip distances: one array over the signature's elements, last.
                let clip: usize = s
                    .outputs
                    .iter()
                    .filter(|e| e.kind == 6)
                    .map(|e| usize::from(e.cols))
                    .sum();
                if clip > 0 {
                    outputs.push(format!(r#"!{{!"air.clip_distance", !"air.clip_distance_array_size", i32 {clip}, {}}}"#, named("float", "clip")));
                    ret_types.push(format!("[{clip} x float]"));
                    ret_fields.push(RetField::Clip);
                }
                "air.vertex"
            }
            Stage::Fragment => {
                for (slot_idx, slot) in self.frag_in_slots.iter().enumerate() {
                    let interpolation = if !slot.is_float {
                        r#"!"air.flat""#
                    } else {
                        match slot.interp {
                            1 => r#"!"air.flat""#,
                            3 => r#"!"air.centroid", !"air.perspective""#,
                            4 => r#"!"air.center", !"air.no_perspective""#,
                            5 => r#"!"air.centroid", !"air.no_perspective""#,
                            6 => r#"!"air.sample", !"air.perspective""#,
                            7 => r#"!"air.sample", !"air.no_perspective""#,
                            _ => r#"!"air.center", !"air.perspective""#,
                        }
                    };
                    push(
                        &mut params,
                        &mut md,
                        &slot.ty,
                        &format!("%ins{slot_idx}"),
                        &format!(
                            r#"!"air.fragment_input", !"user({})", {interpolation}"#,
                            slot.name
                        ),
                        &slot.type_name,
                    );
                }
                for e in &s.inputs {
                    if e.usage == 0 || e.kind == 0 {
                        continue;
                    }
                    match e.kind {
                        3 => push(
                            &mut params,
                            &mut md,
                            "<4 x float>",
                            "%pos",
                            r#"!"air.position", !"air.center", !"air.no_perspective""#,
                            "float4",
                        ),
                        4 => push(
                            &mut params,
                            &mut md,
                            "i32",
                            "%rt",
                            r#"!"air.render_target_array_index""#,
                            "uint",
                        ),
                        10 => push(
                            &mut params,
                            &mut md,
                            "i32",
                            "%prim",
                            r#"!"air.primitive_id""#,
                            "uint",
                        ),
                        13 => push(
                            &mut params,
                            &mut md,
                            "i1",
                            "%front",
                            r#"!"air.front_facing""#,
                            "bool",
                        ),
                        14 => push(
                            &mut params,
                            &mut md,
                            "i32",
                            "%cov",
                            r#"!"air.sample_mask_in""#,
                            "uint",
                        ),
                        15 => push(
                            &mut params,
                            &mut md,
                            "i32",
                            "%sid",
                            r#"!"air.sample_id""#,
                            "uint",
                        ),
                        28 => push(
                            &mut params,
                            &mut md,
                            "<3 x float>",
                            "%bary",
                            r#"!"air.barycentric_coord", !"air.center", !"air.perspective""#,
                            "float3",
                        ),
                        _ => return Err("a pixel input the AIR emitter does not know"),
                    }
                }
                if self.uses_lane {
                    push(
                        &mut params,
                        &mut md,
                        "i32",
                        "%lane",
                        r#"!"air.thread_index_in_simdgroup""#,
                        "uint",
                    );
                }
                buffers(&mut params, &mut md);
                let two =
                    self.cfg.dual_source && s.outputs.iter().filter(|e| e.kind == 16).count() > 1;
                let mut depth = false;
                for (id, e) in s.outputs.iter().enumerate() {
                    let scalar = sig_types(e).0;
                    match e.kind {
                        16 => {
                            let (target, source) = if two && e.index < 2 {
                                (0, e.index)
                            } else {
                                (e.index, 0)
                            };
                            let type_name = format!("{}4", comp_type(e));
                            outputs.push(format!(
                                r#"!{{!"air.render_target", i32 {target}, i32 {source}, {}}}"#,
                                named(&type_name, &format!("sv_target{}", e.index))
                            ));
                            ret_types.push(format!("<4 x {scalar}>"));
                            ret_fields.push(RetField::Element(id, 4, scalar));
                        }
                        17..=19 if !depth => {
                            depth = true;
                            let how = ["any", "greater", "less"][usize::from(e.kind) - 17];
                            outputs.push(format!(
                                r#"!{{!"air.depth", !"air.depth_qualifier", !"air.{how}", {}}}"#,
                                named("float", "depth")
                            ));
                            ret_types.push("float".to_owned());
                            ret_fields.push(RetField::Element(id, 1, "float"));
                        }
                        20 => {
                            outputs.push(format!(
                                r#"!{{!"air.stencil", {}}}"#,
                                named("uint", "stencil")
                            ));
                            ret_types.push("i32".to_owned());
                            ret_fields.push(RetField::Element(id, 1, "i32"));
                        }
                        14 => {
                            outputs.push(format!(
                                r#"!{{!"air.sample_mask", {}}}"#,
                                named("uint", "mask")
                            ));
                            ret_types.push("i32".to_owned());
                            ret_fields.push(RetField::Element(id, 1, "i32"));
                        }
                        _ => {}
                    }
                }
                "air.fragment"
            }
        };
        let ret_ty = if ret_types.is_empty() {
            "void".to_owned()
        } else {
            "%ret_ty".to_owned()
        };

        let mut text = String::with_capacity(bodies.iter().map(String::len).sum::<usize>() + 8192);
        text.push_str("source_filename = \"xhost\"\ntarget datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64-apple-macosx15.0.0\"\n\n");
        for ty in [
            "%struct.top_level_global_ab",
            "%struct.res_desc_heap_ab",
            "%struct.smp_desc_heap_ab",
        ] {
            let _ = writeln!(text, "{ty} = type opaque");
        }
        for ty in &self.types {
            let _ = writeln!(text, "{ty} = type opaque");
        }
        if !ret_types.is_empty() {
            let _ = writeln!(text, "%ret_ty = type {{ {} }}", ret_types.join(", "));
        }
        for (g, global) in m.globals.iter().enumerate() {
            let TypeDef::Array(n, elem) = self.tdef(global.ty) else {
                return Err("a global that is not a table");
            };
            let elem = self.tname(*elem)?;
            match global.init {
                Some(init) => {
                    let Const::Aggregate(values) = &m.consts[init as usize].1 else {
                        return Err("a constant table without its values");
                    };
                    let list: Vec<String> = values
                        .iter()
                        .map(|&c| format!("{elem} {}", self.val(V::Const(c))))
                        .collect();
                    let _ = writeln!(
                        text,
                        "@g{g} = internal unnamed_addr addrspace(2) constant [{n} x {elem}] [{}], align 4",
                        list.join(", ")
                    );
                }
                None => {
                    if matches!(self.stage, Stage::Vertex | Stage::Fragment) {
                        return Err("shared memory outside a compute or mesh program");
                    }
                    let _ = writeln!(
                        text,
                        "@g{g} = internal addrspace(3) global [{} x {elem}] undef, align 4",
                        (*n).max(1)
                    );
                }
            }
        }
        let list: Vec<String> = params
            .iter()
            .map(|(ty, name)| format!("{ty} {name}"))
            .collect();
        let entry_name = self.entry_name();
        let _ = writeln!(
            text,
            "\ndefine {ret_ty} @{entry_name}({}) local_unnamed_addr {{\nentry:",
            list.join(", ")
        );
        if self.cfg.direct_bind {
            // Buffer 0 is the root block (`direct`): the heap of records, the page
            // table, the texture table, the first page, the buffer of zeros.
            text.push_str("  %ab = bitcast %struct.top_level_global_ab addrspace(2)* %a_ab to i8 addrspace(2)*\n  %rb = bitcast %struct.res_desc_heap_ab addrspace(2)* %a_rh to i8 addrspace(2)*\n  %sh = bitcast %struct.smp_desc_heap_ab addrspace(2)* %a_sh to i8 addrspace(2)*\n");
            for (name, ty, at) in [
                ("%rh", "i8 addrspace(2)*", direct::ROOT_HEAP),
                ("%pt", "i64 addrspace(2)*", direct::ROOT_PAGES),
                ("%tt", "i8 addrspace(2)*", direct::ROOT_TEXTURES),
                ("%page0", "i64", direct::ROOT_PAGE0),
                ("%nullb", "i8 addrspace(1)*", direct::ROOT_NULL),
            ] {
                let _ = writeln!(
                    text,
                    "  {name}.at = getelementptr inbounds i8, i8 addrspace(2)* %rb, i64 {at}\n  {name}.to = bitcast i8 addrspace(2)* {name}.at to {ty} addrspace(2)*\n  {name} = load {ty}, {ty} addrspace(2)* {name}.to, align 8, !invariant.load !97"
                );
            }
        } else {
            text.push_str("  %ab = bitcast %struct.top_level_global_ab addrspace(2)* %a_ab to i8 addrspace(2)*\n  %rh = bitcast %struct.res_desc_heap_ab addrspace(2)* %a_rh to i8 addrspace(2)*\n  %sh = bitcast %struct.smp_desc_heap_ab addrspace(2)* %a_sh to i8 addrspace(2)*\n");
        }
        text.push_str(&self.entry);
        text.push_str("  br label %b0\n");
        // The value returned at each `ret`: the outputs as stored on the way there.
        let mut rets: HashMap<usize, String> = HashMap::new();
        for b in 0..m.blocks.len() {
            if !self.reached[b]
                || !matches!(m.blocks[b].term, Some(Term::Ret))
                || ret_types.is_empty()
            {
                continue;
            }
            self.out.clear();
            let mut value = "undef".to_owned();
            for (n, &field) in ret_fields.clone().iter().enumerate() {
                match field {
                    RetField::Clip => {
                        // (the array of clip distances, a member at a time)
                        let mut array = "undef".to_owned();
                        let mut k = 0;
                        for (element, e) in
                            s.outputs.iter().enumerate().filter(|(_, e)| e.kind == 6)
                        {
                            for col in 0..usize::from(e.cols) {
                                let x = self.output_at_end((false, element, col), b, "float");
                                array = self.ins(&format!(
                                    "insertvalue {} {array}, float {x}, {k}",
                                    ret_types[n]
                                ));
                                k += 1;
                            }
                        }
                        value = self.ins(&format!(
                            "insertvalue %ret_ty {value}, {} {array}, {n}",
                            ret_types[n]
                        ));
                    }
                    RetField::Slot(slot_idx) => {
                        let slot = self.vtx_out_slots[slot_idx].clone();
                        let raw_scalar = if slot.is_float { "float" } else { "i32" };
                        let zero = Self::zero_for_slot(&slot);
                        let mut parts = Vec::with_capacity(slot.cols);
                        for c in 0..slot.cols {
                            let found = slot.members.iter().find_map(|&(elem_id, col_off)| {
                                let cols = usize::from(s.outputs[elem_id].cols.clamp(1, 4));
                                (c >= col_off && c < col_off + cols).then(|| (elem_id, c - col_off))
                            });
                            let part = match found {
                                Some((elem_id, local_col)) => {
                                    let raw = self.output_at_end(
                                        (false, elem_id, local_col),
                                        b,
                                        raw_scalar,
                                    );
                                    self.narrow_for_slot(&slot, raw)
                                }
                                None => zero.clone(),
                            };
                            parts.push(part);
                        }
                        let v = self.vector(slot.scalar, &parts);
                        value = self.ins(&format!(
                            "insertvalue %ret_ty {value}, {} {v}, {n}",
                            ret_types[n]
                        ));
                    }
                    RetField::Element(id, cols, scalar) => {
                        let parts: Vec<String> = (0..cols)
                            .map(|col| {
                                if id == usize::MAX {
                                    float(0)
                                } else {
                                    self.output_at_end((false, id, col), b, scalar)
                                }
                            })
                            .collect();
                        let v = self.vector(scalar, &parts);
                        value = self.ins(&format!(
                            "insertvalue %ret_ty {value}, {} {v}, {n}",
                            ret_types[n]
                        ));
                    }
                }
            }
            rets.insert(b, value);
            bodies[b].push_str(&std::mem::take(&mut self.out));
        }
        for b in 0..m.blocks.len() {
            if !self.reached[b] {
                continue;
            }
            let _ = writeln!(text, "b{b}:");
            for &p in &m.blocks[b].phis {
                if !self.live[p as usize] {
                    continue;
                }
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    continue;
                };
                let ty = self.tname(m.insts[p as usize].ty)?;
                // One value per entering edge, in the edges' order.
                let mut list = Vec::new();
                for &from in &self.preds[b] {
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .map_or_else(|| "undef".to_owned(), |x| self.val(x.0));
                    list.push(format!("[ {v}, %b{from} ]"));
                }
                if b == 0 {
                    list.push("[ undef, %entry ]".to_owned());
                }
                let _ = writeln!(text, "  %v{p} = phi {ty} {}", list.join(", "));
            }
            for phi in &self.out_phis[b] {
                let _ = writeln!(
                    text,
                    "{phi}{}",
                    if b == 0 { ", [ undef, %entry ]" } else { "" }
                );
            }
            text.push_str(&bodies[b]);
            text.push_str(&self.tails[b]);
            match m.blocks[b].term.ok_or("a block without an end")? {
                Term::Ret => match rets.get(&b) {
                    Some(v) => {
                        let _ = writeln!(text, "  ret %ret_ty {v}");
                    }
                    None => text.push_str("  ret void\n"),
                },
                Term::Br(t) => {
                    let _ = writeln!(text, "  br label %b{t}");
                }
                Term::CondBr(c, t, f) => {
                    let _ = writeln!(text, "  br i1 {}, label %b{t}, label %b{f}", self.val(c));
                }
            }
        }
        text.push_str("}\n\n");
        if self.discards {
            self.declare("air.discard_fragment", "void", "", PLAIN);
            text.push_str("define internal void @xh_discard(i1 %c) {\n  br i1 %c, label %yes, label %no\nyes:\n  call void @air.discard_fragment()\n  br label %no\nno:\n  ret void\n}\n\n");
        }
        for (line, attrs) in self.declares.values() {
            if *attrs == NONE {
                let _ = writeln!(text, "{line}");
            } else {
                let _ = writeln!(text, "{line} #{attrs}");
            }
        }
        text.push_str("\nattributes #0 = { nounwind readnone }\nattributes #1 = { argmemonly nounwind readonly }\nattributes #2 = { convergent nounwind }\nattributes #3 = { argmemonly convergent nounwind readonly }\nattributes #4 = { nounwind }\nattributes #5 = { argmemonly nounwind writeonly }\nattributes #6 = { argmemonly nounwind }\n\n");

        // The metadata, numbered as it is written.
        let mut nodes: Vec<String> = Vec::new();
        let mut node = |text: String| -> String {
            nodes.push(text);
            format!("!{}", nodes.len() + 99)
        };
        let mut mesh_node = String::new();
        if self.stage == Stage::Mesh {
            let mesh = s.mesh.ok_or("a mesh stage without its sizes")?;
            let mut vertex = vec![node(format!(
                r#"!{{!"air.position", {}}}"#,
                named("float4", "sv_position0")
            ))];
            for (slot_idx, slot) in self.vtx_out_slots.iter().enumerate() {
                vertex.push(node(format!(
                    r#"!{{!"air.mesh_vertex_data", i32 {slot_idx}, !"user({})", {}}}"#,
                    slot.name,
                    named(&slot.type_name, &slot.name)
                )));
            }
            let clip: usize = s
                .outputs
                .iter()
                .filter(|e| e.kind == 6)
                .map(|e| usize::from(e.cols))
                .sum();
            if clip > 0 {
                vertex.push(node(format!(
                    r#"!{{!"air.clip_distance", !"air.clip_distance_array_size", i32 {clip}, {}}}"#,
                    named("float", "clip")
                )));
            }
            let mut primitive = Vec::new();
            for (slot_idx, slot) in self.prim_out_slots.iter().enumerate() {
                primitive.push(node(format!(
                    r#"!{{!"air.mesh_primitive_data", i32 {slot_idx}, !"user({})", {}}}"#,
                    slot.name,
                    named(&slot.type_name, &slot.name)
                )));
            }
            for e in &s.prims {
                if e.kind == 4 {
                    primitive.push(node(format!(
                        r#"!{{!"air.render_target_array_index", {}}}"#,
                        named("uint", "rt")
                    )));
                }
            }
            let (v, p) = (
                node(format!("!{{{}}}", vertex.join(", "))),
                node(format!("!{{{}}}", primitive.join(", "))),
            );
            let topology = if mesh.topology == 1 {
                "line"
            } else {
                "triangle"
            };
            let info = node(format!(
                r#"!{{!"air.mesh_type_info", {v}, {p}, i32 {}, i32 {}, !"air.{topology}"}}"#,
                mesh.max_vertices.max(1),
                mesh.max_primitives.max(1)
            ));
            mesh_node = format!(
                r#"!{{i32 0, !"air.mesh", {info}, {}}}"#,
                named(
                    &format!(
                        "mesh<vertex_out_t,primitive_out_t,{},{},{topology}>",
                        mesh.max_vertices.max(1),
                        mesh.max_primitives.max(1)
                    ),
                    "output"
                )
            );
        }
        let args: Vec<String> = md
            .into_iter()
            .map(|a| node(if a.is_empty() { mesh_node.clone() } else { a }))
            .collect();
        let args = node(format!("!{{{}}}", args.join(", ")));
        let outs: Vec<String> = outputs.into_iter().map(&mut node).collect();
        let outs = node(format!("!{{{}}}", outs.join(", ")));
        let types: Vec<&str> = params.iter().map(|p| p.0.as_str()).collect();
        let function = format!("{ret_ty} ({})* @{entry_name}", types.join(", "));
        let entry = match self.stage {
            Stage::Compute | Stage::Mesh => {
                let size = node(format!(
                    r#"!{{!"air.max_work_group_size", i32 {}}}"#,
                    threads.iter().product::<u32>().max(1)
                ));
                node(format!("!{{{function}, {outs}, {args}, {size}}}"))
            }
            _ => node(format!("!{{{function}, {outs}, {args}}}")),
        };
        let _ = writeln!(
            text,
            "!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7}}\n!air.version = !{{!8}}\n!air.language_version = !{{!9}}\n!{kind_md} = !{{{entry}}}\n"
        );
        text.push_str("!0 = !{i32 1, !\"wchar_size\", i32 4}\n!1 = !{i32 7, !\"air.max_device_buffers\", i32 31}\n!2 = !{i32 7, !\"air.max_constant_buffers\", i32 31}\n!3 = !{i32 7, !\"air.max_threadgroup_buffers\", i32 31}\n!4 = !{i32 7, !\"air.max_textures\", i32 128}\n!5 = !{i32 7, !\"air.max_read_write_textures\", i32 8}\n!6 = !{i32 7, !\"air.max_samplers\", i32 16}\n!7 = !{i32 7, !\"agx.allow_mismatched_component_counts\", i32 1}\n!8 = !{i32 2, i32 7, i32 0}\n!9 = !{!\"Metal\", i32 3, i32 2, i32 0}\n");
        for (n, text_of) in nodes.iter().enumerate() {
            let _ = writeln!(text, "!{} = {text_of}", n + 100);
        }
        if ablate_air("cb") {
            text.push_str("!98 = !{}\n");
        }
        if clamp_level() == 2 || self.cfg.direct_bind {
            text.push_str("!97 = !{}\n");
        }

        // What the renderer reads of the converter's reflection (as `msl.rs` gives it).
        let entries: Vec<String> = self
            .top
            .iter()
            .map(|f| {
                format!(
                    r#"{{"EltOffset":{},"Name":"","Size":{},"Slot":{},"Space":{},"Type":"{}"}}"#,
                    f.3, f.4, f.2, f.1, f.5
                )
            })
            .collect();
        let (shader_type, state) = match self.stage {
            Stage::Compute => (
                "Compute",
                format!(
                    r#"{{"tg_size":[{},{},{}]}}"#,
                    threads[0], threads[1], threads[2]
                ),
            ),
            Stage::Vertex => {
                let inputs: Vec<String> = s
                    .inputs
                    .iter()
                    .filter(|e| e.kind == 0)
                    .enumerate()
                    .map(|(n, e)| {
                        let t = match e.comp {
                            4 => "Int",
                            1 | 5 => "Uint",
                            _ => "Float",
                        };
                        format!(
                            r#"{{"columnCount":{},"elementType":"{t}","index":{n},"name":"{}"}}"#,
                            e.cols,
                            user_name(e)
                        )
                    })
                    .collect();
                (
                    "Vertex",
                    format!(
                        r#"{{"instance_id_index":-1,"needs_draw_params":false,"vertex_id_index":-1,"vertex_inputs":[{}],"vertex_output_size_in_bytes":0,"vertex_outputs":[]}}"#,
                        inputs.join(",")
                    ),
                )
            }
            Stage::Fragment => {
                let targets = s
                    .outputs
                    .iter()
                    .filter(|e| e.kind == 16)
                    .map(|e| e.index + 1)
                    .max()
                    .unwrap_or(0);
                let integers = s
                    .outputs
                    .iter()
                    .filter(|e| e.kind == 16 && e.comp != 9 && e.index < 8)
                    .fold(0u32, |mask, e| mask | 1 << e.index);
                (
                    "Fragment",
                    format!(
                        r#"{{"discards":{},"num_render_targets":{targets},"rt_index_int":{integers}}}"#,
                        self.discards
                    ),
                )
            }
            Stage::Mesh => {
                let mesh = s.mesh.ok_or("a mesh stage without its sizes")?;
                let topology = if mesh.topology == 1 {
                    "Line"
                } else {
                    "Triangle"
                };
                (
                    "Mesh",
                    format!(
                        r#"{{"max_payload_size_in_bytes":0,"max_primitive_output_count":{},"max_vertex_output_count":{},"num_threads":[{},{},{}],"primitive_topology":"{topology}"}}"#,
                        mesh.max_primitives, mesh.max_vertices, threads[0], threads[1], threads[2]
                    ),
                )
            }
        };
        let reflection_json = format!(
            r#"{{"EntryPoint":"{entry_name}","FunctionConstants":[],"NeedsFunctionConstants":false,"ShaderType":"{shader_type}","TopLevelArgumentBuffer":[{}],"state":{state}}}"#,
            entries.join(",")
        );
        let root_locations = self.top.iter().map(|f| (f.0, f.1, f.2, f.3, f.4)).collect();
        Ok(MslOutput {
            source: text,
            reflection_json,
            root_locations,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_elem(row: u32, col: u8, cols: u8, comp: u8, half: bool) -> SigElement {
        SigElement {
            name: "TEXCOORD".to_owned(),
            index: row,
            kind: 0,
            comp,
            interp: if comp == 9 { 2 } else { 1 },
            row: Some(row),
            col,
            cols,
            usage: (1u8 << cols) - 1,
            half,
        }
    }

    fn vertex_bytes(slots: &[StageSlot], clip_floats: usize) -> usize {
        // sv_position0: float4 at offset 0..16
        let mut off = 16usize;
        for s in slots {
            let elem = if s.half { 2 } else { 4 };
            let align = if s.cols == 3 { elem } else { elem * s.cols };
            off = (off + align - 1) & !(align - 1);
            off += elem * s.cols;
        }
        if clip_floats > 0 {
            off = (off + 3) & !3;
            off += 4 * clip_floats;
        }
        off
    }

    #[test]
    fn sort_mesh_slots_orders_by_alignment_and_remaps_elements() {
        // Group 0 cap=124 pattern: 12× float4, float3, uint, float4 + clip[1].
        let mut g0: Vec<SigElement> = (1..=12).map(|r| mk_elem(r, 0, 4, 9, false)).collect();
        g0.push(mk_elem(13, 0, 3, 9, false));
        g0.push(mk_elem(14, 0, 1, 5, false));
        g0.push(mk_elem(15, 0, 4, 9, false));
        let (mut slots0, mut map0) = pack_stage_slots(&g0, false);
        assert_eq!(slots0.len(), 15);
        assert_eq!(slots0[12].name, "row13");
        assert_eq!(slots0[14].name, "row15");
        sort_mesh_slots(&mut slots0, &mut map0);
        assert!(slots0[..13].iter().all(|s| s.type_name == "float4"));
        assert_eq!(slots0[12].name, "row15");
        assert_eq!(slots0[13].name, "row13");
        assert_eq!(slots0[13].type_name, "float3");
        assert_eq!(slots0[14].name, "row14");
        assert_eq!(slots0[14].type_name, "uint");
        assert_eq!(vertex_bytes(&slots0, 1) * 128, 31232);
        assert!(vertex_bytes(&slots0, 1) * 128 <= 32768);
        for (id, e) in g0.iter().enumerate() {
            let &(slot_idx, col_off) = map0.get(&id).expect("element mapped");
            assert_eq!(slots0[slot_idx].name, format!("row{}", e.row.unwrap()));
            assert_eq!(col_off, usize::from(e.col));
        }

        // Group 1 cap=124 pattern: 6× float4, float2, float4, 7× float3, float4 + clip[1].
        let mut g1: Vec<SigElement> = (1..=6).map(|r| mk_elem(r, 0, 4, 9, false)).collect();
        g1.push(mk_elem(7, 0, 2, 9, false));
        g1.push(mk_elem(8, 0, 4, 9, false));
        for r in 9..=15 {
            g1.push(mk_elem(r, 0, 3, 9, false));
        }
        g1.push(mk_elem(16, 0, 4, 9, false));
        let (mut slots1, mut map1) = pack_stage_slots(&g1, false);
        assert_eq!(vertex_bytes(&slots1, 1) * 128, 33280);
        sort_mesh_slots(&mut slots1, &mut map1);
        assert_eq!(vertex_bytes(&slots1, 1) * 128, 30720);
        assert!(vertex_bytes(&slots1, 1) * 128 <= 32768);
        // All 8 float4 slots first, then float2 (align 8), then the 7 float3 slots (align 4).
        assert!(slots1[..8].iter().all(|s| s.type_name == "float4"));
        assert_eq!(slots1[8].type_name, "float2");
        assert_eq!(slots1[8].name, "row7");
        assert!(slots1[9..].iter().all(|s| s.type_name == "float3"));
        for (id, e) in g1.iter().enumerate() {
            let &(slot_idx, col_off) = map1.get(&id).expect("element mapped");
            assert_eq!(slots1[slot_idx].name, format!("row{}", e.row.unwrap()));
            assert_eq!(col_off, usize::from(e.col));
        }

        // Packed multi-element row retains each member's column offset after reordering.
        let packed = vec![
            mk_elem(1, 0, 2, 9, false), // row1: float2
            mk_elem(2, 0, 3, 9, false), // row2.xyz
            mk_elem(2, 3, 1, 9, false), // row2.w -> merged into float4
        ];
        let (mut pslots, mut pmap) = pack_stage_slots(&packed, false);
        sort_mesh_slots(&mut pslots, &mut pmap);
        assert_eq!(pslots[0].name, "row2");
        assert_eq!(pslots[0].type_name, "float4");
        assert_eq!(pslots[1].name, "row1");
        assert_eq!(pslots[1].type_name, "float2");
        assert_eq!(pmap.get(&0), Some(&(1, 0)));
        assert_eq!(pmap.get(&1), Some(&(0, 0)));
        assert_eq!(pmap.get(&2), Some(&(0, 3)));

        // Mixed half/full widths: float4 (16,16) > float2/half4 (8,8) > float3 (4,12) > float/half2 (4,4) > half3 (2,6) > half (2,2).
        let mixed = vec![
            mk_elem(1, 0, 1, 9, true),  // half
            mk_elem(2, 0, 3, 9, true),  // half3
            mk_elem(3, 0, 2, 9, true),  // half2
            mk_elem(4, 0, 1, 9, false), // float
            mk_elem(5, 0, 3, 9, false), // float3
            mk_elem(6, 0, 4, 9, true),  // half4
            mk_elem(7, 0, 2, 9, false), // float2
            mk_elem(8, 0, 4, 9, false), // float4
        ];
        let (mut mslots, mut mmap) = pack_stage_slots(&mixed, false);
        sort_mesh_slots(&mut mslots, &mut mmap);
        let names: Vec<&str> = mslots.iter().map(|s| s.type_name.as_str()).collect();
        assert_eq!(names[0], "float4");
        assert!(matches!(names[1], "half4" | "float2"));
        assert!(matches!(names[2], "half4" | "float2"));
        assert_eq!(names[3], "float3");
        assert!(matches!(names[4], "half2" | "float"));
        assert!(matches!(names[5], "half2" | "float"));
        assert_eq!(names[6], "half3");
        assert_eq!(names[7], "half");
        for (id, e) in mixed.iter().enumerate() {
            let &(slot_idx, _) = mmap.get(&id).expect("mixed element mapped");
            assert_eq!(mslots[slot_idx].name, format!("row{}", e.row.unwrap()));
        }
    }
}
