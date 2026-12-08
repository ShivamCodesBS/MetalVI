//! I/O raising (decision 0003): what a program's input registers, its
//! interpolation and its exports mean.
//!
//! Pixel shaders get the VGPRs `SPI_PS_INPUT_ADDR` enables, in a fixed
//! order (barycentrics, then position, front face...). `v_interp_p1` and
//! `v_interp_p2` (and their f16 forms) evaluate an attribute from a pair of
//! barycentrics; `v_interp_mov` reads one vertex's value. After the 32-bit
//! export patch ([`NativeProgram::patched_code`]) exports carry plain
//! 32-bit values: `mrt<n>` is render target n, `mrtz` depth, stencil and
//! sample mask, `null` nothing. A lane whose EXEC bit is clear at the
//! export that ends the program (`done`) is discarded: that export's guard
//! after structurisation.
//!
//! Vertex shaders that run as the hardware VS get the vertex id in v0, the
//! primitive id in v2 and the instance id in v3; the fetch shader loads
//! channel k of each attribute into its VGPR + k. `exp pos0` is the
//! position, `exp param<n>` the output with parameter n.
//!
//! Attributes and outputs are named by their row: a register of the
//! container's signature part.
//!
//! Compute programs get the thread id in the group in v0-v2 and the group
//! id in the SGPRs after the user data, as `COMPUTE_PGM_RSRC2` enables them.
//!
//! Mesh programs run as one NGG stage. The program computes its thread
//! index from the wave index (s3 bits 24-27) and the lane (`v_mbcnt`), and
//! its group id from v5 of the first lane (`v_readfirstlane`: the group
//! times the group size). Lane n exports vertex n (`exp pos`, `exp param`)
//! and primitive n (`exp prim`: 9-bit vertex indices at bits 0, 10, 20,
//! each with an edge flag above it, bit 31 culls); `param` entries with
//! bit 7 are per-primitive outputs. One lane sends the output counts
//! (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices | primitives << 12).

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value, operand_reads};
use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
use crate::resource::Site;
use crate::structure::{Bool, LaneExit, Meets, Structured};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    VertexId,
    PrimitiveId,
    InstanceId,
    /// A vertex attribute the fetch shader loads.
    Attribute {
        row: u8,
        channel: u8,
    },
    /// `index` 0 is i, 1 is j (2 the pull model's w).
    Barycentric {
        kind: Barycentric,
        index: u8,
    },
    /// Pixel position channel (0-3: x, y, z, w).
    Position(u8),
    FrontFace,
    /// Sample id and other bits.
    Ancillary,
    SampleCoverage,
    FixedPosition,
    LineStipple,
    /// Compute: thread-group id component (an SGPR).
    GroupId(u8),
    /// Compute: thread id within the group, component (a VGPR).
    ThreadIdInGroup(u8),
    /// Compute: the thread-group info SGPR (wave index and count).
    GroupInfo,
    /// Mesh: v5, the group id times the group size (read as uniform).
    MeshGroup,
    /// Mesh: s3, the wave's index in the group in bits 24-27.
    MergedWaveInfo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Barycentric {
    PerspectiveSample,
    PerspectiveCenter,
    PerspectiveCentroid,
    PerspectivePullModel,
    LinearSample,
    LinearCenter,
    LinearCentroid,
}

/// The pixel input VGPRs in hardware order: one entry per
/// `SPI_PS_INPUT_ADDR` bit.
const PS_VGPRS: [(u8, Option<Barycentric>); 16] = [
    (2, Some(Barycentric::PerspectiveSample)),
    (2, Some(Barycentric::PerspectiveCenter)),
    (2, Some(Barycentric::PerspectiveCentroid)),
    (3, Some(Barycentric::PerspectivePullModel)),
    (2, Some(Barycentric::LinearSample)),
    (2, Some(Barycentric::LinearCenter)),
    (2, Some(Barycentric::LinearCentroid)),
    (1, None), // line stipple
    (1, None), // position x
    (1, None), // y
    (1, None), // z
    (1, None), // w
    (1, None), // front face
    (1, None), // ancillary
    (1, None), // sample coverage
    (1, None), // fixed-point position
];

fn ps_system(bit: usize) -> Input {
    match bit {
        7 => Input::LineStipple,
        8..=11 => Input::Position(bit as u8 - 8),
        12 => Input::FrontFace,
        13 => Input::Ancillary,
        14 => Input::SampleCoverage,
        _ => Input::FixedPosition,
    }
}

/// An attribute channel of the input signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attribute {
    pub usage: Usage,
    pub row: u8,
    pub channel: u8,
    /// The upper f16 half of the channel (packed fp16 inputs).
    pub high: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Interp {
    /// This site's result (`v_interp_p2*`) is the attribute interpolated
    /// with `barycentric`; `first` are the `v_interp_p1*` halves it
    /// completes (one per path where the compiler shares a first half).
    Interpolated {
        attribute: Attribute,
        barycentric: Barycentric,
        first: Vec<Site>,
    },
    /// One vertex's value (`v_interp_mov_f32`), as encoded: 0 for P10,
    /// 1 for P20, 2 for P0 (the provoking vertex).
    Vertex { attribute: Attribute, vertex: u8 },
    /// A half of an interpolation whose i or j is computed rather than
    /// loaded: each half evaluates as the hardware does, from the
    /// attribute's vertex values (`v_interp_p1*`: P0 + i P10, with P10 =
    /// P1 - P0; `v_interp_p2*`: its old dst + j P20, with P20 = P2 - P0).
    Weighted { attribute: Attribute },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Color(u8),
    /// Depth, stencil, sample mask (channels as `DB_SHADER_CONTROL` enables).
    Depth,
    Null,
    Position(u8),
    Param {
        usage: Usage,
        row: u8,
    },
    /// `param0` of a vertex shader without outputs: the hardware wants one
    /// parameter export regardless.
    Unread,
    /// The primitive export of a merged or mesh stage.
    Primitive,
    /// A mesh program's per-primitive output (a row of `PSG1`).
    PrimitiveParam {
        usage: Usage,
        row: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub site: Site,
    pub target: Target,
    /// Per channel, as the instruction enables them.
    pub values: [Option<Value>; 4],
    /// Two f16 values per dword.
    pub compressed: bool,
    /// The program's last export (for pixels: kills the lanes not in EXEC).
    pub done: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Io {
    /// Input values the hardware loads, with their meaning; other VGPRs
    /// read before written hold undefined values.
    pub inputs: Vec<(Value, Input)>,
    pub interps: Vec<(Site, Interp)>,
    pub exports: Vec<Export>,
    /// Compute: how many SGPRs the hardware initializes
    /// ([`ComputeIo::initialized_sgprs`](crate::native::ComputeIo::initialized_sgprs)).
    pub initialized_sgprs: Option<u8>,
}

/// Raises the I/O of `p`, built from `native`'s patched code. Fails for
/// stages whose stage data is not read and on constructs not covered yet.
pub fn raise(p: &Program, native: &NativeProgram) -> Result<Io, ShaderError> {
    raise_lanes(p, native, None)
}

/// [`raise`], reading interpolations as each lane runs them when the
/// program's per-lane form `st` is known ([`Lanes`]): the i and j an
/// interpolation weighs with are what its own lanes hold, and a first
/// half is read as data only where some lane can see its result.
pub fn raise_lanes(
    p: &Program,
    native: &NativeProgram,
    st: Option<&Structured>,
) -> Result<Io, ShaderError> {
    let unsupported = |offset, what| ShaderError::Unsupported { offset, what };
    let (loaded, ps_inputs, params) = match (&native.io, native.stage) {
        (
            StageIo::Ps {
                inputs, input_addr, ..
            },
            HwStage::Ps,
        ) => {
            // A pixel shader exports no parameters; `[]` never reaches `Unread`.
            let loaded = ps_vgprs(*input_addr)
                .into_iter()
                .map(|(r, i)| (Reg::V(r), i))
                .collect();
            (loaded, &inputs[..], &[][..])
        }
        (StageIo::Vs { inputs, outputs }, HwStage::Vs) => {
            let mut loaded = vec![
                (Reg::V(0), Input::VertexId),
                (Reg::V(2), Input::PrimitiveId),
                (Reg::V(3), Input::InstanceId),
            ];
            for i in inputs {
                for channel in (0..4).filter(|c| i.mask >> c & 1 != 0) {
                    let input = Input::Attribute {
                        row: i.row,
                        channel,
                    };
                    loaded.push((Reg::V(i.vgpr + channel), input));
                }
            }
            (loaded, &[][..], &outputs[..])
        }
        // Compute: thread ids in v0-v2, group ids and the group info in the
        // SGPRs after the user data.
        (StageIo::Cs(cs), HwStage::Cs) => {
            let (ids, info) = cs.system_sgprs();
            let mut loaded: Vec<(Reg, Input)> = (0..cs.thread_id_vgprs())
                .map(|c| (Reg::V(c), Input::ThreadIdInGroup(c)))
                .collect();
            for (c, s) in ids.into_iter().enumerate() {
                if let Some(s) = s {
                    loaded.push((Reg::S(s), Input::GroupId(c as u8)));
                }
            }
            loaded.extend(info.map(|s| (Reg::S(s), Input::GroupInfo)));
            (loaded, &[][..], &[][..])
        }
        (StageIo::Ms(ms), HwStage::Ms) => {
            // The group input, and the phis that may carry it past a join.
            let mut group: Vec<Value> = p
                .inputs
                .iter()
                .filter(|i| i.0 == Reg::V(5))
                .map(|i| i.1)
                .collect();
            // No lane is active over the EXEC-zero edge of s_cbranch_execz or
            // _execnz, the same case as a partial-EXEC write below.
            let no_lanes = |q: usize, b: usize| match (
                p.blocks[q].insts.last().map(Inst::name),
                p.blocks[q].exit,
            ) {
                (Some("s_cbranch_execz"), Exit::Branch { taken, not_taken }) => {
                    taken == b && not_taken != b
                }
                (Some("s_cbranch_execnz"), Exit::Branch { taken, not_taken }) => {
                    not_taken == b && taken != b
                }
                _ => false,
            };
            while let Some(v) = p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, k)| k.phis.iter().map(move |f| (b, f)))
                .find_map(|(b, f)| {
                    let mut args = f.args.iter().zip(&p.blocks[b].preds);
                    let carried = args.any(|(a, &q)| group.contains(a) && !no_lanes(q, b));
                    (carried && !group.contains(&f.value)).then_some(f.value)
                })
            {
                group.push(v);
            }
            // The group input holds the same value in every lane only as the
            // first lane reads it. A write to v5 reads its old value too, which
            // only lanes outside EXEC keep.
            // shortcut: writes that may keep the old v5 in active lanes
            // (v_fmac_f32's accumulator, a 16-bit half or d16 load,
            // v_writelane_b32, v_movreld_b32, DPP that skips lanes) and
            // partial-EXEC writes pass; check those too if a mesh program
            // writes v5 that way.
            let per_lane = p.blocks.iter().flat_map(|b| &b.insts).find(|i| {
                i.read(Reg::V(5)).is_some_and(|v| group.contains(&v))
                    && i.name() != "v_readfirstlane_b32"
                    && (i.write(Reg::V(5)).is_none() || operand_reads(p, i).contains(&Reg::V(5)))
            });
            if let Some(i) = per_lane {
                return Err(unsupported(
                    i.machine.offset,
                    "the mesh group input read per lane",
                ));
            }
            let loaded = vec![
                (Reg::V(5), Input::MeshGroup),
                (Reg::S(3), Input::MergedWaveInfo),
            ];
            (loaded, &[][..], &ms.outputs[..])
        }
        _ => return Err(unsupported(0, "I/O of this stage")),
    };
    let inputs: Vec<(Value, Input)> = p
        .inputs
        .iter()
        .filter_map(|&(reg, v)| loaded.iter().find(|l| l.0 == reg).map(|l| (v, l.1)))
        .collect();
    let input_of = |v: Value| inputs.iter().find(|i| i.0 == v).map(|i| i.1);
    let attribute = |inst: &Inst, attr: &Operand| match *attr {
        Operand::Attr { index, chan, high } => ps_inputs
            .iter()
            .find(|i: &&PsInput| i.attr == index)
            .map(|i| Attribute {
                usage: i.usage,
                row: i.row,
                channel: chan,
                high,
            })
            .ok_or(unsupported(
                inst.machine.offset,
                "an interpolated attribute the stage data does not list",
            )),
        _ => Err(unsupported(inst.machine.offset, "an interpolation operand")),
    };

    let mut io = Io {
        inputs: inputs.clone(),
        initialized_sgprs: match &native.io {
            StageIo::Cs(cs) => Some(cs.initialized_sgprs()),
            _ => None,
        },
        ..Io::default()
    };
    let defs: std::collections::HashMap<Value, Site> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .insts
                .iter()
                .enumerate()
                .flat_map(move |(i, inst)| inst.writes.iter().map(move |w| (w.1, (b, i))))
        })
        .collect();
    let phis: std::collections::HashMap<Value, (usize, usize)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .phis
                .iter()
                .enumerate()
                .map(move |(i, phi)| (phi.value, (b, i)))
        })
        .collect();
    let halves = Halves {
        p,
        defs: &defs,
        phis: &phis,
    };
    let lanes = st.map(|st| Lanes::new(p, st, &defs, &phis));
    // A VGPR value's barycentric kind and index, if it is one as loaded in
    // the lanes that run the instruction at `site`.
    let barycentric = |v: Option<Value>, site: Site| {
        let v = v?;
        let loaded = |v| match input_of(v) {
            Some(Input::Barycentric { kind, index }) => Some((kind, index)),
            _ => None,
        };
        loaded(v).or_else(|| loaded(lanes.as_ref()?.held(v, site)?))
    };
    let mut first_halves = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            let at = inst.machine.offset;
            let name = inst.name();
            match &inst.fields {
                Fields::Vintrp { dst, src, attr } => {
                    let attribute = attribute(inst, attr)?;
                    match (name, *src) {
                        ("v_interp_mov_f32", Operand::Const(vertex)) => {
                            io.interps
                                .push((site, Interp::Vertex { attribute, vertex }));
                        }
                        ("v_interp_p1_f32", _) => first_halves.push((site, attribute)),
                        ("v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                            let Operand::Vector { reg: d, .. } = *dst else {
                                return Err(unsupported(at, "an interpolation operand"));
                            };
                            // The first half's result is this one's old dst.
                            let interp = halves
                                .pair(
                                    attr,
                                    inst.read(Reg::V(d)),
                                    (inst.read(Reg::V(reg)), site),
                                    &barycentric,
                                )
                                .map_err(|what| unsupported(at, what))?;
                            push_pair(&mut io, site, interp, attribute);
                        }
                        _ => return Err(unsupported(at, "an interpolation form")),
                    }
                }
                Fields::Valu(v) if name.starts_with("v_interp_") => match name {
                    "v_interp_p1ll_f16" => {
                        first_halves.push((site, attribute(inst, &v.src[0])?));
                    }
                    "v_interp_p2_f16" => {
                        let attribute = attribute(inst, &v.src[0])?;
                        let read = |k: usize| match v.src.get(k) {
                            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                            _ => None,
                        };
                        let interp = halves
                            .pair(&v.src[0], read(2), (read(1), site), &barycentric)
                            .map_err(|what| unsupported(at, what))?;
                        push_pair(&mut io, site, interp, attribute);
                    }
                    _ => return Err(unsupported(at, "an interpolation form")),
                },
                Fields::Exp {
                    target,
                    src,
                    compr,
                    done,
                    ..
                } => {
                    let target = match *target {
                        t @ 0..=7 => Target::Color(t),
                        8 => Target::Depth,
                        9 => Target::Null,
                        t @ 12..=16 => Target::Position(t - 12),
                        20 => Target::Primitive,
                        32 if params.is_empty() => Target::Unread,
                        t @ 32..=63 => {
                            // Bit 7: a mesh program's per-primitive output.
                            let o = params.iter().find(|o| o.param & 0x7F == t - 32).ok_or(
                                unsupported(at, "a parameter export the stage data does not list"),
                            )?;
                            let (usage, row) = (o.usage, o.row);
                            if o.param & 0x80 != 0 {
                                Target::PrimitiveParam { usage, row }
                            } else {
                                Target::Param { usage, row }
                            }
                        }
                        _ => return Err(unsupported(at, "an export target")),
                    };
                    let values = src.map(|s| match s {
                        Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                        _ => None,
                    });
                    io.exports.push(Export {
                        site,
                        target,
                        values,
                        compressed: *compr,
                        done: *done,
                    });
                }
                _ => {}
            }
        }
    }
    if first_halves.is_empty() {
        return Ok(io);
    }
    // A loaded i/j pair normally becomes one host interpolation: its first
    // half need not be evaluated. A first half also read as data (or used
    // without a second half) must keep P0 + i * P10. Follow phi uses too,
    // without forcing ordinary pairs to read per-vertex attributes.
    let folded: std::collections::HashSet<_> = io
        .interps
        .iter()
        .filter_map(|(s, i)| matches!(i, Interp::Interpolated { .. }).then_some(*s))
        .collect();
    if let Some(lanes) = &lanes {
        // By lane: a register the compiler reuses keeps a first half's
        // result only where the next write does not run.
        let readers = Readers::new(p);
        for (site, attribute) in first_halves {
            // A first half a recognised second half completes is the
            // compiler's ordinary pair: what else reads its register later
            // are lanes that no longer hold it for any use (the register
            // reused under a mask the walk cannot match up: 123 world pixel
            // programs were left on `attributeAtVertex` for it, which the
            // converter refuses).
            // (An instruction that reads the first half's own value as an
            // operand, beside the pair, still makes it data.)
            let own: Vec<Value> = p.blocks[site.0].insts[site.1]
                .writes
                .iter()
                .map(|w| w.1)
                .collect();
            let users = || {
                own.iter()
                    .flat_map(|w| readers.insts.get(w).into_iter().flatten())
            };
            let paired = users().any(|r| folded.contains(r))
                && !users().any(|&(b, i)| {
                    let inst = &p.blocks[b].insts[i];
                    let operands = operand_reads(p, inst);
                    !folded.contains(&(b, i))
                        && inst
                            .reads
                            .iter()
                            .any(|r| own.contains(&r.1) && operands.contains(&r.0))
                });
            if !io.interps.iter().any(|(s, _)| *s == site)
                && !paired
                && lanes.read_as_data(site, &folded, &readers)
            {
                io.interps.push((site, Interp::Weighted { attribute }));
            }
        }
        return Ok(io);
    }
    let mut used: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| {
            blk.insts
                .iter()
                .enumerate()
                .map(move |(i, inst)| ((b, i), inst))
        })
        .filter(|(s, _)| !folded.contains(s))
        .flat_map(|(_, inst)| inst.reads.iter().map(|r| r.1))
        .collect();
    loop {
        let before = used.len();
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if used.contains(&phi.value) {
                used.extend(&phi.args);
            }
        }
        if used.len() == before {
            break;
        }
    }
    for (site, attribute) in first_halves {
        if !io.interps.iter().any(|(s, _)| *s == site)
            && p.blocks[site.0].insts[site.1]
                .writes
                .iter()
                .any(|w| used.contains(&w.1))
        {
            io.interps.push((site, Interp::Weighted { attribute }));
        }
    }
    Ok(io)
}

/// Where each value is read: the instructions, and the phis it is an
/// argument of.
struct Readers {
    insts: std::collections::HashMap<Value, Vec<Site>>,
    phis: std::collections::HashMap<Value, Vec<Value>>,
}

impl Readers {
    fn new(p: &Program) -> Self {
        let mut r = Readers {
            insts: Default::default(),
            phis: Default::default(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.reads {
                    let sites = r.insts.entry(v).or_default();
                    if sites.last() != Some(&(b, i)) {
                        sites.push((b, i));
                    }
                }
            }
        }
        r
    }
}

/// Register values as single lanes see them.
///
/// The IR is the wave's: a VGPR write defines the register's value for
/// every lane, and names the old value because lanes outside EXEC keep it.
/// So where the compiler reuses a register in some lanes (v0 and v1, the
/// loaded i and j, as temporaries in one arm of a per-lane branch) and
/// still reads the old content in others (the other arm interpolates), the
/// wave's value at the read is the write's or a phi over it, though no lane
/// that reads it took the write. The per-lane form ([`Structured`]) says
/// which lanes run an instruction: those that reach its block and satisfy
/// its guard. Two instructions whose conditions no lane satisfies together
/// run in different lanes.
///
/// Conditions of different blocks are compared as functions of the same
/// atoms, which holds while each atom has one value in a lane's run: a
/// block inside a loop contributes no condition, and nothing is concluded
/// from what a lane does there.
struct Lanes<'a> {
    p: &'a Program,
    st: &'a Structured,
    defs: &'a std::collections::HashMap<Value, Site>,
    phis: &'a std::collections::HashMap<Value, (usize, usize)>,
    /// Per block: on a cycle of the control-flow graph (made on first use).
    cyclic: std::cell::OnceCell<Vec<bool>>,
    seen: std::cell::RefCell<Meets>,
    /// Steps the walks of one program may still take.
    budget: std::cell::Cell<u32>,
}

/// A conjunction of per-lane conditions: each holds, or does not.
type Conds = Vec<(Bool, bool)>;

impl<'a> Lanes<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        defs: &'a std::collections::HashMap<Value, Site>,
        phis: &'a std::collections::HashMap<Value, (usize, usize)>,
    ) -> Self {
        Lanes {
            p,
            st,
            defs,
            phis,
            cyclic: std::cell::OnceCell::new(),
            seen: Default::default(),
            budget: std::cell::Cell::new(1 << 16),
        }
    }

    fn cyclic(&self, block: usize) -> bool {
        self.cyclic.get_or_init(|| {
            let n = self.p.blocks.len();
            (0..n)
                .map(|b| {
                    // Whether `b` is reachable from its successors.
                    let (mut seen, mut work) = (vec![false; n], self.p.blocks[b].exit.successors());
                    while let Some(x) = work.pop() {
                        if x == b {
                            return true;
                        }
                        if !std::mem::replace(&mut seen[x], true) {
                            work.extend(self.p.blocks[x].exit.successors());
                        }
                    }
                    false
                })
                .collect()
        })[block]
    }

    /// Whether some lane can satisfy all of `conds` (yes when unknown).
    fn meet(&self, conds: &Conds) -> bool {
        self.st.bools.meet_memo(conds, &mut self.seen.borrow_mut())
    }

    fn step(&self) -> bool {
        let left = self.budget.get();
        self.budget.set(left.saturating_sub(1));
        left > 0
    }

    /// What holds in the lanes that run the vector instruction at `site`.
    fn runs(&self, (b, i): Site, conds: &mut Conds) {
        if self.cyclic(b) {
            return;
        }
        conds.push((self.st.reach[b], true));
        if let Some(g) = self.st.guards[b][i] {
            conds.push((g, true));
        }
    }

    /// What holds in the lanes that go from block `from` to block `to`
    /// (`None`: no such edge).
    fn edge(&self, from: usize, to: usize, conds: &mut Conds) -> Option<()> {
        let when = match self.st.exits[from] {
            LaneExit::Jump(t) if t == to => None,
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => match (taken == to, not_taken == to) {
                (true, true) => None,
                (true, false) => Some((when, true)),
                (false, true) => Some((when, false)),
                (false, false) => return None,
            },
            _ => return None,
        };
        if !self.cyclic(from) {
            conds.push((self.st.reach[from], true));
            conds.extend(when);
        }
        Some(())
    }

    /// The instruction that defines `v` by writing a VGPR in the lanes that
    /// run it and leaving it alone in the others, with the register's value
    /// before it.
    fn masked_write(&self, v: Value) -> Option<(Site, Value)> {
        let &(b, i) = self.defs.get(&v)?;
        let inst = &self.p.blocks[b].insts[i];
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == v)?;
        let per_lane = match &inst.fields {
            // Not the writes of one lane picked by number, or of a
            // register picked by M0.
            Fields::Valu(_) => !matches!(
                inst.name(),
                "v_writelane_b32"
                    | "v_movreld_b32"
                    | "v_movrelsd_b32"
                    | "v_movrelsd_2_b32"
                    | "v_swaprel_b32"
            ),
            Fields::Vintrp { .. } | Fields::Image { .. } | Fields::Buffer { .. } => true,
            _ => false,
        };
        (matches!(reg, Reg::V(_)) && per_lane).then_some(((b, i), inst.read(reg)?))
    }

    /// The source of the plain register copy at `site` (`v_mov_b32 v, v`).
    fn copied(&self, (b, i): Site) -> Option<Value> {
        let inst = &self.p.blocks[b].insts[i];
        match &inst.fields {
            Fields::Valu(x)
                if inst.name() == "v_mov_b32"
                    && x.sdwa.is_none()
                    && x.dpp.is_none()
                    && (x.neg, x.abs, x.omod, x.clamp) == (0, 0, 0, false) =>
            {
                match x.src[..] {
                    [Operand::Vector { reg, dwords: 1 }] => inst.read(Reg::V(reg)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The program input that `v` is in every lane that runs the vector
    /// instruction at `site`, where `v` itself is a later write or a join:
    /// `None` when some such lane may hold something else.
    fn held(&self, v: Value, site: Site) -> Option<Value> {
        let mut conds = Conds::new();
        self.runs(site, &mut conds);
        (!self.cyclic(site.0)).then(|| self.input(v, &mut conds))?
    }

    /// [`Self::held`] for the lanes that satisfy `conds`.
    fn input(&self, mut v: Value, conds: &mut Conds) -> Option<Value> {
        loop {
            if !self.step() {
                return None;
            }
            if self.p.inputs.iter().any(|i| i.1 == v) {
                return Some(v);
            }
            if let Some((site, old)) = self.masked_write(v) {
                if self.cyclic(site.0) {
                    return None;
                }
                // A write none of these lanes ran left them the old value.
                let n = conds.len();
                self.runs(site, conds);
                let ran = self.meet(conds);
                conds.truncate(n);
                if !ran {
                    v = old;
                    continue;
                }
                // A copy all of them ran (they reached it: it defines what
                // they read) gave them its source.
                let copied = self.copied(site)?;
                if let Some(guard) = self.st.guards[site.0][site.1] {
                    conds.extend([(self.st.reach[site.0], true), (guard, false)]);
                    let skipped = self.meet(conds);
                    conds.truncate(n);
                    if skipped {
                        return None;
                    }
                }
                v = copied;
                continue;
            }
            let &(b, k) = self.phis.get(&v)?;
            if self.cyclic(b) {
                return None;
            }
            // One input over every edge these lanes can have come by.
            let mut found = None;
            for (&arg, &pred) in self.p.blocks[b].phis[k]
                .args
                .iter()
                .zip(&self.p.blocks[b].preds)
            {
                let n = conds.len();
                let came = self.edge(pred, b, conds).is_some() && self.meet(conds);
                let from = if came {
                    Some(self.input(arg, conds))
                } else {
                    None
                };
                conds.truncate(n);
                match (from, found) {
                    (None, _) => {}
                    (Some(None), _) => return None,
                    (Some(Some(x)), None) => found = Some(x),
                    (Some(Some(x)), Some(y)) if x == y => {}
                    (Some(Some(_)), Some(_)) => return None,
                }
            }
            return found;
        }
    }

    /// Whether the result of the first half at `first` is read as data: by
    /// an operand of an instruction that is not a recognised second half
    /// (`folded`), in a lane that still holds it.
    ///
    /// The result lives on in every later value of its register that some
    /// lane keeps it in: a write that does not run everywhere, a join.
    fn read_as_data(
        &self,
        first: Site,
        folded: &std::collections::HashSet<Site>,
        readers: &Readers,
    ) -> bool {
        let mut flow: Vec<Value> = self.p.blocks[first.0].insts[first.1]
            .writes
            .iter()
            .map(|w| w.1)
            .collect();
        let origin = flow.clone();
        let mut k = 0;
        while let Some(&x) = flow.get(k) {
            k += 1;
            for &phi in readers.phis.get(&x).into_iter().flatten() {
                if !flow.contains(&phi) {
                    flow.push(phi);
                }
            }
            for &(b, i) in readers.insts.get(&x).into_iter().flatten() {
                let inst = &self.p.blocks[b].insts[i];
                let operands = operand_reads(self.p, inst);
                for &(reg, _) in inst.reads.iter().filter(|r| r.1 == x) {
                    if operands.contains(&reg) && !folded.contains(&(b, i)) {
                        let mut conds = Conds::new();
                        self.runs((b, i), &mut conds);
                        self.runs(first, &mut conds);
                        if self.keeps(x, &origin, folded, &mut conds, &mut Vec::new()) {
                            return true;
                        }
                    }
                    if let Some(w) = inst.write(reg)
                        && !flow.contains(&w)
                    {
                        flow.push(w);
                    }
                }
            }
        }
        false
    }

    /// Whether `v` may hold bits of one of the values `origin` in a lane
    /// that satisfies `conds`. A recognised second half (`folded`) counts
    /// as writing its whole register, as lowering has it: the half a 16-bit
    /// one keeps of its first half's sum is not that sum.
    fn keeps(
        &self,
        v: Value,
        origin: &[Value],
        folded: &std::collections::HashSet<Site>,
        conds: &mut Conds,
        joins: &mut Vec<Value>,
    ) -> bool {
        if !self.step() || origin.contains(&v) {
            return self.meet(conds);
        }
        if self.p.inputs.iter().any(|i| i.1 == v) {
            return false;
        }
        if let Some(&(b, k)) = self.phis.get(&v) {
            // Once around a loop adds no way to hold the value.
            if joins.contains(&v) {
                return false;
            }
            joins.push(v);
            let phi = &self.p.blocks[b].phis[k];
            let kept = phi
                .args
                .iter()
                .zip(&self.p.blocks[b].preds)
                .any(|(&arg, &pred)| {
                    let n = conds.len();
                    let kept = self.edge(pred, b, conds).is_some()
                        && self.meet(conds)
                        && self.keeps(arg, origin, folded, conds, joins);
                    conds.truncate(n);
                    kept
                });
            joins.pop();
            return kept;
        }
        let Some(&(b, i)) = self.defs.get(&v) else {
            return false;
        };
        let Some((_, old)) = self.masked_write(v) else {
            // A write this pass does not follow: the old value if it reads one.
            let inst = &self.p.blocks[b].insts[i];
            let reg = inst.writes.iter().find(|w| w.1 == v).map(|w| w.0);
            return reg
                .and_then(|r| inst.read(r))
                .is_some_and(|old| self.keeps(old, origin, folded, conds, joins));
        };
        // A write of part of the dword keeps the rest where it runs too.
        let inst = &self.p.blocks[b].insts[i];
        let whole = folded.contains(&(b, i))
            || match &inst.fields {
                Fields::Valu(x) => {
                    !half_result(inst.name())
                        && x.sdwa.is_none_or(|s| s.dst_sel >= 6 || s.dst_unused != 2)
                }
                Fields::Vintrp { .. } => true,
                Fields::Image { d16, .. } => !d16,
                _ => !inst.name().contains("d16"),
            };
        if !whole {
            return self.keeps(old, origin, folded, conds, joins);
        }
        // The old value, in the lanes that reached the write and did not run it.
        let Some(guard) = self.st.guards[b][i] else {
            return false;
        };
        let n = conds.len();
        if !self.cyclic(b) {
            conds.extend([(self.st.reach[b], true), (guard, false)]);
        }
        let kept = self.meet(conds) && self.keeps(old, origin, folded, conds, joins);
        conds.truncate(n);
        kept
    }
}

/// Whether a VALU instruction of this name may write half a dword and
/// leave the register's other half as it was: its result type (the first
/// of two type suffixes, `v_cvt_<to>_<from>`) is a 16-bit one, and it is
/// not a packed operation (two halves) or `v_interp_p1ll_f16` (an f32 sum
/// of 16-bit parameters).
fn half_result(name: &str) -> bool {
    let is_type = |t: &&str| {
        let (kind, bits) = t.split_at(1.min(t.len()));
        "fiub".contains(kind) && !bits.is_empty() && bits.bytes().all(|c| c.is_ascii_digit())
    };
    let result = name.rsplit('_').take_while(is_type).last();
    result.is_some_and(|t| &t[1..] == "16") && !name.contains("_pk") && name != "v_interp_p1ll_f16"
}

/// The pixel input VGPRs that `addr` enables, with their meaning.
fn ps_vgprs(addr: u32) -> Vec<(u8, Input)> {
    let mut out = Vec::new();
    let mut next = 0u8;
    for (bit, &(count, kind)) in PS_VGPRS.iter().enumerate() {
        if addr >> bit & 1 == 0 {
            continue;
        }
        for index in 0..count {
            let input = match kind {
                Some(kind) => Input::Barycentric { kind, index },
                None => ps_system(bit),
            };
            out.push((next + index, input));
        }
        next += count;
    }
    out
}

/// An interpolation before its attribute is known: `barycentric` none
/// when i or j is computed.
struct Pair {
    barycentric: Option<Barycentric>,
    first: Vec<Site>,
}

impl Pair {
    fn with(self, attribute: Attribute) -> Interp {
        match self.barycentric {
            Some(barycentric) => Interp::Interpolated {
                attribute,
                barycentric,
                first: self.first,
            },
            None => Interp::Weighted { attribute },
        }
    }
}

/// Records interpolation `pair` at `site`, and its first halves too when
/// they evaluate on their own (computed barycentrics).
fn push_pair(io: &mut Io, site: Site, pair: Pair, attribute: Attribute) {
    if pair.barycentric.is_none() {
        for &f in &pair.first {
            if !io.interps.iter().any(|(s, _)| *s == f) {
                io.interps.push((f, Interp::Weighted { attribute }));
            }
        }
    }
    io.interps.push((site, pair.with(attribute)));
}

/// Finds the first halves of interpolations.
struct Halves<'a> {
    p: &'a Program,
    defs: &'a std::collections::HashMap<Value, Site>,
    phis: &'a std::collections::HashMap<Value, (usize, usize)>,
}

impl Halves<'_> {
    /// The interpolation whose second half reads the first half's result
    /// `acc`, the barycentric `j` (with the second half's site), and
    /// attribute `attr`: every first half must read the same attribute
    /// channel. With j and every first half's i loaded as one kind's, the
    /// pair interpolates with that kind; otherwise each half evaluates on
    /// its own (`Interp::Weighted`).
    fn pair(
        &self,
        attr: &Operand,
        acc: Option<Value>,
        (j, second): (Option<Value>, Site),
        barycentric: &impl Fn(Option<Value>, Site) -> Option<(Barycentric, u8)>,
    ) -> Result<Pair, &'static str> {
        let mut first = Vec::new();
        self.sites(
            acc.ok_or("an interpolation without its first half")?,
            &mut Vec::new(),
            &mut first,
        )?;
        let mut kind = match barycentric(j, second) {
            Some((kind, 1)) => Some(kind),
            _ => None,
        };
        for &site in &first {
            let (b, i) = site;
            let inst = &self.p.blocks[b].insts[i];
            let (a, i) = match &inst.fields {
                Fields::Vintrp {
                    src: Operand::Vector { reg, .. },
                    attr,
                    ..
                } if inst.name() == "v_interp_p1_f32" => (*attr, inst.read(Reg::V(*reg))),
                Fields::Valu(v) if inst.name() == "v_interp_p1ll_f16" => match v.src.get(1) {
                    Some(&Operand::Vector { reg, .. }) => (v.src[0], inst.read(Reg::V(reg))),
                    _ => return Err("an interpolation without its first half"),
                },
                _ => return Err("an interpolation without its first half"),
            };
            if a != *attr {
                return Err("interpolation halves of different attributes");
            }
            if kind.is_some_and(|k| barycentric(i, site) != Some((k, 0))) {
                kind = None;
            }
        }
        Ok(Pair {
            barycentric: kind,
            first,
        })
    }

    /// The instructions `v` comes from, through phis (`seen`: phis on the
    /// way; a loop back to one adds nothing).
    fn sites(
        &self,
        v: Value,
        seen: &mut Vec<Value>,
        out: &mut Vec<Site>,
    ) -> Result<(), &'static str> {
        if let Some(&site) = self.defs.get(&v) {
            if !out.contains(&site) {
                out.push(site);
            }
            return Ok(());
        }
        let &(b, i) = self
            .phis
            .get(&v)
            .ok_or("an interpolation without its first half")?;
        if !seen.contains(&v) {
            seen.push(v);
            for &a in &self.p.blocks[b].phis[i].args {
                self.sites(a, seen, out)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::ExportPatch;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 256).unwrap()
    }

    fn pixel(inputs: Vec<PsInput>, input_addr: u32) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control: 0,
                patches: Vec::<ExportPatch>::new(),
            },
            code: vec![],
        }
    }

    const TEXCOORD: PsInput = PsInput {
        usage: Usage::Generic,
        row: 1,
        mask: 3,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 1,
    };

    #[test]
    fn half_results_are_told_by_the_result_type() {
        for name in [
            "v_add_f16",
            "v_cvt_f16_f32",
            "v_fma_mixlo_f16",
            "v_interp_p2_f16",
            "v_frexp_exp_i16_f16",
            "v_lshlrev_b16",
        ] {
            assert!(half_result(name), "{name}");
        }
        for name in [
            "v_add_f32",
            "v_cvt_f32_f16",
            "v_fma_mix_f32",
            "v_interp_p1ll_f16",
            "v_pk_add_f16",
            "v_mad_i32_i16",
            "v_permlane16_b32",
            "v_cvt_pkrtz_f16_f32",
            "v_mov_b32",
        ] {
            assert!(!half_result(name), "{name}");
        }
    }

    #[test]
    fn interpolation_pairs_and_color_exports() {
        // Blit's pixel shader: TEXCOORD.xy from the perspective-center i/j
        // in v0/v1, then exported unconverted to MRT0.
        let p = program(&[
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0302_0102, // exp mrt0, v2, v1, v2, v3 done vm
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        let input = |reg| p.inputs.iter().find(|i| i.0 == Reg::V(reg)).unwrap().1;
        let center = |index| Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index,
        };
        assert!(io.inputs.contains(&(input(0), center(0))));
        assert!(io.inputs.contains(&(input(1), center(1))));
        // v2 and v3 are read before written but hold nothing.
        assert!(!io.inputs.iter().any(|i| i.0 == input(3)));
        assert_eq!(
            io.interps,
            [(
                (0, 1),
                Interp::Interpolated {
                    attribute: Attribute {
                        usage: Usage::Generic,
                        row: 1,
                        channel: 0,
                        high: false
                    },
                    barycentric: Barycentric::PerspectiveCenter,
                    first: vec![(0, 0)],
                }
            )]
        );
        let [e] = &io.exports[..] else {
            panic!("{:?}", io.exports)
        };
        assert_eq!(
            (e.target, e.done, e.compressed),
            (Target::Color(0), true, false)
        );
        assert_eq!(e.values[0], p.blocks[0].insts[1].write(Reg::V(2)));
    }

    #[test]
    fn unpaired_or_unknown_interpolation_fails() {
        // p2 alone: its old dst is no p1's result.
        let lone = program(&[0xC809_0001, S_ENDPGM]); // v_interp_p2_f32 v2, v1, attr0.x
        assert!(raise(&lone, &pixel(vec![TEXCOORD], 2)).is_err());
        // attr1 is not in the stage data.
        let other = program(&[0xC808_0400, S_ENDPGM]); // v_interp_p1_f32 v2, v0, attr1.x
        assert!(raise(&other, &pixel(vec![TEXCOORD], 2)).is_err());
    }

    #[test]
    fn computed_barycentrics_evaluate_each_half() {
        // i scaled before the first half: both halves stand on their own.
        let p = program(&[
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        let attribute = Attribute {
            usage: Usage::Generic,
            row: 1,
            channel: 0,
            high: false,
        };
        let mut interps = io.interps.clone();
        interps.sort_by_key(|i| i.0);
        assert_eq!(
            interps,
            [
                ((0, 1), Interp::Weighted { attribute }),
                ((0, 2), Interp::Weighted { attribute }),
            ]
        );
    }

    #[test]
    fn first_halves_read_through_a_phi_keep_their_partial_values() {
        let p = program(&[
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0002, // s_cbranch_scc1 -> second first half
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xBF82_0001, // s_branch -> export
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        assert_eq!(io.interps.len(), 2);
        assert!(
            io.interps
                .iter()
                .all(|(_, i)| matches!(i, Interp::Weighted { .. }))
        );
    }

    #[test]
    fn a_standalone_f16_first_half_is_weighted() {
        let p = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        let io = raise(
            &p,
            &pixel(
                vec![PsInput {
                    fp16: true,
                    ..TEXCOORD
                }],
                2,
            ),
        )
        .unwrap();
        assert!(matches!(&io.interps[..], [(_, Interp::Weighted { .. })]));
    }

    /// [`raise_lanes`] with the program's per-lane form.
    fn lanes(p: &Program, native: &NativeProgram) -> Io {
        let st = crate::structure::structure(p).unwrap();
        raise_lanes(p, native, Some(&st)).unwrap()
    }

    fn weighted(io: &Io) -> usize {
        io.interps
            .iter()
            .filter(|(_, i)| matches!(i, Interp::Weighted { .. }))
            .count()
    }

    const S_SAVE: u32 = 0xBE84_037E; // s_mov_b32 s4, exec_lo
    const V_CMPX: u32 = 0x7C28_0300; // v_cmpx_gt_f32 exec, v0, v1
    const ZERO_I: u32 = 0x7E00_0280; // v_mov_b32 v0, 0
    const ZERO_J: u32 = 0x7E02_0280; // v_mov_b32 v1, 0
    const S_RESTORE: u32 = 0xBEFE_0304; // s_mov_b32 exec_lo, s4
    const P1_V4: u32 = 0xC810_0000; // v_interp_p1_f32 v4, v0, attr0.x
    const P2_V4: u32 = 0xC811_0001; // v_interp_p2_f32 v4, v1, attr0.x
    const EXP_V4: [u32; 2] = [0xF800_180F, 0x0404_0404];

    #[test]
    fn weights_zeroed_in_the_other_arm_are_still_the_barycentrics() {
        // One arm of a per-lane branch uses v0/v1 as temporaries; the
        // other arm's lanes still hold the loaded i and j.
        let p = program(&[
            S_SAVE,
            V_CMPX,
            0xBF88_0003, // s_cbranch_execz -> else
            ZERO_I,
            ZERO_J,
            0x7E08_0300, // v_mov_b32 v4, v0
            0x8A7E_7E04, // s_andn2_b32 exec_lo, s4, exec_lo
            0xBF88_0002, // s_cbranch_execz -> join
            P1_V4,
            P2_V4,
            S_RESTORE,
            EXP_V4[0],
            EXP_V4[1],
            S_ENDPGM,
        ]);
        let native = pixel(vec![TEXCOORD], 2);
        // Without the per-lane form the weights are the masked writes.
        assert_eq!(weighted(&raise(&p, &native).unwrap()), 2);
        let io = lanes(&p, &native);
        let [(_, Interp::Interpolated { barycentric, .. })] = &io.interps[..] else {
            panic!("{:?}", io.interps)
        };
        assert_eq!(*barycentric, Barycentric::PerspectiveCenter);
    }

    #[test]
    fn weights_zeroed_in_the_same_lanes_stay_weighted() {
        let p = program(&[
            S_SAVE,
            V_CMPX,
            0xBF88_0004, // s_cbranch_execz -> join
            ZERO_I,
            ZERO_J,
            P1_V4,
            P2_V4,
            S_RESTORE,
            EXP_V4[0],
            EXP_V4[1],
            S_ENDPGM,
        ]);
        assert_eq!(weighted(&lanes(&p, &pixel(vec![TEXCOORD], 2))), 2);
    }

    #[test]
    fn weights_zeroed_in_one_arm_stay_weighted_after_the_join() {
        let p = program(&[
            S_SAVE,
            V_CMPX,
            0xBF88_0002, // s_cbranch_execz -> join
            ZERO_I,
            ZERO_J,
            S_RESTORE,
            P1_V4,
            P2_V4,
            EXP_V4[0],
            EXP_V4[1],
            S_ENDPGM,
        ]);
        assert_eq!(weighted(&lanes(&p, &pixel(vec![TEXCOORD], 2))), 2);
    }

    #[test]
    fn a_reused_f16_first_half_register_is_not_read_as_data() {
        // The compiler reuses the first half's register once the second
        // half has taken it; the new write only names the old value.
        let p = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7E04_0301, // v_mov_b32 v2, v1
            0xF800_180F,
            0x0203_0203, // exp mrt0, v3, v2, v3, v2 done vm
            S_ENDPGM,
        ]);
        let native = pixel(
            vec![PsInput {
                fp16: true,
                ..TEXCOORD
            }],
            2,
        );
        let io = lanes(&p, &native);
        assert!(
            matches!(&io.interps[..], [(_, Interp::Interpolated { .. })]),
            "{:?}",
            io.interps
        );
    }

    #[test]
    fn an_f16_first_half_exported_beside_its_second_half_is_weighted() {
        let p = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xF800_180F,
            0x0203_0203, // exp mrt0, v3, v2, v3, v2 done vm
            S_ENDPGM,
        ]);
        let native = pixel(
            vec![PsInput {
                fp16: true,
                ..TEXCOORD
            }],
            2,
        );
        assert!(weighted(&lanes(&p, &native)) > 0);
    }

    #[test]
    fn mesh_inputs_and_primitive_export() {
        let mesh = |words: &[u32]| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let p = crate::ir::build(&code, true, 256).unwrap();
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: true,
                vgprs: 256,
                layout: vec![],
                used: vec![],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: vec![],
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code,
            };
            raise(&p, &native)
        };
        let io = mesh(&[
            0x7E04_0505, // v_readfirstlane_b32 s2, v5
            0xF800_0941,
            0x0000_0009, // exp prim, v9, off, off, off done
            S_ENDPGM,
        ])
        .unwrap();
        assert!(io.inputs.iter().any(|i| i.1 == Input::MeshGroup));
        assert_eq!(io.exports[0].target, Target::Primitive);
        // The group input is uniform only as the first lane reads it.
        assert!(mesh(&[0x7E02_0305, S_ENDPGM]).is_err()); // v_mov_b32 v1, v5
        // Also as an operand of a write to v5, or after a join.
        let per_lane: [&[u32]; 5] = [
            &[0x4A0A_0305, S_ENDPGM],              // v_add_nc_u32 v5, v5, v1
            &[0x7E0A_0D05, S_ENDPGM],              // v_cvt_f32_u32 v5, v5
            &[0xDC30_8000, 0x0500_0005, S_ENDPGM], // global_load_dword v5, v5, s[0:1]
            &[0x7E0A_CB01, S_ENDPGM],              // v_swap_b32 v5, v1
            &[
                0xBF06_8001, // s_cmp_eq_u32 s1, 0
                0xBF85_0001, // s_cbranch_scc1 -> 0xc
                0x7E0A_0280, // v_mov_b32 v5, 0
                0x7E02_0305, // 0xc: v_mov_b32 v1, v5
                S_ENDPGM,
            ],
        ];
        let accepted: Vec<_> = per_lane.iter().filter(|w| mesh(w).is_ok()).collect();
        assert!(accepted.is_empty(), "accepted: {accepted:08X?}");
        // Overwriting v5 reads the group input only for lanes outside EXEC:
        // v_mov_b32 v5, 0; v_mov_b32 v1, v5.
        assert!(mesh(&[0x7E0A_0280, 0x7E02_0305, S_ENDPGM]).is_ok());
        // Skipping that write with s_cbranch_execz is the same case: under the
        // same mask, the read sees only the 0.
        let reuse = [
            0x7E04_0505, // v_readfirstlane_b32 s2, v5
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBF88_0001, // s_cbranch_execz -> 0x14
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x88FE_067E, // 0x14: s_or_b64 exec, exec, s[6:7]
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBF88_0001, // s_cbranch_execz -> 0x24
            0x7E02_0305, // v_mov_b32 v1, v5
            0x88FE_067E, // 0x24: s_or_b64 exec, exec, s[6:7]
            S_ENDPGM,
        ];
        assert_eq!(mesh(&reuse).map(|_| ()), Ok(()));
    }

    #[test]
    fn pixel_vgprs_follow_the_input_address() {
        // Linear center (bit 5), then position x and y (bits 8, 9).
        let v = ps_vgprs(1 << 5 | 1 << 8 | 1 << 9);
        assert_eq!(
            v,
            [
                (
                    0,
                    Input::Barycentric {
                        kind: Barycentric::LinearCenter,
                        index: 0
                    }
                ),
                (
                    1,
                    Input::Barycentric {
                        kind: Barycentric::LinearCenter,
                        index: 1
                    }
                ),
                (2, Input::Position(0)),
                (3, Input::Position(1)),
            ]
        );
    }
}
