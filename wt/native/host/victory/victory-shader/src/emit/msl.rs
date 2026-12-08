//! A translated program as Metal Shading Language source (`XH_SHADER_BACKEND=msl`): the
//! lowered and cleaned-up module ([`Shader`], what `finish` would write as DXIL) printed as
//! one MSL function, so that neither the DXIL container nor Apple's Metal Shader Converter
//! is needed to run it.
//!
//! The source keeps the converter's binding model, so the renderer binds for it exactly
//! what it binds for a converted shader, and a pipeline may mix the two:
//!
//! * buffer 0 is the view heap and buffer 1 the sampler heap, arrays of 24-byte entries
//!   (address, texture or sampler, metadata) indexed by the title's descriptor index;
//!   buffer 2 is the stage's own argument buffer: the user-data dwords, then one 8-byte
//!   entry per root view, then the address of the immediate samplers' table;
//! * stage inputs and outputs are named by semantic (`user(texcoord1)`), one per signature
//!   element with the element's own type, vertex inputs are attributes from 11 up;
//! * every texture is declared with float texels unless its handle says integers, a view
//!   the program writes is `access::read_write`, and a read through one is preceded by a
//!   fence, as the converter emits them.
//!
//! What was read off the converter's output (its AIR for 400 of the title's shaders,
//! `analysis/shaders/msl/ref`) rather than assumed: the names above, the array slice as
//! the rounded coordinate, first-bit-high as a count from the top bit, `FMad` as a fused
//! multiply-add, plain float-to-integer conversions and integer divisions, no test for a
//! null texture except in a size query, and no use of an entry's metadata for the least
//! level or the level bias. Nothing here has been compared with the console.
//!
//! Control flow: the module's graph is reducible (a back edge always enters a block that
//! dominates its source; anything else is refused), and is printed after Ramsey's
//! "Beyond Relooper" scheme: a block's code, then inside-out the blocks it dominates that
//! several edges enter, each after a `do { } while (false)` its entering edges break out
//! of; a loop header's code inside `while (true)`. A jump past more than one such
//! construct sets `_jmp` and breaks, and each construct on the way passes it on.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use super::bitcode::{
    Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V, for_each_operand, pred, successors,
};
use super::container::SigElement;
use super::shader::{
    ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, Shader, USER_DATA_SPACE,
};
use super::{HostShader, ShaderError};

/// What the emitted source depends on besides the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MslConfig {
    /// Loads and stores through a view with a length (a heap entry, a root view bound as a
    /// table) are checked against it: a load past the end reads zero, a store is dropped.
    pub bounds_check: bool,
    /// `[[invariant]]` on a vertex stage's position.
    pub position_invariant: bool,
    /// Targets 0 and 1 are the two sources of colour attachment 0 (dual-source blending).
    pub dual_source: bool,
    /// The title's root SRVs and UAVs are bound as one-entry tables (the argument buffer
    /// holds the entry's address) instead of as the buffer's address.
    pub root_views_tables: bool,
    /// The program as Metal's intermediate form (AIR, as LLVM text for `air-as`) instead of
    /// as source: `air.rs`.
    pub air: bool,
    /// Direct bind (`DESIGN-BINDING.md`; AIR only): the program reads the title's own
    /// 32-byte view records and the host's two tables instead of the host's 24-byte
    /// mirror of the view heap. Its entry point is [`MSL_ENTRY_DIRECT`]. See [`direct`].
    pub direct_bind: bool,
    /// With [`Self::direct_bind`]: a slot's stride word and a view's title address are
    /// read from the slot's record, not from the host's side buffer (root SRV 255).
    pub direct_strides: bool,
}

/// The entry point of a program emitted with [`MslConfig::direct_bind`]: a library says
/// by this name which binding it was written for.
pub const MSL_ENTRY_DIRECT: &str = "main0_abi2";

/// The direct-bind ABI (`DESIGN-BINDING.md` sections 3 to 5): what a program reads and
/// where, for the emitter, the host and `xsm-kdiff` alike.
///
/// Buffer 0 is the ROOT BLOCK (constant memory, [`ROOT_BYTES`] bytes): the address of the
/// title's view heap (its 32-byte records, slot `i` at byte `32 * i`), of the page table,
/// of the texture table, the first page the page table's high segment covers, and the
/// address of the host's buffer of zeros that a null or unmapped view reads.
///
/// A view record (dwords): 0 the tag [`TAG`]; 1, 2 the host's own (no program reads
/// them); 3 `kind | flags | format << 8 | stride << 16`; 4 the title address' low 32 bits
/// (a buffer) or the texture-view id (a texture); 5 the address' bits 47..32 and, in its
/// high half, a typed buffer's texture-view id (while typed buffers are texture-buffer
/// objects: below 2^16); 6 the view's length in bytes; 7 a buffer view's page-table
/// entry number, worked out by the host when it writes the record ([`direct::page_entry`]).
pub mod direct {
    /// "vVIE": dword 0 of every view record the host wrote (a free slot holds the title's
    /// pool link there, raw data anything).
    pub const TAG: u32 = u32::from_le_bytes(*b"vVIE");
    pub const RECORD_BYTES: u32 = 32;
    /// Dword 3, bits 3..0.
    pub const KIND_MASK: u32 = 15;
    pub const KIND_BUFFER: u32 = 1;
    pub const KIND_TEXTURE: u32 = 2;
    /// Dword 3: the view is unordered access.
    pub const FLAG_WRITES: u32 = 1 << 4;
    /// Dword 3: a null view.
    pub const FLAG_NULL: u32 = 1 << 5;
    /// Dword 3: a typed buffer view of an integer format (`VIEW_INTEGER` of the strides
    /// word), and of a signed one (`VIEW_SIGNED`).
    pub const FLAG_INTEGER: u32 = 1 << 6;
    pub const FLAG_SIGNED: u32 = 1 << 7;
    /// Dword 3, bits 15..8: 0, or the unified GFX10 buffer format number of a typed view.
    pub const FORMAT_SHIFT: u32 = 8;
    /// Dword 3, bits 31..16: bytes per element (0: none).
    pub const STRIDE_SHIFT: u32 = 16;
    /// Root block: byte offsets of its five fields, and its size.
    pub const ROOT_HEAP: u32 = 0;
    pub const ROOT_PAGES: u32 = 8;
    pub const ROOT_TEXTURES: u32 = 16;
    pub const ROOT_PAGE0: u32 = 24;
    pub const ROOT_NULL: u32 = 32;
    pub const ROOT_BYTES: u32 = 40;
    /// The page table: `u64` entries, one per 64 KiB of title addresses, the GPU address
    /// of the page's first byte (0: not mapped). Entries `0..HIGH_PAGES` are the pages
    /// from the root block's first page on; `HIGH_PAGES..HIGH_PAGES + LOW_PAGES` those
    /// from [`LOW_PAGE0`] on. The last entry of the high segment is never filled: an
    /// address outside both segments reads it.
    pub const HIGH_PAGES: u64 = 1 << 21;
    pub const LOW_PAGES: u64 = 1 << 16;
    pub const LOW_PAGE0: u64 = 0x1_0000_0000 >> 16;
    pub const PAGE_TABLE_BYTES: u64 = (HIGH_PAGES + LOW_PAGES) * 8;
    /// The entry never filled: what an address outside both segments, and a record that
    /// is no buffer view, read.
    pub const NO_PAGE: u64 = HIGH_PAGES - 1;
    /// The page-table entry number of title address `va`, the high segment beginning at
    /// page `page0`: dword 7 of a buffer view's record.
    pub const fn page_entry(va: u64, page0: u64) -> u64 {
        let page = va >> 16;
        let (high, low) = (page.wrapping_sub(page0), page.wrapping_sub(LOW_PAGE0));
        if high < HIGH_PAGES - 1 {
            high
        } else if low < LOW_PAGES - 1 {
            HIGH_PAGES + low
        } else {
            NO_PAGE
        }
    }
    /// Typed buffers' texture-view ids are below this (they share dword 5 with the address).
    pub const TYPED_IDS: u32 = 1 << 16;
    /// The texture table: [`TEXTURE_IDS`] entries of [`TEXTURE_ENTRY_BYTES`]: the
    /// texture's resource id (8 bytes), its least level as a float (at 8), flags (at 12;
    /// the low 8 bits: a typed buffer's first element).
    pub const TEXTURE_IDS: u32 = 1 << 17;
    pub const TEXTURE_ENTRY_BYTES: u32 = 16;
    /// The ids of the null textures by DXIL resource kind (what a record that is no
    /// texture view reads as): 2D 0, 1D 1, 3D 2, cube 3, 2D array 4, cube array 5, typed
    /// buffer 6, anything else 7.
    pub const fn null_id(kind: u32) -> u32 {
        match kind {
            2 => 0,
            1 => 1,
            4 => 2,
            5 => 3,
            7 => 4,
            9 => 5,
            10 => 6,
            _ => 7,
        }
    }
}

/// A program as MSL source and what the renderer needs to know to bind for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MslOutput {
    pub source: String,
    /// In the shape of the converter's reflection (the fields `xenora-shader-metal` reads).
    pub reflection_json: String,
    /// The argument buffer's entries in order: `IRResourceType` (0 table, 1 constants,
    /// 2 CBV, 3 SRV, 4 UAV), space, register, byte offset, size in bytes.
    pub root_locations: Vec<(u32, u32, u32, u32, u64)>,
}

/// The name of the function every emitted source defines.
pub const MSL_ENTRY: &str = "main0";

/// Everything an emitted source depends on besides the container and [`MslConfig`]: this
/// file and the rest of the translator.
pub fn msl_fingerprint() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(env!("VICTORY_SHADER_MSL_HASH").as_bytes());
    out.extend_from_slice(&super::translation_fingerprint());
    out
}

thread_local! {
    static REQUEST: Cell<Option<MslConfig>> = const { Cell::new(None) };
}

/// Set while [`translate_msl`] runs on this thread: `Shader::finish` then returns
/// [`blob`] in place of a DXIL container.
pub(super) fn capturing() -> Option<MslConfig> {
    REQUEST.get()
}

/// The source of `shader` (or why there is none) in the bytes a `HostShader` carries as its
/// DXIL: the translator tries a program in several forms and keeps one, and what is kept
/// must be that form's source.
pub(super) fn blob(shader: &Shader, config: &MslConfig) -> Vec<u8> {
    let made = if config.air {
        super::air::emit(shader, config)
    } else if config.direct_bind {
        Err("direct bind, which is written for the AIR form only")
    } else {
        emit(shader, config)
    };
    match made {
        Ok(o) => {
            let mut b = b"XMSL".to_vec();
            b.extend((o.root_locations.len() as u32).to_le_bytes());
            for l in &o.root_locations {
                for x in [l.0, l.1, l.2, l.3] {
                    b.extend(x.to_le_bytes());
                }
                b.extend(l.4.to_le_bytes());
            }
            b.extend((o.reflection_json.len() as u32).to_le_bytes());
            b.extend(o.reflection_json.as_bytes());
            b.extend(o.source.as_bytes());
            b
        }
        Err(what) => {
            let mut b = b"XMSE".to_vec();
            b.extend(what.as_bytes());
            b
        }
    }
}

fn unblob(b: &[u8]) -> Result<MslOutput, &'static str> {
    const BAD: &str = "the program has no Metal Shading Language form (not a compute, vertex, pixel or mesh program of the usual path)";
    if let Some(what) = b.strip_prefix(b"XMSE") {
        // (a `ShaderError` carries a static text: the few distinct refusals are kept)
        static KEPT: std::sync::Mutex<BTreeSet<&'static str>> =
            std::sync::Mutex::new(BTreeSet::new());
        let what = String::from_utf8_lossy(what);
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        return Err(match kept.get(what.as_ref()) {
            Some(k) => k,
            None => {
                let k: &'static str = Box::leak(what.into_owned().into_boxed_str());
                kept.insert(k);
                k
            }
        });
    }
    let mut rest = b.strip_prefix(b"XMSL").ok_or(BAD)?;
    let u32_ = |rest: &mut &[u8]| -> Result<u32, &'static str> {
        let (head, tail) = rest.split_at_checked(4).ok_or(BAD)?;
        *rest = tail;
        Ok(u32::from_le_bytes(head.try_into().unwrap()))
    };
    let n = u32_(&mut rest)?;
    let mut root_locations = Vec::new();
    for _ in 0..n {
        let (a, b_, c, d) = (
            u32_(&mut rest)?,
            u32_(&mut rest)?,
            u32_(&mut rest)?,
            u32_(&mut rest)?,
        );
        let (lo, hi) = (u32_(&mut rest)?, u32_(&mut rest)?);
        root_locations.push((a, b_, c, d, u64::from(lo) | u64::from(hi) << 32));
    }
    let len = u32_(&mut rest)? as usize;
    let (json, source) = rest.split_at_checked(len).ok_or(BAD)?;
    Ok(MslOutput {
        source: String::from_utf8(source.to_vec()).map_err(|_| BAD)?,
        reflection_json: String::from_utf8(json.to_vec()).map_err(|_| BAD)?,
        root_locations,
    })
}

/// Translates the vertex, pixel, compute or mesh program of a console shader container to
/// Metal Shading Language: [`super::translate`] with the source in place of the DXIL (the
/// returned `HostShader` has none).
pub fn translate_msl(
    container: &[u8],
    config: &MslConfig,
) -> Result<(HostShader, MslOutput), ShaderError> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            REQUEST.set(None);
        }
    }
    let _reset = Reset;
    REQUEST.set(Some(*config));
    let mut host = super::translate(container)?;
    let out = unblob(&host.dxil).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
    host.dxil = Vec::new();
    Ok((host, out))
}

// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    Compute,
    Vertex,
    Fragment,
    Mesh,
}

/// Where a handle's resource comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    UserData,
    RootCbv(u8),
    RootSrv(u8),
    RootUav(u8),
    StaticSampler(u32),
    Heap { index: V, sampler: bool },
}

/// A `dx.types.Handle` value: its source and its annotation.
#[derive(Debug, Clone, Copy)]
pub(super) struct Handle {
    pub source: Source,
    pub props0: u32,
    pub props1: u32,
}

impl Handle {
    /// DXIL's resource kind: 1 to 9 textures, 10 typed buffer, 11 raw, 12 structured,
    /// 13 constant buffer, 14 sampler.
    pub fn kind(self) -> u32 {
        self.props0 & 0xff
    }
    pub fn uav(self) -> bool {
        self.props0 & 0x1000 != 0
    }
    /// The texel type of a texture or typed buffer.
    pub fn elem(self) -> &'static str {
        match self.props1 & 0xff {
            4 => "int",
            5 => "uint",
            6 | 7 => "ulong",
            _ => "float",
        }
    }
}

/// A construct `break` leaves (and, for a loop, `continue` restarts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Brk {
    /// `while (true)` around the loop headed by this block.
    Loop(usize),
    /// `do { } while (false)` followed by this block's code.
    Block(usize),
}

impl Brk {
    /// What `_jmp` holds for a jump to this construct's target.
    fn id(self) -> u32 {
        match self {
            Brk::Block(b) => 2 * b as u32 + 1,
            Brk::Loop(b) => 2 * b as u32 + 2,
        }
    }
}

struct Ctx {
    kind: Brk,
    /// `_jmp` values of jumps that leave this construct for one further out.
    crossing: BTreeSet<u32>,
    /// A jump from deeper inside ends at this block's exit.
    targeted: bool,
}

enum Act {
    Tree(usize),
    Code(usize),
    Edge(usize, usize),
    Open(Brk),
    Close(Brk),
    /// A line, with the indentation's change before and after it.
    Text(String, i32, i32),
}

/// The shape of the control flow: an order with every loop's blocks together, and where
/// each block's code goes.
struct Flow {
    /// Position in the order (`usize::MAX`: not reached).
    pos: Vec<usize>,
    /// Several forward edges enter the block.
    merge: Vec<bool>,
    header: Vec<bool>,
    /// The merge blocks a block immediately dominates, in order: those inside its loop
    /// (all of them, for a block that heads none), and those outside.
    kids_in: Vec<Vec<usize>>,
    kids_out: Vec<Vec<usize>>,
    /// The block whose code follows the place of the block's terminator when control
    /// simply runs on.
    fall: Vec<Option<usize>>,
    /// A merge block some edge reaches from a place where control does not simply run on
    /// to it: it needs its `do { } while (false)`.
    real: Vec<bool>,
}

#[derive(Default)]
struct Uses {
    lid: bool,
    gid: bool,
    flat: bool,
    lane: bool,
    vid: bool,
    iid: bool,
    front: bool,
    sample: bool,
    prim: bool,
    bary: bool,
    coverage: bool,
    lds_atomic: bool,
}

struct Em<'a> {
    s: &'a Shader,
    m: &'a Module,
    cfg: MslConfig,
    stage: Stage,
    live: Vec<bool>,
    handles: HashMap<u32, Handle>,
    flow: Flow,
    /// Declared at the top of the function: a value read outside the block that makes it.
    hoisted: Vec<bool>,
    uses: Uses,
    /// The function's statements.
    body: String,
    indent: usize,
    ctx: Vec<Ctx>,
    jumps: bool,
    /// Texture types named in the body: alias and type.
    aliases: BTreeMap<String, String>,
    tmp: u32,
    /// A mesh stage's vertex (primitive) with stores not yet handed to the mesh: its index.
    mesh_vertex: Option<String>,
    mesh_primitive: Option<String>,
    /// The argument buffer's fields.
    top: Vec<Top>,
}

struct Top {
    /// The field's declaration in `_AB`.
    decl: String,
    kind: u32,
    space: u32,
    slot: u32,
    offset: u32,
    size: u32,
    type_name: &'static str,
}

type R<T> = Result<T, &'static str>;

fn emit(s: &Shader, cfg: &MslConfig) -> R<MslOutput> {
    if s.geometry.is_some() {
        return Err("a geometry stage, which Metal does not have");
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
    // A program that still needs a console wave of 64 lanes (no narrower form of it was
    // found): the host's waves are 32, and its wave operations would see half of each.
    // (The converter refuses the same programs: "unsupported wave size".)
    let host_wave = super::lower::host_max_wave();
    if host_wave != 0 && s.wave_size.is_some_and(|lanes| lanes > host_wave) {
        return Err("a wave of more lanes than the host's");
    }
    let m = &s.m;
    let live = m.live();
    for (i, inst) in m.insts.iter().enumerate() {
        if live[i] && matches!(m.types[inst.ty.0 as usize], TypeDef::Double) {
            return Err("64-bit floats, which Metal does not have");
        }
    }
    let flow = flow(m)?;
    let mut e = Em {
        s,
        m,
        cfg: *cfg,
        stage,
        live,
        handles: HashMap::new(),
        flow,
        hoisted: vec![false; m.insts.len()],
        uses: Uses::default(),
        body: String::new(),
        indent: 1,
        ctx: Vec::new(),
        jumps: false,
        aliases: BTreeMap::new(),
        tmp: 0,
        mesh_vertex: None,
        mesh_primitive: None,
        top: Vec::new(),
    };
    e.layout();
    e.scan()?;
    e.run()?;
    e.assemble()
}

/// Whether `a` dominates `b` (`number`: the dominator tree's own order).
fn dominates(idom: &[usize], number: &[usize], a: usize, b: usize) -> bool {
    let mut x = b;
    while number[x] > number[a] {
        x = idom[x];
    }
    x == a
}

fn flow(m: &Module) -> R<Flow> {
    let n = m.blocks.len();
    if n == 0 {
        return Err("a program without code");
    }
    let tree = m.dominator_tree();
    let mut number = vec![usize::MAX; n];
    for (k, &b) in tree.order.iter().enumerate() {
        number[b] = k;
    }
    let succs = |b: usize| successors(m.blocks[b].term);
    // Back edges and the loops they close.
    let mut header = vec![false; n];
    let mut latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &tree.order {
        if m.blocks[u].term.is_none() {
            return Err("a block without an end");
        }
        for &v in succs(u).iter() {
            if number[v] <= number[u] {
                if !dominates(&tree.idom, &number, v, u) {
                    return Err(
                        "control flow that is not reducible, which the MSL emitter does not print",
                    );
                }
                header[v] = true;
                latches.entry(v).or_default().push(u);
            }
        }
    }
    let mut bodies: Vec<(usize, Vec<bool>, usize)> = Vec::new();
    for (&h, sources) in &latches {
        let mut body = vec![false; n];
        body[h] = true;
        let mut count = 1;
        let mut stack = Vec::new();
        for &u in sources {
            if !body[u] {
                body[u] = true;
                count += 1;
                stack.push(u);
            }
        }
        while let Some(x) = stack.pop() {
            for &p in &tree.preds[x] {
                if !body[p] {
                    body[p] = true;
                    count += 1;
                    stack.push(p);
                }
            }
        }
        bodies.push((h, body, count));
    }
    // Largest first: a block's innermost loop is the last one set.
    bodies.sort_by_key(|(_, _, count)| std::cmp::Reverse(*count));
    let mut loop_of: Vec<Option<usize>> = vec![None; n];
    let mut parent: Vec<Option<usize>> = vec![None; bodies.len()];
    let mut index_of_header = vec![usize::MAX; n];
    for (k, (h, body, _)) in bodies.iter().enumerate() {
        parent[k] = loop_of[*h];
        index_of_header[*h] = k;
        for b in 0..n {
            if body[b] {
                loop_of[b] = Some(k);
            }
        }
    }
    // An order with every loop's blocks together: an edge that leaves loops is followed
    // from the header of the outermost loop it leaves, before that loop's own edges.
    let mut exits: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut inside: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &tree.order {
        for &v in succs(u).iter() {
            if number[v] <= number[u] {
                continue;
            }
            match loop_of[u] {
                Some(l) if !bodies[l].1[v] => {
                    let mut outer = l;
                    while let Some(p) = parent[outer]
                        && !bodies[p].1[v]
                    {
                        outer = p;
                    }
                    let h = bodies[outer].0;
                    if !exits[h].contains(&v) {
                        exits[h].push(v);
                    }
                }
                _ => {
                    if !inside[u].contains(&v) {
                        inside[u].push(v);
                    }
                }
            }
        }
    }
    let next = |b: usize, k: usize| -> Option<usize> {
        let e = &exits[b];
        if k < e.len() {
            return Some(e[k]);
        }
        // (the second successor first: the first then comes first in the order)
        let i = &inside[b];
        let k = k - e.len();
        (k < i.len()).then(|| i[i.len() - 1 - k])
    };
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(tree.order.len());
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        match next(b, k) {
            Some(s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    let mut pos = vec![usize::MAX; n];
    for (k, &b) in post.iter().enumerate() {
        pos[b] = k;
    }
    let mut merge = vec![false; n];
    for &v in &tree.order {
        let mut forward = 0;
        for &p in &tree.preds[v] {
            if pos[p] == usize::MAX {
                return Err("a block the MSL emitter's order does not reach");
            }
            let back = number[v] <= number[p];
            if !back {
                if pos[p] >= pos[v] {
                    return Err("an order of blocks that does not follow the edges");
                }
                forward += 1;
            }
        }
        merge[v] = forward >= 2;
    }
    let mut kids_in = vec![Vec::new(); n];
    let mut kids_out = vec![Vec::new(); n];
    for &x in &tree.order {
        let mut kids: Vec<usize> = tree.children[x]
            .iter()
            .copied()
            .filter(|&c| merge[c])
            .collect();
        kids.sort_by_key(|&c| pos[c]);
        for c in kids {
            if header[x] && !bodies[index_of_header[x]].1[c] {
                kids_out[x].push(c);
            } else {
                kids_in[x].push(c);
            }
        }
        // (a loop's blocks come before what follows it)
        if let (Some(&i), Some(&o)) = (kids_in[x].last(), kids_out[x].first())
            && pos[i] > pos[o]
        {
            return Err("an order of blocks with a loop's blocks apart");
        }
    }
    // Where control runs on to from each block's terminator.
    let mut fall = vec![None; n];
    let mut work = vec![(0usize, None::<usize>)];
    while let Some((x, outer)) = work.pop() {
        let (i, o) = (&kids_in[x], &kids_out[x]);
        let after_loop = o.first().copied().or(outer);
        let at_end = i.first().copied().or(after_loop);
        fall[x] = at_end;
        for (k, &c) in i.iter().enumerate() {
            work.push((c, i.get(k + 1).copied().or(after_loop)));
        }
        for (k, &c) in o.iter().enumerate() {
            work.push((c, o.get(k + 1).copied().or(outer)));
        }
        for &c in &tree.children[x] {
            if !merge[c] {
                work.push((c, at_end));
            }
        }
    }
    let mut real = vec![false; n];
    for &v in &tree.order {
        if merge[v] {
            real[v] = tree.preds[v]
                .iter()
                .any(|&p| number[v] > number[p] && fall[p] != Some(v));
        }
    }
    Ok(Flow {
        pos,
        merge,
        header,
        kids_in,
        kids_out,
        fall,
        real,
    })
}

const XYZW: [&str; 4] = ["x", "y", "z", "w"];

/// The scalar type of a signature element's components.
pub(super) fn comp_type(e: &SigElement) -> &'static str {
    match e.comp {
        4 => "int",
        1 | 5 => "uint",
        _ => "float",
    }
}

fn vec_type(scalar: &str, cols: u8) -> String {
    match cols {
        0 | 1 => scalar.to_owned(),
        n => format!("{scalar}{}", n.min(4)),
    }
}

/// The name stages are linked by: the semantic in lower case with its index.
pub(super) fn user_name(e: &SigElement) -> String {
    format!("{}{}", e.name.to_ascii_lowercase(), e.index)
}

/// The field of a signature element in a stage structure; a one-column element has no
/// component.
fn field(prefix: &str, id: usize, e: &SigElement, col: usize) -> String {
    if e.cols <= 1 {
        format!("{prefix}{id}")
    } else {
        format!("{prefix}{id}.{}", XYZW[col.min(3)])
    }
}

/// A fragment input's interpolation (DXIL's mode) as MSL attributes after its name.
fn interpolation(e: &SigElement) -> &'static str {
    if e.comp != 9 {
        return ", flat";
    }
    match e.interp {
        1 => ", flat",
        3 => ", centroid_perspective",
        4 => ", center_no_perspective",
        5 => ", centroid_no_perspective",
        6 => ", sample_perspective",
        7 => ", sample_no_perspective",
        _ => "",
    }
}

impl<'a> Em<'a> {
    fn tdef(&self, t: Ty) -> &TypeDef {
        &self.m.types[t.0 as usize]
    }

    fn tname(&self, t: Ty) -> R<&'static str> {
        Ok(match self.tdef(t) {
            TypeDef::Float => "float",
            TypeDef::Int(1) => "bool",
            TypeDef::Int(8) => "uchar",
            TypeDef::Int(16) => "ushort",
            TypeDef::Int(32) => "uint",
            TypeDef::Int(64) => "ulong",
            TypeDef::Struct(..) => "_U4",
            TypeDef::Double => return Err("64-bit floats, which Metal does not have"),
            _ => return Err("a value of a type the MSL emitter does not print"),
        })
    }

    fn bits(&self, t: Ty) -> u32 {
        match self.tdef(t) {
            TypeDef::Int(n) => *n,
            _ => 32,
        }
    }

    fn is_float(&self, v: V) -> bool {
        matches!(self.tdef(self.m.type_of(v)), TypeDef::Float)
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.m.consts[c as usize].1, Const::Undef))
    }

    fn constant(&self, c: u32) -> String {
        let (ty, c) = &self.m.consts[c as usize];
        match (c, self.tdef(*ty)) {
            (Const::Int(x), TypeDef::Int(1)) => if *x != 0 { "true" } else { "false" }.to_owned(),
            (Const::Int(x), TypeDef::Int(8)) => format!("uchar({})", *x as u8),
            (Const::Int(x), TypeDef::Int(16)) => format!("ushort({})", *x as u16),
            (Const::Int(x), TypeDef::Int(64)) => format!("{}ul", *x as u64),
            (Const::Int(x), _) => format!("{}u", *x as u32),
            (Const::Float(bits), _) => {
                let f = f32::from_bits(*bits);
                if f.is_finite() {
                    format!("{f:?}f")
                } else {
                    format!("as_type<float>({bits:#x}u)")
                }
            }
            (_, TypeDef::Float) => "0.0f".to_owned(),
            (_, TypeDef::Int(1)) => "false".to_owned(),
            (_, TypeDef::Int(64)) => "0ul".to_owned(),
            (_, TypeDef::Struct(..)) => "_U4{0u, 0u, 0u, 0u}".to_owned(),
            _ => "0u".to_owned(),
        }
    }

    fn val(&self, v: V) -> String {
        match v {
            V::Inst(i) => format!("v{i}"),
            V::Const(c) => self.constant(c),
            V::Global(_) | V::Func(_) => "0u".to_owned(),
        }
    }

    /// `v` as a signed integer of its own width.
    fn signed(&self, v: V) -> String {
        let s = match self.bits(self.m.type_of(v)) {
            8 => "char",
            16 => "short",
            64 => "long",
            _ => "int",
        };
        format!("{s}({})", self.val(v))
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.tmp += 1;
        format!("_{prefix}{}", self.tmp)
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.indent {
            self.body.push_str("    ");
        }
        self.body.push_str(text);
        self.body.push('\n');
    }

    /// Gives instruction `i` its value.
    fn set(&mut self, i: usize, expr: &str) -> R<()> {
        if self.hoisted[i] {
            self.line(&format!("v{i} = {expr};"));
        } else {
            let t = self.tname(self.m.insts[i].ty)?;
            self.line(&format!("{t} v{i} = {expr};"));
        }
        Ok(())
    }

    /// A handle value's source and annotation.
    fn handle(&mut self, v: V) -> R<Handle> {
        let V::Inst(i) = v else {
            return Err("a resource handle that is not made by the program");
        };
        if let Some(h) = self.handles.get(&i) {
            return Ok(*h);
        }
        let Op::Call(f, args) = &self.m.insts[i as usize].op else {
            return Err(
                "a resource handle chosen at run time, which the MSL emitter does not print",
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
            "dx.op.createHandleFromHeap" => {
                let sampler = self.m.int_value(args[2]).unwrap_or(0) != 0;
                Handle {
                    source: Source::Heap {
                        index: args[1],
                        sampler,
                    },
                    props0: 0,
                    props1: 0,
                }
            }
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
                    _ => return Err("a resource binding the MSL emitter does not know"),
                };
                Handle {
                    source,
                    props0: 0,
                    props1: 0,
                }
            }
            _ => {
                return Err(
                    "a resource handle chosen at run time, which the MSL emitter does not print",
                );
            }
        };
        self.handles.insert(i, h);
        Ok(h)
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

    /// Whether a root view is bound as a one-entry table.
    fn as_table(&self, uav: bool, slot: u8) -> bool {
        let ours = if uav {
            slot == SLOT_FAULTS
        } else {
            slot == SLOT_STRIDES || slot == SLOT_MEMORY
        };
        self.cfg.root_views_tables && !ours
    }

    /// The argument buffer's layout: as `HostRootSignature::for_shader` orders the root
    /// parameters and as the converter lays them out (one after another, 8 bytes a view).
    fn layout(&mut self) {
        let s = self.s;
        let mut offset = 0u32;
        let dwords = s.user_data.next_multiple_of(4);
        if dwords > 0 {
            self.top.push(Top {
                decl: format!("uint ud[{dwords}];"),
                kind: 1,
                space: USER_DATA_SPACE,
                slot: 0,
                offset,
                size: dwords * 4,
                type_name: "Constant",
            });
            offset += dwords * 4;
        }
        for (kind, slots) in [(2u32, &s.root_cbvs), (3, &s.root_srvs), (4, &s.root_uavs)] {
            for &(slot, _) in slots {
                let table = kind != 2 && self.as_table(kind == 4, slot);
                let (decl, type_name) = match (kind, table) {
                    (2, _) => (format!("device uchar *cb{slot};"), "CBV"),
                    (3, false) => (format!("device uchar *sv{slot};"), "SRV"),
                    (3, true) => (format!("constant _Buf *st{slot};"), "Table"),
                    (_, false) => (format!("device uchar *uv{slot};"), "UAV"),
                    (_, true) => (format!("constant _Buf *ut{slot};"), "Table"),
                };
                self.top.push(Top {
                    decl,
                    kind: if table { 0 } else { kind },
                    space: ROOT_CBV_SPACE,
                    slot: u32::from(slot),
                    offset,
                    size: 8,
                    type_name,
                });
                offset += 8;
            }
        }
        if s.samplers > 0 {
            self.top.push(Top {
                decl: "constant _Smp *ss;".to_owned(),
                kind: 0,
                space: u32::MAX,
                slot: u32::MAX,
                offset,
                size: 8,
                type_name: "Table",
            });
        }
    }

    /// What a value read at an instruction really reads: an address or a handle is printed
    /// where it is used, from the values it was made of.
    fn reads(&self, v: V, f: &mut impl FnMut(u32)) {
        let V::Inst(i) = v else { return };
        match &self.m.insts[i as usize].op {
            Op::Gep(_, p, idx) => {
                self.reads(*p, f);
                for &x in idx {
                    self.reads(x, f);
                }
            }
            Op::Call(func, args)
                if matches!(
                    self.m.funcs[*func as usize].name.as_str(),
                    "dx.op.annotateHandle"
                        | "dx.op.createHandleFromHeap"
                        | "dx.op.createHandleFromBinding"
                ) =>
            {
                for &x in &args[1..] {
                    self.reads(x, f);
                }
            }
            _ => f(i),
        }
    }

    /// Which values are read outside their blocks, and which inputs the entry point takes.
    fn scan(&mut self) -> R<()> {
        let m = self.m;
        let mut home = vec![usize::MAX; m.insts.len()];
        for (b, block) in m.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                home[i as usize] = b;
            }
        }
        let mut hoisted = vec![false; m.insts.len()];
        for (b, block) in m.blocks.iter().enumerate() {
            if self.flow.pos[b] == usize::MAX {
                continue;
            }
            for &i in &block.phis {
                if !self.live[i as usize] {
                    continue;
                }
                hoisted[i as usize] = true;
                if let Op::Phi(incoming) = &m.insts[i as usize].op {
                    for &(v, from) in incoming {
                        self.reads(v, &mut |j| hoisted[j as usize] |= home[j as usize] != from);
                    }
                }
            }
            for &i in &block.body {
                if !self.live[i as usize] {
                    continue;
                }
                for_each_operand(&m.insts[i as usize].op, |v| {
                    self.reads(v, &mut |j| hoisted[j as usize] |= home[j as usize] != b)
                });
            }
            if let Some(Term::CondBr(c, _, _)) = block.term {
                self.reads(c, &mut |j| hoisted[j as usize] |= home[j as usize] != b);
            }
        }
        self.hoisted = hoisted;
        let mut uses = Uses::default();
        for (i, inst) in m.insts.iter().enumerate() {
            if !self.live[i] || home[i] == usize::MAX || self.flow.pos[home[i]] == usize::MAX {
                continue;
            }
            match &inst.op {
                Op::AtomicRmw(..) | Op::CmpXchg(..) => uses.lds_atomic = true,
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    match name.split('.').next().unwrap_or(name) {
                        "threadIdInGroup" => uses.lid = true,
                        "groupId" => uses.gid = true,
                        "threadId" => (uses.lid, uses.gid) = (true, true),
                        "flattenedThreadIdInGroup" => uses.flat = true,
                        "waveGetLaneIndex" => uses.lane = true,
                        "primitiveID" => uses.prim = true,
                        "loadInput" => {
                            let id =
                                m.int_value(args[1]).ok_or("an input chosen at run time")? as usize;
                            match self
                                .s
                                .inputs
                                .get(id)
                                .ok_or("an input the signature does not have")?
                                .kind
                            {
                                1 => uses.vid = true,
                                2 => uses.iid = true,
                                10 => uses.prim = true,
                                13 => uses.front = true,
                                14 => uses.coverage = true,
                                15 => uses.sample = true,
                                28 => uses.bary = true,
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        self.uses = uses;
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Control flow

    fn run(&mut self) -> R<()> {
        let mut acts = vec![Act::Tree(0)];
        while let Some(act) = acts.pop() {
            match act {
                Act::Tree(x) => {
                    let header = self.flow.header[x];
                    let mut seq = Vec::new();
                    for &o in self.flow.kids_out[x].iter().rev() {
                        seq.push(Act::Open(Brk::Block(o)));
                    }
                    if header {
                        seq.push(Act::Open(Brk::Loop(x)));
                    }
                    for &i in self.flow.kids_in[x].iter().rev() {
                        seq.push(Act::Open(Brk::Block(i)));
                    }
                    seq.push(Act::Code(x));
                    for &i in &self.flow.kids_in[x] {
                        seq.push(Act::Close(Brk::Block(i)));
                        seq.push(Act::Tree(i));
                    }
                    if header {
                        seq.push(Act::Close(Brk::Loop(x)));
                    }
                    for &o in &self.flow.kids_out[x] {
                        seq.push(Act::Close(Brk::Block(o)));
                        seq.push(Act::Tree(o));
                    }
                    acts.extend(seq.into_iter().rev());
                }
                Act::Open(kind) => {
                    match kind {
                        Brk::Block(y) if !self.flow.real[y] => continue,
                        Brk::Block(_) => self.line("do {"),
                        Brk::Loop(_) => self.line("while (true) {"),
                    }
                    self.indent += 1;
                    self.ctx.push(Ctx {
                        kind,
                        crossing: BTreeSet::new(),
                        targeted: false,
                    });
                }
                Act::Close(kind) => {
                    match kind {
                        Brk::Block(y) if !self.flow.real[y] => continue,
                        Brk::Block(_) => {
                            self.indent -= 1;
                            self.line("} while (false);");
                        }
                        Brk::Loop(_) => {
                            self.line("break;");
                            self.indent -= 1;
                            self.line("}");
                        }
                    }
                    let closed = self
                        .ctx
                        .pop()
                        .ok_or("a construct closed that was not open")?;
                    debug_assert!(closed.kind == kind);
                    let mut leave = Vec::new();
                    for id in closed.crossing {
                        match self.ctx.last() {
                            Some(outer)
                                if matches!(outer.kind, Brk::Loop(_)) && outer.kind.id() == id =>
                            {
                                self.line(&format!(
                                    "if (_jmp == {id}u) {{ _jmp = 0u; continue; }}"
                                ));
                            }
                            Some(_) => leave.push(format!("_jmp == {id}u")),
                            None => return Err("a jump out of the function's outermost construct"),
                        }
                    }
                    if !leave.is_empty() {
                        self.line(&format!("if ({}) break;", leave.join(" || ")));
                    }
                    if closed.targeted {
                        self.line("_jmp = 0u;");
                    }
                }
                Act::Text(text, before, after) => {
                    self.indent = (self.indent as i32 + before) as usize;
                    self.line(&text);
                    self.indent = (self.indent as i32 + after) as usize;
                }
                Act::Code(x) => {
                    let count = self.m.blocks[x].body.len();
                    for k in 0..count {
                        let i = self.m.blocks[x].body[k] as usize;
                        if self.live[i] {
                            self.inst(i)?;
                        }
                    }
                    self.mesh_flush();
                    match self.m.blocks[x].term.ok_or("a block without an end")? {
                        Term::Ret => {
                            let ret = self.ret();
                            self.line(ret);
                        }
                        Term::Br(t) => acts.push(Act::Edge(x, t)),
                        Term::CondBr(_, t, f) if t == f => acts.push(Act::Edge(x, t)),
                        Term::CondBr(c, t, f) => {
                            let c = self.val(c);
                            acts.push(Act::Text("}".to_owned(), -1, 0));
                            acts.push(Act::Edge(x, f));
                            acts.push(Act::Text("} else {".to_owned(), -1, 1));
                            acts.push(Act::Edge(x, t));
                            acts.push(Act::Text(format!("if ({c}) {{"), 0, 1));
                        }
                    }
                }
                Act::Edge(from, to) => {
                    self.phis(from, to)?;
                    if self.flow.pos[to] <= self.flow.pos[from] {
                        self.jump(Brk::Loop(to))?;
                    } else if self.flow.merge[to] {
                        if self.flow.fall[from] != Some(to) {
                            self.jump(Brk::Block(to))?;
                        }
                    } else {
                        acts.push(Act::Tree(to));
                    }
                }
            }
        }
        if !self.ctx.is_empty() {
            return Err("a construct left open");
        }
        Ok(())
    }

    fn ret(&self) -> &'static str {
        match self.stage {
            Stage::Compute | Stage::Mesh => "return;",
            Stage::Vertex => "return _out;",
            Stage::Fragment => {
                if self.fragment_outputs() {
                    "return _out;"
                } else {
                    "return;"
                }
            }
        }
    }

    /// Leaves for `target`'s place: the end of a block's `do`, or the top of a loop.
    fn jump(&mut self, target: Brk) -> R<()> {
        let Some(at) = self.ctx.iter().rposition(|c| c.kind == target) else {
            return Err("a jump to a construct that is not open");
        };
        let top = self.ctx.len() - 1;
        if at == top {
            self.line(if matches!(target, Brk::Loop(_)) {
                "continue;"
            } else {
                "break;"
            });
            return Ok(());
        }
        let id = target.id();
        for c in &mut self.ctx[at + 1..] {
            c.crossing.insert(id);
        }
        if matches!(target, Brk::Block(_)) {
            self.ctx[at].targeted = true;
        }
        self.jumps = true;
        self.line(&format!("_jmp = {id}u; break;"));
        Ok(())
    }

    /// The phis of `to` take their values along the edge from `from`, all at once.
    fn phis(&mut self, from: usize, to: usize) -> R<()> {
        let mut copies = Vec::new();
        for &p in &self.m.blocks[to].phis {
            if !self.live[p as usize] {
                continue;
            }
            let Op::Phi(incoming) = &self.m.insts[p as usize].op else {
                continue;
            };
            // (two edges from one block bring the same value)
            if let Some(&(v, _)) = incoming.iter().find(|x| x.1 == from)
                && v != V::Inst(p)
                && !self.is_undef(v)
            {
                copies.push((p, v));
            }
        }
        // A phi that another copy of this edge reads keeps its old value until all are read.
        let targets: BTreeSet<u32> = copies.iter().map(|c| c.0).collect();
        let staged = copies
            .iter()
            .any(|&(p, v)| matches!(v, V::Inst(i) if i != p && targets.contains(&i)));
        if staged {
            let mut names = Vec::new();
            for &(p, v) in &copies {
                let t = self.tname(self.m.insts[p as usize].ty)?;
                let name = self.fresh("p");
                let v = self.val(v);
                self.line(&format!("{t} {name} = {v};"));
                names.push(name);
            }
            for (&(p, _), name) in copies.iter().zip(names) {
                self.line(&format!("v{p} = {name};"));
            }
        } else {
            for &(p, v) in &copies {
                let v = self.val(v);
                self.line(&format!("v{p} = {v};"));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Instructions

    fn inst(&mut self, i: usize) -> R<()> {
        let m = self.m;
        let inst = &m.insts[i];
        match &inst.op {
            Op::Phi(_) | Op::Gep(..) => Ok(()),
            Op::Bin(op, a, b) => {
                let (x, y) = (self.val(*a), self.val(*b));
                let expr = match self.tdef(inst.ty) {
                    TypeDef::Float => {
                        let o = match op {
                            Bin::Add => "+",
                            Bin::Sub => "-",
                            Bin::Mul => "*",
                            Bin::SDiv => "/",
                            _ => return Err("a float operation the MSL emitter does not know"),
                        };
                        format!("({x} {o} {y})")
                    }
                    TypeDef::Int(1) => match op {
                        Bin::And | Bin::Mul => format!("({x} && {y})"),
                        Bin::Or => format!("({x} || {y})"),
                        Bin::Xor | Bin::Add | Bin::Sub => format!("({x} != {y})"),
                        _ => return Err("an operation on booleans the MSL emitter does not know"),
                    },
                    TypeDef::Int(bits) => {
                        let bits = *bits;
                        let t = self.tname(inst.ty)?;
                        let constant = m.int_value(*b).is_some_and(|k| k != 0);
                        let wide = match op {
                            Bin::Add => format!("({x} + {y})"),
                            Bin::Sub => format!("({x} - {y})"),
                            Bin::Mul => format!("({x} * {y})"),
                            Bin::And => format!("({x} & {y})"),
                            Bin::Or => format!("({x} | {y})"),
                            Bin::Xor => format!("({x} ^ {y})"),
                            Bin::Shl => format!("({x} << {y})"),
                            Bin::LShr => format!("({x} >> {y})"),
                            Bin::AShr => format!("({} >> {y})", self.signed(*a)),
                            Bin::UDiv if constant => format!("({x} / {y})"),
                            Bin::URem if constant => format!("({x} % {y})"),
                            // (the console's division by zero gives all ones)
                            Bin::UDiv => format!("({y} == 0 ? {t}(~0) : {t}({x} / {y}))"),
                            Bin::URem => format!("({y} == 0 ? {t}(~0) : {t}({x} % {y}))"),
                            Bin::SDiv if constant && m.int_value(*b) != Some(-1) => {
                                format!("({} / {})", self.signed(*a), self.signed(*b))
                            }
                            Bin::SDiv => {
                                return Err(
                                    "a signed division by a number not known, which the MSL emitter does not print",
                                );
                            }
                        };
                        if bits == 32 || bits == 64 {
                            format!("{t}{wide}")
                        } else {
                            format!("{t}({wide})")
                        }
                    }
                    _ => return Err("an operation on a type the MSL emitter does not print"),
                };
                self.set(i, &expr)
            }
            Op::Cast(op, v) => {
                let to = self.tname(inst.ty)?;
                let x = self.val(*v);
                let from_bits = self.bits(m.type_of(*v));
                let to_bits = self.bits(inst.ty);
                let expr = match op {
                    Cast::Bitcast if self.tname(m.type_of(*v))? == to => x,
                    Cast::Bitcast => format!("as_type<{to}>({x})"),
                    Cast::Trunc if to_bits == 1 => format!("(({x} & 1) != 0)"),
                    Cast::Trunc | Cast::ZExt | Cast::UiToFp => format!("{to}({x})"),
                    Cast::SExt if from_bits == 1 => format!("({x} ? {to}(~0) : {to}(0))"),
                    Cast::SExt => {
                        let wide = if to_bits == 64 { "long" } else { "int" };
                        format!("{to}({wide}({}))", self.signed(*v))
                    }
                    Cast::SiToFp => format!("{to}({})", self.signed(*v)),
                    Cast::FpToUi => format!("{to}({x})"),
                    Cast::FpToSi if to_bits == 64 => format!("ulong(long({x}))"),
                    Cast::FpToSi => format!("{to}(int({x}))"),
                };
                self.set(i, &expr)
            }
            Op::Cmp(p, a, b) => {
                let (x, y) = (self.val(*a), self.val(*b));
                let (sx, sy) = (self.signed(*a), self.signed(*b));
                let expr = match *p {
                    pred::FALSE => "false".to_owned(),
                    pred::TRUE => "true".to_owned(),
                    pred::OEQ | pred::EQ => format!("({x} == {y})"),
                    pred::OGT | pred::IUGT => format!("({x} > {y})"),
                    pred::OGE | pred::IUGE => format!("({x} >= {y})"),
                    pred::OLT | pred::IULT => format!("({x} < {y})"),
                    pred::OLE | pred::IULE => format!("({x} <= {y})"),
                    pred::UNE | pred::NE => format!("({x} != {y})"),
                    pred::ONE => format!("({x} < {y} || {x} > {y})"),
                    pred::ORD => format!("({x} == {x} && {y} == {y})"),
                    pred::UNO => format!("({x} != {x} || {y} != {y})"),
                    pred::UEQ => format!("(!({x} < {y} || {x} > {y}))"),
                    pred::UGT => format!("(!({x} <= {y}))"),
                    pred::UGE => format!("(!({x} < {y}))"),
                    pred::ULT => format!("(!({x} >= {y}))"),
                    pred::ULE => format!("(!({x} > {y}))"),
                    pred::SGT => format!("({sx} > {sy})"),
                    pred::SGE => format!("({sx} >= {sy})"),
                    pred::SLT => format!("({sx} < {sy})"),
                    pred::SLE => format!("({sx} <= {sy})"),
                    _ => return Err("a comparison the MSL emitter does not know"),
                };
                self.set(i, &expr)
            }
            Op::Select(c, t, f) => {
                let expr = format!("({} ? {} : {})", self.val(*c), self.val(*t), self.val(*f));
                self.set(i, &expr)
            }
            Op::Extract(agg, k) => {
                let a = self.val(*agg);
                let TypeDef::Struct(name, _) = self.tdef(m.type_of(*agg)) else {
                    return Err("a member of something that is not a structure");
                };
                let result = name.as_deref().is_some_and(|n| n.contains("ResRet"));
                let expr = match (result, *k, self.tdef(inst.ty)) {
                    // (a resource result's status word)
                    (true, 4, _) => "0u".to_owned(),
                    (_, k, _) if k > 3 => return Err("a member past the fourth"),
                    (_, k, TypeDef::Float) => format!("as_type<float>({a}.{})", XYZW[k as usize]),
                    (_, k, TypeDef::Int(1)) => format!("({a}.{} != 0u)", XYZW[k as usize]),
                    (_, k, TypeDef::Int(32)) => format!("{a}.{}", XYZW[k as usize]),
                    _ => return Err("a member of a type the MSL emitter does not print"),
                };
                self.set(i, &expr)
            }
            Op::Load(p) => {
                let (place, shared) = self.place(*p)?;
                let expr = if shared && self.uses.lds_atomic {
                    format!("atomic_load_explicit(&{place}, memory_order_relaxed)")
                } else {
                    place
                };
                self.set(i, &expr)
            }
            Op::Store(p, v) => {
                let (place, shared) = self.place(*p)?;
                if !shared {
                    return Err("a store to a constant table");
                }
                let v = self.val(*v);
                if self.uses.lds_atomic {
                    self.line(&format!(
                        "atomic_store_explicit(&{place}, {v}, memory_order_relaxed);"
                    ));
                } else {
                    self.line(&format!("{place} = {v};"));
                }
                Ok(())
            }
            Op::AtomicRmw(op, p, v) => {
                let (place, shared) = self.place(*p)?;
                if !shared {
                    return Err("an atomic on a constant table");
                }
                let v = self.val(*v);
                let (name, signed) = match op {
                    Rmw::Xchg => ("atomic_exchange_explicit", false),
                    Rmw::Add => ("atomic_fetch_add_explicit", false),
                    Rmw::Sub => ("atomic_fetch_sub_explicit", false),
                    Rmw::And => ("atomic_fetch_and_explicit", false),
                    Rmw::Or => ("atomic_fetch_or_explicit", false),
                    Rmw::Xor => ("atomic_fetch_xor_explicit", false),
                    Rmw::Max => ("atomic_fetch_max_explicit", true),
                    Rmw::Min => ("atomic_fetch_min_explicit", true),
                    Rmw::UMax => ("atomic_fetch_max_explicit", false),
                    Rmw::UMin => ("atomic_fetch_min_explicit", false),
                };
                let expr = if signed {
                    format!(
                        "uint({name}(reinterpret_cast<threadgroup atomic_int *>(&{place}), int({v}), memory_order_relaxed))"
                    )
                } else {
                    format!("{name}(&{place}, {v}, memory_order_relaxed)")
                };
                self.set(i, &expr)
            }
            Op::CmpXchg(p, expected, new) => {
                let (place, shared) = self.place(*p)?;
                if !shared {
                    return Err("an atomic on a constant table");
                }
                let (expected, new) = (self.val(*expected), self.val(*new));
                let (old, ok) = (self.fresh("x"), self.fresh("x"));
                self.line(&format!("uint {old} = {expected};"));
                // (strong: the weak form may fail with the expected value there)
                self.line(&format!("bool {ok} = atomic_compare_exchange_weak_explicit(&{place}, &{old}, {new}, memory_order_relaxed, memory_order_relaxed);"));
                self.line(&format!("while (!{ok} && {old} == {expected}) {ok} = atomic_compare_exchange_weak_explicit(&{place}, &{old}, {new}, memory_order_relaxed, memory_order_relaxed);"));
                self.set(i, &format!("_U4{{{old}, uint({ok}), 0u, 0u}}"))
            }
            Op::Call(f, args) => self.call(i, *f, args),
        }
    }

    /// The memory an address names: an element of a constant table or of the group's
    /// shared memory (`true`).
    fn place(&self, p: V) -> R<(String, bool)> {
        let (g, index) = match p {
            V::Global(g) => (g, "0u".to_owned()),
            V::Inst(i) => match &self.m.insts[i as usize].op {
                Op::Gep(_, V::Global(g), idx) => (
                    *g,
                    self.val(*idx.last().ok_or("an address without an index")?),
                ),
                _ => return Err("an address that is not an element of a table"),
            },
            _ => return Err("an address that is not an element of a table"),
        };
        let shared = self.m.globals[g as usize].init.is_none();
        Ok((
            format!("{}{g}[{index}]", if shared { "_l" } else { "_g" }),
            shared,
        ))
    }

    /// A buffer a handle names: its address and, where the binding has one, its length.
    fn buffer(&mut self, h: &Handle) -> R<(String, Option<String>)> {
        Ok(match h.source {
            Source::RootCbv(slot) => (format!("_ab.cb{slot}"), None),
            Source::RootSrv(slot) if self.as_table(false, slot) => (
                format!("_ab.st{slot}->p"),
                Some(format!("_ab.st{slot}->meta")),
            ),
            Source::RootSrv(slot) => (format!("_ab.sv{slot}"), None),
            Source::RootUav(slot) if self.as_table(true, slot) => (
                format!("_ab.ut{slot}->p"),
                Some(format!("_ab.ut{slot}->meta")),
            ),
            Source::RootUav(slot) => (format!("_ab.uv{slot}"), None),
            Source::Heap {
                index,
                sampler: false,
            } => {
                let b = self.fresh("b");
                let index = self.val(index);
                self.line(&format!("constant _Buf *{b} = _BUF({index});"));
                (format!("{b}->p"), Some(format!("{b}->meta")))
            }
            _ => return Err("a buffer access through something that is not a buffer"),
        })
    }

    /// One dword at byte `offset` + 4 `k` of a buffer.
    fn load(&self, buffer: &(String, Option<String>), offset: &str, k: u32) -> String {
        let at = if k == 0 {
            offset.to_owned()
        } else {
            format!("{offset} + {}u", 4 * k)
        };
        match (&buffer.1, self.cfg.bounds_check) {
            (Some(len), true) => format!("_ldc({}, {len}, {at})", buffer.0),
            _ => format!("_ld({}, {at})", buffer.0),
        }
    }

    /// The byte offset of an access by (index, offset) through `h`.
    fn offset(&self, h: &Handle, a: V, b: V) -> String {
        if h.kind() == 12 && h.props1 != 0 {
            let within = if self.is_undef(b) {
                "0u".to_owned()
            } else {
                self.val(b)
            };
            format!("({} * {}u + {within})", self.val(a), h.props1)
        } else {
            self.val(a)
        }
    }

    /// A texture a handle names, as an expression of the type the access needs.
    fn texture(&mut self, h: &Handle, depth: bool) -> R<String> {
        let Source::Heap {
            index,
            sampler: false,
        } = h.source
        else {
            return Err("a texture that is not in the view heap");
        };
        let kind = h.kind();
        let elem = h.elem();
        let (name, base) = match (kind, depth) {
            (1, false) => ("1", "texture1d"),
            (2, false) => ("2", "texture2d"),
            (3, false) => ("2m", "texture2d_ms"),
            (4, false) => ("3", "texture3d"),
            (5, false) => ("c", "texturecube"),
            (6, false) => ("1a", "texture1d_array"),
            (7, false) => ("2a", "texture2d_array"),
            (8, false) => ("2ma", "texture2d_ms_array"),
            (9, false) => ("ca", "texturecube_array"),
            (10, false) => ("b", "texture_buffer"),
            (2, true) => ("d2", "depth2d"),
            (5, true) => ("dc", "depthcube"),
            (7, true) => ("d2a", "depth2d_array"),
            (9, true) => ("dca", "depthcube_array"),
            _ => return Err("a texture of a shape the MSL emitter does not know"),
        };
        // (as the converter declares them: a view the program may write is read-write)
        let access = match (h.uav(), kind) {
            (true, _) => "read_write",
            (false, 3 | 8 | 10) => "read",
            (false, _) => "sample",
        };
        let alias = format!(
            "_T{name}{}{}",
            if elem == "ulong" { "l" } else { &elem[..1] },
            if access == "read_write" {
                "w"
            } else {
                &access[..1]
            }
        );
        let elem = if depth { "float" } else { elem };
        self.aliases
            .entry(alias.clone())
            .or_insert_with(|| format!("{base}<{elem}, access::{access}>"));
        Ok(format!("_TEX({alias}, {})", self.val(index)))
    }

    fn sampler(&self, h: &Handle) -> R<String> {
        Ok(match h.source {
            Source::StaticSampler(n) => format!("_ab.ss[{n}].s"),
            Source::Heap {
                index,
                sampler: true,
            } => format!("_SMP({})", self.val(index)),
            _ => return Err("a sampler that is neither immediate nor in the sampler heap"),
        })
    }

    /// Four values as a texel of `elem`s.
    fn texel(&self, elem: &str, vs: &[V]) -> String {
        let parts: Vec<String> = vs
            .iter()
            .map(|&v| {
                let x = if self.is_undef(v) {
                    if self.is_float(v) {
                        "0.0f".to_owned()
                    } else {
                        "0u".to_owned()
                    }
                } else {
                    self.val(v)
                };
                match (self.is_float(v), elem) {
                    (true, "float") | (false, "uint") => x,
                    (true, _) => format!("as_type<{elem}>({x})"),
                    (false, "int") => format!("int({x})"),
                    (false, _) => format!("as_type<float>({x})"),
                }
            })
            .collect();
        format!("{elem}4({})", parts.join(", "))
    }

    /// The bits of a texel read as `elem`s.
    fn bits4(elem: &str, expr: &str) -> String {
        match elem {
            "float" => format!("_f4({expr})"),
            "int" => format!("_u4(uint4({expr}))"),
            _ => format!("_u4({expr})"),
        }
    }

    /// Texel offsets as an argument, if any is not zero.
    fn offsets(&self, vs: &[V]) -> Option<String> {
        if vs
            .iter()
            .all(|&v| self.is_undef(v) || self.m.int_value(v) == Some(0))
        {
            return None;
        }
        let parts: Vec<String> = vs
            .iter()
            .map(|&v| match self.m.int_value(v) {
                Some(k) => format!("{}", k as i32),
                None if self.is_undef(v) => "0".to_owned(),
                None => format!("int({})", self.val(v)),
            })
            .collect();
        Some(format!("int{}({})", vs.len(), parts.join(", ")))
    }

    /// A value given: not undefined, and not the constant 0.
    fn given(&self, v: V) -> bool {
        !self.is_undef(v)
            && !matches!(v, V::Const(c) if matches!(self.m.consts[c as usize].1, Const::Float(0)))
    }

    fn sample(&mut self, i: usize, base: &str, args: &[V]) -> R<()> {
        let (h, sm) = (self.handle(args[1])?, self.handle(args[2])?);
        let kind = h.kind();
        let compare = matches!(base, "sampleCmp" | "sampleCmpLevelZero");
        let t = self.texture(&h, compare)?;
        let s = self.sampler(&sm)?;
        let c: Vec<String> = args[3..7].iter().map(|&v| self.val(v)).collect();
        let coord = match kind {
            1 | 6 => c[0].clone(),
            2 | 7 => format!("float2({}, {})", c[0], c[1]),
            4 | 5 | 9 => format!("float3({}, {}, {})", c[0], c[1], c[2]),
            _ => return Err("a sample of a texture shape the MSL emitter does not know"),
        };
        // (the slice is the coordinate rounded, as the converter takes it)
        let array = match kind {
            6 => format!(", uint(rint({}))", c[1]),
            7 => format!(", uint(rint({}))", c[2]),
            9 => format!(", uint(rint({}))", c[3]),
            _ => String::new(),
        };
        if base == "calculateLOD" {
            let clamped = self.m.int_value(args[6]).unwrap_or(1) != 0;
            let f = if clamped {
                "calculate_clamped_lod"
            } else {
                "calculate_unclamped_lod"
            };
            return self.set(i, &format!("{t}.{f}({s}, {coord})"));
        }
        let offset_args = match kind {
            2 | 7 => 2,
            4 => 3,
            _ => 0,
        };
        let offset = if offset_args > 0 {
            self.offsets(&args[7..7 + offset_args])
        } else {
            None
        };
        let with_offset = offset
            .as_ref()
            .map(|o| format!(", {o}"))
            .unwrap_or_default();
        // (1D textures have one level)
        let levels = !matches!(kind, 1 | 6);
        let clamp = |e: &Self, at: usize| {
            if levels && e.given(args[at]) {
                format!(", min_lod_clamp({})", e.val(args[at]))
            } else {
                String::new()
            }
        };
        let call = match base {
            "sample" => format!(
                "{t}.sample({s}, {coord}{array}{}{with_offset})",
                clamp(self, 10)
            ),
            "sampleBias" => {
                let bias = if levels {
                    format!(", bias({})", self.val(args[10]))
                } else {
                    String::new()
                };
                format!(
                    "{t}.sample({s}, {coord}{array}{bias}{}{with_offset})",
                    clamp(self, 11)
                )
            }
            "sampleLevel" => {
                let level = if levels {
                    format!(", level({})", self.val(args[10]))
                } else {
                    String::new()
                };
                format!("{t}.sample({s}, {coord}{array}{level}{with_offset})")
            }
            "sampleGrad" => {
                let g: Vec<String> = args[10..16].iter().map(|&v| self.val(v)).collect();
                let gradient = match kind {
                    2 | 7 => format!(
                        "gradient2d(float2({}, {}), float2({}, {}))",
                        g[0], g[1], g[3], g[4]
                    ),
                    4 => format!(
                        "gradient3d(float3({}, {}, {}), float3({}, {}, {}))",
                        g[0], g[1], g[2], g[3], g[4], g[5]
                    ),
                    5 | 9 => format!(
                        "gradientcube(float3({}, {}, {}), float3({}, {}, {}))",
                        g[0], g[1], g[2], g[3], g[4], g[5]
                    ),
                    _ => {
                        return Err(
                            "a sample with gradients of a texture shape the MSL emitter does not know",
                        );
                    }
                };
                format!(
                    "{t}.sample({s}, {coord}{array}, {gradient}{}{with_offset})",
                    clamp(self, 16)
                )
            }
            "sampleCmp" | "sampleCmpLevelZero" => {
                let reference = self.val(args[10]);
                let level = if base == "sampleCmpLevelZero" {
                    ", level(0)"
                } else {
                    ""
                };
                format!(
                    "float4({t}.sample_compare({s}, {coord}{array}, {reference}{level}{with_offset}))"
                )
            }
            "textureGather" => {
                let component = XYZW[(self.m.int_value(args[9]).unwrap_or(0) as usize).min(3)];
                match kind {
                    2 | 7 => {
                        let offset = self
                            .offsets(&args[7..9])
                            .unwrap_or_else(|| "int2(0)".to_owned());
                        format!("{t}.gather({s}, {coord}{array}, {offset}, component::{component})")
                    }
                    5 | 9 => format!("{t}.gather({s}, {coord}{array}, component::{component})"),
                    _ => return Err("a gather of a texture shape the MSL emitter does not know"),
                }
            }
            _ => return Err("a sample of a kind the MSL emitter does not know"),
        };
        let elem = if compare { "float" } else { h.elem() };
        self.set(i, &Self::bits4(elem, &call))
    }

    fn call(&mut self, i: usize, f: u32, args: &[V]) -> R<()> {
        let m = self.m;
        let name = m.funcs[f as usize].name.as_str();
        let Some(op) = name.strip_prefix("dx.op.") else {
            return Err("a call of something that is not a dx.op");
        };
        let (base, overload) = op.split_once('.').unwrap_or((op, ""));
        let code = m.int_value(args[0]).unwrap_or(0);
        match base {
            "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" => Ok(()),
            "threadIdInGroup" | "groupId" | "threadId" => {
                let c = XYZW[(m
                    .int_value(args[1])
                    .ok_or("a thread id's component chosen at run time")?
                    as usize)
                    .min(2)];
                let expr = match base {
                    "threadIdInGroup" => format!("_lid.{c}"),
                    "groupId" => format!("_gid.{c}"),
                    _ => {
                        let size = self
                            .s
                            .threads
                            .ok_or("a thread id outside a compute program")?;
                        let k = XYZW.iter().position(|x| *x == c).unwrap_or(0);
                        format!("(_gid.{c} * {}u + _lid.{c})", size[k])
                    }
                };
                self.set(i, &expr)
            }
            "flattenedThreadIdInGroup" => self.set(i, "_flat"),
            "waveGetLaneIndex" => self.set(i, "_lane"),
            "isHelperLane" => self.set(i, "simd_is_helper_thread()"),
            "primitiveID" => self.set(i, "_prim"),
            "waveAnyTrue" => self.set(i, &format!("simd_any({})", self.val(args[1]))),
            "waveAllTrue" => self.set(i, &format!("simd_all({})", self.val(args[1]))),
            "waveActiveBallot" => self.set(
                i,
                &format!(
                    "_U4{{uint(ulong(simd_ballot({}))), 0u, 0u, 0u}}",
                    self.val(args[1])
                ),
            ),
            "waveReadLaneFirst" => {
                self.set(i, &format!("simd_broadcast_first({})", self.val(args[1])))
            }
            "waveReadLaneAt" => self.set(
                i,
                &format!(
                    "simd_shuffle({}, ushort({}))",
                    self.val(args[1]),
                    self.val(args[2])
                ),
            ),
            "waveActiveBit" => {
                let f = match m.int_value(args[2]) {
                    Some(0) => "simd_and",
                    Some(1) => "simd_or",
                    Some(2) => "simd_xor",
                    _ => return Err("a wave bit operation the MSL emitter does not know"),
                };
                self.set(i, &format!("{f}({})", self.val(args[1])))
            }
            "waveActiveOp" | "wavePrefixOp" => {
                let x = self.val(args[1]);
                let signed = m.int_value(args[3]) == Some(0) && overload != "f32";
                let f = match (base, m.int_value(args[2])) {
                    ("waveActiveOp", Some(0)) => "simd_sum",
                    ("waveActiveOp", Some(1)) => "simd_product",
                    ("waveActiveOp", Some(2)) => "simd_min",
                    ("waveActiveOp", Some(3)) => "simd_max",
                    ("wavePrefixOp", Some(0)) => "simd_prefix_exclusive_sum",
                    ("wavePrefixOp", Some(1)) => "simd_prefix_exclusive_product",
                    _ => return Err("a wave operation the MSL emitter does not know"),
                };
                let ordered = matches!(f, "simd_min" | "simd_max");
                let expr = if signed && ordered {
                    format!("uint({f}(int({x})))")
                } else {
                    format!("{f}({x})")
                };
                self.set(i, &expr)
            }
            "quadReadLaneAt" => self.set(
                i,
                &format!(
                    "quad_shuffle({}, ushort({}))",
                    self.val(args[1]),
                    self.val(args[2])
                ),
            ),
            "quadOp" => {
                let k = m
                    .int_value(args[2])
                    .ok_or("a quad operation chosen at run time")?
                    + 1;
                self.set(
                    i,
                    &format!("quad_shuffle_xor({}, ushort({k}))", self.val(args[1])),
                )
            }
            "barrier" => {
                // 1: the group's threads meet; 2, 4: buffer writes are seen; 8: shared
                // memory writes are seen. A fence alone has no MSL form and needs none:
                // a thread's own stores are read back as they are.
                let mode = m.int_value(args[1]).unwrap_or(1);
                if mode & 1 != 0 {
                    let flags = match (mode & 8 != 0, mode & 6 != 0) {
                        (true, true) => "mem_flags::mem_threadgroup | mem_flags::mem_device",
                        (false, true) => "mem_flags::mem_device",
                        (true, false) => "mem_flags::mem_threadgroup",
                        (false, false) => "mem_flags::mem_none",
                    };
                    self.line(&format!("threadgroup_barrier({flags});"));
                }
                Ok(())
            }
            "discard" => {
                let c = self.val(args[1]);
                self.line(&format!("if ({c}) discard_fragment();"));
                Ok(())
            }
            "unary" | "unaryBits" => {
                let x = self.val(args[1]);
                let expr = match code {
                    6 => format!("fabs({x})"),
                    // (not a number gives 0, as the console's and DXIL's)
                    7 => format!("fmin(fmax({x}, 0.0f), 1.0f)"),
                    12 => format!("cos({x})"),
                    13 => format!("sin({x})"),
                    14 => format!("tan({x})"),
                    15 => format!("acos({x})"),
                    16 => format!("asin({x})"),
                    17 => format!("atan({x})"),
                    21 => format!("exp2({x})"),
                    22 => format!("fract({x})"),
                    23 => format!("log2({x})"),
                    24 => format!("sqrt({x})"),
                    25 => format!("rsqrt({x})"),
                    26 => format!("rint({x})"),
                    27 => format!("floor({x})"),
                    28 => format!("ceil({x})"),
                    29 => format!("trunc({x})"),
                    30 => format!("reverse_bits({x})"),
                    31 => format!("popcount({x})"),
                    32 => format!("_fbl({x})"),
                    33 => format!("_fbh({x})"),
                    34 => format!("_fbs({x})"),
                    _ => return Err("a unary dx.op the MSL emitter does not know"),
                };
                self.set(i, &expr)
            }
            "binary" => {
                let (x, y) = (self.val(args[1]), self.val(args[2]));
                let t = self.tname(m.insts[i].ty)?;
                let (sx, sy) = (self.signed(args[1]), self.signed(args[2]));
                let expr = match code {
                    35 => format!("fmax({x}, {y})"),
                    36 => format!("fmin({x}, {y})"),
                    37 => format!("{t}(max({sx}, {sy}))"),
                    38 => format!("{t}(min({sx}, {sy}))"),
                    39 => format!("max({x}, {y})"),
                    40 => format!("min({x}, {y})"),
                    _ => return Err("a binary dx.op the MSL emitter does not know"),
                };
                self.set(i, &expr)
            }
            "tertiary" => {
                let (x, y, z) = (self.val(args[1]), self.val(args[2]), self.val(args[3]));
                let expr = match code {
                    46 | 47 => format!("fma({x}, {y}, {z})"),
                    48 | 49 => format!("({x} * {y} + {z})"),
                    _ => return Err("a ternary dx.op the MSL emitter does not know"),
                };
                self.set(i, &expr)
            }
            "legacyF16ToF32" => self.set(
                i,
                &format!("float(as_type<half>(ushort({})))", self.val(args[1])),
            ),
            "legacyF32ToF16" => self.set(
                i,
                &format!("uint(as_type<ushort>(half({})))", self.val(args[1])),
            ),
            "dot4AddPacked" => {
                let f = if code == 163 { "_dot4s" } else { "_dot4u" };
                self.set(
                    i,
                    &format!(
                        "{f}({}, {}, {})",
                        self.val(args[1]),
                        self.val(args[2]),
                        self.val(args[3])
                    ),
                )
            }
            "cbufferLoadLegacy" => {
                let h = self.handle(args[1])?;
                if h.source == Source::UserData {
                    let dwords = self.s.user_data.next_multiple_of(4);
                    let parts: Vec<String> = match m.int_value(args[2]) {
                        Some(row) => (0..4)
                            .map(|k| {
                                if (row as u32) * 4 + k < dwords {
                                    format!("_ab.ud[{}]", row as u32 * 4 + k)
                                } else {
                                    "0u".to_owned()
                                }
                            })
                            .collect(),
                        None => {
                            let row = self.val(args[2]);
                            (0..4)
                                .map(|k| {
                                    format!(
                                        "_ab.ud[min({row} * 4u + {k}u, {}u)]",
                                        dwords.saturating_sub(1)
                                    )
                                })
                                .collect()
                        }
                    };
                    return self.set(i, &format!("_U4{{{}}}", parts.join(", ")));
                }
                let buffer = self.buffer(&h)?;
                let row = self.val(args[2]);
                let at = format!("{row} * 16u");
                let parts: Vec<String> = (0..4).map(|k| self.load(&buffer, &at, k)).collect();
                self.set(i, &format!("_U4{{{}}}", parts.join(", ")))
            }
            "rawBufferLoad" => {
                let h = self.handle(args[1])?;
                let at = self.offset(&h, args[2], args[3]);
                let mask = m.int_value(args[4]).unwrap_or(15) as u32;
                let buffer = self.buffer(&h)?;
                let parts: Vec<String> = (0..4)
                    .map(|k| {
                        if mask >> k & 1 != 0 {
                            self.load(&buffer, &at, k)
                        } else {
                            "0u".to_owned()
                        }
                    })
                    .collect();
                self.set(i, &format!("_U4{{{}}}", parts.join(", ")))
            }
            "rawBufferStore" => {
                let h = self.handle(args[1])?;
                let at = self.offset(&h, args[2], args[3]);
                let mask = m.int_value(args[8]).unwrap_or(15) as u32;
                let buffer = self.buffer(&h)?;
                for k in 0..4u32 {
                    if mask >> k & 1 == 0 {
                        continue;
                    }
                    let v = args[4 + k as usize];
                    let x = if self.is_float(v) {
                        format!("as_type<uint>({})", self.val(v))
                    } else {
                        self.val(v)
                    };
                    let to = if k == 0 {
                        at.clone()
                    } else {
                        format!("{at} + {}u", 4 * k)
                    };
                    match (&buffer.1, self.cfg.bounds_check) {
                        (Some(len), true) => {
                            self.line(&format!("_stc({}, {len}, {to}, {x});", buffer.0))
                        }
                        _ => self.line(&format!("_st({}, {to}, {x});", buffer.0)),
                    }
                }
                Ok(())
            }
            "atomicBinOp" | "atomicCompareExchange" => {
                let h = self.handle(args[1])?;
                if overload == "i64" {
                    // Metal's one 64-bit atomic: the greater or the lesser of a texel of two
                    // 32-bit channels and a number, the old value not given back.
                    let f = match (base, m.int_value(args[2])) {
                        ("atomicBinOp", Some(7)) => "atomic_max",
                        ("atomicBinOp", Some(6)) => "atomic_min",
                        _ => {
                            return Err(
                                "a 64-bit atomic other than the unsigned maximum and minimum, which Metal does not have",
                            );
                        }
                    };
                    if matches!(h.kind(), 11 | 12) {
                        return Err("a 64-bit atomic on a buffer, which Metal does not have");
                    }
                    let mut h = h;
                    h.props0 |= 0x1000;
                    h.props1 = (h.props1 & !0xff) | 7;
                    let t = self.texture(&h, false)?;
                    let c: Vec<String> = args[3..6].iter().map(|&v| self.val(v)).collect();
                    let at = match h.kind() {
                        2 => format!("uint2({}, {})", c[0], c[1]),
                        7 => format!("uint2({}, {}), uint({})", c[0], c[1], c[2]),
                        _ => {
                            return Err(
                                "a 64-bit atomic on a texture shape the MSL emitter does not know",
                            );
                        }
                    };
                    let v = self.val(args[6]);
                    self.line(&format!("{t}.{f}({at}, ulong4({v}));"));
                    // (what the program gets back: nothing reads it where the title uses these)
                    return if matches!(self.tdef(m.insts[i].ty), TypeDef::Void) {
                        Ok(())
                    } else {
                        self.set(i, "0ul")
                    };
                }
                let exchange = base == "atomicCompareExchange";
                let coords = if exchange { 2 } else { 3 };
                if !matches!(h.kind(), 11 | 12) {
                    return self.texture_atomic(i, h, exchange, args);
                }
                let at = self.offset(&h, args[coords], args[coords + 1]);
                let buffer = self.buffer(&h)?;
                let place = format!("({} + ({at} & ~3u))", buffer.0);
                let expr = if exchange {
                    format!(
                        "_cas(reinterpret_cast<device atomic_uint *>{place}, {}, {})",
                        self.val(args[5]),
                        self.val(args[6])
                    )
                } else {
                    let v = self.val(args[6]);
                    let (f, signed) = match m.int_value(args[2]) {
                        Some(0) => ("atomic_fetch_add_explicit", false),
                        Some(1) => ("atomic_fetch_and_explicit", false),
                        Some(2) => ("atomic_fetch_or_explicit", false),
                        Some(3) => ("atomic_fetch_xor_explicit", false),
                        Some(4) => ("atomic_fetch_min_explicit", true),
                        Some(5) => ("atomic_fetch_max_explicit", true),
                        Some(6) => ("atomic_fetch_min_explicit", false),
                        Some(7) => ("atomic_fetch_max_explicit", false),
                        Some(8) => ("atomic_exchange_explicit", false),
                        _ => return Err("an atomic operation the MSL emitter does not know"),
                    };
                    if signed {
                        format!(
                            "uint({f}(reinterpret_cast<device atomic_int *>{place}, int({v}), memory_order_relaxed))"
                        )
                    } else {
                        format!(
                            "{f}(reinterpret_cast<device atomic_uint *>{place}, {v}, memory_order_relaxed)"
                        )
                    }
                };
                let expr = match (&buffer.1, self.cfg.bounds_check) {
                    (Some(len), true) => {
                        format!("((ulong({at}) + 4ul <= ({len} & 0xfffffffful)) ? {expr} : 0u)")
                    }
                    _ => expr,
                };
                if matches!(self.tdef(m.insts[i].ty), TypeDef::Void) {
                    self.line(&format!("{expr};"));
                    Ok(())
                } else {
                    self.set(i, &expr)
                }
            }
            "bufferLoad" => {
                let h = self.handle(args[1])?;
                let t = self.texture(&h, false)?;
                let index = self.val(args[2]);
                if h.uav() {
                    self.line(&format!("{t}.fence();"));
                }
                self.set(
                    i,
                    &Self::bits4(h.elem(), &format!("{t}.read(uint({index}))")),
                )
            }
            "bufferStore" => {
                // (a view the program stores to is writable, whatever its handle says)
                let mut h = self.handle(args[1])?;
                h.props0 |= 0x1000;
                let t = self.texture(&h, false)?;
                let index = self.val(args[2]);
                let texel = self.texel(h.elem(), &args[4..8]);
                self.line(&format!("{t}.write({texel}, uint({index}));"));
                Ok(())
            }
            "textureLoad" => {
                let h = self.handle(args[1])?;
                let t = self.texture(&h, false)?;
                let c: Vec<String> = args[3..6].iter().map(|&v| self.val(v)).collect();
                let level = if self.is_undef(args[2]) {
                    "0u".to_owned()
                } else {
                    self.val(args[2])
                };
                let read = match h.kind() {
                    1 => format!("read(uint({}))", c[0]),
                    2 => format!("read(uint2({}, {}), {level})", c[0], c[1]),
                    3 => format!("read(uint2({}, {}), {level})", c[0], c[1]),
                    4 => format!("read(uint3({}, {}, {}), {level})", c[0], c[1], c[2]),
                    6 => format!("read(uint({}), uint({}))", c[0], c[1]),
                    7 => format!("read(uint2({}, {}), uint({}), {level})", c[0], c[1], c[2]),
                    8 => format!("read(uint2({}, {}), uint({}), {level})", c[0], c[1], c[2]),
                    _ => {
                        return Err(
                            "a texel read of a texture shape the MSL emitter does not know",
                        );
                    }
                };
                if h.uav() {
                    self.line(&format!("{t}.fence();"));
                }
                self.set(i, &Self::bits4(h.elem(), &format!("{t}.{read}")))
            }
            "textureStore" => {
                let mut h = self.handle(args[1])?;
                h.props0 |= 0x1000;
                let t = self.texture(&h, false)?;
                let c: Vec<String> = args[2..5].iter().map(|&v| self.val(v)).collect();
                let texel = self.texel(h.elem(), &args[5..9]);
                let write = match h.kind() {
                    1 => format!("write({texel}, uint({}))", c[0]),
                    2 => format!("write({texel}, uint2({}, {}))", c[0], c[1]),
                    4 => format!("write({texel}, uint3({}, {}, {}))", c[0], c[1], c[2]),
                    6 => format!("write({texel}, uint({}), uint({}))", c[0], c[1]),
                    7 => format!("write({texel}, uint2({}, {}), uint({}))", c[0], c[1], c[2]),
                    _ => {
                        return Err(
                            "a texel store to a texture shape the MSL emitter does not know",
                        );
                    }
                };
                self.line(&format!("{t}.{write};"));
                Ok(())
            }
            "getDimensions" => {
                let h = self.handle(args[1])?;
                let kind = h.kind();
                if matches!(kind, 11 | 12 | 13) {
                    let buffer = self.buffer(&h)?;
                    let len = buffer.1.ok_or("the size of a root view, which has none")?;
                    let size = if kind == 12 && h.props1 != 0 {
                        format!("uint({len}) / {}u", h.props1)
                    } else {
                        format!("uint({len})")
                    };
                    return self.set(i, &format!("_U4{{{size}, 0u, 0u, 0u}}"));
                }
                let t = self.texture(&h, false)?;
                let level = if self.is_undef(args[2]) {
                    "0u".to_owned()
                } else {
                    self.val(args[2])
                };
                let x = self.fresh("t");
                let alias = t[5..].split(',').next().unwrap_or("").to_owned();
                let sizes = match kind {
                    1 => format!("{x}.get_width(), 0u, 0u, 1u"),
                    2 | 5 => format!(
                        "{x}.get_width({level}), {x}.get_height({level}), 0u, {x}.get_num_mip_levels()"
                    ),
                    3 => format!("{x}.get_width(), {x}.get_height(), 0u, {x}.get_num_samples()"),
                    4 => format!(
                        "{x}.get_width({level}), {x}.get_height({level}), {x}.get_depth({level}), {x}.get_num_mip_levels()"
                    ),
                    6 => format!("{x}.get_width(), {x}.get_array_size(), 0u, 1u"),
                    7 | 9 => format!(
                        "{x}.get_width({level}), {x}.get_height({level}), {x}.get_array_size(), {x}.get_num_mip_levels()"
                    ),
                    8 => format!(
                        "{x}.get_width(), {x}.get_height(), {x}.get_array_size(), {x}.get_num_samples()"
                    ),
                    10 => format!("{x}.get_width(), 0u, 0u, 0u"),
                    _ => return Err("the size of a texture shape the MSL emitter does not know"),
                };
                self.line(&format!("{alias} {x} = {t};"));
                // (no texture there: every size 0, as the converter has it)
                self.set(
                    i,
                    &format!("(is_null_texture({x}) ? _U4{{0u, 0u, 0u, 0u}} : _U4{{{sizes}}})"),
                )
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
                let c = XYZW[col.min(3)];
                // The expression and its type.
                let (expr, have) = match (self.stage, e.kind) {
                    (Stage::Vertex, 0) => (field("_in.a", id, e, col), comp_type(e)),
                    (Stage::Vertex, 1) => ("(_vid - _bv)".to_owned(), "uint"),
                    (Stage::Vertex, 2) => ("(_iid - _bi)".to_owned(), "uint"),
                    (Stage::Fragment, 0) => (field("_in.i", id, e, col), comp_type(e)),
                    (Stage::Fragment, 3) => (format!("_in.pos.{c}"), "float"),
                    (Stage::Fragment, 4) => ("_in.rt".to_owned(), "uint"),
                    (Stage::Fragment, 5) => ("_in.vp".to_owned(), "uint"),
                    (Stage::Fragment, 10) => ("_prim".to_owned(), "uint"),
                    (Stage::Fragment, 13) => ("_front".to_owned(), "bool"),
                    (Stage::Fragment, 14) => ("_cov".to_owned(), "uint"),
                    (Stage::Fragment, 15) => ("_sid".to_owned(), "uint"),
                    (Stage::Fragment, 28) => (format!("_bary.{}", XYZW[col.min(2)]), "float"),
                    _ => return Err("an input the MSL emitter does not know"),
                };
                let want = self.tname(m.insts[i].ty)?;
                let expr = match (have, want) {
                    (a, b) if a == b => expr,
                    ("int", "uint") | ("bool", "uint") | ("uint", "bool") => {
                        format!("{want}({expr})")
                    }
                    ("int", "float") => format!("as_type<float>({expr})"),
                    ("float", "uint") | ("uint", "float") => format!("as_type<{want}>({expr})"),
                    ("float", "bool") => format!("({expr} != 0.0f)"),
                    _ => return Err("an input of a type the MSL emitter does not convert"),
                };
                self.set(i, &expr)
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
                let c = XYZW[col.min(3)];
                let s = match self.stage {
                    Stage::Mesh if primitive => "_mp",
                    Stage::Mesh => "_mv",
                    _ => "_out",
                };
                let (place, want) = match (self.stage, e.kind) {
                    (Stage::Vertex | Stage::Mesh, 3) => (format!("{s}.pos.{c}"), "float"),
                    (Stage::Vertex | Stage::Mesh, 0) => {
                        (field(&format!("{s}.o"), id, e, col), comp_type(e))
                    }
                    (Stage::Vertex | Stage::Mesh, 4) => (format!("{s}.rt"), "uint"),
                    (Stage::Vertex | Stage::Mesh, 5) => (format!("{s}.vp"), "uint"),
                    (Stage::Vertex | Stage::Mesh, 6) => {
                        // (clip distances are one array over the signature's elements)
                        let before: usize = self.s.outputs[..id]
                            .iter()
                            .filter(|o| o.kind == 6)
                            .map(|o| usize::from(o.cols))
                            .sum();
                        (format!("{s}.clip[{}]", before + col), "float")
                    }
                    // (Metal has no cull distances: such a store is left out)
                    (Stage::Vertex | Stage::Mesh, 7) => return Ok(()),
                    (Stage::Fragment, 16) => (format!("_out.c{id}.{c}"), comp_type(e)),
                    (Stage::Fragment, 17..=19) => ("_out.depth".to_owned(), "float"),
                    (Stage::Fragment, 20) => ("_out.stencil".to_owned(), "uint"),
                    (Stage::Fragment, 14) => ("_out.mask".to_owned(), "uint"),
                    _ => return Err("an output the MSL emitter does not know"),
                };
                let v = args[4];
                let x = self.val(v);
                let have = self.tname(m.type_of(v))?;
                let x = match (have, want) {
                    (a, b) if a == b => x,
                    ("uint", "int") | ("bool", "uint") => format!("{want}({x})"),
                    ("float", "uint") | ("uint", "float") => format!("as_type<{want}>({x})"),
                    ("float", "int") => format!("as_type<int>({x})"),
                    _ => return Err("an output of a type the MSL emitter does not convert"),
                };
                if self.stage == Stage::Mesh {
                    let index = self.val(args[5]);
                    let pending = if primitive {
                        &self.mesh_primitive
                    } else {
                        &self.mesh_vertex
                    };
                    if pending.as_ref().is_some_and(|p| *p != index) {
                        self.mesh_flush();
                    }
                    if primitive {
                        self.mesh_primitive = Some(index);
                    } else {
                        self.mesh_vertex = Some(index);
                    }
                }
                self.line(&format!("{place} = {x};"));
                Ok(())
            }
            "setMeshOutputCounts" => {
                let n = self.val(args[2]);
                self.line(&format!("_mesh.set_primitive_count({n});"));
                Ok(())
            }
            "emitIndices" => {
                let p = self.val(args[1]);
                let per = if self.s.mesh.is_some_and(|ms| ms.topology == 1) {
                    2
                } else {
                    3
                };
                for k in 0..per {
                    let v = self.val(args[2 + k]);
                    self.line(&format!("_mesh.set_index({p} * {per}u + {k}u, {v});"));
                }
                Ok(())
            }
            _ => Err("a dx.op the MSL emitter does not know"),
        }
    }

    /// An atomic on a texel of a typed view (Metal has them for 32-bit integer texels:
    /// the renderer makes such textures so).
    fn texture_atomic(&mut self, i: usize, mut h: Handle, exchange: bool, args: &[V]) -> R<()> {
        let m = self.m;
        let coords = if exchange { 2 } else { 3 };
        let (f, signed) = if exchange {
            ("", false)
        } else {
            match m.int_value(args[2]) {
                Some(0) => ("atomic_fetch_add", false),
                Some(1) => ("atomic_fetch_and", false),
                Some(2) => ("atomic_fetch_or", false),
                Some(3) => ("atomic_fetch_xor", false),
                Some(4) => ("atomic_fetch_min", true),
                Some(5) => ("atomic_fetch_max", true),
                Some(6) => ("atomic_fetch_min", false),
                Some(7) => ("atomic_fetch_max", false),
                Some(8) => ("atomic_exchange", false),
                _ => return Err("an atomic operation the MSL emitter does not know"),
            }
        };
        // (integer texels, signed for the signed comparisons; the view is written)
        let elem = if signed { "int" } else { "uint" };
        h.props0 |= 0x1000;
        h.props1 = (h.props1 & !0xff) | if signed { 4 } else { 5 };
        let t = self.texture(&h, false)?;
        let c: Vec<String> = args[coords..coords + 3]
            .iter()
            .map(|&v| self.val(v))
            .collect();
        let at = match h.kind() {
            1 => format!("uint({})", c[0]),
            2 => format!("uint2({}, {})", c[0], c[1]),
            4 => format!("uint3({}, {}, {})", c[0], c[1], c[2]),
            7 => format!("uint2({}, {}), uint({})", c[0], c[1], c[2]),
            _ => return Err("an atomic on a texture shape the MSL emitter does not know"),
        };
        let expr = if exchange {
            let (expected, new) = (self.val(args[5]), self.val(args[6]));
            let old = self.fresh("x");
            self.line(&format!("uint4 {old} = uint4({expected});"));
            // (strong: the weak form may fail with the expected value there)
            self.line(&format!("while (!{t}.atomic_compare_exchange_weak({at}, &{old}, uint4({new})) && {old}.x == {expected}) {{}}"));
            format!("{old}.x")
        } else {
            let v = self.val(args[6]);
            let v = if signed { format!("int({v})") } else { v };
            format!("uint({t}.{f}({at}, {elem}4({v})).x)")
        };
        if matches!(self.tdef(m.insts[i].ty), TypeDef::Void) {
            self.line(&format!("{expr};"));
            Ok(())
        } else {
            self.set(i, &expr)
        }
    }

    /// Hands the vertex and primitive whose fields were stored to the mesh.
    fn mesh_flush(&mut self) {
        if let Some(index) = self.mesh_vertex.take() {
            self.line(&format!("_mesh.set_vertex({index}, _mv);"));
        }
        if let Some(index) = self.mesh_primitive.take() {
            self.line(&format!("_mesh.set_primitive({index}, _mp);"));
        }
    }

    // -----------------------------------------------------------------------------------
    // The source around the statements

    /// The signature elements a vertex or mesh stage hands on, as structure fields.
    fn outputs_struct(&self, name: &str, elements: &[SigElement], per_primitive: bool) -> String {
        let mut out = format!("struct {name} {{\n");
        if !per_primitive {
            // (a vertex stage's position is invariant in every conversion of the converter's
            // that was read; a mesh stage's when asked for)
            let invariant = if self.stage == Stage::Vertex || self.cfg.position_invariant {
                ", invariant"
            } else {
                ""
            };
            let _ = writeln!(out, "    float4 pos [[position{invariant}]];");
        }
        let mut clip = 0;
        let (mut rt, mut vp) = (false, false);
        let mut plain: Vec<(usize, &SigElement)> = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            match e.kind {
                0 => plain.push((id, e)),
                4 => rt = true,
                5 => vp = true,
                6 => clip += usize::from(e.cols),
                _ => {}
            }
        }
        if self.stage == Stage::Mesh {
            let key = |e: &SigElement| {
                let cols = e.cols.clamp(1, 4);
                let align = if cols == 3 { 1 } else { cols };
                (align, cols)
            };
            plain.sort_by(|(_, a), (_, b)| key(b).cmp(&key(a)));
        }
        for (id, e) in plain {
            let _ = writeln!(
                out,
                "    {} o{id} [[user({})]];",
                vec_type(comp_type(e), e.cols),
                user_name(e)
            );
        }
        if clip > 0 {
            let _ = writeln!(out, "    float clip [[clip_distance]] [{clip}];");
        }
        if rt {
            out.push_str("    uint rt [[render_target_array_index]];\n");
        }
        if vp {
            out.push_str("    uint vp [[viewport_array_index]];\n");
        }
        out.push_str("};\n");
        out
    }

    /// Whether a pixel stage writes anything a structure returns.
    fn fragment_outputs(&self) -> bool {
        self.s
            .outputs
            .iter()
            .any(|e| matches!(e.kind, 14 | 16..=20))
    }

    fn assemble(self) -> R<MslOutput> {
        let s = self.s;
        let m = self.m;
        let mut out = String::with_capacity(self.body.len() + 4096);
        out.push_str(PRELUDE);
        for (alias, ty) in &self.aliases {
            let _ = writeln!(out, "typedef {ty} {alias};");
        }
        if !self.top.is_empty() {
            out.push_str("struct _AB {\n");
            for f in &self.top {
                let _ = writeln!(out, "    {}", f.decl);
            }
            out.push_str("};\n");
        }
        // Constant tables.
        for (g, global) in m.globals.iter().enumerate() {
            let Some(init) = global.init else { continue };
            let TypeDef::Array(len, elem) = self.tdef(global.ty) else {
                return Err("a constant that is not a table");
            };
            let Const::Aggregate(elems) = &m.consts[init as usize].1 else {
                return Err("a constant table without its values");
            };
            let values: Vec<String> = elems.iter().map(|&c| self.constant(c)).collect();
            let _ = writeln!(
                out,
                "constant {} _g{g}[{len}] = {{{}}};",
                self.tname(*elem)?,
                values.join(", ")
            );
        }
        let mut params: Vec<String> = Vec::new();
        let mut locals: Vec<String> = Vec::new();
        let heaps = |params: &mut Vec<String>| {
            params.push("constant uchar *_rh [[buffer(0)]]".to_owned());
            params.push("constant uchar *_sh [[buffer(1)]]".to_owned());
            if !self.top.is_empty() {
                params.push("constant _AB &_ab [[buffer(2)]]".to_owned());
            }
        };
        let threads = |params: &mut Vec<String>| {
            if self.uses.lid {
                params.push("uint3 _lid [[thread_position_in_threadgroup]]".to_owned());
            }
            if self.uses.gid {
                params.push("uint3 _gid [[threadgroup_position_in_grid]]".to_owned());
            }
            if self.uses.flat {
                params.push("uint _flat [[thread_index_in_threadgroup]]".to_owned());
            }
            if self.uses.lane {
                params.push("uint _lane [[thread_index_in_simdgroup]]".to_owned());
            }
        };
        let head = match self.stage {
            Stage::Compute => {
                threads(&mut params);
                heaps(&mut params);
                format!("[[kernel]] void {MSL_ENTRY}")
            }
            Stage::Vertex => {
                let inputs: Vec<(usize, &SigElement)> = s
                    .inputs
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.kind == 0)
                    .collect();
                if !inputs.is_empty() {
                    out.push_str("struct _VIn {\n");
                    for (n, (id, e)) in inputs.iter().enumerate() {
                        let _ = writeln!(
                            out,
                            "    {} a{id} [[attribute({})]];",
                            vec_type(comp_type(e), e.cols),
                            11 + n
                        );
                    }
                    out.push_str("};\n");
                    params.push("_VIn _in [[stage_in]]".to_owned());
                }
                out.push_str(&self.outputs_struct("_VOut", &s.outputs, false));
                if self.uses.vid {
                    params.push("uint _vid [[vertex_id]]".to_owned());
                    params.push("uint _bv [[base_vertex]]".to_owned());
                }
                if self.uses.iid {
                    params.push("uint _iid [[instance_id]]".to_owned());
                    params.push("uint _bi [[base_instance]]".to_owned());
                }
                heaps(&mut params);
                locals.push("_VOut _out = {};".to_owned());
                format!("vertex _VOut {MSL_ENTRY}")
            }
            Stage::Fragment => {
                // Only what the program reads: an input nothing reads need not be there.
                let mut fields = String::new();
                for (id, e) in s.inputs.iter().enumerate() {
                    match e.kind {
                        0 if e.usage != 0 => {
                            let _ = writeln!(
                                fields,
                                "    {} i{id} [[user({}){}]];",
                                vec_type(comp_type(e), e.cols),
                                user_name(e),
                                interpolation(e)
                            );
                        }
                        3 if e.usage != 0 => fields.push_str("    float4 pos [[position]];\n"),
                        4 if e.usage != 0 => {
                            fields.push_str("    uint rt [[render_target_array_index]];\n")
                        }
                        5 if e.usage != 0 => {
                            fields.push_str("    uint vp [[viewport_array_index]];\n")
                        }
                        _ => {}
                    }
                }
                if !fields.is_empty() {
                    let _ = write!(out, "struct _FIn {{\n{fields}}};\n");
                    params.push("_FIn _in [[stage_in]]".to_owned());
                }
                if self.uses.front {
                    params.push("bool _front [[front_facing]]".to_owned());
                }
                if self.uses.sample {
                    params.push("uint _sid [[sample_id]]".to_owned());
                }
                if self.uses.prim {
                    params.push("uint _prim [[primitive_id]]".to_owned());
                }
                if self.uses.bary {
                    params.push("float3 _bary [[barycentric_coord]]".to_owned());
                }
                if self.uses.coverage {
                    params.push("uint _cov [[sample_mask]]".to_owned());
                }
                if self.uses.lane {
                    params.push("uint _lane [[thread_index_in_simdgroup]]".to_owned());
                }
                heaps(&mut params);
                if self.fragment_outputs() {
                    out.push_str("struct _FOut {\n");
                    let two = self.cfg.dual_source
                        && s.outputs.iter().filter(|e| e.kind == 16).count() > 1;
                    let mut depth = false;
                    for (id, e) in s.outputs.iter().enumerate() {
                        match e.kind {
                            16 if two && e.index < 2 => {
                                let _ = writeln!(
                                    out,
                                    "    {}4 c{id} [[color(0), index({})]];",
                                    comp_type(e),
                                    e.index
                                );
                            }
                            16 => {
                                let _ = writeln!(
                                    out,
                                    "    {}4 c{id} [[color({})]];",
                                    comp_type(e),
                                    e.index
                                );
                            }
                            17..=19 if !depth => {
                                depth = true;
                                let how = ["any", "greater", "less"][usize::from(e.kind) - 17];
                                let _ = writeln!(out, "    float depth [[depth({how})]];");
                            }
                            20 => out.push_str("    uint stencil [[stencil]];\n"),
                            14 => out.push_str("    uint mask [[sample_mask]];\n"),
                            _ => {}
                        }
                    }
                    out.push_str("};\n");
                    locals.push("_FOut _out = {};".to_owned());
                    format!("fragment _FOut {MSL_ENTRY}")
                } else {
                    format!("fragment void {MSL_ENTRY}")
                }
            }
            Stage::Mesh => {
                let mesh = s.mesh.ok_or("a mesh stage without its sizes")?;
                out.push_str(&self.outputs_struct("_MV", &s.outputs, false));
                let per_primitive = s.prims.iter().any(|e| matches!(e.kind, 0 | 4 | 5));
                if per_primitive {
                    out.push_str(&self.outputs_struct("_MP", &s.prims, true));
                    locals.push("_MP _mp = {};".to_owned());
                }
                let topology = if mesh.topology == 1 {
                    "line"
                } else {
                    "triangle"
                };
                let _ = writeln!(
                    out,
                    "typedef mesh<_MV, {}, {}, {}, topology::{topology}> _Mesh;",
                    if per_primitive { "_MP" } else { "void" },
                    mesh.max_vertices.max(1),
                    mesh.max_primitives.max(1)
                );
                params.push("_Mesh _mesh".to_owned());
                threads(&mut params);
                heaps(&mut params);
                locals.push("_MV _mv = {};".to_owned());
                format!("[[mesh]] void {MSL_ENTRY}")
            }
        };
        let _ = writeln!(out, "{head}(\n    {})\n{{", params.join(",\n    "));
        for l in &locals {
            let _ = writeln!(out, "    {l}");
        }
        // The group's shared memory.
        for (g, global) in m.globals.iter().enumerate() {
            if global.init.is_some() {
                continue;
            }
            let TypeDef::Array(len, _) = self.tdef(global.ty) else {
                return Err("shared memory that is not a table");
            };
            if self.stage == Stage::Vertex || self.stage == Stage::Fragment {
                return Err("shared memory outside a compute or mesh program");
            }
            let _ = writeln!(
                out,
                "    threadgroup {} _l{g}[{}];",
                if self.uses.lds_atomic {
                    "atomic_uint"
                } else {
                    "uint"
                },
                (*len).max(1)
            );
        }
        if self.jumps {
            out.push_str("    uint _jmp = 0u;\n");
        }
        for (i, inst) in m.insts.iter().enumerate() {
            if self.hoisted[i]
                && self.live[i]
                && !matches!(inst.op, Op::Gep(..))
                && !matches!(self.tdef(inst.ty), TypeDef::Void)
            {
                // (a handle is never a variable: only what is read of it is)
                if matches!(&inst.op, Op::Call(f, _) if matches!(m.funcs[*f as usize].name.as_str(), "dx.op.annotateHandle" | "dx.op.createHandleFromHeap" | "dx.op.createHandleFromBinding"))
                {
                    continue;
                }
                let _ = writeln!(out, "    {} v{i};", self.tname(inst.ty)?);
            }
        }
        out.push_str(&self.body);
        out.push_str("}\n");

        // What the renderer reads of the converter's reflection.
        let entries: Vec<String> = self
            .top
            .iter()
            .map(|f| {
                format!(
                    r#"{{"EltOffset":{},"Name":"","Size":{},"Slot":{},"Space":{},"Type":"{}"}}"#,
                    f.offset, f.size, f.slot, f.space, f.type_name
                )
            })
            .collect();
        let threads = s.threads.unwrap_or([1, 1, 1]);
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
                let discards = self.body.contains("discard_fragment()");
                // (the targets whose output is declared an integer: the renderer lets only
                // those draw into an integer target, the bits passed as they are)
                let integers = s
                    .outputs
                    .iter()
                    .filter(|e| e.kind == 16 && e.comp != 9 && e.index < 8)
                    .fold(0u32, |mask, e| mask | 1 << e.index);
                (
                    "Fragment",
                    format!(
                        r#"{{"discards":{discards},"num_render_targets":{targets},"rt_index_int":{integers}}}"#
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
            r#"{{"EntryPoint":"{MSL_ENTRY}","FunctionConstants":[],"NeedsFunctionConstants":false,"ShaderType":"{shader_type}","TopLevelArgumentBuffer":[{}],"state":{state}}}"#,
            entries.join(",")
        );
        let root_locations = self
            .top
            .iter()
            .map(|f| (f.kind, f.space, f.slot, f.offset, u64::from(f.size)))
            .collect();
        Ok(MslOutput {
            source: out,
            reflection_json,
            root_locations,
        })
    }
}

/// What every emitted source starts with: the heap entries and the few operations MSL
/// spells differently from DXIL.
const PRELUDE: &str = r#"#include <metal_stdlib>
using namespace metal;
struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
static inline _U4 _u4(uint4 u) { return _U4{u.x, u.y, u.z, u.w}; }
static inline _U4 _f4(float4 f) { return _u4(as_type<uint4>(f)); }
static inline uint _ld(device uchar *p, uint o) { return *reinterpret_cast<device uint *>(p + (o & ~3u)); }
static inline void _st(device uchar *p, uint o, uint v) { *reinterpret_cast<device uint *>(p + (o & ~3u)) = v; }
// A checked access never branches (a branch a lane in a loop costs the whole wave): past
// the view's end a load reads through the null address and a store goes to address 1024,
// as the converter's checked accesses do (read off its AIR; both are harmless on Apple GPUs).
static inline uint _ldc(device uchar *p, ulong len, uint o) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline void _stc(device uchar *p, ulong len, uint o, uint v) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul); *q = v; }
static inline uint _cas(device atomic_uint *a, uint expected, uint desired) {
    uint old = expected;
    while (!atomic_compare_exchange_weak_explicit(a, &old, desired, memory_order_relaxed, memory_order_relaxed) && old == expected) {}
    return old;
}
static inline uint _fbl(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }
static inline uint _fbh(uint x) { return x == 0u ? 0xffffffffu : clz(x); }
static inline uint _fbs(uint x) { uint y = int(x) < 0 ? ~x : x; return y == 0u ? 0xffffffffu : clz(y); }
static inline uint _dot4s(uint acc, uint a, uint b) { int4 p = int4(as_type<char4>(a)) * int4(as_type<char4>(b)); return acc + uint(p.x + p.y + p.z + p.w); }
static inline uint _dot4u(uint acc, uint a, uint b) { uint4 p = uint4(as_type<uchar4>(a)) * uint4(as_type<uchar4>(b)); return acc + p.x + p.y + p.z + p.w; }
"#;
