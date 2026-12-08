//! A CPU reference executor for the console's compute programs (RDNA2 / GFX10 machine code),
//! the test oracle for programs no shader chain here can run: the ones that need 64-lane
//! waves, which no Apple GPU has. It emulates the hardware directly. A wave is one program
//! counter, an execution mask, scalar registers and up to 64 lanes of vector registers, all
//! lanes stepping together, so every cross-lane instruction (`v_readlane_b32`,
//! `v_mbcnt_*`, `s_bcnt1_i32_b64` of a mask, `v_permlanex16_b32`) is what the hardware
//! does and nothing has to be recognised or rebuilt.
//!
//! ## What a program finds
//!
//! * **Threads.** A group of `X * Y * Z` threads is `ceil(N / lanes)` waves; thread `f` of the
//!   group is lane `f % lanes` of wave `f / lanes`, with the thread id `(f % X, f / X % Y,
//!   f / (X * Y))` in `v0..v2`. A last wave that is not full starts with the mask of its
//!   threads. Group ids and the group-info SGPR follow the user SGPRs as
//!   `COMPUTE_PGM_RSRC2` says (`victory_shader::native::ComputeIo`).
//! * **Order.** Groups run one after another in dispatch order (x fastest). Within a group
//!   the waves take turns in wave order: each runs until its next `s_barrier` (or its end),
//!   then the next one does; when all have stopped, the ones waiting at a barrier go on.
//!   That is one order the console could take, and it is the order of record for the tests.
//! * **Memory.** Every resource is its bytes ([`Resource`]), at an address of its own (4 GiB
//!   apart). A descriptor table is 32 bytes per view ([`Binding::views`]); `s_load_dword*`
//!   from it reads a synthetic buffer descriptor in the GFX10 layout: the resource's address
//!   in dword 0 and the low 16 bits of dword 1, the view's stride in dword 1 bits 16-29, its
//!   record count in dword 2 (bytes over the stride; bytes for a stride of 0 or 1), as the
//!   translator's own readings of those words expect (`emit/lower.rs` `descriptor_data`).
//!   The buffer instructions take the address and the stride back out of the four SGPRs they
//!   are handed, as the hardware does, so descriptors a program builds itself around a root
//!   view's address work the same way.
//! * **Range checks.** An access is in range when all its bytes lie in the resource: byte
//!   `offsets + index * stride`, the sums not wrapping (the hardware treats an offset that
//!   wraps as out of range). Out of range, a load reads 0, a store or atomic is dropped, and
//!   the report counts it. This is the rule of the hand-written kernels' contract
//!   (`native_cs/common.metal`); the record count in the descriptor is for the program to
//!   read and is not what the check uses, so a last record that is only partly there is
//!   readable as far as it goes.
//!   The title's resource heap is one more table, at the address the user-data dword of
//!   the program's `ResourceHeap` root parameter holds ([`Binding::HEAP`]): a program that
//!   picks a view by index loads it from there plus `index << 5` ([`Case::heap`]). A table
//!   entry or heap slot nothing is bound to reads as zeros: a null view, through which loads
//!   give 0.
//! * **Odd bytes.** Scalar loads (`s_load_dword*`, `s_buffer_load_dword*`) read whole dwords,
//!   the low two bits of their address unused. The buffer instructions read and write the
//!   bytes they name; titles keep those offsets on 4 bytes, and [`Report::unaligned`] counts
//!   the accesses that were not.
//! * **LDS** is per group, `lds_bytes` of zeros at the group's start.
//!
//! ## What is exact and what is not
//!
//! Integer, mask and control instructions are the ISA's. Float instructions follow the
//! console's forms: `v_mul_legacy_f32` (0 times anything is 0), fused `v_fma_f32` and
//! `v_fmac_f32`, unfused `v_mad_f32`, minimum and maximum that return the other operand for
//! a NaN and order -0 below +0, conversions that saturate and give 0 for NaN. The functions
//! the hardware computes to within a unit in the last place (`v_rcp_f32`, `v_rsq_f32`,
//! `v_sin_f32`, `v_cos_f32`, `v_exp_f32`, `v_log_f32`) are computed here correctly rounded
//! (in f64, then rounded): the hardware's own last bit is not known, and a GPU's fast
//! functions differ in it too. [`Report::float_ops`] says which of these families a run
//! executed, so a comparison can tell a last-bit difference from a real one.
//!
//! 32-bit denormals are flushed to zero on the way into and out of float arithmetic and
//! compares while the MODE register says so, which is the default ([`Options::float_mode`]
//! 0xC0, the mode AMD's drivers give D3D shaders); the program record does not carry
//! `COMPUTE_PGM_RSRC1`, so that default is an assumption, and [`Report::denormals`] counts
//! the operations it mattered to.
//!
//! Not implemented: images and samplers, memory by address (`global_*`, `flat_*`,
//! `scratch_*`), 64-bit floats, a spilled user-data table. An instruction the executor does
//! not implement is an error naming it, never a no-op ([`census`] lists them without
//! running).
//!
//! ## What it has been checked against
//!
//! Nothing here has run beside console hardware: the semantics are the ISA's as publicly
//! documented and as the translator (`victory-shader`) reads it. Two things it has been
//! compared with: the Python model of `CS_DefragHeap_ComputeRelocations` that the kernel's
//! fixture carries (written from the listing by someone else: the same bytes in all five
//! cases), and the GPU, through `xsm-diff` with `XSM_DIFF_REF=1`, which runs the translated
//! form of every buffer-only compute program of a capture on made-up memory and compares
//! what the executor leaves with what the GPU leaves. [`Options`] has the settings by which
//! a GPU chain differs from the console on such memory (denormals, wrapping addresses, odd
//! bytes, a few float forms, the order of the threads), so that a difference can be named.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::Path;

use victory_shader::gfx10::{self, Dpp, Fields, Operand, Valu};
use victory_shader::native::StageIo;
use victory_shader::{
    Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, native_programs,
};

/// One test case of a program: the dispatch and what its resources hold before it.
pub struct Case {
    /// Thread groups dispatched in x, y and z.
    pub groups: [u32; 3],
    /// `resources[i]`: the bytes of entry `i` of the program's `used` list (empty: unbound).
    /// Root constants are a `used` entry too: their dwords in order.
    pub resources: Vec<Vec<u8>>,
    /// `formats[i]`: a typed buffer's element format as an MTLPixelFormat number (0: not typed).
    /// One entry more than `used` has is the heap's: the element format of the heap views
    /// the program reads as typed buffers (a heap slot does not say its format).
    pub formats: Vec<u32>,
    /// Slots of the title's resource heap (0: the case has none). A program that picks a view
    /// by its index there loads the descriptor from the heap's base register (the user-data
    /// dword of its `ResourceHeap` root parameter) plus `index << 5`.
    pub heap_slots: u32,
    /// The heap slots that hold a buffer view: (slot, bytes, stride), the stride 0 for a view
    /// addressed by byte. Any other slot is a null view: its descriptor is zeros and loads
    /// through it give 0. A view read as a typed buffer has the heap's format where that
    /// fits its stride, else R16Uint or R32Uint by a stride of 2 or 4 (an index buffer).
    pub heap: Vec<(u32, Vec<u8>, u32)>,
}

impl Case {
    /// A case directory in the format of the kernels' contract: `r<i>.bin` for each `used`
    /// index (a missing file is an unbound resource) and `case.txt` with a line
    /// `groups X Y Z`, a line `fmt <i> <MTLPixelFormat number>` per typed buffer and, for a
    /// program that picks views from the resource heap, `heap_slots <N>` and a line
    /// `heap <slot> <file> [stride]` per slot that holds a buffer (the file beside the others).
    pub fn read(dir: &Path, used: usize) -> Result<Case, String> {
        let path = dir.join("case.txt");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut case = Case {
            groups: [0; 3],
            resources: Vec::new(),
            formats: vec![0; used + 1],
            heap_slots: 0,
            heap: Vec::new(),
        };
        for line in text.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            let number = |k: usize| -> Result<u32, String> {
                words
                    .get(k)
                    .and_then(|w| w.parse().ok())
                    .ok_or_else(|| format!("{}: cannot read the line `{line}`", path.display()))
            };
            match words.first().copied() {
                Some("groups") => case.groups = [number(1)?, number(2)?, number(3)?],
                Some("fmt") => {
                    let (i, format) = (number(1)? as usize, number(2)?);
                    *case.formats.get_mut(i).ok_or_else(|| {
                        format!("{}: `{line}` names no used resource", path.display())
                    })? = format;
                }
                Some("heap_slots") => case.heap_slots = number(1)?,
                Some("heap") => {
                    let file =
                        dir.join(words.get(2).ok_or_else(|| {
                            format!("{}: `{line}` names no file", path.display())
                        })?);
                    let bytes =
                        std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
                    let stride = if words.len() > 3 { number(3)? } else { 0 };
                    case.heap.push((number(1)?, bytes, stride));
                }
                _ => {}
            }
        }
        if let Some(h) = case.heap.iter().find(|h| h.0 >= case.heap_slots) {
            return Err(format!(
                "{}: heap slot {} is not below `heap_slots {}`",
                path.display(),
                h.0,
                case.heap_slots
            ));
        }
        if case.groups.contains(&0) {
            return Err(format!(
                "{}: no `groups X Y Z` line with three counts above 0",
                path.display()
            ));
        }
        for i in 0..used {
            case.resources
                .push(std::fs::read(dir.join(format!("r{i}.bin"))).unwrap_or_default());
        }
        Ok(case)
    }
}

/// What a run did, for a reader: how much ran, and everything that makes its result less
/// than plainly determined.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Instructions executed, counted once per wave that ran them.
    pub instructions: u64,
    pub waves: u64,
    pub groups: u64,
    /// Per resource: dwords (or bytes of narrow accesses) of loads, stores and atomics
    /// that fell out of range (read as 0, dropped).
    pub out_of_range: Vec<u64>,
    /// Per resource: the first such access, as (byte in the resource, offset of the
    /// instruction).
    pub first_out_of_range: Vec<Option<(u64, usize)>>,
    /// Per resource: stores done (dwords, or the narrower pieces of narrow and typed stores;
    /// atomics included).
    pub stored: Vec<u64>,
    /// Accesses through a descriptor that names no resource (a null or unmapped view).
    pub unbound: u64,
    /// The first few addresses descriptors were loaded from where no view is bound (their
    /// dwords read 0): a table entry or heap slot the case does not give.
    pub unmapped_views: Vec<u64>,
    /// LDS dwords accessed past the group's allocation.
    pub lds_out_of_range: u64,
    /// Dword accesses of buffer instructions at a byte that is not a multiple of 4.
    pub unaligned: u64,
    /// Indexed accesses whose offset reaches past the view's stride (the next record's bytes
    /// here; out of range under the hardware's structured-buffer check).
    pub past_stride: u64,
    /// Accesses in range only if index times stride wraps at 32 bits (out of range here).
    pub wrapped: u64,
    /// Executions of float instructions whose last bit is not pinned down, by family:
    /// `rcp`, `rsq`, `sqrt`, `sin/cos`, `exp`, `log` (functions), `fma` (fused on the console;
    /// a GPU chain may not fuse) and `mad` (unfused on the console; a GPU chain may fuse).
    pub float_ops: BTreeMap<&'static str, u64>,
    /// Float operands and results that were 32-bit denormals (flushed or kept by the mode).
    pub denormals: u64,
    /// Executions of instructions that round a result to a 16-bit float.
    pub halves: u64,
    /// Buffer and LDS atomics executed, counted per lane.
    pub atomics: u64,
    /// Stores to a dword another thread of the dispatch stored a different value to.
    pub racy_stores: u64,
    /// Loads of a dword another thread of the dispatch stored (the result then depends on
    /// the order the threads ran in, which here is the order of record).
    pub cross_thread_loads: u64,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(
            f,
            "{} groups, {} waves, {} instructions executed",
            self.groups, self.waves, self.instructions
        )?;
        for (i, (stored, out)) in self.stored.iter().zip(&self.out_of_range).enumerate() {
            if *stored != 0 || *out != 0 {
                write!(
                    f,
                    "resource {i}: {stored} stores, {out} accesses out of range"
                )?;
                match self.first_out_of_range.get(i) {
                    Some(Some((byte, at))) => writeln!(
                        f,
                        " (the first at byte {byte:#x}, by the instruction at {at:#x})"
                    )?,
                    _ => writeln!(f)?,
                }
            }
        }
        let notes = [
            (
                self.unbound,
                "accesses through a view that names no resource",
            ),
            (
                self.lds_out_of_range,
                "LDS dwords accessed past the allocation",
            ),
            (self.unaligned, "buffer accesses not on 4 bytes"),
            (
                self.past_stride,
                "indexed accesses reaching past the stride",
            ),
            (
                self.wrapped,
                "accesses in range only if the address wraps at 32 bits",
            ),
            (self.denormals, "denormal float operands or results"),
            (self.halves, "instructions rounding to 16-bit floats"),
            (self.atomics, "atomics executed (lanes)"),
            (
                self.racy_stores,
                "stores over another thread's different value",
            ),
            (
                self.cross_thread_loads,
                "loads of what another thread stored",
            ),
        ];
        for (count, what) in notes {
            if count != 0 {
                writeln!(f, "{count} {what}")?;
            }
        }
        if !self.unmapped_views.is_empty() {
            let list: Vec<String> = self
                .unmapped_views
                .iter()
                .map(|a| format!("{a:#x}"))
                .collect();
            writeln!(
                f,
                "descriptors loaded from addresses with no view (tables at (user data + 1) << 20, the heap at {:#x}, 32 bytes a slot): {}",
                Binding::HEAP,
                list.join(", ")
            )?;
        }
        if !self.float_ops.is_empty() {
            let list: Vec<String> = self
                .float_ops
                .iter()
                .map(|(k, n)| format!("{k} {n}"))
                .collect();
            writeln!(
                f,
                "float families whose last bit is not pinned down: {}",
                list.join(", ")
            )?;
        }
        Ok(())
    }
}

/// How a run is to behave where the console's behaviour is a setting or is not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The MODE register's low byte at entry: bits 4-5 say whether 32-bit denormals are
    /// flushed (0: in and out, 3: kept). 0xC0 is what AMD's drivers give D3D shaders; 0xF0
    /// keeps denormals, as IEEE arithmetic does.
    pub float_mode: u8,
    /// Instructions (per wave) after which a run is given up as not ending.
    pub max_instructions: u64,
    /// Index times stride and the offsets added modulo 2^32, as the shader chains compute a
    /// byte (the hardware treats a wrapping address as out of range). For telling such a
    /// difference apart when comparing with a GPU chain.
    pub wrap32: bool,
    /// Dword accesses of the buffer instructions at a byte that is no multiple of 4 moved
    /// down to one, as the shader chains' raw buffer accesses do (here the bytes named are
    /// read and written, as byte-addressed memory gives them). For telling such a difference
    /// apart too; titles keep these offsets on 4 bytes.
    pub align_dwords: bool,
    /// Float instructions computed as a GPU chain may compute them instead of the console's
    /// way, to name the family behind a last-bit difference: [`RSQ_AS_DIVISION`],
    /// [`FMA_NOT_FUSED`], [`MAD_FUSED`], [`HALVES_TOWARD_ZERO`] (0: all as the console).
    pub float_forms: u8,
    /// Every wave of every group of the dispatch stepping together, an instruction each in
    /// turn, instead of the order of record (groups one after another, waves in turns
    /// between barriers). Another order the console could take, nearer to what a GPU does
    /// with programs whose threads read or overwrite each other's stores.
    pub together: bool,
}

/// [`Options::float_forms`]: `v_rsq_f32` as `1.0 / sqrt(x)` in 32 bits (two roundings).
pub const RSQ_AS_DIVISION: u8 = 1;
/// [`Options::float_forms`]: `v_fma_f32` and `v_fmac_f32` as a product and a sum (two roundings).
pub const FMA_NOT_FUSED: u8 = 2;
/// [`Options::float_forms`]: `v_mad_f32` and `v_mac_f32` fused (one rounding).
pub const MAD_FUSED: u8 = 4;
/// [`Options::float_forms`]: results of 16-bit float instructions rounded toward zero (D3D
/// allows it of a conversion to a half; the console rounds to nearest).
pub const HALVES_TOWARD_ZERO: u8 = 8;

impl Default for Options {
    fn default() -> Self {
        Options {
            float_mode: 0xC0,
            max_instructions: 4_000_000_000,
            wrap32: false,
            align_dwords: false,
            float_forms: 0,
            together: false,
        }
    }
}

/// A resource's memory. `format`: a typed buffer's element format (MTLPixelFormat), else 0.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resource {
    pub bytes: Vec<u8>,
    pub format: u32,
}

/// What a 32-byte entry of a descriptor table holds: a view of a resource with a stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    /// Index into [`Binding::resources`].
    pub resource: usize,
    /// Bytes per record (a typed view's element size; 0 or 1: a raw view).
    pub stride: u32,
}

/// Everything a dispatch is bound to, in the executor's own terms. [`bind`] makes one from a
/// [`Case`]; a caller with other memory (`xsm-diff`'s view heap) fills one itself.
#[derive(Debug, Clone, Default)]
pub struct Binding {
    /// The user-data dwords by index (the SGPR they arrive in for a compute program).
    pub user_data: Vec<u32>,
    /// Descriptor table entries by their address (a multiple of 32, below 4 GiB).
    pub views: HashMap<u64, View>,
    pub resources: Vec<Resource>,
}

impl Binding {
    /// The address resource `index` lies at: what a root descriptor's user-data dwords hold
    /// and what a view's descriptor names.
    pub fn address(index: usize) -> u64 {
        (index as u64 + 1) << 32
    }

    /// The address a program finds in the user-data dword of the descriptor table at
    /// user-data index `user_data`: tables lie 1 MiB apart, the first at 1 MiB.
    pub fn table(user_data: u8) -> u32 {
        (u32::from(user_data) + 1) << 20
    }

    /// The address of the title's resource heap, which a program finds in the user-data
    /// dword of its `ResourceHeap` root parameter: slot `n`'s view is 32 bytes at `n << 5`.
    pub const HEAP: u32 = 0x4000_0000;
}

/// Where the code lies, for `s_getpc_b64` and the constant tables programs read after it.
const CODE_BASE: u64 = 0x6000_0000_0000;

/// The compute program of a shader container.
pub fn program(container: &[u8]) -> Result<NativeProgram, String> {
    let parsed = Container::parse(container).map_err(|e| e.to_string())?;
    // (as the translator: the program sits in the DXIL part, else in ACCC)
    let part = parsed
        .part(FourCC::DXIL)
        .or(parsed.part(FourCC::ACCC))
        .ok_or("the container has no DXIL or ACCC part")?;
    let programs = native_programs(part.data).map_err(|e| e.to_string())?;
    programs
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .ok_or_else(|| "the container has no compute program".to_owned())
}

/// The mnemonics of a container's compute program the executor does not implement, each
/// with how often it occurs and the offset of its first occurrence. Empty: every
/// instruction of the program can run.
pub fn census(container: &[u8]) -> Result<Vec<(String, usize, usize)>, String> {
    let program = program(container)?;
    let code = Code::new(&program, 0)?;
    let mut found: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for i in &code.insts {
        if let Op::Unimplemented(why) = &i.op {
            let name = if why.is_empty() {
                i.name.to_owned()
            } else {
                format!("{} ({why})", i.name)
            };
            found.entry(name).or_insert((0, i.offset)).0 += 1;
        }
    }
    Ok(found
        .into_iter()
        .map(|(name, (count, offset))| (name, count, offset))
        .collect())
}

/// The bytes of one element of a typed buffer of this MTLPixelFormat.
pub fn format_bytes(format: u32) -> Option<u32> {
    pixel_format(format).map(|f| f.channels * f.bits / 8)
}

/// What `case` binds for `program`: each `used` entry's resource where the program looks
/// for it. A table's view at the table's address plus its offset; root constants in their
/// user-data dwords; a root descriptor's address in its two.
pub fn bind(program: &NativeProgram, case: &Case) -> Result<Binding, String> {
    let mut b = Binding::default();
    let user = |b: &mut Binding, index: usize, value: u32| {
        if b.user_data.len() <= index {
            b.user_data.resize(index + 1, 0);
        }
        b.user_data[index] = value;
    };
    for p in &program.layout {
        match p.root {
            RootType::Table => user(
                &mut b,
                usize::from(p.user_data),
                Binding::table(p.user_data),
            ),
            // The heap's base register is the one the program record says holds the heap.
            RootType::ResourceHeap => user(&mut b, usize::from(p.user_data), Binding::HEAP),
            _ => {}
        }
    }
    for (i, u) in program.used.iter().enumerate() {
        let bytes = case.resources.get(i).cloned().unwrap_or_default();
        let format = case.formats.get(i).copied().unwrap_or(0);
        if format != 0 && format_bytes(format).is_none() {
            return Err(format!(
                "resource {i}: MTLPixelFormat {format} is not one the executor converts"
            ));
        }
        match u.root {
            RootType::Table => {
                // A typed view's records are its elements; a constant buffer's are rows of
                // 16 bytes (as the translator takes them); else the entry's own stride.
                let stride = match (format_bytes(format), u.kind) {
                    (Some(n), _) => n,
                    (None, ResourceType::Cbv) => 16,
                    (None, _) => u.stride,
                };
                let at =
                    u64::from(Binding::table(u.user_data)) + 4 * u64::from(u.table_offset_dwords);
                b.views.insert(
                    at,
                    View {
                        resource: i,
                        stride,
                    },
                );
            }
            RootType::Constants => {
                // As many dwords as the root parameter has user SGPRs (one, if the layout
                // does not list it).
                let count = program
                    .layout
                    .iter()
                    .find(|p| p.root == RootType::Constants && p.user_data == u.user_data)
                    .map_or(1, |p| p.sgprs as usize);
                for (k, dword) in bytes.chunks_exact(4).enumerate().take(count) {
                    user(
                        &mut b,
                        usize::from(u.user_data) + k,
                        u32::from_le_bytes(dword.try_into().expect("4 bytes")),
                    );
                }
            }
            RootType::Descriptor => {
                let address = Binding::address(i);
                user(&mut b, usize::from(u.user_data), address as u32);
                user(&mut b, usize::from(u.user_data) + 1, (address >> 32) as u32);
            }
            other => {
                return Err(format!(
                    "resource {i}: a used entry of root type {other:?}, which the executor does not bind"
                ));
            }
        }
        b.resources.push(Resource { bytes, format });
    }
    // The heap's views are resources after the `used` ones, in the case's order.
    let heap_format = case.formats.get(program.used.len()).copied().unwrap_or(0);
    if heap_format != 0 && format_bytes(heap_format).is_none() {
        return Err(format!(
            "the heap: MTLPixelFormat {heap_format} is not one the executor converts"
        ));
    }
    for (slot, bytes, stride) in &case.heap {
        let format = match (format_bytes(heap_format), *stride) {
            (Some(n), s) if s == 0 || s == n => heap_format,
            (_, 2) => 23,
            (_, 4) => 53,
            _ => 0,
        };
        b.views.insert(
            u64::from(Binding::HEAP) + (u64::from(*slot) << 5),
            View {
                resource: b.resources.len(),
                stride: *stride,
            },
        );
        b.resources.push(Resource {
            bytes: bytes.clone(),
            format,
        });
    }
    Ok(b)
}

/// Runs the compute program of `container` on `case`. The resources it wrote are updated in
/// place.
pub fn run(container: &[u8], case: &mut Case) -> Result<Report, String> {
    let program = program(container)?;
    if case.resources.len() < program.used.len() {
        case.resources.resize(program.used.len(), Vec::new());
    }
    let mut binding = bind(&program, case)?;
    let report = run_bound(&program, &mut binding, case.groups, &Options::default())?;
    let mut after = binding.resources.into_iter();
    for (mine, theirs) in case.resources.iter_mut().zip(&mut after) {
        // (root constants are user data: nothing writes them)
        *mine = theirs.bytes;
    }
    // (heap views are read-only for the tests; a program that stored to one shows it here)
    for (mine, theirs) in case.heap.iter_mut().zip(after) {
        mine.1 = theirs.bytes;
    }
    Ok(report)
}

/// Runs `program` over `binding` for `groups` thread groups.
pub fn run_bound(
    program: &NativeProgram,
    binding: &mut Binding,
    groups: [u32; 3],
    options: &Options,
) -> Result<Report, String> {
    let StageIo::Cs(io) = program.io else {
        return Err("not a compute program".to_owned());
    };
    let code = Code::new(program, options.float_forms)?;
    let lanes: u32 = if program.wave64 { 64 } else { 32 };
    let user = usize::from(io.user_sgprs());
    // (the one arrangement seen: user data from dword 16 up in a table of its own)
    if let Some(p) = program
        .layout
        .iter()
        .find(|p| p.user_data >= 16 && usize::from(p.user_data) >= user)
    {
        return Err(format!(
            "a spilled user-data table (root parameter {} at user-data dword {}), which the executor does not read",
            p.slot, p.user_data
        ));
    }
    let threads = io.threads.map(|t| t.max(1));
    let per_group = threads[0] * threads[1] * threads[2];
    let waves = per_group.div_ceil(lanes);
    let (ids, info) = io.system_sgprs();
    let resources = binding.resources.len();
    let mut m = Machine {
        code: &code,
        lanes: lanes as usize,
        all: if program.wave64 {
            u64::MAX
        } else {
            0xFFFF_FFFF
        },
        binding,
        lds: Vec::new(),
        slot: 0,
        report: Report {
            out_of_range: vec![0; resources],
            first_out_of_range: vec![None; resources],
            stored: vec![0; resources],
            ..Report::default()
        },
        at: 0,
        options: *options,
        families: [0; FAMILIES.len()],
        writers: HashMap::new(),
        thread_base: 0,
        budget: options.max_instructions,
    };
    // A group's waves at entry: user data, group ids and the group info in SGPRs, each
    // lane's thread id in v0..v2, EXEC the lanes that have a thread.
    let group_waves = |user_data: &[u32], id: [u32; 3], group: u32| -> Vec<Wave> {
        (0..waves)
            .map(|w| {
                let mut wave = Wave::new(w, group, options.float_mode);
                for (k, &value) in user_data.iter().enumerate().take(user) {
                    wave.s[k] = value;
                }
                for (c, s) in ids.iter().enumerate() {
                    if let Some(s) = s {
                        wave.s[usize::from(*s)] = id[c];
                    }
                }
                if let Some(s) = info {
                    // Waves of the group in bits 0-5, this wave's index in bits 6-11
                    // (as Mesa's compilers read the register).
                    wave.s[usize::from(s)] = waves & 0x3F | (w & 0x3F) << 6;
                }
                let mut exec = 0u64;
                for lane in 0..lanes {
                    let f = w * lanes + lane;
                    if f >= per_group {
                        break;
                    }
                    exec |= 1 << lane;
                    let thread = [
                        f % threads[0],
                        f / threads[0] % threads[1],
                        f / (threads[0] * threads[1]),
                    ];
                    for c in 0..usize::from(io.thread_id_vgprs()) {
                        wave.v[c][lane as usize] = thread[c];
                    }
                }
                wave.set_mask(EXEC, exec, program.wave64);
                wave
            })
            .collect()
    };
    let mut all: Vec<Wave> = Vec::new();
    let mut group_index = 0u32;
    for gz in 0..groups[2] {
        for gy in 0..groups[1] {
            for gx in 0..groups[0] {
                let mut list = group_waves(&m.binding.user_data, [gx, gy, gz], group_index);
                m.thread_base = group_index.wrapping_mul(per_group);
                m.report.waves += u64::from(waves);
                m.report.groups += 1;
                group_index += 1;
                if options.together {
                    all.append(&mut list);
                    continue;
                }
                // The order of record: the group's waves take turns, each up to its next
                // barrier or its end.
                m.lds = vec![vec![0; io.lds_bytes() as usize]];
                while list.iter().any(|w| !w.done) {
                    for wave in list.iter_mut().filter(|w| !w.done) {
                        wave.waiting = false;
                        m.run(wave, u64::MAX)?;
                    }
                }
            }
        }
    }
    if options.together {
        // Every wave of the dispatch an instruction in turn; a wave at a barrier waits
        // until every wave of its group is there or has ended.
        m.lds = vec![vec![0; io.lds_bytes() as usize]; group_index as usize];
        while all.iter().any(|w| !w.done) {
            let mut ran = false;
            for wave in all.iter_mut().filter(|w| !w.done && !w.waiting) {
                m.slot = wave.group as usize;
                m.thread_base = wave.group.wrapping_mul(per_group);
                m.run(wave, 1)?;
                ran = true;
            }
            if !ran {
                for wave in all.iter_mut() {
                    wave.waiting = false;
                }
            } else {
                for g in 0..group_index {
                    if all
                        .iter()
                        .filter(|w| w.group == g)
                        .all(|w| w.done || w.waiting)
                    {
                        all.iter_mut()
                            .filter(|w| w.group == g)
                            .for_each(|w| w.waiting = false);
                    }
                }
            }
        }
    }
    let mut report = m.report;
    for (name, count) in FAMILIES.iter().zip(m.families) {
        if count != 0 {
            report.float_ops.insert(name, count);
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------------------
// The decoded program.

const VCC: usize = 106;
const M0: usize = 124;
const EXEC: usize = 126;
/// A VGPR past the program's own: where a DPP instruction's permuted source is put.
const SCRATCH: usize = 256;

/// Float families counted in [`Report::float_ops`].
const FAMILIES: [&str; 8] = ["rcp", "rsq", "sqrt", "sin/cos", "exp", "log", "fma", "mad"];
const RCP: u8 = 0;
const RSQ: u8 = 1;
const SQRT: u8 = 2;
const TRIG: u8 = 3;
const EXP: u8 = 4;
const LOG: u8 = 5;
const FMA: u8 = 6;
const MAD: u8 = 7;
/// Plain arithmetic: exact, denormals flushed by the mode.
const ARITH: u8 = 0xFE;
/// A move or select with float modifiers: bits pass, nothing is flushed.
const MOVE: u8 = 0xFF;

struct Inst {
    offset: usize,
    name: &'static str,
    fields: Fields,
    op: Op,
    /// A branch's target, as an index into the list.
    target: usize,
}

type S32 = fn(u32, u32, bool) -> (u32, Option<bool>);
type S64 = fn(u64, u64, bool) -> (u64, Option<bool>);

enum Op {
    Nop,
    End,
    Barrier,
    Branch(Cond),
    /// Two 32-bit sources to a 32-bit result and maybe SCC.
    S32(S32),
    /// The same on 64-bit values (a source or result of one dword is the low half).
    S64(S64),
    /// SCC from two sources.
    Scmp(fn(u64, u64) -> bool),
    /// `s_movk_i32`, `s_cmovk_i32`, `s_addk_i32`, `s_mulk_i32`.
    Sk(u8),
    /// A compare with the 16-bit immediate (sign-extended or not).
    Skcmp(fn(u64, u64) -> bool, bool),
    Cmov,
    /// `s_bitset0/1`: the value the bit gets, and whether the destination has 64 bits.
    BitSet(bool, bool),
    /// EXEC combined with the source: the new mask from (source, EXEC); the destination
    /// gets the old EXEC, or the new one (`wrexec`).
    SaveExec(fn(u64, u64) -> u64, bool),
    GetPc,
    SetPc,
    SetRegImm,
    SetReg,
    GetReg,
    /// `s_load_dword*` (false) and `s_buffer_load_dword*` (true) of this many dwords.
    Smem(bool, u8),
    Valu(V),
    Ds(D),
    Buf(B),
    Unimplemented(&'static str),
}

#[derive(Clone, Copy)]
enum Cond {
    Always,
    Scc(bool),
    VccZero(bool),
    ExecZero(bool),
}

/// What a vector instruction computes. The per-lane kinds take their sources as the
/// instruction's operands in order, after SDWA selection and, for the float kinds, the
/// `abs` and `neg` modifiers; float results get the output modifiers.
enum V {
    I1(fn(u32) -> u32),
    I2(fn(u32, u32) -> u32),
    I3(fn(u32, u32, u32) -> u32),
    /// The same with the destination's old value as the last source.
    I2Acc(fn(u32, u32, u32) -> u32),
    F1(fn(f32) -> f32, u8),
    F2(fn(f32, f32) -> f32, u8),
    F3(fn(f32, f32, f32) -> f32, u8),
    /// The destination's old value is the third source (`v_fmac_f32`).
    F2Acc(fn(f32, f32, f32) -> f32, u8),
    /// A float to an integer result, an integer to a float result.
    FtoI(fn(f32) -> u32),
    ItoF(fn(u32) -> f32),
    /// A float and an integer to a float (`v_ldexp_f32`).
    FI(fn(f32, u32) -> f32),
    CmpI(fn(u32, u32) -> bool),
    CmpF(fn(f32, f32) -> bool),
    Cmp64(fn(u64, u64) -> bool),
    Class,
    Cndmask,
    ReadFirstLane,
    ReadLane,
    WriteLane,
    /// `v_mbcnt_lo_u32_b32` (false), `v_mbcnt_hi_u32_b32` (true).
    Mbcnt(bool),
    /// `v_permlane16_b32` (false), `v_permlanex16_b32` (true).
    PermLane(bool),
    /// Add or subtract with a carry out and maybe in: (subtract, reversed, carry in).
    Carry(bool, bool, bool),
    Shift64(fn(u64, u32) -> u64),
    /// `v_mad_u64_u32` (false), `v_mad_i64_i32` (true).
    Mad64(bool),
    Swap,
    /// `v_movreld_b32` (destination by M0: true), `v_movrels_b32` (source by M0: false).
    MovRel(bool),
    /// 16-bit float operations on one half of each operand: sources, and the function on
    /// their f32 values.
    H1(fn(f32) -> f32, u8),
    H2(fn(f32, f32) -> f32, u8),
    H3(fn(f32, f32, f32) -> f32, u8),
    H2Acc(fn(f32, f32, f32) -> f32, u8),
    /// 16-bit integer operations on halves.
    W2(fn(u32, u32) -> u32),
    CmpH(fn(f32, f32) -> bool),
    CmpW(fn(u32, u32) -> bool, bool),
    CvtF16F32,
    CvtF32F16,
    PackF16,
    /// `v_fma_mix_f32` (0), `v_fma_mixlo_f16` (1), `v_fma_mixhi_f16` (2).
    FmaMix(u8),
    /// Packed 16-bit: the operation on both halves.
    PkF2(fn(f32, f32) -> f32),
    PkF3(fn(f32, f32, f32) -> f32),
    PkI2(fn(u32, u32) -> u32),
    /// `v_dot4_i32_i8`.
    Dot4,
}

enum D {
    /// Dwords per element, two elements (`read2`), offsets times 64 (`st64`).
    Read(u8, bool, bool),
    Write(u8, bool, bool),
    /// Bits (8 or 16), sign-extended, and for the `_d16` forms where the half goes
    /// (1: low half, 2: high half; 0: the whole register).
    ReadNarrow(u8, bool, u8),
    /// Bits, and whether the data's high half is stored (`_d16_hi`).
    WriteNarrow(u8, bool),
    /// The new value from (memory, data); the old one returns if the instruction has a
    /// destination.
    Atomic(fn(u32, u32) -> u32),
    CmpStore,
    Swizzle,
    Bpermute,
}

enum B {
    Load(u8),
    /// Bytes, sign-extended.
    LoadNarrow(u8, bool),
    Store(u8),
    StoreNarrow(u8),
    Atomic(fn(u32, u32) -> u32),
    CmpSwap,
    /// Channels, d16, and the instruction's own format (`tbuffer_*`; else the view's).
    LoadFormat(u8, bool, Option<u8>),
    StoreFormat(u8, bool),
}

struct Code {
    insts: Vec<Inst>,
    by_offset: HashMap<usize, usize>,
    bytes: Vec<u8>,
}

impl Code {
    fn new(program: &NativeProgram, float_forms: u8) -> Result<Code, String> {
        let bytes = program.patched_code();
        let list = gfx10::decode(&bytes).map_err(|e| e.to_string())?;
        let by_offset: HashMap<usize, usize> = list
            .iter()
            .enumerate()
            .map(|(n, i)| (i.offset, n))
            .collect();
        let mut insts = Vec::with_capacity(list.len());
        for i in &list {
            let fields = i.fields(program.wave64);
            let name = i.name().unwrap_or("?");
            let mut op = operation(name, &fields, float_forms);
            let mut target = usize::MAX;
            if let (Op::Branch(_), Fields::Sopp { imm }) = (&op, &fields) {
                let to = i.offset as i64 + 4 * i.words.len() as i64 + 4 * i64::from(*imm as i16);
                match usize::try_from(to).ok().and_then(|t| by_offset.get(&t)) {
                    Some(&t) => target = t,
                    None => op = Op::Unimplemented("a branch to no instruction"),
                }
            }
            insts.push(Inst {
                offset: i.offset,
                name,
                fields,
                op,
                target,
            });
        }
        Ok(Code {
            insts,
            by_offset,
            bytes,
        })
    }
}

/// What the instruction named `name` does, by the executor's kinds.
fn operation(name: &'static str, fields: &Fields, float_forms: u8) -> Op {
    match fields {
        Fields::Sopp { .. } => match name {
            "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_waitcnt_depctr"
            | "s_code_end" | "s_ttracedata" | "s_icache_inv" | "s_incperflevel"
            | "s_decperflevel" | "s_sleep" | "s_wakeup" | "s_sethalt" | "s_setkill"
            | "s_setprio" | "s_denorm_mode" | "s_round_mode" => match name {
                // (the float mode instructions would change results: not no-ops)
                "s_denorm_mode" | "s_round_mode" | "s_sethalt" | "s_setkill" => {
                    Op::Unimplemented("")
                }
                _ => Op::Nop,
            },
            "s_endpgm" | "s_endpgm_saved" => Op::End,
            "s_barrier" => Op::Barrier,
            "s_branch" => Op::Branch(Cond::Always),
            "s_cbranch_scc0" => Op::Branch(Cond::Scc(false)),
            "s_cbranch_scc1" => Op::Branch(Cond::Scc(true)),
            "s_cbranch_vccz" => Op::Branch(Cond::VccZero(true)),
            "s_cbranch_vccnz" => Op::Branch(Cond::VccZero(false)),
            "s_cbranch_execz" => Op::Branch(Cond::ExecZero(true)),
            "s_cbranch_execnz" => Op::Branch(Cond::ExecZero(false)),
            _ => Op::Unimplemented(""),
        },
        Fields::Sop { .. } => scalar_operation(name),
        Fields::Smem { .. } => {
            let (buffer, rest) = match name.strip_prefix("s_buffer_load_dword") {
                Some(rest) => (true, Some(rest)),
                None => (false, name.strip_prefix("s_load_dword")),
            };
            match rest {
                Some("") => Op::Smem(buffer, 1),
                Some("x2") => Op::Smem(buffer, 2),
                Some("x4") => Op::Smem(buffer, 4),
                Some("x8") => Op::Smem(buffer, 8),
                Some("x16") => Op::Smem(buffer, 16),
                _ if matches!(name, "s_gl1_inv" | "s_dcache_inv") => Op::Nop,
                _ => Op::Unimplemented(""),
            }
        }
        Fields::Valu(v) => match name {
            "v_nop" | "v_pipeflush" | "v_clrexcp" => Op::Nop,
            _ => match vector_operation(name, v, float_forms) {
                Some(v) => Op::Valu(v),
                None => Op::Unimplemented(""),
            },
        },
        Fields::Ds { gds: true, .. } => Op::Unimplemented("GDS"),
        Fields::Ds { .. } => match lds_operation(name) {
            Some(d) => Op::Ds(d),
            None => Op::Unimplemented(""),
        },
        Fields::Buffer { lds: true, .. } | Fields::Buffer { tfe: true, .. } => {
            Op::Unimplemented("to LDS or with tfe")
        }
        Fields::Buffer { format, .. } => match buffer_operation(name, *format) {
            Some(b) => b,
            None => Op::Unimplemented(""),
        },
        Fields::Flat { .. } => Op::Unimplemented("memory by address"),
        Fields::Image { .. } => Op::Unimplemented("an image"),
        Fields::Vintrp { .. } | Fields::Exp { .. } => {
            Op::Unimplemented("not a compute instruction")
        }
    }
}

fn nz32(r: u32) -> (u32, Option<bool>) {
    (r, Some(r != 0))
}

fn nz64(r: u64) -> (u64, Option<bool>) {
    (r, Some(r != 0))
}

/// Bits `off..off + width` of `a`, sign-extended when `signed`; a width from 32 up takes
/// every bit there is. A signed field that runs past the top extends from the top bit.
fn bfe32(a: u32, off: u32, width: u32, signed: bool) -> u32 {
    let shifted = if signed {
        ((a as i32) >> off) as u32
    } else {
        a >> off
    };
    if width == 0 {
        0
    } else if width >= 32 {
        shifted
    } else {
        let r = shifted & ((1u32 << width) - 1);
        if signed {
            ((r << (32 - width)) as i32 >> (32 - width)) as u32
        } else {
            r
        }
    }
}

fn bfe64(a: u64, off: u32, width: u32, signed: bool) -> u64 {
    let shifted = if signed {
        ((a as i64) >> off) as u64
    } else {
        a >> off
    };
    if width == 0 {
        0
    } else if width >= 64 {
        shifted
    } else {
        let r = shifted & ((1u64 << width) - 1);
        if signed {
            ((r << (64 - width)) as i64 >> (64 - width)) as u64
        } else {
            r
        }
    }
}

/// Whole-quad mode: every quad of lanes with a bit set gets all four.
fn wqm(a: u64) -> u64 {
    let any = (a | a >> 1 | a >> 2 | a >> 3) & 0x1111_1111_1111_1111;
    any * 15
}

fn scalar_operation(name: &'static str) -> Op {
    let s32 = |f: S32| Op::S32(f);
    let s64 = |f: S64| Op::S64(f);
    match name {
        "s_mov_b32" => s32(|a, _, _| (a, None)),
        "s_mov_b64" => s64(|a, _, _| (a, None)),
        "s_cmov_b32" | "s_cmov_b64" => Op::Cmov,
        "s_add_u32" => s32(|a, b, _| (a.wrapping_add(b), Some(a.checked_add(b).is_none()))),
        "s_sub_u32" => s32(|a, b, _| (a.wrapping_sub(b), Some(b > a))),
        "s_add_i32" => s32(|a, b, _| {
            (
                a.wrapping_add(b),
                Some((a as i32).checked_add(b as i32).is_none()),
            )
        }),
        "s_sub_i32" => s32(|a, b, _| {
            (
                a.wrapping_sub(b),
                Some((a as i32).checked_sub(b as i32).is_none()),
            )
        }),
        "s_addc_u32" => s32(|a, b, c| {
            let t = u64::from(a) + u64::from(b) + u64::from(c);
            (t as u32, Some(t >> 32 != 0))
        }),
        "s_subb_u32" => s32(|a, b, c| {
            (
                a.wrapping_sub(b).wrapping_sub(u32::from(c)),
                Some(u64::from(b) + u64::from(c) > u64::from(a)),
            )
        }),
        "s_min_i32" => s32(|a, b, _| {
            (
                if (a as i32) < (b as i32) { a } else { b },
                Some((a as i32) < (b as i32)),
            )
        }),
        "s_min_u32" => s32(|a, b, _| (a.min(b), Some(a < b))),
        "s_max_i32" => s32(|a, b, _| {
            (
                if (a as i32) > (b as i32) { a } else { b },
                Some((a as i32) > (b as i32)),
            )
        }),
        "s_max_u32" => s32(|a, b, _| (a.max(b), Some(a > b))),
        "s_cselect_b32" => s32(|a, b, c| (if c { a } else { b }, None)),
        "s_cselect_b64" => s64(|a, b, c| (if c { a } else { b }, None)),
        "s_and_b32" => s32(|a, b, _| nz32(a & b)),
        "s_or_b32" => s32(|a, b, _| nz32(a | b)),
        "s_xor_b32" => s32(|a, b, _| nz32(a ^ b)),
        "s_andn2_b32" => s32(|a, b, _| nz32(a & !b)),
        "s_orn2_b32" => s32(|a, b, _| nz32(a | !b)),
        "s_nand_b32" => s32(|a, b, _| nz32(!(a & b))),
        "s_nor_b32" => s32(|a, b, _| nz32(!(a | b))),
        "s_xnor_b32" => s32(|a, b, _| nz32(!(a ^ b))),
        "s_and_b64" => s64(|a, b, _| nz64(a & b)),
        "s_or_b64" => s64(|a, b, _| nz64(a | b)),
        "s_xor_b64" => s64(|a, b, _| nz64(a ^ b)),
        "s_andn2_b64" => s64(|a, b, _| nz64(a & !b)),
        "s_orn2_b64" => s64(|a, b, _| nz64(a | !b)),
        "s_nand_b64" => s64(|a, b, _| nz64(!(a & b))),
        "s_nor_b64" => s64(|a, b, _| nz64(!(a | b))),
        "s_xnor_b64" => s64(|a, b, _| nz64(!(a ^ b))),
        "s_lshl_b32" => s32(|a, b, _| nz32(a << (b & 31))),
        "s_lshr_b32" => s32(|a, b, _| nz32(a >> (b & 31))),
        "s_ashr_i32" => s32(|a, b, _| nz32(((a as i32) >> (b & 31)) as u32)),
        "s_lshl_b64" => s64(|a, b, _| nz64(a << (b & 63))),
        "s_lshr_b64" => s64(|a, b, _| nz64(a >> (b & 63))),
        "s_ashr_i64" => s64(|a, b, _| nz64(((a as i64) >> (b & 63)) as u64)),
        "s_bfm_b32" => s32(|a, b, _| ((((1u64 << (a & 31)) - 1) << (b & 31)) as u32, None)),
        "s_bfm_b64" => s64(|a, b, _| (((1u64 << (a & 63)) - 1) << (b & 63), None)),
        "s_mul_i32" => s32(|a, b, _| (a.wrapping_mul(b), None)),
        "s_mul_hi_u32" => s32(|a, b, _| (((u64::from(a) * u64::from(b)) >> 32) as u32, None)),
        "s_mul_hi_i32" => s32(|a, b, _| {
            (
                ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
                None,
            )
        }),
        "s_bfe_u32" => s32(|a, b, _| nz32(bfe32(a, b & 31, b >> 16 & 0x7F, false))),
        "s_bfe_i32" => s32(|a, b, _| nz32(bfe32(a, b & 31, b >> 16 & 0x7F, true))),
        "s_bfe_u64" => s64(|a, b, _| nz64(bfe64(a, b as u32 & 63, (b >> 16) as u32 & 0x7F, false))),
        "s_bfe_i64" => s64(|a, b, _| nz64(bfe64(a, b as u32 & 63, (b >> 16) as u32 & 0x7F, true))),
        "s_absdiff_i32" => s32(|a, b, _| nz32((a as i32).wrapping_sub(b as i32).unsigned_abs())),
        "s_lshl1_add_u32" => s32(|a, b, _| {
            (
                (a << 1).wrapping_add(b),
                Some((a << 1).checked_add(b).is_none()),
            )
        }),
        "s_lshl2_add_u32" => s32(|a, b, _| {
            (
                (a << 2).wrapping_add(b),
                Some((a << 2).checked_add(b).is_none()),
            )
        }),
        "s_lshl3_add_u32" => s32(|a, b, _| {
            (
                (a << 3).wrapping_add(b),
                Some((a << 3).checked_add(b).is_none()),
            )
        }),
        "s_lshl4_add_u32" => s32(|a, b, _| {
            (
                (a << 4).wrapping_add(b),
                Some((a << 4).checked_add(b).is_none()),
            )
        }),
        "s_not_b32" => s32(|a, _, _| nz32(!a)),
        "s_not_b64" => s64(|a, _, _| nz64(!a)),
        "s_wqm_b32" => s32(|a, _, _| nz32(wqm(u64::from(a)) as u32)),
        "s_wqm_b64" => s64(|a, _, _| nz64(wqm(a))),
        "s_brev_b32" => s32(|a, _, _| (a.reverse_bits(), None)),
        "s_brev_b64" => s64(|a, _, _| (a.reverse_bits(), None)),
        "s_bcnt0_i32_b32" => s32(|a, _, _| nz32(a.count_zeros())),
        "s_bcnt1_i32_b32" => s32(|a, _, _| nz32(a.count_ones())),
        "s_bcnt0_i32_b64" => s64(|a, _, _| nz64(u64::from(a.count_zeros()))),
        "s_bcnt1_i32_b64" => s64(|a, _, _| nz64(u64::from(a.count_ones()))),
        // The first bit from the bottom, -1 when there is none.
        "s_ff0_i32_b32" => s32(|a, _, _| {
            (
                if a == u32::MAX {
                    u32::MAX
                } else {
                    a.trailing_ones()
                },
                None,
            )
        }),
        "s_ff1_i32_b32" => {
            s32(|a, _, _| (if a == 0 { u32::MAX } else { a.trailing_zeros() }, None))
        }
        "s_ff0_i32_b64" => s64(|a, _, _| {
            (
                if a == u64::MAX {
                    u64::MAX
                } else {
                    u64::from(a.trailing_ones())
                },
                None,
            )
        }),
        "s_ff1_i32_b64" => s64(|a, _, _| {
            (
                if a == 0 {
                    u64::MAX
                } else {
                    u64::from(a.trailing_zeros())
                },
                None,
            )
        }),
        // The first bit from the top (for the signed form: the first that differs from the sign).
        "s_flbit_i32_b32" => {
            s32(|a, _, _| (if a == 0 { u32::MAX } else { a.leading_zeros() }, None))
        }
        "s_flbit_i32_b64" => s64(|a, _, _| {
            (
                if a == 0 {
                    u64::MAX
                } else {
                    u64::from(a.leading_zeros())
                },
                None,
            )
        }),
        "s_flbit_i32" => s32(|a, _, _| (ffbh_i32(a), None)),
        "s_sext_i32_i8" => s32(|a, _, _| (a as u8 as i8 as i32 as u32, None)),
        "s_sext_i32_i16" => s32(|a, _, _| (a as u16 as i16 as i32 as u32, None)),
        "s_abs_i32" => s32(|a, _, _| nz32((a as i32).unsigned_abs())),
        "s_bitset0_b32" => Op::BitSet(false, false),
        "s_bitset1_b32" => Op::BitSet(true, false),
        "s_bitset0_b64" => Op::BitSet(false, true),
        "s_bitset1_b64" => Op::BitSet(true, true),
        "s_getpc_b64" => Op::GetPc,
        "s_setpc_b64" => Op::SetPc,
        "s_and_saveexec_b64" | "s_and_saveexec_b32" => Op::SaveExec(|s, e| s & e, false),
        "s_or_saveexec_b64" | "s_or_saveexec_b32" => Op::SaveExec(|s, e| s | e, false),
        "s_xor_saveexec_b64" | "s_xor_saveexec_b32" => Op::SaveExec(|s, e| s ^ e, false),
        "s_andn2_saveexec_b64" | "s_andn2_saveexec_b32" => Op::SaveExec(|s, e| s & !e, false),
        "s_orn2_saveexec_b64" | "s_orn2_saveexec_b32" => Op::SaveExec(|s, e| s | !e, false),
        "s_nand_saveexec_b64" | "s_nand_saveexec_b32" => Op::SaveExec(|s, e| !(s & e), false),
        "s_nor_saveexec_b64" | "s_nor_saveexec_b32" => Op::SaveExec(|s, e| !(s | e), false),
        "s_xnor_saveexec_b64" | "s_xnor_saveexec_b32" => Op::SaveExec(|s, e| !(s ^ e), false),
        "s_andn1_saveexec_b64" | "s_andn1_saveexec_b32" => Op::SaveExec(|s, e| !s & e, false),
        "s_orn1_saveexec_b64" | "s_orn1_saveexec_b32" => Op::SaveExec(|s, e| !s | e, false),
        "s_andn1_wrexec_b64" | "s_andn1_wrexec_b32" => Op::SaveExec(|s, e| !s & e, true),
        "s_andn2_wrexec_b64" | "s_andn2_wrexec_b32" => Op::SaveExec(|s, e| s & !e, true),
        "s_cmp_eq_i32" | "s_cmp_eq_u32" => Op::Scmp(|a, b| a as u32 == b as u32),
        "s_cmp_lg_i32" | "s_cmp_lg_u32" => Op::Scmp(|a, b| a as u32 != b as u32),
        "s_cmp_gt_i32" => Op::Scmp(|a, b| (a as i32) > (b as i32)),
        "s_cmp_ge_i32" => Op::Scmp(|a, b| (a as i32) >= (b as i32)),
        "s_cmp_lt_i32" => Op::Scmp(|a, b| (a as i32) < (b as i32)),
        "s_cmp_le_i32" => Op::Scmp(|a, b| (a as i32) <= (b as i32)),
        "s_cmp_gt_u32" => Op::Scmp(|a, b| (a as u32) > (b as u32)),
        "s_cmp_ge_u32" => Op::Scmp(|a, b| (a as u32) >= (b as u32)),
        "s_cmp_lt_u32" => Op::Scmp(|a, b| (a as u32) < (b as u32)),
        "s_cmp_le_u32" => Op::Scmp(|a, b| (a as u32) <= (b as u32)),
        "s_cmp_eq_u64" => Op::Scmp(|a, b| a == b),
        "s_cmp_lg_u64" => Op::Scmp(|a, b| a != b),
        "s_bitcmp0_b32" => Op::Scmp(|a, b| a >> (b & 31) & 1 == 0),
        "s_bitcmp1_b32" => Op::Scmp(|a, b| a >> (b & 31) & 1 == 1),
        "s_bitcmp0_b64" => Op::Scmp(|a, b| a >> (b & 63) & 1 == 0),
        "s_bitcmp1_b64" => Op::Scmp(|a, b| a >> (b & 63) & 1 == 1),
        "s_movk_i32" => Op::Sk(0),
        "s_cmovk_i32" => Op::Sk(1),
        "s_addk_i32" => Op::Sk(2),
        "s_mulk_i32" => Op::Sk(3),
        "s_cmpk_eq_i32" => Op::Skcmp(|a, b| a as u32 == b as u32, true),
        "s_cmpk_lg_i32" => Op::Skcmp(|a, b| a as u32 != b as u32, true),
        "s_cmpk_gt_i32" => Op::Skcmp(|a, b| (a as i32) > (b as i32), true),
        "s_cmpk_ge_i32" => Op::Skcmp(|a, b| (a as i32) >= (b as i32), true),
        "s_cmpk_lt_i32" => Op::Skcmp(|a, b| (a as i32) < (b as i32), true),
        "s_cmpk_le_i32" => Op::Skcmp(|a, b| (a as i32) <= (b as i32), true),
        "s_cmpk_eq_u32" => Op::Skcmp(|a, b| a as u32 == b as u32, false),
        "s_cmpk_lg_u32" => Op::Skcmp(|a, b| a as u32 != b as u32, false),
        "s_cmpk_gt_u32" => Op::Skcmp(|a, b| (a as u32) > (b as u32), false),
        "s_cmpk_ge_u32" => Op::Skcmp(|a, b| (a as u32) >= (b as u32), false),
        "s_cmpk_lt_u32" => Op::Skcmp(|a, b| (a as u32) < (b as u32), false),
        "s_cmpk_le_u32" => Op::Skcmp(|a, b| (a as u32) <= (b as u32), false),
        "s_setreg_imm32_b32" => Op::SetRegImm,
        "s_setreg_b32" => Op::SetReg,
        "s_getreg_b32" => Op::GetReg,
        "s_version" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt"
        | "s_waitcnt_lgkmcnt" => Op::Nop,
        _ => Op::Unimplemented(""),
    }
}

// ---------------------------------------------------------------------------------------
// Float forms of the console.

fn f16_to_f32(h: u32) -> f32 {
    let (sign, exp, frac) = ((h & 0x8000) << 16, h >> 10 & 0x1F, h & 0x3FF);
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            // A denormal half: normalised, it is an ordinary f32.
            let shift = frac.leading_zeros() - 21;
            sign | (113 - shift) << 23 | (frac << shift & 0x3FF) << 13
        }
        31 => sign | 0x7F80_0000 | frac << 13,
        _ => sign | (exp + 112) << 23 | frac << 13,
    };
    f32::from_bits(bits)
}

/// `f` as a half, rounded to nearest, ties to even (the MODE default); too large: infinity.
fn f32_to_f16(f: f32) -> u32 {
    let bits = f.to_bits();
    let (sign, exp, frac) = (
        bits >> 16 & 0x8000,
        (bits >> 23 & 0xFF) as i32,
        bits & 0x7F_FFFF,
    );
    if exp == 255 {
        // (a NaN keeps its top fraction bits and stays a NaN)
        return sign | 0x7C00 | if frac != 0 { 0x200 | frac >> 13 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // A denormal half: the fraction with its leading one, shifted down.
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let (half, rest) = (m >> shift, m & ((1 << shift) - 1));
        let mid = 1u32 << (shift - 1);
        let up = rest > mid || rest == mid && half & 1 == 1;
        return sign | (half + u32::from(up));
    }
    let (half, rest) = ((e as u32) << 10 | frac >> 13, frac & 0x1FFF);
    let up = rest > 0x1000 || rest == 0x1000 && half & 1 == 1;
    // (a carry out of the fraction goes into the exponent, up to infinity: as it should)
    sign | (half + u32::from(up))
}

/// `f` as a half rounded toward zero: the nearest one, a step back where that rounded away
/// (which also makes the largest finite half of an overflow).
fn f32_to_f16_toward_zero(f: f32) -> u32 {
    let h = f32_to_f16(f);
    if f16_to_f32(h).abs() > f.abs() {
        h - 1
    } else {
        h
    }
}

fn is_denormal(bits: u32) -> bool {
    bits & 0x7F80_0000 == 0 && bits & 0x007F_FFFF != 0
}

/// The maximum (`max`) or minimum of two floats: a NaN loses to a number, -0 orders below +0.
fn max_min(max: bool, a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        let (x, y) = (a.to_bits(), b.to_bits());
        return f32::from_bits(if max { x & y } else { x | y });
    }
    if (a > b) == max { a } else { b }
}

fn fmax(a: f32, b: f32) -> f32 {
    max_min(true, a, b)
}

fn fmin(a: f32, b: f32) -> f32 {
    max_min(false, a, b)
}

/// The median of three; with a NaN among them the minimum of the three, as the hardware gives.
fn med3(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return fmin(fmin(a, b), c);
    }
    fmax(fmin(a, b), fmin(fmax(a, b), c))
}

/// 0 times anything is 0 (`v_mul_legacy_f32`).
fn mul_legacy(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

/// `a - floor(a)`, which never reaches 1.0 on the hardware.
fn fract(a: f32) -> f32 {
    let r = a - a.floor();
    if r >= 1.0 {
        f32::from_bits(0x3F7F_FFFF)
    } else {
        r
    }
}

/// Sine (or cosine) of an angle in turns. Past 256 turns the hardware gives 0 (1).
fn trig(x: f32, cosine: bool) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x.abs() > 256.0 {
        return if cosine { 1.0 } else { 0.0 };
    }
    if x == 0.0 {
        return if cosine { 1.0 } else { x };
    }
    let part = x - x.round_ties_even();
    // Exactly +0 at a half turn (a quarter turn), where the function of the rounded angle is not.
    if part.abs() == if cosine { 0.25 } else { 0.5 } {
        return 0.0;
    }
    let angle = f64::from(part) * std::f64::consts::TAU;
    (if cosine { angle.cos() } else { angle.sin() }) as f32
}

fn rsq(a: f32) -> f32 {
    (1.0 / f64::from(a).sqrt()) as f32
}

fn ldexp(a: f32, e: u32) -> f32 {
    (f64::from(a) * 2f64.powi((e as i32).clamp(-400, 400))) as f32
}

/// The first bit that differs from the sign, counted from the top; -1 for 0 and -1.
fn ffbh_i32(a: u32) -> u32 {
    let x = if (a as i32) < 0 { !a } else { a };
    if x == 0 { u32::MAX } else { x.leading_zeros() }
}

/// Byte `i` of the result is byte `S` of `{a, b}` (`b` the low dword) for selector byte `S`
/// below 8; 8-11 repeat the sign of bytes 1 and 3 of `b`, then of `a`; 12 is 0x00, more 0xFF.
fn perm(a: u32, b: u32, sel: u32) -> u32 {
    let mut r = 0;
    for i in 0..4 {
        let pick = sel >> (8 * i) & 0xFF;
        let byte = match pick {
            0..=3 => b >> (8 * pick) & 0xFF,
            4..=7 => a >> (8 * (pick - 4)) & 0xFF,
            8 => 0xFF * (b >> 15 & 1),
            9 => 0xFF * (b >> 31),
            10 => 0xFF * (a >> 15 & 1),
            11 => 0xFF * (a >> 31),
            12 => 0,
            _ => 0xFF,
        };
        r |= byte << (8 * i);
    }
    r
}

fn sext24(a: u32) -> i64 {
    i64::from((a << 8) as i32 >> 8)
}

fn med3_by<T: Ord + Copy>(a: T, b: T, c: T) -> T {
    a.min(b).max(a.max(b).min(c))
}

/// Four signed bytes of `a` times those of `b`, summed, wrapping.
fn dot4(a: u32, b: u32) -> u32 {
    (0..4).fold(0u32, |sum, i| {
        let (x, y) = ((a >> (8 * i)) as u8 as i8, (b >> (8 * i)) as u8 as i8);
        sum.wrapping_add((i32::from(x) * i32::from(y)) as u32)
    })
}

fn vector_operation(name: &'static str, v: &Valu, float_forms: u8) -> Option<V> {
    // A move or select with float modifiers passes float bits.
    let modified = v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0;
    if let Some(rest) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
        return compare(rest);
    }
    if let Some(rest) = name.strip_prefix("v_pk_") {
        return Some(match rest {
            "add_f16" => V::PkF2(|a, b| a + b),
            "sub_f16" => V::PkF2(|a, b| a - b),
            "mul_f16" => V::PkF2(|a, b| a * b),
            "min_f16" => V::PkF2(fmin),
            "max_f16" => V::PkF2(fmax),
            "fma_f16" => V::PkF3(f32::mul_add),
            "add_u16" | "add_i16" => V::PkI2(|a, b| a.wrapping_add(b)),
            "sub_u16" | "sub_i16" => V::PkI2(|a, b| a.wrapping_sub(b)),
            "mul_lo_u16" => V::PkI2(|a, b| a.wrapping_mul(b)),
            "lshlrev_b16" => V::PkI2(|a, b| b << (a & 15)),
            "lshrrev_b16" => V::PkI2(|a, b| (b & 0xFFFF) >> (a & 15)),
            "ashrrev_i16" => V::PkI2(|a, b| (i32::from(b as u16 as i16) >> (a & 15)) as u32),
            "max_u16" => V::PkI2(|a, b| (a & 0xFFFF).max(b & 0xFFFF)),
            "min_u16" => V::PkI2(|a, b| (a & 0xFFFF).min(b & 0xFFFF)),
            "max_i16" => {
                V::PkI2(|a, b| i32::from(a as u16 as i16).max(i32::from(b as u16 as i16)) as u32)
            }
            "min_i16" => {
                V::PkI2(|a, b| i32::from(a as u16 as i16).min(i32::from(b as u16 as i16)) as u32)
            }
            _ => return None,
        });
    }
    Some(match name {
        "v_mov_b32" if modified => V::F1(|a| a, MOVE),
        "v_mov_b32" => V::I1(|a| a),
        "v_cndmask_b32" => V::Cndmask,
        "v_readfirstlane_b32" => V::ReadFirstLane,
        "v_readlane_b32" => V::ReadLane,
        "v_writelane_b32" => V::WriteLane,
        "v_mbcnt_lo_u32_b32" => V::Mbcnt(false),
        "v_mbcnt_hi_u32_b32" => V::Mbcnt(true),
        "v_permlane16_b32" => V::PermLane(false),
        "v_permlanex16_b32" => V::PermLane(true),
        "v_swap_b32" => V::Swap,
        "v_movreld_b32" => V::MovRel(true),
        "v_movrels_b32" => V::MovRel(false),
        // Integers.
        "v_add_nc_u32" => V::I2(|a, b| a.wrapping_add(b)),
        "v_sub_nc_u32" => V::I2(|a, b| a.wrapping_sub(b)),
        "v_subrev_nc_u32" => V::I2(|a, b| b.wrapping_sub(a)),
        "v_add_nc_i32" if v.clamp => V::I2(|a, b| (a as i32).saturating_add(b as i32) as u32),
        "v_sub_nc_i32" if v.clamp => V::I2(|a, b| (a as i32).saturating_sub(b as i32) as u32),
        "v_add_nc_i32" => V::I2(|a, b| a.wrapping_add(b)),
        "v_sub_nc_i32" => V::I2(|a, b| a.wrapping_sub(b)),
        "v_and_b32" => V::I2(|a, b| a & b),
        "v_or_b32" => V::I2(|a, b| a | b),
        "v_xor_b32" => V::I2(|a, b| a ^ b),
        "v_xnor_b32" => V::I2(|a, b| !(a ^ b)),
        "v_not_b32" => V::I1(|a| !a),
        "v_bfrev_b32" => V::I1(u32::reverse_bits),
        "v_ffbh_u32" => V::I1(|a| if a == 0 { u32::MAX } else { a.leading_zeros() }),
        "v_ffbl_b32" => V::I1(|a| if a == 0 { u32::MAX } else { a.trailing_zeros() }),
        "v_ffbh_i32" => V::I1(ffbh_i32),
        "v_lshlrev_b32" => V::I2(|a, b| b << (a & 31)),
        "v_lshrrev_b32" => V::I2(|a, b| b >> (a & 31)),
        "v_ashrrev_i32" => V::I2(|a, b| ((b as i32) >> (a & 31)) as u32),
        "v_max_i32" => V::I2(|a, b| (a as i32).max(b as i32) as u32),
        "v_min_i32" => V::I2(|a, b| (a as i32).min(b as i32) as u32),
        "v_max_u32" => V::I2(u32::max),
        "v_min_u32" => V::I2(u32::min),
        "v_mul_lo_u32" | "v_mul_lo_i32" => V::I2(u32::wrapping_mul),
        "v_mul_hi_u32" => V::I2(|a, b| ((u64::from(a) * u64::from(b)) >> 32) as u32),
        "v_mul_hi_i32" => V::I2(|a, b| ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32),
        "v_mul_u32_u24" => V::I2(|a, b| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)),
        "v_mul_hi_u32_u24" => {
            V::I2(|a, b| ((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32)
        }
        "v_mul_i32_i24" => V::I2(|a, b| (sext24(a) * sext24(b)) as u32),
        "v_mul_hi_i32_i24" => V::I2(|a, b| ((sext24(a) * sext24(b)) >> 32) as u32),
        "v_bfm_b32" => V::I2(|a, b| (((1u64 << (a & 31)) - 1) << (b & 31)) as u32),
        "v_bcnt_u32_b32" => V::I2(|a, b| a.count_ones().wrapping_add(b)),
        "v_mad_u32_u24" => {
            V::I3(|a, b, c| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c))
        }
        "v_mad_i32_i24" => V::I3(|a, b, c| ((sext24(a) * sext24(b)) as u32).wrapping_add(c)),
        "v_bfe_u32" => V::I3(|a, b, c| bfe32(a, b & 31, c & 31, false)),
        "v_bfe_i32" => V::I3(|a, b, c| bfe32(a, b & 31, c & 31, true)),
        "v_bfi_b32" => V::I3(|a, b, c| a & b | !a & c),
        "v_alignbit_b32" => {
            V::I3(|a, b, c| ((u64::from(a) << 32 | u64::from(b)) >> (c & 31)) as u32)
        }
        "v_alignbyte_b32" => {
            V::I3(|a, b, c| ((u64::from(a) << 32 | u64::from(b)) >> (8 * (c & 3))) as u32)
        }
        "v_min3_i32" => V::I3(|a, b, c| (a as i32).min(b as i32).min(c as i32) as u32),
        "v_max3_i32" => V::I3(|a, b, c| (a as i32).max(b as i32).max(c as i32) as u32),
        "v_med3_i32" => V::I3(|a, b, c| med3_by(a as i32, b as i32, c as i32) as u32),
        "v_min3_u32" => V::I3(|a, b, c| a.min(b).min(c)),
        "v_max3_u32" => V::I3(|a, b, c| a.max(b).max(c)),
        "v_med3_u32" => V::I3(med3_by),
        "v_add3_u32" => V::I3(|a, b, c| a.wrapping_add(b).wrapping_add(c)),
        "v_lshl_or_b32" => V::I3(|a, b, c| a << (b & 31) | c),
        "v_and_or_b32" => V::I3(|a, b, c| a & b | c),
        "v_or3_b32" => V::I3(|a, b, c| a | b | c),
        "v_xor3_b32" => V::I3(|a, b, c| a ^ b ^ c),
        "v_xad_u32" => V::I3(|a, b, c| (a ^ b).wrapping_add(c)),
        "v_lshl_add_u32" => V::I3(|a, b, c| (a << (b & 31)).wrapping_add(c)),
        "v_add_lshl_u32" => V::I3(|a, b, c| a.wrapping_add(b) << (c & 31)),
        "v_perm_b32" => V::I3(perm),
        // The float rounded to nearest even and saturated to a byte, into byte b[1:0] of c.
        "v_cvt_pk_u8_f32" => V::I3(|a, b, c| {
            let x = f32::from_bits(a).round_ties_even().clamp(0.0, 255.0) as u32;
            let sh = 8 * (b & 3);
            c & !(0xFF << sh) | x << sh
        }),
        "v_dot4c_i32_i8" => V::I2Acc(|a, b, acc| acc.wrapping_add(dot4(a, b))),
        "v_dot4_i32_i8" if !v.clamp && v.neg_hi == 0 => V::Dot4,
        "v_add_co_u32" => V::Carry(false, false, false),
        "v_sub_co_u32" => V::Carry(true, false, false),
        "v_subrev_co_u32" => V::Carry(true, true, false),
        "v_add_co_ci_u32" => V::Carry(false, false, true),
        "v_sub_co_ci_u32" => V::Carry(true, false, true),
        "v_subrev_co_ci_u32" => V::Carry(true, true, true),
        "v_lshlrev_b64" => V::Shift64(|x, n| x << (n & 63)),
        "v_lshrrev_b64" => V::Shift64(|x, n| x >> (n & 63)),
        "v_ashrrev_i64" => V::Shift64(|x, n| ((x as i64) >> (n & 63)) as u64),
        "v_mad_u64_u32" => V::Mad64(false),
        "v_mad_i64_i32" => V::Mad64(true),
        // Floats.
        "v_add_f32" => V::F2(|a, b| a + b, ARITH),
        "v_sub_f32" => V::F2(|a, b| a - b, ARITH),
        "v_subrev_f32" => V::F2(|a, b| b - a, ARITH),
        "v_mul_f32" => V::F2(|a, b| a * b, ARITH),
        "v_mul_legacy_f32" => V::F2(mul_legacy, ARITH),
        "v_max_f32" => V::F2(fmax, ARITH),
        "v_min_f32" => V::F2(fmin, ARITH),
        // (the forms a GPU chain may compute instead, when asked for)
        "v_rsq_f32" if float_forms & RSQ_AS_DIVISION != 0 => V::F1(|a| 1.0 / a.sqrt(), RSQ),
        "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" if float_forms & FMA_NOT_FUSED != 0 => {
            V::F3(|a, b, c| a * b + c, FMA)
        }
        "v_fmac_f32" if float_forms & FMA_NOT_FUSED != 0 => V::F2Acc(|a, b, c| a * b + c, FMA),
        "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" if float_forms & MAD_FUSED != 0 => {
            V::F3(f32::mul_add, MAD)
        }
        "v_mac_f32" if float_forms & MAD_FUSED != 0 => V::F2Acc(f32::mul_add, MAD),
        "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => V::F3(f32::mul_add, FMA),
        "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => V::F3(|a, b, c| a * b + c, MAD),
        "v_mad_legacy_f32" => V::F3(|a, b, c| mul_legacy(a, b) + c, MAD),
        "v_fmac_f32" => V::F2Acc(f32::mul_add, FMA),
        "v_mac_f32" => V::F2Acc(|a, b, c| a * b + c, MAD),
        "v_mac_legacy_f32" => V::F2Acc(|a, b, c| mul_legacy(a, b) + c, MAD),
        "v_max3_f32" => V::F3(|a, b, c| fmax(fmax(a, b), c), ARITH),
        "v_min3_f32" => V::F3(|a, b, c| fmin(fmin(a, b), c), ARITH),
        "v_med3_f32" => V::F3(med3, ARITH),
        "v_rcp_f32" | "v_rcp_iflag_f32" => V::F1(|a| 1.0 / a, RCP),
        "v_rsq_f32" => V::F1(rsq, RSQ),
        "v_sqrt_f32" => V::F1(f32::sqrt, SQRT),
        "v_exp_f32" => V::F1(|a| f64::from(a).exp2() as f32, EXP),
        "v_log_f32" => V::F1(|a| f64::from(a).log2() as f32, LOG),
        "v_sin_f32" => V::F1(|a| trig(a, false), TRIG),
        "v_cos_f32" => V::F1(|a| trig(a, true), TRIG),
        "v_fract_f32" => V::F1(fract, ARITH),
        "v_trunc_f32" => V::F1(f32::trunc, ARITH),
        "v_floor_f32" => V::F1(f32::floor, ARITH),
        "v_ceil_f32" => V::F1(f32::ceil, ARITH),
        "v_rndne_f32" => V::F1(f32::round_ties_even, ARITH),
        "v_ldexp_f32" => V::FI(ldexp),
        // Conversions saturate and give 0 for a NaN, as Rust's casts do.
        "v_cvt_i32_f32" => V::FtoI(|a| a as i32 as u32),
        "v_cvt_u32_f32" => V::FtoI(|a| a as u32),
        "v_cvt_rpi_i32_f32" => V::FtoI(|a| (a + 0.5).floor() as i32 as u32),
        "v_cvt_flr_i32_f32" => V::FtoI(|a| a.floor() as i32 as u32),
        "v_cvt_f32_i32" => V::ItoF(|a| a as i32 as f32),
        "v_cvt_f32_u32" => V::ItoF(|a| a as f32),
        "v_cvt_f32_ubyte0" => V::ItoF(|a| (a & 0xFF) as f32),
        "v_cvt_f32_ubyte1" => V::ItoF(|a| (a >> 8 & 0xFF) as f32),
        "v_cvt_f32_ubyte2" => V::ItoF(|a| (a >> 16 & 0xFF) as f32),
        "v_cvt_f32_ubyte3" => V::ItoF(|a| (a >> 24) as f32),
        "v_cvt_off_f32_i4" => V::ItoF(|a| ((a << 28) as i32 >> 28) as f32 * 0.0625),
        // Halves.
        "v_cvt_f16_f32" => V::CvtF16F32,
        "v_cvt_f32_f16" => V::CvtF32F16,
        "v_pack_b32_f16" => V::PackF16,
        "v_fma_mix_f32" => V::FmaMix(0),
        "v_fma_mixlo_f16" => V::FmaMix(1),
        "v_fma_mixhi_f16" => V::FmaMix(2),
        "v_add_f16" => V::H2(|a, b| a + b, ARITH),
        "v_sub_f16" => V::H2(|a, b| a - b, ARITH),
        "v_subrev_f16" => V::H2(|a, b| b - a, ARITH),
        "v_mul_f16" => V::H2(|a, b| a * b, ARITH),
        "v_max_f16" => V::H2(fmax, ARITH),
        "v_min_f16" => V::H2(fmin, ARITH),
        "v_fma_f16" => V::H3(f32::mul_add, FMA),
        "v_mad_f16" => V::H3(f32::mul_add, MAD),
        "v_fmac_f16" => V::H2Acc(f32::mul_add, FMA),
        "v_mac_f16" => V::H2Acc(f32::mul_add, MAD),
        "v_max3_f16" => V::H3(|a, b, c| fmax(fmax(a, b), c), ARITH),
        "v_min3_f16" => V::H3(|a, b, c| fmin(fmin(a, b), c), ARITH),
        "v_med3_f16" => V::H3(med3, ARITH),
        "v_rcp_f16" => V::H1(|a| 1.0 / a, RCP),
        "v_sqrt_f16" => V::H1(f32::sqrt, SQRT),
        "v_rsq_f16" => V::H1(rsq, RSQ),
        "v_exp_f16" => V::H1(|a| f64::from(a).exp2() as f32, EXP),
        "v_log_f16" => V::H1(|a| f64::from(a).log2() as f32, LOG),
        "v_sin_f16" => V::H1(|a| trig(a, false), TRIG),
        "v_cos_f16" => V::H1(|a| trig(a, true), TRIG),
        "v_trunc_f16" => V::H1(f32::trunc, ARITH),
        "v_floor_f16" => V::H1(f32::floor, ARITH),
        "v_ceil_f16" => V::H1(f32::ceil, ARITH),
        "v_rndne_f16" => V::H1(f32::round_ties_even, ARITH),
        // (any half in (-2^-11, 0) would round to 1.0: the largest half below it instead)
        "v_fract_f16" => V::H1(
            |a| {
                if a - a.floor() >= 1.0 - 1.0 / 4096.0 {
                    1.0 - 1.0 / 2048.0
                } else {
                    a - a.floor()
                }
            },
            ARITH,
        ),
        "v_add_nc_u16" => V::W2(|a, b| a.wrapping_add(b)),
        "v_sub_nc_u16" => V::W2(|a, b| a.wrapping_sub(b)),
        "v_subrev_nc_u16" => V::W2(|a, b| b.wrapping_sub(a)),
        "v_mul_lo_u16" => V::W2(|a, b| a.wrapping_mul(b)),
        "v_lshlrev_b16" => V::W2(|a, b| b << (a & 15)),
        "v_lshrrev_b16" => V::W2(|a, b| b >> (a & 15)),
        "v_ashrrev_i16" => V::W2(|a, b| (i32::from(b as u16 as i16) >> (a & 15)) as u32),
        "v_max_u16" => V::W2(u32::max),
        "v_min_u16" => V::W2(u32::min),
        "v_max_i16" => {
            V::W2(|a, b| i32::from(a as u16 as i16).max(i32::from(b as u16 as i16)) as u32)
        }
        "v_min_i16" => {
            V::W2(|a, b| i32::from(a as u16 as i16).min(i32::from(b as u16 as i16)) as u32)
        }
        _ => return None,
    })
}

/// The compare named by what follows `v_cmp_` (`lt_f32`, `class_f32`, `ne_u64`...).
fn compare(rest: &str) -> Option<V> {
    let (op, ty) = rest.rsplit_once('_')?;
    let float: Option<fn(f32, f32) -> bool> = match op {
        "f" => Some(|_, _| false),
        "lt" => Some(|a, b| a < b),
        "eq" => Some(|a, b| a == b),
        "le" => Some(|a, b| a <= b),
        "gt" => Some(|a, b| a > b),
        "lg" => Some(|a, b| a < b || a > b),
        "ge" => Some(|a, b| a >= b),
        "o" => Some(|a, b| !a.is_nan() && !b.is_nan()),
        "u" => Some(|a, b| a.is_nan() || b.is_nan()),
        "nge" => Some(|a, b| !(a >= b)),
        "nlg" => Some(|a, b| !(a < b || a > b)),
        "ngt" => Some(|a, b| !(a > b)),
        "nle" => Some(|a, b| !(a <= b)),
        "neq" => Some(|a, b| a != b),
        "nlt" => Some(|a, b| !(a < b)),
        "tru" => Some(|_, _| true),
        _ => None,
    };
    let unsigned: Option<fn(u64, u64) -> bool> = match op {
        "f" => Some(|_, _| false),
        "lt" => Some(|a, b| a < b),
        "eq" => Some(|a, b| a == b),
        "le" => Some(|a, b| a <= b),
        "gt" => Some(|a, b| a > b),
        "ne" | "lg" => Some(|a, b| a != b),
        "ge" => Some(|a, b| a >= b),
        "t" | "tru" => Some(|_, _| true),
        _ => None,
    };
    let signed: Option<fn(u64, u64) -> bool> = match op {
        "lt" => Some(|a, b| (a as i64) < (b as i64)),
        "le" => Some(|a, b| (a as i64) <= (b as i64)),
        "gt" => Some(|a, b| (a as i64) > (b as i64)),
        "ge" => Some(|a, b| (a as i64) >= (b as i64)),
        _ => unsigned,
    };
    let u32s: Option<fn(u32, u32) -> bool> = match op {
        "f" => Some(|_, _| false),
        "lt" => Some(|a, b| a < b),
        "eq" => Some(|a, b| a == b),
        "le" => Some(|a, b| a <= b),
        "gt" => Some(|a, b| a > b),
        "ne" | "lg" => Some(|a, b| a != b),
        "ge" => Some(|a, b| a >= b),
        "t" | "tru" => Some(|_, _| true),
        _ => None,
    };
    let i32s: Option<fn(u32, u32) -> bool> = match op {
        "lt" => Some(|a, b| (a as i32) < (b as i32)),
        "le" => Some(|a, b| (a as i32) <= (b as i32)),
        "gt" => Some(|a, b| (a as i32) > (b as i32)),
        "ge" => Some(|a, b| (a as i32) >= (b as i32)),
        _ => u32s,
    };
    match ty {
        "f32" if op == "class" => Some(V::Class),
        "f32" => float.map(V::CmpF),
        "f16" if op != "class" => float.map(V::CmpH),
        "u32" => u32s.map(V::CmpI),
        "i32" => i32s.map(V::CmpI),
        "u64" => unsigned.map(V::Cmp64),
        "i64" => signed.map(V::Cmp64),
        // (halves compare as numbers once extended: the flag says sign-extended)
        "u16" => u32s.map(|f| V::CmpW(f, false)),
        "i16" => i32s.map(|f| V::CmpW(f, true)),
        _ => None,
    }
}

fn lds_operation(name: &'static str) -> Option<D> {
    let st64 = name.contains("st64");
    let width = |n: &str| match n.rsplit('_').next() {
        Some("b64") => Some(2),
        Some("b96") => Some(3),
        Some("b128") => Some(4),
        Some("b32") => Some(1),
        _ => None,
    };
    Some(match name {
        "ds_nop" => return None,
        "ds_swizzle_b32" => D::Swizzle,
        "ds_bpermute_b32" => D::Bpermute,
        "ds_read_u8" => D::ReadNarrow(8, false, 0),
        "ds_read_i8" => D::ReadNarrow(8, true, 0),
        "ds_read_u16" => D::ReadNarrow(16, false, 0),
        "ds_read_i16" => D::ReadNarrow(16, true, 0),
        "ds_read_u8_d16" => D::ReadNarrow(8, false, 1),
        "ds_read_i8_d16" => D::ReadNarrow(8, true, 1),
        "ds_read_u16_d16" => D::ReadNarrow(16, false, 1),
        "ds_read_u8_d16_hi" => D::ReadNarrow(8, false, 2),
        "ds_read_i8_d16_hi" => D::ReadNarrow(8, true, 2),
        "ds_read_u16_d16_hi" => D::ReadNarrow(16, false, 2),
        "ds_write_b8" => D::WriteNarrow(8, false),
        "ds_write_b16" => D::WriteNarrow(16, false),
        "ds_write_b8_d16_hi" => D::WriteNarrow(8, true),
        "ds_write_b16_d16_hi" => D::WriteNarrow(16, true),
        "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
            D::Read(width(name)?, false, false)
        }
        "ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64" => {
            D::Read(width(name)?, true, st64)
        }
        "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" => {
            D::Write(width(name)?, false, false)
        }
        "ds_write2_b32" | "ds_write2_b64" | "ds_write2st64_b32" | "ds_write2st64_b64" => {
            D::Write(width(name)?, true, st64)
        }
        "ds_cmpst_b32" | "ds_cmpst_rtn_b32" => D::CmpStore,
        _ => D::Atomic(atomic(
            name.strip_prefix("ds_")?.replace("_rtn", "").as_str(),
        )?),
    })
}

/// The new value of an atomic from (memory, data), by the operation's name without its
/// `ds_` or `buffer_atomic_` prefix.
fn atomic(op: &str) -> Option<fn(u32, u32) -> u32> {
    Some(match op {
        "add_u32" | "add" => |m, d| m.wrapping_add(d),
        "sub_u32" | "sub" => |m, d| m.wrapping_sub(d),
        "rsub_u32" => |m, d| d.wrapping_sub(m),
        "inc_u32" | "inc" => |m, d| if m >= d { 0 } else { m + 1 },
        "dec_u32" | "dec" => |m, d| if m == 0 || m > d { d } else { m - 1 },
        "min_i32" | "smin" => |m, d| (m as i32).min(d as i32) as u32,
        "max_i32" | "smax" => |m, d| (m as i32).max(d as i32) as u32,
        "min_u32" | "umin" => u32::min,
        "max_u32" | "umax" => u32::max,
        "and_b32" | "and" => |m, d| m & d,
        "or_b32" | "or" => |m, d| m | d,
        "xor_b32" | "xor" => |m, d| m ^ d,
        "wrxchg_b32" | "swap" => |_, d| d,
        _ => return None,
    })
}

fn buffer_operation(name: &'static str, format: Option<u8>) -> Option<Op> {
    if matches!(name, "buffer_gl0_inv" | "buffer_gl1_inv") {
        // No console buffer cache to invalidate here.
        return Some(Op::Nop);
    }
    let channels = |rest: &str| match rest {
        "x" => Some(1),
        "xy" => Some(2),
        "xyz" => Some(3),
        "xyzw" => Some(4),
        _ => None,
    };
    let dwords = |rest: &str| match rest {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    };
    let b = if let Some(rest) = name.strip_prefix("tbuffer_load_format_") {
        match rest.strip_prefix("d16_") {
            Some(rest) => B::LoadFormat(channels(rest)?, true, Some(format?)),
            None => B::LoadFormat(channels(rest)?, false, Some(format?)),
        }
    } else if format.is_some() {
        return None;
    } else if let Some(rest) = name.strip_prefix("buffer_load_format_") {
        match rest.strip_prefix("d16_") {
            Some(rest) => B::LoadFormat(channels(rest)?, true, None),
            None => B::LoadFormat(channels(rest)?, false, None),
        }
    } else if let Some(rest) = name.strip_prefix("buffer_store_format_") {
        match rest.strip_prefix("d16_") {
            Some(rest) => B::StoreFormat(channels(rest)?, true),
            None => B::StoreFormat(channels(rest)?, false),
        }
    } else if let Some(rest) = name.strip_prefix("buffer_atomic_") {
        match rest {
            "cmpswap" => B::CmpSwap,
            _ => B::Atomic(atomic(rest)?),
        }
    } else {
        match name {
            "buffer_load_ubyte" => B::LoadNarrow(1, false),
            "buffer_load_sbyte" => B::LoadNarrow(1, true),
            "buffer_load_ushort" => B::LoadNarrow(2, false),
            "buffer_load_sshort" => B::LoadNarrow(2, true),
            "buffer_store_byte" => B::StoreNarrow(1),
            "buffer_store_short" => B::StoreNarrow(2),
            _ => match name.strip_prefix("buffer_load_") {
                Some(rest) => B::Load(dwords(rest)?),
                None => B::Store(dwords(name.strip_prefix("buffer_store_")?)?),
            },
        }
    };
    Some(Op::Buf(b))
}

// ---------------------------------------------------------------------------------------
// Typed buffers.

#[derive(Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A typed element: channels of equal width from the lowest bits up.
#[derive(Clone, Copy)]
struct PixelFormat {
    channels: u32,
    bits: u32,
    numeric: Numeric,
}

/// The MTLPixelFormat numbers the executor converts: one to four channels of 8, 16 or 32
/// bits (R, RG, RGBA; unorm, snorm, uint, sint, float where Metal has them).
fn pixel_format(format: u32) -> Option<PixelFormat> {
    use Numeric::*;
    let (channels, bits, numeric) = match format {
        10 => (1, 8, Unorm),
        12 => (1, 8, Snorm),
        13 => (1, 8, Uint),
        14 => (1, 8, Sint),
        20 => (1, 16, Unorm),
        22 => (1, 16, Snorm),
        23 => (1, 16, Uint),
        24 => (1, 16, Sint),
        25 => (1, 16, Float),
        30 => (2, 8, Unorm),
        32 => (2, 8, Snorm),
        33 => (2, 8, Uint),
        34 => (2, 8, Sint),
        53 => (1, 32, Uint),
        54 => (1, 32, Sint),
        55 => (1, 32, Float),
        60 => (2, 16, Unorm),
        62 => (2, 16, Snorm),
        63 => (2, 16, Uint),
        64 => (2, 16, Sint),
        65 => (2, 16, Float),
        70 => (4, 8, Unorm),
        72 => (4, 8, Snorm),
        73 => (4, 8, Uint),
        74 => (4, 8, Sint),
        103 => (2, 32, Uint),
        104 => (2, 32, Sint),
        105 => (2, 32, Float),
        110 => (4, 16, Unorm),
        112 => (4, 16, Snorm),
        113 => (4, 16, Uint),
        114 => (4, 16, Sint),
        115 => (4, 16, Float),
        123 => (4, 32, Uint),
        124 => (4, 32, Sint),
        125 => (4, 32, Float),
        _ => return None,
    };
    Some(PixelFormat {
        channels,
        bits,
        numeric,
    })
}

/// A GFX10 buffer format number (what `tbuffer_load_format_*` carries): the channel widths
/// from the lowest bits up and how they convert. Numbered in families (`8`, `16`, `8_8`,
/// `32`...), each with its numeric formats in the order unorm, snorm, uscaled, sscaled,
/// uint, sint, float (LLVM's `UfmtGFX10`; the translator's `buffer_format` has the same table).
fn gfx10_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// A channel's `width` bits as the 32 bits a typed load puts in a VGPR.
fn channel_in(field: u32, width: u32, numeric: Numeric) -> u32 {
    let signed = if width == 32 {
        field as i32
    } else {
        (field << (32 - width)) as i32 >> (32 - width)
    };
    match numeric {
        Numeric::Uint => field,
        Numeric::Sint => signed as u32,
        Numeric::Uscaled => (field as f32).to_bits(),
        Numeric::Sscaled => (signed as f32).to_bits(),
        // The float nearest to code / (2^width - 1): the ends are exactly 0 and 1.
        Numeric::Unorm => ((f64::from(field) / ((1u64 << width) - 1) as f64) as f32).to_bits(),
        // The two lowest codes are both -1.
        Numeric::Snorm => {
            ((f64::from(signed) / ((1u64 << (width - 1)) - 1) as f64).max(-1.0) as f32).to_bits()
        }
        Numeric::Float if width == 32 => field,
        // (the 11- and 10-bit floats are a half's exponent and the top of its fraction)
        Numeric::Float => f16_to_f32(field << (if width == 16 { 0 } else { 15 - width })).to_bits(),
    }
}

/// The `width` bits a typed store writes for a channel's 32 bits.
fn channel_out(value: u32, width: u32, numeric: Numeric) -> u32 {
    let f = f32::from_bits(value);
    let top = if width == 32 {
        u32::MAX
    } else {
        (1 << width) - 1
    };
    match numeric {
        // Integers saturate to the channel (D3D's rule for narrower integer targets).
        Numeric::Uint => value.min(top),
        Numeric::Sint => {
            let (low, high) = (-(1i64 << (width - 1)), (1i64 << (width - 1)) - 1);
            (i64::from(value as i32).clamp(low, high) as u32) & top
        }
        // D3D's float to normalised integer: NaN is 0, clamped, scaled, plus a half, truncated.
        Numeric::Unorm => {
            let c = if f.is_nan() {
                0.0
            } else {
                f64::from(f).clamp(0.0, 1.0)
            };
            (c * f64::from(top) + 0.5) as u32
        }
        Numeric::Snorm => {
            let scale = ((1u64 << (width - 1)) - 1) as f64;
            let c = if f.is_nan() {
                0.0
            } else {
                f64::from(f).clamp(-1.0, 1.0) * scale
            };
            ((if c >= 0.0 { c + 0.5 } else { c - 0.5 }) as i64 as u32) & top
        }
        Numeric::Uscaled => (f as u32).min(top),
        Numeric::Sscaled => (f as i32 as u32) & top,
        Numeric::Float if width == 32 => value,
        Numeric::Float => f32_to_f16(f),
    }
}

// ---------------------------------------------------------------------------------------
// The machine.

struct Wave {
    /// By operand code: s0-s105, VCC, ttmp, M0, null, EXEC.
    s: [u32; 128],
    v: Vec<[u32; 64]>,
    scc: bool,
    pc: usize,
    done: bool,
    /// The wave's index in its group, and the group's among the dispatch's.
    index: u32,
    group: u32,
    /// At a barrier, until the group's other waves are there too.
    waiting: bool,
    /// Hardware registers by `s_setreg` id (1: MODE).
    hw: [u32; 64],
}

impl Wave {
    fn new(index: u32, group: u32, float_mode: u8) -> Wave {
        let mut hw = [0; 64];
        hw[1] = u32::from(float_mode);
        Wave {
            s: [0; 128],
            v: vec![[0; 64]; SCRATCH + 1],
            scc: false,
            pc: 0,
            done: false,
            index,
            group,
            waiting: false,
            hw,
        }
    }

    fn mask(&self, code: usize) -> u64 {
        u64::from(self.s[code]) | u64::from(self.s[code + 1]) << 32
    }

    fn set_mask(&mut self, code: usize, mask: u64, wave64: bool) {
        self.s[code] = mask as u32;
        if wave64 {
            self.s[code + 1] = (mask >> 32) as u32;
        }
    }

    /// 32-bit denormals are flushed on the way in (MODE bits 4-5: 0 and 2).
    fn flush_in(&self) -> bool {
        self.hw[1] >> 4 & 1 == 0
    }

    /// 32-bit denormals are flushed on the way out (MODE bits 4-5: 0 and 1).
    fn flush_out(&self) -> bool {
        self.hw[1] >> 5 & 1 == 0
    }
}

/// The 32-bit value of an inline constant operand that is a number.
fn inline(code: u8) -> Option<u32> {
    Some(match code {
        128..=192 => u32::from(code) - 128,
        193..=208 => (192 - i32::from(code)) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        248 => 0x3E22_F983,
        _ => return None,
    })
}

/// The same for a 16-bit float operation: the half in the low bits.
fn inline_f16(code: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(code - 240)]
}

/// A vector instruction's source, resolved once per execution.
#[derive(Clone, Copy)]
enum Src {
    /// A VGPR: each lane its own.
    V(usize),
    /// The same for every lane.
    K(u32),
}

/// Bits `sel` (0-3 a byte, 4-5 a word, 6 all) of `x`, zero- or sign-extended.
fn select_bits(x: u32, sel: u8, sext: bool) -> u32 {
    if sel >= 6 {
        return x;
    }
    let (width, at) = if sel < 4 {
        (8, 8 * u32::from(sel))
    } else {
        (16, 16 * u32::from(sel - 4))
    };
    let t = x << (32 - width - at);
    if sext {
        ((t as i32) >> (32 - width)) as u32
    } else {
        t >> (32 - width)
    }
}

struct Machine<'a> {
    code: &'a Code,
    lanes: usize,
    /// The mask of all lanes.
    all: u64,
    binding: &'a mut Binding,
    /// The LDS of each group that is running (one, unless all step together), and which
    /// of them the wave being run has.
    lds: Vec<Vec<u8>>,
    slot: usize,
    report: Report,
    options: Options,
    families: [u64; FAMILIES.len()],
    /// The offset of the instruction being run.
    at: usize,
    /// The last store at each byte this dispatch: (resource, byte) to (thread, value).
    writers: HashMap<(u32, u64), (u32, u32)>,
    /// The number of the group's first thread among the dispatch's.
    thread_base: u32,
    budget: u64,
}

/// A buffer access resolved to its resource: `None` when the view names none.
struct Target {
    resource: Option<usize>,
    /// The view's first byte in the resource (0 unless a program moved the address).
    base: u64,
    stride: u32,
}

impl Machine<'_> {
    fn exec(&self, w: &Wave) -> u64 {
        w.mask(EXEC) & self.all
    }

    /// A scalar operand as up to 64 bits: a register (pair), an inline constant
    /// (sign-extended) or the literal (zero-extended).
    fn scalar(&self, w: &Wave, op: &Operand) -> Result<u64, String> {
        Ok(match *op {
            Operand::Scalar {
                code: gfx10::NULL, ..
            } => 0,
            Operand::Scalar { code, dwords: 1 } => u64::from(w.s[usize::from(code)]),
            Operand::Scalar { code, .. } => w.mask(usize::from(code)),
            Operand::Literal(x) => u64::from(x),
            Operand::Const(251) => u64::from(w.mask(VCC) & self.all == 0),
            Operand::Const(252) => u64::from(self.exec(w) == 0),
            Operand::Const(253) => u64::from(w.scc),
            Operand::Const(c) => match inline(c) {
                Some(x) if (128..=208).contains(&c) => i64::from(x as i32) as u64,
                Some(x) => u64::from(x),
                None => {
                    return Err(format!(
                        "operand code {c}, which the executor does not read"
                    ));
                }
            },
            Operand::Vector { .. } | Operand::Attr { .. } => {
                return Err("a vector operand where a scalar one belongs".to_owned());
            }
        })
    }

    fn set_scalar(&self, w: &mut Wave, op: &Operand, value: u64) {
        if let Operand::Scalar { code, dwords } = *op
            && code != gfx10::NULL
        {
            w.s[usize::from(code)] = value as u32;
            if dwords > 1 {
                w.s[usize::from(code) + 1] = (value >> 32) as u32;
            }
        }
    }

    /// A vector instruction's source `k`: its VGPR or the value every lane reads.
    fn source(&self, w: &Wave, v: &Valu, k: usize, half: bool) -> Result<Src, String> {
        Ok(match v.src.get(k) {
            Some(&Operand::Vector { reg, .. }) => Src::V(usize::from(reg)),
            Some(&Operand::Const(c @ 240..=248)) if half => Src::K(inline_f16(c)),
            Some(op) => Src::K(self.scalar(w, op)? as u32),
            None => return Err("a missing operand".to_owned()),
        })
    }

    /// Runs `w` to its next barrier or its end, or for `steps` instructions.
    fn run(&mut self, w: &mut Wave, steps: u64) -> Result<(), String> {
        let code = self.code;
        for _ in 0..steps {
            let Some(inst) = code.insts.get(w.pc) else {
                return Err("the program runs past its last instruction".to_owned());
            };
            if self.budget == 0 {
                return Err(format!(
                    "no end within {} instructions (at {:#x})",
                    self.options.max_instructions, inst.offset
                ));
            }
            self.budget -= 1;
            self.report.instructions += 1;
            self.at = inst.offset;
            w.pc += 1;
            let failed = |e: String| format!("{} at {:#x}: {e}", inst.name, inst.offset);
            match &inst.op {
                Op::Nop => {}
                Op::End => {
                    w.done = true;
                    return Ok(());
                }
                Op::Barrier => {
                    w.waiting = true;
                    return Ok(());
                }
                Op::Branch(cond) => {
                    let taken = match *cond {
                        Cond::Always => true,
                        Cond::Scc(set) => w.scc == set,
                        Cond::VccZero(zero) => (w.mask(VCC) & self.all == 0) == zero,
                        Cond::ExecZero(zero) => (self.exec(w) == 0) == zero,
                    };
                    if taken {
                        w.pc = inst.target;
                    }
                }
                Op::Unimplemented(why) => {
                    let why = if why.is_empty() {
                        String::new()
                    } else {
                        format!(" ({why})")
                    };
                    return Err(format!(
                        "{}{why} at {:#x} is not implemented",
                        inst.name, inst.offset
                    ));
                }
                Op::Valu(op) => {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    self.valu(w, v, op).map_err(failed)?;
                }
                Op::Ds(op) => self.ds(w, inst, op).map_err(failed)?,
                Op::Buf(op) => self.buffer(w, inst, op).map_err(failed)?,
                Op::Smem(buffer, count) => self.smem(w, inst, *buffer, *count).map_err(failed)?,
                _ => self.sop(w, inst).map_err(failed)?,
            }
        }
        Ok(())
    }

    fn sop(&mut self, w: &mut Wave, inst: &Inst) -> Result<(), String> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let read = |m: &Self, w: &Wave, k: usize| match src.get(k) {
            Some(op) => m.scalar(w, op),
            None => Ok(0),
        };
        let imm = imm.unwrap_or(0);
        match &inst.op {
            Op::S32(f) => {
                let (r, scc) = f(read(self, w, 0)? as u32, read(self, w, 1)? as u32, w.scc);
                if let Some(d) = dst {
                    self.set_scalar(w, d, u64::from(r));
                }
                w.scc = scc.unwrap_or(w.scc);
            }
            Op::S64(f) => {
                let (r, scc) = f(read(self, w, 0)?, read(self, w, 1)?, w.scc);
                if let Some(d) = dst {
                    self.set_scalar(w, d, r);
                }
                w.scc = scc.unwrap_or(w.scc);
            }
            Op::Scmp(f) => w.scc = f(read(self, w, 0)?, read(self, w, 1)?),
            Op::Cmov => {
                if w.scc
                    && let Some(d) = dst
                {
                    let x = read(self, w, 0)?;
                    self.set_scalar(w, d, x);
                }
            }
            Op::BitSet(value, wide) => {
                let d = dst.as_ref().ok_or("no destination")?;
                let bit = read(self, w, 0)? & if *wide { 63 } else { 31 };
                let old = self.scalar(w, d)?;
                self.set_scalar(
                    w,
                    d,
                    if *value {
                        old | 1 << bit
                    } else {
                        old & !(1 << bit)
                    },
                );
            }
            Op::SaveExec(f, new) => {
                let wide = inst.name.ends_with("_b64");
                let width = if wide { u64::MAX } else { 0xFFFF_FFFF };
                let old = w.mask(EXEC) & width;
                let exec = f(read(self, w, 0)?, old) & width & self.all;
                w.set_mask(EXEC, exec, wide);
                if let Some(d) = dst {
                    self.set_scalar(w, d, if *new { exec } else { old });
                }
                w.scc = exec != 0;
            }
            Op::Sk(kind) => {
                let d = dst.as_ref().ok_or("no destination")?;
                let k = i32::from(imm as i16);
                let old = self.scalar(w, d)? as i32;
                match kind {
                    0 => self.set_scalar(w, d, u64::from(k as u32)),
                    1 => {
                        if w.scc {
                            self.set_scalar(w, d, u64::from(k as u32));
                        }
                    }
                    2 => {
                        self.set_scalar(w, d, u64::from(old.wrapping_add(k) as u32));
                        w.scc = old.checked_add(k).is_none();
                    }
                    _ => self.set_scalar(w, d, u64::from(old.wrapping_mul(k) as u32)),
                }
            }
            Op::Skcmp(f, signed) => {
                let k = if *signed {
                    i64::from(imm as i16) as u64
                } else {
                    u64::from(imm)
                };
                w.scc = f(read(self, w, 0)?, k);
            }
            Op::GetPc => {
                // The address of the next instruction.
                let d = dst.as_ref().ok_or("no destination")?;
                self.set_scalar(w, d, CODE_BASE + inst.offset as u64 + 4);
            }
            Op::SetPc => {
                let to = read(self, w, 0)?.wrapping_sub(CODE_BASE);
                w.pc = *usize::try_from(to)
                    .ok()
                    .and_then(|t| self.code.by_offset.get(&t))
                    .ok_or("a jump to no instruction")?;
            }
            Op::SetRegImm | Op::SetReg | Op::GetReg => {
                let (id, offset, size) = (
                    usize::from(imm & 0x3F),
                    u32::from(imm >> 6 & 0x1F),
                    u32::from(imm >> 11 & 0x1F) + 1,
                );
                let field = (if size == 32 {
                    u32::MAX
                } else {
                    (1 << size) - 1
                }) << offset;
                if let Op::GetReg = inst.op {
                    let d = dst.as_ref().ok_or("no destination")?;
                    self.set_scalar(w, d, u64::from((w.hw[id] & field) >> offset));
                    return Ok(());
                }
                let value = match (&inst.op, src.first()) {
                    (Op::SetRegImm, Some(Operand::Literal(x))) => *x,
                    (Op::SetReg, Some(op)) => self.scalar(w, op)? as u32,
                    _ => return Err("no value".to_owned()),
                };
                w.hw[id] = w.hw[id] & !field | value << offset & field;
                // MODE's rounding of 32-bit floats (bits 0-1): only to nearest is computed here.
                if id == 1 && w.hw[1] & 3 != 0 {
                    return Err("a float rounding mode other than to nearest".to_owned());
                }
            }
            _ => unreachable!("not a scalar operation"),
        }
        Ok(())
    }

    /// The dword at `address` of what scalar loads read: a descriptor table entry's
    /// synthetic descriptor, or the program's own code (its constant tables).
    fn heap_dword(&mut self, address: u64) -> u32 {
        if address >= CODE_BASE {
            let at = (address - CODE_BASE) as usize;
            return match self.code.bytes.get(at..at + 4) {
                Some(b) => u32::from_le_bytes(b.try_into().expect("4 bytes")),
                None => 0,
            };
        }
        let Some(view) = self.binding.views.get(&(address & !31)) else {
            let at = address & !31;
            if self.report.unmapped_views.len() < 8 && !self.report.unmapped_views.contains(&at) {
                self.report.unmapped_views.push(at);
            }
            return 0;
        };
        let len = self
            .binding
            .resources
            .get(view.resource)
            .map_or(0, |r| r.bytes.len() as u64);
        let base = Binding::address(view.resource);
        match (address & 31) / 4 {
            0 => base as u32,
            1 => (base >> 32) as u32 & 0xFFFF | (view.stride & 0x3FFF) << 16,
            // The record count: bytes over the stride.
            2 => (len / u64::from(view.stride.max(1))) as u32,
            // What the title's own code puts there when it builds a buffer descriptor around a
            // root view (identity swizzle, the 32-bit format, range checks by record).
            3 => 0x1101_4FAC,
            _ => 0,
        }
    }

    fn smem(&mut self, w: &mut Wave, inst: &Inst, buffer: bool, count: u8) -> Result<(), String> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err("operands the executor does not read".to_owned());
        };
        let extra = (*offset as i64 as u64).wrapping_add(self.scalar(w, soffset)?);
        if !buffer {
            let address = self.scalar(w, base)?.wrapping_add(extra) & !3;
            for k in 0..u64::from(count) {
                w.s[usize::from(*code) + k as usize] = self.heap_dword(address + 4 * k);
            }
            return Ok(());
        }
        // A constant buffer (or any view) read through its descriptor, range checked.
        let Operand::Scalar { code: rsrc, .. } = *base else {
            unreachable!()
        };
        let target = self.target(w, usize::from(rsrc));
        for k in 0..u32::from(count) {
            // (scalar loads read whole dwords: the low two bits of the address are not used)
            let byte =
                (target.base.wrapping_add(extra & 0xFFFF_FFFF) & !3).wrapping_add(u64::from(4 * k));
            w.s[usize::from(*code) + k as usize] = self.load(&target, byte, 4, u32::MAX);
        }
        Ok(())
    }

    /// The resource the buffer descriptor in the four SGPRs from `code` names.
    fn target(&mut self, w: &Wave, code: usize) -> Target {
        let address = u64::from(w.s[code]) | u64::from(w.s[code + 1] & 0xFFFF) << 32;
        let stride = w.s[code + 1] >> 16 & 0x3FFF;
        let index = (address >> 32).wrapping_sub(1) as usize;
        let resource =
            (address >> 32 != 0 && index < self.binding.resources.len()).then_some(index);
        Target {
            resource,
            base: address & 0xFFFF_FFFF,
            stride,
        }
    }

    /// `size` bytes (1, 2 or 4) at `byte` of the target, as a number; 0 out of range.
    /// `thread`: who reads, for the note of reads of other threads' stores (`u32::MAX`: a wave).
    fn load(&mut self, t: &Target, byte: u64, size: usize, thread: u32) -> u32 {
        let Some(i) = t.resource else {
            self.report.unbound += 1;
            return 0;
        };
        let bytes = &self.binding.resources[i].bytes;
        let Some(b) = usize::try_from(byte)
            .ok()
            .and_then(|at| bytes.get(at..at.checked_add(size)?))
        else {
            self.missed(i, byte);
            return 0;
        };
        if byte & 3 != 0 && size == 4 {
            self.report.unaligned += 1;
        }
        let mut x = [0u8; 4];
        x[..size].copy_from_slice(b);
        if let Some(&(who, _)) = self.writers.get(&(i as u32, byte))
            && who != thread
        {
            self.report.cross_thread_loads += 1;
        }
        u32::from_le_bytes(x)
    }

    /// Stores `size` bytes of `value` at `byte` of the target; dropped out of range.
    fn store(&mut self, t: &Target, byte: u64, size: usize, value: u32, thread: u32) {
        let Some(i) = t.resource else {
            self.report.unbound += 1;
            return;
        };
        let bytes = &mut self.binding.resources[i].bytes;
        let Some(b) = usize::try_from(byte)
            .ok()
            .and_then(|at| bytes.get_mut(at..at.checked_add(size)?))
        else {
            self.missed(i, byte);
            return;
        };
        if byte & 3 != 0 && size == 4 {
            self.report.unaligned += 1;
        }
        b.copy_from_slice(&value.to_le_bytes()[..size]);
        self.report.stored[i] += 1;
        if let Some((who, old)) = self.writers.insert((i as u32, byte), (thread, value))
            && who != thread
            && old != value
        {
            self.report.racy_stores += 1;
        }
    }

    /// Notes an access to resource `i` out of range, at `byte`.
    fn missed(&mut self, i: usize, byte: u64) {
        self.report.out_of_range[i] += 1;
        self.report.first_out_of_range[i].get_or_insert((byte, self.at));
    }

    /// Whether `size` bytes at `byte` of the target are there (for atomics, which do
    /// nothing and return 0 otherwise).
    fn in_range(&self, t: &Target, byte: u64, size: usize) -> bool {
        t.resource.is_some_and(|i| {
            usize::try_from(byte)
                .ok()
                .and_then(|at| at.checked_add(size))
                .is_some_and(|end| end <= self.binding.resources[i].bytes.len())
        })
    }

    fn buffer(&mut self, w: &mut Wave, inst: &Inst, op: &B) -> Result<(), String> {
        let Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let (Operand::Vector { reg: areg, .. }, Operand::Scalar { code: rsrc, .. }) =
            (*addr, *rsrc)
        else {
            return Err("operands the executor does not read".to_owned());
        };
        let Some(Operand::Vector { reg: dreg, .. }) = *data else {
            return Err("no data register".to_owned());
        };
        let (areg, dreg) = (usize::from(areg), usize::from(dreg));
        let target = self.target(w, usize::from(rsrc));
        let fixed = (self.scalar(w, soffset)? & 0xFFFF_FFFF) + u64::from(*offset);
        let exec = self.exec(w);
        // A typed access converts by the view's format (or the instruction's own).
        let typed = match op {
            B::LoadFormat(_, _, Some(f)) => {
                let (bits, numeric) =
                    gfx10_format(*f).ok_or_else(|| format!("buffer format {f}"))?;
                Some((bits.to_vec(), numeric))
            }
            B::LoadFormat(..) | B::StoreFormat(..) => match target.resource {
                Some(i) => {
                    let format = self.binding.resources[i].format;
                    let f = pixel_format(format).ok_or_else(|| format!("resource {i} is read or written as a typed buffer and has format {format} (0: none given), which the executor does not convert"))?;
                    Some((vec![f.bits; f.channels as usize], f.numeric))
                }
                None => None,
            },
            _ => None,
        };
        for lane in 0..self.lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let thread = self
                .thread_base
                .wrapping_add(w.index * self.lanes as u32 + lane as u32);
            let index = if *idxen {
                u64::from(w.v[areg][lane])
            } else {
                0
            };
            let voff = if *offen {
                u64::from(w.v[areg + usize::from(*idxen)][lane])
            } else {
                0
            };
            // The byte in the view. The hardware does not wrap: an offset or a record past
            // 4 GiB is out of range.
            let offsets = fixed + voff;
            let exact = target.base + offsets + index * u64::from(target.stride);
            let wrapped = target
                .base
                .wrapping_add(offsets & 0xFFFF_FFFF)
                .wrapping_add(index * u64::from(target.stride) & 0xFFFF_FFFF)
                & 0xFFFF_FFFF;
            let mut byte = if self.options.wrap32 { wrapped } else { exact };
            if self.options.align_dwords
                && matches!(op, B::Load(_) | B::Store(_) | B::Atomic(_) | B::CmpSwap)
            {
                byte &= !3;
            }
            if exact != wrapped && !self.options.wrap32 && self.in_range(&target, wrapped, 1) {
                self.report.wrapped += 1;
            }
            if *idxen
                && target.stride > 1
                && offsets + 4 > u64::from(target.stride)
                && typed.is_none()
            {
                self.report.past_stride += 1;
            }
            match op {
                B::Load(count) => {
                    for k in 0..usize::from(*count) {
                        w.v[dreg + k][lane] = self.load(&target, byte + 4 * k as u64, 4, thread);
                    }
                }
                B::LoadNarrow(size, signed) => {
                    let x = self.load(&target, byte, usize::from(*size), thread);
                    let up = 32 - 8 * u32::from(*size);
                    w.v[dreg][lane] = if *signed {
                        ((x << up) as i32 >> up) as u32
                    } else {
                        x
                    };
                }
                B::Store(count) => {
                    for k in 0..usize::from(*count) {
                        self.store(&target, byte + 4 * k as u64, 4, w.v[dreg + k][lane], thread);
                    }
                }
                B::StoreNarrow(size) => {
                    self.store(&target, byte, usize::from(*size), w.v[dreg][lane], thread)
                }
                B::Atomic(_) | B::CmpSwap => {
                    self.report.atomics += 1;
                    // Lanes take their turns in lane order. Out of range: nothing, and 0 returns.
                    let old = if self.in_range(&target, byte, 4) {
                        let old = self.load(&target, byte, 4, thread);
                        let new = match op {
                            B::Atomic(f) => f(old, w.v[dreg][lane]),
                            // cmpswap: the data is (new, compare).
                            _ if old == w.v[dreg + 1][lane] => w.v[dreg][lane],
                            _ => old,
                        };
                        self.store(&target, byte, 4, new, thread);
                        old
                    } else {
                        match target.resource {
                            Some(i) => self.missed(i, byte),
                            None => self.report.unbound += 1,
                        }
                        0
                    };
                    if cache.glc {
                        w.v[dreg][lane] = old;
                    }
                }
                B::LoadFormat(count, d16, _) => {
                    let Some((bits, numeric)) = &typed else {
                        // (a view that names nothing reads zeros, the last channel one)
                        self.report.unbound += 1;
                        for k in 0..usize::from(*count) {
                            w.v[dreg + k][lane] = 0;
                        }
                        continue;
                    };
                    let total: u32 = bits.iter().sum();
                    // The element's bytes as one number (up to 128 bits), then its channels.
                    let mut element = 0u128;
                    let mut there = true;
                    for k in 0..(total / 8) as usize {
                        there &= self.in_range(&target, byte + k as u64, 1);
                        element |=
                            u128::from(self.load(&target, byte + k as u64, 1, thread)) << (8 * k);
                    }
                    let one = if matches!(numeric, Numeric::Uint | Numeric::Sint) {
                        1
                    } else {
                        1.0f32.to_bits()
                    };
                    let mut channels = [0, 0, 0, one];
                    let mut at = 0;
                    for (c, &width) in bits.iter().enumerate() {
                        let field = (element >> at) as u32
                            & if width == 32 {
                                u32::MAX
                            } else {
                                (1 << width) - 1
                            };
                        channels[c] = channel_in(field, width, *numeric);
                        at += width;
                    }
                    if !there {
                        // Out of range, a typed load is all zeros.
                        channels = [0; 4];
                    }
                    if *d16 {
                        // 16 bits per channel, two to a register: integers keep their low
                        // bits, the others become halves.
                        let half = |x: u32| {
                            if matches!(numeric, Numeric::Uint | Numeric::Sint) {
                                x & 0xFFFF
                            } else {
                                f32_to_f16(f32::from_bits(x))
                            }
                        };
                        for k in 0..usize::from(*count).div_ceil(2) {
                            let high = if 2 * k + 1 < usize::from(*count) {
                                half(channels[2 * k + 1])
                            } else {
                                0
                            };
                            w.v[dreg + k][lane] = half(channels[2 * k]) | high << 16;
                        }
                    } else {
                        for k in 0..usize::from(*count) {
                            w.v[dreg + k][lane] = channels[k];
                        }
                    }
                }
                B::StoreFormat(count, d16) => {
                    if *count != 4 {
                        return Err("a typed store of some channels".to_owned());
                    }
                    let Some((bits, numeric)) = &typed else {
                        self.report.unbound += 1;
                        continue;
                    };
                    let integer = matches!(numeric, Numeric::Uint | Numeric::Sint);
                    let mut element = 0u128;
                    let mut at = 0;
                    for (c, &width) in bits.iter().enumerate() {
                        let value = if *d16 {
                            let h = w.v[dreg + c / 2][lane] >> (16 * (c % 2)) & 0xFFFF;
                            match numeric {
                                Numeric::Sint => h as u16 as i16 as i32 as u32,
                                _ if integer => h,
                                _ => f16_to_f32(h).to_bits(),
                            }
                        } else {
                            w.v[dreg + c][lane]
                        };
                        element |= u128::from(channel_out(value, width, *numeric)) << at;
                        at += width;
                    }
                    let size = (at / 8) as usize;
                    if !self.in_range(&target, byte, size) {
                        if let Some(i) = target.resource {
                            self.missed(i, byte);
                        }
                        continue;
                    }
                    for k in (0..size).step_by(4) {
                        self.store(
                            &target,
                            byte + k as u64,
                            (size - k).min(4),
                            (element >> (8 * k)) as u32,
                            thread,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// An LDS dword (or less) at `at`; 0 past the allocation.
    fn lds_load(&mut self, at: u32, size: usize) -> u32 {
        match self.lds[self.slot].get(at as usize..at as usize + size) {
            Some(b) => {
                let mut x = [0u8; 4];
                x[..size].copy_from_slice(b);
                u32::from_le_bytes(x)
            }
            None => {
                self.report.lds_out_of_range += 1;
                0
            }
        }
    }

    fn lds_store(&mut self, at: u32, size: usize, value: u32) {
        match self.lds[self.slot].get_mut(at as usize..at as usize + size) {
            Some(b) => b.copy_from_slice(&value.to_le_bytes()[..size]),
            None => self.report.lds_out_of_range += 1,
        }
    }

    fn ds(&mut self, w: &mut Wave, inst: &Inst, op: &D) -> Result<(), String> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let reg = |op: Option<&Operand>| match op {
            Some(&Operand::Vector { reg, .. }) => Ok(usize::from(reg)),
            _ => Err("operands the executor does not read".to_owned()),
        };
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let exec = self.exec(w);
        let lanes = self.lanes;
        match op {
            D::Swizzle => {
                // The source sits in the address field. Bit 15: each lane of a quad picks a
                // lane of it; else the lane index within its 32 goes through and/or/xor.
                let (src, dreg) = (w.v[reg(addr.as_ref())?], reg(dst.as_ref())?);
                for lane in (0..lanes).filter(|l| exec >> l & 1 == 1) {
                    let from = if offset & 0x8000 != 0 {
                        lane & !3 | (offset as usize >> (2 * (lane & 3)) & 3)
                    } else {
                        let l = lane & 31;
                        lane & !31
                            | ((l & (offset as usize & 0x1F) | (offset as usize >> 5 & 0x1F))
                                ^ (offset as usize >> 10 & 0x1F))
                    };
                    // (a source lane that is not running reads 0)
                    w.v[dreg][lane] = if exec >> from & 1 == 1 { src[from] } else { 0 };
                }
                return Ok(());
            }
            D::Bpermute => {
                // Each lane takes the data of the lane its address names; one outside EXEC gives 0.
                let (at, src, dreg) = (
                    w.v[reg(addr.as_ref())?],
                    w.v[reg(data.first())?],
                    reg(dst.as_ref())?,
                );
                for lane in (0..lanes).filter(|l| exec >> l & 1 == 1) {
                    let from = (at[lane].wrapping_add(offset) >> 2) as usize & (lanes - 1);
                    w.v[dreg][lane] = if exec >> from & 1 == 1 { src[from] } else { 0 };
                }
                return Ok(());
            }
            _ => {}
        }
        let areg = reg(addr.as_ref())?;
        for lane in (0..lanes).filter(|l| exec >> l & 1 == 1) {
            let a = w.v[areg][lane];
            match op {
                D::Read(width, pair, st64) => {
                    let dreg = reg(dst.as_ref())?;
                    let scale = 4 * u32::from(*width) * if *st64 { 64 } else { 1 };
                    let offsets = if *pair {
                        vec![u32::from(*offset0) * scale, u32::from(*offset1) * scale]
                    } else {
                        vec![offset]
                    };
                    let mut n = 0;
                    for o in offsets {
                        for k in 0..u32::from(*width) {
                            w.v[dreg + n][lane] =
                                self.lds_load(a.wrapping_add(o).wrapping_add(4 * k), 4);
                            n += 1;
                        }
                    }
                }
                D::Write(width, pair, st64) => {
                    let scale = 4 * u32::from(*width) * if *st64 { 64 } else { 1 };
                    let offsets = if *pair {
                        vec![u32::from(*offset0) * scale, u32::from(*offset1) * scale]
                    } else {
                        vec![offset]
                    };
                    for (e, o) in offsets.into_iter().enumerate() {
                        let from = reg(data.get(e))?;
                        for k in 0..u32::from(*width) {
                            self.lds_store(
                                a.wrapping_add(o).wrapping_add(4 * k),
                                4,
                                w.v[from + k as usize][lane],
                            );
                        }
                    }
                }
                D::ReadNarrow(bits, signed, half) => {
                    let dreg = reg(dst.as_ref())?;
                    let x = self.lds_load(a.wrapping_add(offset), usize::from(*bits) / 8);
                    let up = 32 - u32::from(*bits);
                    let x = if *signed {
                        ((x << up) as i32 >> up) as u32
                    } else {
                        x
                    };
                    let old = w.v[dreg][lane];
                    w.v[dreg][lane] = match half {
                        1 => old & 0xFFFF_0000 | x & 0xFFFF,
                        2 => old & 0xFFFF | x << 16,
                        _ => x,
                    };
                }
                D::WriteNarrow(bits, high) => {
                    let x = w.v[reg(data.first())?][lane];
                    self.lds_store(
                        a.wrapping_add(offset),
                        usize::from(*bits) / 8,
                        if *high { x >> 16 } else { x },
                    );
                }
                D::Atomic(_) | D::CmpStore => {
                    self.report.atomics += 1;
                    let at = a.wrapping_add(offset);
                    let d0 = w.v[reg(data.first())?][lane];
                    let there = (at as usize)
                        .checked_add(4)
                        .is_some_and(|end| end <= self.lds[self.slot].len());
                    let old = self.lds_load(at, 4);
                    let new = match op {
                        D::Atomic(f) => f(old, d0),
                        // Compared with the first data register, the second is stored.
                        _ if old == d0 => w.v[reg(data.get(1))?][lane],
                        _ => old,
                    };
                    if there {
                        self.lds_store(at, 4, new);
                    }
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        w.v[usize::from(*reg)][lane] = old;
                    }
                }
                D::Swizzle | D::Bpermute => unreachable!(),
            }
        }
        Ok(())
    }

    /// A float operand's bits as the operation takes them: a denormal is counted, and is
    /// zero where the mode flushes.
    fn float_in(&mut self, flush: bool, bits: u32) -> f32 {
        if is_denormal(bits) {
            self.report.denormals += 1;
            if flush {
                return f32::from_bits(bits & 0x8000_0000);
            }
        }
        f32::from_bits(bits)
    }

    /// A float result's bits after the output modifiers and the mode's flush.
    fn float_out(&mut self, v: &Valu, flush: bool, mut r: f32) -> u32 {
        if v.omod != 0 {
            r *= [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
        }
        if v.clamp {
            // Saturated; a NaN is 0.
            r = if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) };
        }
        let bits = r.to_bits();
        if is_denormal(bits) {
            self.report.denormals += 1;
            if flush {
                return bits & 0x8000_0000;
            }
        }
        bits
    }

    fn valu(&mut self, w: &mut Wave, v: &Valu, op: &V) -> Result<(), String> {
        let exec = self.exec(w);
        let lanes = self.lanes;
        let half = matches!(
            op,
            V::H1(..)
                | V::H2(..)
                | V::H3(..)
                | V::H2Acc(..)
                | V::CmpH(..)
                | V::CvtF32F16
                | V::PackF16
                | V::PkF2(..)
                | V::PkF3(..)
        );
        let mut src = [Src::K(0); 3];
        for k in 0..v.src.len().min(3) {
            // (a 64-bit or lane-mask operand is read where it is used)
            src[k] = match v.src[k] {
                Operand::Scalar { dwords: 2, code } if code != gfx10::NULL => {
                    Src::K(w.s[usize::from(code)])
                }
                _ => self.source(w, v, k, half)?,
            };
        }
        // The lanes that write: all that run, less what DPP leaves out.
        let mut writes = exec;
        if let Some(dpp) = v.dpp {
            let Src::V(reg) = src[0] else {
                return Err("a DPP source that is no VGPR".to_owned());
            };
            let (values, enabled) = self.dpp(w, reg, dpp, exec)?;
            w.v[SCRATCH] = values;
            src[0] = Src::V(SCRATCH);
            writes &= enabled;
        }
        let (sel, sext, dst_sel, dst_unused) = match v.sdwa {
            Some(s) => (s.src_sel, s.sext, s.dst_sel, s.dst_unused),
            None => ([6, 6], 0, 6, 0),
        };
        let get = |w: &Wave, k: usize, lane: usize| -> u32 {
            let x = match src[k] {
                Src::V(r) => w.v[r][lane],
                Src::K(x) => x,
            };
            if k < 2 && sel[k] < 6 {
                select_bits(x, sel[k], sext >> k & 1 != 0)
            } else {
                x
            }
        };
        // A float source's bits with its `abs` and `neg`.
        let fbits = |w: &Wave, k: usize, lane: usize| -> u32 {
            let mut x = get(w, k, lane);
            if v.abs >> k & 1 != 0 {
                x &= 0x7FFF_FFFF;
            }
            if v.neg >> k & 1 != 0 {
                x ^= 0x8000_0000;
            }
            x
        };
        let dst_v = match v.dst {
            Some(Operand::Vector { reg, .. }) => Some(usize::from(reg)),
            _ => None,
        };
        let vreg = || dst_v.ok_or_else(|| "a result outside a VGPR".to_owned());
        // A result into the destination's lane, through SDWA's placement.
        let put = |w: &mut Wave, d: usize, lane: usize, x: u32| {
            w.v[d][lane] = if dst_sel < 6 {
                let (width, at) = if dst_sel < 4 {
                    (8, 8 * u32::from(dst_sel))
                } else {
                    (16, 16 * u32::from(dst_sel - 4))
                };
                let field = (x << (32 - width)) >> (32 - width - at);
                match dst_unused {
                    1 => ((x << (32 - width)) as i32 >> (32 - width - at)) as u32,
                    2 => w.v[d][lane] & !(((1u64 << width) - 1) as u32).wrapping_shl(at) | field,
                    _ => field,
                }
            } else {
                x
            };
        };
        let family = |m: &mut Self, f: u8| {
            if let Some(n) = m.families.get_mut(usize::from(f)) {
                *n += 1;
            }
        };
        let (fin, fout) = (w.flush_in(), w.flush_out());
        // A half of source `k`: the low one, or the high one by `opsel` or an SDWA word select.
        let half_bits = |w: &Wave, k: usize, lane: usize, high: bool| -> u32 {
            let x = match src[k] {
                Src::V(r) => w.v[r][lane],
                Src::K(x) => x,
            };
            let high = high || k < 2 && sel[k] == 5;
            (if high { x >> 16 } else { x }) & 0xFFFF
        };
        let half_float = |w: &Wave, k: usize, lane: usize| -> f32 {
            let mut h = half_bits(w, k, lane, v.opsel >> k & 1 != 0);
            if v.abs >> k & 1 != 0 {
                h &= 0x7FFF;
            }
            if v.neg >> k & 1 != 0 {
                h ^= 0x8000;
            }
            f16_to_f32(h)
        };
        // A 16-bit result into the destination's low half, or its high half by `opsel`
        // bit 3 or an SDWA word select; the other half stays (SDWA says otherwise at times).
        let put_half = |w: &mut Wave, d: usize, lane: usize, h: u32| {
            let old = w.v[d][lane];
            let high = v.opsel >> 3 & 1 != 0 || dst_sel == 5;
            let kept = match (v.sdwa.is_some() && dst_sel < 6, dst_unused) {
                (true, 0) => 0,
                (true, 1) if !high => 0xFFFF_0000 * (h >> 15 & 1),
                (true, 1) => 0,
                _ => old & if high { 0xFFFF } else { 0xFFFF_0000 },
            };
            w.v[d][lane] = kept | if high { h << 16 } else { h & 0xFFFF };
        };
        if matches!(
            op,
            V::H1(..)
                | V::H2(..)
                | V::H3(..)
                | V::H2Acc(..)
                | V::CvtF16F32
                | V::FmaMix(1 | 2)
                | V::PkF2(..)
                | V::PkF3(..)
        ) {
            self.report.halves += 1;
        }
        let to_half: fn(f32) -> u32 = if self.options.float_forms & HALVES_TOWARD_ZERO != 0 {
            f32_to_f16_toward_zero
        } else {
            f32_to_f16
        };
        let half_out = |mut r: f32| -> u32 {
            if v.omod != 0 {
                r *= [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
            }
            if v.clamp {
                r = if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) };
            }
            to_half(r)
        };
        let active = |mask: u64| (0..lanes).filter(move |l| mask >> l & 1 == 1);
        // A compare's result: the mask of lanes where it holds, to its destination (`v_cmpx`: EXEC).
        let set_compare = |m: &Self, w: &mut Wave, bits: u64| {
            if let Some(d) = &v.dst {
                m.set_scalar(w, d, bits);
            }
        };
        match op {
            V::I1(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = f(get(w, 0, lane));
                    put(w, d, lane, x);
                }
            }
            V::I2(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = f(get(w, 0, lane), get(w, 1, lane));
                    put(w, d, lane, x);
                }
            }
            V::I3(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = f(get(w, 0, lane), get(w, 1, lane), get(w, 2, lane));
                    put(w, d, lane, x);
                }
            }
            V::I2Acc(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = f(get(w, 0, lane), get(w, 1, lane), w.v[d][lane]);
                    put(w, d, lane, x);
                }
            }
            V::F1(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                let arith = *fam != MOVE;
                for lane in active(writes) {
                    let a = fbits(w, 0, lane);
                    let x = if arith {
                        let r = f(self.float_in(fin, a));
                        self.float_out(v, fout, r)
                    } else {
                        self.float_out(v, false, f32::from_bits(a))
                    };
                    put(w, d, lane, x);
                }
            }
            V::F2(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let (a, b) = (fbits(w, 0, lane), fbits(w, 1, lane));
                    let r = f(self.float_in(fin, a), self.float_in(fin, b));
                    let x = self.float_out(v, fout, r);
                    put(w, d, lane, x);
                }
            }
            V::F3(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let (a, b, c) = (fbits(w, 0, lane), fbits(w, 1, lane), fbits(w, 2, lane));
                    let r = f(
                        self.float_in(fin, a),
                        self.float_in(fin, b),
                        self.float_in(fin, c),
                    );
                    let x = self.float_out(v, fout, r);
                    put(w, d, lane, x);
                }
            }
            V::F2Acc(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let (a, b, c) = (fbits(w, 0, lane), fbits(w, 1, lane), w.v[d][lane]);
                    let r = f(
                        self.float_in(fin, a),
                        self.float_in(fin, b),
                        self.float_in(fin, c),
                    );
                    let x = self.float_out(v, fout, r);
                    put(w, d, lane, x);
                }
            }
            V::FtoI(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let a = fbits(w, 0, lane);
                    let x = f(self.float_in(fin, a));
                    put(w, d, lane, x);
                }
            }
            V::ItoF(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let r = f(get(w, 0, lane));
                    let x = self.float_out(v, fout, r);
                    put(w, d, lane, x);
                }
            }
            V::FI(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let a = fbits(w, 0, lane);
                    let r = f(self.float_in(fin, a), get(w, 1, lane));
                    let x = self.float_out(v, fout, r);
                    put(w, d, lane, x);
                }
            }
            V::CmpI(f) => {
                let mut bits = 0u64;
                for lane in active(exec) {
                    bits |= u64::from(f(get(w, 0, lane), get(w, 1, lane))) << lane;
                }
                set_compare(self, w, bits);
            }
            V::CmpF(f) => {
                let mut bits = 0u64;
                for lane in active(exec) {
                    let (a, b) = (fbits(w, 0, lane), fbits(w, 1, lane));
                    bits |= u64::from(f(self.float_in(fin, a), self.float_in(fin, b))) << lane;
                }
                set_compare(self, w, bits);
            }
            V::Cmp64(f) => {
                let mut bits = 0u64;
                for lane in active(exec) {
                    let (a, b) = (self.wide(w, v, 0, lane)?, self.wide(w, v, 1, lane)?);
                    bits |= u64::from(f(a, b)) << lane;
                }
                set_compare(self, w, bits);
            }
            V::Class => {
                // Bit k of the second source tests class k: signalling NaN, quiet NaN, -inf,
                // -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let mut bits = 0u64;
                for lane in active(exec) {
                    let (x, mask) = (fbits(w, 0, lane), get(w, 1, lane));
                    let (e, m, negative) = (x >> 23 & 0xFF, x & 0x7F_FFFF, x >> 31 != 0);
                    let class = match (e, m) {
                        (255, 0) => {
                            if negative {
                                2
                            } else {
                                9
                            }
                        }
                        (255, _) => u32::from(m & 0x40_0000 != 0),
                        (0, 0) => {
                            if negative {
                                5
                            } else {
                                6
                            }
                        }
                        (0, _) => {
                            if negative {
                                4
                            } else {
                                7
                            }
                        }
                        _ => {
                            if negative {
                                3
                            } else {
                                8
                            }
                        }
                    };
                    bits |= u64::from(mask >> class & 1) << lane;
                }
                set_compare(self, w, bits);
            }
            V::CmpH(f) => {
                let mut bits = 0u64;
                for lane in active(exec) {
                    bits |= u64::from(f(half_float(w, 0, lane), half_float(w, 1, lane))) << lane;
                }
                set_compare(self, w, bits);
            }
            V::CmpW(f, signed) => {
                let mut bits = 0u64;
                let ext = |h: u32| {
                    if *signed {
                        h as u16 as i16 as i32 as u32
                    } else {
                        h
                    }
                };
                for lane in active(exec) {
                    let (a, b) = (
                        half_bits(w, 0, lane, v.opsel & 1 != 0),
                        half_bits(w, 1, lane, v.opsel & 2 != 0),
                    );
                    bits |= u64::from(f(ext(a), ext(b))) << lane;
                }
                set_compare(self, w, bits);
            }
            V::Cndmask => {
                let d = vreg()?;
                let mask = match v.src.get(2) {
                    Some(op) => self.scalar(w, op)?,
                    None => return Err("no mask".to_owned()),
                };
                let float = v.abs != 0 || v.neg != 0;
                for lane in active(writes) {
                    let k = usize::from(mask >> lane & 1 == 1);
                    let x = if float {
                        fbits(w, k, lane)
                    } else {
                        get(w, k, lane)
                    };
                    put(w, d, lane, x);
                }
            }
            V::ReadFirstLane => {
                // The first running lane's value (lane 0's when none runs).
                let lane = if exec == 0 {
                    0
                } else {
                    exec.trailing_zeros() as usize
                };
                let x = get(w, 0, lane);
                if let Some(d) = &v.dst {
                    self.set_scalar(w, d, u64::from(x));
                }
            }
            V::ReadLane => {
                let lane = get(w, 1, 0) as usize & (lanes - 1);
                let x = get(w, 0, lane);
                if let Some(d) = &v.dst {
                    self.set_scalar(w, d, u64::from(x));
                }
            }
            V::WriteLane => {
                // The lane given takes the scalar, running or not; the others keep theirs.
                let d = vreg()?;
                let lane = get(w, 1, 0) as usize & (lanes - 1);
                w.v[d][lane] = get(w, 0, 0);
            }
            V::Mbcnt(high) => {
                // Bits of the mask's low (high) half below this lane, plus the second source.
                let d = vreg()?;
                for lane in active(writes) {
                    let below = if *high { lane.saturating_sub(32) } else { lane };
                    let part = if below >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << below) - 1
                    };
                    let x = (get(w, 0, lane) & part)
                        .count_ones()
                        .wrapping_add(get(w, 1, lane));
                    put(w, d, lane, x);
                }
            }
            V::PermLane(other_row) => {
                // Each nibble of {src2, src1} picks a lane of this row of 16 (of the other row
                // of the same 32 lanes for `x16`). `opsel` bit 0: lanes that are not running
                // are read too; bit 1: an unread lane gives 0 (else the old value stays).
                let d = vreg()?;
                let Src::V(from) = src[0] else {
                    return Err("a source that is no VGPR".to_owned());
                };
                let (values, fetch, zero) = (w.v[from], v.opsel & 1 != 0, v.opsel & 2 != 0);
                for lane in active(writes) {
                    let pos = lane & 15;
                    let packed = if pos < 8 {
                        get(w, 1, lane)
                    } else {
                        get(w, 2, lane)
                    };
                    let pick = (packed >> (4 * (pos & 7)) & 15) as usize;
                    let row = if *other_row {
                        (lane & !15) ^ 16
                    } else {
                        lane & !15
                    };
                    let at = row | pick;
                    if fetch || exec >> at & 1 == 1 {
                        w.v[d][lane] = values[at];
                    } else if zero {
                        w.v[d][lane] = 0;
                    }
                }
            }
            V::Carry(subtract, reversed, carry_in) => {
                let d = vreg()?;
                let cin = match (carry_in, v.src.get(2)) {
                    (true, Some(op)) => self.scalar(w, op)?,
                    _ => 0,
                };
                let mut out = 0u64;
                for lane in active(writes) {
                    let (mut a, mut b) = (u64::from(get(w, 0, lane)), u64::from(get(w, 1, lane)));
                    if *reversed {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let c = cin >> lane & 1;
                    // The carry out of an addition, the borrow of a subtraction.
                    let (x, carry) = if *subtract {
                        (a.wrapping_sub(b).wrapping_sub(c), b + c > a)
                    } else {
                        (a + b + c, a + b + c > u64::from(u32::MAX))
                    };
                    w.v[d][lane] = x as u32;
                    out |= u64::from(carry) << lane;
                }
                if let Some(c) = &v.carry {
                    self.set_scalar(w, c, out);
                }
            }
            V::Shift64(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = f(self.wide(w, v, 1, lane)?, get(w, 0, lane));
                    w.v[d][lane] = x as u32;
                    w.v[d + 1][lane] = (x >> 32) as u32;
                }
            }
            V::Mad64(signed) => {
                // a * b + c, c and the result 64 bits wide; the carry out is the lane's bit.
                let d = vreg()?;
                let mut out = 0u64;
                for lane in active(writes) {
                    let (a, b, c) = (get(w, 0, lane), get(w, 1, lane), self.wide(w, v, 2, lane)?);
                    let product = if *signed {
                        (i64::from(a as i32) * i64::from(b as i32)) as u64
                    } else {
                        u64::from(a) * u64::from(b)
                    };
                    let x = product.wrapping_add(c);
                    out |= u64::from(x < c) << lane;
                    w.v[d][lane] = x as u32;
                    w.v[d + 1][lane] = (x >> 32) as u32;
                }
                if let Some(c) = &v.carry {
                    self.set_scalar(w, c, out);
                }
            }
            V::Swap => {
                let (d, Src::V(s)) = (vreg()?, src[0]) else {
                    return Err("a source that is no VGPR".to_owned());
                };
                for lane in active(writes) {
                    let (a, b) = (w.v[d][lane], w.v[s][lane]);
                    w.v[d][lane] = b;
                    w.v[s][lane] = a;
                }
            }
            V::MovRel(to) => {
                // The register M0 further on, of the destination or of the source.
                let (d, m0) = (vreg()?, w.s[M0] as usize);
                let (Src::V(s), true) = (src[0], m0 < 256) else {
                    return Err("an indexed move out of the registers".to_owned());
                };
                let (d, s) = if *to { (d + m0, s) } else { (d, s + m0) };
                if d >= SCRATCH || s >= SCRATCH {
                    return Err("an indexed move out of the registers".to_owned());
                }
                for lane in active(writes) {
                    w.v[d][lane] = w.v[s][lane];
                }
            }
            V::H1(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let h = half_out(f(half_float(w, 0, lane)));
                    put_half(w, d, lane, h);
                }
            }
            V::H2(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let h = half_out(f(half_float(w, 0, lane), half_float(w, 1, lane)));
                    put_half(w, d, lane, h);
                }
            }
            V::H3(f, fam) => {
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let h = half_out(f(
                        half_float(w, 0, lane),
                        half_float(w, 1, lane),
                        half_float(w, 2, lane),
                    ));
                    put_half(w, d, lane, h);
                }
            }
            V::H2Acc(f, fam) => {
                // The accumulator is the destination's half that is written.
                let d = vreg()?;
                family(self, *fam);
                for lane in active(writes) {
                    let old = w.v[d][lane];
                    let acc = f16_to_f32(
                        (if v.opsel >> 3 & 1 != 0 {
                            old >> 16
                        } else {
                            old
                        }) & 0xFFFF,
                    );
                    let h = half_out(f(half_float(w, 0, lane), half_float(w, 1, lane), acc));
                    put_half(w, d, lane, h);
                }
            }
            V::W2(f) => {
                let d = vreg()?;
                for lane in active(writes) {
                    let (a, b) = (
                        half_bits(w, 0, lane, v.opsel & 1 != 0),
                        half_bits(w, 1, lane, v.opsel & 2 != 0),
                    );
                    put_half(w, d, lane, f(a, b) & 0xFFFF);
                }
            }
            V::CvtF16F32 => {
                let d = vreg()?;
                for lane in active(writes) {
                    let a = fbits(w, 0, lane);
                    let f = self.float_in(fin, a);
                    let h = half_out(f);
                    put_half(w, d, lane, h);
                }
            }
            V::CvtF32F16 => {
                let d = vreg()?;
                for lane in active(writes) {
                    let x = self.float_out(v, false, half_float(w, 0, lane));
                    put(w, d, lane, x);
                }
            }
            V::PackF16 => {
                // Two halves (by `opsel` their high ones; abs and neg on the sign bit) into
                // the low and the high half.
                let d = vreg()?;
                for lane in active(writes) {
                    let mut halves = [0u32; 2];
                    for (k, h) in halves.iter_mut().enumerate() {
                        *h = half_bits(w, k, lane, v.opsel >> k & 1 != 0);
                        if v.abs >> k & 1 != 0 {
                            *h &= 0x7FFF;
                        }
                        if v.neg >> k & 1 != 0 {
                            *h ^= 0x8000;
                        }
                    }
                    w.v[d][lane] = halves[0] | halves[1] << 16;
                }
            }
            V::FmaMix(kind) => {
                // Each source is an f32, or by `opsel_hi` a half (the low one, by `opsel` the
                // high one); `neg_hi` is the absolute value here.
                let d = vreg()?;
                family(self, FMA);
                for lane in active(writes) {
                    let mut xs = [0f32; 3];
                    for (k, x) in xs.iter_mut().enumerate() {
                        let mut f = if v.opsel_hi >> k & 1 != 0 {
                            f16_to_f32(half_bits(w, k, lane, v.opsel >> k & 1 != 0))
                        } else {
                            f32::from_bits(get(w, k, lane))
                        };
                        if v.neg_hi >> k & 1 != 0 {
                            f = f.abs();
                        }
                        if v.neg >> k & 1 != 0 {
                            f = -f;
                        }
                        *x = f;
                    }
                    let r = xs[0].mul_add(xs[1], xs[2]);
                    if *kind == 0 {
                        w.v[d][lane] = self.float_out(v, fout, r);
                        continue;
                    }
                    // The half goes to one half of the destination; the other stays.
                    let h = to_half(if v.clamp && !r.is_nan() {
                        r.clamp(0.0, 1.0)
                    } else if v.clamp {
                        0.0
                    } else {
                        r
                    });
                    let old = w.v[d][lane];
                    w.v[d][lane] = if *kind == 2 {
                        old & 0xFFFF | h << 16
                    } else {
                        old & 0xFFFF_0000 | h
                    };
                }
            }
            V::PkF2(_) | V::PkF3(_) | V::PkI2(_) => {
                // Both halves: `opsel` says which half of each source the low result reads,
                // `opsel_hi` which the high one does; `neg` and `neg_hi` likewise.
                let d = vreg()?;
                for lane in active(writes) {
                    let mut out = [0u32; 2];
                    for (part, o) in out.iter_mut().enumerate() {
                        let (pick, negate) = if part == 0 {
                            (v.opsel, v.neg)
                        } else {
                            (v.opsel_hi, v.neg_hi)
                        };
                        let bits = |k: usize| half_bits(w, k, lane, pick >> k & 1 != 0);
                        let float = |k: usize| {
                            f16_to_f32(bits(k) ^ if negate >> k & 1 != 0 { 0x8000 } else { 0 })
                        };
                        *o = match op {
                            V::PkF2(f) => to_half(f(float(0), float(1))),
                            V::PkF3(f) => to_half(f(float(0), float(1), float(2))),
                            V::PkI2(f) => f(bits(0), bits(1)) & 0xFFFF,
                            _ => unreachable!(),
                        };
                    }
                    w.v[d][lane] = out[0] | out[1] << 16;
                }
            }
            V::Dot4 => {
                // `opsel` picks the half each multiplicand's low half reads, `opsel_hi` its
                // high half's; the accumulator is read whole.
                let d = vreg()?;
                for lane in active(writes) {
                    let mut xs = [0u32; 2];
                    for (k, x) in xs.iter_mut().enumerate() {
                        let whole = get(w, k, lane);
                        let part = |high: bool| if high { whole >> 16 } else { whole & 0xFFFF };
                        *x = part(v.opsel >> k & 1 != 0) | part(v.opsel_hi >> k & 1 != 0) << 16;
                    }
                    w.v[d][lane] = get(w, 2, lane).wrapping_add(dot4(xs[0], xs[1]));
                }
            }
        }
        Ok(())
    }

    /// Source `k` as 64 bits: a register pair, a sign-extended inline constant, the literal.
    fn wide(&self, w: &Wave, v: &Valu, k: usize, lane: usize) -> Result<u64, String> {
        match v.src.get(k) {
            Some(&Operand::Vector { reg, dwords }) => {
                let low = u64::from(w.v[usize::from(reg)][lane]);
                Ok(if dwords > 1 {
                    low | u64::from(w.v[usize::from(reg) + 1][lane]) << 32
                } else {
                    low
                })
            }
            Some(op) => self.scalar(w, op),
            None => Err("a missing operand".to_owned()),
        }
    }

    /// DPP: the first source as each lane reads it from another lane, and the lanes that
    /// write a result.
    fn dpp(&self, w: &Wave, reg: usize, dpp: Dpp, exec: u64) -> Result<([u32; 64], u64), String> {
        let from = &w.v[reg];
        let mut values = [0u32; 64];
        let mut enabled = 0u64;
        for lane in 0..self.lanes {
            let (row, pos) = (lane & !15, lane & 15);
            // The lane read, if it lies in the row; whether an unread lane gives 0; and
            // whether lanes that are not running are read too.
            let (at, zero, fetch) = match dpp {
                Dpp::Lanes { sel, fi } => (
                    Some(lane & !7 | (sel >> (3 * (lane & 7)) & 7) as usize),
                    true,
                    fi,
                ),
                Dpp::Row {
                    ctrl,
                    bound_ctrl,
                    fi,
                    ..
                } => {
                    let n = usize::from(ctrl & 15);
                    let at = match ctrl {
                        0..=0xFF => Some(lane & !3 | usize::from(ctrl >> (2 * (lane & 3)) & 3)),
                        0x101..=0x10F => (pos + n < 16).then_some(lane + n),
                        0x111..=0x11F => (pos >= n).then(|| lane - n),
                        0x121..=0x12F => Some(row | (pos.wrapping_sub(n) & 15)),
                        0x140 => Some(lane ^ 15),
                        0x141 => Some(lane ^ 7),
                        0x150..=0x15F => Some(row | n),
                        0x160..=0x16F => Some(lane ^ n),
                        _ => return Err(format!("DPP lane pattern {ctrl:#x}")),
                    };
                    (at, bound_ctrl, fi)
                }
            };
            let at = at.filter(|&at| at < self.lanes && (fetch || exec >> at & 1 == 1));
            match at {
                Some(at) => {
                    values[lane] = from[at];
                    enabled |= 1 << lane;
                }
                None if zero => enabled |= 1 << lane,
                None => {}
            }
            // Row (16 lanes) and bank (4 lanes of a row) write masks.
            if let Dpp::Row {
                row_mask,
                bank_mask,
                ..
            } = dpp
                && (row_mask >> (lane >> 4 & 3) & 1 == 0 || bank_mask >> (lane >> 2 & 3) & 1 == 0)
            {
                enabled &= !(1 << lane);
            }
        }
        Ok((values, enabled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_convert_both_ways() {
        for (h, f) in [
            (0x3C00, 1.0f32),
            (0xC000, -2.0),
            (0x7C00, f32::INFINITY),
            (0x0001, 5.960_464_5e-8),
            (0x3555, 0.333_251_95),
            (0, 0.0),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
            assert_eq!(f32_to_f16(f), h, "{f}");
        }
        // Ties go to even; past the largest half is infinity.
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn console_float_forms() {
        assert_eq!(mul_legacy(0.0, f32::INFINITY), 0.0);
        assert_eq!(fmax(f32::NAN, 2.0), 2.0);
        assert_eq!(fmin(-0.0, 0.0).to_bits(), 0x8000_0000);
        assert_eq!(fmax(-0.0, 0.0).to_bits(), 0);
        assert_eq!(med3(3.0, 1.0, 2.0), 2.0);
        assert_eq!(med3(f32::NAN, 1.0, 2.0), 1.0);
        assert_eq!(trig(0.5, false), 0.0);
        assert_eq!(trig(0.25, false), 1.0);
        assert_eq!(trig(300.0, true), 1.0);
        assert_eq!(fract(-1e-9).to_bits(), 0x3F7F_FFFF);
        assert_eq!(bfe32(0xFFFF_FF80, 4, 4, true), 0xFFFF_FFF8);
        assert_eq!(perm(0x4433_2211, 0x8877_6655, 0x0C0D_0400), 0x00FF_1155);
        assert_eq!(wqm(0b0001_0000_0100), 0b1111_0000_1111);
    }

    #[test]
    fn typed_channels() {
        assert_eq!(channel_in(255, 8, Numeric::Unorm), 1.0f32.to_bits());
        assert_eq!(channel_in(0x80, 8, Numeric::Snorm), (-1.0f32).to_bits());
        assert_eq!(channel_out(0.5f32.to_bits(), 8, Numeric::Unorm), 128);
        assert_eq!(channel_out(1.0f32.to_bits(), 16, Numeric::Float), 0x3C00);
        assert_eq!(channel_out(300, 8, Numeric::Uint), 255);
        assert_eq!(gfx10_format(22).map(|f| f.0.len()), Some(1));
    }
}
