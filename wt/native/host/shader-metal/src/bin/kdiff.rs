//! `xsm-kdiff <container.dxbc> <candidate.metal | candidate.metallib> [--groups n] [--reps n]
//! [--runs n] [--seed n] [--eps x] [--unchecked] [--air]`: a compute program's translated function (victory-shader's Metal
//! Shading Language source, what `xsm-msl --dump` writes) and a candidate with the same
//! `main0` interface (a hand-written kernel), run on the GPU over the same made-up buffers,
//! textures and samplers. Everything each leaves in every writable resource is compared
//! (buffers dword for dword, textures texel for texel) and both are timed.
//!
//! What a program finds. The view heap (24-byte entries: address, texture, length) has a
//! resource in every slot the translated function reaches, of the kind it reaches it as:
//! a buffer is `REGION` bytes of `xsm-diff`'s pattern (small integers, small floats,
//! multiples of 32), a typed buffer is an R32 view of such a region, a texture is of the
//! declared shape (256x256, four layers for arrays, 64x64x32 for 3D, 64x64 cube faces;
//! four levels where only sampled) with floats in 0..1 and some up to 17, or small integers.
//! Which slots those are is not read off the source (a program picks descriptors by
//! user data, by constants, and by dwords it loads): a copy of the translated source with
//! its three heap macros instrumented runs first, notes every (slot, kind) it reaches and
//! is sent to a spare resource of the right kind wherever the slot has none yet; the bench
//! makes what was noted and runs it again, until a run reaches nothing new. Each
//! descriptor table (a user-data dword the program's metadata calls a table) starts at
//! a heap slot of its own, every other user-data dword is 64. A seed whose data sends the
//! program to a descriptor index past the heap, or to one slot as two shapes of texture,
//! is given up and the next one tried.
//!
//! The two functions compared and timed are the unchanged translated source and the
//! candidate; the instrumented copy only finds the slots.
//! Each runs five times, turn about, then `--runs` (5) times `--reps` dispatches for the
//! time: the `TIME:` line gives the median ratio of those measurements and their range.
//!
//! The reference is built as the game builds a compute program: with checked buffer loads
//! and stores (`MslConfig::bounds_check`, bit 0 of `XH_SHADER_METAL_COMPAT`, 1 unless set:
//! `victory-gpu/src/metal/shader.rs` `translator_for`), so a load past a view's length reads
//! zero and a store there is dropped. `--unchecked`: without them. `--air`: from Metal's
//! intermediate form through the toolchain, as the game under `XH_SHADER_BACKEND=air`
//! (else from the source, compiled on the device, as under `=msl`).
//! The bytes past a view's length cannot be made unreadable here (every buffer is a part of
//! one Metal buffer), so they hold `SLACK`, not zero: after each made-up buffer comes as
//! much again that no view covers, and a replay leaves at least 64 such bytes before each
//! captured range. A candidate that reads there without the game's check then does not agree
//! by accident, and one more run of each function with other bytes there (`PROBE`) says so
//! in words: `THE CANDIDATE READS PAST THE END of a view`, which alone makes the verdict
//! DIFFERENT. Bytes stored there are counted and compared too.
//!
//! Memory: what a run left is kept only where it differs (pages of 4 KiB that are not as
//! before the run, or not as the function's first run left them), and only those pages of a
//! resource are compared, since every other element is the input's in every run. A replay
//! holds the captured memory twice (as captured, and the buffer the functions run over).
//! `--tries` seeds are tried from `--seed`, and the one the translated function writes most
//! from is kept (the first seed's buffers all have `xsm-diff`'s pattern; later seeds mix in
//! buffers of floats, of sizes like 1920.0, of small counts: a program that tests a screen
//! size against a thread's position leaves at once on small integers).
//!
//! Races: an element that differs between one function's own runs is not judged, and
//! neither is any other difference in that resource (two pipelines' threads do not take the
//! same turns); the report says whether both left the same values in another order.
//!
//! `VERDICT: SAME` says the candidate leaves the same bits as the translated function from
//! this one made-up memory, on this GPU, for the thread groups dispatched. It does not say
//! the candidate is right for the title's data (paths the made-up data does not take are
//! not run), and nothing here is compared with the console. A candidate that reaches a
//! slot the translated function did not finds a null entry there.
//!
//! `--capture <dir>/<hash>/<k>`: the memory is a dispatch of the running title's, as
//! `XH_GPU_CAPTURE_CS` wrote it (`victory-gpu/src/metal/capture_cs.rs`; the format is
//! `analysis/decoded/native/CAPTURE.md`): the heaps, the argument buffer, the buffers,
//! textures and samplers are built from it, the captured thread groups are dispatched, and
//! everything is compared and timed as above. Every writable resource is listed with how
//! many of its elements the translated function changed from the captured input.
//! `--write-capture <dir>`: the made-up memory of this run written in that format (the check
//! of the format that needs no title: `--capture <dir>` then gives this run's verdict).
//! With `--indirect` the capture is written as an indirect dispatch of three records 16 bytes
//! apart (the run's groups, one with a zero, one of all ones: the host runs the first only).
//!
//! Refused: programs that read title memory by address (root views 253 and 254, host-computed
//! user data), multisampled textures, 64-bit texels.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLBuffer, MTLCommandBuffer as _, MTLCommandBufferStatus,
    MTLCommandEncoder as _, MTLCommandQueue, MTLCompareFunction, MTLComputeCommandEncoder as _,
    MTLComputePipelineState, MTLDevice, MTLLibrary as _, MTLOrigin, MTLPixelFormat, MTLRegion,
    MTLResourceOptions, MTLResourceUsage, MTLSamplerAddressMode, MTLSamplerBorderColor,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLSize,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use victory_shader::RootType;
use victory_shader::emit::{HostShader, MslConfig, MslOutput, StaticSampler, translate_msl};
use xenora_shader_metal::metal;

/// Slots of each heap of the bench.
const HEAP: usize = 32768;
/// The first slot no program is let reach: from here the spare resources, one per kind.
const LIMIT: usize = HEAP - 64;
/// Bytes of a buffer.
const REGION: usize = 32 << 10;
/// Buffers the bench can make.
const REGIONS: usize = 1024;
/// From one buffer of the bench to the next: its `REGION` bytes, then as many no view
/// covers (what a load or store past the view's length reaches).
const STEP: usize = 2 * REGION;
/// What the bytes past a view's stated length hold (they cannot be made unreadable: every
/// buffer is a part of one Metal buffer, reached by address): not zero, so that a function
/// reading there without the game's check does not agree with the checked one by accident.
const SLACK: u32 = 0xbad0_5eed;
/// What they hold in the one extra run of each function that shows whether it reads there.
const PROBE: u32 = 0x5eed_bad0;
/// The grain at which what a run left is kept (only what differs from the memory before).
const PAGE: usize = 4096;

/// `pattern` in the parts `slack` of `data` (start, bytes), dwords laid on multiples of four.
fn paint(data: &mut [u8], slack: &[(usize, usize)], pattern: u32) {
    let p = pattern.to_le_bytes();
    for &(at, len) in slack {
        for (i, b) in data[at..at + len].iter_mut().enumerate() {
            *b = p[(at + i) % 4];
        }
    }
}

/// The bytes of `slack` that hold `from` made `to` (bytes a function stored there stay).
fn repaint(data: &mut [u8], slack: &[(usize, usize)], from: u32, to: u32) {
    let (f, t) = (from.to_le_bytes(), to.to_le_bytes());
    for &(at, len) in slack {
        for (i, b) in data[at..at + len].iter_mut().enumerate() {
            if *b == f[(at + i) % 4] {
                *b = t[(at + i) % 4];
            }
        }
    }
}
/// The first slot of the first descriptor table, and the slots between two tables.
const TABLES: usize = 4096;
const TABLE_SLOTS: usize = 1024;
/// Dwords of the note buffer: per view slot the kinds reached and the kinds served, the
/// same per sampler slot, then four dwords for indices past the limit.
const NOTES: usize = 4 * HEAP + 4;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

fn bytes(b: &Buffer) -> &mut [u8] {
    // SAFETY: a shared buffer's contents, used by one thread while no command buffer runs.
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<u8>(), b.length()) }
}

fn dword(m: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap())
}

fn put64(m: &mut [u8], at: usize, v: u64) {
    m[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn id<T: Copy>(resource_id: T) -> u64 {
    assert_eq!(std::mem::size_of::<T>(), 8);
    // SAFETY: `MTLResourceID` is one 64-bit integer (checked above).
    unsafe { std::mem::transmute_copy(&resource_id) }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Buffer,
    D1,
    D1Array,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Elem {
    Float,
    Uint,
    Int,
}

/// A texture type the translated source declares (`typedef texture2d<float, access::sample> _T2fs;`).
#[derive(Debug, Clone)]
struct Alias {
    name: String,
    decl: String,
    shape: Shape,
    elem: Elem,
    depth: bool,
    write: bool,
}

fn aliases(source: &str) -> Result<Vec<Alias>, String> {
    let mut out = Vec::new();
    for line in source.lines() {
        let Some(rest) = line.strip_prefix("typedef ") else {
            continue;
        };
        let Some((decl, name)) = rest.trim_end_matches(';').rsplit_once(' ') else {
            continue;
        };
        if !name.starts_with("_T") {
            continue;
        }
        let (base, inner) = decl
            .split_once('<')
            .ok_or_else(|| format!("a texture type the bench cannot read: {decl}"))?;
        let (shape, depth) = match base {
            "texture_buffer" => (Shape::Buffer, false),
            "texture1d" => (Shape::D1, false),
            "texture1d_array" => (Shape::D1Array, false),
            "texture2d" => (Shape::D2, false),
            "texture2d_array" => (Shape::D2Array, false),
            "texture3d" => (Shape::D3, false),
            "texturecube" => (Shape::Cube, false),
            "texturecube_array" => (Shape::CubeArray, false),
            "depth2d" => (Shape::D2, true),
            "depth2d_array" => (Shape::D2Array, true),
            "depthcube" => (Shape::Cube, true),
            "depthcube_array" => (Shape::CubeArray, true),
            _ => {
                return Err(format!(
                    "the program declares a {decl}: a kind of texture the bench cannot make up"
                ));
            }
        };
        let elem = match inner.split(',').next().unwrap_or("").trim() {
            "float" => Elem::Float,
            "uint" => Elem::Uint,
            "int" => Elem::Int,
            other => {
                return Err(format!(
                    "the program declares a {decl}: texels of {other} the bench cannot make up"
                ));
            }
        };
        out.push(Alias {
            name: name.to_owned(),
            decl: decl.to_owned(),
            shape,
            elem,
            depth,
            write: inner.contains("read_write") || inner.contains("access::write"),
        });
    }
    if out.len() > 30 {
        return Err(format!(
            "the program declares {} texture types: more than the bench's 30",
            out.len()
        ));
    }
    Ok(out)
}

/// The translated source with its heap macros noting what they reach (see the module notes).
fn instrumented(source: &str, aliases: &[Alias], notes: u64) -> Result<String, String> {
    const BUF: &str = "#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))";
    const TEX: &str =
        "#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)";
    const SMP: &str =
        "#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)";
    for line in [BUF, TEX, SMP] {
        if source.matches(line).count() != 1 {
            return Err(format!(
                "the translated source does not define its heap macros as the bench knows them (`{line}`): kdiff.rs is behind the emitter"
            ));
        }
    }
    let mut helper = String::new();
    for (k, a) in aliases.iter().enumerate() {
        helper.push_str(&format!("constant uint _k{} = {}u;\n", a.name, k + 1));
    }
    // (`at`: 0 the view heap's notes, 2 * HEAP the sampler heap's)
    helper.push_str(&format!(
        "static inline uint _kn(uint i, uint k, uint at) {{\n    device atomic_uint *n = reinterpret_cast<device atomic_uint *>({notes}ul);\n    if (i >= {LIMIT}u) {{ atomic_fetch_or_explicit(n + {big}u + at / {HEAP}u, 1u, memory_order_relaxed); atomic_store_explicit(n + {big}u + 1u + at / {HEAP}u, i, memory_order_relaxed); return {LIMIT}u + k; }}\n    atomic_fetch_or_explicit(n + at + i, 1u << k, memory_order_relaxed);\n    uint ready = atomic_load_explicit(n + at + {HEAP}u + i, memory_order_relaxed);\n    return (ready >> k & 1u) != 0u ? i : {LIMIT}u + k;\n}}\n",
        big = 4 * HEAP
    ));
    helper.push_str("#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(_kn(uint(i), 0u, 0u)) * 24ul))\n");
    helper.push_str("#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(_kn(uint(i), _k##T, 0u)) * 24ul)->t)\n");
    helper.push_str(&format!("#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(_kn(uint(i), 0u, {}u)) * 24ul)->s)\n", 2 * HEAP));
    helper.push_str(&format!("#define _SMC(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(_kn(uint(i), 1u, {}u)) * 24ul)->s)", 2 * HEAP));
    let mut out = source
        .replace(BUF, "")
        .replace(TEX, "")
        .replace(SMP, &helper);
    // A sampler of the heap that a comparison goes through has to be a comparison sampler.
    for call in ["sample_compare(", "gather_compare("] {
        out = out.replace(&format!("{call}_SMP("), &format!("{call}_SMC("));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    F32,
    F16,
    U32,
    I32,
    Depth,
}

impl Format {
    fn texel_bytes(self) -> usize {
        match self {
            Format::F32 | Format::U32 | Format::I32 => 16,
            Format::F16 => 8,
            Format::Depth => 4,
        }
    }
    fn pixel_format(self) -> MTLPixelFormat {
        match self {
            Format::F32 => MTLPixelFormat::RGBA32Float,
            Format::F16 => MTLPixelFormat::RGBA16Float,
            Format::U32 => MTLPixelFormat::RGBA32Uint,
            Format::I32 => MTLPixelFormat::RGBA32Sint,
            Format::Depth => MTLPixelFormat::Depth32Float,
        }
    }
    fn comp(self) -> Comp {
        match self {
            Format::F32 | Format::Depth => Comp::F32,
            Format::F16 => Comp::F16,
            Format::U32 => Comp::U32,
            Format::I32 => Comp::I32,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Format::F32 => "RGBA32Float",
            Format::F16 => "RGBA16Float",
            Format::U32 => "RGBA32Uint",
            Format::I32 => "RGBA32Sint",
            Format::Depth => "Depth32Float",
        }
    }
}

fn to_half(f: f32) -> u16 {
    let b = f.to_bits();
    let (sign, e, m) = (
        (b >> 16) & 0x8000,
        ((b >> 23) & 0xff) as i32 - 127 + 15,
        b & 0x7f_ffff,
    );
    if e <= 0 {
        sign as u16
    } else if e >= 31 {
        (sign | 0x7c00) as u16
    } else {
        (sign | (e as u32) << 10 | m >> 13) as u16
    }
}

fn from_half(h: u16) -> f32 {
    let (sign, e, m) = (
        u32::from(h) >> 15,
        (u32::from(h) >> 10) & 31,
        u32::from(h) & 0x3ff,
    );
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 => {
            if m == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if sign != 0 { -v } else { v }
}

/// `texels` texels of a format: floats in 0..1 and one in eight up to 17, depths in 0..1,
/// integers below 64 (signed ones from -32).
fn texels(format: Format, texels: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(texels * format.texel_bytes());
    let float = |rng: &mut Rng| {
        let r = rng.next();
        if r % 8 == 0 {
            1.0 + ((r >> 8) % 1601) as f32 / 100.0
        } else {
            ((r >> 8) % 1001) as f32 / 1000.0
        }
    };
    for _ in 0..texels {
        match format {
            Format::F32 => (0..4).for_each(|_| out.extend(float(rng).to_le_bytes())),
            Format::F16 => (0..4).for_each(|_| out.extend(to_half(float(rng)).to_le_bytes())),
            Format::U32 => {
                (0..4).for_each(|_| out.extend((((rng.next() >> 8) % 64) as u32).to_le_bytes()))
            }
            Format::I32 => (0..4)
                .for_each(|_| out.extend((((rng.next() >> 8) % 64) as i32 - 32).to_le_bytes())),
            Format::Depth => out.extend((((rng.next() >> 8) % 1001) as f32 / 1000.0).to_le_bytes()),
        }
    }
    out
}

struct Tex {
    texture: Texture,
    shape: Shape,
    format: Format,
    /// Width, height, depth (of a 3D texture) and slices (layers, cube faces) of level 0.
    size: [usize; 4],
    write: bool,
    /// Level 0 as made up, slice after slice (of a texture a program may write).
    first: Vec<u8>,
    what: String,
}

#[derive(Default)]
struct Slot {
    kinds: u32,
    region: Option<usize>,
    tex: Option<Tex>,
}

struct Bench {
    device: metal::Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    data: Buffer,
    heap: Buffer,
    samplers: Buffer,
    args: Buffer,
    notes: Buffer,
    strides: Option<Buffer>,
    statics: Buffer,
    aliases: Vec<Alias>,
    float: Format,
    /// What owns each region of `data`.
    regions: Vec<String>,
    slots: BTreeMap<usize, Slot>,
    sampler_slots: BTreeMap<usize, (u32, Sampler)>,
    kept: Vec<Sampler>,
    groups: [usize; 3],
    threads: [usize; 3],
    seed: u64,
    /// The seed is the first one tried: every buffer has `xsm-diff`'s pattern.
    first_seed: bool,
}

/// A sampler as `victory-gpu` makes it of a description (`metal/sampler.rs`).
fn static_sampler(device: &metal::Device, s: &StaticSampler) -> Option<Sampler> {
    let d = MTLSamplerDescriptor::new();
    let filter = s.filter;
    let aniso = filter & 0x40 != 0;
    let pick = |linear: bool| {
        if linear {
            MTLSamplerMinMagFilter::Linear
        } else {
            MTLSamplerMinMagFilter::Nearest
        }
    };
    d.setMinFilter(pick(aniso || filter & 0x10 != 0));
    d.setMagFilter(pick(aniso || filter & 0x4 != 0));
    d.setMipFilter(if filter & 1 != 0 {
        MTLSamplerMipFilter::Linear
    } else {
        MTLSamplerMipFilter::Nearest
    });
    let address = |mode: u32| match mode {
        1 => MTLSamplerAddressMode::Repeat,
        2 => MTLSamplerAddressMode::MirrorRepeat,
        4 => MTLSamplerAddressMode::ClampToBorderColor,
        5 => MTLSamplerAddressMode::MirrorClampToEdge,
        _ => MTLSamplerAddressMode::ClampToEdge,
    };
    d.setSAddressMode(address(s.address[0]));
    d.setTAddressMode(address(s.address[1]));
    d.setRAddressMode(address(s.address[2]));
    d.setMaxAnisotropy(if aniso {
        s.max_anisotropy.clamp(1, 16) as usize
    } else {
        1
    });
    if (filter >> 7) & 3 == 1 {
        d.setCompareFunction(match s.comparison {
            2 => MTLCompareFunction::Less,
            3 => MTLCompareFunction::Equal,
            4 => MTLCompareFunction::LessEqual,
            5 => MTLCompareFunction::Greater,
            6 => MTLCompareFunction::NotEqual,
            7 => MTLCompareFunction::GreaterEqual,
            8 => MTLCompareFunction::Always,
            _ => MTLCompareFunction::Never,
        });
    }
    d.setBorderColor(match s.border {
        0 => MTLSamplerBorderColor::TransparentBlack,
        1 => MTLSamplerBorderColor::OpaqueBlack,
        _ => MTLSamplerBorderColor::OpaqueWhite,
    });
    let min = if s.min_lod.is_nan() {
        0.0
    } else {
        s.min_lod.clamp(0.0, 1000.0)
    };
    let max = if s.max_lod.is_nan() {
        1000.0
    } else {
        s.max_lod.clamp(min, 1000.0)
    };
    d.setLodMinClamp(min);
    d.setLodMaxClamp(max);
    d.setSupportArgumentBuffers(true);
    device.newSamplerStateWithDescriptor(&d)
}

/// A clamping sampler of the bench's own: linear or point, plain or comparing.
fn plain_sampler(device: &metal::Device, linear: bool, compare: bool) -> Option<Sampler> {
    let d = MTLSamplerDescriptor::new();
    let f = if linear {
        MTLSamplerMinMagFilter::Linear
    } else {
        MTLSamplerMinMagFilter::Nearest
    };
    d.setMinFilter(f);
    d.setMagFilter(f);
    d.setMipFilter(if linear {
        MTLSamplerMipFilter::Linear
    } else {
        MTLSamplerMipFilter::Nearest
    });
    if compare {
        d.setCompareFunction(MTLCompareFunction::LessEqual);
    }
    d.setSupportArgumentBuffers(true);
    device.newSamplerStateWithDescriptor(&d)
}

impl Bench {
    fn region(&mut self, owner: String) -> Result<usize, String> {
        if self.regions.len() == REGIONS {
            return Err(format!(
                "the program reaches more than the bench's {REGIONS} buffers"
            ));
        }
        self.regions.push(owner);
        Ok(self.regions.len() - 1)
    }

    fn region_address(&self, region: usize) -> u64 {
        self.data.gpuAddress() + (region * STEP) as u64
    }

    /// The slices of one level of `t`, made up (`upload`'s order).
    fn level_bytes(t: &Tex, level: usize, rng: &mut Rng) -> Vec<u8> {
        let [w, h, d, slices] = t.size;
        let n = (w >> level).max(1) * (h >> level).max(1) * (d >> level).max(1) * slices;
        texels(t.format, n, rng)
    }

    /// Puts `content` (slice after slice) in a level of `t`.
    fn upload(&self, t: &Tex, level: usize, content: &[u8]) -> Result<(), String> {
        let [w, h, d, slices] = t.size;
        let (w, h, d) = (
            (w >> level).max(1),
            (h >> level).max(1),
            (d >> level).max(1),
        );
        let (row, image) = (w * t.format.texel_bytes(), w * h * t.format.texel_bytes());
        let per_slice = image * d;
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: d,
            },
        };
        if t.format == Format::Depth {
            // (a depth texture takes its content from a buffer, in a blit)
            // SAFETY: `content` is `content.len()` readable bytes.
            let staging = unsafe {
                self.device.newBufferWithBytes_length_options(
                    NonNull::new(content.as_ptr().cast_mut().cast::<c_void>()).unwrap(),
                    content.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or("no staging buffer")?;
            let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
            let blit = commands.blitCommandEncoder().ok_or("no blit encoder")?;
            for slice in 0..slices {
                // SAFETY: the slice's bytes lie within the staging buffer; the region is the level's.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &staging,
                        slice * per_slice,
                        row,
                        image,
                        region.size,
                        &t.texture,
                        slice,
                        level,
                        region.origin,
                    );
                }
            }
            blit.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed {
                return Err("the blit that fills a depth texture did not complete".to_owned());
            }
            return Ok(());
        }
        for slice in 0..slices {
            let part = &content[slice * per_slice..(slice + 1) * per_slice];
            // A 1D texture's rows and images have no size of their own.
            let (row, image) = match t.shape {
                Shape::D1 | Shape::D1Array => (0, 0),
                Shape::D3 => (row, image),
                _ => (row, 0),
            };
            // SAFETY: `part` holds the region's bytes; the texture is shared and idle.
            unsafe {
                t.texture
                    .replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        region,
                        level,
                        slice,
                        NonNull::new(part.as_ptr().cast_mut().cast::<c_void>()).unwrap(),
                        row,
                        image,
                    );
            }
        }
        Ok(())
    }

    /// Level 0 of `t`, slice after slice.
    fn download(&self, t: &Tex) -> Vec<u8> {
        self.download_level(t, 0)
    }

    fn download_level(&self, t: &Tex, level: usize) -> Vec<u8> {
        let [w, h, d, slices] = t.size;
        let (w, h, d) = (
            (w >> level).max(1),
            (h >> level).max(1),
            (d >> level).max(1),
        );
        let (row, image) = (w * t.format.texel_bytes(), w * h * t.format.texel_bytes());
        let per_slice = image * d;
        let mut out = vec![0u8; per_slice * slices];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: d,
            },
        };
        for slice in 0..slices {
            let part = &mut out[slice * per_slice..(slice + 1) * per_slice];
            let (row, image) = match t.shape {
                Shape::D1 | Shape::D1Array => (0, 0),
                Shape::D3 => (row, image),
                _ => (row, 0),
            };
            // SAFETY: `part` has room for the region; the texture is shared and idle.
            unsafe {
                t.texture
                    .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                        NonNull::new(part.as_mut_ptr().cast::<c_void>()).unwrap(),
                        row,
                        image,
                        region,
                        level,
                        slice,
                    );
            }
        }
        out
    }

    /// Makes what `slot` has to be for the kinds noted there (bit 0 a buffer, bit k the
    /// k-th texture type). `Err`: kinds no one resource serves.
    fn make(&mut self, slot: usize, kinds: u32) -> Result<(), String> {
        let named: Vec<Alias> = self
            .aliases
            .iter()
            .enumerate()
            .filter(|(k, _)| kinds >> (k + 1) & 1 != 0)
            .map(|(_, a)| a.clone())
            .collect();
        let list = || {
            named
                .iter()
                .map(|a| a.decl.as_str())
                .collect::<Vec<_>>()
                .join(" and ")
        };
        let typed: Vec<&Alias> = named.iter().filter(|a| a.shape == Shape::Buffer).collect();
        let shaped: Vec<&Alias> = named.iter().filter(|a| a.shape != Shape::Buffer).collect();
        if !typed.is_empty() && !shaped.is_empty() {
            return Err(format!("view slot {slot} is reached as {}", list()));
        }
        let mut region = self.slots.get(&slot).and_then(|s| s.region);
        if (kinds & 1 != 0 || !typed.is_empty()) && region.is_none() {
            region = Some(self.region(format!("view slot {slot}"))?);
        }
        let mut tex = None;
        if let Some(first) = typed.first() {
            if typed.iter().any(|a| a.elem != first.elem) {
                return Err(format!("view slot {slot} is reached as {}", list()));
            }
            let format = match first.elem {
                Elem::Float => MTLPixelFormat::R32Float,
                Elem::Uint => MTLPixelFormat::R32Uint,
                Elem::Int => MTLPixelFormat::R32Sint,
            };
            let write = typed.iter().any(|a| a.write);
            let usage = if write {
                MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
            } else {
                MTLTextureUsage::ShaderRead
            };
            // SAFETY: a texture buffer of REGION / 4 texels of four bytes over one region of `data`.
            let texture = unsafe {
                let d = MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(format, REGION / 4, MTLResourceOptions::StorageModeShared, usage);
                self.data.newTextureWithDescriptor_offset_bytesPerRow(&d, region.unwrap() * STEP, REGION)
            }
            .ok_or_else(|| format!("no texture buffer for view slot {slot}"))?;
            // (its texels are the region's dwords: compared with the buffers)
            tex = Some(Tex {
                texture,
                shape: Shape::Buffer,
                format: Format::U32,
                size: [REGION / 4, 1, 1, 1],
                write: false,
                first: Vec::new(),
                what: list(),
            });
        } else if let Some(first) = shaped.first() {
            let (depth, write) = (
                shaped.iter().any(|a| a.depth),
                shaped.iter().any(|a| a.write),
            );
            if shaped
                .iter()
                .any(|a| a.shape != first.shape || a.elem != first.elem)
                || depth && (write || first.elem != Elem::Float)
            {
                return Err(format!("view slot {slot} is reached as {}", list()));
            }
            let format = match (depth, first.elem) {
                (true, _) => Format::Depth,
                (_, Elem::Float) => self.float,
                (_, Elem::Uint) => Format::U32,
                (_, Elem::Int) => Format::I32,
            };
            let (kind, size, levels) = match first.shape {
                Shape::D1 => (MTLTextureType::Type1D, [256, 1, 1, 1], 1),
                Shape::D1Array => (MTLTextureType::Type1DArray, [256, 1, 1, 4], 1),
                Shape::D2 => (MTLTextureType::Type2D, [256, 256, 1, 1], 4),
                Shape::D2Array => (MTLTextureType::Type2DArray, [256, 256, 1, 4], 4),
                Shape::D3 => (MTLTextureType::Type3D, [64, 64, 32, 1], 3),
                Shape::Cube => (MTLTextureType::TypeCube, [64, 64, 1, 6], 3),
                Shape::CubeArray => (MTLTextureType::TypeCubeArray, [64, 64, 1, 12], 3),
                Shape::Buffer => unreachable!(),
            };
            // (a texture a program writes has one level: what is compared)
            let levels = if write { 1 } else { levels };
            let d = MTLTextureDescriptor::new();
            d.setTextureType(kind);
            d.setPixelFormat(format.pixel_format());
            d.setStorageMode(MTLStorageMode::Shared);
            d.setUsage(if write {
                MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
            } else {
                MTLTextureUsage::ShaderRead
            });
            // SAFETY: sizes Metal takes for the type.
            unsafe {
                d.setWidth(size[0]);
                d.setHeight(size[1]);
                d.setDepth(size[2]);
                d.setMipmapLevelCount(levels);
                d.setArrayLength(match first.shape {
                    Shape::D1Array | Shape::D2Array => size[3],
                    Shape::CubeArray => size[3] / 6,
                    _ => 1,
                });
            }
            let texture = self
                .device
                .newTextureWithDescriptor(&d)
                .ok_or_else(|| format!("no texture for view slot {slot} ({})", list()))?;
            let what = format!(
                "{} ({}x{}x{} {}{})",
                list(),
                size[0],
                size[1],
                size[2].max(size[3]),
                format.name(),
                if levels > 1 {
                    format!(", {levels} levels")
                } else {
                    String::new()
                }
            );
            let mut t = Tex {
                texture,
                shape: first.shape,
                format,
                size,
                write,
                first: Vec::new(),
                what,
            };
            let mut rng =
                Rng((self.seed ^ (slot as u64 + 1).wrapping_mul(0x2545_f491_4f6c_dd1d)) | 1);
            for level in 0..levels {
                let content = Self::level_bytes(&t, level, &mut rng);
                self.upload(&t, level, &content)?;
                if level == 0 && write {
                    t.first = content;
                }
            }
            tex = Some(t);
        }
        let entry = &mut bytes(&self.heap)[slot * 24..slot * 24 + 24];
        entry.fill(0);
        if let Some(r) = region {
            put64(entry, 0, self.region_address(r));
            put64(entry, 16, REGION as u64);
        }
        if let Some(t) = &tex {
            put64(entry, 8, id(t.texture.gpuResourceID()));
        }
        bytes(&self.notes)[4 * (HEAP + slot)..4 * (HEAP + slot) + 4]
            .copy_from_slice(&kinds.to_le_bytes());
        self.slots.insert(slot, Slot { kinds, region, tex });
        Ok(())
    }

    /// A sampler of the heap: kinds bit 0 plain (linear in an even slot, point in an odd
    /// one), bit 1 comparing.
    fn make_sampler(&mut self, slot: usize, kinds: u32) -> Result<(), String> {
        if kinds == 3 {
            return Err(format!(
                "sampler slot {slot} is reached both for a comparison and for plain sampling"
            ));
        }
        let s = plain_sampler(&self.device, slot % 2 == 0, kinds == 2).ok_or("no sampler")?;
        put64(
            &mut bytes(&self.samplers)[slot * 24..],
            0,
            id(s.gpuResourceID()),
        );
        bytes(&self.notes)[4 * (3 * HEAP + slot)..4 * (3 * HEAP + slot) + 4]
            .copy_from_slice(&kinds.to_le_bytes());
        self.sampler_slots.insert(slot, (kinds, s));
        Ok(())
    }

    /// The buffers' pattern (`xsm-diff`'s), the written textures as made up, no notes.
    fn reset(&self) -> Result<(), String> {
        let mut rng = Rng(self.seed | 1);
        for (r, both) in bytes(&self.data)[..self.regions.len() * STEP]
            .chunks_exact_mut(STEP)
            .enumerate()
        {
            let (region, past) = both.split_at_mut(REGION);
            paint(past, &[(0, REGION)], SLACK);
            // What a region is made of goes by the seed: the first seed's are all `xsm-diff`'s.
            let mode = if self.first_seed {
                0
            } else {
                (self.seed >> 20)
                    .wrapping_add((r as u64).wrapping_mul(0x9e37_79b9))
                    .wrapping_mul(0x2545_f491_4f6c_dd1d)
                    >> 61
                    & 3
            };
            const SIZES: [f32; 8] = [16.0, 64.0, 256.0, 512.0, 1024.0, 1920.0, 2048.0, 4096.0];
            for dword in region.chunks_exact_mut(4) {
                let (kind, r) = (rng.next() % 8, rng.next());
                let unit = || ((r % 1001) as f32 / 1000.0).to_bits();
                let size = || SIZES[(r % 8) as usize];
                let v: u32 = match (mode, kind) {
                    // (small integers, small floats, multiples of 32)
                    (0, 0..=3) => (r % 64) as u32,
                    (0, 4 | 5) => ((r % 2001) as f32 / 500.0 - 2.0).to_bits(),
                    (0, _) => (r % 64) as u32 * 32,
                    // (floats: mostly 0..1, some about 0, some sizes)
                    (1, 0..=4) => unit(),
                    (1, 5) => ((r % 2001) as f32 / 500.0 - 2.0).to_bits(),
                    (1, _) => size().to_bits(),
                    // (sizes and their reciprocals, floats in 0..1, small integers)
                    (2, 0..=2) => size().to_bits(),
                    (2, 3) => (1.0 / size()).to_bits(),
                    (2, 4 | 5) => unit(),
                    (2, _) => (r % 64) as u32,
                    // (counts and flags)
                    (_, 0..=3) => (r % 8) as u32,
                    (_, 4 | 5) => 1,
                    (_, _) => 0,
                };
                dword.copy_from_slice(&v.to_le_bytes());
            }
        }
        for s in self.slots.values() {
            if let Some(t) = s.tex.as_ref().filter(|t| t.write) {
                self.upload(t, 0, &t.first)?;
            }
        }
        let notes = bytes(&self.notes);
        notes[..4 * HEAP].fill(0);
        notes[8 * HEAP..12 * HEAP].fill(0);
        notes[16 * HEAP..].fill(0);
        Ok(())
    }

    /// One dispatch of `pipeline` over the bench as reset; the GPU's milliseconds.
    fn dispatch(&self, pipeline: &Pipeline) -> Result<f64, String> {
        self.reset()?;
        self.go(pipeline)
    }

    /// One dispatch of `pipeline` over the bench as it is.
    fn go(&self, pipeline: &Pipeline) -> Result<f64, String> {
        objc2::rc::autoreleasepool(|_| self.go_pooled(pipeline))
    }

    fn go_pooled(&self, pipeline: &Pipeline) -> Result<f64, String> {
        let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
        let encoder = commands.computeCommandEncoder().ok_or("no encoder")?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: buffers of this bench at the bind points every translated function has.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.heap), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&self.samplers), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&self.args), 0, 2);
        }
        let rw = MTLResourceUsage::Read | MTLResourceUsage::Write;
        encoder.useResource_usage(self.data.as_ref(), rw);
        encoder.useResource_usage(self.notes.as_ref(), rw);
        encoder.useResource_usage(self.statics.as_ref(), MTLResourceUsage::Read);
        if let Some(s) = &self.strides {
            encoder.useResource_usage(s.as_ref(), MTLResourceUsage::Read);
        }
        for s in self.slots.values() {
            if let Some(t) = &s.tex {
                let writes = t.write
                    || self
                        .aliases
                        .iter()
                        .enumerate()
                        .any(|(k, a)| a.write && s.kinds >> (k + 1) & 1 != 0);
                encoder.useResource_usage(
                    t.texture.as_ref(),
                    if writes { rw } else { MTLResourceUsage::Read },
                );
            }
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: self.groups[0],
                height: self.groups[1],
                depth: self.groups[2],
            },
            MTLSize {
                width: self.threads[0],
                height: self.threads[1],
                depth: self.threads[2],
            },
        );
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err(commands.error().map_or_else(
                || "the command buffer did not complete".to_owned(),
                |e| e.localizedDescription().to_string(),
            ));
        }
        Ok((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3)
    }

    /// What a run left: the buffers, then level 0 of every texture a program may write.
    fn left(&self) -> Vec<Vec<u8>> {
        let mut out = vec![bytes(&self.data)[..self.regions.len() * STEP].to_vec()];
        out.extend(self.written().map(|(_, t)| self.download(t)));
        out
    }

    fn written(&self) -> impl Iterator<Item = (usize, &Tex)> {
        self.slots
            .iter()
            .filter(|(slot, _)| **slot < LIMIT)
            .filter_map(|(slot, s)| s.tex.as_ref().filter(|t| t.write).map(|t| (*slot, t)))
    }

    /// The bench as `seed` makes it for a program: the arguments (user data: a table's dword
    /// is its first slot's heap offset, any other is 64; a region per root view; the
    /// immediate samplers' table), the spare resources, and whatever the instrumented
    /// function reaches. The rounds that took and the descriptor tables.
    fn prepare(
        &mut self,
        seed: u64,
        first: bool,
        translated: &MslOutput,
        host: &HostShader,
        noting: &Pipeline,
    ) -> Result<(usize, usize), String> {
        self.seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.first_seed = first;
        self.regions.clear();
        self.slots.clear();
        self.sampler_slots.clear();
        // (the buffers not made yet are past some view's length too)
        paint(bytes(&self.data), &[(0, REGIONS * STEP)], SLACK);
        bytes(&self.heap).fill(0);
        bytes(&self.samplers).fill(0);
        bytes(&self.notes).fill(0);
        let args_buffer = self.args.clone();
        let args = bytes(&args_buffer);
        args.fill(0);
        let mut tables = 0;
        for l in &translated.root_locations {
            let at = l.3 as usize;
            match (l.0, l.2) {
                (1, _) => {
                    for k in 0..l.4 as usize / 4 {
                        args[at + 4 * k..at + 4 * k + 4].copy_from_slice(&64u32.to_le_bytes());
                    }
                    for u in &host.user_data {
                        let v = match u.root {
                            RootType::Table => {
                                tables += 1;
                                if tables > (LIMIT - TABLES) / TABLE_SLOTS {
                                    return Err(
                                        "more descriptor tables than the bench's heap has room for"
                                            .to_owned(),
                                    );
                                }
                                (32 * (TABLES + (tables - 1) * TABLE_SLOTS)) as u32
                            }
                            RootType::ResourceHeap | RootType::SamplerHeap | RootType::Other(_) => {
                                0
                            }
                            _ => continue,
                        };
                        let k = at + 4 * u.index as usize;
                        if k + 4 <= at + l.4 as usize {
                            args[k..k + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                (0, _) => put64(args, at, self.statics.gpuAddress()),
                (_, 255) => put64(args, at, self.strides.as_ref().unwrap().gpuAddress()),
                (kind, slot) => {
                    let r = self.region(format!(
                        "root {} {slot}",
                        ["", "", "constant buffer", "view (read)", "view (written)"][kind as usize]
                    ))?;
                    put64(args, at, self.region_address(r));
                }
            }
        }
        // The spare resources: one per kind, past the limit.
        self.make(LIMIT, 1)?;
        for k in 0..self.aliases.len() {
            self.make(LIMIT + k + 1, 1 << (k + 1))?;
        }
        self.make_sampler(LIMIT, 1)?;
        self.make_sampler(LIMIT + 1, 2)?;
        Ok((self.discover(noting)?, tables))
    }

    /// The elements one run of `pipeline` changes.
    fn writes(&self, pipeline: &Pipeline) -> Result<usize, String> {
        self.reset()?;
        let before = self.left();
        self.dispatch(pipeline)?;
        let after = self.left();
        let mut n = after[0]
            .chunks_exact(4)
            .zip(before[0].chunks_exact(4))
            .filter(|(p, q)| p != q)
            .count();
        for (k, (_, t)) in self.written().enumerate() {
            let size = t.format.texel_bytes();
            n += after[k + 1]
                .chunks_exact(size)
                .zip(before[k + 1].chunks_exact(size))
                .filter(|(p, q)| p != q)
                .count();
        }
        Ok(n)
    }

    /// Runs the instrumented function until it reaches nothing the bench has not made.
    /// `Err`: what about this seed's data the bench cannot serve.
    fn discover(&mut self, noting: &Pipeline) -> Result<usize, String> {
        for round in 1..=40 {
            self.dispatch(noting).map_err(|e| format!("GPU: {e}"))?;
            let notes = bytes(&self.notes).to_vec();
            for (heap, name) in [(0usize, "view"), (1, "sampler")] {
                if dword(&notes, 4 * HEAP + 2 * heap) != 0 {
                    return Err(format!(
                        "the made-up data sends the program to {name} index {} (the bench's heaps end at {LIMIT})",
                        dword(&notes, 4 * HEAP + 2 * heap + 1)
                    ));
                }
            }
            let mut new = 0;
            for slot in 0..LIMIT {
                let (reached, served) = (dword(&notes, slot), dword(&notes, HEAP + slot));
                if reached & !served != 0 {
                    self.make(slot, reached | served)?;
                    new += 1;
                }
                let (reached, served) = (
                    dword(&notes, 2 * HEAP + slot),
                    dword(&notes, 3 * HEAP + slot),
                );
                if reached & !served != 0 {
                    self.make_sampler(slot, reached | served)?;
                    new += 1;
                }
            }
            if new == 0 {
                return Ok(round);
            }
        }
        Err("the program still reaches new descriptors after 40 rounds".to_owned())
    }
}

/// How far apart two differing numbers are: absolute, relative, and whether a tolerance
/// could cover it (two finite numbers).
fn apart(a: f64, b: f64) -> (f64, f64, bool) {
    if !a.is_finite() || !b.is_finite() {
        return (f64::INFINITY, f64::INFINITY, false);
    }
    let d = (a - b).abs();
    (
        d,
        if d == 0.0 {
            0.0
        } else {
            d / a.abs().max(b.abs())
        },
        true,
    )
}

#[derive(Default)]
struct Tally {
    differing: usize,
    /// Elements one function's own runs disagree on: not judged.
    racing: usize,
    /// Elements that differ steadily in a resource other elements of which race: not judged.
    beside: usize,
    /// Those of them only the candidate's runs disagree on.
    varying: usize,
    /// A resource with racing elements holds the same values after both functions' first
    /// runs, in another order (its steadily differing elements are then counted as racing).
    reordered: bool,
    max_abs: f64,
    max_rel: f64,
    /// The largest of the differences' lesser measures (absolute or relative).
    worst: f64,
    /// Differences no tolerance covers: integers, NaNs, bit patterns.
    hard: usize,
    shown: Vec<String>,
}

impl Tally {
    fn line(&self) -> String {
        if self.differing == 0 {
            return "identical where judged".to_owned();
        }
        format!(
            "{} differ, max abs {:.3e}, max rel {:.3e}{}; first: {}",
            self.differing,
            self.max_abs,
            self.max_rel,
            if self.hard != 0 {
                format!(
                    ", {} not as numbers a tolerance covers (integers, NaNs, bit patterns)",
                    self.hard
                )
            } else {
                String::new()
            },
            self.shown.join("; ")
        )
    }
}

/// A dword of a buffer as a float, if it looks like one (0 or of a size computed floats have).
fn as_float(bits: u32) -> Option<f64> {
    let f = f32::from_bits(bits);
    (bits == 0 || f.is_finite() && (1e-20..1e20).contains(&f.abs())).then_some(f64::from(f))
}

/// The elements (of `n` bytes) of the translated function's runs `ts` against the
/// candidate's `cs`. `measure`: two differing elements' (absolute, relative, lesser
/// measure, whether a tolerance could cover it); `show`: them for the report.
fn compare(
    n: usize,
    ts: &[&[u8]],
    cs: &[&[u8]],
    measure: &dyn Fn(&[u8], &[u8]) -> (f64, f64, f64, bool),
    show: &dyn Fn(usize, &[u8], &[u8]) -> String,
) -> Tally {
    let mut t = Tally::default();
    if ts.iter().chain(cs).all(|m| *m == ts[0]) {
        return t;
    }
    let count = |t: &mut Tally, i: usize, x: &[u8], z: &[u8]| {
        let (abs, rel, lesser, covered) = measure(x, z);
        t.differing += 1;
        if abs.is_finite() {
            t.max_abs = t.max_abs.max(abs);
            t.max_rel = t.max_rel.max(rel);
        }
        if covered {
            t.worst = t.worst.max(lesser);
        } else {
            t.hard += 1;
        }
        if t.shown.len() < 4 {
            t.shown.push(show(i, x, z));
        }
    };
    let mut raced = Vec::new();
    for i in 0..ts[0].len() / n {
        let x = el(&ts[0], i, n);
        let z = el(&cs[0], i, n);
        let (ours, theirs) = (
            ts.iter().any(|m| el(m, i, n) != x),
            cs.iter().any(|m| el(m, i, n) != z),
        );
        if ours || theirs {
            t.racing += 1;
            t.varying += usize::from(!ours);
            raced.push(i);
        } else if x != z {
            count(&mut t, i, x, z);
        }
    }
    // Where elements race: whether the two functions' first runs at least left the same
    // values in the resource, in whatever order (threads that take turns at a counter and
    // store where it sends them). If so the elements that differ steadily are that too.
    if !raced.is_empty() {
        t.reordered = sorted_elements(ts[0], n) == sorted_elements(cs[0], n);
        // (and if not, they may be the race as well: two pipelines' threads do not take
        // the same turns, run after run. Counted apart, not as a difference.)
        t = if t.reordered {
            Tally {
                racing: t.racing + t.differing,
                varying: t.varying,
                reordered: true,
                ..Tally::default()
            }
        } else {
            Tally {
                racing: t.racing,
                varying: t.varying,
                beside: t.differing,
                shown: t.shown,
                ..Tally::default()
            }
        };
    }
    t
}

fn sorted_elements(m: &[u8], n: usize) -> Vec<&[u8]> {
    let mut v: Vec<&[u8]> = m.chunks_exact(n).collect();
    v.sort_unstable();
    v
}

fn el<'a>(m: &&'a [u8], i: usize, n: usize) -> &'a [u8] {
    &m[i * n..(i + 1) * n]
}

/// (`real`: the index in its resource of an element of what is compared.)
fn compare_dwords(ts: &[&[u8]], cs: &[&[u8]], real: &dyn Fn(usize) -> usize) -> Tally {
    compare(
        4,
        ts,
        cs,
        &|x, z| match as_float(dword(x, 0)).zip(as_float(dword(z, 0))) {
            Some((p, q)) => {
                let (abs, rel, ok) = apart(p, q);
                (abs, rel, abs.min(rel), ok)
            }
            None => (f64::INFINITY, f64::INFINITY, f64::INFINITY, false),
        },
        &|i, x, z| {
            format!(
                "+{:#x}: {:#010x} ({:e}) against {:#010x} ({:e})",
                4 * real(i),
                dword(x, 0),
                f32::from_bits(dword(x, 0)),
                dword(z, 0),
                f32::from_bits(dword(z, 0))
            )
        },
    )
}

/// What the components of a texel are, for the differences' sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Comp {
    F32,
    F16,
    U32,
    I32,
    /// Anything else: bytes, compared as they are.
    Bits,
}

fn compare_texels(
    bytes: usize,
    comp: Comp,
    w: usize,
    h: usize,
    ts: &[&[u8]],
    cs: &[&[u8]],
) -> Tally {
    let comps = move |m: &[u8]| -> Vec<f64> {
        match comp {
            Comp::F32 => m
                .chunks_exact(4)
                .map(|x| f64::from(f32::from_le_bytes(x.try_into().unwrap())))
                .collect(),
            Comp::F16 => m
                .chunks_exact(2)
                .map(|x| f64::from(from_half(u16::from_le_bytes(x.try_into().unwrap()))))
                .collect(),
            Comp::U32 => m
                .chunks_exact(4)
                .map(|x| f64::from(u32::from_le_bytes(x.try_into().unwrap())))
                .collect(),
            Comp::I32 => m
                .chunks_exact(4)
                .map(|x| f64::from(i32::from_le_bytes(x.try_into().unwrap())))
                .collect(),
            Comp::Bits => m.iter().map(|x| f64::from(*x)).collect(),
        }
    };
    let integers = !matches!(comp, Comp::F32 | Comp::F16);
    let (w, h) = (w.max(1), h.max(1));
    compare(
        bytes,
        ts,
        cs,
        &|x, z| {
            let mut out = (0.0f64, 0.0f64, 0.0f64, !integers);
            for (p, q) in comps(x).iter().zip(&comps(z)) {
                if p.to_bits() != q.to_bits() {
                    let (abs, rel, ok) = apart(*p, *q);
                    out = (
                        out.0.max(abs),
                        out.1.max(rel),
                        out.2.max(abs.min(rel)),
                        out.3 && ok,
                    );
                }
            }
            out
        },
        &|i, x, z| {
            format!(
                "({}, {}, {}): {:?} against {:?}",
                i % w,
                i / w % h,
                i / (w * h),
                comps(x),
                comps(z)
            )
        },
    )
}

/// A resource a run may change: where it is (`at` 0: the block of buffers, [`Memory::data`];
/// k + 1: the k-th written texture, [`Memory::textures_now`]), and how its elements are compared.
struct Res {
    name: String,
    at: usize,
    range: std::ops::Range<usize>,
    /// `None`: dwords of a buffer; else a texel's bytes, components, and the level's width and height.
    texels: Option<(usize, Comp, usize, usize)>,
}

/// The memory two functions are run over: made up ([`Bench`]) or captured ([`Replay`]).
trait Memory {
    /// Everything as it was before any run.
    fn restore(&self) -> Result<(), String>;
    /// One dispatch over the memory as it is; the GPU's milliseconds.
    fn go(&self, pipeline: &Pipeline) -> Result<f64, String>;
    /// One dispatch over the memory as restored.
    fn run(&self, pipeline: &Pipeline) -> Result<f64, String> {
        self.restore()?;
        self.go(pipeline)
    }
    /// The block every buffer is a part of, as it is now.
    #[allow(clippy::mut_from_ref)]
    fn data(&self) -> &mut [u8];
    /// The block as restored (asked after a `restore`).
    fn base(&self) -> std::borrow::Cow<'_, [u8]>;
    /// The written textures as they are now.
    fn textures_now(&self) -> Vec<Vec<u8>>;
    fn resources(&self) -> Vec<Res>;
    /// The parts of the block no view covers (start, bytes), ascending: what lies past the
    /// views' lengths. They hold [`SLACK`] when restored.
    fn slack(&self) -> Vec<(usize, usize)>;
    /// How many views are followed, inside their length's end, by other bytes of the memory
    /// (not by slack).
    fn inner_views(&self) -> usize {
        0
    }
    /// From now on a `restore` need only put back these pages of the block (`None`: all of it).
    fn restore_only(&self, _pages: Option<Vec<usize>>) {}
}

impl Memory for Bench {
    fn restore(&self) -> Result<(), String> {
        self.reset()
    }
    fn go(&self, pipeline: &Pipeline) -> Result<f64, String> {
        Bench::go(self, pipeline)
    }
    fn data(&self) -> &mut [u8] {
        &mut bytes(&self.data)[..self.regions.len() * STEP]
    }
    fn base(&self) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Owned(self.data().to_vec())
    }
    fn textures_now(&self) -> Vec<Vec<u8>> {
        self.written().map(|(_, t)| self.download(t)).collect()
    }
    fn resources(&self) -> Vec<Res> {
        let mut out = Vec::new();
        for (r, owner) in self.regions.iter().enumerate() {
            let typed = self
                .slots
                .values()
                .find(|s| s.region == Some(r))
                .and_then(|s| s.tex.as_ref())
                .map_or(String::new(), |t| format!(", also {}", t.what));
            out.push(Res {
                name: format!("buffer of {owner}{typed}"),
                at: 0,
                range: r * STEP..r * STEP + REGION,
                texels: None,
            });
        }
        for (k, (slot, t)) in self.written().enumerate() {
            let n = t.size.iter().product::<usize>() * t.format.texel_bytes();
            out.push(Res {
                name: format!("texture of view slot {slot}, {}", t.what),
                at: k + 1,
                range: 0..n,
                texels: Some((
                    t.format.texel_bytes(),
                    t.format.comp(),
                    t.size[0],
                    t.size[1],
                )),
            });
        }
        out
    }
    fn slack(&self) -> Vec<(usize, usize)> {
        (0..self.regions.len())
            .map(|r| (r * STEP + REGION, REGION))
            .collect()
    }
}

/// What a run left, kept as what differs: the pages of the block that are not as before the
/// run (for a function's first run) or not as that function's first run left them (for its
/// later runs), and the written textures (`None`: as the first run left it).
struct Left {
    pages: BTreeMap<usize, Box<[u8]>>,
    textures: Vec<Option<Vec<u8>>>,
}

impl Left {
    fn take(m: &dyn Memory, base: &[u8], first: Option<&Left>) -> Left {
        let mut pages = BTreeMap::new();
        for (p, (now, was)) in m.data().chunks(PAGE).zip(base.chunks(PAGE)).enumerate() {
            let expected = first.and_then(|f| f.pages.get(&p)).map_or(was, |b| &b[..]);
            if now != expected {
                pages.insert(p, Box::from(now));
            }
        }
        let textures = m
            .textures_now()
            .into_iter()
            .enumerate()
            .map(|(k, t)| {
                if first.is_some_and(|f| f.textures[k].as_ref() == Some(&t)) {
                    None
                } else {
                    Some(t)
                }
            })
            .collect();
        Left { pages, textures }
    }
}

/// One function's runs over a memory (the first, then the others as what differs from it).
struct Runs<'a> {
    base: &'a [u8],
    runs: Vec<Left>,
}

impl Runs<'_> {
    fn page(&self, k: usize, p: usize) -> &[u8] {
        let lo = p * PAGE;
        self.runs[k]
            .pages
            .get(&p)
            .or_else(|| self.runs[0].pages.get(&p))
            .map_or(&self.base[lo..(lo + PAGE).min(self.base.len())], |b| &b[..])
    }
    /// Bytes `lo..hi` of the block as run `k` left them, appended to `out`.
    fn bytes(&self, k: usize, lo: usize, hi: usize, out: &mut Vec<u8>) {
        let mut at = lo;
        while at < hi {
            let (p, end) = (at / PAGE, hi.min((at / PAGE + 1) * PAGE));
            out.extend_from_slice(&self.page(k, p)[at - p * PAGE..end - p * PAGE]);
            at = end;
        }
    }
    fn texture(&self, k: usize, t: usize) -> &[u8] {
        self.runs[k].textures[t]
            .as_deref()
            .or(self.runs[0].textures[t].as_deref())
            .unwrap_or(&[])
    }
    /// The pages any run has that touch bytes `lo..hi`.
    fn touched(&self, lo: usize, hi: usize, into: &mut std::collections::BTreeSet<usize>) {
        for r in &self.runs {
            into.extend(r.pages.range(lo / PAGE..=(hi - 1) / PAGE).map(|(p, _)| *p));
        }
    }
}

/// The elements of `probe` (a run with other bytes past the views' lengths) that are not as
/// the function's runs `own` left them; `None` if its own runs do not agree (not judged).
fn moved(n: usize, own: &[&[u8]], probe: &[u8]) -> Option<usize> {
    own.iter().all(|r| *r == own[0]).then(|| {
        own[0]
            .chunks_exact(n)
            .zip(probe.chunks_exact(n))
            .filter(|(p, q)| p != q)
            .count()
    })
}

/// Runs both functions over `m` (five times each, turn about, then once each with other bytes
/// past the views' lengths), compares what they leave, times them (`runs` times `reps`
/// dispatches each), prints the verdict and ends the process. `captured`: the memory is a
/// captured dispatch's, and every writable resource is listed with what changed in it.
fn judge(
    m: &dyn Memory,
    reference: &Pipeline,
    candidate: &Pipeline,
    reps: usize,
    runs: usize,
    eps: f64,
    captured: bool,
    checked: bool,
) -> ! {
    if let Err(e) = m.restore() {
        refuse(&e);
    }
    let base = m.base();
    let before = m.textures_now();
    let slack = m.slack();
    let (mut ours, mut theirs) = (
        Runs {
            base: &base,
            runs: Vec::new(),
        },
        Runs {
            base: &base,
            runs: Vec::new(),
        },
    );
    let run = |p: &Pipeline, what: &str, into: &mut Runs, probe: bool| {
        if let Err(e) = m.restore() {
            refuse(&e);
        }
        if probe {
            repaint(m.data(), &slack, SLACK, PROBE);
        }
        if let Err(e) = m.go(p) {
            refuse(&format!("{what} failed on the GPU: {e}"));
        }
        if probe {
            repaint(m.data(), &slack, PROBE, SLACK);
        }
        let left = Left::take(m, into.base, into.runs.first());
        into.runs.push(left);
    };
    for _ in 0..5 {
        run(reference, "the translated function", &mut ours, false);
        run(candidate, "the candidate", &mut theirs, false);
    }
    // Once more each, with other bytes past the views' lengths: a function that leaves
    // something else then has read there.
    run(reference, "the translated function", &mut ours, true);
    run(candidate, "the candidate", &mut theirs, true);
    let (probe_t, probe_c) = (ours.runs.pop().unwrap(), theirs.runs.pop().unwrap());
    // A probe's bytes: its own page, else the first run's, else the base's.
    let probe_bytes = |own: &Runs, probe: &Left, lo: usize, hi: usize, out: &mut Vec<u8>| {
        let mut at = lo;
        while at < hi {
            let (p, end) = (at / PAGE, hi.min((at / PAGE + 1) * PAGE));
            let page = probe.pages.get(&p).map_or(own.page(0, p), |b| &b[..]);
            out.extend_from_slice(&page[at - p * PAGE..end - p * PAGE]);
            at = end;
        }
    };

    let resources = m.resources();
    let quiet = captured && resources.len() > 64;
    let mut total = Tally::default();
    let (mut identical, mut wrote, mut untouched) = (0usize, 0usize, 0usize);
    // Elements each function leaves otherwise when the bytes past the views' lengths change
    // (translated, candidate), and resources not asked because their elements race.
    let (mut past, mut unasked) = ([0usize; 2], 0usize);
    let mut past_first = String::new();
    for res in &resources {
        let n = res.texels.map_or(4, |t| t.0);
        let name = &res.name;
        let (changed, elements, t) = if res.at == 0 {
            // Only the pages some run changed are compared: every other element is as it
            // was before, in every run of both.
            let mut pages = std::collections::BTreeSet::new();
            if !res.range.is_empty() {
                ours.touched(res.range.start, res.range.end, &mut pages);
                theirs.touched(res.range.start, res.range.end, &mut pages);
                pages.extend(
                    probe_t
                        .pages
                        .range(res.range.start / PAGE..=(res.range.end - 1) / PAGE)
                        .map(|(p, _)| *p),
                );
                pages.extend(
                    probe_c
                        .pages
                        .range(res.range.start / PAGE..=(res.range.end - 1) / PAGE)
                        .map(|(p, _)| *p),
                );
            }
            if pages.is_empty() {
                (0, res.range.len() / 4, Tally::default())
            } else {
                // The pieces of the resource in those pages, on its elements' boundaries:
                // (first byte, end), and each piece's first element in what is compared.
                let (start, end) = (res.range.start, res.range.end);
                let mut pieces: Vec<(usize, usize)> = Vec::new();
                for p in pages {
                    let lo = start + (p * PAGE).max(start).saturating_sub(start) / 4 * 4;
                    let hi = end.min(start + (((p + 1) * PAGE).min(end) - start).div_ceil(4) * 4);
                    match pieces.last_mut() {
                        Some(last) if last.1 >= lo => last.1 = last.1.max(hi),
                        _ => pieces.push((lo, hi)),
                    }
                }
                let mut starts = Vec::with_capacity(pieces.len());
                let mut at = 0;
                for (lo, hi) in &pieces {
                    starts.push((at, (lo - start) / 4));
                    at += (hi - lo) / 4;
                }
                let real = |i: usize| {
                    let (first, element) = starts[starts.partition_point(|s| s.0 <= i) - 1];
                    element + (i - first)
                };
                let gather = |r: &Runs, k: usize| {
                    let mut out = Vec::new();
                    pieces
                        .iter()
                        .for_each(|(lo, hi)| r.bytes(k, *lo, *hi, &mut out));
                    out
                };
                let (ts, cs): (Vec<Vec<u8>>, Vec<Vec<u8>>) = (
                    (0..ours.runs.len()).map(|k| gather(&ours, k)).collect(),
                    (0..theirs.runs.len()).map(|k| gather(&theirs, k)).collect(),
                );
                let (ts, cs): (Vec<&[u8]>, Vec<&[u8]>) = (
                    ts.iter().map(|v| &v[..]).collect(),
                    cs.iter().map(|v| &v[..]).collect(),
                );
                let mut was = Vec::new();
                pieces
                    .iter()
                    .for_each(|(lo, hi)| was.extend_from_slice(&base[*lo..*hi]));
                let changed = ts[0]
                    .chunks_exact(4)
                    .zip(was.chunks_exact(4))
                    .filter(|(p, q)| p != q)
                    .count();
                for (which, (own, all, probe)) in [(&ours, &ts, &probe_t), (&theirs, &cs, &probe_c)]
                    .into_iter()
                    .enumerate()
                {
                    let mut with = Vec::new();
                    pieces
                        .iter()
                        .for_each(|(lo, hi)| probe_bytes(own, probe, *lo, *hi, &mut with));
                    match moved(4, all, &with) {
                        Some(k) => {
                            if k != 0 && which == 1 && past_first.is_empty() {
                                let i = all[0]
                                    .chunks_exact(4)
                                    .zip(with.chunks_exact(4))
                                    .position(|(p, q)| p != q)
                                    .unwrap_or(0);
                                past_first = format!(
                                    "{name} +{:#x}: {:#010x}, and {:#010x} with the other bytes",
                                    4 * real(i),
                                    dword(all[0], i),
                                    dword(&with, i)
                                );
                            }
                            past[which] += k;
                        }
                        None => unasked += usize::from(which == 1),
                    }
                }
                // (For a list filled through an atomic counter: whether what differs is the
                // same dwords in another order. Said, not judged: the verdict stays.)
                if ts[0] != cs[0] {
                    let (mut a, mut b): (Vec<u32>, Vec<u32>) = (
                        ts[0].chunks_exact(4).map(|d| dword(d, 0)).collect(),
                        cs[0].chunks_exact(4).map(|d| dword(d, 0)).collect(),
                    );
                    a.sort_unstable();
                    b.sort_unstable();
                    println!(
                        "{name}: the pages that changed hold {} in the two functions' first runs",
                        if a == b {
                            "THE SAME DWORDS IN ANOTHER ORDER"
                        } else {
                            "different dwords (not a reordering)"
                        }
                    );
                }
                (
                    changed,
                    res.range.len() / 4,
                    compare_dwords(&ts, &cs, &real),
                )
            }
        } else {
            let k = res.at - 1;
            let (ts, cs): (Vec<&[u8]>, Vec<&[u8]>) = (
                (0..ours.runs.len())
                    .map(|r| &ours.texture(r, k)[res.range.clone()])
                    .collect(),
                (0..theirs.runs.len())
                    .map(|r| &theirs.texture(r, k)[res.range.clone()])
                    .collect(),
            );
            let changed = ts[0]
                .chunks_exact(n)
                .zip(before[k][res.range.clone()].chunks_exact(n))
                .filter(|(p, q)| p != q)
                .count();
            for (which, (all, probe)) in [(&ts, &probe_t), (&cs, &probe_c)].into_iter().enumerate()
            {
                match moved(
                    n,
                    all,
                    probe.textures[k]
                        .as_deref()
                        .map_or(all[0], |t| &t[res.range.clone()]),
                ) {
                    Some(k) => {
                        if k != 0 && which == 1 && past_first.is_empty() {
                            past_first = format!("{name}: {k} texels");
                        }
                        past[which] += k;
                    }
                    None => unasked += usize::from(which == 1),
                }
            }
            let (bytes, comp, w, h) = res.texels.unwrap_or((4, Comp::Bits, 1, 1));
            (
                changed,
                ts[0].len() / n,
                compare_texels(bytes, comp, w, h, &ts, &cs),
            )
        };
        wrote += changed;
        untouched += usize::from(changed == 0);
        if t.racing != 0 {
            println!(
                "{name}: {} elements differ between one function's own runs (threads racing): not judged; {} of them only between the candidate's runs; {}",
                t.racing,
                t.varying,
                if t.reordered {
                    "the first runs left the same values in this resource, in another order"
                } else {
                    "the first runs did not leave the same values in this resource"
                }
            );
        }
        if t.beside != 0 {
            println!(
                "{name}: {} more elements differ steadily beside the racing ones (not judged: the race may reach them); first: {}",
                t.beside,
                t.shown.join("; ")
            );
        } else if t.differing == 0 && t.racing == 0 {
            identical += 1;
            if captured && !(quiet && changed == 0) {
                println!(
                    "{name}: identical, the translated function changed {changed} of {elements} elements from the captured input"
                );
            } else if !captured && changed != 0 {
                println!("{name}: identical ({changed} elements written)");
            }
        } else {
            println!(
                "{name}: {} (the translated function changed {changed} elements)",
                t.line()
            );
        }
        total.differing += t.differing;
        total.racing += t.racing;
        total.beside += t.beside;
        total.varying += t.varying;
        total.hard += t.hard;
        total.worst = total.worst.max(t.worst);
    }
    if captured {
        println!(
            "{identical} of {} writable resources identical; the translated function changed {wrote} elements from the captured input, in {} resources ({untouched} left as captured)",
            resources.len(),
            resources.len() - untouched
        );
    } else {
        println!(
            "{identical} of {} writable resources identical (buffers not listed were left as made up by both); the translated function wrote {wrote} elements",
            resources.len()
        );
    }

    // The bytes past the views' lengths: what each function's first run stored there, and
    // whether a function's result depends on them.
    let (mut stored, mut stored_apart) = ([0usize; 2], 0usize);
    for &(at, len) in slack.iter().filter(|s| s.1 != 0) {
        let mut pages = std::collections::BTreeSet::new();
        pages.extend(
            ours.runs[0]
                .pages
                .range(at / PAGE..=(at + len - 1) / PAGE)
                .map(|(p, _)| *p),
        );
        pages.extend(
            theirs.runs[0]
                .pages
                .range(at / PAGE..=(at + len - 1) / PAGE)
                .map(|(p, _)| *p),
        );
        for p in pages {
            let (lo, hi) = ((p * PAGE).max(at), ((p + 1) * PAGE).min(at + len));
            let (x, z, was) = (
                &ours.page(0, p)[lo - p * PAGE..hi - p * PAGE],
                &theirs.page(0, p)[lo - p * PAGE..hi - p * PAGE],
                &base[lo..hi],
            );
            stored[0] += x.iter().zip(was).filter(|(p, q)| p != q).count();
            stored[1] += z.iter().zip(was).filter(|(p, q)| p != q).count();
            stored_apart += x.iter().zip(z).filter(|(p, q)| p != q).count();
        }
    }
    let slack_bytes: usize = slack.iter().map(|s| s.1).sum();
    println!(
        "past the views' lengths: the bytes there are READABLE in this memory ({slack_bytes} bytes in {} places, holding {SLACK:#010x}, not zero{}); the translated function is built {}",
        slack.len(),
        match m.inner_views() {
            0 => String::new(),
            k => format!(
                "; {k} views end inside a captured range, and what follows them is other captured bytes"
            ),
        },
        if checked {
            "as the game builds it, CHECKED: it reads zero there and drops stores"
        } else {
            "UNCHECKED (not as the game builds it): it reads and stores there like the candidate"
        }
    );
    if stored != [0, 0] {
        println!(
            "past the views' lengths: bytes stored there: {} by the translated function, {} by the candidate ({stored_apart} not the same in both)",
            stored[0], stored[1]
        );
        total.differing += stored_apart;
        total.hard += stored_apart;
    }
    let reads_past = past[1] != 0 && past[0] == 0;
    if past[1] != 0 {
        println!(
            "THE CANDIDATE READS PAST THE END of a view: {} elements it leaves are others when the bytes past the views' lengths hold {PROBE:#010x} instead of {SLACK:#010x} (first: {past_first}){}",
            past[1],
            if past[0] == 0 {
                "; the translated function's do not change"
            } else {
                ""
            }
        );
    }
    if past[0] != 0 {
        println!(
            "the translated function reads past the end of a view too ({} elements change with the bytes there): {}",
            past[0],
            if checked {
                "through a root view, which has no length to check"
            } else {
                "it is built unchecked"
            }
        );
    }
    if unasked != 0 {
        println!(
            "({unasked} resources whose elements race were not asked whether they change with the bytes past the views' lengths)"
        );
    }

    // The times: `runs` measurements of `reps` dispatches each, turn about, after one warm-up
    // each. Between them only the pages some run above changed are put back.
    let mut dirty = std::collections::BTreeSet::new();
    for r in ours
        .runs
        .iter()
        .chain(&theirs.runs)
        .chain([&probe_t, &probe_c])
    {
        dirty.extend(r.pages.keys().copied());
    }
    drop((ours, theirs, probe_t, probe_c));
    m.restore_only(Some(dirty.iter().copied().collect()));
    let mut measured: Vec<(f64, f64)> = Vec::new();
    for measurement in 0..runs.max(1) {
        let (mut x_ms, mut y_ms) = (0.0, 0.0);
        for rep in 0..reps + usize::from(measurement == 0) {
            match (m.run(reference), m.run(candidate)) {
                (Ok(x), Ok(y)) if rep > 0 || measurement > 0 => {
                    x_ms += x;
                    y_ms += y;
                }
                (Ok(_), Ok(_)) => {}
                (x, y) => refuse(&format!(
                    "a timed run failed on the GPU: {}",
                    x.err().or(y.err()).unwrap_or_default()
                )),
            }
        }
        measured.push((x_ms, y_ms));
    }
    // (whether those runs wrote anywhere else: such pages were not put back between them)
    m.restore_only(None);
    let stale = m
        .data()
        .chunks(PAGE)
        .zip(base.chunks(PAGE))
        .enumerate()
        .filter(|(p, (now, was))| !dirty.contains(p) && now != was)
        .count();
    if stale != 0 {
        println!(
            "NOTE: the timed runs changed {stale} pages of memory no compared run had changed (threads racing); they were not put back between timed runs, so the times may be of other inputs"
        );
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            f64::NAN
        } else {
            (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
        }
    };
    let ratios: Vec<f64> = measured
        .iter()
        .map(|(x, y)| if *x > 0.0 { y / x } else { f64::NAN })
        .collect();
    let (least, most) = (
        ratios.iter().copied().fold(f64::INFINITY, f64::min),
        ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );

    let racing = match (total.racing, total.varying, total.beside) {
        (0, ..) => String::new(),
        (n, 0, 0) => format!(" ({n} RACING ELEMENTS NOT JUDGED)"),
        (n, v, 0) => format!(
            " ({n} RACING ELEMENTS NOT JUDGED, {v} OF THEM VARYING ONLY IN THE CANDIDATE'S RUNS)"
        ),
        (n, v, b) => format!(
            " ({n} RACING ELEMENTS NOT JUDGED, {v} OF THEM VARYING ONLY IN THE CANDIDATE'S RUNS, {b} MORE DIFFERING STEADILY BESIDE THEM)"
        ),
    };
    if total.racing != 0 {
        println!(
            "(resources whose elements race are not judged bit for bit: try --groups 1, or fewer groups, for a run without the race)"
        );
    }
    let unchecked = if checked {
        ""
    } else {
        " (AGAINST THE UNCHECKED FUNCTION, WHICH THE GAME DOES NOT RUN)"
    };
    let code = if total.differing == 0 && reads_past {
        println!(
            "VERDICT: DIFFERENT{racing} (THE CANDIDATE READS PAST THE END OF A VIEW: the same here only by what lies there; {} elements change with it){unchecked}",
            past[1]
        );
        1
    } else if total.differing == 0 {
        if wrote == 0 {
            println!(
                "VERDICT: SAME{racing} (BUT THE TRANSLATED FUNCTION WROTE NOTHING ON THIS MEMORY: NO EVIDENCE){unchecked}"
            );
        } else {
            println!("VERDICT: SAME{racing}{unchecked}");
        }
        0
    } else if total.hard == 0 && total.worst <= eps && !reads_past {
        println!(
            "VERDICT: SAME WITHIN {:.3e}{racing} ({} elements differ; the limit is --eps {eps:e}, on the lesser of the absolute and the relative difference){unchecked}",
            total.worst, total.differing
        );
        0
    } else {
        println!(
            "VERDICT: DIFFERENT{racing} ({} elements{}){unchecked}",
            total.differing,
            if past[1] != 0 {
                "; THE CANDIDATE READS PAST THE END OF A VIEW"
            } else {
                ""
            }
        );
        1
    };
    println!(
        "TIME: translated {:.3} ms candidate {:.3} ms ratio {:.3} (candidate / translated; the MEDIAN of {} measurements of GPU time summed over {reps} dispatches each; the ratios range from {least:.3} to {most:.3})",
        median(measured.iter().map(|m| m.0).collect()),
        median(measured.iter().map(|m| m.1).collect()),
        median(ratios.clone()),
        measured.len()
    );
    std::process::exit(code);
}

fn refuse(what: &str) -> ! {
    println!("VERDICT: NOT RUN ({what})");
    std::process::exit(2);
}

fn main() {
    let mut it = std::env::args().skip(1);
    let mut inputs: Vec<PathBuf> = Vec::new();
    let (mut groups, mut reps, mut seed, mut eps, mut tries, mut runs) =
        (8usize, 20usize, 1u64, 1e-4f64, 48u64, 5usize);
    let (mut unchecked, mut air, mut self_direct, mut direct_strides) =
        (false, false, false, false);
    let (mut capture, mut write_capture): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut indirect = false;
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} takes a value"));
        match a.as_str() {
            "--groups" => groups = value("--groups").parse().expect("--groups takes a number"),
            "--reps" => reps = value("--reps").parse().expect("--reps takes a number"),
            "--seed" => seed = value("--seed").parse().expect("--seed takes a number"),
            "--eps" => eps = value("--eps").parse().expect("--eps takes a number"),
            "--capture" => capture = Some(PathBuf::from(value("--capture"))),
            "--write-capture" => write_capture = Some(PathBuf::from(value("--write-capture"))),
            "--indirect" => indirect = true,
            "--runs" => {
                runs = value("--runs")
                    .parse::<usize>()
                    .expect("--runs takes a number")
                    .max(1)
            }
            "--unchecked" => unchecked = true,
            "--air" => air = true,
            "--self-direct" => self_direct = true,
            "--direct-strides" => direct_strides = true,
            "--tries" => {
                tries = value("--tries")
                    .parse::<u64>()
                    .expect("--tries takes a number")
                    .max(1)
            }
            other if other.starts_with("--") => panic!("unknown option {other}"),
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    // (`--self-direct`: the candidate is the container itself, translated for direct bind.)
    if self_direct && inputs.len() == 1 {
        inputs.push(PathBuf::new());
    }
    let [container_path, candidate_path] = inputs.as_slice() else {
        eprintln!(
            "usage: xsm-kdiff <container.dxbc> <candidate.metal | candidate.metallib> [--groups n] [--reps n] [--runs n] [--seed n] [--tries n] [--eps x] [--unchecked] [--air] [--capture <dir>/<hash>/<k> | --write-capture <dir> [--indirect]]\n       xsm-kdiff <container.dxbc> --self-direct --capture <dir>/<hash>/<k> [--air] ...   (the candidate: the container translated for direct bind)"
        );
        std::process::exit(2);
    };
    let container = std::fs::read(container_path).expect("the container");
    // (as `xsm-msl` and `Translator` set them: Apple GPUs run 32 lanes and have no 64-bit floats)
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_doubles(false);
    // The game's own configuration for a compute program (`victory-gpu/src/metal/shader.rs`
    // `translator_for(true, ..)` and `Translator::direct`): the bounds checks are bit 0 of
    // `XH_SHADER_METAL_COMPAT`, 1 unless set; root views are root descriptors; nothing else
    // of `MslConfig` applies to compute. `--unchecked`: without the checks, as this tool
    // built its reference until 2026-12-01.
    let compat = std::env::var("XH_SHADER_METAL_COMPAT")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(1);
    let checked = !unchecked && compat & 1 != 0;
    let config = MslConfig {
        bounds_check: checked,
        ..MslConfig::default()
    };
    let (host, translated) = match std::panic::catch_unwind(|| translate_msl(&container, &config)) {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => refuse(&format!("the container has no Metal source form: {e}")),
        Err(_) => refuse("the translator panicked"),
    };
    let reflection: serde_json::Value =
        serde_json::from_str(&translated.reflection_json).expect("the reflection");
    let Some(tg) = reflection["state"]["tg_size"].as_array() else {
        refuse("not a compute program (no thread group size in its reflection)")
    };
    let threads: Vec<usize> = tg
        .iter()
        .map(|v| v.as_u64().unwrap_or(1).max(1) as usize)
        .collect();
    let threads = [threads[0], threads[1], threads[2]];
    let aliases = aliases(&translated.source).unwrap_or_else(|e| refuse(&e));

    // What the bench cannot make up: title memory by address.
    for u in &host.user_data {
        if let RootType::Other(code) = u.root
            && code != victory_shader::emit::USER_VIEW_BIAS
            && code != victory_shader::emit::USER_DISPATCH_THREADS_X
        {
            refuse(&format!(
                "the program reads host-computed user data (code {code:#x}, dword {}): title memory by address, which the bench cannot make up",
                u.index
            ));
        }
    }
    for l in &translated.root_locations {
        if matches!(l.0, 2..=4) && (l.2 == 253 || l.2 == 254) {
            refuse(&format!(
                "the program reads title memory by address (the translator's root view {}), which the bench cannot make up",
                l.2
            ));
        }
        if l.0 == 0 && l.1 != u32::MAX {
            refuse(&format!(
                "the program has a root view bound as a table (register {}): not a form `xsm-msl --dump` writes",
                l.2
            ));
        }
    }

    let device = metal::system_default_device().expect("a Metal device");
    let shared = MTLResourceOptions::StorageModeShared;
    let buffer = |bytes: usize, what: &str| {
        device
            .newBufferWithLength_options(bytes, shared)
            .unwrap_or_else(|| panic!("{what}"))
    };
    let has_strides = translated
        .root_locations
        .iter()
        .any(|l| matches!(l.0, 2..=4) && l.2 == 255);
    let mut bench = Bench {
        queue: device.newCommandQueue().expect("a command queue"),
        data: buffer(REGIONS * STEP, "the data"),
        heap: buffer(HEAP * 24, "the view heap"),
        samplers: buffer(HEAP * 24, "the sampler heap"),
        args: buffer(16 << 10, "the arguments"),
        notes: buffer(NOTES * 4, "the notes"),
        strides: has_strides.then(|| {
            buffer(
                victory_shader::emit::SLOT_STRIDES_BYTES as usize,
                "the strides",
            )
        }),
        statics: buffer(64 * 24, "the immediate samplers"),
        float: if device.supports32BitFloatFiltering() {
            Format::F32
        } else {
            Format::F16
        },
        aliases,
        regions: Vec::new(),
        slots: BTreeMap::new(),
        sampler_slots: BTreeMap::new(),
        kept: Vec::new(),
        groups: [
            groups.max(1),
            if threads[1] > 1 { groups.max(1) } else { 1 },
            if threads[2] > 1 {
                groups.clamp(1, 4)
            } else {
                1
            },
        ],
        threads,
        seed,
        first_seed: true,
        device,
    };
    // Every slot's buffer view has elements of four bytes; no slot has a title address.
    if let Some(s) = &bench.strides {
        let m = bytes(s);
        m.fill(0);
        for d in m[..4 * victory_shader::emit::SLOT_STRIDES_COUNT as usize].chunks_exact_mut(4) {
            d.copy_from_slice(&4u32.to_le_bytes());
        }
    }
    // The immediate samplers as the host makes them of the program's descriptions.
    for n in 0..64 {
        let s = host
            .static_samplers
            .get(n)
            .and_then(|s| static_sampler(&bench.device, s))
            .or_else(|| plain_sampler(&bench.device, true, false))
            .expect("a sampler");
        put64(
            &mut bytes(&bench.statics)[n * 24..],
            0,
            id(s.gpuResourceID()),
        );
        bench.kept.push(s);
    }

    // The three functions.
    let pipeline = |library: Result<
        Retained<ProtocolObject<dyn objc2_metal::MTLLibrary>>,
        String,
    >,
                    what: &str|
     -> Pipeline {
        let made = library.and_then(|library| {
            // (A library says by its entry point's name which binding it was written for.)
            let direct = library
                .newFunctionWithName(&NSString::from_str(victory_shader::emit::MSL_ENTRY_DIRECT));
            let is_direct = direct.is_some();
            let function = direct
                .or_else(|| {
                    library
                        .newFunctionWithName(&NSString::from_str(victory_shader::emit::MSL_ENTRY))
                })
                .ok_or("no function main0 or main0_abi2")?;
            let state = bench
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| e.localizedDescription().to_string())?;
            if is_direct {
                DIRECT_PIPELINES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(Retained::as_ptr(&state) as *const c_void as usize);
            }
            Ok(state)
        });
        made.unwrap_or_else(|e| {
            refuse(&format!(
                "{what} makes no pipeline: {}",
                e.lines().take(6).collect::<Vec<_>>().join(" | ")
            ))
        })
    };
    // The reference: the source compiled on the device with the options the game's direct
    // chain compiles with, or (`--air`, the game under `XH_SHADER_BACKEND=air`) the program
    // in Metal's intermediate form through the toolchain's `air-as`, `air-opt -O2`, `metallib`.
    let reference = if air {
        let text = match std::panic::catch_unwind(|| {
            translate_msl(
                &container,
                &MslConfig {
                    air: true,
                    ..config
                },
            )
        }) {
            Ok(Ok((_, t))) if t.root_locations == translated.root_locations => t.source,
            Ok(Ok(_)) => {
                refuse("--air: the intermediate form binds another argument buffer than the source")
            }
            Ok(Err(e)) => refuse(&format!(
                "--air: the container has no intermediate form: {e}"
            )),
            Err(_) => refuse("--air: the translator panicked"),
        };
        let Some(compiler) = xenora_shader_metal::msl::compiler() else {
            refuse("--air: no Metal toolchain (xcrun finds no `metal`; set DEVELOPER_DIR)")
        };
        let library =
            xenora_shader_metal::msl::compile_kept(None, compiler, &text).and_then(|lib| {
                bench
                    .device
                    .newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&lib))
                    .map_err(|e| e.localizedDescription().to_string())
            });
        pipeline(library, "the translated program's intermediate form")
    } else {
        pipeline(
            metal::Function::library_from_source(&bench.device, &translated.source),
            "the translated source",
        )
    };
    println!(
        "reference: the translated function {}, {}",
        if checked {
            "with CHECKED buffer loads and stores, as the game builds compute programs (XH_SHADER_METAL_COMPAT bit 0)"
        } else {
            "UNCHECKED (--unchecked or XH_SHADER_METAL_COMPAT without bit 0): NOT what the game runs"
        },
        if air {
            "from Metal's intermediate form (--air: the game under XH_SHADER_BACKEND=air)"
        } else {
            "from its Metal source, compiled on the device (the game under XH_SHADER_BACKEND=msl; --air for the other)"
        }
    );
    let noting_source = instrumented(&translated.source, &bench.aliases, bench.notes.gpuAddress())
        .unwrap_or_else(|e| refuse(&e));
    // (`XSM_KDIFF_DUMP=<dir>`: the two sources as compiled here, to read)
    if let Some(dir) = std::env::var_os("XSM_KDIFF_DUMP") {
        let dir = PathBuf::from(dir);
        let _ = std::fs::write(dir.join("translated.metal"), &translated.source);
        let _ = std::fs::write(dir.join("instrumented.metal"), &noting_source);
    }
    let noting = pipeline(
        metal::Function::library_from_source(&bench.device, &noting_source),
        "the instrumented source",
    );
    let candidate = if self_direct {
        let direct_config = MslConfig {
            air: true,
            direct_bind: true,
            direct_strides,
            ..config
        };
        let text = match std::panic::catch_unwind(|| translate_msl(&container, &direct_config)) {
            Ok(Ok((_, t))) if t.root_locations == translated.root_locations => t.source,
            Ok(Ok(_)) => refuse(
                "--self-direct: the direct-bind form binds another argument buffer than the source",
            ),
            Ok(Err(e)) => refuse(&format!(
                "--self-direct: the container has no direct-bind form: {e}"
            )),
            Err(_) => refuse("--self-direct: the translator panicked"),
        };
        if let Some(dir) = std::env::var_os("XSM_KDIFF_DUMP") {
            let _ = std::fs::write(PathBuf::from(dir).join("direct.ll"), &text);
        }
        let Some(compiler) = xenora_shader_metal::msl::compiler() else {
            refuse("--self-direct: no Metal toolchain (xcrun finds no `metal`; set DEVELOPER_DIR)")
        };
        let library =
            xenora_shader_metal::msl::compile_kept(None, compiler, &text).and_then(|lib| {
                bench
                    .device
                    .newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&lib))
                    .map_err(|e| e.localizedDescription().to_string())
            });
        println!(
            "candidate: the container translated for DIRECT BIND (the title's 32-byte records, the page table, the texture table{}), from Metal's intermediate form",
            if direct_strides {
                "; stride words and view addresses from the records"
            } else {
                ""
            }
        );
        pipeline(library, "the direct-bind form")
    } else if candidate_path.extension().is_some_and(|e| e == "metallib") {
        let data = std::fs::read(candidate_path).expect("the candidate");
        pipeline(
            bench
                .device
                .newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&data))
                .map_err(|e| e.localizedDescription().to_string()),
            "the candidate library",
        )
    } else {
        let source = std::fs::read_to_string(candidate_path).expect("the candidate");
        pipeline(
            metal::Function::library_from_source(&bench.device, &source),
            "the candidate source",
        )
    };

    // A captured dispatch's memory (`CAPTURE.md`) in place of made-up memory.
    if let Some(dir) = &capture {
        let replay = Replay::load(
            &bench.device,
            dir,
            &translated,
            &host,
            threads,
            &hash_of(container_path),
        )
        .unwrap_or_else(|e| {
            refuse(&format!(
                "the capture {} cannot be replayed: {e}",
                dir.display()
            ))
        });
        judge(
            &replay, &reference, &candidate, reps, runs, eps, true, checked,
        );
    }

    if is_direct(&candidate) || is_direct(&reference) {
        refuse(
            "a direct-bind function is replayed over a capture only (--capture): the made-up memory has no records",
        );
    }
    // The memory: of the seeds the bench can serve, the one the translated function writes
    // most from.
    let mut refusals = Vec::new();
    let mut best: Option<((usize, usize), u64)> = None;
    for attempt in 0..tries {
        match bench.prepare(seed + attempt, attempt == 0, &translated, &host, &noting) {
            Ok(_) => {
                let n = bench.writes(&reference).unwrap_or_else(|e| {
                    refuse(&format!("the translated function failed on the GPU: {e}"))
                });
                // (then the one that reaches most descriptors: the longest way through the program)
                let score = (n, bench.slots.len());
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, seed + attempt));
                }
            }
            Err(e) if e.starts_with("GPU: ") => {
                refuse(&format!("the instrumented run failed on the {e}"))
            }
            Err(e) => refusals.push(format!("seed {} given up: {e}", seed + attempt)),
        }
    }
    if let Some(r) = refusals.first() {
        println!(
            "{} of {tries} seeds given up; the first: {r}",
            refusals.len()
        );
    }
    let Some((_, chosen)) = best else {
        refuse(&format!(
            "no memory the bench could make up in {tries} seeds; the last: {}",
            refusals.last().map_or("", |s| s.as_str())
        ))
    };
    let (rounds, tables) = bench
        .prepare(chosen, chosen == seed, &translated, &host, &noting)
        .unwrap_or_else(|e| refuse(&format!("seed {chosen} could not be made again: {e}")));
    let seed = chosen;

    let made: Vec<(usize, &Slot)> = bench
        .slots
        .iter()
        .filter(|(s, _)| **s < LIMIT)
        .map(|(s, x)| (*s, x))
        .collect();
    println!(
        "{}: threads {:?}, groups {:?}, seed {seed}, {} descriptor tables, {} view slots reached ({} buffers, {} typed buffers, {} textures of which {} written), {} heap samplers, {} immediate samplers, found in {rounds} rounds",
        container_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        bench.threads,
        bench.groups,
        tables,
        made.len(),
        made.iter().filter(|(_, s)| s.kinds & 1 != 0).count(),
        made.iter()
            .filter(|(_, s)| s.tex.as_ref().is_some_and(|t| t.shape == Shape::Buffer))
            .count(),
        made.iter()
            .filter(|(_, s)| s.tex.as_ref().is_some_and(|t| t.shape != Shape::Buffer))
            .count(),
        bench.written().count(),
        bench.sampler_slots.keys().filter(|s| **s < LIMIT).count(),
        host.static_samplers.len(),
    );

    if let Some(dir) = &write_capture {
        if let Err(e) = bench.reset().and_then(|()| {
            bench.write_capture(dir, &translated, &hash_of(container_path), indirect)
        }) {
            refuse(&format!("--write-capture: {e}"));
        }
        println!(
            "the made-up memory written as a capture to {}",
            dir.display()
        );
    }
    judge(
        &bench, &reference, &candidate, reps, runs, eps, false, checked,
    );
}

/// The program's hash as its container's file name gives it.
fn hash_of(container: &std::path::Path) -> String {
    container
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .split('.')
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn jq(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn jwords(m: &[u8]) -> String {
    let w = |i: usize| u64::from_le_bytes(m[8 * i..8 * i + 8].try_into().unwrap());
    format!("[\"{:#x}\",\"{:#x}\",\"{:#x}\"]", w(0), w(1), w(2))
}

impl Bench {
    /// The memory as reset, in the format of a captured dispatch (`CAPTURE.md`).
    fn write_capture(
        &self,
        dir: &std::path::Path,
        translated: &MslOutput,
        hash: &str,
        indirect: bool,
    ) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let write = |name: &str, b: &[u8]| {
            std::fs::write(dir.join(name), b).map_err(|e| format!("{name}: {e}"))
        };
        let args = bytes(&self.args);
        let size = translated
            .root_locations
            .iter()
            .map(|l| l.3 as usize + l.4 as usize)
            .max()
            .unwrap_or(0);
        write("args.bin", &args[..size])?;
        let mut entries = Vec::new();
        for l in &translated.root_locations {
            let (at, head) = (
                l.3 as usize,
                format!("{{\"offset\":{},\"size\":{}", l.3, l.4),
            );
            entries.push(match (l.0, l.2) {
                (1, _) => format!("{head},\"kind\":\"user_data\",\"dwords\":{}}}", l.4 / 4),
                (0, _) => format!("{head},\"kind\":\"static_samplers\",\"count\":64}}"),
                (_, 255) => {
                    let strides = bytes(self.strides.as_ref().ok_or("no strides")?);
                    write("strides.bin", strides)?;
                    format!("{head},\"kind\":\"strides\",\"file\":\"strides.bin\",\"length\":{}}}", strides.len())
                }
                (kind, slot) => format!(
                    "{head},\"kind\":\"root_view\",\"slot\":{slot},\"view\":\"{}\",\"is\":\"memory\",\"address\":\"{:#x}\",\"length\":{REGION},\"truncated\":false}}",
                    ["", "", "Cbv", "Srv", "Uav"][kind as usize],
                    u64::from_le_bytes(args[at..at + 8].try_into().unwrap())
                ),
            });
        }
        let mut memory = Vec::new();
        for r in 0..self.regions.len() {
            write(
                &format!("m{r}.bin"),
                &bytes(&self.data)[r * STEP..r * STEP + REGION],
            )?;
            memory.push(format!(
                "{{\"address\":\"{:#x}\",\"length\":{REGION},\"file\":\"m{r}.bin\",\"place\":0}}",
                self.region_address(r)
            ));
        }
        let mut views = Vec::new();
        for (&slot, s) in self.slots.iter().filter(|(slot, _)| **slot < LIMIT) {
            let writes = self
                .aliases
                .iter()
                .enumerate()
                .any(|(k, a)| a.write && s.kinds >> (k + 1) & 1 != 0);
            let head = format!(
                "{{\"slot\":{slot},\"from\":\"made up\",\"access\":\"{}\",\"entry\":{}",
                if writes { "uav" } else { "srv" },
                jwords(&bytes(&self.heap)[slot * 24..slot * 24 + 24])
            );
            let memory = s.region.map_or(String::new(), |r| {
                format!(
                    ",\"address\":\"{:#x}\",\"length\":{REGION}",
                    self.region_address(r)
                )
            });
            views.push(match &s.tex {
                Some(t) if t.shape == Shape::Buffer => format!("{head},\"is\":\"typed\"{memory},\"first\":0,\"format\":{},\"element_bytes\":4,\"writes\":{writes},\"rgb32f\":false}}", t.texture.pixelFormat().0),
                Some(t) => {
                    let levels = t.texture.mipmapLevelCount();
                    let n = t.format.texel_bytes();
                    let (mut content, mut described) = (Vec::new(), Vec::new());
                    for level in 0..levels {
                        let (w, h, d) = ((t.size[0] >> level).max(1), (t.size[1] >> level).max(1), (t.size[2] >> level).max(1));
                        content.extend(self.download_level(t, level));
                        described.push(format!("{{\"width\":{w},\"height\":{h},\"depth\":{d},\"bytes_per_row\":{},\"rows\":{h}}}", w * n));
                    }
                    write(&format!("t{slot}.bin"), &content)?;
                    format!(
                        "{head},\"is\":\"texture\"{memory},\"type\":{},\"format\":{},\"width\":{},\"height\":{},\"depth\":{},\"mips\":{levels},\"array\":{},\"samples\":1,\"usage\":{},\"stand_in\":false,\"file\":\"t{slot}.bin\",\"element_bytes\":{n},\"block\":1,\"images\":{},\"levels\":[{}]}}",
                        t.texture.textureType().0,
                        t.texture.pixelFormat().0,
                        t.size[0],
                        t.size[1],
                        t.size[2],
                        t.texture.arrayLength(),
                        t.texture.usage().0,
                        t.size[3],
                        described.join(",")
                    )
                }
                None if s.region.is_some() => format!("{head},\"is\":\"buffer\"{memory}}}"),
                None => format!("{head},\"is\":\"null\"}}"),
            });
        }
        let mut samplers = Vec::new();
        for (&slot, (kinds, _)) in self.sampler_slots.iter().filter(|(slot, _)| **slot < LIMIT) {
            // (`plain_sampler`: clamping; linear in an even slot, point in an odd one; kinds 2 compares, less or equal)
            let filter = if slot % 2 == 0 { 0x15 } else { 0 } | if *kinds == 2 { 0x80 } else { 0 };
            samplers.push(format!(
                "{{\"slot\":{slot},\"from\":\"made up\",\"entry\":{},\"is\":\"sampler\",\"filter\":{filter},\"address\":[3,3,3],\"anisotropy\":1,\"comparison\":4,\"border_bits\":[0,0,0,0],\"min_lod_bits\":0,\"max_lod_bits\":{},\"bias_bits\":0}}",
                jwords(&bytes(&self.samplers)[slot * 24..slot * 24 + 24]),
                1000f32.to_bits()
            ));
        }
        // (An indirect dispatch as the host captures one: the records as they lie in memory, 16
        // bytes apart, of which the host runs the first: the second has a zero, the third is a
        // slot nothing filled.)
        let (call, indirect_json) = if indirect {
            let g = self.groups.map(|n| n as u32);
            let each = [g, [0, g[1], g[2]], [u32::MAX; 3]];
            let mut records = Vec::new();
            for (i, r) in each.iter().enumerate() {
                records.resize(i * 16, 0xee);
                records.extend(r.iter().flat_map(|w| w.to_le_bytes()));
            }
            write("records.bin", &records)?;
            let described: Vec<String> = each
                .iter()
                .zip(["valid", "empty", "invalid"])
                .map(|(r, status)| {
                    format!(
                        "{{\"raw\":[{},{},{}],\"groups\":{},\"status\":\"{status}\"}}",
                        r[0],
                        r[1],
                        r[2],
                        if status == "valid" {
                            format!("[{},{},{}]", r[0], r[1], r[2])
                        } else {
                            "[0,0,0]".to_owned()
                        }
                    )
                })
                .collect();
            (
                "indirect",
                format!(
                    "{{\"kind\":2,\"stride\":16,\"max\":3,\"title_address\":\"0x0\",\"count_address\":\"0x0\",\"read\":\"made-up\",\"title_differs\":false,\"file\":\"records.bin\",\"length\":{},\"records\":[{}]}}",
                    records.len(),
                    described.join(",")
                ),
            )
        } else {
            ("dispatch", "null".to_owned())
        };
        let meta = format!(
            "{{\n\"version\":3,\n\"source\":\"xsm-kdiff --write-capture (made-up memory, seed {})\",\n\"hash\":{},\n\"index\":0,\n\"frame\":0,\n\"seconds\":0,\n\"call\":\"{call}\",\n\"indirect\":{indirect_json},\n\"threads_per_group\":[{},{},{}],\n\"groups\":[[{},{},{}]],\n\"threads_x\":0,\n\"args\":{{\"file\":\"args.bin\",\"size\":{size},\"entries\":[{}]}},\n\"root\":[],\n\"memory\":[{}],\n\"view_heap\":{{\"slots\":{HEAP},\"null\":[\"0x0\",\"0x0\",\"0x0\"],\"whole\":null}},\n\"sampler_heap\":{{\"slots\":{HEAP}}},\n\"views\":[\n{}\n],\n\"samplers\":[\n{}\n],\n\"notes\":[],\n\"unsupported\":[]\n}}\n",
            self.seed,
            jq(hash),
            self.threads[0],
            self.threads[1],
            self.threads[2],
            self.groups[0],
            self.groups[1],
            self.groups[2],
            entries.join(","),
            memory.join(","),
            views.join(",\n"),
            samplers.join(",\n")
        );
        write("meta.json", meta.as_bytes())
    }
}

/// A texture of a captured dispatch.
struct RTex {
    slot: usize,
    texture: Texture,
    write: bool,
    /// Per level: width, height, depth, bytes a row, rows.
    levels: Vec<[usize; 5]>,
    /// Slices (layers, cube faces) of each level.
    images: usize,
    /// What the blits fill and read: the texture, or, for a stencil plane, the depth and
    /// stencil texture it is a view of.
    store: Texture,
    /// The plane a blit takes of a depth and stencil texture.
    option: objc2_metal::MTLBlitOption,
    /// As captured: level after level, in each slice after slice.
    content: Vec<u8>,
    element: usize,
    comp: Comp,
    what: String,
}

/// The pipelines whose function is a direct-bind one (`main0_abi2`), by address.
static DIRECT_PIPELINES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

fn is_direct(pipeline: &Pipeline) -> bool {
    DIRECT_PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&(Retained::as_ptr(pipeline) as *const c_void as usize))
}

/// What a direct-bind function reads in place of the 24-byte heap (`victory_shader::emit::direct`,
/// `DESIGN-BINDING.md`), made of the same capture: every 24-byte entry the old binding reads
/// has its 32-byte record here, over the same memory and the same textures.
struct Direct {
    /// Buffer 0: the addresses of the three below, the first page, the null buffer.
    root: Buffer,
    records: Buffer,
    pages: Buffer,
    textures: Buffer,
    /// Records by kind, for the line: buffers, typed buffers, textures.
    counts: [usize; 3],
}

/// The title address the replay gives the first byte of its memory: not on a page's start,
/// so that a translation that drops the bytes inside the page shows.
const DIRECT_BASE: u64 = 0x70_1234_5000;
/// The first page of the page table's high segment.
const DIRECT_PAGE0: u64 = 0x6f_0000_0000 >> 16;
/// Where the null buffer lies for records that name it with a length.
const DIRECT_NULL: u64 = 0x70_0100_0000;

impl Direct {
    /// From the heap of 24-byte entries as the replay built it: `typed` and `textured` are
    /// the slots whose entry is a typed buffer's and a texture's.
    fn of(
        device: &metal::Device,
        replay: &Replay,
        typed: &std::collections::HashSet<usize>,
        textured: &std::collections::HashSet<usize>,
    ) -> Result<Direct, String> {
        use victory_shader::emit::direct as d;
        let shared = MTLResourceOptions::StorageModeShared;
        let buffer = |n: usize, what: &str| {
            device
                .newBufferWithLength_options(n.max(16), shared)
                .ok_or_else(|| format!("no buffer for {what} ({n} bytes)"))
        };
        let slots = replay.heap.length() / 24;
        let out = Direct {
            root: buffer(d::ROOT_BYTES as usize, "the root block")?,
            records: buffer(slots * d::RECORD_BYTES as usize, "the view records")?,
            pages: buffer(d::PAGE_TABLE_BYTES as usize, "the page table")?,
            textures: buffer(
                (d::TEXTURE_IDS * d::TEXTURE_ENTRY_BYTES) as usize,
                "the texture table",
            )?,
            counts: [0; 3],
        };
        let mut out = out;
        for b in [&out.root, &out.records, &out.pages, &out.textures] {
            bytes(b).fill(0);
        }
        // The page table: the replay's memory is one buffer, so page `p` of its title
        // addresses is at the buffer's address less the base's place in its page.
        let (data, len) = (replay.data.gpuAddress(), replay.data.length() as u64);
        let page_entry = |pages: &mut [u8], va: u64, gpu: u64| {
            let at = d::page_entry(va, DIRECT_PAGE0);
            assert!(at != d::NO_PAGE, "a replay address outside the page table");
            put64(pages, at as usize * 8, gpu);
        };
        let mut va = DIRECT_BASE & !0xffff;
        while va < DIRECT_BASE + len {
            page_entry(
                bytes(&out.pages),
                va,
                data.wrapping_add(va).wrapping_sub(DIRECT_BASE),
            );
            va += 1 << 16;
        }
        // (The null buffer is 64 KiB: one page, and the next page's entry stays 0.)
        page_entry(bytes(&out.pages), DIRECT_NULL, replay.null.gpuAddress());
        // The texture table: the null texture at the eight null ids, then one id a slot.
        let (null_buffer, null_texture) = (
            replay.null.gpuAddress(),
            id(replay.null_texture.gpuResourceID()),
        );
        for i in 0..8 {
            put64(
                bytes(&out.textures),
                i * d::TEXTURE_ENTRY_BYTES as usize,
                null_texture,
            );
        }
        // (Typed buffers' ids lie below 2^16: they share a record dword with the address.)
        let (mut next_typed, mut next_id) = (8usize, d::TYPED_IDS as usize);
        let heap = bytes(&replay.heap);
        for slot in 0..slots {
            let w = |i: usize| {
                u64::from_le_bytes(
                    heap[slot * 24 + 8 * i..slot * 24 + 8 * i + 8]
                        .try_into()
                        .unwrap(),
                )
            };
            let (address, resource, meta) = (w(0), w(1), w(2));
            let is_typed = typed.contains(&slot);
            let is_texture = textured.contains(&slot);
            // (The slot's stride word as the host had it: its stride and format-kind bits.)
            let mut stride_bits = 0u32;
            if let Some(strides) = &replay.strides
                && slot < victory_shader::emit::SLOT_STRIDES_COUNT as usize
            {
                let word = dword(bytes(strides), slot);
                stride_bits |= (word & 0xffff) << d::STRIDE_SHIFT;
                if word & victory_shader::emit::VIEW_INTEGER != 0 {
                    stride_bits |= d::FLAG_INTEGER;
                }
                if word & victory_shader::emit::VIEW_SIGNED != 0 {
                    stride_bits |= d::FLAG_SIGNED;
                }
            }
            let record = &mut bytes(&out.records)[slot * d::RECORD_BYTES as usize..]
                [..d::RECORD_BYTES as usize];
            let put = |record: &mut [u8], dword: usize, v: u32| {
                record[dword * 4..dword * 4 + 4].copy_from_slice(&v.to_le_bytes())
            };
            if !is_typed && !is_texture && address == null_buffer && meta as u32 == 0 {
                // (No view here: the record stays without a tag, which reads as the null of
                // whatever is asked. But a slot the host had a stride word for, and the
                // capture no content, is a buffer view of no length: its word still reads.)
                if stride_bits != 0 {
                    put(record, 0, d::TAG);
                    put(record, 3, d::KIND_BUFFER | stride_bits);
                    put(record, 7, d::NO_PAGE as u32);
                }
                continue;
            }
            put(record, 0, d::TAG);
            if is_texture {
                assert!(
                    next_id < d::TEXTURE_IDS as usize,
                    "more texture views than the texture table has ids"
                );
                let entry = &mut bytes(&out.textures)[next_id * d::TEXTURE_ENTRY_BYTES as usize..];
                put64(entry, 0, resource);
                // (least level: the low dword of the old entry's third word, a float's bits)
                entry[8..12].copy_from_slice(&(meta as u32).to_le_bytes());
                put(record, 3, d::KIND_TEXTURE);
                put(record, 4, next_id as u32);
                next_id += 1;
                out.counts[2] += 1;
                continue;
            }
            // A buffer view: where its first byte is in the replay's title addresses.
            let title = if address >= data && address < data + len {
                DIRECT_BASE + (address - data)
            } else if address == null_buffer {
                DIRECT_NULL
            } else {
                return Err(format!(
                    "view slot {slot}: its entry's address {address:#x} is neither in the replay's memory nor the null buffer"
                ));
            };
            let mut d3 = d::KIND_BUFFER;
            let mut typed_id = 0u32;
            if is_typed {
                assert!(
                    next_typed < d::TYPED_IDS as usize,
                    "more typed buffer views than the texture table has ids for"
                );
                let entry =
                    &mut bytes(&out.textures)[next_typed * d::TEXTURE_ENTRY_BYTES as usize..];
                put64(entry, 0, resource);
                // (flags: the first element of the texture-buffer view, the old entry's bits 39..32)
                entry[12..16].copy_from_slice(&((meta >> 32) as u32 & 0xff).to_le_bytes());
                // (Any format number: the emitter only asks whether there is one, while typed
                // buffers are texture-buffer objects.)
                d3 |= 0x7f << d::FORMAT_SHIFT;
                typed_id = next_typed as u32;
                next_typed += 1;
                out.counts[1] += 1;
            } else {
                out.counts[0] += 1;
            }
            put(record, 3, d3 | stride_bits);
            put(record, 4, title as u32);
            put(record, 5, (title >> 32) as u32 & 0xffff | typed_id << 16);
            put(record, 6, meta as u32);
            put(record, 7, d::page_entry(title, DIRECT_PAGE0) as u32);
        }
        out.check(replay, typed, textured)?;
        let root = bytes(&out.root);
        put64(root, d::ROOT_HEAP as usize, out.records.gpuAddress());
        put64(root, d::ROOT_PAGES as usize, out.pages.gpuAddress());
        put64(root, d::ROOT_TEXTURES as usize, out.textures.gpuAddress());
        put64(root, d::ROOT_PAGE0 as usize, DIRECT_PAGE0);
        put64(root, d::ROOT_NULL as usize, null_buffer);
        Ok(out)
    }
}

impl Direct {
    /// Every slot resolved on the CPU the way a direct-bind function resolves it, against
    /// what its 24-byte entry says: the same address and length as a buffer, the same
    /// resource and least level as a texture or typed buffer. The first slots that do not
    /// agree are the error.
    fn check(
        &self,
        replay: &Replay,
        typed: &std::collections::HashSet<usize>,
        textured: &std::collections::HashSet<usize>,
    ) -> Result<(), String> {
        use victory_shader::emit::direct as d;
        let (heap, records, pages, textures) = (
            bytes(&replay.heap),
            bytes(&self.records),
            bytes(&self.pages),
            bytes(&self.textures),
        );
        let (null_buffer, null_texture) = (
            replay.null.gpuAddress(),
            id(replay.null_texture.gpuResourceID()),
        );
        let q = |m: &[u8], at: usize| u64::from_le_bytes(m[at..at + 8].try_into().unwrap());
        let mut wrong = Vec::new();
        for slot in 0..heap.len() / 24 {
            let (address, resource, meta) = (
                q(heap, slot * 24),
                q(heap, slot * 24 + 8),
                q(heap, slot * 24 + 16),
            );
            let r = &records[slot * d::RECORD_BYTES as usize..][..d::RECORD_BYTES as usize];
            let w = |i: usize| dword(r, i);
            let tagged = w(0) == d::TAG;
            let kind = w(3) & d::KIND_MASK;
            // As a buffer.
            let va = u64::from(w(4)) | u64::from(w(5) & 0xffff) << 32;
            let is = tagged && kind == d::KIND_BUFFER;
            let at = if is { u64::from(w(7)) } else { d::NO_PAGE };
            if is && w(6) != 0 && at != d::page_entry(va, DIRECT_PAGE0) && wrong.len() < 8 {
                wrong.push(format!(
                    "slot {slot}: the record's page-table entry {at} is not its address' ({})",
                    d::page_entry(va, DIRECT_PAGE0)
                ));
            }
            let entry = q(pages, at as usize * 8);
            let ok = entry != 0;
            let (p, len) = if ok {
                (entry.wrapping_add(va & 0xffff), w(6))
            } else {
                (null_buffer, 0)
            };
            // (What the 24-byte entry gives a buffer access: its address and the low dword of its third word.)
            let is_texture = textured.contains(&slot);
            if !is_texture && (p, len) != (address, meta as u32) && wrong.len() < 8 {
                wrong.push(format!("slot {slot} as a buffer: the entry {address:#x} + {} ({:#x} {resource:#x} {meta:#x}), the record {p:#x} + {len} (dwords {:x?})", meta as u32, address, (0..8).map(w).collect::<Vec<_>>()));
            }
            // As a texture or a typed buffer.
            let tex_id = if tagged && kind == d::KIND_TEXTURE {
                w(4)
            } else if tagged && kind == d::KIND_BUFFER && w(3) >> d::FORMAT_SHIFT & 255 != 0 {
                w(5) >> 16
            } else {
                0
            } as usize
                & (d::TEXTURE_IDS as usize - 1);
            let e = &textures[tex_id * d::TEXTURE_ENTRY_BYTES as usize..];
            let (t, least, first) = (q(e, 0), dword(e, 2), dword(e, 3) & 255);
            let want = if is_texture || typed.contains(&slot) {
                resource
            } else {
                null_texture
            };
            let want_least = if is_texture { meta as u32 } else { 0 };
            let want_first = if typed.contains(&slot) {
                (meta >> 32) as u32 & 255
            } else {
                0
            };
            if (t, least, first) != (want, want_least, want_first)
                && (is_texture
                    || typed.contains(&slot)
                    || resource == null_texture
                    || resource == 0)
                && wrong.len() < 8
            {
                wrong.push(format!("slot {slot} as a texture: the entry's resource {want:#x} least level bits {want_least:#x} first {want_first}, the record's {t:#x} {least:#x} {first}"));
            }
        }
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the direct-bind records do not resolve to what the 24-byte entries hold: {}",
                wrong.join("; ")
            ))
        }
    }
}

/// A captured dispatch's memory, rebuilt (`CAPTURE.md`).
struct Replay {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    heap: Buffer,
    samplers: Buffer,
    args: Buffer,
    statics: Buffer,
    strides: Option<Buffer>,
    /// Every captured range of memory, each where `ranges` says.
    data: Buffer,
    /// `data` as captured: the ranges, and [`SLACK`] between them.
    first: Vec<u8>,
    /// The parts of `data` between the ranges and after the last (start, bytes).
    gaps: Vec<(usize, usize)>,
    /// Views that end before their captured range does.
    inner: usize,
    /// The pages of `data` a restore puts back (`None`: all).
    dirty: std::cell::RefCell<Option<Vec<usize>>>,
    /// The same views for a direct-bind function.
    direct: Option<Direct>,
    /// What an entry without a view points at, as on the host: zeros, one texel.
    null: Buffer,
    null_texture: Texture,
    /// Name, place in `data`, bytes.
    ranges: Vec<(String, usize, usize)>,
    textures: Vec<RTex>,
    typed: Vec<(Texture, bool)>,
    widened: Vec<Buffer>,
    _kept: Vec<Sampler>,
    groups: Vec<[usize; 3]>,
    /// An indirect dispatch: its records as the host bounds them (three dwords each, zeros for
    /// one it does not run), each dispatched from this buffer, in order.
    indirect: Option<(Buffer, usize)>,
    threads: [usize; 3],
}

fn jhex(v: &serde_json::Value) -> u64 {
    v.as_str()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
        .or_else(|| v.as_u64())
        .unwrap_or(0)
}

fn jnum(v: &serde_json::Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

fn comp_of(format: usize) -> Comp {
    match format {
        // R32Float, RG32Float, RGBA32Float, Depth32Float, Depth32Float_Stencil8 (its depth)
        55 | 105 | 125 | 252 | 260 => Comp::F32,
        // R16Float, RG16Float, RGBA16Float
        25 | 65 | 115 => Comp::F16,
        53 | 103 | 123 => Comp::U32,
        54 | 104 | 124 => Comp::I32,
        _ => Comp::Bits,
    }
}

impl Replay {
    fn load(
        device: &metal::Device,
        dir: &std::path::Path,
        translated: &MslOutput,
        host: &HostShader,
        threads: [usize; 3],
        hash: &str,
    ) -> Result<Replay, String> {
        use serde_json::Value;
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"));
        let meta: Value =
            serde_json::from_slice(&read("meta.json")?).map_err(|e| format!("meta.json: {e}"))?;
        if !matches!(meta["version"].as_u64(), Some(1..=3)) {
            return Err(format!(
                "meta.json is version {}, this tool reads 1 to 3",
                meta["version"]
            ));
        }
        if meta["hash"].as_str() != Some(hash) {
            println!(
                "NOTE: the capture is of program {}, the container is {hash}",
                meta["hash"]
            );
        }
        let captured: Vec<usize> = meta["threads_per_group"]
            .as_array()
            .map(|a| a.iter().map(jnum).collect())
            .unwrap_or_default();
        if captured != threads {
            return Err(format!(
                "the captured program has thread groups of {captured:?}, the container's of {threads:?}"
            ));
        }
        let groups: Vec<[usize; 3]> = meta["groups"]
            .as_array()
            .ok_or("no groups")?
            .iter()
            .map(|g| [jnum(&g[0]), jnum(&g[1]), jnum(&g[2])])
            .collect();
        let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
        let shared = MTLResourceOptions::StorageModeShared;
        let buffer = |n: usize, what: &str| {
            device
                .newBufferWithLength_options(n.max(16), shared)
                .ok_or_else(|| format!("no buffer for {what} ({n} bytes)"))
        };

        // An indirect dispatch: the records as they lay in memory, bounded here as the host
        // bounds them (`victory-gpu/src/metal/indirect.rs` `bound`: a record with a zero runs
        // nothing; one of more than 65535 groups along an axis or 2^20 in all is not run).
        let mut indirect = None;
        if meta["indirect"].is_object() {
            let (raw, stride) = (
                read(meta["indirect"]["file"].as_str().unwrap_or("records.bin"))?,
                jnum(&meta["indirect"]["stride"]).max(12),
            );
            // (Format 3: where the records were read. Format 2 read title memory on the CPU.)
            match (
                meta["indirect"]["read"].as_str(),
                meta["indirect"]["title_differs"].as_bool(),
            ) {
                (Some("gpu"), Some(true)) => println!(
                    "NOTE: the records are the GPU's; the capture says title memory read on the CPU held other bytes (`title` of each record in meta.json)"
                ),
                (Some("gpu"), _) => println!(
                    "indirect records: as the GPU held them (read back from the host's buffer); the CPU's read of title memory agreed"
                ),
                (Some("cpu"), _) => println!(
                    "NOTE: the records were read on the CPU only ({})",
                    meta["indirect"]["why_cpu"]
                        .as_str()
                        .unwrap_or("no reason given")
                ),
                (Some(other), _) => println!("indirect records: read \"{other}\""),
                (None, _) => println!(
                    "NOTE: a capture of format 2 or older: its records are the CPU's read of title memory, which may not be what the GPU held"
                ),
            }
            let count = if raw.len() < 12 {
                0
            } else {
                (raw.len() - 12) / stride + 1
            };
            let slots = buffer(count * 12, "the indirect records")?;
            let mut runs = Vec::new();
            for i in 0..count {
                let r: [u32; 3] = std::array::from_fn(|w| dword(&raw[i * stride..], w));
                let run = !r.contains(&0)
                    && r.iter().all(|&n| n <= 65535)
                    && r.iter().map(|&n| u64::from(n)).product::<u64>() <= 1 << 20;
                let bounded = if run { r } else { [0; 3] };
                for (w, n) in bounded.iter().enumerate() {
                    bytes(&slots)[i * 12 + w * 4..][..4].copy_from_slice(&n.to_le_bytes());
                }
                if run {
                    runs.push(r.map(|n| n as usize));
                }
                println!(
                    "indirect record {i} of {count}: {r:?}{}",
                    if run { "" } else { " (not run)" }
                );
            }
            if runs != groups {
                println!(
                    "NOTE: the capture's `groups` {groups:?} are not what its records bound to here ({runs:?}): the records are what is dispatched"
                );
            }
            indirect = Some((slots, count));
        } else if meta["call"].as_str() == Some("indirect") {
            println!(
                "NOTE: an indirect dispatch captured without its records (format 1): `groups` is dispatched"
            );
        }

        // The memory: every range at a place of its own, on its address's alignment in a page.
        // (Each range is read from its file straight to its place: no file is held whole, and
        // the block is sized once. Two copies of the memory are all a replay keeps: this one
        // and the Metal buffer the functions run over.)
        let ranges: Vec<(u64, usize, String, usize)> = list(&meta["memory"])
            .iter()
            .map(|m| {
                (
                    jhex(&m["address"]),
                    jnum(&m["length"]),
                    m["file"].as_str().unwrap_or_default().to_owned(),
                    jnum(&m["place"]),
                )
            })
            .collect();
        let mut files: std::collections::HashMap<String, std::fs::File> =
            std::collections::HashMap::new();
        let mut first: Vec<u8> =
            Vec::with_capacity(ranges.iter().map(|r| r.1 + 2 * 4096).sum::<usize>() + (68 << 10));
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        // (address, bytes, place in `data`)
        let mut placed: Vec<(u64, usize, usize)> = Vec::new();
        for (address, len, file, at) in ranges {
            use std::os::unix::fs::FileExt;
            if !files.contains_key(&file) {
                files.insert(
                    file.clone(),
                    std::fs::File::open(dir.join(&file)).map_err(|e| format!("{file}: {e}"))?,
                );
            }
            // (at least 64 bytes that are no range's before each: what a load just past the
            // end of the range before reaches is then no other range's bytes)
            let place = (first.len() + 64).next_multiple_of(4096) + (address % 4096) as usize;
            gaps.push((first.len(), place - first.len()));
            first.resize(place + len, 0);
            files[&file]
                .read_exact_at(&mut first[place..], at as u64)
                .map_err(|e| format!("{file} is shorter than the range at {at} + {len} ({e})"))?;
            placed.push((address, len, place));
        }
        drop(files);
        placed.sort_unstable();
        gaps.push((
            first.len(),
            first.len().next_multiple_of(4096) + (64 << 10) - first.len(),
        ));
        first.resize(first.len().next_multiple_of(4096) + (64 << 10), 0);
        // What lies between the ranges is past some view's length: not zeros, which a
        // checked load past the end reads too.
        gaps.retain(|g| g.1 != 0);
        paint(&mut first, &gaps, SLACK);
        let data = buffer(first.len(), "the captured memory")?;
        let mut owners: Vec<Vec<String>> = vec![Vec::new(); placed.len()];
        let inner = std::cell::Cell::new(0usize);
        let locate = |address: u64, len: usize| -> Option<(usize, usize)> {
            let i = placed.partition_point(|r| r.0 <= address).checked_sub(1)?;
            let (at, bytes, place) = placed[i];
            (address + len as u64 <= at + bytes as u64).then(|| {
                inner.set(inner.get() + usize::from(address + len as u64 != at + bytes as u64));
                (i, place + (address - at) as usize)
            })
        };

        // What entries without a view point at.
        let null = buffer(64 << 10, "the null buffer")?;
        // SAFETY: a 2D texture of one texel.
        let null_texture = unsafe {
            let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                1,
                1,
                false,
            );
            d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            device.newTextureWithDescriptor(&d)
        }
        .ok_or("no null texture")?;
        let null_entry = [null.gpuAddress(), id(null_texture.gpuResourceID()), 0];

        // The view heap.
        let views = list(&meta["views"]);
        let slots = jnum(&meta["view_heap"]["slots"])
            .max(
                views
                    .iter()
                    .map(|v| jnum(&v["slot"]) + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(1);
        let heap = buffer(slots * 24, "the view heap")?;
        for e in bytes(&heap).chunks_exact_mut(24) {
            for (i, w) in null_entry.iter().enumerate() {
                put64(e, 8 * i, *w);
            }
        }
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        let mut replay = Replay {
            queue,
            samplers: buffer(
                jnum(&meta["sampler_heap"]["slots"])
                    .max(
                        list(&meta["samplers"])
                            .iter()
                            .map(|v| jnum(&v["slot"]) + 1)
                            .max()
                            .unwrap_or(0),
                    )
                    .max(1)
                    * 24,
                "the sampler heap",
            )?,
            args: buffer(16, "the arguments")?,
            statics: buffer(64 * 24, "the immediate samplers")?,
            strides: None,
            first: Vec::new(),
            gaps: Vec::new(),
            inner: 0,
            dirty: std::cell::RefCell::new(None),
            direct: None,
            null,
            null_texture,
            ranges: Vec::new(),
            textures: Vec::new(),
            typed: Vec::new(),
            widened: Vec::new(),
            _kept: Vec::new(),
            groups,
            indirect,
            threads,
            heap,
            data,
        };
        let data_address = replay.data.gpuAddress();
        let (mut n_buffers, mut n_typed, mut n_null, mut n_missing) =
            (0usize, 0usize, 0usize, 0usize);
        let mut listed = std::collections::HashSet::new();
        let (mut typed_slots, mut texture_slots) = (
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
        );
        for v in &views {
            let slot = jnum(&v["slot"]);
            listed.insert(slot);
            let meta_word = jhex(&v["entry"][2]);
            let memory = |owners: &mut Vec<Vec<String>>| -> Result<Option<usize>, String> {
                let (address, len) = (jhex(&v["address"]), jnum(&v["length"]));
                if v["address"].is_null() || len == 0 {
                    return Ok(None);
                }
                let (i, place) = locate(address, len).ok_or_else(|| {
                    format!(
                        "view slot {slot}: {address:#x} + {len} lies in no captured range of memory"
                    )
                })?;
                owners[i].push(format!("view slot {slot}"));
                Ok(Some(place))
            };
            let entry: [u64; 3] = match v["is"].as_str().unwrap_or_default() {
                "buffer" => {
                    n_buffers += 1;
                    match memory(&mut owners)? {
                        Some(place) => [data_address + place as u64, 0, meta_word],
                        None => [replay.null.gpuAddress(), 0, meta_word],
                    }
                }
                "typed" => {
                    n_typed += 1;
                    let place = memory(&mut owners)?
                        .ok_or_else(|| format!("view slot {slot}: a typed view without memory"))?;
                    let (len, first_element, element, writes) = (
                        jnum(&v["length"]),
                        jnum(&v["first"]),
                        jnum(&v["element_bytes"]).max(1),
                        v["writes"].as_bool().unwrap_or(false),
                    );
                    let usage = if writes {
                        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
                    } else {
                        MTLTextureUsage::ShaderRead
                    };
                    let texture = if v["rgb32f"].as_bool().unwrap_or(false) {
                        // (as the host: 12-byte float3 elements widened to (x, y, z, 1) in a buffer of their own)
                        let elements = len / 12;
                        let alignment = device.minimumTextureBufferAlignmentForPixelFormat(MTLPixelFormat::RGBA32Float).max(16);
                        let wide = buffer((elements * 16).next_multiple_of(alignment), "a widened typed view")?;
                        for (to, from) in bytes(&wide).chunks_exact_mut(16).zip(first_bytes(&placed, &first, place, len).chunks_exact(12)) {
                            to[..12].copy_from_slice(from);
                            to[12..].copy_from_slice(&1f32.to_le_bytes());
                        }
                        // SAFETY: `elements` texels of 16 bytes over the whole of `wide`.
                        let t = unsafe {
                            let d = MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(MTLPixelFormat::RGBA32Float, elements.max(1), shared, usage);
                            wide.newTextureWithDescriptor_offset_bytesPerRow(&d, 0, wide.length())
                        };
                        replay.widened.push(wide);
                        t
                    } else {
                        let format = MTLPixelFormat(jnum(&v["format"]));
                        let alignment = device.minimumTextureBufferAlignmentForPixelFormat(format).max(1);
                        let start = place.checked_sub(first_element * element).filter(|s| s % alignment == 0).ok_or_else(|| format!("view slot {slot}: its typed view cannot begin {first_element} elements before the bytes here"))?;
                        let elements = (len + first_element * element) / element;
                        // SAFETY: a view of `elements` texels inside `data` (which has 64 KiB to spare at its end).
                        unsafe {
                            let d = MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(format, elements.max(1), shared, usage);
                            replay.data.newTextureWithDescriptor_offset_bytesPerRow(&d, start, (elements * element).next_multiple_of(alignment))
                        }
                    }
                    .ok_or_else(|| format!("view slot {slot}: Metal makes no texture-buffer view of format {} for it", v["format"]))?;
                    let entry = [
                        data_address + place as u64,
                        id(texture.gpuResourceID()),
                        meta_word,
                    ];
                    replay.typed.push((texture, writes));
                    typed_slots.insert(slot);
                    entry
                }
                "texture" => {
                    let format = jnum(&v["format"]);
                    let write = v["access"].as_str() == Some("uav");
                    let d = MTLTextureDescriptor::new();
                    d.setTextureType(MTLTextureType(jnum(&v["type"])));
                    // (A stencil plane is a view of a depth and stencil texture, as on the host.)
                    let stencil = format == 261;
                    d.setPixelFormat(if stencil {
                        MTLPixelFormat::Depth32Float_Stencil8
                    } else {
                        MTLPixelFormat(format)
                    });
                    d.setStorageMode(MTLStorageMode::Private);
                    // (Every view of the host's has its channels as the title's view description
                    // maps them, `heaps.rs` `texture_view`: not only a stencil plane's.)
                    let recorded: Vec<u64> = list(&v["swizzle"])
                        .iter()
                        .map(|c| c.as_u64().unwrap_or(9))
                        .collect();
                    let swizzled = recorded.len() == 4
                        && recorded != [2, 3, 4, 5]
                        && recorded.iter().all(|c| *c <= 5);
                    d.setUsage(MTLTextureUsage(
                        jnum(&v["usage"]) & 3
                            | 1
                            | if write { 2 } else { 0 }
                            | if stencil || swizzled { 0x10 } else { 0 },
                    ));
                    // SAFETY: the sizes of a texture the host had.
                    unsafe {
                        d.setWidth(jnum(&v["width"]).max(1));
                        d.setHeight(jnum(&v["height"]).max(1));
                        d.setDepth(jnum(&v["depth"]).max(1));
                        d.setMipmapLevelCount(jnum(&v["mips"]).max(1));
                        d.setArrayLength(jnum(&v["array"]).max(1));
                    }
                    let what = format!(
                        "type {} format {format} {}x{}x{} levels {} layers {}",
                        v["type"], v["width"], v["height"], v["depth"], v["mips"], v["array"]
                    );
                    let store = device.newTextureWithDescriptor(&d).ok_or_else(|| {
                        format!("view slot {slot}: Metal makes no texture of {what}")
                    })?;
                    let texture = if stencil || swizzled {
                        let ch = |i: usize| {
                            objc2_metal::MTLTextureSwizzle(
                                v["swizzle"][i].as_u64().unwrap_or(2 + i as u64) as _,
                            )
                        };
                        if !stencil {
                            println!(
                                "view slot {slot}: a view with its channels mapped {recorded:?} (0 zero, 1 one, 2 to 5 red to alpha) of a texture of {what}"
                            );
                        }
                        let all = |n: usize| objc2_foundation::NSRange {
                            location: 0,
                            length: n,
                        };
                        let images = jnum(&v["array"]).max(1)
                            * if matches!(jnum(&v["type"]), 5 | 6) {
                                6
                            } else {
                                1
                            };
                        // SAFETY: every level and slice of `store`, in the format of its stencil plane.
                        unsafe {
                            store.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                                if stencil { MTLPixelFormat(261) } else { MTLPixelFormat(format) },
                                MTLTextureType(jnum(&v["type"])),
                                all(jnum(&v["mips"]).max(1)),
                                all(images),
                                objc2_metal::MTLTextureSwizzleChannels { red: ch(0), green: ch(1), blue: ch(2), alpha: ch(3) },
                            )
                        }
                        .ok_or_else(|| format!("view slot {slot}: Metal makes no view with channels {recorded:?} of {what}"))?
                    } else {
                        store.clone()
                    };
                    let option = match format {
                        260 => objc2_metal::MTLBlitOption::DepthFromDepthStencil,
                        261 => objc2_metal::MTLBlitOption::StencilFromDepthStencil,
                        _ => objc2_metal::MTLBlitOption::None,
                    };
                    let levels: Vec<[usize; 5]> = list(&v["levels"])
                        .iter()
                        .map(|l| {
                            [
                                jnum(&l["width"]),
                                jnum(&l["height"]),
                                jnum(&l["depth"]),
                                jnum(&l["bytes_per_row"]),
                                jnum(&l["rows"]),
                            ]
                        })
                        .collect();
                    let images = jnum(&v["images"]).max(1);
                    let content = read(v["file"].as_str().unwrap_or_default())?;
                    let expected: usize = levels.iter().map(|l| l[3] * l[4] * l[2] * images).sum();
                    if content.len() != expected {
                        return Err(format!(
                            "view slot {slot}: its file has {} bytes, its levels {expected}",
                            content.len()
                        ));
                    }
                    let t = RTex {
                        slot,
                        texture,
                        store,
                        option,
                        write,
                        levels,
                        images,
                        content,
                        element: jnum(&v["element_bytes"]).max(1),
                        comp: comp_of(format),
                        what,
                    };
                    replay.transfer(&t, true)?;
                    let entry = [
                        memory(&mut owners)?.map_or(0, |place| data_address + place as u64),
                        id(t.texture.gpuResourceID()),
                        meta_word,
                    ];
                    replay.textures.push(t);
                    texture_slots.insert(slot);
                    entry
                }
                "null" => {
                    n_null += 1;
                    continue;
                }
                _ => {
                    n_missing += 1;
                    continue;
                }
            };
            for (i, w) in entry.iter().enumerate() {
                put64(&mut bytes(&replay.heap)[slot * 24..], 8 * i, *w);
            }
        }
        // The rest of a whole heap: its plain buffer entries whose memory was captured.
        let whole = &meta["view_heap"]["whole"];
        if !whole.is_null() {
            let raw = read(whole["file"].as_str().unwrap_or_default())?;
            let host_null = jhex(&meta["view_heap"]["null"][0]);
            let (mut made, mut left) = (0usize, 0usize);
            for (slot, e) in raw
                .chunks_exact(24)
                .enumerate()
                .filter(|(slot, _)| !listed.contains(slot) && *slot < slots)
            {
                let w = |i: usize| u64::from_le_bytes(e[8 * i..8 * i + 8].try_into().unwrap());
                if w(0) == 0 && w(1) == 0 || (w(0) == host_null && w(2) == 0) {
                    continue;
                }
                match (w(1) == 0 && w(2) >> 32 == 0)
                    .then(|| locate(w(0), w(2) as usize))
                    .flatten()
                {
                    Some((i, place)) => {
                        made += 1;
                        if owners[i].len() < 4 {
                            owners[i].push(format!("heap slot {slot}"));
                        }
                        let entry = &mut bytes(&replay.heap)[slot * 24..];
                        put64(entry, 0, data_address + place as u64);
                        put64(entry, 8, 0);
                        put64(entry, 16, w(2));
                    }
                    None => left += 1,
                }
            }
            println!(
                "the whole view heap was captured: {made} more buffer entries rebuilt, {left} entries the capture has no content for are null here"
            );
        }

        // The sampler heap.
        let plain = plain_sampler(device, true, false).ok_or("no sampler")?;
        for e in bytes(&replay.samplers).chunks_exact_mut(24) {
            put64(e, 0, id(plain.gpuResourceID()));
        }
        replay._kept.push(plain);
        let mut n_samplers = 0;
        for v in list(&meta["samplers"]) {
            if v["is"].as_str() != Some("sampler") {
                continue;
            }
            let bits = |name: &str| f32::from_bits(v[name].as_u64().unwrap_or(0) as u32);
            let border: Vec<f32> = list(&v["border_bits"])
                .iter()
                .map(|b| f32::from_bits(b.as_u64().unwrap_or(0) as u32))
                .collect();
            let border = match border.as_slice() {
                // (the host's three border colours, `victory-gpu/src/metal/sampler.rs`)
                [_, _, _, a] if *a < 0.5 => 0,
                [r, g, b, _] if r + g + b > 1.5 => 2,
                _ => 1,
            };
            let described = StaticSampler {
                filter: jnum(&v["filter"]) as u32,
                address: [
                    jnum(&v["address"][0]) as u32,
                    jnum(&v["address"][1]) as u32,
                    jnum(&v["address"][2]) as u32,
                ],
                mip_lod_bias: bits("bias_bits"),
                max_anisotropy: jnum(&v["anisotropy"]) as u32,
                comparison: jnum(&v["comparison"]) as u32,
                border,
                min_lod: bits("min_lod_bits"),
                max_lod: bits("max_lod_bits"),
            };
            let state = static_sampler(device, &described).ok_or("no sampler")?;
            let entry = &mut bytes(&replay.samplers)[jnum(&v["slot"]) * 24..];
            put64(entry, 0, id(state.gpuResourceID()));
            put64(entry, 8, 0);
            put64(entry, 16, jhex(&v["entry"][2]));
            replay._kept.push(state);
            n_samplers += 1;
        }
        for n in 0..64 {
            let s = host
                .static_samplers
                .get(n)
                .and_then(|s| static_sampler(device, s))
                .or_else(|| plain_sampler(device, true, false))
                .ok_or("no sampler")?;
            put64(
                &mut bytes(&replay.statics)[n * 24..],
                0,
                id(s.gpuResourceID()),
            );
            replay._kept.push(s);
        }

        // The argument buffer: as bound, with the addresses of this memory where the host's were.
        let mut args = read("args.bin")?;
        let size = translated
            .root_locations
            .iter()
            .map(|l| l.3 as usize + l.4 as usize)
            .max()
            .unwrap_or(0);
        if args.len() != size {
            return Err(format!(
                "the captured argument buffer has {} bytes, the translated function's {size}: the host bound another layout (another translation of the program)",
                args.len()
            ));
        }
        let entries = list(&meta["args"]["entries"]);
        for l in &translated.root_locations {
            let at = l.3 as usize;
            let e = entries.iter().find(|e| jnum(&e["offset"]) == at).ok_or_else(|| format!("the capture's argument buffer has no entry at offset {at}, where the translated function has one"))?;
            let kind = e["kind"].as_str().unwrap_or_default();
            let expect = |want: &str| {
                if kind == want {
                    Ok(())
                } else {
                    Err(format!(
                        "the capture's argument buffer has a {kind} at offset {at}, the translated function a {want}"
                    ))
                }
            };
            match (l.0, l.2) {
                (1, _) => expect("user_data")?,
                (0, _) => {
                    expect("static_samplers")?;
                    put64(&mut args, at, replay.statics.gpuAddress());
                }
                (_, 255) => {
                    expect("strides")?;
                    let content = read(e["file"].as_str().unwrap_or_default())?;
                    let strides = buffer(
                        content
                            .len()
                            .max(victory_shader::emit::SLOT_STRIDES_BYTES as usize),
                        "the strides",
                    )?;
                    bytes(&strides).fill(0);
                    bytes(&strides)[..content.len()].copy_from_slice(&content);
                    put64(&mut args, at, strides.gpuAddress());
                    replay.strides = Some(strides);
                }
                (_, slot) => {
                    expect("root_view")?;
                    if jnum(&e["slot"]) != slot as usize {
                        return Err(format!(
                            "the capture's root view at offset {at} is of slot {}, the translated function's of {slot}",
                            e["slot"]
                        ));
                    }
                    let address = match e["is"].as_str() {
                        Some("memory") => {
                            let (i, place) = locate(jhex(&e["address"]), jnum(&e["length"]))
                                .ok_or_else(|| {
                                    format!("root view {slot} lies in no captured range of memory")
                                })?;
                            owners[i].push(format!(
                                "root view {slot}{}",
                                if e["truncated"].as_bool() == Some(true) {
                                    " (TRUNCATED)"
                                } else {
                                    ""
                                }
                            ));
                            data_address + place as u64
                        }
                        _ => replay.null.gpuAddress(),
                    };
                    put64(&mut args, at, address);
                }
            }
        }
        replay.args = buffer(args.len(), "the arguments")?;
        bytes(&replay.args)[..args.len()].copy_from_slice(&args);
        for (i, (address, len, place)) in placed.iter().enumerate() {
            let who = if owners[i].is_empty() {
                "nothing listed".to_owned()
            } else {
                owners[i].join(", ")
            };
            replay
                .ranges
                .push((format!("memory {address:#x} + {len} ({who})"), *place, *len));
        }
        replay.first = first;
        replay.gaps = gaps;
        replay.inner = inner.get();
        let direct = Direct::of(device, &replay, &typed_slots, &texture_slots)?;
        println!(
            "direct bind: {} buffer records, {} typed-buffer records, {} texture records of {} slots; memory at title {DIRECT_BASE:#x}",
            direct.counts[0],
            direct.counts[1],
            direct.counts[2],
            replay.heap.length() / 24
        );
        replay.direct = Some(direct);

        println!(
            "{hash}: capture {} ({}, frame {}, {} s), threads {:?}, {} {} of groups {:?}, {} view slots listed ({n_buffers} buffers, {n_typed} typed buffers, {} textures of which {} written, {n_null} null, {n_missing} NOT CAPTURED), {n_samplers} heap samplers, {} immediate samplers, {} ranges of memory ({} bytes)",
            dir.display(),
            meta["source"].as_str().unwrap_or("?"),
            meta["frame"],
            meta["seconds"],
            replay.threads,
            replay.groups.len(),
            if replay.indirect.is_some() {
                "indirect records that run, the first"
            } else {
                "dispatches"
            },
            replay.groups.first().copied().unwrap_or([0; 3]),
            views.len(),
            replay.textures.len(),
            replay.textures.iter().filter(|t| t.write).count(),
            host.static_samplers.len(),
            replay.ranges.len(),
            replay.ranges.iter().map(|r| r.2).sum::<usize>(),
        );
        for (name, key) in [("note", "notes"), ("UNSUPPORTED", "unsupported")] {
            for n in list(&meta[key]) {
                println!("capture {name}: {}", n.as_str().unwrap_or_default());
            }
        }
        Ok(replay)
    }

    /// Every level of `t` from its captured content to the texture (`up`), or back.
    fn transfer(&self, t: &RTex, up: bool) -> Result<Vec<u8>, String> {
        objc2::rc::autoreleasepool(|_| self.transfer_pooled(t, up))
    }

    fn transfer_pooled(&self, t: &RTex, up: bool) -> Result<Vec<u8>, String> {
        let device = self.queue.device();
        let staging = if up {
            // SAFETY: `content` is that many readable bytes.
            unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(t.content.as_ptr().cast_mut().cast::<c_void>()).unwrap(),
                    t.content.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
        } else {
            device
                .newBufferWithLength_options(t.content.len(), MTLResourceOptions::StorageModeShared)
        }
        .ok_or("no staging buffer")?;
        let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
        let blit = commands.blitCommandEncoder().ok_or("no blit encoder")?;
        let option = t.option;
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        let mut at = 0;
        for (level, &[w, h, d, row, rows]) in t.levels.iter().enumerate() {
            let size = MTLSize {
                width: w,
                height: h,
                depth: d,
            };
            for image in 0..t.images {
                // SAFETY: a whole level of a slice the texture has, and its bytes inside the staging buffer.
                unsafe {
                    if up {
                        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(&staging, at, row, row * rows, size, &t.store, image, level, origin, option);
                    } else {
                        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(&t.store, image, level, origin, size, &staging, at, row, row * rows, option);
                    }
                }
                at += row * rows * d;
            }
        }
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err(format!(
                "the blit of view slot {}'s texture ({}) did not complete",
                t.slot, t.what
            ));
        }
        Ok(if up {
            Vec::new()
        } else {
            bytes(&staging).to_vec()
        })
    }
}

/// The captured bytes at `place` of the memory as first laid out.
fn first_bytes<'a>(
    _placed: &[(u64, usize, usize)],
    first: &'a [u8],
    place: usize,
    len: usize,
) -> &'a [u8] {
    &first[place..place + len]
}

impl Replay {
    /// One dispatch (or the captured indirect ones) over the memory as it is.
    fn go_pooled(&self, pipeline: &Pipeline) -> Result<f64, String> {
        let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
        let encoder = commands.computeCommandEncoder().ok_or("no encoder")?;
        encoder.setComputePipelineState(pipeline);
        // (A direct-bind function has the root block where the others have the heap.)
        let direct = if is_direct(pipeline) {
            Some(
                self.direct
                    .as_ref()
                    .ok_or("a direct-bind function, and the replay has no records")?,
            )
        } else {
            None
        };
        // SAFETY: buffers of this replay at the bind points every translated function has.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(direct.map_or(&self.heap, |d| &d.root)), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&self.samplers), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&self.args), 0, 2);
        }
        if let Some(d) = direct {
            for b in [&d.records, &d.pages, &d.textures] {
                encoder.useResource_usage(b.as_ref(), MTLResourceUsage::Read);
            }
        }
        let rw = MTLResourceUsage::Read | MTLResourceUsage::Write;
        encoder.useResource_usage(self.data.as_ref(), rw);
        encoder.useResource_usage(self.null.as_ref(), rw);
        encoder.useResource_usage(self.null_texture.as_ref(), rw);
        encoder.useResource_usage(self.statics.as_ref(), MTLResourceUsage::Read);
        if let Some(s) = &self.strides {
            encoder.useResource_usage(s.as_ref(), MTLResourceUsage::Read);
        }
        for w in &self.widened {
            encoder.useResource_usage(w.as_ref(), MTLResourceUsage::Read);
        }
        for (t, writes) in &self.typed {
            encoder.useResource_usage(
                t.as_ref(),
                if *writes { rw } else { MTLResourceUsage::Read },
            );
        }
        for t in &self.textures {
            encoder.useResource_usage(
                t.texture.as_ref(),
                if t.write { rw } else { MTLResourceUsage::Read },
            );
        }
        let threads = MTLSize {
            width: self.threads[0],
            height: self.threads[1],
            depth: self.threads[2],
        };
        match &self.indirect {
            Some((records, count)) => {
                for i in 0..*count {
                    // SAFETY: record `i` (three dwords) lies in the buffer.
                    unsafe {
                        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(records, i * 12, threads)
                    };
                }
            }
            None => {
                for g in self.groups.iter().filter(|g| !g.contains(&0)) {
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: g[0],
                            height: g[1],
                            depth: g[2],
                        },
                        threads,
                    );
                }
            }
        }
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err(commands.error().map_or_else(
                || "the command buffer did not complete".to_owned(),
                |e| e.localizedDescription().to_string(),
            ));
        }
        Ok((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3)
    }
}

impl Memory for Replay {
    fn restore(&self) -> Result<(), String> {
        let data = bytes(&self.data);
        match &*self.dirty.borrow() {
            Some(pages) => {
                for p in pages {
                    let (lo, hi) = (p * PAGE, ((p + 1) * PAGE).min(self.first.len()));
                    data[lo..hi].copy_from_slice(&self.first[lo..hi]);
                }
            }
            None => data[..self.first.len()].copy_from_slice(&self.first),
        }
        bytes(&self.null).fill(0);
        for t in self.textures.iter().filter(|t| t.write) {
            self.transfer(t, true)?;
        }
        Ok(())
    }

    fn go(&self, pipeline: &Pipeline) -> Result<f64, String> {
        objc2::rc::autoreleasepool(|_| self.go_pooled(pipeline))
    }

    fn data(&self) -> &mut [u8] {
        &mut bytes(&self.data)[..self.first.len()]
    }

    fn base(&self) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Borrowed(&self.first)
    }

    fn textures_now(&self) -> Vec<Vec<u8>> {
        self.textures
            .iter()
            .filter(|t| t.write)
            .map(|t| self.transfer(t, false).unwrap_or_else(|e| refuse(&e)))
            .collect()
    }

    fn slack(&self) -> Vec<(usize, usize)> {
        self.gaps.clone()
    }

    fn inner_views(&self) -> usize {
        self.inner
    }

    fn restore_only(&self, pages: Option<Vec<usize>>) {
        *self.dirty.borrow_mut() = pages;
    }

    fn resources(&self) -> Vec<Res> {
        let mut out: Vec<Res> = self
            .ranges
            .iter()
            .map(|(name, place, len)| Res {
                name: name.clone(),
                at: 0,
                range: *place..*place + *len,
                texels: None,
            })
            .collect();
        for (k, t) in self.textures.iter().filter(|t| t.write).enumerate() {
            out.push(Res {
                name: format!("texture of view slot {}, {}", t.slot, t.what),
                at: k + 1,
                range: 0..t.content.len(),
                texels: Some((t.element, t.comp, t.levels[0][0] / 1, t.levels[0][1])),
            });
        }
        out
    }
}
