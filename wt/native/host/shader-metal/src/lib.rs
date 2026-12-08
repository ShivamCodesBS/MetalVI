//! Console shader containers to Metal libraries.
//!
//! `container (DXBC: XDAT/XBCH/FSSM, GFX10 code)` → `victory_shader::emit::translate`
//! → DXIL (SM 6.6) → Apple's Metal Shader Converter (`libmetalirconverter`,
//! [`converter`]) → metallib + reflection → [`MetalShader`].
//!
//! [`translate`] is the whole chain with an on-disk cache ([`Translator`] for
//! other options). [`metal`] makes `MTLLibrary` and pipeline state objects
//! from the results; `xsm-validate` (`src/bin/validate.rs`) runs all of it
//! over a capture of the title's pipelines (`XH_DUMP_SHADERS`).
//!
//! # What the renderer binds for these shaders
//!
//! Apple's `metal_irconverter_runtime.h` model, as it applies to the shaders
//! this crate makes. Where a statement comes from, in brackets: **[seen]**
//! the converter's output (reflection and resource locations) for shaders
//! of the title: so far four, one of each stage; **[runtime]** Apple's
//! runtime header as `saxaboom-runtime` ports it ([`runtime`]);
//! **[victory]** `victory_shader::emit`'s notes on what a translated shader
//! reads. None of it has drawn a pixel, and when this was written no
//! pipeline state had been built from these libraries either
//! (`xsm-validate` is what does that).
//!
//! ## Per stage: three buffers
//!
//! Every stage of a pipeline (vertex, fragment, mesh, compute kernel) binds,
//! on its own buffer table (`setVertexBuffer` / `setFragmentBuffer` /
//! `setMeshBuffer` / the compute encoder's `setBuffer`) [runtime]:
//!
//! | index | what |
//! |---|---|
//! | 0 [`runtime::DESCRIPTOR_HEAP_BIND_POINT`] | the CBV/SRV/UAV heap: an array of 24-byte [`runtime::IRDescriptorTableEntry`] |
//! | 1 [`runtime::SAMPLER_HEAP_BIND_POINT`] | the sampler heap: the same entry type |
//! | 2 [`runtime::ARGUMENT_BUFFER_BIND_POINT`] | this shader's top-level argument buffer, [`MetalShader::arguments`] |
//!
//! Each shader is compiled against a root signature of its own
//! ([`rootsig`]), so the argument buffer at index 2 is per stage: a pipeline
//! of a vertex and a pixel shader binds two (they are small: 16 to a few
//! hundred bytes), each laid out by its own [`ArgumentLayout`]. The heaps
//! are the same two buffers for every stage and every pipeline.
//!
//! The heaps are indexed directly (`ResourceDescriptorHeap[i]`,
//! `SamplerDescriptorHeap[i]`; the root signature has both
//! `*_HEAP_DIRECTLY_INDEXED` flags), and `i` is the title's own descriptor
//! index: the translated code computes it from the console descriptor's
//! byte offset in the title's heap (32 bytes a view, 16 a sampler)
//! [victory]. So entry `i` of the Metal heap buffer stands for the title's
//! descriptor `i`, and the backend rewrites entry `i` whenever the title
//! writes or copies descriptor `i`.
//!
//! ## Descriptor entries
//!
//! `IRDescriptorTableEntry { gpuVA, textureViewID, metadata }`, three
//! 64-bit words [runtime]:
//!
//! * **buffer** (constant buffer, raw, structured): `gpuVA` = the
//!   `MTLBuffer`'s `gpuAddress` + the view's offset; `metadata` = the view's
//!   length in bytes in bits 0..32. The translated shaders decide how a slot
//!   is read (raw for dword loads and stores, structured with the
//!   used-resource stride when indexed) [victory], and both read through
//!   `gpuVA`, so one entry serves either.
//! * **typed buffer** (`buffer_load_format_*`, four 32-bit float channels
//!   [victory]): as a buffer, plus `textureViewID` = the `gpuResourceID` of
//!   an `MTLTextureType::TextureBuffer` view of the same bytes, the view's
//!   first element in `metadata` bits 32..40 and bit 63 set
//!   (`IRDescriptorTableSetBufferView`).
//! * **texture**: `gpuVA` = 0, `textureViewID` = the texture (view)'s
//!   `gpuResourceID`, `metadata` = the minimum LOD clamp as `f32` bits in the
//!   low word.
//! * **sampler** (sampler heap, and static sampler tables): `gpuVA` = the
//!   `MTLSamplerState`'s `gpuResourceID` (made with
//!   `supportArgumentBuffers = true`), `metadata` = the LOD bias as `f32`
//!   bits.
//!
//! Nothing reached only through these entries is known to Metal's resource
//! tracking: every buffer and texture a draw can reach must be made resident
//! with `useResource:usage:stages:` / `useHeap:` on the encoder (or live in
//! a heap that is).
//!
//! ## The top-level argument buffer
//!
//! [`MetalShader::arguments`] lists it [seen]. In order:
//!
//! * [`ArgumentKind::UserData`]: `dwords` 32-bit values inline, at byte
//!   `offset + 4 * index`. [`HostBindings::user_data`] says what each dword
//!   is [victory]: for `RootType::Constants`, dword `dword` of the title's
//!   root constants at root parameter `slot`; for `RootType::Table`, the
//!   **byte offset** of the table's first descriptor in the title's heap
//!   (descriptor index times 32 for a view table, times 16 for a sampler
//!   table), from the title's `SetGraphicsRootDescriptorTable` on `slot`;
//!   the heap bases are 0. Indices from `0x100` up are victory-shader's own
//!   (`USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`, `USER_ROOT_ADDRESS`,
//!   `USER_DISPATCH_THREADS_X`: see `victory_shader::emit`).
//! * [`ArgumentKind::RootView`]: 8 bytes, the GPU address
//!   (`gpuAddress` + offset) of the buffer the title set as root CBV, SRV or
//!   UAV on root parameter `slot` (the address the title passes is the
//!   buffer's; console memory is unified, so the backend needs an
//!   `MTLBuffer` that covers it). A root descriptor has no length: reads
//!   past the end are not bounded. With [`RootViews::Tables`] the 8 bytes
//!   are instead the address of a one-entry descriptor table (a buffer
//!   entry as above, with its length). Slots 255, 254 and 253 are
//!   victory-shader's own (`SLOT_STRIDES`, a table of view strides the host
//!   keeps; `SLOT_MEMORY`, the directory of title memory by address;
//!   `SLOT_FAULTS`).
//! * [`ArgumentKind::StaticSamplers`]: 8 bytes, the GPU address of a table
//!   with one sampler entry per immediate sampler of the shader, in
//!   [`HostBindings::samplers`] order ([`HostBindings::static_samplers`]
//!   has them decoded). The table can be built once per shader.
//!
//! Vertex pulling needs nothing beyond this: a mesh or vertex program that
//! fetches its own vertices reads them through a root SRV (`t<slot>`, a
//! [`ArgumentKind::RootView`]) with its own arithmetic [victory].
//!
//! ## Vertex input and draw parameters
//!
//! Most of the title's vertex shaders also keep an input signature (2 to 4
//! elements, all in slot 0 in the capture). The converter makes them
//! `[[stage_in]]` attributes, the reflection's input `index` counted from
//! [`runtime::STAGE_IN_ATTRIBUTE_START`], and Metal fetches them: the
//! pipeline's `MTLVertexDescriptor` maps each to the input layout element of
//! the same semantic ([`metal::vertex_descriptor`]), and the draw binds
//! vertex buffer slot `n` at buffer index `n` counted from
//! [`runtime::VERTEX_BUFFER_BIND_POINT`], with its stride
//! (`setVertexBuffer:offset:attributeStride:atIndex:`).
//!
//! A vertex shader whose reflection says `needs_draw_params`
//! ([`reflection::VertexInfo`]) reads the draw's arguments (D3D's
//! `SV_VertexID` and `SV_InstanceID` do not include the base vertex and
//! instance; Metal's do). Per draw, on the vertex stage [runtime]:
//!
//! * index 4 [`runtime::DRAW_ARGUMENTS_BIND_POINT`]:
//!   [`runtime::IRRuntimeDrawParams`] (`setVertexBytes`): for a plain draw
//!   `{vertexCountPerInstance, instanceCount, startVertexLocation,
//!   startInstanceLocation}`, for an indexed one `{indexCountPerInstance,
//!   instanceCount, startIndexLocation, baseVertexLocation,
//!   startInstanceLocation}`;
//! * index 5 [`runtime::UNIFORMS_BIND_POINT`]: a `u16`, 0 for a draw
//!   without indices, else `MTLIndexType + 1` (1: 16-bit, 2: 32-bit);
//!
//! then `drawPrimitives` / `drawIndexedPrimitives` with the same numbers
//! (`saxaboom_runtime::draw_primitives`, `draw_indexed_primitives`). Binding
//! both for every draw is harmless.
//!
//! **Indirect draws**: D3D12's `D3D12_DRAW_ARGUMENTS` and
//! `D3D12_DRAW_INDEXED_ARGUMENTS` have the layouts of Metal's indirect
//! argument structures and of [`runtime::IRRuntimeDrawParams`], so the
//! indirect buffer itself is bound at index 4 (at the record's offset) and
//! passed to `drawPrimitives:indirectBuffer:` /
//! `drawIndexedPrimitives:...indirectBuffer:`; index 5 as above. Metal has
//! no draw that takes its count from a buffer: an `ExecuteIndirect` with a
//! count buffer is a loop on the CPU (which must then read the count), or an
//! indirect command buffer.
//!
//! ## Mesh pipelines
//!
//! A translated mesh shader is a Metal mesh function (no object stage: the
//! title creates no amplification shaders in its first frames, and
//! victory-shader translates none). The pipeline is an
//! `MTLMeshRenderPipelineDescriptor` ([`metal::mesh_pipeline`]) with
//! `maxTotalThreadsPerMeshThreadgroup` = the product of the reflection's
//! `num_threads`. Its three buffers go on the mesh stage (`setMeshBuffer`),
//! the pixel shader's on the fragment stage. A draw is
//! `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`
//! with the title's group count as `(x, 1, 1)` (the console numbers groups
//! in x only [victory]) and `threadsPerMeshThreadgroup` =
//! [`MetalShader::threads_per_group`]; indirectly,
//! `drawMeshThreadgroupsWithIndirectBuffer:` (three 32-bit counts, as
//! D3D12's `D3D12_DISPATCH_MESH_ARGUMENTS`). No vertex descriptor, no draw
//! parameters, no index buffer.
//!
//! ## Compute
//!
//! The three buffers on the compute encoder, then
//! `dispatchThreadgroups:threadsPerThreadgroup:` with
//! [`MetalShader::threads_per_group`] (the console's group size; the
//! reflection's `tg_size`), or `dispatchThreadgroupsWithIndirectBuffer:`
//! (three 32-bit counts, as `D3D12_DISPATCH_ARGUMENTS`). A program whose
//! user data has `USER_DISPATCH_THREADS_X` wants the dispatch's thread
//! count there [victory].
//!
//! ## Pipeline state and what is not in it
//!
//! [`metal::render_pipeline`] and [`metal::mesh_pipeline`] take the target
//! formats, blend state, sample count and input layout. D3D12's rasterizer
//! and depth-stencil state are encoder state on Metal (`setCullMode`,
//! `setFrontFacingWinding`, `setDepthBias`, `setDepthClipMode`,
//! `MTLDepthStencilState`, `setStencilReferenceValue`), so one Metal
//! pipeline state serves every title pipeline that differs only in those.
//! The console's rectangle lists (topology type 19, three vertices a
//! rectangle) have no Metal topology: the Windows backend adds a geometry
//! stage, which Metal lacks; here such pipelines build as triangle
//! pipelines and the fourth vertex is still to be supplied.

/// A bit of `ConvertOptions::compatibility_flags` that is this crate's own (the direct
/// chain reads bit 0, the checks, and bit 4, position invariance; Apple's converter has the
/// low bits): the program is emitted for direct bind (`victory_shader::emit::direct`,
/// `DESIGN-BINDING.md`): it reads the title's view records and the host's two tables, and
/// its entry point is `MSL_ENTRY_DIRECT`. AIR only. Part of the cache key like every flag,
/// so only where it is chosen.
pub const COMPAT_DIRECT_BIND: u32 = 1 << 30;
/// With [`COMPAT_DIRECT_BIND`]: stride words and view addresses come from the records too
/// (`MslConfig::direct_strides`), so the host's side buffer of them is not read.
pub const COMPAT_DIRECT_STRIDES: u32 = 1 << 29;

pub mod cache;
pub mod converter;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod msl;
pub mod policy;
pub mod reference;
pub mod reflection;
pub mod rootsig;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, ShaderError};

pub use converter::{ConvertError, ConvertOptions, Converter, LoadError, ResourceLocation};
pub use reflection::{Reflection, StageInfo};
pub use rootsig::{HostRootSignature, RootSignatureError, RootViews, ViewKind};

/// Bind points and structures of Apple's `metal_irconverter_runtime.h`, as
/// `saxaboom-runtime` ports them.
pub mod runtime {
    pub use saxaboom_runtime::ffi::{
        IRDescriptorTableEntry, IRRuntimeDrawArgument, IRRuntimeDrawIndexedArgument, IRRuntimeDrawInfo,
        IRRuntimeDrawParams,
    };
    use saxaboom_runtime::ffi;

    /// Buffer index of the CBV/SRV/UAV heap: an array of [`IRDescriptorTableEntry`].
    pub const DESCRIPTOR_HEAP_BIND_POINT: u64 = ffi::kIRDescriptorHeapBindPoint;
    /// Buffer index of the sampler heap: an array of [`IRDescriptorTableEntry`].
    pub const SAMPLER_HEAP_BIND_POINT: u64 = ffi::kIRSamplerHeapBindPoint;
    /// Buffer index of the top-level argument buffer.
    pub const ARGUMENT_BUFFER_BIND_POINT: u64 = ffi::kIRArgumentBufferBindPoint;
    /// Buffer index of the draw arguments ([`IRRuntimeDrawParams`]), vertex stage.
    pub const DRAW_ARGUMENTS_BIND_POINT: u64 = ffi::kIRArgumentBufferDrawArgumentsBindPoint;
    /// Buffer index of the draw's index type (`u16`: 0 not indexed, else `MTLIndexType + 1`).
    pub const UNIFORMS_BIND_POINT: u64 = ffi::kIRArgumentBufferUniformsBindPoint;
    /// Buffer index of vertex buffer slot 0 (slot `n` is this plus `n`).
    pub const VERTEX_BUFFER_BIND_POINT: u64 = ffi::kIRVertexBufferBindPoint;
    /// Attribute index of the vertex input the reflection numbers 0.
    pub const STAGE_IN_ATTRIBUTE_START: u64 = ffi::kIRStageInAttributeStartIndex;
    /// Size of a descriptor table entry.
    pub const DESCRIPTOR_SIZE: usize = size_of::<IRDescriptorTableEntry>();
    const _: () = assert!(DESCRIPTOR_SIZE == 24);
}

/// The stage a container is translated as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
    /// victory-shader translates no amplification programs (and the title
    /// creates none in its first frames): such a container is refused.
    Amplification,
}

impl Stage {
    /// The stage names of the capture (`XH_DUMP_SHADERS`) and of victory-gpu.
    pub fn from_name(name: &str) -> Option<Stage> {
        Some(match name {
            "vertex" => Stage::Vertex,
            "pixel" => Stage::Pixel,
            "compute" => Stage::Compute,
            "mesh" => Stage::Mesh,
            "amplification" => Stage::Amplification,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Stage::Vertex => "vertex",
            Stage::Pixel => "pixel",
            Stage::Compute => "compute",
            Stage::Mesh => "mesh",
            Stage::Amplification => "amplification",
        }
    }

    fn of(hw: HwStage) -> Option<Stage> {
        Some(match hw {
            HwStage::Vs => Stage::Vertex,
            HwStage::Ps => Stage::Pixel,
            HwStage::Cs => Stage::Compute,
            HwStage::Ms => Stage::Mesh,
            _ => return None,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Load(#[from] LoadError),
    /// victory-shader does not translate the container.
    #[error("victory-shader: {0}")]
    Translate(#[from] ShaderError),
    #[error("the container holds a {found:?} program, asked for as {asked:?}")]
    StageMismatch { asked: Stage, found: HwStage },
    #[error("the root signature given: {0}")]
    RootSignature(#[from] RootSignatureError),
    /// The Metal Shader Converter refused the DXIL.
    #[error("Metal Shader Converter: {0}")]
    Convert(#[from] ConvertError),
    #[error("the converter's reflection does not read: {0}")]
    Reflection(String),
    /// The process died inside the converter while converting this shader.
    /// Nothing in this crate can return it: a caller that isolates
    /// conversions in child processes (`xsm-validate`) reports it.
    #[error("the converter took its process down: {0}")]
    ConverterDied(String),
}

impl Error {
    /// A short name of the failure's kind, for tables: the chain's step, and
    /// what within it (victory-shader's refusal without its code offset; the
    /// converter's error code).
    pub fn category(&self) -> String {
        match self {
            Error::Load(_) => "converter not loaded".into(),
            Error::Translate(e) => match e {
                ShaderError::NotDxbc => "translate: not a DXBC container".into(),
                ShaderError::Malformed(what) => format!("translate: malformed: {what}"),
                ShaderError::Isa { reason, .. } => format!("translate: GFX10 code: {reason}"),
                ShaderError::Unsupported { what, .. } => format!("translate: unsupported: {what}"),
            },
            Error::StageMismatch { .. } => "translate: stage mismatch".into(),
            Error::RootSignature(_) => "root signature given does not parse".into(),
            Error::Convert(e) => format!("convert: {} {} ({})", e.step, e.code, e.code_name()),
            Error::Reflection(_) => "convert: reflection does not read".into(),
            Error::ConverterDied(_) => "convert: the converter took its process down".into(),
        }
    }
}

/// Which chain makes a container's Metal function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Backend {
    /// victory-shader's DXIL through Apple's Metal Shader Converter.
    #[default]
    Converter,
    /// victory-shader's Metal Shading Language source through Apple's `metal` compiler
    /// ([`msl`]): no DXIL, no converter. The functions bind as the converter's do.
    Msl,
    /// victory-shader's own AIR (Metal's intermediate form, as text) through the Metal
    /// toolchain's assembler: no DXIL, no converter and no source compiler either. The
    /// program's control flow reaches Metal as the translator has it.
    Air,
}

impl Backend {
    /// One of the two chains that do without the converter.
    pub fn direct(self) -> bool {
        self != Backend::Converter
    }
}

impl Backend {
    /// `XH_SHADER_BACKEND`: `msl` for the direct chain, anything else (or unset) the converter.
    pub fn from_env() -> Backend {
        match std::env::var("XH_SHADER_BACKEND") {
            Ok(v) if v.trim().eq_ignore_ascii_case("msl") => Backend::Msl,
            Ok(v) if v.trim().eq_ignore_ascii_case("air") => Backend::Air,
            _ => Backend::Converter,
        }
    }
}

/// What a translation depends on besides the container.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Options {
    pub backend: Backend,
    /// The converter's options. The direct chain reads of them the bounds checks
    /// (`compatibility_flags` bit 0), position invariance (bit 4) and `dual_source`.
    pub convert: ConvertOptions,
    /// How the title's root SRVs and UAVs are declared when the root
    /// signature is derived from the shader.
    pub root_views: RootViews,
    /// The widest wave of the host GPU, for victory-shader
    /// (`set_host_max_wave`): Apple GPUs run 32 lanes, so console wave64
    /// compute programs go through its retry ladder instead of declaring a
    /// wave size of 64. A process-wide setting of victory-shader's: every
    /// [`Translator`] of a process must agree on it.
    pub host_max_wave: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options { backend: Backend::default(), convert: ConvertOptions::default(), root_views: RootViews::default(), host_max_wave: 32 }
    }
}

/// What victory-shader says the host binds for a translated shader
/// ([`HostShader`] without its DXIL; see `victory_shader::emit`'s notes).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HostBindings {
    /// The user-data dwords the shader reads and the title root parameter
    /// that fills each.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the console's four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same decoded (D3D12 static sampler values).
    pub static_samplers: Vec<StaticSampler>,
    /// Title root parameters read as root CBVs, SRVs and UAVs.
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub root_indexed_views: Vec<RootIndexedView>,
}

impl HostBindings {
    fn of(host: &HostShader) -> Self {
        HostBindings {
            user_data: host.user_data.clone(),
            samplers: host.samplers.clone(),
            static_samplers: host.static_samplers.clone(),
            root_cbvs: host.root_cbvs.clone(),
            root_srvs: host.root_srvs.clone(),
            root_uavs: host.root_uavs.clone(),
            root_indexed_views: host.root_indexed_views.clone(),
        }
    }

    /// Size of the user-data block in dwords (a multiple of 4).
    pub fn user_data_dwords(&self) -> u32 {
        self.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0).next_multiple_of(4)
    }
}

/// What one entry of the top-level argument buffer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgumentKind {
    /// The stage's user-data dwords, inline (4 bytes each).
    UserData { dwords: u32 },
    /// A root view of title root parameter `slot` (or victory-shader's own
    /// 253, 254, 255): the buffer's 64-bit GPU address; with `table`, the
    /// address of a one-entry descriptor table instead.
    RootView { kind: ViewKind, slot: u8, table: bool },
    /// The 64-bit GPU address of a table with one sampler entry per
    /// immediate sampler, in [`HostBindings::samplers`] order.
    StaticSamplers { count: u32 },
    /// A parameter of a root signature this crate did not derive
    /// (`IRResourceType`, register, space).
    Other { kind: u32, slot: u32, space: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArgumentEntry {
    /// Byte offset in the top-level argument buffer.
    pub offset: u32,
    pub size: u32,
    pub kind: ArgumentKind,
    /// Index of the root parameter (`None` for the static sampler table).
    pub parameter: Option<u32>,
}

/// The layout of the top-level argument buffer the shader was compiled
/// against (the converter's layout of the root signature).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ArgumentLayout {
    pub entries: Vec<ArgumentEntry>,
    /// Bytes the buffer bound at
    /// [`ARGUMENT_BUFFER_BIND_POINT`](runtime::ARGUMENT_BUFFER_BIND_POINT)
    /// must have (0: the shader takes none).
    pub size: u32,
}

/// How long the two halves of a conversion took (when it was made, if the
/// result came from the cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Timing {
    pub translate: Duration,
    pub convert: Duration,
    /// This result was read from the cache.
    pub cached: bool,
}

/// A console shader as a Metal library, and what binding it takes.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalShader {
    pub stage: Stage,
    /// The metallib (`MTLDevice::newLibraryWithData`).
    pub metallib: Vec<u8>,
    /// The name of its one function.
    pub entry_point: String,
    /// The converter's reflection, read ([`Reflection`]) and verbatim.
    pub reflection: Reflection,
    pub reflection_json: String,
    /// The root signature it was compiled against.
    pub root_signature: HostRootSignature,
    /// Where each root parameter lies in the top-level argument buffer.
    pub arguments: ArgumentLayout,
    /// The top-level resources the shader itself uses (a subset of
    /// [`arguments`](Self::arguments), as the converter's reflection lists them).
    pub resources: Vec<ResourceLocation>,
    pub host: HostBindings,
    /// Size of victory-shader's DXIL container.
    pub dxil_len: u32,
    pub timing: Timing,
}

impl MetalShader {
    /// A compute program's threads per threadgroup; a mesh program's.
    pub fn threads_per_group(&self) -> Option<[u32; 3]> {
        match &self.reflection.stage {
            StageInfo::Compute { threads } => Some(*threads),
            StageInfo::Mesh(ms) => Some(ms.num_threads),
            StageInfo::Amplification(a) => Some(a.num_threads),
            _ => None,
        }
    }
}

/// Where conversions are cached unless a [`Translator`] is told otherwise:
/// `$XH_SHADER_METAL_CACHE`, else `shader-metal` under xhost's state
/// directory (`xenora_host::paths::state_dir()`: `$XH_STATE_DIR`, or
/// `xhost-state` beside the game executable, which must have been loaded
/// when neither variable is set).
pub fn default_cache_dir() -> PathBuf {
    match std::env::var_os("XH_SHADER_METAL_CACHE").filter(|d| !d.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => xenora_host::paths::state_dir().join("shader-metal"),
    }
}

pub struct Translator {
    options: Options,
    cache: Option<PathBuf>,
    /// `None`: the converter's library is there but does not load in this process (one built
    /// for another architecture: an x86-64 library in a native arm64 host). The translator
    /// then answers from its cache alone: what an earlier run that could load it converted.
    converter: Option<&'static Converter>,
    converter_path: PathBuf,
    /// Hash of everything but the container, stage and root signature.
    base_key: blake3::Hash,
    /// The same with the other build of the converter ([`converter::OTHER_DYLIB`]) in place of
    /// this one: where to look for a conversion before making one.
    other_key: Option<blake3::Hash>,
    /// The direct chain's keys as they were made while the compiler's path was part of them
    /// ([`msl::carry_identities`]): an entry found under one of these and not under
    /// `base_key` is given a name under `base_key` too.
    carry_keys: Vec<blake3::Hash>,
}

impl Translator {
    /// A translator caching under [`default_cache_dir`].
    pub fn new(options: Options) -> Result<Translator, Error> {
        Self::with_cache(options, Some(default_cache_dir()))
    }

    /// A translator caching under `cache` (`None`: every call converts).
    pub fn with_cache(options: Options, cache: Option<PathBuf>) -> Result<Translator, Error> {
        let direct = options.backend.direct();
        // Without the `metal` toolchain the AIR chain refuses every shader into the converter
        // (which took the process down in its linker, run `tt_2`) and the MSL chain compiles
        // every one on the device under a key no earlier run used: either is minutes of
        // misses or a crash, so a process with a cache stops here, in one line, unless
        // `XH_METAL_COMPILER=0` asked for the device on purpose (the MSL chain only).
        if direct && cache.is_some() && msl::compiler().is_none() && !(msl::on_device_chosen() && options.backend == Backend::Msl) {
            eprintln!(
                "[xhost] shader-metal: FATAL: XH_SHADER_BACKEND={} needs Apple's `metal` compiler and none was found (XH_METAL_COMPILER unset or stale, xcrun -f metal empty under DEVELOPER_DIR and {}): install it with `xcodebuild -downloadComponent MetalToolchain` or set XH_METAL_COMPILER to `xcrun -f metal`'s answer",
                if options.backend == Backend::Air { "air" } else { "msl" },
                msl::DEVELOPER_DIRS.join(", ")
            );
            std::process::exit(78);
        }
        let (converter, converter_path) = match Converter::get() {
            // (the direct chain uses the converter, if it is there, only for a shader its own
            // emitter or the compiler refuses)
            got if direct => (got.ok(), msl::compiler().map_or_else(|| PathBuf::from("newLibraryWithSource"), Path::to_owned)),
            Ok(c) => (Some(c), c.path().to_owned()),
            // (Its file is the cache's key all the same: the entries of the build that could
            // load it are found.)
            Err(LoadError::Load { path, reason }) if cache.is_some() && path.is_file() => {
                eprintln!("[xhost] shader-metal: the converter at {} does not load here ({reason}): shaders come from the cache alone, and one that is not in it is not drawn", path.display());
                (None, path)
            }
            Err(e) => return Err(e.into()),
        };
        victory_shader::emit::set_host_max_wave(options.host_max_wave);
        // (Metal has no 64-bit floats: the console's 64-bit float wave sums in 32 bits)
        victory_shader::emit::set_host_doubles(false);
        // (victory-shader's form of a console wave as two host waves with
        // group barriers, `VICTORY_WAVE_WIDE=1`, stays off as on Windows:
        // on for every program it took `CS_lightAtlas_Sprite` and
        // `CS_lightAtlas_NonLocalLights_Sprite` to it, and the GPU did not
        // finish their command buffer, runs r7 to r9. The cache does not
        // key on the variable: clear it when trying it.)
        let base = |identity: blake3::Hash| {
            let mut h = blake3::Hasher::new();
            h.update(cache::FORMAT);
            h.update(identity.as_bytes());
            let fingerprint = victory_shader::emit::translation_fingerprint();
            h.update(&(fingerprint.len() as u64).to_le_bytes());
            h.update(&fingerprint);
            let c = &options.convert;
            h.update(&(c.min_macos.len() as u64).to_le_bytes());
            h.update(c.min_macos.as_bytes());
            h.update(&c.gpu_family.map_or(u64::MAX, u64::from).to_le_bytes());
            h.update(&c.compatibility_flags.to_le_bytes());
            h.update(&c.validation_flags.to_le_bytes());
            h.update(&c.int_rt_mask.map_or(u32::MAX, u32::from).to_le_bytes());
            h.update(&[options.root_views as u8]);
            // (Only when on: the keys of everything converted before stand.)
            if c.dual_source {
                h.update(b"dual source blending");
            }
            h.finalize()
        };
        // The direct chain's own key: the emitter's source and the compiler.
        let direct_identity = |compiler: &[u8]| {
            let mut h = blake3::Hasher::new();
            h.update(if options.backend == Backend::Air { b"direct AIR" } else { b"direct MSL" });
            let fingerprint = victory_shader::emit::msl_fingerprint();
            h.update(&(fingerprint.len() as u64).to_le_bytes());
            h.update(&fingerprint);
            h.update(msl::LANGUAGE.as_bytes());
            h.update(compiler);
            h.finalize()
        };
        let identity = if direct { direct_identity(&msl::compiler_identity()) } else { converter_identity(&converter_path) };
        let base_key = base(identity);
        let carry_keys = if direct && cache.is_some() { msl::carry_identities().iter().map(|old| base(direct_identity(old))).collect() } else { Vec::new() };
        // (`XH_SHADER_OTHER_CACHE=0`: only this converter's own conversions are used.)
        let other_key = converter::OTHER_DYLIB
            .map(Path::new)
            .filter(|_| !direct)
            .filter(|p| p.is_file() && *p != converter_path && std::env::var("XH_SHADER_OTHER_CACHE").map_or(true, |v| v != "0"))
            .map(|p| base(file_identity(p)));
        Ok(Translator { options, cache, converter, converter_path, base_key, other_key, carry_keys })
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache.as_deref()
    }

    /// The converter's library (whether or not it loads here).
    pub fn converter_path(&self) -> &Path {
        &self.converter_path
    }

    /// Whether shaders that are not in the cache can be converted in this process.
    pub fn converts(&self) -> bool {
        self.converter.is_some() || self.options.backend.direct()
    }

    /// The cache key of a conversion: this translator's options and tools,
    /// the container, the stage, and the root signature given (or that it
    /// is derived).
    fn key(&self, base: &blake3::Hash, container: &[u8], stage: Stage, root_signature: Option<&[u8]>) -> blake3::Hash {
        let mut h = blake3::Hasher::new();
        h.update(base.as_bytes());
        h.update(&[stage as u8, u8::from(root_signature.is_some())]);
        if let Some(blob) = root_signature {
            h.update(&(blob.len() as u64).to_le_bytes());
            h.update(blob);
        }
        h.update(container);
        h.finalize()
    }

    /// Translates the program of `container` for `stage`.
    ///
    /// `root_signature`: a serialized **host** root signature (D3D12's
    /// form, [`HostRootSignature::serialize`]) to compile against, for a
    /// caller that lays out one argument buffer for several stages
    /// ([`HostRootSignature::for_pipeline`]). `None` derives the shader's
    /// own ([`HostRootSignature::for_shader`]). The title's root signature
    /// blob is not what goes here: the translated shader's bindings are
    /// victory-shader's, not the title's.
    pub fn translate(
        &self,
        container: &[u8],
        stage: Stage,
        root_signature: Option<&[u8]>,
    ) -> Result<MetalShader, Error> {
        self.translate_capped(container, stage, root_signature, 0)
    }

    /// [`Translator::translate`], a mesh shader declaring at most
    /// `mesh_vertex_cap` vertices (0: as the program has it): for a mesh
    /// Metal refuses as larger than its 32 KiB
    /// (`victory_shader::emit::with_mesh_vertex_cap`).
    pub fn translate_capped(
        &self,
        container: &[u8],
        stage: Stage,
        root_signature: Option<&[u8]>,
        mesh_vertex_cap: u32,
    ) -> Result<MetalShader, Error> {
        self.translate_linked(container, stage, root_signature, mesh_vertex_cap, None)
    }

    /// The plain inputs (semantic name, index) pixel program `container`
    /// reads once translated: what a mesh shader paired with it has to
    /// output ([`Translator::translate_linked`]).
    pub fn pixel_reads(container: &[u8]) -> Result<Vec<(String, u32)>, Error> {
        let mut read = victory_shader::emit::pixel_inputs_read(container)?;
        read.sort();
        read.dedup();
        Ok(read)
    }

    /// [`Translator::translate_capped`], a mesh shader declaring of its
    /// plain outputs only those in `link` (what its pixel program reads,
    /// sorted: [`Translator::pixel_reads`]); `None`: all of them
    /// (`victory_shader::emit::with_mesh_link`).
    pub fn translate_linked(
        &self,
        container: &[u8],
        stage: Stage,
        root_signature: Option<&[u8]>,
        mesh_vertex_cap: u32,
        link: Option<&[(String, u32)]>,
    ) -> Result<MetalShader, Error> {
        self.translate_variant(container, stage, root_signature, mesh_vertex_cap, link, None)
    }

    /// [`Translator::translate_linked`]; with `rect_continuation`, a vertex
    /// shader as the second half of the console's rectangle lists
    /// (`victory_shader::emit::with_rect_continuation`; the number is the
    /// rectangle's corner vertex, 0 to 2).
    pub fn translate_variant(
        &self,
        container: &[u8],
        stage: Stage,
        root_signature: Option<&[u8]>,
        mesh_vertex_cap: u32,
        link: Option<&[(String, u32)]>,
        rect_continuation: Option<u32>,
    ) -> Result<MetalShader, Error> {
        let link = link.filter(|_| stage == Stage::Mesh);
        let rect_continuation = rect_continuation.filter(|_| stage == Stage::Vertex);
        let load_form = victory_shader::emit::load_form();
        // (The key of this variant from the key of the plain conversion.)
        let derive = |key: blake3::Hash| -> blake3::Hash {
            let key = match rect_continuation {
                Some(corner) => {
                    let mut h = blake3::Hasher::new();
                    h.update(key.as_bytes());
                    h.update(b"rectangle continuation");
                    h.update(&corner.to_le_bytes());
                    h.finalize()
                }
                None => key,
            };
            let key = match link {
                None => key,
                Some(link) => {
                    let mut h = blake3::Hasher::new();
                    h.update(key.as_bytes());
                    h.update(b"mesh outputs linked");
                    for (name, index) in link {
                        h.update(name.to_ascii_uppercase().as_bytes());
                        h.update(&[0]);
                        h.update(&index.to_le_bytes());
                    }
                    h.finalize()
                }
            };
            let key = if mesh_vertex_cap == 0 {
                key
            } else {
                let mut h = blake3::Hasher::new();
                h.update(key.as_bytes());
                h.update(b"mesh vertex cap");
                h.update(&mesh_vertex_cap.to_le_bytes());
                h.finalize()
            };
            // (the host's per-program choice of exact forms, `victory_shader::emit::with_load_form`:
            // none, or both forms off, keeps the key it had before)
            match load_form {
                Some((clamp, square)) if clamp != 0 || square => {
                    let mut h = blake3::Hasher::new();
                    h.update(key.as_bytes());
                    h.update(b"load form");
                    h.update(&[clamp, u8::from(square)]);
                    h.finalize()
                }
                _ => key,
            }
        };
        let key = derive(self.key(&self.base_key, container, stage, root_signature));
        if let Some(dir) = &self.cache {
            match cache::load(dir, &key) {
                Some(cache::Entry::Converted(stored)) => {
                    // (an entry that no longer reads as a shader is converted again)
                    if let Ok(shader) = assemble(*stored, true) {
                        return Ok(shader);
                    }
                }
                Some(cache::Entry::Failed(e)) => return Err(Error::Convert(e)),
                None => {}
            }
            // (What the other build of the converter made of the same shader: drawn with as
            // it is, so a host that has just changed converters starts warm.)
            if let Some(other) = &self.other_key
                && let Some(cache::Entry::Converted(stored)) = cache::load(dir, &derive(self.key(other, container, stage, root_signature)))
                && let Ok(shader) = assemble(*stored, true)
            {
                return Ok(shader);
            }
            // (Made while the compiler's path was part of the key: named under this key too,
            // so the next lookup finds it at once.)
            for old in &self.carry_keys {
                let old_key = derive(self.key(old, container, stage, root_signature));
                match cache::load(dir, &old_key) {
                    Some(cache::Entry::Converted(stored)) => {
                        if let Ok(shader) = assemble(*stored, true) {
                            if cache::carry(dir, &old_key, &key) {
                                msl::count_carried();
                            }
                            return Ok(shader);
                        }
                    }
                    Some(cache::Entry::Failed(e)) => {
                        if cache::carry(dir, &old_key, &key) {
                            msl::count_carried();
                        }
                        return Err(Error::Convert(e));
                    }
                    None => {}
                }
            }
        }
        if self.options.backend.direct() {
            if root_signature.is_some() {
                return Err(Error::Translate(ShaderError::Unsupported { offset: 0, what: "a root signature given to the direct MSL chain, which lays out each shader's own" }));
            }
            let refused = match self.direct(container, stage, mesh_vertex_cap, link, rect_continuation) {
                Ok(cache::Entry::Converted(stored)) => {
                    if let Some(dir) = &self.cache {
                        let _ = cache::store(dir, &key, &cache::Entry::Converted(stored.clone()));
                    }
                    return assemble(*stored, false);
                }
                Ok(cache::Entry::Failed(e)) => Error::Convert(e),
                Err(e) => e,
            };
            // Refused by the direct chain: through the converter instead where it is there
            // (the two bind alike), kept under the direct chain's key and counted.
            if self.converter.is_none() || matches!(refused, Error::StageMismatch { .. }) {
                if let (Some(dir), Error::Convert(e)) = (&self.cache, &refused) {
                    let _ = cache::store(dir, &key, &cache::Entry::Failed(e.clone()));
                }
                return Err(refused);
            }
            let n = msl::FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 8 || n.is_power_of_two() {
                eprintln!("[xhost] shader-metal: the direct MSL chain refused a {} shader ({}): through the converter instead ({} so far)", stage.name(), refused.category(), n + 1);
            }
        }
        let Some(converter) = self.converter else {
            return Err(Error::Convert(ConvertError { step: "not in the cache, and the converter does not load in this process", code: 0, payload: String::new() }));
        };
        let started = Instant::now();
        let host = victory_shader::emit::with_rect_continuation(rect_continuation, || victory_shader::emit::with_mesh_link(link, || victory_shader::emit::with_mesh_vertex_cap(mesh_vertex_cap, || victory_shader::emit::translate(container))))?;
        let translate = started.elapsed();
        if Stage::of(host.stage) != Some(stage) {
            return Err(Error::StageMismatch { asked: stage, found: host.stage });
        }
        // Metal has no 64-bit floats, and the converter aborts its process on DXIL that uses
        // them ("Unhandled LLVM type for getMinMaxConstants": the title's tiled volumetrics
        // before victory-shader counted their lanes without doubles). Refused here instead.
        if declares_doubles(&host.dxil) {
            return Err(Error::Translate(ShaderError::Unsupported { offset: 0, what: "64-bit floats, which Metal does not have" }));
        }
        let root = match root_signature {
            Some(blob) => HostRootSignature::parse(blob)?,
            None => HostRootSignature::for_shader(&host, stage, self.options.root_views),
        };
        let started = Instant::now();
        let compiled = converter.compile(&host.dxil, &root, &self.options.convert);
        let convert = started.elapsed();
        let entry = match compiled {
            Ok(c) => cache::Entry::Converted(Box::new(cache::Stored {
                stage,
                metallib: c.metallib,
                entry_point: c.entry_point,
                reflection_json: c.reflection_json,
                needs_function_constants: c.needs_function_constants,
                root_signature: root.serialize(),
                resources: c.resources,
                root_resources: c.root_resources,
                host: HostBindings::of(&host),
                dxil_len: host.dxil.len() as u32,
                translate_micros: translate.as_micros() as u64,
                convert_micros: convert.as_micros() as u64,
            })),
            Err(e) => cache::Entry::Failed(e),
        };
        if let Some(dir) = &self.cache
            && let Err(e) = cache::store(dir, &key, &entry)
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("[xhost] shader-metal: cache at {} is not written: {e}", dir.display()));
        }
        match entry {
            cache::Entry::Converted(stored) => assemble(*stored, false),
            cache::Entry::Failed(e) => Err(Error::Convert(e)),
        }
    }
}

impl Translator {
    /// The direct chain for one container: the source, and its metallib where the `metal`
    /// compiler is there (else the source itself, compiled when the library is made).
    fn direct(
        &self,
        container: &[u8],
        stage: Stage,
        mesh_vertex_cap: u32,
        link: Option<&[(String, u32)]>,
        rect_continuation: Option<u32>,
    ) -> Result<cache::Entry, Error> {
        use victory_shader::emit::{MslConfig, translate_msl, with_mesh_link, with_mesh_vertex_cap, with_rect_continuation};
        let c = &self.options.convert;
        let config = MslConfig {
            bounds_check: c.compatibility_flags & 1 != 0,
            position_invariant: c.compatibility_flags & 16 != 0,
            dual_source: c.dual_source,
            root_views_tables: self.options.root_views == RootViews::Tables,
            air: self.options.backend == Backend::Air,
            direct_bind: c.compatibility_flags & COMPAT_DIRECT_BIND != 0,
            direct_strides: c.compatibility_flags & COMPAT_DIRECT_STRIDES != 0,
        };
        let started = Instant::now();
        let (host, out) = with_rect_continuation(rect_continuation, || with_mesh_link(link, || with_mesh_vertex_cap(mesh_vertex_cap, || translate_msl(container, &config))))?;
        let translate = started.elapsed();
        if Stage::of(host.stage) != Some(stage) {
            return Err(Error::StageMismatch { asked: stage, found: host.stage });
        }
        let root = HostRootSignature::for_shader(&host, stage, self.options.root_views);
        let locations: Vec<ResourceLocation> = out
            .root_locations
            .iter()
            .map(|&(kind, space, slot, top_level_offset, size_bytes)| ResourceLocation { kind, space, slot, top_level_offset, size_bytes, name: String::new() })
            .collect();
        // The source's argument buffer is the root signature's, entry for entry: the
        // renderer fills it from the signature.
        let expected = root.params.len() + usize::from(!root.static_samplers.is_empty());
        let user_data = locations.first().filter(|l| l.kind == 1).map_or(0, |l| l.size_bytes);
        if locations.len() != expected || user_data != u64::from(host.user_data_dwords()) * 4 {
            return Err(Error::Translate(ShaderError::Unsupported { offset: 0, what: "an argument buffer that is not the root signature's (the MSL emitter and the host disagree)" }));
        }
        let started = Instant::now();
        let library = match msl::compiler() {
            Some(compiler) => msl::compile_kept(self.cache.as_deref(), compiler, &out.source),
            None if config.air => Err("the Metal toolchain is not installed (xcodebuild -downloadComponent MetalToolchain): AIR text cannot be assembled".to_owned()),
            None => Ok(out.source.into_bytes()),
        };
        let convert = started.elapsed();
        Ok(match library {
            Ok(metallib) => cache::Entry::Converted(Box::new(cache::Stored {
                stage,
                metallib,
                entry_point: if config.direct_bind { victory_shader::emit::MSL_ENTRY_DIRECT } else { victory_shader::emit::MSL_ENTRY }.to_owned(),
                reflection_json: out.reflection_json,
                needs_function_constants: false,
                root_signature: root.serialize(),
                resources: locations.clone(),
                root_resources: locations,
                host: HostBindings::of(&host),
                dxil_len: 0,
                translate_micros: translate.as_micros() as u64,
                convert_micros: convert.as_micros() as u64,
            })),
            Err(messages) => cache::Entry::Failed(ConvertError { step: "metal compiler", code: 0, payload: messages.chars().take(2000).collect() }),
        })
    }

    /// Assembles a precompiled hand-written compute override metallib (`XH_GPU_METALLIB_DIR`)
    /// directly from the console container's metadata without invoking the DXIL-to-Metal
    /// converter. Used when the original shader fails conversion (e.g. `UnsupportedWaveSize`)
    /// even though a hand-written Metal kernel is bundled for it.
    pub fn assemble_override(&self, container: &[u8], stage: Stage, metallib: Vec<u8>, entry_point: String) -> Result<MetalShader, Error> {
        use victory_shader::emit::{ROOT_CBV_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, USER_DATA_SPACE};
        if stage != Stage::Compute {
            return Err(Error::Translate(ShaderError::Unsupported { offset: 0, what: "override metallib assembly is compute-only" }));
        }
        let parsed = victory_shader::Container::parse(container)
            .map_err(|_| Error::Translate(ShaderError::Unsupported { offset: 0, what: "invalid console shader container" }))?;
        let part = parsed
            .part(victory_shader::FourCC::DXIL)
            .or_else(|| parsed.part(victory_shader::FourCC::ACCC))
            .ok_or(Error::Translate(ShaderError::Unsupported { offset: 0, what: "console shader container missing DXIL/ACCC part" }))?;
        let threads = victory_shader::native_programs(part.data)
            .ok()
            .and_then(|programs| {
                programs.into_iter().find_map(|p| match p.io {
                    victory_shader::native::StageIo::Cs(cs) => Some(cs.threads),
                    _ => None,
                })
            })
            .unwrap_or([1, 1, 1]);
        let started = Instant::now();
        let host = victory_shader::emit::translate(container)?;
        let translate = started.elapsed();
        if Stage::of(host.stage) != Some(stage) {
            return Err(Error::StageMismatch { asked: stage, found: host.stage });
        }
        let root = HostRootSignature::for_shader(&host, stage, self.options.root_views);
        let mut locations = Vec::new();
        let mut entries = Vec::new();
        let mut offset = 0u32;
        let dwords = host.user_data_dwords();
        if dwords > 0 {
            let size = u64::from(dwords) * 4;
            locations.push(ResourceLocation { kind: 1, space: USER_DATA_SPACE, slot: 0, top_level_offset: offset, size_bytes: size, name: String::new() });
            entries.push(format!(r#"{{"EltOffset":{offset},"Name":"","Size":{size},"Slot":0,"Space":{USER_DATA_SPACE},"Type":"Constant"}}"#));
            offset += dwords * 4;
        }
        for (kind, slots) in [(2u32, &host.root_cbvs), (3, &host.root_srvs), (4, &host.root_uavs)] {
            for &slot in slots {
                let ours = match kind {
                    4 => slot == SLOT_FAULTS,
                    _ => slot == SLOT_STRIDES || slot == SLOT_MEMORY,
                };
                let table = kind != 2 && self.options.root_views == RootViews::Tables && !ours;
                let name = match (kind, table) {
                    (_, true) => "Table",
                    (2, _) => "CBV",
                    (3, _) => "SRV",
                    _ => "UAV",
                };
                let loc_kind = if table { 0 } else { kind };
                locations.push(ResourceLocation { kind: loc_kind, space: ROOT_CBV_SPACE, slot: u32::from(slot), top_level_offset: offset, size_bytes: 8, name: String::new() });
                entries.push(format!(r#"{{"EltOffset":{offset},"Name":"","Size":8,"Slot":{slot},"Space":{ROOT_CBV_SPACE},"Type":"{name}"}}"#));
                offset += 8;
            }
        }
        if !host.static_samplers.is_empty() {
            locations.push(ResourceLocation { kind: 0, space: u32::MAX, slot: u32::MAX, top_level_offset: offset, size_bytes: 8, name: String::new() });
            entries.push(format!(r#"{{"EltOffset":{offset},"Name":"","Size":8,"Slot":{},"Space":{},"Type":"Table"}}"#, u32::MAX, u32::MAX));
        }
        let reflection_json = format!(
            r#"{{"EntryPoint":"{entry_point}","FunctionConstants":[],"NeedsFunctionConstants":false,"ShaderType":"Compute","TopLevelArgumentBuffer":[{}],"state":{{"tg_size":[{},{},{}]}}}}"#,
            entries.join(","),
            threads[0],
            threads[1],
            threads[2],
        );
        assemble(
            cache::Stored {
                stage,
                metallib,
                entry_point,
                reflection_json,
                needs_function_constants: false,
                root_signature: root.serialize(),
                resources: locations.clone(),
                root_resources: locations,
                host: HostBindings::of(&host),
                dxil_len: 0,
                translate_micros: translate.as_micros() as u64,
                convert_micros: 0,
            },
            false,
        )
    }
}

/// Whether a translated program's DXIL container declares 64-bit floats (bit 0 of its
/// `SFI0` features, D3D's "requires doubles").
fn declares_doubles(dxil: &[u8]) -> bool {
    victory_shader::Container::parse(dxil)
        .ok()
        .and_then(|c| c.part(victory_shader::FourCC::SFI0).map(|p| p.data.first().is_some_and(|b| b & 1 != 0)))
        .unwrap_or(false)
}

/// What tells one build of the converter from another: its file's bytes.
fn converter_identity(path: &Path) -> blake3::Hash {
    static IDENTITY: OnceLock<blake3::Hash> = OnceLock::new();
    *IDENTITY.get_or_init(|| file_identity(path))
}

fn file_identity(path: &Path) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    match std::fs::File::open(path) {
        Ok(mut file) => {
            let _ = std::io::copy(&mut file, &mut h);
        }
        Err(_) => {
            h.update(path.as_os_str().as_encoded_bytes());
        }
    }
    h.finalize()
}

fn assemble(s: cache::Stored, cached: bool) -> Result<MetalShader, Error> {
    let reflection = Reflection::parse(&s.reflection_json).map_err(Error::Reflection)?;
    let root_signature = HostRootSignature::parse(&s.root_signature)?;
    let arguments = argument_layout(&root_signature, &s.root_resources);
    Ok(MetalShader {
        stage: s.stage,
        metallib: s.metallib,
        entry_point: s.entry_point,
        reflection,
        reflection_json: s.reflection_json,
        root_signature,
        arguments,
        resources: s.resources,
        host: s.host,
        dxil_len: s.dxil_len,
        timing: Timing {
            translate: Duration::from_micros(s.translate_micros),
            convert: Duration::from_micros(s.convert_micros),
            cached,
        },
    })
}

/// The converter lists the root parameters in order, then one table for the
/// static samplers if there are any.
fn argument_layout(root: &HostRootSignature, locations: &[ResourceLocation]) -> ArgumentLayout {
    let roles = root.roles();
    let entries: Vec<ArgumentEntry> = locations
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let table = matches!(root.params.get(i).map(|p| &p.kind), Some(rootsig::ParamKind::Table(_)));
            let kind = match roles.get(i) {
                Some(Some(rootsig::Role::UserData { dwords })) => ArgumentKind::UserData { dwords: *dwords },
                Some(Some(rootsig::Role::RootView { kind, slot })) => {
                    ArgumentKind::RootView { kind: *kind, slot: *slot, table }
                }
                None if i == root.params.len() && !root.static_samplers.is_empty() && l.kind == 0 => {
                    ArgumentKind::StaticSamplers { count: root.static_samplers.len() as u32 }
                }
                _ => ArgumentKind::Other { kind: l.kind, slot: l.slot, space: l.space },
            };
            ArgumentEntry {
                offset: l.top_level_offset,
                size: l.size_bytes as u32,
                kind,
                parameter: (i < root.params.len()).then_some(i as u32),
            }
        })
        .collect();
    let size = entries.iter().map(|e| e.offset + e.size).max().unwrap_or(0);
    ArgumentLayout { entries, size }
}

/// Translates the program of `container` for `stage` with the default
/// [`Options`], caching under [`default_cache_dir`]. See
/// [`Translator::translate`] for `root_signature`.
pub fn translate(container: &[u8], stage: Stage, root_signature: Option<&[u8]>) -> Result<MetalShader, Error> {
    static DEFAULT: OnceLock<Result<Translator, LoadError>> = OnceLock::new();
    let translator = DEFAULT
        .get_or_init(|| match Translator::new(Options::default()) {
            Ok(t) => Ok(t),
            Err(Error::Load(e)) => Err(e),
            Err(_) => unreachable!("making a translator fails only when the converter does not load"),
        })
        .as_ref()
        .map_err(Clone::clone)?;
    translator.translate(container, stage, root_signature)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read-only probe of the carry-over against a real cache (ignored by default; it reads
    /// `XSM_CARRY_PROBE_CAPTURE`, a capture's `shaders` folder, and `XH_SHADER_METAL_CACHE`,
    /// and writes nothing): for each captured program, as the game's AIR chain would key it
    /// (direct bind; bounds checks for compute, position invariance for the draw stages; no
    /// per-program variant), whether its entry is under the new key and whether it is under
    /// an old, path-keyed one ([`msl::carry_identities`]).
    #[test]
    #[ignore]
    fn carry_probe() {
        let (Some(capture), Some(cache)) = (std::env::var_os("XSM_CARRY_PROBE_CAPTURE"), std::env::var_os("XH_SHADER_METAL_CACHE")) else { return };
        let cache = PathBuf::from(cache);
        let make = |flags: u32| {
            let mut o = Options::default();
            o.backend = Backend::Air;
            o.convert.compatibility_flags = flags | COMPAT_DIRECT_BIND;
            Translator::with_cache(o, Some(cache.clone())).expect("translator")
        };
        let (compute, draw) = (make(1), make(16));
        let (mut n, mut new, mut old, mut either) = (0u64, 0u64, 0u64, 0u64);
        let mut by_key = vec![0u64; compute.carry_keys.len()];
        for entry in std::fs::read_dir(capture).expect("capture").flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(stage) = name.split('.').nth(1).and_then(Stage::from_name) else { continue };
            let Ok(container) = std::fs::read(entry.path()) else { continue };
            let t = if stage == Stage::Compute { &compute } else { &draw };
            n += 1;
            let here = cache::path(&cache, &t.key(&t.base_key, &container, stage, None)).is_file();
            let found: Vec<bool> = t.carry_keys.iter().map(|k| cache::path(&cache, &t.key(k, &container, stage, None)).is_file()).collect();
            for (count, hit) in by_key.iter_mut().zip(&found) {
                *count += u64::from(*hit);
            }
            let there = found.contains(&true);
            new += u64::from(here);
            old += u64::from(there);
            either += u64::from(here || there);
        }
        eprintln!("carry probe: {n} programs; under the new key {new}; under an old path-keyed one {old}; either {either}; by old key (msl::carry_identities' order) {by_key:?}");
    }

    #[test]
    fn stages_have_the_captures_names() {
        for stage in [Stage::Vertex, Stage::Pixel, Stage::Compute, Stage::Mesh, Stage::Amplification] {
            assert_eq!(Stage::from_name(stage.name()), Some(stage));
        }
        assert_eq!(Stage::from_name("hull"), None);
    }

    #[test]
    fn arguments_follow_the_root_parameters() {
        let root = HostRootSignature {
            params: vec![
                rootsig::Param {
                    kind: rootsig::ParamKind::Constants { register: 0, space: 0, dwords: 8 },
                    visibility: rootsig::Visibility::All,
                },
                rootsig::Param {
                    kind: rootsig::ParamKind::View { kind: ViewKind::Srv, register: 255, space: 1, flags: 2 },
                    visibility: rootsig::Visibility::All,
                },
            ],
            static_samplers: vec![rootsig::StaticSampler {
                filter: 0,
                address: [1; 3],
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison: 4,
                border: 0,
                min_lod: 0.0,
                max_lod: 0.0,
                register: 0,
                space: 0,
                visibility: rootsig::Visibility::All,
            }],
            flags: 0xc00,
        };
        // As the converter reported them for such a signature.
        let location = |kind, space, slot, top_level_offset, size_bytes| ResourceLocation {
            kind,
            space,
            slot,
            top_level_offset,
            size_bytes,
            name: String::new(),
        };
        let locations = [location(1, 0, 0, 0, 32), location(3, 1, 255, 32, 8), location(0, u32::MAX, u32::MAX, 40, 8)];
        let layout = argument_layout(&root, &locations);
        assert_eq!(layout.size, 48);
        assert_eq!(
            layout.entries.iter().map(|e| (e.offset, e.kind, e.parameter)).collect::<Vec<_>>(),
            [
                (0, ArgumentKind::UserData { dwords: 8 }, Some(0)),
                (32, ArgumentKind::RootView { kind: ViewKind::Srv, slot: 255, table: false }, Some(1)),
                (40, ArgumentKind::StaticSamplers { count: 1 }, None),
            ]
        );
    }

    #[test]
    fn doubles_are_read_from_the_feature_flags() {
        // a DXBC container of one SFI0 part: header (magic, digest, version, size, count),
        // the part's offset, then the part
        let container = |features: u64| {
            let mut c = b"DXBC".to_vec();
            c.extend([0u8; 16]);
            c.extend(1u32.to_le_bytes());
            c.extend((32u32 + 4 + 8 + 8).to_le_bytes());
            c.extend(1u32.to_le_bytes());
            c.extend(36u32.to_le_bytes());
            c.extend(b"SFI0");
            c.extend(8u32.to_le_bytes());
            c.extend(features.to_le_bytes());
            c
        };
        assert!(super::declares_doubles(&container(1)));
        assert!(super::declares_doubles(&container(0x81)));
        assert!(!super::declares_doubles(&container(0x80)));
        assert!(!super::declares_doubles(b"not a container"));
    }

    #[test]
    fn failures_have_categories() {
        let e = Error::Translate(ShaderError::Unsupported { offset: 0x40, what: "s_example" });
        assert_eq!(e.category(), "translate: unsupported: s_example");
        let e = Error::Convert(ConvertError { step: "compile", code: 6, payload: String::new() });
        assert_eq!(e.category(), "convert: compile 6 (UnsupportedWaveSize)");
    }
}
