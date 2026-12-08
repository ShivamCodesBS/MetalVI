//! Title shaders as Metal functions.
//!
//! The title's shaders are native AMD GFX10 machine code in DXBC
//! containers. `xenora_shader_metal` turns one into a Metal library:
//! `victory_shader::emit::translate` decodes it and emits DXIL (SM 6.6,
//! `ResourceDescriptorHeap[]` indexing), and Apple's Metal Shader Converter
//! (`libmetalirconverter`, found by that crate: `XH_METALIRCONVERTER`)
//! compiles the DXIL. [`translate`] runs that chain for one stage, with the
//! crate's disk cache, and makes the `MTLFunction`.
//!
//! One translation per container, shared by every pipeline that uses it
//! ([`SHADERS`]). A stage that does not translate has no Metal function,
//! and its pipeline no host pipeline: its draws and dispatches are skipped
//! and counted under the reason ([`Unavailable`]), never drawn with
//! something else.
//!
//! shortcut: the converter runs in this process. A container that makes it
//! abort takes the title with it (`xsm-validate` isolates such shaders in
//! child processes; nothing here does).

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLDevice, MTLFunction, MTLLibrary, MTLResourceOptions, MTLSamplerState,
};
use victory_shader::UsedResource;
use xenora_shader_metal as xsm;

use super::sampler::{self, Sampler};
use super::{Buffer, Host, Shared};

pub(crate) use xsm::Stage;

/// Descriptors read through one `RootType::Table` slot on a shader.
#[derive(Clone)]
pub(crate) struct TableGroup {
    pub(crate) slot: u8,
    pub(crate) entries: Vec<UsedResource>,
}

fn group_table_used(used: &[UsedResource]) -> Vec<TableGroup> {
    let mut groups: Vec<TableGroup> = Vec::new();
    for u in used
        .iter()
        .filter(|u| u.root == victory_shader::RootType::Table)
    {
        if let Some(g) = groups.iter_mut().find(|g| g.slot == u.slot) {
            g.entries.push(u.clone());
        } else {
            groups.push(TableGroup {
                slot: u.slot,
                entries: vec![u.clone()],
            });
        }
    }
    groups
}

/// Retained Metal library + function pair; dropped once pipelines are compiled
/// when `spilled_metallib` is available so Apple's Metal compiler/AIR metadata
/// does not stay resident in Malloc for the life of the process.
struct CompiledFn {
    function: Retained<ProtocolObject<dyn MTLFunction>>,
    _library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// Cumulative count of `MTLLibrary`+`MTLFunction` pairs released after PSO creation.
pub(crate) static LIBRARIES_DROPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Cumulative count of `MTLLibrary`+`MTLFunction` pairs re-hydrated from spill on demand.
pub(crate) static LIBRARIES_REHYDRATED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A translated stage.
pub(crate) struct MetalShader {
    pub(crate) stage: Stage,
    /// The hash the log names the container by.
    pub(crate) hash: String,
    compiled: Mutex<Option<CompiledFn>>,
    /// Clean file-backed spill slice of the compiled metallib (`XH_MEM_SPILL=1`),
    /// allowing `compiled` to be dropped after PSO creation and re-hydrated on
    /// demand if a new pipeline variant is ever needed.
    spilled_metallib: Option<&'static [u8]>,
    /// Last frame `function()` was requested (for `trim_idle_libraries`).
    last_fn_frame: std::sync::atomic::AtomicU32,
    /// The converter's reflection, the argument buffer's layout and what
    /// `victory-shader` says the host binds (the metallib's bytes are let
    /// go once the library is made).
    pub(crate) info: xsm::MetalShader,
    /// The descriptors the console program reads through its tables.
    pub(crate) used: Vec<UsedResource>,
    /// Pre-filtered subset of `used` with `root == RootType::Table`, grouped by `slot` for per-slot pass caching.
    pub(crate) table_groups: Vec<TableGroup>,
    /// The table of its immediate samplers (one descriptor entry each), if
    /// it has any; the argument buffer holds its GPU address.
    pub(crate) samplers: Option<Buffer>,
    _sampler_states: Vec<Sampler>,
    /// Its image atomics (`atomic_textures::sites`): a call does not run
    /// while one of them would go through a texture with narrower texels.
    pub(crate) atomic_sites: Vec<super::atomic_textures::Site>,
    /// Reads buffers it picks from the whole view heap by an index it
    /// computes (`victory_shader::emit::SLOT_STRIDES`).
    pub(crate) picks_from_heap: bool,
    /// Where each of its picks from the resource heap takes its index
    /// (`victory_shader::resource::heap_picks`): `Some` when every pick's
    /// index is known on the CPU at the call, so the call makes exactly
    /// those slots current instead of the whole heap (`draw.rs`).
    pub(crate) cpu_picks: Option<Vec<victory_shader::resource::HeapPick>>,
    /// Of a program whose picks are not all known (`cpu_picks` is `None`):
    /// those that are. The call says so of their slots (`Mirror::used`:
    /// what `textures::by_use` keeps at full size), no more.
    pub(crate) known_picks: Vec<victory_shader::resource::HeapPick>,
    /// Reads or writes title memory by raw address
    /// (`victory_shader::emit::SLOT_MEMORY`).
    pub(crate) memory_by_address: bool,
    /// Belongs to `XboxBvhBuilder` (`spill::is_spilled`) or stores to title
    /// memory by raw address: stays off while no BVH builder runs.
    pub(crate) bvh_builder: bool,
    /// Role in the indirect-light stand-in (`super::ambient`), for compute.
    pub(crate) ambient: Option<super::ambient::Role>,
    /// A pass of the title's upscaler (FSR 4's network: programs with no
    /// name of the title's, only the model pass's): what it writes is not
    /// what the lit view shows (`super::lit::skips_upscaler`).
    pub(crate) upscaler: bool,
    /// Pure shading/lighting/RT/post/upscaler compute program skipped in
    /// wireframe-only mode (`super::wire::skip_compute_container`).
    pub(crate) wire_skip: bool,
    /// Sibling compute dispatch family (0 = none; 1 = `CS_RaytracingResolve`,
    /// 2 = `CS_Gather_Classified`, 3 = `CS_GatherRaymarchedLocalLights`,
    /// 4 = `CS_BatchCull`): variants within the same family execute over
    /// disjoint material/tile bins with no D3D12 UAV barrier between them, so
    /// `Concurrency::Same` lets them overlap instead of inserting barriers on
    /// every shader-hash transition.
    pub(crate) concurrent_family: u8,
    /// Static write-scope bitmask (`SCOPE_BUFFERS`, `SCOPE_TEXTURES`, or
    /// `SCOPE_ALL`) derived from the shader's UAV/heap/by-address metadata,
    /// used to pick the minimal `MTLBarrierScope` in concurrent compute passes.
    pub(crate) write_scope: u8,
}
// SAFETY: libraries and functions are immutable and free-threaded, as are
// the sampler states and the table's buffer, which is never written after
// it is made.
unsafe impl Send for MetalShader {}
// SAFETY: as above.
unsafe impl Sync for MetalShader {}

impl MetalShader {
    /// Whether the program is a direct-bind one (`super::direct`): its entry point says.
    pub(crate) fn direct(&self) -> bool {
        self.info.entry_point == victory_shader::emit::MSL_ENTRY_DIRECT
    }

    /// Returns the `MTLFunction` for pipeline compilation, transparently
    /// re-hydrating the `MTLLibrary` from the zero-footprint spill file if it
    /// was previously released by [`Self::release_library`].
    pub(crate) fn function(
        &self,
        host: &Host,
    ) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, Unavailable> {
        use std::sync::atomic::Ordering::Relaxed;
        self.last_fn_frame
            .store(super::stats::C.frames.load(Relaxed) as u32, Relaxed);
        let mut g = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = g.as_ref() {
            return Ok(c.function.clone());
        }
        let Some(kept) = self.spilled_metallib else {
            return Err(Unavailable::Library(
                "shader library was released without spill backing".to_owned(),
            ));
        };
        let (lib, func) = objc2::rc::autoreleasepool(|_| {
            let data = dispatch2::DispatchData::from_static_bytes(kept);
            let lib = host.device.newLibraryWithData_error(&data).map_err(|e| {
                Unavailable::Library(format!(
                    "rehydrate newLibraryWithData: {}",
                    e.localizedDescription()
                ))
            })?;
            let func = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str(
                    &self.info.entry_point,
                ))
                .ok_or_else(|| {
                    Unavailable::Library(format!(
                        "rehydrate: missing function {:?}",
                        self.info.entry_point
                    ))
                })?;
            Ok((lib, func))
        })?;
        LIBRARIES_REHYDRATED.fetch_add(1, Relaxed);
        let out = func.clone();
        *g = Some(CompiledFn {
            function: func,
            _library: lib,
        });
        Ok(out)
    }

    /// Drops the retained `MTLLibrary` and `MTLFunction` to reclaim Apple Metal's
    /// parsed AIR/compiler heap memory, provided `spilled_metallib` can re-hydrate
    /// them on demand. Returns `true` if a live library was released.
    pub(crate) fn release_library(&self) -> bool {
        if self.spilled_metallib.is_none() {
            return false;
        }
        let dropped = self
            .compiled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .is_some();
        if dropped {
            LIBRARIES_DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        dropped
    }
}

/// Drops `MTLLibrary`+`MTLFunction` on cached graphics/compute shaders whose
/// function has not been needed to compile a new PSO variant for >= 120 frames.
pub(crate) fn trim_idle_libraries(frame: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Ok(guard) = SHADERS.try_lock() else {
        return;
    };
    let Some(map) = guard.as_ref() else { return };
    let mut dropped = 0u64;
    for slot in map.values() {
        if let Some(Ok(shader)) = slot.get() {
            if shader.spilled_metallib.is_none() {
                continue;
            }
            let last = shader.last_fn_frame.load(Relaxed);
            if frame.wrapping_sub(last) >= 120
                && frame.wrapping_sub(last) < u32::MAX / 2
                && shader.release_library()
            {
                dropped += 1;
            }
        }
    }
    if dropped != 0 {
        tracing::info!(
            frame,
            dropped,
            total_dropped = LIBRARIES_DROPPED.load(Relaxed),
            total_rehydrated = LIBRARIES_REHYDRATED.load(Relaxed),
            "released idle MTLLibrary/MTLFunction shader objects"
        );
    }
}

#[cfg(test)]
impl MetalShader {
    /// A stage written by hand in the Metal Shading Language to the
    /// converter's binding model, for tests of the encoding: `info` says
    /// what it binds as a translation's would.
    pub(crate) fn for_test(
        host: &Host,
        source: &str,
        info: xsm::MetalShader,
        used: Vec<UsedResource>,
    ) -> MetalShader {
        let library = host
            .device
            .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(source), None)
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
        let function = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(&info.entry_point))
            .expect("the function");
        let table_groups = group_table_used(&used);
        MetalShader {
            stage: info.stage,
            hash: "test".to_owned(),
            compiled: Mutex::new(Some(CompiledFn {
                function,
                _library: library,
            })),
            spilled_metallib: None,
            last_fn_frame: std::sync::atomic::AtomicU32::new(0),
            info,
            used,
            table_groups,
            samplers: None,
            _sampler_states: Vec::new(),
            atomic_sites: Vec::new(),
            picks_from_heap: false,
            cpu_picks: None,
            known_picks: Vec::new(),
            memory_by_address: false,
            bvh_builder: false,
            ambient: None,
            upscaler: false,
            wire_skip: false,
            concurrent_family: 0,
            write_scope: super::exec::SCOPE_ALL,
        }
    }
}

/// Why a stage, or a pipeline, has nothing to run on the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Unavailable {
    /// The Metal Shader Converter is not there.
    NoTranslator(String),
    /// A stage nothing translates (hull, domain, geometry, amplification).
    Stage(&'static str),
    /// `victory-shader` refuses the container.
    Translate(String),
    /// The converter refuses the DXIL.
    Convert(String),
    /// Metal refuses the library, or it has no such function.
    Library(String),
    /// What the pipeline needs that the backend does not do yet.
    Unsupported(&'static str),
    /// Metal refuses the pipeline state.
    Pipeline(String),
}

impl Unavailable {
    /// The reason as counted: the kind, and what within it (without the
    /// text Metal adds, which varies by shader).
    pub(crate) fn reason(&self) -> String {
        match self {
            Unavailable::NoTranslator(_) => {
                "no shader translator (Metal Shader Converter not loaded)".to_owned()
            }
            Unavailable::Stage(stage) => format!("a {stage} stage, which nothing translates"),
            Unavailable::Translate(what) | Unavailable::Convert(what) => what.clone(),
            Unavailable::Library(_) => "Metal refused the shader library".to_owned(),
            Unavailable::Unsupported(what) => (*what).to_owned(),
            Unavailable::Pipeline(_) => "Metal refused the pipeline state".to_owned(),
        }
    }
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unavailable::NoTranslator(why) => write!(f, "no shader translator available: {why}"),
            Unavailable::Library(why) | Unavailable::Pipeline(why) => {
                write!(f, "{}: {why}", self.reason())
            }
            _ => f.write_str(&self.reason()),
        }
    }
}

/// The process's translator: the default options (host wave 32) and the
/// shader crate's cache directory (`XH_SHADER_METAL_CACHE`, else
/// `shader-metal` under the state directory).
fn translator() -> Result<&'static xsm::Translator, Unavailable> {
    translator_for(true, false, false)
}

/// The translator of compute programs (`checked`) or of the stages of
/// draws: they differ in the converter's bounds checks.
/// `direct`: for direct bind (`super::direct`, `xsm::COMPAT_DIRECT_BIND`): a program that
/// reads the title's view records and the host's two tables.
fn translator_for(
    checked: bool,
    dual: bool,
    direct: bool,
) -> Result<&'static xsm::Translator, Unavailable> {
    static TRANSLATORS: [OnceLock<Result<xsm::Translator, String>>; 8] =
        [const { OnceLock::new() }; 8];
    TRANSLATORS[usize::from(checked) + 2 * usize::from(dual) + 4 * usize::from(direct)]
        .get_or_init(|| {
            // (This crate's own tests keep no cache: the state directory
            // is the runtime's.)
            #[cfg(test)]
            let made = xsm::Translator::with_cache(xsm::Options::default(), None);
            #[cfg(not(test))]
            let made = {
                // The converter's compatibility flags, 1 by default: bounds
                // checks on buffer loads and stores. D3D12 and the console
                // drop a store past the end of a view and read zeros there;
                // the title's skinning and hair programs count on it (their
                // dispatches are rounded up), and without the checks those
                // stores went into whatever Metal buffer lay behind the
                // view's: streamed resources' pages, on which the title
                // then faulted (runs g10, g11; none with the checks, g12,
                // g17). `XH_SHADER_METAL_COMPAT=<n>`: other flags (0: none).
                // Part of the cache key.
                let mut options = xsm::Options::default();
                // `XH_SHADER_BACKEND=msl`: victory-shader's own Metal Shading Language
                // source instead of DXIL through the converter (same bindings).
                options.backend = xsm::Backend::from_env();
                // Compute programs only: with the checks, the mesh stages
                // of the world read one normal and one colour for every
                // vertex (their root views carry no length for the check;
                // run p4). `XH_SHADER_METAL_COMPAT_DRAW=<n>`: the draw
                // stages' flags, 16 by default: position invariance, so
                // that a pass testing depth EQUAL against a pre-pass drawn
                // with another program of the same geometry gets the same
                // depth (without it most of such a pass failed its test).
                let (name, default) = if checked { ("XH_SHADER_METAL_COMPAT", 1) } else { ("XH_SHADER_METAL_COMPAT_DRAW", 16) };
                options.convert.compatibility_flags = std::env::var(name).ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(default) | if direct { xsm::COMPAT_DIRECT_BIND } else { 0 };
                // (A pixel stage of a pipeline that blends with SRC1 factors:
                // `translate_pixel_dual`.)
                options.convert.dual_source = dual;
                xsm::Translator::new(options)
            };
            match made {
            Ok(t) => {
                if t.options().backend.direct() {
                    tracing::info!(
                        backend = ?t.options().backend,
                        compiler = %t.converter_path().display(),
                        ahead_of_time = xsm::msl::compiler().is_some(),
                        checked,
                        cache = ?t.cache_dir().map(|d| d.display().to_string()),
                        "shader translation: victory-shader's own output for Metal (XH_SHADER_BACKEND=msl: source; =air: intermediate form), no DXIL and no Metal Shader Converter"
                    );
                } else {
                    tracing::info!(
                        converter = %t.converter_path().display(),
                        converts = t.converts(),
                        cache = ?t.cache_dir().map(|d| d.display().to_string()),
                        "shader translation: victory-shader's DXIL through the Metal Shader Converter"
                    );
                }
                Ok(t)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no shader translator: draws and dispatches are recorded, counted and skipped");
                Err(e.to_string())
            }
            }
        })
        .as_ref()
        .map_err(|e| Unavailable::NoTranslator(e.clone()))
}

/// Whether the converter is there (asked once, when the backend starts).
pub(crate) fn available() -> bool {
    translator().is_ok()
}

type Slot = Arc<OnceLock<Result<Arc<MetalShader>, Unavailable>>>;

/// Every container translated or being translated, by stage and hash.
static SHADERS: Mutex<Option<HashMap<(Stage, String), Slot>>> = Mutex::new(None);

/// Translations made, failed, and the time they took (microseconds):
/// for the totals line.
pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the translated stages need of the backend, counted by stage
/// (vertex, pixel, compute, mesh): how many there are; how many pick
/// buffers from the whole heap, read title memory by address, read root
/// views, have immediate samplers, read vertex inputs, read the draw
/// arguments. For the totals line: it says how much of the title's shaders
/// each part of the binding model carries.
pub(crate) static NEEDS: [[std::sync::atomic::AtomicU64; 7]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 7] }; 4];
pub(crate) const NEED_NAMES: [&str; 7] = [
    "translated",
    "pick from the heap",
    "memory by address",
    "root views",
    "immediate samplers",
    "vertex inputs",
    "draw arguments",
];

fn note_needs(shader: &MetalShader) {
    use std::sync::atomic::Ordering::Relaxed;
    let stage = match shader.stage {
        Stage::Vertex => 0,
        Stage::Pixel => 1,
        Stage::Compute => 2,
        _ => 3,
    };
    let host = &shader.info.host;
    let (inputs, draw_arguments) = match &shader.info.reflection.stage {
        xsm::StageInfo::Vertex(v) => (!v.inputs.is_empty(), v.needs_draw_params),
        _ => (false, false),
    };
    let own = |slot: &&u8| **slot < victory_shader::emit::SLOT_FAULTS;
    let root_views = host
        .root_cbvs
        .iter()
        .chain(&host.root_srvs)
        .chain(&host.root_uavs)
        .any(|slot| own(&slot));
    let needs = [
        true,
        shader.picks_from_heap,
        shader.memory_by_address,
        root_views,
        !host.static_samplers.is_empty(),
        inputs,
        draw_arguments,
    ];
    for (i, need) in needs.into_iter().enumerate() {
        NEEDS[stage][i].fetch_add(u64::from(need), Relaxed);
    }
}

/// The stage `container` holds, as a Metal function: translated the first
/// time (by whichever thread asks first; others wait for it).
/// `xsm::metal::Function::new`, but with `XH_MEM_SPILL=1` the metallib Metal's
/// library keeps is the host's spill file's copy (clean file pages, out of the
/// footprint) instead of a copy on the heap (`DispatchData::from_bytes`).
fn library(
    host: &Host,
    info: &xsm::MetalShader,
) -> Result<(xsm::metal::Function, Option<&'static [u8]>), String> {
    // (the direct chain's source, where no `metal` compiler made a metallib of it: compiled here)
    let Some(kept) = (!info.reflection.needs_function_constants
        && xsm::msl::is_metallib(&info.metallib))
    .then(|| xenora_host::services::memory::spill::keep(&info.metallib))
    .flatten() else {
        return Ok((xsm::metal::Function::new(&host.device, info)?, None));
    };
    let data = dispatch2::DispatchData::from_static_bytes(kept);
    let library = host
        .device
        .newLibraryWithData_error(&data)
        .map_err(|e| format!("newLibraryWithData: {}", e.localizedDescription()))?;
    let function = library
        .newFunctionWithName(&objc2_foundation::NSString::from_str(&info.entry_point))
        .ok_or_else(|| format!("the library has no function named {:?}", info.entry_point))?;
    Ok((xsm::metal::Function { library, function }, Some(kept)))
}

pub(crate) fn translate(
    host: &Host,
    stage: &'static str,
    hash: &str,
    container: &[u8],
) -> Result<Arc<MetalShader>, Unavailable> {
    let Some(stage) = Stage::from_name(stage).filter(|s| *s != Stage::Amplification) else {
        return Err(Unavailable::Stage(stage));
    };
    let slot = SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((stage, hash.to_owned()))
        .or_default()
        .clone();
    slot.get_or_init(|| {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        // (A panic in the translator ends as a refused pipeline, with its
        // message, not as the process mid-encoder: runs sl1, sl2.)
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| objc2::rc::autoreleasepool(|_| make(host, stage, hash, container, None, None, false))))
            .unwrap_or_else(|panic| {
                let what = panic.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_default();
                Err(Unavailable::Translate(format!("the translator panicked: {what}")))
            });
        COUNTS[usize::from(made.is_err())].fetch_add(1, Relaxed);
        COUNTS[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        match &made {
            Ok(shader) => {
                note_needs(shader);
                COUNTS[3].fetch_add(u64::from(shader.info.timing.cached), Relaxed);
                tracing::debug!(
                    stage = stage.name(),
                    hash,
                    cached = shader.info.timing.cached,
                    ms = started.elapsed().as_millis(),
                    arguments = shader.info.arguments.size,
                    "shader translated"
                );
            }
            Err(e) => tracing::warn!(stage = stage.name(), hash, error = %e, "shader not translated: draws with it are skipped"),
        }
        made.map(Arc::new)
    })
    .clone()
}

/// What pixel programs read of their inputs (semantic name, index), by hash:
/// for [`translate_mesh_linked`].
static PIXEL_READS: Mutex<Option<HashMap<String, Arc<Option<Vec<(String, u32)>>>>>> =
    Mutex::new(None);

fn pixel_reads(hash: &str, container: &[u8]) -> Arc<Option<Vec<(String, u32)>>> {
    if let Some(found) = PIXEL_READS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(hash)
    {
        return found.clone();
    }
    let read = Arc::new(xsm::Translator::pixel_reads(container).ok());
    PIXEL_READS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(hash.to_owned(), read.clone());
    read
}

/// `XH_GPU_MESH_LINK=0`: mesh shaders are never linked to their pixel
/// programs (those past Metal's mesh size declare fewer vertices, as before).
fn mesh_link() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_MESH_LINK").map_or(true, |v| v != "0"))
}

/// Every mesh shader is linked to its pixel program, not only those past
/// Metal's mesh size (`XH_GPU_MESH_LINK=large`: only those, as before
/// 2026-12-02). A mesh declares its
/// outputs packed by register row at the width of everything it exports
/// there; its pixel program declares the same row at the width of what it
/// reads. Where the two differ (the vehicle programs: a row of three
/// floats and an unread fourth, declared `float4` by the mesh and `float3`
/// by the pixel program) the output Metal lays behind that row arrived with
/// its first component zero: the previous clip position's x, so every
/// such vehicle's velocity pointed at the screen's centre column (runs kv1,
/// kv2: CHAT.md entry 123). Linked, the mesh declares only what is read and the
/// widths agree by construction.
fn mesh_link_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_MESH_LINK").map_or(true, |v| v.trim() != "large"))
}

/// [`translate`] for the mesh stage of a pipeline whose pixel stage is
/// `pixel` (hash, container): a mesh past Metal's 32 KiB mesh size declares
/// only the outputs that pixel program reads, and fewer vertices only if it
/// is still too large then. One Metal function per mesh program and set of
/// outputs read; a mesh that fits as it is has one for all its pipelines.
pub(crate) fn translate_mesh_linked(
    host: &Host,
    hash: &str,
    container: &[u8],
    pixel: (&str, &[u8]),
) -> Result<Arc<MetalShader>, Unavailable> {
    let plain = translate(host, "mesh", hash, container);
    if !mesh_link()
        || !(mesh_link_all()
            || LARGE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .contains(hash))
    {
        return plain;
    }
    let read = pixel_reads(pixel.0, pixel.1);
    let Some(read) = read.as_ref() else {
        return plain;
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(read, &mut h);
    let name = format!("{hash}-{:016x}", std::hash::Hasher::finish(&h));
    let slot = SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((Stage::Mesh, name.clone()))
        .or_default()
        .clone();
    slot.get_or_init(|| {
        let made = objc2::rc::autoreleasepool(|_| make(host, Stage::Mesh, hash, container, Some((&name, read)), None, false));
        match &made {
            Ok(shader) => note_needs(shader),
            Err(e) => tracing::warn!(hash, error = %e, "mesh shader not translated linked to its pixel program: draws with it are skipped"),
        }
        made.map(Arc::new)
    })
    .clone()
}

/// The vertex stage `container` as the second half of the console's
/// rectangle lists (`victory_shader::emit::with_rect_continuation`): drawn
/// after the plain stage with the same vertex numbers, it covers the other
/// triangle of each rectangle.
pub(crate) fn translate_rect_continuation(
    host: &Host,
    hash: &str,
    container: &[u8],
) -> Result<Arc<MetalShader>, Unavailable> {
    // Which of a rectangle's three vertices is its corner (the one between
    // the other two) differs by vertex program: the title's tiled lighting
    // comes as top left, bottom left, top right (the first; with 1 its
    // tiles came out as slanted parallelograms, run v6). The subsurface
    // resolve's variant of that program (1d2c970773ce2183) was listed here
    // with 1 after run v3 ("with 0 each tile got the half of the tile
    // above"); its code has the same vertex order as every other variant,
    // and with 1 each 128-pixel skin tile lost its second triangle to the
    // tile above: dark triangles of skin (the user's pictures of 2026-12-01
    // 23:00; gone with 0 in run kv1, CHAT.md entry 123). The console draws
    // a rectangle by one rule for all programs, so: 0 for all, and
    // `XH_GPU_RECT_CORNERS=<hash>:<0..2>,...` (`*:<n>` for all others).
    static CORNERS: OnceLock<(HashMap<String, u32>, u32)> = OnceLock::new();
    let (known, other) = CORNERS.get_or_init(|| {
        let mut known: HashMap<String, u32> = HashMap::new();
        let mut other = 0;
        for pair in std::env::var("XH_GPU_RECT_CORNERS")
            .unwrap_or_default()
            .split(',')
        {
            if let Some((hash, corner)) = pair.trim().split_once(':')
                && let Ok(corner) = corner.parse::<u32>()
                && corner < 3
            {
                if hash == "*" {
                    other = corner;
                } else {
                    known.insert(hash.to_owned(), corner);
                }
            }
        }
        (known, other)
    });
    let corner = known.get(hash).copied().unwrap_or(*other);
    let slot = SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((Stage::Vertex, format!("{hash}-rect{corner}")))
        .or_default()
        .clone();
    slot.get_or_init(|| {
        let made = objc2::rc::autoreleasepool(|_| make(host, Stage::Vertex, hash, container, None, Some(corner), false));
        if let Err(e) = &made {
            tracing::warn!(hash, error = %e, "vertex shader not translated as a rectangle's second half: its rectangles stay their first triangles");
        }
        made.map(Arc::new)
    })
    .clone()
}

/// The pixel stage `container` for a pipeline that blends with SRC1
/// factors: its second colour output is the blend's second source (the
/// converter's dual-source form). The plain form has no such output and
/// Metal refused those pipelines (35 of the world's: lighting of some
/// material classes, transmittance blends).
pub(crate) fn translate_pixel_dual(
    host: &Host,
    hash: &str,
    container: &[u8],
) -> Result<Arc<MetalShader>, Unavailable> {
    let slot = SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((Stage::Pixel, format!("{hash}-dual")))
        .or_default()
        .clone();
    slot.get_or_init(|| {
        let made = objc2::rc::autoreleasepool(|_| make(host, Stage::Pixel, hash, container, None, None, true));
        match &made {
            Ok(shader) => note_needs(shader),
            Err(e) => tracing::warn!(hash, error = %e, "pixel shader not translated for dual-source blending: draws with it are skipped"),
        }
        made.map(Arc::new)
    })
    .clone()
}

/// Mesh programs Metal measured past its mesh size as they are (unlinked).
static LARGE: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

/// Metal's measure of a mesh function's outputs and its limit, when the
/// measure is past the limit (Metal then refuses every pipeline with the
/// function): asked of Metal itself, with a pipeline of the function and a
/// fragment function of ours (Metal lays the vertex out with its own
/// padding; no formula here matched it).
fn mesh_too_large(
    host: &Host,
    function: &ProtocolObject<dyn MTLFunction>,
    info: &xsm::reflection::MeshInfo,
) -> Option<(u64, u64)> {
    use objc2_metal::{MTLMeshRenderPipelineDescriptor, MTLPipelineOption, MTLPixelFormat};
    struct Probe(Option<Retained<ProtocolObject<dyn MTLFunction>>>);
    // SAFETY: a Metal function is used from any thread.
    unsafe impl Send for Probe {}
    // SAFETY: as above.
    unsafe impl Sync for Probe {}
    static FRAGMENT: OnceLock<Probe> = OnceLock::new();
    let fragment = FRAGMENT
        .get_or_init(|| {
            let source = "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 xh_mesh_probe() { return float4(0.0); }\n";
            let library = host.device.newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(source), None).ok();
            Probe(library.and_then(|l| l.newFunctionWithName(&objc2_foundation::NSString::from_str("xh_mesh_probe"))))
        })
        .0
        .as_ref()?;
    let d = MTLMeshRenderPipelineDescriptor::new();
    // SAFETY: functions of the stages they are set for.
    unsafe {
        d.setMeshFunction(Some(function));
        d.setFragmentFunction(Some(fragment));
    }
    d.setMaxTotalThreadsPerMeshThreadgroup(info.num_threads.iter().product::<u32>().max(1) as usize);
    d.setPayloadMemoryLength(info.max_payload_size_in_bytes as usize);
    // SAFETY: one of eight attachments.
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }
        .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
    let error = host
        .device
        .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            &d,
            MTLPipelineOption::None,
            None,
        )
        .err()?;
    mesh_size_error(&error.localizedDescription().to_string())
}

/// "Total mesh size (34816) exceeds the maximum mesh size allowed (32768)".
fn mesh_size_error(text: &str) -> Option<(u64, u64)> {
    let number = |after: &str| -> Option<u64> {
        let rest = &text[text.find(after)? + after.len()..];
        rest[..rest.find(')')?].trim().parse().ok()
    };
    Some((
        number("Total mesh size (")?,
        number("maximum mesh size allowed (")?,
    ))
}

/// Where the vertex cap found for a mesh shader is kept between runs (the
/// probe costs a pipeline): beside the shader cache. Direct backends (`air`,
/// `msl`) key their caps by `msl_fingerprint` so packing/precision changes
/// automatically re-probe without reading stale caps.
fn mesh_cap_file(hash: &str) -> Option<std::path::PathBuf> {
    let t = translator().ok()?;
    let dir = if t.options().backend.direct() {
        let print = victory_shader::emit::msl_fingerprint()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        format!("mesh-caps-{print:016x}")
    } else {
        "mesh-caps".to_owned()
    };
    Some(t.cache_dir()?.join(dir).join(hash))
}

/// Programs built clamped, those `xsm::policy` excluded (`all,-...`), and draw stages
/// built with `x * x` plain: counted per translation asked (logged with the run's totals).
pub(crate) static CLAMP_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The exact forms the host asks for this program (`xsm::policy`, `XH_SHADER_CLAMP_LOADS`,
/// `XH_SHADER_SQUARE_PLAIN`): `None` asks for nothing, the form and cache key of before.
fn load_form(hash: &str, stage: Stage, container: &[u8]) -> Option<(u8, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if let Some(policy) = xsm::policy::describe() {
            tracing::info!(%policy, "XH_SHADER_CLAMP_LOADS: compute programs built with clamped buffer loads");
        }
    });
    let (form, choice) = xsm::policy::load_form(hash, container, stage);
    match choice {
        xsm::policy::Choice::Clamped => CLAMP_COUNTS[0].fetch_add(1, Relaxed),
        xsm::policy::Choice::Excluded => CLAMP_COUNTS[1].fetch_add(1, Relaxed),
        xsm::policy::Choice::SquarePlain => CLAMP_COUNTS[2].fetch_add(1, Relaxed),
        xsm::policy::Choice::None => 0,
    };
    form
}

#[allow(clippy::too_many_arguments)]
fn translated(
    hash: &str,
    container: &[u8],
    stage: Stage,
    cap: u32,
    link: Option<&[(String, u32)]>,
    rect: Option<u32>,
    dual: bool,
    direct: bool,
) -> Result<xsm::MetalShader, Unavailable> {
    // (A draw stage that writes through a view keeps the bounds checks:
    // its stores past a view's end went into title memory, the title's
    // allocator then faulted, runs q3 to q6.)
    let checked = stage == Stage::Compute
        || used_resources(container)
            .iter()
            .any(|u| u.kind == victory_shader::native::ResourceType::Uav);
    let translator = translator_for(checked, dual, direct)?;
    let form = load_form(hash, stage, container);
    victory_shader::emit::with_load_form(form, || {
        translator.translate_variant(container, stage, None, cap, link, rect)
    })
    .map_err(|e| match &e {
        xsm::Error::Load(_) => Unavailable::NoTranslator(e.to_string()),
        xsm::Error::Translate(_) | xsm::Error::StageMismatch { .. } => {
            Unavailable::Translate(e.category())
        }
        _ => Unavailable::Convert(e.category()),
    })
}

fn metallib_override(stage: Stage, hash: &str) -> Option<Vec<u8>> {
    if stage != Stage::Compute {
        return None;
    }
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let dir = DIR
        .get_or_init(|| {
            std::env::var_os("XH_GPU_METALLIB_DIR")
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        })
        .as_ref()?;
    let path = dir.join(format!("{hash}.compute.metallib"));
    std::fs::read(path).ok()
}

/// `linked`: the name the linked form's vertex cap is kept under, and the
/// outputs its pixel program reads ([`translate_mesh_linked`]).
fn make(
    host: &Host,
    stage: Stage,
    hash: &str,
    container: &[u8],
    linked: Option<(&str, &[(String, u32)])>,
    rect: Option<u32>,
    dual: bool,
) -> Result<MetalShader, Unavailable> {
    let (cap_name, link) = match linked {
        Some((name, read)) => (name, Some(read)),
        None => (hash, None),
    };
    // A mesh shader's vertex cap (0: none), `XH_GPU_MESH_FIT=0`: never one.
    static FIT: OnceLock<bool> = OnceLock::new();
    let fit = stage == Stage::Mesh
        && *FIT.get_or_init(|| std::env::var("XH_GPU_MESH_FIT").map_or(true, |v| v != "0"));
    let known: Option<u32> = if fit {
        mesh_cap_file(cap_name)
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|v| v.trim().parse().ok())
    } else {
        None
    };
    let mut cap = known.unwrap_or(0);
    // Direct bind (`XH_GPU_DIRECT_BIND=compute`): compute programs. A hand-written kernel
    // says by its entry point's name which binding it was written for; one written for
    // the mirror is bound the old way, with the old translation's argument layout.
    // (`XH_GPU_DIRECT_NOT=<hashes>`: these programs keep the old binding and the old
    // translation inside a direct-bind session, without a hand-written kernel.)
    let classic = super::direct::kept_classic(hash);
    let over = if classic {
        None
    } else {
        metallib_override(stage, hash)
    };
    // (`XH_GPU_DIRECT_BIND=all`, stage 2: the stages of draws too.)
    let direct = if classic {
        false
    } else if stage == Stage::Compute {
        super::direct::compute()
            && over.as_ref().is_none_or(|bytes| {
                bytes
                    .windows(victory_shader::emit::MSL_ENTRY_DIRECT.len())
                    .any(|w| w == victory_shader::emit::MSL_ENTRY_DIRECT.as_bytes())
            })
    } else {
        super::direct::draws()
    };
    let mut info = translated(hash, container, stage, cap, link, rect, dual, direct)?;
    if let Some(bytes) = over {
        tracing::info!(
            hash,
            bytes = bytes.len(),
            direct,
            "XH_GPU_METALLIB_DIR: loaded override compute metallib"
        );
        info.metallib = bytes;
        info.entry_point = if direct {
            victory_shader::emit::MSL_ENTRY_DIRECT
        } else {
            victory_shader::emit::MSL_ENTRY
        }
        .to_owned();
    }
    let (mut function, mut spilled_metallib) =
        library(host, &info).map_err(Unavailable::Library)?;
    if fit && known.is_none() {
        // Metal refuses a mesh whose outputs at the declared maxima pass
        // its 32 KiB (757 of the world's pipelines, the ground and the
        // buildings among them): fewer vertices are declared until it
        // takes it. The whole excess is taken off the vertices (the
        // primitives' share is small), so a second round is rare.
        for _ in 0..6 {
            let xsm::StageInfo::Mesh(mesh) = &info.reflection.stage else {
                break;
            };
            let Some((total, limit)) = mesh_too_large(host, &function.function, mesh) else {
                break;
            };
            let vertices = u64::from(mesh.max_vertex_output_count);
            let next = (vertices * limit / total.max(1)).min(vertices.saturating_sub(1)) as u32;
            if next == 0 {
                break;
            }
            tracing::info!(
                hash,
                linked = link.is_some(),
                total,
                limit,
                vertices,
                cap = next,
                "a mesh shader past Metal's mesh size: fewer vertices declared"
            );
            cap = next;
            info = translated(hash, container, stage, cap, link, rect, dual, direct)?;
            let next_lib = library(host, &info).map_err(Unavailable::Library)?;
            function = next_lib.0;
            spilled_metallib = next_lib.1;
        }
        if let Some(file) = mesh_cap_file(cap_name) {
            let _ = file.parent().map(std::fs::create_dir_all);
            let _ = std::fs::write(file, cap.to_string());
        }
    }
    // (Past the mesh size as it is: its pipelines with a pixel stage get
    // the linked form.)
    if link.is_none() && cap != 0 {
        LARGE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(hash.to_owned());
    }
    if link.is_some() {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 8 || n.is_power_of_two() {
            tracing::info!(
                hash,
                n,
                cap,
                outputs_read = link.map_or(0, <[_]>::len),
                "a mesh shader linked to its pixel program's reads (cap 0: all its vertices fit)"
            );
        }
    }
    // (`XH_GPU_CONSERVATIVE_MSAA=all`: whether a pixel program shades per sample, read
    // while its metallib is still here.)
    if stage == Stage::Pixel {
        super::draw::msaa_all::note(hash, container, &info.metallib);
    }
    info.metallib = Vec::new();
    info.reflection_json = String::new();
    let used = used_resources(container);
    // The immediate samplers' table.
    let mut states = Vec::new();
    let mut entries: Vec<[u64; 3]> = Vec::new();
    for s in &info.host.static_samplers {
        let desc = sampler::Desc::of_static(s);
        let state = sampler::state(host, &desc).ok_or_else(|| {
            Unavailable::Library("no sampler state for an immediate sampler".to_owned())
        })?;
        entries.push([
            state.gpuResourceID().to_raw(),
            0,
            u64::from(desc.bias.to_bits()),
        ]);
        states.push(state);
    }
    let samplers = match NonNull::new(entries.as_mut_ptr()) {
        Some(bytes) if !entries.is_empty() => {
            // SAFETY: `entries` holds the bytes copied.
            let buffer = unsafe {
                host.device.newBufferWithBytes_length_options(
                    bytes.cast(),
                    entries.len() * 24,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            Some(Shared(buffer.ok_or_else(|| {
                Unavailable::Library("no buffer for the immediate samplers".to_owned())
            })?))
        }
        _ => None,
    };
    use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES};
    let own = |slot: u8| info.host.root_srvs.contains(&slot) || info.host.root_uavs.contains(&slot);
    let (bvh_builder, atomic_sites) = cached_meta(hash, stage, container);
    let ambient = (stage == Stage::Compute)
        .then(|| super::ambient::role(container))
        .flatten();
    if super::heaps::tables_own_asked() {
        use std::sync::atomic::Ordering::Relaxed;
        // (On the thread that makes the pipeline: a pipeline worker.)
        let closed = tables_closed_kept(hash, container);
        if !closed && super::heaps::own::OPEN.fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                hash,
                "XH_GPU_HEAP_TABLES_OWN: this program reads a root table at a computed offset or outside its listed resources (or could not be analysed): the transient part of the heap is looked at by every sync again, from now on"
            );
        }
    }
    let upscaler = stage == Stage::Compute
        && [&b"fsr4_model"[..], b"ffx_fsr"]
            .iter()
            .any(|name| container.windows(name.len()).any(|w| w == *name));
    let wire_skip =
        stage == Stage::Compute && (upscaler || super::wire::skip_compute_container(container));
    let concurrent_family = if stage == Stage::Compute {
        if container
            .windows(b"CS_RaytracingResolve".len())
            .any(|w| w == b"CS_RaytracingResolve")
        {
            1
        } else if container
            .windows(b"CS_Gather_Classified".len())
            .any(|w| w == b"CS_Gather_Classified")
        {
            2
        } else if container
            .windows(b"CS_GatherRaymarchedLocalLights".len())
            .any(|w| w == b"CS_GatherRaymarchedLocalLights")
        {
            3
        } else if [
            &b"CS_BatchCullMeshlets"[..],
            &b"CS_BatchCullPreSkinnedMeshlets"[..],
            &b"CS_BatchCullBatchCSMeshlets"[..],
        ]
        .iter()
        .any(|name| container.windows(name.len()).any(|w| w == *name))
        {
            4
        } else {
            0
        }
    } else {
        0
    };
    let table_groups = group_table_used(&used);
    let picks_from_heap = own(SLOT_STRIDES);
    let memory_by_address = own(SLOT_MEMORY) || own(SLOT_FAULTS);
    let mut write_scope = 0u8;
    if picks_from_heap {
        write_scope |= super::exec::SCOPE_ALL;
    }
    if memory_by_address || bvh_builder || !info.host.root_uavs.is_empty() {
        write_scope |= super::exec::SCOPE_BUFFERS;
    }
    if !atomic_sites.is_empty() {
        write_scope |= super::exec::SCOPE_TEXTURES;
    }
    for u in &used {
        if u.kind == victory_shader::native::ResourceType::Uav {
            if u.dwords >= 8 {
                write_scope |= super::exec::SCOPE_TEXTURES;
            } else {
                write_scope |= super::exec::SCOPE_BUFFERS;
            }
        }
    }
    if stage == Stage::Compute && write_scope == 0 {
        write_scope = super::exec::SCOPE_ALL;
    }
    // (A program that reads only textures by index does not pick from the
    // heap in that sense, buffers through the strides table: its picks are
    // still what `textures::by_use` goes by.)
    let (cpu_picks, known_picks) = match cpu_picks(hash, container) {
        picks if picks_from_heap => picks,
        (exact, known) => (None, exact.unwrap_or(known)),
    };
    Ok(MetalShader {
        stage,
        hash: hash.to_owned(),
        compiled: Mutex::new(Some(CompiledFn {
            function: function.function,
            _library: function.library,
        })),
        spilled_metallib,
        last_fn_frame: std::sync::atomic::AtomicU32::new(
            super::stats::C
                .frames
                .load(std::sync::atomic::Ordering::Relaxed) as u32,
        ),
        atomic_sites,
        picks_from_heap,
        cpu_picks,
        known_picks,
        memory_by_address,
        bvh_builder,
        ambient,
        upscaler,
        wire_skip,
        concurrent_family,
        write_scope,
        info,
        used,
        table_groups,
        samplers,
        _sampler_states: states,
    })
}

/// Cached `(bvh_builder, atomic_sites)` per shader hash beside the shader cache
/// (`shader-meta-v1/<hash>`), avoiding ~18,000 full GFX10 decodes on warm startup.
fn cached_meta(
    hash: &str,
    stage: Stage,
    container: &[u8],
) -> (bool, Vec<super::atomic_textures::Site>) {
    use super::atomic_textures::Site;
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let dir = translator().ok()?.cache_dir()?.join("shader-meta-v1");
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    });
    let file = dir.as_ref().map(|d| d.join(hash));
    if let Some(bytes) = file.as_ref().and_then(|f| std::fs::read(f).ok())
        && bytes.len() >= 2
    {
        let bvh = bytes[0] != 0;
        let n = usize::from(bytes[1]);
        if bytes.len() == 2 + n * 6 {
            let mut sites = Vec::with_capacity(n);
            for i in 0..n {
                let off = 2 + i * 6;
                let has_off = bytes[off] != 0;
                let dword = u32::from_le_bytes([
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                ]);
                let sz = u64::from(bytes[off + 5]);
                sites.push(Site {
                    offset_dwords: has_off.then_some(dword),
                    bytes: sz,
                });
            }
            return (stage == Stage::Compute && bvh, sites);
        }
    }
    let bvh = stage == Stage::Compute && is_bvh_builder_or_stores(container);
    let sites = super::atomic_textures::sites(container);
    if let Some(file) = file
        && sites.len() <= 255
    {
        let mut out = Vec::with_capacity(2 + sites.len() * 6);
        out.push(u8::from(bvh));
        out.push(sites.len() as u8);
        for s in &sites {
            out.push(u8::from(s.offset_dwords.is_some()));
            out.extend_from_slice(&s.offset_dwords.unwrap_or(0).to_le_bytes());
            out.push(s.bytes.min(255) as u8);
        }
        let _ = std::fs::write(file, &out);
    }
    (bvh, sites)
}

/// Whether `container` is an `XboxBvhBuilder` stage (`spill::is_spilled`) or
/// executes flat/global stores or atomics by raw address.
pub(crate) fn is_bvh_builder_or_stores(container: &[u8]) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return false;
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return false;
    };
    programs.iter().any(|p| {
        if victory_shader::spill::is_spilled(p) {
            return true;
        }
        let Ok(code) = decode(&p.code) else {
            return true;
        };
        code.iter().any(|i| {
            matches!(i.encoding, Encoding::Flat | Encoding::Global)
                && i.name().is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                })
        })
    })
}

/// Whether `container` is a `CS_RaytracingResolve*` hit-shading program that
/// has no work to do while the BVH directory is empty.
pub(crate) fn skip_rt_resolve(stage: &str, container: &[u8]) -> bool {
    stage == "compute"
        && !super::ambient::rt_resolve_enabled()
        && container
            .windows(b"CS_RaytracingResolve".len())
            .any(|w| w == b"CS_RaytracingResolve")
}

/// The descriptors the container's program reads, as its metadata lists
/// them.
/// The heap picks of a container when the CPU knows every pick's index at
/// the call (a literal, a root constant, a field of a constant buffer
/// through a table), and there is at least one.
/// `XH_GPU_HEAP_TABLES_OWN`: whether the binds cover everything this
/// program reads through a root table: no access to a table at a computed
/// offset, and every access at a fixed offset inside a record the
/// container lists among its used resources (`bind_fresh` makes one entry
/// per listed resource). The same test as the census (`xsm-tables`, which
/// found every captured container closed), made on each program this run
/// creates so that one never captured cannot go unseen. A program the
/// analysis cannot read is taken as not closed.
///
/// (Here and not in victory-shader: the shader cache key hashes that
/// crate's source.)
pub(crate) fn tables_closed(container: &[u8]) -> bool {
    use victory_shader::{HwStage, ResourceType, RootType, resource};
    let closed = || -> Option<bool> {
        let c = victory_shader::Container::parse(container).ok()?;
        let part = c
            .part(victory_shader::FourCC::DXIL)
            .or(c.part(victory_shader::FourCC::ACCC))?;
        let native = victory_shader::native_programs(part.data)
            .ok()?
            .into_iter()
            .find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
                )
            })?;
        let p = victory_shader::spill::build(&native).ok()?;
        let st = (container.len() <= 32_768).then(|| victory_shader::structure::structure(&p));
        let res = resource::track(
            &p,
            &native.layout,
            native.stage,
            st.as_ref().and_then(|r| r.as_ref().ok()),
        )
        .ok()?;
        let samplers: Vec<resource::Site> =
            res.descriptors
                .iter()
                .filter(|d| d.role == resource::Role::Sampler)
                .flat_map(|d| d.source.leaves())
                .filter_map(|leaf| match leaf {
                    resource::Source::Loaded { load, .. }
                    | resource::Source::Fetched { load, .. } => Some(*load),
                    _ => None,
                })
                .collect();
        Some(res.scalar.iter().all(|(site, a)| {
            let Some(param) = native
                .layout
                .get(a.param)
                .filter(|p| p.root == RootType::Table)
            else {
                return true;
            };
            if a.dynamic.is_some() {
                return false;
            }
            let sampler = samplers.contains(site);
            let record = if sampler { 16 } else { 32 };
            native.used.iter().any(|u| {
                u.root == RootType::Table
                    && u.slot == param.slot
                    && (u.kind == ResourceType::Sampler) == sampler
                    && u.table_offset_dwords * 4 / record == a.offset / record
            })
        }))
    };
    closed().unwrap_or(false)
}

/// [`tables_closed`] of the container named `hash`, analysed once: the
/// verdict is kept for the run and in a file beside the shader cache
/// (`tables-closed-<translator>/<hash>`: one byte, as `mesh-caps` keeps its
/// numbers; the cache's own key and entries are not touched). Run wp1
/// analysed 15,423 programs at 14 ms each, 220 s of the pipeline workers'
/// time ("xh-shaders-N", `pipeline.rs` `workers`) while the title loaded;
/// with the files a later run reads a byte per program. The folder's name
/// carries the translator's fingerprint: the verdict is that analysis's.
fn tables_closed_kept(hash: &str, container: &[u8]) -> bool {
    use super::heaps::own;
    use std::sync::atomic::Ordering::Relaxed;
    static KNOWN: std::sync::Mutex<Option<std::collections::HashMap<String, bool>>> =
        std::sync::Mutex::new(None);
    if let Some(&closed) = KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .get(hash)
    {
        own::KNOWN_HITS.fetch_add(1, Relaxed);
        return closed;
    }
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let print = victory_shader::emit::translation_fingerprint()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        let dir = translator()
            .ok()?
            .cache_dir()?
            .join(format!("tables-closed-{print:016x}"));
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    });
    // The census's list (`xsm-tables --closed-list`, every captured
    // program it found closed): `tables-closed.list` beside the shader
    // cache, taken only when its first line names this translator's source.
    static LIST: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let read = || -> Option<std::collections::HashSet<String>> {
            let text = std::fs::read_to_string(translator().ok()?.cache_dir()?.join("tables-closed.list")).ok()?;
            closed_list(&text, &victory_shader::emit::translation_fingerprint())
        };
        let list = read().unwrap_or_default();
        tracing::info!(programs = list.len(), "XH_GPU_HEAP_TABLES_OWN: the census's list of programs whose table reads the binds cover (0: no list for this translator; each program is analysed once and its verdict kept in a file)");
        list
    });
    if list.contains(hash) {
        own::LIST_HITS.fetch_add(1, Relaxed);
        KNOWN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(hash.to_owned(), true);
        return true;
    }
    let file = dir.as_ref().map(|d| d.join(hash));
    let closed = match file.as_ref().and_then(|f| std::fs::read(f).ok()).as_deref() {
        Some(b"1") => {
            own::FILE_HITS.fetch_add(1, Relaxed);
            true
        }
        Some(b"0") => {
            own::FILE_HITS.fetch_add(1, Relaxed);
            false
        }
        _ => {
            let started = std::time::Instant::now();
            let closed = tables_closed(container);
            own::LOOKED.fetch_add(1, Relaxed);
            own::LOOKED_MICROS.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            if let Some(file) = &file {
                let _ = std::fs::write(file, if closed { b"1" } else { b"0" });
            }
            closed
        }
    };
    KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(hash.to_owned(), closed);
    closed
}

/// The hashes of a census list (`# victory-shader <source hash>` first,
/// then a hash a line), if it was made by the translator whose fingerprint
/// is `fingerprint` (which begins with that source hash: the analysis the
/// verdicts are of).
fn closed_list(text: &str, fingerprint: &[u8]) -> Option<std::collections::HashSet<String>> {
    let mut lines = text.lines();
    let source = lines.next()?.strip_prefix("# victory-shader ")?.trim();
    (source.len() == 32 && fingerprint.starts_with(source.as_bytes())).then(|| {
        lines
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

/// `XH_GPU_HEAP_PICKS_COMPUTED=0`: a pick whose index the CPU works out
/// through a buffer of the title's (`PickIndex::Computed`: a material's row
/// of heap indices) does not count for [`MetalShader::cpu_picks`] (the
/// program makes the whole heap current, as before those were followed);
/// its slots are still said to be read.
fn computed_picks_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_PICKS_COMPUTED").map_or(true, |v| v.trim() != "0")
    })
}

/// A program's picks from the resource heap: all of them when the CPU knows
/// every index at the call (`MetalShader::cpu_picks`), and else those it
/// knows (`MetalShader::known_picks`). Each distinct pick once. The
/// analysis (`victory_shader::resource::heap_picks`, which structures the
/// whole program) is kept as text beside the shader cache, by the
/// translator's fingerprint.
fn cpu_picks(
    hash: &str,
    container: &[u8],
) -> (
    Option<Vec<victory_shader::resource::HeapPick>>,
    Vec<victory_shader::resource::HeapPick>,
) {
    use victory_shader::resource::PickIndex;
    // Huge ray-tracing/material shaders (>32 KiB, e.g. CS_RaytracingResolve*)
    // always index the resource heap with GPU-computed material/hit indices
    // (`PickIndex::Gpu`), while running full BDD `structure()` on them
    // pegs all pipeline worker threads for minutes. Skip them directly.
    if container.len() > 32_768
        || container
            .windows(b"CS_RaytracingResolve".len())
            .any(|w| w == b"CS_RaytracingResolve")
    {
        return (None, Vec::new());
    }
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let file = DIR
        .get_or_init(|| {
            let print = victory_shader::emit::translation_fingerprint()
                .iter()
                .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
                });
            let dir = translator()
                .ok()?
                .cache_dir()?
                .join(format!("cpu-picks-{print:016x}"));
            std::fs::create_dir_all(&dir).ok()?;
            Some(dir)
        })
        .as_ref()
        .map(|d| d.join(hash));
    let kept = file
        .as_ref()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|text| picks_text::read(&text));
    let picks = match kept {
        Some(picks) => picks,
        None => {
            let mut picks =
                victory_shader::resource::heap_picks_of_container(container).unwrap_or_default();
            // (Each distinct pick once: a material reads one index for many
            // samples, 47 picks of 12 slots in `PS_DeferredTextured` 659fd970.)
            let mut distinct: Vec<victory_shader::resource::HeapPick> = Vec::new();
            for pick in picks.drain(..) {
                if !distinct.iter().any(|d| {
                    d.offset == pick.offset && d.shift == pick.shift && d.index == pick.index
                }) {
                    distinct.push(pick);
                }
            }
            if let Some(file) = &file {
                let _ = std::fs::write(file, picks_text::write(&distinct));
            }
            distinct
        }
    };
    let unknown = |p: &victory_shader::resource::HeapPick| {
        p.index == PickIndex::Gpu
            || (!computed_picks_exact() && matches!(p.index, PickIndex::Computed(_)))
    };
    if !picks.is_empty() && !picks.iter().any(unknown) {
        return (Some(picks), Vec::new());
    }
    (
        None,
        picks
            .into_iter()
            .filter(|p| p.index != PickIndex::Gpu)
            .collect(),
    )
}

/// [`cpu_picks`] kept as text: a pick a line, `offset shift dwords index`,
/// the index in prefix form.
mod picks_text {
    use victory_shader::resource::{CpuDword as D, HeapPick, PickIndex};

    fn dword(d: &D, out: &mut String) {
        use std::fmt::Write as _;
        let _ = match d {
            D::Const(c) => write!(out, " k {c}"),
            D::RootConstant { slot, dword } => write!(out, " r {slot} {dword}"),
            D::TableBuffer { table, entry, at } => {
                let _ = write!(out, " b {table} {entry}");
                dword(at, out);
                Ok(())
            }
            D::Add(a, b) | D::Or(a, b) | D::And(a, b) | D::Mul(a, b) => {
                out.push_str(match d {
                    D::Add(..) => " +",
                    D::Or(..) => " |",
                    D::And(..) => " &",
                    _ => " *",
                });
                dword(a, out);
                dword(b, out);
                Ok(())
            }
            D::Shl(a, n) | D::Shr(a, n) => {
                let _ = write!(
                    out,
                    " {} {n}",
                    if matches!(d, D::Shl(..)) { "<" } else { ">" }
                );
                dword(a, out);
                Ok(())
            }
        };
    }

    pub(super) fn write(picks: &[HeapPick]) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("picks 1\n");
        for p in picks {
            let _ = write!(out, "{} {} {}", p.offset, p.shift, p.dwords);
            match &p.index {
                PickIndex::Fixed => out.push_str(" F"),
                PickIndex::RootConstant { slot, dword } => {
                    let _ = write!(out, " R {slot} {dword}");
                }
                PickIndex::TableConstantBuffer {
                    table,
                    entry,
                    field,
                } => {
                    let _ = write!(out, " T {table} {entry} {field}");
                }
                PickIndex::Computed(d) => {
                    out.push_str(" C");
                    dword(d, &mut out);
                }
                PickIndex::Gpu => out.push_str(" G"),
            }
            out.push('\n');
        }
        out
    }

    fn number<'a, T: std::str::FromStr>(words: &mut impl Iterator<Item = &'a str>) -> Option<T> {
        words.next()?.parse().ok()
    }

    fn parse<'a>(words: &mut impl Iterator<Item = &'a str>, depth: u32) -> Option<D> {
        if depth > 32 {
            return None;
        }
        Some(match words.next()? {
            "k" => D::Const(number(words)?),
            "r" => D::RootConstant {
                slot: number(words)?,
                dword: number(words)?,
            },
            "b" => D::TableBuffer {
                table: number(words)?,
                entry: number(words)?,
                at: Box::new(parse(words, depth + 1)?),
            },
            op @ ("+" | "|" | "&" | "*") => {
                let (a, b) = (
                    Box::new(parse(words, depth + 1)?),
                    Box::new(parse(words, depth + 1)?),
                );
                match op {
                    "+" => D::Add(a, b),
                    "|" => D::Or(a, b),
                    "&" => D::And(a, b),
                    _ => D::Mul(a, b),
                }
            }
            op @ ("<" | ">") => {
                let n = number(words)?;
                let a = Box::new(parse(words, depth + 1)?);
                if op == "<" {
                    D::Shl(a, n)
                } else {
                    D::Shr(a, n)
                }
            }
            _ => return None,
        })
    }

    /// `None`: not this form (the analysis is run again).
    pub(super) fn read(text: &str) -> Option<Vec<HeapPick>> {
        let mut lines = text.lines();
        if lines.next()? != "picks 1" {
            return None;
        }
        let mut out = Vec::new();
        for line in lines {
            let mut words = line.split_ascii_whitespace();
            let (offset, shift, dwords) = (
                number(&mut words)?,
                number(&mut words)?,
                number(&mut words)?,
            );
            let index = match words.next()? {
                "F" => PickIndex::Fixed,
                "R" => PickIndex::RootConstant {
                    slot: number(&mut words)?,
                    dword: number(&mut words)?,
                },
                "T" => PickIndex::TableConstantBuffer {
                    table: number(&mut words)?,
                    entry: number(&mut words)?,
                    field: number(&mut words)?,
                },
                "C" => PickIndex::Computed(Box::new(parse(&mut words, 0)?)),
                "G" => PickIndex::Gpu,
                _ => return None,
            };
            if words.next().is_some() {
                return None;
            }
            out.push(HeapPick {
                site: (0, 0),
                offset,
                shift,
                dwords,
                index,
            });
        }
        Some(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn picks_kept_as_text_read_back_the_same() {
            let row = D::Add(
                Box::new(D::RootConstant { slot: 4, dword: 1 }),
                Box::new(D::Const(28)),
            );
            let nested = D::TableBuffer {
                table: 0,
                entry: 640,
                at: Box::new(D::And(
                    Box::new(D::Shr(
                        Box::new(D::Mul(
                            Box::new(D::TableBuffer {
                                table: 1,
                                entry: 224,
                                at: Box::new(D::Const(28)),
                            }),
                            Box::new(D::Const(12)),
                        )),
                        3,
                    )),
                    Box::new(D::Or(
                        Box::new(D::Shl(Box::new(D::Const(1)), 4)),
                        Box::new(D::Const(u32::MAX)),
                    )),
                )),
            };
            let picks = vec![
                HeapPick {
                    site: (0, 0),
                    offset: 0,
                    shift: 5,
                    dwords: 8,
                    index: PickIndex::Computed(Box::new(D::TableBuffer {
                        table: 0,
                        entry: 2752,
                        at: Box::new(row),
                    })),
                },
                HeapPick {
                    site: (0, 0),
                    offset: 64,
                    shift: 0,
                    dwords: 4,
                    index: PickIndex::Fixed,
                },
                HeapPick {
                    site: (0, 0),
                    offset: 0,
                    shift: 5,
                    dwords: 8,
                    index: PickIndex::RootConstant { slot: 3, dword: 2 },
                },
                HeapPick {
                    site: (0, 0),
                    offset: 0,
                    shift: 5,
                    dwords: 8,
                    index: PickIndex::TableConstantBuffer {
                        table: 1,
                        entry: 224,
                        field: 44,
                    },
                },
                HeapPick {
                    site: (0, 0),
                    offset: 0,
                    shift: 5,
                    dwords: 8,
                    index: PickIndex::Computed(Box::new(nested)),
                },
                HeapPick {
                    site: (0, 0),
                    offset: 0,
                    shift: 0,
                    dwords: 8,
                    index: PickIndex::Gpu,
                },
            ];
            assert_eq!(read(&write(&picks)).as_deref(), Some(&picks[..]));
            assert_eq!(read("picks 0\n"), None);
            assert_eq!(read("picks 1\n0 5 8 C b 0\n"), None);
            assert_eq!(read("picks 1\n").as_deref(), Some(&[][..]));
        }
    }
}

pub(crate) fn used_resources(container: &[u8]) -> Vec<UsedResource> {
    use victory_shader::{Container, FourCC, HwStage};
    let Ok(c) = Container::parse(container) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Vec::new();
    };
    victory_shader::native_programs(part.data)
        .ok()
        .and_then(|programs| {
            programs.into_iter().find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
                )
            })
        })
        .map(|p| p.used)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {

    /// The census's list is taken only from the translator it was made by.
    #[test]
    fn a_census_list_counts_only_for_its_own_translator() {
        let print = victory_shader::emit::translation_fingerprint();
        let source = std::str::from_utf8(&print[..32]).unwrap();
        let text = format!("# victory-shader {source}\n512416d975ace48b\n\n000113cc1e1aa543\n");
        let list = super::closed_list(&text, &print).expect("this translator's list");
        assert!(list.len() == 2 && list.contains("512416d975ace48b"));
        assert!(
            super::closed_list(&text.replacen(source, &"0".repeat(32), 1), &print).is_none(),
            "another translator's"
        );
        assert!(
            super::closed_list("512416d975ace48b\n", &print).is_none(),
            "no header"
        );
    }

    /// `tables_closed`: what cannot be analysed is not closed; a captured
    /// program of the title is (the census's finding, on one container:
    /// ped skinning, 26 table entries and picks by index), when the capture
    /// is on this machine.
    #[test]
    fn a_program_is_closed_when_the_binds_cover_its_table_reads() {
        assert!(!super::tables_closed(b"not a container"));
        let path =
            "/path/to/GTA/analysis/shaders/captured-world/shaders/512416d975ace48b.compute.dxbc";
        match std::fs::read(path) {
            Ok(container) => assert!(super::tables_closed(&container)),
            Err(_) => eprintln!("no capture on this machine: only the refusal was tested"),
        }
    }
    use super::*;

    #[test]
    fn reasons_are_what_is_counted() {
        assert_eq!(
            Unavailable::Stage("hull").reason(),
            "a hull stage, which nothing translates"
        );
        assert_eq!(
            Unavailable::Convert("convert: compile 6 (UnsupportedWaveSize)".into()).reason(),
            "convert: compile 6 (UnsupportedWaveSize)"
        );
        // Metal's own text is not part of the reason: it differs by shader.
        assert_eq!(
            Unavailable::Pipeline("a".into()).reason(),
            Unavailable::Pipeline("b".into()).reason()
        );
        assert!(
            Unavailable::Pipeline("vertex function is missing".into())
                .to_string()
                .ends_with("vertex function is missing")
        );
    }

    /// What is not a shader container is refused by the translator (when
    /// there is one), not by a panic; and a stage nothing translates is
    /// said to be one before anything is looked at.
    #[test]
    fn what_does_not_translate_says_why() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert_eq!(
            translate(host, "hull", "00", b"").err(),
            Some(Unavailable::Stage("hull"))
        );
        assert_eq!(
            translate(host, "amplification", "00", b"").err(),
            Some(Unavailable::Stage("amplification"))
        );
        match translate(host, "vertex", "not-a-container", b"junk").err() {
            Some(Unavailable::Translate(what)) => assert!(what.starts_with("translate:"), "{what}"),
            Some(Unavailable::NoTranslator(_)) => {}
            other => panic!("{other:?}"),
        }
    }

    /// Packed same-row outputs + 16-bit `half`/`short`/`ushort` stage attributes
    /// in AIR lift formerly-capped ped (`v114`) and worst-case (`v94`) mesh
    /// shaders to full `v128` under Metal's 32 KiB mesh limit, and link cleanly
    /// with their paired pixel shader into a real Metal mesh render pipeline.
    #[test]
    fn air_packed_mesh_shaders_fit_full_128_vertices_and_link_with_pixel() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let dir = "/path/to/GTA/analysis/shaders/captured-world/shaders";
        let mut opts = xsm::Options::default();
        opts.backend = xsm::Backend::Air;
        opts.convert.compatibility_flags = 16;
        let Ok(t) = xsm::Translator::with_cache(opts, None) else {
            return;
        };
        let mut mesh_fns = Vec::new();
        for hash in ["093c64546c55554e", "ef5409053e14aa82", "2475023fb5517763"] {
            let path = format!("{dir}/{hash}.mesh.dxbc");
            let Ok(container) = std::fs::read(&path) else {
                return;
            };
            let compiled = t
                .translate_variant(&container, Stage::Mesh, None, 0, None, None)
                .unwrap_or_else(|e| panic!("{hash}: {e}"));
            let xsm::StageInfo::Mesh(mesh) = &compiled.reflection.stage else {
                panic!("{hash}: expected mesh reflection");
            };
            assert_eq!(
                mesh.max_vertex_output_count, 128,
                "{hash}: expected full v128"
            );
            let (lib, _) =
                library(host, &compiled).unwrap_or_else(|e| panic!("{hash} library: {e}"));
            let over = mesh_too_large(host, &lib.function, mesh);
            assert!(
                over.is_none(),
                "{hash} still exceeds Metal 32 KiB mesh limit: {over:?}"
            );
            mesh_fns.push((hash, lib, mesh.clone()));
        }
        // Also verify real Metal mesh+pixel pipeline linking with paired ped PS 9e54331999ed9a11.
        let ps_path = format!("{dir}/9e54331999ed9a11.pixel.dxbc");
        let Ok(ps_bytes) = std::fs::read(&ps_path) else {
            return;
        };
        let ps_compiled = t
            .translate_variant(&ps_bytes, Stage::Pixel, None, 0, None, None)
            .expect("ped pixel shader");
        let (ps_lib, _) = library(host, &ps_compiled).expect("ped pixel library");
        for (hash, ms_lib, mesh) in &mesh_fns[..2] {
            let desc = objc2_metal::MTLMeshRenderPipelineDescriptor::new();
            unsafe {
                desc.setMeshFunction(Some(&ms_lib.function));
                desc.setFragmentFunction(Some(&ps_lib.function));
                desc.setMaxTotalThreadsPerMeshThreadgroup(
                    mesh.num_threads.iter().product::<u32>().max(1) as usize,
                );
                let color = desc.colorAttachments().objectAtIndexedSubscript(0);
                color.setPixelFormat(objc2_metal::MTLPixelFormat::RGBA8Unorm);
                let res = host
                    .device
                    .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                        &desc,
                        objc2_metal::MTLPipelineOption::None,
                        None,
                    );
                assert!(
                    res.is_ok(),
                    "mesh {hash} + pixel 9e54331999ed9a11 failed to link: {:?}",
                    res.err()
                );
            }
        }
    }

    #[test]
    fn shader_release_library_and_rehydrate_from_spilled_metallib() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let dir = "/path/to/GTA/analysis/shaders/captured-world/shaders";
        let ps_path = format!("{dir}/9e54331999ed9a11.pixel.dxbc");
        let Ok(ps_bytes) = std::fs::read(&ps_path) else {
            return;
        };
        let mut opts = xsm::Options::default();
        opts.backend = xsm::Backend::Air;
        opts.convert.compatibility_flags = 16;
        let Ok(t) = xsm::Translator::with_cache(opts, None) else {
            return;
        };
        let mut compiled = t
            .translate_variant(&ps_bytes, Stage::Pixel, None, 0, None, None)
            .expect("pixel shader");
        assert!(
            xsm::msl::is_metallib(&compiled.metallib),
            "expected AIR metallib"
        );
        let leaked: &'static [u8] =
            Box::leak(std::mem::take(&mut compiled.metallib).into_boxed_slice());
        let data = dispatch2::DispatchData::from_static_bytes(leaked);
        let lib = host
            .device
            .newLibraryWithData_error(&data)
            .expect("initial library");
        let func = lib
            .newFunctionWithName(&objc2_foundation::NSString::from_str(&compiled.entry_point))
            .expect("initial fn");
        let shader = MetalShader {
            stage: Stage::Pixel,
            hash: "test-rehydrate".to_owned(),
            compiled: Mutex::new(Some(CompiledFn {
                function: func,
                _library: lib,
            })),
            spilled_metallib: Some(leaked),
            last_fn_frame: std::sync::atomic::AtomicU32::new(0),
            info: compiled,
            used: Vec::new(),
            table_groups: Vec::new(),
            samplers: None,
            _sampler_states: Vec::new(),
            atomic_sites: Vec::new(),
            picks_from_heap: false,
            cpu_picks: None,
            known_picks: Vec::new(),
            memory_by_address: false,
            bvh_builder: false,
            ambient: None,
            upscaler: false,
            wire_skip: false,
            concurrent_family: 0,
            write_scope: 0,
        };
        assert!(
            shader.release_library(),
            "first release_library should drop live library"
        );
        assert!(
            !shader.release_library(),
            "second release_library should be a no-op"
        );
        let rehydrated = shader.function(host).expect("rehydrate from spill slice");
        assert_eq!(rehydrated.name().to_string(), shader.info.entry_point);
    }
}
