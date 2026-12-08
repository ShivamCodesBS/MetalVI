//! A title pipeline as the backend keeps it: everything its description
//! says in a portable form (the Windows half keeps host D3D12 structures),
//! and the host pipeline once its shaders are translated, which in this
//! pass they never are ([`super::shader::translate`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLRenderPipelineState};

use super::Host;
use super::rootsig::Layout;
use super::shader::{self, MetalShader, Stage, Unavailable};

/// What a pipeline runs, by its shader stages: the kinds draws are counted
/// under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
    /// Vertex and pixel (or vertex alone: depth only).
    Vertex,
    /// With hull and domain, or geometry, stages.
    Tessellated,
    /// Mesh and pixel.
    Mesh,
    /// Amplification, mesh and pixel.
    AmplifiedMesh,
    Compute,
    /// No shader the description names is known (or no pipeline bound).
    None,
}

impl Kind {
    pub(crate) const ALL: [Kind; 6] = [
        Kind::Vertex,
        Kind::Tessellated,
        Kind::Mesh,
        Kind::AmplifiedMesh,
        Kind::Compute,
        Kind::None,
    ];

    pub(crate) fn of(stages: &[&str]) -> Kind {
        let has = |s: &str| stages.contains(&s);
        if has("compute") {
            Kind::Compute
        } else if has("mesh") {
            if has("amplification") {
                Kind::AmplifiedMesh
            } else {
                Kind::Mesh
            }
        } else if has("hull") || has("domain") || has("geometry") {
            Kind::Tessellated
        } else if has("vertex") || has("pixel") {
            Kind::Vertex
        } else {
            Kind::None
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Vertex => "vertex+pixel",
            Kind::Tessellated => "tessellated/geometry",
            Kind::Mesh => "mesh+pixel",
            Kind::AmplifiedMesh => "amplification+mesh+pixel",
            Kind::Compute => "compute",
            Kind::None => "no pipeline",
        }
    }

    pub(crate) fn index(self) -> usize {
        Kind::ALL.iter().position(|&k| k == self).unwrap_or(5)
    }
}

/// `D3D12_RENDER_TARGET_BLEND_DESC`, enumerations as their numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TargetBlend {
    pub(crate) enable: bool,
    pub(crate) logic_enable: bool,
    pub(crate) src: u32,
    pub(crate) dst: u32,
    pub(crate) op: u32,
    pub(crate) src_alpha: u32,
    pub(crate) dst_alpha: u32,
    pub(crate) op_alpha: u32,
    pub(crate) logic_op: u32,
    pub(crate) write_mask: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StencilFace {
    pub(crate) fail: u32,
    pub(crate) depth_fail: u32,
    pub(crate) pass: u32,
    pub(crate) func: u32,
}

/// The graphics state of a pipeline described as a stream of subobjects:
/// the fields of `D3D12_GRAPHICS_PIPELINE_STATE_DESC` the stream carried,
/// defaults for the rest. Formats are the title's DXGI numbers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Graphics {
    pub(crate) alpha_to_coverage: bool,
    pub(crate) independent_blend: bool,
    pub(crate) blend: [TargetBlend; 8],
    pub(crate) sample_mask: u32,
    pub(crate) fill: u32,
    pub(crate) cull: u32,
    pub(crate) front_counter_clockwise: bool,
    pub(crate) depth_bias: i32,
    pub(crate) depth_bias_clamp: f32,
    pub(crate) slope_scaled_depth_bias: f32,
    pub(crate) depth_clip: bool,
    pub(crate) multisample: bool,
    pub(crate) antialiased_lines: bool,
    pub(crate) forced_samples: u32,
    pub(crate) conservative: u32,
    pub(crate) depth_enable: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func: u32,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_read_mask: u8,
    pub(crate) stencil_write_mask: u8,
    pub(crate) front: StencilFace,
    pub(crate) back: StencilFace,
    pub(crate) depth_bounds: bool,
    /// The input layout's element count, and the elements (most of the
    /// title's vertex shaders fetch their vertices from buffers themselves
    /// and have none).
    pub(crate) input_elements: u32,
    pub(crate) inputs: Vec<xenora_shader_metal::metal::InputElement>,
    pub(crate) strip_cut: u32,
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`: 1 point, 2 line, 3 triangle, 4 patch.
    pub(crate) topology: u32,
    pub(crate) target_formats: [u32; 8],
    pub(crate) target_count: u32,
    pub(crate) depth_format: u32,
    pub(crate) samples: u32,
    pub(crate) sample_quality: u32,
}

impl Default for Graphics {
    fn default() -> Self {
        let blend = TargetBlend {
            enable: false,
            logic_enable: false,
            src: 2,
            dst: 1,
            op: 1,
            src_alpha: 2,
            dst_alpha: 1,
            op_alpha: 1,
            logic_op: 4,
            write_mask: 0xf,
        };
        let keep = StencilFace {
            fail: 1,
            depth_fail: 1,
            pass: 1,
            func: 8,
        };
        Graphics {
            alpha_to_coverage: false,
            independent_blend: false,
            blend: [blend; 8],
            sample_mask: u32::MAX,
            fill: 3,
            cull: 3,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip: true,
            multisample: false,
            antialiased_lines: false,
            forced_samples: 0,
            conservative: 0,
            depth_enable: true,
            depth_write: true,
            depth_func: 2,
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: keep,
            back: keep,
            depth_bounds: false,
            input_elements: 0,
            inputs: Vec::new(),
            strip_cut: 0,
            topology: 0,
            target_formats: [0; 8],
            target_count: 0,
            depth_format: 0,
            samples: 1,
            sample_quality: 0,
        }
    }
}

impl Graphics {
    /// Takes one subobject of a pipeline stream (the numbers of
    /// `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE`; shaders and the root
    /// signature are read by the caller).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller's contract: the words read lie inside the
        // subobject (its type word, then its data).
        let word = |i: usize| unsafe { at.add(4 + 4 * i).cast::<u32>().read_unaligned() };
        let face = |i: usize| StencilFace {
            fail: word(i),
            depth_fail: word(i + 1),
            pass: word(i + 2),
            func: word(i + 3),
        };
        match kind {
            8 => {
                self.alpha_to_coverage = word(0) != 0;
                self.independent_blend = word(1) != 0;
                for (t, blend) in self.blend.iter_mut().enumerate() {
                    let w = |i: usize| word(2 + 10 * t + i);
                    *blend = TargetBlend {
                        enable: w(0) != 0,
                        logic_enable: w(1) != 0,
                        src: w(2),
                        dst: w(3),
                        op: w(4),
                        src_alpha: w(5),
                        dst_alpha: w(6),
                        op_alpha: w(7),
                        logic_op: w(8),
                        write_mask: w(9) as u8,
                    };
                }
            }
            9 => self.sample_mask = word(0),
            10 => {
                self.fill = word(0);
                self.cull = word(1);
                self.front_counter_clockwise = word(2) != 0;
                self.depth_bias = word(3) as i32;
                self.depth_bias_clamp = f32::from_bits(word(4));
                self.slope_scaled_depth_bias = f32::from_bits(word(5));
                self.depth_clip = word(6) != 0;
                self.multisample = word(7) != 0;
                self.antialiased_lines = word(8) != 0;
                self.forced_samples = word(9);
                self.conservative = word(10);
            }
            11 | 21 => {
                self.depth_enable = word(0) != 0;
                self.depth_write = word(1) != 0;
                self.depth_func = word(2);
                self.stencil_enable = word(3) != 0;
                self.stencil_read_mask = word(4) as u8;
                self.stencil_write_mask = (word(4) >> 8) as u8;
                self.front = face(5);
                self.back = face(9);
                self.depth_bounds = kind == 21 && word(13) != 0;
            }
            // The input layout: a pointer and a count, pointer-aligned.
            12 => {
                self.input_elements = word(3);
                // SAFETY: the subobject's pointer, at its aligned place.
                let elements = unsafe { at.add(8).cast::<*const [u32; 8]>().read_unaligned() };
                self.inputs.clear();
                if !elements.is_null() && self.input_elements <= 32 {
                    for i in 0..self.input_elements as usize {
                        // SAFETY: the title's `count` elements
                        // (`D3D12_INPUT_ELEMENT_DESC`: a name pointer, then
                        // six words), each naming a C string.
                        let (e, name) = unsafe {
                            let e = elements.add(i).read_unaligned();
                            let name = (u64::from(e[0]) | u64::from(e[1]) << 32)
                                as *const std::ffi::c_char;
                            (
                                e,
                                if name.is_null() {
                                    String::new()
                                } else {
                                    std::ffi::CStr::from_ptr(name)
                                        .to_string_lossy()
                                        .into_owned()
                                },
                            )
                        };
                        self.inputs.push(xenora_shader_metal::metal::InputElement {
                            semantic: name,
                            index: e[2],
                            format: e[3],
                            slot: e[4],
                            offset: e[5],
                            per_instance: e[6] == 1,
                            step_rate: e[7],
                        });
                    }
                }
            }
            13 => self.strip_cut = word(0),
            14 => self.topology = word(0),
            15 => {
                for (i, f) in self.target_formats.iter_mut().enumerate() {
                    *f = word(i);
                }
                self.target_count = word(8).min(8);
            }
            16 => self.depth_format = word(0),
            17 => {
                self.samples = word(0).max(1);
                self.sample_quality = word(1);
            }
            _ => {}
        }
    }
}

/// Everything a title pipeline's description says.
#[derive(Debug, Clone)]
pub(crate) struct Description {
    pub(crate) kind: Kind,
    /// Stage names, in description order (their containers are the
    /// pipeline's shaders, in the same order).
    pub(crate) stages: Vec<&'static str>,
    /// The root signature's layout (pipelines made without one have none).
    pub(crate) root: Option<Arc<Layout>>,
    /// Graphics state, for pipelines described as streams.
    pub(crate) graphics: Option<Graphics>,
}

/// The part of a render pass a pipeline state is made for: Metal checks a
/// pipeline's attachment formats against the pass it is used in, so the
/// states are made for the targets the title really bound (their host
/// formats), not for the formats its description names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Variant {
    /// `MTLPixelFormat` of each colour attachment (0: none).
    pub(crate) color: [usize; 8],
    /// How many of them the pass binds as the title's targets (an overlay
    /// attachment the backend adds comes after them).
    pub(crate) title_targets: u8,
    pub(crate) depth: usize,
    pub(crate) stencil: usize,
    pub(crate) samples: u32,
    /// `XH_GPU_WIREFRAME`: the backend's flat fragment function in place
    /// of the title's pixel stage.
    pub(crate) wireframe: bool,
    /// The vertex stage as the second half of rectangle lists
    /// (`shader::translate_rect_continuation`).
    pub(crate) continuation: bool,
}

type RenderState = super::Shared<ProtocolObject<dyn MTLRenderPipelineState>>;

/// A hasher for small keys of this backend's own (addresses, pipeline
/// variants, depth-stencil keys) on the paths every draw takes: the
/// standard one (SipHash-1-3, made to resist chosen keys, which these are
/// not) costs several times as much per word.
#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl std::hash::Hasher for Fx {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

pub(crate) type FxBuild = std::hash::BuildHasherDefault<Fx>;

type Variants = Arc<Mutex<HashMap<Variant, Result<RenderState, Unavailable>, FxBuild>>>;

thread_local! {
    /// The pipeline state the last draw on this thread got from
    /// [`HostPipeline::render`] (`stats::call_memo`): its map (kept alive
    /// here, so its address is no other's), variant and state.
    static LAST_RENDER: std::cell::RefCell<Option<(Variants, Variant, RenderState)>> = const { std::cell::RefCell::new(None) };
}
type ComputeState = super::Shared<ProtocolObject<dyn MTLComputePipelineState>>;

/// The host side of a pipeline: its translated stages, and the Metal
/// pipeline states made from them.
pub(crate) struct HostPipeline {
    /// The vertex or mesh stage.
    pub(crate) geometry: Option<Arc<MetalShader>>,
    /// The vertex stage of a rectangle-list pipeline as the rectangles'
    /// second halves, if it translates so.
    pub(crate) continuation: Option<Arc<MetalShader>>,
    /// The pixel stage, or why it has no Metal function: a pipeline whose
    /// geometry translates and whose pixel stage does not still has a host
    /// side, for the wireframe view, which does not run pixel stages.
    pub(crate) pixel: Option<Result<Arc<MetalShader>, Unavailable>>,
    pub(crate) compute: Option<(Arc<MetalShader>, ComputeState)>,
    variants: Variants,
    /// The pipeline's name in the list of pipelines drawn with (`super::drawn::key`).
    key: u64,
}

/// A pipeline (or a pipeline state for a pass) that a worker is still
/// making: its draws are skipped and counted under this for those frames,
/// not waited for.
pub(crate) static PENDING: Unavailable =
    Unavailable::Unsupported("pipeline pending (a worker is still making it)");

/// Pipeline states made and refused, by kind (render, mesh, compute): for
/// the totals line.
pub(crate) static STATES_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) static STATES_REFUSED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The console's pipeline topology type for rectangle lists.
const RECTANGLE_LISTS: u32 = 19;

/// `XH_GPU_RECT_CONTINUE=0`: rectangle lists stay their first triangles
/// where the vertex stage makes the corners from the vertex number.
pub(crate) fn rect_continuation() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_RECT_CONTINUE").map_or(true, |v| v != "0"))
}

impl HostPipeline {
    fn new<'a>(
        host: &Host,
        description: &Description,
        shaders: impl Iterator<Item = (&'static str, &'a str, &'a [u8])>,
    ) -> Result<HostPipeline, Unavailable> {
        let mut stages = Vec::new();
        let mut pixel = None;
        let mut continuation = None;
        // (The mesh stage is translated knowing the pixel stage, if there is
        // one: `shader::translate_mesh_linked`.)
        let wire_on = super::wire::enabled();
        let shaders: Vec<(&'static str, &str, &[u8])> = shaders.collect();
        let key = super::drawn::key(description, shaders.iter().map(|s| (s.0, s.1)));
        let paired = shaders.iter().find(|s| s.0 == "pixel").map(|s| (s.1, s.2));
        for (stage, hash, container) in shaders {
            if wire_on && stage == "pixel" {
                // Wireframe mode replaces pixel stages with its own flat
                // fragment shader: skip translating/compiling title pixel code.
                continue;
            }
            if wire_on && stage == "compute" && super::wire::skip_compute_container(container) {
                return Err(Unavailable::Unsupported(
                    "shading/lighting/RT compute skipped in wireframe mode",
                ));
            }
            if shader::skip_rt_resolve(stage, container) {
                return Err(Unavailable::Unsupported(
                    "a ray-tracing hit resolve shader (off: XH_GPU_RT_RESOLVE, or no real BVH)",
                ));
            }
            // (`XH_GPU_EMPTY_BVH=real XH_GPU_BVH_BUILD=<families>`: those
            // families of builder stages run, over `super::directory`.)
            if stage == "compute"
                && shader::is_bvh_builder_or_stores(container)
                && !super::directory::builder_allowed(hash)
            {
                return Err(Unavailable::Unsupported(
                    "a stage of the ray-tracing structure builder, which is off",
                ));
            }
            // (A pipeline that blends with SRC1 factors: the pixel stage in
            // the converter's dual-source form.)
            // (`XH_GPU_DUAL_SOURCE=0`: the plain form, which Metal refuses there.)
            static DUAL: OnceLock<bool> = OnceLock::new();
            let dual = stage == "pixel"
                && *DUAL
                    .get_or_init(|| std::env::var("XH_GPU_DUAL_SOURCE").map_or(true, |v| v != "0"))
                && description.graphics.as_ref().is_some_and(|g| {
                    g.blend
                        .iter()
                        .take(if g.independent_blend { 8 } else { 1 })
                        .any(|b| {
                            b.enable
                                && [b.src, b.dst, b.src_alpha, b.dst_alpha]
                                    .iter()
                                    .any(|f| (16..=19).contains(f))
                        })
                });
            let translated = match paired {
                _ if dual => shader::translate_pixel_dual(host, hash, container),
                Some(pixel) if stage == "mesh" => {
                    shader::translate_mesh_linked(host, hash, container, pixel)
                }
                _ => shader::translate(host, stage, hash, container),
            };
            // (A rectangle-list pipeline: its vertex stage a second time,
            // as the rectangles' other halves.)
            if !wire_on
                && stage == "vertex"
                && translated.is_ok()
                && description
                    .graphics
                    .as_ref()
                    .is_some_and(|g| g.topology == RECTANGLE_LISTS)
                && rect_continuation()
            {
                continuation = shader::translate_rect_continuation(host, hash, container).ok();
            }
            match translated {
                Ok(shader) if shader.stage == Stage::Pixel => pixel = Some(Ok(shader)),
                Ok(shader) => stages.push(shader),
                Err(e) if stage == "pixel" => pixel = Some(Err(e)),
                Err(e) => return Err(e),
            }
        }
        let by_address = Unavailable::Unsupported(
            "a program that reads title memory by address (ray-tracing structures)",
        );
        let disallow_by_address = |s: &MetalShader| {
            (s.bvh_builder && !super::directory::builder_allowed(&s.hash))
                || (s.memory_by_address
                    && !super::ambient::empty_bvh_enabled()
                    && !super::directory::enabled())
        };
        // (`XH_GPU_EMPTY_BVH=real`: a tracer that also picks buffers from the
        // whole view heap, CS_RaytraceVBuffer 6d7fe774 and CS_CollisionRaytraced
        // caf96a32, made each submission sync the whole heap, ~1 s each: the
        // load crawl of runs sx1/sx2 (heap_syncs 0 without =real). Refused
        // unless `XH_GPU_BVH_HEAP_TRACERS=1`; the shadow tracers do not.)
        let heap_tracer = |s: &MetalShader| {
            s.memory_by_address
                && s.picks_from_heap
                && !s.bvh_builder
                && super::directory::enabled()
                && !super::directory::heap_tracers()
        };
        if stages.iter().any(|s| heap_tracer(s)) {
            return Err(Unavailable::Unsupported(
                "a ray program that also picks from the whole view heap (XH_GPU_BVH_HEAP_TRACERS=1 to run it)",
            ));
        }
        if stages.iter().any(|s| disallow_by_address(s)) {
            return Err(by_address);
        }
        if let Some(Ok(shader)) = &pixel
            && disallow_by_address(shader)
        {
            pixel = Some(Err(by_address));
        }
        let of = |stage: Stage| stages.iter().find(|s| s.stage == stage).cloned();
        let compute = match of(Stage::Compute) {
            Some(shader) => {
                // (From the host's pipeline archive when it has the
                // program, `archive`; else made, and added to it.)
                let func = shader.function(host)?;
                let made = match super::archive::get(&host.device) {
                    Some(archive) => {
                        let d = objc2_metal::MTLComputePipelineDescriptor::new();
                        d.setComputeFunction(Some(&func));
                        archive.make_with(
                            |list, o| {
                                d.setBinaryArchives(list);
                                host.device.newComputePipelineStateWithDescriptor_options_reflection_error(&d, o, None)
                            },
                            |a| objc2_metal::MTLBinaryArchive::addComputePipelineFunctionsWithDescriptor_error(a, &d),
                        )
                    }
                    None => host.device.newComputePipelineStateWithFunction_error(&func),
                };
                let state = made.map_err(|e| {
                    STATES_REFUSED[2].fetch_add(1, Relaxed);
                    Unavailable::Pipeline(e.localizedDescription().to_string())
                })?;
                STATES_MADE[2].fetch_add(1, Relaxed);
                // Compute pipelines have no render-target variants: drop the
                // MTLLibrary/MTLFunction immediately to reclaim Metal compiler
                // heap RAM (re-hydrated from spill if another PSO shares it).
                drop(func);
                shader.release_library();
                Some((shader, super::Shared(state)))
            }
            None => None,
        };
        let geometry = of(Stage::Mesh).or_else(|| of(Stage::Vertex));
        if compute.is_none() {
            if geometry.is_none() {
                return Err(Unavailable::Unsupported(
                    "a graphics pipeline without a vertex or mesh stage",
                ));
            }
            if description.graphics.is_none() {
                return Err(Unavailable::Unsupported(
                    "a graphics pipeline described without a stream (its state is not read)",
                ));
            }
        }
        Ok(HostPipeline {
            geometry,
            continuation,
            pixel,
            compute,
            variants: Arc::new(Mutex::new(HashMap::default())),
            key,
        })
    }

    /// Why the pipeline's draws cannot run with its own pixel stage, if
    /// they cannot (they still can as lines, in the wireframe view).
    pub(crate) fn pixel_unavailable(&self) -> Option<&Unavailable> {
        match &self.pixel {
            Some(Err(e)) => Some(e),
            _ => None,
        }
    }

    /// A host pipeline of stages made by hand, for tests of the encoding.
    #[cfg(test)]
    pub(crate) fn for_test(
        host: &Host,
        geometry: Option<MetalShader>,
        pixel: Option<MetalShader>,
        compute: Option<MetalShader>,
    ) -> HostPipeline {
        let compute = compute.map(|shader| {
            let func = shader.function(host).expect("test compute function");
            let state = host
                .device
                .newComputePipelineStateWithFunction_error(&func)
                .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
            (Arc::new(shader), super::Shared(state))
        });
        HostPipeline {
            geometry: geometry.map(Arc::new),
            continuation: None,
            pixel: pixel.map(|p| Ok(Arc::new(p))),
            compute,
            variants: Arc::new(Mutex::new(HashMap::default())),
            key: 0,
        }
    }

    /// The render pipeline state for a pass of `variant`'s shape, made the
    /// first time a draw needs it.
    pub(crate) fn render(
        &self,
        host: &Host,
        description: &Description,
        variant: &Variant,
    ) -> Result<RenderState, Unavailable> {
        // (A state once made stays in the map as it is: the last one taken
        // is taken again without the map's lock.)
        let memo = super::stats::call_memo();
        if memo
            && let Some(state) = LAST_RENDER.with_borrow(|last| {
                last.as_ref()
                    .filter(|(map, v, _)| Arc::ptr_eq(map, &self.variants) && v == variant)
                    .map(|(_, _, s)| s.clone())
            })
        {
            return Ok(state);
        }
        let made = self.render_now(host, description, variant);
        if memo && let Ok(state) = &made {
            LAST_RENDER.with_borrow_mut(|last| {
                *last = Some((self.variants.clone(), *variant, state.clone()))
            });
        }
        // `XH_GPU_DRAW_WAIT_MS=<ms>`: a draw whose state a worker is still
        // making waits for it that long instead of being skipped (the
        // world's first frames are slow, but nothing is left out of them).
        // (Only in the world: a loading screen stalled this way ends in a
        // title fault, run w1. And at most two seconds of waiting a frame,
        // well inside the title's 30-second watchdog.)
        // A program that draws once and for all (a table baked when the
        // world is entered) waits for its state whatever the rest says:
        // skipped as pending, what it bakes stays empty for the run. The
        // title draws its tables of the materials' response to their
        // surroundings so (`PS_IntegrateEnvBRDF*`, at the frame hundreds of
        // pipelines are first bound in), and with that table zero every
        // standard material's indirect light was exactly zero: rooms unlit.
        if !variant.wireframe
            && made.as_ref().err() == Some(&PENDING)
            && matches!(&self.pixel, Some(Ok(p)) if bakes(&p.hash))
        {
            let started = std::time::Instant::now();
            while started.elapsed() < std::time::Duration::from_secs(20) {
                std::thread::sleep(std::time::Duration::from_micros(250));
                if let Some(now) = self
                    .variants
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(variant)
                    && now.as_ref().err() != Some(&PENDING)
                {
                    BAKES_WAITED.fetch_add(1, Relaxed);
                    tracing::info!(
                        pixel = self
                            .pixel
                            .as_ref()
                            .and_then(|p| p.as_ref().ok())
                            .map_or("", |p| p.hash.as_str()),
                        ms = started.elapsed().as_millis() as u64,
                        ok = now.is_ok(),
                        "a draw of a program that bakes a table waited for its pipeline"
                    );
                    return now.clone();
                }
            }
            tracing::warn!(
                pixel = self
                    .pixel
                    .as_ref()
                    .and_then(|p| p.as_ref().ok())
                    .map_or("", |p| p.hash.as_str()),
                "a draw of a program that bakes a table: its pipeline was not made in 20 s, the draw is skipped"
            );
            return made;
        }
        let wait = draw_wait();
        if wait.is_zero() || made.as_ref().err() != Some(&PENDING) || !super::wire::world_started()
        {
            return made;
        }
        // (`XH_GPU_DRAW_WAIT_FRAME_MS`: all the waits of a frame together.)
        let short = matches!(&self.pixel, Some(Ok(p)) if every_frame(&p.hash));
        let Some(wait) = frame_wait_left(wait, short) else {
            return made;
        };
        let started = std::time::Instant::now();
        while started.elapsed() < wait {
            std::thread::sleep(std::time::Duration::from_micros(250));
            if let Some(now) = self
                .variants
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(variant)
                && now.as_ref().err() != Some(&PENDING)
            {
                super::stats::add(
                    &super::stats::C.draw_wait_micros,
                    started.elapsed().as_micros() as u64,
                );
                frame_waited(started.elapsed());
                return now.clone();
            }
        }
        super::stats::add(
            &super::stats::C.draw_wait_micros,
            started.elapsed().as_micros() as u64,
        );
        frame_waited(started.elapsed());
        made
    }

    /// A render state of the list of pipelines drawn with (`super::drawn`),
    /// made ahead of its first draw by a worker. One Metal refuses is not
    /// kept: the draw that needs it asks again and gets the refusal logged.
    fn prebuild(&self, host: &Host, description: &Description, variant: &Variant) {
        {
            let mut variants = self.variants.lock().unwrap_or_else(|e| e.into_inner());
            if variants.contains_key(variant) {
                return;
            }
            variants.insert(*variant, Err(PENDING.clone()));
        }
        let parts = Parts {
            geometry: if variant.continuation {
                self.continuation.clone()
            } else {
                self.geometry.clone()
            },
            pixel: self.pixel.clone(),
        };
        // (A rectangle list's second half the vertex stage does not translate
        // to: no draw asks for it.)
        let made = if parts.geometry.is_none() {
            Err(Unavailable::Unsupported("no stage for this state"))
        } else {
            parts.make_quiet(host, description, variant)
        };
        let mut variants = self.variants.lock().unwrap_or_else(|e| e.into_inner());
        match made {
            Ok(state) => {
                super::drawn::PREBUILT_STATES.fetch_add(1, Relaxed);
                variants.insert(*variant, Ok(state));
            }
            Err(_) => {
                super::drawn::PREBUILT_REFUSED.fetch_add(1, Relaxed);
                variants.remove(variant);
            }
        }
    }

    fn render_now(
        &self,
        host: &Host,
        description: &Description,
        variant: &Variant,
    ) -> Result<RenderState, Unavailable> {
        let mut variants = self.variants.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(made) = variants.get(variant) {
            return made.clone();
        }
        // (The first draw that needs this state, and no worker made it ahead:
        // it goes to the list of pipelines drawn with, for the next run.)
        super::drawn::STATES_ASKED_BY_A_DRAW.fetch_add(1, Relaxed);
        super::drawn::note(self.key, super::drawn::Entry::Render(*variant));
        let parts = Parts {
            geometry: if variant.continuation {
                self.continuation.clone()
            } else {
                self.geometry.clone()
            },
            pixel: self.pixel.clone(),
        };
        // In a run a worker makes it (Metal compiles the stages for the
        // pass's formats: milliseconds to seconds), and the draws of the
        // frames until then are skipped as pending.
        if let Some(background) = super::host() {
            variants.insert(*variant, Err(PENDING.clone()));
            let (variants, description, variant) =
                (self.variants.clone(), description.clone(), *variant);
            workers().send_first(Box::new(move || {
                // (A pipeline Metal's compiler service crashed on is not
                // tried again: serialized retries held every worker up for
                // seconds each and recovered none, run w3.)
                let made = parts.make_counted(background, &description, &variant);
                variants
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(variant, made);
            }));
            return Err(PENDING.clone());
        }
        let made = parts.make_counted(host, description, variant);
        variants.insert(*variant, made.clone());
        made
    }
}

/// Graphics pipelines made by their first draw ([`State::host`]), and the
/// time that took.
pub(crate) static LAZY_MADE_AT_DRAW: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static LAZY_MADE_MICROS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `XH_GPU_LAZY_FIRST_DRAW` (on; `0`: off): see [`State::host`].
fn lazy_first_draw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_LAZY_FIRST_DRAW").map_or(true, |v| v.trim() != "0"))
}

/// The hashes of programs whose draws wait for their pipeline however long
/// ([`HostPipeline::render`]): by name, those that bake a table once.
/// `XH_GPU_BAKE_WAIT=0`: none.
static BAKES: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
pub(crate) static BAKES_WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn note_program(hash: &str, name: &str) {
    super::gputime::note_name(hash, name);
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XH_GPU_BAKE_WAIT").map_or(true, |v| v.trim() != "0")) {
        return;
    }
    // (`PS_Decoration`: the blends that put a character's tattoos and other
    // decorations into its own textures, once, while it loads: before the
    // world has started no other draw waits, and a blend skipped as pending
    // is never drawn again; `PS_BlitColour`: the copy drawn beside them, skipped
    // in the same interval of the user's run. `XH_GPU_BAKE_WAIT_DECORATIONS=0`:
    // not these.)
    static DECORATIONS: OnceLock<bool> = OnceLock::new();
    let decorations = *DECORATIONS.get_or_init(|| {
        std::env::var("XH_GPU_BAKE_WAIT_DECORATIONS").map_or(true, |v| v.trim() != "0")
    });
    if [
        "IntegrateEnvBRDF",
        "SpectralIntegration",
        "PS_Bake",
        "PS_LUT",
        "LutLayer",
    ]
    .iter()
    .any(|part| name.contains(part))
        || (decorations && (name.contains("PS_Decoration") || name.contains("PS_BlitColour")))
    {
        BAKES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(hash.to_owned());
    } else if first_draw_async() && every_frame_name(name) {
        EVERY_FRAME
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(hash.to_owned());
    }
}

/// The hashes of pixel programs that shade the frame's own geometry and
/// particles, by name ([`every_frame_name`]): drawn again in every frame they
/// are in sight, into targets the frame makes anew, so a draw left out while
/// the pipeline is made is made up for by the next frame's. Only these may be
/// skipped as pending by `XH_GPU_FIRST_DRAW_ASYNC` and by the short
/// allowance of `XH_GPU_DRAW_WAIT_FRAME_MS`; every other program (anything
/// that may draw once into a texture it keeps: decals, masks, top-down maps,
/// cached shadows, clears) waits as it did before those switches.
static EVERY_FRAME: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

/// Whether a pixel program of this name is one of those: the G-buffer and
/// visibility-buffer materials, their depth and alpha prepasses, forward
/// transparents of peds and particles. `XH_GPU_FIRST_DRAW_ASYNC_NAMES=<part,
/// part>`: these parts of names in place of the list.
fn every_frame_name(name: &str) -> bool {
    static PARTS: OnceLock<Vec<String>> = OnceLock::new();
    let parts = PARTS.get_or_init(|| match std::env::var("XH_GPU_FIRST_DRAW_ASYNC_NAMES") {
        Ok(list) => list
            .split(',')
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect(),
        Err(_) => [
            "deferred",
            "vbuffer",
            "gbuffer",
            "lineardepth",
            "alphaprepass",
            "alphatransmission",
            "ptfx_",
            "ps_pedtextured",
            "ps_textured_eight",
            "ps_weapon",
            "ps_vehicle",
            "ps_foliage",
            "ps_water",
            "ps_glass",
            "ps_cloth",
            "ps_hair",
            "ps_eye",
            "ps_terrain",
            "ps_forward",
            "ps_transparent",
        ]
        .iter()
        .map(|p| (*p).to_owned())
        .collect(),
    });
    let name = name.to_ascii_lowercase();
    parts.iter().any(|part| name.contains(part.as_str()))
}

fn every_frame(hash: &str) -> bool {
    EVERY_FRAME
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|b| b.contains(hash))
}

fn bakes(hash: &str) -> bool {
    BAKES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|b| b.contains(hash))
}

/// The frame the waits below were counted in, and their sum in microseconds.
static FRAME_WAITS: (AtomicU64, AtomicU64) = (AtomicU64::new(u64::MAX), AtomicU64::new(0));

/// `XH_GPU_DRAW_WAIT_FRAME_MS=<ms>`: how long the draws of one frame with
/// programs drawn every frame ([`every_frame`], so only with
/// `XH_GPU_FIRST_DRAW_ASYNC=1`) wait for pipelines in all. Not set, and for
/// every other program: a draw waits its whole `XH_GPU_DRAW_WAIT_MS` until
/// the frame's waits pass two seconds (as before the switch).
fn frame_wait_cap() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("XH_GPU_DRAW_WAIT_FRAME_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// How long a draw may wait now, of `wait` asked: `None` when the frame's
/// allowance is spent. `short`: a program drawn every frame
/// ([`every_frame`]), which the switch's allowance is for; any other keeps
/// the two seconds.
fn frame_wait_left(wait: std::time::Duration, short: bool) -> Option<std::time::Duration> {
    let frame = super::stats::C.frames.load(Relaxed);
    if FRAME_WAITS.0.swap(frame, Relaxed) != frame {
        FRAME_WAITS.1.store(0, Relaxed);
    }
    let waited = FRAME_WAITS.1.load(Relaxed);
    match frame_wait_cap().filter(|_| short) {
        None => (waited <= 2_000_000).then_some(wait),
        Some(ms) => {
            let left = (ms * 1000).saturating_sub(waited);
            (left > 0).then(|| wait.min(std::time::Duration::from_micros(left)))
        }
    }
}

fn frame_waited(waited: std::time::Duration) {
    FRAME_WAITS.1.fetch_add(waited.as_micros() as u64, Relaxed);
}

/// `XH_GPU_FIRST_DRAW_ASYNC=1` (off by default): in the world, a graphics
/// pipeline's first draw does not translate its stages on the thread that
/// replays lists; see [`State::host`].
fn first_draw_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_FIRST_DRAW_ASYNC").is_ok_and(|v| v.trim() == "1"))
}

/// Pipelines whose first draw handed them to a worker
/// (`XH_GPU_FIRST_DRAW_ASYNC`), those of them the worker had made before the
/// frame's allowance of waiting ran out, and the time waited.
pub(crate) static FIRST_DRAW_HANDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static FIRST_DRAW_HANDED_READY: AtomicU64 = AtomicU64::new(0);
pub(crate) static FIRST_DRAW_WAIT_MICROS: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_DRAW_WAIT_MS`: how long a draw waits for a pipeline state a
/// worker is making (0, the default: not at all, it is skipped as pending).
fn draw_wait() -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("XH_GPU_DRAW_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    }))
}

/// The stages a render pipeline state is made of.
struct Parts {
    geometry: Option<Arc<MetalShader>>,
    pixel: Option<Result<Arc<MetalShader>, Unavailable>>,
}

impl Parts {
    fn make_counted(
        &self,
        host: &Host,
        description: &Description,
        variant: &Variant,
    ) -> Result<RenderState, Unavailable> {
        let mesh = self
            .geometry
            .as_ref()
            .is_some_and(|g| g.stage == Stage::Mesh);
        let started = std::time::Instant::now();
        let made = objc2::rc::autoreleasepool(|_| self.make_render(host, description, variant));
        super::stats::add(
            &super::stats::C.state_micros,
            started.elapsed().as_micros() as u64,
        );
        let counter = if made.is_ok() {
            &STATES_MADE
        } else {
            &STATES_REFUSED
        };
        counter[usize::from(mesh)].fetch_add(1, Relaxed);
        if let Err(e) = &made {
            tracing::warn!(error = %e, ?variant, stages = ?description.stages, shaders = ?self.geometry.iter().chain(self.pixel.iter().flatten()).map(|s| format!("{} {}", s.stage.name(), s.hash)).collect::<Vec<_>>(), "no render pipeline state: draws with it are skipped");
        }
        made
    }

    /// As [`Parts::make_counted`], for a state made ahead: a refusal is not
    /// warned of here (the draw that needs the state makes it again).
    fn make_quiet(
        &self,
        host: &Host,
        description: &Description,
        variant: &Variant,
    ) -> Result<RenderState, Unavailable> {
        let mesh = self
            .geometry
            .as_ref()
            .is_some_and(|g| g.stage == Stage::Mesh);
        let started = std::time::Instant::now();
        let made = objc2::rc::autoreleasepool(|_| self.make_render(host, description, variant));
        super::stats::add(
            &super::stats::C.state_micros,
            started.elapsed().as_micros() as u64,
        );
        if made.is_ok() {
            STATES_MADE[usize::from(mesh)].fetch_add(1, Relaxed);
        }
        made
    }

    fn make_render(
        &self,
        host: &Host,
        description: &Description,
        variant: &Variant,
    ) -> Result<RenderState, Unavailable> {
        use objc2_metal::{
            MTLMeshRenderPipelineDescriptor, MTLPipelineOption, MTLPixelFormat,
            MTLRenderPipelineDescriptor,
        };
        use xenora_shader_metal::metal as xm;
        let g = description
            .graphics
            .as_ref()
            .ok_or(Unavailable::Unsupported(
                "a graphics pipeline described without a stream (its state is not read)",
            ))?;
        let geometry = self.geometry.as_ref().ok_or(Unavailable::Unsupported(
            "a graphics pipeline without a vertex or mesh stage",
        ))?;
        // What each colour attachment is given: the title's pixel stage, or
        // in wireframe the backend's flat function of the attachments' kinds.
        let kinds: [u8; 8] =
            std::array::from_fn(|i| super::wire::kind(MTLPixelFormat(variant.color[i])));
        let fragment = if variant.wireframe {
            Some(
                super::wire::fragment(host, kinds).ok_or(Unavailable::Unsupported(
                    "no wireframe fragment function for these targets",
                ))?,
            )
        } else {
            let pixel = match &self.pixel {
                Some(Ok(pixel)) => Some(pixel),
                Some(Err(e)) => return Err(e.clone()),
                None => None,
            };
            // An integer target takes the pixel stage's output as it is
            // only when that output is integer too: the title declares a
            // material-id or visibility target `uint` in its signature, and
            // the translation keeps the type and stores the exported
            // register's bits (the console's 32_R/32_GR/32_ABGR export
            // formats pass them through unchanged). A float output on an
            // integer target would be converted, not passed: refused.
            if let Some(pixel) = pixel
                && let xenora_shader_metal::StageInfo::Fragment(f) = &pixel.info.reflection.stage
            {
                let count = usize::from(variant.title_targets)
                    .min(g.target_count as usize)
                    .min(f.num_render_targets as usize);
                if (0..count).any(|i| {
                    kinds[i] > 1
                        && f.rt_index_int & (1 << i) == 0
                        && g.blend[if g.independent_blend { i } else { 0 }].write_mask != 0
                }) {
                    return Err(Unavailable::Unsupported(
                        "a float pixel output to an integer render target",
                    ));
                }
            }
            match pixel {
                Some(p) => Some(p.function(host)?),
                None => None,
            }
        };
        // How many targets the pixel stage writes: Metal refuses blending
        // on an attachment the fragment function has no output for.
        let outputs = match &self.pixel {
            Some(Ok(pixel)) => match &pixel.info.reflection.stage {
                xenora_shader_metal::StageInfo::Fragment(f) => f.num_render_targets as usize,
                _ => 8,
            },
            _ => 0,
        };
        let colour = |i: usize,
                      a: &objc2_metal::MTLRenderPipelineColorAttachmentDescriptor|
         -> Result<(), Unavailable> {
            let format = MTLPixelFormat(variant.color[i]);
            a.setPixelFormat(format);
            if i >= usize::from(variant.title_targets) {
                // The backend's overlay: written whole.
                return Ok(());
            }
            let b = &g.blend[if g.independent_blend { i } else { 0 }];
            // Targets past the pipeline's count, and those its pixel stage
            // has no output for, are not written.
            // (Clay: only the overlay is written, the title's targets are
            // left alone: one attachment write a fragment, not seven.)
            let written = if variant.wireframe {
                !super::wire::clay()
            } else {
                i < g.target_count as usize && i < outputs
            };
            a.setWriteMask(if written {
                xm::write_mask(if variant.wireframe { 0xf } else { b.write_mask })
            } else {
                objc2_metal::MTLColorWriteMask::empty()
            });
            if b.enable && written && !variant.wireframe && !super::format::integer(format) {
                let factor = |f| {
                    xm::blend_factor(f)
                        .ok_or(Unavailable::Unsupported("a blend factor Metal lacks"))
                };
                let operation = |o| {
                    xm::blend_operation(o)
                        .ok_or(Unavailable::Unsupported("a blend operation Metal lacks"))
                };
                a.setBlendingEnabled(true);
                a.setSourceRGBBlendFactor(factor(b.src)?);
                a.setDestinationRGBBlendFactor(factor(b.dst)?);
                a.setRgbBlendOperation(operation(b.op)?);
                a.setSourceAlphaBlendFactor(factor(b.src_alpha)?);
                a.setDestinationAlphaBlendFactor(factor(b.dst_alpha)?);
                a.setAlphaBlendOperation(operation(b.op_alpha)?);
            }
            Ok(())
        };
        let (depth, stencil) = (
            MTLPixelFormat(variant.depth),
            MTLPixelFormat(variant.stencil),
        );
        let refused = |e: Retained<objc2_foundation::NSError>| {
            Unavailable::Pipeline(e.localizedDescription().to_string())
        };
        let geom_fn = geometry.function(host)?;
        if geometry.stage == Stage::Mesh {
            let xenora_shader_metal::StageInfo::Mesh(info) = &geometry.info.reflection.stage else {
                return Err(Unavailable::Unsupported(
                    "a mesh stage without a mesh reflection",
                ));
            };
            let d = MTLMeshRenderPipelineDescriptor::new();
            // SAFETY: functions of the stages they are set for; a sample
            // count the pass's textures were made with.
            unsafe {
                d.setMeshFunction(Some(&geom_fn));
                d.setFragmentFunction(fragment.as_deref());
                d.setRasterSampleCount(variant.samples.max(1) as usize);
            }
            d.setMaxTotalThreadsPerMeshThreadgroup(
                info.num_threads.iter().product::<u32>().max(1) as usize
            );
            d.setPayloadMemoryLength(info.max_payload_size_in_bytes as usize);
            for i in 0..8 {
                if variant.color[i] != 0 {
                    // SAFETY: one of eight attachments.
                    colour(i, &*unsafe {
                        d.colorAttachments().objectAtIndexedSubscript(i)
                    })?;
                }
            }
            d.setDepthAttachmentPixelFormat(depth);
            d.setStencilAttachmentPixelFormat(stencil);
            d.setAlphaToCoverageEnabled(g.alpha_to_coverage && !variant.wireframe);
            // Skip archiving mesh pipelines: Apple's `MTLBinaryArchive::serializeToURL`
            // fails with "expecting 'mesh' stage" on object-less mesh pipelines.
            return host
                .device
                .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                    &d,
                    MTLPipelineOption::None,
                    None,
                )
                .map(super::Shared)
                .map_err(refused);
        }
        let d = MTLRenderPipelineDescriptor::new();
        d.setVertexFunction(Some(&geom_fn));
        d.setFragmentFunction(fragment.as_deref());
        let layout = xm::vertex_descriptor(&geometry.info, &g.inputs).map_err(|e| {
            tracing::warn!(error = %e, "no vertex descriptor for a vertex stage");
            Unavailable::Unsupported("a vertex input the input layout does not give")
        })?;
        d.setVertexDescriptor(Some(&layout));
        for i in 0..8 {
            if variant.color[i] != 0 {
                // SAFETY: one of eight attachments.
                colour(i, &*unsafe {
                    d.colorAttachments().objectAtIndexedSubscript(i)
                })?;
            }
        }
        d.setDepthAttachmentPixelFormat(depth);
        d.setStencilAttachmentPixelFormat(stencil);
        d.setRasterSampleCount(variant.samples.max(1) as usize);
        d.setAlphaToCoverageEnabled(g.alpha_to_coverage && !variant.wireframe);
        // SAFETY: a topology class of the enumeration.
        unsafe { d.setInputPrimitiveTopology(xm::topology_class(g.topology)) };
        // Only compute pipelines are archived: Apple's `MTLBinaryArchive::serializeToURL`
        // (`gpuarchiver`) intermittently fails with "expecting 'fragment' stage" on AIR
        // render pipelines, stalling archive writes every 30s.
        host.device
            .newRenderPipelineStateWithDescriptor_error(&d)
            .map(super::Shared)
            .map_err(refused)
    }
}

pub(crate) struct State {
    pub(crate) description: Description,
    made: Arc<OnceLock<Result<HostPipeline, Unavailable>>>,
    /// A worker was given the pipeline to make.
    queued: std::sync::atomic::AtomicBool,
    /// Promoted to the front of the worker queue once actually bound by a draw
    /// or dispatch while still pending (prevents huge eager queues from
    /// starving active-frame shaders).
    promoted: std::sync::atomic::AtomicBool,
    /// Retained while pending in a lower-priority queue so first active use can
    /// promote compilation ahead of unused eager pipelines; cleared once `made`
    /// is populated.
    pending_shaders: Arc<Mutex<Option<Vec<Arc<crate::pipeline::Shader>>>>>,
    /// `CS_RaytracingResolve*` hit-shading pipelines (~286 of them, ~64 KiB each):
    /// let the background workers compile them in parallel without freezing the
    /// render thread while pending.
    async_compute: std::sync::atomic::AtomicBool,
    /// Cached verdict of `wire::skip_compute_container` (0: unknown, 1: keep, 2: skip).
    wire_skip: std::sync::atomic::AtomicU8,
    /// The pipeline's name in the list of pipelines drawn with
    /// (`super::drawn::key`), once [`State::prepare`] ran with the list on.
    drawn_key: OnceLock<u64>,
}

impl State {
    pub(crate) fn new(description: Description) -> State {
        State {
            description,
            made: Arc::new(OnceLock::new()),
            queued: std::sync::atomic::AtomicBool::new(false),
            promoted: std::sync::atomic::AtomicBool::new(false),
            pending_shaders: Arc::new(Mutex::new(None)),
            async_compute: std::sync::atomic::AtomicBool::new(false),
            wire_skip: std::sync::atomic::AtomicU8::new(0),
            drawn_key: OnceLock::new(),
        }
    }

    /// Whether this compute pipeline is pure shading/lighting/RT/post/upscaler
    /// work skipped in wireframe-only mode (cached after first inspection).
    pub(crate) fn wire_skip_compute(&self, pipeline: crate::object::This) -> bool {
        if self.description.kind != Kind::Compute {
            return false;
        }
        match self.wire_skip.load(Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let skip = crate::pipeline::stages(pipeline).any(|(stage, _, container)| {
                    stage == "compute" && super::wire::skip_compute_container(container)
                });
                self.wire_skip.store(if skip { 2 } else { 1 }, Relaxed);
                skip
            }
        }
    }

    /// The host pipeline, made now if this is its first use and no worker
    /// made it since the title created the pipeline ([`prepare`]); or why
    /// the pipeline has none (its draws are then skipped).
    pub(crate) fn host<'a>(
        &'a self,
        host: &Host,
        shaders: impl Iterator<Item = (&'static str, &'a str, &'a [u8])>,
        wait: bool,
    ) -> Result<&'a HostPipeline, &'a Unavailable> {
        // A worker has it, or will: a draw does not wait ([`PENDING`]). A
        // dispatch does (`wait`): what a compute program writes, later
        // programs and the title read, and a frame in which some of them
        // ran and some did not is one the title never made. It is made
        // here if no worker began it, else the worker's is waited for.
        if self.made.get().is_none() && self.queued.load(Relaxed) {
            // (Not for ever: the title ends the process when its render
            // thread has not come round in 30 seconds. Past 18 seconds of a
            // frame the dispatch is skipped as pending after all.
            // `CS_RaytracingResolve*` hit shaders also stay non-blocking while
            // background workers compile them.)
            let is_async = self.async_compute.load(Relaxed);
            // A graphics pipeline left for its first draw (`XH_GPU_EAGER_GRAPHICS=0`,
            // the default since 2026-11-30) that no worker has begun is made
            // here, now, by the draw that needs it. Handed to a worker and
            // answered "pending", the draw was skipped: every pipeline's first
            // draws were, and a program that draws once and for all (the
            // tables the title bakes when the world is entered, `bakes`) never
            // drew, since the wait for those sits behind this in
            // [`HostPipeline::render`]. With the tables empty the materials'
            // diffuse and indirect light was all but zero: the open city flat
            // and sepia, the mural wall of the user's save bare with its
            // albedo whole in the G-buffer (runs bs6/bs7, bsU, bsX, bsY of
            // 2026-11-30: `CS_FinalGather` 0.03 against 6.0). The stages come
            // from the shader cache (milliseconds each); past 18 seconds of a
            // frame the worker gets it after all (the title's watchdog).
            // `XH_GPU_LAZY_FIRST_DRAW=0`: as before, skipped as pending.
            // `XH_GPU_FIRST_DRAW_ASYNC=1`: once the world has started, the
            // first draw of a pipeline does not make it on this thread. Its
            // stages may never have been translated before (a material that
            // comes into sight for the first time since the shader cache was
            // last warmed: 0.3 to 1 s of the Metal compiler each, and the
            // 3.3 s frame of the user's play of 2026-12-04 was four of them
            // in one frame, `analysis/host/agents/camera/`). A worker makes
            // it, at the head of the queue and in the user-initiated class
            // for that job, and the draw waits for it only as long as the
            // frame's allowance of waiting lasts (`XH_GPU_DRAW_WAIT_MS`,
            // `XH_GPU_DRAW_WAIT_FRAME_MS`); past that it is skipped as
            // pending in this frame and drawn in the first frame that finds
            // it made. Only a program drawn every frame (`every_frame`: the
            // frame's own materials and particles): one that may draw once
            // (a baked table, a decal, a mask, a cached map) must not be
            // skipped and is made here as before.
            if !wait
                && !is_async
                && self.description.kind != Kind::Compute
                && !self.promoted.load(Relaxed)
                && first_draw_async()
                && lazy_first_draw()
                && super::wire::world_started()
                && let Some(bg_host) = super::host()
            {
                let pending = self
                    .pending_shaders
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(pending) = pending {
                    if !pending
                        .iter()
                        .any(|s| s.stage == "pixel" && every_frame(&s.hash))
                    {
                        *self
                            .pending_shaders
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(pending);
                    } else {
                        self.promoted.store(true, Relaxed);
                        FIRST_DRAW_HANDED.fetch_add(1, Relaxed);
                        let (made, description) = (self.made.clone(), self.description.clone());
                        workers().send_first(Box::new(move || {
                            made.get_or_init(|| {
                                HostPipeline::new(
                                    bg_host,
                                    &description,
                                    pending
                                        .iter()
                                        .map(|s| (s.stage, s.hash.as_str(), s.container())),
                                )
                            });
                        }));
                        if let Some(wait) = frame_wait_left(draw_wait(), true) {
                            let started = std::time::Instant::now();
                            while self.made.get().is_none() && started.elapsed() < wait {
                                std::thread::sleep(std::time::Duration::from_micros(250));
                            }
                            FIRST_DRAW_WAIT_MICROS
                                .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                            frame_waited(started.elapsed());
                        }
                        return match self.made.get() {
                            Some(made) => {
                                FIRST_DRAW_HANDED_READY.fetch_add(1, Relaxed);
                                made.as_ref()
                            }
                            None => Err(&PENDING),
                        };
                    }
                }
            }
            if !wait
                && !is_async
                && self.description.kind != Kind::Compute
                && !self.promoted.load(Relaxed)
                && lazy_first_draw()
                && super::stats::frame_seconds() <= 18.0
                && self
                    .pending_shaders
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .is_some()
            {
                self.promoted.store(true, Relaxed);
                let started = std::time::Instant::now();
                let made = self
                    .made
                    .get_or_init(|| HostPipeline::new(host, &self.description, shaders))
                    .as_ref();
                let n = LAZY_MADE_AT_DRAW.fetch_add(1, Relaxed) + 1;
                let micros = LAZY_MADE_MICROS
                    .fetch_add(started.elapsed().as_micros() as u64, Relaxed)
                    + started.elapsed().as_micros() as u64;
                if n.is_power_of_two() || n % 512 == 0 {
                    tracing::info!(
                        made = n,
                        total_ms = micros / 1000,
                        this_ms = started.elapsed().as_millis() as u64,
                        ok = made.is_ok(),
                        "graphics pipelines made by their first draw (XH_GPU_LAZY_FIRST_DRAW)"
                    );
                }
                return made;
            }
            if !wait || is_async || super::stats::frame_seconds() > 18.0 {
                if !self.promoted.swap(true, Relaxed)
                    && let Some(bg_host) = super::host()
                    && let Some(pending) = self
                        .pending_shaders
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                {
                    if is_async && let Some(&key) = self.drawn_key.get() {
                        super::drawn::note(key, super::drawn::Entry::Compute);
                    }
                    let (made, description) = (self.made.clone(), self.description.clone());
                    let job: Job = Box::new(move || {
                        made.get_or_init(|| {
                            HostPipeline::new(
                                bg_host,
                                &description,
                                pending
                                    .iter()
                                    .map(|s| (s.stage, s.hash.as_str(), s.container())),
                            )
                        });
                    });
                    if !wait {
                        workers().send_first(job);
                    } else {
                        workers().send_sooner(job);
                    }
                }
                return Err(&PENDING);
            }
            let started = std::time::Instant::now();
            let made = self
                .made
                .get_or_init(|| HostPipeline::new(host, &self.description, shaders))
                .as_ref();
            *self
                .pending_shaders
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            super::stats::add(
                &super::stats::C.compute_waited_micros,
                started.elapsed().as_micros() as u64,
            );
            return made;
        }
        self.made
            .get_or_init(|| HostPipeline::new(host, &self.description, shaders))
            .as_ref()
    }

    /// The title created the pipeline: its stages are translated by a
    /// worker from now, so that the first draw with it mostly finds them
    /// made.
    pub(crate) fn prepare(&self, host: &'static Host, shaders: Vec<Arc<crate::pipeline::Shader>>) {
        static EAGER: OnceLock<bool> = OnceLock::new();
        // `XH_GPU_EAGER_SHADERS=0`: stages are translated at the first draw.
        if !*EAGER.get_or_init(|| std::env::var("XH_GPU_EAGER_SHADERS").map_or(true, |v| v != "0"))
            || !shader::available()
        {
            return;
        }
        let mut is_async = false;
        if self.description.kind == Kind::Compute {
            let skip_wire = shaders.iter().any(|s| {
                s.stage == "compute" && super::wire::skip_compute_container(s.container())
            });
            self.wire_skip.store(if skip_wire { 2 } else { 1 }, Relaxed);
            if skip_wire && super::wire::enabled() {
                let _ = self.made.set(Err(Unavailable::Unsupported(
                    "shading/lighting/RT compute skipped in wireframe mode",
                )));
                return;
            }
            if shaders.iter().any(|s| {
                s.container()
                    .windows(b"CS_RaytracingResolve".len())
                    .any(|w| w == b"CS_RaytracingResolve")
            }) {
                self.async_compute.store(true, Relaxed);
                is_async = true;
            }
        }
        let (made, description, pending_shaders) = (
            self.made.clone(),
            self.description.clone(),
            self.pending_shaders.clone(),
        );
        if self.description.kind != Kind::Compute || is_async {
            *pending_shaders.lock().unwrap_or_else(|e| e.into_inner()) = Some(shaders.clone());
        }
        self.queued.store(true, Relaxed);
        // `CS_RaytracingResolve*` (~320-600 huge 65-78 KiB shaders, each 3-25 s
        // cold) and, by default, graphics pipelines (`XH_GPU_EAGER_GRAPHICS=0`,
        // ~30,000+ unused PSOs created at boot) stay lazy until first actual
        // draw/dispatch (`State::host` promotes them to `send_first` /
        // `send_sooner`), avoiding pegging `MTLCompilerService` at 450% CPU,
        // thermally throttling the host, and evicting macOS's Metal cache.
        static EAGER_GRAPHICS: OnceLock<bool> = OnceLock::new();
        let eager_graphics = *EAGER_GRAPHICS
            .get_or_init(|| std::env::var("XH_GPU_EAGER_GRAPHICS").is_ok_and(|v| v == "1"));
        if is_async || (self.description.kind != Kind::Compute && !eager_graphics) {
            // `XH_GPU_DRAWN_LIST`: a pipeline an earlier run drew with is made
            // now, behind every job a draw or dispatch waits for, and its
            // render states for the passes it was drawn in after it. A draw
            // that comes first makes it as without the list (the `OnceLock`
            // and the states' map hold one maker each).
            let mut prewarmed = false;
            if super::drawn::on() && !super::wire::enabled() {
                let key = *self.drawn_key.get_or_init(|| {
                    super::drawn::key(
                        &self.description,
                        shaders.iter().map(|s| (s.stage, s.hash.as_str())),
                    )
                });
                let listed = super::drawn::listed(key);
                if !listed.is_empty() {
                    prewarmed = true;
                    let (made, description, pending_shaders, shaders) = (
                        made.clone(),
                        description.clone(),
                        pending_shaders.clone(),
                        shaders.clone(),
                    );
                    workers().send_ahead(Box::new(move || {
                        let started = std::time::Instant::now();
                        let fresh = made.get().is_none();
                        let pipeline = made.get_or_init(|| {
                            HostPipeline::new(
                                host,
                                &description,
                                shaders
                                    .iter()
                                    .map(|s| (s.stage, s.hash.as_str(), s.container())),
                            )
                        });
                        *pending_shaders.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        if fresh {
                            super::drawn::PREBUILT_PIPELINES.fetch_add(1, Relaxed);
                        }
                        if let Ok(pipeline) = pipeline {
                            for entry in &listed {
                                if let super::drawn::Entry::Render(variant) = entry {
                                    pipeline.prebuild(host, &description, variant);
                                }
                            }
                        }
                        super::drawn::PREBUILD_MICROS
                            .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                    }));
                }
            }
            // `XH_GPU_PREWARM_COMPUTE=1` (off by default): eagerly prewarm all
            // `CS_RaytracingResolve*` compute pipelines even if not in `drawn.list`.
            // Kept off by default because the title creates ~600 huge (65-78 KiB)
            // unused RT resolve variants; prewarming all of them clogs the worker
            // queue behind `drawn.list` and starves character/material shaders.
            // Used RT compute pipelines are recorded in `drawn.list` (`Entry::Compute`)
            // and prewarmed automatically on subsequent runs without clogging.
            static PREWARM_COMPUTE: OnceLock<bool> = OnceLock::new();
            let prewarm_compute = *PREWARM_COMPUTE.get_or_init(|| {
                !cfg!(test)
                    && std::env::var("XH_GPU_PREWARM_COMPUTE")
                        .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
            });
            if !prewarmed && is_async && prewarm_compute && !super::wire::enabled() {
                workers().send_ahead(Box::new(move || {
                    let started = std::time::Instant::now();
                    let fresh = made.get().is_none();
                    let _ = made.get_or_init(|| {
                        HostPipeline::new(
                            host,
                            &description,
                            shaders
                                .iter()
                                .map(|s| (s.stage, s.hash.as_str(), s.container())),
                        )
                    });
                    *pending_shaders.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    if fresh {
                        super::drawn::PREBUILT_PIPELINES.fetch_add(1, Relaxed);
                    }
                    super::drawn::PREBUILD_MICROS
                        .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                }));
            }
            return;
        }
        // Priority order: active draws & variants (`send_first`), blocking
        // compute (`send_sooner`), eager graphics (`send`).
        let job: Job = Box::new(move || {
            made.get_or_init(|| {
                HostPipeline::new(
                    host,
                    &description,
                    shaders
                        .iter()
                        .map(|s| (s.stage, s.hash.as_str(), s.container())),
                )
            });
            *pending_shaders.lock().unwrap_or_else(|e| e.into_inner()) = None;
        });
        if self.description.kind == Kind::Compute {
            workers().send_sooner(job)
        } else {
            workers().send(job)
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// The threads that translate the stages of pipelines the title creates,
/// off the threads that create them and off the one that runs lists.
struct Workers {
    /// Four priority queues:
    /// - `0`: eager graphics pipelines
    /// - `1`: urgent (active render pipeline variants + actively drawn graphics pipelines)
    /// - `2`: blocking compute pipelines + actively dispatched RT resolve pipelines
    /// - `3`: pipelines of the list of those drawn with in earlier runs
    ///   (`super::drawn`), made ahead: after everything else, and once the
    ///   world has started by the first worker alone
    jobs: Mutex<(
        std::collections::VecDeque<Job>,
        std::collections::VecDeque<Job>,
        std::collections::VecDeque<Job>,
        std::collections::VecDeque<Job>,
    )>,
    ready: std::sync::Condvar,
}

/// `XH_GPU_URGENT_BOOST=1` (off by default; only with `XH_QOS_SPLIT=1`, under
/// which the workers are of the utility class): a worker runs a job a draw is
/// waiting for (queue 1) in the user-initiated class and goes back to the
/// utility class after it. The thread that replays lists waits for those jobs
/// (`XH_GPU_DRAW_WAIT_MS`); in the utility class they, and the Metal compiler
/// service working for them, are left to the efficiency cores meanwhile.
/// Nothing else changes class: with no new pipeline in a frame no job is of
/// this queue.
fn urgent_boost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_URGENT_BOOST")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
            && xenora_host::services::thread::qos::split_on()
    })
}

/// `XH_GPU_PREWARM_BOOST` (default on when `XH_QOS_SPLIT=1`): during the
/// loading screen (before the world renders), boost shader prewarm workers to
/// P-cores so cached shaders and pipelines finish compiling before gameplay
/// begins instead of competing on E-cores.
fn prewarm_boost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_PREWARM_BOOST")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
            && xenora_host::services::thread::qos::split_on()
    })
}

/// Jobs run in the raised class, and their time.
pub(crate) static URGENT_BOOSTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static URGENT_BOOSTED_MICROS: AtomicU64 = AtomicU64::new(0);

/// Whether worker `index` may pop a background `drawn-pipelines.list` prebuild
/// job (`jobs.3`). During loading (`!world_started`) every worker helps; once
/// gameplay starts only worker 0 drains background prebuilds, and it pauses
/// automatically under [`super::budget::Pressure::Critical`] (ported from
/// `larpcity/larp`'s `drawn_commit_headroom_low` pause) so background shader
/// compilation never competes for RAM/CPU during memory spikes.
#[inline]
fn allow_prebuild_pop(
    index: usize,
    world_started: bool,
    pressure: super::budget::Pressure,
) -> bool {
    !world_started || (index == 0 && pressure != super::budget::Pressure::Critical)
}

/// Wakes shader workers (called when GPU memory pressure drops back below
/// `Critical` so paused background prebuilds can resume).
pub(crate) fn wake_workers() {
    workers().ready.notify_all();
}

impl Workers {
    fn send(&self, job: Job) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .push_back(job);
        self.ready.notify_one();
    }

    fn send_first(&self, job: Job) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .push_back(job);
        self.ready.notify_one();
    }

    fn send_sooner(&self, job: Job) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .2
            .push_back(job);
        self.ready.notify_one();
    }

    /// A pipeline made ahead of its first draw. (Every worker is woken: once
    /// the world has started only the first takes these.)
    fn send_ahead(&self, job: Job) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .3
            .push_back(job);
        self.ready.notify_all();
    }

    /// The next job for worker `index`, and whether a draw waits for it.
    fn next(&self, index: usize) -> (Job, bool) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = jobs.1.pop_front() {
                return (job, true);
            }
            if let Some(job) = jobs.2.pop_front().or_else(|| jobs.0.pop_front()) {
                return (job, false);
            }
            if allow_prebuild_pop(
                index,
                super::wire::world_started(),
                super::budget::current_pressure(),
            ) && let Some(job) = jobs.3.pop_front()
            {
                return (job, false);
            }
            jobs = self.ready.wait(jobs).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Jobs no worker has begun.
pub(crate) fn jobs_waiting() -> usize {
    let jobs = workers().jobs.lock().unwrap_or_else(|e| e.into_inner());
    jobs.0.len() + jobs.1.len() + jobs.2.len() + jobs.3.len()
}

/// Of those, the pipelines to be made ahead (`super::drawn`).
pub(crate) fn prebuild_jobs_waiting() -> usize {
    workers()
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .3
        .len()
}

fn workers() -> &'static Workers {
    static WORKERS: OnceLock<Workers> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(Default::default()),
        ready: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let count = std::env::var("XH_GPU_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(2, |n| {
                    let cores = n.get();
                    let cap = cores.saturating_sub(2).max(6);
                    (cores * 2 / 3).clamp(1, cap)
                })
            });
        for i in 0..count {
            let _ = std::thread::Builder::new()
                .name(format!("xh-shaders-{i}"))
                .spawn(move || {
                    xenora_host::services::thread::qos::helper_thread("xh-shaders");
                    let workers = WORKERS.get().expect("made above");
                    loop {
                        let (job, urgent) = workers.next(i);
                        let boost_for_load = !super::wire::world_started() && prewarm_boost();
                        if (urgent && urgent_boost()) || boost_for_load {
                            let started = std::time::Instant::now();
                            xenora_host::services::thread::qos::helper_boost(true);
                            job();
                            xenora_host::services::thread::qos::helper_boost(false);
                            if urgent {
                                URGENT_BOOSTED.fetch_add(1, Relaxed);
                                URGENT_BOOSTED_MICROS
                                    .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                            }
                        } else {
                            job();
                        }
                    }
                });
        }
    });
    workers
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame's own materials and particles may appear a frame late; a
    /// program that may draw once into something kept may not.
    #[test]
    fn programs_drawn_every_frame_by_name() {
        for name in [
            "PS_DeferredPedTexturedNC_6a40bffd",
            "PS_VfxVBuffer_c6448ed4",
            "ptfx_PS_alphathreshold_mv_uvdistort_0a",
            "PS_Textured_deferred_AlphaClip_11",
            "PS_PedAlphaPrepass_52f61330",
            "PS_PedTextured_Eight_Decals_52f61330",
            "PS_LinearDepthOpaque_00",
            "PS_HairStrandVBuffer_01",
            "PS_WeaponStandard_01",
            "PS_VehiclePaint_02",
            "PS_FoliageCutout_03",
            "PS_WaterSurface_04",
        ] {
            assert!(every_frame_name(name), "{name}");
        }
        for name in [
            "PS_IntegrateEnvBRDF_00",
            "PS_DecorationBlend_0011_00",
            "PS_CascadeShadows_texture_00",
            "PS_RenderFaces_SingleRender_00",
            "PS_TrailMapPropGrassFlatten_UAV_00",
            "PS_Decal_Dynamic_00",
            "PS_ClearUint32_00",
            "PS_Decal_Hybrid_Gpu_Forward_Prepass_00",
            "",
        ] {
            assert!(!every_frame_name(name), "{name}");
        }
    }

    #[test]
    fn kinds_follow_the_stages() {
        assert_eq!(Kind::of(&["vertex", "pixel"]), Kind::Vertex);
        assert_eq!(Kind::of(&["vertex"]), Kind::Vertex);
        assert_eq!(Kind::of(&["mesh", "pixel"]), Kind::Mesh);
        assert_eq!(
            Kind::of(&["amplification", "mesh", "pixel"]),
            Kind::AmplifiedMesh
        );
        assert_eq!(
            Kind::of(&["vertex", "pixel", "domain", "hull"]),
            Kind::Tessellated
        );
        assert_eq!(Kind::of(&["compute"]), Kind::Compute);
        assert_eq!(Kind::of(&[]), Kind::None);
        for kind in Kind::ALL {
            assert_eq!(Kind::ALL[kind.index()], kind);
        }
    }

    /// Subobjects laid out as the host's structures are (64-bit), read
    /// field by field.
    #[test]
    fn stream_subobjects_are_read() {
        let mut g = Graphics::default();
        assert!(g.depth_enable && g.depth_clip && g.blend[3].write_mask == 0xf);
        let sub = |kind: u32, words: &[u32]| -> Vec<u8> {
            [kind]
                .iter()
                .chain(words)
                .flat_map(|w| w.to_le_bytes())
                .collect()
        };
        // Blend: alpha to coverage off, independent on; target 1 blends.
        let mut blend = vec![0u32, 1];
        for t in 0..8 {
            blend.extend(if t == 1 {
                [1, 0, 5, 6, 1, 2, 1, 1, 4, 0x07]
            } else {
                [0, 0, 2, 1, 1, 2, 1, 1, 4, 0x0f]
            });
        }
        // SAFETY: whole subobjects built above.
        unsafe {
            g.read(8, sub(8, &blend).as_ptr());
            g.read(
                10,
                sub(
                    10,
                    &[
                        2,
                        1,
                        1,
                        (-5i32) as u32,
                        0.5f32.to_bits(),
                        1.5f32.to_bits(),
                        0,
                        1,
                        0,
                        4,
                        1,
                    ],
                )
                .as_ptr(),
            );
            g.read(
                21,
                sub(
                    21,
                    &[1, 0, 7, 1, 0x0f | 0xf0 << 8, 1, 2, 3, 4, 5, 6, 7, 8, 1],
                )
                .as_ptr(),
            );
            g.read(15, sub(15, &[28, 10, 0, 0, 0, 0, 0, 0, 2]).as_ptr());
            g.read(16, sub(16, &[40]).as_ptr());
            g.read(17, sub(17, &[4, 0]).as_ptr());
            g.read(14, sub(14, &[3]).as_ptr());
            g.read(9, sub(9, &[0xff]).as_ptr());
        }
        assert!(g.independent_blend && !g.alpha_to_coverage);
        assert_eq!(
            (
                g.blend[1].enable,
                g.blend[1].src,
                g.blend[1].dst,
                g.blend[1].write_mask
            ),
            (true, 5, 6, 7)
        );
        assert!(!g.blend[0].enable);
        assert_eq!(
            (g.fill, g.cull, g.front_counter_clockwise, g.depth_bias),
            (2, 1, true, -5)
        );
        assert_eq!(
            (
                g.depth_bias_clamp,
                g.slope_scaled_depth_bias,
                g.depth_clip,
                g.forced_samples,
                g.conservative
            ),
            (0.5, 1.5, false, 4, 1)
        );
        assert_eq!(
            (
                g.depth_enable,
                g.depth_write,
                g.depth_func,
                g.stencil_enable
            ),
            (true, false, 7, true)
        );
        assert_eq!(
            (g.stencil_read_mask, g.stencil_write_mask, g.depth_bounds),
            (0x0f, 0xf0, true)
        );
        assert_eq!(
            (g.front, g.back.func),
            (
                StencilFace {
                    fail: 1,
                    depth_fail: 2,
                    pass: 3,
                    func: 4
                },
                8
            )
        );
        assert_eq!(
            (
                g.target_count,
                g.target_formats[0],
                g.target_formats[1],
                g.depth_format
            ),
            (2, 28, 10, 40)
        );
        assert_eq!((g.samples, g.topology, g.sample_mask), (4, 3, 0xff));
        // The plain depth-stencil subobject has no bounds word.
        // SAFETY: a whole subobject.
        unsafe {
            g.read(
                11,
                sub(11, &[0, 1, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8]).as_ptr(),
            )
        };
        assert_eq!(
            (g.depth_enable, g.depth_write, g.depth_bounds),
            (false, true, false)
        );
    }

    #[test]
    fn prebuild_pacing_pauses_under_critical_pressure_after_world_start() {
        use super::super::budget::Pressure;
        // During loading screen, all workers help regardless of pressure.
        assert!(allow_prebuild_pop(0, false, Pressure::Normal));
        assert!(allow_prebuild_pop(3, false, Pressure::Critical));
        // During gameplay, only worker 0 prebuilds, and pauses at Critical.
        assert!(allow_prebuild_pop(0, true, Pressure::Normal));
        assert!(allow_prebuild_pop(0, true, Pressure::High));
        assert!(!allow_prebuild_pop(0, true, Pressure::Critical));
        assert!(!allow_prebuild_pop(1, true, Pressure::Normal));
    }
}
