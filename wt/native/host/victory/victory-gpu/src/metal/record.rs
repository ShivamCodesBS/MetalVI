//! What a title command list recorded, call by call, for the backend to
//! run when the list is submitted ([`super::exec`]).
//!
//! A list's methods append [`Op`]s here, with everything a call's pointer
//! arguments named copied out (the title reuses that memory at once).
//! Render target and depth views are resolved to host textures at the call,
//! as D3D12 reads them then, and a recording holds those textures: the
//! title may release a resource whose commands it has recorded and not yet
//! submitted. Descriptor tables and root views are kept as the addresses
//! the title passed: the GPU reads what is there when the list runs.
//!
//! Draw state is not snapshotted per draw. The ops are replayed in order
//! into one [`DrawState`], and each draw or dispatch sees that state as it
//! then stands: a [`DrawCall`] is the pair, and it is the draw record the
//! shader pass consumes.

use std::sync::Mutex;

use super::textures::Target;
use crate::object::This;
use crate::queue::Written;

/// `D3D12_VIEWPORT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Viewport {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

/// `D3D12_RECT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Rect {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// `D3D12_INDEX_BUFFER_VIEW`: the GPU address is title memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) bytes: u32,
    /// DXGI: 57 (16-bit) or 42 (32-bit).
    pub(crate) format: u32,
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) bytes: u32,
    pub(crate) stride: u32,
}

const _: () = assert!(
    size_of::<Viewport>() == 24 && size_of::<IndexView>() == 16 && size_of::<VertexView>() == 16
);

/// A draw or dispatch as the title called it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    /// `DispatchMesh(x, y, z)`.
    Mesh { groups: [u32; 3] },
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`: with a
    /// non-zero `arguments` the group count is in GPU memory there.
    MeshX {
        groups: u32,
        flags: u64,
        arguments: u64,
        payload: u64,
    },
    /// `Dispatch`/`DispatchX`: flags are the console's (threads, not
    /// groups, among them).
    Dispatch { groups: [u32; 3], flags: u32 },
    /// `ExecuteIndirect`: the signature's stride and its one argument's
    /// kind (draw 0, indexed draw 1, dispatch 2, mesh dispatch per the
    /// console's numbering, single-pass dispatch 105), the most commands,
    /// and where the arguments and the count are in title memory (0: no
    /// count buffer; `arguments` 0: not in a buffer).
    Indirect {
        signature: usize,
        stride: u32,
        kind: u32,
        max: u32,
        arguments: u64,
        count: u64,
    },
}

impl Call {
    /// Whether the call uses the compute root arguments.
    pub(crate) fn compute(&self) -> bool {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        match self {
            Call::Dispatch { .. } => true,
            Call::Indirect { kind, .. } => matches!(*kind, DISPATCH | DISPATCH_SINGLE),
            _ => false,
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Call::Draw { .. } => "draw",
            Call::DrawIndexed { .. } => "indexed draw",
            Call::Mesh { .. } | Call::MeshX { arguments: 0, .. } => "mesh dispatch",
            Call::MeshX { .. } => "indirect mesh dispatch",
            Call::Dispatch { .. } => "dispatch",
            Call::Indirect { .. } => "indirect execution",
        }
    }

    pub(crate) const NAMES: [&'static str; 6] = [
        "draw",
        "indexed draw",
        "mesh dispatch",
        "indirect mesh dispatch",
        "dispatch",
        "indirect execution",
    ];

    pub(crate) fn index(&self) -> usize {
        Self::NAMES
            .iter()
            .position(|&n| n == self.name())
            .unwrap_or(0)
    }
}

/// One side of a texture copy.
#[derive(Clone)]
pub(crate) enum CopyEnd {
    /// A subresource of a texture.
    Texture {
        texture: std::sync::Arc<super::textures::HostTexture>,
        subresource: u32,
    },
    /// Linear rows in title memory (a buffer resource's, with the placed
    /// footprint's offset applied): format, size in texels, row pitch.
    Memory {
        address: usize,
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
    },
}

#[derive(Clone)]
pub(crate) struct TextureCopy {
    pub(crate) dst: CopyEnd,
    pub(crate) at: [u32; 3],
    pub(crate) src: CopyEnd,
    /// Left, top, front, right, bottom, back of the source; none: all of it.
    pub(crate) source_box: Option<[u32; 6]>,
}

/// The targets of `OMSetRenderTargets`.
#[derive(Clone, Default)]
pub(crate) struct Targets {
    pub(crate) color: Vec<Option<Target>>,
    pub(crate) depth: Option<Target>,
    /// Views the title named that have no host texture (a format Metal
    /// lacks, a released resource).
    pub(crate) missing: u32,
}

pub(crate) enum Op {
    Pipeline(usize),
    /// The view and sampler heaps bound (`SetDescriptorHeaps`).
    Heaps([usize; 2]),
    Topology(u32),
    /// A run of [`Recording::viewports`].
    Viewports {
        first: u32,
        count: u32,
    },
    /// A run of [`Recording::rects`].
    Scissors {
        first: u32,
        count: u32,
    },
    BlendFactor([f32; 4]),
    StencilRef(u32),
    DepthBounds(f32, f32),
    Table {
        compute: bool,
        slot: u32,
        handle: u64,
    },
    /// A run of [`Recording::words`] written at `offset` of the parameter.
    Constants {
        compute: bool,
        slot: u32,
        offset: u32,
        first: u32,
        count: u32,
    },
    /// A root constant buffer, shader resource or unordered access view.
    View {
        compute: bool,
        slot: u32,
        address: u64,
    },
    IndexBuffer(Option<IndexView>),
    /// A run of [`Recording::vertex_views`] from slot `slot`; `views`
    /// false: the slots are unbound.
    VertexBuffers {
        slot: u32,
        first: u32,
        count: u32,
        views: bool,
    },
    Targets(Box<Targets>),
    /// `rects`: a run of [`Recording::rects`]; none: the whole view.
    ClearColor {
        target: Box<Target>,
        color: [f32; 4],
        rects: (u32, u32),
    },
    /// Flags: 1 depth, 2 stencil.
    ClearDepth {
        target: Box<Target>,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: (u32, u32),
    },
    Call(Call),
    /// Title memory to title memory (`CopyBufferRegion`,
    /// `CopyMemoryToMemoryX`).
    CopyMemory {
        dst: usize,
        src: usize,
        len: usize,
    },
    CopyTexture(Box<TextureCopy>),
    /// `ResolveSubresource`.
    Resolve {
        dst: Box<Target>,
        src: Box<Target>,
    },
    /// A bottom-of-pipe write: stored when the list has run.
    Write {
        address: u64,
        what: Written,
        bytes: usize,
    },
    /// Something recorded that the backend does not run: counted by name.
    Unsupported(&'static str),
    /// The list waits here for a memory value (`crate::list::ValueWait`):
    /// what follows runs when the value is there (`exec::HeldItem`).
    Wait(crate::list::ValueWait),
    /// The title's barrier (`ResourceBarrier`, a barrier on groups, a
    /// pipeline sync): shader writes before it are done before what comes
    /// after reads or writes. The host's serial compute passes order
    /// everything anyway; a concurrent pass (`XH_GPU_CONCURRENT=barriers`)
    /// orders only at these.
    Barrier,
    /// The title's upscaler (FidelityFX's `ffxDispatch` of an upscale,
    /// `metal::ffx`): MetalFX in its place, from and into the title's
    /// resources.
    Upscale(Box<Upscale>),
    /// `XH_GPU_RT=metal`: build/refit a BLAS or TLAS via `XboxBvhBuilder.dll`.
    RtBuild(Box<super::rt_accel::RtBuild>),
    /// `XH_GPU_RT=metal`: copy/compact an acceleration structure.
    RtCopy {
        dst: u64,
        src: u64,
        mode: u32,
    },
}

/// What an upscale dispatch names (`ffxDispatchDescUpscale`): the title's
/// resources (D3D12 resource objects; 0: none) and the frame's parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Upscale {
    pub(crate) color: usize,
    pub(crate) depth: usize,
    pub(crate) motion: usize,
    pub(crate) exposure: usize,
    pub(crate) output: usize,
    /// Sub-pixel jitter of the camera, render pixels.
    pub(crate) jitter: [f32; 2],
    /// Motion vectors times this are render pixels.
    pub(crate) motion_scale: [f32; 2],
    pub(crate) render: [u32; 2],
    pub(crate) upscale: [u32; 2],
    /// Elapsed time since the previous frame, milliseconds (`frameTimeDelta`).
    pub(crate) frame_time_ms: f32,
    pub(crate) pre_exposure: f32,
    pub(crate) reset: bool,
    pub(crate) camera_near: f32,
    pub(crate) camera_far: f32,
    /// Vertical camera field of view, radians (`cameraFovAngleVertical`).
    pub(crate) camera_fov: f32,
    pub(crate) view_space_to_meters: f32,
    /// The dispatch's flags (`FfxApiDispatchFsrUpscaleFlags`).
    pub(crate) flags: u32,
    /// The context's (`FfxApiCreateContextUpscaleFlags`: bit 3 depth inverted, 5 auto exposure).
    pub(crate) context_flags: u32,
}

/// A list's recording since its last reset.
#[derive(Default)]
pub(crate) struct Recording {
    pub(crate) ops: Vec<Op>,
    pub(crate) viewports: Vec<Viewport>,
    pub(crate) rects: Vec<Rect>,
    pub(crate) words: Vec<u32>,
    pub(crate) vertex_views: Vec<VertexView>,
    /// The pipeline the list was created or reset with.
    pub(crate) initial_pipeline: usize,
}

impl Recording {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.ops.clear();
        self.viewports.clear();
        self.rects.clear();
        self.words.clear();
        self.vertex_views.clear();
        self.initial_pipeline = pipeline as usize;
    }

    pub(crate) fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    pub(crate) fn rects(&mut self, rects: &[Rect]) -> (u32, u32) {
        let first = self.rects.len() as u32;
        self.rects.extend_from_slice(rects);
        (first, rects.len() as u32)
    }

    pub(crate) fn viewports(&mut self, viewports: &[Viewport]) {
        let first = self.viewports.len() as u32;
        self.viewports.extend_from_slice(viewports);
        self.ops.push(Op::Viewports {
            first,
            count: viewports.len() as u32,
        });
    }

    pub(crate) fn constants(&mut self, compute: bool, slot: u32, offset: u32, values: &[u32]) {
        let first = self.words.len() as u32;
        self.words.extend_from_slice(values);
        self.ops.push(Op::Constants {
            compute,
            slot,
            offset,
            first,
            count: values.len() as u32,
        });
    }

    pub(crate) fn vertex_buffers(&mut self, slot: u32, views: Option<&[VertexView]>, count: u32) {
        let first = self.vertex_views.len() as u32;
        if let Some(views) = views {
            self.vertex_views.extend_from_slice(views);
        }
        self.ops.push(Op::VertexBuffers {
            slot,
            first,
            count,
            views: views.is_some(),
        });
    }
}

/// A list's recording, in the list (one thread records a list at a time;
/// the lock is for the submission that takes it).
#[derive(Default)]
pub(crate) struct Recorder(Mutex<Recording>);

impl Recorder {
    pub(crate) fn new(pipeline: This) -> Recorder {
        let recorder = Recorder::default();
        recorder.with(|r| r.initial_pipeline = pipeline as usize);
        recorder
    }

    pub(crate) fn with<T>(&self, f: impl FnOnce(&mut Recording) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The recording, for a submission to run: the list keeps its initial
    /// pipeline and nothing else (a list submitted twice without a reset
    /// runs once; shortcut).
    pub(crate) fn take(&self) -> Recording {
        self.with(|r| {
            let pipeline = r.initial_pipeline;
            let taken = std::mem::take(r);
            r.initial_pipeline = pipeline;
            taken
        })
    }
}

/// One root parameter's argument.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) enum RootArgument {
    #[default]
    Unset,
    /// A descriptor table: the handle (an address in a descriptor heap) of
    /// its first descriptor. Views are 32 bytes apart, samplers 16;
    /// `crate::descriptor::view` reads one.
    Table(u64),
    /// A root view: the GPU (title) address of the buffer.
    View(u64),
    /// Root constants, as set so far (dwords).
    Constants(Vec<u32>),
}

/// The arguments of one root signature binding point (graphics or
/// compute), by root parameter index.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct RootArguments(pub(crate) Vec<RootArgument>);

impl RootArguments {
    fn slot(&mut self, slot: u32) -> Option<&mut RootArgument> {
        // A root signature has at most 64 parameters.
        let slot = slot as usize;
        if slot >= 64 {
            return None;
        }
        if self.0.len() <= slot {
            self.0.resize(slot + 1, RootArgument::Unset);
        }
        Some(&mut self.0[slot])
    }

    fn set_constants(&mut self, slot: u32, offset: u32, values: &[u32]) {
        let Some(argument) = self.slot(slot) else {
            return;
        };
        if !matches!(argument, RootArgument::Constants(_)) {
            *argument = RootArgument::Constants(Vec::new());
        }
        if let RootArgument::Constants(words) = argument {
            let (offset, end) = (offset as usize, offset as usize + values.len());
            if end > 256 {
                return;
            }
            if words.len() < end {
                words.resize(end, 0);
            }
            words[offset..end].copy_from_slice(values);
        }
    }
}

/// The draw state of a list at one point of its recording: what the title
/// set through the list's methods, as replayed so far.
#[derive(Clone, Default)]
pub(crate) struct DrawState {
    /// The title pipeline bound (0: none); `crate::pipeline::metal_state`
    /// has its description, root signature layout and shaders.
    pub(crate) pipeline: usize,
    /// The descriptor heaps bound: views, samplers (title objects; 0: none).
    pub(crate) heaps: [usize; 2],
    pub(crate) graphics: RootArguments,
    pub(crate) compute: RootArguments,
    /// `D3D_PRIMITIVE_TOPOLOGY`.
    pub(crate) topology: u32,
    pub(crate) index: Option<IndexView>,
    pub(crate) vertex: Vec<Option<VertexView>>,
    pub(crate) viewports: Vec<Viewport>,
    pub(crate) scissors: Vec<Rect>,
    pub(crate) blend_factor: [f32; 4],
    pub(crate) stencil_ref: u32,
    pub(crate) depth_bounds: Option<(f32, f32)>,
    pub(crate) targets: Targets,
}

impl DrawState {
    pub(crate) fn new(pipeline: usize) -> DrawState {
        DrawState {
            pipeline,
            blend_factor: [1.0; 4],
            ..Default::default()
        }
    }

    /// Applies a state-setting op; false for ops that are not state (the
    /// caller runs those).
    pub(crate) fn apply(&mut self, op: &Op, recording: &Recording) -> bool {
        let run = |first: u32, count: u32, len: usize| {
            let (first, end) = (first as usize, first as usize + count as usize);
            (end <= len).then_some(first..end)
        };
        match op {
            Op::Pipeline(p) => self.pipeline = *p,
            Op::Heaps(h) => self.heaps = *h,
            Op::Topology(t) => self.topology = *t,
            Op::Viewports { first, count } => {
                self.viewports.clear();
                if let Some(r) = run(*first, *count, recording.viewports.len()) {
                    self.viewports.extend_from_slice(&recording.viewports[r]);
                }
            }
            Op::Scissors { first, count } => {
                self.scissors.clear();
                if let Some(r) = run(*first, *count, recording.rects.len()) {
                    self.scissors.extend_from_slice(&recording.rects[r]);
                }
            }
            Op::BlendFactor(f) => self.blend_factor = *f,
            Op::StencilRef(r) => self.stencil_ref = *r,
            Op::DepthBounds(min, max) => self.depth_bounds = Some((*min, *max)),
            Op::Table {
                compute,
                slot,
                handle,
            } => {
                let root = if *compute {
                    &mut self.compute
                } else {
                    &mut self.graphics
                };
                if let Some(argument) = root.slot(*slot) {
                    *argument = RootArgument::Table(*handle);
                }
            }
            Op::View {
                compute,
                slot,
                address,
            } => {
                let root = if *compute {
                    &mut self.compute
                } else {
                    &mut self.graphics
                };
                if let Some(argument) = root.slot(*slot) {
                    *argument = RootArgument::View(*address);
                }
            }
            Op::Constants {
                compute,
                slot,
                offset,
                first,
                count,
            } => {
                if let Some(r) = run(*first, *count, recording.words.len()) {
                    let root = if *compute {
                        &mut self.compute
                    } else {
                        &mut self.graphics
                    };
                    root.set_constants(*slot, *offset, &recording.words[r]);
                }
            }
            Op::IndexBuffer(view) => self.index = *view,
            Op::VertexBuffers {
                slot,
                first,
                count,
                views,
            } => {
                let (slot, count) = (*slot as usize, *count as usize);
                if slot + count > 32 {
                    return true;
                }
                if self.vertex.len() < slot + count {
                    self.vertex.resize(slot + count, None);
                }
                let given = if *views {
                    run(*first, count as u32, recording.vertex_views.len())
                } else {
                    None
                };
                for i in 0..count {
                    self.vertex[slot + i] =
                        given.as_ref().map(|r| recording.vertex_views[r.start + i]);
                }
            }
            Op::Targets(targets) => self.targets = (**targets).clone(),
            _ => return false,
        }
        true
    }
}

/// A draw record: one draw or dispatch and the whole state it runs with.
/// This is what the shader pass turns into Metal draws.
pub(crate) struct DrawCall<'a> {
    pub(crate) call: Call,
    pub(crate) state: &'a DrawState,
}

impl DrawCall<'_> {
    /// The root arguments the call's shaders read.
    pub(crate) fn root(&self) -> &RootArguments {
        if self.call.compute() {
            &self.state.compute
        } else {
            &self.state.graphics
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_rebuilds_the_state_each_call_sees() {
        let mut r = Recording::default();
        r.reset(0x1000 as This);
        r.push(Op::Heaps([0xaa, 0xbb]));
        r.push(Op::Topology(4));
        r.viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 1600.0,
            height: 900.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        let (first, count) = r.rects(&[Rect {
            left: 0,
            top: 0,
            right: 1600,
            bottom: 900,
        }]);
        r.push(Op::Scissors { first, count });
        r.push(Op::Table {
            compute: false,
            slot: 2,
            handle: 0x7000,
        });
        r.constants(false, 0, 1, &[7, 8]);
        r.constants(false, 0, 0, &[6]);
        r.push(Op::View {
            compute: true,
            slot: 1,
            address: 0x9000,
        });
        r.vertex_buffers(
            1,
            Some(&[VertexView {
                address: 0x5000,
                bytes: 64,
                stride: 16,
            }]),
            1,
        );
        r.push(Op::IndexBuffer(Some(IndexView {
            address: 0x6000,
            bytes: 12,
            format: 57,
        })));
        r.push(Op::Call(Call::DrawIndexed {
            indices: 6,
            instances: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        }));
        r.push(Op::Pipeline(0x2000));
        r.vertex_buffers(1, None, 1);
        r.push(Op::Call(Call::Dispatch {
            groups: [8, 8, 1],
            flags: 0,
        }));

        let mut state = DrawState::new(r.initial_pipeline);
        let mut calls = Vec::new();
        for op in &r.ops {
            if state.apply(op, &r) {
                continue;
            }
            if let Op::Call(call) = op {
                let record = DrawCall {
                    call: *call,
                    state: &state,
                };
                calls.push((
                    record.call,
                    record.state.pipeline,
                    record.root().clone(),
                    record.state.vertex.clone(),
                ));
            }
        }
        assert_eq!(calls.len(), 2);
        let (call, pipeline, root, vertex) = &calls[0];
        assert_eq!((call.name(), *pipeline), ("indexed draw", 0x1000));
        assert_eq!(
            root.0,
            [
                RootArgument::Constants(vec![6, 7, 8]),
                RootArgument::Unset,
                RootArgument::Table(0x7000)
            ]
        );
        assert_eq!(
            vertex[1],
            Some(VertexView {
                address: 0x5000,
                bytes: 64,
                stride: 16
            })
        );
        let (call, pipeline, root, vertex) = &calls[1];
        assert_eq!(
            (call.name(), *pipeline, call.compute()),
            ("dispatch", 0x2000, true)
        );
        assert_eq!(root.0, [RootArgument::Unset, RootArgument::View(0x9000)]);
        assert_eq!(vertex[1], None);
        assert_eq!(state.heaps, [0xaa, 0xbb]);
        assert_eq!(
            (
                state.topology,
                state.viewports.len(),
                state.scissors[0].right
            ),
            (4, 1, 1600)
        );
        assert_eq!(state.index.unwrap().format, 57);
    }

    #[test]
    fn a_taken_recording_leaves_the_list_its_pipeline() {
        let recorder = Recorder::new(0x1000 as This);
        recorder.with(|r| r.push(Op::Topology(4)));
        let taken = recorder.take();
        assert_eq!((taken.ops.len(), taken.initial_pipeline), (1, 0x1000));
        let again = recorder.take();
        assert_eq!((again.ops.len(), again.initial_pipeline), (0, 0x1000));
    }

    #[test]
    fn calls_are_named_and_out_of_range_slots_ignored() {
        for (i, name) in Call::NAMES.iter().enumerate() {
            let call = match i {
                0 => Call::Draw {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                1 => Call::DrawIndexed {
                    indices: 3,
                    instances: 1,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                },
                2 => Call::Mesh { groups: [1, 1, 1] },
                3 => Call::MeshX {
                    groups: 0,
                    flags: 0,
                    arguments: 0x10,
                    payload: 0,
                },
                4 => Call::Dispatch {
                    groups: [1, 1, 1],
                    flags: 0,
                },
                _ => Call::Indirect {
                    signature: 0,
                    stride: 12,
                    kind: 105,
                    max: 1,
                    arguments: 0x10,
                    count: 0,
                },
            };
            assert_eq!((call.name(), call.index()), (*name, i));
        }
        assert!(
            Call::Indirect {
                signature: 0,
                stride: 12,
                kind: 105,
                max: 1,
                arguments: 0,
                count: 0
            }
            .compute()
        );
        assert!(
            !Call::Indirect {
                signature: 0,
                stride: 20,
                kind: 1,
                max: 1,
                arguments: 0,
                count: 0
            }
            .compute()
        );
        let mut state = DrawState::new(0);
        let r = Recording::default();
        assert!(state.apply(
            &Op::Table {
                compute: false,
                slot: 4000,
                handle: 1
            },
            &r
        ));
        assert!(state.graphics.0.is_empty());
        assert!(!state.apply(&Op::Unsupported("x"), &r));
    }
}
