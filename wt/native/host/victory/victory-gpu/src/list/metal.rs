//! The title's draw state and draws as the Metal backend records them
//! (xhost; the list module's `state` on macOS). Each method copies what its
//! pointer arguments name and appends one op to the list's recording
//! (`crate::metal::record`); with the backend off (`XH_GPU=null`) nothing
//! is recorded and draws are only counted, as in the "no host backend"
//! mode.

use super::{This, count_dispatch, count_draw, rec};
use crate::metal::record::{Call, IndexView, Op, Rect, Targets, VertexView, Viewport};

/// `count` items at `items`, or none.
pub(super) fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items, count as usize) }
}

#[xh_guest::guest]
pub(super) extern "win64" fn topology(this: This, topology: u32) {
    rec(this, |_, r| r.push(Op::Topology(topology)));
}
#[xh_guest::guest]
pub(super) extern "win64" fn viewports(this: This, count: u32, viewports: *const Viewport) {
    rec(this, |_, r| r.viewports(items(viewports, count.min(16))));
}
#[xh_guest::guest]
pub(super) extern "win64" fn scissors(this: This, count: u32, rects: *const Rect) {
    rec(this, |_, r| {
        let (first, count) = r.rects(items(rects, count.min(16)));
        r.push(Op::Scissors { first, count });
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: the title passes four floats or null (null: all ones).
    let factor = unsafe { factor.as_ref() }.copied().unwrap_or([1.0; 4]);
    rec(this, |_, r| r.push(Op::BlendFactor(factor)));
}
#[xh_guest::guest]
pub(super) extern "win64" fn stencil_ref(this: This, reference: u32) {
    rec(this, |_, r| r.push(Op::StencilRef(reference)));
}
#[xh_guest::guest]
pub(super) extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
    rec(this, |_, r| r.push(Op::DepthBounds(min, max)));
}
/// `SetDescriptorHeaps(count, heaps)`: at most one of views and one of
/// samplers.
#[xh_guest::guest]
pub(super) extern "win64" fn heaps(this: This, count: u32, heaps: *const This) {
    rec(this, |_, r| {
        let mut bound = [0usize; 2];
        for &heap in items(heaps, count.min(2)) {
            if !heap.is_null() {
                bound[usize::from(crate::descriptor::heap(heap).samplers())] = heap as usize;
            }
        }
        r.push(Op::Heaps(bound));
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn compute_table(this: This, slot: u32, handle: u64) {
    rec(this, |_, r| {
        r.push(Op::Table {
            compute: true,
            slot,
            handle,
        })
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn graphics_table(this: This, slot: u32, handle: u64) {
    rec(this, |_, r| {
        r.push(Op::Table {
            compute: false,
            slot,
            handle,
        })
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    rec(this, |_, r| r.constants(true, slot, offset, &[value]));
}
#[xh_guest::guest]
pub(super) extern "win64" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    rec(this, |_, r| r.constants(false, slot, offset, &[value]));
}
#[xh_guest::guest]
pub(super) extern "win64" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    rec(this, |_, r| {
        r.constants(true, slot, offset, items(values, count.min(256)))
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    rec(this, |_, r| {
        r.constants(false, slot, offset, items(values, count.min(256)))
    });
}
/// Root constant buffer, shader resource and unordered access views.
#[xh_guest::guest]
pub(super) extern "win64" fn compute_view(this: This, slot: u32, address: u64) {
    rec(this, |_, r| {
        r.push(Op::View {
            compute: true,
            slot,
            address,
        })
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn graphics_view(this: This, slot: u32, address: u64) {
    rec(this, |_, r| {
        r.push(Op::View {
            compute: false,
            slot,
            address,
        })
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    let view = unsafe { view.as_ref() }.copied();
    rec(this, |_, r| r.push(Op::IndexBuffer(view)));
}
#[xh_guest::guest]
pub(super) extern "win64" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    views: *const VertexView,
) {
    rec(this, |_, r| {
        let count = count.min(32);
        r.vertex_buffers(
            start,
            (!views.is_null()).then(|| items(views, count)),
            count,
        );
    });
}
/// `(count, handles, one range, depth)`: with one range, the handles
/// follow the first at the render target view size (128 bytes). The views
/// are read now, as D3D12 reads them at the call.
#[xh_guest::guest]
pub(super) extern "win64" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    rec(this, |host, r| {
        let count = count.min(8);
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        let mut targets = Targets::default();
        for handle in handles {
            let target = crate::descriptor::rtv_record(handle)
                .and_then(|record| crate::metal::textures::target(host, &record, false));
            targets.missing += u32::from(handle != 0 && target.is_none());
            targets.color.push(target);
        }
        targets.depth = crate::descriptor::dsv_record(depth)
            .and_then(|record| crate::metal::textures::target(host, &record, true));
        targets.missing += u32::from(depth != 0 && targets.depth.is_none());
        r.push(Op::Targets(Box::new(targets)));
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    count_draw();
    rec(this, |_, r| {
        r.push(Op::Call(Call::Draw {
            vertices,
            instances,
            first_vertex,
            first_instance,
        }))
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    count_draw();
    rec(this, |_, r| {
        r.push(Op::Call(Call::DrawIndexed {
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        }))
    });
}
#[xh_guest::guest]
pub(super) extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    count_dispatch();
    rec(this, |_, r| {
        r.push(Op::Call(Call::Dispatch {
            groups: [x, y, z],
            flags: 0,
        }))
    });
}
/// `DispatchMesh(x, y, z)` (the PC method of List6).
#[xh_guest::guest]
pub(super) extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    count_draw();
    rec(this, |_, r| {
        r.push(Op::Call(Call::Mesh { groups: [x, y, z] }))
    });
}
/// `DispatchMeshX(x, flags, indirect arguments, payload)`.
#[xh_guest::guest]
pub(super) extern "win64" fn dispatch_mesh_x(
    this: This,
    x: u32,
    flags: u64,
    indirect: u64,
    payload: u64,
) {
    count_draw();
    rec(this, |_, r| {
        r.push(Op::Call(Call::MeshX {
            groups: x,
            flags,
            arguments: indirect,
            payload,
        }))
    });
}
