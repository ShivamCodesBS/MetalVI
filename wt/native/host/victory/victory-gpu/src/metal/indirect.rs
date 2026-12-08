//! Indirect records, bounded.
//!
//! An indirect execution's record lies in title memory, and as often as not
//! a dispatch earlier in the same submission writes it. A slot the title's
//! program did not fill holds all ones; run as it stands such a record is a
//! dispatch the GPU does not come back from. So every record is bounded
//! before it runs ([`bound`]: the Windows half's rules), and there are two
//! places to do that:
//!
//! * **on the CPU**, when nothing the GPU was given since the last wait can
//!   have written it: read, bounded, and what draws nothing left out;
//! * **on the GPU**, when something may have: a compute kernel of the
//!   backend's own ([`KERNEL`], the same rules) copies each record, bounded,
//!   into a slot of a scratch buffer, encoded after the passes that write
//!   the records and before the pass that runs them, and the indirect call
//!   reads the slot. Nothing waits. The title's buffers are not touched.
//!   Before this the command buffer was committed and waited for at every
//!   such execution (some 125 times a world frame).
//!
//! A kernel cannot be dispatched inside a render pass: at the first draw
//! after something that writes memory, the ops up to the next such thing are
//! looked through and every indirect draw among them gets its slot in one
//! dispatch ([`Run::clamp_ahead`]). An indirect dispatch gets its own just
//! before it, in the same compute pass.
//!
//! When the command buffers have run, the slots are read back: each holds
//! what became of its record, and they are counted as the CPU's side counts
//! them (records, empty, outside what the API allows).
//!
//! `XH_GPU_INDIRECT=cpu`: every record is read on the CPU, after a wait
//! where something may have written it (as before). `XH_GPU_INDIRECT=gpu`:
//! Metal's indirect calls on the title's own buffers, unbounded (an aid).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLResourceUsage, MTLSize,
};

use super::exec::Run;
use super::record::{Call, IndexView, Op, Recording};
use super::stats::{C, add};
use super::{Buffer, Host, Shared};

/// The one argument of an indirect execution's signature
/// (`D3D12_INDIRECT_ARGUMENT_TYPE`; 105 is the console's single-pass
/// dispatch, run as a plain one).
pub(crate) const DRAW: u32 = 0;
pub(crate) const INDEXED: u32 = 1;
pub(crate) const DISPATCH: u32 = 2;
pub(crate) const MESH: u32 = 10;
pub(crate) const DISPATCH_SINGLE: u32 = 105;

/// What became of a record (the low byte of a slot's status word).
pub(crate) const EMPTY: u32 = 0;
pub(crate) const VALID: u32 = 1;
pub(crate) const INVALID: u32 = 2;
/// A mesh record with groups along y or z: run along x (counted).
pub(crate) const NOT_ALONG_X: u32 = 0x100;
/// A draw record of more than 2^26 vertex instances: instances cut (counted).
pub(crate) const INSTANCES_CLAMPED: u32 = 0x200;

/// The words of a record of `kind`.
pub(crate) fn words(kind: u32) -> usize {
    match kind {
        DRAW => 4,
        INDEXED => 5,
        _ => 3,
    }
}

/// A record as it may run, and what became of it. `indices`: how many
/// indices the bound index buffer holds (indexed draws).
///
/// The bounds are those of the Windows half's clamp (VIctory
/// `crates/victory-gpu/src/indirect.rs`): a draw record of 2^23 vertices
/// an instance or more, a mesh record of more than 65535 groups, a dispatch
/// of more than 2^20 groups are slots the title has not filled (it leaves
/// all ones in them); an indexed draw past its index buffer is refused;
/// instances are cut to 2^26 vertex instances a record. Mesh dispatches are
/// the console's: along x. A record that draws nothing, or is refused,
/// comes back as zeros.
pub(crate) fn bound(kind: u32, mut r: [u32; 5], indices: u64) -> ([u32; 5], u32) {
    for word in r.iter_mut().skip(words(kind)) {
        *word = 0;
    }
    let (nothing, valid) = match kind {
        DRAW => (r[0] == 0 || r[1] == 0, r[0] < 1 << 23),
        INDEXED => (
            r[0] == 0 || r[1] == 0,
            r[0] < 1 << 23 && u64::from(r[2]) + u64::from(r[0]) <= indices,
        ),
        MESH => (r[..3].contains(&0), r[0] <= 65535),
        _ => (
            r[..3].contains(&0),
            r[..3].iter().all(|&n| n <= 65535)
                && r[..3].iter().map(|&n| u64::from(n)).product::<u64>() <= 1 << 20,
        ),
    };
    if nothing {
        return ([0; 5], EMPTY);
    }
    if !valid {
        return ([0; 5], INVALID);
    }
    let mut status = VALID;
    if kind == MESH && (r[1] != 1 || r[2] != 1) {
        status |= NOT_ALONG_X;
        (r[1], r[2]) = (1, 1);
    }
    if matches!(kind, DRAW | INDEXED) && u64::from(r[0]) * u64::from(r[1]) > 1 << 26 {
        status |= INSTANCES_CLAMPED;
        r[1] = (1 << 26) / r[0];
    }
    (r, status)
}

/// How indirect records are bounded.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// On the GPU where the GPU may have written them, else on the CPU.
    Clamp,
    /// On the CPU always, after a wait where the GPU may have written them.
    Cpu,
    /// Not at all: Metal's indirect calls on the title's buffers.
    Unbounded,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_INDIRECT").as_deref() {
        Ok("cpu") => Mode::Cpu,
        Ok("gpu") => Mode::Unbounded,
        _ => Mode::Clamp,
    })
}

/// Bytes of a job and of a slot.
const JOB: usize = 16;
pub(crate) const SLOT: usize = 32;
/// Jobs (and slots) of a chunk.
const CHUNK: usize = 4096;

/// `XH_GPU_CLAMP_BATCH=0`: disable lookahead batching of consecutive indirect
/// compute clamp dispatches (on by default).
pub(crate) fn clamp_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_CLAMP_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// The kernel: job `i` of the table at buffer 0 names a record by its GPU
/// address, its kind and the index count; slot `i` of buffer 1 gets the
/// record bounded (five words), its status, and the record's first two
/// words as they were read (for the log).
const KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct XhJob {
    const device uint *source;
    uint kind;
    uint indices;
};

kernel void xh_bound_records(const device XhJob *jobs [[buffer(0)]], device uint *slots [[buffer(1)]], uint id [[thread_position_in_grid]]) {
    XhJob job = jobs[id];
    uint count = job.kind == 0 ? 4 : (job.kind == 1 ? 5 : 3);
    uint r[5] = {0, 0, 0, 0, 0};
    for (uint w = 0; w < count; w++) {
        r[w] = job.source[w];
    }
    uint first = r[0], second = r[1];
    bool nothing, valid;
    if (job.kind == 0) {
        nothing = r[0] == 0 || r[1] == 0;
        valid = r[0] < (1u << 23);
    } else if (job.kind == 1) {
        nothing = r[0] == 0 || r[1] == 0;
        valid = r[0] < (1u << 23) && ulong(r[2]) + ulong(r[0]) <= ulong(job.indices);
    } else if (job.kind == 10) {
        nothing = r[0] == 0 || r[1] == 0 || r[2] == 0;
        valid = r[0] <= 65535;
    } else {
        nothing = r[0] == 0 || r[1] == 0 || r[2] == 0;
        valid = r[0] <= 65535 && r[1] <= 65535 && r[2] <= 65535 && ulong(r[0]) * ulong(r[1]) * ulong(r[2]) <= (1ul << 20);
    }
    uint status = nothing ? 0 : (valid ? 1 : 2);
    if (status == 1) {
        if (job.kind == 10 && (r[1] != 1 || r[2] != 1)) {
            status |= 0x100;
            r[1] = 1;
            r[2] = 1;
        }
        if (job.kind <= 1 && ulong(r[0]) * ulong(r[1]) > (1ul << 26)) {
            status |= 0x200;
            r[1] = (1u << 26) / r[0];
        }
    } else {
        for (uint w = 0; w < 5; w++) {
            r[w] = 0;
        }
    }
    device uint *slot = slots + id * 8;
    for (uint w = 0; w < 5; w++) {
        slot[w] = r[w];
    }
    slot[5] = status;
    slot[6] = first;
    slot[7] = second;
}
"#;

struct Kernel(Retained<ProtocolObject<dyn MTLComputePipelineState>>);
// SAFETY: pipeline states are immutable and free-threaded.
unsafe impl Send for Kernel {}
// SAFETY: as above.
unsafe impl Sync for Kernel {}

fn kernel(host: &Host) -> Option<&'static Kernel> {
    static KERNEL_STATE: OnceLock<Option<Kernel>> = OnceLock::new();
    KERNEL_STATE
        .get_or_init(|| {
            let library = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(KERNEL), None)
                .map_err(|e| {
                    tracing::error!(error = %e.localizedDescription(), "the kernel that bounds indirect records does not compile: records are read on the CPU");
                    #[cfg(test)]
                    eprintln!("{}", e.localizedDescription());
                })
                .ok()?;
            let function = library.newFunctionWithName(&NSString::from_str("xh_bound_records"))?;
            let state = host
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no pipeline state for the kernel that bounds indirect records: records are read on the CPU"))
                .ok()?;
            Some(Kernel(state))
        })
        .as_ref()
}

/// The kernel of [`Run::edit_words`]: each word of a run of title memory
/// loses the bits of one mask, or, where it has any bit of `which`, those
/// of another, and gains the bits of `set`.
const WORDS_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct XhEdit {
    uint clear;
    uint which;
    uint which_clear;
    uint set;
};

kernel void xh_edit_words(device uint *words [[buffer(0)]], constant XhEdit &edit [[buffer(1)]], uint id [[thread_position_in_grid]]) {
    uint word = words[id];
    uint to = ((word & edit.which) != 0 ? (word & ~edit.which_clear) : (word & ~edit.clear)) | edit.set;
    if (to != word) {
        words[id] = to;
    }
}
"#;

fn words_kernel(host: &Host) -> Option<&'static Kernel> {
    static STATE: OnceLock<Option<Kernel>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            let library = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(WORDS_KERNEL), None)
                .map_err(|e| tracing::error!(error = %e.localizedDescription(), "the kernel that edits words of title memory does not compile: they are edited on the CPU"))
                .ok()?;
            let function = library.newFunctionWithName(&NSString::from_str("xh_edit_words"))?;
            let state = host
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no pipeline state for the kernel that edits words of title memory: they are edited on the CPU"))
                .ok()?;
            Some(Kernel(state))
        })
        .as_ref()
}

/// Maximum per-vertex input elements supported in one slot by
/// [`RECT_EXPAND_KERNEL`] (D3D12 allows at most 32 elements in an input layout).
const RECT_MAX_ELEMS: usize = 32;

/// Maximum scratch vertex buffer bytes per slot for GPU-side indirect
/// indexed rectangle expansion before falling back to reading the exact
/// index count on the CPU (e.g. when a huge shared index buffer is bound).
pub(crate) const MAX_RECT_SCRATCH_BYTES: u64 = 16 << 20;

/// Component count and format kind for [`RECT_EXPAND_KERNEL`], matching
/// `crate::primitive::expand_rects` (`0=F32, 1=F16, 2=Unorm16, 3=Unorm8,
/// 4=Snorm16, 5=Snorm8`).
pub(crate) fn rect_elem_format(format: u32) -> Option<(u32, u32)> {
    Some(match format {
        2 => (4, 0),
        6 => (3, 0),
        16 => (2, 0),
        41 => (1, 0),
        10 => (4, 1),
        34 => (2, 1),
        54 => (1, 1),
        11 => (4, 2),
        35 => (2, 2),
        56 => (1, 2),
        28 | 29 | 87 | 91 => (4, 3),
        49 => (2, 3),
        61 => (1, 3),
        13 => (4, 4),
        37 => (2, 4),
        58 => (1, 4),
        31 => (4, 5),
        51 => (2, 5),
        63 => (1, 5),
        _ => return None,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RectElem {
    pub(crate) offset: u32,
    pub(crate) kind: u32,
    pub(crate) comps: u32,
    pub(crate) pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RectExpandParams {
    in_args_stride_words: u32,
    commands: u32,
    max_rects: u32,
    total_indices: u32,
    index_is_u16: u32,
    stride: u32,
    src_vb_bytes: u32,
    elem_count: u32,
    has_pos: u32,
    pos_stride: u32,
    pos_vb_bytes: u32,
    pos_offset: u32,
    pos_kind: u32,
    write_args: u32,
    pad0: u32,
    pad1: u32,
    elems: [RectElem; RECT_MAX_ELEMS],
}

/// Expands indexed rectangle lists (`RECTLIST`, 3 indices per rectangle) on
/// the GPU into 6 non-indexed triangle-list vertices per rectangle, computing
/// the fourth corner linearly and detecting which of the three vertices is the
/// right-angle corner from `POSITION.xy` (matching `victory-shader/src/emit/rect.rs`:
/// corner 0 -> `(v0,v1,v3),(v0,v3,v2)`, corner 1 -> `(v0,v1,v2),(v0,v2,v3)`,
/// corner 2 -> `(v0,v1,v2),(v0,v3,v1)`). Also rewrites 5-word indirect
/// indexed draw records into 4-word `MTLDrawPrimitivesIndirectArguments`.
const RECT_EXPAND_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct XhRectElem {
    uint offset;
    uint kind;
    uint comps;
    uint pad;
};

struct XhRectExpandParams {
    uint in_args_stride_words;
    uint commands;
    uint max_rects;
    uint total_indices;
    uint index_is_u16;
    uint stride;
    uint src_vb_bytes;
    uint elem_count;
    uint has_pos;
    uint pos_stride;
    uint pos_vb_bytes;
    uint pos_offset;
    uint pos_kind;
    uint write_args;
    uint pad0;
    uint pad1;
    XhRectElem elems[32];
};

static inline uint xh_read_u16(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

static inline uint xh_read_u32(const device uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

static inline void xh_write_u16(device uchar *p, uint v) {
    p[0] = uchar(v & 0xffu);
    p[1] = uchar((v >> 8) & 0xffu);
}

static inline void xh_write_u32(device uchar *p, uint v) {
    p[0] = uchar(v & 0xffu);
    p[1] = uchar((v >> 8) & 0xffu);
    p[2] = uchar((v >> 16) & 0xffu);
    p[3] = uchar((v >> 24) & 0xffu);
}

static inline uint xh_kind_bytes(uint kind) {
    return (kind == 0u) ? 4u : ((kind == 3u || kind == 5u) ? 1u : 2u);
}

static inline float xh_read_comp(const device uchar *base, uint offset, uint kind, uint c) {
    const device uchar *p = base + offset + c * xh_kind_bytes(kind);
    switch (kind) {
        case 0u: return as_type<float>(xh_read_u32(p));
        case 1u: return float(as_type<half>(ushort(xh_read_u16(p))));
        case 2u: return float(xh_read_u16(p)) / 65535.0f;
        case 3u: return float(p[0]) / 255.0f;
        case 4u: return max(float(short(xh_read_u16(p))) / 32767.0f, -1.0f);
        case 5u: return max(float(char(p[0])) / 127.0f, -1.0f);
        default: return 0.0f;
    }
}

static inline void xh_write_comp(device uchar *base, uint offset, uint kind, uint c, float v) {
    device uchar *p = base + offset + c * xh_kind_bytes(kind);
    switch (kind) {
        case 0u: xh_write_u32(p, as_type<uint>(v)); break;
        case 1u: xh_write_u16(p, uint(as_type<ushort>(half(v)))); break;
        case 2u: xh_write_u16(p, uint(ushort(round(clamp(v, 0.0f, 1.0f) * 65535.0f)))); break;
        case 3u: p[0] = uchar(round(clamp(v, 0.0f, 1.0f) * 255.0f)); break;
        case 4u: xh_write_u16(p, uint(ushort(short(round(clamp(v, -1.0f, 1.0f) * 32767.0f))))); break;
        case 5u: p[0] = uchar(char(round(clamp(v, -1.0f, 1.0f) * 127.0f))); break;
        default: break;
    }
}

static inline void xh_copy_vert(device uchar *dst, const device uchar *src, uint stride) {
    for (uint b = 0u; b < stride; b++) {
        dst[b] = src[b];
    }
}

static inline void xh_copy_vert_dev(device uchar *dst, device uchar *src, uint stride) {
    for (uint b = 0u; b < stride; b++) {
        dst[b] = src[b];
    }
}

static inline uint xh_read_index(const device uchar *idx_buf, uint pos, uint total_indices, uint is_u16) {
    if (pos >= total_indices) {
        return 0u;
    }
    return is_u16 != 0u ? xh_read_u16(idx_buf + ulong(pos) * 2ul) : xh_read_u32(idx_buf + ulong(pos) * 4ul);
}

static inline uint xh_clamp_vi(uint raw_idx, int base_vertex, uint vcount) {
    long vi = long(raw_idx) + long(base_vertex);
    if (vi < 0l || ulong(vi) >= ulong(vcount)) {
        return 0u;
    }
    return uint(vi);
}

static inline bool xh_same(float a, float b) {
    return fabs(a - b) <= 1e-5f;
}

static inline uint xh_detect_corner(
    const device uchar *pos_vb,
    uint pos_stride,
    uint pos_vcount,
    uint pos_offset,
    uint pos_kind,
    uint i0,
    uint i1,
    uint i2,
    int base_vertex)
{
    uint eb = xh_kind_bytes(pos_kind);
    if (pos_offset + 2u * eb > pos_stride) {
        return 1u;
    }
    const device uchar *p0 = pos_vb + ulong(xh_clamp_vi(i0, base_vertex, pos_vcount)) * ulong(pos_stride);
    const device uchar *p1 = pos_vb + ulong(xh_clamp_vi(i1, base_vertex, pos_vcount)) * ulong(pos_stride);
    const device uchar *p2 = pos_vb + ulong(xh_clamp_vi(i2, base_vertex, pos_vcount)) * ulong(pos_stride);
    float x0 = xh_read_comp(p0, pos_offset, pos_kind, 0u);
    float y0 = xh_read_comp(p0, pos_offset, pos_kind, 1u);
    float x1 = xh_read_comp(p1, pos_offset, pos_kind, 0u);
    float y1 = xh_read_comp(p1, pos_offset, pos_kind, 1u);
    float x2 = xh_read_comp(p2, pos_offset, pos_kind, 0u);
    float y2 = xh_read_comp(p2, pos_offset, pos_kind, 1u);
    bool distinct = !(xh_same(x0, x1) && xh_same(y0, y1))
                 && !(xh_same(x0, x2) && xh_same(y0, y2))
                 && !(xh_same(x1, x2) && xh_same(y1, y2));
    if (distinct) {
        if ((xh_same(x0, x1) && xh_same(y0, y2)) || (xh_same(x0, x2) && xh_same(y0, y1))) {
            return 0u;
        }
        if ((xh_same(x1, x0) && xh_same(y1, y2)) || (xh_same(x1, x2) && xh_same(y1, y0))) {
            return 1u;
        }
        if ((xh_same(x2, x0) && xh_same(y2, y1)) || (xh_same(x2, x1) && xh_same(y2, y0))) {
            return 2u;
        }
    }
    return 1u;
}

kernel void xh_expand_indexed_rects(
    constant XhRectExpandParams &p [[buffer(0)]],
    const device uint *in_args [[buffer(1)]],
    const device uchar *index_buf [[buffer(2)]],
    const device uchar *src_vb [[buffer(3)]],
    const device uchar *pos_vb [[buffer(4)]],
    device uchar *dst_vb [[buffer(5)]],
    device uint *out_args [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint rect = tid.x;
    uint cmd = tid.y;
    if (cmd >= p.commands || rect >= p.max_rects) {
        return;
    }
    const device uint *rec = in_args + ulong(cmd) * ulong(p.in_args_stride_words);
    uint index_count = rec[0];
    uint instance_count = rec[1];
    uint first_index = rec[2];
    int base_vertex = int(rec[3]);
    uint first_instance = rec[4];
    uint rects = min(index_count / 3u, p.max_rects);
    if (rect == 0u && p.write_args != 0u) {
        device uint *out = out_args + ulong(cmd) * 4ul;
        if (rects == 0u || instance_count == 0u) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
            out[3] = 0u;
        } else {
            out[0] = rects * 6u;
            out[1] = instance_count;
            out[2] = cmd * p.max_rects * 6u;
            out[3] = first_instance;
        }
    }
    if (rect >= rects || instance_count == 0u || p.stride == 0u) {
        return;
    }
    uint vcount = p.src_vb_bytes / p.stride;
    if (vcount == 0u) {
        return;
    }
    uint i0 = xh_read_index(index_buf, first_index + rect * 3u + 0u, p.total_indices, p.index_is_u16);
    uint i1 = xh_read_index(index_buf, first_index + rect * 3u + 1u, p.total_indices, p.index_is_u16);
    uint i2 = xh_read_index(index_buf, first_index + rect * 3u + 2u, p.total_indices, p.index_is_u16);
    uint corner = 1u;
    if (p.has_pos != 0u && p.pos_stride != 0u) {
        uint pos_vcount = p.pos_vb_bytes / p.pos_stride;
        if (pos_vcount != 0u) {
            corner = xh_detect_corner(pos_vb, p.pos_stride, pos_vcount, p.pos_offset, p.pos_kind, i0, i1, i2, base_vertex);
        }
    }
    const device uchar *v0 = src_vb + ulong(xh_clamp_vi(i0, base_vertex, vcount)) * ulong(p.stride);
    const device uchar *v1 = src_vb + ulong(xh_clamp_vi(i1, base_vertex, vcount)) * ulong(p.stride);
    const device uchar *v2 = src_vb + ulong(xh_clamp_vi(i2, base_vertex, vcount)) * ulong(p.stride);
    device uchar *out_base = dst_vb + (ulong(cmd) * ulong(p.max_rects) + ulong(rect)) * 6ul * ulong(p.stride);
    device uchar *fourth;
    const device uchar *va;
    const device uchar *vb;
    const device uchar *vc;
    if (corner == 0u) {
        xh_copy_vert(out_base + 0ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 1ul * ulong(p.stride), v1, p.stride);
        xh_copy_vert(out_base + 3ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 5ul * ulong(p.stride), v2, p.stride);
        fourth = out_base + 2ul * ulong(p.stride);
        va = v1;
        vb = v2;
        vc = v0;
    } else if (corner == 2u) {
        xh_copy_vert(out_base + 0ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 1ul * ulong(p.stride), v1, p.stride);
        xh_copy_vert(out_base + 2ul * ulong(p.stride), v2, p.stride);
        xh_copy_vert(out_base + 3ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 5ul * ulong(p.stride), v1, p.stride);
        fourth = out_base + 4ul * ulong(p.stride);
        va = v0;
        vb = v1;
        vc = v2;
    } else {
        xh_copy_vert(out_base + 0ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 1ul * ulong(p.stride), v1, p.stride);
        xh_copy_vert(out_base + 2ul * ulong(p.stride), v2, p.stride);
        xh_copy_vert(out_base + 3ul * ulong(p.stride), v0, p.stride);
        xh_copy_vert(out_base + 4ul * ulong(p.stride), v2, p.stride);
        fourth = out_base + 5ul * ulong(p.stride);
        va = v0;
        vb = v2;
        vc = v1;
    }
    xh_copy_vert(fourth, v0, p.stride);
    for (uint e = 0u; e < p.elem_count; e++) {
        uint off = p.elems[e].offset;
        uint kind = p.elems[e].kind;
        uint comps = p.elems[e].comps;
        uint eb = xh_kind_bytes(kind);
        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;
        uint n = min(comps, inside);
        for (uint c = 0u; c < n; c++) {
            float val = xh_read_comp(va, off, kind, c) + xh_read_comp(vb, off, kind, c) - xh_read_comp(vc, off, kind, c);
            xh_write_comp(fourth, off, kind, c, val);
        }
    }
    if (corner == 0u) {
        xh_copy_vert_dev(out_base + 4ul * ulong(p.stride), fourth, p.stride);
    }
}
"#;

fn rect_expand_kernel(host: &Host) -> Option<&'static Kernel> {
    static STATE: OnceLock<Option<Kernel>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            let library = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(RECT_EXPAND_KERNEL), None)
                .map_err(|e| {
                    tracing::error!(error = %e.localizedDescription(), "the kernel that expands indexed rectangles does not compile");
                    #[cfg(test)]
                    eprintln!("{}", e.localizedDescription());
                })
                .ok()?;
            let function = library.newFunctionWithName(&NSString::from_str("xh_expand_indexed_rects"))?;
            let state = host
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| tracing::error!(error = %e.localizedDescription(), "no pipeline state for the kernel that expands indexed rectangles"))
                .ok()?;
            Some(Kernel(state))
        })
        .as_ref()
}

/// One per-vertex input slot to expand for an indexed `RECTLIST` draw.
pub(super) struct RectSlotInput {
    pub(super) slot: u32,
    pub(super) buffer: Buffer,
    pub(super) offset: usize,
    pub(super) bytes: usize,
    pub(super) stride: usize,
    pub(super) elems: Vec<RectElem>,
}

/// `POSITION` attribute info used to auto-detect which of a rectangle's three
/// vertices is the right-angle corner.
pub(super) struct RectPosInput {
    pub(super) buffer: Buffer,
    pub(super) offset: usize,
    pub(super) bytes: usize,
    pub(super) stride: usize,
    pub(super) elem_offset: u32,
    pub(super) kind: u32,
}

/// Scratch buffers produced by [`Run::expand_indexed_rects`].
pub(super) struct ExpandedRects {
    /// Expanded per-vertex scratch buffers: `(slot, buffer, stride)`.
    pub(super) slots: Vec<(u32, Buffer, usize)>,
    /// Output `MTLDrawPrimitivesIndirectArguments` buffer (`commands * 16`
    /// bytes) when `write_args` was requested.
    pub(super) out_args: Option<Buffer>,
}

/// A table of jobs and the slots they fill.
struct Chunk {
    jobs: Buffer,
    slots: Buffer,
    made: Vec<Made>,
}

/// One job, as the CPU's side knows it.
struct Made {
    kind: u32,
    indices: u32,
    arguments: u64,
    /// The record was run from its slot (a job made ahead of a draw that
    /// was then skipped is not counted).
    used: bool,
    /// The title pipeline that ran it.
    pipeline: usize,
}

/// Chunks' buffers between command buffers.
static POOL: Mutex<Vec<(Buffer, Buffer)>> = Mutex::new(Vec::new());

/// Where a run of records lies bounded: `count` slots [`SLOT`] bytes apart
/// from `offset` of `buffer`.
#[derive(Clone)]
pub(crate) struct Slots {
    pub(crate) buffer: Buffer,
    pub(crate) offset: usize,
    pub(crate) count: usize,
    chunk: usize,
    first: usize,
}

/// The jobs of a command buffer (of all of a submission's, until they have
/// run).
#[derive(Default)]
pub(crate) struct Clamps {
    chunks: Vec<Chunk>,
    /// Slots made ahead for indirect draws/dispatches across consecutive
    /// recordings in a submission, keyed by `(recording_ptr, op_index)`.
    ahead: HashMap<(usize, usize), Slots, super::pipeline::FxBuild>,
    /// Buffers the jobs not yet encoded read their records from.
    sources: Vec<Buffer>,
}

impl Clamps {
    /// Jobs for `count` records `stride` bytes apart from GPU address
    /// `source` on; none if a chunk cannot be made.
    fn jobs(
        &mut self,
        host: &Host,
        source: u64,
        stride: usize,
        count: usize,
        kind: u32,
        indices: u32,
        arguments: u64,
    ) -> Option<Slots> {
        if count == 0 || count > CHUNK {
            return None;
        }
        if self
            .chunks
            .last()
            .is_none_or(|c| c.made.len() + count > CHUNK)
        {
            let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let (jobs, slots) = match pooled {
                Some(pair) => pair,
                None => (
                    Shared(host.device.newBufferWithLength_options(
                        CHUNK * JOB,
                        MTLResourceOptions::StorageModeShared,
                    )?),
                    Shared(host.device.newBufferWithLength_options(
                        CHUNK * SLOT,
                        MTLResourceOptions::StorageModeShared,
                    )?),
                ),
            };
            self.chunks.push(Chunk {
                jobs,
                slots,
                made: Vec::with_capacity(CHUNK),
            });
        }
        let chunk = self.chunks.len() - 1;
        let c = self.chunks.last_mut()?;
        let first = c.made.len();
        for i in 0..count {
            let job: [u64; 2] = [
                source + (i * stride) as u64,
                u64::from(kind) | u64::from(indices) << 32,
            ];
            // SAFETY: the table holds `CHUNK` jobs of two words, and
            // `first + i` is below that (checked above).
            unsafe {
                c.jobs
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 2]>()
                    .add(first + i)
                    .write_unaligned(job)
            };
            c.made.push(Made {
                kind,
                indices,
                arguments: arguments + (i * stride) as u64,
                used: false,
                pipeline: 0,
            });
        }
        Some(Slots {
            buffer: c.slots.clone(),
            offset: first * SLOT,
            count,
            chunk,
            first,
        })
    }

    /// The command buffers have been waited for, or nothing of them is
    /// wanted any more: slots made ahead are not for what comes.
    pub(crate) fn forget_ahead(&mut self) {
        self.ahead.clear();
    }

    /// The command buffers have run: what became of the records that were
    /// run from slots is counted as the CPU's side counts it, and the
    /// chunks go back.
    pub(crate) fn finish(&mut self, frame: u32) {
        self.ahead.clear();
        self.sources.clear();
        for chunk in self.chunks.drain(..) {
            for (i, made) in chunk.made.iter().enumerate().filter(|(_, made)| made.used) {
                // SAFETY: slot `i` of `CHUNK`, eight words each; the GPU is
                // done with the buffer.
                let slot = unsafe {
                    chunk
                        .slots
                        .contents()
                        .as_ptr()
                        .cast::<[u32; 8]>()
                        .add(i)
                        .read_unaligned()
                };
                add(&C.indirect_records, 1);
                add(&C.indirect_records_on_gpu, 1);
                match slot[5] & 0xff {
                    EMPTY => add(&C.indirect_records_empty, 1),
                    VALID => {
                        add(
                            &C.indirect_mesh_not_along_x,
                            u64::from(slot[5] & NOT_ALONG_X != 0),
                        );
                        add(
                            &C.indirect_instances_clamped,
                            u64::from(slot[5] & INSTANCES_CLAMPED != 0),
                        );
                    }
                    _ => {
                        let n = C
                            .indirect_records_invalid
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 64 || n.is_power_of_two() {
                            let shaders: Vec<String> =
                                crate::pipeline::stages(made.pipeline as crate::object::This)
                                    .map(|(stage, hash, _)| format!("{stage} {hash}"))
                                    .collect();
                            tracing::error!(
                                n,
                                kind = made.kind,
                                first_words = ?&slot[6..8],
                                arguments = format_args!("{:#x}", made.arguments),
                                indices = made.indices,
                                ?shaders,
                                frame,
                                "an indirect record outside what the API allows (garbage where a program was to write arguments?): bounded to nothing on the GPU"
                            );
                        }
                    }
                }
            }
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < 64 {
                pool.push((chunk.jobs, chunk.slots));
            }
        }
    }
}

/// How many indices the bound index buffer holds.
pub(crate) fn indices_of(index: Option<IndexView>) -> u64 {
    index.filter(|i| i.address != 0).map_or(0, |i| {
        u64::from(i.bytes) / if i.format == 57 { 2 } else { 4 }
    })
}

impl Run<'_> {
    /// Jobs for the `commands` records of an indirect execution: the view
    /// of title memory they lie in is the kernel's source. None where the
    /// kernel cannot read them (memory that is not there or that Metal
    /// would not wrap, an address that is not a dword's): the caller reads
    /// them on the CPU.
    fn clamp_jobs(
        &mut self,
        kind: u32,
        stride: usize,
        commands: usize,
        arguments: u64,
        indices: u64,
    ) -> Option<Slots> {
        kernel(self.host)?;
        if commands == 0 || arguments % 4 != 0 || stride % 4 != 0 {
            return None;
        }
        let view = self.views.of(
            self.host,
            arguments as usize,
            stride * (commands - 1) + words(kind) * 4,
            false,
        )?;
        if view.copy {
            return None;
        }
        let source = view.buffer.gpuAddress() + view.offset as u64;
        let slots = self.clamps.jobs(
            self.host,
            source,
            stride,
            commands,
            kind,
            indices.min(u64::from(u32::MAX)) as u32,
            arguments,
        )?;
        self.clamps.sources.push(view.buffer);
        Some(slots)
    }

    /// `count` words of title memory from `at` on are edited by the GPU, in
    /// the order of the compute pass that is open (after the dispatches it
    /// holds, before the next): each loses the bits of `clear`, or, with
    /// any bit of `which`, those of `which_clear`, and gains those of `set`. For a
    /// word one of the title's programs writes and the next reads, which
    /// the CPU could only change after waiting for the GPU. False if it
    /// cannot be done (the memory is not there or Metal would not wrap
    /// it): nothing was encoded.
    pub(super) fn edit_words(
        &mut self,
        at: u64,
        count: usize,
        [clear, which, which_clear, set]: [u32; 4],
    ) -> bool {
        let Some(kernel) = words_kernel(self.host) else {
            return false;
        };
        if count == 0 || at % 4 != 0 {
            return false;
        }
        let Some(view) = self.views.of(self.host, at as usize, count * 4, true) else {
            return false;
        };
        if view.copy {
            return false;
        }
        let Ok(encoder) = self.compute_encoder() else {
            return false;
        };
        // (In a concurrent pass: after the buffer writes before, and before
        // the reads after; preserve any dirty texture scope for later readers.)
        if (self.compute_concurrent || super::untracked_buffers())
            && (self.compute_dirty_scope & super::exec::SCOPE_BUFFERS) != 0
        {
            encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope &= !super::exec::SCOPE_BUFFERS;
        }
        encoder.setComputePipelineState(&kernel.0);
        // (Its pipeline and buffers 0 and 1 replace what the dispatch
        // before left: the next one sets its own again.)
        self.compute_set = Default::default();
        let edit = [clear, which, which_clear, set];
        // SAFETY: a live buffer and an offset inside it; the bytes are
        // copied by the call.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&view.buffer), view.offset, 0);
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(&edit).cast(),
                size_of::<[u32; 4]>(),
                1,
            );
        }
        if self
            .compute_resident
            .insert(Retained::as_ptr(&view.buffer.0) as usize)
        {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*view.buffer.0),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: count,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        if self.compute_concurrent || super::untracked_buffers() {
            encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope &= !super::exec::SCOPE_BUFFERS;
        }
        self.gpu_writes_pending = true;
        true
    }

    /// Encodes the kernel over jobs `first..first + count` of chunk
    /// `chunk`, into the compute pass that is open (after what it holds)
    /// or a new one.
    fn clamp_encode(
        &mut self,
        chunk: usize,
        first: usize,
        count: usize,
        post_barrier: bool,
    ) -> bool {
        let Some(kernel) = kernel(self.host) else {
            return false;
        };
        let Ok(encoder) = self.compute_encoder() else {
            return false;
        };
        // In a concurrent pass, wait for any prior concurrent buffer writes
        // before reading the indirect argument buffer they may have filled.
        if (self.compute_concurrent || super::untracked_buffers())
            && (self.compute_dirty_scope & super::exec::SCOPE_BUFFERS) != 0
        {
            encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope &= !super::exec::SCOPE_BUFFERS;
        }
        let Some(c) = self.clamps.chunks.get(chunk) else {
            return false;
        };
        encoder.setComputePipelineState(&kernel.0);
        // (Its pipeline and buffers 0 and 1 replace what the dispatch
        // before left: the next one sets its own again.)
        self.compute_set = Default::default();
        // SAFETY: live buffers and offsets inside them.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&c.jobs), first * JOB, 0);
            encoder.setBuffer_offset_atIndex(Some(&c.slots), first * SLOT, 1);
        }
        for source in self.clamps.sources.drain(..) {
            if self
                .compute_resident
                .insert(Retained::as_ptr(&source.0) as usize)
            {
                encoder.useResource_usage(
                    ProtocolObject::from_ref(&*source.0),
                    MTLResourceUsage::Read,
                );
            }
        }
        // (One thread a job, 64 to a group: the grid ends at `count`, so
        // the last group is partly empty. Was one thread a group, a lane
        // in 32 used.)
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: count,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: count.clamp(1, 64),
                height: 1,
                depth: 1,
            },
        );
        // Emit the post-barrier only when a compute dispatch in this pass will
        // read `c.slots`; `clamp_ahead_parts` ends the pass immediately before
        // a render pass, where `end_pass()` synchronizes via fence.
        if self.compute_concurrent || super::untracked_buffers() {
            if post_barrier {
                encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
                add(&C.concurrent_barriers, 1);
                self.compute_dirty_scope &= !super::exec::SCOPE_BUFFERS;
            } else {
                self.compute_dirty_scope |= super::exec::SCOPE_BUFFERS;
            }
        }
        add(&C.indirect_clamp_dispatches, 1);
        true
    }

    /// The records of an indirect dispatch, bounded on the GPU just before
    /// it, in the compute pass it goes into.
    pub(super) fn clamp_now(
        &mut self,
        kind: u32,
        stride: usize,
        commands: usize,
        arguments: u64,
        pipeline: usize,
    ) -> Option<Slots> {
        self.clamp_now_with_indices(kind, stride, commands, arguments, 0, pipeline)
    }

    /// The records of any indirect draw or dispatch, bounded on the GPU now
    /// (ending any open render pass if needed, avoiding a CPU `flush()`).
    pub(super) fn clamp_now_with_indices(
        &mut self,
        kind: u32,
        stride: usize,
        commands: usize,
        arguments: u64,
        indices: u64,
        pipeline: usize,
    ) -> Option<Slots> {
        let slots = self.clamp_jobs(kind, stride, commands, arguments, indices)?;
        if !self.clamp_encode(slots.chunk, slots.first, slots.count, true) {
            return None;
        }
        self.clamp_used(&slots, pipeline);
        Some(slots)
    }

    /// The slots made ahead for the indirect draw at the op being run.
    pub(super) fn clamp_made_ahead(
        &mut self,
        kind: u32,
        stride: usize,
        commands: usize,
        arguments: u64,
        indices: u64,
        pipeline: usize,
    ) -> Option<Slots> {
        let slots = self
            .clamps
            .ahead
            .get(&(self.at_recording, self.at_op))?
            .clone();
        // (What was made is what the draw is: the op's own call, and the
        // index buffer bound at it.)
        let made = self.clamps.chunks.get(slots.chunk)?.made.get(slots.first)?;
        if slots.count != commands
            || made.kind != kind
            || made.arguments != arguments
            || u64::from(made.indices) != indices.min(u64::from(u32::MAX))
        {
            return None;
        }
        let _ = stride;
        self.clamp_used(&slots, pipeline);
        Some(slots)
    }

    fn clamp_used(&mut self, slots: &Slots, pipeline: usize) {
        if let Some(chunk) = self.clamps.chunks.get_mut(slots.chunk) {
            for made in chunk.made.iter_mut().skip(slots.first).take(slots.count) {
                made.used = true;
                made.pipeline = pipeline;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn clamp_ahead(
        &mut self,
        recording: &Recording,
        at: usize,
        index: Option<IndexView>,
    ) {
        self.at_recording = recording as *const Recording as usize;
        self.clamp_ahead_parts(recording, at, &[], index);
    }

    /// At a draw that follows something the GPU writes memory with: every
    /// indirect draw from op `at` across `recording` and any following lists
    /// in `tail` up to the next memory-writing op (or unmet wait) gets its
    /// records bounded now, in one dispatch, before the render pass opens.
    /// This keeps 6-MRT G-Buffer and shadow passes merged across multi-list
    /// submissions and already-met `Op::Wait`s instead of splitting TBDR passes.
    pub(super) fn clamp_ahead_parts(
        &mut self,
        recording: &Recording,
        at: usize,
        tail: &[(&Recording, usize)],
        mut index: Option<IndexView>,
    ) {
        self.clamps.ahead.clear();
        if kernel(self.host).is_none() {
            return;
        }
        let mut made: Vec<(usize, usize, usize)> = Vec::new();
        let mut scan_one =
            |this: &mut Self, rec: &Recording, start: usize, idx: &mut Option<IndexView>| -> bool {
                let rec_key = rec as *const Recording as usize;
                for (j, op) in rec.ops.iter().enumerate().skip(start) {
                    match op {
                        Op::IndexBuffer(view) => *idx = *view,
                        Op::Call(Call::Indirect {
                            stride,
                            kind,
                            max,
                            arguments,
                            count: 0,
                            ..
                        }) if matches!(*kind, DRAW | INDEXED | MESH) => {
                            if *arguments == 0
                                || (*stride as usize) < words(*kind) * 4
                                || *max == 0
                                || *max > CHUNK as u32
                            {
                                continue;
                            }
                            let indices = if *kind == INDEXED {
                                indices_of(*idx)
                            } else {
                                0
                            };
                            if let Some(slots) = this.clamp_jobs(
                                *kind,
                                *stride as usize,
                                *max as usize,
                                *arguments,
                                indices,
                            ) {
                                match made.last_mut() {
                                    Some((chunk, first, count))
                                        if *chunk == slots.chunk
                                            && *first + *count == slots.first =>
                                    {
                                        *count += slots.count
                                    }
                                    _ => made.push((slots.chunk, slots.first, slots.count)),
                                }
                                this.clamps.ahead.insert((rec_key, j), slots);
                            }
                        }
                        // What may write records: those after it are bounded after it.
                        Op::Call(call) if call.compute() => return false,
                        Op::CopyMemory { .. }
                        | Op::CopyTexture(_)
                        | Op::RtBuild(_)
                        | Op::RtCopy { .. } => return false,
                        Op::Wait(w) if !w.met() => return false,
                        _ => {}
                    }
                }
                true
            };
        if scan_one(self, recording, at, &mut index) {
            for &(next_rec, next_from) in tail {
                let mut next_idx = None;
                for op in &next_rec.ops[..next_from.min(next_rec.ops.len())] {
                    if let Op::IndexBuffer(view) = op {
                        next_idx = *view;
                    }
                }
                if !scan_one(self, next_rec, next_from, &mut next_idx) {
                    break;
                }
            }
        }
        for (chunk, first, count) in made {
            if !self.clamp_encode(chunk, first, count, false) {
                self.clamps.ahead.clear();
                return;
            }
        }
    }

    /// Batches indirect compute clamp jobs for a barrier-free run of consecutive
    /// indirect dispatches starting at op `at` into one `clamp_encode` dispatch.
    /// Stops at any barrier, plain dispatch, draw, copy, wait, upscale, or RT op.
    pub(super) fn clamp_ahead_compute(&mut self, recording: &Recording, at: usize) {
        let rec_key = recording as *const Recording as usize;
        if !clamp_batch()
            || kernel(self.host).is_none()
            || self.clamps.ahead.contains_key(&(rec_key, at))
        {
            return;
        }
        let mut made: Vec<(usize, usize, usize)> = Vec::new();
        let mut count_ops = 0usize;
        for (j, op) in recording.ops.iter().enumerate().skip(at) {
            match op {
                Op::Call(Call::Indirect {
                    stride,
                    kind,
                    max,
                    arguments,
                    count: 0,
                    ..
                }) if matches!(*kind, DISPATCH | DISPATCH_SINGLE) => {
                    if *arguments == 0
                        || (*stride as usize) < words(*kind) * 4
                        || *max == 0
                        || *max > CHUNK as u32
                    {
                        continue;
                    }
                    if let Some(slots) =
                        self.clamp_jobs(*kind, *stride as usize, *max as usize, *arguments, 0)
                    {
                        match made.last_mut() {
                            Some((chunk, first, count))
                                if *chunk == slots.chunk && *first + *count == slots.first =>
                            {
                                *count += slots.count
                            }
                            _ => made.push((slots.chunk, slots.first, slots.count)),
                        }
                        self.clamps.ahead.insert((rec_key, j), slots);
                        count_ops += 1;
                    }
                }
                Op::Barrier
                | Op::CopyMemory { .. }
                | Op::CopyTexture(_)
                | Op::Wait(_)
                | Op::RtBuild(_)
                | Op::RtCopy { .. }
                | Op::Upscale(_)
                | Op::Call(_) => break,
                _ => {}
            }
        }
        if count_ops == 0 {
            return;
        }
        if self.compute.is_none() && super::draw::all_concurrent() {
            self.compute_concurrent = true;
        }
        for (chunk, first, count) in made {
            if !self.clamp_encode(chunk, first, count, true) {
                self.clamps.ahead.clear();
                return;
            }
        }
    }

    /// Expands an indexed `RECTLIST` draw (direct or indirect, `commands`
    /// records of 5 words each at `in_args_stride_bytes`) into non-indexed
    /// triangle-list scratch vertex buffers on the GPU, and optionally writes
    /// `commands` 4-word `MTLDrawPrimitivesIndirectArguments` records.
    ///
    /// Runs in a compute pass before the render pass opens; if a concurrent
    /// compute pass is already open (e.g. from `clamp_ahead_parts`), emits a
    /// buffer barrier first so freshly-clamped indirect records are visible.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn expand_indexed_rects(
        &mut self,
        in_args: &Buffer,
        in_args_offset: usize,
        in_args_stride_bytes: usize,
        commands: usize,
        max_rects: usize,
        index_buf: &Buffer,
        index_offset: usize,
        total_indices: u32,
        index_is_u16: bool,
        slots: &[RectSlotInput],
        pos: Option<&RectPosInput>,
        write_args: bool,
    ) -> Option<ExpandedRects> {
        if commands == 0
            || max_rects == 0
            || slots.is_empty()
            || in_args_offset % 4 != 0
            || in_args_stride_bytes % 4 != 0
            || in_args_stride_bytes < 20
        {
            return None;
        }
        let kernel = rect_expand_kernel(self.host)?;
        let out_args = if write_args {
            let bytes = commands.checked_mul(16)?;
            let buf = Shared(
                self.host
                    .device
                    .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)?,
            );
            self.scratch.push(buf.clone());
            Some(buf)
        } else {
            None
        };
        let dummy_out = if out_args.is_none() {
            Some(super::heaps::unbound(self.host)?)
        } else {
            None
        };
        let mut out_slots: Vec<(u32, Buffer, usize)> = Vec::with_capacity(slots.len());
        for s in slots {
            if s.stride == 0 || s.elems.len() > RECT_MAX_ELEMS {
                return None;
            }
            let dst_bytes = commands
                .checked_mul(max_rects)?
                .checked_mul(6)?
                .checked_mul(s.stride)?;
            let dst_vb =
                Shared(self.host.device.newBufferWithLength_options(
                    dst_bytes,
                    MTLResourceOptions::StorageModeShared,
                )?);
            self.scratch.push(dst_vb.clone());
            out_slots.push((s.slot, dst_vb, s.stride));
        }
        let Ok(encoder) = self.compute_encoder() else {
            return None;
        };
        if (self.compute_concurrent || super::untracked_buffers())
            && (self.compute_dirty_scope & super::exec::SCOPE_BUFFERS) != 0
        {
            encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope &= !super::exec::SCOPE_BUFFERS;
        }
        encoder.setComputePipelineState(&kernel.0);
        self.compute_set = Default::default();
        let out_args_buf = out_args.as_ref().or(dummy_out.as_ref())?;
        for (idx, (s, (_, dst_vb, _))) in slots.iter().zip(&out_slots).enumerate() {
            let mut elems = [RectElem::default(); RECT_MAX_ELEMS];
            for (dst, &src) in elems.iter_mut().zip(&s.elems) {
                *dst = src;
            }
            let (has_pos, pos_buf, pos_off, pos_stride, pos_bytes, pos_elem_off, pos_kind) =
                match pos {
                    Some(p) => (
                        1u32,
                        &p.buffer,
                        p.offset,
                        p.stride as u32,
                        p.bytes.min(u32::MAX as usize) as u32,
                        p.elem_offset,
                        p.kind,
                    ),
                    None => (0u32, &s.buffer, s.offset, 0u32, 0u32, 0u32, 0u32),
                };
            let params = RectExpandParams {
                in_args_stride_words: (in_args_stride_bytes / 4) as u32,
                commands: commands as u32,
                max_rects: max_rects as u32,
                total_indices,
                index_is_u16: u32::from(index_is_u16),
                stride: s.stride as u32,
                src_vb_bytes: s.bytes.min(u32::MAX as usize) as u32,
                elem_count: s.elems.len() as u32,
                has_pos,
                pos_stride,
                pos_vb_bytes: pos_bytes,
                pos_offset: pos_elem_off,
                pos_kind,
                write_args: u32::from(write_args && idx == 0),
                pad0: 0,
                pad1: 0,
                elems,
            };
            // SAFETY: live Metal buffers at validated offsets; `setBytes` copies `params` at call time.
            unsafe {
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&params).cast(),
                    size_of::<RectExpandParams>(),
                    0,
                );
                encoder.setBuffer_offset_atIndex(Some(&in_args.0), in_args_offset, 1);
                encoder.setBuffer_offset_atIndex(Some(&index_buf.0), index_offset, 2);
                encoder.setBuffer_offset_atIndex(Some(&s.buffer.0), s.offset, 3);
                encoder.setBuffer_offset_atIndex(Some(&pos_buf.0), pos_off, 4);
                encoder.setBuffer_offset_atIndex(Some(&dst_vb.0), 0, 5);
                encoder.setBuffer_offset_atIndex(Some(&out_args_buf.0), 0, 6);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: max_rects,
                    height: commands,
                    depth: 1,
                },
                MTLSize {
                    width: max_rects.clamp(1, 64),
                    height: 1,
                    depth: 1,
                },
            );
        }
        if self.compute_concurrent {
            self.compute_dirty_scope |= super::exec::SCOPE_BUFFERS;
        }
        self.gpu_writes_pending = true;
        Some(ExpandedRects {
            slots: out_slots,
            out_args,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    #[test]
    fn records_are_bounded_by_kind() {
        // Draws: nothing to draw; a slot of all ones; instances cut.
        assert_eq!(bound(DRAW, [3, 0, 7, 9, 5], 0), ([0; 5], EMPTY));
        assert_eq!(bound(DRAW, [3, 2, 7, 9, 5], 0), ([3, 2, 7, 9, 0], VALID));
        assert_eq!(bound(DRAW, [u32::MAX; 5], 0), ([0; 5], INVALID));
        assert_eq!(
            bound(DRAW, [1 << 22, 1 << 10, 0, 0, 0], 0),
            ([1 << 22, 16, 0, 0, 0], VALID | INSTANCES_CLAMPED)
        );
        // Indexed: inside the index buffer or not run.
        assert_eq!(
            bound(INDEXED, [6, 1, 10, 2, 1], 16),
            ([6, 1, 10, 2, 1], VALID)
        );
        assert_eq!(bound(INDEXED, [6, 1, 11, 2, 1], 16), ([0; 5], INVALID));
        assert_eq!(
            bound(INDEXED, [6, 1, u32::MAX, 2, 1], u64::from(u32::MAX)),
            ([0; 5], INVALID)
        );
        // Mesh: along x.
        assert_eq!(bound(MESH, [5, 1, 1, 9, 9], 0), ([5, 1, 1, 0, 0], VALID));
        assert_eq!(
            bound(MESH, [5, 2, 3, 0, 0], 0),
            ([5, 1, 1, 0, 0], VALID | NOT_ALONG_X)
        );
        assert_eq!(bound(MESH, [65536, 1, 1, 0, 0], 0), ([0; 5], INVALID));
        assert_eq!(bound(MESH, [5, 0, 1, 0, 0], 0), ([0; 5], EMPTY));
        // Dispatches: 65535 a dimension, 2^20 in all.
        assert_eq!(
            bound(DISPATCH, [1024, 1024, 1, 0, 0], 0),
            ([1024, 1024, 1, 0, 0], VALID)
        );
        assert_eq!(bound(DISPATCH, [1024, 1025, 1, 0, 0], 0), ([0; 5], INVALID));
        assert_eq!(
            bound(DISPATCH_SINGLE, [65536, 1, 1, 0, 0], 0),
            ([0; 5], INVALID)
        );
        assert_eq!(bound(DISPATCH, [4, 4, 0, 0, 0], 0), ([0; 5], EMPTY));
    }

    /// The kernel bounds records as [`bound`] does: edge cases of every
    /// kind and some thousands of random records, each run through both.
    #[test]
    fn the_kernel_bounds_records_as_the_cpu_does() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernel = kernel(host).expect("the kernel");
        // Records: (kind, words, indices).
        let mut cases: Vec<(u32, [u32; 5], u32)> = Vec::new();
        let edges = [
            0u32,
            1,
            2,
            3,
            16,
            65535,
            65536,
            (1 << 20) - 1,
            1 << 20,
            (1 << 20) + 1,
            (1 << 23) - 1,
            1 << 23,
            (1 << 26) - 1,
            1 << 26,
            (1 << 26) + 1,
            1 << 31,
            u32::MAX - 1,
            u32::MAX,
        ];
        for kind in [DRAW, INDEXED, DISPATCH, MESH, DISPATCH_SINGLE] {
            for &a in &edges {
                for &b in &edges {
                    for &c in &[0u32, 1, 2, 1024, 65535, 65536, u32::MAX] {
                        cases.push((kind, [a, b, c, 7, 9], 1 << 16));
                        cases.push((kind, [a, b, c, u32::MAX, u32::MAX], u32::MAX));
                    }
                }
            }
        }
        // (A generator of the test's own: xorshift.)
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..4000 {
            let kind = [DRAW, INDEXED, DISPATCH, MESH, DISPATCH_SINGLE][(next() % 5) as usize];
            // Small, large and anything, mixed.
            let mut word = || match next() % 4 {
                0 => (next() % 8) as u32,
                1 => (next() % 70000) as u32,
                2 => (next() % (1 << 27)) as u32,
                _ => next() as u32,
            };
            let r = [word(), word(), word(), word(), word()];
            cases.push((kind, r, word()));
        }
        // The records lie 24 bytes apart in "title" memory; the jobs name
        // them by address.
        let stride = 24usize;
        let records = host
            .device
            .newBufferWithLength_options(
                cases.len() * stride,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let jobs = host
            .device
            .newBufferWithLength_options(cases.len() * JOB, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let slots = host
            .device
            .newBufferWithLength_options(cases.len() * SLOT, MTLResourceOptions::StorageModeShared)
            .unwrap();
        for (i, (kind, r, indices)) in cases.iter().enumerate() {
            // SAFETY: the buffers hold `cases.len()` records and jobs.
            unsafe {
                records
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(i * stride)
                    .cast::<[u32; 5]>()
                    .write_unaligned(*r);
                // (Past the record: what a record of fewer words must not read as its own.)
                records
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(i * stride + 20)
                    .cast::<u32>()
                    .write_unaligned(0xdead_beef);
                let job: [u64; 2] = [
                    records.gpuAddress() + (i * stride) as u64,
                    u64::from(*kind) | u64::from(*indices) << 32,
                ];
                jobs.contents()
                    .as_ptr()
                    .cast::<[u64; 2]>()
                    .add(i)
                    .write_unaligned(job);
            }
        }
        let commands = host.queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoder().unwrap();
        encoder.setComputePipelineState(&kernel.0);
        // SAFETY: live buffers.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&jobs), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&slots), 0, 1);
        }
        encoder.useResource_usage(ProtocolObject::from_ref(&*records), MTLResourceUsage::Read);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: cases.len(),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        assert!(commands.error().is_none(), "{:?}", commands.error());
        let mut by_status = [0usize; 3];
        for (i, (kind, r, indices)) in cases.iter().enumerate() {
            // SAFETY: slot `i` of `cases.len()`.
            let slot = unsafe {
                slots
                    .contents()
                    .as_ptr()
                    .cast::<[u32; 8]>()
                    .add(i)
                    .read_unaligned()
            };
            let (record, status) = bound(*kind, *r, u64::from(*indices));
            assert_eq!(
                (&slot[..5], slot[5]),
                (&record[..], status),
                "kind {kind} record {r:?} indices {indices}"
            );
            assert_eq!((slot[6], slot[7]), (r[0], r[1]));
            // (`XH_GPU_PASS_TIMES` reads the groups that ran from these slots.)
            if matches!(*kind, DISPATCH | DISPATCH_SINGLE) {
                // SAFETY: the shared slots buffer, `length()` bytes.
                let read = unsafe {
                    crate::metal::gputime::bounded_groups(
                        slots.contents().as_ptr().cast::<u8>(),
                        slots.length(),
                        i * SLOT,
                        1,
                    )
                };
                assert_eq!(
                    read,
                    record[..3].iter().map(|&n| u64::from(n)).product::<u64>(),
                    "groups read for kind {kind} record {r:?}"
                );
            }
            by_status[(status & 0xff) as usize] += 1;
        }
        // (The cases do cover all three outcomes.)
        assert!(by_status.iter().all(|&n| n > 100), "{by_status:?}");
    }

    /// Consecutive barrier-free indirect compute dispatches are clamped in one
    /// batched `clamp_encode` dispatch instead of one per op, and stop at `Op::Barrier`.
    #[test]
    fn clamp_ahead_compute_batches_barrier_free_dispatches() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let size = 16384usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let base = ptr as u64;
        // Write four 12-byte indirect dispatch records: three before barrier, one after.
        let recs: [[u32; 3]; 4] = [[4, 2, 1], [8, 1, 1], [0, 1, 1], [16, 1, 1]];
        for (i, r) in recs.iter().enumerate() {
            unsafe { (ptr.cast::<u8>().add(i * 64).cast::<[u32; 3]>()).write_unaligned(*r) };
        }
        let mut recording = Recording::default();
        for i in 0..3 {
            recording.ops.push(Op::Call(Call::Indirect {
                signature: 0,
                stride: 12,
                kind: DISPATCH,
                max: 1,
                arguments: base + (i * 64) as u64,
                count: 0,
            }));
        }
        recording.ops.push(Op::Barrier);
        recording.ops.push(Op::Call(Call::Indirect {
            signature: 0,
            stride: 12,
            kind: DISPATCH,
            max: 1,
            arguments: base + (3 * 64) as u64,
            count: 0,
        }));

        let before = C
            .indirect_clamp_dispatches
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut run = Run::new(host);
        run.gpu_writes_pending = true;
        run.at_recording = &recording as *const Recording as usize;
        run.clamp_ahead_compute(&recording, 0);
        let after = C
            .indirect_clamp_dispatches
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            after - before,
            1,
            "3 barrier-free indirect compute ops must coalesce into 1 clamp dispatch"
        );

        // Ops 0..3 must be present in `ahead`; op 4 (after Op::Barrier) must NOT be.
        let mut slots = Vec::new();
        for i in 0..3 {
            run.at_op = i;
            let s = run
                .clamp_made_ahead(DISPATCH, 12, 1, base + (i * 64) as u64, 0, 0)
                .expect("batched slot");
            slots.push(s);
        }
        run.at_op = 4;
        assert!(
            run.clamp_made_ahead(DISPATCH, 12, 1, base + (3 * 64) as u64, 0, 0)
                .is_none(),
            "must stop at Op::Barrier"
        );

        run.flush();
        for (i, s) in slots.iter().enumerate() {
            let word = unsafe {
                s.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(s.offset)
                    .cast::<[u32; 6]>()
                    .read_unaligned()
            };
            let (want, status) = bound(DISPATCH, [recs[i][0], recs[i][1], recs[i][2], 0, 0], 0);
            assert_eq!((&word[..3], word[5]), (&want[..3], status), "slot {i}");
        }
        unsafe { libc::munmap(ptr, size) };
    }

    /// GPU indexed-rectangle expansion (`xh_expand_indexed_rects`) completes
    /// all three corner conventions (`rect.rs`), supports u16 and u32 index
    /// buffers, `first_index` and signed `base_vertex`, and rewrites 5-word
    /// indirect indexed records into 4-word non-indexed draw records.
    #[test]
    fn rect_expand_kernel_expands_indexed_rectangles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let make_vert = |x: f32, y: f32, rgba: [u8; 4]| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..4].copy_from_slice(&x.to_le_bytes());
            b[4..8].copy_from_slice(&y.to_le_bytes());
            b[8..12].copy_from_slice(&rgba);
            b
        };
        let read_vert = |buf: &Buffer, index: usize| -> ([f32; 2], [u8; 4]) {
            let mut b = [0u8; 12];
            // SAFETY: shared buffer sized for all expanded vertices.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.contents().as_ptr().cast::<u8>().add(index * 12),
                    b.as_mut_ptr(),
                    12,
                )
            };
            let x = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let y = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            ([x, y], [b[8], b[9], b[10], b[11]])
        };

        // 9 vertices:
        // 0..3: corner 0 (TL, BL, TR) -> v3 = (2, 0), rgba = [200, 100, 50, 255]
        // 3..6: corner 1 (TL, BL, BR) -> v3 = (1, 1), rgba = [150, 50, 0, 255]
        // 6..9: corner 2 (TL, BR, TR) -> v3 = (0, 0), rgba = [20, 80, 140, 255]
        let verts: [[u8; 12]; 9] = [
            make_vert(0.0, 1.0, [0, 0, 0, 255]),
            make_vert(0.0, 0.0, [100, 0, 50, 255]),
            make_vert(2.0, 1.0, [100, 100, 0, 255]),
            make_vert(-1.0, 1.0, [0, 50, 0, 255]),
            make_vert(-1.0, -1.0, [100, 50, 0, 255]),
            make_vert(1.0, -1.0, [250, 50, 0, 255]),
            make_vert(0.0, 2.0, [20, 40, 60, 255]),
            make_vert(3.0, 0.0, [40, 60, 120, 255]),
            make_vert(3.0, 2.0, [40, 20, 40, 255]),
        ];
        let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.iter().copied()).collect();
        let vb = Shared(
            host.device
                .newBufferWithLength_options(vb_bytes.len(), MTLResourceOptions::StorageModeShared)
                .unwrap(),
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                vb_bytes.as_ptr(),
                vb.contents().as_ptr().cast::<u8>(),
                vb_bytes.len(),
            )
        };

        // u16 index buffer:
        // [99, 0, 1, 2,  5, 6, 7,  4, 5, 6]
        // cmd 0: first_index=1, base_vertex=0  -> indices 0, 1, 2 (corner 0)
        // cmd 1: first_index=4, base_vertex=-2 -> indices 3, 4, 5 (corner 1)
        // cmd 2: first_index=7, base_vertex=+2 -> indices 6, 7, 8 (corner 2)
        // cmd 3: index_count=0 (empty)
        let indices_u16: [u16; 10] = [99, 0, 1, 2, 5, 6, 7, 4, 5, 6];
        let ib_u16 = Shared(
            host.device
                .newBufferWithLength_options(
                    indices_u16.len() * 2,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap(),
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                indices_u16.as_ptr().cast::<u8>(),
                ib_u16.contents().as_ptr().cast::<u8>(),
                indices_u16.len() * 2,
            )
        };

        // 4 indirect indexed records in `SLOT`-strided (32-byte) layout, as `xh_bound_records` produces.
        let recs: [[u32; 5]; 4] = [
            [3, 7, 1, 0, 2],
            [3, 5, 4, (-2i32) as u32, 3],
            [3, 4, 7, 2, 9],
            [0, 1, 0, 0, 0],
        ];
        let in_args = Shared(
            host.device
                .newBufferWithLength_options(
                    recs.len() * SLOT,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap(),
        );
        for (i, r) in recs.iter().enumerate() {
            unsafe {
                in_args
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(i * SLOT)
                    .cast::<[u32; 5]>()
                    .write_unaligned(*r)
            };
        }

        let (pos_comps, pos_kind) = rect_elem_format(16).unwrap();
        let (col_comps, col_kind) = rect_elem_format(28).unwrap();
        let slot_in = RectSlotInput {
            slot: 0,
            buffer: vb.clone(),
            offset: 0,
            bytes: vb_bytes.len(),
            stride: 12,
            elems: vec![
                RectElem {
                    offset: 0,
                    kind: pos_kind,
                    comps: pos_comps,
                    pad: 0,
                },
                RectElem {
                    offset: 8,
                    kind: col_kind,
                    comps: col_comps,
                    pad: 0,
                },
            ],
        };
        let pos_in = RectPosInput {
            buffer: vb.clone(),
            offset: 0,
            bytes: vb_bytes.len(),
            stride: 12,
            elem_offset: 0,
            kind: pos_kind,
        };

        let mut run = Run::new(host);
        let expanded = run
            .expand_indexed_rects(
                &in_args,
                0,
                SLOT,
                4,
                1,
                &ib_u16,
                0,
                indices_u16.len() as u32,
                true,
                &[slot_in],
                Some(&pos_in),
                true,
            )
            .expect("expand_indexed_rects");
        run.flush();

        let out_args = expanded.out_args.as_ref().expect("out_args");
        let read_arg = |cmd: usize| -> [u32; 4] {
            unsafe {
                out_args
                    .contents()
                    .as_ptr()
                    .cast::<[u32; 4]>()
                    .add(cmd)
                    .read_unaligned()
            }
        };
        assert_eq!(read_arg(0), [6, 7, 0, 2]);
        assert_eq!(read_arg(1), [6, 5, 6, 3]);
        assert_eq!(read_arg(2), [6, 4, 12, 9]);
        assert_eq!(read_arg(3), [0, 0, 0, 0]);

        let dst_vb = &expanded.slots[0].1;
        // cmd 0 (corner 0): (v0, v1, v3), (v0, v3, v2)
        let c0: Vec<_> = (0..6).map(|k| read_vert(dst_vb, k)).collect();
        assert_eq!(c0[0], ([0.0, 1.0], [0, 0, 0, 255]));
        assert_eq!(c0[1], ([0.0, 0.0], [100, 0, 50, 255]));
        assert_eq!(c0[2], ([2.0, 0.0], [200, 100, 50, 255]));
        assert_eq!(c0[3], ([0.0, 1.0], [0, 0, 0, 255]));
        assert_eq!(c0[4], ([2.0, 0.0], [200, 100, 50, 255]));
        assert_eq!(c0[5], ([2.0, 1.0], [100, 100, 0, 255]));

        // cmd 1 (corner 1): (v0, v1, v2), (v0, v2, v3)
        let c1: Vec<_> = (6..12).map(|k| read_vert(dst_vb, k)).collect();
        assert_eq!(c1[0], ([-1.0, 1.0], [0, 50, 0, 255]));
        assert_eq!(c1[1], ([-1.0, -1.0], [100, 50, 0, 255]));
        assert_eq!(c1[2], ([1.0, -1.0], [250, 50, 0, 255]));
        assert_eq!(c1[3], ([-1.0, 1.0], [0, 50, 0, 255]));
        assert_eq!(c1[4], ([1.0, -1.0], [250, 50, 0, 255]));
        assert_eq!(c1[5], ([1.0, 1.0], [150, 50, 0, 255]));

        // cmd 2 (corner 2): (v0, v1, v2), (v0, v3, v1)
        let c2: Vec<_> = (12..18).map(|k| read_vert(dst_vb, k)).collect();
        assert_eq!(c2[0], ([0.0, 2.0], [20, 40, 60, 255]));
        assert_eq!(c2[1], ([3.0, 0.0], [40, 60, 120, 255]));
        assert_eq!(c2[2], ([3.0, 2.0], [40, 20, 40, 255]));
        assert_eq!(c2[3], ([0.0, 2.0], [20, 40, 60, 255]));
        assert_eq!(c2[4], ([0.0, 0.0], [20, 80, 140, 255]));
        assert_eq!(c2[5], ([3.0, 0.0], [40, 60, 120, 255]));

        // Also verify u32 index buffers with 2 rectangles in one command.
        let indices_u32: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let ib_u32 = Shared(
            host.device
                .newBufferWithLength_options(
                    indices_u32.len() * 4,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap(),
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                indices_u32.as_ptr().cast::<u8>(),
                ib_u32.contents().as_ptr().cast::<u8>(),
                indices_u32.len() * 4,
            )
        };
        let rec_u32: [u32; 5] = [6, 1, 0, 0, 0];
        let args_u32 = Shared(
            host.device
                .newBufferWithLength_options(20, MTLResourceOptions::StorageModeShared)
                .unwrap(),
        );
        unsafe {
            args_u32
                .contents()
                .as_ptr()
                .cast::<[u32; 5]>()
                .write_unaligned(rec_u32)
        };
        let slot_u32 = RectSlotInput {
            slot: 0,
            buffer: vb.clone(),
            offset: 0,
            bytes: vb_bytes.len(),
            stride: 12,
            elems: vec![
                RectElem {
                    offset: 0,
                    kind: pos_kind,
                    comps: pos_comps,
                    pad: 0,
                },
                RectElem {
                    offset: 8,
                    kind: col_kind,
                    comps: col_comps,
                    pad: 0,
                },
            ],
        };
        let mut run = Run::new(host);
        let exp_u32 = run
            .expand_indexed_rects(
                &args_u32,
                0,
                20,
                1,
                2,
                &ib_u32,
                0,
                6,
                false,
                &[slot_u32],
                Some(&pos_in),
                true,
            )
            .expect("expand u32");
        run.flush();
        let out_u32 = unsafe {
            exp_u32
                .out_args
                .as_ref()
                .unwrap()
                .contents()
                .as_ptr()
                .cast::<[u32; 4]>()
                .read_unaligned()
        };
        assert_eq!(out_u32, [12, 1, 0, 0]);
        assert_eq!(
            read_vert(&exp_u32.slots[0].1, 2),
            ([2.0, 0.0], [200, 100, 50, 255])
        );
        assert_eq!(
            read_vert(&exp_u32.slots[0].1, 11),
            ([1.0, 1.0], [150, 50, 0, 255])
        );
    }
}
