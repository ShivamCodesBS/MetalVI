// What every hand-written tracer kernel of `XH_GPU_RT=metal` begins with: the helpers that
// stand for single instructions of the title's programs, and how a hit of Metal's own ray
// structures gives what the title's programs read out of the console's structure after a hit
// (`analysis/decoded/native-tracers.md`, section 4). A kernel's source is this file followed
// by its own (`rt_common::source`).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// v_cvt_u32_f32: toward zero, negatives to 0.
static inline uint cvt_u32(float x) { return uint(clamp(x, 0.0f, 4294967040.0f)); }
static inline float h2f(uint x) { return float(as_type<half>(ushort(x & 0xffffu))); }
static inline uint bfe(uint x, uint offset, uint width) { return (x >> offset) & ((1u << width) - 1u); }
static inline uint ld(const device uchar *p, ulong byte) { return *reinterpret_cast<const device uint *>(p + byte); }
static inline float ldf(const device uchar *p, ulong byte) { return as_type<float>(ld(p, byte)); }

// v_mul_legacy_f32: 0 times anything is 0.
static inline float lmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float ldh(const device uchar *p, ulong byte) { return float(as_type<half>(*reinterpret_cast<const device ushort *>(p + byte))); }

// The address a top level's instances are described at for the kernels: one record of four
// words an instance, in the order of the title's instance list (`rt_accel::RtTlasEntry::instance_meta`):
// word 0 = InstanceID (bits 0-23) | InstanceMask (bits 24-31): the console instance node's dword at +48;
// word 1 = InstanceContributionToHitGroupIndex (bits 0-23) | flags (bits 24-31): the node's dword at +52;
// words 2, 3 = the bottom level's title address.
// A hit's instance_id (Metal's index in the list) is the node's InstanceIndex (dword at +112);
// its user_instance_id is the InstanceID; geometry_id is the leaf's GeometryIndex (dword at +48 >> 8);
// primitive_id is the leaf's primitive index (dword at +52, or +56 for a leaf's second triangle).
struct InstanceMeta {
    uint id_mask;
    uint contribution_flags;
    uint blas_lo;
    uint blas_hi;
};
static inline uint instance_contribution(const device InstanceMeta *meta, uint instance) { return meta[instance].contribution_flags & 0x00ffffffu; }
static inline uint instance_flags(const device InstanceMeta *meta, uint instance) { return meta[instance].contribution_flags >> 24; }
static inline uint instance_user_id(const device InstanceMeta *meta, uint instance) { return meta[instance].id_mask & 0x00ffffffu; }

// buffer_load_format_x on a typed view: element `index` of a buffer of DXGI format `format`
// (`bytes` long), as the 32 bits the console's load leaves in the register: the word itself for
// a structured or raw view (0) and the 32-bit formats (39 R32_TYPELESS, 41 R32_FLOAT, 42
// R32_UINT, 43 R32_SINT); the float a narrower format converts to (54 R16_FLOAT, 56 R16_UNORM,
// 61 R8_UNORM); the integer of 57 R16_UINT and 62 R8_UINT. Past the view's end: 0.
static inline uint load_format_x(const device uchar *p, uint bytes, uint format, uint index) {
    uint size = (format == 54u || format == 56u || format == 57u) ? 2u : (format == 61u || format == 62u) ? 1u : 4u;
    ulong at = ulong(index) * ulong(size);
    if (at + ulong(size) > ulong(bytes)) return 0u;
    if (size == 4u) return ld(p, at);
    if (size == 2u) {
        ushort h = *reinterpret_cast<const device ushort *>(p + at);
        if (format == 54u) return as_type<uint>(float(as_type<half>(h)));
        if (format == 56u) return as_type<uint>(float(h) * (1.0f / 65535.0f));
        return uint(h);
    }
    uchar b = p[at];
    return format == 61u ? as_type<uint>(float(b) * (1.0f / 255.0f)) : uint(b);
}

// One entry of the host's copy of the title's view heap (`heaps::Mirror`, bound whole by
// `Run::native_heap`): 24 bytes a slot, in the title's slot order, as Metal lays out a buffer of
// structures with resources in them: a buffer view's memory, a texture view's texture, and a word
// whose low half is the buffer view's length in bytes. A program that picks a view by its heap
// index (a material's mesh buffers, its textures) reads `heap[index]`; an index at or past the
// heap's count must not be read (the kernel is given the count).
// (Direct bind, stage 3: `direct_heap.metal` is put before this text and gives these three.)
#ifndef XH_DIRECT_HEAP
#define XH_HEAP_PARAM(Heap, name) Heap name
#define XH_HEAP_LOCAL(Heap, name)
#endif
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(HeapP, HeapEntry, const device uchar *, buffer, texture2d<float>, texture, metadata)
#else
struct HeapEntry {
    const device uchar *buffer;
    texture2d<float> texture;
    ulong metadata;
};
typedef const device HeapEntry *HeapP;
#endif
static inline uint heap_buffer_bytes(HeapP heap, uint count, uint index) { return index < count ? uint(heap[index].metadata & 0xfffffffful) : 0u; }
// A dword of the buffer view at heap slot `index`, 0 past the view's or the heap's end.
static inline uint heap_ld(HeapP heap, uint count, uint index, ulong byte) {
    if (index >= count) return 0u;
    // (A texture's slot has no buffer, and its metadata's low word is not a length.)
    if (heap[index].buffer == nullptr) return 0u;
    if (byte + 4ul > (heap[index].metadata & 0xfffffffful)) return 0u;
    return ld(heap[index].buffer, byte);
}

// buffer_store_format_x on a typed view: element `index` of a buffer of DXGI format `format`
// receives the register's 32 bits `value`: whole for a structured or raw view and the 32-bit
// formats; converted as the console's store converts for a narrower one (a float to 54
// R16_FLOAT, 56 R16_UNORM, 61 R8_UNORM; the low bits for 57 R16_UINT and 62 R8_UINT). The
// caller bounds `index` by the view's element count.
static inline void store_format_x(device uchar *p, uint format, uint index, uint value) {
    if (format == 54u) {
        *reinterpret_cast<device ushort *>(p + ulong(index) * 2ul) = as_type<ushort>(half(as_type<float>(value)));
    } else if (format == 56u) {
        *reinterpret_cast<device ushort *>(p + ulong(index) * 2ul) = ushort(saturate(as_type<float>(value)) * 65535.0f + 0.5f);
    } else if (format == 57u) {
        *reinterpret_cast<device ushort *>(p + ulong(index) * 2ul) = ushort(value);
    } else if (format == 61u) {
        p[index] = uchar(saturate(as_type<float>(value)) * 255.0f + 0.5f);
    } else if (format == 62u) {
        p[index] = uchar(value);
    } else {
        *reinterpret_cast<device uint *>(p + ulong(index) * 4ul) = value;
    }
}

// SIMD-coalesced counter add: reduces across active lanes and issues at most
// one global atomic per SIMD-group instead of up to 32.
static inline void simd_stat_add(device atomic_uint *stats, uint slot, uint val) {
    uint sum = simd_sum(val);
    if (sum != 0u && simd_is_first()) {
        atomic_fetch_add_explicit(&stats[slot], sum, memory_order_relaxed);
    }
}

// SIMD-coalesced histogram add: one global atomic per distinct `bin` in the
// active SIMD-group (cuts miss-bin contention by up to 32x on Apple GPUs).
static inline void simd_hist_add(device atomic_uint *hist, uint limit, uint bin, bool valid) {
    uint key = (valid && bin < limit) ? bin : 0xffffffffu;
    while (true) {
        uint cur = simd_min(key);
        if (cur >= limit || cur == 0xffffffffu) break;
        uint mine = (key == cur) ? 1u : 0u;
        uint cnt = simd_sum(mine);
        uint rank = simd_prefix_exclusive_sum(mine);
        if (mine != 0u && rank == 0u) {
            atomic_fetch_add_explicit(&hist[cur], cnt, memory_order_relaxed);
        }
        if (mine != 0u) key = 0xffffffffu;
    }
}

