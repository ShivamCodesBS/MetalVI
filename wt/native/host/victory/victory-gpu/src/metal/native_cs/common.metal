// What every hand-written compute kernel in this directory starts with (`native_cs.rs` puts this
// text before the kernel's own). The kernels stand for title programs that need the console's
// 64-lane waves, which no Apple GPU runs and no shader chain here translates.
#include <metal_stdlib>
using namespace metal;

// One per dispatch, at [[buffer(0)]]. Resource i is entry i of the title program's `used` list
// (the order of the `;   used` lines of its listing); it is bound at [[buffer(1 + i)]].
struct NativeArgs {
    uint len[16]; // the bytes of resource i the kernel may touch (0: nothing is bound there)
    uint fmt[16]; // a typed buffer's element format as its MTLPixelFormat number (else 0):
                  // R8Uint 13, R16Uint 23, R32Uint 53, R32Float 55, RG32Uint 103, RGBA8Unorm 70,
                  // RGBA16Float 115, RGBA32Uint 123, RGBA32Float 125
};

// The console's buffer accesses are checked: a load past the view's end gives 0, a store there
// is dropped. `off` is in bytes (a dword at `off`, which the title keeps a multiple of 4).
static inline uint ncs_ld(const device uchar *p, uint len, uint off) {
    return (ulong(off) + 4ul <= ulong(len)) ? *reinterpret_cast<const device uint *>(p + (off & ~3u)) : 0u;
}
static inline float ncs_ldf(const device uchar *p, uint len, uint off) { return as_type<float>(ncs_ld(p, len, off)); }
static inline void ncs_st(device uchar *p, uint len, uint off, uint v) {
    if (ulong(off) + 4ul <= ulong(len)) *reinterpret_cast<device uint *>(p + (off & ~3u)) = v;
}
static inline void ncs_stf(device uchar *p, uint len, uint off, float v) { ncs_st(p, len, off, as_type<uint>(v)); }

// Atomics on a dword of a buffer. Past the end: nothing happens and 0 is returned.
static inline device atomic_uint *ncs_atom(device uchar *p, uint off) { return reinterpret_cast<device atomic_uint *>(p + (off & ~3u)); }
static inline uint ncs_atomic_add(device uchar *p, uint len, uint off, uint v) {
    return (ulong(off) + 4ul <= ulong(len)) ? atomic_fetch_add_explicit(ncs_atom(p, off), v, memory_order_relaxed) : 0u;
}
static inline uint ncs_atomic_umin(device uchar *p, uint len, uint off, uint v) {
    return (ulong(off) + 4ul <= ulong(len)) ? atomic_fetch_min_explicit(ncs_atom(p, off), v, memory_order_relaxed) : 0u;
}
static inline uint ncs_atomic_umax(device uchar *p, uint len, uint off, uint v) {
    return (ulong(off) + 4ul <= ulong(len)) ? atomic_fetch_max_explicit(ncs_atom(p, off), v, memory_order_relaxed) : 0u;
}
static inline uint ncs_atomic_or(device uchar *p, uint len, uint off, uint v) {
    return (ulong(off) + 4ul <= ulong(len)) ? atomic_fetch_or_explicit(ncs_atom(p, off), v, memory_order_relaxed) : 0u;
}
// (returns what was there: the swap happened if that equals `expected`)
static inline uint ncs_atomic_cmpswap(device uchar *p, uint len, uint off, uint expected, uint desired) {
    if (!(ulong(off) + 4ul <= ulong(len))) return 0u;
    uint old = expected;
    while (!atomic_compare_exchange_weak_explicit(ncs_atom(p, off), &old, desired, memory_order_relaxed, memory_order_relaxed) && old == expected) {}
    return old;
}

// The console's forms of a few operations.
static inline float ncs_mul_legacy(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; } // v_mul_legacy_f32: 0 * anything is 0
static inline uint ncs_bfe(uint v, uint first, uint count) { // v_bfe_u32
    first &= 31u;
    count &= 31u;
    return count == 0u ? 0u : (v >> first) & ((1u << count) - 1u);
}
static inline uint ncs_ffbh(uint x) { return x == 0u ? 0xffffffffu : clz(x); } // v_ffbh_u32
static inline uint ncs_ff1(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }  // s_ff1_i32_b32

// A kernel that picks views by their index in the title's view heap takes the heap through
// these (direct bind, stage 3: `../direct_heap.metal` is put before this text and gives them;
// the heap is then the title's own records, read through the root block).
#ifndef XH_DIRECT_HEAP
#define XH_HEAP_PARAM(Heap, name) Heap name
#define XH_HEAP_LOCAL(Heap, name)
#endif
