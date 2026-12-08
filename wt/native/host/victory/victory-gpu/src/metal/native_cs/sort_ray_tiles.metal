// a1bf269d5b19f025 — CS_SortRayTiles (2-pass 8-bit radix sort of classified ray-tile lists).
// Ported from CNF-larp `shaders/replace/a1bf269d5b19f025.compute.hlsl` and optimized for Apple Silicon
// 32-lane SIMD using `simd_prefix_exclusive_sum` (8 SIMD groups per 256-thread group, 1 barrier per scan).
#include <metal_stdlib>
using namespace metal;

struct SortRayTilesArgs {
    uint list_a_len;
    uint list_b_len;
    uint counts_len;
    uint consts_len;
    uint elem_stride; // bytes per element (4 for R32_UINT/R32_FLOAT, 16 for RGBA32)
};

static inline uint srt_ld_u32(const device uchar *p, uint len, uint off) {
    return (ulong(off) + 4ul <= ulong(len))
        ? *reinterpret_cast<const device uint *>(p + (off & ~3u))
        : 0u;
}

static inline void srt_st_u32(device uchar *p, uint len, uint off, uint v) {
    if (ulong(off) + 4ul <= ulong(len)) {
        *reinterpret_cast<device uint *>(p + (off & ~3u)) = v;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void cs_sort_ray_tiles(
    constant SortRayTilesArgs &args [[buffer(0)]],
    const device uchar *consts [[buffer(1)]],
    const device uchar *counts [[buffer(2)]],
    device uchar *list_a [[buffer(3)]],
    device uchar *list_b [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint g = gid.x;
    uint t = (g << 8u) + lid;

    // 256 histogram bins + 8 SIMD group totals + 256 scatter offsets
    threadgroup atomic_uint hist[256];
    threadgroup uint simd_totals[8];
    threadgroup atomic_uint offsets[256];

    atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Count for group g at byte g * 32 of counts buffer.
    uint n = srt_ld_u32(counts, args.counts_len, g << 5u);
    uint c0 = srt_ld_u32(consts, args.consts_len, 0x970u);
    uint c1 = srt_ld_u32(consts, args.consts_len, 0x974u);
    uint base = c0 * g * c1;
    uint stride = max(args.elem_stride, 4u);

    // Console thread range: thread t handles [first, end). For g >= 1 with n <= 134,234,112,
    // first >= end so no load/store runs (matching console semantics).
    uint chunk = (n + 255u) >> 8u;
    uint first = chunk * t;
    uint end = min(n, first + chunk);
    bool mine = first < end;

    // --- Pass 1: histogram of byte 2 of inverted word in list_b ---
    if (mine) {
        for (uint i = first; i < end; ++i) {
            uint x = srt_ld_u32(list_b, args.list_b_len, (base + i) * stride);
            uint bin = (~(x >> 16u)) & 0xFFu;
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum over 256 bins using Apple Silicon SIMD prefix sum.
    uint val = atomic_load_explicit(&hist[lid], memory_order_relaxed);
    uint prefix = simd_prefix_exclusive_sum(val);
    if (simd_lane == 31u) {
        simd_totals[simd_id] = prefix + val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && simd_lane < 8u) {
        uint st = simd_totals[simd_lane];
        simd_totals[simd_lane] = simd_prefix_exclusive_sum(st);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&offsets[lid], simd_totals[simd_id] + prefix, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Pass 1: scatter list_b -> list_a ---
    if (mine) {
        for (uint i = first; i < end; ++i) {
            uint x = srt_ld_u32(list_b, args.list_b_len, (base + i) * stride);
            uint bin = (~(x >> 16u)) & 0xFFu;
            uint o = atomic_fetch_add_explicit(&offsets[bin], 1u, memory_order_relaxed);
            srt_st_u32(list_a, args.list_a_len, (base + o) * stride, x);
        }
    }
    atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // --- Pass 2: histogram of byte 3 of inverted word in list_a ---
    if (mine) {
        for (uint i = first; i < end; ++i) {
            uint x = srt_ld_u32(list_a, args.list_a_len, (base + i) * stride);
            uint bin = (~(x >> 24u)) & 0xFFu;
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    val = atomic_load_explicit(&hist[lid], memory_order_relaxed);
    prefix = simd_prefix_exclusive_sum(val);
    if (simd_lane == 31u) {
        simd_totals[simd_id] = prefix + val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && simd_lane < 8u) {
        uint st = simd_totals[simd_lane];
        simd_totals[simd_lane] = simd_prefix_exclusive_sum(st);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&offsets[lid], simd_totals[simd_id] + prefix, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Pass 2: scatter list_a -> list_b ---
    if (mine) {
        for (uint i = first; i < end; ++i) {
            uint x = srt_ld_u32(list_a, args.list_a_len, (base + i) * stride);
            uint bin = (~(x >> 24u)) & 0xFFu;
            uint o = atomic_fetch_add_explicit(&offsets[bin], 1u, memory_order_relaxed);
            srt_st_u32(list_b, args.list_b_len, (base + o) * stride, x);
        }
    }
}
