// GenerateRayBinOffsets_895d2139 (9d1d228b02e56a96), hand-written.
// Twin of GenerateRayBinOffsets_d9de1a55 (2809db6c31de483d).
// 64 threads per group (2 SIMD groups of 32), one thread per tile. For each tile in bounds,
// reads 8 per-bin ray counts, writes exclusive prefix-sum bin offsets, and emits ceil(count/32)
// 32-ray work items per non-empty bin into a compacted work list.
// Eliminates wave64 emulation (41 barriers & 69 TG atomics -> 2 barriers & 0 TG atomics),
// coalesces all 8 bins into 1 group-wide device atomic add on the normal path, packs
// (baseAddr27 | lastTag) to halve live register arrays, and preserves exact --air cap-hit
// behavior when an entire SIMD group exits early at >4096 waves.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
};

static inline uint ldc(constant _Buf *b, uint o)
{
    const uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}

static inline uint atomicAddChecked(constant _Buf *b, uint o, uint val)
{
    const uint aligned = o & ~3u;
    if (ulong(aligned) + 4ul <= ulong(uint(b->meta))) {
        return atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(b->p + aligned),
            val,
            memory_order_relaxed);
    }
    return 0u;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint sgSums[2][8];
    threadgroup uint sgBallots[2][8];
    threadgroup uint sgAliveMask[2];
    threadgroup uint binBase[8];
    threadgroup uint sg1Off[8];

    const uint scene = _ab.ud[4];
    const uint frame = _ab.ud[5];
    const uint extra = _ab.ud[6];
    const uint t = (_sg << 5u) + _lane;
    const uint tileIdx = (_gid.x << 6u) + t;

    constant _Buf *bCB = _BUF((scene + 4128u) >> 5u);
    const uint countOff = ((extra + 49u) << 4u) | 8u;
    const uint numTiles = ldc(bCB, countOff);
    const bool inBounds = (tileIdx < numTiles);
    const uint stride = ldc(bCB, 11u * 16u + 4u);

    _Tbfr inCounts = _TEX(_Tbfr, frame >> 5u);
    constant _Buf *bCounter = _BUF((frame + 32u) >> 5u);
    _Tbfw outBinOffsets = _TEX(_Tbfw, (frame + 64u) >> 5u);
    _Tbfw outWorkItems = _TEX(_Tbfw, (frame + 96u) >> 5u);

    const uint tileBinBase = tileIdx << 3u;
    const uint tileBase = (stride * tileIdx) * stride;

    uint binPacked[8]; // bits 0..26: (runningOffset + tileBase) & 0x7ffffff, bits 27..31: rc << 27
    uint numWaves[8];
    uint runningOffset = 0u;
    bool stopped = false;
    uint aliveMask = 0u;

    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        const bool alive = !stopped;
        if (simd_any(alive)) {
            aliveMask |= (1u << b);
        }
        bool hasRays = false;
        uint nw = 0u;
        if (inBounds && alive) {
            const uint idx = tileBinBase + b;
            const uint rc = as_type<uint>(inCounts.read(idx).x);
            outBinOffsets.write(float4(as_type<float>(runningOffset)), idx);
            hasRays = (rc != 0u);
            nw = hasRays ? ((rc + 31u) >> 5u) : 0u;
            binPacked[b] = ((runningOffset + tileBase) & 134217727u) | (rc << 27u);
            numWaves[b] = nw;
            runningOffset += rc;
            if (nw > 4096u) {
                stopped = true;
            }
        } else {
            binPacked[b] = 0u;
            numWaves[b] = 0u;
        }
        const uint s = simd_sum(nw);
        const uint mask = uint(uint64_t(simd_ballot(hasRays)));
        if (_lane == 0u) {
            sgSums[_sg][b] = s;
            sgBallots[_sg][b] = mask;
        }
    }
    if (_lane == 0u) {
        sgAliveMask[_sg] = aliveMask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u && _lane == 0u) {
        const uint am0 = sgAliveMask[0];
        const uint am1 = sgAliveMask[1];
        if (am0 == 0xffu && am1 == 0xffu) {
            uint total = 0u;
            uint anyNonZero = 0u;
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                binBase[b] = total;
                const uint s0 = sgSums[0][b];
                const uint s1 = sgSums[1][b];
                sg1Off[b] = s0;
                anyNonZero |= (sgBallots[0][b] | sgBallots[1][b]);
                total += s0 + s1;
            }
            if (anyNonZero != 0u) {
                const uint groupBase = atomicAddChecked(bCounter, 0u, total);
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    binBase[b] += groupBase;
                }
            }
        } else {
            uint l0 = 0u;
            uint l1 = 0u;
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                const bool a0 = ((am0 >> b) & 1u) != 0u;
                const bool a1 = ((am1 >> b) & 1u) != 0u;
                const uint s0 = sgSums[0][b];
                const uint s1 = sgSums[1][b];
                const uint m0 = sgBallots[0][b];
                const uint m1 = sgBallots[1][b];

                if (a0) l0 = s0;
                if (a1) l1 = s1;
                const uint binTotal = l0 + l1;

                if (a0) l0 = m0;
                if (a1) l1 = m1;
                const uint leader = (l0 != 0u) ? ctz(l0) : ((l1 != 0u) ? (32u + ctz(l1)) : 0xffffffffu);
                const bool leaderIn0 = a0 && (leader < 32u) && (((m0 >> leader) & 1u) != 0u);
                const bool leaderIn1 = a1 && (leader >= 32u) && (leader < 64u) && (((m1 >> (leader - 32u)) & 1u) != 0u);

                uint atomicRet = 0u;
                if (leaderIn0 || leaderIn1) {
                    atomicRet = atomicAddChecked(bCounter, 0u, binTotal);
                }

                if (a0) l0 = uint(m0 != 0u);
                if (a1) l1 = uint(m1 != 0u);
                const bool f0 = (l0 != 0u);
                const bool f1 = (l1 != 0u);

                if (a0) l0 = leaderIn0 ? atomicRet : 0u;
                if (a1) l1 = leaderIn1 ? atomicRet : 0u;
                binBase[b] = f0 ? l0 : (f1 ? l1 : l0);

                if (a0) l0 = s0;
                if (a1) l1 = s1;
                sg1Off[b] = l0;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        const uint nw = numWaves[b];
        if (simd_any(nw != 0u)) {
            const uint pref = simd_prefix_exclusive_sum(nw);
            if (nw != 0u) {
                const uint startOut = binBase[b] + pref + (_sg != 0u ? sg1Off[b] : 0u);
                const uint bp = binPacked[b];
                const uint baseAddr27 = bp & 134217727u;
                const uint lastTag = bp & 0xf8000000u;
                const uint lastW = nw - 1u;
                const uint limit = min(nw, 4096u);
                for (uint w = 0u; w < limit; ++w) {
                    const uint addr = (baseAddr27 + (w << 5u)) & 134217727u;
                    const uint packed = addr | ((w == lastW) ? lastTag : 0u);
                    outWorkItems.write(float4(as_type<float>(packed)), startOut + w);
                }
            }
        }
    }
}
