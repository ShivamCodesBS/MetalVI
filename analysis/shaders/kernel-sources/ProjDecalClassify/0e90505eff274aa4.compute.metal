#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture2d<float, access::sample> _T2fs;

struct _AB {
    uint ud[8];
};

static inline uint _fbl(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }

static inline uint ldc(constant _Buf *b, uint o) {
    uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}

static inline void stc(constant _Buf *b, uint o, uint v) {
    uint i = o >> 2u;
    if (i < (uint(b->meta) >> 2u)) {
        reinterpret_cast<device uint *>(b->p)[i] = v;
    }
}

static inline uint atomicAddChecked(constant _Buf *b, uint o, uint val) {
    uint i = o >> 2u;
    if (i < (uint(b->meta) >> 2u)) {
        return atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(b->p) + i, val, memory_order_relaxed);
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
    threadgroup uint2 tg_info;

    uint tid = (_sg << 5u) | _lane;
    uint px = (_gid.x << 3u) | (tid & 7u);
    uint py = (_gid.y << 3u) + (tid >> 3u);

    uint sbase = _ab.ud[4];
    uint pbase = _ab.ud[5];
    constant _Buf *cb = _BUF((pbase + 160u) >> 5u);

    uint width  = ldc(cb, 0u);
    uint height = ldc(cb, 4u);

    bool active = false;
    uint key = 0u;

    if (px < width && py < height) {
        uint packed = as_type<uint>(_TEX(_T2fs, (pbase + 32u) >> 5u).read(uint2(px, py), 0u).y);
        if (packed != 0u) {
            uint hi = packed >> 16u;
            uint w2 = ldc(_BUF((sbase + 1376u) >> 5u), hi * 48u + 32u);
            uint idx1 = w2 & 0xffffu;
            if (idx1 != 0u) {
                uint lo = (packed & 0xffffu) - 1u;
                uint w3 = ldc(_BUF((sbase + 3456u) >> 5u), lo * 12u + 8u);
                uint w5 = ldc(_BUF((sbase + 960u) >> 5u), idx1 * 8u);
                uint mask0 = ldc(cb, 16u);
                uint mask1 = ldc(cb, 20u);
                uint f0 = (mask0 & w3) >> (_fbl(mask0) & 31u);
                uint f1 = (mask1 & w3) >> (_fbl(mask1) & 31u);
                key = (f1 << 24u) | (f0 << 16u) | w5;
                active = (f0 < 64u) && (w5 != 0xffffffffu);
            }
        }
    }

    uint mask = uint(ulong(simd_ballot(active)));
    bool sg_any = (mask != 0u);
    uint first_key = sg_any ? simd_shuffle(key, ushort(ctz(mask))) : 0u;
    bool sg_mismatch = simd_any(active && (key != first_key));

    if (_sg == 1u && _lane == 0u) {
        tg_info = uint2((sg_any ? 1u : 0u) | (sg_mismatch ? 2u : 0u), first_key);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u && _lane == 0u) {
        uint info_flags = tg_info.x;
        bool any1 = (info_flags & 1u) != 0u;
        if (sg_any || any1) {
            bool uniform = !sg_mismatch && ((info_flags & 2u) == 0u) && (!sg_any || !any1 || (first_key == tg_info.y));
            uint counter_off = uniform ? 0u : 32u;
            uint slot = atomicAddChecked(_BUF((pbase + 96u) >> 5u), counter_off, 1u);
            (void)atomicAddChecked(_BUF((pbase + 128u) >> 5u), counter_off, 1u);

            uint idx = slot;
            if (!uniform) {
                uint tilesX = ldc(cb, 8u);
                uint tilesY = ldc(cb, 12u);
                idx = (tilesY * tilesX - 1u) - slot;
            }
            uint tile_coord = (_gid.y << 16u) | (_gid.x & 0xffffu);
            stc(_BUF((pbase + 64u) >> 5u), idx * 4u, tile_coord);
        }
    }
}
