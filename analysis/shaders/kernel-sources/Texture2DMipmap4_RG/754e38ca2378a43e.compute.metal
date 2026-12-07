#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

static inline uint ldc(constant _Buf *b, uint o) {
    uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float2 mulz025(float2 v) {
    return select(0.25f * v, float2(0.0f), v == 0.0f);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float2 tg_q[2];

    uint tid = (_sg << 5u) | _lane;
    uint x = (_gid.x << 3u) + (tid & 7u);
    uint y = (_gid.y << 3u) + (tid >> 3u);

    uint base = _ab.ud[4];
    constant _Buf *cb = _BUF((base + 160u) >> 5u);
    float sx  = as_type<float>(ldc(cb, 0u));
    float sy  = as_type<float>(ldc(cb, 4u));
    float lod = as_type<float>(ldc(cb, 8u));

    float u = mulz(sx, 0.5f + float(x));
    float v = mulz(sy, 0.5f + float(y));

    float2 c0 = _TEX(_T2fs, base >> 5u).sample(_ab.ss[0].s, float2(u, v), level(lod)).xy;
    _TEX(_T2fw, (base + 64u) >> 5u).write(float4(c0.x, c0.y, c0.x, c0.x), uint2(x, y));

    float2 c0_s1 = simd_shuffle_xor(c0, ushort(1u));
    float2 c0_s8 = simd_shuffle_xor(c0, ushort(8u));
    float2 c0_s9 = simd_shuffle_xor(c0, ushort(9u));
    float2 sum1 = ((c0_s1 + c0) + c0_s8) + c0_s9;
    float2 c1 = mulz025(sum1);

    if ((_lane & 9u) == 9u) {
        _TEX(_T2fw, (base + 128u) >> 5u).write(float4(c1.x, c1.y, c1.x, c1.x), uint2(x >> 1u, y >> 1u));
    }

    float2 c1_s2  = simd_shuffle_xor(c1, ushort(2u));
    float2 c1_s16 = simd_shuffle_xor(c1, ushort(16u));
    float2 c1_s18 = simd_shuffle_xor(c1, ushort(18u));
    float2 sum2 = (fma(0.25f, sum1, c1_s2) + c1_s16) + c1_s18;
    float2 c2 = mulz025(sum2);

    if ((_lane & 27u) == 27u) {
        _TEX(_T2fw, (base + 96u) >> 5u).write(float4(c2.x, c2.y, c2.x, c2.x), uint2(x >> 2u, y >> 2u));
    }
    if (_sg == 1u && (_lane & 27u) == 0u) {
        tg_q[_lane >> 2u] = c2;
    }

    float2 c2_4 = simd_shuffle_xor(c2, ushort(4u));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u && _lane == 0u) {
        float2 sum3 = tg_q[1] + (tg_q[0] + (c2_4 + c2));
        float2 c3 = mulz025(sum3);
        _TEX(_T2fw, (base + 32u) >> 5u).write(float4(c3.x, c3.y, c3.x, c3.x), uint2(_gid.x, _gid.y));
    }
}
