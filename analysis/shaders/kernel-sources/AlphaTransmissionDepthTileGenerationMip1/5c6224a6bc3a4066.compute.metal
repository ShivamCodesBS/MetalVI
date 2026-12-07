#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
};

static inline float zmax(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float sm[8];

    uint x = (_lane & 1u) | ((_lane & 4u) >> 1u) | ((_lane & 16u) >> 2u) | ((_sg & 2u) << 2u);
    uint y = ((_lane & 2u) >> 1u) | ((_lane & 8u) >> 2u) | ((_sg & 1u) << 2u) | ((_sg & 4u) << 1u);

    uint base = _ab.ud[5];
    float v = _TEX(_T2fs, base >> 5u).read(uint2((_gid.x << 4u) + x, (_gid.y << 4u) + y), 0u).x;
    float smax = simd_max(v);

    if (_lane == 0u) {
        sm[_sg] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u && _lane == 0u) {
        float q0 = fmax(smax, sm[1]);
        float q1 = fmax(sm[2], sm[3]);
        float q2 = fmax(sm[4], sm[5]);
        float q3 = fmax(sm[6], sm[7]);
        float m = zmax(zmax(q0, q1), zmax(q2, q3));
        _TEX(_T2fw, (base + 32u) >> 5u).write(float4(m), uint2(_gid.x, _gid.y));
    }
}
