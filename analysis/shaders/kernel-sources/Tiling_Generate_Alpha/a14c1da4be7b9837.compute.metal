#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline void _stc(device uchar *p, ulong len, uint o, uint v) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul);
    *q = v;
}
static inline uint _aaddc(constant _Buf *b, uint o, uint v) {
    uint i = o >> 2;
    if (i < (uint(b->meta) >> 2)) {
        return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(b->p) + i, v, memory_order_relaxed);
    }
    return 0u;
}
static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture2d<uint, access::read_write> _T2uw;
typedef texture_buffer<float, access::read_write> _Tbfw;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint sg_any[2];

    uint base0 = _ab.ud[4];
    uint base1 = _ab.ud[5];

    uint gx0 = _gid.x << 3u;
    uint gy0 = _gid.y << 3u;
    uint px = gx0 + _lid.x;
    uint py = gy0 + _lid.y;
    uint px2 = px << 1u;
    uint py2 = py << 1u;

    constant _Buf *b_cb = _BUF((base0 + 4128u) >> 5u);
    device uchar *cb_p = b_cb->p;
    ulong cb_len = b_cb->meta;

    uint4 cb4;
    if (uint(cb_len) >= 80u) {
        cb4 = *reinterpret_cast<device uint4 *>(cb_p + 64u);
    } else {
        cb4 = uint4(_ldc(cb_p, cb_len, 64u), _ldc(cb_p, cb_len, 68u),
                    _ldc(cb_p, cb_len, 72u), _ldc(cb_p, cb_len, 76u));
    }
    float f_w = as_type<float>(cb4.x);
    float f_h = as_type<float>(cb4.y);
    uint width_u = uint(f_w);
    uint height_u = uint(f_h);

    if ((gx0 << 1u) < width_u && (gy0 << 1u) < height_u) {
        bool in_bounds = (width_u > px2) && (height_u > py2);
        bool has_alpha = false;

        if (in_bounds) {
            float inv_w = as_type<float>(cb4.z);
            float inv_h = as_type<float>(cb4.w);
            float u = mulz(0.5f + float(px), inv_w + inv_w);
            float v = mulz(0.5f + float(py), inv_h + inv_h);
            uint4 g = as_type<uint4>(_TEX(_T2fs, (base0 + 3744u) >> 5u).gather(_ab.ss[0].s, float2(u, v), int2(0), component::x));
            has_alpha = ((g.x | g.y | g.z | g.w) != 0u);
        }

        bool sg_has = simd_any(has_alpha);
        if (_lane == 0u) {
            sg_any[_sg] = sg_has ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sg_any[0] | sg_any[1]) != 0u) {
            if ((_lid.x | _lid.y) == 0u) {
                constant _Buf *b_cnt = _BUF((base1 + 128u) >> 5u);
                float thresh = as_type<float>(_ldc(cb_p, cb_len, 16u));

                if (!(thresh >= f_w)) {
                    uint idx0 = _aaddc(b_cnt, 64u, 1u);
                    _aaddc(b_cnt, 96u, 2u);
                    float packed0 = as_type<float>((py << 16u) | px);
                    _TEX(_Tbfw, (base1 + 256u) >> 5u).write(float4(packed0, packed0, packed0, packed0), idx0);
                }

                uint idx1_bytes = _aaddc(b_cnt, 0u, 4u);
                _aaddc(b_cnt, 32u, 8u);
                float packed1 = as_type<float>((py << 17u) | px2);
                _TEX(_Tbfw, (base1 + 352u) >> 5u).write(float4(packed1, packed1, packed1, packed1), idx1_bytes >> 2u);

                uint tx_hi = (px >> 9u) & 4194303u;
                uint ty_hi = (py >> 8u) & 8388607u;
                uint bit_hi = (((py >> 3u) & 24u) | ((px >> 6u) & 7u)) & 31u;
                _TEX(_T2uw, (base1 + 416u) >> 5u).atomic_fetch_or(uint2(tx_hi, ty_hi), uint4(1u << bit_hi));

                uint tx_lo = (px >> 6u) & 33554431u;
                uint ty_lo = (py >> 5u) & 67108863u;
                uint bit_lo = ((py & 24u) | ((px >> 3u) & 7u)) & 31u;
                _TEX(_T2uw, (base1 + 384u) >> 5u).atomic_fetch_or(uint2(tx_lo, ty_lo), uint4(1u << bit_lo));

                constant _Buf *b_flag = _BUF((base1 + 64u) >> 5u);
                _stc(b_flag->p, b_flag->meta, 4u, 1u);
            }
        } else if (in_bounds) {
            float thresh = as_type<float>(_ldc(cb_p, cb_len, 16u));
            uint clear_slot = (base1 + 448u) >> 5u;
            float neg1 = as_type<float>(0xffffffffu);
            float4 neg1_4 = float4(neg1, neg1, neg1, neg1);
            if (thresh < f_w || thresh > f_w) {
                _TEX(_T2fw, clear_slot).write(neg1_4, uint2(px, py));
            } else {
                uint px2_1 = px2 | 1u;
                uint py2_1 = py2 | 1u;
                _TEX(_T2fw, clear_slot).write(neg1_4, uint2(px2,   py2));
                _TEX(_T2fw, clear_slot).write(neg1_4, uint2(px2_1, py2));
                _TEX(_T2fw, clear_slot).write(neg1_4, uint2(px2_1, py2_1));
                _TEX(_T2fw, clear_slot).write(neg1_4, uint2(px2,   py2_1));
            }
        }
    }

    uint max_out = _ldc(cb_p, cb_len, 808u);
    uint out_idx = (width_u >> 1u) * py + px;
    if (max_out > out_idx) {
        _TEX(_Tbfw, (base1 + 192u) >> 5u).write(float4(0.0f, 0.0f, 0.0f, 0.0f), out_idx);
    }
}
