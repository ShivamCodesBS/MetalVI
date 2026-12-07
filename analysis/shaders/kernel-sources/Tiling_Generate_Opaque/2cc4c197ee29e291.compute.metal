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
    uint ud[12];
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
    threadgroup uint sg_flags[2];

    uint base0 = _ab.ud[4];
    uint base1 = _ab.ud[5];
    uint skip_mat = _ab.ud[9];

    uint gx0 = _gid.x << 3u;
    uint gy0 = _gid.y << 3u;
    uint px = gx0 + _lid.x;
    uint py = gy0 + _lid.y;
    uint px2 = px << 1u;
    uint py2 = py << 1u;

    constant _Buf *b_cb = _BUF((base0 + 4128u) >> 5u);
    device uchar *cb_p = b_cb->p;
    ulong cb_len = b_cb->meta;

    uint4 cb3;
    if (uint(cb_len) >= 64u) {
        cb3 = *reinterpret_cast<device uint4 *>(cb_p + 48u);
    } else {
        cb3 = uint4(_ldc(cb_p, cb_len, 48u), _ldc(cb_p, cb_len, 52u),
                    _ldc(cb_p, cb_len, 56u), _ldc(cb_p, cb_len, 60u));
    }
    float f_w = as_type<float>(cb3.x);
    float f_h = as_type<float>(cb3.y);
    uint width_u = uint(f_w);
    uint height_u = uint(f_h);

    // Uniform fast check: if entire 8x8 tile is out-of-bounds, skip gathers, simd_any, and TG barrier.
    if ((gx0 << 1u) < width_u && (gy0 << 1u) < height_u) {
        bool in_bounds = (width_u > px2) && (height_u > py2);
        bool is_opaque = false;
        bool has_flag = false;

        if (in_bounds) {
            float inv_w = as_type<float>(cb3.z);
            float inv_h = as_type<float>(cb3.w);
            float u = mulz(0.5f + float(px), inv_w + inv_w);
            float v = mulz(0.5f + float(py), inv_h + inv_h);
            uint4 g = as_type<uint4>(_TEX(_T2fs, (base1 + 32u) >> 5u).gather(_ab.ss[0].s, float2(u, v), int2(0), component::y));

            is_opaque = (((g.x != 0u) && ((g.x & 4u) == 0u)) ||
                         ((g.y != 0u) && ((g.y & 4u) == 0u)) ||
                         ((g.z != 0u) && ((g.z & 4u) == 0u)) ||
                         ((g.w != 0u) && ((g.w & 4u) == 0u)));

            if (is_opaque && skip_mat == 0u) {
                float4 w4 = _TEX(_T2fs, (base0 + 2272u) >> 5u).gather(_ab.ss[0].s, float2(u, v), int2(0), component::w);
                uint m0 = uint(mulz(255.0f, w4.x)) & 31u;
                uint m1 = uint(mulz(255.0f, w4.y)) & 31u;
                uint m2 = uint(mulz(255.0f, w4.z)) & 31u;
                uint m3 = uint(mulz(255.0f, w4.w)) & 31u;
                // Among mat_id 0..31, only 2 (mask=4) and 13 (mask=5) satisfy (mask & 12) == 4.
                uint bits = (1u << m0) | (1u << m1) | (1u << m2) | (1u << m3);
                has_flag = ((bits & 0x2004u) != 0u);
            }
        }

        uint my_sg = (simd_any(is_opaque) ? 2u : 0u) | (simd_any(has_flag) ? 1u : 0u);
        if (_lane == 0u) {
            sg_flags[_sg] = my_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tg_bits = sg_flags[0] | sg_flags[1];
        if ((tg_bits & 2u) != 0u) {
            if ((_lid.x | _lid.y) == 0u) {
                constant _Buf *b_cnt = _BUF((base1 + 128u) >> 5u);
                float thresh = as_type<float>(_ldc(cb_p, cb_len, 0u));
                float packed0 = as_type<float>((py << 16u) | px);
                float packed1 = as_type<float>((py << 17u) | px2);

                if (!(thresh >= f_w)) {
                    uint idx0 = _aaddc(b_cnt, 64u, 1u);
                    _aaddc(b_cnt, 96u, 2u);
                    _TEX(_Tbfw, (base1 + 256u) >> 5u).write(float4(packed0, packed0, packed0, packed0), idx0);
                }

                uint idx1_bytes = _aaddc(b_cnt, 0u, 4u);
                _aaddc(b_cnt, 32u, 8u);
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

                if (skip_mat == 0u) {
                    uint flag0 = tg_bits & 1u;
                    uint off_f = flag0 << 5u;
                    constant _Buf *b_cnt2 = _BUF((base1 + 320u) >> 5u);
                    uint idx_a = _aaddc(b_cnt2, off_f, 1u);
                    uint idx_b_bytes = _aaddc(b_cnt2, 64u + off_f, 4u);

                    uint slot_b = (flag0 == 0u) ? ((base1 + 160u) >> 5u) : ((base1 + 224u) >> 5u);
                    uint slot_a = (flag0 == 0u) ? ((base1 + 288u) >> 5u) : ((base1 + 96u) >> 5u);

                    _TEX(_Tbfw, slot_b).write(float4(packed1, packed1, packed1, packed1), idx_b_bytes >> 2u);
                    _TEX(_Tbfw, slot_a).write(float4(packed0, packed0, packed0, packed0), idx_a);
                }
            }
        } else if (in_bounds) {
            float thresh = as_type<float>(_ldc(cb_p, cb_len, 0u));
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

    uint max_out = _ldc(cb_p, cb_len, 792u);
    uint out_idx = (width_u >> 1u) * py + px;
    if (max_out > out_idx) {
        _TEX(_Tbfw, (base1 + 192u) >> 5u).write(float4(0.0f, 0.0f, 0.0f, 0.0f), out_idx);
    }
}
