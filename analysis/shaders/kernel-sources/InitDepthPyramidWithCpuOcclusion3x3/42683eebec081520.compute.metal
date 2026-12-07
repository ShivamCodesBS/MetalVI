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
    return (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p)[i] : 0u;
}

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

static inline float eval_occ_sample(_T2fs occ_tex, uint cx, uint cy, float p0, float p1, float neg_p2) {
    float raw = occ_tex.read(uint2(cx, cy), 0u).x;
    float t = fma(raw, neg_p2, p0);
    float inv = 1.0f / (t - p1);
    return mulz(t, inv);
}

static inline bool range_hits_cap(uint lo, uint hi) {
    return (lo <= hi) && ((hi == 0xffffffffu) || ((hi - lo) >= 4096u));
}

static inline float eval_cell(_T2fs occ_tex, uint xl, uint xh, uint yl, uint yh, float p0, float p1, float neg_p2) {
    float occ = 1.0f;
    if (xl <= xh && yl <= yh) {
        uint xcnt = xh - xl + 1u;
        uint ycnt = yh - yl + 1u;
        for (uint ix = 0u; ix < xcnt; ++ix) {
            uint cx = xl + ix;
            for (uint iy = 0u; iy < ycnt; ++iy) {
                occ = fmin(eval_occ_sample(occ_tex, cx, yl + iy, p0, p1, neg_p2), occ);
            }
        }
    }
    return occ;
}

static inline float eval_cell_2x2(uint xl, uint xh, uint yl, uint yh, uint xmin, uint ymin,
                                  float c00, float c10, float c01, float c11) {
    if (xl > xh || yl > yh) return 1.0f;
    bool has_x0 = (xl == xmin);
    bool has_x1 = (xh > xmin);
    bool has_y0 = (yl == ymin);
    bool has_y1 = (yh > ymin);
    float occ = 1.0f;
    if (has_y0) {
        if (has_x0) occ = fmin(c00, occ);
        if (has_x1) occ = fmin(c10, occ);
    }
    if (has_y1) {
        if (has_x0) occ = fmin(c01, occ);
        if (has_x1) occ = fmin(c11, occ);
    }
    return occ;
}

struct _AB {
    uint ud[12];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float sg1_min;

    uint flat = (_sg << 5u) + _lane;
    uint x = (_gid.x << 3u) + (flat & 7u);
    uint y = (_gid.y << 3u) + ((flat >> 3u) & 7u);

    uint base0 = _ab.ud[4];
    uint base1 = _ab.ud[5];

    constant _Buf *cb_dim = _BUF(base1 >> 5u);
    float w_dst = float(_ldc(cb_dim->p, cb_dim->meta, 0u));
    float h_dst = float(_ldc(cb_dim->p, cb_dim->meta, 4u));
    float w_src = float(_ldc(cb_dim->p, cb_dim->meta, 8u));
    float h_src = float(_ldc(cb_dim->p, cb_dim->meta, 12u));

    constant _Buf *cb_occ = _BUF(base0 >> 5u);
    float w_occ = float(_ldc(cb_occ->p, cb_occ->meta, 0u));
    float h_occ = float(_ldc(cb_occ->p, cb_occ->meta, 4u));

    float sx_dst = mulz(w_occ, 1.0f / w_dst);
    float dx_occ = mulz(w_occ, 1.0f / w_src);
    float sy_dst = mulz(h_occ, 1.0f / h_dst);
    float dy_occ = mulz(h_occ, 1.0f / h_src);

    float fx = float(x);
    float fy = float(y);

    float fx0 = mulz(sx_dst, fx);
    float fx1 = fma(sx_dst, fx, dx_occ);
    float fx2 = dx_occ + fx1;
    float fx2a = fma(dx_occ, 2.0f, fx0);
    float fx3 = dx_occ + fx2a;

    float fy0 = mulz(sy_dst, fy);
    float fy1 = fma(sy_dst, fy, dy_occ);
    float fy2 = dy_occ + fy1;
    float fy2a = fma(dy_occ, 2.0f, fy0);
    float fy3 = dy_occ + fy2a;

    uint x0 = uint(fx0), x1 = uint(fx1), x2 = uint(fx2), x2a = uint(fx2a), x3 = uint(fx3);
    uint y0 = uint(fy0), y1 = uint(fy1), y2 = uint(fy2), y2a = uint(fy2a), y3 = uint(fy3);

    bool xa0 = (x0 <= x1), xa1 = (x1 <= x2), xa2 = (x2a <= x3);
    bool ya0 = (y0 <= y1), ya1 = (y1 <= y2), ya2 = (y2a <= y3);
    bool any_x = xa0 || xa1 || xa2;

    if (any_x) {
        bool x_cap = range_hits_cap(x0, x1) || range_hits_cap(x1, x2) || range_hits_cap(x2a, x3);
        bool y_cap = range_hits_cap(y0, y1) || range_hits_cap(y1, y2) || range_hits_cap(y2a, y3);
        if (x_cap || y_cap) {
            return;
        }
    }

    float bx = mulz(as_type<float>(_ab.ud[6]), fx);
    float by = mulz(as_type<float>(_ab.ud[7]), fy);
    float tx = as_type<float>(_ab.ud[8]);
    float ty = as_type<float>(_ab.ud[9]);

    float u0 = fma(0.5f, tx, bx);
    float u1 = fma(1.5f, tx, bx);
    float u2 = fma(2.5f, tx, bx);
    float v0 = fma(0.5f, ty, by);
    float v1 = fma(1.5f, ty, by);
    float v2 = fma(2.5f, ty, by);

    _T2fs src = _TEX(_T2fs, (base1 + 32u) >> 5u);
    sampler smp = _ab.ss[0].s;

    float s0 = src.sample(smp, float2(u0, v0), level(0.0f)).x;
    float s1 = src.sample(smp, float2(u1, v0), level(0.0f)).x;
    float s2 = src.sample(smp, float2(u2, v0), level(0.0f)).x;
    float s3 = src.sample(smp, float2(u0, v1), level(0.0f)).x;
    float s4 = src.sample(smp, float2(u1, v1), level(0.0f)).x;
    float s5 = src.sample(smp, float2(u2, v1), level(0.0f)).x;
    float s6 = src.sample(smp, float2(u0, v2), level(0.0f)).x;
    float s7 = src.sample(smp, float2(u1, v2), level(0.0f)).x;
    float s8 = src.sample(smp, float2(u2, v2), level(0.0f)).x;

    float d0;
    bool any_y = ya0 || ya1 || ya2;
    if (!any_x || !any_y) {
        d0 = fmin(fmin(fmin(fmax(s0, 1.0f), fmax(s1, 1.0f)), fmin(fmax(s2, 1.0f), fmax(s3, 1.0f))),
                  fmin(fmin(fmax(s4, 1.0f), fmax(s5, 1.0f)), fmin(fmin(fmax(s6, 1.0f), fmax(s7, 1.0f)), fmax(s8, 1.0f))));
    } else {
        float p0 = as_type<float>(_ldc(cb_occ->p, cb_occ->meta, 8u));
        float p1 = as_type<float>(_ldc(cb_occ->p, cb_occ->meta, 12u));
        float p2 = as_type<float>(_ldc(cb_occ->p, cb_occ->meta, 16u));
        float neg_p2 = -0.0f - p2;
        _T2fs occ_tex = _TEX(_T2fs, (base0 + 32u) >> 5u);

        uint xmin = 0xffffffffu, xmax = 0u;
        if (xa0) { xmin = min(xmin, x0);  xmax = max(xmax, x1); }
        if (xa1) { xmin = min(xmin, x1);  xmax = max(xmax, x2); }
        if (xa2) { xmin = min(xmin, x2a); xmax = max(xmax, x3); }

        uint ymin = 0xffffffffu, ymax = 0u;
        if (ya0) { ymin = min(ymin, y0);  ymax = max(ymax, y1); }
        if (ya1) { ymin = min(ymin, y1);  ymax = max(ymax, y2); }
        if (ya2) { ymin = min(ymin, y2a); ymax = max(ymax, y3); }

        if (xmin == xmax && ymin == ymax && xa0 && xa1 && xa2 && ya0 && ya1 && ya2) {
            float occ = fmin(eval_occ_sample(occ_tex, xmin, ymin, p0, p1, neg_p2), 1.0f);
            d0 = fmin(fmin(fmin(fmax(s0, occ), fmax(s1, occ)), fmin(fmax(s2, occ), fmax(s3, occ))),
                      fmin(fmin(fmax(s4, occ), fmax(s5, occ)), fmin(fmin(fmax(s6, occ), fmax(s7, occ)), fmax(s8, occ))));
        } else if ((xmax - xmin) <= 1u && (ymax - ymin) <= 1u) {
            float c00 = eval_occ_sample(occ_tex, xmin, ymin, p0, p1, neg_p2);
            float c10 = (xmax > xmin) ? eval_occ_sample(occ_tex, xmax, ymin, p0, p1, neg_p2) : 1.0f;
            float c01 = (ymax > ymin) ? eval_occ_sample(occ_tex, xmin, ymax, p0, p1, neg_p2) : 1.0f;
            float c11 = (xmax > xmin && ymax > ymin) ? eval_occ_sample(occ_tex, xmax, ymax, p0, p1, neg_p2) : 1.0f;

            float m0 = fmax(s0, eval_cell_2x2(x0,  x1, y0,  y1, xmin, ymin, c00, c10, c01, c11));
            float m1 = fmax(s1, eval_cell_2x2(x1,  x2, y0,  y1, xmin, ymin, c00, c10, c01, c11));
            float m2 = fmax(s2, eval_cell_2x2(x2a, x3, y0,  y1, xmin, ymin, c00, c10, c01, c11));
            float m3 = fmax(s3, eval_cell_2x2(x0,  x1, y1,  y2, xmin, ymin, c00, c10, c01, c11));
            float m4 = fmax(s4, eval_cell_2x2(x1,  x2, y1,  y2, xmin, ymin, c00, c10, c01, c11));
            float m5 = fmax(s5, eval_cell_2x2(x2a, x3, y1,  y2, xmin, ymin, c00, c10, c01, c11));
            float m6 = fmax(s6, eval_cell_2x2(x0,  x1, y2a, y3, xmin, ymin, c00, c10, c01, c11));
            float m7 = fmax(s7, eval_cell_2x2(x1,  x2, y2a, y3, xmin, ymin, c00, c10, c01, c11));
            float m8 = fmax(s8, eval_cell_2x2(x2a, x3, y2a, y3, xmin, ymin, c00, c10, c01, c11));
            d0 = fmin(fmin(fmin(m0, m1), fmin(m2, m3)), fmin(fmin(m4, m5), fmin(fmin(m6, m7), m8)));
        } else {
            float m0 = fmax(s0, eval_cell(occ_tex, x0,  x1, y0,  y1, p0, p1, neg_p2));
            float m1 = fmax(s1, eval_cell(occ_tex, x1,  x2, y0,  y1, p0, p1, neg_p2));
            float m2 = fmax(s2, eval_cell(occ_tex, x2a, x3, y0,  y1, p0, p1, neg_p2));
            float m3 = fmax(s3, eval_cell(occ_tex, x0,  x1, y1,  y2, p0, p1, neg_p2));
            float m4 = fmax(s4, eval_cell(occ_tex, x1,  x2, y1,  y2, p0, p1, neg_p2));
            float m5 = fmax(s5, eval_cell(occ_tex, x2a, x3, y1,  y2, p0, p1, neg_p2));
            float m6 = fmax(s6, eval_cell(occ_tex, x0,  x1, y2a, y3, p0, p1, neg_p2));
            float m7 = fmax(s7, eval_cell(occ_tex, x1,  x2, y2a, y3, p0, p1, neg_p2));
            float m8 = fmax(s8, eval_cell(occ_tex, x2a, x3, y2a, y3, p0, p1, neg_p2));
            d0 = fmin(fmin(fmin(m0, m1), fmin(m2, m3)), fmin(fmin(m4, m5), fmin(fmin(m6, m7), m8)));
        }
    }

    _TEX(_T2fw, (base1 + 96u) >> 5u).write(float4(d0), uint2(x, y));

    float d1 = fmin(d0, simd_shuffle_xor(d0, ushort(8)));
    d1 = fmin(d1, simd_shuffle_xor(d1, ushort(1)));
    if ((flat & 9u) == 0u) {
        _TEX(_T2fw, (base1 + 160u) >> 5u).write(float4(d1), uint2(x >> 1u, y >> 1u));
    }

    float d2 = fmin(d1, simd_shuffle_xor(d1, ushort(16)));
    d2 = fmin(d2, simd_shuffle_xor(d2, ushort(2)));
    if ((flat & 27u) == 0u) {
        _TEX(_T2fw, (base1 + 64u) >> 5u).write(float4(d2), uint2(x >> 2u, y >> 2u));
    }

    float d3 = fmin(d2, simd_shuffle_xor(d2, ushort(4)));
    if (flat == 32u) {
        sg1_min = d3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (flat == 0u) {
        float final_d = fmin(sg1_min, d3);
        _TEX(_T2fw, (base1 + 128u) >> 5u).write(float4(final_d), uint2(x >> 3u, y >> 3u));
    }
}
