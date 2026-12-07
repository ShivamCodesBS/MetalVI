#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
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
    threadgroup uint sg_min[2];
    threadgroup uint sg_max[2];

    uint gx = _gid.x;
    uint gy = _gid.y;
    uint lx = _lid.x;
    uint base = _ab.ud[4];

    constant _Buf *b_cb = _BUF((base + 128u) >> 5u);
    uint tile_dim = _ldc(b_cb->p, b_cb->meta, 8u);
    uint mm_max_q = _ldc(b_cb->p, b_cb->meta, 12u);

    uint tile_area = tile_dim * tile_dim;
    if (tile_area > 262207u) {
        return;
    }

    uint tile_x0 = tile_dim * gx;
    uint tile_y0 = tile_dim * gy;
    bool active = (tile_area > lx);
    bool no_cap = (tile_area <= 262144u);

    uint local_min = 1153138688u; // 1500.0f
    uint local_max = 1140457472u; // 500.0f

    uint in_slot = base >> 5u;
    uint in_w = _TEX(_T2fs, in_slot).get_width();
    uint in_h = _TEX(_T2fs, in_slot).get_height();

    bool fast_div = (tile_dim >= 1u && tile_dim <= 65535u);
    uint rcp = 0u;
    uint init_py = 0u, init_px = 0u;
    uint step_y = 0u, step_x = 0u;
    float s0 = 0.0f;
    bool have_s0 = false;

    if (active) {
        if (fast_div && no_cap) {
            bool no_xy_wrap = (tile_x0 <= 0xffffffffu - tile_dim) && (tile_y0 <= 0xffffffffu - tile_dim);
            uint oob_u = as_type<uint>(1000.0f);
            if (no_xy_wrap && (tile_x0 >= in_w || tile_y0 >= in_h)) {
                local_min = min(local_min, oob_u);
                local_max = max(local_max, oob_u);
            } else {
                init_py = lx / tile_dim;
                init_px = lx - init_py * tile_dim;
                step_y = 64u / tile_dim;
                step_x = 64u - step_y * tile_dim;

                uint valid_end = tile_area;
                if (no_xy_wrap && tile_y0 + tile_dim > in_h) {
                    valid_end = (in_h - tile_y0) * tile_dim;
                    local_min = min(local_min, oob_u);
                    local_max = max(local_max, oob_u);
                }

                uint py = init_py;
                uint px = init_px;
                uint idx = lx;
                if (no_xy_wrap && tile_x0 + tile_dim <= in_w) {
                    while (idx + 192u < valid_end) {
                        uint px0 = px, py0 = py;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                        uint px1 = px, py1 = py;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                        uint px2 = px, py2 = py;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                        uint px3 = px, py3 = py;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }

                        float f0 = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px0, tile_y0 + py0), 0u).x;
                        float f1 = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px1, tile_y0 + py1), 0u).x;
                        float f2 = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px2, tile_y0 + py2), 0u).x;
                        float f3 = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px3, tile_y0 + py3), 0u).x;

                        if (idx == lx) { s0 = f0; have_s0 = true; }

                        uint u0 = as_type<uint>(1000.0f + f0);
                        uint u1 = as_type<uint>(1000.0f + f1);
                        uint u2 = as_type<uint>(1000.0f + f2);
                        uint u3 = as_type<uint>(1000.0f + f3);

                        local_min = min(local_min, min(min(u0, u1), min(u2, u3)));
                        local_max = max(local_max, max(max(u0, u1), max(u2, u3)));
                        idx += 256u;
                    }
                    while (idx < valid_end) {
                        float s = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px, tile_y0 + py), 0u).x;
                        if (idx == lx) { s0 = s; have_s0 = true; }
                        uint uval = as_type<uint>(1000.0f + s);
                        local_min = min(local_min, uval);
                        local_max = max(local_max, uval);
                        idx += 64u;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                    }
                } else {
                    while (idx < valid_end) {
                        uint tx = tile_x0 + px;
                        uint ty = tile_y0 + py;
                        float s = (tx < in_w && ty < in_h) ? _TEX(_T2fs, in_slot).read(uint2(tx, ty), 0u).x : 0.0f;
                        if (idx == lx) { s0 = s; have_s0 = true; }
                        uint uval = as_type<uint>(1000.0f + s);
                        local_min = min(local_min, uval);
                        local_max = max(local_max, uval);
                        idx += 64u;
                        px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                    }
                }
            }
        } else {
            float inv_d = 1.0f / float(tile_dim);
            float rcp_f = (inv_d == 0.0f) ? 0.0f : (4294966800.0f * inv_d);
            uint rcp0 = uint(rcp_f);
            uint rcp_corr = uint((ulong(rcp0) * ulong((0u - tile_dim) * rcp0)) >> 32ul);
            rcp = rcp0 + rcp_corr;

            uint idx = lx;
            for (uint iter = 0u; ; ++iter) {
                uint q = uint((ulong(idx) * ulong(rcp)) >> 32ul);
                uint r = idx - q * tile_dim;
                bool c = (tile_dim <= r);
                q = c ? (q + 1u) : q;
                r = c ? (r - tile_dim) : r;
                bool c2 = (tile_dim <= r);
                uint py = c2 ? (q + 1u) : q;
                uint px = c2 ? (r - tile_dim) : r;

                float s = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px, tile_y0 + py), 0u).x;
                if (iter == 0u) { s0 = s; have_s0 = true; }
                uint uval = as_type<uint>(1000.0f + s);
                local_min = min(local_min, uval);
                local_max = max(local_max, uval);

                uint next_idx = idx + 64u;
                if (tile_area <= next_idx) {
                    break;
                }
                if (iter + 1u >= 4096u) {
                    return;
                }
                idx = next_idx;
            }
        }
    }

    local_min = simd_min(local_min);
    local_max = simd_max(local_max);
    if (_lane == 0u) {
        sg_min[_sg] = local_min;
        sg_max[_sg] = local_max;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gmin = min(sg_min[0], sg_min[1]);
    uint gmax = max(sg_max[0], sg_max[1]);

    float min_f = -1000.0f + as_type<float>(gmin);
    float max_f = -1000.0f + as_type<float>(gmax);
    float range = max_f - min_f;

    uint out_slot = (base + 64u) >> 5u;
    uint out_w = _TEX(_T2fw, out_slot).get_width();
    uint out_h = _TEX(_T2fw, out_slot).get_height();
    uint out_x0 = tile_x0 * tile_dim;

    bool skip_pass2 = no_cap && ((gy >= out_h) || (out_x0 >= out_w && out_x0 <= 0xffffffffu - tile_area));

    if (!skip_pass2 && active) {
        if (1e-5f >= range) {
            uint idx = lx;
            bool no_out_wrap = no_cap && (out_x0 <= 0xffffffffu - tile_area);
            for (uint iter = 0u; ; ++iter) {
                uint ox = out_x0 + idx;
                if (no_out_wrap && ox >= out_w) {
                    break;
                }
                _TEX(_T2fw, out_slot).write(float4(0.0f, 0.0f, 0.0f, 0.0f), uint2(ox, gy));
                uint next_idx = idx + 64u;
                if (tile_area <= next_idx) {
                    break;
                }
                if (iter + 1u >= 4096u) {
                    return;
                }
                idx = next_idx;
            }
        } else {
            uint max_q = _ldc(b_cb->p, b_cb->meta, 16u);
            float scale = mulz(float(max_q), 1.0f / range);

            if (fast_div && no_cap) {
                if (step_y == 0u && step_x == 0u) {
                    init_py = lx / tile_dim;
                    init_px = lx - init_py * tile_dim;
                    step_y = 64u / tile_dim;
                    step_x = 64u - step_y * tile_dim;
                }
                bool no_out_wrap = (out_x0 <= 0xffffffffu - tile_area);
                uint end_idx = no_out_wrap ? min(tile_area, (out_x0 < out_w) ? (out_w - out_x0) : 0u) : tile_area;
                uint py = init_py;
                uint px = init_px;
                uint idx = lx;
                while (idx < end_idx) {
                    float s = (idx == lx && have_s0) ? s0 : _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px, tile_y0 + py), 0u).x;
                    float norm = mulz(s - min_f, scale);
                    uint qval = uint(rint(norm));
                    uint clamped = (max_q < qval) ? max_q : qval;
                    float out_f = as_type<float>(clamped);
                    _TEX(_T2fw, out_slot).write(float4(out_f, out_f, out_f, out_f), uint2(out_x0 + idx, gy));
                    idx += 64u;
                    px += step_x; py += step_y; if (px >= tile_dim) { px -= tile_dim; py += 1u; }
                }
            } else {
                uint idx = lx;
                for (uint iter = 0u; ; ++iter) {
                    float s;
                    if (iter == 0u && have_s0) {
                        s = s0;
                    } else {
                        uint q = uint((ulong(idx) * ulong(rcp)) >> 32ul);
                        uint r = idx - q * tile_dim;
                        bool c = (tile_dim <= r);
                        q = c ? (q + 1u) : q;
                        r = c ? (r - tile_dim) : r;
                        bool c2 = (tile_dim <= r);
                        uint py = c2 ? (q + 1u) : q;
                        uint px = c2 ? (r - tile_dim) : r;
                        s = _TEX(_T2fs, in_slot).read(uint2(tile_x0 + px, tile_y0 + py), 0u).x;
                    }
                    float norm = mulz(s - min_f, scale);
                    uint qval = uint(rint(norm));
                    uint clamped = (max_q < qval) ? max_q : qval;
                    float out_f = as_type<float>(clamped);
                    _TEX(_T2fw, out_slot).write(float4(out_f, out_f, out_f, out_f), uint2(out_x0 + idx, gy));

                    uint next_idx = idx + 64u;
                    if (tile_area <= next_idx) {
                        break;
                    }
                    if (iter + 1u >= 4096u) {
                        return;
                    }
                    idx = next_idx;
                }
            }
        }
    }

    if (lx == 0u) {
        uint half_r_u = _ldc(b_cb->p, b_cb->meta, 20u);
        float half_r = as_type<float>(half_r_u);
        float inv_2r = 1.0f / (half_r + half_r);
        float mm_scale = float(mm_max_q);

        float q_min_f = mulz(mulz(half_r + min_f, inv_2r), mm_scale);
        float q_max_f = mulz(mulz(half_r + max_f, inv_2r), mm_scale);
        uint q_min_u = uint(rint(q_min_f));
        uint q_max_u = uint(rint(q_max_f));
        uint q_min = (q_min_u < mm_max_q) ? q_min_u : mm_max_q;
        uint q_max = (q_max_u < mm_max_q) ? q_max_u : mm_max_q;

        uint mm_slot = (base + 96u) >> 5u;
        float fmin_o = as_type<float>(q_min);
        float fmax_o = as_type<float>(q_max);
        _TEX(_T2fw, mm_slot).write(float4(fmin_o, fmax_o, fmin_o, fmin_o), uint2(gx, gy));
    }
}
