#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float _ldcf(device uchar *p, ulong len, uint o) {
    return as_type<float>(_ldc(p, len, o));
}

static inline float _mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float _zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    uint uo = ua | ub;
    return ((uo & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}

static inline float _fract_dx(float x) {
    float f = fract(x);
    return (f >= 1.0f) ? 0.99999994f : f;
}

static inline int _imed3(int a, int b, int c) {
    int lo = min(a, b);
    int hi = max(a, b);
    return max(lo, min(hi, c));
}

static inline uint _udiv_dx(uint n, uint d) {
    if (d != 0u) {
        return n / d;
    }
    uint q = uint((ulong(n) * 0xfffffffful) >> 32ul);
    return q + 2u;
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;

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
    // 8-bin ray histogram across the 2 simdgroups: ZERO TG atomics, ONE barrier!
    threadgroup uint tg_hist[2][8];

    uint desc_a = _ab.ud[4];
    uint desc_b = _ab.ud[5];
    uint tier   = _ab.ud[6];
    bool is_tier0 = (tier == 0u);

    constant _Buf *cb0 = _BUF((desc_a + 4128u) >> 5u);
    device uchar *p0 = cb0->p;
    ulong len0 = cb0->meta;

    uint idx_a = is_tier0 ? 0u : ((tier == 1u) ? 1u : 2u);
    uint idx_b = is_tier0 ? 3u : ((tier == 1u) ? 4u : 5u);
    float f_a = _ldcf(p0, len0, idx_a * 16u);
    float f_b = _ldcf(p0, len0, idx_b * 16u);

    uint subdiv = (f_a < f_b) ? 1u : 2u;
    uint subdiv_shift = (f_a >= f_b) ? 1u : 0u;
    uint tiles_per_entry = subdiv * subdiv;

    uint tile_entry_idx = (tiles_per_entry == 1u) ? _gid.x : (_gid.x >> 2u);
    uint sub_idx        = (tiles_per_entry == 1u) ? 0u     : (_gid.x & 3u);

    uint tile_hdr = as_type<uint>(_TEX(_Tbfr, desc_b >> 5u).read(tile_entry_idx).x);
    uint tile_x = tile_hdr & 0xffffu;
    uint tile_y = tile_hdr >> 16u;

    uint sub_x = sub_idx & (subdiv - 1u);
    uint sub_y = sub_idx >> subdiv_shift;

    uint px = tile_x + (sub_x << 3u) + _lid.x;
    uint py = tile_y + (sub_y << 3u) + _lid.y;
    float fpx_raw = float(px);
    float fpy_raw = float(py);

    uint tier_off = tier << 4u;
    float dim_x = _ldcf(p0, len0, tier_off);
    float dim_y = _ldcf(p0, len0, tier_off + 4u);
    bool in_bounds = !(dim_x <= fpx_raw) && !(dim_y <= fpy_raw);

    _T2fw tex_rw = _TEX(_T2fw, (desc_b + 288u) >> 5u);
    tex_rw.fence();
    uint packed = in_bounds ? as_type<uint>(tex_rw.read(uint2(px, py), 0u).x) : 0xffffffffu;
    uint top2 = packed >> 30u;
    bool active_px = in_bounds && (packed != 0xffffffffu) && ((top2 & 2u) != 0u);

    uint cell_sz_u = _ldc(p0, len0, 11u * 16u + 4u);
    uint grid_off  = (tier + 49u) << 4u;
    uint grid_w    = _ldc(p0, len0, grid_off);
    uint grid_h    = _ldc(p0, len0, grid_off + 4u);

    bool has_ray = false;
    uint bin = 0u;

    if (simd_any(active_px)) {
        constant _Buf *cb1 = _BUF((desc_b + 96u) >> 5u);
        device uchar *p1 = cb1->p;
        ulong len1 = cb1->meta;

        float inv_res_x = _ldcf(p1, len1, 76u);
        float inv_res_y = _ldcf(p1, len1, 80u);

        bool same_res = (f_a == f_b);
        uint scale_x = 1u, scale_y = 1u, joff_x = 0u, joff_y = 0u;
        if (!same_res) {
            float inv_w = _ldcf(p0, len0, tier_off + 8u);
            float inv_h = _ldcf(p0, len0, tier_off + 12u);
            uint src_off = (tier + 3u) << 4u;
            scale_x = uint(rint(_mulz(inv_w, _ldcf(p0, len0, src_off))));
            scale_y = uint(rint(_mulz(inv_h, _ldcf(p0, len0, src_off + 4u))));
            uint j_off = (tier + 32u) << 4u;
            joff_x = _ldc(p0, len0, j_off);
            joff_y = _ldc(p0, len0, j_off + 4u);
        }

        if (active_px) {
            uint sx = px, sy = py;
            if (!same_res) {
                uint base_x = scale_x * px;
                uint base_y = scale_y * py;
                uint h0 = base_y * 1664525u + 1013904223u;
                uint h1 = (h0 + base_x) * 1664525u + 1013904223u;
                uint h2 = h1 * 1664525u + h0;
                uint h3 = (h2 >> 16u) ^ h2;
                uint h4 = ((h1 >> 16u) ^ h1) + h3 * 1664525u;
                uint h5 = h4 * 1664525u + h3;
                sx = base_x + ((((h4 >> 16u) ^ h4) + joff_x) & 1u);
                sy = base_y + ((((h5 >> 16u) ^ h5) + joff_y) & 1u);
            }

            float fpx = 0.5f + float(sx);
            float fpy = 0.5f + float(sy);

            float uv_x = _mulz(inv_res_x, fpx);
            float uv_y = _mulz(inv_res_y, fpy);
            float ndc_x = fma(uv_x, 2.0f, -1.0f);
            float ndc_y = fma(uv_y, -2.0f, 1.0f);

            float vx = fma(_ldcf(p1, len1, 16u), ndc_x, fma(_ldcf(p1, len1, 20u), ndc_y, _ldcf(p1, len1, 24u)));
            float vy = fma(_ldcf(p1, len1, 28u), ndc_x, fma(_ldcf(p1, len1, 32u), ndc_y, _ldcf(p1, len1, 36u)));
            float vz = fma(_ldcf(p1, len1, 40u), ndc_x, fma(_ldcf(p1, len1, 44u), ndc_y, _ldcf(p1, len1, 48u)));
            float inv_v = rsqrt(fma(vz, vz, fma(vx, vx, _mulz(vy, vy))));
            float vdx = _mulz(inv_v, vx);
            float vdy = _mulz(inv_v, vy);
            float vdz = _mulz(inv_v, vz);

            // Decode octahedral normal from bits 0..23 of packed word.
            float ox = fma(0.0004884005f, float(packed & 4095u), -1.0f);
            float oy = fma(0.0004884005f, float((packed >> 12u) & 4095u), -1.0f);
            float oz = (1.0f - fabs(ox)) - fabs(oy);
            float t_oct = fmin(fmax(-0.0f - oz, 0.0f), 1.0f);
            float nx_u = ((0.0f <= ox) ? (-0.0f - t_oct) : t_oct) + ox;
            float ny_u = ((0.0f <= oy) ? (-0.0f - t_oct) : t_oct) + oy;
            float inv_n = rsqrt(fma(oz, oz, fma(nx_u, nx_u, ny_u * ny_u)));
            float nx = nx_u * inv_n;
            float ny = ny_u * inv_n;
            float nz = inv_n * oz;

            // Reflected ray direction.
            float two_dot = 2.0f * fma(vdz, nz, fma(vdx, nx, _mulz(vdy, ny)));
            float rx = fma(inv_v, vx, -0.0f - _mulz(two_dot, nx));
            float ry = fma(inv_v, vy, -0.0f - _mulz(ny, two_dot));
            float rz = fma(inv_v, vz, -0.0f - _mulz(two_dot, nz));

            bool force_emit = (((packed >> 29u) & 1u) == 1u);
            bool emit_ray = true;

            if (!force_emit) {
                // 3-channel spatial hash (all outputs finite in [0, 1)).
                uint x24 = sx & 0x00ffffffu;
                uint y24 = sy & 0x00ffffffu;
                uint t0  = x24 * 12616645u;
                uint s0  = t0 + 1013904223u;
                uint s1  = y24 * 12616645u + 1013904223u;
                uint s2  = ((t0 + 1289706101u) & 0x00ffffffu) * 12616645u + 1013904223u;

                uint a0 = (s1 & 0x00ffffffu) * (s2 & 0x00ffffffu) + s0;
                uint a1 = (a0 & 0x00ffffffu) * (s2 & 0x00ffffffu) + s1;
                uint a2 = (a0 & 0x00ffffffu) * (a1 & 0x00ffffffu) + s2;

                uint b0 = (a0 >> 12u) ^ a0;
                uint b1 = (a1 >> 12u) ^ a1;
                uint b2 = (a2 >> 12u) ^ a2;

                uint c0 = (b1 & 0x00ffffffu) * (b2 & 0x00ffffffu) + b0;
                uint c1 = (c0 & 0x00ffffffu) * (b2 & 0x00ffffffu) + b1;
                uint c2 = (c0 & 0x00ffffffu) * (c1 & 0x00ffffffu) + b2;

                float rnd0 = 5.9604645e-8f * float(c0 & 0x00ffffffu);
                float rnd1 = 5.9604645e-8f * float(c1 & 0x00ffffffu);
                float rnd2 = 5.9604645e-8f * float(c2 & 0x00ffffffu);

                float inv_cell_sz = 1.0f / float(cell_sz_u);
                float cx_f = _zmax(0.0f, fma(fpx_raw, inv_cell_sz, -0.5f));
                float cy_f = _zmax(0.0f, fma(fpy_raw, inv_cell_sz, -0.5f));
                uint cx_i = uint(int(cx_f)) + uint(_fract_dx(cx_f) > rnd0);
                uint cy_i = uint(int(cy_f)) + uint(_fract_dx(cy_f) > rnd1);

                uint cx_c = uint(_imed3(int(cx_i), 0, int(grid_w - 1u)));
                uint cy_c = uint(_imed3(int(cy_i), 0, int(grid_h - 1u)));
                uint cell_idx = grid_w * cy_c + cx_c;

                uint total_cnt = as_type<uint>(_TEX(_Tbfr, (desc_b + 32u) >> 5u).read(0u).x);
                uint cell_cnt  = as_type<uint>(_TEX(_Tbfr, (desc_b + 64u) >> 5u).read(cell_idx).x);

                uint b35_off = (tier + 35u) << 4u;
                float q0 = fmin(fmax(_mulz(_ldcf(p0, len0, b35_off), 1.0f / float(total_cnt)), 0.0f), 1.0f);
                float q1 = fmin(fmax(_mulz(_mulz(_ldcf(p0, len0, b35_off + 4u), q0), 1.0f / float(cell_cnt)), 0.0f), 1.0f);
                uint q_level = min(uint(4.0f * q1), 3u);

                sampler smp0 = _ab.ss[0].s;

                if (is_tier0 && (q_level > 0u)) {
                    float4 mg = _TEX(_T2fs, (desc_b + 128u) >> 5u).gather(smp0, float2(uv_x, uv_y), int2(0), component::x);
                    uint g_and = as_type<uint>(mg.x) & as_type<uint>(mg.y) & as_type<uint>(mg.z) & as_type<uint>(mg.w);
                    uint lim = ((g_and & 2u) == 0u) ? (3u ^ ((g_and << 1u) & 2u)) : 0u;
                    q_level = min(q_level, lim);
                }

                if (_ldc(p0, len0, 43u * 16u + 8u) != 0u) {
                    if (q_level > 0u) {
                        uint ang_off = (tier + 13u) << 4u;
                        float vdotr = fma(vdz, rz, fma(vdx, rx, _mulz(vdy, ry)));
                        float at = fmin(fmax(fma(_ldcf(p0, len0, ang_off), fma(vdotr, 0.5f, 0.5f), _ldcf(p0, len0, ang_off + 4u)), 0.0f), 1.0f);
                        float at3 = 3.0f * at;
                        float at_f = _fract_dx(at3);
                        uint at_i = uint(at3);
                        float prob = fmin(fmax(3.030303f * (-0.33f + at_f), 0.0f), 1.0f);
                        uint ang_lim = (rnd2 > prob) ? at_i : min(1u + at_i, 3u);
                        q_level = min(q_level, ang_lim);
                    }

                    if (is_tier0) {
                        if ((q_level > 1u) && (top2 != 3u)) {
                            uint m160 = as_type<uint>(_TEX(_T2fs, (desc_b + 160u) >> 5u).read(uint2(sx, sy), 0u).y);
                            if ((m160 & 112u) == 48u) {
                                q_level = 1u;
                            }
                        }
                        if (q_level == 0u) {
                            uint m1792 = as_type<uint>(_TEX(_T2fs, (desc_a + 1792u) >> 5u).read(uint2(sx, sy), 0u).y);
                            if ((m1792 & 7u) == 2u) {
                                q_level = 1u;
                            }
                        }
                    }
                }

                if (is_tier0 && (q_level < 3u)) {
                    float2 mv = _TEX(_T2fs, (desc_a + 2112u) >> 5u).read(uint2(sx, sy), 0u).xy;
                    float prev_u = _mulz(inv_res_x, mv.x + fpx);
                    float prev_v = _mulz(inv_res_y, mv.y + fpy);
                    if ((0.0f < prev_u) && (0.0f < prev_v) && (1.0f > prev_u) && (1.0f > prev_v)) {
                        float d_bias = _ldcf(p0, len0, 48u * 16u + 4u);
                        float4 dg = _TEX(_T2fs, (desc_b + 192u) >> 5u).gather(smp0, float2(prev_u, prev_v), int2(0), component::x);
                        float d_cur = _TEX(_T2fs, (desc_b + 224u) >> 5u).read(uint2(px, py), 0u).x;

                        float d0 = d_bias + fabs(dg.x);
                        float d1 = d_bias + fabs(dg.y);
                        float d2 = d_bias + fabs(dg.z);
                        float d3 = d_bias + fabs(dg.w);

                        bool match =
                            (0.125f > _mulz(fabs(d_cur - d1), 1.0f / _zmax(0.0001f, d1))) ||
                            (0.125f > _mulz(fabs(d_cur - d0), 1.0f / _zmax(0.0001f, d0))) ||
                            (0.125f > _mulz(fabs(d_cur - d2), 1.0f / _zmax(0.0001f, d2))) ||
                            (0.125f > _mulz(fabs(d_cur - d3), 1.0f / _zmax(0.0001f, d3)));
                        if (!match) {
                            q_level = 3u;
                        }
                    } else {
                        q_level = 3u;
                    }
                }

                if (q_level < 3u) {
                    uint fb = _ldc(p0, len0, 24u * 16u);
                    uint cx = (fb >> 2u) + px;
                    uint cy = (fb >> 3u) + py;
                    if (q_level == 2u) {
                        emit_ray = (((cx | cy) & 1u) != 0u);
                    } else if (q_level == 1u) {
                        emit_ray = ((~(cx ^ cy) & 1u) != 0u);
                    } else {
                        emit_ray = ((~(cx | cy) & 1u) != 0u);
                    }
                }
            }

            if (emit_ray) {
                float l1 = (fabs(ry) + fabs(rx)) + fabs(rz);
                float inv_l1 = 1.0f / l1;
                float r_ox = _mulz(rx, inv_l1);
                float r_oy = _mulz(ry, inv_l1);
                float fold = fmin(fmax(_mulz(rz, -0.0f - inv_l1), 0.0f), 1.0f);
                float fx = fma(rx, inv_l1, (0.0f <= r_ox) ? fold : (-0.0f - fold));
                float fy = fma(ry, inv_l1, (0.0f <= r_oy) ? fold : (-0.0f - fold));
                float ux = fma(fx, 0.5f, 0.5f);
                float uy = fma(fy, 0.5f, 0.5f);

                uint quad = 0u;
                if ((0.5f < ux) && (0.5f < uy)) quad = 1u;
                if ((0.5f > ux) && (0.5f < uy)) quad = 2u;
                if ((0.5f < ux) && (0.5f > uy)) quad = 3u;

                float hemi = fma(0.5f, fabs(fx) + -0.5f, (fabs(fy) + -0.5f) * 0.5f);
                bin = (0.0f < hemi) ? (4u | quad) : quad;
                has_ray = true;
            }

            uint out_packed = emit_ray ? (packed & ~0x20000000u) : (packed | 0x20000000u);
            float out_f = as_type<float>(out_packed);
            tex_rw.write(float4(out_f, out_f, out_f, out_f), uint2(px, py));
        }
    }

    // Ballot-based 8-bin histogram across the 2 simdgroups: ZERO TG atomics, 1 barrier!
    uint m_act = uint(uint64_t(simd_ballot(has_ray)));
    if (m_act != 0u) {
        uint m_b0 = uint(uint64_t(simd_ballot(has_ray && ((bin & 1u) != 0u))));
        uint m_b1 = uint(uint64_t(simd_ballot(has_ray && ((bin & 2u) != 0u))));
        uint m_b2 = uint(uint64_t(simd_ballot(has_ray && ((bin & 4u) != 0u))));
        if (_lane < 8u) {
            uint m = m_act;
            m &= ((_lane & 1u) != 0u) ? m_b0 : ~m_b0;
            m &= ((_lane & 2u) != 0u) ? m_b1 : ~m_b1;
            m &= ((_lane & 4u) != 0u) ? m_b2 : ~m_b2;
            tg_hist[_sg][_lane] = popcount(m);
        }
    } else if (_lane < 8u) {
        tg_hist[_sg][_lane] = 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint flat = (_lid.y << 3u) + _lid.x;
    if (in_bounds && (flat < 8u)) {
        uint bin_cnt = tg_hist[0][flat] + tg_hist[1][flat];
        if (bin_cnt != 0u) {
            uint bx = _udiv_dx(px, cell_sz_u);
            uint by = _udiv_dx(py, cell_sz_u);
            uint bin_word = ((grid_w * by + bx) << 3u) + flat;
            constant _Buf *b_bin = _BUF((desc_b + 256u) >> 5u);
            if (bin_word < (uint(b_bin->meta) >> 2u)) {
                atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_uint *>(b_bin->p) + bin_word,
                    bin_cnt,
                    memory_order_relaxed);
            }
        }
    }
}
