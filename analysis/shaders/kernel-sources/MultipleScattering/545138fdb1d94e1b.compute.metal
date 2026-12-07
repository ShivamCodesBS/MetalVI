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

static inline float _mulzc(float c, float x) {
    return (x == 0.0f) ? 0.0f : (c * x);
}

static inline float _zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    uint uo = ua | ub;
    return ((uo & 0x7fffffffu) == 0u) ? as_type<float>(uo) : fmin(a, b);
}

static inline float _zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    uint uo = ua | ub;
    return ((uo & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}

static inline float _med3(float a, float b, float c) {
    float lo = fmin(a, b);
    float hi = fmax(a, b);
    float mid = fmax(lo, fmin(hi, c));
    float nan_fb = fmin(lo, c);
    return (isnan(a) || isnan(b) || isnan(c)) ? nan_fb : mid;
}

static inline float _select_pos_root(float t0, float t1) {
    bool neg0 = (0.0f > t0);
    bool neg1 = (0.0f > t1);
    if (neg0 && neg1) {
        return -1.0f;
    }
    if (neg0) {
        return _zmax(0.0f, t1);
    }
    if (neg1) {
        return _zmax(0.0f, t0);
    }
    return _zmax(0.0f, _zmin(t0, t1));
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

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
    threadgroup float tg_hi[6][32];

    if (_gid.z != 0u) {
        return;
    }

    uint tid = _lid.z; // 0..63
    uint desc_a = _ab.ud[4];
    uint desc_b = _ab.ud[5];

    uint slot_cb = (desc_a + 544u) >> 5u;
    constant _Buf *cb = _BUF(slot_cb);
    device uchar *cp = cb->p;
    ulong clen = cb->meta;

    float bottom_r = _ldcf(cp, clen, 32u);
    float pc_x     = _ldcf(cp, clen, 36u);
    float pc_y     = _ldcf(cp, clen, 40u);
    float pc_z     = _ldcf(cp, clen, 44u);
    float top_r    = _ldcf(cp, clen, 80u);

    float fx = 0.5f + float(_gid.x);
    float fy = 0.5f + float(_gid.y);

    float sun_cos  = fma(0.06451613f, fx, -1.032258f);
    float sun_sin2 = fmin(fmax(fma(-0.0f - sun_cos, sun_cos, 1.0f), 0.0f), 1.0f);
    float sun_cos2 = _mulz(sun_cos, sun_cos);
    float sun_sin  = sqrt(sun_sin2);

    float uv_y   = fmin(fmax(fma(0.032258064f, fy, -0.006129032f), 0.0f), 1.0f);
    float view_r = fma((-0.01f + top_r) - bottom_r, uv_y, bottom_r);

    // Uniform 8x8 spherical direction grid across the 64 threads (all dir components strictly non-zero finite).
    float phi_in = 0.5f + float(tid >> 3u);
    float phi_f  = 0.125f * phi_in;
    float phi_w  = phi_f - rint(phi_f);
    float phi_rad = phi_w * 6.2831855f;
    float cos_phi = cos(phi_rad);
    float sin_phi = sin(phi_rad);

    float th_in  = 0.5f + float(tid & 7u);
    float th_f   = 0.0625f * th_in;
    float th_w   = th_f - rint(th_f);
    float th_rad = th_w * 6.2831855f;
    float dir_z  = cos(th_rad);
    float sin_th = sin(th_rad);

    float dir_x = cos_phi * sin_th;
    float dir_y = sin_phi * sin_th;

    float step_count = (sun_cos > 0.0f) ? 20.0f : 6.0f;

    float r_abs = sqrt(_mulz(view_r, view_r));
    float orig_z;
    if (r_abs > (0.05f + bottom_r)) {
        orig_z = view_r;
    } else {
        float clamped = bottom_r + _med3(r_abs - bottom_r, 0.05f, top_r - bottom_r);
        orig_z = _mulz(clamped, _mulz(view_r, 1.0f / r_abs));
    }

    float orig_z_rel = orig_z - pc_z;
    float neg_pc_x = -0.0f - pc_x;
    float neg_pc_y = -0.0f - pc_y;
    float c_base = fma(orig_z_rel, orig_z_rel, fma(pc_y, pc_y, _mulz(pc_x, pc_x)));
    float a_ray  = fma(dir_z, dir_z, fma(dir_x, dir_x, dir_y * dir_y));
    float b_ray  = 2.0f * fma(orig_z_rel, dir_z, fma(neg_pc_x, dir_x, -0.0f - _mulz(pc_y, dir_y)));
    float neg_b_ray = -0.0f - b_ray;
    float four_a = 4.0f * a_ray;
    float b_ray2 = _mulz(b_ray, b_ray);
    float r_bot2 = _mulz(bottom_r, bottom_r);
    float inv2a  = 1.0f / (a_ray + a_ray);

    float c_bot = fma(bottom_r, -0.0f - bottom_r, c_base);
    float disc_bot = fma(b_ray, b_ray, -0.0f - _mulz(four_a, c_bot));
    float t_bot = -1.0f;
    if (!(0.0f > disc_bot)) {
        float sq = sqrt(disc_bot);
        t_bot = _select_pos_root(_mulz(neg_b_ray - sq, inv2a), _mulz(sq - b_ray, inv2a));
    }

    float r_top2 = _mulz(top_r, top_r);
    float c_top = fma(-0.0f - top_r, top_r, c_base);
    float disc_top = fma(-0.0f - four_a, c_top, b_ray2);
    float t_top = -1.0f;
    if (!(0.0f > disc_top)) {
        float sq = sqrt(disc_top);
        t_top = _select_pos_root(_mulz(neg_b_ray - sq, inv2a), _mulz(sq - b_ray, inv2a));
    }

    float t_sel = (0.0f < t_bot)
        ? ((0.0f < t_top) ? _zmin(t_top, t_bot) : 0.0f)
        : _zmax(0.0f, t_top);
    float t_max = _zmin(1000000.0f, t_sel);

    float Lx = 0.0f, Ly = 0.0f, Lz = 0.0f;
    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;

    if (0.0f < t_max) {
        float inv_neg_hr = 1.0f / (-0.0f - _ldcf(cp, clen, 48u));
        float ray_r = _ldcf(cp, clen, 52u);
        float ray_g = _ldcf(cp, clen, 56u);
        float ray_b = _ldcf(cp, clen, 60u);
        float inv_neg_hm = 1.0f / (-0.0f - _ldcf(cp, clen, 64u));
        float mie_sr = _ldcf(cp, clen, 68u);
        float mie_sg = _ldcf(cp, clen, 72u);
        float mie_sb = _ldcf(cp, clen, 76u);
        float mie_er = _ldcf(cp, clen, 96u)  + mie_sr;
        float mie_eg = _ldcf(cp, clen, 100u) + mie_sg;
        float mie_eb = _ldcf(cp, clen, 104u) + mie_sb;

        float oz_w  = _ldcf(cp, clen, 112u);
        float oz_c0 = _ldcf(cp, clen, 116u);
        float oz_s0 = _ldcf(cp, clen, 120u);
        float oz_c1 = _ldcf(cp, clen, 124u);
        float oz_s1 = _ldcf(cp, clen, 128u);
        float oz_er = _ldcf(cp, clen, 132u);
        float oz_eg = _ldcf(cp, clen, 136u);
        float oz_eb = _ldcf(cp, clen, 140u);

        float h_diff = _zmax(0.0f, r_top2 - r_bot2);
        float inv_h_sqrt = rsqrt(h_diff);
        float h_sqrt = sqrt(h_diff);

        float a_sun = sun_sin2 + sun_cos2;
        float four_a_sun = _mulzc(4.0f, a_sun);
        float inv2a_sun = 1.0f / (a_sun + a_sun);
        float inv_steps = 1.0f / step_count;

        uint slot_trans = (desc_b + 32u) >> 5u;
        _T2fs trans_tex = _TEX(_T2fs, slot_trans);
        sampler smp0 = _ab.ss[0].s;

        float Tx = 1.0f, Ty = 1.0f, Tz = 1.0f;
        float t_prev = 0.0f;
        float step_f = 0.0f;
        uint n_steps = (sun_cos > 0.0f) ? 20u : 6u;

        for (uint iter = 0u; iter < n_steps; ++iter) {
            float frac_t = (0.5f + step_f) * inv_steps;
            float t_cur  = frac_t * t_max;
            float dt     = fma(frac_t, t_max, -0.0f - t_prev);

            float px = t_cur * dir_x;
            float py = t_cur * dir_y;
            float pz = fma(t_cur, dir_z, orig_z);

            float p_len2 = fma(pz, pz, fma(px, px, py * py));
            float inv_p_len = rsqrt(p_len2);
            float p_len = sqrt(p_len2);

            float up_z = _mulz(pz, inv_p_len);
            float up_y = _mulz(py, inv_p_len);
            float cos_zen = fma(sun_sin, up_y, _mulz(sun_cos, up_z));

            float rho = sqrt(_zmax(0.0f, p_len2 - r_bot2));
            float d_min = top_r - p_len;
            float d_max = (h_sqrt - d_min) + rho;
            float d_val = _zmax(0.0f, fma(-0.0f - cos_zen, p_len, sqrt(fma(p_len2, fma(cos_zen, cos_zen, -1.0f), r_top2))));

            float u_trans = _mulz(d_val - d_min, 1.0f / d_max);
            float v_trans = _mulz(rho, inv_h_sqrt);
            float3 trans_sun = trans_tex.sample(smp0, float2(u_trans, v_trans), level(0.0f)).xyz;

            float alt = p_len - bottom_r;
            float log2e_alt = _mulzc(1.442695f, alt);
            float exp_r = exp2(_mulz(log2e_alt, inv_neg_hr));
            float exp_m = exp2(_mulz(log2e_alt, inv_neg_hm));

            float oz_raw = (oz_w > alt) ? fma(oz_s0, alt, oz_c0) : fma(oz_s1, alt, oz_c1);
            float oz_d = fmin(fmax(_zmax(oz_raw, oz_raw), 0.0f), 1.0f);

            float rs_r = _mulz(ray_r, exp_r);
            float rs_g = _mulz(ray_g, exp_r);
            float rs_b = _mulz(ray_b, exp_r);

            float ss_r = fma(mie_sr, exp_m, rs_r);
            float ss_g = fma(mie_sg, exp_m, rs_g);
            float ss_b = fma(mie_sb, exp_m, rs_b);

            float st_r = fma(oz_er, oz_d, fma(mie_er, exp_m, rs_r));
            float st_g = fma(oz_eg, oz_d, fma(mie_eg, exp_m, rs_g));
            float st_b = fma(oz_eb, oz_d, fma(mie_eb, exp_m, rs_b));

            float neg_log2e_dt = _mulzc(-1.442695f, dt);
            float ts_r = exp2(_mulz(neg_log2e_dt, st_r));
            float ts_g = exp2(_mulz(neg_log2e_dt, st_g));
            float ts_b = exp2(_mulz(neg_log2e_dt, st_b));

            float py_rel = fma(t_cur, dir_y, neg_pc_y);
            float pz_rel = pz - pc_z;
            float px_rel = fma(t_cur, dir_x, neg_pc_x);
            float b_sun = 2.0f * fma(py_rel, sun_sin, _mulz(sun_cos, pz_rel));
            float p_rel2 = fma(pz_rel, pz_rel, fma(px_rel, px_rel, _mulz(py_rel, py_rel)));
            float disc_sun = fma(b_sun, b_sun, -0.0f - _mulz(four_a_sun, p_rel2 - r_bot2));
            float vis = 1.0f;
            if ((0.0f != a_sun) && !(0.0f > disc_sun)) {
                float sq = sqrt(disc_sun);
                float t_s = _select_pos_root(_mulz((-0.0f - b_sun) - sq, inv2a_sun), _mulz(sq - b_sun, inv2a_sun));
                if (0.0f < t_s) {
                    vis = 0.0f;
                }
            }

            float inv_sr = 1.0f / st_r;
            float inv_sg = 1.0f / st_g;
            float inv_sb = 1.0f / st_b;

            float f_sr = _mulz(fma(ss_r, -0.0f - ts_r, ss_r), inv_sr);
            float f_sg = _mulz(fma(-0.0f - ts_g, ss_g, ss_g), inv_sg);
            float f_sb = _mulz(fma(-0.0f - ts_b, ss_b, ss_b), inv_sb);

            float in_r = _mulz(_mulzc(0.07957747f, ss_r), trans_sun.x);
            float in_g = _mulz(_mulzc(0.07957747f, ss_g), trans_sun.y);
            float in_b = _mulz(_mulzc(0.07957747f, ss_b), trans_sun.z);

            float l_sr, l_sg, l_sb;
            if (vis != 0.0f) {
                l_sr = _mulz(fma(in_r, 1.0f, -0.0f - _mulz(in_r, ts_r)), inv_sr);
                l_sg = _mulz(fma(in_g, 1.0f, -0.0f - _mulz(in_g, ts_g)), inv_sg);
                l_sb = _mulz(fma(in_b, 1.0f, -0.0f - _mulz(in_b, ts_b)), inv_sb);
            } else {
                l_sr = _mulz(fma(in_r, 0.0f, -0.0f), inv_sr);
                l_sg = _mulz(fma(in_g, 0.0f, -0.0f), inv_sg);
                l_sb = _mulz(fma(in_b, 0.0f, -0.0f), inv_sb);
            }

            Fx = fma(f_sr, Tx, Fx);
            Fy = fma(f_sg, Ty, Fy);
            Fz = fma(f_sb, Tz, Fz);
            Lx = fma(l_sr, Tx, Lx);
            Ly = fma(l_sg, Ty, Ly);
            Lz = fma(l_sb, Tz, Lz);
            Tx = _mulz(ts_r, Tx);
            Ty = _mulz(ts_g, Ty);
            Tz = _mulz(ts_b, Tz);

            step_f = 1.0f + step_f;
            t_prev = t_cur;
        }

        Fx = 0.19634955f * Fx;
        Fy = 0.19634955f * Fy;
        Fz = 0.19634955f * Fz;
        Lx = 0.19634955f * Lx;
        Ly = 0.19634955f * Ly;
        Lz = 0.19634955f * Lz;
    }

    // Exact 6-stage binary-tree sum across the 64 threads with ONE barrier + SIMD shuffles.
    if (_sg == 1u) {
        tg_hi[0][_lane] = Lx;
        tg_hi[1][_lane] = Ly;
        tg_hi[2][_lane] = Lz;
        tg_hi[3][_lane] = Fx;
        tg_hi[4][_lane] = Fy;
        tg_hi[5][_lane] = Fz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u) {
        Lx = Lx + tg_hi[0][_lane];
        Ly = Ly + tg_hi[1][_lane];
        Lz = Lz + tg_hi[2][_lane];
        Fx = Fx + tg_hi[3][_lane];
        Fy = Fy + tg_hi[4][_lane];
        Fz = Fz + tg_hi[5][_lane];

        for (ushort delta = 16; delta >= 1; delta >>= 1) {
            Lx = Lx + simd_shuffle_down(Lx, delta);
            Ly = Ly + simd_shuffle_down(Ly, delta);
            Lz = Lz + simd_shuffle_down(Lz, delta);
            Fx = Fx + simd_shuffle_down(Fx, delta);
            Fy = Fy + simd_shuffle_down(Fy, delta);
            Fz = Fz + simd_shuffle_down(Fz, delta);
        }

        if (_lane == 0u) {
            float pack_flag = _ldcf(cp, clen, 208u);

            float ms_r = _mulz(_mulzc(0.07957747f, Lx), 1.0f / fma(-0.07957747f, Fx, 1.0f));
            float ms_g = _mulz(_mulzc(0.07957747f, Ly), 1.0f / fma(-0.07957747f, Fy, 1.0f));
            float ms_b = _mulz(_mulzc(0.07957747f, Lz), 1.0f / fma(-0.07957747f, Fz, 1.0f));

            uint ox = uint(fx);
            uint oy = uint(fy);

            if (pack_flag == 0.0f) {
                uint slot_out = (desc_b + 96u) >> 5u;
                _TEX(_T2fw, slot_out).write(float4(ms_r, ms_g, ms_b, 1.0f), uint2(ox, oy));
            } else {
                float cr = _med3(ms_r, 0.0f, 65408.0f);
                float cg = _med3(ms_g, 0.0f, 65408.0f);
                float cb_c = _med3(ms_b, 0.0f, 65408.0f);

                float mx = _zmax(_zmax(_zmax(1.5258789e-5f, cr), cg), cb_c);
                uint exp_bits = (as_type<uint>(mx) + 125845504u) & 0x7f800000u;
                float bias = as_type<float>(exp_bits);

                uint rb = as_type<uint>(bias + cr);
                uint gb = as_type<uint>(bias + cg);
                uint bb = as_type<uint>(bias + cb_c);

                uint packed = ((exp_bits << 4u) + 0x10000000u) | (bb << 18u) | (gb << 9u) | (rb & 511u);
                float pf = as_type<float>(packed);
                uint slot_out = (desc_b + 64u) >> 5u;
                _TEX(_T2fw, slot_out).write(float4(pf, pf, pf, pf), uint2(ox, oy));
            }
        }
    }
}
