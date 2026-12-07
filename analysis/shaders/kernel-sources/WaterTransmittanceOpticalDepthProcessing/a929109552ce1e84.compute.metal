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

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2))
        ? reinterpret_cast<device uint *>(p) + i
        : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float _ldcf(constant _Buf *b, uint o) {
    return as_type<float>(_ldc(b->p, b->meta, o));
}

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float zmax(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return ((ua | ub) & 0x7fffffffu) == 0u ? as_type<float>(ua & ub) : fmax(a, b);
}

static inline float zmin(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return ((ua | ub) & 0x7fffffffu) == 0u ? as_type<float>(ua | ub) : fmin(a, b);
}

static inline float hg_octave(float g, float neg_cos) {
    const float g2 = g * g + 1.0f;
    const float denom = neg_cos * (g + g) + g2;
    const float num = (-0.0f - g) * g + 1.0f;
    return 0.07957747f * (num * (1.0f / exp2(1.5f * log2(denom))));
}

static inline float hg_3oct(float g, float cos_t, float neg_cos, bool r_form) {
    const float p0 = r_form
        ? (0.07957747f * (((-0.0f - g) * g + 1.0f) * (1.0f / exp2(1.5f * log2(cos_t * (-2.0f * g) + (g * g + 1.0f))))))
        : hg_octave(g, neg_cos);
    const float g1 = 0.5f * g;
    const float p1 = hg_octave(g1, neg_cos);
    const float g2 = 0.5f * g1;
    const float p2 = hg_octave(g2, neg_cos);
    return (0.25f * p2) + ((0.5f * p1) + (p0 + 0.0f));
}

static inline void apply_flags_and_lerp(
    uint flags, float3 def_scat, float3 def_abs,
    constant _Buf *cb_water,
    thread float3 &scat, thread float3 &abs_v)
{
    if ((flags & 40u) == 40u) {
        scat = def_scat * scat;
        abs_v = def_abs * abs_v;
    }
    if ((flags & 16u) != 0u) {
        const float3 t_scat = float3(
            _ldcf(cb_water, 112u * 16u + 0u),
            _ldcf(cb_water, 112u * 16u + 4u),
            _ldcf(cb_water, 112u * 16u + 8u));
        const float alpha = _ldcf(cb_water, 112u * 16u + 12u);
        const float3 t_abs = float3(
            _ldcf(cb_water, 113u * 16u + 0u),
            _ldcf(cb_water, 113u * 16u + 4u),
            _ldcf(cb_water, 113u * 16u + 8u));
        scat  = float3(alpha * (t_scat.x - scat.x)  + scat.x,
                       alpha * (t_scat.y - scat.y)  + scat.y,
                       alpha * (t_scat.z - scat.z)  + scat.z);
        abs_v = float3(alpha * (t_abs.x  - abs_v.x) + abs_v.x,
                       alpha * (t_abs.y  - abs_v.y) + abs_v.y,
                       alpha * (t_abs.z  - abs_v.z) + abs_v.z);
    }
}

static inline void eval_water_props(
    uint base0, uint mat_id, float world_x, float world_y,
    uint flags, float3 def_scat, float3 def_abs,
    constant _Buf *cb_water, constant uchar *_rh, constant _AB &_ab,
    thread float3 &scatter, thread float3 &ext)
{
    const bool use_default = ((flags & 8u) == 0u);
    if (int(mat_id) >= 0) {
        if (use_default) {
            float3 scatA = def_scat, absA = def_abs;
            apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scatA, absA);
            scatter = scatA;
            ext = float3(zmax(absA.x, scatA.x), zmax(absA.y, scatA.y), zmax(absA.z, scatA.z));
        } else {
            constant _Buf *cb_mat = _BUF((base0 + 32u) >> 5u);
            const uint moff = mat_id * 64u;
            const uint mflag = _ldc(cb_mat->p, cb_mat->meta, moff + 24u);
            if (mflag == 0u) {
                float3 scatA = float3(0.0f), absA = float3(0.0f);
                apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scatA, absA);
                scatter = scatA;
                ext = float3(zmax(absA.x, scatA.x), zmax(absA.y, scatA.y), zmax(absA.z, scatA.z));
            } else {
                float3 scatA = float3(_ldcf(cb_mat, moff + 0u),  _ldcf(cb_mat, moff + 4u),  _ldcf(cb_mat, moff + 8u));
                float3 absA  = float3(_ldcf(cb_mat, moff + 12u), _ldcf(cb_mat, moff + 16u), _ldcf(cb_mat, moff + 20u));
                if (((mflag >> 1u) & 1u) == 1u) {
                    float3 scatB = float3(_ldcf(cb_mat, moff + 32u), _ldcf(cb_mat, moff + 36u), _ldcf(cb_mat, moff + 40u));
                    float3 absB  = float3(_ldcf(cb_mat, moff + 44u), _ldcf(cb_mat, moff + 48u), _ldcf(cb_mat, moff + 52u));
                    const float blend_val = 0.0f * _ldcf(cb_mat, moff + 28u);
                    apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scatA, absA);
                    apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scatB, absB);
                    const float3 extA = float3(zmax(absA.x, scatA.x), zmax(absA.y, scatA.y), zmax(absA.z, scatA.z));
                    const float3 extB = float3(zmax(absB.x, scatB.x), zmax(absB.y, scatB.y), zmax(absB.z, scatB.z));
                    const float w = fmin(fmax(zmax(blend_val, blend_val), 0.0f), 1.0f);
                    scatter = float3((scatB.x - scatA.x) * w + scatA.x,
                                     (scatB.y - scatA.y) * w + scatA.y,
                                     (scatB.z - scatA.z) * w + scatA.z);
                    ext     = float3((extB.x  - extA.x)  * w + extA.x,
                                     (extB.y  - extA.y)  * w + extA.y,
                                     (extB.z  - extA.z)  * w + extA.z);
                } else {
                    apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scatA, absA);
                    scatter = scatA;
                    ext = float3(zmax(absA.x, scatA.x), zmax(absA.y, scatA.y), zmax(absA.z, scatA.z));
                }
            }
        }
    } else {
        float3 scat, abs_v;
        if (use_default) {
            scat = def_scat;
            abs_v = def_abs;
        } else {
            constant _Buf *cb_map = _BUF((base0 + 5760u) >> 5u);
            const float r0x = _ldcf(cb_map, 0u),  r0y = _ldcf(cb_map, 4u);
            const float r0w = _ldcf(cb_map, 8u),  r0h = _ldcf(cb_map, 12u);
            const float r1x = _ldcf(cb_map, 16u), r1y = _ldcf(cb_map, 20u);
            const float r1w = _ldcf(cb_map, 24u), r1h = _ldcf(cb_map, 28u);

            const float cx = 0.5f * r1w + r1x;
            const float cy = 0.5f * r1h + r1y;
            const float ux = fmin(fmax(fabs(world_x - cx) * (1.0f / (r1w * 0.5f)), 0.0f), 1.0f);
            const float uy = fmin(fmax(fabs(world_y - cy) * (1.0f / (r1h * 0.5f)), 0.0f), 1.0f);
            const float u_max = zmax(ux, uy);
            const float t = fmin(fmax(5.0000005f * (-0.8f + u_max), 0.0f), 1.0f);
            const float s = t * (t * (-2.0f * t + 3.0f));

            const float2 uv0 = float2((world_x - r0x) * (1.0f / r0w), (-0.0f - (world_y - r0y)) * (1.0f / r0h) + 1.0f);
            const float2 uv1 = float2((world_x - r1x) * (1.0f / r1w), (-0.0f - (world_y - r1y)) * (1.0f / r1h) + 1.0f);

            const sampler smp1 = _ab.ss[1].s;
            const float4 sc0 = _TEX(_T2fs, (base0 + 2144u) >> 5u).sample(smp1, uv0, level(0.0f));
            const float4 sc1 = _TEX(_T2fs, (base0 + 3712u) >> 5u).sample(smp1, uv1, level(0.0f));
            const float4 ab0 = _TEX(_T2fs, (base0 + 1760u) >> 5u).sample(smp1, uv0, level(0.0f));
            const float4 ab1 = _TEX(_T2fs, (base0 + 4992u) >> 5u).sample(smp1, uv1, level(0.0f));

            const float sc_a = (sc0.w - sc1.w) * s + sc1.w;
            scat = float3(((sc0.x - sc1.x) * s + sc1.x) * sc_a,
                          ((sc0.y - sc1.y) * s + sc1.y) * sc_a,
                          ((sc0.z - sc1.z) * s + sc1.z) * sc_a);

            const float ab_a = (ab0.w - ab1.w) * s + ab1.w;
            abs_v = float3(((ab0.x - ab1.x) * s + ab1.x) * ab_a,
                           ((ab0.y - ab1.y) * s + ab1.y) * ab_a,
                           ((ab0.z - ab1.z) * s + ab1.z) * ab_a);
        }
        apply_flags_and_lerp(flags, def_scat, def_abs, cb_water, scat, abs_v);
        scatter = scat;
        ext = float3(zmax(abs_v.x, scat.x), zmax(abs_v.y, scat.y), zmax(abs_v.z, scat.z));
    }
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint sg_cnt[2];
    threadgroup float2 sg1_res;

    const uint tid = (_sg << 5u) + _lane;
    const uint lx = tid & 7u;
    const uint ly = (tid >> 3u) & 7u;

    const uint base0 = _ab.ud[4];
    const uint base1 = _ab.ud[5];

    const uint hx = (_gid.x << 3u) + lx;
    const uint hy = (_gid.y << 3u) + ly;
    const uint fx = hx << 1u;
    const uint fy = hy << 1u;
    const uint my_raw = (hy >> 3u) & 0x0fffffffu;

    constant _Buf *cb_g0 = _BUF((base0 + 768u) >> 5u);
    const uint mask_w = _ldc(cb_g0->p, cb_g0->meta, 900u);
    const uint mask_h = _ldc(cb_g0->p, cb_g0->meta, 904u);

    constant _Buf *cb_pass = _BUF((base1 + 160u) >> 5u);
    const float inv_w = _ldcf(cb_pass, 0u);
    const float inv_h = _ldcf(cb_pass, 4u);

    const uint mx = min(fx, mask_w - 2u);
    const uint my = min(my_raw, mask_h - 1u);

    _T2fs tex_mask = _TEX(_T2fs, (base0 + 4064u) >> 5u);
    const uint m0 = as_type<uint>(tex_mask.read(uint2(mx,      my), 0u).x);
    const uint m1 = as_type<uint>(tex_mask.read(uint2(mx + 1u, my), 0u).x);

    const float2 uv = float2(inv_w * float(fx | 1u), inv_h * float(fy | 1u));
    const float4 d = _TEX(_T2fs, (base1 + 64u) >> 5u).gather(_ab.ss[0].s, uv, int2(0), component::x);

    const float d_min = zmin(zmin(zmin(d.x, d.y), d.z), d.w);
    const float d_max = zmax(zmax(zmax(d.x, d.y), d.z), d.w);

    const bool has_mask = ((m1 | m0) != 0u);
    const uint ballot_cnt = popcount(uint(ulong(simd_ballot(has_mask))));
    if (_lane == 0u) {
        sg_cnt[_sg] = ballot_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cnt = sg_cnt[0] + sg_cnt[1];
    const bool all_zero = (total_cnt == 0u);
    const bool all_one  = (total_cnt == 64u);

    const float d_sel = all_one ? d_max : d_min;
    const bool active = all_one || (all_zero && (0.0f < d_sel));

    float lane_depth = d_sel;
    float lane_ext   = 0.0f;

    if (active) {
        constant _Buf *cb_cam = _BUF(base1 >> 5u);
        const float cam_inv_w = _ldcf(cb_cam, 76u);
        const float cam_inv_h = _ldcf(cb_cam, 80u);

        constant _Buf *cb_pos = _BUF((base1 + 128u) >> 5u);
        const float cam_x = _ldcf(cb_pos, 12u * 16u + 0u);
        const float cam_y = _ldcf(cb_pos, 12u * 16u + 4u);

        const float ndc_x = (cam_inv_w * (0.5f + float(fx))) * 2.0f + -1.0f;
        const float ndc_y = (cam_inv_h * (0.5f + float(fy))) * -2.0f + 1.0f;

        constant _Buf *cb_water = _BUF((base0 + 5664u) >> 5u);
        const float vx = _ldcf(cb_cam, 24u) + ((_ldcf(cb_cam, 16u) * ndc_x) + (_ldcf(cb_cam, 20u) * ndc_y));
        const float vy = _ldcf(cb_cam, 36u) + ((_ldcf(cb_cam, 28u) * ndc_x) + (_ldcf(cb_cam, 32u) * ndc_y));
        const float vz = _ldcf(cb_cam, 48u) + ((_ldcf(cb_cam, 40u) * ndc_x) + (_ldcf(cb_cam, 44u) * ndc_y));

        const float3 def_scat = float3(
            _ldcf(cb_water, 115u * 16u + 0u),
            _ldcf(cb_water, 115u * 16u + 4u),
            _ldcf(cb_water, 115u * 16u + 8u));
        const uint flags = _ldc(cb_water->p, cb_water->meta, 115u * 16u + 12u);
        const float3 def_abs = float3(
            _ldcf(cb_water, 116u * 16u + 0u),
            _ldcf(cb_water, 116u * 16u + 4u),
            _ldcf(cb_water, 116u * 16u + 8u));
        const float3 aniso = float3(
            _ldcf(cb_water, 117u * 16u + 0u),
            _ldcf(cb_water, 117u * 16u + 4u),
            _ldcf(cb_water, 117u * 16u + 8u));
        const float scatter_scale = _ldcf(cb_water, 171u * 16u + 8u);

        float3 scatter, ext, exp_ext;
        float st2;

        if (all_one) {
            // Underwater tile: world_x, world_y, mat_id, scatter, ext, exp_ext, st2 are all uniform!
            // Evaluate once per simdgroup on lane 0 and broadcast (32x fewer texture & CB fetches).
            float3 u_scat = float3(0.0f), u_ext = float3(0.0f), u_exp = float3(0.0f);
            float u_st2 = 0.0f;
            if (_lane == 0u) {
                const float world_x = 0.0f - cam_x;
                const float world_y = 0.0f - cam_y;
                const uint mat_id = _ldc(cb_water->p, cb_water->meta, 166u * 16u + 12u);
                eval_water_props(base0, mat_id, world_x, world_y, flags, def_scat, def_abs, cb_water, _rh, _ab, u_scat, u_ext);
                u_exp = float3(exp2(-1.442695f * u_ext.x), exp2(-1.442695f * u_ext.y), exp2(-1.442695f * u_ext.z));
                const float max_s = zmax(zmax(u_scat.x, u_scat.y), u_scat.z);
                const float st = fmin(fmax(max_s * scatter_scale, 0.0f), 1.0f);
                u_st2 = st * st;
            }
            scatter = float3(simd_broadcast_first(u_scat.x), simd_broadcast_first(u_scat.y), simd_broadcast_first(u_scat.z));
            ext     = float3(simd_broadcast_first(u_ext.x),  simd_broadcast_first(u_ext.y),  simd_broadcast_first(u_ext.z));
            exp_ext = float3(simd_broadcast_first(u_exp.x),  simd_broadcast_first(u_exp.y),  simd_broadcast_first(u_exp.z));
            st2     = simd_broadcast_first(u_st2);
            lane_depth = d_sel;
        } else {
            const uint stencil = as_type<uint>(_TEX(_T2fs, (base0 + 4800u) >> 5u).read(uint2(fx, fy), 0u).x);
            const float c8  = _ldcf(cb_cam, 8u);
            const float c12 = _ldcf(cb_cam, 12u);
            const float lin_z = c8 * (1.0f / ((c12 + 1.0f) - d.x));
            const float world_x = (lin_z * vx) + (-0.0f - cam_x);
            const float world_y = (lin_z * vy) + (-0.0f - cam_y);

            uint mat_id;
            if ((stencil & 16384u) != 0u) {
                mat_id = 0xffffffffu;
            } else {
                constant _Buf *cb_ent = _BUF((base0 + 1248u) >> 5u);
                const uint raw_m = _ldc(cb_ent->p, cb_ent->meta, (stencil & 16383u) * 84u + 68u);
                const uint idx = (raw_m >> 20u) & 127u;
                mat_id = (idx != 127u) ? idx : 0xffffffffu;
            }
            lane_depth = (((stencil >> 15u) & 1u) == 1u) ? d_sel : 0.0f;

            eval_water_props(base0, mat_id, world_x, world_y, flags, def_scat, def_abs, cb_water, _rh, _ab, scatter, ext);
            exp_ext = float3(exp2(-1.442695f * ext.x), exp2(-1.442695f * ext.y), exp2(-1.442695f * ext.z));
            const float max_s = zmax(zmax(scatter.x, scatter.y), scatter.z);
            const float st = fmin(fmax(max_s * scatter_scale, 0.0f), 1.0f);
            st2 = st * st;
        }

        const float inv_len = rsqrt((vz * vz) + ((vx * vx) + (vy * vy)));

        constant _Buf *cb_sun = _BUF((base0 + 704u) >> 5u);
        const float sun_x = _ldcf(cb_sun, 236u);
        const float sun_y = _ldcf(cb_sun, 240u);
        const float sun_z = _ldcf(cb_sun, 244u);
        const float cos_t = (sun_z * (vz * inv_len)) + ((sun_x * (vx * inv_len)) + (sun_y * (vy * inv_len)));
        const float neg_cos = -0.0f - cos_t;

        const float iso_scale = _ldcf(cb_water, 114u * 16u + 12u);
        const float iso_base = isfinite(neg_cos)
            ? 0.07957747f
            : (0.07957747f * (1.0f / exp2(1.5f * log2((neg_cos * 0.0f) + 1.0f))));
        const float iso_3 = (0.25f * iso_base) + ((0.5f * iso_base) + (iso_base + 0.0f));
        const float iso_val = iso_3 * iso_scale;

        const float phase_r = hg_3oct(aniso.x, cos_t, neg_cos, true);
        const float phase_g = hg_3oct(aniso.y, cos_t, neg_cos, false);
        const float phase_b = hg_3oct(aniso.z, cos_t, neg_cos, false);

        const float pr = (iso_val + (-0.0f - phase_r)) * st2 + phase_r;
        const float pg = (iso_val + (-0.0f - phase_g)) * st2 + phase_g;
        const float pb = (iso_val + (-0.0f - phase_b)) * st2 + phase_b;

        const float cr = zmax(0.0f, ((-0.0f - scatter.x) * pr) + exp_ext.x);
        const float cg = zmax(0.0f, ((-0.0f - scatter.y) * pg) + exp_ext.y);
        const float cb = zmax(0.0f, ((-0.0f - scatter.z) * pb) + exp_ext.z);

        const float cmax = zmax(zmax(cr, cg), cb);
        uint sel = (cr == cmax) ? as_type<uint>(ext.x) : 0u;
        if (cg == cmax) sel = as_type<uint>(ext.y);
        if (cb == cmax) sel = as_type<uint>(ext.z);
        lane_ext = as_type<float>(sel);
    }

    // 64-lane reduction: depth via zmax (all_one) or zmin (!all_one); ext via fmin.
    float rd = lane_depth;
    if (all_one) {
        rd = zmax(simd_shuffle_xor(rd, 1),  rd);
        rd = zmax(simd_shuffle_xor(rd, 2),  rd);
        rd = zmax(simd_shuffle_xor(rd, 4),  rd);
        rd = zmax(simd_shuffle_xor(rd, 8),  rd);
        rd = zmax(simd_shuffle_xor(rd, 16), rd);
    } else {
        rd = zmin(simd_shuffle_xor(rd, 1),  rd);
        rd = zmin(simd_shuffle_xor(rd, 2),  rd);
        rd = zmin(simd_shuffle_xor(rd, 4),  rd);
        rd = zmin(simd_shuffle_xor(rd, 8),  rd);
        rd = zmin(simd_shuffle_xor(rd, 16), rd);
    }
    const float re = simd_min(lane_ext);

    if (tid == 32u) {
        sg1_res = float2(rd, re);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float2 u = sg1_res;
        const float final_d = all_one ? zmax(u.x, rd) : zmin(u.x, rd);
        const float final_e = fmin(re, u.y);

        uint out_bits = 0u;
        if (final_e > 0.0f) {
            constant _Buf *cb_cam = _BUF(base1 >> 5u);
            const float c8  = _ldcf(cb_cam, 8u);
            const float c12 = _ldcf(cb_cam, 12u);

            const float thr0 = _ldcf(cb_pass, 16u);
            const float thr1 = _ldcf(cb_pass, 20u);

            const float prev_d = _TEX(_T2fs, (base1 + 32u) >> 5u).read(_gid.xy, 0u).x;
            const float lin_d = mulz(c8, 1.0f / ((c12 + 1.0f) - final_d));

            const float hi_d = all_one ? zmin(lin_d, prev_d) : prev_d;
            const float lo_d = all_one ? 0.0f : lin_d;
            const float diff = zmax(0.0f, hi_d - lo_d);
            const float optical = mulz(final_e, diff);
            const float thr = all_one ? thr1 : thr0;
            out_bits = (optical > thr) ? 1u : 0u;
        }
        const float out_f = as_type<float>(out_bits);
        _TEX(_T2fw, (base1 + 96u) >> 5u).write(float4(out_f, out_f, out_f, out_f), _gid.xy);
    }
}
