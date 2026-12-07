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

typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::sample> _T3fs;
typedef texture3d<float, access::read_write> _T3fw;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

static inline float _decode_axis(
    float vel_c,
    uint flags,
    uint bit_shift,
    bool apply_hscale,
    float cbA_8,
    float inv_cbA_12,
    float cbA_32,
    float h_scale)
{
    float b_f = (((flags >> bit_shift) & 1u) == 1u) ? 1.0f : 0.0f;
    float weight = 0.14285715f * float((flags >> 12u) & 7u);
    float h_val = float(as_type<half>(ushort(flags >> 16u)));
    float t_fade = fmin(fmax(_mulz(fma(cbA_8, 1.0f, -0.0f - h_val), inv_cbA_12), 0.0f), 1.0f);
    float s_raw = _mulz(_mulz(weight, b_f), t_fade);
    if (apply_hscale) {
        s_raw = _mulz(s_raw, h_scale);
    }
    float s = _mulz(cbA_32, s_raw);
    return (s == 1.0f) ? as_type<float>(0xffffffffu) : _mulz(fma(-0.0f - s_raw, cbA_32, 1.0f), vel_c);
}

static inline float3 _compute_fallback(
    uint gx, uint gy, float wz,
    uint desc_a,
    device uchar *ap, ulong alen,
    float origin_x, float origin_y, float cell_sz,
    constant uchar *_rh,
    constant _AB &_ab)
{
    float c176 = _ldcf(ap, alen, 176u);
    float c180 = _ldcf(ap, alen, 180u);
    float c236 = _ldcf(ap, alen, 236u);
    float c240 = _ldcf(ap, alen, 240u);
    float c244 = _ldcf(ap, alen, 244u);
    float c256 = _ldcf(ap, alen, 256u);
    float c260 = _ldcf(ap, alen, 260u);
    float c264 = _ldcf(ap, alen, 264u);
    float c268 = _ldcf(ap, alen, 268u);
    float c272 = _ldcf(ap, alen, 272u);
    float c276 = _ldcf(ap, alen, 276u);

    float wx = fma(cell_sz, 0.5f + float(int(gx)), origin_x);
    float wy = fma(cell_sz, 0.5f + float(int(gy)), origin_y);

    _T2fs tex_h = _TEX(_T2fs, (desc_a + 480u) >> 5u);
    uint hw = is_null_texture(tex_h) ? 0u : tex_h.get_width(0u);
    uint hh = is_null_texture(tex_h) ? 0u : tex_h.get_height(0u);
    uint hw_eff = ((hw - 1u) & 0xffffu) + 1u;
    uint hh_eff = ((hh - 1u) & 0xffffu) + 1u;

    float hu = _mulz(c260, wx - c236);
    float hv = fma(-0.0f - (wy - c240), c264, 1.0f);
    float4 hg = tex_h.gather(_ab.ss[0].s, float2(hu, hv), int2(0), component::x);

    float fx = _fract_dx(fma(float(int(hw_eff)), hu, -0.5f));
    float fy = _fract_dx(fma(float(int(hh_eff)), hv, -0.5f));

    float d_xw = hg.x - hg.w;
    float d_yz = hg.y - hg.z;
    float d_zw = hg.z - hg.w;
    float d_dd = d_yz - d_xw;

    float h_top = fma(d_zw, fx, hg.w);
    float h_bot = fma(hg.y - hg.x, fx, hg.x);
    float h_bil = fma(h_bot - h_top, fy, h_top);
    float terrain_z = fma(c256, h_bil, c244);

    float s_xw = _mulz(c276, d_xw);
    float s_zw = _mulz(c276, d_zw);
    float s_dd = _mulz(c276, d_dd);
    float s_x0 = _mulz(c276, hg.x);
    float s_yz_part = fma(c276, hg.y, fma(-0.0f - c276, d_zw, -0.0f - s_x0));

    float dx_h = _mulz(_mulz(c268, -2.0f), fma(s_dd, fx, s_xw));
    float dy_h = _mulz(c272 + c272, fma(s_yz_part, fy, s_zw));
    float dz_h = _mulz(c272 + c272, c268 + c268);

    float n_inv = rsqrt(fma(dz_h, dz_h, fma(dy_h, dy_h, _mulz(dx_h, dx_h))));
    float ny = _mulz(dx_h, n_inv);
    float nx = _mulz(dy_h, n_inv);
    float nz = _mulz(n_inv, -0.0f - dz_h);

    float amb_x = _ldcf(ap, alen, 160u);
    float amb_y = _ldcf(ap, alen, 164u);
    float amb_z = _ldcf(ap, alen, 168u);
    float amb_s = _ldcf(ap, alen, 172u);
    float h_w   = fmin(fmax(_mulz(amb_s, wz), 0.0f), 1.0f);
    float h_mul = fma(c180 - c176, h_w, c176);

    float base_x = _mulz(amb_x, h_mul);
    float base_y = _mulz(amb_y, h_mul);
    float base_z = _mulz(amb_z, h_mul);

    uint num_wind = _ldc(ap, alen, 0u);
    float acc_x = 0.0f;
    float acc_y = 0.0f;
    float acc_z = 0.0f;

    if (num_wind != 0u) {
        constant _Buf *b_wind = _BUF((desc_a + 192u) >> 5u);
        device uchar *wp = b_wind->p;
        ulong wlen = b_wind->meta;
        uint wbytes = uint(wlen) & ~3u;

        float dz_above = wz - terrain_z;
        float dz_below = terrain_z - wz;

        for (uint i = 0u; ; ) {
            uint off = i * 144u;
            if (off >= wbytes) {
                // Past buffer end all loads are 0, so every remaining iteration is fma(0, 0, acc) = acc + 0.0f.
                acc_x = acc_x + 0.0f;
                acc_y = acc_y + 0.0f;
                acc_z = acc_z + 0.0f;
                break;
            }
            float w_scale = _ldcf(wp, wlen, off + 128u);
            float lod_sc  = _ldcf(wp, wlen, off + 132u);
            uint  w_mode  = _ldc(wp, wlen, off + 136u);
            uint  w_tex   = (_ldc(wp, wlen, off + 140u) << 5u) >> 5u;

            float bx = _ldcf(wp, wlen, off);
            float by = _ldcf(wp, wlen, off + 4u);
            float bz = _ldcf(wp, wlen, off + 8u);
            float su = _ldcf(wp, wlen, off + 24u);
            float sv = _ldcf(wp, wlen, off + 28u);

            float wu = _mulz(su, wx - bx);
            float wv = fma(-0.0f - (wy - by), sv, 1.0f);
            float wlod = _mulz(lod_sc, wz - bz);

            float3 ws = _TEX(_T2fs, w_tex).sample(_ab.ss[1].s, float2(wu, wv), level(wlod)).xyz;

            float r_x = fmin(fmax(_mulz(ws.x - _ldcf(wp, wlen, off + 64u), _ldcf(wp, wlen, off + 80u)), 0.0f), 1.0f);
            float r_y = fmin(fmax(_mulz(ws.y - _ldcf(wp, wlen, off + 68u), _ldcf(wp, wlen, off + 84u)), 0.0f), 1.0f);
            float r_z = fmin(fmax(_mulz(ws.z - _ldcf(wp, wlen, off + 72u), _ldcf(wp, wlen, off + 88u)), 0.0f), 1.0f);

            float vx = fma(r_x, _ldcf(wp, wlen, off + 112u), _ldcf(wp, wlen, off + 96u));
            float vy = fma(r_y, _ldcf(wp, wlen, off + 116u), _ldcf(wp, wlen, off + 100u));
            float vz = fma(r_z, _ldcf(wp, wlen, off + 120u), _ldcf(wp, wlen, off + 104u));

            if (w_mode == 1u) {
                float l2 = fma(vx, vx, _mulz(vy, vy));
                float inv = (0.0001f < l2) ? rsqrt(l2) : 0.0f;
                vx = _mulz(inv, vx);
                vy = _mulz(inv, vy);
            } else if (w_mode == 2u) {
                float l2 = fma(vz, vz, fma(vx, vx, _mulz(vy, vy)));
                float inv = (0.0001f < l2) ? rsqrt(l2) : 0.0f;
                vx = _mulz(inv, vx);
                vy = _mulz(inv, vy);
                vz = _mulz(inv, vz);
            }

            float p36 = _ldcf(wp, wlen, off + 36u);
            float p40 = _ldcf(wp, wlen, off + 40u);
            float p44 = _ldcf(wp, wlen, off + 44u);
            float p48 = _ldcf(wp, wlen, off + 48u);
            float p52 = _ldcf(wp, wlen, off + 52u);
            float p56 = _ldcf(wp, wlen, off + 56u);
            float p60 = _ldcf(wp, wlen, off + 60u);

            float f_above = fmin(fmax(_mulz(dz_above - p56, p60), 0.0f), 1.0f);
            float f_below = fmin(fmax(_mulz(p48 + dz_below, p52), 0.0f), 1.0f);

            float g_wt = (1.0f > f_above) ? w_scale : 0.0f;
            float g_xy = (0.0f < f_above) ? _mulz(p40, f_above) : _mulz(p36, f_below);
            float g_z  = _mulz(_mulz(p44, vz), 1.0f - _zmax(f_above, f_below));

            acc_z = fma(g_z, g_wt, acc_z);
            acc_x = fma(_mulz(g_xy, vx), g_wt, acc_x);
            acc_y = fma(_mulz(g_xy, vy), g_wt, acc_y);

            uint next_i = i + 1u;
            if ((next_i == num_wind) || (next_i >= 4096u)) {
                break;
            }
            i = next_i;
        }
    }

    float tx = acc_x + base_x;
    float ty = acc_y + base_y;
    float tz = acc_z + base_z;

    float dot_n = fma(nz, tz, fma(nx, tx, _mulz(ny, ty)));
    float neg_d = -0.0f - dot_n;
    float py = fma(ny, neg_d, ty);
    float px = fma(nx, neg_d, tx);
    float pz = fma(nz, neg_d, tz);

    float p_len2 = fma(pz, pz, fma(px, px, _mulz(py, py)));
    float rx = 0.0f, ry = 0.0f, rz = 0.0f;
    if (0.001f < p_len2) {
        float o_len = sqrt(fma(tz, tz, fma(ty, ty, _mulz(tx, tx))));
        float p_inv = rsqrt(p_len2);
        rx = _mulz(_mulz(p_inv, px), o_len);
        ry = _mulz(_mulz(p_inv, py), o_len);
        rz = _mulz(_mulz(p_inv, pz), o_len);
    }

    float blend_t = fmin(fmax(_mulz(_ldcf(ap, alen, 224u) + (terrain_z - wz), _ldcf(ap, alen, 228u)), 0.0f), 1.0f);
    float blend   = _mulz(_ldcf(ap, alen, 232u), blend_t);

    return float3(fma(blend, rx - tx, tx),
                  fma(blend, ry - ty, ty),
                  fma(blend, rz - tz, tz));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Split per-axis staging: only 1,152 bytes total (vs 3,076 in translated / 3,456 with float3[6][6][6])!
    threadgroup float bx_arr[6][4][4]; // [x+1][y][z]
    threadgroup float by_arr[4][6][4]; // [x][y+1][z]
    threadgroup float bz_arr[4][4][6]; // [x][y][z+1]

    uint desc_a = _ab.ud[4];
    uint desc_b = _ab.ud[5];

    uint gx_base = _gid.x << 2u;
    uint gy_base = _gid.y << 2u;
    uint gz_base = _gid.z << 2u;
    uint gx = gx_base + _lid.x;
    uint gy = gy_base + _lid.y;
    uint gz = gz_base + _lid.z;

    constant _Buf *cb_a = _BUF(desc_a >> 5u);
    device uchar *ap = cb_a->p;
    ulong alen = cb_a->meta;

    constant _Buf *cb_b = _BUF(desc_b >> 5u);
    device uchar *bp = cb_b->p;
    ulong blen = cb_b->meta;

    uint dim_x = _ldc(bp, blen, 144u);
    uint dim_y = _ldc(bp, blen, 148u);
    uint dim_z = _ldc(bp, blen, 152u);
    bool use_flags = ((_ldc(bp, blen, 212u) & 0x40000000u) != 0u);

    float origin_z = _ldcf(bp, blen, 128u);
    float cell_sz  = _ldcf(bp, blen, 168u);
    float wz = fma(cell_sz, 0.5f + float(int(gz)), origin_z);

    // Precompute X/Y and Z border coordinates so we know whether fallback velocity is needed at all!
    uint b_off_x, b_off_y;
    bool is_y_border = (_lid.y < 2u);
    if (is_y_border) {
        b_off_x = _lid.x;
        b_off_y = (_lid.y == 0u) ? 0xffffffffu : 4u;
    } else {
        b_off_x = (_lid.y < 3u) ? 0xffffffffu : 4u;
        b_off_y = _lid.x;
    }
    uint bx_g = gx_base + b_off_x;
    uint by_g = gy_base + b_off_y;

    bool has_z_border = (_lid.z < 2u);
    uint b_off_z = (_lid.z == 0u) ? 0xffffffffu : 4u;
    uint bz_g = gz_base + b_off_z;

    bool c_in  = (int(gx | gy | gz) > -1) && (gx < dim_x) && (gy < dim_y) && (gz < dim_z);
    bool xy_in = (int(bx_g | by_g | gz) > -1) && (bx_g < dim_x) && (by_g < dim_y) && (gz < dim_z);
    bool z_in  = (!has_z_border) || ((int(gx | gy | bz_g) > -1) && (gx < dim_x) && (gy < dim_y) && (bz_g < dim_z));

    // Only evaluate ambient + wind fallback if enabled (group-uniform) AND at least one sampled voxel is OOB!
    float3 fb_scaled = float3(0.0f);
    uint flags_b = _ldc(bp, blen, 4u);
    if (((flags_b & 1u) != 1u) && !(c_in && xy_in && z_in)) {
        float origin_x = _ldcf(bp, blen, 120u);
        float origin_y = _ldcf(bp, blen, 124u);
        float3 fb = _compute_fallback(gx, gy, wz, desc_a, ap, alen, origin_x, origin_y, cell_sz, _rh, _ab);
        float vel_scale = _ldcf(ap, alen, 280u);
        fb_scaled = float3(_mulz(vel_scale, fb.x), _mulz(vel_scale, fb.y), _mulz(vel_scale, fb.z));
    }

    _T3fs tex_vel   = _TEX(_T3fs, (desc_b + 96u) >> 5u);
    _T3fs tex_flags = _TEX(_T3fs, (desc_b + 64u) >> 5u);

    float cbA_8  = _ldcf(ap, alen, 8u);
    float cbA_12 = _ldcf(ap, alen, 12u);
    float cbA_16 = _ldcf(ap, alen, 16u);
    float cbA_20 = _ldcf(ap, alen, 20u);
    float cbA_24 = _ldcf(ap, alen, 24u);
    float cbA_28 = _ldcf(ap, alen, 28u);
    float cbA_32 = _ldcf(ap, alen, 32u);

    float inv_cbA_12 = 1.0f / cbA_12;
    float h_t = fmin(fmax(_mulz(wz - cbA_20, 1.0f / (cbA_16 - cbA_20)), 0.0f), 1.0f);
    float h_scale = fma(cbA_28 - cbA_24, h_t, cbA_24);

    // 1) Center voxel: branchless 3-axis decode (needed for both staging and solid pressure mask).
    float3 c_vel;
    float c_w;
    uint c_flags;
    if (c_in) {
        float4 tv = tex_vel.read(uint3(gx, gy, gz), 0u);
        c_vel = tv.xyz;
        c_w = tv.w;
        c_flags = use_flags ? as_type<uint>(tex_flags.read(uint3(gx, gy, gz), 0u).x) : 0u;
    } else {
        c_vel = fb_scaled;
        c_w = 1.0f;
        c_flags = 0u;
    }

    float bx_f = (((c_flags >> 4u) & 1u) == 1u) ? 1.0f : 0.0f;
    float by_f = (((c_flags >> 5u) & 1u) == 1u) ? 1.0f : 0.0f;
    float bz_f = (((c_flags >> 6u) & 1u) == 1u) ? 1.0f : 0.0f;
    float wt = 0.14285715f * float((c_flags >> 12u) & 7u);
    float hv = float(as_type<half>(ushort(c_flags >> 16u)));
    float tf = fmin(fmax(_mulz(fma(cbA_8, 1.0f, -0.0f - hv), inv_cbA_12), 0.0f), 1.0f);
    float sx_r = _mulz(_mulz(_mulz(wt, bx_f), tf), h_scale);
    float sy_r = _mulz(_mulz(_mulz(wt, by_f), tf), h_scale);
    float sz_r = _mulz(_mulz(wt, bz_f), tf);
    float sx = _mulz(cbA_32, sx_r);
    float sy = _mulz(cbA_32, sy_r);
    float sz = _mulz(cbA_32, sz_r);
    float nan_s = as_type<float>(0xffffffffu);
    float vx_s = (sx == 1.0f) ? nan_s : _mulz(fma(-0.0f - sx_r, cbA_32, 1.0f), c_vel.x);
    float vy_s = (sy == 1.0f) ? nan_s : _mulz(fma(-0.0f - sy_r, cbA_32, 1.0f), c_vel.y);
    float vz_s = (sz == 1.0f) ? nan_s : _mulz(fma(-0.0f - sz_r, cbA_32, 1.0f), c_vel.z);

    bx_arr[_lid.x + 1u][_lid.y][_lid.z] = vx_s;
    by_arr[_lid.x][_lid.y + 1u][_lid.z] = vy_s;
    bz_arr[_lid.x][_lid.y][_lid.z + 1u] = vz_s;

    // 2) X/Y border face: decode ONLY the single axis needed for that face!
    {
        float b_vel_c;
        uint b_flags;
        if (xy_in) {
            float4 tv = tex_vel.read(uint3(bx_g, by_g, gz), 0u);
            b_vel_c = is_y_border ? tv.y : tv.x;
            b_flags = use_flags ? as_type<uint>(tex_flags.read(uint3(bx_g, by_g, gz), 0u).x) : 0u;
        } else {
            b_vel_c = is_y_border ? fb_scaled.y : fb_scaled.x;
            b_flags = 0u;
        }
        float b_dec = _decode_axis(b_vel_c, b_flags, is_y_border ? 5u : 4u, true, cbA_8, inv_cbA_12, cbA_32, h_scale);
        if (is_y_border) {
            by_arr[b_off_x][b_off_y + 1u][_lid.z] = b_dec;
        } else {
            bx_arr[b_off_x + 1u][b_off_y][_lid.z] = b_dec;
        }
    }

    // 3) Z border face: decode ONLY the Z axis!
    if (has_z_border) {
        float z_vel_c;
        uint z_flags;
        if (z_in) {
            z_vel_c = tex_vel.read(uint3(gx, gy, bz_g), 0u).z;
            z_flags = use_flags ? as_type<uint>(tex_flags.read(uint3(gx, gy, bz_g), 0u).x) : 0u;
        } else {
            z_vel_c = fb_scaled.z;
            z_flags = 0u;
        }
        bz_arr[_lid.x][_lid.y][b_off_z + 1u] =
            _decode_axis(z_vel_c, z_flags, 6u, false, cbA_8, inv_cbA_12, cbA_32, h_scale);
    }

    // Single barrier replaces all 9 barriers of the translated shader!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float xm = bx_arr[_lid.x][_lid.y][_lid.z];
    float xp = bx_arr[_lid.x + 2u][_lid.y][_lid.z];
    float ym = by_arr[_lid.x][_lid.y][_lid.z];
    float yp = by_arr[_lid.x][_lid.y + 2u][_lid.z];
    float zm = bz_arr[_lid.x][_lid.y][_lid.z];
    float zp = bz_arr[_lid.x][_lid.y][_lid.z + 2u];

    if (isnan(xm)) xm = -0.0f - c_vel.x;
    if (isnan(xp)) xp = -0.0f - c_vel.x;
    if (isnan(ym)) ym = -0.0f - c_vel.y;
    if (isnan(yp)) yp = -0.0f - c_vel.y;
    if (isnan(zm)) zm = -0.0f - c_vel.z;
    if (isnan(zp)) zp = -0.0f - c_vel.z;

    float div_sc = _ldcf(bp, blen, 172u);
    float p_base = _ldcf(bp, blen, 176u);
    float p_max  = _ldcf(bp, blen, 180u);

    float div_val = (((((xp - xm) - ym) + yp) - zm) + zp) * 0.5f;
    float out_y = _mulz(div_sc, div_val);

    float max_s = _zmax(_zmax(sx, sy), sz);
    float w_mod = _mulz(1.0f - max_s, c_w);
    bool all_solid = (sx == 1.0f) && (sy == 1.0f) && (sz == 1.0f);
    float p_in = all_solid ? as_type<float>(0xffffffffu) : w_mod;
    float out_x = fma(p_in, p_max - p_base, p_base);

    float4 out_v = float4(out_x, out_y, out_x, out_x);

    _T3fw tex_out0 = _TEX(_T3fw, (desc_b + 192u) >> 5u);
    _T3fw tex_out1 = _TEX(_T3fw, (desc_b + 160u) >> 5u);

    uint ox = gx + 1u;
    uint oy = gy + 1u;
    uint oz = gz + 1u;

    tex_out0.write(out_v, uint3(ox, oy, oz));
    tex_out1.write(out_v, uint3(ox, oy, oz));

    if (gx == 0u) {
        tex_out0.write(out_v, uint3(0u, oy, oz));
        tex_out1.write(out_v, uint3(0u, oy, oz));
    } else if (gx == dim_x - 1u) {
        uint bx_hi = dim_x + 1u;
        tex_out0.write(out_v, uint3(bx_hi, oy, oz));
        tex_out1.write(out_v, uint3(bx_hi, oy, oz));
    }

    if (gy == 0u) {
        tex_out0.write(out_v, uint3(ox, 0u, oz));
        tex_out1.write(out_v, uint3(ox, 0u, oz));
    } else if (gy == dim_y - 1u) {
        uint by_hi = dim_y + 1u;
        tex_out0.write(out_v, uint3(ox, by_hi, oz));
        tex_out1.write(out_v, uint3(ox, by_hi, oz));
    }

    if (gz == 0u) {
        tex_out0.write(out_v, uint3(ox, oy, 0u));
        tex_out1.write(out_v, uint3(ox, oy, 0u));
    } else if (gz == dim_z - 1u) {
        uint bz_hi = dim_z + 1u;
        tex_out0.write(out_v, uint3(ox, oy, bz_hi));
        tex_out1.write(out_v, uint3(ox, oy, bz_hi));
    }
}
