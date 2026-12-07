#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture1d<float, access::sample> _T1fs;
typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::read_write> _T3fw;
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;

struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

static inline uint ldc_u(constant _Buf *b, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(b->meta) >> 2)) ? reinterpret_cast<device uint *>(b->p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldc_f(constant _Buf *b, uint o) {
    return as_type<float>(ldc_u(b, o));
}
static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}
static inline float fract_c(float x) {
    float f = fract(x);
    return (f >= 1.0f) ? 0.99999994f : f;
}
static inline float zmax0(float a) {
    return ((as_type<uint>(a) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, a);
}
static inline void gcn_cossin_turns(float turns, thread float &c_out, thread float &s_out) {
    float w = (turns == 0.0f) ? turns : (turns - rint(turns));
    float rad = w * 6.2831855f;
    float aw = fabs(w);
    c_out = (aw == 0.25f) ? 0.0f : cos(rad);
    s_out = (aw == 0.5f)  ? 0.0f : sin(rad);
}
static inline uint rcp_div_mul(uint d, thread float &inv_d) {
    inv_d = 1.0f / float(d);
    uint est = simd_broadcast_first(uint(mulz(4294966800.0f, inv_d)));
    uint rem = (0u - d) * est;
    return est + uint((ulong(est) * ulong(rem)) >> 32ul);
}
static inline void rcp_divmod(uint n, uint d, uint m, thread uint &q_out, thread uint &r_out) {
    uint q = uint((ulong(n) * ulong(m)) >> 32ul);
    uint r = n - q * d;
    if (d <= r) { r -= d; q += 1u; }
    if (d <= r) { r -= d; q += 1u; }
    q_out = q;
    r_out = r;
}
static inline uint rcp_mod(uint n, uint d, uint m) {
    uint q = uint((ulong(n) * ulong(m)) >> 32ul);
    uint r = n - q * d;
    if (d <= r) r -= d;
    if (d <= r) r -= d;
    return r;
}
static inline float snorm16_f(int s) {
    if (s <= -32767) return -1.0f;
    float fs = float(s);
    const float inv = as_type<float>(0x38000100u);
    float q = fs * inv;
    return fma(fma(q, -32767.0f, fs), inv, q);
}
static inline void atomic_min_checked(constant _Buf *b, uint byte_off, uint val) {
    if (ulong(byte_off) + 4ul <= (b->meta & 0xfffffffful)) {
        atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint *>(b->p + (byte_off & ~3u)), val, memory_order_relaxed);
    }
}
static inline void atomic_add_checked(constant _Buf *b, uint byte_off, uint val) {
    if (ulong(byte_off) + 4ul <= (b->meta & 0xfffffffful)) {
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(b->p + (byte_off & ~3u)), val, memory_order_relaxed);
    }
}
static inline void oct_decode(float ox, float oy, float oz, float abs_ox, float abs_oy, float one_m_abs_oz,
                              thread float &dx, thread float &dy, thread float &dz) {
    bool nz = (0.0f < one_m_abs_oz) || (0.0f > one_m_abs_oz);
    float inv_r = nz ? (1.0f / one_m_abs_oz) : 0.0f;
    float diff_u = nz ? (abs_oy - abs_ox) : abs_ox;
    float ratio = nz ? fma(diff_u, inv_r, 1.0f) : abs_ox;
    float phi = nz ? mulz(0.7853982f, ratio) : 0.0f;
    float t0 = mulz(0.15915494f, phi);
    float t_frac = fma(phi, 0.15915494f, -0.0f - trunc(t0));
    float c, s;
    gcn_cossin_turns(t_frac, c, s);
    float neg_r = -0.0f - one_m_abs_oz;
    float z_abs = fma(neg_r, one_m_abs_oz, 1.0f);
    float sin_t = mulz(sqrt(fma(neg_r, one_m_abs_oz, 2.0f)), one_m_abs_oz);
    float cx = (0.0f > ox) ? (-0.0f - fabs(c)) : as_type<float>(as_type<uint>(c) & 0x7fffffffu);
    float sy = (0.0f > oy) ? (-0.0f - fabs(s)) : as_type<float>(as_type<uint>(s) & 0x7fffffffu);
    dx = mulz(cx, sin_t);
    dy = mulz(sy, sin_t);
    dz = (0.0f > oz) ? (-0.0f - fabs(z_abs)) : as_type<float>(as_type<uint>(z_abs) & 0x7fffffffu);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint tid = (_gid.x << 5u) + _lid.x;
    uint gbase = _ab.ud[4];
    uint pbase = _ab.ud[5];
    uint pass_id = _ab.ud[6];
    uint mode = _ab.ud[7];

    constant _Buf *b_cbv = _BUF((pbase + 736u) >> 5u);
    uint stride_y = ldc_u(b_cbv, 76u);
    uint bucket = as_type<uint>(_TEX(_Tbfr, (pbase + 256u) >> 5u).read(stride_y * pass_id + _gid.y).x);
    uint ray_cnt = as_type<uint>(_TEX(_Tbfr, (pbase + 192u) >> 5u).read(bucket).x);
    if (tid >= ray_cnt) {
        return;
    }

    uint ray_off = as_type<uint>(_TEX(_Tbfr, (pbase + 320u) >> 5u).read(bucket).x);
    uint packed_id = as_type<uint>(_TEX(_Tbfr, (pbase + 352u) >> 5u).read(ray_off + tid).x);
    uint id_lo = (mode != 2u) ? (packed_id & 0xffffu) : (packed_id & 0xfffffu);
    uint id_hi = (mode != 2u) ? (packed_id >> 16u) : (packed_id >> 20u);

    constant _Buf *b_glob = _BUF((gbase + 1568u) >> 5u);
    uint slot_probe_info = pbase >> 5u;

    uint hit_idx = 0u;
    uint hit_idx3 = 0u;
    uint out_idx = 0u;
    uint probe_out = 0u;
    float orig_x = 0.0f, orig_y = 0.0f, orig_z = 0.0f;
    float dir_x = 0.0f, dir_y = 0.0f, dir_z = 0.0f;

    if (mode == 0u) {
        float4 pinfo = _TEX(_Tbfr, slot_probe_info).read(id_lo);
        uint p_cell = as_type<uint>(pinfo.x);
        uint p_slot = as_type<uint>(pinfo.y);
        probe_out = p_slot;

        uint dim_xy = ldc_u(b_glob, 1032u);
        uint dim_z  = ldc_u(b_glob, 1036u);
        uint ray_d  = ldc_u(b_glob, 1416u);
        float jitter = ldc_f(b_cbv, 8u);
        constant _Buf *b_cam = _BUF((pbase + 704u) >> 5u);
        float cam_x = ldc_f(b_cam, 192u);
        float cam_y = ldc_f(b_cam, 196u);
        float cam_z = ldc_f(b_cam, 200u);

        uint dim_yz = dim_z * dim_xy;
        float inv_xy, inv_yz, inv_rd, inv_z;
        uint m_xy = rcp_div_mul(dim_xy, inv_xy);
        uint m_yz = rcp_div_mul(dim_yz, inv_yz);
        uint m_rd = rcp_div_mul(ray_d,  inv_rd);

        uint cascade_off = (p_cell >> 25u) & 112u;
        float c_ox = ldc_f(b_glob, 1040u + cascade_off);
        float c_oy = ldc_f(b_glob, 1044u + cascade_off);
        float c_oz = ldc_f(b_glob, 1048u + cascade_off);
        float c_sx = ldc_f(b_glob, 1052u + cascade_off);
        float c_sz = ldc_f(b_glob, 1132u + cascade_off);

        uint m_z = rcp_div_mul(dim_z, inv_z);
        uint cell_lin = p_cell & 0x0fffffffu;

        uint q_z, r_z;
        rcp_divmod(cell_lin, dim_z, m_z, q_z, r_z);
        uint q_yz, r_yz;
        rcp_divmod(cell_lin, dim_yz, m_yz, q_yz, r_yz);
        uint r_y = rcp_mod(q_z, dim_xy, m_xy);

        uint ry, rx;
        rcp_divmod(id_hi, ray_d, m_rd, ry, rx);

        float fx = fma(mulz(0.5f + float(q_yz), inv_xy), 2.0f, -1.0f);
        float fy = fma(mulz(0.5f + float(r_y),  inv_xy), 2.0f, -1.0f);
        float fz = fma(mulz(0.5f + float(r_z),  inv_z),  2.0f, -1.0f);
        orig_x = fma(c_sx, fx, c_ox);
        orig_y = fma(c_sx, fy, c_oy);
        orig_z = fma(c_sz, fz, c_oz);

        // PCG-like 24-bit hash for jitter
        uint h0 = ((rx * ray_d + ry) & 0xffffffu) * 12616645u + 1013904223u;
        uint hx = (as_type<uint>(floor((orig_x - 0.25f) - cam_x)) & 0xffffffu) * 12616645u + 1013904223u;
        uint hy = (as_type<uint>(floor((orig_y - 0.25f) - cam_y)) & 0xffffffu) * 12616645u + 1013904223u;
        uint hz = (as_type<uint>(floor((orig_z - 0.25f) - cam_z)) & 0xffffffu) * 12616645u + 1013904223u;

        uint t1 = (hy & 0xffffffu) * (h0 & 0xffffffu) + hx;
        uint t2 = (t1 & 0xffffffu) * (hz & 0xffffffu) + hy;
        uint t3 = (t1 & 0xffffffu) * (t2 & 0xffffffu) + hz;
        uint t4 = (t2 & 0xffffffu) * (t3 & 0xffffffu) + h0;
        t1 ^= (t1 >> 12u);
        t2 ^= (t2 >> 12u);
        t3 ^= (t3 >> 12u);
        t4 ^= (t4 >> 12u);
        uint h_a = (t2 & 0xffffffu) * (t4 & 0xffffffu) + t1;
        uint h_b = (h_a & 0xffffffu) * (t3 & 0xffffffu) + t2;

        float jx = fma(jitter, fma(5.9604645e-8f, float(h_a & 0xffffffu), -0.5f), 0.5f + float(rx));
        float jy = fma(jitter, fma(5.9604645e-8f, float(h_b & 0xffffffu), -0.5f), 0.5f + float(ry));
        float ox = fma(mulz(jx, inv_rd), 2.0f, -1.0f);
        float oy = fma(mulz(jy, inv_rd), 2.0f, -1.0f);
        float oz = (1.0f - fabs(ox)) - fabs(oy);
        float one_m_oz = 1.0f - fabs(oz);

        uint base_probe = (ray_d * p_slot) * ray_d;
        hit_idx = (ray_d * ry + rx) + base_probe;
        out_idx = base_probe + id_hi;
        hit_idx3 = (hit_idx << 1u) + hit_idx;
        oct_decode(ox, oy, oz, as_type<float>(as_type<uint>(ox) & 0x7fffffffu),
                   as_type<float>(as_type<uint>(oy) & 0x7fffffffu), one_m_oz, dir_x, dir_y, dir_z);
    } else if (mode == 1u) {
        float4 pinfo = _TEX(_Tbfr, slot_probe_info).read(id_lo);
        uint p_cell = as_type<uint>(pinfo.x);
        uint p_slot = as_type<uint>(pinfo.y);
        probe_out = p_slot;

        uint dim_xy = ldc_u(b_glob, 1420u);
        uint dim_z  = ldc_u(b_glob, 1424u);
        float jitter = ldc_f(b_cbv, 8u);
        constant _Buf *b_cam = _BUF((pbase + 704u) >> 5u);
        float cam_x = ldc_f(b_cam, 192u);
        float cam_y = ldc_f(b_cam, 196u);
        float cam_z = ldc_f(b_cam, 200u);

        uint rx = id_hi & 7u;
        uint ry = id_hi >> 3u;
        uint dim_yz = dim_z * dim_xy;
        float inv_z, inv_yz, inv_xy;
        uint m_z  = rcp_div_mul(dim_z,  inv_z);
        uint m_yz = rcp_div_mul(dim_yz, inv_yz);
        uint m_xy = rcp_div_mul(dim_xy, inv_xy);

        uint cascade_off = (p_cell >> 25u) & 112u;
        float c_ox = ldc_f(b_glob, 1428u + cascade_off);
        float c_oy = ldc_f(b_glob, 1432u + cascade_off);
        float c_oz = ldc_f(b_glob, 1436u + cascade_off);
        float c_sx = ldc_f(b_glob, 1440u + cascade_off);
        float c_sz = ldc_f(b_glob, 1520u + cascade_off);

        uint cell_lin = p_cell & 0x0fffffffu;
        uint q_z, r_z;
        rcp_divmod(cell_lin, dim_z, m_z, q_z, r_z);
        uint q_yz, r_yz;
        rcp_divmod(cell_lin, dim_yz, m_yz, q_yz, r_yz);
        uint r_y = rcp_mod(q_z, dim_xy, m_xy);

        float fz = fma(mulz(0.5f + float(r_z),  inv_z),  2.0f, -1.0f);
        float fx = fma(mulz(0.5f + float(q_yz), inv_xy), 2.0f, -1.0f);
        float fy = fma(mulz(0.5f + float(r_y),  inv_xy), 2.0f, -1.0f);
        orig_x = fma(c_sx, fx, c_ox);
        orig_y = fma(c_sx, fy, c_oy);
        orig_z = fma(c_sz, fz, c_oz);

        uint h0 = (id_hi & 0xffffffu) * 12616645u + 1013904223u;
        uint hx = (as_type<uint>(floor((orig_x - 0.25f) - cam_x)) & 0xffffffu) * 12616645u + 1013904223u;
        uint hy = (as_type<uint>(floor((orig_y - 0.25f) - cam_y)) & 0xffffffu) * 12616645u + 1013904223u;
        uint hz = (as_type<uint>(floor((orig_z - 0.25f) - cam_z)) & 0xffffffu) * 12616645u + 1013904223u;

        uint t1 = (hy & 0xffffffu) * (h0 & 0xffffffu) + hx;
        uint t2 = (t1 & 0xffffffu) * (hz & 0xffffffu) + hy;
        uint t3 = (t1 & 0xffffffu) * (t2 & 0xffffffu) + hz;
        uint t4 = (t2 & 0xffffffu) * (t3 & 0xffffffu) + h0;
        t1 ^= (t1 >> 12u);
        t2 ^= (t2 >> 12u);
        t3 ^= (t3 >> 12u);
        t4 ^= (t4 >> 12u);
        uint h_a = (t2 & 0xffffffu) * (t4 & 0xffffffu) + t1;
        uint h_b = (h_a & 0xffffffu) * (t3 & 0xffffffu) + t2;

        float jx = fma(jitter, fma(5.9604645e-8f, float(h_a & 0xffffffu), -0.5f), 0.5f + float(rx & 255u));
        float jy = fma(jitter, fma(5.9604645e-8f, float(h_b & 0xffffffu), -0.5f), 0.5f + float(ry));
        float ox = fma(0.25f, jx, -1.0f);
        float oy = fma(0.25f, jy, -1.0f);
        float oz = (1.0f - fabs(ox)) - fabs(oy);
        float one_m_oz = 1.0f - fabs(oz);

        hit_idx = (p_slot << 6u) + id_hi;
        hit_idx3 = (hit_idx << 1u) + hit_idx;
        oct_decode(ox, oy, oz, as_type<float>(as_type<uint>(ox) & 0x7fffffffu),
                   as_type<float>(as_type<uint>(oy) & 0x7fffffffu), one_m_oz, dir_x, dir_y, dir_z);
    } else if (mode == 2u) {
        constant _Buf *b_frus = _BUF((pbase + 288u) >> 5u);
        uint frame_idx = uint(ldc_f(b_cbv, 0u));
        uint gy = id_lo >> 10u;
        uint gx = id_lo & 1023u;
        uint gz = id_hi & 1023u;

        uint dim_x = ldc_u(b_glob, 1004u);
        uint dim_y = ldc_u(b_glob, 1008u);
        uint dim_z = ldc_u(b_glob, 1012u);
        float z_scale = ldc_f(b_glob, 1016u);
        float z_exp   = ldc_f(b_glob, 1020u);

        float fx0 = ldc_f(b_frus, 16u), fx1 = ldc_f(b_frus, 20u), fx2 = ldc_f(b_frus, 24u);
        float fy0 = ldc_f(b_frus, 28u), fy1 = ldc_f(b_frus, 32u), fy2 = ldc_f(b_frus, 36u);
        float fz0 = ldc_f(b_frus, 40u), fz1 = ldc_f(b_frus, 44u), fz2 = ldc_f(b_frus, 48u);

        float fgx = 0.5f + float(gx);
        float fgy = 0.5f + float(gy);
        float ndc_x = (fgx * (1.0f / float(dim_x))) * 2.0f + -1.0f;
        float ndc_y = (fgy * (1.0f / float(dim_y))) * -2.0f + 1.0f;

        uint dither_idx = (frame_idx + id_hi) & 63u;
        float df = float(dither_idx & 255u);
        float n0 = fract_c(fma(0.06711056f, fma(5.588238f, df, float(gx)),
                               mulz(0.00583715f, fma(5.588238f, df, float(gy)))));
        float n1 = fract_c(mulz(52.982918f, n0));
        uint h_idx = uint(mulz(16.0f, n1));
        uint h_rev = reverse_bits(h_idx);
        float f_rev = float(h_rev);
        float t_u = mulz(2.3283064e-10f, f_rev);
        float t_frac = fma(2.3283064e-10f, f_rev, -0.0f - trunc(t_u));
        float dz = fma(-0.125f, 0.5f + float(h_idx), 1.0f);
        float sin_t = sqrt(zmax0(fma(-0.0f - dz, dz, 1.0f)));
        float c, s;
        gcn_cossin_turns(t_frac, c, s);

        float dist = z_scale * (-1.0f + exp2(z_exp * (0.5f + float(gz))));
        orig_x = (fx2 + (fx0 * ndc_x + fx1 * ndc_y)) * dist;
        orig_y = (fy2 + (fy0 * ndc_x + fy1 * ndc_y)) * dist;
        orig_z = (fz2 + (fz0 * ndc_x + fz1 * ndc_y)) * dist;
        dir_x = mulz(c, sin_t);
        dir_y = mulz(s, sin_t);
        dir_z = dz;

        hit_idx = (dim_z * gy + gz) + (dim_z * gx) * dim_y;
        hit_idx3 = (hit_idx << 1u) + hit_idx;
    } else {
        constant _Buf *b_pos = _BUF((gbase + 768u) >> 5u);
        uint pos_off = id_lo * 28u;
        orig_x = ldc_f(b_pos, pos_off);
        orig_y = ldc_f(b_pos, pos_off + 4u);
        orig_z = ldc_f(b_pos, pos_off + 8u);

        float dz = fma(-0.03125f, 0.5f + float(id_hi), 1.0f);
        float f_rev = float(reverse_bits(id_hi));
        float t_u = mulz(2.3283064e-10f, f_rev);
        float t_frac = fma(2.3283064e-10f, f_rev, -0.0f - trunc(t_u));
        float sin_t = sqrt(zmax0(fma(-0.0f - dz, dz, 1.0f)));
        float c, s;
        gcn_cossin_turns(t_frac, c, s);
        dir_x = mulz(c, sin_t);
        dir_y = mulz(s, sin_t);
        dir_z = dz;

        hit_idx = (id_lo << 6u) + id_hi;
        hit_idx3 = (hit_idx << 1u) + hit_idx;
    }

    _Tbfr t_hits = _TEX(_Tbfr, (pbase + 160u) >> 5u);
    uint h_w2 = as_type<uint>(t_hits.read(hit_idx3 + 2u).x);
    if (int(h_w2) >= 0) {
        return;
    }
    uint h_w1 = as_type<uint>(t_hits.read(hit_idx3 + 1u).x);
    uint h_w0 = as_type<uint>(t_hits.read(hit_idx3).x);

    bool use_b1 = ((h_w2 >> 29u) & 1u) == 1u;
    uint bit30 = h_w2 & 0x40000000u;
    bool flag30 = ((h_w2 >> 30u) & 1u) == 1u;
    uint bit28 = h_w2 & 0x10000000u;
    uint inst_id = h_w1 >> 17u;
    uint sub_id = h_w1 & 1023u;
    uint bit15 = h_w0 & 32768u;
    float hit_dist = float(as_type<half>(ushort(h_w0 & 32767u)));

    constant _Buf *b_inst = _BUF(((use_b1 ? (pbase + 96u) : (pbase + 224u)) >> 5u));
    uint inst_off = inst_id * 64u;
    uint inst_w52 = ldc_u(b_inst, inst_off + 52u);
    uint inst_w48 = ldc_u(b_inst, inst_off + 48u);

    uint obj_id = (inst_w52 & 0x00ffffffu) + sub_id;
    constant _Buf *b_obj = _BUF((gbase + 1152u) >> 5u);
    constant _Buf *b_chk = _BUF((gbase + 1664u) >> 5u);

    uint obj0_off = (simd_broadcast_first(obj_id) & 16383u) * 116u;
    uint obj_gen = ldc_u(b_obj, obj0_off + 8u);
    uint cur_gen = ldc_u(b_chk, 1808u);
    uint obj_hdr = ldc_u(b_obj, obj0_off);
    if (cur_gen != obj_gen || pass_id != (obj_hdr >> 22u)) {
        return;
    }

    constant _Buf *b_surf = _BUF((gbase + 64u) >> 5u);
    uint surf_idx = simd_broadcast_first((inst_w48 >> 10u) & 8191u);
    uint surf_w = ldc_u(b_surf, surf_idx * 68u + 52u);

    uint lc_id;
    if (bit28 == 0u) {
        uint lc_a = surf_w & 8191u;
        if (int(surf_w) > -1) {
            lc_id = lc_a;
        } else {
            uint oct_idx = (surf_w >> 13u) & 2047u;
            if (oct_idx == 2047u) {
                lc_id = lc_a;
            } else {
                constant _Buf *b_oct = _BUF((gbase + 2240u) >> 5u);
                uint oct_off = oct_idx * 20u;
                float hx = fma(hit_dist, dir_x, orig_x);
                float hy = fma(hit_dist, dir_y, orig_y);
                float hz = fma(hit_dist, dir_z, orig_z);
                float len_h = sqrt(fma(hz, hz, fma(hx, hx, mulz(hy, hy))));
                float bias = mulz(0.05f, fmin(fmax(mulz(0.03125f, len_h), 0.0f), 1.0f));
                float nb = -0.0f - bias;
                float px = fma(nb, dir_x, hx);
                float py = fma(nb, dir_y, hy);
                float pz = fma(nb, dir_z, hz);

                uint oct_pack = ldc_u(b_oct, oct_off + 16u);
                float ox_c = ldc_f(b_oct, oct_off);
                float oy_c = ldc_f(b_oct, oct_off + 4u);
                float oz_c = ldc_f(b_oct, oct_off + 8u);
                uint lc_b = ldc_u(b_oct, oct_off + 12u) & 8191u;

                float ux = fma(3.0518044e-5f, float(oct_pack & 0xffffu), -1.0f);
                float uy = fma(3.0518044e-5f, float(oct_pack >> 16u), -1.0f);
                float uz = (1.0f - fabs(ux)) - fabs(uy);
                float t_fold = fmin(fmax(-0.0f - uz, 0.0f), 1.0f);
                float fx = ux + ((0.0f <= ux) ? (-0.0f - t_fold) : t_fold);
                float fy = uy + ((0.0f <= uy) ? (-0.0f - t_fold) : t_fold);

                float dx_p = ox_c - px;
                float dy_p = oy_c - py;
                float dz_p = oz_c - pz;
                float inv_n = rsqrt(fma(uz, uz, fma(fx, fx, mulz(fy, fy))));
                float inv_d = rsqrt(fma(dz_p, dz_p, fma(dx_p, dx_p, mulz(dy_p, dy_p))));
                float nx = mulz(fx, inv_n), ny = mulz(fy, inv_n), nz = mulz(inv_n, uz);
                float vx = mulz(dx_p, inv_d), vy = mulz(dy_p, inv_d), vz = mulz(dz_p, inv_d);
                float dp = fma(vz, nz, fma(vx, nx, mulz(vy, ny)));
                lc_id = (0.0f <= dp) ? lc_a : lc_b;
            }
            if (lc_id == 0u) lc_id = 0u;
        }
    } else {
        lc_id = 8189u;
    }

    bool far_flag = (0xf8000000u > h_w0);
    uint flag_emissive = 0u;
    uint flag_two_sided = 0u;
    uint out_lc = 0u;
    uint flag_spec = 0u;
    float alb_r = 0.4f, alb_g = 0.4f, alb_b = 0.4f;

    if (sub_id != 1023u) {
        uint tri_w = as_type<uint>(_TEX(_Tbfr, (pbase + 64u) >> 5u).read(hit_idx).x);
        float obj_em = ldc_f(b_obj, obj0_off + 84u);
        uint obj_sp = ldc_u(b_obj, obj0_off + 88u);

        flag_two_sided = (((obj_hdr & 256u) | bit30) != 0u) ? 1u : 0u;
        flag_emissive = (obj_em > 1.0f) ? 1u : 0u;
        flag_spec = (obj_sp != 0u) ? 1u : 0u;
        out_lc = lc_id;

        if (((tri_w >> 14u) & 1u) == 1u) {
            uint m_off = (tri_w & 16383u) * 116u;
            uint m_hdr = ldc_u(b_obj, m_off);
            if (((m_hdr >> 16u) & 1u) == 1u) {
                uint ib_slot = (ldc_u(b_obj, m_off + 12u) << 5u) >> 5u;
                uint vb_slot = (ldc_u(b_obj, m_off + 16u) << 5u) >> 5u;
                constant _Buf *b_ib = _BUF(ib_slot);
                constant _Buf *b_vb = _BUF(vb_slot);

                uint ib_h0 = ldc_u(b_ib, 0u);
                uint ib_h1 = ldc_u(b_ib, 4u);
                uint tri_base = ((ib_h0 << 4u) & 2097136u) | 12u;
                uint tri_pack = ldc_u(b_ib, tri_base + ((tri_w >> 13u) & 262140u));

                uint cl_off = 12u + ((tri_pack >> 17u) & 32752u);
                uint cl_w0 = ldc_u(b_ib, cl_off);
                uint cl_w1 = ldc_u(b_ib, cl_off + 4u);
                uint idx_base = tri_base + (ib_h1 << 2u) + ((((cl_w0 << 2u) & 65536u) | (cl_w1 & 65535u)) << 1u);

                uint p0 = idx_base + ((tri_pack << 1u) & 254u);
                uint p1 = idx_base + ((tri_pack >> 6u) & 254u);
                uint p2 = idx_base + ((tri_pack >> 13u) & 254u);
                uint w_i0 = ldc_u(b_ib, p0 & 2147483644u);
                uint w_i1 = ldc_u(b_ib, p1 & 2147483644u);
                uint w_i2 = ldc_u(b_ib, p2 & 2147483644u);
                uint vi0 = ((p0 & 2u) != 0u) ? (w_i0 >> 16u) : (w_i0 & 65535u);
                uint vi1 = ((p1 & 2u) != 0u) ? (w_i1 >> 16u) : (w_i1 & 65535u);
                uint vi2 = ((p2 & 2u) != 0u) ? (w_i2 >> 16u) : (w_i2 & 65535u);

                uint mat_idx = ldc_u(b_obj, m_off + 108u);
                uint mat_key = ldc_u(_BUF((gbase + 2656u) >> 5u), mat_idx * 48u) & 65535u;

                uint uv_desc = ldc_u(b_vb, 12u);
                uint uv_stride = ((uv_desc >> 3u) & 60u);
                uint uv_base = (uv_desc >> 7u) & 33554428u;
                bool uv_fp32 = ((uv_desc & 15u) == 2u);

                uint uv_o0 = uv_stride * vi0 + uv_base;
                uint uv_o1 = uv_stride * vi1 + uv_base;
                uint uv_o2 = uv_stride * vi2 + uv_base;

                float u0, v0, u1, v1, u2, v2;
                if (uv_fp32) {
                    u0 = ldc_f(b_vb, uv_o0);      v0 = ldc_f(b_vb, uv_o0 + 4u);
                    u1 = ldc_f(b_vb, uv_o1);      v1 = ldc_f(b_vb, uv_o1 + 4u);
                    u2 = ldc_f(b_vb, uv_o2);      v2 = ldc_f(b_vb, uv_o2 + 4u);
                } else {
                    float uv_sc = ldc_f(b_vb, 124u);
                    uint pk0 = ldc_u(b_vb, uv_o0);
                    uint pk1 = ldc_u(b_vb, uv_o1);
                    uint pk2 = ldc_u(b_vb, uv_o2);
                    u0 = mulz(snorm16_f(int(short(pk0 & 0xffffu))), uv_sc);
                    v0 = mulz(snorm16_f(int(short(pk0 >> 16u))),   uv_sc);
                    u1 = mulz(snorm16_f(int(short(pk1 & 0xffffu))), uv_sc);
                    v1 = mulz(snorm16_f(int(short(pk1 >> 16u))),   uv_sc);
                    u2 = mulz(snorm16_f(int(short(pk2 & 0xffffu))), uv_sc);
                    v2 = mulz(snorm16_f(int(short(pk2 >> 16u))),   uv_sc);
                }

                float uv_u = mulz(0.33333334f, (u1 + u0) + u2);
                float uv_v = mulz(0.33333334f, (v1 + v0) + v2);

                uint tex2d_slot = (ldc_u(b_obj, m_off + 52u) << 5u) >> 5u;
                float4 tex_c = _TEX(_T2fs, tex2d_slot).sample(_ab.ss[0].s, float2(uv_u, uv_v), level(0.0f));

                float lut_row_f = ldc_f(_BUF((gbase + 2176u) >> 5u), mat_key * 8u);
                if (0.0f > lut_row_f) {
                    lut_row_f = float(as_type<half>(ushort(ldc_u(b_obj, m_off + 112u) & 65535u)));
                }

                uint col_desc = ldc_u(b_vb, 4u);
                uint col_stride = (col_desc >> 3u) & 60u;
                uint col_base = (col_desc >> 7u) & 33554428u;
                float vc0 = float((ldc_u(b_vb, col_stride * vi0 + col_base) >> 16u) & 255u);
                float vc1 = float((ldc_u(b_vb, col_stride * vi1 + col_base) >> 16u) & 255u);
                float vc2 = float((ldc_u(b_vb, col_stride * vi2 + col_base) >> 16u) & 255u);

                uint lut_slot = (ldc_u(b_obj, m_off + 60u) << 5u) >> 5u;
                _T1fs t_lut = _TEX(_T1fs, lut_slot);
                uint lut_w = is_null_texture(t_lut) ? 0u : t_lut.get_width();
                uint w_eff = ((lut_w - 1u) & 0xffffu) + 1u;
                uint sh = w_eff & 7u;
                uint row_stride = 256u >> sh;
                uint num_rows = w_eff >> (8u - sh);
                uint row_i = uint(lut_row_f);
                if (row_i >= num_rows) row_i = num_rows - 1u;
                uint lut_base = row_i * row_stride;

                float4 l0 = t_lut.read(lut_base + uint(0.5f + vc0));
                float4 l1 = t_lut.read(lut_base + uint(0.5f + vc1));
                float4 l2 = t_lut.read(lut_base + uint(0.5f + vc2));

                float sr = (l1.x + l0.x) + l2.x;
                float sg = (l1.y + l0.y) + l2.y;
                float sb = (l1.z + l0.z) + l2.z;
                alb_r = mulz(mulz(0.13333334f, tex_c.x), sr);
                alb_g = mulz(mulz(0.13333334f, tex_c.y), sg);
                alb_b = mulz(mulz(0.13333334f, tex_c.z), sb);
            }
        }
    } else {
        flag_two_sided = bit30 >> 30u;
    }

    bool is_two_sided = (flag_two_sided != 0u);
    float signed_dist = is_two_sided ? hit_dist : (-0.0f - hit_dist);

    if (mode == 2u) {
        _TEX(_T3fw, (pbase + 608u) >> 5u).write(float4(signed_dist, 0.0f, 0.0f, 0.0f), uint3(id_lo & 1023u, id_lo >> 10u, id_hi & 1023u));
        out_idx = hit_idx;
    } else if (mode != 0u) {
        out_idx = hit_idx;
        if (mode != 1u) {
            _TEX(_Tbfw, (pbase + 512u) >> 5u).write(float4(signed_dist), out_idx);
        }
    }

    if (out_lc != 0u && out_lc != 8189u && mode < 2u && ((out_lc & 8190u) != 8190u)) {
        if (((surf_w & 0x40000000u) | bit15) == 0u) {
            uint packed_min = (uint(as_type<ushort>(half(signed_dist))) << 16u) | out_lc;
            constant _Buf *b_min = _BUF((pbase + 544u) >> 5u);
            uint p0 = simd_broadcast_first(probe_out);
            if (simd_all(probe_out == p0)) {
                uint mv = simd_min(packed_min);
                if (simd_is_first()) {
                    atomic_min_checked(b_min, p0 * 4u, mv);
                }
            } else {
                atomic_min_checked(b_min, probe_out * 4u, packed_min);
            }
        }
        constant _Buf *b_cnt = _BUF((pbase + 480u) >> 5u);
        uint p0 = simd_broadcast_first(probe_out);
        if (simd_all(probe_out == p0)) {
            uint cnt = simd_sum(1u);
            if (simd_is_first()) {
                atomic_add_checked(b_cnt, p0 * 4u, cnt);
            }
        } else {
            atomic_add_checked(b_cnt, probe_out * 4u, 1u);
        }
    }

    uint q_r = uint(mulz(31.0f, fmax(0.032258064f, alb_r)));
    uint q_g = uint(mulz(31.0f, fmax(0.032258064f, alb_g)));
    uint q_b = uint(mulz(31.0f, fmax(0.032258064f, alb_b)));
    uint q_flag = flag30 ? 15u : 31u;
    uint w16 = ((is_two_sided ? 1u : 0u) << 15u) | q_r | (q_g << 5u) | (q_b << 10u);
    uint q_sh = q_flag << 6u;
    uint q_lo = (q_flag << 11u) | q_sh;
    uint b0 = (q_sh & 192u) | (flag_emissive << 2u);
    uint b1 = (q_lo >> 8u) & 255u;
    uint b2 = w16 & 255u;
    uint b3 = (w16 >> 8u) & 255u;
    uint b4 = (out_lc & 63u) | (far_flag ? 64u : 0u);
    uint b5 = ((flag_spec != 0u) ? 128u : 0u) | (out_lc >> 6u);

    uint base6 = (out_idx << 2u) + (out_idx << 1u);
    _Tbfw t_out = _TEX(_Tbfw, (pbase + 576u) >> 5u);
    t_out.write(float4(as_type<float>(b0)), base6);
    t_out.write(float4(as_type<float>(b1)), base6 | 1u);
    t_out.write(float4(as_type<float>(b2)), base6 + 2u);
    t_out.write(float4(as_type<float>(b3)), base6 + 3u);
    t_out.write(float4(as_type<float>(b4)), base6 + 4u);
    t_out.write(float4(as_type<float>(b5)), base6 + 5u);
}
