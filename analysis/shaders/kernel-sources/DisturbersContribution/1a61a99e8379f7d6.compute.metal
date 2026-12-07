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

static inline float _mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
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

typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
};

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint3 _lid [[thread_position_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Double-buffered 64-bit active-disturber mask across the 2 simdgroups (8x8 = 64 threads).
    threadgroup uint tg_masks[2][2];

    uint base_desc = _ab.ud[4];
    uint num_dist  = _ab.ud[5];

    uint gx = (_gid.x << 3u) + _lid.x;
    uint gy = (_gid.y << 3u) + _lid.y;

    uint slot_src = (base_desc + 32u) >> 5u;
    uint slot_dst = (base_desc + 64u) >> 5u;

    _TEX(_T2fw, slot_src).fence();
    float4 acc = _TEX(_T2fw, slot_src).read(uint2(gx, gy), 0u);

    if (num_dist != 0u) {
        uint slot_dist = base_desc >> 5u;
        uint slot_cb   = (base_desc + 96u) >> 5u;

        constant _Buf *b_dist = _BUF(slot_dist);
        device uchar *dp = b_dist->p;
        ulong dlen = b_dist->meta;

        constant _Buf *b_cb = _BUF(slot_cb);
        device uchar *cp = b_cb->p;
        ulong clen = b_cb->meta;

        float origin_x  = as_type<float>(_ldc(cp, clen, 0u));
        float origin_y  = as_type<float>(_ldc(cp, clen, 4u));
        float cell_size = as_type<float>(_ldc(cp, clen, 12u));
        float scale_c   = as_type<float>(_ldc(cp, clen, 16u));
        float dt        = as_type<float>(_ldc(cp, clen, 20u));
        float grid_step = as_type<float>(_ldc(cp, clen, 24u));

        float neg_dt = -0.0f - dt;

        // Group-uniform 8x8 tile bounds in world space.
        float tile_cx   = fma(cell_size, 0.5f + float(int(_gid.x << 3u)), origin_x);
        float tile_cy   = fma(cell_size, 0.5f + float(int(_gid.y << 3u)), origin_y);
        float tile_minx = fma(grid_step, -0.5f, tile_cx);
        float tile_miny = fma(grid_step, -0.5f, tile_cy);
        float tile_maxx = fma(8.0f, grid_step, tile_minx);
        float tile_maxy = fma(8.0f, grid_step, tile_miny);

        // Per-thread cell bounds in world space.
        float cell_cx   = fma(cell_size, 0.5f + float(int(gx)), origin_x);
        float cell_cy   = fma(cell_size, 0.5f + float(int(gy)), origin_y);
        float cell_minx = fma(-0.5f, grid_step, cell_cx);
        float cell_miny = fma(-0.5f, grid_step, cell_cy);
        float cell_maxx = fma(0.5f, grid_step, cell_cx);
        float cell_maxy = fma(0.5f, grid_step, cell_cy);

        float inv_cell_area = 1.0f / _mulz(grid_step, grid_step);
        float scaled_c = _mulz(0.3137255f, scale_c);

        // Each lane in simdgroup 0/1 checks disturber k = (_sg << 5) | _lane in contiguous order.
        uint k = (_sg << 5u) | _lane;

        uint base = 0u;
        uint iter = 0u;
        while (true) {
            bool active = false;
            uint idx = base + k;
            if (idx < num_dist) {
                uint off = idx * 112u;
                uint flags = _ldc(dp, dlen, off + 72u);
                if (((flags >> 1u) & 1u) == 1u) {
                    float vx = as_type<float>(_ldc(dp, dlen, off));
                    float vy = as_type<float>(_ldc(dp, dlen, off + 4u));
                    float vz = as_type<float>(_ldc(dp, dlen, off + 8u));
                    float f96 = as_type<float>(_ldc(dp, dlen, off + 96u));

                    bool skip_zero_vel = (0.0f > f96) && (vx == 0.0f) && (vy == 0.0f) && (vz == 0.0f);
                    if (!skip_zero_vel) {
                        uint dtype = _ldc(dp, dlen, off + 40u);
                        if ((dtype == 0u) || ((dtype & 0xfffffffdu) == 5u)) {
                            float px = as_type<float>(_ldc(dp, dlen, off + 16u));
                            float py = as_type<float>(_ldc(dp, dlen, off + 20u));
                            float rad = as_type<float>(_ldc(dp, dlen, off + 56u));

                            float prev_x = fma(vx, neg_dt, px);
                            float prev_y = fma(vy, neg_dt, py);

                            float bmin_x = _zmin(px, prev_x) - rad;
                            float bmax_x = _zmax(px, prev_x) + rad;
                            float bmin_y = _zmin(py, prev_y) - rad;
                            float bmax_y = _zmax(py, prev_y) + rad;

                            bool culled = (bmin_x > tile_maxx) || (bmax_x < tile_minx) ||
                                          (bmin_y > tile_maxy) || (bmax_y < tile_miny);
                            active = !culled;
                        }
                    }
                }
            }

            uint sg_mask = uint(uint64_t(simd_ballot(active)));
            uint bank = iter & 1u;
            if (_lane == 0u) {
                tg_masks[bank][_sg] = sg_mask;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint mask_lo = tg_masks[bank][0];
            uint mask_hi = tg_masks[bank][1];

            if ((mask_lo | mask_hi) != 0u) {
                uint m = mask_lo;
                uint bit_base = base;
                for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                    while (m != 0u) {
                        uint bit = 31u - clz(m);
                        m ^= (1u << bit);

                        uint off = (bit_base + bit) * 112u;
                        float px = as_type<float>(_ldc(dp, dlen, off + 16u));
                        float py = as_type<float>(_ldc(dp, dlen, off + 20u));
                        float vx = as_type<float>(_ldc(dp, dlen, off));
                        float vy = as_type<float>(_ldc(dp, dlen, off + 4u));
                        float vz = as_type<float>(_ldc(dp, dlen, off + 8u));
                        float rad = as_type<float>(_ldc(dp, dlen, off + 56u));

                        float prev_x = fma(vx, neg_dt, px);
                        float prev_y = fma(vy, neg_dt, py);

                        float dmax_x = _zmax(px, prev_x) + rad;
                        float dmin_x = _zmin(px, prev_x) - rad;
                        float dmin_y = _zmin(py, prev_y) - rad;
                        float dmax_y = _zmax(py, prev_y) + rad;

                        if ((dmax_x < cell_minx) || (dmin_x > cell_maxx) ||
                            (dmin_y > cell_maxy) || (dmax_y < cell_miny)) {
                            continue;
                        }

                        float dx = _mulz(dt, vx);
                        float dy = _mulz(dt, vy);

                        float ry = cell_cy - py;
                        float rx = cell_cx - px;
                        float d2 = fma(dy, dy, _mulz(dx, dx));
                        float dot = fma(rx, -0.0f - dx, -0.0f - _mulz(dy, ry));
                        float t = fmin(fmax(_mulz(dot, 1.0f / d2), 0.0f), 1.0f);

                        float neg_t = -0.0f - t;
                        float cx = fma(neg_t, dx, px);
                        float cy = fma(neg_t, dy, py);

                        float r2 = _mulz(rad, rad);
                        float inv_4r2 = 1.0f / _mulz(r2, 4.0f);
                        float pi_r2 = _mulz(3.1415927f, r2);

                        float ox0 = _zmax(cx - rad, cell_minx);
                        float ox1 = _zmin(rad + cx, cell_maxx);
                        float oy0 = _zmax(cy - rad, cell_miny);
                        float oy1 = _zmin(rad + cy, cell_maxy);

                        float wx = _zmax(0.0f, ox1 - ox0);
                        float wy = _zmax(0.0f, oy1 - oy0);
                        float area = _mulz(inv_4r2, _mulz(_mulz(pi_r2, wx), wy));

                        if ((0.0f < area) || (0.0f > area)) {
                            float f96 = as_type<float>(_ldc(dp, dlen, off + 96u));
                            uint dtype = _ldc(dp, dlen, off + 40u);

                            float s1_in, s2_in;
                            if (f96 >= 0.0f) {
                                s1_in = f96;
                                s2_in = 0.0f;
                            } else {
                                float spd = (vx == 0.0f && vy == 0.0f)
                                    ? vz
                                    : sqrt(fma(vx, vx, _mulz(vy, vy)));
                                s1_in = spd;
                                s2_in = spd;
                            }

                            float cov = fmin(fmax(_mulz(area, inv_cell_area), 0.0f), 1.0f);
                            float c1 = _mulz(cov, s1_in);
                            float c2 = _mulz(cov, s2_in);

                            if (dtype == 5u) {
                                float dy2 = cell_cy - cy;
                                float dx2 = cell_cx - cx;
                                float dist = sqrt(fma(dx2, dx2, _mulz(dy2, dy2)));
                                float u = fmin(fmax(_mulz(dist, 1.0f / rad), 0.0f), 1.0f);
                                float s_t = (-2.0f * u) + 3.0f;
                                float u2 = _mulz(u, u);
                                float falloff = fma(-0.0f - u2, s_t, 1.0f);
                                c1 = _mulz(_mulz(0.7f, c1), falloff);
                                c2 = _mulz(_mulz(0.5f, c2), falloff);
                            }

                            float out1 = fmin(fmax(_zmax(c1, c1), 0.0f), 1.0f);
                            float out2 = fmin(fmax(_zmax(c2, c2), 0.0f), 1.0f);

                            acc.x = _zmax(acc.x, out1);
                            acc.z = _zmax(acc.z, out2);
                            acc.y = _zmax(acc.y, (0.0f < out1) ? scaled_c : 0.0f);
                            acc.w = _zmax(acc.w, (0.0f < c2) ? 1.0f : 0.0f);
                        }
                    }
                    m = mask_hi;
                    bit_base = base + 32u;
                }
            }

            uint next_base = base + 64u;
            uint next_iter = iter + 1u;
            if ((next_base >= num_dist) || (next_iter >= 4096u)) {
                break;
            }
            base = next_base;
            iter = next_iter;
        }
    }

    _TEX(_T2fw, slot_dst).write(acc, uint2(gx, gy));
}
