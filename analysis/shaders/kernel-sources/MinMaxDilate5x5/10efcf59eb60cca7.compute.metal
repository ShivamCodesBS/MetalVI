#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
};

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float zmin(float a, float b) {
    float r = fmin(a, b);
    uint o = as_type<uint>(a) | as_type<uint>(b);
    return ((o & 0x7fffffffu) == 0u) ? as_type<float>(o) : r;
}

static inline float zmax(float a, float b) {
    float r = fmax(a, b);
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : r;
}

// Monotonic bijection between non-NaN IEEE-754 float (preserving -0.0f < +0.0f) and signed int.
static inline int f2ord(float f) {
    uint u = as_type<uint>(f);
    uint m = uint(int(u) >> 31) & 0x7fffffffu;
    return int(u ^ m);
}

static inline float ord2f(int o) {
    uint m = uint(o >> 31) & 0x7fffffffu;
    return as_type<float>(uint(o) ^ m);
}

static inline int2 rmin_max(int2 a, int2 b) {
    return int2(min(a.x, b.x), max(a.y, b.y));
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Horizontal 1D sparse table across the 32x32 input tile (radius 12 around 8x8 output tile).
    // S1:  width-1 values at cols 12..19 for rows 0..7 (slots 0..7) and 24..31 (slots 8..15).
    // S8:  width-8 reductions at cols 5..19 (15 cols) for rows 1..10 (slots 0..9) and 21..30 (slots 10..19).
    // S16: width-16 reductions at cols 0..16 (17 cols) for rows 4..27 (24 rows).
    threadgroup int2 tgS1[16][9];
    threadgroup int2 tgS8[20][15];
    threadgroup int2 tgS16[24][17];
    threadgroup float2 tgRaw[8][8];
    threadgroup uint tgRed[8];

    uint v21 = _ab.ud[5];
    constant _Buf *_b1 = _BUF((v21 + 256u) >> 5u);
    uint v49 = _ldc(_b1->p, _b1->meta, 0u);
    uint v50 = _ldc(_b1->p, _b1->meta, 4u);
    constant _Buf *_b2 = _BUF((v21 + 288u) >> 5u);
    uint v56 = _ldc(_b2->p, _b2->meta, 21u * 16u);

    uint v80 = uint(int(v49) >> 3);
    uint v86 = uint(int(v50) >> 3);
    uint v83 = uint(int(as_type<float>(v56)));
    uint v96 = uint(int(v83) >> 3);
    uint v99 = uint(v96 + 0xffffffffu);

    uint gx0 = _gid.x << 3u;
    uint gy0 = uint(v80 + (_gid.y << 3u));

    _T2fs srcTex = _TEX(_T2fs, v21 >> 5u);

    // Phase 1: 2 simdgroups x 16 rows each = 32 rows; 32 lanes = 32 columns (100% coalesced).
    uint tx = _lane;
    uint gx_raw = uint(gx0 + tx - 12u);
    uint rx_lo = (0 > int(gx_raw)) ? 0u : gx_raw;
    uint rx = (int(v99) < int(rx_lo)) ? v99 : rx_lo;

    uint r_start = _sg << 4u;
    for (uint i = 0u; i < 16u; ++i) {
        uint r = r_start + i;
        uint gy_raw = uint(gy0 + r - 12u);
        uint ry_lo = (int(v80) > int(gy_raw)) ? v80 : gy_raw;
        uint ry = (int(v86) < int(ry_lo)) ? v86 : ry_lo;

        float4 texel = srcTex.read(uint2(rx, ry), 0u);

        if (r >= 12u && r < 20u && tx >= 12u && tx < 20u) {
            tgRaw[r - 12u][tx - 12u] = texel.xy;
        }

        // Clamp against +/-FLT_MAX first so NaNs become +/-FLT_MAX and +Inf/-Inf match reference.
        int2 v1 = int2(f2ord(zmin(3.4028235e38f, texel.x)),
                       f2ord(zmax(-3.4028235e38f, texel.y)));

        if (tx >= 12u && tx < 20u) {
            if (r < 8u) {
                tgS1[r][tx - 12u] = v1;
            } else if (r >= 24u) {
                tgS1[r - 16u][tx - 12u] = v1;
            }
        }

        // Horizontal doubling in SIMD registers: width 1 -> 2 -> 4 -> 8 -> 16.
        int2 v2 = rmin_max(v1, simd_shuffle_down(v1, 1));
        int2 v4 = rmin_max(v2, simd_shuffle_down(v2, 2));
        int2 v8 = rmin_max(v4, simd_shuffle_down(v4, 4));

        if (tx >= 5u && tx < 20u) {
            if (r >= 1u && r <= 10u) {
                tgS8[r - 1u][tx - 5u] = v8;
            } else if (r >= 21u && r <= 30u) {
                tgS8[r - 11u][tx - 5u] = v8;
            }
        }

        int2 v16 = rmin_max(v8, simd_shuffle_down(v8, 8));
        if (tx < 17u && r >= 4u && r <= 27u) {
            tgS16[r - 4u][tx] = v16;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 8x8 output tile — each thread reduces its 25 rows of the radius-12 disk in O(25) ops.
    uint lx = _lane & 7u;
    uint ly = (_sg << 2u) | (_lane >> 3u);
    uint v24 = uint(gx0 + lx);
    uint v88 = uint(gy0 + ly);

    // dy = -12 (r = ly, slot = ly) and dy = +12 (r = ly + 24, slot = ly + 8)
    int2 acc = rmin_max(tgS1[ly][lx], tgS1[ly + 8u][lx]);

    // |dy| = 11 (h = 4, w = 9: S8[lx+8] U S8[lx+9], offset -5 -> lx+3, lx+4)
    acc = rmin_max(acc, rmin_max(tgS8[ly][lx + 3u], tgS8[ly][lx + 4u]));
    acc = rmin_max(acc, rmin_max(tgS8[ly + 12u][lx + 3u], tgS8[ly + 12u][lx + 4u]));

    // |dy| = 10 (h = 6, w = 13: S8[lx+6] U S8[lx+11], offset -5 -> lx+1, lx+6)
    acc = rmin_max(acc, rmin_max(tgS8[ly + 1u][lx + 1u], tgS8[ly + 1u][lx + 6u]));
    acc = rmin_max(acc, rmin_max(tgS8[ly + 11u][lx + 1u], tgS8[ly + 11u][lx + 6u]));

    // |dy| = 9 (h = 7, w = 15: S8[lx+5] U S8[lx+12], offset -5 -> lx+0, lx+7)
    acc = rmin_max(acc, rmin_max(tgS8[ly + 2u][lx], tgS8[ly + 2u][lx + 7u]));
    acc = rmin_max(acc, rmin_max(tgS8[ly + 10u][lx], tgS8[ly + 10u][lx + 7u]));

    // |dy| = 8 (h = 8, w = 17: S16[lx+4] U S16[lx+5]; r = ly+4 -> slot ly, r = ly+20 -> slot ly+16)
    acc = rmin_max(acc, rmin_max(tgS16[ly][lx + 4u], tgS16[ly][lx + 5u]));
    acc = rmin_max(acc, rmin_max(tgS16[ly + 16u][lx + 4u], tgS16[ly + 16u][lx + 5u]));

    // |dy| = 7 (h = 9, w = 19: S16[lx+3] U S16[lx+6]; slots ly+1, ly+15)
    acc = rmin_max(acc, rmin_max(tgS16[ly + 1u][lx + 3u], tgS16[ly + 1u][lx + 6u]));
    acc = rmin_max(acc, rmin_max(tgS16[ly + 15u][lx + 3u], tgS16[ly + 15u][lx + 6u]));

    // |dy| = 6, 5 (h = 10, w = 21: S16[lx+2] U S16[lx+7]; slots ly+2, ly+3, ly+13, ly+14)
    int2 c10 = rmin_max(
        rmin_max(tgS16[ly + 2u][lx + 2u], tgS16[ly + 2u][lx + 7u]),
        rmin_max(tgS16[ly + 3u][lx + 2u], tgS16[ly + 3u][lx + 7u]));
    int2 c10b = rmin_max(
        rmin_max(tgS16[ly + 13u][lx + 2u], tgS16[ly + 13u][lx + 7u]),
        rmin_max(tgS16[ly + 14u][lx + 2u], tgS16[ly + 14u][lx + 7u]));
    acc = rmin_max(acc, rmin_max(c10, c10b));

    // |dy| = 4, 3, 2, 1 (h = 11, w = 23: S16[lx+1] U S16[lx+8]; slots ly+4..7, ly+9..12)
    int2 c11a = rmin_max(
        rmin_max(tgS16[ly + 4u][lx + 1u], tgS16[ly + 4u][lx + 8u]),
        rmin_max(tgS16[ly + 5u][lx + 1u], tgS16[ly + 5u][lx + 8u]));
    int2 c11b = rmin_max(
        rmin_max(tgS16[ly + 6u][lx + 1u], tgS16[ly + 6u][lx + 8u]),
        rmin_max(tgS16[ly + 7u][lx + 1u], tgS16[ly + 7u][lx + 8u]));
    int2 c11c = rmin_max(
        rmin_max(tgS16[ly + 9u][lx + 1u], tgS16[ly + 9u][lx + 8u]),
        rmin_max(tgS16[ly + 10u][lx + 1u], tgS16[ly + 10u][lx + 8u]));
    int2 c11d = rmin_max(
        rmin_max(tgS16[ly + 11u][lx + 1u], tgS16[ly + 11u][lx + 8u]),
        rmin_max(tgS16[ly + 12u][lx + 1u], tgS16[ly + 12u][lx + 8u]));
    acc = rmin_max(acc, rmin_max(rmin_max(c11a, c11b), rmin_max(c11c, c11d)));

    // dy = 0 (h = 12, w = 25: S16[lx+0] U S16[lx+9]; slot ly+8)
    acc = rmin_max(acc, rmin_max(tgS16[ly + 8u][lx], tgS16[ly + 8u][lx + 9u]));

    // Write dilated mip 0 (all 64 threads)
    float dil0_min = ord2f(acc.x);
    float dil0_max = ord2f(acc.y);
    _TEX(_T2fw, (v21 + 32u) >> 5u).write(float4(dil0_min, dil0_max, dil0_min, dil0_min), uint2(v24, v88));

    // Dilated mip 1 (2x2) via SIMD shuffle in ordered-int space (bit-exact with zmin/zmax)
    int2 dil1 = rmin_max(acc, simd_shuffle_xor(acc, 1));
    dil1 = rmin_max(dil1, simd_shuffle_xor(dil1, 8));
    bool write_mip1 = ((lx & 1u) == 0u) && ((ly & 1u) == 0u);
    if (write_mip1) {
        float d1_min = ord2f(dil1.x);
        float d1_max = ord2f(dil1.y);
        _TEX(_T2fw, (v21 + 224u) >> 5u).write(float4(d1_min, d1_max, d1_min, d1_min),
            uint2(uint(int(v24) >> 1), uint(int(v88) >> 1)));
    }

    // Dilated mip 2 (4x4) via SIMD shuffle
    int2 dil2 = rmin_max(dil1, simd_shuffle_xor(dil1, 2));
    dil2 = rmin_max(dil2, simd_shuffle_xor(dil2, 16));
    bool write_mip2 = ((lx & 3u) == 0u) && ((ly & 3u) == 0u);
    if (write_mip2) {
        float d2_min = ord2f(dil2.x);
        float d2_max = ord2f(dil2.y);
        _TEX(_T2fw, (v21 + 192u) >> 5u).write(float4(d2_min, d2_max, d2_min, d2_min),
            uint2(uint(int(v24) >> 2), uint(int(v88) >> 2)));
    }

    // Undilated (raw center pixel) mip 1 (2x2) and mip 2 (4x4) using exact zmin/zmax tree order
    float2 raw0 = tgRaw[ly][lx];
    float r0_min = raw0.x;
    float r0_max = raw0.y;
    float r0_min_x1 = simd_shuffle_xor(r0_min, 1);
    float r0_min_y1 = simd_shuffle_xor(r0_min, 8);
    float r0_min_xy = simd_shuffle_xor(r0_min, 9);
    float r0_max_x1 = simd_shuffle_xor(r0_max, 1);
    float r0_max_y1 = simd_shuffle_xor(r0_max, 8);
    float r0_max_xy = simd_shuffle_xor(r0_max, 9);

    float raw1_min = zmin(zmin(zmin(r0_min, r0_min_x1), r0_min_y1), r0_min_xy);
    float raw1_max = zmax(zmax(zmax(r0_max, r0_max_x1), r0_max_y1), r0_max_xy);
    if (write_mip1) {
        _TEX(_T2fw, (v21 + 128u) >> 5u).write(float4(raw1_min, raw1_max, raw1_min, raw1_min),
            uint2(uint(int(v24) >> 1), uint(int(v88) >> 1)));
    }

    float r1_min_x2 = simd_shuffle_xor(raw1_min, 2);
    float r1_min_y2 = simd_shuffle_xor(raw1_min, 16);
    float r1_min_xy = simd_shuffle_xor(raw1_min, 18);
    float r1_max_x2 = simd_shuffle_xor(raw1_max, 2);
    float r1_max_y2 = simd_shuffle_xor(raw1_max, 16);
    float r1_max_xy = simd_shuffle_xor(raw1_max, 18);

    float raw2_min = zmin(zmin(zmin(raw1_min, r1_min_x2), r1_min_y2), r1_min_xy);
    float raw2_max = zmax(zmax(zmax(raw1_max, r1_max_x2), r1_max_y2), r1_max_xy);
    if (write_mip2) {
        _TEX(_T2fw, (v21 + 96u) >> 5u).write(float4(raw2_min, raw2_max, raw2_min, raw2_min),
            uint2(uint(int(v24) >> 2), uint(int(v88) >> 2)));
    }

    // Cross-simdgroup 8x8 reduction for both dilated mip 3 and undilated mip 3 in ONE barrier.
    // Simdgroup 1 passes lanes 0 (flat=32) and 4 (flat=36) to simdgroup 0 lane 0.
    int2 dil2_l4 = simd_shuffle(dil2, 4);
    float raw2_min_l4 = simd_shuffle(raw2_min, 4);
    float raw2_max_l4 = simd_shuffle(raw2_max, 4);

    if (_sg == 1u && _lane == 0u) {
        int2 dil_bot = rmin_max(dil2, dil2_l4);
        tgRed[0] = uint(dil_bot.x);
        tgRed[1] = uint(dil_bot.y);
        tgRed[2] = as_type<uint>(raw2_min);
        tgRed[3] = as_type<uint>(raw2_min_l4);
        tgRed[4] = as_type<uint>(raw2_max);
        tgRed[5] = as_type<uint>(raw2_max_l4);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (_sg == 0u && _lane == 0u) {
        int2 dil_top = rmin_max(dil2, dil2_l4);
        int2 dil3 = rmin_max(dil_top, int2(int(tgRed[0]), int(tgRed[1])));
        float d3_min = ord2f(dil3.x);
        float d3_max = ord2f(dil3.y);
        uint x3 = uint(int(v24) >> 3);
        uint y3 = uint(int(v88) >> 3);
        _TEX(_T2fw, (v21 + 64u) >> 5u).write(float4(d3_min, d3_max, d3_min, d3_min), uint2(x3, y3));

        float r3_min = zmin(as_type<float>(tgRed[3]), zmin(zmin(raw2_min, raw2_min_l4), as_type<float>(tgRed[2])));
        float r3_max = zmax(as_type<float>(tgRed[5]), zmax(zmax(raw2_max, raw2_max_l4), as_type<float>(tgRed[4])));
        _TEX(_T2fw, (v21 + 160u) >> 5u).write(float4(r3_min, r3_max, r3_min, r3_min), uint2(x3, y3));
    }
}
