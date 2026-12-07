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

static inline float med3_clamp(float x, float lo, float hi) {
    const float f_lo = fmin(x, lo);
    const float f_hi = fmax(x, lo);
    const float mid  = fmin(f_hi, hi);
    const bool is_nan = (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
    return is_nan ? fmin(f_lo, hi) : fmax(f_lo, mid);
}

struct DofParams {
    float focalLen;   // v125
    float aperture;   // v129
    float focusDist;  // v133
    float sensorScale;// v66
    float maxCocPx;   // v418
    float cocScale;   // v433
    float nearStart;
    float nearEnd;
    float farStart;
    float farEnd;
    float nearMaxCoc;
    float farMaxCoc;
    uint  mode;       // v262 (0 = physical, nonzero = artist)
};

static inline float compute_coc(float depth, thread const DofParams &p) {
    float res;
    if (p.mode == 0u) {
        const float d1000 = mulz(1000.0f, depth);
        const float num   = fma(1000.0f, depth, -0.0f - p.focusDist);
        const float t1    = mulz(p.aperture, p.sensorScale);
        const float t2    = mulz(num, 1.0f / d1000);
        const float t3    = mulz(t1, t2);
        const float t4    = mulz(p.focalLen, 1.0f / (p.focusDist - p.focalLen));
        const float raw   = mulz(t3, t4);
        const float c1    = med3_clamp(raw, -1.0f, 1.0f);
        const float c0    = mulz(p.cocScale, mulz(p.maxCocPx, c1) * 0.5f);

        if (p.farMaxCoc <= 0.0f && p.nearMaxCoc <= 0.0f) {
            res = c0;
        } else if (p.nearEnd > depth) {
            const float t = fmin(fmax(mulz(depth - p.nearStart, 1.0f / (p.nearEnd - p.nearStart)), 0.0f), 1.0f);
            const float s = fma(mulz(t, t), -2.0f * t + 3.0f, -1.0f);
            const float nc = mulz(p.nearMaxCoc, s);
            res = zmin(c0, nc);
        } else if (p.farStart < depth) {
            const float t = fmin(fmax(mulz(depth - p.farStart, 1.0f / (p.farEnd - p.farStart)), 0.0f), 1.0f);
            const float fc = mulz(mulz(p.farMaxCoc, mulz(t, t)), -2.0f * t + 3.0f);
            res = zmax(c0, fc);
        } else {
            res = c0;
        }
    } else {
        if (p.nearEnd > depth) {
            const float t = fmin(fmax(mulz(depth - p.nearStart, 1.0f / (p.nearEnd - p.nearStart)), 0.0f), 1.0f);
            const float s = fma(mulz(t, t), -2.0f * t + 3.0f, -1.0f);
            res = mulz(p.nearMaxCoc, s);
        } else if (p.farStart < depth) {
            const float t = fmin(fmax(mulz(depth - p.farStart, 1.0f / (p.farEnd - p.farStart)), 0.0f), 1.0f);
            res = mulz(mulz(p.farMaxCoc, mulz(t, t)), -2.0f * t + 3.0f);
        } else {
            res = 0.0f;
        }
    }
    return med3_clamp(res, -23.0f, 23.0f);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float3 upper;

    const uint tid = (_sg << 5u) + _lane;
    const uint lx = tid & 7u;
    const uint ly = (tid >> 3u) & 7u;

    const uint table = _ab.ud[5];
    constant _Buf *cb_dim = _BUF((table + 192u) >> 5u);
    const float invW = as_type<float>(_ldc(cb_dim->p, cb_dim->meta, 16u));
    const float invH = as_type<float>(_ldc(cb_dim->p, cb_dim->meta, 20u));

    const float px = float((_gid.x << 3u) + lx);
    const float py = float((_gid.y << 3u) + ly);
    const float2 uv = float2(mulz(invW, px), mulz(invH, py));

    const sampler smp0 = _ab.ss[0].s;
    const float4 d_raw = _TEX(_T2fs, (table + 96u) >> 5u).gather(smp0, uv, int2(0), component::x);

    constant _Buf *cb_dof = _BUF((table + 160u) >> 5u);
    const float depthScale = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 8u));
    const float depthBias  = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 12u));

    const float d0 = mulz(depthScale, 1.0f / (depthBias + (1.0f - d_raw.x)));
    const float d1 = mulz(depthScale, 1.0f / (depthBias + (1.0f - d_raw.y)));
    const float d2 = mulz(depthScale, 1.0f / (depthBias + (1.0f - d_raw.z)));
    const float d3 = mulz(depthScale, 1.0f / (depthBias + (1.0f - d_raw.w)));

    const float dmax = zmax(zmax(zmax(d0, d1), d2), d3);

    constant _Buf *cb_focus = _BUF(table >> 5u);
    DofParams p;
    p.focalLen  = as_type<float>(_ldc(cb_focus->p, cb_focus->meta, 4u));
    p.aperture  = as_type<float>(_ldc(cb_focus->p, cb_focus->meta, 8u));
    p.focusDist = as_type<float>(_ldc(cb_focus->p, cb_focus->meta, 12u));

    const bool do_min = !(p.focalLen >= p.focusDist);
    const bool do_max =  (p.focalLen <  p.focusDist);

    float coc_min = 0.0f;
    float coc_max = 0.0f;
    if (do_min || do_max) {
        p.mode        = _ldc(cb_dof->p, cb_dof->meta, 232u);
        p.nearStart   = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 80u));
        p.nearEnd     = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 84u));
        p.farStart    = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 88u));
        p.farEnd      = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 92u));
        p.nearMaxCoc  = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 144u));
        p.farMaxCoc   = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 148u));
        p.sensorScale = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 168u));
        p.cocScale    = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 180u));
        p.maxCocPx    = as_type<float>(_ldc(cb_dof->p, cb_dof->meta, 220u));

        if (do_min) {
            const float dmin = zmin(zmin(zmin(d0, d1), d2), d3);
            coc_min = compute_coc(dmin, p);
        }
        if (do_max) {
            coc_max = compute_coc(dmax, p);
        }
    }

    const float abs_min = as_type<float>(as_type<uint>(coc_min) & 0x7fffffffu);
    const float abs_max = fabs(coc_max);
    float minCoc = zmin(abs_min, abs_max);
    float maxCoc = zmax(abs_min, abs_max);

    const float4 s1 = _TEX(_T2fs, (table + 64u) >> 5u).sample(_ab.ss[1].s, uv, level(0.0f));
    const float4 s2 = _TEX(_T2fs, (table + 32u) >> 5u).gather(smp0, uv, int2(0), component::x);
    const float m1 = zmax(zmax(zmax(s1.x, s1.y), s1.z), s1.w);
    const float m2 = zmax(zmax(zmax(s2.x, s2.y), s2.z), s2.w);
    float maxOther = zmax(m2, m1);

    // 32-lane simdgroup reduction (console butterfly order: 1, 2, 8, 16, 4).
    #define REDUCE_STEP(d) \
        minCoc   = zmin(minCoc,   simd_shuffle_xor(minCoc,   d)); \
        maxCoc   = zmax(maxCoc,   simd_shuffle_xor(maxCoc,   d)); \
        maxOther = zmax(maxOther, simd_shuffle_xor(maxOther, d))
    REDUCE_STEP(1);
    REDUCE_STEP(2);
    REDUCE_STEP(8);
    REDUCE_STEP(16);
    REDUCE_STEP(4);
    #undef REDUCE_STEP

    if (tid == 32u) {
        upper = float3(maxCoc, minCoc, maxOther);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float3 u = upper;
        const float out_x = zmax(u.x, maxCoc);
        const float out_y = zmax(u.z, maxOther);
        const float out_z = zmin(u.y, minCoc);
        _TEX(_T2fw, (table + 128u) >> 5u).write(float4(out_x, out_y, out_z, 0.0f), _gid.xy);
    }
}
