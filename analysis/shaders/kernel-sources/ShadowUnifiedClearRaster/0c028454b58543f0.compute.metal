// CS_ShadowUnifiedClearRaster (0c028454b58543f0), hand-written.
// Interface (main0 signature, resource table layout, 16x16x1 groups) is the translator's; see
// ShadowUnifiedClearRaster.md for what every slot is and for each place the kernel departs.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
};

// ---- buffer access, bounded as the game's checked loads and stores are ---------------------------
static inline uint ldu(constant _Buf *b, uint o) {
    uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}
static inline float ldf(constant _Buf *b, uint o) { return as_type<float>(ldu(b, o)); }
static inline uint4 rowu(constant _Buf *b, uint r) { return uint4(ldu(b, r * 16u), ldu(b, r * 16u + 4u), ldu(b, r * 16u + 8u), ldu(b, r * 16u + 12u)); }
static inline float4 rowf(constant _Buf *b, uint r) { return as_type<float4>(rowu(b, r)); }
static inline void stu(constant _Buf *b, uint o, uint v) {
    uint i = o >> 2u;
    if (i < (uint(b->meta) >> 2u)) reinterpret_cast<device uint *>(b->p)[i] = v;
}

// ---- arithmetic helpers --------------------------------------------------------------------------
// The console's multiply: a zero operand wins over an infinity.
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// The console's min / max: of two zeros the result takes the sign bits OR-ed (min) / AND-ed (max).
static inline float cmin(float a, float b) {
    uint u = as_type<uint>(a) | as_type<uint>(b);
    return ((u & 0x7fffffffu) == 0u) ? as_type<float>(u) : fmin(a, b);
}
static inline float cmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float fract1(float x) { float f = fract(x); return (f >= 1.0f) ? 0.99999994f : f; }

// Distance of a light-space point from the centre of one cascade's box, 1 at its border.
static inline float cascade_edge(float3 l, float3 scale, float3 offset, bool depth_too) {
    float e = cmax(fabs(fma(scale.x, l.x, offset.x)), fabs(fma(scale.y, l.y, offset.y)));
    if (depth_too) {
        float t = -0.4f + fabs(fma(scale.z, l.z, offset.z + -0.5f));
        t = ((as_type<uint>(t) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, t);
        e = cmax(5.0000005f * t, e);          // t is +0, positive or +inf here: plain multiply
    }
    return e;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const memory_order mo = memory_order_relaxed;
    threadgroup atomic_uint next_index;     // thread numbering
    threadgroup atomic_uint group_flags;    // bit 1: some pixel took the moved depth; bit 0: some pixel is in the mask
    threadgroup atomic_uint group_far;      // largest moved depth taken (bits of a float >= 0)

    // ---- which thread of the 16x16 group this is (32 at a time, one SIMD group after another) ----
    atomic_store_explicit(&next_index, 0u, mo);
    atomic_store_explicit(&group_flags, 0u, mo);
    atomic_store_explicit(&group_far, 0u, mo);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = simd_broadcast_first(atomic_fetch_add_explicit(&next_index, (_lane == 0u) ? 32u : 0u, mo));
    uint index = base + _lane;
    uint tx = index % 16u, ty = (index / 16u) % 16u;
    uint2 px = uint2((_gid.x << 4u) + tx, (_gid.y << 4u) + ty);
    bool thread0 = ((ty << 4u) + tx) == 0u;

    uint t0 = _ab.ud[4], t1 = _ab.ud[5];        // the two descriptor tables, in bits
    constant _Buf *cbView  = _BUF(t1 >> 5u);
    constant _Buf *cbFrame = _BUF((t0 + 320u) >> 5u);
    uint3 hdr = rowu(_BUF((t1 + 224u) >> 5u), 0u).xyz;   // x: flags, y: count, z: groups per row

    // ---- the first threads of the dispatch clear three small tables ------------------------------
    uint linear = ((px.y * hdr.z) << 4u) + px.x;
    if (linear < 25u) {
        constant _Buf *a = _BUF((t0 + 1952u) >> 5u);
        stu(a, linear << 5u, 0u);
        stu(a, (linear << 5u) + 4u, 1u);
        stu(a, (linear << 5u) + 8u, 1u);
        constant _Buf *b = _BUF((t1 + 32u) >> 5u);
        stu(b, linear * 8u, 0u);
        stu(b, linear * 8u + 4u, 0u);
    }
    if (linear < ((hdr.y + 1023u) >> 10u)) {
        constant _Buf *c = _BUF((t1 + 64u) >> 5u);
        for (uint w = 0u; w < 25u; ++w) stu(c, linear * 100u + w * 4u, 0u);
    }

    // ---- per pixel -------------------------------------------------------------------------------
    float depth = _TEX(_T2fs, (t0 + 1184u) >> 5u).read(px, 0u).x;
    float fill = as_type<float>(((hdr.x >> 16u) & 1u) != 0u ? 255u : 0u);
    _TEX(_T2fw, (t0 + 2016u) >> 5u).write(float4(0.0f), px);
    _TEX(_T2fw, (t1 + 96u) >> 5u).write(float4(fill), px);

    bool in_mask = false;
    if (ldu(cbFrame, 1324u) != 0x3f800000u) {
        uint bit = uint(ldf(cbView, 68u)) * px.y + px.x;
        in_mask = ((1u << (bit & 31u)) & ldu(_BUF((t0 + 544u) >> 5u), (bit >> 5u) * 4u)) != 0u;
    }

    bool on = (rowu(_BUF((t0 + 2240u) >> 5u), 14u).y & 1u) != 0u;
    float out = depth;
    bool took = false;
    float moved = 0.0f;
    if (on) {
        moved = _TEX(_T2fs, (t0 + 1440u) >> 5u).read(px, 0u).x;
        bool active = false;
        if (0.0f != moved && moved > depth) {
            uint2 last = uint2(ldu(cbFrame, 900u), ldu(cbFrame, 904u)) - 1u;
            uint column = as_type<uint>(_TEX(_T2fs, (t0 + 1408u) >> 5u).read(uint2(min(last.x, px.x), min(last.y, px.y >> 4u)), 0u).x);
            active = (column & (1u << (px.y & 15u))) == 0u;
        }
        if (active) {
            // world position of the moved depth
            float s = zmul(ldf(cbView, 8u), 1.0f / ((ldf(cbView, 12u) + 1.0f) - moved));
            float ny = fma(-(float(px.y) * 2.0f), ldf(cbView, 80u), 1.0f);
            float nx = fma(float(px.x) * 2.0f, ldf(cbView, 76u), -1.0f);
            float3 origin = rowf(_BUF((t1 + 192u) >> 5u), 11u).xyz;
            float3 w;
            w.x = fma(s, fma(ldf(cbView, 16u), nx, fma(ldf(cbView, 20u), ny, ldf(cbView, 24u))), origin.x);
            w.y = fma(s, fma(ldf(cbView, 28u), nx, fma(ldf(cbView, 32u), ny, ldf(cbView, 36u))), origin.y);
            w.z = fma(s, fma(ldf(cbView, 40u), nx, fma(ny, ldf(cbView, 44u), ldf(cbView, 48u))), origin.z);

            // into light space, then against the four cascade boxes
            constant _Buf *cbShadow = _BUF((t1 + 160u) >> 5u);
            float3 r0 = rowf(cbShadow, 0u).xyz, r1 = rowf(cbShadow, 1u).xyz, r2 = rowf(cbShadow, 2u).xyz;
            float3 l;
            l.x = fma(r2.x, w.z, fma(r1.x, w.y, zmul(r0.x, w.x)));
            l.y = fma(r2.y, w.z, fma(r1.y, w.y, zmul(r0.y, w.x)));
            l.z = fma(r2.z, w.z, fma(r1.z, w.y, zmul(r0.z, w.x)));
            bool depth_too = rowu(cbShadow, 28u).y != 0u;
            uint4 r8 = rowu(cbShadow, 8u);
            float e0 = cascade_edge(l, rowf(cbShadow,  9u).xyz, rowf(cbShadow, 13u).xyz, depth_too);
            float e1 = cascade_edge(l, rowf(cbShadow, 10u).xyz, rowf(cbShadow, 14u).xyz, depth_too);
            float e2 = cascade_edge(l, rowf(cbShadow, 11u).xyz, rowf(cbShadow, 15u).xyz, depth_too);
            float e3 = cascade_edge(l, rowf(cbShadow, 12u).xyz, rowf(cbShadow, 16u).xyz, depth_too);
            float fade = 1.0f;
            if (r8.z != 0u) {
                float m = fmin(1.0f, cmin(cmin(e0, e1), e2));
                if (uint(int(as_type<float>(r8.w))) != 3u) m = cmin(m, e3);
                fade = fmin(fmax(fma(m, 16.666668f, -6.0f), 0.0f), 1.0f);
            }

            // 3x3 ordered dither of the fade
            float fx = fract1(0.33333334f * float(ldu(cbFrame, 1532u) + px.x));
            float fy = fract1(0.33333334f * float(ldu(cbFrame, 1536u) + px.y));
            uint cell = (ldu(cbFrame, 1520u) + uint(int(fma(9.0f, fy, 3.0f * fx)))) % 9u;
            float threshold = (cell != 0u)
                ? 0.1f * float((407331666u >> (((cell << 2u) + 28u) & 28u)) & 15u)
                : as_type<float>(1063675494u);
            took = fade >= threshold;
            out = (fade < threshold) ? depth : moved;
        }
    }

    // ---- what the group reports: flags and the farthest moved depth taken ------------------------
    uint flags = simd_or((took ? 2u : 0u) | (in_mask ? 1u : 0u));
    uint far = simd_max((took && moved > 0.0f) ? as_type<uint>(moved) : 0u);
    if (simd_is_first()) {
        if (flags != 0u) atomic_fetch_or_explicit(&group_flags, flags, mo);
        if (far != 0u) atomic_fetch_max_explicit(&group_far, far, mo);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread0) {
        float m = as_type<float>(atomic_load_explicit(&group_far, mo));
        uint packed = (uint(ceil(65535.0f * m)) & 65535u) | (atomic_load_explicit(&group_flags, mo) << 16u);
        _TEX(_Tbfw, (t0 + 1920u) >> 5u).write(float4(as_type<float>(packed)), hdr.z * _gid.y + _gid.x + (hdr.y << 1u));
    }
    _TEX(_T2fw, (t1 + 128u) >> 5u).write(float4(out), px);
}
