#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

// CS_BatchCullMeshlets_Prev (fc5e66f8f873d3bb), hand-written.
// 64x1x1 threadgroup: one group per batch (_gid.x), one thread per meshlet (_lid.x).
// Exact interface & bounds-checked buffer loads matching the checked translated reference.

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)

typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read_write> _Tbfw;

struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

struct View {
    device uint *p;
    uint n;
    uint bytes;
};

static inline View viewOf(constant _Buf *b) {
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u, uint(b->meta)};
}

static inline uint ldU(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.n) ? (v.p + i) : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float ldF(View v, uint o) { return as_type<float>(ldU(v, o)); }
static inline float2 ld2(View v, uint o) { return float2(ldF(v, o), ldF(v, o + 4u)); }
static inline float3 ld3(View v, uint o) { return float3(ldF(v, o), ldF(v, o + 4u), ldF(v, o + 8u)); }
static inline float4 ld4(View v, uint o) { return float4(ldF(v, o), ldF(v, o + 4u), ldF(v, o + 8u), ldF(v, o + 12u)); }
static inline int sext16(uint v) { return int(v << 16u) >> 16; }

static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float lengthSq(float3 v) { return fma(v.z, v.z, fma(v.y, v.y, v.x * v.x)); }

struct Xform {
    float3 ax, ay, az, t;
};

static inline Xform loadXform(View v, uint o) {
    float4 r0 = ld4(v, o);
    float4 r1 = ld4(v, o + 16u);
    float4 r2 = ld4(v, o + 32u);
    return Xform{r0.xyz, r1.xyz, r2.xyz, float3(r0.w, r1.w, r2.w)};
}

static inline float3 rotate(Xform m, float3 v) {
    return fma(float3(v.z), m.az, fma(float3(v.y), m.ay, v.x * m.ax));
}

enum : uint {
    kViewBatchBase     = 0u,
    kViewTransformBase = 4u,
    kViewMatrix        = 12u,
    kViewProj          = 76u,
    kViewWorldToClip   = 140u,
    kViewCameraOrigin  = 204u,
    kViewCameraCell    = 216u,
    kViewDirection     = 220u,
    kViewEye           = 232u,
};

enum : uint {
    kCullCone      = 1u,
    kCullFrustum   = 2u,
    kCullOcclusion = 4u,
    kConeParallel  = 8u,
};

static inline bool sphereInFrustum(View view, float3 center, float radius) {
    if (!(0.0f < radius)) return false;

    float3 v = fma(float3(center.z), ld3(view, kViewMatrix + 32u),
               fma(float3(center.y), ld3(view, kViewMatrix + 16u), center.x * ld3(view, kViewMatrix)))
             + ld3(view, kViewMatrix + 48u);

    const uint P = kViewProj;
    float4 rowX = float4(ldF(view, P),       ldF(view, P + 16u), ldF(view, P + 32u), ldF(view, P + 48u));
    float4 rowY = float4(ldF(view, P + 4u),  ldF(view, P + 20u), ldF(view, P + 36u), ldF(view, P + 52u));
    float4 rowW = float4(ldF(view, P + 12u), ldF(view, P + 28u), ldF(view, P + 44u), ldF(view, P + 60u));

    float4 planes[4] = { rowW + rowX, rowW - rowX, rowW - rowY, rowW + rowY };
    for (int i = 0; i < 4; ++i) {
        float4 p = planes[i];
        float inv = rsqrt(fma(p.z, p.z, fma(p.w, p.w, fma(p.x, p.x, p.y * p.y))));
        float d = fma(v.z, inv * p.z, fma(inv, p.w, fma(v.x, inv * p.x, v.y * (inv * p.y))));
        if (!(d >= -radius)) return false;
    }
    return true;
}

static inline void accumCorner(float4 c, thread float &nearest, thread float2 &ndcMin, thread float2 &ndcMax) {
    float inv = 1.0f / c.w;
    float depth = (c.z <= c.w) ? mulz(c.z, inv) : 1.0f;
    nearest = fmax(nearest, depth);
    float2 ndc = float2(mulz(c.x, inv), mulz(c.y, inv));
    ndcMin = fmin(ndcMin, ndc);
    ndcMax = fmax(ndcMax, ndc);
}

static inline bool boxVisibleInDepthPyramid(View view, float2 pyramidSize, _T2fs pyramid,
                                            float3 center, float radius)
{
    float4 c0 = ld4(view, kViewWorldToClip);
    float4 c1 = ld4(view, kViewWorldToClip + 16u);
    float4 c2 = ld4(view, kViewWorldToClip + 32u);
    float4 c3 = ld4(view, kViewWorldToClip + 48u);
    float3 lo = center - radius;
    float3 hi = center + radius;

    // Factor 8 AABB corner transforms while preserving exact c3 + fma(z, c2, fma(y, c1, x * c0)) rounding.
    // Single pass avoids storing float4 clip[8] (32 registers) and halves 1/w divisions (8 vs 16).
    float4 x0 = lo.x * c0;
    float4 x1 = hi.x * c0;
    float4 y00 = fma(float4(lo.y), c1, x0);
    float4 y01 = fma(float4(lo.y), c1, x1);
    float4 y10 = fma(float4(hi.y), c1, x0);
    float4 y11 = fma(float4(hi.y), c1, x1);

    float nearest = -1.0f;
    float2 ndcMin = float2(1.0f);
    float2 ndcMax = float2(-1.0f);

    accumCorner(c3 + fma(float4(lo.z), c2, y00), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(lo.z), c2, y01), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(lo.z), c2, y10), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(lo.z), c2, y11), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(hi.z), c2, y00), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(hi.z), c2, y01), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(hi.z), c2, y10), nearest, ndcMin, ndcMax);
    accumCorner(c3 + fma(float4(hi.z), c2, y11), nearest, ndcMin, ndcMax);

    if (!(1.0f > nearest)) return true;

    float baseW = exp2(floor(log2(pyramidSize.x * 0.5f)));
    float baseH = exp2(floor(log2(pyramidSize.y * 0.5f)));
    float rx0 = floor(mulz(baseW, fma(ndcMin.x,  0.5f, 0.5f)));
    float rx1 = ceil (mulz(baseW, fma(ndcMax.x,  0.5f, 0.5f)));
    float ry0 = floor(mulz(baseH, fma(ndcMax.y, -0.5f, 0.5f)));
    float ry1 = ceil (mulz(baseH, fma(ndcMin.y, -0.5f, 0.5f)));

    float coarse = fmax(0.0f, -1.0f + ceil(log2(fmax(rx1 - rx0, ry1 - ry0))));
    float level  = fmax(0.0f, -1.0f + coarse);
    float scale = 0.0f;
    int tx = 0, ty = 0, cols = 0, rows = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        scale = exp2(-level);
        tx = int(floor(mulz(scale, rx0)));
        ty = int(floor(mulz(scale, ry0)));
        cols = int(uint(int(ceil(mulz(scale, rx1)))) - uint(tx));
        rows = int(uint(int(ceil(mulz(scale, ry1)))) - uint(ty));
        if (cols <= 4 && rows <= 4) break;
        level = coarse;
    }

    float u = (0.5f + float(tx)) * (1.0f / floor(mulz(scale, baseW)));
    float v = (0.5f + float(ty)) * (1.0f / floor(mulz(scale, baseH)));

    float farthest = 1.0f;
    if (cols > 0 && rows > 0) {
        uint lod = uint(rint(fmax(level, 0.0f)));
        bool none = is_null_texture(pyramid);
        float w = float(none ? 0u : pyramid.get_width(lod));
        float h = float(none ? 0u : pyramid.get_height(lod));
        float fx = floor(u * w - 0.5f);
        float fy = floor(v * h - 0.5f);
        cols = min(cols, 4);
        rows = min(rows, 4);
        for (int j = 0; j < rows; ++j) {
            uint y = uint(int(fmin(fmax(fy + float(j), 0.0f), h - 1.0f)));
            for (int i = 0; i < cols; ++i) {
                uint x = uint(int(fmin(fmax(fx + float(i), 0.0f), w - 1.0f)));
                farthest = fmin(farthest, pyramid.read(uint2(x, y), lod).x);
            }
        }
    }
    return nearest >= farthest;
}

// SIMD-compacted append: 1 device atomic per simdgroup (instead of up to 32) when counter is in-bounds.
// Preserves exact OOB behavior (no atomic, all lanes get n = 0).
static inline void appendMeshlet(constant uchar *_rh, uint table, uint counterOffset, uint listBase, uint id, uint lane) {
    View counters = viewOf(_BUF((table + 128u) >> 5u));
    uint n = 0u;
    if (ulong(counterOffset) + 4ul <= ulong(counters.bytes)) {
        uint mask = uint(simd_vote::vote_t(simd_ballot(true)));
        uint count = popcount(mask);
        uint prefix = popcount(mask & ((1u << lane) - 1u));
        uint first = ctz(mask);
        uint base = 0u;
        if (lane == first) {
            base = atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_uint *>(counters.p + (counterOffset >> 2u)),
                count, memory_order_relaxed);
        }
        n = simd_broadcast(base, first) + prefix;
    }
    _TEX(_Tbfw, (table + 96u) >> 5u).write(float4(as_type<float>(id)), uint(listBase + n));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint table = _ab.ud[4];
    View view  = viewOf(_BUF((table + 32u) >> 5u));
    View scene = viewOf(_BUF((_ab.ud[6] << 5u) >> 5u));

    const uint batch = ldU(view, kViewBatchBase) + _gid.x * 24u;
    const uint w0 = ldU(scene, batch);
    const uint w1 = ldU(scene, batch + 4u);
    const uint w2 = ldU(scene, batch + 8u);
    const uint w3 = ldU(scene, batch + 12u);
    const uint w4 = ldU(scene, batch + 16u);

    const uint flags       = w0 >> 24u;
    const uint instance    = w3 >> 16u;
    const uint meshlet     = (w3 & 0xffffu) + _lid.x;
    const uint id          = (instance << 16u) | meshlet;
    const uint listBase    = w4 & 0xfffffu;
    const uint counterOffs = ((w4 >> 20u) & 1023u) * (_ab.ud[5] & 0x3ffffffu);
    const bool skinned     = int(w4) < 0;

    View mesh = viewOf(_BUF(w0 & 0xffffffu));
    const uint meshHeader = ldU(mesh, 0u);
    if (!((meshHeader & 0x1ffffu) > meshlet)) return;
    const uint record = 12u + (meshlet << 4u);

    if ((flags & 7u) == 0u) {
        appendMeshlet(_rh, table, counterOffs, listBase, id, _lane);
        return;
    }

    const uint boneBase = (w2 << 4u) & 0x0ffffff0u;
    Xform m;
    if (((w1 >> 30u) & 1u) == 0u) {
        m = loadXform(scene, ldU(view, kViewTransformBase) + (w1 & 0xffffffu) * 48u);
    } else {
        uint slot = instance;
        if (!skinned) {
            uint stride = (w2 >> 22u) & 252u;
            if (stride != 0u)
                slot = ldU(scene, instance * stride + boneBase) & (0xffffffffu >> (24u & ~(w2 >> 27u)));
        }
        const uint at = slot * ((w1 >> 22u) & 252u) + ((w1 & 0xffffffu) << 4u);
        m = loadXform(scene, at);

        float3 origin = ld3(view, kViewCameraOrigin);
        uint cameraCell = ldU(view, kViewCameraCell);
        int cellX = sext16(cameraCell), cellY = sext16(cameraCell >> 16u);
        float2 t = m.t.xy - origin.xy;
        if (((w1 >> 30u) & 2u) == 0u) {
            float2 q = trunc(0.03125f * m.t.xy);
            t = fma(float2(32.0f), q - float2(float(cellX), float(cellY)), fma(float2(-32.0f), q, t));
        } else {
            uint cell = ldU(scene, at + 100u);
            t.x += float(int((uint(sext16(cell)) - uint(cellX)) << 5u));
            t.y += float(int((uint(sext16(cell >> 16u)) - uint(cellY)) << 5u));
        }
        m.t = float3(t, m.t.z - origin.z);
    }

    if (skinned) {
        int bone;
        if ((meshHeader & 0x20000000u) == 0u) {
            uint at = ((((meshHeader << 4u) & 0x1ffff0u) | 12u) + (ldU(mesh, 8u) << 1u) + (ldU(mesh, 4u) << 2u))
                    + (meshlet << 1u);
            uint word = ldU(mesh, at);
            bone = int(((at >> 1u) & 1u) == 1u ? word : word << 16u) >> 16;
        } else {
            bone = int((meshHeader >> 17u) & 0xfffu);
        }
        if (bone < 0) {
            appendMeshlet(_rh, table, counterOffs, listBase, id, _lane);
            return;
        }
        uint index = uint(bone);
        const uint w5 = ldU(scene, batch + 20u);
        const uint remapBase = (w5 << 4u) & 0x0ffffff0u;
        if (remapBase != 0u) {
            index += ((w5 >> 24u) << 8u) | (w2 >> 24u);
            uint word = ldU(scene, remapBase + ((index >> 2u) & 0x3fcu));
            uint mask = word & 0xffffu;
            uint bit = 1u << (index & 15u);
            uint page = index & 0xfffff000u;
            index = (mask & bit) != 0u ? (((word >> 16u) + popcount(mask & (bit - 1u)) + 1u) | page) : page;
        }
        const uint at = boneBase + index * 48u;
        float4 b0 = ld4(scene, at), b1 = ld4(scene, at + 16u), b2 = ld4(scene, at + 32u);
        Xform s;
        s.ax = rotate(m, float3(b0.x, b1.x, b2.x));
        s.ay = rotate(m, float3(b0.y, b1.y, b2.y));
        s.az = rotate(m, float3(b0.z, b1.z, b2.z));
        s.t  = rotate(m, float3(b0.w, b1.w, b2.w)) + m.t;
        m = s;
    }

    const uint p0 = ldU(mesh, record + 8u);
    const uint p1 = ldU(mesh, record + 12u);
    float extent = float(1u << (((p0 >> 28u) + 7u) & 31u));
    float3 q = float3(float(p0 & 0xfffu), float((p0 >> 12u) & 0xfffu), float(p1 & 0xfffu));
    float3 local = fma(float3(0.0004884005f * extent), q, float3(-extent));
    float3 center = rotate(m, local) + m.t;
    float maxScale = fmax(fmax(sqrt(lengthSq(m.ax)), sqrt(lengthSq(m.ay))), sqrt(lengthSq(m.az)));
    float radius = fma(maxScale, float(as_type<half>(ushort(ldU(mesh, record) >> 16u))), 0.0f);

    if ((flags & kCullCone) != 0u && (p1 >> 14u) != 0u) {
        const float k = 0.031746034f;
        float a = fma(k, float((p1 >> 14u) & 63u), -1.0f);
        float b = fma(k, float((p1 >> 20u) & 63u), -1.0f);
        float z = (1.0f - fabs(a)) - fabs(b);
        float fold = fmin(fmax(-z, 0.0f), 1.0f);
        float3 axis = float3(((0.0f <= a) ? -fold : fold) + a, ((0.0f <= b) ? -fold : fold) + b, z);
        axis *= rsqrt(fma(axis.z, axis.z, fma(axis.x, axis.x, axis.y * axis.y)));
        float cutoff = fma(k, float(p1 >> 26u), -1.0f);

        float3 n = rotate(m, axis);
        float inv = rsqrt(fma(n.z, n.z, fma(n.x, n.x, n.y * n.y)));
        n = float3(mulz(inv, n.x), mulz(inv, n.y), mulz(inv, n.z));

        bool facing;
        if ((flags & kConeParallel) == 0u) {
            float3 d = center - ld3(view, kViewEye);
            float dist = sqrt(fma(d.z, d.z, fma(d.y, d.y, d.x * d.x)));
            facing = fma(d.z, n.z, fma(d.x, n.x, d.y * n.y)) < fma(cutoff, -dist, radius);
        } else {
            float3 dir = ld3(view, kViewDirection);
            facing = fma(dir.z, n.z, fma(dir.x, n.x, dir.y * n.y)) > cutoff;
        }
        if (!facing) return;
    }

    if ((flags & kCullFrustum) != 0u && !sphereInFrustum(view, center, radius)) return;

    if ((flags & kCullOcclusion) != 0u) {
        float2 pyramidSize = ld2(viewOf(_BUF(table >> 5u)), 68u);
        if (!boxVisibleInDepthPyramid(view, pyramidSize, _TEX(_T2fs, (table + 64u) >> 5u), center, radius)) return;
    }

    appendMeshlet(_rh, table, counterOffs, listBase, id, _lane);
}
