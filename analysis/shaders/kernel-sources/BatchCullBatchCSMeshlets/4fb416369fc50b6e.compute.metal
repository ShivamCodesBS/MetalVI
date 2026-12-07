#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

// BatchCullBatchCSMeshlets (4fb416369fc50b6e), hand-written.
// 64x1x1 threadgroup: one group per batch (_gid.x), one thread per meshlet (_lid.x).
// Exact interface & bounds-checked buffer loads matching the checked translated reference.
// Key optimizations:
// - Collapsed 6,551 lines (4x duplicated occlusion, 2x duplicated frustum, sv255 load branches)
//   into ~275 lines of clean unified Metal.
// - Uniform constant-address-space views (CView) for batch, transform, camera CB, and pyramid size.
// - Single atomic_fetch_add(..., 64u) on uniform empty-list sentinel path (was 64 atomics).
// - SIMD-compacted survivor append (1 device atomic per simdgroup instead of up to 32).
// - Single-pass factored AABB depth-pyramid occlusion (halves 1/w divisions and avoids 32-reg array).

struct _Buf { device uchar *p; ulong tex; ulong meta; };
struct _CBuf { constant uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _CBUF(i) (reinterpret_cast<constant _CBuf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)

typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read> _Tbfr;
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

struct CView {
    constant uint *p;
    uint n;
};

static inline View viewOf(constant _Buf *b) {
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u, uint(b->meta)};
}

static inline CView cviewOf(constant _CBuf *b) {
    return CView{reinterpret_cast<constant uint *>(b->p), uint(b->meta) >> 2u};
}

static inline uint ldU(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.n) ? (v.p + i) : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline uint cldU(CView v, uint o) {
    uint i = o >> 2u;
    constant uint *q = (i < v.n) ? (v.p + i) : reinterpret_cast<constant uint *>(0ul);
    return *q;
}

static inline float cldF(CView v, uint o) { return as_type<float>(cldU(v, o)); }
static inline float2 cld2(CView v, uint o) { return float2(cldF(v, o), cldF(v, o + 4u)); }
static inline float3 cld3(CView v, uint o) { return float3(cldF(v, o), cldF(v, o + 4u), cldF(v, o + 8u)); }
static inline float4 cld4(CView v, uint o) { return float4(cldF(v, o), cldF(v, o + 4u), cldF(v, o + 8u), cldF(v, o + 12u)); }

static inline int sext16(uint v) { return int(v << 16u) >> 16; }
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float lengthSq(float3 v) { return fma(v.z, v.z, fma(v.y, v.y, v.x * v.x)); }

struct Xform {
    float3 ax, ay, az, t;
};

static inline Xform loadXformC(CView v, uint o) {
    float4 r0 = cld4(v, o);
    float4 r1 = cld4(v, o + 16u);
    float4 r2 = cld4(v, o + 32u);
    return Xform{r0.xyz, r1.xyz, r2.xyz, float3(r0.w, r1.w, r2.w)};
}

static inline float3 rotate(Xform m, float3 v) {
    return fma(float3(v.z), m.az, fma(float3(v.y), m.ay, float3(mulz(m.ax.x, v.x), mulz(m.ax.y, v.x), mulz(m.ax.z, v.x))));
}

enum : uint {
    kCullCone      = 1u,
    kCullFrustum   = 2u,
    kCullOcclusion = 4u,
    kConeParallel  = 8u,
};

static inline bool sphereInFrustum(CView camCB, float3 center, float radius) {
    if (!(0.0f < radius)) return false;

    float3 wv0 = cld3(camCB, 0u);
    float3 wv1 = cld3(camCB, 16u);
    float3 wv2 = cld3(camCB, 32u);
    float3 wv3 = cld3(camCB, 48u);
    float3 v = fma(float3(center.z), wv2,
               fma(float3(center.y), wv1, float3(mulz(wv0.x, center.x), mulz(wv0.y, center.x), mulz(wv0.z, center.x))))
             + wv3;

    float4 p0 = cld4(camCB, 64u);
    float4 p1 = cld4(camCB, 80u);
    float4 p2 = cld4(camCB, 96u);
    float4 p3 = cld4(camCB, 112u);

    float4 rowX = float4(p0.x, p1.x, p2.x, p3.x);
    float4 rowY = float4(p0.y, p1.y, p2.y, p3.y);
    float4 rowW = float4(p0.w, p1.w, p2.w, p3.w);

    float4 planes[4] = { rowW + rowX, rowW - rowX, rowW - rowY, rowW + rowY };
    float negR = -0.0f - radius;
    for (int i = 0; i < 4; ++i) {
        float4 p = planes[i];
        float inv = rsqrt(fma(p.z, p.z, fma(p.w, p.w, fma(p.x, p.x, p.y * p.y))));
        float nx = mulz(inv, p.x);
        float ny = mulz(inv, p.y);
        float nz = mulz(inv, p.z);
        float d = fma(v.z, nz, fma(inv, p.w, fma(v.x, nx, mulz(v.y, ny))));
        if (!(d >= negR)) return false;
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

static inline bool boxVisibleInDepthPyramid(CView camCB, float2 pyramidSize, _T2fs pyramid,
                                            float3 center, float radius)
{
    float4 c0 = cld4(camCB, 22u * 16u);
    float4 c1 = cld4(camCB, 23u * 16u);
    float4 c2 = cld4(camCB, 24u * 16u);
    float4 c3 = cld4(camCB, 25u * 16u);

    float3 lo = center - radius;
    float3 hi = center + radius;

    float4 x0 = float4(mulz(c0.x, lo.x), mulz(c0.y, lo.x), mulz(c0.z, lo.x), mulz(c0.w, lo.x));
    float4 x1 = float4(mulz(c0.x, hi.x), mulz(c0.y, hi.x), mulz(c0.z, hi.x), mulz(c0.w, hi.x));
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

    float baseW = exp2(floor(log2(mulz(pyramidSize.x, 0.5f))));
    float baseH = exp2(floor(log2(mulz(pyramidSize.y, 0.5f))));
    float rx0 = floor(mulz(baseW, fma(ndcMin.x,  0.5f, 0.5f)));
    float rx1 = ceil (mulz(baseW, fma(ndcMax.x,  0.5f, 0.5f)));
    float ry0 = floor(mulz(baseH, fma(ndcMax.y, -0.5f, 0.5f)));
    float ry1 = ceil (mulz(baseH, fma(ndcMin.y, -0.5f, 0.5f)));

    float coarse = fmax(0.0f, -1.0f + ceil(log2(fmax(rx1 - rx0, ry1 - ry0))));
    float level  = fmax(0.0f, -1.0f + coarse);
    float scale = 0.0f;
    int tx = 0, ty = 0, cols = 0, rows = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        scale = exp2(-0.0f - level);
        tx = int(floor(mulz(scale, rx0)));
        ty = int(floor(mulz(scale, ry0)));
        cols = int(uint(int(ceil(mulz(scale, rx1)))) - uint(tx));
        rows = int(uint(int(ceil(mulz(scale, ry1)))) - uint(ty));
        if (cols <= 4 && rows <= 4) break;
        level = coarse;
    }

    float u = mulz(0.5f + float(tx), 1.0f / floor(mulz(scale, baseW)));
    float v = mulz(0.5f + float(ty), 1.0f / floor(mulz(scale, baseH)));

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

static inline void appendMeshlet(constant uchar *_rh, uint table, uint counterOffset, uint listBase, uint id, uint lane) {
    View counters = viewOf(_BUF((table + 160u) >> 5u));
    uint n = 0u;
    if (ulong(counterOffset) + 4ul <= ulong(counters.bytes)) {
        uint mask   = uint(simd_vote::vote_t(simd_ballot(true)));
        uint count  = popcount(mask);
        uint prefix = popcount(mask & ((1u << lane) - 1u));
        uint first  = ctz(mask);
        uint base   = 0u;
        if (lane == first) {
            base = atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_uint *>(counters.p + (counterOffset >> 2u)),
                count, memory_order_relaxed);
        }
        n = simd_broadcast(base, first) + prefix;
    }
    _TEX(_Tbfw, (table + 128u) >> 5u).write(float4(as_type<float>(id)), uint(listBase + n));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint table      = _ab.ud[4];
    const uint batchOffs  = (_ab.ud[5] + _gid.x) << 4u;
    const uint param20    = _ab.ud[6];

    CView batchBuf = cviewOf(_CBUF((table + 64u) >> 5u));
    const uint w1 = cldU(batchBuf, batchOffs + 4u);
    const uint w2 = cldU(batchBuf, batchOffs + 8u);

    const uint bucket = ((w2 >> 24u) << 10u) | (w1 >> 22u);
    const uint listBaseWord = simd_broadcast_first(as_type<uint>(_TEX(_Tbfr, table >> 5u).read(bucket).x));
    const uint counterOffs = bucket * (param20 & 0x3ffffffu);

    if (listBaseWord == 0xffffffffu) {
        if (_lid.x == 0u) {
            View counters = viewOf(_BUF((table + 160u) >> 5u));
            if (ulong(counterOffs) + 4ul <= ulong(counters.bytes)) {
                atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_uint *>(counters.p + (counterOffs >> 2u)),
                    64u, memory_order_relaxed);
            }
        }
        return;
    }

    const uint w0 = cldU(batchBuf, batchOffs);
    const uint w3 = cldU(batchBuf, batchOffs + 12u);

    const uint flags    = w0 >> 21u;
    const uint meshlet  = (w3 & 0xffffu) + _lid.x;
    const uint id       = (w3 & 0xffff0000u) | meshlet;
    const uint listBase = (listBaseWord << 4u) & 0x7fff0u;

    View mesh = viewOf(_BUF(w0 & 0x1fffffu));
    const uint meshHeader = ldU(mesh, 0u);
    if (!((meshHeader & 0x1ffffu) > meshlet)) return;

    if ((flags & 7u) == 0u) {
        appendMeshlet(_rh, table, counterOffs, listBase, id, _lane);
        return;
    }

    const uint xformOffs = ((w1 & 0x200000u) == 0u) ? ((w2 & 0xffffffu) << 4u) : ((w2 & 0xffffffu) << 6u);
    CView xformBuf = cviewOf(_CBUF(w1 & 0x1fffffu));
    Xform m = loadXformC(xformBuf, xformOffs);

    CView camCB = cviewOf(_CBUF((table + 192u) >> 5u));
    float4 camOrg = cld4(camCB, 13u * 16u);
    uint cellWord = as_type<uint>(camOrg.w);
    int cellX = sext16(cellWord), cellY = sext16(cellWord >> 16u);

    float qx = trunc(mulz(0.03125f, m.t.x));
    float qy = trunc(mulz(0.03125f, m.t.y));
    float tx = ((m.t.x - camOrg.x) - mulz(32.0f, qx)) + mulz(32.0f, qx - float(cellX));
    float ty = ((m.t.y - camOrg.y) - mulz(32.0f, qy)) + mulz(32.0f, qy - float(cellY));
    float tz = m.t.z - camOrg.z;

    const uint record = 12u + (meshlet << 4u);
    const uint p0 = ldU(mesh, record + 8u);
    const uint p1 = ldU(mesh, record + 12u);

    float extent = float(1u << (((p0 >> 28u) + 7u) & 31u));
    float3 q = float3(float(p0 & 0xfffu), float((p0 >> 12u) & 0xfffu), float(p1 & 0xfffu));
    float3 local = fma(float3(mulz(0.0004884005f, extent)), q, float3(-0.0f - extent));
    float3 rot = rotate(m, local);
    float3 center = float3(tx + rot.x, ty + rot.y, rot.z + tz);

    float maxScale = fmax(fmax(sqrt(lengthSq(m.ax)), sqrt(lengthSq(m.ay))), sqrt(lengthSq(m.az)));
    float radius = fma(maxScale, float(as_type<half>(ushort(ldU(mesh, record) >> 16u))), 0.0f);

    if ((flags & kCullCone) != 0u && (p1 >> 14u) != 0u) {
        const float k = 0.031746034f;
        float a = fma(k, float((p1 >> 14u) & 63u), -1.0f);
        float b = fma(k, float((p1 >> 20u) & 63u), -1.0f);
        float z = (1.0f - fabs(a)) - fabs(b);
        float fold = fmin(fmax(-0.0f - z, 0.0f), 1.0f);
        float3 axis = float3(((0.0f <= a) ? (-0.0f - fold) : fold) + a,
                             ((0.0f <= b) ? (-0.0f - fold) : fold) + b, z);
        float invA = rsqrt(fma(axis.z, axis.z, fma(axis.x, axis.x, axis.y * axis.y)));
        axis = float3(mulz(axis.x, invA), mulz(axis.y, invA), mulz(invA, axis.z));
        float cutoff = fma(k, float(p1 >> 26u), -1.0f);

        float3 n = rotate(m, axis);
        float invN = rsqrt(fma(n.z, n.z, fma(n.x, n.x, n.y * n.y)));
        n = float3(mulz(invN, n.x), mulz(invN, n.y), mulz(invN, n.z));

        bool facing;
        if (((flags | (param20 >> 23u)) & kConeParallel) == 0u) {
            float dist = sqrt(fma(center.z, center.z, fma(center.y, center.y, center.x * center.x)));
            facing = fma(center.z, n.z, fma(center.x, n.x, mulz(center.y, n.y))) < fma(cutoff, -0.0f - dist, radius);
        } else {
            float3 dir = cld3(camCB, 10u * 16u);
            facing = fma(dir.z, n.z, fma(dir.x, n.x, mulz(dir.y, n.y))) > cutoff;
        }
        if (!facing) return;
    }

    if ((flags & kCullFrustum) != 0u && !sphereInFrustum(camCB, center, radius)) return;

    if ((flags & kCullOcclusion) != 0u) {
        float2 pyramidSize = cld2(cviewOf(_CBUF((table + 32u) >> 5u)), 68u);
        if (!boxVisibleInDepthPyramid(camCB, pyramidSize, _TEX(_T2fs, (table + 96u) >> 5u), center, radius)) return;
    }

    appendMeshlet(_rh, table, counterOffs, listBase, id, _lane);
}
