#pragma clang fp contract(off)
// CS_BatchCullPreSkinnedMeshlets_ParaboloidShadows (87bf9e3f2bf2f052), hand-written.
// One thread group (128 threads) culls one meshlet of a batch: every thread transforms one of the
// meshlet's vertices, the group ORs/min-maxes the results, and thread 0 appends the survivor.
// Per vertex, before the frustum test: an optional light-range sphere and an optional set of
// world-space planes (the paraboloid shadow volume). Notes: BatchCullPreSkinnedMeshlets_ParaboloidShadows.md.
// Compile with -fno-fast-math (the translated function is built in the safe math mode).
#include <metal_stdlib>
using namespace metal;

// ---- interface, as the translator declares it (the host binds by this) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[12];
    device uchar *sv255;
    constant _Smp *ss;
};

// ---- helpers ----
// A buffer view with its length in words. The game builds the translated function with checked
// accesses (_ldc: a load whose word index is not below the view's length reads zero), and the host
// gives a hand-written kernel no checks, so every load goes through here. As in the translated
// source the check does not branch: past the end the load goes through the null address, which
// reads zero on Apple GPUs.
struct View { device uint *p; uint n; uint bytes; };
static inline View viewOf(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u, uint(b->meta)}; }
static inline uint ld(View v, uint o)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float4 ld4f(View p, uint o)
{
    return as_type<float4>(uint4(ld(p, o), ld(p, o + 4u), ld(p, o + 8u), ld(p, o + 12u)));
}

// The console's multiply: a zero operand wins over an infinity or NaN in the other.
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
static inline float2 zmul(float a, float2 b) { return select(a * b, float2(0.0f), bool2(a == 0.0f) | (b == 0.0f)); }

// Order-preserving float <-> uint key, so min/max over the group are single atomics.
// The identities (0 for max, ~0 for min) decode to NaN, which is what a min/max over
// nothing but NaNs gives the console program.
static inline uint order_key(float v) { uint b = as_type<uint>(v); return (b >> 31u) != 0u ? ~b : (b | 0x80000000u); }
static inline float key_value(uint k) { return as_type<float>((k >> 31u) != 0u ? (k & 0x7fffffffu) : ~k); }

enum { ANY_IN_FRUSTUM = 1u, ANY_FRONT_FACING = 2u, OCCLUDED = 4u };
enum { MIN_X, MIN_Y, MAX_X, MAX_Y, MAX_Z, BOUND_COUNT };

// Vertex position stream: raw float3, 10:10:10, or 24:24:16, the packed ones spanning [-3, 3].
// An all-ones vertex is "missing" and sits at the origin.
static float3 load_position(View vb, uint ofs, uint stream)
{
    if ((stream & 0x20000000u) != 0u) {
        uint3 w = uint3(ld(vb, ofs), ld(vb, ofs + 4u), ld(vb, ofs + 8u));
        return (w.x & w.y & w.z) == 0xffffffffu ? float3(0.0f) : as_type<float3>(w);
    }
    if ((stream & 0x10000000u) != 0u) {
        uint w = ld(vb, ofs);
        if (w == 0xffffffffu) return float3(0.0f);
        return fma(float3(0.0058651026f), float3(uint3(w, w >> 10u, w >> 20u) & 1023u), float3(-3.0f));
    }
    uint w0 = ld(vb, ofs), w1 = ld(vb, ofs + 4u);
    if ((w0 & w1) == 0xffffffffu) return float3(0.0f);
    uint3 q = uint3(w0 >> 8u, (w0 & 255u) | ((w1 & 0xffffu) << 8u), w1 >> 16u);
    return fma(float3(3.576279e-7f, 3.576279e-7f, 9.155413e-5f), float3(q), float3(-3.0f));
}

// Hierarchical-depth test of a screen rectangle (NDC bounds) whose nearest depth is maxZ.
// Picks the mip where the rectangle covers at most 4x4 texels and takes the farthest depth there.
static bool hzb_occluded(_T2fs hzb, float2 hzbSize, float2 ndcMin, float2 ndcMax, float maxZ)
{
    float2 pow2Size = exp2(floor(log2(hzbSize * 0.5f)));
    float2 uvMin = float2(fma(ndcMin.x, 0.5f, 0.5f), fma(ndcMax.y, -0.5f, 0.5f));
    float2 uvMax = float2(fma(ndcMax.x, 0.5f, 0.5f), fma(ndcMin.y, -0.5f, 0.5f));
    float2 lo = floor(pow2Size * uvMin);
    float2 hi = ceil(pow2Size * uvMax);
    float2 extent = hi - lo;

    float coarseMip = fmax(0.0f, ceil(log2(fmax(extent.x, extent.y))) - 1.0f);
    float mip = fmax(0.0f, coarseMip - 1.0f);          // one finer, kept if the rect still fits 4x4
    float scale = exp2(-mip);
    // zero-wins kept: a vertex on the w = 0 plane makes the bounds infinite and the scale zero.
    uint2 origin = uint2(int2(floor(zmul(scale, lo))));
    uint2 size = uint2(int2(ceil(zmul(scale, hi)))) - origin;
    if (!(int(size.x) < 5 && int(size.y) < 5)) {
        mip = coarseMip;
        scale = exp2(-mip);
        origin = uint2(int2(floor(zmul(scale, lo))));
        size = uint2(int2(ceil(zmul(scale, hi)))) - origin;
    }
    int2 texels = min(int2(size), int2(4));

    float farthest = 1.0f;
    if (texels.x > 0 && texels.y > 0) {
        float2 uv = (float2(int2(origin)) + 0.5f) * (1.0f / floor(scale * pow2Size));
        uint lod = uint(rint(fmax(mip, 0.0f)));
        float2 texSize = is_null_texture(hzb) ? float2(0.0f) : float2(float(hzb.get_width(lod)), float(hzb.get_height(lod)));
        float2 first = floor(uv * texSize - 0.5f);
        float2 last = texSize - 1.0f;
        for (int y = 0; y < texels.y; ++y) {
            for (int x = 0; x < texels.x; ++x) {
                float2 t = fmin(fmax(first + float2(float(x), float(y)), 0.0f), last);
                farthest = fmin(farthest, hzb.read(uint2(int2(t)), lod).x);
            }
        }
    }
    return !(maxZ >= farthest);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint groupFlags;
    threadgroup atomic_uint groupBounds[BOUND_COUNT];
    threadgroup float3 groupClip[128];                  // clip x, y, w of each meshlet vertex

    const uint lid = _lid.x;
    const uint table = _ab.ud[4];                       // descriptor table base, in bits of heap slot
    View view = viewOf(_BUF((table + 32u) >> 5u));  // batch constants
    View geom = viewOf(_BUF(_ab.ud[6] & 0x07ffffffu));

    // batch entry -> draw record and meshlet
    uint entry = ld(geom, ld(view, 8u) + (_gid.x << 2u));
    uint meshletIdx = entry >> 16u;
    uint record = ld(view, 0u) + (entry & 0xffffu) * 24u;
    uint recMesh = ld(geom, record);
    uint cullFlags = recMesh >> 24u;
    bool testBackface = (cullFlags & 1u) != 0u;
    bool testFrustum = (cullFlags & 2u) != 0u;
    bool testOcclusion = (cullFlags & 4u) != 0u;

    View mesh = viewOf(_BUF(recMesh & 0x00ffffffu));
    uint meshletOfs = (meshletIdx << 4u) | 12u;
    uint ml0 = ld(mesh, meshletOfs), ml1 = ld(mesh, meshletOfs + 4u);
    uint lastVertex = ml0 & 127u;
    uint triCount = ((ml0 >> 7u) & 127u) + 1u;
    uint triBase = ((ld(mesh, 0u) << 4u) & 0x001ffff0u) | 12u;   // triangles follow the meshlet table

    // The console program runs every lane on vertex min(lane, lastVertex); the lanes past the
    // last vertex only repeat it, so here they do nothing and readers clamp their index instead.
    bool hasVertex = lid <= lastVertex;
    float3 ndc = float3(0.0f);
    bool inside = true;                                 // this vertex passes the sphere and the planes
    if (hasVertex) {
        uint firstVertex = ((ml0 << 2u) & 0x10000u) | (ml1 & 0xffffu);
        uint idxOfs = triBase + (ld(mesh, 4u) << 2u) + (firstVertex << 1u) + (lid << 1u);
        uint idxWord = ld(mesh, idxOfs & 0x7ffffffcu);
        uint vertexIdx = (idxOfs & 2u) != 0u ? idxWord >> 16u : idxWord & 0xffffu;

        uint stream = ld(geom, record + 12u);
        uint stride = (stream & 0x20000000u) != 0u ? 12u : ((stream & 0x10000000u) != 0u ? 4u : 8u);
        uint vbHeap = (stream & 0x03000000u) == 0u ? _ab.ud[7] : _ab.ud[8];
        View vb = viewOf(_BUF(vbHeap & 0x07ffffffu));
        float3 p = load_position(vb, vertexIdx * stride + ((stream & 0x00ffffffu) << 4u) + 32u, stream);

        // object -> world: 3x4, stored as column0.xyz, t.x, column1.xyz, t.y, column2.xyz, t.z
        uint xf = ld(view, 4u) + (ld(geom, record + 4u) & 0x00ffffffu) * 48u;
        float4 m0 = ld4f(geom, xf), m1 = ld4f(geom, xf + 16u), m2 = ld4f(geom, xf + 32u);
        float3 world = float3(m0.w, m1.w, m2.w)
                     + fma(float3(m2.x, m2.y, m2.z), p.z, fma(float3(m1.x, m1.y, m1.z), p.y, float3(m0.x, m0.y, m0.z) * p.x));

        // world -> view -> clip (column-major 4x4s)
        float4 v = ld4f(view, 60u)
                 + fma(ld4f(view, 44u), world.z, fma(ld4f(view, 28u), world.y, ld4f(view, 12u) * world.x));
        float4 clip = fma(ld4f(view, 124u), v.w, fma(ld4f(view, 108u), v.z, fma(ld4f(view, 92u), v.y, ld4f(view, 76u) * v.x)));

        // zero-wins kept: w == 0 gives an infinite reciprocal, and 0 * inf must stay 0.
        ndc = zmul(clip.xyz, 1.0f / clip.w);
        groupClip[lid] = clip.xyw;

        // light range: world position strictly inside the sphere (radius <= 0 or NaN-free <= test: no sphere)
        if ((_ab.ud[5] & 0x10000000u) != 0u) {
            float4 sphere = ld4f(view, 244u);
            if (!(sphere.w <= 0.0f)) {
                float3 d = world - sphere.xyz;
                inside = sqrt(fma(d.z, d.z, fma(d.x, d.x, d.y * d.y))) < fabs(sphere.w);
            }
        }
        // shadow-volume planes: on the positive side of every one (at least one plane is tested
        // when the count is non-zero; the translator's 4096-iteration cap is kept)
        if ((_ab.ud[5] & 0x08000000u) != 0u) {
            uint planeCount = ld(view, 452u);
            if (planeCount != 0u) {
                // The planes wholly inside the view (all of them, in practice) are loaded without a
                // check a plane; any beyond go word by word through the checked load.
                uint count = min(planeCount, 4096u);
                uint whole = view.n >= 65u ? min(count, (view.n - 65u) >> 2u) : 0u;
                for (uint i = 0u; i < whole; ++i) {
                    float4 pl = float4(*reinterpret_cast<device packed_float4 *>(view.p + 65u + (i << 2u)));
                    inside = inside && (0.0f <= fma(pl.x, world.x, fma(pl.y, world.y, fma(pl.z, world.z, pl.w))));
                }
                for (uint i = whole; i < count; ++i) {
                    float4 pl = ld4f(view, 260u + (i << 4u));
                    inside = inside && (0.0f <= fma(pl.x, world.x, fma(pl.y, world.y, fma(pl.z, world.z, pl.w))));
                }
            }
        }
    }

    if (lid == 0u) {
        atomic_store_explicit(&groupFlags, 0u, memory_order_relaxed);
        if (testOcclusion) {
            atomic_store_explicit(&groupBounds[MIN_X], 0xffffffffu, memory_order_relaxed);
            atomic_store_explicit(&groupBounds[MIN_Y], 0xffffffffu, memory_order_relaxed);
            atomic_store_explicit(&groupBounds[MAX_X], 0u, memory_order_relaxed);
            atomic_store_explicit(&groupBounds[MAX_Y], 0u, memory_order_relaxed);
            atomic_store_explicit(&groupBounds[MAX_Z], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (hasVertex) {
        if (inside && (!testFrustum || (fabs(ndc.x) < 1.0f && fabs(ndc.y) < 1.0f && 0.0f < ndc.z)))
            atomic_fetch_or_explicit(&groupFlags, uint(ANY_IN_FRUSTUM), memory_order_relaxed);
        if (testOcclusion) {
            if (!isnan(ndc.x)) {
                atomic_fetch_min_explicit(&groupBounds[MIN_X], order_key(ndc.x), memory_order_relaxed);
                atomic_fetch_max_explicit(&groupBounds[MAX_X], order_key(ndc.x), memory_order_relaxed);
            }
            if (!isnan(ndc.y)) {
                atomic_fetch_min_explicit(&groupBounds[MIN_Y], order_key(ndc.y), memory_order_relaxed);
                atomic_fetch_max_explicit(&groupBounds[MAX_Y], order_key(ndc.y), memory_order_relaxed);
            }
            if (!isnan(ndc.z))
                atomic_fetch_max_explicit(&groupBounds[MAX_Z], order_key(ndc.z), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // No vertex inside the sphere, planes and frustum: the whole group is done.
    if ((atomic_load_explicit(&groupFlags, memory_order_relaxed) & ANY_IN_FRUSTUM) == 0u)
        return;

    if (testOcclusion || testBackface) {
        if (testOcclusion && lid == 0u) {
            float2 ndcMin = float2(key_value(atomic_load_explicit(&groupBounds[MIN_X], memory_order_relaxed)),
                                   key_value(atomic_load_explicit(&groupBounds[MIN_Y], memory_order_relaxed)));
            float2 ndcMax = float2(key_value(atomic_load_explicit(&groupBounds[MAX_X], memory_order_relaxed)),
                                   key_value(atomic_load_explicit(&groupBounds[MAX_Y], memory_order_relaxed)));
            float maxZ = key_value(atomic_load_explicit(&groupBounds[MAX_Z], memory_order_relaxed));
            View frame = viewOf(_BUF(table >> 5u));
            float2 hzbSize = as_type<float2>(uint2(ld(frame, 68u), ld(frame, 72u)));
            if (hzb_occluded(_TEX(_T2fs, (table + 64u) >> 5u), hzbSize, ndcMin, ndcMax, maxZ))
                atomic_fetch_or_explicit(&groupFlags, uint(OCCLUDED), memory_order_relaxed);
        }
        if (testBackface && lid < triCount) {
            // one triangle a thread; the meshlet survives if any faces the camera (homogeneous determinant)
            uint firstTri = ((ml0 << 1u) & 0x10000u) | (ml1 >> 16u);
            uint tri = ld(mesh, ((firstTri + lid) << 2u) + triBase);
            uint3 i = min(uint3(tri, tri >> 7u, tri >> 14u) & 127u, uint3(lastVertex));
            float3 c = groupClip[i.x], a = groupClip[i.y], b = groupClip[i.z];   // .z holds clip w
            float t = fma(b.z, a.x, -(b.x * a.z));
            float det = fma(fma(b.z, a.y, -(b.y * a.z)), c.x, fma(fma(b.y, a.x, -(b.x * a.y)), c.z, -(t * c.y)));
            if (0.0f < det)
                atomic_fetch_or_explicit(&groupFlags, uint(ANY_FRONT_FACING), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid != 0u)
        return;
    uint flags = atomic_load_explicit(&groupFlags, memory_order_relaxed);
    if ((flags & OCCLUDED) != 0u || (testBackface && (flags & ANY_FRONT_FACING) == 0u))
        return;

    // Survivor: bump the draw's counter, store the meshlet index in the draw's output range.
    uint recOut = ld(geom, record + 16u);
    View counters = viewOf(_BUF((table + 128u) >> 5u));
    uint counterOfs = ((recOut >> 20u) & 1023u) * (_ab.ud[5] & 0x03ffffffu);
    // the translated source's guard: a counter not wholly inside the view is not bumped and reads 0
    uint slot = ulong(counterOfs) + 4ul <= ulong(counters.bytes)
        ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counters.p + (counterOfs >> 2u)), 1u, memory_order_relaxed) : 0u;
    _TEX(_Tbfw, (table + 96u) >> 5u).write(float4(as_type<float>(meshletIdx)), (recOut & 0x000fffffu) + slot);
}
