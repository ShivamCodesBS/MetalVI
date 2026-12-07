#pragma clang fp contract(off)
// CS_BatchCullPreSkinnedMeshlets_Prev (0452fc2d2e2fc4c3), hand-written.
// One thread group (128 threads) culls one meshlet of a batch: every thread transforms one vertex,
// frustum-tests in current clip space, transforms world -> previous-frame clip space for HZB
// occlusion bounds, tests triangle backfaces in current clip space, and thread 0 appends survivors.
#include <metal_stdlib>
using namespace metal;

// ---- interface, as the translator declares it ----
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
struct View { device uint *p; uint n; uint bytes; };
static inline View viewOf(constant _Buf *b) {
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u, uint(b->meta)};
}
static inline uint ld(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float4 ld4f(View v, uint o) {
    return as_type<float4>(uint4(ld(v, o), ld(v, o + 4u), ld(v, o + 8u), ld(v, o + 12u)));
}

// Console zero-wins multiply: a zero operand wins over infinity or NaN.
static inline float  zmul(float a, float b)   { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float2 zmul(float a, float2 b)  { return select(a * b, float2(0.0f), bool2(a == 0.0f) | (b == 0.0f)); }
static inline float3 zmul(float3 a, float b)  { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
static inline float4 zmul(float4 a, float b)  { return select(a * b, float4(0.0f), (a == 0.0f) | bool4(b == 0.0f)); }

// Order-preserving float <-> uint key for exact NaN-skipping simd_min/simd_max.
static inline uint order_key(float v) { uint b = as_type<uint>(v); return (b >> 31u) != 0u ? ~b : (b | 0x80000000u); }
static inline float key_value(uint k) { return as_type<float>((k >> 31u) != 0u ? (k & 0x7fffffffu) : ~k); }

enum { MIN_X, MIN_Y, MAX_X, MAX_Y, MAX_Z, BOUND_COUNT };

// Vertex position stream: raw float3, 10:10:10, or 24:24:16, packed formats spanning [-3, 3].
static float3 load_position(View vb, uint ofs, uint stream) {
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

// Hierarchical-depth test of a previous-frame NDC rectangle whose nearest depth is maxZ.
static bool hzb_occluded(_T2fs hzb, float2 hzbSize, float2 ndcMin, float2 ndcMax, float maxZ) {
    float2 pow2Size = exp2(floor(log2(zmul(0.5f, hzbSize))));
    float2 uvMin = float2(fma(ndcMin.x, 0.5f, 0.5f), fma(ndcMax.y, -0.5f, 0.5f));
    float2 uvMax = float2(fma(ndcMax.x, 0.5f, 0.5f), fma(ndcMin.y, -0.5f, 0.5f));
    float2 lo = floor(float2(zmul(pow2Size.x, uvMin.x), zmul(pow2Size.y, uvMin.y)));
    float2 hi = ceil(float2(zmul(pow2Size.x, uvMax.x), zmul(pow2Size.y, uvMax.y)));
    float2 extent = hi - lo;

    float coarseMip = fmax(0.0f, ceil(log2(fmax(extent.x, extent.y))) - 1.0f);
    float mip = fmax(0.0f, coarseMip - 1.0f);
    float scale = exp2(-mip);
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
        float2 mipSize = floor(zmul(scale, pow2Size));
        float2 uv = float2(zmul(float(int(origin.x)) + 0.5f, 1.0f / mipSize.x),
                           zmul(float(int(origin.y)) + 0.5f, 1.0f / mipSize.y));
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
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup packed_float3 groupClip[128];
    threadgroup uint sgInFrustum[4];
    threadgroup uint sgBounds[4][BOUND_COUNT];
    threadgroup uint sgFront[4];

    const uint lid = _lid.x;
    const uint table = _ab.ud[4];
    View view = viewOf(_BUF((table + 32u) >> 5u));
    View geom = viewOf(_BUF(_ab.ud[6] & 0x07ffffffu));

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
    uint triBase = ((ld(mesh, 0u) << 4u) & 0x001ffff0u) | 12u;

    bool hasVertex = lid <= lastVertex;
    bool inFrustum = false;
    float3 world = float3(0.0f);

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

        // object -> world (3x4)
        uint xf = ld(view, 4u) + (ld(geom, record + 4u) & 0x00ffffffu) * 48u;
        float4 m0 = ld4f(geom, xf), m1 = ld4f(geom, xf + 16u), m2 = ld4f(geom, xf + 32u);
        world = float3(m0.w, m1.w, m2.w)
              + fma(float3(m2.x, m2.y, m2.z), p.z,
                fma(float3(m1.x, m1.y, m1.z), p.y,
                    zmul(float3(m0.x, m0.y, m0.z), p.x)));

        // world -> view -> clip (current frame, column-major 4x4s)
        float4 v = ld4f(view, 60u)
                 + fma(ld4f(view, 44u), world.z,
                   fma(ld4f(view, 28u), world.y,
                       zmul(ld4f(view, 12u), world.x)));
        float4 clip = fma(ld4f(view, 124u), v.w,
                      fma(ld4f(view, 108u), v.z,
                      fma(ld4f(view, 92u), v.y,
                          zmul(ld4f(view, 76u), v.x))));

        groupClip[lid] = clip.xyw;

        if (!testFrustum) {
            inFrustum = true;
        } else {
            float invW = 1.0f / clip.w;
            float absInvW = fabs(invW);
            float ax = zmul(fabs(clip.x), absInvW);
            float ay = zmul(fabs(clip.y), absInvW);
            float nz = zmul(clip.z, invW);
            inFrustum = (ax < 1.0f && ay < 1.0f && 0.0f < nz);
        }
    }

    bool sgAnyIn = simd_any(inFrustum);
    if (_lane == 0u)
        sgInFrustum[_sg] = sgAnyIn ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sgInFrustum[0] | sgInFrustum[1] | sgInFrustum[2] | sgInFrustum[3]) == 0u)
        return;

    if (testBackface || testOcclusion) {
        if (testBackface) {
            bool front = false;
            if (lid < triCount) {
                uint firstTri = ((ml0 << 1u) & 0x10000u) | (ml1 >> 16u);
                uint tri = ld(mesh, ((firstTri + lid) << 2u) + triBase);
                uint3 idx = min(uint3(tri, tri >> 7u, tri >> 14u) & 127u, uint3(lastVertex));
                float3 c = float3(groupClip[idx.x]), a = float3(groupClip[idx.y]), b = float3(groupClip[idx.z]);
                float t0 = fma(b.z, a.x, -0.0f - zmul(b.x, a.z));
                float t1 = fma(b.y, a.x, -0.0f - zmul(b.x, a.y));
                float t2 = fma(b.z, a.y, -0.0f - zmul(b.y, a.z));
                float det = fma(t2, c.x, fma(t1, c.z, -0.0f - zmul(t0, c.y)));
                front = (0.0f < det);
            }
            bool sgAnyFront = simd_any(front);
            if (_lane == 0u)
                sgFront[_sg] = sgAnyFront ? 1u : 0u;
        }
        if (testOcclusion) {
            uint kxMin = 0xffffffffu, kyMin = 0xffffffffu;
            uint kxMax = 0u, kyMax = 0u, kzMax = 0u;
            if (hasVertex) {
                // world -> previous-frame clip (column-major 4x4 at view + 140..200)
                float4 prevClip = ld4f(view, 188u)
                                + fma(ld4f(view, 172u), world.z,
                                  fma(ld4f(view, 156u), world.y,
                                      zmul(ld4f(view, 140u), world.x)));
                float3 prevNdc = zmul(prevClip.xyz, 1.0f / prevClip.w);
                if (!isnan(prevNdc.x)) {
                    uint k = order_key(prevNdc.x);
                    kxMin = k;
                    kxMax = k;
                }
                if (!isnan(prevNdc.y)) {
                    uint k = order_key(prevNdc.y);
                    kyMin = k;
                    kyMax = k;
                }
                if (!isnan(prevNdc.z)) {
                    kzMax = order_key(prevNdc.z);
                }
            }
            uint bxMin = simd_min(kxMin);
            uint byMin = simd_min(kyMin);
            uint bxMax = simd_max(kxMax);
            uint byMax = simd_max(kyMax);
            uint bzMax = simd_max(kzMax);
            if (_lane == 0u) {
                sgBounds[_sg][MIN_X] = bxMin;
                sgBounds[_sg][MIN_Y] = byMin;
                sgBounds[_sg][MAX_X] = bxMax;
                sgBounds[_sg][MAX_Y] = byMax;
                sgBounds[_sg][MAX_Z] = bzMax;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid != 0u)
        return;
    if (testBackface && (sgFront[0] | sgFront[1] | sgFront[2] | sgFront[3]) == 0u)
        return;

    if (testOcclusion) {
        uint bxMin = min(min(sgBounds[0][MIN_X], sgBounds[1][MIN_X]), min(sgBounds[2][MIN_X], sgBounds[3][MIN_X]));
        uint byMin = min(min(sgBounds[0][MIN_Y], sgBounds[1][MIN_Y]), min(sgBounds[2][MIN_Y], sgBounds[3][MIN_Y]));
        uint bxMax = max(max(sgBounds[0][MAX_X], sgBounds[1][MAX_X]), max(sgBounds[2][MAX_X], sgBounds[3][MAX_X]));
        uint byMax = max(max(sgBounds[0][MAX_Y], sgBounds[1][MAX_Y]), max(sgBounds[2][MAX_Y], sgBounds[3][MAX_Y]));
        uint bzMax = max(max(sgBounds[0][MAX_Z], sgBounds[1][MAX_Z]), max(sgBounds[2][MAX_Z], sgBounds[3][MAX_Z]));
        float2 ndcMin = float2(key_value(bxMin), key_value(byMin));
        float2 ndcMax = float2(key_value(bxMax), key_value(byMax));
        float maxZ = key_value(bzMax);
        View frame = viewOf(_BUF(table >> 5u));
        float2 hzbSize = as_type<float2>(uint2(ld(frame, 68u), ld(frame, 72u)));
        if (hzb_occluded(_TEX(_T2fs, (table + 64u) >> 5u), hzbSize, ndcMin, ndcMax, maxZ))
            return;
    }

    // Survivor: bump draw counter and append meshlet index.
    uint recOut = ld(geom, record + 16u);
    View counters = viewOf(_BUF((table + 128u) >> 5u));
    uint counterOfs = ((recOut >> 20u) & 1023u) * (_ab.ud[5] & 0x03ffffffu);
    uint slot = ulong(counterOfs) + 4ul <= ulong(counters.bytes)
        ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counters.p + (counterOfs >> 2u)), 1u, memory_order_relaxed) : 0u;
    _TEX(_Tbfw, (table + 96u) >> 5u).write(float4(as_type<float>(meshletIdx)), (recOut & 0x000fffffu) + slot);
}
