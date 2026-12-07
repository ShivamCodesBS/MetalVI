// WorldSpaceFogVolumeClusters (7ddd1b511732d145), written by hand from the translated source.
// What it does and every place the arithmetic departs from the console's: WorldSpaceFogVolumeClusters.md
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// ---- the host's interface (as the translated source declares it) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
};

// A checked load, exactly as the game's _ldc: a word past the view's length reads through the null address.
// Every load of this kernel goes through it (the offsets depend on the volume index).
struct View { device uint *p; uint n; };
static inline View viewOf(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ldw(View v, uint word) { device uint *q = (word < v.n) ? v.p + word : reinterpret_cast<device uint *>(0ul); return *q; }
static inline float ldf(View v, uint word) { return as_type<float>(ldw(v, word)); }
static inline float3 ld3(View v, uint word) { return float3(ldf(v, word), ldf(v, word + 1u), ldf(v, word + 2u)); }

static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's multiply: zero wins over infinity and NaN. Used only where that can happen (see the notes).
static inline float  zmul(float a, float b)  { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return float3(zmul(a.x, b), zmul(a.y, b), zmul(a.z, b)); }
// The console's dot product, in its order: z and x fused onto y's product.
static inline float dotc(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)); }
static inline float3 normalizec(float3 v) { return zmul(v, rsqrt(dotc(v, v))); }

// What a box volume's test needs, worked out once a group (it does not depend on the voxel).
struct Slab { float3 axis; float reach; };              // |dot(axis, voxel - centre)| <= reach
struct Volume { Slab slab[3]; float3 centre; uint isBox; };

// The box: eight corners (a frustum-like shape: two faces, each with its own extents) relative to the
// pivot, projected on three axes (the two given ones and their cross product); the voxel is in when
// its centre is within half the box's extent plus half a cell on all three.
static inline void boxSlabs(View vb, uint i, float cell, thread Volume &out)
{
    const uint w = i * 34u;                               // 136 bytes a volume
    const float3 pivot = ld3(vb, w);
    const float3 axisA = ld3(vb, w + 4u);
    const float3 axisB = ld3(vb, w + 8u);
    float m[16];
    for (uint k = 0u; k < 16u; ++k) m[k] = ldf(vb, w + 12u + k);
    const float3 U = float3(m[0], m[1], m[2]), V = float3(m[4], m[5], m[6]), W = float3(m[8], m[9], m[10]);
    const float3 T = float3(m[3], m[7], m[11]);
    const float ea = m[12], eb = m[13], ec = m[14], ed = m[15];
    const float bP = eb + 1.0f, bM = 1.0f - eb, cP = ec + 1.0f, cM = 1.0f - ec;
    const float aP = ea + 1.0f, aM = 1.0f - ea;
    const float aPp = ed + aP, aPm = aP - ed, aMp = ed + aM, aMm = aM - ed;

    float3 c[8];
    c[0] = (T + fma(W, cM, fma(aPm, U, -(V * bP)))) - pivot;
    c[1] = (T + fma(W, cP, fma(V, bP, U * aPp))) - pivot;
    c[2] = (T + fma(W, cP, fma(bP, V, -(U * aPp)))) - pivot;
    c[3] = (T + fma(W, cM, fma(-bP, V, -(U * aPm)))) - pivot;
    c[4] = (T + fma(-cM, W, fma(aMm, U, -(V * bM)))) - pivot;
    c[5] = (T + fma(-cP, W, fma(V, bM, U * aMp))) - pivot;
    c[6] = (T + fma(-cP, W, fma(bM, V, -(U * aMp)))) - pivot;
    c[7] = (T + fma(-cM, W, fma(-bM, V, -(U * aMm)))) - pivot;

    const float3 na = normalizec(axisA), nb = normalizec(axisB);
    const float3 cr = float3(fma(nb.z, na.y, -(na.z * nb.y)), fma(nb.x, na.z, -(na.x * nb.z)), fma(nb.y, na.x, -(na.y * nb.x)));
    // the console's order here: z, x, y (innermost)
    const float3 nc = zmul(cr, rsqrt(fma(cr.z, cr.z, fma(cr.x, cr.x, cr.y * cr.y))));
    const float3 axis[3] = { na, nb, nc };
    for (uint a = 0u; a < 3u; ++a) {
        float lo = dotc(axis[a], c[0]), hi = lo;
        for (uint k = 1u; k < 8u; ++k) { const float p = dotc(axis[a], c[k]); lo = fmin(lo, p); hi = fmax(hi, p); }
        out.slab[a].axis = axis[a];
        // the first axis adds before it subtracts, the other two subtract first (as the console)
        out.slab[a].reach = (a == 0u) ? ((cell + hi) - lo) * 0.5f : ((cell - lo) + hi) * 0.5f;
    }
}

// The other kind (rows 5..8 of the volume's constants: 16 floats f): the voxel's centre is first pulled
// up to half a cell towards the volume's centre, then taken through a projective (cone-like) mapping;
// three falloffs of the mapped distance must all be above 0.
static inline bool coneHit(View cb, uint row, float3 P, float3 centre, float halfCell)
{
    float f[16];
    for (uint k = 0u; k < 16u; ++k) f[k] = ldf(cb, (row + 5u) * 4u + k);
    const float3 e = centre - P;
    const float d2 = dotc(e, e);
    const float t = fmin(halfCell, sqrt(d2));
    const float3 q = fma(zmul(e, rsqrt(d2)), float3(t), P) - centre;
    const float u = fma(f[9], q.z, fma(f[5], q.y, f[1] * q.x));
    const float v = fma(f[10], q.z, fma(f[6], q.y, f[2] * q.x));
    const float s = fma(f[8], q.z, fma(f[4], q.y, f[0] * q.x));
    const float k = f[14];
    const float b = fma(-k, u, fma(f[13], v, 1.0f));
    const float ks = (k < 0.0f || k > 0.0f) ? k : as_type<float>(953267991u);
    const float x = zmul(sqrt(fma(4.0f * u, ks, b * b)) - b, 1.0f / (ks + ks));
    const float y = zmul(v, 1.0f / fma(x, k, 1.0f));
    const float z = zmul(s, 1.0f / fma(f[12], y, fma(x, f[15], 1.0f)));
    const float nd = -sqrt(fma(z, z, fma(y, y, x * x)));
    return 0.0f < (sat(fma(f[7], nd, f[7])) * sat(fma(f[3], nd, f[3]))) * sat(fma(f[11], nd, f[11]));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup Volume shared[64];

    const uint tab0 = _ab.ud[4], tab1 = _ab.ud[5];
    const uint3 voxel = _gid * 4u + _lid;
    const View cb = viewOf(_BUF((tab0 + 3200u) >> 5u));   // row 1442: grid size, world extent, volume count;
                                                          // then 9 rows a volume from row 1443
    const View vb = viewOf(_BUF(tab1 >> 5u));             // 136 bytes a volume: the boxes
    const uint count = uint(ldf(cb, 1442u * 4u + 2u));

    uint maskLo = 0u, maskHi = 0u;
    if (count != 0u) {
        // Only volumes 0..63 have a bit in the two masks; later ones cannot change anything.
        const uint n = min(count, 64u);
        const float invGrid = 1.0f / ldf(cb, 1442u * 4u);
        const float extent = ldf(cb, 1442u * 4u + 1u);
        const float cell = zmul(extent, invGrid);
        const float halfCell = cell * 0.5f;

        // Each thread of the group prepares one volume for all 64.
        const uint me = _lid.x + _lid.y * 4u + _lid.z * 16u;
        if (me < n) {
            const uint row = 1443u + me * 9u;
            Volume vol;
            vol.centre = ld3(cb, row * 4u);
            vol.isBox = (ldw(cb, (row + 1u) * 4u + 3u) >> 2u) & 1u;
            for (uint a = 0u; a < 3u; ++a) { vol.slab[a].axis = float3(0.0f); vol.slab[a].reach = 0.0f; }
            if (vol.isBox != 0u) boxSlabs(vb, me, cell, vol);
            shared[me] = vol;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float3 P = float3(zmul(extent, fma(0.5f + float(voxel.x), invGrid, -0.5f)),
                                zmul(extent, fma(0.5f + float(voxel.y), invGrid, -0.5f)),
                                zmul(extent, fma(0.5f + float(voxel.z), invGrid, -0.5f)));
        for (uint i = 0u; i < n; ++i) {
            const float3 centre = shared[i].centre;
            bool hit;
            if (shared[i].isBox != 0u) {
                const float3 d = P - centre;
                hit = fabs(dotc(shared[i].slab[0].axis, d)) <= shared[i].slab[0].reach
                   && fabs(dotc(shared[i].slab[1].axis, d)) <= shared[i].slab[1].reach
                   && fabs(dotc(shared[i].slab[2].axis, d)) <= shared[i].slab[2].reach;
            } else {
                hit = coneHit(cb, 1443u + i * 9u, P, centre, halfCell);
            }
            if (hit) {
                if (i < 32u) maskLo |= 1u << i; else maskHi |= 1u << (i - 32u);
            }
        }
    }
    _T3fw out = _TEX(_T3fw, (tab1 + 32u) >> 5u);
    out.write(float4(as_type<float>(maskLo)), uint3(voxel.xy, voxel.z << 1u));
    out.write(float4(as_type<float>(maskHi)), uint3(voxel.xy, (voxel.z << 1u) | 1u));
}
