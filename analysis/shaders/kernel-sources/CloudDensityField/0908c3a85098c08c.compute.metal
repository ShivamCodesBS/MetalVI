// CloudDensityField (0908c3a85098c08c), written by hand from the translated source.
// What it does and every place the arithmetic departs from the console's: CloudDensityField.md
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// ---- the host's interface (as the translated source declares it) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// A checked load, exactly as the game's _ldc: a word past the view's length reads through the null address.
struct View { device uint *p; uint n; };
static inline uint ld(View v, uint byte) { uint i = byte >> 2u; device uint *q = (i < v.n) ? v.p + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline float ldf(View v, uint byte) { return as_type<float>(ld(v, byte)); }

static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// max with the both-zeros case settled by bits (-0 only when both are -0), as the console's.
static inline float dmax(float a, float b)
{
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}

// The density of one cloud layer from its coverage sample (cover: the A map for layers 0..2, the B map
// for layer 3): the profile table (coverage across, height fraction down) turns a 0..1 coverage into
// density; each layer has its own channel.
static inline float layerFrom(uint layer, float4 cover, _T2fs profile, sampler tab, float h)
{
    if (layer == 0u) {
        const float c0 = sat(cover.x), c1 = sat(cover.y);
        if (!(0.0f < c0) && !(0.0f < c1)) return 0.0f;
        const float p0 = profile.sample(tab, float2(c0, h), level(0.0f)).x;
        const float p1 = profile.sample(tab, float2(c1, h), level(0.0f)).y;
        return dmax(p0, p1);
    }
    const float c = sat(layer == 1u ? cover.z : layer == 2u ? cover.w : cover.x);
    if (!(0.0f < c)) return 0.0f;
    const float4 p = profile.sample(tab, float2(c, h), level(0.0f));
    return layer == 1u ? p.z : p.w;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint tab0 = _ab.ud[4], tab1 = _ab.ud[5];
    const uint3 texel = _gid * 4u + _lid;

    constant _Buf *cbuf = _BUF((tab0 + 3232u) >> 5u);
    const View cb = View{reinterpret_cast<device uint *>(cbuf->p), uint(cbuf->meta) >> 2u};
    _T2fs coverA  = _TEX(_T2fs, (tab0 + 2176u) >> 5u);   // layers 0 (x, y), 1 (z), 2 (w)
    _T2fs coverB  = _TEX(_T2fs, (tab0 + 1888u) >> 5u);   // layer 3 (x)
    _T2fs profile = _TEX(_T2fs, (tab0 + 1984u) >> 5u);
    const sampler lin = _ab.ss[0].s, tab = _ab.ss[1].s;

    // row 142: the volume's size (y, z, w = width, height, depth); row 177: uv shear with height
    const float invW = 1.0f / float(ld(cb, 142u * 16u + 4u));
    const float invH = 1.0f / float(ld(cb, 142u * 16u + 8u));
    const float invD = 1.0f / float(ld(cb, 142u * 16u + 12u));
    const float h = (0.5f + float(texel.z)) * invD;
    const float2 uv = float2(fma(ldf(cb, 177u * 16u + 8u), h, (0.5f + float(texel.x)) * invW),
                             fma(ldf(cb, 177u * 16u + 12u), h, (0.5f + float(texel.y)) * invH));
    // blur radius of each layer, in texels (rows 188, 195, 202, 209: the layers' rows + 2, y)
    const float radius[4] = { ldf(cb, 188u * 16u + 4u), ldf(cb, 195u * 16u + 4u), ldf(cb, 202u * 16u + 4u), ldf(cb, 209u * 16u + 4u) };

    // Layer 2 lives in the lower half of the volume, layer 3 in the upper half; the other one is 0 there
    // (its centre value and all four taps are 0, so the blur leaves +0: nothing to do).
    const bool lower = 0.5f > h;
    const uint absent = lower ? 3u : 2u;

    const float4 centreA = coverA.sample(lin, uv, level(0.0f));
    float4 centreB = float4(0.0f);
    if (!lower) centreB = coverB.sample(lin, uv, level(0.0f));

    float4 density = float4(0.0f);
    for (uint layer = 0u; layer < 4u; ++layer) {
        if (layer == absent) continue;
        float d = layerFrom(layer, layer == 3u ? centreB : centreA, profile, tab, h);
        const float r = radius[layer];
        if (!(0.0f >= r)) {
            // centre + four diagonal taps, in the console's order, a fifth each
            const float2 corner[4] = { float2(1.0f, 1.0f), float2(-1.0f, 1.0f), float2(-1.0f, -1.0f), float2(1.0f, -1.0f) };
            for (uint t = 0u; t < 4u; ++t) {
                const float2 o = corner[t] * r;
                const float2 at = float2(fma(o.x, invW, uv.x), fma(o.y, invH, uv.y));
                const float4 cover = (layer == 3u) ? coverB.sample(lin, at, level(0.0f)) : coverA.sample(lin, at, level(0.0f));
                d = d + layerFrom(layer, cover, profile, tab, h);
            }
            d = (d == 0.0f) ? 0.0f : 0.2f * d;
        }
        density[layer] = d;
    }
    _TEX(_T3fw, tab1 >> 5u).write(density, texel);
}
