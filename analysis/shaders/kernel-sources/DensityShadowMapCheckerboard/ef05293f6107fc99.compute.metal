// DensityShadowMapCheckerboard (ef05293f6107fc99), written by hand from the translated source.
// What it does and every place the arithmetic departs from the console's: DensityShadowMapCheckerboard.md
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// ---- the host's interface (as the translated source declares it) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d_array<float, access::sample> _T2afs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture3d<float, access::sample> _T3fs;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- small helpers ----
// A checked load, exactly as the game's _ldc: a word past the view's length reads through the null address.
// Every load of this kernel goes through it (all offsets are constants; no view's length is assumed).
struct View { device uint *p; uint n; };
static inline View viewOf(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ldw(View v, uint word) { device uint *q = (word < v.n) ? v.p + word : reinterpret_cast<device uint *>(0ul); return *q; }
static inline float ldf(View v, uint byte) { return as_type<float>(ldw(v, byte >> 2u)); }
static inline float4 row(View v, uint r) { return float4(ldf(v, r * 16u), ldf(v, r * 16u + 4u), ldf(v, r * 16u + 8u), ldf(v, r * 16u + 12u)); }
static inline float3 row3(View v, uint r) { return float3(ldf(v, r * 16u), ldf(v, r * 16u + 4u), ldf(v, r * 16u + 8u)); }

static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's multiply: zero wins over infinity and NaN. Used only where that can happen (see the notes).
static inline float  zmul(float a, float b)  { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return float3(zmul(a.x, b), zmul(a.y, b), zmul(a.z, b)); }
// min/max with the both-zeros case settled by bits, as the console's (kept where a zero's sign can reach the output).
static inline float dmin(float a, float b)
{
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}
// The console's dot product, in its order: z and x fused onto y's product.
static inline float dotc(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)); }

// One of the four cloud layers (constant rows 186+7i .. 192+7i).
struct Layer {
    float2 shape, dShape;   // noise weights at the layer's bottom, and top minus bottom
    float  amp, dAmp;       // erosion strength at the bottom, and top minus bottom
    float  densScale;       // density -> 0..1 erosion ramp
    float  hBias, hScale;   // height fraction -> 0..1 inside the layer
    float2 nLo, nHi;        // how the two noise fetches mix into the two noise terms
    float  bias, dBias;     // constant term, and its slope with density
};
struct Remap { float lo, d, bias, scale; };   // row 149: output remap of the eroded density

static inline Layer loadLayer(View cb, uint r)
{
    const float4 r0 = row(cb, r), r1 = row(cb, r + 1u), r2 = row(cb, r + 2u), r3 = row(cb, r + 3u), r4 = row(cb, r + 4u);
    Layer l;
    l.shape = r0.xy;  l.dShape = r1.xy - r0.xy;
    l.amp = r0.w;     l.dAmp = r1.w - r0.w;
    l.densScale = r2.x;  l.hBias = r2.z;  l.hScale = r2.w;
    l.nLo = r3.xy;    l.nHi = r4.xy;
    l.bias = r3.w;    l.dBias = r4.w - r3.w;
    return l;
}

// Eroded density of one layer at a point. n = the two noise fetches (a.xy, b.xy), signed.
// The erosion gain k (the layer's row + 6, x: the light march's) is loaded here, inside the caller's branch, on
// purpose: a load cannot be hoisted, so the compiler keeps the whole layer conditional. With k loaded up
// front it evaluated all four layers at every cloudy step (ratio 1.25 against 0.80).
static inline float layerDensity(const Layer l, const Remap rm, float dens, float h, float4 n, View cb, uint kByte)
{
    const float k = ldf(cb, kByte);
    const float t  = sat(fma(h, l.hScale, l.hBias));
    const float n2 = fma(l.nHi.y, n.w, l.nLo.y * n.z);
    const float n1 = fma(l.nHi.x, n.y, l.nLo.x * n.x);
    const float shaped = fma(n1, fma(l.dShape.x, t, l.shape.x), fma(n2, fma(l.dShape.y, t, l.shape.y), fma(l.dBias, dens, l.bias)));
    const float erode = fmax(0.0f, (fma(l.dAmp, t, l.amp) * sat(l.densScale * dens)) * shaped);
    const float edge = sat(fma(fabs(fma(-erode, k, dens)), rm.scale, rm.bias));
    return fma(rm.d, edge, rm.lo) * (k * erode);
}

// The two roots of |o + t d|^2 = r^2 (b = 2 dot(o, d), dd = dot(d, d)); both -1 when there is none.
static inline float2 sphereRoots(float dd, float b, float oo, float r)
{
    const float disc = fma(b, b, -((4.0f * dd) * fma(-r, r, oo)));
    if ((0.0f == dd) || (0.0f > disc)) return float2(-1.0f);
    const float s = sqrt(disc), inv = 1.0f / (dd + dd);
    return float2(zmul((-b) - s, inv), zmul(s - b, inv));
}

// The march through the clouds from the point where the light ray enters the cloud shell.
// False: the iteration cap was hit and the thread ends without writing anything (as the console's does).
static bool march(constant uchar *_rh, constant _Smp *ss, uint tab0, View cb, float3 start, float3 L, float tEnter,
                  float len, float stepBase, float2 centre, float R, float rBase, thread float3 &result)
{
    const uint stepsI = uint(int(zmul(len, 1.0f / stepBase)));
    const float steps = float(int((int(2u) > int(stepsI)) ? 2u : stepsI));
    const float stepLen = zmul(len, 1.0f / steps);
    const float3 stepVec = zmul(L, stepLen);
    const float extinction = (stepLen == 0.0f) ? 0.0f : (-1.442695f * stepLen);   // -step / ln 2

    const float invThick = ldf(cb, 62u * 16u + 8u);
    const float invExtent = ldf(cb, 63u * 16u);
    const float3 sigma = row3(cb, 59u);
    const bool grey = (sigma.x == sigma.y) && (sigma.y == sigma.z);   // one exp2 serves all three channels
    const float2 noiseScale = float2(ldf(cb, 150u * 16u), ldf(cb, 150u * 16u + 4u));
    const float3 noiseOffA = row3(cb, 123u), noiseOffB = row3(cb, 124u);
    const float4 rm4 = row(cb, 149u);
    const Remap remap = Remap{rm4.z, rm4.w - rm4.z, rm4.x, rm4.y};
    const Layer layer0 = loadLayer(cb, 186u), layer1 = loadLayer(cb, 193u), layer2 = loadLayer(cb, 200u), layer3 = loadLayer(cb, 207u);
    _T3fs densityTex = _TEX(_T3fs, (tab0 + 832u) >> 5u);
    _T3fs noiseTex = _TEX(_T3fs, (tab0 + 768u) >> 5u);

    float t = 0.0f, firstHit = -1.0f, counted = 0.0f, sum = 0.0f, trans = 1.0f, mean = 0.0f;
    for (uint turn = 0u; ; ) {
        const float3 p = fma(stepVec, float3(t), start);
        const float3 rel = float3(p.x - centre.x, p.y - centre.y, R + p.z);
        const float h = sat(((sqrt(dotc(rel, rel)) - R) - rBase) * invThick);

        // cloud amount: the largest of the four layers' eroded densities
        float amount = 0.0f;
        if ((0.0f < h) && (1.0f > h)) {
            const float4 d = densityTex.sample(ss[0].s, float3(fma(invExtent, p.x, 0.5f), fma(invExtent, p.y, 0.5f), h), level(0.0f));
            if (any(d > 0.0f)) {
                const float2 na = noiseTex.sample(ss[1].s, fma(float3(noiseScale.x), p, noiseOffA), level(2.0f)).xy;
                const float2 nb = noiseTex.sample(ss[1].s, fma(float3(noiseScale.y), p, noiseOffB), level(2.0f)).xy;
                const float4 n = fma(float4(na, nb), float4(2.0f), float4(-1.0f));
                const float4 dens = sat(32.0f * h) * d;
                if (0.0f < dens.x) amount = fmax(amount, layerDensity(layer0, remap, dens.x, h, n, cb, 192u * 16u));
                if (0.0f < dens.y) amount = fmax(amount, layerDensity(layer1, remap, dens.y, h, n, cb, 199u * 16u));
                if (0.0f < dens.z) amount = fmax(amount, layerDensity(layer2, remap, dens.z, h, n, cb, 206u * 16u));
                if (0.0f < dens.w) amount = fmax(amount, layerDensity(layer3, remap, dens.w, h, n, cb, 213u * 16u));
                amount = sat(amount);
            }
        }

        if (amount == 0.0f) {
            // empty: transmittance 1, nothing absorbed; only the count of steps since the first hit moves
            mean = 0.0f;
            if ((0.0f < firstHit) || (0.0f > firstHit)) counted = 1.0f + counted;
        } else {
            const float3 s = sigma * amount;
            float through = exp2(extinction * s.x);
            if (!grey) through = fmax(fmax(through, exp2(extinction * s.y)), exp2(extinction * s.z));
            trans = through * trans;
            mean = fma(0.33f, s.z, fma(0.33f, s.x, 0.33f * s.y));
            if ((0.0f > firstHit) && (0.99f > through)) firstHit = fma(t, stepLen, tEnter);
            if ((0.0f < firstHit) || (0.0f > firstHit)) { counted = 1.0f + counted; sum = mean + sum; }
        }
        const float next = 1.0f + t;
        if ((next >= steps) || (0.01f >= trans)) break;
        if (++turn >= 4096u) return false;
        t = next;
    }
    const float avg = (0.0f < counted) ? zmul(sum, 1.0f / counted) : sum;
    result = float3(zmul(avg, firstHit), avg, zmul(zmul(t, stepLen), mean));
    return true;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float3 shared[64];

    const uint tab0 = _ab.ud[4], tab1 = _ab.ud[5];
    // Checkerboard: a thread computes one pixel of each pair along x (which one alternates with the row)
    const uint py = (_gid.y << 3u) + _lid.y;
    const uint odd = py & 1u;
    const uint px = (((_gid.x << 3u) + _lid.x) << 1u) | odd;

    const View sm = viewOf(_BUF((tab1 + 32u) >> 5u));       // the shadow map's frame: rows 33, 34 axes, 35 light direction
    const View view = viewOf(_BUF((tab0 + 256u) >> 5u));
    const View cb = viewOf(_BUF((tab0 + 3232u) >> 5u));
    const float3 X = row3(sm, 33u), Y = row3(sm, 34u), L = row3(sm, 35u);
    const float2 centre = float2(ldf(view, 600u), ldf(view, 604u));   // planet centre xy
    const float4 map = row(cb, 68u);                                   // x: 1 / map size, w: longest march
    const float4 shell = row(cb, 62u);                                 // x: cloud base, z: 1 / thickness, w: outer radius
    const float3 origin = row3(cb, 78u);
    const float R = ldf(cb, 145u * 16u + 8u);

    // the pixel's point on the map's plane
    const float invLenX = rsqrt(dotc(X, X));
    const float ndcX = fma((float(int(px)) + 0.5f) * 2.0f, map.x, -1.0f);
    const float ndcY = fma((float(int(py)) + 0.5f) * 2.0f, map.x, -1.0f);
    const float invTexel = 1.0f / map.x;
    const float3 Yn = zmul(Y, invLenX), Xn = zmul(X, invLenX);
    const float3 pos = float3(fma(fma(Yn.x, ndcY, zmul(Xn.x, ndcX)) * 0.5f, invLenX, origin.x),
                              fma(fma(Yn.y, ndcY, zmul(Xn.y, ndcX)) * 0.5f, invLenX, origin.y),
                              fma(fma(Yn.z, ndcY, zmul(Xn.z, ndcX)) * 0.5f, invLenX, origin.z));

    // where the light ray through it meets the outer sphere
    const float LL = fma(L.z, L.z, fma(L.x, L.x, zmul(L.y, L.y)));
    const float3 rel = float3(pos.x - centre.x, pos.y - centre.y, R + pos.z);
    const float b = fma(rel.z, L.z, fma(L.x, rel.x, zmul(L.y, rel.y))) * 2.0f;
    const float2 outer = sphereRoots(LL, b, fma(rel.z, rel.z, fma(rel.x, rel.x, zmul(rel.y, rel.y))), shell.w);
    const float tEnter = dmin(outer.x, outer.y);

    float3 result = float3(0.0f);
    if ((-1.0f < tEnter) || (-1.0f > tEnter)) {
        const float lenX = 1.0f / invLenX;
        const float hitX = fma(L.x, tEnter, pos.x), hitY = fma(L.y, tEnter, pos.y), hitZ = fma(L.z, tEnter, pos.z);
        // a jitter from the 64x64 noise tile under the hit point
        const float texel = 1.0f / invTexel;
        const float gx = zmul(zmul(hitX, lenX), invTexel), gy = zmul(zmul(hitY, lenX), invTexel);
        const uint2 at = uint2(63u & uint(int((invTexel * (-trunc(gx * texel))) + gx)),
                               63u & uint(int((invTexel * (-trunc(gy * texel))) + gy)));
        const float stepBase = fma(fabs(L.z), -100.0f, 300.0f);
        const float fr = fract(_TEX(_T2afs, (tab0 + 2400u) >> 5u).read(at, uint(0u), 0u).x);
        const float jitter = (fr >= 1.0f) ? 0.99999994f : fr;
        const float3 start = float3(fma(-zmul(zmul(0.25f, L.x), stepBase), jitter, hitX),
                                    fma(-zmul(zmul(0.25f, L.y), stepBase), jitter, hitY),
                                    fma(-zmul(zmul(0.25f, L.z), stepBase), jitter, hitZ));
        // the inner sphere (cloud base) from there
        const float rInner = shell.x + R;
        const float3 rel2 = float3(start.x - centre.x, start.y - centre.y, R + start.z);
        const float b2 = fma(rel2.z, L.z, fma(L.x, rel2.x, zmul(L.y, rel2.y))) * 2.0f;
        const float2 inner = sphereRoots(LL, b2, fma(rel2.z, rel2.z, fma(rel2.x, rel2.x, zmul(rel2.y, rel2.y))), rInner);
        const float floorZ = ldf(viewOf(_BUF((tab0 + 288u) >> 5u)), 1744u);
        if (floorZ <= start.z) {
            const float nearInner = fmin(inner.x, inner.y);
            float end = (-1.0f == nearInner) ? fmax(outer.x, outer.y) : nearInner;
            if (!(L.z >= 0.0f)) end = fmin(end, zmul(start.z - floorZ, 1.0f / fmax(1e-6f, -L.z)));
            const float len = fmin(map.w, end);
            if (!march(_rh, _ab.ss, tab0, cb, start, L, tEnter, len, stepBase, centre, R, shell.x, result)) return;
        } else {
            result = float3(tEnter, 1.0f, 10000.0f);
        }
    }

    _T2fw out = _TEX(_T2fw, tab1 >> 5u);
    const uint me = _lid.y + (_lid.x << 3u);
    shared[me] = result;
    out.write(float4(result, 0.0f), uint2(px, py));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // the pair's other pixel: the mean of this one, its neighbour across it and the ones above and below
    const uint nx = (odd == 1u) ? uint(max(int(_lid.x) - 1, 0)) : uint(min(int(_lid.x) + 1, 7));
    const float3 side = shared[_lid.y + (nx << 3u)];
    const float3 up = shared[uint(max(int(_lid.y) - 1, 0)) + (_lid.x << 3u)];
    const float3 down = shared[uint(min(int(_lid.y) + 1, 7)) + (_lid.x << 3u)];
    const float3 s = ((side + result) + up) + down;
    const float3 filled = float3(zmul(0.25f, s.x), zmul(0.25f, s.y), zmul(0.25f, s.z));
    out.write(float4(filled, 0.0f), uint2((px + (2u ^ (odd << 1u))) - 1u, py));
}
