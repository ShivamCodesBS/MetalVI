// CloudMultiScatteringCache_TimeSliced (a64f464c720ebaed), written by hand from the translated source.
// What it does and every place the arithmetic departs from the console's: CloudMultiScatteringCache_TimeSliced.md
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// ---- the host's interface (as the translated source declares it) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture1d<float, access::sample> _T1fs;
typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::sample> _T3fs;
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- small helpers ----
// A buffer view with its length in 32-bit words. The game builds the translated function with checked
// loads (_ldc): a load past the view's length reads zero. Chk::ld bounds a load the same way, word by word
// (no branch: past the end it reads through the null address, as the translated function does). Raw::ld is
// the bare load: main0 uses it only after it has verified that every view is long enough for every offset
// the kernel reads (all offsets here are constants; MIN_* below).
struct View { device uint *p; uint n; };
static inline View viewOf(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
struct Chk {
    static inline uint ld(View v, uint byte) { uint i = byte >> 2u; device uint *q = (i < v.n) ? v.p + i : reinterpret_cast<device uint *>(0ul); return *q; }
    static inline float4 row(View v, uint r) { return as_type<float4>(uint4(ld(v, r * 16u), ld(v, r * 16u + 4u), ld(v, r * 16u + 8u), ld(v, r * 16u + 12u))); }
};
struct Raw {
    static inline uint ld(View v, uint byte) { return v.p[byte >> 2u]; }
    static inline float4 row(View v, uint r) { return float4(*reinterpret_cast<device packed_float4 *>(v.p + r * 4u)); }
};
template <typename L> static inline uint   ldu(View v, uint byte) { return L::ld(v, byte); }
template <typename L> static inline float  ldf(View v, uint byte) { return as_type<float>(L::ld(v, byte)); }
template <typename L> static inline float4 row(View v, uint r) { return L::row(v, r); }
static inline float  sat(float x)  { return fmin(fmax(x, 0.0f), 1.0f); }
static inline float3 sat(float3 x) { return fmin(fmax(x, float3(0.0f)), float3(1.0f)); }
// The console's multiply: zero wins over infinity and NaN. Used only where that can happen (see the notes).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// 1/x, with -infinity turned into +infinity (the console tests the class of the reciprocal).
static inline float rcpInfAbs(float x) { float r = 1.0f / x; return isinf(r) ? fabs(r) : r; }

// One of the four cloud layers (constant rows 186+7i .. 192+7i).
struct Layer {
    float2 shape, dShape;   // noise weights at the layer's bottom, and top minus bottom
    float  amp, dAmp;       // erosion strength at the bottom, and top minus bottom
    float  densScale;       // density -> 0..1 erosion ramp
    float  hBias, hScale;   // height fraction -> 0..1 inside the layer
    float2 nLo, nHi;        // how the two noise fetches mix into the two noise terms
    float  bias, dBias;     // constant term, and its slope with density
    float2 k;               // erosion gain: x for the light march, y for the view march
};

struct Remap { float lo, d, bias, scale; };   // row 149: output remap of the eroded density

template <typename L> static inline Layer loadLayer(View cb, uint r)
{
    const float4 r0 = row<L>(cb, r), r1 = row<L>(cb, r + 1u), r2 = row<L>(cb, r + 2u), r3 = row<L>(cb, r + 3u), r4 = row<L>(cb, r + 4u);
    Layer l;
    l.shape = r0.xy;  l.dShape = r1.xy - r0.xy;
    l.amp = r0.w;     l.dAmp = r1.w - r0.w;
    l.densScale = r2.x;  l.hBias = r2.z;  l.hScale = r2.w;
    l.nLo = r3.xy;    l.nHi = r4.xy;
    l.bias = r3.w;    l.dBias = r4.w - r3.w;
    l.k = row<L>(cb, r + 6u).xy;
    return l;
}

// Eroded density of one layer at a point. n = the two noise fetches (a.xy, b.xy), signed.
static inline float layerDensity(const Layer l, const Remap rm, float dens, float h, float4 n, float k)
{
    const float t  = sat(fma(h, l.hScale, l.hBias));
    const float n2 = fma(l.nHi.y, n.w, l.nLo.y * n.z);
    const float n1 = fma(l.nHi.x, n.y, l.nLo.x * n.x);
    const float shaped = fma(n1, fma(l.dShape.x, t, l.shape.x), fma(n2, fma(l.dShape.y, t, l.shape.y), fma(l.dBias, dens, l.bias)));
    const float erode = fmax(0.0f, (fma(l.dAmp, t, l.amp) * sat(l.densScale * dens)) * shaped);
    const float edge = sat(fma(fabs(fma(-erode, k, dens)), rm.scale, rm.bias));
    return fma(rm.d, edge, rm.lo) * (k * erode);
}

// The cloud volume as the marches see it.
struct Clouds {
    Layer  layer[4];
    Remap  remap;
    float  invExtent;       // world xy -> uv
    float2 centre;          // planet centre xy
    float  planetR, base, invThick;
    float  noiseScaleA, noiseScaleB;
    float3 noiseOffA, noiseOffB;
};

// 0 at the cloud base, 1 at the top (clamped).
static inline float heightFraction(const Clouds c, float3 p)
{
    const float qx = p.x - c.centre.x, qy = p.y - c.centre.y, qz = c.planetR + p.z;
    const float r = sqrt(fma(qz, qz, fma(qx, qx, qy * qy)));
    return sat(((r - c.planetR) - c.base) * c.invThick);
}

// Cloud amount (0..1) at p: the largest of the four layers' eroded densities. which: 0 light march, 1 view march.
static inline float cloudAmount(const Clouds c, _T3fs densityTex, sampler densitySmp, _T3fs noiseTex, sampler noiseSmp,
                                float3 p, float h, float lod, uint which)
{
    const float4 d = densityTex.sample(densitySmp, float3(fma(c.invExtent, p.x, 0.5f), fma(c.invExtent, p.y, 0.5f), h), level(0.0f));
    if (!any(d > 0.0f)) return 0.0f;
    const float2 na = noiseTex.sample(noiseSmp, fma(float3(c.noiseScaleA), p, c.noiseOffA), level(lod)).xy;
    const float2 nb = noiseTex.sample(noiseSmp, fma(float3(c.noiseScaleB), p, c.noiseOffB), level(lod)).xy;
    const float4 n = fma(float4(na, nb), float4(2.0f), float4(-1.0f));
    const float4 dens = sat(32.0f * h) * d;
    float amount = 0.0f;
    for (uint i = 0u; i < 4u; ++i)
        if (0.0f < dens[i])
            amount = fmax(amount, layerDensity(c.layer[i], c.remap, dens[i], h, n, c.layer[i].k[which]));
    return sat(amount);
}

// Radiance arriving at the cache point along one of the directions. False: an iteration cap was hit and the
// thread ends without writing anything (as the console's does).
template <typename L> static bool traceDirection(constant uchar *_rh, constant _Smp *ss, uint tab0, uint tab1, View cb,
                           uint dirIndex, float3 uvw, thread float3 &radiance)
{
    const float4 alt = row<L>(cb, 62u);                      // cloud base, cloud top, 1/(top - base)
    const float invExtent = ldf<L>(cb, 63u * 16u);
    const float extent = 1.0f / invExtent;
    const float planetR = ldf<L>(cb, 145u * 16u + 8u);
    const float4 cache = row<L>(cb, 144u);                   // (direction count), sky scale, ground scale, coverage floor
    View view = viewOf(_BUF((tab0 + 256u) >> 5u));
    View misc = viewOf(_BUF((tab0 + 288u) >> 5u));
    View expo = viewOf(_BUF((tab0 + 192u) >> 5u));
    const float2 centre = float2(ldf<L>(view, 600u), ldf<L>(view, 604u));

    // direction: a spiral over the sphere, dirIndex of dirCount
    const float rb = float(reverse_bits(dirIndex));
    const float turn0 = fma(2.3283064e-10f, rb, -trunc(2.3283064e-10f * rb));
    const float turn = (turn0 == 0.0f) ? turn0 : (turn0 - rint(turn0));
    const float ang = turn * 6.2831855f;
    const float sinA = (fabs(turn) == 0.5f) ? 0.0f : sin(ang);
    const float cosA = (fabs(turn) == 0.25f) ? 0.0f : cos(ang);
    const float invCount = 1.0f / float(ldu<L>(cb, 144u * 16u));
    const float nk = -(0.5f + float(dirIndex & 255u));
    const float dz = fma(nk, invCount, fma(nk, invCount, 1.0f));
    const float sinT = sqrt(fmax(0.0f, fma(-dz, dz, 1.0f)));
    const float3 dir = float3(cosA * sinT, sinA * sinT, dz);

    const float2 off = uvw.xy - 0.5f;
    const float3 org = float3(off.x * extent, off.y * extent, fma(alt.y - alt.x, uvw.z, alt.x));

    // where the ray leaves the cloud shell (top sphere), in metres
    const float2 rel = float2(fma(off.x, extent, -centre.x), fma(off.y, extent, -centre.y));
    const float relZ = planetR + org.z;
    const float horiz2 = fma(dir.x, dir.x, dir.y * dir.y);
    const float a = fma(dir.z, dir.z, horiz2);
    const float a4 = 4.0f * a;
    const float inv2a = 1.0f / (a + a);
    const float rTop = alt.y + planetR;
    const float bTop = fma(relZ, dir.z, fma(rel.x, dir.x, rel.y * dir.y)) * 2.0f;
    const float discTop = fma(bTop, bTop, -(a4 * fma(-rTop, rTop, fma(relZ, relZ, fma(rel.x, rel.x, rel.y * rel.y)))));
    float t0 = -1.0f, t1 = -1.0f;
    if (a != 0.0f && !(0.0f > discTop)) {
        const float sq = sqrt(discTop);
        t0 = (-bTop - sq) * inv2a;
        t1 = (sq - bTop) * inv2a;
    }
    // a second sphere, given in kilometres
    const float4 sph = row<L>(viewOf(_BUF((tab0 + 3168u) >> 5u)), 2u);   // radius, centre
    const float3 relK = float3(fma(0.001f, org.x, -sph.y), fma(0.001f, org.y, -sph.z), sph.x + fma(0.001f, org.z, -sph.w));
    const float bK = fma(relK.z, dir.z, fma(relK.x, dir.x, relK.y * dir.y)) * 2.0f;
    const float discK = fma(bK, bK, -(a4 * fma(-sph.x, sph.x, fma(relK.z, relK.z, fma(relK.x, relK.x, relK.y * relK.y)))));
    float nearM = -1000.0f, farM = -1000.0f;
    if (a != 0.0f && !(0.0f > discK)) {
        const float sq = sqrt(discK);
        nearM = 1000.0f * ((-bK - sq) * inv2a);
        farM = 1000.0f * ((sq - bK) * inv2a);
    }
    const bool toShell = !(0.0f < nearM) || !(0.0f < farM) || 2000.0f <= ldf<L>(viewOf(_BUF((tab1 + 32u) >> 5u)), 56u);
    float tEnd = toShell ? ((0.0f < t1 || 0.0f < t0) ? fmin(2000.0f, fmax(t0, t1)) : 0.0f)
                         : fmin(fmin(nearM, farM), 2000.0f);
    tEnd = fmin(ldf<L>(cb, 128u * 16u + 8u), tEnd);

    const float minTrans = ldf<L>(cb, 65u * 16u + 8u);       // the march stops below this transmittance
    float3 inscatter = float3(0.0f);
    float transX = 1.0f;

    if (minTrans < 1.0f && 0.0f <= tEnd) {
        _T3fs densityTex = _TEX(_T3fs, (tab0 + 832u) >> 5u);
        _T3fs noiseTex = _TEX(_T3fs, (tab0 + 768u) >> 5u);
        _T3fs cacheTex = _TEX(_T3fs, (tab1 + 64u) >> 5u);
        _T2fs phaseTex = _TEX(_T2fs, (tab0 + 1088u) >> 5u);
        _T1fs ambientTex = _TEX(_T1fs, (tab0 + 2848u) >> 5u);
        const sampler linearClamp = ss[0].s, lutSmp = ss[1].s, wrapSmp = ss[2].s;

        Clouds c;
        for (uint i = 0u; i < 4u; ++i) c.layer[i] = loadLayer<L>(cb, 186u + 7u * i);
        const float4 rm = row<L>(cb, 149u);
        c.remap = Remap{rm.z, rm.w - rm.z, rm.x, rm.y};
        c.invExtent = invExtent;  c.centre = centre;  c.planetR = planetR;  c.base = alt.x;  c.invThick = alt.z;
        const float4 ns = row<L>(cb, 150u);
        c.noiseScaleA = ns.x;  c.noiseScaleB = ns.y;
        c.noiseOffA = row<L>(cb, 123u).xyz;  c.noiseOffB = row<L>(cb, 124u).xyz;

        const float3 albedoK = row<L>(cb, 53u).xyz, extinctK = row<L>(cb, 59u).xyz, phaseK = row<L>(cb, 41u).xyz;
        const float3 ambientK = row<L>(cb, 69u).xyz, lightDir = row<L>(cb, 74u).xyz, sunDir = row<L>(cb, 73u).xyz;
        const float4 lobeScale = row<L>(cb, 130u), lobeBias = row<L>(cb, 131u);
        const float ambientGain = ldf<L>(viewOf(_BUF((tab0 + 352u) >> 5u)), 156u);
        const float cacheGain = ldf<L>(expo, 8u);

        // sun: angle between the ray and the sun picks a row of the phase table and the sun colour
        const float invLen = rsqrt(a);
        const float cs = fmin(fmax(fma(sunDir.z, invLen * dir.z, fma(sunDir.x, invLen * dir.x, sunDir.y * (invLen * dir.y))), -1.0f), 1.0f);
        const float ac = fabs(cs);
        const float acRoot = sqrt(1.0f - ac);
        const float acPoly = fma(ac, fma(ac, fma(ac, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        const float acosAbs = acRoot * acPoly;                                   // acos(|cs|)
        const float phaseV = sat(1.9098593f * (-0.5235988f + (!(-0.0f >= cs) ? fma(-acRoot, acPoly, 3.1415927f) : acosAbs)));
        const bool sunward = 0.0f < cs;
        const float2 sunPower = row<L>(cb, 71u).xy;
        const float3 sunColour = (sunward ? sunPower.x : sunPower.y)
            * phaseTex.sample(lutSmp, float2(sunward ? 0.4375f : 0.5625f, sat(2.864789f * acosAbs)), level(0.0f)).xyz;

        float stepPrev = fmax(1e-6f, tEnd * (1.0f / fmax(1.0f, rint(0.004f * tEnd))));
        float t = 0.0f;
        float3 trans = float3(1.0f);
        for (uint guard = 0u;;) {
            const float step = fmin(stepPrev, fmax(0.01f, tEnd - t));
            const float tMid = fma(0.5f, step, t);
            const float3 p = fma(float3(fmin(tMid, tEnd)), dir, org);
            const float h = heightFraction(c, p);
            const float amount = (0.0f < h && 1.0f > h)
                ? cloudAmount(c, densityTex, linearClamp, noiseTex, wrapSmp, p, h, 0.0f, 1u) : 0.0f;

            // Empty space changes neither the light gathered nor the transmittance: nothing to do.
            if (0.0f < amount) {
                const float3 albedo = albedoK * amount;
                const float3 extinct = extinctK * amount;
                const float top = fmax(fmax(albedo.x, albedo.y), albedo.z);
                float3 ph = phaseK * top;                    // x: phase weight, y: phase table u, z: direct sun weight
                if (0.0f < top) {
                    const float inv = 1.0f / top;            // top can be denormal: infinity times zero must stay zero
                    ph = float3(zmul(inv, ph.x), zmul(inv, ph.y), zmul(inv, ph.z));
                }
                const float3 ambient = ambientGain
                    * (ambientK * ambientTex.sample(lutSmp, exp2(0.25f * log2(0.000125f * p.z))).xyz);
                const float3 multi = cacheGain
                    * cacheTex.sample(linearClamp, float3(fma(invExtent, p.x, 0.5f), fma(invExtent, p.y, 0.5f), h), level(0.0f)).xyz;
                float3 sun = float3(0.0f);
                if (0.0f < ph.x)
                    sun = phaseTex.sample(lutSmp, float2(0.3125f * ph.y, phaseV), level(0.0f)).xyz * ph.x;
                if (0.0f < ph.z)
                    sun = fma(float3(zmul(sunColour.x, ph.z), zmul(sunColour.y, ph.z), zmul(sunColour.z, ph.z)),
                              float3(sat(1.25f * h)), sun);

                // light march towards the light: fewer steps as the ray gets long or already opaque
                const int lightSteps = int(fmax(4.0f, (4.0f * sat(0.0002f * -tMid + 1.0f)) * sqrt(fmax(fmax(trans.x, trans.y), trans.z))));
                float3 lightTrans = float3(1.0f);
                if (0 < lightSteps) {
                    const float invSteps = 1.0f / float(lightSteps);
                    float sPrev = 0.0f;
                    for (int i = 0;;) {
                        const float f = (0.5f + float(i)) * invSteps;
                        const float s = 500.0f * (f * f);
                        const float3 lp = fma(lightDir, float3(s), p);
                        const float lh = heightFraction(c, lp);
                        const float la = (0.0f < lh && 1.0f > lh)
                            ? cloudAmount(c, densityTex, linearClamp, noiseTex, wrapSmp, lp, lh, 2.0f, 0u) : 0.0f;
                        if (la != 0.0f) {
                            lightTrans = exp2((-1.442695f * (s - sPrev)) * (extinctK * la)) * lightTrans;
                            if (lightTrans.x == 0.0f || lightTrans.y == 0.0f || lightTrans.z == 0.0f) break;
                        }
                        if (++i >= lightSteps) break;
                        if (i >= 4096) return false;
                        sPrev = s;
                    }
                }
                const float3 lt = -0.01f + lightTrans;
                const float3 lit = sat(1.010101f * lt);
                const float3 shadowed = sat(-lt * 1.010101f + 1.0f);
                const float lobe = sat(fma(top, lobeScale.z, lobeBias.z));
                const float iso = fma(0.31830987f, sat(fma(top, lobeScale.y, lobeBias.y)),
                                      0.07957747f * sat(fma(top, lobeScale.x, lobeBias.x)));
                const float3 source = fma(ambient * lit, iso + sun, (fma(float3(0.75f), shadowed, lit) * multi) * lobe);

                const float3 through = exp2((-1.442695f * step) * extinct);
                inscatter = fma(((source * albedo) * (1.0f - through)) * (1.0f / fmax(float3(1e-6f), extinct)), trans, inscatter);
                trans = through * trans;
            }

            t = step + t;
            // the title's own cap (more than 9999 steps: the march ends as if finished), then the translator's
            // (4096 turns: the thread ends without writing), in the translated function's order
            if (t > tEnd || (minTrans >= trans.x && minTrans >= trans.y && minTrans >= trans.z) || int(guard + 1u) > 9999) break;
            if (++guard >= 4096u) return false;
            stepPrev = step;
        }
        transX = trans.x;
    }

    // what lies behind the clouds: the ground below, the sky above
    const float covered = sat(zmul(rcpInfAbs(1.0f - minTrans), transX - minTrans));
    const float behind = sat(zmul(rcpInfAbs(1.0f - cache.w), covered - cache.w));
    float3 back;
    if (0.0f > dir.z) {
        const float low = sat((0.75f - uvw.z) * 2.0f);
        const float tGround = fmax(0.0f, org.z * (1.0f / -dir.z));
        const float2 gScale = float2(ldf<L>(misc, 1760u), ldf<L>(misc, 1764u)), gBias = float2(ldf<L>(misc, 1772u), ldf<L>(misc, 1776u));
        const float3 ground = _TEX(_T2fs, (tab1 + 96u) >> 5u).sample(ss[1].s,
            float2(fma(gScale.x, fma(tGround, dir.x, org.x), gBias.x), fma(gScale.y, fma(tGround, dir.y, org.y), gBias.y)), level(0.0f)).xyz;
        const float4 fade = row<L>(cb, 161u);
        const float reach = fmax(0.05f, sat(fma(tGround, fade.x, fade.y)));
        back = (cache.z * ((ldf<L>(expo, 8u) * (ground * behind)) * low)) * reach;
    } else {
        const float az = fabs(dir.z);
        const float rs = rsqrt(fma(az, az, horiz2));
        const float k = rs * (1.0f / fma(az, rs, 1.0f));
        const float3 sky = _TEX(_T2fs, (tab0 + 1248u) >> 5u).sample(ss[2].s,
            float2(fma(dir.x * k, 0.5f, 0.5f), fma(dir.y * k, 0.5f, 0.5f)), level(4.0f)).xyz;
        back = cache.y * (ldf<L>(expo, 8u) * (sky * behind));
    }
    radiance = back + inscatter;
    return true;
}

// Shared-exponent pack of the console's own making: 9 bits a channel, the exponent in the float's own field.
static inline uint packShared(float3 v)
{
    const float3 c = fmin(fmax(v, float3(0.0f)), float3(65408.0f));
    const uint e = 0x7F800000u & (0x07804000u + as_type<uint>(fmax(fmax(fmax(1.5258789e-5f, c.x), c.y), c.z)));
    const uint3 m = as_type<uint3>(as_type<float>(e) + c);
    return (m.z << 18u) | ((e << 4u) + 0x10000000u) | (m.y << 9u) | (511u & m.x);
}

template <typename L> static inline void cloudCache(uint3 _lid, uint3 _gid, constant uchar *_rh, constant _AB &_ab,
                                                    threadgroup float3 *_l0, const uint tab0, const uint tab1)
{
    View cb = viewOf(_BUF((tab0 + 3232u) >> 5u));
    View expo = viewOf(_BUF((tab0 + 192u) >> 5u));
    _T3fs densityTex = _TEX(_T3fs, (tab0 + 832u) >> 5u);

    const uint3 texel = (_gid << 2u) + _lid;
    // Each 2x2x2 block refreshes one of its texels a frame: slice 0..7 picks which.
    const int slice = int(ldu<L>(cb, 145u * 16u));
    const uint3 target = uint3(int3(slice / 4, (slice / 2) % 2, slice % 2)) + (texel & ~1u);

    const float4 grid = row<L>(cb, 143u);                    // history blend, then the cache's size (as integers)
    const float3 invSize = 1.0f / float3(float(ldu<L>(cb, 143u * 16u + 4u)), float(ldu<L>(cb, 143u * 16u + 8u)), float(ldu<L>(cb, 143u * 16u + 12u)));
    const float3 targetUvw = (0.5f + float3(target)) * invSize;
    const float2 ownXY = 0.5f + float2(texel.xy);
    const float ownW = (0.5f + float(texel.z)) * invSize.z;

    const float4 targetDensity = densityTex.sample(_ab.ss[0].s, targetUvw, level(0.0f));
    const float4 ownDensity = densityTex.sample(_ab.ss[0].s, float3(ownXY.x * invSize.x, ownXY.y * invSize.y, ownW), level(0.0f));

    // 1. every thread traces one direction from its block's target texel
    float3 radiance = float3(0.0f);
    if (any(targetDensity > 0.0f)) {
        const uint dirIndex = ((_lid.x & 1u) << 2u) | ((_lid.y & 1u) << 1u) | (_lid.z & 1u);
        if (!traceDirection<L>(_rh, _ab.ss, tab0, tab1, cb, dirIndex, targetUvw, radiance)) return;
    }
    const uint self = (_lid.x << 4u) + (_lid.y << 2u) + _lid.z;
    _l0[self] = radiance;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. the target texel takes the mean of its block's eight directions, the others keep their history
    float3 current = float3(0.0f), withGlow = float3(0.0f);
    if (any(ownDensity > 0.0f)) {
        const bool refresh = all(target == texel);
        if (refresh) {
            const uint b = ((_lid.x & ~1u) << 4u) + ((_lid.y & ~1u) << 2u) + (_lid.z & ~1u);
            const float3 sum = ((((((_l0[b + 16u] + _l0[b]) + _l0[b + 4u]) + _l0[b + 1u]) + _l0[b + 17u]) + _l0[b + 5u]) + _l0[b + 21u]) + _l0[b + 20u];
            const float invCount = 1.0f / float(ldu<L>(cb, 144u * 16u));   // a count of 0 with nothing gathered must stay 0
            current = float3(zmul(sum.x, invCount), zmul(sum.y, invCount), zmul(sum.z, invCount));
        }
        const float blend = grid.x;
        if (!refresh || !(blend <= 0.0f)) {
            const float gain = ldf<L>(expo, 8u);
            const float3 history = _TEX(_T3fs, (tab1 + 64u) >> 5u).read(texel, 0u).xyz;
            if (!refresh) current = gain * history;
            if (!(blend <= 0.0f)) current = fma(float3(blend), fma(float3(gain), history, -current), current);
        }

        // local glows (up to 16): position packed as two halves, height, 1/radius^2, strength
        float glow = 0.0f;
        const uint glowCount = min(ldu<L>(cb, 161u * 16u + 12u), 16u);
        if (glowCount != 0u) {
            const float extent = 1.0f / ldf<L>(cb, 63u * 16u);
            const float4 alt = row<L>(cb, 62u);
            const float2 ownPos = float2(zmul(fma(ownXY.x, invSize.x, -0.5f), extent), zmul(fma(ownXY.y, invSize.y, -0.5f), extent));
            const float ownAlt = fma(alt.y - alt.x, ownW, alt.x);
            const float thickest = fmax(fmax(fmax(ownDensity.x, ownDensity.y), ownDensity.z), ownDensity.w);
            const float falloff = -0.028853899f * thickest;
            View tint = viewOf(_BUF((tab0 + 352u) >> 5u));
            const float luma = fma(0.0721f, ldf<L>(tint, 80u), fma(0.2125f, ldf<L>(tint, 72u), 0.7154f * ldf<L>(tint, 76u)));
            for (uint i = 0u; i < glowCount; ++i) {
                const uint xy = ldu<L>(cb, (85u + i) * 16u);
                const float4 g = row<L>(cb, 85u + i);
                const float dy = ownPos.y - float(as_type<half>(ushort(xy >> 16u)));
                const float dx = ownPos.x - float(as_type<half>(ushort(xy)));
                const float dz = ownAlt - g.y;
                const float d2 = fma(dz, dz, fma(dx, dx, dy * dy));
                const float att = sat(fma(-(50.0f + d2), g.z, 1.0f));
                glow = fma(0.04270575f * ((fma(luma, g.w, g.w) * thickest) * (att * (1.0f / fmax(0.01f, fma(att, -255.00009f, 256.0001f))))),
                           exp2(falloff * sqrt(d2)), glow);
            }
        }
        withGlow = fma(row<L>(cb, 84u).xyz, float3(glow), current);
    }

    // 3. both results go out, exposed; packed when the title asks for the packed pair of targets
    const float exposure = ldf<L>(expo, 12u);
    if ((ldu<L>(cb, 150u * 16u + 12u) & 32u) == 0u) {
        _TEX(_T3fw, (tab1 + 128u) >> 5u).write(float4(zmul(exposure, current.x), zmul(exposure, current.y), zmul(exposure, current.z), 0.0f), texel);
        _TEX(_T3fw, (tab1 + 192u) >> 5u).write(float4(zmul(exposure, withGlow.x), zmul(exposure, withGlow.y), zmul(exposure, withGlow.z), 0.0f), texel);
    } else {
        _TEX(_T3fw, (tab1 + 160u) >> 5u).write(float4(as_type<float>(packShared(exposure * current))), texel);
        _TEX(_T3fw, (tab1 + 224u) >> 5u).write(float4(as_type<float>(packShared(exposure * withGlow))), texel);
    }
}

__attribute__((noinline)) static void cloudCacheBounded(uint3 _lid, uint3 _gid, constant uchar *_rh, constant _AB &_ab,
                                                        threadgroup float3 *_l0, const uint tab0, const uint tab1)
{
    cloudCache<Chk>(_lid, _gid, _rh, _ab, _l0, tab0, tab1);
}

// Bytes each view must hold for the bare loads (highest offset read + 4): the constants (row 213), the
// exposure pair (12), the view block (604), the misc block (1776), the second sphere (row 2), the switch
// (56), the tint block (156).
static inline bool holds(constant _Buf *b, uint bytes) { return (uint(b->meta) >> 2u) >= (bytes >> 2u); }

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float3 _l0[64];                           // one direction's radiance per thread

    const uint tab0 = _ab.ud[4], tab1 = _ab.ud[5];
    // The usual case: every view is long enough and the body runs with bare loads. A short view (never
    // seen from the title) takes the same body with every load bounded as the game's translated function
    // bounds it. The test is the same for every thread of the group, so the barrier stays uniform.
    const bool roomy = holds(_BUF((tab0 + 3232u) >> 5u), 3424u) && holds(_BUF((tab0 + 192u) >> 5u), 16u)
        && holds(_BUF((tab0 + 256u) >> 5u), 608u) && holds(_BUF((tab0 + 288u) >> 5u), 1780u)
        && holds(_BUF((tab0 + 3168u) >> 5u), 48u) && holds(_BUF((tab1 + 32u) >> 5u), 60u)
        && holds(_BUF((tab0 + 352u) >> 5u), 160u);
    if (roomy) cloudCache<Raw>(_lid, _gid, _rh, _ab, _l0, tab0, tab1);
    else       cloudCacheBounded(_lid, _gid, _rh, _ab, _l0, tab0, tab1);
}
