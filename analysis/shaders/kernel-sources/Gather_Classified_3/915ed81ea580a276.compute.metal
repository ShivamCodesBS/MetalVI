#include <metal_stdlib>
using namespace metal;
struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
static inline _U4 _u4(uint4 u) { return _U4{u.x, u.y, u.z, u.w}; }
static inline _U4 _f4(float4 f) { return _u4(as_type<uint4>(f)); }
static inline uint _ld(device uchar *p, uint o) { return *reinterpret_cast<device uint *>(p + (o & ~3u)); }
static inline void _st(device uchar *p, uint o, uint v) { *reinterpret_cast<device uint *>(p + (o & ~3u)) = v; }
// A checked access never branches (a branch a lane in a loop costs the whole wave): past
// the view's end a load reads through the null address and a store goes to address 1024,
// as the converter's checked accesses do (read off its AIR; both are harmless on Apple GPUs).
static inline uint _ldc(device uchar *p, ulong len, uint o) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline void _stc(device uchar *p, ulong len, uint o, uint v) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul); *q = v; }
static inline uint _cas(device atomic_uint *a, uint expected, uint desired) {
    uint old = expected;
    while (!atomic_compare_exchange_weak_explicit(a, &old, desired, memory_order_relaxed, memory_order_relaxed) && old == expected) {}
    return old;
}
static inline uint _fbl(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }
static inline uint _fbh(uint x) { return x == 0u ? 0xffffffffu : clz(x); }
static inline uint _fbs(uint x) { uint y = int(x) < 0 ? ~x : x; return y == 0u ? 0xffffffffu : clz(y); }
static inline uint _dot4s(uint acc, uint a, uint b) { int4 p = int4(as_type<char4>(a)) * int4(as_type<char4>(b)); return acc + uint(p.x + p.y + p.z + p.w); }
static inline uint _dot4u(uint acc, uint a, uint b) { uint4 p = uint4(as_type<uchar4>(a)) * uint4(as_type<uchar4>(b)); return acc + p.x + p.y + p.z + p.w; }
typedef texture1d<float, access::sample> _T1fs;
typedef texture2d_array<float, access::sample> _T2afs;
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture3d<float, access::sample> _T3fs;
typedef texture3d<float, access::read_write> _T3fw;
typedef texture_buffer<float, access::read> _Tbfr;
typedef depth2d<float, access::sample> _Td2fs;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};
constant uint _g0[75] = {0u, 2u, 1u, 3u, 0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u, 1056964608u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 1056964608u, 1056964608u, 1056964608u, 1056964608u, 0u, 0u, 0u, 3212902400u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u};

// ---------------------------------------------------------------------------------------------
// CS_Gather_Classified_3 (915ed81ea580a276), written by hand.
// Everything above this line (types, access macros, the constant table) and main0's signature
// are the translator's, kept verbatim: the host binds by them. See Gather_Classified_3.md.
// ---------------------------------------------------------------------------------------------

// The translated function never fuses a multiply with an add unless it says fma(); match it.
#pragma STDC FP_CONTRACT OFF

// The console's multiply: a zero operand wins over an infinity or a NaN. Kept only where one
// operand is a reciprocal, an rsqrt or a log2 (the places an infinity is born).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float a, float3 b) { return float3(zmul(a, b.x), zmul(a, b.y), zmul(a, b.z)); }
static inline float3 zmul(float3 a, float3 b) { return float3(zmul(a.x, b.x), zmul(a.y, b.y), zmul(a.z, b.z)); }

// NaN goes to 0, as the console's clamp does.
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline float3 sat(float3 x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline float max3(float3 v) { return fmax(fmax(v.x, v.y), v.z); }
static inline float sq(float x) { return x * x; }
// length with the console's operation order (z*z + (x*x + y*y), the inner two fused)
static inline float len3(float3 v) { return sqrt(fma(v.z, v.z, fma(v.x, v.x, v.y * v.y))); }
// dot with the console's operation order
static inline float dot3(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)); }

// The console's three-operand clamp is a median, and a NaN operand falls through to the minimum.
static inline float med3(float x, float lo, float hi)
{
    float m = fmin(x, lo);
    return (isnan(x) || isnan(lo) || isnan(hi)) ? fmin(m, hi) : fmax(m, fmin(fmax(x, lo), hi));
}

// 1/x where the console then drops the sign of an infinite result.
static inline float rcpAbsInf(float x) { float r = 1.0f / x; return isinf(r) ? fabs(r) : r; }

static inline float h16(uint bits) { return float(as_type<half>(ushort(bits & 65535u))); }

// Every buffer load is the translator's checked load (_ldc, against the view's length in the heap
// entry): the host builds the translated function with checked accesses, so in the game a load past
// a view's end (a light index beyond the light buffer, a short or null view) reads as the checked
// load does and never touches the memory behind the view. A plain _ld there can leave bound memory.
// The view's address and its length in dwords, taken from the heap entry once. Two types, one body:
// CBC loads checked (a select at every load, which also keeps the compiler from hoisting the load:
// measured, the kernel was slower than the translated function with it everywhere); CBF loads plain.
// main0 takes the plain form only after testing that every view holds every constant offset the
// kernel loads (then no checked load of them could leave its view), else the checked form throughout.
// The light records, the one offset made from data, are checked in both.
struct CBC { device uchar *p; uint n; };
struct CBF { device uchar *p; uint n; };
template <typename B> static inline B cbOf(constant _Buf *b) { return B{b->p, uint(b->meta) >> 2}; }
static inline uint ldu(CBC b, uint o) { uint i = o >> 2; device uint *q = (i < b.n) ? reinterpret_cast<device uint *>(b.p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline uint ldu(CBF b, uint o) { return _ld(b.p, o); }
template <typename B> static inline float ld1(B b, uint o) { return as_type<float>(ldu(b, o)); }
template <typename B> static inline float2 ld2(B b, uint o) { return as_type<float2>(uint2(ldu(b, o), ldu(b, o + 4u))); }
template <typename B> static inline float3 ld3(B b, uint o) { return as_type<float3>(uint3(ldu(b, o), ldu(b, o + 4u), ldu(b, o + 8u))); }
template <typename B> static inline uint4 ldu4(B b, uint o) { return uint4(ldu(b, o), ldu(b, o + 4u), ldu(b, o + 8u), ldu(b, o + 12u)); }
template <typename B> static inline float4 ld4(B b, uint o) { return as_type<float4>(ldu4(b, o)); }
template <typename B> static inline float4 row(B b, uint r) { return ld4(b, r * 16u); }
template <typename B> static inline uint4 rowu(B b, uint r) { return ldu4(b, r * 16u); }

// _g0 as the console indexes it: a word offset, clamped to the table.
static inline uint g0(uint i) { return _g0[min(i, 74u)]; }

// One of the four cloud layers at a march sample. `base` is the layer's first parameter row
// (186, 193, 200, 207); w is the layer's weight from the weather map; nA/nB/nC are the three
// signed noise taps (x, y).
template <typename B> static inline float cloudLayer(B cb, uint base, float w, float hN, float2 nA, float2 nB, float2 nC)
{
    float4 fade = row(cb, 149u);
    float4 lo = row(cb, base), hi = row(cb, base + 1u), c = row(cb, base + 2u), d = row(cb, base + 3u), e = row(cb, base + 4u);
    float4 prof = fma(hi - lo, float4(sat(fma(hN, c.w, c.z))), lo);
    float shapeA = fma(e.y, nA.y, d.y * nA.x);
    float shapeB = fma(e.x, nB.y, d.x * nB.x);
    float shapeC = fma(e.z, nC.y, d.z * nC.x);
    float shape = fma(e.w - d.w, w, d.w) + fma(shapeC, prof.z, fma(shapeB, prof.x, shapeA * prof.y));
    float dens = fmax(0.0f, (prof.w * sat(c.x * w)) * shape);
    float k = fma(fade.w - fade.z, sat(fma(fabs(w - dens), fade.y, fade.x)), fade.z);
    return k * dens;
}

// The cheaper layer evaluation used along the sun ray (two noise taps, per-layer gain).
template <typename B> static inline float cloudLayerLit(B cb, uint base, float w, float hN, float2 nA, float2 nB)
{
    float4 fade = row(cb, 149u);
    float4 lo = row(cb, base), hi = row(cb, base + 1u), c = row(cb, base + 2u), d = row(cb, base + 3u), e = row(cb, base + 4u);
    float gain = row(cb, base + 6u).x;
    float4 prof = fma(hi - lo, float4(sat(fma(hN, c.w, c.z))), lo);
    float shape = fma(fma(e.x, nB.y, d.x * nB.x), prof.x, fma(fma(e.y, nA.y, d.y * nA.x), prof.y, fma(e.w - d.w, w, d.w)));
    float dens = fmax(0.0f, (prof.w * sat(c.x * w)) * shape);
    float k = fma(fade.w - fade.z, sat(fma(fabs(fma(-dens, gain, w)), fade.y, fade.x)), fade.z);
    return k * (gain * dens);
}

// Sun shadow cascades. A light-space point picks the first cascade whose edge distance is under
// the limit (cascade 3 when none is); the atlas holds the four cascades stacked in v.
struct ShadowCascades {
    float3 scale[4];
    float3 offset[4];
    float limit;
    bool depthFade;
    bool firstAlt;
};
struct CascadePick {
    uint idx;
    float3 uvz;      // atlas u, atlas v, compare depth
    float vRaw;      // atlas v before the quarter scale
    float edge;      // edge distance of the picked cascade
};
static inline CascadePick pickCascade(ShadowCascades sc, float3 ls)
{
    float3 cc[4];
    float edge[4];
    for (uint k = 0u; k < 4u; ++k) {
        cc[k] = fma(sc.scale[k], ls, sc.offset[k]);
        float e = fmax(fabs(cc[k].x), fabs(cc[k].y));
        if (sc.depthFade) e = fmax(5.0000005f * fmax(0.0f, -0.4f + fabs(-0.5f + cc[k].z)), e);
        edge[k] = e;
    }
    uint m = 8u;
    if (sc.limit > edge[0]) m = sc.firstAlt ? 9u : 8u;
    if (sc.limit > edge[1]) m |= 2u;
    if (sc.limit > edge[2]) m |= 4u;
    CascadePick p;
    p.idx = ctz(m);
    float3 c = cc[p.idx];
    p.vRaw = (0.5f + float(int(p.idx))) + c.y;
    p.uvz = float3(0.5f + c.x, 0.25f * p.vRaw, c.z);
    p.edge = edge[p.idx];
    return p;
}
static inline bool cascadeValid(CascadePick p)
{
    return !(p.uvz.z > 1.0f) && !(p.uvz.z < 0.0f) && fabs(p.edge) <= 0.5f;
}

static inline float3 toLight(float3 m0, float3 m1, float3 m2, float3 v) { return fma(m2, float3(v.z), fma(m1, float3(v.y), m0 * v.x)); }

// What a march sample holds before lighting: per-channel coefficients and the weighted sums the
// local lights blend into.
struct Medium {
    float3 ext;       // extinction
    float3 sigAir;    // air scattering
    float3 sigCloud;  // cloud scattering
    float3 sigLocal;  // ground fog scattering, then the local lights' in-scatter
    float3 glow;      // emissive-like term (x, y feed a lookup; z scales the phase table)
    float phaseG;
    float noiseAmp, noiseBias, noiseScale;
    float lightTint;
    float weight, shadowW;
};

template <typename B> static inline void gather(uint3 _gid, uint _flat, uint _lane, constant uchar *_rh, constant uchar *_sh, constant _AB &_ab)
{
    constant _Smp *smp = _ab.ss;
    const uint tblA = _ab.ud[4], tblB = _ab.ud[5];
#define RES_A(off) ((tblA + (off)) >> 5u)
#define RES_B(off) ((tblB + (off)) >> 5u)

    const B cbFrame = cbOf<B>(_BUF(RES_A(3232u)));
    const B cbAtmo = cbOf<B>(_BUF(RES_A(3168u)));
    const B cbLights = cbOf<B>(_BUF(RES_A(3200u)));
    const CBC cbLightRec = cbOf<CBC>(_BUF(RES_A(3200u)));       // the light records: always checked
    const B cbFog = cbOf<B>(_BUF(RES_A(256u)));
    const B cbMisc = cbOf<B>(_BUF(RES_A(288u)));
    const B cbExposure = cbOf<B>(_BUF(RES_A(192u)));
    const B cbSky = cbOf<B>(_BUF(RES_A(352u)));
    const B cbView = cbOf<B>(_BUF(RES_B(64u)));
    const B cbCamera = cbOf<B>(_BUF(RES_B(640u)));
    const B cbShadow = cbOf<B>(_BUF(RES_B(608u)));
    const B cbScene = cbOf<B>(_BUF(RES_B(0u)));

    // ---- which pixel -------------------------------------------------------------------------
    // The thread group is one 8x4 tile from the classified tile list; the pixel inside it comes
    // from the lane index, as the console's wave does.
    uint t32 = (simd_broadcast_first(_flat) & 4294967264u) + _lane;
    uint2 gridDim = ldu4(cbFrame, 151u * 16u).xy;
    uint tileWord = as_type<uint>(_TEX(_Tbfr, RES_B(32u)).read(uint(gridDim.x * gridDim.y * 3u + _gid.x)).x);
    uint2 px = uint2(((tileWord << 3u) & 2040u) + (t32 % 8u), (((tileWord >> 8u) & 255u) << 2u) + ((t32 / 8u) % 4u));
    uint2 froxel = px / 3u;

    _T2fs texClass = _TEX(_T2fs, RES_B(160u));
    float4 cls = texClass.read(px, 0u);
    const float sceneT = cls.y;

    // Only the pixel holding the farthest depth of its 3x3 block writes the froxel column.
    float blockMax = 0.0f;
    for (uint j = 0u; j < 3u; ++j)
        for (uint i = 0u; i < 3u; ++i)
            blockMax = fmax(blockMax, texClass.read(froxel * 3u + uint2(i, j), 0u).y);
    const bool writesFroxels = (sceneT == blockMax);

    // The class picks which of the 2x2 full-resolution pixels this half-resolution one stands for.
    uint mode = uint(cls.x);
    uint2 full = px << 1u;
    if (mode == 1u || mode == 2u) full.x |= 1u;
    if (mode == 2u || mode == 3u) full.y |= 1u;
    float2 uv = row(cbFrame, 27u).xy * (0.5f + float2(full));

    // view ray
    float2 ndc = float2(fma(uv.x, 2.0f, -1.0f), fma(uv.y, -2.0f, 1.0f));
    float4 rx = ld4(cbView, 16u), ry = ld4(cbView, 28u), rz = ld4(cbView, 40u);
    float3 dir = float3(fma(rx.x, ndc.x, fma(ndc.y, rx.y, rx.z)),
                        fma(ry.x, ndc.x, fma(ndc.y, ry.y, ry.z)),
                        fma(rz.x, ndc.x, fma(ndc.y, rz.y, rz.z)));

    // Start distance: zero, or behind the near geometry mask where the pixel's mask bit is set.
    float tStart = 0.0f;
    {
        float2 maskScale = ld2(cbView, 68u);
        uint2 maskMax = uint2(ldu(cbMisc, 900u), ldu(cbMisc, 904u)) + 4294967295u;
        uint my = uint(maskScale.y * uv.y), mx = uint(maskScale.x * uv.x);
        uint maskWord = as_type<uint>(_TEX(_T2fs, RES_A(2272u)).read(uint2(min(maskMax.x, mx), min(maskMax.y, my >> 4u)), 0u).x);
        if ((maskWord & (1u << (my & 15u))) != 0u) {
            float4 g = _TEX(_T2fs, RES_B(128u)).gather(smp[0].s, uv, int2(0), component::x);
            float nearest = fmin(fmin(fmin(g.x, g.y), g.z), g.w);
            if (0.0f < nearest) {
                float2 proj = ld2(cbView, 8u);
                tStart = fmax(0.0f, zmul(proj.x, 1.0f / ((proj.y + 1.0f) - nearest)));
            }
        }
    }

    // ---- how far to march --------------------------------------------------------------------
    const float dirSq = fma(dir.z, dir.z, fma(dir.x, dir.x, dir.y * dir.y));
    const float fourA = 4.0f * dirSq;
    const float3 cam = row(cbCamera, 12u).xyz;
    const float3 origin = 0.0f - cam;                     // ray origin; cam + origin + t*dir is world
    const float2 domeXY = ld2(cbFog, 600u);
    const uint4 r62 = rowu(cbFrame, 62u);
    const float4 r145 = row(cbFrame, 145u);
    const float domeR = r145.z;
    const float cloudBase = as_type<float>(r62.x), cloudInvThick = as_type<float>(r62.z);

    // the cloud dome (a sphere under the camera)
    float domeNear = -1.0f, domeFar = -1.0f;
    {
        float3 oc = float3((-0.0f - cam.x) - domeXY.x, (-0.0f - cam.y) - domeXY.y, domeR + (-0.0f - cam.z));
        float R = as_type<float>(r62.y) + domeR;
        float b = fma(oc.z, dir.z, fma(oc.x, dir.x, oc.y * dir.y)) * 2.0f;
        float c = ((oc.z * oc.z) + ((oc.y * oc.y) + (oc.x * oc.x))) - (R * R);
        float disc = fma(b, b, -0.0f - (c * fourA));
        if (dirSq != 0.0f && !(0.0f > disc)) {
            float s = sqrt(disc), inv = 1.0f / (dirSq + dirSq);
            domeNear = zmul((-0.0f - b) - s, inv);
            domeFar = zmul(s - b, inv);
        }
    }
    // the planet (kilometres)
    const float4 planet = row(cbAtmo, 2u);                // x radius, yzw centre
    const float planetR = planet.x;
    float planetNear = -1000.0f, planetFar = -1000.0f;
    {
        float3 oc = float3((0.001f * origin.x) - planet.y, (0.001f * origin.y) - planet.z, planetR + ((0.001f * origin.z) - planet.w));
        float b = fma(oc.z, dir.z, fma(oc.x, dir.x, oc.y * dir.y)) * 2.0f;
        float c = ((oc.z * oc.z) + ((oc.y * oc.y) + (oc.x * oc.x))) - (planetR * planetR);
        float disc = fma(b, b, -0.0f - (c * fourA));
        if (dirSq != 0.0f && !(0.0f > disc)) {
            float s = sqrt(disc), inv = 1.0f / (dirSq + dirSq);
            planetFar = 1000.0f * zmul(s - b, inv);
            planetNear = 1000.0f * zmul((-0.0f - b) - s, inv);
        }
    }
    float tReach;
    if (0.0f < planetNear && 0.0f < planetFar && ld1(cbView, 56u) < sceneT) {
        tReach = fmin(fmin(sceneT, planetNear), planetFar);       // the ray ends on the ground
    } else {
        tReach = (0.0f < domeFar || 0.0f < domeNear) ? fmin(sceneT, fmax(domeNear, domeFar)) : 0.0f;
    }
    const uint4 r128 = rowu(cbFrame, 128u);
    const float tMax = fmin(as_type<float>(r128.z), tReach);

    // light tile, and the per-pixel jitter (blue noise plus a per-frame offset)
    const float4 lightGrid = row(cbLights, 0u);
    const uint2 tile = uint2(uint(lightGrid.z * uv.x), uint(lightGrid.w * uv.y));
    const float tileFar = _TEX(_T2fs, RES_B(192u)).read(tile, 0u).x;
    float jitter;
    {
        float noise = _TEX(_T2afs, RES_A(2400u)).read(full & 63u, 0u, 0u).x;
        uint frame = uint(int(row(cbFrame, 75u).x));
        float f = fract((0.25f * float(int(g0((frame << 2u) >> 2u)))) + noise);
        jitter = (f >= 1.0f) ? 0.99999994f : f;
    }

    // optional per-pixel split distance (bit 9 of the frame flags)
    const uint frameFlags = ldu(cbFrame, 150u * 16u + 12u);
    const float3 noiseFreq = ld3(cbFrame, 150u * 16u);
    uint splitBits = 4294967295u;
    bool splitOn = false;
    if ((frameFlags & 512u) != 0u) {
        splitBits = as_type<uint>(_TEX(_T2fs, RES_B(256u)).read(px, 0u).x);
        splitOn = (splitBits != 4294967295u);
    }
    const float splitT = as_type<float>(splitBits);

    // ---- march results (the values of a ray that never steps) --------------------------------
    float3 inscatter = 0.0f, trans = 1.0f;
    float3 splitInscatter = 0.0f, splitTrans = 1.0f;
    bool splitDone = false;
    float maxScatter = 0.0f;
    float wSum = 0.0f, wT = 0.0f;
    float3 wWind = 0.0f;
    float tFrontier = tStart;
    float groundHit = 0.0f;
    float tEnd = tStart, tLast = 0.0f;
    float stepCount = 0.0f;

    const float4 r65 = row(cbFrame, 65u);
    const float transFloor = r65.z;
    const uint froxelLit = RES_B(384u), froxelTrans = RES_B(352u);

    const float4 r161 = row(cbFrame, 161u);

    if (tStart <= tMax && transFloor < 1.0f) {
        // ---- per-pixel constants of the march ------------------------------------------------
        const float invLen = rsqrt(dirSq);
        const float3 view = zmul(invLen, dir);
        const float3 sunDir = row(cbFrame, 73u).xyz;
        const float4 r126 = row(cbFrame, 126u);
        const float4 r160 = row(cbFrame, 160u);
        const float2 phaseTint = row(cbFrame, 71u).xy;
        const float2 r178 = row(cbFrame, 178u).xy;
        const float3 r153 = row(cbFrame, 153u).xyz;
        const float mieG = row(cbAtmo, 6u).w;
        const float tileNear = _TEX(_T2fs, RES_A(1728u)).read(tile, 0u).y;
        _T2fs texPhaseLut = _TEX(_T2fs, RES_A(1088u));

        const float cosSun = med3(dot3(sunDir, view), -1.0f, 1.0f);
        const bool towardSun = (0.0f < cosSun);
        const float minus2cos = -0.0f - (cosSun + cosSun);

        // acos(|cos|) by polynomial, and its supplement
        const float ac = fabs(cosSun);
        const float acRoot = sqrt(1.0f - ac);
        const float acPoly = fma(ac, fma(ac, fma(ac, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        const float angle = acRoot * acPoly, angleSup = fma(-0.0f - acRoot, acPoly, 3.1415927f);

        // phase functions toward the sun
        const float g1 = r160.x, g1sq = g1 * g1, mieGsq = mieG * mieG;
        const float gA = exp2(-0.61882097f - (3.1837249f * (1.0f / (3.91029f + r126.w))));
        const float gB = exp2(-0.1429086f * (1.0f / (-1.67154f + r126.w)));
        const float gAsq = gA * gA, gBsq = gB * gB;
        const float cos2p1 = fma(cosSun, cosSun, 1.0f);
        const float rayleighPhase = 0.059683103f * cos2p1;
        const float lobeK = exp2(5.229611f - (11.964097f * (1.0f / (5.52825f + r126.w))));
        const float hgAir = zmul(1.0f - g1sq, 1.0f / exp2(1.5f * log2(fma(g1, minus2cos, 1.0f + g1sq))));
        const float hgA = zmul(0.07957747f * (1.0f - gAsq), 1.0f / exp2(1.5f * log2(fma(minus2cos, gA, 1.0f + gAsq))));
        const float hgB = zmul(0.07957747f * (1.0f - gBsq), 1.0f / exp2(1.5f * log2(fma(minus2cos, gB, 1.0f + gBsq))));
        const float miePhase = zmul(zmul(0.119366206f * (1.0f - mieGsq), 1.0f / (2.0f + mieGsq)) * cos2p1,
                                    1.0f / exp2(1.5f * log2(fma(mieG, minus2cos, 1.0f + mieGsq))));
        const float airPhase = r160.y * (0.07957747f * hgAir);
        const float cloudPhase = fma(exp2(-0.96067333f - (0.8642969f * (1.0f / (-0.641583f + r126.w)))),
                                     fma(hgA * fma(cosSun * cosSun, lobeK, 1.0f),
                                         1.0f / (1.0f + ((1.0f + (gAsq + gAsq)) * (0.33333334f * lobeK))), -0.0f - hgB),
                                     hgB);
        const float lutV = sat(1.9098593f * (-0.5235988f + (!(-0.0f >= cosSun) ? angleSup : angle)));
        const float3 phaseLut = (towardSun ? phaseTint.x : phaseTint.y)
            * texPhaseLut.sample(smp[0].s, float2(towardSun ? 0.4375f : 0.5625f, sat(2.864789f * (!(ac >= 0.0f) ? angleSup : angle))), level(0.0f)).xyz;

        // froxel depth range of the light lists
        const float2 lightRange = row(cbLights, 1u).xy;
        const float lightNear = lightRange.x;
        const float invLightDepth = 1.0f / (med3(tileNear, ld1(cbView, 52u), lightRange.y) - lightNear);

        const float3 noiseOffs = r126.xyz;

        float t = tStart;
        float dt = 0.1f;
        float density = r145.y;
        float tPrev = 0.0f;
        uint steps = 0u;

        for (uint guard = 0u;;) {
            dt = fmin(dt, fmax(0.01f, tMax - t));
            const float tJ = fma(dt, jitter, t);
            const float ts = fmin(tJ, tMax);
            const float3 p = fma(float3(ts), dir, origin);                    // camera-relative
            const float3 wp = cam + p;
            const float3 pkRaw = float3(0.001f * p.x, 0.001f * p.y, fma(0.001f, p.z, planetR));
            const float domeDist = len3(float3(p.x - domeXY.x, p.y - domeXY.y, domeR + p.z));
            const float pkLen = len3(pkRaw);
            const float hN = sat(((domeDist - domeR) - cloudBase) * cloudInvThick);    // 0..1 through the cloud shell

            // keep the atmosphere lookup position above the ground
            float3 pk = pkRaw;
            if ((0.05f + planetR) >= pkLen) {
                float alt = pkLen - planetR;
                float r = planetR + med3(alt, 0.05f, row(cbAtmo, 5u).x - planetR);
                pk = float3(zmul(r, zmul(pkRaw.x, 1.0f / pkLen)), zmul(r, zmul(pkRaw.y, 1.0f / pkLen)), zmul(r, zmul(pkRaw.z, 1.0f / pkLen)));
            }

            // ---- air: the precomputed atmosphere froxels ------------------------------------
            const float3 fuvw = float3(uv, sqrt(as_type<float>(r128.w) * ts));
            const float3 aRayleigh = _TEX(_T3fs, RES_A(2784u)).sample(smp[1].s, fuvw, level(0.0f)).xyz;
            const float3 aMie = _TEX(_T3fs, RES_A(1280u)).sample(smp[1].s, fuvw, level(0.0f)).xyz;
            const float3 aScatter = _TEX(_T3fs, RES_A(2560u)).sample(smp[1].s, fuvw, level(0.0f)).xyz;
            const float3 aExt = _TEX(_T3fs, RES_A(2944u)).sample(smp[1].s, fuvw, level(0.0f)).xyz;
            const float3 aMulti = _TEX(_T3fs, RES_A(2656u)).sample(smp[1].s, fuvw, level(0.0f)).xyz;

            const float4 r11 = row(cbAtmo, 11u);
            const float2 r12 = row(cbAtmo, 12u).xy;
            const float3 r14 = row(cbAtmo, 14u).xyz;
            const float sunUp = dot3(sunDir, pk);
            const float planetShadow = fmax((0.0f < sunUp) ? 1.0f : 0.0f, sat((1.0f - planetR) + len3(fma(float3(-0.0f - sunUp), sunDir, pk))));

            float haze;
            {
                float hz = sat(r14.x * ts);
                float q = r11.w * (r11.z - hz);
                if (r11.z > hz) haze = zmul(r11.z * hz, 1.0f / (q + hz));
                else            haze = fma((1.0f - r11.z) * (-1.0f + hz), 1.0f / ((1.000001f - hz) - q), 1.0f);
            }
            const float airDensity = (0.0001f * fma(r11.y + -1.0f, sat(haze), 1.0f))
                                   * fma(r12.y - r12.x, sat(fma(domeDist, r14.y, r14.z)), r12.x);
            const float4 r162 = row(cbFrame, 162u);
            const float2 r72 = row(cbFrame, 72u).xy;
            const float3 airSun = (r162.xyz * fma((aMie * miePhase) + (aRayleigh * rayleighPhase), float3(planetShadow), aMulti)) * airDensity;

            Medium m;
            m.sigAir = airDensity * aScatter;
            m.ext = airDensity * aExt;
            m.sigCloud = 0.0f;
            m.sigLocal = 0.0f;
            m.glow = 0.0f;
            const float airMax = max3(m.sigAir);
            float scatterMax = airMax;
            float cloud = 0.0f;                    // cloud density at the sample
            float3 wind = 0.0f;
            float windW = 0.0f;

            // ---- clouds ---------------------------------------------------------------------
            if (0.0f < hN && r178.x > hN) {
                float mapScale = row(cbFrame, 63u).x;
                float4 weather = _TEX(_T3fs, RES_A(832u)).sample(smp[2].s, float3(fma(mapScale, p.x, 0.5f), fma(mapScale, p.y, 0.5f), hN), level(0.0f));
                float cov = 0.0f;
                if (0.0f < weather.y || 0.0f < weather.x || 0.0f < weather.z || 0.0f < weather.w) {
                    _T3fs texNoise = _TEX(_T3fs, RES_A(768u));
                    float4 r164 = row(cbFrame, 164u);
                    float camDist = len3(wp);
                    float4 lw = sat(32.0f * hN) * weather;
                    float warpFade = sat(fma(camDist, r164.x, r164.y));
                    float2 warp = 0.0f;
                    if (0.0f < warpFade) {
                        float2 n = texNoise.sample(smp[3].s, fma(float3(r164.z), p, noiseOffs), level(0.0f)).xy;
                        float4 r163 = row(cbFrame, 163u);
                        float amp = fma(r163.z, lw.z, fma(r163.w, lw.w, fma(r163.x, lw.x, r163.y * lw.y)));
                        amp = zmul(zmul(amp, 1.0f / ((lw.x + lw.y) + (lw.z + lw.w))), warpFade);
                        warp = (-0.5f + n) * amp;
                    }
                    float3 q = float3(warp.x + p.x, warp.y + p.y, warp.x + p.z);
                    float2 nA = texNoise.sample(smp[4].s, fma(float3(noiseFreq.y), q, row(cbFrame, 124u).xyz), level(0.0f)).xy;
                    float2 nB = texNoise.sample(smp[4].s, fma(float3(noiseFreq.x), q, row(cbFrame, 123u).xyz), level(0.0f)).xy;
                    float2 nC = 0.5f;
                    if (camDist < fabs(as_type<float>(r128.y)))
                        nC = texNoise.sample(smp[4].s, fma(float3(noiseFreq.z), q, row(cbFrame, 125u).xyz), level(0.0f)).xy;
                    nA = fma(nA, 2.0f, -1.0f);
                    nB = fma(nB, 2.0f, -1.0f);
                    nC = fma(nC, 2.0f, -1.0f);
                    for (uint l = 0u; l < 4u; ++l)
                        if (0.0f < lw[l]) cov = fmax(cov, cloudLayer(cbFrame, 186u + 7u * l, lw[l], hN, nA, nB, nC));
                }
                cloud = sat(cov);
                float3 r59 = row(cbFrame, 59u).xyz;
                m.sigCloud = row(cbFrame, 53u).xyz * cloud;
                float cmax = max3(m.sigCloud);
                windW = len3(r59 * cmax);
                wind = windW * (-0.0f - row(cbFrame, 122u).xyz);
                m.ext = fma(r59, float3(cloud), m.ext);
                m.glow = row(cbFrame, 41u).xyz * cmax;
                scatterMax = cmax + airMax;
            }

            // ---- ground fog below the fog ceiling -------------------------------------------
            float above = 1.0f;                    // 0 under the terrain height field
            float fogMax = 0.0f;
            float2 fogNoise = 0.0f;                // amplitude, bias of the detail noise
            float hit = groundHit;
            if (ld1(cbMisc, 1756u) > p.z) {
                float4 r164 = row(cbFrame, 164u);
                float warpAmp = row(cbFrame, 123u).w * sat(fma(ts, r164.x, r164.y));
                float2 warp = 0.0f;
                if (0.0f < warpAmp)
                    warp = (-0.5f + _TEX(_T3fs, RES_A(768u)).sample(smp[3].s, fma(float3(row(cbFrame, 165u).z), p, row(cbFrame, 127u).xyz), level(0.0f)).xy) * warpAmp;
                float z = warp.x + p.z;
                float2 hs = row(cbFrame, 33u).xy, ho = row(cbFrame, 34u).xy;
                float3 h = _TEX(_T2fs, RES_A(800u)).sample(smp[5].s, float2(fma(hs.x, warp.x + p.x, ho.x), fma(warp.y + p.y, -0.0f - hs.y, 1.0f - ho.y)), level(0.0f)).xyz;
                float fog = sat(zmul(h.x - z, 1.0f / (1e-7f + row(cbFrame, 167u).w))) * h.z;
                above = (p.z < (h.y - row(cbFrame, 179u).x)) ? 0.0f : 1.0f;
                if (ld1(cbView, 56u) < t) hit = (0.0f < h.y && z < h.y) ? 1.0f : 0.0f;
                if (0.0f < fog) {
                    m.sigLocal = row(cbFrame, 51u).xyz * fog;
                    fogMax = max3(m.sigLocal);
                    m.ext = fma(row(cbFrame, 57u).xyz, float3(fog), m.ext);
                    m.glow = fma(row(cbFrame, 39u).xyz, float3(fogMax), m.glow);
                    fogNoise = row(cbFrame, 45u).yx * fogMax;
                }
            }

            const float4 r31 = row(cbFrame, 31u), r32 = row(cbFrame, 32u);
            m.weight = fogMax + scatterMax;
            m.shadowW = m.weight;
            m.phaseG = fma(r72.y, fogMax, r72.x * airMax);
            m.noiseAmp = fogNoise.x;
            m.noiseBias = fogNoise.y;
            m.noiseScale = r32.w * fogMax;
            m.lightTint = 0.0f;

            // ---- local lights: the union of the wave's froxel light bits --------------------
            const float lightDepth = sat(zmul(ts - lightNear, invLightDepth));
            if (1.0000001f > lightDepth) {
                _T3fs texLightBits = _TEX(_T3fs, RES_A(1856u));
                _Tbfr texLightColor = _TEX(_Tbfr, RES_A(160u));
                const uint slice = uint(32.0f * lightDepth) * 6u;
                const uint words = simd_or(as_type<uint>(texLightBits.read(uint3(tile, 5u + slice), 0u).x));
                if (words != 0u) {
                    const uint lastWord = 31u - clz(words);
                    for (uint word = ctz(words); word <= lastWord; ++word) {
                        uint bits = simd_or(as_type<uint>(texLightBits.read(uint3(tile, word + slice), 0u).x));
                        while (bits != 0u) {
                            const uint bit = ctz(bits);
                            bits ^= 1u << bit;
                            const uint li = bit + (word << 5u);
                            const uint rec = li * 9u + 2u;
                            const float3 colLocal = texLightColor.read(uint(li << 1u)).xyz;
                            const float3 colExt = texLightColor.read(uint((li << 1u) | 1u)).xyz;
                            const uint4 L0 = rowu(cbLightRec, rec), L1 = rowu(cbLightRec, rec + 1u), L2 = rowu(cbLightRec, rec + 2u);
                            const uint packC = ldu(cbLightRec, (rec + 3u) * 16u + 12u);
                            const uint packD = ldu(cbLightRec, (rec + 4u) * 16u + 12u);
                            const float4 M0 = row(cbLightRec, rec + 5u), M1 = row(cbLightRec, rec + 6u), M2 = row(cbLightRec, rec + 7u), M3 = row(cbLightRec, rec + 8u);

                            // into the light's (possibly projective) shape space
                            const float3 dl = wp - as_type<float3>(L0.xyz);
                            const float3 lp = float3(fma(M2.x, dl.z, fma(M1.x, dl.y, M0.x * dl.x)),
                                                     fma(M2.y, dl.z, fma(M1.y, dl.y, M0.y * dl.x)),
                                                     fma(M2.z, dl.z, fma(M1.z, dl.y, M0.z * dl.x)));
                            const float persp = M3.z;
                            const float perspSafe = (persp < 0.0f || persp > 0.0f) ? persp : 1e-4f;
                            const float qb = fma(-0.0f - persp, lp.y, fma(M3.y, lp.z, 1.0f));
                            const float sy = zmul(sqrt(fma(perspSafe, 4.0f * lp.y, qb * qb)) - qb, 1.0f / (perspSafe + perspSafe));
                            const float sz = zmul(lp.z, 1.0f / fma(sy, persp, 1.0f));
                            const float sx = zmul(lp.x, 1.0f / fma(M3.x, sz, fma(sy, M3.w, 1.0f)));
                            float3 d;
                            if (((L1.w >> 2u) & 1u) != 1u) d = float3(sqrt(fma(sx, sx, fma(sz, sz, sy * sy))));
                            else                           d = fabs(float3(sx, sy, sz));       // box falloff
                            const float fx = sat(exp2(zmul(h16(L0.w >> 16u), log2(sat(fma(M0.w, -0.0f - d.x, M0.w))))));
                            const float fy = sat(exp2(zmul(h16(L0.w), log2(sat(fma(M1.w, -0.0f - d.y, M1.w))))));
                            const float fz = sat(exp2(zmul(h16(L1.w >> 16u), log2(sat(fma(M2.w, -0.0f - d.z, M2.w))))));
                            const float atten = float(packD & 255u) * (((0.003921569f * fx) * fy) * fz);

                            // optional volume texture modulation
                            float lit = atten;
                            const float volBias = h16(L1.y), volScale = h16(L1.y >> 16u);
                            if (!(0.0f == volBias || 10000.0f <= volScale)) {
                                float3 vuvw = float3(fma(h16(L2.x >> 16u), sx, h16(L2.x)),
                                                     fma(h16(L2.w >> 16u), sy, h16(L2.y >> 16u)),
                                                     fma(h16(L2.w), sz, h16(L2.y)));
                                float v = sat(fma(_TEX(_T3fs, RES_A(1376u)).sample(smp[4].s, vuvw, level(0.0f)).x, volScale, volBias));
                                lit = sat(zmul(rcpAbsInf(v), (-1.0f + atten) + v));
                            }
                            const float3 cLocal = colLocal * lit, cExt = colExt * lit;
                            const float cMax = max3(cLocal);
                            // (zero-wins kept on the packed half parameters: a half can hold an infinity)
                            const float nShadowW = zmul(h16(L1.x), cMax);
                            const float nPhaseG = zmul(h16(L1.z >> 16u), cMax);
                            const float nGlowY = (0.003921569f * float((L1.z >> 8u) & 255u)) * cMax;
                            const float nGlowX = (0.003921569f * float(L1.z & 255u)) * cMax;
                            const float nNoiseAmp = zmul(h16(packC), cMax), nNoiseBias = zmul(h16(packC >> 16u), cMax), nNoiseScale = zmul(h16(L2.z), cMax);
                            const float tintLo = 0.032258064f * float((L1.w >> 3u) & 31u), tintHi = 0.032258064f * float((L1.w >> 8u) & 31u);

                            if ((L1.w & 3u) == 0u) {
                                // additive light
                                m.ext += cExt;
                                m.sigLocal += cLocal;
                                m.weight = cMax + m.weight;
                                m.shadowW += nShadowW;
                                m.phaseG += nPhaseG;
                                m.glow.y += nGlowY;
                                m.glow.x += nGlowX;
                                m.noiseAmp += nNoiseAmp;
                                m.noiseBias += nNoiseBias;
                                m.noiseScale += nNoiseScale;
                            } else {
                                // a volume that replaces what is there by its strength
                                const float keep = 1.0f - atten;
                                m.ext += (cExt - m.ext) * atten;
                                m.sigLocal += (cLocal - m.sigLocal) * atten;
                                const float nWeight = ((cMax - m.weight) * atten) + m.weight;
                                m.shadowW += zmul(nShadowW - m.shadowW, atten);
                                m.phaseG += zmul(nPhaseG - m.phaseG, atten);
                                m.glow.y += (nGlowY - m.glow.y) * atten;
                                m.glow.x += (nGlowX - m.glow.x) * atten;
                                m.noiseAmp += zmul(nNoiseAmp - m.noiseAmp, atten);
                                m.noiseBias += zmul(nNoiseBias - m.noiseBias, atten);
                                m.noiseScale += zmul(nNoiseScale - m.noiseScale, atten);
                                m.weight = nWeight;
                                m.sigAir = keep * m.sigAir;
                                m.sigCloud = keep * m.sigCloud;
                                m.glow.z = keep * m.glow.z;
                            }
                            m.lightTint = fma(fma(tintHi, m.lightTint - tintLo, tintLo - m.lightTint), atten, m.lightTint);
                        }
                    }
                }
            }

            // normalise the weighted sums. 1/weight is infinite for a denormal weight (and a packed half can be
            // infinite), so every product with a normalised value below keeps the zero-wins form (xsm-kdiff,
            // seed 4096: 0 x an infinite shadowW must be 0, not NaN)
            float shadowW = 1.0f;
            if (0.0f < m.weight) {
                const float inv = 1.0f / m.weight;
                m.phaseG = zmul(inv, m.phaseG);
                shadowW = zmul(inv, m.shadowW);
                m.noiseScale = zmul(inv, m.noiseScale);
                m.noiseBias = zmul(inv, m.noiseBias);
                m.noiseAmp = zmul(inv, m.noiseAmp);
                m.glow = zmul(inv, m.glow);
            }

            // ---- detail noise erodes the fog and the lights' scatter, fading out with distance
            const float noiseFar = sat(fma(r31.x, t, r31.y));
            if (1.0f > noiseFar && (0.0f < m.noiseBias || 0.0f > m.noiseBias) && (0.0f < m.noiseAmp || 0.0f > m.noiseAmp)) {
                const float4 r30 = row(cbFrame, 30u);
                const float3 q = float3(r30.z * p.x, r30.z * p.y, r30.w * p.z);
                const uint i3 = as_type<uint>(r31.z) * 3u;
                float3 offA, offB;
                for (uint k = 0u; k < 3u; ++k) {
                    offA[k] = as_type<float>(g0((((i3 + k) << 2u) + 16u) >> 2u));
                    offB[k] = as_type<float>(g0((((i3 + 3u + k) << 2u) + 16u) >> 2u));
                }
                const float3 drift = zmul(m.noiseScale, r32.xyz);
                _T3fs texDetail = _TEX(_T3fs, RES_A(1376u));
                const float nA = texDetail.sample(smp[4].s, fma(offA, float3(m.noiseScale), fma(q, 4.0f, -0.0f - zmul(r31.w, drift))), level(0.0f)).x;
                const float nB = texDetail.sample(smp[4].s, fma(offB, float3(m.noiseScale), fma(q, 4.0f, -0.0f - zmul(r31.w + -1.0f, drift))), level(0.0f)).x;
                const float x = sat(zmul(fma(r31.w, nB - nA, nA - m.noiseBias), 1.0f / m.noiseAmp));
                const float xx = x * x, k = (-2.0f * x) + 3.0f;
                const float fade = fma(fma(-0.0f - xx, k, 1.0f), noiseFar, xx * k);
                m.ext = fade * m.ext;
                m.sigLocal = fade * m.sigLocal;
            }

            // ---- cloud shadow map ------------------------------------------------------------
            const float4 r33 = row(cbShadow, 33u), r34 = row(cbShadow, 34u), r35 = row(cbShadow, 35u);
            const float3 csm = float3(r33.w + fma(r33.z, wp.z, fma(r33.y, wp.y, r33.x * wp.x)),
                                      r34.w + fma(r34.z, wp.z, fma(r34.y, wp.y, r34.x * wp.x)),
                                      r35.w + fma(r35.z, wp.z, fma(r35.y, wp.y, r35.x * wp.x)));
            const float2 csmN = fabs(fma(csm.xy, 2.0f, -1.0f));
            float csmEdge = 1.0f;
            float3 csmTex = 0.0f;
            if (!(csmN.x > 1.0f || csmN.y > 1.0f)) {
                csmTex = _TEX(_T2fs, RES_A(2048u)).sample(smp[0].s, csm.xy, level(1.0f)).xyz;
                csmEdge = sat(10.0f * (-0.9f + fmax(csmN.x, csmN.y)));
            }
            const float4 r68 = row(cbFrame, 68u);
            const float csmRaw = r68.y + exp2(-1.442695f * fmin(csmTex.z, fmax(0.0f, fma(csmTex.y, csm.z, -0.0f - csmTex.x))));
            const float csmLit = sat(csmRaw);
            const float csmDark = sat(1.0f - csmRaw) * csmEdge;
            const float cloudShadow = fma(r68.z - csmLit, csmEdge, csmLit);
            const float4 r185 = row(cbFrame, 185u);
            const float baseShadow = zmul(sat(fma(t, r185.z, r185.w)), shadowW);
            const bool noSun = (ldu(cbShadow, 3u * 16u + 12u) == 0u);

            // ---- sun shadow cascades ---------------------------------------------------------
            float3 sunVis = 1.0f;                  // what the cloud lighting sees
            float3 sunLit = baseShadow;            // what the air and the lights' scatter see
            if (!noSun) {
                sunLit = shadowW;
                if (r160.z > tJ) {
                    const float3 m0 = row(cbShadow, 0u).xyz, m1 = row(cbShadow, 1u).xyz, m2 = row(cbShadow, 2u).xyz;
                    ShadowCascades sc;
                    for (uint k = 0u; k < 4u; ++k) {
                        sc.scale[k] = row(cbShadow, 9u + k).xyz;
                        sc.offset[k] = row(cbShadow, 13u + k).xyz;
                    }
                    const float bias = row(cbShadow, 23u).z;
                    sc.limit = 0.5f - (bias + bias);
                    sc.depthFade = (ldu(cbShadow, 28u * 16u + 4u) != 0u);
                    sc.firstAlt = (ldu(cbMisc, 1324u) == 1065353216u);

                    // more shadow taps along the step when looking across the sun, fewer far away
                    const float cosS = dot3(view, -0.0f - ld3(cbScene, 272u));
                    const float across = sat((0.31830987f * (-0.0f - fma(fma(cosS * cosS, -0.698131f, -0.872664f), cosS, 1.5707964f))) + 1.0f);
                    const float tapsMax = r178.y + -2.0f;
                    const float taps = fmax(1.0f, rint(fma(fma(-0.0f - across, tapsMax, -1.0f), sat(0.071428575f * (-16.0f + t)), fma(across, tapsMax, 2.0f))));

                    const CascadePick here = pickCascade(sc, toLight(m0, m1, m2, wp));
                    _Td2fs texShadow = _TEX(_Td2fs, RES_A(640u));
                    _T2fs texShadowTintDepth = _TEX(_T2fs, RES_A(1600u)), texShadowTint = _TEX(_T2fs, RES_A(1344u));
                    if (1.0f < taps) {
                        const float invTaps = 1.0f / taps;
                        const float3 lsA = toLight(m0, m1, m2, cam + fma(float3(t), dir, origin));
                        const float3 lsB = toLight(m0, m1, m2, cam + fma(float3(dt + t), dir, origin));
                        const float3 dls = lsB - lsA;
                        const float lastNum = (-1.0f + jitter) + taps;
                        const float3 ls0 = fma(float3(jitter * invTaps), dls, lsA);
                        const CascadePick first = pickCascade(sc, ls0);
                        const CascadePick last = pickCascade(sc, fma(float3(lastNum * invTaps), dls, lsA));
                        if (cascadeValid(first)) {
                            float3 tint = 1.0f;
                            if (texShadowTintDepth.sample(smp[6].s, here.uvz.xy, level(0.0f)).x < here.uvz.z)
                                tint = texShadowTint.sample(smp[0].s, here.uvz.xy, level(0.0f)).xyz;
                            const float inner = -1.0f + taps;
                            float acc = texShadow.sample_compare(smp[7].s, first.uvz.xy, first.uvz.z, level(0));
                            if (1.0f < inner) {
                                const float invInner = 1.0f / inner;
                                const bool sameCascade = (first.idx == last.idx);
                                const float3 dStep = dls * ((lastNum - jitter) * invTaps);
                                uint tapGuard = 0u;
                                for (float i = 1.0f;;) {
                                    const float f = i * invInner;
                                    float3 uvz;
                                    if (sameCascade) {
                                        // both ends in one cascade: interpolate in the atlas
                                        uvz = float3(fma(f, last.uvz.x - first.uvz.x, first.uvz.x),
                                                     fma(0.25f * (last.vRaw - first.vRaw), f, first.uvz.y),
                                                     fma(f, last.uvz.z - first.uvz.z, first.uvz.z));
                                    } else {
                                        uvz = pickCascade(sc, fma(float3(f), dStep, ls0)).uvz;
                                    }
                                    acc = texShadow.sample_compare(smp[7].s, uvz.xy, uvz.z, level(0)) + acc;
                                    i = 1.0f + i;
                                    if (i >= inner) break;
                                    if (++tapGuard >= 4096u) return;
                                }
                            }
                            acc = texShadow.sample_compare(smp[7].s, last.uvz.xy, last.uvz.z, level(0)) + acc;
                            sunVis = (acc * invTaps) * tint;
                        } else {
                            sunVis = shadowW;
                        }
                    } else if (cascadeValid(here)) {
                        const float2 range = _TEX(_T2fs, RES_A(2144u)).sample(smp[6].s, here.uvz.xy, level(0.0f)).xy;
                        sunVis = 0.0f;
                        if (here.uvz.z <= range.y) {
                            float3 tint = 1.0f;
                            if (texShadowTintDepth.sample(smp[6].s, here.uvz.xy, level(0.0f)).x < here.uvz.z)
                                tint = texShadowTint.sample(smp[0].s, here.uvz.xy, level(0.0f)).xyz;
                            if (here.uvz.z >= range.x)
                                tint = texShadow.sample_compare(smp[7].s, here.uvz.xy, here.uvz.z, level(0)) * tint;
                            sunVis = tint;
                        }
                    } else {
                        sunVis = shadowW;
                    }
                    sunLit = sunVis;
                }
            }
            const float3 sun = fma(float3(r160.w), sunLit - baseShadow, float3(baseShadow));

            // ---- sky and sun light at the sample ---------------------------------------------
            const float exposure = ld1(cbExposure, 8u);
            const float3 skyMap = ld3(cbFog, 1996u);
            const float2 skyUV = float2(fma(skyMap.z, wp.x, skyMap.x), fma(skyMap.z, wp.y, skyMap.y));
            const float3 skyTop = _TEX(_T2afs, RES_A(992u)).sample(smp[0].s, skyUV, uint(rint(0.0f)), level(0.0f)).xyz;
            const float3 skyLow = _TEX(_T2afs, RES_A(1152u)).sample(smp[0].s, skyUV, uint(rint(0.0f)), level(0.0f)).xyz;
            const float4 skyK = ld4(cbSky, 144u);
            const float3 sunRamp = _TEX(_T1fs, RES_A(2848u)).sample(smp[0].s, exp2(0.25f * log2(0.000125f * p.z))).xyz;
            const float4 r69 = row(cbFrame, 69u);
            const float3 tintL = fma(ld3(cbScene, 328u) + -1.0f, float3(m.lightTint), 1.0f);
            const float3 amb = fma(exposure * (0.88622755f * (skyTop - skyLow)), float3(sat(row(cbFrame, 134u).w * p.z)), exposure * (0.88622755f * skyLow));
            const float3 ambS = zmul(shadowW, amb);
            const float2 fogDepth = ld2(cbFog, 1024u);
            const float fogSlice = zmul(fogDepth.x, log2(fma(fogDepth.y, tJ, 1.0f)));
            const float3 sunCol = (r69.xyz * tintL) * sunRamp;
            float3 ambF = ambS;
            if (1.0f > fogSlice) {
                // inside the lit fog volume: blend toward its irradiance
                const float e0 = ld1(cbExposure, 0u);
                const float w = fogSlice - (1.0f / float(ldu(cbFog, 1012u)));
                const float3 gi = fmax(0.0f, 0.88622755f * _TEX(_T3fs, RES_A(2528u)).sample(smp[0].s, float3(uv, fmax(0.0f, w)), level(0.0f)).xyz);
                ambF = fma(fma(float3(-0.0f - e0), gi, amb), float3(sat(19.999996f * (-0.95f + fogSlice))), e0 * gi);
                ambF = zmul(shadowW, ambF);
            }
            const bool inCloud = (0.0f < cloud);
            const float3 ambAbove = zmul(r161.z * above, ambF);
            const float3 ambAir = zmul(r162.w, ambAbove);
            float3 cloudAmb = 0.0f;
            if (inCloud) {
                float mapScale = row(cbFrame, 63u).x;
                cloudAmb = exposure * _TEX(_T3fs, RES_A(3104u)).sample(smp[2].s, float3(fma(mapScale, p.x, 0.5f), fma(mapScale, p.y, 0.5f), hN), level(0.0f)).xyz;
            }

            // phase of the local scatter: a Henyey-Greenstein lobe plus the glow lookup
            const float4 r148 = row(cbFrame, 148u);
            const float gg = zmul(sat(fma(r148.z, max3(m.sigLocal), -1.0f) * -2.0f), m.phaseG);
            const float hgLocal = 0.07957747f * zmul(fma(-0.0f - gg, gg, 1.0f), 1.0f / exp2(1.5f * log2(fma(minus2cos, gg, fma(gg, gg, 1.0f)))));
            float3 glowPhase = 0.0f;
            if (0.0f < m.glow.x)
                glowPhase = zmul(m.glow.x, texPhaseLut.sample(smp[0].s, float2(0.3125f * m.glow.y, lutV), level(0.0f)).xyz);
            if (0.0f < m.glow.z)
                glowPhase = fma(zmul(m.glow.z, phaseLut), float3(sat(1.25f * hN)), glowPhase);
            const float csHalf = sat((cloudShadow + -0.5f) * 2.0f);
            const float3 localSun = zmul(zmul(ld1(cbSky, 240u), zmul(zmul(cloudShadow, sun), sunCol)), fma(float3(csHalf), glowPhase, float3(hgLocal)));
            const float3 airSunK = zmul(skyK.xyz, zmul(len3(ambS), zmul(zmul(above * airPhase, sun), tintL)));
            const float3 airSunCS = zmul(fma(0.5f, 1.0f - cloudShadow, cloudShadow), airSunK);

            // ---- cloud lighting: march toward the sun through the cloud shell ----------------
            float3 cloudLit = 0.0f;
            if (inCloud) {
                const int n = int(fmax(4.0f, (8.0f * sat((0.0002f * (-0.0f - tJ)) + 1.0f)) * sqrt(max3(trans))));
                float3 tr = 1.0f;
                if (0 < n) {
                    const float3 toSun = row(cbFrame, 74u).xyz;
                    const float invN = 1.0f / float(n);
                    float prev = 0.0f;
                    uint sunGuard = 0u;
                    for (int i = 0;;) {
                        const float f = (0.5f + float(i)) * invN;
                        const float dist = 500.0f * (f * f);
                        const float3 sp = fma(toSun, float3(dist), p);
                        const float h = sat(((len3(float3(sp.x - domeXY.x, sp.y - domeXY.y, domeR + sp.z)) - domeR) - cloudBase) * cloudInvThick);
                        float3 sig = 0.0f;
                        if (0.0f < h && 1.0f > h) {
                            float mapScale = row(cbFrame, 63u).x;
                            float4 weather = _TEX(_T3fs, RES_A(832u)).sample(smp[2].s, float3(fma(mapScale, sp.x, 0.5f), fma(mapScale, sp.y, 0.5f), h), level(0.0f));
                            float cov = 0.0f;
                            if (0.0f < weather.y || 0.0f < weather.x || 0.0f < weather.z || 0.0f < weather.w) {
                                _T3fs texNoise = _TEX(_T3fs, RES_A(768u));
                                float2 nB = fma(texNoise.sample(smp[4].s, fma(float3(noiseFreq.x), sp, row(cbFrame, 123u).xyz), level(2.0f)).xy, 2.0f, -1.0f);
                                float2 nA = fma(texNoise.sample(smp[4].s, fma(float3(noiseFreq.y), sp, row(cbFrame, 124u).xyz), level(2.0f)).xy, 2.0f, -1.0f);
                                float4 lw = sat(32.0f * h) * weather;
                                for (uint l = 0u; l < 4u; ++l)
                                    if (0.0f < lw[l]) cov = fmax(cov, cloudLayerLit(cbFrame, 186u + 7u * l, lw[l], h, nA, nB));
                            }
                            sig = row(cbFrame, 59u).xyz * sat(cov);
                        }
                        tr = exp2((-1.442695f * (dist - prev)) * sig) * tr;
                        if (0.0f == tr.x || 0.0f == tr.y || 0.0f == tr.z) break;
                        if (++i >= n) break;
                        if (++sunGuard >= 4096u) return;
                        prev = dist;
                    }
                }
                const float3 c = -0.01f + tr;
                const float csK = sat(1.1111112f * ((-0.1f + csmLit) + csmDark));
                const float3 a = sat(1.010101f * c);
                const float3 soft = fma(float3(0.5f), sat(((-0.0f - c) * 1.010101f) + 1.0f), a);
                const float cloudMax = max3(m.sigCloud);
                const float3 r130 = row(cbFrame, 130u).xyz, r131 = row(cbFrame, 131u).xyz;
                const float3 q = fma(float3(fabs(r69.w)), fma(float3(csK), sunVis, float3(-1.0f)), float3(1.0f));
                const float3 phase = fma(0.31830987f, sat(fma(cloudMax, r130.y, r131.y)), sat(fma(cloudMax, r130.x, r131.x)) * cloudPhase) + zmul(csHalf, glowPhase);
                cloudLit = fma(sat(fma(cloudMax, r130.z, r131.z)) * cloudAmb,
                               fma(float3(0.75f), fma(-0.0f - q, a, float3(1.0f)), zmul(q, a)),
                               fma(zmul((skyK.w * sunCol) * a, phase), zmul(csK, sunVis), zmul(soft, airSunK)));
            }

            // ---- emissive ground haze --------------------------------------------------------
            float3 hazeGlow;
            {
                const float4 r137 = row(cbFrame, 137u), r139 = row(cbFrame, 139u), r140 = row(cbFrame, 140u), r141 = row(cbFrame, 141u);
                const float lod = fmax(0.0f, r148.w + (1.0f + log2(zmul(p.z, 1.0f / row(cbFrame, 138u).z))));
                const float3 e = _TEX(_T2fs, RES_A(2112u)).sample(smp[5].s, float2(fma(r139.z, p.x, r139.x), fma(r139.w, p.y, r139.y)), level(lod)).xyz;
                const float heightK = exp2(zmul(r137.w, log2(sat(1.0f - fma(r137.z, p.z, r137.y)))));
                const float distK = fma(r140.w - r140.z, sat(fma(len3(wp), r140.x, r140.y)), r140.z);
                float radial = 1.0f;
                if (!(r141.z == -1.0f)) {
                    const float dx = p.x - r141.x, dy = p.y - r141.y;
                    const float x = sat(zmul(fma(r141.z, sqrt(fma(dx, dx, dy * dy)), -0.0f - r141.w), 1.0f / (1.0f - r141.w)));
                    radial = fma(x * x, (-2.0f * x) + 3.0f, 0.0001f);
                }
                hazeGlow = ((heightK * fma(row(cbFrame, 136u).xyz, e, row(cbFrame, 180u).yzw)) * distK) * radial;
            }

            // ---- in-scatter of the sample ----------------------------------------------------
            const float3 airL = zmul(sat(1.3333334f * (-0.25f + cloudShadow)), zmul(airSun, sun));
            const float airCap = ld1(cbMisc, 1224u);
            const float3 airC = float3(med3(airL.x, 0.0f, airCap), med3(airL.y, 0.0f, airCap), med3(airL.z, 0.0f, airCap));
            const float sunW = noSun ? shadowW : 1.0f;
            const float3 L = fma(airC * above, float3(sunW),
                                 fma(fma(fma(float3(sunW), hazeGlow, localSun), float3(above), ambAbove + airSunCS), m.sigLocal,
                                     fma(fma(hazeGlow * above, float3(sunW), ambAir), m.sigAir, zmul(cloudLit, m.sigCloud))));
            const float3 scatter = (m.sigCloud + m.sigAir) + m.sigLocal;
            const float3 extc = fmax(1e-6f, m.ext);
            const float tNext = dt + t;

            // the part of the step in front of the split distance, kept aside
            if (t < splitT && splitT < tNext) {
                const float3 e = exp2((-1.442695f * (splitT - t)) * m.ext);
                splitDone = true;
                splitInscatter = fma(zmul(1.0f - e, L) * (1.0f / extc), trans, inscatter);
                splitTrans = e * trans;
            }

            // ---- integrate the step ----------------------------------------------------------
            const float3 e = exp2((-1.442695f * dt) * m.ext);
            const float3 seg = zmul(1.0f - e, L) * (1.0f / extc);     // zero-wins: an empty step adds nothing, whatever L is
            inscatter = fma(seg, trans, inscatter);
            trans = e * trans;
            const float w = fmax(1e-12f, max3(seg));
            wT = fma(w, t, wT);
            wSum = w + wSum;
            wWind = fma((0.0f < windW) ? zmul(1.0f / windW, wind) : float3(0.0f), float3(w), wWind);
            tFrontier = fma(sq(sq(trans.x)), t - tFrontier, tFrontier);
            stepCount = stepCount + 1.0f;

            // next step length from the density map, until the far range
            const float farFrac = sat(zmul(tNext, 1.0f / r65.w));
            float nextStep = dt;
            if (1.0f > farFrac) {
                const float4 r154 = row(cbFrame, 154u);
                const uint4 r155 = rowu(cbFrame, 155u);
                const float3 gridSize = float3(r155.xyz);
                const float slice = zmul(r154.w, log2(fma(r154.z, tNext, 1.0f)));
                const float dMap = _TEX(_T3fs, RES_A(1120u)).sample(smp[0].s, float3(uv, slice), level(0.0f)).x;
                const uint3 cell = uint3(int3(fmin(-1.0f + gridSize, floor(gridSize * float3(uv, slice)))));
                const float reach = _TEX(_T3fs, RES_A(1696u)).read(cell, 0u).x;
                const float coarse = fma(sat(r154.y * (-1.0f + exp2(r154.x * tNext))), fma(fma(farFrac, r153.y + -1.0f, 1.0f), r153.x, -0.1f), 0.1f);
                const float cellNear = fma(-1.0f + exp2(as_type<float>(r155.w) * (row(cbFrame, 156u).z * float(int(cell.z)))), -0.0f - row(cbFrame, 157u).x, tNext);
                const float d = sat(fma(-0.0f - sat(1.0f - density), farFrac, dMap));
                nextStep = fmin(fma(r153.z + -1.0f, d, 1.0f) * coarse, fma(0.1f, 1.0f - max3(trans), 1.0f) * (reach - fmax(0.0f, cellNear)));
                density = fmax(0.0f, density - d);
            }

            // the froxel column's slices this step covers
            if (writesFroxels) {
                const float invFar = 1.0f / ld1(cbFog, 576u);
                const float2 fz = ld2(cbFog, 592u);
                const float k = 68.0f * fz.x;
                const int s0 = int(zmul(k, log2(fma(sat(zmul(tPrev, invFar)), fz.y, 1.0f))));
                const int s1 = int(zmul(k, log2(fma(sat(zmul(tNext, invFar)), fz.y, 1.0f))));
                if (s0 < s1) {
                    uint sliceGuard = 0u;
                    for (uint s = uint(s0);;) {
                        _TEX(_T3fw, froxelLit).write(float4(inscatter, 0.0f), uint3(froxel, s));
                        _TEX(_T3fw, froxelTrans).write(float4(trans, 1.0f), uint3(froxel, s));
                        if (++s == uint(s1)) break;
                        if (++sliceGuard >= 4096u) return;
                    }
                }
            }

            // ---- carry on? -------------------------------------------------------------------
            ++steps;
            if (!(tNext > tileFar)) maxScatter = fmax(maxScatter, max3(scatter));
            groundHit = hit;
            tEnd = tNext;
            tLast = tNext;
            if (tNext > tMax) break;
            if (0.0f < hit || 0.0f > hit) break;
            if (int(steps) > 9999) break;
            if (transFloor >= trans.x && transFloor >= trans.y && transFloor >= trans.z) break;
            if (++guard >= 4096u) return;          // the translated function's loop cap: leaves without the 2D writes
            t = tNext;
            tPrev = tNext;
            dt = fmax(0.1f, nextStep);
        }
    }

    // ---- the rest of the froxel column, behind the last step -------------------------------------
    if (writesFroxels) {
        const float invFar = 1.0f / ld1(cbFog, 576u);
        const float2 fz = ld2(cbFog, 592u);
        const float k = 68.0f * fz.x;
        const int s0 = int(zmul(k, log2(fma(sat(zmul(tLast, invFar)), fz.y, 1.0f))));
        if (68 > s0) {
            const int sMax = int(zmul(k, log2(fma(sat(zmul(tMax, invFar)), fz.y, 1.0f))));
            uint sliceGuard = 0u;
            for (uint s = uint(s0);;) {
                _TEX(_T3fw, froxelLit).write(float4(inscatter, 0.0f), uint3(froxel, s));
                _TEX(_T3fw, froxelTrans).write(float4(trans, (int(s) > sMax) ? 0.0f : 1.0f), uint3(froxel, s));
                if (++s == 68u) break;
                if (++sliceGuard >= 4096u) return;
            }
        }
    }

    // ---- per-pixel outputs -----------------------------------------------------------------------
    // transmittance rescaled so the march's cut-off reads as zero
    const float invRange = rcpAbsInf(1.0f - transFloor);
    float3 behind = sat(zmul(invRange, trans - transFloor));
    const float3 splitBehind = sat(zmul(invRange, splitTrans - transFloor));

    // a ray that ended on the height field takes the ground's light and is opaque
    float3 lit = inscatter;
    float wAll = wSum, wTAll = wT, tSurface = tFrontier;
    if (0.0f < groundHit && ld1(cbView, 56u) < tEnd) {
        const float2 gOff = ld2(cbMisc, 1772u), gScale = ld2(cbMisc, 1760u);
        const float3 ground = ld1(cbExposure, 8u) * _TEX(_T2fs, RES_A(608u)).sample(smp[0].s,
            float2(fma(gScale.x, fma(tEnd, dir.x, origin.x), gOff.x), fma(gScale.y, fma(tEnd, dir.y, origin.y), gOff.y)), level(0.0f)).xyz;
        const float gMax = max3(ground);
        lit = fma(ground * behind, float3(fmax(0.05f, sat(fma(tEnd, r161.x, r161.y)))), inscatter);
        behind = 0.0f;
        wAll = gMax + wSum;
        wTAll = fma(gMax, tEnd, wT);
        tSurface = tEnd;
    }
    const bool useSplit = !splitOn || splitDone;
    const float3 frontLit = useSplit ? splitInscatter : lit;
    const float3 frontBehind = useSplit ? splitBehind : behind;

    // a representative distance, for reprojection
    const float tMean = (0.0f < wAll) ? zmul(wTAll, 1.0f / wAll) : wTAll;
    const float tFallback = (tSurface > tStart) ? fmin(tSurface, sceneT) : sceneT;
    const float tRep = (0.0f < wAll || 0.0f > wAll) ? tMean : tFallback;
    const float3 windMean = (0.0f < wSum) ? zmul(1.0f / wSum, wWind) : float3(0.0f);
    const float3 prevPos = cam + (fma(float3(tRep), dir, origin) + windMean);
    const float4 c0 = row(cbCamera, 26u), c1 = row(cbCamera, 27u), c2 = row(cbCamera, 28u), c3 = row(cbCamera, 29u);
    const float clipX = c3.x + fma(c2.x, prevPos.z, fma(c1.x, prevPos.y, c0.x * prevPos.x));
    const float clipY = c3.y + fma(c2.y, prevPos.z, fma(c1.y, prevPos.y, c0.y * prevPos.x));
    const float invClipW = 1.0f / (c3.w + fma(c2.w, prevPos.z, fma(c1.w, prevPos.y, c0.w * prevPos.x)));

    float3 behindOut = behind;
    if ((r145.w + r145.w) > sceneT) behindOut = zmul(fmax(0.05f, sat(fma(sceneT, r161.x, r161.y))), behind);
    const float outExposure = ld1(cbExposure, 4u);
    // (the output multiplies keep the console's zero-wins form: they decide the sign of a written zero)
    const float3 litOut = zmul(outExposure, lit);

    _TEX(_T2fw, RES_B(512u)).write(float4(litOut, 0.0f), px);
    _TEX(_T2fw, RES_B(448u)).write(float4(zmul(outExposure, frontLit), 0.0f), px);
    _TEX(_T2fw, RES_B(320u)).write(float4(behindOut, 0.0f), px);
    _TEX(_T2fw, RES_B(288u)).write(float4(zmul(fmax(0.05f, sat(fma(splitT, r161.x, r161.y))), frontBehind), 0.0f), px);
    _TEX(_T2fw, RES_B(480u)).write(float4(fma(0.5f, zmul(clipX, invClipW), 0.5f - uv.x), fma(-0.5f, zmul(clipY, invClipW), 0.5f - uv.y),
                                          tMean, zmul(wAll, 1.0f / fmax(1.0f, stepCount))), px);
    {
        _T2fw tex = _TEX(_T2fw, RES_B(576u));
        tex.fence();
        float4 old = tex.read(px, 0u);
        tex.write(float4(fmax(1e-6f, maxScatter), old.yzw), px);
    }
    {
        _T2fw tex = _TEX(_T2fw, RES_B(416u));
        tex.fence();
        float4 old = tex.read(px, 0u);
        tex.write(float4(fma(old.x, max3(behindOut), fma(0.0721f, litOut.z, fma(0.2125f, litOut.x, zmul(0.7154f, litOut.y)))), old.yzw), px);
    }
    _TEX(_T2fw, RES_B(544u)).write(float4(0.0f), px);
#undef RES_A
#undef RES_B
}

// Dwords of each constant buffer the kernel loads at constant offsets (the last one + 1).
static inline bool holds(constant _Buf *b, uint dwords) { return (uint(b->meta) >> 2) >= dwords; }

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint tblA = _ab.ud[4], tblB = _ab.ud[5];
    const bool allHeld =
        holds(_BUF((tblA + 3232u) >> 5u), 856u) &&   // frame: rows 0..213
        holds(_BUF((tblA + 3168u) >> 5u), 60u) &&    // atmosphere: rows 0..14
        holds(_BUF((tblA + 3200u) >> 5u), 8u) &&     // lights: rows 0, 1 (the records are checked one by one)
        holds(_BUF((tblA + 256u) >> 5u), 502u) &&    // fog: up to 1996 + 8
        holds(_BUF((tblA + 288u) >> 5u), 445u) &&    // misc: up to 1772 + 4
        holds(_BUF((tblA + 192u) >> 5u), 3u) &&      // exposures: 0, 4, 8
        holds(_BUF((tblA + 352u) >> 5u), 61u) &&     // sky: up to 240
        holds(_BUF((tblB + 64u) >> 5u), 19u) &&      // view: up to 68 + 4
        holds(_BUF((tblB + 640u) >> 5u), 120u) &&    // camera: rows 0..29
        holds(_BUF((tblB + 608u) >> 5u), 144u) &&    // sun shadow: rows 0..35
        holds(_BUF((tblB + 0u) >> 5u), 85u);         // scene: up to 328 + 8
#ifdef GC3_FORCE_CHECKED      // test builds only (-DGC3_FORCE_CHECKED): run the checked form on any data
    gather<CBC>(_gid, _flat, _lane, _rh, _sh, _ab);
    return;
#endif
    if (allHeld) gather<CBF>(_gid, _flat, _lane, _rh, _sh, _ab);
    else         gather<CBC>(_gid, _flat, _lane, _rh, _sh, _ab);
}
