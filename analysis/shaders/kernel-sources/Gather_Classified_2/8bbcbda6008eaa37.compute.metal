// CS_Gather_Classified_2 (8bbcbda6008eaa37), hand-written.
// Volumetric gather: one view ray per classified pixel of an 8x4 tile, marched through
// atmosphere, four noise-shaped cloud layers and ground fog, lit by the sun (cascaded
// shadow maps, cloud self-shadow march), sky ambient and local emission. Leaves seven 2D
// targets for the pixel and fills its froxel column in two 3D targets.
// Interface (main0, heaps, _AB, slots) is the translator's; see Gather_Classified_2.md.
#include <metal_stdlib>
using namespace metal;
// Products and sums stay separate operations unless written as fma(), as in the translated
// function (the compiler would otherwise fuse a*b+c written in one expression).
#pragma clang fp contract(off)
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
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
constant uint _g0[70] = {0u, 2u, 1u, 3u, 0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u, 0u, 0u, 0u, 1056964608u, 1056964608u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 0u, 1056964608u, 1056964608u, 1056964608u, 1056964608u, 1056964608u, 0u, 0u, 0u, 3212902400u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u};

// ---- small helpers ---------------------------------------------------------------
// Heap slot of a resource: (table base in bits + bit offset) / 32.
#define SL(base, off) (((base) + (off)) >> 5u)
#define BUFP(base, off) cbOf<B>(_BUF(SL(base, off)))
// Loop cap the translated function carries on every loop: past 4096 turns it leaves
// main0 without the final writes. Kept so both functions stop at the same place.
#define GUARD(n) if (++(n) >= 4096u) return

// Every buffer load behaves as the translator's checked load (_ldc, against the view's length in
// the heap entry): the game builds the translated function with checked accesses, so a load past a
// view's end (a light index beyond the light buffer, a short or null view) reads zero there and
// never touches the memory behind the view. Two view types, one body: CBC loads checked (a select
// at every load, which also keeps the compiler from hoisting loads out of the march); CBF loads
// plain. main0 runs the plain form only after testing that every view holds every constant offset
// the kernel loads (then no checked load of them could leave its view), else the checked form
// throughout. Loads whose offset comes from data are checked in both. No buffer is stored to.
struct CBC { device uchar *p; uint n; };
struct CBF { device uchar *p; uint n; };
template <typename B> static inline B cbOf(constant _Buf *b) { return B{b->p, uint(b->meta) >> 2}; }
static inline uint ldu(CBC b, uint o) { uint i = o >> 2; device uint *q = (i < b.n) ? reinterpret_cast<device uint *>(b.p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline uint ldu(CBF b, uint o) { return *reinterpret_cast<device uint *>(b.p + o); }
static inline float ldf(CBF b, uint o) { return *reinterpret_cast<device float *>(b.p + o); }
static inline float2 ldf2(CBF b, uint o) { return float2(*reinterpret_cast<device packed_float2 *>(b.p + o)); }
static inline float3 ldf3(CBF b, uint o) { return float3(*reinterpret_cast<device packed_float3 *>(b.p + o)); }
static inline float4 ldf4(CBF b, uint o) { return float4(*reinterpret_cast<device packed_float4 *>(b.p + o)); }
static inline uint4 rowu(CBF b, uint i) { return uint4(*reinterpret_cast<device packed_uint4 *>(b.p + i * 16u)); }
static inline float ldf(CBC b, uint o) { return as_type<float>(ldu(b, o)); }
static inline float2 ldf2(CBC b, uint o) { return as_type<float2>(uint2(ldu(b, o), ldu(b, o + 4u))); }
static inline float3 ldf3(CBC b, uint o) { return as_type<float3>(uint3(ldu(b, o), ldu(b, o + 4u), ldu(b, o + 8u))); }
static inline float4 ldf4(CBC b, uint o) { return as_type<float4>(uint4(ldu(b, o), ldu(b, o + 4u), ldu(b, o + 8u), ldu(b, o + 12u))); }
static inline uint4 rowu(CBC b, uint i) { return as_type<uint4>(ldf4(b, i * 16u)); }
template <typename B> static inline float4 rowf(B b, uint i) { return ldf4(b, i * 16u); }

// Console saturate: NaN goes to 0 (fmax drops the NaN), so not saturate()/clamp().
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline float3 sat(float3 x) { return fmin(fmax(x, 0.0f), 1.0f); }
// Console zero-wins multiply, kept only where an operand can be infinite (see the .md).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
// Non-zero as the console tests it (false for NaN).
static inline bool nz(float x) { return 0.0f < x || 0.0f > x; }
static inline float max3(float3 v) { return fmax(fmax(v.x, v.y), v.z); }
// The console's dot product order: y*y first, then x, then z, fused.
static inline float dotc(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)); }
static inline float len3(float3 v) { return sqrt(dotc(v, v)); }
// The same with x first (matrix rows).
static inline float dotr(float3 a, float3 b) { return fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)); }
static inline float sumsq(float3 v) { return v.z * v.z + (v.y * v.y + v.x * v.x); }
// Console clamp(x, lo, hi) as its min/max pair behaves when hi < lo or an input is NaN.
static inline float clampc(float x, float lo, float hi) {
    float a = fmin(x, lo);
    return (isnan(x) || isnan(hi)) ? fmin(a, hi) : fmax(a, fmin(fmax(x, lo), hi));
}
static inline float pow15(float x) { return exp2(1.5f * log2(x)); }
static inline float smooth01(float s) { return (s * s) * (-2.0f * s + 3.0f); }

// ---- sun shadow cascades -----------------------------------------------------------
struct ShadowK {
    float3 scale[4];
    float3 offset[4];
    float edge;      // a point is inside a cascade when its distance is below this
    bool zTest;      // also test the depth range of the cascade
    bool c0on;       // cascade 0 enabled
};
struct Casc {
    float3 c[4];     // the point in each cascade's space
    float d[4];      // its distance from each cascade's centre (Chebyshev)
    uint ci;         // first cascade that holds it (3 when none)
    float3 sel;      // c[ci]
    float yRaw;      // atlas row before the 1/4 scale
    float2 uv;       // atlas coordinate
};
static inline float cascDist(float3 c, bool zTest) {
    float m = fmax(fabs(c.x), fabs(c.y));
    if (zTest) m = fmax(5.0000005f * fmax(0.0f, -0.4f + fabs(-0.5f + c.z)), m);
    return m;
}
static inline Casc pickCascade(const ShadowK k, float3 p) {
    Casc r;
    uint mask = 8u;
    for (uint i = 0u; i < 4u; ++i) {
        r.c[i] = fma(k.scale[i], p, k.offset[i]);
        r.d[i] = cascDist(r.c[i], k.zTest);
    }
    if (k.edge > r.d[0] && k.c0on) mask |= 1u;
    if (k.edge > r.d[1]) mask |= 2u;
    if (k.edge > r.d[2]) mask |= 4u;
    r.ci = ctz(mask);
    r.sel = r.c[r.ci];
    r.yRaw = (0.5f + float(int(r.ci))) + r.sel.y;
    r.uv = float2(0.5f + r.sel.x, 0.25f * r.yRaw);
    return r;
}

// ---- cloud layers ------------------------------------------------------------------
// Each of the four layers has five constant rows from `base`: r0,r1 profile at the bottom
// and top of the slab (xyz noise amplitudes, w coverage gain), r2 (x weight gain, zw height
// ramp), r3,r4 noise mix (x and y of each octave; w shape bias ends). Row 149 is the
// shared erosion curve.
template <typename B> static inline float cloudLayer(B C, uint base, float w, float h,
                               float2 n0, float2 n1, float2 n2) {
    float4 r0 = rowf(C, base), r1 = rowf(C, base + 1u), r2 = rowf(C, base + 2u);
    float4 r3 = rowf(C, base + 3u), r4 = rowf(C, base + 4u), er = rowf(C, 149u);
    float4 prof = fma(r1 - r0, sat(fma(h, r2.w, r2.z)), r0);
    float shape = fma(r4.y, n1.y, r3.y * n1.x) * prof.y;
    shape = fma(fma(r4.x, n0.y, r3.x * n0.x), prof.x, shape);
    shape = fma(fma(r4.z, n2.y, r3.z * n2.x), prof.z, shape);
    shape = fma(r4.w - r3.w, w, r3.w) + shape;
    float d = fmax(0.0f, (prof.w * sat(r2.x * w)) * shape);
    return fma(er.w - er.z, sat(fma(fabs(w - d), er.y, er.x)), er.z) * d;
}
// The cheaper form the self-shadow march uses: two octaves at mip 2, layer gain `gain`.
template <typename B> static inline float cloudLayerLow(B C, uint base, float gain, float w, float h,
                                  float2 n0, float2 n1) {
    float4 r0 = rowf(C, base), r1 = rowf(C, base + 1u), r2 = rowf(C, base + 2u);
    float4 r3 = rowf(C, base + 3u), r4 = rowf(C, base + 4u), er = rowf(C, 149u);
    float4 prof = fma(r1 - r0, sat(fma(h, r2.w, r2.z)), r0);
    float shape = fma(fma(r4.y, n1.y, r3.y * n1.x), prof.y, fma(r4.w - r3.w, w, r3.w));
    shape = fma(fma(r4.x, n0.y, r3.x * n0.x), prof.x, shape);
    float d = fmax(0.0f, (prof.w * sat(r2.x * w)) * shape);
    return fma(er.w - er.z, sat(fma(fabs(fma(-d, gain, w)), er.y, er.x)), er.z) * (gain * d);
}

template <typename B> static inline void gather(uint3 _lid, uint3 _gid, constant uchar *_rh, constant uchar *_sh, constant _AB &_ab)
{
    const uint rb = _ab.ud[4];      // table of read resources
    const uint wb = _ab.ud[5];      // table of per-pass resources and outputs
    const B C = BUFP(rb, 3232u);       // volumetrics constants, 16-byte rows
    const B atm = BUFP(rb, 3168u);     // atmosphere constants (km)
    const B frame = BUFP(rb, 288u);
    const B fogc = BUFP(rb, 256u);
    const B expo = BUFP(rb, 192u);
    const B view = BUFP(wb, 64u);
    const B cam = BUFP(wb, 640u);
    const B shd = BUFP(wb, 608u);
    const sampler sLin = _ab.ss[0].s;

    // ---- which pixel: tile list entry, then the pixel inside the 8x4 tile ----
    const uint4 tiles = rowu(C, 151u);
    const uint tile = as_type<uint>(_TEX(_Tbfr, SL(wb, 32u)).read(uint(((tiles.x * tiles.y) << 1u) + _gid.x)).x);
    const uint2 pix = uint2(((tile << 3u) & 2040u) + _lid.x, (((tile >> 8u) & 255u) << 2u) + _lid.y);
    _T2fs clsTex = _TEX(_T2fs, SL(wb, 160u));
    const float4 cls = clsTex.read(pix, 0u);
    const float depth = cls.y;

    // The froxel column is 3x3 pixels; the pixel with the farthest depth fills it.
    const uint2 frox = pix / 3u;
    float blockDepth = 0.0f;
    for (uint j = 0u; j < 3u; ++j)
        for (uint i = 0u; i < 3u; ++i)
            blockDepth = fmax(blockDepth, clsTex.read(frox * 3u + uint2(i, j), 0u).y);
    const bool fillsFroxel = depth == blockDepth;

    // Class 0..3 picks which of the 2x2 full-resolution samples this pixel stands for.
    const uint kind = uint(cls.x);
    const uint sx = (pix.x << 1u) | uint(kind == 1u || kind == 2u);
    const uint sy = (pix.y << 1u) | uint(kind == 2u || kind == 3u);
    const float2 uv = rowf(C, 27u).xy * (0.5f + float2(float(sx), float(sy)));

    // ---- ray start: behind near geometry where the coarse mask says there is some ----
    float tStart = 0.0f;
    {
        const float2 ms = ldf2(view, 68u);
        const uint mx = uint(ms.x * uv.x), my = uint(ms.y * uv.y);
        const uint2 mlast = uint2(ldu(frame, 900u), ldu(frame, 904u)) - 1u;
        const float word = _TEX(_T2fs, SL(rb, 2272u)).read(uint2(min(mlast.x, mx), min(mlast.y, my >> 4u)), 0u).x;
        if ((as_type<uint>(word) & (1u << (my & 15u))) != 0u) {
            const float4 g = _TEX(_T2fs, SL(wb, 128u)).gather(sLin, uv, int2(0), component::x);
            const float zmin = fmin(fmin(fmin(g.x, g.y), g.z), g.w);
            if (0.0f < zmin) {
                const float2 k = ldf2(view, 8u);
                tStart = fmax(0.0f, zmul(k.x, 1.0f / ((k.y + 1.0f) - zmin)));   // zero-wins kept: 1/0
            }
        }
    }

    // ---- view ray ----
    const float ndcX = fma(uv.x, 2.0f, -1.0f), ndcY = fma(uv.y, -2.0f, 1.0f);
    const float3 rx = ldf3(view, 16u), ry = ldf3(view, 28u), rz = ldf3(view, 40u);
    const float3 dir = float3(fma(rx.x, ndcX, fma(ndcY, rx.y, rx.z)),
                              fma(ry.x, ndcX, fma(ndcY, ry.y, ry.z)),
                              fma(rz.x, ndcX, fma(ndcY, rz.y, rz.z)));
    const float len2 = dotc(dir, dir);
    const float3 negCam = rowf(cam, 12u).xyz;
    const float3 org = 0.0f - negCam;
    const float4 fogK = ldf4(fogc, 592u);       // xy froxel depth curve, zw planet centre
    const float4 slab = rowf(C, 62u);           // x cloud slab bottom, y top, z 1/thickness
    const float4 c145 = rowf(C, 145u);          // y step budget, z planet radius, w near range
    const float4 planet = rowf(atm, 2u);        // x radius (km), yzw centre

    // ---- ray end: top of the cloud slab, the ground, the scene depth ----
    float tEnd;
    {
        const float3 oc = float3(org.x - fogK.z, org.y - fogK.w, c145.z + org.z);
        const float b = dotc(oc, dir) * 2.0f;
        const float rTop = slab.y + c145.z;
        const float disc = fma(b, b, -((sumsq(oc) - rTop * rTop) * (4.0f * len2)));
        float t0 = -1.0f, t1 = -1.0f;
        if (len2 != 0.0f && !(0.0f > disc)) {
            const float s = sqrt(disc), inv = 1.0f / (len2 + len2);
            t0 = (-b - s) * inv;
            t1 = (s - b) * inv;
        }
        const float3 pk = float3(0.001f * org.x - planet.y, 0.001f * org.y - planet.z,
                                 planet.x + (0.001f * org.z - planet.w));
        const float bg = dotc(pk, dir) * 2.0f;
        const float discG = fma(bg, bg, -((sumsq(pk) - planet.x * planet.x) * (4.0f * len2)));
        float gNear = -1000.0f, gFar = -1000.0f;
        if (len2 != 0.0f && !(0.0f > discG)) {
            const float s = sqrt(discG), inv = 1.0f / (len2 + len2);
            gFar = 1000.0f * ((s - bg) * inv);
            gNear = 1000.0f * ((-bg - s) * inv);
        }
        if (0.0f < gNear && 0.0f < gFar && ldf(view, 56u) < depth)
            tEnd = fmin(fmin(depth, gNear), gFar);
        else
            tEnd = (0.0f < t1 || 0.0f < t0) ? fmin(depth, fmax(t0, t1)) : 0.0f;
    }
    const float4 c128 = rowf(C, 128u);          // y far noise range, z max distance, w froxel w scale
    const float tMax = fmin(c128.z, tEnd);

    // ---- per-pixel jitter: blue noise plus a 4-frame sequence ----
    float jitter;
    {
        const uint fi = uint(int(rowf(C, 75u).x)) & 0x3fffffffu;
        const float n = _TEX(_T2afs, SL(rb, 2400u)).read(uint2(sx & 63u, sy & 63u), 0u, 0u).x;
        jitter = fract(0.25f * float(int(_g0[min(fi, 69u)])) + n);
        if (jitter >= 1.0f) jitter = 0.99999994f;
    }
    const float2 sceneScale = rowf(BUFP(rb, 3200u), 0u).zw;
    const float sceneT = _TEX(_T2fs, SL(wb, 192u)).read(uint2(uint(sceneScale.x * uv.x), uint(sceneScale.y * uv.y)), 0u).x;

    // Distance of the opaque surface in front of which a second result is kept (NaN: none).
    const uint flags = rowu(C, 150u).w;
    float tOpaque = as_type<float>(0xffffffffu);
    bool splitAtOpaque = false;
    if ((flags & 512u) != 0u) {
        tOpaque = _TEX(_T2fs, SL(wb, 256u)).read(pix, 0u).x;
        splitAtOpaque = as_type<uint>(tOpaque) != 0xffffffffu;
    }

    const float4 c65 = rowf(C, 65u);            // z transmittance cut-off, w step-control range
    const float cutoff = c65.z;

    // ---- march state (and the result when the march is skipped) ----
    float3 S = float3(0.0f);            // in-scattered light
    float3 T = float3(1.0f);            // transmittance
    float3 snapS = float3(0.0f);        // S and T at the opaque surface
    float3 snapT = float3(1.0f);
    bool snapTaken = false;
    float maxSigma = 0.0f;
    float wSum = 0.0f, wtSum = 0.0f;    // scatter-weighted mean distance
    float w2Sum = 0.0f;
    float3 offAcc = float3(0.0f);       // scatter-weighted cloud motion offset
    float tTrans = tStart;              // transmittance-weighted distance
    float hitFog = 0.0f;                // set when the ray went under the fog height field
    float tReached = tStart;
    float tFroxel = 0.0f;
    float steps = 0.0f;

    _T3fw scatVol = _TEX(_T3fw, SL(wb, 384u));
    _T3fw transVol = _TEX(_T3fw, SL(wb, 352u));
    const float sliceK = 68.0f * fogK.x;
    const float invFroxFar = 1.0f / ldf(fogc, 576u);

    if (tStart <= tMax && cutoff < 1.0f) {
        // ---------------- per-ray setup ----------------
        const float3 ndir = zmul(dir, rsqrt(len2));                 // zero-wins kept: rsqrt(0)
        const float4 c71 = rowf(C, 71u);
        const float3 sun = rowf(C, 73u).xyz;
        const float4 c126 = rowf(C, 126u);       // xyz noise offset, w phase parameter
        const float4 c153 = rowf(C, 153u);
        const float4 c160 = rowf(C, 160u);       // x fog g, y fog phase gain, z shadow range, w shadow strength
        const float4 c178 = rowf(C, 178u);       // x slab fraction limit, y max shadow taps
        const float4 c162 = rowf(C, 162u);
        const float4 c72 = rowf(C, 72u);
        const float4 c161 = rowf(C, 161u);
        const float4 c148 = rowf(C, 148u);
        const float4 c69 = rowf(C, 69u);
        const float3 noiseScale = rowf(C, 150u).xyz;
        const float gMie = rowf(atm, 6u).w;
        const float expo8 = ldf(expo, 8u);
        _T2fs phaseLut = _TEX(_T2fs, SL(rb, 1088u));

        const float cosSun = fmin(fmax(dotc(sun, ndir), -1.0f), 1.0f);    // NaN goes to -1, as the console clamp
        const float m2c = -0.0f - (cosSun + cosSun);
        const float onePlusCos2 = fma(cosSun, cosSun, 1.0f);
        // acos(|c|), polynomial form
        const float ac = fabs(cosSun);
        const float acRoot = sqrt(1.0f - ac);
        const float acPoly = fma(ac, fma(ac, fma(ac, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        const float acosAbs = acRoot * acPoly;
        const float sunAngle = (cosSun > 0.0f) ? fma(-acRoot, acPoly, 3.1415927f) : acosAbs;
        const float lutRow = sat(1.9098593f * (-0.5235988f + sunAngle));
        const float3 lutCol = ((cosSun > 0.0f) ? c71.x : c71.y) *
            phaseLut.sample(sLin, float2((cosSun > 0.0f) ? 0.4375f : 0.5625f, sat(2.864789f * acosAbs)), level(0.0f)).xyz;

        // Cloud phase: two Henyey-Greenstein lobes whose g come from c126.w, blended.
        const float gA = exp2(-0.1429086f * (1.0f / (-1.67154f + c126.w))), gA2 = gA * gA;
        const float gB = exp2(-0.61882097f - 3.1837249f * (1.0f / (3.91029f + c126.w))), gB2 = gB * gB;
        const float kB = exp2(5.229611f - 11.964097f * (1.0f / (5.52825f + c126.w)));
        const float hgA = zmul(0.07957747f * (1.0f - gA2), 1.0f / pow15(fma(m2c, gA, 1.0f + gA2)));
        const float hgB = zmul(zmul(0.07957747f * (1.0f - gB2), 1.0f / pow15(fma(m2c, gB, 1.0f + gB2))),
                               fma(cosSun * cosSun, kB, 1.0f));
        const float lobeB = fma(hgB, 1.0f / (1.0f + (1.0f + (gB2 + gB2)) * (0.33333334f * kB)), -hgA);
        const float cloudPhase = fma(exp2(-0.96067333f - 0.8642969f * (1.0f / (-0.641583f + c126.w))), lobeB, hgA);
        // Ground-fog phase (g = c160.x), air: Rayleigh and Cornette-Shanks Mie.
        const float gF2 = c160.x * c160.x, gM2 = gMie * gMie;
        const float fogPhase = zmul(c160.y, 0.07957747f * zmul(1.0f - gF2, 1.0f / pow15(fma(c160.x, m2c, 1.0f + gF2))));
        const float rayPhase = 0.059683103f * onePlusCos2;
        const float miePhase = zmul(zmul(0.119366206f * (1.0f - gM2), 1.0f / (2.0f + gM2)) * onePlusCos2,
                                    1.0f / pow15(fma(gMie, m2c, 1.0f + gM2)));

        // Froxel volumes sampled every step
        _T3fs airRay = _TEX(_T3fs, SL(rb, 2784u)), airMie = _TEX(_T3fs, SL(rb, 1280u));
        _T3fs airScat = _TEX(_T3fs, SL(rb, 2560u)), airExt = _TEX(_T3fs, SL(rb, 2944u));
        _T3fs airMulti = _TEX(_T3fs, SL(rb, 2656u));
        _T3fs noise = _TEX(_T3fs, SL(rb, 768u));
        _T3fs layerMap = _TEX(_T3fs, SL(rb, 832u));
        const sampler sFrox = _ab.ss[1].s, sLayer = _ab.ss[2].s, sWarp = _ab.ss[3].s, sNoise = _ab.ss[4].s;
        const sampler sMap = _ab.ss[5].s, sPoint = _ab.ss[6].s, sShadow = _ab.ss[7].s;
        const float layerUv = rowf(C, 63u).x;

        float t = tStart;
        float stepLen = 0.1f;
        float budget = c145.y;
        float tPrev = 0.0f;
        int stepCount = 0;
        uint guard = 0u;

        while (true) {
            // ---------------- sample point ----------------
            const float dt = fmin(stepLen, fmax(0.01f, tMax - t));
            const float tJit = fma(dt, jitter, t);
            const float ts = fmin(tJit, tMax);
            const float tNext = dt + t;
            const float3 P = fma(float3(ts), dir, org);
            const float3 rel = negCam + P;                               // relative to the camera
            const float rPlanet = len3(float3(P.x - fogK.z, P.y - fogK.w, c145.z + P.z));
            const float hFrac = sat(((rPlanet - c145.z) - slab.x) * slab.z);   // height inside the cloud slab

            // ---------------- air (atmosphere froxels) ----------------
            float3 Pk = float3(0.001f * P.x, 0.001f * P.y, fma(0.001f, P.z, planet.x));
            {
                const float rKm = len3(Pk);
                if ((0.05f + planet.x) >= rKm) {
                    // keep the point at least 50 m above the ground sphere
                    const float h = clampc(rKm - planet.x, 0.05f, rowf(atm, 5u).x - planet.x);
                    Pk = zmul(zmul(Pk, 1.0f / rKm), planet.x + h);          // zero-wins kept: 1/rKm
                }
            }
            const float3 fuvw = float3(uv, sqrt(c128.w * ts));
            const float3 aRay = airRay.sample(sFrox, fuvw, level(0.0f)).xyz;
            const float3 aMie = airMie.sample(sFrox, fuvw, level(0.0f)).xyz;
            const float3 aScat = airScat.sample(sFrox, fuvw, level(0.0f)).xyz;
            const float3 aExt = airExt.sample(sFrox, fuvw, level(0.0f)).xyz;
            const float3 aMulti = airMulti.sample(sFrox, fuvw, level(0.0f)).xyz;
            // planet shadow on the air: lit when on the sun side or outside the shadow cylinder
            const float sunSide = dotc(sun, Pk);
            const float sunVis = fmax((0.0f < sunSide) ? 1.0f : 0.0f,
                                      sat((1.0f - planet.x) + len3(fma(float3(-sunSide), sun, Pk))));
            const float4 a11 = rowf(atm, 11u), a12 = rowf(atm, 12u), a14 = rowf(atm, 14u);
            float airFade;
            {
                // distance curve with a knee at a11.z
                const float d = sat(a14.x * ts);
                const float knee = a11.w * (a11.z - d);
                if (a11.z > d) airFade = zmul(a11.z * d, 1.0f / (knee + d));           // zero-wins kept: d = 0
                else airFade = fma((1.0f - a11.z) * (-1.0f + d), 1.0f / ((1.000001f - d) - knee), 1.0f);
            }
            const float airGain = (0.0001f * fma(a11.y + -1.0f, sat(airFade), 1.0f)) *
                                  fma(a12.y - a12.x, sat(fma(rPlanet, a14.y, a14.z)), a12.x);
            const float3 airScatter = airGain * aScat;
            const float3 airExtinct = airGain * aExt;
            const float3 airSun = (c162.xyz * fma(aMie * miePhase + aRay * rayPhase, float3(sunVis), aMulti)) * airGain;
            const float airMax = max3(airScatter);

            // ---------------- cloud slab ----------------
            float3 ext = airExtinct;            // extinction, all media
            float3 cloudScat = float3(0.0f);
            float3 cloudOff = float3(0.0f);     // motion offset direction * weight
            float cloudOffW = 0.0f;
            float3 aux = float3(0.0f);          // x,y phase-LUT terms, z haze-colour weight
            float mediaMax = airMax;
            float cloudD = 0.0f;
            if (0.0f < hFrac && c178.x > hFrac) {
                const float4 w4 = layerMap.sample(sLayer, float3(fma(layerUv, P.x, 0.5f), fma(layerUv, P.y, 0.5f), hFrac), level(0.0f));
                float dens = 0.0f;
                if (any(w4 > 0.0f)) {
                    const float4 c164 = rowf(C, 164u);
                    const float camDist = len3(rel);
                    const float4 wl = sat(32.0f * hFrac) * w4;
                    // near the camera the lookup position is warped by a low-frequency noise
                    float2 warp = float2(0.0f);
                    const float warpFade = sat(fma(camDist, c164.x, c164.y));
                    if (0.0f < warpFade) {
                        const float2 wn = noise.sample(sWarp, fma(float3(c164.z), P, c126.xyz), level(0.0f)).xy;
                        const float4 k = rowf(C, 163u);
                        const float amp = zmul(fma(k.z, wl.z, fma(k.w, wl.w, fma(k.x, wl.x, k.y * wl.y))),
                                               1.0f / ((wl.x + wl.y) + (wl.z + wl.w))) * warpFade;   // zero-wins kept: 1/sum
                        warp = (-0.5f + wn) * amp;
                    }
                    const float3 Q = P + warp.xyx;
                    const float2 n0 = fma(noise.sample(sNoise, fma(float3(noiseScale.x), Q, rowf(C, 123u).xyz), level(0.0f)).xy, float2(2.0f), float2(-1.0f));
                    const float2 n1 = fma(noise.sample(sNoise, fma(float3(noiseScale.y), Q, rowf(C, 124u).xyz), level(0.0f)).xy, float2(2.0f), float2(-1.0f));
                    float2 n2 = float2(0.0f);      // third octave only near the camera (0.5 * 2 - 1)
                    if (camDist < fabs(c128.y))
                        n2 = fma(noise.sample(sNoise, fma(float3(noiseScale.z), Q, rowf(C, 125u).xyz), level(0.0f)).xy, float2(2.0f), float2(-1.0f));
                    if (0.0f < wl.x) dens = fmax(dens, cloudLayer(C, 186u, wl.x, hFrac, n0, n1, n2));
                    if (0.0f < wl.y) dens = fmax(dens, cloudLayer(C, 193u, wl.y, hFrac, n0, n1, n2));
                    if (0.0f < wl.z) dens = fmax(dens, cloudLayer(C, 200u, wl.z, hFrac, n0, n1, n2));
                    if (0.0f < wl.w) dens = fmax(dens, cloudLayer(C, 207u, wl.w, hFrac, n0, n1, n2));
                }
                cloudD = sat(dens);
                const float3 cExt = rowf(C, 59u).xyz;
                cloudScat = rowf(C, 53u).xyz * cloudD;
                ext = fma(cExt, float3(cloudD), airExtinct);
                const float m = max3(cloudScat);
                aux = rowf(C, 41u).xyz * m;
                mediaMax = m + airMax;
                cloudOffW = len3(cExt * m);
                cloudOff = cloudOffW * (-0.0f - rowf(C, 122u).xyz);
            }

            // ---------------- ground fog under a height field ----------------
            float3 fogScat = float3(0.0f);
            float fogMax = 0.0f;
            float2 fogShape = float2(0.0f);
            float fogOpen = 1.0f;               // 0 where the point is under the height field's floor
            float hitFogNow = hitFog;
            if (ldf(frame, 1756u) > P.z) {
                float2 warp = float2(0.0f);
                const float warpAmp = rowf(C, 123u).w * sat(fma(ts, rowf(C, 164u).x, rowf(C, 164u).y));
                if (0.0f < warpAmp)
                    warp = (-0.5f + noise.sample(sWarp, fma(float3(rowf(C, 165u).z), P, rowf(C, 127u).xyz), level(0.0f)).xy) * warpAmp;
                const float zW = warp.x + P.z;
                const float4 c33 = rowf(C, 33u), c34 = rowf(C, 34u);
                const float3 hf = _TEX(_T2fs, SL(rb, 800u)).sample(sMap, float2(fma(c33.x, warp.x + P.x, c34.x),
                                         fma(warp.y + P.y, -0.0f - c33.y, 1.0f - c34.y)), level(0.0f)).xyz;
                fogOpen = (P.z < (hf.y - rowf(C, 179u).x)) ? 0.0f : 1.0f;
                const float fogD = sat(zmul(hf.x - zW, 1.0f / (1e-7f + rowf(C, 167u).w))) * hf.z;   // zero-wins kept: 1/x
                if (ldf(view, 56u) < t) hitFogNow = (0.0f < hf.y && zW < hf.y) ? 1.0f : 0.0f;
                if (0.0f < fogD) {
                    fogScat = rowf(C, 51u).xyz * fogD;
                    ext = fma(rowf(C, 57u).xyz, float3(fogD), ext);
                    fogMax = max3(fogScat);
                    aux = fma(rowf(C, 39u).xyz, float3(fogMax), aux);
                    fogShape = rowf(C, 45u).xy * fogMax;
                }
            }

            // Mix weights by the largest scattering of each medium.
            const float mSum = fogMax + mediaMax;
            float gMix = fma(c72.y, fogMax, c72.x * airMax);     // phase g of the mix
            float norm = 1.0f;
            const float4 c31 = rowf(C, 31u), c32 = rowf(C, 32u);
            float fogNoiseK = c32.w * fogMax;
            if (0.0f < mSum) {
                const float inv = 1.0f / mSum;
                gMix = inv * gMix;
                norm = inv * mSum;
                fogNoiseK = inv * fogNoiseK;
                fogShape = inv * fogShape;
                aux = inv * aux;
            }

            // Ground fog erosion by a moving noise, fading with distance.
            const float erodeFade = sat(fma(c31.x, t, c31.y));
            if (1.0f > erodeFade && nz(fogShape.x) && nz(fogShape.y)) {
                const float4 c30 = rowf(C, 30u);
                const float3 q = float3(c30.z * P.x, c30.z * P.y, c30.w * P.z);
                const uint o = as_type<uint>(c31.z) * 3u + 4u;
                float3 oA, oB;
                oA.x = as_type<float>(_g0[min((o + 0u) & 0x3fffffffu, 69u)]);
                oA.y = as_type<float>(_g0[min((o + 1u) & 0x3fffffffu, 69u)]);
                oA.z = as_type<float>(_g0[min((o + 2u) & 0x3fffffffu, 69u)]);
                oB.x = as_type<float>(_g0[min((o + 3u) & 0x3fffffffu, 69u)]);
                oB.y = as_type<float>(_g0[min((o + 4u) & 0x3fffffffu, 69u)]);
                oB.z = as_type<float>(_g0[min((o + 5u) & 0x3fffffffu, 69u)]);
                const float3 mv = c32.xyz * fogNoiseK;
                _T3fs erode = _TEX(_T3fs, SL(rb, 1376u));
                const float eA = erode.sample(sNoise, fma(oA, float3(fogNoiseK), fma(q, float3(4.0f), -(c31.w * mv))), level(0.0f)).x;
                const float eB = erode.sample(sNoise, fma(oB, float3(fogNoiseK), fma(q, float3(4.0f), -((c31.w + -1.0f) * mv))), level(0.0f)).x;
                const float s = sat(fma(c31.w, eB - eA, eA - fogShape.x) * (1.0f / fogShape.y));
                const float ss = smooth01(s);
                const float keep = fma(fma(-(s * s), -2.0f * s + 3.0f, 1.0f), erodeFade, ss);
                fogScat *= keep;
                ext *= keep;
            }

            // ---------------- far cloud shadow map (top-down) ----------------
            float farShadow, farLit, farOcc;
            {
                const float4 r0 = rowf(shd, 33u), r1 = rowf(shd, 34u), r2 = rowf(shd, 35u);
                const float2 p = float2(r0.w + dotr(r0.xyz, rel), r1.w + dotr(r1.xyz, rel));
                const float pz = r2.w + dotr(r2.xyz, rel);
                const float2 e = fabs(fma(p, float2(2.0f), float2(-1.0f)));
                float fade = 1.0f;
                float3 m = float3(0.0f);
                if (!(e.x > 1.0f || e.y > 1.0f)) {
                    m = _TEX(_T2fs, SL(rb, 2048u)).sample(sLin, p, level(1.0f)).xyz;
                    fade = sat(10.0f * (-0.9f + fmax(e.x, e.y)));
                }
                const float c68y = rowf(C, 68u).y;
                const float vis = c68y + exp2(-1.442695f * fmin(m.z, fmax(0.0f, fma(m.y, pz, -m.x))));
                farLit = sat(vis);
                farOcc = sat(1.0f - vis) * fade;
                farShadow = fma(rowf(C, 68u).z - farLit, fade, farLit);
            }
            const float distFade = sat(fma(t, rowf(C, 185u).z, rowf(C, 185u).w)) * norm;

            // ---------------- sun shadow cascades ----------------
            const bool noCascades = rowu(shd, 3u).w == 0u;
            float3 shadowA = float3(1.0f);      // for cloud lighting
            float3 shadowB;                     // for fog and air
            if (noCascades) {
                shadowB = float3(distFade);
            } else if (!(c160.z > tJit)) {
                shadowB = float3(norm);
            } else {
                ShadowK sk;
                for (uint i = 0u; i < 4u; ++i) {
                    sk.scale[i] = rowf(shd, 9u + i).xyz;
                    sk.offset[i] = rowf(shd, 13u + i).xyz;
                }
                sk.zTest = rowu(shd, 28u).y != 0u;
                const float bz = rowf(shd, 23u).z;
                sk.edge = 0.5f - (bz + bz);
                sk.c0on = ldu(frame, 1324u) == 0x3f800000u;
                const float3 M0 = rowf(shd, 0u).xyz, M1 = rowf(shd, 1u).xyz, M2 = rowf(shd, 2u).xyz;
                _T2fs smNear = _TEX(_T2fs, SL(rb, 1600u)), smColour = _TEX(_T2fs, SL(rb, 1344u));
                _Td2fs sm = _TEX(_Td2fs, SL(rb, 640u));

                // More taps along the step when the ray runs across the light.
                const float cl = dotc(ndir, -0.0f - ldf3(BUFP(wb, 0u), 272u));
                const float across = sat(0.31830987f * (-0.0f - fma(fma(cl * cl, -0.698131f, -0.872664f), cl, 1.5707964f)) + 1.0f);
                const float span = c178.y + -2.0f;
                const float taps = fmax(1.0f, rint(fma(fma(-across, span, -1.0f), sat(0.071428575f * (-16.0f + t)), fma(across, span, 2.0f))));

                const Casc base = pickCascade(sk, fma(M2, float3(rel.z), fma(M1, float3(rel.y), M0 * rel.x)));
                float3 res;
                if (1.0f < taps) {
                    const float inv = 1.0f / taps;
                    const float3 relA = negCam + fma(float3(t), dir, org);
                    const float3 relB = negCam + fma(float3(tNext), dir, org);
                    const float3 lsA = fma(M2, float3(relA.z), fma(M1, float3(relA.y), M0 * relA.x));
                    const float3 dls = fma(M2, float3(relB.z), fma(M1, float3(relB.y), M0 * relB.x)) - lsA;
                    const float last = (-1.0f + jitter) + taps;
                    const float3 p0 = fma(float3(jitter * inv), dls, lsA);
                    const Casc a = pickCascade(sk, p0);
                    const Casc b = pickCascade(sk, fma(float3(last * inv), dls, lsA));
                    if (!(1.0f < a.sel.z) && !(0.0f > a.sel.z) && fabs(a.d[a.ci]) <= 0.5f) {
                        float3 col = float3(1.0f);
                        if (smNear.sample(sPoint, base.uv, level(0.0f)).x < base.sel.z)
                            col = smColour.sample(sLin, base.uv, level(0.0f)).xyz;
                        const float nm1 = taps - 1.0f;
                        float acc = sm.sample_compare(sShadow, a.uv, a.sel.z, level(0));
                        if (1.0f < nm1) {
                            const float invN = 1.0f / nm1;
                            uint g2 = 0u;
                            float i = 1.0f;
                            if (a.ci == b.ci) {
                                // both ends in one cascade: interpolate in atlas space
                                while (true) {
                                    const float f = i * invN;
                                    const float2 suv = float2(fma(f, b.uv.x - a.uv.x, a.uv.x), fma(0.25f * (b.yRaw - a.yRaw), f, a.uv.y));
                                    acc += sm.sample_compare(sShadow, suv, fma(f, b.sel.z - a.sel.z, a.sel.z), level(0));
                                    i = 1.0f + i;
                                    if (i >= nm1) break;
                                    GUARD(g2);
                                }
                            } else {
                                const float3 dq = dls * ((last - jitter) * inv);
                                while (true) {
                                    const Casc q = pickCascade(sk, fma(float3(i * invN), dq, p0));
                                    acc += sm.sample_compare(sShadow, q.uv, q.sel.z, level(0));
                                    i = 1.0f + i;
                                    if (i >= nm1) break;
                                    GUARD(g2);
                                }
                            }
                        }
                        acc += sm.sample_compare(sShadow, b.uv, b.sel.z, level(0));
                        res = (acc * inv) * col;
                    } else {
                        res = float3(norm);
                    }
                } else {
                    const float z = base.sel.z;
                    if (!(0.0f > z) && !(1.0f < z) && fabs(base.d[base.ci]) <= 0.5f) {
                        const float2 zr = _TEX(_T2fs, SL(rb, 2144u)).sample(sPoint, base.uv, level(0.0f)).xy;   // caster depth range
                        if (z <= zr.y) {
                            res = float3(1.0f);
                            if (smNear.sample(sPoint, base.uv, level(0.0f)).x < z)
                                res = smColour.sample(sLin, base.uv, level(0.0f)).xyz;
                            if (z >= zr.x) res = sm.sample_compare(sShadow, base.uv, z, level(0)) * res;
                        } else {
                            res = float3(0.0f);
                        }
                    } else {
                        res = float3(norm);
                    }
                }
                shadowA = res;
                shadowB = res;
            }
            const float3 shadowMix = fma(float3(c160.w), shadowB - distFade, float3(distFade));

            // ---------------- sky ambient ----------------
            const float2 fogV = ldf2(fogc, 1024u);
            const float3 ambK = ldf3(fogc, 1996u);   // 3 dwords, as the translated function loads (2008 is not read)
            const float2 auv = float2(fma(ambK.z, rel.x, ambK.x), fma(ambK.z, rel.y, ambK.y));
            const float3 ambHi = _TEX(_T2afs, SL(rb, 992u)).sample(sLin, auv, 0u, level(0.0f)).xyz;
            const float3 ambLo = _TEX(_T2afs, SL(rb, 1152u)).sample(sLin, auv, 0u, level(0.0f)).xyz;
            const float3 amb0 = fma(expo8 * (0.88622755f * (ambHi - ambLo)), float3(sat(rowf(C, 134u).w * P.z)),
                                    expo8 * (0.88622755f * ambLo));
            float3 amb = amb0 * norm;
            const float ambLen = len3(amb);
            const float wAmb = zmul(fogV.x, log2(fma(fogV.y, tJit, 1.0f)));       // zero-wins kept: log2
            if (1.0f > wAmb) {
                // near field: blend towards the ambient froxel volume
                const float e0 = ldf(expo, 0u);
                const float wz = fmax(0.0f, wAmb - 1.0f / float(ldu(fogc, 1012u)));
                const float3 g = fmax(float3(0.0f), 0.88622755f * _TEX(_T3fs, SL(rb, 2528u)).sample(sLin, float3(uv, wz), level(0.0f)).xyz);
                amb = fma(fma(float3(-0.0f - e0), g, amb0), float3(sat(19.999996f * (-0.95f + wAmb))), e0 * g) * norm;
            }
            const float3 ambFog = (c161.z * fogOpen) * amb;
            const float3 ambAir = c162.w * ambFog;

            // sun colour through the atmosphere at this height
            const float3 sunCol = c69.xyz * _TEX(_T1fs, SL(rb, 2848u)).sample(sLin, exp2(0.25f * log2(0.000125f * P.z))).xyz;
            const float4 lk = ldf4(BUFP(rb, 352u), 144u);
            const float sunK = ldf(BUFP(rb, 352u), 240u);

            // ---------------- fog lighting ----------------
            const float gFog = sat(fma(c148.z, max3(fogScat), -1.0f) * -2.0f) * gMix;
            const float fogHg = 0.07957747f * zmul(fma(-gFog, gFog, 1.0f), 1.0f / pow15(fma(m2c, gFog, fma(gFog, gFog, 1.0f))));   // zero-wins kept
            float3 lut = float3(0.0f);
            if (0.0f < aux.x) lut = phaseLut.sample(sLin, float2(0.3125f * aux.y, lutRow), level(0.0f)).xyz * aux.x;
            if (0.0f < aux.z) lut = fma(lutCol * aux.z, float3(sat(1.25f * hFrac)), lut);
            const float farGate = sat((farShadow + -0.5f) * 2.0f);
            const float3 fogSun = (sunK * ((shadowMix * farShadow) * sunCol)) * fma(float3(farGate), lut, float3(fogHg));
            const float3 fogAmbDir = lk.xyz * (((fogOpen * fogPhase) * shadowMix) * ambLen);
            const float3 fogAmbDirS = fogAmbDir * fma(0.5f, 1.0f - farShadow, farShadow);

            // ---------------- cloud lighting: self-shadow march towards the sun ----------------
            float3 cloudL = float3(0.0f);
            if (0.0f < cloudD) {
                float3 tr = float3(1.0f);
                const int n = int(fmax(4.0f, (8.0f * sat(0.0002f * (-0.0f - tJit) + 1.0f)) * sqrt(max3(T))));
                if (0 < n) {
                    const float3 ldir = rowf(C, 74u).xyz;
                    const float3 cExt = rowf(C, 59u).xyz;
                    const float invN = 1.0f / float(n);
                    float prevD = 0.0f;
                    int i = 0;
                    uint g3 = 0u;
                    while (true) {
                        const float f = (0.5f + float(i)) * invN;
                        const float dd = 500.0f * (f * f);
                        const float3 Pc = fma(ldir, float3(dd), P);
                        const float h = sat(((len3(float3(Pc.x - fogK.z, Pc.y - fogK.w, c145.z + Pc.z)) - c145.z) - slab.x) * slab.z);
                        float dens = 0.0f;
                        if (0.0f < h && 1.0f > h) {
                            const float4 w4 = layerMap.sample(sLayer, float3(fma(layerUv, Pc.x, 0.5f), fma(layerUv, Pc.y, 0.5f), h), level(0.0f));
                            if (any(w4 > 0.0f)) {
                                const float2 n0 = fma(noise.sample(sNoise, fma(float3(noiseScale.x), Pc, rowf(C, 123u).xyz), level(2.0f)).xy, float2(2.0f), float2(-1.0f));
                                const float2 n1 = fma(noise.sample(sNoise, fma(float3(noiseScale.y), Pc, rowf(C, 124u).xyz), level(2.0f)).xy, float2(2.0f), float2(-1.0f));
                                const float4 wl = sat(32.0f * h) * w4;
                                if (0.0f < wl.x) dens = fmax(dens, cloudLayerLow(C, 186u, rowf(C, 192u).x, wl.x, h, n0, n1));
                                if (0.0f < wl.y) dens = fmax(dens, cloudLayerLow(C, 193u, rowf(C, 199u).x, wl.y, h, n0, n1));
                                if (0.0f < wl.z) dens = fmax(dens, cloudLayerLow(C, 200u, rowf(C, 206u).x, wl.z, h, n0, n1));
                                if (0.0f < wl.w) dens = fmax(dens, cloudLayerLow(C, 207u, rowf(C, 213u).x, wl.w, h, n0, n1));
                            }
                            dens = sat(dens);
                        }
                        tr = exp2((-1.442695f * (dd - prevD)) * (cExt * dens)) * tr;
                        if (tr.x == 0.0f || tr.y == 0.0f || tr.z == 0.0f) break;
                        if (++i >= n) break;
                        GUARD(g3);
                        prevD = dd;
                    }
                }
                const float3 trm = tr + -0.01f;
                const float3 trn = sat(1.010101f * trm);
                const float lit = sat(1.1111112f * ((-0.1f + farLit) + farOcc));
                const float cm = max3(cloudScat);
                const float4 c130 = rowf(C, 130u), c131 = rowf(C, 131u);
                const float3 dim = fma(float3(fabs(c69.w)), fma(float3(lit), shadowA, float3(-1.0f)), float3(1.0f));
                const float phase = fma(0.31830987f, sat(fma(cm, c130.y, c131.y)), sat(fma(cm, c130.x, c131.x)) * cloudPhase);
                const float3 direct = ((lk.w * sunCol) * trn) * (phase + farGate * lut);
                const float3 skyDir = fma(float3(0.5f), sat((-0.0f - trm) * 1.010101f + 1.0f), trn) * fogAmbDir;
                float3 cloudAmb = float3(0.0f);
                {
                    const float3 v = expo8 * _TEX(_T3fs, SL(rb, 3104u)).sample(sLayer, float3(fma(layerUv, P.x, 0.5f), fma(layerUv, P.y, 0.5f), hFrac), level(0.0f)).xyz;
                    cloudAmb = sat(fma(cm, c130.z, c131.z)) * v;
                }
                cloudL = fma(cloudAmb, fma(float3(0.75f), fma(-dim, trn, float3(1.0f)), dim * trn),
                             fma(direct, lit * shadowA, skyDir));
            }

            // ---------------- local emission map ----------------
            float3 emis;
            {
                const float4 c136 = rowf(C, 136u), c137 = rowf(C, 137u), c139 = rowf(C, 139u);
                const float4 c140 = rowf(C, 140u), c141 = rowf(C, 141u), c180 = rowf(C, 180u);
                const float lod = fmax(0.0f, c148.w + (1.0f + log2(zmul(P.z, 1.0f / rowf(C, 138u).z))));   // zero-wins kept: 1/x
                const float3 e = _TEX(_T2fs, SL(rb, 2112u)).sample(sMap, float2(fma(c139.z, P.x, c139.x), fma(c139.w, P.y, c139.y)), level(lod)).xyz;
                const float range = fma(c140.w - c140.z, sat(fma(len3(rel), c140.x, c140.y)), c140.z);
                const float hfall = exp2(zmul(c137.w, log2(sat(1.0f - fma(c137.z, P.z, c137.y)))));       // zero-wins kept: pow(0, 0)
                float spot = 1.0f;
                if (c141.z != -1.0f) {
                    const float dx = P.x - c141.x, dy = P.y - c141.y;
                    const float s = sat(zmul(fma(c141.z, sqrt(fma(dx, dx, dy * dy)), -0.0f - c141.w), 1.0f / (1.0f - c141.w)));   // zero-wins kept: 1/x
                    spot = fma(s * s, -2.0f * s + 3.0f, 0.0001f);
                }
                emis = (((hfall * fma(c136.xyz, e, c180.yzw)) * range) * spot);
            }

            // ---------------- radiance of this step ----------------
            const float eNorm = noCascades ? norm : 1.0f;
            const float airCap = ldf(frame, 1224u);
            const float airGate = sat(1.3333334f * (-0.25f + farShadow));
            const float3 airIn = (airSun * shadowMix) * airGate;
            const float3 airLit = float3(clampc(airIn.x, 0.0f, airCap), clampc(airIn.y, 0.0f, airCap), clampc(airIn.z, 0.0f, airCap)) * fogOpen;
            const float3 L = fma(airLit, float3(eNorm),
                             fma(fma(fma(float3(eNorm), emis, fogSun), float3(fogOpen), ambFog + fogAmbDirS), fogScat,
                                 fma(fma(emis * fogOpen, float3(eNorm), ambAir), airScatter, cloudL * cloudScat)));
            const float sigmaMax = max3((cloudScat + airScatter) + fogScat);
            const float3 extSafe = fmax(float3(1e-6f), ext);

            // result at the opaque surface, when this step crosses it
            if (t < tOpaque && tOpaque < tNext) {
                const float3 e = exp2((-1.442695f * (tOpaque - t)) * ext);
                snapT = e * T;
                snapS = fma(((1.0f - e) * L) * (1.0f / extSafe), T, S);
                snapTaken = true;
            }

            // ---------------- integrate the step ----------------
            const float3 e = exp2((-1.442695f * dt) * ext);
            const float3 I = ((1.0f - e) * L) * (1.0f / extSafe);
            const float3 Tprev = T;
            S = fma(I, Tprev, S);
            T = e * Tprev;
            const float wgt = fmax(1e-12f, max3(I));
            wtSum = fma(wgt, t, wtSum);
            wSum = wgt + wSum;
            if (0.0f < cloudOffW) offAcc = fma(cloudOff * (1.0f / cloudOffW), float3(wgt), offAcc);
            w2Sum = wgt + w2Sum;
            {
                const float tr2 = T.x * T.x;
                tTrans = fma(tr2 * tr2, t - tTrans, tTrans);
            }
            steps = 1.0f + steps;
            hitFog = hitFogNow;
            tReached = tNext;
            tFroxel = tNext;

            // ---------------- next step length ----------------
            float nextStep = dt;
            const float ctl = sat(tNext * (1.0f / c65.w));
            if (1.0f > ctl) {
                const float4 c154 = rowf(C, 154u);
                const uint4 dims = rowu(C, 155u);
                const float3 fd = float3(float(dims.x), float(dims.y), float(dims.z));
                const float wz = zmul(c154.w, log2(fma(c154.z, tNext, 1.0f)));        // zero-wins kept: log2
                const float detail = _TEX(_T3fs, SL(rb, 1120u)).sample(sLin, float3(uv, wz), level(0.0f)).x;
                const int ix = int(fmin(fd.x + -1.0f, floor(fd.x * uv.x)));
                const int iy = int(fmin(fd.y + -1.0f, floor(fd.y * uv.y)));
                const int iz = int(fmin(fd.z + -1.0f, floor(fd.z * wz)));
                const float reach = _TEX(_T3fs, SL(rb, 1696u)).read(uint3(uint(ix), uint(iy), uint(iz)), 0u).x;
                const float grow = sat(c154.y * (-1.0f + exp2(c154.x * tNext)));
                const float cellNear = fma(-1.0f + exp2(as_type<float>(dims.w) * (rowf(C, 156u).z * float(iz))), -0.0f - rowf(C, 157u).x, tNext);
                const float use = sat(fma(-sat(1.0f - budget), ctl, detail));
                budget = fmax(0.0f, budget - use);
                const float byDetail = fma(c153.z + -1.0f, use, 1.0f) * fma(grow, fma(fma(ctl, c153.y + -1.0f, 1.0f), c153.x, -0.1f), 0.1f);
                const float byEmpty = fma(0.1f, 1.0f - max3(T), 1.0f) * (reach - fmax(0.0f, cellNear));
                nextStep = fmin(byDetail, byEmpty);
            }
            stepLen = fmax(0.1f, nextStep);

            // ---------------- froxel slices covered by this step ----------------
            if (fillsFroxel) {
                const uint s0 = uint(int(sliceK * log2(fma(sat(tPrev * invFroxFar), fogK.y, 1.0f))));
                const uint s1 = uint(int(sliceK * log2(fma(sat(tNext * invFroxFar), fogK.y, 1.0f))));
                if (int(s0) < int(s1)) {
                    uint g4 = 0u;
                    uint z = s0;
                    while (true) {
                        scatVol.write(float4(S, 0.0f), uint3(frox, z));
                        transVol.write(float4(T, 1.0f), uint3(frox, z));
                        if (++z == s1) break;
                        GUARD(g4);
                    }
                }
            }
            tPrev = tNext;

            if (!(tNext > sceneT)) maxSigma = fmax(maxSigma, sigmaMax);
            ++stepCount;
            // stop: transmittance below the cut-off, end of ray, under the fog floor, step limit
            if (cutoff >= T.x && cutoff >= T.y && cutoff >= T.z) break;
            if (tNext > tMax || nz(hitFog) || stepCount > 9999) break;
            GUARD(guard);
            t = tNext;
        }
    }

    // ---- the rest of the froxel column: what the march ended with ----
    if (fillsFroxel) {
        const uint s = uint(int(sliceK * log2(fma(sat(tFroxel * invFroxFar), fogK.y, 1.0f))));
        if (68 > int(s)) {
            const int sEnd = int(sliceK * log2(fma(sat(tMax * invFroxFar), fogK.y, 1.0f)));
            uint g5 = 0u;
            uint z = s;
            while (true) {
                scatVol.write(float4(S, 0.0f), uint3(frox, z));
                transVol.write(float4(T, (int(z) > sEnd) ? 0.0f : 1.0f), uint3(frox, z));
                if (++z == 68u) break;
                GUARD(g5);
            }
        }
    }

    // ---- resolve ----
    // Remaining opacity, rescaled so the cut-off maps to zero.
    float invRange = 1.0f / (1.0f - cutoff);
    if (isinf(invRange)) invRange = fabs(invRange);
    float3 opac = sat(invRange * (T - cutoff));
    const float3 snapOpac = sat(invRange * (snapT - cutoff));
    const float4 c161 = rowf(C, 161u);

    float tMean = tTrans;
    if (0.0f < hitFog && ldf(view, 56u) < tReached) {
        // the ray ended under the fog height field: add the lit fog surface, fully opaque
        const float2 gk = ldf2(frame, 1760u), go = ldf2(frame, 1772u);
        const float3 g = ldf(expo, 8u) * _TEX(_T2fs, SL(rb, 608u)).sample(sLin,
            float2(fma(gk.x, fma(tReached, dir.x, org.x), go.x), fma(gk.y, fma(tReached, dir.y, org.y), go.y)), level(0.0f)).xyz;
        const float fade = fmax(0.05f, sat(fma(tReached, c161.x, c161.y)));
        const float gm = max3(g);
        S = fma(g * opac, float3(fade), S);
        wtSum = fma(gm, tReached, wtSum);
        wSum = gm + wSum;
        tMean = tReached;
        opac = float3(0.0f);
    }
    const bool useSnap = !splitAtOpaque || snapTaken;
    const float3 outOpacB = useSnap ? snapOpac : opac;
    const float3 outScatB = useSnap ? snapS : S;
    const float tSurf = (tMean > tStart) ? fmin(tMean, depth) : depth;
    float3 outOpac = opac;
    if ((c145.w + c145.w) > depth) outOpac = fmax(0.05f, sat(fma(depth, c161.x, c161.y))) * opac;

    // Representative point of the scattering, for reprojection.
    const float tW = (0.0f < wSum) ? wtSum * (1.0f / wSum) : wtSum;
    const float tRep = nz(wSum) ? tW : tSurf;
    const float3 off = (0.0f < w2Sum) ? offAcc * (1.0f / w2Sum) : float3(0.0f);
    const float3 wp = negCam + (fma(float3(tRep), dir, org) + off);
    const float4 clip = rowf(cam, 29u) + fma(rowf(cam, 28u), float4(wp.z), fma(rowf(cam, 27u), float4(wp.y), rowf(cam, 26u) * wp.x));
    const float invW = 1.0f / clip.w;
    const float2 prevNdc = float2(zmul(clip.x, invW), zmul(clip.y, invW));           // zero-wins kept: 1/w

    const float e4 = ldf(expo, 4u);
    const float3 outS = zmul(S, e4);                 // zero-wins kept: +0, not -0, in the target
    const float opFade = fmax(0.05f, sat(fma(tOpaque, c161.x, c161.y)));
    _TEX(_T2fw, SL(wb, 512u)).write(float4(outS, 0.0f), pix);
    _TEX(_T2fw, SL(wb, 448u)).write(float4(zmul(outScatB, e4), 0.0f), pix);
    _TEX(_T2fw, SL(wb, 320u)).write(float4(outOpac, 0.0f), pix);
    _TEX(_T2fw, SL(wb, 288u)).write(float4(opFade * outOpacB, 0.0f), pix);
    _TEX(_T2fw, SL(wb, 480u)).write(float4(fma(0.5f, prevNdc.x, 0.5f - uv.x), fma(-0.5f, prevNdc.y, 0.5f - uv.y),
                                           tW, wSum * (1.0f / fmax(1.0f, steps))), pix);
    _T2fw sigmaTex = _TEX(_T2fw, SL(wb, 576u));
    sigmaTex.fence();
    const float4 sg = sigmaTex.read(pix, 0u);
    sigmaTex.write(float4(fmax(1e-6f, maxSigma), sg.yzw), pix);
    _T2fw lumaTex = _TEX(_T2fw, SL(wb, 416u));
    lumaTex.fence();
    const float4 lm = lumaTex.read(pix, 0u);
    lumaTex.write(float4(fma(lm.x, max3(outOpac), fma(0.0721f, outS.z, fma(0.2125f, outS.x, 0.7154f * outS.y))), lm.yzw), pix);
    _TEX(_T2fw, SL(wb, 544u)).write(float4(0.0f), pix);
}

// Dwords of each constant buffer the kernel loads at constant offsets (the last one + 1), which
// are also the translated function's.
static inline bool holds(constant _Buf *b, uint dwords) { return (uint(b->meta) >> 2) >= dwords; }

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint rb = _ab.ud[4], wb = _ab.ud[5];
    const bool allHeld =
        holds(_BUF(SL(rb, 3232u)), 856u) &&   // volumetrics constants: rows 0..213
        holds(_BUF(SL(rb, 3168u)), 60u) &&    // atmosphere: rows 0..14
        holds(_BUF(SL(rb, 3200u)), 4u) &&     // lights header: row 0
        holds(_BUF(SL(rb, 256u)), 502u) &&    // fog: up to 2004 + 4
        holds(_BUF(SL(rb, 288u)), 445u) &&    // frame: up to 1776 + 4
        holds(_BUF(SL(rb, 192u)), 3u) &&      // exposures: 0, 4, 8
        holds(_BUF(SL(rb, 352u)), 61u) &&     // sky: up to 240 + 4
        holds(_BUF(SL(wb, 64u)), 19u) &&      // view: up to 72 + 4
        holds(_BUF(SL(wb, 640u)), 120u) &&    // camera: rows 0..29
        holds(_BUF(SL(wb, 608u)), 144u) &&    // sun shadow: rows 0..35
        holds(_BUF(SL(wb, 0u)), 71u);         // scene: up to 280 + 4
#ifdef GC_FORCE_CHECKED       // test builds only (-DGC_FORCE_CHECKED): run the checked form on any data
    gather<CBC>(_lid, _gid, _rh, _sh, _ab);
    return;
#endif
    if (allHeld) gather<CBF>(_lid, _gid, _rh, _sh, _ab);
    else         gather<CBC>(_lid, _gid, _rh, _sh, _ab);
}
