// ApplyCombinedDeferred (577248728544d74b), hand-written. See ApplyCombinedDeferred.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d_array<float, access::sample> _T2afs;
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture3d<float, access::sample> _T3fs;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// Checked load, as the game's _ldc: past the view's length reads zero.
static inline uint ldu(constant _Buf *b, uint o)
{
    uint i = o >> 2;
    device uint *q = (i < (uint(b->meta) >> 2)) ? reinterpret_cast<device uint *>(b->p) + i
                                                : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(constant _Buf *b, uint o) { return as_type<float>(ldu(b, o)); }

// The console's multiply (a zero operand wins over infinity and NaN), max and min (signed zeros by bits).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return float3(zmul(a.x, b), zmul(a.y, b), zmul(a.z, b)); }
static inline float dmax(float a, float b)
{
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float dmin(float a, float b)
{
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}
static inline float frac1(float x) { float f = fract(x); return (f >= 1.0f) ? 0.99999994f : f; }

// Half-resolution offsets of the wide search (in half texels, already doubled).
constant float2 kWide[9] = {
    float2(-1.0f, 1.0f), float2(1.0f, 1.0f), float2(1.0f, -1.0f), float2(-1.0f, -1.0f),
    float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(1.0f, 0.0f), float2(0.0f, -1.0f), float2(0.0f, 0.0f)};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint t0 = _ab.ud[4], t1 = _ab.ud[5];
#define S0(bits) ((t0 + (bits)) >> 5)
#define S1(bits) ((t1 + (bits)) >> 5)
    constant _Buf *cbFrame = _BUF(S0(288u));
    constant _Buf *cbView  = _BUF(S1(0u));
    constant _Buf *cbScene = _BUF(S0(3232u));
    _T2fw outTex = _TEX(_T2fw, S1(192u));

    const uint2 pix = (_gid.xy << 3u) + _lid.xy;
    const float2 centre = float2(0.5f) + float2(pix);
    const float depth = _TEX(_T2fs, S1(32u)).read(pix, 0u).x;
    const uint rowBit = 1u << (pix.y & 15u);
    const uint2 tile = uint2(min(ldu(cbFrame, 900u) - 1u, pix.x), min(ldu(cbFrame, 904u) - 1u, pix.y >> 4u));
    const uint maskBit = as_type<uint>(_TEX(_T2fs, S0(2272u)).read(tile, 0u).x) & rowBit;

    const float2 uv = float2(zmul(ldf(cbView, 76u), centre.x), zmul(ldf(cbView, 80u), centre.y));
    const bool sky = (0.0f >= depth);
    const float linZ = ldf(cbScene, 26u * 16u + 8u) * (1.0f / ((ldf(cbScene, 26u * 16u + 12u) + 1.0f) - depth));

    float3 trans = float3(1.0f);   // what multiplies the picture
    float3 add = float3(0.0f);     // what is added

    bool run = (maskBit == 0u);
    if (!run) {
        const float d2 = _TEX(_T2fs, S1(160u)).read(pix, 0u).x;
        const float lin2 = ldf(cbView, 8u) * (1.0f / ((ldf(cbView, 12u) + 1.0f) - d2));
        run = !(lin2 > linZ);
    }
    if (run) {
        _T2fs halfB = _TEX(_T2fs, S1(96u));
        _T2fs halfA = _TEX(_T2fs, S1(64u));
        _T2fs halfDepth = _TEX(_T2fs, S1(128u));
        sampler smpLin = _ab.ss[1].s;

        // Jittered footprint: wider where the half-resolution alpha is high, by depth and by a per-frame noise.
        _T2afs noise = _TEX(_T2afs, S0(2400u));
        const uint2 np = pix & 63u;
        const float4 ga = halfB.gather(_ab.ss[0].s, uv, int2(0), component::w);
        const float n1 = noise.read(np, 0u, 0u).x;
        const float n2 = noise.read(np.yx, 0u, 0u).x;
        const float fi = float(ldu(cbFrame, 1520u) & 15u);
        const float2 texel = float2(ldf(cbScene, 27u * 16u), ldf(cbScene, 27u * 16u + 4u));
        const float r0 = ldf(cbScene, 79u * 16u), r1 = ldf(cbScene, 79u * 16u + 4u);
        const float r2 = ldf(cbScene, 80u * 16u), rs = ldf(cbScene, 80u * 16u + 4u), rb = ldf(cbScene, 80u * 16u + 8u);
        const float byDepth = fma(r2 - r1, fmin(fmax(fma(linZ, rs, rb), 0.0f), 1.0f), r1 - r0);
        const float4 g3 = float4(fma(3.0f, ga.x, 1.0f), fma(3.0f, ga.y, 1.0f), fma(3.0f, ga.z, 1.0f), fma(3.0f, ga.w, 1.0f));
        const float gm = dmax(dmax(dmax(g3.x, g3.y), g3.z), g3.w);
        const float radius = fma(byDepth, fma(-0.33333334f, fmin(3.0f, -1.0f + gm), 1.0f), r0);
        const float jx = zmul(texel.x, zmul(frac1(fma(0.618034f, fi, n1)), radius));
        const float jy = zmul(texel.y, zmul(frac1(fma(0.618034f, fi, n2)), radius));

        // Reference distance: the pixel's linear depth, or for sky the way out of the atmosphere shell.
        float ref = linZ;
        if (sky) {
            const float R = ldf(cbScene, 145u * 16u + 12u);
            const float ny = fma(uv.y, -2.0f, 1.0f);
            const float nx = fma(uv.x, 2.0f, -1.0f);
            const float camH = ldf(_BUF(S1(224u)), 12u * 16u + 8u);
            const float twoR = R + R;
            const float hgt = ((R + 1.0f) + dmax(camH, 0.0f)) - camH;
            const float c = fma(hgt, hgt, -0.0f - zmul(R, R));
            const float dx = fma(ldf(cbView, 16u), nx, fma(ny, ldf(cbView, 20u), ldf(cbView, 24u)));
            const float dz = fma(ldf(cbView, 40u), nx, fma(ny, ldf(cbView, 44u), ldf(cbView, 48u)));
            const float b = fma(hgt, dz, zmul(hgt, dz));
            const float dy = fma(ldf(cbView, 28u), nx, fma(ny, ldf(cbView, 32u), ldf(cbView, 36u)));
            const float a = fma(dz, dz, fma(dx, dx, zmul(dy, dy)));
            const float disc = fma(b, b, zmul(zmul(-4.0f, a), c));
            const bool hit = (0.0f < a || 0.0f > a) && (0.0f <= disc);
            const float sq = hit ? sqrt(disc) : -1.0f;
            const float inv2a = hit ? 1.0f / (a + a) : a;
            const float n0 = hit ? ((-0.0f - b) - sq) : -1.0f;
            const float n1b = hit ? (sq - b) : dx;
            const float ta = hit ? zmul(n0, inv2a) : -1.0f;
            const float tb = hit ? zmul(n1b, inv2a) : -1.0f;
            ref = (0.0f > tb && 0.0f > ta) ? twoR : dmin(dmin(twoR, ta), tb);
        }

        // Four jittered half-resolution taps; keep those whose depth is within a quarter of the reference.
        const float nearLimit = ldf(cbView, 56u);
        const bool beyond = (nearLimit < ref);
        const float2 lo = float2(fma(-0.5f, jx, uv.x), fma(-0.5f, jy, uv.y));
        const float2 hi = float2(fma(0.5f, jx, uv.x), fma(0.5f, jy, uv.y));
        const float2 tap0 = float2(lo.x, hi.y), tap1 = hi, tap2 = float2(hi.x, lo.y), tap3 = lo;
        float4 d4;
        d4.x = halfDepth.sample(smpLin, tap0, level(0.0f)).x;
        d4.y = halfDepth.sample(smpLin, tap1, level(0.0f)).x;
        d4.z = halfDepth.sample(smpLin, tap2, level(0.0f)).x;
        d4.w = halfDepth.sample(smpLin, tap3, level(0.0f)).x;
        float4 diff = fabs(d4 - ref);
        if (beyond) diff = select(float4(0.0f), diff, float4(nearLimit) >= d4);
        const float4 invD = 1.0f / fmax(float4(1e-5f), d4);
        const bool4 fits = float4(0.25f) > float4(zmul(diff.x, invD.x), zmul(diff.y, invD.y), zmul(diff.z, invD.z), zmul(diff.w, invD.w));
        float3 sa = float3(0.0f), sb = float3(0.0f);
        float n = 0.0f;
        {
            const float4 one = select(float4(0.0f), float4(1.0f), fits);
            sa += select(float3(0.0f), halfA.sample(smpLin, tap0, level(0.0f)).xyz, bool3(fits.x)); sb += select(float3(0.0f), halfB.sample(smpLin, tap0, level(0.0f)).xyz, bool3(fits.x));
            sa += select(float3(0.0f), halfA.sample(smpLin, tap1, level(0.0f)).xyz, bool3(fits.y)); sb += select(float3(0.0f), halfB.sample(smpLin, tap1, level(0.0f)).xyz, bool3(fits.y));
            sa += select(float3(0.0f), halfA.sample(smpLin, tap2, level(0.0f)).xyz, bool3(fits.z)); sb += select(float3(0.0f), halfB.sample(smpLin, tap2, level(0.0f)).xyz, bool3(fits.z));
            sa += select(float3(0.0f), halfA.sample(smpLin, tap3, level(0.0f)).xyz, bool3(fits.w)); sb += select(float3(0.0f), halfB.sample(smpLin, tap3, level(0.0f)).xyz, bool3(fits.w));
            n = ((one.x + one.y) + one.z) + one.w;
        }
        if (n == 0.0f) {
            // None fits: a wider ring of nine, up to four of them.
            for (int j = 0; j < 9; j++) {
                const float2 p = float2(fma(texel.x, kWide[j].x, uv.x), fma(texel.y, kWide[j].y, uv.y));
                const float d = halfDepth.sample(smpLin, p, level(0.0f)).x;
                if (0.25f > zmul(fabs(d - ref), 1.0f / fmax(1e-5f, d))) {
                    sa += halfA.sample(smpLin, p, level(0.0f)).xyz;
                    sb += halfB.sample(smpLin, p, level(0.0f)).xyz;
                    n += 1.0f;
                    if (n == 4.0f) break;
                }
            }
        }
        if (0.0f < n) {
            const float inv = 1.0f / n;
            add = zmul(sa, inv);
            trans = zmul(sb, inv);
        } else {
            // Still none: the froxel volumes at the reference distance.
            constant _Buf *cbFog = _BUF(S0(256u));
            const float t = fmin(fmax(zmul(ref, 1.0f / ldf(cbFog, 576u)), 0.0f), 1.0f);
            const float w = zmul(ldf(cbFog, 592u), log2(fma(t, ldf(cbFog, 596u), 1.0f)));
            const float3 uvw = float3(uv, w);
            add = zmul(_TEX(_T3fs, S0(2496u)).sample(smpLin, uvw, level(0.0f)).xyz, ldf(_BUF(S0(192u)), 4u)).xyz;
            trans = _TEX(_T3fs, S0(1216u)).sample(smpLin, uvw, level(0.0f)).xyz;
        }

        constant _Buf *cbExp = _BUF(S0(192u));
        const float e0 = ldf(cbExp, 0u), e1 = ldf(cbExp, 4u);
        add = float3(zmul(e1, zmul(e0, add.x)), zmul(e1, zmul(e0, add.y)), zmul(e1, zmul(e0, add.z)));

        // Per-material fade of the fog (materials flagged 4 and not 0x8000, where the tile masks agree).
        const float fadeAmt = ldf(cbScene, 184u * 16u);
        if (!sky && fadeAmt > 0.0f) {
            const float2 idc = _TEX(_T2fs, S0(2208u)).read(pix, 0u).zw;
            const uint id = (uint(255.0f * idc.y) << 8u) | uint(255.0f * idc.x);
            if (id != 65535u) {
                const uint inst = ldu(_BUF(S0(512u)), id * 48u + 12u);
                const uint flags = ldu(_BUF(S0(32u)), (inst >> 16u) * 32u + 4u) & 32772u;
                if (flags == 4u) {
                    const uint mb = as_type<uint>(_TEX(_T2fs, S0(736u)).read(tile, 0u).x) & rowBit;
                    if ((mb != 0u) == (maskBit != 0u)) {
                        const float f0 = ldf(cbScene, 184u * 16u + 8u), f1 = ldf(cbScene, 184u * 16u + 12u);
                        const float t = fmin(fmax(zmul(linZ - f0, 1.0f / fmax(0.0001f, f1 - f0)), 0.0f), 1.0f);
                        const float f = fma(ldf(cbScene, 184u * 16u + 4u) + -1.0f, t, 1.0f);
                        const float keep = fma(-0.0f - f, fadeAmt, 1.0f);
                        const float k = zmul(fadeAmt, f);
                        add = zmul(add, keep);
                        trans = float3(fma(k, 1.0f - trans.x, trans.x), fma(k, 1.0f - trans.y, trans.y), fma(k, 1.0f - trans.z, trans.z));
                    }
                }
            }
        }
    }

    outTex.fence();
    const float4 o = outTex.read(pix, 0u);
    const float tm = dmax(dmax(trans.x, trans.y), trans.z);
    const float lum = fma(0.0721f, add.z, fma(0.2125f, add.x, zmul(0.7154f, add.y)));
    outTex.write(float4(fma(o.x, trans.x, add.x), fma(o.y, trans.y, add.y), fma(o.z, trans.z, add.z), fma(o.w, tm, lum)), pix);
}
