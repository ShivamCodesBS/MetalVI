#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;
struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
// A buffer view with its length in 32-bit words. The game builds the translated function with
// checked accesses (_ldc): a load past the view's length reads zero. ldu() bounds a load the same
// way (no branch: past the end it reads through the null address, as the translated function does).
// Every load goes through it, except two places that first show the whole record lies inside the
// view and then read it bare: the probe search (searchRoomy in main0) and shEval().
struct View { device uint *p; uint n; };
static inline View view(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---------------------------------------------------------------------------------------------
// Hand-written part. See FinalGather_1_1_1_0.md.
// ---------------------------------------------------------------------------------------------

// The console's multiply: a zero operand wins over an infinity or a NaN. Kept only where noted.
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float3 b) { return select(a * b, float3(0.0f), (a == 0.0f) | (b == 0.0f)); }
static inline float3 zmul(float3 a, float b) { return zmul(a, float3(b)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// max(0, x) with -0 and NaN giving +0.
static inline float max0(float x) { return x > 0.0f ? x : 0.0f; }
static inline float3 max0(float3 x) { return select(float3(0.0f), x, x > 0.0f); }
static inline bool isNaN(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }

static inline uint ldu(View v, uint o) { uint i = o >> 2u; device uint *q = (i < v.n) ? v.p + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline float ldf(View p, uint o) { return as_type<float>(ldu(p, o)); }
static inline float3 ldf3(View p, uint o) { return float3(ldf(p, o), ldf(p, o + 4u), ldf(p, o + 8u)); }
static inline float4 rowf(View p, uint r) { return float4(ldf(p, r * 16u), ldf(p, r * 16u + 4u), ldf(p, r * 16u + 8u), ldf(p, r * 16u + 12u)); }
static inline uint4 rowu(View p, uint r) { return uint4(ldu(p, r * 16u), ldu(p, r * 16u + 4u), ldu(p, r * 16u + 8u), ldu(p, r * 16u + 12u)); }

static inline float len3(float3 v) { return sqrt(fma(v.z, v.z, fma(v.x, v.x, v.y * v.y))); }
static inline float rlen3(float3 v) { return rsqrt(fma(v.z, v.z, fma(v.x, v.x, v.y * v.y))); }

// The console's integer clamp to [0, hi] as it wrote it (differs from clamp() only for hi < 0).
static inline uint clampi(uint v, uint hi) { return uint(max(min(int(v), 0), min(max(int(v), 0), int(hi)))); }

// Octahedral normal packed in 12+12 bits over three 8-bit channels.
static inline float3 octDecode(float4 t)
{
    uint lo = (uint(255.0f * t.y) << 8u) | uint(255.0f * t.x);
    float ex = fma(0.0004884005f, float(lo & 4095u), -1.0f);
    float ey = fma(0.0004884005f, float((((uint(255.0f * t.z) << 16u) | lo) >> 12u) & 4095u), -1.0f);
    float z = (1.0f - fabs(ex)) - fabs(ey);
    float fold = sat(-z);
    float x = ((0.0f <= ex) ? -fold : fold) + ex;
    float y = ((0.0f <= ey) ? -fold : fold) + ey;
    float rs = rsqrt(fma(z, z, fma(x, x, y * y)));
    return float3(x * rs, y * rs, rs * z);
}

// Second-order SH (9 coefficients x RGB, half floats, 56 bytes a probe) against a prepared basis.
// The three channels are interleaved irregularly in the record and summed in different orders;
// both are kept (the sums are not associative).
struct ShBasis { float c0, x, y, z, xz, xy, x2y2, yz, z2; };
static inline bool spans(View v, uint o, uint words) { return (o >> 2u) + words <= v.n; }
template <typename P> static inline float3 shSum(P h, const ShBasis b)
{
    float r = float(h[0]) * b.c0;
    r = fma(float(h[3]), b.x, r);   r = fma(float(h[4]), b.y, r);    r = fma(float(h[8]), b.z, r);
    r = fma(float(h[12]), b.xz, r); r = fma(float(h[15]), b.x2y2, r); r = fma(float(h[16]), b.yz, r);
    r = fma(float(h[20]), b.xy, r); r = fma(float(h[24]), b.z2, r);
    float g = float(h[1]) * b.c0;
    g = fma(float(h[5]), b.y, g);   g = fma(float(h[7]), b.x, g);    g = fma(float(h[9]), b.z, g);
    g = fma(float(h[13]), b.xz, g); g = fma(float(h[17]), b.yz, g);  g = fma(float(h[19]), b.x2y2, g);
    g = fma(float(h[21]), b.xy, g); g = fma(float(h[25]), b.z2, g);
    float bl = float(h[2]) * b.c0;
    bl = fma(float(h[6]), b.y, bl);   bl = fma(float(h[10]), b.z, bl);  bl = fma(float(h[11]), b.x, bl);
    bl = fma(float(h[14]), b.xz, bl); bl = fma(float(h[18]), b.yz, bl); bl = fma(float(h[22]), b.xy, bl);
    bl = fma(float(h[23]), b.x2y2, bl); bl = fma(float(h[26]), b.z2, bl);
    return float3(r, g, bl);
}
static inline float3 shEval(View sh, uint probe, const ShBasis b)
{
    // 14 words a probe. Inside the view: read as halves in place. Else each word bounded on its own,
    // as the translated function's loads are.
    uint o = probe * 56u;
    if (spans(sh, o, 14u))
        return shSum(reinterpret_cast<device half *>(sh.p + (o >> 2u)), b);
    half hs[28];
    for (uint k = 0u; k < 14u; ++k) {
        half2 w = as_type<half2>(ldu(sh, o + 4u * k));
        hs[2u * k] = w.x; hs[2u * k + 1u] = w.y;
    }
    return shSum(&hs[0], b);
}

// What the probe search needs of the pixel, and what it keeps.
struct Search {
    View probes;           // 12 bytes a probe: packed screen position (+ "more layers" in bit 31), depth, packed normal
    uint W, H;              // probe grid
    int layers;
    float invW, invH;       // probe position to uv
    float3 rowX, rowY, row0;// uv to view ray
    float3 N;               // pixel normal
    float planeD;           // -dot(P, N)
    float depth, invDepth, invDepthFloor;
    float gx, gy;           // pixel in probe-grid units (jittered)
    uint seed;
};
struct Reservoir {
    uint idx[4];            // four weighted picks without replacement
    float key[4];
    uint best;              // the probe with the largest fallback weight
    float bestW;
    uint pick;              // one weighted pick
    float total;
};

// How the search reads a probe record (three words at a byte offset that comes from data).
// Bounded: each word on its own, as the translated function's checked loads. Bare: plain loads, used
// only when main0 has shown that no cell of any layer can lie past the view (see searchRoomy).
struct RecBounded { static inline uint3 ld(View v, uint o) { return uint3(ldu(v, o), ldu(v, o + 4u), ldu(v, o + 8u)); } };
struct RecBare { static inline uint3 ld(View v, uint o) { device uint *q = v.p + (o >> 2u); return uint3(q[0], q[1], q[2]); } };

// One cell of the probe grid: walk its layers.
template <typename R> static inline void searchCell(const Search s, thread Reservoir &r, uint cell)
{
    uint stride = s.W * s.H;
    for (int l = 0; l < s.layers && l < 4096; ++l) {
        uint i = uint(l) * stride + cell;
        uint o = i * 12u;
        uint3 rec = R::ld(s.probes, o);
        uint pos = rec.x;
        float pd = as_type<float>(rec.y);
        uint pn = rec.z;
        if (0.0f > pd)
            break;
        float ny = fma(0.007843138f, float((pn >> 8u) & 255u), -1.0f);
        float nx = fma(0.007843138f, float(pn & 255u), -1.0f);
        float nz = fma(0.007843138f, float((pn >> 16u) & 255u), -1.0f);
        float v = s.invH * (0.5f + float((pos >> 13u) & 8191u));
        float u = s.invW * (0.5f + float(pos & 8191u));
        float cy = fma(v, -2.0f, 1.0f);
        float cx = fma(u, 2.0f, -1.0f);
        float rs = rsqrt(fma(nz, nz, fma(nx, nx, ny * ny)));
        // probe position in view space, and its distance from the pixel's plane
        float3 Cp = fma(s.rowX, float3(cx), fma(s.rowY, float3(cy), s.row0)) * pd;
        float dPlane = fma(Cp.x, s.N.x, fma(Cp.y, s.N.y, fma(Cp.z, s.N.z, s.planeD)));
        float cosN = max0(fma(nz * rs, s.N.z, fma(rs * nx, s.N.x, (rs * ny) * s.N.y)));
        float dz = fabs(pd - s.depth);
        float tPlane = zmul(fabs(dPlane), s.invDepth);          // zmul kept: infinite depth
        float plane = exp2(-500000.0f * (tPlane * tPlane));
        float du = fma(float(s.W), u, -s.gx);
        float dv = fma(float(s.H), v, -s.gy);
        float gauss = exp2(-2.88539f * fma(du, du, dv * dv));
        float wFallback = fmax(0.5f, cosN) * (1.0f / (dz + 1.0f));
        float depthW = sat((1.3333334f * (-0.0f - zmul(dz, s.invDepthFloor))) + 1.0f);   // zmul kept: infinite depth
        float w = (((cosN * cosN) * gauss) * plane) * depthW;
        if (wFallback > r.bestW) { r.best = i; r.bestW = wFallback; }
        if (0.0f < w) {
            uint h = ((i + s.seed) & 0xffffffu) * 12616645u + 1013904223u;
            h = (((h >> 12u) ^ h) & 0xffffffu) * 12616645u + 1289706101u;
            h = (((h >> 12u) ^ h) & 0xffffffu) * 12616645u + 1640531513u;
            float rnd = 5.9604645e-8f * float((h & 16777215u) ^ (h >> 12u));
            float total = w + r.total;
            // the slot with the smallest weight (first of equals, from slot 0)
            uint m = 0u; float mk = r.key[0];
            if (r.key[1] < mk) { m = 1u; mk = r.key[1]; }
            if (r.key[2] < mk) { m = 2u; mk = r.key[2]; }
            if (r.key[3] < mk) { m = 3u; mk = r.key[3]; }
            if (exp2(log2(rnd) * (1.0f / w)) > mk) { r.idx[m] = i; r.key[m] = w; }
            if (rnd < w * (1.0f / total)) r.pick = i;
            r.total = total;
        }
        if (int(pos) >= 0)
            break;
    }
}

// The search: the 2x2 cells about the pixel, then two fallbacks.
template <typename R> static inline void searchGrid(const Search s, thread Reservoir &r)
{
    uint xHi = s.W - 1u, yHi = s.H - 1u;
    uint bx = uint(int(-0.5f + s.gx)), by = uint(int(-0.5f + s.gy));
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            searchCell<R>(s, r, s.W * clampi(j + by, yHi) + clampi(i + bx, xHi));
    if (0.0f == r.total) {
        // nothing usable in the 2x2: the cell under the pixel's neighbour along x, then along y
        uint cx = uint(int(s.gx)), cy = uint(int(s.gy));
        float sx = (0.5f - s.gx) + floor(s.gx);
        uint nx = ((0.0f > sx) ? 0xffffffffu : 0u) + cx + uint(0.0f < sx);
        searchCell<R>(s, r, s.W * clampi(cy, yHi) + clampi(nx, xHi));
        if (0.0f == r.total) {
            float sy = (0.5f - s.gy) + floor(s.gy);
            uint ny = ((0.0f > sy) ? 0xffffffffu : 0u) + cy + uint(0.0f < sy);
            searchCell<R>(s, r, s.W * clampi(ny, yHi) + clampi(cx, xHi));
        }
    }
}

// A filtered lookup in the atlas of octahedral probe maps (8x8 texels a probe, levels 0..3)
// along direction R, for probe normal bits pn.
static inline float3 probeSpecular(_T2fs atlas, sampler smp, uint probe, uint pn, float3 R,
                                   float lodTerm, float atlasSx, float atlasSy)
{
    float a = fma(0.007843138f, float((pn >> 8u) & 255u), -1.0f);
    float b = fma(0.007843138f, float(pn & 255u), -1.0f);
    float c = fma(0.007843138f, float((pn >> 16u) & 255u), -1.0f);
    float rs = rsqrt(fma(c, c, fma(b, b, a * a)));
    float nz = c * rs, na = rs * a, nb = rs * b;
    float s = (0.0f <= nz) ? 1.0f : -1.0f;
    float k = 1.0f / fma(c, rs, s);
    float t1 = na * k;
    float sb = s * nb;
    float t2 = t1 * nb;
    // R in the probe's frame (zmul kept on the products with R: the signs of X and Y are used)
    float X = fma(na, R.z, fma(fma(t1, na, -s), R.y, zmul(t2, R.x)));
    float Y = fma(sb, R.z, fma(s * t2, R.y, zmul(fma(k * nb, sb, -1.0f), R.x)));
    float Z = fma(nz, R.z, fma(na, R.y, zmul(nb, R.x)));
    float ay = fabs(Y), ax = fabs(X);
    float q = zmul(fmin(ay, ax), 1.0f / (5.421011e-20f + fmax(ay, ax)));
    float poly = fma(fma(fma(fma(fma(q, -0.025139097f, 0.041903883f), q, 0.08817707f), q, -0.24733374f), q, 0.0061572017f), q, 0.63622653f);
    float phi = (ay < ax) ? fma(-poly, q, 0.99999595f) : fma(poly, q, 4.0675855e-6f);
    float rad = sqrt(1.0f - fabs(Z));
    float p0 = fma(rad, -phi, rad);
    bool back = 0.0f > Z;
    float ua = as_type<float>(as_type<uint>(back ? fma(-phi, rad, 1.0f) : p0) ^ (0x80000000u & as_type<uint>(Y)));
    float ub = as_type<float>(as_type<uint>(back ? (1.0f - p0) : zmul(phi, rad)) ^ (0x80000000u & as_type<uint>(X)));
    float U = fma(ub + ua, 0.5f, 0.5f);
    float V = fma(ua - ub, 0.5f, 0.5f);

    float lod = fmin(2.0f, log2(fma(8.0f, max0(lodTerm), 1.0f)));
    float fr = fract(lod);
    fr = (fr >= 1.0f) ? 0.99999994f : fr;
    float l0 = fmin(3.0f, floor(lod));
    float l1 = fmin(3.0f, 1.0f + l0);
    float tileX = float(2040u & (probe << 3u));
    float tileY = float(134217720u & (probe >> 5u));
    float3 tap[2];
    for (int j = 0; j < 2; ++j) {
        float l = j == 0 ? l0 : l1;
        float size = float(8u >> (uint(l) & 31u));
        float hi = -0.5f + size;
        float inv = 1.0f / size;
        float2 t = float2(U, V) * size;
        float2 lo2 = fmin(t, 0.5f);
        float2 cl;
        cl.x = (isNaN(t.x) || isNaN(hi)) ? fmin(lo2.x, hi) : fmax(lo2.x, fmin(fmax(t.x, 0.5f), hi));
        cl.y = (isNaN(t.y) || isNaN(hi)) ? fmin(lo2.y, hi) : fmax(lo2.y, fmin(fmax(t.y, 0.5f), hi));
        float2 uv = float2(atlasSx * fma(8.0f * cl.x, inv, tileX), atlasSy * fma(8.0f * cl.y, inv, tileY));
        tap[j] = atlas.sample(smp, uv, level(l)).xyz;
    }
    return fma(tap[1] - tap[0], float3(fr), tap[0]);
}

// Packed probe colour: 9:9:9 mantissas and a 5-bit exponent.
static inline float probeColourScale(_Tbfr t, uint probe) { return exp2(float(int((as_type<uint>(t.read(probe).x) >> 27u) - 24u))); }
static inline float3 probeColourBits(_Tbfr t, uint probe)
{
    uint c = as_type<uint>(t.read(probe).x);
    return float3(float(c & 511u), float((c >> 9u) & 511u), float((c >> 18u) & 511u));
}
static inline float3 probeColour(_Tbfr t, uint probe) { return probeColourBits(t, probe) * probeColourScale(t, probe); }

// What the pixel's shading model lets through from behind (this variant only).
struct Material {
    bool through;           // light from the probes also passes through the surface
    bool altFade;           // the specular fade takes its second pair of constants
    float thin;             // thickness term bending the lobe
    float3 tint;            // what passes through, per channel
};
// feature bits of the 32 shading models
constant uint kModel[32] = {
    0u, 1u, 4u, 2u, 64u, 16u, 128u, 8u, 4096u, 512u, 16384u, 32768u, 98304u, 5u, 32769u, 98305u,
    3u, 4097u, 12u, 44u, 10u, 1058u, 1570u, 576u, 32832u, 33280u, 135168u, 135184u, 262144u, 8224u, 0u, 0u };
static inline float3 profileColour(View profiles, uint i) { return ldf3(profiles, i * 48u + 16u); }
static inline float through1(float e) { return (0.25f * e) * fma(e, e, 3.0f); }
static inline Material material(constant uchar *_rh, uint rb, uint2 at, View B, uint surf)
{
    #define RS(o) ((rb + (o)) >> 5u)
    uint id = 31u & uint(255.0f * _TEX(_T2fs, RS(2240u)).read(at, 0u).w);
    float w = _TEX(_T2fs, RS(2496u)).read(at, 0u).w;
    float a = 1.0f - _TEX(_T2fs, RS(3040u)).read(at, 0u).y;
    View profiles = view(_BUF(RS(1632u)));     // 48 bytes a profile: colour at 16, falloff at 36, 40, 44
    const uint model = kModel[id];
    uint fl = model;
    float3 C = float3(0.0f);    // profile colour, scaled
    uint prof = 0u;
    float p = 0.0f;
    if ((model & 128u) != 0u) {
        p = w;
    } else {
        float4 m = _TEX(_T2fs, RS(3616u)).read(at, 0u);
        if ((model & 9216u) == 0u) {
            if ((model & 5u) == 5u || (model & 32769u) == 32769u || (model & 3u) == 3u || (model & 4097u) == 4097u) {
            } else if ((model & 12u) == 12u) {
                if ((model & 32u) != 0u) {
                    bool deep = 32767u < ((uint(255.0f * m.w) << 8u) + uint(255.0f * m.z));
                    prof = ldu(B, deep ? 1504u : 1508u);
                    C = 0.001f * profileColour(profiles, prof);
                }
                if (0.0f < w) fl |= 16u;
                p = w;
            } else if ((model & 10u) == 10u) {
                if (0.0f < w) fl |= 16u;
                p = w;
            } else if ((model & 32832u) == 32832u) {
            } else if ((model & 4096u) != 0u) {
                if ((model & 131072u) != 0u && (model & 16u) != 0u)
                    p = 0.06666667f * float((uint(255.0f * w) >> 4u) & 15u);
            } else if ((model & 16u) != 0u) {
                p = w;
            } else if ((model & 16896u) != 0u) {
            } else if ((model & 1u) == 0u && model != 0u && 0.0f < w) {
                fl |= 16u;
                p = w;
            }
        } else if ((model & 8192u) == 0u) {
            prof = ldu(B, 1500u);
            float mm = ((8u & uint(255.0f * m.y)) == 0u) ? m.z : 0.0f;
            C = zmul(profileColour(profiles, prof), 0.001f * (1.0f - mm));     // zmul kept: table values
            fl |= 1u;
            a = 1.0f - w;
        } else {
            prof = 127u & uint(255.0f * m.x);
            C = 0.001f * profileColour(profiles, prof);
            fl |= 16u;
            a = 1.0f - w;
            p = m.w;
        }
    }

    float3 T = float3(0.0f);
    float thin = p;
    if ((fl & 32u) == 0u) {
        if ((fl & 128u) == 0u) {
            thin = 0.0f;
            if ((fl & 16u) != 0u) {
                thin = sat(zmul(a, p));                        // zmul kept: texture values
                float y = 0.2f * thin;
                if (0.0f < y) {
                    float t2 = sat(thin + thin);
                    T = float3(through1(exp2((1.0f / fmax(0.0001f, y)) * fma(t2 * t2, 0.09137069f, -0.09617967f))));
                }
            }
        }
    } else if ((0.0f < C.x) || (0.0f < C.y) || (0.0f < C.z)) {
        uint o = prof * 48u;
        float f36 = ldf(profiles, o + 36u), f40 = ldf(profiles, o + 40u), f44 = ldf(profiles, o + 44u);
        float k = -0.48089835f * fma(f44 - f40, exp2(zmul(f36, log2(1.0f - thin))), f40);     // zmul kept: log2(0)
        T.x = through1(exp2(zmul(k, 1.0f / fmax(0.0001f, C.x))));                              // zmul kept: infinite k
        T.y = through1(exp2(zmul(k, 1.0f / fmax(0.0001f, C.y))));
        T.z = through1(exp2(zmul(k, 1.0f / fmax(0.0001f, C.z))));
    }

    uint f2 = (((fl >> 10u) & 1u) == 1u && 1.0f > a) ? (fl & 522239u) : fl;
    uint kind = surf & 7u;
    Material r;
    r.through = !((kind == 4u) || ((f2 & 11264u) != 0u) || ((f2 & 262168u) == 0u) || ((surf & 3u) == 1u));
    r.altFade = r.through && kind == 3u;
    r.thin = thin;
    r.tint = 0.95492953f * T;
    return r;
    #undef RS
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint rb = _ab.ud[4], wb = _ab.ud[5];
    #define RS(o) ((rb + (o)) >> 5u)
    #define WS(o) ((wb + (o)) >> 5u)
    View F = view(_BUF(WS(576u)));            // this pass's constants

    // ---- which pixel: a tile word (x | y << 16) a tile, 8x4 threads a group ----
    uint4 f31 = rowu(F, 31u);
    bool checker = f31.z != 0u;
    View Vw = view(_BUF(WS(96u)));
    float resX = ldf(Vw, 68u), resY = ldf(Vw, 72u), invResX = ldf(Vw, 76u), invResY = ldf(Vw, 80u);
    // this variant's tiles follow one word a 16x16 tile of the screen in the list
    uint tilesX = (uint(resX) + 15u) >> 4u, tilesY = (uint(resY) + 15u) >> 4u;
    uint tile = simd_broadcast_first(as_type<uint>(_TEX(_Tbfr, WS(32u)).read(uint(tilesY * tilesX + (_gid.x >> (checker ? 2u : 3u)))).x));
    uint lx = ((_gid.x << 3u) & 8u) + _lid.x;
    uint ly = (((checker ? 2u : 6u) & _gid.x) << 1u) + _lid.y;
    uint px = (tile & 65535u) + lx;
    uint py = checker ? ((1u & (tile + lx)) + (tile >> 16u)) + (ly << 1u) : (tile >> 16u) + ly;
    uint2 pix = uint2(px, py);
    float4 f1 = rowf(F, 1u);
    float fx = float(px), fy = float(py);
    if (((f1.x + -1.0f) < fx) || ((f1.y + -1.0f) < fy))
        return;

    _T2fs depthTex = _TEX(_T2fs, RS(2752u));
    uint4 f2 = rowu(F, 2u);
    bool packedOut = f2.w != 0u;
    uint outSlot = packedOut ? WS(480u) : WS(448u);
    if (0.0f == depthTex.read(pix, 0u).x) {         // sky
        _TEX(_T2fw, outSlot).write(float4(0.0f), pix);
        return;
    }
    View G = view(_BUF(RS(3936u)));
    uint4 g157 = rowu(G, 157u);
    if (!(g157.z == 0u || g157.w == 0u)) {
        if (as_type<uint>(_TEX(_T2fs, RS(1792u)).read(uint2(px >> 4u, py >> 4u), 0u).x) != 0u) {   // tile masked out
            _TEX(_T2fw, outSlot).write(float4(0.0f), pix);
            return;
        }
    }

    // ---- the pixel: depth, view ray, position, normal ----
    float su = sat((0.5f + fx) * f1.z);
    float sv = sat((0.5f + fy) * f1.w);
    bool depthA = (ldu(F, 20u * 16u + 4u) & 1u) == 0u;
    View A = view(_BUF(RS(896u)));
    View B = view(_BUF(RS(992u)));
    View Cm = view(_BUF(WS(544u)));
    float depthK = ldf(Vw, 8u), depthN = ldf(Vw, 12u) + 1.0f;
    float3 rowX = float3(ldf(Vw, 16u), ldf(Vw, 28u), ldf(Vw, 40u));
    float3 rowY = float3(ldf(Vw, 20u), ldf(Vw, 32u), ldf(Vw, 44u));
    float3 row0 = float3(ldf(Vw, 24u), ldf(Vw, 36u), ldf(Vw, 48u));
    float fpy = resY * sv;
    float fpx = resX * su;
    uint ipy = uint(fpy), ipx = uint(fpx);
    float ndcX = invResX + invResX;                 // (broadcast of a constant in the original)
    float ndcY = -(invResY + invResY);
    float3 ray = fma(rowX, float3(fma(ndcX, 0.5f + float(ipx), -1.0f)), fma(rowY, float3(fma(ndcY, 0.5f + float(ipy), 1.0f)), row0));
    _T2fs depthTexB = _TEX(_T2fs, RS(3008u));
    float zr;
    if (depthA) zr = depthTex.read(uint2(ipx, ipy), 0u).x;
    else        zr = as_type<float>(0x7fffffffu & as_type<uint>(depthTexB.read(uint2(ipx, ipy), 0u).x));
    float depth = zmul(depthK, 1.0f / (depthN - zr));          // zmul kept: 1/0
    float invDepth = 1.0f / depth;
    float3 cam = ldf3(Cm, 12u * 16u);
    float3 P = zmul(ray, depth);                               // zmul kept: infinite depth
    float3 world = P - cam;
    float4 gbuf = _TEX(_T2fs, WS(160u)).read(pix, 0u);
    uint surf = as_type<uint>(_TEX(_T2fs, RS(1856u)).read(uint2(ipx, ipy), 0u).y);
    bool special = 1u == (1u & (surf >> 3u));
    Material mat = material(_rh, rb, uint2(ipx, ipy), B, surf);
    float specialF = special ? 1.0f : 0.0f;
    uint noise = as_type<uint>(_TEX(_Tbfr, RS(1536u)).read(uint(((16256u & (py << 7u)) | (127u & (tile + lx))) | ((f2.z << 14u) & 114688u))).x);
    float3 N = octDecode(gbuf);
    float rough1 = 0.007874016f * float((127u & uint(255.0f * gbuf.w)) & 255u);
    float rough = fmax(0.001f, rough1 * rough1);
    float3 V = zmul(ray, rlen3(ray));                          // zmul kept: zero ray

    // ---- ground fog tint over the result ----
    float2 huv = float2(fma(ldf(B, 1760u), world.x, ldf(B, 1772u)), fma(ldf(B, 1764u), world.y, ldf(B, 1776u)));
    float hA = _TEX(_T2fs, RS(1664u)).sample(_ab.ss[0].s, huv, level(0.0f)).x;
    float hB = _TEX(_T2fs, RS(3424u)).sample(_ab.ss[0].s, huv, level(0.0f)).x;
    float fogScale = ldf(A, 1952u);
    float invFog = 1.0f / fogScale;                 // (broadcast of a constant in the original)
    if ((as_type<uint>(invFog) & 0x7fffffffu) == 0x7f800000u) invFog = as_type<float>(0x7f800000u);   // -inf to +inf
    float fogBase = ldf(B, 1744u);
    float fogA = sat(zmul(invFog, fma(-fogScale, hB, fma(-(ldf(B, 1756u) - fogBase), hA, world.z - fogBase) - ldf(A, 1988u))));
    float fogB = sat(zmul(hB, ldf(A, 1956u)));
    float fogMix = max0((1.0f - specialF) - sat(fma(depth, ldf(A, 1944u), ldf(A, 1948u))));
    float3 tintLo = ldf3(A, 1960u), tintHi = ldf3(A, 1972u);
    float3 tint = fma(tintHi - tintLo, float3(fogMix), tintLo);
    float3 occl = fma(fma(1.0f - tint, float3(fogA), -1.0f + tint), float3(fogB), float3(1.0f));

    // ---- where the pixel falls in the probe grid (jittered, pulled in where the jittered pixel leaves the plane) ----
    float4 f6 = rowf(F, 6u);
    float jy = f6.z * (((0.00390625f * (0.5f + float((noise >> 8u) & 255u))) * 2.0f) + -1.0f);
    float jx = f6.z * (((0.00390625f * (0.5f + float(noise & 255u))) * 2.0f) + -1.0f);
    float cell = float(ldu(A, 1804u));              // pixels a probe cell
    uint jpy = uint((cell * jy) + fpy);
    uint jpx = uint((cell * jx) + fpx);
    float3 ray2 = fma(rowX, float3(fma(ndcX, 0.5f + float(jpx), -1.0f)), fma(rowY, float3(fma(ndcY, 0.5f + float(jpy), 1.0f)), row0));
    float zr2;
    if (depthA) zr2 = depthTex.read(uint2(jpx, jpy), 0u).x;
    else        zr2 = as_type<float>(0x7fffffffu & as_type<uint>(depthTexB.read(uint2(jpx, jpy), 0u).x));
    float depth2 = zmul(depthK, 1.0f / (depthN - zr2));
    float planeD = fma(-P.z, N.z, -fma(P.x, N.x, zmul(P.y, N.y)));
    float3 P2 = zmul(ray2, depth2);
    float off2 = zmul(fabs(fma(P2.x, N.x, fma(P2.y, N.y, fma(P2.z, N.z, planeD)))), invDepth);
    float conf = fma(exp2(-10000.0f * (off2 * off2)), 0.75f, 0.25f);
    float invCell = 1.0f / cell;

    Search s;
    s.probes = view(_BUF(RS(1120u)));
    s.W = ldu(A, 1796u); s.H = ldu(A, 1800u);
    s.layers = int(f31.y);
    s.invW = invResX; s.invH = invResY;
    s.rowX = rowX; s.rowY = rowY; s.row0 = row0;
    s.N = N; s.planeD = planeD;
    s.depth = depth; s.invDepth = invDepth; s.invDepthFloor = 1.0f / fmax(1e-5f, depth);
    s.gy = fma(conf, jy, zmul(fpy, invCell));
    s.gx = fma(conf, jx, zmul(fpx, invCell));
    s.seed = as_type<uint>(0.00390625f * (0.5f + float((noise >> 16u) & 255u)));

    Reservoir r;
    for (int k = 0; k < 4; ++k) { r.idx[k] = 0xffffffffu; r.key[k] = 0.0f; }
    r.best = 0xffffffffu; r.bestW = 0.0f; r.pick = 0xffffffffu; r.total = 0.0f;

    if (s.layers >= 1) {
        // Every cell index is below W * H * layers (cells are clamped into the grid, layers are capped at
        // 4096). When the grid's sizes are sane and that many 12-byte records fit in the view, no load of
        // the search can lie past it and the bare loads are the bounded ones.
        const bool searchRoomy = s.W - 1u < 65535u && s.H - 1u < 65535u
            && ulong(s.W * s.H) * ulong(min(s.layers, 4096)) * 3ul <= ulong(s.probes.n);
        if (searchRoomy) searchGrid<RecBare>(s, r);
        else             searchGrid<RecBounded>(s, r);
    }
    uint probe = (r.pick != 0xffffffffu) ? r.pick : r.best;
    bool none = 0.0f == r.total;

    // ---- bent normal from the normals around the pixel ----
    _T2fs normTex = _TEX(_T2fs, RS(3200u));
    float3 n0 = fma(normTex.read(pix, 0u).xyz, float3(2.0f), float3(-1.0f));
    float3 nSum = n0;
    float lSum = len3(n0);
    float wSum = 1.0f;
    const uint2 nb4[4] = { uint2(px + 1u, py), uint2(px - 1u, py), uint2(px, py + 1u), uint2(px, py - 1u) };
    for (int k = 0; k < 4; ++k) {
        float3 n = fma(normTex.read(nb4[k], 0u).xyz, float3(2.0f), float3(-1.0f));
        float w = (0.0f < fma(N.z, n.z, fma(N.x, n.x, zmul(N.y, n.y)))) ? 0.8f : 0.0f;
        wSum = wSum + w;
        nSum = fma(float3(w), n, nSum);
        lSum = fma(w, len3(n), lSum);
    }
    float invW = 1.0f / wSum;
    float3 nAvg = nSum * invW;
    float bentLen0 = lSum * invW;
    float3 bent = zmul(zmul(nAvg, bentLen0), rlen3(nAvg));     // zmul kept: zero average normal
    float bentLen = len3(bent);

    float3 dir = N;
    float coneT = -1.0f;
    float bentW = bentLen;
    if (1.0f > bentLen) {
        float kNear = sat(zmul(zmul(resY, zmul(0.05f, ldf(Cm, 5u * 16u + 4u))), invDepth));
        float4 f14 = rowf(F, 14u);
        float e = special ? f14.y : as_type<float>(f31.w);
        float pw = exp2(zmul(fma(e - f14.x, kNear, f14.x), log2(bentLen)));    // zmul kept: log2(0)
        float bend = ldf(F, 13u * 16u + 12u);
        if (mat.through)                                       // a surface light passes through bends less or more
            bend = fma(ldf(F, 15u * 16u + 8u) - bend, sat(mat.thin + mat.thin), bend);
        float m = fma(bend, -1.0f + pw, 1.0f);
        if (0.0f < m) {
            float ip = 1.0f / pw;
            float3 D = fma(fma(float3(ip), -bent, N), float3(m), zmul(bent, ip));
            dir = zmul(D, rlen3(D));
        }
        coneT = sat(1.0f - m);
        bentW = pw;
    }

    // ---- SH basis: a clamped-cosine lobe narrowed by coneT ----
    float t2 = coneT * coneT;
    float band0 = fma(-coneT, coneT, 1.0f);
    float band1 = 0.48860252f * fma(-t2, coneT, 1.0f);
    float band2 = fma(3.0f, fma(-t2, t2, 1.0f), -(band0 + band0));
    float kx = zmul(0.8580855f, dir.x);
    ShBasis sb;
    sb.c0 = 0.886227f * band0;
    sb.y = zmul(zmul(2.0943952f, dir.y), band1);
    sb.z = zmul(zmul(2.0943952f, dir.z), band1);
    sb.x = zmul(zmul(2.0943952f, dir.x), band1);
    sb.xz = zmul(zmul(kx, dir.z), band2);
    sb.xy = zmul(zmul(kx, dir.y), band2);
    sb.x2y2 = zmul(zmul(0.42904276f, fma(dir.x, dir.x, -(dir.y * dir.y))), band2);
    sb.yz = zmul(zmul(zmul(0.8580855f, dir.y), dir.z), band2);
    sb.z2 = zmul(fma(dir.z * dir.z, 0.7431239f, -0.24770796f), band2);

    // ---- irradiance: the four picks, weighted; else the best single probe ----
    View shBuf = view(_BUF(RS(1056u)));
    float3 acc = float3(0.0f);
    float accW = 0.0f;
    for (int k = 0; k < 4; ++k) {
        float w = r.key[k];
        if (0.0f < w && r.idx[k] != 0xffffffffu) {
            float3 c = max0(shEval(shBuf, r.idx[k], sb));
            c = select(c, sqrt(c), 1.0f < c);
            accW = w + accW;
            acc = fma(c, float3(w), acc);
        }
    }
    View E = view(_BUF(RS(736u)));
    float3 irr;
    if (0.0f < accW) {
        float3 c = zmul(acc, 1.0f / accW);                     // zmul kept: denormal weight
        c = select(c, c * c, 1.0f < c);
        irr = zmul(0.31830987f * c, ldf(E, 0u));
    } else {
        irr = zmul(0.31830987f * max0(shEval(shBuf, probe, sb)), ldf(E, 0u));
    }

    // ---- light through the surface: the picked probes' colour, tinted by the material ----
    if (mat.through) {
        _Tbfr colours = _TEX(_Tbfr, WS(128u));
        float3 sum = float3(0.0f);
        float sumW = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float w = r.key[k];
            if (0.0f < w) {
                sum = fma(float3(probeColourScale(colours, r.idx[k]) * w), probeColourBits(colours, r.idx[k]), sum);
                sumW = w + sumW;
            }
        }
        float3 c = (0.0f < sumW) ? zmul(sum, 1.0f / sumW)      // zmul kept: denormal weight
                                 : probeColour(colours, probe);
        irr = fma(float3(ldf(E, 0u)), zmul(c, mat.tint), irr); // zmul kept: infinite tint
    }

    // ---- ambient and sky terms ----
    float4 f26 = rowf(F, 26u);
    float nearF = sat(fma(depth, f26.x, f26.y));
    float distF = fma(ldf(F, 29u * 16u + 8u), sat(fma(depth, f26.z, f26.w)) - nearF, nearF);
    float3 col = fma(ldf3(A, 2016u), float3(zmul(distF, specialF)), irr);
    float skyGain = ldf(A, 1860u);
    if (!(skyGain <= 0.0f)) {
        float4 f27 = rowf(F, 27u);
        float4 g138 = rowf(G, 138u), g139 = rowf(G, 139u), g141 = rowf(G, 141u), g180 = rowf(G, 180u);
        float hf = exp2(zmul(ldf(A, 1868u), log2(sat(fma(world.z, f27.x, f27.y)))));
        float up = 0.1f - N.z;
        float3 sk = _TEX(_T2fs, RS(2944u)).sample(_ab.ss[1].s,
            float2(fma(g139.z, world.x, g139.x), fma(g139.w, world.y, g139.y)), level(zmul(g138.w, sat(1.0f - hf)))).xyz;
        float gain = zmul(skyGain, zmul(distF, bentW));
        float shape = fma(sat(1.0f - up), hf, sat(up));
        float3 sky = zmul(zmul(ldf3(B, 1276u), fma(sk, float3(gain), g180.yzw)), shape);
        float m = 1.0f;
        if (!(g141.z == -1.0f)) {
            float dx = world.x - g141.x, dy = world.y - g141.y;
            float q = sat(zmul(fma(g141.z, sqrt(fma(dx, dx, dy * dy)), -g141.w), 1.0f / (1.0f - g141.w)));
            m = fma(q * q, (-2.0f * q) + 3.0f, 0.0001f);
        }
        col = fma(sky, float3(m), col);
    }
    float3 result = zmul(zmul(col, occl), ldf(E, 4u));

    if (!packedOut) {
        _TEX(_T2fw, outSlot).write(float4(result, 0.0f), pix);
    } else {
        // shared-exponent 9:9:9:5, written as bits
        float3 lo = fmin(result, 0.0f);
        float3 c;
        c.x = isNaN(result.x) ? fmin(lo.x, 65408.0f) : fmax(lo.x, fmin(fmax(result.x, 0.0f), 65408.0f));
        c.y = isNaN(result.y) ? fmin(lo.y, 65408.0f) : fmax(lo.y, fmin(fmax(result.y, 0.0f), 65408.0f));
        c.z = isNaN(result.z) ? fmin(lo.z, 65408.0f) : fmax(lo.z, fmin(fmax(result.z, 0.0f), 65408.0f));
        float mx = fmax(fmax(fmax(1.5258789e-5f, c.x), c.y), c.z);
        uint e = 0x7f800000u & (125845504u + as_type<uint>(mx));
        float ef = as_type<float>(e);
        uint bits = (((as_type<uint>(ef + c.z) << 18u) | ((e << 4u) + 268435456u)) | (as_type<uint>(ef + c.y) << 9u)) | (511u & as_type<uint>(ef + c.x));
        _TEX(_T2fw, outSlot).write(float4(as_type<float>(bits)), pix);
    }

    // ---- per-pixel code for the filter passes: probe validity, bent-normal agreement, "no probe" ----
    uint probeMeta = as_type<uint>(_TEX(_Tbfr, RS(1472u)).read(uint(probe)).y);
    uint pflags = as_type<uint>(_TEX(_T2fs, WS(256u)).read(pix, 0u).y);
    float3 db = zmul(dir, bentLen);
    float agree = sat(zmul(1.1764705f, fma(db.z, N.z, fma(db.x, N.x, zmul(db.y, N.y)))));
    uint code = (uint(15.0f * exp2(zmul(ldf(F, 8u * 16u), log2(fma(-0.003921569f, float(probeMeta), 1.0f))))) | (none ? 128u : 0u))
              | (uint(7.0f * agree) << 4u);
    _TEX(_T2fw, WS(352u)).write(float4(as_type<float>(code), 0.0f, 0.0f, 0.0f), pix);

    _T2fs atlas = _TEX(_T2fs, RS(2528u));
    if ((pflags & 4u) == 0u) {
        _TEX(_T2fw, WS(384u)).write(float4(0.0f), pix);
    } else {
        // specular from the probe's octahedral map, along the reflection off the second normal
        float th = fmin(10.0f, 0.02f * depth);
        float4 g2 = _TEX(_T2fs, WS(320u)).read(pix, 0u);
        uint pn = ldu(s.probes, (probe * 12u) + 8u);
        float r2 = fmax(0.001f, g2.w * g2.w);
        float3 n2 = octDecode(g2);
        float4 f14 = rowf(F, 14u);
        float lodK = ldf(F, 16u * 16u + 4u);
        float d2 = -(fma(V.z, n2.z, fma(V.x, n2.x, zmul(V.y, n2.y))) * 2.0f);
        float3 R = fma(n2, float3(d2), V);
        float3 spec = probeSpecular(atlas, _ab.ss[0].s, probe, pn, R, fma(lodK, r2, -0.125f), ldf(A, 1812u), ldf(A, 1816u));
        float ep = exp2(1.442695f * th), en = exp2(fma(-1.442695f, th, 0.0f));
        float tanhD = sat((ep - en) * (1.0f / (ep + en)));
        float fadeExp;
        if (mat.altFade) { float4 f15 = rowf(F, 15u); fadeExp = fmax(f15.x, zmul(f15.y, tanhD * tanhD)); }
        else             fadeExp = fmax(f14.z, zmul(f14.w, tanhD * tanhD));
        float fade = exp2(zmul(log2(sat(agree)), fadeExp));
        _TEX(_T2fw, WS(384u)).write(float4(zmul(spec, fade), 0.0f), pix);
    }
    if (1u == (1u & (pflags >> 3u))) {
        uint pn = ldu(s.probes, (probe * 12u) + 8u);
        float d2 = -(fma(V.z, N.z, fma(V.x, N.x, zmul(V.y, N.y))) * 2.0f);
        float3 R = fma(float3(d2), N, V);
        float3 spec = probeSpecular(atlas, _ab.ss[0].s, probe, pn, R, fma(ldf(F, 16u * 16u + 4u), rough, -0.125f), ldf(A, 1812u), ldf(A, 1816u));
        _TEX(_T2fw, WS(416u)).write(float4(spec, 0.0f), pix);
    }

    // ---- half resolution: the probe's packed data with the depth offset to it, by the even pixels ----
    if (0u == (1u & (px | py))) {
        uint ppos = ldu(s.probes, probe * 12u);
        float pdepth = ldf(s.probes, probe * 12u + 4u);
        float g172w = ldf(G, 172u * 16u + 12u);
        uint pdat = as_type<uint>(_TEX(_Tbfr, uint(wb >> 5u)).read(uint(probe)).x);
        float pz = fma(rowX.z, fma(ndcX, 0.5f + float(8191u & ppos), -1.0f), fma(fma(ndcY, 0.5f + float((ppos >> 13u) & 8191u), 1.0f), rowY.z, row0.z));
        float dzp = fma(-pz, pdepth, P.z);
        uint o = uint(63.0f * sat(zmul(fma(g172w, sat(0.015873017f * float((63u & pdat) & 255u)), dzp), 1.0f / g172w)));
        o |= uint(31.0f * sat(0.032258064f * float(((pdat >> 6u) & 31u) & 255u))) << 6u;
        o |= uint(31.0f * sat(0.032258064f * float(((pdat >> 11u) & 31u) & 255u))) << 11u;
        _TEX(_T2fw, WS(512u)).write(float4(as_type<float>(o)), uint2((px + 1u) >> 1u, (py + 1u) >> 1u));
    }
    #undef RS
    #undef WS
}
