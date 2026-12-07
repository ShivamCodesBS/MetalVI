// CS_RayPrePass_Opaque_SSR (7168dd781ca7efb9), hand-written.
// Interface (main0 signature, resource table layout, 8x8x1 groups) is the translator's; see
// RayPrePass_Opaque_SSR.md for what every slot is and for each place the arithmetic departs.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- buffer access, bounded as the game's checked loads are ------------------------------------
static inline uint ldu(constant _Buf *b, uint o) {
    uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}
static inline float ldf(constant _Buf *b, uint o) { return as_type<float>(ldu(b, o)); }
static inline uint4 rowu(constant _Buf *b, uint r) { return uint4(ldu(b, r * 16u), ldu(b, r * 16u + 4u), ldu(b, r * 16u + 8u), ldu(b, r * 16u + 12u)); }
static inline float4 rowf(constant _Buf *b, uint r) { return as_type<float4>(rowu(b, r)); }
static inline void atomic_add(constant _Buf *b, uint off, uint n) {
    if (ulong(off) + 4ul <= (b->meta & 0xfffffffful))
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(b->p + (off & ~3u)), n, memory_order_relaxed);
}

// ---- arithmetic helpers --------------------------------------------------------------------------
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's multiply: a zero operand wins over an infinity.
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// The console's min / max: of two zeros the result takes the sign bits OR-ed (min) / AND-ed (max).
static inline float cmin(float a, float b) {
    uint u = as_type<uint>(a) | as_type<uint>(b);
    return ((u & 0x7fffffffu) == 0u) ? as_type<float>(u) : fmin(a, b);
}
static inline float cmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float max0(float x) { return (x == 0.0f) ? 0.0f : fmax(x, 0.0f); }
static inline float dot3(float3 a, float3 b) { return a.z * b.z + (a.x * b.x + a.y * b.y); }
static inline float len2(float3 v) { return v.z * v.z + (v.x * v.x + v.y * v.y); }
static inline float3 nlerp(float3 a, float3 b, float w) { float3 v = (b - a) * w + a; return v * rsqrt(len2(v)); }
static inline uint m24(uint x) { return x & 0xffffffu; }
static inline uint mix16(uint x) { return (x >> 16u) ^ x; }
static inline uint mix12(uint x) { return (x >> 12u) ^ x; }

// 24 bits of three 8-bit channels.
static inline uint pack24(float3 c) { return uint(255.0f * c.x) | (uint(255.0f * c.y) << 8u) | (uint(255.0f * c.z) << 16u); }
// Octahedral unit vector from two signed coordinates.
static inline float3 octa(float a, float b) {
    float nz = (1.0f - fabs(a)) - fabs(b);
    float fold = sat(-nz);
    float y = b + ((0.0f <= b) ? -fold : fold);
    float x = a + ((0.0f <= a) ? -fold : fold);
    float inv = rsqrt(nz * nz + (x * x + y * y));
    return float3(x * inv, y * inv, nz * inv);
}
// ... packed as 12 + 12 bits.
static inline float3 octa24(uint bits) {
    return octa((0.00024420026f * float(bits & 4095u)) * 2.0f + -1.0f, (0.00024420026f * float((bits >> 12u) & 4095u)) * 2.0f + -1.0f);
}

// cos and sin of an angle, with the console's range reduction (exact zeros at quarter turns).
static inline float2 cos_sin(float angle) {
    float turns = 0.15915494f * angle;
    float f = turns - trunc(turns);
    float r = (f == 0.0f) ? f : f - rint(f);
    float a = r * 6.2831855f;
    float ar = fabs(r);
    return float2(ar == 0.25f ? 0.0f : cos(a), ar == 0.5f ? 0.0f : sin(a));
}

// 2x2 sub-pixel pick for the half-resolution pass (LCG chain, frame seed in G[32].xy).
static inline uint2 jitter_bits(uint bx, uint by, uint2 seed) {
    uint a = by * 1664525u + 1013904223u;
    uint c = (a + bx) * 1664525u + 1013904223u;
    uint e = mix16(c * 1664525u + a);
    uint f = mix16(c) + e * 1664525u;
    uint g = f * 1664525u + e;
    return uint2((mix16(f) + seed.x) & 1u, (mix16(g) + seed.y) & 1u);
}

// 24-bit random integer for the march start offset and the dithers.
static inline uint march_rand(uint x, uint y, uint frame) {
    uint hx = 12616645u * m24(x) + 1013904223u;
    uint hy = 12616645u * m24(y) + 1013904223u;
    uint hf = 12616645u * (frame & 7u) + 1013904223u;
    uint p = m24(hy) * m24(hf) + hx;
    uint q = m24(p) * m24(hf) + hy;
    uint r = m24(p) * m24(q) + hf;
    return (m24(mix12(q)) * m24(mix12(r)) + mix12(p)) & 0xffffffu;
}

// Texel coordinate clamps of the two depth sources (float for the plain one, integer for the other).
static inline uint fclamp(int v, float lim) {
    float x = float(v);
    float lo = fmin(x, 0.0f);
    bool nanLim = (as_type<uint>(lim) & 0x7fffffffu) > 0x7f800000u;
    return uint(nanLim ? fmin(lo, lim) : fmax(lo, fmin(fmax(x, 0.0f), lim)));
}
static inline uint iclamp(int v, int lim) { return uint(max(min(v, 0), min(max(v, 0), lim))); }

// Material class (5 bits of the G-buffer) to feature bits.
static inline uint material_flags(uint id) {
    const uint table[32] = {0u, 1u, 4u, 2u, 64u, 16u, 128u, 8u, 4096u, 512u, 16384u, 32768u, 98304u, 5u, 32769u, 98305u,
                            3u, 4097u, 12u, 44u, 10u, 1058u, 1570u, 576u, 32832u, 33280u, 135168u, 135184u, 262144u, 8224u, 0u, 0u};
    return table[id & 31u];
}

// Radiance word of the history target: three 8-bit mantissas with a sign bit each, one shared exponent.
static inline uint pack_radiance(float3 c) {
    float3 a = as_type<float3>(as_type<uint3>(c) & uint3(0x7fffffffu));
    float3 lo = fmin(a, 0.0f);
    a = select(fmax(lo, fmin(fmax(a, 0.0f), 65408.0f)), fmin(lo, 65408.0f), (as_type<uint3>(a) & uint3(0x7fffffffu)) > uint3(0x7f800000u));
    float mx = fmax(fmax(fmax(1.5258789e-5f, a.x), a.y), a.z);
    uint signs = (!(0.0f <= c.x) ? 1u : 0u) | ((0.0f <= c.y) ? 0u : 512u) | ((0.0f <= c.z) ? 0u : 262144u);
    uint e = 0x7f800000u & (125845504u + as_type<uint>(mx));
    float E = as_type<float>(e);
    uint hi = (as_type<uint>(E + a.z) << 18u) | ((e << 4u) + 268435456u) | (as_type<uint>(E + a.y) << 9u);
    return signs | (510u & as_type<uint>(E + a.x)) | (4294704128u & hi);
}

struct Camera {
    float lin, far1;        // depth linearisation: lin / (far1 - depth)
    float3 ax, ay, a0;      // view ray = a0 + ax * ndc.x + ay * ndc.y
    float w, h, iw, ih;
};
static inline float ndc_x(Camera cam, int x) { return (cam.iw * (0.5f + float(x))) * 2.0f + -1.0f; }
static inline float ndc_y(Camera cam, int y) { return (cam.ih * (0.5f + float(y))) * -2.0f + 1.0f; }

// Height of the water column record: from the two water depth targets, or -1000 when there is none.
static inline float water_height(float a, float b, float rayZ, Camera cam, float c880, float origin) {
    bool above = b > a;
    bool known = (0.0f < a) ? above : ((0.0f < b) ? above : true);
    if (known) return ((0.0f < a) ? above : ((0.0f < b) && above)) ? c880 : -1000.0f;
    return fma(zmul(cam.lin, 1.0f / (cam.far1 - a)), rayZ, -origin);
}

struct Pixel {
    uint weight;    // added to the tile's fallback counter (0 none)
    bool listed;    // counted in list G[47].x
    bool unlisted;  // counted in list G[39].x
    bool stopped;   // left at the march loop's 4096-iteration cap: wrote nothing after it, counts nowhere
};

// Face normal from the depth cross around the pixel: the smoother neighbour on each axis.
static float3 face_normal(constant uchar *_rh, uint gT, bool altDepth, Camera cam, uint fx, uint fy, float depth, float3 ray, float3 pos)
{
    const int x = int(fx), y = int(fy);
    float L2, L1, R1, R2, U2, U1, D1, D2;
    const float w1 = cam.w + -1.0f, h1 = cam.h + -1.0f;
    if (!altDepth) {
        _T2fs t = _TEX(_T2fs, (gT + 3008u) >> 5u);
        const uint xc = fclamp(x, w1), yc = fclamp(y, h1);
        L2 = t.read(uint2(fclamp(x - 2, w1), yc), 0u).x;
        L1 = t.read(uint2(fclamp(x - 1, w1), yc), 0u).x;
        R1 = t.read(uint2(fclamp(x + 1, w1), yc), 0u).x;
        R2 = t.read(uint2(fclamp(x + 2, w1), yc), 0u).x;
        U2 = t.read(uint2(xc, fclamp(y - 2, h1)), 0u).x;
        U1 = t.read(uint2(xc, fclamp(y - 1, h1)), 0u).x;
        D1 = t.read(uint2(xc, fclamp(y + 1, h1)), 0u).x;
        D2 = t.read(uint2(xc, fclamp(y + 2, h1)), 0u).x;
    } else {
        _T2fs t = _TEX(_T2fs, (gT + 3232u) >> 5u);
        const int wi = int(w1), hi = int(h1);
        const uint xc = iclamp(x, wi), yc = iclamp(y, hi);
        L2 = fabs(t.read(uint2(iclamp(x - 2, wi), yc), 0u).x);
        L1 = fabs(t.read(uint2(iclamp(x - 1, wi), yc), 0u).x);
        R1 = fabs(t.read(uint2(iclamp(x + 1, wi), yc), 0u).x);
        R2 = fabs(t.read(uint2(iclamp(x + 2, wi), yc), 0u).x);
        U2 = fabs(t.read(uint2(xc, iclamp(y - 2, hi)), 0u).x);
        U1 = fabs(t.read(uint2(xc, iclamp(y - 1, hi)), 0u).x);
        D1 = fabs(t.read(uint2(xc, iclamp(y + 1, hi)), 0u).x);
        D2 = fabs(t.read(uint2(xc, iclamp(y + 2, hi)), 0u).x);
    }
    // How far the centre is from the depth extrapolated out of each pair.
    const float eL = (L2 * L1) * (1.0f / (L2 * 2.0f + -L1)) + -depth;
    const float eR = (R1 * R2) * (1.0f / (R2 * 2.0f + -R1)) + -depth;
    const float eU = (U2 * U1) * (1.0f / (U2 * 2.0f + -U1)) + -depth;
    const float eD = (D1 * D2) * (1.0f / (D2 * 2.0f + -D1)) + -depth;
    const float nx = ndc_x(cam, x), ny = ndc_y(cam, y);

    float3 dH, dV;
    if (fabs(eL) < fabs(eR)) {
        float3 q = cam.a0 + (cam.ax * ndc_x(cam, x - 1) + cam.ay * ny);
        dH = (-q) * (cam.lin * (1.0f / (cam.far1 - L1))) + pos;
    } else {
        float3 q = cam.a0 + (cam.ax * ndc_x(cam, x + 1) + cam.ay * ny);
        dH = q * (cam.lin * (1.0f / (cam.far1 - R1))) + (-pos);
    }
    if (fabs(eU) < fabs(eD)) {
        float3 q = cam.a0 + (cam.ay * ndc_y(cam, y - 1) + cam.ax * nx);
        dV = (-q) * (cam.lin * (1.0f / (cam.far1 - U1))) + pos;
    } else {
        float3 q = cam.a0 + (cam.ay * ndc_y(cam, y + 1) + cam.ax * nx);
        dV = q * (cam.lin * (1.0f / (cam.far1 - D1))) + (-pos);
    }
    float3 c = float3(dH.y * dV.z - dH.z * dV.y, dH.z * dV.x - dH.x * dV.z, dH.x * dV.y - dH.y * dV.x);
    c = c * rsqrt(len2(c));
    return (-c) * rsqrt(len2(c));
}

// The normal the material shades with, as far as this pass needs it (only to compare with N).
static float3 material_normal(constant uchar *_rh, constant _AB &_ab, uint gT, Camera cam, uint fx, uint fy, uint mf, uint surfBits, float3 gN)
{
    const uint2 at = uint2(fx, fy);
    if ((mf & 128u) != 0u) {
        if ((surfBits & 7u) == 5u) return gN;
        float4 t = _TEX(_T2fs, (gT + 3872u) >> 5u).read(at, 0u);
        return octa(t.z * 2.0f + -1.0f, t.w * 2.0f + -1.0f);
    }
    if ((mf & 9216u) == 0u) return gN;

    const uint idx = uint(cam.w * float(fy) + float(fx));
    const uint pixBit = (1u << (idx & 31u)) & as_type<uint>(_TEX(_Tbfr, (gT + 384u) >> 5u).read(idx >> 5u).x);
    const bool blendOn = ((uint(255.0f * _TEX(_T2fs, (gT + 3264u) >> 5u).read(at, 0u).x) >> 6u) & 1u) != 0u;
    const float4 mat = _TEX(_T2fs, (gT + 3872u) >> 5u).read(at, 0u);
    const float4 second = _TEX(_T2fs, (gT + 2976u) >> 5u).read(at, 0u);
    const float3 N2 = octa24(pack24(second.xyz));
    const float blendW = 1.0f - second.w;

    if ((mf & 8192u) != 0u) {
        if (!(((uint(255.0f * mat.x) & 128u) | pixBit) != 0u && blendOn && ((mf & 1024u) | pixBit) != 0u)) return gN;
        if (pixBit != 0u) return nlerp(gN, nlerp(gN, N2, blendW), blendW);
        return nlerp(gN, N2, 0.0f);
    }

    // Detail-mapped materials: a tangent frame from the material table.
    const uint u = uint(255.0f * mat.y);
    const uint matIdx = ((u << 8u) & 1792u) | uint(255.0f * mat.x);
    const float strength = ((u & 8u) == 0u) ? mat.z : 0.0f;
    float3 perturbed = gN, base = gN;
    if (matIdx != 2047u) {
        constant _Buf *table = _BUF((gT + 1152u) >> 5u);
        constant _Buf *D = _BUF((gT + 4192u) >> 5u);
        const uint o = matIdx * 32u;
        const float3 T0 = float3(ldf(table, o), ldf(table, o + 4u), ldf(table, o + 8u));
        const float3 T1 = float3(ldf(table, o + 12u), ldf(table, o + 16u), ldf(table, o + 20u));
        float3 U = (-T1) * dot3(T0, T1) + T0;
        U = U * rsqrt(len2(U));
        float3 W = float3(T0.y * T1.z - T0.z * T1.y, T0.z * T1.x - T0.x * T1.z, T0.x * T1.y - T0.y * T1.x);
        W = W * rsqrt(len2(W));
        const float4 uvw = _TEX(_T2fs, (gT + 2656u) >> 5u).read(at, 0u);
        if (1.0f > mat.z) {
            const float4 d3 = rowf(D, 3u);
            const float4 s = _TEX(_T2fs, (gT + 1600u) >> 5u).sample(_ab.ss[0].s, float2(d3.w * uvw.y, d3.w * uvw.z), level(0.0f));
            const float a = d3.z * (s.y * 2.0f + -1.0f), b = d3.z * (s.x * 2.0f + -1.0f);
            const float3 v = (1.0f - mat.z) * (U * b + W * a) + gN;
            perturbed = rsqrt(len2(v)) * v;
        }
        if (0.019607844f < strength) {
            const float4 d5 = rowf(D, 5u);
            const float ex = uvw.y * 2.0f + -1.0f, ey = uvw.z * 2.0f + -1.0f;
            const float3 dv = ex * U + ey * W;
            const float amount = sat(sqrt(ex * ex + ey * ey) * d5.x);
            const float3 m = d5.y * (dv * (-rsqrt(len2(dv))) + (-T1)) + T1;
            float3 v = (T1 - m) * exp2(d5.z * log2(amount)) + m;
            v = v * rsqrt(len2(v));
            base = nlerp(gN, v, strength);
        }
    }
    if (!blendOn) return base;
    return nlerp(base, nlerp(perturbed, N2, blendW), blendW);
}

// One active pixel: direction, march, the per-pixel outputs. Returns what the counters need.
static Pixel trace_pixel(constant uchar *_rh, constant _AB &_ab, uint px, uint py, uint fx, uint fy,
                         float4 res, bool halfRes, uint flags)
{
    const uint gT = _ab.ud[4], vT = _ab.ud[5], variant = _ab.ud[6];
    constant _Buf *G = _BUF((gT + 4128u) >> 5u);
    constant _Buf *G2 = _BUF((gT + 4224u) >> 5u);
    constant _Buf *C = _BUF((gT + 896u) >> 5u);
    constant _Buf *View = _BUF((vT + 64u) >> 5u);
    constant _Buf *Proj = _BUF((vT + 576u) >> 5u);
    sampler smp = _ab.ss[1].s;
    const uint2 at = uint2(fx, fy), out = uint2(px, py);

    Camera cam;
    cam.lin = ldf(View, 8u);
    cam.far1 = ldf(View, 12u) + 1.0f;
    cam.ax = float3(ldf(View, 16u), ldf(View, 28u), ldf(View, 40u));
    cam.ay = float3(ldf(View, 20u), ldf(View, 32u), ldf(View, 44u));
    cam.a0 = float3(ldf(View, 24u), ldf(View, 36u), ldf(View, 48u));
    cam.w = ldf(View, 68u); cam.h = ldf(View, 72u); cam.iw = ldf(View, 76u); cam.ih = ldf(View, 80u);

    const uint4 g24 = rowu(G, 24u);
    const uint frame = g24.x;
    const bool altSource = g24.z != 0u;

    // View ray, position.
    const float cx = 0.5f + float(fx), cy = 0.5f + float(fy);
    const float ndcX = (cam.iw * cx) * 2.0f + -1.0f, ndcY = (cam.ih * cy) * -2.0f + 1.0f;
    const float3 ray = cam.a0 + (cam.ax * ndcX + cam.ay * ndcY);
    const float rayZf = fma(cam.ax.z, fma(cx + cx, cam.iw, -1.0f), fma(cam.ay.z, fma(-(cy + cy), cam.ih, 1.0f), cam.a0.z));
    const float depth = altSource ? fabs(_TEX(_T2fs, (gT + 3232u) >> 5u).read(at, 0u).x)
                                  : _TEX(_T2fs, (gT + 3008u) >> 5u).read(at, 0u).x;
    const float depthT = cam.lin * (1.0f / (cam.far1 - depth));
    const float3 pos = ray * depthT;
    const float3 Vd = ray * rsqrt(len2(ray));

    // Surface: normal, roughness, material class, flags.
    const float4 surf = _TEX(_T2fs, (vT + 256u) >> 5u).read(at, 0u);
    const float3 N = octa24(pack24(surf.xyz));
    const float rough = surf.w;
    const float alpha = fmax(0.001f, rough * rough);
    const uint surfBits = as_type<uint>(_TEX(_T2fs, (gT + 1792u) >> 5u).read(at, 0u).y);
    const uint type = (flags >> 4u) & 7u;
    const bool bit7 = ((flags >> 7u) & 1u) == 1u;

    // Coarse per-row bit masks (one bit a row of 16).
    const uint mx = min(ldu(C, 900u) + 0xffffffffu, fx), my = min(ldu(C, 904u) + 0xffffffffu, fy >> 4u);
    const uint rowBit = 1u << (fy & 15u);
    const bool water = (as_type<uint>(_TEX(_T2fs, (gT + 1920u) >> 5u).read(uint2(mx, my), 0u).x) & rowBit) != 0u;

    const float heightOrigin = ldf(Proj, 12u * 16u + 8u);
    const float defaultHeight = ldf(G2, 147u * 16u);
    const float g177y = ldf(G2, 177u * 16u + 4u);
    float waterGap = 0.0f;
    if (water) {
        const float a = _TEX(_T2fs, (gT + 4000u) >> 5u).read(at, 0u).x, b = _TEX(_T2fs, (gT + 2432u) >> 5u).read(at, 0u).x;
        float h = water_height(a, b, ray.z, cam, ldf(C, 880u), heightOrigin);
        if (!(-1000.0f < h || -1000.0f > h))
            h = (defaultHeight < -1.0f || defaultHeight > -1.0f) ? defaultHeight : ldf(G2, 116u * 16u + 12u);
        waterGap = fmax(max0((heightOrigin - pos.z) + h), 0.0001f);
    }
    const bool hasGap = 0.0f < waterGap;

    // Tangent frame around N.
    const float s = (0.0f <= N.z) ? 1.0f : -1.0f;
    const float ia = 1.0f / (N.z + s);
    const float nxs = N.x * s;
    const float nya = N.y * ia;
    const float nxy = N.x * nya;
    const float3 T = float3(ia * (N.x * nxs) + -1.0f, s * nxy, nxs);
    const float3 B = float3(nxy, N.y * nya + (-s), N.y);

    // Reflection direction: visible-normal GGX sample from the blue-noise table when rough, mirror otherwise.
    float pdf;
    float3 H, R;
    bool keepView = false;
    if (!(0.001f >= alpha)) {
        // The normal the samples must stay above: N where the material's own normal leans away from it,
        // the face normal otherwise.
        const uint mf = material_flags(uint(255.0f * _TEX(_T2fs, (gT + 2272u) >> 5u).read(at, 0u).w));
        const float3 gN = octa24(pack24(_TEX(_T2fs, (gT + 3680u) >> 5u).read(at, 0u).yzw));
        const float3 M = material_normal(_rh, _ab, gT, cam, fx, fy, mf, surfBits, gN);
        const float3 Gn = (0.25f > N.z * M.z + (N.x * M.x + N.y * M.y)) ? N : face_normal(_rh, gT, altSource, cam, fx, fy, depth, ray, pos);

        const float aC = sat(alpha), aC2 = aC * aC;
        const float vT_ = dot3(-Vd, T), vN = dot3(-Vd, N), vB = dot3(-Vd, B);
        const float s1 = 1.0f + sqrt(vT_ * vT_ + vB * vB), s2 = s1 * s1;
        const float eT = alpha * vT_, eB = alpha * vB;
        const float e2 = eT * eT + eB * eB;
        const float invE = rsqrt(vN * vN + e2);
        const float3 Vh = float3(eT * invE, eB * invE, vN * invE);
        const float s2m = s2 + (-(aC2 * s2));
        const float zs = (-Vh.z) * (s2m * (1.0f / (vN * (vN * aC2) + s2))) + -1.0f;

        const uint cell = ((fy << 7u) & 16256u) | (fx & 127u);
        const uint4 g8 = rowu(G, 8u);
        const float lo = float(int(g8.x)), hi = float(int(g8.y));
        const uint period = uint(int(sat(8.0f * rough) * (hi - lo) + lo));
        const uint slice = period != 0u ? frame % period : frame;
        const float k = 1.0f - ldf(G, 31u * 16u);
        _Tbfr noise = _TEX(_Tbfr, (gT + 1440u) >> 5u);

        float Ht, Hb, Hn;
        bool below;
        for (uint i = 0u;; ++i) {
            const uint bits = as_type<uint>(noise.read((((slice - i) << 14u) & 114688u) | cell).x);
            const float u2 = 0.00390625f * (0.5f + float((bits >> 8u) & 255u));
            const float u1 = 0.00390625f * (0.5f + float(bits & 255u));
            const float z = (u1 * k) * zs + 1.0f;
            const float sinT = sqrt(sat((-z) * z + 1.0f));
            const float hn = max0(Vh.z + z);
            const float2 cs = cos_sin(6.2831855f * u2);
            const float hb = alpha * (sinT * cs.y + Vh.y);
            const float ht = alpha * (sinT * cs.x + Vh.x);
            const float inv = rsqrt(hn * hn + (ht * ht + hb * hb));
            Ht = ht * inv; Hb = hb * inv; Hn = hn * inv;
            H = Hn * N + (Hb * B + T * Ht);
            const float vh = dot3(Vd, H);
            R = (-H) * (vh + vh) + Vd;
            below = (0.0f > dot3(N, R)) ? true : (0.0f > dot3(Gn, R));
            if (!(below && i < 3u)) break;
        }
        if (below) {
            pdf = 0.15915494f;
            if (ldu(G, 43u * 16u) != 0u) { R = Vd; keepView = true; }
            else { const float d = dot3(Vd, Gn); R = (-Gn) * (d + d) + Vd; }
        } else {
            // Zero wins kept through the density: a roughness or sample that is infinite or zero
            // in the made-up data reaches these products.
            const float a2 = zmul(alpha, alpha);
            const float qb = zmul(Hb, alpha), qt = zmul(Ht, alpha), qn = zmul(Hn, a2);
            const float satN = sat(vN);
            const float g = fma(zmul(s2m, 1.0f / fma(vN * vN, aC2, s2)), satN, sqrt(fma(satN, satN, e2))) * 4.0f;
            const float VoH = sat(fma(-Vd.z, H.z, fma(H.x, -Vd.x, zmul(H.y, -Vd.y))));
            const float iden = 1.0f / zmul(g, VoH);
            const float d1 = zmul(a2, 1.0f / fma(qn, qn, fma(qt, qt, qb * qb)));
            const float nh = fma(vN, Hn, fma(vT_, Ht, zmul(vB, Hb)));
            pdf = zmul(zmul(d1 * d1, zmul((a2 == 0.0f) ? 0.0f : 0.63661975f * a2, nh)), iden);
        }
    } else {
        H = N;
        const float d = dot3(Vd, N);
        R = (-N) * (d + d) + Vd;
        pdf = ldf(G, 30u * 16u + 12u);
    }
    pdf = cmin(ldf(G, 30u * 16u + 12u), pdf);

    const uint4 g39 = rowu(G, 39u);
    const uint4 g47 = rowu(G, 47u);
    const bool skipMarch = keepView && g39.y != 0u;
    const float rndRaw = float(march_rand(fx, fy, frame));
    const float rnd = 5.9604645e-8f * rndRaw;
    _T2fw history = _TEX(_T2fw, (vT + 416u) >> 5u);

    // Screen-space march.
    float dist = 0.0f, conf = 1.0f;
    uint hitFlag = 0u;
    if (skipMarch) {
        history.write(float4(0.0f), out);
    } else {
        const uint4 g23 = rowu(G, 23u);
        const float rvd = dot3(R, -Vd);
        float rv = sat(rvd + rvd);
        if (type == 3u) rv = cmax(rv, 0.5f * sat(100.0f * (-0.01f + rough)));
        const uint steps = uint(int(float(g23.z & 0x3fffffffu) * (-0.75f * rv + 1.0f)));
        const bool altDepth = int(g23.z) < 0 && g39.y != 0u;

        const float3 p0 = pos + 0.0f;
        const float3 Q = depthT * R + p0;
        const float4 ra = rowf(Proj, 22u), rb = rowf(Proj, 23u), rc = rowf(Proj, 24u), rd = rowf(Proj, 25u);
        const float4 clip0 = rd + (rc * p0.z + (rb * p0.y + ra * p0.x));
        const float4 clip1 = rd + (rc * Q.z + (rb * Q.y + ra * Q.x));
        const float invW0 = 1.0f / clip0.w, invW1 = 1.0f / clip1.w;
        const float2 s0 = clip0.xy * invW0;
        const float2 delta = clip1.xy * invW1 + (-s0);

        // Shorten the segment so it stays on screen.
        const float len = sqrt(delta.x * delta.x + delta.y * delta.y);
        const float halfLen = 0.5f * len, negHalf = (-len) * 0.5f;
        const float fitX = (-max0(negHalf + fabs(s0.x * halfLen + delta.x))) * (1.0f / fmax(0.0001f, fabs(delta.x))) + 1.0f;
        const float fitY = (-max0(negHalf + fabs(s0.y * halfLen + delta.y))) * (1.0f / fmax(0.0001f, fabs(delta.y))) + 1.0f;
        const float clipT = cmin(fitX, fitY);

        float hitU = 0.0f, hitV = 0.0f, hitDepth = 0.0f;
        conf = 0.0f;
        if (!(0.025f > clipT)) {
            constant _Buf *maskBits = _BUF((gT + 1408u) >> 5u);
            _T2fs depthTex = _TEX(_T2fs, (vT + 160u) >> 5u);
            const uint width = uint(cam.w);
            const uint startIdx = width * fy + fx;
            const bool startMasked = ((1u << (startIdx & 31u)) & ldu(maskBits, (startIdx >> 5u) * 4u)) != 0u;

            const float2 uv0 = float2(s0.x * 0.5f + 0.5f, (-s0.y) * 0.5f + 0.5f);
            const float s0z = clip0.z * invW0;
            const float kk = clipT * (1.0f / halfLen);
            const float2 sd = delta * kk;
            const float slen = fmax(0.0001f, sqrt(sd.x * sd.x + sd.y * sd.y));
            const float4 g48 = rowf(G, 48u);
            const float cap = cmin(g48.x, slen) * (1.0f / slen);
            const float DZ = ((clip1.z * invW1 + (-s0z)) * kk) * cap;
            const float hx = 0.5f * (sd.x * cap), hy = -0.5f * (sd.y * cap);
            const float invSteps = 1.0f / float(int(steps));
            const float thick = (as_type<float>(g23.y) * fabs(DZ)) * invSteps;

            float tHit = 1.0f, conf0 = 0.0f;
            if (1 < int(steps)) {
                const int last = int(steps - 1u);
                const float2 texSize = rowf(G, 6u).xy;
                float t = rnd * invSteps, prev = 0.0f, diff;
                bool hit = false;
                for (int i = 0;;) {
                    t = invSteps + t;
                    const float2 p = float2(hx * t + uv0.x, hy * t + uv0.y);
                    float d = depthTex.sample(smp, p, level(0.0f)).x;
                    d = (1.0f != d) ? d : 0.0f;
                    if (altDepth) {
                        const float2 mv = _TEX(_T2fs, (gT + 2112u) >> 5u).sample(smp, p, level(0.0f)).xy;
                        const float2 q = float2(cam.iw * mv.x + p.x, cam.ih * mv.y + p.y);
                        float alt = 0.0f;
                        if (0.0f < q.x && 0.0f < q.y && 1.0f > q.x && 1.0f > q.y) {
                            alt = _TEX(_T2fs, (gT + 3744u) >> 5u).read(uint2(uint(texSize.x * q.x), uint(texSize.y * q.y)), 0u).y;
                            const float4 c = float4(ldf(C, 1312u), ldf(C, 1316u), ldf(C, 1320u), ldf(C, 1324u));
                            if (as_type<uint>(c.w) != 0x3f800000u)
                                alt = (c.w < alt) ? alt * c.y + c.z : c.x * alt;
                        }
                        if (alt > d) { d = alt; hitFlag = 1u; }
                    }
                    diff = (DZ * t + s0z) - d;
                    if (0.0f > diff) { hit = true; break; }
                    if (++i >= last) break;
                    // The translator's loop cap, kept: a thread that still wants to march after 4096 steps
                    // stops for good (the original jumps to the function's end): none of its later writes,
                    // nothing added to the counters. Step counts come from G[23].z, which is data.
                    if (i >= 4096) { Pixel stop; stop.weight = 0u; stop.listed = false; stop.unlisted = false; stop.stopped = true; return stop; }
                    prev = diff;
                }
                if (hit) {
                    conf0 = (thick > -diff) ? 1.0f : 0.0f;
                    tHit = sat((-diff) * (1.0f / fmax(0.0001f, prev - diff))) * (-invSteps) + t;
                }
            }
            const float tH = sat(tHit);
            hitU = hx * tH + uv0.x;
            hitV = hy * tH + uv0.y;
            const float hitZ = DZ * tH + s0z;
            conf = conf0;
            hitDepth = hitZ;
            if (1.0f > tH) {
                const float4 g = depthTex.gather(smp, float2(hitU, hitV), int2(0), component::x);
                hitDepth = cmin(cmin(cmin(g.x, g.y), g.z), g.w);
                conf = cmin(conf0, (fabs(hitDepth - hitZ) < thick) ? 1.0f : 0.0f);
            }
            // Dithered fade at the screen edge and for hits right at the start.
            const float edge = cmax(fabs(hitU * 2.0f + -1.0f), fabs(hitV * 2.0f + -1.0f));
            const float edgeOk = (edge < -0.1f * rnd + (ldf(G, (variant + 3u) * 16u + 8u) * -2.0f + 1.0f)) ? 1.0f : 0.0f;
            conf = conf * edgeOk;
            const float ex = hitU - (uv0.x + hx), ey = hitV - (uv0.y + hy);
            conf = ((sat(10.0f * sqrt(ex * ex + ey * ey)) > rnd) ? 1.0f : 0.0f) * conf;
            if (!(startMasked || ldu(C, 1324u) == 0x3f800000u)) {
                const uint idx = uint(cam.h * hitV) * width + uint(cam.w * hitU);
                conf = conf * ((((1u << (idx & 31u)) & ldu(maskBits, (idx >> 5u) * 4u)) == 0u) ? 1.0f : 0.0f);
            }
        }

        // World position of the hit (zero wins: the factor is infinite on the far plane).
        const float lin = cam.lin * (1.0f / (cam.far1 - hitDepth));
        const float nx = fma(hitU, 2.0f, -1.0f), ny = fma(1.0f - hitV, 2.0f, -1.0f);
        const float3 hray = float3(fma(cam.ax.x, nx, fma(cam.ay.x, ny, cam.a0.x)),
                                   fma(cam.ax.y, nx, fma(cam.ay.y, ny, cam.a0.y)),
                                   fma(cam.ax.z, nx, fma(cam.ay.z, ny, cam.a0.z)));
        const float3 hp = float3(zmul(hray.x, lin), zmul(hray.y, lin), zmul(hray.z, lin));

        if (conf != 0.0f) {
            // Was the hit point visible last frame at about this depth?
            const float2 mv = _TEX(_T2fs, (gT + 2112u) >> 5u).sample(smp, float2(hitU, hitV), level(0.0f)).xy;
            const float2 q = float2(cam.iw * mv.x + hitU, cam.ih * mv.y + hitV);
            const float4 g48 = rowf(G, 48u);
            bool seen = false;
            if (sat(q.x) == q.x && sat(q.y) == q.y) {
                const float4 g = fabs(_TEX(_T2fs, (vT + 224u) >> 5u).gather(smp, q, int2(0), component::x)) + g48.y;
                const float4 r = fabs(g - lin) * (1.0f / fmax(g, 1e-5f));
                seen = !(0.125f < cmin(cmin(cmin(r.x, r.y), r.z), r.w));
            }
            conf = (seen ? conf : 0.0f) * ((as_type<float>(g47.w) > rnd) ? 1.0f : 0.0f);
            if (0.0f < conf) {
                // History radiance stand-in: the hit position pulled toward the old camera, plus a bias colour.
                const float qx = fma(q.x, 2.0f, -1.0f), qy = fma(q.y, -2.0f, 1.0f);
                const float4 r27 = rowf(G, 27u), r28 = rowf(G, 28u), r29 = rowf(G, 29u), g30 = rowf(G, 30u);
                const float ox = fma(r27.x, qx, fma(r27.y, qy, r27.z));
                const float oy = fma(r28.x, qx, fma(r28.y, qy, r28.z));
                const float oz = fma(r29.x, qx, fma(r29.y, qy, r29.z));
                const float reach = zmul(lin - g48.y, sqrt(fma(hray.z, hray.z, fma(hray.y, hray.y, zmul(hray.x, hray.x)))));
                const float inv = rsqrt(fma(oz, oz, fma(ox, ox, zmul(oy, oy))));
                float3 c = float3(g30.x + fma(inv, -zmul(reach, ox), hp.x),
                                  g30.y + fma(inv, -zmul(reach, oy), hp.y),
                                  g30.z + fma(inv, -zmul(reach, oz), hp.z));
                if (0.0f == hitDepth) c = float3(0.0f);
                history.write(float4(as_type<float>(pack_radiance(c))), out);
            }
        }
        dist = -1.0f;
        if (0.0f < hitDepth) {
            const float3 dp = pos - hp;
            dist = sqrt(fma(dp.z, dp.z, fma(dp.y, dp.y, dp.x * dp.x)));
        }
    }

    // State: 0 traced, 1 missed, 2 / 3 handed to the fallback tracer.
    const bool optA = (ldu(G, 38u * 16u + 12u) & 1u) == 1u;
    uint state;
    if (optA) {
        const bool dither = bit7 && sat(40.0f * (-0.025f + rough)) < rnd;
        state = (1.0f > conf) ? ((type != 3u && dither) ? 3u : 2u) : 0u;
    } else {
        state = (0.0f == conf) ? 1u : 0u;
    }

    // Packed ray word: octahedral half-vector, jitter, flags, state.
    const float inv = 1.0f / ((fabs(H.y) + fabs(H.x)) + fabs(H.z));
    const float oz = sat(H.z * -inv);
    const float ey2 = fma(H.y, inv, (0.0f <= H.y * inv) ? oz : -oz);
    const float ex2 = fma(H.x, inv, (0.0f <= H.x * inv) ? oz : -oz);
    uint word = uint(fma(2047.5f, ex2, 2047.5f)) | (uint(fma(2047.5f, ey2, 2047.5f)) << 12u);
    if (halfRes) word |= ((fx - (px << 1u)) + ((fy - (py << 1u)) << 1u)) << 24u;
    if (hasGap && (g177y < -1.0f || g177y > -1.0f)) word |= 0x04000000u; else word &= ~0x04000000u;
    if (((variant == 0u) ? 0.075f : 0.01f) >= rough) word |= 0x08000000u; else word &= ~0x08000000u;
    if (((surfBits >> 3u) & 1u) == 1u) word |= 0x10000000u; else word &= ~0x10000000u;
    if (bit7 && ((state >> 1u) & 1u) == 1u) word |= 0x20000000u; else word &= ~0x20000000u;
    word |= state << 30u;
    _TEX(_T2fw, (vT + 544u) >> 5u).write(float4(as_type<float>(word)), out);

    Pixel o;
    o.weight = 0u; o.listed = false; o.unlisted = false; o.stopped = false;
    uint list = 65535u;
    if ((state & 2u) == 0u) {
        // Per-pixel record for the resolve: water height, then the alternative-depth flag or "no hit".
        const float a = _TEX(_T2fs, (gT + 4000u) >> 5u).read(at, 0u).x, b = _TEX(_T2fs, (gT + 2432u) >> 5u).read(at, 0u).x;
        float height = water_height(a, b, rayZf, cam, ldf(C, 880u), heightOrigin);
        if (hasGap && -1000.0f == height) height = (waterGap + pos.z) - heightOrigin;
        if (-1000.0f == height && !(g177y == -1.0f)) height = defaultHeight;
        _Tbfw rec = _TEX(_Tbfw, (vT + 320u) >> 5u);
        const float fi = fma(res.x, float(py), float(px));
        const uint slot = uint((fi == 0.0f) ? 0.0f : 3.0f * fi);
        rec.write(float4(height), slot);
        const bool ok = 0.0f <= dist || skipMarch;
        rec.write(float4(as_type<float>(ok ? hitFlag : 0xffffffffu)), slot + 1u);
        list = ok ? g47.x : g39.x;
        o.listed = ok; o.unlisted = !ok;
    } else {
        const uint4 g43 = rowu(G, 43u);
        o.weight = 1u;
        if (g43.z == 0u) {
            const bool masked = (as_type<uint>(_TEX(_T2fs, (gT + 3296u) >> 5u).read(uint2(mx, my), 0u).x) & rowBit) != 0u;
            o.weight = (hasGap ? !masked : masked) ? 8u : 1u;
        }
        if (type == 3u) o.weight = max(g43.w, o.weight);
    }
    _TEX(_T2fw, (vT + 480u) >> 5u).write(float4(dist, pdf, 0.0f, 0.0f), out);
    _TEX(_T2fw, (vT + 448u) >> 5u).write(float4(depthT, 0.0f, 0.0f, 0.0f), out);
    _TEX(_T2fw, (vT + 512u) >> 5u).write(float4(as_type<float>(list)), out);
    return o;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Thread index inside the 8x8 group: each 32-lane SIMD group claims a base of 0 or 32.
    threadgroup atomic_uint waveBase;
    atomic_store_explicit(&waveBase, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = simd_broadcast_first(atomic_fetch_add_explicit(&waveBase, _lane == 0u ? 32u : 0u, memory_order_relaxed));
    const uint tid = base + _lane;
    const uint lx = tid % 8u, ly = (tid / 8u) % 8u;

    const uint gT = _ab.ud[4], vT = _ab.ud[5];
    constant _Buf *G = _BUF((gT + 4128u) >> 5u);
    const float4 res = rowf(G, 0u);            // this pass: width, height, 1/width, 1/height
    const float2 full = rowf(G, 3u).xy;        // full resolution

    // Tile list: one 8x8 group per entry at half resolution, four (16x16) at full resolution.
    const uint split = (res.x < full.x) ? 1u : 2u;
    const uint sub = _gid.x % (split * split);
    const uint tile = as_type<uint>(_TEX(_Tbfr, vT >> 5u).read(_gid.x / (split * split)).x);
    const uint ox = (tile & 65535u) + ((sub & (split - 1u)) << 3u);
    const uint oy = (tile >> 16u) + ((sub >> (split - 1u)) << 3u);
    const uint px = ox + lx, py = oy + ly;
    const bool inside = !(res.x <= float(px)) && !(res.y <= float(py));

    Pixel r;
    r.weight = 0u; r.listed = false; r.unlisted = false; r.stopped = false;
    if (inside) {
        // Full-resolution source pixel (a random one of the 2x2 at half resolution).
        uint fx = px, fy = py;
        if (!(res.x == full.x)) {
            const uint bx = uint(rint(res.z * full.x)) * px, by = uint(rint(full.y * res.w)) * py;
            const uint4 seed = rowu(G, 32u);
            const uint2 j = jitter_bits(bx, by, seed.xy);
            fx = bx + j.x; fy = by + j.y;
        }
        const uint flags = as_type<uint>(_TEX(_T2fs, (vT + 192u) >> 5u).read(uint2(fx, fy), 0u).y);
        if (flags != 0u && (flags & 4u) == 0u) {
            r = trace_pixel(_rh, _ab, px, py, fx, fy, res, res.x < full.x || res.x > full.x, flags);
        } else {
            _TEX(_T2fw, (vT + 544u) >> 5u).write(float4(as_type<float>(0xffffffffu)), uint2(px, py));
            _TEX(_T2fw, (vT + 512u) >> 5u).write(float4(as_type<float>(65535u)), uint2(px, py));
        }
    }

    // Counters, one atomic add per SIMD group instead of one per 8x8 group.
    const uint nWeight = simd_sum(r.weight);
    const uint nListed = simd_sum(r.listed ? 1u : 0u);
    const uint nUnlisted = simd_sum(r.unlisted ? 1u : 0u);

    // What the original's counters do when threads stopped at the march cap (possible only when the step
    // count G[23].z exceeds 4097, the same for every thread of the dispatch, so the barrier below is in
    // uniform control flow and costs nothing otherwise). The original sums over the 64-lane wave by having
    // each 32-lane half post its part in group memory; a half all of whose lanes stopped posts nothing, and
    // the other half reads what it posted last, before the march: the camera word View[24]. With that word
    // W != 0: the lower half gone, nobody adds to the lists; the upper half gone, the lower half adds its
    // count plus W, if it has a count. The tile weight is added by thread 0 alone: stopped, it is not added.
    uint listExtra = 0u;
    bool listsOn = true, weightOn = true;
    if ((rowu(G, 23u).z & 0x3fffffffu) > 4097u) {
        threadgroup atomic_uint gone[3];
        const uint side = base >> 5u;
        const bool allStopped = simd_sum(r.stopped ? 1u : 0u) == 32u;
        if (simd_is_first()) atomic_store_explicit(&gone[side & 1u], allStopped ? 1u : 0u, memory_order_relaxed);
        if (tid == 0u) atomic_store_explicit(&gone[2], r.stopped ? 1u : 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool otherGone = atomic_load_explicit(&gone[(side ^ 1u) & 1u], memory_order_relaxed) != 0u;
        weightOn = atomic_load_explicit(&gone[2], memory_order_relaxed) == 0u;
        const uint W = ldu(_BUF((vT + 64u) >> 5u), 24u);
        if (otherGone && W != 0u) { if (side == 0u) listExtra = W; else listsOn = false; }
    }
    if (simd_is_first()) {
        constant _Buf *lists = _BUF((vT + 384u) >> 5u);
        if (listsOn && nListed != 0u) atomic_add(lists, rowu(G, 47u).x * 4u, nListed + listExtra);
        if (listsOn && nUnlisted != 0u) atomic_add(lists, rowu(G, 39u).x * 4u, nUnlisted + listExtra);
        // Per-tile weight of fallback pixels, addressed by the group's first pixel.
        if (weightOn && nWeight != 0u) {
            const uint cell = rowu(G, 11u).y;
            const uint qx = cell != 0u ? ox / cell : 0u, qy = cell != 0u ? oy / cell : 0u;
            atomic_add(_BUF((vT + 352u) >> 5u), (rowu(G, 49u).x * qy + qx) * 4u, nWeight);
        }
    }
}
