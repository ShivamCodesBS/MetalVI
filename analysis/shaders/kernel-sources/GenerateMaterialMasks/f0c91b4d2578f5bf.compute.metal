// GenerateMaterialMasks (f0c91b4d2578f5bf), hand-written.
// One thread group per 8x8 pixel tile (64 threads in Morton order, so four neighbouring lanes are
// a 2x2 pixel block). Per pixel: decode the G-buffer by material type, pick the layer that this
// frame's stochastic tests select, and leave: the material id (R16), the layer's normal and
// roughness, a second normal, a per-pixel classification byte, and per 2x2 block a mask of the
// pixels that need the extra passes. Sky and masked-out pixels are cleared instead.
// Interface (main0, heaps, _AB, slots) is the translator's; see GenerateMaterialMasks.md.
#include <metal_stdlib>
using namespace metal;
// Products and sums stay separate operations unless written as fma(), as in the translated function.
#pragma clang fp contract(off)
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- resources ---------------------------------------------------------------------
// Heap slot of a resource: (table base in bits + bit offset) / 32.
#define SL(base, off) (((base) + (off)) >> 5u)
#define RD(base, off) _TEX(_T2fs, SL(base, off)).read(pix, 0u)

// Buffer loads behave as the translator's checked load (_ldc, against the view's length in the
// heap entry). CBC checks every load; CBF loads plain and is used by main0 only after it has
// verified that each view holds every constant offset the kernel loads from it. Loads whose
// offset comes from data always go through CBC. No buffer is stored to.
struct CBC { device uchar *p; uint n; };
struct CBF { device uchar *p; uint n; };
template <typename B> static inline B cbOf(constant _Buf *b) { return B{b->p, uint(b->meta) >> 2}; }
static inline uint ldu(CBC b, uint o) { uint i = o >> 2; device uint *q = (i < b.n) ? reinterpret_cast<device uint *>(b.p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline uint ldu(CBF b, uint o) { return *reinterpret_cast<device uint *>(b.p + o); }
template <typename B> static inline float ldf(B b, uint o) { return as_type<float>(ldu(b, o)); }
template <typename B> static inline float3 ldf3(B b, uint o) { return as_type<float3>(uint3(ldu(b, o), ldu(b, o + 4u), ldu(b, o + 8u))); }
template <typename B> static inline float4 rowf(B b, uint i) { return as_type<float4>(uint4(ldu(b, i * 16u), ldu(b, i * 16u + 4u), ldu(b, i * 16u + 8u), ldu(b, i * 16u + 12u))); }

// ---- arithmetic as the console does it ------------------------------------------------
// saturate: NaN goes to 0.
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// Zero-wins multiply, kept where an operand can be infinite or NaN (see the .md).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
static inline float3 zmul(float3 a, float3 b) { return select(a * b, float3(0.0f), (a == 0.0f) | (b == 0.0f)); }
// max with the console's rule for two zeros (the signs are and-ed).
static inline float max0(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float min0(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}
// clamp as the console's min/max pair behaves for NaN.
static inline float clampc(float x, float lo, float hi) {
    const float a = fmin(x, lo);
    return isnan(x) ? fmin(a, hi) : fmax(a, fmin(fmax(x, lo), hi));
}
// The console's reciprocal never leaves -infinity.
static inline float posInf(float x) { return (x == -INFINITY) ? INFINITY : x; }
// Squared length in the console's order: y*y first, then x, then z, fused.
static inline float len2(float3 v) { return fma(v.z, v.z, fma(v.x, v.x, v.y * v.y)); }
static inline float3 normz(float3 v) { return zmul(v, rsqrt(len2(v))); }
static inline float halfLo(uint u) { return float(as_type<half>(ushort(u))); }

// ---- G-buffer encodings ---------------------------------------------------------------
// Flags of the 32 material types (5 bits in the alpha of the albedo target).
constant uint kTypeFlags[32] = {
    0u, 1u, 4u, 2u, 64u, 16u, 128u, 8u, 4096u, 512u, 16384u, 32768u, 98304u, 5u, 32769u, 98305u,
    3u, 4097u, 12u, 44u, 10u, 1058u, 1570u, 576u, 32832u, 33280u, 135168u, 135184u, 262144u, 8224u, 0u, 0u};
enum : uint {
    F_SPEC = 1u, F_B1 = 2u, F_ANISO = 4u, F_EMIS = 8u, F_16 = 16u, F_32 = 32u, F_SKIN = 128u,
    F_HAIR = 1024u, F_2048 = 2048u, F_8192 = 8192u, F_16384 = 16384u, F_65536 = 65536u};

// A unit vector in 24 bits (two 12-bit octahedral coordinates over three 8-bit channels).
static inline float3 oct12(float c0, float c1, float c2) {
    const uint lo = (uint(255.0f * c1) << 8u) | uint(255.0f * c0);
    float x = fma(0.0004884005f, float(lo & 4095u), -1.0f);
    float y = fma(0.0004884005f, float((((uint(255.0f * c2) << 16u) | lo) >> 12u) & 4095u), -1.0f);
    const float z = (1.0f - fabs(x)) - fabs(y);
    const float t = sat(-z);
    y = ((0.0f <= y) ? -t : t) + y;
    x = ((0.0f <= x) ? -t : t) + x;
    const float r = rsqrt(len2(float3(x, y, z)));
    return float3(x * r, y * r, r * z);
}
// A unit vector of the upper hemisphere in two channels (diamond encoding).
static inline float3 octDiamond(float c0, float c1) {
    const float a = fma(c0, 2.0f, -1.0f), b = fma(c1, 2.0f, -1.0f);
    const float x = (a + b) * 0.5f, y = (a - b) * 0.5f;
    const float z = (1.0f - fabs(x)) - fabs(y);
    return float3(x, y, z) * rsqrt(len2(float3(x, y, z)));
}
// 12-bit octahedral coordinates of a vector, split over three bytes (as floats 0..255).
static inline float3 octEncode(float3 n) {
    const float inv = 1.0f / ((fabs(n.y) + fabs(n.x)) + fabs(n.z));
    const float t = sat(zmul(n.z, -inv));
    const uint lo = uint(fma(2047.5f, fma(n.x, inv, (0.0f <= zmul(n.x, inv)) ? t : -t), 2047.5f));
    const uint p = (uint(fma(2047.5f, fma(n.y, inv, (0.0f <= zmul(n.y, inv)) ? t : -t), 2047.5f)) << 12u) | lo;
    return float3(float(lo & 255u), float((p >> 8u) & 255u), float((p >> 16u) & 255u));
}
// The tangent frame the title builds around a normal (branchless orthonormal basis), kept as the
// five terms the console keeps.
struct Frame { float s, sx, c, d, e; };
static inline Frame frameOf(float3 n) {
    Frame f;
    f.s = (0.0f <= n.z) ? 1.0f : -1.0f;
    const float a = 1.0f / (f.s + n.z);
    f.sx = f.s * n.x;
    const float b = a * n.y;
    f.c = fma(f.sx * n.x, a, -1.0f);
    f.d = b * n.x;
    f.e = fma(b, n.y, -f.s);
    return f;
}
// The tangent turned in the frame by an angle given as (cos, sin).
static inline float3 frameTangent(Frame f, float3 n, float ca, float sa) {
    return float3(fma(ca, n.y, sa * f.sx), fma(f.e, ca, (sa * f.s) * f.d), fma(f.d, ca, f.c * sa));
}
// A frame-space vector taken to the space of the normal.
static inline float3 frameToWorld(Frame f, float3 n, float3 v) {
    return float3(fma(f.c, v.x, fma(f.d, v.y, v.z * n.x)),
                  fma(v.x * f.s, f.d, fma(f.e, v.y, v.z * n.y)),
                  fma(v.z, n.z, fma(v.x, f.sx, v.y * n.y)));
}
// A direction of the half circle from a cosine scaled into 45 degrees and three sign/swap bits.
static inline float2 cosSin45(float c, bool swap) {
    const float s = sqrt(fma(-c, c, 1.0f));
    return swap ? float2(c, s) : float2(s, c);
}
// A parameter that shares its channel with a flag in the top bit: the lower half of the range.
static inline float lowerHalf(float v, float flag) { return sat(2.007874f * fma(-0.5019608f, flag, v)); }
static inline float srgb5(float c5) {
    return (0.04045f < 0.032258064f * c5) ? exp2(2.4f * log2(fma(c5, 0.030576365f, 0.052132703f))) : 0.002496754f * c5;
}
// Schlick-style reflectance change of a colour channel under a film of index ratio (p, q).
static inline float underFilm(float c, float p, float q) {
    const float s = sqrt(c);
    return sat(zmul(fma(q, s, p), 1.0f / fma(p, s, q)));
}

// What the decode leaves for the classification.
struct Surface {
    uint flags;
    float3 col;        // reflectance colour
    float ao;
    float3 N;          // detail normal
    float3 N2;         // coat normal
    float3 T;          // tangent (three terms in the console's order)
    float3 S;          // shading normal
    float3 B;          // base normal of the second target
    float3 N6;         // skin's second normal
    float coat;        // 1 - coat mask
    float rough;       // 1 - smoothness, before the bias
    float rough2;      // second layer's
    float aniso;
    bool anisoFlip;
    float specW;       // weight of the specular layer
    float f0;
    float emisRough;
    float rough13;     // roughness of flag 8192
    float3 emis;
    bool gray;
    float skinMin;
};

// ---- one pixel that has geometry ------------------------------------------------------
template <typename B> static void shade(uint2 pix, constant uchar *_rh, constant _AB &_ab,
                                        float depth, thread uint &quadType, thread uint &quadBits)
{
    const uint T0 = _ab.ud[4], T1 = _ab.ud[5];
    const B cb0 = cbOf<B>(_BUF(T1 >> 5u));            // camera
    const B cb12 = cbOf<B>(_BUF(SL(T0, 704u)));
    const B cb13 = cbOf<B>(_BUF(SL(T0, 768u)));
    const B cb15 = cbOf<B>(_BUF(SL(T0, 5504u)));
    const B cb6 = cbOf<B>(_BUF(SL(T0, 5568u)));

    const float4 g0 = RD(T0, 2336u);                  // albedo, material type
    const float4 g2 = RD(T0, 3488u);                  // coat normal, coat mask
    const float aoScale = posInf(1.0f / (0.50392157f - halfLo(ldu(cb12, 504u) >> 16u)));
    const float coatAO = 1.0f - g2.w;
    const uint type = 31u & uint(255.0f * g0.w);
    const uint tflags = kTypeFlags[type];

    // The water mask: one bit a pixel, 16 rows a word.
    const uint rowBit = 1u << (pix.y & 15u);
    const uint2 mpos = uint2(min(ldu(cb13, 900u) - 1u, pix.x), min(ldu(cb13, 904u) - 1u, pix.y >> 4u));
    const bool water = (as_type<uint>(_TEX(_T2fs, SL(T0, 1952u)).read(mpos, 0u).x) & rowBit) != 0u;

    // The material id of the pixel.
    {
        uint id = type;
        if ((ldu(cbOf<B>(_BUF(SL(T0, 5696u))), 60u) & 2u) != 0u) {
            if (water) id = 60u + type;
            else if (((tflags >> 10u) & 1u) == 1u || 0.0f < sat(zmul(aoScale, coatAO))) id = 30u + type;
            else if (0.999f > ldf(cb13, 1608u) || 0.001f < ldf(cb13, 1612u)) id = 90u + type;
        }
        _TEX(_T2fw, SL(T1, 64u)).write(float4(1.5259022e-5f * float(id & 255u)), pix);
    }

    // View ray through the pixel centre.
    const float fx = float(pix.x), fy = float(pix.y);
    const float cx = 0.5f + fx, cy = 0.5f + fy;
    const float ndcY = fma(-(cy + cy), ldf(cb0, 80u), 1.0f);
    const float ndcX = fma(cx + cx, ldf(cb0, 76u), -1.0f);
    const float3 ray = float3(fma(ldf(cb0, 16u), ndcX, fma(ndcY, ldf(cb0, 20u), ldf(cb0, 24u))),
                              fma(ldf(cb0, 28u), ndcX, fma(ndcY, ldf(cb0, 32u), ldf(cb0, 36u))),
                              fma(ldf(cb0, 40u), ndcX, fma(ndcY, ldf(cb0, 44u), ldf(cb0, 48u))));

    const float4 g3 = RD(T0, 4672u);                  // coat-less mask, normal
    const float4 g1 = RD(T0, 3008u);                  // reflectance, parameter
    const uint stencil = as_type<uint>(RD(T0, 1728u).y);
    const float4 g4 = RD(T0, 4000u);
    const float4 g5 = RD(T0, 5056u);                  // per-type parameters
    const uint st = stencil & 7u;
    const bool stBit3 = ((stencil >> 3u) & 1u) == 1u;

    const float3 Ng = oct12(g3.y, g3.z, g3.w);
    const float3 refl = (g1.xyz * g1.xyz) * fma(-g1.xyz, g1.xyz, float3(2.0f));
    const float3 Nc = oct12(g2.x, g2.y, g2.z);
    const float rough0 = 1.0f - g3.x;

    // ---- decode by material type ----
    Surface s;
    s.flags = tflags;
    s.col = refl;
    s.ao = coatAO;
    s.N = Ng; s.N2 = Nc; s.S = Ng; s.B = Ng;
    s.T = float3(1.0f, 0.0f, 0.0f);
    s.N6 = float3(0.0f);
    s.coat = 1.0f - g4.y;
    s.rough = rough0;
    s.rough2 = 0.0f;
    s.aniso = 0.0f; s.anisoFlip = false;
    s.specW = 0.0f; s.f0 = 0.04f;
    s.emisRough = 0.0f; s.rough13 = 0.0f;
    s.emis = float3(0.0f);
    s.gray = false;
    s.skinMin = 0.0f;

    if ((tflags & F_SKIN) != 0u) {
        // Skin (type 6): a second normal in two channels, the tangent's angle in a third.
        const float a = fma(g5.z, 2.0f, -1.0f), b = fma(g5.w, 2.0f, -1.0f);
        const uint k = uint(255.0f * g5.y);
        const float c = 0.70710677f * g5.x;
        const float sn = sqrt(sat(fma(-c, c, 1.0f)));
        const bool swap = ((k >> 4u) & 1u) == 1u;
        float sa = swap ? sn : c, ca = swap ? c : sn;
        sa = (((k >> 5u) & 1u) == 1u) ? -sa : sa;
        ca = (((k >> 6u) & 1u) == 1u) ? -ca : ca;
        const float z = (1.0f - fabs(a)) - fabs(b);
        const float t = sat(-z);
        const float y = ((0.0f <= b) ? -t : t) + b;
        const float x = ((0.0f <= a) ? -t : t) + a;
        const float r = rsqrt(len2(float3(x, y, z)));
        s.N6 = float3(x * r, y * r, r * z);
        s.T = frameTangent(frameOf(Ng), Ng, ca, sa);
        s.col = float3(as_type<float>(water ? 1002386874u : 1027493336u));
        s.skinMin = sat(21.523449f * refl.x);
    } else if ((tflags & (F_HAIR | F_8192)) == 0u) {
        const float flag1 = float(uint(fma(g1.w, 1.9921874f, 0.003921569f)));   // top bit of g1.w
        if ((tflags & 5u) == 5u) {                                // type 13
            const uint k = uint(fma(3.9843748f, g5.x, 0.003921569f));
            const float c = 0.70710677f * sat(4.047619f * fma(-0.2509804f, float(k), g5.x));
            const float2 cs = cosSin45(c, (k & 1u) == 1u);
            const Frame f = frameOf(Ng);
            s.T = frameTangent(f, Ng, cs.x, cs.y);
            s.N = frameToWorld(f, Ng, octDiamond(g5.z, g5.w));
            s.aniso = 0.8f;
            s.anisoFlip = ((k >> 1u) & 1u) != 0u;
            s.specW = lowerHalf(g1.w, flag1);
            s.f0 = (flag1 != 0.0f) ? 0.08f : 0.04f;
            s.rough2 = g5.y;
        } else if ((tflags & 32769u) == 32769u) {                 // types 14, 15
            const uint k = uint(255.0f * g5.y);
            const Frame f = frameOf(Ng);
            if ((tflags & F_65536) == 0u) {
                float2 cs = cosSin45(0.70710677f * g5.z, (k & 1u) == 1u);
                cs.x = (((k >> 1u) & 1u) == 1u) ? -cs.x : cs.x;
                cs.y = (((k >> 2u) & 1u) == 1u) ? -cs.y : cs.y;
                s.T = frameTangent(f, Ng, cs.x, cs.y);
                s.specW = lowerHalf(g1.w, flag1);
                s.f0 = (flag1 != 0.0f) ? 0.08f : 0.04f;
                s.rough2 = g5.w;
            } else {
                const uint q = uint(255.0f * g1.w);
                s.T = float3(0.0f);
                s.N = frameToWorld(f, Ng, octDiamond(g5.z, g5.w));
                s.specW = 0.06666667f * float(q & 15u);
                s.rough2 = 0.06666667f * float((q >> 4u) & 15u);
                s.f0 = (k != 0u) ? 0.08f : 0.04f;
            }
        } else if ((tflags & 3u) == 3u) {                         // type 16
            const uint q = uint(255.0f * g1.w);
            s.N = frameToWorld(frameOf(Ng), Ng, octDiamond(g5.z, g5.w));
            s.specW = 0.06666667f * float(q & 15u);
            s.rough2 = 0.06666667f * float((q >> 4u) & 15u);
            s.f0 = (uint(fma(g5.y, 1.9921874f, 0.003921569f)) != 0u) ? 0.08f : 0.04f;
        } else if ((tflags & 4097u) == 4097u) {                   // type 17
            s.N = frameToWorld(frameOf(Ng), Ng, octDiamond(g5.z, g5.w));
            s.specW = lowerHalf(g1.w, flag1);
            s.f0 = (flag1 != 0.0f) ? 0.08f : 0.04f;
            s.rough2 = g5.y;
        } else if ((tflags & 12u) == 12u) {                       // types 18, 19: emissive, 5:5:5 colour
            const uint k = uint(fma(g5.y, 1.9921874f, 0.003921569f));
            const float2 cs = cosSin45(0.70710677f * g5.x, (k & 1u) == 1u);
            s.T = frameTangent(frameOf(Ng), Ng, cs.x, cs.y);
            s.aniso = fma(lowerHalf(g5.y, float(k)), 2.0f, -1.0f);
            const uint p = (uint(255.0f * g5.w) << 8u) + uint(255.0f * g5.z);
            s.emis = float3(srgb5(float(p & 31u)), srgb5(float((p >> 5u) & 31u)), srgb5(float((p >> 10u) & 31u)));
            s.gray = 32767u < p;
            if ((tflags & F_32) == 0u) {
                s.emisRough = ldf(cb12, 316u);
            } else {
                s.col = float3(refl.x);
                s.emisRough = g1.y;
            }
            if (0.0f < g1.w) s.flags |= F_16;
        } else if ((tflags & 10u) == 10u) {                       // type 20: emissive tinted by the albedo
            s.emis = sqrt(g0.xyz) * g5.w;
            if (0.0f < g1.w) s.flags |= F_16;
        } else if ((tflags & 32832u) == 32832u) {                 // type 24
            const uint k = uint(fma(g1.w, 7.9687495f, 0.003921569f));
            const float c = 0.70710677f * sat(8.225806f * fma(-0.1254902f, float(k), g1.w));
            float2 cs = cosSin45(c, (k & 1u) == 1u);
            cs.x = (((k >> 1u) & 1u) == 1u) ? -cs.x : cs.x;
            cs.y = (((k >> 2u) & 1u) == 1u) ? -cs.y : cs.y;
            s.T = frameTangent(frameOf(Ng), Ng, cs.x, cs.y);
        } else {                                                  // the plain types
            if ((tflags & 4096u) == 0u && (tflags & 16912u) == 0u) {
                if ((tflags & F_SPEC) == 0u) {
                    if (tflags != 0u && 0.0f < g1.w) s.flags |= F_16;
                } else {                                          // type 1: its own detail normal
                    s.N = oct12(g5.y, g5.z, g5.w);
                    s.specW = lowerHalf(g1.w, flag1);
                    s.f0 = (flag1 != 0.0f) ? 0.08f : 0.04f;
                    s.rough2 = g5.x;
                }
            }
            if (((s.flags >> 2u) & 1u) == 1u) {                   // type 2: anisotropic
                const uint k = uint(fma(g5.y, 1.9921874f, 0.003921569f));
                const float2 cs = cosSin45(0.70710677f * g5.x, (k & 1u) == 1u);
                s.T = frameTangent(frameOf(Ng), Ng, cs.x, cs.y);
                s.aniso = fma(lowerHalf(g5.y, float(k)), 2.0f, -1.0f);
            }
            if ((s.flags & 33280u) == 32768u) {                   // types 11, 12
                if ((s.flags & F_65536) == 0u) {
                    const uint k = uint(255.0f * g5.y);
                    const float2 cs = cosSin45(0.70710677f * g5.z, (k & 1u) == 1u);
                    const float ca = (((k >> 1u) & 1u) == 1u) ? -cs.x : cs.x;
                    const float sa = (((k >> 2u) & 1u) == 1u) ? -cs.y : cs.y;
                    s.T = frameTangent(frameOf(Ng), Ng, ca, sa);
                } else {
                    s.T = float3(0.0f);
                }
            }
            if (((s.flags >> 3u) & 1u) == 1u) {                   // type 7: emissive
                s.emisRough = g5.w;
                s.emis = g5.xyz;
            }
        }
    } else {
        // Types 21, 22 (hair) and 29: a bit a pixel in a buffer says which pixels are covered.
        const uint idx = uint(fma(ldf(cb0, 68u), fy, fx));
        const uint cover = (1u << (idx & 31u)) & as_type<uint>(_TEX(_Tbfr, SL(T0, 416u)).read(uint(idx >> 5u)).x);
        const B cb6row = cb6;
        float3 baseB, baseS;        // what the second target and the shading normal start from
        float blend;                // how far they lean to the coat normal
        uint lean;
        if ((tflags & F_8192) == 0u) {
            const uint k = uint(255.0f * g5.y);
            lean = (uint(255.0f * g4.x) >> 6u) & 1u;
            const uint strand = ((k << 8u) & 1792u) | uint(255.0f * g5.x);
            const float flow = ((k & 8u) == 0u) ? g5.z : 0.0f;
            const bool has = strand != 2047u;
            float3 A = float3(1.0f, 0.0f, 0.0f), C = float3(0.0f, 1.0f, 0.0f), D = float3(0.0f, 0.0f, 1.0f);
            float3 Nh = Ng;
            if (has) {
                // The strand's root position and direction; a frame across the strand.
                const CBC sb = cbOf<CBC>(_BUF(SL(T0, 992u)));
                const float3 P0 = ldf3(sb, strand * 32u);
                D = ldf3(sb, strand * 32u + 12u);
                const float nd = -(fma(P0.z, D.z, fma(P0.x, D.x, zmul(P0.y, D.y))));
                A = normz(fma(D, float3(nd), P0));
                C = normz(float3(fma(D.z, P0.y, -zmul(D.y, P0.z)), fma(D.x, P0.z, -zmul(D.z, P0.x)), fma(D.y, P0.x, -zmul(D.x, P0.y))));
                if (1.0f > g5.z) {
                    const float4 r3 = rowf(cb6row, 3u);
                    const float4 j = _TEX(_T2fs, SL(T0, 1472u)).sample(_ab.ss[0].s, float2(zmul(r3.w, g1.y), zmul(r3.w, g1.z)), level(0.0f));
                    const float jy = zmul(r3.z, fma(j.y, 2.0f, -1.0f)), jx = zmul(r3.z, fma(j.x, 2.0f, -1.0f));
                    Nh = normz(fma(fma(float3(jx), A, zmul(C, jy)), float3(1.0f - g5.z), Ng));
                }
            }
            const float4 r3 = rowf(cb6row, 3u);
            s.N2 = normz(fma(Nc - Nh, float3(coatAO), Nh));
            s.ao = fma(r3.y - r3.x, coatAO, r3.x);
            s.flags = 1u | tflags;
            if (!has || !(0.019607844f < flow)) {
                baseB = Ng; baseS = Nh;
            } else {
                const float a = fma(g1.z, 2.0f, -1.0f), b = fma(g1.y, 2.0f, -1.0f);
                const float4 r4 = rowf(cb6row, 4u), r5 = rowf(cb6row, 5u);
                const float3 V = fma(C, float3(a), zmul(A, b));
                const float rV = rsqrt(len2(V));
                const float3 W0 = fma(-V, float3(rV), -D);
                const float e = -(exp2(zmul(r5.z, log2(sat(zmul(r5.x, sqrt(fma(b, b, a * a))))))));
                const float3 H = fma(float3(e), zmul(W0, r5.y), fma(float3(r5.y), W0, D));
                const float rH = rsqrt(len2(H));
                const float3 Hn = zmul(H, rH);
                const float3 M = fma(fma(H, float3(rH), -Ng), float3(flow), Ng);
                const float3 Vn = zmul(V, rV);
                const float d = fma(-Vn.z, Hn.z, fma(-Vn.x, Hn.x, -zmul(Vn.y, Hn.y)));
                const float3 Q = fma(-Hn, float3(d), -Vn);
                const float3 Mn = zmul(M, rsqrt(len2(M)));
                const float3 Qn = normz(Q);
                s.T = Qn.zyx;
                s.aniso = r4.y;
                s.flags = 2053u | tflags;
                s.rough = r4.x;
                baseB = Mn; baseS = Mn;
            }
            s.col = float3(refl.x);
            s.rough2 = rough0;
            s.N = Nh;
            s.specW = 1.0f;
            blend = coatAO;
            // Flag 2048: the strand's colour replaces the reflectance where the albedo is not black.
            if (((s.flags >> 11u) & 1u) == 1u) {
                const float w = zmul(rowf(cb6row, 4u).z, flow);
                const float lit = sat(333.33334f * (-0.002f + fma(0.0721f, g0.z, fma(0.2125f, g0.x, 0.7154f * g0.y))));
                s.col = fma(float3(w), g0.xyz - refl.x, float3(refl.x)) * lit;
            }
        } else {
            const bool has = cover != 0u;
            const float k = has ? coatAO : 0.0f;
            const uint any = (uint(255.0f * g5.x) & 128u) | cover;
            lean = (any != 0u) ? ((uint(255.0f * g4.x) >> 6u) & 1u) : 0u;
            // The decal's own roughness, through three tables indexed by the id in g4.zw.
            const uint id = (uint(255.0f * g4.w) << 8u) | uint(255.0f * g4.z);
            float own = 0.0f;
            if (id != 65535u && (stencil & 3u) == 1u) {
                const uint a = ldu(cbOf<CBC>(_BUF(SL(T0, 1344u))), id * 48u + 28u);
                const uint b = ldu(cbOf<CBC>(_BUF(SL(T0, 64u))), (a >> 16u) * 416u + 356u);
                own = ldf(cbOf<CBC>(_BUF(SL(T0, 480u))), b * 60u + 52u);
            }
            s.rough13 = fma(own, g5.y - rough0, rough0);
            if (has) {
                s.N2 = normz(fma(float3(k), Nc - Ng, Ng));
                s.ao = zmul(rowf(cb6row, 3u).y, k);
            }
            s.flags = F_16 | tflags;
            blend = has ? coatAO : 0.0f;
            baseB = Ng; baseS = Ng;
        }
        if ((s.flags & F_HAIR) != 0u || cover != 0u) {
            if (lean != 0u) {
                baseB = normz(fma(float3(blend), s.N2 - baseB, baseB));
                baseS = normz(fma(float3(blend), s.N2 - baseS, baseS));
            }
        }
        s.coat = 1.0f - g1.w;
        s.B = baseB; s.S = baseS;
    }

    // ---- what the layers are ----
    const float bias = ldf(cb15, 416u);
    const bool skin = (s.flags & F_SKIN) != 0u;
    const bool st5 = st == 5u;
    const float roughB = sat(bias + s.rough);
    const float rough2B = sat(bias + s.rough2);
    const float3 Vd = zmul(ray, -rsqrt(len2(ray)));

    // Tangent and bitangent about the shading normal.
    float3 T = s.T, Bt;
    if ((s.flags & 33280u) == 33280u) {                           // type 25: no tangent stored
        const bool up = 0.99f > fabs(s.S.z);
        const float u1 = up ? 1.0f : 0.0f, u0 = up ? 0.0f : 1.0f;
        const float p = s.S.y * u1, q = u0 * s.S.y, w = fma(u1, s.S.x, -(u0 * s.S.z));
        const float r = rsqrt(fma(q, q, fma(w, w, p * p)));
        T = float3(zmul(q, r), zmul(w, r), zmul(r, -p));
        Bt = float3(fma(T.x, s.S.y, -zmul(T.y, s.S.z)), fma(T.z, s.S.z, -zmul(T.x, s.S.x)), fma(T.y, s.S.x, -zmul(T.z, s.S.y)));
    } else {
        const float c0 = fma(T.x, s.S.x, -zmul(T.z, s.S.z));
        const float c1 = fma(T.y, s.S.z, -zmul(T.x, s.S.y));
        const float c2 = fma(T.z, s.S.y, -zmul(T.y, s.S.x));
        const float r = rsqrt(fma(c2, c2, fma(c1, c1, c0 * c0)));
        Bt = float3(zmul(r, c1), zmul(r, c0), zmul(r, c2));
    }

    const float aoB = sat(zmul(aoScale, s.ao));
    const float anisoS = zmul(clampc(s.anisoFlip ? -s.aniso : s.aniso, -0.95f, 0.95f), s.coat);
    const bool hair = ((s.flags >> 10u) & 1u) == 1u;
    const float wet = hair ? zmul(aoB, s.coat) : aoB;             // coverage of the coat layer
    const bool emisOn = ((s.flags >> 3u) & 1u) == 1u;
    float3 emis = emisOn ? zmul(s.emis, s.coat) : float3(1.0f);
    if (emisOn && !water) emis = zmul(emis, 1.0f - wet);
    const bool specOn = (s.flags & F_SPEC) == 1u;
    const float f0 = specOn ? s.f0 : 0.04f;
    const float specW = specOn ? zmul(s.specW, s.coat) : 0.0f;
    float3 col = skin ? zmul(s.col, fmax(0.5f, s.skinMin)) : s.col;
    const uint flags = (hair && 1.0f > s.coat) ? (522239u & s.flags) : s.flags;

    // Roughness of the base layer and of the emissive one.
    float roughE = 0.0f, roughL = 0.0f;
    if ((flags & F_16384) == 0u) {
        if ((flags & F_EMIS) == 0u) {
            roughL = roughB;
            if ((flags & 9344u) == 0u) {
                const float t = sat(ldf(cb13, 1588u) + roughB);
                roughL = fma(ldf(cb13, 1596u), ldf(cb13, 1592u) - t, t);
            }
        } else {
            const bool b1 = ((flags >> 1u) & 1u) == 1u;
            const float under = b1 ? roughB : s.emisRough;
            roughE = b1 ? ldf(cb12, 312u) : roughB;
            float over = under;
            if (!water) {
                const uint h = ldu(cb12, 448u);
                const float lo = halfLo(h);
                const float rr = posInf(1.0f / (halfLo(h >> 16u) - lo));
                over = 1.0f - fmin(0.9f, fma(ldf(cb12, 428u), sat(zmul(rr, wet - lo)), 1.0f - under));
            }
            roughL = fma(over - roughE, s.coat, roughE);
        }
    }
    float roughS = roughL;
    if (specOn) roughS = fma(max0(roughL, rough2B) - roughL, specW, roughL);
    const bool hairF = ((flags >> 10u) & 1u) == 1u;
    float roughC = 0.0f;                                          // the coat layer's
    if (!(0.0f >= wet || hairF)) {
        if ((flags & F_SKIN) != 0u) roughC = fma(-0.39999998f, wet, 1.0f);
        else if ((flags & F_8192) == 0u) roughC = fma(roughS, -(wet * wet), roughS);
        else {
            const float k = zmul(ldf(cb6, 32u), wet);
            roughC = fma(ldf(cb6, 28u) - roughS, sat(k * k), roughS);
        }
    }

    // ---- which layer this pixel shows this frame (a dither over pixel and frame) ----
    const float fr = float(((ldu(cb13, 1520u) + 18u) & 63u) & 255u);
    const bool wetOn = 0.0f < wet;
    float rnd = fract(fma(0.06711056f, fma(5.588238f, fr, fx), 0.00583715f * fma(5.588238f, fr, fy)));
    rnd = fract(52.982918f * ((rnd >= 1.0f) ? 0.99999994f : rnd));
    rnd = (rnd >= 1.0f) ? 0.99999994f : rnd;
    const bool st2 = st == 2u;
    uint layer = 0u, sub = 0xffffffffu;
    if (wetOn && (hairF || rnd < sat(zmul(5.0f, wet)))) {
        layer = st2 ? 0u : 3u;
        sub = st2 ? 3u : 0u;
    }
    if (0.0f < specW && (flags & 1025u) == 1u && rnd < sat(specW + specW)) {
        if (wetOn && st2) { layer = 3u; sub = 2u; }
        else if (sub == 0xffffffffu) { layer = 2u; sub = 0u; }
        else sub = 2u;
    }
    const bool emisLit = 0.0f < emis.x || 0.0f < emis.y || 0.0f < emis.z;
    const bool flagEmis = ((flags >> 3u) & 1u) == 1u;
    if (flagEmis && emisLit && sub == 0xffffffffu) layer = 1u;

    // ---- reflectance of the pixel (only its brightness is used below) ----
    if ((flags & 12u) == 12u) {
        float3 c = float3(sat(zmul(zmul(25.0f, emis.x), col.x)), sat(zmul(zmul(25.0f, emis.y), col.y)), sat(zmul(zmul(25.0f, emis.z), col.z)));
        if (s.gray) {
            const float lum = fma(0.0721f, c.z, fma(0.2125f, c.x, zmul(0.7154f, c.y)));
            c = fma(float3(ldf(cb12, 320u)), lum - c, c);
        }
        float w = s.coat;
        if ((flags & 9248u) == 32u) {
            const float u = sat(zmul(33.333336f, max0(max0(emis.x, emis.y), emis.z)));
            w = zmul(zmul(u * u, s.coat), (-2.0f * u) + 3.0f);
        }
        col = fma(float3(w), c - col, col);
    }
    const bool spec1 = (flags & 1u) == 1u;
    if (spec1) {
        const float sf = sqrt(f0);
        const float a = 1.0f + sf, inv = 1.0f / (1.0f - sf);
        const float p = fma(-a, inv, 1.0f), q = fma(a, inv, 1.0f);
        const float3 t = float3(underFilm(col.x, p, q), underFilm(col.y, p, q), underFilm(col.z, p, q));
        col = fma(fma(t, t, -col), float3(specW), col);
    }
    const bool flagSkin = (flags & F_SKIN) != 0u;
    if (wetOn && !flagSkin) {
        const float3 t = float3(underFilm(col.x, -0.33000004f, 2.33f), underFilm(col.y, -0.33000004f, 2.33f), underFilm(col.z, -0.33000004f, 2.33f));
        col = fma(fma(t, t, -col), float3(spec1 ? zmul(wet, 1.0f - specW) : wet), col);
    }
    if (!flagSkin && water) {
        const float3 t = float3(underFilm(col.x, -0.33000004f, 2.33f), underFilm(col.y, -0.33000004f, 2.33f), underFilm(col.z, -0.33000004f, 2.33f));
        col = spec1 ? fma(t * t - col, float3(1.0f - specW), col) : t * t;
    }
    const float rough13 = (((flags >> 13u) & 1u) == 1u) ? s.rough13 : roughS;

    // What the 2x2 block's mask needs from this pixel.
    quadType = ((stencil & 3u) == 1u) ? 1u : 0u;
    quadBits = (1u ^ (((flags >> 10u) & 1u) | (2u & (flags >> 6u)))) << ((((pix.y << 2u) & 4u) | (2u & (pix.x << 1u))) & 31u);

    // ---- the shown layer's normal and roughness ----
    float3 Nsel = s.S;
    float r = rough13;
    if (layer == 1u) r = roughE;
    else if (layer == 2u) { Nsel = s.N; r = spec1 ? rough2B : 0.0f; }
    else if (layer == 3u) { Nsel = s.N2; r = roughC; }
    const float roughOut = sat(bias + r);
    const bool coatLayer = layer == 3u;
    const float roughT = (0.5f > s.ao && coatLayer) ? sat(zmul(0.9090909f, 0.1f + roughOut)) : roughOut;
    const float4 r46 = rowf(cb15, 46u);
    const float fade = sat(st2 ? fma(r46.z, roughT, r46.w) : fma(r46.x, roughT, r46.y));
    const float4 rk = coatLayer ? rowf(cb15, 12u) : rowf(cb15, 19u);

    // Is the pixel kept for the reflection passes? A dithered threshold on roughness and facing.
    bool keep;
    if (ldu(cb15, 31u * 16u + 12u) == 0u) keep = true;
    else if ((flags & F_HAIR) != 0u) keep = false;
    else if (flagSkin || layer == 1u) keep = true;
    else {
        bool test = true;
        if (ldu(cb15, 43u * 16u + 8u) != 0u) {
            if (st == 3u || (st == 4u && ((flags >> 4u) & 1u) == 1u && 0.0f < roughT)) test = false;
            else if (water) {
                const uint2 m2 = uint2(min(ldu(cb13, 900u) - 1u, pix.x), min(ldu(cb13, 904u) - 1u, pix.y >> 4u));
                test = (as_type<uint>(_TEX(_T2fs, SL(T0, 4064u)).read(m2, 0u).x) & rowBit) != 0u;
            }
        }
        keep = true;
        if (test) {
            bool inside = false;
            if (st == 6u) {
                // Inside the box of four planes and on its floor: kept without the dither.
                const float n = ldf(cb0, 52u), f = ldf(cb0, 56u);
                const float lin = zmul(zmul(f, n), 1.0f / fma(f - n, depth, n));
                const float3 P = zmul(ray, lin);
                const bool onFloor = 0.1f >= fabs(fma(ldf(cb13, 524u), P.x, fma(ldf(cb13, 528u), P.y, fma(P.z, ldf(cb13, 532u), ldf(cb13, 540u)))));
                inside = onFloor;
                for (uint o = 756u; inside && o < 820u; o += 16u)
                    inside = 0.0f < fma(ldf(cb13, o), P.x, fma(ldf(cb13, o + 4u), P.y, fma(ldf(cb13, o + 8u), P.z, ldf(cb13, o + 12u))));
                const float gate = ldf(cb13, 352u);
                inside = inside && !(gate < 1.0f || gate > 1.0f);
            }
            if (!inside) {
                const float4 r16 = rowf(cb15, 16u);
                const float lane = float(((ldu(cb15, 24u * 16u) & 7u) + 4u) & 255u);
                const float wsel = stBit3 ? 1.0f : 0.0f;
                float d = fract(fma(0.06711056f, fma(5.588238f, lane, cx), zmul(0.00583715f, fma(5.588238f, lane, cy))));
                d = fract(zmul(52.982918f, (d >= 1.0f) ? 0.99999994f : d));
                d = (d >= 1.0f) ? 0.99999994f : d;
                const float byRough = sat(stBit3 ? fma(r16.x, roughT, r16.y) : fma(r16.z, roughT, r16.w));
                const float facing = fma(Vd.z, Nsel.z, fma(Vd.x, Nsel.x, zmul(Vd.y, Nsel.y))) + roughT;
                const float byFacing = zmul(sat(fma(facing, fma(rk.x - rk.z, wsel, rk.z), fma(rk.y - rk.w, wsel, rk.w))), fade);
                keep = max0(byRough, byFacing) > d;
            }
        }
    }

    // Anisotropic surfaces that are kept: bend the normal toward the view across the grain.
    float3 Nout = Nsel;
    if (layer == 0u && ((flags >> 2u) & 1u) == 1u && keep) {
        const float3 g = (0.0f > anisoS) ? T : Bt.zyx;
        const float3 x = float3(fma(g.y, Vd.z, -zmul(g.x, Vd.y)), fma(g.z, Vd.y, -zmul(g.y, Vd.x)), fma(g.x, Vd.x, -zmul(g.z, Vd.z)));
        const float k = zmul(sat(zmul(5.0f, (roughOut * roughOut) * (roughOut * roughOut))), fabs(anisoS));
        const float ny = fma(k, fma(x.y, g.z, -zmul(x.x, g.x)) - Nsel.y, Nsel.y);
        const float nx = fma(k, fma(x.z, g.x, -zmul(x.y, g.y)) - Nsel.x, Nsel.x);
        const float nz = fma(k, fma(x.x, g.y, -zmul(x.z, g.z)) - Nsel.z, Nsel.z);
        Nout = normz(float3(nx, ny, nz));
    }
    const float3 e1 = octEncode(Nout);
    _TEX(_T2fw, SL(T1, 96u)).write(float4(0.003921569f * e1.x, 0.003921569f * e1.y, 0.003921569f * e1.z, roughOut), pix);

    // The second normal: the base, or for skin its second lobe (pushed off the surface under stencil 5).
    float3 n2 = skin ? s.N6 : s.B;
    if (st5 && skin) n2 = normz(fma(float3(0.99f), s.S, s.N6));
    const float3 e2 = octEncode(n2);
    _TEX(_T2fw, SL(T1, 160u)).write(float4(0.003921569f * e2.x, 0.003921569f * e2.y, 0.003921569f * e2.z,
                                           0.003921569f * float(uint(zmul(127.0f, rough13)) | (flags & F_SKIN))), pix);

    // The classification byte.
    uint cls = layer << 4u;
    if ((flagEmis && emisLit) || sub != 0xffffffffu) cls |= 8u;
    if (keep) {
        cls |= 4u;
    } else {
        const uint aniso = (layer == 0u && ((flags >> 2u) & 1u) == 1u) ? ((_ab.ud[6] != 1u) ? type : 30u) : 0u;
        cls |= (aniso == 30u || aniso == 2u) ? 2u : ((aniso == 13u) ? 3u : 1u);
        const float bright = max0(max0(col.x, col.y), col.z);
        if (1.0f == sat(zmul(2.7027028f, -0.08f + bright)) && 0.05f > roughT && 1u < (layer - 1u)) cls |= 128u;
    }
    _TEX(_T2fw, SL(T1, 192u)).write(float4(as_type<float>(cls)), pix);
}

// ---- one thread ------------------------------------------------------------------------
template <typename B> static void run(uint3 _gid, uint _lane, constant uchar *_rh, constant _AB &_ab,
                                      threadgroup atomic_uint *_l0)
{
    // Which half of the 64-thread wave this group of 32 lanes is (as the translated function finds it).
    atomic_store_explicit(&_l0[2u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = simd_broadcast_first(atomic_fetch_add_explicit(&_l0[2u], (_lane == 0u) ? 32u : 0u, memory_order_relaxed));
    const uint idx = (base + _lane) & 63u;
    // Morton order inside the 8x8 tile.
    const uint2 pix = (_gid.xy << 3u) + uint2((idx & 1u) | ((idx >> 1u) & 2u) | ((idx >> 2u) & 4u),
                                               ((idx >> 1u) & 1u) | ((idx >> 2u) & 2u) | ((idx >> 3u) & 4u));
    const uint T0 = _ab.ud[4], T1 = _ab.ud[5];

    const float depth = _TEX(_T2fs, SL(T0, 3520u)).read(pix, 0u).x;
    bool masked = false;
    if (ldu(cbOf<B>(_BUF(SL(T0, 5664u))), 157u * 16u + 8u) != 0u)
        masked = as_type<uint>(_TEX(_T2fs, SL(T0, 1664u)).read(pix >> 4u, 0u).x) != 0u;
    const bool active = !(0.0f == depth) && !masked;
    if (!active) {
        // Sky or masked out: clear this pixel in four targets.
        const B cb0 = cbOf<B>(_BUF(T1 >> 5u));
        const uint2 c = uint2(uint(min0(float(pix.x), ldf(cb0, 68u) + -1.0f)), uint(min0(float(pix.y), ldf(cb0, 72u) + -1.0f)));
        _TEX(_T2fw, SL(T1, 64u)).write(float4(1.0f), pix);
        _TEX(_T2fw, SL(T1, 224u)).write(float4(0.0f), c);
        _TEX(_T2fw, SL(T1, 128u)).write(float4(0.0f), c);
        _TEX(_T2fw, SL(T1, 192u)).write(float4(0.0f), pix);
    }
    // Nothing more when the whole tile is sky.
    atomic_store_explicit(&_l0[idx >> 5u], uint(ulong(simd_ballot(active))), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any = atomic_load_explicit(&_l0[0u], memory_order_relaxed) | atomic_load_explicit(&_l0[1u], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any == 0u) return;

    uint quadType = 0u, quadBits = 0u;
    if (active) shade<B>(pix, _rh, _ab, depth, quadType, quadBits);

    // Half resolution: one texel per 2x2 block that holds a pixel of stencil type 1, with the four
    // pixels' two-bit codes; written by the block's first lane.
    const uint quad = _lane & 0xfffffffcu, sub = (_lane & 3u) << 1u;
    const ushort lh = ushort(quad | ((177u >> sub) & 3u)), lv = ushort(quad | ((78u >> sub) & 3u));
    const uint typeH = simd_shuffle(quadType, lh) | quadType;
    const uint bitsH = simd_shuffle(quadBits, lh) | quadBits;
    const uint typeQ = typeH | simd_shuffle(typeH, lv);
    const uint bitsQ = bitsH | simd_shuffle(bitsH, lv);
    if ((_lane & 3u) == 0u && typeQ != 0u)
        _TEX(_T2fw, SL(T1, 32u)).write(float4(as_type<float>(bitsQ)), pix >> 1u);
}

// A view holds every constant offset the kernel loads from it.
static inline bool holds(constant _Buf *b, uint bytes) { return (uint(b->meta) >> 2) >= (bytes >> 2); }

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[3];
    const uint T0 = _ab.ud[4], T1 = _ab.ud[5];
    // The test is the same for every thread of the group, so the barriers stay uniform.
    const bool plain = holds(_BUF(T1 >> 5u), 84u) && holds(_BUF(SL(T0, 5664u)), 2528u) && holds(_BUF(SL(T0, 704u)), 508u)
        && holds(_BUF(SL(T0, 768u)), 1616u) && holds(_BUF(SL(T0, 5696u)), 64u) && holds(_BUF(SL(T0, 5504u)), 752u)
        && holds(_BUF(SL(T0, 5568u)), 96u);
    if (plain) run<CBF>(_gid, _lane, _rh, _ab, _l0);
    else run<CBC>(_gid, _lane, _rh, _ab, _l0);
}
