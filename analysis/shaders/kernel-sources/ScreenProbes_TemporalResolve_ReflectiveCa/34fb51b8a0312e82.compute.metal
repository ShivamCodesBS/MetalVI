// ScreenProbes_TemporalResolve_ReflectiveCa (34fb51b8a0312e82), written by hand from the translator's
// output (translated/34fb51b8a0312e82.compute.metal). Interface (main0, _rh/_sh/_AB, heap macros, texture
// typedefs) kept. See ScreenProbes_TemporalResolve_ReflectiveCa.md for what it does and where it departs.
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
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- helpers ---------------------------------------------------------------------------------
// The console's multiply: a zero operand wins over infinity and NaN, and the zero is +0.
static inline float zm(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zm(float a, float3 b) { return float3(zm(a, b.x), zm(a, b.y), zm(a, b.z)); }
static inline float3 zm(float3 a, float b) { return float3(zm(a.x, b), zm(a.y, b), zm(a.z, b)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline uint fbits(float x) { return as_type<uint>(x); }
static inline float4 bits4(uint u) { return float4(as_type<float>(u)); }
// fract as the console has it: never 1.
static inline float frac1(float x) { float f = fract(x); return (f >= 1.0f) ? 0.99999994f : f; }

// Checked buffer loads, bounded exactly as the game's translated function bounds them (_ldc): a load past
// the view's length reads through the null address, without a branch. Every offset in this kernel is a
// constant.
struct View { device uint *p; uint words; };
static inline View view(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ld(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.words) ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(View b, uint o) { return as_type<float>(ld(b, o)); }
static inline float4 row(View b, uint i) { return float4(ldf(b, i * 16u), ldf(b, i * 16u + 4u), ldf(b, i * 16u + 8u), ldf(b, i * 16u + 12u)); }
static inline uint4 rowu(View b, uint i) { return uint4(ld(b, i * 16u), ld(b, i * 16u + 4u), ld(b, i * 16u + 8u), ld(b, i * 16u + 12u)); }
static inline float3 row3(View b, uint i) { return float3(ldf(b, i * 16u), ldf(b, i * 16u + 4u), ldf(b, i * 16u + 8u)); }

// Octahedral normal from two signed coordinates: the unnormalised vector.
static inline float3 oct(float a, float b) {
    float z = (1.0f - fabs(a)) - fabs(b);
    float t = sat(-z);
    return float3(((0.0f <= a) ? -t : t) + a, ((0.0f <= b) ? -t : t) + b, z);
}
static inline float rlen(float3 v) { return rsqrt(fma(v.z, v.z, fma(v.x, v.x, v.y * v.y))); }

static inline float luma(float3 c) { return fma(0.0721f, c.z, fma(0.2125f, c.x, 0.7154f * c.y)); }

// Shared-exponent packing (9:9:9:5) of a colour clamped to [0, 65408], NaN to 0. (The console's clamp
// has a separate NaN arm and can give -0 for 0; neither survives the packing, see the notes.)
static inline float clamp_hdr(float v) { return fmin(fmax(v, 0.0f), 65408.0f); }
static inline uint pack_rgb9e5(float3 c) {
    float x = clamp_hdr(c.x), y = clamp_hdr(c.y), z = clamp_hdr(c.z);
    float m = fmax(fmax(fmax(1.5258789e-5f, x), y), z);
    uint e = 0x7f800000u & (125845504u + fbits(m));
    float ef = as_type<float>(e);
    return (fbits(ef + z) << 18u) | ((e << 4u) + 268435456u) | (fbits(ef + y) << 9u) | (511u & fbits(ef + x));
}

// Four texels of an RGB texture, as gather returns them (x, y, z, w = the footprint's four corners).
struct Quad { float4 r, g, b; };
static inline Quad gather_rgb(_T2fs t, sampler s, float2 uv) {
    Quad q;
    q.r = t.gather(s, uv, int2(0), component::x);
    q.g = t.gather(s, uv, int2(0), component::y);
    q.b = t.gather(s, uv, int2(0), component::z);
    return q;
}
static inline float3 texel(Quad q, uint k, bool on) { return on ? float3(q.r[k], q.g[k], q.b[k]) : float3(0.0f); }
// Weighted sum of the four texels in the console's order (z, w, y, x); a texel whose weight is not
// above zero counts as black.
static inline float3 blend4(Quad q, float4 w) {
    float3 acc = texel(q, 2, 0.0f < w.z) * w.z;
    acc = fma(texel(q, 3, 0.0f < w.w), float3(w.w), acc);
    acc = fma(texel(q, 1, 0.0f < w.y), float3(w.y), acc);
    return fma(texel(q, 0, 0.0f < w.x), float3(w.x), acc);
}

// What the pass needs of the pixel to weigh one history texel.
struct Pixel {
    float viewZ, invZ;        // linear depth, 1 / max(1e-5, depth)
    float depthBias;          // row 16 .w
    float depthScale;         // row 16 .z when the reprojection error is large, else row 7 .w
    float mismatch;           // saturated reprojection error
    uint cls;                 // surface class 0..3
    bool useNormal;           // row 8 .w > 0 (or NaN)
    bool classOneOrTwo;
    float normalSlack;        // 0.01 - row 8 .w * error
    float3 n;                 // unit normal
};
struct History {
    float sumW, sumCount, sumAdj, facing;
    float4 w;                 // per texel weight, gather order
    float4 mat;               // per texel material value
};

static inline void tap(thread History &h, uint k, bool skip, float absDepth, uint meta, float nx, float ny,
                       float bilinear, Pixel px)
{
    if (skip) return;
    float dd = absDepth - px.viewZ;
    float rel = fmin(fabs(dd) * px.invZ, fabs(px.depthBias + dd) * px.invZ);
    float byDepth = sat(rel * px.depthScale);
    float rej = ((meta >> 6u) == px.cls) ? byDepth : 1.0f;
    if (px.useNormal) {
        float3 v = oct(fma(nx, 2.0f, -1.0f), fma(ny, 2.0f, -1.0f));
        float r = rlen(v);
        float nd = fma(r * v.z, px.n.z, fma(v.x * r, px.n.x, (v.y * r) * px.n.y));
        float facing = fmax(h.facing, sat(100.0f * (px.normalSlack + nd)));
        h.facing = px.classOneOrTwo ? facing : 1.0f;
        rej = (0.75f > nd) ? 1.0f : rej;
    }
    float keep = 1.0f - rej;
    float w = bilinear * keep;
    h.w[k] = w;
    h.mat[k] = 0.33333334f * float((meta >> 4u) & 3u);
    h.sumW = fma(bilinear, keep, h.sumW);
    h.sumCount = fma(w, float(meta & 15u), h.sumCount);
    h.sumAdj = fma(fma(-0.5f * sat(64.0f * rel), px.mismatch, 1.0f), w, h.sumAdj);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint tA = _ab.ud[4], tB = _ab.ud[5];
#define SLOT_A(off) ((tA + (off)) >> 5u)
#define SLOT_B(off) ((tB + (off)) >> 5u)
    const uint2 pix = uint2((_gid.x << 3u) + _lid.x, (_gid.y << 2u) + _lid.y);
    const float2 fpix = float2(pix);

    const View cbPass = view(_BUF(SLOT_B(896u)));
    const View cbView = view(_BUF(SLOT_B(0u)));
    const float4 screen = row(cbPass, 1u);                 // size, 1 / size
    if ((screen.x + -1.0f < fpix.x) || (screen.y + -1.0f < fpix.y)) return;

    const uint4 mode = rowu(cbPass, 2u);                 // x: history on, w: packed outputs
    const float depth = _TEX(_T2fs, SLOT_A(2752u)).read(pix, 0u).x;

    // No surface, or the pixel's 16x16 tile is flagged: clear the outputs.
    bool clear = (0.0f == depth);
    if (!clear) {
        uint4 g = rowu(view(_BUF(SLOT_A(3936u))), 157u);
        if (g.z != 0u && g.w != 0u)
            clear = fbits(_TEX(_T2fs, SLOT_A(1792u)).read(pix >> 4u, 0u).x) != 0u;
    }
    if (clear) {
        if (mode.w == 0u) {
            _TEX(_T2fw, SLOT_B(704u)).write(float4(0.0f), pix);
            _TEX(_T2fw, SLOT_B(672u)).write(float4(0.0f), pix);
        } else {
            _TEX(_T2fw, SLOT_B(736u)).write(float4(0.0f), pix);
            _TEX(_T2fw, SLOT_B(640u)).write(float4(0.0f), pix);
        }
        _TEX(_T2fw, SLOT_B(512u)).write(float4(ldf(cbView, 56u)), pix);
        _TEX(_T2fw, SLOT_B(576u)).write(float4(0.0f), pix);
        return;
    }

    const sampler smp0 = _ab.ss[0].s, smp1 = _ab.ss[1].s;
    const float2 uv = float2(sat(screen.z * (0.5f + fpix.x)), sat(screen.w * (0.5f + fpix.y)));
    const float2 ndc = float2(fma(uv.x, 2.0f, -1.0f), fma(uv.y, -2.0f, 1.0f));

    // ---- this pixel's surface
    const float4 nEnc = _TEX(_T2fs, SLOT_B(64u)).read(pix, 0u);
    const uint matBits = fbits(_TEX(_T2fs, SLOT_B(192u)).read(pix, 0u).x);
    const View cbExp = view(_BUF(SLOT_A(736u)));
    const float preExp = ldf(cbExp, 0u), postExp = ldf(cbExp, 4u);
    const uint flags = fbits(_TEX(_T2fs, SLOT_A(1856u)).read(pix, 0u).y);
    const float histScale = ldf(view(_BUF(SLOT_A(1216u))), 0u);
    const float3 cur = preExp * _TEX(_T2fs, SLOT_B(480u)).read(pix, 0u).xyz;

    // normal: two 12-bit octahedral coordinates in three 8-bit channels (255 * x: only the integer is used)
    const uint nLo = (uint(255.0f * nEnc.y) << 8u) | uint(255.0f * nEnc.x);
    const uint nAll = (uint(255.0f * nEnc.z) << 16u) | nLo;
    const float3 nRaw = oct(fma(0.0004884005f, float(nLo & 4095u), -1.0f),
                            fma(0.0004884005f, float((nAll >> 12u) & 4095u), -1.0f));
    const float3 N = nRaw * rlen(nRaw);                    // components are never -0, the length never 0

    const float matId = float((matBits >> 4u) & 7u);
    const float matVal = 0.14285715f * matId;
    const float rough0 = 0.06666667f * float(matBits & 15u);
    const bool matBit7 = ((matBits >> 7u) & 1u) == 1u;
    const uint f3 = flags & 7u;
    const bool isOne = (flags & 3u) == 1u, isTwo = (f3 == 2u);
    const uint cls = isOne ? 1u : isTwo ? 2u : ((f3 == 3u || ((flags >> 6u) & 1u) == 1u) ? 3u : 0u);

    const float viewZ = zm(ldf(cbView, 8u), 1.0f / ((ldf(cbView, 12u) + 1.0f) - depth));
    const float3 P = float3(zm(fma(ldf(cbView, 16u), ndc.x, fma(ldf(cbView, 20u), ndc.y, ldf(cbView, 24u))), viewZ),
                            zm(fma(ldf(cbView, 28u), ndc.x, fma(ldf(cbView, 32u), ndc.y, ldf(cbView, 36u))), viewZ),
                            zm(fma(ldf(cbView, 40u), ndc.x, fma(ndc.y, ldf(cbView, 44u), ldf(cbView, 48u))), viewZ));

    // ---- where it was last frame
    const float4 motion = _TEX(_T2fs, SLOT_A(2080u)).sample(smp0, uv, level(0.0f));
    const float2 prevUV = float2(fma(ldf(cbView, 76u), motion.x, uv.x), fma(ldf(cbView, 80u), motion.y, uv.y));
    const float2 pp = float2(fma(screen.x, prevUV.x, -0.5f), fma(screen.y, prevUV.y, -0.5f));
    const float2 gUV = float2(screen.z * (1.0f + floor(pp.x)), screen.w * (1.0f + floor(pp.y)));
    const float2 prevNdc = float2(fma(prevUV.x, 2.0f, -1.0f), fma(prevUV.y, -2.0f, 1.0f));

    // ---- history: defaults are "none" (the current colour, blend 0, one sample)
    History h;
    h.sumW = 0.0f; h.sumCount = 0.0f; h.sumAdj = 0.0f; h.facing = 0.0f;
    h.w = float4(0.0f); h.mat = float4(0.0f);
    float3 resolved = cur;
    float blend = 0.0f, roughScale = 1.0f, negMaxDepth = -0.0f;
    uint count = 1u;

    if (mode.x != 0u && fabs(prevNdc.x) < 1.0f && fabs(prevNdc.y) < 1.0f) {
        const float4 pd = fabs(_TEX(_T2fs, SLOT_B(32u)).gather(smp0, gUV, int2(0), component::x));
        const _T2fs prevNormal = _TEX(_T2fs, SLOT_B(448u));
        const float4 pnx = prevNormal.gather(smp0, gUV, int2(0), component::x);
        const float4 pny = prevNormal.gather(smp0, gUV, int2(0), component::y);
        const uint4 pmeta = as_type<uint4>(_TEX(_T2fs, SLOT_B(128u)).gather(smp0, gUV, int2(0), component::x));

        // reprojection error: where the reprojection matrix puts the pixel against where the motion
        // vector put it
        const View cbReproj = view(_BUF(SLOT_B(864u)));
        const float4 m0 = row(cbReproj, 26u), m1 = row(cbReproj, 27u), m2 = row(cbReproj, 28u), m3 = row(cbReproj, 29u);
        const float invW = 1.0f / (m3.w + fma(m2.w, P.z, fma(m1.w, P.y, zm(m0.w, P.x))));
        const float clipX = m3.x + fma(m2.x, P.z, fma(m1.x, P.y, zm(m0.x, P.x)));
        const float clipY = m3.y + fma(m2.y, P.z, fma(m1.y, P.y, zm(m0.y, P.x)));
        const float ey = prevUV.y - fma(zm(clipY, invW), -0.5f, 0.5f);
        const float ex = fma(-0.5f, zm(clipX, invW), -0.5f + prevUV.x);
        const float err = sqrt(fma(ey, ey, ex * ex));

        const uint4 tuneBits = rowu(cbPass, 8u);           // y, z: sample caps (ints), w: normal weight
        const float normalWeight = as_type<float>(tuneBits.w);
        Pixel px;
        px.viewZ = viewZ;
        px.invZ = 1.0f / fmax(1e-5f, viewZ);
        px.mismatch = sat(999.99994f * err);
        const float scaleFar = ldf(cbPass, 16u * 16u + 8u), scaleNear = ldf(cbPass, 7u * 16u + 12u);
        px.depthScale = (0.5f < px.mismatch) ? scaleFar : scaleNear;
        px.cls = cls;
        px.useNormal = !(normalWeight <= 0.0f);
        px.classOneOrTwo = (cls - 1u) < 2u;
        px.normalSlack = 0.01f - normalWeight * sat(250.0f * err);
        px.n = N;

        const float2 f = float2(frac1(pp.x), frac1(pp.y));
        const float2 g = 1.0f - f;
        const int2 ip = int2(int(pp.x), int(pp.y));
        const int2 last = int2(int(screen.x + -1.0f), int(screen.y + -1.0f));
        const int2 ip1 = int2(uint2(ip) + 1u);
        const bool x0out = last.x <= ip.x, y0out = last.y <= ip.y;
        const bool x1out = last.x <= ip1.x, y1out = last.y <= ip1.y;
        const bool skipW = x0out || y0out || ((ip.x | ip.y) < 0) || (0.0f == pd.w);
        const bool skipZ = y0out || (0.0f == pd.z) || x1out || ((ip1.x | ip.y) < 0);
        const bool skipX = x0out || (0.0f == pd.x) || y1out || ((ip1.y | ip.x) < 0);
        const bool skipY = x1out || y1out || (0.0f == pd.y) || ((ip1.x | ip1.y) < 0);
        px.depthBias = ldf(cbPass, 16u * 16u + 12u);

        tap(h, 3u, skipW, pd.w, pmeta.w, pnx.w, pny.w, g.y * g.x, px);
        tap(h, 2u, skipZ, pd.z, pmeta.z, pnx.z, pny.z, g.y * f.x, px);
        tap(h, 0u, skipX, pd.x, pmeta.x, pnx.x, pny.x, g.x * f.y, px);
        tap(h, 1u, skipY, pd.y, pmeta.y, pnx.y, pny.y, f.y * f.x, px);

        // normalise (all of this is selected, not branched on: `has` differs pixel to pixel)
        const bool has = 0.0f < h.sumW;
        const float inv = 1.0f / h.sumW;
        const uint histCount = 1u + uint(int(has ? fma(h.sumCount, inv, 0.5f) : 0.0f));
        const float conf0 = (h.sumAdj * inv) * h.facing;
        const float4 wn = h.w * inv;
        float conf = has ? conf0 : 1.0f;
        h.w = has ? wn : h.w;

        // history colour
        const float3 hist = histScale * blend4(gather_rgb(_TEX(_T2fs, SLOT_B(288u)), smp1, gUV), h.w);

        // confidence: scaled down by an occlusion term and by how far the history's material is from
        // this one
        const float4 lowParm = row(cbPass, 32u);           // x, y: the low-resolution size; z: material fade
        if (has && (flags & 23u) != 3u && ldf(cbPass, 13u * 16u + 12u) > 0.0f && !matBit7 && f3 != 5u) {
            // occlusion from the lower-resolution pair (depth in .y, value in .x), depth-aware bilinear
            const _T2fs lowRes = _TEX(_T2fs, SLOT_B(224u));
            const float4 ld4 = lowRes.gather(smp1, uv, int2(0), component::y);
            const float invZ3 = 1.0f / fmax(0.001f, viewZ);
            const float2 lf = float2(frac1(fma(lowParm.x, uv.x, -0.5f)), frac1(fma(lowParm.y, uv.y, -0.5f)));
            const float2 lg = 1.0f - lf;
            const float okX = (0.05f > zm(fabs(ld4.x - viewZ), invZ3)) ? 1.0f : 0.0f;
            const float okY = (0.05f > zm(fabs(ld4.y - viewZ), invZ3)) ? 1.0f : 0.0f;
            const float okZ = (0.05f > zm(fabs(ld4.z - viewZ), invZ3)) ? 1.0f : 0.0f;
            const float okW = (0.05f > zm(fabs(ld4.w - viewZ), invZ3)) ? 1.0f : 0.0f;
            const float bY = (lf.x * okY) * lf.y;
            const float bX = (lf.y * okX) * lg.x;
            const float bZ = (lf.x * okZ) * lg.y;
            const float bW = (lg.x * okW) * lg.y;
            float occl = 1.0f;
            if ((0.0f < bX) || (0.0f < bY) || (0.0f < bZ) || (0.0f < bW)) {
                const float4 lv = lowRes.gather(smp1, uv, int2(0), component::x);
                occl = fma(lv.z, bZ, fma(lv.w, bW, fma(lv.x, bX, lv.y * bY))) * (1.0f / ((bX + bY) + (bZ + bW)));
            }
            const float2 band = float2(ldf(cbPass, 11u * 16u + 8u), ldf(cbPass, 11u * 16u + 12u));
            const float k0 = 1.0f / (band.x - band.y);
            const float k = ((fbits(k0) & 0x7fffffffu) == 0x7f800000u) ? fabs(k0) : k0;   // either infinity counts as +inf
            const float matHist = fma(h.mat.x, h.w.x, fma(h.mat.y, h.w.y, fma(h.mat.w, h.w.w, h.mat.z * h.w.z)));
            const float o = sat(occl);
            const float o2 = o * o;
            conf = (((o2 * o2) * conf) * sat(k * (fabs(matVal - matHist) - band.y))) * fma(lowParm.z, -1.0f + matVal, 1.0f);
        }

        const float2 r25 = float2(ldf(cbPass, 25u * 16u), ldf(cbPass, 25u * 16u + 4u));
        const float rough1 = fma(r25.y, 1.0f - rough0, rough0);
        const float rough = ((isOne || isTwo) && r25.x > 0.0f) ? rough1 : rough0;
        const float countScale = ldf(cbPass, 30u * 16u + 8u);
        roughScale = countScale * rough;

        const float want = fmax(1.0f, countScale * ((16.0f * conf) * rough));
        const uint wantCount = uint(min(int(want), int(histCount)));
        count = has ? wantCount : 1u;
        const int cap = int((isOne || isTwo) ? tuneBits.z : tuneBits.y);
        blend = 1.0f - (1.0f / float(min(cap, int(count))));

        // blend in a square-root space above 1
        const float3 hs = select(hist, sqrt(hist), float3(1.0f) < hist);
        const float3 cs = select(cur, sqrt(cur), float3(1.0f) < cur);
        const float3 mix3 = fma(hs - cs, float3(blend), cs);
        resolved = select(mix3, mix3 * mix3, float3(1.0f) < mix3);
        negMaxDepth = 0.0f - fmax(fmax(fmax(pd.w, pd.z), pd.x), pd.y);
    }

    // ---- outputs
    const uint layerBits = fbits(_TEX(_T2fs, SLOT_B(256u)).read(pix, 0u).y);
    const bool second = ((layerBits >> 2u) & 1u) == 1u;
    const bool third = (layerBits & 8u) != 0u;

    const float3 outRGB = zm(postExp, resolved);
    if (mode.w == 0u) _TEX(_T2fw, SLOT_B(704u)).write(float4(outRGB, 0.0f), pix);
    else              _TEX(_T2fw, SLOT_B(736u)).write(bits4(pack_rgb9e5(outRGB)), pix);

    // normal re-encoded (octahedral, two channels)
    const float invL1 = 1.0f / ((fabs(N.y) + fabs(N.x)) + fabs(N.z));
    const float fold = sat(N.z * -invL1);
    const float ox = fma(fma(N.x, invL1, (0.0f <= N.x * invL1) ? fold : -fold), 0.5f, 0.5f);
    const float oy = fma(fma(N.y, invL1, (0.0f <= N.y * invL1) ? fold : -fold), 0.5f, 0.5f);

    const uint metaOut = (cls << 6u) | (uint(0.42857146f * matId) << 4u) | uint(min(15, int(count)));
    _TEX(_T2fw, SLOT_B(512u)).write(float4(zm(second ? -1.0f : 1.0f, viewZ)), pix);
    _TEX(_T2fw, SLOT_B(576u)).write(float4(ox, oy, 0.0f, 0.0f), pix);
    _TEX(_T2fw, SLOT_B(544u)).write(bits4(metaOut), pix);

    const View cbTone = view(_BUF(SLOT_A(3840u)));
    const bool blending = 0.0f < blend;
    float tone = 0.0f;                                     // exposure for the tone curve, where one is used
    if (second || (third && blending))
        tone = zm(ldf(cbTone, 9u * 16u), _TEX(_T2fs, SLOT_A(2560u)).read(uint2(0u), 0u).x);
    float fade = 0.0f;                                     // how much history the extra layers take
    if ((second || third) && blending) {
        // how much the direction to the reprojected point agrees with the direction to this one
        const float3 d0 = row3(cbPass, 21u), d1 = row3(cbPass, 22u), d2 = row3(cbPass, 23u);
        const float3 D = negMaxDepth * float3(fma(d0.x, prevNdc.x, fma(d0.y, prevNdc.y, d0.z)),
                                              fma(d1.x, prevNdc.x, fma(d1.y, prevNdc.y, d1.z)),
                                              fma(d2.x, prevNdc.x, fma(d2.y, prevNdc.y, d2.z)));
        const float rP = rlen(float3(P.y, P.x, P.z));
        const float rD = rsqrt(fma(D.z, D.z, fma(D.x, D.x, D.y * D.y)));
        const float3 p = rP * P, d = rD * D;               // unit directions
        const float align = sat(200.0002f * (-0.995f + fma(-p.z, d.z, fma(-p.x, d.x, -(p.y * d.y)))));
        fade = (blend * roughScale) * align;
    }

    // second layer: blended in tone-mapped space
    if (second) {
        const float3 c = preExp * _TEX(_T2fs, SLOT_B(352u)).read(pix, 0u).xyz;
        float3 t = zm(1.0f / fma(tone, luma(c), 1.0f), c);
        if (blending) {
            const float3 hc = histScale * blend4(gather_rgb(_TEX(_T2fs, SLOT_B(160u)), smp1, gUV), h.w);
            const float ht = 1.0f / fma(luma(hc), tone, 1.0f);
            t = fma(fma(hc, float3(ht), -t), float3(fade), t);
        }
        const float3 o = zm(postExp, zm(1.0f / fma(-luma(t), tone, 1.0f), t));
        if (ld(cbTone, 42u * 16u) == 0u) _TEX(_T2fw, SLOT_B(800u)).write(float4(o, 0.0f), pix);
        else                             _TEX(_T2fw, SLOT_B(608u)).write(bits4(pack_rgb9e5(o)), pix);
        _TEX(_T2fw, SLOT_B(768u)).write(float4(o, 0.0f), pix);
    }

    // third layer: the same, but a history texel counts only if it holds anything
    float3 o3 = float3(0.0f);
    if (third) {
        o3 = zm(preExp, _TEX(_T2fs, SLOT_B(96u)).read(pix, 0u).xyz);
        if (blending) {
            const Quad q = gather_rgb(_TEX(_T2fs, SLOT_B(416u)), smp1, gUV);
            const float4 sum = (q.g + q.r) + q.b;
            const float4 any = float4(0.0f < sum.x ? 1.0f : 0.0f, 0.0f < sum.y ? 1.0f : 0.0f,
                                      0.0f < sum.z ? 1.0f : 0.0f, 0.0f < sum.w ? 1.0f : 0.0f);
            const float4 w = float4(zm(any.x, h.w.x), zm(any.y, h.w.y), zm(any.z, h.w.z), zm(any.w, h.w.w));
            const float invSum = 1.0f / (fma(any.w, h.w.w, w.z) + fma(any.x, h.w.x, w.y));
            const float3 hc = zm(blend4(q, w), invSum);
            float3 t = zm(1.0f / fma(tone, luma(o3), 1.0f), o3);
            if ((0.0f < hc.x) || (0.0f < hc.y) || (0.0f < hc.z)) {
                const float3 hsc = zm(histScale, hc);
                const float ht = 1.0f / fma(luma(hsc), tone, 1.0f);
                t = fma(fma(hsc, float3(ht), -t), float3(fade), t);
            }
            o3 = zm(1.0f / fma(-luma(t), tone, 1.0f), t);
        }
        o3 = zm(postExp, o3);
    }
    if (ld(cbTone, 42u * 16u) == 0u) _TEX(_T2fw, SLOT_B(672u)).write(float4(o3, 0.0f), pix);
    else                             _TEX(_T2fw, SLOT_B(640u)).write(bits4(pack_rgb9e5(o3)), pix);

    // half-resolution 6:5:5 value, carried forward with the same blend (even pixels only)
    if (((pix.x | pix.y) & 1u) == 0u) {
        const uint q = fbits(_TEX(_T2fs, SLOT_B(384u)).read(pix >> 1u, 0u).x);
        float3 v = float3(sat(0.015873017f * float(q & 63u)),
                          sat(0.032258064f * float((q >> 6u) & 31u)),
                          sat(0.032258064f * float((q >> 11u) & 31u)));
        if (sat(prevUV.x) == prevUV.x && sat(prevUV.y) == prevUV.y) {
            const uint p = fbits(_TEX(_T2fs, SLOT_B(320u)).read(uint2(uint(rint(0.5f * pp.x)), uint(rint(0.5f * pp.y))), 0u).x);
            const float3 pv = float3(sat(0.015873017f * float(p & 63u)),
                                     sat(0.032258064f * float((p >> 6u) & 31u)),
                                     sat(0.032258064f * float((p >> 11u) & 31u)));
            v = fma(pv - v, float3(blend), v);
        }
        const uint packed = (uint(31.0f * sat(v.y)) << 6u) | uint(63.0f * sat(v.x)) | (uint(31.0f * sat(v.z)) << 11u);
        _TEX(_T2fw, SLOT_B(832u)).write(bits4(packed), (pix + 1u) >> 1u);
    }
}
