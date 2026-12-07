// ScreenProbes_RadianceSpatialFilter (8cb27ccf2d50c606), written by hand from the translator's output
// (kdump/translated.metal). Interface (main0, _rh/_sh/_AB, heap macros, texture typedefs) kept.
// One thread group = one probe, its 64 threads = the probe's 8x8 octahedral texels.
// See ScreenProbes_RadianceSpatialFilter.md for what it does and where it departs.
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

// ---- helpers ---------------------------------------------------------------------------------
// The console's multiply: a zero operand wins over infinity and NaN, and the zero is +0.
static inline float zm(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zm(float a, float3 b) { return float3(zm(a, b.x), zm(a, b.y), zm(a, b.z)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline uint fbits(float x) { return as_type<uint>(x); }
static inline float4 bits4(uint u) { return float4(as_type<float>(u)); }
static inline bool nan_(float x) { return (fbits(x) & 0x7fffffffu) > 0x7f800000u; }
// The console's min / max: of two zeros the negative one is the smaller.
static inline float cmin(float a, float b) { uint o = fbits(a) | fbits(b); return ((o & 0x7fffffffu) == 0u) ? as_type<float>(o) : fmin(a, b); }
static inline float cmax(float a, float b) { uint o = fbits(a) | fbits(b); return ((o & 0x7fffffffu) == 0u) ? as_type<float>(fbits(a) & fbits(b)) : fmax(a, b); }
// The console's clamp, with its arm for a NaN among the three.
static inline float clamp3(float x, float lo, float hi) {
    float m = fmin(x, lo);
    return (nan_(x) || nan_(lo) || nan_(hi)) ? fmin(m, hi) : fmax(m, fmin(fmax(x, lo), hi));
}
static inline float luma(float3 c) { return fma(0.0721f, c.z, fma(0.2125f, c.x, zm(0.7154f, c.y))); }
static inline float root_above_one(float x) { return (1.0f < x) ? sqrt(x) : x; }

// Checked buffer loads, bounded exactly as the game's translated function bounds them (_ldc): a load past
// the view's length reads through the null address, without a branch.
struct View { device uint *p; uint words; };
static inline View view(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ld(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.words) ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(View b, uint o) { return as_type<float>(ld(b, o)); }
static inline float4 row(View b, uint i) { return float4(ldf(b, i * 16u), ldf(b, i * 16u + 4u), ldf(b, i * 16u + 8u), ldf(b, i * 16u + 12u)); }
static inline float3 row3(View b, uint i) { return float3(ldf(b, i * 16u), ldf(b, i * 16u + 4u), ldf(b, i * 16u + 8u)); }

// Shared-exponent packing (9:9:9:5) of a colour clamped to [0, 65408], NaN to 0.
static inline float clamp_hdr(float v) { return fmin(fmax(v, 0.0f), 65408.0f); }
static inline uint pack_rgb9e5(float3 c) {
    float x = clamp_hdr(c.x), y = clamp_hdr(c.y), z = clamp_hdr(c.z);
    float m = fmax(fmax(fmax(1.5258789e-5f, x), y), z);
    uint e = 0x7f800000u & (125845504u + fbits(m));
    float ef = as_type<float>(e);
    return (fbits(ef + z) << 18u) | ((e << 4u) + 268435456u) | (fbits(ef + y) << 9u) | (511u & fbits(ef + x));
}
// The other way, unscaled: mantissas and 2^(exponent - 24).
static inline float rgb9e5_scale(uint r) { return exp2(float(int((r >> 27u) - 24u))); }

// A probe's normal (three bytes) and the tangent frame built on it. Components are never zero and the
// length never 0 (a byte decodes to an odd multiple of 1/255), so these products are plain.
struct Frame { float3 n; float3 tx; float3 ty; };
static inline Frame frame_of(uint w) {
    float x = fma(0.007843138f, float(w & 255u), -1.0f);
    float y = fma(0.007843138f, float((w >> 8u) & 255u), -1.0f);
    float z = fma(0.007843138f, float((w >> 16u) & 255u), -1.0f);
    float rs = rsqrt(fma(z, z, fma(x, x, y * y)));
    Frame f;
    f.n = float3(rs * x, rs * y, z * rs);
    float sgn = (f.n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = 1.0f / fma(z, rs, sgn);
    float t = f.n.y * a;
    float u = t * f.n.x;
    float sx = sgn * f.n.x;
    f.tx = float3(fma(a * f.n.x, sx, -1.0f), sgn * u, sx);
    f.ty = float3(u, fma(t, f.n.y, -sgn), f.n.y);
    return f;
}
// A world direction in the frame.
static inline float3 to_local(Frame f, float3 d) {
    return float3(fma(f.tx.z, d.z, fma(f.tx.y, d.y, f.tx.x * d.x)),
                  fma(f.ty.z, d.z, fma(f.ty.y, d.y, f.ty.x * d.x)),
                  fma(f.n.z, d.z, fma(f.n.y, d.y, f.n.x * d.x)));
}
// Hemisphere direction (frame space) to the octahedral square, both coordinates in [-1, 1].
static inline float2 oct_of(float3 l) {
    float ax = fabs(l.x), ay = fabs(l.y);
    float r = fmin(ax, ay) * (1.0f / (5.421011e-20f + fmax(ax, ay)));
    float p = fma(fma(fma(fma(fma(r, -0.025139097f, 0.041903883f), r, 0.08817707f), r, -0.24733374f), r, 0.0061572017f), r, 0.63622653f);
    float s = sqrt(1.0f - fabs(l.z));
    float at = (ax < ay) ? fma(-p, r, 0.99999595f) : fma(p, r, 4.0675855e-6f);
    float u0 = fma(s, -at, s);
    bool below = 0.0f > l.z;
    float u = below ? fma(-at, s, 1.0f) : u0;
    float v = below ? (1.0f - u0) : at * s;
    return float2(as_type<float>(fbits(u) ^ (0x80000000u & fbits(l.x))), as_type<float>(fbits(v) ^ (0x80000000u & fbits(l.y))));
}

// The console's unsigned divide by a number read from a buffer (reciprocal, two corrections).
static inline uint recip_of(uint d) {
    uint m = uint(zm(4294966800.0f, 1.0f / float(d)));
    return m + uint((ulong(m) * ulong((0u - d) * m)) >> 32ul);
}
static inline uint udiv(uint x, uint d, uint m) {
    uint q = uint((ulong(x) * ulong(m)) >> 32ul);
    uint r = x - q * d;
    bool c = d <= r;
    q = c ? q + 1u : q;
    r = c ? r - d : r;
    return (d <= r) ? q + 1u : q;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint tally[2];                      // [0] 2047 a texel, [1] 2047 a texel that changed
    const uint tA = _ab.ud[4], tB = _ab.ud[5];
#define SLOT_A(off) ((tA + (off)) >> 5u)
#define SLOT_B(off) ((tB + (off)) >> 5u)
    const uint probe = _gid.x;
    const View probes = view(_BUF(SLOT_A(1120u)));         // 12 bytes a probe: pixel and flags, depth, normal
    const uint w0 = ld(probes, probe * 12u);
    const float depth = ldf(probes, probe * 12u + 4u);
    const uint w2 = ld(probes, probe * 12u + 8u);
    if (depth < 0.0f) return;

    const uint tx = _lid.x & 7u, ty = ((_lid.y << 3u) + _lid.x) >> 3u;
    const uint2 pix = uint2(w0 & 8191u, (w0 >> 13u) & 8191u);
    const uint flags = w0 >> 26u;
    const float2 fpix = 0.5f + float2(pix);

    const View cbView = view(_BUF(SLOT_B(96u)));
    const float2 invSize = float2(ldf(cbView, 76u), ldf(cbView, 80u));
    const float3 vx = float3(ldf(cbView, 16u), ldf(cbView, 20u), ldf(cbView, 24u));
    const float3 vy = float3(ldf(cbView, 28u), ldf(cbView, 32u), ldf(cbView, 36u));
    const float3 vz = float3(ldf(cbView, 40u), ldf(cbView, 44u), ldf(cbView, 48u));

    // ---- this probe: normal, frame, view-space position
    const Frame own = frame_of(w2);
    const float3 N = own.n;
    const float2 uv = float2(zm(invSize.x, fpix.x), zm(invSize.y, fpix.y));
    const float2 ndc = float2(fma(uv.x, 2.0f, -1.0f), fma(uv.y, -2.0f, 1.0f));
    const float3 P = float3(zm(depth, fma(vx.x, ndc.x, fma(vx.y, ndc.y, vx.z))),
                            zm(depth, fma(vy.x, ndc.x, fma(vy.y, ndc.y, vy.z))),
                            zm(depth, fma(vz.x, ndc.x, fma(vz.y, ndc.y, vz.z))));

    // ---- this texel's direction: octahedral square -> hemisphere (concentric mapping) -> world
    const float ox = fma(0.25f, 0.5f + float(tx), -1.0f), oy = fma(0.25f, 0.5f + float(ty), -1.0f);
    const float qa = (ox + oy) * 0.5f, qb = (ox - oy) * 0.5f;
    const float h = (1.0f - fabs(qa)) - fabs(qb);
    const float rad = 1.0f - fabs(h);
    const bool radNot0 = (0.0f < rad) || (0.0f > rad);
    const float phi = radNot0 ? 0.7853982f * fma(fabs(qb) - fabs(qa), 1.0f / rad, 1.0f) : 0.0f;
    const float cosT = fma(-rad, rad, 1.0f);
    const float turn0 = fma(phi, 0.15915494f, -trunc(0.15915494f * phi));
    const float sinT = sqrt(fma(-rad, rad, 2.0f)) * rad;
    const float turn = (turn0 == 0.0f) ? turn0 : (turn0 - rint(turn0));
    const float ang = turn * 6.2831855f;
    const float cosP = (fabs(turn) == 0.25f) ? 0.0f : cos(ang);
    const float sinP = (fabs(turn) == 0.5f) ? 0.0f : sin(ang);
    const float lz = (0.0f > h) ? -fabs(cosT) : fabs(cosT);
    const float lx = ((0.0f > qa) ? -fabs(cosP) : fabs(cosP)) * sinT;
    const float ly = ((0.0f > qb) ? -fabs(sinP) : fabs(sinP)) * sinT;
    const float3 D = float3(fma(N.x, lz, fma(ly, own.ty.x, lx * own.tx.x)),
                            fma(N.y, lz, fma(ly, own.ty.y, own.tx.y * lx)),
                            fma(N.z, lz, fma(own.ty.z, ly, lx * own.tx.z)));

    // ---- grid, atlas position, pass constants
    const View cbGrid = view(_BUF(SLOT_A(896u)));
    const uint gridW = ld(cbGrid, 1796u), gridH = ld(cbGrid, 1800u), tile = ld(cbGrid, 1804u);
    const float fW = float(gridW), fH = float(gridH);
    const float4 motion = _TEX(_T2fs, SLOT_A(2080u)).read(pix, 0u);
    const uint atlasX0 = (probe << 3u) & 2040u, atlasY0 = (probe >> 5u) & 134217720u;
    const uint2 atlas = uint2(atlasX0 | tx, atlasY0 + ty);
    const _T2fs texDist = _TEX(_T2fs, SLOT_B(192u));
    const float dist0 = texDist.read(atlas, 0u).x;
    const float exposure = _TEX(_T2fs, SLOT_A(2560u)).read(uint2(0u), 0u).x;

    const View cbPass = view(_BUF(SLOT_B(512u)));
    const float cosCut = ldf(cbPass, 7u * 16u);
    const uint layers = ld(cbPass, 31u * 16u + 4u);
    const float depthBias = ldf(cbPass, 16u * 16u + 12u);
    const float3 pz = row3(cbPass, 23u);
    const float expK = zm(ldf(cbPass, 5u * 16u + 4u), exposure);
    const uint recip = recip_of(tile);
    const uint tileX = udiv(pix.x, tile, recip), tileY = udiv(pix.y, tile, recip);
    const float cutK0 = 1.0f / (1.0f - cosCut);
    const float cutK = ((fbits(cutK0) & 0x7fffffffu) == 0x7f800000u) ? fabs(cutK0) : cutK0;   // either infinity counts as +inf
    const uint radius = ((gridH * gridW) <= probe) ? 1u : 2u;
    const float invDepth = 1.0f / fmax(1e-5f, depth);

    // ---- last frame: the 2x2 grid probes around where this one was
    float3 prevSum = float3(0.0f);                         // probe radiance (mantissas scaled), per group
    float prevW = 0.0f;
    float3 histSum = float3(0.0f);                         // history atlas, per texel
    float histW = 0.0f;
    float cntDepth = 0.0f, cntMeta = 0.0f, cntAge = 0.0f, cntFacing = 0.0f;
    if (int(layers) > 0) {
        const uint prevX = uint(int(fma(fW, zm(invSize.x, motion.x + fpix.x), -0.5f)));
        const uint prevY = uint(int(fma(fH, zm(invSize.y, motion.y + fpix.y), -0.5f)));
        const View prevProbes = view(_BUF(SLOT_B(128u)));
        const float3 px3 = row3(cbPass, 21u), py3 = row3(cbPass, 22u);
        for (uint a = 0u; a < 2u; ++a) {
            const uint X = a + prevX;
            for (uint b = 0u; b < 2u; ++b) {
                const uint Y = b + prevY;
                if (int(Y | X) < 0 || gridW <= X || gridH <= Y) continue;
                const uint base = gridW * Y + X;
                for (uint l = 0u;;) {
                    const uint idx = base + (gridW * l) * gridH;
                    const uint q0 = ld(prevProbes, idx * 12u);
                    const float qd = ldf(prevProbes, idx * 12u + 4u);
                    const uint q2 = ld(prevProbes, idx * 12u + 8u);
                    if (qd < 0.0f) break;
                    const float meta = float(fbits(_TEX(_Tbfr, SLOT_B(64u)).read(idx).x));
                    const Frame f = frame_of(q2);
                    const float2 qp = float2(0.5f + float(q0 & 8191u), 0.5f + float((q0 >> 13u) & 8191u));
                    const float qdb = depthBias + qd;
                    const float rel = fmin(zm(fabs(qd - depth), invDepth), zm(fabs(qdb - depth), invDepth));
                    const float wDepth = sat(rel * -4.0f + 1.0f);
                    const float gx = zm(fW, fma(invSize.x, -qp.x, uv.x)), gy = zm(fH, fma(invSize.y, -qp.y, uv.y));
                    const float wSpace = zm(1.0f / fma(0.25f, fma(gx, gx, gy * gy), 1.0f), wDepth);
                    const float nd0 = fma(N.z, f.n.z, fma(N.x, f.n.x, N.y * f.n.y));
                    const float nd = (nd0 > 0.0f) ? nd0 : 0.0f;
                    const uint qflags = q0 >> 26u;
                    cntDepth = wDepth + cntDepth;
                    cntMeta = fma(meta, wDepth, cntMeta);
                    if (l == 0u && (qflags & 1u) != 0u) {
                        const uint r = fbits(_TEX(_Tbfr, SLOT_B(0u)).read(idx).x);
                        const float k = zm(rgb9e5_scale(r), zm(wSpace, nd));
                        prevSum = float3(fma(k, float(r & 511u), prevSum.x), fma(k, float((r >> 9u) & 511u), prevSum.y),
                                         fma(k, float((r >> 18u) & 511u), prevSum.z));
                        prevW = fma(wSpace, nd, prevW);
                    }
                    // per texel: the history atlas texel of that probe that looks the same way
                    const float3 loc = to_local(f, D);
                    const float2 o = oct_of(loc);
                    const uint cu = uint(fma(o.y + o.x, 4.0f, 4.0f)), cv = uint(fma(o.x - o.y, 4.0f, 4.0f));
                    const uint2 at = uint2(((idx << 3u) & 2040u) | min(7u, cu), ((idx >> 5u) & 134217720u) | min(7u, cv));
                    const float age = float(fbits(_TEX(_Tbfr, SLOT_B(32u)).read(idx).x));
                    const float pd = _TEX(_T2fs, SLOT_B(288u)).read(at, 0u).x;
                    const float3 prad = _TEX(_T2fs, SLOT_B(224u)).read(at, 0u).xyz;
                    const float2 qndc = float2(fma(zm(invSize.x, qp.x), 2.0f, -1.0f), fma(zm(invSize.y, qp.y), -2.0f, 1.0f));
                    const float dmin = cmin(dist0, pd);
                    // from that probe's old position along the ray to where this texel's ray ends
                    const float hy = fma(dmin, D.y, fma(fma(py3.x, qndc.x, fma(py3.y, qndc.y, py3.z)), qdb, -P.y));
                    const float hx = fma(dmin, D.x, fma(fma(px3.x, qndc.x, fma(px3.y, qndc.y, px3.z)), qdb, -P.x));
                    const float hz = fma(dmin, D.z, fma(fma(pz.x, qndc.x, fma(pz.y, qndc.y, pz.z)), qdb, -P.z));
                    const float hr = rsqrt(fma(hz, hz, fma(hx, hx, hy * hy)));
                    const float front = (0.0f < loc.z) ? 1.0f : 0.0f;
                    const float align = fma(zm(hz, hr), D.z, fma(zm(hx, hr), D.x, zm(zm(hy, hr), D.y)));
                    const float wl = zm(wSpace, sat(zm(cutK, align - cosCut)));
                    const float wlf = zm(wl, front);
                    cntAge = fma(age, zm(nd, wDepth), cntAge);
                    cntFacing = fma(nd, wDepth, cntFacing);
                    histW = fma(wl, front, histW);
                    histSum = float3(fma(wlf, prad.x, histSum.x), fma(wlf, prad.y, histSum.y), fma(wlf, prad.z, histSum.z));
                    if ((qflags & 32u) == 0u) break;
                    ++l;
                    if (int(l) >= int(layers) || l >= 4096u) break;
                }
            }
        }
    }

    const bool hasHist = 0.0f < histW;
    float3 hist = histSum;
    if (hasHist) hist = zm(ldf(view(_BUF(SLOT_A(1216u))), 0u), float3(zm(histSum.x, 1.0f / histW), zm(histSum.y, 1.0f / histW), zm(histSum.z, 1.0f / histW)));
    const uint histAge = (0.0f < cntFacing) ? uint(fma(cntAge, 1.0f / cntFacing, 0.5f)) : 0u;
    float3 prevRad = prevSum;
    float prevOn = prevW;
    if (!(0.0f >= prevW)) {
        const float hs = ldf(view(_BUF(SLOT_A(1216u))), 0u), inv = 1.0f / prevW;
        prevRad = float3(zm(hs, zm(prevSum.x, inv)), zm(hs, zm(prevSum.y, inv)), zm(hs, zm(prevSum.z, inv)));
        prevOn = 1.0f;
    }
    const bool hasDepth = 0.0f < cntDepth;
    const float metaAvg = hasDepth ? zm(cntMeta, 1.0f / cntDepth) : cntMeta;

    // ---- this frame: the texel itself, then the neighbouring probes
    const View cbExp = view(_BUF(SLOT_A(736u)));
    const float preExp = ldf(cbExp, 0u), postExp = ldf(cbExp, 4u);
    const _T2fs texNow = _TEX(_T2fs, SLOT_B(256u));
    const float3 cur = zm(preExp, texNow.read(atlas, 0u).xyz);
    const float curTone = 1.0f / fma(luma(cur), expK, 1.0f);

    float boxN = 1.0f;                                     // per texel: plain mean and variance
    float3 boxSum = cur, boxSq = cur * cur;
    float3 filtSum = float3(zm(cur.x, curTone), zm(cur.y, curTone), zm(cur.z, curTone));   // per texel: the filter
    float filtW = curTone;
    float prbW = 0.0f;                                     // per group: the probes' own radiance
    float3 prbSum = float3(0.0f), prbSq = float3(0.0f);

    if (layers != 0u) {
        const float spread = (histAge == 0u) ? 0.0625f : 0.5f;
        const float sx = spread * fW, sy = spread * fH;
        const bool ownRad = (flags & 1u) == 1u, single = (flags & 32u) == 0u;
        const float2 invAtlas = float2(ldf(cbGrid, 1812u), ldf(cbGrid, 1816u));
        const sampler smp = _ab.ss[0].s;
        for (uint dx = 0u - radius; int(dx) <= int(radius); ++dx) {
            const uint X = dx + tileX;
            for (uint dy = 0u - radius; int(dy) <= int(radius); ++dy) {
                const uint Y = dy + tileY;
                if (int(Y | X) < 0 || gridW <= X || gridH <= Y) continue;
                const bool notCentre = (dy | dx) != 0u;
                const uint base = gridW * Y + X;
                for (uint l = 0u;;) {
                    if (notCentre && int(l) > 0) break;
                    const uint idx = base + (gridW * l) * gridH;
                    const uint s0 = ld(probes, idx * 12u);
                    const float sd = ldf(probes, idx * 12u + 4u);
                    const uint s2 = ld(probes, idx * 12u + 8u);
                    if (sd < 0.0f) break;
                    const Frame f = frame_of(s2);
                    const float wDepth = sat(zm(fabs(sd - depth), invDepth) * -4.0f + 1.0f);
                    const float2 sp = float2(0.5f + float(s0 & 8191u), 0.5f + float((s0 >> 13u) & 8191u));
                    const float gx = zm(sx, fma(sp.x, invSize.x, -uv.x)), gy = zm(sy, fma(sp.y, invSize.y, -uv.y));
                    const float wSpace = zm(wDepth, 1.0f / fma(gx, gx, fma(gy, gy, 1.0f)));
                    if (ownRad && l == 0u && ((s0 >> 26u) & 1u) == 1u) {
                        const uint r = fbits(_TEX(_Tbfr, SLOT_B(160u)).read(idx).x);
                        const float e = rgb9e5_scale(r);
                        const float3 c = float3(zm(zm(float(r & 511u), e), preExp), zm(preExp, zm(float((r >> 9u) & 511u), e)),
                                                zm(preExp, zm(float((r >> 18u) & 511u), e)));
                        const float nd = sat(fma(N.z, f.n.z, fma(f.n.x, N.x, f.n.y * N.y)));
                        const float tone = 1.0f / fma(luma(c), expK, 1.0f);
                        const float w = zm(wSpace, nd);
                        const float3 t = float3(zm(c.x, tone), zm(c.y, tone), zm(c.z, tone));
                        prbW = fma(wSpace, nd, prbW);
                        prbSum = fma(float3(w), t, prbSum);
                        prbSq = fma(float3(w), t * t, prbSq);
                    }
                    if (idx != probe) {
                        const float3 loc = to_local(f, D);
                        const float2 o = oct_of(loc);
                        const float fu = fma(o.y + o.x, 4.0f, 4.0f), fv = fma(o.x - o.y, 4.0f, 4.0f);
                        const uint ax0 = (idx << 3u) & 2040u, ay0 = (idx >> 5u) & 134217720u;
                        const float2 suv = float2(zm(invAtlas.x, fmin(fmax(fu, 0.5f), 7.5f) + float(ax0)),
                                                  zm(invAtlas.y, fmin(fmax(fv, 0.5f), 7.5f) + float(ay0)));
                        const float3 s = zm(preExp, texNow.sample(smp, suv, level(0.0f)).xyz);
                        const float sdist = texDist.read(uint2(ax0 + uint(fmin(7.0f, fu)), ay0 + uint(fmin(7.0f, fv))), 0u).x;
                        const float dmin = cmin(dist0, sdist);
                        const float2 sndc = float2(fma(zm(invSize.x, sp.x), 2.0f, -1.0f), fma(zm(invSize.y, sp.y), -2.0f, 1.0f));
                        const float hy = fma(dmin, D.y, zm(sd, fma(vy.x, sndc.x, fma(vy.y, sndc.y, vy.z))) - P.y);
                        const float hx = fma(dmin, D.x, zm(sd, fma(vx.x, sndc.x, fma(vx.y, sndc.y, vx.z))) - P.x);
                        const float hz = fma(dmin, D.z, zm(sd, fma(vz.x, sndc.x, fma(vz.y, sndc.y, vz.z))) - P.z);
                        const float hr = rsqrt(fma(hz, hz, fma(hx, hx, hy * hy)));
                        const float front = (0.0f < loc.z) ? 1.0f : 0.0f;
                        const float align = fma(zm(hz, hr), D.z, fma(zm(hx, hr), D.x, zm(zm(hy, hr), D.y)));
                        const float tone = 1.0f / fma(luma(s), expK, 1.0f);
                        const float wl = zm(zm(wSpace, sat(zm(19.999996f, -0.95f + align))), front);
                        const float wt = zm(wl, tone);
                        const float wf = zm(wDepth, front);
                        boxN = fma(wDepth, front, boxN);
                        filtW = fma(wl, tone, filtW);
                        filtSum = fma(float3(wt), s, filtSum);
                        boxSum = fma(float3(wf), s, boxSum);
                        boxSq = fma(s * s, float3(wf), boxSq);
                    }
                    if (single) break;
                    ++l;
                    if (l >= layers || l >= 4096u) break;
                }
            }
        }
    }

    const bool hasPrb = 0.0f < prbW, hasFilt = 0.0f < filtW;
    const float3 prbMean = hasPrb ? float3(zm(prbSum.x, 1.0f / prbW), zm(prbSum.y, 1.0f / prbW), zm(prbSum.z, 1.0f / prbW)) : prbSum;
    const float3 filt = hasFilt ? float3(zm(filtSum.x, 1.0f / filtW), zm(filtSum.y, 1.0f / filtW), zm(filtSum.z, 1.0f / filtW)) : filtSum;

    const bool lane0 = (_lid.y | _lid.x) == 0u;
    if (lane0) {
        atomic_store_explicit(&tally[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tally[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // ---- the texel's 3x3 neighbourhood in its own probe (texel (0,0) is never taken)
    for (int ddx = -1; ddx <= 1; ++ddx) {
        const int x = int(tx) + ddx;
        for (int ddy = -1; ddy <= 1; ++ddy) {
            const int y = int(ty) + ddy;
            if (x < 0 || x > 7 || y < 0 || y > 7 || (x | y) == 0) continue;
            const float3 t = texNow.read(uint2(atlasX0 + uint(x), atlasY0 + uint(y)), 0u).xyz;
            const float3 p = zm(preExp, t);
            boxN = 1.0f + boxN;
            boxSum = fma(float3(preExp), t, boxSum);
            boxSq = fma(p, p, boxSq);
        }
    }

    // ---- blend with history
    const uint4 mode = uint4(ld(cbPass, 32u), ld(cbPass, 36u), ld(cbPass, 40u), ld(cbPass, 44u));
    uint ageCap = 1u;
    float alpha = 0.0f, changed = 0.0f;
    float3 outc = filt;
    if (mode.x != 0u) {
        const uint n1 = histAge + 1u, cap = ld(cbPass, 28u * 16u + 8u);
        ageCap = (cap < n1) ? cap : n1;
        alpha = cmin(ldf(cbPass, 3u * 16u + 8u), 1.0f - (1.0f / float(int(ageCap))));
        if (hasHist) {
            const float inv = 1.0f / boxN;
            const float3 mean = float3(zm(boxSum.x, inv), zm(boxSum.y, inv), zm(boxSum.z, inv));
            const float3 dev = sqrt(fabs(float3(fma(-mean.x, mean.x, zm(boxSq.x, inv)), fma(-mean.y, mean.y, zm(boxSq.y, inv)),
                                                fma(-mean.z, mean.z, zm(boxSq.z, inv)))));
            const float3 lo = fma(boxSum, float3(inv), -dev), hi = fma(boxSum, float3(inv), dev);
            const float4 r33 = row(cbPass, 33u);
            const float g = fma(r33.x, exposure, r33.y);
            const float lumH = luma(zm(g, hist)), lumD = fmax(0.01f, luma(zm(g, dev))), lumM = luma(zm(g, mean));
            const float3 cl = float3(clamp3(hist.x, lo.x, hi.x), clamp3(hist.y, lo.y, hi.y), clamp3(hist.z, lo.z, hi.z));
            // 1 where history's brightness is further from the mean than the allowed deviation
            changed = sat(zm(as_type<float>(0x7f800000u), fma(-r33.z, root_above_one(lumD), fabs(root_above_one(lumH) - root_above_one(lumM)))));
            const float3 h2 = fma(float3(changed), cl - hist, hist);
            const float3 a = float3(root_above_one(filt.x), root_above_one(filt.y), root_above_one(filt.z));
            const float3 b = float3(root_above_one(h2.x), root_above_one(h2.y), root_above_one(h2.z));
            const float3 m = fma(b - a, float3(alpha), a);
            outc = select(m, m * m, float3(1.0f) < m);
        }
    }

    if (0.0f < changed) atomic_fetch_add_explicit(&tally[1], uint(zm(2047.0f, changed)), memory_order_relaxed);
    atomic_fetch_add_explicit(&tally[0], 2047u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float3 o = zm(postExp, outc);
    if (mode.w == 0u) _TEX(_T2fw, SLOT_B(416u)).write(float4(o, 0.0f), atlas);
    else              _TEX(_T2fw, SLOT_B(448u)).write(bits4(pack_rgb9e5(o)), atlas);
    if (!lane0) return;

    // ---- once a probe (thread 0): the probe's own radiance, its change measure, its age
    const uint nChanged = atomic_load_explicit(&tally[1], memory_order_relaxed);
    float change = 0.0f;
    if (nChanged != 0u) {
        const uint nAll = atomic_load_explicit(&tally[0], memory_order_relaxed);
        const float part = sat(zm(ldf(cbPass, 29u * 16u + 4u), zm(zm(0.0004885198f, float(nChanged)), 1.0f / zm(0.0004885198f, float(nAll)))));
        change = exp2(zm(0.15f, log2(sat(zm(1.1111112f, -0.1f + part)))));
    }
    _Tbfw metaBuf = _TEX(_Tbfw, SLOT_B(320u));
    const uint kind = w2 >> 24u;
    float metaDiff = 0.0f;
    if (hasDepth && (kind & 3u) != 1u && (kind & 7u) != 2u) {
        metaBuf.fence();
        const float m = float(fbits(metaBuf.read(probe).x));
        metaDiff = sat(zm(ldf(cbPass, 30u * 16u + 4u), zm(0.003921569f, fabs(m - metaAvg))));
    }
    const float worst = cmax(change, metaDiff);

    float3 q = prbMean;
    if (!(0.0f >= prevOn)) {
        const float iw = 1.0f / prbW, in = 1.0f / boxN;
        const float3 mean = float3(zm(prbSum.x, in), zm(prbSum.y, in), zm(prbSum.z, in));
        const float tone = 1.0f / fma(luma(prevRad), expK, 1.0f);
        const float3 dev = sqrt(fabs(float3(fma(-mean.x, mean.x, zm(prbSq.x, iw)), fma(-mean.y, mean.y, zm(prbSq.y, iw)),
                                            fma(-mean.z, mean.z, zm(prbSq.z, iw)))));
        const float3 p = float3(zm(tone, prevRad.x), zm(tone, prevRad.y), zm(tone, prevRad.z));
        const float3 hi = fma(prbSum, float3(in), dev), lo = fma(prbSum, float3(in), -dev);
        const float3 cl = float3(clamp3(p.x, lo.x, hi.x), clamp3(p.y, lo.y, hi.y), clamp3(p.z, lo.z, hi.z));
        const float k = zm(exp2(zm(ldf(cbPass, 8u * 16u), log2(1.0f - change))), alpha);
        const float3 b = fma(float3(k), cl - prbMean, prbMean);
        const float it = 1.0f / fma(-luma(b), expK, 1.0f);
        q = float3(zm(b.x, it), zm(b.y, it), zm(b.z, it));
    }
    const float3 qo = zm(postExp, q);
    metaBuf.fence();
    const float4 m2 = metaBuf.read(probe);
    const uint code = (uint(zm(15.0f, metaDiff)) << 4u) | uint(zm(15.0f, change));
    const uint age = uint(int(zm(1.0f - worst, float(int(ageCap)))));
    const uint ageOut = (int(age) > 1) ? age : 1u;
    metaBuf.write(float4(m2.x, as_type<float>(code), m2.z, m2.w), probe);
    _TEX(_Tbfw, SLOT_B(352u)).write(float4(as_type<float>(pack_rgb9e5(qo)), 0.0f, 0.0f, 0.0f), probe);
    _TEX(_Tbfw, SLOT_B(384u)).write(bits4(ageOut), probe);
}
