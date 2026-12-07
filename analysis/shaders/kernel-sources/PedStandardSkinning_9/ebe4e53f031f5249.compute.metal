// PedStandardSkinning_9 (ebe4e53f031f5249), written by hand from the translator's output.
// One thread a vtx: decode position / normal / tangent, blend eight bone matrices (this frame and
// the last) with per-bone tangent-frame corrections, optional hidden-region cull, optional wind sway
// from the flow fields, then write position, last position and the packed normal+tangent word.
// See PedStandardSkinning_9.md for the layout and every deliberate choice.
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
typedef texture3d<float, access::sample> _T3fs;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

// ---- checked buffer access (as the game's build: _ldc / _stc) ----
struct View { device uint *p; uint n; };
static inline View viewOf(constant uchar *_rh, uint handle)
{
    constant _Buf *b = _BUF(handle);
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u};
}
static inline uint ld(View v, uint o)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline void st(View v, uint o, uint x)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(1024ul);
    *q = x;
}
static inline float ldf(View v, uint o) { return as_type<float>(ld(v, o)); }
static inline uint2 ld2(View v, uint o) { return uint2(ld(v, o), ld(v, o + 4u)); }
static inline float3 ld3f(View v, uint o) { return as_type<float3>(uint3(ld(v, o), ld(v, o + 4u), ld(v, o + 8u))); }
static inline uint4 ld4(View v, uint o) { return uint4(ld(v, o), ld(v, o + 4u), ld(v, o + 8u), ld(v, o + 12u)); }
static inline float4 ld4f(View v, uint o) { return as_type<float4>(ld4(v, o)); }

// ---- arithmetic helpers ----
// The console's multiply: a zero operand wins over an infinity or NaN in the other (and gives +0).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
static inline float4 zmul(float4 a, float b) { return select(a * b, float4(0.0f), (a == 0.0f) | bool4(b == 0.0f)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline bool nonzero(float x) { return (0.0f < x) || (0.0f > x); }   // false for NaN
// The console's max: two zeros give the AND of their bits.
static inline float zmax(float a, float b)
{
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float len2(float3 v) { return fma(v.z, v.z, fma(v.x, v.x, v.y * v.y)); }
static inline float dotz(float3 a, float3 b) { return fma(a.z, b.z, fma(a.y, b.y, zmul(a.x, b.x))); }
// clamp to [0, hi], NaN to 0
static inline float clampn(float x, float hi)
{
    float lo = fmin(x, 0.0f);
    return isnan(x) ? fmin(lo, hi) : fmax(lo, fmin(fmax(x, 0.0f), hi));
}
// A byte as a correctly rounded n / 255 (the console's unorm conversion).
static inline float unorm8(uint b)
{
    uint m = b * 16843009u;
    uint e = (m < 16777216u) ? 0u : ((as_type<uint>(float(m >> 8u)) >> 23u) - 142u);
    float v = float((m >> e) + (((m << 1u) >> e) & 1u)) * as_type<float>((e + 95u) << 23u);
    return b == 255u ? 1.0f : v;
}
static inline uint4 bytes(uint w) { return uint4(w, w >> 8u, w >> 16u, w >> 24u) & 255u; }

// A 3x4 bone matrix: three rows of four.
struct Mat34 { float4 r0, r1, r2; };
static inline float3 rotate(Mat34 m, float3 v)
{
    float3 cx = float3(m.r0.x, m.r1.x, m.r2.x), cy = float3(m.r0.y, m.r1.y, m.r2.y), cz = float3(m.r0.z, m.r1.z, m.r2.z);
    return fma(cz, float3(v.z), fma(cy, float3(v.y), zmul(cx, v.x)));
}
static inline float3 trans(Mat34 m) { return float3(m.r0.w, m.r1.w, m.r2.w); }
static inline Mat34 ld_bone(View v, uint o)
{
    uint i = o >> 2u;
    if (i + 12u <= v.n && i < 0x40000000u) {
        device packed_float4 *q = reinterpret_cast<device packed_float4 *>(v.p + i);
        return Mat34{float4(q[0]), float4(q[1]), float4(q[2])};
    }
    return Mat34{ld4f(v, o), ld4f(v, o + 16u), ld4f(v, o + 32u)};
}

// Octahedral unit vector from two [-1, 1] coordinates; r and oz kept for the tangent basis.
struct Oct { float3 n; float r, oz; };
static inline Oct oct_decode(float ox, float oy)
{
    float oz = (1.0f - fabs(ox)) - fabs(oy);
    float t = sat(-oz);
    float x = ((0.0f <= ox) ? -t : t) + ox;
    float y = ((0.0f <= oy) ? -t : t) + oy;
    float r = rsqrt(fma(oz, oz, fma(x, x, y * y)));
    return Oct{float3(zmul(x, r), zmul(y, r), zmul(r, oz)), r, oz};
}
// The tangent at a 10-bit angle about an octahedral normal (branchless orthonormal basis).
static inline float3 tangent_at(Oct o, uint angleBits)
{
    float angle = fma(float(angleBits), 0.0061419215f, -3.1415927f);
    float turns = fma(angle, 0.15915494f, -trunc(0.15915494f * angle));
    float f = (turns == 0.0f) ? turns : (turns - rint(turns));
    float s = (fabs(f) == 0.5f) ? 0.0f : sin(f * 6.2831855f);
    float c = (fabs(f) == 0.25f) ? 0.0f : cos(f * 6.2831855f);
    float3 n = o.n;
    float sgn = (0.0f <= n.z) ? 1.0f : -1.0f;
    float sx = zmul(sgn, n.x);
    float inv = 1.0f / fma(o.r, o.oz, sgn);
    float yi = zmul(n.y, inv);
    float xy = zmul(yi, n.x);
    return float3(fma(fma(zmul(inv, n.x), sx, -1.0f), c, -zmul(xy, s)),
                  fma(zmul(sgn, xy), c, -zmul(fma(yi, n.y, -sgn), s)),
                  fma(sx, c, -zmul(n.y, s)));
}

// One more bone of this frame's blend: rotation, position, and the two correction vectors.
static inline void add_bone(View bones, uint slot, float w, float cA, float cB, float3 p, float3 p0,
                            thread float3 &R0, thread float3 &R1, thread float3 &R2,
                            thread float3 &pos, thread float3 &dA, thread float3 &dB)
{
    Mat34 m = ld_bone(bones, slot * 48u);
    float3 wv = float3(w);
    R0 = fma(m.r0.xyz, wv, R0);
    R1 = fma(m.r1.xyz, wv, R1);
    R2 = fma(m.r2.xyz, wv, R2);
    float3 d = (trans(m) - p0) + rotate(m, p);
    pos = fma(d, wv, pos);
    dA = fma(float3(cA), d, dA);
    dB = fma(float3(cB), d, dB);
}
static inline void add_last(View bones, uint slot, float w, thread Mat34 &a)
{
    Mat34 m = ld_bone(bones, slot * 48u);
    float4 wv = float4(w);
    a = Mat34{fma(m.r0, wv, a.r0), fma(m.r1, wv, a.r1), fma(m.r2, wv, a.r2)};
}

// Position formats: raw floats, 10:10:10 of (v + 3) / 6, or 24:24:16 fixed point.
static inline void store_position(View out, uint o, float3 v, bool raw, bool ten)
{
    if (raw) {
        uint3 b = as_type<uint3>(v);
        st(out, o, b.x); st(out, o + 4u, b.y); st(out, o + 8u, b.z);
        return;
    }
    float3 q = 3.0f + v;
    if (ten) {
        uint w = (uint(fma(1023.0f, sat(0.16666667f * q.y), 0.5f)) << 10u) | uint(fma(1023.0f, sat(0.16666667f * q.x), 0.5f));
        w = (w | (uint(fma(1023.0f, sat(0.16666667f * q.z), 0.5f)) << 20u)) | 0x80000000u;
        st(out, o, w);
    } else {
        uint ua = uint(clampn(2796202.5f * q.y, 16777215.0f));
        uint ub = uint(clampn(2796202.5f * q.x, 16777215.0f));
        uint uc = uint(clampn(10922.5f * q.z, 65535.0f));
        st(out, o, (ua & 255u) | (ub << 8u));
        st(out, o + 4u, ((ua >> 8u) & 65535u) | (uc << 16u));
    }
}

// ---- wind ----
// Inside test of a unit box centred on 0.5 (false for NaN coordinates).
static inline bool inside(float3 c) { return fabs(c.x) <= 0.5f && fabs(c.y) <= 0.5f && fabs(c.z) <= 0.5f; }
static inline float edge(float3 c) { return zmax(zmax(fabs(c.x), fabs(c.y)), fabs(c.z)); }

// The flow velocity at a camera-relative world position: two 3D fields (or the alternative one),
// directional sources, and the water surface with its current maps.
struct Samplers { sampler s0, s1, s2, s3; };
static float3 flow(constant uchar *_rh, Samplers ss, uint tabA, float3 W, bool alt, bool off)
{
    View E = viewOf(_rh, (tabA + 96u) >> 5u);
    float3 F = float3(0.0f);
    float alpha = 0.0f;
    if (!off) {
        if (!alt) {
            float3 org = ld3f(E, 296u), isz = ld3f(E, 332u);
            float k = ldf(E, 348u);
            float3 u = float3(zmul(isz.x, W.x - org.x), zmul(isz.y, W.y - org.y), zmul(isz.z, W.z - org.z));
            float3 c = fma(u, float3(k), float3(-0.5f));
            if (inside(c)) {
                alpha = sat(zmul(-5.0f, -0.5f + edge(c)));
                F = _TEX(_T3fs, (tabA + 384u) >> 5u).sample(ss.s0, zmul(u, k), level(0.0f)).xyz;
            }
        } else {
            float3 org = ld3f(E, 584u), isz = ld3f(E, 620u);
            float k = ldf(E, 636u), gain = ldf(E, 292u);
            float3 t = float3(zmul(k, zmul(isz.x, W.x - org.x)), zmul(k, zmul(isz.y, W.y - org.y)), zmul(k, zmul(isz.z, W.z - org.z)));
            float4 s = _TEX(_T3fs, (tabA + 608u) >> 5u).sample(ss.s0, t, level(0.0f));
            F = float3(zmul(gain, s.x), zmul(gain, s.y), zmul(gain, s.z));
            alpha = 1.0f;
        }
        if (!alt && (1.0f > alpha)) {
            float3 org = ld3f(E, 392u), k3 = ld3f(E, 428u);
            float k = ldf(E, 444u);
            float3 u = float3(zmul(k, W.x - org.x), zmul(k, W.y - org.y), zmul(k, W.z - org.z));
            float3 c = fma(u, k3, float3(-0.5f));
            if (inside(c)) {
                float3 t = float3(zmul(k3.x, u.x), zmul(k3.y, u.y), zmul(k3.z, u.z));
                float4 s = _TEX(_T3fs, (tabA + 544u) >> 5u).sample(ss.s0, t, level(0.0f));
                float3 base = ld3f(E, 160u);
                float hs = ldf(E, 172u), g0 = ldf(E, 176u), g1 = ldf(E, 180u), mix1 = ldf(E, 288u);
                float g = fma(g1 - g0, sat(zmul(hs, W.z)), g0);
                float ng = -g;
                float3 d = fma(float3(ng), base, s.xyz);
                float3 bg = float3(zmul(base.x, g), zmul(base.y, g), zmul(base.z, g));
                F = fma(fma(-d, float3(mix1), fma(float3(ng), base, F)), float3(alpha), fma(float3(mix1), d, bg));
                alpha = sat(zmul(-10.0f, -0.5f + edge(c)));
            }
        }
    }
    float3 result = F;
    if (!alt) {

        // directional sources
        uint count = ld(E, 284u);
        float3 dir = float3(0.0f);
        float m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        if (count != 0u) {
            float2 o1 = as_type<float2>(ld2(E, 184u));
            float k1 = ldf(E, 192u), wob = ldf(E, 196u);
            float2 o2 = as_type<float2>(ld2(E, 200u));
            float k2 = ldf(E, 208u);
            float3 gain = ld3f(E, 212u);
            float4 s1 = _TEX(_T2fs, (tabA + 512u) >> 5u).sample(ss.s1, float2(zmul(k1, W.x - o1.x), zmul(k1, W.y - o1.y)), level(0.0f));
            float4 s2 = _TEX(_T2fs, (tabA + 704u) >> 5u).sample(ss.s1, float2(zmul(k2, W.x - o2.x), zmul(k2, W.y - o2.y)), level(0.0f));
            float l = len2(s1.xyz);
            float3 g = float3(zmul(gain.x, s2.x), zmul(gain.y, s2.y), zmul(gain.z, s2.z));
            float wy = zmul(wob, fma(s1.y, 2.0f, -1.0f)), wx = zmul(wob, fma(s1.x, 2.0f, -1.0f));
            bool has = 0.001f < l;
            float rn = has ? rsqrt(l) : 0.0f;
            float3 nd = has ? float3(zmul(rn, s1.x), zmul(rn, s1.y), zmul(rn, s1.z)) : float3(0.0f);
            View J = viewOf(_rh, (tabA + 128u) >> 5u);
            _T2fs shape = _TEX(_T2fs, (tabA + 672u) >> 5u);
            uint n = min(count, 4096u);
            for (uint j = 0u; j < n; j++) {
                uint b = j * 60u;
                float3 org = ld3f(J, b), ax = ld3f(J, b + 12u), d3 = ld3f(J, b + 24u), ay = ld3f(J, b + 36u);
                float sc = ldf(J, b + 52u), str = ldf(J, b + 56u);
                float dz = W.z - org.z, dy = (W.y - org.y) + wy, dx = (W.x - org.x) + wx;
                float u = zmul(sc, fma(ay.z, dz, fma(ay.x, dx, zmul(ay.y, dy))));
                float v = zmul(sc, fma(-ax.z, dz, -fma(ax.x, dx, zmul(ax.y, dy))));
                float4 s = shape.sample(ss.s1, float2(u, v), level(0.0f));
                dir.x = (fabs(d3.x) > fabs(dir.x)) ? d3.x : dir.x;
                dir.y = (fabs(d3.y) > fabs(dir.y)) ? d3.y : dir.y;
                dir.z = (fabs(d3.z) > fabs(dir.z)) ? d3.z : dir.z;
                m1 = zmax(m1, zmul(zmul(zmul(str, g.x), s.x), nd.x));
                m2 = zmax(m2, zmul(zmul(zmul(str, g.y), s.y), nd.y));
                m3 = zmax(m3, zmul(zmul(zmul(str, g.z), s.z), nd.z));
            }
        }
        float sum = (m2 + m1) + m3;
        float3 G = fma(float3(sum), dir, F);
        result = G;
        if (1.0f > alpha) {

            // water surface
            uint hmap = (tabA + 480u) >> 5u;
            _T2fs ht = _TEX(_T2fs, hmap);
            uint tw = 0u, th = 0u;
            if (!is_null_texture(ht)) { tw = ht.get_width(0u); th = ht.get_height(0u); }
            float g0 = ldf(E, 176u), g1 = ldf(E, 180u);
            float3 o = ld3f(E, 236u);
            float hk = ldf(E, 256u), ku = ldf(E, 260u), kv = ldf(E, 264u), e268 = ldf(E, 268u), e272 = ldf(E, 272u), e276 = ldf(E, 276u);
            uint currents = ld(E, 0u);
            float3 base = ld3f(E, 160u);
            float hs = ldf(E, 172u);
            float two = e272 + e272;
            float uu = zmul(ku, W.x - o.x);
            float vv = fma(-(W.y - o.y), kv, 1.0f);
            float nzc = zmul(two, e268 + e268);
            float4 g4 = ht.gather(ss.s2, float2(uu, vv), int2(0), component::x);
            float fx = fract(fma(float(int(((tw - 1u) & 65535u) + 1u)), uu, -0.5f));
            fx = (fx >= 1.0f) ? 0.99999994f : fx;
            float fy = fract(fma(float(int(((th - 1u) & 65535u) + 1u)), vv, -0.5f));
            fy = (fy >= 1.0f) ? 0.99999994f : fy;
            float g = fma(g1 - g0, sat(zmul(hs, W.z)), g0);
            float dxw = g4.x - g4.w, dzw = g4.z - g4.w;
            float bot = fma(dzw, fx, g4.w);
            float sy = zmul(zmul(e268, -2.0f), fma(zmul(e276, (g4.y - g4.z) - dxw), fx, zmul(e276, dxw)));
            float sx = zmul(two, fma(fma(e276, g4.y, fma(-e276, dzw, -zmul(e276, g4.x))), fy, zmul(e276, dzw)));
            float3 bg = float3(zmul(base.x, g), zmul(base.y, g), zmul(base.z, g));
            float height = fma(hk, fma(fma(g4.y - g4.x, fx, g4.x) - bot, fy, bot), o.z);
            float rn = rsqrt(fma(nzc, nzc, fma(sx, sx, sy * sy)));
            float3 nrm = float3(zmul(sx, rn), zmul(sy, rn), zmul(rn, -nzc));
            float3 acc = float3(0.0f);
            if (currents != 0u) {
                float above = W.z - height, below = height - W.z;
                View C = viewOf(_rh, (tabA + 256u) >> 5u);
                uint k = 0u, it = 0u;
                while (true) {
                    uint b = k * 144u;
                    float gainC = ldf(C, b + 128u), lodk = ldf(C, b + 132u);
                    uint mode = ld(C, b + 136u), tex = ld(C, b + 140u);
                    float3 org = ld3f(C, b);
                    float cu = ldf(C, b + 24u), cv = ldf(C, b + 28u);
                    float4 s = _TEX(_T2fs, tex & 0x07ffffffu).sample(ss.s0, float2(zmul(cu, W.x - org.x), fma(-(W.y - org.y), cv, 1.0f)), level(zmul(lodk, W.z - org.z)));
                    float3 lo = ld3f(C, b + 64u), sc = ld3f(C, b + 80u), add = ld3f(C, b + 96u), mul = ld3f(C, b + 112u);
                    float4 q = ld4f(C, b + 36u);
                    float3 f = ld3f(C, b + 52u);
                    float3 c = float3(fma(sat(zmul(s.x - lo.x, sc.x)), mul.x, add.x), fma(sat(zmul(s.y - lo.y, sc.y)), mul.y, add.y), fma(sat(zmul(s.z - lo.z, sc.z)), mul.z, add.z));
                    float3 d = c;
                    if (mode == 1u) {
                        float l = fma(c.x, c.x, c.y * c.y);
                        float r = (0.0001f < l) ? rsqrt(l) : 0.0f;
                        d = float3(zmul(r, c.x), zmul(r, c.y), c.z);
                    } else if (mode == 2u) {
                        float l = len2(c);
                        float r = (0.0001f < l) ? rsqrt(l) : 0.0f;
                        d = float3(zmul(r, c.x), zmul(r, c.y), zmul(r, c.z));
                    }
                    float a = sat(zmul(above - f.y, f.z));
                    float bb = sat(zmul(q.w + below, f.x));
                    float open = (1.0f > a) ? 1.0f : 0.0f;
                    float side = (0.0f < a) ? zmul(q.y, a) : zmul(q.x, bb);
                    float gw = zmul(gainC, open);
                    acc.z = fma(zmul(zmul(q.z, d.z), 1.0f - zmax(a, bb)), gw, acc.z);
                    acc.x = fma(zmul(side, d.x), gw, acc.x);
                    acc.y = fma(zmul(side, d.y), gw, acc.y);
                    k++; it++;
                    if (k == currents || it >= 4096u) break;
                }
            }
            float3 X = acc + bg;
            float dn = -fma(nrm.z, X.z, fma(nrm.x, X.x, zmul(nrm.y, X.y)));
            float3 pr = fma(nrm, float3(dn), X);
            float l = len2(pr);
            float3 along = float3(0.0f);
            if (0.001f < l) {
                float r = rsqrt(l);
                float len = sqrt(fma(X.z, X.z, fma(X.y, X.y, X.x * X.x)));
                along = float3(zmul(zmul(r, pr.x), len), zmul(zmul(r, pr.y), len), zmul(zmul(r, pr.z), len));
            }
            float3 e224 = ld3f(E, 224u);
            float t = zmul(e224.z, sat(zmul(e224.x + (height - W.z), e224.y)));
            float3 Y = fma(float3(t), along - X, X);
            result = fma(G - Y, float3(alpha), Y);
        }
    }
    return result;
}

// The sway offset (world axes) of a point from the flow velocity there.
struct Sway { float3 vel0; float speedGain, phaseA, phaseScale, lean, falloff, strength, gain, damp; };
static float3 sway(_T2afs wave, Samplers ss, Sway k, float phaseB, float3 V, float3 N, float3 P)
{
    float3 rel = fma(float3(k.speedGain), V, -k.vel0);
    float l2 = len2(rel);
    float speed = sqrt(l2), rr = rsqrt(l2);
    float3 d = (0.0f < speed) ? float3(zmul(rel.x, rr), zmul(rel.y, rr), zmul(rel.z, rr)) : float3(0.0f);
    float cr1 = fma(d.x, N.z, -zmul(d.z, N.x));
    float cr2 = fma(d.z, N.y, -zmul(d.y, N.z));
    float cr3 = fma(d.y, N.x, -zmul(d.x, N.y));
    float face = zmax(fma(N.z, d.z, fma(N.x, d.x, zmul(N.y, d.y))), k.lean);
    float phase = fma(k.phaseA, phaseB, zmul(k.phaseScale, fma(P.z, cr3, fma(P.x, cr2, zmul(P.y, cr1)))));
    float q = zmul(0.31830987f, phase);
    float4 smp = wave.sample(ss.s3, float2(zmul(0.004973592f, 1.5707964f + phase), 0.0f), uint(rint(0.0f)), level(0.0f));
    float turns = fma(phase, 0.15915494f, -trunc(zmul(0.15915494f, phase)));
    float fr = fract(fabs(q));
    fr = (fr >= 1.0f) ? 0.99999994f : fr;
    float f = (turns == 0.0f) ? turns : (turns - rint(turns));
    float a = fma(cr3, N.x, -zmul(cr2, N.z));
    float b = fma(cr1, N.z, -zmul(cr3, N.y));
    float pw = (1.5707964f > zmul(3.1415927f, (q >= -q) ? fr : -fr)) ? 10.0f : 2.0f;
    float c = fma(cr2, N.y, -zmul(cr1, N.x));
    float along = fma(c, d.z, fma(b, d.x, zmul(a, d.y)));
    float amp = zmul(zmul(k.strength, zmul(k.gain, 1.0f - exp2(zmul(k.falloff, speed)))), fma(k.damp, smp.x, 1.0f));
    amp = zmul(amp, exp2(zmul(pw, log2(fabs((fabs(f) == 0.25f) ? 0.0f : cos(f * 6.2831855f))))));
    return float3(zmul(amp, fma(face, N.x, zmul(along, b))),
                  zmul(amp, fma(face, N.y, zmul(along, a))),
                  zmul(amp, fma(face, N.z, zmul(along, c))));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint tabA = _ab.ud[4], tabB = _ab.ud[5];
    const uint vtx = (_gid.x << 5u) + _lid.x;
    View K = viewOf(_rh, (tabB + 256u) >> 5u);          // the call's constants, 16-byte rows
    const uint4 c3 = ld4(K, 48u);                       // bone map base, flags, vtx count, instance
    const uint flags = c3.y, count = c3.z;

    // ---- output layout from the flags ----
    const bool rawPos = ((flags >> 29u) & 1u) == 1u, tenPos = ((flags >> 28u) & 1u) == 1u;
    const bool lastOn = (flags & 0x40000000u) != 0u;
    uint posStride, lastStride;
    if (rawPos) { posStride = 12u; lastStride = lastOn ? 16u : 0u; }
    else if (tenPos) { posStride = 4u; lastStride = lastOn ? 8u : 0u; }
    else { posStride = 8u; lastStride = lastOn ? 12u : 0u; }
    const uint outBase = (flags << 4u) & 0x0ffffff0u;
    View out = viewOf(_rh, (tabA + ((((flags >> 24u) & 3u) != 0u) ? 800u : 768u)) >> 5u);
    const uint lastBase = posStride * count + 32u;

    if (vtx == 0u) {
        st(out, outBase, count);
        st(out, outBase + 4u, 3735928559u);
        st(out, outBase + 8u, 0u);
        st(out, outBase + 12u, 0u);
        st(out, outBase + 16u, 0u);
        st(out, outBase + 20u, 0u);
        st(out, outBase + 24u, 0u);
        st(out, outBase + 28u, 0u);
    }
    if (!(count > vtx)) return;

    const uint4 c0 = ld4(K, 0u);                        // streams: position, normal, region, bone indices
    const uint4 c1 = ld4(K, 16u);                       // streams: weights, bone indices 2, weights 2, corrections
    const uint4 c2 = ld4(K, 32u);                       // region slots (x, y), palette base now (z) and last (w)
    const uint4 c4 = ld4(K, 64u);                       // vtx buffer, bone map texture
    View vb = viewOf(_rh, c4.x & 0x07ffffffu);
    View recs = viewOf(_rh, tabA >> 5u);
    const uint rec = (ld(viewOf(_rh, (tabA + 288u) >> 5u), c3.w * 48u + 28u) >> 16u) * 416u;
    const uint posOff = (posStride * vtx + outBase) + 32u;

    // ---- hidden regions: a vtx whose region bit is set is written as all ones and skipped ----
    const uint owner = ld(recs, rec + 160u);
    if (!(int(owner) < 0) && c0.z != 0u && (c2.x & c2.y) != 0xffffffffu) {
        View masks = viewOf(_rh, (tabA + 192u) >> 5u);
        uint cw = ld(vb, (c0.z >> 8u) + ((c0.z & 255u) * vtx));
        uint idB = uint(1.0000077f * float((cw >> 8u) & 255u)) - 1u;
        uint idA = uint(1.0000077f * float(cw & 255u)) - 1u;
        uint rowA = uint(int(idA) >> 7u), rowB = uint(int(idB) >> 7u);
        uint4 mA = uint4(0u), mB = uint4(0u);
        if (c2.x < 20u && 2u > rowA) mA = ld4(masks, (owner * 1280u) + ((rowA << 4u) + (c2.x << 5u)));
        if (c2.y < 20u && 2u > rowB) mB = ld4(masks, (owner * 1280u) + (640u + ((c2.y << 5u) + (rowB << 4u))));
        bool hidden = false;
        if (256u > idA) hidden = (mA[(idA >> 5u) & 3u] & (1u << (idA & 31u))) != 0u;
        if (!hidden && 256u > idB) hidden = (mB[(idB >> 5u) & 3u] & (1u << (idB & 31u))) != 0u;
        if (hidden) {
            st(out, posOff, 0xffffffffu);
            if (rawPos || !tenPos) st(out, posOff + 4u, 0xffffffffu);
            if (rawPos) st(out, posOff + 8u, 0xffffffffu);
            return;
        }
    }

    // ---- position: 24:24:16 fixed point, scale and bias (and axis order) in the vtx buffer header ----
    float3 p;
    {
        uint4 bias = ld4(vb, 96u);
        float3 scale = ld3f(vb, 112u);
        uint2 w = ld2(vb, (c0.x >> 8u) + ((c0.x & 255u) * vtx));
        float a = fma(scale.x, float(w.x >> 8u), as_type<float>(bias.x));
        float b = fma(scale.y, float((w.x & 255u) | ((w.y & 0xffffu) << 8u)), as_type<float>(bias.y));
        float c = fma(scale.z, float(w.y >> 16u), as_type<float>(bias.z));
        p = bias.w == 0u ? float3(c, b, a) : bias.w == 1u ? float3(b, c, a) : float3(a, b, c);
    }

    // ---- normal, tangent, handedness ----
    const uint nw = ld(vb, (c0.y >> 8u) + ((c0.y & 255u) * vtx));
    float3 n, t;
    if (int(nw) < 0) {
        Oct o = oct_decode(fma(0.0019550342f, float(nw & 1023u), -1.0f), fma(0.0019550342f, float((nw >> 10u) & 1023u), -1.0f));
        n = o.n;
        t = tangent_at(o, (nw >> 20u) & 1023u);
    } else {
        n = oct_decode(fma(0.007843138f, float(nw & 255u), -1.0f), fma(0.007843138f, float((nw >> 8u) & 255u), -1.0f)).n;
        t = oct_decode(fma(0.015748031f, float((nw >> 16u) & 127u), -1.0f), fma(0.015748031f, float((nw >> 23u) & 127u), -1.0f)).n;
    }
    const uint handBit = 0x40000000u & nw;
    const float handed = handBit != 0u ? -1.0f : 1.0f;

    // ---- eight bone indices (through the bone map texture) and weights ----
    const uint idxStride = c0.w & 255u, idxOff = c0.w >> 8u;
    const uint idx2 = (c1.y >> 8u) + ((c1.y & 255u) * vtx);
    uint4 ia, ib;
    if (idxStride != 16u) {
        ia = bytes(ld(vb, idxOff + (idxStride * vtx)));
        ib = bytes(ld(vb, idx2));
    } else {
        ia = ld4(vb, (vtx << 4u) + idxOff);
        ib = ld4(vb, idx2);
    }
    _Tbfr boneMap = _TEX(_Tbfr, c4.y & 0x07ffffffu);
    ia = uint4(as_type<uint>(boneMap.read(uint(c3.x + (4095u & ia.x))).x), as_type<uint>(boneMap.read(uint(c3.x + (4095u & ia.y))).x),
               as_type<uint>(boneMap.read(uint(c3.x + (4095u & ia.z))).x), as_type<uint>(boneMap.read(uint(c3.x + (4095u & ia.w))).x)) & 4095u;
    ib = uint4(as_type<uint>(boneMap.read(uint(c3.x + (4095u & ib.x))).x), as_type<uint>(boneMap.read(uint(c3.x + (4095u & ib.y))).x),
               as_type<uint>(boneMap.read(uint(c3.x + (4095u & ib.z))).x), as_type<uint>(boneMap.read(uint(c3.x + (4095u & ib.w))).x)) & 4095u;
    const float4 ba = float4(bytes(ld(vb, (c1.x >> 8u) + ((c1.x & 255u) * vtx))));
    const float4 bb = float4(bytes(ld(vb, (c1.z >> 8u) + ((c1.z & 255u) * vtx))));
    const float inv = 1.0f / (0.003921569f * (((((((ba.y + ba.x) + ba.z) + ba.w) + bb.x) + bb.y) + bb.z) + bb.w));
    const float4 wa = float4(zmul(0.003921569f * ba.x, inv), zmul(0.003921569f * ba.y, inv), zmul(0.003921569f * ba.z, inv), zmul(0.003921569f * ba.w, inv));
    const float4 wb = float4(zmul(0.003921569f * bb.x, inv), zmul(0.003921569f * bb.y, inv), zmul(0.003921569f * bb.z, inv), zmul(0.003921569f * bb.w, inv));

    // ---- per-bone corrections of the tangent frame: a half scale and fourteen signed bytes ----
    const uint corr = (c1.w >> 8u) + ((c1.w & 255u) * vtx);
    const uint d0 = ld(vb, corr);
    const uint4 q1 = bytes(ld(vb, corr + 4u)), q2 = bytes(ld(vb, corr + 8u)), q3 = bytes(ld(vb, corr + 12u));
    const float hs = float(as_type<half>(ushort(d0 & 65535u)));
    const float cs = ((as_type<uint>(hs) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, hs);
    const float cA0 = zmul(fma(0.003921569f, float((d0 >> 16u) & 255u), -0.5019608f), cs);
    const float cB0 = zmul(fma(0.003921569f, float((d0 >> 24u) & 255u), -0.5019608f), cs);
#define CORR(b) zmul(cs, -0.5019608f + unorm8(b))

    // ---- this frame: blend rotation and position over the eight bones ----
    View bones = viewOf(_rh, (tabA + 32u) >> 5u);
    const Mat34 m0 = ld_bone(bones, (c2.z + ia.x) * 48u);
    const float3 p0 = rotate(m0, p) + trans(m0);
    float3 R0 = zmul(m0.r0.xyz, wa.x), R1 = zmul(m0.r1.xyz, wa.x), R2 = zmul(m0.r2.xyz, wa.x);
    float3 pos = p0, dA = float3(0.0f), dB = float3(0.0f);
    add_bone(bones, c2.z + ia.y, wa.y, cA0, cB0, p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ia.z, wa.z, CORR(q1.x), CORR(q1.y), p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ia.w, wa.w, CORR(q1.z), CORR(q1.w), p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ib.x, wb.x, CORR(q2.x), CORR(q2.y), p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ib.y, wb.y, CORR(q2.z), CORR(q2.w), p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ib.z, wb.z, CORR(q3.x), CORR(q3.y), p, p0, R0, R1, R2, pos, dA, dB);
    add_bone(bones, c2.z + ib.w, wb.w, CORR(q3.z), CORR(q3.w), p, p0, R0, R1, R2, pos, dA, dB);
#undef CORR

    // ---- last frame: the plain weighted sum; the first zero (or NaN) weight ends the list ----
    Mat34 last;
    {
        Mat34 l = ld_bone(bones, (c2.w + ia.x) * 48u);
        last = Mat34{zmul(l.r0, wa.x), zmul(l.r1, wa.x), zmul(l.r2, wa.x)};
    }
    if (nonzero(wa.y)) {
        add_last(bones, c2.w + ia.y, wa.y, last);
        if (nonzero(wa.z)) {
            add_last(bones, c2.w + ia.z, wa.z, last);
            if (nonzero(wa.w)) {
                add_last(bones, c2.w + ia.w, wa.w, last);
                if (nonzero(wb.x)) {
                    add_last(bones, c2.w + ib.x, wb.x, last);
                    if (nonzero(wb.y)) {
                        add_last(bones, c2.w + ib.y, wb.y, last);
                        if (nonzero(wb.z)) {
                            add_last(bones, c2.w + ib.z, wb.z, last);
                            if (nonzero(wb.w)) add_last(bones, c2.w + ib.w, wb.w, last);
                        }
                    }
                }
            }
        }
    }
    float3 before = rotate(last, p) + trans(last);

    // ---- tangent frame: bitangent and tangent through the blend, each bent by its correction ----
    const float3 bt = float3(zmul(fma(n.z, t.y, -zmul(n.y, t.z)), handed),
                             zmul(fma(n.x, t.z, -zmul(n.z, t.x)), handed),
                             zmul(fma(n.y, t.x, -zmul(n.x, t.y)), handed));
    const float sB = fmin(1.0f, 0.9f * rsqrt(len2(dB)));
    const float sA = fmin(1.0f, 0.9f * rsqrt(len2(dA)));
    const float3 Bv = fma(float3(-sB), dB, float3(dotz(R0, bt), dotz(R1, bt), dotz(R2, bt)));
    const float3 Tv = fma(float3(sA), dA, float3(dotz(R0, t), dotz(R1, t), dotz(R2, t)));
    const float rB = rsqrt(len2(Bv)), rT = rsqrt(len2(Tv));
    const float3 B = float3(zmul(rB, Bv.x), zmul(rB, Bv.y), zmul(rB, Bv.z));
    const float3 T = float3(zmul(rT, Tv.x), zmul(rT, Tv.y), zmul(rT, Tv.z));
    const float3 Nv = float3(fma(B.y, T.z, -zmul(B.z, T.y)), fma(B.z, T.x, -zmul(B.x, T.z)), fma(B.x, T.y, -zmul(B.y, T.x)));
    const float rN = zmul(rsqrt(len2(Nv)), handed);
    const float3 N = float3(zmul(rN, Nv.x), zmul(rN, Nv.y), zmul(rN, Nv.z));

    // ---- wind sway (only where the frame is near unit length and the mesh has a sway stream) ----
    const uint4 c5 = ld4(K, 80u);
    const float slack = 1.0f - len2(N);
    if ((0.1f > fabs(slack)) && c5.x != 0u) {
        View H = viewOf(_rh, (tabA + 160u) >> 5u);
        const uint4 sw = bytes(ld(vb, (c5.x >> 8u) + ((c5.x & 255u) * vtx)));
        const float u3 = unorm8(sw.w);
        const bool strong = 0.5f <= u3, plain = (c5.y & 0x01000000u) == 0u;
        if (nonzero(ldf(H, 1308u)) && (strong || plain)) {
            View M = viewOf(_rh, (tabB + 128u) >> 5u);  // object to world, now (0) and last (64): columns
            const float3 a0 = ld3f(M, 0u), b0 = ld3f(M, 64u), a1 = ld3f(M, 16u), b1 = ld3f(M, 80u);
            const float3 a2 = ld3f(M, 32u), b2 = ld3f(M, 96u);
            const float3 nl = float3(dotz(last.r0.xyz, n), dotz(last.r1.xyz, n), dotz(last.r2.xyz, n));
            const float rl = rsqrt(len2(nl));
            const float3 nP = float3(zmul(rl, nl.x), zmul(rl, nl.y), zmul(rl, nl.z));
            const float3 Nw = fma(a2, float3(N.z), fma(a1, float3(N.y), zmul(a0, N.x)));
            const float3 nPw = fma(b2, float3(nP.z), fma(b1, float3(nP.y), zmul(b0, nP.x)));
            float stiff = 0.003921569f * float((c5.y >> 8u) & 255u);
            float freq = 0.003921569f * float((c5.y >> 16u) & 255u);
            if (c5.z != 0u) {
                View G = viewOf(_rh, (tabA + 64u) >> 5u);
                freq = ldf(G, c5.z + 3804u);
                stiff = ldf(G, c5.z + 3788u);
            }
            const float3 a3 = ld3f(M, 48u);
            const float damp = ldf(H, 1828u);
            const uint fields = ld(H, 1832u);
            const float3 cam = ld4f(viewOf(_rh, (tabB + 192u) >> 5u), 192u).xyz;
            const float strength = ldf(recs, rec + 120u), altFlag = ldf(recs, rec + 124u);
            const float3 vel0 = ld3f(recs, rec + 144u);
            const float3 W = float3(((a3.x + (zmul(a1.x, pos.y) + zmul(a0.x, pos.x))) + zmul(a2.x, pos.z)) - cam.x,
                                    ((a3.y + (zmul(a1.y, pos.y) + zmul(a0.y, pos.x))) + zmul(a2.y, pos.z)) - cam.y,
                                    ((a3.z + (zmul(a1.z, pos.y) + zmul(a0.z, pos.x))) + zmul(a2.z, pos.z)) - cam.z);
            const bool alt = nonzero(altFlag), off = fields == 0u;
            View E = viewOf(_rh, (tabA + 96u) >> 5u);
            Sway k;
            k.vel0 = vel0;
            k.falloff = -0.0056576277f * float(c5.y & 255u);
            k.gain = zmul(stiff, unorm8(sw.x));
            k.speedGain = ldf(E, 280u);
            const float3 b3 = ld3f(M, 112u);
            const float2 phases = as_type<float2>(ld2(H, 1544u));
            k.lean = zmul(unorm8(sw.z), -ldf(H, 1816u));
            k.phaseA = ldf(H, 1820u);
            k.phaseScale = 10.0f * freq;
            k.strength = strength;
            k.damp = -damp;
            const Samplers smp = Samplers{_ab.ss[0].s, _ab.ss[1].s, _ab.ss[2].s, _ab.ss[3].s};
            _T2afs wave = _TEX(_T2afs, (tabA + 576u) >> 5u);
            const float3 W2 = float3(((b3.x + (zmul(b1.x, before.y) + zmul(b0.x, before.x))) + zmul(b2.x, before.z)) - cam.x,
                                     ((b3.y + (zmul(b1.y, before.y) + zmul(b0.y, before.x))) + zmul(b2.y, before.z)) - cam.y,
                                     ((b3.z + (zmul(b1.z, before.y) + zmul(b0.z, before.x))) + zmul(b2.z, before.z)) - cam.z);
            // A zero strength or a zero sway weight makes the amplitude +0 whatever the flow is (the
            // console's multiply: zero wins), so the offsets are exactly +0 and the flow is not needed.
            float3 o1 = float3(0.0f), o2 = float3(0.0f);
            if (!(k.strength == 0.0f || k.gain == 0.0f)) {
                o1 = sway(wave, smp, k, phases.x, flow(_rh, smp, tabA, W, alt, off), Nw, pos);
                o2 = sway(wave, smp, k, phases.y, flow(_rh, smp, tabA, W2, alt, off), nPw, before);
            }
            pos = float3(dotz(a0, o1), dotz(a1, o1), dotz(a2, o1)) + pos;
            before = float3(dotz(b0, o2), dotz(b1, o2), dotz(b2, o2)) + before;
        }
    }

    // ---- positions ----
    store_position(out, posOff, pos, rawPos, tenPos);
    const uint lastStep = lastStride * vtx;
    store_position(out, ((outBase + lastBase) + lastStep) + 4u, before, rawPos, tenPos);

    // ---- pack normal and tangent two ways and keep the closer one ----
    // (a) octahedral 10:10 normal + 10-bit tangent angle, (b) octahedral 8:8 normal + 7:7 tangent.
    const float s = 1.0f / ((fabs(N.y) + fabs(N.x)) + fabs(N.z));
    const float fold = sat(zmul(N.z, -s));
    const float ox = fma(N.x, s, (0.0f <= zmul(N.x, s)) ? fold : -fold);
    const float oy = fma(N.y, s, (0.0f <= zmul(N.y, s)) ? fold : -fold);
    const float hx = sat(fma(ox, 0.5f, 0.5f)), hy = sat(fma(oy, 0.5f, 0.5f));
    const uint x10 = uint(fma(1023.0f, hx, 0.5f));
    const uint n10 = (uint(fma(1023.0f, hy, 0.5f)) << 10u) | x10;
    uint packA;
    {
        // the tangent's angle in the basis of the unquantised octahedral normal
        Oct o = oct_decode(ox, oy);
        float sgn = (0.0f <= o.n.z) ? 1.0f : -1.0f;
        float sx = zmul(sgn, o.n.x);
        float iv = 1.0f / fma(o.r, o.oz, sgn);
        float yi = zmul(o.n.y, iv);
        float xy = zmul(yi, o.n.x);
        float cosA = fma(T.z, sx, fma(T.x, fma(zmul(iv, o.n.x), sx, -1.0f), zmul(T.y, zmul(sgn, xy))));
        float lo = fmin(cosA, -1.0f);
        float cl = isnan(cosA) ? fmin(lo, 1.0f) : fmax(lo, fmin(fmax(cosA, -1.0f), 1.0f));
        float a = fabs(cl);
        float root = sqrt(1.0f - a);
        float poly = fma(a, fma(a, fma(a, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        float acosA = !(0.0f <= cl) ? fma(-root, poly, 3.1415927f) : root * poly;
        float side = (0.0f > fma(T.z, o.n.y, fma(T.x, xy, zmul(T.y, fma(yi, o.n.y, -sgn))))) ? 0.15915494f : -0.15915494f;
        packA = (uint(fma(1023.0f, sat(fma(side, acosA, 0.5f)), 0.5f)) << 20u) | n10;
    }
    const float sT = 1.0f / ((fabs(T.y) + fabs(T.x)) + fabs(T.z));
    const float foldT = sat(zmul(T.z, -sT));
    const float tx = fma(T.x, sT, (0.0f <= zmul(T.x, sT)) ? foldT : -foldT);
    const float ty = fma(T.y, sT, (0.0f <= zmul(T.y, sT)) ? foldT : -foldT);
    const uint x8 = uint(fma(255.0f, hx, 0.5f));
    const uint n8 = (uint(fma(255.0f, hy, 0.5f)) << 8u) | x8;
    const uint t7 = (uint(fma(127.0f, sat(fma(tx, 0.5f, 0.5f)), 0.5f)) << 16u) | n8;
    const uint packB = (uint(fma(127.0f, sat(fma(ty, 0.5f, 0.5f)), 0.5f)) << 23u) | t7;

    // both as a reader decodes them
    const Oct qa = oct_decode(fma(0.0019550342f, float(1023u & x10), -1.0f), fma(0.0019550342f, float((n10 >> 10u) & 1023u), -1.0f));
    const float3 ta = tangent_at(qa, (packA >> 20u) & 1023u);
    const uint wordA = handBit | packA, wordB = packB | handBit;
    const float handA = (1u == (1u & (wordA >> 30u))) ? -1.0f : 1.0f;
    const float handB = (1u == (1u & (wordB >> 30u))) ? -1.0f : 1.0f;
    const float3 nb = oct_decode(fma(0.007843138f, float(x8 & 255u), -1.0f), fma(0.007843138f, float((n8 >> 8u) & 255u), -1.0f)).n;
    const float3 tb = oct_decode(fma(0.015748031f, float((t7 >> 16u) & 127u), -1.0f), fma(0.015748031f, float((packB >> 23u) & 127u), -1.0f)).n;
    const float errB = (2.0f - fma(N.z, nb.z, fma(N.x, nb.x, zmul(N.y, nb.y)))) - fma(T.z, tb.z, fma(handed, handB, fma(T.x, tb.x, zmul(T.y, tb.y))));
    const float errA = (2.0f - fma(N.z, qa.n.z, fma(N.x, qa.n.x, zmul(N.y, qa.n.y)))) - fma(T.z, ta.z, fma(handed, handA, fma(T.x, ta.x, zmul(T.y, ta.y))));
    st(out, outBase + (lastBase + lastStep), (errA < errB) ? (0x80000000u | wordA) : wordB);
}
