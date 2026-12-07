// TemporalResolve2_Opaque_FrameStatistics (71883e40620a567a), written by hand from the translator's
// output (kdump/translated.metal). Interface (main0, _rh/_sh/_AB, heap macros, texture typedefs) kept.
// See TemporalResolve2_Opaque_FrameStatistics.md for what it does and where it departs.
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
};

// ---- helpers ---------------------------------------------------------------------------------
// The console's multiply: a zero operand wins over infinity and NaN, and the zero is +0.
static inline float zm(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline bool nan_(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline bool nz(float x) { return (0.0f < x) || (0.0f > x); }            // false for NaN
static inline bool nz3(float3 c) { return nz(c.x) || nz(c.y) || nz(c.z); }
// The console's clamp(x, lo, hi) with its NaN arm.
static inline float clamp3(float x, float lo, float hi) {
    float m = fmin(x, lo);
    return (nan_(x) || nan_(lo) || nan_(hi)) ? fmin(m, hi) : fmax(m, fmin(fmax(x, lo), hi));
}
// Buffer loads. The game builds the translated function with checked loads (_ldc): a load past the
// view's length reads zero. Chk::ld bounds a load the same way, word by word (no branch: past the end it
// reads through the null address, as the translated function does). Raw is the bare load: main0 uses it
// only after it has verified that every view is long enough for every offset the kernel reads (all of
// them constants; see main0).
struct Chk {
    static inline uint ld(constant _Buf *b, uint o) {
        uint i = o >> 2u;
        device uint *q = (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p) + i : reinterpret_cast<device uint *>(0ul);
        return *q;
    }
    static inline float4 row(constant _Buf *b, uint i) { return as_type<float4>(uint4(ld(b, i * 16u), ld(b, i * 16u + 4u), ld(b, i * 16u + 8u), ld(b, i * 16u + 12u))); }
    static inline float3 row3(constant _Buf *b, uint i) { return as_type<float3>(uint3(ld(b, i * 16u), ld(b, i * 16u + 4u), ld(b, i * 16u + 8u))); }
};
struct Raw {
    static inline uint ld(constant _Buf *b, uint o) { return *reinterpret_cast<device uint *>(b->p + (o & ~3u)); }
    static inline float4 row(constant _Buf *b, uint i) { return float4(*reinterpret_cast<device packed_float4 *>(b->p + i * 16u)); }
    static inline float3 row3(constant _Buf *b, uint i) { return float3(*reinterpret_cast<device packed_float3 *>(b->p + i * 16u)); }
};
template <typename L> static inline float ldf(constant _Buf *b, uint o) { return as_type<float>(L::ld(b, o)); }
template <typename L> static inline float4 row(constant _Buf *b, uint i) { return L::row(b, i); }
template <typename L> static inline float3 row3(constant _Buf *b, uint i) { return L::row3(b, i); }

// Normal stored as two 12-bit octahedral coordinates in three 8-bit channels.
// Returns the unnormalised vector (x, y, z); 1/length in `rn`.
static inline float3 oct_decode(float3 enc, thread float &rn) {
    uint lo = (uint(255.0f * enc.y) << 8u) | uint(255.0f * enc.x);
    float o1 = fma(0.0004884005f, float(lo & 4095u), -1.0f);
    float o2 = fma(0.0004884005f, float((((uint(255.0f * enc.z) << 16u) | lo) >> 12u) & 4095u), -1.0f);
    float z = (1.0f - fabs(o1)) - fabs(o2);
    float t = sat(-z);
    float x = ((0.0f <= o1) ? -t : t) + o1;
    float y = ((0.0f <= o2) ? -t : t) + o2;
    rn = rsqrt(fma(z, z, fma(x, x, y * y)));
    return float3(x, y, z);
}

static inline bool in_frame(uint2 p, float4 size) {
    return (int(p.x | p.y) > -1) && (size.x > float(int(p.x))) && (size.y > float(int(p.y)));
}

// Previous-frame clip transform (rows 26..29 of the camera block) of a point, to a history pixel.
struct Proj { float4 r0, r1, r2, r3; };
static inline uint2 project(float3 p, Proj m, float4 size) {
    float cw = m.r3.w + fma(m.r2.w, p.z, fma(m.r1.w, p.y, zm(m.r0.w, p.x)));
    float cx = m.r3.x + fma(m.r2.x, p.z, fma(m.r1.x, p.y, zm(m.r0.x, p.x)));
    float cy = m.r3.y + fma(m.r2.y, p.z, fma(m.r1.y, p.y, zm(m.r0.y, p.x)));
    float iw = 1.0f / cw;
    float tu = fma(zm(cx, iw), 0.5f, 0.5f);
    float tv = fma(zm(cy, iw), -0.5f, 0.5f);
    return uint2(uint(int(rint(fma(size.x, tu, -0.5f)))), uint(int(rint(fma(tv, size.y, -0.5f)))));
}

// How badly the history surface at pixel `p` (its depth and normal) explains the reflected point q0:
// q = q0 - |depth| * ray(p); the ray mirrored on the history normal; |q|^2 - |q| * dot(mirrored, q).
static inline float reproj_error(uint2 p, float3 hn, float hdepth, float3 ca, float3 cb, float3 cc,
                                 float4 size, float3 q0) {
    float ndx = fma((float(int(p.x)) + 0.5f) * 2.0f, size.z, -1.0f);
    float ndy = fma(-((float(int(p.y)) + 0.5f) * 2.0f), size.w, 1.0f);
    float a = fma(ca.x, ndx, fma(ca.y, ndy, ca.z));
    float b = fma(cb.x, ndx, fma(cb.y, ndy, cb.z));
    float c = fma(cc.x, ndx, fma(cc.y, ndy, cc.z));
    float rn;
    float3 n = oct_decode(hn, rn);
    float rr = rsqrt(fma(c, c, fma(b, b, a * a)));
    float ny = n.y * rn, nx = n.x * rn, nzz = rn * n.z;
    float d = fabs(hdepth);
    float qa = fma(d, -a, q0.x);
    float qb = fma(d, -b, q0.y);
    float qc = fma(d, -c, q0.z);
    float dot2 = fma(zm(rr, c), nzz, fma(zm(rr, b), nx, zm(zm(rr, a), ny))) * 2.0f;
    float q2 = fma(qc, qc, fma(qb, qb, qa * qa));
    float mc = fma(rr, c, -zm(dot2, nzz));
    float mb = fma(rr, b, -zm(dot2, nx));
    float ma = fma(rr, a, -zm(dot2, ny));
    return fma(-sqrt(q2), fma(mc, qc, fma(mb, qb, zm(ma, qa))), q2);
}

// Tone-mapped YCoCg of an exposed colour (the weight 1/(1 + luma * k) makes the average robust).
static inline float3 to_ycocg(float3 rgb, float exposure, float k) {
    float eg = exposure * rgb.y, er = exposure * rgb.x, eb = exposure * rgb.z;
    float w = 1.0f / fma(fma(0.0721f, eb, fma(0.2125f, er, 0.7154f * eg)), k, 1.0f);
    float egw = zm(eg, w);
    float co = zm(exposure * ((rgb.x - rgb.z) * 0.5f), w);
    float y = fma(0.25f, zm(w, exposure * (rgb.z + rgb.x)), 0.5f * egw);
    float cg = fma(-0.25f, zm(eb, w), fma(egw, 0.5f, -(0.25f * zm(er, w))));
    return float3(y, co, cg);
}

#define TGL(i) atomic_load_explicit(&_l0[(i)], memory_order_relaxed)
#define TGS(i, v) atomic_store_explicit(&_l0[(i)], (v), memory_order_relaxed)

template <typename L> static inline void resolve(uint3 _gid, uint _lane, constant uchar *_rh, constant _AB &_ab, threadgroup atomic_uint *_l0)
{
    TGS(386u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = simd_broadcast_first(atomic_fetch_add_explicit(&_l0[386u], (_lane == 0u) ? 32u : 0u, memory_order_relaxed));
    const uint i = (base + _lane) & 63u;          // wave lane: quads of 2x2 pixels, 4 lanes each
    const bool lane0 = i == 0u;

    const uint rb = _ab.ud[4], wb = _ab.ud[5];
    constant _Buf *C = _BUF((rb + 4128u) >> 5u);
    const float4 size = row<L>(C, 3u);               // full resolution: w, h, 1/w, 1/h
    const float4 lowSize = row<L>(C, 0u);            // resolution the colour was shaded at

    // One 16x16 tile of the tile list is four thread groups; a thread is one pixel.
    const uint tile = as_type<uint>(_TEX(_Tbfr, wb >> 5u).read(uint(_gid.x >> 2u)).x);
    const uint px = (((i >> 2u) & 3u) << 1u) + ((_gid.x << 3u) & 8u) + (i & 1u) + (tile & 65535u);
    const uint py = ((i >> 4u) << 1u) + ((_gid.x << 2u) & 8u) + ((i >> 1u) & 1u) + (tile >> 16u);
    const uint2 pix = uint2(px, py);
    const float fx = float(int(px)), fy = float(int(py));
    const float u = size.z * (0.5f + fx);
    const float v = size.w * (0.5f + fy);
    const uint lx = uint(int(lowSize.x * u));
    const uint ly = uint(int(lowSize.y * v));

    const float preExp = row<L>(C, 9u).x * _TEX(_T2fs, (rb + 2752u) >> 5u).read(uint2(0u, 0u), 0u).x;

    // Full / shaded resolution, and the 8x8 block origin divided by it (the console's reciprocal divide).
    const uint ratio = uint(rint(size.x * (1.0f / lowSize.x)));
    const uint m0 = uint(4294966800.0f * (1.0f / float(ratio)));
    const ulong magic = ulong(m0 + uint((ulong(m0) * ulong(uint((0u - ratio) * m0))) >> 32ul));
    uint2 org;
    {
        uint2 n = uint2(px & ~7u, py & ~7u);
        uint2 q = uint2(uint((ulong(n.x) * magic) >> 32ul), uint((ulong(n.y) * magic) >> 32ul));
        uint2 r = n - q * ratio;
        bool2 c1 = uint2(ratio) <= r;
        q = select(q, q + 1u, c1);
        r = select(r, r - ratio, c1);
        q = select(q, q + 1u, uint2(ratio) <= r);
        org = q - 2u;                              // low-resolution origin of the 8x8 cache
    }

    // ---- 1. every thread fills one entry of the 8x8 cache of shaded samples -------------------------
    {
        const uint cx = i & 7u, cy = i >> 3u;
        const uint sx = uint(int(clamp3(float(int(cx + org.x)), 0.0f, lowSize.x + -1.0f)));
        const uint sy = uint(int(clamp3(float(int(cy + org.y)), 0.0f, lowSize.y + -1.0f)));
        const uint2 hp = uint2(sx, sy) * ratio;
        // which pixel of the block was shaded this frame (bit 24: x, bit 25: y); all ones: none recorded
        const uint off = as_type<uint>(_TEX(_T2fs, (wb + 192u) >> 5u).read(uint2(sx, sy), 0u).x);
        uint2 o = uint2(0u);
        float3 rgb = float3(0.0f);
        if (off == 0xffffffffu) {
            if (nz(_TEX(_T2fs, (rb + 3008u) >> 5u).read(hp, 0u).x))
                rgb = _TEX(_T2fs, (wb + 416u) >> 5u).read(hp, 0u).xyz;
        } else {
            o = uint2((off >> 24u) & 1u, (off >> 25u) & 1u);
            rgb = _TEX(_T2fs, (wb + 416u) >> 5u).read(hp + o, 0u).xyz;
        }
        const float3 ycc = to_ycocg(rgb, ldf<L>(_BUF((rb + 704u) >> 5u), 0u), preExp);
        const uint s = (cx << 3u) + cy;
        const uint s12 = (s << 3u) + (s << 2u);
        TGS((s12 + 260u) >> 2u, as_type<uint>(ycc.x));
        TGS((s12 + 264u) >> 2u, as_type<uint>(ycc.y));
        TGS((s12 + 268u) >> 2u, as_type<uint>(ycc.z));
        const uint hx = uint(as_type<ushort>(half(float(o.x + hp.x))));
        const uint hy = uint(as_type<ushort>(half(float(o.y + hp.y))));
        TGS(((s << 2u) + 4u) >> 2u, hx | (hy << 16u));
        if (lane0) TGS(0u, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 2. this pixel's surface ----------------------------------------------------------------
    const uint stencil = as_type<uint>(_TEX(_T2fs, (wb + 224u) >> 5u).read(pix, 0u).y);
    const bool skipBit = ((stencil >> 2u) & 1u) == 1u;
    const bool empty = stencil == 0u;
    const bool valid = !(int(uint(int(size.x))) <= int(px)) && !(int(uint(int(size.y))) <= int(py)) && !skipBit && !empty;
    const bool active = lane0 || valid;            // lane 0 always runs: it reports the block

    constant _Buf *V = _BUF((wb + 32u) >> 5u);
    float3 N = float3(0.0f), P = float3(0.0f);     // N = (x, y, z); P = (v1256, v2884, v2875)
    float lin = 0.0f, sgn = 0.0f, rn = 0.0f, nzRaw = 0.0f, ndcx = 0.0f;
    float3 view = float3(0.0f);
    float4 nrm = float4(0.0f), g4 = float4(0.0f);
    bool isCur = false;
    if (active) {
        const float depth = _TEX(_T2fs, (rb + 3008u) >> 5u).read(pix, 0u).x;
        lin = zm(ldf<L>(V, 8u), 1.0f / ((ldf<L>(V, 12u) + 1.0f) - depth));
        g4 = _TEX(_T2fs, (wb + 64u) >> 5u).read(uint2(lx, ly), 0u);

        // Which pixel of each 2x2 block was shaded this frame (frame-hashed checkerboard).
        const uint4 fr = as_type<uint4>(row<L>(C, 32u));
        const uint ey = py & ~1u, ex = px & ~1u;
        const uint h0 = 1013904223u + ey * 1664525u;
        const uint h1 = 1013904223u + (h0 + ex) * 1664525u;
        uint h2 = h1 * 1664525u + h0;
        h2 = (h2 >> 16u) ^ h2;
        const uint h3 = ((h1 >> 16u) ^ h1) + h2 * 1664525u;
        const uint h4 = h3 * 1664525u + h2;
        const bool mineX = px == (((((h3 >> 16u) ^ h3) + fr.x) & 1u) | ex);
        const bool mineY = py == (((((h4 >> 16u) ^ h4) + fr.y) & 1u) | ey);
        isCur = (size.x == lowSize.x) || (mineX && mineY);

        ndcx = fma(u, 2.0f, -1.0f);
        const float ndcy = fma(1.0f - v, 2.0f, -1.0f);
        view = float3(fma(ldf<L>(V, 28u), ndcx, fma(ndcy, ldf<L>(V, 32u), ldf<L>(V, 36u))),
                      fma(ldf<L>(V, 16u), ndcx, fma(ndcy, ldf<L>(V, 20u), ldf<L>(V, 24u))),
                      fma(ldf<L>(V, 40u), ndcx, fma(ndcy, ldf<L>(V, 44u), ldf<L>(V, 48u))));
        P = float3(zm(view.x, lin), zm(view.y, lin), zm(view.z, lin));

        nrm = _TEX(_T2fs, (wb + 352u) >> 5u).read(pix, 0u);
        const float3 n = oct_decode(nrm.xyz, rn);
        nzRaw = n.z;
        N = float3(n.x * rn, n.y * rn, rn * n.z);
        sgn = (0.0f <= N.z) ? 1.0f : -1.0f;
    }

    // The other three pixels of this 2x2 quad (the console's screen derivatives).
    const uint q4 = _lane & ~3u, sh = (_lane & 3u) << 1u;
    const ushort lH = ushort(q4 | ((177u >> sh) & 3u));
    const ushort lV = ushort(q4 | ((78u >> sh) & 3u));
    const ushort lD = ushort(q4 | ((27u >> sh) & 3u));
    const uint validU = valid ? 1u : 0u;
    const bool quad = (simd_shuffle(validU, lH) != 0u) && (simd_shuffle(validU, lV) != 0u) && (simd_shuffle(validU, lD) != 0u);
    const float3 NH = simd_shuffle(N, lH), NV = simd_shuffle(N, lV), ND = simd_shuffle(N, lD);
    const float3 PH = simd_shuffle(P, lH), PV = simd_shuffle(P, lV), PD = simd_shuffle(P, lD);

    if (active) {
        constant _Buf *M = _BUF((wb + 608u) >> 5u);
        const uint cxl = lx - org.x, cyl = ly - org.y;      // this pixel's sample in the cache

        // This frame's own sample, if this pixel is the shaded one.
        float3 cur = float3(0.0f);
        if (isCur) {
            const uint s = (cxl << 3u) + cyl;
            const uint s12 = (s << 3u) + (s << 2u);
            cur = float3(as_type<float>(TGL((s12 + 260u) >> 2u)), as_type<float>(TGL((s12 + 264u) >> 2u)),
                         as_type<float>(TGL((s12 + 268u) >> 2u)));
        }

        // ---- 3. mean and variance of the 5x5 shaded neighbours, weight 1/(1 + 5 d^2) in half floats ----
        const half myx = half(fx), myy = half(fy);
        float3 sum = float3(0.0f), sq = float3(0.0f);
        half wsum = half(0.0f);
        for (uint dx = 0xfffffffeu; dx != 3u; ++dx) {
            const uint col = (dx + cxl) << 3u;
            for (uint dy = 0xfffffffeu; dy != 3u; ++dy) {
                const uint s = dy + cyl + col;
                const uint s12 = (s << 3u) + (s << 2u);
                const float3 c = float3(as_type<float>(TGL((s12 + 260u) >> 2u)), as_type<float>(TGL((s12 + 264u) >> 2u)),
                                        as_type<float>(TGL((s12 + 268u) >> 2u)));
                if (nz3(c)) {
                    const uint p = TGL(((s << 2u) + 4u) >> 2u);
                    const half ddx = half(float(as_type<half>(ushort(p & 65535u))) - float(myx));
                    const half ddy = half(float(as_type<half>(ushort(p >> 16u))) - float(myy));
                    const half sx2 = half(float(ddx) * float(ddx));
                    const half sy2 = half(float(ddy) * float(ddy));
                    const half d2 = half(float(sx2) + float(sy2));
                    const half den = half(fma(float(d2), 5.0f, 1.0f));
                    const half wh = half(1.0f / float(den));
                    const float w = float(wh);
                    sum = float3(fma(w, c.x, sum.x), fma(w, c.y, sum.y), fma(w, c.z, sum.z));
                    sq = float3(fma(c.x * c.x, w, sq.x), fma(c.y * c.y, w, sq.y), fma(c.z * c.z, w, sq.z));
                    wsum = half(float(wh) + float(wsum));
                }
            }
        }
        // The translated source selects on this value's bits before dividing by it, and the compiler
        // then emits a correctly rounded divide; dividing by a visibly widened half it emits a cheaper
        // one that is 1 ulp off (seen on capture 0, pixel 3,485). The lane counter is 64 here: never ~0;
        // the other arm must be a float no half can hold, or the compiler sees through the select.
        const float wsumf = as_type<float>((TGL(386u) != 0xffffffffu) ? as_type<uint>(float(wsum)) : 0x3f800001u);
        const float inv1 = 1.0f / wsumf;
        const float3 mean = float3(zm(inv1, sum.x), zm(inv1, sum.y), zm(inv1, sum.z));
        const float3 sd = float3(sqrt(fabs(fma(inv1, sq.x, -(mean.x * mean.x)))),
                                 sqrt(fabs(fma(inv1, sq.y, -(mean.y * mean.y)))),
                                 sqrt(fabs(fma(inv1, sq.z, -(mean.z * mean.z)))));
        const bool curAny = nz3(cur);
        const float3 baseC = (!curAny && (0.0f < wsumf)) ? mean : cur;

        // ---- 4. where the reflection seen in this pixel was last frame ---------------------------------
        // Tangent frame of the normal.
        const float inv2 = 1.0f / fma(rn, nzRaw, sgn);
        const float k0 = zm(N.y, inv2);
        const float k2 = zm(k0, N.x);
        const float k3 = zm(k0, N.y) - sgn;
        const float k4 = zm(k2, sgn);
        const float k6 = zm(N.x, sgn);
        const float k7 = fma(zm(N.x, inv2), k6, -1.0f);

        // Surface curvature from the quad: |dN| / |dP| over the three neighbours.
        float curv = 0.0f;
        if (quad) {
            const float3 a = N - NH, b = N - NV, c = N - ND;
            const float3 e = P - PH, f = P - PV, g = P - PD;
            const float nH = sqrt(fma(a.z, a.z, fma(a.y, a.y, a.x * a.x)));
            const float nV = sqrt(fma(b.z, b.z, fma(b.y, b.y, b.x * b.x)));
            const float nD = sqrt(fma(c.z, c.z, fma(c.y, c.y, c.x * c.x)));
            const float pH = sqrt(fma(e.z, e.z, fma(e.x, e.x, e.y * e.y)));
            const float pV = sqrt(fma(f.z, f.z, fma(f.x, f.x, f.y * f.y)));
            const float pD = sqrt(fma(g.z, g.z, fma(g.x, g.x, g.y * g.y)));
            curv = 0.33333334f * fma(nD, 1.0f / fmax(0.0002f, pD), fma(nV, 1.0f / fmax(0.0002f, pV), zm(nH, 1.0f / fmax(0.0002f, pH))));
        }

        const float absd = fabs(g4.x);
        const float mnd = -(fma(g4.w, N.z, fma(g4.y, N.x, zm(g4.z, N.y))) * 2.0f);
        const float r0 = fma(N.y, mnd, g4.z);
        const float r1 = fma(N.x, mnd, g4.y);
        const float r2 = fma(N.z, mnd, g4.w);
        const float rv = rsqrt(fma(view.z, view.z, fma(view.y, view.y, view.x * view.x)));
        const float nv2 = fma(zm(rv, view.z), N.z, fma(zm(rv, view.y), N.x, zm(zm(rv, view.x), N.y))) * 2.0f;
        const float Rb = fma(rv, view.y, -zm(nv2, N.x));
        const float Ra = fma(rv, view.x, -zm(nv2, N.y));
        const float Rc = fma(rv, view.z, -zm(nv2, N.z));
        const float4 C30 = row<L>(C, 30u);
        const float3 q0 = float3(fma(Ra, absd, C30.y + (P.x - g4.z)),
                                 fma(Rb, absd, C30.x + (P.y - g4.y)),
                                 fma(Rc, absd, C30.z + (P.z - g4.w)));
        const float sb = zm(Rb, absd), sa = zm(Ra, absd), sc = zm(Rc, absd);
        const float t0 = fma(N.z, sc, fma(N.y, sa, zm(sb, N.x)));
        const float t1 = fma(k6, sc, fma(k4, sa, zm(sb, k7)));
        const float t2 = fma(N.y, sc, fma(k3, sa, zm(sb, k2)));
        const float idn = 1.0f / fma(curv + curv, t0, 1.0f);
        const float a1 = zm(idn, t1), a2 = zm(idn, t2), a0n = -zm(t0, idn);
        const float3 e = float3((fma(a0n, N.x, fma(a2, k2, zm(a1, k7))) + P.y) - r1,
                                (fma(a0n, N.y, fma(a2, k3, zm(a1, k4))) + P.x) - r0,
                                (fma(a0n, N.z, fma(a2, N.y, zm(a1, k6))) + P.z) - r2);

        const Proj prev = Proj{row<L>(M, 26u), row<L>(M, 27u), row<L>(M, 28u), row<L>(M, 29u)};
        const uint histN = (wb + 320u) >> 5u, histD = (wb + 288u) >> 5u;
        const float3 ca = row3<L>(C, 28u), cb = row3<L>(C, 27u), cc = row3<L>(C, 29u);

        // Three candidates; the first one's row is kept positive, the others' negated, to tell them apart.
        float best = as_type<float>(0x7f7fffffu);
        uint bestX = 0xffffffffu, bestY = 0xffffffffu;
        {   // (a) the reflected point through the curved mirror
            const uint2 c = project(e, prev, size);
            if (in_frame(c, size)) {
                best = fabs(reproj_error(c, _TEX(_T2fs, histN).read(c, 0u).xyz, _TEX(_T2fs, histD).read(c, 0u).x, ca, cb, cc, size, q0));
                bestX = c.x; bestY = c.y;
            }
        }
        {   // (b) the surface's own motion vector
            const float2 mv = _TEX(_T2fs, (rb + 2112u) >> 5u).read(pix, 0u).xy;
            const uint2 c = uint2(uint(int(rint(fma(fma(ldf<L>(V, 76u), mv.x, u), size.x, -0.5f)))),
                                  uint(int(rint(fma(fma(ldf<L>(V, 80u), mv.y, v), size.y, -0.5f)))));
            if (in_frame(c, size)) {
                const float err = fabs(reproj_error(c, _TEX(_T2fs, histN).read(c, 0u).xyz, _TEX(_T2fs, histD).read(c, 0u).x, ca, cb, cc, size, q0));
                if (err < best) { bestY = 0u - c.y; bestX = c.x; }
                best = fmin(err, best);
            }
        }
        {   // (c) the virtual image behind a flat mirror
            const float d3 = absd + lin;
            const uint2 c = project(float3(zm(view.y, d3), zm(view.x, d3), zm(view.z, d3)), prev, size);
            if (in_frame(c, size)) {
                const float err = fabs(reproj_error(c, _TEX(_T2fs, histN).read(c, 0u).xyz, _TEX(_T2fs, histD).read(c, 0u).x, ca, cb, cc, size, q0));
                if (err < best) { bestY = 0u - c.y; bestX = c.x; }
                best = fmin(err, best);
            }
        }

        // ---- 5. history sample: accept or reject ------------------------------------------------------
        const uint mat = as_type<uint>(_TEX(_T2fs, (rb + 1792u) >> 5u).read(pix, 0u).y) & 7u;
        const float varNow = preExp * sd.x;
        const uint2 hp = uint2(uint(max(int(bestX), int(0u - bestX))), uint(max(int(bestY), int(0u - bestY))));
        bool accept = false, behind = false;
        uint prevData = 0u;
        half conf = half(1.0f);
        float3 hist = float3(0.0f);
        if (bestX != 0xffffffffu) {
            const float3 hrgb = _TEX(_T2fs, (wb + 256u) >> 5u).read(hp, 0u).xyz;
            if (nz3(hrgb)) {
                const float hd = _TEX(_T2fs, histD).read(hp, 0u).x;
                prevData = as_type<uint>(_TEX(_T2fs, (wb + 160u) >> 5u).read(hp, 0u).x);
                hist = to_ycocg(hrgb, ldf<L>(_BUF((rb + 1088u) >> 5u), 0u), preExp);
                const float ad = fabs(hd);
                behind = 0.0f > hd;
                const float3 m10 = row3<L>(M, 10u);
                const float mdot = fma(m10.z, g4.w, fma(m10.x, g4.y, zm(m10.y, g4.z)));
                const float em = fmin(fabs(ad - lin), fabs(row<L>(C, 48u).y + (((-lin) - mdot) + ad)));
                accept = (em < 0.15f * fmax(as_type<float>(925353388u), lin)) && (mat == ((prevData >> 13u) & 7u));
                if (int(bestY) > -1) {
                    // candidate (a): weigh by how well roughness and normal agree
                    const float4 hn = _TEX(_T2fs, histN).read(hp, 0u);
                    float hrn;
                    const float3 n = oct_decode(hn.xyz, hrn);
                    const float ndot = fma(N.z, hrn * n.z, fma(N.x, n.x * hrn, zm(N.y, n.y * hrn)));
                    const float cr = sat(-50.0f * (-0.02f + fabs(nrm.w - hn.w)));
                    const float cn = sat(100.0001f * (-0.99f + ndot));
                    conf = half(fma(cr, cn, 0.0f));
                    if ((10000.0f < absd) || (10000.0f > absd)) {      // not the "no reflection hit" distance
                        const float s = (-0.05f + best) + sat(5.0f * nrm.w);
                        const half hA = half(sat(fma(s, 1.0526316f, 0.0f)));
                        const half hB = half(1.0f - float(conf));
                        conf = half(fma(float(hA), float(hB), float(conf)));
                    }
                }
            }
        }

        // ---- 6. blend ----------------------------------------------------------------------------------
        float stat;                 // what goes to the low 7 bits: variance estimate
        uint histLen = 1u;
        float3 outC = mean;
        const uint4 C39 = as_type<uint4>(row<L>(C, 39u));
        if (!accept || C39.y == 0u) {
            stat = fmax(row<L>(C, 25u).y, fmax(fmax(varNow, 0.4f), row<L>(C, 40u).y));
        } else {
            const float4 C8 = row<L>(C, 8u);
            const uint maxLen = uint(min(int(as_type<uint>(C8.x)), 31));
            const uint prevLen = (prevData >> 10u) & 7u;
            const float prevVar = behind ? 0.0f : 0.007874016f * float(prevData & 127u);
            const uint len1 = 1u + ((behind || prevLen == 0u) ? maxLen : prevLen);
            histLen = uint(min(int(maxLen), int(len1)));
            const float confF = float(conf);
            const float nc1 = -float(half(fma(confF, 1.0f, 1.0f)));
            stat = fma(0.9f, prevVar - varNow, varNow);
            const uint cap = 1u << ((histLen - 1u) & 31u);
            const float wHist = curAny ? (1.0f - (1.0f / float(min(int(maxLen), int(cap))))) : 0.98f;
            const float num = -fma(nc1, sd.x, fabs(hist.x - mean.x));
            const float trust = sat(zm(num, 1.0f / zm(fma(float(half(fma(confF, 2.0f, 2.0f))), 1.0f, nc1), sd.x)) + 1.0f);
            const float alpha = fmax(0.25f, zm(trust, wHist));
            float3 hc = hist;
            if (as_type<uint>(row<L>(C, 10u).x) != 0u) {
                // clamp the history to mean +- k sigma, less so the closer it was reprojected
                const float ddx = fma(size.z, 0.5f + float(int(hp.x)), -u);
                const float ddy = fma(0.5f + float(int(hp.y)), size.w, -v);
                const float k = fma(C8.w - C8.z, sat(stat + stat), C8.z);
                const float3 hi = float3(fma(k, sd.x, mean.x), fma(k, sd.y, mean.y), fma(k, sd.z, mean.z));
                const float3 lo = float3(fma(-k, sd.x, mean.x), fma(-k, sd.y, mean.y), fma(-k, sd.z, mean.z));
                const float3 cl = float3(clamp3(hist.x, lo.x, hi.x), clamp3(hist.y, lo.y, hi.y), clamp3(hist.z, lo.z, hi.z));
                const float keep = zm(sat(50.0f * -sqrt(fma(ddx, ddx, ddy * ddy)) + 1.0f), trust);
                hc = float3(fma(keep, hist.x - cl.x, cl.x), fma(hist.y - cl.y, keep, cl.y), fma(hist.z - cl.z, keep, cl.z));
            }
            outC = float3(fma(hc.x - baseC.x, alpha, baseC.x), fma(hc.y - baseC.y, alpha, baseC.y), fma(hc.z - baseC.z, alpha, baseC.z));
        }

        // ---- 7. outputs --------------------------------------------------------------------------------
        if (!skipBit && !empty) {
            const float g = outC.z + outC.x;
            const float r = (outC.y + outC.x) - outC.z;
            const float b = (outC.x - outC.y) - outC.z;
            const float iw = 1.0f / fma(-fma(0.0721f, b, fma(0.2125f, r, 0.7154f * g)), preExp, 1.0f);
            const float invExp = ldf<L>(_BUF((rb + 704u) >> 5u), 4u);
            const float R = invExp * zm(iw, r), G = invExp * zm(iw, g), B = invExp * zm(iw, b);
            if (as_type<uint>(row<L>(C, 42u).x) == 0u) {
                _TEX(_T2fw, (wb + 512u) >> 5u).write(float4(R, G, B, 0.0f), pix);
            } else {
                // shared-exponent pack (9:9:9:5), done on the float bits
                const float Rc = clamp3(R, 0.0f, 65408.0f), Gc = clamp3(G, 0.0f, 65408.0f), Bc = clamp3(B, 0.0f, 65408.0f);
                const float m = fmax(fmax(fmax(1.5258789e-5f, Rc), Gc), Bc);
                const uint ex = 2139095040u & (125845504u + as_type<uint>(m));
                const float ef = as_type<float>(ex);
                const uint packed = (as_type<uint>(ef + Bc) << 18u) | ((ex << 4u) + 268435456u) |
                                    (as_type<uint>(ef + Gc) << 9u) | (511u & as_type<uint>(ef + Rc));
                _TEX(_T2fw, (wb + 576u) >> 5u).write(float4(as_type<float>(packed)), pix);
            }
            const uint word = (min(7u, histLen) << 10u) | (mat << 13u) | uint(127.0f * sat(stat));
            _TEX(_T2fw, (wb + 544u) >> 5u).write(float4(as_type<float>(word)), pix);
        }
        if (!skipBit) {
            if (row<L>(C, 40u).y < zm(sat(200.0f * (-0.01f + nrm.w)), stat))
                TGS(0u, 1u);
        }
    }

    // ---- 8. one record per 8x8 block: its index and whether any pixel asked for more ---------------
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane0) {
        const uint flag = TGL(0u);
        if (!((as_type<uint>(row<L>(C, 40u).z) != 0u) && (flag == 0u))) {
            // the counter's view must hold the word, as the checked translated function tests: else no
            // count is taken and the record goes to element 0
            constant _Buf *counter = _BUF((wb + 448u) >> 5u);
            const uint n = (4ul <= (counter->meta & 0xfffffffful))
                ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counter->p), 1u, memory_order_relaxed) : 0u;
            const uint word = (flag << 24u) | (uint(0.125f * size.x) * (py >> 3u) + (px >> 3u));
            _TEX(_Tbfw, (wb + 480u) >> 5u).write(float4(as_type<float>(word)), uint(n));
        }
    }
}

__attribute__((noinline)) static void resolveBounded(uint3 _gid, uint _lane, constant uchar *_rh, constant _AB &_ab, threadgroup atomic_uint *_l0)
{
    resolve<Chk>(_gid, _lane, _rh, _ab, _l0);
}

static inline bool holds(constant _Buf *b, uint bytes) { return (uint(b->meta) >> 2u) >= (bytes >> 2u); }

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Group memory, laid out as the console program's: [0] "a pixel of this block wants more samples",
    // [1 + s] position of cached low-resolution sample s (two halfs), [65 + 3s ..] its Y, Co, Cg;
    // [386] hands each SIMD group its half of the 64 wave lanes.
    threadgroup atomic_uint _l0[387];
    // The usual case: every view is long enough for the highest offset read from it (+ 4): the pass
    // constants C (row 48), the view block V (80), the camera block M (row 29), the exposure pair (4),
    // the history exposure (0). Then the body runs with bare loads. A short view (never seen from the
    // title) takes the same body with every load bounded as the game's translated function bounds it.
    // The test is the same for every thread of the group, so the barriers stay uniform.
    const uint rb = _ab.ud[4], wb = _ab.ud[5];
    const bool roomy = holds(_BUF((rb + 4128u) >> 5u), 784u) && holds(_BUF((wb + 32u) >> 5u), 84u)
        && holds(_BUF((wb + 608u) >> 5u), 480u) && holds(_BUF((rb + 704u) >> 5u), 8u) && holds(_BUF((rb + 1088u) >> 5u), 4u);
    if (roomy) resolve<Raw>(_gid, _lane, _rh, _ab, _l0);
    else       resolveBounded(_gid, _lane, _rh, _ab, _l0);
}
