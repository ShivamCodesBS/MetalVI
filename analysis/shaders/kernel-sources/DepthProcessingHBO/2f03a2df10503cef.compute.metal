// CS_DepthProcessingHBO (2f03a2df10503cef), hand-written.
// Interface (main0 signature, resource table layout, 8x8x1 groups) is the translator's; see
// DepthProcessingHBO.md for what every slot is and for each place the arithmetic departs.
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
typedef texture2d<uint, access::read_write> _T2uw;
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

// ---- arithmetic helpers --------------------------------------------------------------------------
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's multiply: a zero operand wins over an infinity (and the zero is positive).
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
static inline float half_lo(uint w) { return float(as_type<half>(ushort(w))); }
static inline float half_hi(uint w) { return float(as_type<half>(ushort(w >> 16u))); }
static inline uint half_bits(float x) { return uint(as_type<ushort>(half(x))) & 65535u; }

// One full-resolution sample of the 2x2 block under a half-resolution pixel.
struct Sample {
    float d;        // device depth
    float lz;       // linear depth, pushed by the surface offset where the class has one
    float nd;       // device depth with the offset applied
    float value;    // what the full-resolution target gets: nd, negated for two material classes
    uint s, mat;    // stencil byte, material class (5 bits)
};
static inline Sample make_sample(float d, uint s, float m, float o, float lin, float far1, float offsetScale)
{
    Sample r;
    r.d = d; r.s = s;
    r.mat = uint(255.0f * m) & 31u;
    const uint cls = s & 3u, s7 = s & 7u;
    const float gap = far1 - d;
    r.lz = zmul(lin, 1.0f / gap);
    r.nd = d;
    // Classes with a view-space depth offset: no class or type 2, or class 1 outside materials 21, 22, 29.
    const bool special = (cls == 0u || s7 == 2u) ? true : (cls == 1u && r.mat != 29u && (r.mat - 21u) > 1u);
    if ((0.0f < d || 0.0f > d) && special) {
        const float t = fma(o, 2.0f, -1.0f);
        const float curve = (2.879521f * fabs(t)) * t;
        const float off = zmul(offsetScale, curve);
        r.lz = fma(-curve, offsetScale, r.lz);
        r.nd = fma(1.0f / fma(off, -gap, lin), -zmul(lin, gap), far1);
    }
    const bool negate = (s7 == 3u) ? (r.mat == 5u || r.mat == 6u) : (r.mat == 6u);
    r.value = zmul(r.nd, negate ? -1.0f : 1.0f);
    return r;
}
// Sort keys of the group's nearest / farthest sample: half depth, then position inside the 16x16 block.
static inline uint sample_key(Sample q, uint cell) { return (half_bits(q.lz) << 16u) | cell; }

// Wetness / change bits of one sample for the coarse classification mask.
static inline uint classify(Sample q, float g, float invRange, float wet)
{
    const uint cls = q.s & 3u;
    const bool dry = cls == 1u && (q.mat == 29u || (q.mat - 21u) < 2u);
    uint bits = (dry ? 16u : 0u) | (q.mat != 0u ? 32u : 0u);
    if (!(0.0f < q.d)) return bits;
    const float h = sat(g);
    const float e1 = sat(invRange * (-0.02f + h));
    float e2 = e1, hc = g;
    const bool open = (q.s & 8u) == 0u && ((q.s & 71u) == 67u || (q.s & 64u) == 0u);
    if (open) {
        const float hh = fma(-sat(10.0f * (-h) + 1.0f), cmax(sat(-g), wet), h);
        const float lo = fmin(hh, -1.0f);
        hc = ((as_type<uint>(hh) & 0x7fffffffu) > 0x7f800000u) ? fmin(lo, 1.0f) : fmax(lo, fmin(fmax(hh, -1.0f), 1.0f));
        e2 = sat(invRange * (-0.02f + sat(hc)));
    }
    const float e3 = sat(1.0204082f * (-0.02f + sat(-hc)));
    // Dry materials keep only the change test.
    if (!dry && 0.02f < e2) bits |= 1u;
    if (0.001f < fabs(e1 - e2) || (!dry && 0.02f < e3)) bits |= 4u;
    return bits;
}

// Marks the cells of the clip-map volume the pixel's view ray faces (value 2), for the level it falls in.
// Returns true when the level search ran into the translator's loop cap, kept here: a thread that still
// wants a next level after 4096 of them stops for good in the original (it returns from the program), and
// the caller drops everything that thread does after this point. The level count C[1836] is data.
static bool mark_volume(constant uchar *_rh, uint gT, constant _Buf *C, float3 pos, float3 dir)
{
    // First level whose box holds the position.
    const uint levels = ldu(C, 1836u);
    float3 c;
    uint level = 0u;
    for (;;) {
        const uint o = level << 4u;
        const float scale = ldf(C, o + 1212u);
        c = float3(fma(scale, pos.x, ldf(C, o + 1200u)), fma(scale, pos.y, ldf(C, o + 1204u)), fma(ldf(C, o + 1292u), pos.z, ldf(C, o + 1208u)));
        const bool outside = fabs(c.x) > 1.0f || fabs(c.y) > 1.0f || fabs(c.z) > 1.0f;
        if (!outside) break;
        if (!(levels + 0xffffffffu > level)) return false;
        if (++level >= 4096u) return true;
    }
    const uint N = ldu(C, 1032u), M = ldu(C, 1036u);
    const float Nf = float(N), Mf = float(M);
    const float tx = fma(c.x, 0.5f, 0.5f), ty = fma(c.y, 0.5f, 0.5f), tz = fma(c.z, 0.5f, 0.5f);
    const int ix = int(fma(Nf, tx, -0.5f)), iy = int(fma(Nf, ty, -0.5f)), iz = int(fma(Mf, tz, -0.5f));
    const float fx = fma(-Nf, tx, 0.5f), fy = fma(-Nf, ty, 0.5f), fz = fma(-Mf, tz, 0.5f);
    const uint base = ((N * uint(float(level))) * N) * M;
    _Tbfw volume = _TEX(_Tbfw, (gT + 5408u) >> 5u);
    for (int a = 0; a < 2; ++a) {
        const int x = ix + a;
        const float dx = fx + float(x);
        for (int b = 0; b < 4; ++b) {
            const int y = iy + (b >> 1), z = iz + (b & 1);
            if (!(uint(x) < N && uint(y) < N && uint(z) < M) || (x | y | z) < 0) continue;
            const float dy = fy + float(y), dz = fz + float(z);
            const float inv = rsqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
            const float nx = zmul(inv, dx), ny = zmul(inv, dy), nz = zmul(inv, dz);
            if (0.0f < sat(fma(nz, -dir.z, fma(-dir.x, nx, zmul(-dir.y, ny)))))
                volume.write(float4(as_type<float>(2u)), ((uint(z) + base) + M * uint(y)) + (M * uint(x)) * N);
        }
    }
    return false;
}

// Reductions over the 32 lanes of a SIMD group, in the pairing order of the original.
#define WAVE_FOLD(v, op) \
    v = op(v, simd_shuffle(v, ushort(_lane ^ 1u))); \
    v = op(v, simd_shuffle(v, ushort(_lane ^ 2u))); \
    v = op(v, simd_shuffle(v, ushort(_lane ^ 8u))); \
    v = op(v, simd_shuffle(v, ushort(_lane ^ 16u))); \
    v = op(v, simd_shuffle(v, ushort(_lane ^ 4u)));

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Thread index inside the 8x8 group: each 32-lane SIMD group claims a base of 0 or 32.
    threadgroup atomic_uint waveBase;
    threadgroup atomic_uint upper[9];   // what the upper half (threads 32..63) hands to thread 0
    atomic_store_explicit(&waveBase, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = simd_broadcast_first(atomic_fetch_add_explicit(&waveBase, _lane == 0u ? 32u : 0u, memory_order_relaxed));
    const uint tid = base + _lane;
    const uint lx = tid % 8u, ly = (tid / 8u) % 8u;

    const uint gT = _ab.ud[4], vT = _ab.ud[5];
    constant _Buf *C = _BUF((gT + 704u) >> 5u);
    constant _Buf *View = _BUF(vT >> 5u);
    constant _Buf *P = _BUF((vT + 384u) >> 5u);
    sampler smp = _ab.ss[0].s;

    // Half-resolution pixel; its 2x2 full-resolution block is one gather footprint.
    const uint px = (_gid.x << 3u) + lx, py = (_gid.y << 3u) + ly;
    const uint x1 = (px << 1u) | 1u, y1 = (py << 1u) | 1u;
    const float4 p0 = float4(ldf(P, 0u), ldf(P, 4u), ldf(P, 8u), ldf(P, 12u));   // 1/width, 1/height, depth linearisation, far
    const float2 uv = float2(zmul(p0.x, float(x1)), zmul(p0.y, float(y1)));
    const float lin = p0.z, far1 = p0.w + 1.0f;
    const float offsetScale = ldf(_BUF((gT + 768u) >> 5u), 308u);

    const float4 d4 = _TEX(_T2fs, (gT + 3520u) >> 5u).gather(smp, uv, int2(0), component::x);
    const uint4 s4 = as_type<uint4>(_TEX(_T2fs, (gT + 1728u) >> 5u).gather(smp, uv, int2(0), component::y));
    const float4 m4 = _TEX(_T2fs, (gT + 2336u) >> 5u).gather(smp, uv, int2(0), component::w);
    _T2fs offsets = _TEX(_T2fs, (gT + 4000u) >> 5u);
    const float4 o4 = offsets.gather(smp, uv, int2(0), component::x);
    // Gather order: x = (left, bottom), y = (right, bottom), z = (right, top), w = (left, top).
    const Sample sx = make_sample(d4.x, s4.x, m4.x, o4.x, lin, far1, offsetScale);
    const Sample sy = make_sample(d4.y, s4.y, m4.y, o4.y, lin, far1, offsetScale);
    const Sample sz = make_sample(d4.z, s4.z, m4.z, o4.z, lin, far1, offsetScale);
    const Sample sw = make_sample(d4.w, s4.w, m4.w, o4.w, lin, far1, offsetScale);

    // Half resolution: farthest linear depth, nearest device depth.
    float nearLz = cmin(sx.lz, cmin(cmin(sy.lz, sz.lz), sw.lz));
    float farLz = cmax(sx.lz, cmax(cmax(sy.lz, sz.lz), sw.lz));
    const float minDepth = cmin(cmin(cmin(fmin(10000000.0f, sx.nd), sy.nd), sz.nd), sw.nd);
    _TEX(_T2fw, (vT + 288u) >> 5u).write(float4(farLz), uint2(px, py));

    // View-space position on a checkerboard of far / near, view direction.
    const float ndcX = fma(uv.x, 2.0f, -1.0f), ndcY = fma(uv.y, -2.0f, 1.0f);
    const float3 ray = float3(fma(ldf(View, 16u), ndcX, fma(ndcY, ldf(View, 20u), ldf(View, 24u))),
                              fma(ldf(View, 28u), ndcX, fma(ndcY, ldf(View, 32u), ldf(View, 36u))),
                              fma(ldf(View, 40u), ndcX, fma(ndcY, ldf(View, 44u), ldf(View, 48u))));
    const float pick = (((py ^ px) & 1u) == 0u) ? farLz : nearLz;
    const float3 pos = float3(zmul(ray.x, pick), zmul(ray.y, pick), zmul(ray.z, pick));
    const float rinv = rsqrt(fma(ray.z, ray.z, fma(ray.x, ray.x, ray.y * ray.y)));
    // The original searches the level before everything below; `stopped` threads (see mark_volume) have
    // written the farthest depth above and nothing else, and count in none of the group's results.
    const bool stopped = mark_volume(_rh, gT, C, pos, float3(zmul(ray.x, rinv), zmul(ray.y, rinv), zmul(ray.z, rinv)));

    // Full resolution: device depth with the offset applied.
    _T2fw fullDepth = _TEX(_T2fw, (vT + 320u) >> 5u);
    if (!stopped) fullDepth.write(float4(sx.value), uint2(x1 - 1u, y1));
    if (!stopped) fullDepth.write(float4(sy.value), uint2(x1, y1));
    if (!stopped) fullDepth.write(float4(sz.value), uint2(x1, y1 - 1u));
    if (!stopped) fullDepth.write(float4(sw.value), uint2(x1 - 1u, y1 - 1u));

    if (!stopped) _TEX(_T2fw, (vT + 96u) >> 5u).write(float4(minDepth), uint2(px, py));

    // Quarter resolution: nearest of the 2x2 half-resolution pixels (their depth words as unsigned).
    uint quad = stopped ? 0xffffffffu : as_type<uint>(minDepth);
    quad = min(quad, simd_shuffle(quad, ushort(_lane ^ 1u)));
    quad = min(quad, simd_shuffle(quad, ushort(_lane ^ 8u)));
    if (((lx | ly) & 1u) == 0u && !stopped)
        _TEX(_T2fw, (vT + 160u) >> 5u).write(float4(as_type<float>(min(quad, 0x7f7fffffu))), uint2(px >> 1u, py >> 1u));

    // Coarse classification mask (one texel a 2x2 of groups): wet, changed, material bits of every sample.
    uint maskBits = 0u;
    if (!stopped && !(0.0f >= sx.d && 0.0f >= sy.d && 0.0f >= sz.d && 0.0f >= sw.d)) {
        const float4 g4 = offsets.gather(smp, uv, int2(0), component::y);
        float wet = 0.0f;
        if ((sx.s & 72u) == 0u) {
            const uint ca = ldu(C, 524u), cb = ldu(C, 528u);
            constant _Buf *P2 = _BUF((vT + 352u) >> 5u);
            const float2 at = float2(fma(half_hi(ca), pos.x - ldf(P2, 12u * 16u), half_hi(cb)),
                                     fma(half_lo(ca), pos.y - ldf(P2, 12u * 16u + 4u), half_lo(cb)));
            const float4 t = _TEX(_T2fs, (vT + 32u) >> 5u).sample(_ab.ss[1].s, at, level(0.0f));
            const float a = sat(1.1111112f * (-0.1f + t.y));
            if (((ldu(C, 532u) >> 12u) & 1u) == 1u) wet = ((sx.s & 7u) == 4u) ? zmul(a, t.z) : a;
        }
        float invRange = 1.0f / (0.48392156f - half_hi(ldu(C, 504u)));
        if (isinf(invRange)) invRange = fabs(invRange);
        maskBits = classify(sx, g4.x, invRange, wet) | classify(sy, g4.y, invRange, wet)
                 | classify(sz, g4.z, invRange, wet) | classify(sw, g4.w, invRange, wet);
    }
    const uint waveMask = simd_or(maskBits);   // stored after the barrier below

    // One texel a group (16x16 full-resolution pixels): depth bounds, nearest / farthest sample keys,
    // stencil summary.
    float farValid = cmax(0.0f == sx.d ? 0.0f : sx.lz, cmax(cmax(0.0f == sy.d ? 0.0f : sy.lz, 0.0f == sz.d ? 0.0f : sz.lz), 0.0f == sw.d ? 0.0f : sw.lz));
    const uint cell = ((lx << 1u) << 8u) | (ly << 1u);
    const uint kx = sample_key(sx, cell | 1u), ky = sample_key(sy, cell | 257u), kz = sample_key(sz, cell | 256u), kw = sample_key(sw, cell);
    const uint keyMin = simd_min(stopped ? 0xffffffffu : min(min(min(!(0.0f == sx.d) ? kx : 0xffffffffu, !(0.0f == sy.d) ? ky : 0xffffffffu),
                                         !(0.0f == sz.d) ? kz : 0xffffffffu), (0.0f < sw.d || 0.0f > sw.d) ? kw : 0xffffffffu));
    const uint keyMax = simd_max(stopped ? 0u : max(max(max(!(0.0f == sx.d) ? kx : 0u, !(0.0f == sy.d) ? ky : 0u), !(0.0f == sz.d) ? kz : 0u), !(0.0f == sw.d) ? kw : 0u));
    const bool anyDepth = simd_any(!stopped && !(0.0f == sx.d && 0.0f == sy.d && 0.0f == sz.d && 0.0f == sw.d));
    // Stencil summary of a sample: bit 0 class 1, bit 1 type 7, bit 2 stencil bit 3, bit 3 type 3.
    uint4 fl = ((s4 >> 1u) & 4u) | select(uint4(0u), uint4(2u), (s4 & 7u) == 7u) | select(uint4(0u), uint4(1u), (s4 & 3u) == 1u) | select(uint4(0u), uint4(8u), (s4 & 7u) == 3u);
    uint4 fa = select(fl, uint4(45u), (s4 & 7u) == 7u);
    const uint flagsAny = simd_or(stopped ? 0u : (fl.x | fl.y | fl.z | fl.w));
    const uint flagsAll = simd_and(stopped ? 0xffffffffu : (fa.x & fa.y & fa.z & fa.w));
    if (stopped) farValid = -INFINITY;
    WAVE_FOLD(nearLz, cmin)
    WAVE_FOLD(farLz, cmax)
    WAVE_FOLD(farValid, cmax)

    if (tid == 32u) {
        atomic_store_explicit(&upper[0], as_type<uint>(nearLz), memory_order_relaxed);
        atomic_store_explicit(&upper[1], as_type<uint>(farLz), memory_order_relaxed);
        atomic_store_explicit(&upper[2], as_type<uint>(farValid), memory_order_relaxed);
        atomic_store_explicit(&upper[3], keyMin, memory_order_relaxed);
        atomic_store_explicit(&upper[4], keyMax, memory_order_relaxed);
        atomic_store_explicit(&upper[5], anyDepth ? 1u : 0u, memory_order_relaxed);
        atomic_store_explicit(&upper[6], flagsAny, memory_order_relaxed);
        atomic_store_explicit(&upper[7], flagsAll, memory_order_relaxed);
    }
    // The original leaves the group's texels and its mask bits to thread 0: stopped, nothing of them is written.
    if (tid == 0u) atomic_store_explicit(&upper[8], stopped ? 1u : 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_is_first() && waveMask != 0u && atomic_load_explicit(&upper[8], memory_order_relaxed) == 0u)
        _TEX(_T2uw, (vT + 192u) >> 5u).atomic_fetch_or(uint2(_gid.x >> 1u, _gid.y >> 1u), uint4(waveMask));
    if (tid == 0u && !stopped) {
        const float upNear = as_type<float>(atomic_load_explicit(&upper[0], memory_order_relaxed));
        const float upFar = as_type<float>(atomic_load_explicit(&upper[1], memory_order_relaxed));
        const float upFarValid = as_type<float>(atomic_load_explicit(&upper[2], memory_order_relaxed));
        const uint gMin = min(keyMin, atomic_load_explicit(&upper[3], memory_order_relaxed));
        const uint gMax = max(keyMax, atomic_load_explicit(&upper[4], memory_order_relaxed));
        const bool gAny = anyDepth || atomic_load_explicit(&upper[5], memory_order_relaxed) != 0u;
        const uint gFlagsAny = flagsAny | atomic_load_explicit(&upper[6], memory_order_relaxed);
        const uint gFlagsAll = flagsAll & atomic_load_explicit(&upper[7], memory_order_relaxed);
        const uint2 at = uint2(_gid.x, _gid.y);
        _TEX(_T2fw, (vT + 64u) >> 5u).write(float4(cmin(upNear, nearLz), cmax(upFar, farLz), 0.0f, 0.0f), at);
        _TEX(_T2fw, (vT + 224u) >> 5u).write(float4(gAny ? cmax(upFarValid, farValid) : ldf(View, 56u)), at);
        _TEX(_T2fw, (vT + 256u) >> 5u).write(float4(as_type<float>((gMax & 65535u) | (gMin << 16u))), at);
        // All 256 samples of type 7: summary 2; else what every sample has, and above it what any has.
        const uint summary = ((gFlagsAll & 32u) != 0u ? 2u : (gFlagsAll & 15u)) | (gFlagsAny << 4u);
        _TEX(_T2fw, (vT + 128u) >> 5u).write(float4(as_type<float>(summary)), at);
    }
}
