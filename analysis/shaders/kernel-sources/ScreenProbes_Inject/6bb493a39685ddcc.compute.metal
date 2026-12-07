// ScreenProbes_Inject (6bb493a39685ddcc), written by hand from the translator's output
// (kdump/translated.metal). Interface (main0, _rh/_sh/_AB, heap macros, texture typedefs) kept.
// One thread group = one probe: each thread first prepares two of the probe's 128 rays into group memory,
// then, after a barrier, gathers all rays into its own octahedral texel.
// See ScreenProbes_Inject.md for what it does and where it departs.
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
typedef depth2d<float, access::sample> _Td2fs;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- helpers ---------------------------------------------------------------------------------
// The console's multiply: a zero operand wins over infinity and NaN, and the zero is +0.
static inline float zm(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline uint fbits(float x) { return as_type<uint>(x); }
static inline float4 bits4(uint u) { return float4(as_type<float>(u)); }
// The console's min / max: of two zeros the negative one is the smaller.
static inline float cmin(float a, float b) { uint o = fbits(a) | fbits(b); return ((o & 0x7fffffffu) == 0u) ? as_type<float>(o) : fmin(a, b); }
static inline float cmax(float a, float b) { uint o = fbits(a) | fbits(b); return ((o & 0x7fffffffu) == 0u) ? as_type<float>(fbits(a) & fbits(b)) : fmax(a, b); }
// max(0, x) with +0 for either zero and for NaN.
static inline float max0(float x) { return (x > 0.0f) ? x : 0.0f; }
static inline float frac1(float x) { float f = fract(x); return (f >= 1.0f) ? 0.99999994f : f; }
static inline float half_lo(uint w) { return float(as_type<half>(ushort(w & 65535u))); }
static inline float half_hi(uint w) { return float(as_type<half>(ushort((w >> 16u) & 65535u))); }
// What a value is after a trip through a 16-bit float.
static inline float through_half(float x) { return float(half(x)); }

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

// Shared-exponent packing (9:9:9:5) of a colour clamped to [0, 65408], NaN to 0.
static inline float clamp_hdr(float v) { return fmin(fmax(v, 0.0f), 65408.0f); }
static inline uint pack_rgb9e5(float3 c) {
    float x = clamp_hdr(c.x), y = clamp_hdr(c.y), z = clamp_hdr(c.z);
    float m = fmax(fmax(fmax(1.5258789e-5f, x), y), z);
    uint e = 0x7f800000u & (125845504u + fbits(m));
    float ef = as_type<float>(e);
    return (fbits(ef + z) << 18u) | ((e << 4u) + 268435456u) | (fbits(ef + y) << 9u) | (511u & fbits(ef + x));
}
static inline float rgb9e5_scale(uint r) { return exp2(float(int((r >> 27u) - 24u))); }

// Octahedral square [-1,1]^2 to a unit direction (concentric mapping), as the console computes it.
// Everything in here is finite; the two multiplies that can give a zero keep the zero-wins form so the
// zero is +0 as in the original (the direction's bits go to group memory).
static inline float3 oct_dir(float u, float v, float au, float av, bool neg_x, bool neg_y) {
    // u, v: the two coordinates whose absolute values (au, av) fold the square; neg_x / neg_y: signs
    const float h = (1.0f - au) - av;
    const float rad = 1.0f - fabs(h);
    const bool radNot0 = (0.0f < rad) || (0.0f > rad);
    const float phi = radNot0 ? 0.7853982f * fma(av - au, 1.0f / rad, 1.0f) : 0.0f;
    const float cosT = fma(-rad, rad, 1.0f);
    const float turn0 = fma(phi, 0.15915494f, -trunc(0.15915494f * phi));
    const float turn = (turn0 == 0.0f) ? turn0 : (turn0 - rint(turn0));
    const float ang = turn * 6.2831855f;
    const float sinP = (fabs(turn) == 0.5f) ? 0.0f : sin(ang);
    const float cosP = (fabs(turn) == 0.25f) ? 0.0f : cos(ang);
    const float sinT = sqrt(fma(-rad, rad, 2.0f)) * rad;
    return float3(zm(neg_x ? -fabs(cosP) : fabs(cosP), sinT), zm(neg_y ? -fabs(sinP) : fabs(sinP), sinT),
                  (0.0f > h) ? -fabs(cosT) : fabs(cosT));
}

// The height stored for the cell of the cascaded grid under the probe (-1000: none). Depends on the
// probe only, so every ray of the group that asks gets the same answer. False: the translator's loop cap
// was hit (the original leaves the function there).
static inline bool cell_height(View cb, float3 P, float3 N, _Tbfr cells, _T2fs vis, sampler smp, _Tbfr heights, thread float &out) {
    float cx = ldf(cb, 1200u) + zm(ldf(cb, 1212u), P.x);
    float cy = ldf(cb, 1204u) + zm(ldf(cb, 1212u), P.y);
    float cz = ldf(cb, 1208u) + zm(ldf(cb, 1292u), P.z);
    uint c = 0u, turns = 0u;
    for (;;) {
        const bool inside = (fabs(cx) <= 1.0f) && (fabs(cy) <= 1.0f) && (fabs(cz) <= 1.0f);
        if (inside || !((ld(cb, 1836u) + 4294967295u) > c)) break;
        ++c;
        const uint o = 1200u + (c << 4u);
        const float s = ldf(cb, o + 12u);
        cx = ldf(cb, o) + zm(s, P.x);
        cy = ldf(cb, o + 4u) + zm(s, P.y);
        cz = ldf(cb, o + 8u) + zm(ldf(cb, 1292u + (c << 4u)), P.z);
        if (++turns >= 4096u) return false;
    }
    out = -1000.0f;
    const float far = fmax(fmax(fabs(cx), fabs(cy)), fabs(cz));
    const uint cc = uint(float(c));
    if ((((ld(cb, 1836u) + 4294967295u) == cc) ? far : 0.0f) >= 1.0f) return true;   // outside the last cascade

    const uint dimA = ld(cb, 1032u), dimB = ld(cb, 1036u);
    const float fA = float(dimA), fB = float(dimB);
    const uint gx = uint(int(floor(-0.5f + zm(0.5f + zm(0.5f, cx), fA))));
    const uint gz = uint(int(floor(-0.5f + zm(0.5f + zm(0.5f, cz), fB))));
    const uint gy = uint(int(floor(-0.5f + zm(0.5f + zm(0.5f, cy), fA))));
    float best = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        const uint iz = (i & 1u) + gz, ix = (i >> 2u) + gx, iy = ((i >> 1u) & 1u) + gy;
        if (int((iz | ix) | iy) < 0) continue;
        const uint limA = ld(cb, 1420u), limB = ld(cb, 1424u);
        if ((int(limA) <= int(ix)) || (int(limA) <= int(iy)) || (int(limB) <= int(iz))) continue;
        const uint cell = fbits(cells.read(((dimB * iy + iz) + (dimB * ix) * dimA) + ((dimA * cc) * dimA) * dimB).x);
        const uint top = cell >> 29u;
        float w = 0.0f;
        uint hidx = 0u;
        if (!(cell == 4294967295u || (top & 1u) == 1u)) {
            const float invA = 1.0f / fA;
            const uint tag = ((top & 4u) == 0u) ? ((cell >> 17u) & 4095u) : 8189u;
            const uint co = cc << 4u;
            const float4 org = float4(ldf(cb, co + 1040u), ldf(cb, co + 1044u), ldf(cb, co + 1048u), ldf(cb, co + 1052u));
            const float ux = zm(0.5f + float(ix), invA), uy = zm(0.5f + float(iy), invA);
            const float sz = ldf(cb, co + 1132u);
            const float uz = zm(0.5f + float(iz), 1.0f / fB);
            const float dx = (org.x + zm(org.w, -1.0f + (ux + ux))) - P.x;
            const float dy = (org.y + zm(org.w, -1.0f + (uy + uy))) - P.y;
            const float dz = (org.z + zm(sz, -1.0f + (uz + uz))) - P.z;
            const float d2 = dz * dz + (dy * dy + dx * dx);
            const float len = sqrt(d2), rl = rsqrt(d2), il = 1.0f / len;
            // the direction from the cell to the probe, in the cell's octahedral visibility tile
            const float nz = zm(dz, il), nx = 0.0f - zm(dx, il), ny = 0.0f - zm(dy, il);
            const float ax = fabs(nx), ay = fabs(ny);
            const float r = zm(fmin(ax, ay), 1.0f / (5.421011e-20f + fmax(ax, ay)));
            const float poly = zm(r, 0.63622653f + zm(r, 0.0061572017f + zm(r, -0.24733374f + zm(r, 0.08817707f + zm(r, 0.041903883f - zm(0.025139097f, r))))));
            const float s = sqrt(1.0f - fabs(0.0f - nz));
            const float at = (ax < ay) ? (0.99999595f - poly) : (4.0675855e-6f + poly);
            const float v0 = zm(s, at), u0 = s - v0;
            const bool up = -0.0f < nz;
            const float ou = as_type<float>(fbits(up ? (1.0f - v0) : u0) ^ (fbits(nx) & 0x80000000u));
            const float ov = as_type<float>(fbits(up ? (1.0f - u0) : v0) ^ (fbits(ny) & 0x80000000u));
            const float2 inv = float2(ldf(cb, 1360u), ldf(cb, 1364u));
            const uint tile = ld(cb, 1416u);
            const float ft = float(tile);
            const float tu = zm(ft, 0.5f + zm(ou, 0.5f)), tv = zm(ft, 0.5f + zm(ov, 0.5f));
            const float4 g = vis.gather(smp, float2(zm(inv.x, float((tile + 2u) * (cell & 127u) + 1u) + tu),
                                                    zm(inv.y, float((tile + 2u) * ((cell >> 7u) & 1023u) + 1u) + tv)), int2(0), component::x);
            const float fx = frac1(-0.5f + tu), fy = frac1(-0.5f + tv);
            const float sx_ = (len <= max0(g.x)) ? 1.0f : 0.0f, sw_ = (len <= max0(g.w)) ? 1.0f : 0.0f;
            const float sz_ = (len <= max0(g.z)) ? 1.0f : 0.0f, sy_ = (len <= max0(g.y)) ? 1.0f : 0.0f;
            const float a1 = sw_ + zm(fx, sz_ - sw_);
            const float ndl = zm(N.z, zm(dz, rl)) + (zm(N.y, zm(dy, rl)) + zm(N.x, zm(dx, rl)));
            const float seen = a1 + zm(fy, (sx_ + zm(sy_ - sx_, fx)) - a1);
            const float w0 = (tag != 0u && tag != 8189u) ? 0.0f : zm(max0(ndl), max0(seen));
            w = (0.2f > w0) ? zm(w0, zm(24.999998f, w0 * w0)) : w0;
            hidx = cell & 131071u;
        }
        if (!(w <= best)) {
            best = w;
            out = half_lo(fbits(heights.read(hidx).x));
        }
    }
    return true;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // Group memory. The original keeps everything in one array of atomics (counters at 0..4, directions
    // at 5 + 3 ray, colours at 389 + 2 ray as four 16-bit floats); here the per-ray records, each stored
    // by one thread before the barrier and read after it, are plain floats already widened from 16 bits.
    threadgroup atomic_uint tally[5];                      // 0 max, 1 and 2 sums, 3 rays, 4 the probe's counter
    threadgroup float rayDir[128 * 3];
    threadgroup float rayCol[128 * 4];                     // r, g, b, distance

    const uint tA = _ab.ud[4], tB = _ab.ud[5];
#define SLOT_A(off) ((tA + (off)) >> 5u)
#define SLOT_B(off) ((tB + (off)) >> 5u)
    const uint probe = _gid.x;
    const View probes = view(_BUF(SLOT_B(288u)));
    const uint w0 = ld(probes, probe * 12u);
    const float depth = ldf(probes, probe * 12u + 4u);
    const uint w2 = ld(probes, probe * 12u + 8u);
    if (depth < 0.0f) return;

    const uint lane = (_lid.y << 3u) + _lid.x;
    const bool lane0 = lane == 0u;
    const uint flags = w0 >> 26u;
    const bool bit0 = (flags & 1u) == 1u;

    // ---- the probe: normal (never a zero component), tangent frame, view-space position
    const float rx = -1.0f + 0.007843138f * float(w2 & 255u);
    const float ry = -1.0f + 0.007843138f * float((w2 >> 8u) & 255u);
    const float rz = -1.0f + 0.007843138f * float((w2 >> 16u) & 255u);
    const float rs = rsqrt(rz * rz + (ry * ry + rx * rx));
    const float3 N = float3(rx * rs, ry * rs, rs * rz);
    const float sgn = (0.0f <= N.z) ? 1.0f : -1.0f;
    const float fa = 1.0f / (N.z + sgn);
    const float fsx = N.x * sgn, ft = fa * N.y, fu = N.x * ft;
    const float3 tanX = float3(-1.0f + fsx * (N.x * fa), fu * sgn, fsx);
    const float3 tanY = float3(fu, N.y * ft - sgn, N.y);

    const View cbView = view(_BUF(SLOT_B(256u)));
    const float iw = ldf(cbView, 76u), ih = ldf(cbView, 80u);
    const float ndcx = -1.0f + zm(0.5f + float(w0 & 8191u), iw + iw);
    const float ndcy = 1.0f - zm(0.5f + float((w0 >> 13u) & 8191u), ih + ih);
    const float3 P = float3(zm(depth, ldf(cbView, 24u) + (zm(ldf(cbView, 20u), ndcy) + zm(ldf(cbView, 16u), ndcx))),
                            zm(depth, ldf(cbView, 36u) + (zm(ldf(cbView, 32u), ndcy) + zm(ldf(cbView, 28u), ndcx))),
                            zm(depth, ldf(cbView, 48u) + (zm(ldf(cbView, 44u), ndcy) + zm(ldf(cbView, 40u), ndcx))));

    if (lane0) {
        const uint carried = fbits(_TEX(_Tbfr, SLOT_B(192u)).read(probe).x);
        atomic_store_explicit(&tally[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&tally[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&tally[3], 0u, memory_order_relaxed);
        atomic_store_explicit(&tally[4], carried, memory_order_relaxed);
        atomic_store_explicit(&tally[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // ---- two rays a thread: ray `lane` and ray `lane + 64`
    const View cbWorld = view(_BUF(SLOT_A(896u)));
    const View cbPassB = view(_BUF(SLOT_B(544u)));
    const sampler smp0 = _ab.ss[0].s, smp1 = _ab.ss[1].s;
    float topMax = 0.0f, shadeSum = 0.0f, litSum = 0.0f;
    uint rays = 0u;
    bool haveHeight = false;
    float cellH = -1000.0f;
    for (uint r = lane; r < 128u; r += 64u) {
        const uint ri = (probe << 7u) + r;
        const uint d = fbits(_TEX(_Tbfr, SLOT_A(224u)).read(ri).x);
        if (int(d) < 0) continue;
        ++rays;
        const float ou = fma(0.00024417043f, float(d & 8191u), -1.0f), ov = fma(0.00024417043f, float((d >> 13u) & 8191u), -1.0f);
        const float3 dir = oct_dir(ou, ov, fabs(ou), fabs(ov), 0.0f > ou, 0.0f > ov);
        const uint rgb = fbits(_TEX(_Tbfr, SLOT_B(128u)).read(ri).x);
        const float hd = _TEX(_Tbfr, SLOT_B(160u)).read(ri).x;
        const float e = rgb9e5_scale(rgb);
        float3 col = float3(zm(float(rgb & 511u), e), zm(float((rgb >> 9u) & 511u), e), zm(float((rgb >> 18u) & 511u), e));
        if (r > 119u && bit0) {
            const float k = sat(zm(10.0f, -0.1f + hd));
            col = float3(zm(k, col.x), zm(k, col.y), zm(k, col.z));
        }

        const _Tbfr hits = _TEX(_Tbfr, SLOT_B(96u));
        const uint h2 = fbits(hits.read(2u + ri * 3u).x), h1 = fbits(hits.read(1u + ri * 3u).x), h0 = fbits(hits.read(ri * 3u).x);
        const bool hit = (int(h2) < 0) && ((h1 & 1023u) != 1023u);   // a surface with a material
        float occ = 0.0f, height = -1000.0f;
        if (hit) {
            const uint kind = w2 >> 24u;
            if (!((kind & 3u) == 1u || (kind & 7u) == 2u)) {
                const uint inst = h1 >> 17u;
                const uint first = ((h2 & 0x20000000u) == 0u) ? ld(view(_BUF(SLOT_B(224u))), inst * 64u + 52u)
                                                               : ld(view(_BUF(SLOT_B(32u))), inst * 64u + 52u);
                const View mats = view(_BUF(SLOT_A(608u)));
                const uint mo = (16383u & (first + (h1 & 1023u))) * 116u;
                const uint m0 = ld(mats, mo);
                const bool one = (m0 & 3u) == 1u, two = (m0 & 7u) == 2u;
                if (one || two) {
                    const uint m88 = ld(mats, mo + 88u);
                    const float e2 = rgb9e5_scale(m88);
                    const float c0 = zm(zm((m88 & 1u) == 1u ? -1.0f : 1.0f, float(510u & m88)), e2);
                    const float c1 = zm(zm(((m88 >> 9u) & 1u) == 1u ? -1.0f : 1.0f, float(510u & (m88 >> 9u))), e2);
                    const float c2 = zm(zm(((m88 >> 18u) & 1u) == 1u ? -1.0f : 1.0f, float(510u & (m88 >> 18u))), e2);
                    const float reach = two ? 2.0f : 1.0f;
                    const float size = zm(ldf(cbView, 72u), zm(ldf(cbPassB, 5u * 16u + 4u), sqrt(fma(c2, c2, fma(c1, c1, c0 * c0)))));
                    const float hx = fma(hd, dir.x, P.x), hy = fma(hd, dir.y, P.y), hz = fma(hd, dir.z, P.z);
                    const float nearK = sat(zm(zm(32.0f, zm(size, rsqrt(fma(hz, hz, fma(hx, hx, hy * hy))) * 0.5f)), ldf(cbView, 76u)));
                    occ = zm(sat(zm(zm(-2.0f, 1.0f / reach), hd - reach)), nearK);
                }
            }
            const uint hi = h0 >> 27u;
            if (hi != 31u) height = half_lo(ld(view(_BUF(SLOT_A(672u))), hi * 4u));
        } else if (0.0f > dir.z) {
            if (!haveHeight) {
                if (!cell_height(cbWorld, P, N, _TEX(_Tbfr, SLOT_A(1600u)), _TEX(_T2fs, SLOT_A(1824u)), smp0, _TEX(_Tbfr, SLOT_B(64u)), cellH)) return;
                haveHeight = true;
            }
            height = cellH;
        }

        // the ray's record for the gather: colour and distance through 16-bit floats, the direction as is
        rayCol[r * 4u] = through_half(fmin(65504.0f, col.x));
        rayCol[r * 4u + 1u] = through_half(fmin(65504.0f, col.y));
        rayCol[r * 4u + 2u] = through_half(fmin(65504.0f, col.z));
        rayCol[r * 4u + 3u] = through_half(hd);
        rayDir[r * 3u] = dir.x;
        rayDir[r * 3u + 1u] = dir.y;
        rayDir[r * 3u + 2u] = dir.z;

        if (r >= 32u) continue;
        if (0.0f < occ) atomic_fetch_add_explicit(&tally[4], uint(zm(255.0f, occ)), memory_order_relaxed);

        // ---- rays 0..31 only: light the stretch of the ray above the height
        float base;
        if ((flags & 2u) == 0u) {
            if (!(((-1000.0f < height) || (-1000.0f > height)) && (0.0f > dir.z))) continue;
            base = height;
        } else {
            base = P.z - ldf(cbPassB, 12u * 16u + 8u);
        }
        const float4 r12 = row(cbPassB, 12u);
        const float dh = max0((P.z - base) - r12.z);
        const float t = fmax(0.0001f, zm(1.0f / fabs(dir.z), dh));
        if (!(t < hd)) continue;

        const float3 q = float3(fma(t, dir.x, P.x), fma(t, dir.y, P.y), fma(t, dir.z, P.z));
        const View cbPassC = view(_BUF(SLOT_B(576u)));
        const View cbMap = view(_BUF(SLOT_A(992u)));
        const View cbFrame = view(_BUF(SLOT_A(3936u)));
        const float g = ldf(cbPassC, 29u * 16u + 12u);
        const float g2 = g * g;
        // phase: (1 + g^2 - 2 g cos)^(-3/2) by the bit trick, times (1 - g^2)
        const float ph = fma(g, -(fma(ldf(cbWorld, 244u), -dir.z, fma(ldf(cbWorld, 236u), dir.x, zm(ldf(cbWorld, 240u), dir.y))) * 2.0f), 1.0f + g2);
        const float ph3 = zm(ph * ph, ph);
        const float isq = as_type<float>(1597463007u - uint(int(fbits(ph3)) >> 1u));
        const float mapLo = ldf(cbMap, 836u);
        const float mapInv = 1.0f / (ldf(cbMap, 844u) - mapLo);
        const float cv = zm((q.y - ldf(cbMap, 840u)) - r12.y, mapInv);
        const float cu = zm((q.x - mapLo) - r12.x, mapInv);
        float dens = 0.0f;
        if (cv == sat(cv) && cu == sat(cu))
            dens = sat(zm(ldf(cbFrame, 118u * 16u), _TEX(_T2fs, SLOT_A(2976u)).sample(smp1, float2(cu, cv), level(0.0f)).z));

        // cloud shadow
        const View cbSun = view(_BUF(SLOT_B(512u)));
        const float4 r33 = row(cbSun, 33u), r34 = row(cbSun, 34u), r35 = row(cbSun, 35u);
        const float su = r33.w + fma(r33.z, q.z, fma(r33.y, q.y, zm(r33.x, q.x)));
        const float sv = r34.w + fma(r34.z, q.z, fma(r34.y, q.y, zm(r34.x, q.x)));
        const float sw = r35.w + fma(r35.z, q.z, fma(r35.y, q.y, zm(r35.x, q.x)));
        const float eu = fabs(fma(su, 2.0f, -1.0f)), ev = fabs(fma(sv, 2.0f, -1.0f));
        float3 cl = float3(0.0f);
        float fade = 1.0f;
        if (!((eu > 1.0f) || (ev > 1.0f))) {
            cl = _TEX(_T2fs, SLOT_A(2848u)).sample(smp1, float2(su, sv), level(1.0f)).xyz;
            fade = sat(zm(10.0f, -0.9f + fmax(eu, ev)));
        }
        const float thick = max0(fma(cl.y, sw, -cl.x));
        const float ex = sat(exp2(zm(-1.442695f, cmin(cl.z, thick))) + ldf(cbWorld, 584u));
        const float sun0 = fma(ldf(cbWorld, 580u) - ex, fade, ex);
        float sun = sun0;
        if (0.0f < sun0) {
            float lit = 0.0f;
            if (ld(cbSun, 3u * 16u + 12u) != 0u) {
                // cascaded shadow map: the first cascade whose footprint holds the point
                const float4 r0 = row(cbSun, 0u), r1 = row(cbSun, 1u), r2 = row(cbSun, 2u);
                const float lim = 0.5f - ldf(cbSun, 4u * 16u + 8u);
                const float3 l = float3(fma(r2.x, q.z, fma(r1.x, q.y, zm(r0.x, q.x))), fma(r2.y, q.z, fma(r1.y, q.y, zm(r0.y, q.x))),
                                        fma(r2.z, q.z, fma(r1.z, q.y, zm(r0.z, q.x))));
                const float3 c0 = fma(row(cbSun, 9u).xyz, l, row(cbSun, 13u).xyz);
                const float3 c1 = fma(row(cbSun, 10u).xyz, l, row(cbSun, 14u).xyz);
                const float3 c2 = fma(row(cbSun, 11u).xyz, l, row(cbSun, 15u).xyz);
                const float3 c3 = fma(row(cbSun, 12u).xyz, l, row(cbSun, 16u).xyz);
                uint mask = 8u;
                if (lim > fmax(fabs(c0.x), fabs(c0.y))) mask = (ld(cbMap, 1324u) == 1065353216u) ? 9u : 8u;
                if (lim > fmax(fabs(c1.x), fabs(c1.y))) mask |= 2u;
                if (lim > fmax(fabs(c2.x), fabs(c2.y))) mask |= 4u;
                const uint ci = ctz(mask);
                const float3 c = (ci == 3u) ? c3 : ((ci == 2u) ? c2 : ((ci == 1u) ? c1 : c0));
                const float4 r17 = row(cbSun, 17u), r18 = row(cbSun, 18u), r19 = row(cbSun, 19u);
                const float sc = r18[ci], of = r17[ci], bi = r19[ci];
                const float b = fma(zm(sat(ldf(view(_BUF(SLOT_B(0u))), 280u) + 1.0f), 1.0f / ldf(cbSun, 21u * 16u)), sc, of);
                lit = _TEX(_Td2fs, SLOT_A(1920u)).sample_compare(_ab.ss[2].s, float2(0.5f + c.x, zm(0.25f, (0.5f + float(int(ci))) + c.y)),
                                                                 fma(-0.5f, cmin(b, bi), c.z - of), level(0));
            }
            sun = zm(lit, sun0);
        }
        shadeSum = dens + shadeSum;
        litSum = fma(zm(zm(1.0f - g2, isq), dens), sun, litSum);
        topMax = cmax(topMax, ldf(cbFrame, 172u * 16u + 12u) - dh);
    }

    if (rays != 0u) atomic_fetch_add_explicit(&tally[3], rays, memory_order_relaxed);
    atomic_fetch_add_explicit(&tally[2], uint(zm(255.0f, litSum)), memory_order_relaxed);
    atomic_fetch_add_explicit(&tally[1], uint(zm(255.0f, shadeSum)), memory_order_relaxed);
    atomic_fetch_max_explicit(&tally[0], uint(zm(255.0f, topMax)), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // ---- gather: every ray into this thread's texel
    const uint nRays = atomic_load_explicit(&tally[3], memory_order_relaxed);
    float outD = 0.0f;
    float3 outC = float3(0.0f), prb = float3(0.0f);
    if (nRays != 0u) {
        const uint n = bit0 ? (4294967288u + nRays) : nRays;   // the last eight are the probe's own
        float4 nearest = float4(0.0f), sum = float4(0.0f);     // r, g, b, distance
        float sumW = 0.0f;
        if (n != 0u) {
            const float ox = fma(0.25f, 0.5f + float(_lid.x), -1.0f), oy = fma(0.25f, 0.5f + float(_lid.y), -1.0f);
            const float qa = (oy + ox) * 0.5f, qb = (ox - oy) * 0.5f;
            const float3 l = oct_dir(qa, qb, fabs(qa), fabs(qb), 0.0f > qa, 0.0f > qb);
            const float3 D = float3(fma(N.x, l.z, fma(tanY.x, l.y, zm(tanX.x, l.x))), fma(N.y, l.z, fma(tanY.y, l.y, zm(tanX.y, l.x))),
                                    fma(N.z, l.z, fma(tanY.z, l.y, zm(tanX.z, l.x))));
            float best = 0.0f;
            for (uint i = 0u;;) {
                const float3 rd = float3(rayDir[i * 3u], rayDir[i * 3u + 1u], rayDir[i * 3u + 2u]);
                const float4 rc = float4(rayCol[i * 4u], rayCol[i * 4u + 1u], rayCol[i * 4u + 2u], rayCol[i * 4u + 3u]);
                const float dt = sat(fma(D.z, rd.z, fma(rd.x, D.x, zm(rd.y, D.y))));
                const bool closer = dt > best;
                best = cmax(dt, best);
                const float wt = sat(zm(64.0f, -0.984375f + dt));
                nearest = closer ? rc : nearest;
                sum = fma(rc, float4(wt), sum);
                sumW = wt + sumW;
                ++i;
                if (i == n || i >= 4096u) break;
            }
        }
        if (lane0 && bit0) {
            // the probe's own radiance: its last eight rays, averaged in tone-mapped weight
            const float pre = ldf(view(_BUF(SLOT_A(736u))), 0u);
            const float k = zm(0.01f, _TEX(_T2fs, SLOT_A(2560u)).read(uint2(0u), 0u).x);
            float tsum = 0.0f;
            float3 acc = float3(0.0f);
            for (uint j = 0u; j < 8u; ++j) {
                const uint i = 120u + j;
                const float3 c = float3(rayCol[i * 4u], rayCol[i * 4u + 1u], rayCol[i * 4u + 2u]);
                const float tone = 1.0f / (1.0f + zm(zm(0.0721f, zm(pre, c.z)) + (zm(0.7154f, zm(pre, c.y)) + zm(0.2125f, zm(pre, c.x))), k));
                const float3 tc = float3(zm(c.x, tone), zm(c.y, tone), zm(c.z, tone));
                tsum = (j == 0u) ? tone : (tsum + tone);
                acc = (j == 0u) ? tc : (acc + tc);
            }
            const float inv = 1.0f / tsum;
            prb = (0.0f < tsum) ? float3(zm(acc.x, inv), zm(acc.y, inv), zm(acc.z, inv)) : acc;
        }
        const bool has = 0.0f < sumW;
        const float f = 1.0f / sumW;
        outD = has ? zm(sum.w, f) : nearest.w;
        outC = has ? float3(zm(sum.x, f), zm(sum.y, f), zm(sum.z, f)) : nearest.xyz;
    }

    const uint2 atlas = uint2(((probe << 3u) & 2040u) + _lid.x, ((probe >> 5u) & 134217720u) + _lid.y);
    const float carried = float(atomic_load_explicit(&tally[4], memory_order_relaxed));
    if (ld(view(_BUF(SLOT_B(576u))), 2u * 16u + 12u) == 0u) _TEX(_T2fw, SLOT_B(448u)).write(float4(outC, 0.0f), atlas);
    else                                                    _TEX(_T2fw, SLOT_B(480u)).write(bits4(pack_rgb9e5(outC)), atlas);
    _TEX(_T2fw, SLOT_B(416u)).write(float4(outD, 0.0f, 0.0f, 0.0f), atlas);
    if (!lane0) return;

    // ---- once a probe (thread 0)
    const float span = ldf(view(_BUF(SLOT_A(3936u))), 172u * 16u + 12u);
    _TEX(_Tbfw, SLOT_B(352u)).write(float4(as_type<float>(uint(zm(0.03125f, carried))), 0.0f, 0.0f, 0.0f), probe);
    const uint qLit = uint(zm(31.0f, sat(zm(0.00012254903f, float(atomic_load_explicit(&tally[2], memory_order_relaxed))))));
    const uint qTop = uint(zm(63.0f, sat(1.0f - zm(zm(0.003921569f, float(atomic_load_explicit(&tally[0], memory_order_relaxed))), 1.0f / span))));
    const uint qShade = uint(zm(31.0f, sat(zm(0.00012254903f, float(atomic_load_explicit(&tally[1], memory_order_relaxed))))));
    _TEX(_Tbfw, SLOT_B(384u)).write(bits4(pack_rgb9e5(prb)), probe);
    _TEX(_Tbfw, SLOT_B(320u)).write(bits4(((qLit << 6u) | qTop) | (qShade << 11u)), probe);
}
