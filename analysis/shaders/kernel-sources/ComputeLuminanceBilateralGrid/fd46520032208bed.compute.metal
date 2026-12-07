// ComputeLuminanceBilateralGrid (fd46520032208bed), hand-written.
// One 8x8 thread group covers a 64x64 pixel tile of the scene colour. Each thread takes every
// eighth pixel of the tile (64 pixels), applies the lens tint and the optional overlay blend,
// turns the exposed luminance into a position on a 32-bin log scale and splats it, with linear
// weights, into its own 32-bin histogram in group memory. Then threads 0..31 each sum one bin
// over the 64 histograms and store (weighted log-luminance, weight) to a 3D grid texel.
// See ComputeLuminanceBilateralGrid.md for the interface and every decision.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// The console's multiply where a zero operand wins over an infinity or a NaN.
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 mulz(float3 a, float3 b) { return select(a * b, float3(0.0f), (a == 0.0f) | (b == 0.0f)); }
// The console's clamp to 0..1: a NaN becomes 0.
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }

// A constant buffer read as the translator's checked load reads it: a row past the view's
// length reads zero.
struct Cb {
    device uchar *p;
    uint words;
    uint u(uint i) const { return i < words ? reinterpret_cast<device uint *>(p)[i] : 0u; }
    float f(uint i) const { return as_type<float>(u(i)); }
    float3 f3(uint i) const { return float3(f(i), f(i + 1u), f(i + 2u)); }
    float4 row(uint r) const { return float4(f(r * 4u), f(r * 4u + 1u), f(r * 4u + 2u), f(r * 4u + 3u)); }
};
static inline Cb cbOf(constant _Buf *b) { return Cb{b->p, uint(b->meta) >> 2}; }

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // 64 histograms of 32 bins; each word is (sum of weight * 512 * t) << 16 | sum of weight * 512.
    threadgroup uint hist[64 * 32];

    const uint table = _ab.ud[5];
    _T2fs texParams = _TEX(_T2fs, table >> 5u);            // 5x1: tint rows at x=2,3; luminance range at x=4
    _T2fs texScene = _TEX(_T2fs, (table + 32u) >> 5u);
    _T2fs texOverlay = _TEX(_T2fs, (table + 64u) >> 5u);
    const Cb cb = cbOf(_BUF((table + 128u) >> 5u));
    const Cb cbExposure = cbOf(_BUF((_ab.ud[4] + 128u) >> 5u));
    const sampler smp = _ab.ss[0].s;

    const float4 c0 = cb.row(0), c1 = cb.row(1), c3 = cb.row(3);
    const float4 c5 = cb.row(5), c6 = cb.row(6), c7 = cb.row(7), c8 = cb.row(8), c9 = cb.row(9);
    const float4 c10 = cb.row(10), c11 = cb.row(11), c12 = cb.row(12), c13 = cb.row(13);
    const float c2w = cb.f(11u), c4x = cb.f(16u), c4w = cb.f(19u), tintFloor = cb.f(56u);
    const float2 invSize = float2(cb.f(60u), cb.f(61u));
    const uint2 size = uint2(cb.u(62u), cb.u(63u));
    const bool overlayOn = cb.u(0u) != 0u;
    const bool vignetteOn = cb.u(11u) != 0u;
    const float exposure = cbExposure.f(0u);

    const float3 pa = texParams.read(uint2(2u, 0u), 0u).xyz;
    const float3 pb = texParams.read(uint2(3u, 0u), 0u).xyz;
    const float4 range = texParams.read(uint2(4u, 0u), 0u);
    const float lumMin = range.y, lumMax = range.z;
    const float logMin = log2(1e-8f + lumMin);
    const float logMax = log2(1e-8f + lumMax);
    const float invLogRange = 1.0f / fmax(1e-8f, logMax - logMin);

    // Tint: two sets of three colours (a NaN or a value below the floor becomes the floor), the
    // middle one pulled toward the mean of the outer two. All constant over the dispatch.
    const float3 vA = fmax(float3(tintFloor), fma(float3(c8.z), float3(pa.x), c5.xyz));
    const float3 vB = fmax(float3(tintFloor), fma(float3(c8.w), float3(pa.y), c6.xyz));
    const float3 vC = fmax(float3(tintFloor), fma(float3(c9.x), float3(pa.z), c7.xyz));
    const float3 vM = fma(float3(c13.z), fma(vC + vA, float3(0.5f), -vB), vB);
    const float3 hA = fmax(float3(tintFloor), fma(float3(c12.w), float3(pb.x), c9.yzw));
    const float3 hB = fmax(float3(tintFloor), fma(float3(c13.x), float3(pb.y), c10.yzw));
    const float3 hC = fmax(float3(tintFloor), fma(float3(c13.y), float3(pb.z), c11.yzw));
    const float3 hM = fma(float3(c13.w), fma(hC + hA, float3(0.5f), -hB), hB);

    const uint2 lid = _lid.xy;
    const uint2 first = _gid.xy * 64u + lid;
    const uint mine = (lid.y + lid.x * 8u) * 32u;

    for (uint b = 0u; b < 32u; ++b) hist[mine + b] = 0u;

    for (uint iy = 0u; iy < 64u; iy += 8u) {
        const uint y = first.y + iy;
        if (!(size.y > y)) continue;
        const float fy = 0.5f + float(y);
        const float v = mulz(invSize.y, fy);
        const float dy = fma(invSize.y, fy, -c1.y);
        const float wLo = sat(c5.w + sat(mulz(c8.y, v)));
        const float wHi = sat(sat(mulz(c8.x, sat(fma(invSize.y, fy, -c6.w)))) - c7.w);
        const float3 tLo = fma(vM - vA, float3(wLo), vA);
        const float3 tHi = fma(vC - vM, float3(wHi), vM);
        const float3 tintV = fma(tHi - tLo, float3(v), tLo);

        for (uint ix = 0u; ix < 64u; ix += 8u) {
            const uint x = first.x + ix;
            if (!(size.x > x)) continue;
            const float fx = 0.5f + float(x);
            const float u = mulz(invSize.x, fx);
            const float gHi = sat(sat(mulz(c12.y, sat(fma(invSize.x, fx, -c11.x)))) - c12.x);
            const float gLo = sat(c10.x + sat(mulz(c12.z, u)));
            const float3 sLo = fma(hM - hA, float3(gLo), hA);
            const float3 sHi = fma(hC - hM, float3(gHi), hM);
            const float3 tintH = fma(sHi - sLo, float3(u), sLo);

            const float2 uv = float2(u, v);
            const float3 scene = texScene.sample(smp, uv, level(0.0f)).xyz;
            float3 col = mulz(mulz(tintV, scene), tintH);

            if (overlayOn) {
                float k = 0.0f;
                if (vignetteOn) {
                    const float dx = u - c1.x;
                    const float ax = mulz(c1.w, fma(c3.w, dy, mulz(c3.z, dx)));
                    const float ay = mulz(c1.z, fma(c3.y, dy, mulz(c3.x, dx)));
                    const float q = mulz(c4w, fma(ay, ay, fma(ax, ax, -c4x)));
                    const float d = (q == 0.0f) ? 0.0f : fmax(0.0f, q);
                    float e;
                    if (1.0f > d) {
                        e = 1.0f - exp2(-10.0f * d);
                    } else {
                        e = 0.99805f + ((0.0f < (-1.0f + d)) ? exp2(10.0f * (-2.0f + d)) : 0.0f);
                    }
                    k = mulz(c2w, e);
                }
                const float3 over = texOverlay.sample(smp, uv, level(0.0f)).xyz;
                const float blend = sat(fma(sat(k), c0.y, c0.x));
                col = fma(over - col, float3(blend), col);
            }

            const float3 lit = mulz(float3(exposure), col);
            const float lum = fma(0.0721f, lit.z, fma(0.2125f, lit.x, 0.7154f * lit.y));
            const float clamped = fmin(fmax(lumMin, lum), lumMax);
            const float t = mulz(invLogRange, log2(1e-8f + clamped) - logMin);
            const float t512 = 512.0f * t;
            const float pos = 31.0f * sat(t);
            const float fr = fract(pos);
            const float w1 = (fr >= 1.0f) ? 0.99999994f : fr;
            const float w0 = 1.0f - w1;
            const uint bin0 = min(uint(pos), 31u);
            const uint bin1 = min(bin0 + 1u, 31u);
            hist[mine + bin0] += (uint(mulz(t512, w0)) << 16u) | (uint(512.0f * w0) & 65535u);
            hist[mine + bin1] += (uint(mulz(t512, w1)) << 16u) | (uint(512.0f * w1) & 65535u);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bin = lid.y * 8u + lid.x;
    if (bin >= 32u) return;

    // The console's summation order over the 64 histograms, kept: the float sum depends on it.
    const float logRange = 1.0f / invLogRange;
    float sumLog = 0.0f, sumW = 0.0f;
    for (uint s = 0u; s < 8u; s += 2u) {
        for (uint j = 0u; j < 16u; ++j) {
            const uint rowIdx = s + (j < 8u ? j * 8u : (j - 8u) * 8u + 1u);
            const uint w = hist[rowIdx * 32u + bin];
            const float lo = float(w & 65535u);
            const float hi = float(w >> 16u);
            const float term = fma(mulz(0.001953125f * lo, logMin), invLogRange, 0.001953125f * hi);
            sumW = fma(0.001953125f, lo, sumW);
            sumLog = fma(term, logRange, sumLog);
        }
    }
    _TEX(_T3fw, (table + 96u) >> 5u).write(float4(sumLog, sumW, sumLog, sumLog), uint3(_gid.xy, bin));
}
