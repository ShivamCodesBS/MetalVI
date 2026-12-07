// InverseFFT_X (ddff4833d895caf0), hand-written.
// One 256-thread group is one row of a 256x256 ocean spectrum. Each thread advances its bin
// h0(k), h0(-k) by the dispersion phase to time t, forms three complex signals (the two
// choppy displacements and the height), and the group runs a 256-point radix-2 transform
// over the row in group memory: seven ping-pong passes, then the last pass straight to the
// two output textures. See InverseFFT_X.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
struct _AB {
    uint ud[8];
};

// The console's multiply where a zero operand wins over an infinity or a NaN.
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }

// A constant buffer read as the translator's checked load reads it: past the view's length, zero.
struct Cb {
    device uchar *p;
    uint words;
    uint u(uint i) const { return i < words ? reinterpret_cast<device uint *>(p)[i] : 0u; }
    float f(uint i) const { return as_type<float>(u(i)); }
};

// The console's sine and cosine of an angle given in turns (already reduced by its whole part).
static inline float sinTurns(float f)
{
    float r = (f == 0.0f) ? f : f - rint(f);
    return (fabs(r) == 0.5f) ? 0.0f : sin(r * 6.2831855f);
}
static inline float cosTurns(float f)
{
    float r = (f == 0.0f) ? f : f - rint(f);
    return (fabs(r) == 0.25f) ? 0.0f : cos(r * 6.2831855f);
}

struct Bin { float3 re; float3 im; };   // three complex signals

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup Bin row[2][256];
    threadgroup float2 twiddle[256];     // (sin(-2 pi j/256), cos(2 pi j/256)) as the passes compute them

    const uint lx = _lid.x;
    const uint x = (_gid.x << 8u) + lx;
    const uint y = _gid.y;
    const uint table = _ab.ud[4];
    _T2fs texSpectrum = _TEX(_T2fs, table >> 5u);
    _T2fw texDisplace = _TEX(_T2fw, (table + 32u) >> 5u);
    _T2fw texHeight = _TEX(_T2fw, (table + 64u) >> 5u);
    constant _Buf *cbv = _BUF((table + 96u) >> 5u);
    const Cb cb = Cb{cbv->p, uint(cbv->meta) >> 2};

    // Constants: row 0 = (time, cascade), rows 1..3 = per-cascade wave-number scale, amplitude, choppiness.
    const uint cascade = cb.u(1u);
    const uint col = cascade == 2u ? 2u : (cascade == 1u ? 1u : 0u);
    const float kScale = cb.f(4u + col);
    const float amp = cb.f(8u + col);
    const float chop = cb.f(12u + col);
    const float t = 0.001f * cb.f(0u);

    const float ky = mulz(kScale, -128.0f + float(y));
    const float kx = mulz(kScale, -128.0f + float(x));
    const float kLen = fmax(1e-6f, sqrt(fma(kx, kx, ky * ky)));
    const float phase = mulz(t, sqrt(9.81f * kLen));
    const float turns = fma(phase, 0.15915494f, -trunc(mulz(0.15915494f, phase)));
    const float sn = sinTurns(turns);
    const float cs = cosTurns(turns);

    const float2 h0 = texSpectrum.read(uint2(x, y), 0u).xy;
    const float2 hm = texSpectrum.read(uint2(256u - x, 256u - y), 0u).xy;

    // h = h0 e^{iwt} + conj(h0(-k)) e^{-iwt}
    const float h0ySn = mulz(h0.y, sn);
    const float hIm = fma(-hm.x, sn, fma(-hm.y, cs, fma(h0.y, cs, mulz(h0.x, sn))));
    const float hRe = fma(hm.x + h0.x, cs, fma(-hm.y, sn, -h0ySn));
    const float im = mulz(hIm, amp);
    const float re = mulz(hRe, amp);
    const float invK = 1.0f / kLen;
    const float dRe = mulz(mulz(im, -chop), invK);
    const float dIm = mulz(mulz(chop, re), invK);

    Bin b;
    b.re = float3(mulz(dRe, kx), mulz(dRe, ky), re);
    b.im = float3(mulz(dIm, kx), mulz(dIm, ky), im);
    row[0][lx] = b;

    // The pass twiddle for (j, m) is that of (j * 256 / m, 256) bit for bit: the angle is
    // fl(2 pi j) / m and a power-of-two factor commutes with the rounding. One table serves all passes.
    {
        const float a = (6.2831855f * float(lx)) * 0.00390625f;
        const float f = fma(a, 0.15915494f, -trunc(0.15915494f * a));
        twiddle[lx] = float2(sinTurns(-f), cosTurns(f));
    }

    uint src = 0u;
    for (uint pass = 0u; pass < 7u; ++pass) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = 2u << pass;
        const uint hbit = m >> 1u;
        uint i0 = lx & ~hbit & 255u;
        // equals (lx & (hbit-1)) + (lx & ~(m-1))
        uint i1 = i0 + hbit;
        if (pass == 0u) {
            i0 = reverse_bits(i0) >> 24u;
            i1 = reverse_bits(i1) >> 24u;
        }
        const float2 w = twiddle[(lx & (m - 1u)) << (7u - pass)];
        const Bin A = row[src][i0];
        const Bin B = row[src][i1];
        Bin o;
        o.re = fma(B.im, w.x, fma(B.re, w.y, A.re));
        o.im = fma(B.im, w.y, fma(-B.re, w.x, A.im));
        row[src ^ 1u][lx] = o;
        src ^= 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Last pass (m = 256), with the positive-angle twiddle, to the textures.
    const float f = 0.00390625f * float(lx);
    const float c = cosTurns(f);
    const float s = sinTurns(f);
    const Bin H = row[src][lx | 128u];
    const Bin L = row[src][lx & 127u];
    const float3 R = fma(-H.im, s, fma(H.re, c, L.re));
    const float3 I = fma(H.im, c, fma(H.re, s, L.im));
    texDisplace.write(float4(R.x, R.y, I.x, I.y), uint2(x, y));
    texHeight.write(float4(R.z, I.z, R.z, R.z), uint2(x, y));
}
