// InverseFFT_Y (811d22a5c9d794db), hand-written from its own translated source.
// One 256-thread group is one column of the 256x256 field InverseFFT_X left. The group runs a
// 256-point radix-2 transform down the column over three complex signals in group memory
// (seven ping-pong passes, the last pass straight out), keeps the real parts, flips the sign
// on odd (x + y) and writes them to two textures. See InverseFFT_Y.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
struct _AB {
    uint ud[8];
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
    threadgroup Bin col[2][256];
    threadgroup float2 twiddle[256];     // (sin(-2 pi j/256), cos(2 pi j/256)) as the passes compute them

    const uint ly = _lid.y;
    const uint x = _gid.x;
    const uint y = (_gid.y << 8u) + ly;
    const uint table = _ab.ud[4];
    _T2fs texHeightIn = _TEX(_T2fs, table >> 5u);
    _T2fs texDisplaceIn = _TEX(_T2fs, (table + 32u) >> 5u);
    _T2fw texHeightOut = _TEX(_T2fw, (table + 64u) >> 5u);
    _T2fw texDisplaceOut = _TEX(_T2fw, (table + 96u) >> 5u);

    const float4 d = texDisplaceIn.read(uint2(x, y), 0u);
    const float2 h = texHeightIn.read(uint2(x, y), 0u).xy;
    Bin b;
    b.re = float3(d.x, d.y, h.x);
    b.im = float3(d.z, d.w, h.y);
    col[0][ly] = b;

    // The pass twiddle for (j, m) is that of (j * 256 / m, 256) bit for bit: the angle is
    // fl(2 pi j) / m and a power-of-two factor commutes with the rounding. One table serves all passes.
    {
        const float a = (6.2831855f * float(ly)) * 0.00390625f;
        const float f = fma(a, 0.15915494f, -trunc(0.15915494f * a));
        twiddle[ly] = float2(sinTurns(-f), cosTurns(f));
    }

    uint src = 0u;
    for (uint pass = 0u; pass < 7u; ++pass) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = 2u << pass;
        const uint hbit = m >> 1u;
        uint i0 = ly & ~hbit & 255u;
        uint i1 = i0 + hbit;
        if (pass == 0u) {
            i0 = reverse_bits(i0) >> 24u;
            i1 = reverse_bits(i1) >> 24u;
        }
        const float2 w = twiddle[(ly & (m - 1u)) << (7u - pass)];
        const Bin A = col[src][i0];
        const Bin B = col[src][i1];
        Bin o;
        o.re = fma(B.im, w.x, fma(B.re, w.y, A.re));
        o.im = fma(B.im, w.y, fma(-B.re, w.x, A.im));
        col[src ^ 1u][ly] = o;
        src ^= 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Last pass (m = 256), positive-angle twiddle; only the real parts are wanted.
    const float f = 0.00390625f * float(ly);
    const float c = cosTurns(f);
    const float s = sinTurns(f);
    const float3 Hre = col[src][ly | 128u].re;
    const float3 Him = col[src][ly | 128u].im;
    const float3 Lre = col[src][ly & 127u].re;
    const float3 R = fma(-Him, s, fma(Hre, c, Lre));
    // Centred spectrum: (-1)^(x+y). The console's multiply turns a zero into +0 whatever the sign.
    const float sgn = ((x + y) & 1u) == 0u ? 1.0f : -1.0f;
    const float3 o = select(R * sgn, float3(0.0f), R == 0.0f);
    texDisplaceOut.write(float4(o.x, o.y, o.x, o.x), uint2(x, y));
    texHeightOut.write(float4(o.z), uint2(x, y));
}
