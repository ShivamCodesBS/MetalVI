// BloomDownsampleKarisWithOpticalMask (84cab312955c0693), hand-written.
// Half-resolution bloom downsample with luminance (Karis) weights and a tint mask that varies
// across the screen. A 16x16 group covers 14x14 output pixels plus a one-pixel border. Each
// thread takes two bilinear taps of the source (at its pixel's corner and at its centre),
// weights each by 1 / (1 + k * luminance) and leaves them in group memory; an interior thread
// then sums the 2x2 corner taps (weight 0.5) and the four 2x2 blocks of centre taps (0.125
// each), every block normalised by its weight sum. The mask is a product of a vertical and a
// horizontal three-colour gradient: it depends only on the row or only on the column, so
// row 1 of the group works both out for all 14 rows and columns.
// See BloomDownsampleKarisWithOpticalMask.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// The console's multiply where a zero operand wins over an infinity or a NaN.
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 mulz(float3 a, float3 b) { return select(a * b, float3(0.0f), (a == 0.0f) | (b == 0.0f)); }
static inline float3 mulz(float3 a, float b) { return mulz(a, float3(b)); }
// The console's clamp to 0..1: a NaN becomes 0.
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's max: of two zeros, the negative one only when both are.
static inline float3 maxz(float m, float3 a)
{
    const uint3 um = uint3(as_type<uint>(m)), ua = as_type<uint3>(a);
    return select(fmax(float3(m), a), as_type<float3>(um & ua), ((um | ua) & 0x7fffffffu) == 0u);
}

// A constant buffer read as the translator's checked load reads it: past the view's length, zero.
struct Cb {
    device uchar *p;
    uint words;
    uint u(uint i) const { return i < words ? reinterpret_cast<device uint *>(p)[i] : 0u; }
    float f(uint i) const { return as_type<float>(u(i)); }
    float4 row(uint r) const { return float4(f(r * 4u), f(r * 4u + 1u), f(r * 4u + 2u), f(r * 4u + 3u)); }
};
static inline Cb cbOf(constant _Buf *b) { return Cb{b->p, uint(b->meta) >> 2}; }

// A three-colour gradient along one axis: `lo` at 0, `mid` (bent by `bend` from the mean of the
// ends) and `hi` at 1, with the two blend ramps `rampLo` and `rampHi`, at position t.
static inline float3 gradient(float3 lo, float3 centre, float3 hi, float bend, float rampLo, float rampHi, float t)
{
    const float3 mid = fma(float3(bend), fma(hi + lo, float3(0.5f), -centre), centre);
    const float3 a = fma(mid - lo, float3(rampLo), lo);
    const float3 b = fma(hi - mid, float3(rampHi), mid);
    return fma(b - a, float3(t), a);
}

struct Tap { float4 centre; float4 corner; };   // rgb * weight, weight

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup Tap taps[272];

    const uint lx = _lid.x, ly = _lid.y;
    const uint table = _ab.ud[5];
    const uint px = _gid.x * 14u + lx - 1u;
    const uint py = _gid.y * 14u + ly - 1u;
    _T2fs texParams = _TEX(_T2fs, table >> 5u);
    _T2fs texSource = _TEX(_T2fs, (table + 32u) >> 5u);
    _T2fw texOut = _TEX(_T2fw, (table + 64u) >> 5u);
    const Cb cb = cbOf(_BUF((table + 128u) >> 5u));
    const float exposure = cbOf(_BUF((_ab.ud[4] + 128u) >> 5u)).f(0u);
    const sampler smp = _ab.ss[0].s;

    const float4 c1 = cb.row(1u);        // 1/width, 1/height of the output, -, Karis weight scale
    const float fx = float(int(px)), fy = float(int(py));
    const float2 uvCorner = float2(mulz(c1.x, fx), mulz(c1.y, fy));
    const float2 uvCentre = float2(mulz(c1.x, 0.5f + fx), mulz(c1.y, 0.5f + fy));
    const float3 sCentre = texSource.sample(smp, uvCentre, level(0.0f)).xyz;
    const float3 sCorner = texSource.sample(smp, uvCorner, level(0.0f)).xyz;
    {
        // The 0.7154 multiply needs no zero rule: the sign of a zero luminance is lost in k * l + 1.
        const float3 eCentre = mulz(sCentre, exposure), eCorner = mulz(sCorner, exposure);
        const float lCentre = fma(0.0721f, eCentre.z, fma(0.2125f, eCentre.x, 0.7154f * eCentre.y));
        const float lCorner = fma(0.0721f, eCorner.z, fma(0.2125f, eCorner.x, 0.7154f * eCorner.y));
        const float wCentre = 1.0f / fma(c1.w, lCentre, 1.0f);
        const float wCorner = 1.0f / fma(c1.w, lCorner, 1.0f);
        Tap t;
        t.centre = float4(mulz(sCentre, wCentre), wCentre);
        t.corner = float4(mulz(sCorner, wCorner), wCorner);
        taps[ly * 16u + lx] = t;
    }

    if (ly == 1u && lx - 1u < 14u) {
        // Thread (i, 1) works out the vertical gradient of row i and the horizontal one of column i.
        const float4 c2 = cb.row(2u), c3 = cb.row(3u), c4 = cb.row(4u), c5 = cb.row(5u), c6 = cb.row(6u),
                     c7 = cb.row(7u), c8 = cb.row(8u), c9 = cb.row(9u), c10 = cb.row(10u);
        const float floorV = cb.f(44u);
        const float3 p2 = texParams.read(uint2(2u, 0u), 0u).xyz;
        const float3 p3 = texParams.read(uint2(3u, 0u), 0u).xyz;
        const float u = uvCentre.x;
        const float v = mulz(c1.y, 0.5f + float(int(_gid.y * 14u + lx - 1u)));

        const float3 top = maxz(floorV, fma(float3(c5.z), float3(p2.x), c2.xyz));
        const float3 middle = maxz(floorV, fma(float3(c5.w), float3(p2.y), c3.xyz));
        const float3 bottom = maxz(floorV, fma(float3(c6.x), float3(p2.z), c4.xyz));
        const float rampTop = sat(c2.w + sat(mulz(c5.y, v)));
        const float rampBottom = sat(sat(mulz(c5.x, sat(v - c3.w))) - c4.w);
        taps[256u+lx].centre.xyz = gradient(top, middle, bottom, c10.z, rampTop, rampBottom, v);

        const float3 left = maxz(floorV, fma(float3(c9.w), float3(p3.x), c6.yzw));
        const float3 centre = maxz(floorV, fma(float3(c10.x), float3(p3.y), c7.yzw));
        const float3 right = maxz(floorV, fma(float3(c10.y), float3(p3.z), c8.yzw));
        const float rampLeft = sat(c7.x + sat(mulz(c9.z, u)));
        const float rampRight = sat(sat(mulz(c9.y, sat(u - c8.x))) - c9.x);
        taps[256u+lx].corner.xyz = gradient(left, centre, right, c10.w, rampLeft, rampRight, u);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lx == 0u || lx > 14u || ly == 0u || ly > 14u) return;

    const uint i = ly * 16u + lx;
    const float4 b00 = taps[i - 17u].centre, b10 = taps[i - 16u].centre, b20 = taps[i - 15u].centre;
    const float4 b01 = taps[i - 1u].centre, b11 = taps[i].centre, b21 = taps[i + 1u].centre;
    const float4 b02 = taps[i + 15u].centre, b12 = taps[i + 16u].centre, b22 = taps[i + 17u].centre;
    const float4 a = ((taps[i + 16u].corner + taps[i].corner) + taps[i + 1u].corner) + taps[i + 17u].corner;
    const float4 tl = ((b00 + b11) + b10) + b01;
    const float4 tr = ((b10 + b11) + b20) + b21;
    const float4 bl = ((b01 + b11) + b02) + b12;
    const float4 br = ((b21 + b11) + b12) + b22;

    const float3 inner = mulz(a.xyz, 1.0f / a.w) * 0.5f;
    float3 outer = mulz(tl.xyz, 1.0f / tl.w);
    outer = fma(tr.xyz, float3(1.0f / tr.w), outer);
    outer = fma(bl.xyz, float3(1.0f / bl.w), outer);
    outer = fma(br.xyz, float3(1.0f / br.w), outer);
    const float3 sum = fma(float3(0.125f), outer, inner);

    // Any channel infinite or NaN: black. Otherwise clamp to 0..65535 (a zero's sign is lost in
    // the multiply that follows, so a plain clamp serves).
    const bool finite = all((as_type<uint3>(sum) & 0x7f800000u) != 0x7f800000u);
    const float3 colour = finite ? fmin(fmax(sum, 0.0f), 65535.0f) : float3(0.0f);

    const float4 c0 = cb.row(0u);        // tint, alpha
    const float3 o = mulz(mulz(mulz(c0.xyz, colour), taps[256u+ly].centre.xyz), taps[256u+lx].corner.xyz);
    texOut.write(float4(o, c0.w), uint2(px, py));
}
