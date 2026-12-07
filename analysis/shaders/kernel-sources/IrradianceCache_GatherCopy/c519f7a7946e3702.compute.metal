// IrradianceCache_GatherCopy (c519f7a7946e3702), hand-written.
// One 64-thread group moves one probe of the irradiance cache's gather data from one probe slot
// to another: the probe's 64 six-byte hit records, its three per-probe words, and its 8x8 tile of
// the ray-length atlas (rebuilding the destination tile's one-texel octahedral border).
// Work list entry gid.x = (destination probe, source probe). See IrradianceCache_GatherCopy.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint table = _ab.ud[5];
    const uint slot = table >> 5u;      // table + 32 k  ->  slot + k (table is a multiple of 32)
    // Work list (typed RG32): x = destination probe, y = source probe; a tile is (p & 127, p >> 7).
    const uint2 entry = as_type<uint2>(_TEX(_Tbfr, slot).read(_gid.x).xy);
    const uint dst = entry.x;
    const uint src = entry.y;
    const uint lx = _lid.x;

    // Hit records: 64 texels x 6 bytes = 384 elements of the typed R8 buffers.
    {
        constant _Tex<_Tbfr> *inV = reinterpret_cast<constant _Tex<_Tbfr> *>(_rh + ulong((table + 64u) >> 5u) * 24ul);
        constant _Tex<_Tbfw> *outV = reinterpret_cast<constant _Tex<_Tbfw> *>(_rh + ulong((table + 224u) >> 5u) * 24ul);
        _Tbfr recIn = inV->t;
        _Tbfw recOut = outV->t;
        const uint from = (src << 6u) * 6u;
        const uint to = (dst << 6u) * 6u;
        // Fast path: both views are one byte an element, start at their first byte (the entry's
        // length in bytes equals the view's width), are dword aligned, and hold the whole record
        // range. Then a typed copy of the bytes is a copy of the dwords. Otherwise, the typed path.
        const uint inLen = uint(inV->meta), outLen = uint(outV->meta);
        const bool fast = inLen == recIn.get_width() && outLen == recOut.get_width()
            && uint(inV->meta >> 32u) == 0x80000000u && uint(outV->meta >> 32u) == 0x80000000u
            && ((inV->va | outV->va) & 3ul) == 0ul
            && from <= inLen && inLen - from >= 384u && to <= outLen && outLen - to >= 384u;
        if (fast) {
            device const uint *s = reinterpret_cast<device const uint *>(inV->va + from);
            device uint *d = reinterpret_cast<device uint *>(outV->va + to);
            d[lx] = s[lx];
            if (lx < 32u) d[64u + lx] = s[64u + lx];
        } else {
            for (uint k = 0u; k < 6u; ++k) {
                const uint e = lx + 64u * k;
                const float v = recIn.read(from + e).x;
                recOut.write(float4(v), to + e);
            }
        }
    }

    // Per-probe words, thread 0: slot 1 -> slot 8, slot 4 -> slot 6, slot 3 -> slot 9.
    if (lx == 0u) {
        const float a = _TEX(_Tbfr, (table + 32u) >> 5u).read(src).x;
        const float b = _TEX(_Tbfr, (table + 128u) >> 5u).read(src).x;
        const float c = _TEX(_Tbfr, (table + 96u) >> 5u).read(src).x;
        _TEX(_Tbfw, (table + 256u) >> 5u).write(float4(a), dst);
        _TEX(_Tbfw, (table + 192u) >> 5u).write(float4(b), dst);
        _TEX(_Tbfw, (table + 288u) >> 5u).write(float4(c), dst);
    }

    // Ray-length tile: interior texel (lx & 7, lx >> 3), then threads 0..35 one border texel each
    // (an edge texel goes reversed to the border beside it, a corner texel to the far corner),
    // re-reading its interior source texel.
    _T2fs texIn = _TEX(_T2fs, (table + 160u) >> 5u);
    _T2fw texOut = _TEX(_T2fw, (table + 320u) >> 5u);
    const uint2 src0 = uint2(src & 127u, src >> 7u) * 10u + 1u;   // first interior texel
    const uint2 dst0 = uint2(dst & 127u, dst >> 7u) * 10u;        // border corner
    const uint2 p = uint2(lx & 7u, lx >> 3u);
    texOut.write(float4(texIn.read(src0 + p, 0u).x), dst0 + 1u + p);
    if (lx < 36u) {
        const uint t = lx;
        uint2 b, s;
        if (t < 8u)       { b = uint2(t + 1u, 0u);   s = uint2(7u - t, 0u); }
        else if (t < 16u) { b = uint2(t - 7u, 9u);   s = uint2(15u - t, 7u); }
        else if (t < 24u) { b = uint2(0u, t - 15u);  s = uint2(0u, 23u - t); }
        else if (t < 32u) { b = uint2(9u, t - 23u);  s = uint2(7u, 31u - t); }
        else { const uint k = t - 32u; b = uint2((k & 1u) * 9u, (k >> 1u) * 9u); s = uint2((k & 1u) ? 0u : 7u, (k >> 1u) ? 0u : 7u); }
        texOut.write(float4(texIn.read(src0 + s, 0u).x), dst0 + b);
    }
}
