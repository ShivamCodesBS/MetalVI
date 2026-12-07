// TransposeVecMatMulAlignedOperation (b22a16a178976e1b), hand-written.
// out[r] (+)= dot(v[c0 .. c0+255], M[r][c0 .. c0+255]) in half precision, for 16 rows a group.
// The console runs four 64-lane waves; wave w of group g does rows 16g + w + 4k, k = 0..3, each lane
// four columns. Each lane's product is summed over its wave by a pairwise tree (lane ^ 1, 2, 4, 8, 16
// inside 32 lanes, then the two 32-lane halves), every step rounded to half to nearest even.
// Here each Apple simdgroup (32 lanes) reduces its half of all four rows with shuffles, and ONE barrier
// lets 16 threads combine the halves and store (the translated function: an atomic, 9 barriers).
// See TransposeVecMatMulAlignedOperation.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
    device uchar *sv255;
};

static inline float h2f(uint h) { return float(as_type<half>(ushort(h))); }
static inline uint f2h(float f) { return uint(as_type<ushort>(half(f))); }

// Float to half bits, to nearest even, worked out explicitly as the translation of the console's
// cross-lane adds does it (independent of how the conversion instruction rounds).
static inline uint f2hRne(float v)
{
    const uint h = f2h(v);
    const float av = fabs(v);
    const uint lo = (fabs(h2f(h)) > av) ? h - 1u : h;
    const uint hi = lo + 1u;
    const float alo = fabs(h2f(lo));
    const float ahi = ((hi & 0x7fffu) == 0x7c00u) ? 65536.0f : fabs(h2f(hi));
    const float dlo = av - alo;
    const float dhi = ahi - av;
    const bool up = (dhi < dlo) || ((dhi == dlo) && (lo & 1u) != 0u);
    return (up ? hi : lo) & 0xffffu;
}

// A 16-bit component of a typed view read as the translation reads it: the view's stride word
// (root view 255) says whether the element is a raw 16-bit pattern (sign bit) or a float to convert.
struct Typed {
    _Tbfw t;
    uint stride;
    uint in16(float f) const { return (stride & 0x80000000u) != 0u ? (as_type<uint>(f) & 0xffffu) : f2h(f); }
    // A half written back: raw views take the 16 bits (sign-extended when bit 30 says signed).
    float out16(uint h) const
    {
        if ((stride & 0x80000000u) == 0u) {
            return h2f(h);
        }
        return as_type<float>((stride & 0x40000000u) != 0u ? uint(int(h << 16u) >> 16) : h);
    }
};

static inline uint strideOf(constant _AB &ab, uint slot)
{
    return *reinterpret_cast<device uint *>(ab.sv255 + (min(slot, 2097151u) << 2u));
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint halves[8][4];           // [simdgroup][k]: the 32-lane sums of row k

    const uint table = _ab.ud[4];
    constant _Buf *cbv = _BUF((table + 96u) >> 5u);
    const uint cbWords = uint(cbv->meta) >> 2u;
    device const uint *cbp = reinterpret_cast<device const uint *>(cbv->p);
    #define CB(i) ((i) < cbWords ? cbp[i] : 0u)
    const uint outBase = CB(0u);     // output element = 8 * outBase + row
    const uint vecBase = CB(1u);     // vector element = (8 * vecBase + column) / 4
    const uint matBase = CB(2u);     // matrix element = (8 * matBase + 4 lane + row * n + 256 block) / 4
    const uint useVec = CB(4u);      // 0: the vector is zero
    const uint n = CB(5u);           // columns
    const uint m = CB(6u);           // rows
    const uint block = CB(7u);       // 256-column block; non-zero: add to the output
    #undef CB

    const uint wave = _sg >> 1u;                         // console wave of this simdgroup
    const uint wlane = ((_sg & 1u) << 5u) + _lane;       // console lane in that wave
    const uint col = (block << 8u) + (wlane << 2u);
    const bool active = n > col;

    const uint matSlot = table >> 5u;
    const uint vecSlot = (table + 32u) >> 5u;
    const Typed mat = Typed{_TEX(_Tbfw, matSlot), strideOf(_ab, matSlot)};

    // This lane's four vector halves, those past the last column zeroed.
    uint x = 0u, y = 0u, z = 0u, w = 0u;
    if (active && useVec != 0u) {
        const Typed vec = Typed{_TEX(_Tbfw, vecSlot), strideOf(_ab, vecSlot)};
        const float4 v = vec.t.read(((vecBase << 3u) + col) >> 2u);
        const uint left = min(4u, n - col);
        x = vec.in16(v.x);
        y = left > 1u ? vec.in16(v.y) : 0u;
        z = left > 2u ? vec.in16(v.z) : 0u;
        w = left > 3u ? vec.in16(v.w) : 0u;
    }
    const float fx = h2f(x), fy = h2f(y), fz = h2f(z), fw = h2f(w);

    const uint row0 = (_gid.x << 4u) + wave;
    const uint matCol = (matBase << 3u) + (wlane << 2u) + (block << 8u);
    for (uint k = 0u; k < 4u; ++k) {
        const uint row = row0 + (k << 2u);
        // A row past the last stops this wave and its later rows (rows grow with k).
        const bool valid = active && m > row0 + 0u && m > row;
        uint s = 0u;
        if (valid) {
            const float4 r = mat.t.read((matCol + row * n) >> 2u);
            const uint m0 = mat.in16(r.x), m1 = mat.in16(r.y), m2 = mat.in16(r.z), m3 = mat.in16(r.w);
            const float p1 = h2f(f2h(fy * h2f(m1)));
            const float p3 = h2f(f2h(fw * h2f(m3)));
            const float a = h2f(f2h(fma(fx, h2f(m0), p1)));
            const float b = h2f(f2h(fma(fz, h2f(m2), p3)));
            s = f2h(a + b);
        }
        // Pairwise sum over the simdgroup's 32 lanes, each step rounded to nearest even.
        for (ushort d = 1; d < 32; d <<= 1) {
            const uint o = simd_shuffle_xor(s, d);
            s = f2hRne(h2f(s) + h2f(o));
        }
        if (_lane == 0u) {
            halves[_sg][k] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread i < 16 of the group finishes wave i / 4, row k = i % 4: lanes 0..31 + lanes 32..63,
    // then adds the output element if this is not the first block, and stores.
    const uint i = (_sg << 5u) + _lane;
    if (i >= 16u) {
        return;
    }
    const uint fw2 = i >> 2u;
    const uint fk = i & 3u;
    const uint frow0 = (_gid.x << 4u) + fw2;
    const uint frow = frow0 + (fk << 2u);
    // The wave's lane 0 stores: its column is the block's first, so lane 0 is active iff any is.
    const bool store = (n > (block << 8u)) && m > frow0 && m > frow;
    if (!store) {
        return;
    }
    const uint sum = f2hRne(h2f(halves[fw2 << 1u][fk]) + h2f(halves[(fw2 << 1u) + 1u][fk]));
    const uint outSlot = (table + 64u) >> 5u;
    const Typed out = Typed{_TEX(_Tbfw, outSlot), strideOf(_ab, outSlot)};
    const uint index = (outBase << 3u) + frow;
    const uint old = block != 0u ? out.in16(out.t.read(index).x) : 0u;
    const float o = out.out16(f2h(h2f(sum) + h2f(old)));
    out.t.write(float4(o, o, o, o), index);
}
