// CalcRasterClassificationListCounts (eae3498e6553afa8), hand-written.
// One thread per 16x16 screen tile, 1024 tiles a group. A tile inside the screen reads its 32-bit
// classification word and turns it into at most two of 25 class numbers; the group stores, for each
// class, how many of its tiles have it (buffer B, dword group * 25 + c). WriteRasterClassificationResults
// (b8f3f7979d6bbc50) reads those counts back as each group's start in the class lists.
// The translated function emulates the console's 64-lane waves with group-memory ballots and has thread
// 0 clear 800 words with a barrier after every two stores; here the count is one ballot per class per
// SIMD group and one sum per class, behind one barrier. See CalcRasterClassificationListCounts.md.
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
};

constant uint kClasses = 25u;

// A checked load / store of the dword at byte offset o, as the game's `_ldc` / `_stc`: past the view's
// length a load reads zero and a store is dropped.
static inline uint ldc(constant _Buf *b, uint o)
{
    const uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}
static inline void stc(constant _Buf *b, uint o, uint v)
{
    const uint i = o >> 2u;
    if (i < (uint(b->meta) >> 2u)) {
        reinterpret_cast<device uint *>(b->p)[i] = v;
    }
}

// The console's unsigned division by a reciprocal estimate and two corrections, op for op as
// translated (it is exact for d > 0; for d == 0 it leaves what the translated function leaves).
static inline uint2 consoleDivMod(uint n, uint d)
{
    const float r = 1.0f / float(d);
    const float s = (r == 0.0f) ? 0.0f : 4294966800.0f * r;
    const uint e = uint(s);
    const uint e2 = e + mulhi(e, (0u - d) * e);
    uint q = mulhi(n, e2);
    uint rem = n - q * d;
    if (d <= rem) { rem -= d; q += 1u; }
    if (d <= rem) { rem -= d; q += 1u; }
    return uint2(q, rem);
}

// The classes of a classification word: .x the first (0..15), .y the second (18..21); -1 for none.
static inline int2 classesOf(uint v, uint flags)
{
    if ((v & 1u) == 0u) {
        return int2(-1, -1);
    }
    const bool bit10 = ((v >> 10u) & 1u) != 0u;
    const bool bit11 = ((v >> 11u) & 1u) != 0u;
    const bool a = ((v & 512u) == 0u) && (((v & 16u) | ((flags >> 8u) & 1u)) != 0u);
    int first;
    if ((v & 2u) == 0u) {
        first = bit11 ? (bit10 ? 15 : (a ? 12 : 10)) : (bit10 ? 6 : (a ? 3 : 1));
    } else {
        const int low = int((v & 1024u) >> 8u);
        first = bit11 ? (a ? (bit10 ? 14 : 11) : (9 | low)) : (a ? (bit10 ? 5 : 2) : low);
    }
    int second = -1;
    if ((v & 8196u) != 0u) {
        second = int(((v >> 6u) & 1u) | 18u) + (((v >> 13u) & 1u) != 0u ? 2 : 0);
    }
    return int2(first, second);
}

// Whether tile `id` is inside the screen and the tile count.
static inline bool tileInside(uint id, uint tilesPerRow, float width, float height, uint count)
{
    const uint2 qr = consoleDivMod(id, tilesPerRow);
    return (width > float(qr.y << 4u)) && (height > float(qr.x << 4u)) && (count > id);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint counts[kClasses * 32u];   // [class][SIMD group]

    const uint frame = _ab.ud[5];
    const uint scene = _ab.ud[4];

    // Thread number in the group: SIMD groups of 32 consecutive threads, lanes in order (the
    // translated function numbers its threads the same way, in whatever order SIMD groups arrive).
    const uint t = (_sg << 5u) + _lane;
    const uint id = (_gid.x << 10u) + t;

    constant _Buf *cb = _BUF((frame + 96u) >> 5u);
    const uint flags = ldc(cb, 0u);
    const uint count = ldc(cb, 4u);
    const uint tilesPerRow = ldc(cb, 8u);
    constant _Buf *view = _BUF(frame >> 5u);
    const float width = as_type<float>(ldc(view, 68u));
    const float height = as_type<float>(ldc(view, 72u));

    uint mask = 0u;
    if (tileInside(id, tilesPerRow, width, height, count)) {
        _Tbfw tiles = _TEX(_Tbfw, (scene + 1920u) >> 5u);
        tiles.fence();
        const uint word = as_type<uint>(tiles.read((count << 1u) + id).x);
        const int2 cls = classesOf(word, flags);
        mask = (cls.x >= 0 ? (1u << uint(cls.x)) : 0u) | (cls.y >= 0 ? (1u << uint(cls.y)) : 0u);
    }

    // Per class: this SIMD group's count (lane c stores class c's).
    for (uint c = 0u; c < kClasses; ++c) {
        const uint n = popcount(uint(uint64_t(simd_ballot(((mask >> c) & 1u) != 0u))));
        if (_lane == c) {
            counts[c * 32u + _sg] = n;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 stores the group's counts in the original, and only when its own tile is inside.
    if (_sg < kClasses && tileInside(_gid.x << 10u, tilesPerRow, width, height, count)) {
        const uint c = _sg;
        const uint total = simd_sum(counts[c * 32u + _lane]);
        if (_lane == 0u) {
            stc(_BUF((frame + 64u) >> 5u), _gid.x * 100u + (c << 2u), total);
        }
    }
}
