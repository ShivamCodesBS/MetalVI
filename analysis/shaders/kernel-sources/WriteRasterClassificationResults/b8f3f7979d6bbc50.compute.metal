// WriteRasterClassificationResults (b8f3f7979d6bbc50), hand-written.
// One thread per 16x16 screen tile, 1024 tiles a group. A tile inside the screen reads its 32-bit
// classification word, turns it into at most two of 25 class numbers, and appends the packed tile
// (x | y << 8 | word << 16) to each class's list. A tile's place in a list is
//   list start (buffer A, word 2c) + this group's start (buffer B, group * 25 + c)
//   + the number of tiles of this group before it (in thread order) with the same class.
// The translated function emulates the console's 64-lane waves with group-memory ballots and has thread
// 0 clear 800 words with a barrier after every two stores; here the count is one ballot per class per
// SIMD group and one prefix sum per class, behind two barriers. See WriteRasterClassificationResults.md.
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

// A checked load of the dword at byte offset o, as the game's `_ldc`: zero past the view's length.
static inline uint ldc(constant _Buf *b, uint o)
{
    const uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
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

// What the group adds to a list start for SIMD group sg before this thread's rank in it: the group's
// start plus the tiles of earlier SIMD groups. When thread 0's tile is outside the screen the original
// clears nothing, sums nothing and loads no start: a thread then adds its own 64-lane wave's count
// (the two SIMD groups sg & ~1 and sg | 1), the tiles of the wave's first SIMD group if it is in the
// second, and a group start nobody wrote (fresh group memory, which reads zero on this GPU). Only
// made-up data has come here (rows of tiles longer than the screen); see the notes.
static inline uint placeInGroup(threadgroup const uint *offsets, threadgroup const uint *groupStart,
                                uint c, uint sg, bool keeper)
{
    if (keeper) {
        return groupStart[c] + offsets[c * 32u + sg];
    }
    const uint first = offsets[c * 32u + (sg & ~1u)];
    const uint second = offsets[c * 32u + (sg | 1u)];
    return (first + second) + ((sg & 1u) != 0u ? first : 0u);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint offsets[kClasses * 32u];   // [class][SIMD group]: count, then exclusive prefix
    threadgroup uint groupStart[kClasses];

    const uint frame = _ab.ud[5];
    const uint scene = _ab.ud[4];
    _Tbfw tiles = _TEX(_Tbfw, (scene + 1920u) >> 5u);  // classification words in, list entries out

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

    const uint2 qr = consoleDivMod(id, tilesPerRow);
    const uint tx = qr.y, ty = qr.x;
    const bool inside = (width > float(tx << 4u)) && (height > float(ty << 4u)) && (count > id);
    // Thread 0 does the group's bookkeeping in the original, and only when its own tile is inside.
    const uint id0 = _gid.x << 10u;
    const uint2 qr0 = consoleDivMod(id0, tilesPerRow);
    const bool keeper = (width > float(qr0.y << 4u)) && (height > float(qr0.x << 4u)) && (count > id0);

    uint word = 0u;
    int2 cls = int2(-1, -1);
    if (inside) {
        tiles.fence();
        word = as_type<uint>(tiles.read((count << 1u) + id).x);
        cls = classesOf(word, flags);
    }
    const uint mask = (cls.x >= 0 ? (1u << uint(cls.x)) : 0u) | (cls.y >= 0 ? (1u << uint(cls.y)) : 0u);

    // Per class: this SIMD group's count (lane c stores class c's) and this thread's rank in it.
    const uint below = (1u << _lane) - 1u;   // lane 0: none
    uint rankX = 0u, rankY = 0u;
    for (uint c = 0u; c < kClasses; ++c) {
        const uint bits = uint(uint64_t(simd_ballot(((mask >> c) & 1u) != 0u)));
        const uint before = popcount(bits & below);
        rankX = (int(c) == cls.x) ? before : rankX;
        rankY = (int(c) == cls.y) ? before : rankY;
        if (_lane == c) {
            offsets[c * 32u + _sg] = popcount(bits);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD group c: the exclusive prefix of class c over the 32 SIMD groups, and the group's start.
    if (keeper && _sg < kClasses) {
        const uint c = _sg;
        const uint n = offsets[c * 32u + _lane];
        offsets[c * 32u + _lane] = simd_prefix_exclusive_sum(n);
        if (_lane == 0u) {
            groupStart[c] = ldc(_BUF((frame + 64u) >> 5u), _gid.x * 100u + (c << 2u));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    if (mask == 0u) {
        return;
    }
    constant _Buf *listStart = _BUF((frame + 32u) >> 5u);
    const float entry = as_type<float>(((ty << 8u) | tx) | (word << 16u));
    // Ascending class order, as the console's loop stores.
    if (cls.x >= 0) {
        const uint c = uint(cls.x);
        const uint at = ldc(listStart, c * 8u) + placeInGroup(offsets, groupStart, c, _sg, keeper) + rankX;
        tiles.write(float4(entry), at);
    }
    if (cls.y >= 0) {
        const uint c = uint(cls.y);
        const uint at = ldc(listStart, c * 8u) + placeInGroup(offsets, groupStart, c, _sg, keeper) + rankY;
        tiles.write(float4(entry), at);
    }
}
