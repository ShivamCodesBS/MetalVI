// MotionBlurDownSampleWithVBD (51e19585b4753814), hand-written.
// Motion-blur velocity downsample. Each thread takes the 2x2 block of full-resolution velocity
// under its half-resolution pixel (two gathers) and:
//  - per pixel: picks the velocity of the sample with the largest depth-texture value, scales it,
//    clamps its length, and stores (velocity, depth term, clamped length);
//  - per 8x8 tile: the group's 64 threads find the velocity of largest magnitude and the smallest
//    magnitude (the console's wave reduction: lane ^ 1, 2, 8, 16, 4, then lanes 0-31 against 32-63),
//    and thread 0 stores the tile's (velocity, clamped length, clamped smallest length).
// The translated function numbers simdgroups through an atomic and crosses halves behind 9 barriers;
// here simdgroups are numbered by their index and there is one barrier. See MotionBlurDownSampleWithVBD.md.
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
// The console's max / min, with its rule for two zeros of either sign (max: +0 wins, min: -0 wins).
static inline float zmax(float a, float b)
{
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return ((ua | ub) & 0x7fffffffu) == 0u ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float zmin(float a, float b)
{
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return ((ua | ub) & 0x7fffffffu) == 0u ? as_type<float>(ua | ub) : fmin(a, b);
}

// A tile candidate: the largest squared length with its velocity, and the smallest squared length.
struct Tile { float big; float vx; float vy; float small; };

// Merge a partner's candidate into ours: the partner's velocity only where its length is strictly larger.
static inline Tile merge(Tile own, Tile other)
{
    const bool take = other.big > own.big;
    Tile r;
    r.big = zmax(other.big, own.big);
    r.small = zmin(other.small, own.small);
    r.vx = take ? other.vx : own.vx;
    r.vy = take ? other.vy : own.vy;
    return r;
}

static inline Tile shuffleXor(Tile t, ushort d)
{
    Tile r;
    r.big = simd_shuffle_xor(t.big, d);
    r.small = simd_shuffle_xor(t.small, d);
    r.vx = simd_shuffle_xor(t.vx, d);
    r.vy = simd_shuffle_xor(t.vy, d);
    return r;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup Tile upper;   // lanes 32..63 of the group's wave

    const uint table = _ab.ud[5];
    constant _Buf *cbv = _BUF((table + 192u) >> 5u);
    const uint cbWords = uint(cbv->meta) >> 2u;
    device const uint *cbp = reinterpret_cast<device const uint *>(cbv->p);
    #define CBF(i) as_type<float>((i) < cbWords ? cbp[i] : 0u)
    const float texelX = CBF(12u), texelY = CBF(13u);   // 1 / full-resolution size
    const float depthScale = CBF(18u), depthBias = CBF(19u);
    const float scale = CBF(24u), maxLen = CBF(25u);
    #undef CBF

    const uint tid = (_sg << 5u) + _lane;
    const uint2 pix = (_gid.xy << 3u) + uint2(tid & 7u, (tid >> 3u) & 7u);
    const float2 uv = float2(mulz(texelX, float((pix.x << 1u) | 1u)), mulz(texelY, float((pix.y << 1u) | 1u)));

    _T2fs velocity = _TEX(_T2fs, (table + 32u) >> 5u);
    const sampler smp = _ab.ss[0].s;
    const float4 gx = velocity.gather(smp, uv, int2(0), component::x);
    const float4 gy = velocity.gather(smp, uv, int2(0), component::y);

    // ---- Per pixel: the velocity of the sample with the largest depth value.
    {
        _T2fs depth = _TEX(_T2fs, table >> 5u);
        const float4 d = depth.gather(smp, uv, int2(0), component::x);
        const bool a = d.x > d.y;
        const bool b = d.z > d.w;
        const float da = zmax(d.x, d.y), db = zmax(d.z, d.w);
        const bool ab = da > db;
        const float dmax = zmax(da, db);
        const float sx = ab ? (a ? gx.x : gx.y) : (b ? gx.z : gx.w);
        const float sy = ab ? (a ? gy.x : gy.y) : (b ? gy.z : gy.w);

        const float depthTerm = mulz(depthScale, 1.0f / ((depthBias + 1.0f) - dmax));
        const float vx = mulz(scale, sx);
        const float vy = mulz(scale, sy);
        const float len2 = fma(vx, vx, mulz(vy, vy));
        const float len = sqrt(len2);
        const float clamped = zmin(maxLen, len);
        const float f = (1e-6f < len) ? mulz(clamped, rsqrt(len2)) : 0.0f;
        _T2fw out = _TEX(_T2fw, (table + 128u) >> 5u);
        out.write(float4(mulz(vx, f), mulz(vy, f), depthTerm, clamped), pix);
    }

    // ---- Per tile: this thread's candidate over its four samples.
    const float4 m2 = fma(gy, gy, float4(mulz(gx.x, gx.x), mulz(gx.y, gx.y), mulz(gx.z, gx.z), mulz(gx.w, gx.w)));
    Tile t;
    {
        const bool a = m2.x > m2.y;
        const bool b = m2.z > m2.w;
        const float ma = zmax(m2.x, m2.y), mb = zmax(m2.z, m2.w);
        const bool ab = ma > mb;
        t.big = zmax(ma, mb);
        t.vx = ab ? (a ? gx.x : gx.y) : (b ? gx.z : gx.w);
        t.vy = ab ? (a ? gy.x : gy.y) : (b ? gy.z : gy.w);
        t.small = zmin(zmin(m2.x, m2.y), zmin(m2.z, m2.w));
    }
    // The console's order of exchanges inside each 32-lane half.
    t = merge(t, shuffleXor(t, 1));
    t = merge(t, shuffleXor(t, 2));
    t = merge(t, shuffleXor(t, 8));
    t = merge(t, shuffleXor(t, 16));
    t = merge(t, shuffleXor(t, 4));

    if (tid == 32u) {
        upper = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    const Tile u = upper;
    const bool take = u.big > t.big;
    const float big = zmax(u.big, t.big);
    const float small = zmin(u.small, t.small);
    const float tx = take ? u.vx : t.vx;
    const float ty = take ? u.vy : t.vy;

    const float len = mulz(scale, sqrt(big));
    const float clamped = zmin(maxLen, len);
    const float smallLen = zmin(maxLen, mulz(scale, sqrt(small)));
    const float norm = mulz(rsqrt(big), 1.0f / scale);
    const float f = (1e-6f < len) ? mulz(clamped, norm) : 0.0f;
    _T2fw tile = _TEX(_T2fw, (table + 96u) >> 5u);
    tile.write(float4(mulz(mulz(scale, tx), f), mulz(mulz(scale, ty), f), clamped, smallLen), _gid.xy);
}
