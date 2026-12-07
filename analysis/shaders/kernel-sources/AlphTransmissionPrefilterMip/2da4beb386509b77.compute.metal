// AlphTransmissionPrefilterMip (2da4beb386509b77), hand-written.
// Single-pass prefilter of the alpha-transmission colour into six mips. A 256-thread group covers a
// 16x16 block of mip 1 (Morton order); each thread gathers its 2x2 source texels, copies them to mip 0
// and averages them into mip 1 with weights 1 / (1 + k * luminance), keeping only texels nearer than the
// transmission depth pyramid (T0) at that level. Each further mip averages four results of the level below
// the same way: mips 2 and 3 through SIMD shuffles, mip 4 through the 64-lane console wave's halves, mip 5
// through group memory. See AlphTransmissionPrefilterMip.md.
//
// Work split (the translated function keeps every thread busy to the end): all 256 threads do mips 0..2;
// only the result of each quad's first lane feeds mip 3 onwards, so 64 threads (one per quad) do mips 3
// and 4, and 4 threads mip 5. Values the translated function's out-of-range lanes still hold and pass on
// through shuffles (their pixel index, parts of its Morton decode, the k texel) are reproduced.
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

// A buffer read as the translator's checked load reads it: past the view's length, zero.
struct Cb {
    device uchar *p;
    uint words;
    uint u(uint i) const { return i < words ? reinterpret_cast<device uint *>(p)[i] : 0u; }
    float f(uint i) const { return as_type<float>(u(i)); }
};
static inline Cb cbOf(constant uchar *_rh, uint slot) { constant _Buf *b = _BUF(slot); return Cb{b->p, uint(b->meta) >> 2u}; }

// The console's multiply where a zero operand wins over an infinity or a NaN.
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// "Non-zero" as the console tests it (false for zeros and NaN).
static inline bool nz(float a) { return (0.0f < a) || (0.0f > a); }
static inline bool nz3(float3 c) { return nz(c.x) || (nz(c.y) || nz(c.z)); }
// max(0, a) with +0 for either zero; max(a, b) whose zero result is +0 unless both are -0.
static inline float mx0(float a) { return (as_type<uint>(a) & 0x7fffffffu) == 0u ? 0.0f : fmax(0.0f, a); }
static inline float maxz(float a, float b)
{
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return ((ua | ub) & 0x7fffffffu) == 0u ? as_type<float>(ua & ub) : fmax(a, b);
}
// Luminance as the console sums it, and the texel weight 1 / (1 + k * luminance).
static inline float luma(float3 c) { return fma(0.0721f, c.z, fma(0.2125f, c.x, zmul(0.7154f, c.y))); }
static inline float invWeight(float3 c, float k) { return 1.0f / fma(luma(c), k, 1.0f); }
static inline float bits(uint u) { return as_type<float>(u); }

// Morton decode of the group-local index, with the intermediate words the translated function keeps.
struct Morton { uint x, y, w72, w76; };
static inline Morton morton(uint idx)
{
    const uint v69 = ((idx << 15u) & 0x55550000u) | (idx & 0x5555u);
    const uint v72 = (v69 >> 1u) | v69;
    const uint v73 = 0x33333333u & v72;
    const uint v76 = (v73 >> 2u) | v73;
    const uint v77 = 0x0f0f0f0fu & v76;
    const uint v80 = (v77 >> 4u) | v77;
    return Morton{v80 & 255u, (v80 >> 16u) & 255u, v72, v76};
}

// A pixel of mip 1 handled by group-local index idx.
struct Pixel { uint2 p; bool valid; float2 uv; };
static inline Pixel pixelOf(uint idx, uint2 gid, uint2 size, float2 texel)
{
    const Morton m = morton(idx);
    Pixel q;
    q.p = (gid << 4u) + uint2(m.x, m.y);
    q.valid = size.x > q.p.x && size.y > q.p.y;
    q.uv = q.valid ? float2(zmul(texel.x, 1.0f + float(q.p.x << 1u)), zmul(texel.y, 1.0f + float(q.p.y << 1u)))
                   : float2(0.0f);
    return q;
}

// Weight of one value at a level: 1 where the value is nearer than the pyramid (or the pyramid is 0)
// and has colour, times 1 / (1 + k luminance).
static inline float keep(bool valid, float depth, float pyramid, float3 c)
{
    return (valid && (pyramid == 0.0f || depth < pyramid) && nz3(c)) ? 1.0f : 0.0f;
}

struct Acc { float w; float3 c; float m; };   // weight sum, weighted colour sum, weighted depth maximum

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float4 quadOut[64];     // per quad: mip-2 colour, depth maximum (first lane of the quad)
    threadgroup float4 waveOut[4];      // per 64-lane wave: depth maximum, mip-4 colour

    const uint tS = _ab.ud[4];
    const uint tP = _ab.ud[5];
    const Cb cb = cbOf(_rh, (tP + 288u) >> 5u);         // [0].xy mip-1 size, [1].zw source texel size, [3].z
    const Cb ex = cbOf(_rh, (tS + 1216u) >> 5u);        // exposure in, out
    _T2fs pyramid = _TEX(_T2fs, tP >> 5u);              // transmission depth pyramid, 5 levels
    _T2fs source = _TEX(_T2fs, (tP + 32u) >> 5u);       // colour (rgb)
    _T2fs depth = _TEX(_T2fs, (tP + 64u) >> 5u);        // scene depth, full resolution
    const sampler s0 = _ab.ss[0].s;
    const sampler s1 = _ab.ss[1].s;

    const uint2 size = uint2(cb.u(0u), cb.u(1u));
    const float2 texel = float2(cb.f(6u), cb.f(7u));
    const uint kBits = (cb.u(14u) == 0u) ? 0u : as_type<uint>(_TEX(_T2fs, (tS + 5088u) >> 5u).read(uint2(0u, 0u), 0u).x);
    const float k = bits(kBits);
    const float eIn = ex.f(0u);
    const float eOut = ex.f(1u);
    const uint2 gid = _gid.xy;

    const uint idx = (_sg << 5u) + _lane;      // the translated function's group-local index

    _T2fw out0 = _TEX(_T2fw, (tP + 160u) >> 5u);       // full resolution copy
    _T2fw out1 = _TEX(_T2fw, (tP + 192u) >> 5u);       // mip 1
    _T2fw out2 = _TEX(_T2fw, (tP + 128u) >> 5u);       // mip 2
    _T2fw out3 = _TEX(_T2fw, (tP + 256u) >> 5u);       // mip 3
    _T2fw out4 = _TEX(_T2fw, (tP + 96u) >> 5u);        // mip 4
    _T2fw out5 = _TEX(_T2fw, (tP + 224u) >> 5u);       // mip 5

    // ---- Mips 0 and 1: every thread, its own pixel of mip 1 (2x2 source texels).
    {
        const Pixel me = pixelOf(idx, gid, size, texel);
        const bool valid = me.valid;
        const Morton mm = morton(idx);

        const float4 gr = source.gather(s0, me.uv, int2(0), component::x);
        const float4 gg = source.gather(s0, me.uv, int2(0), component::y);
        const float4 gb = source.gather(s0, me.uv, int2(0), component::z);
        // Gather order w, z, x, y = texels (0,0), (1,0), (0,1), (1,1).
        const float3 raw0 = float3(gr.w, gg.w, gb.w);
        const float3 raw1 = float3(gr.z, gg.z, gb.z);
        const float3 raw2 = float3(gr.x, gg.x, gb.x);
        const float3 raw3 = float3(gr.y, gg.y, gb.y);
        if (valid) {
            const uint2 o = me.p << 1u;
            out0.write(float4(raw0, 1.0f), o);
            out0.write(float4(raw1, 1.0f), uint2(o.x | 1u, o.y));
            out0.write(float4(raw2, 1.0f), uint2(o.x, o.y | 1u));
            out0.write(float4(raw3, 1.0f), o | 1u);
        }
        const float d0 = pyramid.sample(s0, me.uv, level(0.0f)).x;
        const float4 gd = depth.gather(s1, me.uv, int2(0), component::x);

        // Mip 1: the four texels in the order w, z, x, y.
        Acc a;
        {
            const float3 c = float3(zmul(eIn, raw0.x), zmul(eIn, raw0.y), zmul(eIn, raw0.z));
            const float w = keep(valid, gd.w, d0, c);
            const float inv = invWeight(c, k);
            const float wt = zmul(inv, w);
            a.w = wt;
            a.c = float3(zmul(wt, c.x), zmul(wt, c.y), zmul(wt, c.z));
            a.m = mx0(zmul(wt, gd.w));
        }
        {
            const float3 c = float3(zmul(eIn, raw1.x), zmul(eIn, raw1.y), zmul(eIn, raw1.z));
            const float w = keep(valid, gd.z, d0, c);
            const float inv = invWeight(c, k);
            const float wt = zmul(inv, w);
            a.w = fma(inv, w, a.w);
            a.c = fma(float3(wt), c, a.c);
            a.m = maxz(zmul(wt, gd.z), a.m);
        }
        {
            const float3 c = float3(zmul(eIn, raw2.x), zmul(eIn, raw2.y), zmul(eIn, raw2.z));
            const float w = keep(valid, gd.x, d0, c);
            const float inv = invWeight(c, k);
            const float wt = zmul(inv, w);
            a.w = fma(inv, w, a.w);
            a.c = fma(float3(wt), c, a.c);
            a.m = maxz(zmul(wt, gd.x), a.m);
        }
        {
            const float3 c = float3(zmul(eIn, raw3.x), zmul(eIn, raw3.y), zmul(eIn, raw3.z));
            const float w = keep(valid, gd.y, d0, c);
            const float inv = invWeight(c, k);
            const float wt = zmul(inv, w);
            a.w = fma(inv, w, a.w);
            a.c = fma(float3(wt), c, a.c);
            a.m = maxz(zmul(wt, gd.y), a.m);
        }
        // max(0.0001, w): 0.0001 is no zero, so the console's zero rule never applies.
        const float iW1 = 1.0f / fmax(0.0001f, a.w);
        const float3 col1 = float3(zmul(a.c.x, iW1), zmul(a.c.y, iW1), zmul(a.c.z, iW1));
        if (valid) {
            out1.write(float4(zmul(eOut, col1.x), zmul(eOut, col1.y), zmul(eOut, col1.z), 1.0f), me.p);
        }

        // ---- Mip 2: the quad (lanes ^1 = x neighbour, ^2 = y neighbour). Out-of-range lanes give zeros.
        const float d1 = pyramid.sample(s0, me.uv, level(1.0f)).x;
        const float w = keep(valid, a.m, d1, col1);
        const float inv = invWeight(col1, k);
        const float wt = zmul(inv, w);                                   // 0 out of range
        const float3 c = float3(zmul(wt, col1.x), zmul(wt, col1.y), zmul(wt, col1.z));
        const float m = mx0(zmul(wt, a.m));
        const float nW = simd_shuffle_xor(wt, ushort(1));
        const float3 nC = simd_shuffle_xor(c, ushort(1));
        const float nM = simd_shuffle_xor(m, ushort(1));
        const float w1 = valid ? fma(inv, w, nW) : 0.0f;
        const float3 c1 = valid ? fma(float3(wt), col1, nC) : float3(0.0f);
        const float m1 = valid ? maxz(m, nM) : 0.0f;
        const float w2 = simd_shuffle_xor(w1, ushort(2)) + w1;
        const float3 c2 = simd_shuffle_xor(c1, ushort(2)) + c1;
        const float m2 = maxz(m1, simd_shuffle_xor(m1, ushort(2)));
        if (valid && ((mm.x | mm.y) & 1u) == 0u) {
            const float iW = 1.0f / fmax(0.0001f, w2);
            const float3 col2 = float3(zmul(c2.x, iW), zmul(c2.y, iW), zmul(c2.z, iW));
            out2.write(float4(zmul(eOut, col2.x), zmul(eOut, col2.y), zmul(eOut, col2.z), 1.0f), me.p >> 1u);
            quadOut[idx >> 2u] = float4(col2, m2);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Mips 3 and 4: thread q stands for the quad's first lane, index 4q. Lane ^1, ^2, ^4, ^8 here
    // are the translated function's lanes ^4, ^8, ^16 and (across the console wave's halves) ^32.
    if (idx < 64u) {
        const uint rep = idx << 2u;
        const Pixel r = pixelOf(rep, gid, size, texel);
        const bool valid = r.valid;
        const Morton rm = morton(rep);
        const float4 q = valid ? quadOut[idx] : float4(0.0f);
        const float3 colq = q.xyz;
        const float mq = q.w;

        const float d2 = pyramid.sample(s0, r.uv, level(2.0f)).x;
        float3 col3;
        float m3;
        {
            const float w = keep(valid, mq, d2, colq);
            const float inv = invWeight(colq, k);
            const float wt = zmul(inv, w);
            const float3 c = float3(zmul(wt, colq.x), zmul(wt, colq.y), zmul(wt, colq.z));
            const float m = mx0(zmul(wt, mq));
            const float nW = simd_shuffle_xor(wt, ushort(1));
            const float3 nC = simd_shuffle_xor(c, ushort(1));
            const float nM = simd_shuffle_xor(m, ushort(1));
            const float w1 = valid ? fma(inv, w, nW) : 0.0f;
            const float3 c1 = valid ? fma(float3(wt), colq, nC) : float3(0.0f);
            const float m1 = valid ? maxz(m, nM) : bits(rep);           // out of range: its index
            const float w2 = w1 + simd_shuffle_xor(w1, ushort(2));
            const float3 c2 = c1 + simd_shuffle_xor(c1, ushort(2));
            m3 = maxz(m1, simd_shuffle_xor(m1, ushort(2)));
            const float iW = 1.0f / fmax(0.0001f, w2);
            col3 = float3(zmul(c2.x, iW), zmul(c2.y, iW), zmul(c2.z, iW));
        }
        if (valid && ((rm.x | rm.y) & 3u) == 0u) {
            out3.write(float4(zmul(eOut, col3.x), zmul(eOut, col3.y), zmul(eOut, col3.z), 1.0f), r.p >> 2u);
        }

        const float d3 = pyramid.sample(s0, r.uv, level(3.0f)).x;
        {
            const float w = keep(valid, m3, d3, col3);
            const float inv = invWeight(col3, k);
            const float wt = zmul(inv, w);
            const float m = mx0(zmul(wt, m3));
            const float3 c = float3(zmul(wt, col3.x), zmul(wt, col3.y), zmul(wt, col3.z));
            const float nW = simd_shuffle_xor(wt, ushort(4));
            const float3 nC = simd_shuffle_xor(c, ushort(4));
            const float nM = simd_shuffle_xor(m, ushort(4));
            const float w1 = valid ? fma(inv, w, nW) : 0.0f;
            const float3 c1 = valid ? fma(float3(wt), col3, nC) : float3(0.0f);
            const float m1 = valid ? maxz(m, nM) : bits(rep);
            // The other half of the console wave (its lane 32).
            const float xW = simd_shuffle_xor(w1, ushort(8));
            const float3 xC = simd_shuffle_xor(c1, ushort(8));
            const float xM = simd_shuffle_xor(m1, ushort(8));
            if (valid && ((rm.x | rm.y) & 7u) == 0u) {
                const float w2 = xW + w1;
                const float3 c2 = xC + c1;
                const float m2 = maxz(xM, m1);
                const float iW = 1.0f / fmax(0.0001f, w2);
                const float3 col4 = float3(zmul(c2.x, iW), zmul(c2.y, iW), zmul(c2.z, iW));
                out4.write(float4(zmul(eOut, col4.x), zmul(eOut, col4.y), zmul(eOut, col4.z), 1.0f), r.p >> 3u);
                waveOut[idx >> 4u] = float4(m2, col4);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Mip 5: indices 0..3 = pixels (x, y) in {0,1}^2 each take the wave 2y + x. A wave whose first
    // lane was out of range left its slot unwritten (the translated function reads it all the same).
    if (idx < 4u) {
        const Pixel f = pixelOf(idx, gid, size, texel);
        const bool valid = f.valid;
        const Morton fm = morton(idx);
        const float4 st = waveOut[idx];
        const float mw = st.x;
        const float3 cw = st.yzw;
        const float d4 = pyramid.sample(s0, f.uv, level(4.0f)).x;
        const float w = keep(valid, mw, d4, cw);
        const float inv = invWeight(cw, k);
        const float wt = zmul(inv, w);
        const float3 t = float3(zmul(wt, cw.x), zmul(wt, cw.y), zmul(wt, cw.z));
        // What an out-of-range lane hands its neighbour: 0, (k, 0, its Morton word), then its other word.
        const float3 left = float3(k, 0.0f, bits(fm.w76));
        const float nW = simd_shuffle_xor(valid ? wt : 0.0f, ushort(1));
        const float3 nC = simd_shuffle_xor(valid ? t : left, ushort(1));
        const float w1 = valid ? fma(inv, w, nW) : bits(fm.w72);
        const float3 c1 = valid ? fma(float3(wt), cw, nC) : left;
        const float w2 = simd_shuffle_xor(w1, ushort(2)) + w1;
        const float3 c2 = simd_shuffle_xor(c1, ushort(2)) + c1;
        if (idx == 0u && valid) {
            const float iW = 1.0f / fmax(0.0001f, w2);
            out5.write(float4(zmul(eOut, zmul(c2.x, iW)), zmul(eOut, zmul(c2.y, iW)), zmul(eOut, zmul(c2.z, iW)), 1.0f),
                       f.p >> 4u);
        }
    }
}
