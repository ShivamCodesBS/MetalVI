#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

typedef texture_buffer<float, access::read_write> _Tbfw;

struct _AB {
    uint ud[8];
    device uchar *sv255;
};

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2))
        ? reinterpret_cast<device uint *>(p) + i
        : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline uint strideOf(constant _AB &ab, uint slot) {
    return *reinterpret_cast<device uint *>(ab.sv255 + (min(slot, 2097151u) << 2u));
}

static inline half in16_h(float f, bool raw) {
    ushort bits = raw ? ushort(as_type<uint>(f) & 0xffffu) : as_type<ushort>(half(f));
    return as_type<half>(bits);
}

static inline half4 in16_h4(float4 v, bool raw) {
    return half4(in16_h(v.x, raw), in16_h(v.y, raw), in16_h(v.z, raw), in16_h(v.w, raw));
}

static inline float out16_f(half h, uint stride) {
    if ((stride & 0x80000000u) == 0u) {
        return float(h);
    }
    uint bits = uint(as_type<ushort>(h));
    uint r = ((stride & 0x40000000u) != 0u) ? uint(int(bits << 16u) >> 16) : bits;
    return as_type<float>(r);
}

static inline half4 h4_add_f32(half4 a, half4 b) {
    return half4(
        half(float(a.x) + float(b.x)),
        half(float(a.y) + float(b.y)),
        half(float(a.z) + float(b.z)),
        half(float(a.w) + float(b.w)));
}

static inline half4 shuffle_down_h4(half4 v, ushort delta) {
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle_down(u.x, delta);
    u.y = simd_shuffle_down(u.y, delta);
    return as_type<half4>(u);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup half4 smem[64][4];

    const uint lx = _lid.x; // 0..3
    const uint ly = _lid.y; // 0..63
    const uint col = (_gid.x << 4u) + (lx << 2u);

    const uint table = _ab.ud[4];
    constant _Buf *cb = _BUF((table + 96u) >> 5u);
    const uint useVec = _ldc(cb->p, cb->meta, 16u);
    const uint M      = _ldc(cb->p, cb->meta, 20u);
    const uint N      = _ldc(cb->p, cb->meta, 24u);
    const uint block  = _ldc(cb->p, cb->meta, 28u);

    const uint row = (block << 8u) + (ly << 2u);
    const bool active = (N > col) && (M > row);

    half4 acc = half4(as_type<half>(ushort(0u)));
    uint outBase = 0u;

    if (active) {
        outBase            = _ldc(cb->p, cb->meta, 0u);
        const uint vecBase = _ldc(cb->p, cb->meta, 4u);
        const uint matBase = _ldc(cb->p, cb->meta, 8u);

        const uint matSlot = table >> 5u;
        _Tbfw matTex = _TEX(_Tbfw, matSlot);
        const bool matRaw = (strideOf(_ab, matSlot) & 0x80000000u) != 0u;

        const uint baseOff = (matBase << 3u) + row * N + col;
        const half4 m0 = in16_h4(matTex.read(baseOff >> 2u), matRaw);
        const half4 m1 = (M > (row | 1u))
            ? in16_h4(matTex.read((baseOff + N) >> 2u), matRaw)
            : half4(as_type<half>(ushort(0u)));
        const half4 m2 = (M > (row | 2u))
            ? in16_h4(matTex.read((baseOff + (N << 1u)) >> 2u), matRaw)
            : half4(as_type<half>(ushort(0u)));
        const half4 m3 = (M > (row | 3u))
            ? in16_h4(matTex.read((baseOff + N * 3u) >> 2u), matRaw)
            : half4(as_type<half>(ushort(0u)));

        half4 v = half4(as_type<half>(ushort(0u)));
        if (useVec != 0u) {
            const uint vecSlot = (table + 64u) >> 5u;
            const bool vecRaw = (strideOf(_ab, vecSlot) & 0x80000000u) != 0u;
            const float4 vf = _TEX(_Tbfw, vecSlot).read(((vecBase << 3u) + row) >> 2u);
            const uint left = min(4u, M - row);
            v.x = in16_h(vf.x, vecRaw);
            v.y = (left > 1u) ? in16_h(vf.y, vecRaw) : as_type<half>(ushort(0u));
            v.z = (left > 2u) ? in16_h(vf.z, vecRaw) : as_type<half>(ushort(0u));
            v.w = (left > 3u) ? in16_h(vf.w, vecRaw) : as_type<half>(ushort(0u));
        }

        const float vx = float(v.x), vy = float(v.y), vz = float(v.z), vw = float(v.w);
        const half4 p1 = half4(
            half(vy * float(m1.x)), half(vy * float(m1.y)),
            half(vy * float(m1.z)), half(vy * float(m1.w)));
        const half4 p3 = half4(
            half(vw * float(m3.x)), half(vw * float(m3.y)),
            half(vw * float(m3.z)), half(vw * float(m3.w)));
        const half4 a = half4(
            half(fma(vx, float(m0.x), float(p1.x))),
            half(fma(vx, float(m0.y), float(p1.y))),
            half(fma(vx, float(m0.z), float(p1.z))),
            half(fma(vx, float(m0.w), float(p1.w))));
        const half4 b = half4(
            half(fma(vz, float(m2.x), float(p3.x))),
            half(fma(vz, float(m2.y), float(p3.y))),
            half(fma(vz, float(m2.z), float(p3.z))),
            half(fma(vz, float(m2.w), float(p3.w))));
        acc = h4_add_f32(a, b);
    }

    smem[ly][lx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 covers ly = 0..7, lx = 0..3. Reduce in exact tree order:
    // +32, +16, +8 via smem reads; +4, +2, +1 via simd_shuffle_down (deltas 16, 8, 4).
    if (_sg == 0u) {
        const half4 b0 = h4_add_f32(smem[ly      ][lx], smem[ly + 32u][lx]);
        const half4 b1 = h4_add_f32(smem[ly +  8u][lx], smem[ly + 40u][lx]);
        const half4 b2 = h4_add_f32(smem[ly + 16u][lx], smem[ly + 48u][lx]);
        const half4 b3 = h4_add_f32(smem[ly + 24u][lx], smem[ly + 56u][lx]);

        const half4 c0 = h4_add_f32(b0, b2);
        const half4 c1 = h4_add_f32(b1, b3);
        half4 d = h4_add_f32(c0, c1);

        d = h4_add_f32(d, shuffle_down_h4(d, 16));
        d = h4_add_f32(d, shuffle_down_h4(d, 8));
        d = h4_add_f32(d, shuffle_down_h4(d, 4));

        if (ly == 0u && active) {
            const uint outSlot = (table + 32u) >> 5u;
            _Tbfw outTex = _TEX(_Tbfw, outSlot);
            const uint outStride = strideOf(_ab, outSlot);
            const uint outIdx = ((outBase << 3u) + col) >> 2u;

            half4 old = half4(as_type<half>(ushort(0u)));
            if (block != 0u) {
                old = in16_h4(outTex.read(outIdx), (outStride & 0x80000000u) != 0u);
            }
            const half4 res = h4_add_f32(old, d);
            outTex.write(
                float4(
                    out16_f(res.x, outStride),
                    out16_f(res.y, outStride),
                    out16_f(res.z, outStride),
                    out16_f(res.w, outStride)),
                outIdx);
        }
    }
}
