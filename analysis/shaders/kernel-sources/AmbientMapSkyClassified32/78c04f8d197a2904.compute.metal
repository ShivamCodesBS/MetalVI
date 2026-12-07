#pragma clang fp contract(off)
// AmbientMapSkyClassified32 (78c04f8d197a2904), hand-written.
// Threadgroup (32, 2, 1): two independent 32-thread simdgroups (_lid.y = 0, 1).
// Each simdgroup integrates 32 Hammersley upper-hemisphere sky samples into 2nd-order RGB
// Spherical Harmonics (27 coefficients + 0.0f = 7 float4 slices) using an exact 5-stage
// fp16-clamped simd_shuffle_down tree reduction (0 barriers, 0 threadgroup memory).
#include <metal_stdlib>
using namespace metal;

// ---- interface, as the translator declares it ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d_array<float, access::read_write> _T2afw;
typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- helpers ----
struct View { device uint *p; uint n; };
static inline View viewOf(constant _Buf *b) {
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u};
}
static inline uint ld(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(View v, uint o) { return as_type<float>(ld(v, o)); }
static inline float4 ld4f(View v, uint o) {
    return as_type<float4>(uint4(ld(v, o), ld(v, o + 4u), ld(v, o + 8u), ld(v, o + 12u)));
}

static inline float  zmul(float a, float b)  { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float a, float3 b) { return select(a * b, float3(0.0f), bool3(a == 0.0f) | (b == 0.0f)); }
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }

// Matches GCN v_med3_f32(x, lo, hi) including NaN behavior.
static inline float med3_f32(float x, float lo, float hi) {
    float t0 = fmin(x, lo);
    float t1 = fmax(x, lo);
    float t2 = fmin(t1, hi);
    float norm = fmax(t0, t2);
    float nanv = fmin(t0, hi);
    return (isnan(x) || isnan(hi)) ? nanv : norm;
}

static inline half clamp_half(float x) {
    float c = isnan(x) ? -65504.0f : clamp(x, -65504.0f, 65504.0f);
    return half(c);
}

static inline uint pack_h2(float lo, float hi) {
    return as_type<uint>(half2(clamp_half(lo), clamp_half(hi)));
}

static inline uint reduce_h2_32(uint p) {
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        half2 a = as_type<half2>(p);
        half2 b = as_type<half2>(simd_shuffle_down(p, d));
        float2 s = float2(b) + float2(a);
        p = as_type<uint>(half2(clamp_half(s.x), clamp_half(s.y)));
    }
    return p;
}

static inline uint mod_recip(uint n, uint d, uint recip) {
    uint q = uint((ulong(n) * ulong(recip)) >> 32ul);
    uint r = n - q * d;
    if (d <= r) r -= d;
    if (d <= r) r -= d;
    return r;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint lidX = _lid.x;
    const uint lidY = _lid.y;
    const uint t0 = _ab.ud[4];
    const uint t1 = _ab.ud[5];

    uint tilePacked = as_type<uint>(_TEX(_Tbfr, t1 >> 5u).read(_gid.x >> 1u).x);
    uint outX = (tilePacked >> 16u) + lidY;
    uint outY = (tilePacked & 0xffffu) + (_gid.x & 1u);

    View bufMap = viewOf(_BUF((t1 + 96u) >> 5u));
    View bufCam = viewOf(_BUF((t1 + 64u) >> 5u));
    View bufSky = viewOf(_BUF((t0 + 3232u) >> 5u));

    int mapRes = int(ld(bufMap, 12u));
    float invMapRes = 1.0f / float(mapRes);
    float4 mapBounds = ld4f(bufMap, 256u);
    float2 camXY = float2(ldf(bufCam, 192u), ldf(bufCam, 196u));

    uint gridDim = ld(bufSky, 2780u);
    float gridDimF = float(gridDim);
    float halfExtent = ldf(bufSky, 2784u);
    float invGridDim = 1.0f / gridDimF;
    float maxBound = zmul(halfExtent, fma(invGridDim, 0.5f, 1.0f));

    float relPosY = fma(mapBounds.w - mapBounds.y, zmul(0.5f + float(int(outY)), invMapRes), mapBounds.y - camXY.y);
    float relPosX = fma(mapBounds.z - mapBounds.x, zmul(0.5f + float(int(outX)), invMapRes), mapBounds.x - camXY.x);
    float worldY = camXY.y + relPosY;
    float worldX = camXY.x + relPosX;

    bool inBounds = !(fabs(worldY) > maxBound) && !(fabs(worldX) > maxBound);
    if (!inBounds) {
        if (lidX == 0u) {
            _T2afw outTex = _TEX(_T2afw, (t1 + 32u) >> 5u);
            uint2 coord = uint2(outX, outY);
            for (uint sl = 0u; sl < 7u; ++sl) {
                outTex.write(float4(0.0f), coord, sl);
            }
        }
        return;
    }

    // Hammersley upper-hemisphere direction for sample lidX in 0..31.
    float fIdx = 0.5f + float(lidX);
    float dz = fma(-0.03125f, fIdx, 1.0f);
    float sinTheta = sqrt(fma(-0.0f - dz, dz, 1.0f));

    float rev = float(reverse_bits(lidX));
    float u = zmul(2.3283064e-10f, rev);
    float fracU = fma(2.3283064e-10f, rev, -0.0f - trunc(u));
    float wrapped = (fracU == 0.0f) ? fracU : (fracU - rint(fracU));
    float angle = wrapped * 6.2831855f;
    float absW = fabs(wrapped);
    float cosPhi = (absW == 0.25f) ? 0.0f : cos(angle);
    float sinPhi = (absW == 0.5f)  ? 0.0f : sin(angle);
    float dy = zmul(sinPhi, sinTheta);
    float dx = zmul(cosPhi, sinTheta);

    // Probe-grid bilinear lookup coordinates (uniform across lidX).
    uint tileRes = ld(bufSky, 2832u);
    uint r0 = uint(zmul(4294966800.0f, invGridDim));
    uint negD = uint(0u - gridDim);
    uint recip = r0 + uint((ulong(r0) * ulong(negD * r0)) >> 32ul);

    float invHalf = 1.0f / halfExtent;
    float gx = fma(gridDimF, fma(relPosX, invHalf, 1.0f), -0.5f);
    float gy = fma(gridDimF, fma(relPosY, invHalf, 1.0f), -0.5f);
    uint ix = uint(int(gx));
    uint iy = uint(int(gy));
    float fx = fract(gx); if (fx >= 1.0f) fx = 0.99999994f;
    float fy = fract(gy); if (fy >= 1.0f) fy = 0.99999994f;

    uint ix0 = mod_recip(ix, gridDim, recip);
    uint ix1 = mod_recip(ix + 1u, gridDim, recip);
    uint iy0 = mod_recip(iy, gridDim, recip);
    uint iy1 = mod_recip(iy + 1u, gridDim, recip);

    // Octahedral atlas UV inside each probe tile.
    float l1 = (fabs(dx) + dz) + fabs(dy);
    float invL1 = 1.0f / l1;
    float halfSin = zmul(0.5f, sinTheta);
    float octU = fma(zmul(halfSin, cosPhi - sinPhi), invL1, 0.5f);
    float octV = fma(zmul(halfSin, sinPhi + cosPhi), invL1, 0.5f);

    float tileResF = float(tileRes);
    float maxLocal = -0.5f + tileResF;
    float localU = med3_f32(zmul(octU, tileResF), 0.5f, maxLocal);
    float localV = med3_f32(zmul(octV, tileResF), 0.5f, maxLocal);
    float invAtlas = 1.0f / float(tileRes * gridDim);

    float u0 = zmul(fma(tileResF, float(int(ix0)), localV), invAtlas);
    float u1 = zmul(fma(tileResF, float(int(ix1)), localV), invAtlas);
    float v0 = zmul(fma(tileResF, float(int(iy0)), localU), invAtlas);
    float v1 = zmul(fma(tileResF, float(int(iy1)), localU), invAtlas);

    _T2fs skyTex = _TEX(_T2fs, (t0 + 2080u) >> 5u);
    sampler smp = _ab.ss[0].s;
    float3 c00 = skyTex.sample(smp, float2(u0, v0), level(0.0f)).xyz;
    float3 c10 = skyTex.sample(smp, float2(u1, v0), level(0.0f)).xyz;
    float3 c01 = skyTex.sample(smp, float2(u0, v1), level(0.0f)).xyz;
    float3 c11 = skyTex.sample(smp, float2(u1, v1), level(0.0f)).xyz;

    float omx = 1.0f - fx;
    float omy = 1.0f - fy;
    float w00 = zmul(omy, omx);
    float w10 = zmul(omy, fx);
    float w01 = zmul(omx, fy);
    float w11 = zmul(fy, fx);

    float3 rgb = fma(c11, w11, fma(c01, w01, fma(c10, w10, zmul(c00, w00))));

    View bufS0 = viewOf(_BUF((t0 + 192u) >> 5u));
    View bufS1 = viewOf(_BUF((t0 + 256u) >> 5u));
    float s0 = ldf(bufS0, 8u);
    float s1 = ldf(bufS0, 12u);
    float s2 = ldf(bufS1, 1832u);

    rgb = zmul(s1, zmul(s2, zmul(s0, rgb)));
    float3 wRGB = zmul(0.19634955f, rgb);
    float3 l0RGB = zmul(0.05538922f, rgb);

    // 2nd-order Spherical Harmonics basis functions.
    float shY    = zmul(0.488603f, dy);
    float shZ    = fma(-0.015268844f, fIdx, 0.488603f);
    float shX    = zmul(0.488603f, dx);
    float shXY   = zmul(zmul(1.092548f, dx), dy);
    float shYZ_f = fma(-0.034142125f, fIdx, 1.092548f);
    float shYZ   = zmul(shYZ_f, dy);
    float shXZ   = zmul(shYZ_f, dx);
    float shZ2   = fma(fma(fIdx, -0.029568f, 0.946176f), dz, -0.315392f);
    float shX2Y2 = zmul(0.546274f, fma(dx, dx, -0.0f - zmul(dy, dy)));

    // Pack the 28 channels into 14 half2 uints matching the exact output slice layout.
    uint p0  = pack_h2(l0RGB.x,              l0RGB.y);
    uint p1  = pack_h2(l0RGB.z,              zmul(wRGB.x, shX));
    uint p2  = pack_h2(zmul(wRGB.x, shY),    zmul(wRGB.y, shY));
    uint p3  = pack_h2(zmul(wRGB.z, shY),    zmul(wRGB.y, shX));
    uint p4  = pack_h2(zmul(wRGB.x, shZ),    zmul(wRGB.y, shZ));
    uint p5  = pack_h2(zmul(wRGB.z, shZ),    zmul(wRGB.z, shX));
    uint p6  = pack_h2(zmul(wRGB.x, shXZ),   zmul(wRGB.y, shXZ));
    uint p7  = pack_h2(zmul(wRGB.z, shXZ),   zmul(wRGB.x, shX2Y2));
    uint p8  = pack_h2(zmul(wRGB.x, shYZ),   zmul(wRGB.y, shYZ));
    uint p9  = pack_h2(zmul(wRGB.z, shYZ),   zmul(wRGB.y, shX2Y2));
    uint p10 = pack_h2(zmul(wRGB.x, shXY),   zmul(wRGB.y, shXY));
    uint p11 = pack_h2(zmul(wRGB.z, shXY),   zmul(wRGB.z, shX2Y2));
    uint p12 = pack_h2(zmul(wRGB.x, shZ2),   zmul(wRGB.y, shZ2));
    uint p13 = pack_h2(zmul(wRGB.z, shZ2),   0.0f);

    // Exact 5-stage fp16-clamped tree reduction across the 32 lanes of this simdgroup.
    p0  = reduce_h2_32(p0);
    p1  = reduce_h2_32(p1);
    p2  = reduce_h2_32(p2);
    p3  = reduce_h2_32(p3);
    p4  = reduce_h2_32(p4);
    p5  = reduce_h2_32(p5);
    p6  = reduce_h2_32(p6);
    p7  = reduce_h2_32(p7);
    p8  = reduce_h2_32(p8);
    p9  = reduce_h2_32(p9);
    p10 = reduce_h2_32(p10);
    p11 = reduce_h2_32(p11);
    p12 = reduce_h2_32(p12);
    p13 = reduce_h2_32(p13);

    if (lidX == 0u) {
        _T2afw outTex = _TEX(_T2afw, (t1 + 32u) >> 5u);
        uint2 coord = uint2(outX, outY);
        outTex.write(float4(float2(as_type<half2>(p0)),  float2(as_type<half2>(p1))),  coord, 0u);
        outTex.write(float4(float2(as_type<half2>(p2)),  float2(as_type<half2>(p3))),  coord, 1u);
        outTex.write(float4(float2(as_type<half2>(p4)),  float2(as_type<half2>(p5))),  coord, 2u);
        outTex.write(float4(float2(as_type<half2>(p6)),  float2(as_type<half2>(p7))),  coord, 3u);
        outTex.write(float4(float2(as_type<half2>(p8)),  float2(as_type<half2>(p9))),  coord, 4u);
        outTex.write(float4(float2(as_type<half2>(p10)), float2(as_type<half2>(p11))), coord, 5u);
        outTex.write(float4(float2(as_type<half2>(p12)), float2(as_type<half2>(p13))), coord, 6u);
    }
}
