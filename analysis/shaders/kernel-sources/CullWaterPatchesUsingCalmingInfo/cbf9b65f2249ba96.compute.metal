#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)

typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float _ldcf(constant _Buf *b, uint o) {
    return as_type<float>(_ldc(b->p, b->meta, o));
}

static inline float4 _ldcf4(constant _Buf *b, uint vecIdx) {
    uint o = vecIdx * 16u;
    return float4(
        as_type<float>(_ldc(b->p, b->meta, o)),
        as_type<float>(_ldc(b->p, b->meta, o + 4u)),
        as_type<float>(_ldc(b->p, b->meta, o + 8u)),
        as_type<float>(_ldc(b->p, b->meta, o + 12u)));
}

static inline _U4 _ldcu4(constant _Buf *b, uint vecIdx) {
    uint o = vecIdx * 16u;
    return _U4{
        _ldc(b->p, b->meta, o),
        _ldc(b->p, b->meta, o + 4u),
        _ldc(b->p, b->meta, o + 8u),
        _ldc(b->p, b->meta, o + 12u)};
}

static inline uint _atom_add_checked(constant _Buf *b, uint o, uint val) {
    return (ulong(o) + 4ul <= (b->meta & 0xfffffffful))
        ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(b->p + (o & ~3u)), val, memory_order_relaxed)
        : 0u;
}

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}

static inline float zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}

static inline float zmax0(float a) {
    return ((as_type<uint>(a) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, a);
}

static inline float zmin0(float a) {
    return ((as_type<uint>(a) & 0x7fffffffu) == 0u) ? a : fmin(0.0f, a);
}

static inline float sat(float x) {
    return fmin(fmax(x, 0.0f), 1.0f);
}

static inline float fract_clamped(float x) {
    float f = fract(x);
    return (f >= 1.0f) ? 0.99999994f : f;
}

static inline float med3(float a, float b, float c) {
    float mn = fmin(a, b);
    float mx = fmax(a, b);
    bool nan_ab = ((as_type<uint>(a) & 0x7fffffffu) > 0x7f800000u) || ((as_type<uint>(b) & 0x7fffffffu) > 0x7f800000u);
    return nan_ab ? fmin(mn, c) : fmax(mn, fmin(mx, c));
}

static inline float med3_zero(float a, float c) {
    float mn = fmin(a, 0.0f);
    float mx = fmax(a, 0.0f);
    bool nan_ac = ((as_type<uint>(a) & 0x7fffffffu) > 0x7f800000u) || ((as_type<uint>(c) & 0x7fffffffu) > 0x7f800000u);
    return nan_ac ? fmin(mn, c) : fmax(mn, fmin(mx, c));
}

static inline float3 bicubicYZW(
    _T2fs tex, sampler smp,
    float fx, float fy, float flX, float flY,
    float scaleU, float scaleV)
{
    float fx2 = mulz(fx, fx);
    float fx3 = mulz(fx2, fx);
    float omx = 1.0f - fx;
    float omx2 = mulz(omx, omx);
    float omx3 = mulz(omx2, omx);
    float gx = fma(3.0f, fx3, fma(-6.0f, fx2, 4.0f));
    float wx1 = mulz(0.16666667f, gx);
    float wx3 = mulz(0.16666667f, fx3);
    float wx01 = mulz(0.16666667f, fma(omx2, omx, gx));
    float wx23 = fma(-0.16666667f, gx, fma(-0.16666667f, omx3, 1.0f));

    float fy2 = mulz(fy, fy);
    float fy3 = mulz(fy2, fy);
    float omy = 1.0f - fy;
    float omy2 = mulz(omy, omy);
    float omy3 = mulz(omy2, omy);
    float gy = fma(3.0f, fy3, fma(-6.0f, fy2, 4.0f));
    float wy1 = mulz(0.16666667f, gy);
    float wy3 = mulz(0.16666667f, fy3);
    float wy01 = mulz(0.16666667f, fma(omy2, omy, gy));
    float wy23 = fma(-0.16666667f, gy, fma(-0.16666667f, omy3, 1.0f));

    float sx0 = fma(wx1, 1.0f / wx01, -0.5f + flX);
    float sx1 = fma(wx3, 1.0f / wx23, 1.5f + flX);
    float sy0 = fma(wy1, 1.0f / wy01, -0.5f + flY);
    float sy1 = fma(wy3, 1.0f / wy23, 1.5f + flY);

    float u0 = mulz(sx0, scaleU);
    float u1 = mulz(sx1, scaleU);
    float v0 = mulz(sy0, scaleV);
    float v1 = mulz(sy1, scaleV);

    float3 t00 = tex.sample(smp, float2(u0, v0), level(0.0f)).yzw;
    float3 t01 = tex.sample(smp, float2(u0, v1), level(0.0f)).yzw;
    float3 t10 = tex.sample(smp, float2(u1, v0), level(0.0f)).yzw;
    float3 t11 = tex.sample(smp, float2(u1, v1), level(0.0f)).yzw;

    float3 r0 = float3(
        fma(t10.x, wx23, mulz(t00.x, wx01)),
        fma(t10.y, wx23, mulz(t00.y, wx01)),
        fma(t10.z, wx23, mulz(t00.z, wx01)));
    float3 r1 = float3(
        fma(t11.x, wx23, mulz(t01.x, wx01)),
        fma(t11.y, wx23, mulz(t01.y, wx01)),
        fma(t11.z, wx23, mulz(t01.z, wx01)));
    return float3(
        fma(r1.x, wy23, mulz(r0.x, wy01)),
        fma(r1.y, wy23, mulz(r0.y, wy01)),
        fma(r1.z, wy23, mulz(r0.z, wy01)));
}

static inline float frustumPlaneEval(float4 p, float minX, float minY, float minZ, float sizeX, float sizeY, float sizeZ) {
    float c = fma(p.x, minX, fma(p.y, minY, fma(p.z, minZ, p.w)));
    float dx = zmax0(mulz(p.x, sizeX));
    float dy = zmax0(mulz(p.y, sizeY));
    float dz = zmax0(mulz(p.z, sizeZ));
    return ((dx + c) + dy) + dz;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint sgCounts[2];
    threadgroup uint sharedBase;

    uint gBase = _ab.ud[4];
    uint lBase = _ab.ud[5];

    // Load patch count (uniform across threadgroup).
    constant _Buf *inCounterBuf = _BUF((lBase + 256u) >> 5u);
    uint patchCount = _ldc(inCounterBuf->p, inCounterBuf->meta, 4u);

    uint tgBase = _gid.x << 6u;
    if (tgBase >= patchCount) {
        return;
    }

    uint patchIdx = tgBase + _flat;
    bool active = (patchIdx < patchCount);

    uint survives = 0u;
    float patchX = 0.0f;
    float patchY = 0.0f;

    if (active) {
        // Read input patch descriptor
        float4 patchVal = _TEX(_Tbfr, lBase >> 5u).read(patchIdx);
        patchX = patchVal.x;
        patchY = patchVal.y;
        uint pxBits = as_type<uint>(patchX);
        uint pyBits = as_type<uint>(patchY);

        uint bodyIdx = pyBits & 16383u;
        uint lodShift = (pyBits >> 26u) & 15u;
        uint patchCellSize = 1u << ((3u + lodShift) & 31u);

        constant _Buf *bodyBuf = _BUF((lBase + 32u) >> 5u);
        uint bodyOff = bodyIdx * 84u;
        uint body56 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 56u);
        uint body60 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 60u);
        uint body64 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 64u);
        float originX = _ldcf(bodyBuf, bodyOff + 16u);
        float originY = _ldcf(bodyBuf, bodyOff + 20u);
        float baseMinZ = _ldcf(bodyBuf, bodyOff + 24u);
        float baseMaxZ = _ldcf(bodyBuf, bodyOff + 36u);
        uint bodyFlags = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 40u);

        constant _Buf *cbCull = _BUF((lBase + 384u) >> 5u);
        _U4 cull0 = _ldcu4(cbCull, 0u);
        float gridScale = as_type<float>(cull0.y);

        uint coordX = ((pxBits >> 16u) << 3u) << (lodShift & 31u);
        uint coordY = ((pxBits << 3u) & 524280u) << (lodShift & 31u);

        uint bodyMinY = ((body64 >> 24u) & 255u) | (((body60 << 8u) >> 8u & 255u) << 8u) | (((body60 << 8u) >> 16u & 255u) << 16u);
        uint body60hi = body60 >> 16u;
        uint bodyMinX = ((body64 >> 16u) & 255u) | ((body60hi & 255u) << 8u) | (((body60hi >> 8u) & 255u) << 16u) | (((body60hi >> 16u) & 255u) << 24u);

        float fBodyMinY = float(bodyMinY);
        float fBodyMinX = float(bodyMinX);
        float minY = fma(gridScale, float(coordY) - fBodyMinY, originY);
        float maxY = fma(gridScale, float(coordY + patchCellSize) - fBodyMinY, originY);
        float minX = fma(gridScale, float(coordX) - fBodyMinX, originX);
        float maxX = fma(gridScale, float(coordX + patchCellSize) - fBodyMinX, originX);

        uint calmingPolyIdx = body56 & 65535u;
        bool isDynamicOcean = (bodyFlags < 33554432u);

        constant _Buf *cbView = _BUF((lBase + 352u) >> 5u);
        float4 view12 = _ldcf4(cbView, 12u);
        float camX = view12.x;
        float camY = view12.y;

        _U4 cull1 = _ldcu4(cbCull, 1u);
        bool useConstDisp = (cull1.w == 0u);
        float maxZ = baseMaxZ;
        float disp = 0.0f;

        if (isDynamicOcean) {
            constant _Buf *cbWater = _BUF((gBase + 4768u) >> 5u);
            float4 w31 = _ldcf4(cbWater, 31u);
            float4 w32 = _ldcf4(cbWater, 32u);

            float relX = fma(maxX + minX, 0.5f, -0.0f - camX);
            float relY = fma(maxY + minY, 0.5f, -0.0f - camY);

            float invW32x = 1.0f / w32.x;
            float invW32y = 1.0f / w32.y;
            float uNorm = mulz(relX - w31.z, invW32x);
            float vNorm = mulz(relY - w31.w, invW32y);

            float ax = fabs(fma(uNorm, 2.0f, -1.0f));
            float ay = fabs(fma(vNorm, 2.0f, -1.0f));
            float edgeT = sat(mulz(5.0000005f, -0.8f + sat(zmax(ax, ay))));
            float edgeFade = mulz(mulz(edgeT, edgeT), fma(edgeT, -2.0f, 3.0f));

            float3 calmed = float3(0.0f);
            if (edgeFade < 1.0f) {
                float u0 = mulz(0.5f, uNorm);
                float v0 = (1.0f - vNorm) * 0.5f;
                float tx = fma(u0, w32.x, -0.5f);
                float ty = fma(v0, w32.y, -0.5f);
                float flX = floor(tx);
                float flY = floor(ty);
                float fx = fma(w32.x, u0, -0.5f - flX);
                float fy = fract_clamped(ty);
                float3 s0 = bicubicYZW(
                    _TEX(_T2fs, (gBase + 1536u) >> 5u), _ab.ss[0].s,
                    fx, fy, flX, flY, invW32x * 2.0f, invW32y * 2.0f);
                float w0 = 1.0f - edgeFade;
                calmed = float3(mulz(s0.x, w0), mulz(s0.y, w0), mulz(s0.z, w0));
            }

            float4 w30 = _ldcf4(cbWater, 30u);
            if (edgeFade > 0.0f) {
                float invW31x = 1.0f / w31.x;
                float invW31y = 1.0f / w31.y;
                float u1 = mulz(relX - w30.z, invW31x);
                float v1 = fma(-0.0f - (relY - w30.w), invW31y, 1.0f);
                float tx = fma(w32.z, u1, -0.5f);
                float ty = fma(w32.w, v1, -0.5f);
                float fx = fract_clamped(tx);
                float fy = fract_clamped(ty);
                float flX = floor(tx);
                float flY = floor(ty);
                float3 s1 = bicubicYZW(
                    _TEX(_T2fs, (gBase + 1280u) >> 5u), _ab.ss[0].s,
                    fx, fy, flX, flY, 1.0f / w32.z, 1.0f / w32.w);
                calmed = float3(
                    fma(s1.x, edgeFade, calmed.x),
                    fma(s1.y, edgeFade, calmed.y),
                    fma(s1.z, edgeFade, calmed.z));
            }

            float cx = fma(calmed.x, 2.0f, -1.0f);
            float cz = fma(calmed.z, 2.0f, -1.0f);
            float mag = sqrt(fma(cz, cz, mulz(cx, cx)));
            uint cyByte = uint(mulz(255.0f, calmed.y));
            uint cyTop = cyByte >> 6u;

            float zeroScale = (w30.y == 0.0f) ? 1.0f : 0.0f;
            float foamFactor = mulz(zeroScale, sat(mulz(1.1860465f, -0.15686275f + mag)));

            float waveLenFrac;
            uint waveFlag;
            if (cyTop == 3u) {
                waveFlag = (cyByte >> 5u) & 1u;
                waveLenFrac = mulz(7.96875f, calmed.y);
            } else {
                waveFlag = (cyTop == 0u) ? 1u : 0u;
                waveLenFrac = mulz(3.984375f, calmed.y);
            }

            float4 w35 = _ldcf4(cbWater, 35u);
            float w35Sel = (cyTop == 3u) ? w35.w : ((cyTop == 2u) ? w35.z : ((cyTop == 1u) ? w35.y : w35.x));
            float waveAngle = fma(fract_clamped(waveLenFrac), 60.0f, -5.0f);
            if (waveFlag == 0u) {
                waveAngle = _ldcf(cbWater, 33u * 16u + 8u) + waveAngle;
            }
            float foamOut = (51.649773f >= mulz(waveAngle, w35Sel)) ? foamFactor : 0.0f;

            // Second cascade calming/depth map
            float4 w27 = _ldcf4(cbWater, 27u);
            float u2Norm = mulz(relX - w27.z, 1.0f / w27.x);
            float v2Norm = mulz(relY - w27.w, 1.0f / w27.y);
            float ax2 = fabs(fma(u2Norm, 2.0f, -1.0f));
            float ay2 = fabs(fma(v2Norm, 2.0f, -1.0f));
            float edgeT2 = sat(mulz(5.0000005f, -0.8f + sat(zmax(ax2, ay2))));
            float edgeFade2 = mulz(mulz(edgeT2, edgeT2), fma(-2.0f, edgeT2, 3.0f));

            float bedDepth = 0.0f;
            if (edgeFade2 < 1.0f) {
                float d0 = _TEX(_T2fs, (gBase + 2688u) >> 5u).sample(_ab.ss[1].s, float2(u2Norm, 1.0f - v2Norm), level(0.0f)).x;
                bedDepth = mulz(d0, 1.0f - edgeFade2);
            }
            if (edgeFade2 > 0.0f) {
                float4 w28 = _ldcf4(cbWater, 28u);
                float u2c = mulz(relX - w28.z, 1.0f / w28.x);
                float v2c = fma(-0.0f - (relY - w28.w), 1.0f / w28.y, 1.0f);
                float d1 = _TEX(_T2fs, (gBase + 4384u) >> 5u).sample(_ab.ss[1].s, float2(u2c, v2c), level(0.0f)).x;
                bedDepth = fma(d1, edgeFade2, bedDepth);
            }

            // World-space wave/calming lookup
            float4 w25 = _ldcf4(cbWater, 25u);
            float4 w26 = _ldcf4(cbWater, 26u);
            float4 w2 = _ldcf4(cbWater, 2u);
            float4 w3 = _ldcf4(cbWater, 3u);
            float4 w1 = _ldcf4(cbWater, 1u);

            maxZ = fma(1.7f, foamOut, baseMaxZ);

            float uvW_x = sat(fma(relX, w25.x, w25.z));
            float uvW_y = sat(fma(relY, w25.y, w25.w));
            float4 s2159 = _TEX(_T2fs, (gBase + 3456u) >> 5u).sample(_ab.ss[0].s, float2(uvW_x, uvW_y), level(0.0f));
            float s2094x = _TEX(_T2fs, (gBase + 832u) >> 5u).sample(_ab.ss[2].s, float2(uvW_x, uvW_y), level(0.0f)).x;

            float gX = zmin(fma(w26.x, sat(zmax(uvW_x, uvW_x)), -0.5f), w26.x + -1.0f);
            float gY = zmin(fma(w26.y, sat(zmax(uvW_y, uvW_y)), -0.5f), w26.y + -1.0f);
            float gFx = fract_clamped(gX);
            float gFy = fract_clamped(gY);
            float gU = mulz(w26.z, 0.5f + floor(gX));
            float gV = mulz(w26.w, 0.5f + floor(gY));

            float4 gathY = _TEX(_T2fs, (gBase + 800u) >> 5u).gather(_ab.ss[0].s, float2(gU, gV), int2(0), component::y);
            float4 gathX = _TEX(_T2fs, (gBase + 800u) >> 5u).gather(_ab.ss[0].s, float2(gU, gV), int2(0), component::x);

            float angTurn = mulz(w3.z, 0.15915494f);
            float angFrac = fma(w3.z, 0.15915494f, -0.0f - trunc(angTurn));
            float angWrap = (angFrac == 0.0f) ? angFrac : (angFrac - rint(angFrac));
            float angRad = angWrap * 6.2831855f;
            float angAbs = fabs(angWrap);
            float sinA = (angAbs == 0.5f) ? 0.0f : sin(angRad);
            float cosA = (angAbs == 0.25f) ? 0.0f : cos(angRad);

            float calmBlend = fma(w3.y, s2159.z - s2159.w, s2159.w);
            float waterDepth = zmax0(mulz(1600.0f, s2094x - bedDepth));

            float gy0 = fma(gathY.y - gathY.x, gFx, gathY.x);
            float gy1 = fma(gathY.z - gathY.w, gFx, gathY.w);
            float gyVal = fma(gy0 - gy1, gFy, gy1);
            float gySat = sat(zmax(gyVal, gyVal));

            float gx0 = fma(gathX.y - gathX.x, gFx, gathX.x);
            float gx1 = fma(gathX.z - gathX.w, gFx, gathX.w);
            float gxVal = fma(gx0 - gx1, gFy, gx1);

            float dirX = fma(s2159.x, 2.0f, -1.0f);
            float dirY = fma(s2159.y, 2.0f, -1.0f);
            float dotDir = fma(dirY, cosA, -0.0f - mulz(dirX, sinA));
            float calmAmt = fma(w2.z, sat(1.0f - dotDir), w2.w);
            float calmClamped = med3(calmAmt, w3.x, 1.0f);

            int lutIdx = int(mulz(15.0f, gySat));
            uint lutSlot0 = uint(5 + lutIdx);
            uint lutSlot1 = uint(5 + lutIdx + ((lutIdx < 15) ? 1 : 0));
            float lut0x = _ldcf(cbWater, lutSlot0 * 16u);
            float lut0y = _ldcf(cbWater, lutSlot0 * 16u + 4u);
            float lut1x = _ldcf(cbWater, lutSlot1 * 16u);
            float lut1y = _ldcf(cbWater, lutSlot1 * 16u + 4u);
            float lutT = sat(fma(15.0f, gyVal, -0.0f - float(lutIdx)));
            float lutX = fma(lut1x - lut0x, lutT, lut0x);
            float lutY = fma(lut1y - lut0y, lutT, lut0y);

            float w1x = w1.x;
            float w1y = w1.y;
            float w1z = w1.z;
            float invW1x = 1.0f / zmax(0.0001f, w1x);
            float invW1y = 1.0f / zmax(0.0001f, w1y);
            float invW1z = 1.0f / zmax(0.0001f, w1z);

            float ampZ = mulz(mulz(w1z, lutY), calmClamped);
            float ampY = mulz(mulz(w1y, lutX), calmClamped);
            float ampZ_c = mulz(ampZ, 1.0f - calmBlend);
            float ampY_c = mulz(ampY, fma(calmBlend, -0.5f, 1.0f));
            float ampX_c = mulz(w1x, gxVal);

            float dZ = med3_zero(waterDepth, ampZ_c);
            float rem1 = fma(-0.0f - ampZ, 1.0f - calmBlend, waterDepth);
            float dY = med3_zero(rem1, ampY_c);
            float rem2 = fma(-0.0f - ampY, fma(calmBlend, -0.5f, 1.0f), rem1);
            float dX = med3_zero(rem2, ampX_c);

            float foamPad = (foamOut > 0.0f) ? as_type<float>(1066611507u) : 0.0f;
            minX = minX - foamPad;
            minY = minY - foamPad;
            maxX = foamPad + maxX;
            maxY = foamPad + maxY;

            float fZ = sat(mulz(dZ, invW1z));
            float fY = sat(mulz(dY, invW1y));
            float fX = sat(mulz(dX, invW1x));
            float baseDisp = fma(w1z, fZ, fma(w1x, fX, mulz(w1y, fY)));

            if (useConstDisp) {
                disp = as_type<float>(cull1.z) + baseDisp;
            } else {
                float t3023 = _TEX(_T2fs, (lBase + 128u) >> 5u).read(uint2(0u, 0u), 0u).x;
                float t103 = _TEX(_T2fs, (lBase + 160u) >> 5u).read(uint2(0u, 0u), 0u).x;
                disp = zmax(t3023, t103) + baseDisp;
            }
        } else {
            if (uint(bodyFlags + 4127195136u) < 134217728u) {
                disp = useConstDisp
                    ? as_type<float>(cull1.z)
                    : _TEX(_T2fs, (lBase + 160u) >> 5u).read(uint2(0u, 0u), 0u).x;
            }
        }

        // Frustum culling against 6 planes
        float minZ = baseMinZ - disp;
        float topZ = maxZ + disp;
        float sizeX = maxX - minX;
        float sizeY = maxY - minY;
        float sizeZ = topZ - minZ;

        float4 p0 = _ldcf4(cbCull, 2u);
        float4 p1 = _ldcf4(cbCull, 3u);
        float4 p2 = _ldcf4(cbCull, 4u);
        float4 p3 = _ldcf4(cbCull, 5u);
        float4 p4 = _ldcf4(cbCull, 6u);
        float4 p5 = _ldcf4(cbCull, 7u);

        uint signBits =
            as_type<uint>(frustumPlaneEval(p0, minX, minY, minZ, sizeX, sizeY, sizeZ)) |
            as_type<uint>(frustumPlaneEval(p1, minX, minY, minZ, sizeX, sizeY, sizeZ)) |
            as_type<uint>(frustumPlaneEval(p2, minX, minY, minZ, sizeX, sizeY, sizeZ)) |
            as_type<uint>(frustumPlaneEval(p3, minX, minY, minZ, sizeX, sizeY, sizeZ)) |
            as_type<uint>(frustumPlaneEval(p4, minX, minY, minZ, sizeX, sizeY, sizeZ)) |
            as_type<uint>(frustumPlaneEval(p5, minX, minY, minZ, sizeX, sizeY, sizeZ));

        bool inFrustum = ((signBits >> 31u) == 0u);

        if (inFrustum) {
            bool hizVisible = true;
            if (cull0.z != 0u) {
                // Hi-Z occlusion test
                float4 m0 = _ldcf4(cbView, 22u);
                float4 m1 = _ldcf4(cbView, 23u);
                float4 m2 = _ldcf4(cbView, 24u);
                float4 m3 = _ldcf4(cbView, 25u);

                float zx0 = mulz(m0.z, minX), wx0 = mulz(m0.w, minX);
                float zx1 = mulz(m0.z, maxX), wx1 = mulz(m0.w, maxX);

                float z00 = fma(m1.z, minY, zx0), w00 = fma(m1.w, minY, wx0);
                float z10 = fma(m1.z, minY, zx1), w10 = fma(m1.w, minY, wx1);
                float z01 = fma(m1.z, maxY, zx0), w01 = fma(m1.w, maxY, wx0);
                float z11 = fma(m1.z, maxY, zx1), w11 = fma(m1.w, maxY, wx1);

                float cz0 = m3.z + fma(m2.z, minZ, z00), cw0 = m3.w + fma(m2.w, minZ, w00);
                float cz1 = m3.z + fma(m2.z, minZ, z10), cw1 = m3.w + fma(m2.w, minZ, w10);
                float cz2 = m3.z + fma(m2.z, minZ, z01), cw2 = m3.w + fma(m2.w, minZ, w01);
                float cz3 = m3.z + fma(m2.z, minZ, z11), cw3 = m3.w + fma(m2.w, minZ, w11);
                float cz4 = m3.z + fma(m2.z, topZ, z00), cw4 = m3.w + fma(m2.w, topZ, w00);
                float cz5 = m3.z + fma(m2.z, topZ, z10), cw5 = m3.w + fma(m2.w, topZ, w10);
                float cz6 = m3.z + fma(m2.z, topZ, z01), cw6 = m3.w + fma(m2.w, topZ, w01);
                float cz7 = m3.z + fma(m2.z, topZ, z11), cw7 = m3.w + fma(m2.w, topZ, w11);

                bool allBehindNear =
                    !(cz0 > cw0) && !(cz1 > cw1) && !(cz2 > cw2) && !(cz3 > cw3) &&
                    !(cz4 > cw4) && !(cz5 > cw5) && !(cz6 > cw6) && !(cz7 > cw7);

                if (allBehindNear) {
                    float iw0 = 1.0f / cw0, iw1 = 1.0f / cw1, iw2 = 1.0f / cw2, iw3 = 1.0f / cw3;
                    float iw4 = 1.0f / cw4, iw5 = 1.0f / cw5, iw6 = 1.0f / cw6, iw7 = 1.0f / cw7;

                    float maxNDCZ = zmax(mulz(cz0, iw0), -1.0f);
                    maxNDCZ = zmax(maxNDCZ, mulz(cz1, iw1));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz2, iw2));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz3, iw3));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz4, iw4));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz5, iw5));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz6, iw6));
                    maxNDCZ = zmax(maxNDCZ, mulz(cz7, iw7));

                    float xx0 = mulz(m0.x, minX), xx1 = mulz(m0.x, maxX);
                    float yx0 = mulz(m0.y, minX), yx1 = mulz(m0.y, maxX);

                    float x00 = fma(minY, m1.x, xx0), x10 = fma(minY, m1.x, xx1);
                    float x01 = fma(maxY, m1.x, xx0), x11 = fma(maxY, m1.x, xx1);
                    float y00 = fma(minY, m1.y, yx0), y10 = fma(minY, m1.y, yx1);
                    float y01 = fma(maxY, m1.y, yx0), y11 = fma(maxY, m1.y, yx1);

                    float nx0 = mulz(m3.x + fma(minZ, m2.x, x00), iw0);
                    float nx1 = mulz(m3.x + fma(minZ, m2.x, x10), iw1);
                    float nx2 = mulz(m3.x + fma(minZ, m2.x, x01), iw2);
                    float nx3 = mulz(m3.x + fma(minZ, m2.x, x11), iw3);
                    float nx4 = mulz(m3.x + fma(topZ, m2.x, x00), iw4);
                    float nx5 = mulz(m3.x + fma(topZ, m2.x, x10), iw5);
                    float nx6 = mulz(m3.x + fma(topZ, m2.x, x01), iw6);
                    float nx7 = mulz(m3.x + fma(topZ, m2.x, x11), iw7);

                    float ny0 = mulz(m3.y + fma(minZ, m2.y, y00), iw0);
                    float ny1 = mulz(m3.y + fma(minZ, m2.y, y10), iw1);
                    float ny2 = mulz(m3.y + fma(minZ, m2.y, y01), iw2);
                    float ny3 = mulz(m3.y + fma(minZ, m2.y, y11), iw3);
                    float ny4 = mulz(m3.y + fma(topZ, m2.y, y00), iw4);
                    float ny5 = mulz(m3.y + fma(topZ, m2.y, y10), iw5);
                    float ny6 = mulz(m3.y + fma(topZ, m2.y, y01), iw6);
                    float ny7 = mulz(m3.y + fma(topZ, m2.y, y11), iw7);

                    float minNDCX = zmax(-1.0f, zmin(zmin(zmin(zmin(zmin(zmin(zmin(nx0, nx1), nx2), nx3), nx4), nx5), nx6), nx7));
                    float maxNDCX = zmin( 1.0f, zmax(zmax(zmax(zmax(zmax(zmax(zmax(nx0, nx1), nx2), nx3), nx4), nx5), nx6), nx7));
                    float minNDCY = zmax(-1.0f, zmin(zmin(zmin(zmin(zmin(zmin(zmin(ny0, ny1), ny2), ny3), ny4), ny5), ny6), ny7));
                    float maxNDCY = zmin( 1.0f, zmax(zmax(zmax(zmax(zmax(zmax(zmax(ny0, ny1), ny2), ny3), ny4), ny5), ny6), ny7));

                    _T2fs hizTex = _TEX(_T2fs, (lBase + 192u) >> 5u);
                    uint hizW_u = is_null_texture(hizTex) ? 65536u : (((hizTex.get_width(0u) - 1u) & 65535u) + 1u);
                    uint hizH_u = is_null_texture(hizTex) ? 65536u : (((hizTex.get_height(0u) - 1u) & 65535u) + 1u);
                    float hizW = float(int(float(int(hizW_u))));
                    float hizH = float(int(float(int(hizH_u))));

                    float pxMinX = floor(mulz(hizW, fma(minNDCX, 0.5f, 0.5f)));
                    float pxMaxX = ceil(mulz(hizW, fma(maxNDCX, 0.5f, 0.5f)));
                    float pxMinY = floor(mulz(hizH, fma(maxNDCY, -0.5f, 0.5f)));
                    float pxMaxY = ceil(mulz(hizH, fma(minNDCY, -0.5f, 0.5f)));

                    float maxDim = zmax(pxMaxX - pxMinX, pxMaxY - pxMinY);
                    float mipHi = zmax0(-1.0f + ceil(log2(maxDim)));
                    float mipLo = zmax0(-1.0f + mipHi);

                    float scale = exp2(-0.0f - mipLo);
                    int ix0 = int(floor(mulz(scale, pxMinX)));
                    int iy0 = int(floor(mulz(scale, pxMinY)));
                    int ix1 = int(ceil(mulz(scale, pxMaxX)));
                    int iy1 = int(ceil(mulz(scale, pxMaxY)));
                    int spanX = ix1 - ix0;
                    int spanY = iy1 - iy0;
                    float mipF = mipLo;

                    if (spanX >= 5 || spanY >= 5) {
                        mipF = mipHi;
                        scale = exp2(-0.0f - mipHi);
                        ix0 = int(floor(mulz(scale, pxMinX)));
                        iy0 = int(floor(mulz(scale, pxMinY)));
                        ix1 = int(ceil(mulz(scale, pxMaxX)));
                        iy1 = int(ceil(mulz(scale, pxMaxY)));
                        spanX = ix1 - ix0;
                        spanY = iy1 - iy0;
                    }

                    float minDepth = 1.0f;
                    if (spanX > 0 && spanY > 0) {
                        float mipW = floor(mulz(scale, hizW));
                        float mipH = floor(mulz(scale, hizH));
                        float uvX = mulz(0.5f + float(ix0), 1.0f / mipW);
                        float uvY = mulz(0.5f + float(iy0), 1.0f / mipH);
                        uint mipU = uint(rint(fmax(mipF, 0.0f)));

                        uint tw = is_null_texture(hizTex) ? 0u : hizTex.get_width(mipU);
                        uint th = is_null_texture(hizTex) ? 0u : hizTex.get_height(mipU);
                        float ftw = float(tw), fth = float(th);
                        float maxTx = ftw - 1.0f, maxTy = fth - 1.0f;
                        float baseTx = floor(uvX * ftw - 0.5f);
                        float baseTy = floor(uvY * fth - 0.5f);

                        int limX = min(spanX, 4);
                        int limY = min(spanY, 4);
                        uint tx0 = uint(int(fmin(fmax(baseTx,        0.0f), maxTx)));
                        uint tx1 = uint(int(fmin(fmax(baseTx + 1.0f, 0.0f), maxTx)));
                        uint tx2 = uint(int(fmin(fmax(baseTx + 2.0f, 0.0f), maxTx)));
                        uint tx3 = uint(int(fmin(fmax(baseTx + 3.0f, 0.0f), maxTx)));
                        for (int j = 0; j < limY; ++j) {
                            uint ty = uint(int(fmin(fmax(baseTy + float(j), 0.0f), maxTy)));
                            minDepth = zmin(minDepth, hizTex.read(uint2(tx0, ty), mipU).x);
                            if (limX > 1) minDepth = zmin(minDepth, hizTex.read(uint2(tx1, ty), mipU).x);
                            if (limX > 2) minDepth = zmin(minDepth, hizTex.read(uint2(tx2, ty), mipU).x);
                            if (limX > 3) minDepth = zmin(minDepth, hizTex.read(uint2(tx3, ty), mipU).x);
                        }
                    }

                    hizVisible = (maxNDCZ >= minDepth);
                }
            }

            if (hizVisible) {
                survives = 1u;
                if (calmingPolyIdx != 65535u) {
                    constant _Buf *polyBuf = _BUF((lBase + 64u) >> 5u);
                    uint polyOff = calmingPolyIdx * 496u;
                    uint numPlanes = _ldc(polyBuf->p, polyBuf->meta, polyOff + 480u);
                    if (numPlanes != 0u) {
                        float relMinX = minX - camX;
                        float relMinY = minY - camY;
                        for (uint pi = 0u; ; ) {
                            uint pOff = polyOff + 240u + pi * 48u;
                            float nx = _ldcf(polyBuf, pOff);
                            float ny = _ldcf(polyBuf, pOff + 4u);
                            float nd = _ldcf(polyBuf, pOff + 8u);
                            float eval = fma(relMinX, nx, fma(relMinY, ny, nd));
                            float ex = zmin0(mulz(sizeX, nx));
                            float ey = zmin0(mulz(sizeY, ny));
                            if (0.0f < ((ex + eval) + ey)) {
                                survives = 0u;
                                break;
                            }
                            pi += 1u;
                            if (pi >= numPlanes) {
                                survives = 1u;
                                break;
                            }
                            if (pi >= 4096u) {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2-barrier threadgroup compaction using native Metal simdgroup ops
    uint lanePrefix = simd_prefix_exclusive_sum(survives);
    uint sgSum = simd_sum(survives);
    if (_lane == 0u) {
        sgCounts[_sg] = sgSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = sgCounts[0] + sgCounts[1];
    if (total == 0u) {
        return;
    }

    if (_flat == 0u) {
        constant _Buf *outCounterBuf = _BUF((lBase + 224u) >> 5u);
        constant _Buf *indirectArgsBuf = _BUF((lBase + 288u) >> 5u);
        sharedBase = _atom_add_checked(outCounterBuf, 4u, total);
        _atom_add_checked(indirectArgsBuf, 0u, (total + 63u) >> 6u);
        _atom_add_checked(indirectArgsBuf, 32u, total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (survives != 0u) {
        uint outIdx = sharedBase + ((_sg == 1u) ? sgCounts[0] : 0u) + lanePrefix;
        _TEX(_Tbfw, (lBase + 320u) >> 5u).write(float4(patchX, patchY, 0.0f, 0.0f), outIdx);
    }
}
