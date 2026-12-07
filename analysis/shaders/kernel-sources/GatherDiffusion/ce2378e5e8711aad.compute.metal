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

struct View { device uint *p; uint n; };
static inline View view(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ldu(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.n) ? (v.p + i) : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(View v, uint o) { return as_type<float>(ldu(v, o)); }
static inline float4 rowf(View v, uint r) {
    uint base = r << 2u;
    if (base + 4u <= v.n) {
        return *reinterpret_cast<device float4 *>(v.p + base);
    }
    return float4(ldf(v, r * 16u), ldf(v, r * 16u + 4u), ldf(v, r * 16u + 8u), ldf(v, r * 16u + 12u));
}
static inline uint4 rowu(View v, uint r) {
    uint base = r << 2u;
    if (base + 4u <= v.n) {
        return *reinterpret_cast<device uint4 *>(v.p + base);
    }
    return uint4(ldu(v, r * 16u), ldu(v, r * 16u + 4u), ldu(v, r * 16u + 8u), ldu(v, r * 16u + 12u));
}

static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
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
static inline float zselfmax(float a) {
    return ((as_type<uint>(a) & 0x7fffffffu) == 0u) ? a : fmax(a, a);
}
static inline bool isNaN(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline float med3f(float a, float b, float c) {
    float mn = fmin(a, b);
    float mx = fmax(a, b);
    return (isNaN(a) || isNaN(b) || isNaN(c)) ? fmin(mn, c) : fmax(mn, fmin(mx, c));
}

static inline float evalCloudLayer(
    View bFog, uint baseRow, float4 r149, float cov, float cloudH,
    float n1x, float n1y, float n2x, float n2y, float n3x, float n3y)
{
    float4 r0  = rowf(bFog, baseRow + 0u);
    float4 r1  = rowf(bFog, baseRow + 1u);
    float4 r2  = rowf(bFog, baseRow + 2u);
    float4 rLo = rowf(bFog, baseRow + 3u);
    float4 rHi = rowf(bFog, baseRow + 4u);

    float t  = sat(fma(cloudH, r2.w, r2.z));
    float s0 = fma(rHi.x, n1y, zmul(rLo.x, n1x));
    float s1 = fma(rHi.y, n2y, zmul(rLo.y, n2x));
    float s2 = fma(rHi.z, n3y, zmul(rLo.z, n3x));

    float w0 = fma(r1.x - r0.x, t, r0.x);
    float w1 = fma(r1.y - r0.y, t, r0.y);
    float w2 = fma(r1.z - r0.z, t, r0.z);
    float w3 = fma(r1.w - r0.w, t, r0.w);

    float noise = fma(s2, w2, fma(s0, w0, zmul(s1, w1)));
    float base  = fma(rHi.w - rLo.w, cov, rLo.w);
    float amp   = zmul(w3, sat(zmul(r2.x, cov)));
    float d0    = zmax0(zmul(amp, base + noise));
    float edge  = fma(r149.w - r149.z, sat(fma(fabs(cov - d0), r149.y, r149.x)), r149.z);
    return zmul(edge, d0);
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::sample> _T3fs;
typedef texture3d<float, access::read_write> _T3fw;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint3 _lid [[thread_position_in_threadgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint tgOr[4];

    uint base0 = _ab.ud[4];
    uint base1 = _ab.ud[5];

    uint vx = (_gid.x << 2u) + _lid.x;
    uint vy = (_gid.y << 2u) + _lid.y;
    uint vz = (_gid.z << 2u) + _lid.z;

    View bCam       = view(_BUF((base0 + 256u) >> 5u));
    View bFrame     = view(_BUF((base0 + 288u) >> 5u));
    View bFrustum   = view(_BUF(base1 >> 5u));
    View bFog       = view(_BUF((base0 + 3232u) >> 5u));
    View bCamPos    = view(_BUF((base1 + 64u) >> 5u));
    View bAtmo      = view(_BUF((base0 + 3168u) >> 5u));
    View bVolLights = view(_BUF((base0 + 3200u) >> 5u));

    float fx0 = ldf(bFrustum, 16u), fy0 = ldf(bFrustum, 20u), fz0 = ldf(bFrustum, 24u);
    float fx1 = ldf(bFrustum, 28u), fy1 = ldf(bFrustum, 32u), fz1 = ldf(bFrustum, 36u);
    float fx2 = ldf(bFrustum, 40u), fy2 = ldf(bFrustum, 44u), fz2 = ldf(bFrustum, 48u);
    float maxDepth = ldf(bFrustum, 52u);

    uint frameIdx = ldu(bFrame, 1520u);

    float depthExpScale = ldf(bCam, 592u);
    float depthNorm     = ldf(bCam, 596u);
    float camX          = ldf(bCam, 600u);
    float camY          = ldf(bCam, 604u);

    float4 r145 = rowf(bFog, 145u);
    float planetR  = r145.z;
    float maxRayD  = r145.w;
    float4 r62     = rowf(bFog, 62u);
    float cloudBot = r62.x;
    float cloudTop = r62.y;
    float cloudInvH = r62.z;
    float farDist  = ldf(bFog, 65u * 16u + 12u);

    uint4 gridDim = rowu(bFog, 181u);
    float3 negCam = -rowf(bCamPos, 12u).xyz;

    uint noiseIdx = (vx & 127u) | ((vy << 7u) & 16256u) | ((frameIdx << 14u) & 114688u);
    uint noiseBits = as_type<uint>(_TEX(_Tbfr, (base0 + 480u) >> 5u).read(noiseIdx).x);
    float jitter = 0.5f + float((noiseBits >> 16u) & 255u);

    float uvx = zmul(0.5f + float(vx), 1.0f / float(gridDim.x));
    float uvy = zmul(0.5f + float(vy), 1.0f / float(gridDim.y));
    float ndcx = fma(uvx, 2.0f, -1.0f);
    float ndcy = fma(uvy, -2.0f, 1.0f);

    float invDepthNorm = 1.0f / depthNorm;
    float invDepthZ    = 1.0f / zmul(depthExpScale, float(gridDim.z));
    float e0 = exp2(zmul(float(vz), invDepthZ)) - 1.0f;
    float e1 = exp2(zmul(float(vz + 1u), invDepthZ)) - 1.0f;
    float zStart = zmul(farDist, zmul(e0, invDepthNorm));
    float zStep  = zmul(farDist, zmul(e1 - e0, invDepthNorm));
    float rayT   = fma(zmul(0.00390625f, zStep), jitter, zStart);

    float dirX = fma(fx0, ndcx, fma(ndcy, fy0, fz0));
    float dirY = fma(fx1, ndcx, fma(ndcy, fy1, fz1));
    float dirZ = fma(fx2, ndcx, fma(ndcy, fy2, fz2));

    float posX = fma(rayT, dirX, negCam.x);
    float posY = fma(rayT, dirY, negCam.y);
    float posZ = fma(rayT, dirZ, negCam.z);

    float relX = zmul(rayT, dirX);
    float relY = zmul(rayT, dirY);
    float relZ = zmul(rayT, dirZ);

    // Sphere intersection 1 (cloud top shell)
    float dx = posX - camX;
    float dy = posY - camY;
    float dz = posZ + planetR;
    float rad2 = fma(dz, dz, fma(dx, dx, zmul(dy, dy)));
    float dz2  = zmul(dz, dz);
    float topR = cloudTop + planetR;
    float b1   = dz + dz;
    float c1   = fma(topR, -topR, rad2);
    float disc1 = fma(b1, b1, zmul(-4.0f, c1));
    float r1a = -1.0f, r1b = -1.0f;
    if (0.0f <= disc1) {
        float sq1 = sqrt(disc1);
        r1a = (-b1 - sq1) * 0.5f;
        r1b = (sq1 - b1) * 0.5f;
    }

    // Sphere intersection 2 (atmosphere / planet in km)
    float4 atmoSph = rowf(bAtmo, 2u);
    float ax = fma(0.001f, posX, -atmoSph.y);
    float ay = fma(0.001f, posY, -atmoSph.z);
    float az = fma(0.001f, posZ, -atmoSph.w) + atmoSph.x;
    float ar2 = fma(az, az, fma(ax, ax, zmul(ay, ay)));
    float ab  = az + az;
    float ac  = fma(-atmoSph.x, atmoSph.x, ar2);
    float adisc = fma(ab, ab, zmul(-4.0f, ac));
    float a0 = -1.0f, a1 = -1.0f;
    if (0.0f <= adisc) {
        float asq = sqrt(adisc);
        a0 = (-ab - asq) * 0.5f;
        a1 = (asq - ab) * 0.5f;
    }
    float km0 = zmul(1000.0f, a0);
    float km1 = zmul(1000.0f, a1);
    float twoMaxRayD = maxRayD + maxRayD;

    bool useTop = true;
    float segDist = km0;
    if ((0.0f < km0) && (0.0f < km1)) {
        float frustumLim = ldf(bFrustum, 56u);
        if (frustumLim < twoMaxRayD) {
            segDist = zmin(zmin(twoMaxRayD, km0), km1);
            useTop = false;
        }
    }
    if (useTop) {
        if ((0.0f < r1a) || (0.0f < r1b)) {
            segDist = zmin(twoMaxRayD, zmax(r1a, r1b));
        } else {
            segDist = 0.0f;
        }
    }

    float4 vl0 = rowf(bVolLights, 0u);
    float4 vl1 = rowf(bVolLights, 1u);
    float4 r128 = rowf(bFog, 128u);
    float maxClusterD = r128.y;
    float fogMaxDist  = r128.z;

    float alt = sqrt(rad2) - planetR;
    uint tileX = uint(zmul(vl0.z, uvx));
    uint tileY = uint(zmul(vl0.w, uvy));

    float marchLen = zmin(fogMaxDist, segDist) - 0.1f;
    float tileDepth = _TEX(_T2fs, (base0 + 1728u) >> 5u).read(uint2(tileX, tileY), 0u).y;
    float steps = zmax(8.0f, rint(zmul(marchLen, 1.0f / zStep)));
    float stepSz = zmax(1e-6f, zmul(marchLen, 1.0f / steps));
    float halfStep = fma(0.5f, stepSz, 0.1f);

    float clampedTileD = med3f(tileDepth, maxDepth, vl1.y);
    float cloudH = sat(zmul(alt - cloudBot, cloudInvH));
    float invDepthRange = 1.0f / (clampedTileD - vl1.x);

    // Cloud density evaluation
    float cloudScatter = 0.0f;
    float cloudDensity = 0.0f;
    if ((0.0f < cloudH) && (cloudH < 1.0f)) {
        float mapScale = ldf(bFog, 63u * 16u);
        float4 cmap = _TEX(_T3fs, (base0 + 832u) >> 5u).sample(
            _ab.ss[0].s, float3(fma(mapScale, posX, 0.5f), fma(mapScale, posY, 0.5f), cloudH), level(0.0f));
        float cloudRaw = 0.0f;
        if ((0.0f < cmap.x) || (0.0f < cmap.y) || (0.0f < cmap.z) || (0.0f < cmap.w)) {
            float3 off0 = rowf(bFog, 123u).xyz;
            float3 off1 = rowf(bFog, 124u).xyz;
            float3 nSc  = rowf(bFog, 150u).xyz;
            uint tNoise3D = (base0 + 768u) >> 5u;

            float fade = sat(zmul(32.0f, cloudH));
            float4 n1 = _TEX(_T3fs, tNoise3D).sample(
                _ab.ss[1].s, float3(fma(nSc.x, posX, off0.x), fma(nSc.x, posY, off0.y), fma(nSc.x, posZ, off0.z)), level(0.0f));
            float4 n2 = _TEX(_T3fs, tNoise3D).sample(
                _ab.ss[1].s, float3(fma(nSc.y, posX, off1.x), fma(nSc.y, posY, off1.y), fma(nSc.y, posZ, off1.z)), level(0.0f));

            float cov0 = zmul(fade, cmap.x);
            float cov1 = zmul(fade, cmap.y);
            float cov2 = zmul(fade, cmap.z);
            float cov3 = zmul(fade, cmap.w);

            float camDist = sqrt(fma(relZ, relZ, fma(relX, relX, zmul(relY, relY))));
            float n3x = 0.0f, n3y = 0.0f;
            if (camDist < fabs(maxClusterD)) {
                float3 off2 = rowf(bFog, 125u).xyz;
                float4 n3 = _TEX(_T3fs, tNoise3D).sample(
                    _ab.ss[1].s, float3(fma(nSc.z, posX, off2.x), fma(nSc.z, posY, off2.y), fma(nSc.z, posZ, off2.z)), level(0.0f));
                n3y = (n3.y * 2.0f) + -1.0f;
                n3x = (n3.x * 2.0f) + -1.0f;
            }

            float n1x = fma(n1.x, 2.0f, -1.0f);
            float n2x = fma(n2.x, 2.0f, -1.0f);
            float n1y = fma(n1.y, 2.0f, -1.0f);
            float n2y = fma(n2.y, 2.0f, -1.0f);

            bool anyCov = (0.0f < cov0) || (0.0f < cov1) || (0.0f < cov2) || (0.0f < cov3);
            if (anyCov) {
                float4 r149 = rowf(bFog, 149u);
                if (0.0f < cov0) {
                    cloudRaw = zmax0(evalCloudLayer(bFog, 186u, r149, cov0, cloudH, n1x, n1y, n2x, n2y, n3x, n3y));
                }
                if (0.0f < cov1) {
                    cloudRaw = zmax(cloudRaw, evalCloudLayer(bFog, 193u, r149, cov1, cloudH, n1x, n1y, n2x, n2y, n3x, n3y));
                }
                if (0.0f < cov2) {
                    cloudRaw = zmax(cloudRaw, evalCloudLayer(bFog, 200u, r149, cov2, cloudH, n1x, n1y, n2x, n2y, n3x, n3y));
                }
                if (0.0f < cov3) {
                    cloudRaw = zmax(cloudRaw, evalCloudLayer(bFog, 207u, r149, cov3, cloudH, n1x, n1y, n2x, n2y, n3x, n3y));
                }
            }
        }
        float cSat = sat(zselfmax(cloudRaw));
        float3 cCol = rowf(bFog, 53u).xyz;
        float cW = ldf(bFog, 41u * 16u + 12u);
        cloudDensity = zmax(zmax(zmul(cCol.x, cSat), zmul(cCol.y, cSat)), zmul(cCol.z, cSat));
        cloudScatter = zmul(cW, zmul(cloudDensity, cSat));
    }

    // Water / low mist layer
    float waterScatter = cloudScatter;
    float waterDensity = 0.0f;
    float waterMaxZ = ldf(bFrame, 1756u);
    if (waterMaxZ > posZ) {
        float2 wScale = rowf(bFog, 33u).xy;
        float2 wOff   = rowf(bFog, 34u).xy;
        float wFall   = ldf(bFog, 167u * 16u + 12u);
        float4 wTex = _TEX(_T2fs, (base0 + 800u) >> 5u).sample(
            _ab.ss[2].s, float2(fma(wScale.x, posX, wOff.x), fma(-wScale.y, posY, 1.0f - wOff.y)), level(0.0f));
        float wAmt = zmul(sat(zmul(wTex.x - posZ, 1.0f / (1e-7f + wFall))), wTex.z);
        if (0.0f < wAmt) {
            float3 wCol = rowf(bFog, 51u).xyz;
            float wW    = ldf(bFog, 39u * 16u + 12u);
            waterDensity = zmax(zmax(zmul(wCol.x, wAmt), zmul(wCol.y, wAmt)), zmul(wCol.z, wAmt));
            waterScatter = fma(wW, zmul(waterDensity, wAmt), cloudScatter);
        }
    }

    // Ground / height fog + 2D fog mask
    float4 r132 = rowf(bFog, 132u);
    float mapScale2 = ldf(bFog, 63u * 16u);
    float3 r66 = rowf(bFog, 66u).xyz;
    float3 r67 = rowf(bFog, 67u).xyz;
    float fShift = sat(zmul(-alt, 1.0f / cloudBot) + 1.0f);
    float2 fogUV = float2(fma(fma(r132.z, fShift, posX), mapScale2, 0.5f),
                          fma(fma(r132.w, fShift, posY), mapScale2, 0.5f));
    float mask2D = _TEX(_T2fs, (base0 + 1024u) >> 5u).sample(_ab.ss[3].s, fogUV, level(0.0f)).x;

    float hFogW = ldf(bFog, 38u * 16u + 12u);
    float3 hFogC = rowf(bFog, 50u).xyz;
    float h0 = sat(zmul(-(alt - r66.x), r66.y) + 1.0f);
    float h1 = sat(zmul(-(alt - r67.x), r67.y) + 1.0f);
    float hDens = fma(r67.z, zmul(zmul(h1, h1), h1), zmul(r66.z, zmul(zmul(h0, h0), h0)));
    float hMax  = zmax(zmax(zmul(hFogC.x, hDens), zmul(hFogC.y, hDens)), zmul(hFogC.z, hDens));
    float hScat = zmul(hDens, hMax);
    float baseDensity = hMax + waterDensity;
    float baseScatter = fma(hFogW, hScat, waterScatter);

    float maskDens = 0.0f;
    if ((0.0f < mask2D) || (0.0f > mask2D)) {
        float mCut = ldf(bFog, 131u * 16u + 12u) + -0.05f;
        float mMul = ldf(bFog, 169u * 16u + 12u);
        float mFade = sat(zmul(20.0f, -(cloudH - mCut)) + 1.0f);
        maskDens = zmul(mMul, zmul(mFade, mask2D));
    }

    float mFogW = ldf(bFog, 40u * 16u + 12u);
    float3 mFogC = rowf(bFog, 52u).xyz;
    float clusterZ = sat(zmul(invDepthRange, rayT - vl1.x));
    float mMax = zmax(zmax(zmul(mFogC.x, maskDens), zmul(mFogC.y, maskDens)), zmul(mFogC.z, maskDens));
    float accDensity = (baseDensity + mMax) + cloudDensity;
    float accScatter = fma(mFogW, zmul(mMax, maskDens), baseScatter);

    // Clustered volumetric fog/diffusion volumes (wave64-convergent bitmask union)
    bool inCluster = (clusterZ < 1.0000001f);
    bool sgAny = simd_any(inCluster);
    if (_lane == 0u) {
        tgOr[_sg] = uint(sgAny);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any64 = tgOr[0] | tgOr[1];

    if (any64 != 0u) {
        uint tMasks = (base0 + 1856u) >> 5u;
        uint sliceIdx = uint(zmul(32.0f, clusterZ));
        uint baseSlice = (sliceIdx << 2u) + (sliceIdx << 1u);

        uint myCoarse = 0u;
        if (inCluster) {
            myCoarse = as_type<uint>(_TEX(_T3fs, tMasks).read(uint3(tileX, tileY, baseSlice + 5u), 0u).x);
        }
        uint sgCoarse = simd_or(myCoarse);
        if (_lane == 0u) {
            tgOr[2u + _sg] = sgCoarse;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint coarseMask = tgOr[2] | tgOr[3];

        if (coarseMask != 0u) {
            uint firstWord = ctz(coarseMask);
            uint lastWord  = 31u - clz(coarseMask);
            uint tLightCol = (base0 + 160u) >> 5u;
            uint ping = 0u;

            for (uint wordIdx = firstWord; wordIdx <= lastWord; ++wordIdx) {
                uint myMask = 0u;
                if (inCluster) {
                    myMask = as_type<uint>(_TEX(_T3fs, tMasks).read(uint3(tileX, tileY, baseSlice + wordIdx), 0u).x);
                }
                uint sgMask = simd_or(myMask);
                if (_lane == 0u) {
                    tgOr[ping + _sg] = sgMask;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint mask = tgOr[ping] | tgOr[ping + 1u];
                ping ^= 2u;

                if (mask != 0u && inCluster) {
                    uint wordBase = wordIdx << 5u;
                    while (mask != 0u) {
                        uint bit = ctz(mask);
                        mask ^= (1u << bit);
                        uint volIdx = wordBase + bit;

                        float3 vCol = _TEX(_Tbfr, tLightCol).read(volIdx << 1u).xyz;
                        uint vRow = volIdx * 9u;

                        float4 vr2  = rowf(bVolLights, vRow + 2u);
                        uint   vFlg = ldu(bVolLights, (vRow + 3u) * 16u + 12u);
                        uint   vP4  = ldu(bVolLights, (vRow + 4u) * 16u + 8u);
                        uint   vP6  = ldu(bVolLights, (vRow + 6u) * 16u + 12u);
                        float4 vr7  = rowf(bVolLights, vRow + 7u);
                        float4 vr8  = rowf(bVolLights, vRow + 8u);
                        float4 vr9  = rowf(bVolLights, vRow + 9u);
                        float4 vr10 = rowf(bVolLights, vRow + 10u);

                        float lx = relX - vr2.x;
                        float ly = relY - vr2.y;
                        float lz = relZ - vr2.z;

                        float tx = fma(vr9.x, lz, fma(vr8.x, ly, zmul(vr7.x, lx)));
                        float ty = fma(vr9.y, lz, fma(vr8.y, ly, zmul(vr7.y, lx)));
                        float tz = fma(vr9.z, lz, fma(vr8.z, ly, zmul(vr7.z, lx)));

                        float k = ((vr10.z < 0.0f) || (vr10.z > 0.0f)) ? vr10.z : as_type<float>(953267991u);
                        float qa = fma(-vr10.z, ty, fma(vr10.y, tz, 1.0f));
                        float qd = sqrt(fma(zmul(4.0f, ty), k, zmul(qa, qa)));
                        float p0 = zmul(qd - qa, 1.0f / (k + k));
                        float p1 = zmul(tz, 1.0f / fma(p0, vr10.z, 1.0f));
                        float p2 = zmul(tx, 1.0f / fma(vr10.x, p1, fma(p0, vr10.w, 1.0f)));

                        float d0, d1, d2;
                        if (((vFlg >> 2u) & 1u) != 1u) {
                            float sp = sqrt(fma(p2, p2, fma(p1, p1, zmul(p0, p0))));
                            d0 = sp; d1 = sp; d2 = sp;
                        } else {
                            d0 = fabs(p1);
                            d1 = fabs(p0);
                            d2 = fabs(p2);
                        }

                        uint vr2w = as_type<uint>(vr2.w);
                        float f0 = sat(fma(vr9.w, -d0, vr9.w));
                        float f1 = sat(fma(vr8.w, -d1, vr8.w));
                        float f2 = sat(fma(vr7.w, -d2, vr7.w));

                        float e0v = sat(exp2(fma(log2(f2), float(as_type<half>(ushort(vr2w >> 16u))), 0.0f)));
                        float e1v = sat(exp2(fma(log2(f1), float(as_type<half>(ushort(vr2w))), 0.0f)));
                        float e2v = sat(exp2(fma(log2(f0), float(as_type<half>(ushort(vFlg >> 16u))), 0.0f)));

                        float atten = zmul(zmul(zmul(0.003921569f, e0v), e1v), e2v);
                        float weight = zmul(atten, float(vP6 & 255u));

                        float cMax = zmax(zmax(zmul(weight, vCol.x), zmul(weight, vCol.y)), zmul(weight, vCol.z));
                        float sVal = zmul(fma(float(as_type<half>(ushort(vP4 >> 16u))), weight, 0.0f), cMax);

                        if ((vFlg & 3u) == 0u) {
                            accDensity += cMax;
                            accScatter += sVal;
                        } else {
                            accDensity += zmul(cMax - accDensity, weight);
                            accScatter += zmul(sVal - accScatter, weight);
                        }
                    }
                }
            }
        }
    }

    // Final aerial inscattering & output
    float4 r11 = rowf(bAtmo, 11u);
    float4 r12 = rowf(bAtmo, 12u);
    float4 r14 = rowf(bAtmo, 14u);

    float outScatter = (0.0f < accDensity) ? zmul(1.0f / accDensity, accScatter) : accScatter;

    float dCamX = posX - camX;
    float dCamY = posY - camY;
    float rad2b = fma(dCamX, dCamX, fma(dCamY, dCamY, dz2));
    float distB = sqrt(rad2b);
    float altB  = distB - planetR;

    float tDist = sat(zmul(r14.x, halfStep));
    float pBias = r11.z;
    float kBias = zmul(r11.w, pBias - tDist);
    float curve;
    if (pBias > tDist) {
        curve = zmul(zmul(pBias, tDist), 1.0f / (kBias + tDist));
    } else {
        curve = fma(zmul(tDist - 1.0f, 1.0f - pBias), 1.0f / ((1.000001f - tDist) - kBias), 1.0f);
    }

    float lutU  = exp2(log2(sat(zmul(0.00025f, altB))) * 0.5f);
    float lutW  = ldf(bFog, 179u * 16u + 8u);
    float distF = sat(fma(distB, r14.y, r14.z));
    float cGain = fma(r11.y + -1.0f, sat(zselfmax(curve)), 1.0f);

    float3 sky = _TEX(_T2fs, (base0 + 1056u) >> 5u).sample(_ab.ss[4].s, float2(lutU, 0.375f), level(0.0f)).xyz;
    float aero = zmul(fma(r12.y - r12.x, distF, r12.x), cGain);
    float skyMax = zmax(zmax(zmul(sky.x, aero), zmul(sky.y, aero)), zmul(sky.z, aero));

    float outVal = fma(lutW, skyMax, outScatter);
    _TEX(_T3fw, (base1 + 32u) >> 5u).write(float4(outVal, outVal, outVal, outVal), uint3(vx, vy, vz));
}
