#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

static inline uint fbits(float x) { return as_type<uint>(x); }
static inline float zm(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zm3(float a, float3 b) { return float3(zm(a, b.x), zm(a, b.y), zm(a, b.z)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline float cmin(float a, float b) {
    uint o = fbits(a) | fbits(b);
    return ((o & 0x7fffffffu) == 0u) ? as_type<float>(o) : fmin(a, b);
}
static inline float cmax(float a, float b) {
    uint o = fbits(a) | fbits(b);
    return ((o & 0x7fffffffu) == 0u) ? as_type<float>(fbits(a) & fbits(b)) : fmax(a, b);
}
static inline float luma(float3 c) {
    return fma(0.0721f, c.z, fma(0.2125f, c.x, zm(0.7154f, c.y)));
}

struct View { device uint *p; uint words; };
static inline View make_view(constant _Buf *b) {
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u};
}
static inline uint ld(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.words) ? (v.p + i) : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldf(View v, uint o) { return as_type<float>(ld(v, o)); }

static inline float3 decode_oct12(uint packed, thread float &out_rs, thread float &out_nz) {
    float u = fma(0.0004884005f, float(packed & 4095u), -1.0f);
    float v = fma(0.0004884005f, float((packed >> 12u) & 4095u), -1.0f);
    float nz = (1.0f - fabs(u)) - fabs(v);
    float t = sat(-nz);
    float nx = ((0.0f <= u) ? -t : t) + u;
    float ny = ((0.0f <= v) ? -t : t) + v;
    float rs = rsqrt(fma(nz, nz, fma(nx, nx, ny * ny)));
    out_rs = rs;
    out_nz = nz;
    return float3(nx * rs, ny * rs, rs * nz);
}

static inline float3 decode_oct12_simple(uint packed) {
    float u = fma(0.0004884005f, float(packed & 4095u), -1.0f);
    float v = fma(0.0004884005f, float((packed >> 12u) & 4095u), -1.0f);
    float nz = (1.0f - fabs(u)) - fabs(v);
    float t = sat(-nz);
    float nx = ((0.0f <= u) ? -t : t) + u;
    float ny = ((0.0f <= v) ? -t : t) + v;
    float rs = rsqrt(fma(nz, nz, fma(nx, nx, ny * ny)));
    return float3(nx * rs, ny * rs, rs * nz);
}

static inline float3 unpack_hit_dir(uint w) {
    float scale = exp2(float(int((w >> 27u) - 24u)));
    uint yw = w >> 9u;
    uint zw = w >> 18u;
    float vx = zm(float(w  & 510u), scale);
    float vy = zm(float(yw & 510u), scale);
    float vz = zm(float(zw & 510u), scale);
    float sx = (w  & 1u) ? -1.0f : 1.0f;
    float sy = (yw & 1u) ? -1.0f : 1.0f;
    float sz = (zw & 1u) ? -1.0f : 1.0f;
    return float3(zm(vx, sx), zm(vy, sy), zm(vz, sz));
}

[[kernel, max_total_threads_per_threadgroup(64)]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint tableA = _ab.ud[4];
    uint tableB = _ab.ud[5];

    View cbMain = make_view(_BUF((tableA + 4128u) >> 5u));
    float filterW    = ldf(cbMain, 0u);
    float filterH    = ldf(cbMain, 4u);
    float invFilterW = ldf(cbMain, 8u);
    float invFilterH = ldf(cbMain, 12u);
    float fullW      = ldf(cbMain, 48u);
    float fullH      = ldf(cbMain, 52u);

    bool halfRes = (filterW < fullW);
    uint tileIdx = halfRes ? _gid.x : (_gid.x >> 2u);
    uint subTile = halfRes ? 0u : (_gid.x & 3u);

    uint tilePacked = fbits(_TEX(_Tbfr, tableB >> 5u).read(tileIdx).x);
    uint px = (tilePacked & 65535u) + ((subTile & 1u) << 3u) + _lid.x;
    uint py = (tilePacked >> 16u)   + ((subTile >> 1u) << 3u) + _lid.y;

    float fpx = float(px);
    float fpy = float(py);
    if (filterW <= fpx || filterH <= fpy) {
        return;
    }

    float cx = 0.5f + fpx;
    float cy = 0.5f + fpy;
    uint4 mask = as_type<uint4>(_TEX(_T2fs, (tableB + 160u) >> 5u)
        .gather(_ab.ss[0].s, float2(invFilterW * cx, invFilterH * cy), int2(0), component::y));

    if ((mask.x | mask.y | mask.z | mask.w) == 0u || ((4u & mask.x & mask.y & mask.z & mask.w) != 0u)) {
        return;
    }

    uint writeMask = ((mask.x != 0u && (mask.x & 4u) == 0u) ? 1u : 0u)
                   | ((mask.y != 0u && (mask.y & 4u) == 0u) ? 2u : 0u)
                   | ((mask.z != 0u && (mask.z & 4u) == 0u) ? 4u : 0u)
                   | ((mask.w != 0u && (mask.w & 4u) == 0u) ? 8u : 0u);

    uint fullX, fullY;
    float fFullX, fFullY;
    if (filterW == fullW) {
        fullX = px;
        fullY = py;
        fFullX = fpx;
        fFullY = fpy;
    } else {
        uint seedX = ld(cbMain, 512u);
        uint seedY = ld(cbMain, 516u);
        uint scaleY = uint(rint(fullH * invFilterH));
        uint scaleX = uint(rint(invFilterW * fullW));
        uint baseY = scaleY * py;
        uint baseX = scaleX * px;
        uint h0 = baseY * 1664525u + 1013904223u;
        uint h1 = (h0 + baseX) * 1664525u + 1013904223u;
        uint h2 = h1 * 1664525u + h0;
        uint h2x = (h2 >> 16u) ^ h2;
        uint h3 = ((h1 >> 16u) ^ h1) + h2x * 1664525u;
        uint h4 = h3 * 1664525u + h2x;
        fullX = baseX + ((((h3 >> 16u) ^ h3) + seedX) & 1u);
        fullY = baseY + ((((h4 >> 16u) ^ h4) + seedY) & 1u);
        fFullX = float(fullX);
        fFullY = float(fullY);
    }

    uint frameSeed    = ld(cbMain, 384u);
    uint depthFlag    = ld(cbMain, 392u);
    float tonemapExp  = ldf(cbMain, 400u);
    float planeWeight = ldf(cbMain, 408u);
    uint flags        = ld(cbMain, 412u);

    View cbView = make_view(_BUF((tableB + 32u) >> 5u));
    float projA    = ldf(cbView, 8u);
    float projB    = ldf(cbView, 12u);
    float3 rayX    = float3(ldf(cbView, 16u), ldf(cbView, 20u), ldf(cbView, 24u));
    float3 rayY    = float3(ldf(cbView, 28u), ldf(cbView, 32u), ldf(cbView, 36u));
    float3 rayZ    = float3(ldf(cbView, 40u), ldf(cbView, 44u), ldf(cbView, 48u));
    float invFullW = ldf(cbView, 76u);
    float invFullH = ldf(cbView, 80u);

    float4 gbuf = _TEX(_T2fs, (tableB + 192u) >> 5u).read(uint2(fullX, fullY), 0u);
    float rawDepth;
    if (depthFlag == 0u) {
        rawDepth = _TEX(_T2fs, (tableA + 3008u) >> 5u).read(uint2(fullX, fullY), 0u).x;
    } else {
        rawDepth = as_type<float>(fbits(_TEX(_T2fs, (tableA + 3232u) >> 5u).read(uint2(fullX, fullY), 0u).x) & 0x7fffffffu);
    }

    uint packedN = (uint(zm(255.0f, gbuf.z)) << 16u)
                 | (uint(zm(255.0f, gbuf.y)) << 8u)
                 |  uint(zm(255.0f, gbuf.x));
    float nRs, nNz;
    float3 N = decode_oct12(packedN, nRs, nNz);

    float rough = gbuf.w;
    float alpha = cmax(0.001f, rough * rough);

    float fcx = 0.5f + fFullX;
    float fcy = 0.5f + fFullY;
    float ndcX = fma(fcx + fcx, invFullW, -1.0f);
    float ndcY = fma(-(fcy + fcy), invFullH, 1.0f);
    float3 viewRay = float3(
        fma(rayX.x, ndcX, fma(rayX.y, ndcY, rayX.z)),
        fma(rayY.x, ndcX, fma(rayY.y, ndcY, rayY.z)),
        fma(rayZ.x, ndcX, fma(rayZ.y, ndcY, rayZ.z)));

    float linZ = zm(projA, 1.0f / ((projB + 1.0f) - rawDepth));
    float3 P = zm3(linZ, viewRay);

    float negInvViewLen = -rsqrt(fma(viewRay.z, viewRay.z, fma(viewRay.x, viewRay.x, viewRay.y * viewRay.y)));
    float3 V = zm3(negInvViewLen, viewRay);

    float2 axis0 = float2(1.0f, 0.0f);
    float2 axis1 = float2(0.0f, 1.0f);
    if ((flags & 1u) != 0u) {
        float sgn = (0.0f <= N.z) ? 1.0f : -1.0f;
        float invSgnZ = 1.0f / fma(nRs, nNz, sgn);
        float by = zm(N.y, invSgnZ);
        float bx = zm(N.x, invSgnZ);
        float bxy = zm(by, N.x);
        float nxSgn = zm(N.x, sgn);
        float3 T = float3(fma(bx, nxSgn, -1.0f), zm(bxy, sgn), nxSgn);
        float3 B = float3(bxy, fma(by, N.y, -sgn), N.y);

        float3 pT = P + T;
        float3 pB = P + B;
        View cbProj = make_view(_BUF((tableB + 352u) >> 5u));
        float r0x = ldf(cbProj, 352u), r0y = ldf(cbProj, 356u), r0w = ldf(cbProj, 364u);
        float r1x = ldf(cbProj, 368u), r1y = ldf(cbProj, 372u), r1w = ldf(cbProj, 380u);
        float r2x = ldf(cbProj, 384u), r2y = ldf(cbProj, 388u), r2w = ldf(cbProj, 396u);
        float r3x = ldf(cbProj, 400u), r3y = ldf(cbProj, 404u), r3w = ldf(cbProj, 412u);

        float invWT = 1.0f / (r3w + fma(r2w, pT.z, fma(r1w, pT.y, zm(r0w, pT.x))));
        float invWB = 1.0f / (r3w + fma(r2w, pB.z, fma(r1w, pB.y, zm(r0w, pB.x))));

        float cTx = r3x + fma(r2x, pT.z, fma(r1x, pT.y, zm(r0x, pT.x)));
        float cTy = r3y + fma(r2y, pT.z, fma(r1y, pT.y, zm(r0y, pT.x)));
        float cBx = r3x + fma(r2x, pB.z, fma(r1x, pB.y, zm(r0x, pB.x)));
        float cBy = r3y + fma(r2y, pB.z, fma(r1y, pB.y, zm(r0y, pB.x)));

        float dTx = fma(fullW, fma(zm(cTx, invWT),  0.5f, 0.5f), -fcx);
        float dTy = fma(fma(zm(cTy, invWT), -0.5f, 0.5f), fullH, -fcy);
        float dBx = fma(fullW, fma(zm(cBx, invWB),  0.5f, 0.5f), -fcx);
        float dBy = fma(fma(zm(cBy, invWB), -0.5f, 0.5f), fullH, -fcy);

        float rsT = rsqrt(fma(dTx, dTx, dTy * dTy));
        float rsB = rsqrt(fma(dBx, dBx, dBy * dBy));
        axis0 = float2(zm(rsT, dTx), zm(rsT, dTy));
        axis1 = float2(zm(rsB, dBx), zm(rsB, dBy));
    }

    float maxSamplesF = ldf(cbMain, 116u);
    float minRad      = ldf(cbMain, 120u);
    float maxRad      = ldf(cbMain, 124u);
    float rawInvRS    = 1.0f / ldf(cbMain, 504u);
    float invRoughScl = isinf(rawInvRS) ? fabs(rawInvRS) : rawInvRS;

    float tRough = sat(zm(invRoughScl, rough));
    float radiusUV = zm(zm(invFilterW, fullW), fma(maxRad - minRad, tRough, minRad));
    uint numSamples = (invFilterH <= radiusUV) ? uint(fma(maxSamplesF + -2.0f, tRough, 2.0f)) : 0u;
    if (numSamples > 4096u) {
        return;
    }

    uint sampleScale = uint(ceil(zm(fullW, 1.0f / filterW)));
    float ndv = fma(N.z, V.z, fma(N.y, V.y, zm(N.x, V.x)));

    float exp1x1 = _TEX(_T2fs, (tableA + 2752u) >> 5u).read(uint2(0u, 0u), 0u).x;
    float tonemapScale = zm(tonemapExp, exp1x1);

    _T2fs tSampleMeta = _TEX(_T2fs, (tableB + 128u) >> 5u);
    _T2fs tHitDist    = _TEX(_T2fs, (tableB + 64u)  >> 5u);
    _T2fs tRayDepth   = _TEX(_T2fs, (tableB + 224u) >> 5u);
    _T2fs tRadiance   = _TEX(_T2fs, (tableB + 256u) >> 5u);
    _T2fs tHitDir     = _TEX(_T2fs, (tableB + 96u)  >> 5u);
    View cbExp        = make_view(_BUF((tableA + 704u) >> 5u));
    float preExp      = ldf(cbExp, 0u);

    uint centerMeta = fbits(tSampleMeta.read(uint2(px, py), 0u).x);

    float centerHitDist;
    float accWeight;
    float3 accColor;

    if ((centerMeta & 0x20000000u) == 0u) {
        float cWeight;
        if (numSamples == 0u) {
            float d = tHitDist.read(uint2(px, py), 0u).x;
            centerHitDist = (0.0f <= d) ? d : 10000.0f;
            cWeight = 1.0f;
        } else if (centerMeta == 0xffffffffu) {
            centerHitDist = 0.0f;
            cWeight = 1.0f;
        } else {
            float d = tHitDist.read(uint2(px, py), 0u).x;
            float rz = tRayDepth.read(uint2(px, py), 0u).x;
            float3 sN = decode_oct12_simple(centerMeta);
            float sx = (float(sampleScale * px + ((centerMeta >> 24u) & 1u)) + 0.5f) * 2.0f;
            float sy = (float(sampleScale * py + ((centerMeta >> 25u) & 1u)) + 0.5f) * 2.0f;
            float sNdcX = fma(sx, invFullW, -1.0f);
            float sNdcY = fma(-sy, invFullH, 1.0f);
            float3 sRay = float3(
                fma(rayX.x, sNdcX, fma(rayX.y, sNdcY, rayX.z)),
                fma(rayY.x, sNdcX, fma(rayY.y, sNdcY, rayY.z)),
                fma(rayZ.x, sNdcX, fma(rayZ.y, sNdcY, rayZ.z)));
            float sRs = rsqrt(fma(sRay.z, sRay.z, fma(sRay.x, sRay.x, sRay.y * sRay.y)));
            float3 sV = zm3(sRs, sRay);
            float twoDot = fma(sV.z, sN.z, fma(sV.x, sN.x, zm(sV.y, sN.y))) * 2.0f;
            float3 sR = float3(
                fma(sRs, sRay.x, -zm(twoDot, sN.x)),
                fma(sRs, sRay.y, -zm(twoDot, sN.y)),
                fma(sRs, sRay.z, -zm(twoDot, sN.z)));
            float clampedD = cmin(10000.0f, (0.0f <= d) ? d : 10000.0f);
            centerHitDist = clampedD;
            if (0.0f < clampedD) {
                float3 hitP = float3(
                    fma(clampedD, sR.x, zm(rz, sRay.x)),
                    fma(clampedD, sR.y, zm(rz, sRay.y)),
                    fma(clampedD, sR.z, zm(rz, sRay.z)));
                float3 dH = hitP - P;
                float rsH = rsqrt(fma(dH.z, dH.z, fma(dH.x, dH.x, dH.y * dH.y)));
                float ndl = fma(N.z, zm(rsH, dH.z), fma(N.y, zm(rsH, dH.y), zm(zm(dH.x, N.x), rsH)));
                float a2 = alpha * alpha;
                float cNov = cmax(0.0001f, ndv);
                float cNdl = cmax(0.0001f, ndl);
                float lv = sqrt(fma(zm(a2, fma(-cNov, cNov, 1.0f)), 1.0f / (cNov * cNov), 1.0f));
                float ll = sqrt(fma(zm(a2, fma(-cNdl, cNdl, 1.0f)), 1.0f / (cNdl * cNdl), 1.0f));
                float gv = fma(lv - 1.0f, 0.5f, 1.0f);
                float denom = fma(0.5f, ll - 1.0f, gv);
                cWeight = zm(gv, 1.0f / denom);
            } else {
                cWeight = 1.0f;
            }
        }
        float3 rad = tRadiance.read(uint2(px, py), 0u).xyz;
        float3 c = zm3(preExp, rad);
        float tmW = zm(1.0f / fma(luma(c), tonemapScale, 1.0f), cWeight);
        accColor = zm3(tmW, c);
        accWeight = cWeight;
    } else {
        centerHitDist = 10000.0f;
        accWeight = 0.0f;
        accColor = float3(0.0f);
    }

    int iFilterW = int(filterW);
    int iFilterH = int(filterH);
    if (numSamples != 0u && iFilterW > 0 && iFilterH > 0) {
        float dotPN = fma(P.z, N.z, fma(P.x, N.x, zm(P.y, N.y)));
        float invLinZ = 1.0f / linZ;

        uint kSeed = frameSeed * 2438952949u + 1013904223u;
        uint hy = fullY * 2438952949u + 1013904223u;
        uint hx = fullX * 2438952949u;
        uint r0 = hy * kSeed + hx + 1013904223u;
        uint r1 = r0 * kSeed + hy;
        uint r1x = (r1 >> 16u) ^ r1;
        uint r2 = kSeed + r0 * r1;
        uint r2x = (r2 >> 16u) ^ r2;
        uint r3 = ((r0 >> 16u) ^ r0) + r1x * r2x;
        uint baseHash = r3 * r2x + r1x;
        float jitterPhase = 1.5258789e-5f * float(r3 & 65535u);

        float invNumSamples = 1.0f / float(numSamples);
        float radiusPx = zm(filterH, zm(0.5f, radiusUV));
        float2 step0 = float2(zm(axis0.x, radiusPx), zm(axis0.y, radiusPx));
        float2 step1 = float2(zm(axis1.x, radiusPx), zm(axis1.y, radiusPx));
        float alpha2 = alpha * alpha;
        float oneMinusAlpha2 = fma(-alpha, alpha, 1.0f);
        float nov = cmax(0.0001f, ndv);
        float sqrtV = sqrt(fma(nov * nov, oneMinusAlpha2, alpha2));
        float negPlaneWeight = -planeWeight;
        uint uFilterW = uint(iFilterW);
        uint uFilterH = uint(iFilterH);

        for (uint s = 0u; s < numSamples; ++s) {
            float fPhase = fract(fma(float(s) + 0.5f, invNumSamples, jitterPhase));
            float u1 = fma((fPhase >= 1.0f) ? 0.99999994f : fPhase, 2.0f, -1.0f);
            float u2 = fma(4.656613e-10f, float(reverse_bits(s) ^ baseHash), -1.0f);

            // Branchless Shirley-Chiu concentric disk mapping (1 division instead of 2 divergent divisions)
            bool gt = fabs(u1) > fabs(u2);
            float r   = gt ? u1 : u2;
            float num = gt ? u2 : u1;
            float ratio = (r == 0.0f) ? 0.0f : (num * (1.0f / r));
            float phi = gt ? (0.7853982f * ratio) : fma(ratio, -0.7853982f, 1.5707964f);

            float turns = phi * 0.15915494f;
            float ang = turns * 6.2831855f;
            float cPhi = (fabs(turns) == 0.25f) ? 0.0f : cos(ang);
            float sPhi = sin(ang);
            float dx = cPhi * r;
            float dy = sPhi * r;

            uint nx = uint(int(fma(dy, step1.x, fma(dx, step0.x, cx))));
            uint ny = uint(int(fma(dy, step1.y, fma(dx, step0.y, cy))));

            if (nx < uFilterW && ny < uFilterH) {
                uint2 nc = uint2(nx, ny);
                uint nm = fbits(tSampleMeta.read(nc, 0u).x);
                if (nm != 0xffffffffu && (nm & 0x20000000u) == 0u) {
                    float2 hd = tHitDist.read(nc, 0u).xy;
                    float nrz = tRayDepth.read(nc, 0u).x;

                    float3 nN = decode_oct12_simple(nm);
                    float nfx = (float(nx * sampleScale + ((nm >> 24u) & 1u)) + 0.5f) * 2.0f;
                    float nfy = (float(ny * sampleScale + ((nm >> 25u) & 1u)) + 0.5f) * 2.0f;
                    float nNdcX = fma(nfx, invFullW, -1.0f);
                    float nNdcY = fma(-nfy, invFullH, 1.0f);
                    float3 nRay = float3(
                        fma(rayX.x, nNdcX, fma(rayX.y, nNdcY, rayX.z)),
                        fma(rayY.x, nNdcX, fma(rayY.y, nNdcY, rayY.z)),
                        fma(rayZ.x, nNdcX, fma(rayZ.y, nNdcY, rayZ.z)));
                    float nRs = rsqrt(fma(nRay.z, nRay.z, fma(nRay.x, nRay.x, nRay.y * nRay.y)));
                    float3 nV = nRs * nRay;
                    float nTwoDot = fma(nV.z, nN.z, fma(nV.x, nN.x, nV.y * nN.y)) * 2.0f;
                    float3 nR = fma(float3(-nTwoDot), nN, nV);

                    float nHitD = cmin((0.0f <= hd.x) ? hd.x : 10000.0f, centerHitDist);
                    float invPdf = (0.0f < hd.y || 0.0f > hd.y) ? (1.0f / hd.y) : 0.0f;

                    float3 nP = zm3(nrz, nRay);
                    float3 nHitP = fma(float3(nHitD), nR, nP);

                    float3 dL = nHitP - P;
                    float rsL = rsqrt(fma(dL.z, dL.z, fma(dL.y, dL.y, dL.x * dL.x)));
                    float3 L = zm3(rsL, dL);

                    float ndlRaw = fma(N.z, L.z, fma(N.y, L.y, L.x * N.x));
                    float3 Hw = L + V;
                    float rsH = rsqrt(fma(Hw.z, Hw.z, fma(Hw.x, Hw.x, Hw.y * Hw.y)));
                    float ndh = cmax(0.0001f, rsH * (ndlRaw + ndv));
                    float ndl = cmax(0.0001f, ndlRaw);

                    float sqrtL = sqrt(fma(ndl * ndl, oneMinusAlpha2, alpha2));
                    float ggxVis = (1.0f / fma(sqrtL, nov, sqrtV * ndl)) * 0.5f;

                    float aNdh = ndh * alpha;
                    float dDenom = fma(aNdh, aNdh, fma(-ndh, ndh, 1.0f));
                    float invDDenom = 1.0f / dDenom;
                    float dTerm = (invDDenom == 0.0f) ? 0.0f : (alpha * invDDenom);
                    float brdf = zm(zm(dTerm * dTerm, 0.31830987f * invPdf), ggxVis) * fmin(ndl, 1.0f);

                    float planeD = zm(fabs(fma(nP.z, N.z, fma(nP.x, N.x, nP.y * N.y) - dotPN)), invLinZ);
                    float planeW = exp2(zm(planeD * planeD, negPlaneWeight));
                    float w = zm(planeW, cmax(0.0f, brdf));

                    if (0.0f < w) {
                        float3 nRad = tRadiance.read(nc, 0u).xyz;
                        float3 ncCol = zm3(preExp, nRad);
                        if (0.0f < ncCol.x || 0.0f > ncCol.x ||
                            0.0f < ncCol.y || 0.0f > ncCol.y ||
                            0.0f < ncCol.z || 0.0f > ncCol.z) {
                            float invTm = 1.0f / fma(luma(ncCol), tonemapScale, 1.0f);
                            float3 tmCol = zm3(invTm, ncCol);
                            accWeight = w + accWeight;
                            accColor = float3(
                                fma(tmCol.x, w, accColor.x),
                                fma(tmCol.y, w, accColor.y),
                                fma(tmCol.z, w, accColor.z));
                        }
                    }
                }
            }
        }
    }

    float3 outCol;
    bool hasValidColor;
    if (0.0f < accWeight) {
        float invW = 1.0f / accWeight;
        float postExp = ldf(cbExp, 4u);
        float3 c = zm3(invW, accColor);
        float invTm = 1.0f / fma(-luma(c), tonemapScale, 1.0f);
        float3 f = zm3(postExp, zm3(invTm, c));
        bool nz = (0.0f < f.x || 0.0f > f.x ||
                   0.0f < f.y || 0.0f > f.y ||
                   0.0f < f.z || 0.0f > f.z);
        outCol = nz ? f : float3(as_type<float>(925353388u));
        hasValidColor = true;
    } else {
        outCol = float3(0.0f);
        hasValidColor = false;
    }

    float finalHitDist;
    float3 hitDir;
    if (10000.0f == centerHitDist) {
        finalHitDist = 10000.0f;
        hitDir = float3(0.0f);
        bool found = false;
        for (int dx = -1; dx <= 1 && !found; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if ((dx | dy) == 0) continue;
                uint2 nc = uint2(uint(dx) + px, uint(dy) + py);
                uint nm = fbits(tSampleMeta.read(nc, 0u).x);
                if ((nm & 0x20000000u) == 0u) {
                    float nd = tHitDist.read(nc, 0u).x;
                    if (0.0f <= nd && nd < 10000.0f) {
                        hitDir = unpack_hit_dir(fbits(tHitDir.read(nc, 0u).x));
                        finalHitDist = nd;
                        found = true;
                        break;
                    }
                }
            }
        }
    } else {
        finalHitDist = centerHitDist;
        hitDir = unpack_hit_dir(fbits(tHitDir.read(uint2(px, py), 0u).x));
    }

    float signedHitDist = zm(finalHitDist, hasValidColor ? -1.0f : 1.0f);

    _T2fw outRadiance = _TEX(_T2fw, (tableB + 288u) >> 5u);
    uint fx0 = px << 1u;
    uint fy0 = py << 1u;
    if (writeMask & 1u) {
        outRadiance.write(float4(outCol, 0.0f), uint2(fx0, fy0 | 1u));
    }
    if (writeMask & 2u) {
        outRadiance.write(float4(outCol, 0.0f), uint2(fx0 | 1u, fy0 | 1u));
    }
    if (writeMask & 4u) {
        outRadiance.write(float4(outCol, 0.0f), uint2(fx0 | 1u, fy0));
    }
    if (writeMask & 8u) {
        outRadiance.write(float4(outCol, 0.0f), uint2(fx0, fy0));
    }

    _TEX(_T2fw, (tableB + 320u) >> 5u).write(float4(signedHitDist, hitDir.x, hitDir.y, hitDir.z), uint2(px, py));
}
