#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float _ldcf(constant _Buf *b, uint o) { return as_type<float>(_ldc(b->p, b->meta, o)); }
static inline uint  _ldcu(constant _Buf *b, uint o) { return _ldc(b->p, b->meta, o); }

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}
static inline float sat(float x) {
    return fmin(fmax(x, 0.0f), 1.0f);
}
static inline float zmax0(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, x);
}
static inline float zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    if (((ua | ub) & 0x7fffffffu) == 0u) return as_type<float>(ua & ub);
    return fmax(a, b);
}
static inline float zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    if (((ua | ub) & 0x7fffffffu) == 0u) return as_type<float>(ua | ub);
    return fmin(a, b);
}
static inline float fract_clamp(float x) {
    float f = fract(x);
    return (f >= 1.0f) ? 0.99999994f : f;
}
static inline float med3_nan(float x, float lo, float hi) {
    float mn = fmin(x, lo);
    float mx = fmax(x, lo);
    float mid = fmax(mn, fmin(mx, hi));
    float nanFb = fmin(mn, hi);
    bool anyNan = ((as_type<uint>(x)  & 0x7fffffffu) > 0x7f800000u) ||
                  ((as_type<uint>(lo) & 0x7fffffffu) > 0x7f800000u) ||
                  ((as_type<uint>(hi) & 0x7fffffffu) > 0x7f800000u);
    return anyNan ? nanFb : mid;
}
static inline bool is_nz3(float3 v) {
    return (v.x != 0.0f) || (v.y != 0.0f) || (v.z != 0.0f);
}

static inline uint udiv_approx(uint n, uint d, uint rcp_bcast) {
    uint neg_d = 0u - d;
    uint t0 = neg_d * rcp_bcast;
    uint t1 = uint((ulong(rcp_bcast) * ulong(t0)) >> 32ul);
    uint rcp = rcp_bcast + t1;
    uint q = uint((ulong(n) * ulong(rcp)) >> 32ul);
    uint rem = n - q * d;
    if (d <= rem) { q += 1u; rem -= d; }
    if (d <= rem) { q += 1u; }
    return q;
}

static inline float encode_rgb9e5(float r, float g, float b) {
    float cr = med3_nan(r, 0.0f, 65408.0f);
    float cg = med3_nan(g, 0.0f, 65408.0f);
    float cb = med3_nan(b, 0.0f, 65408.0f);
    float mx = zmax(zmax(zmax(1.5258789e-5f, cr), cg), cb);
    uint e = (as_type<uint>(mx) + 125845504u) & 2139095040u;
    float ef = as_type<float>(e);
    uint mr = as_type<uint>(ef + cr);
    uint mg = as_type<uint>(ef + cg);
    uint mb = as_type<uint>(ef + cb);
    uint packed = ((e << 4u) + 268435456u) | (mb << 18u) | (mg << 9u) | (mr & 511u);
    return as_type<float>(packed);
}

static inline float3 rgb_to_tonemapped_ycocg(float3 rgb, float expScale, float toneMul) {
    float er = mulz(expScale, rgb.x);
    float eg = mulz(expScale, rgb.y);
    float eb = mulz(expScale, rgb.z);
    float luma = fma(0.0721f, eb, fma(0.2125f, er, mulz(0.7154f, eg)));
    float invTone = 1.0f / fma(luma, toneMul, 1.0f);
    float tr = mulz(er, invTone);
    float tg = mulz(eg, invTone);
    float tb = mulz(eb, invTone);
    float rbSum = mulz(invTone, mulz(expScale, rgb.z + rgb.x));
    float rbDiff = mulz(mulz(expScale, (rgb.x - rgb.z) * 0.5f), invTone);
    float Y  = fma(0.25f, rbSum, mulz(0.5f, tg));
    float Cg = fma(-0.25f, tb, fma(tg, 0.5f, -0.0f - mulz(0.25f, tr)));
    return float3(Y, rbDiff, Cg);
}

static inline void accum_tap(float4 tileVal, half2 negCenterPos,
                             thread float3 &sum, thread float3 &sum2, thread half &sumW) {
    float3 c = tileVal.xyz;
    if (!is_nz3(c)) return;
    half2 d = as_type<half2>(tileVal.w) + negCenterPos;
    half2 d2v = d * d;
    half denom = fma(d2v.x + d2v.y, half(5.0h), half(1.0h));
    half wh = half(1.0h) / denom;
    float wf = float(wh);

    sum  = fma(float3(wf), c, sum);
    sum2 = fma(c * c, float3(wf), sum2);
    sumW += wh;
}

static inline float ign_step(float ignBase, float ignOff, int dx) {
    float v = fract_clamp(fma(0.06711056f, ignBase + float(dx), ignOff));
    return fract_clamp(52.982918f * v);
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint   tgQuadMask[2];
    threadgroup float4 tgTile[64];

    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];
    uint ud6 = _ab.ud[6];

    constant _Buf *bufMain = _BUF((ud4 + 4128u) >> 5u);
    constant _Buf *bufExp  = _BUF((ud4 + 704u)  >> 5u);

    _T2fs texMeta = _TEX(_T2fs, (ud5 + 192u) >> 5u);
    _T2fs texExp  = _TEX(_T2fs, (ud4 + 2752u) >> 5u);

    uint tileWord = 0u;
    if (_lane == 0u) {
        tileWord = as_type<uint>(_TEX(_Tbfr, ud5 >> 5u).read(_gid.x >> 2u).x);
    }
    tileWord = simd_broadcast_first(tileWord);
    uint px = (tileWord & 65535u) + ((_gid.x << 3u) & 8u) + _lid.x;
    uint py = (tileWord >> 16u)   + ((_gid.x << 2u) & 8u) + _lid.y;

    float rayW    = _ldcf(bufMain, 1u * 16u + 0u);
    float rayH    = _ldcf(bufMain, 1u * 16u + 4u);
    float outW    = _ldcf(bufMain, 4u * 16u + 0u);
    float outH    = _ldcf(bufMain, 4u * 16u + 4u);
    float invOutW = _ldcf(bufMain, 4u * 16u + 8u);
    float invOutH = _ldcf(bufMain, 4u * 16u + 12u);

    float pxF = float(int(px));
    float pyF = float(int(py));
    float uvX = invOutW * (pxF + 0.5f);
    float uvY = invOutH * (pyF + 0.5f);

    uint rx = uint(int(mulz(rayW, uvX)));
    uint ry = uint(int(mulz(rayH, uvY)));

    // Phase 0: Quad-deduplicated texMeta read (16 reads instead of 64 in half-res!) + simd_or
    uint qLeader = _lane & ~9u;
    bool sameQuad = simd_all((rx == simd_shuffle(rx, qLeader)) && (ry == simd_shuffle(ry, qLeader)));
    uint meta0;
    if (sameQuad) {
        if ((_lane & 9u) == 0u) {
            meta0 = as_type<uint>(texMeta.read(uint2(rx, ry), 0u).x);
        }
        meta0 = simd_shuffle(meta0, qLeader);
    } else {
        meta0 = as_type<uint>(texMeta.read(uint2(rx, ry), 0u).x);
    }

    bool curValid = ((meta0 & 0x20000000u) == 0u);
    uint quadBit = curValid ? (1u << ((((_lid.x << 1u) & 28u) + (_lid.y >> 1u)) & 31u)) : 0u;
    uint sgMask = simd_or(quadBit);
    if (_lane == 0u) {
        tgQuadMask[_sg] = sgMask;
    }

    float texExpVal = 0.0f;
    if (_lane == 0u) {
        texExpVal = texExp.read(uint2(0u, 0u), 0u).x;
    }
    texExpVal = simd_broadcast_first(texExpVal);
    float toneMul = mulz(_ldcf(bufMain, 9u * 16u + 0u), texExpVal);
    uint frameIdx = _ldcu(bufMain, 24u * 16u + 0u);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint validQuads = popcount(tgQuadMask[0] | tgQuadMask[1]);
    bool sparse = (validQuads < 5u);
    uint stride = simd_broadcast_first(sparse ? 2u : 1u);
    uint scale  = simd_broadcast_first(uint(rint(mulz(outW, 1.0f / rayW))));

    uint div = scale * stride;
    uint rcpBcast = simd_broadcast_first(uint(mulz(4294966800.0f, 1.0f / float(div))));
    uint tileOrgX = udiv_approx(px & ~7u, div, rcpBcast) - 2u;
    uint tileOrgY = udiv_approx(py & ~7u, div, rcpBcast) - 2u;

    // Phase 1: Cooperatively load 8x8 tile into plain threadgroup memory (single 128-bit store)
    {
        uint tx = _flat & 7u;
        uint ty = _flat >> 3u;
        uint sx = (tx + tileOrgX) * stride + (sparse ? ((frameIdx >> 2u) & 1u) : 0u);
        uint sy = (ty + tileOrgY) * stride + (sparse ? ((frameIdx >> 3u) & 1u) : 0u);

        uint cx = uint(int(med3_nan(float(int(sx)), 0.0f, rayW - 1.0f)));
        uint cy = uint(int(med3_nan(float(int(sy)), 0.0f, rayH - 1.0f)));

        uint m = as_type<uint>(texMeta.read(uint2(cx, cy), 0u).x);
        float3 ycc = float3(0.0f);
        uint subX = 0u, subY = 0u;
        if (m != 0xffffffffu) {
            float3 rgb = _TEX(_T2fs, (ud5 + 448u) >> 5u).read(uint2(cx, cy), 0u).xyz;
            subX = (m >> 24u) & 1u;
            subY = (m >> 25u) & 1u;
            ycc = rgb_to_tonemapped_ycocg(rgb, _ldcf(bufExp, 0u), toneMul);
        }

        half2 posH = half2(half(float(cx * scale + subX)), half(float(cy * scale + subY)));
        tgTile[(tx << 3u) | ty] = float4(ycc.x, ycc.y, ycc.z, as_type<float>(posH));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Per-pixel bounds, depth & fade early exits
    bool isT0 = (_lid.x == 0u && _lid.y == 0u);
    bool inX = (int(uint(int(outW))) > int(px));
    bool inY = (int(uint(int(outH))) > int(py));
    if (!isT0 && !(inX && inY)) {
        return;
    }

    float depthW = _ldcf(bufMain, 6u * 16u + 0u);
    float depthH = _ldcf(bufMain, 6u * 16u + 4u);
    float rawDepth = _TEX(_T2fs, (ud4 + 3744u) >> 5u).read(uint2(uint(depthW * uvX), uint(depthH * uvY)), 0u).y;

    constant _Buf *bufCam        = _BUF((ud5 + 32u)  >> 5u);
    constant _Buf *bufDepthRemap = _BUF((ud4 + 896u) >> 5u);
    constant _Buf *bufFade       = _BUF((ud4 + 800u) >> 5u);

    float projA  = _ldcf(bufCam, 8u);
    float projB1 = _ldcf(bufCam, 12u) + 1.0f;

    float dr3 = _ldcf(bufDepthRemap, 1324u);
    bool inB = isT0 || (inX && inY);
    float depth = rawDepth;
    if (as_type<uint>(dr3) != 0x3f800000u) {
        if (inB && (dr3 < rawDepth)) {
            depth = rawDepth * _ldcf(bufDepthRemap, 1316u) + _ldcf(bufDepthRemap, 1320u);
        }
        if (inB && !(dr3 < rawDepth)) {
            depth = _ldcf(bufDepthRemap, 1312u) * depth;
        }
    }

    _T2fw texOutRgba = _TEX(_T2fw, (ud5 + 544u) >> 5u);
    _T2fw texOutR9e5 = _TEX(_T2fw, (ud5 + 608u) >> 5u);

    float linDepth0 = projA * (1.0f / (projB1 - depth));
    if (!(inB && (0.0f <= linDepth0))) {
        depth = 0.0f;
    }

    float linDepth = projA * (1.0f / (projB1 - depth));
    float fadeVal = _ldcf(bufFade, 1880u) * sat(_ldcf(bufFade, 1872u) * linDepth + _ldcf(bufFade, 1876u)) + _ldcf(bufFade, 1884u);
    bool fadeZero = (fadeVal == 0.0f);

    if (fadeZero && inB) {
        if (_ldcu(bufMain, 42u * 16u + 0u) == 0u) texOutRgba.write(float4(0.0f), uint2(px, py));
        else                                       texOutR9e5.write(float4(0.0f), uint2(px, py));
        return;
    }
    if (!inB) return;

    bool depthZero = (depth == 0.0f);
    if (!isT0 && depthZero) {
        if (_ldcu(bufMain, 42u * 16u + 0u) == 0u) texOutRgba.write(float4(0.0f), uint2(px, py));
        else                                       texOutR9e5.write(float4(0.0f), uint2(px, py));
        return;
    }

    // Phase 3: Gather hit distance (1 float live across Phase 4 instead of 8!) & center tap
    float4 gMetaF = texMeta.gather(_ab.ss[0].s, float2(uvX, uvY), int2(0), component::x);
    float4 gDistF = _TEX(_T2fs, (ud5 + 64u) >> 5u).gather(_ab.ss[0].s, float2(uvX, uvY), int2(0), component::x);

    bool validForGather = !fadeZero && (isT0 || (inX && inY && !depthZero));
    uint4 gMeta = as_type<uint4>(gMetaF);
    float d0 = (validForGather && gMeta.x != 0xffffffffu && gDistF.x >= 0.0f) ? gDistF.x : 10000.0f;
    float d1 = (validForGather && gMeta.y != 0xffffffffu && gDistF.y >= 0.0f) ? gDistF.y : 10000.0f;
    float d2 = (validForGather && gMeta.z != 0xffffffffu && gDistF.z >= 0.0f) ? gDistF.z : 10000.0f;
    float d3 = (validForGather && gMeta.w != 0xffffffffu && gDistF.w >= 0.0f) ? gDistF.w : 10000.0f;
    float virtDepth = zmin(zmin(zmin(d0, d1), d2), d3) + linDepth;

    uint shift = sparse ? 1u : 0u;
    uint lcx = (rx >> shift) - tileOrgX;
    uint lcy = (ry >> shift) - tileOrgY;

    float3 centerYcc = float3(0.0f);
    {
        uint px2 = px & ~1u, py2 = py & ~1u;
        uint h0 = py2 * 1664525u + 1013904223u;
        uint h1 = (h0 + px2) * 1664525u + 1013904223u;
        uint h2 = h1 * 1664525u + h0;
        uint h3 = h2 ^ (h2 >> 16u);
        uint h4 = (h1 ^ (h1 >> 16u)) + h3 * 1664525u;
        uint h5 = h4 * 1664525u + h3;
        uint jitPx = px2 | (((h4 ^ (h4 >> 16u)) + _ldcu(bufMain, 33u * 16u + 0u)) & 1u);
        uint jitPy = py2 | (((h5 ^ (h5 >> 16u)) + _ldcu(bufMain, 33u * 16u + 4u)) & 1u);
        bool matchJit = (outW == rayW) || (px == jitPx && py == jitPy);
        if ((isT0 || (!depthZero && inX && inY)) && matchJit && (!sparse || curValid)) {
            centerYcc = tgTile[((lcx << 3u) + lcy) & 63u].xyz;
        }
    }

    // Phase 4: Spatial 3x3 neighborhood mean & variance in YCoCg
    half2 negCenterPos = half2(-half(pxF), -half(pyF));
    float3 sum = float3(0.0f);
    float3 sum2 = float3(0.0f);
    half sumW = half(0.0h);

    bool useFallback3x3 = ((validQuads - 5u) <= 3u);
    bool takeBranch1 = isT0 ? useFallback3x3 : (!inX || !inY || depthZero || useFallback3x3);

    if (takeBranch1) {
        #pragma nounroll
        for (int dx = -1; dx <= 1; ++dx) {
            uint x1 = uint(int(lcx) + dx);
            uint x2 = uint(int(lcx) + (dx << 1));
            bool ax = (dx != 0);
            for (int dy = -1; dy <= 1; ++dy) {
                uint y1 = uint(int(lcy) + dy);
                bool ay = (dy != 0);
                float4 tv = tgTile[((x1 << 3u) + y1) & 63u];

                if ((ax || ay) && !is_nz3(tv.xyz)) {
                    uint y2 = uint(int(lcy) + (dy << 1));
                    tv = tgTile[((x2 << 3u) + y2) & 63u];
                    if (ax && ay) {
                        if (!is_nz3(tv.xyz)) tv = tgTile[((x2 << 3u) + y1) & 63u];
                        if (!is_nz3(tv.xyz)) tv = tgTile[((x1 << 3u) + y2) & 63u];
                    }
                }
                accum_tap(tv, negCenterPos, sum, sum2, sumW);
            }
        }
    } else if (!sparse) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint xOff = uint(int(lcx) + dx) << 3u;
            accum_tap(tgTile[(xOff + (lcy - 1u)) & 63u], negCenterPos, sum, sum2, sumW);
            accum_tap(tgTile[(xOff +  lcy      ) & 63u], negCenterPos, sum, sum2, sumW);
            accum_tap(tgTile[(xOff + (lcy + 1u)) & 63u], negCenterPos, sum, sum2, sumW);
        }
    } else {
        float fSeed = float((frameIdx + px) & 63u);
        float ignBase = 5.588238f * fSeed;
        float ignOffM1 = mulz(0.00583715f, fma(5.588238f, fSeed, -1.0f));
        float ignOff0  = 0.032619383f * fSeed;
        float ignOffP1 = mulz(0.00583715f, fma(5.588238f, fSeed,  1.0f));

        #pragma nounroll
        for (int dx = -1; dx <= 1; ++dx) {
            int s0 = (ign_step(ignBase, ignOffM1, dx) > 0.5f) ? 1 : 2;
            accum_tap(tgTile[((uint(int(lcx) + s0 * dx) << 3u) + uint(int(lcy) - s0)) & 63u], negCenterPos, sum, sum2, sumW);
            int s1 = (ign_step(ignBase, ignOff0, dx) > 0.5f) ? 1 : 2;
            accum_tap(tgTile[((uint(int(lcx) + s1 * dx) << 3u) + lcy) & 63u], negCenterPos, sum, sum2, sumW);
            int s2 = (ign_step(ignBase, ignOffP1, dx) > 0.5f) ? 1 : 2;
            accum_tap(tgTile[((uint(int(lcx) + s2 * dx) << 3u) + uint(int(lcy) + s2)) & 63u], negCenterPos, sum, sum2, sumW);
        }
    }

    // Phase 5: Mean, std-dev & virtual reflection point reprojection
    float sumWf = float(sumW);
    float invSumW = 1.0f / sumWf;
    float3 meanYcc = float3(mulz(invSumW, sum.x), mulz(invSumW, sum.y), mulz(invSumW, sum.z));
    float3 stdYcc  = float3(
        sqrt(fabs(fma(invSumW, sum2.x, -0.0f - meanYcc.x * meanYcc.x))),
        sqrt(fabs(fma(invSumW, sum2.y, -0.0f - meanYcc.y * meanYcc.y))),
        sqrt(fabs(fma(invSumW, sum2.z, -0.0f - meanYcc.z * meanYcc.z)))
    );

    bool centerActive = is_nz3(centerYcc) && !fadeZero && (isT0 || (inX && inY && !depthZero));
    float3 curYcc = (!centerActive && (sumWf > 0.0f)) ? meanYcc : centerYcc;

    float curHistUvX, curHistUvY;
    bool curInScr;
    {
        float ndcX = fma(uvX, 2.0f, -1.0f);
        float ndcY = fma(1.0f - uvY, 2.0f, -1.0f);
        float pX = mulz(fma(_ldcf(bufCam, 16u), ndcX, fma(_ldcf(bufCam, 20u), ndcY, _ldcf(bufCam, 24u))), virtDepth);
        float pY = mulz(fma(_ldcf(bufCam, 28u), ndcX, fma(_ldcf(bufCam, 32u), ndcY, _ldcf(bufCam, 36u))), virtDepth);
        float pZ = mulz(fma(_ldcf(bufCam, 40u), ndcX, fma(ndcY, _ldcf(bufCam, 44u), _ldcf(bufCam, 48u))), virtDepth);

        constant _Buf *bufReproj = _BUF((ud5 + 640u) >> 5u);
        float clipW = _ldcf(bufReproj, 29u * 16u + 12u) + fma(_ldcf(bufReproj, 28u * 16u + 12u), pZ, fma(_ldcf(bufReproj, 27u * 16u + 12u), pY, mulz(_ldcf(bufReproj, 26u * 16u + 12u), pX)));
        float clipX = _ldcf(bufReproj, 29u * 16u +  0u) + fma(_ldcf(bufReproj, 28u * 16u +  0u), pZ, fma(_ldcf(bufReproj, 27u * 16u +  0u), pY, mulz(_ldcf(bufReproj, 26u * 16u +  0u), pX)));
        float clipY = _ldcf(bufReproj, 29u * 16u +  4u) + fma(_ldcf(bufReproj, 28u * 16u +  4u), pZ, fma(_ldcf(bufReproj, 27u * 16u +  4u), pY, mulz(_ldcf(bufReproj, 26u * 16u +  4u), pX)));
        float invClipW = 1.0f / clipW;
        float pNdcX = mulz(clipX, invClipW);
        float pNdcY = mulz(clipY, invClipW);

        curHistUvX = fma(pNdcX,  0.5f, 0.5f);
        curHistUvY = fma(pNdcY, -0.5f, 0.5f);
        curInScr   = !(fabs(pNdcX) > 1.0f || fabs(pNdcY) > 1.0f);
    }

    uint histDimOff = (ud6 + 3u) << 4u;
    float histW    = _ldcf(bufMain, histDimOff + 0u);
    float histH    = _ldcf(bufMain, histDimOff + 4u);
    float invHistW = _ldcf(bufMain, histDimOff + 8u);
    float invHistH = _ldcf(bufMain, histDimOff + 12u);

    _T2fs texHistMask = _TEX(_T2fs, (ud5 + 96u)  >> 5u);
    _T2fs texHistRgb  = _TEX(_T2fs, (ud5 + 288u) >> 5u);
    float histExp     = _ldcf(_BUF((ud4 + 1088u) >> 5u), 0u);
    float invStdY     = 1.0f / stdYcc.x;

    float3 histYcc   = float3(0.0f);
    float  histUvX   = curHistUvX;
    float  histUvY   = curHistUvY;
    bool   histValid = false;
    float  virtScore = 0.0f;

    // Single non-unrolled history fetch loop (1 copy -> minimal register pressure & I-cache!)
    #pragma nounroll
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (attempt == 1) {
            virtScore = exp2(-10.0f * zmax0(mulz(fabs(histYcc.x - meanYcc.x) - stdYcc.x, invStdY)));
            if (!(virtScore < 0.5f) && histValid) break;

            float sceneDepthRaw = _TEX(_T2fs, (ud4 + 3008u) >> 5u).read(uint2(px, py), 0u).x;
            float invSD = 1.0f / (projB1 - sceneDepthRaw);
            float sceneLinD = mulz(projA, invSD);
            float relDepthDiff = sat(mulz(fabs(fma(projA, invSD, -0.0f - linDepth)), 1.0f / zmax(0.001f, sceneLinD)));
            if (!(relDepthDiff < 0.125f)) break;

            float2 mv = _TEX(_T2fs, (ud4 + 2112u) >> 5u).read(uint2(px, py), 0u).xy;
            curHistUvX = fma(_ldcf(bufCam, 76u), mv.x, uvX);
            curHistUvY = fma(_ldcf(bufCam, 80u), mv.y, uvY);
            curInScr = (fabs(fma(curHistUvX, 2.0f, -1.0f)) <= 1.0f) &&
                       (fabs(fma(curHistUvY, 2.0f, -1.0f)) <= 1.0f);
        }

        if (!curInScr) continue;

        float hPxF = zmax0(fma(curHistUvX, histW, -0.5f));
        float hPyF = zmax0(fma(curHistUvY, histH, -0.5f));
        float gU   = sat(mulz(invHistW, floor(hPxF) + 1.0f));
        float gV   = sat(mulz(invHistH, floor(hPyF) + 1.0f));

        int ix0 = int(hPxF), iy0 = int(hPyF);
        int ix1 = int(hPxF + 1.0f), iy1 = int(hPyF + 1.0f);
        float fx = fract_clamp(hPxF);
        float fy = fract_clamp(hPyF);
        float omx = 1.0f - fx;
        float omy = 1.0f - fy;

        int tx0 = (ix0 + int(uint(ix0 >> 31) >> 28u)) >> 4;
        int ty0 = (iy0 + int(uint(iy0 >> 31) >> 28u)) >> 4;
        int tx1 = (ix1 + int(uint(ix1 >> 31) >> 28u)) >> 4;
        int ty1 = (iy1 + int(uint(iy1 >> 31) >> 28u)) >> 4;

        uint bx0 = uint(tx0) >> 3u, bx1 = uint(tx1) >> 3u;
        uint by0 = uint(ty0) >> 2u, by1 = uint(ty1) >> 2u;

        uint m00, m10, m01, m11;
        if (bx0 == bx1 && by0 == by1) {
            m00 = as_type<uint>(texHistMask.read(uint2(bx0, by0), 0u).x);
            m10 = m00; m01 = m00; m11 = m00;
        } else {
            m01 = as_type<uint>(texHistMask.read(uint2(bx0, by1), 0u).x);
            m11 = as_type<uint>(texHistMask.read(uint2(bx1, by1), 0u).x);
            m00 = as_type<uint>(texHistMask.read(uint2(bx0, by0), 0u).x);
            m10 = as_type<uint>(texHistMask.read(uint2(bx1, by0), 0u).x);
        }

        uint yBit0 = (uint(ty0) << 3u) & 24u;
        uint yBit1 = (uint(ty1) << 3u) & 24u;
        uint xBit0 = uint(tx0) & 7u;
        uint xBit1 = uint(tx1) & 7u;

        float tw01 = ((m01 & (1u << ((yBit1 | xBit0) & 31u))) != 0u) ? (omx * fy)  : 0.0f;
        float tw11 = ((m11 & (1u << ((yBit1 | xBit1) & 31u))) != 0u) ? (fy  * fx)  : 0.0f;
        float tw10 = ((m10 & (1u << ((yBit0 | xBit1) & 31u))) != 0u) ? (omy * fx)  : 0.0f;
        float tw00 = ((m00 & (1u << ((yBit0 | xBit0) & 31u))) != 0u) ? (omy * omx) : 0.0f;

        if (!(tw11 > 0.0f || tw01 > 0.0f || tw10 > 0.0f || tw00 > 0.0f)) continue;

        float invSum = 1.0f / (((tw11 + tw01) + tw10) + tw00);
        float w01 = tw01 * invSum;
        float w11 = tw11 * invSum;
        float w10 = tw10 * invSum;
        float w00 = tw00 * invSum;

        float4 gr = texHistRgb.gather(_ab.ss[1].s, float2(gU, gV), int2(0), component::x);
        float4 gg = texHistRgb.gather(_ab.ss[1].s, float2(gU, gV), int2(0), component::y);
        float4 gb = texHistRgb.gather(_ab.ss[1].s, float2(gU, gV), int2(0), component::z);

        float fw_y = (((gg.y + gr.y) + gb.y) > 0.0f) ? w11 : 0.0f;
        float fw_x = (((gg.x + gr.x) + gb.x) > 0.0f) ? w01 : 0.0f;
        float fw_w = (((gg.w + gr.w) + gb.w) > 0.0f) ? w00 : 0.0f;
        float fw_z = (((gg.z + gr.z) + gb.z) > 0.0f) ? w10 : 0.0f;

        float wSum = (fw_x + fw_y) + (fw_z + fw_w);
        float sr = fma(gr.z, fw_z, fma(gr.w, fw_w, fma(gr.x, fw_x, mulz(gr.y, fw_y))));
        float sg = fma(gg.z, fw_z, fma(gg.w, fw_w, fma(gg.x, fw_x, mulz(gg.y, fw_y))));
        float sb = fma(gb.z, fw_z, fma(gb.w, fw_w, fma(gb.x, fw_x, mulz(gb.y, fw_y))));

        if (wSum > 0.0f) {
            float invW = 1.0f / wSum;
            sr = mulz(sr, invW);
            sg = mulz(sg, invW);
            sb = mulz(sb, invW);
        }

        float er = mulz(histExp, sr);
        float eg = mulz(histExp, sg);
        float eb = mulz(histExp, sb);

        if (attempt == 0) {
            if (!is_nz3(float3(er, eg, eb))) {
                histYcc = float3(er, eg, eb);
                histValid = false;
            } else {
                histYcc = rgb_to_tonemapped_ycocg(float3(sr, sg, sb), histExp, toneMul);
                histValid = true;
            }
        } else {
            float luma = fma(0.0721f, eb, fma(0.2125f, er, mulz(0.7154f, eg)));
            float invTone = 1.0f / fma(luma, toneMul, 1.0f);
            float hg = mulz(eg, invTone) * 0.5f;
            float rbSum = mulz(invTone, mulz(histExp, sb + sr));
            float mvY = fma(0.25f, rbSum, hg);
            float mvScore = exp2(-10.0f * zmax0(mulz(fabs(mvY - meanYcc.x) - stdYcc.x, invStdY)));

            if (mvScore > virtScore) {
                float tr = mulz(er, invTone);
                float tb = mulz(eb, invTone);
                float mvCg = fma(-0.25f, tb, fma(-0.25f, tr, hg));
                float mvCo = mulz(mulz(histExp, (sr - sb) * 0.5f), invTone);
                histYcc = float3(mvY, mvCo, mvCg);
                histUvX = curHistUvX;
                histUvY = curHistUvY;
                histValid = true;
            }
        }
    }

    // Phase 7: Temporal variance clamping & blending
    float3 outYcc = meanYcc;
    if (histValid && (_ldcu(bufMain, 39u * 16u + 4u) != 0u)) {
        uint maxFrames = _ldcu(bufMain, 8u * 16u + 0u);
        uint enableClamp = _ldcu(bufMain, 10u * 16u + 0u);

        float twoStd = stdYcc.x + stdYcc.x;
        float conf = sat(mulz(-0.0f - fma(stdYcc.x, -2.0f, fabs(histYcc.x - meanYcc.x)), 1.0f / twoStd) + 1.0f);

        int mf = (int(maxFrames) < 31) ? int(maxFrames) : 31;
        int pow2 = int(1u << (uint(mf - 1) & 31u));
        int effFrames = (mf < pow2) ? mf : pow2;
        float maxAlpha = 1.0f - (1.0f / float(effFrames));
        float alpha = centerActive ? zmax(0.25f, mulz(conf, maxAlpha)) : as_type<float>(1065017672u);

        float3 histClamped = histYcc;
        if (enableClamp != 0u) {
            float gamma = _ldcf(bufMain, 8u * 16u + 8u);
            float negGamma = -0.0f - gamma;
            float dxUv = histUvX - uvX;
            float dyUv = histUvY - uvY;
            float uvDist = sqrt(fma(dyUv, dyUv, dxUv * dxUv));
            float distW = mulz(sat(50.0f * (-0.0f - uvDist) + 1.0f), conf);

            float cY  = med3_nan(histYcc.x, fma(negGamma, stdYcc.x, meanYcc.x), fma(gamma, stdYcc.x, meanYcc.x));
            float cCo = med3_nan(histYcc.y, fma(negGamma, stdYcc.y, meanYcc.y), fma(gamma, stdYcc.y, meanYcc.y));
            float cCg = med3_nan(histYcc.z, fma(negGamma, stdYcc.z, meanYcc.z), fma(gamma, stdYcc.z, meanYcc.z));

            histClamped.x = fma(distW, histYcc.x - cY,  cY);
            histClamped.y = fma(histYcc.y - cCo, distW, cCo);
            histClamped.z = fma(histYcc.z - cCg, distW, cCg);
        }

        outYcc = fma(histClamped - curYcc, float3(alpha), curYcc);
    }

    // Phase 8: Inverse YCoCg, inverse tone-map, exposure restore & output write
    uint useRgb9e5 = _ldcu(bufMain, 42u * 16u + 0u);
    bool virtBad = !(0.0f < virtDepth);
    bool skipFinal = isT0 ? (depthZero || virtBad) : ((inX && inY && depthZero) || virtBad);
    if (skipFinal) {
        if (useRgb9e5 == 0u) texOutRgba.write(float4(0.0f), uint2(px, py));
        else                 texOutR9e5.write(float4(0.0f), uint2(px, py));
        return;
    }

    float r0 = (outYcc.y + outYcc.x) - outYcc.z;
    float g0 = outYcc.z + outYcc.x;
    float b0 = (outYcc.x - outYcc.y) - outYcc.z;

    float outLuma = fma(0.0721f, b0, fma(0.2125f, r0, mulz(0.7154f, g0)));
    float invUnTone = 1.0f / fma(-0.0f - outLuma, toneMul, 1.0f);
    float invExp = _ldcf(bufExp, 4u);

    float outR = mulz(invExp, mulz(invUnTone, r0));
    float outG = mulz(invExp, mulz(invUnTone, g0));
    float outB = mulz(invExp, mulz(invUnTone, b0));

    if (useRgb9e5 == 0u) {
        texOutRgba.write(float4(outR, outG, outB, 0.0f), uint2(px, py));
    } else {
        float enc = encode_rgb9e5(outR, outG, outB);
        texOutR9e5.write(float4(enc, enc, enc, enc), uint2(px, py));
    }
}
