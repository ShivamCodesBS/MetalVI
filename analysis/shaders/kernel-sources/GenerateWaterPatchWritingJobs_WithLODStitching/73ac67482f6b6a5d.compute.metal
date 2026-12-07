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

static inline void _stc(device uchar *p, ulong len, uint o, uint v) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul);
    *q = v;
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

static inline float sat(float x) {
    return fmin(fmax(x, 0.0f), 1.0f);
}

static inline float med3_01(float a) {
    float mn = fmin(a, 0.0f);
    float mx = fmax(a, 0.0f);
    bool nan_a = ((as_type<uint>(a) & 0x7fffffffu) > 0x7f800000u);
    return nan_a ? fmin(mn, 1.0f) : fmax(mn, fmin(mx, 1.0f));
}

static inline uint umed3(uint a, uint b, uint c) {
    uint mn = (a < b) ? a : b;
    uint mx = (a > b) ? a : b;
    uint m2 = (mx < c) ? mx : c;
    return (mn > m2) ? mn : m2;
}

static inline uint imed3_03(uint x) {
    int ix = int(x);
    int mn = (ix < 0) ? ix : 0;
    int mx = (ix > 0) ? ix : 0;
    int m2 = (mx < 3) ? mx : 3;
    return uint((mn > m2) ? mn : m2);
}

static inline float frustumPlaneEval(float4 p, float minX, float minY, float minZ, float sizeX, float sizeY, float sizeZ) {
    float c = fma(p.x, minX, fma(p.y, minY, fma(p.z, minZ, p.w)));
    float dx = zmax0(mulz(p.x, sizeX));
    float dy = zmax0(mulz(p.y, sizeY));
    float dz = zmax0(mulz(p.z, sizeZ));
    return ((dx + c) + dy) + dz;
}

static inline uint computeNeighborLOD(
    uint nx, uint ny, uint nShift,
    float negMinGridX, float negMinGridY,
    float gridScale, float originX, float originY,
    float z, float z2, float scaleZ,
    float w15y, float w15z, float zTerm, float invW15x,
    float negW14y, float invSlopePosInf, float w14w,
    float lodFactor, float invTileSize, uint minLod)
{
    float stepF = float(1u << (nShift & 31u));
    float cx = fma(gridScale, fma(stepF, 0.5f + float(int(nx)), negMinGridX), originX);
    float cy = fma(gridScale, fma(stepF, 0.5f + float(int(ny)), negMinGridY), originY);

    float dist = sqrt(fma(cx, cx, fma(cy, cy, z2)));
    float invDist = 1.0f / zmax(0.0001f, dist);
    float dx = mulz(cx, invDist);
    float dy = mulz(cy, invDist);
    float dz = mulz(z, invDist);

    float dot = fma(dz, fma(scaleZ, fma(z, invDist, -1.0f), 1.0f),
                fma(dx, mulz(scaleZ, dx), mulz(dy, mulz(scaleZ, dy))));
    float proj = med3_01(mulz(fma(w15y, cx, fma(w15z, cy, zTerm)), invW15x));
    float t = sat(mulz(invSlopePosInf, fma(proj, 1.0f - fabs(dot), negW14y)));
    float scale2 = fma(w14w, t, 1.0f) * 2.0f;
    float val = mulz(mulz(lodFactor, mulz(dist, scale2)), invTileSize);
    uint rawLod = uint(log2(float(int(val))));
    return umed3(rawLod, minLod, uint(nShift + 4294967293u));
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
    threadgroup uint s1Big[2], s1Sub[2], s1Out[2];
    threadgroup uint tgAlloc[3];
    threadgroup uint s2Clamped[2], s2Groups[2], s2Emit[2];

    uint gBase = _ab.ud[4];
    uint lBase = _ab.ud[5];

    uint lidX = _flat & 7u;
    uint lidY = _flat >> 3u;

    // Group-uniform job header
    uint jobHdr = as_type<uint>(_TEX(_Tbfr, (lBase + 32u) >> 5u).read(_gid.x).x);
    uint bodyIdx = jobHdr & 65535u;
    uint tileLin = jobHdr >> 16u;

    constant _Buf *bodyBuf = _BUF(lBase >> 5u);
    uint bodyOff = bodyIdx * 84u;

    uint b0  = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff);
    uint b4  = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 4u);
    uint b12 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 12u);
    float originX  = _ldcf(bodyBuf, bodyOff + 16u);
    float originY  = _ldcf(bodyBuf, bodyOff + 20u);
    float baseMinZ = _ldcf(bodyBuf, bodyOff + 24u);
    float bodyMaxX = _ldcf(bodyBuf, bodyOff + 28u);
    float bodyMaxY = _ldcf(bodyBuf, bodyOff + 32u);
    float baseMaxZ = _ldcf(bodyBuf, bodyOff + 36u);
    uint b40 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 40u);
    uint b44 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 44u);
    uint b52 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 52u);
    uint b60 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 60u);
    uint b64 = _ldc(bodyBuf->p, bodyBuf->meta, bodyOff + 64u);

    uint lodShift = b40 & 31u;
    uint cellStep = 1u << lodShift;
    uint cellMask = cellStep - 1u;

    uint minGridX = ((b64 >> 16u) & 255u) | (((b60 >> 16u) & 65535u) << 8u);
    uint maxGridX = (b64 & 255u) | (((b0 >> 16u) & 65535u) << 8u);
    uint minGridY = (b64 >> 24u) | ((b60 << 8u) & 16776960u);
    uint maxGridY = ((b64 >> 8u) & 255u) | ((b0 << 8u) & 16776960u);

    uint minX_lod = minGridX >> lodShift;
    uint maxX_lod = (maxGridX + cellMask) >> lodShift;
    uint minY_lod = minGridY >> lodShift;
    uint maxY_lod = (maxGridY + cellMask) >> lodShift;

    if ((minX_lod >= maxX_lod) || (minY_lod >= maxY_lod)) {
        return;
    }

    // Exact unsigned divmod matching translated code (even when tilesX == 0)
    uint tilesX = ((7u - minX_lod) + maxX_lod) >> 3u;
    float invTilesX = 1.0f / float(tilesX);
    uint rcpEst = uint(mulz(4294966800.0f, invTilesX));
    uint negTilesX = 0u - tilesX;
    uint corr = uint((ulong(rcpEst) * ulong(negTilesX * rcpEst)) >> 32ul);
    uint magic = rcpEst + corr;
    uint q0 = uint((ulong(tileLin) * ulong(magic)) >> 32ul);
    uint rem0 = tileLin - q0 * tilesX;
    bool ge1 = (tilesX <= rem0);
    uint rem1 = ge1 ? (rem0 - tilesX) : rem0;
    uint q1 = ge1 ? (q0 + 1u) : q0;
    bool ge2 = (tilesX <= rem1);
    uint tileX = ge2 ? (rem1 - tilesX) : rem1;
    uint tileY = ge2 ? (q1 + 1u) : q1;

    // Whole-threadgroup bounds check: if tile origin is already past max, no lane can be in bounds!
    uint localX = (tileX << 3u) + lidX;
    uint localY = (tileY << 3u) + lidY;
    uint patchX = minX_lod + localX;
    uint patchY = minY_lod + localY;
    bool inBounds = (minX_lod <= patchX) && (minY_lod <= patchY) && (patchX < maxX_lod) && (patchY < maxY_lod);

    bool hasOutput = false;
    uint outMinX = 0u, outMaxX = 0u, outMinY = 0u, outMaxY = 0u;
    uint outW = 0u, outH = 0u, numSub = 0u;
    uint selfLod = 0u, stitchMask = 0u;

    constant _Buf *cbCull = _BUF((lBase + 352u) >> 5u);
    _U4 cull0 = _ldcu4(cbCull, 0u);
    float gridScale = as_type<float>(cull0.y);

    if (inBounds) {
        float negMinGridX = -0.0f - float(minGridX);
        float negMinGridY = -0.0f - float(minGridY);
        float stepF = float(cellStep);
        float halfStepF = mulz(0.5f, stepF);

        float relGX = fma(0.5f + float(int(patchX)), stepF, negMinGridX);
        float relGY = fma(0.5f + float(int(patchY)), stepF, negMinGridY);
        float centerX = fma(gridScale, relGX, originX);
        float centerY = fma(gridScale, relGY, originY);
        float centerZ = (baseMaxZ + baseMinZ) * 0.5f;
        float centerOffX = mulz(gridScale, relGX);

        float minX = fma(gridScale, -0.0f - halfStepF, centerX);
        float minY = fma(gridScale, -0.0f - halfStepF, centerY);
        float maxX = fma(gridScale, halfStepF, centerX);
        float maxY = fma(gridScale, halfStepF, centerY);

        bool alive = true;

        // 1. Alpha mask texture check
        if (b52 != 0u) {
            _T2fs maskTex = _TEX(_T2fs, b52);
            float invBodyW = 1.0f / (bodyMaxX - originX);
            float invNegBodyD = 1.0f / (originY - bodyMaxY);
            float uC = mulz(centerOffX, invBodyW);
            float vC = mulz(centerY - bodyMaxY, invNegBodyD);
            float aC = maskTex.sample(_ab.ss[0].s, float2(uC, vC), level(0.0f)).w;
            if (aC > 0.0f) {
                alive = true;
            } else {
                float u0 = mulz(minX - originX, invBodyW);
                float u1 = mulz(maxX - originX, invBodyW);
                float v0 = mulz(minY - bodyMaxY, invNegBodyD);
                float v1 = mulz(maxY - bodyMaxY, invNegBodyD);
                float a00 = maskTex.sample(_ab.ss[0].s, float2(u0, v0), level(0.0f)).w;
                float a01 = maskTex.sample(_ab.ss[0].s, float2(u0, v1), level(0.0f)).w;
                float a11 = maskTex.sample(_ab.ss[0].s, float2(u1, v1), level(0.0f)).w;
                float a10 = maskTex.sample(_ab.ss[0].s, float2(u1, v0), level(0.0f)).w;
                if ((a00 > 0.0f) || (a01 > 0.0f) || (a11 > 0.0f) || (a10 > 0.0f)) {
                    alive = true;
                } else if ((b44 & 262144u) != 0u) {
                    uint mw = is_null_texture(maskTex) ? 65536u : (((maskTex.get_width(0u) - 1u) & 65535u) + 1u);
                    uint mh = is_null_texture(maskTex) ? 65536u : (((maskTex.get_height(0u) - 1u) & 65535u) + 1u);
                    float patchWorld = mulz(gridScale, stepF);
                    float txSpan = mulz(float(mw), mulz(patchWorld, invBodyW));
                    float tySpan = mulz(mulz(patchWorld, 1.0f / (bodyMaxY - originY)), float(mh));
                    float mipL = float(int(ceil(log2(zmax(txSpan, tySpan)))));
                    float aM = maskTex.sample(_ab.ss[0].s, float2(uC, vC), level(mipL)).w;
                    alive = (aM > 0.0f);
                } else {
                    alive = false;
                }
            }
        }

        // 2. Shoreline bounds texture check
        if (alive && b12 != 0u) {
            _T2fs shoreTex = _TEX(_T2fs, b12);
            uint shH = is_null_texture(shoreTex) ? 65536u : (((shoreTex.get_height(0u) - 1u) & 65535u) + 1u);
            float invShH = 1.0f / float(shH);
            float rowBase = float((b44 << 2u) & 262140u);

            float invBodyW = 1.0f / (bodyMaxX - originX);
            float invNegBodyD = 1.0f / (originY - bodyMaxY);
            float invBodyD = 1.0f / (bodyMaxY - originY);
            float uN = mulz(centerOffX, invBodyW);
            float vN = mulz(centerY - bodyMaxY, invNegBodyD);
            float padPos = mulz(gridScale, mulz(8.0f, stepF));
            float padNeg = mulz(gridScale, mulz(-8.0f, stepF));

            float r2 = shoreTex.sample(_ab.ss[1].s, float2(vN, mulz(2.5f + rowBase, invShH)), level(0.0f)).x;
            float r0 = shoreTex.sample(_ab.ss[1].s, float2(uN, mulz(0.5f + rowBase, invShH)), level(0.0f)).x;
            float r3 = shoreTex.sample(_ab.ss[1].s, float2(vN, mulz(3.5f + rowBase, invShH)), level(0.0f)).x;

            float limXHi = fma(padPos, invBodyW, r3);
            float limXLo = fma(padNeg, invBodyW, 1.0f - r2);
            float limYLo = fma(padNeg, invBodyD, 1.0f - r0);

            if ((uN < limXHi) && (uN > limXLo) && (vN > limYLo)) {
                float r1 = shoreTex.sample(_ab.ss[1].s, float2(uN, mulz(1.5f + rowBase, invShH)), level(0.0f)).x;
                float limYHi = fma(padPos, invBodyD, r1);
                alive = (vN < limYHi);
            } else {
                alive = false;
            }
        }

        // 3. Wave displacement + Z bounds + horizontal expansion
        if (alive) {
            bool isNonOcean = ((b40 >> 25u) != 0u);
            float disp = 0.0f;
            if (isNonOcean) {
                if (uint(b40 + 4127195136u) <= 134217727u) {
                    _U4 cull1 = _ldcu4(cbCull, 1u);
                    disp = (cull1.w == 0u)
                        ? as_type<float>(cull1.z)
                        : _TEX(_T2fs, (lBase + 128u) >> 5u).read(uint2(0u, 0u), 0u).x;
                }
            } else {
                _U4 cull1 = _ldcu4(cbCull, 1u);
                constant _Buf *cbWater = _BUF((gBase + 4768u) >> 5u);
                float4 w1 = _ldcf4(cbWater, 1u);
                float baseDisp = w1.z + (w1.x + w1.y);
                if (cull1.w == 0u) {
                    disp = as_type<float>(cull1.z) + baseDisp;
                } else {
                    float t96 = _TEX(_T2fs, (lBase + 96u) >> 5u).read(uint2(0u, 0u), 0u).x;
                    float t128 = _TEX(_T2fs, (lBase + 128u) >> 5u).read(uint2(0u, 0u), 0u).x;
                    disp = zmax(t96, t128) + baseDisp;
                }
            }

            float minZ = baseMinZ - disp;
            float topZ = baseMaxZ + disp;
            float cullMinX = minX, cullMinY = minY, cullMaxX = maxX, cullMaxY = maxY;
            if (!isNonOcean) {
                cullMinX = -1.15f + minX;
                cullMinY = -1.15f + minY;
                cullMaxX =  1.15f + maxX;
                cullMaxY =  1.15f + maxY;
                topZ = 1.7f + topZ;
            }

            // 4. Frustum culling (6 planes)
            float sizeX = cullMaxX - cullMinX;
            float sizeY = cullMaxY - cullMinY;
            float sizeZ = topZ - minZ;

            float4 p0 = _ldcf4(cbCull, 2u);
            float4 p1 = _ldcf4(cbCull, 3u);
            float4 p2 = _ldcf4(cbCull, 4u);
            float4 p3 = _ldcf4(cbCull, 5u);
            float4 p4 = _ldcf4(cbCull, 6u);
            float4 p5 = _ldcf4(cbCull, 7u);

            uint signBits =
                as_type<uint>(frustumPlaneEval(p0, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ)) |
                as_type<uint>(frustumPlaneEval(p1, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ)) |
                as_type<uint>(frustumPlaneEval(p2, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ)) |
                as_type<uint>(frustumPlaneEval(p3, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ)) |
                as_type<uint>(frustumPlaneEval(p4, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ)) |
                as_type<uint>(frustumPlaneEval(p5, cullMinX, cullMinY, minZ, sizeX, sizeY, sizeZ));

            alive = ((signBits >> 31u) == 0u);

            // 5. Hi-Z occlusion culling
            if (alive && cull0.z != 0u) {
                constant _Buf *cbView = _BUF((lBase + 320u) >> 5u);
                float4 m0 = _ldcf4(cbView, 22u);
                float4 m1 = _ldcf4(cbView, 23u);
                float4 m2 = _ldcf4(cbView, 24u);
                float4 m3 = _ldcf4(cbView, 25u);

                float zx0 = mulz(m0.z, cullMinX), wx0 = mulz(m0.w, cullMinX);
                float zx1 = mulz(m0.z, cullMaxX), wx1 = mulz(m0.w, cullMaxX);

                float z00 = fma(m1.z, cullMinY, zx0), w00 = fma(m1.w, cullMinY, wx0);
                float z10 = fma(m1.z, cullMinY, zx1), w10 = fma(m1.w, cullMinY, wx1);
                float z01 = fma(m1.z, cullMaxY, zx0), w01 = fma(m1.w, cullMaxY, wx0);
                float z11 = fma(m1.z, cullMaxY, zx1), w11 = fma(m1.w, cullMaxY, wx1);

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

                    float xx0 = mulz(m0.x, cullMinX), xx1 = mulz(m0.x, cullMaxX);
                    float yx0 = mulz(m0.y, cullMinX), yx1 = mulz(m0.y, cullMaxX);

                    float x00 = fma(cullMinY, m1.x, xx0), x10 = fma(cullMinY, m1.x, xx1);
                    float x01 = fma(cullMaxY, m1.x, xx0), x11 = fma(cullMaxY, m1.x, xx1);
                    float y00 = fma(cullMinY, m1.y, yx0), y10 = fma(cullMinY, m1.y, yx1);
                    float y01 = fma(cullMaxY, m1.y, yx0), y11 = fma(cullMaxY, m1.y, yx1);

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

                    _T2fs hizTex = _TEX(_T2fs, (lBase + 160u) >> 5u);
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

                    alive = (maxNDCZ >= minDepth);
                }
            }

            // 6. LOD + 4-neighbor stitching computation
            if (alive) {
                float bodyW = bodyMaxX - originX;
                float bodyH = baseMaxZ - baseMinZ;
                float bodyD = bodyMaxY - originY;

                float patchZ = centerZ;
                if (b4 != 0u) {
                    float uH = mulz(centerOffX, 1.0f / bodyW);
                    float vH = mulz(centerY - bodyMaxY, 1.0f / (originY - bodyMaxY));
                    float hSample = _TEX(_T2fs, b4).sample(_ab.ss[3].s, float2(uH, vH), level(0.0f)).x;
                    patchZ = fma(hSample, bodyH, baseMinZ);
                }

                float4 w14 = _ldcf4(cbCull, 14u);
                float4 w15 = _ldcf4(cbCull, 15u);
                _U4 w11 = _ldcu4(cbCull, 11u);
                constant _Buf *cbView = _BUF((lBase + 320u) >> 5u);
                float view5y = _ldcf(cbView, 5u * 16u + 4u);
                constant _Buf *buf64 = _BUF((lBase + 64u) >> 5u);
                float b64_72 = _ldcf(buf64, 72u);

                float maxBodyDim = zmax(zmax(bodyW, bodyD), bodyH);
                float scaleZ = mulz(bodyH, 1.0f / maxBodyDim);
                float invW15x = 1.0f / w15.x;
                float zTerm = mulz(w15.w, patchZ);
                float z2 = mulz(patchZ, patchZ);

                float invSlopeRaw = 1.0f / (w14.z - w14.y);
                float invSlopePosInf = isinf(invSlopeRaw) ? fabs(invSlopeRaw) : invSlopeRaw;
                float negW14y = -0.0f - w14.y;
                float invTileSize = 1.0f / mulz(gridScale, mulz(b64_72, view5y));
                float lodFactor = as_type<float>(cull0.x);

                uint minLod = (!isNonOcean) ? w11.x : ((b40 < 201326592u) ? w11.y : w11.z);

                // Self LOD
                float distS = sqrt(fma(patchZ, patchZ, fma(centerX, centerX, mulz(centerY, centerY))));
                float invDistS = 1.0f / zmax(0.0001f, distS);
                float dxS = mulz(centerX, invDistS);
                float dyS = mulz(centerY, invDistS);
                float dzS = mulz(patchZ, invDistS);
                float dotS = fma(dzS, fma(scaleZ, fma(patchZ, invDistS, -1.0f), 1.0f),
                             fma(dxS, mulz(scaleZ, dxS), mulz(dyS, mulz(scaleZ, dyS))));
                float projS = med3_01(mulz(fma(w15.w, patchZ, fma(w15.y, centerX, mulz(w15.z, centerY))), invW15x));
                float tS = sat(mulz(invSlopePosInf, fma(projS, 1.0f - fabs(dotS), negW14y)));
                float valS = mulz(mulz(lodFactor, mulz(distS, fma(w14.w, tS, 1.0f) * 2.0f)), invTileSize);
                uint rawLodS = uint(log2(float(int(valS))));
                selfLod = umed3(rawLodS, minLod, uint(lodShift + 4294967293u));

                uint leftLodCfg   = (b40 >> 5u) & 31u;
                uint rightLodCfg  = (b40 >> 10u) & 31u;
                uint topLodCfg    = (b40 >> 15u) & 31u;
                uint bottomLodCfg = (b40 >> 20u) & 31u;

                // Left neighbor
                uint lnx = patchX, lny = patchY, lnShift = lodShift, lStep = 4294967295u;
                if (localX == 0u) {
                    lnShift = leftLodCfg;
                    if (leftLodCfg < lodShift) {
                        uint sh = (lodShift - leftLodCfg) & 31u;
                        lnx = patchX << sh;
                        lny = patchY << sh;
                    } else if (leftLodCfg > lodShift) {
                        uint sh = (leftLodCfg - lodShift) & 31u;
                        lnx = uint(int(patchX) >> sh);
                        lny = uint(int(patchY) >> sh);
                    }
                    uint m = (leftLodCfg >= 32u) ? 4294967295u : ((1u << (leftLodCfg & 31u)) - 1u);
                    lStep = ((minGridX & m) == 0u) ? 4294967295u : 0u;
                }
                uint leftLod = computeNeighborLOD(
                    lnx + lStep, lny, lnShift,
                    negMinGridX, negMinGridY, gridScale, originX, originY,
                    patchZ, z2, scaleZ, w15.y, w15.z, zTerm, invW15x,
                    negW14y, invSlopePosInf, w14.w, lodFactor, invTileSize, minLod);

                // Right neighbor
                uint rnx = patchX, rny = patchY, rnShift = lodShift, rStep = 1u;
                if (patchX == maxX_lod - 1u) {
                    rnShift = rightLodCfg;
                    uint rxBase = maxX_lod - 1u;
                    if (rightLodCfg < lodShift) {
                        uint sh = (lodShift - rightLodCfg) & 31u;
                        rnx = rxBase << sh;
                        rny = patchY << sh;
                    } else if (rightLodCfg > lodShift) {
                        uint sh = (rightLodCfg - lodShift) & 31u;
                        rnx = uint(int(rxBase) >> sh);
                        rny = uint(int(patchY) >> sh);
                    } else {
                        rnx = rxBase;
                    }
                    uint m = (rightLodCfg >= 32u) ? 4294967295u : ((1u << (rightLodCfg & 31u)) - 1u);
                    rStep = ((maxGridX & m) == 0u) ? 1u : 0u;
                }
                uint rightLod = computeNeighborLOD(
                    rnx + rStep, rny, rnShift,
                    negMinGridX, negMinGridY, gridScale, originX, originY,
                    patchZ, z2, scaleZ, w15.y, w15.z, zTerm, invW15x,
                    negW14y, invSlopePosInf, w14.w, lodFactor, invTileSize, minLod);

                // Top neighbor
                uint tnx = patchX, tny = patchY, tnShift = lodShift, tStep = 4294967295u;
                if (localY == 0u) {
                    tnShift = topLodCfg;
                    if (topLodCfg < lodShift) {
                        uint sh = (lodShift - topLodCfg) & 31u;
                        tnx = patchX << sh;
                        tny = patchY << sh;
                    } else if (topLodCfg > lodShift) {
                        uint sh = (topLodCfg - lodShift) & 31u;
                        tnx = uint(int(patchX) >> sh);
                        tny = uint(int(patchY) >> sh);
                    }
                    uint m = (topLodCfg >= 32u) ? 4294967295u : ((1u << (topLodCfg & 31u)) - 1u);
                    tStep = ((minGridY & m) == 0u) ? 4294967295u : 0u;
                }
                uint topLod = computeNeighborLOD(
                    tnx, tny + tStep, tnShift,
                    negMinGridX, negMinGridY, gridScale, originX, originY,
                    patchZ, z2, scaleZ, w15.y, w15.z, zTerm, invW15x,
                    negW14y, invSlopePosInf, w14.w, lodFactor, invTileSize, minLod);

                // Bottom neighbor
                uint bnx = patchX, bny = patchY, bnShift = lodShift, bStep = 1u;
                if (patchY == maxY_lod - 1u) {
                    bnShift = bottomLodCfg;
                    uint byBase = maxY_lod - 1u;
                    if (bottomLodCfg < lodShift) {
                        uint sh = (lodShift - bottomLodCfg) & 31u;
                        bnx = patchX << sh;
                        bny = byBase << sh;
                    } else if (bottomLodCfg > lodShift) {
                        uint sh = (bottomLodCfg - lodShift) & 31u;
                        bnx = uint(int(patchX) >> sh);
                        bny = uint(int(byBase) >> sh);
                    } else {
                        bny = byBase;
                    }
                    uint m = (bottomLodCfg >= 32u) ? 4294967295u : ((1u << (bottomLodCfg & 31u)) - 1u);
                    bStep = ((maxGridY & m) == 0u) ? 1u : 0u;
                }
                uint bottomLod = computeNeighborLOD(
                    bnx, bny + bStep, bnShift,
                    negMinGridX, negMinGridY, gridScale, originX, originY,
                    patchZ, z2, scaleZ, w15.y, w15.z, zTerm, invW15x,
                    negW14y, invSlopePosInf, w14.w, lodFactor, invTileSize, minLod);

                // Sub-patch bounds
                uint subShift = (3u + selfLod) & 31u;
                uint subStep = 1u << subShift;
                uint pMinX = uint(int(patchX << lodShift) >> subShift);
                uint pMaxX = uint(int((patchX + 1u) << lodShift) >> subShift);
                uint pMinY = uint(int(patchY << lodShift) >> subShift);
                uint pMaxY = uint(int((patchY + 1u) << lodShift) >> subShift);

                uint bMinX = minGridX >> subShift;
                uint bMaxX = (maxGridX + subStep - 1u) >> subShift;
                uint bMinY = minGridY >> subShift;
                uint bMaxY = (maxGridY + subStep - 1u) >> subShift;

                if ((pMaxX > bMinX) && (pMinX < bMaxX) && (pMinY < bMaxY) && (pMaxY > bMinY)) {
                    hasOutput = true;
                    outMinX = (bMinX > pMinX) ? bMinX : pMinX;
                    outMaxX = (bMaxX < pMaxX) ? bMaxX : pMaxX;
                    outMinY = (bMinY > pMinY) ? bMinY : pMinY;
                    outMaxY = (bMaxY < pMaxY) ? bMaxY : pMaxY;
                    outW = outMaxX - outMinX;
                    outH = outMaxY - outMinY;
                    numSub = outW * outH;

                    uint sL = imed3_03(leftLod - selfLod);
                    uint sR = imed3_03(rightLod - selfLod);
                    uint sT = imed3_03(topLod - selfLod);
                    uint sB = imed3_03(bottomLod - selfLod);
                    stitchMask = sL | (sR << 2u) | (sT << 4u) | (sB << 6u);
                }
            }
        }
    }

    // Stage 1: Compact & allocate big-job slots and sub-patch range across 64 threads (2 barriers!)
    bool isBigJob = hasOutput && (numSub > 16u);
    uint mySub = hasOutput ? numSub : 0u;
    uint myBig = isBigJob ? 1u : 0u;

    uint bigPrefix = simd_prefix_exclusive_sum(myBig);
    uint bigSgSum  = simd_sum(myBig);
    uint subPrefix = simd_prefix_exclusive_sum(mySub);
    uint subSgSum  = simd_sum(mySub);
    uint outSgSum  = simd_sum(uint(hasOutput));

    if (_lane == 0u) {
        s1Big[_sg] = bigSgSum;
        s1Sub[_sg] = subSgSum;
        s1Out[_sg] = outSgSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint totalOut = s1Out[0u] + s1Out[1u];
    if (totalOut == 0u) {
        return;
    }

    uint totalBig = s1Big[0u] + s1Big[1u];
    uint totalSub = s1Sub[0u] + s1Sub[1u];
    uint sg0Big = s1Big[0u];
    uint sg0Sub = s1Sub[0u];

    constant _Buf *counterBuf = _BUF((lBase + 192u) >> 5u);
    if (_flat == 0u) {
        tgAlloc[0u] = (totalBig > 0u) ? _atom_add_checked(counterBuf, 72u, totalBig) : 0u;
        tgAlloc[1u] = (totalSub > 0u) ? _atom_add_checked(counterBuf, 68u, totalSub) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bigBase = tgAlloc[0u];
    uint subBase = tgAlloc[1u];

    uint myBigSlot  = isBigJob ? (bigBase + ((_sg == 1u) ? sg0Big : 0u) + bigPrefix) : 0u;
    uint mySubStart = hasOutput ? (subBase + ((_sg == 1u) ? sg0Sub : 0u) + subPrefix) : 0u;

    uint maxPatches = cull0.w;
    uint maxJobs = _ldc(cbCull->p, cbCull->meta, 14u * 16u);

    bool fits = hasOutput && (mySubStart < maxPatches) && (myBigSlot < maxJobs);
    uint clampedEnd = fits ? min(mySubStart + numSub, maxPatches) : 0u;
    uint clampedCount = fits ? (clampedEnd - mySubStart) : 0u;
    uint myGroups = fits ? ((clampedCount + 63u) >> 6u) : 0u;
    bool emitJob = fits && (numSub > 16u);

    // Stage 2: Update final counters + allocate job write slots (1-2 barriers!)
    uint clampedSgSum = simd_sum(clampedCount);
    uint groupsSgSum  = simd_sum(myGroups);
    uint emitPrefix   = simd_prefix_exclusive_sum(uint(emitJob));
    uint emitSgSum    = simd_sum(uint(emitJob));

    if (_lane == 0u) {
        s2Clamped[_sg] = clampedSgSum;
        s2Groups[_sg]  = groupsSgSum;
        s2Emit[_sg]    = emitSgSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint totalClamped = s2Clamped[0u] + s2Clamped[1u];
    uint totalGroups  = s2Groups[0u] + s2Groups[1u];
    uint totalEmit    = s2Emit[0u] + s2Emit[1u];
    uint sg0Emit      = s2Emit[0u];

    if (_flat == 0u) {
        if (totalClamped > 0u) {
            _atom_add_checked(counterBuf, 4u, totalClamped);
            constant _Buf *indirectBuf = _BUF((lBase + 224u) >> 5u);
            _atom_add_checked(indirectBuf, 0u, totalGroups);
            _atom_add_checked(indirectBuf, 32u, totalClamped);
        }
        if (totalEmit > 0u) {
            tgAlloc[2u] = _atom_add_checked(counterBuf, 32u, totalEmit);
        }
    }

    if (totalEmit > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (emitJob) {
            uint myJobWriteIdx = tgAlloc[2u] + ((_sg == 1u) ? sg0Emit : 0u) + emitPrefix;
            uint jobOff = myJobWriteIdx * 20u;
            uint w0 = (outMinX << 16u) | (outMinY & 536870911u);
            uint w1 = (bodyIdx & 16383u) | ((selfLod << 26u) & 1006632960u) | ((stitchMask << 14u) & 67092480u);
            uint w2 = (outW << 16u) | outH;
            constant _Buf *jobOutBuf = _BUF((lBase + 288u) >> 5u);
            _stc(jobOutBuf->p, jobOutBuf->meta, jobOff, w0);
            _stc(jobOutBuf->p, jobOutBuf->meta, jobOff + 4u, w1);
            _stc(jobOutBuf->p, jobOutBuf->meta, jobOff + 8u, w2);
            _stc(jobOutBuf->p, jobOutBuf->meta, jobOff + 12u, clampedCount);
            _stc(jobOutBuf->p, jobOutBuf->meta, jobOff + 16u, mySubStart);
        }
    }

    // Direct patch output for small patches (numSub <= 16)
    if (fits && !emitJob && (outMaxX != outMinX) && (outMaxY != outMinY)) {
        uint baseWord1 = (bodyIdx & 16383u) | ((selfLod << 26u) & 1006632960u);
        uint lastX = outMaxX - 1u;
        uint lastY = outMaxY - 1u;
        _Tbfw outTex = _TEX(_Tbfw, (lBase + 256u) >> 5u);

        uint written = 0u;
        for (uint dx = 0u; dx < outW && dx < 4096u; ++dx) {
            uint x = outMinX + dx;
            uint xMask = ((dx == 0u) ? 3u : 0u) | ((x == lastX) ? 12u : 0u);
            uint xHi = x << 16u;
            for (uint dy = 0u; dy < outH && dy < 4096u; ++dy) {
                if (written >= clampedCount) {
                    return;
                }
                uint y = outMinY + dy;
                uint yMask = ((dy == 0u) ? 48u : 0u) | ((y == lastY) ? 192u : 0u);
                uint cellStitch = (((xMask | yMask) & stitchMask) << 14u) & 4177920u;
                uint word0 = xHi | (y & 536870911u);
                uint word1 = baseWord1 | cellStitch;
                outTex.write(float4(as_type<float>(word0), as_type<float>(word1), 0.0f, 0.0f), mySubStart + written);
                written += 1u;
            }
        }
    }
}
