#pragma clang fp contract(off)
// ClusterLightsWorldSpace (d3e5b737ea7cc150), hand-written.
// Threadgroup (4, 4, 4) = 64 threads = 2 simdgroups of 32 (one 4x4x4 world-space voxel block).
// Eliminates atomic wave-ID numbering and wave64 emulation barriers/atomics (49 barriers, 72
// atomics -> 0..5 barriers, 0 atomics), and unifies the duplicated Cascade-0 / Cascade-N paths.
#include <metal_stdlib>
using namespace metal;

// ---- interface, as the translator declares it ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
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
static inline float zmax0(float x) { return (x == 0.0f) ? 0.0f : fmax(0.0f, x); }
static inline float zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}

static inline float med3_f32(float x, float lo, float hi) {
    float t0 = fmin(x, lo);
    float t1 = fmax(x, lo);
    float t2 = fmin(t1, hi);
    float norm = fmax(t0, t2);
    float nanv = fmin(t0, hi);
    return (isnan(x) || isnan(lo) || isnan(hi)) ? nanv : norm;
}

static inline void sdivmod_approx(uint num, uint den, thread uint &qOut, thread uint &rOut) {
    uint sNum = uint(int(num) >> 31);
    uint sDen = uint(int(den) >> 31);
    uint absNum = (num + sNum) ^ sNum;
    uint absDen = (den + sDen) ^ sDen;
    uint sQ = sDen ^ sNum;
    float inv = 1.0f / float(absDen);
    uint r0 = uint(zmul(4294966800.0f, inv));
    uint negD = uint(0u - absDen);
    uint recip = r0 + uint((ulong(r0) * ulong(negD * r0)) >> 32ul);
    uint q = uint((ulong(absNum) * ulong(recip)) >> 32ul);
    uint r = absNum - q * absDen;
    if (absDen <= r) { q += 1u; r -= absDen; }
    if (absDen <= r) { q += 1u; r -= absDen; }
    qOut = (q ^ sQ) - sQ;
    rOut = (r ^ sNum) - sNum;
}

static inline float eval_spot_falloff(float3 rel, float3 lDir, float zBias, float zSlope, float cDelta, float cEnd) {
    float z = fma(lDir.z, rel.z, fma(lDir.x, rel.x, zmul(lDir.y, rel.y)));
    float negZ = -0.0f - z;
    float3 radV = fma(negZ, lDir, rel);
    float rSq = fma(radV.z, radV.z, fma(radV.x, radV.x, zmul(radV.y, radV.y)));
    float r = sqrt(rSq);
    float zt = fmin(fmax(fma(zmax0(fma(z, 1.0f, -0.0f - zBias)), zSlope, 0.0f), 0.0f), 1.0f);
    float zt2 = zmul(zt, zt);
    float zSmooth = fma(zmul(cDelta, zt2), (-2.0f * zt) + 3.0f, cEnd);
    float rt = fmin(fmax(zmul(zSmooth, r), 0.0f), 1.0f);
    float rt2 = zmul(rt, rt);
    return fma(-0.0f - rt2, fma(rt, -2.0f, 3.0f), 1.0f);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint sgActiveMask[2];
    threadgroup float3 sgFirstCenter[2];
    threadgroup uint sgBatchMask[4][2];

    const uint tid = (_sg << 5u) | _lane;

    // 3D Morton decode inside 4x4x4 threadgroup.
    uint gx = (_gid.x << 2u) | (tid & 1u) | ((tid >> 2u) & 2u);
    uint gy = (_gid.y << 2u) | ((tid >> 1u) & 1u) | ((tid >> 3u) & 2u);
    uint gz = (_gid.z << 2u) | ((tid >> 2u) & 1u) | ((tid >> 4u) & 2u);

    const uint t0 = _ab.ud[4];
    const uint t1 = _ab.ud[5];
    View bufParams = viewOf(_BUF((t0 + 704u) >> 5u));
    View bufVol    = viewOf(_BUF((t1 + 96u) >> 5u));
    View bufLights = viewOf(_BUF(t1 >> 5u));

    uint cascadeDepth = ld(bufParams, 1772u);

    uint cascadeIdx, localZ0;
    sdivmod_approx(_gid.z << 2u, cascadeDepth, cascadeIdx, localZ0);
    uint dummyQ, localZ;
    sdivmod_approx(gz, cascadeDepth, dummyQ, localZ);

    bool active = true;
    if (cascadeIdx != 0u) {
        uint halfD = uint(int(cascadeDepth) >> 1);
        uint lim = uint(int(cascadeDepth) >> 2) + 0xfffffffdu;
        active = (lim <= uint(gx - halfD)) || (lim <= uint(gy - halfD)) || (lim <= uint(localZ - halfD));
    }

    float3 origin = float3(ldf(bufParams, 1756u), ldf(bufParams, 1760u), ldf(bufParams, 1764u));
    float baseExtent = ldf(bufParams, 1784u);
    float cascadeScale = float(1u << (cascadeIdx & 31u));
    float depthF = float(int(cascadeDepth));
    float invDepth = 1.0f / depthF;
    float e0 = zmul(0.03125f, baseExtent);
    float halfSpan = zmul(e0, cascadeScale);
    float fullSpan = fma(e0, cascadeScale, halfSpan);
    float voxelSize = zmul(invDepth, fullSpan);
    float halfSize = zmul(0.5f, voxelSize);

    float nx = fma(zmul(0.5f + float(int(gx)), invDepth), 2.0f, -1.0f);
    float ny = fma(zmul(0.5f + float(int(gy)), invDepth), 2.0f, -1.0f);
    float nz = fma(zmul(0.5f + float(int(localZ)), invDepth), 2.0f, -1.0f);
    float3 center = float3(
        fma(zmul(halfSize, nx), depthF, origin.x),
        fma(zmul(halfSize, ny), depthF, origin.y),
        fma(zmul(halfSize, nz), depthF, origin.z));

    float3 firstCenter;
    if (cascadeIdx == 0u) {
        float nx0 = fma(zmul(0.5f + float(int(_gid.x << 2u)), invDepth), 2.0f, -1.0f);
        float ny0 = fma(zmul(0.5f + float(int(_gid.y << 2u)), invDepth), 2.0f, -1.0f);
        float nz0 = fma(zmul(0.5f + float(int(localZ0)), invDepth), 2.0f, -1.0f);
        firstCenter = float3(
            fma(zmul(halfSize, nx0), depthF, origin.x),
            fma(zmul(halfSize, ny0), depthF, origin.y),
            fma(zmul(halfSize, nz0), depthF, origin.z));
    } else {
        uint m = uint(ulong(simd_ballot(active)));
        uint fl = (m != 0u) ? ctz(m) : _lane;
        float3 sgC = float3(simd_shuffle(center.x, ushort(fl)),
                            simd_shuffle(center.y, ushort(fl)),
                            simd_shuffle(center.z, ushort(fl)));
        if (_lane == 0u) {
            sgActiveMask[_sg] = m;
            sgFirstCenter[_sg] = sgC;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sgActiveMask[0] | sgActiveMask[1]) == 0u)
            return;
        firstCenter = (sgActiveMask[0] != 0u) ? sgFirstCenter[0] : sgFirstCenter[1];
    }

    uint cellIdx = ((cascadeDepth * cascadeIdx + gx) * cascadeDepth + gy) * cascadeDepth + localZ;
    uint cellBase = cellIdx << 3u;

    uint4 volHdr = uint4(ld(bufVol, 4096u), ld(bufVol, 4100u), ld(bufVol, 4104u), ld(bufVol, 4108u));

    // ---- Optional interior/SDF voxel classification (bit 16) ----
    bool isInterior = false;
    if (active && (volHdr.x & 0x10000u) != 0u) {
        float3 pMin = float3(float(as_type<half>(ushort(volHdr.y))),
                             float(as_type<half>(ushort(volHdr.y >> 16u))),
                             float(as_type<half>(ushort(volHdr.w))));
        float3 pMax = float3(float(as_type<half>(ushort(volHdr.z))),
                             float(as_type<half>(ushort(volHdr.z >> 16u))),
                             float(as_type<half>(ushort(volHdr.w >> 16u))));

        float sXY = ldf(bufParams, 1600u);
        float oX  = ldf(bufParams, 1668u);
        float oY  = ldf(bufParams, 1672u);
        float oZ  = ldf(bufParams, 1676u);
        float sZ  = ldf(bufParams, 1680u);
        float3 u = float3(fma(sXY, center.x, oX), fma(sXY, center.y, oY), fma(sZ, center.z, oZ));

        uint sdfIdx = 0u;
        uint sdfCount = ld(bufParams, 1840u);
        uint lastSdf = sdfCount - 1u;
        uint iter = 0u;
        while ((fabs(u.x) >= 1.0f || fabs(u.y) >= 1.0f || fabs(u.z) >= 1.0f) && (lastSdf > sdfIdx)) {
            sdfIdx += 1u;
            uint off = sdfIdx << 4u;
            sXY = ldf(bufParams, 1600u + off);
            oX  = ldf(bufParams, 1668u + off);
            oY  = ldf(bufParams, 1672u + off);
            oZ  = ldf(bufParams, 1676u + off);
            sZ  = ldf(bufParams, 1680u + off);
            u = float3(fma(sXY, center.x, oX), fma(sXY, center.y, oY), fma(sZ, center.z, oZ));
            if (++iter >= 4096u)
                return;
        }

        float maxAbs = fmax(fmax(fabs(u.x), fabs(u.y)), fabs(u.z));
        bool inLast = (sdfIdx == lastSdf);
        bool insideU = (maxAbs < 1.0f);
        bool skipAabb = false;
        if (inLast && !insideU) {
            skipAabb = true;
        } else {
            uint dimXY = ld(bufParams, 1420u);
            uint dimZ  = ld(bufParams, 1424u);
            float wXY = zmul(ldf(bufParams, 1440u + (sdfIdx << 4u)), 1.0f / float(dimXY));
            float wZ  = zmul(ldf(bufParams, 1520u + (sdfIdx << 4u)), 1.0f / float(dimZ));
            bool sizeOk = (voxelSize < wXY) && (voxelSize < wZ) && (!inLast || insideU);
            if (!sizeOk) {
                skipAabb = true;
            } else {
                _Tbfr texSdf = _TEX(_Tbfr, (t0 + 96u) >> 5u);
                int bx = int(floor(fma(float(dimXY), fma(u.x, 0.5f, 0.5f), -0.5f)));
                int by = int(floor(fma(float(dimXY), fma(u.y, 0.5f, 0.5f), -0.5f)));
                int bz = int(floor(fma(float(dimZ),  fma(u.z, 0.5f, 0.5f), -0.5f)));
                bool allSet = true;
                if (int(dimXY) < 2 || int(dimZ) < 2 || bx < 0 || by < 0 || bz < 0 || bx > int(dimXY) - 2 || by > int(dimXY) - 2 || bz > int(dimZ) - 2) {
                    allSet = false;
                } else {
                    for (int dx = 0; dx < 2 && allSet; ++dx) {
                        int px = bx + dx;
                        for (int dy = 0; dy < 2 && allSet; ++dy) {
                            int py = by + dy;
                            for (int dz = 0; dz < 2; ++dz) {
                                int pz = bz + dz;
                                uint idx = ((sdfIdx * dimXY + uint(px)) * dimXY + uint(py)) * dimZ + uint(pz);
                                uint val = as_type<uint>(texSdf.read(idx).x);
                                if (val == 0xffffffffu || (val & 0x1ffe0000u) == 0u) {
                                    allSet = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                skipAabb = !allSet;
            }
        }
        if (!skipAabb) {
            float3 vMin = center - halfSize;
            float3 vMax = center + halfSize;
            isInterior = (pMin.x <= vMin.x) && (pMin.y <= vMin.y) && (pMin.z <= vMin.z) &&
                         (pMax.x >= vMax.x) && (pMax.y >= vMax.y) && (pMax.z >= vMax.z);
        }
    }

    // ---- Optional clip-plane volume test (bit 17) -> headerBit7 ----
    uint headerBit7 = 128u;
    if (active && (volHdr.x & 0x20000u) != 0u) {
        uint nVols = volHdr.x & 0xffffu;
        if (nVols == 0u) {
            headerBit7 = 0u;
        } else {
            float3 vMin = center - halfSize;
            float3 vMax = center + halfSize;
            bool allOutside = true;
            uint limV = min(nVols, 4096u);
            for (uint i = 0u; i < limV; ++i) {
                bool insideVol = true;
                for (uint p = 0u; p < 4u; ++p) {
                    float4 pl = ld4f(bufVol, ((i << 2u) | p) << 4u);
                    float3 corner = select(vMin, vMax, pl.xyz >= 0.0f);
                    float d = fma(pl.x, corner.x, fma(pl.y, corner.y, fma(pl.z, corner.z, pl.w)));
                    if (!(0.0f < d)) {
                        insideVol = false;
                        break;
                    }
                }
                if (insideVol) {
                    allOutside = false;
                    break;
                }
            }
            headerBit7 = allOutside ? 0u : 128u;
        }
    }

    // ---- Light clustering (up to 256 lights in 4 batches of 64) ----
    uint numLights = ld(bufParams, 1776u);
    uint batchLimit = min((numLights + 63u) >> 6u, 4u) << 6u;
    uint lightMasks[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    if (batchLimit > 0u) {
        float3 blockCenter = fma(float3(3.0f), float3(halfSize), firstCenter);
        float blockHalf = zmul(halfSize, 4.0f);
        float blockSphR = zmul(6.9282f, halfSize);
        float voxelDiagR = zmul(0.866025f, voxelSize);
        float3 vMin = center - halfSize;
        float3 vMax = center + halfSize;
        _Tbfr texBounds = _TEX(_Tbfr, (t1 + 32u) >> 5u);

        for (uint batch = 0u; batch < batchLimit; batch += 64u) {
            uint lightIdx = batch + tid;
            bool coarseHit = false;
            if (active && (lightIdx < numLights)) {
                float4 lb = texBounds.read(lightIdx << 1u);
                float3 d = float3(
                    zmax0(fabs(blockCenter.x - lb.x) - blockHalf),
                    zmax0(fabs(blockCenter.y - lb.y) - blockHalf),
                    zmax0(fabs(blockCenter.z - lb.z) - blockHalf));
                float distSq = fma(d.z, d.z, fma(d.x, d.x, zmul(d.y, d.y)));
                float rad = fabs(lb.w);
                coarseHit = (distSq <= zmul(rad, rad));
                if (coarseHit && (lb.w < 0.0f)) {
                    float4 cone = texBounds.read((lightIdx << 1u) | 1u);
                    float3 diff = blockCenter - lb.xyz;
                    float lenSq = fma(diff.z, diff.z, fma(diff.x, diff.x, zmul(diff.y, diff.y)));
                    float proj = fma(diff.z, cone.z, fma(diff.x, cone.x, zmul(diff.y, cone.y)));
                    float sinA = sqrt(fma(-0.0f - cone.w, cone.w, 1.0f));
                    float perp = sqrt(fma(-0.0f - proj, proj, lenSq));
                    bool culled = ((-0.0f - blockSphR) > proj) ||
                                  (fma(perp, cone.w, -0.0f - zmul(sinA, proj)) > blockSphR) ||
                                  (proj > (rad + blockSphR));
                    if (culled)
                        coarseHit = false;
                }
            }

            uint bIdx = batch >> 6u;
            uint bMask = uint(ulong(simd_ballot(coarseHit)));
            if (_lane == 0u)
                sgBatchMask[bIdx][_sg] = bMask;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                uint masks[2] = { sgBatchMask[bIdx][0], sgBatchMask[bIdx][1] };
                for (uint h = 0u; h < 2u; ++h) {
                    uint mask = masks[h];
                    uint wordIdx = (batch >> 5u) + h;
                    uint outWord = 0u;
                    while (mask != 0u) {
                        uint bit = ctz(mask);
                        uint bitMask = 1u << bit;
                        mask ^= bitMask;

                        uint lIdx = (wordIdx << 5u) + bit;
                        uint base = lIdx << 9u;
                        uint w5 = ld(bufLights, base + 20u);
                        uint w6 = ld(bufLights, base + 24u);
                        uint w7 = ld(bufLights, base + 28u);

                        if (isInterior && (w6 & 0x200000u) != 0u)
                            continue;

                        float3 lPos = float3(ldf(bufLights, base), ldf(bufLights, base + 4u), ldf(bufLights, base + 8u));
                        uint w3 = ld(bufLights, base + 12u);
                        float lRad = float(as_type<half>(ushort(w3 >> 16u)));

                        float dhx = float(as_type<half>(ushort(w5)));
                        float dhy = float(as_type<half>(ushort(w5 >> 16u)));
                        float dhz = float(as_type<half>(ushort(w6)));
                        float invLen = rsqrt(fma(dhz, dhz, fma(dhx, dhx, fma(dhy, dhy, 0.0f))));
                        float3 lDir = float3(fma(invLen, dhx, 0.0f), fma(invLen, dhy, 0.0f), fma(invLen, dhz, 0.0f));

                        uint lType = w6 & 0xc0000000u;
                        float3 closestPos = lPos;
                        if (lType == 0x80000000u) {
                            // Capsule light.
                            float3 diff = center - lPos;
                            float proj = fma(lDir.z, diff.z, fma(lDir.x, diff.x, zmul(lDir.y, diff.y)));
                            float capLen = float(as_type<half>(ushort(ld(bufLights, base + 44u) >> 16u)));
                            float hi = fma(capLen, 0.5f, 0.0f);
                            float lo = fma(capLen, -0.5f, 0.0f);
                            float t = med3_f32(proj, lo, hi);
                            closestPos = fma(float3(t), lDir, lPos);
                        }

                        float3 relMin = vMin - lPos;
                        float3 relMax = vMax - lPos;

                        if (lType == 0x40000000u) {
                            // Spotlight cone + soft-falloff test.
                            float3 diff = center - lPos;
                            float p0 = float(as_type<half>(ushort(w7)));
                            float p1 = float(as_type<half>(ushort(w7 >> 16u)));
                            float cosHalf = fma(-0.0f - p1, 1.0f / p0, 0.0f);
                            float sinHalfSq = fma(-0.0f - cosHalf, cosHalf, 1.0f);
                            float sinHalf = sqrt(sinHalfSq);

                            float proj = fma(lDir.z, diff.z, fma(lDir.x, diff.x, zmul(lDir.y, diff.y)));
                            float distSq = fma(diff.z, diff.z, fma(diff.x, diff.x, zmul(diff.y, diff.y)));
                            float perp = sqrt(fma(-0.0f - proj, proj, distSq));

                            bool passCone = (proj <= fma(lRad, 1.0f, voxelDiagR)) &&
                                            ((-0.0f - voxelDiagR) <= proj) &&
                                            (voxelDiagR >= fma(perp, cosHalf, -0.0f - zmul(sinHalf, proj)));
                            if (!passCone)
                                continue;

                            float3 pFar = select(relMin, relMax, lDir >= 0.0f);
                            float dotFar = fma(lDir.z, pFar.z, fma(lDir.x, pFar.x, zmul(lDir.y, pFar.y)));
                            if (!(0.0f < dotFar))
                                continue;

                            float maxPerpSq = zmul(sinHalfSq, fma(lRad, lRad, 0.0f));
                            float3 toLight = lPos - center;
                            float tProj = fma(lDir.z, toLight.z, fma(lDir.x, toLight.x, zmul(lDir.y, toLight.y)));
                            float3 rayOff = fma(lDir, float3(tProj), diff);
                            float3 cd = float3(zmax0(fabs(rayOff.x) - halfSize),
                                               zmax0(fabs(rayOff.y) - halfSize),
                                               zmax0(fabs(rayOff.z) - halfSize));
                            float cdSq = fma(cd.z, cd.z, fma(cd.x, cd.x, zmul(cd.y, cd.y)));
                            float cdDot = fma(lDir.z, cd.z, fma(lDir.x, cd.x, zmul(lDir.y, cd.y)));
                            float perpDistSq = fma(-0.0f - cdDot, cdDot, cdSq);
                            if (!(maxPerpSq >= perpDistSq))
                                continue;

                            float3 perpVec = fma(-0.0f - proj, lDir, diff);
                            float pLenSq = fma(perpVec.z, perpVec.z, fma(perpVec.x, perpVec.x, zmul(perpVec.y, perpVec.y)));
                            float shift = zmin(voxelDiagR, sqrt(pLenSq));
                            float invPLen = rsqrt(pLenSq);
                            float3 shiftDir = zmul(invPLen, perpVec);
                            float3 pClosest = fma(float3(shift), -0.0f - shiftDir, center);

                            uint w17 = ld(bufLights, base + 68u);
                            uint w23 = ld(bufLights, base + 92u);
                            float cStart = float(as_type<half>(ushort(w17)));
                            float cEnd   = float(as_type<half>(ushort(w17 >> 16u)));
                            float cDelta = fma(cStart, 1.0f, -0.0f - cEnd);
                            float zSlope = float(as_type<half>(ushort(w23)));
                            float zBias  = float(as_type<half>(ushort(w23 >> 16u)));

                            bool passFalloff = (eval_spot_falloff(pClosest - lPos, lDir, zBias, zSlope, cDelta, cEnd) > 0.0f);
                            if (!passFalloff) {
                                float3 relB = fma(lDir, float3(voxelDiagR), -0.0f - lPos) + pClosest;
                                passFalloff = (eval_spot_falloff(relB, lDir, zBias, zSlope, cDelta, cEnd) > 0.0f);
                            }
                            if (!passFalloff) {
                                float3 relC = (pClosest - zmul(voxelDiagR, lDir)) - lPos;
                                passFalloff = (eval_spot_falloff(relC, lDir, zBias, zSlope, cDelta, cEnd) > 0.0f);
                            }
                            if (!passFalloff)
                                continue;
                        }

                        // Sphere vs voxel AABB test.
                        float3 d = float3(
                            zmax0(fabs(center.x - closestPos.x) - halfSize),
                            zmax0(fabs(center.y - closestPos.y) - halfSize),
                            zmax0(fabs(center.z - closestPos.z) - halfSize));
                        float distSq = fma(d.z, d.z, fma(d.x, d.x, zmul(d.y, d.y)));
                        if (!(distSq <= fma(lRad, lRad, 0.0f)))
                            continue;

                        // Optional light clip planes (w6 bit 24; invert = bit 27).
                        if (((w6 >> 24u) & 1u) != 0u) {
                            bool invertClip = ((w6 >> 27u) & 1u) != 0u;
                            uint nPlanes = ld(bufLights, base + 60u) >> 24u;
                            bool allPos = true;
                            uint limP = min(nPlanes, 4096u);
                            for (uint p = 0u; p < limP; ++p) {
                                float4 pl = ld4f(bufLights, base + 144u + (p << 5u));
                                bool3 ge = (pl.xyz >= 0.0f);
                                bool3 pickMax = invertClip ? !ge : ge;
                                float3 corner = select(relMin, relMax, pickMax);
                                float pd = fma(pl.x, corner.x, fma(pl.y, corner.y, fma(pl.z, corner.z, pl.w)));
                                if (!(0.0f < pd)) {
                                    allPos = false;
                                    break;
                                }
                            }
                            bool clipPass = invertClip ? !allPos : allPos;
                            if (!clipPass)
                                continue;
                        }

                        outWord |= bitMask;
                    }
                    lightMasks[wordIdx] = outWord;
                }
            }
        }
    }

    if (!active)
        return;

    // ---- Pack and write cluster mask words ----
    _Tbfw texOut = _TEX(_Tbfw, (t1 + 64u) >> 5u);
    uint nMaskWords = min((numLights + 31u) >> 5u, 8u);
    int totalWords = min(int(nMaskWords + 1u), 8);
    uint header = headerBit7;
    uint prev = lightMasks[0];
    for (int w = 1; w < totalWords; ++w) {
        uint cur = lightMasks[w];
        uint packed = (prev >> 24u) | (cur << 8u);
        if (packed != 0u) {
            header |= (1u << (uint(w - 1) & 31u));
            texOut.write(float4(as_type<float>(packed)), cellBase + uint(w));
        }
        prev = cur;
    }
    uint word0 = header | (lightMasks[0] << 8u);
    texOut.write(float4(as_type<float>(word0)), cellBase);
}
