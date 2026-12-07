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
static inline void stu(View v, uint o, uint val) {
    uint i = o >> 2u;
    device uint *q = (i < v.n) ? (v.p + i) : reinterpret_cast<device uint *>(1024ul);
    *q = val;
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
static inline bool isNaN(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline float zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua | ub) : fmin(a, b);
}
static inline float zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float zselfmax(float a) {
    return ((as_type<uint>(a) & 0x7fffffffu) == 0u) ? a : fmax(a, a);
}
static inline float clampHalf(float x) {
    float mn = fmin(x, -65504.0f);
    float mx = fmax(x, -65504.0f);
    return isNaN(x) ? fmin(mn, 65504.0f) : fmax(mn, fmin(mx, 65504.0f));
}
static inline half toHalf(float x) { return half(clampHalf(x)); }
static inline uint packH2(half a, half b) {
    return uint(as_type<ushort>(a)) | (uint(as_type<ushort>(b)) << 16u);
}
static inline uint addH2Packed(uint a, uint b) {
    half2 ha = as_type<half2>(a);
    half2 hb = as_type<half2>(b);
    return packH2(toHalf(fma(float(hb.x), 1.0f, float(ha.x))),
                  toHalf(fma(float(hb.y), 1.0f, float(ha.y))));
}

static inline float gcnWrapRad(float rad) {
    float t = zmul(0.15915494f, rad);
    float f = fma(rad, 0.15915494f, -trunc(t));
    return (f == 0.0f) ? f : (f - rint(f));
}
static inline float gcnCosTurns(float t) {
    return (fabs(t) == 0.25f) ? 0.0f : cos(t * 6.2831855f);
}
static inline float gcnSinTurns(float t) {
    return (fabs(t) == 0.5f) ? 0.0f : sin(t * 6.2831855f);
}

static inline uint makeRecip(uint d, float invD) {
    uint r0 = uint(zmul(4294966800.0f, invD));
    uint e  = uint(0u - d) * r0;
    return r0 + uint((ulong(r0) * ulong(e)) >> 32ul);
}
static inline uint2 fastDivMod(uint n, uint d, uint recip) {
    uint q = uint((ulong(n) * ulong(recip)) >> 32ul);
    uint r = n - q * d;
    if (d <= r) { q += 1u; r -= d; }
    if (d <= r) { q += 1u; r -= d; }
    return uint2(q, r);
}

static inline float2 probeHash(uint a, uint b, uint c, uint v75, uint v427) {
    uint h0 = ((a & 0xffffffu) * 12616645u) + 1013904223u;
    uint h1 = ((b & 0xffffffu) * 12616645u) + 1013904223u;
    uint h2 = ((c & 0xffffffu) * 12616645u) + 1013904223u;
    uint s0 = ((h1 & 0xffffffu) * v427) + h0;
    uint s1 = ((s0 & 0xffffffu) * (h2 & 0xffffffu)) + h1;
    uint s2 = ((s0 & 0xffffffu) * (s1 & 0xffffffu)) + h2;
    uint s3 = ((s1 & 0xffffffu) * (s2 & 0xffffffu)) + v75;
    uint t0 = (s0 >> 12u) ^ s0;
    uint t1 = (s1 >> 12u) ^ s1;
    uint t2 = (s2 >> 12u) ^ s2;
    uint t3 = (s3 >> 12u) ^ s3;
    uint r0 = ((t1 & 0xffffffu) * (t3 & 0xffffffu)) + t0;
    uint r1 = ((r0 & 0xffffffu) * (t2 & 0xffffffu)) + t1;
    return float2(fma(5.9604645e-8f, float(r0 & 0xffffffu), -0.5f),
                  fma(5.9604645e-8f, float(r1 & 0xffffffu), -0.5f));
}

static inline float3 octDecodeEqualArea(float cx, float cy) {
    float u = fma(0.25f, cx, -1.0f);
    float v = fma(0.25f, cy, -1.0f);
    float d = (1.0f - fabs(u)) - fabs(v);
    float r = 1.0f - fabs(d);
    float phi = 0.0f;
    if ((0.0f < r) || (0.0f > r)) {
        phi = zmul(0.7853982f, fma(fabs(v) - fabs(u), 1.0f / r, 1.0f));
    }
    float turns = gcnWrapRad(phi);
    float cp = fabs(gcnCosTurns(turns));
    float sp = fabs(gcnSinTurns(turns));
    float sinT = zmul(sqrt(fma(-r, r, 2.0f)), r);
    float zMag = fabs(fma(-r, r, 1.0f));
    float x = zmul((u < 0.0f) ? -cp : cp, sinT);
    float y = zmul((v < 0.0f) ? -sp : sp, sinT);
    float z = (d < 0.0f) ? -zMag : zMag;
    return float3(x, y, z);
}

static inline float2 evalWindowWeights(float invW) {
    float halfInv = zmul(0.5f, invW);
    float t1Raw = fma(invW, 0.5f, -trunc(halfInv));
    float t1 = (t1Raw == 0.0f) ? t1Raw : (t1Raw - rint(t1Raw));
    float s1 = gcnSinTurns(t1);
    float t2Raw = invW + trunc(-invW);
    float t2 = (t2Raw == 0.0f) ? t2Raw : (t2Raw - rint(t2Raw));
    float s2 = gcnSinTurns(t2);

    float sc1 = zmul(fabs(s1), fabs(1.0f / zmul(3.1415927f, invW)));
    float sc2 = zmul(fabs(s2), fabs(1.0f / zmul(6.2831855f, invW)));
    float sc1_2 = zmul(sc1, sc1);
    float sc2_2 = zmul(sc2, sc2);
    return float2(zmul(sc1_2, sc1_2), zmul(sc2_2, sc2_2));
}

constant float kWindowFreq[6] = { 16.7f, 11.3f, 10.0f, 9.0f, 7.0f, 5.6f };
constant int3  kNeighborOff[6] = {
    int3( 1,  0,  0), int3(-1,  0,  0),
    int3( 0,  1,  0), int3( 0, -1,  0),
    int3( 0,  0,  1), int3( 0,  0, -1)
};

typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint  tgRed[32 * 14];
    threadgroup float tgSH[27];
    threadgroup float tgMin[4];

    uint tid = _flat;
    uint tx  = tid & 7u;
    uint ty  = tid >> 3u;
    float cx = 0.5f + float(tx);
    float cy = 0.5f + float(ty);

    uint base0 = _ab.ud[4];
    uint base1 = _ab.ud[5];

    uint v75  = (tid * 12616645u) + 1013904223u;
    uint v427 = v75 & 0xffffffu;

    uint tProbeList = base1 >> 5u;
    uint tRadiance  = (base1 + 64u) >> 5u;

    View bExposure = view(_BUF((base0 + 544u) >> 5u));
    View bGrid     = view(_BUF((base0 + 640u) >> 5u));
    View bCamPos   = view(_BUF((base1 + 128u) >> 5u));
    View bParams   = view(_BUF((base1 + 160u) >> 5u));

    float4 probeRaw = _TEX(_Tbfr, tProbeList).read(_gid.x);
    uint probeInfo = as_type<uint>(probeRaw.x);
    uint probeSlot = as_type<uint>(probeRaw.y);

    uint gridXY = ldu(bGrid, 1420u);
    uint gridZ  = ldu(bGrid, 1424u);
    uint planeN = gridZ * gridXY;

    float invGridZ  = 1.0f / float(gridZ);
    float invPlaneN = 1.0f / float(planeN);
    float invGridXY = 1.0f / float(gridXY);

    uint recipZ     = makeRecip(gridZ, invGridZ);
    uint recipPlane = makeRecip(planeN, invPlaneN);
    uint recipXY    = makeRecip(gridXY, invGridXY);

    uint cellIdx = probeInfo & 0x0fffffffu;
    uint cascade = probeInfo >> 29u;
    uint slotX   = probeSlot & 127u;
    uint slotY   = probeSlot >> 7u;

    uint cellX   = fastDivMod(cellIdx, planeN, recipPlane).x;
    uint2 dmZ    = fastDivMod(cellIdx, gridZ, recipZ);
    uint cellZ   = dmZ.y;
    uint cellY   = fastDivMod(dmZ.x, gridXY, recipXY).y;

    uint cOff = (cascade << 4u) + 1428u;
    float origX = ldf(bGrid, cOff + 0u);
    float origY = ldf(bGrid, cOff + 4u);
    float origZ = ldf(bGrid, cOff + 8u);
    float extXY = ldf(bGrid, cOff + 12u);
    float extZ  = ldf(bGrid, (cascade << 4u) + 1520u);

    float posX = fma(extXY, fma(zmul(0.5f + float(cellX), invGridXY), 2.0f, -1.0f), origX);
    float posY = fma(extXY, fma(zmul(0.5f + float(cellY), invGridXY), 2.0f, -1.0f), origY);
    float posZ = fma(extZ,  fma(zmul(0.5f + float(cellZ), invGridZ),  2.0f, -1.0f), origZ);

    float3 camPos = rowf(bCamPos, 12u).xyz;
    uint fxBits = as_type<uint>(floor((posX - 0.25f) - camPos.x));
    uint fyBits = as_type<uint>(floor((posY - 0.25f) - camPos.y));
    uint fzBits = as_type<uint>(floor((posZ - 0.25f) - camPos.z));

    float jitterScale = ldf(bParams, 8u);
    float2 jitter = probeHash(fxBits, fyBits, fzBits, v75, v427);
    float3 dir = octDecodeEqualArea(fma(jitterScale, jitter.x, cx),
                                    fma(jitterScale, jitter.y, cy));

    uint atlasBaseX = (slotX * 10u) | 1u;
    uint atlasBaseY = (slotY * 10u) | 1u;

    float expScale = ldf(bExposure, 8u);
    float shScale  = ldf(bExposure, 12u);
    uint4 r19 = rowu(bParams, 19u);
    uint  neighborEnable = (r19.x >> 16u) & 65535u;
    float deringStrength = as_type<float>(r19.y);

    float3 rad0 = _TEX(_T2fs, tRadiance).read(uint2(atlasBaseX + tx, atlasBaseY + ty), 0u).xyz;
    float radR = zmul(expScale, rad0.x);
    float radG = zmul(expScale, rad0.y);
    float radB = zmul(expScale, rad0.z);

    // Optional 6-neighbor probe spatial gather
    if (int(neighborEnable) >= 1) {
        uint cascadeStride = ldu(bParams, 20u);
        uint tGrid = (base0 + 704u) >> 5u;
        uint cascadeBase = cascadeStride * cascade;
        uint selfMeta = as_type<uint>(_TEX(_Tbfr, tGrid).read(cascadeBase + cellIdx).x);
        uint selfHi = selfMeta >> 29u;

        if ((selfHi & 1u) != 1u) {
            float3 cellDir = octDecodeEqualArea(cx, cy);
            float avgExp = _TEX(_T2fs, (base0 + 1888u) >> 5u).read(uint2(0u, 0u), 0u).x;
            float4 r32 = rowf(bParams, 32u);
            float lumK = fma(r32.z, avgExp, r32.w);
            uint tDepth = (base1 + 32u) >> 5u;

            uint innerLoXY = gridXY >> 2u;
            uint innerLoZ  = gridZ >> 2u;
            uint innerHiXY = innerLoXY * 3u - 1u;
            uint innerHiZ  = innerLoZ * 3u - 1u;

            float lum0 = fma(0.0721f, radB, fma(0.2125f, radR, zmul(0.7154f, radG)));
            float w0 = 1.0f / fma(lumK, lum0, 1.0f);
            float accR = zmul(w0, radR);
            float accG = zmul(w0, radG);
            float accB = zmul(w0, radB);
            float accW = w0;

            float centerX = float(atlasBaseX) + 4.0f;
            float centerY = float(atlasBaseY) + 4.0f;
            float invAtlasW = ldf(bGrid, 1748u);
            float invAtlasH = ldf(bGrid, 1752u);

            for (uint ni = 0u; ni < 6u; ++ni) {
                int3 off = kNeighborOff[ni];
                uint nx = uint(off.x) + cellX;
                uint ny = uint(off.y) + cellY;
                uint nz = uint(off.z) + cellZ;

                if (int(nx | ny | nz) < 0) continue;
                bool inB = (nx < gridXY) && (ny < gridXY) && (nz < gridZ);
                if (!inB) continue;
                if (cascade != 0u) {
                    bool outLo = (innerLoXY >= nx) || (innerLoXY >= ny) || (innerLoZ >= nz);
                    bool inHi  = (innerHiXY > nx) && (innerHiXY > ny) && (innerHiZ > nz);
                    if ((!outLo) && inHi) continue;
                }

                uint nCell = (gridZ * nx) * gridXY + (gridZ * ny + nz);
                uint nMeta = as_type<uint>(_TEX(_Tbfr, tGrid).read(cascadeBase + nCell).x);
                if (nMeta == 0xffffffffu) continue;
                uint nHi = nMeta >> 29u;
                if (((((nMeta ^ selfMeta) >> 17u) & 4095u) | (nHi & 1u)) != 0u) continue;
                if (((nHi ^ selfHi) & 4u) != 0u) continue;

                uint nSlotX = nMeta & 127u;
                uint nSlotY = (nMeta >> 7u) & 1023u;
                uint nBaseX = (nSlotX * 10u) | 1u;
                uint nBaseY = (nSlotY * 10u) | 1u;

                uint nX = fastDivMod(nCell, planeN, recipPlane).x;
                uint2 nDmZ = fastDivMod(nCell, gridZ, recipZ);
                uint nZ = nDmZ.y;
                uint nY = fastDivMod(nDmZ.x, gridXY, recipXY).y;

                float nPosX = fma(extXY, fma(zmul(0.5f + float(nX), invGridXY), 2.0f, -1.0f), origX);
                float nPosY = fma(extXY, fma(zmul(0.5f + float(nY), invGridXY), 2.0f, -1.0f), origY);
                float nPosZ = fma(extZ,  fma(zmul(0.5f + float(nZ), invGridZ),  2.0f, -1.0f), origZ);

                float dpx = nPosX - posX;
                float dpy = nPosY - posY;
                float dpz = nPosZ - posZ;
                float dp2 = fma(dpz, dpz, fma(dpx, dpx, zmul(dpy, dpy)));
                float invDp = rsqrt(dp2);
                float ndx = zmul(dpx, invDp);
                float ndy = zmul(dpy, invDp);
                float ndz = zmul(dpz, invDp);

                // Octahedral equal-area encode of (ndx, ndy, ndz)
                float ax = fabs(ndx), ay = fabs(ndy);
                float mxA = zmax(ax, ay);
                float mnA = zmin(ax, ay);
                float rt = zmul(mnA, 1.0f / (5.421011e-20f + mxA));
                float poly = fma(fma(fma(fma(fma(rt, -0.025139097f, 0.041903883f), rt, 0.08817707f),
                                         rt, -0.24733374f), rt, 0.0061572017f), rt, 0.63622653f);
                float phiE = (ax < ay) ? fma(-poly, rt, 0.99999595f) : fma(poly, rt, 4.0675855e-6f);
                float srZ = sqrt(1.0f - fabs(ndz));
                float ov = zmul(phiE, srZ);
                float ou = fma(srZ, -phiE, srZ);
                float ox = (ndz < 0.0f) ? fma(-phiE, srZ, 1.0f) : ou;
                float oy = (ndz < 0.0f) ? (1.0f - ou) : ov;
                ox = as_type<float>(as_type<uint>(ox) ^ (as_type<uint>(ndx) & 0x80000000u));
                oy = as_type<float>(as_type<uint>(oy) ^ (as_type<uint>(ndy) & 0x80000000u));

                float visU = zmul(invAtlasW, fma(4.0f, ox, centerX));
                float visV = zmul(invAtlasH, fma(4.0f, oy, centerY));
                float visDepth = _TEX(_T2fs, tDepth).sample(_ab.ss[0].s, float2(visU, visV), level(0.0f)).x;

                uint nTexX = nBaseX + tx;
                uint nTexY = nBaseY + ty;
                float3 nRad = _TEX(_T2fs, tRadiance).read(uint2(nTexX, nTexY), 0u).xyz;
                float nDepth = _TEX(_T2fs, tDepth).read(uint2(nTexX, nTexY), 0u).x;

                uint nfxBits = as_type<uint>(floor((nPosX - 0.25f) - camPos.x));
                uint nfyBits = as_type<uint>(floor((nPosY - 0.25f) - camPos.y));
                uint nfzBits = as_type<uint>(floor((nPosZ - 0.25f) - camPos.z));
                float2 nJit = probeHash(nfxBits, nfyBits, nfzBits, v75, v427);

                float nR = zmul(expScale, nRad.x);
                float nG = zmul(expScale, nRad.y);
                float nB = zmul(expScale, nRad.z);
                float nLum = fma(0.0721f, nB, fma(0.2125f, nR, zmul(0.7154f, nG)));

                float off2 = fma(float(off.z), float(off.z),
                                 fma(float(off.x), float(off.x), zmul(float(off.y), float(off.y))));
                float wBase = zmul(1.0f / (1.0f + off2), 1.0f / fma(nLum, lumK, 1.0f));
                float wVis  = zmul(wBase, (fabs(visDepth) > sqrt(dp2)) ? 1.0f : 0.0f);

                // Neighbor ray hit position relative to current probe
                float nu = fma(0.25f, fma(jitterScale, nJit.x, cx), -1.0f);
                float nv = fma(0.25f, fma(jitterScale, nJit.y, cy), -1.0f);
                float nd = (1.0f - fabs(nu)) - fabs(nv);
                float nr = 1.0f - fabs(nd);
                float nPhi = 0.0f;
                if ((0.0f < nr) || (0.0f > nr)) {
                    nPhi = zmul(0.7853982f, fma(fabs(nv) - fabs(nu), 1.0f / nr, 1.0f));
                }
                float nTurns = gcnWrapRad(nPhi);
                float nSin = fabs(gcnSinTurns(nTurns));
                float nCos = fabs(gcnCosTurns(nTurns));
                float nSinT = zmul(sqrt(fma(-nr, nr, 2.0f)), nr);
                float nZMag = fabs(fma(-nr, nr, 1.0f));

                float absND = fabs(nDepth);
                float rDist = zmul(nSinT, absND);
                float hx = fma(rDist, (nu < 0.0f) ? -nCos : nCos, dpx);
                float hy = fma(rDist, (nv < 0.0f) ? -nSin : nSin, dpy);
                float hz = fma((nd < 0.0f) ? -nZMag : nZMag, absND, dpz);
                float hInv = rsqrt(fma(hz, hz, fma(hx, hx, zmul(hy, hy))));
                float hdx = zmul(hInv, hx);
                float hdy = zmul(hInv, hy);
                float hdz = zmul(hz, hInv);

                float cosA = fma(hdz, cellDir.z, fma(hdx, cellDir.x, zmul(hdy, cellDir.y)));
                float wHit = zmul(wVis, (0.0f < absND) ? 1.0f : 0.0f);
                float wAng = sat(zmul(8.0f, cosA + -0.875f));
                float wTot = zmul(wHit, wAng);

                accW = fma(wHit, wAng, accW);
                accR = fma(wTot, nR, accR);
                accG = fma(wTot, nG, accG);
                accB = fma(wTot, nB, accB);
            }

            float invAccW = 1.0f / accW;
            radR = zmul(accR, invAccW);
            radG = zmul(accG, invAccW);
            radB = zmul(accB, invAccW);
        }
    }

    // Project onto L2 Spherical Harmonics
    float rS = zmul(shScale, radR);
    float gS = zmul(shScale, radG);
    float bS = zmul(shScale, radB);

    float wR = zmul(0.19634955f, rS);
    float wG = zmul(0.19634955f, gS);
    float wB = zmul(0.19634955f, bS);

    float dx = dir.x, dy = dir.y, dz = dir.z;
    float y2 = zmul(dy, dy);
    float z2 = zmul(dz, dz);
    float xx_yy = fma(dx, dx, -y2);

    float y1y   = zmul(0.488603f, dy);
    float y1z   = zmul(0.488603f, dz);
    float y1x   = zmul(0.488603f, dx);
    float k2x   = zmul(1.092548f, dx);
    float k2y   = zmul(1.092548f, dy);
    float y2xz  = zmul(k2x, dz);
    float y2xy  = zmul(k2x, dy);
    float y2yz  = zmul(k2y, dz);
    float y2z2  = fma(z2, 0.946176f, -0.315392f);
    float y2xx  = zmul(0.546274f, xx_yy);

    // Pack 28 SH coefficients into 14 half2 uints in output layout order
    uint p[14];
    p[ 0] = packH2(toHalf(zmul(0.05538922f, rS)), toHalf(zmul(0.05538922f, gS)));
    p[ 1] = packH2(toHalf(zmul(0.05538922f, bS)), toHalf(zmul(wR, y1x)));
    p[ 2] = packH2(toHalf(zmul(wR, y1y)),         toHalf(zmul(wG, y1y)));
    p[ 3] = packH2(toHalf(zmul(wB, y1y)),         toHalf(zmul(wG, y1x)));
    p[ 4] = packH2(toHalf(zmul(wR, y1z)),         toHalf(zmul(wG, y1z)));
    p[ 5] = packH2(toHalf(zmul(wB, y1z)),         toHalf(zmul(wB, y1x)));
    p[ 6] = packH2(toHalf(zmul(wR, y2xz)),        toHalf(zmul(wG, y2xz)));
    p[ 7] = packH2(toHalf(zmul(wB, y2xz)),        toHalf(zmul(wR, y2xx)));
    p[ 8] = packH2(toHalf(zmul(wR, y2yz)),        toHalf(zmul(wG, y2yz)));
    p[ 9] = packH2(toHalf(zmul(wB, y2yz)),        toHalf(zmul(wG, y2xx)));
    p[10] = packH2(toHalf(zmul(wR, y2xy)),        toHalf(zmul(wG, y2xy)));
    p[11] = packH2(toHalf(zmul(wB, y2xy)),        toHalf(zmul(wB, y2xx)));
    p[12] = packH2(toHalf(zmul(wR, y2z2)),        toHalf(zmul(wG, y2z2)));
    p[13] = packH2(toHalf(zmul(wB, y2z2)),        half(0.0f));

    // 6-stage tree reduction matching exact per-stage half rounding:
    // Stage 1 (stride 32): sg 1 -> tgRed -> sg 0 (1 barrier, bank-conflict-free layout!)
    if (_sg == 1u) {
        for (uint i = 0u; i < 14u; ++i) {
            tgRed[i * 32u + _lane] = p[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sh[28];
    if (_sg == 0u) {
        for (uint i = 0u; i < 14u; ++i) {
            p[i] = addH2Packed(p[i], tgRed[i * 32u + _lane]);
        }
        // Stages 2..5 (strides 16, 8, 4, 2) purely in registers via simd_shuffle_down!
        for (ushort s = 16u; s >= 2u; s >>= 1u) {
            for (uint i = 0u; i < 14u; ++i) {
                uint other = simd_shuffle_down(p[i], s);
                p[i] = addH2Packed(p[i], other);
            }
        }
        // Stage 6 (stride 1): full float sum on thread 0
        for (uint i = 0u; i < 14u; ++i) {
            uint other = simd_shuffle_down(p[i], 1u);
            half2 ha = as_type<half2>(p[i]);
            half2 hb = as_type<half2>(other);
            sh[i * 2u + 0u] = fma(float(hb.x), 1.0f, float(ha.x));
            sh[i * 2u + 1u] = fma(float(hb.y), 1.0f, float(ha.y));
        }
    }

    // Optional SH de-ringing (windowing) across all 64 directions
    if (!(deringStrength <= 0.0f)) {
        if (tid == 0u) {
            for (uint i = 0u; i < 27u; ++i) {
                tgSH[i] = sh[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float L0_R   = tgSH[ 0], L0_G   = tgSH[ 1], L0_B   = tgSH[ 2];
        float L1x_R  = tgSH[ 3], L1y_R  = tgSH[ 4], L1y_G  = tgSH[ 5];
        float L1y_B  = tgSH[ 6], L1x_G  = tgSH[ 7], L1z_R  = tgSH[ 8];
        float L1z_G  = tgSH[ 9], L1z_B  = tgSH[10], L1x_B  = tgSH[11];
        float L2xz_R = tgSH[12], L2xz_G = tgSH[13], L2xz_B = tgSH[14];
        float L2xx_R = tgSH[15], L2yz_R = tgSH[16], L2yz_G = tgSH[17];
        float L2yz_B = tgSH[18], L2xx_G = tgSH[19], L2xy_R = tgSH[20];
        float L2xy_G = tgSH[21], L2xy_B = tgSH[22], L2xx_B = tgSH[23];
        float L2z2_R = tgSH[24], L2z2_G = tgSH[25], L2z2_B = tgSH[26];

        float bL0_R = zmul(0.88622755f, L0_R);
        float bL0_G = zmul(0.88622755f, L0_G);
        float bL0_B = zmul(0.88622755f, L0_B);

        float bL1x  = zmul(1.0233277f, dx);
        float bL1y  = zmul(1.0233277f, dy);
        float bL1z  = zmul(1.0233277f, dz);
        float a2x   = zmul(0.8580852f, dx);
        float a2y   = zmul(0.8580852f, dy);
        float bL2xz = zmul(a2x, dz);
        float bL2yz = zmul(a2y, dz);
        float bL2xy = zmul(a2x, dy);
        float bL2z2 = fma(z2, 0.7431249f, -0.24770829f);
        float bL2xx = zmul(0.4290426f, xx_yy);

        float irrR = fma(L2z2_R, bL2z2, fma(L2xy_R, bL2xy, fma(L2yz_R, bL2yz, fma(L2xx_R, bL2xx,
                     fma(L2xz_R, bL2xz, fma(L1z_R, bL1z, fma(L1y_R, bL1y, fma(L1x_R, bL1x, bL0_R))))))));
        float irrG = fma(L2z2_G, bL2z2, fma(L2xy_G, bL2xy, fma(L2xx_G, bL2xx, fma(L2yz_G, bL2yz,
                     fma(L2xz_G, bL2xz, fma(L1z_G, bL1z, fma(L1x_G, bL1x, fma(L1y_G, bL1y, bL0_G))))))));
        float irrB = fma(L2z2_B, bL2z2, fma(L2xx_B, bL2xx, fma(L2xy_B, bL2xy, fma(L2yz_B, bL2yz,
                     fma(L2xz_B, bL2xz, fma(L1x_B, bL1x, fma(L1z_B, bL1z, fma(L1y_B, bL1y, bL0_B))))))));

        float myMin = zmin(zmin(irrR, irrG), irrB);
        float sgMin = simd_min(myMin);
        if (_lane == 0u) tgMin[_sg] = sgMin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float minVal = fmin(tgMin[0], tgMin[1]);

        if (!(minVal >= 0.0f)) {
            float l1R = (zmul(L1x_R, bL1x) + zmul(L1y_R, bL1y)) + zmul(L1z_R, bL1z);
            float l1G = (zmul(L1x_G, bL1x) + zmul(L1y_G, bL1y)) + zmul(L1z_G, bL1z);
            float l1B = (zmul(L1x_B, bL1x) + zmul(L1y_B, bL1y)) + zmul(L1z_B, bL1z);

            float l2R = (((zmul(L2xx_R, bL2xx) + zmul(L2z2_R, bL2z2)) + zmul(L2xy_R, bL2xy)) + zmul(L2xz_R, bL2xz)) + zmul(L2yz_R, bL2yz);
            float l2G = (((zmul(L2xx_G, bL2xx) + zmul(L2z2_G, bL2z2)) + zmul(L2xy_G, bL2xy)) + zmul(L2xz_G, bL2xz)) + zmul(L2yz_G, bL2yz);
            float l2B = (((zmul(L2xx_B, bL2xx) + zmul(L2z2_B, bL2z2)) + zmul(L2xy_B, bL2xy)) + zmul(L2xz_B, bL2xz)) + zmul(L2yz_B, bL2yz);

            float prevMin = minVal;
            float curMin  = minVal;
            uint winK = 0u;
            uint ping = 2u;

            // Compute all 6 window weights in parallel across lanes 0..5 (1 trig instead of 6!)
            float2 laneWW = (_lane < 6u) ? evalWindowWeights(1.0f / kWindowFreq[_lane]) : float2(0.0f);

            for (uint k = 0u; k < 6u; ++k) {
                float2 ww = simd_shuffle(laneWW, ushort(k));
                float fR = fma(l1R, ww.x, fma(l2R, ww.y, bL0_R));
                float fG = fma(l1G, ww.x, fma(l2G, ww.y, bL0_G));
                float fB = fma(l1B, ww.x, fma(l2B, ww.y, bL0_B));

                float sMin = simd_min(zmin(zmin(fR, fG), fB));
                if (_lane == 0u) tgMin[ping + _sg] = sMin;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                curMin = fmin(tgMin[ping], tgMin[ping + 1u]);
                ping ^= 2u;

                winK = k;
                if ((curMin >= 0.0f) || (k == 5u)) {
                    break;
                }
                prevMin = curMin;
            }

            if (tid == 0u) {
                float wCur = kWindowFreq[winK];
                float invW;
                if ((winK < 1u) || (prevMin >= 0.0f) || (curMin <= 0.0f)) {
                    invW = 1.0f / wCur;
                } else {
                    float wPrev = kWindowFreq[winK - 1u];
                    float frac = zmul(curMin, 1.0f / (fabs(prevMin) + curMin));
                    invW = 1.0f / fma(wPrev - wCur, frac, wCur);
                }
                float2 ww = evalWindowWeights(invW);
                float alpha = sat(zselfmax(deringStrength));

                // L1 indices: 3..11
                for (uint i = 3u; i <= 11u; ++i) {
                    sh[i] = fma(fma(sh[i], ww.x, -sh[i]), alpha, sh[i]);
                }
                // L2 indices: 12..26
                for (uint i = 12u; i <= 26u; ++i) {
                    sh[i] = fma(alpha, fma(ww.y, sh[i], -sh[i]), sh[i]);
                }
            }
        }
    }

    if (tid == 0u) {
        View bOut = view(_BUF((base1 + 96u) >> 5u));
        uint outOff = probeSlot * 56u;
        uint outBase = outOff >> 2u;
        if (outBase <= bOut.n && (bOut.n - outBase) >= 14u) {
            device uint *dst = bOut.p + outBase;
            for (uint i = 0u; i < 14u; ++i) {
                dst[i] = packH2(toHalf(sh[i * 2u + 0u]), toHalf(sh[i * 2u + 1u]));
            }
        } else {
            for (uint i = 0u; i < 14u; ++i) {
                stu(bOut, outOff + i * 4u, packH2(toHalf(sh[i * 2u + 0u]), toHalf(sh[i * 2u + 1u])));
            }
        }
    }
}
