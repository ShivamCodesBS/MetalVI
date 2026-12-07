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
static inline uint clamp_s(uint x, uint hi) {
    int ix = int(x);
    int a = ix < 0 ? ix : 0;
    int b = ix > 0 ? ix : 0;
    b = b < int(hi) ? b : int(hi);
    return uint(a > b ? a : b);
}
static inline bool is_oob3(uint x, uint y, uint z, uint hiX, uint hiY, uint hiZ) {
    return (x != clamp_s(x, hiX)) || (y != clamp_s(y, hiY)) || (z != clamp_s(z, hiZ));
}
static inline uint pack_u8(float x) {
    float s = sat(x);
    float v = mulz(255.0f, s);
    return uint(fmin(fmax(rint(v), 0.0f), 255.0f));
}
static inline float med3_nan(float x, float lo, float hi) {
    float mn = fmin(x, lo);
    float mx = fmax(x, lo);
    float mid = fmax(mn, fmin(mx, hi));
    float nanFallback = fmin(mn, hi);
    bool anyNan = ((as_type<uint>(x)  & 0x7fffffffu) > 0x7f800000u) ||
                  ((as_type<uint>(lo) & 0x7fffffffu) > 0x7f800000u) ||
                  ((as_type<uint>(hi) & 0x7fffffffu) > 0x7f800000u);
    return anyNan ? nanFallback : mid;
}

static inline void unpack_voxel(uint packedRgb, uint packedDir,
                                thread float &r, thread float &g, thread float &b,
                                thread float &luma,
                                thread float &shx, thread float &shy, thread float &shz) {
    r = float(as_type<half>(ushort((packedRgb >> 17u) & 0x7ff0u)));
    g = float(as_type<half>(ushort((packedRgb >>  6u) & 0x7ff0u)));
    b = float(as_type<half>(ushort((packedRgb <<  5u) & 0x7fe0u)));

    luma = fma(b, 0.0721f, fma(r, 0.2125f, fma(g, 0.7154f, 0.0f)));
    float scale = mulz(1.7320508f, fmax(0.0001f, luma));

    float dx = fma(0.007843138f, float( packedDir        & 255u), -1.0f);
    float dy = fma(0.007843138f, float((packedDir >> 8u) & 255u), -1.0f);
    float dz = fma(0.007843138f, float((packedDir >> 16u) & 255u), -1.0f);

    shx = mulz(scale, dx);
    shy = mulz(scale, dy);
    shz = mulz(scale, dz);
}

// Exact float(half(1.0f / float(1 + d2))) for d2 = 0..9
constant float kInvW[10] = {
    1.0f,
    0.5f,
    0.333251953125f,
    0.25f,
    0.199951171875f,
    0.1666259765625f,
    0.142822265625f,
    0.125f,
    0.111083984375f,
    0.0999755859375f
};

typedef texture3d<float, access::sample> _T3fs;
typedef texture3d<float, access::read_write> _T3fw;

struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // 2,560 bytes total (identical to original 641 uints -> maximum occupancy on 64-thread TG)
    threadgroup uint tileDir[320];
    threadgroup uint tileRgb[320];

    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];

    constant _Buf *bufDim = _BUF((ud4 + 640u) >> 5u);
    uint dimX = _ldcu(bufDim, 1004u);
    uint dimY = _ldcu(bufDim, 1008u);
    uint dimZ = _ldcu(bufDim, 1012u);
    uint hiX = dimX - 1u;
    uint hiY = dimY - 1u;
    uint hiZ = dimZ - 1u;

    uint baseX = _gid.x << 2u;
    uint baseY = _gid.y << 2u;
    uint baseZ = _gid.z << 2u;

    uint tileOriginX = baseX - 2u;
    uint tileOriginY = baseY - 2u;
    uint tileOriginZ = baseZ - 1u;

    _T3fs texInDir = _TEX(_T3fs, (ud5 + 64u) >> 5u);
    _T3fs texInRgb = _TEX(_T3fs, (ud5 + 96u) >> 5u);

    // Phase 1: Cooperatively load 8x8x5 = 320 voxels (5 per thread across 64 threads)
    for (uint idx = _flat; idx < 320u; idx += 64u) {
        uint lx = idx & 7u;
        uint ly = (idx >> 3u) & 7u;
        uint lz = idx >> 6u;
        uint vx = tileOriginX + lx;
        uint vy = tileOriginY + ly;
        uint vz = tileOriginZ + lz;

        if (is_oob3(vx, vy, vz, hiX, hiY, hiZ)) {
            tileDir[idx] = 0x05000000u; // flags = 5 (bit 0 = invalid, matches center OOB sentinel)
        } else {
            float4 d = texInDir.read(uint3(vx, vy, vz), 0u);
            uint a8 = pack_u8(d.w);
            if ((a8 & 1u) != 0u) {
                tileDir[idx] = a8 << 24u;
            } else {
                float4 c = texInRgb.read(uint3(vx, vy, vz), 0u);
                uint hr = uint(as_type<ushort>(half(c.x)));
                uint hg = uint(as_type<ushort>(half(c.y)));
                uint hb = uint(as_type<ushort>(half(c.z)));
                uint packedRgb = ((hr << 17u) & 0xffe00000u) |
                                 ((hg <<  6u) & 0x001ffc00u) |
                                 ((hb >>  5u) & 0x000003ffu);
                uint packedDir = pack_u8(d.x) |
                                 (pack_u8(d.y) <<  8u) |
                                 (pack_u8(d.z) << 16u) |
                                 (a8 << 24u);
                tileRgb[idx] = packedRgb;
                tileDir[idx] = packedDir;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cx = baseX + _lid.x;
    uint cy = baseY + _lid.y;
    uint cz = baseZ + _lid.z;
    if (cx >= dimX || cy >= dimY || cz >= dimZ) {
        return;
    }

    uint cIdx = ((_lid.z + 1u) << 6u) | ((_lid.y + 2u) << 3u) | (_lid.x + 2u);
    uint cDir = tileDir[cIdx];
    uint accFlags = cDir >> 24u;
    float accR = 0.0f, accG = 0.0f, accB = 0.0f;
    float accShX = 0.0f, accShY = 0.0f, accShZ = 0.0f;
    float accW = 0.0f;

    if ((accFlags & 1u) == 0u) {
        float cLuma;
        unpack_voxel(tileRgb[cIdx], cDir, accR, accG, accB, cLuma, accShX, accShY, accShZ);
        accW = 1.0f;
        if ((accFlags & 2u) != 0u) {
            accW   = mulz(10.0f, accW);
            accR   = mulz(10.0f, accR);
            accG   = mulz(10.0f, accG);
            accB   = mulz(10.0f, accB);
            accShX = mulz(10.0f, accShX);
            accShY = mulz(10.0f, accShY);
            accShZ = mulz(10.0f, accShZ);
        }
    }

    constant _Buf *bufCb7 = _BUF((ud5 + 224u) >> 5u);
    constant _Buf *bufCb8 = _BUF((ud5 + 256u) >> 5u);
    constant _Buf *bufCb9 = _BUF((ud4 + 3008u) >> 5u);

    float c7z = _ldcf(bufCb7, 12u * 16u + 8u);
    uint  c8z = _ldcu(bufCb8, 33u * 16u + 8u);
    float c9x = _ldcf(bufCb9, 147u * 16u + 0u);
    bool allowPromote = (c9x < (-0.0f - c7z)) || (c8z != 0u);

    float minLuma = as_type<float>(0x7f7fffffu);
    float maxLuma = as_type<float>(0xff7fffffu);

    // Phase 2: 5x5x2 spatial filter (dz in {-1, 0}, dx in {-2..2}, dy in {-2..2}, skip (0,0,0))
    for (int dz = -1; dz <= 0; ++dz) {
        uint zOff = uint(int(_lid.z) + 1 + dz) << 6u;
        int dz2 = dz * dz;
        for (int dx = -2; dx <= 2; ++dx) {
            uint lx = uint(int(_lid.x) + 2 + dx);
            int dxdz2 = dx * dx + dz2;
            for (int dy = -2; dy <= 2; ++dy) {
                if ((dx | dy | dz) == 0) continue;
                uint nIdx = zOff | (uint(int(_lid.y) + 2 + dy) << 3u) | lx;
                uint nDir = tileDir[nIdx];
                uint nFlags = nDir >> 24u;
                if ((nFlags & 1u) != 0u) continue;

                uint nBit3 = (nFlags >> 3u) & 1u;
                if (allowPromote && ((accFlags & nBit3 & 1u) == 1u)) {
                    accFlags |= 8u;
                }
                if (((nBit3 ^ (accFlags >> 3u)) & 1u) != 0u) continue;

                float nR, nG, nB, nLuma, nShX, nShY, nShZ;
                unpack_voxel(tileRgb[nIdx], nDir, nR, nG, nB, nLuma, nShX, nShY, nShZ);

                minLuma = fmin(nLuma, minLuma);
                maxLuma = fmax(nLuma, maxLuma);

                float w = kInvW[dxdz2 + dy * dy];
                if ((nFlags & 2u) != 0u) {
                    w = fma(w, 10.0f, 0.0f);
                }

                accR   = fma(w, nR, accR);
                accG   = fma(w, nG, accG);
                accB   = fma(w, nB, accB);
                accShX = fma(w, nShX, accShX);
                accShY = fma(w, nShY, accShY);
                accShZ = fma(w, nShZ, accShZ);
                accW  += w;
            }
        }
    }

    // Phase 3: Reproject and sample previous frame volume
    float p0 = _ldcf(bufDim, 1016u);
    float p1 = _ldcf(bufDim, 1020u);
    float p2 = _ldcf(bufDim, 1024u);
    float p3 = _ldcf(bufDim, 1028u);

    float ndcX = fma(mulz(float(cx) + 0.5f, 1.0f / float(dimX)),  2.0f, -1.0f);
    float ndcY = fma(mulz(float(cy) + 0.5f, 1.0f / float(dimY)), -2.0f,  1.0f);
    float depth = mulz(p0, exp2(mulz(p1, float(cz) + 0.5f)) - 1.0f);

    constant _Buf *bufMat = _BUF(ud5 >> 5u);
    float m00 = _ldcf(bufMat, 16u), m01 = _ldcf(bufMat, 20u), m02 = _ldcf(bufMat, 24u);
    float m10 = _ldcf(bufMat, 28u), m11 = _ldcf(bufMat, 32u), m12 = _ldcf(bufMat, 36u);
    float m20 = _ldcf(bufMat, 40u), m21 = _ldcf(bufMat, 44u), m22 = _ldcf(bufMat, 48u);

    float posX = mulz(depth, fma(m00, ndcX, fma(ndcY, m01, m02)));
    float posY = mulz(depth, fma(m10, ndcX, fma(ndcY, m11, m12)));
    float posZ = mulz(depth, fma(m20, ndcX, fma(ndcY, m21, m22)));

    float r7x  = _ldcf(bufCb8,  7u * 16u +  0u), r7y  = _ldcf(bufCb8,  7u * 16u + 4u), r7w  = _ldcf(bufCb8,  7u * 16u + 12u);
    float r8x  = _ldcf(bufCb8,  8u * 16u +  0u), r8y  = _ldcf(bufCb8,  8u * 16u + 4u), r8w  = _ldcf(bufCb8,  8u * 16u + 12u);
    float r9x  = _ldcf(bufCb8,  9u * 16u +  0u), r9y  = _ldcf(bufCb8,  9u * 16u + 4u), r9w  = _ldcf(bufCb8,  9u * 16u + 12u);
    float r10x = _ldcf(bufCb8, 10u * 16u +  0u), r10y = _ldcf(bufCb8, 10u * 16u + 4u), r10w = _ldcf(bufCb8, 10u * 16u + 12u);

    float clipW = r10w + fma(r9w, posZ, fma(r8w, posY, mulz(r7w, posX)));
    float clipY = r10y + fma(r9y, posZ, fma(r8y, posY, mulz(r7y, posX)));
    float clipX = r10x + fma(r9x, posZ, fma(r8x, posY, mulz(r7x, posX)));

    float invClipW = 1.0f / clipW;
    float prevU = sat(fma(mulz(clipX, invClipW),  0.5f, 0.5f));
    float prevV = sat(fma(mulz(clipY, invClipW), -0.5f, 0.5f));
    float prevW = sat(mulz(p2, log2(fma(p3, clipW, 1.0f))));

    float4 prevDir = _TEX(_T3fs, (ud5 + 128u) >> 5u).sample(_ab.ss[0].s, float3(prevU, prevV, prevW), level(0.0f));
    uint prevInvalid = uint(mulz(255.0f, prevDir.w)) & 1u;

    float prevR = 0.0f, prevG = 0.0f, prevB = 0.0f;
    float prevShX = 0.0f, prevShY = 0.0f, prevShZ = 0.0f;
    if (prevInvalid == 0u) {
        float4 prevRgb = _TEX(_T3fs, (ud5 + 32u) >> 5u).sample(_ab.ss[0].s, float3(prevU, prevV, prevW), level(0.0f));
        prevR = prevRgb.x;
        prevG = prevRgb.y;
        prevB = prevRgb.z;
        float prevLuma = fma(0.0721f, prevB, fma(0.2125f, prevR, mulz(0.7154f, prevG)));
        float prevScale = mulz(1.7320508f, fmax(0.0001f, prevLuma));
        prevShX = mulz(prevScale, fma(prevDir.x, 2.0f, -1.0f));
        prevShY = mulz(prevScale, fma(prevDir.y, 2.0f, -1.0f));
        prevShZ = mulz(prevScale, fma(prevDir.z, 2.0f, -1.0f));
    }

    float scaleB = _ldcf(_BUF((ud4 + 544u) >> 5u), 4u);
    float scaleA = _ldcf(_BUF((ud4 + 896u) >> 5u), 0u);
    prevR   = mulz(scaleB, mulz(scaleA, prevR));
    prevG   = mulz(scaleB, mulz(scaleA, prevG));
    prevB   = mulz(scaleB, mulz(scaleA, prevB));
    prevShX = mulz(scaleB, mulz(scaleA, prevShX));
    prevShY = mulz(scaleB, mulz(scaleA, prevShY));
    prevShZ = mulz(scaleB, mulz(scaleA, prevShZ));

    uint prevOk = 1u ^ prevInvalid;
    uint outFlags = accFlags;
    float outR = 0.0f, outG = 0.0f, outB = 0.0f;
    float outShX = 0.0f, outShY = 0.0f, outShZ = 0.0f;
    uint useBlend = prevOk;

    if (accW > 0.0f) {
        float invW = 1.0f / accW;
        outFlags = accFlags & ~1u;
        outR   = mulz(accR, invW);
        outG   = mulz(accG, invW);
        outB   = mulz(accB, invW);
        outShX = mulz(accShX, invW);
        outShY = mulz(accShY, invW);
        outShZ = mulz(accShZ, invW);

        float scaledPrevLuma = fma(0.0721f, prevB, fma(0.2125f, prevR, mulz(0.7154f, prevG)));
        float clampedLuma = med3_nan(scaledPrevLuma, minLuma, maxLuma);
        useBlend = (clampedLuma == scaledPrevLuma) ? prevOk : 0u;
    }

    if (useBlend != 0u) {
        float blendW = _ldcf(bufCb8, 5u * 16u + 12u);
        if (blendW > 0.0f) {
            float t = ((outFlags & 1u) == 0u) ? blendW : 1.0f;
            outFlags &= ~1u;
            outR   = fma(t, prevR   - outR,   outR);
            outG   = fma(t, prevG   - outG,   outG);
            outB   = fma(t, prevB   - outB,   outB);
            outShX = fma(t, prevShX - outShX, outShX);
            outShY = fma(t, prevShY - outShY, outShY);
            outShZ = fma(t, prevShZ - outShZ, outShZ);
        }
    }

    // Phase 4: Re-encode directional SH + flags and write outputs
    float outLuma = fma(0.0721f, outB, fma(0.2125f, outR, mulz(0.7154f, outG)));
    float invOutScale = mulz(0.57735026f, 1.0f / fmax(0.0001f, outLuma));

    float encX = sat(fma(outShX, invOutScale, 1.0f) * 0.5f);
    float encY = sat(fma(outShY, invOutScale, 1.0f) * 0.5f);
    float encZ = sat(fma(outShZ, invOutScale, 1.0f) * 0.5f);
    float encW = mulz(0.003921569f, float(outFlags));

    _TEX(_T3fw, (ud5 + 192u) >> 5u).write(float4(outR, outG, outB, outR), uint3(cx, cy, cz));
    _TEX(_T3fw, (ud5 + 160u) >> 5u).write(float4(encX, encY, encZ, encW), uint3(cx, cy, cz));
}
