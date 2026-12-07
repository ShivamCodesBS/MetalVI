#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
typedef texture2d<float, access::sample> _T2fs;

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)

struct _AB {
    uint ud[8];
    device uchar *sv255;
};

static inline uint _ld(constant _Buf *b, uint off) {
    uint i = off >> 2u;
    device uint *q = (i < (uint(b->meta) >> 2u))
        ? (reinterpret_cast<device uint *>(b->p) + i)
        : reinterpret_cast<device uint *>(0ul);
    return *q;
}

static inline float _ldf(constant _Buf *b, uint off) {
    return as_type<float>(_ld(b, off));
}

static inline void _st(constant _Buf *b, uint off, uint val) {
    uint i = off >> 2u;
    device uint *q = (i < (uint(b->meta) >> 2u))
        ? (reinterpret_cast<device uint *>(b->p) + i)
        : reinterpret_cast<device uint *>(1024ul);
    *q = val;
}

static inline uint _add(constant _Buf *b, uint off, uint val) {
    if (ulong(off) + 4ul <= (b->meta & 0xfffffffful)) {
        return atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(b->p + (off & ~3u)),
            val, memory_order_relaxed);
    }
    return 0u;
}

static inline float _mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float _med3_0(float x, float hi) {
    float lo = fmin(x, 0.0f);
    float a = fmax(lo, fmin(fmax(x, 0.0f), hi));
    float b = fmin(lo, hi);
    bool nan = ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ||
               ((as_type<uint>(hi) & 0x7fffffffu) > 0x7f800000u);
    return nan ? b : a;
}

static inline float _sinTurn(float x) {
    float f = fma(x, 0.15915494f, -trunc(0.15915494f * x));
    float r = (f == 0.0f) ? f : (f - rint(f));
    return (fabs(r) == 0.5f) ? 0.0f : sin(r * 6.2831855f);
}

static inline float _cosTurn(float x) {
    float f = fma(x, 0.15915494f, -trunc(0.15915494f * x));
    float r = (f == 0.0f) ? f : (f - rint(f));
    return (fabs(r) == 0.25f) ? 0.0f : cos(r * 6.2831855f);
}

static inline float _coneDensity(
    float3 p, float3 c, float3 axis,
    float invLen, float baseOff, float radDelta, float radBase)
{
    float3 d = p - c;
    float proj = fma(axis.z, d.z, fma(axis.x, d.x, axis.y * d.y));
    float nproj = -proj;
    float rx = fma(nproj, axis.x, d.x);
    float ry = fma(nproj, axis.y, d.y);
    float rz = fma(nproj, axis.z, d.z);
    float perpDist = sqrt(fma(rz, rz, fma(rx, rx, ry * ry)));
    float t = fmin(fmax(fmax(0.0f, proj - baseOff) * invLen, 0.0f), 1.0f);
    float invR = fma((t * t) * radDelta, (-2.0f * t + 3.0f), radBase);
    float s = fmin(fmax(invR * perpDist, 0.0f), 1.0f);
    return fma(-(s * s), fma(s, -2.0f, 3.0f), 1.0f);
}

static inline bool _hizTest(
    _T2fs tex, float uMin, float uMax, float vMin, float vMax,
    float uSpan, float vSpan, float refDepth)
{
    uint w = is_null_texture(tex) ? 0u : tex.get_width(0u);
    uint h = is_null_texture(tex) ? 0u : tex.get_height(0u);
    uint mips = is_null_texture(tex) ? 0u : tex.get_num_mip_levels();
    float w0 = float(int(((w - 1u) & 0xffffu) + 1u));
    float h0 = float(int(((h - 1u) & 0xffffu) + 1u));
    float mMax = float((((mips - 1u) & 15u) + 1u) & 255u) - 1.0f;

    float pixMax = fmax(_mulz(w0, uSpan), _mulz(h0, vSpan));
    uint mip = uint(fmin(float(uint(ceil(log2(pixMax)))), mMax));

    uint mw = is_null_texture(tex) ? 0u : tex.get_width(mip);
    uint mh = is_null_texture(tex) ? 0u : tex.get_height(mip);
    float fmw = float(int(mw));
    float fmh = float(int(mh));
    float maxX = -1.0f + fmw;
    float maxY = -1.0f + fmh;

    uint x0 = uint(_med3_0(_mulz(fmw, uMin), maxX));
    uint x1 = uint(_med3_0(_mulz(fmw, uMax), maxX));
    uint y0 = uint(_med3_0(_mulz(fmh, vMin), maxY));
    uint y1 = uint(_med3_0(_mulz(fmh, vMax), maxY));

    float d00 = tex.read(uint2(x0, y0), mip).x;
    float d10 = tex.read(uint2(x1, y0), mip).x;
    float d01 = tex.read(uint2(x0, y1), mip).x;
    float d11 = tex.read(uint2(x1, y1), mip).x;

    float dMin = fmin(fmin(d00, d10), fmin(d01, d11));
    return (refDepth >= dMin);
}

struct _ProjSphere {
    float z, h, v, u, w;
};

static inline _ProjSphere _projectSphere(
    float3 vc, float vcLen2, float radius,
    float4 p0, float4 p1, float4 p2, float4 p3,
    bool isOrtho, bool flipZ)
{
    float p2z = flipZ ? (-1.0f - p2.z) : p2.z;
    float p3z = flipZ ? (-p3.z) : p3.z;

    float cw = p3.w + fma(p2.w, vc.z, fma(p1.w, vc.y, p0.w * vc.x));
    float cx = p3.x + fma(p2.x, vc.z, fma(p1.x, vc.y, p0.x * vc.x));
    float cy = p3.y + fma(p2.y, vc.z, fma(p1.y, vc.y, p0.y * vc.x));
    float invW = 1.0f / cw;
    float ndcX = _mulz(cx, invW);
    float ndcY = _mulz(cy, invW);

    _ProjSphere out;
    if (isOrtho) {
        float pw = fma(p0.x, radius, p0.w);
        float ph = fma(p1.y, radius, p1.w);
        out.z = fma(p0.z, vc.x, fma(p1.z, vc.y, fma(vc.z + radius, p2z, p3z)));
        out.w = pw;
        out.h = ph;
        out.u = fma(0.5f, ndcX, fma(pw, -0.5f, 0.5f));
        out.v = fma(-0.5f, ndcY, fma(ph, -0.5f, 0.5f));
    } else {
        float rLen = rsqrt(vcLen2);
        float invP1y = 1.0f / p1.y;
        float ratio = _mulz(p0.x, invP1y);
        float h = _mulz(radius, 1.0f / _mulz(vc.z, -invP1y));
        float w = _mulz(h, ratio);
        float nz = fma(-(vc.z * radius), rLen, vc.z);
        float ny = fma(-(vc.y * radius), rLen, vc.y);
        float nx = fma(-(vc.x * radius), rLen, vc.x);
        out.z = fma(p0.z, nx, fma(p1.z, ny, fma(nz, p2z, p3z)));
        out.h = h;
        out.w = w;
        out.u = fma(0.5f, ndcX, fma(-_mulz(0.5f, ratio), h, 0.5f));
        out.v = fma(-0.5f, ndcY, fma(h, -0.5f, 0.5f));
    }
    return out;
}

static inline bool _frustumTest(constant _Buf *scene, uint planesOff, uint count, float3 wc, float rad) {
    float negRad = -rad;
    uint cap = min(count, 4096u);
    for (uint i = 0u; i < cap; ++i) {
        uint po = planesOff + (i << 4u);
        float d = fma(_ldf(scene, po), wc.x,
                  fma(_ldf(scene, po + 4u), wc.y,
                  fma(_ldf(scene, po + 8u), wc.z, _ldf(scene, po + 12u))));
        if (!(negRad <= d)) return false;
    }
    return true;
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];
    uint ud6 = _ab.ud[6];

    constant _Buf *batchTbl = _BUF(ud5 >> 5u);
    constant _Buf *scene    = _BUF((ud4 + 2752u) >> 5u);

    uint batchOff  = _ld(batchTbl, _gid.x << 2u);
    uint firstInst = _ld(scene, batchOff + 60u);
    uint instCount = _ld(scene, batchOff + 64u);
    uint localIdx  = (ud6 + (_gid.x << 6u) + _lid.x) - firstInst;
    bool live = (localIdx < instCount);
    if (!simd_any(live)) return;

    // Group-uniform batch, view, model, cell, and type headers (loaded uniformly!)
    uint viewOff       = _ld(scene, batchOff);
    uint modelOff      = _ld(scene, batchOff + 8u);
    uint extSlot       = _ld(scene, batchOff + 40u);
    uint grassPatchIdx = _ld(scene, batchOff + 56u);

    constant _Buf *grassDescTbl = _BUF((ud4 + 2848u) >> 5u);
    constant _Buf *grassCellBuf = _BUF((ud4 + 928u) >> 5u);
    constant _Buf *grassTypeBuf = _BUF((ud4 + 1920u) >> 5u);

    uint patchOff     = grassPatchIdx * 48u;
    uint cellOff      = (_ld(grassDescTbl, patchOff | 8u) >> 16u) << 6u;
    uint grassTypeOff = (_ld(grassDescTbl, patchOff + 24u) >> 16u) * 912u;

    float3 camPos  = float3(_ldf(scene, viewOff + 264u), _ldf(scene, viewOff + 268u), _ldf(scene, viewOff + 272u));
    uint viewFlags = _ld(scene, viewOff + 276u);

    float3 cellMin = float3(_ldf(grassCellBuf, cellOff), _ldf(grassCellBuf, cellOff + 4u), _ldf(grassCellBuf, cellOff + 8u));
    float3 cellExt = float3(_ldf(grassCellBuf, cellOff | 12u), _ldf(grassCellBuf, (cellOff | 12u) + 4u), _ldf(grassCellBuf, (cellOff | 12u) + 8u));

    // Per-instance unpack
    uint iw0 = 0u, iw1 = 0u, iw2 = 0u;
    if (extSlot == 0u) {
        uint inlineBase = _ld(scene, batchOff + 44u);
        if (inlineBase != 0xffffffffu && live) {
            uint io = inlineBase + (localIdx << 4u);
            iw0 = _ld(scene, io);
            iw1 = _ld(scene, io + 4u);
            iw2 = _ld(scene, io + 8u);
        }
    } else if (live) {
        uint slot = extSlot & 0x07ffffffu;
        uint stride = (*reinterpret_cast<device uint *>(_ab.sv255 + (min(slot, 2097151u) << 2u))) & 0x3fffffffu;
        constant _Buf *extBuf = _BUF(slot);
        uint io = localIdx * stride;
        iw0 = _ld(extBuf, io);
        iw1 = _ld(extBuf, io + 4u);
        iw2 = _ld(extBuf, io + 8u);
    }

    float3 pos = float3(
        fma(1.5259022e-5f * float(iw0 & 0xffffu), cellExt.x, cellMin.x),
        fma(1.5259022e-5f * float(iw0 >> 16u),    cellExt.y, cellMin.y),
        fma(1.5259022e-5f * float(iw1 & 0xffffu), cellExt.z, cellMin.z));
    float scaleParam = 0.003921569f * float((iw2 >> 24u) & 255u);

    // Distance fade with procedural sin/cos jitter (uniform condition!)
    float fade = 1.0f;
    float camDist = 0.0f;
    bool haveCamDist = false;
    if ((viewFlags & 8u) == 0u) {
        constant _Buf *fadeParams = _BUF((ud4 + 2528u) >> 5u);
        float noiseFx   = _ldf(grassCellBuf, cellOff + 40u);
        float noiseFy   = _ldf(grassCellBuf, cellOff + 44u);
        float fadeStart = _ldf(scene, modelOff + 88u);
        float fadeEnd   = _ldf(scene, modelOff + 92u);
        float p0        = _ldf(fadeParams, 16u);
        float p1        = _ldf(fadeParams, 20u);
        float fadeInv   = _ldf(scene, viewOff + 880u);

        float lo = fmin(fadeStart, -1e-7f + fadeEnd);
        float span = fadeEnd - lo;
        float denom = fmax(1e-7f, (fadeInv > 0.0f) ? fadeInv : (fadeInv * (-span)));
        float invDenom = 1.0f / denom;
        float p0p1 = p0 + 1.0f;

        if (live) {
            float s = (_sinTurn(noiseFx * pos.x) + float(localIdx)) + _sinTurn(noiseFy * pos.y);
            float c = _cosTurn(s);

            float dy = camPos.y - pos.y;
            float dx = camPos.x - pos.x;
            float dz = camPos.z - pos.z;
            camDist = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
            haveCamDist = true;

            float powTerm = exp2(_mulz(p1, log2((c + 1.0f) * 0.5f)));
            float thresh = fmax(0.0f, fma(span, -(p0p1 - powTerm), fadeEnd));
            fade = fmin(fmax(fma(-(camDist - thresh), invDenom, 1.0f), 0.0f), 1.0f);
            live = (fade > 0.0f);
        }
        if (!simd_any(live)) return;
    }

    float scaleMin = _ldf(grassCellBuf, cellOff + 28u);
    float scaleSpan = _ldf(grassCellBuf, cellOff + 32u) - scaleMin;
    float rawScale = fmax(0.0f, fma(scaleParam, scaleSpan, scaleMin));
    float scale    = rawScale * fade;
    live = live && (scale > 0.0f);
    if (!simd_any(live)) return;

    // Exclusion spheres (uniform loop count!)
    uint numExcl = _ld(grassTypeBuf, grassTypeOff + 80u);
    if (numExcl != 0u) {
        constant _Buf *exclBuf = _BUF((ud4 + 736u) >> 5u);
        uint cap = min(numExcl, 4096u);
        for (uint i = 0u; i < cap; ++i) {
            uint w = _ld(grassTypeBuf, grassTypeOff + ((i + 84u) & ~3u));
            uint eo = ((w >> ((i << 3u) & 24u)) & 0xffu) << 4u;
            float ex  = _ldf(exclBuf, eo);
            float ey  = _ldf(exclBuf, eo + 4u);
            float ez  = _ldf(exclBuf, eo + 8u);
            float er2 = _ldf(exclBuf, eo + 12u);
            if (live) {
                float dy = pos.y - ey;
                float dx = pos.x - ex;
                float dz = pos.z - ez;
                if (er2 > fma(dz, dz, fma(dx, dx, dy * dy))) live = false;
            }
        }
        if (!simd_any(live)) return;
    }

    // Group-uniform bounds & culling flags
    float3 spCenter = float3(_ldf(scene, modelOff + 8u), _ldf(scene, modelOff + 12u), _ldf(scene, modelOff + 16u));
    float spRadius  = _ldf(scene, modelOff + 20u);
    float3 aabbMin  = float3(_ldf(scene, modelOff + 24u), _ldf(scene, modelOff + 28u), _ldf(scene, modelOff + 32u));
    float3 aabbMax  = float3(_ldf(scene, modelOff + 36u), _ldf(scene, modelOff + 40u), _ldf(scene, modelOff + 44u));
    uint useBoxFlag = _ld(grassTypeBuf, grassTypeOff + 124u);
    uint cullFlags  = _ld(scene, viewOff + 888u);

    float scale2 = scale * scale;
    float bMinZ  = aabbMin.z * scale2;
    float bMinX, bMinY, scX, scY, rad;
    float bxExt, byExt, bzExt, aabbRad;
    if (useBoxFlag == 0u) {
        bMinX = aabbMin.x * scale2;
        bMinY = aabbMin.y * scale2;
        scX   = spCenter.x * scale;
        scY   = spCenter.y * scale;
        rad   = spRadius * scale;
        bxExt = aabbMax.x - bMinX;
        byExt = aabbMax.y - bMinY;
        bzExt = aabbMax.z - bMinZ;
        aabbRad = -1.0f;
    } else {
        bMinX = aabbMin.x;
        bMinY = aabbMin.y;
        scX   = spCenter.x;
        scY   = spCenter.y;
        bxExt = aabbMax.x - bMinX;
        byExt = aabbMax.y - bMinY;
        bzExt = aabbMax.z - bMinZ;
        rad = sqrt(fma(byExt, byExt, fma(bxExt, bxExt, bzExt * bzExt))) * 0.5f;
        aabbRad = rad;
    }
    float3 wc = float3(scX + pos.x, scY + pos.y, spCenter.z * scale + pos.z);

    // Primary sphere / AABB / cone culling (uniform branches!)
    if ((viewFlags & 4u) != 0u) {
        float3 cs = float3(_ldf(scene, viewOff + 488u), _ldf(scene, viewOff + 492u), _ldf(scene, viewOff + 496u));
        float csR = _ldf(scene, viewOff + 500u);
        if (csR > 0.0f) {
            if (live) {
                float dy = wc.y - cs.y;
                float dx = wc.x - cs.x;
                float dz = wc.z - cs.z;
                if (sqrt(fma(dz, dz, fma(dx, dx, dy * dy))) > (csR + rad)) live = false;
            }
            if ((cullFlags & 32768u) != 0u && simd_any(live)) {
                float csR2 = csR * csR;
                float innerRatio = _ldf(scene, viewOff + 968u);
                bool hasInner = (innerRatio < 1.0f);
                float ir = csR * innerRatio;
                float ir2 = ir * ir;
                bool innerOut = ((viewFlags & 512u) != 0u);
                if (live) {
                    float boxCx = fma(aabbMax.x + bMinX, -0.5f, -pos.x) + cs.x;
                    float boxCy = fma(aabbMax.y + bMinY, -0.5f, -pos.y) + cs.y;
                    float boxCz = fma(aabbMax.z + bMinZ, -0.5f, -pos.z) + cs.z;
                    float qx2 = fmax(0.0f, fma(bxExt, -0.5f, fabs(boxCx)));
                    float qy2 = fmax(0.0f, fma(byExt, -0.5f, fabs(boxCy)));
                    float qz2 = fmax(0.0f, fma(bzExt, -0.5f, fabs(boxCz)));
                    float boxD2 = fma(qz2, qz2, fma(qx2, qx2, qy2 * qy2));
                    if (!(boxD2 <= csR2)) {
                        live = false;
                    } else if (hasInner) {
                        bool cond = innerOut ? (boxD2 > ir2) : (boxD2 <= ir2);
                        if (!cond) live = false;
                    }
                }
            }
            uint coneRaw0 = _ld(scene, viewOff + 952u);
            if (coneRaw0 != 0u && simd_any(live)) {
                float invLen  = as_type<float>(coneRaw0);
                float baseOff = _ldf(scene, viewOff + 956u);
                float rDelta  = _ldf(scene, viewOff + 960u) - _ldf(scene, viewOff + 964u);
                float rBase   = _ldf(scene, viewOff + 964u);
                float3 axis   = float3(_ldf(scene, viewOff + 940u), _ldf(scene, viewOff + 944u), _ldf(scene, viewOff + 948u));
                if (live) {
                    float3 d = pos - cs;
                    float projA = fma(axis.z, d.z, fma(axis.x, d.x, axis.y * d.y));
                    float nproj = -projA;
                    float px = fma(nproj, axis.x, d.x);
                    float py = fma(nproj, axis.y, d.y);
                    float pz = fma(nproj, axis.z, d.z);
                    float perp2 = fma(pz, pz, fma(px, px, py * py));
                    float rPerp = rsqrt(perp2);
                    float step = fmin(sqrt(perp2), rad);
                    float3 p0c = float3(
                        fma(step, -_mulz(rPerp, px), pos.x),
                        fma(step, -_mulz(rPerp, py), pos.y),
                        fma(step, -_mulz(rPerp, pz), pos.z));
                    bool coneOk = (_coneDensity(p0c, cs, axis, invLen, baseOff, rDelta, rBase) > 0.0f);
                    if (!coneOk) {
                        float3 p1c = float3(fma(rad, axis.x, p0c.x), fma(rad, axis.y, p0c.y), fma(rad, axis.z, p0c.z));
                        coneOk = (_coneDensity(p1c, cs, axis, invLen, baseOff, rDelta, rBase) > 0.0f);
                        if (!coneOk) {
                            float3 p2c = float3(p0c.x - axis.x * rad, p0c.y - axis.y * rad, p0c.z - axis.z * rad);
                            coneOk = (_coneDensity(p2c, cs, axis, invLen, baseOff, rDelta, rBase) > 0.0f);
                        }
                    }
                    if (!coneOk) live = false;
                }
            }
            if (!simd_any(live)) return;
        }
    }

    // Main view frustum planes (uniform loop!)
    uint nPlanes = _ld(scene, viewOff + 4u);
    if (nPlanes != 0u) {
        float pScale = _ldf(scene, viewOff);
        uint cap = min(nPlanes, 4096u);
        for (uint i = 0u; i < cap; ++i) {
            uint po = viewOff + 8u + (i << 4u);
            float px = _ldf(scene, po)      * pScale;
            float py = _ldf(scene, po + 4u) * pScale;
            float pz = _ldf(scene, po + 8u) * pScale;
            float pw = _ldf(scene, po + 12u);
            if (live) {
                float d = fma(pz, wc.z, fma(pw, pScale, fma(px, wc.x, py * wc.y)));
                if (!((-rad) <= d)) live = false;
            }
        }
        if (!simd_any(live)) return;
    }

    // Extra clip planes (uniform loop!)
    if ((viewFlags & 4u) != 0u) {
        uint nExtra = _ld(scene, viewOff + 884u);
        if (nExtra != 0u) {
            uint cap = min(nExtra, 4096u);
            for (uint i = 0u; i < cap; ++i) {
                uint q = i / 6u;
                uint r = i - q * 6u;
                uint po = viewOff + 392u + q * 120u + (r << 4u);
                float px = _ldf(scene, po);
                float py = _ldf(scene, po + 4u);
                float pz = _ldf(scene, po + 8u);
                float pw = _ldf(scene, po + 12u);
                if (live) {
                    float d = fma(px, wc.x, fma(py, wc.y, fma(pz, wc.z, pw)));
                    if (!(d <= rad)) live = false;
                }
            }
            if (!simd_any(live)) return;
        }
    }

    // Hi-Z occlusion test (uniformly gated by viewFlags & 32!)
    uint hizVis = 1u;
    if ((viewFlags & 32u) != 0u) {
        constant _Buf *camCB = _BUF((ud5 + 160u) >> 5u);
        float camOrgX = _ldf(camCB, 13u * 16u);
        float camOrgY = _ldf(camCB, 13u * 16u + 4u);
        float camOrgZ = _ldf(camCB, 13u * 16u + 8u);
        uint cellXY   = _ld(camCB, 13u * 16u + 12u);
        float fCellX  = float(int(cellXY << 16u) >> 16);
        float fCellY  = float(int(cellXY) >> 16);

        float3 m0 = float3(_ldf(camCB, 0u),  _ldf(camCB, 4u),  _ldf(camCB, 8u));
        float3 m1 = float3(_ldf(camCB, 16u), _ldf(camCB, 20u), _ldf(camCB, 24u));
        float3 m2 = float3(_ldf(camCB, 32u), _ldf(camCB, 36u), _ldf(camCB, 40u));
        float3 m3 = float3(_ldf(camCB, 48u), _ldf(camCB, 52u), _ldf(camCB, 56u));

        float projSign = _ldf(scene, viewOff + 280u);
        float4 p0 = float4(_ldf(camCB, 64u),  _ldf(camCB, 68u),  _ldf(camCB, 72u),  _ldf(camCB, 76u));
        float4 p1 = float4(_ldf(camCB, 80u),  _ldf(camCB, 84u),  _ldf(camCB, 88u),  _ldf(camCB, 92u));
        float4 p2 = float4(_ldf(camCB, 96u),  _ldf(camCB, 100u), _ldf(camCB, 104u), _ldf(camCB, 108u));
        float4 p3 = float4(_ldf(camCB, 112u), _ldf(camCB, 116u), _ldf(camCB, 120u), _ldf(camCB, 124u));
        bool isOrtho = (projSign == 1.0f);
        bool flipZ   = ((viewFlags & 64u) != 0u);
        uint tex1Raw = _ld(scene, viewOff + 928u);
        uint texSlot = (tex1Raw == 0u) ? (_ld(scene, viewOff + 924u) & 0x07ffffffu) : (tex1Raw & 0x07ffffffu);
        float hp0 = 0.0f, hp1 = 0.0f, hp2 = 0.0f;
        if (tex1Raw != 0u) {
            constant _Buf *hizParams = _BUF((ud4 + 512u) >> 5u);
            hp0 = _ldf(hizParams, 8u);
            hp1 = _ldf(hizParams, 12u);
            hp2 = _ldf(hizParams, 16u);
        }

        if (live) {
            if (aabbRad < 0.0f) {
                aabbRad = sqrt(fma(byExt, byExt, fma(bxExt, bxExt, bzExt * bzExt))) * 0.5f;
            }
            float tx = trunc(0.03125f * wc.x);
            float ty = trunc(0.03125f * wc.y);
            float rx = fma(32.0f, tx - fCellX, fma(-32.0f, tx, wc.x - camOrgX));
            float ry = fma(32.0f, ty - fCellY, fma(-32.0f, ty, wc.y - camOrgY));
            float rz = wc.z - camOrgZ;

            float3 vc = float3(
                m3.x + fma(m2.x, rz, fma(m1.x, ry, m0.x * rx)),
                m3.y + fma(m2.y, rz, fma(m1.y, ry, m0.y * rx)),
                m3.z + fma(m2.z, rz, fma(m1.z, ry, m0.z * rx)));
            float vcLen2 = fma(vc.z, vc.z, fma(vc.y, vc.y, vc.x * vc.x));

            uint rawHiz = 1u;
            if (sqrt(vcLen2) >= aabbRad) {
                _ProjSphere proj = _projectSphere(vc, vcLen2, aabbRad, p0, p1, p2, p3, isOrtho, flipZ);
                if (isOrtho) {
                    float p2z = flipZ ? (-1.0f - p2.z) : p2.z;
                    float zBias = _ldf(scene, viewOff + 284u);
                    if ((viewFlags & 1026u) == 1026u) {
                        float3 ld = float3(_ldf(camCB, 10u * 16u), _ldf(camCB, 10u * 16u + 4u), _ldf(camCB, 10u * 16u + 8u));
                        float3 wp = float3(fma(ld.x, aabbRad, wc.x), fma(ld.y, aabbRad, wc.y), fma(ld.z, aabbRad, wc.z));
                        proj.z = fma(_ldf(camCB, 22u * 16u + 8u), wp.x,
                                 fma(_ldf(camCB, 23u * 16u + 8u), wp.y,
                                 fma(wp.z, _ldf(camCB, 24u * 16u + 8u), _ldf(camCB, 25u * 16u + 8u))));
                    }
                    proj.z = fma(zBias, p2z, proj.z);
                }
                float invZ = 1.0f / _mulz(projSign, fmax(1e-5f, proj.z));
                float refD = invZ;
                if (tex1Raw != 0u) {
                    float lin = fma(hp2, -invZ, hp0);
                    refD = _mulz(lin, 1.0f / (lin - hp1));
                }
                rawHiz = _hizTest(_TEX(_T2fs, texSlot), proj.u, proj.w + proj.u, proj.v, proj.h + proj.v, proj.w, proj.h, refD) ? 1u : 0u;
            }
            hizVis = ((cullFlags & 1u) != 0u) ? (rawHiz == 0u ? 1u : 0u) : rawHiz;
            if (((viewFlags & 258u) != 258u) && (hizVis == 0u)) live = false;
        }
        if (!simd_any(live)) return;
    }

    // Shadow / Cascade visibility (uniformly gated by viewFlags & 2!)
    bool multiPass = ((viewFlags & 2u) != 0u);
    uint cMask = live ? 1u : 0u;

    if (multiPass) {
        uint shadowViewOff = _ld(scene, batchOff + 4u);
        uint shadowFlags = _ld(scene, shadowViewOff + 276u);
        if (((viewFlags & 128u) != 0u) && (int(shadowFlags) >= 0)) {
            constant _Buf *camCB = _BUF((ud5 + 160u) >> 5u);
            float3 ldir = float3(_ldf(camCB, 10u * 16u), _ldf(camCB, 10u * 16u + 4u), _ldf(camCB, 10u * 16u + 8u));
            float invL = -rsqrt(fma(ldir.z, ldir.z, fma(ldir.x, ldir.x, ldir.y * ldir.y)));
            float3 rayDir = float3(_mulz(ldir.x, invL), _mulz(ldir.y, invL), _mulz(ldir.z, invL));

            float sScale = _ldf(scene, shadowViewOff);
            uint sPlanes = _ld(scene, shadowViewOff + 4u);
            float3 sCam  = float3(_ldf(scene, shadowViewOff + 264u), _ldf(scene, shadowViewOff + 268u), _ldf(scene, shadowViewOff + 272u));
            float sProjSign = _ldf(scene, shadowViewOff + 280u);
            bool sOrtho = (sProjSign == 1.0f);
            bool sFlipZ = ((shadowFlags & 64u) != 0u);
            uint sTex0 = _ld(scene, shadowViewOff + 924u);
            uint sTex1 = _ld(scene, shadowViewOff + 928u);

            if (sTex0 != 0u || sTex1 != 0u) {
                float sv00 = _ldf(scene, shadowViewOff + 288u), sv01 = _ldf(scene, shadowViewOff + 292u), sv02 = _ldf(scene, shadowViewOff + 296u);
                float sv10 = _ldf(scene, shadowViewOff + 300u), sv11 = _ldf(scene, shadowViewOff + 304u), sv12 = _ldf(scene, shadowViewOff + 308u);
                float sv20 = _ldf(scene, shadowViewOff + 312u), sv21 = _ldf(scene, shadowViewOff + 316u), sv22 = _ldf(scene, shadowViewOff + 320u);
                float4 sp0 = float4(_ldf(scene, shadowViewOff + 324u), _ldf(scene, shadowViewOff + 328u), _ldf(scene, shadowViewOff + 332u), _ldf(scene, shadowViewOff + 336u));
                float4 sp1 = float4(_ldf(scene, shadowViewOff + 340u), _ldf(scene, shadowViewOff + 344u), _ldf(scene, shadowViewOff + 348u), _ldf(scene, shadowViewOff + 352u));
                float4 sp2 = float4(_ldf(scene, shadowViewOff + 356u), _ldf(scene, shadowViewOff + 360u), _ldf(scene, shadowViewOff + 364u), _ldf(scene, shadowViewOff + 368u));
                float4 sp3 = float4(_ldf(scene, shadowViewOff + 372u), _ldf(scene, shadowViewOff + 376u), _ldf(scene, shadowViewOff + 380u), _ldf(scene, shadowViewOff + 384u));
                uint sTexSlot = (sTex1 == 0u) ? (sTex0 & 0x07ffffffu) : (sTex1 & 0x07ffffffu);
                float hp0 = 0.0f, hp1 = 0.0f, hp2 = 0.0f;
                if (sTex1 != 0u) {
                    constant _Buf *hizParams = _BUF((ud4 + 512u) >> 5u);
                    hp0 = _ldf(hizParams, 8u);
                    hp1 = _ldf(hizParams, 12u);
                    hp2 = _ldf(hizParams, 16u);
                }

                if (live) {
                    if (aabbRad < 0.0f) {
                        aabbRad = sqrt(fma(byExt, byExt, fma(bxExt, bxExt, bzExt * bzExt))) * 0.5f;
                    }
                    float tMin = -3.4028235e38f;
                    float tMax =  3.4028235e38f;
                    uint cap = min(sPlanes, 4096u);
                    for (uint i = 0u; i < cap; ++i) {
                        uint po = shadowViewOff + 8u + (i << 4u);
                        float px = _ldf(scene, po) * sScale;
                        float py = _ldf(scene, po + 4u) * sScale;
                        float pz = _ldf(scene, po + 8u) * sScale;
                        float pw = _ldf(scene, po + 12u);
                        float denom = fma(pz, rayDir.z, fma(px, rayDir.x, py * rayDir.y));
                        float num   = fma(pz, wc.z, fma(pw, sScale, fma(px, wc.x, py * wc.y))) + aabbRad;
                        if (denom > 0.0f && num < 0.0f) tMin = fmax(tMin, _mulz(-num, 1.0f / denom));
                    }
                    for (uint i = 0u; i < cap; ++i) {
                        uint po = shadowViewOff + 8u + (i << 4u);
                        float px = _ldf(scene, po) * sScale;
                        float py = _ldf(scene, po + 4u) * sScale;
                        float pz = _ldf(scene, po + 8u) * sScale;
                        float pw = _ldf(scene, po + 12u);
                        float denom = fma(pz, rayDir.z, fma(px, rayDir.x, py * rayDir.y));
                        float num   = fma(pz, wc.z, fma(pw, sScale, fma(px, wc.x, py * wc.y))) + aabbRad;
                        if (denom < 0.0f && num > 0.0f) {
                            float t = _mulz(-num, 1.0f / denom);
                            if (!(t < tMin)) tMax = fmin(tMax, t);
                        }
                    }

                    if ((tMax < 3.4028235e38f) && (tMin < tMax) && (tMax > 0.0f)) {
                        float3 s0 = (tMin > 0.0f)
                            ? float3(fma(tMin, rayDir.x, wc.x), fma(tMin, rayDir.y, wc.y), fma(tMin, rayDir.z, wc.z))
                            : wc;
                        float3 d0 = s0 - sCam;
                        float3 d1 = (wc - sCam) + float3(tMax * rayDir.x, tMax * rayDir.y, tMax * rayDir.z);
                        float vz0 = fma(sv22, d0.z, fma(sv12, d0.y, sv02 * d0.x));
                        float vz1 = fma(sv22, d1.z, fma(sv12, d1.y, sv02 * d1.x));
                        if (!(vz0 > 0.0f || vz1 > 0.0f)) {
                            float3 cToS = sCam - s0;
                            float projT = _med3_0(fma(cToS.z, rayDir.z, fma(cToS.x, rayDir.x, cToS.y * rayDir.y)), tMax);
                            float qx = fma(-projT, rayDir.x, cToS.x);
                            float qy = fma(-projT, rayDir.y, cToS.y);
                            float qz = fma(-projT, rayDir.z, cToS.z);
                            if (fma(qz, qz, fma(qx, qx, qy * qy)) > (aabbRad * aabbRad)) {
                                float3 svc0 = float3(fma(sv20, d0.z, fma(sv10, d0.y, sv00 * d0.x)), fma(sv21, d0.z, fma(sv11, d0.y, sv01 * d0.x)), vz0);
                                float3 svc1 = float3(fma(sv20, d1.z, fma(sv10, d1.y, sv00 * d1.x)), fma(sv21, d1.z, fma(sv11, d1.y, sv01 * d1.x)), vz1);
                                float sl0 = fma(svc0.z, svc0.z, fma(svc0.y, svc0.y, svc0.x * svc0.x));
                                float sl1 = fma(svc1.z, svc1.z, fma(svc1.y, svc1.y, svc1.x * svc1.x));
                                if (sqrt(sl0) >= aabbRad && sqrt(sl1) >= aabbRad) {
                                    _ProjSphere ps0 = _projectSphere(svc0, sl0, aabbRad, sp0, sp1, sp2, sp3, sOrtho, sFlipZ);
                                    _ProjSphere ps1 = _projectSphere(svc1, sl1, aabbRad, sp0, sp1, sp2, sp3, sOrtho, sFlipZ);
                                    float invZ0 = 1.0f / ps0.z;
                                    float invZD = (1.0f / ps1.z) - invZ0;
                                    float dzS = ps1.z - ps0.z, duS = ps1.u - ps0.u, dvS = ps1.v - ps0.v, dwS = ps1.w - ps0.w, dhS = ps1.h - ps0.h;
                                    bool segVis = false;
                                    for (uint k = 0u; k < 4u; ++k) {
                                        float t0 = 0.25f * float(k);
                                        float t1 = 0.25f * float(k + 1u);
                                        float za = sOrtho ? fma(t0, dzS, ps0.z) : (1.0f / fma(invZD, t0, invZ0));
                                        float zb = sOrtho ? fma(t1, dzS, ps0.z) : (1.0f / fma(invZD, t1, invZ0));
                                        float zPick = sFlipZ ? fmin(za, zb) : fmax(za, zb);
                                        float ua = fma(t0, duS, ps0.u), ub = fma(t1, duS, ps0.u);
                                        float wa = fma(t0, dwS, ps0.w), wb = fma(t1, dwS, ps0.w);
                                        float va = fma(t0, dvS, ps0.v), vb = fma(t1, dvS, ps0.v);
                                        float ha = fma(t0, dhS, ps0.h), hb = fma(t1, dhS, ps0.h);
                                        float uLo = fmin(ua, ub), uHi = fmax(wa + ua, wb + ub);
                                        float vLo = fmin(va, vb), vHi = fmax(ha + va, hb + vb);
                                        float invZ = 1.0f / _mulz(sProjSign, fmax(1e-5f, zPick));
                                        float refD = invZ;
                                        if (sTex1 != 0u) {
                                            float lin = fma(hp2, -invZ, hp0);
                                            refD = _mulz(lin, 1.0f / (lin - hp1));
                                        }
                                        if (_hizTest(_TEX(_T2fs, sTexSlot), uLo, uHi, vLo, vHi, uHi - uLo, vHi - vLo, refD)) {
                                            segVis = true;
                                            break;
                                        }
                                    }
                                    if (!segVis) live = false;
                                }
                            }
                        }
                    }
                }
                if (!simd_any(live)) return;
            }
        }

        // Uniform cascade basis & loop
        float b0x = _ldf(scene, viewOff + 288u), b0y = _ldf(scene, viewOff + 292u), b0z = _ldf(scene, viewOff + 296u);
        float b1x = _ldf(scene, viewOff + 300u), b1y = _ldf(scene, viewOff + 304u), b1z = _ldf(scene, viewOff + 308u);
        float b2x = _ldf(scene, viewOff + 312u), b2y = _ldf(scene, viewOff + 316u), b2z = _ldf(scene, viewOff + 320u);
        uint numCasc = _ld(scene, viewOff + 388u);

        float hx = 0.5f * bxExt, hy = 0.5f * byExt, hz = 0.5f * bzExt;
        float extU = fma(fabs(b0z), hz, fma(fabs(b0y), hy, fabs(b0x) * hx));
        float extV = fma(fabs(b1z), hz, fma(fabs(b1y), hy, fabs(b1x) * hx));
        float cx = fma(0.5f, aabbMax.x + bMinX, pos.x);
        float cy = fma(0.5f, aabbMax.y + bMinY, pos.y);
        float cz = fma(0.5f, aabbMax.z + bMinZ, pos.z);
        float projU = fma(b0z, cz, fma(b0y, cy, b0x * cx));
        float projV = fma(b1z, cz, fma(b1y, cy, b1x * cx));
        float projW = fma(b2z, cz, fma(b2y, cy, b2x * cx));
        float extW  = fma(-fabs(b2z), hz, -fma(fabs(b2y), hy, fabs(b2x) * hx));
        bool checkZ = ((cullFlags & 8u) != 0u);

        uint hitMask = 0u;
        uint inMask  = 0u;
        uint cap = min(numCasc, 4096u);
        for (uint c = 0u; c < cap; ++c) {
            uint co = viewOff + 488u + c * 120u;
            float cu = _ldf(scene, co);
            float cv = _ldf(scene, co + 4u);
            float cr = _ldf(scene, co + 12u);
            float cwR = checkZ ? _ldf(scene, viewOff + 504u + c * 120u) : 0.0f;
            float cwC = checkZ ? _ldf(scene, viewOff + 508u + c * 120u) : 0.0f;
            if (live) {
                float du = fabs(cu - projU) - cr;
                float dv = fabs(cv - projV) - cr;
                if (c < 4u && extU >= du && extV >= dv) hitMask |= (1u << c);
                if (c < 3u && ((-extU) >= du) && ((-extV) >= dv)) {
                    if (!checkZ || ((fabs(cwC - projW) - cwR) <= extW)) inMask |= (1u << c);
                }
            }
        }

        if ((cullFlags & 4u) != 0u) {
            if ((inMask & 1u) != 0u) hitMask &= ~2u;
            if ((inMask & 3u) != 0u) hitMask &= ~4u;
            if ((inMask & 7u) != 0u) hitMask &= ~8u;
        }
        if ((cullFlags & 2u) != 0u) {
            float area = extV * extU;
            float minA2 = _ldf(scene, viewOff + 932u);
            float minA3 = _ldf(scene, viewOff + 936u);
            if (!(minA2 < area)) hitMask &= ~4u;
            if (!(minA3 < area)) hitMask &= ~8u;
        }
        if ((cullFlags & 16u) != 0u) {
            uint pCnt = ((cullFlags >> 4u) & 2u) ^ 6u;
            for (uint c = 0u; c < 4u; ++c) {
                if (simd_any((hitMask & (1u << c)) != 0u)) {
                    if ((hitMask & (1u << c)) != 0u && !_frustumTest(scene, viewOff + 392u + c * 120u, pCnt, wc, rad)) {
                        hitMask &= ~(1u << c);
                    }
                }
            }
        }

        cMask = live ? ((hizVis != 0u) ? hitMask : (hitMask & 8u)) : 0u;
        live = (cMask != 0u);
        if (!simd_any(live)) return;
    }

    // Group-uniform LOD thresholds
    float lodDist0 = _ldf(scene, modelOff + 72u);
    float lodDist1 = _ldf(scene, modelOff + 76u);
    float lodDist2 = _ldf(scene, modelOff + 80u);
    float lodDist3 = _ldf(scene, modelOff + 84u);
    uint modelFlags = _ld(scene, modelOff + 68u);

    uint maxLod = (lodDist3 >= 0.0f) ? 3u
                : (!(lodDist2 < 0.0f)) ? 2u
                : (lodDist1 >= 0.0f) ? 1u : 0u;

    uint lod = maxLod;
    float cross = -1.0f;

    if (!(lodDist1 < 0.0f || maxLod == 0u)) {
        float c0 = _ldf(scene, modelOff + 48u);
        float c1 = _ldf(scene, modelOff + 52u);
        float c2 = _ldf(scene, modelOff + 56u);
        if (live) {
            if (!haveCamDist) {
                float dy = camPos.y - pos.y;
                float dx = camPos.x - pos.x;
                float dz = camPos.z - pos.z;
                camDist = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
            }
            if (lodDist0 >= 0.0f && lodDist0 > camDist) {
                lod = 0u;
                float rem = lodDist0 - camDist;
                if (rem < c0) cross = _mulz(rem, 1.0f / c0);
            } else {
                uint cur = 1u;
                float dCur = 0.0f;
                bool found = false;
                while (cur < maxLod) {
                    dCur = (cur == 3u) ? lodDist3 : (cur == 2u) ? lodDist2 : lodDist1;
                    if (dCur >= 0.0f && dCur > camDist) { found = true; break; }
                    cur++;
                }
                if (found) {
                    lod = cur;
                    float rem = dCur - camDist;
                    float cr = (lod == 3u) ? 0.0f : (lod == 2u) ? c2 : (lod == 1u) ? c1 : c0;
                    if (rem < cr) cross = _mulz(rem, 1.0f / cr);
                }
            }
        }
    }

    if (live) {
        if (cross > -1.0f && (modelFlags & 1u) != 0u) {
            if (cross < 0.5f && lod < maxLod) lod += 1u;
            cross = -1.0f;
        }
        if (cross >= 0.0f) {
            if (cross < 0.003921569f) {
                if (lod < maxLod) lod += 1u;
                cross = -1.0f;
            } else if (!(cross <= 0.99607843f)) {
                cross = -1.0f;
            }
        }
    }

    bool hasCross = live && (cross >= 0.0f) && (lod < maxLod);
    float primaryCross = hasCross ? cross : 1.0f;

    float fadeClamp = fmin(fmax(fade, 0.0f), 1.0f);
    float c2 = fmin(fmax(primaryCross + primaryCross, 0.0f), 1.0f);
    float a0 = fadeClamp * c2;
    bool emitPrimary = live && (a0 * fade > 0.03125f);

    float nc2 = fmin(fmax((1.0f - primaryCross) * 2.0f, 0.0f), 1.0f);
    float a1 = nc2 * fade;
    bool emitCross = hasCross && (a1 * fade > 0.03125f);

    if (!simd_any(emitPrimary || emitCross)) return;

    // Group-uniform emit headers
    constant _Buf *rwOut  = _BUF((ud4 + 5920u) >> 5u);
    uint drawIndirectBase = _ld(scene, batchOff + 36u);
    uint numDrawDescs     = _ld(scene, batchOff + 80u);
    uint drawCountTblBase = _ld(scene, batchOff + 84u);
    uint fallbackBase     = _ld(scene, batchOff + 88u);
    uint baseDrawIdx      = _ld(scene, modelOff + 104u);
    uint passDrawStride   = _ld(scene, modelOff + 128u);

    uint fadeByte = (uint(255.0f * fade) & 255u) << 24u;
    uint instBase = (localIdx & 0xffffu) | fadeByte;
    uint packed0  = instBase | ((0.0f <= a0) ? ((uint(255.0f * a0) << 16u) & 0x00ff0000u) : 0x00ff0000u);
    uint packed1  = instBase | ((0.0f <= a1) ? ((uint(255.0f * a1) << 16u) & 0x00ff0000u) : 0x00ff0000u);

    uint numStages = simd_any(emitCross) ? 2u : 1u;
    for (uint stage = 0u; stage < numStages; ++stage) {
        bool stActive = (stage == 0u) ? emitPrimary : emitCross;
        uint stLod = (stage == 0u) ? lod : (lod + 1u);
        uint stPacked = (stage == 0u) ? packed0 : packed1;

        uint waveLods = simd_or(stActive ? (1u << stLod) : 0u);
        while (waveLods != 0u) {
            uint tLod = ctz(waveLods);
            waveLods &= waveLods - 1u;

            uint instListBase = _ld(scene, batchOff + 12u + (tLod << 2u));
            if (instListBase == 0xffffffffu) continue;

            uint drawStart = (tLod == 0u) ? 0u : _ld(scene, modelOff + 104u + (tLod << 2u));
            uint drawEnd   = _ld(scene, modelOff + 108u + (tLod << 2u));
            bool laneInLod = stActive && (stLod == tLod);

            uint wavePasses = simd_or(laneInLod ? cMask : 0u);
            while (wavePasses != 0u) {
                uint pass = ctz(wavePasses);
                wavePasses &= wavePasses - 1u;

                uint passOff = pass * passDrawStride;
                uint pStart = drawStart + passOff;
                uint pEnd = drawEnd + passOff;
                if (pEnd <= pStart) continue;

                bool inPass = laneInLod && ((cMask & (1u << pass)) != 0u);
                uint activeMask = uint(ulong(simd_ballot(inPass)));
                uint activeCnt = popcount(activeMask);
                bool isFirst = inPass && (popcount(activeMask & ((1u << _lane) - 1u)) == 0u);

                // First draw (j == pStart): per-lane slot0 + instList store + coalesced fallback
                {
                    uint drawIdx = pStart + baseDrawIdx;
                    uint localDrawIdx = drawIdx - passOff;
                    uint indirectOff = drawIndirectBase + 4u + drawIdx * 20u;
                    if (inPass) {
                        uint slot0 = _add(rwOut, indirectOff, 1u);
                        _st(rwOut, instListBase + ((pass * instCount + slot0) << 2u), stPacked);
                    }
                    if (localDrawIdx < numDrawDescs && isFirst) {
                        uint cnt = _ld(scene, drawCountTblBase + (localDrawIdx << 2u));
                        _add(rwOut, fallbackBase + (drawIdx << 4u), cnt * activeCnt);
                    }
                }

                // Remaining draws (j > pStart): 100% wave-coalesced! Only 1 lane executes the entire loop!
                if (isFirst) {
                    uint remEnd = min(pEnd, pStart + 1u + 4096u);
                    for (uint j = pStart + 1u; j < remEnd; ++j) {
                        uint drawIdx = j + baseDrawIdx;
                        uint localDrawIdx = drawIdx - passOff;
                        _add(rwOut, drawIndirectBase + 4u + drawIdx * 20u, activeCnt);
                        if (localDrawIdx < numDrawDescs) {
                            uint cnt = _ld(scene, drawCountTblBase + (localDrawIdx << 2u));
                            _add(rwOut, fallbackBase + (drawIdx << 4u), cnt * activeCnt);
                        }
                    }
                }
            }
        }
    }
}
