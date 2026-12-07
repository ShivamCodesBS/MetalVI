#pragma clang fp contract(off)
// Tree_BatchCull_ImposterOnly (89d08e561897d4e5), hand-written Metal compute kernel (v2).
// Batch-culls up to 64 tree imposter instances per threadgroup across primary view,
// frustum/portal planes, HiZ depth pyramid, optional 4-cascade shadow culling, and
// emits surviving instances + meshlet jobs + per-entity streaming/mip feedback.
#include <metal_stdlib>
using namespace metal;

// ---- host ABI / resource layout ------------------------------------------------------------
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;

struct _AB {
    uint ud[8];
    device uchar *sv255;
};

// ---- checked buffer view helpers (match _ldc / _stc / checked atomics) ---------------------
struct View { device uchar *p; uint bytes; uint words; };

static inline View viewOf(constant _Buf *b) {
    uint bytes = uint(b->meta);
    return View{b->p, bytes, bytes >> 2u};
}

static inline uint ldU(View v, uint o) {
    uint i = o >> 2u;
    device uint *q = (i < v.words) ? (reinterpret_cast<device uint *>(v.p) + i)
                                   : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldF(View v, uint o) { return as_type<float>(ldU(v, o)); }

static inline uint4 ld4U(View v, uint o) {
    uint i = o >> 2u;
    if (i + 3u < v.words) {
        device const packed_uint4 *q = reinterpret_cast<device const packed_uint4 *>(reinterpret_cast<device uint *>(v.p) + i);
        return uint4(*q);
    }
    return uint4(ldU(v, o), ldU(v, o + 4u), ldU(v, o + 8u), ldU(v, o + 12u));
}
static inline float4 ld4F(View v, uint o) { return as_type<float4>(ld4U(v, o)); }

static inline float3 ld3F(View v, uint o) {
    uint i = o >> 2u;
    if (i + 2u < v.words) {
        device const packed_float3 *q = reinterpret_cast<device const packed_float3 *>(reinterpret_cast<device uint *>(v.p) + i);
        return float3(*q);
    }
    return float3(ldF(v, o), ldF(v, o + 4u), ldF(v, o + 8u));
}

static inline void stU(View v, uint o, uint val) {
    uint i = o >> 2u;
    device uint *q = (i < v.words) ? (reinterpret_cast<device uint *>(v.p) + i)
                                   : reinterpret_cast<device uint *>(1024ul);
    *q = val;
}

static inline void st4U(View v, uint o, uint4 val) {
    uint i = o >> 2u;
    if (i + 3u < v.words) {
        device packed_uint4 *q = reinterpret_cast<device packed_uint4 *>(reinterpret_cast<device uint *>(v.p) + i);
        *q = packed_uint4(val);
        return;
    }
    stU(v, o + 0u,  val.x);
    stU(v, o + 4u,  val.y);
    stU(v, o + 8u,  val.z);
    stU(v, o + 12u, val.w);
}

static inline uint atomicAddC(View v, uint o, uint val) {
    if (ulong(o) + 4ul <= ulong(v.bytes)) {
        return atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(v.p + (o & ~3u)), val, memory_order_relaxed);
    }
    return 0u;
}
static inline void atomicOrC(View v, uint o, uint val) {
    if (ulong(o) + 4ul <= ulong(v.bytes)) {
        atomic_fetch_or_explicit(
            reinterpret_cast<device atomic_uint *>(v.p + (o & ~3u)), val, memory_order_relaxed);
    }
}
static inline void atomicMinC(View v, uint o, uint val) {
    if (ulong(o) + 4ul <= ulong(v.bytes)) {
        atomic_fetch_min_explicit(
            reinterpret_cast<device atomic_uint *>(v.p + (o & ~3u)), val, memory_order_relaxed);
    }
}

static inline uint ldRaw(device uchar *p, uint o) {
    return *reinterpret_cast<device uint *>(p + (o & ~3u));
}

// ---- console FP semantics helpers ----------------------------------------------------------
static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}
static inline float zmin(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    uint u = ua | ub;
    return ((u & 0x7fffffffu) == 0u) ? as_type<float>(u) : fmin(a, b);
}
static inline float zmax(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline float zmax0(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, x);
}
static inline float clampNan(float x, float hi) {
    float mn0 = fmin(x, 0.0f);
    float mx0 = fmax(x, 0.0f);
    bool xNan = (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
    bool hNan = (as_type<uint>(hi) & 0x7fffffffu) > 0x7f800000u;
    return (xNan || hNan) ? fmin(mn0, hi) : fmax(mn0, fmin(mx0, hi));
}
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline int sext16(uint v) { return int(v << 16u) >> 16; }

// ---- helper: capsule / smoothstep radial test ----------------------------------------------
static inline float evalSmoothCapsuleDelta(float3 d, float3 axis,
                                           float s0, float s1, float s2, float s3) {
    float along = fma(axis.z, d.z, fma(axis.x, d.x, mulz(axis.y, d.y)));
    float3 perp = float3(fma(-along, axis.x, d.x),
                         fma(-along, axis.y, d.y),
                         fma(-along, axis.z, d.z));
    float r = sqrt(fma(perp.z, perp.z, fma(perp.x, perp.x, perp.y * perp.y)));
    float t = sat(mulz(zmax0(along - s1), s0));
    float w = fma(mulz(t * t, s2 - s3), (-2.0f * t) + 3.0f, s3);
    float u = sat(mulz(w, r));
    return fma(-(u * u), fma(u, -2.0f, 3.0f), 1.0f);
}

// ---- helper: AABB vs main + portal planes (with early-break on fail) -----------------------
static bool cullBoxPlanes(View scene, uint viewOff, float planeScale, uint mainCount,
                          uint extraCount, bool doExtra, float3 bmin, float3 bmax) {
    uint planesOff = viewOff + 8u;
    uint nMain = min(mainCount, 4096u);
    for (uint i = 0u; i < nMain; ++i) {
        float4 p = ld4F(scene, planesOff + (i << 4u));
        float sy = mulz(p.y, planeScale);
        float sx = mulz(p.x, planeScale);
        float sz = mulz(p.z, planeScale);
        float cy = (0.0f > sy) ? bmin.y : bmax.y;
        float cx = (0.0f > sx) ? bmin.x : bmax.x;
        float cz = (0.0f > sz) ? bmin.z : bmax.z;
        float d = fma(sz, cz, fma(p.w, planeScale, fma(sx, cx, mulz(sy, cy))));
        if (!(0.0f <= d)) return false;
    }
    if (!doExtra || extraCount == 0u) return true;

    uint extraOff = viewOff + 392u;
    uint nExtra = min(extraCount, 4096u);
    for (uint i = 0u; i < nExtra; ++i) {
        uint grp = uint((ulong(i) * 2863311531ul) >> 32ul) >> 2u;
        uint rem = i - grp * 6u;
        float4 p = ld4F(scene, extraOff + grp * 120u + (rem << 4u));
        float cy = (-0.0f < p.y) ? bmin.y : bmax.y;
        float cx = (-0.0f < p.x) ? bmin.x : bmax.x;
        float cz = (-0.0f < p.z) ? bmin.z : bmax.z;
        float t0 = fma(-p.x, cx, -mulz(p.y, cy));
        float t1 = fma(-p.z, cz, -p.w);
        if (!(0.0f <= (t0 + t1))) return false;
    }
    return true;
}

// ---- helper: sphere vs main + portal planes (with early-break on fail) ---------------------
static bool cullSpherePlanes(View scene, uint viewOff, float planeScale, uint mainCount,
                             uint extraCount, bool doExtra, float3 c, float r) {
    uint planesOff = viewOff + 8u;
    uint nMain = min(mainCount, 4096u);
    float negR = -r;
    for (uint i = 0u; i < nMain; ++i) {
        float4 p = ld4F(scene, planesOff + (i << 4u));
        float sy = mulz(p.y, planeScale);
        float sx = mulz(p.x, planeScale);
        float sz = mulz(p.z, planeScale);
        float d = fma(sz, c.z, fma(p.w, planeScale, fma(sx, c.x, mulz(sy, c.y))));
        if (!(negR <= d)) return false;
    }
    if (!doExtra || extraCount == 0u) return true;

    uint extraOff = viewOff + 392u;
    uint nExtra = min(extraCount, 4096u);
    for (uint i = 0u; i < nExtra; ++i) {
        uint grp = uint((ulong(i) * 2863311531ul) >> 32ul) >> 2u;
        uint rem = i - grp * 6u;
        float4 p = ld4F(scene, extraOff + grp * 120u + (rem << 4u));
        float d = fma(p.x, c.x, fma(p.y, c.y, fma(p.z, c.z, p.w)));
        if (!(d <= r)) return false;
    }
    return true;
}

// ---- helper: sphere vs 4-cascade frustum planes --------------------------------------------
static bool cullCascadePlanes(View scene, uint planesBase, uint planeCount, float3 c, float r) {
    float negR = -r;
    for (uint i = 0u; i < 4096u; ++i) {
        float4 p = ld4F(scene, planesBase + (i << 4u));
        float d = fma(p.x, c.x, fma(p.y, c.y, fma(p.z, c.z, p.w)));
        if (!(negR <= d)) return false;
        if (i + 1u >= planeCount) return true;
    }
    return true;
}

// ---- helper: HiZ 4-tap min depth read matching exact console descriptor bit-packing --------
static float hizMinDepth(_T2fs tex, float x0, float y0, float x1, float y1, float w, float h) {
    bool isNull = is_null_texture(tex);
    uint tw0 = isNull ? 0u : tex.get_width(0u);
    uint th0 = isNull ? 0u : tex.get_height(0u);
    uint mips = isNull ? 0u : tex.get_num_mip_levels();
    float fw0 = float(int(((tw0 - 1u) & 0xffffu) + 1u));
    float fh0 = float(int(((th0 - 1u) & 0xffffu) + 1u));
    float fmips = float((((mips - 1u) & 0xfu) + 1u) & 0xffu);

    float span = zmax(mulz(fw0, w), mulz(fh0, h));
    float mipF = float(uint(ceil(log2(span))));
    uint mip = uint(zmin(mipF, fmips - 1.0f));

    uint mw = isNull ? 0u : tex.get_width(mip);
    uint mh = isNull ? 0u : tex.get_height(mip);
    float fmw = float(int(mw));
    float fmh = float(int(mh));

    uint ix0 = uint(clampNan(mulz(fmw, x0), fmw - 1.0f));
    uint ix1 = uint(clampNan(mulz(fmw, x1), fmw - 1.0f));
    uint iy0 = uint(clampNan(mulz(fmh, y0), fmh - 1.0f));
    uint iy1 = uint(clampNan(mulz(fmh, y1), fmh - 1.0f));

    float d00 = tex.read(uint2(ix0, iy0), mip).x;
    float d10 = tex.read(uint2(ix1, iy0), mip).x;
    float d01 = tex.read(uint2(ix0, iy1), mip).x;
    float d11 = tex.read(uint2(ix1, iy1), mip).x;
    return zmin(zmin(d00, d10), zmin(d01, d11));
}

// ---- helper: shadow-view sphere screen-rect projection -------------------------------------
struct RectZ { float z, w, h, x0, y0; bool ok; };

static RectZ projectShadowSphere(float3 vp, float radius,
                                 float4 p0, float4 p1, float4 p2, float4 p3,
                                 bool isOrtho, bool negProjZ) {
    float distSq = fma(vp.z, vp.z, fma(vp.y, vp.y, vp.x * vp.x));
    if (!(sqrt(distSq) >= radius)) {
        return RectZ{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false};
    }
    float cw = p3.w + fma(p2.w, vp.z, fma(p1.w, vp.y, mulz(p0.w, vp.x)));
    float cx = p3.x + fma(p2.x, vp.z, fma(p1.x, vp.y, mulz(p0.x, vp.x)));
    float cy = p3.y + fma(p2.y, vp.z, fma(p1.y, vp.y, mulz(p0.y, vp.x)));
    float invW = 1.0f / cw;
    float ndcXHalf = mulz(cx, invW) * 0.5f;
    float ndcYHalf = mulz(cy, invW) * 0.5f;
    float pz2 = negProjZ ? (-1.0f - p2.z) : p2.z;
    float pz3 = negProjZ ? (-p3.z) : p3.z;

    float outZ, outW, outH, outX0, outY0Base;
    if (isOrtho) {
        outW = fma(p0.x, radius, p0.w);
        outH = fma(p1.y, radius, p1.w);
        outZ = fma(p0.z, vp.x, fma(p1.z, vp.y, fma(vp.z + radius, pz2, pz3)));
        outX0 = fma(outW, -0.5f, 0.5f) + ndcXHalf;
        outY0Base = fma(outH, -0.5f, 0.5f);
    } else {
        float invPy = 1.0f / p1.y;
        float invDist = rsqrt(distSq);
        float pxOverPy = mulz(p0.x, invPy);
        float denom = 1.0f / mulz(vp.z, -invPy);
        float nearZ = fma(-mulz(vp.z, radius), invDist, vp.z);
        float nearY = fma(-mulz(vp.y, radius), invDist, vp.y);
        float nearX = fma(-mulz(vp.x, radius), invDist, vp.x);
        outZ = fma(p0.z, nearX, fma(p1.z, nearY, fma(nearZ, pz2, pz3)));
        outH = mulz(radius, denom);
        outW = mulz(outH, pxOverPy);
        float halfAspect = mulz(0.5f, pxOverPy);
        outX0 = fma(-halfAspect, outH, 0.5f) + ndcXHalf;
        outY0Base = fma(outH, -0.5f, 0.5f);
    }
    return RectZ{outZ, outW, outH, outX0, outY0Base - ndcYHalf, true};
}

// ---- helper: wave-coalesced submesh emit (1 atomic per simdgroup per counter) --------------
static uint emitSubmesh(View scene, View outDrawBuf, View meshletCountBuf, View meshletJobBuf,
                        View meshletStatBuf, uint _lane, uint submeshIdx, uint descIdx,
                        uint drawArgsBase, uint submeshDescBase, uint submeshDescCount,
                        uint nonMeshletCounterBase, uint meshletStatOffset,
                        uint batchDrawInfo, uint instDataBase, uint instIdx16,
                        uint slotIdx, bool isFirstSubmesh) {
    uint ballot    = uint(ulong(simd_ballot(true)));
    uint activeCnt = popcount(ballot);
    uint laneRank  = popcount(ballot & ((1u << _lane) - 1u));
    bool isLeader  = (laneRank == 0u);

    uint drawArgOff = (drawArgsBase + 4u) + submeshIdx * 20u;
    uint oldSlot = 0u;
    if (ulong(drawArgOff) + 4ul <= ulong(outDrawBuf.bytes)) {
        uint baseSlot = isLeader
            ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(outDrawBuf.p + (drawArgOff & ~3u)),
                                        activeCnt, memory_order_relaxed)
            : 0u;
        oldSlot = simd_broadcast_first(baseSlot) + laneRank;
    }

    uint useSlot = isFirstSubmesh ? oldSlot : slotIdx;
    if (descIdx < submeshDescCount) {
        uint doff = submeshDescBase + descIdx * 12u;
        uint d0 = ldU(scene, doff);
        uint d1 = ldU(scene, doff + 4u);
        uint d2 = ldU(scene, doff + 8u);
        uint meshletCount = d1 & 0x00ffffffu;
        if (d0 == 0u) {
            if (isLeader) {
                atomicAddC(outDrawBuf, nonMeshletCounterBase + (submeshIdx << 4u), meshletCount * activeCnt);
            }
        } else {
            uint waveBase = isLeader ? atomicAddC(meshletCountBuf, 0u, meshletCount * activeCnt) : 0u;
            waveBase = simd_broadcast_first(waveBase);
            uint statIdx = submeshIdx + meshletStatOffset;
            if (isLeader) {
                atomicAddC(meshletStatBuf, statIdx * 4u, d2 * activeCnt);
            }
            if (meshletCount != 0u) {
                uint instField = (int(batchDrawInfo) > -1)
                                     ? (((instIdx16 << 6u) + instDataBase) >> 4u)
                                     : instIdx16;
                uint w0 = (d2 & 0x80000000u) | d0 | ((d1 >> 24u) << 21u);
                uint w1 = ((batchDrawInfo >> 10u) & 0x00200000u) | (batchDrawInfo & 0x7fffffffu) | (statIdx << 22u);
                uint w2 = ((statIdx << 14u) & 0xff000000u) | instField;
                uint base = waveBase + laneRank * meshletCount;
                uint slotHi = useSlot << 16u;
                uint n = min(meshletCount, 4096u);
                for (uint k = 0u; k < n; ++k) {
                    st4U(meshletJobBuf, (base + k) * 16u, uint4(w0, w1, w2, (k << 6u) | slotHi));
                }
            }
        }
    }
    return oldSlot;
}

// ============================================================================================
[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    uint _flat [[thread_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint tgMinMip[2];
    threadgroup uint tgFlagsOr[2];

    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];
    uint ud6 = _ab.ud[6];

    View scene = viewOf(_BUF((ud4 + 2752u) >> 5u));
    uint batchOff = ldU(viewOf(_BUF(ud5 >> 5u)), _gid.x << 2u);

    uint baseThread = ldU(scene, batchOff + 60u);
    uint instCount  = ldU(scene, batchOff + 64u);
    uint instIdx    = (ud6 + (_gid.x << 6u) + _flat) - baseThread;
    bool valid      = (instCount > instIdx);

    uint viewOff   = ldU(scene, batchOff + 0u);
    uint viewFlags = ldU(scene, viewOff + 276u);
    uint entityIdx = ldU(scene, batchOff + 56u);
    uint lodEntIdx = ldU(viewOf(_BUF((ud4 + 2848u) >> 5u)), entityIdx * 48u + 36u) & 0xffffu;

    View lodTbl = viewOf(_BUF((ud4 + 800u) >> 5u));
    bool flagNoLod = ((viewFlags & 16u) != 0u);
    float lodScaleVal = flagNoLod ? -1.0f : mulz(ldF(lodTbl, lodEntIdx * 76u + 52u), ldF(scene, viewOff + 872u));
    bool useStreaming = !(0.0f >= lodScaleVal);
    bool commitStream = (0.0f < lodScaleVal);

    uint myFlagsOr = 0u;
    uint myMinMip  = 3840u;

    if (valid) {
        uint modelOff      = ldU(scene, batchOff + 8u);
        uint instBufHandle = ldU(scene, batchOff + 40u);

        // ---- Load 64-byte instance record using 128-bit vector loads -----------------------
        uint4 r0, r1, r2;
        uint sc0u, sc1u, extraU;
        if (instBufHandle == 0u) {
            uint instInlineOff = ldU(scene, batchOff + 44u);
            if (instInlineOff == 0xffffffffu) {
                r0 = uint4(0u); r1 = uint4(0u); r2 = uint4(0u);
                sc0u = 0u; sc1u = 0u; extraU = 0u;
            } else {
                uint o = instInlineOff + (instIdx << 6u);
                r0 = ld4U(scene, o + 0u);
                r1 = ld4U(scene, o + 16u);
                r2 = ld4U(scene, o + 32u);
                sc0u = ldU(scene, o + 48u);
                sc1u = ldU(scene, o + 56u);
                extraU = ldU(scene, o + 60u);
            }
        } else {
            uint slot = instBufHandle & 0x07ffffffu;
            uint stride = ldRaw(_ab.sv255, min(slot, 2097151u) << 2u) & 0x3fffffffu;
            View instBuf = viewOf(_BUF(slot));
            uint o = instIdx * stride;
            r0 = ld4U(instBuf, o + 0u);
            r1 = ld4U(instBuf, o + 16u);
            r2 = ld4U(instBuf, o + 32u);
            sc0u = ldU(instBuf, o + 48u);
            sc1u = ldU(instBuf, o + 56u);
            extraU = ldU(instBuf, o + 60u);
        }

        float invMinScale = 1.0f / zmin(as_type<float>(sc0u), as_type<float>(sc1u));
        float3 tr = float3(as_type<float>(r0.w), as_type<float>(r1.w), as_type<float>(r2.w));
        float3 camPos = ld3F(scene, viewOff + 264u);

        // ---- Distance fade + early-out (lines 1245-1526 & 6014-6021) -----------------------
        float fade;
        if ((viewFlags & 8u) != 0u) {
            fade = 1.0f;
        } else {
            float4 fadeParams = ld4F(scene, modelOff + 88u);
            float3 dc = camPos - tr;
            float dist = sqrt(fma(dc.z, dc.z, fma(dc.y, dc.y, dc.x * dc.x)));
            float fadeStart = zmin(fadeParams.x, fadeParams.y - 1e-7f);
            if (!useStreaming) {
                uint bmOff = ldU(scene, batchOff + 52u);
                bool hasBit = false;
                if (bmOff != 0xffffffffu) {
                    uint w = ldU(scene, bmOff + ((instIdx >> 3u) & 0x1ffffffcu));
                    hasBit = ((w & (1u << (instIdx & 31u))) != 0u);
                }
                if (hasBit) {
                    float h = float(as_type<half>(ushort(extraU)));
                    float lo = fma(h, fadeParams.w, 0.0f);
                    float hi = zmax(fma(h, fadeParams.w, fadeParams.z), fma(h, fadeParams.w, 1e-7f));
                    if (dist > hi) {
                        fade = (dist >= fadeStart)
                                   ? sat(fma(-(dist - fadeStart), 1.0f / (fadeParams.y - fadeStart), 1.0f))
                                   : 1.0f;
                    } else {
                        fade = sat(mulz(dist - lo, 1.0f / (hi - lo)));
                    }
                } else {
                    fade = (dist >= fadeStart)
                               ? sat(fma(-(dist - fadeStart), 1.0f / (fadeParams.y - fadeStart), 1.0f))
                               : 1.0f;
                }
            } else {
                float effScale = 1.0f / zmax(1.0f, invMinScale);
                float adj = fma(dist, effScale, -fadeStart);
                fade = sat(fma(-adj, 1.0f / (fadeParams.y - fadeStart), 1.0f));
            }
        }

        // Pre-compute lodFade early when !useStreaming so dead instances skip ALL culling!
        float3 dcLod = camPos - tr;
        float distLod = sqrt(fma(dcLod.z, dcLod.z, fma(dcLod.x, dcLod.x, dcLod.y * dcLod.y)));
        float fadeRange = (((viewFlags >> 1u) & 1u) == 1u) ? ldF(scene, modelOff + 64u) : ldF(scene, modelOff + 60u);
        float invFadeRange = 1.0f / fadeRange;
        float entFadeDist = flagNoLod ? -1.0f : ldF(lodTbl, lodEntIdx * 76u + 56u);
        float lodFade = sat(mulz(-((fadeRange + distLod) - entFadeDist), invFadeRange) + 1.0f);
        bool lodAlive = (0.0f < lodFade);

        if ((0.0f < invMinScale) && (0.0f < fade) && (useStreaming || lodAlive)) {
            float3 ax = float3(as_type<float>(r0.x), as_type<float>(r0.y), as_type<float>(r0.z));
            float3 ay = float3(as_type<float>(r1.x), as_type<float>(r1.y), as_type<float>(r1.z));
            float3 az = float3(as_type<float>(r2.x), as_type<float>(r2.y), as_type<float>(r2.z));

            float4 mSph = ld4F(scene, modelOff + 8u);
            float3 mMin = ld3F(scene, modelOff + 24u);
            float3 mMax = ld3F(scene, modelOff + 36u);

            float3 sphCenter = float3(
                fma(mSph.z, az.x, fma(mSph.y, ay.x, mulz(mSph.x, ax.x))) + tr.x,
                fma(mSph.z, az.y, fma(mSph.y, ay.y, mulz(mSph.x, ax.y))) + tr.y,
                fma(mSph.z, az.z, fma(mSph.y, ay.z, mulz(mSph.x, ax.z))) + tr.z);

            float3 boxMid = (mMax + mMin) * 0.5f;
            float3 boxExt = (mMax - mMin) * 0.5f;
            float3 rotMid = float3(
                fma(boxMid.z, az.x, fma(boxMid.y, ay.x, mulz(ax.x, boxMid.x))),
                fma(boxMid.z, az.y, fma(boxMid.y, ay.y, mulz(ax.y, boxMid.x))),
                fma(boxMid.z, az.z, fma(boxMid.y, ay.z, mulz(ax.z, boxMid.x))));
            float3 rotExt = float3(
                fma(boxExt.z, fabs(az.x), fma(boxExt.y, fabs(ay.x), mulz(fabs(ax.x), boxExt.x))),
                fma(boxExt.z, fabs(az.y), fma(boxExt.y, fabs(ay.y), mulz(fabs(ax.y), boxExt.x))),
                fma(boxExt.z, fabs(az.z), fma(boxExt.y, fabs(ay.z), mulz(fabs(ax.z), boxExt.x))));

            float sphRadius  = mulz(mSph.w, invMinScale);
            uint extraPlanes = ldU(scene, viewOff + 884u);
            uint cullBits    = ldU(scene, viewOff + 888u);
            bool hasVolCull  = ((viewFlags & 4u) != 0u);
            bool vis = true;

            // ---- Sphere / AABB / Capsule interior cull (lines 2283-2778) -------------------
            if (hasVolCull) {
                float4 vSph = ld4F(scene, viewOff + 488u);
                float3 vOrg = vSph.xyz;
                float  vRad = vSph.w;
                if (!(vRad <= 0.0f)) {
                    float3 d = sphCenter - vOrg;
                    float dLen = sqrt(fma(d.z, d.z, fma(d.x, d.x, d.y * d.y)));
                    vis = !(dLen > (vRad + sphRadius));
                    if (vis && ((cullBits & 32768u) != 0u)) {
                        float3 boxC = float3(vOrg.x + (-tr.x - rotMid.x),
                                             vOrg.y + (-tr.y - rotMid.y),
                                             vOrg.z + (-tr.z - rotMid.z));
                        float3 q = float3(zmax0(fabs(boxC.x) - rotExt.x),
                                          zmax0(fabs(boxC.y) - rotExt.y),
                                          zmax0(fabs(boxC.z) - rotExt.z));
                        float qSq = fma(q.z, q.z, fma(q.x, q.x, q.y * q.y));
                        vis = (qSq <= (vRad * vRad));
                        if (vis) {
                            float innerFrac = ldF(scene, viewOff + 968u);
                            if (!(innerFrac >= 1.0f)) {
                                float ir = mulz(vRad, innerFrac);
                                bool gt = (qSq > (ir * ir));
                                vis = ((viewFlags & 512u) == 0u) ? !gt : gt;
                            }
                        }
                    }
                    if (vis) {
                        uint capFlag = ldU(scene, viewOff + 952u);
                        if (capFlag != 0u) {
                            float4 sp = ld4F(scene, viewOff + 952u);
                            float3 axis = ld3F(scene, viewOff + 940u);
                            float3 dt = tr - vOrg;
                            float along = fma(axis.z, dt.z, fma(axis.x, dt.x, mulz(axis.y, dt.y)));
                            float3 perp = float3(fma(-along, axis.x, dt.x),
                                                 fma(-along, axis.y, dt.y),
                                                 fma(-along, axis.z, dt.z));
                            float perpSq = fma(perp.z, perp.z, fma(perp.x, perp.x, perp.y * perp.y));
                            float invPerp = rsqrt(perpSq);
                            float step = zmin(sqrt(perpSq), sphRadius);
                            float3 p0 = float3(fma(step, -mulz(invPerp, perp.x), tr.x),
                                               fma(step, -mulz(invPerp, perp.y), tr.y),
                                               fma(step, -mulz(invPerp, perp.z), tr.z));
                            bool capOk = true;
                            if (0.0f >= evalSmoothCapsuleDelta(p0 - vOrg, axis, sp.x, sp.y, sp.z, sp.w)) {
                                float3 d1 = float3(fma(sphRadius, axis.x, -vOrg.x) + p0.x,
                                                   fma(sphRadius, axis.y, -vOrg.y) + p0.y,
                                                   fma(sphRadius, axis.z, -vOrg.z) + p0.z);
                                if (0.0f >= evalSmoothCapsuleDelta(d1, axis, sp.x, sp.y, sp.z, sp.w)) {
                                    float3 p2 = float3(p0.x - mulz(axis.x, sphRadius),
                                                       p0.y - mulz(axis.y, sphRadius),
                                                       p0.z - mulz(axis.z, sphRadius));
                                    capOk = (0.0f < evalSmoothCapsuleDelta(p2 - vOrg, axis, sp.x, sp.y, sp.z, sp.w));
                                }
                            }
                            vis = capOk;
                        }
                    }
                }
            }

            // ---- Frustum & Portal Plane Culling (lines 2784-3342) --------------------------
            if (vis) {
                float planeScale = ldF(scene, viewOff + 0u);
                uint mainPlanes  = ldU(scene, viewOff + 4u);
                bool doBox = (((cullBits >> 8u) & 1u) != 0u && !hasVolCull) ||
                             (hasVolCull && ((cullBits & 128u) != 0u));
                if (doBox) {
                    float3 bmin = (rotMid - rotExt) + tr;
                    float3 bmax = (rotMid + tr) + rotExt;
                    vis = cullBoxPlanes(scene, viewOff, planeScale, mainPlanes, extraPlanes, hasVolCull, bmin, bmax);
                }
                if (vis) {
                    vis = cullSpherePlanes(scene, viewOff, planeScale, mainPlanes, extraPlanes, hasVolCull, sphCenter, sphRadius);
                }
            }

            // ---- Deferred passCB + Primary HiZ Occlusion Cull (ONLY if vis && doHiz!) ------
            bool visBeforeHiz = vis;
            bool hizPass = true;
            bool doHiz = ((viewFlags & 32u) != 0u);
            float3 fullExt = rotExt + rotExt;
            float boxRadius = sqrt(fma(fullExt.z, fullExt.z, fma(fullExt.y, fullExt.y, fullExt.x * fullExt.x))) * 0.5f;
            View passCB = viewOf(_BUF((ud5 + 160u) >> 5u));

            if (vis && doHiz) {
                uint4 camCellRow = ld4U(passCB, 13u * 16u);
                float3 camOff = float3(as_type<float>(camCellRow.x), as_type<float>(camCellRow.y), as_type<float>(camCellRow.z));
                float cellX   = trunc(mulz(0.03125f, sphCenter.x));
                float cellY   = trunc(mulz(0.03125f, sphCenter.y));
                float3 relPos = float3(
                    fma(32.0f, cellX - float(sext16(camCellRow.w)),         fma(-32.0f, cellX, sphCenter.x - camOff.x)),
                    fma(32.0f, cellY - float(sext16(camCellRow.w >> 16u)),  fma(-32.0f, cellY, sphCenter.y - camOff.y)),
                    sphCenter.z - camOff.z);

                float3 vC0 = ld3F(passCB, 0u);
                float3 vC1 = ld3F(passCB, 16u);
                float3 vC2 = ld3F(passCB, 32u);
                float3 vC3 = ld3F(passCB, 48u);
                float3 viewPos = float3(
                    vC3.x + fma(vC2.x, relPos.z, fma(vC1.x, relPos.y, mulz(vC0.x, relPos.x))),
                    vC3.y + fma(vC2.y, relPos.z, fma(vC1.y, relPos.y, mulz(vC0.y, relPos.x))),
                    vC3.z + fma(vC2.z, relPos.z, fma(vC1.z, relPos.y, mulz(vC0.z, relPos.x))));
                float viewDistSq = fma(viewPos.z, viewPos.z, fma(viewPos.y, viewPos.y, viewPos.x * viewPos.x));
                bool camInside = !(sqrt(viewDistSq) >= boxRadius);

                bool hizRes = true;
                if (!camInside) {
                    float4 projC0 = ld4F(passCB, 4u * 16u);
                    float4 projC1 = ld4F(passCB, 5u * 16u);
                    float4 projC2 = ld4F(passCB, 6u * 16u);
                    float4 projC3 = ld4F(passCB, 7u * 16u);
                    float viewOrthoFlag = ldF(scene, viewOff + 280u);
                    bool keepZ = ((viewFlags & 64u) == 0u);
                    float pz2 = keepZ ? projC2.z : (-1.0f - projC2.z);
                    float pz3 = keepZ ? projC3.z : (-projC3.z);

                    float cw = projC3.w + fma(projC2.w, viewPos.z, fma(projC1.w, viewPos.y, mulz(projC0.w, viewPos.x)));
                    float cx = projC3.x + fma(projC2.x, viewPos.z, fma(projC1.x, viewPos.y, mulz(projC0.x, viewPos.x)));
                    float cy = projC3.y + fma(projC2.y, viewPos.z, fma(projC1.y, viewPos.y, mulz(projC0.y, viewPos.x)));
                    float invW = 1.0f / cw;
                    float ndcX = mulz(cx, invW);
                    float ndcY = mulz(cy, invW);

                    float rectZ, rectH, rectY0, rectX0, rectW;
                    if (viewOrthoFlag == 1.0f) {
                        float zBase;
                        if ((viewFlags & 1026u) != 1026u) {
                            zBase = fma(projC0.z, viewPos.x, fma(projC1.z, viewPos.y, fma(viewPos.z + boxRadius, pz2, pz3)));
                        } else {
                            float3 ldir = ld3F(passCB, 10u * 16u);
                            float3 sp = float3(fma(ldir.x, boxRadius, sphCenter.x),
                                               fma(ldir.y, boxRadius, sphCenter.y),
                                               fma(ldir.z, boxRadius, sphCenter.z));
                            zBase = fma(ldF(passCB, 22u * 16u + 8u), sp.x,
                                    fma(ldF(passCB, 23u * 16u + 8u), sp.y,
                                    fma(sp.z, ldF(passCB, 24u * 16u + 8u), ldF(passCB, 25u * 16u + 8u))));
                        }
                        rectW  = fma(projC0.x, boxRadius, projC0.w);
                        rectH  = fma(projC1.y, boxRadius, projC1.w);
                        rectX0 = fma(0.5f, ndcX, fma(rectW, -0.5f, 0.5f));
                        rectY0 = fma(-0.5f, ndcY, fma(rectH, -0.5f, 0.5f));
                        rectZ  = fma(ldF(scene, viewOff + 284u), pz2, zBase);
                    } else {
                        float invPy = 1.0f / projC1.y;
                        float invDist = rsqrt(viewDistSq);
                        float pxOverPy = mulz(projC0.x, invPy);
                        float denom = 1.0f / mulz(viewPos.z, -invPy);
                        float nearZ = fma(invDist, -mulz(viewPos.z, boxRadius), viewPos.z);
                        float nearY = fma(invDist, -mulz(viewPos.y, boxRadius), viewPos.y);
                        float nearX = fma(-mulz(viewPos.x, boxRadius), invDist, viewPos.x);
                        rectZ  = fma(projC0.z, nearX, fma(projC1.z, nearY, fma(nearZ, pz2, pz3)));
                        rectH  = mulz(boxRadius, denom);
                        rectW  = mulz(rectH, pxOverPy);
                        rectX0 = fma(0.5f, ndcX, fma(-mulz(0.5f, pxOverPy), rectH, 0.5f));
                        rectY0 = fma(-0.5f, ndcY, fma(rectH, -0.5f, 0.5f));
                    }

                    uint tex1Handle = ldU(scene, viewOff + 928u);
                    float invZ = 1.0f / mulz(viewOrthoFlag, zmax(1e-5f, rectZ));
                    if (tex1Handle == 0u) {
                        uint tex0Slot = ldU(scene, viewOff + 924u) & 0x07ffffffu;
                        float minD = hizMinDepth(_TEX(_T2fs, tex0Slot),
                                                 rectX0, rectY0, rectW + rectX0, rectH + rectY0,
                                                 rectW, rectH);
                        hizRes = (invZ >= minD);
                    } else {
                        uint tex1Slot = tex1Handle & 0x07ffffffu;
                        float minD = hizMinDepth(_TEX(_T2fs, tex1Slot),
                                                 rectX0, rectY0, rectW + rectX0, rectH + rectY0,
                                                 rectW, rectH);
                        View linBuf = viewOf(_BUF((ud4 + 512u) >> 5u));
                        float a = ldF(linBuf, 8u), b = ldF(linBuf, 12u), c = ldF(linBuf, 16u);
                        float num = fma(c, -invZ, a);
                        float linZ = mulz(num, 1.0f / (num - b));
                        hizRes = (linZ >= minD);
                    }
                }
                hizPass = ((cullBits & 1u) == 0u) ? hizRes : !hizRes;
                vis = ((viewFlags & 258u) == 258u) ? visBeforeHiz : hizPass;
            }

            // ---- Cascaded Shadow Path (lines 3840-6012) ------------------------------------
            bool singleView = ((viewFlags & 2u) == 0u);
            uint cVis0 = 1u, cVis1 = 1u, cVis2 = 1u, cVis3 = 1u;

            if (!singleView) {
                bool shadowVis = vis;
                if (vis && ((viewFlags & 128u) != 0u)) {
                    uint viewOff2 = ldU(scene, batchOff + 4u);
                    uint view2Flags = ldU(scene, viewOff2 + 276u);
                    if (int(view2Flags) > -1) {
                        float3 ldir = ld3F(passCB, 10u * 16u);
                        float invL = rsqrt(fma(ldir.z, ldir.z, fma(ldir.x, ldir.x, ldir.y * ldir.y)));
                        float3 rayD = float3(mulz(ldir.x, -invL), mulz(ldir.y, -invL), mulz(ldir.z, -invL));

                        float pScale2 = ldF(scene, viewOff2 + 0u);
                        uint pCount2  = min(ldU(scene, viewOff2 + 4u), 4096u);
                        uint pBase2   = viewOff2 + 8u;
                        float tEnter = -3.4028235e38f;
                        float tExit  =  3.4028235e38f;

                        for (uint i = 0u; i < pCount2; ++i) {
                            float4 p = ld4F(scene, pBase2 + (i << 4u));
                            float px = mulz(p.x, pScale2), py = mulz(p.y, pScale2), pz = mulz(p.z, pScale2);
                            float denom = fma(pz, rayD.z, fma(px, rayD.x, mulz(py, rayD.y)));
                            float dist0 = fma(pz, sphCenter.z, fma(p.w, pScale2, fma(px, sphCenter.x, mulz(py, sphCenter.y)))) + boxRadius;
                            if (0.0f < denom && 0.0f > dist0) {
                                tEnter = zmax(tEnter, mulz(-dist0, 1.0f / denom));
                            }
                        }
                        for (uint i = 0u; i < pCount2; ++i) {
                            float4 p = ld4F(scene, pBase2 + (i << 4u));
                            float px = mulz(p.x, pScale2), py = mulz(p.y, pScale2), pz = mulz(p.z, pScale2);
                            float denom = fma(pz, rayD.z, fma(px, rayD.x, mulz(py, rayD.y)));
                            float dist0 = fma(pz, sphCenter.z, fma(p.w, pScale2, fma(px, sphCenter.x, mulz(py, sphCenter.y)))) + boxRadius;
                            if (0.0f > denom && 0.0f < dist0) {
                                float t = mulz(-dist0, 1.0f / denom);
                                if (!(t < tEnter)) tExit = zmin(tExit, t);
                            }
                        }

                        uint rayRes = 0u, rayTested = 1u;
                        if (3.4028235e38f > tExit && tEnter < tExit && 0.0f < tExit) {
                            float3 rOff = float3(mulz(tExit, rayD.x), mulz(tExit, rayD.y), mulz(tExit, rayD.z));
                            float3 pStart = (0.0f < tEnter)
                                                ? float3(fma(tEnter, rayD.x, sphCenter.x),
                                                         fma(tEnter, rayD.y, sphCenter.y),
                                                         fma(tEnter, rayD.z, sphCenter.z))
                                                : sphCenter;
                            float3 cam2 = ld3F(scene, viewOff2 + 264u);
                            float3 vm0 = ld3F(scene, viewOff2 + 288u);
                            float3 vm1 = ld3F(scene, viewOff2 + 300u);
                            float3 vm2 = ld3F(scene, viewOff2 + 312u);
                            float3 ds0 = pStart - cam2;
                            float3 ds1 = (sphCenter - cam2) + rOff;
                            float vz0 = fma(vm2.z, ds0.z, fma(vm1.z, ds0.y, mulz(vm0.z, ds0.x)));
                            float vz1 = fma(vm2.z, ds1.z, fma(vm1.z, ds1.y, mulz(vm0.z, ds1.x)));
                            if (0.0f < vz0 || 0.0f < vz1) {
                                rayRes = 0u; rayTested = 0u;
                            } else {
                                float3 dc = cam2 - pStart;
                                float tc = clampNan(fma(dc.z, rayD.z, fma(dc.x, rayD.x, mulz(dc.y, rayD.y))), tExit);
                                float3 closest = float3(fma(-tc, rayD.x, dc.x),
                                                        fma(-tc, rayD.y, dc.y),
                                                        fma(-tc, rayD.z, dc.z));
                                float cDistSq = fma(closest.z, closest.z, fma(closest.x, closest.x, closest.y * closest.y));
                                if (cDistSq > (boxRadius * boxRadius)) {
                                    float3 vp0 = float3(fma(vm2.x, ds0.z, fma(vm1.x, ds0.y, mulz(vm0.x, ds0.x))),
                                                        fma(vm2.y, ds0.z, fma(vm1.y, ds0.y, mulz(vm0.y, ds0.x))),
                                                        vz0);
                                    float3 vp1 = float3(fma(vm2.x, ds1.z, fma(vm1.x, ds1.y, mulz(vm0.x, ds1.x))),
                                                        fma(vm2.y, ds1.z, fma(vm1.y, ds1.y, mulz(vm0.y, ds1.x))),
                                                        vz1);
                                    float v2Ortho = ldF(scene, viewOff2 + 280u);
                                    float4 sp0 = ld4F(scene, viewOff2 + 324u);
                                    float4 sp1 = ld4F(scene, viewOff2 + 340u);
                                    float4 sp2 = ld4F(scene, viewOff2 + 356u);
                                    float4 sp3 = ld4F(scene, viewOff2 + 372u);
                                    bool isOrtho2 = (v2Ortho == 1.0f);
                                    bool negZ2 = (((view2Flags >> 6u) & 1u) != 0u);
                                    RectZ rA = projectShadowSphere(vp0, boxRadius, sp0, sp1, sp2, sp3, isOrtho2, negZ2);
                                    RectZ rB = rA.ok ? projectShadowSphere(vp1, boxRadius, sp0, sp1, sp2, sp3, isOrtho2, negZ2)
                                                     : RectZ{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false};
                                    if (rA.ok && rB.ok) {
                                        float invZA = 1.0f / rA.z;
                                        float dInvZ = (1.0f / rB.z) - invZA;
                                        float dZ = rB.z - rA.z;
                                        float dX = rB.x0 - rA.x0, dY = rB.y0 - rA.y0;
                                        float dW = rB.w - rA.w,   dH = rB.h - rA.h;
                                        uint t0H = ldU(scene, viewOff2 + 924u);
                                        uint t1H = ldU(scene, viewOff2 + 928u);

                                        uint segVis = 1u;
                                        for (uint seg = 0u; seg < 4u; ++seg) {
                                            if (seg != 0u && segVis != 0u) break;
                                            if (t1H == 0u && t0H == 0u) continue;
                                            float u0 = 0.25f * float(seg);
                                            float u1 = 0.25f * float(seg + 1u);
                                            float z0 = !isOrtho2 ? (1.0f / fma(dInvZ, u0, invZA)) : fma(u0, dZ, rA.z);
                                            float z1 = !isOrtho2 ? (1.0f / fma(dInvZ, u1, invZA)) : fma(u1, dZ, rA.z);
                                            float zSeg = negZ2 ? zmin(z0, z1) : zmax(z0, z1);
                                            float sx0 = fma(u0, dX, rA.x0), sy0 = fma(u0, dY, rA.y0);
                                            float sw0 = fma(u0, dW, rA.w),  sh0 = fma(u0, dH, rA.h);
                                            float sx1 = fma(u1, dX, rA.x0), sy1 = fma(u1, dY, rA.y0);
                                            float sw1 = fma(u1, dW, rA.w),  sh1 = fma(u1, dH, rA.h);
                                            float mnX = zmin(sx0, sx1), mnY = zmin(sy0, sy1);
                                            float mxX = zmax(sw0 + sx0, sw1 + sx1);
                                            float mxY = zmax(sh0 + sy0, sh1 + sy1);

                                            float invSZ = 1.0f / mulz(v2Ortho, zmax(1e-5f, zSeg));
                                            float refD;
                                            uint tSlot;
                                            if (t1H == 0u) {
                                                refD = invSZ;
                                                tSlot = t0H & 0x07ffffffu;
                                            } else {
                                                View linBuf = viewOf(_BUF((ud4 + 512u) >> 5u));
                                                float lnum = fma(ldF(linBuf, 16u), -invSZ, ldF(linBuf, 8u));
                                                refD = mulz(lnum, 1.0f / (lnum - ldF(linBuf, 12u)));
                                                tSlot = t1H & 0x07ffffffu;
                                            }
                                            float minD = hizMinDepth(_TEX(_T2fs, tSlot), mnX, mnY, mxX, mxY, mxX - mnX, mxY - mnY);
                                            segVis = (refD >= minD) ? 1u : 0u;
                                        }
                                        rayRes = segVis;
                                        rayTested = 1u;
                                    } else {
                                        rayRes = 0u; rayTested = 0u;
                                    }
                                } else {
                                    rayRes = 0u; rayTested = 0u;
                                }
                            }
                        }
                        shadowVis = (rayTested != 0u) ? (rayRes != 0u) : true;
                    }
                }

                bool cascadeEnable = (((viewFlags >> 8u) & (cullBits >> 16u) & 1u) != 0u);
                bool runCascades = visBeforeHiz ? shadowVis : (shadowVis || cascadeEnable);
                uint cv0 = 0u, cv1 = 0u, cv2 = 0u, cv3 = 0u;

                if (runCascades) {
                    float3 ca0 = ld3F(scene, viewOff + 288u);
                    float3 ca1 = ld3F(scene, viewOff + 300u);
                    float3 ca2 = ld3F(scene, viewOff + 312u);
                    uint cascadeCount = min(ldU(scene, viewOff + 388u), 4096u);

                    float projExt0 = fma(fabs(ca0.z), rotExt.z, fma(fabs(ca0.y), rotExt.y, mulz(fabs(ca0.x), rotExt.x)));
                    float projExt1 = fma(fabs(ca1.z), rotExt.z, fma(fabs(ca1.y), rotExt.y, mulz(fabs(ca1.x), rotExt.x)));

                    uint inside0 = 0u, inside1 = 0u, inside2 = 0u;
                    if (cascadeCount != 0u) {
                        float3 wc = rotMid + tr;
                        float projC0 = fma(ca0.z, wc.z, fma(ca0.y, wc.y, mulz(ca0.x, wc.x)));
                        float projC1 = fma(ca1.z, wc.z, fma(ca1.y, wc.y, mulz(ca1.x, wc.x)));
                        float projC2 = fma(ca2.z, wc.z, fma(ca2.y, wc.y, mulz(ca2.x, wc.x)));
                        float negExt2 = fma(-fabs(ca2.z), rotExt.z, -fma(fabs(ca2.y), rotExt.y, mulz(fabs(ca2.x), rotExt.x)));
                        bool checkZ = (((cullBits >> 3u) & 1u) != 0u);

                        for (uint ci = 0u; ci < cascadeCount; ++ci) {
                            uint co = ci * 120u;
                            float4 cSph = ld4F(scene, viewOff + 488u + co);
                            float dx = fabs(cSph.x - projC0) - cSph.w;
                            float dy = fabs(cSph.y - projC1) - cSph.w;
                            uint hit = (projExt1 >= dy && projExt0 >= dx) ? 1u : 0u;
                            uint ins = ((-projExt1) >= dy && (-projExt0) >= dx) ? 1u : 0u;
                            if (checkZ && ins != 0u) {
                                float czr = ldF(scene, viewOff + 504u + co);
                                float cz  = ldF(scene, viewOff + 508u + co);
                                ins = ((fabs(cz - projC2) - czr) <= negExt2) ? 1u : 0u;
                            }
                            if (ci == 0u) { cv0 = hit; inside0 = ins; }
                            else if (ci == 1u) { cv1 = hit; inside1 = ins; }
                            else if (ci == 2u) { cv2 = hit; inside2 = ins; }
                            else if (ci == 3u) { cv3 = hit; }
                        }
                    }

                    if ((cullBits & 4u) != 0u) {
                        uint in01 = inside0 | inside1;
                        uint in012 = (in01 | inside2) & (cascadeEnable ? 0u : 1u);
                        if (inside0 != 0u) cv1 = 0u;
                        if (in01 != 0u)    cv2 = 0u;
                        if (in012 != 0u)   cv3 = 0u;
                    }

                    if (!visBeforeHiz && cascadeEnable && cv3 != 0u) {
                        uint4 camCellRow = ld4U(passCB, 13u * 16u);
                        float3 camOff = float3(as_type<float>(camCellRow.x), as_type<float>(camCellRow.y), as_type<float>(camCellRow.z));
                        float cellX = trunc(mulz(0.03125f, sphCenter.x));
                        float cellY = trunc(mulz(0.03125f, sphCenter.y));
                        float3 relPos = float3(
                            fma(32.0f, cellX - float(sext16(camCellRow.w)),        fma(-32.0f, cellX, sphCenter.x - camOff.x)),
                            fma(32.0f, cellY - float(sext16(camCellRow.w >> 16u)), fma(-32.0f, cellY, sphCenter.y - camOff.y)),
                            sphCenter.z - camOff.z);
                        float dSq = fma(relPos.y, relPos.y, fma(relPos.x, relPos.x, relPos.z * relPos.z));
                        float dLen = sqrt(dSq);
                        float ratio = mulz(sphRadius, rsqrt(dSq));
                        float aRatio = fabs(ratio);
                        bool gt1 = !(aRatio <= 1.0f);
                        float x = gt1 ? (1.0f / aRatio) : aRatio;
                        float x2 = x * x;
                        float poly = fma(fma(fma(fma(x2, 0.0208351f, -0.085133f), x2, 0.180141f), x2, -0.3302995f), x2, 0.999866f);
                        float ang = gt1 ? fma(-x, poly, 1.5707964f) : (x * poly);
                        if (!(0.0f <= ratio)) ang = -ang;
                        float deg = mulz(57.295776f, ang);
                        if (dLen == 0.0f) {
                            if (0.0f > sphRadius)  deg = -90.0f;
                            if (0.0f <= sphRadius) deg = 90.0f;
                        }
                        cv3 = (10.0f < deg) ? 1u : 0u;
                    }

                    if ((cullBits & 2u) != 0u) {
                        float area = mulz(projExt1, projExt0);
                        if (!(ldF(scene, viewOff + 932u) < area)) cv2 = 0u;
                        if (!(ldF(scene, viewOff + 936u) < area)) cv3 = 0u;
                    }

                    if ((cullBits & 16u) != 0u) {
                        uint nPlanes = (((cullBits >> 4u) & 2u) ^ 6u);
                        if (cv0 != 0u && !cullCascadePlanes(scene, viewOff + 392u, nPlanes, sphCenter, sphRadius)) cv0 = 0u;
                        if (cv1 != 0u && !cullCascadePlanes(scene, viewOff + 512u, nPlanes, sphCenter, sphRadius)) cv1 = 0u;
                        if (cv2 != 0u && !cullCascadePlanes(scene, viewOff + 632u, nPlanes, sphCenter, sphRadius)) cv2 = 0u;
                        if (cv3 != 0u && !cullCascadePlanes(scene, viewOff + 752u, nPlanes, sphCenter, sphRadius)) cv3 = 0u;
                    }
                }

                bool hizKeep = shadowVis && hizPass;
                cVis0 = (hizKeep && cv0 != 0u) ? 1u : 0u;
                cVis1 = (hizKeep && cv1 != 0u) ? 1u : 0u;
                cVis2 = (hizKeep && cv2 != 0u) ? 1u : 0u;
                bool c3Keep = (cv3 != 0u) && (((viewFlags & 256u) != 0u) || shadowVis);
                cVis3 = c3Keep ? 1u : 0u;
                vis = (hizKeep && (cv0 != 0u || cv1 != 0u || cv2 != 0u)) || c3Keep;
            }

            // ---- Streaming Mip Reduction & Wave-Coalesced Draw Emit ------------------------
            if (vis) {
                if (useStreaming) {
                    uint flags = lodAlive ? 19u : 3u;
                    float mR0 = ldF(scene, modelOff + 0u);
                    float mR1 = ldF(scene, modelOff + 4u);
                    float adjDist = zmax0((-mR0 - mR1) + distLod);
                    float sEff = zmax(1.0f, mulz(ldF(scene, viewOff + 876u), invMinScale));
                    float t0 = sat(mulz(fma(sEff, -(lodScaleVal - fadeRange), adjDist), invFadeRange));
                    float t1 = sat(mulz(-((fadeRange + adjDist) - entFadeDist), invFadeRange) + 1.0f);
                    if (lodAlive || (0.0f < mulz(t1, t0))) {
                        flags |= 4u;
                    }
                    myFlagsOr = flags;
                    if (((flags >> 4u) & 1u) == 1u) {
                        float invPy = 1.0f / ldF(passCB, 5u * 16u + 4u);
                        float ratio = mulz(mulz(invPy, adjDist + adjDist), 1.0f / (sphRadius + sphRadius));
                        float texRes = float(ldU(lodTbl, lodEntIdx * 76u + 68u));
                        float mipVal = mulz(mulz(texRes, 1.0f / ldF(viewOf(_BUF((ud4 + 288u) >> 5u)), 8u)), ratio);
                        myMinMip = uint(mulz(256.0f, zmax0(log2(mipVal))));
                    }
                }

                if (lodAlive) {
                    float fProd  = mulz(sat(zmax(lodFade, lodFade)), fade);
                    uint instIdx16 = instIdx & 0xffffu;
                    uint alphaByte = (0.0f <= fProd) ? ((uint(mulz(255.0f, fProd)) << 16u) & 0x00ff0000u) : 0x00ff0000u;
                    uint fadeByte  = uint(mulz(255.0f, fade)) << 24u;
                    uint packedInst = fadeByte | instIdx16 | alphaByte;

                    uint instOutBase = ldU(scene, batchOff + 28u);
                    if (instOutBase != 0xffffffffu) {
                        uint meshletStatOff = ldU(scene, modelOff + 136u);
                        uint submeshOffset  = ldU(scene, modelOff + 104u);
                        uint nonMeshBase    = ldU(scene, batchOff + 88u);
                        uint4 drawMeta      = ld4U(scene, batchOff + 68u); // batchDrawInfo, instDataBase, submeshDescB, submeshDescN
                        uint drawArgsBase   = ldU(scene, batchOff + 36u);

                        View outDrawBuf      = viewOf(_BUF((ud4 + 5920u) >> 5u));
                        View meshletCountBuf = viewOf(_BUF((ud5 + 32u) >> 5u));
                        View meshletJobBuf   = viewOf(_BUF((ud5 + 64u) >> 5u));
                        View meshletStatBuf  = viewOf(_BUF((ud5 + 96u) >> 5u));

                        if (singleView) {
                            uint sStart = ldU(scene, modelOff + 120u);
                            uint sEnd   = ldU(scene, modelOff + 124u);
                            if (sEnd > sStart) {
                                uint firstSub = sStart + submeshOffset;
                                uint slot0 = emitSubmesh(scene, outDrawBuf, meshletCountBuf, meshletJobBuf, meshletStatBuf,
                                                         _lane, firstSub, firstSub, drawArgsBase, drawMeta.z, drawMeta.w,
                                                         nonMeshBase, meshletStatOff, drawMeta.x, drawMeta.y,
                                                         instIdx16, 0u, true);
                                stU(outDrawBuf, instOutBase + (slot0 << 2u), packedInst);
                                for (uint s = sStart + 1u, it = 0u; s < sEnd && it < 4096u; ++s, ++it) {
                                    uint sub = s + submeshOffset;
                                    emitSubmesh(scene, outDrawBuf, meshletCountBuf, meshletJobBuf, meshletStatBuf,
                                                _lane, sub, sub, drawArgsBase, drawMeta.z, drawMeta.w,
                                                nonMeshBase, meshletStatOff, drawMeta.x, drawMeta.y,
                                                instIdx16, slot0, false);
                                }
                            }
                        } else {
                            uint sStartBase = ldU(scene, modelOff + 120u);
                            uint sEndBase   = ldU(scene, modelOff + 124u);
                            uint cascStride = ldU(scene, modelOff + 128u);
                            uint cMask[4] = { cVis0, cVis1, cVis2, cVis3 };
                            for (uint ci = 0u; ci < 4u; ++ci) {
                                if (cMask[ci] != 0u) {
                                    uint cOff = ci * cascStride;
                                    uint sStart = sStartBase + cOff;
                                    uint sEnd   = sEndBase + cOff;
                                    if (sEnd > sStart) {
                                        uint firstSub = sStart + submeshOffset;
                                        uint slot0 = emitSubmesh(scene, outDrawBuf, meshletCountBuf, meshletJobBuf, meshletStatBuf,
                                                                 _lane, firstSub, firstSub - cOff, drawArgsBase, drawMeta.z, drawMeta.w,
                                                                 nonMeshBase, meshletStatOff, drawMeta.x, drawMeta.y,
                                                                 instIdx16, 0u, true);
                                        stU(outDrawBuf, instOutBase + ((ci * instCount + slot0) << 2u), packedInst);
                                        for (uint s = sStart + 1u, it = 0u; s < sEnd && it < 4096u; ++s, ++it) {
                                            uint sub = s + submeshOffset;
                                            emitSubmesh(scene, outDrawBuf, meshletCountBuf, meshletJobBuf, meshletStatBuf,
                                                        _lane, sub, sub - cOff, drawArgsBase, drawMeta.z, drawMeta.w,
                                                        nonMeshBase, meshletStatOff, drawMeta.x, drawMeta.y,
                                                        instIdx16, slot0, false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Single-barrier streaming feedback reduction (replaces 6 barriers + TG atomics) ----
    if (commitStream) {
        uint sgOr  = simd_or(myFlagsOr);
        uint sgMin = simd_min(myMinMip);
        if (_lane == 0u) {
            tgFlagsOr[_sg] = sgOr;
            tgMinMip[_sg]  = sgMin;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (_flat == 0u && valid) {
            uint totalOr  = tgFlagsOr[0] | tgFlagsOr[1];
            uint totalMin = min(tgMinMip[0], tgMinMip[1]);
            uint fbIdx = ldU(lodTbl, lodEntIdx * 76u + 64u);
            View fbBuf = viewOf(_BUF((ud5 + 128u) >> 5u));
            uint fbOff = fbIdx * 8u;
            atomicOrC(fbBuf, fbOff, totalOr);
            atomicMinC(fbBuf, fbOff + 4u, totalMin);
        }
    }
}
