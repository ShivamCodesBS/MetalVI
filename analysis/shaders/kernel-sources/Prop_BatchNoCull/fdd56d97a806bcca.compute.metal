#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };

#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))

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

static inline float _zmin(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    uint u = ua | ub;
    return ((u & 0x7fffffffu) == 0u) ? as_type<float>(u) : fmin(a, b);
}

static inline float _fadeOut(float dist, float fadeStart, float fadeEnd) {
    float lo = fmin(fadeStart, -1e-7f + fadeEnd);
    if (dist >= lo) {
        float inv = 1.0f / (fadeEnd - lo);
        return fmin(fmax(fma(-(dist - lo), inv, 1.0f), 0.0f), 1.0f);
    }
    return 1.0f;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];
    uint ud6 = _ab.ud[6];

    constant _Buf *batchTbl = _BUF(ud5 >> 5u);
    constant _Buf *scene    = _BUF((ud4 + 2752u) >> 5u);

    uint tid = ((_sg << 5u) + _lane) & 63u;
    uint batchOff  = _ld(batchTbl, _gid.x << 2u);
    uint firstInst = _ld(scene, batchOff + 60u);
    uint instCount = _ld(scene, batchOff + 64u);
    uint localIdx  = (ud6 + (_gid.x << 6u) + tid) - firstInst;
    bool active    = (localIdx < instCount);
    if (!simd_any(active)) return;

    // Group-uniform batch / view / model headers
    uint viewOff   = _ld(scene, batchOff);
    uint modelOff  = _ld(scene, batchOff + 8u);
    uint extSlot   = _ld(scene, batchOff + 40u);
    float camX     = _ldf(scene, viewOff + 264u);
    float camY     = _ldf(scene, viewOff + 268u);
    float camZ     = _ldf(scene, viewOff + 272u);
    uint viewFlags = _ld(scene, viewOff + 276u);

    uint px = 0u, py = 0u, pz = 0u, s0 = 0u, s1 = 0u, w60 = 0u;
    if (extSlot == 0u) {
        uint inlineBase = _ld(scene, batchOff + 44u);
        if (inlineBase != 0xffffffffu && active) {
            uint off = (localIdx << 6u) + inlineBase;
            px  = _ld(scene, off + 12u);
            py  = _ld(scene, off + 28u);
            pz  = _ld(scene, off + 44u);
            s0  = _ld(scene, off + 48u);
            s1  = _ld(scene, off + 56u);
            w60 = _ld(scene, off + 60u);
        }
    } else if (active) {
        uint slot = extSlot & 0x07ffffffu;
        uint stride = (*reinterpret_cast<device uint *>(_ab.sv255 + (min(slot, 2097151u) << 2u))) & 0x3fffffffu;
        constant _Buf *extBuf = _BUF(slot);
        uint off = localIdx * stride;
        px  = _ld(extBuf, off + 12u);
        py  = _ld(extBuf, off + 28u);
        pz  = _ld(extBuf, off + 44u);
        s0  = _ld(extBuf, off + 48u);
        s1  = _ld(extBuf, off + 56u);
        w60 = _ld(extBuf, off + 60u);
    }

    // Keep exact _zmin so 1.0f / (-0.0f) = -inf (culled) vs 1.0f / (+0.0f) = +inf (kept)
    float minScale = _zmin(as_type<float>(s0), as_type<float>(s1));
    bool live = active && (0.0f < (1.0f / minScale));
    if (!simd_any(live)) return;

    float dx = camX - as_type<float>(px);
    float dy = camY - as_type<float>(py);
    float dz = camZ - as_type<float>(pz);
    float dist = sqrt(fma(dz, dz, fma(dy, dy, dx * dx)));

    float fade = 1.0f;
    if ((viewFlags & 8u) == 0u) {
        uint fadeMaskBase = _ld(scene, batchOff + 52u);
        float fadeStart   = _ldf(scene, modelOff + 88u);
        float fadeEnd     = _ldf(scene, modelOff + 92u);
        float fadeInRange = _ldf(scene, modelOff + 96u);
        float fadeInScale = _ldf(scene, modelOff + 100u);

        if (live) {
            bool hasFadeIn = false;
            if (fadeMaskBase != 0xffffffffu) {
                uint wordOff = fadeMaskBase + ((localIdx >> 3u) & 0x1ffffffcu);
                hasFadeIn = ((_ld(scene, wordOff) & (1u << (localIdx & 31u))) != 0u);
            }
            if (!hasFadeIn) {
                fade = _fadeOut(dist, fadeStart, fadeEnd);
            } else {
                float h = float(as_type<half>(ushort(w60)));
                float fi0 = fma(h, fadeInScale, 0.0f);
                float fiMax = fmax(fma(h, fadeInScale, fadeInRange), fma(h, fadeInScale, 1e-7f));
                if (dist > fiMax) {
                    fade = _fadeOut(dist, fadeStart, fadeEnd);
                } else {
                    fade = fmin(fmax(_mulz(dist - fi0, 1.0f / (fiMax - fi0)), 0.0f), 1.0f);
                }
            }
            live = (0.0f < fade);
        }
        if (!simd_any(live)) return;
    }

    float lodDist0  = _ldf(scene, modelOff + 72u);
    float lodDist1  = _ldf(scene, modelOff + 76u);
    float lodDist2  = _ldf(scene, modelOff + 80u);
    float lodDist3  = _ldf(scene, modelOff + 84u);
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
            if (lodDist0 >= 0.0f && lodDist0 > dist) {
                lod = 0u;
                float rem = lodDist0 - dist;
                if (rem < c0) cross = _mulz(rem, 1.0f / c0);
            } else {
                uint cur = 1u;
                float dCur = 0.0f;
                bool found = false;
                while (cur < maxLod) {
                    dCur = (cur == 3u) ? lodDist3 : (cur == 2u) ? lodDist2 : lodDist1;
                    if (dCur >= 0.0f && dCur > dist) { found = true; break; }
                    cur++;
                }
                if (found) {
                    lod = cur;
                    float rem = dCur - dist;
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

    uint localIdx16   = localIdx & 0xffffu;
    uint instBaseWord = (uint(255.0f * fade) << 24u) | localIdx16;

    float f2 = fmin(fmax(fade + fade, 0.0f), 1.0f);
    float c2 = fmin(fmax(primaryCross + primaryCross, 0.0f), 1.0f);
    float a0 = f2 * c2;
    uint packed0 = instBaseWord | ((0.0f <= a0) ? ((uint(255.0f * a0) << 16u) & 0x00ff0000u) : 0x00ff0000u);

    float nc2 = fmin(fmax((1.0f - primaryCross) * 2.0f, 0.0f), 1.0f);
    float a1  = nc2 * fade;
    uint packed1 = instBaseWord | ((0.0f <= a1) ? ((uint(255.0f * a1) << 16u) & 0x00ff0000u) : 0x00ff0000u);

    // Group-uniform emit headers
    constant _Buf *rwOut      = _BUF((ud4 + 5920u) >> 5u);
    constant _Buf *meshCntBuf = _BUF((ud5 + 32u) >> 5u);
    constant _Buf *meshOutBuf = _BUF((ud5 + 64u) >> 5u);
    constant _Buf *drawCntBuf = _BUF((ud5 + 96u) >> 5u);

    uint drawIndirectBase = _ld(scene, batchOff + 36u);
    uint meshHeader       = _ld(scene, batchOff + 68u);
    uint xformBase        = _ld(scene, batchOff + 72u);
    uint drawDescBase     = _ld(scene, batchOff + 76u);
    uint numDrawDescs     = _ld(scene, batchOff + 80u);
    uint fallbackBase     = _ld(scene, batchOff + 88u);
    uint baseDrawIdx      = _ld(scene, modelOff + 104u);
    uint passDrawStride   = _ld(scene, modelOff + 128u);
    uint globalDrawOffset = _ld(scene, modelOff + 136u);
    uint passCount        = ((viewFlags & 2u) == 0u) ? 1u : 4u;

    uint instRef     = (int(meshHeader) > -1) ? (((localIdx16 << 6u) + xformBase) >> 4u) : localIdx16;
    uint meshHdrBits = ((meshHeader >> 10u) & 0x00200000u) | (meshHeader & 0x7fffffffu);
    uint meshOutWords = uint(meshOutBuf->meta) >> 2u;

    // Unified single-site emission for primary (stage 0) and crossfade (stage 1)
    uint numStages = simd_any(hasCross) ? 2u : 1u;
    for (uint stage = 0u; stage < numStages; ++stage) {
        bool stActive = (stage == 0u) ? live : hasCross;
        uint stLod    = (stage == 0u) ? lod : (lod + 1u);
        uint stPacked = (stage == 0u) ? packed0 : packed1;

        uint waveLods = simd_or(stActive ? (1u << stLod) : 0u);
        while (waveLods != 0u) {
            uint tLod = ctz(waveLods);
            waveLods &= waveLods - 1u;

            uint instListBase = _ld(scene, batchOff + 12u + (tLod << 2u));
            if (instListBase == 0xffffffffu) continue;

            uint drawStart = (tLod == 0u) ? 0u : _ld(scene, modelOff + 104u + (tLod << 2u));
            uint drawEnd   = _ld(scene, modelOff + 108u + (tLod << 2u));

            bool laneInLod  = stActive && (stLod == tLod);
            uint activeMask = uint(ulong(simd_ballot(laneInLod)));
            uint activeCnt  = popcount(activeMask);
            uint laneRank   = popcount(activeMask & ((1u << _lane) - 1u));
            bool isFirst    = laneInLod && (laneRank == 0u);

            for (uint pass = 0u; pass < passCount; ++pass) {
                uint passOff = pass * passDrawStride;
                uint pStart  = drawStart + passOff;
                uint pEnd    = drawEnd + passOff;
                if (pEnd <= pStart) continue;

                uint slot0 = 0u;
                uint jEnd = uint(min(ulong(pEnd), ulong(pStart) + 4097ul));
                for (uint j = pStart; j < jEnd; ++j) {
                    uint drawIdx      = j + baseDrawIdx;
                    uint localDrawIdx = drawIdx - passOff;
                    uint indirectOff  = drawIndirectBase + 4u + drawIdx * 20u;

                    if (j == pStart) {
                        if (laneInLod) {
                            slot0 = _add(rwOut, indirectOff, 1u);
                            _st(rwOut, instListBase + ((pass * instCount + slot0) << 2u), stPacked);
                        }
                    } else if (isFirst) {
                        _add(rwOut, indirectOff, activeCnt);
                    }

                    if (localDrawIdx < numDrawDescs) {
                        uint descOff = drawDescBase + localDrawIdx * 12u;
                        uint d0 = _ld(scene, descOff);
                        uint d1 = _ld(scene, descOff + 4u);
                        uint d2 = _ld(scene, descOff + 8u);
                        uint meshCnt = d1 & 0x00ffffffu;

                        if (d0 == 0u) {
                            if (isFirst) {
                                _add(rwOut, fallbackBase + (drawIdx << 4u), meshCnt * activeCnt);
                            }
                        } else {
                            uint gDraw = drawIdx + globalDrawOffset;
                            uint waveBase = 0u;
                            if (isFirst) {
                                if (meshCnt != 0u) {
                                    waveBase = _add(meshCntBuf, 0u, meshCnt * activeCnt);
                                }
                                _add(drawCntBuf, gDraw * 4u, d2 * activeCnt);
                            }
                            if (meshCnt != 0u) {
                                waveBase = simd_shuffle(waveBase, ushort(ctz(activeMask)));
                                if (laneInLod) {
                                    uint w0 = (d2 & 0x80000000u) | d0 | ((d1 >> 24u) << 21u);
                                    uint w1 = meshHdrBits | (gDraw << 22u);
                                    uint w2 = ((gDraw << 14u) & 0xff000000u) | instRef;
                                    uint baseW3 = slot0 << 16u;
                                    uint outBase = waveBase + laneRank * meshCnt;
                                    uint mCap = min(meshCnt, 4096u);
                                    ulong endWord = (ulong(outBase) + ulong(mCap)) * 4ul;
                                    if (endWord <= ulong(meshOutWords) && (ulong(outBase) + ulong(mCap)) <= 0x10000000ul) {
                                        device uint4 *dst = reinterpret_cast<device uint4 *>(meshOutBuf->p) + outBase;
                                        for (uint m = 0u; m < mCap; ++m) {
                                            dst[m] = uint4(w0, w1, w2, (m << 6u) | baseW3);
                                        }
                                    } else {
                                        for (uint m = 0u; m < mCap; ++m) {
                                            uint bo = (outBase + m) * 16u;
                                            _st(meshOutBuf, bo,       w0);
                                            _st(meshOutBuf, bo + 4u,  w1);
                                            _st(meshOutBuf, bo + 8u,  w2);
                                            _st(meshOutBuf, bo + 12u, (m << 6u) | baseW3);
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
}
