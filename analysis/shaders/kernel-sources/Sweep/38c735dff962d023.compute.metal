#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };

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
static inline float zmax0(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) == 0u) ? 0.0f : fmax(0.0f, x);
}
static inline float zmin0(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) == 0u) ? x : fmin(0.0f, x);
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
static inline bool is_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}
static inline float sgn_nz(float x) {
    return (x > 0.0f || x < 0.0f) ? as_type<float>((as_type<uint>(x) & 0x80000000u) | 0x3f800000u) : 0.0f;
}

typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;

struct _AB {
    uint ud[8];
};

struct Wave3 {
    float h, m, t;
};

struct WavePair {
    Wave3 w1;
    Wave3 w2;
};

static inline void hll_solve(float hL, float mL, float tL, float hR, float mR, float tR,
                             threadgroup float2 &outS, threadgroup WavePair &outW) {
    float hLp = zmax0(hL);
    float hRp = zmax0(hR);

    float invHL = 1.0f / hL;
    float invHR = 1.0f / hR;

    float uL = (hL >= 0.0f) ? mulz(mL, invHL) : 0.0f;
    float vL = (hL >= 0.0f) ? mulz(tL, invHL) : 0.0f;
    float uR = (hR >= 0.0f) ? mulz(mR, invHR) : 0.0f;
    float vR = (hR >= 0.0f) ? mulz(tR, invHR) : 0.0f;

    float sqHL = sqrt(hLp);
    float sqHR = sqrt(hRp);
    float cL = mulz(3.1304953f, sqHL);
    float cR = mulz(3.1304953f, sqHR);

    float invSumSq = 1.0f / (sqHR + sqHL);
    float uHat = mulz(fma(sqHR, uR, mulz(sqHL, uL)), invSumSq);
    float sqAvg = sqrt((hRp + hLp) * 0.5f);

    float lmHat = fma(-3.1304953f, sqAvg, uHat);
    float lpHat = fma( 3.1304953f, sqAvg, uHat);

    float sL = zmin(zmin(uL - cL, lmHat), zmin(cL + uL, lpHat));
    float sR = zmax(zmax(uR - cR, lmHat), zmax(cR + uR, lpHat));

    float hM, mM, tM;
    if (sR <= 0.0f) {
        hM = hR; mM = mR; tM = tR;
    } else if (sL > 0.0f) {
        hM = hL; mM = mL; tM = tL;
    } else {
        float invHLp = 1.0f / hLp;
        float invHRp = 1.0f / hRp;
        float fML = mulz(mulz(mL, mL), invHLp);
        float fMR = mulz(mulz(mR, mR), invHRp);
        float hL2 = mulz(hLp, hLp);
        float hR2 = mulz(hRp, hRp);
        float fTL = mulz(mulz(uL, hLp), vL);
        float fTR = mulz(mulz(uR, hRp), vR);

        float invDS = 1.0f / (sR - sL);
        float negSL = -0.0f - sL;

        float numH = fma(negSL, hL, fma(sR, hR, mL - mR));
        float numM = fma(negSL, mL, fma(sR, mR, fma(4.9f, hL2 - hR2, fML) - fMR));
        float numT = fma(negSL, tL, fma(sR, tR, fTL - fTR));

        hM = mulz(numH, invDS);
        mM = mulz(numM, invDS);
        tM = mulz(numT, invDS);
    }

    outS = float2(sL, sR);
    outW.w1 = Wave3{hM - hL, mM - mL, tM - tL};
    outW.w2 = Wave3{hR - hM, mR - mM, tR - tM};
}

static inline float superbee_phi(Wave3 w, Wave3 wUp) {
    float denom = fma(w.t, w.t, fma(w.h, w.h, mulz(w.m, w.m)));
    float numer = fma(w.t, wUp.t, fma(w.h, wUp.h, mulz(w.m, wUp.m)));
    float invDenom = 1.0f / denom;
    float r = mulz(numer, invDenom);
    float r2 = fma(numer, invDenom, r);
    return zmax0(zmax(zmin(1.0f, r2), zmin(2.0f, r)));
}

static inline float limiter_coef(float s, float dtdx) {
    float a = fabs(s);
    return mulz(fma(-0.0f - a, dtdx, 1.0f), a);
}

static inline uint read_flag(_T2fs texFlags, uint fx, uint fy, uint gridW, uint gridH) {
    if (int(fx | fy) >= 0 && int(fx) < int(gridW) && int(fy) < int(gridH)) {
        return as_type<uint>(texFlags.read(uint2(fx, fy), 0u).x);
    }
    return 0u;
}

static inline float4 apply_bc(float4 qC, float4 qPrev, float4 qNext,
                              uint flag, uint bitPos, uint bitNeg,
                              bool isEdge, float defH, uint flagNoZ, bool swapYZ) {
    if ((flag & (bitPos | bitNeg)) == 0u) return qC;

    float4 nb, opp;
    float sgn;
    if ((flag & bitPos) != 0u) {
        nb = qNext;
        opp = qPrev;
        sgn = 1.0f;
    } else {
        nb = qPrev;
        opp = qNext;
        sgn = -1.0f;
    }

    bool oppDry = !(opp.w > -1000.0f);
    if (!isEdge && !oppDry) return qC;

    float normM = swapYZ ? nb.z : nb.y;
    float tangM = swapYZ ? nb.y : nb.z;

    float tn = mulz(normM, sgn);
    float tt = mulz(tangM, sgn);
    float newN = mulz(zmin0(tn), sgn);
    float newT = mulz(tt, sgn);
    float newH = (flagNoZ == 0u) ? defH : (defH - nb.w);

    return swapYZ ? float4(newH, newT, newN, nb.w) : float4(newH, newN, newT, nb.w);
}

static inline float3 sweep_update(float3 qOld, // (h, hu, hv)
                                  threadgroup const float2 *sRow,
                                  threadgroup const WavePair *wRow,
                                  uint k, float dtdx, float drag, float defH,
                                  bool isYSweep) {
    // Cell i = k + 2 uses interfaces:
    //   im2 = k, im1 = k + 1, icur = k + 2, ip1 = k + 3
    float2 sL = sRow[k + 1u];
    float2 sR = sRow[k + 2u];
    WavePair wM1  = wRow[k + 1u];
    WavePair wCur = wRow[k + 2u];

    float outH = 0.0f, outHu = 0.0f, outHv = 0.0f;
    if (qOld.x >= 0.0f) {
        // Left interface (k + 1) Superbee flux
        Wave3 upL1 = (sL.x > 0.0f) ? wRow[k].w1 : wCur.w1;
        Wave3 upL2 = (sL.y > 0.0f) ? wRow[k].w2 : wCur.w2;
        float phiL1 = superbee_phi(wM1.w1, upL1);
        float phiL2 = superbee_phi(wM1.w2, upL2);
        float cL1 = limiter_coef(sL.x, dtdx);
        float cL2 = limiter_coef(sL.y, dtdx);

        float fLh = fma(mulz(wM1.w2.h, phiL2), cL2, mulz(mulz(wM1.w1.h, phiL1), cL1));
        float fLm = fma(mulz(wM1.w2.m, phiL2), cL2, mulz(mulz(wM1.w1.m, phiL1), cL1));
        float fLt = fma(mulz(wM1.w2.t, phiL2), cL2, mulz(mulz(wM1.w1.t, phiL1), cL1));

        // Right interface (k + 2) Superbee flux
        Wave3 upR1 = (0.0f >= sR.x) ? wRow[k + 3u].w1 : wM1.w1;
        Wave3 upR2 = (sR.y > 0.0f)  ? wM1.w2          : wRow[k + 3u].w2;
        float phiR1 = superbee_phi(wCur.w1, upR1);
        float phiR2 = superbee_phi(wCur.w2, upR2);
        float cR1 = limiter_coef(sR.x, dtdx);
        float cR2 = limiter_coef(sR.y, dtdx);

        float fRh = fma(mulz(wCur.w2.h, phiR2), cR2, mulz(mulz(wCur.w1.h, phiR1), cR1));
        float fRm = fma(mulz(wCur.w2.m, phiR2), cR2, mulz(mulz(wCur.w1.m, phiR1), cR1));
        float fRt = fma(mulz(wCur.w2.t, phiR2), cR2, mulz(mulz(wCur.w1.t, phiR1), cR1));

        // First-order fluctuations apdq[k+1] + amdq[k+2]
        float sL0p = zmax0(sL.x), sL1p = zmax0(sL.y);
        float apdqH = fma(sL1p, wM1.w2.h, mulz(sL0p, wM1.w1.h));
        float apdqM = fma(sL1p, wM1.w2.m, mulz(sL0p, wM1.w1.m));
        float apdqT = fma(sL1p, wM1.w2.t, mulz(sL0p, wM1.w1.t));

        float sR0n = zmin0(sR.x), sR1n = zmin0(sR.y);
        float amdqH = fma(sR1n, wCur.w2.h, mulz(sR0n, wCur.w1.h));
        float amdqM = fma(sR1n, wCur.w2.m, mulz(sR0n, wCur.w1.m));
        float amdqT = fma(sR1n, wCur.w2.t, mulz(sR0n, wCur.w1.t));

        float negDtdx = -0.0f - dtdx;
        float h1 = fma(apdqH + amdqH, negDtdx, qOld.x);

        if (!isYSweep) {
            float hu1 = fma(apdqM + amdqM, negDtdx, qOld.y);
            float hv1 = fma(negDtdx, apdqT + amdqT, qOld.z);
            outH  = fma(-0.0f - ((fRh - fLh) * 0.5f), dtdx, h1);
            outHu = fma(-0.0f - ((fRm - fLm) * 0.5f), dtdx, hu1);
            outHv = fma(-0.0f - ((fRt - fLt) * 0.5f), dtdx, hv1);
        } else {
            // Original Y-sweep uses (apdqT+amdqT) for hu and (apdqM+amdqM) for hv,
            // while second-order flux correction uses (fRm-fLm) for hu and (fRt-fLt) for hv.
            float hu1 = fma(apdqT + amdqT, negDtdx, qOld.y);
            float hv1 = fma(apdqM + amdqM, negDtdx, qOld.z);
            outH  = fma(-0.0f - ((fRh - fLh) * 0.5f), dtdx, h1);
            outHu = fma(-0.0f - ((fRm - fLm) * 0.5f), dtdx, hu1);
            outHv = fma(-0.0f - ((fRt - fLt) * 0.5f), dtdx, hv1);
        }
    }

    // Quadratic drag + NaN sanitization
    outH = zmax0(outH);
    float sgnHu = sgn_nz(outHu);
    float sgnHv = sgn_nz(outHv);
    outHu = fma(-0.0f - mulz(drag, mulz(outHu, outHu)), sgnHu, outHu);
    outHv = fma(-0.0f - mulz(drag, mulz(outHv, outHv)), sgnHv, outHv);

    if (is_nan(outH))  outH  = defH;
    if (is_nan(outHu)) outHu = 0.0f;
    if (is_nan(outHv)) outHv = 0.0f;

    return float3(outH, outHu, outHv);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    // 16,128 bytes total (< 16 KB vs 29,184 bytes in translated kernel -> 2x occupancy!)
    threadgroup float4   Q[20][20];
    threadgroup float2   tgS[16][19];
    threadgroup WavePair tgW[16][19];

    uint ud4 = _ab.ud[4];
    constant _Buf *bufTile  = _BUF(ud4 >> 5u);
    constant _Buf *bufParam = _BUF((ud4 + 192u) >> 5u);

    _T2fs texDt    = _TEX(_T2fs, (ud4 + 32u) >> 5u);
    _T2fs texFlags = _TEX(_T2fs, (ud4 + 64u) >> 5u);
    _T2fs texIn    = _TEX(_T2fs, (ud4 + 96u) >> 5u);
    _T2fw texOut   = _TEX(_T2fw, (ud4 + 128u) >> 5u);

    float dt = texDt.read(uint2(0u, 0u), 0u).x;

    uint tileX = _ldcu(bufTile, (_gid.x << 4u) + 0u);
    uint tileY = _ldcu(bufTile, (_gid.x << 4u) + 4u);
    uint tileBaseX = tileX << 4u;
    uint tileBaseY = tileY << 4u;

    uint  gridW   = _ldcu(bufParam, 1u * 16u + 0u);
    uint  gridH   = _ldcu(bufParam, 1u * 16u + 4u);
    float dx      = _ldcf(bufParam, 1u * 16u + 8u);
    float defH    = _ldcf(bufParam, 3u * 16u + 4u);
    float drag    = _ldcf(bufParam, 4u * 16u + 0u);
    uint  flagNoZ = _ldcu(bufParam, 6u * 16u + 8u);

    float dtdx = mulz(dt, 1.0f / dx);
    uint gridW1 = gridW - 1u;
    uint gridH1 = gridH - 1u;

    // Phase 0: Cooperatively load 20x20 state tile Q[x][y]
    {
        uint y0 = _flat / 20u;
        uint x0 = _flat - y0 * 20u;
        uint px0 = tileBaseX - 2u + x0;
        uint py0 = tileBaseY - 2u + y0;
        float4 v0 = (int(px0 | py0) >= 0 && int(px0) < int(gridW) && int(py0) < int(gridH))
                    ? texIn.read(uint2(px0, py0), 0u)
                    : float4(defH, 0.0f, 0.0f, -1000.0f);
        Q[x0][y0] = v0;

        uint idx1 = _flat + 256u;
        if (idx1 < 400u && (gridW * gridH) > idx1) {
            uint y1 = idx1 / 20u;
            uint x1 = idx1 - y1 * 20u;
            uint px1 = tileBaseX - 2u + x1;
            uint py1 = tileBaseY - 2u + y1;
            float4 v1 = (int(px1 | py1) >= 0 && int(px1) < int(gridW) && int(py1) < int(gridH))
                        ? texIn.read(uint2(px1, py1), 0u)
                        : float4(defH, 0.0f, 0.0f, -1000.0f);
            Q[x1][y1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: X-boundary conditions for x = 2..17, y = 0..19
    uint px = tileBaseX + _lid.x;
    uint py = tileBaseY + _lid.y;
    bool isLx = (px == 0u);
    bool isRx = (px == gridW1);

    uint xFlag0;
    {
        uint fy0 = py - 1u;
        uint rf0 = read_flag(texFlags, px, fy0, gridW, gridH);
        xFlag0 = rf0;
        if (isLx) xFlag0 |= 32u;
        else if (isRx) xFlag0 |= 64u;

        bool isEdge0 = isLx || isRx || (fy0 == 0u) || (fy0 == gridH1);
        float4 qL = Q[_lid.x + 1u][_lid.y];
        float4 qC = Q[_lid.x + 2u][_lid.y];
        float4 qR = Q[_lid.x + 3u][_lid.y];
        float4 qNew = apply_bc(qC, qL, qR, xFlag0, 32u, 64u, isEdge0, defH, flagNoZ, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Q[_lid.x + 2u][_lid.y] = qNew;
    }
    if (_lid.y < 4u) {
        uint y1 = _lid.y + 16u;
        uint fy1 = py + 15u;
        uint rf1 = read_flag(texFlags, px, fy1, gridW, gridH);
        uint xFlag1 = rf1;
        if (isLx) xFlag1 |= 32u;
        else if (isRx) xFlag1 |= 64u;

        bool isEdge1 = isLx || isRx || (fy1 == 0u) || (fy1 == gridH1);
        float4 qL = Q[_lid.x + 1u][y1];
        float4 qC = Q[_lid.x + 2u][y1];
        float4 qR = Q[_lid.x + 3u][y1];
        float4 qNew = apply_bc(qC, qL, qR, xFlag1, 32u, 64u, isEdge1, defH, flagNoZ, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Q[_lid.x + 2u][y1] = qNew;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2 + 3: X-sweep (only 16 interior rows -> 304 Riemann solves; simdgroup_barrier!)
    {
        uint row = _lid.y + 2u;
        float4 aL = Q[_lid.x][row];
        float4 aR = Q[_lid.x + 1u][row];
        hll_solve(aL.x, aL.y, aL.z, aR.x, aR.y, aR.z, tgS[_lid.y][_lid.x], tgW[_lid.y][_lid.x]);

        if (_lid.x < 3u) {
            uint ix1 = _lid.x + 16u;
            float4 bL = Q[ix1][row];
            float4 bR = Q[ix1 + 1u][row];
            hll_solve(bL.x, bL.y, bL.z, bR.x, bR.y, bR.z, tgS[_lid.y][ix1], tgW[_lid.y][ix1]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool skipX = isLx || isRx || (py == 0u) || (py == gridH1) || ((xFlag0 & 1u) == 0u);
        if (!skipX) {
            float4 qOld = Q[_lid.x + 2u][row];
            float3 qNew = sweep_update(qOld.xyz, tgS[_lid.y], tgW[_lid.y],
                                       _lid.x, dtdx, drag, defH, false);
            Q[_lid.x + 2u][row] = float4(qNew.x, qNew.y, qNew.z, qOld.w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4 + 5 + 6: Transposed thread mapping (col = _lid.y + 2, row = _lid.x + 2)
    {
        uint col = _lid.y + 2u;
        uint row = _lid.x + 2u;
        uint outPx = tileBaseX + _lid.y;
        uint outPy = tileBaseY + _lid.x;

        // Phase 4: Y-boundary conditions on Q[col][2..17]
        uint bcFx = outPx + 1u;
        uint bcRf = read_flag(texFlags, bcFx, outPy, gridW, gridH);
        bool bcIsL = (bcFx == 0u), bcIsR = (bcFx == gridW1);
        bool bcIsT = (outPy == 0u), bcIsB = (outPy == gridH1);
        uint yFlagBc = bcRf;
        if (bcIsT) yFlagBc |= 16u;
        else if (bcIsB) yFlagBc |= 8u;

        bool bcIsEdge = bcIsL || bcIsR || bcIsT || bcIsB;
        float4 qU = Q[col][row - 1u];
        float4 qC = Q[col][row];
        float4 qD = Q[col][row + 1u];
        float4 qAfterBc = apply_bc(qC, qU, qD, yFlagBc, 16u, 8u, bcIsEdge, defH, flagNoZ, true);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Q[col][row] = qAfterBc;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 5: Y-Riemann solve (normal = .z = hv, tangential = .y = hu)
        float4 aL = Q[col][_lid.x];
        float4 aR = Q[col][_lid.x + 1u];
        hll_solve(aL.x, aL.z, aL.y, aR.x, aR.z, aR.y, tgS[_lid.y][_lid.x], tgW[_lid.y][_lid.x]);

        if (_lid.x < 3u) {
            uint iy1 = _lid.x + 16u;
            float4 bL = Q[col][iy1];
            float4 bR = Q[col][iy1 + 1u];
            hll_solve(bL.x, bL.z, bL.y, bR.x, bR.z, bR.y, tgS[_lid.y][iy1], tgW[_lid.y][iy1]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 6: Y-update (active flag is bit 0 of texFlags at (outPx - 1, outPy))
        uint actRf = read_flag(texFlags, outPx - 1u, outPy, gridW, gridH);
        bool skipY = (outPx == 0u) || (outPx == gridW1) || bcIsT || bcIsB || ((actRf & 1u) == 0u);
        float3 qFinal = qAfterBc.xyz;
        if (!skipY) {
            qFinal = sweep_update(qAfterBc.xyz, tgS[_lid.y], tgW[_lid.y],
                                  _lid.x, dtdx, drag, defH, true);
        }

        texOut.write(float4(qFinal.x, qFinal.y, qFinal.z, qAfterBc.w), uint2(outPx, outPy));
    }
}
