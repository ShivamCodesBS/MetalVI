#include <metal_stdlib>
using namespace metal;
struct _U4 { uint x, y, z, w; };
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
static inline _U4 _u4(uint4 u) { return _U4{u.x, u.y, u.z, u.w}; }
static inline _U4 _f4(float4 f) { return _u4(as_type<uint4>(f)); }
static inline uint _ld(device uchar *p, uint o) { return *reinterpret_cast<device uint *>(p + (o & ~3u)); }
static inline void _st(device uchar *p, uint o, uint v) { *reinterpret_cast<device uint *>(p + (o & ~3u)) = v; }
// A checked access never branches (a branch a lane in a loop costs the whole wave): past
// the view's end a load reads through the null address and a store goes to address 1024,
// as the converter's checked accesses do (read off its AIR; both are harmless on Apple GPUs).
static inline uint _ldc(device uchar *p, ulong len, uint o) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline void _stc(device uchar *p, ulong len, uint o, uint v) { uint i = o >> 2; device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul); *q = v; }
static inline uint _cas(device atomic_uint *a, uint expected, uint desired) {
    uint old = expected;
    while (!atomic_compare_exchange_weak_explicit(a, &old, desired, memory_order_relaxed, memory_order_relaxed) && old == expected) {}
    return old;
}
static inline uint _fbl(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }
static inline uint _fbh(uint x) { return x == 0u ? 0xffffffffu : clz(x); }
static inline uint _fbs(uint x) { uint y = int(x) < 0 ? ~x : x; return y == 0u ? 0xffffffffu : clz(y); }
static inline uint _dot4s(uint acc, uint a, uint b) { int4 p = int4(as_type<char4>(a)) * int4(as_type<char4>(b)); return acc + uint(p.x + p.y + p.z + p.w); }
static inline uint _dot4u(uint acc, uint a, uint b) { uint4 p = uint4(as_type<uchar4>(a)) * uint4(as_type<uchar4>(b)); return acc + p.x + p.y + p.z + p.w; }
typedef texture2d<float, access::sample> _T2fs;
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};
constant uint _g0[54] = {1u, 1u, 4294967295u, 1u, 4294967295u, 4294967295u, 1u, 4294967295u, 3212902400u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u};
[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint v0;
    uint v1;
    uint v13;
    uint v33;
    uint v36;
    uint v39;
    uint v43;
    uint v62;
    uint v91;
    uint v96;
    float v116;
    float v118;
    float v124;
    float v139;
    float v142;
    uint v145;
    uint v175;
    float v194;
    float v207;
    float v220;
    float v233;
    float v246;
    uint v247;
    uint v284;
    uint v299;
    bool v301;
    uint v315;
    uint v316;
    uint v317;
    uint v331;
    uint v332;
    uint v333;
    uint v339;
    uint v341;
    uint v345;
    uint v359;
    uint v360;
    uint v362;
    uint v364;
    uint v365;
    uint v366;
    uint v369;
    float v378;
    bool v380;
    bool v381;
    bool v382;
    bool v383;
    uint v384;
    uint v385;
    uint v386;
    uint v387;
    uint v388;
    uint v391;
    uint v400;
    bool v448;
    float v502;
    float v515;
    float v528;
    float v541;
    float v554;
    uint v555;
    uint v592;
    uint v607;
    uint v621;
    uint v622;
    uint v623;
    uint v637;
    uint v638;
    uint v639;
    uint v735;
    float v747;
    float v760;
    uint v765;
    float v777;
    uint v786;
    float v798;
    uint v799;
    float v811;
    uint v845;
    uint v847;
    uint v861;
    uint v875;
    uint v876;
    uint v877;
    uint v891;
    uint v892;
    uint v893;
    float v904;
    uint v924;
    uint v926;
    uint v927;
    uint v928;
    uint v931;
    uint v939;
    uint v2 = _gid.x;
    uint v3 = _gid.y;
    uint v4 = _gid.z;
    uint v5 = _lid.x;
    uint v6 = _lid.y;
    uint v7 = _lid.z;
    _U4 v10 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    uint v11 = v10.y;
    v13 = uint(v11 >> 5u);
    uint v32 = uint(v4 << 2u);
    v33 = uint(v32 + v7);
    uint v35 = uint(v2 << 2u);
    v36 = uint(v35 + v5);
    uint v38 = uint(v3 << 2u);
    v39 = uint(v38 + v6);
    uint v41 = v10.x;
    uint v42 = uint(v41 + 2176u);
    v43 = uint(v42 >> 5u);
    uint v61 = uint(v41 + 1888u);
    v62 = uint(v61 >> 5u);
    float v80 = float(v33);
    float v82 = float(v36);
    float v84 = float(v39);
    float v87 = (0.5f + v80);
    float v90 = (0.5f + v82);
    v91 = as_type<uint>(v90);
    float v93 = (0.5f + v84);
    uint v95 = uint(v41 + 3232u);
    v96 = uint(v95 >> 5u);
    constant _Buf *_b1 = _BUF(v96);
    _U4 v99 = _U4{_ld(_b1->p, 142u * 16u), _ld(_b1->p, 142u * 16u + 4u), _ld(_b1->p, 142u * 16u + 8u), _ld(_b1->p, 142u * 16u + 12u)};
    uint v100 = v99.y;
    uint v101 = v99.z;
    uint v102 = v99.w;
    constant _Buf *_b2 = _BUF(v96);
    _U4 v105 = _U4{_ld(_b2->p, 177u * 16u), _ld(_b2->p, 177u * 16u + 4u), _ld(_b2->p, 177u * 16u + 8u), _ld(_b2->p, 177u * 16u + 12u)};
    uint v106 = v105.z;
    uint v107 = v105.w;
    float v108 = float(v102);
    float v110 = float(v100);
    float v112 = float(v101);
    float v114 = (1.0f / v108);
    v116 = (1.0f / v110);
    v118 = (1.0f / v112);
    float v120 = (v87 * v114);
    bool v121 = (v87 == 0.0f);
    bool v122 = (v114 == 0.0f);
    bool v123 = (v121 || v122);
    v124 = (v123 ? 0.0f : v120);
    float v126 = (v90 * v116);
    bool v127 = (v90 == 0.0f);
    bool v128 = (v116 == 0.0f);
    bool v129 = (v127 || v128);
    float v130 = (v129 ? 0.0f : v126);
    float v132 = (v93 * v118);
    bool v133 = (v93 == 0.0f);
    bool v134 = (v118 == 0.0f);
    bool v135 = (v133 || v134);
    float v136 = (v135 ? 0.0f : v132);
    float v138 = as_type<float>(v106);
    v139 = fma(v138, v124, v130);
    float v141 = as_type<float>(v107);
    v142 = fma(v141, v124, v136);
    uint v144 = uint(v41 + 1984u);
    v145 = uint(v144 >> 5u);
    _U4 v167 = _f4(_TEX(_T2fs, v43).sample(_ab.ss[0].s, float2(v139, v142), level(0.0f)));
    float v168 = as_type<float>(v167.x);
    uint v169 = as_type<uint>(v168);
    float v170 = as_type<float>(v167.y);
    uint v171 = as_type<uint>(v170);
    float v172 = as_type<float>(v167.z);
    uint v173 = as_type<uint>(v172);
    float v174 = as_type<float>(v167.w);
    v175 = as_type<uint>(v174);
    _U4 v180 = _f4(_TEX(_T2fs, v62).sample(_ab.ss[0].s, float2(v139, v142), level(0.0f)));
    float v181 = as_type<float>(v180.x);
    uint v182 = as_type<uint>(v181);
    float v185 = fmax(v168, v168);
    uint v189 = uint(v169 & 2147483647u);
    bool v190 = (v189 == 0u);
    float v193 = (v190 ? v168 : v185);
    v194 = fmin(fmax(v193, 0.0f), 1.0f);
    float v198 = fmax(v170, v170);
    uint v202 = uint(v171 & 2147483647u);
    bool v203 = (v202 == 0u);
    float v206 = (v203 ? v170 : v198);
    v207 = fmin(fmax(v206, 0.0f), 1.0f);
    float v211 = fmax(v181, v181);
    uint v215 = uint(v182 & 2147483647u);
    bool v216 = (v215 == 0u);
    float v219 = (v216 ? v181 : v211);
    v220 = fmin(fmax(v219, 0.0f), 1.0f);
    float v224 = fmax(v172, v172);
    uint v228 = uint(v173 & 2147483647u);
    bool v229 = (v228 == 0u);
    float v232 = (v229 ? v172 : v224);
    v233 = fmin(fmax(v232, 0.0f), 1.0f);
    float v237 = fmax(v174, v174);
    uint v241 = uint(v175 & 2147483647u);
    bool v242 = (v241 == 0u);
    float v245 = (v242 ? v174 : v237);
    v246 = fmin(fmax(v245, 0.0f), 1.0f);
    v247 = as_type<uint>(v246);
    bool v249 = (0.0f < v194);
    bool v251 = (0.0f < v207);
    bool v252 = (v251 != true);
    bool v253 = (v249 ? false : v252);
    if (v253) {
        v284 = 0u;
    } else {
        _U4 v262 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v194, v124), level(0.0f)));
        float v263 = as_type<float>(v262.x);
        uint v264 = as_type<uint>(v263);
        _U4 v269 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v207, v124), level(0.0f)));
        float v270 = as_type<float>(v269.y);
        uint v271 = as_type<uint>(v270);
        float v274 = fmax(v263, v270);
        uint v277 = uint(v264 | v271);
        uint v278 = uint(v277 & 2147483647u);
        bool v279 = (v278 == 0u);
        uint v280 = uint(v264 & v271);
        float v281 = as_type<float>(v280);
        float v282 = (v279 ? v281 : v274);
        uint v283 = as_type<uint>(v282);
        v284 = v283;
    }
    bool v287 = (0.0f < v233);
    if (v287) {
        _U4 v296 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v233, v124), level(0.0f)));
        float v297 = as_type<float>(v296.z);
        uint v298 = as_type<uint>(v297);
        v299 = v298;
    } else {
        v299 = 0u;
    }
    v301 = (0.5f > v124);
    if (v301) {
        bool v303 = (0.0f < v246);
        if (v303) {
            _U4 v312 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v246, v124), level(0.0f)));
            float v313 = as_type<float>(v312.w);
            uint v314 = as_type<uint>(v313);
            v315 = v314;
        } else {
            v315 = 0u;
        }
        v316 = v315;
        v317 = 0u;
    } else {
        v316 = v91;
        v317 = v247;
    }
    if (v301) {
        v332 = v316;
        v333 = v317;
    } else {
        bool v319 = (0.0f < v220);
        if (v319) {
            _U4 v328 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v220, v124), level(0.0f)));
            float v329 = as_type<float>(v328.w);
            uint v330 = as_type<uint>(v329);
            v331 = v330;
        } else {
            v331 = 0u;
        }
        v332 = 0u;
        v333 = v331;
    }
    constant _Buf *_b3 = _BUF(v96);
    _U4 v338 = _U4{_ld(_b3->p, 195u * 16u), _ld(_b3->p, 195u * 16u + 4u), _ld(_b3->p, 195u * 16u + 8u), _ld(_b3->p, 195u * 16u + 12u)};
    v339 = v338.y;
    constant _Buf *_b4 = _BUF(v96);
    _U4 v340 = _U4{_ld(_b4->p, 202u * 16u), _ld(_b4->p, 202u * 16u + 4u), _ld(_b4->p, 202u * 16u + 8u), _ld(_b4->p, 202u * 16u + 12u)};
    v341 = v340.y;
    constant _Buf *_b5 = _BUF(v96);
    _U4 v342 = _U4{_ld(_b5->p, 188u * 16u), _ld(_b5->p, 188u * 16u + 4u), _ld(_b5->p, 188u * 16u + 8u), _ld(_b5->p, 188u * 16u + 12u)};
    uint v343 = v342.y;
    constant _Buf *_b6 = _BUF(v96);
    _U4 v344 = _U4{_ld(_b6->p, 209u * 16u), _ld(_b6->p, 209u * 16u + 4u), _ld(_b6->p, 209u * 16u + 8u), _ld(_b6->p, 209u * 16u + 12u)};
    v345 = v344.y;
    v0 = 0u;
    v359 = v343;
    v360 = 0u;
    v362 = v284;
    v364 = v299;
    v365 = v332;
    v366 = v333;
    v369 = v175;
    while (true) {
        v378 = as_type<float>(v359);
        bool v379 = (0.0f >= v378);
        if (v379) {
            v924 = v362;
            v926 = v364;
            v927 = v365;
            v928 = v366;
            v931 = v369;
        } else {
            v380 = (v360 == 1u);
            v381 = (v360 == 2u);
            v382 = (v360 == 3u);
            v383 = (v360 == 0u);
            v1 = 0u;
            v384 = 0u;
            v385 = v362;
            v386 = v364;
            v387 = v365;
            v388 = v366;
            v391 = v369;
            while (true) {
                v400 = uint(v384 << 1u);
                uint v403 = uint(int(v400) >> 31u);
                ulong v405 = ulong(v400);
                ulong v406 = ulong(v403);
                ulong v407 = ulong(v406 << 32ul);
                ulong v408 = ulong(v405 | v407);
                ulong v411 = ulong(v408 << 2ul);
                uint v412 = uint(v411);
                uint v417 = uint(v412 + 1960u);
                uint v428 = uint(v417 - 1960u);
                uint v429 = uint(v428 >> 2u);
                bool v430 = (v429 > 53u);
                uint v431 = (v430 ? 53u : v429);
                uint v433 = _g0[v431];
                uint v434 = uint(v417 + 4u);
                uint v435 = uint(v434 - 1960u);
                uint v436 = uint(v435 >> 2u);
                bool v437 = (v436 > 53u);
                uint v438 = (v437 ? 53u : v436);
                uint v440 = _g0[v438];
                float v441 = float(int(v433));
                float v443 = float(int(v440));
                float v446 = (v441 * v378);
                bool v447 = (v441 == 0.0f);
                v448 = (v378 == 0.0f);
                bool v449 = (v447 || v448);
                float v450 = (v449 ? 0.0f : v446);
                float v453 = (v443 * v378);
                bool v454 = (v443 == 0.0f);
                bool v456 = (v454 || v448);
                float v457 = (v456 ? 0.0f : v453);
                float v459 = fma(v450, v116, v139);
                float v461 = fma(v457, v118, v142);
                _U4 v471 = _f4(_TEX(_T2fs, v43).sample(_ab.ss[0].s, float2(v459, v461), level(0.0f)));
                float v472 = as_type<float>(v471.x);
                uint v473 = as_type<uint>(v472);
                float v474 = as_type<float>(v471.y);
                uint v475 = as_type<uint>(v474);
                float v476 = as_type<float>(v471.z);
                uint v477 = as_type<uint>(v476);
                float v478 = as_type<float>(v471.w);
                uint v479 = as_type<uint>(v478);
                _U4 v488 = _f4(_TEX(_T2fs, v62).sample(_ab.ss[0].s, float2(v459, v461), level(0.0f)));
                float v489 = as_type<float>(v488.x);
                uint v490 = as_type<uint>(v489);
                float v493 = fmax(v472, v472);
                uint v497 = uint(v473 & 2147483647u);
                bool v498 = (v497 == 0u);
                float v501 = (v498 ? v472 : v493);
                v502 = fmin(fmax(v501, 0.0f), 1.0f);
                float v506 = fmax(v474, v474);
                uint v510 = uint(v475 & 2147483647u);
                bool v511 = (v510 == 0u);
                float v514 = (v511 ? v474 : v506);
                v515 = fmin(fmax(v514, 0.0f), 1.0f);
                float v519 = fmax(v489, v489);
                uint v523 = uint(v490 & 2147483647u);
                bool v524 = (v523 == 0u);
                float v527 = (v524 ? v489 : v519);
                v528 = fmin(fmax(v527, 0.0f), 1.0f);
                float v532 = fmax(v476, v476);
                uint v536 = uint(v477 & 2147483647u);
                bool v537 = (v536 == 0u);
                float v540 = (v537 ? v476 : v532);
                v541 = fmin(fmax(v540, 0.0f), 1.0f);
                float v545 = fmax(v478, v478);
                uint v549 = uint(v479 & 2147483647u);
                bool v550 = (v549 == 0u);
                float v553 = (v550 ? v478 : v545);
                v554 = fmin(fmax(v553, 0.0f), 1.0f);
                v555 = as_type<uint>(v554);
                bool v557 = (0.0f < v502);
                bool v559 = (0.0f < v515);
                bool v560 = (v559 != true);
                bool v561 = (v557 ? false : v560);
                if (v561) {
                    v592 = 0u;
                } else {
                    _U4 v570 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v502, v124), level(0.0f)));
                    float v571 = as_type<float>(v570.x);
                    uint v572 = as_type<uint>(v571);
                    _U4 v577 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v515, v124), level(0.0f)));
                    float v578 = as_type<float>(v577.y);
                    uint v579 = as_type<uint>(v578);
                    float v582 = fmax(v571, v578);
                    uint v585 = uint(v572 | v579);
                    uint v586 = uint(v585 & 2147483647u);
                    bool v587 = (v586 == 0u);
                    uint v588 = uint(v572 & v579);
                    float v589 = as_type<float>(v588);
                    float v590 = (v587 ? v589 : v582);
                    uint v591 = as_type<uint>(v590);
                    v592 = v591;
                }
                bool v595 = (0.0f < v541);
                if (v595) {
                    _U4 v604 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v541, v124), level(0.0f)));
                    float v605 = as_type<float>(v604.z);
                    uint v606 = as_type<uint>(v605);
                    v607 = v606;
                } else {
                    v607 = 0u;
                }
                if (v301) {
                    bool v609 = (0.0f < v554);
                    if (v609) {
                        _U4 v618 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v554, v124), level(0.0f)));
                        float v619 = as_type<float>(v618.w);
                        uint v620 = as_type<uint>(v619);
                        v621 = v620;
                    } else {
                        v621 = 0u;
                    }
                    v622 = v621;
                    v623 = 0u;
                } else {
                    v622 = v391;
                    v623 = v555;
                }
                if (v301) {
                    v638 = v622;
                    v639 = v623;
                } else {
                    bool v625 = (0.0f < v528);
                    if (v625) {
                        _U4 v634 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v528, v124), level(0.0f)));
                        float v635 = as_type<float>(v634.w);
                        uint v636 = as_type<uint>(v635);
                        v637 = v636;
                    } else {
                        v637 = 0u;
                    }
                    v638 = 0u;
                    v639 = v637;
                }
                uint v640 = uint(v400 + 2u);
                uint v642 = uint(int(v640) >> 31u);
                ulong v644 = ulong(v640);
                ulong v645 = ulong(v642);
                ulong v646 = ulong(v645 << 32ul);
                ulong v647 = ulong(v644 | v646);
                ulong v650 = ulong(v647 << 2ul);
                uint v651 = uint(v650);
                uint v656 = uint(v651 + 1960u);
                uint v667 = uint(v656 - 1960u);
                uint v668 = uint(v667 >> 2u);
                bool v669 = (v668 > 53u);
                uint v670 = (v669 ? 53u : v668);
                uint v672 = _g0[v670];
                uint v673 = uint(v656 + 4u);
                uint v674 = uint(v673 - 1960u);
                uint v675 = uint(v674 >> 2u);
                bool v676 = (v675 > 53u);
                uint v677 = (v676 ? 53u : v675);
                uint v679 = _g0[v677];
                uint v680 = (v380 ? v607 : v592);
                uint v681 = (v381 ? v638 : v680);
                uint v682 = (v382 ? v639 : v681);
                float v683 = float(int(v672));
                float v685 = float(int(v679));
                float v688 = (v683 * v378);
                bool v689 = (v683 == 0.0f);
                bool v691 = (v689 || v448);
                float v692 = (v691 ? 0.0f : v688);
                float v695 = (v685 * v378);
                bool v696 = (v685 == 0.0f);
                bool v698 = (v696 || v448);
                float v699 = (v698 ? 0.0f : v695);
                float v701 = fma(v692, v116, v139);
                float v703 = fma(v699, v118, v142);
                _U4 v713 = _f4(_TEX(_T2fs, v43).sample(_ab.ss[0].s, float2(v701, v703), level(0.0f)));
                float v714 = as_type<float>(v713.x);
                uint v715 = as_type<uint>(v714);
                float v716 = as_type<float>(v713.y);
                uint v717 = as_type<uint>(v716);
                float v718 = as_type<float>(v713.z);
                uint v719 = as_type<uint>(v718);
                float v720 = as_type<float>(v713.w);
                uint v721 = as_type<uint>(v720);
                _U4 v730 = _f4(_TEX(_T2fs, v62).sample(_ab.ss[0].s, float2(v701, v703), level(0.0f)));
                float v731 = as_type<float>(v730.x);
                uint v732 = as_type<uint>(v731);
                uint v733 = (v380 ? v386 : v385);
                uint v734 = (v381 ? v387 : v733);
                v735 = (v382 ? v388 : v734);
                float v738 = fmax(v714, v714);
                uint v742 = uint(v715 & 2147483647u);
                bool v743 = (v742 == 0u);
                float v746 = (v743 ? v714 : v738);
                v747 = fmin(fmax(v746, 0.0f), 1.0f);
                float v751 = fmax(v716, v716);
                uint v755 = uint(v717 & 2147483647u);
                bool v756 = (v755 == 0u);
                float v759 = (v756 ? v716 : v751);
                v760 = fmin(fmax(v759, 0.0f), 1.0f);
                float v762 = as_type<float>(v735);
                float v763 = as_type<float>(v682);
                float v764 = (v762 + v763);
                v765 = as_type<uint>(v764);
                float v768 = fmax(v731, v731);
                uint v772 = uint(v732 & 2147483647u);
                bool v773 = (v772 == 0u);
                float v776 = (v773 ? v731 : v768);
                v777 = fmin(fmax(v776, 0.0f), 1.0f);
                bool v780 = (0.0f < v747);
                bool v782 = (0.0f < v760);
                v786 = (v383 ? v765 : v385);
                float v789 = fmax(v720, v720);
                uint v793 = uint(v721 & 2147483647u);
                bool v794 = (v793 == 0u);
                float v797 = (v794 ? v720 : v789);
                v798 = fmin(fmax(v797, 0.0f), 1.0f);
                v799 = as_type<uint>(v798);
                float v802 = fmax(v718, v718);
                uint v806 = uint(v719 & 2147483647u);
                bool v807 = (v806 == 0u);
                float v810 = (v807 ? v718 : v802);
                v811 = fmin(fmax(v810, 0.0f), 1.0f);
                bool v813 = (v782 != true);
                bool v814 = (v780 ? false : v813);
                if (v814) {
                    v845 = 0u;
                } else {
                    _U4 v823 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v747, v124), level(0.0f)));
                    float v824 = as_type<float>(v823.x);
                    uint v825 = as_type<uint>(v824);
                    _U4 v830 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v760, v124), level(0.0f)));
                    float v831 = as_type<float>(v830.y);
                    uint v832 = as_type<uint>(v831);
                    float v835 = fmax(v824, v831);
                    uint v838 = uint(v825 | v832);
                    uint v839 = uint(v838 & 2147483647u);
                    bool v840 = (v839 == 0u);
                    uint v841 = uint(v825 & v832);
                    float v842 = as_type<float>(v841);
                    float v843 = (v840 ? v842 : v835);
                    uint v844 = as_type<uint>(v843);
                    v845 = v844;
                }
                v847 = uint(v384 + 1u);
                bool v849 = (0.0f < v811);
                if (v849) {
                    _U4 v858 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v811, v124), level(0.0f)));
                    float v859 = as_type<float>(v858.z);
                    uint v860 = as_type<uint>(v859);
                    v861 = v860;
                } else {
                    v861 = 0u;
                }
                if (v301) {
                    bool v863 = (0.0f < v798);
                    if (v863) {
                        _U4 v872 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v798, v124), level(0.0f)));
                        float v873 = as_type<float>(v872.w);
                        uint v874 = as_type<uint>(v873);
                        v875 = v874;
                    } else {
                        v875 = 0u;
                    }
                    v876 = v875;
                    v877 = 0u;
                } else {
                    v876 = v735;
                    v877 = v799;
                }
                if (v301) {
                    v892 = v876;
                    v893 = v877;
                } else {
                    bool v879 = (0.0f < v777);
                    if (v879) {
                        _U4 v888 = _f4(_TEX(_T2fs, v145).sample(_ab.ss[1].s, float2(v777, v124), level(0.0f)));
                        float v889 = as_type<float>(v888.w);
                        uint v890 = as_type<uint>(v889);
                        v891 = v890;
                    } else {
                        v891 = 0u;
                    }
                    v892 = 0u;
                    v893 = v891;
                }
                uint v894 = (v380 ? v861 : v845);
                uint v895 = (v380 ? v765 : v786);
                uint v896 = uint(v847 + 1u);
                bool v897 = (v896 == 4u);
                uint v898 = (v381 ? v892 : v894);
                uint v899 = (v381 ? v765 : v895);
                uint v900 = (v382 ? v893 : v898);
                uint v901 = (v382 ? v765 : v899);
                float v902 = as_type<float>(v901);
                float v903 = as_type<float>(v900);
                v904 = (v902 + v903);
                uint v905 = as_type<uint>(v904);
                uint v906 = (v383 ? v905 : v385);
                uint v907 = (v380 ? v905 : v386);
                uint v908 = (v381 ? v905 : v387);
                uint v909 = (v382 ? v905 : v388);
                uint v910 = uint(v1 + 1u);
                bool v911 = (v910 >= 4096u);
                bool v912 = (v897 || v911);
                if (v912) {
                    float v914 = (0.2f * v904);
                    bool v916 = (v904 == 0.0f);
                    float v918 = (v916 ? 0.0f : v914);
                    uint v919 = as_type<uint>(v918);
                    uint v920 = (v383 ? v919 : v385);
                    uint v921 = (v380 ? v919 : v386);
                    uint v922 = (v381 ? v919 : v387);
                    uint v923 = (v382 ? v919 : v388);
                    v924 = v920;
                    v926 = v921;
                    v927 = v922;
                    v928 = v923;
                    v931 = v892;
                } else {
                    v1 = v910;
                    v384 = v896;
                    v385 = v906;
                    v386 = v907;
                    v387 = v908;
                    v388 = v909;
                    v391 = v892;
                    continue;
                }
                break;
            }
        }
        v939 = uint(v360 + 1u);
        bool v940 = (v939 == 4u);
        if (v940) {
            float v941 = as_type<float>(v924);
            float v942 = as_type<float>(v926);
            float v943 = as_type<float>(v927);
            float v944 = as_type<float>(v928);
            _TEX(_T3fw, v13).write(float4(v941, v942, v943, v944), uint3(v36, v39, v33));
            return;
        } else {
            bool v950 = (v939 == 2u);
            uint v951 = (v950 ? v341 : v339);
            bool v952 = (v939 == 3u);
            uint v953 = (v952 ? v345 : v951);
            uint v954 = uint(v0 + 1u);
            bool v955 = (v954 < 4096u);
            if (v955) {
                v0 = v954;
                v359 = v953;
                v360 = v939;
                v362 = v924;
                v364 = v926;
                v365 = v927;
                v366 = v928;
                v369 = v931;
                continue;
            } else {
                return;
            }
        }
        break;
    }
}
