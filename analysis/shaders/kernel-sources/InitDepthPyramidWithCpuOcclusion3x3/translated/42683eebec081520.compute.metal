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
typedef texture2d<float, access::read_write> _T2fw;
struct _AB {
    uint ud[12];
    constant _Smp *ss;
};
[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[3];
    uint _jmp = 0u;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
    uint v4;
    uint v5;
    uint v6;
    uint v7;
    uint v8;
    uint v9;
    uint v10;
    uint v11;
    uint v12;
    uint v13;
    uint v14;
    uint v15;
    uint v16;
    uint v17;
    uint v38;
    uint v41;
    uint v45;
    uint v49;
    uint v69;
    uint v125;
    float v176;
    uint v177;
    float v183;
    uint v184;
    float v190;
    uint v191;
    float v197;
    uint v198;
    float v204;
    uint v205;
    float v211;
    uint v212;
    float v218;
    uint v219;
    float v225;
    uint v226;
    float v232;
    uint v233;
    float v300;
    float v313;
    float v315;
    float v316;
    uint v319;
    uint v320;
    uint v321;
    float v322;
    float v323;
    bool v325;
    uint v326;
    bool v328;
    uint v331;
    uint v332;
    float v342;
    float v346;
    float v350;
    uint v358;
    uint v359;
    uint v369;
    uint v397;
    uint v401;
    uint v405;
    uint v409;
    float v427;
    uint v428;
    uint v429;
    bool v430;
    uint v434;
    uint v437;
    uint v438;
    float v449;
    float v453;
    float v457;
    uint v465;
    uint v466;
    uint v476;
    uint v504;
    uint v508;
    uint v512;
    uint v516;
    uint v541;
    float v550;
    uint v551;
    uint v552;
    bool v553;
    uint v557;
    uint v560;
    uint v561;
    float v572;
    float v576;
    float v580;
    uint v588;
    uint v589;
    uint v599;
    uint v627;
    uint v631;
    uint v635;
    uint v639;
    uint v658;
    float v667;
    uint v668;
    bool v669;
    uint v672;
    uint v673;
    float v683;
    float v687;
    float v691;
    uint v699;
    uint v700;
    uint v710;
    uint v738;
    uint v742;
    uint v746;
    uint v750;
    float v775;
    uint v776;
    uint v779;
    uint v782;
    uint v783;
    float v794;
    float v798;
    float v802;
    uint v810;
    uint v811;
    uint v821;
    uint v849;
    uint v853;
    uint v857;
    uint v861;
    float v886;
    uint v887;
    uint v890;
    uint v894;
    uint v895;
    float v905;
    float v909;
    float v913;
    uint v921;
    uint v922;
    uint v932;
    uint v960;
    uint v965;
    uint v968;
    uint v974;
    float v1002;
    uint v1003;
    uint v1004;
    uint v1005;
    bool v1006;
    uint v1009;
    uint v1010;
    float v1020;
    float v1024;
    float v1028;
    uint v1036;
    uint v1039;
    uint v1047;
    uint v1075;
    uint v1079;
    uint v1083;
    uint v1088;
    float v1111;
    uint v1112;
    uint v1115;
    uint v1118;
    uint v1122;
    float v1130;
    float v1134;
    float v1138;
    uint v1146;
    uint v1149;
    uint v1157;
    uint v1185;
    uint v1192;
    uint v1193;
    uint v1199;
    float v1220;
    uint v1221;
    uint v1224;
    uint v1227;
    uint v1230;
    float v1239;
    float v1243;
    float v1247;
    uint v1255;
    uint v1256;
    uint v1266;
    uint v1294;
    uint v1298;
    uint v1302;
    uint v1306;
    uint v1359;
    uint v1383;
    float v1394;
    uint v1395;
    float v1459;
    uint v1460;
    float v1504;
    uint v1505;
    uint v1510;
    uint v1516;
    do {
        uint v18 = _gid.x;
        uint v19 = _gid.y;
        uint v20 = _lane;
        atomic_store_explicit(&_l0[2u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v24 = _lane;
        bool v25 = (v24 == 0u);
        uint v26 = (v25 ? 32u : 0u);
        uint v28 = atomic_fetch_add_explicit(&_l0[2u], v26, memory_order_relaxed);
        uint v29 = simd_broadcast_first(v28);
        uint v30 = uint(v29 + v20);
        uint v31 = uint(v30 % 8u);
        uint v32 = _lane;
        uint v33 = uint(v29 + v32);
        uint v34 = uint(v33 / 8u);
        uint v35 = uint(v34 % 8u);
        uint v37 = uint(v18 << 3u);
        v38 = uint(v37 + v31);
        uint v40 = uint(v19 << 3u);
        v41 = uint(v40 + v35);
        _U4 v44 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
        v45 = v44.y;
        float v46 = float(v38);
        uint v48 = uint(v45 + 96u);
        v49 = uint(v48 >> 5u);
        uint v67 = v44.x;
        uint v68 = uint(v67 + 32u);
        v69 = uint(v68 >> 5u);
        uint v87 = uint(v45 + 32u);
        uint v88 = uint(v87 >> 5u);
        float v106 = float(v41);
        uint v109 = v44.z;
        float v110 = as_type<float>(v109);
        float v111 = (v110 * v46);
        bool v112 = (v110 == 0.0f);
        bool v113 = (v46 == 0.0f);
        bool v114 = (v112 || v113);
        float v115 = (v114 ? 0.0f : v111);
        uint v118 = uint(v45 >> 5u);
        v125 = uint(v67 >> 5u);
        uint v132 = v44.w;
        float v133 = as_type<float>(v132);
        float v134 = (v133 * v106);
        bool v135 = (v133 == 0.0f);
        bool v136 = (v106 == 0.0f);
        bool v137 = (v135 || v136);
        float v138 = (v137 ? 0.0f : v134);
        _U4 v141 = _U4{_ab.ud[8], _ab.ud[9], _ab.ud[10], _ab.ud[11]};
        uint v142 = v141.x;
        float v143 = as_type<float>(v142);
        float v144 = fma(0.5f, v143, v115);
        float v148 = fma(2.5f, v143, v115);
        uint v152 = v141.y;
        float v153 = as_type<float>(v152);
        float v154 = fma(0.5f, v153, v138);
        float v159 = fma(1.5f, v143, v115);
        float v163 = fma(2.5f, v153, v138);
        float v169 = fma(1.5f, v153, v138);
        _U4 v175 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v144, v154), level(0.0f)));
        v176 = as_type<float>(v175.x);
        v177 = as_type<uint>(v176);
        _U4 v182 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v144, v169), level(0.0f)));
        v183 = as_type<float>(v182.x);
        v184 = as_type<uint>(v183);
        _U4 v189 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v159, v169), level(0.0f)));
        v190 = as_type<float>(v189.x);
        v191 = as_type<uint>(v190);
        _U4 v196 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v159, v154), level(0.0f)));
        v197 = as_type<float>(v196.x);
        v198 = as_type<uint>(v197);
        _U4 v203 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v148, v154), level(0.0f)));
        v204 = as_type<float>(v203.x);
        v205 = as_type<uint>(v204);
        _U4 v210 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v144, v163), level(0.0f)));
        v211 = as_type<float>(v210.x);
        v212 = as_type<uint>(v211);
        _U4 v217 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v159, v163), level(0.0f)));
        v218 = as_type<float>(v217.x);
        v219 = as_type<uint>(v218);
        _U4 v224 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v148, v169), level(0.0f)));
        v225 = as_type<float>(v224.x);
        v226 = as_type<uint>(v225);
        _U4 v231 = _f4(_TEX(_T2fs, v88).sample(_ab.ss[0].s, float2(v148, v163), level(0.0f)));
        v232 = as_type<float>(v231.x);
        v233 = as_type<uint>(v232);
        constant _Buf *_b1 = _BUF(v118);
        _U4 v235 = _U4{_ld(_b1->p, 0u), 0u, 0u, 0u};
        float v236 = as_type<float>(v235.x);
        uint v237 = as_type<uint>(v236);
        constant _Buf *_b2 = _BUF(v118);
        _U4 v239 = _U4{_ld(_b2->p, 4u), 0u, 0u, 0u};
        float v240 = as_type<float>(v239.x);
        uint v241 = as_type<uint>(v240);
        constant _Buf *_b3 = _BUF(v118);
        _U4 v243 = _U4{_ld(_b3->p, 8u), 0u, 0u, 0u};
        float v244 = as_type<float>(v243.x);
        uint v245 = as_type<uint>(v244);
        constant _Buf *_b4 = _BUF(v118);
        _U4 v247 = _U4{_ld(_b4->p, 12u), 0u, 0u, 0u};
        float v248 = as_type<float>(v247.x);
        uint v249 = as_type<uint>(v248);
        constant _Buf *_b5 = _BUF(v125);
        _U4 v251 = _U4{_ld(_b5->p, 0u), 0u, 0u, 0u};
        float v252 = as_type<float>(v251.x);
        uint v253 = as_type<uint>(v252);
        constant _Buf *_b6 = _BUF(v125);
        _U4 v255 = _U4{_ld(_b6->p, 4u), 0u, 0u, 0u};
        float v256 = as_type<float>(v255.x);
        uint v257 = as_type<uint>(v256);
        float v258 = float(v237);
        float v260 = float(v245);
        float v262 = float(v249);
        float v264 = float(v241);
        float v266 = float(v253);
        float v268 = (1.0f / v258);
        float v270 = (1.0f / v260);
        float v272 = (1.0f / v262);
        float v274 = float(v257);
        float v276 = (1.0f / v264);
        float v278 = (v266 * v268);
        bool v279 = (v266 == 0.0f);
        bool v280 = (v268 == 0.0f);
        bool v281 = (v279 || v280);
        float v282 = (v281 ? 0.0f : v278);
        float v284 = (v266 * v270);
        bool v286 = (v270 == 0.0f);
        bool v287 = (v279 || v286);
        float v288 = (v287 ? 0.0f : v284);
        uint v289 = as_type<uint>(v288);
        float v290 = (v274 * v276);
        bool v291 = (v274 == 0.0f);
        bool v292 = (v276 == 0.0f);
        bool v293 = (v291 || v292);
        float v294 = (v293 ? 0.0f : v290);
        float v296 = (v282 * v46);
        bool v297 = (v282 == 0.0f);
        bool v299 = (v297 || v113);
        v300 = (v299 ? 0.0f : v296);
        uint v302 = simd_broadcast_first(v289);
        float v303 = (v274 * v272);
        bool v305 = (v272 == 0.0f);
        bool v306 = (v291 || v305);
        float v307 = (v306 ? 0.0f : v303);
        uint v308 = as_type<uint>(v307);
        float v309 = (v294 * v106);
        bool v310 = (v294 == 0.0f);
        bool v312 = (v310 || v136);
        v313 = (v312 ? 0.0f : v309);
        v315 = as_type<float>(v302);
        v316 = fma(v282, v46, v315);
        uint v318 = simd_broadcast_first(v308);
        v319 = uint(v300);
        v320 = uint(v313);
        v321 = uint(v316);
        v322 = as_type<float>(v318);
        v323 = fma(v294, v106, v322);
        v325 = (v319 > v321);
        v326 = uint(v323);
        bool v327 = (v319 <= v321);
        v1359 = uint(v33 & 63u);
        uint v1509 = uint(v33 >> 6u);
        v1510 = uint(v1509 << 1u);
        if (v327) {
            v328 = (v320 <= v326);
            v0 = 0u;
            v331 = 1065353216u;
            v332 = v319;
            while (true) {
                if (v328) {
                    constant _Buf *_b7 = _BUF(v125);
                    _U4 v341 = _U4{_ld(_b7->p, 8u), 0u, 0u, 0u};
                    v342 = as_type<float>(v341.x);
                    constant _Buf *_b8 = _BUF(v125);
                    _U4 v345 = _U4{_ld(_b8->p, 12u), 0u, 0u, 0u};
                    v346 = as_type<float>(v345.x);
                    constant _Buf *_b9 = _BUF(v125);
                    _U4 v349 = _U4{_ld(_b9->p, 16u), 0u, 0u, 0u};
                    v350 = as_type<float>(v349.x);
                    v1 = 0u;
                    v358 = v331;
                    v359 = v320;
                    while (true) {
                        _U4 v366 = _f4(_TEX(_T2fs, v69).read(uint2(v332, v359), 0u));
                        float v367 = as_type<float>(v366.x);
                        v369 = uint(1u + v359);
                        float v372 = (-0.0f - v350);
                        float v374 = fma(v367, v372, v342);
                        float v377 = (v374 - v346);
                        float v379 = (1.0f / v377);
                        float v381 = (v374 * v379);
                        bool v382 = (v374 == 0.0f);
                        bool v383 = (v379 == 0.0f);
                        bool v384 = (v382 || v383);
                        float v385 = (v384 ? 0.0f : v381);
                        uint v386 = as_type<uint>(v385);
                        float v387 = as_type<float>(v358);
                        float v388 = fmin(v385, v387);
                        uint v391 = uint(v386 | v358);
                        uint v392 = uint(v391 & 2147483647u);
                        bool v393 = (v392 == 0u);
                        float v395 = as_type<float>(v391);
                        float v396 = (v393 ? v395 : v388);
                        v397 = as_type<uint>(v396);
                        bool v398 = (v369 > v326);
                        if (v398) {
                            v401 = v397;
                        } else {
                            uint v399 = uint(v1 + 1u);
                            bool v400 = (v399 < 4096u);
                            if (v400) {
                                v1 = v399;
                                v358 = v397;
                                v359 = v369;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v401 = v331;
                }
                v405 = uint(1u + v332);
                bool v406 = (v405 > v321);
                if (v406) {
                    v409 = v401;
                } else {
                    uint v407 = uint(v0 + 1u);
                    bool v408 = (v407 < 4096u);
                    if (v408) {
                        v0 = v407;
                        v331 = v401;
                        v332 = v405;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        } else {
            v409 = 1065353216u;
        }
        float v415 = (v315 + v316);
        float v418 = as_type<float>(v409);
        float v419 = fmax(v176, v418);
        uint v422 = uint(v177 | v409);
        uint v423 = uint(v422 & 2147483647u);
        bool v424 = (v423 == 0u);
        uint v425 = uint(v177 & v409);
        float v426 = as_type<float>(v425);
        v427 = (v424 ? v426 : v419);
        v428 = as_type<uint>(v427);
        v429 = uint(v415);
        v430 = (v321 > v429);
        bool v431 = (v321 <= v429);
        if (v431) {
            bool v432 = (v320 <= v326);
            v434 = (v432 ? 4294967295u : 0u);
            v2 = 0u;
            v437 = 1065353216u;
            v438 = v321;
            while (true) {
                bool v442 = (4294967295u == v434);
                if (v442) {
                    constant _Buf *_b10 = _BUF(v125);
                    _U4 v448 = _U4{_ld(_b10->p, 8u), 0u, 0u, 0u};
                    v449 = as_type<float>(v448.x);
                    constant _Buf *_b11 = _BUF(v125);
                    _U4 v452 = _U4{_ld(_b11->p, 12u), 0u, 0u, 0u};
                    v453 = as_type<float>(v452.x);
                    constant _Buf *_b12 = _BUF(v125);
                    _U4 v456 = _U4{_ld(_b12->p, 16u), 0u, 0u, 0u};
                    v457 = as_type<float>(v456.x);
                    v3 = 0u;
                    v465 = v437;
                    v466 = v320;
                    while (true) {
                        _U4 v473 = _f4(_TEX(_T2fs, v69).read(uint2(v438, v466), 0u));
                        float v474 = as_type<float>(v473.x);
                        v476 = uint(1u + v466);
                        float v479 = (-0.0f - v457);
                        float v481 = fma(v474, v479, v449);
                        float v484 = (v481 - v453);
                        float v486 = (1.0f / v484);
                        float v488 = (v481 * v486);
                        bool v489 = (v481 == 0.0f);
                        bool v490 = (v486 == 0.0f);
                        bool v491 = (v489 || v490);
                        float v492 = (v491 ? 0.0f : v488);
                        uint v493 = as_type<uint>(v492);
                        float v494 = as_type<float>(v465);
                        float v495 = fmin(v492, v494);
                        uint v498 = uint(v493 | v465);
                        uint v499 = uint(v498 & 2147483647u);
                        bool v500 = (v499 == 0u);
                        float v502 = as_type<float>(v498);
                        float v503 = (v500 ? v502 : v495);
                        v504 = as_type<uint>(v503);
                        bool v505 = (v476 > v326);
                        if (v505) {
                            v508 = v504;
                        } else {
                            uint v506 = uint(v3 + 1u);
                            bool v507 = (v506 < 4096u);
                            if (v507) {
                                v3 = v506;
                                v465 = v504;
                                v466 = v476;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v508 = v437;
                }
                v512 = uint(1u + v438);
                bool v513 = (v512 > v429);
                if (v513) {
                    v516 = v508;
                } else {
                    uint v514 = uint(v2 + 1u);
                    bool v515 = (v514 < 4096u);
                    if (v515) {
                        v2 = v514;
                        v437 = v508;
                        v438 = v512;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        } else {
            v516 = 1065353216u;
        }
        float v524 = fma(v315, 2.0f, v300);
        float v527 = as_type<float>(v516);
        float v528 = fmax(v197, v527);
        uint v531 = uint(v198 | v516);
        uint v532 = uint(v531 & 2147483647u);
        bool v533 = (v532 == 0u);
        uint v534 = uint(v198 & v516);
        float v535 = as_type<float>(v534);
        float v536 = (v533 ? v535 : v528);
        uint v537 = as_type<uint>(v536);
        float v539 = (v315 + v524);
        v541 = uint(v524);
        float v542 = fmin(v427, v536);
        uint v545 = uint(v428 | v537);
        uint v546 = uint(v545 & 2147483647u);
        bool v547 = (v546 == 0u);
        float v549 = as_type<float>(v545);
        v550 = (v547 ? v549 : v542);
        v551 = as_type<uint>(v550);
        v552 = uint(v539);
        v553 = (v541 > v552);
        bool v554 = (v541 <= v552);
        if (v554) {
            bool v555 = (v320 <= v326);
            v557 = (v555 ? 4294967295u : 0u);
            v4 = 0u;
            v560 = 1065353216u;
            v561 = v541;
            while (true) {
                bool v565 = (4294967295u == v557);
                if (v565) {
                    constant _Buf *_b13 = _BUF(v125);
                    _U4 v571 = _U4{_ld(_b13->p, 8u), 0u, 0u, 0u};
                    v572 = as_type<float>(v571.x);
                    constant _Buf *_b14 = _BUF(v125);
                    _U4 v575 = _U4{_ld(_b14->p, 12u), 0u, 0u, 0u};
                    v576 = as_type<float>(v575.x);
                    constant _Buf *_b15 = _BUF(v125);
                    _U4 v579 = _U4{_ld(_b15->p, 16u), 0u, 0u, 0u};
                    v580 = as_type<float>(v579.x);
                    v5 = 0u;
                    v588 = v560;
                    v589 = v320;
                    while (true) {
                        _U4 v596 = _f4(_TEX(_T2fs, v69).read(uint2(v561, v589), 0u));
                        float v597 = as_type<float>(v596.x);
                        v599 = uint(1u + v589);
                        float v602 = (-0.0f - v580);
                        float v604 = fma(v597, v602, v572);
                        float v607 = (v604 - v576);
                        float v609 = (1.0f / v607);
                        float v611 = (v604 * v609);
                        bool v612 = (v604 == 0.0f);
                        bool v613 = (v609 == 0.0f);
                        bool v614 = (v612 || v613);
                        float v615 = (v614 ? 0.0f : v611);
                        uint v616 = as_type<uint>(v615);
                        float v617 = as_type<float>(v588);
                        float v618 = fmin(v615, v617);
                        uint v621 = uint(v616 | v588);
                        uint v622 = uint(v621 & 2147483647u);
                        bool v623 = (v622 == 0u);
                        float v625 = as_type<float>(v621);
                        float v626 = (v623 ? v625 : v618);
                        v627 = as_type<uint>(v626);
                        bool v628 = (v599 > v326);
                        if (v628) {
                            v631 = v627;
                        } else {
                            uint v629 = uint(v5 + 1u);
                            bool v630 = (v629 < 4096u);
                            if (v630) {
                                v5 = v629;
                                v588 = v627;
                                v589 = v599;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v631 = v560;
                }
                v635 = uint(1u + v561);
                bool v636 = (v635 > v552);
                if (v636) {
                    v639 = v631;
                } else {
                    uint v637 = uint(v4 + 1u);
                    bool v638 = (v637 < 4096u);
                    if (v638) {
                        v4 = v637;
                        v560 = v631;
                        v561 = v635;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        } else {
            v639 = 1065353216u;
        }
        float v644 = (v322 + v323);
        float v647 = as_type<float>(v639);
        float v648 = fmax(v204, v647);
        uint v651 = uint(v205 | v639);
        uint v652 = uint(v651 & 2147483647u);
        bool v653 = (v652 == 0u);
        uint v654 = uint(v205 & v639);
        float v655 = as_type<float>(v654);
        float v656 = (v653 ? v655 : v648);
        uint v657 = as_type<uint>(v656);
        v658 = uint(v644);
        float v659 = fmin(v550, v656);
        uint v662 = uint(v551 | v657);
        uint v663 = uint(v662 & 2147483647u);
        bool v664 = (v663 == 0u);
        float v666 = as_type<float>(v662);
        v667 = (v664 ? v666 : v659);
        v668 = as_type<uint>(v667);
        if (v325) {
            v750 = 1065353216u;
        } else {
            v669 = (v326 <= v658);
            v6 = 0u;
            v672 = 1065353216u;
            v673 = v319;
            while (true) {
                if (v669) {
                    constant _Buf *_b16 = _BUF(v125);
                    _U4 v682 = _U4{_ld(_b16->p, 8u), 0u, 0u, 0u};
                    v683 = as_type<float>(v682.x);
                    constant _Buf *_b17 = _BUF(v125);
                    _U4 v686 = _U4{_ld(_b17->p, 12u), 0u, 0u, 0u};
                    v687 = as_type<float>(v686.x);
                    constant _Buf *_b18 = _BUF(v125);
                    _U4 v690 = _U4{_ld(_b18->p, 16u), 0u, 0u, 0u};
                    v691 = as_type<float>(v690.x);
                    v7 = 0u;
                    v699 = v672;
                    v700 = v326;
                    while (true) {
                        _U4 v707 = _f4(_TEX(_T2fs, v69).read(uint2(v673, v700), 0u));
                        float v708 = as_type<float>(v707.x);
                        v710 = uint(1u + v700);
                        float v713 = (-0.0f - v691);
                        float v715 = fma(v708, v713, v683);
                        float v718 = (v715 - v687);
                        float v720 = (1.0f / v718);
                        float v722 = (v715 * v720);
                        bool v723 = (v715 == 0.0f);
                        bool v724 = (v720 == 0.0f);
                        bool v725 = (v723 || v724);
                        float v726 = (v725 ? 0.0f : v722);
                        uint v727 = as_type<uint>(v726);
                        float v728 = as_type<float>(v699);
                        float v729 = fmin(v726, v728);
                        uint v732 = uint(v727 | v699);
                        uint v733 = uint(v732 & 2147483647u);
                        bool v734 = (v733 == 0u);
                        float v736 = as_type<float>(v732);
                        float v737 = (v734 ? v736 : v729);
                        v738 = as_type<uint>(v737);
                        bool v739 = (v710 > v658);
                        if (v739) {
                            v742 = v738;
                        } else {
                            uint v740 = uint(v7 + 1u);
                            bool v741 = (v740 < 4096u);
                            if (v741) {
                                v7 = v740;
                                v699 = v738;
                                v700 = v710;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v742 = v672;
                }
                v746 = uint(1u + v673);
                bool v747 = (v746 > v321);
                if (v747) {
                    v750 = v742;
                } else {
                    uint v748 = uint(v6 + 1u);
                    bool v749 = (v748 < 4096u);
                    if (v749) {
                        v6 = v748;
                        v672 = v742;
                        v673 = v746;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v756 = as_type<float>(v750);
        float v757 = fmax(v183, v756);
        uint v760 = uint(v184 | v750);
        uint v761 = uint(v760 & 2147483647u);
        bool v762 = (v761 == 0u);
        uint v763 = uint(v184 & v750);
        float v764 = as_type<float>(v763);
        float v765 = (v762 ? v764 : v757);
        uint v766 = as_type<uint>(v765);
        float v767 = fmin(v667, v765);
        uint v770 = uint(v668 | v766);
        uint v771 = uint(v770 & 2147483647u);
        bool v772 = (v771 == 0u);
        float v774 = as_type<float>(v770);
        v775 = (v772 ? v774 : v767);
        v776 = as_type<uint>(v775);
        if (v430) {
            v861 = 1065353216u;
        } else {
            bool v777 = (v326 <= v658);
            v779 = (v777 ? 4294967295u : 0u);
            v8 = 0u;
            v782 = 1065353216u;
            v783 = v321;
            while (true) {
                bool v787 = (4294967295u == v779);
                if (v787) {
                    constant _Buf *_b19 = _BUF(v125);
                    _U4 v793 = _U4{_ld(_b19->p, 8u), 0u, 0u, 0u};
                    v794 = as_type<float>(v793.x);
                    constant _Buf *_b20 = _BUF(v125);
                    _U4 v797 = _U4{_ld(_b20->p, 12u), 0u, 0u, 0u};
                    v798 = as_type<float>(v797.x);
                    constant _Buf *_b21 = _BUF(v125);
                    _U4 v801 = _U4{_ld(_b21->p, 16u), 0u, 0u, 0u};
                    v802 = as_type<float>(v801.x);
                    v9 = 0u;
                    v810 = v782;
                    v811 = v326;
                    while (true) {
                        _U4 v818 = _f4(_TEX(_T2fs, v69).read(uint2(v783, v811), 0u));
                        float v819 = as_type<float>(v818.x);
                        v821 = uint(1u + v811);
                        float v824 = (-0.0f - v802);
                        float v826 = fma(v819, v824, v794);
                        float v829 = (v826 - v798);
                        float v831 = (1.0f / v829);
                        float v833 = (v826 * v831);
                        bool v834 = (v826 == 0.0f);
                        bool v835 = (v831 == 0.0f);
                        bool v836 = (v834 || v835);
                        float v837 = (v836 ? 0.0f : v833);
                        uint v838 = as_type<uint>(v837);
                        float v839 = as_type<float>(v810);
                        float v840 = fmin(v837, v839);
                        uint v843 = uint(v838 | v810);
                        uint v844 = uint(v843 & 2147483647u);
                        bool v845 = (v844 == 0u);
                        float v847 = as_type<float>(v843);
                        float v848 = (v845 ? v847 : v840);
                        v849 = as_type<uint>(v848);
                        bool v850 = (v821 > v658);
                        if (v850) {
                            v853 = v849;
                        } else {
                            uint v851 = uint(v9 + 1u);
                            bool v852 = (v851 < 4096u);
                            if (v852) {
                                v9 = v851;
                                v810 = v849;
                                v811 = v821;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v853 = v782;
                }
                v857 = uint(1u + v783);
                bool v858 = (v857 > v429);
                if (v858) {
                    v861 = v853;
                } else {
                    uint v859 = uint(v8 + 1u);
                    bool v860 = (v859 < 4096u);
                    if (v860) {
                        v8 = v859;
                        v782 = v853;
                        v783 = v857;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v867 = as_type<float>(v861);
        float v868 = fmax(v190, v867);
        uint v871 = uint(v191 | v861);
        uint v872 = uint(v871 & 2147483647u);
        bool v873 = (v872 == 0u);
        uint v874 = uint(v191 & v861);
        float v875 = as_type<float>(v874);
        float v876 = (v873 ? v875 : v868);
        uint v877 = as_type<uint>(v876);
        float v878 = fmin(v775, v876);
        uint v881 = uint(v776 | v877);
        uint v882 = uint(v881 & 2147483647u);
        bool v883 = (v882 == 0u);
        float v885 = as_type<float>(v881);
        v886 = (v883 ? v885 : v878);
        v887 = as_type<uint>(v886);
        if (v553) {
            v974 = 1065353216u;
        } else {
            bool v888 = (v326 <= v658);
            v890 = (v888 ? 4294967295u : 0u);
            v10 = 0u;
            v894 = 1065353216u;
            v895 = v541;
            while (true) {
                bool v898 = (4294967295u == v890);
                if (v898) {
                    constant _Buf *_b22 = _BUF(v125);
                    _U4 v904 = _U4{_ld(_b22->p, 8u), 0u, 0u, 0u};
                    v905 = as_type<float>(v904.x);
                    constant _Buf *_b23 = _BUF(v125);
                    _U4 v908 = _U4{_ld(_b23->p, 12u), 0u, 0u, 0u};
                    v909 = as_type<float>(v908.x);
                    constant _Buf *_b24 = _BUF(v125);
                    _U4 v912 = _U4{_ld(_b24->p, 16u), 0u, 0u, 0u};
                    v913 = as_type<float>(v912.x);
                    v11 = 0u;
                    v921 = v326;
                    v922 = v894;
                    while (true) {
                        _U4 v929 = _f4(_TEX(_T2fs, v69).read(uint2(v895, v921), 0u));
                        float v930 = as_type<float>(v929.x);
                        v932 = uint(1u + v921);
                        float v935 = (-0.0f - v913);
                        float v937 = fma(v930, v935, v905);
                        float v940 = (v937 - v909);
                        float v942 = (1.0f / v940);
                        float v944 = (v937 * v942);
                        bool v945 = (v937 == 0.0f);
                        bool v946 = (v942 == 0.0f);
                        bool v947 = (v945 || v946);
                        float v948 = (v947 ? 0.0f : v944);
                        uint v949 = as_type<uint>(v948);
                        float v950 = as_type<float>(v922);
                        float v951 = fmin(v948, v950);
                        uint v954 = uint(v949 | v922);
                        uint v955 = uint(v954 & 2147483647u);
                        bool v956 = (v955 == 0u);
                        float v958 = as_type<float>(v954);
                        float v959 = (v956 ? v958 : v951);
                        v960 = as_type<uint>(v959);
                        bool v961 = (v932 > v658);
                        if (v961) {
                            v965 = v960;
                        } else {
                            uint v962 = uint(v11 + 1u);
                            bool v963 = (v962 < 4096u);
                            if (v963) {
                                v11 = v962;
                                v921 = v932;
                                v922 = v960;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v965 = v894;
                }
                v968 = uint(1u + v895);
                bool v969 = (v968 > v552);
                if (v969) {
                    v974 = v965;
                } else {
                    uint v970 = uint(v10 + 1u);
                    bool v971 = (v970 < 4096u);
                    if (v971) {
                        v10 = v970;
                        v894 = v965;
                        v895 = v968;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v977 = fma(v322, 2.0f, v313);
        float v980 = as_type<float>(v974);
        float v981 = fmax(v225, v980);
        uint v984 = uint(v226 | v974);
        uint v985 = uint(v984 & 2147483647u);
        bool v986 = (v985 == 0u);
        uint v987 = uint(v226 & v974);
        float v988 = as_type<float>(v987);
        float v989 = (v986 ? v988 : v981);
        uint v990 = as_type<uint>(v989);
        float v992 = (v322 + v977);
        float v994 = fmin(v886, v989);
        uint v997 = uint(v887 | v990);
        uint v998 = uint(v997 & 2147483647u);
        bool v999 = (v998 == 0u);
        float v1001 = as_type<float>(v997);
        v1002 = (v999 ? v1001 : v994);
        v1003 = as_type<uint>(v1002);
        v1004 = uint(v977);
        v1005 = uint(v992);
        if (v325) {
            v1088 = 1065353216u;
        } else {
            v1006 = (v1004 <= v1005);
            v12 = 0u;
            v1009 = v319;
            v1010 = 1065353216u;
            while (true) {
                if (v1006) {
                    constant _Buf *_b25 = _BUF(v125);
                    _U4 v1019 = _U4{_ld(_b25->p, 8u), 0u, 0u, 0u};
                    v1020 = as_type<float>(v1019.x);
                    constant _Buf *_b26 = _BUF(v125);
                    _U4 v1023 = _U4{_ld(_b26->p, 12u), 0u, 0u, 0u};
                    v1024 = as_type<float>(v1023.x);
                    constant _Buf *_b27 = _BUF(v125);
                    _U4 v1027 = _U4{_ld(_b27->p, 16u), 0u, 0u, 0u};
                    v1028 = as_type<float>(v1027.x);
                    v13 = 0u;
                    v1036 = v1010;
                    v1039 = v1004;
                    while (true) {
                        _U4 v1044 = _f4(_TEX(_T2fs, v69).read(uint2(v1009, v1039), 0u));
                        float v1045 = as_type<float>(v1044.x);
                        v1047 = uint(1u + v1039);
                        float v1050 = (-0.0f - v1028);
                        float v1052 = fma(v1045, v1050, v1020);
                        float v1055 = (v1052 - v1024);
                        float v1057 = (1.0f / v1055);
                        float v1059 = (v1052 * v1057);
                        bool v1060 = (v1052 == 0.0f);
                        bool v1061 = (v1057 == 0.0f);
                        bool v1062 = (v1060 || v1061);
                        float v1063 = (v1062 ? 0.0f : v1059);
                        uint v1064 = as_type<uint>(v1063);
                        float v1065 = as_type<float>(v1036);
                        float v1066 = fmin(v1063, v1065);
                        uint v1069 = uint(v1064 | v1036);
                        uint v1070 = uint(v1069 & 2147483647u);
                        bool v1071 = (v1070 == 0u);
                        float v1073 = as_type<float>(v1069);
                        float v1074 = (v1071 ? v1073 : v1066);
                        v1075 = as_type<uint>(v1074);
                        bool v1076 = (v1047 > v1005);
                        if (v1076) {
                            v1079 = v1075;
                        } else {
                            uint v1077 = uint(v13 + 1u);
                            bool v1078 = (v1077 < 4096u);
                            if (v1078) {
                                v13 = v1077;
                                v1036 = v1075;
                                v1039 = v1047;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v1079 = v1010;
                }
                v1083 = uint(1u + v1009);
                bool v1084 = (v1083 > v321);
                if (v1084) {
                    v1088 = v1079;
                } else {
                    uint v1085 = uint(v12 + 1u);
                    bool v1086 = (v1085 < 4096u);
                    if (v1086) {
                        v12 = v1085;
                        v1009 = v1083;
                        v1010 = v1079;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v1092 = as_type<float>(v1088);
        float v1093 = fmax(v211, v1092);
        uint v1096 = uint(v212 | v1088);
        uint v1097 = uint(v1096 & 2147483647u);
        bool v1098 = (v1097 == 0u);
        uint v1099 = uint(v212 & v1088);
        float v1100 = as_type<float>(v1099);
        float v1101 = (v1098 ? v1100 : v1093);
        uint v1102 = as_type<uint>(v1101);
        float v1103 = fmin(v1002, v1101);
        uint v1106 = uint(v1003 | v1102);
        uint v1107 = uint(v1106 & 2147483647u);
        bool v1108 = (v1107 == 0u);
        float v1110 = as_type<float>(v1106);
        v1111 = (v1108 ? v1110 : v1103);
        v1112 = as_type<uint>(v1111);
        if (v430) {
            v1199 = 1065353216u;
        } else {
            bool v1113 = (v1004 <= v1005);
            v1115 = (v1113 ? 4294967295u : 0u);
            v14 = 0u;
            v1118 = v321;
            v1122 = 1065353216u;
            while (true) {
                bool v1123 = (4294967295u == v1115);
                if (v1123) {
                    constant _Buf *_b28 = _BUF(v125);
                    _U4 v1129 = _U4{_ld(_b28->p, 8u), 0u, 0u, 0u};
                    v1130 = as_type<float>(v1129.x);
                    constant _Buf *_b29 = _BUF(v125);
                    _U4 v1133 = _U4{_ld(_b29->p, 12u), 0u, 0u, 0u};
                    v1134 = as_type<float>(v1133.x);
                    constant _Buf *_b30 = _BUF(v125);
                    _U4 v1137 = _U4{_ld(_b30->p, 16u), 0u, 0u, 0u};
                    v1138 = as_type<float>(v1137.x);
                    v15 = 0u;
                    v1146 = v1004;
                    v1149 = v1122;
                    while (true) {
                        _U4 v1154 = _f4(_TEX(_T2fs, v69).read(uint2(v1118, v1146), 0u));
                        float v1155 = as_type<float>(v1154.x);
                        v1157 = uint(1u + v1146);
                        float v1160 = (-0.0f - v1138);
                        float v1162 = fma(v1155, v1160, v1130);
                        float v1165 = (v1162 - v1134);
                        float v1167 = (1.0f / v1165);
                        float v1169 = (v1162 * v1167);
                        bool v1170 = (v1162 == 0.0f);
                        bool v1171 = (v1167 == 0.0f);
                        bool v1172 = (v1170 || v1171);
                        float v1173 = (v1172 ? 0.0f : v1169);
                        uint v1174 = as_type<uint>(v1173);
                        float v1175 = as_type<float>(v1149);
                        float v1176 = fmin(v1173, v1175);
                        uint v1179 = uint(v1174 | v1149);
                        uint v1180 = uint(v1179 & 2147483647u);
                        bool v1181 = (v1180 == 0u);
                        float v1183 = as_type<float>(v1179);
                        float v1184 = (v1181 ? v1183 : v1176);
                        v1185 = as_type<uint>(v1184);
                        bool v1186 = (v1157 > v1005);
                        if (v1186) {
                            v1192 = v1185;
                        } else {
                            uint v1187 = uint(v15 + 1u);
                            bool v1188 = (v1187 < 4096u);
                            if (v1188) {
                                v15 = v1187;
                                v1146 = v1157;
                                v1149 = v1185;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v1192 = v1122;
                }
                v1193 = uint(1u + v1118);
                bool v1194 = (v1193 > v429);
                if (v1194) {
                    v1199 = v1192;
                } else {
                    uint v1195 = uint(v14 + 1u);
                    bool v1196 = (v1195 < 4096u);
                    if (v1196) {
                        v14 = v1195;
                        v1118 = v1193;
                        v1122 = v1192;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v1201 = as_type<float>(v1199);
        float v1202 = fmax(v218, v1201);
        uint v1205 = uint(v219 | v1199);
        uint v1206 = uint(v1205 & 2147483647u);
        bool v1207 = (v1206 == 0u);
        uint v1208 = uint(v219 & v1199);
        float v1209 = as_type<float>(v1208);
        float v1210 = (v1207 ? v1209 : v1202);
        uint v1211 = as_type<uint>(v1210);
        float v1212 = fmin(v1111, v1210);
        uint v1215 = uint(v1112 | v1211);
        uint v1216 = uint(v1215 & 2147483647u);
        bool v1217 = (v1216 == 0u);
        float v1219 = as_type<float>(v1215);
        v1220 = (v1217 ? v1219 : v1212);
        v1221 = as_type<uint>(v1220);
        if (v553) {
            v1306 = 1065353216u;
        } else {
            bool v1222 = (v1004 <= v1005);
            v1224 = (v1222 ? 4294967295u : 0u);
            v16 = 0u;
            v1227 = 1065353216u;
            v1230 = v541;
            while (true) {
                bool v1232 = (4294967295u == v1224);
                if (v1232) {
                    constant _Buf *_b31 = _BUF(v125);
                    _U4 v1238 = _U4{_ld(_b31->p, 8u), 0u, 0u, 0u};
                    v1239 = as_type<float>(v1238.x);
                    constant _Buf *_b32 = _BUF(v125);
                    _U4 v1242 = _U4{_ld(_b32->p, 12u), 0u, 0u, 0u};
                    v1243 = as_type<float>(v1242.x);
                    constant _Buf *_b33 = _BUF(v125);
                    _U4 v1246 = _U4{_ld(_b33->p, 16u), 0u, 0u, 0u};
                    v1247 = as_type<float>(v1246.x);
                    v17 = 0u;
                    v1255 = v1227;
                    v1256 = v1004;
                    while (true) {
                        _U4 v1263 = _f4(_TEX(_T2fs, v69).read(uint2(v1230, v1256), 0u));
                        float v1264 = as_type<float>(v1263.x);
                        v1266 = uint(1u + v1256);
                        float v1269 = (-0.0f - v1247);
                        float v1271 = fma(v1264, v1269, v1239);
                        float v1274 = (v1271 - v1243);
                        float v1276 = (1.0f / v1274);
                        float v1278 = (v1271 * v1276);
                        bool v1279 = (v1271 == 0.0f);
                        bool v1280 = (v1276 == 0.0f);
                        bool v1281 = (v1279 || v1280);
                        float v1282 = (v1281 ? 0.0f : v1278);
                        uint v1283 = as_type<uint>(v1282);
                        float v1284 = as_type<float>(v1255);
                        float v1285 = fmin(v1282, v1284);
                        uint v1288 = uint(v1283 | v1255);
                        uint v1289 = uint(v1288 & 2147483647u);
                        bool v1290 = (v1289 == 0u);
                        float v1292 = as_type<float>(v1288);
                        float v1293 = (v1290 ? v1292 : v1285);
                        v1294 = as_type<uint>(v1293);
                        bool v1295 = (v1266 > v1005);
                        if (v1295) {
                            v1298 = v1294;
                        } else {
                            uint v1296 = uint(v17 + 1u);
                            bool v1297 = (v1296 < 4096u);
                            if (v1297) {
                                v17 = v1296;
                                v1255 = v1294;
                                v1256 = v1266;
                                continue;
                            } else {
                                _jmp = 185u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 185u) break;
                } else {
                    v1298 = v1227;
                }
                v1302 = uint(1u + v1230);
                bool v1303 = (v1302 > v552);
                if (v1303) {
                    v1306 = v1298;
                } else {
                    uint v1304 = uint(v16 + 1u);
                    bool v1305 = (v1304 < 4096u);
                    if (v1305) {
                        v16 = v1304;
                        v1227 = v1298;
                        v1230 = v1302;
                        continue;
                    } else {
                        _jmp = 185u; break;
                    }
                }
                break;
            }
            if (_jmp == 185u) break;
        }
        float v1312 = as_type<float>(v1306);
        float v1313 = fmax(v232, v1312);
        uint v1316 = uint(v233 | v1306);
        uint v1317 = uint(v1316 & 2147483647u);
        bool v1318 = (v1317 == 0u);
        uint v1319 = uint(v233 & v1306);
        float v1320 = as_type<float>(v1319);
        float v1321 = (v1318 ? v1320 : v1313);
        uint v1322 = as_type<uint>(v1321);
        float v1323 = fmin(v1220, v1321);
        uint v1326 = uint(v1221 | v1322);
        uint v1327 = uint(v1326 & 2147483647u);
        bool v1328 = (v1327 == 0u);
        float v1330 = as_type<float>(v1326);
        float v1331 = (v1328 ? v1330 : v1323);
        uint v1332 = as_type<uint>(v1331);
        uint v1333 = _lane;
        uint v1336 = uint(v1333 ^ 8u);
        uint v1337 = simd_shuffle(v1332, ushort(v1336));
        _TEX(_T2fw, v49).write(float4(v1331, v1331, v1331, v1331), uint2(v38, v41));
        float v1346 = as_type<float>(v1337);
        float v1347 = fmin(v1331, v1346);
        uint v1350 = uint(v1332 | v1337);
        uint v1351 = uint(v1350 & 2147483647u);
        bool v1352 = (v1351 == 0u);
        float v1354 = as_type<float>(v1350);
        float v1355 = (v1352 ? v1354 : v1347);
        uint v1356 = as_type<uint>(v1355);
        uint v1360 = uint(v1359 & 31u);
        uint v1361 = uint(1u << v1360);
        uint v1362 = uint(v1361 - 1u);
        bool v1363 = (v1359 >= 32u);
        uint v1364 = (v1363 ? 4294967295u : v1362);
        uint v1366 = popcount(v1364);
        uint v1368 = _lane;
        uint v1371 = uint(v1368 ^ 1u);
        uint v1372 = simd_shuffle(v1356, ushort(v1371));
        uint v1373 = uint(v1359 - 32u);
        bool v1374 = (v1359 < 32u);
        uint v1375 = (v1374 ? 0u : v1373);
        uint v1376 = uint(v1375 & 31u);
        uint v1377 = uint(1u << v1376);
        uint v1378 = uint(v1377 - 1u);
        bool v1379 = (v1375 >= 32u);
        uint v1380 = (v1379 ? 4294967295u : v1378);
        uint v1382 = popcount(v1380);
        v1383 = uint(v1382 + v1366);
        uint v1384 = uint(9u & v1383);
        float v1385 = as_type<float>(v1372);
        float v1386 = fmin(v1355, v1385);
        uint v1389 = uint(v1356 | v1372);
        uint v1390 = uint(v1389 & 2147483647u);
        bool v1391 = (v1390 == 0u);
        float v1393 = as_type<float>(v1389);
        v1394 = (v1391 ? v1393 : v1386);
        v1395 = as_type<uint>(v1394);
        bool v1396 = (0u == v1384);
        if (v1396) {
            uint v1397 = uint(v45 + 160u);
            uint v1398 = uint(v1397 >> 5u);
            uint v1416 = uint(v41 >> 1u);
            uint v1418 = uint(v38 >> 1u);
            _TEX(_T2fw, v1398).write(float4(v1394, v1394, v1394, v1394), uint2(v1418, v1416));
        } else {
        }
        uint v1428 = _lane;
        uint v1431 = uint(v1428 ^ 16u);
        uint v1432 = simd_shuffle(v1395, ushort(v1431));
        uint v1433 = uint(27u & v1383);
        float v1434 = as_type<float>(v1432);
        float v1435 = fmin(v1394, v1434);
        uint v1438 = uint(v1395 | v1432);
        uint v1439 = uint(v1438 & 2147483647u);
        bool v1440 = (v1439 == 0u);
        float v1442 = as_type<float>(v1438);
        float v1443 = (v1440 ? v1442 : v1435);
        uint v1444 = as_type<uint>(v1443);
        uint v1448 = uint(v1428 ^ 2u);
        uint v1449 = simd_shuffle(v1444, ushort(v1448));
        float v1450 = as_type<float>(v1449);
        float v1451 = fmin(v1443, v1450);
        uint v1454 = uint(v1444 | v1449);
        uint v1455 = uint(v1454 & 2147483647u);
        bool v1456 = (v1455 == 0u);
        float v1458 = as_type<float>(v1454);
        v1459 = (v1456 ? v1458 : v1451);
        v1460 = as_type<uint>(v1459);
        bool v1461 = (0u == v1433);
        if (v1461) {
            uint v1462 = uint(v45 + 64u);
            uint v1463 = uint(v1462 >> 5u);
            uint v1481 = uint(v41 >> 2u);
            uint v1483 = uint(v38 >> 2u);
            _TEX(_T2fw, v1463).write(float4(v1459, v1459, v1459, v1459), uint2(v1483, v1481));
        } else {
        }
        uint v1490 = _lane;
        uint v1493 = uint(v1490 ^ 4u);
        uint v1494 = simd_shuffle(v1460, ushort(v1493));
        float v1495 = as_type<float>(v1494);
        float v1496 = fmin(v1459, v1495);
        uint v1499 = uint(v1460 | v1494);
        uint v1500 = uint(v1499 & 2147483647u);
        bool v1501 = (v1500 == 0u);
        float v1503 = as_type<float>(v1499);
        v1504 = (v1501 ? v1503 : v1496);
        v1505 = as_type<uint>(v1504);
        bool v1506 = (v1359 == 32u);
        if (v1506) {
            atomic_store_explicit(&_l0[v1510], v1505, memory_order_relaxed);
        } else {
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v1516 = atomic_load_explicit(&_l0[v1510], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool v1518 = (0u == v1383);
        if (v1518) {
            uint v1519 = uint(v45 + 128u);
            uint v1520 = uint(v1519 >> 5u);
            float v1537 = as_type<float>(v1516);
            float v1538 = fmin(v1537, v1504);
            uint v1541 = uint(v1516 | v1505);
            uint v1542 = uint(v1541 & 2147483647u);
            bool v1543 = (v1542 == 0u);
            float v1545 = as_type<float>(v1541);
            float v1546 = (v1543 ? v1545 : v1538);
            uint v1549 = uint(v41 >> 3u);
            uint v1551 = uint(v38 >> 3u);
            _TEX(_T2fw, v1520).write(float4(v1546, v1546, v1546, v1546), uint2(v1551, v1549));
            return;
        } else {
            return;
        }
    } while (false);
    _jmp = 0u;
    return;
}
