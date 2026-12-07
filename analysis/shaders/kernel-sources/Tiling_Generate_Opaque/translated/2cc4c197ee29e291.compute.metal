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
typedef texture2d<uint, access::read_write> _T2uw;
typedef texture_buffer<float, access::read_write> _Tbfw;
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
    threadgroup atomic_uint _l0[129];
    uint v0;
    uint v1;
    uint v2;
    uint v14;
    uint v18;
    uint v23;
    bool v24;
    uint v25;
    uint v37;
    uint v40;
    uint v42;
    uint v44;
    uint v46;
    uint v48;
    uint v54;
    uint v55;
    float v56;
    uint v60;
    bool v61;
    bool v62;
    float v104;
    float v114;
    uint v124;
    uint v126;
    uint v128;
    bool v130;
    bool v131;
    uint v160;
    uint v164;
    uint v196;
    uint v198;
    uint v202;
    uint v205;
    uint v206;
    uint v217;
    uint v310;
    bool v312;
    uint v313;
    uint v314;
    uint v327;
    uint v350;
    bool v351;
    uint v356;
    uint v369;
    uint v372;
    uint v378;
    uint v383;
    bool v387;
    bool v391;
    uint v392;
    uint v393;
    uint v408;
    uint v411;
    uint v418;
    uint v419;
    uint v429;
    uint v436;
    uint v437;
    uint v476;
    uint v523;
    uint v532;
    uint v533;
    uint v548;
    uint v551;
    uint v571;
    uint v578;
    uint v579;
    uint v620;
    float v719;
    uint v743;
    uint v774;
    uint v792;
    uint v793;
    uint v804;
    uint v817;
    uint v824;
    uint v825;
    uint v836;
    uint v843;
    uint v844;
    uint v896;
    uint v911;
    uint v944;
    uint v981;
    uint v993;
    uint v1001;
    uint v1002;
    uint v1003;
    uint v1020;
    uint v1077;
    uint v1078;
    uint v1079;
    uint v1089;
    uint v1090;
    bool v1091;
    uint v1093;
    float v1102;
    float v1103;
    float v1104;
    float v1105;
    v1 = _gid.x;
    v2 = _gid.y;
    uint v3 = _lane;
    atomic_store_explicit(&_l0[128u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v7 = _lane;
    bool v8 = (v7 == 0u);
    uint v9 = (v8 ? 32u : 0u);
    uint v11 = atomic_fetch_add_explicit(&_l0[128u], v9, memory_order_relaxed);
    uint v12 = simd_broadcast_first(v11);
    uint v13 = uint(v12 + v3);
    v14 = uint(v13 % 8u);
    uint v15 = _lane;
    uint v16 = uint(v12 + v15);
    uint v17 = uint(v16 / 8u);
    v18 = uint(v17 % 8u);
    uint v19 = uint(v18 | v14);
    _U4 v22 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v23 = v22.y;
    v24 = (0u == v19);
    v25 = (v24 ? 0u : v19);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v46 = v22.x;
    _U4 v163 = _U4{_ab.ud[8], _ab.ud[9], _ab.ud[10], _ab.ud[11]};
    v164 = v163.y;
    uint v376 = _lane;
    uint v377 = uint(v12 + v376);
    v378 = uint(v377 & 63u);
    if (v24) {
        uint v28 = uint(v25 >> 2u);
        atomic_store_explicit(&_l0[v28], v25, memory_order_relaxed);
        uint v31 = uint(v25 + 4u);
        uint v32 = uint(v31 >> 2u);
        atomic_store_explicit(&_l0[v32], v25, memory_order_relaxed);
    } else {
    }
    uint v36 = uint(v1 << 3u);
    v37 = uint(v36 + v14);
    uint v39 = uint(v2 << 3u);
    v40 = uint(v39 + v18);
    v42 = uint(v37 << 1u);
    v44 = uint(v40 << 1u);
    uint v47 = uint(v46 + 4128u);
    v48 = uint(v47 >> 5u);
    constant _Buf *_b1 = _BUF(v48);
    _U4 v51 = _U4{_ld(_b1->p, 3u * 16u), _ld(_b1->p, 3u * 16u + 4u), _ld(_b1->p, 3u * 16u + 8u), _ld(_b1->p, 3u * 16u + 12u)};
    uint v52 = v51.x;
    uint v53 = v51.y;
    v54 = v51.z;
    v55 = v51.w;
    v56 = as_type<float>(v52);
    uint v57 = uint(v56);
    float v58 = as_type<float>(v53);
    uint v59 = uint(v58);
    v60 = simd_broadcast_first(v57);
    v61 = (v59 > v44);
    v62 = (v60 > v42);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v64 = (v62 != true);
    bool v65 = (v61 ? v64 : true);
    if (v65) {
    } else {
        float v66 = float(v40);
        uint v68 = uint(v23 + 32u);
        uint v69 = uint(v68 >> 5u);
        float v87 = float(v37);
        float v89 = as_type<float>(v55);
        float v91 = (v89 + v89);
        float v94 = (0.5f + v66);
        float v97 = (0.5f + v87);
        float v100 = (v94 * v91);
        bool v101 = (v94 == 0.0f);
        bool v102 = (v91 == 0.0f);
        bool v103 = (v101 || v102);
        v104 = (v103 ? 0.0f : v100);
        float v106 = as_type<float>(v54);
        float v108 = (v106 + v106);
        float v110 = (v97 * v108);
        bool v111 = (v97 == 0.0f);
        bool v112 = (v108 == 0.0f);
        bool v113 = (v111 || v112);
        v114 = (v113 ? 0.0f : v110);
        _U4 v120 = _f4(_TEX(_T2fs, v69).gather(_ab.ss[0].s, float2(v114, v104), int2(0), component::y));
        float v121 = as_type<float>(v120.x);
        uint v122 = as_type<uint>(v121);
        float v123 = as_type<float>(v120.y);
        v124 = as_type<uint>(v123);
        float v125 = as_type<float>(v120.z);
        v126 = as_type<uint>(v125);
        float v127 = as_type<float>(v120.w);
        v128 = as_type<uint>(v127);
        uint v129 = uint(4u & v122);
        v130 = (0u != v122);
        v131 = (0u == v129);
        bool v132 = (v130 && v131);
        if (v132) {
            v160 = 4294967295u;
        } else {
            uint v133 = uint(4u & v124);
            bool v134 = (0u != v124);
            bool v135 = (0u == v133);
            bool v136 = (v135 != true);
            bool v137 = (v134 ? v136 : true);
            bool v138 = (v131 ? false : v137);
            bool v139 = (v130 ? v138 : v137);
            uint v140 = uint(4u & v126);
            uint v141 = (v139 ? v140 : 4294967295u);
            uint v142 = uint(4u & v128);
            uint v143 = (v139 ? v142 : v124);
            bool v144 = (0u != v126);
            bool v145 = (0u != v128);
            bool v146 = (0u == v141);
            bool v147 = (0u == v143);
            bool v148 = (v145 && v147);
            bool v149 = (v146 || v147);
            bool v150 = (v145 ? v149 : v146);
            bool v151 = (v144 ? v150 : v148);
            bool v152 = (v135 ? false : v151);
            bool v153 = (v134 ? v152 : v151);
            bool v154 = (v131 ? false : v153);
            bool v155 = (v130 ? v154 : v153);
            bool v156 = (v62 && v155);
            bool v157 = (v61 && v156);
            uint v158 = (v157 ? 4294967295u : 0u);
            uint v159 = (v139 ? v158 : 4294967295u);
            v160 = v159;
        }
        bool v162 = (4294967295u == v160);
        if (v162) {
            bool v165 = (v164 != 0u);
            atomic_store_explicit(&_l0[1u], 1u, memory_order_relaxed);
            if (v165) {
            } else {
                uint v170 = uint(v46 + 2272u);
                uint v171 = uint(v170 >> 5u);
                _U4 v194 = _f4(_TEX(_T2fs, v171).gather(_ab.ss[0].s, float2(v114, v104), int2(0), component::w));
                float v195 = as_type<float>(v194.x);
                v196 = as_type<uint>(v195);
                float v197 = as_type<float>(v194.y);
                v198 = as_type<uint>(v197);
                float v199 = as_type<float>(v194.z);
                uint v200 = as_type<uint>(v199);
                float v201 = as_type<float>(v194.w);
                v202 = as_type<uint>(v201);
                v0 = 0u;
                v205 = 0u;
                v206 = v200;
                while (true) {
                    float v209 = as_type<float>(v206);
                    float v210 = (255.0f * v209);
                    bool v212 = (v209 == 0.0f);
                    float v214 = (v212 ? 0.0f : v210);
                    uint v216 = uint(v214);
                    v217 = uint(31u & v216);
                    bool v218 = (0u != v217);
                    if (v218) {
                        bool v219 = (1u != v217);
                        if (v219) {
                            bool v220 = (2u != v217);
                            if (v220) {
                                bool v221 = (3u != v217);
                                if (v221) {
                                    bool v222 = (4u != v217);
                                    if (v222) {
                                        bool v223 = (5u != v217);
                                        if (v223) {
                                            bool v224 = (6u != v217);
                                            if (v224) {
                                                bool v225 = (7u != v217);
                                                if (v225) {
                                                    bool v226 = (8u != v217);
                                                    if (v226) {
                                                        bool v227 = (9u != v217);
                                                        if (v227) {
                                                            bool v228 = (10u != v217);
                                                            if (v228) {
                                                                bool v229 = (11u != v217);
                                                                if (v229) {
                                                                    bool v230 = (12u != v217);
                                                                    if (v230) {
                                                                        bool v231 = (28u != v217);
                                                                        if (v231) {
                                                                            bool v232 = (29u != v217);
                                                                            if (v232) {
                                                                                bool v233 = (13u != v217);
                                                                                if (v233) {
                                                                                    bool v234 = (14u != v217);
                                                                                    if (v234) {
                                                                                        bool v235 = (15u != v217);
                                                                                        if (v235) {
                                                                                            bool v236 = (16u != v217);
                                                                                            if (v236) {
                                                                                                bool v237 = (17u != v217);
                                                                                                if (v237) {
                                                                                                    bool v238 = (18u != v217);
                                                                                                    if (v238) {
                                                                                                        bool v239 = (19u != v217);
                                                                                                        if (v239) {
                                                                                                            bool v240 = (20u != v217);
                                                                                                            if (v240) {
                                                                                                                bool v241 = (21u != v217);
                                                                                                                if (v241) {
                                                                                                                    bool v242 = (22u != v217);
                                                                                                                    if (v242) {
                                                                                                                        bool v243 = (23u != v217);
                                                                                                                        if (v243) {
                                                                                                                            bool v244 = (24u != v217);
                                                                                                                            uint v245 = (v244 ? 33280u : 32832u);
                                                                                                                            bool v246 = (25u != v217);
                                                                                                                            bool v247 = (27u == v217);
                                                                                                                            bool v248 = (v244 && v246);
                                                                                                                            bool v249 = (v246 && v247);
                                                                                                                            bool v250 = (v244 && v249);
                                                                                                                            uint v277 = (v250 ? 135184u : 0u);
                                                                                                                            uint v278 = (v248 ? v277 : v245);
                                                                                                                            bool v279 = (26u != v217);
                                                                                                                            bool v280 = (v246 && v279);
                                                                                                                            bool v281 = (v244 && v280);
                                                                                                                            uint v308 = (v281 ? v278 : 135168u);
                                                                                                                            uint v309 = (v248 ? v308 : v245);
                                                                                                                            v310 = v309;
                                                                                                                        } else {
                                                                                                                            v310 = 576u;
                                                                                                                        }
                                                                                                                    } else {
                                                                                                                        v310 = 1570u;
                                                                                                                    }
                                                                                                                } else {
                                                                                                                    v310 = 1058u;
                                                                                                                }
                                                                                                            } else {
                                                                                                                v310 = 10u;
                                                                                                            }
                                                                                                        } else {
                                                                                                            v310 = 44u;
                                                                                                        }
                                                                                                    } else {
                                                                                                        v310 = 12u;
                                                                                                    }
                                                                                                } else {
                                                                                                    v310 = 4097u;
                                                                                                }
                                                                                            } else {
                                                                                                v310 = 3u;
                                                                                            }
                                                                                        } else {
                                                                                            v310 = 98305u;
                                                                                        }
                                                                                    } else {
                                                                                        v310 = 32769u;
                                                                                    }
                                                                                } else {
                                                                                    v310 = 5u;
                                                                                }
                                                                            } else {
                                                                                v310 = 8224u;
                                                                            }
                                                                        } else {
                                                                            v310 = 262144u;
                                                                        }
                                                                    } else {
                                                                        v310 = 98304u;
                                                                    }
                                                                } else {
                                                                    v310 = 32768u;
                                                                }
                                                            } else {
                                                                v310 = 16384u;
                                                            }
                                                        } else {
                                                            v310 = 512u;
                                                        }
                                                    } else {
                                                        v310 = 4096u;
                                                    }
                                                } else {
                                                    v310 = 8u;
                                                }
                                            } else {
                                                v310 = 128u;
                                            }
                                        } else {
                                            v310 = 16u;
                                        }
                                    } else {
                                        v310 = 64u;
                                    }
                                } else {
                                    v310 = 2u;
                                }
                            } else {
                                v310 = 4u;
                            }
                        } else {
                            v310 = 1u;
                        }
                    } else {
                        v310 = 0u;
                    }
                    uint v311 = uint(12u & v310);
                    v312 = (4u == v311);
                    v313 = (v312 ? 1u : v311);
                    v314 = (v312 ? 0u : v217);
                    if (v312) {
                        uint v316 = uint(v314 >> 2u);
                        atomic_store_explicit(&_l0[v316], v313, memory_order_relaxed);
                    } else {
                    }
                    bool v319 = (v312 != true);
                    uint v320 = (v319 ? 0u : v313);
                    uint v322 = uint(v320 >> 2u);
                    uint v324 = atomic_load_explicit(&_l0[v322], memory_order_relaxed);
                    uint v325 = (v319 ? v324 : v313);
                    bool v326 = (0u != v325);
                    if (v326) {
                    } else {
                        v327 = uint(v205 + 1u);
                        bool v328 = (int(v327) > int(3u));
                        if (v328) {
                        } else {
                            bool v329 = (v327 == 2u);
                            bool v330 = (v327 == 3u);
                            uint v332 = (v329 ? v196 : v202);
                            uint v334 = (v330 ? v198 : v332);
                            uint v335 = uint(v0 + 1u);
                            bool v336 = (v335 < 4096u);
                            if (v336) {
                                v0 = v335;
                                v205 = v327;
                                v206 = v334;
                                continue;
                            } else {
                                return;
                            }
                        }
                    }
                    break;
                }
            }
        } else {
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v350 = atomic_load_explicit(&_l0[1u], memory_order_relaxed);
    v351 = (0u != v350);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v353 = (v351 != true);
    bool v354 = (v24 ? v353 : true);
    v387 = (v24 && v351);
    _U4 v388 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
    uint v389 = v388.x;
    v391 = (v378 >= 32u);
    v392 = (v391 ? 0u : v389);
    v393 = (v391 ? v389 : 0u);
    if (v354) {
        v1001 = v42;
        v1002 = v44;
        v1003 = v350;
    } else {
        uint v355 = uint(v23 + 128u);
        v356 = uint(v355 >> 5u);
        constant _Buf *_b2 = _BUF(v48);
        _U4 v365 = _U4{_ld(_b2->p, 0u * 16u), _ld(_b2->p, 0u * 16u + 4u), _ld(_b2->p, 0u * 16u + 8u), _ld(_b2->p, 0u * 16u + 12u)};
        uint v366 = v365.x;
        uint v368 = uint(v40 << 16u);
        v369 = uint(v368 | v37);
        uint v371 = uint(v40 << 17u);
        v372 = uint(v371 | v42);
        float v373 = as_type<float>(v366);
        bool v375 = (v373 >= v56);
        if (v375) {
        } else {
            uint v379 = uint(v378 & 31u);
            uint v380 = uint(1u << v379);
            uint v381 = uint(v380 - 1u);
            v383 = (v391 ? 4294967295u : v381);
            uint v385 = popcount(v383);
            uint v394 = _fbl(v392);
            uint v395 = _fbl(v393);
            uint v396 = uint(v395 + 32u);
            bool v397 = (v393 == 0u);
            uint v398 = (v397 ? v395 : v396);
            bool v399 = (v392 != 0u);
            uint v400 = (v399 ? v394 : v398);
            uint v401 = uint(v378 - 32u);
            bool v402 = (v378 < 32u);
            uint v403 = (v402 ? 0u : v401);
            uint v404 = uint(v403 & 31u);
            uint v405 = uint(1u << v404);
            uint v406 = uint(v405 - 1u);
            bool v407 = (v403 >= 32u);
            v408 = (v407 ? 4294967295u : v406);
            uint v410 = popcount(v408);
            v411 = uint(v410 + v385);
            bool v412 = (v400 == v411);
            _U4 v414 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
            uint v415 = v414.x;
            v418 = (v391 ? 0u : v415);
            v419 = (v391 ? v415 : 0u);
            if (v412) {
                uint v420 = popcount(v418);
                uint v421 = popcount(v419);
                uint v422 = uint(v420 + v421);
                constant _Buf *_b3 = _BUF(v356);
                uint v428 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b3->p + (64u & ~3u)), v422, memory_order_relaxed);
                v429 = v428;
            } else {
                v429 = 0u;
            }
            uint v430 = simd_broadcast_first(v429);
            _U4 v432 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
            uint v433 = v432.x;
            v436 = (v391 ? 0u : v433);
            v437 = (v391 ? v433 : 0u);
            uint v443 = uint(v436 & v383);
            uint v444 = popcount(v443);
            uint v462 = uint(v437 & v408);
            uint v463 = popcount(v462);
            uint v464 = uint(v463 + v444);
            v476 = uint(v430 + v464);
            uint v483 = _fbl(v436);
            uint v484 = _fbl(v437);
            uint v485 = uint(v484 + 32u);
            bool v486 = (v437 == 0u);
            uint v487 = (v486 ? v484 : v485);
            bool v488 = (v436 != 0u);
            uint v489 = (v488 ? v483 : v487);
            bool v490 = (v489 == v411);
            if (v490) {
                uint v491 = popcount(v436);
                uint v492 = popcount(v437);
                uint v493 = uint(v491 + v492);
                uint v496 = uint(v493 << 1u);
                constant _Buf *_b4 = _BUF(v356);
                uint v502 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b4->p + (96u & ~3u)), v496, memory_order_relaxed);
            } else {
            }
            uint v504 = uint(v23 + 256u);
            uint v505 = uint(v504 >> 5u);
            float v510 = as_type<float>(v369);
            _TEX(_Tbfw, v505).write(float4(v510, v510, v510, v510), uint(v476));
        }
        uint v519 = uint(v378 & 31u);
        uint v520 = uint(1u << v519);
        uint v521 = uint(v520 - 1u);
        v523 = (v391 ? 4294967295u : v521);
        uint v525 = popcount(v523);
        _U4 v528 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
        uint v529 = v528.x;
        v532 = (v391 ? 0u : v529);
        v533 = (v391 ? v529 : 0u);
        uint v534 = _fbl(v532);
        uint v535 = _fbl(v533);
        uint v536 = uint(v535 + 32u);
        bool v537 = (v533 == 0u);
        uint v538 = (v537 ? v535 : v536);
        bool v539 = (v532 != 0u);
        uint v540 = (v539 ? v534 : v538);
        uint v541 = uint(v378 - 32u);
        bool v542 = (v378 < 32u);
        uint v543 = (v542 ? 0u : v541);
        uint v544 = uint(v543 & 31u);
        uint v545 = uint(1u << v544);
        uint v546 = uint(v545 - 1u);
        bool v547 = (v543 >= 32u);
        v548 = (v547 ? 4294967295u : v546);
        uint v550 = popcount(v548);
        v551 = uint(v550 + v525);
        bool v552 = (v540 == v551);
        if (v552) {
            uint v559 = popcount(v532);
            uint v560 = popcount(v533);
            uint v561 = uint(v559 + v560);
            uint v564 = uint(v561 << 2u);
            constant _Buf *_b5 = _BUF(v356);
            uint v570 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b5->p + (0u & ~3u)), v564, memory_order_relaxed);
            v571 = v570;
        } else {
            v571 = 0u;
        }
        uint v572 = simd_broadcast_first(v571);
        _U4 v574 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
        uint v575 = v574.x;
        v578 = (v391 ? 0u : v575);
        v579 = (v391 ? v575 : 0u);
        uint v585 = uint(v578 & v523);
        uint v586 = popcount(v585);
        uint v604 = uint(v579 & v548);
        uint v605 = popcount(v604);
        uint v606 = uint(v605 + v586);
        uint v619 = uint(v606 << 2u);
        v620 = uint(v619 + v572);
        uint v627 = _fbl(v578);
        uint v628 = _fbl(v579);
        uint v629 = uint(v628 + 32u);
        bool v630 = (v579 == 0u);
        uint v631 = (v630 ? v628 : v629);
        bool v632 = (v578 != 0u);
        uint v633 = (v632 ? v627 : v631);
        bool v634 = (v633 == v551);
        if (v634) {
            uint v635 = popcount(v578);
            uint v636 = popcount(v579);
            uint v637 = uint(v635 + v636);
            uint v640 = uint(v637 << 3u);
            constant _Buf *_b6 = _BUF(v356);
            uint v646 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b6->p + (32u & ~3u)), v640, memory_order_relaxed);
        } else {
        }
        uint v648 = uint(v23 + 384u);
        uint v649 = uint(v648 >> 5u);
        uint v666 = uint(v23 + 416u);
        uint v667 = uint(v666 >> 5u);
        uint v684 = uint(v23 + 352u);
        uint v685 = uint(v684 >> 5u);
        uint v691 = uint(v620 >> 2u);
        uint v692 = uint(v23 + 64u);
        uint v693 = uint(v692 >> 5u);
        uint v699 = uint(v40 >> 3u);
        uint v702 = uint(v40 >> 8u);
        uint v708 = uint(v702 & 8388607u);
        uint v711 = uint(v40 >> 5u);
        uint v717 = uint(v711 & 67108863u);
        bool v718 = (v164 != 0u);
        v719 = as_type<float>(v372);
        _TEX(_Tbfw, v685).write(float4(v719, v719, v719, v719), uint(v691));
        uint v726 = uint(v37 >> 6u);
        uint v732 = uint(v726 & 7u);
        uint v733 = uint(v699 & 24u);
        uint v734 = uint(v733 | v732);
        uint v737 = uint(v37 >> 9u);
        v743 = uint(v737 & 4194303u);
        uint v744 = uint(v734 & 31u);
        uint v745 = uint(1u << v744);
        uint v750 = uint(_TEX(_T2uw, v667).atomic_fetch_or(uint2(v743, v708), uint4(v745)).x);
        uint v752 = uint(v37 >> 3u);
        uint v753 = uint(24u & v40);
        uint v754 = uint(v752 & 7u);
        uint v755 = uint(v754 | v753);
        uint v764 = uint(v726 & 33554431u);
        uint v765 = uint(v755 & 31u);
        uint v766 = uint(1u << v765);
        uint v771 = uint(_TEX(_T2uw, v649).atomic_fetch_or(uint2(v764, v717), uint4(v766)).x);
        constant _Buf *_b7 = _BUF(v693);
        _st(_b7->p, 4u, 1u);
        _U4 v788 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
        uint v789 = v788.x;
        v792 = (v391 ? 0u : v789);
        v793 = (v391 ? v789 : 0u);
        if (v718) {
            v1001 = 1u;
            v1002 = v369;
            v1003 = v743;
        } else {
            uint v773 = uint(v23 + 320u);
            v774 = uint(v773 >> 5u);
            uint v794 = _fbl(v792);
            uint v795 = _fbl(v793);
            uint v796 = uint(v795 + 32u);
            bool v797 = (v793 == 0u);
            uint v798 = (v797 ? v795 : v796);
            bool v799 = (v792 != 0u);
            uint v800 = (v799 ? v794 : v798);
            v804 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
            v817 = uint(v804 << 5u);
            bool v818 = (v800 == v551);
            _U4 v820 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
            uint v821 = v820.x;
            v824 = (v391 ? 0u : v821);
            v825 = (v391 ? v821 : 0u);
            if (v818) {
                uint v826 = popcount(v824);
                uint v827 = popcount(v825);
                uint v828 = uint(v826 + v827);
                constant _Buf *_b8 = _BUF(v774);
                uint v835 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b8->p + (v817 & ~3u)), v828, memory_order_relaxed);
                v836 = v835;
            } else {
                v836 = 0u;
            }
            uint v837 = simd_broadcast_first(v836);
            _U4 v839 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
            uint v840 = v839.x;
            v843 = (v391 ? 0u : v840);
            v844 = (v391 ? v840 : 0u);
            uint v850 = uint(v843 & v523);
            uint v851 = popcount(v850);
            uint v867 = _fbl(v843);
            uint v868 = _fbl(v844);
            uint v869 = uint(v868 + 32u);
            bool v870 = (v844 == 0u);
            uint v871 = (v870 ? v868 : v869);
            bool v872 = (v843 != 0u);
            uint v873 = (v872 ? v867 : v871);
            uint v882 = uint(v844 & v548);
            uint v883 = popcount(v882);
            uint v884 = uint(v883 + v851);
            v896 = uint(v837 + v884);
            bool v897 = (v873 == v551);
            if (v897) {
                uint v898 = popcount(v843);
                uint v899 = popcount(v844);
                uint v900 = uint(v898 + v899);
                uint v903 = uint(v900 << 2u);
                uint v905 = uint(64u + v817);
                constant _Buf *_b9 = _BUF(v774);
                uint v910 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b9->p + (v905 & ~3u)), v903, memory_order_relaxed);
                v911 = v910;
            } else {
                v911 = 0u;
            }
            _U4 v913 = _U4{uint(ulong(simd_ballot(v387))), 0u, 0u, 0u};
            uint v914 = v913.x;
            uint v917 = (v391 ? 0u : v914);
            uint v918 = (v391 ? v914 : 0u);
            uint v924 = uint(v917 & v523);
            uint v925 = popcount(v924);
            uint v927 = simd_broadcast_first(v911);
            bool v928 = (0u == v804);
            uint v937 = uint(v918 & v548);
            uint v938 = popcount(v937);
            uint v939 = uint(v938 + v925);
            uint v941 = uint(v939 << 2u);
            uint v942 = uint(v941 + v927);
            v944 = uint(v942 >> 2u);
            if (v928) {
                uint v957 = uint(v23 + 160u);
                uint v958 = uint(v957 >> 5u);
                uint v963 = uint(v23 + 288u);
                uint v964 = uint(v963 >> 5u);
                v981 = v958;
                v993 = v964;
            } else {
                uint v945 = uint(v23 + 224u);
                uint v946 = uint(v945 >> 5u);
                uint v951 = uint(v23 + 96u);
                uint v952 = uint(v951 >> 5u);
                v981 = v946;
                v993 = v952;
            }
            _TEX(_Tbfw, v981).write(float4(v719, v719, v719, v719), uint(v944));
            float v996 = as_type<float>(v369);
            _TEX(_Tbfw, v993).write(float4(v996, v996, v996, v996), uint(v896));
            v1001 = v944;
            v1002 = v369;
            v1003 = v369;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v387) {
        v1077 = v1001;
        v1078 = v1002;
        v1079 = v1003;
    } else {
        bool v1011 = (v62 ? v351 : true);
        bool v1012 = (v61 ? v1011 : true);
        if (v1012) {
            v1077 = v1001;
            v1078 = v1002;
            v1079 = v1003;
        } else {
            constant _Buf *_b10 = _BUF(v48);
            _U4 v1017 = _U4{_ld(_b10->p, 0u * 16u), _ld(_b10->p, 0u * 16u + 4u), _ld(_b10->p, 0u * 16u + 8u), _ld(_b10->p, 0u * 16u + 12u)};
            uint v1018 = v1017.x;
            uint v1019 = uint(v23 + 448u);
            v1020 = uint(v1019 >> 5u);
            float v1037 = as_type<float>(v1018);
            bool v1039 = (v1037 < v56);
            bool v1040 = (v1037 > v56);
            bool v1041 = (v1039 || v1040);
            if (v1041) {
                _TEX(_T2fw, v1020).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v37, v40));
                v1077 = 4294967295u;
                v1078 = 4294967295u;
                v1079 = 4294967295u;
            } else {
                uint v1042 = uint(1u | v1001);
                uint v1043 = uint(1u | v1002);
                _TEX(_T2fw, v1020).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v1001, v1002));
                _TEX(_T2fw, v1020).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v1042, v1002));
                _TEX(_T2fw, v1020).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v1042, v1043));
                _TEX(_T2fw, v1020).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v1001, v1043));
                v1077 = v1001;
                v1078 = v1002;
                v1079 = 4294967295u;
            }
        }
    }
    constant _Buf *_b11 = _BUF(v48);
    _U4 v1084 = _U4{_ld(_b11->p, 49u * 16u), _ld(_b11->p, 49u * 16u + 4u), _ld(_b11->p, 49u * 16u + 8u), _ld(_b11->p, 49u * 16u + 12u)};
    uint v1085 = v1084.z;
    uint v1087 = uint(v60 >> 1u);
    v1089 = uint(v1087 * v40);
    v1090 = uint(v1089 + v37);
    v1091 = (v1085 > v1090);
    uint v1092 = uint(v23 + 192u);
    v1093 = uint(v1092 >> 5u);
    uint v1098 = (v1091 ? 0u : v1089);
    uint v1099 = (v1091 ? 0u : v1077);
    uint v1100 = (v1091 ? 0u : v1078);
    uint v1101 = (v1091 ? 0u : v1079);
    v1102 = as_type<float>(v1098);
    v1103 = as_type<float>(v1099);
    v1104 = as_type<float>(v1100);
    v1105 = as_type<float>(v1101);
    if (v1091) {
        _TEX(_Tbfw, v1093).write(float4(v1102, v1103, v1104, v1105), uint(v1090));
    } else {
    }
    return;
}
