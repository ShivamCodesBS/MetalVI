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
    uint ud[8];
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
    uint v13;
    uint v17;
    uint v22;
    bool v23;
    uint v24;
    uint v32;
    uint v35;
    uint v37;
    uint v39;
    uint v41;
    uint v43;
    uint v49;
    uint v50;
    float v51;
    uint v55;
    bool v56;
    bool v57;
    uint v128;
    uint v129;
    uint v143;
    bool v144;
    uint v148;
    uint v161;
    uint v167;
    uint v172;
    uint v178;
    bool v179;
    bool v183;
    uint v184;
    uint v185;
    uint v200;
    uint v203;
    uint v210;
    uint v211;
    uint v221;
    uint v228;
    uint v229;
    uint v281;
    uint v316;
    uint v325;
    uint v326;
    uint v341;
    uint v344;
    uint v364;
    uint v371;
    uint v372;
    uint v426;
    uint v565;
    uint v566;
    uint v567;
    uint v581;
    uint v638;
    uint v639;
    uint v640;
    uint v650;
    uint v651;
    bool v652;
    uint v654;
    float v663;
    float v664;
    float v665;
    float v666;
    v0 = _gid.x;
    v1 = _gid.y;
    uint v2 = _lane;
    atomic_store_explicit(&_l0[128u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v6 = _lane;
    bool v7 = (v6 == 0u);
    uint v8 = (v7 ? 32u : 0u);
    uint v10 = atomic_fetch_add_explicit(&_l0[128u], v8, memory_order_relaxed);
    uint v11 = simd_broadcast_first(v10);
    uint v12 = uint(v11 + v2);
    v13 = uint(v12 % 8u);
    uint v14 = _lane;
    uint v15 = uint(v11 + v14);
    uint v16 = uint(v15 / 8u);
    v17 = uint(v16 % 8u);
    uint v18 = uint(v17 | v13);
    _U4 v21 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v22 = v21.y;
    v23 = (0u == v18);
    v24 = (v23 ? 0u : v18);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v41 = v21.x;
    uint v165 = _lane;
    uint v166 = uint(v11 + v165);
    v167 = uint(v166 & 63u);
    if (v23) {
        uint v27 = uint(v24 >> 2u);
        atomic_store_explicit(&_l0[v27], v24, memory_order_relaxed);
    } else {
    }
    uint v31 = uint(v0 << 3u);
    v32 = uint(v31 + v13);
    uint v34 = uint(v1 << 3u);
    v35 = uint(v34 + v17);
    v37 = uint(v32 << 1u);
    v39 = uint(v35 << 1u);
    uint v42 = uint(v41 + 4128u);
    v43 = uint(v42 >> 5u);
    constant _Buf *_b1 = _BUF(v43);
    _U4 v46 = _U4{_ld(_b1->p, 4u * 16u), _ld(_b1->p, 4u * 16u + 4u), _ld(_b1->p, 4u * 16u + 8u), _ld(_b1->p, 4u * 16u + 12u)};
    uint v47 = v46.x;
    uint v48 = v46.y;
    v49 = v46.z;
    v50 = v46.w;
    v51 = as_type<float>(v47);
    uint v52 = uint(v51);
    float v53 = as_type<float>(v48);
    uint v54 = uint(v53);
    v55 = simd_broadcast_first(v52);
    v56 = (v54 > v39);
    v57 = (v55 > v37);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v59 = (v57 != true);
    bool v60 = (v56 ? v59 : true);
    if (v60) {
    } else {
        float v61 = float(v35);
        uint v63 = uint(v41 + 3744u);
        uint v64 = uint(v63 >> 5u);
        float v82 = float(v32);
        float v84 = as_type<float>(v50);
        float v86 = (v84 + v84);
        float v89 = (0.5f + v61);
        float v92 = (0.5f + v82);
        float v95 = (v89 * v86);
        bool v96 = (v89 == 0.0f);
        bool v97 = (v86 == 0.0f);
        bool v98 = (v96 || v97);
        float v99 = (v98 ? 0.0f : v95);
        float v101 = as_type<float>(v49);
        float v103 = (v101 + v101);
        float v105 = (v92 * v103);
        bool v106 = (v92 == 0.0f);
        bool v107 = (v103 == 0.0f);
        bool v108 = (v106 || v107);
        float v109 = (v108 ? 0.0f : v105);
        _U4 v115 = _f4(_TEX(_T2fs, v64).gather(_ab.ss[0].s, float2(v109, v99), int2(0), component::x));
        float v116 = as_type<float>(v115.x);
        uint v117 = as_type<uint>(v116);
        float v118 = as_type<float>(v115.y);
        uint v119 = as_type<uint>(v118);
        float v120 = as_type<float>(v115.z);
        uint v121 = as_type<uint>(v120);
        float v122 = as_type<float>(v115.w);
        uint v123 = as_type<uint>(v122);
        uint v124 = uint(v117 | v119);
        uint v125 = uint(v124 | v121);
        uint v126 = uint(v125 | v123);
        bool v127 = (0u != v126);
        v128 = (v127 ? 0u : v126);
        v129 = (v127 ? 1u : v119);
        if (v127) {
            uint v131 = uint(v128 >> 2u);
            atomic_store_explicit(&_l0[v131], v129, memory_order_relaxed);
        } else {
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v143 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
    v144 = (0u != v143);
    bool v145 = (v144 != true);
    bool v146 = (v23 ? v145 : true);
    v179 = (v23 && v144);
    _U4 v180 = _U4{uint(ulong(simd_ballot(v179))), 0u, 0u, 0u};
    uint v181 = v180.x;
    v183 = (v167 >= 32u);
    v184 = (v183 ? 0u : v181);
    v185 = (v183 ? v181 : 0u);
    if (v146) {
        v565 = v37;
        v566 = v39;
        v567 = v143;
    } else {
        uint v147 = uint(v22 + 128u);
        v148 = uint(v147 >> 5u);
        constant _Buf *_b2 = _BUF(v43);
        _U4 v157 = _U4{_ld(_b2->p, 1u * 16u), _ld(_b2->p, 1u * 16u + 4u), _ld(_b2->p, 1u * 16u + 8u), _ld(_b2->p, 1u * 16u + 12u)};
        uint v158 = v157.x;
        uint v160 = uint(v35 << 17u);
        v161 = uint(v160 | v37);
        float v162 = as_type<float>(v158);
        bool v164 = (v162 >= v51);
        if (v164) {
        } else {
            uint v168 = uint(v167 & 31u);
            uint v169 = uint(1u << v168);
            uint v170 = uint(v169 - 1u);
            v172 = (v183 ? 4294967295u : v170);
            uint v174 = popcount(v172);
            uint v177 = uint(v35 << 16u);
            v178 = uint(v177 | v32);
            uint v186 = _fbl(v184);
            uint v187 = _fbl(v185);
            uint v188 = uint(v187 + 32u);
            bool v189 = (v185 == 0u);
            uint v190 = (v189 ? v187 : v188);
            bool v191 = (v184 != 0u);
            uint v192 = (v191 ? v186 : v190);
            uint v193 = uint(v167 - 32u);
            bool v194 = (v167 < 32u);
            uint v195 = (v194 ? 0u : v193);
            uint v196 = uint(v195 & 31u);
            uint v197 = uint(1u << v196);
            uint v198 = uint(v197 - 1u);
            bool v199 = (v195 >= 32u);
            v200 = (v199 ? 4294967295u : v198);
            uint v202 = popcount(v200);
            v203 = uint(v202 + v174);
            bool v204 = (v192 == v203);
            _U4 v206 = _U4{uint(ulong(simd_ballot(v179))), 0u, 0u, 0u};
            uint v207 = v206.x;
            v210 = (v183 ? 0u : v207);
            v211 = (v183 ? v207 : 0u);
            if (v204) {
                uint v212 = popcount(v210);
                uint v213 = popcount(v211);
                uint v214 = uint(v212 + v213);
                constant _Buf *_b3 = _BUF(v148);
                uint v220 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b3->p + (64u & ~3u)), v214, memory_order_relaxed);
                v221 = v220;
            } else {
                v221 = 0u;
            }
            uint v222 = simd_broadcast_first(v221);
            _U4 v224 = _U4{uint(ulong(simd_ballot(v179))), 0u, 0u, 0u};
            uint v225 = v224.x;
            v228 = (v183 ? 0u : v225);
            v229 = (v183 ? v225 : 0u);
            uint v235 = uint(v228 & v172);
            uint v236 = popcount(v235);
            uint v252 = _fbl(v228);
            uint v253 = _fbl(v229);
            uint v254 = uint(v253 + 32u);
            bool v255 = (v229 == 0u);
            uint v256 = (v255 ? v253 : v254);
            bool v257 = (v228 != 0u);
            uint v258 = (v257 ? v252 : v256);
            uint v267 = uint(v229 & v200);
            uint v268 = popcount(v267);
            uint v269 = uint(v268 + v236);
            v281 = uint(v222 + v269);
            bool v282 = (v258 == v203);
            if (v282) {
                uint v283 = popcount(v228);
                uint v284 = popcount(v229);
                uint v285 = uint(v283 + v284);
                uint v288 = uint(v285 << 1u);
                constant _Buf *_b4 = _BUF(v148);
                uint v294 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b4->p + (96u & ~3u)), v288, memory_order_relaxed);
            } else {
            }
            uint v296 = uint(v22 + 256u);
            uint v297 = uint(v296 >> 5u);
            float v302 = as_type<float>(v178);
            _TEX(_Tbfw, v297).write(float4(v302, v302, v302, v302), uint(v281));
        }
        uint v312 = uint(v167 & 31u);
        uint v313 = uint(1u << v312);
        uint v314 = uint(v313 - 1u);
        v316 = (v183 ? 4294967295u : v314);
        uint v318 = popcount(v316);
        _U4 v321 = _U4{uint(ulong(simd_ballot(v179))), 0u, 0u, 0u};
        uint v322 = v321.x;
        v325 = (v183 ? 0u : v322);
        v326 = (v183 ? v322 : 0u);
        uint v327 = _fbl(v325);
        uint v328 = _fbl(v326);
        uint v329 = uint(v328 + 32u);
        bool v330 = (v326 == 0u);
        uint v331 = (v330 ? v328 : v329);
        bool v332 = (v325 != 0u);
        uint v333 = (v332 ? v327 : v331);
        uint v334 = uint(v167 - 32u);
        bool v335 = (v167 < 32u);
        uint v336 = (v335 ? 0u : v334);
        uint v337 = uint(v336 & 31u);
        uint v338 = uint(1u << v337);
        uint v339 = uint(v338 - 1u);
        bool v340 = (v336 >= 32u);
        v341 = (v340 ? 4294967295u : v339);
        uint v343 = popcount(v341);
        v344 = uint(v343 + v318);
        bool v345 = (v333 == v344);
        if (v345) {
            uint v352 = popcount(v325);
            uint v353 = popcount(v326);
            uint v354 = uint(v352 + v353);
            uint v357 = uint(v354 << 2u);
            constant _Buf *_b5 = _BUF(v148);
            uint v363 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b5->p + (0u & ~3u)), v357, memory_order_relaxed);
            v364 = v363;
        } else {
            v364 = 0u;
        }
        uint v365 = simd_broadcast_first(v364);
        _U4 v367 = _U4{uint(ulong(simd_ballot(v179))), 0u, 0u, 0u};
        uint v368 = v367.x;
        v371 = (v183 ? 0u : v368);
        v372 = (v183 ? v368 : 0u);
        uint v378 = uint(v371 & v316);
        uint v379 = popcount(v378);
        uint v395 = _fbl(v371);
        uint v396 = _fbl(v372);
        uint v397 = uint(v396 + 32u);
        bool v398 = (v372 == 0u);
        uint v399 = (v398 ? v396 : v397);
        bool v400 = (v371 != 0u);
        uint v401 = (v400 ? v395 : v399);
        uint v410 = uint(v372 & v341);
        uint v411 = popcount(v410);
        uint v412 = uint(v411 + v379);
        uint v425 = uint(v412 << 2u);
        v426 = uint(v425 + v365);
        bool v427 = (v401 == v344);
        if (v427) {
            uint v428 = popcount(v371);
            uint v429 = popcount(v372);
            uint v430 = uint(v428 + v429);
            uint v433 = uint(v430 << 3u);
            constant _Buf *_b6 = _BUF(v148);
            uint v439 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b6->p + (32u & ~3u)), v433, memory_order_relaxed);
        } else {
        }
        uint v441 = uint(v22 + 384u);
        uint v442 = uint(v441 >> 5u);
        uint v459 = uint(v22 + 416u);
        uint v460 = uint(v459 >> 5u);
        uint v477 = uint(v22 + 352u);
        uint v478 = uint(v477 >> 5u);
        uint v484 = uint(v426 >> 2u);
        uint v485 = uint(v22 + 64u);
        uint v486 = uint(v485 >> 5u);
        float v491 = as_type<float>(v161);
        _TEX(_Tbfw, v478).write(float4(v491, v491, v491, v491), uint(v484));
        uint v498 = uint(v32 >> 6u);
        uint v504 = uint(v498 & 7u);
        uint v506 = uint(v35 >> 3u);
        uint v509 = uint(v35 >> 8u);
        uint v515 = uint(v509 & 8388607u);
        uint v518 = uint(v35 >> 5u);
        uint v524 = uint(v518 & 67108863u);
        uint v525 = uint(v506 & 24u);
        uint v526 = uint(v525 | v504);
        uint v529 = uint(v32 >> 9u);
        uint v535 = uint(v529 & 4194303u);
        uint v536 = uint(v526 & 31u);
        uint v537 = uint(1u << v536);
        uint v542 = uint(_TEX(_T2uw, v460).atomic_fetch_or(uint2(v535, v515), uint4(v537)).x);
        uint v544 = uint(v32 >> 3u);
        uint v545 = uint(24u & v35);
        uint v546 = uint(v544 & 7u);
        uint v547 = uint(v546 | v545);
        uint v556 = uint(v498 & 33554431u);
        uint v557 = uint(v547 & 31u);
        uint v558 = uint(1u << v557);
        uint v563 = uint(_TEX(_T2uw, v442).atomic_fetch_or(uint2(v556, v524), uint4(v558)).x);
        constant _Buf *_b7 = _BUF(v486);
        _st(_b7->p, 4u, 1u);
        v565 = 1u;
        v566 = v535;
        v567 = v556;
    }
    if (v179) {
        v638 = v565;
        v639 = v566;
        v640 = v567;
    } else {
        bool v572 = (v57 ? v144 : true);
        bool v573 = (v56 ? v572 : true);
        if (v573) {
            v638 = v565;
            v639 = v566;
            v640 = v567;
        } else {
            constant _Buf *_b8 = _BUF(v43);
            _U4 v578 = _U4{_ld(_b8->p, 1u * 16u), _ld(_b8->p, 1u * 16u + 4u), _ld(_b8->p, 1u * 16u + 8u), _ld(_b8->p, 1u * 16u + 12u)};
            uint v579 = v578.x;
            uint v580 = uint(v22 + 448u);
            v581 = uint(v580 >> 5u);
            float v598 = as_type<float>(v579);
            bool v600 = (v598 < v51);
            bool v601 = (v598 > v51);
            bool v602 = (v600 || v601);
            if (v602) {
                _TEX(_T2fw, v581).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v32, v35));
                v638 = 4294967295u;
                v639 = 4294967295u;
                v640 = 4294967295u;
            } else {
                uint v603 = uint(1u | v565);
                uint v604 = uint(1u | v566);
                _TEX(_T2fw, v581).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v565, v566));
                _TEX(_T2fw, v581).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v603, v566));
                _TEX(_T2fw, v581).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v603, v604));
                _TEX(_T2fw, v581).write(float4(as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu), as_type<float>(0xffffffffu)), uint2(v565, v604));
                v638 = v565;
                v639 = v566;
                v640 = 4294967295u;
            }
        }
    }
    constant _Buf *_b9 = _BUF(v43);
    _U4 v645 = _U4{_ld(_b9->p, 50u * 16u), _ld(_b9->p, 50u * 16u + 4u), _ld(_b9->p, 50u * 16u + 8u), _ld(_b9->p, 50u * 16u + 12u)};
    uint v646 = v645.z;
    uint v648 = uint(v55 >> 1u);
    v650 = uint(v648 * v35);
    v651 = uint(v650 + v32);
    v652 = (v646 > v651);
    uint v653 = uint(v22 + 192u);
    v654 = uint(v653 >> 5u);
    uint v659 = (v652 ? 0u : v650);
    uint v660 = (v652 ? 0u : v638);
    uint v661 = (v652 ? 0u : v639);
    uint v662 = (v652 ? 0u : v640);
    v663 = as_type<float>(v659);
    v664 = as_type<float>(v660);
    v665 = as_type<float>(v661);
    v666 = as_type<float>(v662);
    if (v652) {
        _TEX(_Tbfw, v654).write(float4(v663, v664, v665, v666), uint(v651));
    } else {
    }
    return;
}
