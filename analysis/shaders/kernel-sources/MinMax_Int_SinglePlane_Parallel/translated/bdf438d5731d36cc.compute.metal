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
    uint ud[8];
};
[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[129];
    uint _jmp = 0u;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
    uint v4;
    uint v5;
    bool v7;
    uint v11;
    uint v13;
    uint v31;
    uint v50;
    uint v54;
    uint v55;
    uint v56;
    uint v58;
    uint v68;
    bool v69;
    uint v70;
    uint v71;
    uint v93;
    uint v96;
    uint v109;
    uint v149;
    float v161;
    float v167;
    uint v178;
    float v200;
    uint v207;
    uint v210;
    uint v226;
    uint v273;
    uint v281;
    v3 = _gid.x;
    v4 = _gid.y;
    v5 = _lid.x;
    uint v6 = _lid.y;
    v7 = (0u == v5);
    _U4 v10 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v11 = v10.x;
    uint v12 = uint(v11 + 64u);
    v13 = uint(v12 >> 5u);
    v31 = uint(v11 >> 5u);
    uint v49 = uint(v11 + 128u);
    v50 = uint(v49 >> 5u);
    constant _Buf *_b1 = _BUF(v50);
    _U4 v53 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    v54 = v53.z;
    v55 = v53.w;
    v56 = (v7 ? 1153138688u : v6);
    v58 = (v7 ? 1140457472u : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v7) {
        atomic_store_explicit(&_l0[0u], v58, memory_order_relaxed);
        atomic_store_explicit(&_l0[1u], v56, memory_order_relaxed);
    } else {
    }
    do {
        v68 = uint(v54 * v54);
        v69 = (v68 > v5);
        v70 = uint(v54 * v3);
        v71 = uint(v54 * v4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v69) {
            float v73 = float(v54);
            uint v75 = uint(0u - v54);
            float v76 = (1.0f / v73);
            float v79 = (4294966800.0f * v76);
            bool v81 = (v76 == 0.0f);
            float v83 = (v81 ? 0.0f : v79);
            uint v85 = uint(v83);
            uint v86 = simd_broadcast_first(v85);
            uint v87 = uint(v75 * v86);
            ulong v88 = ulong(v86);
            ulong v89 = ulong(v87);
            ulong v90 = ulong(v88 * v89);
            ulong v91 = ulong(v90 >> 32ul);
            uint v92 = uint(v91);
            v93 = uint(v86 + v92);
            v0 = 0u;
            v96 = v5;
            while (true) {
                ulong v101 = ulong(v96);
                ulong v102 = ulong(v93);
                ulong v103 = ulong(v101 * v102);
                ulong v104 = ulong(v103 >> 32ul);
                uint v105 = uint(v104);
                uint v106 = uint(v105 * v54);
                uint v107 = uint(1u + v105);
                uint v108 = uint(v96 - v106);
                v109 = uint(64u + v96);
                bool v110 = (v54 <= v108);
                uint v111 = uint(v108 - v54);
                uint v112 = (v110 ? v107 : v105);
                uint v113 = (v110 ? v111 : v108);
                uint v114 = uint(1u + v112);
                bool v115 = (v54 <= v113);
                uint v116 = uint(v113 - v54);
                uint v117 = (v115 ? v114 : v112);
                uint v118 = (v115 ? v116 : v113);
                uint v119 = uint(v71 + v117);
                uint v120 = uint(v70 + v118);
                _U4 v125 = _f4(_TEX(_T2fs, v31).read(uint2(v120, v119), 0u));
                float v126 = as_type<float>(v125.x);
                float v130 = (1000.0f + v126);
                uint v131 = as_type<uint>(v130);
                uint v135 = atomic_fetch_min_explicit(&_l0[1u], v131, memory_order_relaxed);
                uint v139 = atomic_fetch_max_explicit(&_l0[0u], v131, memory_order_relaxed);
                bool v140 = (v68 <= v109);
                if (v140) {
                } else {
                    uint v141 = uint(v0 + 1u);
                    bool v142 = (v141 < 4096u);
                    if (v142) {
                        v0 = v141;
                        v96 = v109;
                        continue;
                    } else {
                        _jmp = 45u; break;
                    }
                }
                break;
            }
            if (_jmp == 45u) break;
        } else {
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v149 = uint(v70 * v54);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v154 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
        uint v158 = atomic_load_explicit(&_l0[1u], memory_order_relaxed);
        float v160 = as_type<float>(v158);
        v161 = (-1000.0f + v160);
        float v164 = as_type<float>(v154);
        float v165 = (-1000.0f + v164);
        v167 = (v165 - v161);
        bool v170 = (1e-5f >= v167);
        if (v170) {
            if (v69) {
                v2 = 0u;
                v273 = v5;
                while (true) {
                    uint v280 = uint(v149 + v273);
                    v281 = uint(64u + v273);
                    _TEX(_T2fw, v13).write(float4(0.0f, 0.0f, 0.0f, 0.0f), uint2(v280, v4));
                    bool v291 = (v68 <= v281);
                    if (v291) {
                    } else {
                        uint v292 = uint(v2 + 1u);
                        bool v293 = (v292 < 4096u);
                        if (v293) {
                            v2 = v292;
                            v273 = v281;
                            continue;
                        } else {
                            _jmp = 45u; break;
                        }
                    }
                    break;
                }
                if (_jmp == 45u) break;
            } else {
            }
        } else {
            if (v69) {
                float v171 = float(v54);
                constant _Buf *_b2 = _BUF(v50);
                _U4 v177 = _U4{_ld(_b2->p, 1u * 16u), _ld(_b2->p, 1u * 16u + 4u), _ld(_b2->p, 1u * 16u + 8u), _ld(_b2->p, 1u * 16u + 12u)};
                v178 = v177.x;
                float v179 = (1.0f / v167);
                uint v181 = uint(0u - v54);
                float v182 = (1.0f / v171);
                float v185 = (4294966800.0f * v182);
                bool v187 = (v182 == 0.0f);
                float v189 = (v187 ? 0.0f : v185);
                uint v191 = uint(v189);
                uint v192 = simd_broadcast_first(v191);
                float v193 = float(v178);
                uint v195 = uint(v181 * v192);
                float v196 = (v193 * v179);
                bool v197 = (v193 == 0.0f);
                bool v198 = (v179 == 0.0f);
                bool v199 = (v197 || v198);
                v200 = (v199 ? 0.0f : v196);
                ulong v202 = ulong(v192);
                ulong v203 = ulong(v195);
                ulong v204 = ulong(v202 * v203);
                ulong v205 = ulong(v204 >> 32ul);
                uint v206 = uint(v205);
                v207 = uint(v192 + v206);
                v1 = 0u;
                v210 = v5;
                while (true) {
                    ulong v217 = ulong(v210);
                    ulong v218 = ulong(v207);
                    ulong v219 = ulong(v217 * v218);
                    ulong v220 = ulong(v219 >> 32ul);
                    uint v221 = uint(v220);
                    uint v222 = uint(v221 * v54);
                    uint v223 = uint(1u + v221);
                    uint v224 = uint(v210 - v222);
                    uint v225 = uint(v149 + v210);
                    v226 = uint(64u + v210);
                    bool v227 = (v54 <= v224);
                    uint v228 = uint(v224 - v54);
                    uint v229 = (v227 ? v223 : v221);
                    uint v230 = (v227 ? v228 : v224);
                    uint v231 = uint(1u + v229);
                    bool v232 = (v54 <= v230);
                    uint v233 = uint(v230 - v54);
                    uint v234 = (v232 ? v231 : v229);
                    uint v235 = (v232 ? v233 : v230);
                    uint v236 = uint(v71 + v234);
                    uint v237 = uint(v70 + v235);
                    _U4 v242 = _f4(_TEX(_T2fs, v31).read(uint2(v237, v236), 0u));
                    float v243 = as_type<float>(v242.x);
                    float v246 = (v243 - v161);
                    float v248 = (v246 * v200);
                    bool v249 = (v246 == 0.0f);
                    bool v250 = (v200 == 0.0f);
                    bool v251 = (v249 || v250);
                    float v252 = (v251 ? 0.0f : v248);
                    float v254 = rint(v252);
                    uint v256 = uint(v254);
                    bool v257 = (v178 < v256);
                    uint v258 = (v257 ? v178 : v256);
                    float v259 = as_type<float>(v258);
                    _TEX(_T2fw, v13).write(float4(v259, v259, v259, v259), uint2(v225, v4));
                    bool v268 = (v68 <= v226);
                    if (v268) {
                    } else {
                        uint v269 = uint(v1 + 1u);
                        bool v270 = (v269 < 4096u);
                        if (v270) {
                            v1 = v269;
                            v210 = v226;
                            continue;
                        } else {
                            _jmp = 45u; break;
                        }
                    }
                    break;
                }
                if (_jmp == 45u) break;
            } else {
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v7) {
            constant _Buf *_b3 = _BUF(v50);
            _U4 v307 = _U4{_ld(_b3->p, 1u * 16u), _ld(_b3->p, 1u * 16u + 4u), _ld(_b3->p, 1u * 16u + 8u), _ld(_b3->p, 1u * 16u + 12u)};
            uint v308 = v307.y;
            float v309 = float(v55);
            uint v311 = uint(v11 + 96u);
            uint v312 = uint(v311 >> 5u);
            uint v332 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
            uint v336 = atomic_load_explicit(&_l0[1u], memory_order_relaxed);
            float v337 = as_type<float>(v308);
            float v339 = (v337 + v337);
            float v342 = as_type<float>(v336);
            float v343 = (-1000.0f + v342);
            float v346 = as_type<float>(v332);
            float v347 = (-1000.0f + v346);
            float v349 = (1.0f / v339);
            float v352 = (v337 + v343);
            float v355 = (v337 + v347);
            float v357 = (v352 * v349);
            bool v358 = (v352 == 0.0f);
            bool v359 = (v349 == 0.0f);
            bool v360 = (v358 || v359);
            float v361 = (v360 ? 0.0f : v357);
            float v363 = (v355 * v349);
            bool v364 = (v355 == 0.0f);
            bool v366 = (v364 || v359);
            float v367 = (v366 ? 0.0f : v363);
            float v369 = (v361 * v309);
            bool v370 = (v361 == 0.0f);
            bool v371 = (v309 == 0.0f);
            bool v372 = (v370 || v371);
            float v373 = (v372 ? 0.0f : v369);
            float v375 = (v367 * v309);
            bool v376 = (v367 == 0.0f);
            bool v378 = (v376 || v371);
            float v379 = (v378 ? 0.0f : v375);
            float v381 = rint(v373);
            float v383 = rint(v379);
            uint v385 = uint(v381);
            uint v386 = uint(v383);
            uint v387 = simd_broadcast_first(v385);
            uint v388 = simd_broadcast_first(v386);
            bool v389 = (v387 < v55);
            uint v390 = (v389 ? v387 : v55);
            bool v392 = (v388 < v55);
            uint v393 = (v392 ? v388 : v55);
            float v395 = as_type<float>(v390);
            float v396 = as_type<float>(v393);
            _TEX(_T2fw, v312).write(float4(v395, v396, v395, v395), uint2(v3, v4));
            return;
        } else {
            return;
        }
    } while (false);
    _jmp = 0u;
    return;
}
