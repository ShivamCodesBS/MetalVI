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
    uint v23;
    uint v29;
    uint v115;
    uint v133;
    uint v151;
    uint v246;
    float v277;
    float v287;
    float v294;
    float v306;
    uint v389;
    uint v391;
    float v403;
    uint v404;
    float v406;
    float v409;
    float v412;
    uint v416;
    bool v417;
    uint v421;
    uint v427;
    bool v429;
    uint v434;
    float v441;
    uint v442;
    float v448;
    uint v449;
    float v455;
    uint v456;
    bool v457;
    uint v462;
    float v466;
    uint v473;
    uint v480;
    uint v487;
    uint v494;
    uint v501;
    uint v508;
    uint v515;
    float v519;
    uint v526;
    float v530;
    uint v537;
    float v541;
    float v544;
    bool v546;
    uint v551;
    uint v558;
    float v561;
    uint v568;
    float v571;
    uint v0 = _gid.x;
    uint v1 = _gid.y;
    uint v2 = _lane;
    atomic_store_explicit(&_l0[2u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v6 = _lane;
    bool v7 = (v6 == 0u);
    uint v8 = (v7 ? 32u : 0u);
    uint v10 = atomic_fetch_add_explicit(&_l0[2u], v8, memory_order_relaxed);
    uint v11 = simd_broadcast_first(v10);
    uint v12 = uint(v11 + v2);
    uint v13 = uint(v12 % 8u);
    uint v14 = _lane;
    uint v15 = uint(v11 + v14);
    uint v16 = uint(v15 / 8u);
    uint v17 = uint(v16 % 8u);
    uint v19 = uint(v0 << 3u);
    uint v20 = uint(v19 + v13);
    uint v22 = uint(v1 << 3u);
    v23 = uint(v22 + v17);
    float v24 = float(v20);
    float v26 = float(v23);
    v29 = uint(v20 >> 1u);
    float v31 = (0.5f + v24);
    float v34 = (0.5f + v26);
    _U4 v38 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    uint v39 = v38.x;
    uint v40 = uint(v39 + 160u);
    uint v41 = uint(v40 >> 5u);
    constant _Buf *_b1 = _BUF(v41);
    _U4 v44 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    uint v45 = v44.x;
    uint v46 = v44.y;
    uint v47 = v44.z;
    uint v50 = uint(v39 >> 5u);
    float v68 = as_type<float>(v45);
    float v69 = (v68 * v31);
    bool v70 = (v68 == 0.0f);
    bool v71 = (v31 == 0.0f);
    bool v72 = (v70 || v71);
    float v73 = (v72 ? 0.0f : v69);
    float v75 = as_type<float>(v46);
    float v76 = (v75 * v34);
    bool v77 = (v75 == 0.0f);
    bool v78 = (v34 == 0.0f);
    bool v79 = (v77 || v78);
    float v80 = (v79 ? 0.0f : v76);
    float v86 = as_type<float>(v47);
    _U4 v87 = _f4(_TEX(_T2fs, v50).sample(_ab.ss[0].s, float2(v73, v80), level(v86)));
    float v88 = as_type<float>(v87.x);
    uint v89 = as_type<uint>(v88);
    float v90 = as_type<float>(v87.y);
    uint v91 = as_type<uint>(v90);
    float v92 = as_type<float>(v87.z);
    uint v93 = as_type<uint>(v92);
    float v94 = as_type<float>(v87.w);
    uint v95 = as_type<uint>(v94);
    uint v96 = uint(v39 + 128u);
    uint v97 = uint(v96 >> 5u);
    uint v114 = uint(v39 + 32u);
    v115 = uint(v114 >> 5u);
    uint v132 = uint(v39 + 64u);
    v133 = uint(v132 >> 5u);
    uint v150 = uint(v39 + 96u);
    v151 = uint(v150 >> 5u);
    uint v171 = uint(v14 ^ 1u);
    uint v172 = simd_shuffle(v89, ushort(v171));
    uint v177 = simd_shuffle(v91, ushort(v171));
    uint v182 = simd_shuffle(v93, ushort(v171));
    uint v186 = uint(v14 ^ 8u);
    uint v187 = simd_shuffle(v89, ushort(v186));
    uint v192 = simd_shuffle(v95, ushort(v171));
    uint v197 = simd_shuffle(v91, ushort(v186));
    uint v202 = simd_shuffle(v93, ushort(v186));
    uint v206 = uint(v14 ^ 9u);
    uint v207 = simd_shuffle(v89, ushort(v206));
    uint v212 = simd_shuffle(v95, ushort(v186));
    uint v217 = simd_shuffle(v91, ushort(v206));
    uint v222 = simd_shuffle(v93, ushort(v206));
    uint v227 = simd_shuffle(v95, ushort(v206));
    _TEX(_T2fw, v97).write(float4(v88, v90, v92, v94), uint2(v20, v23));
    float v233 = as_type<float>(v172);
    float v235 = (v233 + v88);
    float v237 = as_type<float>(v177);
    float v239 = (v237 + v90);
    float v241 = as_type<float>(v182);
    float v243 = (v241 + v92);
    v246 = uint(v23 >> 1u);
    float v247 = as_type<float>(v187);
    float v248 = (v235 + v247);
    float v250 = as_type<float>(v192);
    float v252 = (v250 + v94);
    float v254 = as_type<float>(v197);
    float v255 = (v239 + v254);
    float v257 = as_type<float>(v202);
    float v258 = (v243 + v257);
    float v260 = as_type<float>(v207);
    float v261 = (v248 + v260);
    float v263 = as_type<float>(v212);
    float v264 = (v252 + v263);
    float v266 = as_type<float>(v217);
    float v267 = (v255 + v266);
    float v269 = as_type<float>(v222);
    float v270 = (v258 + v269);
    float v273 = (0.25f * v261);
    bool v275 = (v261 == 0.0f);
    v277 = (v275 ? 0.0f : v273);
    uint v278 = as_type<uint>(v277);
    float v279 = as_type<float>(v227);
    float v280 = (v264 + v279);
    float v283 = (0.25f * v267);
    bool v285 = (v267 == 0.0f);
    v287 = (v285 ? 0.0f : v283);
    uint v288 = as_type<uint>(v287);
    float v290 = (0.25f * v270);
    bool v292 = (v270 == 0.0f);
    v294 = (v292 ? 0.0f : v290);
    uint v295 = as_type<uint>(v294);
    uint v296 = _lane;
    uint v299 = uint(v296 ^ 2u);
    uint v300 = simd_shuffle(v278, ushort(v299));
    float v302 = (0.25f * v280);
    bool v304 = (v280 == 0.0f);
    v306 = (v304 ? 0.0f : v302);
    uint v307 = as_type<uint>(v306);
    uint v312 = simd_shuffle(v288, ushort(v299));
    uint v317 = simd_shuffle(v295, ushort(v299));
    uint v321 = uint(v296 ^ 16u);
    uint v322 = simd_shuffle(v278, ushort(v321));
    uint v327 = simd_shuffle(v288, ushort(v321));
    uint v332 = simd_shuffle(v307, ushort(v299));
    float v334 = as_type<float>(v300);
    float v335 = fma(0.25f, v261, v334);
    uint v340 = uint(v296 ^ 18u);
    uint v341 = simd_shuffle(v278, ushort(v340));
    float v343 = as_type<float>(v312);
    float v344 = fma(0.25f, v267, v343);
    float v347 = as_type<float>(v317);
    float v348 = fma(0.25f, v270, v347);
    uint v354 = simd_shuffle(v295, ushort(v321));
    uint v359 = simd_shuffle(v307, ushort(v321));
    float v361 = as_type<float>(v332);
    float v362 = fma(0.25f, v280, v361);
    float v364 = as_type<float>(v322);
    float v365 = (v335 + v364);
    float v367 = as_type<float>(v327);
    float v368 = (v344 + v367);
    uint v374 = simd_shuffle(v288, ushort(v340));
    uint v379 = simd_shuffle(v295, ushort(v340));
    uint v384 = simd_shuffle(v307, ushort(v340));
    float v385 = as_type<float>(v341);
    float v386 = (v365 + v385);
    v389 = uint(v20 >> 2u);
    v391 = uint(v20 >> 3u);
    float v392 = as_type<float>(v354);
    float v393 = (v348 + v392);
    float v395 = as_type<float>(v359);
    float v396 = (v362 + v395);
    float v399 = (0.25f * v386);
    bool v401 = (v386 == 0.0f);
    v403 = (v401 ? 0.0f : v399);
    v404 = as_type<uint>(v403);
    float v405 = as_type<float>(v374);
    v406 = (v368 + v405);
    float v408 = as_type<float>(v379);
    v409 = (v393 + v408);
    float v411 = as_type<float>(v384);
    v412 = (v396 + v411);
    uint v415 = uint(v11 + v296);
    v416 = uint(v415 & 63u);
    v417 = (v416 == 0u);
    uint v420 = uint(v415 >> 6u);
    v421 = uint(v420 << 1u);
    if (v417) {
        atomic_store_explicit(&_l0[v421], v404, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v427 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v429 = (v416 == 4u);
    if (v429) {
        atomic_store_explicit(&_l0[v421], v404, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v434 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v437 = (0.25f * v406);
    bool v439 = (v406 == 0.0f);
    v441 = (v439 ? 0.0f : v437);
    v442 = as_type<uint>(v441);
    float v444 = (0.25f * v409);
    bool v446 = (v409 == 0.0f);
    v448 = (v446 ? 0.0f : v444);
    v449 = as_type<uint>(v448);
    float v451 = (0.25f * v412);
    bool v453 = (v412 == 0.0f);
    v455 = (v453 ? 0.0f : v451);
    v456 = as_type<uint>(v455);
    v457 = (v416 == 32u);
    if (v457) {
        atomic_store_explicit(&_l0[v421], v404, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v462 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v464 = as_type<float>(v434);
    float v465 = as_type<float>(v427);
    v466 = (v464 + v465);
    if (v417) {
        atomic_store_explicit(&_l0[v421], v442, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v473 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v429) {
        atomic_store_explicit(&_l0[v421], v442, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v480 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v417) {
        atomic_store_explicit(&_l0[v421], v449, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v487 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v429) {
        atomic_store_explicit(&_l0[v421], v449, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v494 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v417) {
        atomic_store_explicit(&_l0[v421], v456, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v501 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v429) {
        atomic_store_explicit(&_l0[v421], v456, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v508 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v457) {
        atomic_store_explicit(&_l0[v421], v442, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v515 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v517 = as_type<float>(v480);
    float v518 = as_type<float>(v473);
    v519 = (v517 + v518);
    if (v457) {
        atomic_store_explicit(&_l0[v421], v449, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v526 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v528 = as_type<float>(v494);
    float v529 = as_type<float>(v487);
    v530 = (v528 + v529);
    if (v457) {
        atomic_store_explicit(&_l0[v421], v456, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v537 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v539 = as_type<float>(v508);
    float v540 = as_type<float>(v501);
    v541 = (v539 + v540);
    float v543 = as_type<float>(v462);
    v544 = (v543 + v466);
    v546 = (v416 == 36u);
    if (v546) {
        atomic_store_explicit(&_l0[v421], v404, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v551 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v546) {
        atomic_store_explicit(&_l0[v421], v442, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v558 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v560 = as_type<float>(v515);
    v561 = (v560 + v519);
    if (v546) {
        atomic_store_explicit(&_l0[v421], v449, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v568 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v570 = as_type<float>(v526);
    v571 = (v570 + v530);
    if (v546) {
        atomic_store_explicit(&_l0[v421], v456, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v578 = atomic_load_explicit(&_l0[v421], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v580 = as_type<float>(v537);
    float v581 = (v580 + v541);
    float v583 = as_type<float>(v551);
    float v584 = (v583 + v544);
    float v586 = as_type<float>(v558);
    float v587 = (v586 + v561);
    float v589 = as_type<float>(v568);
    float v590 = (v589 + v571);
    uint v593 = uint(v23 >> 2u);
    float v594 = as_type<float>(v578);
    float v595 = (v594 + v581);
    float v598 = (0.25f * v584);
    bool v600 = (v584 == 0.0f);
    float v602 = (v600 ? 0.0f : v598);
    float v605 = (0.25f * v587);
    bool v607 = (v587 == 0.0f);
    float v609 = (v607 ? 0.0f : v605);
    uint v612 = uint(v23 >> 3u);
    float v614 = (0.25f * v590);
    bool v616 = (v590 == 0.0f);
    float v618 = (v616 ? 0.0f : v614);
    float v621 = (0.25f * v595);
    bool v623 = (v595 == 0.0f);
    float v625 = (v623 ? 0.0f : v621);
    _TEX(_T2fw, v151).write(float4(v277, v287, v294, v306), uint2(v29, v246));
    _TEX(_T2fw, v133).write(float4(v403, v441, v448, v455), uint2(v389, v593));
    _TEX(_T2fw, v115).write(float4(v602, v609, v618, v625), uint2(v391, v612));
    return;
}
