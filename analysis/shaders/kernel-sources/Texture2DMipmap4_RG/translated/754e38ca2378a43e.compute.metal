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
    uint v20;
    uint v23;
    uint v29;
    uint v34;
    uint v39;
    uint v41;
    uint v89;
    float v112;
    float v114;
    uint v117;
    uint v135;
    uint v153;
    float v225;
    float v232;
    uint v285;
    uint v287;
    float v293;
    uint v294;
    float v300;
    uint v301;
    uint v304;
    bool v305;
    uint v309;
    uint v315;
    bool v317;
    uint v322;
    bool v324;
    uint v329;
    uint v336;
    uint v343;
    float v356;
    bool v358;
    uint v363;
    uint v370;
    float v374;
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
    v20 = uint(v19 + v13);
    uint v22 = uint(v1 << 3u);
    v23 = uint(v22 + v17);
    float v24 = float(v20);
    float v26 = float(v23);
    v29 = uint(v20 >> 2u);
    float v31 = (0.5f + v24);
    v34 = uint(v23 >> 2u);
    float v36 = (0.5f + v26);
    v39 = uint(v20 >> 3u);
    v41 = uint(v23 >> 3u);
    _U4 v44 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    uint v45 = v44.x;
    uint v46 = uint(v45 + 160u);
    uint v47 = uint(v46 >> 5u);
    constant _Buf *_b1 = _BUF(v47);
    _U4 v50 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    uint v51 = v50.x;
    uint v52 = v50.y;
    uint v53 = v50.z;
    uint v56 = uint(v45 >> 5u);
    float v74 = as_type<float>(v51);
    float v75 = (v74 * v31);
    bool v76 = (v74 == 0.0f);
    bool v77 = (v31 == 0.0f);
    bool v78 = (v76 || v77);
    float v79 = (v78 ? 0.0f : v75);
    float v81 = as_type<float>(v52);
    float v82 = (v81 * v36);
    bool v83 = (v81 == 0.0f);
    bool v84 = (v36 == 0.0f);
    bool v85 = (v83 || v84);
    float v86 = (v85 ? 0.0f : v82);
    uint v88 = uint(v45 + 96u);
    v89 = uint(v88 >> 5u);
    float v110 = as_type<float>(v53);
    _U4 v111 = _f4(_TEX(_T2fs, v56).sample(_ab.ss[0].s, float2(v79, v86), level(v110)));
    v112 = as_type<float>(v111.x);
    uint v113 = as_type<uint>(v112);
    v114 = as_type<float>(v111.y);
    uint v115 = as_type<uint>(v114);
    uint v116 = uint(v45 + 32u);
    v117 = uint(v116 >> 5u);
    uint v134 = uint(v45 + 128u);
    v135 = uint(v134 >> 5u);
    uint v152 = uint(v45 + 64u);
    v153 = uint(v152 >> 5u);
    uint v173 = uint(v14 ^ 1u);
    uint v174 = simd_shuffle(v113, ushort(v173));
    uint v179 = simd_shuffle(v115, ushort(v173));
    uint v183 = uint(v14 ^ 8u);
    uint v184 = simd_shuffle(v113, ushort(v183));
    uint v189 = simd_shuffle(v115, ushort(v183));
    uint v193 = uint(v14 ^ 9u);
    uint v194 = simd_shuffle(v113, ushort(v193));
    uint v199 = simd_shuffle(v115, ushort(v193));
    float v200 = as_type<float>(v174);
    float v202 = (v200 + v112);
    float v204 = as_type<float>(v179);
    float v206 = (v204 + v114);
    float v208 = as_type<float>(v184);
    float v209 = (v202 + v208);
    float v211 = as_type<float>(v189);
    float v212 = (v206 + v211);
    float v214 = as_type<float>(v194);
    float v215 = (v209 + v214);
    float v217 = as_type<float>(v199);
    float v218 = (v212 + v217);
    float v221 = (0.25f * v215);
    bool v223 = (v215 == 0.0f);
    v225 = (v223 ? 0.0f : v221);
    uint v226 = as_type<uint>(v225);
    float v228 = (0.25f * v218);
    bool v230 = (v218 == 0.0f);
    v232 = (v230 ? 0.0f : v228);
    uint v233 = as_type<uint>(v232);
    uint v237 = uint(v14 ^ 2u);
    uint v238 = simd_shuffle(v226, ushort(v237));
    uint v243 = simd_shuffle(v233, ushort(v237));
    uint v247 = uint(v14 ^ 16u);
    uint v248 = simd_shuffle(v226, ushort(v247));
    uint v253 = simd_shuffle(v233, ushort(v247));
    uint v257 = uint(v14 ^ 18u);
    uint v258 = simd_shuffle(v226, ushort(v257));
    uint v263 = simd_shuffle(v233, ushort(v257));
    float v265 = as_type<float>(v238);
    float v266 = fma(0.25f, v215, v265);
    float v269 = as_type<float>(v243);
    float v270 = fma(0.25f, v218, v269);
    float v272 = as_type<float>(v248);
    float v273 = (v266 + v272);
    float v275 = as_type<float>(v253);
    float v276 = (v270 + v275);
    float v278 = as_type<float>(v258);
    float v279 = (v273 + v278);
    float v281 = as_type<float>(v263);
    float v282 = (v276 + v281);
    v285 = uint(v20 >> 1u);
    v287 = uint(v23 >> 1u);
    float v289 = (0.25f * v279);
    bool v291 = (v279 == 0.0f);
    v293 = (v291 ? 0.0f : v289);
    v294 = as_type<uint>(v293);
    float v296 = (0.25f * v282);
    bool v298 = (v282 == 0.0f);
    v300 = (v298 ? 0.0f : v296);
    v301 = as_type<uint>(v300);
    v304 = uint(v15 & 63u);
    v305 = (v304 == 0u);
    uint v308 = uint(v15 >> 6u);
    v309 = uint(v308 << 1u);
    if (v305) {
        atomic_store_explicit(&_l0[v309], v294, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v315 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v317 = (v304 == 4u);
    if (v317) {
        atomic_store_explicit(&_l0[v309], v294, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v322 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v324 = (v304 == 32u);
    if (v324) {
        atomic_store_explicit(&_l0[v309], v294, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v329 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v305) {
        atomic_store_explicit(&_l0[v309], v301, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v336 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v317) {
        atomic_store_explicit(&_l0[v309], v301, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v343 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _TEX(_T2fw, v153).write(float4(v112, v114, v112, v112), uint2(v20, v23));
    float v354 = as_type<float>(v322);
    float v355 = as_type<float>(v315);
    v356 = (v354 + v355);
    v358 = (v304 == 36u);
    if (v358) {
        atomic_store_explicit(&_l0[v309], v294, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v363 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v324) {
        atomic_store_explicit(&_l0[v309], v301, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v370 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v372 = as_type<float>(v343);
    float v373 = as_type<float>(v336);
    v374 = (v372 + v373);
    if (v358) {
        atomic_store_explicit(&_l0[v309], v301, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v381 = atomic_load_explicit(&_l0[v309], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v383 = as_type<float>(v329);
    float v384 = (v383 + v356);
    float v386 = as_type<float>(v370);
    float v387 = (v386 + v374);
    float v389 = as_type<float>(v363);
    float v390 = (v389 + v384);
    _TEX(_T2fw, v135).write(float4(v225, v232, v225, v225), uint2(v285, v287));
    float v399 = as_type<float>(v381);
    float v400 = (v399 + v387);
    float v403 = (0.25f * v390);
    bool v405 = (v390 == 0.0f);
    float v407 = (v405 ? 0.0f : v403);
    float v410 = (0.25f * v400);
    bool v412 = (v400 == 0.0f);
    float v414 = (v412 ? 0.0f : v410);
    _TEX(_T2fw, v89).write(float4(v293, v300, v293, v293), uint2(v29, v34));
    _TEX(_T2fw, v117).write(float4(v407, v414, v407, v407), uint2(v39, v41));
    return;
}
