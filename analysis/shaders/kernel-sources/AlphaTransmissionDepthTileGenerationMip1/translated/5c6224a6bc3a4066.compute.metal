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
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[137];
    uint v0;
    uint v1;
    uint v24;
    uint v56;
    uint v57;
    uint v60;
    uint v66;
    uint v84;
    uint v89;
    uint v93;
    uint v109;
    uint v141;
    uint v150;
    uint v152;
    uint v156;
    uint v166;
    bool v167;
    uint v216;
    uint v246;
    uint v257;
    bool v258;
    uint v260;
    uint v291;
    uint v292;
    float v296;
    float v297;
    float v298;
    float v299;
    v0 = _gid.x;
    v1 = _gid.y;
    uint v2 = _lane;
    atomic_store_explicit(&_l0[136u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v6 = _lane;
    bool v7 = (v6 == 0u);
    uint v8 = (v7 ? 32u : 0u);
    uint v10 = atomic_fetch_add_explicit(&_l0[136u], v8, memory_order_relaxed);
    uint v11 = simd_broadcast_first(v10);
    uint v12 = uint(v11 + v2);
    uint v13 = uint(v12 % 256u);
    uint v14 = _lane;
    uint v15 = uint(v11 + v14);
    uint v18 = uint(21845u & v13);
    uint v20 = uint(v13 << 15u);
    _U4 v23 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v24 = v23.y;
    uint v26 = uint(v24 >> 5u);
    uint v44 = uint(v20 & 1431633920u);
    uint v45 = uint(v44 | v18);
    uint v47 = uint(v45 >> 1u);
    uint v48 = uint(v47 | v45);
    uint v49 = uint(858993459u & v48);
    uint v51 = uint(v49 >> 2u);
    uint v52 = uint(v51 | v49);
    uint v53 = uint(252645135u & v52);
    uint v55 = uint(v53 >> 4u);
    v56 = uint(v55 | v53);
    v57 = uint(255u & v56);
    v60 = uint(v56 >> 16u);
    v66 = uint(v60 & 255u);
    uint v68 = uint(v0 << 4u);
    uint v69 = uint(v68 + v57);
    uint v71 = uint(v1 << 4u);
    uint v72 = uint(v71 + v66);
    _U4 v73 = _f4(_TEX(_T2fs, v26).read(uint2(v69, v72), 0u));
    float v74 = as_type<float>(v73.x);
    uint v75 = as_type<uint>(v74);
    float v78 = simd_max(v74);
    uint v79 = as_type<uint>(v78);
    uint v82 = uint(v15 >> 6u);
    uint v83 = uint(v82 << 1u);
    v84 = uint(128u + v83);
    uint v87 = uint(v15 & 63u);
    uint v88 = uint(v87 >> 5u);
    v89 = uint(v84 + v88);
    atomic_store_explicit(&_l0[v89], v79, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v93 = uint(v84 + 1u);
    uint v96 = atomic_load_explicit(&_l0[v84], memory_order_relaxed);
    uint v97 = atomic_load_explicit(&_l0[v93], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v99 = as_type<float>(v96);
    float v100 = as_type<float>(v97);
    float v101 = fmax(v99, v100);
    uint v102 = as_type<uint>(v101);
    uint v103 = uint(v87 & 31u);
    uint v104 = uint(1u << v103);
    uint v105 = uint(v104 - 1u);
    bool v106 = (v87 >= 32u);
    uint v107 = (v106 ? 4294967295u : v105);
    v109 = popcount(v107);
    _U4 v111 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
    uint v112 = v111.x;
    atomic_store_explicit(&_l0[v89], v112, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v122 = atomic_load_explicit(&_l0[v84], memory_order_relaxed);
    uint v123 = atomic_load_explicit(&_l0[v93], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v125 = _fbl(v122);
    uint v126 = _fbl(v123);
    uint v127 = uint(v126 + 32u);
    bool v128 = (v123 == 0u);
    uint v129 = (v128 ? v126 : v127);
    bool v130 = (v122 != 0u);
    uint v131 = (v130 ? v125 : v129);
    uint v132 = uint(v87 - 32u);
    bool v133 = (v87 < 32u);
    uint v134 = (v133 ? 0u : v132);
    uint v135 = uint(v134 & 31u);
    uint v136 = uint(1u << v135);
    uint v137 = uint(v136 - 1u);
    bool v138 = (v134 >= 32u);
    uint v139 = (v138 ? 4294967295u : v137);
    v141 = popcount(v139);
    uint v142 = uint(v141 + v109);
    bool v143 = (v131 == v142);
    uint v145 = uint(v66 >> 2u);
    uint v146 = (v143 ? v145 : v75);
    uint v148 = uint(v57 >> 3u);
    uint v149 = (v143 ? v148 : v72);
    v150 = (v143 ? v102 : v142);
    uint v151 = uint(1073741822u & v146);
    v152 = (v143 ? v151 : v75);
    uint v153 = uint(v149 + v152);
    uint v155 = uint(v153 << 2u);
    v156 = (v143 ? v155 : v72);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v143) {
        uint v159 = uint(v156 >> 2u);
        atomic_store_explicit(&_l0[v159], v150, memory_order_relaxed);
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint v165 = uint(v60 | v56);
    v166 = uint(254u & v165);
    v167 = (0u == v166);
    uint v169 = uint(v66 << 1u);
    uint v170 = (v167 ? v169 : v66);
    uint v179 = (v167 ? v109 : v166);
    _U4 v180 = _U4{uint(ulong(simd_ballot(v167))), 0u, 0u, 0u};
    uint v181 = v180.x;
    atomic_store_explicit(&_l0[v89], v181, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v191 = atomic_load_explicit(&_l0[v84], memory_order_relaxed);
    uint v192 = atomic_load_explicit(&_l0[v93], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v194 = _fbl(v191);
    uint v195 = _fbl(v192);
    uint v196 = uint(v195 + 32u);
    bool v197 = (v192 == 0u);
    uint v198 = (v197 ? v195 : v196);
    bool v199 = (v191 != 0u);
    uint v200 = (v199 ? v194 : v198);
    uint v201 = uint(v57 + v170);
    uint v203 = uint(v201 << 2u);
    uint v204 = (v167 ? v203 : v57);
    uint v215 = uint(v141 + v179);
    v216 = (v167 ? v215 : v166);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v219 = uint(v204 >> 2u);
    uint v221 = atomic_load_explicit(&_l0[v219], memory_order_relaxed);
    uint v222 = (v167 ? v221 : v57);
    uint v223 = _lane;
    uint v226 = uint(v223 & 3u);
    uint v227 = uint(v226 << 1u);
    uint v228 = uint(177u >> v227);
    uint v229 = uint(v228 & 3u);
    uint v230 = uint(v223 & 4294967292u);
    uint v231 = uint(v230 | v229);
    uint v232 = simd_shuffle(v222, ushort(v231));
    uint v233 = (v167 ? v232 : v66);
    float v234 = as_type<float>(v222);
    float v235 = as_type<float>(v233);
    float v236 = fmax(v234, v235);
    uint v239 = uint(v222 | v233);
    uint v240 = uint(v239 & 2147483647u);
    bool v241 = (v240 == 0u);
    uint v242 = uint(v222 & v233);
    float v243 = as_type<float>(v242);
    float v244 = (v241 ? v243 : v236);
    uint v245 = as_type<uint>(v244);
    v246 = (v167 ? v245 : v57);
    uint v252 = uint(78u >> v227);
    uint v253 = uint(v252 & 3u);
    uint v255 = uint(v230 | v253);
    uint v256 = simd_shuffle(v246, ushort(v255));
    v257 = (v167 ? v256 : v66);
    v258 = (v200 == v216);
    uint v259 = uint(v24 + 32u);
    v260 = uint(v259 >> 5u);
    bool v277 = (v167 && v258);
    float v278 = as_type<float>(v246);
    float v279 = as_type<float>(v257);
    float v280 = fmax(v278, v279);
    uint v283 = uint(v246 | v257);
    uint v284 = uint(v283 & 2147483647u);
    bool v285 = (v284 == 0u);
    uint v286 = uint(v246 & v257);
    float v287 = as_type<float>(v286);
    float v288 = (v285 ? v287 : v280);
    uint v289 = as_type<uint>(v288);
    uint v290 = (v277 ? v289 : v257);
    v291 = (v277 ? v0 : v152);
    v292 = (v277 ? v1 : 0u);
    uint v293 = (v277 ? v289 : v216);
    uint v294 = (v277 ? v289 : v150);
    uint v295 = (v277 ? v289 : v156);
    v296 = as_type<float>(v290);
    v297 = as_type<float>(v293);
    v298 = as_type<float>(v294);
    v299 = as_type<float>(v295);
    if (v277) {
        _TEX(_T2fw, v260).write(float4(v296, v297, v298, v299), uint2(v291, v292));
    } else {
    }
    return;
}
