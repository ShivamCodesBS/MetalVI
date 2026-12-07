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
    threadgroup atomic_uint _l0[3];
    uint v0;
    uint v1;
    uint v21;
    uint v24;
    uint v30;
    uint v33;
    uint v35;
    uint v41;
    uint v42;
    bool v43;
    bool v44;
    uint v69;
    bool v70;
    uint v74;
    uint v81;
    uint v165;
    uint v166;
    bool v167;
    uint v174;
    uint v178;
    uint v180;
    uint v184;
    uint v192;
    bool v193;
    uint v239;
    bool v259;
    uint v261;
    uint v264;
    bool v269;
    uint v270;
    uint v272;
    uint v280;
    uint v282;
    uint v285;
    uint v295;
    uint v317;
    uint v318;
    v0 = _gid.x;
    v1 = _gid.y;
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
    _U4 v20 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v21 = v20.y;
    uint v23 = uint(v17 << 3u);
    v24 = uint(v23 + v13);
    uint v25 = uint(7u & v24);
    uint v27 = uint(v24 >> 3u);
    uint v29 = uint(v0 << 3u);
    v30 = uint(v29 | v25);
    uint v32 = uint(v1 << 3u);
    v33 = uint(v32 + v27);
    uint v34 = uint(v21 + 160u);
    v35 = uint(v34 >> 5u);
    constant _Buf *_b1 = _BUF(v35);
    _U4 v38 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    uint v39 = v38.x;
    uint v40 = v38.y;
    v41 = v38.z;
    v42 = v38.w;
    v43 = (v39 > v30);
    v44 = (v40 > v33);
    v81 = v20.x;
    uint v173 = uint(v15 >> 6u);
    v174 = uint(v173 << 1u);
    v178 = uint(v15 & 63u);
    uint v45 = uint(v21 + 32u);
    uint v46 = uint(v45 >> 5u);
    bool v64 = (v43 && v44);
    _U4 v66 = _f4(_TEX(_T2fs, v46).read(uint2(v30, v33), 0u));
    float v67 = as_type<float>(v66.y);
    uint v68 = as_type<uint>(v67);
    v69 = (v64 ? v68 : v30);
    v70 = (0u != v69);
    bool v71 = (v44 && v70);
    bool v72 = (v43 && v71);
    uint v73 = (v72 ? 1u : 0u);
    v74 = (v64 ? v73 : 0u);
    bool v75 = (v70 != true);
    bool v76 = (v44 ? v75 : true);
    bool v77 = (v43 ? v76 : true);
    if (v77) {
        v165 = 0u;
        v166 = v74;
    } else {
        uint v79 = uint(v69 >> 16u);
        uint v82 = uint(v81 + 1376u);
        uint v83 = uint(v82 >> 5u);
        uint v88 = uint(v81 + 3456u);
        uint v89 = uint(v88 >> 5u);
        uint v94 = uint(v79 * 48u);
        uint v95 = uint(v94 + 32u);
        constant _Buf *_b2 = _BUF(v83);
        _U4 v100 = _U4{_ld(_b2->p, v95), 0u, 0u, 0u};
        float v101 = as_type<float>(v100.x);
        uint v102 = as_type<uint>(v101);
        uint v103 = uint(v81 + 960u);
        uint v104 = uint(v103 >> 5u);
        uint v109 = uint(v69 << 16u);
        uint v110 = uint(v109 >> 16u);
        uint v111 = uint(4294967295u + v110);
        uint v112 = uint(v111 * 12u);
        uint v113 = uint(v112 + 8u);
        constant _Buf *_b3 = _BUF(v89);
        _U4 v118 = _U4{_ld(_b3->p, v113), 0u, 0u, 0u};
        float v119 = as_type<float>(v118.x);
        uint v120 = as_type<uint>(v119);
        constant _Buf *_b4 = _BUF(v35);
        _U4 v125 = _U4{_ld(_b4->p, 1u * 16u), _ld(_b4->p, 1u * 16u + 4u), _ld(_b4->p, 1u * 16u + 8u), _ld(_b4->p, 1u * 16u + 12u)};
        uint v126 = v125.x;
        uint v127 = v125.y;
        uint v128 = _fbl(v127);
        uint v129 = uint(v128 & 31u);
        uint v131 = uint(65535u & v102);
        uint v132 = uint(v131 * 8u);
        constant _Buf *_b5 = _BUF(v104);
        _U4 v138 = _U4{_ld(_b5->p, v132), 0u, 0u, 0u};
        float v139 = as_type<float>(v138.x);
        uint v140 = as_type<uint>(v139);
        bool v141 = (0u != v131);
        uint v142 = uint(v126 & v120);
        uint v143 = _fbl(v126);
        uint v144 = uint(v127 & v120);
        uint v145 = uint(v143 & 31u);
        uint v147 = uint(v145 & 31u);
        uint v148 = uint(v142 >> v147);
        uint v149 = uint(v129 & 31u);
        uint v150 = uint(v144 >> v149);
        uint v151 = uint(v150 << 24u);
        bool v153 = (64u > v148);
        uint v155 = uint(v148 << 16u);
        bool v156 = (4294967295u != v140);
        uint v157 = uint(v155 | v140);
        uint v158 = uint(v157 | v151);
        bool v159 = (v153 && v156);
        bool v160 = (v141 && v159);
        bool v161 = (v70 && v160);
        bool v162 = (v44 && v161);
        bool v163 = (v43 && v162);
        uint v164 = (v163 ? 1u : 0u);
        v165 = v158;
        v166 = v164;
    }
    v167 = (0u != v166);
    _U4 v168 = _U4{uint(ulong(simd_ballot(v167))), 0u, 0u, 0u};
    uint v169 = v168.x;
    uint v179 = uint(v178 >> 5u);
    v180 = uint(v174 + v179);
    atomic_store_explicit(&_l0[v180], v169, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v184 = uint(v174 + 1u);
    uint v187 = atomic_load_explicit(&_l0[v174], memory_order_relaxed);
    uint v188 = atomic_load_explicit(&_l0[v184], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v190 = popcount(v187);
    uint v191 = popcount(v188);
    v192 = uint(v190 + v191);
    v193 = (v192 != 0u);
    uint v194 = simd_broadcast_first(v165);
    _U4 v195 = _U4{uint(ulong(simd_ballot(v167))), 0u, 0u, 0u};
    uint v196 = v195.x;
    uint v197 = v195.y;
    uint v198 = _fbl(v196);
    uint v199 = _fbl(v197);
    uint v200 = uint(v199 + 32u);
    bool v201 = (v196 != 0u);
    bool v202 = (v197 != 0u);
    bool v203 = (v201 || v202);
    uint v204 = (v201 ? v198 : v200);
    uint v205 = _lane;
    uint v206 = (v203 ? v204 : v205);
    uint v207 = simd_shuffle(v165, ushort(v206));
    uint v208 = (v203 ? v207 : v194);
    uint v209 = uint(v203);
    atomic_store_explicit(&_l0[v180], v209, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v218 = atomic_load_explicit(&_l0[v174], memory_order_relaxed);
    uint v219 = atomic_load_explicit(&_l0[v184], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v180], v208, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v229 = atomic_load_explicit(&_l0[v174], memory_order_relaxed);
    uint v230 = atomic_load_explicit(&_l0[v184], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v232 = (v218 != 0u);
    bool v233 = (v219 != 0u);
    uint v234 = (v233 ? v230 : v229);
    uint v235 = (v232 ? v229 : v234);
    bool v236 = (v235 == v165);
    bool v237 = (v167 && v236);
    uint v238 = (v237 ? 4294967295u : 0u);
    v239 = (v167 ? v238 : 0u);
    bool v240 = (4294967295u == v239);
    _U4 v241 = _U4{uint(ulong(simd_ballot(v240))), 0u, 0u, 0u};
    uint v242 = v241.x;
    atomic_store_explicit(&_l0[v180], v242, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v252 = atomic_load_explicit(&_l0[v174], memory_order_relaxed);
    uint v253 = atomic_load_explicit(&_l0[v184], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v255 = popcount(v252);
    uint v256 = popcount(v253);
    uint v257 = uint(v255 + v256);
    v259 = (0u == v24);
    bool v260 = (v192 == v257);
    v261 = (v260 ? 1u : 0u);
    uint v263 = uint(v21 + 96u);
    v264 = uint(v263 >> 5u);
    v269 = (v259 && v193);
    v270 = (v269 ? 1u : v24);
    uint v271 = uint(v21 + 128u);
    v272 = uint(v271 >> 5u);
    uint v278 = uint(v261 << 5u);
    v280 = uint(v278 ^ 32u);
    v282 = (v269 ? 1u : v165);
    if (v269) {
        constant _Buf *_b6 = _BUF(v264);
        uint v284 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b6->p + (v280 & ~3u)), v282, memory_order_relaxed);
        v285 = v284;
    } else {
        v285 = v282;
    }
    if (v269) {
        constant _Buf *_b7 = _BUF(v272);
        uint v292 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b7->p + (v280 & ~3u)), v270, memory_order_relaxed);
    } else {
    }
    uint v294 = uint(v21 + 64u);
    v295 = uint(v294 >> 5u);
    uint v300 = uint(v0 & 65535u);
    uint v303 = uint(v1 << 16u);
    uint v305 = uint(v42 * v41);
    uint v306 = uint(v303 | v300);
    bool v308 = (v261 == 0u);
    uint v309 = uint(v305 + 4294967295u);
    uint v311 = uint(v309 - v285);
    uint v312 = (v269 ? v311 : v24);
    bool v313 = (v193 && v308);
    bool v314 = (v259 && v313);
    uint v315 = (v314 ? v312 : v285);
    uint v316 = (v269 ? v315 : v24);
    v317 = (v269 ? v306 : v285);
    v318 = uint(v316 * 4u);
    if (v269) {
        constant _Buf *_b8 = _BUF(v295);
        _st(_b8->p, v318, v317);
    } else {
    }
    return;
}
