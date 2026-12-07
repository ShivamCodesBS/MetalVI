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
typedef texture_buffer<float, access::read> _Tbfr;
typedef texture_buffer<float, access::read_write> _Tbfw;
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
    uint v1;
    uint v5;
    uint v23;
    uint v24;
    float v34;
    float v42;
    float v45;
    float v48;
    float v51;
    float v54;
    uint v57;
    uint v63;
    uint v81;
    uint v101;
    uint v170;
    uint v174;
    float v194;
    uint v207;
    uint v211;
    uint v212;
    uint v213;
    bool v305;
    uint v0 = _gid.x;
    v1 = _lid.x;
    _U4 v4 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v5 = v4.y;
    uint v7 = uint(v5 >> 5u);
    uint v12 = uint(v5 + 64u);
    uint v13 = uint(v12 >> 5u);
    _U4 v18 = _f4(_TEX(_Tbfr, v7).read(uint(v0)));
    float v19 = as_type<float>(v18.x);
    uint v20 = as_type<uint>(v19);
    float v21 = as_type<float>(v18.y);
    uint v22 = as_type<uint>(v21);
    v23 = simd_broadcast_first(v22);
    v24 = simd_broadcast_first(v20);
    uint v26 = uint(v23 << 6u);
    uint v27 = uint(v26 + v1);
    uint v29 = uint(v27 << 1u);
    uint v31 = uint(v27 << 2u);
    uint v32 = uint(v31 + v29);
    _U4 v33 = _f4(_TEX(_Tbfr, v13).read(uint(v32)));
    v34 = as_type<float>(v33.x);
    uint v36 = uint(1u | v32);
    uint v37 = uint(2u + v32);
    uint v38 = uint(3u + v32);
    uint v39 = uint(4u + v32);
    uint v40 = uint(5u + v32);
    _U4 v41 = _f4(_TEX(_Tbfr, v13).read(uint(v36)));
    v42 = as_type<float>(v41.x);
    _U4 v44 = _f4(_TEX(_Tbfr, v13).read(uint(v37)));
    v45 = as_type<float>(v44.x);
    _U4 v47 = _f4(_TEX(_Tbfr, v13).read(uint(v38)));
    v48 = as_type<float>(v47.x);
    _U4 v50 = _f4(_TEX(_Tbfr, v13).read(uint(v39)));
    v51 = as_type<float>(v50.x);
    _U4 v53 = _f4(_TEX(_Tbfr, v13).read(uint(v40)));
    v54 = as_type<float>(v53.x);
    uint v56 = uint(v5 + 224u);
    v57 = uint(v56 >> 5u);
    uint v62 = uint(v5 + 320u);
    v63 = uint(v62 >> 5u);
    uint v80 = uint(v5 + 160u);
    v81 = uint(v80 >> 5u);
    uint v100 = uint(v24 << 6u);
    v101 = uint(v100 + v1);
    bool v102 = (0u == v1);
    if (v102) {
        uint v103 = uint(v5 + 256u);
        uint v104 = uint(v103 >> 5u);
        uint v109 = uint(v5 + 128u);
        uint v110 = uint(v109 >> 5u);
        uint v115 = uint(v5 + 32u);
        uint v116 = uint(v115 >> 5u);
        uint v121 = uint(v5 + 288u);
        uint v122 = uint(v121 >> 5u);
        uint v127 = uint(v5 + 192u);
        uint v128 = uint(v127 >> 5u);
        uint v133 = uint(v5 + 96u);
        uint v134 = uint(v133 >> 5u);
        _U4 v139 = _f4(_TEX(_Tbfr, v116).read(uint(v23)));
        float v140 = as_type<float>(v139.x);
        _U4 v142 = _f4(_TEX(_Tbfr, v110).read(uint(v23)));
        float v143 = as_type<float>(v142.x);
        _U4 v145 = _f4(_TEX(_Tbfr, v134).read(uint(v23)));
        float v146 = as_type<float>(v145.x);
        _TEX(_Tbfw, v104).write(float4(v140, v140, v140, v140), uint(v24));
        _TEX(_Tbfw, v128).write(float4(v143, v143, v143, v143), uint(v24));
        _TEX(_Tbfw, v122).write(float4(v146, v146, v146, v146), uint(v24));
    } else {
    }
    v170 = uint(7u & v1);
    uint v171 = uint(v23 & 127u);
    v174 = uint(v1 >> 3u);
    uint v175 = uint(v171 << 8u);
    uint v176 = uint(v175 >> 8u);
    uint v179 = uint(v176 * 10u);
    uint v181 = uint(v23 >> 7u);
    uint v183 = uint(v181 * 10u);
    uint v184 = uint(1u | v179);
    uint v185 = uint(v183 | 1u);
    uint v187 = uint(v185 + v174);
    uint v188 = uint(v184 + v170);
    _U4 v193 = _f4(_TEX(_T2fs, v81).read(uint2(v188, v187), 0u));
    v194 = as_type<float>(v193.x);
    uint v197 = uint(v101 << 1u);
    uint v198 = uint(v24 & 127u);
    uint v201 = uint(v24 >> 7u);
    uint v203 = uint(v198 << 8u);
    uint v204 = uint(v203 >> 8u);
    v207 = uint(v204 * 10u);
    uint v209 = uint(v101 << 2u);
    uint v210 = uint(v209 + v197);
    v211 = uint(v201 * 10u);
    v212 = uint(1u | v207);
    v213 = uint(v211 | 1u);
    uint v215 = uint(1u | v210);
    uint v216 = uint(2u + v210);
    _TEX(_Tbfw, v57).write(float4(v34, v34, v34, v34), uint(v210));
    _TEX(_Tbfw, v57).write(float4(v42, v42, v42, v42), uint(v215));
    _TEX(_Tbfw, v57).write(float4(v45, v45, v45, v45), uint(v216));
    uint v236 = uint(v213 + v174);
    uint v237 = uint(3u + v210);
    uint v238 = uint(4u + v210);
    uint v239 = uint(5u + v210);
    uint v240 = uint(v212 + v170);
    _TEX(_Tbfw, v57).write(float4(v48, v48, v48, v48), uint(v237));
    _TEX(_Tbfw, v57).write(float4(v51, v51, v51, v51), uint(v238));
    _TEX(_Tbfw, v57).write(float4(v54, v54, v54, v54), uint(v239));
    _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v240, v236));
    bool v265 = (0u == v170);
    if (v265) {
        uint v266 = uint(7u - v174);
        uint v267 = uint(v213 + v266);
        _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v207, v267));
        bool v277 = (0u == v174);
        if (v277) {
            uint v278 = uint(v213 + 8u);
            uint v279 = uint(8u + v212);
            _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v279, v278));
        } else {
        }
        bool v291 = (7u == v174);
        if (v291) {
            uint v292 = uint(8u + v212);
            _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v292, v211));
        } else {
        }
    } else {
    }
    v305 = (0u == v174);
    if (v305) {
        uint v306 = uint(v170 ^ 7u);
        uint v307 = uint(v306 + v212);
        _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v307, v211));
    } else {
    }
    bool v319 = (7u == v170);
    if (v319) {
        uint v320 = uint(7u - v174);
        uint v321 = uint(8u + v212);
        uint v322 = uint(v213 + v320);
        _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v321, v322));
        bool v332 = (7u == v174);
        if (v332) {
            _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v207, v211));
        } else {
        }
        if (v305) {
            uint v343 = uint(v213 + 8u);
            _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v207, v343));
        } else {
        }
    } else {
    }
    bool v353 = (7u == v174);
    if (v353) {
        uint v354 = uint(v213 + 8u);
        uint v355 = uint(v170 ^ 7u);
        uint v356 = uint(v355 + v212);
        _TEX(_T2fw, v63).write(float4(v194, v194, v194, v194), uint2(v356, v354));
    } else {
    }
    return;
}
