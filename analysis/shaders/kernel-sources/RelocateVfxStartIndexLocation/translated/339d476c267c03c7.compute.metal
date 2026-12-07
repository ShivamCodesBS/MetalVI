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
    threadgroup uint _l0[129];
    uint v0;
    uint v1;
    uint v2;
    uint v6;
    uint v8;
    uint v43;
    uint v44;
    uint v46;
    uint v47;
    uint v64;
    uint v86;
    uint v102;
    uint v109;
    ulong v115;
    uint v128;
    uint v133;
    uint v180;
    uint v208;
    uint v225;
    uint v243;
    uint v248;
    uint v254;
    uint v258;
    uint v261;
    uint v269;
    v1 = _gid.x;
    v2 = _lid.x;
    _U4 v5 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v6 = v5.y;
    v8 = uint(v6 >> 5u);
    bool v13 = (0u == v2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v13) {
        uint v15 = uint(v6 + 96u);
        uint v16 = uint(v15 >> 5u);
        uint v21 = reverse_bits(4294967294u);
        uint v22 = uint(v1 * 8u);
        constant _Buf *_b1 = _BUF(v16);
        _U4 v28 = _U4{_ld(_b1->p, v22), 0u, 0u, 0u};
        float v29 = as_type<float>(v28.x);
        uint v30 = as_type<uint>(v29);
        uint v32 = uint(v22 + 4u);
        constant _Buf *_b2 = _BUF(v16);
        _U4 v33 = _U4{_ld(_b2->p, v32), 0u, 0u, 0u};
        float v34 = as_type<float>(v33.x);
        uint v35 = as_type<uint>(v34);
        uint v36 = uint(v6 + 128u);
        uint v37 = uint(v36 >> 5u);
        constant _Buf *_b3 = _BUF(v37);
        _U4 v40 = _U4{_ld(_b3->p, 0u * 16u), _ld(_b3->p, 0u * 16u + 4u), _ld(_b3->p, 0u * 16u + 8u), _ld(_b3->p, 0u * 16u + 12u)};
        uint v41 = v40.w;
        constant _Buf *_b4 = _BUF(v37);
        _U4 v42 = _U4{_ld(_b4->p, 1u * 16u), _ld(_b4->p, 1u * 16u + 4u), _ld(_b4->p, 1u * 16u + 8u), _ld(_b4->p, 1u * 16u + 12u)};
        v43 = v42.y;
        v44 = v42.z;
        constant _Buf *_b5 = _BUF(v37);
        _U4 v45 = _U4{_ld(_b5->p, 2u * 16u), _ld(_b5->p, 2u * 16u + 4u), _ld(_b5->p, 2u * 16u + 8u), _ld(_b5->p, 2u * 16u + 12u)};
        v46 = v45.y;
        v47 = v45.z;
        uint v48 = uint(v41 & 31u);
        float v50 = float(v47);
        float v52 = (1.0f / v50);
        float v55 = (4294966800.0f * v52);
        bool v57 = (v52 == 0.0f);
        float v59 = (v57 ? 0.0f : v55);
        uint v61 = uint(v59);
        uint v62 = simd_broadcast_first(v61);
        uint v63 = simd_broadcast_first(v30);
        v64 = uint(v63 - v43);
        constant _Buf *_b6 = _BUF(v8);
        _U4 v70 = _U4{_ld(_b6->p, v64), 0u, 0u, 0u};
        float v71 = as_type<float>(v70.x);
        uint v72 = as_type<uint>(v71);
        uint v73 = uint(v64 - v44);
        uint v74 = simd_broadcast_first(v72);
        uint v75 = uint(v74 & v21);
        constant _Buf *_b7 = _BUF(v8);
        _st(_b7->p, v64, v75);
        constant _Buf *_b8 = _BUF(v8);
        _U4 v80 = _U4{_ld(_b8->p, v64), 0u, 0u, 0u};
        float v81 = as_type<float>(v80.x);
        uint v82 = as_type<uint>(v81);
        uint v83 = simd_broadcast_first(v82);
        uint v84 = uint(v83 & 16777215u);
        v86 = uint(v48 & 31u);
        uint v87 = uint(v84 << v86);
        uint v89 = uint(0u - v47);
        uint v90 = uint(v87 + v63);
        uint v91 = uint(v89 * v62);
        constant _Buf *_b9 = _BUF(v8);
        _U4 v93 = _U4{_ld(_b9->p, v90), 0u, 0u, 0u};
        float v94 = as_type<float>(v93.x);
        uint v95 = as_type<uint>(v94);
        ulong v96 = ulong(v62);
        ulong v97 = ulong(v91);
        ulong v98 = ulong(v96 * v97);
        ulong v99 = ulong(v98 >> 32ul);
        uint v100 = uint(v99);
        uint v101 = uint(v6 + 32u);
        v102 = uint(v101 >> 5u);
        uint v107 = uint(v62 + v100);
        uint v108 = uint(v6 + 64u);
        v109 = uint(v108 >> 5u);
        ulong v114 = ulong(v73);
        v115 = ulong(v107);
        ulong v116 = ulong(v114 * v115);
        ulong v117 = ulong(v116 >> 32ul);
        uint v118 = uint(v117);
        uint v119 = uint(v118 * v47);
        uint v120 = uint(v73 - v119);
        uint v121 = uint(v118 + 1u);
        uint v122 = simd_broadcast_first(v95);
        uint v123 = uint(v122 & v21);
        bool v125 = (v47 <= v120);
        uint v126 = (v125 ? v121 : v118);
        uint v127 = uint(v120 - v47);
        v128 = simd_broadcast_first(v35);
        uint v130 = (v125 ? v127 : v120);
        uint v131 = uint(v126 + 1u);
        bool v132 = (v47 <= v130);
        v133 = (v132 ? v131 : v126);
        _l0[1u] = v63;
        _l0[2u] = v41;
        bool v142 = (v133 >= v46);
        constant _Buf *_b10 = _BUF(v8);
        _st(_b10->p, v90, v123);
        _l0[0u] = v128;
        if (v142) {
        } else {
            uint v150 = uint(v133 << 2u);
            constant _Buf *_b11 = _BUF(v102);
            uint v157 = atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint *>(_b11->p + (v150 & ~3u)), v64, memory_order_relaxed);
        }
        constant _Buf *_b12 = _BUF(v8);
        _U4 v164 = _U4{_ld(_b12->p, v64), _ld(_b12->p, v64 + 4u), 0u, 0u};
        float v165 = as_type<float>(v164.x);
        uint v166 = as_type<uint>(v165);
        float v167 = as_type<float>(v164.y);
        uint v168 = as_type<uint>(v167);
        uint v170 = uint(v128 >> 1u);
        uint v172 = simd_broadcast_first(v168);
        uint v173 = simd_broadcast_first(v166);
        constant _Buf *_b13 = _BUF(v109);
        _st(_b13->p, v172, v170);
        v180 = uint(v128 - v43);
        uint v181 = uint(v173 & 16777215u);
        uint v183 = uint(4u + v180);
        constant _Buf *_b14 = _BUF(v8);
        _st(_b14->p, v183, v172);
        uint v186 = uint(v181 << v86);
        bool v188 = (v128 == 4294967295u);
        _l0[3u] = v186;
        if (v188) {
        } else {
            constant _Buf *_b15 = _BUF(v8);
            _U4 v198 = _U4{_ld(_b15->p, v180), 0u, 0u, 0u};
            float v199 = as_type<float>(v198.x);
            uint v200 = as_type<uint>(v199);
            uint v201 = simd_broadcast_first(v200);
            uint v202 = uint(v201 & 16777215u);
            uint v204 = uint(v128 + v43);
            uint v206 = uint(v202 << v86);
            v208 = uint(v204 + v206);
            uint v209 = uint(v208 - v44);
            ulong v210 = ulong(v209);
            ulong v212 = ulong(v210 * v115);
            ulong v213 = ulong(v212 >> 32ul);
            uint v214 = uint(v213);
            uint v215 = uint(v214 * v47);
            uint v216 = uint(v209 - v215);
            uint v217 = uint(v214 + 1u);
            bool v218 = (v47 <= v216);
            uint v219 = (v218 ? v217 : v214);
            uint v220 = uint(v216 - v47);
            uint v222 = (v218 ? v220 : v216);
            uint v223 = uint(v219 + 1u);
            bool v224 = (v47 <= v222);
            v225 = (v224 ? v223 : v219);
            bool v226 = (v225 >= v46);
            if (v226) {
            } else {
                uint v228 = uint(v225 << 2u);
                constant _Buf *_b16 = _BUF(v102);
                uint v235 = atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint *>(_b16->p + (v228 & ~3u)), v208, memory_order_relaxed);
            }
        }
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v243 = uint(v2 << 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v248 = _l0[3u];
    bool v249 = (v243 < v248);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v249) {
        v254 = _l0[0u];
        v258 = _l0[1u];
        v0 = 0u;
        v261 = v243;
        while (true) {
            uint v267 = uint(v258 + v261);
            uint v268 = uint(v254 + v261);
            v269 = uint(1024u + v261);
            constant _Buf *_b17 = _BUF(v8);
            _U4 v275 = _U4{_ld(_b17->p, v267), _ld(_b17->p, v267 + 4u), _ld(_b17->p, v267 + 8u), _ld(_b17->p, v267 + 12u)};
            float v276 = as_type<float>(v275.x);
            uint v277 = as_type<uint>(v276);
            float v278 = as_type<float>(v275.y);
            uint v279 = as_type<uint>(v278);
            float v280 = as_type<float>(v275.z);
            uint v281 = as_type<uint>(v280);
            float v282 = as_type<float>(v275.w);
            uint v283 = as_type<uint>(v282);
            constant _Buf *_b18 = _BUF(v8);
            _st(_b18->p, v268, v277);
            _st(_b18->p, v268 + 4u, v279);
            _st(_b18->p, v268 + 8u, v281);
            _st(_b18->p, v268 + 12u, v283);
            bool v286 = (v269 >= v248);
            if (v286) {
            } else {
                uint v287 = uint(v0 + 1u);
                bool v288 = (v287 < 4096u);
                if (v288) {
                    v0 = v287;
                    v261 = v269;
                    continue;
                } else {
                    return;
                }
            }
            break;
        }
    } else {
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
}
