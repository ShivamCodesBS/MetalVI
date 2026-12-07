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
    _U4 v34;
    uint v35;
    uint v36;
    uint v38;
    uint v48;
    bool v49;
    uint v50;
    uint v51;
    uint v60;
    uint v61;
    uint v63;
    uint v99;
    uint v102;
    uint v115;
    uint v162;
    float v174;
    float v180;
    uint v191;
    float v213;
    uint v220;
    uint v222;
    uint v242;
    uint v258;
    uint v305;
    uint v313;
    v3 = _gid.x;
    v4 = _gid.y;
    v5 = _lid.x;
    uint v6 = _lid.y;
    v7 = (0u == v5);
    _U4 v10 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v11 = v10.x;
    uint v12 = uint(v11 + 64u);
    v13 = uint(v12 >> 5u);
    uint v30 = uint(v11 + 128u);
    v31 = uint(v30 >> 5u);
    constant _Buf *_b1 = _BUF(v31);
    v34 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    v35 = v34.z;
    v36 = (v7 ? 1153138688u : v6);
    v38 = (v7 ? 1140457472u : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v7) {
        atomic_store_explicit(&_l0[0u], v38, memory_order_relaxed);
        atomic_store_explicit(&_l0[1u], v36, memory_order_relaxed);
    } else {
    }
    do {
        v48 = uint(v35 * v35);
        v49 = (v48 > v5);
        v50 = uint(v35 * v3);
        v51 = uint(v35 * v4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v49) {
            float v53 = float(v35);
            v60 = v34.x;
            v61 = v34.y;
            uint v62 = uint(v11 + 32u);
            v63 = uint(v62 >> 5u);
            uint v81 = uint(0u - v35);
            float v82 = (1.0f / v53);
            float v85 = (4294966800.0f * v82);
            bool v87 = (v82 == 0.0f);
            float v89 = (v87 ? 0.0f : v85);
            uint v91 = uint(v89);
            uint v92 = simd_broadcast_first(v91);
            uint v93 = uint(v81 * v92);
            ulong v94 = ulong(v92);
            ulong v95 = ulong(v93);
            ulong v96 = ulong(v94 * v95);
            ulong v97 = ulong(v96 >> 32ul);
            uint v98 = uint(v97);
            v99 = uint(v92 + v98);
            v0 = 0u;
            v102 = v5;
            while (true) {
                ulong v107 = ulong(v102);
                ulong v108 = ulong(v99);
                ulong v109 = ulong(v107 * v108);
                ulong v110 = ulong(v109 >> 32ul);
                uint v111 = uint(v110);
                uint v112 = uint(v111 * v35);
                uint v113 = uint(1u + v111);
                uint v114 = uint(v102 - v112);
                v115 = uint(64u + v102);
                bool v116 = (v35 <= v114);
                uint v117 = uint(v114 - v35);
                uint v118 = (v116 ? v113 : v111);
                uint v119 = (v116 ? v117 : v114);
                uint v120 = uint(1u + v118);
                bool v121 = (v35 <= v119);
                uint v122 = uint(v119 - v35);
                uint v123 = (v121 ? v120 : v118);
                uint v124 = (v121 ? v122 : v119);
                uint v125 = uint(v51 + v123);
                uint v126 = uint(v50 + v124);
                _U4 v131 = _f4(_TEX(_T2fs, v63).read(uint2(v126, v125), 0u));
                float v132 = as_type<float>(v131.x);
                float v134 = as_type<float>(v131.y);
                float v137 = as_type<float>(v61);
                float v139 = fma(v134, v137, 1000.0f);
                float v141 = as_type<float>(v60);
                float v143 = fma(v141, v132, v139);
                uint v144 = as_type<uint>(v143);
                uint v148 = atomic_fetch_min_explicit(&_l0[1u], v144, memory_order_relaxed);
                uint v152 = atomic_fetch_max_explicit(&_l0[0u], v144, memory_order_relaxed);
                bool v153 = (v48 <= v115);
                if (v153) {
                } else {
                    uint v154 = uint(v0 + 1u);
                    bool v155 = (v154 < 4096u);
                    if (v155) {
                        v0 = v154;
                        v102 = v115;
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
        v162 = uint(v50 * v35);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v167 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
        uint v171 = atomic_load_explicit(&_l0[1u], memory_order_relaxed);
        float v173 = as_type<float>(v171);
        v174 = (-1000.0f + v173);
        float v177 = as_type<float>(v167);
        float v178 = (-1000.0f + v177);
        v180 = (v178 - v174);
        bool v183 = (1e-5f >= v180);
        if (v183) {
            if (v49) {
                v2 = 0u;
                v305 = v5;
                while (true) {
                    uint v312 = uint(v162 + v305);
                    v313 = uint(64u + v305);
                    _TEX(_T2fw, v13).write(float4(0.0f, 0.0f, 0.0f, 0.0f), uint2(v312, v4));
                    bool v323 = (v48 <= v313);
                    if (v323) {
                    } else {
                        uint v324 = uint(v2 + 1u);
                        bool v325 = (v324 < 4096u);
                        if (v325) {
                            v2 = v324;
                            v305 = v313;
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
            if (v49) {
                float v184 = float(v35);
                constant _Buf *_b2 = _BUF(v31);
                _U4 v190 = _U4{_ld(_b2->p, 1u * 16u), _ld(_b2->p, 1u * 16u + 4u), _ld(_b2->p, 1u * 16u + 8u), _ld(_b2->p, 1u * 16u + 12u)};
                v191 = v190.x;
                uint v192 = uint(0u - v35);
                float v193 = (1.0f / v180);
                float v195 = (1.0f / v184);
                float v198 = (4294966800.0f * v195);
                bool v200 = (v195 == 0.0f);
                float v202 = (v200 ? 0.0f : v198);
                uint v204 = uint(v202);
                uint v205 = simd_broadcast_first(v204);
                float v206 = float(v191);
                uint v208 = uint(v192 * v205);
                float v209 = (v206 * v193);
                bool v210 = (v206 == 0.0f);
                bool v211 = (v193 == 0.0f);
                bool v212 = (v210 || v211);
                v213 = (v212 ? 0.0f : v209);
                ulong v215 = ulong(v205);
                ulong v216 = ulong(v208);
                ulong v217 = ulong(v215 * v216);
                ulong v218 = ulong(v217 >> 32ul);
                uint v219 = uint(v218);
                v220 = uint(v205 + v219);
                v222 = uint(v11 >> 5u);
                v1 = 0u;
                v242 = v5;
                while (true) {
                    ulong v249 = ulong(v242);
                    ulong v250 = ulong(v220);
                    ulong v251 = ulong(v249 * v250);
                    ulong v252 = ulong(v251 >> 32ul);
                    uint v253 = uint(v252);
                    uint v254 = uint(v253 * v35);
                    uint v255 = uint(1u + v253);
                    uint v256 = uint(v242 - v254);
                    uint v257 = uint(v162 + v242);
                    v258 = uint(64u + v242);
                    bool v259 = (v35 <= v256);
                    uint v260 = uint(v256 - v35);
                    uint v261 = (v259 ? v255 : v253);
                    uint v262 = (v259 ? v260 : v256);
                    uint v263 = uint(1u + v261);
                    bool v264 = (v35 <= v262);
                    uint v265 = uint(v262 - v35);
                    uint v266 = (v264 ? v263 : v261);
                    uint v267 = (v264 ? v265 : v262);
                    uint v268 = uint(v51 + v266);
                    uint v269 = uint(v50 + v267);
                    _U4 v274 = _f4(_TEX(_T2fs, v222).read(uint2(v269, v268), 0u));
                    float v275 = as_type<float>(v274.x);
                    float v278 = (v275 - v174);
                    float v280 = (v278 * v213);
                    bool v281 = (v278 == 0.0f);
                    bool v282 = (v213 == 0.0f);
                    bool v283 = (v281 || v282);
                    float v284 = (v283 ? 0.0f : v280);
                    float v286 = rint(v284);
                    uint v288 = uint(v286);
                    bool v289 = (v191 < v288);
                    uint v290 = (v289 ? v191 : v288);
                    float v291 = as_type<float>(v290);
                    _TEX(_T2fw, v13).write(float4(v291, v291, v291, v291), uint2(v257, v4));
                    bool v300 = (v48 <= v258);
                    if (v300) {
                    } else {
                        uint v301 = uint(v1 + 1u);
                        bool v302 = (v301 < 4096u);
                        if (v302) {
                            v1 = v301;
                            v242 = v258;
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
            uint v335 = uint(v11 + 96u);
            uint v336 = uint(v335 >> 5u);
            uint v356 = atomic_load_explicit(&_l0[0u], memory_order_relaxed);
            uint v360 = atomic_load_explicit(&_l0[1u], memory_order_relaxed);
            float v362 = as_type<float>(v360);
            float v363 = (-1000.0f + v362);
            float v366 = as_type<float>(v356);
            float v367 = (-1000.0f + v366);
            _TEX(_T2fw, v336).write(float4(v363, v367, v363, v363), uint2(v3, v4));
            return;
        } else {
            return;
        }
    } while (false);
    _jmp = 0u;
    return;
}
