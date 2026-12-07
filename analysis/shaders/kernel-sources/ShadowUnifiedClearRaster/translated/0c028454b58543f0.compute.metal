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
typedef texture_buffer<float, access::read_write> _Tbfw;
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
    uint v17;
    uint v21;
    uint v24;
    uint v27;
    uint v30;
    uint v36;
    uint v37;
    uint v38;
    uint v41;
    uint v59;
    uint v66;
    uint v84;
    uint v86;
    uint v104;
    uint v123;
    uint v130;
    uint v151;
    bool v152;
    uint v154;
    uint v160;
    uint v167;
    uint v169;
    uint v174;
    uint v182;
    bool v192;
    uint v194;
    uint v199;
    uint v200;
    uint v208;
    uint v215;
    uint v222;
    uint v229;
    uint v236;
    uint v243;
    uint v250;
    uint v257;
    uint v264;
    uint v271;
    uint v278;
    uint v285;
    uint v292;
    uint v299;
    uint v306;
    uint v313;
    uint v320;
    uint v327;
    uint v334;
    uint v341;
    uint v348;
    uint v355;
    uint v362;
    uint v369;
    float v380;
    uint v381;
    uint v402;
    uint v404;
    uint v458;
    bool v468;
    float v475;
    uint v476;
    bool v479;
    bool v482;
    bool v538;
    uint v670;
    uint v677;
    uint v680;
    uint v681;
    uint v682;
    uint v685;
    uint v686;
    uint v687;
    uint v690;
    uint v691;
    uint v692;
    uint v700;
    uint v703;
    uint v704;
    uint v705;
    uint v708;
    uint v709;
    uint v710;
    uint v713;
    uint v714;
    uint v715;
    bool v736;
    bool v758;
    float v769;
    float v772;
    float v775;
    float v796;
    uint v797;
    uint v838;
    float v857;
    uint v858;
    uint v898;
    float v919;
    uint v920;
    uint v960;
    float v979;
    uint v980;
    uint v1021;
    uint v1082;
    uint v1211;
    uint v1212;
    uint v1215;
    uint v1216;
    bool v1217;
    uint v1225;
    uint v1228;
    uint v1230;
    uint v1234;
    uint v1247;
    uint v1287;
    uint v1289;
    uint v1290;
    uint v1291;
    uint v1292;
    uint v1293;
    uint v1308;
    uint v1312;
    bool v1355;
    uint v1360;
    bool v1365;
    uint v1367;
    uint v1375;
    uint v1385;
    bool v1387;
    uint v1388;
    uint v1394;
    uint v1416;
    uint v1749;
    uint v1751;
    uint v1753;
    uint v1767;
    float v1768;
    float v1769;
    float v1770;
    float v1771;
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
    uint v13 = uint(v12 % 16u);
    uint v14 = _lane;
    uint v15 = uint(v11 + v14);
    uint v16 = uint(v15 / 16u);
    v17 = uint(v16 % 16u);
    _U4 v20 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v21 = v20.y;
    uint v23 = uint(v1 << 4u);
    v24 = uint(v23 + v17);
    uint v26 = uint(v0 << 4u);
    v27 = uint(v26 + v13);
    uint v29 = uint(v17 << 4u);
    v30 = uint(v29 + v13);
    uint v31 = uint(v21 + 224u);
    uint v32 = uint(v31 >> 5u);
    constant _Buf *_b1 = _BUF(v32);
    _U4 v35 = _U4{_ld(_b1->p, 0u * 16u), _ld(_b1->p, 0u * 16u + 4u), _ld(_b1->p, 0u * 16u + 8u), _ld(_b1->p, 0u * 16u + 12u)};
    v36 = v35.x;
    v37 = v35.y;
    v38 = v35.z;
    uint v40 = uint(v21 + 128u);
    v41 = uint(v40 >> 5u);
    v59 = uint(v21 >> 5u);
    uint v65 = uint(v21 + 96u);
    v66 = uint(v65 >> 5u);
    v84 = v20.x;
    uint v85 = uint(v84 + 2016u);
    v86 = uint(v85 >> 5u);
    uint v103 = uint(v84 + 1440u);
    v104 = uint(v103 >> 5u);
    uint v122 = uint(v84 + 320u);
    v123 = uint(v122 >> 5u);
    uint v129 = uint(v84 + 1184u);
    v130 = uint(v129 >> 5u);
    uint v148 = uint(v24 * v38);
    uint v150 = uint(v148 << 4u);
    v151 = uint(v150 + v27);
    v152 = (25u > v151);
    uint v1223 = uint(v15 >> 6u);
    uint v1224 = uint(v1223 << 1u);
    v1225 = uint(128u + v1224);
    v1228 = uint(v15 & 63u);
    uint v153 = uint(v84 + 1952u);
    v154 = uint(v153 >> 5u);
    uint v159 = uint(v21 + 32u);
    v160 = uint(v159 >> 5u);
    uint v166 = uint(v151 << 5u);
    v167 = (v152 ? v166 : 0u);
    v169 = (v152 ? 1u : 0u);
    if (v152) {
        constant _Buf *_b2 = _BUF(v154);
        _st(_b2->p, v167, 0u);
        _st(_b2->p, v167 + 4u, v169);
        _st(_b2->p, v167 + 8u, v169);
    } else {
    }
    v174 = uint(v151 * 8u);
    if (v152) {
        constant _Buf *_b3 = _BUF(v160);
        _st(_b3->p, v174, 0u);
    } else {
    }
    v182 = uint(v174 + 4u);
    if (v152) {
        constant _Buf *_b4 = _BUF(v160);
        _st(_b4->p, v182, 0u);
    } else {
    }
    uint v188 = uint(v37 + 1023u);
    uint v190 = uint(v188 >> 10u);
    v192 = (v190 > v151);
    uint v193 = uint(v21 + 64u);
    v194 = uint(v193 >> 5u);
    v199 = (v192 ? 0u : v17);
    v200 = uint(v151 * 100u);
    if (v192) {
        constant _Buf *_b5 = _BUF(v194);
        _st(_b5->p, v200, v199);
    } else {
    }
    v208 = uint(v200 + 4u);
    if (v192) {
        constant _Buf *_b6 = _BUF(v194);
        _st(_b6->p, v208, v199);
    } else {
    }
    v215 = uint(v200 + 8u);
    if (v192) {
        constant _Buf *_b7 = _BUF(v194);
        _st(_b7->p, v215, v199);
    } else {
    }
    v222 = uint(v200 + 12u);
    if (v192) {
        constant _Buf *_b8 = _BUF(v194);
        _st(_b8->p, v222, v199);
    } else {
    }
    v229 = uint(v200 + 16u);
    if (v192) {
        constant _Buf *_b9 = _BUF(v194);
        _st(_b9->p, v229, v199);
    } else {
    }
    v236 = uint(v200 + 20u);
    if (v192) {
        constant _Buf *_b10 = _BUF(v194);
        _st(_b10->p, v236, v199);
    } else {
    }
    v243 = uint(v200 + 24u);
    if (v192) {
        constant _Buf *_b11 = _BUF(v194);
        _st(_b11->p, v243, v199);
    } else {
    }
    v250 = uint(v200 + 28u);
    if (v192) {
        constant _Buf *_b12 = _BUF(v194);
        _st(_b12->p, v250, v199);
    } else {
    }
    v257 = uint(v200 + 32u);
    if (v192) {
        constant _Buf *_b13 = _BUF(v194);
        _st(_b13->p, v257, v199);
    } else {
    }
    v264 = uint(v200 + 36u);
    if (v192) {
        constant _Buf *_b14 = _BUF(v194);
        _st(_b14->p, v264, v199);
    } else {
    }
    v271 = uint(v200 + 40u);
    if (v192) {
        constant _Buf *_b15 = _BUF(v194);
        _st(_b15->p, v271, v199);
    } else {
    }
    v278 = uint(v200 + 44u);
    if (v192) {
        constant _Buf *_b16 = _BUF(v194);
        _st(_b16->p, v278, v199);
    } else {
    }
    v285 = uint(v200 + 48u);
    if (v192) {
        constant _Buf *_b17 = _BUF(v194);
        _st(_b17->p, v285, v199);
    } else {
    }
    v292 = uint(v200 + 52u);
    if (v192) {
        constant _Buf *_b18 = _BUF(v194);
        _st(_b18->p, v292, v199);
    } else {
    }
    v299 = uint(v200 + 56u);
    if (v192) {
        constant _Buf *_b19 = _BUF(v194);
        _st(_b19->p, v299, v199);
    } else {
    }
    v306 = uint(v200 + 60u);
    if (v192) {
        constant _Buf *_b20 = _BUF(v194);
        _st(_b20->p, v306, v199);
    } else {
    }
    v313 = uint(v200 + 64u);
    if (v192) {
        constant _Buf *_b21 = _BUF(v194);
        _st(_b21->p, v313, v199);
    } else {
    }
    v320 = uint(v200 + 68u);
    if (v192) {
        constant _Buf *_b22 = _BUF(v194);
        _st(_b22->p, v320, v199);
    } else {
    }
    v327 = uint(v200 + 72u);
    if (v192) {
        constant _Buf *_b23 = _BUF(v194);
        _st(_b23->p, v327, v199);
    } else {
    }
    v334 = uint(v200 + 76u);
    if (v192) {
        constant _Buf *_b24 = _BUF(v194);
        _st(_b24->p, v334, v199);
    } else {
    }
    v341 = uint(v200 + 80u);
    if (v192) {
        constant _Buf *_b25 = _BUF(v194);
        _st(_b25->p, v341, v199);
    } else {
    }
    v348 = uint(v200 + 84u);
    if (v192) {
        constant _Buf *_b26 = _BUF(v194);
        _st(_b26->p, v348, v199);
    } else {
    }
    v355 = uint(v200 + 88u);
    if (v192) {
        constant _Buf *_b27 = _BUF(v194);
        _st(_b27->p, v355, v199);
    } else {
    }
    v362 = uint(v200 + 92u);
    if (v192) {
        constant _Buf *_b28 = _BUF(v194);
        _st(_b28->p, v362, v199);
    } else {
    }
    v369 = uint(v200 + 96u);
    if (v192) {
        constant _Buf *_b29 = _BUF(v194);
        _st(_b29->p, v369, v199);
    } else {
    }
    _U4 v379 = _f4(_TEX(_T2fs, v130).read(uint2(v27, v24), 0u));
    v380 = as_type<float>(v379.x);
    v381 = as_type<uint>(v380);
    constant _Buf *_b30 = _BUF(v123);
    _U4 v387 = _U4{_ld(_b30->p, 1324u), 0u, 0u, 0u};
    float v388 = as_type<float>(v387.x);
    uint v389 = as_type<uint>(v388);
    uint v393 = uint(v36 >> 16u);
    uint v399 = uint(v393 & 1u);
    bool v400 = (v399 != 0u);
    v402 = (v400 ? 255u : 0u);
    v404 = uint(v30 >> 6u);
    _TEX(_T2fw, v86).write(float4(0.0f, 0.0f, 0.0f, 0.0f), uint2(v27, v24));
    float v414 = as_type<float>(v402);
    _TEX(_T2fw, v66).write(float4(v414, v414, v414, v414), uint2(v27, v24));
    bool v423 = (v389 == 1065353216u);
    if (v423) {
        v458 = 0u;
    } else {
        constant _Buf *_b31 = _BUF(v59);
        _U4 v429 = _U4{_ld(_b31->p, 68u), 0u, 0u, 0u};
        float v430 = as_type<float>(v429.x);
        uint v433 = uint(v430);
        uint v434 = uint(v84 + 544u);
        uint v435 = uint(v434 >> 5u);
        uint v440 = uint(v433 * v24);
        uint v441 = uint(v440 + v27);
        uint v443 = uint(v441 >> 5u);
        uint v444 = uint(v441 & 31u);
        uint v445 = uint(1u << v444);
        uint v446 = uint(v443 * 4u);
        constant _Buf *_b32 = _BUF(v435);
        _U4 v452 = _U4{_ld(_b32->p, v446), 0u, 0u, 0u};
        float v453 = as_type<float>(v452.x);
        uint v454 = as_type<uint>(v453);
        uint v455 = uint(v445 & v454);
        bool v456 = (0u != v455);
        uint v457 = (v456 ? 4294967295u : 0u);
        v458 = v457;
    }
    uint v460 = uint(v84 + 2240u);
    uint v461 = uint(v460 >> 5u);
    constant _Buf *_b33 = _BUF(v461);
    _U4 v464 = _U4{_ld(_b33->p, 14u * 16u), _ld(_b33->p, 14u * 16u + 4u), _ld(_b33->p, 14u * 16u + 8u), _ld(_b33->p, 14u * 16u + 12u)};
    uint v465 = v464.y;
    uint v466 = uint(v465 & 1u);
    v468 = (v466 == 1u);
    bool v469 = (v466 == 0u);
    if (v469) {
        v1287 = v381;
        v1289 = 0u;
        v1290 = 1065353216u;
        v1291 = 0u;
        v1292 = v402;
        v1293 = v402;
    } else {
        _U4 v474 = _f4(_TEX(_T2fs, v104).read(uint2(v27, v24), 0u));
        v475 = as_type<float>(v474.x);
        v476 = as_type<uint>(v475);
        v479 = (0.0f != v475);
        v482 = (v475 > v380);
        constant _Buf *_b34 = _BUF(v123);
        _U4 v488 = _U4{_ld(_b34->p, 900u), 0u, 0u, 0u};
        float v489 = as_type<float>(v488.x);
        uint v490 = as_type<uint>(v489);
        constant _Buf *_b35 = _BUF(v123);
        _U4 v492 = _U4{_ld(_b35->p, 904u), 0u, 0u, 0u};
        float v493 = as_type<float>(v492.x);
        uint v494 = as_type<uint>(v493);
        uint v495 = uint(v84 + 1408u);
        uint v496 = uint(v495 >> 5u);
        bool v514 = (v479 && v482);
        uint v516 = uint(v24 >> 4u);
        uint v517 = (v514 ? v516 : 0u);
        uint v518 = uint(v490 + 4294967295u);
        uint v519 = uint(v494 + 4294967295u);
        bool v520 = (v518 < v27);
        uint v521 = (v520 ? v518 : v27);
        uint v522 = (v514 ? v521 : 1065353216u);
        bool v523 = (v519 < v517);
        uint v524 = (v523 ? v519 : v517);
        uint v525 = (v514 ? v524 : 0u);
        _U4 v526 = _f4(_TEX(_T2fs, v496).read(uint2(v522, v525), 0u));
        float v527 = as_type<float>(v526.x);
        uint v528 = as_type<uint>(v527);
        uint v529 = (v514 ? v528 : 0u);
        uint v530 = uint(15u & v24);
        uint v531 = (v514 ? v530 : 1065353216u);
        uint v532 = uint(v531 & 31u);
        uint v533 = uint(1u << v532);
        uint v534 = (v514 ? v533 : 1065353216u);
        uint v535 = uint(v529 & v534);
        uint v536 = (v514 ? v535 : 1065353216u);
        v538 = (0u == v536);
        bool v539 = (v538 != true);
        bool v540 = (v482 ? v539 : true);
        bool v541 = (v479 ? v540 : true);
        if (v541) {
            v1211 = v381;
            v1212 = 0u;
            v1215 = v402;
            v1216 = v402;
        } else {
            constant _Buf *_b36 = _BUF(v59);
            _U4 v547 = _U4{_ld(_b36->p, 8u), 0u, 0u, 0u};
            float v548 = as_type<float>(v547.x);
            constant _Buf *_b37 = _BUF(v59);
            _U4 v551 = _U4{_ld(_b37->p, 12u), 0u, 0u, 0u};
            float v552 = as_type<float>(v551.x);
            constant _Buf *_b38 = _BUF(v59);
            _U4 v555 = _U4{_ld(_b38->p, 16u), 0u, 0u, 0u};
            float v556 = as_type<float>(v555.x);
            constant _Buf *_b39 = _BUF(v59);
            _U4 v559 = _U4{_ld(_b39->p, 20u), 0u, 0u, 0u};
            float v560 = as_type<float>(v559.x);
            constant _Buf *_b40 = _BUF(v59);
            _U4 v563 = _U4{_ld(_b40->p, 24u), 0u, 0u, 0u};
            float v564 = as_type<float>(v563.x);
            constant _Buf *_b41 = _BUF(v59);
            _U4 v567 = _U4{_ld(_b41->p, 28u), 0u, 0u, 0u};
            float v568 = as_type<float>(v567.x);
            constant _Buf *_b42 = _BUF(v59);
            _U4 v571 = _U4{_ld(_b42->p, 32u), 0u, 0u, 0u};
            float v572 = as_type<float>(v571.x);
            constant _Buf *_b43 = _BUF(v59);
            _U4 v575 = _U4{_ld(_b43->p, 36u), 0u, 0u, 0u};
            float v576 = as_type<float>(v575.x);
            constant _Buf *_b44 = _BUF(v59);
            _U4 v579 = _U4{_ld(_b44->p, 40u), 0u, 0u, 0u};
            float v580 = as_type<float>(v579.x);
            constant _Buf *_b45 = _BUF(v59);
            _U4 v583 = _U4{_ld(_b45->p, 44u), 0u, 0u, 0u};
            float v584 = as_type<float>(v583.x);
            constant _Buf *_b46 = _BUF(v59);
            _U4 v587 = _U4{_ld(_b46->p, 48u), 0u, 0u, 0u};
            float v588 = as_type<float>(v587.x);
            constant _Buf *_b47 = _BUF(v59);
            _U4 v595 = _U4{_ld(_b47->p, 76u), 0u, 0u, 0u};
            float v596 = as_type<float>(v595.x);
            constant _Buf *_b48 = _BUF(v59);
            _U4 v599 = _U4{_ld(_b48->p, 80u), 0u, 0u, 0u};
            float v600 = as_type<float>(v599.x);
            float v602 = float(v24);
            float v603 = (v602 * 2.0f);
            float v605 = float(v27);
            float v606 = (v605 * 2.0f);
            float v610 = (v552 + 1.0f);
            uint v612 = uint(v21 + 160u);
            uint v613 = uint(v612 >> 5u);
            constant _Buf *_b49 = _BUF(v613);
            _U4 v616 = _U4{_ld(_b49->p, 0u * 16u), _ld(_b49->p, 0u * 16u + 4u), _ld(_b49->p, 0u * 16u + 8u), _ld(_b49->p, 0u * 16u + 12u)};
            uint v617 = v616.x;
            uint v618 = v616.y;
            uint v619 = v616.z;
            constant _Buf *_b50 = _BUF(v613);
            _U4 v621 = _U4{_ld(_b50->p, 1u * 16u), _ld(_b50->p, 1u * 16u + 4u), _ld(_b50->p, 1u * 16u + 8u), _ld(_b50->p, 1u * 16u + 12u)};
            uint v622 = v621.x;
            uint v623 = v621.y;
            uint v624 = v621.z;
            uint v626 = uint(v21 + 192u);
            uint v627 = uint(v626 >> 5u);
            constant _Buf *_b51 = _BUF(v627);
            _U4 v630 = _U4{_ld(_b51->p, 11u * 16u), _ld(_b51->p, 11u * 16u + 4u), _ld(_b51->p, 11u * 16u + 8u), _ld(_b51->p, 11u * 16u + 12u)};
            uint v631 = v630.x;
            uint v632 = v630.y;
            uint v633 = v630.z;
            constant _Buf *_b52 = _BUF(v613);
            _U4 v635 = _U4{_ld(_b52->p, 2u * 16u), _ld(_b52->p, 2u * 16u + 4u), _ld(_b52->p, 2u * 16u + 8u), _ld(_b52->p, 2u * 16u + 12u)};
            uint v636 = v635.x;
            uint v637 = v635.y;
            uint v638 = v635.z;
            float v640 = (-0.0f - v603);
            float v643 = fma(v640, v600, 1.0f);
            float v646 = (v610 - v475);
            float v650 = fma(v606, v596, -1.0f);
            constant _Buf *_b53 = _BUF(v613);
            _U4 v652 = _U4{_ld(_b53->p, 28u * 16u), _ld(_b53->p, 28u * 16u + 4u), _ld(_b53->p, 28u * 16u + 8u), _ld(_b53->p, 28u * 16u + 12u)};
            uint v653 = v652.y;
            float v656 = fma(v560, v643, v564);
            float v658 = (1.0f / v646);
            float v662 = fma(v572, v643, v576);
            float v666 = fma(v643, v584, v588);
            constant _Buf *_b54 = _BUF(v613);
            _U4 v668 = _U4{_ld(_b54->p, 8u * 16u), _ld(_b54->p, 8u * 16u + 4u), _ld(_b54->p, 8u * 16u + 8u), _ld(_b54->p, 8u * 16u + 12u)};
            uint v669 = v668.z;
            v670 = v668.w;
            float v672 = fma(v556, v650, v656);
            constant _Buf *_b55 = _BUF(v613);
            _U4 v674 = _U4{_ld(_b55->p, 13u * 16u), _ld(_b55->p, 13u * 16u + 4u), _ld(_b55->p, 13u * 16u + 8u), _ld(_b55->p, 13u * 16u + 12u)};
            uint v675 = v674.x;
            uint v676 = v674.y;
            v677 = v674.z;
            constant _Buf *_b56 = _BUF(v613);
            _U4 v679 = _U4{_ld(_b56->p, 14u * 16u), _ld(_b56->p, 14u * 16u + 4u), _ld(_b56->p, 14u * 16u + 8u), _ld(_b56->p, 14u * 16u + 12u)};
            v680 = v679.x;
            v681 = v679.y;
            v682 = v679.z;
            constant _Buf *_b57 = _BUF(v613);
            _U4 v684 = _U4{_ld(_b57->p, 15u * 16u), _ld(_b57->p, 15u * 16u + 4u), _ld(_b57->p, 15u * 16u + 8u), _ld(_b57->p, 15u * 16u + 12u)};
            v685 = v684.x;
            v686 = v684.y;
            v687 = v684.z;
            constant _Buf *_b58 = _BUF(v613);
            _U4 v689 = _U4{_ld(_b58->p, 16u * 16u), _ld(_b58->p, 16u * 16u + 4u), _ld(_b58->p, 16u * 16u + 8u), _ld(_b58->p, 16u * 16u + 12u)};
            v690 = v689.x;
            v691 = v689.y;
            v692 = v689.z;
            float v695 = fma(v568, v650, v662);
            constant _Buf *_b59 = _BUF(v613);
            _U4 v697 = _U4{_ld(_b59->p, 9u * 16u), _ld(_b59->p, 9u * 16u + 4u), _ld(_b59->p, 9u * 16u + 8u), _ld(_b59->p, 9u * 16u + 12u)};
            uint v698 = v697.x;
            uint v699 = v697.y;
            v700 = v697.z;
            constant _Buf *_b60 = _BUF(v613);
            _U4 v702 = _U4{_ld(_b60->p, 10u * 16u), _ld(_b60->p, 10u * 16u + 4u), _ld(_b60->p, 10u * 16u + 8u), _ld(_b60->p, 10u * 16u + 12u)};
            v703 = v702.x;
            v704 = v702.y;
            v705 = v702.z;
            constant _Buf *_b61 = _BUF(v613);
            _U4 v707 = _U4{_ld(_b61->p, 11u * 16u), _ld(_b61->p, 11u * 16u + 4u), _ld(_b61->p, 11u * 16u + 8u), _ld(_b61->p, 11u * 16u + 12u)};
            v708 = v707.x;
            v709 = v707.y;
            v710 = v707.z;
            constant _Buf *_b62 = _BUF(v613);
            _U4 v712 = _U4{_ld(_b62->p, 12u * 16u), _ld(_b62->p, 12u * 16u + 4u), _ld(_b62->p, 12u * 16u + 8u), _ld(_b62->p, 12u * 16u + 12u)};
            v713 = v712.x;
            v714 = v712.y;
            v715 = v712.z;
            float v718 = fma(v580, v650, v666);
            float v721 = (v548 * v658);
            bool v722 = (v548 == 0.0f);
            bool v723 = (v658 == 0.0f);
            bool v724 = (v722 || v723);
            float v725 = (v724 ? 0.0f : v721);
            float v727 = as_type<float>(v631);
            float v728 = fma(v725, v672, v727);
            float v730 = as_type<float>(v632);
            float v731 = fma(v725, v695, v730);
            float v733 = as_type<float>(v633);
            float v734 = fma(v725, v718, v733);
            v736 = (v653 != 0u);
            float v737 = as_type<float>(v617);
            float v738 = (v737 * v728);
            bool v739 = (v737 == 0.0f);
            bool v740 = (v728 == 0.0f);
            bool v741 = (v739 || v740);
            float v742 = (v741 ? 0.0f : v738);
            float v744 = as_type<float>(v618);
            float v745 = (v744 * v728);
            bool v746 = (v744 == 0.0f);
            bool v748 = (v746 || v740);
            float v749 = (v748 ? 0.0f : v745);
            float v751 = as_type<float>(v619);
            float v752 = (v751 * v728);
            bool v753 = (v751 == 0.0f);
            bool v755 = (v753 || v740);
            float v756 = (v755 ? 0.0f : v752);
            v758 = (v669 != 0u);
            float v759 = as_type<float>(v622);
            float v760 = fma(v759, v731, v742);
            float v762 = as_type<float>(v623);
            float v763 = fma(v762, v731, v749);
            float v765 = as_type<float>(v624);
            float v766 = fma(v765, v731, v756);
            float v768 = as_type<float>(v636);
            v769 = fma(v768, v734, v760);
            float v771 = as_type<float>(v637);
            v772 = fma(v771, v734, v763);
            float v774 = as_type<float>(v638);
            v775 = fma(v774, v734, v766);
            bool v777 = (v653 == 0u);
            float v778 = as_type<float>(v698);
            float v779 = as_type<float>(v675);
            float v780 = fma(v778, v769, v779);
            float v782 = as_type<float>(v699);
            float v783 = as_type<float>(v676);
            float v784 = fma(v782, v772, v783);
            float v786 = fabs(v780);
            float v787 = fabs(v784);
            float v788 = fmax(v786, v787);
            uint v789 = as_type<uint>(v786);
            uint v790 = as_type<uint>(v787);
            uint v791 = uint(v789 | v790);
            uint v792 = uint(v791 & 2147483647u);
            bool v793 = (v792 == 0u);
            uint v794 = uint(v789 & v790);
            float v795 = as_type<float>(v794);
            v796 = (v793 ? v795 : v788);
            v797 = as_type<uint>(v796);
            if (v777) {
                v838 = v797;
            } else {
                float v798 = as_type<float>(v677);
                float v800 = (v798 + -0.5f);
                float v802 = as_type<float>(v700);
                float v803 = fma(v802, v775, v800);
                float v806 = fabs(v803);
                float v807 = (-0.4f + v806);
                uint v808 = as_type<uint>(v807);
                float v810 = fmax(0.0f, v807);
                uint v814 = uint(v808 & 2147483647u);
                bool v815 = (v814 == 0u);
                float v818 = (v815 ? 0.0f : v810);
                float v821 = (5.0000005f * v818);
                bool v823 = (v818 == 0.0f);
                float v825 = (v823 ? 0.0f : v821);
                uint v826 = as_type<uint>(v825);
                float v827 = fmax(v825, v796);
                uint v830 = uint(v826 | v797);
                uint v831 = uint(v830 & 2147483647u);
                bool v832 = (v831 == 0u);
                uint v833 = uint(v826 & v797);
                float v834 = as_type<float>(v833);
                float v835 = (v832 ? v834 : v827);
                uint v836 = as_type<uint>(v835);
                v838 = v836;
            }
            float v839 = as_type<float>(v703);
            float v840 = as_type<float>(v680);
            float v841 = fma(v839, v769, v840);
            float v843 = as_type<float>(v704);
            float v844 = as_type<float>(v681);
            float v845 = fma(v843, v772, v844);
            float v847 = fabs(v841);
            float v848 = fabs(v845);
            float v849 = fmax(v847, v848);
            uint v850 = as_type<uint>(v847);
            uint v851 = as_type<uint>(v848);
            uint v852 = uint(v850 | v851);
            uint v853 = uint(v852 & 2147483647u);
            bool v854 = (v853 == 0u);
            uint v855 = uint(v850 & v851);
            float v856 = as_type<float>(v855);
            v857 = (v854 ? v856 : v849);
            v858 = as_type<uint>(v857);
            if (v736) {
                float v859 = as_type<float>(v682);
                float v861 = (v859 + -0.5f);
                float v863 = as_type<float>(v705);
                float v864 = fma(v863, v775, v861);
                float v867 = fabs(v864);
                float v868 = (-0.4f + v867);
                uint v869 = as_type<uint>(v868);
                float v871 = fmax(0.0f, v868);
                uint v875 = uint(v869 & 2147483647u);
                bool v876 = (v875 == 0u);
                float v879 = (v876 ? 0.0f : v871);
                float v882 = (5.0000005f * v879);
                bool v884 = (v879 == 0.0f);
                float v886 = (v884 ? 0.0f : v882);
                uint v887 = as_type<uint>(v886);
                float v888 = fmax(v886, v857);
                uint v891 = uint(v887 | v858);
                uint v892 = uint(v891 & 2147483647u);
                bool v893 = (v892 == 0u);
                uint v894 = uint(v887 & v858);
                float v895 = as_type<float>(v894);
                float v896 = (v893 ? v895 : v888);
                uint v897 = as_type<uint>(v896);
                v898 = v897;
            } else {
                v898 = v858;
            }
            float v901 = as_type<float>(v708);
            float v902 = as_type<float>(v685);
            float v903 = fma(v901, v769, v902);
            float v905 = as_type<float>(v709);
            float v906 = as_type<float>(v686);
            float v907 = fma(v905, v772, v906);
            float v909 = fabs(v903);
            float v910 = fabs(v907);
            float v911 = fmax(v909, v910);
            uint v912 = as_type<uint>(v909);
            uint v913 = as_type<uint>(v910);
            uint v914 = uint(v912 | v913);
            uint v915 = uint(v914 & 2147483647u);
            bool v916 = (v915 == 0u);
            uint v917 = uint(v912 & v913);
            float v918 = as_type<float>(v917);
            v919 = (v916 ? v918 : v911);
            v920 = as_type<uint>(v919);
            if (v736) {
                float v921 = as_type<float>(v687);
                float v923 = (v921 + -0.5f);
                float v925 = as_type<float>(v710);
                float v926 = fma(v925, v775, v923);
                float v929 = fabs(v926);
                float v930 = (-0.4f + v929);
                uint v931 = as_type<uint>(v930);
                float v933 = fmax(0.0f, v930);
                uint v937 = uint(v931 & 2147483647u);
                bool v938 = (v937 == 0u);
                float v941 = (v938 ? 0.0f : v933);
                float v944 = (5.0000005f * v941);
                bool v946 = (v941 == 0.0f);
                float v948 = (v946 ? 0.0f : v944);
                uint v949 = as_type<uint>(v948);
                float v950 = fmax(v948, v919);
                uint v953 = uint(v949 | v920);
                uint v954 = uint(v953 & 2147483647u);
                bool v955 = (v954 == 0u);
                uint v956 = uint(v949 & v920);
                float v957 = as_type<float>(v956);
                float v958 = (v955 ? v957 : v950);
                uint v959 = as_type<uint>(v958);
                v960 = v959;
            } else {
                v960 = v920;
            }
            float v961 = as_type<float>(v713);
            float v962 = as_type<float>(v690);
            float v963 = fma(v961, v769, v962);
            float v965 = as_type<float>(v714);
            float v966 = as_type<float>(v691);
            float v967 = fma(v965, v772, v966);
            float v969 = fabs(v963);
            float v970 = fabs(v967);
            float v971 = fmax(v969, v970);
            uint v972 = as_type<uint>(v969);
            uint v973 = as_type<uint>(v970);
            uint v974 = uint(v972 | v973);
            uint v975 = uint(v974 & 2147483647u);
            bool v976 = (v975 == 0u);
            uint v977 = uint(v972 & v973);
            float v978 = as_type<float>(v977);
            v979 = (v976 ? v978 : v971);
            v980 = as_type<uint>(v979);
            if (v736) {
                float v981 = as_type<float>(v692);
                float v983 = (v981 + -0.5f);
                float v985 = as_type<float>(v715);
                float v986 = fma(v985, v775, v983);
                float v989 = fabs(v986);
                float v990 = (-0.4f + v989);
                uint v991 = as_type<uint>(v990);
                float v993 = fmax(0.0f, v990);
                uint v997 = uint(v991 & 2147483647u);
                bool v998 = (v997 == 0u);
                float v1001 = (v998 ? 0.0f : v993);
                float v1004 = (5.0000005f * v1001);
                bool v1006 = (v1001 == 0.0f);
                float v1008 = (v1006 ? 0.0f : v1004);
                uint v1009 = as_type<uint>(v1008);
                float v1010 = fmax(v1008, v979);
                uint v1013 = uint(v1009 | v980);
                uint v1014 = uint(v1013 & 2147483647u);
                bool v1015 = (v1014 == 0u);
                uint v1016 = uint(v1009 & v980);
                float v1017 = as_type<float>(v1016);
                float v1018 = (v1015 ? v1017 : v1010);
                uint v1019 = as_type<uint>(v1018);
                v1021 = v1019;
            } else {
                v1021 = v980;
            }
            if (v758) {
                float v1023 = as_type<float>(v838);
                float v1024 = as_type<float>(v898);
                float v1025 = as_type<float>(v960);
                float v1026 = fmin(v1023, v1024);
                uint v1029 = uint(v838 | v898);
                uint v1030 = uint(v1029 & 2147483647u);
                bool v1031 = (v1030 == 0u);
                float v1033 = as_type<float>(v1029);
                float v1034 = (v1031 ? v1033 : v1026);
                float v1035 = fmin(v1034, v1025);
                uint v1036 = as_type<uint>(v1034);
                uint v1038 = uint(v1036 | v960);
                uint v1039 = uint(v1038 & 2147483647u);
                bool v1040 = (v1039 == 0u);
                float v1042 = as_type<float>(v1038);
                float v1043 = (v1040 ? v1042 : v1035);
                uint v1044 = as_type<uint>(v1043);
                float v1045 = as_type<float>(v670);
                uint v1046 = uint(int(v1045));
                float v1048 = fmin(1.0f, v1043);
                uint v1051 = uint(1065353216u | v1044);
                uint v1052 = uint(v1051 & 2147483647u);
                bool v1053 = (v1052 == 0u);
                float v1055 = as_type<float>(v1051);
                float v1056 = (v1053 ? v1055 : v1048);
                uint v1057 = as_type<uint>(v1056);
                uint v1058 = simd_broadcast_first(v1046);
                float v1059 = as_type<float>(v1021);
                float v1060 = fmin(v1056, v1059);
                uint v1063 = uint(v1057 | v1021);
                uint v1064 = uint(v1063 & 2147483647u);
                bool v1065 = (v1064 == 0u);
                float v1067 = as_type<float>(v1063);
                float v1068 = (v1065 ? v1067 : v1060);
                uint v1069 = as_type<uint>(v1068);
                bool v1070 = (v1058 == 3u);
                bool v1071 = (v538 && v1070);
                bool v1072 = (v482 && v1071);
                bool v1073 = (v479 && v1072);
                uint v1074 = (v1073 ? v1057 : v1069);
                float v1075 = as_type<float>(v1074);
                float v1078 = fma(v1075, 16.666668f, -6.0f);
                float v1079 = fmin(fmax(v1078, 0.0f), 1.0f);
                uint v1080 = as_type<uint>(v1079);
                v1082 = v1080;
            } else {
                v1082 = 1065353216u;
            }
            constant _Buf *_b63 = _BUF(v123);
            _U4 v1088 = _U4{_ld(_b63->p, 1532u), 0u, 0u, 0u};
            float v1089 = as_type<float>(v1088.x);
            uint v1090 = as_type<uint>(v1089);
            constant _Buf *_b64 = _BUF(v123);
            _U4 v1092 = _U4{_ld(_b64->p, 1536u), 0u, 0u, 0u};
            float v1093 = as_type<float>(v1092.x);
            uint v1094 = as_type<uint>(v1093);
            uint v1095 = uint(v1090 + v27);
            uint v1096 = uint(v1094 + v24);
            constant _Buf *_b65 = _BUF(v123);
            _U4 v1098 = _U4{_ld(_b65->p, 1520u), 0u, 0u, 0u};
            float v1099 = as_type<float>(v1098.x);
            uint v1100 = as_type<uint>(v1099);
            float v1101 = float(v1095);
            float v1103 = float(v1096);
            float v1106 = (0.33333334f * v1101);
            bool v1108 = (v1101 == 0.0f);
            float v1110 = (v1108 ? 0.0f : v1106);
            float v1113 = (0.33333334f * v1103);
            bool v1115 = (v1103 == 0.0f);
            float v1117 = (v1115 ? 0.0f : v1113);
            float v1119 = fract(v1110);
            bool v1120 = (v1119 >= 1.0f);
            float v1121 = (v1120 ? 0.99999994f : v1119);
            float v1123 = (-0.0f - v1110);
            bool v1124 = (v1110 >= v1123);
            bool v1125 = (v538 && v1124);
            bool v1126 = (v482 && v1125);
            bool v1127 = (v479 && v1126);
            float v1128 = (-0.0f - v1121);
            float v1129 = (v1127 ? v1121 : v1128);
            float v1131 = fract(v1117);
            bool v1132 = (v1131 >= 1.0f);
            float v1133 = (v1132 ? 0.99999994f : v1131);
            uint v1134 = as_type<uint>(v1133);
            float v1135 = (-0.0f - v1117);
            bool v1136 = (v1117 >= v1135);
            float v1138 = (3.0f * v1129);
            bool v1140 = (v1129 == 0.0f);
            float v1142 = (v1140 ? 0.0f : v1138);
            bool v1144 = (v538 && v1136);
            bool v1145 = (v482 && v1144);
            bool v1146 = (v479 && v1145);
            float v1147 = (-0.0f - v1133);
            float v1148 = (v1146 ? v1133 : v1147);
            float v1151 = fma(9.0f, v1148, v1142);
            uint v1153 = uint(int(v1151));
            uint v1154 = uint(v1100 + v1153);
            ulong v1156 = ulong(v1154);
            ulong v1157 = ulong(954437177ul * v1156);
            ulong v1158 = ulong(v1157 >> 32ul);
            uint v1159 = uint(v1158);
            uint v1161 = uint(v1159 >> 1u);
            uint v1163 = uint(v1161 << 3u);
            uint v1164 = uint(v1163 + v1161);
            uint v1165 = uint(v1154 - v1164);
            bool v1166 = (0u != v1165);
            uint v1168 = uint(v1165 << 2u);
            uint v1169 = uint(v1168 + 28u);
            uint v1170 = (v1166 ? v1169 : 1063675494u);
            uint v1171 = uint(28u & v1170);
            uint v1172 = (v1166 ? v1171 : 1063675494u);
            uint v1174 = uint(v1172 & 31u);
            uint v1175 = uint(407331666u >> v1174);
            uint v1181 = uint(v1175 & 15u);
            uint v1182 = (v1166 ? v1181 : 1063675494u);
            uint v1184 = uint(v1182 & 255u);
            float v1185 = float(v1184);
            uint v1186 = as_type<uint>(v1185);
            uint v1187 = (v1166 ? v1186 : 1063675494u);
            float v1189 = as_type<float>(v1187);
            float v1190 = (0.1f * v1189);
            bool v1192 = (v1189 == 0.0f);
            float v1194 = (v1192 ? 0.0f : v1190);
            uint v1195 = as_type<uint>(v1194);
            uint v1196 = (v1166 ? v1195 : 1063675494u);
            float v1197 = as_type<float>(v1082);
            float v1198 = as_type<float>(v1196);
            bool v1199 = (v1197 < v1198);
            bool v1200 = (v538 && v1199);
            bool v1201 = (v482 && v1200);
            bool v1202 = (v479 && v1201);
            uint v1203 = (v1202 ? v381 : v476);
            bool v1206 = (v1197 >= v1198);
            bool v1207 = (v538 && v1206);
            bool v1208 = (v482 && v1207);
            bool v1209 = (v479 && v1208);
            uint v1210 = (v1209 ? 4294967295u : 0u);
            v1211 = v1203;
            v1212 = v1210;
            v1215 = v1134;
            v1216 = v898;
        }
        v1217 = (4294967295u == v1212);
        _U4 v1218 = _U4{uint(ulong(simd_ballot(v1217))), 0u, 0u, 0u};
        uint v1219 = v1218.x;
        uint v1229 = uint(v1228 >> 5u);
        v1230 = uint(v1225 + v1229);
        atomic_store_explicit(&_l0[v1230], v1219, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v1234 = uint(v1225 + 1u);
        uint v1237 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
        uint v1238 = atomic_load_explicit(&_l0[v1234], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v1240 = popcount(v1237);
        uint v1241 = popcount(v1238);
        uint v1242 = uint(v1240 + v1241);
        bool v1243 = (v1242 != 0u);
        uint v1244 = (v1243 ? 1u : 0u);
        bool v1245 = (v1244 != 0u);
        bool v1246 = (v1244 == 0u);
        v1247 = (v1245 ? 1u : 0u);
        if (v1246) {
            v1287 = v1211;
            v1289 = v1247;
            v1290 = 1065353216u;
            v1291 = 0u;
            v1292 = v1215;
            v1293 = v1216;
        } else {
            uint v1248 = (v1217 ? v476 : 0u);
            float v1250 = as_type<float>(v1248);
            float v1251 = simd_min(v1250);
            uint v1252 = as_type<uint>(v1251);
            atomic_store_explicit(&_l0[v1230], v1252, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint v1261 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
            uint v1262 = atomic_load_explicit(&_l0[v1234], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float v1264 = as_type<float>(v1261);
            float v1265 = as_type<float>(v1262);
            float v1266 = fmin(v1264, v1265);
            uint v1267 = as_type<uint>(v1266);
            float v1270 = simd_max(v1250);
            uint v1271 = as_type<uint>(v1270);
            atomic_store_explicit(&_l0[v1230], v1271, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint v1280 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
            uint v1281 = atomic_load_explicit(&_l0[v1234], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float v1283 = as_type<float>(v1280);
            float v1284 = as_type<float>(v1281);
            float v1285 = fmax(v1283, v1284);
            uint v1286 = as_type<uint>(v1285);
            v1287 = v1211;
            v1289 = v1247;
            v1290 = v1267;
            v1291 = v1286;
            v1292 = v1215;
            v1293 = v1216;
        }
    }
    uint v1294 = uint(v1228 & 31u);
    uint v1295 = uint(1u << v1294);
    uint v1296 = uint(v1295 - 1u);
    bool v1297 = (v1228 >= 32u);
    uint v1298 = (v1297 ? 4294967295u : v1296);
    uint v1300 = popcount(v1298);
    bool v1302 = (4294967295u == v458);
    uint v1303 = simd_broadcast_first(v1289);
    _U4 v1304 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
    uint v1305 = v1304.x;
    uint v1307 = uint(v1228 >> 5u);
    v1308 = uint(v1225 + v1307);
    atomic_store_explicit(&_l0[v1308], v1305, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v1312 = uint(v1225 + 1u);
    uint v1315 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1316 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1318 = _fbl(v1315);
    uint v1319 = _fbl(v1316);
    uint v1320 = uint(v1319 + 32u);
    bool v1321 = (v1316 == 0u);
    uint v1322 = (v1321 ? v1319 : v1320);
    bool v1323 = (v1315 != 0u);
    uint v1324 = (v1323 ? v1318 : v1322);
    uint v1325 = uint(v1228 - 32u);
    bool v1326 = (v1228 < 32u);
    uint v1327 = (v1326 ? 0u : v1325);
    uint v1328 = uint(v1327 & 31u);
    uint v1329 = uint(1u << v1328);
    uint v1330 = uint(v1329 - 1u);
    bool v1331 = (v1327 >= 32u);
    uint v1332 = (v1331 ? 4294967295u : v1330);
    uint v1334 = popcount(v1332);
    uint v1335 = uint(v1334 + v1300);
    _U4 v1336 = _U4{uint(ulong(simd_ballot(v1302))), 0u, 0u, 0u};
    uint v1337 = v1336.x;
    atomic_store_explicit(&_l0[v1308], v1337, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1347 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1348 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1350 = popcount(v1347);
    uint v1351 = popcount(v1348);
    uint v1352 = uint(v1350 + v1351);
    bool v1353 = (v1352 != 0u);
    uint v1354 = (v1353 ? 1u : 0u);
    v1355 = (v1324 == v1335);
    bool v1356 = (v1354 != 0u);
    bool v1357 = (v1303 != 0u);
    uint v1359 = uint(v404 << 2u);
    v1360 = (v1355 ? v1359 : v1300);
    bool v1361 = (v1355 && v1356);
    uint v1362 = (v1361 ? 1u : 0u);
    uint v1363 = (v1355 ? v1362 : v1335);
    uint v1364 = (v1357 ? 2u : 0u);
    v1365 = (v1303 == 0u);
    uint v1366 = uint(v1364 | v1363);
    v1367 = (v1355 ? v1366 : v1335);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v1355) {
        uint v1370 = uint(v1360 >> 2u);
        atomic_store_explicit(&_l0[v1370], v1367, memory_order_relaxed);
    } else {
    }
    if (v1365) {
        v1385 = v404;
    } else {
        uint v1374 = uint(v404 << 3u);
        v1375 = (v1355 ? v1374 : v404);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v1355) {
            uint v1377 = uint(v1375 + 16u);
            uint v1378 = uint(v1377 >> 2u);
            atomic_store_explicit(&_l0[v1378], v1290, memory_order_relaxed);
            uint v1381 = uint(v1375 + 20u);
            uint v1382 = uint(v1381 >> 2u);
            atomic_store_explicit(&_l0[v1382], v1291, memory_order_relaxed);
        } else {
        }
        v1385 = v1375;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    v1387 = (0u == v30);
    v1388 = (v1387 ? 0u : v1385);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1391 = uint(v1388 >> 2u);
    uint v1393 = atomic_load_explicit(&_l0[v1391], memory_order_relaxed);
    v1394 = (v1387 ? v1393 : v30);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1396 = (v1387 != true);
    bool v1397 = (v468 ? v1396 : true);
    if (v1397) {
        v1416 = v1388;
    } else {
        uint v1398 = uint(2u & v1394);
        bool v1399 = (0u == v1398);
        if (v1399) {
            v1416 = 0u;
        } else {
            uint v1403 = atomic_load_explicit(&_l0[5u], memory_order_relaxed);
            float v1405 = as_type<float>(v1403);
            float v1406 = fmax(0.0f, v1405);
            uint v1410 = uint(v1403 & 2147483647u);
            bool v1411 = (v1410 == 0u);
            float v1414 = (v1411 ? 0.0f : v1406);
            uint v1415 = as_type<uint>(v1414);
            v1416 = v1415;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1418 = (v1387 ? 0u : v1291);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1420 = uint(v1418 + 4u);
    uint v1421 = uint(v1420 >> 2u);
    uint v1423 = atomic_load_explicit(&_l0[v1421], memory_order_relaxed);
    uint v1424 = (v1387 ? v1423 : 0u);
    uint v1425 = uint(v1418 + 8u);
    uint v1426 = uint(v1425 >> 2u);
    uint v1428 = atomic_load_explicit(&_l0[v1426], memory_order_relaxed);
    uint v1429 = (v1387 ? v1428 : v1360);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1431 = uint(v1418 + 12u);
    uint v1432 = uint(v1431 >> 2u);
    uint v1434 = atomic_load_explicit(&_l0[v1432], memory_order_relaxed);
    uint v1435 = (v1387 ? v1434 : v1289);
    uint v1436 = uint(v1418 + 28u);
    uint v1437 = uint(v1436 >> 2u);
    uint v1439 = atomic_load_explicit(&_l0[v1437], memory_order_relaxed);
    uint v1440 = (v1387 ? v1439 : v1290);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1442 = uint(v1418 + 36u);
    uint v1443 = uint(v1442 >> 2u);
    uint v1445 = atomic_load_explicit(&_l0[v1443], memory_order_relaxed);
    uint v1446 = (v1387 ? v1445 : v1291);
    uint v1447 = uint(v1418 + 44u);
    uint v1448 = uint(v1447 >> 2u);
    uint v1450 = atomic_load_explicit(&_l0[v1448], memory_order_relaxed);
    uint v1451 = (v1387 ? v1450 : v1292);
    uint v1452 = uint(2u & v1424);
    uint v1453 = (v1387 ? v1452 : v1293);
    float v1454 = as_type<float>(v1416);
    float v1455 = as_type<float>(v1440);
    float v1456 = fmax(v1454, v1455);
    uint v1459 = uint(v1416 | v1440);
    uint v1460 = uint(v1459 & 2147483647u);
    bool v1461 = (v1460 == 0u);
    uint v1462 = uint(v1416 & v1440);
    float v1463 = as_type<float>(v1462);
    float v1464 = (v1461 ? v1463 : v1456);
    uint v1465 = as_type<uint>(v1464);
    uint v1466 = (v1387 ? v1465 : v1290);
    uint v1467 = simd_broadcast_first(v1424);
    _U4 v1468 = _U4{uint(ulong(simd_ballot(v1387))), 0u, 0u, 0u};
    uint v1469 = v1468.x;
    uint v1470 = v1468.y;
    uint v1471 = _fbl(v1469);
    uint v1472 = _fbl(v1470);
    uint v1473 = uint(v1472 + 32u);
    bool v1474 = (v1469 != 0u);
    bool v1475 = (v1470 != 0u);
    bool v1476 = (v1474 || v1475);
    uint v1477 = (v1474 ? v1471 : v1473);
    uint v1478 = _lane;
    uint v1479 = (v1476 ? v1477 : v1478);
    uint v1480 = simd_shuffle(v1424, ushort(v1479));
    uint v1481 = (v1476 ? v1480 : v1467);
    uint v1482 = uint(v1476);
    atomic_store_explicit(&_l0[v1308], v1482, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1491 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1492 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v1308], v1481, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1502 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1503 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1505 = (v1491 != 0u);
    bool v1506 = (v1492 != 0u);
    uint v1507 = (v1506 ? v1503 : v1502);
    uint v1508 = (v1505 ? v1502 : v1507);
    bool v1509 = (0u == v1453);
    uint v1510 = uint(2u & v1429);
    uint v1511 = (v1387 ? v1510 : v1293);
    bool v1512 = (v1387 && v1509);
    bool v1513 = (v468 ? v1512 : true);
    uint v1514 = (v1513 ? v1416 : v1466);
    uint v1515 = (v1387 ? v1514 : v1416);
    bool v1516 = (0u == v1511);
    float v1517 = as_type<float>(v1515);
    float v1518 = as_type<float>(v1446);
    float v1519 = fmax(v1517, v1518);
    uint v1522 = uint(v1515 | v1446);
    uint v1523 = uint(v1522 & 2147483647u);
    bool v1524 = (v1523 == 0u);
    uint v1525 = uint(v1515 & v1446);
    float v1526 = as_type<float>(v1525);
    float v1527 = (v1524 ? v1526 : v1519);
    uint v1528 = as_type<uint>(v1527);
    uint v1529 = (v1387 ? v1528 : v1290);
    uint v1530 = uint(2u & v1435);
    uint v1531 = (v1387 ? v1530 : v1291);
    bool v1532 = (v1387 && v1516);
    bool v1533 = (v468 ? v1532 : true);
    uint v1534 = (v1533 ? v1515 : v1529);
    uint v1535 = (v1387 ? v1534 : v1416);
    bool v1536 = (0u == v1531);
    float v1537 = as_type<float>(v1535);
    float v1538 = as_type<float>(v1451);
    float v1539 = fmax(v1537, v1538);
    uint v1542 = uint(v1535 | v1451);
    uint v1543 = uint(v1542 & 2147483647u);
    bool v1544 = (v1543 == 0u);
    uint v1545 = uint(v1535 & v1451);
    float v1546 = as_type<float>(v1545);
    float v1547 = (v1544 ? v1546 : v1539);
    uint v1548 = as_type<uint>(v1547);
    uint v1549 = (v1387 ? v1548 : v1290);
    uint v1550 = simd_broadcast_first(v1394);
    _U4 v1551 = _U4{uint(ulong(simd_ballot(v1387))), 0u, 0u, 0u};
    uint v1552 = v1551.x;
    uint v1553 = v1551.y;
    uint v1554 = _fbl(v1552);
    uint v1555 = _fbl(v1553);
    uint v1556 = uint(v1555 + 32u);
    bool v1557 = (v1552 != 0u);
    bool v1558 = (v1553 != 0u);
    bool v1559 = (v1557 || v1558);
    uint v1560 = (v1557 ? v1554 : v1556);
    uint v1561 = _lane;
    uint v1562 = (v1559 ? v1560 : v1561);
    uint v1563 = simd_shuffle(v1394, ushort(v1562));
    uint v1564 = (v1559 ? v1563 : v1550);
    uint v1565 = uint(v1559);
    atomic_store_explicit(&_l0[v1308], v1565, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1574 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1575 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v1308], v1564, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1585 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1586 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1588 = (v1574 != 0u);
    bool v1589 = (v1575 != 0u);
    uint v1590 = (v1589 ? v1586 : v1585);
    uint v1591 = (v1588 ? v1585 : v1590);
    uint v1592 = simd_broadcast_first(v1429);
    _U4 v1593 = _U4{uint(ulong(simd_ballot(v1387))), 0u, 0u, 0u};
    uint v1594 = v1593.x;
    uint v1595 = v1593.y;
    uint v1596 = _fbl(v1594);
    uint v1597 = _fbl(v1595);
    uint v1598 = uint(v1597 + 32u);
    bool v1599 = (v1594 != 0u);
    bool v1600 = (v1595 != 0u);
    bool v1601 = (v1599 || v1600);
    uint v1602 = (v1599 ? v1596 : v1598);
    uint v1603 = _lane;
    uint v1604 = (v1601 ? v1602 : v1603);
    uint v1605 = simd_shuffle(v1429, ushort(v1604));
    uint v1606 = (v1601 ? v1605 : v1592);
    uint v1607 = uint(v1601);
    atomic_store_explicit(&_l0[v1308], v1607, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1616 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1617 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v1308], v1606, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1627 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1628 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1630 = (v1616 != 0u);
    bool v1631 = (v1617 != 0u);
    uint v1632 = (v1631 ? v1628 : v1627);
    uint v1633 = (v1630 ? v1627 : v1632);
    bool v1634 = (v1387 && v1536);
    bool v1635 = (v468 ? v1634 : true);
    uint v1636 = (v1635 ? v1535 : v1549);
    uint v1637 = (v1387 ? v1636 : v1416);
    uint v1638 = uint(v1508 | v1591);
    uint v1640 = simd_broadcast_first(v1435);
    _U4 v1641 = _U4{uint(ulong(simd_ballot(v1387))), 0u, 0u, 0u};
    uint v1642 = v1641.x;
    uint v1643 = v1641.y;
    uint v1644 = _fbl(v1642);
    uint v1645 = _fbl(v1643);
    uint v1646 = uint(v1645 + 32u);
    bool v1647 = (v1642 != 0u);
    bool v1648 = (v1643 != 0u);
    bool v1649 = (v1647 || v1648);
    uint v1650 = (v1647 ? v1644 : v1646);
    uint v1651 = _lane;
    uint v1652 = (v1649 ? v1650 : v1651);
    uint v1653 = simd_shuffle(v1435, ushort(v1652));
    uint v1654 = (v1649 ? v1653 : v1640);
    uint v1655 = uint(v1649);
    atomic_store_explicit(&_l0[v1308], v1655, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1664 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1665 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v1308], v1654, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1675 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1676 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1678 = (v1664 != 0u);
    bool v1679 = (v1665 != 0u);
    uint v1680 = (v1679 ? v1676 : v1675);
    uint v1681 = (v1678 ? v1675 : v1680);
    float v1683 = as_type<float>(v1637);
    float v1684 = (65535.0f * v1683);
    bool v1686 = (v1683 == 0.0f);
    float v1688 = (v1686 ? 0.0f : v1684);
    uint v1689 = as_type<uint>(v1688);
    uint v1690 = (v1387 ? v1689 : v1416);
    uint v1691 = uint(v1638 | v1633);
    uint v1693 = uint(v1691 | v1681);
    float v1695 = as_type<float>(v1690);
    float v1696 = ceil(v1695);
    uint v1697 = as_type<uint>(v1696);
    uint v1698 = (v1387 ? v1697 : v30);
    uint v1700 = uint(v1693 << 16u);
    float v1702 = as_type<float>(v1698);
    uint v1703 = uint(v1702);
    uint v1704 = (v1387 ? v1703 : v30);
    uint v1705 = simd_broadcast_first(v1704);
    _U4 v1706 = _U4{uint(ulong(simd_ballot(v1387))), 0u, 0u, 0u};
    uint v1707 = v1706.x;
    uint v1708 = v1706.y;
    uint v1709 = _fbl(v1707);
    uint v1710 = _fbl(v1708);
    uint v1711 = uint(v1710 + 32u);
    bool v1712 = (v1707 != 0u);
    bool v1713 = (v1708 != 0u);
    bool v1714 = (v1712 || v1713);
    uint v1715 = (v1712 ? v1709 : v1711);
    uint v1716 = _lane;
    uint v1717 = (v1714 ? v1715 : v1716);
    uint v1718 = simd_shuffle(v1704, ushort(v1717));
    uint v1719 = (v1714 ? v1718 : v1705);
    uint v1720 = uint(v1714);
    atomic_store_explicit(&_l0[v1308], v1720, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1729 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1730 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&_l0[v1308], v1719, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v1740 = atomic_load_explicit(&_l0[v1225], memory_order_relaxed);
    uint v1741 = atomic_load_explicit(&_l0[v1312], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool v1743 = (v1729 != 0u);
    bool v1744 = (v1730 != 0u);
    uint v1745 = (v1744 ? v1741 : v1740);
    uint v1746 = (v1743 ? v1740 : v1745);
    uint v1747 = uint(v1746 & 65535u);
    v1749 = uint(v1747 | v1700);
    v1751 = (v1387 ? v1749 : 0u);
    uint v1752 = uint(v84 + 1920u);
    v1753 = uint(v1752 >> 5u);
    uint v1758 = uint(v38 * v1);
    uint v1760 = uint(v37 << 1u);
    uint v1762 = uint(v1758 + v0);
    uint v1763 = (v1387 ? v1749 : v1360);
    uint v1764 = uint(v1762 + v1760);
    uint v1765 = (v1387 ? v1749 : v1289);
    uint v1766 = (v1387 ? v1749 : v1290);
    v1767 = (v1387 ? v1764 : v30);
    v1768 = as_type<float>(v1751);
    v1769 = as_type<float>(v1763);
    v1770 = as_type<float>(v1765);
    v1771 = as_type<float>(v1766);
    if (v1387) {
        _TEX(_Tbfw, v1753).write(float4(v1768, v1769, v1770, v1771), uint(v1767));
    } else {
    }
    float v1773 = as_type<float>(v1287);
    _TEX(_T2fw, v41).write(float4(v1773, v1773, v1773, v1773), uint2(v27, v24));
    return;
}
