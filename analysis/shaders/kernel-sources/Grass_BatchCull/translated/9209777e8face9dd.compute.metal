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
    device uchar *sv255;
};
[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint _jmp = 0u;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
    uint v4;
    uint v5;
    uint v6;
    uint v7;
    uint v8;
    uint v9;
    uint v10;
    uint v11;
    uint v12;
    uint v13;
    uint v14;
    uint v15;
    uint v16;
    uint v17;
    uint v18;
    uint v19;
    uint v20;
    uint v21;
    uint v22;
    uint v23;
    uint v24;
    uint v25;
    uint v26;
    uint v27;
    uint v28;
    uint v29;
    uint v30;
    uint v31;
    uint v32;
    uint v33;
    uint v34;
    uint v35;
    uint v36;
    uint v37;
    uint v38;
    uint v39;
    uint v45;
    uint v57;
    uint v59;
    uint v77;
    uint v87;
    uint v88;
    uint v98;
    uint v102;
    uint v106;
    uint v107;
    float v115;
    uint v118;
    uint v129;
    uint v151;
    uint v158;
    float v164;
    uint v165;
    float v168;
    uint v169;
    float v172;
    float v176;
    float v183;
    uint v184;
    float v187;
    uint v188;
    float v191;
    uint v244;
    uint v261;
    uint v262;
    uint v263;
    uint v265;
    float v277;
    float v281;
    float v285;
    uint v290;
    uint v330;
    float v378;
    float v384;
    float v388;
    float v392;
    uint v642;
    uint v649;
    uint v666;
    uint v667;
    uint v668;
    uint v669;
    uint v670;
    uint v671;
    uint v672;
    uint v673;
    uint v674;
    uint v675;
    uint v676;
    uint v677;
    uint v678;
    uint v679;
    uint v680;
    uint v681;
    uint v682;
    float v708;
    float v712;
    float v716;
    float v733;
    bool v736;
    float v738;
    bool v741;
    float v766;
    uint v769;
    uint v770;
    uint v816;
    uint v817;
    uint v819;
    float v826;
    uint v836;
    float v838;
    uint v839;
    uint v842;
    uint v848;
    uint v852;
    uint v933;
    uint v939;
    uint v946;
    uint v948;
    float v957;
    uint v958;
    bool v982;
    float v986;
    uint v987;
    float v1056;
    float v1062;
    float v1063;
    bool v1093;
    float v1117;
    float v1120;
    float v1121;
    float v1124;
    float v1127;
    bool v1130;
    float v1141;
    float v1144;
    uint v1154;
    uint v1155;
    uint v1156;
    uint v1157;
    uint v1159;
    uint v1160;
    uint v1161;
    uint v1162;
    uint v1164;
    uint v1165;
    uint v1167;
    uint v1169;
    uint v1170;
    uint v1172;
    float v1187;
    uint v1189;
    uint v1240;
    uint v1495;
    uint v1496;
    uint v1497;
    uint v1498;
    uint v1499;
    uint v1510;
    uint v1511;
    uint v1512;
    uint v1513;
    uint v1514;
    uint v1515;
    uint v1525;
    uint v1534;
    uint v1535;
    uint v1536;
    bool v1540;
    float v1548;
    float v1552;
    float v1556;
    float v1560;
    float v1586;
    uint v1595;
    float v1614;
    bool v1696;
    float v1701;
    uint v1705;
    uint v1728;
    float v1739;
    float v1743;
    float v1747;
    float v1751;
    bool v1753;
    bool v1754;
    float v1764;
    float v1768;
    float v1772;
    bool v1789;
    float v1856;
    float v1859;
    float v1862;
    bool v1927;
    float v1934;
    bool v1949;
    float v2085;
    float v2096;
    float v2111;
    uint v2255;
    uint v2265;
    uint v2275;
    uint v2294;
    float v2303;
    uint v2305;
    uint v2306;
    uint v2381;
    uint v2385;
    uint v2397;
    uint v2401;
    uint v2402;
    uint v2460;
    uint v2464;
    uint v2467;
    uint v2470;
    uint v2480;
    bool v2489;
    bool v2492;
    uint v2504;
    bool v2505;
    uint v2842;
    uint v3215;
    uint v3247;
    uint v3248;
    bool v3266;
    uint v3275;
    bool v3279;
    bool v3282;
    bool v3283;
    float v3303;
    uint v3308;
    bool v3317;
    float v3334;
    float v3342;
    float v3350;
    uint v3352;
    uint v3353;
    uint v3463;
    uint v3467;
    uint v3472;
    uint v3473;
    uint v3589;
    uint v3593;
    float v3599;
    bool v3600;
    bool v3603;
    bool v3606;
    float v3612;
    bool v3617;
    float v3619;
    float v3626;
    uint v3627;
    uint v3634;
    uint v3638;
    uint v3642;
    bool v3645;
    float v3653;
    float v3657;
    float v3661;
    float v3670;
    float v3674;
    float v3682;
    float v3686;
    float v3694;
    float v3698;
    float v3709;
    float v3710;
    float v3719;
    float v3720;
    float v3722;
    float v3725;
    float v3726;
    bool v3731;
    float v3735;
    uint v3736;
    float v3737;
    bool v3742;
    float v3753;
    uint v3754;
    float v3756;
    bool v3815;
    float v3859;
    float v3880;
    float v3884;
    float v3888;
    float v3892;
    float v3896;
    float v3900;
    float v3904;
    float v3908;
    float v3912;
    float v3916;
    float v3920;
    uint v3921;
    float v3924;
    float v3928;
    float v3932;
    float v3936;
    float v3940;
    float v3943;
    uint v3944;
    float v3946;
    uint v3947;
    float v3952;
    bool v3958;
    float v3966;
    bool v3972;
    float v3973;
    bool v3975;
    uint v3977;
    bool v3988;
    uint v4027;
    uint v4042;
    float v4046;
    float v4053;
    float v4060;
    uint v4177;
    uint v4178;
    uint v4179;
    uint v4180;
    uint v4181;
    uint v4182;
    uint v4183;
    uint v4185;
    uint v4186;
    uint v4191;
    uint v4192;
    uint v4193;
    uint v4194;
    uint v4195;
    uint v4196;
    uint v4197;
    uint v4198;
    uint v4200;
    uint v4201;
    uint v4203;
    bool v4206;
    float v4213;
    bool v4227;
    uint v4279;
    float v4285;
    float v4292;
    float v4299;
    uint v4417;
    uint v4420;
    uint v4421;
    uint v4422;
    uint v4424;
    uint v4435;
    uint v4436;
    uint v4437;
    uint v4439;
    uint v4440;
    uint v4441;
    float v4462;
    float v4463;
    float v4466;
    float v4467;
    float v4470;
    float v4471;
    float v4474;
    float v4475;
    float v4478;
    float v4481;
    float v4482;
    float v4484;
    bool v4486;
    bool v4487;
    uint v4489;
    uint v4492;
    uint v4496;
    uint v4497;
    bool v4508;
    bool v4509;
    bool v4510;
    uint v4515;
    float v4523;
    float v4530;
    bool v4533;
    uint v4537;
    uint v4541;
    uint v4544;
    uint v4553;
    uint v4554;
    uint v4600;
    float v4627;
    float v4639;
    float v4649;
    float v4659;
    float v4661;
    float v4663;
    uint v4793;
    uint v4794;
    uint v4795;
    uint v4801;
    uint v4911;
    uint v5180;
    uint v5181;
    uint v5193;
    uint v5194;
    uint v5214;
    bool v5224;
    float v5231;
    float v5240;
    float v5244;
    float v5248;
    float v5252;
    float v5256;
    float v5260;
    float v5264;
    float v5268;
    float v5276;
    uint v5282;
    float v5288;
    bool v5294;
    float v5317;
    float v5321;
    float v5401;
    float v5404;
    float v5407;
    float v5413;
    bool v5415;
    uint v5416;
    uint v5417;
    uint v5418;
    uint v5419;
    uint v5420;
    uint v5421;
    uint v5422;
    uint v5423;
    uint v5424;
    uint v5425;
    uint v5429;
    bool v5467;
    bool v5468;
    bool v5472;
    bool v5473;
    uint v5475;
    uint v5478;
    uint v5480;
    uint v5482;
    bool v5484;
    uint v5488;
    uint v5489;
    uint v5490;
    uint v5525;
    uint v5526;
    uint v5527;
    uint v5534;
    uint v5535;
    uint v5536;
    uint v5537;
    uint v5538;
    uint v5542;
    uint v5543;
    uint v5564;
    uint v5565;
    uint v5566;
    uint v5601;
    uint v5602;
    uint v5613;
    uint v5617;
    uint v5619;
    uint v5660;
    uint v5662;
    uint v5668;
    uint v5669;
    uint v5677;
    uint v5678;
    uint v5682;
    uint v5684;
    uint v5725;
    uint v5727;
    uint v5733;
    uint v5734;
    uint v5743;
    uint v5744;
    uint v5748;
    uint v5750;
    uint v5791;
    uint v5793;
    uint v5799;
    uint v5800;
    uint v5809;
    uint v5810;
    uint v5814;
    uint v5816;
    uint v5856;
    uint v5858;
    uint v5864;
    uint v5865;
    uint v5866;
    uint v5867;
    uint v5868;
    uint v5883;
    uint v5884;
    uint v5885;
    uint v5886;
    uint v5914;
    uint v5915;
    uint v5916;
    uint v5917;
    uint v5919;
    bool v5920;
    bool v5922;
    bool v5925;
    float v5937;
    float v5941;
    uint v5942;
    float v5945;
    uint v5946;
    uint v5950;
    uint v5969;
    uint v5981;
    bool v5987;
    uint v5988;
    uint v5998;
    float v5999;
    uint v6000;
    bool v6002;
    float v6006;
    uint v6007;
    float v6015;
    uint v6016;
    uint v6047;
    uint v6048;
    uint v6049;
    uint v6050;
    uint v6051;
    uint v6055;
    uint v6056;
    uint v6057;
    uint v6059;
    uint v6064;
    uint v6072;
    uint v6077;
    uint v6078;
    bool v6079;
    uint v6082;
    uint v6083;
    float v6088;
    bool v6090;
    uint v6133;
    uint v6155;
    uint v6156;
    uint v6160;
    uint v6161;
    uint v6183;
    uint v6197;
    float v6199;
    uint v6230;
    uint v6231;
    bool v6234;
    bool v6235;
    uint v6249;
    uint v6254;
    uint v6259;
    uint v6263;
    uint v6267;
    uint v6281;
    uint v6285;
    uint v6289;
    uint v6298;
    uint v6300;
    float v6318;
    uint v6323;
    uint v6324;
    uint v6325;
    float v6330;
    bool v6334;
    uint v6380;
    uint v6391;
    uint v6400;
    uint v6404;
    uint v6413;
    uint v6448;
    uint v6450;
    uint v6483;
    uint v6489;
    bool v6492;
    uint v6493;
    bool v6494;
    uint v6498;
    uint v6499;
    uint v6500;
    uint v6512;
    uint v6513;
    uint v6516;
    uint v6524;
    uint v6546;
    uint v6558;
    uint v6559;
    uint v6561;
    uint v6570;
    uint v6603;
    uint v6618;
    uint v6619;
    uint v6622;
    uint v6630;
    uint v6652;
    uint v6664;
    uint v6665;
    uint v6667;
    uint v6676;
    uint v6716;
    uint v6719;
    bool v6722;
    uint v6732;
    uint v6736;
    uint v6740;
    uint v6742;
    uint v6750;
    uint v6778;
    uint v6786;
    uint v6788;
    uint v6821;
    uint v6827;
    bool v6830;
    uint v6831;
    uint v6832;
    uint v6833;
    uint v6844;
    uint v6849;
    uint v6850;
    uint v6851;
    uint v6854;
    uint v6856;
    uint v6864;
    uint v6890;
    uint v6902;
    uint v6903;
    uint v6905;
    uint v6914;
    uint v6947;
    uint v6961;
    uint v6966;
    uint v6967;
    uint v6968;
    uint v6971;
    uint v6973;
    uint v6981;
    uint v7007;
    uint v7019;
    uint v7020;
    uint v7022;
    uint v7031;
    uint v7071;
    bool v7074;
    uint v7084;
    uint v7088;
    uint v7092;
    uint v7094;
    uint v7102;
    uint v7130;
    uint v7138;
    uint v7140;
    uint v7173;
    uint v7179;
    bool v7182;
    uint v7183;
    uint v7184;
    uint v7185;
    uint v7196;
    uint v7201;
    uint v7202;
    uint v7203;
    uint v7206;
    uint v7208;
    uint v7216;
    uint v7242;
    uint v7254;
    uint v7255;
    uint v7257;
    uint v7266;
    uint v7299;
    uint v7313;
    uint v7318;
    uint v7319;
    uint v7320;
    uint v7323;
    uint v7325;
    uint v7333;
    uint v7359;
    uint v7371;
    uint v7372;
    uint v7374;
    uint v7383;
    uint v7423;
    bool v7426;
    uint v7436;
    uint v7440;
    uint v7444;
    uint v7446;
    uint v7454;
    uint v7481;
    uint v7489;
    uint v7491;
    bool v7530;
    uint v7531;
    uint v7532;
    uint v7533;
    uint v7544;
    uint v7549;
    uint v7550;
    uint v7551;
    uint v7554;
    uint v7556;
    uint v7564;
    uint v7590;
    uint v7602;
    uint v7603;
    uint v7605;
    uint v7614;
    uint v7647;
    uint v7661;
    uint v7666;
    uint v7667;
    uint v7668;
    uint v7671;
    uint v7673;
    uint v7681;
    uint v7707;
    uint v7719;
    uint v7720;
    uint v7722;
    uint v7731;
    float v7785;
    bool v7789;
    uint v7837;
    uint v7847;
    uint v7851;
    uint v7855;
    uint v7857;
    uint v7865;
    uint v7893;
    uint v7901;
    uint v7903;
    uint v7936;
    uint v7942;
    bool v7945;
    uint v7946;
    uint v7947;
    uint v7950;
    uint v7960;
    uint v7965;
    uint v7966;
    uint v7967;
    uint v7970;
    uint v7972;
    uint v7980;
    uint v8006;
    uint v8018;
    uint v8019;
    uint v8021;
    uint v8024;
    uint v8063;
    uint v8077;
    uint v8082;
    uint v8083;
    uint v8084;
    uint v8087;
    uint v8089;
    uint v8097;
    uint v8123;
    uint v8135;
    uint v8136;
    uint v8138;
    uint v8141;
    uint v8183;
    uint v8187;
    uint v8190;
    uint v8191;
    uint v8194;
    bool v8195;
    uint v8205;
    uint v8209;
    uint v8213;
    uint v8215;
    uint v8223;
    uint v8251;
    uint v8259;
    uint v8261;
    uint v8294;
    uint v8300;
    bool v8303;
    uint v8304;
    uint v8305;
    uint v8308;
    uint v8318;
    uint v8323;
    uint v8324;
    uint v8325;
    uint v8328;
    uint v8330;
    uint v8338;
    uint v8364;
    uint v8376;
    uint v8377;
    uint v8379;
    uint v8382;
    uint v8421;
    uint v8435;
    uint v8440;
    uint v8441;
    uint v8442;
    uint v8445;
    uint v8447;
    uint v8455;
    uint v8481;
    uint v8493;
    uint v8494;
    uint v8496;
    uint v8499;
    uint v8541;
    uint v8545;
    uint v8548;
    bool v8549;
    uint v8559;
    uint v8563;
    uint v8567;
    uint v8569;
    uint v8577;
    uint v8604;
    uint v8612;
    uint v8614;
    bool v8653;
    uint v8654;
    uint v8655;
    uint v8658;
    uint v8668;
    uint v8673;
    uint v8674;
    uint v8675;
    uint v8678;
    uint v8680;
    uint v8688;
    uint v8714;
    uint v8726;
    uint v8727;
    uint v8729;
    uint v8738;
    uint v8771;
    uint v8785;
    uint v8790;
    uint v8791;
    uint v8792;
    uint v8795;
    uint v8797;
    uint v8805;
    uint v8831;
    uint v8843;
    uint v8844;
    uint v8846;
    uint v8855;
    do {
        uint v40 = _gid.x;
        uint v41 = _lid.x;
        _U4 v44 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
        v45 = v44.y;
        uint v47 = uint(v45 >> 5u);
        uint v54 = uint(v40 << 6u);
        uint v55 = uint(v54 + v41);
        v57 = v44.x;
        uint v58 = uint(v57 + 2752u);
        v59 = uint(v58 >> 5u);
        uint v65 = uint(v55 >> 6u);
        uint v67 = v44.z;
        uint v68 = uint(v67 + v55);
        uint v69 = simd_broadcast_first(v65);
        uint v71 = uint(v69 << 2u);
        constant _Buf *_b1 = _BUF(v47);
        _U4 v75 = _U4{_ldc(_b1->p, _b1->meta, v71), 0u, 0u, 0u};
        float v76 = as_type<float>(v75.x);
        v77 = as_type<uint>(v76);
        uint v78 = uint(v77 + 60u);
        constant _Buf *_b2 = _BUF(v59);
        _U4 v81 = _U4{_ldc(_b2->p, _b2->meta, v78), 0u, 0u, 0u};
        float v82 = as_type<float>(v81.x);
        uint v83 = as_type<uint>(v82);
        uint v84 = uint(v78 + 4u);
        constant _Buf *_b3 = _BUF(v59);
        _U4 v85 = _U4{_ldc(_b3->p, _b3->meta, v84), 0u, 0u, 0u};
        float v86 = as_type<float>(v85.x);
        v87 = as_type<uint>(v86);
        v88 = uint(v68 - v83);
        bool v89 = (v87 > v88);
        if (v89) {
            constant _Buf *_b4 = _BUF(v59);
            _U4 v96 = _U4{_ldc(_b4->p, _b4->meta, v77), 0u, 0u, 0u};
            float v97 = as_type<float>(v96.x);
            v98 = as_type<uint>(v97);
            uint v99 = uint(v77 + 4u);
            constant _Buf *_b5 = _BUF(v59);
            _U4 v100 = _U4{_ldc(_b5->p, _b5->meta, v99), 0u, 0u, 0u};
            float v101 = as_type<float>(v100.x);
            v102 = as_type<uint>(v101);
            uint v103 = uint(v77 + 8u);
            constant _Buf *_b6 = _BUF(v59);
            _U4 v104 = _U4{_ldc(_b6->p, _b6->meta, v103), 0u, 0u, 0u};
            float v105 = as_type<float>(v104.x);
            v106 = as_type<uint>(v105);
            v107 = uint(v77 + 12u);
            uint v111 = uint(v98 + 280u);
            constant _Buf *_b7 = _BUF(v59);
            _U4 v114 = _U4{_ldc(_b7->p, _b7->meta, v111), 0u, 0u, 0u};
            v115 = as_type<float>(v114.x);
            uint v117 = uint(v57 + 928u);
            v118 = uint(v117 >> 5u);
            uint v124 = uint(v77 + 40u);
            constant _Buf *_b8 = _BUF(v59);
            _U4 v127 = _U4{_ldc(_b8->p, _b8->meta, v124), 0u, 0u, 0u};
            float v128 = as_type<float>(v127.x);
            v129 = as_type<uint>(v128);
            uint v130 = uint(v77 + 56u);
            constant _Buf *_b9 = _BUF(v59);
            _U4 v133 = _U4{_ldc(_b9->p, _b9->meta, v130), 0u, 0u, 0u};
            float v134 = as_type<float>(v133.x);
            uint v135 = as_type<uint>(v134);
            uint v136 = uint(v135 * 48u);
            uint v137 = uint(v136 + 24u);
            uint v138 = uint(v57 + 2848u);
            uint v139 = uint(v138 >> 5u);
            uint v145 = uint(v136 | 8u);
            constant _Buf *_b10 = _BUF(v139);
            _U4 v149 = _U4{_ldc(_b10->p, _b10->meta, v137), 0u, 0u, 0u};
            float v150 = as_type<float>(v149.x);
            v151 = as_type<uint>(v150);
            constant _Buf *_b11 = _BUF(v139);
            _U4 v154 = _U4{_ldc(_b11->p, _b11->meta, v145), 0u, 0u, 0u};
            float v155 = as_type<float>(v154.x);
            uint v156 = as_type<uint>(v155);
            v158 = uint(v156 >> 16u);
            uint v160 = uint(v106 + 8u);
            constant _Buf *_b12 = _BUF(v59);
            _U4 v163 = _U4{_ldc(_b12->p, _b12->meta, v160), 0u, 0u, 0u};
            v164 = as_type<float>(v163.x);
            v165 = as_type<uint>(v164);
            uint v166 = uint(v160 + 4u);
            constant _Buf *_b13 = _BUF(v59);
            _U4 v167 = _U4{_ldc(_b13->p, _b13->meta, v166), 0u, 0u, 0u};
            v168 = as_type<float>(v167.x);
            v169 = as_type<uint>(v168);
            uint v170 = uint(v160 + 8u);
            constant _Buf *_b14 = _BUF(v59);
            _U4 v171 = _U4{_ldc(_b14->p, _b14->meta, v170), 0u, 0u, 0u};
            v172 = as_type<float>(v171.x);
            uint v174 = uint(v160 + 12u);
            constant _Buf *_b15 = _BUF(v59);
            _U4 v175 = _U4{_ldc(_b15->p, _b15->meta, v174), 0u, 0u, 0u};
            v176 = as_type<float>(v175.x);
            uint v178 = uint(v106 + 24u);
            bool v179 = (v129 == 0u);
            constant _Buf *_b16 = _BUF(v59);
            _U4 v182 = _U4{_ldc(_b16->p, _b16->meta, v178), 0u, 0u, 0u};
            v183 = as_type<float>(v182.x);
            v184 = as_type<uint>(v183);
            uint v185 = uint(v178 + 4u);
            constant _Buf *_b17 = _BUF(v59);
            _U4 v186 = _U4{_ldc(_b17->p, _b17->meta, v185), 0u, 0u, 0u};
            v187 = as_type<float>(v186.x);
            v188 = as_type<uint>(v187);
            uint v189 = uint(v178 + 8u);
            constant _Buf *_b18 = _BUF(v59);
            _U4 v190 = _U4{_ldc(_b18->p, _b18->meta, v189), 0u, 0u, 0u};
            v191 = as_type<float>(v190.x);
            if (v179) {
                uint v235 = uint(v77 + 44u);
                constant _Buf *_b19 = _BUF(v59);
                _U4 v242 = _U4{_ldc(_b19->p, _b19->meta, v235), 0u, 0u, 0u};
                float v243 = as_type<float>(v242.x);
                v244 = as_type<uint>(v243);
                bool v245 = (v244 == 4294967295u);
                if (v245) {
                    v261 = 0u;
                    v262 = 0u;
                    v263 = 0u;
                } else {
                    uint v247 = uint(v88 << 4u);
                    uint v248 = uint(v247 + v244);
                    constant _Buf *_b20 = _BUF(v59);
                    _U4 v254 = _U4{_ldc(_b20->p, _b20->meta, v248), _ldc(_b20->p, _b20->meta, v248 + 4u), _ldc(_b20->p, _b20->meta, v248 + 8u), 0u};
                    float v255 = as_type<float>(v254.x);
                    uint v256 = as_type<uint>(v255);
                    float v257 = as_type<float>(v254.y);
                    uint v258 = as_type<uint>(v257);
                    float v259 = as_type<float>(v254.z);
                    uint v260 = as_type<uint>(v259);
                    v261 = v256;
                    v262 = v258;
                    v263 = v260;
                }
            } else {
                uint v198 = uint(v129 << 5u);
                uint v202 = uint(v198 >> 5u);
                uint v210 = min(v202, 2097151u);
                uint v211 = uint(v210 << 2u);
                _U4 v214 = _U4{_ld(_ab.sv255, v211), 0u, 0u, 0u};
                float v215 = as_type<float>(v214.x);
                uint v216 = as_type<uint>(v215);
                uint v217 = uint(v216 & 1073741823u);
                uint v218 = uint(v88 * v217);
                constant _Buf *_b21 = _BUF(v202);
                _U4 v220 = _U4{_ldc(_b21->p, _b21->meta, v218), 0u, 0u, 0u};
                float v221 = as_type<float>(v220.x);
                uint v222 = as_type<uint>(v221);
                uint v225 = uint(v218 + 4u);
                constant _Buf *_b22 = _BUF(v202);
                _U4 v226 = _U4{_ldc(_b22->p, _b22->meta, v225), 0u, 0u, 0u};
                float v227 = as_type<float>(v226.x);
                uint v228 = as_type<uint>(v227);
                uint v231 = uint(v218 + 8u);
                constant _Buf *_b23 = _BUF(v202);
                _U4 v232 = _U4{_ldc(_b23->p, _b23->meta, v231), 0u, 0u, 0u};
                float v233 = as_type<float>(v232.x);
                uint v234 = as_type<uint>(v233);
                v261 = v222;
                v262 = v228;
                v263 = v234;
            }
            v265 = uint(v158 << 6u);
            uint v267 = uint(v98 + 264u);
            uint v268 = uint(v265 | 12u);
            constant _Buf *_b24 = _BUF(v59);
            _U4 v276 = _U4{_ldc(_b24->p, _b24->meta, v267), 0u, 0u, 0u};
            v277 = as_type<float>(v276.x);
            uint v279 = uint(v267 + 4u);
            constant _Buf *_b25 = _BUF(v59);
            _U4 v280 = _U4{_ldc(_b25->p, _b25->meta, v279), 0u, 0u, 0u};
            v281 = as_type<float>(v280.x);
            uint v283 = uint(v267 + 8u);
            constant _Buf *_b26 = _BUF(v59);
            _U4 v284 = _U4{_ldc(_b26->p, _b26->meta, v283), 0u, 0u, 0u};
            v285 = as_type<float>(v284.x);
            uint v287 = uint(v267 + 12u);
            constant _Buf *_b27 = _BUF(v59);
            _U4 v288 = _U4{_ldc(_b27->p, _b27->meta, v287), 0u, 0u, 0u};
            float v289 = as_type<float>(v288.x);
            v290 = as_type<uint>(v289);
            constant _Buf *_b28 = _BUF(v118);
            _U4 v297 = _U4{_ldc(_b28->p, _b28->meta, v265), 0u, 0u, 0u};
            float v298 = as_type<float>(v297.x);
            uint v300 = uint(v265 + 4u);
            constant _Buf *_b29 = _BUF(v118);
            _U4 v301 = _U4{_ldc(_b29->p, _b29->meta, v300), 0u, 0u, 0u};
            float v302 = as_type<float>(v301.x);
            uint v304 = uint(v265 + 8u);
            constant _Buf *_b30 = _BUF(v118);
            _U4 v305 = _U4{_ldc(_b30->p, _b30->meta, v304), 0u, 0u, 0u};
            float v306 = as_type<float>(v305.x);
            constant _Buf *_b31 = _BUF(v118);
            _U4 v314 = _U4{_ldc(_b31->p, _b31->meta, v268), 0u, 0u, 0u};
            float v315 = as_type<float>(v314.x);
            uint v317 = uint(v268 + 4u);
            constant _Buf *_b32 = _BUF(v118);
            _U4 v318 = _U4{_ldc(_b32->p, _b32->meta, v317), 0u, 0u, 0u};
            float v319 = as_type<float>(v318.x);
            uint v321 = uint(v268 + 8u);
            constant _Buf *_b33 = _BUF(v118);
            _U4 v322 = _U4{_ldc(_b33->p, _b33->meta, v321), 0u, 0u, 0u};
            float v323 = as_type<float>(v322.x);
            uint v329 = uint(v57 + 1920u);
            v330 = uint(v329 >> 5u);
            uint v337 = uint(v261 >> 16u);
            float v338 = float(v337);
            uint v340 = uint(v262 << 16u);
            uint v341 = uint(v340 >> 16u);
            float v342 = float(v341);
            uint v344 = uint(v261 << 16u);
            uint v345 = uint(v344 >> 16u);
            float v346 = float(v345);
            float v349 = (1.5259022e-5f * v338);
            bool v351 = (v338 == 0.0f);
            float v353 = (v351 ? 0.0f : v349);
            float v356 = (1.5259022e-5f * v342);
            bool v358 = (v342 == 0.0f);
            float v360 = (v358 ? 0.0f : v356);
            float v363 = (1.5259022e-5f * v346);
            bool v365 = (v346 == 0.0f);
            float v367 = (v365 ? 0.0f : v363);
            uint v369 = uint(v263 >> 24u);
            uint v370 = uint(v369 & 255u);
            float v371 = float(v370);
            float v374 = (0.003921569f * v371);
            bool v376 = (v371 == 0.0f);
            v378 = (v376 ? 0.0f : v374);
            uint v380 = uint(v290 & 8u);
            bool v381 = (v380 != 0u);
            v384 = fma(v360, v323, v306);
            v388 = fma(v353, v319, v302);
            v392 = fma(v367, v315, v298);
            if (v381) {
                v642 = 1065353216u;
            } else {
                uint v395 = uint(v265 + 40u);
                uint v396 = uint(v57 + 2528u);
                uint v397 = uint(v396 >> 5u);
                constant _Buf *_b34 = _BUF(v118);
                _U4 v409 = _U4{_ldc(_b34->p, _b34->meta, v395), 0u, 0u, 0u};
                float v410 = as_type<float>(v409.x);
                uint v412 = uint(v395 + 4u);
                constant _Buf *_b35 = _BUF(v118);
                _U4 v413 = _U4{_ldc(_b35->p, _b35->meta, v412), 0u, 0u, 0u};
                float v414 = as_type<float>(v413.x);
                float v417 = (v285 - v384);
                float v420 = (v410 * v392);
                bool v421 = (v410 == 0.0f);
                bool v422 = (v392 == 0.0f);
                bool v423 = (v421 || v422);
                float v424 = (v423 ? 0.0f : v420);
                float v427 = (v414 * v388);
                bool v428 = (v414 == 0.0f);
                bool v429 = (v388 == 0.0f);
                bool v430 = (v428 || v429);
                float v431 = (v430 ? 0.0f : v427);
                uint v433 = uint(v106 + 88u);
                constant _Buf *_b36 = _BUF(v59);
                _U4 v440 = _U4{_ldc(_b36->p, _b36->meta, v433), 0u, 0u, 0u};
                float v441 = as_type<float>(v440.x);
                uint v442 = as_type<uint>(v441);
                uint v443 = uint(v433 + 4u);
                constant _Buf *_b37 = _BUF(v59);
                _U4 v444 = _U4{_ldc(_b37->p, _b37->meta, v443), 0u, 0u, 0u};
                float v445 = as_type<float>(v444.x);
                float v448 = (0.15915494f * v424);
                bool v450 = (v424 == 0.0f);
                float v452 = (v450 ? 0.0f : v448);
                float v455 = (0.15915494f * v431);
                bool v457 = (v431 == 0.0f);
                float v459 = (v457 ? 0.0f : v455);
                constant _Buf *_b38 = _BUF(v397);
                _U4 v462 = _U4{_ldc(_b38->p, _b38->meta, 16u), 0u, 0u, 0u};
                float v463 = as_type<float>(v462.x);
                constant _Buf *_b39 = _BUF(v397);
                _U4 v466 = _U4{_ldc(_b39->p, _b39->meta, 20u), 0u, 0u, 0u};
                float v467 = as_type<float>(v466.x);
                uint v469 = uint(v98 + 880u);
                float v470 = trunc(v452);
                float v472 = trunc(v459);
                constant _Buf *_b40 = _BUF(v59);
                _U4 v476 = _U4{_ldc(_b40->p, _b40->meta, v469), 0u, 0u, 0u};
                float v477 = as_type<float>(v476.x);
                uint v478 = as_type<uint>(v477);
                float v480 = (-0.0f - v470);
                float v481 = fma(v424, 0.15915494f, v480);
                float v484 = (-0.0f - v472);
                float v485 = fma(v431, 0.15915494f, v484);
                float v487 = float(v88);
                float v490 = (v277 - v392);
                float v492 = rint(v481);
                float v493 = (v481 - v492);
                bool v494 = (v481 == 0.0f);
                float v495 = (v494 ? v481 : v493);
                float v496 = (v495 * 6.2831855f);
                float v497 = sin(v496);
                float v498 = fabs(v495);
                bool v499 = (v498 == 0.5f);
                float v500 = (v499 ? 0.0f : v497);
                float v502 = rint(v485);
                float v503 = (v485 - v502);
                bool v504 = (v485 == 0.0f);
                float v505 = (v504 ? v485 : v503);
                float v506 = (v505 * 6.2831855f);
                float v507 = sin(v506);
                float v508 = fabs(v505);
                bool v509 = (v508 == 0.5f);
                float v510 = (v509 ? 0.0f : v507);
                float v512 = (v500 + v487);
                float v515 = (v281 - v388);
                float v517 = (v512 + v510);
                float v519 = (v515 * v515);
                bool v520 = (v515 == 0.0f);
                float v523 = (v520 ? 0.0f : v519);
                float v526 = (0.15915494f * v517);
                bool v528 = (v517 == 0.0f);
                float v530 = (v528 ? 0.0f : v526);
                float v532 = fma(v490, v490, v523);
                float v536 = (v463 + 1.0f);
                float v538 = trunc(v530);
                float v540 = fma(v417, v417, v532);
                float v543 = (-0.0f - v538);
                float v544 = fma(v517, 0.15915494f, v543);
                float v548 = (-1e-7f + v445);
                uint v549 = as_type<uint>(v548);
                float v550 = sqrt(v540);
                float v553 = fmin(v441, v548);
                uint v556 = uint(v442 | v549);
                uint v557 = uint(v556 & 2147483647u);
                bool v558 = (v557 == 0u);
                float v560 = as_type<float>(v556);
                float v561 = (v558 ? v560 : v553);
                float v563 = rint(v544);
                float v564 = (v544 - v563);
                bool v565 = (v544 == 0.0f);
                float v566 = (v565 ? v544 : v564);
                float v567 = (v566 * 6.2831855f);
                float v568 = cos(v567);
                float v569 = fabs(v566);
                bool v570 = (v569 == 0.25f);
                float v571 = (v570 ? 0.0f : v568);
                float v574 = (v445 - v561);
                float v577 = (-0.0f - v574);
                float v578 = (v477 * v577);
                bool v579 = (v477 == 0.0f);
                bool v580 = (v577 == 0.0f);
                bool v581 = (v579 || v580);
                float v582 = (v581 ? 0.0f : v578);
                uint v583 = as_type<uint>(v582);
                float v585 = (v571 + 1.0f);
                float v586 = (v585 * 0.5f);
                float v588 = log2(v586);
                float v591 = (v467 * v588);
                bool v592 = (v467 == 0.0f);
                bool v593 = (v588 == 0.0f);
                bool v594 = (v592 || v593);
                float v595 = (v594 ? 0.0f : v591);
                bool v599 = (v477 > 0.0f);
                float v600 = exp2(v595);
                float v602 = (v536 - v600);
                uint v605 = (v599 ? v478 : v583);
                float v606 = (-0.0f - v602);
                float v608 = fma(v574, v606, v445);
                uint v609 = as_type<uint>(v608);
                float v611 = as_type<float>(v605);
                float v612 = fmax(1e-7f, v611);
                uint v615 = uint(869711765u | v605);
                uint v616 = uint(v615 & 2147483647u);
                bool v617 = (v616 == 0u);
                uint v618 = uint(869711765u & v605);
                float v619 = as_type<float>(v618);
                float v620 = (v617 ? v619 : v612);
                float v623 = fmax(0.0f, v608);
                uint v627 = uint(v609 & 2147483647u);
                bool v628 = (v627 == 0u);
                float v631 = (v628 ? 0.0f : v623);
                float v633 = (1.0f / v620);
                float v635 = (v550 - v631);
                float v637 = (-0.0f - v635);
                float v639 = fma(v637, v633, 1.0f);
                float v640 = fmin(fmax(v639, 0.0f), 1.0f);
                uint v641 = as_type<uint>(v640);
                v642 = v641;
            }
            uint v648 = uint(v265 + 28u);
            v649 = uint(v102 + 280u);
            constant _Buf *_b41 = _BUF(v118);
            _U4 v656 = _U4{_ldc(_b41->p, _b41->meta, v648), 0u, 0u, 0u};
            float v657 = as_type<float>(v656.x);
            uint v659 = uint(v648 + 4u);
            constant _Buf *_b42 = _BUF(v118);
            _U4 v660 = _U4{_ldc(_b42->p, _b42->meta, v659), 0u, 0u, 0u};
            float v661 = as_type<float>(v660.x);
            uint v664 = uint(v151 >> 16u);
            v666 = uint(v98 + 4u);
            v667 = uint(v664 * 912u);
            v668 = uint(v98 + 8u);
            v669 = uint(v98 + 284u);
            v670 = uint(v98 + 884u);
            v671 = uint(v98 + 924u);
            v672 = uint(v98 + 928u);
            v673 = uint(v98 + 940u);
            v674 = uint(v98 + 952u);
            v675 = uint(v98 + 968u);
            v676 = uint(v102 + 8u);
            v677 = uint(v102 + 264u);
            v678 = uint(v102 + 276u);
            v679 = uint(v102 + 288u);
            v680 = uint(v102 + 320u);
            v681 = uint(v102 + 324u);
            v682 = uint(v102 + 924u);
            float v685 = (v661 - v657);
            uint v687 = uint(v667 + 124u);
            constant _Buf *_b43 = _BUF(v330);
            _U4 v694 = _U4{_ldc(_b43->p, _b43->meta, v687), 0u, 0u, 0u};
            float v695 = as_type<float>(v694.x);
            uint v696 = as_type<uint>(v695);
            float v698 = fma(v378, v685, v657);
            uint v699 = as_type<uint>(v698);
            uint v700 = uint(v106 + 36u);
            constant _Buf *_b44 = _BUF(v59);
            _U4 v707 = _U4{_ldc(_b44->p, _b44->meta, v700), 0u, 0u, 0u};
            v708 = as_type<float>(v707.x);
            uint v710 = uint(v700 + 4u);
            constant _Buf *_b45 = _BUF(v59);
            _U4 v711 = _U4{_ldc(_b45->p, _b45->meta, v710), 0u, 0u, 0u};
            v712 = as_type<float>(v711.x);
            uint v714 = uint(v700 + 8u);
            constant _Buf *_b46 = _BUF(v59);
            _U4 v715 = _U4{_ldc(_b46->p, _b46->meta, v714), 0u, 0u, 0u};
            v716 = as_type<float>(v715.x);
            float v723 = fmax(0.0f, v698);
            uint v727 = uint(v699 & 2147483647u);
            bool v728 = (v727 == 0u);
            float v731 = (v728 ? 0.0f : v723);
            v733 = as_type<float>(v642);
            float v734 = (v731 * v733);
            bool v735 = (v731 == 0.0f);
            v736 = (v733 == 0.0f);
            bool v737 = (v735 || v736);
            v738 = (v737 ? 0.0f : v734);
            float v740 = (v738 * v738);
            v741 = (v738 == 0.0f);
            float v744 = (v741 ? 0.0f : v740);
            bool v746 = (v696 == 0u);
            float v748 = (v183 * v744);
            bool v749 = (v183 == 0.0f);
            bool v750 = (v744 == 0.0f);
            bool v751 = (v749 || v750);
            float v752 = (v751 ? 0.0f : v748);
            uint v753 = as_type<uint>(v752);
            float v755 = (v187 * v744);
            bool v756 = (v187 == 0.0f);
            bool v758 = (v756 || v750);
            float v759 = (v758 ? 0.0f : v755);
            uint v760 = as_type<uint>(v759);
            float v762 = (v191 * v744);
            bool v763 = (v191 == 0.0f);
            bool v765 = (v763 || v750);
            v766 = (v765 ? 0.0f : v762);
            v769 = (v746 ? v753 : v184);
            v770 = (v746 ? v760 : v188);
            if (v746) {
                float v796 = (v176 * v738);
                bool v797 = (v176 == 0.0f);
                bool v799 = (v797 || v741);
                float v800 = (v799 ? 0.0f : v796);
                uint v801 = as_type<uint>(v800);
                float v803 = (v164 * v738);
                bool v804 = (v164 == 0.0f);
                bool v806 = (v804 || v741);
                float v807 = (v806 ? 0.0f : v803);
                uint v808 = as_type<uint>(v807);
                float v810 = (v168 * v738);
                bool v811 = (v168 == 0.0f);
                bool v813 = (v811 || v741);
                float v814 = (v813 ? 0.0f : v810);
                uint v815 = as_type<uint>(v814);
                v816 = v801;
                v817 = v815;
                v819 = v808;
            } else {
                float v772 = (v716 - v766);
                float v775 = as_type<float>(v769);
                float v776 = (v708 - v775);
                float v779 = as_type<float>(v770);
                float v780 = (v712 - v779);
                float v782 = (v772 * v772);
                bool v783 = (v772 == 0.0f);
                float v786 = (v783 ? 0.0f : v782);
                float v788 = fma(v776, v776, v786);
                float v790 = fma(v780, v780, v788);
                float v792 = sqrt(v790);
                float v793 = (v792 * 0.5f);
                uint v794 = as_type<uint>(v793);
                v816 = v794;
                v817 = v169;
                v819 = v165;
            }
            uint v820 = uint(v667 + 80u);
            float v822 = (v172 * v738);
            bool v823 = (v172 == 0.0f);
            bool v825 = (v823 || v741);
            v826 = (v825 ? 0.0f : v822);
            constant _Buf *_b47 = _BUF(v330);
            _U4 v834 = _U4{_ldc(_b47->p, _b47->meta, v820), 0u, 0u, 0u};
            float v835 = as_type<float>(v834.x);
            v836 = as_type<uint>(v835);
            float v837 = as_type<float>(v817);
            v838 = (v837 + v388);
            v839 = as_type<uint>(v838);
            bool v840 = (v836 == 0u);
            if (v840) {
                v946 = 0u;
            } else {
                uint v841 = uint(v57 + 736u);
                v842 = uint(v841 >> 5u);
                v0 = 0u;
                v848 = 0u;
                v852 = 0u;
                while (true) {
                    bool v853 = (0u == v852);
                    if (v853) {
                        uint v854 = uint(v848 + 84u);
                        uint v856 = uint(v848 << 3u);
                        uint v858 = uint(v854 & 4294967292u);
                        uint v860 = uint(v856 & 24u);
                        uint v862 = uint(v667 + v858);
                        uint v865 = uint(v860 | 524288u);
                        constant _Buf *_b48 = _BUF(v330);
                        _U4 v872 = _U4{_ldc(_b48->p, _b48->meta, v862), 0u, 0u, 0u};
                        float v873 = as_type<float>(v872.x);
                        uint v874 = as_type<uint>(v873);
                        uint v875 = uint(v865 >> 16u);
                        uint v876 = uint(v875 & 127u);
                        uint v877 = uint(v865 & 31u);
                        uint v878 = uint(v874 >> v877);
                        bool v879 = (v876 >= 32u);
                        uint v880 = uint(v876 & 31u);
                        uint v881 = uint(1u << v880);
                        uint v882 = uint(v881 - 1u);
                        uint v883 = (v879 ? 4294967295u : v882);
                        uint v884 = uint(v878 & v883);
                        uint v887 = uint(v884 << 4u);
                        constant _Buf *_b49 = _BUF(v842);
                        _U4 v895 = _U4{_ldc(_b49->p, _b49->meta, v887), 0u, 0u, 0u};
                        float v896 = as_type<float>(v895.x);
                        uint v898 = uint(v887 + 4u);
                        constant _Buf *_b50 = _BUF(v842);
                        _U4 v899 = _U4{_ldc(_b50->p, _b50->meta, v898), 0u, 0u, 0u};
                        float v900 = as_type<float>(v899.x);
                        uint v902 = uint(v887 + 8u);
                        constant _Buf *_b51 = _BUF(v842);
                        _U4 v903 = _U4{_ldc(_b51->p, _b51->meta, v902), 0u, 0u, 0u};
                        float v904 = as_type<float>(v903.x);
                        uint v906 = uint(v887 + 12u);
                        constant _Buf *_b52 = _BUF(v842);
                        _U4 v907 = _U4{_ldc(_b52->p, _b52->meta, v906), 0u, 0u, 0u};
                        float v908 = as_type<float>(v907.x);
                        float v911 = (v388 - v900);
                        float v914 = (v392 - v896);
                        float v917 = (v384 - v904);
                        float v919 = (v911 * v911);
                        bool v920 = (v911 == 0.0f);
                        float v923 = (v920 ? 0.0f : v919);
                        float v925 = fma(v914, v914, v923);
                        float v927 = fma(v917, v917, v925);
                        bool v930 = (v908 > v927);
                        uint v932 = (v930 ? 4294967295u : 0u);
                        v933 = v932;
                    } else {
                        v933 = 4294967295u;
                    }
                    bool v936 = (4294967295u == v933);
                    uint v937 = uint(v848 + 1u);
                    bool v938 = (v937 >= v836);
                    v939 = (v936 ? 1u : 0u);
                    uint v940 = uint(v0 + 1u);
                    bool v941 = (v940 >= 4096u);
                    bool v942 = (v938 || v941);
                    if (v942) {
                        v946 = v939;
                    } else {
                        v0 = v940;
                        v848 = v937;
                        v852 = v939;
                        continue;
                    }
                    break;
                }
            }
            uint v947 = uint(v45 + 160u);
            v948 = uint(v947 >> 5u);
            constant _Buf *_b53 = _BUF(v948);
            _U4 v951 = _U4{_ldc(_b53->p, _b53->meta, 13u * 16u), _ldc(_b53->p, _b53->meta, 13u * 16u + 4u), _ldc(_b53->p, _b53->meta, 13u * 16u + 8u), _ldc(_b53->p, _b53->meta, 13u * 16u + 12u)};
            uint v952 = v951.x;
            uint v953 = v951.y;
            uint v954 = v951.z;
            uint v955 = v951.w;
            float v956 = as_type<float>(v819);
            v957 = (v956 + v392);
            v958 = as_type<uint>(v957);
            constant _Buf *_b54 = _BUF(v948);
            _U4 v959 = _U4{_ldc(_b54->p, _b54->meta, 0u * 16u), _ldc(_b54->p, _b54->meta, 0u * 16u + 4u), _ldc(_b54->p, _b54->meta, 0u * 16u + 8u), _ldc(_b54->p, _b54->meta, 0u * 16u + 12u)};
            uint v960 = v959.x;
            uint v961 = v959.y;
            uint v962 = v959.z;
            constant _Buf *_b55 = _BUF(v948);
            _U4 v964 = _U4{_ldc(_b55->p, _b55->meta, 1u * 16u), _ldc(_b55->p, _b55->meta, 1u * 16u + 4u), _ldc(_b55->p, _b55->meta, 1u * 16u + 8u), _ldc(_b55->p, _b55->meta, 1u * 16u + 12u)};
            uint v965 = v964.x;
            uint v966 = v964.y;
            uint v967 = v964.z;
            constant _Buf *_b56 = _BUF(v948);
            _U4 v969 = _U4{_ldc(_b56->p, _b56->meta, 2u * 16u), _ldc(_b56->p, _b56->meta, 2u * 16u + 4u), _ldc(_b56->p, _b56->meta, 2u * 16u + 8u), _ldc(_b56->p, _b56->meta, 2u * 16u + 12u)};
            uint v970 = v969.x;
            uint v971 = v969.y;
            uint v972 = v969.z;
            constant _Buf *_b57 = _BUF(v948);
            _U4 v974 = _U4{_ldc(_b57->p, _b57->meta, 3u * 16u), _ldc(_b57->p, _b57->meta, 3u * 16u + 4u), _ldc(_b57->p, _b57->meta, 3u * 16u + 8u), _ldc(_b57->p, _b57->meta, 3u * 16u + 12u)};
            uint v975 = v974.x;
            uint v976 = v974.y;
            uint v977 = v974.z;
            float v980 = (0.03125f * v838);
            v982 = (v838 == 0.0f);
            float v984 = (v982 ? 0.0f : v980);
            v986 = (v826 + v384);
            v987 = as_type<uint>(v986);
            float v989 = (0.03125f * v957);
            bool v991 = (v957 == 0.0f);
            float v993 = (v991 ? 0.0f : v989);
            float v995 = trunc(v984);
            float v997 = trunc(v993);
            uint v1008 = uint(v955 & 65535u);
            uint v1011 = uint(v1008 << 16u);
            uint v1012 = uint(int(v1011) >> 16u);
            float v1017 = as_type<float>(v952);
            float v1018 = (v957 - v1017);
            float v1020 = float(int(v1012));
            uint v1025 = uint(int(v955) >> 16u);
            uint v1031 = uint(v1025 & 65535u);
            uint v1034 = uint(v1031 << 16u);
            uint v1035 = uint(int(v1034) >> 16u);
            float v1040 = as_type<float>(v953);
            float v1041 = (v838 - v1040);
            float v1043 = float(int(v1035));
            float v1046 = fma(-32.0f, v997, v1018);
            float v1048 = (v997 - v1020);
            float v1051 = fma(-32.0f, v995, v1041);
            float v1053 = (v995 - v1043);
            v1056 = (v716 - v766);
            float v1059 = fma(32.0f, v1048, v1046);
            v1062 = as_type<float>(v770);
            v1063 = (v712 - v1062);
            float v1066 = fma(32.0f, v1053, v1051);
            float v1068 = as_type<float>(v954);
            float v1069 = (v986 - v1068);
            float v1071 = as_type<float>(v960);
            float v1072 = (v1071 * v1059);
            bool v1073 = (v1071 == 0.0f);
            bool v1074 = (v1059 == 0.0f);
            bool v1075 = (v1073 || v1074);
            float v1076 = (v1075 ? 0.0f : v1072);
            float v1078 = as_type<float>(v961);
            float v1079 = (v1078 * v1059);
            bool v1080 = (v1078 == 0.0f);
            bool v1082 = (v1080 || v1074);
            float v1083 = (v1082 ? 0.0f : v1079);
            float v1085 = as_type<float>(v962);
            float v1086 = (v1085 * v1059);
            bool v1087 = (v1085 == 0.0f);
            bool v1089 = (v1087 || v1074);
            float v1090 = (v1089 ? 0.0f : v1086);
            float v1092 = (v1056 * v1056);
            v1093 = (v1056 == 0.0f);
            float v1096 = (v1093 ? 0.0f : v1092);
            float v1098 = as_type<float>(v965);
            float v1099 = fma(v1098, v1066, v1076);
            float v1101 = as_type<float>(v966);
            float v1102 = fma(v1101, v1066, v1083);
            float v1104 = as_type<float>(v967);
            float v1105 = fma(v1104, v1066, v1090);
            float v1107 = as_type<float>(v970);
            float v1108 = fma(v1107, v1069, v1099);
            float v1110 = as_type<float>(v971);
            float v1111 = fma(v1110, v1069, v1102);
            float v1113 = as_type<float>(v972);
            float v1114 = fma(v1113, v1069, v1105);
            float v1116 = as_type<float>(v975);
            v1117 = (v1116 + v1108);
            v1120 = as_type<float>(v769);
            v1121 = (v708 - v1120);
            float v1123 = as_type<float>(v976);
            v1124 = (v1123 + v1111);
            float v1126 = as_type<float>(v977);
            v1127 = (v1126 + v1114);
            float v1129 = (v1117 * v1117);
            v1130 = (v1117 == 0.0f);
            float v1133 = (v1130 ? 0.0f : v1129);
            float v1135 = fma(v1121, v1121, v1096);
            float v1137 = fma(v1124, v1124, v1133);
            float v1139 = fma(v1063, v1063, v1135);
            v1141 = fma(v1127, v1127, v1137);
            float v1143 = sqrt(v1139);
            v1144 = (v1143 * 0.5f);
            float v1146 = sqrt(v1141);
            bool v1148 = (v1146 >= v1144);
            if (v1148) {
                constant _Buf *_b58 = _BUF(v948);
                _U4 v1153 = _U4{_ldc(_b58->p, _b58->meta, 4u * 16u), _ldc(_b58->p, _b58->meta, 4u * 16u + 4u), _ldc(_b58->p, _b58->meta, 4u * 16u + 8u), _ldc(_b58->p, _b58->meta, 4u * 16u + 12u)};
                v1154 = v1153.x;
                v1155 = v1153.y;
                v1156 = v1153.z;
                v1157 = v1153.w;
                constant _Buf *_b59 = _BUF(v948);
                _U4 v1158 = _U4{_ldc(_b59->p, _b59->meta, 5u * 16u), _ldc(_b59->p, _b59->meta, 5u * 16u + 4u), _ldc(_b59->p, _b59->meta, 5u * 16u + 8u), _ldc(_b59->p, _b59->meta, 5u * 16u + 12u)};
                v1159 = v1158.x;
                v1160 = v1158.y;
                v1161 = v1158.z;
                v1162 = v1158.w;
                constant _Buf *_b60 = _BUF(v948);
                _U4 v1163 = _U4{_ldc(_b60->p, _b60->meta, 6u * 16u), _ldc(_b60->p, _b60->meta, 6u * 16u + 4u), _ldc(_b60->p, _b60->meta, 6u * 16u + 8u), _ldc(_b60->p, _b60->meta, 6u * 16u + 12u)};
                v1164 = v1163.x;
                v1165 = v1163.y;
                uint v1166 = v1163.z;
                v1167 = v1163.w;
                constant _Buf *_b61 = _BUF(v948);
                _U4 v1168 = _U4{_ldc(_b61->p, _b61->meta, 7u * 16u), _ldc(_b61->p, _b61->meta, 7u * 16u + 4u), _ldc(_b61->p, _b61->meta, 7u * 16u + 8u), _ldc(_b61->p, _b61->meta, 7u * 16u + 12u)};
                v1169 = v1168.x;
                v1170 = v1168.y;
                uint v1171 = v1168.z;
                v1172 = v1168.w;
                uint v1173 = uint(v290 & 64u);
                bool v1177 = (v115 == 1.0f);
                bool v1178 = (v1173 == 0u);
                float v1180 = as_type<float>(v1166);
                float v1181 = (-1.0f - v1180);
                uint v1182 = as_type<uint>(v1181);
                float v1184 = as_type<float>(v1171);
                float v1185 = (-0.0f - v1184);
                v1187 = (v1178 ? v1184 : v1185);
                v1189 = (v1178 ? v1166 : v1182);
                if (v1177) {
                    uint v1190 = uint(v290 & 1026u);
                    bool v1192 = (v1190 != 1026u);
                    if (v1192) {
                        float v1229 = (v1127 + v1144);
                        float v1231 = as_type<float>(v1189);
                        float v1232 = fma(v1229, v1231, v1187);
                        float v1234 = as_type<float>(v1161);
                        float v1235 = fma(v1234, v1124, v1232);
                        float v1237 = as_type<float>(v1156);
                        float v1238 = fma(v1237, v1117, v1235);
                        uint v1239 = as_type<uint>(v1238);
                        v1240 = v1239;
                    } else {
                        constant _Buf *_b62 = _BUF(v948);
                        _U4 v1197 = _U4{_ldc(_b62->p, _b62->meta, 10u * 16u), _ldc(_b62->p, _b62->meta, 10u * 16u + 4u), _ldc(_b62->p, _b62->meta, 10u * 16u + 8u), _ldc(_b62->p, _b62->meta, 10u * 16u + 12u)};
                        uint v1198 = v1197.x;
                        uint v1199 = v1197.y;
                        uint v1200 = v1197.z;
                        constant _Buf *_b63 = _BUF(v948);
                        _U4 v1202 = _U4{_ldc(_b63->p, _b63->meta, 22u * 16u), _ldc(_b63->p, _b63->meta, 22u * 16u + 4u), _ldc(_b63->p, _b63->meta, 22u * 16u + 8u), _ldc(_b63->p, _b63->meta, 22u * 16u + 12u)};
                        uint v1203 = v1202.z;
                        constant _Buf *_b64 = _BUF(v948);
                        _U4 v1204 = _U4{_ldc(_b64->p, _b64->meta, 23u * 16u), _ldc(_b64->p, _b64->meta, 23u * 16u + 4u), _ldc(_b64->p, _b64->meta, 23u * 16u + 8u), _ldc(_b64->p, _b64->meta, 23u * 16u + 12u)};
                        uint v1205 = v1204.z;
                        constant _Buf *_b65 = _BUF(v948);
                        _U4 v1206 = _U4{_ldc(_b65->p, _b65->meta, 24u * 16u), _ldc(_b65->p, _b65->meta, 24u * 16u + 4u), _ldc(_b65->p, _b65->meta, 24u * 16u + 8u), _ldc(_b65->p, _b65->meta, 24u * 16u + 12u)};
                        uint v1207 = v1206.z;
                        constant _Buf *_b66 = _BUF(v948);
                        _U4 v1208 = _U4{_ldc(_b66->p, _b66->meta, 25u * 16u), _ldc(_b66->p, _b66->meta, 25u * 16u + 4u), _ldc(_b66->p, _b66->meta, 25u * 16u + 8u), _ldc(_b66->p, _b66->meta, 25u * 16u + 12u)};
                        uint v1209 = v1208.z;
                        float v1210 = as_type<float>(v1200);
                        float v1211 = fma(v1210, v1144, v986);
                        float v1213 = as_type<float>(v1199);
                        float v1214 = fma(v1213, v1144, v838);
                        float v1216 = as_type<float>(v1198);
                        float v1217 = fma(v1216, v1144, v957);
                        float v1219 = as_type<float>(v1207);
                        float v1220 = as_type<float>(v1209);
                        float v1221 = fma(v1211, v1219, v1220);
                        float v1223 = as_type<float>(v1205);
                        float v1224 = fma(v1223, v1214, v1221);
                        float v1226 = as_type<float>(v1203);
                        float v1227 = fma(v1226, v1217, v1224);
                        uint v1228 = as_type<uint>(v1227);
                        v1240 = v1228;
                    }
                    float v1244 = as_type<float>(v1157);
                    float v1245 = (v1244 * v1117);
                    bool v1246 = (v1244 == 0.0f);
                    bool v1248 = (v1246 || v1130);
                    float v1249 = (v1248 ? 0.0f : v1245);
                    float v1251 = as_type<float>(v1154);
                    float v1252 = (v1251 * v1117);
                    bool v1253 = (v1251 == 0.0f);
                    bool v1255 = (v1253 || v1130);
                    float v1256 = (v1255 ? 0.0f : v1252);
                    float v1258 = as_type<float>(v1155);
                    float v1259 = (v1258 * v1117);
                    bool v1260 = (v1258 == 0.0f);
                    bool v1262 = (v1260 || v1130);
                    float v1263 = (v1262 ? 0.0f : v1259);
                    constant _Buf *_b67 = _BUF(v59);
                    _U4 v1271 = _U4{_ldc(_b67->p, _b67->meta, v669), 0u, 0u, 0u};
                    float v1272 = as_type<float>(v1271.x);
                    float v1276 = fma(v1251, v1144, v1244);
                    uint v1277 = as_type<uint>(v1276);
                    float v1278 = as_type<float>(v1162);
                    float v1279 = fma(v1278, v1124, v1249);
                    float v1281 = as_type<float>(v1159);
                    float v1282 = fma(v1281, v1124, v1256);
                    float v1284 = as_type<float>(v1160);
                    float v1285 = fma(v1284, v1124, v1263);
                    float v1289 = fma(v1276, -0.5f, 0.5f);
                    float v1291 = as_type<float>(v1167);
                    float v1292 = fma(v1291, v1127, v1279);
                    float v1294 = as_type<float>(v1164);
                    float v1295 = fma(v1294, v1127, v1282);
                    float v1297 = as_type<float>(v1165);
                    float v1298 = fma(v1297, v1127, v1285);
                    float v1300 = as_type<float>(v1172);
                    float v1301 = (v1300 + v1292);
                    float v1303 = as_type<float>(v1169);
                    float v1304 = (v1303 + v1295);
                    float v1306 = as_type<float>(v1170);
                    float v1307 = (v1306 + v1298);
                    float v1309 = (1.0f / v1301);
                    float v1313 = fma(v1284, v1144, v1278);
                    uint v1314 = as_type<uint>(v1313);
                    float v1316 = as_type<float>(v1189);
                    float v1317 = as_type<float>(v1240);
                    float v1318 = fma(v1272, v1316, v1317);
                    uint v1319 = as_type<uint>(v1318);
                    float v1322 = fma(v1313, -0.5f, 0.5f);
                    float v1324 = (v1304 * v1309);
                    bool v1325 = (v1304 == 0.0f);
                    bool v1326 = (v1309 == 0.0f);
                    bool v1327 = (v1325 || v1326);
                    float v1328 = (v1327 ? 0.0f : v1324);
                    float v1330 = (v1307 * v1309);
                    bool v1331 = (v1307 == 0.0f);
                    bool v1333 = (v1331 || v1326);
                    float v1334 = (v1333 ? 0.0f : v1330);
                    float v1337 = fma(0.5f, v1328, v1289);
                    uint v1338 = as_type<uint>(v1337);
                    float v1340 = fma(-0.5f, v1334, v1322);
                    uint v1341 = as_type<uint>(v1340);
                    v1495 = v1319;
                    v1496 = v1314;
                    v1497 = v1341;
                    v1498 = v1338;
                    v1499 = v1277;
                } else {
                    float v1342 = as_type<float>(v1157);
                    float v1343 = (v1342 * v1117);
                    bool v1344 = (v1342 == 0.0f);
                    bool v1346 = (v1344 || v1130);
                    float v1347 = (v1346 ? 0.0f : v1343);
                    float v1349 = as_type<float>(v1160);
                    float v1350 = (1.0f / v1349);
                    float v1352 = as_type<float>(v1154);
                    float v1353 = (v1352 * v1117);
                    bool v1354 = (v1352 == 0.0f);
                    bool v1356 = (v1354 || v1130);
                    float v1357 = (v1356 ? 0.0f : v1353);
                    float v1359 = as_type<float>(v1155);
                    float v1360 = (v1359 * v1117);
                    bool v1361 = (v1359 == 0.0f);
                    bool v1363 = (v1361 || v1130);
                    float v1364 = (v1363 ? 0.0f : v1360);
                    float v1366 = (v1127 * v1144);
                    bool v1367 = (v1127 == 0.0f);
                    bool v1368 = (v1144 == 0.0f);
                    bool v1369 = (v1367 || v1368);
                    float v1370 = (v1369 ? 0.0f : v1366);
                    float v1372 = as_type<float>(v1162);
                    float v1373 = fma(v1372, v1124, v1347);
                    float v1375 = rsqrt(v1141);
                    float v1377 = as_type<float>(v1159);
                    float v1378 = fma(v1377, v1124, v1357);
                    float v1381 = fma(v1349, v1124, v1364);
                    float v1383 = (v1124 * v1144);
                    bool v1384 = (v1124 == 0.0f);
                    bool v1386 = (v1384 || v1368);
                    float v1387 = (v1386 ? 0.0f : v1383);
                    float v1389 = as_type<float>(v1167);
                    float v1390 = fma(v1389, v1127, v1373);
                    float v1392 = (-0.0f - v1350);
                    float v1393 = (v1127 * v1392);
                    bool v1395 = (v1392 == 0.0f);
                    bool v1396 = (v1367 || v1395);
                    float v1397 = (v1396 ? 0.0f : v1393);
                    float v1400 = (v1352 * v1350);
                    bool v1402 = (v1350 == 0.0f);
                    bool v1403 = (v1354 || v1402);
                    float v1404 = (v1403 ? 0.0f : v1400);
                    float v1406 = as_type<float>(v1164);
                    float v1407 = fma(v1406, v1127, v1378);
                    float v1409 = as_type<float>(v1165);
                    float v1410 = fma(v1409, v1127, v1381);
                    float v1412 = as_type<float>(v1172);
                    float v1413 = (v1412 + v1390);
                    float v1415 = (1.0f / v1397);
                    float v1417 = (-0.0f - v1370);
                    float v1418 = fma(v1375, v1417, v1127);
                    float v1420 = (v1117 * v1144);
                    bool v1423 = (v1130 || v1368);
                    float v1424 = (v1423 ? 0.0f : v1420);
                    float v1426 = (-0.0f - v1387);
                    float v1427 = fma(v1426, v1375, v1124);
                    float v1429 = as_type<float>(v1169);
                    float v1430 = (v1429 + v1407);
                    float v1432 = (1.0f / v1413);
                    float v1434 = as_type<float>(v1189);
                    float v1435 = fma(v1418, v1434, v1187);
                    float v1438 = (0.5f * v1404);
                    bool v1440 = (v1404 == 0.0f);
                    float v1442 = (v1440 ? 0.0f : v1438);
                    float v1444 = as_type<float>(v1170);
                    float v1445 = (v1444 + v1410);
                    float v1447 = (-0.0f - v1424);
                    float v1448 = fma(v1447, v1375, v1117);
                    float v1450 = (v1144 * v1415);
                    bool v1452 = (v1415 == 0.0f);
                    bool v1453 = (v1368 || v1452);
                    float v1454 = (v1453 ? 0.0f : v1450);
                    uint v1455 = as_type<uint>(v1454);
                    float v1456 = as_type<float>(v1161);
                    float v1457 = fma(v1456, v1427, v1435);
                    float v1459 = (v1430 * v1432);
                    bool v1460 = (v1430 == 0.0f);
                    bool v1461 = (v1432 == 0.0f);
                    bool v1462 = (v1460 || v1461);
                    float v1463 = (v1462 ? 0.0f : v1459);
                    float v1465 = (-0.0f - v1442);
                    float v1467 = fma(v1465, v1454, 0.5f);
                    float v1469 = (v1445 * v1432);
                    bool v1470 = (v1445 == 0.0f);
                    bool v1472 = (v1470 || v1461);
                    float v1473 = (v1472 ? 0.0f : v1469);
                    float v1477 = fma(v1454, -0.5f, 0.5f);
                    float v1479 = as_type<float>(v1156);
                    float v1480 = fma(v1479, v1448, v1457);
                    uint v1481 = as_type<uint>(v1480);
                    float v1482 = (v1454 * v1404);
                    bool v1483 = (v1454 == 0.0f);
                    bool v1485 = (v1483 || v1440);
                    float v1486 = (v1485 ? 0.0f : v1482);
                    uint v1487 = as_type<uint>(v1486);
                    float v1489 = fma(0.5f, v1463, v1467);
                    uint v1490 = as_type<uint>(v1489);
                    float v1492 = fma(-0.5f, v1473, v1477);
                    uint v1493 = as_type<uint>(v1492);
                    v1495 = v1481;
                    v1496 = v1455;
                    v1497 = v1493;
                    v1498 = v1490;
                    v1499 = v1487;
                }
                v1510 = v1495;
                v1511 = v1496;
                v1512 = v1497;
                v1513 = v1498;
                v1514 = v1499;
                v1515 = 0u;
            } else {
                v1510 = 0u;
                v1511 = 0u;
                v1512 = 0u;
                v1513 = 0u;
                v1514 = 0u;
                v1515 = 1u;
            }
            uint v1524 = uint(v98 + 888u);
            v1525 = uint(1u ^ v946);
            constant _Buf *_b68 = _BUF(v59);
            _U4 v1532 = _U4{_ldc(_b68->p, _b68->meta, v1524), 0u, 0u, 0u};
            float v1533 = as_type<float>(v1532.x);
            v1534 = as_type<uint>(v1533);
            v1535 = uint(v98 + 392u);
            v1536 = uint(v98 + 488u);
            bool v1537 = (0u == v946);
            if (v1537) {
                uint v1538 = uint(v290 & 4u);
                v1540 = (v1538 == 0u);
                if (v1540) {
                    v2275 = 1u;
                } else {
                    constant _Buf *_b69 = _BUF(v59);
                    _U4 v1547 = _U4{_ldc(_b69->p, _b69->meta, v1536), 0u, 0u, 0u};
                    v1548 = as_type<float>(v1547.x);
                    uint v1550 = uint(v1536 + 4u);
                    constant _Buf *_b70 = _BUF(v59);
                    _U4 v1551 = _U4{_ldc(_b70->p, _b70->meta, v1550), 0u, 0u, 0u};
                    v1552 = as_type<float>(v1551.x);
                    uint v1554 = uint(v1536 + 8u);
                    constant _Buf *_b71 = _BUF(v59);
                    _U4 v1555 = _U4{_ldc(_b71->p, _b71->meta, v1554), 0u, 0u, 0u};
                    v1556 = as_type<float>(v1555.x);
                    uint v1558 = uint(v1536 + 12u);
                    constant _Buf *_b72 = _BUF(v59);
                    _U4 v1559 = _U4{_ldc(_b72->p, _b72->meta, v1558), 0u, 0u, 0u};
                    v1560 = as_type<float>(v1559.x);
                    bool v1564 = (v1560 <= 0.0f);
                    if (v1564) {
                        v2275 = 1u;
                    } else {
                        float v1566 = (v838 - v1552);
                        float v1569 = (v957 - v1548);
                        float v1572 = (v986 - v1556);
                        uint v1574 = uint(v1534 & 32768u);
                        float v1576 = (v1566 * v1566);
                        bool v1577 = (v1566 == 0.0f);
                        float v1580 = (v1577 ? 0.0f : v1576);
                        bool v1582 = (v1574 == 0u);
                        float v1583 = fma(v1569, v1569, v1580);
                        v1586 = as_type<float>(v816);
                        float v1587 = (v1560 + v1586);
                        float v1589 = fma(v1572, v1572, v1583);
                        float v1591 = sqrt(v1589);
                        bool v1593 = (!(v1591 > v1587));
                        v1595 = (v1593 ? 1u : 0u);
                        if (v1582) {
                            v1728 = v1595;
                        } else {
                            float v1598 = (v712 + v1062);
                            float v1602 = (v708 + v1120);
                            float v1605 = (v716 + v766);
                            constant _Buf *_b73 = _BUF(v59);
                            _U4 v1613 = _U4{_ldc(_b73->p, _b73->meta, v675), 0u, 0u, 0u};
                            v1614 = as_type<float>(v1613.x);
                            float v1617 = (-0.0f - v388);
                            float v1618 = fma(v1598, -0.5f, v1617);
                            float v1621 = (-0.0f - v392);
                            float v1622 = fma(v1602, -0.5f, v1621);
                            float v1625 = (-0.0f - v384);
                            float v1626 = fma(v1605, -0.5f, v1625);
                            float v1629 = (v1552 + v1618);
                            float v1632 = (v1548 + v1622);
                            float v1635 = (v1556 + v1626);
                            float v1638 = fabs(v1629);
                            float v1639 = fma(v1063, -0.5f, v1638);
                            uint v1640 = as_type<uint>(v1639);
                            float v1642 = fabs(v1632);
                            float v1643 = fma(v1121, -0.5f, v1642);
                            uint v1644 = as_type<uint>(v1643);
                            float v1646 = fabs(v1635);
                            float v1647 = fma(v1056, -0.5f, v1646);
                            uint v1648 = as_type<uint>(v1647);
                            float v1650 = fmax(0.0f, v1639);
                            uint v1654 = uint(v1640 & 2147483647u);
                            bool v1655 = (v1654 == 0u);
                            float v1658 = (v1655 ? 0.0f : v1650);
                            float v1661 = fmax(0.0f, v1643);
                            uint v1665 = uint(v1644 & 2147483647u);
                            bool v1666 = (v1665 == 0u);
                            float v1669 = (v1666 ? 0.0f : v1661);
                            float v1672 = fmax(0.0f, v1647);
                            uint v1676 = uint(v1648 & 2147483647u);
                            bool v1677 = (v1676 == 0u);
                            float v1680 = (v1677 ? 0.0f : v1672);
                            bool v1684 = (v1614 >= 1.0f);
                            float v1685 = (v1658 * v1658);
                            bool v1686 = (v1658 == 0.0f);
                            float v1689 = (v1686 ? 0.0f : v1685);
                            float v1691 = fma(v1669, v1669, v1689);
                            float v1695 = (v1560 * v1560);
                            v1696 = (v1560 == 0.0f);
                            float v1699 = (v1696 ? 0.0f : v1695);
                            v1701 = fma(v1680, v1680, v1691);
                            bool v1703 = (v1701 <= v1699);
                            v1705 = (v1703 ? v1595 : 0u);
                            if (v1684) {
                                v1728 = v1705;
                            } else {
                                float v1708 = (v1560 * v1614);
                                bool v1710 = (v1614 == 0.0f);
                                bool v1711 = (v1696 || v1710);
                                float v1712 = (v1711 ? 0.0f : v1708);
                                uint v1714 = uint(v290 & 512u);
                                bool v1716 = (v1714 == 0u);
                                float v1717 = (v1712 * v1712);
                                bool v1718 = (v1712 == 0.0f);
                                float v1721 = (v1718 ? 0.0f : v1717);
                                bool v1723 = (v1701 > v1721);
                                bool v1724 = (v1723 != true);
                                bool v1725 = (v1716 ? v1724 : v1723);
                                uint v1727 = (v1725 ? v1705 : 0u);
                                v1728 = v1727;
                            }
                        }
                        constant _Buf *_b74 = _BUF(v59);
                        _U4 v1738 = _U4{_ldc(_b74->p, _b74->meta, v674), 0u, 0u, 0u};
                        v1739 = as_type<float>(v1738.x);
                        uint v1740 = as_type<uint>(v1739);
                        uint v1741 = uint(v674 + 4u);
                        constant _Buf *_b75 = _BUF(v59);
                        _U4 v1742 = _U4{_ldc(_b75->p, _b75->meta, v1741), 0u, 0u, 0u};
                        v1743 = as_type<float>(v1742.x);
                        uint v1745 = uint(v674 + 8u);
                        constant _Buf *_b76 = _BUF(v59);
                        _U4 v1746 = _U4{_ldc(_b76->p, _b76->meta, v1745), 0u, 0u, 0u};
                        v1747 = as_type<float>(v1746.x);
                        uint v1749 = uint(v674 + 12u);
                        constant _Buf *_b77 = _BUF(v59);
                        _U4 v1750 = _U4{_ldc(_b77->p, _b77->meta, v1749), 0u, 0u, 0u};
                        v1751 = as_type<float>(v1750.x);
                        v1753 = (0u != v1728);
                        v1754 = (v1740 != 0u);
                        bool v1755 = (v1754 != true);
                        bool v1756 = (v1753 ? v1755 : true);
                        if (v1756) {
                            v2265 = v1728;
                        } else {
                            constant _Buf *_b78 = _BUF(v59);
                            _U4 v1763 = _U4{_ldc(_b78->p, _b78->meta, v673), 0u, 0u, 0u};
                            v1764 = as_type<float>(v1763.x);
                            uint v1766 = uint(v673 + 4u);
                            constant _Buf *_b79 = _BUF(v59);
                            _U4 v1767 = _U4{_ldc(_b79->p, _b79->meta, v1766), 0u, 0u, 0u};
                            v1768 = as_type<float>(v1767.x);
                            uint v1770 = uint(v673 + 8u);
                            constant _Buf *_b80 = _BUF(v59);
                            _U4 v1771 = _U4{_ldc(_b80->p, _b80->meta, v1770), 0u, 0u, 0u};
                            v1772 = as_type<float>(v1771.x);
                            float v1779 = (v388 - v1552);
                            float v1782 = (v392 - v1548);
                            float v1785 = (v384 - v1556);
                            float v1788 = (v1768 * v1779);
                            v1789 = (v1768 == 0.0f);
                            bool v1790 = (v1779 == 0.0f);
                            bool v1791 = (v1789 || v1790);
                            float v1792 = (v1791 ? 0.0f : v1788);
                            float v1795 = fma(v1764, v1782, v1792);
                            float v1798 = fma(v1772, v1785, v1795);
                            float v1800 = (-0.0f - v1798);
                            float v1802 = fma(v1800, v1768, v1779);
                            float v1806 = fma(v1800, v1764, v1782);
                            float v1810 = fma(v1800, v1772, v1785);
                            float v1812 = (v1802 * v1802);
                            bool v1813 = (v1802 == 0.0f);
                            float v1816 = (v1813 ? 0.0f : v1812);
                            float v1818 = fma(v1806, v1806, v1816);
                            float v1820 = fma(v1810, v1810, v1818);
                            float v1822 = rsqrt(v1820);
                            float v1824 = sqrt(v1820);
                            uint v1825 = as_type<uint>(v1824);
                            float v1826 = (v1822 * v1806);
                            bool v1827 = (v1822 == 0.0f);
                            bool v1828 = (v1806 == 0.0f);
                            bool v1829 = (v1827 || v1828);
                            float v1830 = (v1829 ? 0.0f : v1826);
                            float v1832 = (v1822 * v1802);
                            bool v1835 = (v1827 || v1813);
                            float v1836 = (v1835 ? 0.0f : v1832);
                            float v1838 = (v1822 * v1810);
                            bool v1840 = (v1810 == 0.0f);
                            bool v1841 = (v1827 || v1840);
                            float v1842 = (v1841 ? 0.0f : v1838);
                            float v1845 = fmin(v1824, v1586);
                            uint v1848 = uint(v1825 | v816);
                            uint v1849 = uint(v1848 & 2147483647u);
                            bool v1850 = (v1849 == 0u);
                            float v1852 = as_type<float>(v1848);
                            float v1853 = (v1850 ? v1852 : v1845);
                            float v1855 = (-0.0f - v1836);
                            v1856 = fma(v1853, v1855, v388);
                            float v1858 = (-0.0f - v1842);
                            v1859 = fma(v1853, v1858, v384);
                            float v1861 = (-0.0f - v1830);
                            v1862 = fma(v1853, v1861, v392);
                            float v1865 = (v1856 - v1552);
                            float v1868 = (v1859 - v1556);
                            float v1871 = (v1862 - v1548);
                            float v1874 = (v1768 * v1865);
                            bool v1876 = (v1865 == 0.0f);
                            bool v1877 = (v1789 || v1876);
                            float v1878 = (v1877 ? 0.0f : v1874);
                            float v1881 = fma(v1764, v1871, v1878);
                            float v1884 = fma(v1772, v1868, v1881);
                            float v1886 = (-0.0f - v1884);
                            float v1888 = fma(v1886, v1768, v1865);
                            float v1892 = fma(v1886, v1764, v1871);
                            float v1896 = fma(v1886, v1772, v1868);
                            float v1898 = (v1888 * v1888);
                            bool v1899 = (v1888 == 0.0f);
                            float v1902 = (v1899 ? 0.0f : v1898);
                            float v1904 = fma(v1892, v1892, v1902);
                            float v1907 = (v1884 - v1743);
                            uint v1908 = as_type<uint>(v1907);
                            float v1909 = fma(v1896, v1896, v1904);
                            float v1912 = fmax(0.0f, v1907);
                            uint v1916 = uint(v1908 & 2147483647u);
                            bool v1917 = (v1916 == 0u);
                            float v1920 = (v1917 ? 0.0f : v1912);
                            float v1922 = sqrt(v1909);
                            float v1925 = (v1920 * v1739);
                            bool v1926 = (v1920 == 0.0f);
                            v1927 = (v1739 == 0.0f);
                            bool v1928 = (v1926 || v1927);
                            float v1929 = (v1928 ? 0.0f : v1925);
                            float v1930 = fmin(fmax(v1929, 0.0f), 1.0f);
                            v1934 = (v1747 - v1751);
                            float v1938 = (-2.0f * v1930);
                            float v1939 = (v1938 + 3.0f);
                            float v1941 = (v1930 * v1930);
                            bool v1942 = (v1930 == 0.0f);
                            float v1945 = (v1942 ? 0.0f : v1941);
                            float v1947 = (v1945 * v1934);
                            bool v1948 = (v1945 == 0.0f);
                            v1949 = (v1934 == 0.0f);
                            bool v1950 = (v1948 || v1949);
                            float v1951 = (v1950 ? 0.0f : v1947);
                            float v1954 = fma(v1951, v1939, v1751);
                            float v1956 = (v1954 * v1922);
                            bool v1957 = (v1954 == 0.0f);
                            bool v1958 = (v1922 == 0.0f);
                            bool v1959 = (v1957 || v1958);
                            float v1960 = (v1959 ? 0.0f : v1956);
                            float v1961 = fmin(fmax(v1960, 0.0f), 1.0f);
                            float v1963 = (v1961 * v1961);
                            bool v1964 = (v1961 == 0.0f);
                            float v1967 = (v1964 ? 0.0f : v1963);
                            float v1971 = fma(v1961, -2.0f, 3.0f);
                            float v1973 = (-0.0f - v1967);
                            float v1975 = fma(v1973, v1971, 1.0f);
                            bool v1978 = (0.0f >= v1975);
                            if (v1978) {
                                float v1982 = (-0.0f - v1552);
                                float v1983 = fma(v1586, v1768, v1982);
                                float v1988 = (-0.0f - v1548);
                                float v1989 = fma(v1586, v1764, v1988);
                                float v1994 = (-0.0f - v1556);
                                float v1995 = fma(v1586, v1772, v1994);
                                float v1997 = (v1983 + v1856);
                                float v1999 = (v1989 + v1862);
                                float v2001 = (v1995 + v1859);
                                float v2004 = (v1768 * v1997);
                                bool v2006 = (v1997 == 0.0f);
                                bool v2007 = (v1789 || v2006);
                                float v2008 = (v2007 ? 0.0f : v2004);
                                float v2011 = fma(v1764, v1999, v2008);
                                float v2014 = fma(v1772, v2001, v2011);
                                float v2016 = (-0.0f - v2014);
                                float v2018 = fma(v2016, v1768, v1997);
                                float v2021 = (v2014 - v1743);
                                uint v2022 = as_type<uint>(v2021);
                                float v2025 = fma(v2016, v1764, v1999);
                                float v2029 = fma(v2016, v1772, v2001);
                                float v2031 = (v2018 * v2018);
                                bool v2032 = (v2018 == 0.0f);
                                float v2035 = (v2032 ? 0.0f : v2031);
                                float v2038 = fmax(0.0f, v2021);
                                uint v2042 = uint(v2022 & 2147483647u);
                                bool v2043 = (v2042 == 0u);
                                float v2046 = (v2043 ? 0.0f : v2038);
                                float v2048 = fma(v2025, v2025, v2035);
                                float v2051 = (v2046 * v1739);
                                bool v2052 = (v2046 == 0.0f);
                                bool v2054 = (v2052 || v1927);
                                float v2055 = (v2054 ? 0.0f : v2051);
                                float v2056 = fmin(fmax(v2055, 0.0f), 1.0f);
                                float v2058 = fma(v2029, v2029, v2048);
                                float v2060 = (v2056 * v2056);
                                bool v2061 = (v2056 == 0.0f);
                                float v2064 = (v2061 ? 0.0f : v2060);
                                float v2068 = (-2.0f * v2056);
                                float v2069 = (v2068 + 3.0f);
                                float v2071 = sqrt(v2058);
                                float v2073 = (v2064 * v1934);
                                bool v2074 = (v2064 == 0.0f);
                                bool v2076 = (v2074 || v1949);
                                float v2077 = (v2076 ? 0.0f : v2073);
                                float v2081 = (v1772 * v1586);
                                bool v2082 = (v1772 == 0.0f);
                                bool v2083 = (v1586 == 0.0f);
                                bool v2084 = (v2082 || v2083);
                                v2085 = (v2084 ? 0.0f : v2081);
                                float v2088 = fma(v2077, v2069, v1751);
                                float v2092 = (v1768 * v1586);
                                bool v2095 = (v1789 || v2083);
                                v2096 = (v2095 ? 0.0f : v2092);
                                float v2098 = (v2088 * v2071);
                                bool v2099 = (v2088 == 0.0f);
                                bool v2100 = (v2071 == 0.0f);
                                bool v2101 = (v2099 || v2100);
                                float v2102 = (v2101 ? 0.0f : v2098);
                                float v2103 = fmin(fmax(v2102, 0.0f), 1.0f);
                                float v2107 = (v1764 * v1586);
                                bool v2108 = (v1764 == 0.0f);
                                bool v2110 = (v2108 || v2083);
                                v2111 = (v2110 ? 0.0f : v2107);
                                float v2113 = (v2103 * v2103);
                                bool v2114 = (v2103 == 0.0f);
                                float v2117 = (v2114 ? 0.0f : v2113);
                                float v2121 = fma(v2103, -2.0f, 3.0f);
                                float v2123 = (-0.0f - v2117);
                                float v2125 = fma(v2123, v2121, 1.0f);
                                bool v2128 = (0.0f >= v2125);
                                if (v2128) {
                                    float v2129 = (v1856 - v2096);
                                    float v2131 = (v1862 - v2111);
                                    float v2133 = (v1859 - v2085);
                                    float v2136 = (v2129 - v1552);
                                    float v2139 = (v2131 - v1548);
                                    float v2142 = (v2133 - v1556);
                                    float v2145 = (v1768 * v2136);
                                    bool v2147 = (v2136 == 0.0f);
                                    bool v2148 = (v1789 || v2147);
                                    float v2149 = (v2148 ? 0.0f : v2145);
                                    float v2152 = fma(v1764, v2139, v2149);
                                    float v2155 = fma(v1772, v2142, v2152);
                                    float v2157 = (-0.0f - v2155);
                                    float v2159 = fma(v2157, v1768, v2136);
                                    float v2162 = (v2155 - v1743);
                                    uint v2163 = as_type<uint>(v2162);
                                    float v2166 = fma(v2157, v1764, v2139);
                                    float v2170 = fma(v2157, v1772, v2142);
                                    float v2172 = (v2159 * v2159);
                                    bool v2173 = (v2159 == 0.0f);
                                    float v2176 = (v2173 ? 0.0f : v2172);
                                    float v2179 = fmax(0.0f, v2162);
                                    uint v2183 = uint(v2163 & 2147483647u);
                                    bool v2184 = (v2183 == 0u);
                                    float v2187 = (v2184 ? 0.0f : v2179);
                                    float v2189 = fma(v2166, v2166, v2176);
                                    float v2192 = (v2187 * v1739);
                                    bool v2193 = (v2187 == 0.0f);
                                    bool v2195 = (v2193 || v1927);
                                    float v2196 = (v2195 ? 0.0f : v2192);
                                    float v2197 = fmin(fmax(v2196, 0.0f), 1.0f);
                                    float v2199 = fma(v2170, v2170, v2189);
                                    float v2201 = (v2197 * v2197);
                                    bool v2202 = (v2197 == 0.0f);
                                    float v2205 = (v2202 ? 0.0f : v2201);
                                    float v2209 = (-2.0f * v2197);
                                    float v2210 = (v2209 + 3.0f);
                                    float v2212 = sqrt(v2199);
                                    float v2214 = (v2205 * v1934);
                                    bool v2215 = (v2205 == 0.0f);
                                    bool v2217 = (v2215 || v1949);
                                    float v2218 = (v2217 ? 0.0f : v2214);
                                    float v2221 = fma(v2218, v2210, v1751);
                                    float v2223 = (v2221 * v2212);
                                    bool v2224 = (v2221 == 0.0f);
                                    bool v2225 = (v2212 == 0.0f);
                                    bool v2226 = (v2224 || v2225);
                                    float v2227 = (v2226 ? 0.0f : v2223);
                                    float v2228 = fmin(fmax(v2227, 0.0f), 1.0f);
                                    float v2230 = (v2228 * v2228);
                                    bool v2231 = (v2228 == 0.0f);
                                    float v2234 = (v2231 ? 0.0f : v2230);
                                    float v2238 = fma(v2228, -2.0f, 3.0f);
                                    float v2240 = (-0.0f - v2234);
                                    float v2242 = fma(v2240, v2238, 1.0f);
                                    bool v2245 = (0.0f < v2242);
                                    bool v2248 = (v1754 && v2245);
                                    bool v2249 = (v1753 && v2248);
                                    uint v2251 = (v2249 ? 4294967295u : 0u);
                                    v2255 = v2251;
                                } else {
                                    v2255 = 4294967295u;
                                }
                            } else {
                                v2255 = 4294967295u;
                            }
                            bool v2260 = (4294967295u == v2255);
                            bool v2261 = (v1754 && v2260);
                            bool v2262 = (v1753 && v2261);
                            uint v2264 = (v2262 ? v1728 : 0u);
                            v2265 = v2264;
                        }
                        v2275 = v2265;
                    }
                }
                bool v2285 = (0u != v2275);
                if (v2285) {
                    constant _Buf *_b81 = _BUF(v59);
                    _U4 v2292 = _U4{_ldc(_b81->p, _b81->meta, v666), 0u, 0u, 0u};
                    float v2293 = as_type<float>(v2292.x);
                    v2294 = as_type<uint>(v2293);
                    bool v2295 = (v2294 == 0u);
                    if (v2295) {
                        v2385 = v2275;
                    } else {
                        constant _Buf *_b82 = _BUF(v59);
                        _U4 v2302 = _U4{_ldc(_b82->p, _b82->meta, v98), 0u, 0u, 0u};
                        v2303 = as_type<float>(v2302.x);
                        v1 = 0u;
                        v2305 = 0u;
                        v2306 = v2275;
                        while (true) {
                            uint v2310 = uint(v2305 << 4u);
                            bool v2312 = (0u != v2306);
                            uint v2313 = uint(v668 + v2310);
                            uint v2314 = uint(v2305 + 1u);
                            constant _Buf *_b83 = _BUF(v59);
                            _U4 v2321 = _U4{_ldc(_b83->p, _b83->meta, v2313), 0u, 0u, 0u};
                            float v2322 = as_type<float>(v2321.x);
                            uint v2324 = uint(v2313 + 4u);
                            constant _Buf *_b84 = _BUF(v59);
                            _U4 v2325 = _U4{_ldc(_b84->p, _b84->meta, v2324), 0u, 0u, 0u};
                            float v2326 = as_type<float>(v2325.x);
                            uint v2328 = uint(v2313 + 8u);
                            constant _Buf *_b85 = _BUF(v59);
                            _U4 v2329 = _U4{_ldc(_b85->p, _b85->meta, v2328), 0u, 0u, 0u};
                            float v2330 = as_type<float>(v2329.x);
                            uint v2332 = uint(v2313 + 12u);
                            constant _Buf *_b86 = _BUF(v59);
                            _U4 v2333 = _U4{_ldc(_b86->p, _b86->meta, v2332), 0u, 0u, 0u};
                            float v2334 = as_type<float>(v2333.x);
                            float v2338 = (v2326 * v2303);
                            bool v2339 = (v2326 == 0.0f);
                            bool v2340 = (v2303 == 0.0f);
                            bool v2341 = (v2339 || v2340);
                            float v2342 = (v2341 ? 0.0f : v2338);
                            float v2346 = (v2322 * v2303);
                            bool v2347 = (v2322 == 0.0f);
                            bool v2349 = (v2347 || v2340);
                            float v2350 = (v2349 ? 0.0f : v2346);
                            float v2352 = (v2342 * v838);
                            bool v2353 = (v2342 == 0.0f);
                            bool v2355 = (v2353 || v982);
                            float v2356 = (v2355 ? 0.0f : v2352);
                            float v2358 = fma(v2350, v957, v2356);
                            float v2362 = (v2330 * v2303);
                            bool v2363 = (v2330 == 0.0f);
                            bool v2365 = (v2363 || v2340);
                            float v2366 = (v2365 ? 0.0f : v2362);
                            float v2370 = fma(v2334, v2303, v2358);
                            float v2372 = fma(v2366, v986, v2370);
                            float v2374 = as_type<float>(v816);
                            float v2375 = (-0.0f - v2374);
                            bool v2376 = (v2375 <= v2372);
                            bool v2377 = (v2314 == v2294);
                            bool v2378 = (v2312 && v2376);
                            v2381 = (v2378 ? 1u : 0u);
                            uint v2382 = uint(v1 + 1u);
                            bool v2383 = (v2382 >= 4096u);
                            bool v2384 = (v2377 || v2383);
                            if (v2384) {
                                v2385 = v2381;
                            } else {
                                v1 = v2382;
                                v2305 = v2314;
                                v2306 = v2381;
                                continue;
                            }
                            break;
                        }
                    }
                    bool v2388 = (0u != v2385);
                    if (v2388) {
                        constant _Buf *_b87 = _BUF(v59);
                        _U4 v2395 = _U4{_ldc(_b87->p, _b87->meta, v670), 0u, 0u, 0u};
                        float v2396 = as_type<float>(v2395.x);
                        v2397 = as_type<uint>(v2396);
                        bool v2399 = (v2397 == 0u);
                        bool v2400 = (v1540 || v2399);
                        if (v2400) {
                            v2464 = v2385;
                        } else {
                            v2 = 0u;
                            v2401 = 0u;
                            v2402 = v2385;
                            while (true) {
                                ulong v2404 = ulong(v2401);
                                ulong v2406 = ulong(v2404 * 2863311531ul);
                                ulong v2407 = ulong(v2406 >> 32ul);
                                uint v2408 = uint(v2407);
                                bool v2409 = (0u != v2402);
                                uint v2411 = uint(v2408 >> 2u);
                                uint v2413 = uint(v2411 * 6u);
                                uint v2414 = uint(v2411 * 120u);
                                uint v2415 = uint(v2401 - v2413);
                                uint v2416 = uint(v2401 + 1u);
                                uint v2418 = uint(v2415 << 4u);
                                uint v2420 = uint(v2418 + v1535);
                                uint v2421 = uint(v2420 + v2414);
                                constant _Buf *_b88 = _BUF(v59);
                                _U4 v2428 = _U4{_ldc(_b88->p, _b88->meta, v2421), 0u, 0u, 0u};
                                float v2429 = as_type<float>(v2428.x);
                                uint v2431 = uint(v2421 + 4u);
                                constant _Buf *_b89 = _BUF(v59);
                                _U4 v2432 = _U4{_ldc(_b89->p, _b89->meta, v2431), 0u, 0u, 0u};
                                float v2433 = as_type<float>(v2432.x);
                                uint v2435 = uint(v2421 + 8u);
                                constant _Buf *_b90 = _BUF(v59);
                                _U4 v2436 = _U4{_ldc(_b90->p, _b90->meta, v2435), 0u, 0u, 0u};
                                float v2437 = as_type<float>(v2436.x);
                                uint v2439 = uint(v2421 + 12u);
                                constant _Buf *_b91 = _BUF(v59);
                                _U4 v2440 = _U4{_ldc(_b91->p, _b91->meta, v2439), 0u, 0u, 0u};
                                float v2441 = as_type<float>(v2440.x);
                                float v2445 = fma(v2437, v986, v2441);
                                float v2448 = fma(v2433, v838, v2445);
                                float v2451 = fma(v2429, v957, v2448);
                                float v2453 = as_type<float>(v816);
                                bool v2454 = (v2451 <= v2453);
                                bool v2455 = (v2416 == v2397);
                                bool v2456 = (v2409 && v2454);
                                v2460 = (v2456 ? 1u : 0u);
                                uint v2461 = uint(v2 + 1u);
                                bool v2462 = (v2461 >= 4096u);
                                bool v2463 = (v2455 || v2462);
                                if (v2463) {
                                    v2464 = v2460;
                                } else {
                                    v2 = v2461;
                                    v2401 = v2416;
                                    v2402 = v2460;
                                    continue;
                                }
                                break;
                            }
                        }
                        v2467 = v2464;
                    } else {
                        v2467 = 0u;
                    }
                } else {
                    v2467 = 0u;
                }
                v2470 = v2467;
            } else {
                v2470 = v1525;
            }
            uint v2479 = uint(v57 + 512u);
            v2480 = uint(v2479 >> 5u);
            uint v2487 = uint(v290 >> 5u);
            v2489 = (0u != v2470);
            uint v2490 = uint(1u & v2487);
            v2492 = (v2490 == 1u);
            bool v2493 = (v2492 != true);
            bool v2494 = (v2489 ? v2493 : true);
            if (v2494) {
                v3247 = 1u;
                v3248 = v2470;
            } else {
                bool v2495 = (0u == v1515);
                if (v2495) {
                    constant _Buf *_b92 = _BUF(v59);
                    _U4 v2502 = _U4{_ldc(_b92->p, _b92->meta, v672), 0u, 0u, 0u};
                    float v2503 = as_type<float>(v2502.x);
                    v2504 = as_type<uint>(v2503);
                    v2505 = (v2504 == 0u);
                    bool v2506 = (v2504 != 0u);
                    if (v2506) {
                        v2842 = 1u;
                    } else {
                        constant _Buf *_b93 = _BUF(v59);
                        _U4 v2513 = _U4{_ldc(_b93->p, _b93->meta, v671), 0u, 0u, 0u};
                        float v2514 = as_type<float>(v2513.x);
                        uint v2515 = as_type<uint>(v2514);
                        float v2516 = as_type<float>(v1514);
                        float v2517 = as_type<float>(v1513);
                        float v2518 = (v2516 + v2517);
                        float v2520 = as_type<float>(v1511);
                        float v2521 = as_type<float>(v1512);
                        float v2522 = (v2520 + v2521);
                        float v2525 = as_type<float>(v1510);
                        float v2526 = fmax(1e-5f, v2525);
                        uint v2529 = uint(925353388u | v1510);
                        uint v2530 = uint(v2529 & 2147483647u);
                        bool v2531 = (v2530 == 0u);
                        uint v2532 = uint(925353388u & v1510);
                        float v2533 = as_type<float>(v2532);
                        float v2534 = (v2531 ? v2533 : v2526);
                        float v2537 = (v115 * v2534);
                        bool v2538 = (v115 == 0.0f);
                        bool v2539 = (v2534 == 0.0f);
                        bool v2540 = (v2538 || v2539);
                        float v2541 = (v2540 ? 0.0f : v2537);
                        float v2543 = (1.0f / v2541);
                        uint v2546 = uint(v2515 << 5u);
                        uint v2550 = uint(v2546 >> 5u);
                        _T2fs _t94 = _TEX(_T2fs, v2550);
                        _U4 v2553 = (is_null_texture(_t94) ? _U4{0u, 0u, 0u, 0u} : _U4{_t94.get_width(0u), _t94.get_height(0u), 0u, _t94.get_num_mip_levels()});
                        uint v2554 = v2553.x;
                        uint v2555 = v2553.y;
                        uint v2556 = v2553.w;
                        uint v2557 = uint(v2554 - 1u);
                        uint v2558 = uint(v2555 - 1u);
                        uint v2560 = uint(v2556 - 1u);
                        uint v2561 = uint(v2557 << 30u);
                        uint v2562 = uint(v2557 >> 2u);
                        uint v2563 = uint(v2562 & 16383u);
                        uint v2564 = uint(v2558 << 14u);
                        uint v2565 = uint(v2563 | v2564);
                        uint v2566 = uint(v2560 << 16u);
                        uint v2567 = uint(2415923116u | v2566);
                        uint v2569 = uint(v2561 >> 30u);
                        uint v2572 = uint(v2565 << 2u);
                        uint v2577 = uint(v2565 >> 14u);
                        uint v2583 = uint(v2577 & 65535u);
                        uint v2585 = uint(v2569 | v2572);
                        uint v2587 = uint(v2583 + 1u);
                        uint v2588 = uint(v2585 & 65535u);
                        uint v2593 = uint(v2567 >> 12u);
                        uint v2599 = uint(v2593 & 15u);
                        uint v2601 = uint(v2588 + 1u);
                        uint v2602 = uint(v2599 & 31u);
                        uint v2603 = uint(v2587 >> v2602);
                        uint v2606 = uint(v2601 >> v2602);
                        float v2608 = float(int(v2603));
                        float v2610 = float(int(v2606));
                        uint v2615 = uint(v2567 >> 16u);
                        uint v2621 = uint(v2615 & 15u);
                        uint v2623 = uint(v2621 + 1u);
                        float v2625 = (v2608 * v2520);
                        bool v2626 = (v2608 == 0.0f);
                        bool v2627 = (v2520 == 0.0f);
                        bool v2628 = (v2626 || v2627);
                        float v2629 = (v2628 ? 0.0f : v2625);
                        uint v2630 = as_type<uint>(v2629);
                        float v2632 = (v2610 * v2516);
                        bool v2633 = (v2610 == 0.0f);
                        bool v2634 = (v2516 == 0.0f);
                        bool v2635 = (v2633 || v2634);
                        float v2636 = (v2635 ? 0.0f : v2632);
                        uint v2637 = as_type<uint>(v2636);
                        uint v2639 = uint(v2623 & 255u);
                        float v2640 = float(v2639);
                        float v2642 = fmax(v2636, v2629);
                        uint v2645 = uint(v2637 | v2630);
                        uint v2646 = uint(v2645 & 2147483647u);
                        bool v2647 = (v2646 == 0u);
                        uint v2648 = uint(v2637 & v2630);
                        float v2649 = as_type<float>(v2648);
                        float v2650 = (v2647 ? v2649 : v2642);
                        float v2653 = (-1.0f + v2640);
                        uint v2654 = as_type<uint>(v2653);
                        float v2655 = log2(v2650);
                        float v2657 = ceil(v2655);
                        uint v2659 = uint(v2657);
                        float v2660 = float(v2659);
                        uint v2661 = as_type<uint>(v2660);
                        float v2662 = fmin(v2660, v2653);
                        uint v2665 = uint(v2661 | v2654);
                        uint v2666 = uint(v2665 & 2147483647u);
                        bool v2667 = (v2666 == 0u);
                        float v2669 = as_type<float>(v2665);
                        float v2670 = (v2667 ? v2669 : v2662);
                        uint v2672 = uint(v2670);
                        _T2fs _t95 = _TEX(_T2fs, v2550);
                        _U4 v2673 = (is_null_texture(_t95) ? _U4{0u, 0u, 0u, 0u} : _U4{_t95.get_width(v2672), _t95.get_height(v2672), 0u, _t95.get_num_mip_levels()});
                        uint v2674 = v2673.x;
                        uint v2675 = v2673.y;
                        float v2676 = float(int(v2674));
                        float v2678 = float(int(v2675));
                        float v2681 = (v2676 * v2517);
                        bool v2682 = (v2676 == 0.0f);
                        bool v2683 = (v2517 == 0.0f);
                        bool v2684 = (v2682 || v2683);
                        float v2685 = (v2684 ? 0.0f : v2681);
                        uint v2686 = as_type<uint>(v2685);
                        float v2688 = (-1.0f + v2676);
                        uint v2689 = as_type<uint>(v2688);
                        float v2690 = (v2676 * v2518);
                        bool v2692 = (v2518 == 0.0f);
                        bool v2693 = (v2682 || v2692);
                        float v2694 = (v2693 ? 0.0f : v2690);
                        uint v2695 = as_type<uint>(v2694);
                        float v2697 = (v2678 * v2521);
                        bool v2698 = (v2678 == 0.0f);
                        bool v2699 = (v2521 == 0.0f);
                        bool v2700 = (v2698 || v2699);
                        float v2701 = (v2700 ? 0.0f : v2697);
                        uint v2702 = as_type<uint>(v2701);
                        float v2704 = (-1.0f + v2678);
                        uint v2705 = as_type<uint>(v2704);
                        float v2706 = (v2678 * v2522);
                        bool v2708 = (v2522 == 0.0f);
                        bool v2709 = (v2698 || v2708);
                        float v2710 = (v2709 ? 0.0f : v2706);
                        uint v2711 = as_type<uint>(v2710);
                        float v2713 = fmin(v2685, 0.0f);
                        float v2714 = fmax(v2685, 0.0f);
                        float v2715 = fmin(v2714, v2688);
                        float v2716 = fmax(v2713, v2715);
                        float v2717 = fmin(v2713, v2688);
                        uint v2719 = uint(v2686 & 2147483647u);
                        bool v2720 = (v2719 > 2139095040u);
                        uint v2725 = uint(v2689 & 2147483647u);
                        bool v2726 = (v2725 > 2139095040u);
                        bool v2728 = (v2720 || v2726);
                        float v2729 = (v2728 ? v2717 : v2716);
                        float v2732 = fmin(v2694, 0.0f);
                        float v2733 = fmax(v2694, 0.0f);
                        float v2734 = fmin(v2733, v2688);
                        float v2735 = fmax(v2732, v2734);
                        float v2736 = fmin(v2732, v2688);
                        uint v2738 = uint(v2695 & 2147483647u);
                        bool v2739 = (v2738 > 2139095040u);
                        bool v2747 = (v2739 || v2726);
                        float v2748 = (v2747 ? v2736 : v2735);
                        float v2751 = fmin(v2701, 0.0f);
                        float v2752 = fmax(v2701, 0.0f);
                        float v2753 = fmin(v2752, v2704);
                        float v2754 = fmax(v2751, v2753);
                        float v2755 = fmin(v2751, v2704);
                        uint v2757 = uint(v2702 & 2147483647u);
                        bool v2758 = (v2757 > 2139095040u);
                        uint v2763 = uint(v2705 & 2147483647u);
                        bool v2764 = (v2763 > 2139095040u);
                        bool v2766 = (v2758 || v2764);
                        float v2767 = (v2766 ? v2755 : v2754);
                        float v2770 = fmin(v2710, 0.0f);
                        float v2771 = fmax(v2710, 0.0f);
                        float v2772 = fmin(v2771, v2704);
                        float v2773 = fmax(v2770, v2772);
                        float v2774 = fmin(v2770, v2704);
                        uint v2776 = uint(v2711 & 2147483647u);
                        bool v2777 = (v2776 > 2139095040u);
                        bool v2785 = (v2777 || v2764);
                        float v2786 = (v2785 ? v2774 : v2773);
                        uint v2788 = uint(v2729);
                        uint v2789 = uint(v2748);
                        uint v2790 = uint(v2767);
                        uint v2791 = uint(v2786);
                        _U4 v2792 = _f4(_TEX(_T2fs, v2550).read(uint2(v2789, v2790), v2672));
                        float v2793 = as_type<float>(v2792.x);
                        uint v2794 = as_type<uint>(v2793);
                        _U4 v2795 = _f4(_TEX(_T2fs, v2550).read(uint2(v2788, v2791), v2672));
                        float v2796 = as_type<float>(v2795.x);
                        uint v2797 = as_type<uint>(v2796);
                        _U4 v2798 = _f4(_TEX(_T2fs, v2550).read(uint2(v2789, v2791), v2672));
                        float v2799 = as_type<float>(v2798.x);
                        uint v2800 = as_type<uint>(v2799);
                        _U4 v2801 = _f4(_TEX(_T2fs, v2550).read(uint2(v2788, v2790), v2672));
                        float v2802 = as_type<float>(v2801.x);
                        uint v2803 = as_type<uint>(v2802);
                        float v2806 = fmin(v2796, v2799);
                        uint v2809 = uint(v2797 | v2800);
                        uint v2810 = uint(v2809 & 2147483647u);
                        bool v2811 = (v2810 == 0u);
                        float v2813 = as_type<float>(v2809);
                        float v2814 = (v2811 ? v2813 : v2806);
                        uint v2815 = as_type<uint>(v2814);
                        float v2818 = fmin(v2802, v2793);
                        uint v2821 = uint(v2803 | v2794);
                        uint v2822 = uint(v2821 & 2147483647u);
                        bool v2823 = (v2822 == 0u);
                        float v2825 = as_type<float>(v2821);
                        float v2826 = (v2823 ? v2825 : v2818);
                        float v2827 = fmin(v2826, v2814);
                        uint v2828 = as_type<uint>(v2826);
                        uint v2830 = uint(v2828 | v2815);
                        uint v2831 = uint(v2830 & 2147483647u);
                        bool v2832 = (v2831 == 0u);
                        float v2834 = as_type<float>(v2830);
                        float v2835 = (v2832 ? v2834 : v2827);
                        bool v2837 = (v2543 >= v2835);
                        bool v2839 = (v2492 && v2837);
                        bool v2840 = (v2489 && v2839);
                        uint v2841 = (v2840 ? 1u : 0u);
                        v2842 = v2841;
                    }
                    if (v2505) {
                        v3215 = v2842;
                    } else {
                        uint v2854 = uint(v2504 << 5u);
                        float v2857 = as_type<float>(v1510);
                        float v2858 = fmax(1e-5f, v2857);
                        uint v2861 = uint(925353388u | v1510);
                        uint v2862 = uint(v2861 & 2147483647u);
                        bool v2863 = (v2862 == 0u);
                        uint v2864 = uint(925353388u & v1510);
                        float v2865 = as_type<float>(v2864);
                        float v2866 = (v2863 ? v2865 : v2858);
                        uint v2870 = uint(v2854 >> 5u);
                        _T2fs _t96 = _TEX(_T2fs, v2870);
                        _U4 v2873 = (is_null_texture(_t96) ? _U4{0u, 0u, 0u, 0u} : _U4{_t96.get_width(0u), _t96.get_height(0u), 0u, _t96.get_num_mip_levels()});
                        uint v2874 = v2873.x;
                        uint v2875 = v2873.y;
                        uint v2876 = v2873.w;
                        uint v2877 = uint(v2874 - 1u);
                        uint v2878 = uint(v2875 - 1u);
                        uint v2880 = uint(v2876 - 1u);
                        uint v2881 = uint(v2877 << 30u);
                        uint v2882 = uint(v2877 >> 2u);
                        uint v2883 = uint(v2882 & 16383u);
                        uint v2884 = uint(v2878 << 14u);
                        uint v2885 = uint(v2883 | v2884);
                        uint v2886 = uint(v2880 << 16u);
                        uint v2887 = uint(2415923116u | v2886);
                        float v2889 = (v115 * v2866);
                        bool v2890 = (v115 == 0.0f);
                        bool v2891 = (v2866 == 0.0f);
                        bool v2892 = (v2890 || v2891);
                        float v2893 = (v2892 ? 0.0f : v2889);
                        float v2895 = (1.0f / v2893);
                        uint v2898 = uint(v2885 << 2u);
                        uint v2901 = uint(v2881 >> 30u);
                        uint v2906 = uint(v2887 >> 12u);
                        uint v2912 = uint(v2906 & 15u);
                        uint v2914 = uint(v2901 | v2898);
                        uint v2919 = uint(v2885 >> 14u);
                        uint v2925 = uint(v2919 & 65535u);
                        uint v2927 = uint(v2914 & 65535u);
                        uint v2929 = uint(v2925 + 1u);
                        uint v2930 = uint(v2927 + 1u);
                        uint v2931 = uint(v2912 & 31u);
                        uint v2932 = uint(v2929 >> v2931);
                        uint v2935 = uint(v2930 >> v2931);
                        float v2937 = float(int(v2932));
                        float v2939 = float(int(v2935));
                        uint v2944 = uint(v2887 >> 16u);
                        uint v2950 = uint(v2944 & 15u);
                        uint v2952 = uint(v2950 + 1u);
                        float v2953 = as_type<float>(v1511);
                        float v2954 = (v2937 * v2953);
                        bool v2955 = (v2937 == 0.0f);
                        bool v2956 = (v2953 == 0.0f);
                        bool v2957 = (v2955 || v2956);
                        float v2958 = (v2957 ? 0.0f : v2954);
                        uint v2959 = as_type<uint>(v2958);
                        float v2960 = as_type<float>(v1514);
                        float v2961 = (v2939 * v2960);
                        bool v2962 = (v2939 == 0.0f);
                        bool v2963 = (v2960 == 0.0f);
                        bool v2964 = (v2962 || v2963);
                        float v2965 = (v2964 ? 0.0f : v2961);
                        uint v2966 = as_type<uint>(v2965);
                        float v2968 = as_type<float>(v1513);
                        float v2969 = (v2960 + v2968);
                        float v2972 = as_type<float>(v1512);
                        float v2973 = (v2953 + v2972);
                        float v2975 = fmax(v2965, v2958);
                        uint v2978 = uint(v2966 | v2959);
                        uint v2979 = uint(v2978 & 2147483647u);
                        bool v2980 = (v2979 == 0u);
                        uint v2981 = uint(v2966 & v2959);
                        float v2982 = as_type<float>(v2981);
                        float v2983 = (v2980 ? v2982 : v2975);
                        uint v2986 = uint(v2952 & 255u);
                        float v2987 = float(v2986);
                        constant _Buf *_b97 = _BUF(v2480);
                        _U4 v2994 = _U4{_ldc(_b97->p, _b97->meta, 8u), 0u, 0u, 0u};
                        float v2995 = as_type<float>(v2994.x);
                        constant _Buf *_b98 = _BUF(v2480);
                        _U4 v2998 = _U4{_ldc(_b98->p, _b98->meta, 12u), 0u, 0u, 0u};
                        float v2999 = as_type<float>(v2998.x);
                        constant _Buf *_b99 = _BUF(v2480);
                        _U4 v3002 = _U4{_ldc(_b99->p, _b99->meta, 16u), 0u, 0u, 0u};
                        float v3003 = as_type<float>(v3002.x);
                        float v3009 = log2(v2983);
                        float v3012 = (-1.0f + v2987);
                        uint v3013 = as_type<uint>(v3012);
                        float v3014 = ceil(v3009);
                        uint v3016 = uint(v3014);
                        float v3018 = (-0.0f - v2895);
                        float v3020 = fma(v3003, v3018, v2995);
                        float v3022 = float(v3016);
                        uint v3023 = as_type<uint>(v3022);
                        float v3024 = fmin(v3022, v3012);
                        uint v3027 = uint(v3023 | v3013);
                        uint v3028 = uint(v3027 & 2147483647u);
                        bool v3029 = (v3028 == 0u);
                        float v3031 = as_type<float>(v3027);
                        float v3032 = (v3029 ? v3031 : v3024);
                        uint v3034 = uint(v3032);
                        _T2fs _t100 = _TEX(_T2fs, v2870);
                        _U4 v3035 = (is_null_texture(_t100) ? _U4{0u, 0u, 0u, 0u} : _U4{_t100.get_width(v3034), _t100.get_height(v3034), 0u, _t100.get_num_mip_levels()});
                        uint v3036 = v3035.x;
                        uint v3037 = v3035.y;
                        float v3038 = float(int(v3037));
                        float v3040 = float(int(v3036));
                        float v3042 = (v3038 * v2973);
                        bool v3043 = (v3038 == 0.0f);
                        bool v3044 = (v2973 == 0.0f);
                        bool v3045 = (v3043 || v3044);
                        float v3046 = (v3045 ? 0.0f : v3042);
                        uint v3047 = as_type<uint>(v3046);
                        float v3049 = (-1.0f + v3038);
                        uint v3050 = as_type<uint>(v3049);
                        float v3051 = (v3040 * v2969);
                        bool v3052 = (v3040 == 0.0f);
                        bool v3053 = (v2969 == 0.0f);
                        bool v3054 = (v3052 || v3053);
                        float v3055 = (v3054 ? 0.0f : v3051);
                        uint v3056 = as_type<uint>(v3055);
                        float v3058 = (v3040 * v2968);
                        bool v3060 = (v2968 == 0.0f);
                        bool v3061 = (v3052 || v3060);
                        float v3062 = (v3061 ? 0.0f : v3058);
                        uint v3063 = as_type<uint>(v3062);
                        float v3065 = (-1.0f + v3040);
                        uint v3066 = as_type<uint>(v3065);
                        float v3068 = (v3038 * v2972);
                        bool v3070 = (v2972 == 0.0f);
                        bool v3071 = (v3043 || v3070);
                        float v3072 = (v3071 ? 0.0f : v3068);
                        uint v3073 = as_type<uint>(v3072);
                        float v3075 = fmin(v3046, 0.0f);
                        float v3076 = fmax(v3046, 0.0f);
                        float v3077 = fmin(v3076, v3049);
                        float v3078 = fmax(v3075, v3077);
                        float v3079 = fmin(v3075, v3049);
                        uint v3081 = uint(v3047 & 2147483647u);
                        bool v3082 = (v3081 > 2139095040u);
                        uint v3087 = uint(v3050 & 2147483647u);
                        bool v3088 = (v3087 > 2139095040u);
                        bool v3090 = (v3082 || v3088);
                        float v3091 = (v3090 ? v3079 : v3078);
                        float v3094 = fmin(v3055, 0.0f);
                        float v3095 = fmax(v3055, 0.0f);
                        float v3096 = fmin(v3095, v3065);
                        float v3097 = fmax(v3094, v3096);
                        float v3098 = fmin(v3094, v3065);
                        uint v3100 = uint(v3056 & 2147483647u);
                        bool v3101 = (v3100 > 2139095040u);
                        uint v3106 = uint(v3066 & 2147483647u);
                        bool v3107 = (v3106 > 2139095040u);
                        bool v3109 = (v3101 || v3107);
                        float v3110 = (v3109 ? v3098 : v3097);
                        float v3113 = fmin(v3062, 0.0f);
                        float v3114 = fmax(v3062, 0.0f);
                        float v3115 = fmin(v3114, v3065);
                        float v3116 = fmax(v3113, v3115);
                        float v3117 = fmin(v3113, v3065);
                        uint v3119 = uint(v3063 & 2147483647u);
                        bool v3120 = (v3119 > 2139095040u);
                        bool v3128 = (v3120 || v3107);
                        float v3129 = (v3128 ? v3117 : v3116);
                        float v3132 = fmin(v3072, 0.0f);
                        float v3133 = fmax(v3072, 0.0f);
                        float v3134 = fmin(v3133, v3049);
                        float v3135 = fmax(v3132, v3134);
                        float v3136 = fmin(v3132, v3049);
                        uint v3138 = uint(v3073 & 2147483647u);
                        bool v3139 = (v3138 > 2139095040u);
                        bool v3147 = (v3139 || v3088);
                        float v3148 = (v3147 ? v3136 : v3135);
                        uint v3150 = uint(v3091);
                        uint v3151 = uint(v3110);
                        uint v3152 = uint(v3129);
                        uint v3153 = uint(v3148);
                        _U4 v3154 = _f4(_TEX(_T2fs, v2870).read(uint2(v3151, v3150), v3034));
                        float v3155 = as_type<float>(v3154.x);
                        uint v3156 = as_type<uint>(v3155);
                        _U4 v3157 = _f4(_TEX(_T2fs, v2870).read(uint2(v3152, v3150), v3034));
                        float v3158 = as_type<float>(v3157.x);
                        uint v3159 = as_type<uint>(v3158);
                        _U4 v3160 = _f4(_TEX(_T2fs, v2870).read(uint2(v3151, v3153), v3034));
                        float v3161 = as_type<float>(v3160.x);
                        uint v3162 = as_type<uint>(v3161);
                        _U4 v3163 = _f4(_TEX(_T2fs, v2870).read(uint2(v3152, v3153), v3034));
                        float v3164 = as_type<float>(v3163.x);
                        uint v3165 = as_type<uint>(v3164);
                        float v3167 = (v3020 - v2999);
                        float v3169 = (1.0f / v3167);
                        float v3171 = (v3020 * v3169);
                        bool v3172 = (v3020 == 0.0f);
                        bool v3173 = (v3169 == 0.0f);
                        bool v3174 = (v3172 || v3173);
                        float v3175 = (v3174 ? 0.0f : v3171);
                        float v3179 = fmin(v3158, v3155);
                        uint v3182 = uint(v3159 | v3156);
                        uint v3183 = uint(v3182 & 2147483647u);
                        bool v3184 = (v3183 == 0u);
                        float v3186 = as_type<float>(v3182);
                        float v3187 = (v3184 ? v3186 : v3179);
                        uint v3188 = as_type<uint>(v3187);
                        float v3191 = fmin(v3164, v3161);
                        uint v3194 = uint(v3165 | v3162);
                        uint v3195 = uint(v3194 & 2147483647u);
                        bool v3196 = (v3195 == 0u);
                        float v3198 = as_type<float>(v3194);
                        float v3199 = (v3196 ? v3198 : v3191);
                        float v3200 = fmin(v3199, v3187);
                        uint v3201 = as_type<uint>(v3199);
                        uint v3203 = uint(v3201 | v3188);
                        uint v3204 = uint(v3203 & 2147483647u);
                        bool v3205 = (v3204 == 0u);
                        float v3207 = as_type<float>(v3203);
                        float v3208 = (v3205 ? v3207 : v3200);
                        bool v3210 = (v3175 >= v3208);
                        bool v3212 = (v2492 && v3210);
                        bool v3213 = (v2489 && v3212);
                        uint v3214 = (v3213 ? 1u : 0u);
                        v3215 = v3214;
                    }
                } else {
                    v3215 = 1u;
                }
                bool v3231 = (0u == v3215);
                uint v3232 = uint(v1534 & 1u);
                bool v3234 = (v3232 == 0u);
                bool v3235 = (v2492 && v3231);
                bool v3236 = (v2489 && v3235);
                uint v3237 = (v3236 ? 1u : 0u);
                bool v3238 = (v2492 && v3234);
                bool v3239 = (v2489 && v3238);
                uint v3240 = (v3239 ? v3215 : v3237);
                uint v3241 = uint(v290 & 258u);
                bool v3243 = (258u == v3241);
                bool v3244 = (v2492 && v3243);
                bool v3245 = (v2489 && v3244);
                uint v3246 = (v3245 ? v2470 : v3240);
                v3247 = v3240;
                v3248 = v3246;
            }
            do {
                uint v3264 = uint(v290 & 2u);
                v3266 = (v3264 == 0u);
                if (v3266) {
                    v5914 = 1u;
                    v5915 = 1u;
                    v5916 = 1u;
                    v5917 = 1u;
                    v5919 = v3248;
                } else {
                    constant _Buf *_b101 = _BUF(v59);
                    _U4 v3273 = _U4{_ldc(_b101->p, _b101->meta, v678), 0u, 0u, 0u};
                    float v3274 = as_type<float>(v3273.x);
                    v3275 = as_type<uint>(v3274);
                    uint v3277 = uint(v290 >> 7u);
                    v3279 = (0u != v3248);
                    uint v3280 = uint(1u & v3277);
                    v3282 = (v3280 == 1u);
                    v3283 = (int(v3275) > int(4294967295u));
                    bool v3284 = (v3283 != true);
                    bool v3285 = (v3282 ? v3284 : true);
                    bool v3286 = (v3279 ? v3285 : true);
                    if (v3286) {
                        v5214 = v3248;
                    } else {
                        constant _Buf *_b102 = _BUF(v948);
                        _U4 v3291 = _U4{_ldc(_b102->p, _b102->meta, 10u * 16u), _ldc(_b102->p, _b102->meta, 10u * 16u + 4u), _ldc(_b102->p, _b102->meta, 10u * 16u + 8u), _ldc(_b102->p, _b102->meta, 10u * 16u + 12u)};
                        uint v3292 = v3291.x;
                        uint v3293 = v3291.y;
                        uint v3294 = v3291.z;
                        constant _Buf *_b103 = _BUF(v59);
                        _U4 v3302 = _U4{_ldc(_b103->p, _b103->meta, v102), 0u, 0u, 0u};
                        v3303 = as_type<float>(v3302.x);
                        uint v3305 = uint(v102 + 4u);
                        constant _Buf *_b104 = _BUF(v59);
                        _U4 v3306 = _U4{_ldc(_b104->p, _b104->meta, v3305), 0u, 0u, 0u};
                        float v3307 = as_type<float>(v3306.x);
                        v3308 = as_type<uint>(v3307);
                        float v3309 = as_type<float>(v3293);
                        float v3311 = (v3309 * v3309);
                        bool v3312 = (v3309 == 0.0f);
                        float v3315 = (v3312 ? 0.0f : v3311);
                        v3317 = (v3308 == 0u);
                        float v3318 = as_type<float>(v3292);
                        float v3320 = fma(v3318, v3318, v3315);
                        float v3322 = as_type<float>(v3294);
                        float v3324 = fma(v3322, v3322, v3320);
                        float v3326 = rsqrt(v3324);
                        float v3329 = (-0.0f - v3326);
                        float v3330 = (v3318 * v3329);
                        bool v3331 = (v3318 == 0.0f);
                        bool v3332 = (v3329 == 0.0f);
                        bool v3333 = (v3331 || v3332);
                        v3334 = (v3333 ? 0.0f : v3330);
                        float v3338 = (v3309 * v3329);
                        bool v3341 = (v3312 || v3332);
                        v3342 = (v3341 ? 0.0f : v3338);
                        float v3346 = (v3322 * v3329);
                        bool v3347 = (v3322 == 0.0f);
                        bool v3349 = (v3347 || v3332);
                        v3350 = (v3349 ? 0.0f : v3346);
                        if (v3317) {
                            v3467 = 4286578687u;
                        } else {
                            v3 = 0u;
                            v3352 = 0u;
                            v3353 = 4286578687u;
                            while (true) {
                                uint v3359 = uint(v3352 << 4u);
                                uint v3361 = uint(v3352 + 1u);
                                uint v3362 = uint(v3359 + v676);
                                constant _Buf *_b105 = _BUF(v59);
                                _U4 v3369 = _U4{_ldc(_b105->p, _b105->meta, v3362), 0u, 0u, 0u};
                                float v3370 = as_type<float>(v3369.x);
                                uint v3372 = uint(v3362 + 4u);
                                constant _Buf *_b106 = _BUF(v59);
                                _U4 v3373 = _U4{_ldc(_b106->p, _b106->meta, v3372), 0u, 0u, 0u};
                                float v3374 = as_type<float>(v3373.x);
                                uint v3376 = uint(v3362 + 8u);
                                constant _Buf *_b107 = _BUF(v59);
                                _U4 v3377 = _U4{_ldc(_b107->p, _b107->meta, v3376), 0u, 0u, 0u};
                                float v3378 = as_type<float>(v3377.x);
                                uint v3380 = uint(v3362 + 12u);
                                constant _Buf *_b108 = _BUF(v59);
                                _U4 v3381 = _U4{_ldc(_b108->p, _b108->meta, v3380), 0u, 0u, 0u};
                                float v3382 = as_type<float>(v3381.x);
                                float v3386 = (v3374 * v3303);
                                bool v3387 = (v3374 == 0.0f);
                                bool v3388 = (v3303 == 0.0f);
                                bool v3389 = (v3387 || v3388);
                                float v3390 = (v3389 ? 0.0f : v3386);
                                float v3394 = (v3370 * v3303);
                                bool v3395 = (v3370 == 0.0f);
                                bool v3397 = (v3395 || v3388);
                                float v3398 = (v3397 ? 0.0f : v3394);
                                float v3402 = (v3378 * v3303);
                                bool v3403 = (v3378 == 0.0f);
                                bool v3405 = (v3403 || v3388);
                                float v3406 = (v3405 ? 0.0f : v3402);
                                float v3408 = (v3390 * v838);
                                bool v3409 = (v3390 == 0.0f);
                                bool v3411 = (v3409 || v982);
                                float v3412 = (v3411 ? 0.0f : v3408);
                                float v3414 = (v3390 * v3342);
                                bool v3416 = (v3342 == 0.0f);
                                bool v3417 = (v3409 || v3416);
                                float v3418 = (v3417 ? 0.0f : v3414);
                                float v3420 = fma(v3398, v957, v3412);
                                float v3422 = fma(v3398, v3334, v3418);
                                float v3426 = fma(v3382, v3303, v3420);
                                float v3428 = fma(v3406, v3350, v3422);
                                float v3430 = fma(v3406, v986, v3426);
                                float v3432 = (1.0f / v3428);
                                bool v3435 = (0.0f < v3428);
                                float v3436 = (v3430 + v1144);
                                bool v3439 = (0.0f > v3436);
                                float v3440 = (-0.0f - v3436);
                                float v3441 = (v3440 * v3432);
                                bool v3442 = (v3440 == 0.0f);
                                bool v3443 = (v3432 == 0.0f);
                                bool v3444 = (v3442 || v3443);
                                float v3445 = (v3444 ? 0.0f : v3441);
                                uint v3446 = as_type<uint>(v3445);
                                float v3447 = as_type<float>(v3353);
                                float v3448 = fmax(v3447, v3445);
                                uint v3451 = uint(v3353 | v3446);
                                uint v3452 = uint(v3451 & 2147483647u);
                                bool v3453 = (v3452 == 0u);
                                uint v3454 = uint(v3353 & v3446);
                                float v3455 = as_type<float>(v3454);
                                float v3456 = (v3453 ? v3455 : v3448);
                                uint v3457 = as_type<uint>(v3456);
                                bool v3458 = (v3361 == v3308);
                                bool v3459 = (v3435 && v3439);
                                bool v3460 = (v3283 && v3459);
                                bool v3461 = (v3282 && v3460);
                                bool v3462 = (v3279 && v3461);
                                v3463 = (v3462 ? v3457 : v3353);
                                uint v3464 = uint(v3 + 1u);
                                bool v3465 = (v3464 >= 4096u);
                                bool v3466 = (v3458 || v3465);
                                if (v3466) {
                                    v3467 = v3463;
                                } else {
                                    v3 = v3464;
                                    v3352 = v3361;
                                    v3353 = v3463;
                                    continue;
                                }
                                break;
                            }
                        }
                        if (v3317) {
                            v3593 = 2139095039u;
                        } else {
                            v4 = 0u;
                            v3472 = 0u;
                            v3473 = 2139095039u;
                            while (true) {
                                uint v3479 = uint(v3472 << 4u);
                                uint v3481 = uint(v3472 + 1u);
                                uint v3482 = uint(v3479 + v676);
                                constant _Buf *_b109 = _BUF(v59);
                                _U4 v3489 = _U4{_ldc(_b109->p, _b109->meta, v3482), 0u, 0u, 0u};
                                float v3490 = as_type<float>(v3489.x);
                                uint v3492 = uint(v3482 + 4u);
                                constant _Buf *_b110 = _BUF(v59);
                                _U4 v3493 = _U4{_ldc(_b110->p, _b110->meta, v3492), 0u, 0u, 0u};
                                float v3494 = as_type<float>(v3493.x);
                                uint v3496 = uint(v3482 + 8u);
                                constant _Buf *_b111 = _BUF(v59);
                                _U4 v3497 = _U4{_ldc(_b111->p, _b111->meta, v3496), 0u, 0u, 0u};
                                float v3498 = as_type<float>(v3497.x);
                                uint v3500 = uint(v3482 + 12u);
                                constant _Buf *_b112 = _BUF(v59);
                                _U4 v3501 = _U4{_ldc(_b112->p, _b112->meta, v3500), 0u, 0u, 0u};
                                float v3502 = as_type<float>(v3501.x);
                                float v3506 = (v3494 * v3303);
                                bool v3507 = (v3494 == 0.0f);
                                bool v3508 = (v3303 == 0.0f);
                                bool v3509 = (v3507 || v3508);
                                float v3510 = (v3509 ? 0.0f : v3506);
                                float v3514 = (v3490 * v3303);
                                bool v3515 = (v3490 == 0.0f);
                                bool v3517 = (v3515 || v3508);
                                float v3518 = (v3517 ? 0.0f : v3514);
                                float v3522 = (v3498 * v3303);
                                bool v3523 = (v3498 == 0.0f);
                                bool v3525 = (v3523 || v3508);
                                float v3526 = (v3525 ? 0.0f : v3522);
                                float v3528 = (v3510 * v838);
                                bool v3529 = (v3510 == 0.0f);
                                bool v3531 = (v3529 || v982);
                                float v3532 = (v3531 ? 0.0f : v3528);
                                float v3534 = (v3510 * v3342);
                                bool v3536 = (v3342 == 0.0f);
                                bool v3537 = (v3529 || v3536);
                                float v3538 = (v3537 ? 0.0f : v3534);
                                float v3540 = fma(v3518, v957, v3532);
                                float v3542 = fma(v3518, v3334, v3538);
                                float v3546 = fma(v3502, v3303, v3540);
                                float v3548 = fma(v3526, v3350, v3542);
                                float v3550 = fma(v3526, v986, v3546);
                                float v3552 = (1.0f / v3548);
                                bool v3555 = (0.0f > v3548);
                                float v3556 = (v3550 + v1144);
                                bool v3559 = (0.0f < v3556);
                                float v3560 = (-0.0f - v3556);
                                float v3561 = (v3560 * v3552);
                                bool v3562 = (v3560 == 0.0f);
                                bool v3563 = (v3552 == 0.0f);
                                bool v3564 = (v3562 || v3563);
                                float v3565 = (v3564 ? 0.0f : v3561);
                                uint v3566 = as_type<uint>(v3565);
                                float v3567 = as_type<float>(v3473);
                                float v3568 = fmin(v3567, v3565);
                                uint v3571 = uint(v3473 | v3566);
                                uint v3572 = uint(v3571 & 2147483647u);
                                bool v3573 = (v3572 == 0u);
                                float v3575 = as_type<float>(v3571);
                                float v3576 = (v3573 ? v3575 : v3568);
                                uint v3577 = as_type<uint>(v3576);
                                float v3578 = as_type<float>(v3467);
                                bool v3579 = (v3565 < v3578);
                                bool v3580 = (v3481 == v3308);
                                bool v3581 = (v3283 && v3579);
                                bool v3582 = (v3282 && v3581);
                                bool v3583 = (v3279 && v3582);
                                uint v3584 = (v3583 ? v3473 : v3577);
                                bool v3585 = (v3555 && v3559);
                                bool v3586 = (v3283 && v3585);
                                bool v3587 = (v3282 && v3586);
                                bool v3588 = (v3279 && v3587);
                                v3589 = (v3588 ? v3584 : v3473);
                                uint v3590 = uint(v4 + 1u);
                                bool v3591 = (v3590 >= 4096u);
                                bool v3592 = (v3580 || v3591);
                                if (v3592) {
                                    v3593 = v3589;
                                } else {
                                    v4 = v3590;
                                    v3472 = v3481;
                                    v3473 = v3589;
                                    continue;
                                }
                                break;
                            }
                        }
                        v3599 = as_type<float>(v3593);
                        v3600 = (3.4028235e38f > v3599);
                        float v3601 = as_type<float>(v3467);
                        v3603 = (v3601 < v3599);
                        v3606 = (0.0f < v3599);
                        float v3608 = (v3599 * v3334);
                        bool v3609 = (v3599 == 0.0f);
                        bool v3610 = (v3334 == 0.0f);
                        bool v3611 = (v3609 || v3610);
                        v3612 = (v3611 ? 0.0f : v3608);
                        float v3615 = (v3599 * v3342);
                        v3617 = (v3342 == 0.0f);
                        bool v3618 = (v3609 || v3617);
                        v3619 = (v3618 ? 0.0f : v3615);
                        float v3622 = (v3599 * v3350);
                        bool v3624 = (v3350 == 0.0f);
                        bool v3625 = (v3609 || v3624);
                        v3626 = (v3625 ? 0.0f : v3622);
                        v3627 = as_type<uint>(v3626);
                        bool v3630 = (0.0f < v3601);
                        float v3632 = fma(v3601, v3334, v957);
                        uint v3633 = as_type<uint>(v3632);
                        v3634 = (v3630 ? v3633 : v958);
                        float v3636 = fma(v3601, v3342, v838);
                        uint v3637 = as_type<uint>(v3636);
                        v3638 = (v3630 ? v3637 : v839);
                        float v3640 = fma(v3601, v3350, v986);
                        uint v3641 = as_type<uint>(v3640);
                        v3642 = (v3630 ? v3641 : v987);
                        bool v3643 = (v3606 != true);
                        bool v3644 = (v3603 ? v3643 : true);
                        v3645 = (v3600 ? v3644 : true);
                        if (v3645) {
                            v5193 = v3627;
                            v5194 = 0u;
                        } else {
                            constant _Buf *_b113 = _BUF(v59);
                            _U4 v3652 = _U4{_ldc(_b113->p, _b113->meta, v677), 0u, 0u, 0u};
                            v3653 = as_type<float>(v3652.x);
                            uint v3655 = uint(v677 + 4u);
                            constant _Buf *_b114 = _BUF(v59);
                            _U4 v3656 = _U4{_ldc(_b114->p, _b114->meta, v3655), 0u, 0u, 0u};
                            v3657 = as_type<float>(v3656.x);
                            uint v3659 = uint(v677 + 8u);
                            constant _Buf *_b115 = _BUF(v59);
                            _U4 v3660 = _U4{_ldc(_b115->p, _b115->meta, v3659), 0u, 0u, 0u};
                            v3661 = as_type<float>(v3660.x);
                            constant _Buf *_b116 = _BUF(v59);
                            _U4 v3669 = _U4{_ldc(_b116->p, _b116->meta, v679), 0u, 0u, 0u};
                            v3670 = as_type<float>(v3669.x);
                            uint v3672 = uint(v679 + 4u);
                            constant _Buf *_b117 = _BUF(v59);
                            _U4 v3673 = _U4{_ldc(_b117->p, _b117->meta, v3672), 0u, 0u, 0u};
                            v3674 = as_type<float>(v3673.x);
                            uint v3676 = uint(v679 + 8u);
                            constant _Buf *_b118 = _BUF(v59);
                            _U4 v3677 = _U4{_ldc(_b118->p, _b118->meta, v3676), 0u, 0u, 0u};
                            float v3678 = as_type<float>(v3677.x);
                            uint v3680 = uint(v679 + 12u);
                            constant _Buf *_b119 = _BUF(v59);
                            _U4 v3681 = _U4{_ldc(_b119->p, _b119->meta, v3680), 0u, 0u, 0u};
                            v3682 = as_type<float>(v3681.x);
                            uint v3684 = uint(v679 + 16u);
                            constant _Buf *_b120 = _BUF(v59);
                            _U4 v3685 = _U4{_ldc(_b120->p, _b120->meta, v3684), 0u, 0u, 0u};
                            v3686 = as_type<float>(v3685.x);
                            uint v3688 = uint(v679 + 20u);
                            constant _Buf *_b121 = _BUF(v59);
                            _U4 v3689 = _U4{_ldc(_b121->p, _b121->meta, v3688), 0u, 0u, 0u};
                            float v3690 = as_type<float>(v3689.x);
                            uint v3692 = uint(v679 + 24u);
                            constant _Buf *_b122 = _BUF(v59);
                            _U4 v3693 = _U4{_ldc(_b122->p, _b122->meta, v3692), 0u, 0u, 0u};
                            v3694 = as_type<float>(v3693.x);
                            uint v3696 = uint(v679 + 28u);
                            constant _Buf *_b123 = _BUF(v59);
                            _U4 v3697 = _U4{_ldc(_b123->p, _b123->meta, v3696), 0u, 0u, 0u};
                            v3698 = as_type<float>(v3697.x);
                            constant _Buf *_b124 = _BUF(v59);
                            _U4 v3702 = _U4{_ldc(_b124->p, _b124->meta, v680), 0u, 0u, 0u};
                            float v3703 = as_type<float>(v3702.x);
                            float v3706 = (v957 - v3653);
                            v3709 = as_type<float>(v3634);
                            v3710 = (v3709 - v3653);
                            float v3713 = (v838 - v3657);
                            float v3716 = (v986 - v3661);
                            v3719 = as_type<float>(v3642);
                            v3720 = (v3719 - v3661);
                            v3722 = (v3706 + v3612);
                            v3725 = as_type<float>(v3638);
                            v3726 = (v3725 - v3657);
                            float v3729 = (v3678 * v3710);
                            bool v3730 = (v3678 == 0.0f);
                            v3731 = (v3710 == 0.0f);
                            bool v3732 = (v3730 || v3731);
                            float v3733 = (v3732 ? 0.0f : v3729);
                            v3735 = (v3713 + v3619);
                            v3736 = as_type<uint>(v3735);
                            v3737 = (v3716 + v3626);
                            float v3740 = (v3678 * v3722);
                            v3742 = (v3722 == 0.0f);
                            bool v3743 = (v3730 || v3742);
                            float v3744 = (v3743 ? 0.0f : v3740);
                            float v3747 = fma(v3690, v3726, v3733);
                            float v3750 = fma(v3690, v3735, v3744);
                            v3753 = fma(v3703, v3720, v3747);
                            v3754 = as_type<uint>(v3753);
                            v3756 = fma(v3703, v3737, v3750);
                            bool v3759 = (0.0f < v3753);
                            bool v3761 = (0.0f < v3756);
                            bool v3762 = (v3759 || v3761);
                            if (v3762) {
                                v5180 = 0u;
                                v5181 = 0u;
                            } else {
                                float v3765 = (v3657 - v3725);
                                float v3769 = (v3653 - v3709);
                                float v3773 = (v3661 - v3719);
                                float v3775 = (v3765 * v3342);
                                bool v3776 = (v3765 == 0.0f);
                                bool v3778 = (v3776 || v3617);
                                float v3779 = (v3778 ? 0.0f : v3775);
                                float v3781 = fma(v3769, v3334, v3779);
                                float v3783 = fma(v3773, v3350, v3781);
                                uint v3784 = as_type<uint>(v3783);
                                float v3787 = fmin(v3783, 0.0f);
                                float v3788 = fmax(v3783, 0.0f);
                                float v3789 = fmin(v3788, v3599);
                                float v3790 = fmax(v3787, v3789);
                                float v3791 = fmin(v3787, v3599);
                                uint v3793 = uint(v3784 & 2147483647u);
                                bool v3794 = (v3793 > 2139095040u);
                                uint v3799 = uint(v3593 & 2147483647u);
                                bool v3800 = (v3799 > 2139095040u);
                                bool v3802 = (v3794 || v3800);
                                float v3803 = (v3802 ? v3791 : v3790);
                                float v3805 = (-0.0f - v3803);
                                float v3806 = fma(v3805, v3342, v3765);
                                float v3809 = fma(v3805, v3334, v3769);
                                float v3812 = fma(v3805, v3350, v3773);
                                float v3814 = (v1144 * v1144);
                                v3815 = (v1144 == 0.0f);
                                float v3818 = (v3815 ? 0.0f : v3814);
                                float v3820 = (v3806 * v3806);
                                bool v3821 = (v3806 == 0.0f);
                                float v3824 = (v3821 ? 0.0f : v3820);
                                float v3826 = fma(v3809, v3809, v3824);
                                float v3828 = fma(v3812, v3812, v3826);
                                bool v3830 = (v3828 > v3818);
                                if (v3830) {
                                    float v3832 = (v3670 * v3710);
                                    bool v3833 = (v3670 == 0.0f);
                                    bool v3835 = (v3833 || v3731);
                                    float v3836 = (v3835 ? 0.0f : v3832);
                                    float v3839 = (v3674 * v3710);
                                    bool v3840 = (v3674 == 0.0f);
                                    bool v3842 = (v3840 || v3731);
                                    float v3843 = (v3842 ? 0.0f : v3839);
                                    float v3846 = (v3670 * v3722);
                                    bool v3849 = (v3833 || v3742);
                                    float v3850 = (v3849 ? 0.0f : v3846);
                                    constant _Buf *_b125 = _BUF(v59);
                                    _U4 v3858 = _U4{_ldc(_b125->p, _b125->meta, v649), 0u, 0u, 0u};
                                    v3859 = as_type<float>(v3858.x);
                                    float v3862 = fma(v3682, v3726, v3836);
                                    float v3865 = fma(v3686, v3726, v3843);
                                    float v3868 = (v3674 * v3722);
                                    bool v3871 = (v3840 || v3742);
                                    float v3872 = (v3871 ? 0.0f : v3868);
                                    float v3875 = fma(v3682, v3735, v3850);
                                    constant _Buf *_b126 = _BUF(v59);
                                    _U4 v3879 = _U4{_ldc(_b126->p, _b126->meta, v681), 0u, 0u, 0u};
                                    v3880 = as_type<float>(v3879.x);
                                    uint v3882 = uint(v681 + 4u);
                                    constant _Buf *_b127 = _BUF(v59);
                                    _U4 v3883 = _U4{_ldc(_b127->p, _b127->meta, v3882), 0u, 0u, 0u};
                                    v3884 = as_type<float>(v3883.x);
                                    uint v3886 = uint(v681 + 8u);
                                    constant _Buf *_b128 = _BUF(v59);
                                    _U4 v3887 = _U4{_ldc(_b128->p, _b128->meta, v3886), 0u, 0u, 0u};
                                    v3888 = as_type<float>(v3887.x);
                                    uint v3890 = uint(v681 + 12u);
                                    constant _Buf *_b129 = _BUF(v59);
                                    _U4 v3891 = _U4{_ldc(_b129->p, _b129->meta, v3890), 0u, 0u, 0u};
                                    v3892 = as_type<float>(v3891.x);
                                    uint v3894 = uint(v681 + 16u);
                                    constant _Buf *_b130 = _BUF(v59);
                                    _U4 v3895 = _U4{_ldc(_b130->p, _b130->meta, v3894), 0u, 0u, 0u};
                                    v3896 = as_type<float>(v3895.x);
                                    uint v3898 = uint(v681 + 20u);
                                    constant _Buf *_b131 = _BUF(v59);
                                    _U4 v3899 = _U4{_ldc(_b131->p, _b131->meta, v3898), 0u, 0u, 0u};
                                    v3900 = as_type<float>(v3899.x);
                                    uint v3902 = uint(v681 + 24u);
                                    constant _Buf *_b132 = _BUF(v59);
                                    _U4 v3903 = _U4{_ldc(_b132->p, _b132->meta, v3902), 0u, 0u, 0u};
                                    v3904 = as_type<float>(v3903.x);
                                    uint v3906 = uint(v681 + 28u);
                                    constant _Buf *_b133 = _BUF(v59);
                                    _U4 v3907 = _U4{_ldc(_b133->p, _b133->meta, v3906), 0u, 0u, 0u};
                                    v3908 = as_type<float>(v3907.x);
                                    uint v3910 = uint(v681 + 32u);
                                    constant _Buf *_b134 = _BUF(v59);
                                    _U4 v3911 = _U4{_ldc(_b134->p, _b134->meta, v3910), 0u, 0u, 0u};
                                    v3912 = as_type<float>(v3911.x);
                                    uint v3914 = uint(v681 + 36u);
                                    constant _Buf *_b135 = _BUF(v59);
                                    _U4 v3915 = _U4{_ldc(_b135->p, _b135->meta, v3914), 0u, 0u, 0u};
                                    v3916 = as_type<float>(v3915.x);
                                    uint v3918 = uint(v681 + 40u);
                                    constant _Buf *_b136 = _BUF(v59);
                                    _U4 v3919 = _U4{_ldc(_b136->p, _b136->meta, v3918), 0u, 0u, 0u};
                                    v3920 = as_type<float>(v3919.x);
                                    v3921 = as_type<uint>(v3920);
                                    uint v3922 = uint(v681 + 44u);
                                    constant _Buf *_b137 = _BUF(v59);
                                    _U4 v3923 = _U4{_ldc(_b137->p, _b137->meta, v3922), 0u, 0u, 0u};
                                    v3924 = as_type<float>(v3923.x);
                                    uint v3926 = uint(v681 + 48u);
                                    constant _Buf *_b138 = _BUF(v59);
                                    _U4 v3927 = _U4{_ldc(_b138->p, _b138->meta, v3926), 0u, 0u, 0u};
                                    v3928 = as_type<float>(v3927.x);
                                    uint v3930 = uint(v681 + 52u);
                                    constant _Buf *_b139 = _BUF(v59);
                                    _U4 v3931 = _U4{_ldc(_b139->p, _b139->meta, v3930), 0u, 0u, 0u};
                                    v3932 = as_type<float>(v3931.x);
                                    uint v3934 = uint(v681 + 56u);
                                    constant _Buf *_b140 = _BUF(v59);
                                    _U4 v3935 = _U4{_ldc(_b140->p, _b140->meta, v3934), 0u, 0u, 0u};
                                    v3936 = as_type<float>(v3935.x);
                                    uint v3938 = uint(v681 + 60u);
                                    constant _Buf *_b141 = _BUF(v59);
                                    _U4 v3939 = _U4{_ldc(_b141->p, _b141->meta, v3938), 0u, 0u, 0u};
                                    v3940 = as_type<float>(v3939.x);
                                    v3943 = fma(v3694, v3720, v3862);
                                    v3944 = as_type<uint>(v3943);
                                    v3946 = fma(v3698, v3720, v3865);
                                    v3947 = as_type<uint>(v3946);
                                    float v3949 = fma(v3686, v3735, v3872);
                                    v3952 = fma(v3694, v3737, v3875);
                                    uint v3955 = uint(v3275 >> 6u);
                                    float v3957 = (v3943 * v3943);
                                    v3958 = (v3943 == 0.0f);
                                    float v3961 = (v3958 ? 0.0f : v3957);
                                    uint v3963 = uint(1u & v3955);
                                    v3966 = fma(v3698, v3737, v3949);
                                    float v3968 = fma(v3946, v3946, v3961);
                                    v3972 = (v3859 == 1.0f);
                                    v3973 = fma(v3753, v3753, v3968);
                                    v3975 = (v3963 == 1u);
                                    float v3976 = sqrt(v3973);
                                    v3977 = as_type<uint>(v3976);
                                    bool v3978 = (v3976 >= v1144);
                                    if (v3978) {
                                        float v3980 = (v3892 * v3943);
                                        bool v3981 = (v3892 == 0.0f);
                                        bool v3983 = (v3981 || v3958);
                                        float v3984 = (v3983 ? 0.0f : v3980);
                                        float v3987 = (v3880 * v3943);
                                        v3988 = (v3880 == 0.0f);
                                        bool v3990 = (v3988 || v3958);
                                        float v3991 = (v3990 ? 0.0f : v3987);
                                        float v3994 = (v3884 * v3943);
                                        bool v3995 = (v3884 == 0.0f);
                                        bool v3997 = (v3995 || v3958);
                                        float v3998 = (v3997 ? 0.0f : v3994);
                                        float v4001 = fma(v3908, v3946, v3984);
                                        float v4004 = fma(v3896, v3946, v3991);
                                        float v4007 = fma(v3900, v3946, v3998);
                                        float v4010 = fma(v3924, v3753, v4001);
                                        float v4013 = fma(v3912, v3753, v4004);
                                        float v4016 = fma(v3916, v3753, v4007);
                                        float v4019 = (v3940 + v4010);
                                        float v4023 = (-1.0f - v3920);
                                        uint v4024 = as_type<uint>(v4023);
                                        float v4026 = (v3928 + v4013);
                                        v4027 = as_type<uint>(v4026);
                                        float v4029 = (v3932 + v4016);
                                        float v4031 = (1.0f / v4019);
                                        bool v4036 = (v3606 && v3975);
                                        bool v4037 = (v3603 && v4036);
                                        bool v4038 = (v3600 && v4037);
                                        bool v4039 = (v3283 && v4038);
                                        bool v4040 = (v3282 && v4039);
                                        bool v4041 = (v3279 && v4040);
                                        v4042 = (v4041 ? v4024 : v3921);
                                        float v4045 = (-0.0f - v3936);
                                        v4046 = (v4041 ? v4045 : v3936);
                                        float v4048 = (v4026 * v4031);
                                        bool v4049 = (v4026 == 0.0f);
                                        bool v4050 = (v4031 == 0.0f);
                                        bool v4051 = (v4049 || v4050);
                                        float v4052 = (v4051 ? 0.0f : v4048);
                                        v4053 = (v4052 * 0.5f);
                                        float v4055 = (v4029 * v4031);
                                        bool v4056 = (v4029 == 0.0f);
                                        bool v4058 = (v4056 || v4050);
                                        float v4059 = (v4058 ? 0.0f : v4055);
                                        v4060 = (v4059 * 0.5f);
                                        if (v3972) {
                                            float v4062 = (v3753 + v1144);
                                            float v4066 = fma(v3880, v1144, v3892);
                                            uint v4067 = as_type<uint>(v4066);
                                            float v4068 = as_type<float>(v4042);
                                            float v4069 = fma(v4062, v4068, v4046);
                                            float v4073 = fma(v4066, -0.5f, 0.5f);
                                            uint v4074 = as_type<uint>(v4073);
                                            float v4077 = fma(v3900, v1144, v3908);
                                            uint v4078 = as_type<uint>(v4077);
                                            float v4080 = fma(v3904, v3946, v4069);
                                            float v4082 = (v4073 + v4053);
                                            uint v4083 = as_type<uint>(v4082);
                                            float v4086 = fma(v4077, -0.5f, 0.5f);
                                            uint v4087 = as_type<uint>(v4086);
                                            float v4089 = fma(v3888, v3943, v4080);
                                            uint v4090 = as_type<uint>(v4089);
                                            v4177 = v4090;
                                            v4178 = v4078;
                                            v4179 = v4067;
                                            v4180 = v4083;
                                            v4181 = v4074;
                                            v4182 = v3944;
                                            v4183 = v4087;
                                            v4185 = v4027;
                                            v4186 = v3736;
                                        } else {
                                            float v4092 = (1.0f / v3900);
                                            float v4094 = (v3753 * v1144);
                                            bool v4095 = (v3753 == 0.0f);
                                            bool v4097 = (v4095 || v3815);
                                            float v4098 = (v4097 ? 0.0f : v4094);
                                            float v4100 = (v3946 * v1144);
                                            bool v4101 = (v3946 == 0.0f);
                                            bool v4103 = (v4101 || v3815);
                                            float v4104 = (v4103 ? 0.0f : v4100);
                                            float v4106 = rsqrt(v3973);
                                            float v4108 = (-0.0f - v4092);
                                            float v4109 = (v3753 * v4108);
                                            bool v4111 = (v4108 == 0.0f);
                                            bool v4112 = (v4095 || v4111);
                                            float v4113 = (v4112 ? 0.0f : v4109);
                                            float v4116 = (v3880 * v4092);
                                            bool v4118 = (v4092 == 0.0f);
                                            bool v4119 = (v3988 || v4118);
                                            float v4120 = (v4119 ? 0.0f : v4116);
                                            float v4122 = (1.0f / v4113);
                                            uint v4123 = as_type<uint>(v4122);
                                            float v4124 = (-0.0f - v4098);
                                            float v4125 = fma(v4124, v4106, v3753);
                                            float v4127 = (v3943 * v1144);
                                            bool v4130 = (v3958 || v3815);
                                            float v4131 = (v4130 ? 0.0f : v4127);
                                            uint v4132 = as_type<uint>(v4131);
                                            float v4133 = (-0.0f - v4104);
                                            float v4134 = fma(v4133, v4106, v3946);
                                            float v4136 = as_type<float>(v4042);
                                            float v4137 = fma(v4125, v4136, v4046);
                                            float v4140 = (0.5f * v4120);
                                            bool v4142 = (v4120 == 0.0f);
                                            float v4144 = (v4142 ? 0.0f : v4140);
                                            float v4146 = (-0.0f - v4131);
                                            float v4147 = fma(v4146, v4106, v3943);
                                            uint v4148 = as_type<uint>(v4147);
                                            float v4149 = (v1144 * v4122);
                                            bool v4151 = (v4122 == 0.0f);
                                            bool v4152 = (v3815 || v4151);
                                            float v4153 = (v4152 ? 0.0f : v4149);
                                            uint v4154 = as_type<uint>(v4153);
                                            float v4156 = fma(v3904, v4134, v4137);
                                            float v4158 = (-0.0f - v4144);
                                            float v4160 = fma(v4158, v4153, 0.5f);
                                            uint v4161 = as_type<uint>(v4160);
                                            float v4164 = fma(v4153, -0.5f, 0.5f);
                                            uint v4165 = as_type<uint>(v4164);
                                            float v4167 = fma(v3888, v4147, v4156);
                                            uint v4168 = as_type<uint>(v4167);
                                            float v4169 = (v4153 * v4120);
                                            bool v4170 = (v4153 == 0.0f);
                                            bool v4172 = (v4170 || v4142);
                                            float v4173 = (v4172 ? 0.0f : v4169);
                                            uint v4174 = as_type<uint>(v4173);
                                            float v4175 = (v4160 + v4053);
                                            uint v4176 = as_type<uint>(v4175);
                                            v4177 = v4168;
                                            v4178 = v4154;
                                            v4179 = v4174;
                                            v4180 = v4176;
                                            v4181 = v4161;
                                            v4182 = v4148;
                                            v4183 = v4165;
                                            v4185 = v4123;
                                            v4186 = v4132;
                                        }
                                        float v4188 = as_type<float>(v4183);
                                        float v4189 = (v4188 - v4060);
                                        uint v4190 = as_type<uint>(v4189);
                                        v4191 = v4177;
                                        v4192 = v4178;
                                        v4193 = v4179;
                                        v4194 = v4180;
                                        v4195 = v4190;
                                        v4196 = v4181;
                                        v4197 = v4182;
                                        v4198 = v4183;
                                        v4200 = v4185;
                                        v4201 = v4186;
                                        v4203 = 4294967295u;
                                    } else {
                                        v4191 = 0u;
                                        v4192 = 0u;
                                        v4193 = 0u;
                                        v4194 = 0u;
                                        v4195 = 0u;
                                        v4196 = v3754;
                                        v4197 = v3944;
                                        v4198 = v3947;
                                        v4200 = v3977;
                                        v4201 = v3736;
                                        v4203 = 0u;
                                    }
                                    bool v4204 = (4294967295u == v4203);
                                    if (v4204) {
                                        float v4205 = (v3952 * v3952);
                                        v4206 = (v3952 == 0.0f);
                                        float v4209 = (v4206 ? 0.0f : v4205);
                                        float v4211 = fma(v3966, v3966, v4209);
                                        v4213 = fma(v3756, v3756, v4211);
                                        float v4215 = sqrt(v4213);
                                        bool v4217 = (v4215 >= v1144);
                                        if (v4217) {
                                            float v4219 = (v3892 * v3952);
                                            bool v4220 = (v3892 == 0.0f);
                                            bool v4222 = (v4220 || v4206);
                                            float v4223 = (v4222 ? 0.0f : v4219);
                                            float v4226 = (v3880 * v3952);
                                            v4227 = (v3880 == 0.0f);
                                            bool v4229 = (v4227 || v4206);
                                            float v4230 = (v4229 ? 0.0f : v4226);
                                            float v4233 = (v3884 * v3952);
                                            bool v4234 = (v3884 == 0.0f);
                                            bool v4236 = (v4234 || v4206);
                                            float v4237 = (v4236 ? 0.0f : v4233);
                                            float v4241 = (-1.0f - v3920);
                                            uint v4242 = as_type<uint>(v4241);
                                            float v4244 = fma(v3908, v3966, v4223);
                                            float v4247 = fma(v3896, v3966, v4230);
                                            float v4250 = fma(v3900, v3966, v4237);
                                            float v4253 = fma(v3924, v3756, v4244);
                                            float v4256 = fma(v3912, v3756, v4247);
                                            float v4259 = fma(v3916, v3756, v4250);
                                            float v4262 = (v3940 + v4253);
                                            float v4265 = (v3928 + v4256);
                                            float v4268 = (v3932 + v4259);
                                            bool v4273 = (v3606 && v3975);
                                            bool v4274 = (v3603 && v4273);
                                            bool v4275 = (v3600 && v4274);
                                            bool v4276 = (v3283 && v4275);
                                            bool v4277 = (v3282 && v4276);
                                            bool v4278 = (v3279 && v4277);
                                            v4279 = (v4278 ? v4242 : v3921);
                                            float v4280 = (1.0f / v4262);
                                            float v4284 = (-0.0f - v3936);
                                            v4285 = (v4278 ? v4284 : v3936);
                                            float v4287 = (v4265 * v4280);
                                            bool v4288 = (v4265 == 0.0f);
                                            bool v4289 = (v4280 == 0.0f);
                                            bool v4290 = (v4288 || v4289);
                                            float v4291 = (v4290 ? 0.0f : v4287);
                                            v4292 = (v4291 * 0.5f);
                                            float v4294 = (v4268 * v4280);
                                            bool v4295 = (v4268 == 0.0f);
                                            bool v4297 = (v4295 || v4289);
                                            float v4298 = (v4297 ? 0.0f : v4294);
                                            v4299 = (v4298 * 0.5f);
                                            if (v3972) {
                                                float v4301 = (v3756 + v1144);
                                                float v4305 = fma(v3880, v1144, v3892);
                                                uint v4306 = as_type<uint>(v4305);
                                                float v4307 = as_type<float>(v4279);
                                                float v4308 = fma(v4301, v4307, v4285);
                                                float v4312 = fma(v3900, v1144, v3908);
                                                uint v4313 = as_type<uint>(v4312);
                                                float v4316 = fma(v4305, -0.5f, 0.5f);
                                                float v4319 = fma(v3904, v3966, v4308);
                                                float v4323 = fma(v4312, -0.5f, 0.5f);
                                                uint v4324 = as_type<uint>(v4323);
                                                float v4325 = (v4316 + v4292);
                                                uint v4326 = as_type<uint>(v4325);
                                                float v4328 = fma(v3888, v3952, v4319);
                                                uint v4329 = as_type<uint>(v4328);
                                                v4417 = v4324;
                                                v4420 = v4329;
                                                v4421 = v4306;
                                                v4422 = v4313;
                                                v4424 = v4326;
                                            } else {
                                                float v4331 = (1.0f / v3900);
                                                float v4333 = (v3756 * v1144);
                                                bool v4334 = (v3756 == 0.0f);
                                                bool v4336 = (v4334 || v3815);
                                                float v4337 = (v4336 ? 0.0f : v4333);
                                                float v4339 = (v3966 * v1144);
                                                bool v4340 = (v3966 == 0.0f);
                                                bool v4342 = (v4340 || v3815);
                                                float v4343 = (v4342 ? 0.0f : v4339);
                                                float v4345 = rsqrt(v4213);
                                                float v4347 = (-0.0f - v4331);
                                                float v4348 = (v3756 * v4347);
                                                bool v4350 = (v4347 == 0.0f);
                                                bool v4351 = (v4334 || v4350);
                                                float v4352 = (v4351 ? 0.0f : v4348);
                                                float v4355 = (v3880 * v4331);
                                                bool v4357 = (v4331 == 0.0f);
                                                bool v4358 = (v4227 || v4357);
                                                float v4359 = (v4358 ? 0.0f : v4355);
                                                float v4361 = (1.0f / v4352);
                                                float v4363 = (-0.0f - v4337);
                                                float v4364 = fma(v4363, v4345, v3756);
                                                float v4366 = (v3952 * v1144);
                                                bool v4369 = (v4206 || v3815);
                                                float v4370 = (v4369 ? 0.0f : v4366);
                                                float v4372 = (-0.0f - v4343);
                                                float v4373 = fma(v4372, v4345, v3966);
                                                float v4375 = as_type<float>(v4279);
                                                float v4376 = fma(v4364, v4375, v4285);
                                                float v4379 = (0.5f * v4359);
                                                bool v4381 = (v4359 == 0.0f);
                                                float v4383 = (v4381 ? 0.0f : v4379);
                                                float v4385 = (-0.0f - v4370);
                                                float v4386 = fma(v4385, v4345, v3952);
                                                float v4388 = (v1144 * v4361);
                                                bool v4390 = (v4361 == 0.0f);
                                                bool v4391 = (v3815 || v4390);
                                                float v4392 = (v4391 ? 0.0f : v4388);
                                                uint v4393 = as_type<uint>(v4392);
                                                float v4395 = fma(v3904, v4373, v4376);
                                                float v4397 = (-0.0f - v4383);
                                                float v4399 = fma(v4397, v4392, 0.5f);
                                                float v4403 = fma(v4392, -0.5f, 0.5f);
                                                uint v4404 = as_type<uint>(v4403);
                                                float v4406 = fma(v3888, v4386, v4395);
                                                uint v4407 = as_type<uint>(v4406);
                                                float v4408 = (v4392 * v4359);
                                                bool v4409 = (v4392 == 0.0f);
                                                bool v4411 = (v4409 || v4381);
                                                float v4412 = (v4411 ? 0.0f : v4408);
                                                uint v4413 = as_type<uint>(v4412);
                                                float v4414 = (v4399 + v4292);
                                                uint v4415 = as_type<uint>(v4414);
                                                v4417 = v4404;
                                                v4420 = v4407;
                                                v4421 = v4413;
                                                v4422 = v4393;
                                                v4424 = v4415;
                                            }
                                            float v4428 = as_type<float>(v4417);
                                            float v4429 = (v4428 - v4299);
                                            uint v4430 = as_type<uint>(v4429);
                                            v4435 = v4420;
                                            v4436 = v4421;
                                            v4437 = v4422;
                                            v4439 = v4430;
                                            v4440 = v4424;
                                            v4441 = 4294967295u;
                                        } else {
                                            v4435 = 0u;
                                            v4436 = 0u;
                                            v4437 = 0u;
                                            v4439 = 0u;
                                            v4440 = 0u;
                                            v4441 = 0u;
                                        }
                                    } else {
                                        v4435 = v4196;
                                        v4436 = v4197;
                                        v4437 = v4198;
                                        v4439 = v4200;
                                        v4440 = v4201;
                                        v4441 = 0u;
                                    }
                                    bool v4444 = (4294967295u == v4441);
                                    if (v4444) {
                                        constant _Buf *_b142 = _BUF(v59);
                                        _U4 v4451 = _U4{_ldc(_b142->p, _b142->meta, v682), 0u, 0u, 0u};
                                        float v4452 = as_type<float>(v4451.x);
                                        uint v4453 = as_type<uint>(v4452);
                                        uint v4454 = uint(v682 + 4u);
                                        constant _Buf *_b143 = _BUF(v59);
                                        _U4 v4455 = _U4{_ldc(_b143->p, _b143->meta, v4454), 0u, 0u, 0u};
                                        float v4456 = as_type<float>(v4455.x);
                                        uint v4457 = as_type<uint>(v4456);
                                        float v4458 = as_type<float>(v4435);
                                        float v4459 = (1.0f / v4458);
                                        v4462 = as_type<float>(v4191);
                                        v4463 = (v4458 - v4462);
                                        float v4465 = as_type<float>(v4440);
                                        v4466 = as_type<float>(v4194);
                                        v4467 = (v4465 - v4466);
                                        float v4469 = as_type<float>(v4439);
                                        v4470 = as_type<float>(v4195);
                                        v4471 = (v4469 - v4470);
                                        float v4473 = as_type<float>(v4436);
                                        v4474 = as_type<float>(v4193);
                                        v4475 = (v4473 - v4474);
                                        v4478 = (1.0f / v4462);
                                        float v4480 = as_type<float>(v4437);
                                        v4481 = as_type<float>(v4192);
                                        v4482 = (v4480 - v4481);
                                        v4484 = (v4459 - v4478);
                                        v4486 = (v4457 == 0u);
                                        v4487 = (v4453 != 0u);
                                        v4489 = uint(v4453 << 5u);
                                        v4492 = uint(v4457 << 5u);
                                        v5 = 0u;
                                        v4496 = 0u;
                                        v4497 = 1u;
                                        while (true) {
                                            v4508 = (v4496 > 3u);
                                            v4509 = (0u != v4497);
                                            v4510 = (v4496 != 0u);
                                            bool v4511 = (v4508 || v4510);
                                            bool v4512 = (v4509 ? v4511 : v4508);
                                            if (v4512) {
                                                v5180 = v4497;
                                                v5181 = 1u;
                                            } else {
                                                do {
                                                    float v4513 = float(v4496);
                                                    v4515 = uint(v4496 + 1u);
                                                    float v4516 = float(v4515);
                                                    float v4519 = (0.25f * v4513);
                                                    bool v4521 = (v4513 == 0.0f);
                                                    v4523 = (v4521 ? 0.0f : v4519);
                                                    float v4526 = (0.25f * v4516);
                                                    bool v4528 = (v4516 == 0.0f);
                                                    v4530 = (v4528 ? 0.0f : v4526);
                                                    bool v4532 = (v4510 != true);
                                                    v4533 = (v4509 ? v4532 : true);
                                                    bool v4534 = (v3972 ? false : v4533);
                                                    if (v4534) {
                                                        float v4538 = fma(v4484, v4523, v4478);
                                                        float v4540 = (1.0f / v4538);
                                                        v4541 = as_type<uint>(v4540);
                                                        if (v4533) {
                                                            float v4549 = fma(v4484, v4530, v4478);
                                                            float v4551 = (1.0f / v4549);
                                                            uint v4552 = as_type<uint>(v4551);
                                                            v4553 = v4541;
                                                            v4554 = v4552;
                                                            break;
                                                        } else {
                                                            v4544 = v4541;
                                                        }
                                                    } else {
                                                        float v4536 = fma(v4523, v4463, v4462);
                                                        v4537 = as_type<uint>(v4536);
                                                        v4544 = v4537;
                                                    }
                                                    float v4546 = fma(v4530, v4463, v4462);
                                                    uint v4547 = as_type<uint>(v4546);
                                                    v4553 = v4544;
                                                    v4554 = v4547;
                                                } while (false);
                                                float v4555 = as_type<float>(v4553);
                                                float v4556 = as_type<float>(v4554);
                                                float v4557 = fmin(v4555, v4556);
                                                uint v4560 = uint(v4553 | v4554);
                                                uint v4561 = uint(v4560 & 2147483647u);
                                                bool v4562 = (v4561 == 0u);
                                                float v4564 = as_type<float>(v4560);
                                                float v4565 = (v4562 ? v4564 : v4557);
                                                uint v4566 = as_type<uint>(v4565);
                                                float v4569 = fmax(v4555, v4556);
                                                uint v4575 = uint(v4553 & v4554);
                                                float v4576 = as_type<float>(v4575);
                                                float v4577 = (v4562 ? v4576 : v4569);
                                                uint v4578 = as_type<uint>(v4577);
                                                float v4580 = fma(v4530, v4467, v4466);
                                                uint v4581 = as_type<uint>(v4580);
                                                float v4583 = fma(v4530, v4475, v4474);
                                                float v4586 = fma(v4530, v4471, v4470);
                                                uint v4587 = as_type<uint>(v4586);
                                                float v4589 = fma(v4530, v4482, v4481);
                                                bool v4594 = (v3606 && v3975);
                                                bool v4595 = (v3603 && v4594);
                                                bool v4596 = (v3600 && v4595);
                                                bool v4597 = (v3283 && v4596);
                                                bool v4598 = (v3282 && v4597);
                                                bool v4599 = (v3279 && v4598);
                                                v4600 = (v4599 ? v4566 : v4578);
                                                float v4602 = fma(v4523, v4467, v4466);
                                                uint v4603 = as_type<uint>(v4602);
                                                float v4605 = fma(v4523, v4475, v4474);
                                                float v4608 = fma(v4523, v4471, v4470);
                                                uint v4609 = as_type<uint>(v4608);
                                                float v4611 = fma(v4523, v4482, v4481);
                                                float v4613 = (v4583 + v4580);
                                                uint v4614 = as_type<uint>(v4613);
                                                float v4615 = (v4589 + v4586);
                                                uint v4616 = as_type<uint>(v4615);
                                                float v4617 = (v4605 + v4602);
                                                uint v4618 = as_type<uint>(v4617);
                                                float v4619 = fmin(v4602, v4580);
                                                uint v4622 = uint(v4603 | v4581);
                                                uint v4623 = uint(v4622 & 2147483647u);
                                                bool v4624 = (v4623 == 0u);
                                                float v4626 = as_type<float>(v4622);
                                                v4627 = (v4624 ? v4626 : v4619);
                                                float v4629 = (v4611 + v4608);
                                                uint v4630 = as_type<uint>(v4629);
                                                float v4631 = fmin(v4608, v4586);
                                                uint v4634 = uint(v4609 | v4587);
                                                uint v4635 = uint(v4634 & 2147483647u);
                                                bool v4636 = (v4635 == 0u);
                                                float v4638 = as_type<float>(v4634);
                                                v4639 = (v4636 ? v4638 : v4631);
                                                float v4641 = fmax(v4617, v4613);
                                                uint v4644 = uint(v4618 | v4614);
                                                uint v4645 = uint(v4644 & 2147483647u);
                                                bool v4646 = (v4645 == 0u);
                                                uint v4647 = uint(v4618 & v4614);
                                                float v4648 = as_type<float>(v4647);
                                                v4649 = (v4646 ? v4648 : v4641);
                                                float v4651 = fmax(v4629, v4615);
                                                uint v4654 = uint(v4630 | v4616);
                                                uint v4655 = uint(v4654 & 2147483647u);
                                                bool v4656 = (v4655 == 0u);
                                                uint v4657 = uint(v4630 & v4616);
                                                float v4658 = as_type<float>(v4657);
                                                v4659 = (v4656 ? v4658 : v4651);
                                                v4661 = (v4649 - v4627);
                                                v4663 = (v4659 - v4639);
                                                bool v4667 = (v4486 && v4533);
                                                if (v4667) {
                                                    bool v4747 = (v4487 ? false : true);
                                                    uint v4748 = uint(v5 + 1u);
                                                    bool v4749 = (v4748 < 4096u);
                                                    bool v4750 = (v4747 && v4749);
                                                    if (v4750) {
                                                        v5 = v4748;
                                                        v4496 = v4515;
                                                        continue;
                                                    } else {
                                                        float v4752 = as_type<float>(v4600);
                                                        float v4753 = fmax(1e-5f, v4752);
                                                        uint v4756 = uint(925353388u | v4600);
                                                        uint v4757 = uint(v4756 & 2147483647u);
                                                        bool v4758 = (v4757 == 0u);
                                                        uint v4759 = uint(925353388u & v4600);
                                                        float v4760 = as_type<float>(v4759);
                                                        float v4761 = (v4758 ? v4760 : v4753);
                                                        uint v4765 = uint(v4489 >> 5u);
                                                        _T2fs _t144 = _TEX(_T2fs, v4765);
                                                        _U4 v4768 = (is_null_texture(_t144) ? _U4{0u, 0u, 0u, 0u} : _U4{_t144.get_width(0u), _t144.get_height(0u), 0u, _t144.get_num_mip_levels()});
                                                        uint v4769 = v4768.x;
                                                        uint v4770 = v4768.y;
                                                        uint v4771 = v4768.w;
                                                        uint v4772 = uint(v4769 - 1u);
                                                        uint v4773 = uint(v4770 - 1u);
                                                        uint v4775 = uint(v4771 - 1u);
                                                        uint v4776 = uint(v4772 << 30u);
                                                        uint v4777 = uint(v4772 >> 2u);
                                                        uint v4778 = uint(v4777 & 16383u);
                                                        uint v4779 = uint(v4773 << 14u);
                                                        uint v4780 = uint(v4778 | v4779);
                                                        uint v4781 = uint(v4775 << 16u);
                                                        uint v4782 = uint(2415923116u | v4781);
                                                        float v4784 = (v3859 * v4761);
                                                        bool v4785 = (v3859 == 0.0f);
                                                        bool v4786 = (v4761 == 0.0f);
                                                        bool v4787 = (v4785 || v4786);
                                                        float v4788 = (v4787 ? 0.0f : v4784);
                                                        float v4790 = (1.0f / v4788);
                                                        uint v4791 = as_type<uint>(v4790);
                                                        v4793 = v4776;
                                                        v4794 = v4780;
                                                        v4795 = v4782;
                                                        v4801 = v4791;
                                                        v4911 = v4765;
                                                    }
                                                } else {
                                                    float v4669 = as_type<float>(v4600);
                                                    float v4670 = fmax(1e-5f, v4669);
                                                    uint v4673 = uint(925353388u | v4600);
                                                    uint v4674 = uint(v4673 & 2147483647u);
                                                    bool v4675 = (v4674 == 0u);
                                                    uint v4676 = uint(925353388u & v4600);
                                                    float v4677 = as_type<float>(v4676);
                                                    float v4678 = (v4675 ? v4677 : v4670);
                                                    constant _Buf *_b145 = _BUF(v2480);
                                                    _U4 v4685 = _U4{_ldc(_b145->p, _b145->meta, 8u), 0u, 0u, 0u};
                                                    float v4686 = as_type<float>(v4685.x);
                                                    constant _Buf *_b146 = _BUF(v2480);
                                                    _U4 v4689 = _U4{_ldc(_b146->p, _b146->meta, 12u), 0u, 0u, 0u};
                                                    float v4690 = as_type<float>(v4689.x);
                                                    constant _Buf *_b147 = _BUF(v2480);
                                                    _U4 v4693 = _U4{_ldc(_b147->p, _b147->meta, 16u), 0u, 0u, 0u};
                                                    float v4694 = as_type<float>(v4693.x);
                                                    uint v4702 = uint(v4492 >> 5u);
                                                    _T2fs _t148 = _TEX(_T2fs, v4702);
                                                    _U4 v4705 = (is_null_texture(_t148) ? _U4{0u, 0u, 0u, 0u} : _U4{_t148.get_width(0u), _t148.get_height(0u), 0u, _t148.get_num_mip_levels()});
                                                    uint v4706 = v4705.x;
                                                    uint v4707 = v4705.y;
                                                    uint v4708 = v4705.w;
                                                    uint v4709 = uint(v4706 - 1u);
                                                    uint v4710 = uint(v4707 - 1u);
                                                    uint v4712 = uint(v4708 - 1u);
                                                    uint v4713 = uint(v4709 << 30u);
                                                    uint v4714 = uint(v4709 >> 2u);
                                                    uint v4715 = uint(v4714 & 16383u);
                                                    uint v4716 = uint(v4710 << 14u);
                                                    uint v4717 = uint(v4715 | v4716);
                                                    uint v4718 = uint(v4712 << 16u);
                                                    uint v4719 = uint(2415923116u | v4718);
                                                    float v4721 = (v3859 * v4678);
                                                    bool v4722 = (v3859 == 0.0f);
                                                    bool v4723 = (v4678 == 0.0f);
                                                    bool v4724 = (v4722 || v4723);
                                                    float v4725 = (v4724 ? 0.0f : v4721);
                                                    float v4727 = (1.0f / v4725);
                                                    float v4730 = (-0.0f - v4727);
                                                    float v4732 = fma(v4694, v4730, v4686);
                                                    float v4735 = (v4732 - v4690);
                                                    float v4737 = (1.0f / v4735);
                                                    float v4739 = (v4732 * v4737);
                                                    bool v4740 = (v4732 == 0.0f);
                                                    bool v4741 = (v4737 == 0.0f);
                                                    bool v4742 = (v4740 || v4741);
                                                    float v4743 = (v4742 ? 0.0f : v4739);
                                                    uint v4744 = as_type<uint>(v4743);
                                                    v4793 = v4713;
                                                    v4794 = v4717;
                                                    v4795 = v4719;
                                                    v4801 = v4744;
                                                    v4911 = v4702;
                                                }
                                                uint v4805 = uint(v4795 >> 16u);
                                                uint v4811 = uint(v4805 & 15u);
                                                uint v4816 = uint(v4794 >> 14u);
                                                uint v4822 = uint(v4816 & 65535u);
                                                uint v4824 = uint(v4811 + 1u);
                                                uint v4825 = uint(v4822 + 1u);
                                                uint v4827 = uint(v4824 & 255u);
                                                float v4828 = float(v4827);
                                                uint v4833 = uint(v4795 >> 12u);
                                                uint v4839 = uint(v4833 & 15u);
                                                uint v4842 = uint(v4794 << 2u);
                                                uint v4844 = uint(v4839 & 31u);
                                                uint v4845 = uint(v4825 >> v4844);
                                                float v4847 = float(int(v4845));
                                                uint v4850 = uint(v4793 >> 30u);
                                                float v4853 = (-1.0f + v4828);
                                                uint v4854 = as_type<uint>(v4853);
                                                uint v4855 = uint(v4850 | v4842);
                                                uint v4857 = uint(v4855 & 65535u);
                                                float v4859 = (v4847 * v4663);
                                                bool v4860 = (v4847 == 0.0f);
                                                bool v4861 = (v4663 == 0.0f);
                                                bool v4862 = (v4860 || v4861);
                                                float v4863 = (v4862 ? 0.0f : v4859);
                                                uint v4864 = as_type<uint>(v4863);
                                                uint v4865 = uint(v4857 + 1u);
                                                uint v4867 = uint(v4865 >> v4844);
                                                float v4869 = float(int(v4867));
                                                float v4871 = (v4869 * v4661);
                                                bool v4872 = (v4869 == 0.0f);
                                                bool v4873 = (v4661 == 0.0f);
                                                bool v4874 = (v4872 || v4873);
                                                float v4875 = (v4874 ? 0.0f : v4871);
                                                uint v4876 = as_type<uint>(v4875);
                                                float v4877 = fmax(v4875, v4863);
                                                uint v4880 = uint(v4876 | v4864);
                                                uint v4881 = uint(v4880 & 2147483647u);
                                                bool v4882 = (v4881 == 0u);
                                                uint v4883 = uint(v4876 & v4864);
                                                float v4884 = as_type<float>(v4883);
                                                float v4885 = (v4882 ? v4884 : v4877);
                                                float v4887 = log2(v4885);
                                                float v4889 = ceil(v4887);
                                                uint v4891 = uint(v4889);
                                                float v4892 = float(v4891);
                                                uint v4893 = as_type<uint>(v4892);
                                                float v4894 = fmin(v4892, v4853);
                                                uint v4897 = uint(v4893 | v4854);
                                                uint v4898 = uint(v4897 & 2147483647u);
                                                bool v4899 = (v4898 == 0u);
                                                float v4901 = as_type<float>(v4897);
                                                float v4902 = (v4899 ? v4901 : v4894);
                                                uint v4904 = uint(v4902);
                                                _T2fs _t149 = _TEX(_T2fs, v4911);
                                                _U4 v4914 = (is_null_texture(_t149) ? _U4{0u, 0u, 0u, 0u} : _U4{_t149.get_width(v4904), _t149.get_height(v4904), 0u, _t149.get_num_mip_levels()});
                                                uint v4915 = v4914.x;
                                                uint v4916 = v4914.y;
                                                float v4917 = float(int(v4915));
                                                float v4919 = (v4917 * v4627);
                                                bool v4920 = (v4917 == 0.0f);
                                                bool v4921 = (v4627 == 0.0f);
                                                bool v4922 = (v4920 || v4921);
                                                float v4923 = (v4922 ? 0.0f : v4919);
                                                uint v4924 = as_type<uint>(v4923);
                                                float v4926 = (-1.0f + v4917);
                                                uint v4927 = as_type<uint>(v4926);
                                                float v4928 = (v4917 * v4649);
                                                bool v4930 = (v4649 == 0.0f);
                                                bool v4931 = (v4920 || v4930);
                                                float v4932 = (v4931 ? 0.0f : v4928);
                                                uint v4933 = as_type<uint>(v4932);
                                                float v4935 = fmin(v4923, 0.0f);
                                                float v4936 = fmax(v4923, 0.0f);
                                                float v4937 = fmin(v4936, v4926);
                                                float v4938 = fmax(v4935, v4937);
                                                float v4939 = fmin(v4935, v4926);
                                                uint v4941 = uint(v4924 & 2147483647u);
                                                bool v4942 = (v4941 > 2139095040u);
                                                uint v4947 = uint(v4927 & 2147483647u);
                                                bool v4948 = (v4947 > 2139095040u);
                                                bool v4950 = (v4942 || v4948);
                                                float v4951 = (v4950 ? v4939 : v4938);
                                                uint v4953 = uint(v4951);
                                                float v4954 = float(int(v4916));
                                                float v4956 = (v4954 * v4639);
                                                bool v4957 = (v4954 == 0.0f);
                                                bool v4958 = (v4639 == 0.0f);
                                                bool v4959 = (v4957 || v4958);
                                                float v4960 = (v4959 ? 0.0f : v4956);
                                                uint v4961 = as_type<uint>(v4960);
                                                float v4963 = (-1.0f + v4954);
                                                uint v4964 = as_type<uint>(v4963);
                                                float v4966 = fmin(v4960, 0.0f);
                                                float v4967 = fmax(v4960, 0.0f);
                                                float v4968 = fmin(v4967, v4963);
                                                float v4969 = fmax(v4966, v4968);
                                                float v4970 = fmin(v4966, v4963);
                                                uint v4972 = uint(v4961 & 2147483647u);
                                                bool v4973 = (v4972 > 2139095040u);
                                                uint v4978 = uint(v4964 & 2147483647u);
                                                bool v4979 = (v4978 > 2139095040u);
                                                bool v4981 = (v4973 || v4979);
                                                float v4982 = (v4981 ? v4970 : v4969);
                                                uint v4984 = uint(v4982);
                                                _U4 v5006 = _f4(_TEX(_T2fs, v4911).read(uint2(v4953, v4984), v4904));
                                                float v5007 = as_type<float>(v5006.x);
                                                uint v5008 = as_type<uint>(v5007);
                                                float v5015 = fmin(v4932, 0.0f);
                                                float v5016 = fmax(v4932, 0.0f);
                                                float v5017 = fmin(v5016, v4926);
                                                float v5018 = fmax(v5015, v5017);
                                                float v5019 = fmin(v5015, v4926);
                                                uint v5021 = uint(v4933 & 2147483647u);
                                                bool v5022 = (v5021 > 2139095040u);
                                                bool v5030 = (v5022 || v4948);
                                                float v5031 = (v5030 ? v5019 : v5018);
                                                uint v5045 = uint(v5031);
                                                _U4 v5055 = _f4(_TEX(_T2fs, v4911).read(uint2(v5045, v4984), v4904));
                                                float v5056 = as_type<float>(v5055.x);
                                                uint v5057 = as_type<uint>(v5056);
                                                float v5060 = (v4954 * v4659);
                                                bool v5062 = (v4659 == 0.0f);
                                                bool v5063 = (v4957 || v5062);
                                                float v5064 = (v5063 ? 0.0f : v5060);
                                                uint v5065 = as_type<uint>(v5064);
                                                float v5084 = fmin(v5064, 0.0f);
                                                float v5085 = fmax(v5064, 0.0f);
                                                float v5086 = fmin(v5085, v4963);
                                                float v5087 = fmax(v5084, v5086);
                                                float v5088 = fmin(v5084, v4963);
                                                uint v5090 = uint(v5065 & 2147483647u);
                                                bool v5091 = (v5090 > 2139095040u);
                                                bool v5099 = (v5091 || v4979);
                                                float v5100 = (v5099 ? v5088 : v5087);
                                                uint v5102 = uint(v5100);
                                                _U4 v5112 = _f4(_TEX(_T2fs, v4911).read(uint2(v4953, v5102), v4904));
                                                float v5113 = as_type<float>(v5112.x);
                                                uint v5114 = as_type<uint>(v5113);
                                                _U4 v5124 = _f4(_TEX(_T2fs, v4911).read(uint2(v5045, v5102), v4904));
                                                float v5125 = as_type<float>(v5124.x);
                                                uint v5126 = as_type<uint>(v5125);
                                                float v5129 = fmin(v5113, v5125);
                                                uint v5132 = uint(v5114 | v5126);
                                                uint v5133 = uint(v5132 & 2147483647u);
                                                bool v5134 = (v5133 == 0u);
                                                float v5136 = as_type<float>(v5132);
                                                float v5137 = (v5134 ? v5136 : v5129);
                                                uint v5138 = as_type<uint>(v5137);
                                                float v5141 = fmin(v5007, v5056);
                                                uint v5144 = uint(v5008 | v5057);
                                                uint v5145 = uint(v5144 & 2147483647u);
                                                bool v5146 = (v5145 == 0u);
                                                float v5148 = as_type<float>(v5144);
                                                float v5149 = (v5146 ? v5148 : v5141);
                                                float v5150 = fmin(v5149, v5137);
                                                uint v5151 = as_type<uint>(v5149);
                                                uint v5153 = uint(v5151 | v5138);
                                                uint v5154 = uint(v5153 & 2147483647u);
                                                bool v5155 = (v5154 == 0u);
                                                float v5157 = as_type<float>(v5153);
                                                float v5158 = (v5155 ? v5157 : v5150);
                                                float v5160 = as_type<float>(v4801);
                                                bool v5161 = (v5160 >= v5158);
                                                bool v5162 = (v4508 ? false : v5161);
                                                bool v5163 = (v4510 ? false : v5161);
                                                bool v5164 = (v4508 ? false : v5163);
                                                bool v5165 = (v4509 ? v5164 : v5162);
                                                uint v5166 = (v5165 ? 1u : 0u);
                                                uint v5167 = uint(v5 + 1u);
                                                bool v5168 = (v5167 < 4096u);
                                                if (v5168) {
                                                    v5 = v5167;
                                                    v4496 = v4515;
                                                    v4497 = v5166;
                                                    continue;
                                                } else {
                                                    _jmp = 871u; break;
                                                }
                                            }
                                            break;
                                        }
                                        if (_jmp == 871u) break;
                                    } else {
                                        v5180 = 0u;
                                        v5181 = 0u;
                                    }
                                } else {
                                    v5180 = 0u;
                                    v5181 = 0u;
                                }
                            }
                            v5193 = v5180;
                            v5194 = v5181;
                        }
                        uint v5198 = (v3645 ? 0u : v5193);
                        uint v5199 = (v3645 ? 1u : v5194);
                        bool v5200 = (0u != v5199);
                        bool v5201 = (0u != v5198);
                        bool v5202 = (v5200 && v5201);
                        bool v5203 = (v3283 && v5202);
                        bool v5204 = (v3282 && v5203);
                        bool v5205 = (v3279 && v5204);
                        uint v5206 = (v5205 ? 4294967295u : 0u);
                        uint v5207 = (v5200 ? v5206 : 4294967295u);
                        bool v5208 = (4294967295u == v5207);
                        bool v5209 = (v3283 && v5208);
                        bool v5210 = (v3282 && v5209);
                        bool v5211 = (v3279 && v5210);
                        uint v5212 = (v5211 ? 1u : 0u);
                        v5214 = v5212;
                    }
                    v5224 = (0u != v5214);
                    if (v5224) {
                        uint v5225 = uint(v98 + 288u);
                        float v5227 = (0.5f * v1121);
                        bool v5229 = (v1121 == 0.0f);
                        v5231 = (v5229 ? 0.0f : v5227);
                        constant _Buf *_b150 = _BUF(v59);
                        _U4 v5239 = _U4{_ldc(_b150->p, _b150->meta, v5225), 0u, 0u, 0u};
                        v5240 = as_type<float>(v5239.x);
                        uint v5242 = uint(v5225 + 4u);
                        constant _Buf *_b151 = _BUF(v59);
                        _U4 v5243 = _U4{_ldc(_b151->p, _b151->meta, v5242), 0u, 0u, 0u};
                        v5244 = as_type<float>(v5243.x);
                        uint v5246 = uint(v5225 + 8u);
                        constant _Buf *_b152 = _BUF(v59);
                        _U4 v5247 = _U4{_ldc(_b152->p, _b152->meta, v5246), 0u, 0u, 0u};
                        v5248 = as_type<float>(v5247.x);
                        uint v5250 = uint(v5225 + 12u);
                        constant _Buf *_b153 = _BUF(v59);
                        _U4 v5251 = _U4{_ldc(_b153->p, _b153->meta, v5250), 0u, 0u, 0u};
                        v5252 = as_type<float>(v5251.x);
                        uint v5254 = uint(v5225 + 16u);
                        constant _Buf *_b154 = _BUF(v59);
                        _U4 v5255 = _U4{_ldc(_b154->p, _b154->meta, v5254), 0u, 0u, 0u};
                        v5256 = as_type<float>(v5255.x);
                        uint v5258 = uint(v5225 + 20u);
                        constant _Buf *_b155 = _BUF(v59);
                        _U4 v5259 = _U4{_ldc(_b155->p, _b155->meta, v5258), 0u, 0u, 0u};
                        v5260 = as_type<float>(v5259.x);
                        uint v5262 = uint(v5225 + 24u);
                        constant _Buf *_b156 = _BUF(v59);
                        _U4 v5263 = _U4{_ldc(_b156->p, _b156->meta, v5262), 0u, 0u, 0u};
                        v5264 = as_type<float>(v5263.x);
                        uint v5266 = uint(v5225 + 28u);
                        constant _Buf *_b157 = _BUF(v59);
                        _U4 v5267 = _U4{_ldc(_b157->p, _b157->meta, v5266), 0u, 0u, 0u};
                        v5268 = as_type<float>(v5267.x);
                        uint v5270 = uint(v98 + 388u);
                        float v5272 = (0.5f * v1063);
                        bool v5274 = (v1063 == 0.0f);
                        v5276 = (v5274 ? 0.0f : v5272);
                        constant _Buf *_b158 = _BUF(v59);
                        _U4 v5280 = _U4{_ldc(_b158->p, _b158->meta, v5270), 0u, 0u, 0u};
                        float v5281 = as_type<float>(v5280.x);
                        v5282 = as_type<uint>(v5281);
                        float v5284 = (0.5f * v1056);
                        v5288 = (v1093 ? 0.0f : v5284);
                        float v5291 = fabs(v5240);
                        float v5292 = (v5291 * v5231);
                        bool v5293 = (v5291 == 0.0f);
                        v5294 = (v5231 == 0.0f);
                        bool v5295 = (v5293 || v5294);
                        float v5296 = (v5295 ? 0.0f : v5292);
                        float v5299 = fabs(v5252);
                        float v5300 = (v5299 * v5231);
                        bool v5301 = (v5299 == 0.0f);
                        bool v5303 = (v5301 || v5294);
                        float v5304 = (v5303 ? 0.0f : v5300);
                        bool v5306 = (v5282 == 0u);
                        float v5308 = fabs(v5244);
                        float v5309 = fma(v5308, v5276, v5296);
                        float v5312 = fabs(v5256);
                        float v5313 = fma(v5312, v5276, v5304);
                        float v5316 = fabs(v5248);
                        v5317 = fma(v5316, v5288, v5309);
                        float v5320 = fabs(v5260);
                        v5321 = fma(v5320, v5288, v5313);
                        if (v5306) {
                            v5534 = 0u;
                            v5535 = 0u;
                            v5536 = 0u;
                            v5537 = 0u;
                            v5538 = 0u;
                            v5542 = 0u;
                            v5543 = 0u;
                        } else {
                            uint v5323 = uint(v98 + 320u);
                            float v5326 = (v708 + v1120);
                            constant _Buf *_b159 = _BUF(v59);
                            _U4 v5334 = _U4{_ldc(_b159->p, _b159->meta, v5323), 0u, 0u, 0u};
                            float v5335 = as_type<float>(v5334.x);
                            float v5339 = (v712 + v1062);
                            float v5342 = fabs(v5264);
                            float v5343 = (v5342 * v5231);
                            bool v5344 = (v5342 == 0.0f);
                            bool v5346 = (v5344 || v5294);
                            float v5347 = (v5346 ? 0.0f : v5343);
                            float v5350 = (v716 + v766);
                            float v5353 = fma(0.5f, v5326, v392);
                            uint v5356 = uint(v1534 >> 3u);
                            float v5359 = fma(0.5f, v5339, v388);
                            float v5362 = fabs(v5268);
                            float v5363 = fma(v5362, v5276, v5347);
                            float v5366 = (v5264 * v5353);
                            bool v5367 = (v5264 == 0.0f);
                            bool v5368 = (v5353 == 0.0f);
                            bool v5369 = (v5367 || v5368);
                            float v5370 = (v5369 ? 0.0f : v5366);
                            float v5373 = (v5252 * v5353);
                            bool v5374 = (v5252 == 0.0f);
                            bool v5376 = (v5374 || v5368);
                            float v5377 = (v5376 ? 0.0f : v5373);
                            float v5380 = (v5240 * v5353);
                            bool v5381 = (v5240 == 0.0f);
                            bool v5383 = (v5381 || v5368);
                            float v5384 = (v5383 ? 0.0f : v5380);
                            float v5387 = fma(0.5f, v5350, v384);
                            uint v5389 = uint(1u & v5356);
                            float v5392 = fma(v5268, v5359, v5370);
                            float v5395 = fma(v5256, v5359, v5377);
                            float v5398 = fma(v5244, v5359, v5384);
                            v5401 = fma(v5335, v5387, v5392);
                            v5404 = fma(v5260, v5387, v5395);
                            v5407 = fma(v5248, v5387, v5398);
                            float v5410 = fabs(v5335);
                            float v5411 = (-0.0f - v5410);
                            float v5412 = (-0.0f - v5363);
                            v5413 = fma(v5411, v5288, v5412);
                            v5415 = (v5389 == 1u);
                            v5416 = uint(v98 + 504u);
                            v5417 = uint(v98 + 508u);
                            v6 = 0u;
                            v5418 = 0u;
                            v5419 = 0u;
                            v5420 = 0u;
                            v5421 = 0u;
                            v5422 = 0u;
                            v5423 = 0u;
                            v5424 = 0u;
                            v5425 = 0u;
                            while (true) {
                                v5429 = uint(v5418 * 120u);
                                uint v5430 = uint(v1536 + v5429);
                                constant _Buf *_b160 = _BUF(v59);
                                _U4 v5437 = _U4{_ldc(_b160->p, _b160->meta, v5430), 0u, 0u, 0u};
                                float v5438 = as_type<float>(v5437.x);
                                uint v5440 = uint(v5430 + 4u);
                                constant _Buf *_b161 = _BUF(v59);
                                _U4 v5441 = _U4{_ldc(_b161->p, _b161->meta, v5440), 0u, 0u, 0u};
                                float v5442 = as_type<float>(v5441.x);
                                uint v5444 = uint(v5430 + 12u);
                                float v5446 = (v5438 - v5407);
                                constant _Buf *_b162 = _BUF(v59);
                                _U4 v5450 = _U4{_ldc(_b162->p, _b162->meta, v5444), 0u, 0u, 0u};
                                float v5451 = as_type<float>(v5450.x);
                                float v5454 = (v5442 - v5404);
                                float v5456 = fabs(v5446);
                                float v5458 = (v5456 - v5451);
                                float v5460 = fabs(v5454);
                                float v5462 = (v5460 - v5451);
                                bool v5464 = (v5317 >= v5458);
                                bool v5465 = (v5321 >= v5462);
                                float v5466 = (-0.0f - v5317);
                                v5467 = (v5466 >= v5458);
                                v5468 = (v5418 == 0u);
                                bool v5469 = (v5464 && v5465);
                                uint v5471 = (v5469 ? 1u : 0u);
                                v5472 = (v5418 == 1u);
                                v5473 = (v5418 == 2u);
                                v5475 = (v5468 ? v5471 : v5419);
                                bool v5476 = (v5418 == 3u);
                                v5478 = (v5472 ? v5471 : v5422);
                                v5480 = (v5473 ? v5471 : v5420);
                                v5482 = (v5476 ? v5471 : v5421);
                                float v5483 = (-0.0f - v5321);
                                v5484 = (v5483 >= v5462);
                                bool v5485 = (v5467 && v5484);
                                uint v5487 = (v5485 ? 1u : 0u);
                                v5488 = (v5468 ? v5487 : v5424);
                                v5489 = (v5472 ? v5487 : v5425);
                                v5490 = (v5473 ? v5487 : v5423);
                                if (v5415) {
                                    uint v5491 = uint(v5417 + v5429);
                                    uint v5492 = uint(v5416 + v5429);
                                    constant _Buf *_b163 = _BUF(v59);
                                    _U4 v5499 = _U4{_ldc(_b163->p, _b163->meta, v5491), 0u, 0u, 0u};
                                    float v5500 = as_type<float>(v5499.x);
                                    constant _Buf *_b164 = _BUF(v59);
                                    _U4 v5504 = _U4{_ldc(_b164->p, _b164->meta, v5492), 0u, 0u, 0u};
                                    float v5505 = as_type<float>(v5504.x);
                                    float v5508 = (v5500 - v5401);
                                    float v5510 = fabs(v5508);
                                    float v5512 = (v5510 - v5505);
                                    bool v5514 = (v5512 <= v5413);
                                    bool v5515 = (v5484 && v5514);
                                    bool v5516 = (v5467 && v5515);
                                    uint v5518 = (v5516 ? 1u : 0u);
                                    uint v5520 = (v5468 ? v5518 : v5424);
                                    uint v5522 = (v5472 ? v5518 : v5425);
                                    uint v5524 = (v5473 ? v5518 : v5423);
                                    v5525 = v5524;
                                    v5526 = v5520;
                                    v5527 = v5522;
                                } else {
                                    v5525 = v5490;
                                    v5526 = v5488;
                                    v5527 = v5489;
                                }
                                uint v5529 = uint(v5418 + 1u);
                                bool v5530 = (v5529 == v5282);
                                uint v5531 = uint(v6 + 1u);
                                bool v5532 = (v5531 >= 4096u);
                                bool v5533 = (v5530 || v5532);
                                if (v5533) {
                                    v5534 = v5475;
                                    v5535 = v5480;
                                    v5536 = v5482;
                                    v5537 = v5478;
                                    v5538 = v5525;
                                    v5542 = v5526;
                                    v5543 = v5527;
                                } else {
                                    v6 = v5531;
                                    v5418 = v5529;
                                    v5419 = v5475;
                                    v5420 = v5480;
                                    v5421 = v5482;
                                    v5422 = v5478;
                                    v5423 = v5525;
                                    v5424 = v5526;
                                    v5425 = v5527;
                                    continue;
                                }
                                break;
                            }
                        }
                        uint v5544 = uint(v1534 & 4u);
                        bool v5546 = (v5544 == 0u);
                        if (v5546) {
                            v5564 = v5535;
                            v5565 = v5536;
                            v5566 = v5537;
                        } else {
                            uint v5547 = uint(v5543 | v5542);
                            bool v5548 = (0u != v5537);
                            bool v5549 = (0u == v5542);
                            bool v5550 = (0u != v5535);
                            bool v5551 = (0u != v5536);
                            uint v5552 = uint(v5547 | v5538);
                            bool v5553 = (0u == v5547);
                            bool v5554 = (0u == v5552);
                            bool v5555 = (v5548 && v5549);
                            uint v5557 = (v5555 ? 1u : 0u);
                            bool v5558 = (v5550 && v5553);
                            uint v5560 = (v5558 ? 1u : 0u);
                            bool v5561 = (v5551 && v5554);
                            uint v5563 = (v5561 ? 1u : 0u);
                            v5564 = v5560;
                            v5565 = v5563;
                            v5566 = v5557;
                        }
                        uint v5568 = uint(v1534 & 2u);
                        bool v5570 = (v5568 == 0u);
                        if (v5570) {
                            v5601 = v5564;
                            v5602 = v5565;
                        } else {
                            uint v5571 = uint(v98 + 932u);
                            float v5572 = (v5321 * v5317);
                            bool v5573 = (v5321 == 0.0f);
                            bool v5574 = (v5317 == 0.0f);
                            bool v5575 = (v5573 || v5574);
                            float v5576 = (v5575 ? 0.0f : v5572);
                            constant _Buf *_b165 = _BUF(v59);
                            _U4 v5584 = _U4{_ldc(_b165->p, _b165->meta, v5571), 0u, 0u, 0u};
                            float v5585 = as_type<float>(v5584.x);
                            uint v5587 = uint(v5571 + 4u);
                            constant _Buf *_b166 = _BUF(v59);
                            _U4 v5588 = _U4{_ldc(_b166->p, _b166->meta, v5587), 0u, 0u, 0u};
                            float v5589 = as_type<float>(v5588.x);
                            bool v5592 = (v5585 < v5576);
                            uint v5594 = (v5592 ? 1u : 0u);
                            bool v5596 = (v5589 < v5576);
                            uint v5597 = uint(v5564 & v5594);
                            uint v5599 = (v5596 ? 1u : 0u);
                            uint v5600 = uint(v5565 & v5599);
                            v5601 = v5597;
                            v5602 = v5600;
                        }
                        uint v5604 = uint(v1534 & 16u);
                        bool v5606 = (v5604 == 0u);
                        if (v5606) {
                            v5865 = v5534;
                            v5866 = v5601;
                            v5867 = v5602;
                            v5868 = v5566;
                        } else {
                            bool v5607 = (0u != v5534);
                            if (v5607) {
                                uint v5609 = uint(v1534 >> 4u);
                                uint v5611 = uint(v5609 & 2u);
                                v5613 = uint(v5611 ^ 6u);
                                v7 = 0u;
                                v5617 = 0u;
                                v5619 = 1u;
                                while (true) {
                                    uint v5622 = uint(v5617 << 4u);
                                    uint v5624 = uint(v5622 + v1535);
                                    constant _Buf *_b167 = _BUF(v59);
                                    _U4 v5631 = _U4{_ldc(_b167->p, _b167->meta, v5624), 0u, 0u, 0u};
                                    float v5632 = as_type<float>(v5631.x);
                                    uint v5634 = uint(v5624 + 4u);
                                    constant _Buf *_b168 = _BUF(v59);
                                    _U4 v5635 = _U4{_ldc(_b168->p, _b168->meta, v5634), 0u, 0u, 0u};
                                    float v5636 = as_type<float>(v5635.x);
                                    uint v5638 = uint(v5624 + 8u);
                                    constant _Buf *_b169 = _BUF(v59);
                                    _U4 v5639 = _U4{_ldc(_b169->p, _b169->meta, v5638), 0u, 0u, 0u};
                                    float v5640 = as_type<float>(v5639.x);
                                    uint v5642 = uint(v5624 + 12u);
                                    constant _Buf *_b170 = _BUF(v59);
                                    _U4 v5643 = _U4{_ldc(_b170->p, _b170->meta, v5642), 0u, 0u, 0u};
                                    float v5644 = as_type<float>(v5643.x);
                                    float v5648 = fma(v5640, v986, v5644);
                                    float v5651 = fma(v5636, v838, v5648);
                                    float v5654 = fma(v5632, v957, v5651);
                                    float v5656 = as_type<float>(v816);
                                    float v5657 = (-0.0f - v5656);
                                    bool v5658 = (v5657 <= v5654);
                                    uint v5659 = (v5658 ? 1u : 0u);
                                    v5660 = uint(v5659 & v5619);
                                    bool v5661 = (0u == v5660);
                                    v5662 = (v5661 ? 0u : v5659);
                                    if (v5661) {
                                        v5668 = v5662;
                                    } else {
                                        uint v5663 = uint(v5617 + 1u);
                                        bool v5664 = (v5663 >= v5613);
                                        uint v5665 = uint(v7 + 1u);
                                        bool v5666 = (v5665 >= 4096u);
                                        bool v5667 = (v5664 || v5666);
                                        if (v5667) {
                                            v5668 = v5660;
                                        } else {
                                            v7 = v5665;
                                            v5617 = v5663;
                                            v5619 = v5660;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                v5669 = v5668;
                            } else {
                                v5669 = 0u;
                            }
                            bool v5671 = (0u != v5566);
                            if (v5671) {
                                uint v5673 = uint(v1534 >> 4u);
                                uint v5675 = uint(v5673 & 2u);
                                v5677 = uint(v98 + 512u);
                                v5678 = uint(v5675 ^ 6u);
                                v8 = 0u;
                                v5682 = 0u;
                                v5684 = 1u;
                                while (true) {
                                    uint v5687 = uint(v5682 << 4u);
                                    uint v5689 = uint(v5677 + v5687);
                                    constant _Buf *_b171 = _BUF(v59);
                                    _U4 v5696 = _U4{_ldc(_b171->p, _b171->meta, v5689), 0u, 0u, 0u};
                                    float v5697 = as_type<float>(v5696.x);
                                    uint v5699 = uint(v5689 + 4u);
                                    constant _Buf *_b172 = _BUF(v59);
                                    _U4 v5700 = _U4{_ldc(_b172->p, _b172->meta, v5699), 0u, 0u, 0u};
                                    float v5701 = as_type<float>(v5700.x);
                                    uint v5703 = uint(v5689 + 8u);
                                    constant _Buf *_b173 = _BUF(v59);
                                    _U4 v5704 = _U4{_ldc(_b173->p, _b173->meta, v5703), 0u, 0u, 0u};
                                    float v5705 = as_type<float>(v5704.x);
                                    uint v5707 = uint(v5689 + 12u);
                                    constant _Buf *_b174 = _BUF(v59);
                                    _U4 v5708 = _U4{_ldc(_b174->p, _b174->meta, v5707), 0u, 0u, 0u};
                                    float v5709 = as_type<float>(v5708.x);
                                    float v5713 = fma(v5705, v986, v5709);
                                    float v5716 = fma(v5701, v838, v5713);
                                    float v5719 = fma(v5697, v957, v5716);
                                    float v5721 = as_type<float>(v816);
                                    float v5722 = (-0.0f - v5721);
                                    bool v5723 = (v5722 <= v5719);
                                    uint v5724 = (v5723 ? 1u : 0u);
                                    v5725 = uint(v5724 & v5684);
                                    bool v5726 = (0u == v5725);
                                    v5727 = (v5726 ? 0u : v5724);
                                    if (v5726) {
                                        v5733 = v5727;
                                    } else {
                                        uint v5728 = uint(v5682 + 1u);
                                        bool v5729 = (v5728 >= v5678);
                                        uint v5730 = uint(v8 + 1u);
                                        bool v5731 = (v5730 >= 4096u);
                                        bool v5732 = (v5729 || v5731);
                                        if (v5732) {
                                            v5733 = v5725;
                                        } else {
                                            v8 = v5730;
                                            v5682 = v5728;
                                            v5684 = v5725;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                v5734 = v5733;
                            } else {
                                v5734 = 0u;
                            }
                            bool v5737 = (0u != v5601);
                            if (v5737) {
                                uint v5739 = uint(v1534 >> 4u);
                                uint v5741 = uint(v5739 & 2u);
                                v5743 = uint(v98 + 632u);
                                v5744 = uint(v5741 ^ 6u);
                                v9 = 0u;
                                v5748 = 0u;
                                v5750 = 1u;
                                while (true) {
                                    uint v5753 = uint(v5748 << 4u);
                                    uint v5755 = uint(v5743 + v5753);
                                    constant _Buf *_b175 = _BUF(v59);
                                    _U4 v5762 = _U4{_ldc(_b175->p, _b175->meta, v5755), 0u, 0u, 0u};
                                    float v5763 = as_type<float>(v5762.x);
                                    uint v5765 = uint(v5755 + 4u);
                                    constant _Buf *_b176 = _BUF(v59);
                                    _U4 v5766 = _U4{_ldc(_b176->p, _b176->meta, v5765), 0u, 0u, 0u};
                                    float v5767 = as_type<float>(v5766.x);
                                    uint v5769 = uint(v5755 + 8u);
                                    constant _Buf *_b177 = _BUF(v59);
                                    _U4 v5770 = _U4{_ldc(_b177->p, _b177->meta, v5769), 0u, 0u, 0u};
                                    float v5771 = as_type<float>(v5770.x);
                                    uint v5773 = uint(v5755 + 12u);
                                    constant _Buf *_b178 = _BUF(v59);
                                    _U4 v5774 = _U4{_ldc(_b178->p, _b178->meta, v5773), 0u, 0u, 0u};
                                    float v5775 = as_type<float>(v5774.x);
                                    float v5779 = fma(v5771, v986, v5775);
                                    float v5782 = fma(v5767, v838, v5779);
                                    float v5785 = fma(v5763, v957, v5782);
                                    float v5787 = as_type<float>(v816);
                                    float v5788 = (-0.0f - v5787);
                                    bool v5789 = (v5788 <= v5785);
                                    uint v5790 = (v5789 ? 1u : 0u);
                                    v5791 = uint(v5790 & v5750);
                                    bool v5792 = (0u == v5791);
                                    v5793 = (v5792 ? 0u : v5790);
                                    if (v5792) {
                                        v5799 = v5793;
                                    } else {
                                        uint v5794 = uint(v5748 + 1u);
                                        bool v5795 = (v5794 >= v5744);
                                        uint v5796 = uint(v9 + 1u);
                                        bool v5797 = (v5796 >= 4096u);
                                        bool v5798 = (v5795 || v5797);
                                        if (v5798) {
                                            v5799 = v5791;
                                        } else {
                                            v9 = v5796;
                                            v5748 = v5794;
                                            v5750 = v5791;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                v5800 = v5799;
                            } else {
                                v5800 = 0u;
                            }
                            bool v5803 = (0u != v5602);
                            if (v5803) {
                                uint v5805 = uint(v1534 >> 4u);
                                uint v5807 = uint(v5805 & 2u);
                                v5809 = uint(v98 + 752u);
                                v5810 = uint(v5807 ^ 6u);
                                v10 = 0u;
                                v5814 = 0u;
                                v5816 = 1u;
                                while (true) {
                                    uint v5818 = uint(v5814 << 4u);
                                    uint v5820 = uint(v5809 + v5818);
                                    constant _Buf *_b179 = _BUF(v59);
                                    _U4 v5827 = _U4{_ldc(_b179->p, _b179->meta, v5820), 0u, 0u, 0u};
                                    float v5828 = as_type<float>(v5827.x);
                                    uint v5830 = uint(v5820 + 4u);
                                    constant _Buf *_b180 = _BUF(v59);
                                    _U4 v5831 = _U4{_ldc(_b180->p, _b180->meta, v5830), 0u, 0u, 0u};
                                    float v5832 = as_type<float>(v5831.x);
                                    uint v5834 = uint(v5820 + 8u);
                                    constant _Buf *_b181 = _BUF(v59);
                                    _U4 v5835 = _U4{_ldc(_b181->p, _b181->meta, v5834), 0u, 0u, 0u};
                                    float v5836 = as_type<float>(v5835.x);
                                    uint v5838 = uint(v5820 + 12u);
                                    constant _Buf *_b182 = _BUF(v59);
                                    _U4 v5839 = _U4{_ldc(_b182->p, _b182->meta, v5838), 0u, 0u, 0u};
                                    float v5840 = as_type<float>(v5839.x);
                                    float v5844 = fma(v5836, v986, v5840);
                                    float v5847 = fma(v5832, v838, v5844);
                                    float v5850 = fma(v5828, v957, v5847);
                                    float v5852 = as_type<float>(v816);
                                    float v5853 = (-0.0f - v5852);
                                    bool v5854 = (v5853 <= v5850);
                                    uint v5855 = (v5854 ? 1u : 0u);
                                    v5856 = uint(v5855 & v5816);
                                    bool v5857 = (0u == v5856);
                                    v5858 = (v5857 ? 0u : v5855);
                                    if (v5857) {
                                        v5864 = v5858;
                                    } else {
                                        uint v5859 = uint(v5814 + 1u);
                                        bool v5860 = (v5859 >= v5810);
                                        uint v5861 = uint(v10 + 1u);
                                        bool v5862 = (v5861 >= 4096u);
                                        bool v5863 = (v5860 || v5862);
                                        if (v5863) {
                                            v5864 = v5856;
                                        } else {
                                            v10 = v5861;
                                            v5814 = v5859;
                                            v5816 = v5856;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                            } else {
                                v5864 = 0u;
                            }
                            v5865 = v5669;
                            v5866 = v5800;
                            v5867 = v5864;
                            v5868 = v5734;
                        }
                        bool v5870 = (0u != v5865);
                        uint v5872 = (v5870 ? 1u : 0u);
                        bool v5873 = (0u != v5868);
                        uint v5875 = (v5873 ? 1u : 0u);
                        bool v5876 = (0u != v5866);
                        uint v5878 = (v5876 ? 1u : 0u);
                        bool v5879 = (0u != v5867);
                        uint v5881 = (v5879 ? 1u : 0u);
                        v5883 = v5881;
                        v5884 = v5878;
                        v5885 = v5875;
                        v5886 = v5872;
                    } else {
                        v5883 = 0u;
                        v5884 = 0u;
                        v5885 = 0u;
                        v5886 = 0u;
                    }
                    uint v5887 = uint(v290 & 256u);
                    bool v5889 = (0u != v3247);
                    uint v5891 = uint(v5887 | v5214);
                    bool v5892 = (0u != v5886);
                    bool v5893 = (0u != v5885);
                    bool v5894 = (0u != v5884);
                    bool v5895 = (0u != v5883);
                    bool v5896 = (0u != v5891);
                    bool v5897 = (v5224 && v5894);
                    bool v5898 = (v5889 && v5897);
                    uint v5899 = (v5898 ? 1u : 0u);
                    bool v5900 = (v5224 && v5893);
                    bool v5901 = (v5889 && v5900);
                    uint v5902 = (v5901 ? 1u : 0u);
                    bool v5903 = (v5224 && v5892);
                    bool v5904 = (v5889 && v5903);
                    uint v5905 = (v5904 ? 1u : 0u);
                    bool v5906 = (v5895 && v5896);
                    bool v5907 = (v5894 || v5906);
                    bool v5908 = (v5893 || v5907);
                    bool v5909 = (v5892 || v5908);
                    bool v5910 = (v5224 ? v5909 : v5906);
                    bool v5911 = (v5889 ? v5910 : v5906);
                    uint v5912 = (v5911 ? 1u : 0u);
                    uint v5913 = (v5906 ? 1u : 0u);
                    v5914 = v5899;
                    v5915 = v5913;
                    v5916 = v5902;
                    v5917 = v5905;
                    v5919 = v5912;
                }
                v5920 = (0u != v5919);
                v5922 = (0.0f < v738);
                v5925 = (0.0f < v733);
                bool v5926 = (v5925 != true);
                bool v5927 = (v5922 ? v5926 : true);
                bool v5928 = (v5920 ? v5927 : true);
                if (v5928) {
                    _jmp = 793u; break;
                } else {
                    uint v5929 = uint(v106 + 72u);
                    constant _Buf *_b183 = _BUF(v59);
                    _U4 v5936 = _U4{_ldc(_b183->p, _b183->meta, v5929), 0u, 0u, 0u};
                    v5937 = as_type<float>(v5936.x);
                    uint v5939 = uint(v5929 + 4u);
                    constant _Buf *_b184 = _BUF(v59);
                    _U4 v5940 = _U4{_ldc(_b184->p, _b184->meta, v5939), 0u, 0u, 0u};
                    v5941 = as_type<float>(v5940.x);
                    v5942 = as_type<uint>(v5941);
                    uint v5943 = uint(v5929 + 8u);
                    constant _Buf *_b185 = _BUF(v59);
                    _U4 v5944 = _U4{_ldc(_b185->p, _b185->meta, v5943), 0u, 0u, 0u};
                    v5945 = as_type<float>(v5944.x);
                    v5946 = as_type<uint>(v5945);
                    uint v5947 = uint(v5929 + 12u);
                    constant _Buf *_b186 = _BUF(v59);
                    _U4 v5948 = _U4{_ldc(_b186->p, _b186->meta, v5947), 0u, 0u, 0u};
                    float v5949 = as_type<float>(v5948.x);
                    v5950 = as_type<uint>(v5949);
                    bool v5953 = (v5949 >= 0.0f);
                    if (v5953) {
                        v5969 = 3u;
                    } else {
                        bool v5956 = (v5941 >= 0.0f);
                        bool v5957 = (v5925 && v5956);
                        bool v5958 = (v5922 && v5957);
                        bool v5959 = (v5920 && v5958);
                        uint v5960 = (v5959 ? 1u : 0u);
                        bool v5963 = (v5945 < 0.0f);
                        bool v5964 = (v5925 && v5963);
                        bool v5965 = (v5922 && v5964);
                        bool v5966 = (v5920 && v5965);
                        uint v5967 = (v5966 ? v5960 : 2u);
                        uint v5968 = simd_broadcast_first(v5967);
                        v5969 = v5968;
                    }
                    bool v5973 = (v5941 < 0.0f);
                    bool v5974 = (v5969 == 0u);
                    bool v5975 = (v5973 || v5974);
                    if (v5975) {
                        v6160 = v5969;
                        v6161 = 3212836864u;
                    } else {
                        float v5977 = (v281 - v388);
                        float v5980 = (v277 - v392);
                        v5981 = as_type<uint>(v5980);
                        float v5983 = (v285 - v384);
                        v5987 = (v5937 >= 0.0f);
                        v5988 = uint(v106 + 48u);
                        float v5989 = (v5977 * v5977);
                        bool v5990 = (v5977 == 0.0f);
                        float v5993 = (v5990 ? 0.0f : v5989);
                        float v5995 = fma(v5980, v5980, v5993);
                        float v5997 = fma(v5983, v5983, v5995);
                        v5998 = as_type<uint>(v5997);
                        v5999 = sqrt(v5997);
                        v6000 = as_type<uint>(v5999);
                        v6002 = (v5937 > v5999);
                        bool v6003 = (v6002 != true);
                        bool v6004 = (v5987 ? v6003 : true);
                        if (v6004) {
                            v6047 = v6000;
                            v6048 = v5981;
                            v6049 = v5998;
                            v6050 = v5969;
                            v6051 = 3212836864u;
                        } else {
                            v6006 = (v5937 - v5999);
                            v6007 = as_type<uint>(v6006);
                            constant _Buf *_b187 = _BUF(v59);
                            _U4 v6014 = _U4{_ldc(_b187->p, _b187->meta, v5988), 0u, 0u, 0u};
                            v6015 = as_type<float>(v6014.x);
                            v6016 = as_type<uint>(v6015);
                            float v6031 = (1.0f / v6015);
                            bool v6034 = (v6006 < v6015);
                            float v6035 = (v6006 * v6031);
                            bool v6036 = (v6006 == 0.0f);
                            bool v6037 = (v6031 == 0.0f);
                            bool v6038 = (v6036 || v6037);
                            float v6039 = (v6038 ? 0.0f : v6035);
                            uint v6040 = as_type<uint>(v6039);
                            bool v6041 = (v6002 && v6034);
                            bool v6042 = (v5987 && v6041);
                            bool v6043 = (v5925 && v6042);
                            bool v6044 = (v5922 && v6043);
                            bool v6045 = (v5920 && v6044);
                            uint v6046 = (v6045 ? v6040 : 3212836864u);
                            v6047 = v6007;
                            v6048 = v6016;
                            v6049 = v6040;
                            v6050 = 0u;
                            v6051 = v6046;
                        }
                        bool v6052 = (v5987 && v6002);
                        if (v6052) {
                            v6155 = v6050;
                            v6156 = v6051;
                        } else {
                            v11 = 0u;
                            v6055 = 0u;
                            v6056 = v6048;
                            v6057 = v6049;
                            while (true) {
                                v6059 = uint(v6055 + 1u);
                                bool v6060 = (v6059 >= v5969);
                                if (v6060) {
                                    v6077 = v6056;
                                    v6078 = 4294967295u;
                                } else {
                                    bool v6061 = (v6059 == 2u);
                                    uint v6062 = (v6061 ? v5946 : v5942);
                                    bool v6063 = (v6059 == 3u);
                                    v6064 = (v6063 ? v5950 : v6062);
                                    float v6065 = as_type<float>(v6064);
                                    bool v6067 = (v6065 >= 0.0f);
                                    float v6069 = as_type<float>(v6047);
                                    bool v6070 = (v6065 > v6069);
                                    bool v6071 = (v6067 && v6070);
                                    v6072 = (v6071 ? 0u : v6057);
                                    bool v6073 = (v6070 != true);
                                    bool v6074 = (v6067 ? v6073 : true);
                                    if (v6074) {
                                        uint v6075 = uint(v11 + 1u);
                                        bool v6076 = (v6075 < 4096u);
                                        if (v6076) {
                                            v11 = v6075;
                                            v6055 = v6059;
                                            v6056 = v6064;
                                            v6057 = v6072;
                                            continue;
                                        } else {
                                            _jmp = 871u; break;
                                        }
                                    } else {
                                        v6077 = v6064;
                                        v6078 = v6072;
                                    }
                                }
                                break;
                            }
                            if (_jmp == 871u) break;
                            v6079 = (4294967295u == v6078);
                            bool v6080 = (v6002 ? false : v6079);
                            bool v6081 = (v5987 ? v6080 : v6079);
                            v6082 = (v6081 ? 3212836864u : v6051);
                            v6083 = (v6081 ? v5969 : v6059);
                            bool v6084 = (v6002 || v6079);
                            bool v6085 = (v5987 ? v6084 : v6079);
                            if (v6085) {
                                v6155 = v6083;
                                v6156 = v6082;
                            } else {
                                float v6086 = as_type<float>(v6077);
                                float v6087 = as_type<float>(v6047);
                                v6088 = (v6086 - v6087);
                                v6090 = (3u != v6083);
                                bool v6091 = (v6090 != true);
                                bool v6092 = (v6002 || v6091);
                                bool v6093 = (v5987 ? v6092 : v6091);
                                if (v6093) {
                                    v6133 = 0u;
                                } else {
                                    constant _Buf *_b188 = _BUF(v59);
                                    _U4 v6100 = _U4{_ldc(_b188->p, _b188->meta, v5988), 0u, 0u, 0u};
                                    float v6101 = as_type<float>(v6100.x);
                                    uint v6102 = as_type<uint>(v6101);
                                    uint v6103 = uint(v5988 + 4u);
                                    constant _Buf *_b189 = _BUF(v59);
                                    _U4 v6104 = _U4{_ldc(_b189->p, _b189->meta, v6103), 0u, 0u, 0u};
                                    float v6105 = as_type<float>(v6104.x);
                                    uint v6106 = as_type<uint>(v6105);
                                    uint v6107 = uint(v5988 + 8u);
                                    constant _Buf *_b190 = _BUF(v59);
                                    _U4 v6108 = _U4{_ldc(_b190->p, _b190->meta, v6107), 0u, 0u, 0u};
                                    float v6109 = as_type<float>(v6108.x);
                                    uint v6110 = as_type<uint>(v6109);
                                    bool v6115 = (1u == v6083);
                                    bool v6116 = (v6090 && v6115);
                                    bool v6117 = (v6079 ? false : v6116);
                                    bool v6118 = (v6002 ? false : v6117);
                                    bool v6119 = (v5987 ? v6118 : v6117);
                                    bool v6120 = (v5925 && v6119);
                                    bool v6121 = (v5922 && v6120);
                                    bool v6122 = (v5920 && v6121);
                                    uint v6123 = (v6122 ? v6106 : v6102);
                                    bool v6124 = (2u == v6083);
                                    bool v6125 = (v6090 && v6124);
                                    bool v6126 = (v6079 ? false : v6125);
                                    bool v6127 = (v6002 ? false : v6126);
                                    bool v6128 = (v5987 ? v6127 : v6126);
                                    bool v6129 = (v5925 && v6128);
                                    bool v6130 = (v5922 && v6129);
                                    bool v6131 = (v5920 && v6130);
                                    uint v6132 = (v6131 ? v6110 : v6123);
                                    v6133 = v6132;
                                }
                                float v6134 = as_type<float>(v6133);
                                float v6135 = (1.0f / v6134);
                                bool v6138 = (v6088 < v6134);
                                float v6139 = (v6088 * v6135);
                                bool v6140 = (v6088 == 0.0f);
                                bool v6141 = (v6135 == 0.0f);
                                bool v6142 = (v6140 || v6141);
                                float v6143 = (v6142 ? 0.0f : v6139);
                                uint v6144 = as_type<uint>(v6143);
                                bool v6145 = (v6079 ? false : v6138);
                                bool v6146 = (v6002 ? false : v6145);
                                bool v6147 = (v5987 ? v6146 : v6145);
                                bool v6148 = (v5925 && v6147);
                                bool v6149 = (v5922 && v6148);
                                bool v6150 = (v5920 && v6149);
                                uint v6151 = (v6150 ? v6144 : 3212836864u);
                                v6155 = v6083;
                                v6156 = v6151;
                            }
                        }
                        v6160 = v6155;
                        v6161 = v6156;
                    }
                    uint v6162 = uint(v106 + 68u);
                    float v6164 = as_type<float>(v6161);
                    bool v6165 = (-1.0f < v6164);
                    constant _Buf *_b191 = _BUF(v59);
                    _U4 v6172 = _U4{_ldc(_b191->p, _b191->meta, v6162), 0u, 0u, 0u};
                    float v6173 = as_type<float>(v6172.x);
                    uint v6174 = as_type<uint>(v6173);
                    uint v6175 = uint(1u & v6174);
                    bool v6177 = (v6175 == 1u);
                    bool v6180 = (0.5f > v6164);
                    bool v6181 = (v5969 > v6160);
                    bool v6182 = (v6165 && v6177);
                    v6183 = (v6182 ? 3212836864u : v6161);
                    bool v6184 = (v6180 && v6181);
                    bool v6185 = (v6177 && v6184);
                    bool v6186 = (v6165 && v6185);
                    bool v6187 = (v5925 && v6186);
                    bool v6188 = (v5922 && v6187);
                    bool v6189 = (v5920 && v6188);
                    uint v6192 = uint(v6189);
                    uint v6193 = uint(v6160 + v6192);
                    v6197 = (v6182 ? v6193 : v6160);
                    v6199 = as_type<float>(v6183);
                    bool v6200 = (0.0f <= v6199);
                    if (v6200) {
                        bool v6203 = (0.003921569f > v6199);
                        bool v6204 = (v5969 > v6197);
                        uint v6205 = (v6203 ? 3212836864u : v6183);
                        bool v6206 = (v6203 && v6204);
                        bool v6208 = (v5925 && v6206);
                        bool v6209 = (v5922 && v6208);
                        bool v6210 = (v5920 && v6209);
                        uint v6213 = uint(v6210);
                        uint v6214 = uint(v6197 + v6213);
                        uint v6218 = (v6203 ? v6214 : v6197);
                        float v6220 = as_type<float>(v6205);
                        bool v6221 = (0.99607843f >= v6220);
                        bool v6222 = (v6203 != true);
                        bool v6223 = (v6203 ? false : v6221);
                        bool v6225 = (v5925 && v6223);
                        bool v6226 = (v5922 && v6225);
                        bool v6227 = (v5920 && v6226);
                        uint v6228 = (v6227 ? v6205 : 3212836864u);
                        uint v6229 = (v6222 ? v6228 : v6205);
                        v6230 = v6218;
                        v6231 = v6229;
                    } else {
                        v6230 = v6197;
                        v6231 = v6183;
                    }
                    float v6233 = as_type<float>(v6231);
                    v6234 = (0.0f <= v6233);
                    v6235 = (v5969 > v6230);
                    uint v6236 = uint(v77 + 36u);
                    uint v6237 = uint(v106 + 104u);
                    uint v6238 = uint(v106 + 128u);
                    uint v6239 = uint(v77 + 16u);
                    uint v6240 = uint(v77 + 80u);
                    constant _Buf *_b192 = _BUF(v59);
                    _U4 v6247 = _U4{_ldc(_b192->p, _b192->meta, v6238), 0u, 0u, 0u};
                    float v6248 = as_type<float>(v6247.x);
                    v6249 = as_type<uint>(v6248);
                    constant _Buf *_b193 = _BUF(v59);
                    _U4 v6252 = _U4{_ldc(_b193->p, _b193->meta, v6237), 0u, 0u, 0u};
                    float v6253 = as_type<float>(v6252.x);
                    v6254 = as_type<uint>(v6253);
                    constant _Buf *_b194 = _BUF(v59);
                    _U4 v6257 = _U4{_ldc(_b194->p, _b194->meta, v6240), 0u, 0u, 0u};
                    float v6258 = as_type<float>(v6257.x);
                    v6259 = as_type<uint>(v6258);
                    uint v6260 = uint(v6240 + 4u);
                    constant _Buf *_b195 = _BUF(v59);
                    _U4 v6261 = _U4{_ldc(_b195->p, _b195->meta, v6260), 0u, 0u, 0u};
                    float v6262 = as_type<float>(v6261.x);
                    v6263 = as_type<uint>(v6262);
                    uint v6264 = uint(v6240 + 8u);
                    constant _Buf *_b196 = _BUF(v59);
                    _U4 v6265 = _U4{_ldc(_b196->p, _b196->meta, v6264), 0u, 0u, 0u};
                    float v6266 = as_type<float>(v6265.x);
                    v6267 = as_type<uint>(v6266);
                    bool v6272 = (v6234 && v6235);
                    bool v6273 = (v5925 && v6272);
                    bool v6274 = (v5922 && v6273);
                    bool v6275 = (v5920 && v6274);
                    uint v6276 = (v6275 ? v6231 : 1065353216u);
                    constant _Buf *_b197 = _BUF(v59);
                    _U4 v6279 = _U4{_ldc(_b197->p, _b197->meta, v6239), 0u, 0u, 0u};
                    float v6280 = as_type<float>(v6279.x);
                    v6281 = as_type<uint>(v6280);
                    uint v6282 = uint(v6239 + 4u);
                    constant _Buf *_b198 = _BUF(v59);
                    _U4 v6283 = _U4{_ldc(_b198->p, _b198->meta, v6282), 0u, 0u, 0u};
                    float v6284 = as_type<float>(v6283.x);
                    v6285 = as_type<uint>(v6284);
                    uint v6286 = uint(v6239 + 8u);
                    constant _Buf *_b199 = _BUF(v59);
                    _U4 v6287 = _U4{_ldc(_b199->p, _b199->meta, v6286), 0u, 0u, 0u};
                    float v6288 = as_type<float>(v6287.x);
                    v6289 = as_type<uint>(v6288);
                    constant _Buf *_b200 = _BUF(v59);
                    _U4 v6296 = _U4{_ldc(_b200->p, _b200->meta, v6236), 0u, 0u, 0u};
                    float v6297 = as_type<float>(v6296.x);
                    v6298 = as_type<uint>(v6297);
                    uint v6299 = uint(v57 + 5920u);
                    v6300 = uint(v6299 >> 5u);
                    float v6307 = fmax(v733, v733);
                    uint v6311 = uint(v642 & 2147483647u);
                    bool v6312 = (v6311 == 0u);
                    float v6315 = (v6312 ? v733 : v6307);
                    float v6316 = fmin(fmax(v6315, 0.0f), 1.0f);
                    v6318 = as_type<float>(v6276);
                    float v6320 = (v6318 + v6318);
                    float v6321 = fmin(fmax(v6320, 0.0f), 1.0f);
                    v6323 = uint(v106 + 108u);
                    v6324 = uint(v106 + 112u);
                    v6325 = uint(v106 + 116u);
                    float v6326 = (v6316 * v6321);
                    bool v6327 = (v6316 == 0.0f);
                    bool v6328 = (v6321 == 0.0f);
                    bool v6329 = (v6327 || v6328);
                    v6330 = (v6329 ? 0.0f : v6326);
                    float v6333 = (v6330 * v733);
                    v6334 = (v6330 == 0.0f);
                    bool v6336 = (v6334 || v736);
                    float v6337 = (v6336 ? 0.0f : v6333);
                    bool v6340 = (0.03125f < v6337);
                    if (v6340) {
                        float v6342 = (255.0f * v6330);
                        float v6346 = (v6334 ? 0.0f : v6342);
                        float v6350 = (255.0f * v733);
                        float v6354 = (v736 ? 0.0f : v6350);
                        bool v6357 = (0.0f <= v6330);
                        uint v6358 = uint(v6346);
                        uint v6359 = uint(v6358 << 16u);
                        uint v6361 = uint(v6354);
                        uint v6362 = uint(16711680u & v6359);
                        bool v6364 = (v5925 && v6357);
                        bool v6365 = (v5922 && v6364);
                        bool v6366 = (v5920 && v6365);
                        uint v6367 = (v6366 ? v6362 : 16711680u);
                        uint v6369 = uint(v88 & 255u);
                        uint v6372 = uint(v88 >> 8u);
                        uint v6373 = uint(v6372 & 255u);
                        uint v6374 = uint(v6373 << 8u);
                        uint v6375 = uint(v6369 | v6374);
                        uint v6377 = uint(v6361 & 255u);
                        uint v6378 = uint(v6377 << 24u);
                        uint v6379 = uint(v6375 | v6378);
                        v6380 = uint(v6379 | v6367);
                        bool v6381 = (0u == v6230);
                        if (v6381) {
                            constant _Buf *_b201 = _BUF(v59);
                            _U4 v6389 = _U4{_ldc(_b201->p, _b201->meta, v107), 0u, 0u, 0u};
                            float v6390 = as_type<float>(v6389.x);
                            v6391 = as_type<uint>(v6390);
                            if (v3266) {
                                constant _Buf *_b202 = _BUF(v59);
                                _U4 v6398 = _U4{_ldc(_b202->p, _b202->meta, v6323), 0u, 0u, 0u};
                                float v6399 = as_type<float>(v6398.x);
                                v6400 = as_type<uint>(v6399);
                                bool v6401 = (v6400 == 0u);
                                bool v6402 = (v6391 == 4294967295u);
                                bool v6403 = (v6401 || v6402);
                                if (v6403) {
                                    v6489 = v6380;
                                } else {
                                    v6404 = uint(v6298 + 4u);
                                    uint v6405 = uint(v6254 * 20u);
                                    uint v6406 = uint(v6404 + v6405);
                                    bool v6407 = (v6254 >= v6259);
                                    constant _Buf *_b203 = _BUF(v6300);
                                    v6413 = ((ulong(v6406) + 4ul <= (_b203->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b203->p + (v6406 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                    if (v6407) {
                                    } else {
                                        uint v6415 = uint(v6254 << 2u);
                                        uint v6418 = uint(v6254 << 4u);
                                        uint v6420 = uint(v6415 + v6263);
                                        uint v6421 = uint(v6418 + v6267);
                                        constant _Buf *_b204 = _BUF(v59);
                                        _U4 v6428 = _U4{_ldc(_b204->p, _b204->meta, v6420), 0u, 0u, 0u};
                                        float v6429 = as_type<float>(v6428.x);
                                        uint v6430 = as_type<uint>(v6429);
                                        constant _Buf *_b205 = _BUF(v6300);
                                        uint v6436 = ((ulong(v6421) + 4ul <= (_b205->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b205->p + (v6421 & ~3u)), v6430, memory_order_relaxed) : 0u);
                                    }
                                    uint v6439 = uint(v6413 << 2u);
                                    uint v6440 = uint(v6439 + v6391);
                                    bool v6441 = (v6400 < 2u);
                                    constant _Buf *_b206 = _BUF(v6300);
                                    _stc(_b206->p, _b206->meta, v6440, v6380);
                                    if (v6441) {
                                        v6489 = v6380;
                                    } else {
                                        v12 = 0u;
                                        v6448 = 1u;
                                        while (true) {
                                            v6450 = uint(v6448 + v6254);
                                            uint v6451 = uint(v6450 * 20u);
                                            uint v6452 = uint(v6404 + v6451);
                                            bool v6453 = (v6450 >= v6259);
                                            constant _Buf *_b207 = _BUF(v6300);
                                            uint v6459 = ((ulong(v6452) + 4ul <= (_b207->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b207->p + (v6452 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                            if (v6453) {
                                                v6483 = 1u;
                                            } else {
                                                uint v6461 = uint(v6450 << 2u);
                                                uint v6464 = uint(v6450 << 4u);
                                                uint v6466 = uint(v6461 + v6263);
                                                uint v6467 = uint(v6464 + v6267);
                                                constant _Buf *_b208 = _BUF(v59);
                                                _U4 v6474 = _U4{_ldc(_b208->p, _b208->meta, v6466), 0u, 0u, 0u};
                                                float v6475 = as_type<float>(v6474.x);
                                                uint v6476 = as_type<uint>(v6475);
                                                constant _Buf *_b209 = _BUF(v6300);
                                                uint v6482 = ((ulong(v6467) + 4ul <= (_b209->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b209->p + (v6467 & ~3u)), v6476, memory_order_relaxed) : 0u);
                                                v6483 = v6476;
                                            }
                                            uint v6484 = uint(v6448 + 1u);
                                            bool v6485 = (v6484 == v6400);
                                            uint v6486 = uint(v12 + 1u);
                                            bool v6487 = (v6486 >= 4096u);
                                            bool v6488 = (v6485 || v6487);
                                            if (v6488) {
                                                v6489 = v6483;
                                            } else {
                                                v12 = v6486;
                                                v6448 = v6484;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                                v6716 = v6489;
                            } else {
                                v6492 = (v6391 == 4294967295u);
                                v6493 = uint(v6298 + 4u);
                                v6494 = (v6259 > v6254);
                                uint v6496 = uint(v6254 << 2u);
                                v6498 = uint(v6496 + v6263);
                                v13 = 0u;
                                v6499 = 0u;
                                v6500 = v5917;
                                while (true) {
                                    bool v6502 = (0u != v6500);
                                    if (v6502) {
                                        constant _Buf *_b210 = _BUF(v59);
                                        _U4 v6509 = _U4{_ldc(_b210->p, _b210->meta, v6323), 0u, 0u, 0u};
                                        float v6510 = as_type<float>(v6509.x);
                                        uint v6511 = as_type<uint>(v6510);
                                        v6512 = uint(v6499 * v6249);
                                        v6513 = uint(v6511 + v6512);
                                        bool v6514 = (v6513 <= v6512);
                                        bool v6515 = (v6492 || v6514);
                                        if (v6515) {
                                        } else {
                                            v6516 = uint(v6512 + v6254);
                                            uint v6517 = uint(v6516 * 20u);
                                            uint v6518 = uint(v6493 + v6517);
                                            constant _Buf *_b211 = _BUF(v6300);
                                            v6524 = ((ulong(v6518) + 4ul <= (_b211->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b211->p + (v6518 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                            if (v6494) {
                                                constant _Buf *_b212 = _BUF(v59);
                                                _U4 v6531 = _U4{_ldc(_b212->p, _b212->meta, v6498), 0u, 0u, 0u};
                                                float v6532 = as_type<float>(v6531.x);
                                                uint v6533 = as_type<uint>(v6532);
                                                uint v6535 = uint(v6516 << 4u);
                                                uint v6537 = uint(v6535 + v6267);
                                                constant _Buf *_b213 = _BUF(v6300);
                                                uint v6543 = ((ulong(v6537) + 4ul <= (_b213->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b213->p + (v6537 & ~3u)), v6533, memory_order_relaxed) : 0u);
                                            } else {
                                            }
                                            uint v6545 = uint(v6499 * v87);
                                            v6546 = uint(v6512 + 1u);
                                            uint v6547 = uint(v6545 + v6524);
                                            bool v6548 = (v6546 >= v6513);
                                            uint v6550 = uint(v6547 << 2u);
                                            uint v6551 = uint(v6550 + v6391);
                                            constant _Buf *_b214 = _BUF(v6300);
                                            _stc(_b214->p, _b214->meta, v6551, v6380);
                                            if (v6548) {
                                            } else {
                                                v6558 = uint(v6254 - v6512);
                                                v14 = 0u;
                                                v6559 = v6546;
                                                while (true) {
                                                    v6561 = uint(v6559 + v6254);
                                                    uint v6562 = uint(v6561 * 20u);
                                                    uint v6563 = uint(v6493 + v6562);
                                                    constant _Buf *_b215 = _BUF(v6300);
                                                    uint v6569 = ((ulong(v6563) + 4ul <= (_b215->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b215->p + (v6563 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    v6570 = uint(v6558 + v6559);
                                                    bool v6571 = (v6570 >= v6259);
                                                    if (v6571) {
                                                    } else {
                                                        uint v6573 = uint(v6570 << 2u);
                                                        uint v6576 = uint(v6561 << 4u);
                                                        uint v6578 = uint(v6573 + v6263);
                                                        uint v6579 = uint(v6576 + v6267);
                                                        constant _Buf *_b216 = _BUF(v59);
                                                        _U4 v6586 = _U4{_ldc(_b216->p, _b216->meta, v6578), 0u, 0u, 0u};
                                                        float v6587 = as_type<float>(v6586.x);
                                                        uint v6588 = as_type<uint>(v6587);
                                                        constant _Buf *_b217 = _BUF(v6300);
                                                        uint v6594 = ((ulong(v6579) + 4ul <= (_b217->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b217->p + (v6579 & ~3u)), v6588, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v6596 = uint(v6559 + 1u);
                                                    bool v6597 = (v6596 == v6513);
                                                    uint v6598 = uint(v14 + 1u);
                                                    bool v6599 = (v6598 >= 4096u);
                                                    bool v6600 = (v6597 || v6599);
                                                    if (v6600) {
                                                    } else {
                                                        v14 = v6598;
                                                        v6559 = v6596;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                    } else {
                                    }
                                    v6603 = uint(v6499 + 1u);
                                    bool v6604 = (v6603 == 2u);
                                    bool v6605 = (v6603 == 3u);
                                    uint v6606 = (v6604 ? v5914 : v5916);
                                    uint v6607 = (v6605 ? v5915 : v6606);
                                    bool v6608 = (0u != v6607);
                                    if (v6608) {
                                        constant _Buf *_b218 = _BUF(v59);
                                        _U4 v6615 = _U4{_ldc(_b218->p, _b218->meta, v6323), 0u, 0u, 0u};
                                        float v6616 = as_type<float>(v6615.x);
                                        uint v6617 = as_type<uint>(v6616);
                                        v6618 = uint(v6603 * v6249);
                                        v6619 = uint(v6617 + v6618);
                                        bool v6620 = (v6619 <= v6618);
                                        bool v6621 = (v6492 || v6620);
                                        if (v6621) {
                                        } else {
                                            v6622 = uint(v6618 + v6254);
                                            uint v6623 = uint(v6622 * 20u);
                                            uint v6624 = uint(v6493 + v6623);
                                            constant _Buf *_b219 = _BUF(v6300);
                                            v6630 = ((ulong(v6624) + 4ul <= (_b219->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b219->p + (v6624 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                            if (v6494) {
                                                constant _Buf *_b220 = _BUF(v59);
                                                _U4 v6637 = _U4{_ldc(_b220->p, _b220->meta, v6498), 0u, 0u, 0u};
                                                float v6638 = as_type<float>(v6637.x);
                                                uint v6639 = as_type<uint>(v6638);
                                                uint v6641 = uint(v6622 << 4u);
                                                uint v6643 = uint(v6641 + v6267);
                                                constant _Buf *_b221 = _BUF(v6300);
                                                uint v6649 = ((ulong(v6643) + 4ul <= (_b221->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b221->p + (v6643 & ~3u)), v6639, memory_order_relaxed) : 0u);
                                            } else {
                                            }
                                            uint v6651 = uint(v6603 * v87);
                                            v6652 = uint(v6618 + 1u);
                                            uint v6653 = uint(v6651 + v6630);
                                            bool v6654 = (v6652 >= v6619);
                                            uint v6656 = uint(v6653 << 2u);
                                            uint v6657 = uint(v6656 + v6391);
                                            constant _Buf *_b222 = _BUF(v6300);
                                            _stc(_b222->p, _b222->meta, v6657, v6380);
                                            if (v6654) {
                                            } else {
                                                v6664 = uint(v6254 - v6618);
                                                v15 = 0u;
                                                v6665 = v6652;
                                                while (true) {
                                                    v6667 = uint(v6665 + v6254);
                                                    uint v6668 = uint(v6667 * 20u);
                                                    uint v6669 = uint(v6493 + v6668);
                                                    constant _Buf *_b223 = _BUF(v6300);
                                                    uint v6675 = ((ulong(v6669) + 4ul <= (_b223->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b223->p + (v6669 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    v6676 = uint(v6664 + v6665);
                                                    bool v6677 = (v6676 >= v6259);
                                                    if (v6677) {
                                                    } else {
                                                        uint v6679 = uint(v6676 << 2u);
                                                        uint v6682 = uint(v6667 << 4u);
                                                        uint v6684 = uint(v6679 + v6263);
                                                        uint v6685 = uint(v6682 + v6267);
                                                        constant _Buf *_b224 = _BUF(v59);
                                                        _U4 v6692 = _U4{_ldc(_b224->p, _b224->meta, v6684), 0u, 0u, 0u};
                                                        float v6693 = as_type<float>(v6692.x);
                                                        uint v6694 = as_type<uint>(v6693);
                                                        constant _Buf *_b225 = _BUF(v6300);
                                                        uint v6700 = ((ulong(v6685) + 4ul <= (_b225->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b225->p + (v6685 & ~3u)), v6694, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v6702 = uint(v6665 + 1u);
                                                    bool v6703 = (v6702 == v6619);
                                                    uint v6704 = uint(v15 + 1u);
                                                    bool v6705 = (v6704 >= 4096u);
                                                    bool v6706 = (v6703 || v6705);
                                                    if (v6706) {
                                                    } else {
                                                        v15 = v6704;
                                                        v6665 = v6702;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                    } else {
                                    }
                                    uint v6709 = uint(v6603 + 1u);
                                    bool v6710 = (v6709 == 3u);
                                    bool v6711 = (v6709 == 4u);
                                    uint v6712 = (v6710 ? v5915 : v5914);
                                    uint v6713 = uint(v13 + 1u);
                                    bool v6714 = (v6713 >= 4096u);
                                    bool v6715 = (v6711 || v6714);
                                    if (v6715) {
                                        v6716 = v6380;
                                    } else {
                                        v13 = v6713;
                                        v6499 = v6709;
                                        v6500 = v6712;
                                        continue;
                                    }
                                    break;
                                }
                            }
                            v6719 = v6716;
                            v6722 = true;
                        } else {
                            v6719 = v6380;
                            v6722 = false;
                        }
                        if (v6722) {
                        } else {
                            bool v6723 = (1u == v6230);
                            if (v6723) {
                                if (v3266) {
                                    constant _Buf *_b226 = _BUF(v59);
                                    _U4 v6730 = _U4{_ldc(_b226->p, _b226->meta, v6323), 0u, 0u, 0u};
                                    float v6731 = as_type<float>(v6730.x);
                                    v6732 = as_type<uint>(v6731);
                                    uint v6733 = uint(v6323 + 4u);
                                    constant _Buf *_b227 = _BUF(v59);
                                    _U4 v6734 = _U4{_ldc(_b227->p, _b227->meta, v6733), 0u, 0u, 0u};
                                    float v6735 = as_type<float>(v6734.x);
                                    v6736 = as_type<uint>(v6735);
                                    bool v6737 = (v6736 <= v6732);
                                    bool v6738 = (v6281 == 4294967295u);
                                    bool v6739 = (v6737 || v6738);
                                    if (v6739) {
                                        v6827 = v6719;
                                    } else {
                                        v6740 = uint(v6732 + v6254);
                                        uint v6741 = uint(v6740 * 20u);
                                        v6742 = uint(v6298 + 4u);
                                        uint v6743 = uint(v6742 + v6741);
                                        bool v6744 = (v6740 >= v6259);
                                        constant _Buf *_b228 = _BUF(v6300);
                                        v6750 = ((ulong(v6743) + 4ul <= (_b228->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b228->p + (v6743 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                        if (v6744) {
                                        } else {
                                            uint v6752 = uint(v6740 << 2u);
                                            uint v6755 = uint(v6740 << 4u);
                                            uint v6757 = uint(v6752 + v6263);
                                            uint v6758 = uint(v6755 + v6267);
                                            constant _Buf *_b229 = _BUF(v59);
                                            _U4 v6765 = _U4{_ldc(_b229->p, _b229->meta, v6757), 0u, 0u, 0u};
                                            float v6766 = as_type<float>(v6765.x);
                                            uint v6767 = as_type<uint>(v6766);
                                            constant _Buf *_b230 = _BUF(v6300);
                                            uint v6773 = ((ulong(v6758) + 4ul <= (_b230->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b230->p + (v6758 & ~3u)), v6767, memory_order_relaxed) : 0u);
                                        }
                                        uint v6776 = uint(v6750 << 2u);
                                        uint v6777 = uint(v6776 + v6281);
                                        v6778 = uint(v6732 + 1u);
                                        bool v6779 = (v6778 >= v6736);
                                        constant _Buf *_b231 = _BUF(v6300);
                                        _stc(_b231->p, _b231->meta, v6777, v6719);
                                        if (v6779) {
                                            v6827 = v6719;
                                        } else {
                                            v16 = 0u;
                                            v6786 = v6778;
                                            while (true) {
                                                v6788 = uint(v6786 + v6254);
                                                uint v6789 = uint(v6788 * 20u);
                                                uint v6790 = uint(v6742 + v6789);
                                                bool v6791 = (v6788 >= v6259);
                                                constant _Buf *_b232 = _BUF(v6300);
                                                uint v6797 = ((ulong(v6790) + 4ul <= (_b232->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b232->p + (v6790 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v6791) {
                                                    v6821 = 1u;
                                                } else {
                                                    uint v6799 = uint(v6788 << 2u);
                                                    uint v6802 = uint(v6788 << 4u);
                                                    uint v6804 = uint(v6799 + v6263);
                                                    uint v6805 = uint(v6802 + v6267);
                                                    constant _Buf *_b233 = _BUF(v59);
                                                    _U4 v6812 = _U4{_ldc(_b233->p, _b233->meta, v6804), 0u, 0u, 0u};
                                                    float v6813 = as_type<float>(v6812.x);
                                                    uint v6814 = as_type<uint>(v6813);
                                                    constant _Buf *_b234 = _BUF(v6300);
                                                    uint v6820 = ((ulong(v6805) + 4ul <= (_b234->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b234->p + (v6805 & ~3u)), v6814, memory_order_relaxed) : 0u);
                                                    v6821 = v6814;
                                                }
                                                uint v6822 = uint(v6786 + 1u);
                                                bool v6823 = (v6822 == v6736);
                                                uint v6824 = uint(v16 + 1u);
                                                bool v6825 = (v6824 >= 4096u);
                                                bool v6826 = (v6823 || v6825);
                                                if (v6826) {
                                                    v6827 = v6821;
                                                } else {
                                                    v16 = v6824;
                                                    v6786 = v6822;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                    v7071 = v6827;
                                    v7074 = true;
                                } else {
                                    v6830 = (v6281 == 4294967295u);
                                    v6831 = uint(v6298 + 4u);
                                    v17 = 0u;
                                    v6832 = 0u;
                                    v6833 = v5917;
                                    while (true) {
                                        bool v6835 = (0u != v6833);
                                        if (v6835) {
                                            constant _Buf *_b235 = _BUF(v59);
                                            _U4 v6842 = _U4{_ldc(_b235->p, _b235->meta, v6323), 0u, 0u, 0u};
                                            float v6843 = as_type<float>(v6842.x);
                                            v6844 = as_type<uint>(v6843);
                                            uint v6845 = uint(v6323 + 4u);
                                            constant _Buf *_b236 = _BUF(v59);
                                            _U4 v6846 = _U4{_ldc(_b236->p, _b236->meta, v6845), 0u, 0u, 0u};
                                            float v6847 = as_type<float>(v6846.x);
                                            uint v6848 = as_type<uint>(v6847);
                                            v6849 = uint(v6832 * v6249);
                                            v6850 = uint(v6844 + v6849);
                                            v6851 = uint(v6848 + v6849);
                                            bool v6852 = (v6851 <= v6850);
                                            bool v6853 = (v6830 || v6852);
                                            if (v6853) {
                                            } else {
                                                v6854 = uint(v6850 + v6254);
                                                uint v6855 = uint(v6854 * 20u);
                                                v6856 = uint(v6844 + v6254);
                                                uint v6857 = uint(v6831 + v6855);
                                                bool v6858 = (v6856 >= v6259);
                                                constant _Buf *_b237 = _BUF(v6300);
                                                v6864 = ((ulong(v6857) + 4ul <= (_b237->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b237->p + (v6857 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v6858) {
                                                } else {
                                                    uint v6866 = uint(v6856 << 2u);
                                                    uint v6868 = uint(v6866 + v6263);
                                                    uint v6870 = uint(v6854 << 4u);
                                                    constant _Buf *_b238 = _BUF(v59);
                                                    _U4 v6878 = _U4{_ldc(_b238->p, _b238->meta, v6868), 0u, 0u, 0u};
                                                    float v6879 = as_type<float>(v6878.x);
                                                    uint v6880 = as_type<uint>(v6879);
                                                    uint v6881 = uint(v6870 + v6267);
                                                    constant _Buf *_b239 = _BUF(v6300);
                                                    uint v6887 = ((ulong(v6881) + 4ul <= (_b239->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b239->p + (v6881 & ~3u)), v6880, memory_order_relaxed) : 0u);
                                                }
                                                uint v6889 = uint(v6832 * v87);
                                                v6890 = uint(v6850 + 1u);
                                                uint v6891 = uint(v6889 + v6864);
                                                bool v6892 = (v6890 >= v6851);
                                                uint v6894 = uint(v6891 << 2u);
                                                uint v6895 = uint(v6894 + v6281);
                                                constant _Buf *_b240 = _BUF(v6300);
                                                _stc(_b240->p, _b240->meta, v6895, v6719);
                                                if (v6892) {
                                                } else {
                                                    v6902 = uint(v6254 - v6849);
                                                    v18 = 0u;
                                                    v6903 = v6890;
                                                    while (true) {
                                                        v6905 = uint(v6903 + v6254);
                                                        uint v6906 = uint(v6905 * 20u);
                                                        uint v6907 = uint(v6831 + v6906);
                                                        constant _Buf *_b241 = _BUF(v6300);
                                                        uint v6913 = ((ulong(v6907) + 4ul <= (_b241->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b241->p + (v6907 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        v6914 = uint(v6902 + v6903);
                                                        bool v6915 = (v6914 >= v6259);
                                                        if (v6915) {
                                                        } else {
                                                            uint v6917 = uint(v6914 << 2u);
                                                            uint v6920 = uint(v6905 << 4u);
                                                            uint v6922 = uint(v6917 + v6263);
                                                            uint v6923 = uint(v6920 + v6267);
                                                            constant _Buf *_b242 = _BUF(v59);
                                                            _U4 v6930 = _U4{_ldc(_b242->p, _b242->meta, v6922), 0u, 0u, 0u};
                                                            float v6931 = as_type<float>(v6930.x);
                                                            uint v6932 = as_type<uint>(v6931);
                                                            constant _Buf *_b243 = _BUF(v6300);
                                                            uint v6938 = ((ulong(v6923) + 4ul <= (_b243->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b243->p + (v6923 & ~3u)), v6932, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v6940 = uint(v6903 + 1u);
                                                        bool v6941 = (v6940 == v6851);
                                                        uint v6942 = uint(v18 + 1u);
                                                        bool v6943 = (v6942 >= 4096u);
                                                        bool v6944 = (v6941 || v6943);
                                                        if (v6944) {
                                                        } else {
                                                            v18 = v6942;
                                                            v6903 = v6940;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        } else {
                                        }
                                        v6947 = uint(v6832 + 1u);
                                        bool v6948 = (v6947 == 2u);
                                        bool v6949 = (v6947 == 3u);
                                        uint v6950 = (v6948 ? v5914 : v5916);
                                        uint v6951 = (v6949 ? v5915 : v6950);
                                        bool v6952 = (0u != v6951);
                                        if (v6952) {
                                            constant _Buf *_b244 = _BUF(v59);
                                            _U4 v6959 = _U4{_ldc(_b244->p, _b244->meta, v6323), 0u, 0u, 0u};
                                            float v6960 = as_type<float>(v6959.x);
                                            v6961 = as_type<uint>(v6960);
                                            uint v6962 = uint(v6323 + 4u);
                                            constant _Buf *_b245 = _BUF(v59);
                                            _U4 v6963 = _U4{_ldc(_b245->p, _b245->meta, v6962), 0u, 0u, 0u};
                                            float v6964 = as_type<float>(v6963.x);
                                            uint v6965 = as_type<uint>(v6964);
                                            v6966 = uint(v6947 * v6249);
                                            v6967 = uint(v6961 + v6966);
                                            v6968 = uint(v6965 + v6966);
                                            bool v6969 = (v6968 <= v6967);
                                            bool v6970 = (v6830 || v6969);
                                            if (v6970) {
                                            } else {
                                                v6971 = uint(v6967 + v6254);
                                                uint v6972 = uint(v6971 * 20u);
                                                v6973 = uint(v6961 + v6254);
                                                uint v6974 = uint(v6831 + v6972);
                                                bool v6975 = (v6973 >= v6259);
                                                constant _Buf *_b246 = _BUF(v6300);
                                                v6981 = ((ulong(v6974) + 4ul <= (_b246->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b246->p + (v6974 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v6975) {
                                                } else {
                                                    uint v6983 = uint(v6973 << 2u);
                                                    uint v6985 = uint(v6983 + v6263);
                                                    uint v6987 = uint(v6971 << 4u);
                                                    constant _Buf *_b247 = _BUF(v59);
                                                    _U4 v6995 = _U4{_ldc(_b247->p, _b247->meta, v6985), 0u, 0u, 0u};
                                                    float v6996 = as_type<float>(v6995.x);
                                                    uint v6997 = as_type<uint>(v6996);
                                                    uint v6998 = uint(v6987 + v6267);
                                                    constant _Buf *_b248 = _BUF(v6300);
                                                    uint v7004 = ((ulong(v6998) + 4ul <= (_b248->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b248->p + (v6998 & ~3u)), v6997, memory_order_relaxed) : 0u);
                                                }
                                                uint v7006 = uint(v6947 * v87);
                                                v7007 = uint(v6967 + 1u);
                                                uint v7008 = uint(v7006 + v6981);
                                                bool v7009 = (v7007 >= v6968);
                                                uint v7011 = uint(v7008 << 2u);
                                                uint v7012 = uint(v7011 + v6281);
                                                constant _Buf *_b249 = _BUF(v6300);
                                                _stc(_b249->p, _b249->meta, v7012, v6719);
                                                if (v7009) {
                                                } else {
                                                    v7019 = uint(v6254 - v6966);
                                                    v19 = 0u;
                                                    v7020 = v7007;
                                                    while (true) {
                                                        v7022 = uint(v7020 + v6254);
                                                        uint v7023 = uint(v7022 * 20u);
                                                        uint v7024 = uint(v6831 + v7023);
                                                        constant _Buf *_b250 = _BUF(v6300);
                                                        uint v7030 = ((ulong(v7024) + 4ul <= (_b250->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b250->p + (v7024 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        v7031 = uint(v7019 + v7020);
                                                        bool v7032 = (v7031 >= v6259);
                                                        if (v7032) {
                                                        } else {
                                                            uint v7034 = uint(v7031 << 2u);
                                                            uint v7037 = uint(v7022 << 4u);
                                                            uint v7039 = uint(v7034 + v6263);
                                                            uint v7040 = uint(v7037 + v6267);
                                                            constant _Buf *_b251 = _BUF(v59);
                                                            _U4 v7047 = _U4{_ldc(_b251->p, _b251->meta, v7039), 0u, 0u, 0u};
                                                            float v7048 = as_type<float>(v7047.x);
                                                            uint v7049 = as_type<uint>(v7048);
                                                            constant _Buf *_b252 = _BUF(v6300);
                                                            uint v7055 = ((ulong(v7040) + 4ul <= (_b252->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b252->p + (v7040 & ~3u)), v7049, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v7057 = uint(v7020 + 1u);
                                                        bool v7058 = (v7057 == v6968);
                                                        uint v7059 = uint(v19 + 1u);
                                                        bool v7060 = (v7059 >= 4096u);
                                                        bool v7061 = (v7058 || v7060);
                                                        if (v7061) {
                                                        } else {
                                                            v19 = v7059;
                                                            v7020 = v7057;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        } else {
                                        }
                                        uint v7064 = uint(v6947 + 1u);
                                        bool v7065 = (v7064 == 3u);
                                        bool v7066 = (v7064 == 4u);
                                        uint v7067 = (v7065 ? v5915 : v5914);
                                        uint v7068 = uint(v17 + 1u);
                                        bool v7069 = (v7068 >= 4096u);
                                        bool v7070 = (v7066 || v7069);
                                        if (v7070) {
                                            v7071 = v6719;
                                            v7074 = true;
                                        } else {
                                            v17 = v7068;
                                            v6832 = v7064;
                                            v6833 = v7067;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            } else {
                                v7071 = v6719;
                                v7074 = false;
                            }
                            if (v7074) {
                            } else {
                                bool v7075 = (2u == v6230);
                                if (v7075) {
                                    if (v3266) {
                                        constant _Buf *_b253 = _BUF(v59);
                                        _U4 v7082 = _U4{_ldc(_b253->p, _b253->meta, v6324), 0u, 0u, 0u};
                                        float v7083 = as_type<float>(v7082.x);
                                        v7084 = as_type<uint>(v7083);
                                        uint v7085 = uint(v6324 + 4u);
                                        constant _Buf *_b254 = _BUF(v59);
                                        _U4 v7086 = _U4{_ldc(_b254->p, _b254->meta, v7085), 0u, 0u, 0u};
                                        float v7087 = as_type<float>(v7086.x);
                                        v7088 = as_type<uint>(v7087);
                                        bool v7089 = (v7088 <= v7084);
                                        bool v7090 = (v6285 == 4294967295u);
                                        bool v7091 = (v7089 || v7090);
                                        if (v7091) {
                                            v7179 = v7071;
                                        } else {
                                            v7092 = uint(v7084 + v6254);
                                            uint v7093 = uint(v7092 * 20u);
                                            v7094 = uint(v6298 + 4u);
                                            uint v7095 = uint(v7094 + v7093);
                                            bool v7096 = (v7092 >= v6259);
                                            constant _Buf *_b255 = _BUF(v6300);
                                            v7102 = ((ulong(v7095) + 4ul <= (_b255->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b255->p + (v7095 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                            if (v7096) {
                                            } else {
                                                uint v7104 = uint(v7092 << 2u);
                                                uint v7107 = uint(v7092 << 4u);
                                                uint v7109 = uint(v7104 + v6263);
                                                uint v7110 = uint(v7107 + v6267);
                                                constant _Buf *_b256 = _BUF(v59);
                                                _U4 v7117 = _U4{_ldc(_b256->p, _b256->meta, v7109), 0u, 0u, 0u};
                                                float v7118 = as_type<float>(v7117.x);
                                                uint v7119 = as_type<uint>(v7118);
                                                constant _Buf *_b257 = _BUF(v6300);
                                                uint v7125 = ((ulong(v7110) + 4ul <= (_b257->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b257->p + (v7110 & ~3u)), v7119, memory_order_relaxed) : 0u);
                                            }
                                            uint v7128 = uint(v7102 << 2u);
                                            uint v7129 = uint(v7128 + v6285);
                                            v7130 = uint(v7084 + 1u);
                                            bool v7131 = (v7130 >= v7088);
                                            constant _Buf *_b258 = _BUF(v6300);
                                            _stc(_b258->p, _b258->meta, v7129, v7071);
                                            if (v7131) {
                                                v7179 = v7071;
                                            } else {
                                                v20 = 0u;
                                                v7138 = v7130;
                                                while (true) {
                                                    v7140 = uint(v7138 + v6254);
                                                    uint v7141 = uint(v7140 * 20u);
                                                    uint v7142 = uint(v7094 + v7141);
                                                    bool v7143 = (v7140 >= v6259);
                                                    constant _Buf *_b259 = _BUF(v6300);
                                                    uint v7149 = ((ulong(v7142) + 4ul <= (_b259->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b259->p + (v7142 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v7143) {
                                                        v7173 = 1u;
                                                    } else {
                                                        uint v7151 = uint(v7140 << 2u);
                                                        uint v7154 = uint(v7140 << 4u);
                                                        uint v7156 = uint(v7151 + v6263);
                                                        uint v7157 = uint(v7154 + v6267);
                                                        constant _Buf *_b260 = _BUF(v59);
                                                        _U4 v7164 = _U4{_ldc(_b260->p, _b260->meta, v7156), 0u, 0u, 0u};
                                                        float v7165 = as_type<float>(v7164.x);
                                                        uint v7166 = as_type<uint>(v7165);
                                                        constant _Buf *_b261 = _BUF(v6300);
                                                        uint v7172 = ((ulong(v7157) + 4ul <= (_b261->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b261->p + (v7157 & ~3u)), v7166, memory_order_relaxed) : 0u);
                                                        v7173 = v7166;
                                                    }
                                                    uint v7174 = uint(v7138 + 1u);
                                                    bool v7175 = (v7174 == v7088);
                                                    uint v7176 = uint(v20 + 1u);
                                                    bool v7177 = (v7176 >= 4096u);
                                                    bool v7178 = (v7175 || v7177);
                                                    if (v7178) {
                                                        v7179 = v7173;
                                                    } else {
                                                        v20 = v7176;
                                                        v7138 = v7174;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        v7423 = v7179;
                                        v7426 = true;
                                    } else {
                                        v7182 = (v6285 == 4294967295u);
                                        v7183 = uint(v6298 + 4u);
                                        v21 = 0u;
                                        v7184 = 0u;
                                        v7185 = v5917;
                                        while (true) {
                                            bool v7187 = (0u != v7185);
                                            if (v7187) {
                                                constant _Buf *_b262 = _BUF(v59);
                                                _U4 v7194 = _U4{_ldc(_b262->p, _b262->meta, v6324), 0u, 0u, 0u};
                                                float v7195 = as_type<float>(v7194.x);
                                                v7196 = as_type<uint>(v7195);
                                                uint v7197 = uint(v6324 + 4u);
                                                constant _Buf *_b263 = _BUF(v59);
                                                _U4 v7198 = _U4{_ldc(_b263->p, _b263->meta, v7197), 0u, 0u, 0u};
                                                float v7199 = as_type<float>(v7198.x);
                                                uint v7200 = as_type<uint>(v7199);
                                                v7201 = uint(v7184 * v6249);
                                                v7202 = uint(v7196 + v7201);
                                                v7203 = uint(v7200 + v7201);
                                                bool v7204 = (v7203 <= v7202);
                                                bool v7205 = (v7182 || v7204);
                                                if (v7205) {
                                                } else {
                                                    v7206 = uint(v7202 + v6254);
                                                    uint v7207 = uint(v7206 * 20u);
                                                    v7208 = uint(v7196 + v6254);
                                                    uint v7209 = uint(v7183 + v7207);
                                                    bool v7210 = (v7208 >= v6259);
                                                    constant _Buf *_b264 = _BUF(v6300);
                                                    v7216 = ((ulong(v7209) + 4ul <= (_b264->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b264->p + (v7209 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v7210) {
                                                    } else {
                                                        uint v7218 = uint(v7208 << 2u);
                                                        uint v7221 = uint(v7206 << 4u);
                                                        uint v7223 = uint(v7218 + v6263);
                                                        uint v7224 = uint(v7221 + v6267);
                                                        constant _Buf *_b265 = _BUF(v59);
                                                        _U4 v7231 = _U4{_ldc(_b265->p, _b265->meta, v7223), 0u, 0u, 0u};
                                                        float v7232 = as_type<float>(v7231.x);
                                                        uint v7233 = as_type<uint>(v7232);
                                                        constant _Buf *_b266 = _BUF(v6300);
                                                        uint v7239 = ((ulong(v7224) + 4ul <= (_b266->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b266->p + (v7224 & ~3u)), v7233, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v7241 = uint(v7184 * v87);
                                                    v7242 = uint(v7202 + 1u);
                                                    uint v7243 = uint(v7241 + v7216);
                                                    bool v7244 = (v7242 >= v7203);
                                                    uint v7246 = uint(v7243 << 2u);
                                                    uint v7247 = uint(v7246 + v6285);
                                                    constant _Buf *_b267 = _BUF(v6300);
                                                    _stc(_b267->p, _b267->meta, v7247, v7071);
                                                    if (v7244) {
                                                    } else {
                                                        v7254 = uint(v6254 - v7201);
                                                        v22 = 0u;
                                                        v7255 = v7242;
                                                        while (true) {
                                                            v7257 = uint(v7255 + v6254);
                                                            uint v7258 = uint(v7257 * 20u);
                                                            uint v7259 = uint(v7183 + v7258);
                                                            constant _Buf *_b268 = _BUF(v6300);
                                                            uint v7265 = ((ulong(v7259) + 4ul <= (_b268->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b268->p + (v7259 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                            v7266 = uint(v7254 + v7255);
                                                            bool v7267 = (v7266 >= v6259);
                                                            if (v7267) {
                                                            } else {
                                                                uint v7269 = uint(v7266 << 2u);
                                                                uint v7272 = uint(v7257 << 4u);
                                                                uint v7274 = uint(v7269 + v6263);
                                                                uint v7275 = uint(v7272 + v6267);
                                                                constant _Buf *_b269 = _BUF(v59);
                                                                _U4 v7282 = _U4{_ldc(_b269->p, _b269->meta, v7274), 0u, 0u, 0u};
                                                                float v7283 = as_type<float>(v7282.x);
                                                                uint v7284 = as_type<uint>(v7283);
                                                                constant _Buf *_b270 = _BUF(v6300);
                                                                uint v7290 = ((ulong(v7275) + 4ul <= (_b270->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b270->p + (v7275 & ~3u)), v7284, memory_order_relaxed) : 0u);
                                                            }
                                                            uint v7292 = uint(v7255 + 1u);
                                                            bool v7293 = (v7292 == v7203);
                                                            uint v7294 = uint(v22 + 1u);
                                                            bool v7295 = (v7294 >= 4096u);
                                                            bool v7296 = (v7293 || v7295);
                                                            if (v7296) {
                                                            } else {
                                                                v22 = v7294;
                                                                v7255 = v7292;
                                                                continue;
                                                            }
                                                            break;
                                                        }
                                                    }
                                                }
                                            } else {
                                            }
                                            v7299 = uint(v7184 + 1u);
                                            bool v7300 = (v7299 == 2u);
                                            bool v7301 = (v7299 == 3u);
                                            uint v7302 = (v7300 ? v5914 : v5916);
                                            uint v7303 = (v7301 ? v5915 : v7302);
                                            bool v7304 = (0u != v7303);
                                            if (v7304) {
                                                constant _Buf *_b271 = _BUF(v59);
                                                _U4 v7311 = _U4{_ldc(_b271->p, _b271->meta, v6324), 0u, 0u, 0u};
                                                float v7312 = as_type<float>(v7311.x);
                                                v7313 = as_type<uint>(v7312);
                                                uint v7314 = uint(v6324 + 4u);
                                                constant _Buf *_b272 = _BUF(v59);
                                                _U4 v7315 = _U4{_ldc(_b272->p, _b272->meta, v7314), 0u, 0u, 0u};
                                                float v7316 = as_type<float>(v7315.x);
                                                uint v7317 = as_type<uint>(v7316);
                                                v7318 = uint(v7299 * v6249);
                                                v7319 = uint(v7313 + v7318);
                                                v7320 = uint(v7317 + v7318);
                                                bool v7321 = (v7320 <= v7319);
                                                bool v7322 = (v7182 || v7321);
                                                if (v7322) {
                                                } else {
                                                    v7323 = uint(v7319 + v6254);
                                                    uint v7324 = uint(v7323 * 20u);
                                                    v7325 = uint(v7313 + v6254);
                                                    uint v7326 = uint(v7183 + v7324);
                                                    bool v7327 = (v7325 >= v6259);
                                                    constant _Buf *_b273 = _BUF(v6300);
                                                    v7333 = ((ulong(v7326) + 4ul <= (_b273->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b273->p + (v7326 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v7327) {
                                                    } else {
                                                        uint v7335 = uint(v7325 << 2u);
                                                        uint v7338 = uint(v7323 << 4u);
                                                        uint v7340 = uint(v7335 + v6263);
                                                        uint v7341 = uint(v7338 + v6267);
                                                        constant _Buf *_b274 = _BUF(v59);
                                                        _U4 v7348 = _U4{_ldc(_b274->p, _b274->meta, v7340), 0u, 0u, 0u};
                                                        float v7349 = as_type<float>(v7348.x);
                                                        uint v7350 = as_type<uint>(v7349);
                                                        constant _Buf *_b275 = _BUF(v6300);
                                                        uint v7356 = ((ulong(v7341) + 4ul <= (_b275->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b275->p + (v7341 & ~3u)), v7350, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v7358 = uint(v7299 * v87);
                                                    v7359 = uint(v7319 + 1u);
                                                    uint v7360 = uint(v7358 + v7333);
                                                    bool v7361 = (v7359 >= v7320);
                                                    uint v7363 = uint(v7360 << 2u);
                                                    uint v7364 = uint(v7363 + v6285);
                                                    constant _Buf *_b276 = _BUF(v6300);
                                                    _stc(_b276->p, _b276->meta, v7364, v7071);
                                                    if (v7361) {
                                                    } else {
                                                        v7371 = uint(v6254 - v7318);
                                                        v23 = 0u;
                                                        v7372 = v7359;
                                                        while (true) {
                                                            v7374 = uint(v7372 + v6254);
                                                            uint v7375 = uint(v7374 * 20u);
                                                            uint v7376 = uint(v7183 + v7375);
                                                            constant _Buf *_b277 = _BUF(v6300);
                                                            uint v7382 = ((ulong(v7376) + 4ul <= (_b277->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b277->p + (v7376 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                            v7383 = uint(v7371 + v7372);
                                                            bool v7384 = (v7383 >= v6259);
                                                            if (v7384) {
                                                            } else {
                                                                uint v7386 = uint(v7383 << 2u);
                                                                uint v7389 = uint(v7374 << 4u);
                                                                uint v7391 = uint(v7386 + v6263);
                                                                uint v7392 = uint(v7389 + v6267);
                                                                constant _Buf *_b278 = _BUF(v59);
                                                                _U4 v7399 = _U4{_ldc(_b278->p, _b278->meta, v7391), 0u, 0u, 0u};
                                                                float v7400 = as_type<float>(v7399.x);
                                                                uint v7401 = as_type<uint>(v7400);
                                                                constant _Buf *_b279 = _BUF(v6300);
                                                                uint v7407 = ((ulong(v7392) + 4ul <= (_b279->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b279->p + (v7392 & ~3u)), v7401, memory_order_relaxed) : 0u);
                                                            }
                                                            uint v7409 = uint(v7372 + 1u);
                                                            bool v7410 = (v7409 == v7320);
                                                            uint v7411 = uint(v23 + 1u);
                                                            bool v7412 = (v7411 >= 4096u);
                                                            bool v7413 = (v7410 || v7412);
                                                            if (v7413) {
                                                            } else {
                                                                v23 = v7411;
                                                                v7372 = v7409;
                                                                continue;
                                                            }
                                                            break;
                                                        }
                                                    }
                                                }
                                            } else {
                                            }
                                            uint v7416 = uint(v7299 + 1u);
                                            bool v7417 = (v7416 == 3u);
                                            bool v7418 = (v7416 == 4u);
                                            uint v7419 = (v7417 ? v5915 : v5914);
                                            uint v7420 = uint(v21 + 1u);
                                            bool v7421 = (v7420 >= 4096u);
                                            bool v7422 = (v7418 || v7421);
                                            if (v7422) {
                                                v7423 = v7071;
                                                v7426 = true;
                                            } else {
                                                v21 = v7420;
                                                v7184 = v7416;
                                                v7185 = v7419;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                } else {
                                    v7423 = v7071;
                                    v7426 = false;
                                }
                                if (v7426) {
                                } else {
                                    bool v7427 = (3u == v6230);
                                    if (v7427) {
                                        if (v3266) {
                                            constant _Buf *_b280 = _BUF(v59);
                                            _U4 v7434 = _U4{_ldc(_b280->p, _b280->meta, v6325), 0u, 0u, 0u};
                                            float v7435 = as_type<float>(v7434.x);
                                            v7436 = as_type<uint>(v7435);
                                            uint v7437 = uint(v6325 + 4u);
                                            constant _Buf *_b281 = _BUF(v59);
                                            _U4 v7438 = _U4{_ldc(_b281->p, _b281->meta, v7437), 0u, 0u, 0u};
                                            float v7439 = as_type<float>(v7438.x);
                                            v7440 = as_type<uint>(v7439);
                                            bool v7441 = (v7440 <= v7436);
                                            bool v7442 = (v6289 == 4294967295u);
                                            bool v7443 = (v7441 || v7442);
                                            if (v7443) {
                                            } else {
                                                v7444 = uint(v7436 + v6254);
                                                uint v7445 = uint(v7444 * 20u);
                                                v7446 = uint(v6298 + 4u);
                                                uint v7447 = uint(v7446 + v7445);
                                                bool v7448 = (v7444 >= v6259);
                                                constant _Buf *_b282 = _BUF(v6300);
                                                v7454 = ((ulong(v7447) + 4ul <= (_b282->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b282->p + (v7447 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v7448) {
                                                } else {
                                                    uint v7456 = uint(v7444 << 2u);
                                                    uint v7459 = uint(v7444 << 4u);
                                                    uint v7461 = uint(v7456 + v6263);
                                                    uint v7462 = uint(v7459 + v6267);
                                                    constant _Buf *_b283 = _BUF(v59);
                                                    _U4 v7469 = _U4{_ldc(_b283->p, _b283->meta, v7461), 0u, 0u, 0u};
                                                    float v7470 = as_type<float>(v7469.x);
                                                    uint v7471 = as_type<uint>(v7470);
                                                    constant _Buf *_b284 = _BUF(v6300);
                                                    uint v7477 = ((ulong(v7462) + 4ul <= (_b284->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b284->p + (v7462 & ~3u)), v7471, memory_order_relaxed) : 0u);
                                                }
                                                uint v7479 = uint(v7454 << 2u);
                                                uint v7480 = uint(v7479 + v6289);
                                                v7481 = uint(v7436 + 1u);
                                                bool v7482 = (v7481 >= v7440);
                                                constant _Buf *_b285 = _BUF(v6300);
                                                _stc(_b285->p, _b285->meta, v7480, v7423);
                                                if (v7482) {
                                                } else {
                                                    v24 = 0u;
                                                    v7489 = v7481;
                                                    while (true) {
                                                        v7491 = uint(v7489 + v6254);
                                                        uint v7492 = uint(v7491 * 20u);
                                                        uint v7493 = uint(v7446 + v7492);
                                                        bool v7494 = (v7491 >= v6259);
                                                        constant _Buf *_b286 = _BUF(v6300);
                                                        uint v7500 = ((ulong(v7493) + 4ul <= (_b286->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b286->p + (v7493 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v7494) {
                                                        } else {
                                                            uint v7502 = uint(v7491 << 2u);
                                                            uint v7505 = uint(v7491 << 4u);
                                                            uint v7507 = uint(v7502 + v6263);
                                                            uint v7508 = uint(v7505 + v6267);
                                                            constant _Buf *_b287 = _BUF(v59);
                                                            _U4 v7515 = _U4{_ldc(_b287->p, _b287->meta, v7507), 0u, 0u, 0u};
                                                            float v7516 = as_type<float>(v7515.x);
                                                            uint v7517 = as_type<uint>(v7516);
                                                            constant _Buf *_b288 = _BUF(v6300);
                                                            uint v7523 = ((ulong(v7508) + 4ul <= (_b288->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b288->p + (v7508 & ~3u)), v7517, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v7525 = uint(v7489 + 1u);
                                                        bool v7526 = (v7525 == v7440);
                                                        uint v7527 = uint(v24 + 1u);
                                                        bool v7528 = (v7527 >= 4096u);
                                                        bool v7529 = (v7526 || v7528);
                                                        if (v7529) {
                                                        } else {
                                                            v24 = v7527;
                                                            v7489 = v7525;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        } else {
                                            v7530 = (v6289 == 4294967295u);
                                            v7531 = uint(v6298 + 4u);
                                            v25 = 0u;
                                            v7532 = 0u;
                                            v7533 = v5917;
                                            while (true) {
                                                bool v7535 = (0u != v7533);
                                                if (v7535) {
                                                    constant _Buf *_b289 = _BUF(v59);
                                                    _U4 v7542 = _U4{_ldc(_b289->p, _b289->meta, v6325), 0u, 0u, 0u};
                                                    float v7543 = as_type<float>(v7542.x);
                                                    v7544 = as_type<uint>(v7543);
                                                    uint v7545 = uint(v6325 + 4u);
                                                    constant _Buf *_b290 = _BUF(v59);
                                                    _U4 v7546 = _U4{_ldc(_b290->p, _b290->meta, v7545), 0u, 0u, 0u};
                                                    float v7547 = as_type<float>(v7546.x);
                                                    uint v7548 = as_type<uint>(v7547);
                                                    v7549 = uint(v7532 * v6249);
                                                    v7550 = uint(v7544 + v7549);
                                                    v7551 = uint(v7548 + v7549);
                                                    bool v7552 = (v7551 <= v7550);
                                                    bool v7553 = (v7530 || v7552);
                                                    if (v7553) {
                                                    } else {
                                                        v7554 = uint(v7550 + v6254);
                                                        uint v7555 = uint(v7554 * 20u);
                                                        v7556 = uint(v7544 + v6254);
                                                        uint v7557 = uint(v7531 + v7555);
                                                        bool v7558 = (v7556 >= v6259);
                                                        constant _Buf *_b291 = _BUF(v6300);
                                                        v7564 = ((ulong(v7557) + 4ul <= (_b291->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b291->p + (v7557 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v7558) {
                                                        } else {
                                                            uint v7566 = uint(v7556 << 2u);
                                                            uint v7569 = uint(v7554 << 4u);
                                                            uint v7571 = uint(v7566 + v6263);
                                                            uint v7572 = uint(v7569 + v6267);
                                                            constant _Buf *_b292 = _BUF(v59);
                                                            _U4 v7579 = _U4{_ldc(_b292->p, _b292->meta, v7571), 0u, 0u, 0u};
                                                            float v7580 = as_type<float>(v7579.x);
                                                            uint v7581 = as_type<uint>(v7580);
                                                            constant _Buf *_b293 = _BUF(v6300);
                                                            uint v7587 = ((ulong(v7572) + 4ul <= (_b293->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b293->p + (v7572 & ~3u)), v7581, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v7589 = uint(v7532 * v87);
                                                        v7590 = uint(v7550 + 1u);
                                                        uint v7591 = uint(v7589 + v7564);
                                                        bool v7592 = (v7590 >= v7551);
                                                        uint v7594 = uint(v7591 << 2u);
                                                        uint v7595 = uint(v7594 + v6289);
                                                        constant _Buf *_b294 = _BUF(v6300);
                                                        _stc(_b294->p, _b294->meta, v7595, v7423);
                                                        if (v7592) {
                                                        } else {
                                                            v7602 = uint(v6254 - v7549);
                                                            v26 = 0u;
                                                            v7603 = v7590;
                                                            while (true) {
                                                                v7605 = uint(v7603 + v6254);
                                                                uint v7606 = uint(v7605 * 20u);
                                                                uint v7607 = uint(v7531 + v7606);
                                                                constant _Buf *_b295 = _BUF(v6300);
                                                                uint v7613 = ((ulong(v7607) + 4ul <= (_b295->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b295->p + (v7607 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                                v7614 = uint(v7602 + v7603);
                                                                bool v7615 = (v7614 >= v6259);
                                                                if (v7615) {
                                                                } else {
                                                                    uint v7617 = uint(v7614 << 2u);
                                                                    uint v7620 = uint(v7605 << 4u);
                                                                    uint v7622 = uint(v7617 + v6263);
                                                                    uint v7623 = uint(v7620 + v6267);
                                                                    constant _Buf *_b296 = _BUF(v59);
                                                                    _U4 v7630 = _U4{_ldc(_b296->p, _b296->meta, v7622), 0u, 0u, 0u};
                                                                    float v7631 = as_type<float>(v7630.x);
                                                                    uint v7632 = as_type<uint>(v7631);
                                                                    constant _Buf *_b297 = _BUF(v6300);
                                                                    uint v7638 = ((ulong(v7623) + 4ul <= (_b297->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b297->p + (v7623 & ~3u)), v7632, memory_order_relaxed) : 0u);
                                                                }
                                                                uint v7640 = uint(v7603 + 1u);
                                                                bool v7641 = (v7640 == v7551);
                                                                uint v7642 = uint(v26 + 1u);
                                                                bool v7643 = (v7642 >= 4096u);
                                                                bool v7644 = (v7641 || v7643);
                                                                if (v7644) {
                                                                } else {
                                                                    v26 = v7642;
                                                                    v7603 = v7640;
                                                                    continue;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    }
                                                } else {
                                                }
                                                v7647 = uint(v7532 + 1u);
                                                bool v7648 = (v7647 == 2u);
                                                bool v7649 = (v7647 == 3u);
                                                uint v7650 = (v7648 ? v5914 : v5916);
                                                uint v7651 = (v7649 ? v5915 : v7650);
                                                bool v7652 = (0u != v7651);
                                                if (v7652) {
                                                    constant _Buf *_b298 = _BUF(v59);
                                                    _U4 v7659 = _U4{_ldc(_b298->p, _b298->meta, v6325), 0u, 0u, 0u};
                                                    float v7660 = as_type<float>(v7659.x);
                                                    v7661 = as_type<uint>(v7660);
                                                    uint v7662 = uint(v6325 + 4u);
                                                    constant _Buf *_b299 = _BUF(v59);
                                                    _U4 v7663 = _U4{_ldc(_b299->p, _b299->meta, v7662), 0u, 0u, 0u};
                                                    float v7664 = as_type<float>(v7663.x);
                                                    uint v7665 = as_type<uint>(v7664);
                                                    v7666 = uint(v7647 * v6249);
                                                    v7667 = uint(v7661 + v7666);
                                                    v7668 = uint(v7665 + v7666);
                                                    bool v7669 = (v7668 <= v7667);
                                                    bool v7670 = (v7530 || v7669);
                                                    if (v7670) {
                                                    } else {
                                                        v7671 = uint(v7667 + v6254);
                                                        uint v7672 = uint(v7671 * 20u);
                                                        v7673 = uint(v7661 + v6254);
                                                        uint v7674 = uint(v7531 + v7672);
                                                        bool v7675 = (v7673 >= v6259);
                                                        constant _Buf *_b300 = _BUF(v6300);
                                                        v7681 = ((ulong(v7674) + 4ul <= (_b300->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b300->p + (v7674 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v7675) {
                                                        } else {
                                                            uint v7683 = uint(v7673 << 2u);
                                                            uint v7686 = uint(v7671 << 4u);
                                                            uint v7688 = uint(v7683 + v6263);
                                                            uint v7689 = uint(v7686 + v6267);
                                                            constant _Buf *_b301 = _BUF(v59);
                                                            _U4 v7696 = _U4{_ldc(_b301->p, _b301->meta, v7688), 0u, 0u, 0u};
                                                            float v7697 = as_type<float>(v7696.x);
                                                            uint v7698 = as_type<uint>(v7697);
                                                            constant _Buf *_b302 = _BUF(v6300);
                                                            uint v7704 = ((ulong(v7689) + 4ul <= (_b302->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b302->p + (v7689 & ~3u)), v7698, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v7706 = uint(v7647 * v87);
                                                        v7707 = uint(v7667 + 1u);
                                                        uint v7708 = uint(v7706 + v7681);
                                                        bool v7709 = (v7707 >= v7668);
                                                        uint v7711 = uint(v7708 << 2u);
                                                        uint v7712 = uint(v7711 + v6289);
                                                        constant _Buf *_b303 = _BUF(v6300);
                                                        _stc(_b303->p, _b303->meta, v7712, v7423);
                                                        if (v7709) {
                                                        } else {
                                                            v7719 = uint(v6254 - v7666);
                                                            v27 = 0u;
                                                            v7720 = v7707;
                                                            while (true) {
                                                                v7722 = uint(v7720 + v6254);
                                                                uint v7723 = uint(v7722 * 20u);
                                                                uint v7724 = uint(v7531 + v7723);
                                                                constant _Buf *_b304 = _BUF(v6300);
                                                                uint v7730 = ((ulong(v7724) + 4ul <= (_b304->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b304->p + (v7724 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                                v7731 = uint(v7719 + v7720);
                                                                bool v7732 = (v7731 >= v6259);
                                                                if (v7732) {
                                                                } else {
                                                                    uint v7734 = uint(v7731 << 2u);
                                                                    uint v7737 = uint(v7722 << 4u);
                                                                    uint v7739 = uint(v7734 + v6263);
                                                                    uint v7740 = uint(v7737 + v6267);
                                                                    constant _Buf *_b305 = _BUF(v59);
                                                                    _U4 v7747 = _U4{_ldc(_b305->p, _b305->meta, v7739), 0u, 0u, 0u};
                                                                    float v7748 = as_type<float>(v7747.x);
                                                                    uint v7749 = as_type<uint>(v7748);
                                                                    constant _Buf *_b306 = _BUF(v6300);
                                                                    uint v7755 = ((ulong(v7740) + 4ul <= (_b306->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b306->p + (v7740 & ~3u)), v7749, memory_order_relaxed) : 0u);
                                                                }
                                                                uint v7757 = uint(v7720 + 1u);
                                                                bool v7758 = (v7757 == v7668);
                                                                uint v7759 = uint(v27 + 1u);
                                                                bool v7760 = (v7759 >= 4096u);
                                                                bool v7761 = (v7758 || v7760);
                                                                if (v7761) {
                                                                } else {
                                                                    v27 = v7759;
                                                                    v7720 = v7757;
                                                                    continue;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    }
                                                } else {
                                                }
                                                uint v7764 = uint(v7647 + 1u);
                                                bool v7765 = (v7764 == 3u);
                                                bool v7766 = (v7764 == 4u);
                                                uint v7767 = (v7765 ? v5915 : v5914);
                                                uint v7768 = uint(v25 + 1u);
                                                bool v7769 = (v7768 >= 4096u);
                                                bool v7770 = (v7766 || v7769);
                                                if (v7770) {
                                                } else {
                                                    v25 = v7768;
                                                    v7532 = v7764;
                                                    v7533 = v7767;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    } else {
                                    }
                                }
                            }
                        }
                    } else {
                    }
                    bool v7772 = (v6235 != true);
                    bool v7773 = (v6234 ? v7772 : true);
                    if (v7773) {
                        _jmp = 793u; break;
                    } else {
                        float v7776 = (1.0f - v6318);
                        float v7777 = (v7776 * 2.0f);
                        float v7778 = fmin(fmax(v7777, 0.0f), 1.0f);
                        float v7781 = (v7778 * v733);
                        bool v7782 = (v7778 == 0.0f);
                        bool v7784 = (v7782 || v736);
                        v7785 = (v7784 ? 0.0f : v7781);
                        float v7788 = (v7785 * v733);
                        v7789 = (v7785 == 0.0f);
                        bool v7791 = (v7789 || v736);
                        float v7792 = (v7791 ? 0.0f : v7788);
                        bool v7795 = (0.03125f < v7792);
                        if (v7795) {
                            float v7797 = (255.0f * v7785);
                            float v7801 = (v7789 ? 0.0f : v7797);
                            float v7805 = (255.0f * v733);
                            float v7809 = (v736 ? 0.0f : v7805);
                            bool v7812 = (0.0f <= v7785);
                            uint v7813 = uint(v7801);
                            uint v7814 = uint(v7813 << 16u);
                            uint v7816 = uint(v7809);
                            uint v7817 = uint(16711680u & v7814);
                            uint v7819 = uint(v88 & 255u);
                            uint v7822 = uint(v88 >> 8u);
                            uint v7823 = uint(v7822 & 255u);
                            uint v7824 = uint(v7823 << 8u);
                            uint v7825 = uint(v7819 | v7824);
                            uint v7827 = uint(v7816 & 255u);
                            uint v7828 = uint(v7827 << 24u);
                            uint v7829 = uint(v7825 | v7828);
                            bool v7831 = (v6235 && v7812);
                            bool v7832 = (v6234 && v7831);
                            bool v7833 = (v5925 && v7832);
                            bool v7834 = (v5922 && v7833);
                            bool v7835 = (v5920 && v7834);
                            uint v7836 = (v7835 ? v7817 : 16711680u);
                            v7837 = uint(v7829 | v7836);
                            bool v7838 = (0u == v6230);
                            if (v7838) {
                                if (v3266) {
                                    constant _Buf *_b307 = _BUF(v59);
                                    _U4 v7845 = _U4{_ldc(_b307->p, _b307->meta, v6323), 0u, 0u, 0u};
                                    float v7846 = as_type<float>(v7845.x);
                                    v7847 = as_type<uint>(v7846);
                                    uint v7848 = uint(v6323 + 4u);
                                    constant _Buf *_b308 = _BUF(v59);
                                    _U4 v7849 = _U4{_ldc(_b308->p, _b308->meta, v7848), 0u, 0u, 0u};
                                    float v7850 = as_type<float>(v7849.x);
                                    v7851 = as_type<uint>(v7850);
                                    bool v7852 = (v7851 <= v7847);
                                    bool v7853 = (v6281 == 4294967295u);
                                    bool v7854 = (v7852 || v7853);
                                    if (v7854) {
                                        v7942 = v7837;
                                    } else {
                                        v7855 = uint(v7847 + v6254);
                                        uint v7856 = uint(v7855 * 20u);
                                        v7857 = uint(v6298 + 4u);
                                        uint v7858 = uint(v7857 + v7856);
                                        bool v7859 = (v7855 >= v6259);
                                        constant _Buf *_b309 = _BUF(v6300);
                                        v7865 = ((ulong(v7858) + 4ul <= (_b309->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b309->p + (v7858 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                        if (v7859) {
                                        } else {
                                            uint v7867 = uint(v7855 << 2u);
                                            uint v7870 = uint(v7855 << 4u);
                                            uint v7872 = uint(v7867 + v6263);
                                            uint v7873 = uint(v7870 + v6267);
                                            constant _Buf *_b310 = _BUF(v59);
                                            _U4 v7880 = _U4{_ldc(_b310->p, _b310->meta, v7872), 0u, 0u, 0u};
                                            float v7881 = as_type<float>(v7880.x);
                                            uint v7882 = as_type<uint>(v7881);
                                            constant _Buf *_b311 = _BUF(v6300);
                                            uint v7888 = ((ulong(v7873) + 4ul <= (_b311->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b311->p + (v7873 & ~3u)), v7882, memory_order_relaxed) : 0u);
                                        }
                                        uint v7891 = uint(v7865 << 2u);
                                        uint v7892 = uint(v7891 + v6281);
                                        v7893 = uint(v7847 + 1u);
                                        bool v7894 = (v7893 >= v7851);
                                        constant _Buf *_b312 = _BUF(v6300);
                                        _stc(_b312->p, _b312->meta, v7892, v7837);
                                        if (v7894) {
                                            v7942 = v7837;
                                        } else {
                                            v28 = 0u;
                                            v7901 = v7893;
                                            while (true) {
                                                v7903 = uint(v7901 + v6254);
                                                uint v7904 = uint(v7903 * 20u);
                                                uint v7905 = uint(v7857 + v7904);
                                                bool v7906 = (v7903 >= v6259);
                                                constant _Buf *_b313 = _BUF(v6300);
                                                uint v7912 = ((ulong(v7905) + 4ul <= (_b313->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b313->p + (v7905 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v7906) {
                                                    v7936 = 1u;
                                                } else {
                                                    uint v7914 = uint(v7903 << 2u);
                                                    uint v7917 = uint(v7903 << 4u);
                                                    uint v7919 = uint(v7914 + v6263);
                                                    uint v7920 = uint(v7917 + v6267);
                                                    constant _Buf *_b314 = _BUF(v59);
                                                    _U4 v7927 = _U4{_ldc(_b314->p, _b314->meta, v7919), 0u, 0u, 0u};
                                                    float v7928 = as_type<float>(v7927.x);
                                                    uint v7929 = as_type<uint>(v7928);
                                                    constant _Buf *_b315 = _BUF(v6300);
                                                    uint v7935 = ((ulong(v7920) + 4ul <= (_b315->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b315->p + (v7920 & ~3u)), v7929, memory_order_relaxed) : 0u);
                                                    v7936 = v7929;
                                                }
                                                uint v7937 = uint(v7901 + 1u);
                                                bool v7938 = (v7937 == v7851);
                                                uint v7939 = uint(v28 + 1u);
                                                bool v7940 = (v7939 >= 4096u);
                                                bool v7941 = (v7938 || v7940);
                                                if (v7941) {
                                                    v7942 = v7936;
                                                } else {
                                                    v28 = v7939;
                                                    v7901 = v7937;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                    v8187 = v7942;
                                    v8190 = v5917;
                                } else {
                                    v7945 = (v6281 == 4294967295u);
                                    v7946 = uint(v6298 + 4u);
                                    v29 = 0u;
                                    v7947 = 0u;
                                    v7950 = v5917;
                                    while (true) {
                                        bool v7951 = (0u != v7950);
                                        if (v7951) {
                                            constant _Buf *_b316 = _BUF(v59);
                                            _U4 v7958 = _U4{_ldc(_b316->p, _b316->meta, v6323), 0u, 0u, 0u};
                                            float v7959 = as_type<float>(v7958.x);
                                            v7960 = as_type<uint>(v7959);
                                            uint v7961 = uint(v6323 + 4u);
                                            constant _Buf *_b317 = _BUF(v59);
                                            _U4 v7962 = _U4{_ldc(_b317->p, _b317->meta, v7961), 0u, 0u, 0u};
                                            float v7963 = as_type<float>(v7962.x);
                                            uint v7964 = as_type<uint>(v7963);
                                            v7965 = uint(v7947 * v6249);
                                            v7966 = uint(v7960 + v7965);
                                            v7967 = uint(v7964 + v7965);
                                            bool v7968 = (v7967 <= v7966);
                                            bool v7969 = (v7945 || v7968);
                                            if (v7969) {
                                            } else {
                                                v7970 = uint(v7966 + v6254);
                                                uint v7971 = uint(v7970 * 20u);
                                                v7972 = uint(v7960 + v6254);
                                                uint v7973 = uint(v7946 + v7971);
                                                bool v7974 = (v7972 >= v6259);
                                                constant _Buf *_b318 = _BUF(v6300);
                                                v7980 = ((ulong(v7973) + 4ul <= (_b318->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b318->p + (v7973 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v7974) {
                                                } else {
                                                    uint v7982 = uint(v7972 << 2u);
                                                    uint v7985 = uint(v7970 << 4u);
                                                    uint v7987 = uint(v7982 + v6263);
                                                    uint v7988 = uint(v7985 + v6267);
                                                    constant _Buf *_b319 = _BUF(v59);
                                                    _U4 v7995 = _U4{_ldc(_b319->p, _b319->meta, v7987), 0u, 0u, 0u};
                                                    float v7996 = as_type<float>(v7995.x);
                                                    uint v7997 = as_type<uint>(v7996);
                                                    constant _Buf *_b320 = _BUF(v6300);
                                                    uint v8003 = ((ulong(v7988) + 4ul <= (_b320->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b320->p + (v7988 & ~3u)), v7997, memory_order_relaxed) : 0u);
                                                }
                                                uint v8005 = uint(v7947 * v87);
                                                v8006 = uint(v7966 + 1u);
                                                uint v8007 = uint(v8005 + v7980);
                                                bool v8008 = (v8006 >= v7967);
                                                uint v8010 = uint(v8007 << 2u);
                                                uint v8011 = uint(v8010 + v6281);
                                                constant _Buf *_b321 = _BUF(v6300);
                                                _stc(_b321->p, _b321->meta, v8011, v7837);
                                                if (v8008) {
                                                } else {
                                                    v8018 = uint(v6254 - v7965);
                                                    v30 = 0u;
                                                    v8019 = v8006;
                                                    while (true) {
                                                        v8021 = uint(v8019 + v6254);
                                                        uint v8022 = uint(v8021 * 20u);
                                                        uint v8023 = uint(v7946 + v8022);
                                                        v8024 = uint(v8018 + v8019);
                                                        constant _Buf *_b322 = _BUF(v6300);
                                                        uint v8030 = ((ulong(v8023) + 4ul <= (_b322->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b322->p + (v8023 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        bool v8031 = (v8024 >= v6259);
                                                        if (v8031) {
                                                        } else {
                                                            uint v8033 = uint(v8024 << 2u);
                                                            uint v8036 = uint(v8021 << 4u);
                                                            uint v8038 = uint(v8033 + v6263);
                                                            uint v8039 = uint(v8036 + v6267);
                                                            constant _Buf *_b323 = _BUF(v59);
                                                            _U4 v8046 = _U4{_ldc(_b323->p, _b323->meta, v8038), 0u, 0u, 0u};
                                                            float v8047 = as_type<float>(v8046.x);
                                                            uint v8048 = as_type<uint>(v8047);
                                                            constant _Buf *_b324 = _BUF(v6300);
                                                            uint v8054 = ((ulong(v8039) + 4ul <= (_b324->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b324->p + (v8039 & ~3u)), v8048, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v8056 = uint(v8019 + 1u);
                                                        bool v8057 = (v8056 == v7967);
                                                        uint v8058 = uint(v30 + 1u);
                                                        bool v8059 = (v8058 >= 4096u);
                                                        bool v8060 = (v8057 || v8059);
                                                        if (v8060) {
                                                        } else {
                                                            v30 = v8058;
                                                            v8019 = v8056;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        } else {
                                        }
                                        v8063 = uint(v7947 + 1u);
                                        bool v8064 = (v8063 == 2u);
                                        bool v8065 = (v8063 == 3u);
                                        uint v8066 = (v8064 ? v5914 : v5916);
                                        uint v8067 = (v8065 ? v5915 : v8066);
                                        bool v8068 = (0u != v8067);
                                        if (v8068) {
                                            constant _Buf *_b325 = _BUF(v59);
                                            _U4 v8075 = _U4{_ldc(_b325->p, _b325->meta, v6323), 0u, 0u, 0u};
                                            float v8076 = as_type<float>(v8075.x);
                                            v8077 = as_type<uint>(v8076);
                                            uint v8078 = uint(v6323 + 4u);
                                            constant _Buf *_b326 = _BUF(v59);
                                            _U4 v8079 = _U4{_ldc(_b326->p, _b326->meta, v8078), 0u, 0u, 0u};
                                            float v8080 = as_type<float>(v8079.x);
                                            uint v8081 = as_type<uint>(v8080);
                                            v8082 = uint(v8063 * v6249);
                                            v8083 = uint(v8077 + v8082);
                                            v8084 = uint(v8081 + v8082);
                                            bool v8085 = (v8084 <= v8083);
                                            bool v8086 = (v7945 || v8085);
                                            if (v8086) {
                                            } else {
                                                v8087 = uint(v8083 + v6254);
                                                uint v8088 = uint(v8087 * 20u);
                                                v8089 = uint(v8077 + v6254);
                                                uint v8090 = uint(v7946 + v8088);
                                                bool v8091 = (v8089 >= v6259);
                                                constant _Buf *_b327 = _BUF(v6300);
                                                v8097 = ((ulong(v8090) + 4ul <= (_b327->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b327->p + (v8090 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v8091) {
                                                } else {
                                                    uint v8099 = uint(v8089 << 2u);
                                                    uint v8102 = uint(v8087 << 4u);
                                                    uint v8104 = uint(v8099 + v6263);
                                                    uint v8105 = uint(v8102 + v6267);
                                                    constant _Buf *_b328 = _BUF(v59);
                                                    _U4 v8112 = _U4{_ldc(_b328->p, _b328->meta, v8104), 0u, 0u, 0u};
                                                    float v8113 = as_type<float>(v8112.x);
                                                    uint v8114 = as_type<uint>(v8113);
                                                    constant _Buf *_b329 = _BUF(v6300);
                                                    uint v8120 = ((ulong(v8105) + 4ul <= (_b329->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b329->p + (v8105 & ~3u)), v8114, memory_order_relaxed) : 0u);
                                                }
                                                uint v8122 = uint(v8063 * v87);
                                                v8123 = uint(v8083 + 1u);
                                                uint v8124 = uint(v8122 + v8097);
                                                bool v8125 = (v8123 >= v8084);
                                                uint v8127 = uint(v8124 << 2u);
                                                uint v8128 = uint(v8127 + v6281);
                                                constant _Buf *_b330 = _BUF(v6300);
                                                _stc(_b330->p, _b330->meta, v8128, v7837);
                                                if (v8125) {
                                                } else {
                                                    v8135 = uint(v6254 - v8082);
                                                    v31 = 0u;
                                                    v8136 = v8123;
                                                    while (true) {
                                                        v8138 = uint(v8136 + v6254);
                                                        uint v8139 = uint(v8138 * 20u);
                                                        uint v8140 = uint(v7946 + v8139);
                                                        v8141 = uint(v8135 + v8136);
                                                        constant _Buf *_b331 = _BUF(v6300);
                                                        uint v8147 = ((ulong(v8140) + 4ul <= (_b331->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b331->p + (v8140 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        bool v8148 = (v8141 >= v6259);
                                                        if (v8148) {
                                                        } else {
                                                            uint v8150 = uint(v8141 << 2u);
                                                            uint v8153 = uint(v8138 << 4u);
                                                            uint v8155 = uint(v8150 + v6263);
                                                            uint v8156 = uint(v8153 + v6267);
                                                            constant _Buf *_b332 = _BUF(v59);
                                                            _U4 v8163 = _U4{_ldc(_b332->p, _b332->meta, v8155), 0u, 0u, 0u};
                                                            float v8164 = as_type<float>(v8163.x);
                                                            uint v8165 = as_type<uint>(v8164);
                                                            constant _Buf *_b333 = _BUF(v6300);
                                                            uint v8171 = ((ulong(v8156) + 4ul <= (_b333->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b333->p + (v8156 & ~3u)), v8165, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v8173 = uint(v8136 + 1u);
                                                        bool v8174 = (v8173 == v8084);
                                                        uint v8175 = uint(v31 + 1u);
                                                        bool v8176 = (v8175 >= 4096u);
                                                        bool v8177 = (v8174 || v8176);
                                                        if (v8177) {
                                                        } else {
                                                            v31 = v8175;
                                                            v8136 = v8173;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        } else {
                                        }
                                        uint v8180 = uint(v8063 + 1u);
                                        bool v8181 = (v8180 == 3u);
                                        bool v8182 = (v8180 == 4u);
                                        v8183 = (v8181 ? v5915 : v5914);
                                        uint v8184 = uint(v29 + 1u);
                                        bool v8185 = (v8184 >= 4096u);
                                        bool v8186 = (v8182 || v8185);
                                        if (v8186) {
                                            v8187 = v7837;
                                            v8190 = v8183;
                                        } else {
                                            v29 = v8184;
                                            v7947 = v8180;
                                            v7950 = v8183;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                                v8191 = v8187;
                                v8194 = v8190;
                                v8195 = true;
                            } else {
                                v8191 = v7837;
                                v8194 = v5917;
                                v8195 = false;
                            }
                            if (v8195) {
                                _jmp = 793u; break;
                            } else {
                                bool v8196 = (1u == v6230);
                                if (v8196) {
                                    if (v3266) {
                                        constant _Buf *_b334 = _BUF(v59);
                                        _U4 v8203 = _U4{_ldc(_b334->p, _b334->meta, v6324), 0u, 0u, 0u};
                                        float v8204 = as_type<float>(v8203.x);
                                        v8205 = as_type<uint>(v8204);
                                        uint v8206 = uint(v6324 + 4u);
                                        constant _Buf *_b335 = _BUF(v59);
                                        _U4 v8207 = _U4{_ldc(_b335->p, _b335->meta, v8206), 0u, 0u, 0u};
                                        float v8208 = as_type<float>(v8207.x);
                                        v8209 = as_type<uint>(v8208);
                                        bool v8210 = (v8209 <= v8205);
                                        bool v8211 = (v6285 == 4294967295u);
                                        bool v8212 = (v8210 || v8211);
                                        if (v8212) {
                                            v8300 = v8191;
                                        } else {
                                            v8213 = uint(v8205 + v6254);
                                            uint v8214 = uint(v8213 * 20u);
                                            v8215 = uint(v6298 + 4u);
                                            uint v8216 = uint(v8215 + v8214);
                                            bool v8217 = (v8213 >= v6259);
                                            constant _Buf *_b336 = _BUF(v6300);
                                            v8223 = ((ulong(v8216) + 4ul <= (_b336->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b336->p + (v8216 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                            if (v8217) {
                                            } else {
                                                uint v8225 = uint(v8213 << 2u);
                                                uint v8228 = uint(v8213 << 4u);
                                                uint v8230 = uint(v8225 + v6263);
                                                uint v8231 = uint(v8228 + v6267);
                                                constant _Buf *_b337 = _BUF(v59);
                                                _U4 v8238 = _U4{_ldc(_b337->p, _b337->meta, v8230), 0u, 0u, 0u};
                                                float v8239 = as_type<float>(v8238.x);
                                                uint v8240 = as_type<uint>(v8239);
                                                constant _Buf *_b338 = _BUF(v6300);
                                                uint v8246 = ((ulong(v8231) + 4ul <= (_b338->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b338->p + (v8231 & ~3u)), v8240, memory_order_relaxed) : 0u);
                                            }
                                            uint v8249 = uint(v8223 << 2u);
                                            uint v8250 = uint(v8249 + v6285);
                                            v8251 = uint(v8205 + 1u);
                                            bool v8252 = (v8251 >= v8209);
                                            constant _Buf *_b339 = _BUF(v6300);
                                            _stc(_b339->p, _b339->meta, v8250, v8191);
                                            if (v8252) {
                                                v8300 = v8191;
                                            } else {
                                                v32 = 0u;
                                                v8259 = v8251;
                                                while (true) {
                                                    v8261 = uint(v8259 + v6254);
                                                    uint v8262 = uint(v8261 * 20u);
                                                    uint v8263 = uint(v8215 + v8262);
                                                    bool v8264 = (v8261 >= v6259);
                                                    constant _Buf *_b340 = _BUF(v6300);
                                                    uint v8270 = ((ulong(v8263) + 4ul <= (_b340->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b340->p + (v8263 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v8264) {
                                                        v8294 = 1u;
                                                    } else {
                                                        uint v8272 = uint(v8261 << 2u);
                                                        uint v8275 = uint(v8261 << 4u);
                                                        uint v8277 = uint(v8272 + v6263);
                                                        uint v8278 = uint(v8275 + v6267);
                                                        constant _Buf *_b341 = _BUF(v59);
                                                        _U4 v8285 = _U4{_ldc(_b341->p, _b341->meta, v8277), 0u, 0u, 0u};
                                                        float v8286 = as_type<float>(v8285.x);
                                                        uint v8287 = as_type<uint>(v8286);
                                                        constant _Buf *_b342 = _BUF(v6300);
                                                        uint v8293 = ((ulong(v8278) + 4ul <= (_b342->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b342->p + (v8278 & ~3u)), v8287, memory_order_relaxed) : 0u);
                                                        v8294 = v8287;
                                                    }
                                                    uint v8295 = uint(v8259 + 1u);
                                                    bool v8296 = (v8295 == v8209);
                                                    uint v8297 = uint(v32 + 1u);
                                                    bool v8298 = (v8297 >= 4096u);
                                                    bool v8299 = (v8296 || v8298);
                                                    if (v8299) {
                                                        v8300 = v8294;
                                                    } else {
                                                        v32 = v8297;
                                                        v8259 = v8295;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        v8545 = v8300;
                                        v8548 = v8194;
                                        v8549 = true;
                                    } else {
                                        v8303 = (v6285 == 4294967295u);
                                        v8304 = uint(v6298 + 4u);
                                        v33 = 0u;
                                        v8305 = 0u;
                                        v8308 = v8194;
                                        while (true) {
                                            bool v8309 = (0u != v8308);
                                            if (v8309) {
                                                constant _Buf *_b343 = _BUF(v59);
                                                _U4 v8316 = _U4{_ldc(_b343->p, _b343->meta, v6324), 0u, 0u, 0u};
                                                float v8317 = as_type<float>(v8316.x);
                                                v8318 = as_type<uint>(v8317);
                                                uint v8319 = uint(v6324 + 4u);
                                                constant _Buf *_b344 = _BUF(v59);
                                                _U4 v8320 = _U4{_ldc(_b344->p, _b344->meta, v8319), 0u, 0u, 0u};
                                                float v8321 = as_type<float>(v8320.x);
                                                uint v8322 = as_type<uint>(v8321);
                                                v8323 = uint(v8305 * v6249);
                                                v8324 = uint(v8318 + v8323);
                                                v8325 = uint(v8322 + v8323);
                                                bool v8326 = (v8325 <= v8324);
                                                bool v8327 = (v8303 || v8326);
                                                if (v8327) {
                                                } else {
                                                    v8328 = uint(v8324 + v6254);
                                                    uint v8329 = uint(v8328 * 20u);
                                                    v8330 = uint(v8318 + v6254);
                                                    uint v8331 = uint(v8304 + v8329);
                                                    bool v8332 = (v8330 >= v6259);
                                                    constant _Buf *_b345 = _BUF(v6300);
                                                    v8338 = ((ulong(v8331) + 4ul <= (_b345->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b345->p + (v8331 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v8332) {
                                                    } else {
                                                        uint v8340 = uint(v8330 << 2u);
                                                        uint v8343 = uint(v8328 << 4u);
                                                        uint v8345 = uint(v8340 + v6263);
                                                        uint v8346 = uint(v8343 + v6267);
                                                        constant _Buf *_b346 = _BUF(v59);
                                                        _U4 v8353 = _U4{_ldc(_b346->p, _b346->meta, v8345), 0u, 0u, 0u};
                                                        float v8354 = as_type<float>(v8353.x);
                                                        uint v8355 = as_type<uint>(v8354);
                                                        constant _Buf *_b347 = _BUF(v6300);
                                                        uint v8361 = ((ulong(v8346) + 4ul <= (_b347->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b347->p + (v8346 & ~3u)), v8355, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v8363 = uint(v8305 * v87);
                                                    v8364 = uint(v8324 + 1u);
                                                    uint v8365 = uint(v8363 + v8338);
                                                    bool v8366 = (v8364 >= v8325);
                                                    uint v8368 = uint(v8365 << 2u);
                                                    uint v8369 = uint(v8368 + v6285);
                                                    constant _Buf *_b348 = _BUF(v6300);
                                                    _stc(_b348->p, _b348->meta, v8369, v8191);
                                                    if (v8366) {
                                                    } else {
                                                        v8376 = uint(v6254 - v8323);
                                                        v34 = 0u;
                                                        v8377 = v8364;
                                                        while (true) {
                                                            v8379 = uint(v8377 + v6254);
                                                            uint v8380 = uint(v8379 * 20u);
                                                            uint v8381 = uint(v8304 + v8380);
                                                            v8382 = uint(v8376 + v8377);
                                                            constant _Buf *_b349 = _BUF(v6300);
                                                            uint v8388 = ((ulong(v8381) + 4ul <= (_b349->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b349->p + (v8381 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                            bool v8389 = (v8382 >= v6259);
                                                            if (v8389) {
                                                            } else {
                                                                uint v8391 = uint(v8382 << 2u);
                                                                uint v8394 = uint(v8379 << 4u);
                                                                uint v8396 = uint(v8391 + v6263);
                                                                uint v8397 = uint(v8394 + v6267);
                                                                constant _Buf *_b350 = _BUF(v59);
                                                                _U4 v8404 = _U4{_ldc(_b350->p, _b350->meta, v8396), 0u, 0u, 0u};
                                                                float v8405 = as_type<float>(v8404.x);
                                                                uint v8406 = as_type<uint>(v8405);
                                                                constant _Buf *_b351 = _BUF(v6300);
                                                                uint v8412 = ((ulong(v8397) + 4ul <= (_b351->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b351->p + (v8397 & ~3u)), v8406, memory_order_relaxed) : 0u);
                                                            }
                                                            uint v8414 = uint(v8377 + 1u);
                                                            bool v8415 = (v8414 == v8325);
                                                            uint v8416 = uint(v34 + 1u);
                                                            bool v8417 = (v8416 >= 4096u);
                                                            bool v8418 = (v8415 || v8417);
                                                            if (v8418) {
                                                            } else {
                                                                v34 = v8416;
                                                                v8377 = v8414;
                                                                continue;
                                                            }
                                                            break;
                                                        }
                                                    }
                                                }
                                            } else {
                                            }
                                            v8421 = uint(v8305 + 1u);
                                            bool v8422 = (v8421 == 2u);
                                            bool v8423 = (v8421 == 3u);
                                            uint v8424 = (v8422 ? v5914 : v5916);
                                            uint v8425 = (v8423 ? v5915 : v8424);
                                            bool v8426 = (0u != v8425);
                                            if (v8426) {
                                                constant _Buf *_b352 = _BUF(v59);
                                                _U4 v8433 = _U4{_ldc(_b352->p, _b352->meta, v6324), 0u, 0u, 0u};
                                                float v8434 = as_type<float>(v8433.x);
                                                v8435 = as_type<uint>(v8434);
                                                uint v8436 = uint(v6324 + 4u);
                                                constant _Buf *_b353 = _BUF(v59);
                                                _U4 v8437 = _U4{_ldc(_b353->p, _b353->meta, v8436), 0u, 0u, 0u};
                                                float v8438 = as_type<float>(v8437.x);
                                                uint v8439 = as_type<uint>(v8438);
                                                v8440 = uint(v8421 * v6249);
                                                v8441 = uint(v8435 + v8440);
                                                v8442 = uint(v8439 + v8440);
                                                bool v8443 = (v8442 <= v8441);
                                                bool v8444 = (v8303 || v8443);
                                                if (v8444) {
                                                } else {
                                                    v8445 = uint(v8441 + v6254);
                                                    uint v8446 = uint(v8445 * 20u);
                                                    v8447 = uint(v8435 + v6254);
                                                    uint v8448 = uint(v8304 + v8446);
                                                    bool v8449 = (v8447 >= v6259);
                                                    constant _Buf *_b354 = _BUF(v6300);
                                                    v8455 = ((ulong(v8448) + 4ul <= (_b354->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b354->p + (v8448 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                    if (v8449) {
                                                    } else {
                                                        uint v8457 = uint(v8447 << 2u);
                                                        uint v8460 = uint(v8445 << 4u);
                                                        uint v8462 = uint(v8457 + v6263);
                                                        uint v8463 = uint(v8460 + v6267);
                                                        constant _Buf *_b355 = _BUF(v59);
                                                        _U4 v8470 = _U4{_ldc(_b355->p, _b355->meta, v8462), 0u, 0u, 0u};
                                                        float v8471 = as_type<float>(v8470.x);
                                                        uint v8472 = as_type<uint>(v8471);
                                                        constant _Buf *_b356 = _BUF(v6300);
                                                        uint v8478 = ((ulong(v8463) + 4ul <= (_b356->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b356->p + (v8463 & ~3u)), v8472, memory_order_relaxed) : 0u);
                                                    }
                                                    uint v8480 = uint(v8421 * v87);
                                                    v8481 = uint(v8441 + 1u);
                                                    uint v8482 = uint(v8480 + v8455);
                                                    bool v8483 = (v8481 >= v8442);
                                                    uint v8485 = uint(v8482 << 2u);
                                                    uint v8486 = uint(v8485 + v6285);
                                                    constant _Buf *_b357 = _BUF(v6300);
                                                    _stc(_b357->p, _b357->meta, v8486, v8191);
                                                    if (v8483) {
                                                    } else {
                                                        v8493 = uint(v6254 - v8440);
                                                        v35 = 0u;
                                                        v8494 = v8481;
                                                        while (true) {
                                                            v8496 = uint(v8494 + v6254);
                                                            uint v8497 = uint(v8496 * 20u);
                                                            uint v8498 = uint(v8304 + v8497);
                                                            v8499 = uint(v8493 + v8494);
                                                            constant _Buf *_b358 = _BUF(v6300);
                                                            uint v8505 = ((ulong(v8498) + 4ul <= (_b358->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b358->p + (v8498 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                            bool v8506 = (v8499 >= v6259);
                                                            if (v8506) {
                                                            } else {
                                                                uint v8508 = uint(v8499 << 2u);
                                                                uint v8511 = uint(v8496 << 4u);
                                                                uint v8513 = uint(v8508 + v6263);
                                                                uint v8514 = uint(v8511 + v6267);
                                                                constant _Buf *_b359 = _BUF(v59);
                                                                _U4 v8521 = _U4{_ldc(_b359->p, _b359->meta, v8513), 0u, 0u, 0u};
                                                                float v8522 = as_type<float>(v8521.x);
                                                                uint v8523 = as_type<uint>(v8522);
                                                                constant _Buf *_b360 = _BUF(v6300);
                                                                uint v8529 = ((ulong(v8514) + 4ul <= (_b360->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b360->p + (v8514 & ~3u)), v8523, memory_order_relaxed) : 0u);
                                                            }
                                                            uint v8531 = uint(v8494 + 1u);
                                                            bool v8532 = (v8531 == v8442);
                                                            uint v8533 = uint(v35 + 1u);
                                                            bool v8534 = (v8533 >= 4096u);
                                                            bool v8535 = (v8532 || v8534);
                                                            if (v8535) {
                                                            } else {
                                                                v35 = v8533;
                                                                v8494 = v8531;
                                                                continue;
                                                            }
                                                            break;
                                                        }
                                                    }
                                                }
                                            } else {
                                            }
                                            uint v8538 = uint(v8421 + 1u);
                                            bool v8539 = (v8538 == 3u);
                                            bool v8540 = (v8538 == 4u);
                                            v8541 = (v8539 ? v5915 : v5914);
                                            uint v8542 = uint(v33 + 1u);
                                            bool v8543 = (v8542 >= 4096u);
                                            bool v8544 = (v8540 || v8543);
                                            if (v8544) {
                                                v8545 = v8191;
                                                v8548 = v8541;
                                                v8549 = true;
                                            } else {
                                                v33 = v8542;
                                                v8305 = v8538;
                                                v8308 = v8541;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                } else {
                                    v8545 = v8191;
                                    v8548 = v8194;
                                    v8549 = false;
                                }
                                if (v8549) {
                                    _jmp = 793u; break;
                                } else {
                                    bool v8550 = (2u == v6230);
                                    if (v8550) {
                                        if (v3266) {
                                            constant _Buf *_b361 = _BUF(v59);
                                            _U4 v8557 = _U4{_ldc(_b361->p, _b361->meta, v6325), 0u, 0u, 0u};
                                            float v8558 = as_type<float>(v8557.x);
                                            v8559 = as_type<uint>(v8558);
                                            uint v8560 = uint(v6325 + 4u);
                                            constant _Buf *_b362 = _BUF(v59);
                                            _U4 v8561 = _U4{_ldc(_b362->p, _b362->meta, v8560), 0u, 0u, 0u};
                                            float v8562 = as_type<float>(v8561.x);
                                            v8563 = as_type<uint>(v8562);
                                            bool v8564 = (v8563 <= v8559);
                                            bool v8565 = (v6289 == 4294967295u);
                                            bool v8566 = (v8564 || v8565);
                                            if (v8566) {
                                                _jmp = 793u; break;
                                            } else {
                                                v8567 = uint(v8559 + v6254);
                                                uint v8568 = uint(v8567 * 20u);
                                                v8569 = uint(v6298 + 4u);
                                                uint v8570 = uint(v8569 + v8568);
                                                bool v8571 = (v8567 >= v6259);
                                                constant _Buf *_b363 = _BUF(v6300);
                                                v8577 = ((ulong(v8570) + 4ul <= (_b363->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b363->p + (v8570 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                if (v8571) {
                                                } else {
                                                    uint v8579 = uint(v8567 << 2u);
                                                    uint v8582 = uint(v8567 << 4u);
                                                    uint v8584 = uint(v8579 + v6263);
                                                    uint v8585 = uint(v8582 + v6267);
                                                    constant _Buf *_b364 = _BUF(v59);
                                                    _U4 v8592 = _U4{_ldc(_b364->p, _b364->meta, v8584), 0u, 0u, 0u};
                                                    float v8593 = as_type<float>(v8592.x);
                                                    uint v8594 = as_type<uint>(v8593);
                                                    constant _Buf *_b365 = _BUF(v6300);
                                                    uint v8600 = ((ulong(v8585) + 4ul <= (_b365->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b365->p + (v8585 & ~3u)), v8594, memory_order_relaxed) : 0u);
                                                }
                                                uint v8602 = uint(v8577 << 2u);
                                                uint v8603 = uint(v8602 + v6289);
                                                v8604 = uint(v8559 + 1u);
                                                bool v8605 = (v8604 >= v8563);
                                                constant _Buf *_b366 = _BUF(v6300);
                                                _stc(_b366->p, _b366->meta, v8603, v8545);
                                                if (v8605) {
                                                    _jmp = 793u; break;
                                                } else {
                                                    v36 = 0u;
                                                    v8612 = v8604;
                                                    while (true) {
                                                        v8614 = uint(v8612 + v6254);
                                                        uint v8615 = uint(v8614 * 20u);
                                                        uint v8616 = uint(v8569 + v8615);
                                                        bool v8617 = (v8614 >= v6259);
                                                        constant _Buf *_b367 = _BUF(v6300);
                                                        uint v8623 = ((ulong(v8616) + 4ul <= (_b367->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b367->p + (v8616 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v8617) {
                                                        } else {
                                                            uint v8625 = uint(v8614 << 2u);
                                                            uint v8628 = uint(v8614 << 4u);
                                                            uint v8630 = uint(v8625 + v6263);
                                                            uint v8631 = uint(v8628 + v6267);
                                                            constant _Buf *_b368 = _BUF(v59);
                                                            _U4 v8638 = _U4{_ldc(_b368->p, _b368->meta, v8630), 0u, 0u, 0u};
                                                            float v8639 = as_type<float>(v8638.x);
                                                            uint v8640 = as_type<uint>(v8639);
                                                            constant _Buf *_b369 = _BUF(v6300);
                                                            uint v8646 = ((ulong(v8631) + 4ul <= (_b369->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b369->p + (v8631 & ~3u)), v8640, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v8648 = uint(v8612 + 1u);
                                                        bool v8649 = (v8648 == v8563);
                                                        uint v8650 = uint(v36 + 1u);
                                                        bool v8651 = (v8650 >= 4096u);
                                                        bool v8652 = (v8649 || v8651);
                                                        if (v8652) {
                                                            _jmp = 793u; break;
                                                        } else {
                                                            v36 = v8650;
                                                            v8612 = v8648;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                    if (_jmp == 793u) break;
                                                }
                                            }
                                        } else {
                                            v8653 = (v6289 == 4294967295u);
                                            v8654 = uint(v6298 + 4u);
                                            v37 = 0u;
                                            v8655 = 0u;
                                            v8658 = v8548;
                                            while (true) {
                                                bool v8659 = (0u != v8658);
                                                if (v8659) {
                                                    constant _Buf *_b370 = _BUF(v59);
                                                    _U4 v8666 = _U4{_ldc(_b370->p, _b370->meta, v6325), 0u, 0u, 0u};
                                                    float v8667 = as_type<float>(v8666.x);
                                                    v8668 = as_type<uint>(v8667);
                                                    uint v8669 = uint(v6325 + 4u);
                                                    constant _Buf *_b371 = _BUF(v59);
                                                    _U4 v8670 = _U4{_ldc(_b371->p, _b371->meta, v8669), 0u, 0u, 0u};
                                                    float v8671 = as_type<float>(v8670.x);
                                                    uint v8672 = as_type<uint>(v8671);
                                                    v8673 = uint(v8655 * v6249);
                                                    v8674 = uint(v8668 + v8673);
                                                    v8675 = uint(v8672 + v8673);
                                                    bool v8676 = (v8675 <= v8674);
                                                    bool v8677 = (v8653 || v8676);
                                                    if (v8677) {
                                                    } else {
                                                        v8678 = uint(v8674 + v6254);
                                                        uint v8679 = uint(v8678 * 20u);
                                                        v8680 = uint(v8668 + v6254);
                                                        uint v8681 = uint(v8654 + v8679);
                                                        bool v8682 = (v8680 >= v6259);
                                                        constant _Buf *_b372 = _BUF(v6300);
                                                        v8688 = ((ulong(v8681) + 4ul <= (_b372->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b372->p + (v8681 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v8682) {
                                                        } else {
                                                            uint v8690 = uint(v8680 << 2u);
                                                            uint v8693 = uint(v8678 << 4u);
                                                            uint v8695 = uint(v8690 + v6263);
                                                            uint v8696 = uint(v8693 + v6267);
                                                            constant _Buf *_b373 = _BUF(v59);
                                                            _U4 v8703 = _U4{_ldc(_b373->p, _b373->meta, v8695), 0u, 0u, 0u};
                                                            float v8704 = as_type<float>(v8703.x);
                                                            uint v8705 = as_type<uint>(v8704);
                                                            constant _Buf *_b374 = _BUF(v6300);
                                                            uint v8711 = ((ulong(v8696) + 4ul <= (_b374->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b374->p + (v8696 & ~3u)), v8705, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v8713 = uint(v8655 * v87);
                                                        v8714 = uint(v8674 + 1u);
                                                        uint v8715 = uint(v8713 + v8688);
                                                        bool v8716 = (v8714 >= v8675);
                                                        uint v8718 = uint(v8715 << 2u);
                                                        uint v8719 = uint(v8718 + v6289);
                                                        constant _Buf *_b375 = _BUF(v6300);
                                                        _stc(_b375->p, _b375->meta, v8719, v8545);
                                                        if (v8716) {
                                                        } else {
                                                            v8726 = uint(v6254 - v8673);
                                                            v38 = 0u;
                                                            v8727 = v8714;
                                                            while (true) {
                                                                v8729 = uint(v8727 + v6254);
                                                                uint v8730 = uint(v8729 * 20u);
                                                                uint v8731 = uint(v8654 + v8730);
                                                                constant _Buf *_b376 = _BUF(v6300);
                                                                uint v8737 = ((ulong(v8731) + 4ul <= (_b376->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b376->p + (v8731 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                                v8738 = uint(v8726 + v8727);
                                                                bool v8739 = (v8738 >= v6259);
                                                                if (v8739) {
                                                                } else {
                                                                    uint v8741 = uint(v8738 << 2u);
                                                                    uint v8744 = uint(v8729 << 4u);
                                                                    uint v8746 = uint(v8741 + v6263);
                                                                    uint v8747 = uint(v8744 + v6267);
                                                                    constant _Buf *_b377 = _BUF(v59);
                                                                    _U4 v8754 = _U4{_ldc(_b377->p, _b377->meta, v8746), 0u, 0u, 0u};
                                                                    float v8755 = as_type<float>(v8754.x);
                                                                    uint v8756 = as_type<uint>(v8755);
                                                                    constant _Buf *_b378 = _BUF(v6300);
                                                                    uint v8762 = ((ulong(v8747) + 4ul <= (_b378->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b378->p + (v8747 & ~3u)), v8756, memory_order_relaxed) : 0u);
                                                                }
                                                                uint v8764 = uint(v8727 + 1u);
                                                                bool v8765 = (v8764 == v8675);
                                                                uint v8766 = uint(v38 + 1u);
                                                                bool v8767 = (v8766 >= 4096u);
                                                                bool v8768 = (v8765 || v8767);
                                                                if (v8768) {
                                                                } else {
                                                                    v38 = v8766;
                                                                    v8727 = v8764;
                                                                    continue;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    }
                                                } else {
                                                }
                                                v8771 = uint(v8655 + 1u);
                                                bool v8772 = (v8771 == 2u);
                                                bool v8773 = (v8771 == 3u);
                                                uint v8774 = (v8772 ? v5914 : v5916);
                                                uint v8775 = (v8773 ? v5915 : v8774);
                                                bool v8776 = (0u != v8775);
                                                if (v8776) {
                                                    constant _Buf *_b379 = _BUF(v59);
                                                    _U4 v8783 = _U4{_ldc(_b379->p, _b379->meta, v6325), 0u, 0u, 0u};
                                                    float v8784 = as_type<float>(v8783.x);
                                                    v8785 = as_type<uint>(v8784);
                                                    uint v8786 = uint(v6325 + 4u);
                                                    constant _Buf *_b380 = _BUF(v59);
                                                    _U4 v8787 = _U4{_ldc(_b380->p, _b380->meta, v8786), 0u, 0u, 0u};
                                                    float v8788 = as_type<float>(v8787.x);
                                                    uint v8789 = as_type<uint>(v8788);
                                                    v8790 = uint(v8771 * v6249);
                                                    v8791 = uint(v8785 + v8790);
                                                    v8792 = uint(v8789 + v8790);
                                                    bool v8793 = (v8792 <= v8791);
                                                    bool v8794 = (v8653 || v8793);
                                                    if (v8794) {
                                                    } else {
                                                        v8795 = uint(v8791 + v6254);
                                                        uint v8796 = uint(v8795 * 20u);
                                                        v8797 = uint(v8785 + v6254);
                                                        uint v8798 = uint(v8654 + v8796);
                                                        bool v8799 = (v8797 >= v6259);
                                                        constant _Buf *_b381 = _BUF(v6300);
                                                        v8805 = ((ulong(v8798) + 4ul <= (_b381->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b381->p + (v8798 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                        if (v8799) {
                                                        } else {
                                                            uint v8807 = uint(v8797 << 2u);
                                                            uint v8810 = uint(v8795 << 4u);
                                                            uint v8812 = uint(v8807 + v6263);
                                                            uint v8813 = uint(v8810 + v6267);
                                                            constant _Buf *_b382 = _BUF(v59);
                                                            _U4 v8820 = _U4{_ldc(_b382->p, _b382->meta, v8812), 0u, 0u, 0u};
                                                            float v8821 = as_type<float>(v8820.x);
                                                            uint v8822 = as_type<uint>(v8821);
                                                            constant _Buf *_b383 = _BUF(v6300);
                                                            uint v8828 = ((ulong(v8813) + 4ul <= (_b383->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b383->p + (v8813 & ~3u)), v8822, memory_order_relaxed) : 0u);
                                                        }
                                                        uint v8830 = uint(v8771 * v87);
                                                        v8831 = uint(v8791 + 1u);
                                                        uint v8832 = uint(v8830 + v8805);
                                                        bool v8833 = (v8831 >= v8792);
                                                        uint v8835 = uint(v8832 << 2u);
                                                        uint v8836 = uint(v8835 + v6289);
                                                        constant _Buf *_b384 = _BUF(v6300);
                                                        _stc(_b384->p, _b384->meta, v8836, v8545);
                                                        if (v8833) {
                                                        } else {
                                                            v8843 = uint(v6254 - v8790);
                                                            v39 = 0u;
                                                            v8844 = v8831;
                                                            while (true) {
                                                                v8846 = uint(v8844 + v6254);
                                                                uint v8847 = uint(v8846 * 20u);
                                                                uint v8848 = uint(v8654 + v8847);
                                                                constant _Buf *_b385 = _BUF(v6300);
                                                                uint v8854 = ((ulong(v8848) + 4ul <= (_b385->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b385->p + (v8848 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                                                v8855 = uint(v8843 + v8844);
                                                                bool v8856 = (v8855 >= v6259);
                                                                if (v8856) {
                                                                } else {
                                                                    uint v8858 = uint(v8855 << 2u);
                                                                    uint v8861 = uint(v8846 << 4u);
                                                                    uint v8863 = uint(v8858 + v6263);
                                                                    uint v8864 = uint(v8861 + v6267);
                                                                    constant _Buf *_b386 = _BUF(v59);
                                                                    _U4 v8871 = _U4{_ldc(_b386->p, _b386->meta, v8863), 0u, 0u, 0u};
                                                                    float v8872 = as_type<float>(v8871.x);
                                                                    uint v8873 = as_type<uint>(v8872);
                                                                    constant _Buf *_b387 = _BUF(v6300);
                                                                    uint v8879 = ((ulong(v8864) + 4ul <= (_b387->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b387->p + (v8864 & ~3u)), v8873, memory_order_relaxed) : 0u);
                                                                }
                                                                uint v8881 = uint(v8844 + 1u);
                                                                bool v8882 = (v8881 == v8792);
                                                                uint v8883 = uint(v39 + 1u);
                                                                bool v8884 = (v8883 >= 4096u);
                                                                bool v8885 = (v8882 || v8884);
                                                                if (v8885) {
                                                                } else {
                                                                    v39 = v8883;
                                                                    v8844 = v8881;
                                                                    continue;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    }
                                                } else {
                                                }
                                                uint v8888 = uint(v8771 + 1u);
                                                bool v8889 = (v8888 == 3u);
                                                bool v8890 = (v8888 == 4u);
                                                uint v8891 = (v8889 ? v5915 : v5914);
                                                uint v8892 = uint(v37 + 1u);
                                                bool v8893 = (v8892 >= 4096u);
                                                bool v8894 = (v8890 || v8893);
                                                if (v8894) {
                                                    _jmp = 793u; break;
                                                } else {
                                                    v37 = v8892;
                                                    v8655 = v8888;
                                                    v8658 = v8891;
                                                    continue;
                                                }
                                                break;
                                            }
                                            if (_jmp == 793u) break;
                                        }
                                    } else {
                                        _jmp = 793u; break;
                                    }
                                }
                            }
                        } else {
                            _jmp = 793u; break;
                        }
                    }
                }
            } while (false);
            if (_jmp == 793u) break;
            _jmp = 0u;
            return;
        } else {
        }
    } while (false);
    _jmp = 0u;
    return;
}
