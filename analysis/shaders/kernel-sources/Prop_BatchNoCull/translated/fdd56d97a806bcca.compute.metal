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
    device uchar *sv255;
};
constant uint _g1[44] = {1u, 1u, 1u, 3212902400u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u};
[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[1];
    uint _jmp = 0u;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
    uint v6;
    uint v7;
    uint v8;
    uint v9;
    uint v10;
    uint v11;
    uint v12;
    uint v15;
    uint v16;
    uint v17;
    uint v18;
    uint v19;
    uint v20;
    uint v21;
    uint v24;
    uint v25;
    uint v26;
    uint v27;
    uint v28;
    uint v29;
    uint v30;
    uint v33;
    uint v34;
    uint v35;
    uint v36;
    uint v37;
    uint v38;
    uint v39;
    uint v42;
    uint v43;
    uint v44;
    uint v45;
    uint v46;
    uint v47;
    uint v48;
    uint v51;
    uint v52;
    uint v53;
    uint v54;
    uint v55;
    uint v56;
    uint v57;
    uint v60;
    uint v61;
    uint v62;
    uint v63;
    uint v80;
    uint v92;
    uint v94;
    uint v100;
    uint v112;
    uint v122;
    uint v123;
    bool v124;
    uint v140;
    uint v146;
    float v150;
    float v154;
    float v158;
    uint v163;
    uint v237;
    uint v278;
    uint v279;
    uint v280;
    uint v281;
    uint v282;
    uint v283;
    uint v284;
    uint v298;
    uint v305;
    uint v321;
    uint v330;
    uint v355;
    uint v383;
    uint v384;
    float v393;
    uint v394;
    float v397;
    float v401;
    float v405;
    bool v407;
    uint v414;
    uint v424;
    uint v434;
    float v435;
    bool v436;
    uint v474;
    uint v475;
    uint v501;
    uint v502;
    uint v503;
    uint v542;
    uint v543;
    uint v544;
    uint v545;
    uint v546;
    uint v547;
    uint v548;
    bool v551;
    float v553;
    bool v554;
    uint v555;
    uint v556;
    uint v557;
    uint v558;
    uint v559;
    uint v560;
    uint v561;
    uint v562;
    uint v563;
    uint v564;
    uint v565;
    uint v566;
    uint v567;
    uint v568;
    float v576;
    float v580;
    uint v581;
    float v584;
    uint v585;
    uint v589;
    uint v629;
    uint v630;
    bool v636;
    uint v637;
    uint v638;
    uint v654;
    bool v662;
    uint v683;
    uint v687;
    float v689;
    bool v690;
    float v698;
    float v707;
    uint v708;
    uint v739;
    uint v740;
    uint v741;
    uint v746;
    uint v750;
    uint v751;
    uint v752;
    uint v757;
    uint v765;
    uint v770;
    uint v771;
    bool v772;
    uint v775;
    uint v776;
    float v781;
    uint v782;
    bool v783;
    uint v826;
    uint v845;
    uint v846;
    uint v847;
    uint v848;
    uint v849;
    uint v850;
    uint v851;
    uint v852;
    uint v876;
    uint v890;
    float v892;
    bool v893;
    uint v927;
    uint v928;
    bool v931;
    bool v932;
    bool v945;
    uint v958;
    uint v963;
    uint v968;
    uint v972;
    uint v976;
    uint v980;
    bool v984;
    uint v986;
    uint v991;
    uint v996;
    uint v1000;
    uint v1004;
    uint v1013;
    uint v1018;
    float v1019;
    uint v1026;
    uint v1032;
    uint v1038;
    uint v1044;
    uint v1059;
    uint v1062;
    bool v1063;
    uint v1079;
    uint v1093;
    bool v1094;
    uint v1106;
    uint v1118;
    uint v1122;
    uint v1131;
    uint v1142;
    uint v1146;
    uint v1150;
    uint v1155;
    uint v1161;
    uint v1162;
    uint v1165;
    uint v1204;
    uint v1205;
    uint v1207;
    uint v1209;
    uint v1215;
    uint v1228;
    uint v1240;
    uint v1249;
    uint v1253;
    uint v1264;
    uint v1266;
    uint v1267;
    uint v1274;
    uint v1311;
    uint v1312;
    uint v1313;
    uint v1314;
    uint v1315;
    uint v1317;
    uint v1320;
    bool v1331;
    uint v1333;
    uint v1338;
    uint v1343;
    uint v1345;
    uint v1350;
    uint v1351;
    uint v1352;
    uint v1353;
    uint v1355;
    uint v1356;
    uint v1376;
    uint v1380;
    uint v1384;
    uint v1389;
    uint v1393;
    uint v1432;
    uint v1433;
    uint v1435;
    uint v1437;
    uint v1440;
    uint v1453;
    uint v1463;
    uint v1464;
    uint v1471;
    uint v1473;
    uint v1475;
    uint v1482;
    uint v1518;
    uint v1519;
    uint v1520;
    uint v1521;
    uint v1522;
    uint v1524;
    bool v1530;
    uint v1532;
    bool v1533;
    uint v1537;
    bool v1538;
    uint v1543;
    uint v1548;
    uint v1550;
    uint v1600;
    uint v1604;
    uint v1605;
    uint v1606;
    uint v1607;
    uint v1608;
    uint v1609;
    uint v1612;
    uint v1622;
    uint v1623;
    uint v1626;
    uint v1634;
    uint v1643;
    uint v1647;
    uint v1651;
    uint v1656;
    uint v1660;
    uint v1699;
    uint v1700;
    uint v1702;
    uint v1704;
    uint v1707;
    uint v1730;
    uint v1731;
    uint v1733;
    uint v1740;
    uint v1742;
    uint v1744;
    uint v1788;
    uint v1789;
    uint v1790;
    uint v1791;
    uint v1795;
    uint v1800;
    uint v1808;
    uint v1809;
    uint v1814;
    uint v1815;
    uint v1816;
    uint v1817;
    uint v1819;
    uint v1820;
    uint v1823;
    uint v1841;
    uint v1845;
    uint v1849;
    uint v1854;
    uint v1858;
    uint v1897;
    uint v1898;
    uint v1900;
    uint v1902;
    uint v1905;
    uint v1918;
    uint v1928;
    uint v1929;
    uint v1936;
    uint v1938;
    uint v1940;
    uint v1947;
    uint v1983;
    uint v1984;
    uint v1985;
    uint v1986;
    uint v1987;
    uint v1989;
    uint v1995;
    uint v1999;
    uint v2000;
    uint v2001;
    uint v2002;
    uint v2003;
    uint v2004;
    uint v2007;
    uint v2008;
    uint v2061;
    uint v2062;
    uint v2063;
    uint v2064;
    uint v2065;
    uint v2066;
    uint v2067;
    uint v2070;
    bool v2071;
    uint v2087;
    uint v2091;
    uint v2095;
    uint v2097;
    uint v2105;
    uint v2116;
    uint v2120;
    uint v2124;
    uint v2129;
    uint v2136;
    uint v2137;
    uint v2176;
    uint v2177;
    uint v2179;
    uint v2181;
    uint v2188;
    uint v2201;
    uint v2213;
    uint v2223;
    uint v2227;
    uint v2238;
    uint v2240;
    uint v2241;
    uint v2248;
    uint v2285;
    uint v2286;
    uint v2287;
    uint v2288;
    uint v2289;
    uint v2291;
    uint v2294;
    uint v2295;
    bool v2306;
    uint v2308;
    uint v2313;
    uint v2318;
    uint v2320;
    uint v2325;
    uint v2326;
    uint v2327;
    uint v2328;
    uint v2330;
    uint v2331;
    uint v2351;
    uint v2355;
    uint v2359;
    uint v2364;
    uint v2368;
    uint v2407;
    uint v2408;
    uint v2410;
    uint v2412;
    uint v2415;
    uint v2429;
    uint v2439;
    uint v2440;
    uint v2447;
    uint v2449;
    uint v2451;
    uint v2458;
    uint v2494;
    uint v2495;
    uint v2496;
    uint v2497;
    uint v2498;
    uint v2500;
    bool v2506;
    uint v2510;
    bool v2511;
    uint v2516;
    uint v2521;
    uint v2523;
    uint v2573;
    uint v2577;
    uint v2578;
    uint v2579;
    uint v2580;
    uint v2581;
    uint v2582;
    uint v2585;
    uint v2599;
    uint v2600;
    uint v2601;
    uint v2604;
    uint v2607;
    uint v2613;
    uint v2625;
    uint v2629;
    uint v2633;
    uint v2638;
    uint v2642;
    uint v2681;
    uint v2682;
    uint v2684;
    uint v2686;
    uint v2689;
    uint v2713;
    uint v2714;
    uint v2716;
    uint v2723;
    uint v2725;
    uint v2727;
    uint v2771;
    uint v2772;
    uint v2773;
    uint v2774;
    uint v2778;
    uint v2783;
    uint v2791;
    uint v2792;
    uint v2797;
    uint v2798;
    uint v2799;
    uint v2800;
    uint v2802;
    uint v2803;
    uint v2806;
    uint v2824;
    uint v2828;
    uint v2832;
    uint v2837;
    uint v2841;
    uint v2880;
    uint v2881;
    uint v2883;
    uint v2885;
    uint v2888;
    uint v2902;
    uint v2912;
    uint v2913;
    uint v2920;
    uint v2922;
    uint v2924;
    uint v2931;
    uint v2967;
    uint v2968;
    uint v2969;
    uint v2970;
    uint v2971;
    uint v2973;
    uint v2979;
    uint v2983;
    uint v2984;
    uint v2985;
    uint v2986;
    uint v2987;
    uint v2988;
    uint v2991;
    uint v2992;
    uint v3045;
    uint v3046;
    uint v3047;
    uint v3048;
    uint v3049;
    uint v3050;
    uint v3051;
    uint v3054;
    bool v3055;
    uint v3068;
    uint v3072;
    uint v3076;
    uint v3078;
    uint v3086;
    uint v3097;
    uint v3101;
    uint v3105;
    uint v3110;
    uint v3118;
    uint v3119;
    uint v3158;
    uint v3159;
    uint v3161;
    uint v3163;
    uint v3171;
    uint v3184;
    uint v3196;
    uint v3207;
    uint v3211;
    uint v3222;
    uint v3224;
    uint v3225;
    uint v3232;
    uint v3269;
    uint v3270;
    uint v3271;
    uint v3272;
    uint v3273;
    uint v3275;
    uint v3278;
    uint v3279;
    bool v3290;
    uint v3292;
    uint v3297;
    uint v3302;
    uint v3304;
    uint v3309;
    uint v3310;
    uint v3311;
    uint v3312;
    uint v3314;
    uint v3315;
    uint v3335;
    uint v3339;
    uint v3343;
    uint v3348;
    uint v3352;
    uint v3391;
    uint v3392;
    uint v3394;
    uint v3396;
    uint v3399;
    uint v3414;
    uint v3424;
    uint v3425;
    uint v3432;
    uint v3434;
    uint v3436;
    uint v3443;
    uint v3479;
    uint v3480;
    uint v3481;
    uint v3482;
    uint v3483;
    uint v3485;
    bool v3491;
    uint v3495;
    bool v3496;
    uint v3501;
    uint v3506;
    uint v3508;
    uint v3558;
    uint v3562;
    uint v3563;
    uint v3564;
    uint v3565;
    uint v3566;
    uint v3567;
    uint v3570;
    uint v3584;
    uint v3585;
    uint v3586;
    uint v3589;
    uint v3592;
    uint v3598;
    uint v3610;
    uint v3614;
    uint v3618;
    uint v3623;
    uint v3627;
    uint v3666;
    uint v3667;
    uint v3669;
    uint v3671;
    uint v3674;
    uint v3699;
    uint v3700;
    uint v3702;
    uint v3709;
    uint v3711;
    uint v3713;
    uint v3757;
    uint v3758;
    uint v3759;
    uint v3760;
    uint v3764;
    uint v3769;
    uint v3777;
    uint v3778;
    uint v3783;
    uint v3784;
    uint v3785;
    uint v3786;
    uint v3788;
    uint v3789;
    uint v3792;
    uint v3810;
    uint v3814;
    uint v3818;
    uint v3823;
    uint v3827;
    uint v3866;
    uint v3867;
    uint v3869;
    uint v3871;
    uint v3874;
    uint v3889;
    uint v3899;
    uint v3900;
    uint v3907;
    uint v3909;
    uint v3911;
    uint v3918;
    uint v3954;
    uint v3955;
    uint v3956;
    uint v3957;
    uint v3958;
    uint v3960;
    uint v3966;
    uint v3970;
    uint v3971;
    uint v3972;
    uint v3973;
    uint v3974;
    uint v3975;
    uint v3978;
    uint v3979;
    uint v4032;
    uint v4033;
    uint v4034;
    uint v4035;
    uint v4036;
    uint v4037;
    uint v4038;
    uint v4041;
    bool v4042;
    uint v4055;
    uint v4059;
    uint v4063;
    uint v4065;
    uint v4073;
    uint v4084;
    uint v4088;
    uint v4092;
    uint v4097;
    uint v4106;
    uint v4107;
    uint v4146;
    uint v4147;
    uint v4149;
    uint v4151;
    uint v4160;
    uint v4173;
    uint v4185;
    uint v4197;
    uint v4201;
    uint v4212;
    uint v4214;
    uint v4215;
    uint v4222;
    uint v4259;
    uint v4260;
    uint v4261;
    uint v4262;
    uint v4263;
    uint v4264;
    uint v4267;
    uint v4268;
    uint v4278;
    bool v4279;
    uint v4281;
    uint v4286;
    uint v4291;
    uint v4293;
    uint v4298;
    uint v4299;
    uint v4300;
    uint v4301;
    uint v4302;
    uint v4304;
    uint v4324;
    uint v4328;
    uint v4332;
    uint v4337;
    uint v4341;
    uint v4380;
    uint v4381;
    uint v4383;
    uint v4385;
    uint v4388;
    uint v4404;
    uint v4414;
    uint v4415;
    uint v4422;
    uint v4424;
    uint v4426;
    uint v4433;
    uint v4434;
    uint v4469;
    uint v4470;
    uint v4471;
    uint v4472;
    uint v4473;
    uint v4474;
    bool v4481;
    uint v4485;
    bool v4486;
    uint v4491;
    uint v4496;
    uint v4498;
    uint v4548;
    uint v4552;
    uint v4553;
    uint v4554;
    uint v4555;
    uint v4556;
    uint v4557;
    uint v4560;
    uint v4574;
    uint v4575;
    uint v4576;
    uint v4579;
    uint v4582;
    uint v4588;
    uint v4600;
    uint v4604;
    uint v4608;
    uint v4613;
    uint v4617;
    uint v4656;
    uint v4657;
    uint v4659;
    uint v4661;
    uint v4664;
    uint v4690;
    uint v4691;
    uint v4693;
    uint v4700;
    uint v4702;
    uint v4704;
    uint v4748;
    uint v4749;
    uint v4750;
    uint v4751;
    uint v4755;
    uint v4760;
    uint v4768;
    uint v4769;
    uint v4774;
    uint v4775;
    uint v4776;
    uint v4777;
    uint v4779;
    uint v4780;
    uint v4783;
    uint v4801;
    uint v4805;
    uint v4809;
    uint v4814;
    uint v4818;
    uint v4857;
    uint v4858;
    uint v4860;
    uint v4862;
    uint v4865;
    uint v4881;
    uint v4891;
    uint v4892;
    uint v4899;
    uint v4901;
    uint v4903;
    uint v4910;
    uint v4946;
    uint v4947;
    uint v4948;
    uint v4949;
    uint v4950;
    uint v4952;
    uint v4958;
    uint v4962;
    uint v4963;
    uint v4964;
    uint v4965;
    uint v4966;
    uint v4967;
    uint v4970;
    uint v4971;
    uint v5022;
    uint v5023;
    uint v5024;
    uint v5025;
    uint v5026;
    uint v5027;
    uint v5028;
    uint v5029;
    uint v5030;
    uint v5069;
    uint v5078;
    uint v5096;
    uint v5100;
    uint v5104;
    uint v5106;
    uint v5114;
    uint v5125;
    uint v5129;
    uint v5133;
    uint v5138;
    uint v5146;
    uint v5147;
    uint v5186;
    uint v5187;
    uint v5189;
    uint v5191;
    uint v5199;
    uint v5212;
    uint v5224;
    uint v5235;
    uint v5239;
    uint v5250;
    uint v5252;
    uint v5253;
    uint v5260;
    uint v5261;
    uint v5297;
    uint v5298;
    uint v5299;
    uint v5300;
    uint v5301;
    uint v5302;
    uint v5303;
    uint v5306;
    uint v5307;
    bool v5318;
    uint v5320;
    uint v5325;
    uint v5330;
    uint v5332;
    uint v5337;
    uint v5338;
    uint v5339;
    uint v5340;
    uint v5341;
    uint v5342;
    uint v5343;
    uint v5363;
    uint v5367;
    uint v5371;
    uint v5376;
    uint v5380;
    uint v5419;
    uint v5420;
    uint v5422;
    uint v5424;
    uint v5427;
    uint v5442;
    uint v5452;
    uint v5453;
    uint v5460;
    uint v5462;
    uint v5464;
    uint v5471;
    uint v5472;
    uint v5507;
    uint v5508;
    uint v5509;
    uint v5510;
    uint v5511;
    uint v5512;
    uint v5513;
    bool v5519;
    uint v5523;
    bool v5524;
    uint v5529;
    uint v5534;
    uint v5536;
    uint v5586;
    uint v5590;
    uint v5591;
    uint v5592;
    uint v5593;
    uint v5594;
    uint v5595;
    uint v5596;
    uint v5597;
    uint v5598;
    uint v5612;
    uint v5613;
    uint v5614;
    uint v5617;
    uint v5625;
    uint v5626;
    uint v5638;
    uint v5642;
    uint v5646;
    uint v5651;
    uint v5655;
    uint v5694;
    uint v5695;
    uint v5697;
    uint v5699;
    uint v5702;
    uint v5727;
    uint v5728;
    uint v5730;
    uint v5737;
    uint v5739;
    uint v5741;
    uint v5748;
    uint v5749;
    uint v5785;
    uint v5786;
    uint v5787;
    uint v5788;
    uint v5789;
    uint v5790;
    uint v5792;
    uint v5797;
    uint v5805;
    uint v5806;
    uint v5811;
    uint v5812;
    uint v5813;
    uint v5814;
    uint v5815;
    uint v5816;
    uint v5817;
    uint v5826;
    uint v5838;
    uint v5842;
    uint v5846;
    uint v5851;
    uint v5855;
    uint v5894;
    uint v5895;
    uint v5897;
    uint v5899;
    uint v5902;
    uint v5917;
    uint v5927;
    uint v5928;
    uint v5935;
    uint v5937;
    uint v5939;
    uint v5946;
    uint v5947;
    uint v5982;
    uint v5983;
    uint v5984;
    uint v5985;
    uint v5986;
    uint v5987;
    uint v5988;
    uint v5994;
    uint v5998;
    uint v5999;
    uint v6000;
    uint v6001;
    uint v6002;
    uint v6003;
    uint v6004;
    uint v6005;
    uint v6006;
    uint v6007;
    uint v6060;
    uint v6061;
    uint v6062;
    uint v6063;
    uint v6064;
    uint v6065;
    uint v6066;
    uint v6067;
    uint v6068;
    uint v6069;
    bool v6070;
    bool v6071;
    uint v6090;
    uint v6094;
    uint v6098;
    uint v6100;
    uint v6108;
    uint v6119;
    uint v6123;
    uint v6127;
    uint v6132;
    uint v6141;
    uint v6142;
    uint v6181;
    uint v6182;
    uint v6184;
    uint v6186;
    uint v6195;
    uint v6208;
    uint v6220;
    uint v6232;
    uint v6236;
    uint v6247;
    uint v6249;
    uint v6250;
    uint v6257;
    uint v6258;
    uint v6294;
    uint v6295;
    uint v6296;
    uint v6297;
    uint v6298;
    uint v6299;
    uint v6300;
    uint v6303;
    uint v6304;
    bool v6315;
    uint v6317;
    uint v6322;
    uint v6327;
    uint v6329;
    uint v6334;
    uint v6335;
    uint v6336;
    uint v6337;
    uint v6338;
    uint v6339;
    uint v6340;
    uint v6360;
    uint v6364;
    uint v6368;
    uint v6373;
    uint v6377;
    uint v6416;
    uint v6417;
    uint v6419;
    uint v6421;
    uint v6424;
    uint v6440;
    uint v6450;
    uint v6451;
    uint v6458;
    uint v6460;
    uint v6462;
    uint v6469;
    uint v6470;
    uint v6505;
    uint v6506;
    uint v6507;
    uint v6508;
    uint v6509;
    uint v6510;
    uint v6511;
    bool v6517;
    uint v6521;
    bool v6522;
    uint v6527;
    uint v6532;
    uint v6534;
    uint v6584;
    uint v6588;
    uint v6589;
    uint v6590;
    uint v6591;
    uint v6592;
    uint v6593;
    uint v6594;
    uint v6595;
    uint v6596;
    uint v6610;
    uint v6611;
    uint v6612;
    uint v6615;
    uint v6623;
    uint v6624;
    uint v6636;
    uint v6640;
    uint v6644;
    uint v6649;
    uint v6653;
    uint v6692;
    uint v6693;
    uint v6695;
    uint v6697;
    uint v6700;
    uint v6726;
    uint v6727;
    uint v6729;
    uint v6736;
    uint v6738;
    uint v6740;
    uint v6747;
    uint v6748;
    uint v6784;
    uint v6785;
    uint v6786;
    uint v6787;
    uint v6788;
    uint v6789;
    uint v6791;
    uint v6796;
    uint v6804;
    uint v6805;
    uint v6810;
    uint v6811;
    uint v6812;
    uint v6813;
    uint v6814;
    uint v6815;
    uint v6816;
    uint v6825;
    uint v6837;
    uint v6841;
    uint v6845;
    uint v6850;
    uint v6854;
    uint v6893;
    uint v6894;
    uint v6896;
    uint v6898;
    uint v6901;
    uint v6917;
    uint v6927;
    uint v6928;
    uint v6935;
    uint v6937;
    uint v6939;
    uint v6946;
    uint v6947;
    uint v6982;
    uint v6983;
    uint v6984;
    uint v6985;
    uint v6986;
    uint v6987;
    uint v6988;
    uint v6994;
    uint v6998;
    uint v6999;
    uint v7000;
    uint v7001;
    uint v7002;
    uint v7003;
    uint v7004;
    uint v7005;
    uint v7006;
    uint v7007;
    uint v7060;
    uint v7061;
    uint v7062;
    uint v7063;
    uint v7064;
    uint v7065;
    uint v7066;
    uint v7067;
    uint v7068;
    uint v7069;
    bool v7070;
    uint v7082;
    uint v7086;
    bool v7089;
    uint v7099;
    bool v7106;
    uint v7107;
    uint v7109;
    uint v7110;
    bool v7111;
    uint v7118;
    uint v7129;
    uint v7133;
    uint v7137;
    uint v7142;
    uint v7153;
    uint v7154;
    uint v7189;
    uint v7205;
    uint v7227;
    uint v7229;
    uint v7231;
    uint v7236;
    uint v7237;
    uint v7238;
    bool v7239;
    uint v7240;
    uint v7261;
    uint v7274;
    uint v7288;
    uint v7293;
    uint v7304;
    uint v7307;
    uint v7308;
    uint v7309;
    uint v7310;
    uint v7311;
    uint v7312;
    uint v7320;
    uint v7321;
    uint v7325;
    uint v7327;
    uint v7328;
    bool v7329;
    uint v7330;
    uint v7331;
    uint v7345;
    uint v7373;
    uint v7389;
    uint v7393;
    uint v7404;
    uint v7405;
    uint v7406;
    uint v7407;
    uint v7408;
    uint v7409;
    uint v7420;
    uint v7421;
    bool v7422;
    bool v7440;
    uint v7443;
    uint v7449;
    uint v7454;
    uint v7456;
    uint v7460;
    uint v7461;
    uint v7462;
    uint v7463;
    uint v7464;
    uint v7465;
    uint v7466;
    uint v7467;
    uint v7469;
    uint v7471;
    bool v7472;
    uint v7490;
    uint v7494;
    uint v7498;
    uint v7503;
    uint v7507;
    uint v7508;
    uint v7543;
    uint v7552;
    uint v7567;
    uint v7569;
    uint v7571;
    uint v7576;
    uint v7577;
    uint v7578;
    bool v7579;
    uint v7580;
    uint v7597;
    uint v7608;
    uint v7610;
    uint v7617;
    uint v7619;
    uint v7621;
    uint v7622;
    uint v7623;
    uint v7624;
    uint v7625;
    uint v7626;
    uint v7627;
    uint v7631;
    uint v7633;
    uint v7634;
    bool v7635;
    uint v7636;
    uint v7637;
    uint v7644;
    uint v7658;
    uint v7667;
    uint v7671;
    uint v7682;
    uint v7683;
    uint v7684;
    uint v7685;
    uint v7686;
    uint v7687;
    uint v7688;
    bool v7694;
    bool v7701;
    uint v7706;
    bool v7707;
    uint v7713;
    uint v7718;
    uint v7720;
    uint v7770;
    uint v7774;
    uint v7775;
    uint v7776;
    uint v7777;
    uint v7778;
    uint v7779;
    uint v7780;
    uint v7781;
    uint v7782;
    uint v7796;
    uint v7797;
    uint v7798;
    bool v7800;
    uint v7811;
    uint v7812;
    uint v7814;
    uint v7821;
    uint v7822;
    uint v7834;
    uint v7838;
    uint v7842;
    uint v7847;
    uint v7851;
    uint v7852;
    uint v7887;
    uint v7896;
    uint v7911;
    uint v7913;
    uint v7915;
    uint v7920;
    uint v7921;
    uint v7922;
    bool v7923;
    uint v7924;
    uint v7952;
    uint v7954;
    uint v7957;
    uint v7964;
    uint v7966;
    uint v7968;
    uint v7969;
    uint v7970;
    uint v7971;
    uint v7972;
    uint v7973;
    uint v7974;
    uint v7978;
    uint v7980;
    uint v7981;
    bool v7982;
    uint v7983;
    uint v7984;
    uint v7991;
    uint v8005;
    uint v8014;
    uint v8018;
    uint v8029;
    uint v8030;
    uint v8031;
    uint v8032;
    uint v8033;
    uint v8034;
    uint v8035;
    uint v8037;
    bool v8040;
    uint v8044;
    uint v8053;
    uint v8054;
    uint v8058;
    uint v8059;
    uint v8060;
    uint v8061;
    uint v8062;
    uint v8063;
    uint v8064;
    uint v8065;
    uint v8067;
    uint v8069;
    uint v8077;
    uint v8089;
    uint v8093;
    uint v8097;
    uint v8102;
    uint v8106;
    uint v8107;
    uint v8142;
    uint v8151;
    uint v8166;
    uint v8168;
    uint v8170;
    uint v8175;
    uint v8176;
    uint v8177;
    bool v8178;
    uint v8179;
    uint v8196;
    uint v8207;
    uint v8209;
    uint v8216;
    uint v8218;
    uint v8220;
    uint v8221;
    uint v8222;
    uint v8223;
    uint v8224;
    uint v8225;
    uint v8226;
    uint v8230;
    uint v8232;
    uint v8233;
    bool v8234;
    uint v8235;
    uint v8236;
    uint v8243;
    uint v8257;
    uint v8266;
    uint v8270;
    uint v8281;
    uint v8282;
    uint v8283;
    uint v8284;
    uint v8285;
    uint v8286;
    uint v8287;
    uint v8293;
    uint v8297;
    uint v8298;
    uint v8299;
    uint v8300;
    uint v8301;
    uint v8302;
    uint v8303;
    uint v8304;
    uint v8305;
    uint v8306;
    bool v8351;
    uint v64 = _gid.x;
    uint v65 = _lane;
    atomic_store_explicit(&_l0[0u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v69 = _lane;
    bool v70 = (v69 == 0u);
    uint v71 = (v70 ? 32u : 0u);
    uint v73 = atomic_fetch_add_explicit(&_l0[0u], v71, memory_order_relaxed);
    uint v74 = simd_broadcast_first(v73);
    uint v75 = uint(v74 + v65);
    uint v76 = uint(v75 % 64u);
    _U4 v79 = _U4{_ab.ud[4], _ab.ud[5], _ab.ud[6], _ab.ud[7]};
    v80 = v79.y;
    uint v82 = uint(v80 >> 5u);
    uint v89 = uint(v64 << 6u);
    uint v90 = uint(v89 + v76);
    v92 = v79.x;
    uint v93 = uint(v92 + 2752u);
    v94 = uint(v93 >> 5u);
    v100 = uint(v90 >> 6u);
    uint v102 = v79.z;
    uint v103 = uint(v102 + v90);
    uint v104 = simd_broadcast_first(v100);
    uint v106 = uint(v104 << 2u);
    constant _Buf *_b1 = _BUF(v82);
    _U4 v110 = _U4{_ldc(_b1->p, _b1->meta, v106), 0u, 0u, 0u};
    float v111 = as_type<float>(v110.x);
    v112 = as_type<uint>(v111);
    uint v113 = uint(v112 + 60u);
    constant _Buf *_b2 = _BUF(v94);
    _U4 v116 = _U4{_ldc(_b2->p, _b2->meta, v113), 0u, 0u, 0u};
    float v117 = as_type<float>(v116.x);
    uint v118 = as_type<uint>(v117);
    uint v119 = uint(v113 + 4u);
    constant _Buf *_b3 = _BUF(v94);
    _U4 v120 = _U4{_ldc(_b3->p, _b3->meta, v119), 0u, 0u, 0u};
    float v121 = as_type<float>(v120.x);
    v122 = as_type<uint>(v121);
    v123 = uint(v103 - v118);
    v124 = (v122 > v123);
    uint v1163 = _lane;
    uint v1164 = uint(v74 + v1163);
    v1165 = uint(v1164 & 63u);
    constant _Buf *_b4 = _BUF(v94);
    _U4 v131 = _U4{_ldc(_b4->p, _b4->meta, v112), 0u, 0u, 0u};
    float v132 = as_type<float>(v131.x);
    uint v133 = as_type<uint>(v132);
    uint v134 = uint(v112 + 40u);
    uint v135 = uint(v112 + 8u);
    constant _Buf *_b5 = _BUF(v94);
    _U4 v138 = _U4{_ldc(_b5->p, _b5->meta, v134), 0u, 0u, 0u};
    float v139 = as_type<float>(v138.x);
    v140 = as_type<uint>(v139);
    uint v141 = uint(v133 + 264u);
    constant _Buf *_b6 = _BUF(v94);
    _U4 v144 = _U4{_ldc(_b6->p, _b6->meta, v135), 0u, 0u, 0u};
    float v145 = as_type<float>(v144.x);
    v146 = as_type<uint>(v145);
    constant _Buf *_b7 = _BUF(v94);
    _U4 v149 = _U4{_ldc(_b7->p, _b7->meta, v141), 0u, 0u, 0u};
    v150 = as_type<float>(v149.x);
    uint v152 = uint(v141 + 4u);
    constant _Buf *_b8 = _BUF(v94);
    _U4 v153 = _U4{_ldc(_b8->p, _b8->meta, v152), 0u, 0u, 0u};
    v154 = as_type<float>(v153.x);
    uint v156 = uint(v141 + 8u);
    constant _Buf *_b9 = _BUF(v94);
    _U4 v157 = _U4{_ldc(_b9->p, _b9->meta, v156), 0u, 0u, 0u};
    v158 = as_type<float>(v157.x);
    uint v160 = uint(v141 + 12u);
    constant _Buf *_b10 = _BUF(v94);
    _U4 v161 = _U4{_ldc(_b10->p, _b10->meta, v160), 0u, 0u, 0u};
    float v162 = as_type<float>(v161.x);
    v163 = as_type<uint>(v162);
    bool v164 = (v140 == 0u);
    if (v164) {
        uint v227 = uint(v112 + 44u);
        constant _Buf *_b11 = _BUF(v94);
        _U4 v235 = _U4{_ldc(_b11->p, _b11->meta, v227), 0u, 0u, 0u};
        float v236 = as_type<float>(v235.x);
        v237 = as_type<uint>(v236);
        bool v243 = (v237 == 4294967295u);
        if (v243) {
            v278 = v100;
            v279 = 0u;
            v280 = 0u;
            v281 = 0u;
            v282 = 0u;
            v283 = 0u;
            v284 = 0u;
        } else {
            uint v245 = uint(v123 << 6u);
            uint v246 = uint(v245 + v237);
            uint v247 = (v124 ? v246 : v100);
            uint v248 = uint(12u + v247);
            constant _Buf *_b12 = _BUF(v94);
            _U4 v253 = _U4{_ldc(_b12->p, _b12->meta, v248), 0u, 0u, 0u};
            float v254 = as_type<float>(v253.x);
            uint v255 = as_type<uint>(v254);
            uint v256 = (v124 ? v255 : 0u);
            uint v257 = uint(28u + v247);
            constant _Buf *_b13 = _BUF(v94);
            _U4 v258 = _U4{_ldc(_b13->p, _b13->meta, v257), 0u, 0u, 0u};
            float v259 = as_type<float>(v258.x);
            uint v260 = as_type<uint>(v259);
            uint v261 = (v124 ? v260 : 0u);
            uint v262 = uint(44u + v247);
            constant _Buf *_b14 = _BUF(v94);
            _U4 v263 = _U4{_ldc(_b14->p, _b14->meta, v262), _ldc(_b14->p, _b14->meta, v262 + 4u), 0u, 0u};
            float v264 = as_type<float>(v263.x);
            uint v265 = as_type<uint>(v264);
            uint v266 = (v124 ? v265 : 0u);
            float v267 = as_type<float>(v263.y);
            uint v268 = as_type<uint>(v267);
            uint v269 = (v124 ? v268 : 0u);
            uint v270 = uint(56u + v247);
            constant _Buf *_b15 = _BUF(v94);
            _U4 v271 = _U4{_ldc(_b15->p, _b15->meta, v270), _ldc(_b15->p, _b15->meta, v270 + 4u), 0u, 0u};
            float v272 = as_type<float>(v271.x);
            uint v273 = as_type<uint>(v272);
            uint v274 = (v124 ? v273 : 0u);
            float v275 = as_type<float>(v271.y);
            uint v276 = as_type<uint>(v275);
            uint v277 = (v124 ? v276 : 0u);
            v278 = v247;
            v279 = v266;
            v280 = v269;
            v281 = v261;
            v282 = v256;
            v283 = v274;
            v284 = v277;
        }
    } else {
        uint v166 = uint(v140 << 5u);
        uint v170 = uint(v166 >> 5u);
        uint v178 = min(v170, 2097151u);
        uint v179 = uint(v178 << 2u);
        _U4 v182 = _U4{_ld(_ab.sv255, v179), 0u, 0u, 0u};
        float v183 = as_type<float>(v182.x);
        uint v184 = as_type<uint>(v183);
        uint v185 = uint(v184 & 1073741823u);
        uint v186 = uint(v123 * v185);
        uint v187 = uint(v186 + 12u);
        constant _Buf *_b16 = _BUF(v170);
        _U4 v188 = _U4{_ldc(_b16->p, _b16->meta, v187), 0u, 0u, 0u};
        float v189 = as_type<float>(v188.x);
        uint v190 = as_type<uint>(v189);
        uint v191 = (v124 ? v190 : 0u);
        uint v194 = uint(v186 + 28u);
        constant _Buf *_b17 = _BUF(v170);
        _U4 v195 = _U4{_ldc(_b17->p, _b17->meta, v194), 0u, 0u, 0u};
        float v196 = as_type<float>(v195.x);
        uint v197 = as_type<uint>(v196);
        uint v198 = (v124 ? v197 : 0u);
        uint v201 = uint(v186 + 48u);
        constant _Buf *_b18 = _BUF(v170);
        _U4 v202 = _U4{_ldc(_b18->p, _b18->meta, v201), 0u, 0u, 0u};
        float v203 = as_type<float>(v202.x);
        uint v204 = as_type<uint>(v203);
        uint v205 = (v124 ? v204 : 0u);
        uint v208 = uint(v186 + 56u);
        constant _Buf *_b19 = _BUF(v170);
        _U4 v209 = _U4{_ldc(_b19->p, _b19->meta, v208), 0u, 0u, 0u};
        float v210 = as_type<float>(v209.x);
        uint v211 = as_type<uint>(v210);
        uint v212 = (v124 ? v211 : 0u);
        uint v215 = uint(v186 + 44u);
        constant _Buf *_b20 = _BUF(v170);
        _U4 v216 = _U4{_ldc(_b20->p, _b20->meta, v215), 0u, 0u, 0u};
        float v217 = as_type<float>(v216.x);
        uint v218 = as_type<uint>(v217);
        uint v219 = (v124 ? v218 : 0u);
        uint v222 = uint(v186 + 60u);
        constant _Buf *_b21 = _BUF(v170);
        _U4 v223 = _U4{_ldc(_b21->p, _b21->meta, v222), 0u, 0u, 0u};
        float v224 = as_type<float>(v223.x);
        uint v225 = as_type<uint>(v224);
        uint v226 = (v124 ? v225 : 0u);
        v278 = v100;
        v279 = v219;
        v280 = v205;
        v281 = v198;
        v282 = v191;
        v283 = v212;
        v284 = v226;
    }
    float v285 = as_type<float>(v280);
    float v286 = as_type<float>(v283);
    float v287 = fmin(v285, v286);
    uint v290 = uint(v280 | v283);
    uint v291 = uint(v290 & 2147483647u);
    bool v292 = (v291 == 0u);
    float v294 = as_type<float>(v290);
    float v295 = (v292 ? v294 : v287);
    uint v296 = as_type<uint>(v295);
    uint v297 = (v124 ? v296 : v278);
    v298 = (v124 ? 1065353216u : 0u);
    uint v299 = uint(v163 & 8u);
    bool v300 = (v299 != 0u);
    float v302 = as_type<float>(v297);
    float v303 = (1.0f / v302);
    uint v304 = as_type<uint>(v303);
    v305 = (v124 ? v304 : v278);
    if (v300) {
        v545 = v298;
        v546 = v280;
        v547 = v283;
        v548 = v284;
    } else {
        float v307 = as_type<float>(v282);
        float v308 = (v150 - v307);
        uint v309 = as_type<uint>(v308);
        uint v310 = (v124 ? v309 : 0u);
        float v312 = as_type<float>(v281);
        float v313 = (v154 - v312);
        uint v314 = as_type<uint>(v313);
        uint v315 = (v124 ? v314 : v280);
        uint v316 = uint(v112 + 52u);
        float v318 = as_type<float>(v279);
        float v319 = (v158 - v318);
        uint v320 = as_type<uint>(v319);
        v321 = (v124 ? v320 : v283);
        constant _Buf *_b22 = _BUF(v94);
        _U4 v328 = _U4{_ldc(_b22->p, _b22->meta, v316), 0u, 0u, 0u};
        float v329 = as_type<float>(v328.x);
        v330 = as_type<uint>(v329);
        float v331 = as_type<float>(v310);
        float v333 = (v331 * v331);
        bool v334 = (v331 == 0.0f);
        float v337 = (v334 ? 0.0f : v333);
        uint v338 = as_type<uint>(v337);
        uint v339 = (v124 ? v338 : 0u);
        float v340 = as_type<float>(v315);
        float v342 = as_type<float>(v339);
        float v343 = fma(v340, v340, v342);
        uint v344 = as_type<uint>(v343);
        uint v345 = (v124 ? v344 : 0u);
        float v346 = as_type<float>(v321);
        float v348 = as_type<float>(v345);
        float v349 = fma(v346, v346, v348);
        uint v350 = as_type<uint>(v349);
        uint v351 = (v124 ? v350 : 0u);
        float v352 = as_type<float>(v351);
        float v353 = sqrt(v352);
        uint v354 = as_type<uint>(v353);
        v355 = (v124 ? v354 : v280);
        bool v357 = (v330 == 4294967295u);
        if (v357) {
            v383 = 0u;
            v384 = v321;
        } else {
            uint v359 = uint(v123 >> 3u);
            uint v360 = (v124 ? v359 : 0u);
            uint v361 = uint(v123 & 31u);
            uint v362 = uint(1u << v361);
            uint v363 = (v124 ? v362 : v283);
            uint v364 = uint(536870908u & v360);
            uint v365 = (v124 ? v364 : 0u);
            uint v366 = uint(v330 + v365);
            uint v367 = (v124 ? v366 : 0u);
            constant _Buf *_b23 = _BUF(v94);
            _U4 v373 = _U4{_ldc(_b23->p, _b23->meta, v367), 0u, 0u, 0u};
            float v374 = as_type<float>(v373.x);
            uint v375 = as_type<uint>(v374);
            uint v376 = (v124 ? v375 : 0u);
            uint v377 = uint(v376 & v363);
            uint v378 = (v124 ? v377 : 0u);
            bool v379 = (0u != v378);
            bool v380 = (v124 && v379);
            uint v381 = (v380 ? 4294967295u : 0u);
            uint v382 = (v124 ? v381 : 0u);
            v383 = v382;
            v384 = v363;
        }
        uint v385 = uint(v146 + 88u);
        constant _Buf *_b24 = _BUF(v94);
        _U4 v392 = _U4{_ldc(_b24->p, _b24->meta, v385), 0u, 0u, 0u};
        v393 = as_type<float>(v392.x);
        v394 = as_type<uint>(v393);
        uint v395 = uint(v385 + 4u);
        constant _Buf *_b25 = _BUF(v94);
        _U4 v396 = _U4{_ldc(_b25->p, _b25->meta, v395), 0u, 0u, 0u};
        v397 = as_type<float>(v396.x);
        uint v399 = uint(v385 + 8u);
        constant _Buf *_b26 = _BUF(v94);
        _U4 v400 = _U4{_ldc(_b26->p, _b26->meta, v399), 0u, 0u, 0u};
        v401 = as_type<float>(v400.x);
        uint v403 = uint(v385 + 12u);
        constant _Buf *_b27 = _BUF(v94);
        _U4 v404 = _U4{_ldc(_b27->p, _b27->meta, v403), 0u, 0u, 0u};
        v405 = as_type<float>(v404.x);
        v407 = (4294967295u == v383);
        bool v408 = (v407 != true);
        bool v409 = (v124 ? v408 : true);
        if (v409) {
            v501 = v383;
            v502 = v384;
            v503 = v284;
        } else {
            float v410 = float(as_type<half>(ushort(v284)));
            float v413 = fma(v410, v405, 0.0f);
            v414 = as_type<uint>(v413);
            float v418 = fma(v410, v405, 1e-7f);
            uint v419 = as_type<uint>(v418);
            float v423 = fma(v410, v405, v401);
            v424 = as_type<uint>(v423);
            float v425 = fmax(v423, v418);
            uint v428 = uint(v424 | v419);
            uint v429 = uint(v428 & 2147483647u);
            bool v430 = (v429 == 0u);
            uint v431 = uint(v424 & v419);
            float v432 = as_type<float>(v431);
            float v433 = (v430 ? v432 : v425);
            v434 = as_type<uint>(v433);
            v435 = as_type<float>(v355);
            v436 = (v435 > v433);
            if (v436) {
                float v439 = (-1e-7f + v397);
                uint v440 = as_type<uint>(v439);
                float v442 = fmin(v393, v439);
                uint v445 = uint(v394 | v440);
                uint v446 = uint(v445 & 2147483647u);
                bool v447 = (v446 == 0u);
                float v449 = as_type<float>(v445);
                float v450 = (v447 ? v449 : v442);
                uint v451 = as_type<uint>(v450);
                bool v453 = (v435 >= v450);
                float v455 = (v397 - v450);
                uint v456 = as_type<uint>(v455);
                uint v457 = (v453 ? v456 : 1065353216u);
                float v459 = (v435 - v450);
                uint v460 = as_type<uint>(v459);
                uint v461 = (v453 ? v460 : v451);
                float v462 = as_type<float>(v457);
                float v463 = (1.0f / v462);
                uint v464 = as_type<uint>(v463);
                uint v465 = (v453 ? v464 : 1065353216u);
                float v466 = as_type<float>(v461);
                float v467 = (-0.0f - v466);
                float v468 = as_type<float>(v465);
                float v470 = fma(v467, v468, 1.0f);
                float v471 = fmin(fmax(v470, 0.0f), 1.0f);
                uint v472 = as_type<uint>(v471);
                uint v473 = (v453 ? v472 : 1065353216u);
                v474 = v473;
                v475 = v461;
            } else {
                v474 = v414;
                v475 = v434;
            }
            bool v476 = (v436 != true);
            float v477 = as_type<float>(v475);
            float v478 = as_type<float>(v474);
            float v479 = (v477 - v478);
            uint v480 = as_type<uint>(v479);
            uint v481 = (v476 ? v480 : v475);
            float v484 = (v435 - v478);
            uint v485 = as_type<uint>(v484);
            uint v486 = (v476 ? v485 : v474);
            float v487 = as_type<float>(v481);
            float v488 = (1.0f / v487);
            uint v489 = as_type<uint>(v488);
            uint v490 = (v476 ? v489 : v475);
            float v491 = as_type<float>(v486);
            float v492 = as_type<float>(v490);
            float v493 = (v491 * v492);
            bool v494 = (v491 == 0.0f);
            bool v495 = (v492 == 0.0f);
            bool v496 = (v494 || v495);
            float v497 = (v496 ? 0.0f : v493);
            float v498 = fmin(fmax(v497, 0.0f), 1.0f);
            uint v499 = as_type<uint>(v498);
            uint v500 = (v476 ? v499 : v474);
            v501 = v500;
            v502 = v490;
            v503 = v424;
        }
        bool v504 = (v124 ? v407 : true);
        if (v504) {
            v542 = v501;
            v543 = v355;
            v544 = v502;
        } else {
            float v507 = (-1e-7f + v397);
            uint v508 = as_type<uint>(v507);
            float v510 = fmin(v393, v507);
            uint v513 = uint(v394 | v508);
            uint v514 = uint(v513 & 2147483647u);
            bool v515 = (v514 == 0u);
            float v517 = as_type<float>(v513);
            float v518 = (v515 ? v517 : v510);
            uint v519 = as_type<uint>(v518);
            float v520 = as_type<float>(v355);
            bool v521 = (v520 >= v518);
            float v523 = (v397 - v518);
            uint v524 = as_type<uint>(v523);
            uint v525 = (v521 ? v524 : 1065353216u);
            float v527 = (v520 - v518);
            uint v528 = as_type<uint>(v527);
            uint v529 = (v521 ? v528 : v355);
            float v530 = as_type<float>(v525);
            float v531 = (1.0f / v530);
            uint v532 = as_type<uint>(v531);
            uint v533 = (v521 ? v532 : 1065353216u);
            float v534 = as_type<float>(v529);
            float v535 = (-0.0f - v534);
            float v536 = as_type<float>(v533);
            float v538 = fma(v535, v536, 1.0f);
            float v539 = fmin(fmax(v538, 0.0f), 1.0f);
            uint v540 = as_type<uint>(v539);
            uint v541 = (v521 ? v540 : 1065353216u);
            v542 = v541;
            v543 = v529;
            v544 = v519;
        }
        v545 = v542;
        v546 = v543;
        v547 = v544;
        v548 = v503;
    }
    float v550 = as_type<float>(v305);
    v551 = (0.0f < v550);
    v553 = as_type<float>(v545);
    v554 = (0.0f < v553);
    v555 = uint(v112 + 12u);
    v556 = uint(v112 + 16u);
    v557 = uint(v112 + 36u);
    v558 = uint(v112 + 68u);
    v559 = uint(v112 + 88u);
    v560 = uint(v146 + 48u);
    v561 = uint(v146 + 68u);
    v562 = uint(v146 + 72u);
    v563 = uint(v146 + 104u);
    v564 = uint(v146 + 108u);
    v565 = uint(v146 + 112u);
    v566 = uint(v146 + 116u);
    v567 = uint(v146 + 128u);
    v568 = uint(v146 + 136u);
    constant _Buf *_b28 = _BUF(v94);
    _U4 v575 = _U4{_ldc(_b28->p, _b28->meta, v562), 0u, 0u, 0u};
    v576 = as_type<float>(v575.x);
    uint v578 = uint(v562 + 4u);
    constant _Buf *_b29 = _BUF(v94);
    _U4 v579 = _U4{_ldc(_b29->p, _b29->meta, v578), 0u, 0u, 0u};
    v580 = as_type<float>(v579.x);
    v581 = as_type<uint>(v580);
    uint v582 = uint(v562 + 8u);
    constant _Buf *_b30 = _BUF(v94);
    _U4 v583 = _U4{_ldc(_b30->p, _b30->meta, v582), 0u, 0u, 0u};
    v584 = as_type<float>(v583.x);
    v585 = as_type<uint>(v584);
    uint v586 = uint(v562 + 12u);
    constant _Buf *_b31 = _BUF(v94);
    _U4 v587 = _U4{_ldc(_b31->p, _b31->meta, v586), 0u, 0u, 0u};
    float v588 = as_type<float>(v587.x);
    v589 = as_type<uint>(v588);
    bool v592 = (v588 >= 0.0f);
    bool v593 = (v554 && v592);
    bool v594 = (v551 && v593);
    bool v595 = (v124 && v594);
    if (v595) {
        v629 = 3u;
        v630 = v305;
    } else {
        bool v598 = (v580 >= 0.0f);
        bool v599 = (v551 && v554);
        bool v600 = (v124 && v599);
        bool v601 = (v554 && v598);
        bool v602 = (v551 && v601);
        bool v603 = (v124 && v602);
        uint v604 = (v603 ? 1u : 0u);
        uint v605 = (v600 ? v604 : v305);
        bool v608 = (v584 < 0.0f);
        bool v609 = (v554 && v608);
        bool v610 = (v551 && v609);
        bool v611 = (v124 && v610);
        uint v612 = (v611 ? v605 : 2u);
        uint v613 = (v600 ? v612 : v305);
        uint v614 = simd_broadcast_first(v613);
        _U4 v615 = _U4{uint(ulong(simd_ballot(v600))), 0u, 0u, 0u};
        uint v616 = v615.x;
        uint v617 = v615.y;
        uint v618 = _fbl(v616);
        uint v619 = _fbl(v617);
        uint v620 = uint(v619 + 32u);
        bool v621 = (v616 != 0u);
        bool v622 = (v617 != 0u);
        bool v623 = (v621 || v622);
        uint v624 = (v621 ? v618 : v620);
        uint v625 = _lane;
        uint v626 = (v623 ? v624 : v625);
        uint v627 = simd_shuffle(v613, ushort(v626));
        uint v628 = (v623 ? v627 : v614);
        v629 = v628;
        v630 = v613;
    }
    bool v633 = (v580 < 0.0f);
    bool v634 = (v629 == 0u);
    bool v635 = (v551 && v554);
    v636 = (v124 && v635);
    v637 = (v636 ? 3212836864u : v546);
    v638 = (v636 ? v629 : v630);
    bool v639 = (v633 || v634);
    bool v640 = (v554 && v639);
    bool v641 = (v551 && v640);
    bool v642 = (v124 && v641);
    if (v642) {
        v849 = v638;
        v850 = v279;
        v851 = v637;
        v852 = v281;
    } else {
        float v646 = as_type<float>(v282);
        float v647 = (v150 - v646);
        uint v648 = as_type<uint>(v647);
        uint v649 = (v636 ? v648 : v630);
        float v651 = as_type<float>(v281);
        float v652 = (v154 - v651);
        uint v653 = as_type<uint>(v652);
        v654 = (v636 ? v653 : v546);
        float v656 = as_type<float>(v279);
        float v657 = (v158 - v656);
        uint v658 = as_type<uint>(v657);
        uint v659 = (v636 ? v658 : v279);
        v662 = (v576 >= 0.0f);
        float v663 = as_type<float>(v649);
        float v665 = (v663 * v663);
        bool v666 = (v663 == 0.0f);
        float v669 = (v666 ? 0.0f : v665);
        uint v670 = as_type<uint>(v669);
        uint v671 = (v636 ? v670 : v630);
        float v672 = as_type<float>(v654);
        float v674 = as_type<float>(v671);
        float v675 = fma(v672, v672, v674);
        uint v676 = as_type<uint>(v675);
        uint v677 = (v636 ? v676 : v630);
        float v678 = as_type<float>(v659);
        float v680 = as_type<float>(v677);
        float v681 = fma(v678, v678, v680);
        uint v682 = as_type<uint>(v681);
        v683 = (v636 ? v682 : v630);
        float v684 = as_type<float>(v683);
        float v685 = sqrt(v684);
        uint v686 = as_type<uint>(v685);
        v687 = (v636 ? v686 : v279);
        v689 = as_type<float>(v687);
        v690 = (v576 > v689);
        bool v691 = (v690 != true);
        bool v692 = (v662 ? v691 : true);
        bool v693 = (v554 ? v692 : true);
        bool v694 = (v551 ? v693 : true);
        bool v695 = (v124 ? v694 : true);
        if (v695) {
            v739 = v683;
            v740 = v687;
            v741 = v654;
        } else {
            v698 = (v576 - v689);
            constant _Buf *_b32 = _BUF(v94);
            _U4 v706 = _U4{_ldc(_b32->p, _b32->meta, v560), 0u, 0u, 0u};
            v707 = as_type<float>(v706.x);
            v708 = as_type<uint>(v707);
            float v723 = (1.0f / v707);
            bool v726 = (v698 < v707);
            float v727 = (v698 * v723);
            bool v728 = (v698 == 0.0f);
            bool v729 = (v723 == 0.0f);
            bool v730 = (v728 || v729);
            float v731 = (v730 ? 0.0f : v727);
            uint v732 = as_type<uint>(v731);
            bool v733 = (v690 && v726);
            bool v734 = (v662 && v733);
            bool v735 = (v554 && v734);
            bool v736 = (v551 && v735);
            bool v737 = (v124 && v736);
            uint v738 = (v737 ? v732 : 3212836864u);
            v739 = 0u;
            v740 = v708;
            v741 = v738;
        }
        bool v742 = (v662 && v690);
        bool v743 = (v554 ? v742 : true);
        bool v744 = (v551 ? v743 : true);
        bool v745 = (v124 ? v744 : true);
        if (v745) {
            v845 = v739;
            v846 = v740;
            v847 = v741;
            v848 = v281;
        } else {
            v0 = 0u;
            v746 = 0u;
            v750 = v741;
            v751 = v281;
            while (true) {
                v752 = uint(v746 + 1u);
                bool v753 = (v752 >= v629);
                if (v753) {
                    v770 = v750;
                    v771 = 4294967295u;
                } else {
                    bool v754 = (v752 == 2u);
                    uint v755 = (v754 ? v585 : v581);
                    bool v756 = (v752 == 3u);
                    v757 = (v756 ? v589 : v755);
                    float v758 = as_type<float>(v757);
                    bool v760 = (v758 >= 0.0f);
                    float v762 = as_type<float>(v740);
                    bool v763 = (v758 > v762);
                    bool v764 = (v760 && v763);
                    v765 = (v764 ? 0u : v751);
                    bool v766 = (v763 != true);
                    bool v767 = (v760 ? v766 : true);
                    if (v767) {
                        uint v768 = uint(v0 + 1u);
                        bool v769 = (v768 < 4096u);
                        if (v769) {
                            v0 = v768;
                            v746 = v752;
                            v750 = v757;
                            v751 = v765;
                            continue;
                        } else {
                            return;
                        }
                    } else {
                        v770 = v757;
                        v771 = v765;
                    }
                }
                break;
            }
            v772 = (4294967295u == v771);
            bool v773 = (v690 ? false : v772);
            bool v774 = (v662 ? v773 : v772);
            v775 = (v774 ? 3212836864u : v770);
            v776 = (v774 ? v629 : v752);
            bool v777 = (v690 || v772);
            bool v778 = (v662 ? v777 : v772);
            if (v778) {
                v845 = v776;
                v846 = v740;
                v847 = v775;
                v848 = v771;
            } else {
                float v779 = as_type<float>(v775);
                float v780 = as_type<float>(v740);
                v781 = (v779 - v780);
                v782 = as_type<uint>(v781);
                v783 = (3u != v776);
                bool v784 = (v783 != true);
                bool v785 = (v690 || v784);
                bool v786 = (v662 ? v785 : v784);
                if (v786) {
                    v826 = 0u;
                } else {
                    constant _Buf *_b33 = _BUF(v94);
                    _U4 v793 = _U4{_ldc(_b33->p, _b33->meta, v560), 0u, 0u, 0u};
                    float v794 = as_type<float>(v793.x);
                    uint v795 = as_type<uint>(v794);
                    uint v796 = uint(v560 + 4u);
                    constant _Buf *_b34 = _BUF(v94);
                    _U4 v797 = _U4{_ldc(_b34->p, _b34->meta, v796), 0u, 0u, 0u};
                    float v798 = as_type<float>(v797.x);
                    uint v799 = as_type<uint>(v798);
                    uint v800 = uint(v560 + 8u);
                    constant _Buf *_b35 = _BUF(v94);
                    _U4 v801 = _U4{_ldc(_b35->p, _b35->meta, v800), 0u, 0u, 0u};
                    float v802 = as_type<float>(v801.x);
                    uint v803 = as_type<uint>(v802);
                    bool v808 = (1u == v776);
                    bool v809 = (v783 && v808);
                    bool v810 = (v772 ? false : v809);
                    bool v811 = (v690 ? false : v810);
                    bool v812 = (v662 ? v811 : v810);
                    bool v813 = (v554 && v812);
                    bool v814 = (v551 && v813);
                    bool v815 = (v124 && v814);
                    uint v816 = (v815 ? v799 : v795);
                    bool v817 = (2u == v776);
                    bool v818 = (v783 && v817);
                    bool v819 = (v772 ? false : v818);
                    bool v820 = (v690 ? false : v819);
                    bool v821 = (v662 ? v820 : v819);
                    bool v822 = (v554 && v821);
                    bool v823 = (v551 && v822);
                    bool v824 = (v124 && v823);
                    uint v825 = (v824 ? v803 : v816);
                    v826 = v825;
                }
                float v827 = as_type<float>(v826);
                float v828 = (1.0f / v827);
                bool v831 = (v781 < v827);
                float v832 = (v781 * v828);
                bool v833 = (v781 == 0.0f);
                bool v834 = (v828 == 0.0f);
                bool v835 = (v833 || v834);
                float v836 = (v835 ? 0.0f : v832);
                uint v837 = as_type<uint>(v836);
                bool v838 = (v772 ? false : v831);
                bool v839 = (v690 ? false : v838);
                bool v840 = (v662 ? v839 : v838);
                bool v841 = (v554 && v840);
                bool v842 = (v551 && v841);
                bool v843 = (v124 && v842);
                uint v844 = (v843 ? v837 : 3212836864u);
                v845 = v776;
                v846 = v782;
                v847 = v844;
                v848 = v837;
            }
        }
        v849 = v845;
        v850 = v846;
        v851 = v847;
        v852 = v848;
    }
    constant _Buf *_b36 = _BUF(v94);
    _U4 v859 = _U4{_ldc(_b36->p, _b36->meta, v561), 0u, 0u, 0u};
    float v860 = as_type<float>(v859.x);
    uint v861 = as_type<uint>(v860);
    float v863 = as_type<float>(v851);
    bool v864 = (-1.0f < v863);
    uint v865 = uint(1u & v861);
    bool v867 = (v865 == 1u);
    bool v870 = (0.5f > v863);
    bool v871 = (v629 > v849);
    bool v872 = (v864 && v867);
    bool v873 = (v554 && v872);
    bool v874 = (v551 && v873);
    bool v875 = (v124 && v874);
    v876 = (v875 ? 3212836864u : v851);
    bool v877 = (v870 && v871);
    bool v878 = (v867 && v877);
    bool v879 = (v864 && v878);
    bool v880 = (v554 && v879);
    bool v881 = (v551 && v880);
    bool v882 = (v124 && v881);
    uint v885 = uint(v882);
    uint v886 = uint(v849 + v885);
    v890 = (v875 ? v886 : v849);
    v892 = as_type<float>(v876);
    v893 = (0.0f <= v892);
    bool v894 = (v893 != true);
    bool v895 = (v554 ? v894 : true);
    bool v896 = (v551 ? v895 : true);
    bool v897 = (v124 ? v896 : true);
    if (v897) {
        v927 = v890;
        v928 = v876;
    } else {
        bool v900 = (0.003921569f > v892);
        bool v901 = (v629 > v890);
        uint v902 = (v900 ? 3212836864u : v876);
        bool v903 = (v900 && v901);
        bool v904 = (v893 && v903);
        bool v905 = (v554 && v904);
        bool v906 = (v551 && v905);
        bool v907 = (v124 && v906);
        uint v910 = uint(v907);
        uint v911 = uint(v890 + v910);
        uint v915 = (v900 ? v911 : v890);
        float v917 = as_type<float>(v902);
        bool v918 = (0.99607843f >= v917);
        bool v919 = (v900 != true);
        bool v920 = (v900 ? false : v918);
        bool v921 = (v893 && v920);
        bool v922 = (v554 && v921);
        bool v923 = (v551 && v922);
        bool v924 = (v124 && v923);
        uint v925 = (v924 ? v902 : 3212836864u);
        uint v926 = (v919 ? v925 : v902);
        v927 = v915;
        v928 = v926;
    }
    float v930 = as_type<float>(v928);
    v931 = (0.0f <= v930);
    v932 = (v629 > v927);
    float v937 = (v553 + v553);
    float v938 = fmin(fmax(v937, 0.0f), 1.0f);
    uint v939 = as_type<uint>(v938);
    uint v940 = (v636 ? v939 : v852);
    float v943 = (255.0f * v553);
    v945 = (v553 == 0.0f);
    float v947 = (v945 ? 0.0f : v943);
    uint v948 = as_type<uint>(v947);
    uint v949 = (v636 ? v948 : v282);
    constant _Buf *_b37 = _BUF(v94);
    _U4 v956 = _U4{_ldc(_b37->p, _b37->meta, v567), 0u, 0u, 0u};
    float v957 = as_type<float>(v956.x);
    v958 = as_type<uint>(v957);
    constant _Buf *_b38 = _BUF(v94);
    _U4 v961 = _U4{_ldc(_b38->p, _b38->meta, v559), 0u, 0u, 0u};
    float v962 = as_type<float>(v961.x);
    v963 = as_type<uint>(v962);
    constant _Buf *_b39 = _BUF(v94);
    _U4 v966 = _U4{_ldc(_b39->p, _b39->meta, v558), 0u, 0u, 0u};
    float v967 = as_type<float>(v966.x);
    v968 = as_type<uint>(v967);
    uint v969 = uint(v558 + 4u);
    constant _Buf *_b40 = _BUF(v94);
    _U4 v970 = _U4{_ldc(_b40->p, _b40->meta, v969), 0u, 0u, 0u};
    float v971 = as_type<float>(v970.x);
    v972 = as_type<uint>(v971);
    uint v973 = uint(v558 + 8u);
    constant _Buf *_b41 = _BUF(v94);
    _U4 v974 = _U4{_ldc(_b41->p, _b41->meta, v973), 0u, 0u, 0u};
    float v975 = as_type<float>(v974.x);
    v976 = as_type<uint>(v975);
    uint v977 = uint(v558 + 12u);
    constant _Buf *_b42 = _BUF(v94);
    _U4 v978 = _U4{_ldc(_b42->p, _b42->meta, v977), 0u, 0u, 0u};
    float v979 = as_type<float>(v978.x);
    v980 = as_type<uint>(v979);
    bool v981 = (v931 && v932);
    bool v982 = (v554 && v981);
    bool v983 = (v551 && v982);
    v984 = (v124 && v983);
    uint v985 = (v984 ? v928 : 1065353216u);
    v986 = (v636 ? v985 : v850);
    constant _Buf *_b43 = _BUF(v94);
    _U4 v989 = _U4{_ldc(_b43->p, _b43->meta, v557), 0u, 0u, 0u};
    float v990 = as_type<float>(v989.x);
    v991 = as_type<uint>(v990);
    constant _Buf *_b44 = _BUF(v94);
    _U4 v994 = _U4{_ldc(_b44->p, _b44->meta, v556), 0u, 0u, 0u};
    float v995 = as_type<float>(v994.x);
    v996 = as_type<uint>(v995);
    uint v997 = uint(v556 + 4u);
    constant _Buf *_b45 = _BUF(v94);
    _U4 v998 = _U4{_ldc(_b45->p, _b45->meta, v997), 0u, 0u, 0u};
    float v999 = as_type<float>(v998.x);
    v1000 = as_type<uint>(v999);
    uint v1001 = uint(v556 + 8u);
    constant _Buf *_b46 = _BUF(v94);
    _U4 v1002 = _U4{_ldc(_b46->p, _b46->meta, v1001), 0u, 0u, 0u};
    float v1003 = as_type<float>(v1002.x);
    v1004 = as_type<uint>(v1003);
    constant _Buf *_b47 = _BUF(v94);
    _U4 v1011 = _U4{_ldc(_b47->p, _b47->meta, v568), 0u, 0u, 0u};
    float v1012 = as_type<float>(v1011.x);
    v1013 = as_type<uint>(v1012);
    constant _Buf *_b48 = _BUF(v94);
    _U4 v1016 = _U4{_ldc(_b48->p, _b48->meta, v563), 0u, 0u, 0u};
    float v1017 = as_type<float>(v1016.x);
    v1018 = as_type<uint>(v1017);
    v1019 = as_type<float>(v986);
    float v1021 = (v1019 + v1019);
    float v1022 = fmin(fmax(v1021, 0.0f), 1.0f);
    uint v1023 = as_type<uint>(v1022);
    uint v1024 = (v636 ? v1023 : v928);
    uint v1025 = uint(v92 + 5920u);
    v1026 = uint(v1025 >> 5u);
    uint v1031 = uint(v80 + 32u);
    v1032 = uint(v1031 >> 5u);
    uint v1037 = uint(v80 + 64u);
    v1038 = uint(v1037 >> 5u);
    uint v1043 = uint(v80 + 96u);
    v1044 = uint(v1043 >> 5u);
    float v1049 = as_type<float>(v940);
    float v1050 = as_type<float>(v1024);
    float v1051 = (v1049 * v1050);
    bool v1052 = (v1049 == 0.0f);
    bool v1053 = (v1050 == 0.0f);
    bool v1054 = (v1052 || v1053);
    float v1055 = (v1054 ? 0.0f : v1051);
    uint v1056 = as_type<uint>(v1055);
    uint v1057 = (v636 ? v1056 : v928);
    uint v1058 = uint(65535u & v123);
    v1059 = (v636 ? v1058 : v123);
    float v1060 = as_type<float>(v949);
    uint v1061 = uint(v1060);
    v1062 = (v636 ? v1061 : v282);
    v1063 = (0u == v927);
    float v1065 = as_type<float>(v1057);
    float v1066 = (255.0f * v1065);
    bool v1068 = (v1065 == 0.0f);
    float v1070 = (v1068 ? 0.0f : v1066);
    uint v1071 = as_type<uint>(v1070);
    uint v1072 = (v636 ? v1071 : v852);
    bool v1075 = (0.0f <= v1065);
    uint v1077 = uint(v1062 << 24u);
    uint v1078 = uint(v1077 | v1059);
    v1079 = (v636 ? v1078 : v928);
    float v1080 = as_type<float>(v1072);
    uint v1081 = uint(v1080);
    uint v1082 = uint(v1081 << 16u);
    uint v1084 = (v636 ? v1082 : v852);
    uint v1085 = uint(16711680u & v1084);
    uint v1086 = (v636 ? v1085 : v852);
    bool v1087 = (v554 && v1075);
    bool v1088 = (v551 && v1087);
    bool v1089 = (v124 && v1088);
    uint v1090 = (v1089 ? v1086 : 16711680u);
    uint v1091 = (v636 ? v1090 : v852);
    uint v1092 = uint(v1079 | v1091);
    v1093 = (v636 ? v1092 : v852);
    v1094 = (v1063 != true);
    bool v1095 = (v554 ? v1094 : true);
    bool v1096 = (v551 ? v1095 : true);
    bool v1097 = (v124 ? v1096 : true);
    if (v1097) {
        bool v8370 = (v554 && v1063);
        bool v8371 = (v551 && v8370);
        bool v8372 = (v124 && v8371);
        v2061 = v1062;
        v2062 = v547;
        v2063 = v548;
        v2064 = 0u;
        v2065 = 0u;
        v2066 = 0u;
        v2067 = 0u;
        v2070 = 0u;
        v2071 = v8372;
    } else {
        constant _Buf *_b49 = _BUF(v94);
        _U4 v1104 = _U4{_ldc(_b49->p, _b49->meta, v555), 0u, 0u, 0u};
        float v1105 = as_type<float>(v1104.x);
        v1106 = as_type<uint>(v1105);
        uint v1107 = uint(v163 & 2u);
        bool v1109 = (v1107 == 0u);
        if (v1109) {
            constant _Buf *_b50 = _BUF(v94);
            _U4 v1116 = _U4{_ldc(_b50->p, _b50->meta, v564), 0u, 0u, 0u};
            float v1117 = as_type<float>(v1116.x);
            v1118 = as_type<uint>(v1117);
            bool v1119 = (v1118 == 0u);
            bool v1120 = (v1106 == 4294967295u);
            bool v1121 = (v1119 || v1120);
            if (v1121) {
                v2061 = v1062;
                v2062 = v547;
                v2063 = v548;
                v2064 = 0u;
                v2065 = 0u;
                v2066 = 0u;
                v2067 = 0u;
                v2070 = 0u;
                v2071 = true;
            } else {
                v1122 = uint(v991 + 4u);
                uint v1123 = uint(v1018 * 20u);
                uint v1124 = uint(v1122 + v1123);
                bool v1125 = (v1018 >= v980);
                constant _Buf *_b51 = _BUF(v1026);
                v1131 = ((ulong(v1124) + 4ul <= (_b51->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b51->p + (v1124 & ~3u)), 1u, memory_order_relaxed) : 0u);
                if (v1125) {
                    v1311 = v548;
                    v1312 = 0u;
                    v1313 = 0u;
                    v1314 = 0u;
                    v1315 = 0u;
                    v1317 = 0u;
                } else {
                    uint v1132 = uint(v1018 * 12u);
                    uint v1133 = uint(v1132 + v976);
                    constant _Buf *_b52 = _BUF(v94);
                    _U4 v1140 = _U4{_ldc(_b52->p, _b52->meta, v1133), 0u, 0u, 0u};
                    float v1141 = as_type<float>(v1140.x);
                    v1142 = as_type<uint>(v1141);
                    uint v1143 = uint(v1133 + 4u);
                    constant _Buf *_b53 = _BUF(v94);
                    _U4 v1144 = _U4{_ldc(_b53->p, _b53->meta, v1143), 0u, 0u, 0u};
                    float v1145 = as_type<float>(v1144.x);
                    v1146 = as_type<uint>(v1145);
                    uint v1147 = uint(v1133 + 8u);
                    constant _Buf *_b54 = _BUF(v94);
                    _U4 v1148 = _U4{_ldc(_b54->p, _b54->meta, v1147), 0u, 0u, 0u};
                    float v1149 = as_type<float>(v1148.x);
                    v1150 = as_type<uint>(v1149);
                    v1155 = uint(v1146 & 16777215u);
                    bool v1157 = (v1142 == 0u);
                    if (v1157) {
                        uint v1298 = uint(v1018 << 4u);
                        uint v1300 = uint(v1298 + v963);
                        constant _Buf *_b55 = _BUF(v1026);
                        uint v1306 = ((ulong(v1300) + 4ul <= (_b55->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b55->p + (v1300 & ~3u)), v1155, memory_order_relaxed) : 0u);
                        v1311 = v548;
                        v1312 = 0u;
                        v1313 = 0u;
                        v1314 = 0u;
                        v1315 = 0u;
                        v1317 = 0u;
                    } else {
                        bool v1158 = (v554 && v1063);
                        bool v1159 = (v551 && v1158);
                        bool v1160 = (v124 && v1159);
                        v1161 = (v1160 ? v1155 : 0u);
                        v1162 = simd_sum(v1161);
                        uint v1166 = uint(v1165 & 31u);
                        uint v1167 = uint(1u << v1166);
                        uint v1168 = uint(v1167 - 1u);
                        bool v1169 = (v1165 >= 32u);
                        uint v1170 = (v1169 ? 4294967295u : v1168);
                        uint v1172 = popcount(v1170);
                        _U4 v1174 = _U4{uint(ulong(simd_ballot(v1160))), 0u, 0u, 0u};
                        uint v1175 = v1174.x;
                        uint v1178 = (v1169 ? 0u : v1175);
                        uint v1179 = (v1169 ? v1175 : 0u);
                        uint v1180 = _fbl(v1178);
                        uint v1181 = _fbl(v1179);
                        uint v1182 = uint(v1181 + 32u);
                        bool v1183 = (v1179 == 0u);
                        uint v1184 = (v1183 ? v1181 : v1182);
                        bool v1185 = (v1178 != 0u);
                        uint v1186 = (v1185 ? v1180 : v1184);
                        uint v1187 = uint(v1165 - 32u);
                        bool v1188 = (v1165 < 32u);
                        uint v1189 = (v1188 ? 0u : v1187);
                        uint v1190 = uint(v1189 & 31u);
                        uint v1191 = uint(1u << v1190);
                        uint v1192 = uint(v1191 - 1u);
                        bool v1193 = (v1189 >= 32u);
                        uint v1194 = (v1193 ? 4294967295u : v1192);
                        uint v1196 = popcount(v1194);
                        uint v1197 = uint(v1196 + v1172);
                        bool v1198 = (v1186 == v1197);
                        if (v1198) {
                            constant _Buf *_b56 = _BUF(v1032);
                            uint v1203 = ((ulong(0u) + 4ul <= (_b56->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b56->p + (0u & ~3u)), v1162, memory_order_relaxed) : 0u);
                            v1204 = v1203;
                        } else {
                            v1204 = 0u;
                        }
                        v1205 = simd_broadcast_first(v1204);
                        v1207 = uint(v1146 >> 24u);
                        v1209 = uint(v1013 + v1018);
                        v1215 = simd_prefix_exclusive_sum(v1161);
                        bool v1216 = (v1155 == 0u);
                        uint v1217 = uint(v1209 * 4u);
                        constant _Buf *_b57 = _BUF(v1044);
                        uint v1223 = ((ulong(v1217) + 4ul <= (_b57->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b57->p + (v1217 & ~3u)), v1150, memory_order_relaxed) : 0u);
                        if (v1216) {
                            v1311 = v1150;
                            v1312 = v1209;
                            v1313 = 0u;
                            v1314 = 0u;
                            v1315 = 0u;
                            v1317 = 0u;
                        } else {
                            uint v1225 = uint(v1059 << 6u);
                            uint v1226 = uint(v1225 + v972);
                            bool v1227 = (int(v968) > int(4294967295u));
                            v1228 = uint(v1205 + v1215);
                            uint v1229 = uint(v1150 & 2147483648u);
                            uint v1232 = uint(v1226 >> 4u);
                            uint v1233 = uint(v1229 | v1142);
                            uint v1236 = uint(v1207 << 21u);
                            uint v1238 = uint(v968 & 2147483647u);
                            v1240 = uint(v1233 | v1236);
                            uint v1243 = uint(v968 >> 10u);
                            bool v1245 = (v1063 && v1227);
                            bool v1246 = (v554 && v1245);
                            bool v1247 = (v551 && v1246);
                            bool v1248 = (v124 && v1247);
                            v1249 = (v1248 ? v1232 : v1059);
                            uint v1250 = uint(v1243 & 2097152u);
                            v1253 = uint(v1131 << 16u);
                            uint v1254 = uint(v1250 | v1238);
                            uint v1257 = uint(v1209 << 22u);
                            uint v1260 = uint(v1209 << 14u);
                            uint v1262 = uint(v1260 & 4278190080u);
                            v1264 = uint(v1254 | v1257);
                            v1266 = uint(v1262 | v1249);
                            v1 = 0u;
                            v1267 = 0u;
                            while (true) {
                                uint v1273 = uint(v1267 << 6u);
                                v1274 = uint(v1273 | v1253);
                                uint v1275 = uint(v1267 + v1228);
                                uint v1276 = uint(v1267 + 1u);
                                bool v1277 = (v1276 == v1155);
                                uint v1278 = uint(v1275 * 16u);
                                uint v1279 = uint(v1278 + 12u);
                                constant _Buf *_b58 = _BUF(v1038);
                                _stc(_b58->p, _b58->meta, v1279, v1274);
                                uint v1286 = uint(v1278 + 4u);
                                constant _Buf *_b59 = _BUF(v1038);
                                _stc(_b59->p, _b59->meta, v1286, v1264);
                                constant _Buf *_b60 = _BUF(v1038);
                                _stc(_b60->p, _b60->meta, v1278, v1240);
                                uint v1292 = uint(v1278 + 8u);
                                constant _Buf *_b61 = _BUF(v1038);
                                _stc(_b61->p, _b61->meta, v1292, v1266);
                                uint v1294 = uint(v1 + 1u);
                                bool v1295 = (v1294 >= 4096u);
                                bool v1296 = (v1277 || v1295);
                                if (v1296) {
                                    v1311 = v1253;
                                    v1312 = v1249;
                                    v1313 = v1240;
                                    v1314 = v1264;
                                    v1315 = v1274;
                                    v1317 = v1266;
                                } else {
                                    v1 = v1294;
                                    v1267 = v1276;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                }
                uint v1319 = uint(v1131 << 2u);
                v1320 = uint(v1319 + v1106);
                bool v1321 = (v1118 < 2u);
                constant _Buf *_b62 = _BUF(v1026);
                _stc(_b62->p, _b62->meta, v1320, v1093);
                if (v1321) {
                    v2061 = v1131;
                    v2062 = v1320;
                    v2063 = v1311;
                    v2064 = v1312;
                    v2065 = v1313;
                    v2066 = v1314;
                    v2067 = v1315;
                    v2070 = v1317;
                    v2071 = true;
                } else {
                    uint v1329 = uint(v1059 << 6u);
                    uint v1330 = uint(v1329 + v972);
                    v1331 = (int(v968) > int(4294967295u));
                    v1333 = uint(v1131 << 16u);
                    uint v1335 = uint(v968 >> 10u);
                    v1338 = uint(v1330 >> 4u);
                    uint v1339 = uint(v1335 & 2097152u);
                    uint v1341 = uint(v968 & 2147483647u);
                    v1343 = uint(v1339 | v1341);
                    v2 = 0u;
                    v1345 = 1u;
                    v1350 = v1312;
                    v1351 = v1313;
                    v1352 = v1314;
                    v1353 = v1315;
                    v1355 = v1317;
                    while (true) {
                        v1356 = uint(v1345 + v1018);
                        uint v1357 = uint(v1356 * 20u);
                        uint v1358 = uint(v1122 + v1357);
                        bool v1359 = (v1356 >= v980);
                        constant _Buf *_b63 = _BUF(v1026);
                        uint v1365 = ((ulong(v1358) + 4ul <= (_b63->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b63->p + (v1358 & ~3u)), 1u, memory_order_relaxed) : 0u);
                        if (v1359) {
                            v1518 = 1u;
                            v1519 = v1350;
                            v1520 = v1351;
                            v1521 = v1352;
                            v1522 = v1353;
                            v1524 = v1355;
                        } else {
                            uint v1366 = uint(v1356 * 12u);
                            uint v1367 = uint(v1366 + v976);
                            constant _Buf *_b64 = _BUF(v94);
                            _U4 v1374 = _U4{_ldc(_b64->p, _b64->meta, v1367), 0u, 0u, 0u};
                            float v1375 = as_type<float>(v1374.x);
                            v1376 = as_type<uint>(v1375);
                            uint v1377 = uint(v1367 + 4u);
                            constant _Buf *_b65 = _BUF(v94);
                            _U4 v1378 = _U4{_ldc(_b65->p, _b65->meta, v1377), 0u, 0u, 0u};
                            float v1379 = as_type<float>(v1378.x);
                            v1380 = as_type<uint>(v1379);
                            uint v1381 = uint(v1367 + 8u);
                            constant _Buf *_b66 = _BUF(v94);
                            _U4 v1382 = _U4{_ldc(_b66->p, _b66->meta, v1381), 0u, 0u, 0u};
                            float v1383 = as_type<float>(v1382.x);
                            v1384 = as_type<uint>(v1383);
                            v1389 = uint(v1380 & 16777215u);
                            bool v1391 = (v1376 == 0u);
                            if (v1391) {
                                uint v1506 = uint(v1356 << 4u);
                                uint v1508 = uint(v1506 + v963);
                                constant _Buf *_b67 = _BUF(v1026);
                                uint v1514 = ((ulong(v1508) + 4ul <= (_b67->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b67->p + (v1508 & ~3u)), v1389, memory_order_relaxed) : 0u);
                                v1518 = v1389;
                                v1519 = v1350;
                                v1520 = v1351;
                                v1521 = v1352;
                                v1522 = v1353;
                                v1524 = v1355;
                            } else {
                                v1393 = simd_sum(v1389);
                                uint v1394 = uint(v1165 & 31u);
                                uint v1395 = uint(1u << v1394);
                                uint v1396 = uint(v1395 - 1u);
                                bool v1397 = (v1165 >= 32u);
                                uint v1398 = (v1397 ? 4294967295u : v1396);
                                uint v1400 = popcount(v1398);
                                _U4 v1402 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                uint v1403 = v1402.x;
                                uint v1406 = (v1397 ? 0u : v1403);
                                uint v1407 = (v1397 ? v1403 : 0u);
                                uint v1408 = _fbl(v1406);
                                uint v1409 = _fbl(v1407);
                                uint v1410 = uint(v1409 + 32u);
                                bool v1411 = (v1407 == 0u);
                                uint v1412 = (v1411 ? v1409 : v1410);
                                bool v1413 = (v1406 != 0u);
                                uint v1414 = (v1413 ? v1408 : v1412);
                                uint v1415 = uint(v1165 - 32u);
                                bool v1416 = (v1165 < 32u);
                                uint v1417 = (v1416 ? 0u : v1415);
                                uint v1418 = uint(v1417 & 31u);
                                uint v1419 = uint(1u << v1418);
                                uint v1420 = uint(v1419 - 1u);
                                bool v1421 = (v1417 >= 32u);
                                uint v1422 = (v1421 ? 4294967295u : v1420);
                                uint v1424 = popcount(v1422);
                                uint v1425 = uint(v1424 + v1400);
                                bool v1426 = (v1414 == v1425);
                                if (v1426) {
                                    constant _Buf *_b68 = _BUF(v1032);
                                    uint v1431 = ((ulong(0u) + 4ul <= (_b68->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b68->p + (0u & ~3u)), v1393, memory_order_relaxed) : 0u);
                                    v1432 = v1431;
                                } else {
                                    v1432 = 0u;
                                }
                                v1433 = simd_broadcast_first(v1432);
                                v1435 = uint(v1380 >> 24u);
                                v1437 = uint(v1356 + v1013);
                                v1440 = simd_prefix_exclusive_sum(v1389);
                                bool v1441 = (v1389 == 0u);
                                uint v1442 = uint(v1437 * 4u);
                                constant _Buf *_b69 = _BUF(v1044);
                                uint v1448 = ((ulong(v1442) + 4ul <= (_b69->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b69->p + (v1442 & ~3u)), v1384, memory_order_relaxed) : 0u);
                                if (v1441) {
                                    v1518 = v1440;
                                    v1519 = v1384;
                                    v1520 = v1437;
                                    v1521 = v1352;
                                    v1522 = v1353;
                                    v1524 = v1355;
                                } else {
                                    bool v1449 = (v1063 && v1331);
                                    bool v1450 = (v554 && v1449);
                                    bool v1451 = (v551 && v1450);
                                    bool v1452 = (v124 && v1451);
                                    v1453 = (v1452 ? v1338 : v1059);
                                    uint v1454 = uint(v1384 & 2147483648u);
                                    uint v1457 = uint(v1437 << 14u);
                                    uint v1459 = uint(v1454 | v1376);
                                    uint v1461 = uint(v1457 & 4278190080u);
                                    v1463 = uint(v1433 + v1440);
                                    v1464 = uint(v1461 | v1453);
                                    uint v1466 = uint(v1437 << 22u);
                                    uint v1469 = uint(v1435 << 21u);
                                    v1471 = uint(v1343 | v1466);
                                    v1473 = uint(v1459 | v1469);
                                    v3 = 0u;
                                    v1475 = 0u;
                                    while (true) {
                                        uint v1481 = uint(v1475 << 6u);
                                        v1482 = uint(v1481 | v1333);
                                        uint v1483 = uint(v1475 + v1463);
                                        uint v1484 = uint(v1475 + 1u);
                                        bool v1485 = (v1484 == v1389);
                                        uint v1486 = uint(v1483 * 16u);
                                        uint v1487 = uint(v1486 + 12u);
                                        constant _Buf *_b70 = _BUF(v1038);
                                        _stc(_b70->p, _b70->meta, v1487, v1482);
                                        uint v1494 = uint(v1486 + 4u);
                                        constant _Buf *_b71 = _BUF(v1038);
                                        _stc(_b71->p, _b71->meta, v1494, v1471);
                                        constant _Buf *_b72 = _BUF(v1038);
                                        _stc(_b72->p, _b72->meta, v1486, v1473);
                                        uint v1500 = uint(v1486 + 8u);
                                        constant _Buf *_b73 = _BUF(v1038);
                                        _stc(_b73->p, _b73->meta, v1500, v1464);
                                        uint v1502 = uint(v3 + 1u);
                                        bool v1503 = (v1502 >= 4096u);
                                        bool v1504 = (v1485 || v1503);
                                        if (v1504) {
                                            v1518 = v1463;
                                            v1519 = v1453;
                                            v1520 = v1473;
                                            v1521 = v1471;
                                            v1522 = v1482;
                                            v1524 = v1464;
                                        } else {
                                            v3 = v1502;
                                            v1475 = v1484;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v1525 = uint(v1345 + 1u);
                        bool v1526 = (v1525 == v1118);
                        uint v1527 = uint(v2 + 1u);
                        bool v1528 = (v1527 >= 4096u);
                        bool v1529 = (v1526 || v1528);
                        if (v1529) {
                            v2061 = v1333;
                            v2062 = v1338;
                            v2063 = v1518;
                            v2064 = v1519;
                            v2065 = v1520;
                            v2066 = v1521;
                            v2067 = v1522;
                            v2070 = v1524;
                            v2071 = true;
                        } else {
                            v2 = v1527;
                            v1345 = v1525;
                            v1350 = v1519;
                            v1351 = v1520;
                            v1352 = v1521;
                            v1353 = v1522;
                            v1355 = v1524;
                            continue;
                        }
                        break;
                    }
                }
            }
        } else {
            v1530 = (v1106 == 4294967295u);
            uint v1531 = uint(v1018 * 12u);
            v1532 = uint(v991 + 4u);
            v1533 = (v980 > v1018);
            uint v1535 = uint(v1059 << 6u);
            uint v1536 = uint(v1535 + v972);
            v1537 = uint(v1531 + v976);
            v1538 = (int(v968) > int(4294967295u));
            uint v1540 = uint(v968 >> 10u);
            v1543 = uint(v1536 >> 4u);
            uint v1544 = uint(v968 & 2147483647u);
            uint v1546 = uint(v1540 & 2097152u);
            v1548 = uint(v1546 | v1544);
            v1550 = reverse_bits(1u);
            v1600 = 0u;
            v1604 = v547;
            v1605 = v548;
            v1606 = 0u;
            v1607 = 0u;
            v1608 = 0u;
            v1609 = 0u;
            v1612 = 0u;
            while (true) {
                constant _Buf *_b74 = _BUF(v94);
                _U4 v1619 = _U4{_ldc(_b74->p, _b74->meta, v564), 0u, 0u, 0u};
                float v1620 = as_type<float>(v1619.x);
                uint v1621 = as_type<uint>(v1620);
                v1622 = uint(v1600 * v958);
                v1623 = uint(v1621 + v1622);
                bool v1624 = (v1623 <= v1622);
                bool v1625 = (v1530 || v1624);
                if (v1625) {
                    v9 = 0u;
                    v1995 = v1600;
                    v1999 = v1604;
                    v2000 = v1605;
                    v2001 = v1606;
                    v2002 = v1607;
                    v2003 = v1608;
                    v2004 = v1609;
                    v2007 = v1612;
                } else {
                    v1626 = uint(v1622 + v1018);
                    uint v1627 = uint(v1626 * 20u);
                    uint v1628 = uint(v1532 + v1627);
                    constant _Buf *_b75 = _BUF(v1026);
                    v1634 = ((ulong(v1628) + 4ul <= (_b75->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b75->p + (v1628 & ~3u)), 1u, memory_order_relaxed) : 0u);
                    if (v1533) {
                        constant _Buf *_b76 = _BUF(v94);
                        _U4 v1641 = _U4{_ldc(_b76->p, _b76->meta, v1537), 0u, 0u, 0u};
                        float v1642 = as_type<float>(v1641.x);
                        v1643 = as_type<uint>(v1642);
                        uint v1644 = uint(v1537 + 4u);
                        constant _Buf *_b77 = _BUF(v94);
                        _U4 v1645 = _U4{_ldc(_b77->p, _b77->meta, v1644), 0u, 0u, 0u};
                        float v1646 = as_type<float>(v1645.x);
                        v1647 = as_type<uint>(v1646);
                        uint v1648 = uint(v1537 + 8u);
                        constant _Buf *_b78 = _BUF(v94);
                        _U4 v1649 = _U4{_ldc(_b78->p, _b78->meta, v1648), 0u, 0u, 0u};
                        float v1650 = as_type<float>(v1649.x);
                        v1651 = as_type<uint>(v1650);
                        v1656 = uint(v1647 & 16777215u);
                        bool v1658 = (v1643 == 0u);
                        if (v1658) {
                            uint v1775 = uint(v1626 << 4u);
                            uint v1777 = uint(v1775 + v963);
                            constant _Buf *_b79 = _BUF(v1026);
                            uint v1783 = ((ulong(v1777) + 4ul <= (_b79->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b79->p + (v1777 & ~3u)), v1656, memory_order_relaxed) : 0u);
                            v1788 = v1606;
                            v1789 = v1607;
                            v1790 = v1608;
                            v1791 = v1609;
                        } else {
                            v1660 = simd_sum(v1656);
                            uint v1661 = uint(v1165 & 31u);
                            uint v1662 = uint(1u << v1661);
                            uint v1663 = uint(v1662 - 1u);
                            bool v1664 = (v1165 >= 32u);
                            uint v1665 = (v1664 ? 4294967295u : v1663);
                            uint v1667 = popcount(v1665);
                            _U4 v1669 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                            uint v1670 = v1669.x;
                            uint v1673 = (v1664 ? 0u : v1670);
                            uint v1674 = (v1664 ? v1670 : 0u);
                            uint v1675 = _fbl(v1673);
                            uint v1676 = _fbl(v1674);
                            uint v1677 = uint(v1676 + 32u);
                            bool v1678 = (v1674 == 0u);
                            uint v1679 = (v1678 ? v1676 : v1677);
                            bool v1680 = (v1673 != 0u);
                            uint v1681 = (v1680 ? v1675 : v1679);
                            uint v1682 = uint(v1165 - 32u);
                            bool v1683 = (v1165 < 32u);
                            uint v1684 = (v1683 ? 0u : v1682);
                            uint v1685 = uint(v1684 & 31u);
                            uint v1686 = uint(1u << v1685);
                            uint v1687 = uint(v1686 - 1u);
                            bool v1688 = (v1684 >= 32u);
                            uint v1689 = (v1688 ? 4294967295u : v1687);
                            uint v1691 = popcount(v1689);
                            uint v1692 = uint(v1691 + v1667);
                            bool v1693 = (v1681 == v1692);
                            if (v1693) {
                                constant _Buf *_b80 = _BUF(v1032);
                                uint v1698 = ((ulong(0u) + 4ul <= (_b80->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b80->p + (0u & ~3u)), v1660, memory_order_relaxed) : 0u);
                                v1699 = v1698;
                            } else {
                                v1699 = 0u;
                            }
                            v1700 = simd_broadcast_first(v1699);
                            v1702 = uint(v1647 >> 24u);
                            v1704 = uint(v1626 + v1013);
                            v1707 = simd_prefix_exclusive_sum(v1656);
                            bool v1708 = (v1656 == 0u);
                            uint v1709 = uint(v1704 * 4u);
                            constant _Buf *_b81 = _BUF(v1044);
                            uint v1715 = ((ulong(v1709) + 4ul <= (_b81->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b81->p + (v1709 & ~3u)), v1651, memory_order_relaxed) : 0u);
                            if (v1708) {
                                v1788 = v1651;
                                v1789 = v1704;
                                v1790 = v1608;
                                v1791 = v1609;
                            } else {
                                bool v1716 = (v1063 && v1538);
                                bool v1717 = (v554 && v1716);
                                bool v1718 = (v551 && v1717);
                                bool v1719 = (v124 && v1718);
                                uint v1720 = (v1719 ? v1543 : v1059);
                                uint v1721 = uint(v1651 & v1550);
                                uint v1724 = uint(v1704 << 14u);
                                uint v1726 = uint(v1721 | v1643);
                                uint v1728 = uint(v1724 & 4278190080u);
                                v1730 = uint(v1700 + v1707);
                                v1731 = uint(v1728 | v1720);
                                v1733 = uint(v1634 << 16u);
                                uint v1735 = uint(v1704 << 22u);
                                uint v1738 = uint(v1702 << 21u);
                                v1740 = uint(v1548 | v1735);
                                v1742 = uint(v1726 | v1738);
                                v6 = 0u;
                                v1744 = 0u;
                                while (true) {
                                    uint v1750 = uint(v1744 << 6u);
                                    uint v1751 = uint(v1750 | v1733);
                                    uint v1752 = uint(v1744 + v1730);
                                    uint v1753 = uint(v1744 + 1u);
                                    bool v1754 = (v1753 == v1656);
                                    uint v1755 = uint(v1752 * 16u);
                                    uint v1756 = uint(v1755 + 12u);
                                    constant _Buf *_b82 = _BUF(v1038);
                                    _stc(_b82->p, _b82->meta, v1756, v1751);
                                    uint v1763 = uint(v1755 + 4u);
                                    constant _Buf *_b83 = _BUF(v1038);
                                    _stc(_b83->p, _b83->meta, v1763, v1740);
                                    constant _Buf *_b84 = _BUF(v1038);
                                    _stc(_b84->p, _b84->meta, v1755, v1742);
                                    uint v1769 = uint(v1755 + 8u);
                                    constant _Buf *_b85 = _BUF(v1038);
                                    _stc(_b85->p, _b85->meta, v1769, v1731);
                                    uint v1771 = uint(v6 + 1u);
                                    bool v1772 = (v1771 >= 4096u);
                                    bool v1773 = (v1754 || v1772);
                                    if (v1773) {
                                        v1788 = v1731;
                                        v1789 = v1733;
                                        v1790 = v1742;
                                        v1791 = v1740;
                                    } else {
                                        v6 = v1771;
                                        v1744 = v1753;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    } else {
                        v1788 = v1606;
                        v1789 = v1607;
                        v1790 = v1608;
                        v1791 = v1609;
                    }
                    uint v1794 = uint(v1600 * v122);
                    v1795 = uint(v1622 + 1u);
                    uint v1796 = uint(v1794 + v1634);
                    bool v1797 = (v1795 >= v1623);
                    uint v1799 = uint(v1796 << 2u);
                    v1800 = uint(v1799 + v1106);
                    constant _Buf *_b86 = _BUF(v1026);
                    _stc(_b86->p, _b86->meta, v1800, v1093);
                    if (v1797) {
                        v9 = 0u;
                        v1995 = v1600;
                        v1999 = v1634;
                        v2000 = v1800;
                        v2001 = v1788;
                        v2002 = v1789;
                        v2003 = v1790;
                        v2004 = v1791;
                        v2007 = v1612;
                    } else {
                        v1808 = uint(v1634 << 16u);
                        v7 = 0u;
                        v1809 = v1795;
                        v1814 = v1788;
                        v1815 = v1789;
                        v1816 = v1790;
                        v1817 = v1791;
                        v1819 = v1612;
                        while (true) {
                            v1820 = uint(v1809 + v1018);
                            uint v1821 = uint(v1820 * 20u);
                            uint v1822 = uint(v1532 + v1821);
                            v1823 = uint(v1820 - v1622);
                            constant _Buf *_b87 = _BUF(v1026);
                            uint v1829 = ((ulong(v1822) + 4ul <= (_b87->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b87->p + (v1822 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            bool v1830 = (v1823 >= v980);
                            if (v1830) {
                                v1983 = 1u;
                                v1984 = v1814;
                                v1985 = v1815;
                                v1986 = v1816;
                                v1987 = v1817;
                                v1989 = v1819;
                            } else {
                                uint v1831 = uint(v1823 * 12u);
                                uint v1832 = uint(v1831 + v976);
                                constant _Buf *_b88 = _BUF(v94);
                                _U4 v1839 = _U4{_ldc(_b88->p, _b88->meta, v1832), 0u, 0u, 0u};
                                float v1840 = as_type<float>(v1839.x);
                                v1841 = as_type<uint>(v1840);
                                uint v1842 = uint(v1832 + 4u);
                                constant _Buf *_b89 = _BUF(v94);
                                _U4 v1843 = _U4{_ldc(_b89->p, _b89->meta, v1842), 0u, 0u, 0u};
                                float v1844 = as_type<float>(v1843.x);
                                v1845 = as_type<uint>(v1844);
                                uint v1846 = uint(v1832 + 8u);
                                constant _Buf *_b90 = _BUF(v94);
                                _U4 v1847 = _U4{_ldc(_b90->p, _b90->meta, v1846), 0u, 0u, 0u};
                                float v1848 = as_type<float>(v1847.x);
                                v1849 = as_type<uint>(v1848);
                                v1854 = uint(v1845 & 16777215u);
                                bool v1856 = (v1841 == 0u);
                                if (v1856) {
                                    uint v1971 = uint(v1820 << 4u);
                                    uint v1973 = uint(v1971 + v963);
                                    constant _Buf *_b91 = _BUF(v1026);
                                    uint v1979 = ((ulong(v1973) + 4ul <= (_b91->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b91->p + (v1973 & ~3u)), v1854, memory_order_relaxed) : 0u);
                                    v1983 = v1854;
                                    v1984 = v1814;
                                    v1985 = v1815;
                                    v1986 = v1816;
                                    v1987 = v1817;
                                    v1989 = v1819;
                                } else {
                                    v1858 = simd_sum(v1854);
                                    uint v1859 = uint(v1165 & 31u);
                                    uint v1860 = uint(1u << v1859);
                                    uint v1861 = uint(v1860 - 1u);
                                    bool v1862 = (v1165 >= 32u);
                                    uint v1863 = (v1862 ? 4294967295u : v1861);
                                    uint v1865 = popcount(v1863);
                                    _U4 v1867 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                    uint v1868 = v1867.x;
                                    uint v1871 = (v1862 ? 0u : v1868);
                                    uint v1872 = (v1862 ? v1868 : 0u);
                                    uint v1873 = _fbl(v1871);
                                    uint v1874 = _fbl(v1872);
                                    uint v1875 = uint(v1874 + 32u);
                                    bool v1876 = (v1872 == 0u);
                                    uint v1877 = (v1876 ? v1874 : v1875);
                                    bool v1878 = (v1871 != 0u);
                                    uint v1879 = (v1878 ? v1873 : v1877);
                                    uint v1880 = uint(v1165 - 32u);
                                    bool v1881 = (v1165 < 32u);
                                    uint v1882 = (v1881 ? 0u : v1880);
                                    uint v1883 = uint(v1882 & 31u);
                                    uint v1884 = uint(1u << v1883);
                                    uint v1885 = uint(v1884 - 1u);
                                    bool v1886 = (v1882 >= 32u);
                                    uint v1887 = (v1886 ? 4294967295u : v1885);
                                    uint v1889 = popcount(v1887);
                                    uint v1890 = uint(v1889 + v1865);
                                    bool v1891 = (v1879 == v1890);
                                    if (v1891) {
                                        constant _Buf *_b92 = _BUF(v1032);
                                        uint v1896 = ((ulong(0u) + 4ul <= (_b92->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b92->p + (0u & ~3u)), v1858, memory_order_relaxed) : 0u);
                                        v1897 = v1896;
                                    } else {
                                        v1897 = 0u;
                                    }
                                    v1898 = simd_broadcast_first(v1897);
                                    v1900 = uint(v1845 >> 24u);
                                    v1902 = uint(v1820 + v1013);
                                    v1905 = simd_prefix_exclusive_sum(v1854);
                                    bool v1906 = (v1854 == 0u);
                                    uint v1907 = uint(v1902 * 4u);
                                    constant _Buf *_b93 = _BUF(v1044);
                                    uint v1913 = ((ulong(v1907) + 4ul <= (_b93->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b93->p + (v1907 & ~3u)), v1849, memory_order_relaxed) : 0u);
                                    if (v1906) {
                                        v1983 = v1905;
                                        v1984 = v1849;
                                        v1985 = v1902;
                                        v1986 = v1816;
                                        v1987 = v1817;
                                        v1989 = v1819;
                                    } else {
                                        bool v1914 = (v1063 && v1538);
                                        bool v1915 = (v554 && v1914);
                                        bool v1916 = (v551 && v1915);
                                        bool v1917 = (v124 && v1916);
                                        v1918 = (v1917 ? v1543 : v1059);
                                        uint v1919 = uint(v1849 & v1550);
                                        uint v1922 = uint(v1902 << 14u);
                                        uint v1924 = uint(v1919 | v1841);
                                        uint v1926 = uint(v1922 & 4278190080u);
                                        v1928 = uint(v1898 + v1905);
                                        v1929 = uint(v1926 | v1918);
                                        uint v1931 = uint(v1902 << 22u);
                                        uint v1934 = uint(v1900 << 21u);
                                        v1936 = uint(v1548 | v1931);
                                        v1938 = uint(v1924 | v1934);
                                        v8 = 0u;
                                        v1940 = 0u;
                                        while (true) {
                                            uint v1946 = uint(v1940 << 6u);
                                            v1947 = uint(v1946 | v1808);
                                            uint v1948 = uint(v1940 + v1928);
                                            uint v1949 = uint(v1940 + 1u);
                                            bool v1950 = (v1949 == v1854);
                                            uint v1951 = uint(v1948 * 16u);
                                            uint v1952 = uint(v1951 + 12u);
                                            constant _Buf *_b94 = _BUF(v1038);
                                            _stc(_b94->p, _b94->meta, v1952, v1947);
                                            uint v1959 = uint(v1951 + 4u);
                                            constant _Buf *_b95 = _BUF(v1038);
                                            _stc(_b95->p, _b95->meta, v1959, v1936);
                                            constant _Buf *_b96 = _BUF(v1038);
                                            _stc(_b96->p, _b96->meta, v1951, v1938);
                                            uint v1965 = uint(v1951 + 8u);
                                            constant _Buf *_b97 = _BUF(v1038);
                                            _stc(_b97->p, _b97->meta, v1965, v1929);
                                            uint v1967 = uint(v8 + 1u);
                                            bool v1968 = (v1967 >= 4096u);
                                            bool v1969 = (v1950 || v1968);
                                            if (v1969) {
                                                v1983 = v1928;
                                                v1984 = v1918;
                                                v1985 = v1938;
                                                v1986 = v1936;
                                                v1987 = v1947;
                                                v1989 = v1929;
                                            } else {
                                                v8 = v1967;
                                                v1940 = v1949;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v1990 = uint(v1809 + 1u);
                            bool v1991 = (v1990 == v1623);
                            uint v1992 = uint(v7 + 1u);
                            bool v1993 = (v1992 >= 4096u);
                            bool v1994 = (v1991 || v1993);
                            if (v1994) {
                                v9 = 0u;
                                v1995 = v1600;
                                v1999 = v1808;
                                v2000 = v1983;
                                v2001 = v1984;
                                v2002 = v1985;
                                v2003 = v1986;
                                v2004 = v1987;
                                v2007 = v1989;
                            } else {
                                v7 = v1992;
                                v1809 = v1990;
                                v1814 = v1984;
                                v1815 = v1985;
                                v1816 = v1986;
                                v1817 = v1987;
                                v1819 = v1989;
                                continue;
                            }
                            break;
                        }
                    }
                }
                while (true) {
                    v2008 = uint(v1995 + 1u);
                    bool v2009 = (v2008 == 4u);
                    if (v2009) {
                        v2061 = v1543;
                        v2062 = v1999;
                        v2063 = v2000;
                        v2064 = v2001;
                        v2065 = v2002;
                        v2066 = v2003;
                        v2067 = v2004;
                        v2070 = v2007;
                        v2071 = true;
                    } else {
                        uint v2023 = uint(int(v1995) >> 31u);
                        ulong v2025 = ulong(v1995);
                        ulong v2026 = ulong(v2023);
                        ulong v2027 = ulong(v2026 << 32ul);
                        ulong v2028 = ulong(v2025 | v2027);
                        ulong v2031 = ulong(v2028 << 2ul);
                        uint v2032 = uint(v2031);
                        uint v2037 = uint(v2032 + 20048u);
                        uint v2048 = uint(v2037 - 20048u);
                        uint v2049 = uint(v2048 >> 2u);
                        bool v2050 = (v2049 > 43u);
                        uint v2051 = (v2050 ? 43u : v2049);
                        uint v2053 = _g1[v2051];
                        bool v2054 = (v2053 == 0u);
                        uint v2055 = uint(v9 + 1u);
                        bool v2056 = (v2055 < 4096u);
                        bool v2057 = (v2054 && v2056);
                        if (v2057) {
                            v9 = v2055;
                            v1995 = v2008;
                            continue;
                        } else {
                            v1600 = v2008;
                            v1604 = v1999;
                            v1605 = v2000;
                            v1606 = v2001;
                            v1607 = v2002;
                            v1608 = v2003;
                            v1609 = v2004;
                            v1612 = v2007;
                            _jmp = 134u; break;
                        }
                    }
                    break;
                }
                if (_jmp == 134u) { _jmp = 0u; continue; }
                break;
            }
        }
    }
    bool v2072 = (v554 ? v2071 : true);
    bool v2073 = (v551 ? v2072 : true);
    bool v2074 = (v124 ? v2073 : true);
    if (v2074) {
        v5022 = v1093;
        v5023 = v2061;
        v5024 = v2062;
        v5025 = v2063;
        v5026 = v2064;
        v5027 = v2065;
        v5028 = v2066;
        v5029 = v2067;
        v5030 = v2070;
    } else {
        bool v2075 = (1u == v927);
        if (v2075) {
            uint v2076 = uint(v163 & 2u);
            bool v2078 = (v2076 == 0u);
            if (v2078) {
                constant _Buf *_b98 = _BUF(v94);
                _U4 v2085 = _U4{_ldc(_b98->p, _b98->meta, v564), 0u, 0u, 0u};
                float v2086 = as_type<float>(v2085.x);
                v2087 = as_type<uint>(v2086);
                uint v2088 = uint(v564 + 4u);
                constant _Buf *_b99 = _BUF(v94);
                _U4 v2089 = _U4{_ldc(_b99->p, _b99->meta, v2088), 0u, 0u, 0u};
                float v2090 = as_type<float>(v2089.x);
                v2091 = as_type<uint>(v2090);
                bool v2092 = (v2091 <= v2087);
                bool v2093 = (v996 == 4294967295u);
                bool v2094 = (v2092 || v2093);
                if (v2094) {
                    v3045 = v2061;
                    v3046 = v2062;
                    v3047 = v2063;
                    v3048 = v2064;
                    v3049 = v2065;
                    v3050 = v2066;
                    v3051 = v2067;
                    v3054 = v2070;
                    v3055 = true;
                } else {
                    v2095 = uint(v2087 + v1018);
                    uint v2096 = uint(v2095 * 20u);
                    v2097 = uint(v991 + 4u);
                    uint v2098 = uint(v2097 + v2096);
                    bool v2099 = (v2095 >= v980);
                    constant _Buf *_b100 = _BUF(v1026);
                    v2105 = ((ulong(v2098) + 4ul <= (_b100->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b100->p + (v2098 & ~3u)), 1u, memory_order_relaxed) : 0u);
                    if (v2099) {
                        v2285 = v2063;
                        v2286 = v2064;
                        v2287 = v2065;
                        v2288 = v2066;
                        v2289 = v2067;
                        v2291 = v2070;
                    } else {
                        uint v2106 = uint(v2095 * 12u);
                        uint v2107 = uint(v2106 + v976);
                        constant _Buf *_b101 = _BUF(v94);
                        _U4 v2114 = _U4{_ldc(_b101->p, _b101->meta, v2107), 0u, 0u, 0u};
                        float v2115 = as_type<float>(v2114.x);
                        v2116 = as_type<uint>(v2115);
                        uint v2117 = uint(v2107 + 4u);
                        constant _Buf *_b102 = _BUF(v94);
                        _U4 v2118 = _U4{_ldc(_b102->p, _b102->meta, v2117), 0u, 0u, 0u};
                        float v2119 = as_type<float>(v2118.x);
                        v2120 = as_type<uint>(v2119);
                        uint v2121 = uint(v2107 + 8u);
                        constant _Buf *_b103 = _BUF(v94);
                        _U4 v2122 = _U4{_ldc(_b103->p, _b103->meta, v2121), 0u, 0u, 0u};
                        float v2123 = as_type<float>(v2122.x);
                        v2124 = as_type<uint>(v2123);
                        v2129 = uint(v2120 & 16777215u);
                        bool v2131 = (v2116 == 0u);
                        if (v2131) {
                            uint v2272 = uint(v2095 << 4u);
                            uint v2274 = uint(v2272 + v963);
                            constant _Buf *_b104 = _BUF(v1026);
                            uint v2280 = ((ulong(v2274) + 4ul <= (_b104->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b104->p + (v2274 & ~3u)), v2129, memory_order_relaxed) : 0u);
                            v2285 = v2063;
                            v2286 = v2064;
                            v2287 = v2065;
                            v2288 = v2066;
                            v2289 = v2067;
                            v2291 = v2070;
                        } else {
                            bool v2132 = (v2071 ? false : true);
                            bool v2133 = (v554 && v2132);
                            bool v2134 = (v551 && v2133);
                            bool v2135 = (v124 && v2134);
                            v2136 = (v2135 ? v2129 : 0u);
                            v2137 = simd_sum(v2136);
                            uint v2138 = uint(v1165 & 31u);
                            uint v2139 = uint(1u << v2138);
                            uint v2140 = uint(v2139 - 1u);
                            bool v2141 = (v1165 >= 32u);
                            uint v2142 = (v2141 ? 4294967295u : v2140);
                            uint v2144 = popcount(v2142);
                            _U4 v2146 = _U4{uint(ulong(simd_ballot(v2135))), 0u, 0u, 0u};
                            uint v2147 = v2146.x;
                            uint v2150 = (v2141 ? 0u : v2147);
                            uint v2151 = (v2141 ? v2147 : 0u);
                            uint v2152 = _fbl(v2150);
                            uint v2153 = _fbl(v2151);
                            uint v2154 = uint(v2153 + 32u);
                            bool v2155 = (v2151 == 0u);
                            uint v2156 = (v2155 ? v2153 : v2154);
                            bool v2157 = (v2150 != 0u);
                            uint v2158 = (v2157 ? v2152 : v2156);
                            uint v2159 = uint(v1165 - 32u);
                            bool v2160 = (v1165 < 32u);
                            uint v2161 = (v2160 ? 0u : v2159);
                            uint v2162 = uint(v2161 & 31u);
                            uint v2163 = uint(1u << v2162);
                            uint v2164 = uint(v2163 - 1u);
                            bool v2165 = (v2161 >= 32u);
                            uint v2166 = (v2165 ? 4294967295u : v2164);
                            uint v2168 = popcount(v2166);
                            uint v2169 = uint(v2168 + v2144);
                            bool v2170 = (v2158 == v2169);
                            if (v2170) {
                                constant _Buf *_b105 = _BUF(v1032);
                                uint v2175 = ((ulong(0u) + 4ul <= (_b105->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b105->p + (0u & ~3u)), v2137, memory_order_relaxed) : 0u);
                                v2176 = v2175;
                            } else {
                                v2176 = 0u;
                            }
                            v2177 = simd_broadcast_first(v2176);
                            v2179 = uint(v2120 >> 24u);
                            v2181 = uint(v2095 + v1013);
                            v2188 = simd_prefix_exclusive_sum(v2136);
                            bool v2189 = (v2129 == 0u);
                            uint v2190 = uint(v2181 * 4u);
                            constant _Buf *_b106 = _BUF(v1044);
                            uint v2196 = ((ulong(v2190) + 4ul <= (_b106->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b106->p + (v2190 & ~3u)), v2124, memory_order_relaxed) : 0u);
                            if (v2189) {
                                v2285 = v2124;
                                v2286 = v2181;
                                v2287 = v2065;
                                v2288 = v2066;
                                v2289 = v2067;
                                v2291 = v2070;
                            } else {
                                uint v2198 = uint(v1059 << 6u);
                                uint v2199 = uint(v2198 + v972);
                                bool v2200 = (int(v968) > int(4294967295u));
                                v2201 = uint(v2177 + v2188);
                                uint v2202 = uint(v2124 & 2147483648u);
                                uint v2205 = uint(v2199 >> 4u);
                                uint v2206 = uint(v2202 | v2116);
                                uint v2209 = uint(v2179 << 21u);
                                uint v2211 = uint(v968 & 2147483647u);
                                v2213 = uint(v2206 | v2209);
                                uint v2216 = uint(v968 >> 10u);
                                bool v2219 = (v2071 ? false : v2200);
                                bool v2220 = (v554 && v2219);
                                bool v2221 = (v551 && v2220);
                                bool v2222 = (v124 && v2221);
                                v2223 = (v2222 ? v2205 : v1059);
                                uint v2224 = uint(v2216 & 2097152u);
                                v2227 = uint(v2105 << 16u);
                                uint v2228 = uint(v2224 | v2211);
                                uint v2231 = uint(v2181 << 22u);
                                uint v2234 = uint(v2181 << 14u);
                                uint v2236 = uint(v2234 & 4278190080u);
                                v2238 = uint(v2228 | v2231);
                                v2240 = uint(v2236 | v2223);
                                v10 = 0u;
                                v2241 = 0u;
                                while (true) {
                                    uint v2247 = uint(v2241 << 6u);
                                    v2248 = uint(v2247 | v2227);
                                    uint v2249 = uint(v2241 + v2201);
                                    uint v2250 = uint(v2241 + 1u);
                                    bool v2251 = (v2250 == v2129);
                                    uint v2252 = uint(v2249 * 16u);
                                    uint v2253 = uint(v2252 + 12u);
                                    constant _Buf *_b107 = _BUF(v1038);
                                    _stc(_b107->p, _b107->meta, v2253, v2248);
                                    uint v2260 = uint(v2252 + 4u);
                                    constant _Buf *_b108 = _BUF(v1038);
                                    _stc(_b108->p, _b108->meta, v2260, v2238);
                                    constant _Buf *_b109 = _BUF(v1038);
                                    _stc(_b109->p, _b109->meta, v2252, v2213);
                                    uint v2266 = uint(v2252 + 8u);
                                    constant _Buf *_b110 = _BUF(v1038);
                                    _stc(_b110->p, _b110->meta, v2266, v2240);
                                    uint v2268 = uint(v10 + 1u);
                                    bool v2269 = (v2268 >= 4096u);
                                    bool v2270 = (v2251 || v2269);
                                    if (v2270) {
                                        v2285 = v2227;
                                        v2286 = v2223;
                                        v2287 = v2213;
                                        v2288 = v2238;
                                        v2289 = v2248;
                                        v2291 = v2240;
                                    } else {
                                        v10 = v2268;
                                        v2241 = v2250;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    uint v2293 = uint(v2105 << 2u);
                    v2294 = uint(v2293 + v996);
                    v2295 = uint(v2087 + 1u);
                    bool v2296 = (v2295 >= v2091);
                    constant _Buf *_b111 = _BUF(v1026);
                    _stc(_b111->p, _b111->meta, v2294, v1093);
                    if (v2296) {
                        v3045 = v2105;
                        v3046 = v2294;
                        v3047 = v2285;
                        v3048 = v2286;
                        v3049 = v2287;
                        v3050 = v2288;
                        v3051 = v2289;
                        v3054 = v2291;
                        v3055 = true;
                    } else {
                        uint v2304 = uint(v1059 << 6u);
                        uint v2305 = uint(v2304 + v972);
                        v2306 = (int(v968) > int(4294967295u));
                        v2308 = uint(v2105 << 16u);
                        uint v2310 = uint(v968 >> 10u);
                        v2313 = uint(v2305 >> 4u);
                        uint v2314 = uint(v2310 & 2097152u);
                        uint v2316 = uint(v968 & 2147483647u);
                        v2318 = uint(v2314 | v2316);
                        v11 = 0u;
                        v2320 = v2295;
                        v2325 = v2286;
                        v2326 = v2287;
                        v2327 = v2288;
                        v2328 = v2289;
                        v2330 = v2291;
                        while (true) {
                            v2331 = uint(v2320 + v1018);
                            uint v2332 = uint(v2331 * 20u);
                            uint v2333 = uint(v2097 + v2332);
                            bool v2334 = (v2331 >= v980);
                            constant _Buf *_b112 = _BUF(v1026);
                            uint v2340 = ((ulong(v2333) + 4ul <= (_b112->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b112->p + (v2333 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            if (v2334) {
                                v2494 = 1u;
                                v2495 = v2325;
                                v2496 = v2326;
                                v2497 = v2327;
                                v2498 = v2328;
                                v2500 = v2330;
                            } else {
                                uint v2341 = uint(v2331 * 12u);
                                uint v2342 = uint(v2341 + v976);
                                constant _Buf *_b113 = _BUF(v94);
                                _U4 v2349 = _U4{_ldc(_b113->p, _b113->meta, v2342), 0u, 0u, 0u};
                                float v2350 = as_type<float>(v2349.x);
                                v2351 = as_type<uint>(v2350);
                                uint v2352 = uint(v2342 + 4u);
                                constant _Buf *_b114 = _BUF(v94);
                                _U4 v2353 = _U4{_ldc(_b114->p, _b114->meta, v2352), 0u, 0u, 0u};
                                float v2354 = as_type<float>(v2353.x);
                                v2355 = as_type<uint>(v2354);
                                uint v2356 = uint(v2342 + 8u);
                                constant _Buf *_b115 = _BUF(v94);
                                _U4 v2357 = _U4{_ldc(_b115->p, _b115->meta, v2356), 0u, 0u, 0u};
                                float v2358 = as_type<float>(v2357.x);
                                v2359 = as_type<uint>(v2358);
                                v2364 = uint(v2355 & 16777215u);
                                bool v2366 = (v2351 == 0u);
                                if (v2366) {
                                    uint v2482 = uint(v2331 << 4u);
                                    uint v2484 = uint(v2482 + v963);
                                    constant _Buf *_b116 = _BUF(v1026);
                                    uint v2490 = ((ulong(v2484) + 4ul <= (_b116->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b116->p + (v2484 & ~3u)), v2364, memory_order_relaxed) : 0u);
                                    v2494 = v2364;
                                    v2495 = v2325;
                                    v2496 = v2326;
                                    v2497 = v2327;
                                    v2498 = v2328;
                                    v2500 = v2330;
                                } else {
                                    v2368 = simd_sum(v2364);
                                    uint v2369 = uint(v1165 & 31u);
                                    uint v2370 = uint(1u << v2369);
                                    uint v2371 = uint(v2370 - 1u);
                                    bool v2372 = (v1165 >= 32u);
                                    uint v2373 = (v2372 ? 4294967295u : v2371);
                                    uint v2375 = popcount(v2373);
                                    _U4 v2377 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                    uint v2378 = v2377.x;
                                    uint v2381 = (v2372 ? 0u : v2378);
                                    uint v2382 = (v2372 ? v2378 : 0u);
                                    uint v2383 = _fbl(v2381);
                                    uint v2384 = _fbl(v2382);
                                    uint v2385 = uint(v2384 + 32u);
                                    bool v2386 = (v2382 == 0u);
                                    uint v2387 = (v2386 ? v2384 : v2385);
                                    bool v2388 = (v2381 != 0u);
                                    uint v2389 = (v2388 ? v2383 : v2387);
                                    uint v2390 = uint(v1165 - 32u);
                                    bool v2391 = (v1165 < 32u);
                                    uint v2392 = (v2391 ? 0u : v2390);
                                    uint v2393 = uint(v2392 & 31u);
                                    uint v2394 = uint(1u << v2393);
                                    uint v2395 = uint(v2394 - 1u);
                                    bool v2396 = (v2392 >= 32u);
                                    uint v2397 = (v2396 ? 4294967295u : v2395);
                                    uint v2399 = popcount(v2397);
                                    uint v2400 = uint(v2399 + v2375);
                                    bool v2401 = (v2389 == v2400);
                                    if (v2401) {
                                        constant _Buf *_b117 = _BUF(v1032);
                                        uint v2406 = ((ulong(0u) + 4ul <= (_b117->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b117->p + (0u & ~3u)), v2368, memory_order_relaxed) : 0u);
                                        v2407 = v2406;
                                    } else {
                                        v2407 = 0u;
                                    }
                                    v2408 = simd_broadcast_first(v2407);
                                    v2410 = uint(v2355 >> 24u);
                                    v2412 = uint(v2331 + v1013);
                                    v2415 = simd_prefix_exclusive_sum(v2364);
                                    bool v2416 = (v2364 == 0u);
                                    uint v2417 = uint(v2412 * 4u);
                                    constant _Buf *_b118 = _BUF(v1044);
                                    uint v2423 = ((ulong(v2417) + 4ul <= (_b118->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b118->p + (v2417 & ~3u)), v2359, memory_order_relaxed) : 0u);
                                    if (v2416) {
                                        v2494 = v2415;
                                        v2495 = v2359;
                                        v2496 = v2412;
                                        v2497 = v2327;
                                        v2498 = v2328;
                                        v2500 = v2330;
                                    } else {
                                        bool v2425 = (v2071 ? false : v2306);
                                        bool v2426 = (v554 && v2425);
                                        bool v2427 = (v551 && v2426);
                                        bool v2428 = (v124 && v2427);
                                        v2429 = (v2428 ? v2313 : v1059);
                                        uint v2430 = uint(v2359 & 2147483648u);
                                        uint v2433 = uint(v2412 << 14u);
                                        uint v2435 = uint(v2430 | v2351);
                                        uint v2437 = uint(v2433 & 4278190080u);
                                        v2439 = uint(v2408 + v2415);
                                        v2440 = uint(v2437 | v2429);
                                        uint v2442 = uint(v2412 << 22u);
                                        uint v2445 = uint(v2410 << 21u);
                                        v2447 = uint(v2318 | v2442);
                                        v2449 = uint(v2435 | v2445);
                                        v12 = 0u;
                                        v2451 = 0u;
                                        while (true) {
                                            uint v2457 = uint(v2451 << 6u);
                                            v2458 = uint(v2457 | v2308);
                                            uint v2459 = uint(v2451 + v2439);
                                            uint v2460 = uint(v2451 + 1u);
                                            bool v2461 = (v2460 == v2364);
                                            uint v2462 = uint(v2459 * 16u);
                                            uint v2463 = uint(v2462 + 12u);
                                            constant _Buf *_b119 = _BUF(v1038);
                                            _stc(_b119->p, _b119->meta, v2463, v2458);
                                            uint v2470 = uint(v2462 + 4u);
                                            constant _Buf *_b120 = _BUF(v1038);
                                            _stc(_b120->p, _b120->meta, v2470, v2447);
                                            constant _Buf *_b121 = _BUF(v1038);
                                            _stc(_b121->p, _b121->meta, v2462, v2449);
                                            uint v2476 = uint(v2462 + 8u);
                                            constant _Buf *_b122 = _BUF(v1038);
                                            _stc(_b122->p, _b122->meta, v2476, v2440);
                                            uint v2478 = uint(v12 + 1u);
                                            bool v2479 = (v2478 >= 4096u);
                                            bool v2480 = (v2461 || v2479);
                                            if (v2480) {
                                                v2494 = v2439;
                                                v2495 = v2429;
                                                v2496 = v2449;
                                                v2497 = v2447;
                                                v2498 = v2458;
                                                v2500 = v2440;
                                            } else {
                                                v12 = v2478;
                                                v2451 = v2460;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v2501 = uint(v2320 + 1u);
                            bool v2502 = (v2501 == v2091);
                            uint v2503 = uint(v11 + 1u);
                            bool v2504 = (v2503 >= 4096u);
                            bool v2505 = (v2502 || v2504);
                            if (v2505) {
                                v3045 = v2308;
                                v3046 = v2313;
                                v3047 = v2494;
                                v3048 = v2495;
                                v3049 = v2496;
                                v3050 = v2497;
                                v3051 = v2498;
                                v3054 = v2500;
                                v3055 = true;
                            } else {
                                v11 = v2503;
                                v2320 = v2501;
                                v2325 = v2495;
                                v2326 = v2496;
                                v2327 = v2497;
                                v2328 = v2498;
                                v2330 = v2500;
                                continue;
                            }
                            break;
                        }
                    }
                }
            } else {
                v2506 = (v996 == 4294967295u);
                uint v2508 = uint(v1059 << 6u);
                uint v2509 = uint(v2508 + v972);
                v2510 = uint(v991 + 4u);
                v2511 = (int(v968) > int(4294967295u));
                uint v2513 = uint(v968 >> 10u);
                v2516 = uint(v2509 >> 4u);
                uint v2517 = uint(v2513 & 2097152u);
                uint v2519 = uint(v968 & 2147483647u);
                v2521 = uint(v2517 | v2519);
                v2523 = reverse_bits(1u);
                v2573 = 0u;
                v2577 = v2062;
                v2578 = v2063;
                v2579 = v2064;
                v2580 = v2065;
                v2581 = v2066;
                v2582 = v2067;
                v2585 = v2070;
                while (true) {
                    constant _Buf *_b123 = _BUF(v94);
                    _U4 v2592 = _U4{_ldc(_b123->p, _b123->meta, v564), 0u, 0u, 0u};
                    float v2593 = as_type<float>(v2592.x);
                    uint v2594 = as_type<uint>(v2593);
                    uint v2595 = uint(v564 + 4u);
                    constant _Buf *_b124 = _BUF(v94);
                    _U4 v2596 = _U4{_ldc(_b124->p, _b124->meta, v2595), 0u, 0u, 0u};
                    float v2597 = as_type<float>(v2596.x);
                    uint v2598 = as_type<uint>(v2597);
                    v2599 = uint(v2573 * v958);
                    v2600 = uint(v2594 + v2599);
                    v2601 = uint(v2598 + v2599);
                    bool v2602 = (v2601 <= v2600);
                    bool v2603 = (v2506 || v2602);
                    if (v2603) {
                        v18 = 0u;
                        v2979 = v2573;
                        v2983 = v2577;
                        v2984 = v2578;
                        v2985 = v2579;
                        v2986 = v2580;
                        v2987 = v2581;
                        v2988 = v2582;
                        v2991 = v2585;
                    } else {
                        v2604 = uint(v2600 + v1018);
                        uint v2605 = uint(v2604 * 20u);
                        uint v2606 = uint(v2510 + v2605);
                        v2607 = uint(v2604 - v2599);
                        constant _Buf *_b125 = _BUF(v1026);
                        v2613 = ((ulong(v2606) + 4ul <= (_b125->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b125->p + (v2606 & ~3u)), 1u, memory_order_relaxed) : 0u);
                        bool v2614 = (v2607 >= v980);
                        if (v2614) {
                            v2771 = v2579;
                            v2772 = v2580;
                            v2773 = v2581;
                            v2774 = v2582;
                        } else {
                            uint v2615 = uint(v2607 * 12u);
                            uint v2616 = uint(v2615 + v976);
                            constant _Buf *_b126 = _BUF(v94);
                            _U4 v2623 = _U4{_ldc(_b126->p, _b126->meta, v2616), 0u, 0u, 0u};
                            float v2624 = as_type<float>(v2623.x);
                            v2625 = as_type<uint>(v2624);
                            uint v2626 = uint(v2616 + 4u);
                            constant _Buf *_b127 = _BUF(v94);
                            _U4 v2627 = _U4{_ldc(_b127->p, _b127->meta, v2626), 0u, 0u, 0u};
                            float v2628 = as_type<float>(v2627.x);
                            v2629 = as_type<uint>(v2628);
                            uint v2630 = uint(v2616 + 8u);
                            constant _Buf *_b128 = _BUF(v94);
                            _U4 v2631 = _U4{_ldc(_b128->p, _b128->meta, v2630), 0u, 0u, 0u};
                            float v2632 = as_type<float>(v2631.x);
                            v2633 = as_type<uint>(v2632);
                            v2638 = uint(v2629 & 16777215u);
                            bool v2640 = (v2625 == 0u);
                            if (v2640) {
                                uint v2758 = uint(v2604 << 4u);
                                uint v2760 = uint(v2758 + v963);
                                constant _Buf *_b129 = _BUF(v1026);
                                uint v2766 = ((ulong(v2760) + 4ul <= (_b129->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b129->p + (v2760 & ~3u)), v2638, memory_order_relaxed) : 0u);
                                v2771 = v2579;
                                v2772 = v2580;
                                v2773 = v2581;
                                v2774 = v2582;
                            } else {
                                v2642 = simd_sum(v2638);
                                uint v2643 = uint(v1165 & 31u);
                                uint v2644 = uint(1u << v2643);
                                uint v2645 = uint(v2644 - 1u);
                                bool v2646 = (v1165 >= 32u);
                                uint v2647 = (v2646 ? 4294967295u : v2645);
                                uint v2649 = popcount(v2647);
                                _U4 v2651 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                uint v2652 = v2651.x;
                                uint v2655 = (v2646 ? 0u : v2652);
                                uint v2656 = (v2646 ? v2652 : 0u);
                                uint v2657 = _fbl(v2655);
                                uint v2658 = _fbl(v2656);
                                uint v2659 = uint(v2658 + 32u);
                                bool v2660 = (v2656 == 0u);
                                uint v2661 = (v2660 ? v2658 : v2659);
                                bool v2662 = (v2655 != 0u);
                                uint v2663 = (v2662 ? v2657 : v2661);
                                uint v2664 = uint(v1165 - 32u);
                                bool v2665 = (v1165 < 32u);
                                uint v2666 = (v2665 ? 0u : v2664);
                                uint v2667 = uint(v2666 & 31u);
                                uint v2668 = uint(1u << v2667);
                                uint v2669 = uint(v2668 - 1u);
                                bool v2670 = (v2666 >= 32u);
                                uint v2671 = (v2670 ? 4294967295u : v2669);
                                uint v2673 = popcount(v2671);
                                uint v2674 = uint(v2673 + v2649);
                                bool v2675 = (v2663 == v2674);
                                if (v2675) {
                                    constant _Buf *_b130 = _BUF(v1032);
                                    uint v2680 = ((ulong(0u) + 4ul <= (_b130->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b130->p + (0u & ~3u)), v2642, memory_order_relaxed) : 0u);
                                    v2681 = v2680;
                                } else {
                                    v2681 = 0u;
                                }
                                v2682 = simd_broadcast_first(v2681);
                                v2684 = uint(v2629 >> 24u);
                                v2686 = uint(v2604 + v1013);
                                v2689 = simd_prefix_exclusive_sum(v2638);
                                bool v2690 = (v2638 == 0u);
                                uint v2691 = uint(v2686 * 4u);
                                constant _Buf *_b131 = _BUF(v1044);
                                uint v2697 = ((ulong(v2691) + 4ul <= (_b131->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b131->p + (v2691 & ~3u)), v2633, memory_order_relaxed) : 0u);
                                if (v2690) {
                                    v2771 = v2633;
                                    v2772 = v2686;
                                    v2773 = v2581;
                                    v2774 = v2582;
                                } else {
                                    bool v2699 = (v2071 ? false : v2511);
                                    bool v2700 = (v554 && v2699);
                                    bool v2701 = (v551 && v2700);
                                    bool v2702 = (v124 && v2701);
                                    uint v2703 = (v2702 ? v2516 : v1059);
                                    uint v2704 = uint(v2633 & v2523);
                                    uint v2707 = uint(v2686 << 14u);
                                    uint v2709 = uint(v2704 | v2625);
                                    uint v2711 = uint(v2707 & 4278190080u);
                                    v2713 = uint(v2682 + v2689);
                                    v2714 = uint(v2711 | v2703);
                                    v2716 = uint(v2613 << 16u);
                                    uint v2718 = uint(v2686 << 22u);
                                    uint v2721 = uint(v2684 << 21u);
                                    v2723 = uint(v2521 | v2718);
                                    v2725 = uint(v2709 | v2721);
                                    v15 = 0u;
                                    v2727 = 0u;
                                    while (true) {
                                        uint v2733 = uint(v2727 << 6u);
                                        uint v2734 = uint(v2733 | v2716);
                                        uint v2735 = uint(v2727 + v2713);
                                        uint v2736 = uint(v2727 + 1u);
                                        bool v2737 = (v2736 == v2638);
                                        uint v2738 = uint(v2735 * 16u);
                                        uint v2739 = uint(v2738 + 12u);
                                        constant _Buf *_b132 = _BUF(v1038);
                                        _stc(_b132->p, _b132->meta, v2739, v2734);
                                        uint v2746 = uint(v2738 + 4u);
                                        constant _Buf *_b133 = _BUF(v1038);
                                        _stc(_b133->p, _b133->meta, v2746, v2723);
                                        constant _Buf *_b134 = _BUF(v1038);
                                        _stc(_b134->p, _b134->meta, v2738, v2725);
                                        uint v2752 = uint(v2738 + 8u);
                                        constant _Buf *_b135 = _BUF(v1038);
                                        _stc(_b135->p, _b135->meta, v2752, v2714);
                                        uint v2754 = uint(v15 + 1u);
                                        bool v2755 = (v2754 >= 4096u);
                                        bool v2756 = (v2737 || v2755);
                                        if (v2756) {
                                            v2771 = v2714;
                                            v2772 = v2716;
                                            v2773 = v2725;
                                            v2774 = v2723;
                                        } else {
                                            v15 = v2754;
                                            v2727 = v2736;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v2777 = uint(v2573 * v122);
                        v2778 = uint(v2600 + 1u);
                        uint v2779 = uint(v2777 + v2613);
                        bool v2780 = (v2778 >= v2601);
                        uint v2782 = uint(v2779 << 2u);
                        v2783 = uint(v2782 + v996);
                        constant _Buf *_b136 = _BUF(v1026);
                        _stc(_b136->p, _b136->meta, v2783, v1093);
                        if (v2780) {
                            v18 = 0u;
                            v2979 = v2573;
                            v2983 = v2613;
                            v2984 = v2783;
                            v2985 = v2771;
                            v2986 = v2772;
                            v2987 = v2773;
                            v2988 = v2774;
                            v2991 = v2585;
                        } else {
                            v2791 = uint(v2613 << 16u);
                            v16 = 0u;
                            v2792 = v2778;
                            v2797 = v2771;
                            v2798 = v2772;
                            v2799 = v2773;
                            v2800 = v2774;
                            v2802 = v2585;
                            while (true) {
                                v2803 = uint(v2792 + v1018);
                                uint v2804 = uint(v2803 * 20u);
                                uint v2805 = uint(v2510 + v2804);
                                v2806 = uint(v2803 - v2599);
                                constant _Buf *_b137 = _BUF(v1026);
                                uint v2812 = ((ulong(v2805) + 4ul <= (_b137->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b137->p + (v2805 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                bool v2813 = (v2806 >= v980);
                                if (v2813) {
                                    v2967 = 1u;
                                    v2968 = v2797;
                                    v2969 = v2798;
                                    v2970 = v2799;
                                    v2971 = v2800;
                                    v2973 = v2802;
                                } else {
                                    uint v2814 = uint(v2806 * 12u);
                                    uint v2815 = uint(v2814 + v976);
                                    constant _Buf *_b138 = _BUF(v94);
                                    _U4 v2822 = _U4{_ldc(_b138->p, _b138->meta, v2815), 0u, 0u, 0u};
                                    float v2823 = as_type<float>(v2822.x);
                                    v2824 = as_type<uint>(v2823);
                                    uint v2825 = uint(v2815 + 4u);
                                    constant _Buf *_b139 = _BUF(v94);
                                    _U4 v2826 = _U4{_ldc(_b139->p, _b139->meta, v2825), 0u, 0u, 0u};
                                    float v2827 = as_type<float>(v2826.x);
                                    v2828 = as_type<uint>(v2827);
                                    uint v2829 = uint(v2815 + 8u);
                                    constant _Buf *_b140 = _BUF(v94);
                                    _U4 v2830 = _U4{_ldc(_b140->p, _b140->meta, v2829), 0u, 0u, 0u};
                                    float v2831 = as_type<float>(v2830.x);
                                    v2832 = as_type<uint>(v2831);
                                    v2837 = uint(v2828 & 16777215u);
                                    bool v2839 = (v2824 == 0u);
                                    if (v2839) {
                                        uint v2955 = uint(v2803 << 4u);
                                        uint v2957 = uint(v2955 + v963);
                                        constant _Buf *_b141 = _BUF(v1026);
                                        uint v2963 = ((ulong(v2957) + 4ul <= (_b141->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b141->p + (v2957 & ~3u)), v2837, memory_order_relaxed) : 0u);
                                        v2967 = v2837;
                                        v2968 = v2797;
                                        v2969 = v2798;
                                        v2970 = v2799;
                                        v2971 = v2800;
                                        v2973 = v2802;
                                    } else {
                                        v2841 = simd_sum(v2837);
                                        uint v2842 = uint(v1165 & 31u);
                                        uint v2843 = uint(1u << v2842);
                                        uint v2844 = uint(v2843 - 1u);
                                        bool v2845 = (v1165 >= 32u);
                                        uint v2846 = (v2845 ? 4294967295u : v2844);
                                        uint v2848 = popcount(v2846);
                                        _U4 v2850 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                        uint v2851 = v2850.x;
                                        uint v2854 = (v2845 ? 0u : v2851);
                                        uint v2855 = (v2845 ? v2851 : 0u);
                                        uint v2856 = _fbl(v2854);
                                        uint v2857 = _fbl(v2855);
                                        uint v2858 = uint(v2857 + 32u);
                                        bool v2859 = (v2855 == 0u);
                                        uint v2860 = (v2859 ? v2857 : v2858);
                                        bool v2861 = (v2854 != 0u);
                                        uint v2862 = (v2861 ? v2856 : v2860);
                                        uint v2863 = uint(v1165 - 32u);
                                        bool v2864 = (v1165 < 32u);
                                        uint v2865 = (v2864 ? 0u : v2863);
                                        uint v2866 = uint(v2865 & 31u);
                                        uint v2867 = uint(1u << v2866);
                                        uint v2868 = uint(v2867 - 1u);
                                        bool v2869 = (v2865 >= 32u);
                                        uint v2870 = (v2869 ? 4294967295u : v2868);
                                        uint v2872 = popcount(v2870);
                                        uint v2873 = uint(v2872 + v2848);
                                        bool v2874 = (v2862 == v2873);
                                        if (v2874) {
                                            constant _Buf *_b142 = _BUF(v1032);
                                            uint v2879 = ((ulong(0u) + 4ul <= (_b142->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b142->p + (0u & ~3u)), v2841, memory_order_relaxed) : 0u);
                                            v2880 = v2879;
                                        } else {
                                            v2880 = 0u;
                                        }
                                        v2881 = simd_broadcast_first(v2880);
                                        v2883 = uint(v2828 >> 24u);
                                        v2885 = uint(v2803 + v1013);
                                        v2888 = simd_prefix_exclusive_sum(v2837);
                                        bool v2889 = (v2837 == 0u);
                                        uint v2890 = uint(v2885 * 4u);
                                        constant _Buf *_b143 = _BUF(v1044);
                                        uint v2896 = ((ulong(v2890) + 4ul <= (_b143->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b143->p + (v2890 & ~3u)), v2832, memory_order_relaxed) : 0u);
                                        if (v2889) {
                                            v2967 = v2888;
                                            v2968 = v2832;
                                            v2969 = v2885;
                                            v2970 = v2799;
                                            v2971 = v2800;
                                            v2973 = v2802;
                                        } else {
                                            bool v2898 = (v2071 ? false : v2511);
                                            bool v2899 = (v554 && v2898);
                                            bool v2900 = (v551 && v2899);
                                            bool v2901 = (v124 && v2900);
                                            v2902 = (v2901 ? v2516 : v1059);
                                            uint v2903 = uint(v2832 & v2523);
                                            uint v2906 = uint(v2885 << 14u);
                                            uint v2908 = uint(v2903 | v2824);
                                            uint v2910 = uint(v2906 & 4278190080u);
                                            v2912 = uint(v2881 + v2888);
                                            v2913 = uint(v2910 | v2902);
                                            uint v2915 = uint(v2885 << 22u);
                                            uint v2918 = uint(v2883 << 21u);
                                            v2920 = uint(v2521 | v2915);
                                            v2922 = uint(v2908 | v2918);
                                            v17 = 0u;
                                            v2924 = 0u;
                                            while (true) {
                                                uint v2930 = uint(v2924 << 6u);
                                                v2931 = uint(v2930 | v2791);
                                                uint v2932 = uint(v2924 + v2912);
                                                uint v2933 = uint(v2924 + 1u);
                                                bool v2934 = (v2933 == v2837);
                                                uint v2935 = uint(v2932 * 16u);
                                                uint v2936 = uint(v2935 + 12u);
                                                constant _Buf *_b144 = _BUF(v1038);
                                                _stc(_b144->p, _b144->meta, v2936, v2931);
                                                uint v2943 = uint(v2935 + 4u);
                                                constant _Buf *_b145 = _BUF(v1038);
                                                _stc(_b145->p, _b145->meta, v2943, v2920);
                                                constant _Buf *_b146 = _BUF(v1038);
                                                _stc(_b146->p, _b146->meta, v2935, v2922);
                                                uint v2949 = uint(v2935 + 8u);
                                                constant _Buf *_b147 = _BUF(v1038);
                                                _stc(_b147->p, _b147->meta, v2949, v2913);
                                                uint v2951 = uint(v17 + 1u);
                                                bool v2952 = (v2951 >= 4096u);
                                                bool v2953 = (v2934 || v2952);
                                                if (v2953) {
                                                    v2967 = v2912;
                                                    v2968 = v2902;
                                                    v2969 = v2922;
                                                    v2970 = v2920;
                                                    v2971 = v2931;
                                                    v2973 = v2913;
                                                } else {
                                                    v17 = v2951;
                                                    v2924 = v2933;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                                uint v2974 = uint(v2792 + 1u);
                                bool v2975 = (v2974 == v2601);
                                uint v2976 = uint(v16 + 1u);
                                bool v2977 = (v2976 >= 4096u);
                                bool v2978 = (v2975 || v2977);
                                if (v2978) {
                                    v18 = 0u;
                                    v2979 = v2573;
                                    v2983 = v2791;
                                    v2984 = v2967;
                                    v2985 = v2968;
                                    v2986 = v2969;
                                    v2987 = v2970;
                                    v2988 = v2971;
                                    v2991 = v2973;
                                } else {
                                    v16 = v2976;
                                    v2792 = v2974;
                                    v2797 = v2968;
                                    v2798 = v2969;
                                    v2799 = v2970;
                                    v2800 = v2971;
                                    v2802 = v2973;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                    while (true) {
                        v2992 = uint(v2979 + 1u);
                        bool v2993 = (v2992 == 4u);
                        if (v2993) {
                            v3045 = v2516;
                            v3046 = v2983;
                            v3047 = v2984;
                            v3048 = v2985;
                            v3049 = v2986;
                            v3050 = v2987;
                            v3051 = v2988;
                            v3054 = v2991;
                            v3055 = true;
                        } else {
                            uint v3007 = uint(int(v2979) >> 31u);
                            ulong v3009 = ulong(v2979);
                            ulong v3010 = ulong(v3007);
                            ulong v3011 = ulong(v3010 << 32ul);
                            ulong v3012 = ulong(v3009 | v3011);
                            ulong v3015 = ulong(v3012 << 2ul);
                            uint v3016 = uint(v3015);
                            uint v3021 = uint(v3016 + 20048u);
                            uint v3032 = uint(v3021 - 20048u);
                            uint v3033 = uint(v3032 >> 2u);
                            bool v3034 = (v3033 > 43u);
                            uint v3035 = (v3034 ? 43u : v3033);
                            uint v3037 = _g1[v3035];
                            bool v3038 = (v3037 == 0u);
                            uint v3039 = uint(v18 + 1u);
                            bool v3040 = (v3039 < 4096u);
                            bool v3041 = (v3038 && v3040);
                            if (v3041) {
                                v18 = v3039;
                                v2979 = v2992;
                                continue;
                            } else {
                                v2573 = v2992;
                                v2577 = v2983;
                                v2578 = v2984;
                                v2579 = v2985;
                                v2580 = v2986;
                                v2581 = v2987;
                                v2582 = v2988;
                                v2585 = v2991;
                                _jmp = 246u; break;
                            }
                        }
                        break;
                    }
                    if (_jmp == 246u) { _jmp = 0u; continue; }
                    break;
                }
            }
        } else {
            v3045 = v2061;
            v3046 = v2062;
            v3047 = v2063;
            v3048 = v2064;
            v3049 = v2065;
            v3050 = v2066;
            v3051 = v2067;
            v3054 = v2070;
            v3055 = false;
        }
        if (v3055) {
            v5022 = v1093;
            v5023 = v3045;
            v5024 = v3046;
            v5025 = v3047;
            v5026 = v3048;
            v5027 = v3049;
            v5028 = v3050;
            v5029 = v3051;
            v5030 = v3054;
        } else {
            bool v3056 = (2u == v927);
            if (v3056) {
                uint v3057 = uint(v163 & 2u);
                bool v3059 = (v3057 == 0u);
                if (v3059) {
                    constant _Buf *_b148 = _BUF(v94);
                    _U4 v3066 = _U4{_ldc(_b148->p, _b148->meta, v565), 0u, 0u, 0u};
                    float v3067 = as_type<float>(v3066.x);
                    v3068 = as_type<uint>(v3067);
                    uint v3069 = uint(v565 + 4u);
                    constant _Buf *_b149 = _BUF(v94);
                    _U4 v3070 = _U4{_ldc(_b149->p, _b149->meta, v3069), 0u, 0u, 0u};
                    float v3071 = as_type<float>(v3070.x);
                    v3072 = as_type<uint>(v3071);
                    bool v3073 = (v3072 <= v3068);
                    bool v3074 = (v1000 == 4294967295u);
                    bool v3075 = (v3073 || v3074);
                    if (v3075) {
                        v4032 = v3045;
                        v4033 = v3046;
                        v4034 = v3047;
                        v4035 = v3048;
                        v4036 = v3049;
                        v4037 = v3050;
                        v4038 = v3051;
                        v4041 = v3054;
                        v4042 = true;
                    } else {
                        v3076 = uint(v3068 + v1018);
                        uint v3077 = uint(v3076 * 20u);
                        v3078 = uint(v991 + 4u);
                        uint v3079 = uint(v3078 + v3077);
                        bool v3080 = (v3076 >= v980);
                        constant _Buf *_b150 = _BUF(v1026);
                        v3086 = ((ulong(v3079) + 4ul <= (_b150->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b150->p + (v3079 & ~3u)), 1u, memory_order_relaxed) : 0u);
                        if (v3080) {
                            v3269 = v3047;
                            v3270 = v3048;
                            v3271 = v3049;
                            v3272 = v3050;
                            v3273 = v3051;
                            v3275 = v3054;
                        } else {
                            uint v3087 = uint(v3076 * 12u);
                            uint v3088 = uint(v3087 + v976);
                            constant _Buf *_b151 = _BUF(v94);
                            _U4 v3095 = _U4{_ldc(_b151->p, _b151->meta, v3088), 0u, 0u, 0u};
                            float v3096 = as_type<float>(v3095.x);
                            v3097 = as_type<uint>(v3096);
                            uint v3098 = uint(v3088 + 4u);
                            constant _Buf *_b152 = _BUF(v94);
                            _U4 v3099 = _U4{_ldc(_b152->p, _b152->meta, v3098), 0u, 0u, 0u};
                            float v3100 = as_type<float>(v3099.x);
                            v3101 = as_type<uint>(v3100);
                            uint v3102 = uint(v3088 + 8u);
                            constant _Buf *_b153 = _BUF(v94);
                            _U4 v3103 = _U4{_ldc(_b153->p, _b153->meta, v3102), 0u, 0u, 0u};
                            float v3104 = as_type<float>(v3103.x);
                            v3105 = as_type<uint>(v3104);
                            v3110 = uint(v3101 & 16777215u);
                            bool v3112 = (v3097 == 0u);
                            if (v3112) {
                                uint v3256 = uint(v3076 << 4u);
                                uint v3258 = uint(v3256 + v963);
                                constant _Buf *_b154 = _BUF(v1026);
                                uint v3264 = ((ulong(v3258) + 4ul <= (_b154->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b154->p + (v3258 & ~3u)), v3110, memory_order_relaxed) : 0u);
                                v3269 = v3047;
                                v3270 = v3048;
                                v3271 = v3049;
                                v3272 = v3050;
                                v3273 = v3051;
                                v3275 = v3054;
                            } else {
                                bool v3114 = (v2071 ? false : true);
                                bool v3115 = (v554 && v3114);
                                bool v3116 = (v551 && v3115);
                                bool v3117 = (v124 && v3116);
                                v3118 = (v3117 ? v3110 : 0u);
                                v3119 = simd_sum(v3118);
                                uint v3120 = uint(v1165 & 31u);
                                uint v3121 = uint(1u << v3120);
                                uint v3122 = uint(v3121 - 1u);
                                bool v3123 = (v1165 >= 32u);
                                uint v3124 = (v3123 ? 4294967295u : v3122);
                                uint v3126 = popcount(v3124);
                                _U4 v3128 = _U4{uint(ulong(simd_ballot(v3117))), 0u, 0u, 0u};
                                uint v3129 = v3128.x;
                                uint v3132 = (v3123 ? 0u : v3129);
                                uint v3133 = (v3123 ? v3129 : 0u);
                                uint v3134 = _fbl(v3132);
                                uint v3135 = _fbl(v3133);
                                uint v3136 = uint(v3135 + 32u);
                                bool v3137 = (v3133 == 0u);
                                uint v3138 = (v3137 ? v3135 : v3136);
                                bool v3139 = (v3132 != 0u);
                                uint v3140 = (v3139 ? v3134 : v3138);
                                uint v3141 = uint(v1165 - 32u);
                                bool v3142 = (v1165 < 32u);
                                uint v3143 = (v3142 ? 0u : v3141);
                                uint v3144 = uint(v3143 & 31u);
                                uint v3145 = uint(1u << v3144);
                                uint v3146 = uint(v3145 - 1u);
                                bool v3147 = (v3143 >= 32u);
                                uint v3148 = (v3147 ? 4294967295u : v3146);
                                uint v3150 = popcount(v3148);
                                uint v3151 = uint(v3150 + v3126);
                                bool v3152 = (v3140 == v3151);
                                if (v3152) {
                                    constant _Buf *_b155 = _BUF(v1032);
                                    uint v3157 = ((ulong(0u) + 4ul <= (_b155->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b155->p + (0u & ~3u)), v3119, memory_order_relaxed) : 0u);
                                    v3158 = v3157;
                                } else {
                                    v3158 = 0u;
                                }
                                v3159 = simd_broadcast_first(v3158);
                                v3161 = uint(v3101 >> 24u);
                                v3163 = uint(v3076 + v1013);
                                v3171 = simd_prefix_exclusive_sum(v3118);
                                bool v3172 = (v3110 == 0u);
                                uint v3173 = uint(v3163 * 4u);
                                constant _Buf *_b156 = _BUF(v1044);
                                uint v3179 = ((ulong(v3173) + 4ul <= (_b156->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b156->p + (v3173 & ~3u)), v3105, memory_order_relaxed) : 0u);
                                if (v3172) {
                                    v3269 = v3105;
                                    v3270 = v3163;
                                    v3271 = v3049;
                                    v3272 = v3050;
                                    v3273 = v3051;
                                    v3275 = v3054;
                                } else {
                                    uint v3181 = uint(v1059 << 6u);
                                    uint v3182 = uint(v3181 + v972);
                                    bool v3183 = (int(v968) > int(4294967295u));
                                    v3184 = uint(v3159 + v3171);
                                    uint v3185 = uint(v3105 & 2147483648u);
                                    uint v3188 = uint(v3182 >> 4u);
                                    uint v3189 = uint(v3185 | v3097);
                                    uint v3192 = uint(v3161 << 21u);
                                    uint v3194 = uint(v968 & 2147483647u);
                                    v3196 = uint(v3189 | v3192);
                                    uint v3199 = uint(v968 >> 10u);
                                    bool v3203 = (v2071 ? false : v3183);
                                    bool v3204 = (v554 && v3203);
                                    bool v3205 = (v551 && v3204);
                                    bool v3206 = (v124 && v3205);
                                    v3207 = (v3206 ? v3188 : v1059);
                                    uint v3208 = uint(v3199 & 2097152u);
                                    v3211 = uint(v3086 << 16u);
                                    uint v3212 = uint(v3208 | v3194);
                                    uint v3215 = uint(v3163 << 22u);
                                    uint v3218 = uint(v3163 << 14u);
                                    uint v3220 = uint(v3218 & 4278190080u);
                                    v3222 = uint(v3212 | v3215);
                                    v3224 = uint(v3220 | v3207);
                                    v19 = 0u;
                                    v3225 = 0u;
                                    while (true) {
                                        uint v3231 = uint(v3225 << 6u);
                                        v3232 = uint(v3231 | v3211);
                                        uint v3233 = uint(v3225 + v3184);
                                        uint v3234 = uint(v3225 + 1u);
                                        bool v3235 = (v3234 == v3110);
                                        uint v3236 = uint(v3233 * 16u);
                                        uint v3237 = uint(v3236 + 12u);
                                        constant _Buf *_b157 = _BUF(v1038);
                                        _stc(_b157->p, _b157->meta, v3237, v3232);
                                        uint v3244 = uint(v3236 + 4u);
                                        constant _Buf *_b158 = _BUF(v1038);
                                        _stc(_b158->p, _b158->meta, v3244, v3222);
                                        constant _Buf *_b159 = _BUF(v1038);
                                        _stc(_b159->p, _b159->meta, v3236, v3196);
                                        uint v3250 = uint(v3236 + 8u);
                                        constant _Buf *_b160 = _BUF(v1038);
                                        _stc(_b160->p, _b160->meta, v3250, v3224);
                                        uint v3252 = uint(v19 + 1u);
                                        bool v3253 = (v3252 >= 4096u);
                                        bool v3254 = (v3235 || v3253);
                                        if (v3254) {
                                            v3269 = v3211;
                                            v3270 = v3207;
                                            v3271 = v3196;
                                            v3272 = v3222;
                                            v3273 = v3232;
                                            v3275 = v3224;
                                        } else {
                                            v19 = v3252;
                                            v3225 = v3234;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v3277 = uint(v3086 << 2u);
                        v3278 = uint(v3277 + v1000);
                        v3279 = uint(v3068 + 1u);
                        bool v3280 = (v3279 >= v3072);
                        constant _Buf *_b161 = _BUF(v1026);
                        _stc(_b161->p, _b161->meta, v3278, v1093);
                        if (v3280) {
                            v4032 = v3086;
                            v4033 = v3278;
                            v4034 = v3269;
                            v4035 = v3270;
                            v4036 = v3271;
                            v4037 = v3272;
                            v4038 = v3273;
                            v4041 = v3275;
                            v4042 = true;
                        } else {
                            uint v3288 = uint(v1059 << 6u);
                            uint v3289 = uint(v3288 + v972);
                            v3290 = (int(v968) > int(4294967295u));
                            v3292 = uint(v3086 << 16u);
                            uint v3294 = uint(v968 >> 10u);
                            v3297 = uint(v3289 >> 4u);
                            uint v3298 = uint(v3294 & 2097152u);
                            uint v3300 = uint(v968 & 2147483647u);
                            v3302 = uint(v3298 | v3300);
                            v20 = 0u;
                            v3304 = v3279;
                            v3309 = v3270;
                            v3310 = v3271;
                            v3311 = v3272;
                            v3312 = v3273;
                            v3314 = v3275;
                            while (true) {
                                v3315 = uint(v3304 + v1018);
                                uint v3316 = uint(v3315 * 20u);
                                uint v3317 = uint(v3078 + v3316);
                                bool v3318 = (v3315 >= v980);
                                constant _Buf *_b162 = _BUF(v1026);
                                uint v3324 = ((ulong(v3317) + 4ul <= (_b162->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b162->p + (v3317 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                if (v3318) {
                                    v3479 = 1u;
                                    v3480 = v3309;
                                    v3481 = v3310;
                                    v3482 = v3311;
                                    v3483 = v3312;
                                    v3485 = v3314;
                                } else {
                                    uint v3325 = uint(v3315 * 12u);
                                    uint v3326 = uint(v3325 + v976);
                                    constant _Buf *_b163 = _BUF(v94);
                                    _U4 v3333 = _U4{_ldc(_b163->p, _b163->meta, v3326), 0u, 0u, 0u};
                                    float v3334 = as_type<float>(v3333.x);
                                    v3335 = as_type<uint>(v3334);
                                    uint v3336 = uint(v3326 + 4u);
                                    constant _Buf *_b164 = _BUF(v94);
                                    _U4 v3337 = _U4{_ldc(_b164->p, _b164->meta, v3336), 0u, 0u, 0u};
                                    float v3338 = as_type<float>(v3337.x);
                                    v3339 = as_type<uint>(v3338);
                                    uint v3340 = uint(v3326 + 8u);
                                    constant _Buf *_b165 = _BUF(v94);
                                    _U4 v3341 = _U4{_ldc(_b165->p, _b165->meta, v3340), 0u, 0u, 0u};
                                    float v3342 = as_type<float>(v3341.x);
                                    v3343 = as_type<uint>(v3342);
                                    v3348 = uint(v3339 & 16777215u);
                                    bool v3350 = (v3335 == 0u);
                                    if (v3350) {
                                        uint v3467 = uint(v3315 << 4u);
                                        uint v3469 = uint(v3467 + v963);
                                        constant _Buf *_b166 = _BUF(v1026);
                                        uint v3475 = ((ulong(v3469) + 4ul <= (_b166->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b166->p + (v3469 & ~3u)), v3348, memory_order_relaxed) : 0u);
                                        v3479 = v3348;
                                        v3480 = v3309;
                                        v3481 = v3310;
                                        v3482 = v3311;
                                        v3483 = v3312;
                                        v3485 = v3314;
                                    } else {
                                        v3352 = simd_sum(v3348);
                                        uint v3353 = uint(v1165 & 31u);
                                        uint v3354 = uint(1u << v3353);
                                        uint v3355 = uint(v3354 - 1u);
                                        bool v3356 = (v1165 >= 32u);
                                        uint v3357 = (v3356 ? 4294967295u : v3355);
                                        uint v3359 = popcount(v3357);
                                        _U4 v3361 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                        uint v3362 = v3361.x;
                                        uint v3365 = (v3356 ? 0u : v3362);
                                        uint v3366 = (v3356 ? v3362 : 0u);
                                        uint v3367 = _fbl(v3365);
                                        uint v3368 = _fbl(v3366);
                                        uint v3369 = uint(v3368 + 32u);
                                        bool v3370 = (v3366 == 0u);
                                        uint v3371 = (v3370 ? v3368 : v3369);
                                        bool v3372 = (v3365 != 0u);
                                        uint v3373 = (v3372 ? v3367 : v3371);
                                        uint v3374 = uint(v1165 - 32u);
                                        bool v3375 = (v1165 < 32u);
                                        uint v3376 = (v3375 ? 0u : v3374);
                                        uint v3377 = uint(v3376 & 31u);
                                        uint v3378 = uint(1u << v3377);
                                        uint v3379 = uint(v3378 - 1u);
                                        bool v3380 = (v3376 >= 32u);
                                        uint v3381 = (v3380 ? 4294967295u : v3379);
                                        uint v3383 = popcount(v3381);
                                        uint v3384 = uint(v3383 + v3359);
                                        bool v3385 = (v3373 == v3384);
                                        if (v3385) {
                                            constant _Buf *_b167 = _BUF(v1032);
                                            uint v3390 = ((ulong(0u) + 4ul <= (_b167->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b167->p + (0u & ~3u)), v3352, memory_order_relaxed) : 0u);
                                            v3391 = v3390;
                                        } else {
                                            v3391 = 0u;
                                        }
                                        v3392 = simd_broadcast_first(v3391);
                                        v3394 = uint(v3339 >> 24u);
                                        v3396 = uint(v3315 + v1013);
                                        v3399 = simd_prefix_exclusive_sum(v3348);
                                        bool v3400 = (v3348 == 0u);
                                        uint v3401 = uint(v3396 * 4u);
                                        constant _Buf *_b168 = _BUF(v1044);
                                        uint v3407 = ((ulong(v3401) + 4ul <= (_b168->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b168->p + (v3401 & ~3u)), v3343, memory_order_relaxed) : 0u);
                                        if (v3400) {
                                            v3479 = v3399;
                                            v3480 = v3343;
                                            v3481 = v3396;
                                            v3482 = v3311;
                                            v3483 = v3312;
                                            v3485 = v3314;
                                        } else {
                                            bool v3410 = (v2071 ? false : v3290);
                                            bool v3411 = (v554 && v3410);
                                            bool v3412 = (v551 && v3411);
                                            bool v3413 = (v124 && v3412);
                                            v3414 = (v3413 ? v3297 : v1059);
                                            uint v3415 = uint(v3343 & 2147483648u);
                                            uint v3418 = uint(v3396 << 14u);
                                            uint v3420 = uint(v3415 | v3335);
                                            uint v3422 = uint(v3418 & 4278190080u);
                                            v3424 = uint(v3392 + v3399);
                                            v3425 = uint(v3422 | v3414);
                                            uint v3427 = uint(v3396 << 22u);
                                            uint v3430 = uint(v3394 << 21u);
                                            v3432 = uint(v3302 | v3427);
                                            v3434 = uint(v3420 | v3430);
                                            v21 = 0u;
                                            v3436 = 0u;
                                            while (true) {
                                                uint v3442 = uint(v3436 << 6u);
                                                v3443 = uint(v3442 | v3292);
                                                uint v3444 = uint(v3436 + v3424);
                                                uint v3445 = uint(v3436 + 1u);
                                                bool v3446 = (v3445 == v3348);
                                                uint v3447 = uint(v3444 * 16u);
                                                uint v3448 = uint(v3447 + 12u);
                                                constant _Buf *_b169 = _BUF(v1038);
                                                _stc(_b169->p, _b169->meta, v3448, v3443);
                                                uint v3455 = uint(v3447 + 4u);
                                                constant _Buf *_b170 = _BUF(v1038);
                                                _stc(_b170->p, _b170->meta, v3455, v3432);
                                                constant _Buf *_b171 = _BUF(v1038);
                                                _stc(_b171->p, _b171->meta, v3447, v3434);
                                                uint v3461 = uint(v3447 + 8u);
                                                constant _Buf *_b172 = _BUF(v1038);
                                                _stc(_b172->p, _b172->meta, v3461, v3425);
                                                uint v3463 = uint(v21 + 1u);
                                                bool v3464 = (v3463 >= 4096u);
                                                bool v3465 = (v3446 || v3464);
                                                if (v3465) {
                                                    v3479 = v3424;
                                                    v3480 = v3414;
                                                    v3481 = v3434;
                                                    v3482 = v3432;
                                                    v3483 = v3443;
                                                    v3485 = v3425;
                                                } else {
                                                    v21 = v3463;
                                                    v3436 = v3445;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                                uint v3486 = uint(v3304 + 1u);
                                bool v3487 = (v3486 == v3072);
                                uint v3488 = uint(v20 + 1u);
                                bool v3489 = (v3488 >= 4096u);
                                bool v3490 = (v3487 || v3489);
                                if (v3490) {
                                    v4032 = v3292;
                                    v4033 = v3297;
                                    v4034 = v3479;
                                    v4035 = v3480;
                                    v4036 = v3481;
                                    v4037 = v3482;
                                    v4038 = v3483;
                                    v4041 = v3485;
                                    v4042 = true;
                                } else {
                                    v20 = v3488;
                                    v3304 = v3486;
                                    v3309 = v3480;
                                    v3310 = v3481;
                                    v3311 = v3482;
                                    v3312 = v3483;
                                    v3314 = v3485;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                } else {
                    v3491 = (v1000 == 4294967295u);
                    uint v3493 = uint(v1059 << 6u);
                    uint v3494 = uint(v3493 + v972);
                    v3495 = uint(v991 + 4u);
                    v3496 = (int(v968) > int(4294967295u));
                    uint v3498 = uint(v968 >> 10u);
                    v3501 = uint(v3494 >> 4u);
                    uint v3502 = uint(v3498 & 2097152u);
                    uint v3504 = uint(v968 & 2147483647u);
                    v3506 = uint(v3502 | v3504);
                    v3508 = reverse_bits(1u);
                    v3558 = 0u;
                    v3562 = v3046;
                    v3563 = v3047;
                    v3564 = v3048;
                    v3565 = v3049;
                    v3566 = v3050;
                    v3567 = v3051;
                    v3570 = v3054;
                    while (true) {
                        constant _Buf *_b173 = _BUF(v94);
                        _U4 v3577 = _U4{_ldc(_b173->p, _b173->meta, v565), 0u, 0u, 0u};
                        float v3578 = as_type<float>(v3577.x);
                        uint v3579 = as_type<uint>(v3578);
                        uint v3580 = uint(v565 + 4u);
                        constant _Buf *_b174 = _BUF(v94);
                        _U4 v3581 = _U4{_ldc(_b174->p, _b174->meta, v3580), 0u, 0u, 0u};
                        float v3582 = as_type<float>(v3581.x);
                        uint v3583 = as_type<uint>(v3582);
                        v3584 = uint(v3558 * v958);
                        v3585 = uint(v3579 + v3584);
                        v3586 = uint(v3583 + v3584);
                        bool v3587 = (v3586 <= v3585);
                        bool v3588 = (v3491 || v3587);
                        if (v3588) {
                            v27 = 0u;
                            v3966 = v3558;
                            v3970 = v3562;
                            v3971 = v3563;
                            v3972 = v3564;
                            v3973 = v3565;
                            v3974 = v3566;
                            v3975 = v3567;
                            v3978 = v3570;
                        } else {
                            v3589 = uint(v3585 + v1018);
                            uint v3590 = uint(v3589 * 20u);
                            uint v3591 = uint(v3495 + v3590);
                            v3592 = uint(v3589 - v3584);
                            constant _Buf *_b175 = _BUF(v1026);
                            v3598 = ((ulong(v3591) + 4ul <= (_b175->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b175->p + (v3591 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            bool v3599 = (v3592 >= v980);
                            if (v3599) {
                                v3757 = v3564;
                                v3758 = v3565;
                                v3759 = v3566;
                                v3760 = v3567;
                            } else {
                                uint v3600 = uint(v3592 * 12u);
                                uint v3601 = uint(v3600 + v976);
                                constant _Buf *_b176 = _BUF(v94);
                                _U4 v3608 = _U4{_ldc(_b176->p, _b176->meta, v3601), 0u, 0u, 0u};
                                float v3609 = as_type<float>(v3608.x);
                                v3610 = as_type<uint>(v3609);
                                uint v3611 = uint(v3601 + 4u);
                                constant _Buf *_b177 = _BUF(v94);
                                _U4 v3612 = _U4{_ldc(_b177->p, _b177->meta, v3611), 0u, 0u, 0u};
                                float v3613 = as_type<float>(v3612.x);
                                v3614 = as_type<uint>(v3613);
                                uint v3615 = uint(v3601 + 8u);
                                constant _Buf *_b178 = _BUF(v94);
                                _U4 v3616 = _U4{_ldc(_b178->p, _b178->meta, v3615), 0u, 0u, 0u};
                                float v3617 = as_type<float>(v3616.x);
                                v3618 = as_type<uint>(v3617);
                                v3623 = uint(v3614 & 16777215u);
                                bool v3625 = (v3610 == 0u);
                                if (v3625) {
                                    uint v3744 = uint(v3589 << 4u);
                                    uint v3746 = uint(v3744 + v963);
                                    constant _Buf *_b179 = _BUF(v1026);
                                    uint v3752 = ((ulong(v3746) + 4ul <= (_b179->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b179->p + (v3746 & ~3u)), v3623, memory_order_relaxed) : 0u);
                                    v3757 = v3564;
                                    v3758 = v3565;
                                    v3759 = v3566;
                                    v3760 = v3567;
                                } else {
                                    v3627 = simd_sum(v3623);
                                    uint v3628 = uint(v1165 & 31u);
                                    uint v3629 = uint(1u << v3628);
                                    uint v3630 = uint(v3629 - 1u);
                                    bool v3631 = (v1165 >= 32u);
                                    uint v3632 = (v3631 ? 4294967295u : v3630);
                                    uint v3634 = popcount(v3632);
                                    _U4 v3636 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                    uint v3637 = v3636.x;
                                    uint v3640 = (v3631 ? 0u : v3637);
                                    uint v3641 = (v3631 ? v3637 : 0u);
                                    uint v3642 = _fbl(v3640);
                                    uint v3643 = _fbl(v3641);
                                    uint v3644 = uint(v3643 + 32u);
                                    bool v3645 = (v3641 == 0u);
                                    uint v3646 = (v3645 ? v3643 : v3644);
                                    bool v3647 = (v3640 != 0u);
                                    uint v3648 = (v3647 ? v3642 : v3646);
                                    uint v3649 = uint(v1165 - 32u);
                                    bool v3650 = (v1165 < 32u);
                                    uint v3651 = (v3650 ? 0u : v3649);
                                    uint v3652 = uint(v3651 & 31u);
                                    uint v3653 = uint(1u << v3652);
                                    uint v3654 = uint(v3653 - 1u);
                                    bool v3655 = (v3651 >= 32u);
                                    uint v3656 = (v3655 ? 4294967295u : v3654);
                                    uint v3658 = popcount(v3656);
                                    uint v3659 = uint(v3658 + v3634);
                                    bool v3660 = (v3648 == v3659);
                                    if (v3660) {
                                        constant _Buf *_b180 = _BUF(v1032);
                                        uint v3665 = ((ulong(0u) + 4ul <= (_b180->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b180->p + (0u & ~3u)), v3627, memory_order_relaxed) : 0u);
                                        v3666 = v3665;
                                    } else {
                                        v3666 = 0u;
                                    }
                                    v3667 = simd_broadcast_first(v3666);
                                    v3669 = uint(v3614 >> 24u);
                                    v3671 = uint(v3589 + v1013);
                                    v3674 = simd_prefix_exclusive_sum(v3623);
                                    bool v3675 = (v3623 == 0u);
                                    uint v3676 = uint(v3671 * 4u);
                                    constant _Buf *_b181 = _BUF(v1044);
                                    uint v3682 = ((ulong(v3676) + 4ul <= (_b181->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b181->p + (v3676 & ~3u)), v3618, memory_order_relaxed) : 0u);
                                    if (v3675) {
                                        v3757 = v3618;
                                        v3758 = v3671;
                                        v3759 = v3566;
                                        v3760 = v3567;
                                    } else {
                                        bool v3685 = (v2071 ? false : v3496);
                                        bool v3686 = (v554 && v3685);
                                        bool v3687 = (v551 && v3686);
                                        bool v3688 = (v124 && v3687);
                                        uint v3689 = (v3688 ? v3501 : v1059);
                                        uint v3690 = uint(v3618 & v3508);
                                        uint v3693 = uint(v3671 << 14u);
                                        uint v3695 = uint(v3690 | v3610);
                                        uint v3697 = uint(v3693 & 4278190080u);
                                        v3699 = uint(v3667 + v3674);
                                        v3700 = uint(v3697 | v3689);
                                        v3702 = uint(v3598 << 16u);
                                        uint v3704 = uint(v3671 << 22u);
                                        uint v3707 = uint(v3669 << 21u);
                                        v3709 = uint(v3506 | v3704);
                                        v3711 = uint(v3695 | v3707);
                                        v24 = 0u;
                                        v3713 = 0u;
                                        while (true) {
                                            uint v3719 = uint(v3713 << 6u);
                                            uint v3720 = uint(v3719 | v3702);
                                            uint v3721 = uint(v3713 + v3699);
                                            uint v3722 = uint(v3713 + 1u);
                                            bool v3723 = (v3722 == v3623);
                                            uint v3724 = uint(v3721 * 16u);
                                            uint v3725 = uint(v3724 + 12u);
                                            constant _Buf *_b182 = _BUF(v1038);
                                            _stc(_b182->p, _b182->meta, v3725, v3720);
                                            uint v3732 = uint(v3724 + 4u);
                                            constant _Buf *_b183 = _BUF(v1038);
                                            _stc(_b183->p, _b183->meta, v3732, v3709);
                                            constant _Buf *_b184 = _BUF(v1038);
                                            _stc(_b184->p, _b184->meta, v3724, v3711);
                                            uint v3738 = uint(v3724 + 8u);
                                            constant _Buf *_b185 = _BUF(v1038);
                                            _stc(_b185->p, _b185->meta, v3738, v3700);
                                            uint v3740 = uint(v24 + 1u);
                                            bool v3741 = (v3740 >= 4096u);
                                            bool v3742 = (v3723 || v3741);
                                            if (v3742) {
                                                v3757 = v3700;
                                                v3758 = v3702;
                                                v3759 = v3711;
                                                v3760 = v3709;
                                            } else {
                                                v24 = v3740;
                                                v3713 = v3722;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v3763 = uint(v3558 * v122);
                            v3764 = uint(v3585 + 1u);
                            uint v3765 = uint(v3763 + v3598);
                            bool v3766 = (v3764 >= v3586);
                            uint v3768 = uint(v3765 << 2u);
                            v3769 = uint(v3768 + v1000);
                            constant _Buf *_b186 = _BUF(v1026);
                            _stc(_b186->p, _b186->meta, v3769, v1093);
                            if (v3766) {
                                v27 = 0u;
                                v3966 = v3558;
                                v3970 = v3598;
                                v3971 = v3769;
                                v3972 = v3757;
                                v3973 = v3758;
                                v3974 = v3759;
                                v3975 = v3760;
                                v3978 = v3570;
                            } else {
                                v3777 = uint(v3598 << 16u);
                                v25 = 0u;
                                v3778 = v3764;
                                v3783 = v3757;
                                v3784 = v3758;
                                v3785 = v3759;
                                v3786 = v3760;
                                v3788 = v3570;
                                while (true) {
                                    v3789 = uint(v3778 + v1018);
                                    uint v3790 = uint(v3789 * 20u);
                                    uint v3791 = uint(v3495 + v3790);
                                    v3792 = uint(v3789 - v3584);
                                    constant _Buf *_b187 = _BUF(v1026);
                                    uint v3798 = ((ulong(v3791) + 4ul <= (_b187->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b187->p + (v3791 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                    bool v3799 = (v3792 >= v980);
                                    if (v3799) {
                                        v3954 = 1u;
                                        v3955 = v3783;
                                        v3956 = v3784;
                                        v3957 = v3785;
                                        v3958 = v3786;
                                        v3960 = v3788;
                                    } else {
                                        uint v3800 = uint(v3792 * 12u);
                                        uint v3801 = uint(v3800 + v976);
                                        constant _Buf *_b188 = _BUF(v94);
                                        _U4 v3808 = _U4{_ldc(_b188->p, _b188->meta, v3801), 0u, 0u, 0u};
                                        float v3809 = as_type<float>(v3808.x);
                                        v3810 = as_type<uint>(v3809);
                                        uint v3811 = uint(v3801 + 4u);
                                        constant _Buf *_b189 = _BUF(v94);
                                        _U4 v3812 = _U4{_ldc(_b189->p, _b189->meta, v3811), 0u, 0u, 0u};
                                        float v3813 = as_type<float>(v3812.x);
                                        v3814 = as_type<uint>(v3813);
                                        uint v3815 = uint(v3801 + 8u);
                                        constant _Buf *_b190 = _BUF(v94);
                                        _U4 v3816 = _U4{_ldc(_b190->p, _b190->meta, v3815), 0u, 0u, 0u};
                                        float v3817 = as_type<float>(v3816.x);
                                        v3818 = as_type<uint>(v3817);
                                        v3823 = uint(v3814 & 16777215u);
                                        bool v3825 = (v3810 == 0u);
                                        if (v3825) {
                                            uint v3942 = uint(v3789 << 4u);
                                            uint v3944 = uint(v3942 + v963);
                                            constant _Buf *_b191 = _BUF(v1026);
                                            uint v3950 = ((ulong(v3944) + 4ul <= (_b191->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b191->p + (v3944 & ~3u)), v3823, memory_order_relaxed) : 0u);
                                            v3954 = v3823;
                                            v3955 = v3783;
                                            v3956 = v3784;
                                            v3957 = v3785;
                                            v3958 = v3786;
                                            v3960 = v3788;
                                        } else {
                                            v3827 = simd_sum(v3823);
                                            uint v3828 = uint(v1165 & 31u);
                                            uint v3829 = uint(1u << v3828);
                                            uint v3830 = uint(v3829 - 1u);
                                            bool v3831 = (v1165 >= 32u);
                                            uint v3832 = (v3831 ? 4294967295u : v3830);
                                            uint v3834 = popcount(v3832);
                                            _U4 v3836 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                            uint v3837 = v3836.x;
                                            uint v3840 = (v3831 ? 0u : v3837);
                                            uint v3841 = (v3831 ? v3837 : 0u);
                                            uint v3842 = _fbl(v3840);
                                            uint v3843 = _fbl(v3841);
                                            uint v3844 = uint(v3843 + 32u);
                                            bool v3845 = (v3841 == 0u);
                                            uint v3846 = (v3845 ? v3843 : v3844);
                                            bool v3847 = (v3840 != 0u);
                                            uint v3848 = (v3847 ? v3842 : v3846);
                                            uint v3849 = uint(v1165 - 32u);
                                            bool v3850 = (v1165 < 32u);
                                            uint v3851 = (v3850 ? 0u : v3849);
                                            uint v3852 = uint(v3851 & 31u);
                                            uint v3853 = uint(1u << v3852);
                                            uint v3854 = uint(v3853 - 1u);
                                            bool v3855 = (v3851 >= 32u);
                                            uint v3856 = (v3855 ? 4294967295u : v3854);
                                            uint v3858 = popcount(v3856);
                                            uint v3859 = uint(v3858 + v3834);
                                            bool v3860 = (v3848 == v3859);
                                            if (v3860) {
                                                constant _Buf *_b192 = _BUF(v1032);
                                                uint v3865 = ((ulong(0u) + 4ul <= (_b192->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b192->p + (0u & ~3u)), v3827, memory_order_relaxed) : 0u);
                                                v3866 = v3865;
                                            } else {
                                                v3866 = 0u;
                                            }
                                            v3867 = simd_broadcast_first(v3866);
                                            v3869 = uint(v3814 >> 24u);
                                            v3871 = uint(v3789 + v1013);
                                            v3874 = simd_prefix_exclusive_sum(v3823);
                                            bool v3875 = (v3823 == 0u);
                                            uint v3876 = uint(v3871 * 4u);
                                            constant _Buf *_b193 = _BUF(v1044);
                                            uint v3882 = ((ulong(v3876) + 4ul <= (_b193->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b193->p + (v3876 & ~3u)), v3818, memory_order_relaxed) : 0u);
                                            if (v3875) {
                                                v3954 = v3874;
                                                v3955 = v3818;
                                                v3956 = v3871;
                                                v3957 = v3785;
                                                v3958 = v3786;
                                                v3960 = v3788;
                                            } else {
                                                bool v3885 = (v2071 ? false : v3496);
                                                bool v3886 = (v554 && v3885);
                                                bool v3887 = (v551 && v3886);
                                                bool v3888 = (v124 && v3887);
                                                v3889 = (v3888 ? v3501 : v1059);
                                                uint v3890 = uint(v3818 & v3508);
                                                uint v3893 = uint(v3871 << 14u);
                                                uint v3895 = uint(v3890 | v3810);
                                                uint v3897 = uint(v3893 & 4278190080u);
                                                v3899 = uint(v3867 + v3874);
                                                v3900 = uint(v3897 | v3889);
                                                uint v3902 = uint(v3871 << 22u);
                                                uint v3905 = uint(v3869 << 21u);
                                                v3907 = uint(v3506 | v3902);
                                                v3909 = uint(v3895 | v3905);
                                                v26 = 0u;
                                                v3911 = 0u;
                                                while (true) {
                                                    uint v3917 = uint(v3911 << 6u);
                                                    v3918 = uint(v3917 | v3777);
                                                    uint v3919 = uint(v3911 + v3899);
                                                    uint v3920 = uint(v3911 + 1u);
                                                    bool v3921 = (v3920 == v3823);
                                                    uint v3922 = uint(v3919 * 16u);
                                                    uint v3923 = uint(v3922 + 12u);
                                                    constant _Buf *_b194 = _BUF(v1038);
                                                    _stc(_b194->p, _b194->meta, v3923, v3918);
                                                    uint v3930 = uint(v3922 + 4u);
                                                    constant _Buf *_b195 = _BUF(v1038);
                                                    _stc(_b195->p, _b195->meta, v3930, v3907);
                                                    constant _Buf *_b196 = _BUF(v1038);
                                                    _stc(_b196->p, _b196->meta, v3922, v3909);
                                                    uint v3936 = uint(v3922 + 8u);
                                                    constant _Buf *_b197 = _BUF(v1038);
                                                    _stc(_b197->p, _b197->meta, v3936, v3900);
                                                    uint v3938 = uint(v26 + 1u);
                                                    bool v3939 = (v3938 >= 4096u);
                                                    bool v3940 = (v3921 || v3939);
                                                    if (v3940) {
                                                        v3954 = v3899;
                                                        v3955 = v3889;
                                                        v3956 = v3909;
                                                        v3957 = v3907;
                                                        v3958 = v3918;
                                                        v3960 = v3900;
                                                    } else {
                                                        v26 = v3938;
                                                        v3911 = v3920;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    uint v3961 = uint(v3778 + 1u);
                                    bool v3962 = (v3961 == v3586);
                                    uint v3963 = uint(v25 + 1u);
                                    bool v3964 = (v3963 >= 4096u);
                                    bool v3965 = (v3962 || v3964);
                                    if (v3965) {
                                        v27 = 0u;
                                        v3966 = v3558;
                                        v3970 = v3777;
                                        v3971 = v3954;
                                        v3972 = v3955;
                                        v3973 = v3956;
                                        v3974 = v3957;
                                        v3975 = v3958;
                                        v3978 = v3960;
                                    } else {
                                        v25 = v3963;
                                        v3778 = v3961;
                                        v3783 = v3955;
                                        v3784 = v3956;
                                        v3785 = v3957;
                                        v3786 = v3958;
                                        v3788 = v3960;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                        while (true) {
                            v3979 = uint(v3966 + 1u);
                            bool v3980 = (v3979 == 4u);
                            if (v3980) {
                                v4032 = v3501;
                                v4033 = v3970;
                                v4034 = v3971;
                                v4035 = v3972;
                                v4036 = v3973;
                                v4037 = v3974;
                                v4038 = v3975;
                                v4041 = v3978;
                                v4042 = true;
                            } else {
                                uint v3994 = uint(int(v3966) >> 31u);
                                ulong v3996 = ulong(v3966);
                                ulong v3997 = ulong(v3994);
                                ulong v3998 = ulong(v3997 << 32ul);
                                ulong v3999 = ulong(v3996 | v3998);
                                ulong v4002 = ulong(v3999 << 2ul);
                                uint v4003 = uint(v4002);
                                uint v4008 = uint(v4003 + 20048u);
                                uint v4019 = uint(v4008 - 20048u);
                                uint v4020 = uint(v4019 >> 2u);
                                bool v4021 = (v4020 > 43u);
                                uint v4022 = (v4021 ? 43u : v4020);
                                uint v4024 = _g1[v4022];
                                bool v4025 = (v4024 == 0u);
                                uint v4026 = uint(v27 + 1u);
                                bool v4027 = (v4026 < 4096u);
                                bool v4028 = (v4025 && v4027);
                                if (v4028) {
                                    v27 = v4026;
                                    v3966 = v3979;
                                    continue;
                                } else {
                                    v3558 = v3979;
                                    v3562 = v3970;
                                    v3563 = v3971;
                                    v3564 = v3972;
                                    v3565 = v3973;
                                    v3566 = v3974;
                                    v3567 = v3975;
                                    v3570 = v3978;
                                    _jmp = 358u; break;
                                }
                            }
                            break;
                        }
                        if (_jmp == 358u) { _jmp = 0u; continue; }
                        break;
                    }
                }
            } else {
                v4032 = v3045;
                v4033 = v3046;
                v4034 = v3047;
                v4035 = v3048;
                v4036 = v3049;
                v4037 = v3050;
                v4038 = v3051;
                v4041 = v3054;
                v4042 = false;
            }
            if (v4042) {
                v5022 = v1093;
                v5023 = v4032;
                v5024 = v4033;
                v5025 = v4034;
                v5026 = v4035;
                v5027 = v4036;
                v5028 = v4037;
                v5029 = v4038;
                v5030 = v4041;
            } else {
                bool v4043 = (3u == v927);
                if (v4043) {
                    uint v4044 = uint(v163 & 2u);
                    bool v4046 = (v4044 == 0u);
                    if (v4046) {
                        constant _Buf *_b198 = _BUF(v94);
                        _U4 v4053 = _U4{_ldc(_b198->p, _b198->meta, v566), 0u, 0u, 0u};
                        float v4054 = as_type<float>(v4053.x);
                        v4055 = as_type<uint>(v4054);
                        uint v4056 = uint(v566 + 4u);
                        constant _Buf *_b199 = _BUF(v94);
                        _U4 v4057 = _U4{_ldc(_b199->p, _b199->meta, v4056), 0u, 0u, 0u};
                        float v4058 = as_type<float>(v4057.x);
                        v4059 = as_type<uint>(v4058);
                        bool v4060 = (v4059 <= v4055);
                        bool v4061 = (v1004 == 4294967295u);
                        bool v4062 = (v4060 || v4061);
                        if (v4062) {
                            v5022 = v1093;
                            v5023 = v4032;
                            v5024 = v4033;
                            v5025 = v4034;
                            v5026 = v4035;
                            v5027 = v4036;
                            v5028 = v4037;
                            v5029 = v4038;
                            v5030 = v4041;
                        } else {
                            v4063 = uint(v4055 + v1018);
                            uint v4064 = uint(v4063 * 20u);
                            v4065 = uint(v991 + 4u);
                            uint v4066 = uint(v4065 + v4064);
                            bool v4067 = (v4063 >= v980);
                            constant _Buf *_b200 = _BUF(v1026);
                            v4073 = ((ulong(v4066) + 4ul <= (_b200->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b200->p + (v4066 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            if (v4067) {
                                v4259 = v4034;
                                v4260 = v4035;
                                v4261 = v4036;
                                v4262 = v4037;
                                v4263 = v4038;
                                v4264 = v4041;
                            } else {
                                uint v4074 = uint(v4063 * 12u);
                                uint v4075 = uint(v4074 + v976);
                                constant _Buf *_b201 = _BUF(v94);
                                _U4 v4082 = _U4{_ldc(_b201->p, _b201->meta, v4075), 0u, 0u, 0u};
                                float v4083 = as_type<float>(v4082.x);
                                v4084 = as_type<uint>(v4083);
                                uint v4085 = uint(v4075 + 4u);
                                constant _Buf *_b202 = _BUF(v94);
                                _U4 v4086 = _U4{_ldc(_b202->p, _b202->meta, v4085), 0u, 0u, 0u};
                                float v4087 = as_type<float>(v4086.x);
                                v4088 = as_type<uint>(v4087);
                                uint v4089 = uint(v4075 + 8u);
                                constant _Buf *_b203 = _BUF(v94);
                                _U4 v4090 = _U4{_ldc(_b203->p, _b203->meta, v4089), 0u, 0u, 0u};
                                float v4091 = as_type<float>(v4090.x);
                                v4092 = as_type<uint>(v4091);
                                v4097 = uint(v4088 & 16777215u);
                                bool v4099 = (v4084 == 0u);
                                if (v4099) {
                                    uint v4246 = uint(v4063 << 4u);
                                    uint v4248 = uint(v4246 + v963);
                                    constant _Buf *_b204 = _BUF(v1026);
                                    uint v4254 = ((ulong(v4248) + 4ul <= (_b204->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b204->p + (v4248 & ~3u)), v4097, memory_order_relaxed) : 0u);
                                    v4259 = v4034;
                                    v4260 = v4035;
                                    v4261 = v4036;
                                    v4262 = v4037;
                                    v4263 = v4038;
                                    v4264 = v4041;
                                } else {
                                    bool v4102 = (v2071 ? false : true);
                                    bool v4103 = (v554 && v4102);
                                    bool v4104 = (v551 && v4103);
                                    bool v4105 = (v124 && v4104);
                                    v4106 = (v4105 ? v4097 : 0u);
                                    v4107 = simd_sum(v4106);
                                    uint v4108 = uint(v1165 & 31u);
                                    uint v4109 = uint(1u << v4108);
                                    uint v4110 = uint(v4109 - 1u);
                                    bool v4111 = (v1165 >= 32u);
                                    uint v4112 = (v4111 ? 4294967295u : v4110);
                                    uint v4114 = popcount(v4112);
                                    _U4 v4116 = _U4{uint(ulong(simd_ballot(v4105))), 0u, 0u, 0u};
                                    uint v4117 = v4116.x;
                                    uint v4120 = (v4111 ? 0u : v4117);
                                    uint v4121 = (v4111 ? v4117 : 0u);
                                    uint v4122 = _fbl(v4120);
                                    uint v4123 = _fbl(v4121);
                                    uint v4124 = uint(v4123 + 32u);
                                    bool v4125 = (v4121 == 0u);
                                    uint v4126 = (v4125 ? v4123 : v4124);
                                    bool v4127 = (v4120 != 0u);
                                    uint v4128 = (v4127 ? v4122 : v4126);
                                    uint v4129 = uint(v1165 - 32u);
                                    bool v4130 = (v1165 < 32u);
                                    uint v4131 = (v4130 ? 0u : v4129);
                                    uint v4132 = uint(v4131 & 31u);
                                    uint v4133 = uint(1u << v4132);
                                    uint v4134 = uint(v4133 - 1u);
                                    bool v4135 = (v4131 >= 32u);
                                    uint v4136 = (v4135 ? 4294967295u : v4134);
                                    uint v4138 = popcount(v4136);
                                    uint v4139 = uint(v4138 + v4114);
                                    bool v4140 = (v4128 == v4139);
                                    if (v4140) {
                                        constant _Buf *_b205 = _BUF(v1032);
                                        uint v4145 = ((ulong(0u) + 4ul <= (_b205->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b205->p + (0u & ~3u)), v4107, memory_order_relaxed) : 0u);
                                        v4146 = v4145;
                                    } else {
                                        v4146 = 0u;
                                    }
                                    v4147 = simd_broadcast_first(v4146);
                                    v4149 = uint(v4088 >> 24u);
                                    v4151 = uint(v4063 + v1013);
                                    v4160 = simd_prefix_exclusive_sum(v4106);
                                    bool v4161 = (v4097 == 0u);
                                    uint v4162 = uint(v4151 * 4u);
                                    constant _Buf *_b206 = _BUF(v1044);
                                    uint v4168 = ((ulong(v4162) + 4ul <= (_b206->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b206->p + (v4162 & ~3u)), v4092, memory_order_relaxed) : 0u);
                                    if (v4161) {
                                        v4259 = v4092;
                                        v4260 = v4151;
                                        v4261 = v4036;
                                        v4262 = v4037;
                                        v4263 = v4038;
                                        v4264 = v4041;
                                    } else {
                                        uint v4170 = uint(v1059 << 6u);
                                        uint v4171 = uint(v4170 + v972);
                                        bool v4172 = (int(v968) > int(4294967295u));
                                        v4173 = uint(v4147 + v4160);
                                        uint v4174 = uint(v4092 & 2147483648u);
                                        uint v4177 = uint(v4171 >> 4u);
                                        uint v4178 = uint(v4174 | v4084);
                                        uint v4181 = uint(v4149 << 21u);
                                        uint v4183 = uint(v968 & 2147483647u);
                                        v4185 = uint(v4178 | v4181);
                                        uint v4188 = uint(v968 >> 10u);
                                        bool v4193 = (v2071 ? false : v4172);
                                        bool v4194 = (v554 && v4193);
                                        bool v4195 = (v551 && v4194);
                                        bool v4196 = (v124 && v4195);
                                        v4197 = (v4196 ? v4177 : v1059);
                                        uint v4198 = uint(v4188 & 2097152u);
                                        v4201 = uint(v4073 << 16u);
                                        uint v4202 = uint(v4198 | v4183);
                                        uint v4205 = uint(v4151 << 22u);
                                        uint v4208 = uint(v4151 << 14u);
                                        uint v4210 = uint(v4208 & 4278190080u);
                                        v4212 = uint(v4202 | v4205);
                                        v4214 = uint(v4210 | v4197);
                                        v28 = 0u;
                                        v4215 = 0u;
                                        while (true) {
                                            uint v4221 = uint(v4215 << 6u);
                                            v4222 = uint(v4221 | v4201);
                                            uint v4223 = uint(v4215 + v4173);
                                            uint v4224 = uint(v4215 + 1u);
                                            bool v4225 = (v4224 == v4097);
                                            uint v4226 = uint(v4223 * 16u);
                                            uint v4227 = uint(v4226 + 12u);
                                            constant _Buf *_b207 = _BUF(v1038);
                                            _stc(_b207->p, _b207->meta, v4227, v4222);
                                            uint v4234 = uint(v4226 + 4u);
                                            constant _Buf *_b208 = _BUF(v1038);
                                            _stc(_b208->p, _b208->meta, v4234, v4212);
                                            constant _Buf *_b209 = _BUF(v1038);
                                            _stc(_b209->p, _b209->meta, v4226, v4185);
                                            uint v4240 = uint(v4226 + 8u);
                                            constant _Buf *_b210 = _BUF(v1038);
                                            _stc(_b210->p, _b210->meta, v4240, v4214);
                                            uint v4242 = uint(v28 + 1u);
                                            bool v4243 = (v4242 >= 4096u);
                                            bool v4244 = (v4225 || v4243);
                                            if (v4244) {
                                                v4259 = v4201;
                                                v4260 = v4197;
                                                v4261 = v4185;
                                                v4262 = v4212;
                                                v4263 = v4222;
                                                v4264 = v4214;
                                            } else {
                                                v28 = v4242;
                                                v4215 = v4224;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v4266 = uint(v4073 << 2u);
                            v4267 = uint(v4266 + v1004);
                            v4268 = uint(v4055 + 1u);
                            bool v4269 = (v4268 >= v4059);
                            constant _Buf *_b211 = _BUF(v1026);
                            _stc(_b211->p, _b211->meta, v4267, v1093);
                            if (v4269) {
                                v5022 = v1093;
                                v5023 = v4073;
                                v5024 = v4267;
                                v5025 = v4259;
                                v5026 = v4260;
                                v5027 = v4261;
                                v5028 = v4262;
                                v5029 = v4263;
                                v5030 = v4264;
                            } else {
                                uint v4277 = uint(v1059 << 6u);
                                v4278 = uint(v4277 + v972);
                                v4279 = (int(v968) > int(4294967295u));
                                v4281 = uint(v4073 << 16u);
                                uint v4283 = uint(v968 >> 10u);
                                v4286 = uint(v4278 >> 4u);
                                uint v4287 = uint(v4283 & 2097152u);
                                uint v4289 = uint(v968 & 2147483647u);
                                v4291 = uint(v4287 | v4289);
                                v29 = 0u;
                                v4293 = v4268;
                                v4298 = v4259;
                                v4299 = v4260;
                                v4300 = v4261;
                                v4301 = v4262;
                                v4302 = v4263;
                                while (true) {
                                    v4304 = uint(v4293 + v1018);
                                    uint v4305 = uint(v4304 * 20u);
                                    uint v4306 = uint(v4065 + v4305);
                                    bool v4307 = (v4304 >= v980);
                                    constant _Buf *_b212 = _BUF(v1026);
                                    uint v4313 = ((ulong(v4306) + 4ul <= (_b212->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b212->p + (v4306 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                    if (v4307) {
                                        v4469 = 1u;
                                        v4470 = v4298;
                                        v4471 = v4299;
                                        v4472 = v4300;
                                        v4473 = v4301;
                                        v4474 = v4302;
                                    } else {
                                        uint v4314 = uint(v4304 * 12u);
                                        uint v4315 = uint(v4314 + v976);
                                        constant _Buf *_b213 = _BUF(v94);
                                        _U4 v4322 = _U4{_ldc(_b213->p, _b213->meta, v4315), 0u, 0u, 0u};
                                        float v4323 = as_type<float>(v4322.x);
                                        v4324 = as_type<uint>(v4323);
                                        uint v4325 = uint(v4315 + 4u);
                                        constant _Buf *_b214 = _BUF(v94);
                                        _U4 v4326 = _U4{_ldc(_b214->p, _b214->meta, v4325), 0u, 0u, 0u};
                                        float v4327 = as_type<float>(v4326.x);
                                        v4328 = as_type<uint>(v4327);
                                        uint v4329 = uint(v4315 + 8u);
                                        constant _Buf *_b215 = _BUF(v94);
                                        _U4 v4330 = _U4{_ldc(_b215->p, _b215->meta, v4329), 0u, 0u, 0u};
                                        float v4331 = as_type<float>(v4330.x);
                                        v4332 = as_type<uint>(v4331);
                                        v4337 = uint(v4328 & 16777215u);
                                        bool v4339 = (v4324 == 0u);
                                        if (v4339) {
                                            uint v4457 = uint(v4304 << 4u);
                                            uint v4459 = uint(v4457 + v963);
                                            constant _Buf *_b216 = _BUF(v1026);
                                            uint v4465 = ((ulong(v4459) + 4ul <= (_b216->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b216->p + (v4459 & ~3u)), v4337, memory_order_relaxed) : 0u);
                                            v4469 = v4337;
                                            v4470 = v4298;
                                            v4471 = v4299;
                                            v4472 = v4300;
                                            v4473 = v4301;
                                            v4474 = v4302;
                                        } else {
                                            v4341 = simd_sum(v4337);
                                            uint v4342 = uint(v1165 & 31u);
                                            uint v4343 = uint(1u << v4342);
                                            uint v4344 = uint(v4343 - 1u);
                                            bool v4345 = (v1165 >= 32u);
                                            uint v4346 = (v4345 ? 4294967295u : v4344);
                                            uint v4348 = popcount(v4346);
                                            _U4 v4350 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                            uint v4351 = v4350.x;
                                            uint v4354 = (v4345 ? 0u : v4351);
                                            uint v4355 = (v4345 ? v4351 : 0u);
                                            uint v4356 = _fbl(v4354);
                                            uint v4357 = _fbl(v4355);
                                            uint v4358 = uint(v4357 + 32u);
                                            bool v4359 = (v4355 == 0u);
                                            uint v4360 = (v4359 ? v4357 : v4358);
                                            bool v4361 = (v4354 != 0u);
                                            uint v4362 = (v4361 ? v4356 : v4360);
                                            uint v4363 = uint(v1165 - 32u);
                                            bool v4364 = (v1165 < 32u);
                                            uint v4365 = (v4364 ? 0u : v4363);
                                            uint v4366 = uint(v4365 & 31u);
                                            uint v4367 = uint(1u << v4366);
                                            uint v4368 = uint(v4367 - 1u);
                                            bool v4369 = (v4365 >= 32u);
                                            uint v4370 = (v4369 ? 4294967295u : v4368);
                                            uint v4372 = popcount(v4370);
                                            uint v4373 = uint(v4372 + v4348);
                                            bool v4374 = (v4362 == v4373);
                                            if (v4374) {
                                                constant _Buf *_b217 = _BUF(v1032);
                                                uint v4379 = ((ulong(0u) + 4ul <= (_b217->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b217->p + (0u & ~3u)), v4341, memory_order_relaxed) : 0u);
                                                v4380 = v4379;
                                            } else {
                                                v4380 = 0u;
                                            }
                                            v4381 = simd_broadcast_first(v4380);
                                            v4383 = uint(v4328 >> 24u);
                                            v4385 = uint(v4304 + v1013);
                                            v4388 = simd_prefix_exclusive_sum(v4337);
                                            bool v4389 = (v4337 == 0u);
                                            uint v4390 = uint(v4385 * 4u);
                                            constant _Buf *_b218 = _BUF(v1044);
                                            uint v4396 = ((ulong(v4390) + 4ul <= (_b218->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b218->p + (v4390 & ~3u)), v4332, memory_order_relaxed) : 0u);
                                            if (v4389) {
                                                v4469 = v4388;
                                                v4470 = v4332;
                                                v4471 = v4385;
                                                v4472 = v4300;
                                                v4473 = v4301;
                                                v4474 = v4302;
                                            } else {
                                                bool v4400 = (v2071 ? false : v4279);
                                                bool v4401 = (v554 && v4400);
                                                bool v4402 = (v551 && v4401);
                                                bool v4403 = (v124 && v4402);
                                                v4404 = (v4403 ? v4286 : v1059);
                                                uint v4405 = uint(v4332 & 2147483648u);
                                                uint v4408 = uint(v4385 << 14u);
                                                uint v4410 = uint(v4405 | v4324);
                                                uint v4412 = uint(v4408 & 4278190080u);
                                                v4414 = uint(v4381 + v4388);
                                                v4415 = uint(v4412 | v4404);
                                                uint v4417 = uint(v4385 << 22u);
                                                uint v4420 = uint(v4383 << 21u);
                                                v4422 = uint(v4291 | v4417);
                                                v4424 = uint(v4410 | v4420);
                                                v30 = 0u;
                                                v4426 = 0u;
                                                while (true) {
                                                    uint v4432 = uint(v4426 << 6u);
                                                    v4433 = uint(v4432 | v4281);
                                                    v4434 = uint(v4426 + v4414);
                                                    uint v4435 = uint(v4426 + 1u);
                                                    bool v4436 = (v4435 == v4337);
                                                    uint v4437 = uint(v4434 * 16u);
                                                    uint v4438 = uint(v4437 + 12u);
                                                    constant _Buf *_b219 = _BUF(v1038);
                                                    _stc(_b219->p, _b219->meta, v4438, v4433);
                                                    uint v4445 = uint(v4437 + 4u);
                                                    constant _Buf *_b220 = _BUF(v1038);
                                                    _stc(_b220->p, _b220->meta, v4445, v4422);
                                                    constant _Buf *_b221 = _BUF(v1038);
                                                    _stc(_b221->p, _b221->meta, v4437, v4424);
                                                    uint v4451 = uint(v4437 + 8u);
                                                    constant _Buf *_b222 = _BUF(v1038);
                                                    _stc(_b222->p, _b222->meta, v4451, v4415);
                                                    uint v4453 = uint(v30 + 1u);
                                                    bool v4454 = (v4453 >= 4096u);
                                                    bool v4455 = (v4436 || v4454);
                                                    if (v4455) {
                                                        v4469 = v4414;
                                                        v4470 = v4404;
                                                        v4471 = v4424;
                                                        v4472 = v4422;
                                                        v4473 = v4433;
                                                        v4474 = v4434;
                                                    } else {
                                                        v30 = v4453;
                                                        v4426 = v4435;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    uint v4476 = uint(v4293 + 1u);
                                    bool v4477 = (v4476 == v4059);
                                    uint v4478 = uint(v29 + 1u);
                                    bool v4479 = (v4478 >= 4096u);
                                    bool v4480 = (v4477 || v4479);
                                    if (v4480) {
                                        v5022 = v4278;
                                        v5023 = v4281;
                                        v5024 = v4469;
                                        v5025 = v4470;
                                        v5026 = v4471;
                                        v5027 = v4472;
                                        v5028 = v4473;
                                        v5029 = v4474;
                                        v5030 = v4286;
                                    } else {
                                        v29 = v4478;
                                        v4293 = v4476;
                                        v4298 = v4470;
                                        v4299 = v4471;
                                        v4300 = v4472;
                                        v4301 = v4473;
                                        v4302 = v4474;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    } else {
                        v4481 = (v1004 == 4294967295u);
                        uint v4483 = uint(v1059 << 6u);
                        uint v4484 = uint(v4483 + v972);
                        v4485 = uint(v991 + 4u);
                        v4486 = (int(v968) > int(4294967295u));
                        uint v4488 = uint(v968 >> 10u);
                        v4491 = uint(v4484 >> 4u);
                        uint v4492 = uint(v4488 & 2097152u);
                        uint v4494 = uint(v968 & 2147483647u);
                        v4496 = uint(v4492 | v4494);
                        v4498 = reverse_bits(1u);
                        v4548 = 0u;
                        v4552 = v4033;
                        v4553 = v4034;
                        v4554 = v4035;
                        v4555 = v4036;
                        v4556 = v4037;
                        v4557 = v4038;
                        v4560 = v4041;
                        while (true) {
                            constant _Buf *_b223 = _BUF(v94);
                            _U4 v4567 = _U4{_ldc(_b223->p, _b223->meta, v566), 0u, 0u, 0u};
                            float v4568 = as_type<float>(v4567.x);
                            uint v4569 = as_type<uint>(v4568);
                            uint v4570 = uint(v566 + 4u);
                            constant _Buf *_b224 = _BUF(v94);
                            _U4 v4571 = _U4{_ldc(_b224->p, _b224->meta, v4570), 0u, 0u, 0u};
                            float v4572 = as_type<float>(v4571.x);
                            uint v4573 = as_type<uint>(v4572);
                            v4574 = uint(v4548 * v958);
                            v4575 = uint(v4569 + v4574);
                            v4576 = uint(v4573 + v4574);
                            bool v4577 = (v4576 <= v4575);
                            bool v4578 = (v4481 || v4577);
                            if (v4578) {
                                v36 = 0u;
                                v4958 = v4548;
                                v4962 = v4552;
                                v4963 = v4553;
                                v4964 = v4554;
                                v4965 = v4555;
                                v4966 = v4556;
                                v4967 = v4557;
                                v4970 = v4560;
                            } else {
                                v4579 = uint(v4575 + v1018);
                                uint v4580 = uint(v4579 * 20u);
                                uint v4581 = uint(v4485 + v4580);
                                v4582 = uint(v4579 - v4574);
                                constant _Buf *_b225 = _BUF(v1026);
                                v4588 = ((ulong(v4581) + 4ul <= (_b225->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b225->p + (v4581 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                bool v4589 = (v4582 >= v980);
                                if (v4589) {
                                    v4748 = v4554;
                                    v4749 = v4555;
                                    v4750 = v4556;
                                    v4751 = v4557;
                                } else {
                                    uint v4590 = uint(v4582 * 12u);
                                    uint v4591 = uint(v4590 + v976);
                                    constant _Buf *_b226 = _BUF(v94);
                                    _U4 v4598 = _U4{_ldc(_b226->p, _b226->meta, v4591), 0u, 0u, 0u};
                                    float v4599 = as_type<float>(v4598.x);
                                    v4600 = as_type<uint>(v4599);
                                    uint v4601 = uint(v4591 + 4u);
                                    constant _Buf *_b227 = _BUF(v94);
                                    _U4 v4602 = _U4{_ldc(_b227->p, _b227->meta, v4601), 0u, 0u, 0u};
                                    float v4603 = as_type<float>(v4602.x);
                                    v4604 = as_type<uint>(v4603);
                                    uint v4605 = uint(v4591 + 8u);
                                    constant _Buf *_b228 = _BUF(v94);
                                    _U4 v4606 = _U4{_ldc(_b228->p, _b228->meta, v4605), 0u, 0u, 0u};
                                    float v4607 = as_type<float>(v4606.x);
                                    v4608 = as_type<uint>(v4607);
                                    v4613 = uint(v4604 & 16777215u);
                                    bool v4615 = (v4600 == 0u);
                                    if (v4615) {
                                        uint v4735 = uint(v4579 << 4u);
                                        uint v4737 = uint(v4735 + v963);
                                        constant _Buf *_b229 = _BUF(v1026);
                                        uint v4743 = ((ulong(v4737) + 4ul <= (_b229->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b229->p + (v4737 & ~3u)), v4613, memory_order_relaxed) : 0u);
                                        v4748 = v4554;
                                        v4749 = v4555;
                                        v4750 = v4556;
                                        v4751 = v4557;
                                    } else {
                                        v4617 = simd_sum(v4613);
                                        uint v4618 = uint(v1165 & 31u);
                                        uint v4619 = uint(1u << v4618);
                                        uint v4620 = uint(v4619 - 1u);
                                        bool v4621 = (v1165 >= 32u);
                                        uint v4622 = (v4621 ? 4294967295u : v4620);
                                        uint v4624 = popcount(v4622);
                                        _U4 v4626 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                        uint v4627 = v4626.x;
                                        uint v4630 = (v4621 ? 0u : v4627);
                                        uint v4631 = (v4621 ? v4627 : 0u);
                                        uint v4632 = _fbl(v4630);
                                        uint v4633 = _fbl(v4631);
                                        uint v4634 = uint(v4633 + 32u);
                                        bool v4635 = (v4631 == 0u);
                                        uint v4636 = (v4635 ? v4633 : v4634);
                                        bool v4637 = (v4630 != 0u);
                                        uint v4638 = (v4637 ? v4632 : v4636);
                                        uint v4639 = uint(v1165 - 32u);
                                        bool v4640 = (v1165 < 32u);
                                        uint v4641 = (v4640 ? 0u : v4639);
                                        uint v4642 = uint(v4641 & 31u);
                                        uint v4643 = uint(1u << v4642);
                                        uint v4644 = uint(v4643 - 1u);
                                        bool v4645 = (v4641 >= 32u);
                                        uint v4646 = (v4645 ? 4294967295u : v4644);
                                        uint v4648 = popcount(v4646);
                                        uint v4649 = uint(v4648 + v4624);
                                        bool v4650 = (v4638 == v4649);
                                        if (v4650) {
                                            constant _Buf *_b230 = _BUF(v1032);
                                            uint v4655 = ((ulong(0u) + 4ul <= (_b230->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b230->p + (0u & ~3u)), v4617, memory_order_relaxed) : 0u);
                                            v4656 = v4655;
                                        } else {
                                            v4656 = 0u;
                                        }
                                        v4657 = simd_broadcast_first(v4656);
                                        v4659 = uint(v4604 >> 24u);
                                        v4661 = uint(v4579 + v1013);
                                        v4664 = simd_prefix_exclusive_sum(v4613);
                                        bool v4665 = (v4613 == 0u);
                                        uint v4666 = uint(v4661 * 4u);
                                        constant _Buf *_b231 = _BUF(v1044);
                                        uint v4672 = ((ulong(v4666) + 4ul <= (_b231->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b231->p + (v4666 & ~3u)), v4608, memory_order_relaxed) : 0u);
                                        if (v4665) {
                                            v4748 = v4608;
                                            v4749 = v4661;
                                            v4750 = v4556;
                                            v4751 = v4557;
                                        } else {
                                            bool v4676 = (v2071 ? false : v4486);
                                            bool v4677 = (v554 && v4676);
                                            bool v4678 = (v551 && v4677);
                                            bool v4679 = (v124 && v4678);
                                            uint v4680 = (v4679 ? v4491 : v1059);
                                            uint v4681 = uint(v4608 & v4498);
                                            uint v4684 = uint(v4661 << 14u);
                                            uint v4686 = uint(v4681 | v4600);
                                            uint v4688 = uint(v4684 & 4278190080u);
                                            v4690 = uint(v4657 + v4664);
                                            v4691 = uint(v4688 | v4680);
                                            v4693 = uint(v4588 << 16u);
                                            uint v4695 = uint(v4661 << 22u);
                                            uint v4698 = uint(v4659 << 21u);
                                            v4700 = uint(v4496 | v4695);
                                            v4702 = uint(v4686 | v4698);
                                            v33 = 0u;
                                            v4704 = 0u;
                                            while (true) {
                                                uint v4710 = uint(v4704 << 6u);
                                                uint v4711 = uint(v4710 | v4693);
                                                uint v4712 = uint(v4704 + v4690);
                                                uint v4713 = uint(v4704 + 1u);
                                                bool v4714 = (v4713 == v4613);
                                                uint v4715 = uint(v4712 * 16u);
                                                uint v4716 = uint(v4715 + 12u);
                                                constant _Buf *_b232 = _BUF(v1038);
                                                _stc(_b232->p, _b232->meta, v4716, v4711);
                                                uint v4723 = uint(v4715 + 4u);
                                                constant _Buf *_b233 = _BUF(v1038);
                                                _stc(_b233->p, _b233->meta, v4723, v4700);
                                                constant _Buf *_b234 = _BUF(v1038);
                                                _stc(_b234->p, _b234->meta, v4715, v4702);
                                                uint v4729 = uint(v4715 + 8u);
                                                constant _Buf *_b235 = _BUF(v1038);
                                                _stc(_b235->p, _b235->meta, v4729, v4691);
                                                uint v4731 = uint(v33 + 1u);
                                                bool v4732 = (v4731 >= 4096u);
                                                bool v4733 = (v4714 || v4732);
                                                if (v4733) {
                                                    v4748 = v4691;
                                                    v4749 = v4693;
                                                    v4750 = v4702;
                                                    v4751 = v4700;
                                                } else {
                                                    v33 = v4731;
                                                    v4704 = v4713;
                                                    continue;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                                uint v4754 = uint(v4548 * v122);
                                v4755 = uint(v4575 + 1u);
                                uint v4756 = uint(v4754 + v4588);
                                bool v4757 = (v4755 >= v4576);
                                uint v4759 = uint(v4756 << 2u);
                                v4760 = uint(v4759 + v1004);
                                constant _Buf *_b236 = _BUF(v1026);
                                _stc(_b236->p, _b236->meta, v4760, v1093);
                                if (v4757) {
                                    v36 = 0u;
                                    v4958 = v4548;
                                    v4962 = v4588;
                                    v4963 = v4760;
                                    v4964 = v4748;
                                    v4965 = v4749;
                                    v4966 = v4750;
                                    v4967 = v4751;
                                    v4970 = v4560;
                                } else {
                                    v4768 = uint(v4588 << 16u);
                                    v34 = 0u;
                                    v4769 = v4755;
                                    v4774 = v4748;
                                    v4775 = v4749;
                                    v4776 = v4750;
                                    v4777 = v4751;
                                    v4779 = v4560;
                                    while (true) {
                                        v4780 = uint(v4769 + v1018);
                                        uint v4781 = uint(v4780 * 20u);
                                        uint v4782 = uint(v4485 + v4781);
                                        v4783 = uint(v4780 - v4574);
                                        constant _Buf *_b237 = _BUF(v1026);
                                        uint v4789 = ((ulong(v4782) + 4ul <= (_b237->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b237->p + (v4782 & ~3u)), 1u, memory_order_relaxed) : 0u);
                                        bool v4790 = (v4783 >= v980);
                                        if (v4790) {
                                            v4946 = 1u;
                                            v4947 = v4774;
                                            v4948 = v4775;
                                            v4949 = v4776;
                                            v4950 = v4777;
                                            v4952 = v4779;
                                        } else {
                                            uint v4791 = uint(v4783 * 12u);
                                            uint v4792 = uint(v4791 + v976);
                                            constant _Buf *_b238 = _BUF(v94);
                                            _U4 v4799 = _U4{_ldc(_b238->p, _b238->meta, v4792), 0u, 0u, 0u};
                                            float v4800 = as_type<float>(v4799.x);
                                            v4801 = as_type<uint>(v4800);
                                            uint v4802 = uint(v4792 + 4u);
                                            constant _Buf *_b239 = _BUF(v94);
                                            _U4 v4803 = _U4{_ldc(_b239->p, _b239->meta, v4802), 0u, 0u, 0u};
                                            float v4804 = as_type<float>(v4803.x);
                                            v4805 = as_type<uint>(v4804);
                                            uint v4806 = uint(v4792 + 8u);
                                            constant _Buf *_b240 = _BUF(v94);
                                            _U4 v4807 = _U4{_ldc(_b240->p, _b240->meta, v4806), 0u, 0u, 0u};
                                            float v4808 = as_type<float>(v4807.x);
                                            v4809 = as_type<uint>(v4808);
                                            v4814 = uint(v4805 & 16777215u);
                                            bool v4816 = (v4801 == 0u);
                                            if (v4816) {
                                                uint v4934 = uint(v4780 << 4u);
                                                uint v4936 = uint(v4934 + v963);
                                                constant _Buf *_b241 = _BUF(v1026);
                                                uint v4942 = ((ulong(v4936) + 4ul <= (_b241->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b241->p + (v4936 & ~3u)), v4814, memory_order_relaxed) : 0u);
                                                v4946 = v4814;
                                                v4947 = v4774;
                                                v4948 = v4775;
                                                v4949 = v4776;
                                                v4950 = v4777;
                                                v4952 = v4779;
                                            } else {
                                                v4818 = simd_sum(v4814);
                                                uint v4819 = uint(v1165 & 31u);
                                                uint v4820 = uint(1u << v4819);
                                                uint v4821 = uint(v4820 - 1u);
                                                bool v4822 = (v1165 >= 32u);
                                                uint v4823 = (v4822 ? 4294967295u : v4821);
                                                uint v4825 = popcount(v4823);
                                                _U4 v4827 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                                uint v4828 = v4827.x;
                                                uint v4831 = (v4822 ? 0u : v4828);
                                                uint v4832 = (v4822 ? v4828 : 0u);
                                                uint v4833 = _fbl(v4831);
                                                uint v4834 = _fbl(v4832);
                                                uint v4835 = uint(v4834 + 32u);
                                                bool v4836 = (v4832 == 0u);
                                                uint v4837 = (v4836 ? v4834 : v4835);
                                                bool v4838 = (v4831 != 0u);
                                                uint v4839 = (v4838 ? v4833 : v4837);
                                                uint v4840 = uint(v1165 - 32u);
                                                bool v4841 = (v1165 < 32u);
                                                uint v4842 = (v4841 ? 0u : v4840);
                                                uint v4843 = uint(v4842 & 31u);
                                                uint v4844 = uint(1u << v4843);
                                                uint v4845 = uint(v4844 - 1u);
                                                bool v4846 = (v4842 >= 32u);
                                                uint v4847 = (v4846 ? 4294967295u : v4845);
                                                uint v4849 = popcount(v4847);
                                                uint v4850 = uint(v4849 + v4825);
                                                bool v4851 = (v4839 == v4850);
                                                if (v4851) {
                                                    constant _Buf *_b242 = _BUF(v1032);
                                                    uint v4856 = ((ulong(0u) + 4ul <= (_b242->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b242->p + (0u & ~3u)), v4818, memory_order_relaxed) : 0u);
                                                    v4857 = v4856;
                                                } else {
                                                    v4857 = 0u;
                                                }
                                                v4858 = simd_broadcast_first(v4857);
                                                v4860 = uint(v4805 >> 24u);
                                                v4862 = uint(v4780 + v1013);
                                                v4865 = simd_prefix_exclusive_sum(v4814);
                                                bool v4866 = (v4814 == 0u);
                                                uint v4867 = uint(v4862 * 4u);
                                                constant _Buf *_b243 = _BUF(v1044);
                                                uint v4873 = ((ulong(v4867) + 4ul <= (_b243->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b243->p + (v4867 & ~3u)), v4809, memory_order_relaxed) : 0u);
                                                if (v4866) {
                                                    v4946 = v4865;
                                                    v4947 = v4809;
                                                    v4948 = v4862;
                                                    v4949 = v4776;
                                                    v4950 = v4777;
                                                    v4952 = v4779;
                                                } else {
                                                    bool v4877 = (v2071 ? false : v4486);
                                                    bool v4878 = (v554 && v4877);
                                                    bool v4879 = (v551 && v4878);
                                                    bool v4880 = (v124 && v4879);
                                                    v4881 = (v4880 ? v4491 : v1059);
                                                    uint v4882 = uint(v4809 & v4498);
                                                    uint v4885 = uint(v4862 << 14u);
                                                    uint v4887 = uint(v4882 | v4801);
                                                    uint v4889 = uint(v4885 & 4278190080u);
                                                    v4891 = uint(v4858 + v4865);
                                                    v4892 = uint(v4889 | v4881);
                                                    uint v4894 = uint(v4862 << 22u);
                                                    uint v4897 = uint(v4860 << 21u);
                                                    v4899 = uint(v4496 | v4894);
                                                    v4901 = uint(v4887 | v4897);
                                                    v35 = 0u;
                                                    v4903 = 0u;
                                                    while (true) {
                                                        uint v4909 = uint(v4903 << 6u);
                                                        v4910 = uint(v4909 | v4768);
                                                        uint v4911 = uint(v4903 + v4891);
                                                        uint v4912 = uint(v4903 + 1u);
                                                        bool v4913 = (v4912 == v4814);
                                                        uint v4914 = uint(v4911 * 16u);
                                                        uint v4915 = uint(v4914 + 12u);
                                                        constant _Buf *_b244 = _BUF(v1038);
                                                        _stc(_b244->p, _b244->meta, v4915, v4910);
                                                        uint v4922 = uint(v4914 + 4u);
                                                        constant _Buf *_b245 = _BUF(v1038);
                                                        _stc(_b245->p, _b245->meta, v4922, v4899);
                                                        constant _Buf *_b246 = _BUF(v1038);
                                                        _stc(_b246->p, _b246->meta, v4914, v4901);
                                                        uint v4928 = uint(v4914 + 8u);
                                                        constant _Buf *_b247 = _BUF(v1038);
                                                        _stc(_b247->p, _b247->meta, v4928, v4892);
                                                        uint v4930 = uint(v35 + 1u);
                                                        bool v4931 = (v4930 >= 4096u);
                                                        bool v4932 = (v4913 || v4931);
                                                        if (v4932) {
                                                            v4946 = v4891;
                                                            v4947 = v4881;
                                                            v4948 = v4901;
                                                            v4949 = v4899;
                                                            v4950 = v4910;
                                                            v4952 = v4892;
                                                        } else {
                                                            v35 = v4930;
                                                            v4903 = v4912;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        uint v4953 = uint(v4769 + 1u);
                                        bool v4954 = (v4953 == v4576);
                                        uint v4955 = uint(v34 + 1u);
                                        bool v4956 = (v4955 >= 4096u);
                                        bool v4957 = (v4954 || v4956);
                                        if (v4957) {
                                            v36 = 0u;
                                            v4958 = v4548;
                                            v4962 = v4768;
                                            v4963 = v4946;
                                            v4964 = v4947;
                                            v4965 = v4948;
                                            v4966 = v4949;
                                            v4967 = v4950;
                                            v4970 = v4952;
                                        } else {
                                            v34 = v4955;
                                            v4769 = v4953;
                                            v4774 = v4947;
                                            v4775 = v4948;
                                            v4776 = v4949;
                                            v4777 = v4950;
                                            v4779 = v4952;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                            while (true) {
                                v4971 = uint(v4958 + 1u);
                                bool v4972 = (v4971 == 4u);
                                if (v4972) {
                                    v5022 = v1093;
                                    v5023 = v4491;
                                    v5024 = v4962;
                                    v5025 = v4963;
                                    v5026 = v4964;
                                    v5027 = v4965;
                                    v5028 = v4966;
                                    v5029 = v4967;
                                    v5030 = v4970;
                                } else {
                                    uint v4984 = uint(int(v4958) >> 31u);
                                    ulong v4986 = ulong(v4958);
                                    ulong v4987 = ulong(v4984);
                                    ulong v4988 = ulong(v4987 << 32ul);
                                    ulong v4989 = ulong(v4986 | v4988);
                                    ulong v4992 = ulong(v4989 << 2ul);
                                    uint v4993 = uint(v4992);
                                    uint v4998 = uint(v4993 + 20048u);
                                    uint v5009 = uint(v4998 - 20048u);
                                    uint v5010 = uint(v5009 >> 2u);
                                    bool v5011 = (v5010 > 43u);
                                    uint v5012 = (v5011 ? 43u : v5010);
                                    uint v5014 = _g1[v5012];
                                    bool v5015 = (v5014 == 0u);
                                    uint v5016 = uint(v36 + 1u);
                                    bool v5017 = (v5016 < 4096u);
                                    bool v5018 = (v5015 && v5017);
                                    if (v5018) {
                                        v36 = v5016;
                                        v4958 = v4971;
                                        continue;
                                    } else {
                                        v4548 = v4971;
                                        v4552 = v4962;
                                        v4553 = v4963;
                                        v4554 = v4964;
                                        v4555 = v4965;
                                        v4556 = v4966;
                                        v4557 = v4967;
                                        v4560 = v4970;
                                        _jmp = 470u; break;
                                    }
                                }
                                break;
                            }
                            if (_jmp == 470u) { _jmp = 0u; continue; }
                            break;
                        }
                    }
                } else {
                    v5022 = v1093;
                    v5023 = v4032;
                    v5024 = v4033;
                    v5025 = v4034;
                    v5026 = v4035;
                    v5027 = v4036;
                    v5028 = v4037;
                    v5029 = v4038;
                    v5030 = v4041;
                }
            }
        }
    }
    float v5037 = (1.0f - v1019);
    float v5038 = (v5037 * 2.0f);
    float v5039 = fmin(fmax(v5038, 0.0f), 1.0f);
    uint v5040 = as_type<uint>(v5039);
    uint v5041 = (v984 ? v5040 : v986);
    float v5042 = as_type<float>(v5041);
    float v5044 = (v5042 * v553);
    bool v5045 = (v5042 == 0.0f);
    bool v5047 = (v5045 || v945);
    float v5048 = (v5047 ? 0.0f : v5044);
    uint v5049 = as_type<uint>(v5048);
    uint v5050 = (v984 ? v5049 : v545);
    float v5052 = as_type<float>(v5050);
    float v5053 = (255.0f * v5052);
    bool v5055 = (v5052 == 0.0f);
    float v5057 = (v5055 ? 0.0f : v5053);
    uint v5058 = as_type<uint>(v5057);
    uint v5059 = (v984 ? v5058 : v986);
    bool v5062 = (0.0f <= v5052);
    float v5063 = as_type<float>(v5059);
    uint v5064 = uint(v5063);
    uint v5065 = uint(v5064 << 16u);
    uint v5067 = (v984 ? v5065 : v986);
    uint v5068 = uint(16711680u & v5067);
    v5069 = (v984 ? v5068 : v986);
    bool v5070 = (v932 && v5062);
    bool v5071 = (v931 && v5070);
    bool v5072 = (v554 && v5071);
    bool v5073 = (v551 && v5072);
    bool v5074 = (v124 && v5073);
    uint v5075 = (v5074 ? v5069 : 16711680u);
    uint v5076 = (v984 ? v5075 : v545);
    uint v5077 = uint(v1079 | v5076);
    v5078 = (v984 ? v5077 : v545);
    bool v5080 = (v932 ? v1094 : true);
    bool v5081 = (v931 ? v5080 : true);
    bool v5082 = (v554 ? v5081 : true);
    bool v5083 = (v551 ? v5082 : true);
    bool v5084 = (v124 ? v5083 : true);
    if (v5084) {
        bool v8365 = (v932 && v1063);
        bool v8366 = (v931 && v8365);
        bool v8367 = (v554 && v8366);
        bool v8368 = (v551 && v8367);
        bool v8369 = (v124 && v8368);
        v6060 = v5069;
        v6061 = v1079;
        v6062 = v5022;
        v6063 = v5023;
        v6064 = v5024;
        v6065 = v5025;
        v6066 = v5026;
        v6067 = v5027;
        v6068 = v5028;
        v6069 = v5029;
        v6071 = v8369;
    } else {
        uint v5085 = uint(v163 & 2u);
        bool v5087 = (v5085 == 0u);
        if (v5087) {
            constant _Buf *_b248 = _BUF(v94);
            _U4 v5094 = _U4{_ldc(_b248->p, _b248->meta, v564), 0u, 0u, 0u};
            float v5095 = as_type<float>(v5094.x);
            v5096 = as_type<uint>(v5095);
            uint v5097 = uint(v564 + 4u);
            constant _Buf *_b249 = _BUF(v94);
            _U4 v5098 = _U4{_ldc(_b249->p, _b249->meta, v5097), 0u, 0u, 0u};
            float v5099 = as_type<float>(v5098.x);
            v5100 = as_type<uint>(v5099);
            bool v5101 = (v5100 <= v5096);
            bool v5102 = (v996 == 4294967295u);
            bool v5103 = (v5101 || v5102);
            if (v5103) {
                v6060 = v5069;
                v6061 = v1079;
                v6062 = v5022;
                v6063 = v5023;
                v6064 = v5024;
                v6065 = v5025;
                v6066 = v5026;
                v6067 = v5027;
                v6068 = v5028;
                v6069 = v5029;
                v6071 = true;
            } else {
                v5104 = uint(v5096 + v1018);
                uint v5105 = uint(v5104 * 20u);
                v5106 = uint(v991 + 4u);
                uint v5107 = uint(v5106 + v5105);
                bool v5108 = (v5104 >= v980);
                constant _Buf *_b250 = _BUF(v1026);
                v5114 = ((ulong(v5107) + 4ul <= (_b250->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b250->p + (v5107 & ~3u)), 1u, memory_order_relaxed) : 0u);
                if (v5108) {
                    v5297 = v5022;
                    v5298 = v5023;
                    v5299 = v5024;
                    v5300 = v5025;
                    v5301 = v5026;
                    v5302 = v5027;
                    v5303 = v5029;
                } else {
                    uint v5115 = uint(v5104 * 12u);
                    uint v5116 = uint(v5115 + v976);
                    constant _Buf *_b251 = _BUF(v94);
                    _U4 v5123 = _U4{_ldc(_b251->p, _b251->meta, v5116), 0u, 0u, 0u};
                    float v5124 = as_type<float>(v5123.x);
                    v5125 = as_type<uint>(v5124);
                    uint v5126 = uint(v5116 + 4u);
                    constant _Buf *_b252 = _BUF(v94);
                    _U4 v5127 = _U4{_ldc(_b252->p, _b252->meta, v5126), 0u, 0u, 0u};
                    float v5128 = as_type<float>(v5127.x);
                    v5129 = as_type<uint>(v5128);
                    uint v5130 = uint(v5116 + 8u);
                    constant _Buf *_b253 = _BUF(v94);
                    _U4 v5131 = _U4{_ldc(_b253->p, _b253->meta, v5130), 0u, 0u, 0u};
                    float v5132 = as_type<float>(v5131.x);
                    v5133 = as_type<uint>(v5132);
                    v5138 = uint(v5129 & 16777215u);
                    bool v5140 = (v5125 == 0u);
                    if (v5140) {
                        uint v5284 = uint(v5104 << 4u);
                        uint v5286 = uint(v5284 + v963);
                        constant _Buf *_b254 = _BUF(v1026);
                        uint v5292 = ((ulong(v5286) + 4ul <= (_b254->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b254->p + (v5286 & ~3u)), v5138, memory_order_relaxed) : 0u);
                        v5297 = v5022;
                        v5298 = v5023;
                        v5299 = v5024;
                        v5300 = v5025;
                        v5301 = v5026;
                        v5302 = v5027;
                        v5303 = v5029;
                    } else {
                        bool v5141 = (v932 && v1063);
                        bool v5142 = (v931 && v5141);
                        bool v5143 = (v554 && v5142);
                        bool v5144 = (v551 && v5143);
                        bool v5145 = (v124 && v5144);
                        v5146 = (v5145 ? v5138 : 0u);
                        v5147 = simd_sum(v5146);
                        uint v5148 = uint(v1165 & 31u);
                        uint v5149 = uint(1u << v5148);
                        uint v5150 = uint(v5149 - 1u);
                        bool v5151 = (v1165 >= 32u);
                        uint v5152 = (v5151 ? 4294967295u : v5150);
                        uint v5154 = popcount(v5152);
                        _U4 v5156 = _U4{uint(ulong(simd_ballot(v5145))), 0u, 0u, 0u};
                        uint v5157 = v5156.x;
                        uint v5160 = (v5151 ? 0u : v5157);
                        uint v5161 = (v5151 ? v5157 : 0u);
                        uint v5162 = _fbl(v5160);
                        uint v5163 = _fbl(v5161);
                        uint v5164 = uint(v5163 + 32u);
                        bool v5165 = (v5161 == 0u);
                        uint v5166 = (v5165 ? v5163 : v5164);
                        bool v5167 = (v5160 != 0u);
                        uint v5168 = (v5167 ? v5162 : v5166);
                        uint v5169 = uint(v1165 - 32u);
                        bool v5170 = (v1165 < 32u);
                        uint v5171 = (v5170 ? 0u : v5169);
                        uint v5172 = uint(v5171 & 31u);
                        uint v5173 = uint(1u << v5172);
                        uint v5174 = uint(v5173 - 1u);
                        bool v5175 = (v5171 >= 32u);
                        uint v5176 = (v5175 ? 4294967295u : v5174);
                        uint v5178 = popcount(v5176);
                        uint v5179 = uint(v5178 + v5154);
                        bool v5180 = (v5168 == v5179);
                        if (v5180) {
                            constant _Buf *_b255 = _BUF(v1032);
                            uint v5185 = ((ulong(0u) + 4ul <= (_b255->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b255->p + (0u & ~3u)), v5147, memory_order_relaxed) : 0u);
                            v5186 = v5185;
                        } else {
                            v5186 = 0u;
                        }
                        v5187 = simd_broadcast_first(v5186);
                        v5189 = uint(v5129 >> 24u);
                        v5191 = uint(v5104 + v1013);
                        v5199 = simd_prefix_exclusive_sum(v5146);
                        bool v5200 = (v5138 == 0u);
                        uint v5201 = uint(v5191 * 4u);
                        constant _Buf *_b256 = _BUF(v1044);
                        uint v5207 = ((ulong(v5201) + 4ul <= (_b256->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b256->p + (v5201 & ~3u)), v5133, memory_order_relaxed) : 0u);
                        if (v5200) {
                            v5297 = v5133;
                            v5298 = v5191;
                            v5299 = v5024;
                            v5300 = v5025;
                            v5301 = v5026;
                            v5302 = v5027;
                            v5303 = v5029;
                        } else {
                            uint v5209 = uint(v1059 << 6u);
                            uint v5210 = uint(v5209 + v972);
                            bool v5211 = (int(v968) > int(4294967295u));
                            v5212 = uint(v5187 + v5199);
                            uint v5213 = uint(v5133 & 2147483648u);
                            uint v5216 = uint(v5210 >> 4u);
                            uint v5217 = uint(v5213 | v5125);
                            uint v5220 = uint(v5189 << 21u);
                            uint v5222 = uint(v968 & 2147483647u);
                            v5224 = uint(v5217 | v5220);
                            uint v5227 = uint(v968 >> 10u);
                            bool v5229 = (v1063 && v5211);
                            bool v5230 = (v932 && v5229);
                            bool v5231 = (v931 && v5230);
                            bool v5232 = (v554 && v5231);
                            bool v5233 = (v551 && v5232);
                            bool v5234 = (v124 && v5233);
                            v5235 = (v5234 ? v5216 : v1059);
                            uint v5236 = uint(v5227 & 2097152u);
                            v5239 = uint(v5114 << 16u);
                            uint v5240 = uint(v5236 | v5222);
                            uint v5243 = uint(v5191 << 22u);
                            uint v5246 = uint(v5191 << 14u);
                            uint v5248 = uint(v5246 & 4278190080u);
                            v5250 = uint(v5240 | v5243);
                            v5252 = uint(v5248 | v5235);
                            v37 = 0u;
                            v5253 = 0u;
                            while (true) {
                                uint v5259 = uint(v5253 << 6u);
                                v5260 = uint(v5259 | v5239);
                                v5261 = uint(v5253 + v5212);
                                uint v5262 = uint(v5253 + 1u);
                                bool v5263 = (v5262 == v5138);
                                uint v5264 = uint(v5261 * 16u);
                                uint v5265 = uint(v5264 + 12u);
                                constant _Buf *_b257 = _BUF(v1038);
                                _stc(_b257->p, _b257->meta, v5265, v5260);
                                uint v5272 = uint(v5264 + 4u);
                                constant _Buf *_b258 = _BUF(v1038);
                                _stc(_b258->p, _b258->meta, v5272, v5250);
                                constant _Buf *_b259 = _BUF(v1038);
                                _stc(_b259->p, _b259->meta, v5264, v5224);
                                uint v5278 = uint(v5264 + 8u);
                                constant _Buf *_b260 = _BUF(v1038);
                                _stc(_b260->p, _b260->meta, v5278, v5252);
                                uint v5280 = uint(v37 + 1u);
                                bool v5281 = (v5280 >= 4096u);
                                bool v5282 = (v5263 || v5281);
                                if (v5282) {
                                    v5297 = v5239;
                                    v5298 = v5235;
                                    v5299 = v5224;
                                    v5300 = v5250;
                                    v5301 = v5260;
                                    v5302 = v5261;
                                    v5303 = v5252;
                                } else {
                                    v37 = v5280;
                                    v5253 = v5262;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                }
                uint v5305 = uint(v5114 << 2u);
                v5306 = uint(v5305 + v996);
                v5307 = uint(v5096 + 1u);
                bool v5308 = (v5307 >= v5100);
                constant _Buf *_b261 = _BUF(v1026);
                _stc(_b261->p, _b261->meta, v5306, v5078);
                if (v5308) {
                    v6060 = v5114;
                    v6061 = v5306;
                    v6062 = v5297;
                    v6063 = v5298;
                    v6064 = v5299;
                    v6065 = v5300;
                    v6066 = v5301;
                    v6067 = v5302;
                    v6068 = v5028;
                    v6069 = v5303;
                    v6071 = true;
                } else {
                    uint v5316 = uint(v1059 << 6u);
                    uint v5317 = uint(v5316 + v972);
                    v5318 = (int(v968) > int(4294967295u));
                    v5320 = uint(v5114 << 16u);
                    uint v5322 = uint(v968 >> 10u);
                    v5325 = uint(v5317 >> 4u);
                    uint v5326 = uint(v5322 & 2097152u);
                    uint v5328 = uint(v968 & 2147483647u);
                    v5330 = uint(v5326 | v5328);
                    v38 = 0u;
                    v5332 = v5307;
                    v5337 = v5298;
                    v5338 = v5299;
                    v5339 = v5300;
                    v5340 = v5301;
                    v5341 = v5302;
                    v5342 = v5303;
                    while (true) {
                        v5343 = uint(v5332 + v1018);
                        uint v5344 = uint(v5343 * 20u);
                        uint v5345 = uint(v5106 + v5344);
                        bool v5346 = (v5343 >= v980);
                        constant _Buf *_b262 = _BUF(v1026);
                        uint v5352 = ((ulong(v5345) + 4ul <= (_b262->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b262->p + (v5345 & ~3u)), 1u, memory_order_relaxed) : 0u);
                        if (v5346) {
                            v5507 = 1u;
                            v5508 = v5337;
                            v5509 = v5338;
                            v5510 = v5339;
                            v5511 = v5340;
                            v5512 = v5341;
                            v5513 = v5342;
                        } else {
                            uint v5353 = uint(v5343 * 12u);
                            uint v5354 = uint(v5353 + v976);
                            constant _Buf *_b263 = _BUF(v94);
                            _U4 v5361 = _U4{_ldc(_b263->p, _b263->meta, v5354), 0u, 0u, 0u};
                            float v5362 = as_type<float>(v5361.x);
                            v5363 = as_type<uint>(v5362);
                            uint v5364 = uint(v5354 + 4u);
                            constant _Buf *_b264 = _BUF(v94);
                            _U4 v5365 = _U4{_ldc(_b264->p, _b264->meta, v5364), 0u, 0u, 0u};
                            float v5366 = as_type<float>(v5365.x);
                            v5367 = as_type<uint>(v5366);
                            uint v5368 = uint(v5354 + 8u);
                            constant _Buf *_b265 = _BUF(v94);
                            _U4 v5369 = _U4{_ldc(_b265->p, _b265->meta, v5368), 0u, 0u, 0u};
                            float v5370 = as_type<float>(v5369.x);
                            v5371 = as_type<uint>(v5370);
                            v5376 = uint(v5367 & 16777215u);
                            bool v5378 = (v5363 == 0u);
                            if (v5378) {
                                uint v5495 = uint(v5343 << 4u);
                                uint v5497 = uint(v5495 + v963);
                                constant _Buf *_b266 = _BUF(v1026);
                                uint v5503 = ((ulong(v5497) + 4ul <= (_b266->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b266->p + (v5497 & ~3u)), v5376, memory_order_relaxed) : 0u);
                                v5507 = v5376;
                                v5508 = v5337;
                                v5509 = v5338;
                                v5510 = v5339;
                                v5511 = v5340;
                                v5512 = v5341;
                                v5513 = v5342;
                            } else {
                                v5380 = simd_sum(v5376);
                                uint v5381 = uint(v1165 & 31u);
                                uint v5382 = uint(1u << v5381);
                                uint v5383 = uint(v5382 - 1u);
                                bool v5384 = (v1165 >= 32u);
                                uint v5385 = (v5384 ? 4294967295u : v5383);
                                uint v5387 = popcount(v5385);
                                _U4 v5389 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                uint v5390 = v5389.x;
                                uint v5393 = (v5384 ? 0u : v5390);
                                uint v5394 = (v5384 ? v5390 : 0u);
                                uint v5395 = _fbl(v5393);
                                uint v5396 = _fbl(v5394);
                                uint v5397 = uint(v5396 + 32u);
                                bool v5398 = (v5394 == 0u);
                                uint v5399 = (v5398 ? v5396 : v5397);
                                bool v5400 = (v5393 != 0u);
                                uint v5401 = (v5400 ? v5395 : v5399);
                                uint v5402 = uint(v1165 - 32u);
                                bool v5403 = (v1165 < 32u);
                                uint v5404 = (v5403 ? 0u : v5402);
                                uint v5405 = uint(v5404 & 31u);
                                uint v5406 = uint(1u << v5405);
                                uint v5407 = uint(v5406 - 1u);
                                bool v5408 = (v5404 >= 32u);
                                uint v5409 = (v5408 ? 4294967295u : v5407);
                                uint v5411 = popcount(v5409);
                                uint v5412 = uint(v5411 + v5387);
                                bool v5413 = (v5401 == v5412);
                                if (v5413) {
                                    constant _Buf *_b267 = _BUF(v1032);
                                    uint v5418 = ((ulong(0u) + 4ul <= (_b267->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b267->p + (0u & ~3u)), v5380, memory_order_relaxed) : 0u);
                                    v5419 = v5418;
                                } else {
                                    v5419 = 0u;
                                }
                                v5420 = simd_broadcast_first(v5419);
                                v5422 = uint(v5367 >> 24u);
                                v5424 = uint(v5343 + v1013);
                                v5427 = simd_prefix_exclusive_sum(v5376);
                                bool v5428 = (v5376 == 0u);
                                uint v5429 = uint(v5424 * 4u);
                                constant _Buf *_b268 = _BUF(v1044);
                                uint v5435 = ((ulong(v5429) + 4ul <= (_b268->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b268->p + (v5429 & ~3u)), v5371, memory_order_relaxed) : 0u);
                                if (v5428) {
                                    v5507 = v5427;
                                    v5508 = v5371;
                                    v5509 = v5424;
                                    v5510 = v5339;
                                    v5511 = v5340;
                                    v5512 = v5341;
                                    v5513 = v5342;
                                } else {
                                    bool v5436 = (v1063 && v5318);
                                    bool v5437 = (v932 && v5436);
                                    bool v5438 = (v931 && v5437);
                                    bool v5439 = (v554 && v5438);
                                    bool v5440 = (v551 && v5439);
                                    bool v5441 = (v124 && v5440);
                                    v5442 = (v5441 ? v5325 : v1059);
                                    uint v5443 = uint(v5371 & 2147483648u);
                                    uint v5446 = uint(v5424 << 14u);
                                    uint v5448 = uint(v5443 | v5363);
                                    uint v5450 = uint(v5446 & 4278190080u);
                                    v5452 = uint(v5420 + v5427);
                                    v5453 = uint(v5450 | v5442);
                                    uint v5455 = uint(v5424 << 22u);
                                    uint v5458 = uint(v5422 << 21u);
                                    v5460 = uint(v5330 | v5455);
                                    v5462 = uint(v5448 | v5458);
                                    v39 = 0u;
                                    v5464 = 0u;
                                    while (true) {
                                        uint v5470 = uint(v5464 << 6u);
                                        v5471 = uint(v5470 | v5320);
                                        v5472 = uint(v5464 + v5452);
                                        uint v5473 = uint(v5464 + 1u);
                                        bool v5474 = (v5473 == v5376);
                                        uint v5475 = uint(v5472 * 16u);
                                        uint v5476 = uint(v5475 + 12u);
                                        constant _Buf *_b269 = _BUF(v1038);
                                        _stc(_b269->p, _b269->meta, v5476, v5471);
                                        uint v5483 = uint(v5475 + 4u);
                                        constant _Buf *_b270 = _BUF(v1038);
                                        _stc(_b270->p, _b270->meta, v5483, v5460);
                                        constant _Buf *_b271 = _BUF(v1038);
                                        _stc(_b271->p, _b271->meta, v5475, v5462);
                                        uint v5489 = uint(v5475 + 8u);
                                        constant _Buf *_b272 = _BUF(v1038);
                                        _stc(_b272->p, _b272->meta, v5489, v5453);
                                        uint v5491 = uint(v39 + 1u);
                                        bool v5492 = (v5491 >= 4096u);
                                        bool v5493 = (v5474 || v5492);
                                        if (v5493) {
                                            v5507 = v5452;
                                            v5508 = v5442;
                                            v5509 = v5462;
                                            v5510 = v5460;
                                            v5511 = v5471;
                                            v5512 = v5472;
                                            v5513 = v5453;
                                        } else {
                                            v39 = v5491;
                                            v5464 = v5473;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v5514 = uint(v5332 + 1u);
                        bool v5515 = (v5514 == v5100);
                        uint v5516 = uint(v38 + 1u);
                        bool v5517 = (v5516 >= 4096u);
                        bool v5518 = (v5515 || v5517);
                        if (v5518) {
                            v6060 = v5320;
                            v6061 = v5325;
                            v6062 = v5507;
                            v6063 = v5508;
                            v6064 = v5509;
                            v6065 = v5510;
                            v6066 = v5511;
                            v6067 = v5512;
                            v6068 = v5028;
                            v6069 = v5513;
                            v6071 = true;
                        } else {
                            v38 = v5516;
                            v5332 = v5514;
                            v5337 = v5508;
                            v5338 = v5509;
                            v5339 = v5510;
                            v5340 = v5511;
                            v5341 = v5512;
                            v5342 = v5513;
                            continue;
                        }
                        break;
                    }
                }
            }
        } else {
            v5519 = (v996 == 4294967295u);
            uint v5521 = uint(v1059 << 6u);
            uint v5522 = uint(v5521 + v972);
            v5523 = uint(v991 + 4u);
            v5524 = (int(v968) > int(4294967295u));
            uint v5526 = uint(v968 >> 10u);
            v5529 = uint(v5522 >> 4u);
            uint v5530 = uint(v5526 & 2097152u);
            uint v5532 = uint(v968 & 2147483647u);
            v5534 = uint(v5530 | v5532);
            v5536 = reverse_bits(1u);
            v5586 = 0u;
            v5590 = v1079;
            v5591 = v5022;
            v5592 = v5023;
            v5593 = v5024;
            v5594 = v5025;
            v5595 = v5026;
            v5596 = v5027;
            v5597 = v5028;
            v5598 = v5029;
            while (true) {
                constant _Buf *_b273 = _BUF(v94);
                _U4 v5605 = _U4{_ldc(_b273->p, _b273->meta, v564), 0u, 0u, 0u};
                float v5606 = as_type<float>(v5605.x);
                uint v5607 = as_type<uint>(v5606);
                uint v5608 = uint(v564 + 4u);
                constant _Buf *_b274 = _BUF(v94);
                _U4 v5609 = _U4{_ldc(_b274->p, _b274->meta, v5608), 0u, 0u, 0u};
                float v5610 = as_type<float>(v5609.x);
                uint v5611 = as_type<uint>(v5610);
                v5612 = uint(v5586 * v958);
                v5613 = uint(v5607 + v5612);
                v5614 = uint(v5611 + v5612);
                bool v5615 = (v5614 <= v5613);
                bool v5616 = (v5519 || v5615);
                if (v5616) {
                    v45 = 0u;
                    v5994 = v5586;
                    v5998 = v5590;
                    v5999 = v5591;
                    v6000 = v5592;
                    v6001 = v5593;
                    v6002 = v5594;
                    v6003 = v5595;
                    v6004 = v5596;
                    v6005 = v5597;
                    v6006 = v5598;
                } else {
                    v5617 = uint(v5613 + v1018);
                    uint v5618 = uint(v5617 * 20u);
                    uint v5619 = uint(v5523 + v5618);
                    constant _Buf *_b275 = _BUF(v1026);
                    v5625 = ((ulong(v5619) + 4ul <= (_b275->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b275->p + (v5619 & ~3u)), 1u, memory_order_relaxed) : 0u);
                    v5626 = uint(v5617 - v5612);
                    bool v5627 = (v5626 >= v980);
                    if (v5627) {
                        v5785 = v5592;
                        v5786 = v5593;
                        v5787 = v5594;
                        v5788 = v5595;
                        v5789 = v5596;
                        v5790 = v5597;
                    } else {
                        uint v5628 = uint(v5626 * 12u);
                        uint v5629 = uint(v5628 + v976);
                        constant _Buf *_b276 = _BUF(v94);
                        _U4 v5636 = _U4{_ldc(_b276->p, _b276->meta, v5629), 0u, 0u, 0u};
                        float v5637 = as_type<float>(v5636.x);
                        v5638 = as_type<uint>(v5637);
                        uint v5639 = uint(v5629 + 4u);
                        constant _Buf *_b277 = _BUF(v94);
                        _U4 v5640 = _U4{_ldc(_b277->p, _b277->meta, v5639), 0u, 0u, 0u};
                        float v5641 = as_type<float>(v5640.x);
                        v5642 = as_type<uint>(v5641);
                        uint v5643 = uint(v5629 + 8u);
                        constant _Buf *_b278 = _BUF(v94);
                        _U4 v5644 = _U4{_ldc(_b278->p, _b278->meta, v5643), 0u, 0u, 0u};
                        float v5645 = as_type<float>(v5644.x);
                        v5646 = as_type<uint>(v5645);
                        v5651 = uint(v5642 & 16777215u);
                        bool v5653 = (v5638 == 0u);
                        if (v5653) {
                            uint v5772 = uint(v5617 << 4u);
                            uint v5774 = uint(v5772 + v963);
                            constant _Buf *_b279 = _BUF(v1026);
                            uint v5780 = ((ulong(v5774) + 4ul <= (_b279->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b279->p + (v5774 & ~3u)), v5651, memory_order_relaxed) : 0u);
                            v5785 = v5592;
                            v5786 = v5593;
                            v5787 = v5594;
                            v5788 = v5595;
                            v5789 = v5596;
                            v5790 = v5597;
                        } else {
                            v5655 = simd_sum(v5651);
                            uint v5656 = uint(v1165 & 31u);
                            uint v5657 = uint(1u << v5656);
                            uint v5658 = uint(v5657 - 1u);
                            bool v5659 = (v1165 >= 32u);
                            uint v5660 = (v5659 ? 4294967295u : v5658);
                            uint v5662 = popcount(v5660);
                            _U4 v5664 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                            uint v5665 = v5664.x;
                            uint v5668 = (v5659 ? 0u : v5665);
                            uint v5669 = (v5659 ? v5665 : 0u);
                            uint v5670 = _fbl(v5668);
                            uint v5671 = _fbl(v5669);
                            uint v5672 = uint(v5671 + 32u);
                            bool v5673 = (v5669 == 0u);
                            uint v5674 = (v5673 ? v5671 : v5672);
                            bool v5675 = (v5668 != 0u);
                            uint v5676 = (v5675 ? v5670 : v5674);
                            uint v5677 = uint(v1165 - 32u);
                            bool v5678 = (v1165 < 32u);
                            uint v5679 = (v5678 ? 0u : v5677);
                            uint v5680 = uint(v5679 & 31u);
                            uint v5681 = uint(1u << v5680);
                            uint v5682 = uint(v5681 - 1u);
                            bool v5683 = (v5679 >= 32u);
                            uint v5684 = (v5683 ? 4294967295u : v5682);
                            uint v5686 = popcount(v5684);
                            uint v5687 = uint(v5686 + v5662);
                            bool v5688 = (v5676 == v5687);
                            if (v5688) {
                                constant _Buf *_b280 = _BUF(v1032);
                                uint v5693 = ((ulong(0u) + 4ul <= (_b280->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b280->p + (0u & ~3u)), v5655, memory_order_relaxed) : 0u);
                                v5694 = v5693;
                            } else {
                                v5694 = 0u;
                            }
                            v5695 = simd_broadcast_first(v5694);
                            v5697 = uint(v5642 >> 24u);
                            v5699 = uint(v5617 + v1013);
                            v5702 = simd_prefix_exclusive_sum(v5651);
                            bool v5703 = (v5651 == 0u);
                            uint v5704 = uint(v5699 * 4u);
                            constant _Buf *_b281 = _BUF(v1044);
                            uint v5710 = ((ulong(v5704) + 4ul <= (_b281->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b281->p + (v5704 & ~3u)), v5646, memory_order_relaxed) : 0u);
                            if (v5703) {
                                v5785 = v5646;
                                v5786 = v5699;
                                v5787 = v5594;
                                v5788 = v5595;
                                v5789 = v5596;
                                v5790 = v5597;
                            } else {
                                bool v5711 = (v1063 && v5524);
                                bool v5712 = (v932 && v5711);
                                bool v5713 = (v931 && v5712);
                                bool v5714 = (v554 && v5713);
                                bool v5715 = (v551 && v5714);
                                bool v5716 = (v124 && v5715);
                                uint v5717 = (v5716 ? v5529 : v1059);
                                uint v5718 = uint(v5646 & v5536);
                                uint v5721 = uint(v5699 << 14u);
                                uint v5723 = uint(v5718 | v5638);
                                uint v5725 = uint(v5721 & 4278190080u);
                                v5727 = uint(v5695 + v5702);
                                v5728 = uint(v5725 | v5717);
                                v5730 = uint(v5625 << 16u);
                                uint v5732 = uint(v5699 << 22u);
                                uint v5735 = uint(v5697 << 21u);
                                v5737 = uint(v5534 | v5732);
                                v5739 = uint(v5723 | v5735);
                                v42 = 0u;
                                v5741 = 0u;
                                while (true) {
                                    uint v5747 = uint(v5741 << 6u);
                                    v5748 = uint(v5747 | v5730);
                                    v5749 = uint(v5741 + v5727);
                                    uint v5750 = uint(v5741 + 1u);
                                    bool v5751 = (v5750 == v5651);
                                    uint v5752 = uint(v5749 * 16u);
                                    uint v5753 = uint(v5752 + 12u);
                                    constant _Buf *_b282 = _BUF(v1038);
                                    _stc(_b282->p, _b282->meta, v5753, v5748);
                                    uint v5760 = uint(v5752 + 4u);
                                    constant _Buf *_b283 = _BUF(v1038);
                                    _stc(_b283->p, _b283->meta, v5760, v5737);
                                    constant _Buf *_b284 = _BUF(v1038);
                                    _stc(_b284->p, _b284->meta, v5752, v5739);
                                    uint v5766 = uint(v5752 + 8u);
                                    constant _Buf *_b285 = _BUF(v1038);
                                    _stc(_b285->p, _b285->meta, v5766, v5728);
                                    uint v5768 = uint(v42 + 1u);
                                    bool v5769 = (v5768 >= 4096u);
                                    bool v5770 = (v5751 || v5769);
                                    if (v5770) {
                                        v5785 = v5728;
                                        v5786 = v5730;
                                        v5787 = v5739;
                                        v5788 = v5737;
                                        v5789 = v5748;
                                        v5790 = v5749;
                                    } else {
                                        v42 = v5768;
                                        v5741 = v5750;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    uint v5791 = uint(v5586 * v122);
                    v5792 = uint(v5613 + 1u);
                    uint v5793 = uint(v5791 + v5625);
                    bool v5794 = (v5792 >= v5614);
                    uint v5796 = uint(v5793 << 2u);
                    v5797 = uint(v5796 + v996);
                    constant _Buf *_b286 = _BUF(v1026);
                    _stc(_b286->p, _b286->meta, v5797, v5078);
                    if (v5794) {
                        v45 = 0u;
                        v5994 = v5586;
                        v5998 = v5625;
                        v5999 = v5797;
                        v6000 = v5785;
                        v6001 = v5786;
                        v6002 = v5787;
                        v6003 = v5788;
                        v6004 = v5789;
                        v6005 = v5790;
                        v6006 = v5598;
                    } else {
                        v5805 = uint(v5625 << 16u);
                        v43 = 0u;
                        v5806 = v5792;
                        v5811 = v5785;
                        v5812 = v5786;
                        v5813 = v5787;
                        v5814 = v5788;
                        v5815 = v5789;
                        v5816 = v5598;
                        while (true) {
                            v5817 = uint(v5806 + v1018);
                            uint v5818 = uint(v5817 * 20u);
                            uint v5819 = uint(v5523 + v5818);
                            constant _Buf *_b287 = _BUF(v1026);
                            uint v5825 = ((ulong(v5819) + 4ul <= (_b287->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b287->p + (v5819 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            v5826 = uint(v5817 - v5612);
                            bool v5827 = (v5826 >= v980);
                            if (v5827) {
                                v5982 = 1u;
                                v5983 = v5811;
                                v5984 = v5812;
                                v5985 = v5813;
                                v5986 = v5814;
                                v5987 = v5815;
                                v5988 = v5816;
                            } else {
                                uint v5828 = uint(v5826 * 12u);
                                uint v5829 = uint(v5828 + v976);
                                constant _Buf *_b288 = _BUF(v94);
                                _U4 v5836 = _U4{_ldc(_b288->p, _b288->meta, v5829), 0u, 0u, 0u};
                                float v5837 = as_type<float>(v5836.x);
                                v5838 = as_type<uint>(v5837);
                                uint v5839 = uint(v5829 + 4u);
                                constant _Buf *_b289 = _BUF(v94);
                                _U4 v5840 = _U4{_ldc(_b289->p, _b289->meta, v5839), 0u, 0u, 0u};
                                float v5841 = as_type<float>(v5840.x);
                                v5842 = as_type<uint>(v5841);
                                uint v5843 = uint(v5829 + 8u);
                                constant _Buf *_b290 = _BUF(v94);
                                _U4 v5844 = _U4{_ldc(_b290->p, _b290->meta, v5843), 0u, 0u, 0u};
                                float v5845 = as_type<float>(v5844.x);
                                v5846 = as_type<uint>(v5845);
                                v5851 = uint(v5842 & 16777215u);
                                bool v5853 = (v5838 == 0u);
                                if (v5853) {
                                    uint v5970 = uint(v5817 << 4u);
                                    uint v5972 = uint(v5970 + v963);
                                    constant _Buf *_b291 = _BUF(v1026);
                                    uint v5978 = ((ulong(v5972) + 4ul <= (_b291->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b291->p + (v5972 & ~3u)), v5851, memory_order_relaxed) : 0u);
                                    v5982 = v5851;
                                    v5983 = v5811;
                                    v5984 = v5812;
                                    v5985 = v5813;
                                    v5986 = v5814;
                                    v5987 = v5815;
                                    v5988 = v5816;
                                } else {
                                    v5855 = simd_sum(v5851);
                                    uint v5856 = uint(v1165 & 31u);
                                    uint v5857 = uint(1u << v5856);
                                    uint v5858 = uint(v5857 - 1u);
                                    bool v5859 = (v1165 >= 32u);
                                    uint v5860 = (v5859 ? 4294967295u : v5858);
                                    uint v5862 = popcount(v5860);
                                    _U4 v5864 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                    uint v5865 = v5864.x;
                                    uint v5868 = (v5859 ? 0u : v5865);
                                    uint v5869 = (v5859 ? v5865 : 0u);
                                    uint v5870 = _fbl(v5868);
                                    uint v5871 = _fbl(v5869);
                                    uint v5872 = uint(v5871 + 32u);
                                    bool v5873 = (v5869 == 0u);
                                    uint v5874 = (v5873 ? v5871 : v5872);
                                    bool v5875 = (v5868 != 0u);
                                    uint v5876 = (v5875 ? v5870 : v5874);
                                    uint v5877 = uint(v1165 - 32u);
                                    bool v5878 = (v1165 < 32u);
                                    uint v5879 = (v5878 ? 0u : v5877);
                                    uint v5880 = uint(v5879 & 31u);
                                    uint v5881 = uint(1u << v5880);
                                    uint v5882 = uint(v5881 - 1u);
                                    bool v5883 = (v5879 >= 32u);
                                    uint v5884 = (v5883 ? 4294967295u : v5882);
                                    uint v5886 = popcount(v5884);
                                    uint v5887 = uint(v5886 + v5862);
                                    bool v5888 = (v5876 == v5887);
                                    if (v5888) {
                                        constant _Buf *_b292 = _BUF(v1032);
                                        uint v5893 = ((ulong(0u) + 4ul <= (_b292->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b292->p + (0u & ~3u)), v5855, memory_order_relaxed) : 0u);
                                        v5894 = v5893;
                                    } else {
                                        v5894 = 0u;
                                    }
                                    v5895 = simd_broadcast_first(v5894);
                                    v5897 = uint(v5842 >> 24u);
                                    v5899 = uint(v5817 + v1013);
                                    v5902 = simd_prefix_exclusive_sum(v5851);
                                    bool v5903 = (v5851 == 0u);
                                    uint v5904 = uint(v5899 * 4u);
                                    constant _Buf *_b293 = _BUF(v1044);
                                    uint v5910 = ((ulong(v5904) + 4ul <= (_b293->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b293->p + (v5904 & ~3u)), v5846, memory_order_relaxed) : 0u);
                                    if (v5903) {
                                        v5982 = v5902;
                                        v5983 = v5846;
                                        v5984 = v5899;
                                        v5985 = v5813;
                                        v5986 = v5814;
                                        v5987 = v5815;
                                        v5988 = v5816;
                                    } else {
                                        bool v5911 = (v1063 && v5524);
                                        bool v5912 = (v932 && v5911);
                                        bool v5913 = (v931 && v5912);
                                        bool v5914 = (v554 && v5913);
                                        bool v5915 = (v551 && v5914);
                                        bool v5916 = (v124 && v5915);
                                        v5917 = (v5916 ? v5529 : v1059);
                                        uint v5918 = uint(v5846 & v5536);
                                        uint v5921 = uint(v5899 << 14u);
                                        uint v5923 = uint(v5918 | v5838);
                                        uint v5925 = uint(v5921 & 4278190080u);
                                        v5927 = uint(v5895 + v5902);
                                        v5928 = uint(v5925 | v5917);
                                        uint v5930 = uint(v5899 << 22u);
                                        uint v5933 = uint(v5897 << 21u);
                                        v5935 = uint(v5534 | v5930);
                                        v5937 = uint(v5923 | v5933);
                                        v44 = 0u;
                                        v5939 = 0u;
                                        while (true) {
                                            uint v5945 = uint(v5939 << 6u);
                                            v5946 = uint(v5945 | v5805);
                                            v5947 = uint(v5939 + v5927);
                                            uint v5948 = uint(v5939 + 1u);
                                            bool v5949 = (v5948 == v5851);
                                            uint v5950 = uint(v5947 * 16u);
                                            uint v5951 = uint(v5950 + 12u);
                                            constant _Buf *_b294 = _BUF(v1038);
                                            _stc(_b294->p, _b294->meta, v5951, v5946);
                                            uint v5958 = uint(v5950 + 4u);
                                            constant _Buf *_b295 = _BUF(v1038);
                                            _stc(_b295->p, _b295->meta, v5958, v5935);
                                            constant _Buf *_b296 = _BUF(v1038);
                                            _stc(_b296->p, _b296->meta, v5950, v5937);
                                            uint v5964 = uint(v5950 + 8u);
                                            constant _Buf *_b297 = _BUF(v1038);
                                            _stc(_b297->p, _b297->meta, v5964, v5928);
                                            uint v5966 = uint(v44 + 1u);
                                            bool v5967 = (v5966 >= 4096u);
                                            bool v5968 = (v5949 || v5967);
                                            if (v5968) {
                                                v5982 = v5927;
                                                v5983 = v5917;
                                                v5984 = v5937;
                                                v5985 = v5935;
                                                v5986 = v5946;
                                                v5987 = v5947;
                                                v5988 = v5928;
                                            } else {
                                                v44 = v5966;
                                                v5939 = v5948;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v5989 = uint(v5806 + 1u);
                            bool v5990 = (v5989 == v5614);
                            uint v5991 = uint(v43 + 1u);
                            bool v5992 = (v5991 >= 4096u);
                            bool v5993 = (v5990 || v5992);
                            if (v5993) {
                                v45 = 0u;
                                v5994 = v5586;
                                v5998 = v5805;
                                v5999 = v5982;
                                v6000 = v5983;
                                v6001 = v5984;
                                v6002 = v5985;
                                v6003 = v5986;
                                v6004 = v5987;
                                v6005 = v5790;
                                v6006 = v5988;
                            } else {
                                v43 = v5991;
                                v5806 = v5989;
                                v5811 = v5983;
                                v5812 = v5984;
                                v5813 = v5985;
                                v5814 = v5986;
                                v5815 = v5987;
                                v5816 = v5988;
                                continue;
                            }
                            break;
                        }
                    }
                }
                while (true) {
                    v6007 = uint(v5994 + 1u);
                    bool v6008 = (v6007 == 4u);
                    if (v6008) {
                        v6060 = v5529;
                        v6061 = v5998;
                        v6062 = v5999;
                        v6063 = v6000;
                        v6064 = v6001;
                        v6065 = v6002;
                        v6066 = v6003;
                        v6067 = v6004;
                        v6068 = v6005;
                        v6069 = v6006;
                        v6071 = true;
                    } else {
                        uint v6022 = uint(int(v5994) >> 31u);
                        ulong v6024 = ulong(v5994);
                        ulong v6025 = ulong(v6022);
                        ulong v6026 = ulong(v6025 << 32ul);
                        ulong v6027 = ulong(v6024 | v6026);
                        ulong v6030 = ulong(v6027 << 2ul);
                        uint v6031 = uint(v6030);
                        uint v6036 = uint(v6031 + 20048u);
                        uint v6047 = uint(v6036 - 20048u);
                        uint v6048 = uint(v6047 >> 2u);
                        bool v6049 = (v6048 > 43u);
                        uint v6050 = (v6049 ? 43u : v6048);
                        uint v6052 = _g1[v6050];
                        bool v6053 = (v6052 == 0u);
                        uint v6054 = uint(v45 + 1u);
                        bool v6055 = (v6054 < 4096u);
                        bool v6056 = (v6053 && v6055);
                        if (v6056) {
                            v45 = v6054;
                            v5994 = v6007;
                            continue;
                        } else {
                            v5586 = v6007;
                            v5590 = v5998;
                            v5591 = v5999;
                            v5592 = v6000;
                            v5593 = v6001;
                            v5594 = v6002;
                            v5595 = v6003;
                            v5596 = v6004;
                            v5597 = v6005;
                            v5598 = v6006;
                            _jmp = 582u; break;
                        }
                    }
                    break;
                }
                if (_jmp == 582u) { _jmp = 0u; continue; }
                break;
            }
        }
    }
    v6070 = (1u == v927);
    bool v6072 = (v6070 != true);
    bool v6073 = (v6071 || v6072);
    bool v6074 = (v932 ? v6073 : true);
    bool v6075 = (v931 ? v6074 : true);
    bool v6076 = (v554 ? v6075 : true);
    bool v6077 = (v551 ? v6076 : true);
    bool v6078 = (v124 ? v6077 : true);
    if (v6078) {
        bool v8359 = (v6071 ? false : v6070);
        bool v8360 = (v932 && v8359);
        bool v8361 = (v931 && v8360);
        bool v8362 = (v554 && v8361);
        bool v8363 = (v551 && v8362);
        bool v8364 = (v124 && v8363);
        v7060 = v6060;
        v7061 = v6061;
        v7062 = v6062;
        v7063 = v6063;
        v7064 = v6064;
        v7065 = v6065;
        v7066 = v6066;
        v7067 = v6067;
        v7068 = v6068;
        v7069 = v6069;
        v7089 = v8364;
    } else {
        uint v6079 = uint(v163 & 2u);
        bool v6081 = (v6079 == 0u);
        if (v6081) {
            constant _Buf *_b298 = _BUF(v94);
            _U4 v6088 = _U4{_ldc(_b298->p, _b298->meta, v565), 0u, 0u, 0u};
            float v6089 = as_type<float>(v6088.x);
            v6090 = as_type<uint>(v6089);
            uint v6091 = uint(v565 + 4u);
            constant _Buf *_b299 = _BUF(v94);
            _U4 v6092 = _U4{_ldc(_b299->p, _b299->meta, v6091), 0u, 0u, 0u};
            float v6093 = as_type<float>(v6092.x);
            v6094 = as_type<uint>(v6093);
            bool v6095 = (v6094 <= v6090);
            bool v6096 = (v1000 == 4294967295u);
            bool v6097 = (v6095 || v6096);
            if (v6097) {
                v7060 = v6060;
                v7061 = v6061;
                v7062 = v6062;
                v7063 = v6063;
                v7064 = v6064;
                v7065 = v6065;
                v7066 = v6066;
                v7067 = v6067;
                v7068 = v6068;
                v7069 = v6069;
                v7089 = true;
            } else {
                v6098 = uint(v6090 + v1018);
                uint v6099 = uint(v6098 * 20u);
                v6100 = uint(v991 + 4u);
                uint v6101 = uint(v6100 + v6099);
                bool v6102 = (v6098 >= v980);
                constant _Buf *_b300 = _BUF(v1026);
                v6108 = ((ulong(v6101) + 4ul <= (_b300->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b300->p + (v6101 & ~3u)), 1u, memory_order_relaxed) : 0u);
                if (v6102) {
                    v6294 = v6062;
                    v6295 = v6063;
                    v6296 = v6064;
                    v6297 = v6065;
                    v6298 = v6066;
                    v6299 = v6067;
                    v6300 = v6069;
                } else {
                    uint v6109 = uint(v6098 * 12u);
                    uint v6110 = uint(v6109 + v976);
                    constant _Buf *_b301 = _BUF(v94);
                    _U4 v6117 = _U4{_ldc(_b301->p, _b301->meta, v6110), 0u, 0u, 0u};
                    float v6118 = as_type<float>(v6117.x);
                    v6119 = as_type<uint>(v6118);
                    uint v6120 = uint(v6110 + 4u);
                    constant _Buf *_b302 = _BUF(v94);
                    _U4 v6121 = _U4{_ldc(_b302->p, _b302->meta, v6120), 0u, 0u, 0u};
                    float v6122 = as_type<float>(v6121.x);
                    v6123 = as_type<uint>(v6122);
                    uint v6124 = uint(v6110 + 8u);
                    constant _Buf *_b303 = _BUF(v94);
                    _U4 v6125 = _U4{_ldc(_b303->p, _b303->meta, v6124), 0u, 0u, 0u};
                    float v6126 = as_type<float>(v6125.x);
                    v6127 = as_type<uint>(v6126);
                    v6132 = uint(v6123 & 16777215u);
                    bool v6134 = (v6119 == 0u);
                    if (v6134) {
                        uint v6281 = uint(v6098 << 4u);
                        uint v6283 = uint(v6281 + v963);
                        constant _Buf *_b304 = _BUF(v1026);
                        uint v6289 = ((ulong(v6283) + 4ul <= (_b304->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b304->p + (v6283 & ~3u)), v6132, memory_order_relaxed) : 0u);
                        v6294 = v6062;
                        v6295 = v6063;
                        v6296 = v6064;
                        v6297 = v6065;
                        v6298 = v6066;
                        v6299 = v6067;
                        v6300 = v6069;
                    } else {
                        bool v6135 = (v6071 ? false : v6070);
                        bool v6136 = (v932 && v6135);
                        bool v6137 = (v931 && v6136);
                        bool v6138 = (v554 && v6137);
                        bool v6139 = (v551 && v6138);
                        bool v6140 = (v124 && v6139);
                        v6141 = (v6140 ? v6132 : 0u);
                        v6142 = simd_sum(v6141);
                        uint v6143 = uint(v1165 & 31u);
                        uint v6144 = uint(1u << v6143);
                        uint v6145 = uint(v6144 - 1u);
                        bool v6146 = (v1165 >= 32u);
                        uint v6147 = (v6146 ? 4294967295u : v6145);
                        uint v6149 = popcount(v6147);
                        _U4 v6151 = _U4{uint(ulong(simd_ballot(v6140))), 0u, 0u, 0u};
                        uint v6152 = v6151.x;
                        uint v6155 = (v6146 ? 0u : v6152);
                        uint v6156 = (v6146 ? v6152 : 0u);
                        uint v6157 = _fbl(v6155);
                        uint v6158 = _fbl(v6156);
                        uint v6159 = uint(v6158 + 32u);
                        bool v6160 = (v6156 == 0u);
                        uint v6161 = (v6160 ? v6158 : v6159);
                        bool v6162 = (v6155 != 0u);
                        uint v6163 = (v6162 ? v6157 : v6161);
                        uint v6164 = uint(v1165 - 32u);
                        bool v6165 = (v1165 < 32u);
                        uint v6166 = (v6165 ? 0u : v6164);
                        uint v6167 = uint(v6166 & 31u);
                        uint v6168 = uint(1u << v6167);
                        uint v6169 = uint(v6168 - 1u);
                        bool v6170 = (v6166 >= 32u);
                        uint v6171 = (v6170 ? 4294967295u : v6169);
                        uint v6173 = popcount(v6171);
                        uint v6174 = uint(v6173 + v6149);
                        bool v6175 = (v6163 == v6174);
                        if (v6175) {
                            constant _Buf *_b305 = _BUF(v1032);
                            uint v6180 = ((ulong(0u) + 4ul <= (_b305->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b305->p + (0u & ~3u)), v6142, memory_order_relaxed) : 0u);
                            v6181 = v6180;
                        } else {
                            v6181 = 0u;
                        }
                        v6182 = simd_broadcast_first(v6181);
                        v6184 = uint(v6123 >> 24u);
                        v6186 = uint(v6098 + v1013);
                        v6195 = simd_prefix_exclusive_sum(v6141);
                        bool v6196 = (v6132 == 0u);
                        uint v6197 = uint(v6186 * 4u);
                        constant _Buf *_b306 = _BUF(v1044);
                        uint v6203 = ((ulong(v6197) + 4ul <= (_b306->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b306->p + (v6197 & ~3u)), v6127, memory_order_relaxed) : 0u);
                        if (v6196) {
                            v6294 = v6127;
                            v6295 = v6186;
                            v6296 = v6064;
                            v6297 = v6065;
                            v6298 = v6066;
                            v6299 = v6067;
                            v6300 = v6069;
                        } else {
                            uint v6205 = uint(v1059 << 6u);
                            uint v6206 = uint(v6205 + v972);
                            bool v6207 = (int(v968) > int(4294967295u));
                            v6208 = uint(v6182 + v6195);
                            uint v6209 = uint(v6127 & 2147483648u);
                            uint v6212 = uint(v6206 >> 4u);
                            uint v6213 = uint(v6209 | v6119);
                            uint v6216 = uint(v6184 << 21u);
                            uint v6218 = uint(v968 & 2147483647u);
                            v6220 = uint(v6213 | v6216);
                            uint v6223 = uint(v968 >> 10u);
                            bool v6225 = (v6070 && v6207);
                            bool v6226 = (v6071 ? false : v6225);
                            bool v6227 = (v932 && v6226);
                            bool v6228 = (v931 && v6227);
                            bool v6229 = (v554 && v6228);
                            bool v6230 = (v551 && v6229);
                            bool v6231 = (v124 && v6230);
                            v6232 = (v6231 ? v6212 : v1059);
                            uint v6233 = uint(v6223 & 2097152u);
                            v6236 = uint(v6108 << 16u);
                            uint v6237 = uint(v6233 | v6218);
                            uint v6240 = uint(v6186 << 22u);
                            uint v6243 = uint(v6186 << 14u);
                            uint v6245 = uint(v6243 & 4278190080u);
                            v6247 = uint(v6237 | v6240);
                            v6249 = uint(v6245 | v6232);
                            v46 = 0u;
                            v6250 = 0u;
                            while (true) {
                                uint v6256 = uint(v6250 << 6u);
                                v6257 = uint(v6256 | v6236);
                                v6258 = uint(v6250 + v6208);
                                uint v6259 = uint(v6250 + 1u);
                                bool v6260 = (v6259 == v6132);
                                uint v6261 = uint(v6258 * 16u);
                                uint v6262 = uint(v6261 + 12u);
                                constant _Buf *_b307 = _BUF(v1038);
                                _stc(_b307->p, _b307->meta, v6262, v6257);
                                uint v6269 = uint(v6261 + 4u);
                                constant _Buf *_b308 = _BUF(v1038);
                                _stc(_b308->p, _b308->meta, v6269, v6247);
                                constant _Buf *_b309 = _BUF(v1038);
                                _stc(_b309->p, _b309->meta, v6261, v6220);
                                uint v6275 = uint(v6261 + 8u);
                                constant _Buf *_b310 = _BUF(v1038);
                                _stc(_b310->p, _b310->meta, v6275, v6249);
                                uint v6277 = uint(v46 + 1u);
                                bool v6278 = (v6277 >= 4096u);
                                bool v6279 = (v6260 || v6278);
                                if (v6279) {
                                    v6294 = v6236;
                                    v6295 = v6232;
                                    v6296 = v6220;
                                    v6297 = v6247;
                                    v6298 = v6257;
                                    v6299 = v6258;
                                    v6300 = v6249;
                                } else {
                                    v46 = v6277;
                                    v6250 = v6259;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                }
                uint v6302 = uint(v6108 << 2u);
                v6303 = uint(v6302 + v1000);
                v6304 = uint(v6090 + 1u);
                bool v6305 = (v6304 >= v6094);
                constant _Buf *_b311 = _BUF(v1026);
                _stc(_b311->p, _b311->meta, v6303, v5078);
                if (v6305) {
                    v7060 = v6108;
                    v7061 = v6303;
                    v7062 = v6294;
                    v7063 = v6295;
                    v7064 = v6296;
                    v7065 = v6297;
                    v7066 = v6298;
                    v7067 = v6299;
                    v7068 = v6068;
                    v7069 = v6300;
                    v7089 = true;
                } else {
                    uint v6313 = uint(v1059 << 6u);
                    uint v6314 = uint(v6313 + v972);
                    v6315 = (int(v968) > int(4294967295u));
                    v6317 = uint(v6108 << 16u);
                    uint v6319 = uint(v968 >> 10u);
                    v6322 = uint(v6314 >> 4u);
                    uint v6323 = uint(v6319 & 2097152u);
                    uint v6325 = uint(v968 & 2147483647u);
                    v6327 = uint(v6323 | v6325);
                    v47 = 0u;
                    v6329 = v6304;
                    v6334 = v6295;
                    v6335 = v6296;
                    v6336 = v6297;
                    v6337 = v6298;
                    v6338 = v6299;
                    v6339 = v6300;
                    while (true) {
                        v6340 = uint(v6329 + v1018);
                        uint v6341 = uint(v6340 * 20u);
                        uint v6342 = uint(v6100 + v6341);
                        bool v6343 = (v6340 >= v980);
                        constant _Buf *_b312 = _BUF(v1026);
                        uint v6349 = ((ulong(v6342) + 4ul <= (_b312->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b312->p + (v6342 & ~3u)), 1u, memory_order_relaxed) : 0u);
                        if (v6343) {
                            v6505 = 1u;
                            v6506 = v6334;
                            v6507 = v6335;
                            v6508 = v6336;
                            v6509 = v6337;
                            v6510 = v6338;
                            v6511 = v6339;
                        } else {
                            uint v6350 = uint(v6340 * 12u);
                            uint v6351 = uint(v6350 + v976);
                            constant _Buf *_b313 = _BUF(v94);
                            _U4 v6358 = _U4{_ldc(_b313->p, _b313->meta, v6351), 0u, 0u, 0u};
                            float v6359 = as_type<float>(v6358.x);
                            v6360 = as_type<uint>(v6359);
                            uint v6361 = uint(v6351 + 4u);
                            constant _Buf *_b314 = _BUF(v94);
                            _U4 v6362 = _U4{_ldc(_b314->p, _b314->meta, v6361), 0u, 0u, 0u};
                            float v6363 = as_type<float>(v6362.x);
                            v6364 = as_type<uint>(v6363);
                            uint v6365 = uint(v6351 + 8u);
                            constant _Buf *_b315 = _BUF(v94);
                            _U4 v6366 = _U4{_ldc(_b315->p, _b315->meta, v6365), 0u, 0u, 0u};
                            float v6367 = as_type<float>(v6366.x);
                            v6368 = as_type<uint>(v6367);
                            v6373 = uint(v6364 & 16777215u);
                            bool v6375 = (v6360 == 0u);
                            if (v6375) {
                                uint v6493 = uint(v6340 << 4u);
                                uint v6495 = uint(v6493 + v963);
                                constant _Buf *_b316 = _BUF(v1026);
                                uint v6501 = ((ulong(v6495) + 4ul <= (_b316->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b316->p + (v6495 & ~3u)), v6373, memory_order_relaxed) : 0u);
                                v6505 = v6373;
                                v6506 = v6334;
                                v6507 = v6335;
                                v6508 = v6336;
                                v6509 = v6337;
                                v6510 = v6338;
                                v6511 = v6339;
                            } else {
                                v6377 = simd_sum(v6373);
                                uint v6378 = uint(v1165 & 31u);
                                uint v6379 = uint(1u << v6378);
                                uint v6380 = uint(v6379 - 1u);
                                bool v6381 = (v1165 >= 32u);
                                uint v6382 = (v6381 ? 4294967295u : v6380);
                                uint v6384 = popcount(v6382);
                                _U4 v6386 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                uint v6387 = v6386.x;
                                uint v6390 = (v6381 ? 0u : v6387);
                                uint v6391 = (v6381 ? v6387 : 0u);
                                uint v6392 = _fbl(v6390);
                                uint v6393 = _fbl(v6391);
                                uint v6394 = uint(v6393 + 32u);
                                bool v6395 = (v6391 == 0u);
                                uint v6396 = (v6395 ? v6393 : v6394);
                                bool v6397 = (v6390 != 0u);
                                uint v6398 = (v6397 ? v6392 : v6396);
                                uint v6399 = uint(v1165 - 32u);
                                bool v6400 = (v1165 < 32u);
                                uint v6401 = (v6400 ? 0u : v6399);
                                uint v6402 = uint(v6401 & 31u);
                                uint v6403 = uint(1u << v6402);
                                uint v6404 = uint(v6403 - 1u);
                                bool v6405 = (v6401 >= 32u);
                                uint v6406 = (v6405 ? 4294967295u : v6404);
                                uint v6408 = popcount(v6406);
                                uint v6409 = uint(v6408 + v6384);
                                bool v6410 = (v6398 == v6409);
                                if (v6410) {
                                    constant _Buf *_b317 = _BUF(v1032);
                                    uint v6415 = ((ulong(0u) + 4ul <= (_b317->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b317->p + (0u & ~3u)), v6377, memory_order_relaxed) : 0u);
                                    v6416 = v6415;
                                } else {
                                    v6416 = 0u;
                                }
                                v6417 = simd_broadcast_first(v6416);
                                v6419 = uint(v6364 >> 24u);
                                v6421 = uint(v6340 + v1013);
                                v6424 = simd_prefix_exclusive_sum(v6373);
                                bool v6425 = (v6373 == 0u);
                                uint v6426 = uint(v6421 * 4u);
                                constant _Buf *_b318 = _BUF(v1044);
                                uint v6432 = ((ulong(v6426) + 4ul <= (_b318->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b318->p + (v6426 & ~3u)), v6368, memory_order_relaxed) : 0u);
                                if (v6425) {
                                    v6505 = v6424;
                                    v6506 = v6368;
                                    v6507 = v6421;
                                    v6508 = v6336;
                                    v6509 = v6337;
                                    v6510 = v6338;
                                    v6511 = v6339;
                                } else {
                                    bool v6433 = (v6070 && v6315);
                                    bool v6434 = (v6071 ? false : v6433);
                                    bool v6435 = (v932 && v6434);
                                    bool v6436 = (v931 && v6435);
                                    bool v6437 = (v554 && v6436);
                                    bool v6438 = (v551 && v6437);
                                    bool v6439 = (v124 && v6438);
                                    v6440 = (v6439 ? v6322 : v1059);
                                    uint v6441 = uint(v6368 & 2147483648u);
                                    uint v6444 = uint(v6421 << 14u);
                                    uint v6446 = uint(v6441 | v6360);
                                    uint v6448 = uint(v6444 & 4278190080u);
                                    v6450 = uint(v6417 + v6424);
                                    v6451 = uint(v6448 | v6440);
                                    uint v6453 = uint(v6421 << 22u);
                                    uint v6456 = uint(v6419 << 21u);
                                    v6458 = uint(v6327 | v6453);
                                    v6460 = uint(v6446 | v6456);
                                    v48 = 0u;
                                    v6462 = 0u;
                                    while (true) {
                                        uint v6468 = uint(v6462 << 6u);
                                        v6469 = uint(v6468 | v6317);
                                        v6470 = uint(v6462 + v6450);
                                        uint v6471 = uint(v6462 + 1u);
                                        bool v6472 = (v6471 == v6373);
                                        uint v6473 = uint(v6470 * 16u);
                                        uint v6474 = uint(v6473 + 12u);
                                        constant _Buf *_b319 = _BUF(v1038);
                                        _stc(_b319->p, _b319->meta, v6474, v6469);
                                        uint v6481 = uint(v6473 + 4u);
                                        constant _Buf *_b320 = _BUF(v1038);
                                        _stc(_b320->p, _b320->meta, v6481, v6458);
                                        constant _Buf *_b321 = _BUF(v1038);
                                        _stc(_b321->p, _b321->meta, v6473, v6460);
                                        uint v6487 = uint(v6473 + 8u);
                                        constant _Buf *_b322 = _BUF(v1038);
                                        _stc(_b322->p, _b322->meta, v6487, v6451);
                                        uint v6489 = uint(v48 + 1u);
                                        bool v6490 = (v6489 >= 4096u);
                                        bool v6491 = (v6472 || v6490);
                                        if (v6491) {
                                            v6505 = v6450;
                                            v6506 = v6440;
                                            v6507 = v6460;
                                            v6508 = v6458;
                                            v6509 = v6469;
                                            v6510 = v6470;
                                            v6511 = v6451;
                                        } else {
                                            v48 = v6489;
                                            v6462 = v6471;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v6512 = uint(v6329 + 1u);
                        bool v6513 = (v6512 == v6094);
                        uint v6514 = uint(v47 + 1u);
                        bool v6515 = (v6514 >= 4096u);
                        bool v6516 = (v6513 || v6515);
                        if (v6516) {
                            v7060 = v6317;
                            v7061 = v6322;
                            v7062 = v6505;
                            v7063 = v6506;
                            v7064 = v6507;
                            v7065 = v6508;
                            v7066 = v6509;
                            v7067 = v6510;
                            v7068 = v6068;
                            v7069 = v6511;
                            v7089 = true;
                        } else {
                            v47 = v6514;
                            v6329 = v6512;
                            v6334 = v6506;
                            v6335 = v6507;
                            v6336 = v6508;
                            v6337 = v6509;
                            v6338 = v6510;
                            v6339 = v6511;
                            continue;
                        }
                        break;
                    }
                }
            }
        } else {
            v6517 = (v1000 == 4294967295u);
            uint v6519 = uint(v1059 << 6u);
            uint v6520 = uint(v6519 + v972);
            v6521 = uint(v991 + 4u);
            v6522 = (int(v968) > int(4294967295u));
            uint v6524 = uint(v968 >> 10u);
            v6527 = uint(v6520 >> 4u);
            uint v6528 = uint(v6524 & 2097152u);
            uint v6530 = uint(v968 & 2147483647u);
            v6532 = uint(v6528 | v6530);
            v6534 = reverse_bits(1u);
            v6584 = 0u;
            v6588 = v6061;
            v6589 = v6062;
            v6590 = v6063;
            v6591 = v6064;
            v6592 = v6065;
            v6593 = v6066;
            v6594 = v6067;
            v6595 = v6068;
            v6596 = v6069;
            while (true) {
                constant _Buf *_b323 = _BUF(v94);
                _U4 v6603 = _U4{_ldc(_b323->p, _b323->meta, v565), 0u, 0u, 0u};
                float v6604 = as_type<float>(v6603.x);
                uint v6605 = as_type<uint>(v6604);
                uint v6606 = uint(v565 + 4u);
                constant _Buf *_b324 = _BUF(v94);
                _U4 v6607 = _U4{_ldc(_b324->p, _b324->meta, v6606), 0u, 0u, 0u};
                float v6608 = as_type<float>(v6607.x);
                uint v6609 = as_type<uint>(v6608);
                v6610 = uint(v6584 * v958);
                v6611 = uint(v6605 + v6610);
                v6612 = uint(v6609 + v6610);
                bool v6613 = (v6612 <= v6611);
                bool v6614 = (v6517 || v6613);
                if (v6614) {
                    v54 = 0u;
                    v6994 = v6584;
                    v6998 = v6588;
                    v6999 = v6589;
                    v7000 = v6590;
                    v7001 = v6591;
                    v7002 = v6592;
                    v7003 = v6593;
                    v7004 = v6594;
                    v7005 = v6595;
                    v7006 = v6596;
                } else {
                    v6615 = uint(v6611 + v1018);
                    uint v6616 = uint(v6615 * 20u);
                    uint v6617 = uint(v6521 + v6616);
                    constant _Buf *_b325 = _BUF(v1026);
                    v6623 = ((ulong(v6617) + 4ul <= (_b325->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b325->p + (v6617 & ~3u)), 1u, memory_order_relaxed) : 0u);
                    v6624 = uint(v6615 - v6610);
                    bool v6625 = (v6624 >= v980);
                    if (v6625) {
                        v6784 = v6590;
                        v6785 = v6591;
                        v6786 = v6592;
                        v6787 = v6593;
                        v6788 = v6594;
                        v6789 = v6595;
                    } else {
                        uint v6626 = uint(v6624 * 12u);
                        uint v6627 = uint(v6626 + v976);
                        constant _Buf *_b326 = _BUF(v94);
                        _U4 v6634 = _U4{_ldc(_b326->p, _b326->meta, v6627), 0u, 0u, 0u};
                        float v6635 = as_type<float>(v6634.x);
                        v6636 = as_type<uint>(v6635);
                        uint v6637 = uint(v6627 + 4u);
                        constant _Buf *_b327 = _BUF(v94);
                        _U4 v6638 = _U4{_ldc(_b327->p, _b327->meta, v6637), 0u, 0u, 0u};
                        float v6639 = as_type<float>(v6638.x);
                        v6640 = as_type<uint>(v6639);
                        uint v6641 = uint(v6627 + 8u);
                        constant _Buf *_b328 = _BUF(v94);
                        _U4 v6642 = _U4{_ldc(_b328->p, _b328->meta, v6641), 0u, 0u, 0u};
                        float v6643 = as_type<float>(v6642.x);
                        v6644 = as_type<uint>(v6643);
                        v6649 = uint(v6640 & 16777215u);
                        bool v6651 = (v6636 == 0u);
                        if (v6651) {
                            uint v6771 = uint(v6615 << 4u);
                            uint v6773 = uint(v6771 + v963);
                            constant _Buf *_b329 = _BUF(v1026);
                            uint v6779 = ((ulong(v6773) + 4ul <= (_b329->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b329->p + (v6773 & ~3u)), v6649, memory_order_relaxed) : 0u);
                            v6784 = v6590;
                            v6785 = v6591;
                            v6786 = v6592;
                            v6787 = v6593;
                            v6788 = v6594;
                            v6789 = v6595;
                        } else {
                            v6653 = simd_sum(v6649);
                            uint v6654 = uint(v1165 & 31u);
                            uint v6655 = uint(1u << v6654);
                            uint v6656 = uint(v6655 - 1u);
                            bool v6657 = (v1165 >= 32u);
                            uint v6658 = (v6657 ? 4294967295u : v6656);
                            uint v6660 = popcount(v6658);
                            _U4 v6662 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                            uint v6663 = v6662.x;
                            uint v6666 = (v6657 ? 0u : v6663);
                            uint v6667 = (v6657 ? v6663 : 0u);
                            uint v6668 = _fbl(v6666);
                            uint v6669 = _fbl(v6667);
                            uint v6670 = uint(v6669 + 32u);
                            bool v6671 = (v6667 == 0u);
                            uint v6672 = (v6671 ? v6669 : v6670);
                            bool v6673 = (v6666 != 0u);
                            uint v6674 = (v6673 ? v6668 : v6672);
                            uint v6675 = uint(v1165 - 32u);
                            bool v6676 = (v1165 < 32u);
                            uint v6677 = (v6676 ? 0u : v6675);
                            uint v6678 = uint(v6677 & 31u);
                            uint v6679 = uint(1u << v6678);
                            uint v6680 = uint(v6679 - 1u);
                            bool v6681 = (v6677 >= 32u);
                            uint v6682 = (v6681 ? 4294967295u : v6680);
                            uint v6684 = popcount(v6682);
                            uint v6685 = uint(v6684 + v6660);
                            bool v6686 = (v6674 == v6685);
                            if (v6686) {
                                constant _Buf *_b330 = _BUF(v1032);
                                uint v6691 = ((ulong(0u) + 4ul <= (_b330->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b330->p + (0u & ~3u)), v6653, memory_order_relaxed) : 0u);
                                v6692 = v6691;
                            } else {
                                v6692 = 0u;
                            }
                            v6693 = simd_broadcast_first(v6692);
                            v6695 = uint(v6640 >> 24u);
                            v6697 = uint(v6615 + v1013);
                            v6700 = simd_prefix_exclusive_sum(v6649);
                            bool v6701 = (v6649 == 0u);
                            uint v6702 = uint(v6697 * 4u);
                            constant _Buf *_b331 = _BUF(v1044);
                            uint v6708 = ((ulong(v6702) + 4ul <= (_b331->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b331->p + (v6702 & ~3u)), v6644, memory_order_relaxed) : 0u);
                            if (v6701) {
                                v6784 = v6644;
                                v6785 = v6697;
                                v6786 = v6592;
                                v6787 = v6593;
                                v6788 = v6594;
                                v6789 = v6595;
                            } else {
                                bool v6709 = (v6070 && v6522);
                                bool v6710 = (v6071 ? false : v6709);
                                bool v6711 = (v932 && v6710);
                                bool v6712 = (v931 && v6711);
                                bool v6713 = (v554 && v6712);
                                bool v6714 = (v551 && v6713);
                                bool v6715 = (v124 && v6714);
                                uint v6716 = (v6715 ? v6527 : v1059);
                                uint v6717 = uint(v6644 & v6534);
                                uint v6720 = uint(v6697 << 14u);
                                uint v6722 = uint(v6717 | v6636);
                                uint v6724 = uint(v6720 & 4278190080u);
                                v6726 = uint(v6693 + v6700);
                                v6727 = uint(v6724 | v6716);
                                v6729 = uint(v6623 << 16u);
                                uint v6731 = uint(v6697 << 22u);
                                uint v6734 = uint(v6695 << 21u);
                                v6736 = uint(v6532 | v6731);
                                v6738 = uint(v6722 | v6734);
                                v51 = 0u;
                                v6740 = 0u;
                                while (true) {
                                    uint v6746 = uint(v6740 << 6u);
                                    v6747 = uint(v6746 | v6729);
                                    v6748 = uint(v6740 + v6726);
                                    uint v6749 = uint(v6740 + 1u);
                                    bool v6750 = (v6749 == v6649);
                                    uint v6751 = uint(v6748 * 16u);
                                    uint v6752 = uint(v6751 + 12u);
                                    constant _Buf *_b332 = _BUF(v1038);
                                    _stc(_b332->p, _b332->meta, v6752, v6747);
                                    uint v6759 = uint(v6751 + 4u);
                                    constant _Buf *_b333 = _BUF(v1038);
                                    _stc(_b333->p, _b333->meta, v6759, v6736);
                                    constant _Buf *_b334 = _BUF(v1038);
                                    _stc(_b334->p, _b334->meta, v6751, v6738);
                                    uint v6765 = uint(v6751 + 8u);
                                    constant _Buf *_b335 = _BUF(v1038);
                                    _stc(_b335->p, _b335->meta, v6765, v6727);
                                    uint v6767 = uint(v51 + 1u);
                                    bool v6768 = (v6767 >= 4096u);
                                    bool v6769 = (v6750 || v6768);
                                    if (v6769) {
                                        v6784 = v6727;
                                        v6785 = v6729;
                                        v6786 = v6738;
                                        v6787 = v6736;
                                        v6788 = v6747;
                                        v6789 = v6748;
                                    } else {
                                        v51 = v6767;
                                        v6740 = v6749;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    uint v6790 = uint(v6584 * v122);
                    v6791 = uint(v6611 + 1u);
                    uint v6792 = uint(v6790 + v6623);
                    bool v6793 = (v6791 >= v6612);
                    uint v6795 = uint(v6792 << 2u);
                    v6796 = uint(v6795 + v1000);
                    constant _Buf *_b336 = _BUF(v1026);
                    _stc(_b336->p, _b336->meta, v6796, v5078);
                    if (v6793) {
                        v54 = 0u;
                        v6994 = v6584;
                        v6998 = v6623;
                        v6999 = v6796;
                        v7000 = v6784;
                        v7001 = v6785;
                        v7002 = v6786;
                        v7003 = v6787;
                        v7004 = v6788;
                        v7005 = v6789;
                        v7006 = v6596;
                    } else {
                        v6804 = uint(v6623 << 16u);
                        v52 = 0u;
                        v6805 = v6791;
                        v6810 = v6784;
                        v6811 = v6785;
                        v6812 = v6786;
                        v6813 = v6787;
                        v6814 = v6788;
                        v6815 = v6596;
                        while (true) {
                            v6816 = uint(v6805 + v1018);
                            uint v6817 = uint(v6816 * 20u);
                            uint v6818 = uint(v6521 + v6817);
                            constant _Buf *_b337 = _BUF(v1026);
                            uint v6824 = ((ulong(v6818) + 4ul <= (_b337->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b337->p + (v6818 & ~3u)), 1u, memory_order_relaxed) : 0u);
                            v6825 = uint(v6816 - v6610);
                            bool v6826 = (v6825 >= v980);
                            if (v6826) {
                                v6982 = 1u;
                                v6983 = v6810;
                                v6984 = v6811;
                                v6985 = v6812;
                                v6986 = v6813;
                                v6987 = v6814;
                                v6988 = v6815;
                            } else {
                                uint v6827 = uint(v6825 * 12u);
                                uint v6828 = uint(v6827 + v976);
                                constant _Buf *_b338 = _BUF(v94);
                                _U4 v6835 = _U4{_ldc(_b338->p, _b338->meta, v6828), 0u, 0u, 0u};
                                float v6836 = as_type<float>(v6835.x);
                                v6837 = as_type<uint>(v6836);
                                uint v6838 = uint(v6828 + 4u);
                                constant _Buf *_b339 = _BUF(v94);
                                _U4 v6839 = _U4{_ldc(_b339->p, _b339->meta, v6838), 0u, 0u, 0u};
                                float v6840 = as_type<float>(v6839.x);
                                v6841 = as_type<uint>(v6840);
                                uint v6842 = uint(v6828 + 8u);
                                constant _Buf *_b340 = _BUF(v94);
                                _U4 v6843 = _U4{_ldc(_b340->p, _b340->meta, v6842), 0u, 0u, 0u};
                                float v6844 = as_type<float>(v6843.x);
                                v6845 = as_type<uint>(v6844);
                                v6850 = uint(v6841 & 16777215u);
                                bool v6852 = (v6837 == 0u);
                                if (v6852) {
                                    uint v6970 = uint(v6816 << 4u);
                                    uint v6972 = uint(v6970 + v963);
                                    constant _Buf *_b341 = _BUF(v1026);
                                    uint v6978 = ((ulong(v6972) + 4ul <= (_b341->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b341->p + (v6972 & ~3u)), v6850, memory_order_relaxed) : 0u);
                                    v6982 = v6850;
                                    v6983 = v6810;
                                    v6984 = v6811;
                                    v6985 = v6812;
                                    v6986 = v6813;
                                    v6987 = v6814;
                                    v6988 = v6815;
                                } else {
                                    v6854 = simd_sum(v6850);
                                    uint v6855 = uint(v1165 & 31u);
                                    uint v6856 = uint(1u << v6855);
                                    uint v6857 = uint(v6856 - 1u);
                                    bool v6858 = (v1165 >= 32u);
                                    uint v6859 = (v6858 ? 4294967295u : v6857);
                                    uint v6861 = popcount(v6859);
                                    _U4 v6863 = _U4{uint(ulong(simd_ballot(true))), 0u, 0u, 0u};
                                    uint v6864 = v6863.x;
                                    uint v6867 = (v6858 ? 0u : v6864);
                                    uint v6868 = (v6858 ? v6864 : 0u);
                                    uint v6869 = _fbl(v6867);
                                    uint v6870 = _fbl(v6868);
                                    uint v6871 = uint(v6870 + 32u);
                                    bool v6872 = (v6868 == 0u);
                                    uint v6873 = (v6872 ? v6870 : v6871);
                                    bool v6874 = (v6867 != 0u);
                                    uint v6875 = (v6874 ? v6869 : v6873);
                                    uint v6876 = uint(v1165 - 32u);
                                    bool v6877 = (v1165 < 32u);
                                    uint v6878 = (v6877 ? 0u : v6876);
                                    uint v6879 = uint(v6878 & 31u);
                                    uint v6880 = uint(1u << v6879);
                                    uint v6881 = uint(v6880 - 1u);
                                    bool v6882 = (v6878 >= 32u);
                                    uint v6883 = (v6882 ? 4294967295u : v6881);
                                    uint v6885 = popcount(v6883);
                                    uint v6886 = uint(v6885 + v6861);
                                    bool v6887 = (v6875 == v6886);
                                    if (v6887) {
                                        constant _Buf *_b342 = _BUF(v1032);
                                        uint v6892 = ((ulong(0u) + 4ul <= (_b342->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b342->p + (0u & ~3u)), v6854, memory_order_relaxed) : 0u);
                                        v6893 = v6892;
                                    } else {
                                        v6893 = 0u;
                                    }
                                    v6894 = simd_broadcast_first(v6893);
                                    v6896 = uint(v6841 >> 24u);
                                    v6898 = uint(v6816 + v1013);
                                    v6901 = simd_prefix_exclusive_sum(v6850);
                                    bool v6902 = (v6850 == 0u);
                                    uint v6903 = uint(v6898 * 4u);
                                    constant _Buf *_b343 = _BUF(v1044);
                                    uint v6909 = ((ulong(v6903) + 4ul <= (_b343->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b343->p + (v6903 & ~3u)), v6845, memory_order_relaxed) : 0u);
                                    if (v6902) {
                                        v6982 = v6901;
                                        v6983 = v6845;
                                        v6984 = v6898;
                                        v6985 = v6812;
                                        v6986 = v6813;
                                        v6987 = v6814;
                                        v6988 = v6815;
                                    } else {
                                        bool v6910 = (v6070 && v6522);
                                        bool v6911 = (v6071 ? false : v6910);
                                        bool v6912 = (v932 && v6911);
                                        bool v6913 = (v931 && v6912);
                                        bool v6914 = (v554 && v6913);
                                        bool v6915 = (v551 && v6914);
                                        bool v6916 = (v124 && v6915);
                                        v6917 = (v6916 ? v6527 : v1059);
                                        uint v6918 = uint(v6845 & v6534);
                                        uint v6921 = uint(v6898 << 14u);
                                        uint v6923 = uint(v6918 | v6837);
                                        uint v6925 = uint(v6921 & 4278190080u);
                                        v6927 = uint(v6894 + v6901);
                                        v6928 = uint(v6925 | v6917);
                                        uint v6930 = uint(v6898 << 22u);
                                        uint v6933 = uint(v6896 << 21u);
                                        v6935 = uint(v6532 | v6930);
                                        v6937 = uint(v6923 | v6933);
                                        v53 = 0u;
                                        v6939 = 0u;
                                        while (true) {
                                            uint v6945 = uint(v6939 << 6u);
                                            v6946 = uint(v6945 | v6804);
                                            v6947 = uint(v6939 + v6927);
                                            uint v6948 = uint(v6939 + 1u);
                                            bool v6949 = (v6948 == v6850);
                                            uint v6950 = uint(v6947 * 16u);
                                            uint v6951 = uint(v6950 + 12u);
                                            constant _Buf *_b344 = _BUF(v1038);
                                            _stc(_b344->p, _b344->meta, v6951, v6946);
                                            uint v6958 = uint(v6950 + 4u);
                                            constant _Buf *_b345 = _BUF(v1038);
                                            _stc(_b345->p, _b345->meta, v6958, v6935);
                                            constant _Buf *_b346 = _BUF(v1038);
                                            _stc(_b346->p, _b346->meta, v6950, v6937);
                                            uint v6964 = uint(v6950 + 8u);
                                            constant _Buf *_b347 = _BUF(v1038);
                                            _stc(_b347->p, _b347->meta, v6964, v6928);
                                            uint v6966 = uint(v53 + 1u);
                                            bool v6967 = (v6966 >= 4096u);
                                            bool v6968 = (v6949 || v6967);
                                            if (v6968) {
                                                v6982 = v6927;
                                                v6983 = v6917;
                                                v6984 = v6937;
                                                v6985 = v6935;
                                                v6986 = v6946;
                                                v6987 = v6947;
                                                v6988 = v6928;
                                            } else {
                                                v53 = v6966;
                                                v6939 = v6948;
                                                continue;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            uint v6989 = uint(v6805 + 1u);
                            bool v6990 = (v6989 == v6612);
                            uint v6991 = uint(v52 + 1u);
                            bool v6992 = (v6991 >= 4096u);
                            bool v6993 = (v6990 || v6992);
                            if (v6993) {
                                v54 = 0u;
                                v6994 = v6584;
                                v6998 = v6804;
                                v6999 = v6982;
                                v7000 = v6983;
                                v7001 = v6984;
                                v7002 = v6985;
                                v7003 = v6986;
                                v7004 = v6987;
                                v7005 = v6789;
                                v7006 = v6988;
                            } else {
                                v52 = v6991;
                                v6805 = v6989;
                                v6810 = v6983;
                                v6811 = v6984;
                                v6812 = v6985;
                                v6813 = v6986;
                                v6814 = v6987;
                                v6815 = v6988;
                                continue;
                            }
                            break;
                        }
                    }
                }
                while (true) {
                    v7007 = uint(v6994 + 1u);
                    bool v7008 = (v7007 == 4u);
                    if (v7008) {
                        v7060 = v6527;
                        v7061 = v6998;
                        v7062 = v6999;
                        v7063 = v7000;
                        v7064 = v7001;
                        v7065 = v7002;
                        v7066 = v7003;
                        v7067 = v7004;
                        v7068 = v7005;
                        v7069 = v7006;
                        v7089 = true;
                    } else {
                        uint v7022 = uint(int(v6994) >> 31u);
                        ulong v7024 = ulong(v6994);
                        ulong v7025 = ulong(v7022);
                        ulong v7026 = ulong(v7025 << 32ul);
                        ulong v7027 = ulong(v7024 | v7026);
                        ulong v7030 = ulong(v7027 << 2ul);
                        uint v7031 = uint(v7030);
                        uint v7036 = uint(v7031 + 20048u);
                        uint v7047 = uint(v7036 - 20048u);
                        uint v7048 = uint(v7047 >> 2u);
                        bool v7049 = (v7048 > 43u);
                        uint v7050 = (v7049 ? 43u : v7048);
                        uint v7052 = _g1[v7050];
                        bool v7053 = (v7052 == 0u);
                        uint v7054 = uint(v54 + 1u);
                        bool v7055 = (v7054 < 4096u);
                        bool v7056 = (v7053 && v7055);
                        if (v7056) {
                            v54 = v7054;
                            v6994 = v7007;
                            continue;
                        } else {
                            v6584 = v7007;
                            v6588 = v6998;
                            v6589 = v6999;
                            v6590 = v7000;
                            v6591 = v7001;
                            v6592 = v7002;
                            v6593 = v7003;
                            v6594 = v7004;
                            v6595 = v7005;
                            v6596 = v7006;
                            _jmp = 694u; break;
                        }
                    }
                    break;
                }
                if (_jmp == 694u) { _jmp = 0u; continue; }
                break;
            }
        }
    }
    v7070 = (2u == v927);
    uint v7071 = uint(v163 & 2u);
    bool v7073 = (v7071 == 0u);
    if (v7073) {
        constant _Buf *_b348 = _BUF(v94);
        _U4 v7080 = _U4{_ldc(_b348->p, _b348->meta, v566), 0u, 0u, 0u};
        float v7081 = as_type<float>(v7080.x);
        v7082 = as_type<uint>(v7081);
        uint v7083 = uint(v566 + 4u);
        constant _Buf *_b349 = _BUF(v94);
        _U4 v7084 = _U4{_ldc(_b349->p, _b349->meta, v7083), 0u, 0u, 0u};
        float v7085 = as_type<float>(v7084.x);
        v7086 = as_type<uint>(v7085);
        bool v7087 = (v7086 <= v7082);
        bool v7088 = (v1004 == 4294967295u);
        bool v7090 = (v7087 || v7088);
        bool v7091 = (v7070 && v7090);
        bool v7092 = (v7089 ? false : v7091);
        bool v7093 = (v6071 ? false : v7092);
        bool v7094 = (v932 && v7093);
        bool v7095 = (v931 && v7094);
        bool v7096 = (v554 && v7095);
        bool v7097 = (v551 && v7096);
        bool v7098 = (v124 && v7097);
        if (v7098) {
        } else {
            v7099 = uint(v7082 + v1018);
            bool v7100 = (v7089 ? false : v7070);
            bool v7101 = (v6071 ? false : v7100);
            bool v7102 = (v932 && v7101);
            bool v7103 = (v931 && v7102);
            bool v7104 = (v554 && v7103);
            bool v7105 = (v551 && v7104);
            v7106 = (v124 && v7105);
            v7107 = (v7106 ? 1u : v927);
            uint v7108 = uint(v7099 * 20u);
            v7109 = uint(v991 + 4u);
            v7110 = uint(v7109 + v7108);
            v7111 = (v7099 >= v980);
            if (v7106) {
                constant _Buf *_b350 = _BUF(v1026);
                uint v7117 = ((ulong(v7110) + 4ul <= (_b350->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b350->p + (v7110 & ~3u)), v7107, memory_order_relaxed) : 0u);
                v7118 = v7117;
            } else {
                v7118 = v7107;
            }
            if (v7111) {
                v7404 = v7060;
                v7405 = v7061;
                v7406 = v7062;
                v7407 = v7063;
                v7408 = v7064;
                v7409 = v7065;
            } else {
                uint v7119 = uint(v7099 * 12u);
                uint v7120 = uint(v7119 + v976);
                constant _Buf *_b351 = _BUF(v94);
                _U4 v7127 = _U4{_ldc(_b351->p, _b351->meta, v7120), 0u, 0u, 0u};
                float v7128 = as_type<float>(v7127.x);
                v7129 = as_type<uint>(v7128);
                uint v7130 = uint(v7120 + 4u);
                constant _Buf *_b352 = _BUF(v94);
                _U4 v7131 = _U4{_ldc(_b352->p, _b352->meta, v7130), 0u, 0u, 0u};
                float v7132 = as_type<float>(v7131.x);
                v7133 = as_type<uint>(v7132);
                uint v7134 = uint(v7120 + 8u);
                constant _Buf *_b353 = _BUF(v94);
                _U4 v7135 = _U4{_ldc(_b353->p, _b353->meta, v7134), 0u, 0u, 0u};
                float v7136 = as_type<float>(v7135.x);
                v7137 = as_type<uint>(v7136);
                v7142 = uint(v7133 & 16777215u);
                bool v7144 = (v7129 == 0u);
                if (v7144) {
                    v7389 = (v7106 ? v7142 : v7060);
                    uint v7391 = uint(v7099 << 4u);
                    v7393 = uint(v7391 + v963);
                    if (v7106) {
                        constant _Buf *_b354 = _BUF(v1026);
                        uint v7399 = ((ulong(v7393) + 4ul <= (_b354->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b354->p + (v7393 & ~3u)), v7389, memory_order_relaxed) : 0u);
                    } else {
                    }
                    v7404 = v7389;
                    v7405 = v7061;
                    v7406 = v7062;
                    v7407 = v7063;
                    v7408 = v7064;
                    v7409 = v7065;
                } else {
                    v7153 = (v7106 ? v7142 : 0u);
                    v7154 = simd_sum(v7153);
                    uint v7155 = uint(v1165 & 31u);
                    uint v7156 = uint(1u << v7155);
                    uint v7157 = uint(v7156 - 1u);
                    bool v7158 = (v1165 >= 32u);
                    uint v7159 = (v7158 ? 4294967295u : v7157);
                    uint v7161 = popcount(v7159);
                    uint v7163 = (v7106 ? v7161 : v7060);
                    _U4 v7164 = _U4{uint(ulong(simd_ballot(v7106))), 0u, 0u, 0u};
                    uint v7165 = v7164.x;
                    uint v7168 = (v7158 ? 0u : v7165);
                    uint v7169 = (v7158 ? v7165 : 0u);
                    uint v7170 = _fbl(v7168);
                    uint v7171 = _fbl(v7169);
                    uint v7172 = uint(v7171 + 32u);
                    bool v7173 = (v7169 == 0u);
                    uint v7174 = (v7173 ? v7171 : v7172);
                    bool v7175 = (v7168 != 0u);
                    uint v7176 = (v7175 ? v7170 : v7174);
                    uint v7177 = uint(v1165 - 32u);
                    bool v7178 = (v1165 < 32u);
                    uint v7179 = (v7178 ? 0u : v7177);
                    uint v7180 = uint(v7179 & 31u);
                    uint v7181 = uint(1u << v7180);
                    uint v7182 = uint(v7181 - 1u);
                    bool v7183 = (v7179 >= 32u);
                    uint v7184 = (v7183 ? 4294967295u : v7182);
                    uint v7186 = popcount(v7184);
                    uint v7187 = uint(v7186 + v7163);
                    uint v7188 = (v7106 ? v7187 : v7061);
                    v7189 = (v7106 ? 0u : v7060);
                    bool v7190 = (v7176 == v7188);
                    bool v7191 = (v7190 != true);
                    bool v7192 = (v7070 ? v7191 : true);
                    bool v7193 = (v7089 || v7192);
                    bool v7194 = (v6071 || v7193);
                    bool v7195 = (v932 ? v7194 : true);
                    bool v7196 = (v931 ? v7195 : true);
                    bool v7197 = (v554 ? v7196 : true);
                    bool v7198 = (v551 ? v7197 : true);
                    bool v7199 = (v124 ? v7198 : true);
                    if (v7199) {
                        v7205 = v7189;
                    } else {
                        constant _Buf *_b355 = _BUF(v1032);
                        uint v7204 = ((ulong(0u) + 4ul <= (_b355->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b355->p + (0u & ~3u)), v7154, memory_order_relaxed) : 0u);
                        v7205 = v7204;
                    }
                    uint v7213 = simd_broadcast_first(v7205);
                    _U4 v7214 = _U4{uint(ulong(simd_ballot(v7106))), 0u, 0u, 0u};
                    uint v7215 = v7214.x;
                    uint v7216 = v7214.y;
                    uint v7217 = _fbl(v7215);
                    uint v7218 = _fbl(v7216);
                    uint v7219 = uint(v7218 + 32u);
                    bool v7220 = (v7215 != 0u);
                    bool v7221 = (v7216 != 0u);
                    bool v7222 = (v7220 || v7221);
                    uint v7223 = (v7220 ? v7217 : v7219);
                    uint v7224 = _lane;
                    uint v7225 = (v7222 ? v7223 : v7224);
                    uint v7226 = simd_shuffle(v7205, ushort(v7225));
                    v7227 = (v7222 ? v7226 : v7213);
                    v7229 = uint(v7133 >> 24u);
                    v7231 = uint(v7099 + v1013);
                    uint v7235 = simd_prefix_exclusive_sum(v7153);
                    v7236 = (v7106 ? v7137 : v7061);
                    v7237 = (v7106 ? v7231 : v7062);
                    v7238 = (v7106 ? v7235 : v7205);
                    v7239 = (v7142 == 0u);
                    v7240 = uint(v7237 * 4u);
                    if (v7106) {
                        constant _Buf *_b356 = _BUF(v1044);
                        uint v7246 = ((ulong(v7240) + 4ul <= (_b356->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b356->p + (v7240 & ~3u)), v7236, memory_order_relaxed) : 0u);
                    } else {
                    }
                    if (v7239) {
                        v7404 = v7238;
                        v7405 = v7236;
                        v7406 = v7237;
                        v7407 = v7063;
                        v7408 = v7064;
                        v7409 = v7065;
                    } else {
                        uint v7256 = uint(v1059 << 6u);
                        uint v7257 = uint(v7256 + v972);
                        uint v7258 = (v7106 ? v7257 : v7062);
                        bool v7259 = (int(v968) > int(4294967295u));
                        uint v7260 = uint(v7227 + v7238);
                        v7261 = (v7106 ? v7260 : v7205);
                        uint v7262 = uint(v7137 & 2147483648u);
                        uint v7265 = uint(v7258 >> 4u);
                        uint v7266 = (v7106 ? v7265 : v7065);
                        uint v7267 = uint(v7262 | v7129);
                        uint v7270 = uint(v7229 << 21u);
                        uint v7272 = uint(v968 & 2147483647u);
                        v7274 = uint(v7267 | v7270);
                        uint v7277 = uint(v968 >> 10u);
                        bool v7279 = (v7070 && v7259);
                        bool v7280 = (v7089 ? false : v7279);
                        bool v7281 = (v6071 ? false : v7280);
                        bool v7282 = (v932 && v7281);
                        bool v7283 = (v931 && v7282);
                        bool v7284 = (v554 && v7283);
                        bool v7285 = (v551 && v7284);
                        bool v7286 = (v124 && v7285);
                        uint v7287 = (v7286 ? v7266 : v1059);
                        v7288 = (v7106 ? v7287 : v7062);
                        uint v7289 = uint(v7277 & 2097152u);
                        uint v7292 = uint(v7118 << 16u);
                        v7293 = (v7106 ? v7292 : v7061);
                        uint v7294 = uint(v7289 | v7272);
                        uint v7297 = uint(v7231 << 22u);
                        uint v7300 = uint(v7231 << 14u);
                        uint v7302 = uint(v7300 & 4278190080u);
                        v7304 = uint(v7294 | v7297);
                        uint v7306 = uint(v7302 | v7288);
                        v7307 = (v7106 ? v7306 : v7069);
                        v55 = 0u;
                        v7308 = 0u;
                        v7309 = v7063;
                        v7310 = v7064;
                        v7311 = v7266;
                        v7312 = v7066;
                        while (true) {
                            v7320 = (v7106 ? v7274 : v7309);
                            v7321 = (v7106 ? v7304 : v7310);
                            uint v7323 = uint(v7308 << 6u);
                            uint v7324 = uint(v7323 | v7293);
                            v7325 = (v7106 ? v7324 : v7311);
                            uint v7326 = uint(v7308 + v7261);
                            v7327 = (v7106 ? v7326 : v7312);
                            v7328 = uint(v7308 + 1u);
                            v7329 = (v7328 == v7142);
                            v7330 = uint(v7327 * 16u);
                            v7331 = uint(v7330 + 12u);
                            if (v7106) {
                                constant _Buf *_b357 = _BUF(v1038);
                                _stc(_b357->p, _b357->meta, v7331, v7325);
                            } else {
                            }
                            v7345 = uint(v7330 + 4u);
                            if (v7106) {
                                constant _Buf *_b358 = _BUF(v1038);
                                _stc(_b358->p, _b358->meta, v7345, v7321);
                            } else {
                            }
                            if (v7106) {
                                constant _Buf *_b359 = _BUF(v1038);
                                _stc(_b359->p, _b359->meta, v7330, v7320);
                            } else {
                            }
                            v7373 = uint(v7330 + 8u);
                            if (v7106) {
                                constant _Buf *_b360 = _BUF(v1038);
                                _stc(_b360->p, _b360->meta, v7373, v7307);
                            } else {
                            }
                            uint v7379 = uint(v55 + 1u);
                            bool v7380 = (v7379 >= 4096u);
                            bool v7381 = (v7329 || v7380);
                            if (v7381) {
                                v7404 = v7261;
                                v7405 = v7293;
                                v7406 = v7288;
                                v7407 = v7320;
                                v7408 = v7321;
                                v7409 = v7325;
                            } else {
                                v55 = v7379;
                                v7308 = v7328;
                                v7309 = v7320;
                                v7310 = v7321;
                                v7311 = v7325;
                                v7312 = v7327;
                                continue;
                            }
                            break;
                        }
                    }
                }
            }
            uint v7418 = uint(v7118 << 2u);
            uint v7419 = uint(v7418 + v1004);
            v7420 = (v7106 ? v7419 : v7404);
            v7421 = uint(v7082 + 1u);
            v7422 = (v7421 >= v7086);
            if (v7106) {
                constant _Buf *_b361 = _BUF(v1026);
                _stc(_b361->p, _b361->meta, v7420, v5078);
            } else {
            }
            if (v7422) {
            } else {
                uint v7437 = uint(v1059 << 6u);
                uint v7438 = uint(v7437 + v972);
                uint v7439 = (v7106 ? v7438 : v5078);
                v7440 = (int(v968) > int(4294967295u));
                uint v7442 = uint(v7118 << 16u);
                v7443 = (v7106 ? v7442 : v7118);
                uint v7445 = uint(v968 >> 10u);
                uint v7448 = uint(v7439 >> 4u);
                v7449 = (v7106 ? v7448 : v5078);
                uint v7450 = uint(v7445 & 2097152u);
                uint v7452 = uint(v968 & 2147483647u);
                v7454 = uint(v7450 | v7452);
                v56 = 0u;
                v7456 = v7421;
                v7460 = v7420;
                v7461 = v7405;
                v7462 = v7406;
                v7463 = v7407;
                v7464 = v7408;
                v7465 = v7409;
                v7466 = v7068;
                while (true) {
                    v7467 = uint(v7456 + v1018);
                    v7469 = (v7106 ? 1u : v7460);
                    uint v7470 = uint(v7467 * 20u);
                    v7471 = uint(v7109 + v7470);
                    v7472 = (v7467 >= v980);
                    if (v7106) {
                        constant _Buf *_b362 = _BUF(v1026);
                        uint v7478 = ((ulong(v7471) + 4ul <= (_b362->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b362->p + (v7471 & ~3u)), v7469, memory_order_relaxed) : 0u);
                    } else {
                    }
                    if (v7472) {
                        v7682 = v7469;
                        v7683 = v7461;
                        v7684 = v7462;
                        v7685 = v7463;
                        v7686 = v7464;
                        v7687 = v7465;
                        v7688 = v7466;
                    } else {
                        uint v7480 = uint(v7467 * 12u);
                        uint v7481 = uint(v7480 + v976);
                        constant _Buf *_b363 = _BUF(v94);
                        _U4 v7488 = _U4{_ldc(_b363->p, _b363->meta, v7481), 0u, 0u, 0u};
                        float v7489 = as_type<float>(v7488.x);
                        v7490 = as_type<uint>(v7489);
                        uint v7491 = uint(v7481 + 4u);
                        constant _Buf *_b364 = _BUF(v94);
                        _U4 v7492 = _U4{_ldc(_b364->p, _b364->meta, v7491), 0u, 0u, 0u};
                        float v7493 = as_type<float>(v7492.x);
                        v7494 = as_type<uint>(v7493);
                        uint v7495 = uint(v7481 + 8u);
                        constant _Buf *_b365 = _BUF(v94);
                        _U4 v7496 = _U4{_ldc(_b365->p, _b365->meta, v7495), 0u, 0u, 0u};
                        float v7497 = as_type<float>(v7496.x);
                        v7498 = as_type<uint>(v7497);
                        v7503 = uint(v7494 & 16777215u);
                        bool v7505 = (v7490 == 0u);
                        if (v7505) {
                            v7667 = (v7106 ? v7503 : v7460);
                            uint v7669 = uint(v7467 << 4u);
                            v7671 = uint(v7669 + v963);
                            if (v7106) {
                                constant _Buf *_b366 = _BUF(v1026);
                                uint v7677 = ((ulong(v7671) + 4ul <= (_b366->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b366->p + (v7671 & ~3u)), v7667, memory_order_relaxed) : 0u);
                            } else {
                            }
                            v7682 = v7667;
                            v7683 = v7461;
                            v7684 = v7462;
                            v7685 = v7463;
                            v7686 = v7464;
                            v7687 = v7465;
                            v7688 = v7466;
                        } else {
                            v7507 = (v7106 ? v7503 : 0u);
                            v7508 = simd_sum(v7507);
                            uint v7509 = uint(v1165 & 31u);
                            uint v7510 = uint(1u << v7509);
                            uint v7511 = uint(v7510 - 1u);
                            bool v7512 = (v1165 >= 32u);
                            uint v7513 = (v7512 ? 4294967295u : v7511);
                            uint v7515 = popcount(v7513);
                            uint v7517 = (v7106 ? v7515 : v7460);
                            _U4 v7518 = _U4{uint(ulong(simd_ballot(v7106))), 0u, 0u, 0u};
                            uint v7519 = v7518.x;
                            uint v7522 = (v7512 ? 0u : v7519);
                            uint v7523 = (v7512 ? v7519 : 0u);
                            uint v7524 = _fbl(v7522);
                            uint v7525 = _fbl(v7523);
                            uint v7526 = uint(v7525 + 32u);
                            bool v7527 = (v7523 == 0u);
                            uint v7528 = (v7527 ? v7525 : v7526);
                            bool v7529 = (v7522 != 0u);
                            uint v7530 = (v7529 ? v7524 : v7528);
                            uint v7531 = uint(v1165 - 32u);
                            bool v7532 = (v1165 < 32u);
                            uint v7533 = (v7532 ? 0u : v7531);
                            uint v7534 = uint(v7533 & 31u);
                            uint v7535 = uint(1u << v7534);
                            uint v7536 = uint(v7535 - 1u);
                            bool v7537 = (v7533 >= 32u);
                            uint v7538 = (v7537 ? 4294967295u : v7536);
                            uint v7540 = popcount(v7538);
                            uint v7541 = uint(v7540 + v7517);
                            uint v7542 = (v7106 ? v7541 : v7461);
                            v7543 = (v7106 ? 0u : v7460);
                            bool v7544 = (v7530 == v7542);
                            bool v7545 = (v7544 != true);
                            bool v7546 = (v7106 ? v7545 : true);
                            if (v7546) {
                                v7552 = v7543;
                            } else {
                                constant _Buf *_b367 = _BUF(v1032);
                                uint v7551 = ((ulong(0u) + 4ul <= (_b367->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b367->p + (0u & ~3u)), v7508, memory_order_relaxed) : 0u);
                                v7552 = v7551;
                            }
                            uint v7553 = simd_broadcast_first(v7552);
                            _U4 v7554 = _U4{uint(ulong(simd_ballot(v7106))), 0u, 0u, 0u};
                            uint v7555 = v7554.x;
                            uint v7556 = v7554.y;
                            uint v7557 = _fbl(v7555);
                            uint v7558 = _fbl(v7556);
                            uint v7559 = uint(v7558 + 32u);
                            bool v7560 = (v7555 != 0u);
                            bool v7561 = (v7556 != 0u);
                            bool v7562 = (v7560 || v7561);
                            uint v7563 = (v7560 ? v7557 : v7559);
                            uint v7564 = _lane;
                            uint v7565 = (v7562 ? v7563 : v7564);
                            uint v7566 = simd_shuffle(v7552, ushort(v7565));
                            v7567 = (v7562 ? v7566 : v7553);
                            v7569 = uint(v7494 >> 24u);
                            v7571 = uint(v7467 + v1013);
                            uint v7575 = simd_prefix_exclusive_sum(v7507);
                            v7576 = (v7106 ? v7498 : v7461);
                            v7577 = (v7106 ? v7571 : v7462);
                            v7578 = (v7106 ? v7575 : v7552);
                            v7579 = (v7503 == 0u);
                            v7580 = uint(v7577 * 4u);
                            if (v7106) {
                                constant _Buf *_b368 = _BUF(v1044);
                                uint v7586 = ((ulong(v7580) + 4ul <= (_b368->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b368->p + (v7580 & ~3u)), v7576, memory_order_relaxed) : 0u);
                            } else {
                            }
                            if (v7579) {
                                v7682 = v7578;
                                v7683 = v7576;
                                v7684 = v7577;
                                v7685 = v7463;
                                v7686 = v7464;
                                v7687 = v7465;
                                v7688 = v7466;
                            } else {
                                bool v7588 = (v7070 && v7440);
                                bool v7589 = (v7089 ? false : v7588);
                                bool v7590 = (v6071 ? false : v7589);
                                bool v7591 = (v932 && v7590);
                                bool v7592 = (v931 && v7591);
                                bool v7593 = (v554 && v7592);
                                bool v7594 = (v551 && v7593);
                                bool v7595 = (v124 && v7594);
                                uint v7596 = (v7595 ? v7449 : v1059);
                                v7597 = (v7106 ? v7596 : v7461);
                                uint v7598 = uint(v7498 & 2147483648u);
                                uint v7601 = uint(v7571 << 14u);
                                uint v7603 = uint(v7598 | v7490);
                                uint v7605 = uint(v7601 & 4278190080u);
                                uint v7607 = uint(v7567 + v7578);
                                v7608 = (v7106 ? v7607 : v7552);
                                uint v7609 = uint(v7605 | v7597);
                                v7610 = (v7106 ? v7609 : v7466);
                                uint v7612 = uint(v7571 << 22u);
                                uint v7615 = uint(v7569 << 21u);
                                v7617 = uint(v7454 | v7612);
                                v7619 = uint(v7603 | v7615);
                                v57 = 0u;
                                v7621 = 0u;
                                v7622 = v7577;
                                v7623 = v7463;
                                v7624 = v7464;
                                v7625 = v7465;
                                while (true) {
                                    v7626 = (v7106 ? v7619 : v7622);
                                    v7627 = (v7106 ? v7617 : v7623);
                                    uint v7629 = uint(v7621 << 6u);
                                    uint v7630 = uint(v7629 | v7443);
                                    v7631 = (v7106 ? v7630 : v7624);
                                    uint v7632 = uint(v7621 + v7608);
                                    v7633 = (v7106 ? v7632 : v7625);
                                    v7634 = uint(v7621 + 1u);
                                    v7635 = (v7634 == v7503);
                                    v7636 = uint(v7633 * 16u);
                                    v7637 = uint(v7636 + 12u);
                                    if (v7106) {
                                        constant _Buf *_b369 = _BUF(v1038);
                                        _stc(_b369->p, _b369->meta, v7637, v7631);
                                    } else {
                                    }
                                    v7644 = uint(v7636 + 4u);
                                    if (v7106) {
                                        constant _Buf *_b370 = _BUF(v1038);
                                        _stc(_b370->p, _b370->meta, v7644, v7627);
                                    } else {
                                    }
                                    if (v7106) {
                                        constant _Buf *_b371 = _BUF(v1038);
                                        _stc(_b371->p, _b371->meta, v7636, v7626);
                                    } else {
                                    }
                                    v7658 = uint(v7636 + 8u);
                                    if (v7106) {
                                        constant _Buf *_b372 = _BUF(v1038);
                                        _stc(_b372->p, _b372->meta, v7658, v7610);
                                    } else {
                                    }
                                    uint v7664 = uint(v57 + 1u);
                                    bool v7665 = (v7664 >= 4096u);
                                    bool v7666 = (v7635 || v7665);
                                    if (v7666) {
                                        v7682 = v7608;
                                        v7683 = v7597;
                                        v7684 = v7626;
                                        v7685 = v7627;
                                        v7686 = v7631;
                                        v7687 = v7633;
                                        v7688 = v7610;
                                    } else {
                                        v57 = v7664;
                                        v7621 = v7634;
                                        v7622 = v7626;
                                        v7623 = v7627;
                                        v7624 = v7631;
                                        v7625 = v7633;
                                        continue;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    uint v7689 = uint(v7456 + 1u);
                    bool v7690 = (v7689 == v7086);
                    uint v7691 = uint(v56 + 1u);
                    bool v7692 = (v7691 >= 4096u);
                    bool v7693 = (v7690 || v7692);
                    if (v7693) {
                    } else {
                        v56 = v7691;
                        v7456 = v7689;
                        v7460 = v7682;
                        v7461 = v7683;
                        v7462 = v7684;
                        v7463 = v7685;
                        v7464 = v7686;
                        v7465 = v7687;
                        v7466 = v7688;
                        continue;
                    }
                    break;
                }
            }
        }
    } else {
        v7694 = (v1004 == 4294967295u);
        bool v7695 = (v7089 ? false : v7070);
        bool v7696 = (v6071 ? false : v7695);
        bool v7697 = (v932 && v7696);
        bool v7698 = (v931 && v7697);
        bool v7699 = (v554 && v7698);
        bool v7700 = (v551 && v7699);
        v7701 = (v124 && v7700);
        uint v7703 = uint(v1059 << 6u);
        uint v7704 = uint(v7703 + v972);
        uint v7705 = (v7701 ? v7704 : v927);
        v7706 = uint(v991 + 4u);
        v7707 = (int(v968) > int(4294967295u));
        uint v7709 = uint(v968 >> 10u);
        uint v7712 = uint(v7705 >> 4u);
        v7713 = (v7701 ? v7712 : v5030);
        uint v7714 = uint(v7709 & 2097152u);
        uint v7716 = uint(v968 & 2147483647u);
        v7718 = uint(v7714 | v7716);
        v7720 = reverse_bits(1u);
        v7770 = 0u;
        v7774 = v7060;
        v7775 = v7061;
        v7776 = v7062;
        v7777 = v7063;
        v7778 = v7064;
        v7779 = v7065;
        v7780 = v7066;
        v7781 = v7067;
        v7782 = v7069;
        v7800 = v7701;
        while (true) {
            constant _Buf *_b373 = _BUF(v94);
            _U4 v7789 = _U4{_ldc(_b373->p, _b373->meta, v566), 0u, 0u, 0u};
            float v7790 = as_type<float>(v7789.x);
            uint v7791 = as_type<uint>(v7790);
            uint v7792 = uint(v566 + 4u);
            constant _Buf *_b374 = _BUF(v94);
            _U4 v7793 = _U4{_ldc(_b374->p, _b374->meta, v7792), 0u, 0u, 0u};
            float v7794 = as_type<float>(v7793.x);
            uint v7795 = as_type<uint>(v7794);
            v7796 = uint(v7770 * v958);
            v7797 = uint(v7791 + v7796);
            v7798 = uint(v7795 + v7796);
            bool v7799 = (v7798 <= v7797);
            bool v7801 = (v7800 && v7799);
            bool v7802 = (v7694 ? v7800 : v7801);
            bool v7803 = (v7070 ? v7802 : v7801);
            bool v7804 = (v7089 ? v7801 : v7803);
            bool v7805 = (v6071 ? v7801 : v7804);
            bool v7806 = (v932 ? v7805 : v7801);
            bool v7807 = (v931 ? v7806 : v7801);
            bool v7808 = (v554 ? v7807 : v7801);
            bool v7809 = (v551 ? v7808 : v7801);
            bool v7810 = (v124 ? v7809 : v7801);
            if (v7810) {
                v63 = 0u;
                v8293 = v7770;
                v8297 = v7774;
                v8298 = v7775;
                v8299 = v7776;
                v8300 = v7777;
                v8301 = v7778;
                v8302 = v7779;
                v8303 = v7780;
                v8304 = v7781;
                v8305 = v7782;
                v8351 = true;
            } else {
                v7811 = uint(v7797 + v1018);
                v7812 = (v7800 ? 1u : v7774);
                uint v7813 = uint(v7811 * 20u);
                v7814 = uint(v7706 + v7813);
                if (v7800) {
                    constant _Buf *_b375 = _BUF(v1026);
                    uint v7820 = ((ulong(v7814) + 4ul <= (_b375->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b375->p + (v7814 & ~3u)), v7812, memory_order_relaxed) : 0u);
                    v7821 = v7820;
                } else {
                    v7821 = v7812;
                }
                v7822 = uint(v7811 - v7796);
                bool v7823 = (v7822 >= v980);
                if (v7823) {
                    v8029 = v7775;
                    v8030 = v7776;
                    v8031 = v7777;
                    v8032 = v7778;
                    v8033 = v7779;
                    v8034 = v7780;
                    v8035 = v7781;
                } else {
                    uint v7824 = uint(v7822 * 12u);
                    uint v7825 = uint(v7824 + v976);
                    constant _Buf *_b376 = _BUF(v94);
                    _U4 v7832 = _U4{_ldc(_b376->p, _b376->meta, v7825), 0u, 0u, 0u};
                    float v7833 = as_type<float>(v7832.x);
                    v7834 = as_type<uint>(v7833);
                    uint v7835 = uint(v7825 + 4u);
                    constant _Buf *_b377 = _BUF(v94);
                    _U4 v7836 = _U4{_ldc(_b377->p, _b377->meta, v7835), 0u, 0u, 0u};
                    float v7837 = as_type<float>(v7836.x);
                    v7838 = as_type<uint>(v7837);
                    uint v7839 = uint(v7825 + 8u);
                    constant _Buf *_b378 = _BUF(v94);
                    _U4 v7840 = _U4{_ldc(_b378->p, _b378->meta, v7839), 0u, 0u, 0u};
                    float v7841 = as_type<float>(v7840.x);
                    v7842 = as_type<uint>(v7841);
                    v7847 = uint(v7838 & 16777215u);
                    bool v7849 = (v7834 == 0u);
                    if (v7849) {
                        v8014 = (v7800 ? v7847 : v7775);
                        uint v8016 = uint(v7811 << 4u);
                        v8018 = uint(v8016 + v963);
                        if (v7800) {
                            constant _Buf *_b379 = _BUF(v1026);
                            uint v8024 = ((ulong(v8018) + 4ul <= (_b379->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b379->p + (v8018 & ~3u)), v8014, memory_order_relaxed) : 0u);
                        } else {
                        }
                        v8029 = v8014;
                        v8030 = v7776;
                        v8031 = v7777;
                        v8032 = v7778;
                        v8033 = v7779;
                        v8034 = v7780;
                        v8035 = v7781;
                    } else {
                        v7851 = (v7800 ? v7847 : 0u);
                        v7852 = simd_sum(v7851);
                        uint v7853 = uint(v1165 & 31u);
                        uint v7854 = uint(1u << v7853);
                        uint v7855 = uint(v7854 - 1u);
                        bool v7856 = (v1165 >= 32u);
                        uint v7857 = (v7856 ? 4294967295u : v7855);
                        uint v7859 = popcount(v7857);
                        uint v7861 = (v7800 ? v7859 : v7775);
                        _U4 v7862 = _U4{uint(ulong(simd_ballot(v7800))), 0u, 0u, 0u};
                        uint v7863 = v7862.x;
                        uint v7866 = (v7856 ? 0u : v7863);
                        uint v7867 = (v7856 ? v7863 : 0u);
                        uint v7868 = _fbl(v7866);
                        uint v7869 = _fbl(v7867);
                        uint v7870 = uint(v7869 + 32u);
                        bool v7871 = (v7867 == 0u);
                        uint v7872 = (v7871 ? v7869 : v7870);
                        bool v7873 = (v7866 != 0u);
                        uint v7874 = (v7873 ? v7868 : v7872);
                        uint v7875 = uint(v1165 - 32u);
                        bool v7876 = (v1165 < 32u);
                        uint v7877 = (v7876 ? 0u : v7875);
                        uint v7878 = uint(v7877 & 31u);
                        uint v7879 = uint(1u << v7878);
                        uint v7880 = uint(v7879 - 1u);
                        bool v7881 = (v7877 >= 32u);
                        uint v7882 = (v7881 ? 4294967295u : v7880);
                        uint v7884 = popcount(v7882);
                        uint v7885 = uint(v7884 + v7861);
                        uint v7886 = (v7800 ? v7885 : v7776);
                        v7887 = (v7800 ? 0u : v7775);
                        bool v7888 = (v7874 == v7886);
                        bool v7889 = (v7888 != true);
                        bool v7890 = (v7800 ? v7889 : true);
                        if (v7890) {
                            v7896 = v7887;
                        } else {
                            constant _Buf *_b380 = _BUF(v1032);
                            uint v7895 = ((ulong(0u) + 4ul <= (_b380->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b380->p + (0u & ~3u)), v7852, memory_order_relaxed) : 0u);
                            v7896 = v7895;
                        }
                        uint v7897 = simd_broadcast_first(v7896);
                        _U4 v7898 = _U4{uint(ulong(simd_ballot(v7800))), 0u, 0u, 0u};
                        uint v7899 = v7898.x;
                        uint v7900 = v7898.y;
                        uint v7901 = _fbl(v7899);
                        uint v7902 = _fbl(v7900);
                        uint v7903 = uint(v7902 + 32u);
                        bool v7904 = (v7899 != 0u);
                        bool v7905 = (v7900 != 0u);
                        bool v7906 = (v7904 || v7905);
                        uint v7907 = (v7904 ? v7901 : v7903);
                        uint v7908 = _lane;
                        uint v7909 = (v7906 ? v7907 : v7908);
                        uint v7910 = simd_shuffle(v7896, ushort(v7909));
                        v7911 = (v7906 ? v7910 : v7897);
                        v7913 = uint(v7838 >> 24u);
                        v7915 = uint(v7811 + v1013);
                        uint v7919 = simd_prefix_exclusive_sum(v7851);
                        v7920 = (v7800 ? v7842 : v7776);
                        v7921 = (v7800 ? v7915 : v7777);
                        v7922 = (v7800 ? v7919 : v7896);
                        v7923 = (v7847 == 0u);
                        v7924 = uint(v7921 * 4u);
                        if (v7800) {
                            constant _Buf *_b381 = _BUF(v1044);
                            uint v7930 = ((ulong(v7924) + 4ul <= (_b381->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b381->p + (v7924 & ~3u)), v7920, memory_order_relaxed) : 0u);
                        } else {
                        }
                        if (v7923) {
                            v8029 = v7922;
                            v8030 = v7920;
                            v8031 = v7921;
                            v8032 = v7778;
                            v8033 = v7779;
                            v8034 = v7780;
                            v8035 = v7781;
                        } else {
                            bool v7932 = (v7070 && v7707);
                            bool v7933 = (v7089 ? false : v7932);
                            bool v7934 = (v6071 ? false : v7933);
                            bool v7935 = (v932 && v7934);
                            bool v7936 = (v931 && v7935);
                            bool v7937 = (v554 && v7936);
                            bool v7938 = (v551 && v7937);
                            bool v7939 = (v124 && v7938);
                            uint v7940 = (v7939 ? v7713 : v1059);
                            uint v7941 = (v7800 ? v7940 : v7776);
                            uint v7942 = uint(v7842 & v7720);
                            uint v7945 = uint(v7915 << 14u);
                            uint v7947 = uint(v7942 | v7834);
                            uint v7949 = uint(v7945 & 4278190080u);
                            uint v7951 = uint(v7911 + v7922);
                            v7952 = (v7800 ? v7951 : v7896);
                            uint v7953 = uint(v7949 | v7941);
                            v7954 = (v7800 ? v7953 : v7776);
                            uint v7956 = uint(v7821 << 16u);
                            v7957 = (v7800 ? v7956 : v7777);
                            uint v7959 = uint(v7915 << 22u);
                            uint v7962 = uint(v7913 << 21u);
                            v7964 = uint(v7718 | v7959);
                            v7966 = uint(v7947 | v7962);
                            v60 = 0u;
                            v7968 = 0u;
                            v7969 = v7778;
                            v7970 = v7779;
                            v7971 = v7780;
                            v7972 = v7781;
                            while (true) {
                                v7973 = (v7800 ? v7966 : v7969);
                                v7974 = (v7800 ? v7964 : v7970);
                                uint v7976 = uint(v7968 << 6u);
                                uint v7977 = uint(v7976 | v7957);
                                v7978 = (v7800 ? v7977 : v7971);
                                uint v7979 = uint(v7968 + v7952);
                                v7980 = (v7800 ? v7979 : v7972);
                                v7981 = uint(v7968 + 1u);
                                v7982 = (v7981 == v7847);
                                v7983 = uint(v7980 * 16u);
                                v7984 = uint(v7983 + 12u);
                                if (v7800) {
                                    constant _Buf *_b382 = _BUF(v1038);
                                    _stc(_b382->p, _b382->meta, v7984, v7978);
                                } else {
                                }
                                v7991 = uint(v7983 + 4u);
                                if (v7800) {
                                    constant _Buf *_b383 = _BUF(v1038);
                                    _stc(_b383->p, _b383->meta, v7991, v7974);
                                } else {
                                }
                                if (v7800) {
                                    constant _Buf *_b384 = _BUF(v1038);
                                    _stc(_b384->p, _b384->meta, v7983, v7973);
                                } else {
                                }
                                v8005 = uint(v7983 + 8u);
                                if (v7800) {
                                    constant _Buf *_b385 = _BUF(v1038);
                                    _stc(_b385->p, _b385->meta, v8005, v7954);
                                } else {
                                }
                                uint v8011 = uint(v60 + 1u);
                                bool v8012 = (v8011 >= 4096u);
                                bool v8013 = (v7982 || v8012);
                                if (v8013) {
                                    v8029 = v7952;
                                    v8030 = v7954;
                                    v8031 = v7957;
                                    v8032 = v7973;
                                    v8033 = v7974;
                                    v8034 = v7978;
                                    v8035 = v7980;
                                } else {
                                    v60 = v8011;
                                    v7968 = v7981;
                                    v7969 = v7973;
                                    v7970 = v7974;
                                    v7971 = v7978;
                                    v7972 = v7980;
                                    continue;
                                }
                                break;
                            }
                        }
                    }
                }
                uint v8036 = uint(v7770 * v122);
                v8037 = uint(v7797 + 1u);
                uint v8038 = uint(v8036 + v7821);
                uint v8039 = (v7800 ? v8038 : v8029);
                v8040 = (v8037 >= v7798);
                uint v8042 = uint(v8039 << 2u);
                uint v8043 = uint(v8042 + v1004);
                v8044 = (v7800 ? v8043 : v8029);
                if (v7800) {
                    constant _Buf *_b386 = _BUF(v1026);
                    _stc(_b386->p, _b386->meta, v8044, v5078);
                } else {
                }
                if (v8040) {
                    v63 = 0u;
                    v8293 = v7770;
                    v8297 = v7821;
                    v8298 = v8044;
                    v8299 = v8030;
                    v8300 = v8031;
                    v8301 = v8032;
                    v8302 = v8033;
                    v8303 = v8034;
                    v8304 = v8035;
                    v8305 = v7782;
                    v8351 = v7800;
                } else {
                    uint v8052 = uint(v7821 << 16u);
                    v8053 = (v7800 ? v8052 : v7821);
                    v61 = 0u;
                    v8054 = v8037;
                    v8058 = v8044;
                    v8059 = v8030;
                    v8060 = v8031;
                    v8061 = v8032;
                    v8062 = v8033;
                    v8063 = v8034;
                    v8064 = v7782;
                    while (true) {
                        v8065 = uint(v8054 + v1018);
                        v8067 = (v7800 ? 1u : v8058);
                        uint v8068 = uint(v8065 * 20u);
                        v8069 = uint(v7706 + v8068);
                        if (v7800) {
                            constant _Buf *_b387 = _BUF(v1026);
                            uint v8075 = ((ulong(v8069) + 4ul <= (_b387->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b387->p + (v8069 & ~3u)), v8067, memory_order_relaxed) : 0u);
                        } else {
                        }
                        v8077 = uint(v8065 - v7796);
                        bool v8078 = (v8077 >= v980);
                        if (v8078) {
                            v8281 = v8067;
                            v8282 = v8059;
                            v8283 = v8060;
                            v8284 = v8061;
                            v8285 = v8062;
                            v8286 = v8063;
                            v8287 = v8064;
                        } else {
                            uint v8079 = uint(v8077 * 12u);
                            uint v8080 = uint(v8079 + v976);
                            constant _Buf *_b388 = _BUF(v94);
                            _U4 v8087 = _U4{_ldc(_b388->p, _b388->meta, v8080), 0u, 0u, 0u};
                            float v8088 = as_type<float>(v8087.x);
                            v8089 = as_type<uint>(v8088);
                            uint v8090 = uint(v8080 + 4u);
                            constant _Buf *_b389 = _BUF(v94);
                            _U4 v8091 = _U4{_ldc(_b389->p, _b389->meta, v8090), 0u, 0u, 0u};
                            float v8092 = as_type<float>(v8091.x);
                            v8093 = as_type<uint>(v8092);
                            uint v8094 = uint(v8080 + 8u);
                            constant _Buf *_b390 = _BUF(v94);
                            _U4 v8095 = _U4{_ldc(_b390->p, _b390->meta, v8094), 0u, 0u, 0u};
                            float v8096 = as_type<float>(v8095.x);
                            v8097 = as_type<uint>(v8096);
                            v8102 = uint(v8093 & 16777215u);
                            bool v8104 = (v8089 == 0u);
                            if (v8104) {
                                v8266 = (v7800 ? v8102 : v8058);
                                uint v8268 = uint(v8065 << 4u);
                                v8270 = uint(v8268 + v963);
                                if (v7800) {
                                    constant _Buf *_b391 = _BUF(v1026);
                                    uint v8276 = ((ulong(v8270) + 4ul <= (_b391->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b391->p + (v8270 & ~3u)), v8266, memory_order_relaxed) : 0u);
                                } else {
                                }
                                v8281 = v8266;
                                v8282 = v8059;
                                v8283 = v8060;
                                v8284 = v8061;
                                v8285 = v8062;
                                v8286 = v8063;
                                v8287 = v8064;
                            } else {
                                v8106 = (v7800 ? v8102 : 0u);
                                v8107 = simd_sum(v8106);
                                uint v8108 = uint(v1165 & 31u);
                                uint v8109 = uint(1u << v8108);
                                uint v8110 = uint(v8109 - 1u);
                                bool v8111 = (v1165 >= 32u);
                                uint v8112 = (v8111 ? 4294967295u : v8110);
                                uint v8114 = popcount(v8112);
                                uint v8116 = (v7800 ? v8114 : v8058);
                                _U4 v8117 = _U4{uint(ulong(simd_ballot(v7800))), 0u, 0u, 0u};
                                uint v8118 = v8117.x;
                                uint v8121 = (v8111 ? 0u : v8118);
                                uint v8122 = (v8111 ? v8118 : 0u);
                                uint v8123 = _fbl(v8121);
                                uint v8124 = _fbl(v8122);
                                uint v8125 = uint(v8124 + 32u);
                                bool v8126 = (v8122 == 0u);
                                uint v8127 = (v8126 ? v8124 : v8125);
                                bool v8128 = (v8121 != 0u);
                                uint v8129 = (v8128 ? v8123 : v8127);
                                uint v8130 = uint(v1165 - 32u);
                                bool v8131 = (v1165 < 32u);
                                uint v8132 = (v8131 ? 0u : v8130);
                                uint v8133 = uint(v8132 & 31u);
                                uint v8134 = uint(1u << v8133);
                                uint v8135 = uint(v8134 - 1u);
                                bool v8136 = (v8132 >= 32u);
                                uint v8137 = (v8136 ? 4294967295u : v8135);
                                uint v8139 = popcount(v8137);
                                uint v8140 = uint(v8139 + v8116);
                                uint v8141 = (v7800 ? v8140 : v8059);
                                v8142 = (v7800 ? 0u : v8058);
                                bool v8143 = (v8129 == v8141);
                                bool v8144 = (v8143 != true);
                                bool v8145 = (v7800 ? v8144 : true);
                                if (v8145) {
                                    v8151 = v8142;
                                } else {
                                    constant _Buf *_b392 = _BUF(v1032);
                                    uint v8150 = ((ulong(0u) + 4ul <= (_b392->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b392->p + (0u & ~3u)), v8107, memory_order_relaxed) : 0u);
                                    v8151 = v8150;
                                }
                                uint v8152 = simd_broadcast_first(v8151);
                                _U4 v8153 = _U4{uint(ulong(simd_ballot(v7800))), 0u, 0u, 0u};
                                uint v8154 = v8153.x;
                                uint v8155 = v8153.y;
                                uint v8156 = _fbl(v8154);
                                uint v8157 = _fbl(v8155);
                                uint v8158 = uint(v8157 + 32u);
                                bool v8159 = (v8154 != 0u);
                                bool v8160 = (v8155 != 0u);
                                bool v8161 = (v8159 || v8160);
                                uint v8162 = (v8159 ? v8156 : v8158);
                                uint v8163 = _lane;
                                uint v8164 = (v8161 ? v8162 : v8163);
                                uint v8165 = simd_shuffle(v8151, ushort(v8164));
                                v8166 = (v8161 ? v8165 : v8152);
                                v8168 = uint(v8093 >> 24u);
                                v8170 = uint(v8065 + v1013);
                                uint v8174 = simd_prefix_exclusive_sum(v8106);
                                v8175 = (v7800 ? v8097 : v8059);
                                v8176 = (v7800 ? v8170 : v8060);
                                v8177 = (v7800 ? v8174 : v8151);
                                v8178 = (v8102 == 0u);
                                v8179 = uint(v8176 * 4u);
                                if (v7800) {
                                    constant _Buf *_b393 = _BUF(v1044);
                                    uint v8185 = ((ulong(v8179) + 4ul <= (_b393->meta & 0xfffffffful)) ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(_b393->p + (v8179 & ~3u)), v8175, memory_order_relaxed) : 0u);
                                } else {
                                }
                                if (v8178) {
                                    v8281 = v8177;
                                    v8282 = v8175;
                                    v8283 = v8176;
                                    v8284 = v8061;
                                    v8285 = v8062;
                                    v8286 = v8063;
                                    v8287 = v8064;
                                } else {
                                    bool v8187 = (v7070 && v7707);
                                    bool v8188 = (v7089 ? false : v8187);
                                    bool v8189 = (v6071 ? false : v8188);
                                    bool v8190 = (v932 && v8189);
                                    bool v8191 = (v931 && v8190);
                                    bool v8192 = (v554 && v8191);
                                    bool v8193 = (v551 && v8192);
                                    bool v8194 = (v124 && v8193);
                                    uint v8195 = (v8194 ? v7713 : v1059);
                                    v8196 = (v7800 ? v8195 : v8059);
                                    uint v8197 = uint(v8097 & v7720);
                                    uint v8200 = uint(v8170 << 14u);
                                    uint v8202 = uint(v8197 | v8089);
                                    uint v8204 = uint(v8200 & 4278190080u);
                                    uint v8206 = uint(v8166 + v8177);
                                    v8207 = (v7800 ? v8206 : v8151);
                                    uint v8208 = uint(v8204 | v8196);
                                    v8209 = (v7800 ? v8208 : v8064);
                                    uint v8211 = uint(v8170 << 22u);
                                    uint v8214 = uint(v8168 << 21u);
                                    v8216 = uint(v7718 | v8211);
                                    v8218 = uint(v8202 | v8214);
                                    v62 = 0u;
                                    v8220 = 0u;
                                    v8221 = v8176;
                                    v8222 = v8061;
                                    v8223 = v8062;
                                    v8224 = v8063;
                                    while (true) {
                                        v8225 = (v7800 ? v8218 : v8221);
                                        v8226 = (v7800 ? v8216 : v8222);
                                        uint v8228 = uint(v8220 << 6u);
                                        uint v8229 = uint(v8228 | v8053);
                                        v8230 = (v7800 ? v8229 : v8223);
                                        uint v8231 = uint(v8220 + v8207);
                                        v8232 = (v7800 ? v8231 : v8224);
                                        v8233 = uint(v8220 + 1u);
                                        v8234 = (v8233 == v8102);
                                        v8235 = uint(v8232 * 16u);
                                        v8236 = uint(v8235 + 12u);
                                        if (v7800) {
                                            constant _Buf *_b394 = _BUF(v1038);
                                            _stc(_b394->p, _b394->meta, v8236, v8230);
                                        } else {
                                        }
                                        v8243 = uint(v8235 + 4u);
                                        if (v7800) {
                                            constant _Buf *_b395 = _BUF(v1038);
                                            _stc(_b395->p, _b395->meta, v8243, v8226);
                                        } else {
                                        }
                                        if (v7800) {
                                            constant _Buf *_b396 = _BUF(v1038);
                                            _stc(_b396->p, _b396->meta, v8235, v8225);
                                        } else {
                                        }
                                        v8257 = uint(v8235 + 8u);
                                        if (v7800) {
                                            constant _Buf *_b397 = _BUF(v1038);
                                            _stc(_b397->p, _b397->meta, v8257, v8209);
                                        } else {
                                        }
                                        uint v8263 = uint(v62 + 1u);
                                        bool v8264 = (v8263 >= 4096u);
                                        bool v8265 = (v8234 || v8264);
                                        if (v8265) {
                                            v8281 = v8207;
                                            v8282 = v8196;
                                            v8283 = v8225;
                                            v8284 = v8226;
                                            v8285 = v8230;
                                            v8286 = v8232;
                                            v8287 = v8209;
                                        } else {
                                            v62 = v8263;
                                            v8220 = v8233;
                                            v8221 = v8225;
                                            v8222 = v8226;
                                            v8223 = v8230;
                                            v8224 = v8232;
                                            continue;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        uint v8288 = uint(v8054 + 1u);
                        bool v8289 = (v8288 == v7798);
                        uint v8290 = uint(v61 + 1u);
                        bool v8291 = (v8290 >= 4096u);
                        bool v8292 = (v8289 || v8291);
                        if (v8292) {
                            v63 = 0u;
                            v8293 = v7770;
                            v8297 = v8053;
                            v8298 = v8281;
                            v8299 = v8282;
                            v8300 = v8283;
                            v8301 = v8284;
                            v8302 = v8285;
                            v8303 = v8286;
                            v8304 = v8035;
                            v8305 = v8287;
                            v8351 = v7800;
                        } else {
                            v61 = v8290;
                            v8054 = v8288;
                            v8058 = v8281;
                            v8059 = v8282;
                            v8060 = v8283;
                            v8061 = v8284;
                            v8062 = v8285;
                            v8063 = v8286;
                            v8064 = v8287;
                            continue;
                        }
                        break;
                    }
                }
            }
            while (true) {
                v8306 = uint(v8293 + 1u);
                bool v8307 = (v8306 == 4u);
                if (v8307) {
                } else {
                    uint v8309 = uint(int(v8293) >> 31u);
                    ulong v8311 = ulong(v8293);
                    ulong v8312 = ulong(v8309);
                    ulong v8313 = ulong(v8312 << 32ul);
                    ulong v8314 = ulong(v8311 | v8313);
                    ulong v8317 = ulong(v8314 << 2ul);
                    uint v8318 = uint(v8317);
                    uint v8323 = uint(v8318 + 20048u);
                    uint v8334 = uint(v8323 - 20048u);
                    uint v8335 = uint(v8334 >> 2u);
                    bool v8336 = (v8335 > 43u);
                    uint v8337 = (v8336 ? 43u : v8335);
                    uint v8339 = _g1[v8337];
                    bool v8340 = (v8339 == 0u);
                    uint v8341 = uint(v63 + 1u);
                    bool v8342 = (v8341 < 4096u);
                    bool v8343 = (v8340 && v8342);
                    if (v8343) {
                        v63 = v8341;
                        v8293 = v8306;
                        continue;
                    } else {
                        v7770 = v8306;
                        v7774 = v8297;
                        v7775 = v8298;
                        v7776 = v8299;
                        v7777 = v8300;
                        v7778 = v8301;
                        v7779 = v8302;
                        v7780 = v8303;
                        v7781 = v8304;
                        v7782 = v8305;
                        v7800 = v8351;
                        _jmp = 806u; break;
                    }
                }
                break;
            }
            if (_jmp == 806u) { _jmp = 0u; continue; }
            break;
        }
    }
    return;
}
