// CS_RTDistantShadowTrace32_Tiled a1b20bc47e3c9597, written by hand for Metal's own ray
// structures (XH_GPU_RT=metal). Decoded from the title's program, block by block:
// analysis/decoded/work-rt/a1b20bc4-part1.md (tile list, pixel choice, surface, ray, traversals
// 1 and 2, first-pass visibility) and a1b20bc4-part2.md (the wave-wide decision, the second pass
// on the opposite pixel with traversals 3 and 4, the average, reprojection and history, the
// store). Offsets in comments are byte offsets in that program. Each of its four traversal
// loops is one Metal query here.
//
// One thread group (8 x 4 threads, the console's wave of 32; lane = y * 8 + x) covers 16 x 8
// pixels, one 2 x 2 quad a thread; two groups make a 16 x 16 tile of the tile list (group X
// bit 0 picks the upper or lower half). Output: one texel of u44 per quad (half resolution).
//
// What has no counterpart: the traversals' stacks in group memory, their wave-wide child votes
// and their iteration caps (0xffff steps: a capped lane leaves as a MISS, 0x164c, 0x26dc,
// 0x3a5c, 0x4aec). A query never runs out of steps, so no lane is ever "capped": those paths
// are left out. The cascade test 0x5f8-0x6b8 (and 0x2a40-0x2b00) is left out too: its result
// is dead (part 1 C.3, part 2 I.2: it runs only when every lane traces anyway, and its value is
// overwritten before any other read).
//
// The blocks are separate functions (tile, pixel choice, surface, ray, the traversal with its
// alpha test, the post-hit flag, the far fade, the history blend, the store) for the sister
// programs (Upsample, LeakPlug, LeakPlugUpsample).
//
// With `#define LEAK_PLUG 1` this source is CS_RTDistantShadowTraceLeakPlug32_Tiled
// e8c962358d862e3f (analysis/decoded/work-rt/e8c96235.md, offsets in its comments are byte offsets
// in THAT program): every difference is inside `#ifdef LEAK_PLUG`, so without the define the
// source is this program's alone. The differences (its section Z): the leak-plug ray before
// traversals 1 and 2 (one query on a third top level t357, mask 0x10, no culling, opaque only,
// toward the light, [0, 20)); vis not reset before traversals 1 and 2; flg of untraced threads
// from tile bit 29; the history cap halved when tile bits 17 and 18 are both set; bit 13 of the
// stored word = the leak plug's hit.

struct Args {
    // Lengths of the buffer views in BYTES (b*) or in elements (n*): the console's loads past a
    // view's end read 0 and its stores there are dropped; so here.
    uint b16, b32, b362, b31, f31, b33, b13, b347;
    uint n340, b351, b17, b10, n355, n356, nheap, stencil_in_x;
    uint b18, pad0, pad1, pad2;
};

// The converter's descriptor heap entry (24 bytes, `heaps::Mirror::buffer`): a buffer's GPU
// address, a texture's resource id, and for a texture its min-LOD clamp (float bits, low word).
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(HeapSlotP, HeapSlot, ulong, va, texture2d<float>, tex, meta)
#else
struct HeapSlot {
    ulong va;
    texture2d<float> tex;
    ulong meta;
};
typedef const device HeapSlot *HeapSlotP;
#endif

// Bounded loads: a constant (s_buffer_load) by byte; past the view's end: 0.
static inline uint ldc(const device uchar *p, uint bytes, ulong byte) { return (byte + 4ul <= ulong(bytes)) ? ld(p, byte) : 0u; }
static inline float ldcf(const device uchar *p, uint bytes, ulong byte) { return as_type<float>(ldc(p, bytes, byte)); }
static inline float fconst(uint bits) { return as_type<float>(bits); }
// The clamp output modifier: NaN to 0.
static inline float sat(float x) { return isnan(x) ? 0.0f : clamp(x, 0.0f, 1.0f); }
// v_cvt_i32_f32: toward zero, clamped, NaN to 0.
static inline int cvt_i32(float x) { return isnan(x) ? 0 : int(clamp(x, -2147483648.0f, 2147483520.0f)); }

#define C_OCT     fconst(0x39800801u)  // 2.4420026e-4 = 1 / 4095
#define C_255     fconst(0x437f0000u)  // 255.0
#define C_SIM     fconst(0x3ccccccdu)  // 0.025
#define C_8       fconst(0x41000000u)  // 8.0
#define C_BIAS    fconst(0x38d1b717u)  // 1.0e-4
#define C_M140    fconst(0xc30c0000u)  // -140.0
#define C_60      fconst(0x3c888889u)  // 0.016666668
#define C_M60     fconst(0xbc888889u)  // -0.016666668
#define C_3       fconst(0x40400000u)  // 3.0
#define C_01      fconst(0x3dcccccdu)  // 0.1
#define C_02      fconst(0x3e4ccccdu)  // 0.2
#define C_M5      fconst(0xc0a00000u)  // -5.0
#define C_85      fconst(0x41080000u)  // 8.5
#define C_4096    fconst(0x45800000u)  // 4096.0
#define C_M200    fconst(0xc3480000u)  // -200.0
#define C_FMAX    fconst(0x7f7fffffu)  // FLT_MAX
#define C_MFMAX   fconst(0xff7fffffu)  // -FLT_MAX
#define C_5       fconst(0x40a00000u)  // 5.0
#define C_001     fconst(0x3c23d70au)  // 0.01
#define C_0035    fconst(0x3d0f5c29u)  // 0.035
#define C_40      fconst(0x42200000u)  // 40.0
#define C_12      fconst(0x41400000u)  // 12.0
#define C_M025    fconst(0xbe800000u)  // -0.25
#define C_1_255   fconst(0x3b808081u)  // 1 / 255

// The InstanceInclusionMask of all four traversals (s_and_b32 x, 0xa0000000, dw48: 0xb5c, 0x1bf4,
// 0x2f6c, 0x4004).
constant uint MASK = 0xA0u;

#ifdef LEAK_PLUG
#define C_00625   fconst(0x3d800000u)  // 0.0625: leak-plug normal offset factor (x h)
#define C_025     fconst(0x3e800000u)  // 0.25: leak-plug dither step
#define C_000125  fconst(0x3aa3d70au)  // 0.00125: leak-plug camera pull-back factor
#define C_20      fconst(0x41a00000u)  // 20.0: leak-plug t-max
// The leak plug's InstanceInclusionMask: dword +48 bit 28 = mask byte bit 4 (0xb6c-0xb74).
constant uint LP_MASK = 0x10u;
#endif

// The alpha test's literal sampler {0x92, 0x00c00000, 0x18500000, 0} (0x143c-0x14ec): clamp to
// edge, bilinear, mip linear. The history gathers' {0x92, 0x00c00000, 0x14000000, 0}: clamp to
// edge (a gather does not filter; nearest is what Metal wants for the integer texture).
constexpr sampler alpha_sampler(address::clamp_to_edge, filter::linear, mip_filter::linear);
constexpr sampler gather_sampler(address::clamp_to_edge, filter::nearest);

#ifdef DEPTH_TEXTURE
#define DEPTH_T depth2d<float>
static inline float depth_at(DEPTH_T t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : 0.0f; }
#else
#define DEPTH_T texture2d<float>
static inline float depth_at(DEPTH_T t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)).x : 0.0f; }
#endif

// image_load outside the image: 0.
static inline float4 rdf(texture2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : float4(0.0f); }
// t209 .y as an integer (UNSURE 2 of part 1: an integer format, as 559d9f01's t120); a stencil
// view gives its value in x on Metal.
static inline uint st_at(texture2d<uint> t, uint x, uint y, uint stencil_in_x) {
    if (!(x < t.get_width() && y < t.get_height())) return 0u;
    uint4 v = t.read(uint2(x, y));
    return stencil_in_x != 0u ? v.x : v.y;
}

// ---- A (0x0-0x13c): the tile word of the group, the quad of the thread.
struct Tile {
    uint ox16, oy16;  // tileX * 16, tileY * 16
    uint tflg;        // tile >> 16 (bit 2 = tile bit 18: trace; bits 1-2 both: the dead cascade block)
};

static Tile load_tile(const device uchar *b32, uint bb32, const device uchar *t362, uint b362,
                      const device uchar *u31, uint b31, uint f31, uint g)
{
    // 0x60-0x110: the first active lane's load, broadcast: the same for every thread.
    uint k = ldc(b32, bb32, 0) & 31u;                            // s1 @0x80 s_bfe_u32 lit(0x00050000)
    uint base = ldc(t362, b362, ulong(k) * 8ul);                 // s1 @0xa8 (t362 stride 8)
    uint tile = load_format_x(u31, b31, f31, base + (g >> 1));   // v2 @0xbc buffer_load_format_x idxen
    Tile t;
    t.ox16 = (tile & 0xffu) << 4;                                // s2 @0xcc, @0xe8
    t.oy16 = ((tile >> 8) & 0xffu) << 4;                         // s8 @0xd4, s1 @0xe4
    t.tflg = tile >> 16;                                         // s3 @0xdc
    return t;
}

// ---- B (0x140-0x3e8): checkerboard pixel, 2x2 depth min/max, pixel choice.
struct Choice {
    bool in_uv;        // 0x1a8-0x1d8 (on the checkerboard pixel only)
    uint x, y;         // v5, v4: the chosen pixel
    float u, v;        // v7, v6
    float dsel;        // v13: raw depth of (x, y)
};

// The running select of 0x268-0x374 (and 0x4e24-0x4f30): a raw 0.0 is replaced by the sentinel,
// strict compare, ties keep the earlier index.
static inline uint pick_extreme(float4 d, bool use_max, thread float &best) {
    float sent = use_max ? C_MFMAX : C_FMAX;                     // v14 @0x25c
    best = (d.x == 0.0f) ? sent : d.x;                           // v16 @0x270
    uint bi = 0u;
    float c = (d.y == 0.0f) ? sent : d.y;                        // 0x284
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 1u; }
    c = (d.z == 0.0f) ? sent : d.z;                              // 0x2dc
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 2u; }
    c = (d.w == 0.0f) ? sent : d.w;                              // 0x330
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 3u; }
    return bi;
}

static inline float4 quad_depths(DEPTH_T t364, uint ex, uint ey) {
    return float4(depth_at(t364, ex, ey), depth_at(t364, ex | 1u, ey),          // v21 @0x220, v11 @0x228
                  depth_at(t364, ex, ey | 1u), depth_at(t364, ex | 1u, ey | 1u)); // v9 @0x234, v8 @0x240
}

static Choice choose_pixel(DEPTH_T t364, uint px0, uint py0, uint phase, uint frame, float iw, float ih)
{
    Choice c;
    uint hx = px0 >> 1, hy = py0 >> 1;                           // v0 @0x154, v1 @0x148
    uint ex = hx << 1, ey = hy << 1;                             // v2 @0x15c, v3 @0x158
    uint kk = (py0 >> 3) + (px0 >> 3) + phase;                   // v4 @0x170 (b33 dw55)
    uint dx = kk & 1u;                                           // v12 @0x17c
    uint dy = ((kk + 1u) >> 1) & 1u;                             // 0x178-0x188
    uint x = dx | ex, y = dy | ey;                               // v5 @0x184, v4 @0x188
    float u = iw * (float(x) + 0.5f);                            // v7 @0x190-0x1a0
    float v = ih * (float(y) + 0.5f);                            // v6 @0x194-0x1a4
    // 0x1a8-0x1d8: (NaN passes)
    c.in_uv = !((0.0f > u) || (1.0f <= u) || (0.0f > v) || (1.0f <= v));
    uint cbi = ((kk + 1u) & 2u) | dx;                            // v12 @0x204
    float4 d = quad_depths(t364, ex, ey);
    bool use_max = ((frame ^ (hy ^ hx)) & 1u) == 1u;             // vcc @0x258
    float best;
    uint bi = pick_extreme(d, use_max, best);
    if (cbi != bi) {                                             // 0x37c
        float r = 1.0f / fabs(best);                             // v14 @0x388
        float raw = (cbi == 1u) ? d.y : (cbi == 2u) ? d.z : (cbi == 3u) ? d.w : d.x;   // 0x394-0x3a4
        float e = -fabs(raw) * r + 1.0f;                         // v14 @0x3a8 v_mad
        if (!(C_SIM > fabs(e))) {                                // 0x3b0 (NaN -> switch)
            y = (bi >> 1) | ey;                                  // 0x3bc/0x3c8
            x = (bi & 1u) | ex;                                  // 0x3c0
            u = iw * (float(x) + 0.5f);                          // 0x3cc-0x3dc
            v = ih * (float(y) + 0.5f);                          // 0x3d0-0x3e0
            cbi = bi;                                            // 0x3e4
        }
    }
    c.x = x; c.y = y; c.u = u; c.v = v;
    c.dsel = (cbi == 3u) ? d.w : (cbi == 2u) ? d.z : (cbi == 1u) ? d.y : d.x;   // v13 @0x418-0x530
    return c;
}

// 12 + 12 bit octahedral normal in t205 .yzw (0x484-0x5ec).
static float3 oct24(float3 g) {
    uint b0 = cvt_u32(g.x * C_255), b1 = cvt_u32(g.y * C_255), b2 = cvt_u32(g.z * C_255);   // 0x484-0x4a4
    uint p = (b1 << 8) | b0;                                     // v13 @0x4a8
    uint p24 = (b2 << 16) | p;                                   // v14 @0x4b0
    float ou = float(p & 0xfffu);                                // 0x4b8/0x4d0
    float ov = float(bfe(p24, 12, 12));                          // 0x4c8/0x4e4
    ou = ou * C_OCT;                                             // 0x4e8
    ov = ov * C_OCT;                                             // 0x500
    ou = ou * 2.0f - 1.0f;                                       // 0x508
    ov = ov * 2.0f - 1.0f;                                       // 0x518
    float nz = 1.0f - fabs(ou);                                  // 0x520
    nz = nz - fabs(ov);                                          // 0x528
    bool cv = (0.0f <= ov);                                      // 0x538
    float tt = sat(max(-nz, -nz));                               // 0x548
    ov = ov + (cv ? -tt : tt);                                   // 0x554/0x568
    bool cu = (0.0f <= ou);                                      // 0x55c
    ou = ou + (cu ? -tt : tt);                                   // 0x56c/0x57c
    float l2 = ov * ov;                                          // 0x578
    l2 += ou * ou;                                               // 0x594
    l2 += nz * nz;                                               // 0x5a0
    float inv = rsqrt(l2);                                       // 0x5b0
    return float3(ou * inv, ov * inv, nz * inv);                 // v8, v10, v9 @0x5dc-0x5ec
}

// ---- C (0x3ec-0x7ac) / I (0x2914-0x2bc4): position, bias, normal flip of a pixel.
struct Surface {
    float svs;     // v11: signed view scale (sign = st flags)
    float avs;     // |svs|
    float b8;      // v21 / v22: 8 * b33.dw52 * |svs|
    float3 P;      // camera-relative position (before the bias)
    float3 N2;     // the normal, flipped toward -L for material 5
#ifdef LEAK_PLUG
    uint flipped;  // v26 @0x6f4 / 0x794: the flip happened (leak plug's offset choice)
#endif
};

static Surface surface(const device uchar *t16, uint b16, float u, float v, float depth, uint st, float3 N, uint mat,
                       float s19, float3 L)
{
    Surface s;
    float ndcY = v * -2.0f + 1.0f;                               // 0x420 / 0x299c v_mad
    float ndcX = u * 2.0f - 1.0f;                                // 0x4c0 / 0x29a4
    float rx = ldcf(t16, b16, 0x14) * ndcY;                      // 0x464 (t16 dw5)
    float ry = ldcf(t16, b16, 0x20) * ndcY;                      // 0x468 (dw8)
    float rz = ldcf(t16, b16, 0x2c) * ndcY;                      // 0x46c (dw11)
    rx += ldcf(t16, b16, 0x10) * ndcX;                           // 0x4dc (dw4)
    ry += ldcf(t16, b16, 0x1c) * ndcX;                           // 0x4e0 (dw7)
    rz += ldcf(t16, b16, 0x28) * ndcX;                           // 0x4f8 (dw10)
    float rayX = ldcf(t16, b16, 0x18) + rx;                      // 0x4fc (dw6)
    float rayY = ldcf(t16, b16, 0x24) + ry;                      // 0x510 (dw9)
    float rayZ = ldcf(t16, b16, 0x30) + rz;                      // 0x5c0 (dw12)
    uint st7 = st & 7u, st3 = st & 3u, st6 = (st >> 6) & 1u;     // 0x4d8, 0x574, 0x580/0x598
    float dpb = ldcf(t16, b16, 0x0c) + 1.0f;                     // 0x540 (dw3)
    float den = 1.0f / (dpb - depth);                            // 0x550/0x564
    float vs = ldcf(t16, b16, 0x08) * den;                       // 0x58c (dw2)
    bool neg = (st3 == 1u) || (st7 == 2u) || (st6 == 1u);        // s0 @0x584-0x5b4
    s.svs = neg ? -vs : vs;                                      // 0x5b8
    s.avs = fabs(s.svs);                                         // 0x5e4
    s.P = float3(rayX * fabs(s.svs) + 0.0f, rayY * fabs(s.svs) + 0.0f, rayZ * fabs(s.svs) + 0.0f);   // 0x5c4-0x5d4
    // C.2 (0x6c0-0x76c)
    float b8 = s19 * s.avs;                                      // 0x6ec
    s.b8 = C_8 * b8;                                             // 0x6f0
    bool not_st34 = (1u < (st7 - 3u));                           // 0x6d0/0x6e0 unsigned
    s.N2 = N;                                                    // 0x6d4-0x6dc
#ifdef LEAK_PLUG
    s.flipped = 0u;                                              // v26 @0x6f4
#endif
    if ((mat == 5u) && not_st34 && (st3 != 1u)) {                // 0x724-0x734
        float q = -L.y * N.y;                                    // 0x738-0x748 = -dot(L, N)
        q += -L.x * N.x;
        q += -L.z * N.z;
        bool f = (0.0f > q);                                     // 0x750
        s.N2 = f ? -N : N;                                       // 0x754-0x764
#ifdef LEAK_PLUG
        s.flipped = f ? 1u : 0u;                                 // v26 @0x794
#endif
    }
    return s;
}

// ---- D.1 (0x7b0-0x8b0) / I.4 (0x2bc8-0x2cc8): the ray. It starts 4096 up-light of the
// biased point and runs along L toward the surface, stopping t-min short of it.
struct ShadowRay {
    float3 O;
    float tmin1, tmax1;   // traversals 1 / 3
    float tmin2, tmax2;   // traversals 2 / 4
};

static ShadowRay shadow_ray(float3 P, float3 N2, float avs, float b8, float3 L)
{
    ShadowRay r;
    float bb = max(C_BIAS, b8);                                  // 0x6f8
    float h = 0.5f * bb;                                         // 0x700
    float dl = L.y * N2.y;                                       // 0x7b0
    dl += L.x * N2.x;                                            // 0x7d0
    dl += L.z * N2.z;                                            // 0x7ec
    float s = sat((avs + C_M140) * C_60);                        // 0x7c4/0x7dc clamp
    float sm = s * -2.0f + C_3;                                  // 0x800 v_madak
    float idl = max(C_01, fabs(dl));                             // 0x808
    float tmin1 = 0.5f * h;                                      // 0x814
    float oz = h * N2.z;                                         // 0x81c
    sm = s * sm;                                                 // 0x820
    idl = 1.0f / idl;                                            // 0x824
    float tmp = tmin1;                                           // 0x828
    float oy = h * N2.y;                                         // 0x82c
    float ox = h * N2.x;                                         // 0x838
    float ss = s * sm;                                           // 0x83c smoothstep
    P.z += 0.5f * oz;                                            // 0x848
    P.x += 0.5f * ox;                                            // 0x854
    P.y += 0.5f * oy;                                            // 0x858
    float k25 = ss * C_M5 + C_85;                                // 0x85c v_mad
    tmp += C_02 * idl;                                           // 0x868 v_mac
    r.O.x = C_4096 * -L.x + P.x;                                 // 0x878
    r.O.y = C_4096 * -L.y + P.y;                                 // 0x89c
    r.O.z = P.z + C_4096 * -L.z;                                 // 0x890 v_mac
    r.tmin2 = tmp + k25;                                         // 0x8b0
    r.tmin1 = tmin1;
    r.tmax1 = C_4096 - tmin1;                                    // 0x8c8
    r.tmax2 = C_4096 - r.tmin2;                                  // 0x191c
    return r;
}

// ---- The traversal (D.2 / D.3 / J / L): one query on a top level, mask 0xA0, back faces
// culled (the loop's constant 1, 0xfcc / 0x2064 / 0x33dc / 0x4474), t-min inclusive, t-max
// exclusive, the FIRST accepted triangle ends it (not the closest: UNSURE 4 of part 1).
// Opaque triangles (geometry bit 0 or instance flag bit 2, not instance flag bit 3: what
// rt_accel builds Metal's opacity from) are committed by Metal; a non-opaque one is a candidate
// decided here as at 0x1310-0x1510.
struct TraceHit {
    bool hit;
    float t;
    uint inst;   // Metal's instance index = the console's instance node (InstanceMeta)
    uint geo;    // GeometryIndex (leaf dword +48 >> 8)
};

#define ALPHA_INPUTS \
    const device uint *t340, uint n340, const device uchar *t347, uint b347, const device uchar *t351, uint b351, \
    HeapSlotP heap, uint nheap, thread uint *sc
#define ALPHA_NAMES t340, n340, t347, b347, t351, b351, heap, nheap, sc

// t340: 116 bytes (29 words) an element; buffer_load_dword idxen past the records: 0.
static inline uint mat_word(const device uint *t340, uint n340, uint g, uint dw) { return g < n340 ? t340[g * 29u + dw] : 0u; }

static bool accept_candidate(const device InstanceMeta *meta, uint nmeta, uint inst, uint geo, float t, float3 O, float3 L, ALPHA_INPUTS)
{
    uint dw48 = inst < nmeta ? meta[inst].id_mask : 0u;
    uint dw52 = inst < nmeta ? meta[inst].contribution_flags : 0u;
    uint ib = dw52 & 0x3fffu;                                    // v43 @0x134c/0x135c (mask BEFORE the add)
    // gi: the guard (s92 != 0 && node != 0, 0x1364) holds for every triangle a query reports.
    uint g = geo + ib;                                           // v43 @0x13cc (no mask after the add here)
    if ((mat_word(t340, n340, g, 1u) & 32u) == 0u) {             // 0x13d4-0x13e4
        sc[11] += 1u;
        return (mat_word(t340, n340, g, 0u) & 7u) == 3u;         // 0x13fc-0x1410
    }
    // 0x1418: alpha-tested. The world (camera-relative) hit point.
    sc[12] += 1u;
    float Hx = L.x * t + O.x;                                    // v46 @0x1478
    float Hy = L.y * t + O.y;                                    // v48 @0x142c
    float Hz = L.z * t + O.z;                                    // v49 @0x1434
    uint id = dw48;                                              // v46 @0x144c (instance dword +48)
    float thr = as_type<float>(mat_word(t340, n340, g, 21u));    // v43 @0x1458 (offset 84)
    uint kk2 = bfe(id, 10, 13);                                  // v46 @0x146c
    ulong e347 = ulong(kk2) * 68ul;
    uint tex_idx = ldc(t347, b347, e347 + 48ul);                 // s32 @0x148c (t347 dw12)
    uint j = (ldc(t347, b347, e347 + 60ul) >> 16) + (id & 0x3ffu);   // 0x1494-0x14a4 (t347 dw15)
    ulong e351 = ulong(j) * 32ul;                                // s[24:31] @0x14b0
    float p0 = ldcf(t351, b351, e351 + 0ul), p1 = ldcf(t351, b351, e351 + 4ul);
    float p2 = ldcf(t351, b351, e351 + 8ul), p3 = ldcf(t351, b351, e351 + 12ul);
    float p4 = ldcf(t351, b351, e351 + 16ul), p5 = ldcf(t351, b351, e351 + 20ul);
    float p6 = ldcf(t351, b351, e351 + 24ul), p7 = ldcf(t351, b351, e351 + 28ul);
    float uu = p1 * Hy;                                          // 0x14bc
    uu += p0 * Hx;                                               // 0x14cc
    uu = uu + (p2 * Hz + p3);                                    // 0x14c4/0x14e8
    float vv = p5 * Hy;                                          // 0x14c0
    vv += p4 * Hx;                                               // 0x14d4
    vv = vv + (p6 * Hz + p7);                                    // 0x14d8/0x14f0
    // image_sample_lz dmask 0x3 d16 of ResourceHeap[texIdx] (0x14e0, 0x14f8), .y (WORD_1, 0x1508).
    // A slot past the heap reads 0 (the console's: undefined data). The heap entry's min-LOD
    // clamp (what the converter's shaders clamp to) is honoured: LOD 0 clamped up to it.
    // (UNSURE: the slot's texture is taken as a 2D texture; a slot of another kind would be
    // undefined here.)
    float a = 0.0f;
    if (tex_idx < nheap) {
        float lod = max(0.0f, as_type<float>(uint(heap[tex_idx].meta & 0xfffffffful)));
        float4 smp = heap[tex_idx].tex.sample(alpha_sampler, float2(uu, vv), level(lod));
        a = float(half(smp.y));                                  // d16: the 16-bit result
    }
    return a >= thr;                                             // 0x1510
}

static TraceHit trace_first_accepted(instance_acceleration_structure tlas, const device InstanceMeta *meta, uint nmeta,
                                     float3 O, float3 L, float tmin, float tmax, ALPHA_INPUTS)
{
    TraceHit h;
    h.hit = false; h.t = tmax; h.inst = 0u; h.geo = 0u;
    // (No t can be tmin <= t < tmax: the loop accepts nothing.)
    if (!(tmax > tmin)) return h;
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::back);
    p.accept_any_intersection(true);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(O, L, tmin, tmax), tlas, MASK, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if (!(t >= tmin) || !(t < tmax)) continue;               // 0x12c0, 0x12c8
        uint inst = q.get_candidate_instance_id();
        uint geo = q.get_candidate_geometry_id();
        if (accept_candidate(meta, nmeta, inst, geo, t, O, L, ALPHA_NAMES)) {
            sc[13] += 1u;
            q.commit_triangle_intersection();                    // 0x1524-0x154c: lane done
            q.abort();
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        h.hit = true;
        h.t = q.get_committed_distance();
        h.inst = q.get_committed_instance_id();
        h.geo = q.get_committed_geometry_id();
    }
    return h;
}

#ifdef LEAK_PLUG
// ---- C.2' (0x6dc-0x7cc): who traces the leak plug (per thread: st and mat are per pixel):
// tile bit 29, st7 != 3, and (mat != 5 or the flip block ran, st3 != 1 and st7 not 3 or 4).
static inline bool leak_plug_condition(uint st, uint mat, uint bit29)
{
    uint st7 = st & 7u, st3 = st & 3u;
    bool flipC = (st3 != 1u) && (1u < (st7 - 3u)) && (mat == 5u);   // s1 @0x6ec, 0x734, 0x740, 0x754/0x760
    return (bit29 != 0u) && (st7 != 3u) && (flipC || (mat != 5u));  // 0x7a0-0x7c4
}

// ---- LP (0x7d0-0x1540): one short ray from the surface toward the light (-L) on the third top
// level t357 (T1 dword 40): mask 0x10, no face culling (the loop's constant 0, 0xfdc), opaque
// triangles only (a non-opaque one is never tested, 0x1290-0x12e4: a candidate is never
// committed here), t in [0, 20) (0x130c inclusive, 0x1318 exclusive), the first hit ends it.
// Returns the hit (lpHit; vis = 0 on a hit, 1 otherwise, 0x1530/0x1538). The console's
// 0xffff-step cap, which this program counts as a HIT (0x151c), has no counterpart: a query is
// never capped.
static bool leak_plug_trace(instance_acceleration_structure t357, float3 P, float3 N2, uint flipped, float b8, float avs,
                            uint x, uint y, float3 L)
{
    float bb = max(C_BIAS, b8);                                  // v17 @0x72c
    float h = 0.5f * bb;                                         // v23 @0x74c
    float off = (flipped == 0u) ? C_00625 * h : C_01;            // 0x830, 0x838, 0x854
    uint d = (y + x) & 3u;                                       // v26 @0x834/0x850
    float j = float(d) + 0.5f;                                   // 0x864 v_cvt_f32_ubyte0, 0x884
    float Oy = N2.y * off + P.y;                                 // v36 @0x868
    float Ox = N2.x * off + P.x;                                 // v29 @0x870
    float Oz = N2.z * off + P.z;                                 // v37 @0x878
    float k = (C_025 * j + 1.0f) * C_000125;                     // v17 @0x88c / 0x89c
    float l2 = Oy * Oy;                                          // v26 @0x898
    l2 += Ox * Ox;                                               // 0x8a4
    float pull = k * avs;                                        // v35 @0x8b0
    l2 += Oz * Oz;                                               // 0x8b4
    float r = rsqrt(l2);                                         // 0x8b8
    float ex_ = Ox * r, ey_ = Oy * r, ez_ = Oz * r;              // v32, v33, v34 @0x8d0-0x8d8
    float3 o = float3(-pull * ex_ + Ox,                          // v17 @0x8dc
                      -pull * ey_ + Oy,                          // v26 @0x8e4
                      -pull * ez_ + Oz);                         // v29 @0x8ec
    float3 dir = float3(0.0f - L.x, 0.0f - L.y, 0.0f - L.z);    // s46 @0x5a0, s45 @0x464, s74 @0x46c (unnormalised, as L)
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::none);
    p.accept_any_intersection(true);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(o, dir, 0.0f, C_20), t357, LP_MASK, p);          // tmax v33 @0x8f8
    while (q.next()) {
        // A candidate is a non-opaque triangle: ignored (LP.2.5), never committed.
    }
    // (Metal's ray interval is [0, C_20] inclusive; the title's traversal is [0, C_20) exclusive.)
    return q.get_committed_intersection_type() == intersection_type::triangle && q.get_committed_distance() < C_20;   // 0x1500-0x152c
}
#endif

// ---- E.1 (0x1718-0x18f4) / K (0x3b28-0x3d0c): after a hit on t355, whether the hit's material
// is the one t13 dword 452 names (part 2 R.1: t13, not b33) and its packed extent exceeds the
// bias: the history-reset flag. Returns flg (0 / 1).
static uint hit_flag(const device InstanceMeta *meta, uint nmeta, const device uint *t340, uint n340, uint want, TraceHit h, float b8)
{
    uint dw52 = h.inst < nmeta ? meta[h.inst].contribution_flags : 0u;   // v22 @0x1778
    uint g = (h.geo + dw52) & 0x3fffu;                           // 0x17dc/0x17f0 (mask AFTER the add)
    uint big = 0u;                                               // 0x17e8
    if (mat_word(t340, n340, g, 2u) == want) {                   // 0x17f8/0x1804
        uint w = mat_word(t340, n340, g, 22u);                   // 0x1818 (offset 88)
        float sc = exp2(float(int(w >> 27) - 24));               // 0x1824-0x186c
        float ax = (float(w & 0x1feu) * sc) * (((w & 1u) != 0u) ? -1.0f : 1.0f);
        float ay = (float((w >> 9) & 0x1feu) * sc) * ((((w >> 9) & 1u) != 0u) ? -1.0f : 1.0f);
        float az = (float((w >> 18) & 0x1feu) * sc) * ((((w >> 18) & 1u) != 0u) ? -1.0f : 1.0f);
        float l2 = ay * ay;                                      // 0x18a8-0x18b0
        l2 += ax * ax;
        l2 += az * az;
        big = (sqrt(l2) > b8) ? 0xffffffffu : 0u;                // 0x18b4-0x18bc
    }
    return (big == 0xffffffffu) ? 1u : 0u;                       // 0x18c8/0x18d0
}

// ---- E.2 (0x27a8-0x2854): first-pass visibility. No hit: 1; hit on t355: 0; hit only on t356:
// fades from 1 at a camera distance of 140 to 0 at 200 of the hit point. (Part 1's prose says
// "1 at <= 200, 0 at >= 260"; its formula, (|H| - 200) * -1/60 clamped, gives 140 / 200.)
#ifdef LEAK_PLUG
// (E.2' of e8c96235: the reset 0x2808 is absent: without a hit the thread keeps `vis_in`, the
// leak plug's 1 or 0; a hit gives 0, a traversal-2-only hit the far fade, which REPLACES a leak
// plug's 0 (no min).)
static float visibility_first(bool hit1, TraceHit h2, float3 O, float3 L, float vis_in)
#else
static float visibility_first(bool hit1, TraceHit h2, float3 O, float3 L)
#endif
{
    float3 H = float3(C_BIAS);                                   // 0x18dc-0x18f0
    bool hit2 = h2.hit;                                          // 0x27a8-0x27d4 (hk != 0 iff node != 0)
    if (hit2) {
        float t2 = h2.t;
        O.z += L.z * t2;                                         // 0x27e0 v_mac
        O.y += L.y * t2;
        O.x += L.x * t2;
        H = O;                                                   // 0x27ec-0x27f4
    }
#ifdef LEAK_PLUG
    float vis = vis_in;                                          // (0x35b4-0x360c: no reset)
#else
    float vis = 1.0f;                                            // 0x2808
#endif
    if (hit1 || hit2) {                                          // 0x27fc-0x2814
        vis = 0.0f;                                              // 0x2824
        if (!(hit1 || !hit2)) {                                  // 0x2818-0x2830
            float d2 = H.y * H.y;                                // 0x2834-0x283c
            d2 += H.x * H.x;
            d2 += H.z * H.z;
            vis = sat((sqrt(d2) + C_M200) * C_M60);              // 0x2840-0x284c
        }
    }
    return vis;
}

// ---- M (0x4bb8-0x4c50): the second pixel's visibility: the same, fused / legacy rounding.
static float visibility_second(bool hit3, TraceHit h4, float3 O, float3 L)
{
    float3 H = float3(C_BIAS);                                   // 0x4bbc-0x4bd0
    bool hit4 = h4.hit;                                          // 0x4bb8/0x4bc4
    if (hit4) {
        float t4 = h4.t;
        O.z = fma(L.z, t4, O.z);                                 // 0x4bd8-0x4be0 v_fmac
        O.y = fma(L.y, t4, O.y);
        O.x = fma(L.x, t4, O.x);
        H = O;                                                   // 0x4be4-0x4bec
    }
    float vis = 1.0f;                                            // 0x4c00
    if (hit3 || hit4) {                                          // 0x4bf4-0x4c0c
        vis = 0.0f;                                              // 0x4c1c
        if (!(hit3 || !hit4)) {                                  // 0x4c10-0x4c28
            float d2 = lmul(H.x, H.x);                           // 0x4c2c-0x4c34
            d2 = fma(H.y, H.y, d2);
            d2 = fma(H.z, H.z, d2);
            vis = sat(lmul(sqrt(d2) + C_M200, C_M60));           // 0x4c38-0x4c44
        }
    }
    return vis;
}

// What one pass (first or second pixel) traces: both structures, the flag, the visibility.
struct PassResult {
    float vis;
    uint flg;
};

static PassResult trace_pass(instance_acceleration_structure t355, instance_acceleration_structure t356,
                             const device InstanceMeta *meta355, uint n355, const device InstanceMeta *meta356, uint n356,
#ifdef LEAK_PLUG
                             ShadowRay r, float3 L, float b8, uint want, bool second, float vis_in, ALPHA_INPUTS)
#else
                             ShadowRay r, float3 L, float b8, uint want, bool second, ALPHA_INPUTS)
#endif
{
    PassResult res;
    // Traversal 1 / 3 on t355 [tmin1, 4096 - tmin1).
    sc[second ? 7 : 2] += 1u;
    TraceHit h1 = trace_first_accepted(t355, meta355, n355, r.O, L, r.tmin1, r.tmax1, ALPHA_NAMES);
    bool hit1 = false;                                           // v23 @0x1720 / v24 @0x3b30
    res.flg = 0u;                                                // v22 @0x1724 / v23 @0x3b34
    if (h1.hit) {                                                // 0x172c / 0x3b3c
        sc[second ? 8 : 3] += 1u;
        res.flg = hit_flag(meta355, n355, t340, n340, want, h1, b8);
        hit1 = true;                                             // 0x18cc / 0x3cdc (-1)
    }
    // Traversal 2 / 4 on t356 [tmin2, 4096 - tmin2), only without a hit in 1 / 3
    // (0x18f8 / 0x3d08). The instance is not kept; nothing is read from the structure after it.
    TraceHit h2;
    h2.hit = false; h2.t = r.tmax2; h2.inst = 0u; h2.geo = 0u;
    if (!hit1) {
        sc[second ? 9 : 4] += 1u;
        h2 = trace_first_accepted(t356, meta356, n356, r.O, L, r.tmin2, r.tmax2, ALPHA_NAMES);
        if (h2.hit) sc[second ? 10 : 5] += 1u;
    }
#ifdef LEAK_PLUG
    // (The second pass has no leak plug and keeps the sister's reset: I.3, M.)
    res.vis = second ? visibility_second(hit1, h2, r.O, L) : visibility_first(hit1, h2, r.O, L, vis_in);
#else
    res.vis = second ? visibility_second(hit1, h2, r.O, L) : visibility_first(hit1, h2, r.O, L);
#endif
    return res;
}

// ---- N.2-N.5 (0x4cb0-0x54d0): reprojection and the history blend, for a thread whose history
// is not reset. Reads at P* = (xP, yP) (the first pass's pixel, or the second pixel after the
// second pass) with its u, v and svs; the quad's depths; the first pixel's (unflipped) normal.
// Returns the blended visibility and sets cnt.
#define HISTORY_INPUTS \
    DEPTH_T t364, texture2d<uint> t209, texture2d<float> t363, texture2d<float> t365, texture2d<uint> t366, \
    const device uchar *t16, uint b16, const device uchar *t13, uint b13, const device uchar *b17, uint bb17, \
    const device uchar *b33, uint bb33, const device uchar *t10, uint b10, uint stencil_in_x, thread uint *sc

#ifdef LEAK_PLUG
static float history_blend(HISTORY_INPUTS, uint xP, uint yP, float uP, float vP, float svsP, uint ex, uint ey, float3 N,
                           bool halve_cap, float vis, thread float &cnt)
#else
static float history_blend(HISTORY_INPUTS, uint xP, uint yP, float uP, float vP, float svsP, uint ex, uint ey, float3 N,
                           float vis, thread float &cnt)
#endif
{
    // N.2 (0x4cb0-0x4f7c)
    uint stP = st_at(t209, xP, yP, stencil_in_x);                // v17 @0x4cbc
    float ndcY = fma(vP, -2.0f, 1.0f);                           // 0x4ccc
    float ndcX = fma(uP, 2.0f, -1.0f);                           // 0x4cd4
    uint ph = (yP ^ xP) >> 1;                                    // 0x4cdc/0x4ce0
    float4 d = quad_depths(t364, ex, ey);                        // 0x4ce8-0x4d08
    uint frame = ldc(t13, b13, 0x5f0);                           // s2 @0x4d40 (dw380)
    float rY = fma(ldcf(t16, b16, 0x20), ndcY, ldcf(t16, b16, 0x24));   // 0x4d48 dw8, dw9
    rY = fma(ldcf(t16, b16, 0x1c), ndcX, rY);                    // 0x4d60 dw7
    float rX = fma(ldcf(t16, b16, 0x14), ndcY, ldcf(t16, b16, 0x18));   // 0x4d50 dw5, dw6
    rX = fma(ldcf(t16, b16, 0x10), ndcX, rX);                    // 0x4d64 dw4
    float rZ = fma(ldcf(t16, b16, 0x2c), ndcY, ldcf(t16, b16, 0x30));   // 0x4d58 dw11, dw12
    rZ = fma(ldcf(t16, b16, 0x28), ndcX, rZ);                    // 0x4d68 dw10
    float dn = lmul(rY, N.y);                                    // 0x4d6c
    dn = fma(rX, N.x, dn);                                       // 0x4d70
    dn = fma(rZ, N.z, dn);                                       // 0x4d8c
    float lo = ldcf(b17, bb17, 0x100), hi = ldcf(b17, bb17, 0x104);   // b17 dw64, dw65
    float rng = 1.0f / (hi - lo);                                // 0x4d80/0x4d98
    bool use_max = ((frame ^ ph) & 1u) == 1u;                    // 0x4db0
    float dz = fabs(svsP) - lo;                                  // 0x4da0
    float g = 1.0f - fabs(dn);                                   // 0x4da8
    float g2 = lmul(g, g);                                       // 0x4db4
    float sf = sat(lmul(dz, rng));                               // 0x4db8
    float tolA = fma(C_5, g2, 1.0f);                             // 0x4dc8
    float thrD = fma(g2, C_001, C_SIM);                          // 0x4dd4
    float capf = fma(C_12, sf, 4.0f);                            // 0x4de0
    bool st3P = (stP & 7u) == 3u;                                // 0x4df0/0x4df4
    float tol = st3P ? C_40 : 4.0f * tolA;                       // 0x4dfc/0x4e04
    thrD = st3P ? C_0035 : thrD;                                 // 0x4e10
    float cap = float(cvt_i32(capf));                            // 0x4e00/0x4e1c (truncate)
#ifdef LEAK_PLUG
    // N.2 of e8c96235: halved (v_mul_legacy 0.5, 0x5b84) when tile bits 17 and 18 are both set
    // (s94, 0x5bb0): [2, 8] instead of [4, 16].
    if (halve_cap) cap = lmul(0.5f, cap);
#endif
    float best;
    uint bi = pick_extreme(d, use_max, best);                    // 0x4e24-0x4f30
    uint xR = ex, yR = ey;                                       // v2, v3
    float dR = d.x;                                              // v13
    if (bi != 0u) {                                              // 0x4f38
        float e = fma(-fabs(d.x), 1.0f / fabs(best), 1.0f);      // 0x4f40/0x4f4c
        if (fabs(e) >= thrD) {                                   // 0x4f54 (NaN -> no switch)
            yR = (bi >> 1) | ey;                                 // 0x4f60/0x4f74
            xR = (bi & 1u) | ex;                                 // 0x4f64
            dR = (bi == 3u) ? d.w : (bi == 2u) ? d.z : d.y;      // 0x4f6c/0x4f78
        }
    }

    // N.3 (0x4f80-0x4ff4)
    float W = ldcf(t16, b16, 0x44), Hgt = ldcf(t16, b16, 0x48);  // s56, s57 (dw17, dw18)
    float iW = ldcf(t16, b16, 0x4c), iH = ldcf(t16, b16, 0x50);  // s58, s59 (dw19, dw20)
    float cx = float(xR) + 0.5f, cy = float(yR) + 0.5f;          // 0x4f90-0x4f9c
    float2 mv = rdf(t363, xR, yR).xy;                            // 0x4fa4 dmask 0x3
    float qy = mv.y + cy;                                        // 0x4fb0
    float qx = mv.x + cx;                                        // 0x4fb4
    float pv = lmul(iH, qy);                                     // 0x4fb8
    float pu = lmul(iW, qx);                                     // 0x4fbc
    float tY = fma(pv, 2.0f, -1.0f);                             // 0x4fc0
    float pX = fma(pu, 2.0f, -1.0f);                             // 0x4fc8
    bool inside = (fabs(tY) < 1.0f) && (fabs(pX) < 1.0f);        // 0x4fd0-0x4fec (NaN -> out)
    float pv2 = fma(iH, qy, pv);                                 // 0x4fe0
    cnt = 1.0f;                                                  // 0x4fe8
    if (!inside) return vis;                                     // 0x4ff0 (out of screen: unchanged)

    // N.4 (0x4ff8-0x5420)
    float fu = fma(W, pu, -0.5f);                                // 0x5010
    float fv = fma(Hgt, pv, -0.5f);                              // 0x5018
    uint stR = st_at(t209, xR, yR, stencil_in_x);                // 0x5020
    float H2 = lmul(Hgt, 0.5f);                                  // 0x5028
    float gx = floor(fu) + 1.0f, gy = floor(fv) + 1.0f;          // 0x5034-0x5050
    float hy = fma(H2, pv, C_M025);                              // 0x5054
    float iH2 = 1.0f / H2;                                       // 0x5060
    float W2 = lmul(W, 0.5f);                                    // 0x5064
    float2 cF = float2(lmul(iW, gx), lmul(iH, gy));              // 0x506c/0x5070
    float hyF = floor(hy) + 1.0f;                                // 0x5074/0x5098
    float cy2 = cy + cy;                                         // 0x5078
    float hx = fma(W2, pu, C_M025);                              // 0x507c
    float iW2 = 1.0f / W2;                                       // 0x5088
    // image_gather4_lz without a printed dmask: component .x (UNSURE 2 of part 2). Metal's
    // gather order is D3D's: x = (u0, v1), y = (u1, v1), z = (u1, v0), w = (u0, v0).
    float4 D = t365.gather(gather_sampler, cF);                  // 0x5090
    float cyN = fma(-cy2, iH, 1.0f);                             // 0x509c
    float hxF = floor(hx) + 1.0f;                                // 0x50a4/0x50c0
    float cx2 = cx + cx;                                         // 0x50a8
    float fy = fract(hy);                                        // 0x50bc
    float pY = 1.0f - pv2;                                       // 0x50c4
    float2 cH = float2(lmul(hxF, iW2), lmul(hyF, iH2));          // 0x50c8/0x50d8
    float cxN = fma(cx2, iW, -1.0f);                             // 0x50cc
    float fx = fract(hx);                                        // 0x50d4
    uint4 Hh = t366.gather(gather_sampler, cH);                  // 0x50f4
    float wz = lmul(1.0f - fy, fx);                              // 0x50dc/0x50fc  texel z = (u1, v0)
    float ww = lmul(1.0f - fy, 1.0f - fx);                       // 0x50f0/0x510c  texel w = (u0, v0)
    float wy = lmul(fy, fx);                                     // 0x5148         texel y = (u1, v1)
    float wx = lmul(1.0f - fx, fy);                              // 0x5158         texel x = (u0, v1)
    float cY = fma(ldcf(t16, b16, 0x20), cyN, ldcf(t16, b16, 0x24));   // 0x50e0 dw8, dw9
    cY = fma(ldcf(t16, b16, 0x1c), cxN, cY);                     // 0x5108 dw7
    float cX = fma(ldcf(t16, b16, 0x14), cyN, ldcf(t16, b16, 0x18));   // 0x50e8 dw5, dw6
    cX = fma(ldcf(t16, b16, 0x10), cxN, cX);                     // 0x5110 dw4
    float cZ = fma(ldcf(t16, b16, 0x2c), cyN, ldcf(t16, b16, 0x30));   // 0x5150 dw11, dw12
    cZ = fma(ldcf(t16, b16, 0x28), cxN, cZ);                     // 0x5164 dw10
    float RY = fma(ldcf(b33, bb33, 0x14), pY, ldcf(b33, bb33, 0x18));  // 0x5120 b33 dw5, dw6
    RY = fma(ldcf(b33, bb33, 0x10), pX, RY);                     // 0x513c dw4
    float RX = fma(ldcf(b33, bb33, 0x04), pY, ldcf(b33, bb33, 0x08));  // 0x5128 dw1, dw2
    RX = fma(ldcf(b33, bb33, 0x00), pX, RX);                     // 0x5140 dw0
    float RZ = fma(ldcf(b33, bb33, 0x24), pY, ldcf(b33, bb33, 0x28));  // 0x5130 dw9, dw10
    RZ = fma(ldcf(b33, bb33, 0x20), pX, RZ);                     // 0x5144 dw8
    float vsR = lmul(ldcf(t16, b16, 0x08), 1.0f / ((ldcf(t16, b16, 0x0c) + 1.0f) - dR));   // 0x5118-0x5168
    cnt = 1.0f;                                                  // 0x515c
    float iHf = 1.0f / Hgt;                                      // 0x5160
    bool negR = ((stR & 3u) == 1u) || ((stR & 7u) == 2u) || (((stR >> 6) & 1u) == 1u);   // 0x5170-0x5198
    float svsR = negR ? -vsR : vsR;                              // 0x519c
    float a = fabs(svsR);
    float c12 = ldcf(b33, bb33, 0x30), c13 = ldcf(b33, bb33, 0x34), c14 = ldcf(b33, bb33, 0x38);   // b33 dw12-14
    float l68 = ldcf(t10, b10, 0x110), l69 = ldcf(t10, b10, 0x114), l70 = ldcf(t10, b10, 0x118);   // t10 dw68-70
    float dist[4];
    for (uint k = 0u; k < 4u; k++) {                             // x, y, z, w
        float Dk = fabs(D[k]);
        float dX = fma(cX, a, -lmul(RX, Dk)) + c12;
        float dY = fma(cY, a, -lmul(RY, Dk)) + c13;
        float dZ = fma(cZ, a, -lmul(RZ, Dk)) + c14;
        float q = fma(dX, -l68, -lmul(l69, dY));
        q = fma(-dZ, l70, q);
        float l2 = lmul(dY, dY);
        l2 = fma(dX, dX, l2);
        l2 = fma(dZ, dZ, l2);
        l2 = fma(-q, q, l2);
        dist[k] = sqrt(l2);                                      // 0x5340-0x53a4
    }
    float tolS = tol * ((0.0f > svsR) ? 2.0f : C_12);            // 0x52e0/0x531c/0x5348 (v_mul_f32)
    float foot = lmul(lmul(a, ldcf(t16, b16, 0x04)), iHf);       // 0x5304/0x5344 (t16 dw1)
    float lim = lmul(tolS, foot);                                // 0x536c
    uint nk[4];
    float ok[4];
    for (uint k = 0u; k < 4u; k++) {
        nk[k] = bfe(Hh[k], 8, 4);                                // 0x5364-0x5394
        ok[k] = (nk[k] != 0u && dist[k] < lim) ? 1.0f : 0.0f;   // 0x53d0-0x53f4
    }
    float Wz = lmul(wz, ok[2]);                                  // 0x53fc
    float Wy = lmul(wy, ok[1]);                                  // 0x5400
    float Wx = lmul(wx, ok[0]);                                  // 0x5408
    float sum = fma(ww, ok[3], Wz) + fma(wx, ok[0], Wy);         // 0x540c-0x5420
    float Ww = lmul(ww, ok[3]);                                  // 0x541c

    // N.5 (0x5424-0x54d0)
    if (C_BIAS < sum) {                                          // 0x5424
        sc[15] += 1u;
        float is = 1.0f / sum;                                   // 0x5430
        Wz = lmul(is, Wz); Ww = lmul(is, Ww); Wy = lmul(is, Wy); Wx = lmul(is, Wx);   // 0x5450-0x545c
        float n = lmul(float(nk[2]), Wz);                        // 0x5434/0x5464
        n = fma(float(nk[3]), Ww, n);                            // 0x5478
        n = fma(float(nk[1]), Wy, n);                            // 0x5484
        n = fma(float(nk[0]), Wx, n);                            // 0x548c
        n = n + 1.0f;                                            // 0x549c
        // History texels hold round(255 * sqrt(vis)): squared back.
        float hz = lmul(C_1_255, float(Hh.z & 0xffu)); hz = lmul(hz, hz);   // 0x543c-0x5460
        float hw = lmul(C_1_255, float(Hh.w & 0xffu)); hw = lmul(hw, hw);   // 0x5440-0x5494
        float hyv = lmul(C_1_255, float(Hh.y & 0xffu)); hyv = lmul(hyv, hyv);   // 0x546c-0x5488
        float hxv = lmul(C_1_255, float(Hh.x & 0xffu)); hxv = lmul(hxv, hxv);   // 0x5490-0x54b0
        float hv = lmul(hz, Wz);                                 // 0x5498-0x54bc
        hv = fma(hw, Ww, hv);
        hv = fma(hyv, Wy, hv);
        hv = fma(hxv, Wx, hv);
        cnt = min(n, cap);                                       // 0x54ac
        float r = 1.0f / max(1.0f, cnt);                         // 0x54b8/0x54c0
        vis = fma(r, vis - hv, hv);                              // 0x54c4-0x54cc
    }
    return vis;
}

// ---- O (0x54d4-0x5510): pack and store: bits 0-7 = round(255 sqrt(vis)), bits 8-11 = the
// history count (0 = reset), in all four components of u44 at the quad's half-res texel.
#ifdef LEAK_PLUG
// (O' of e8c96235: bit 13 = the first pixel's leak-plug hit, 0x6274 / 0x629c v_or3.)
static inline void store_packed(texture2d<uint, access::write> u44, uint hx, uint hy, float vis, float cnt, uint lp_hit)
#else
static inline void store_packed(texture2d<uint, access::write> u44, uint hx, uint hy, float vis, float cnt)
#endif
{
    float sv = sqrt(vis);                                        // 0x54d4
    uint c4 = min(15u, cvt_u32(cnt + 0.5f));                     // 0x54d8-0x54ec
    uint b = cvt_u32(fma(C_255, sv, 0.5f));                      // 0x54e0/0x54f0
#ifdef LEAK_PLUG
    uint lb = (lp_hit != 0u) ? 0x2000u : 0u;                     // v4 @0x6274
    uint packed = (c4 << 8) | lb | b;                            // 0x6298 / 0x629c
#else
    uint packed = (c4 << 8) | b;                                 // 0x54f4
#endif
    if (hx < u44.get_width() && hy < u44.get_height()) u44.write(uint4(packed), uint2(hx, hy));   // 0x5508
}

kernel void cs_rt_distant_shadow_trace32_tiled(
    instance_acceleration_structure t355 [[buffer(0)]],   // TLAS 1 (T1 dword 24): traversals 1, 3
    instance_acceleration_structure t356 [[buffer(1)]],   // TLAS 2 (T1 dword 8): traversals 2, 4
    const device InstanceMeta *meta355 [[buffer(2)]],
    const device InstanceMeta *meta356 [[buffer(3)]],
    const device uchar *t16 [[buffer(4)]],                // view (T1 dword 32)
    const device uchar *b32 [[buffer(5)]],                // (T1 dword 88)
    const device uchar *t362 [[buffer(6)]],               // tile list starts (T1 dword 16)
    const device uchar *u31 [[buffer(7)]],                // tile words (T0 dword 480, typed)
    const device uchar *b33 [[buffer(8)]],                // (T0 dword 560)
    const device uchar *t13 [[buffer(9)]],                // frame (T0 dword 80)
    const device uchar *t347 [[buffer(10)]],              // (T0 dword 8)
    const device uint *t340 [[buffer(11)]],               // materials, 29 words (T0 dword 64)
    const device uchar *t351 [[buffer(12)]],              // planar UV rows (T0 dword 168)
    const device uchar *b17 [[buffer(13)]],               // (T1 dword 112)
    const device uchar *t10 [[buffer(14)]],               // (T1 dword 0)
    const device uchar *b18 [[buffer(15)]],               // light basis (T1 dword 96)
    XH_HEAP_PARAM(HeapSlotP, heap) [[buffer(16)]],           // the ResourceHeap (user data 6)
    constant Args &a [[buffer(17)]],
    // What a run says about the kernel (the host's `rt-metal` line): threads in view, sky
    // quads, traversal 1 rays / hits, traversal 2 rays / hits, groups taking the second pass,
    // traversal 3 rays / hits, traversal 4 rays / hits, non-opaque candidates decided by the
    // material word, alpha-tested candidates, non-opaque candidates accepted, threads whose
    // history is reset, threads blended with history.
    device atomic_uint *stats [[buffer(18)]],
#ifdef LEAK_PLUG
    // (stats 16-18: threads tracing the leak plug, leak-plug hits, texels stored with bit 13.)
    instance_acceleration_structure t357 [[buffer(19)]],  // leak-plug top level (T1 dword 40)
#endif
    DEPTH_T t364 [[texture(0)]],                          // raw depth (T1 dword 56)
    texture2d<float> t205 [[texture(1)]],                 // octahedral normal (T0 dword 416)
    texture2d<uint> t209 [[texture(2)]],                  // flags (T0 dword 200)
    texture2d<float> t204 [[texture(3)]],                 // material id in .w (T0 dword 240)
    texture2d<float> t363 [[texture(4)]],                 // motion (T1 dword 72)
    texture2d<float> t365 [[texture(5)]],                 // previous linear depth (T1 dword 64)
    texture2d<uint> t366 [[texture(6)]],                  // history (T1 dword 48)
    texture2d<uint, access::write> u44 [[texture(7)]],    // output (T1 dword 80)
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    XH_HEAP_LOCAL(HeapSlotP, heap)
    // The wave's cross-lane values (part 1 H, part 2 Q).
    threadgroup float g_vis[32];
    threadgroup uint g_flg[32];
    threadgroup uint g_active[32];
    threadgroup uint g_flg2[32];

    uint lx = local.x, ly = local.y;
    uint lane = ly * 8u + lx;                                    // v_mbcnt_lo (8 x 4 = the wave)
    const uint n340 = a.n340, b347 = a.b347, b351 = a.b351, nheap = a.nheap;

    // ---- A
    uint g = group.x;                                            // s7 -> s2 @0x24 (UNSURE 1 of part 1)
    Tile tl = load_tile(b32, a.b32, t362, a.b362, u31, a.b31, a.f31, g);
    uint px0 = tl.ox16 + (lx << 1);                              // 0x114
    uint py0 = tl.oy16 + ((ly << 1) + ((g << 3) & 8u));          // 0x48, 0x118
    float W = ldcf(t16, a.b16, 0x44), Hgt = ldcf(t16, a.b16, 0x48);   // s16, s17 (dw17, dw18)
    float iW = ldcf(t16, a.b16, 0x4c), iH = ldcf(t16, a.b16, 0x50);   // s18, s19 (dw19, dw20)
    bool alive = (W > float(px0)) && (Hgt > float(py0));         // 0x128-0x13c
    uint hx = px0 >> 1, hy = py0 >> 1;
    uint ex = hx << 1, ey = hy << 1;

    // ---- B
    uint frame = ldc(t13, a.b13, 0x5f0);                         // s0 @0x218 (t13 dw380)
    Choice ch = choose_pixel(t364, px0, py0, ldc(b33, a.b33, 0xdc), frame, iW, iH);
    alive = alive && ch.in_uv;                                   // execz -> s_endpgm otherwise

    // ---- C, D, E: the first pass.
    bool trace = ((tl.tflg >> 2) & 1u) != 0u;                    // tile bit 18 (s87; C.2, 0x7a4)
    float3 L = float3(ldcf(b18, a.b18, 0x08), ldcf(b18, a.b18, 0x18), ldcf(b18, a.b18, 0x28));   // b18 dw2, dw6, dw10
    float s19 = ldcf(b33, a.b33, 0xd0);                          // b33 dw52 @0x6c8
    uint want = ldc(t13, a.b13, 0x710);                          // t13 dw452 (part 2 R.1)
#ifdef LEAK_PLUG
    uint lp_bit29 = (tl.tflg >> 13) & 1u;                        // s2 @0x758 s_bfe_u32 (tile word bit 29)
    bool halve_cap = (tl.tflg & 6u) == 6u;                       // s94 @0x200-0x210 (tile bits 17 and 18)
    // vis = 1 (v12 @0x7b4) also for the threads that skip the leak plug. (UNSURE 1 of e8c96235:
    // the console's leak-plug loop uses v12 as its readlane cache with v_writelane_b32, which
    // writes lanes 0-7 and 12-14 whatever exec is, so in a wave where only some lanes run the leak
    // plug, non-leak-plug lanes among those keep a garbage vis. Read as a compiler artefact: the
    // intended 1.0 is written here, as the specification recommends.)
    float vis = 1.0f;
    uint lp_hit = 0u;                                            // v17 @0x7b8
    // flg of an untraced thread: 1 ^ v29 = !(tile bit 29) (E.3', 0x3614); traced threads overwrite it.
    uint flg = 1u ^ lp_bit29;
#else
    float vis = 1.0f;                                            // v12 @0x79c
    uint flg = 1u;                                               // v22 @0x7a0
#endif
    uint sc[19] = {};
    float3 N = float3(0.0f);
    float svsP = 0.0f;
    bool sky = false;
    if (alive) {
        sc[0] += 1u;
        N = oct24(rdf(t205, ch.x, ch.y).yzw);                    // 0x43c dmask 0xe
        uint st = st_at(t209, ch.x, ch.y, a.stencil_in_x);       // 0x474 dmask 0x2
        uint mat = cvt_u32(rdf(t204, ch.x, ch.y).w * C_255) & 31u;   // 0x704-0x720 dmask 0x8
        Surface sf = surface(t16, a.b16, ch.u, ch.v, ch.dsel, st, N, mat, s19, L);
        svsP = sf.svs;
#ifdef LEAK_PLUG
        // LP (0x7c8-0x1540), per thread, before traversals 1 and 2 and whatever they find.
        if (leak_plug_condition(st, mat, lp_bit29)) {
            sc[16] += 1u;
            bool occ = leak_plug_trace(t357, sf.P, sf.N2, sf.flipped, sf.b8, sf.avs, ch.x, ch.y, L);
            vis = occ ? 0.0f : 1.0f;                             // v12 @0x1530
            lp_hit = occ ? 1u : 0u;                              // v17 @0x1538
            if (occ) sc[17] += 1u;
        }
#endif
        if (trace) {
            ShadowRay r = shadow_ray(sf.P, sf.N2, sf.avs, sf.b8, L);
#ifdef LEAK_PLUG
            // (Run under the sister's condition, tile bit 18, not gated by the leak plug: D.2.)
            PassResult pr = trace_pass(t355, t356, meta355, a.n355, meta356, a.n356, r, L, sf.b8, want, false, vis, ALPHA_NAMES);
#else
            PassResult pr = trace_pass(t355, t356, meta355, a.n355, meta356, a.n356, r, L, sf.b8, want, false, ALPHA_NAMES);
#endif
            vis = pr.vis;
            flg = pr.flg;
        }
        // E.3 (0x2868-0x2884): a sky quad stores 0 and is done.
        if (ch.dsel == 0.0f) {
            sky = true;
            sc[1] += 1u;
            if (hx < u44.get_width() && hy < u44.get_height()) u44.write(uint4(0u), uint2(hx, hy));
        }
    }
    bool active = alive && !sky;                                 // exec at 0x2894
    g_vis[lane] = vis;
    g_flg[lane] = flg;
    g_active[lane] = active ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- F (0x2894-0x2910): the wave-wide decision, over the threads with dsel != 0.
    bool any_active = false, any_diff = false, any_flg = false;
    float first = 0.0f;
    for (uint k = 0u; k < 32u; k++) {
        if (g_active[k] == 0u) continue;
        if (!any_active) { first = g_vis[k]; any_active = true; }   // readfirstlane @0x2894
        if (!(g_vis[k] == first)) any_diff = true;               // 0x289c-0x28b0 (NaN differs)
        if (g_flg[k] != 0u) any_flg = true;                      // 0x28a4/0x28b8
    }
    int v13 = -1;                                                // 0x2898
    if (!any_flg) v13 = (ldc(b33, a.b33, 0xd4) != 0u) ? -1 : 0;  // 0x28c0-0x28d4 (b33 dw53)
    uint c57 = ldc(b33, a.b33, 0xe4);                            // 0x28d8 (b33 dw57)
    bool second = any_active && !(v13 != -1 && (c57 & 16u) == 0u) && any_diff;   // 0x28f0-0x2910
    if (second && lane == 0u) sc[6] += 1u;

    // ---- I-M: the second pass, the diagonally opposite pixel of the quad.
    uint xP = ch.x, yP = ch.y;
    float uP = ch.u, vP = ch.v;
    uint flg2 = 0u;
    if (second && active) {
        uint x2 = ((ch.x & 1u) | ex) ^ 1u;                       // 0x291c/0x2944
        uint y2 = ((ch.y & 1u) | ey) ^ 1u;                       // 0x2924/0x2948
        uint st2 = st_at(t209, x2, y2, a.stencil_in_x);          // 0x295c
        float d2 = depth_at(t364, x2, y2);                       // 0x2980
        float u2 = iW * (float(x2) + 0.5f);                      // 0x2958-0x2998
        float v2 = iH * (float(y2) + 0.5f);
        uint mat2 = cvt_u32(rdf(t204, x2, y2).w * C_255) & 31u;  // 0x2b44-0x2b60
        // No normal, u,v bounds or sky test for the second pixel: the first pixel's normal N
        // (UNSURE 6 of part 2, kept).
        Surface sf = surface(t16, a.b16, u2, v2, d2, st2, N, mat2, s19, L);
        float vis2 = 1.0f;                                       // 0x2bb4
        flg2 = 1u;                                               // 0x2bb8
        if (trace) {                                             // 0x2bc4
            ShadowRay r = shadow_ray(sf.P, sf.N2, sf.avs, sf.b8, L);
#ifdef LEAK_PLUG
            PassResult pr = trace_pass(t355, t356, meta355, a.n355, meta356, a.n356, r, L, sf.b8, want, true, 1.0f, ALPHA_NAMES);
#else
            PassResult pr = trace_pass(t355, t356, meta355, a.n355, meta356, a.n356, r, L, sf.b8, want, true, ALPHA_NAMES);
#endif
            vis2 = pr.vis;
            flg2 = pr.flg;
        }
        vis = (vis2 + vis) * 0.5f;                               // 0x4c58 div:2
        xP = x2; yP = y2; uP = u2; vP = v2; svsP = sf.svs;       // P* is the second pixel from here
    }
    g_flg2[lane] = (second && active && flg2 != 0u) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (second && v13 != -1) {                                   // 0x4c54-0x4c80
        bool any2 = false;
        for (uint k = 0u; k < 32u; k++) any2 = any2 || (g_flg2[k] != 0u);
        v13 = any2 ? -1 : 0;
    }
    if (active) {
        uint v14 = (v13 == -1) ? 1u : 0u;                            // 0x28e0 / 0x4c88

        // ---- N.1 (0x4c94-0x4cac): reset -> count 0.
        float cnt = (v14 != 0u) ? 0.0f : 1.0f;
        if (v14 != 0u) {
            sc[14] += 1u;
        } else {
#ifdef LEAK_PLUG
            vis = history_blend(t364, t209, t363, t365, t366, t16, a.b16, t13, a.b13, b17, a.b17, b33, a.b33, t10, a.b10,
                                a.stencil_in_x, sc, xP, yP, uP, vP, svsP, ex, ey, N, halve_cap, vis, cnt);
#else
            vis = history_blend(t364, t209, t363, t365, t366, t16, a.b16, t13, a.b13, b17, a.b17, b33, a.b33, t10, a.b10,
                                a.stencil_in_x, sc, xP, yP, uP, vP, svsP, ex, ey, N, vis, cnt);
#endif
        }
#ifdef LEAK_PLUG
        if (lp_hit != 0u) sc[18] += 1u;
        store_packed(u44, hx, hy, vis, cnt, lp_hit);
#else
        store_packed(u44, hx, hy, vis, cnt);
#endif
    }
    for (uint si = 0u; si < 19u; si++) simd_stat_add(stats, si, sc[si]);
}
