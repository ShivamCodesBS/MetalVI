// CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled 17829ac71aab4e8d, written by hand for Metal's
// own ray structures (XH_GPU_RT=metal). Decoded from the title's program:
// analysis/decoded/work-rt/17829ac7.md (written as a difference against the sister
// CS_RTDistantShadowTrace32_Tiled a1b20bc47e3c9597, a1b20bc4-part1.md / -part2.md, whose port is
// rt_distant_shadow_32.metal). Offsets in comments are byte offsets in 17829ac7's program unless
// a comment says "sister".
//
// One thread group (8 x 4 threads, the console's wave of 32; i = (tid.y << 3) + tid.x, 0x3c)
// covers two entries of the tile list (2g and 2g + 1, 16 threads each). A thread is one 4 x 4
// block of full-resolution pixels = 2 x 2 texels of the half-resolution output u44. It traces ONE
// pixel of its block (traversal 1 on t355; on a miss traversal 2 on t356), then writes all four
// texels of its block: the texel that holds the traced pixel blends history with the new value;
// the other three copy the reprojected history or, where that is unusable, take the visibility
// of the most depth-similar of the four threads of its lane quad (an 8 x 8 pixel square).
//
// What has no counterpart: the traversals' group-memory stacks, their wave-wide child votes and
// their iteration caps (0xffff steps: a capped lane leaves as a MISS, 0x16fc, 0x281c). A query
// never runs out of steps, so no lane is ever "capped": those paths are left out. The cascade
// test 0x658-0x720 is left out too: its result is dead (17829ac7.md C.3). The WQM helper lanes
// (0x30) are not needed: a Metal group has no partial quads, and the quad exchange (G, 0x2a74-
// 0x2b5c, DPP quad permutes) is done in threadgroup memory with a barrier.
#ifdef LEAK_PLUG
//
// With `#define LEAK_PLUG 1` this source is CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled
// afeea48bbb9913ad (analysis/decoded/work-rt/afeea48b.md; offsets in the comments of these blocks
// are byte offsets in THAT program). Every difference is inside `#ifdef LEAK_PLUG`. They are
// (afeea48b.md C.2, D, E.5, H, T.4 8): the leak-plug ray (traversal A) before traversals B and C
// (one query on a third top level t357, T1 dword 40: toward the light, [0, 20), mask 0x10, no
// face culling, opaque only; e8c96235's LP with this program's fused arithmetic); vis not reset
// by B and C (without a hit there the thread keeps the leak plug's 1 or 0); flg of untraced
// threads = !(tile bit 29); the history cap of a tile with bit 29 clamped to 1 (0 when b33 dword
// 57 bit 1); bit 13 of the four stored words = the thread's leak-plug hit. (The per-tile
// threshold 0.015 / 0.025 of section B is NOT a difference: 17829ac7 has it too, 0x274-0x288.)
#endif

struct Args {
    // Lengths of the buffer views in BYTES (b*) or in elements (n*): the console's loads past a
    // view's end read 0. (Copied from rt_distant_shadow_32.metal.)
    uint b16, b32, b362, b31, f31, b33, b13, b347;
    uint n340, b351, b17, b10, n355, n356, nheap, stencil_in_x;
    uint b18, pad0, pad1, pad2;
};

// The converter's descriptor heap entry (24 bytes). (Copied from rt_distant_shadow_32.metal.)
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

// (Helpers copied from rt_distant_shadow_32.metal.)
static inline uint ldc(const device uchar *p, uint bytes, ulong byte) { return (byte + 4ul <= ulong(bytes)) ? ld(p, byte) : 0u; }
static inline float ldcf(const device uchar *p, uint bytes, ulong byte) { return as_type<float>(ldc(p, bytes, byte)); }
static inline float fconst(uint bits) { return as_type<float>(bits); }
// The clamp output modifier: NaN to 0.
static inline float sat(float x) { return isnan(x) ? 0.0f : clamp(x, 0.0f, 1.0f); }
// v_cvt_i32_f32: toward zero, clamped, NaN to 0.
static inline int cvt_i32(float x) { return isnan(x) ? 0 : int(clamp(x, -2147483648.0f, 2147483520.0f)); }

#define C_OCT2    fconst(0x3a000801u)  // 4.8840049e-4 = 2 / 4095
#define C_255     fconst(0x437f0000u)  // 255.0
#define C_SIM     fconst(0x3ccccccdu)  // 0.025
#define C_0015    fconst(0x3c75c28fu)  // 0.015
#define C_0035    fconst(0x3d0f5c29u)  // 0.035
#define C_8       fconst(0x41000000u)  // 8.0
#define C_BIAS    fconst(0x38d1b717u)  // 1.0e-4
#define C_025     fconst(0x3e800000u)  // 0.25
#define C_M140    fconst(0xc30c0000u)  // -140.0
#define C_60      fconst(0x3c888889u)  // 0.016666668
#define C_M60     fconst(0xbc888889u)  // -0.016666668
#define C_3       fconst(0x40400000u)  // 3.0
#define C_01      fconst(0x3dcccccdu)  // 0.1
#define C_02      fconst(0x3e4ccccdu)  // 0.2
#define C_M5      fconst(0xc0a00000u)  // -5.0
#define C_85      fconst(0x41080000u)  // 8.5
#define C_4096    fconst(0x45800000u)  // 4096.0
#define C_M4096   fconst(0xc5800000u)  // -4096.0
#define C_M200    fconst(0xc3480000u)  // -200.0
#define C_FMAX    fconst(0x7f7fffffu)  // FLT_MAX
#define C_MFMAX   fconst(0xff7fffffu)  // -FLT_MAX
#define C_5       fconst(0x40a00000u)  // 5.0
#define C_10      fconst(0x41200000u)  // 10.0
#define C_48      fconst(0x42400000u)  // 48.0
#define C_12      fconst(0x41400000u)  // 12.0
#define C_M025    fconst(0xbe800000u)  // -0.25
#define C_1_255   fconst(0x3b808081u)  // 1 / 255
#define C_1_512   fconst(0x3b000000u)  // 1 / 512

// The InstanceInclusionMask of both traversals (s_and_b32 x, 0xa0000000: 0xbc4, 0x1cec).
constant uint MASK = 0xA0u;
#ifdef LEAK_PLUG

#define C_003125  fconst(0x3d000000u)  // 0.03125: leak-plug normal offset = bb / 32 (0x8a8)
#define C_DITHER  fconst(0x39a3d70au)  // 3.125e-4: leak-plug dither step (s3 @0x8b4, 0x900)
#define C_PULL    fconst(0x3aa3d70au)  // 1.25e-3: leak-plug camera pull-back (0x900)
#define C_20      fconst(0x41a00000u)  // 20.0: leak-plug t-max (0x94c)
// The leak plug's InstanceInclusionMask: dword +48 bit 28 = mask byte bit 4 (0xbdc-0xbe4).
constant uint LP_MASK = 0x10u;
#endif

// The alpha test's literal sampler {0x92, 0x00c00000, 0x18500000, 0} (0x92c-0x940); the history
// gathers' {0x92, 0x00c00000, 0x14000000, 0} (0x2e08-0x2e20). (Copied from rt_distant_shadow_32.metal.)
constexpr sampler alpha_sampler(address::clamp_to_edge, filter::linear, mip_filter::linear);
constexpr sampler gather_sampler(address::clamp_to_edge, filter::nearest);

// (Copied from rt_distant_shadow_32.metal.)
#ifdef DEPTH_TEXTURE
#define DEPTH_T depth2d<float>
static inline float depth_at(DEPTH_T t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : 0.0f; }
#else
#define DEPTH_T texture2d<float>
static inline float depth_at(DEPTH_T t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)).x : 0.0f; }
#endif

// image_load outside the image: 0. (Copied from rt_distant_shadow_32.metal.)
static inline float4 rdf(texture2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : float4(0.0f); }
// t209 .y as an integer; a stencil view gives its value in x on Metal. (Copied from rt_distant_shadow_32.metal.)
static inline uint st_at(texture2d<uint> t, uint x, uint y, uint stencil_in_x) {
    if (!(x < t.get_width() && y < t.get_height())) return 0u;
    uint4 v = t.read(uint2(x, y));
    return stencil_in_x != 0u ? v.x : v.y;
}

// The running select of B (0x2c4-0x3d8) and of each texel (0x2b18-0x2c50): a raw 0.0 is
// replaced by the sentinel, strict compare, ties keep the earlier index. (Copied from
// rt_distant_shadow_32.metal.)
static inline uint pick_extreme(float4 d, bool use_max, thread float &best) {
    float sent = use_max ? C_MFMAX : C_FMAX;
    best = (d.x == 0.0f) ? sent : d.x;
    uint bi = 0u;
    float c = (d.y == 0.0f) ? sent : d.y;
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 1u; }
    c = (d.z == 0.0f) ? sent : d.z;
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 2u; }
    c = (d.w == 0.0f) ? sent : d.w;
    if (use_max ? (c > best) : (c < best)) { best = c; bi = 3u; }
    return bi;
}

// The four depths of the 2 x 2 at (qx, qy): (qx, qy), (qx|1, qy), (qx, qy|1), (qx|1, qy|1).
// (Copied from rt_distant_shadow_32.metal.)
static inline float4 quad_depths(DEPTH_T t364, uint ex, uint ey) {
    return float4(depth_at(t364, ex, ey), depth_at(t364, ex | 1u, ey),
                  depth_at(t364, ex, ey | 1u), depth_at(t364, ex | 1u, ey | 1u));
}

// ---- C.1 (0x518-0x654): the 12 + 12 bit octahedral normal of t205 .yzw, fused as this program
// computes it (the sister: (n / 4095) * 2 - 1 unfused).
static float3 oct24_fused(float3 g) {
    uint b0 = cvt_u32(lmul(C_255, g.x)), b1 = cvt_u32(lmul(C_255, g.y)), b2 = cvt_u32(lmul(C_255, g.z));   // 0x518-0x544
    uint p = (b1 << 8) | b0;                                     // v15 @0x550
    uint p24 = (b2 << 16) | p;                                   // v16 @0x558
    float ou = fma(C_OCT2, float(p & 0xfffu), -1.0f);            // v15 @0x560-0x578
    float ov = fma(C_OCT2, float(bfe(p24, 12, 12)), -1.0f);      // v16 @0x568-0x584
    float nz = (1.0f - fabs(ou)) - fabs(ov);                     // v14 @0x590/0x5a0
    float tt = sat(max(-nz, -nz));                               // v13 @0x5ac
    ov = ov + ((0.0f <= ov) ? -tt : tt);                         // v16 @0x598-0x5c4
    ou = ou + ((0.0f <= ou) ? -tt : tt);                         // v15 @0x5bc-0x5dc
    float l2 = fma(nz, nz, fma(ou, ou, lmul(ov, ov)));           // v20 @0x5d8-0x5f8
    float inv = rsqrt(l2);                                       // v29 @0x614
    return float3(lmul(ou, inv), lmul(ov, inv), lmul(inv, nz));  // v15, v16, v14 @0x64c-0x654
}

// ---- The traversals (D.2 / D.3): one query on a top level, mask 0xA0, back faces culled (the
// loop's constant 1, 0x1084 / 0x21ac), t-min inclusive, t-max exclusive, the FIRST accepted
// triangle ends it (not the closest). Opaque triangles are committed by Metal; a non-opaque one
// is a candidate decided here as at 0x1348-0x15f8. (Copied from rt_distant_shadow_32.metal, with
// this program's fused alpha-test arithmetic and its own counters.)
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

// t340: 116 bytes (29 words) an element; past the records: 0. (Copied from rt_distant_shadow_32.metal.)
static inline uint mat_word(const device uint *t340, uint n340, uint g, uint dw) { return g < n340 ? t340[g * 29u + dw] : 0u; }

static bool accept_candidate(const device InstanceMeta *meta, uint nmeta, uint inst, uint geo, float t, float3 O, float3 L, ALPHA_INPUTS)
{
    uint dw48 = inst < nmeta ? meta[inst].id_mask : 0u;
    uint dw52 = inst < nmeta ? meta[inst].contribution_flags : 0u;
    uint ib = dw52 & 0x3fffu;                                    // 0x141c (mask BEFORE the add, 0x148c)
    // gi: the guard (instance != 0 && node != 0) holds for every triangle a query reports.
    uint g = geo + ib;                                           // 0x148c (no mask after the add here)
    if ((mat_word(t340, n340, g, 1u) & 32u) == 0u) {             // 0x1494 (dw1 bit 5)
        sc[6] += 1u;
        return (mat_word(t340, n340, g, 0u) & 7u) == 3u;         // 0x14bc-0x14d0
    }
    // Alpha-tested. The world (camera-relative) hit point, fused.
    sc[7] += 1u;
    float Hx = fma(L.x, t, O.x);                                 // v52 @0x14fc
    float Hy = fma(L.y, t, O.y);                                 // v50 @0x152c
    float Hz = fma(L.z, t, O.z);                                 // v49 @0x1564
    uint id = dw48;                                              // instance dword +48 (0x150c)
    float thr = as_type<float>(mat_word(t340, n340, g, 21u));    // offset 84 (0x15b4)
    uint kk2 = bfe(id, 10, 13);                                  // 0x1518
    ulong e347 = ulong(kk2) * 68ul;
    uint tex_idx = ldc(t347, b347, e347 + 48ul);                 // s32 @0x154c (t347 dw12)
    uint j = (ldc(t347, b347, e347 + 60ul) >> 16) + (id & 0x3ffu);   // 0x1544-0x155c (t347 dw15)
    ulong e351 = ulong(j) * 32ul;                                // s[36:43] @0x1570
    float p0 = ldcf(t351, b351, e351 + 0ul), p1 = ldcf(t351, b351, e351 + 4ul);
    float p2 = ldcf(t351, b351, e351 + 8ul), p3 = ldcf(t351, b351, e351 + 12ul);
    float p4 = ldcf(t351, b351, e351 + 16ul), p5 = ldcf(t351, b351, e351 + 20ul);
    float p6 = ldcf(t351, b351, e351 + 24ul), p7 = ldcf(t351, b351, e351 + 28ul);
    float uu = fma(p0, Hx, fma(p1, Hy, fma(p2, Hz, p3)));        // v51 @0x1588/0x1598/0x15a0
    float vv = fma(p4, Hx, fma(p5, Hy, fma(p6, Hz, p7)));        // v49 @0x1590/0x159c/0x15a4
    // image_sample_lz dmask 0x3 d16 of ResourceHeap[texIdx] (0x157c, 0x15a8), .y (WORD_1, 0x15c0).
    // A slot past the heap reads 0. The entry's min-LOD clamp is honoured (as the sister's port).
    float a = 0.0f;
    if (tex_idx < nheap) {
        float lod = max(0.0f, as_type<float>(uint(heap[tex_idx].meta & 0xfffffffful)));
        float4 smp = heap[tex_idx].tex.sample(alpha_sampler, float2(uu, vv), level(lod));
        a = float(half(smp.y));                                  // d16: the 16-bit result
    }
    return a >= thr;                                             // 0x15cc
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
        if (!(t >= tmin) || !(t < tmax)) continue;               // 0x1380, 0x1388
        uint inst = q.get_candidate_instance_id();
        uint geo = q.get_candidate_geometry_id();
        if (accept_candidate(meta, nmeta, inst, geo, t, O, L, ALPHA_NAMES)) {
            sc[8] += 1u;
            q.commit_triangle_intersection();                    // 0x15dc-0x1604: lane done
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

// ---- E.1 (0x17d4-0x19bc): after a hit on t355, whether the hit's material is the one t13 dword
// 452 names and its packed extent exceeds the bias: the history-reset flag (0 / 1). (Copied from
// rt_distant_shadow_32.metal, with this program's fused sum, order x, y, z.)
static uint hit_flag(const device InstanceMeta *meta, uint nmeta, const device uint *t340, uint n340, uint want, TraceHit h, float b8)
{
    uint dw52 = h.inst < nmeta ? meta[h.inst].contribution_flags : 0u;   // v25 @0x1830
    uint g = (h.geo + dw52) & 0x3fffu;                           // 0x1894/0x18a4 (mask AFTER the add)
    uint big = 0u;
    if (mat_word(t340, n340, g, 2u) == want) {                   // 0x18ac/0x18c8
        uint w = mat_word(t340, n340, g, 22u);                   // 0x18dc (offset 88)
        float sc = exp2(float(int(w >> 27) - 24));               // 0x18e8-0x1938
        float ax = lmul(lmul(float(w & 0x1feu), sc), ((w & 1u) != 0u) ? -1.0f : 1.0f);
        float ay = lmul(lmul(float((w >> 9) & 0x1feu), sc), (((w >> 9) & 1u) != 0u) ? -1.0f : 1.0f);
        float az = lmul(lmul(float((w >> 18) & 0x1feu), sc), (((w >> 18) & 1u) != 0u) ? -1.0f : 1.0f);
        float l2 = fma(az, az, fma(ay, ay, lmul(ax, ax)));       // v25 @0x1968-0x1974
        big = (sqrt(l2) > b8) ? 0xffffffffu : 0u;                // 0x1978-0x1980
    }
    return (big == 0xffffffffu) ? 1u : 0u;                       // 0x1994
}

// ---- E.2 (0x28f0-0x299c): no hit: 1; hit on t355: 0; hit only on t356: fades with the camera
// distance of the hit point, (|H| - 200) * -1/60 clamped.
static float visibility(bool hit1, TraceHit h2, float3 O, float3 L)
{
    float3 H = float3(C_BIAS);                                   // 0x2904-0x2914
    bool hit2 = h2.hit;                                          // 0x28f0-0x291c (hk != 0 iff node != 0)
    if (hit2) {
        float t2 = h2.t;
        O.z = fma(L.z, t2, O.z);                                 // 0x2928-0x293c (fused)
        O.y = fma(L.y, t2, O.y);
        O.x = fma(L.x, t2, O.x);
        H = O;
    }
    float vis = 1.0f;                                            // 0x2950
    if (hit1 || hit2) {                                          // 0x2944-0x295c
        vis = 0.0f;                                              // 0x296c
        if (!(hit1 || !hit2)) {
            float d2 = fma(H.z, H.z, fma(H.y, H.y, lmul(H.x, H.x)));   // 0x297c-0x2984
            vis = sat(lmul(C_M60, sqrt(d2) + C_M200));           // 0x2988-0x2994
        }
    }
    return vis;
}
#ifdef LEAK_PLUG

// ---- Traversal A (0x830-0x15f0, afeea48b.md D = e8c96235 LP): one short ray from the surface
// toward the light (-L) on the third top level t357: mask 0x10, no face culling (the loop's
// constant 0, 0x108c), opaque triangles only (a non-opaque one is never tested, 0x1348-0x139c: a
// candidate is never committed here), t in [0, 20) (0x13c4 inclusive, 0x13d0 exclusive), the
// first hit ends it. Returns the hit (hitA; vis = 0 on a hit, 1 otherwise, 0x15e8/0x15f0). The
// console's 0xffff-step cap, which this program counts as a HIT (0x15d4), has no counterpart
// with a hardware query (a query is never capped): left out.
static bool leak_plug_trace(instance_acceleration_structure t357, float3 P, float3 N2, uint flipped, float bb, float avs,
                            uint x, uint y, float3 L)
{
    float off = (flipped == 0u) ? lmul(C_003125, bb) : C_01;     // 0x8a8, 0x8b0, 0x8c8
    float Qy = fma(off, N2.y, P.y);                              // v30 @0x8d8
    float Qx = fma(off, N2.x, P.x);                              // v24 @0x8f0
    float Qz = fma(off, N2.z, P.z);                              // v32 @0x8f8
    float j = float((x + y) & 3u) + 0.5f;                        // 0x8d0-0x8ec (x, y: the traced pixel after B)
    float k = fma(j, C_DITHER, C_PULL);                          // v35 @0x900
    float l2 = lmul(Qy, Qy);                                     // v34 @0x8e4
    l2 = fma(Qx, Qx, l2);                                        // 0x90c
    l2 = fma(Qz, Qz, l2);                                        // 0x914
    float pull = lmul(avs, k);                                   // v33 @0x910
    float r = rsqrt(l2);                                         // v34 @0x91c
    float3 o = float3(fma(-lmul(Qx, pull), r, Qx),               // v35 @0x918, v24 @0x934
                      fma(-lmul(Qy, pull), r, Qy),               // v36 @0x920, v30 @0x93c
                      fma(-lmul(Qz, pull), r, Qz));              // v33 @0x924, v32 @0x928
    float3 dir = float3(0.0f - L.x, 0.0f - L.y, 0.0f - L.z);    // s61 (0x544/0x5d4), v63 (0x50c), s60 (0x514/0x5ec): -L, unnormalised
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::none);
    p.accept_any_intersection(true);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(o, dir, 0.0f, C_20), t357, LP_MASK, p);          // tmax v36 @0x94c
    while (q.next()) {
        // A candidate is a non-opaque triangle: ignored (0x1348-0x139c), never committed.
    }
    // (Metal's ray interval is [0, C_20] inclusive; the title's traversal is [0, C_20) exclusive.)
    return q.get_committed_intersection_type() == intersection_type::triangle && q.get_committed_distance() < C_20;   // 0x15b8-0x15e4
}
#endif

// ---- What the four texels of a thread share (F, G and the thread's own results).
struct Upsample {
    uint px0, py0;     // v4, v6: the block origin
    uint s80, s79;     // the traced texel (tx, ty) of the block
    bool max0;         // s92: (frame & 1) == 1, the min/max rule of texels (0,0) and (1,1)
    bool flg;          // v25 != 0
    float vis;         // v23
    float cnt;         // flg ? 0 : 1 (0x2d14)
    float avs;         // v1: |svs| of the traced pixel
    float tol;         // v14: 10 or 1 + 5 g^2
    float thrD;        // v0
    int cap;           // v21
    float capf;        // v16
    bool anySt3;       // vcc @0x2b6c
    float svsX, svsD, svsY;   // the quad neighbours' svs (lanes i^1, i^3, i^2)
    float visX, visD, visY;
#ifdef LEAK_PLUG
    uint lp_hit;       // v24 (hitA, 0x15f0): bit 13 of all four stored words
#endif
};

#define TEXEL_INPUTS \
    DEPTH_T t364, texture2d<uint> t209, texture2d<float> t363, texture2d<float> t365, texture2d<uint> t366, \
    texture2d<uint, access::write> u44, const device uchar *t16, uint b16, const device uchar *b33, uint bb33, \
    const device uchar *t10, uint b10, uint stencil_in_x, thread uint *sc

// ---- H.0-H.3 (0x2a84-0x4ce8): one output texel (tx, ty) of the block: its reference pixel
// (P2 N.2 rule on the texel's own 2 x 2), the previous position (P2 N.3), the history gathers
// and validity (P2 N.4, this program's tolerances), the blend only for the traced texel (or flg),
// else the history copied, else the spatial fill; then the store.
static void upsample_texel(TEXEL_INPUTS, thread const Upsample &s, uint tx, uint ty)
{
    // Reference pixel (0x2a84-0x2cd4; H.1 0x33b8-0x3588, H.2 0x3c48-0x3df0, H.3 0x44bc-0x464c).
    uint qx = s.px0 | (tx << 1), qy = s.py0 | (ty << 1);
    float4 e = quad_depths(t364, qx, qy);                        // e0..e3
    // useMax: (frame & 1) == 1 for (0,0) and (1,1) (s92), == 0 for (1,0) and (0,1) (0x33c0).
    bool use_max = (tx == ty) ? s.max0 : !s.max0;
    float best;
    uint bi = pick_extreme(e, use_max, best);                    // 0x2b18-0x2c50
    uint xR = qx, yR = qy;
    float dR = e.x;
    if (bi != 0u) {                                              // 0x2c68
        float r = 1.0f / fabs(best);                             // 0x2c70
        float ee = fma(-fabs(e.x), r, 1.0f);                     // 0x2c88
        if (fabs(ee) >= s.thrD) {                                // 0x2c94 (NaN -> no switch)
            xR = (bi & 1u) | qx;                                 // 0x2ca8
            yR = (bi >> 1) | qy;                                 // 0x2cb0
            dR = (bi == 3u) ? e.w : (bi == 2u) ? e.z : e.y;      // 0x2cb4/0x2ccc
        }
    }

    // Previous position (0x2cd8-0x2de8).
    float Wd = ldcf(t16, b16, 0x44), Hd = ldcf(t16, b16, 0x48);  // s60, s61 (dw17, dw18)
    float iW = ldcf(t16, b16, 0x4c), iH = ldcf(t16, b16, 0x50);  // s62, s63 (dw19, dw20)
    uint stR = st_at(t209, xR, yR, stencil_in_x);                // 0x2cf8
    float cx = float(xR) + 0.5f, cy = float(yR) + 0.5f;          // 0x2d08/0x2d0c
    float W2 = lmul(Wd, 0.5f), H2 = lmul(Hd, 0.5f);              // 0x2d2c, 0x2d44
    float2 mv = rdf(t363, xR, yR).xy;                            // 0x2d3c dmask 0x3
    float vsR = lmul(ldcf(t16, b16, 0x08), 1.0f / ((ldcf(t16, b16, 0x0c) + 1.0f) - dR));   // 0x2d24-0x2d54
    bool negR = ((stR & 3u) == 1u) || ((stR & 7u) == 2u) || (((stR >> 6) & 1u) == 1u);   // 0x2d5c-0x2d88
    float svsR = negR ? -vsR : vsR;                              // 0x2d90
    bool traced = (tx == s.s80) && (ty == s.s79);                // 0x2d10/0x2d98 (H.1 0x3604, H.2 0x3e78, H.3 0x4718)
    bool blend = traced || s.flg;                                // s35 @0x2dac
    float qy_ = mv.y + cy, qx_ = mv.x + cx;                      // 0x2da0/0x2da4
    float pv = lmul(iH, qy_), pu = lmul(iW, qx_);                // 0x2db0/0x2db4
    float tY = fma(pv, 2.0f, -1.0f), pX = fma(pu, 2.0f, -1.0f);  // 0x2db8/0x2dc0
    float pv2 = fma(iH, qy_, pv);                                // 0x2dc8
    bool inside = (fabs(tY) < 1.0f) && (fabs(pX) < 1.0f);        // 0x2dd0-0x2de4 (NaN -> out)
    float outV = s.vis, outC = s.cnt;                            // v25, v33
    bool bad = true;                                             // v39 = -1 @0x2da8

    if (inside) {                                                // 0x2de8
        // Gathers and per-texel validity: P2 N.4 (copied from rt_distant_shadow_32.metal's
        // history_blend), with this program's tolerance (tolS = tol * 8 / 48, 0x3088/0x30d0).
        float fu = fma(Wd, pu, -0.5f);
        float fv = fma(Hd, pv, -0.5f);
        float gx = floor(fu) + 1.0f, gy = floor(fv) + 1.0f;
        float hy = fma(H2, pv, C_M025);
        float iH2 = 1.0f / H2;
        float iW2 = 1.0f / W2;
        float2 cF = float2(lmul(iW, gx), lmul(iH, gy));
        float hyF = floor(hy) + 1.0f;
        float cy2 = cy + cy;
        float hx = fma(W2, pu, C_M025);
        // Gathered component .x; Metal's gather order is D3D's: x = (u0, v1), y = (u1, v1),
        // z = (u1, v0), w = (u0, v0).
        float4 D = t365.gather(gather_sampler, cF);              // 0x2e74
        float cyN = fma(-cy2, iH, 1.0f);
        float hxF = floor(hx) + 1.0f;
        float cx2 = cx + cx;
        float fy = fract(hy);
        float pY = 1.0f - pv2;
        float2 cH = float2(lmul(hxF, iW2), lmul(hyF, iH2));
        float cxN = fma(cx2, iW, -1.0f);
        float fx = fract(hx);
        uint4 Hh = t366.gather(gather_sampler, cH);              // 0x2ed4
        float wz = lmul(1.0f - fy, fx);                          // texel z = (u1, v0)
        float ww = lmul(1.0f - fy, 1.0f - fx);                   // texel w = (u0, v0)
        float wy = lmul(fy, fx);                                 // texel y = (u1, v1)
        float wx = lmul(1.0f - fx, fy);                          // texel x = (u0, v1)
        float cY = fma(ldcf(t16, b16, 0x20), cyN, ldcf(t16, b16, 0x24));
        cY = fma(ldcf(t16, b16, 0x1c), cxN, cY);
        float cX = fma(ldcf(t16, b16, 0x14), cyN, ldcf(t16, b16, 0x18));
        cX = fma(ldcf(t16, b16, 0x10), cxN, cX);
        float cZ = fma(ldcf(t16, b16, 0x2c), cyN, ldcf(t16, b16, 0x30));
        cZ = fma(ldcf(t16, b16, 0x28), cxN, cZ);
        float RY = fma(ldcf(b33, bb33, 0x14), pY, ldcf(b33, bb33, 0x18));
        RY = fma(ldcf(b33, bb33, 0x10), pX, RY);
        float RX = fma(ldcf(b33, bb33, 0x04), pY, ldcf(b33, bb33, 0x08));
        RX = fma(ldcf(b33, bb33, 0x00), pX, RX);
        float RZ = fma(ldcf(b33, bb33, 0x24), pY, ldcf(b33, bb33, 0x28));
        RZ = fma(ldcf(b33, bb33, 0x20), pX, RZ);
        float a = fabs(svsR);
        float c12 = ldcf(b33, bb33, 0x30), c13 = ldcf(b33, bb33, 0x34), c14 = ldcf(b33, bb33, 0x38);   // b33 dw12-14
        float l68 = ldcf(t10, b10, 0x110), l69 = ldcf(t10, b10, 0x114), l70 = ldcf(t10, b10, 0x118);   // t10 dw68-70
        float dist[4];
        for (uint k = 0u; k < 4u; k++) {                         // x, y, z, w (0x2f14-0x3134)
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
            dist[k] = sqrt(l2);
        }
        float tolS = s.tol * ((0.0f > svsR) ? C_8 : C_48);       // 0x3088 (v_mul_f32, not legacy)
        float foot = lmul(lmul(a, ldcf(t16, b16, 0x04)), 1.0f / Hd);   // 0x3094/0x30c4 (t16 dw1)
        float lim = lmul(tolS, foot);                            // 0x30f0
        uint nk[4];
        float ok[4];
        for (uint k = 0u; k < 4u; k++) {
            nk[k] = bfe(Hh[k], 8, 4);
            ok[k] = (nk[k] != 0u && dist[k] < lim) ? 1.0f : 0.0f;   // 0x30e4-0x31a0
        }
        float Wz = lmul(wz, ok[2]);
        float Wy = lmul(wy, ok[1]);
        float Wx = lmul(wx, ok[0]);
        float sum = fma(ww, ok[3], Wz) + fma(wx, ok[0], Wy);     // 0x31b0-0x31c8
        float Ww = lmul(ww, ok[3]);

        if (C_BIAS < sum) {                                      // 0x31d4
            float is = 1.0f / sum;                               // 0x31e4
            Wz = lmul(is, Wz); Ww = lmul(is, Ww); Wy = lmul(is, Wy); Wx = lmul(is, Wx);
            // The weighted count, order z, w, y, x (P2 N.5), WITHOUT the sister's + 1 here.
            float n = lmul(float(nk[2]), Wz);
            n = fma(float(nk[3]), Ww, n);
            n = fma(float(nk[1]), Wy, n);
            n = fma(float(nk[0]), Wx, n);                        // v33 @0x3230-0x325c
            // History texels hold round(255 * sqrt(vis)): squared back.
            float hz = lmul(C_1_255, float(Hh.z & 0xffu)); hz = lmul(hz, hz);
            float hw = lmul(C_1_255, float(Hh.w & 0xffu)); hw = lmul(hw, hw);
            float hyv = lmul(C_1_255, float(Hh.y & 0xffu)); hyv = lmul(hyv, hyv);
            float hxv = lmul(C_1_255, float(Hh.x & 0xffu)); hxv = lmul(hxv, hxv);
            float hv = lmul(hz, Wz);
            hv = fma(hw, Ww, hv);
            hv = fma(hyv, Wy, hv);
            hv = fma(hxv, Wx, hv);                               // v25 @0x3234-0x3260
            outV = hv;                                           // not blended: history only,
            outC = n;                                            //   count n (no + 1, no cap)
            if (blend) {                                         // 0x3264 s_and_saveexec s35
                float c = min(n + 1.0f, s.capf);                 // 0x3268/0x3270
                outV = fma(1.0f / max(1.0f, c), s.vis - hv, hv); // 0x326c-0x327c
                outC = c;
                sc[11] += 1u;
            } else {
                sc[12] += 1u;
            }
            bad = false;                                         // 0x3284
        }
    }

    if (bad) sc[15] += 1u;
    // Spatial fill (0x328c-0x334c): not the traced texel, history unusable, history not reset.
    if (bad && !blend && s.cap != 0) {
        float a = fabs(svsR);
        float eO = fma(-a, 1.0f / s.avs, 1.0f);                  // v31 @0x32cc (rcp(v1) @0x32b8)
        float eX = fma(-a, 1.0f / fabs(s.svsX), 1.0f);           // v25 @0x32c4
        float eD = fma(-a, 1.0f / fabs(s.svsD), 1.0f);           // v27 @0x32dc
        float eY = fma(-a, 1.0f / fabs(s.svsY), 1.0f);           // v28 @0x32f4
        float m = fabs(eO);
        float val = s.vis;                                       // own thread first
        uint from = 0u;                                          // (for the counters: 0 = own)
        if (fabs(eX) < m) { val = s.visX; from = 1u; }           // 0x32ec/0x3304 (strict <)
        m = fmin(fabs(eX), m);                                   // 0x32e4
        if (fabs(eD) < m) { val = s.visD; from = 3u; }           // 0x330c/0x3330
        m = fmin(fabs(eD), m);                                   // 0x32fc
        if (fabs(eY) < m) { val = s.visY; from = 2u; }           // 0x3328/0x3340
        m = fmin(fabs(eY), m);                                   // 0x3320
        outV = val;
        outC = (s.anySt3 || m < s.thrD) ? 1.0f : sat(lmul(C_1_512, a));   // 0x3314-0x334c
        sc[from != 0u ? 13 : 14] += 1u;
    }

    // Pack and store (0x3358-0x33a0): bits 0-7 = round(255 sqrt(vis)), bits 8-11 = the count,
    // all four components, at (px0/2 + tx, py0/2 + ty).
    float sv = sqrt(outV);                                       // 0x3360
    uint c4 = min(15u, cvt_u32(outC + 0.5f));                    // 0x3364-0x3380
    uint b = cvt_u32(fma(C_255, sv, 0.5f));                      // 0x3374/0x3384
#ifdef LEAK_PLUG
    // (Bit 13 = the thread's own leak-plug hit, whatever value the texel takes (0x4178/0x4194,
    // v_or3 0x41a8 and in the three other texels).)
    uint lb = (s.lp_hit != 0u) ? 0x2000u : 0u;
    uint packed = (c4 << 8) | lb | b;
#else
    uint packed = (c4 << 8) | b;                                 // 0x3388
#endif
    uint ox = (s.px0 >> 1) | tx, oy = (s.py0 >> 1) | ty;         // v[2:3]; H.1 0x3c18, H.2 0x446c
    if (ox < u44.get_width() && oy < u44.get_height()) {
        u44.write(uint4(packed), uint2(ox, oy));                 // 0x33a0 image_store dmask 0xf
        sc[10] += 1u;
#ifdef LEAK_PLUG
        if (lb != 0u) sc[18] += 1u;
#endif
    }
}

kernel void cs_rt_distant_shadow_trace_temporal_upsample4x32_tiled(
    instance_acceleration_structure t355 [[buffer(0)]],   // TLAS 1 (T1 dword 24): traversal 1
    instance_acceleration_structure t356 [[buffer(1)]],   // TLAS 2 (T1 dword 8): traversal 2
    const device InstanceMeta *meta355 [[buffer(2)]],
    const device InstanceMeta *meta356 [[buffer(3)]],
    const device uchar *t16 [[buffer(4)]],                // view (T1 dword 32)
    const device uchar *b32 [[buffer(5)]],                // (T1 dword 88)
    const device uchar *t362 [[buffer(6)]],               // tile list starts and counts (T1 dword 16)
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
    // What a run says about the kernel (the host's `rt-metal` line): threads with a tile, threads
    // in view, traversal 1 rays / hits, traversal 2 rays / hits, non-opaque candidates decided by
    // the material word, alpha-tested candidates, non-opaque candidates accepted, threads whose
    // history is reset (cap 0), texels stored, texels blended with history, texels that copied
    // history, texels filled from a quad neighbour, texels filled keeping their own thread's
    // value, texels whose history was unusable.
    device atomic_uint *stats [[buffer(18)]],
#ifdef LEAK_PLUG
    // (stats 16-18: threads tracing the leak plug, leak-plug hits, texels stored with bit 13.)
    instance_acceleration_structure t357 [[buffer(19)]],  // leak-plug top level (T1 dword 40, 0x830)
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
    // The quad exchange (G): what each thread's three neighbours read of it.
    threadgroup float g_svs[32];
    threadgroup float g_vis[32];
    threadgroup uint g_st3[32];

    const uint n340 = a.n340, b347 = a.b347, b351 = a.b351, nheap = a.nheap;
    uint i = (local.y << 3) + local.x;                           // v1 @0x3c (UNSURE 1: 8 threads a row)
    uint g = group.x;                                            // s7

    // ---- A (0x0-0x1cc): tile list, block, traced pixel, exits.
    uint tIdx = (g << 1) | ((i >> 4) & 1u);                      // v0 @0x64
    uint k = ldc(b32, a.b32, 0) & 31u;                           // s5 @0x7c
    uint count = ldc(t362, a.b362, ulong(k) * 8ul + 4ul);        // s8 @0x8c (t362[k].dw1)
    bool has_tile = count > tIdx;                                // 0x98 v_cmpx_gt_u32
    uint base = ldc(t362, a.b362, ulong(k) * 8ul);               // s7 @0xa0 (t362[k].dw0)
    uint bx = (((i & 1u) | ((i >> 2) & 6u)) << 2) & 12u;         // v2 @0xd0 = 4 (i & 1) + 8 ((i >> 3) & 1)
    uint by = (i << 1) & 12u;                                    // v1 @0xcc = 4 ((i >> 1) & 1) + 8 ((i >> 2) & 1)
    uint tile = has_tile ? load_format_x(u31, a.b31, a.f31, base + tIdx) : 0u;   // 0xe4 (per lane)
    uint px0 = ((tile & 0xffu) << 4) | bx;                       // v4 @0x100
    uint py0 = (((tile >> 8) & 0xffu) << 4) | by;                // v6 @0x108
    float W = ldcf(t16, a.b16, 0x44), Hgt = ldcf(t16, a.b16, 0x48);   // s16, s17 (dw17, dw18)
    float iW = ldcf(t16, a.b16, 0x4c), iH = ldcf(t16, a.b16, 0x50);   // s18, s19 (dw19, dw20)
    bool alive = has_tile && (W > float(px0)) && (Hgt > float(py0));  // 0x11c-0x130
    uint ph = ldc(b33, a.b33, 0xdc);                             // b33 dw55 @0x140
    uint s38 = (ph >> 2) & 1u;                                   // 0x150 fine x
    uint s36 = (ph + 1u) & 2u;                                   // 0x14c/0x158 coarse y * 2
    uint s37 = (ph << 1) & 2u;                                   // 0x15c/0x164 coarse x * 2
    uint s39 = (((ph >> 2) + 1u) >> 1) & 1u;                     // 0x168-0x178 fine y
    uint ey = py0 | s36;                                         // v16 @0x16c
    uint x = px0 | s38 | s37;                                    // v8 @0x174
    uint y = ey | s39;                                           // v9 @0x180
    float u = iW * (float(x) + 0.5f);                            // v1 @0x1a4
    float v = iH * (float(y) + 0.5f);                            // v10 @0x1a8
    alive = alive && !((W <= float(x)) || (0.0f > u) || (Hgt <= float(y)) || (0.0f > v));   // 0x190-0x1cc
    uint s80 = s37 >> 1, s79 = s36 >> 1;                         // 0x334/0x338: traced texel (tx, ty)
    uint cbi = (s39 << 1) | s38;                                 // s2 @0x33c
    uint sc[19] = {};
    if (has_tile) sc[0] += 1u;

    // The thread's state. A thread that left in A publishes svs = 0 (never the most similar),
    // vis = 1, st3 = 0 to the exchange: the console's DPP (fi:1) would read the stale registers
    // of such a lane (17829ac7.md G, UNSURE 2); this is the port value the decode suggests.
    float vis = 1.0f;                                            // v23
    uint flg = 1u;                                               // v25
    float svs = 0.0f, avs = 0.0f;                                // v10, v1
    bool st3T = false;
    float tol = 1.0f, thrD = C_SIM;
    int cap = 0;
    uint frame = 0u;
#ifdef LEAK_PLUG
    uint lp_hit = 0u;                                            // v24 @0x814
    uint lp_bit29 = 0u;                                          // tile bit 29 (v21 @0x214, s0 @0x308)
#endif

    if (alive) {
        sc[1] += 1u;
        uint tflg = tile >> 16;                                  // v23 @0x200

        // ---- B (0x1d0-0x46c): 2x2 depth min/max of the traced sub-quad, pixel switch.
        uint ex = x & 0xffeu;                                    // v15 @0x1d8 (also clears bits >= 12)
        float4 d = float4(depth_at(t364, ex, ey), depth_at(t364, x | 1u, ey),   // 0x218, 0x220
                          depth_at(t364, ex, ey | 1u), depth_at(t364, x | 1u, ey | 1u));   // 0x22c, 0x238
        frame = ldc(t13, a.b13, 0x5f0);                          // s66 @0x244 (t13 dw380)
        bool use_max = ((frame ^ ((ey ^ x) >> 1)) & 1u) == 1u;   // 0x24c-0x2a4
        float thr0 = ((tflg & 0x2004u) == 0x2000u) ? C_0015 : C_SIM;   // v0 @0x274-0x288
        float best;
        uint bi = pick_extreme(d, use_max, best);                // 0x2c4-0x3d8
        uint ci = cbi;                                           // v18 @0x3dc
        if (cbi != bi) {                                         // 0x3e4
            float r = 1.0f / fabs(best);                         // 0x3f0
            float raw = (cbi == 1u) ? d.y : (cbi == 2u) ? d.z : (cbi == 3u) ? d.w : d.x;   // 0x3ec-0x41c
            float e = fma(-fabs(raw), r, 1.0f);                  // 0x428
            if (fabs(e) >= thr0) {                               // 0x434 (NaN -> no switch)
                y = (bi >> 1) | ey;                              // 0x43c/0x44c
                x = (bi & 1u) | ex;                              // 0x440
                ci = bi;                                         // 0x448
                u = lmul(iW, float(x) + 0.5f);                   // 0x450-0x460
                v = lmul(iH, float(y) + 0.5f);                   // 0x454-0x464
            }
        }
        float dsel = (ci == 3u) ? d.w : (ci == 2u) ? d.z : (ci == 1u) ? d.y : d.x;   // v11 (only in C.1's den)
        // (No sky test: 17829ac7.md B difference 5.)

        // ---- C.1 (0x474-0x654): G-buffer, normal, view ray, position.
        float3 N = oct24_fused(rdf(t205, x, y).yzw);             // 0x474 dmask 0xe
        uint st = st_at(t209, x, y, a.stencil_in_x);             // 0x47c dmask 0x2
        float ndcY = fma(v, -2.0f, 1.0f);                        // 0x4c0
        float ndcX = fma(u, 2.0f, -1.0f);                        // 0x4c8
        float rayX = fma(ldcf(t16, a.b16, 0x10), ndcX, fma(ldcf(t16, a.b16, 0x14), ndcY, ldcf(t16, a.b16, 0x18)));   // 0x504/0x510
        float rayY = fma(ldcf(t16, a.b16, 0x1c), ndcX, fma(ldcf(t16, a.b16, 0x20), ndcY, ldcf(t16, a.b16, 0x24)));   // 0x5f0/0x610
        float rayZ = fma(ldcf(t16, a.b16, 0x28), ndcX, fma(ndcY, ldcf(t16, a.b16, 0x2c), ldcf(t16, a.b16, 0x30)));   // 0x608/0x624
        float vs = lmul(ldcf(t16, a.b16, 0x08), 1.0f / ((ldcf(t16, a.b16, 0x0c) + 1.0f) - dsel));   // 0x4f0-0x604
        bool neg = ((st & 3u) == 1u) || ((st & 7u) == 2u) || (((st >> 6) & 1u) == 1u);   // 0x548-0x618
        svs = neg ? -vs : vs;                                    // v10 @0x61c
        avs = fabs(svs);                                         // v1 @0x62c
        float3 P = float3(lmul(avs, rayX), lmul(avs, rayY), lmul(avs, rayZ));   // 0x634-0x644
        float3 L = float3(ldcf(b18, a.b18, 0x08), ldcf(b18, a.b18, 0x18), ldcf(b18, a.b18, 0x28));   // b18 dw2, dw6, dw10

        // ---- C.2 (0x724-0x7e8): bias, normal flip.
        float b8 = lmul(ldcf(b33, a.b33, 0xd0), lmul(C_8, avs)); // v26 @0x734/0x754 (b33 dw52)
        float bb = max(C_BIAS, b8);                              // v29 @0x764
        uint mat = cvt_u32(lmul(C_255, rdf(t204, x, y).w)) & 31u;   // 0x724-0x77c
        uint st7 = st & 7u, st3 = st & 3u;
        float3 N2 = N;
        if (mat == 5u && (st7 - 3u) > 1u && st3 != 1u) {         // 0x73c-0x790
            float q = fma(-L.z, N.z, fma(-L.x, N.x, lmul(-L.y, N.y)));   // 0x794-0x7a4
            if (0.0f > q) N2 = -N;                               // 0x7ac-0x7c4
        }

        // The thread's result, set here before the traversals (untraced: vis 1, flg 1;
        // 0x7d8/0x7dc). A variant adds its own block below and may change them.
        vis = 1.0f;
        flg = 1u;
        bool trace = ((tflg >> 2) & 1u) != 0u;                   // tile bit 18 (C.3: the trace mask)
#ifdef LEAK_PLUG
        // ---- C.2 (0x754-0x828) and traversal A (0x830-0x15f0) of afeea48b.
        lp_bit29 = (tflg >> 13) & 1u;                            // v21 @0x214, b29v v17 @0x2a0 / v30 @0x4c4
        // flg of a thread B and C do not trace: (v30 == 0) ? 1 : 0 (0x377c/0x3780) with v30 = tile
        // bit 29 (0x4c4), or 1 for threads that ran A (0x15bc; they have bit 29): !(tile bit 29).
        // Traced threads overwrite it below.
        flg = 1u ^ lp_bit29;
        // vis = 1 (v8 @0x818) also for the threads that skip A. (afeea48b.md UNSURE 1, as e8c96235
        // UNSURE 1: traversal A's readlane cache is v8, written by exec-independent
        // v_writelane_b32 to lanes 0-7 and 12-14 (0x864-0x880, 0xbb8-0xbc8, 0xd2c, 0xf5c-0xfdc), so
        // in a wave where only some lanes run A, non-A lanes among those keep a garbage vis (also
        // shuffled to their quad neighbours). Read as a compiler artefact: the intended 1.0 is
        // written here, as the specification says to.)
        // The flip of C.2 again, for its flag (v32 @0x76c / 0x7f8): same q as above (0x7cc-0x7d4).
        bool flipC = (st3 != 1u) && (1u < (st7 - 3u)) && (mat == 5u);   // 0x764, 0x7b8, 0x7ac/0x7c0, 0x7c4
        uint flipped = 0u;
        if (flipC) {
            float q = fma(-L.z, N.z, fma(-L.x, N.x, lmul(-L.y, N.y)));
            flipped = (0.0f > q) ? 1u : 0u;                      // 0x7d8, 0x7f8
        }
        // Who runs A (per thread): tile bit 29, st7 != 3, and (mat != 5 or the flip block ran).
        bool lp = (lp_bit29 != 0u) && (st7 != 3u) && (flipC || (mat != 5u));   // 0x804-0x824
        if (lp) {                                                // 0x828 s_and_saveexec s11, s2
            sc[16] += 1u;
            bool occ = leak_plug_trace(t357, P, N2, flipped, bb, avs, x, y, L);
            vis = occ ? 0.0f : 1.0f;                             // v8 @0x15e8
            lp_hit = occ ? 1u : 0u;                              // v24 @0x15f0
            if (occ) sc[17] += 1u;
        }
        // (B and C run under tile bit 18 whatever A found: E.0, 0x15fc-0x1604.)
#endif

        // ---- D, E (0x7ec-0x299c): the ray, traversal 1, the flag, traversal 2, visibility.
        if (trace) {
            float dl = fma(L.z, N2.z, fma(L.x, N2.x, lmul(L.y, N2.y)));   // 0x7fc-0x818
            float idl = 1.0f / max(C_01, fabs(dl));              // 0x824/0x848
            float sF = sat(lmul(C_60, avs + C_M140));            // 0x860/0x874
            float tmin1 = lmul(C_025, bb);                       // 0x884
            float t34 = fma(C_025, bb, lmul(C_02, idl));         // 0x868/0x894
            float sm = sF * -2.0f + C_3;                         // 0x8a0 v_madak
            float kk = fma(lmul(C_M5, lmul(sF, sF)), sm, C_85);  // 0x89c/0x8b4/0x8e8
            float3 O = float3(fma(C_M4096, L.x, fma(tmin1, N2.x, P.x)),   // 0x8a8/0x8c4
                              fma(C_M4096, L.y, fma(tmin1, N2.y, P.y)),   // 0x8ac/0x8d0
                              fma(C_M4096, L.z, fma(tmin1, N2.z, P.z)));  // 0x8b0/0x8dc
            float tmin2 = t34 + kk;                              // 0x8f0
            float tmax1 = C_4096 - tmin1;                        // 0x91c
            float tmax2 = C_4096 - tmin2;                        // 0x1a18
            uint want = ldc(t13, a.b13, 0x710);                  // t13 dw452 @0x18b8

            // Traversal 1 on t355 [tmin1, 4096 - tmin1).
            sc[2] += 1u;
            TraceHit h1 = trace_first_accepted(t355, meta355, a.n355, O, L, tmin1, tmax1, ALPHA_NAMES);
            bool hit1 = false;                                   // v27 @0x17d8
            flg = 0u;                                            // v25 @0x17dc
            if (h1.hit) {                                        // 0x17e4
                sc[3] += 1u;
                flg = hit_flag(meta355, a.n355, t340, n340, want, h1, b8);
                hit1 = true;                                     // 0x1990
            }
            // Traversal 2 on t356 [tmin2, 4096 - tmin2), only without a hit in 1 (0x19b8).
            TraceHit h2;
            h2.hit = false; h2.t = tmax2; h2.inst = 0u; h2.geo = 0u;
            if (!hit1) {
                sc[4] += 1u;
                h2 = trace_first_accepted(t356, meta356, a.n356, O, L, tmin2, tmax2, ALPHA_NAMES);
                if (h2.hit) sc[5] += 1u;
            }
#ifdef LEAK_PLUG
            // E.5 (0x36c8-0x3774): no `vis = 1` reset. A hit in B gives 0, a hit only in C the far
            // fade, which REPLACES a leak plug's 0 (no min); without a hit the thread keeps A's
            // value. (`visibility` is 1 exactly when neither hit.)
            if (hit1 || h2.hit) vis = visibility(hit1, h2, O, L);
#else
            vis = visibility(hit1, h2, O, L);
#endif
        }

        // ---- F (0x29a0-0x2a0c): the history cap, per thread; 0 = reset.
        cap = 0;
        if (flg == 0u && ldc(b33, a.b33, 0xd4) == 0u) {          // 0x29ac, 0x29c4 (b33 dw53)
            float lo = ldcf(b17, a.b17, 0x100), hi = ldcf(b17, a.b17, 0x104);   // b17 dw64, dw65
            float sf = sat(lmul(avs - lo, 1.0f / (hi - lo)));    // 0x29e4-0x29f4
            cap = cvt_i32(fma(C_12, sf, 4.0f));                  // 0x29fc/0x2a08 (truncate)
        }
#ifdef LEAK_PLUG
        // H (0x37fc-0x3820): a thread of a tile with bit 29 (whether or not it ran A) clamps its
        // cap to 1, or to 0 when b33 dword 57 bit 1 (byte 0xe4): v_min_f32 v18, s1, v18 on the
        // integral float cap (>= 0), the same as this min on the integer.
        if (lp_bit29 != 0u) cap = min((((ldc(b33, a.b33, 0xe4) >> 1) & 1u) != 0u) ? 0 : 1, cap);
#endif
        if (cap == 0) sc[9] += 1u;

        // ---- G, own part (0x2a1c-0x2b10): tolerances from the traced pixel.
        uint stT = st_at(t209, x, y, a.stencil_in_x);            // 0x2a1c
        float dn = fma(rayZ, N.z, fma(rayX, N.x, lmul(rayY, N.y)));   // 0x2a2c/0x2a50/0x2a68
        float gg = 1.0f - fabs(dn);                              // 0x2a7c
        float g2 = lmul(gg, gg);                                 // 0x2ac0
        float tolA = fma(C_5, g2, 1.0f);                         // 0x2acc
        st3T = (stT & 7u) == 3u;                                 // 0x2adc/0x2ae0
        tol = st3T ? C_10 : tolA;                                // 0x2afc
        float w = st3T ? 1.0f : g2;                              // 0x2af4
        thrD = fma(w, C_0035 - thr0, thr0);                      // 0x2a58/0x2b10
    }

    // ---- G (0x2a74-0x2b5c): the quad exchange. Lane quad = lanes 4q..4q+3: i ^ 1 = the
    // horizontal neighbour block, i ^ 2 the vertical one, i ^ 3 the diagonal one. Every thread
    // reaches the barrier.
    g_svs[i] = svs;
    g_vis[i] = vis;
    g_st3[i] = st3T ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Upsample s;
    s.svsX = g_svs[i ^ 1u];                                      // v11 @0x2a74 quad_perm:[1,0,3,2]
    s.svsD = g_svs[i ^ 3u];                                      // v13 @0x2b24 quad_perm:[3,2,1,0]
    s.svsY = g_svs[i ^ 2u];                                      // v10 @0x2b2c quad_perm:[2,3,0,1]
    s.visX = g_vis[i ^ 1u];                                      // v8 @0x2ae4
    s.visD = g_vis[i ^ 3u];                                      // v9 @0x2ac4
    s.visY = g_vis[i ^ 2u];                                      // v12 @0x2b5c
    s.anySt3 = (g_st3[i] | g_st3[i ^ 1u] | g_st3[i ^ 2u] | g_st3[i ^ 3u]) != 0u;   // 0x2aec-0x2b6c
    if (alive) {
        s.px0 = px0; s.py0 = py0;
        s.s80 = s80; s.s79 = s79;
        s.max0 = (frame & 1u) == 1u;                                 // s92 @0x2a4c-0x2a60
        s.flg = flg != 0u;
        s.vis = vis;
        s.cnt = (flg != 0u) ? 0.0f : 1.0f;                           // 0x2d14
        s.avs = avs;
        s.tol = tol;
        s.thrD = thrD;
        s.cap = cap;
        s.capf = float(cap);                                         // 0x2a64
#ifdef LEAK_PLUG
        s.lp_hit = lp_hit;
#endif
        // ---- H.0-H.3: the four texels.
        upsample_texel(t364, t209, t363, t365, t366, u44, t16, a.b16, b33, a.b33, t10, a.b10, a.stencil_in_x, sc, s, 0u, 0u);
        upsample_texel(t364, t209, t363, t365, t366, u44, t16, a.b16, b33, a.b33, t10, a.b10, a.stencil_in_x, sc, s, 1u, 0u);
        upsample_texel(t364, t209, t363, t365, t366, u44, t16, a.b16, b33, a.b33, t10, a.b10, a.stencil_in_x, sc, s, 0u, 1u);
        upsample_texel(t364, t209, t363, t365, t366, u44, t16, a.b16, b33, a.b33, t10, a.b10, a.stencil_in_x, sc, s, 1u, 1u);
    }
    for (uint si = 0u; si < 19u; si++) simd_stat_add(stats, si, sc[si]);
}
