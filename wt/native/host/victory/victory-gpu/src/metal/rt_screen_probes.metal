// CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar f22a76fcb967ee59, written
// by hand for Metal's own ray structures (XH_GPU_RT=metal). Decoded from the title's program:
// analysis/decoded/work-rt/f22a76fc-part1.md (ray setup, traversals 1-3) and f22a76fc-part2.md
// (hit record, traversals 4-5, voxel marks, ray records, binning). Offsets in comments are byte
// offsets in that program. Each of the program's five traversal loops is one Metal query here.
//
// One thread group (32 threads, the console's wave; v0 = the thread index) is one record of
// the group list t391: up to 31 ray slots of t392, each naming a probe (t380) and a ray (t346).
// Nothing crosses lanes except the wave-wide bin histogram, which is a per-thread atomic here.
//
// What has no counterpart: the traversals' stacks in group memory and their iteration caps
// (b3 dword 30). A query never runs out of steps, so no lane is ever "capped": every path the
// program takes for a capped lane (v45 == -1, v25 >= s32, v49 / v51 == -1, v18 == 0x3ff) is left
// out where it would be, and said so there.

struct Args {
    // Element counts (bytes for the constant views t16, b3, t12) of each buffer: the console's
    // buffer loads past a view's end read 0 and its stores there are dropped; so here.
    // (n386 is t386's length in BYTES and f386 its DXGI format: a typed view, see load_format_x.)
    uint n391, n392, n346, n380, b16, bb3, n386, b12, n340, n10, n9, n44, n46, n42, n45, f386;
    // The DXGI formats of the views read with format loads and written with format stores (0: a
    // structured or raw view; their counts above are elements of the format's size).
    uint f391, f392, f346, f10, f9, f44, f46, f42;
};

// Bounded loads: a typed / structured element (idxen), a constant (s_buffer_load) by byte.
static inline uint ldu(const device uint *b, uint n, uint i) { return i < n ? b[i] : 0u; }
static inline uint ldc(const device uchar *p, uint bytes, uint byte) { return (ulong(byte) + 4ul <= ulong(bytes)) ? ld(p, byte) : 0u; }
static inline float ldcf(const device uchar *p, uint bytes, uint byte) { return as_type<float>(ldc(p, bytes, byte)); }
static inline void stu(device uint *b, uint n, uint i, uint v) { if (i < n) b[i] = v; }
// The same on a typed view (buffer_load_format_x / buffer_store_format_xyzw, whose x is what a
// one-channel format keeps): rt_common.metal's conversions.
static inline uint ldt(const device uint *b, uint n, uint f, uint i) { return i < n ? load_format_x(reinterpret_cast<const device uchar *>(b), 0xffffffffu, f, i) : 0u; }
static inline void stt(device uint *b, uint n, uint f, uint i, uint v) { if (i < n) store_format_x(reinterpret_cast<device uchar *>(b), f, i, v); }

// v_cvt_i32_f32: toward zero, clamped, NaN to 0.
static inline int cvt_i32(float x) { return isnan(x) ? 0 : int(clamp(x, -2147483648.0f, 2147483520.0f)); }
// The clamp output modifier (and v_med3 0, x, 1): NaN to 0.
static inline float sat(float x) { return isnan(x) ? 0.0f : clamp(x, 0.0f, 1.0f); }
static inline float fconst(uint bits) { return as_type<float>(bits); }

#define C_OCT    fconst(0x39800400u)  // 2.4417043e-4 = 2 / 8191
#define C_PI4    fconst(0x3f490fdbu)  // pi / 4
#define C_REV    fconst(0x3e22f983u)  // 1 / (2 pi)
#define C_008    fconst(0x3da3d70au)  // 0.08
#define C_002    fconst(0x3ca3d70au)  // 0.02
#define C_2SQRT3 fconst(0x405db3d7u)  // 3.4641016
#define C_10000  fconst(0x461c4000u)  // 10000.0
#define C_BIAS   fconst(0x38d1b717u)  // 1.0e-4
#define C_0001   fconst(0x3a83126fu)  // 0.001
#define C_M025   fconst(0xbe800000u)  // -0.25
#define C_32     fconst(0x42000000u)  // 32.0
#define C_2047   fconst(0x44ffe000u)  // 2047.0

// The InstanceInclusionMask of traversals 1-3 (v_and_b32 x, 0xda000000, dw48: 0xc5c, 0x1ad4,
// 0x2684) and of traversals 4-5 (dw48 > 0x00ffffff: any mask bit, 0x3404, 0x3e0c).
constant uint MASK_PRIMARY = 0xDAu;
constant uint MASK_T357 = 0xFFu;

// What a committed triangle gives (native-tracers.md section 4): t (distance from the query's
// origin), the instance's place in the top level (= instance dword +112, InstanceIndex), the
// geometry index (leaf dw48 >> 8), the primitive index (leaf dword +52 / +56), front face
// (HitKind 0xFE), barycentrics i, j (UNSURE 5 of both parts: taken as Metal's .x, .y).
struct Hit {
    bool hit;
    float t;
    uint inst;
    uint geo;
    uint prim;
    bool front;
    float2 bary;
};

// A candidate is tested by the loop only when 0 <= t < the current extent (t-min 0 inclusive,
// t-max exclusive: v_cmp_gt_f32 0, t / v_cmp_ge_f32 t, tmax; 0xe64/0xe74, 0x1ce4.., 0x2894..,
// 0x361c/0x362c, 0x3fd8..). The extent is the committed t once something is committed (Metal
// may commit an opaque triangle itself), else the ray's t-max.
template <typename Q>
static inline float current_extent(thread Q &q, float tmax) {
    return q.get_committed_intersection_type() == intersection_type::triangle ? q.get_committed_distance() : tmax;
}

template <typename Q>
static inline Hit committed(thread Q &q) {
    Hit h;
    h.hit = q.get_committed_intersection_type() == intersection_type::triangle;
    h.t = h.hit ? q.get_committed_distance() : 0.0f;
    h.inst = h.hit ? q.get_committed_instance_id() : 0u;
    h.geo = h.hit ? q.get_committed_geometry_id() : 0u;
    h.prim = h.hit ? q.get_committed_primitive_id() : 0u;
    h.front = h.hit ? q.is_committed_triangle_front_facing() : false;
    h.bary = h.hit ? q.get_committed_triangle_barycentric_coord() : float2(0.0f);
    return h;
}

// The material word M of a non-opaque candidate (0xf98, 0x1e14, 0x29c4): t340[rec].dword0, rec =
// (instance dw52 & 0xffffff) + (leaf dw48 >> 8) (the "inst != 0 && leaf != 0" guard is always
// true for a triangle a query reports). t340 is 116 bytes (29 words) an element.
static inline uint material(const device uint *t340, uint n340, uint rec) { return rec < n340 ? t340[rec * 29u] : 0u; }

// ---- Traversal 1 (FAR region, 0x7bc-0x120c): t356, mask 0xDA, back faces culled (constant 1,
// instance flags honoured: rt_accel's instance options), closest hit, [0, tmax) from O'.
// Non-opaque candidates by M (part 1, 3.1.6):
//   M & 0x1000 ignore | M & 0x800 ignore | M & 0x3c000 ignore (its nearest t, v24, is dead:
//   reset at 0x125c, not kept) | M & 0x200 ignore, nearest t and InstanceID & 0x3ff kept in
//   v21 / v25 (0xfec-0x1024) | else commit.
static Hit trace_t1(instance_acceleration_structure tlas, const device InstanceMeta *meta, const device uint *t340, uint n340,
                    float3 o, float3 d, float tmax, thread float &v21, thread uint &v25, thread uint *st)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::back);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(o, d, 0.0f, tmax), tlas, MASK_PRIMARY, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if ((0.0f > t) || (t >= current_extent(q, tmax))) continue;
        uint inst = q.get_candidate_instance_id();
        uint rec = instance_contribution(meta, inst) + q.get_candidate_geometry_id();
        uint M = material(t340, n340, rec);
        st[12] += 1u;
        if ((M & 0x1000u) != 0u) {
        } else if ((M & 0x800u) != 0u) {
        } else if ((M & 0x3c000u) != 0u) {
        } else if ((M & 0x200u) != 0u) {
            if (t < v21) { v21 = t; v25 = meta[inst].id_mask & 0x3ffu; }
        } else {
            q.commit_triangle_intersection();
            st[13] += 1u;
        }
    }
    return committed(q);
}

// What traversals 2 and 3 share and leave (part 1, 3.2.6 / 3.3.6; v23, v24, v32, v31 are not
// reset between them: UNSURE 7, kept as the program does).
struct NearSide {
    float v23;  // nearest t of M & 0x1000 candidates
    float v24;  // nearest t of M & 0x3c000 candidates (T2: drives v50; T3: dead)
    float v32;  // nearest t of M & 0x800 candidates
    uint v31;   // its (InstanceID & 0x3ff) + 1, 0 = none
    float v15;  // T2: nearest t of M & 0x200 candidates
    uint v27;   // T2: its InstanceID & 0x3ff (31 = none)
    uint v50;   // T2: the packed record of the nearest M & 0x3c000 candidate
};

// ---- Traversal 2 (NEAR, 0x1620-0x21ac: t355, from O', [0, tmax)) and traversal 3 (the retry,
// 0x2244-0x2c3c: t356, from O'' = O' + tsph D, [0, tmax - tsph)). Both: mask 0xDA, back faces
// culled (constant 1), closest hit. Non-opaque candidates by M:
//   T2: M & 0x1000: v23 = min(v23, t) (0x2030)
//       else M & 0x800: if (t < v32) { v32 = t; v31 = (InstanceID & 0x3ff) + 1 } (0x1fc4-0x1ff0)
//       else M & 0x3c000: if (M & 0x20000) v50 |= 0x80000000 (0x1ed8, every such candidate);
//            if (t < v24) { v24 = t; if (!(M & 0x20000)) v50 = (v50 & 0x80000000)
//            | ((prim << 15) & 0x7fff8000) | 0x4000 | rec } (0x1ee0-0x1f9c)
//       else M & 0x200: if (t < v15) { v15 = t; v27 = InstanceID & 0x3ff } (0x1e60-0x1ea0)
//       else commit.
//   T3: the same for 0x1000 (0x2ac0) and 0x800 (0x2a6c-0x2a98); 0x3c000: only the dead nearest
//       t (0x2a30-0x2a4c, v24 reset at 0x2c9c before any use: kept, harmless); 0x200: ignored
//       with no record (0x2a08-0x2a18); else commit.
// (UNSURE 9 of part 1: v50 bit 31 depends on which 0x20000 candidates the traversal meets, which
// is the query's order here, not the console's.)
static Hit trace_near(instance_acceleration_structure tlas, const device InstanceMeta *meta, const device uint *t340, uint n340,
                      float3 o, float3 d, float tmax, bool t2, thread NearSide &s, thread uint *st)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::back);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(o, d, 0.0f, tmax), tlas, MASK_PRIMARY, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if ((0.0f > t) || (t >= current_extent(q, tmax))) continue;
        uint inst = q.get_candidate_instance_id();
        uint rec = instance_contribution(meta, inst) + q.get_candidate_geometry_id();   // v67 @0x1e0c
        uint M = material(t340, n340, rec);
        st[12] += 1u;
        if ((M & 0x1000u) != 0u) {
            s.v23 = min(s.v23, t);
        } else if ((M & 0x800u) != 0u) {
            if (t < s.v32) { s.v32 = t; s.v31 = (meta[inst].id_mask & 0x3ffu) + 1u; }
        } else if ((M & 0x3c000u) != 0u) {
            if (t2) {
                uint b17 = M & 0x20000u;
                uint v66 = (b17 << 14) | s.v50;                                  // 0x1ed8
                if (t < s.v24) {                                                 // 0x1ee0
                    if (b17 == 0u) {
                        uint prim = q.get_candidate_primitive_id();              // 0x1f08-0x1f60 (-1 if !ok: never here)
                        v66 = (v66 & 0x80000000u) | rec;                         // 0x1f74
                        v66 = v66 | ((prim << 15) & 0x7fff8000u) | 0x00004000u;  // 0x1f70/0x1f80/0x1f88
                    }
                    s.v24 = t;                                                   // 0x1f9c
                }
                s.v50 = v66;                                                     // 0x2020
            } else {
                if (t < s.v24) s.v24 = t;
            }
        } else if ((M & 0x200u) != 0u) {
            if (t2 && t < s.v15) { s.v15 = t; s.v27 = meta[inst].id_mask & 0x3ffu; }
        } else {
            q.commit_triangle_intersection();
            st[13] += 1u;
        }
    }
    return committed(q);
}

// ---- Traversals 4 and 5 (0x2f34-0x3814, 0x3940-0x421c): t357, mask 0xFF, no face culled
// (constant 0, 0x357c / 0x3f88), opacity forced to non-opaque (constant 8, 0x3580 / 0x3f8c),
// from the unbiased O, [0, 10000). A front-facing candidate (HitKind 0xFE) only lowers the
// nearest front t (v28 / v30); a back-facing one is committed (closest; v16 / v28 = its t, v31 /
// v33 = its leaf: only tested != 0). Nothing else of the hit is read.
static bool trace_t357(instance_acceleration_structure tlas, float3 o, float3 d, thread float &tB, thread float &tF)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::none);
    p.force_opacity(forced_opacity::non_opaque);
    intersection_query<instancing, triangle_data> q;
    tB = C_10000;
    tF = C_10000;
    bool back = false;
    q.reset(ray(o, d, 0.0f, C_10000), tlas, MASK_T357, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if ((0.0f > t) || (t >= tB)) continue;
        if (q.is_candidate_triangle_front_facing()) {
            tF = min(tF, t);                       // 0x3694/0x36a8
        } else {
            tB = t;                                // 0x36b0-0x36c8
            back = true;
            q.commit_triangle_intersection();
        }
    }
    return back;
}

// The four cells of an x column of the 2 x 2 x 2 neighbourhood, in the program's order
// (blocks 0x44b0, 0x457c, 0x4634, 0x46e4 / 0x49c8, 0x4ad4, 0x4bcc, 0x4ccc): (y, z) offsets.
constant int2 CELLS[4] = { int2(0, 0), int2(0, 1), int2(1, 0), int2(1, 1) };

// The score of a cell (e.g. 0x44f8-0x4548): the cell centre's direction from the point, against
// the ray's direction reversed, clamped.
static inline float cell_score(int x, int y, int z, float xv, float yv, float zv, float3 D) {
    float dy = (0.5f - yv) + float(y);
    float dx = (0.5f - xv) + float(x);
    float dz = (0.5f - zv) + float(z);
    float r = rsqrt(fma(dz, dz, fma(dx, dx, lmul(dy, dy))));
    float ny = lmul(r, dy), nx = lmul(r, dx), nz = lmul(r, dz);
    float sc = lmul(-D.y, ny);
    sc = fma(-D.x, nx, sc);
    return sat(fma(nz, -D.z, sc));
}

kernel void cs_screen_probes_trace_rays(
    instance_acceleration_structure t355 [[buffer(0)]],   // NEAR top level (T5 dword 24)
    instance_acceleration_structure t356 [[buffer(1)]],   // FAR top level (T5 dword 8)
    instance_acceleration_structure t357 [[buffer(2)]],   // the T4/T5 top level (T5 dword 48)
    const device InstanceMeta *meta355 [[buffer(3)]],
    const device InstanceMeta *meta356 [[buffer(4)]],
    const device uint *t391 [[buffer(5)]],               // group headers (T5 dword 16)
    const device uint *t392 [[buffer(6)]],               // ray slots (T5 dword 0)
    const device uint *t346 [[buffer(7)]],               // ray directions (T4 dword 56)
    const device uint *t380 [[buffer(8)]],               // probe records, 3 words (T5 dword 56)
    const device uchar *t16 [[buffer(9)]],               // view constants (T5 dword 40)
    const device uchar *b3 [[buffer(10)]],               // constants (T5 dword 112)
    const device uint *t386 [[buffer(11)]],              // start distances (T5 dword 32)
    const device uchar *t12 [[buffer(12)]],              // cascades and grids (T4 dword 224)
    const device uint *t340 [[buffer(13)]],              // material records, 29 words (T4 dword 152)
    device uint *u10 [[buffer(14)]],                     // grid B marks (T5 dword 72)
    device uint *u9 [[buffer(15)]],                      // grid A marks (T4 dword 944)
    device uint *u44 [[buffer(16)]],                     // ray records, 3 words a ray (T5 dword 88)
    device uint *u46 [[buffer(17)]],                     // packed 0x3c000 records (T5 dword 96)
    device uint *u42 [[buffer(18)]],                     // the ray's bin (T5 dword 80)
    device atomic_uint *u45 [[buffer(19)]],              // bin histogram (T5 dword 64)
    constant Args &a [[buffer(20)]],
    // What a run says about the kernel (the host's `rt-metal` line): lanes with a slot, valid
    // rays, far traversals, far hits, near traversals, near hits, far retries, retry hits,
    // t357 traversals for missed rays, their flags, t357 traversals for near hits, their
    // flags, non-opaque candidates decided by M, of them committed, grid A marks, grid B marks.
    device atomic_uint *stats [[buffer(21)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    // ---- A (0x0-0x13c): thread -> (probe, ray).
    uint tid = local.x;                                   // v0
    uint hdr = ldt(t391, a.n391, a.f391, group.x);                // v6 @0x38 (s8 = group id: UNSURE 1)
    uint v5 = 0xffffffffu, v6 = 0xffffffffu;              // 0x40/0x4c
    uint cnt1 = (hdr >> 27) - 1u;                         // s0 @0x50/0x54
    // (UNSURE 3: a count of 0 wraps to 0xffffffff and every lane loads a slot, as the
    // program's v_cmpx_ge_u32 does.)
    if (cnt1 >= tid) {                                    // 0x58
        uint e = ldt(t392, a.n392, a.f392, (hdr & 0x07ffffffu) + tid);  // 0x70/0x78
        v6 = e & 0xffffu;                                 // 0x84 probe
        v5 = e >> 16;                                     // 0x8c ray of the probe
    }
    uint v16 = 0xffffu;                                   // 0x94
    uint st[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    // Keep all lanes convergent until the trailing SIMD reductions (no early `return;`).
    if (v6 != 0xffffffffu) {                              // 0xa4 -> 0x4f24: v16 = 0xffff, nothing stored
    st[0] = 1u;

    uint v0 = (v6 << 7) + v5;                             // 0xbc ray slot
    // 0xc4-0x100: the outputs of an untraced lane.
    uint r21 = 0u, r18 = 0xffffffffu, r15 = 31u, r19 = 0xffffffffu, r27 = 0u, r22 = 0xffffffffu;
    uint r30 = 0u, r29 = 0u, r28 = 0u, r24 = 0u, r17 = 0u, r26 = 0u, r39 = 0xffffffffu;
    float r20 = 0.0f, r23 = -1.0f, r25 = 0.0f;

    uint3 pr = (v6 < a.n380) ? uint3(t380[v6 * 3u], t380[v6 * 3u + 1u], t380[v6 * 3u + 2u]) : uint3(0u);  // 0x108 (12-byte elements)
    uint rw = ldt(t346, a.n346, a.f346, v0);                      // 0x110
    float depth = as_type<float>(pr.y);                   // v11
    bool bad = !(0.0f <= depth) || (0x3fffffffu < rw);    // 0x11c/0x124
    if (!bad) {
        st[1] = 1u;
        // ---- B (0x140-0x2f0): view position, octahedral direction.
        float yc = float(bfe(pr.x, 13, 13)) + 0.5f;       // 0x148/0x160/0x168
        float xc = float(pr.x & 0x1fffu) + 0.5f;          // 0x150/0x164/0x16c
        uint F = pr.x >> 26;                              // v18 @0x158
        float phi = 0.0f;                                 // v19 @0x15c
        float s6 = ldcf(t16, a.b16, 0x4c), s7 = ldcf(t16, a.b16, 0x50);   // dw19, dw20
        float two_h = s7 + s7;                            // 0x188
        float two_w = s6 + s6;                            // 0x190
        float ndcY = fma(-two_h, yc, 1.0f);               // 0x198
        float ndcX = fma(two_w, xc, -1.0f);               // 0x1a0
        float rz = fma(ndcY, ldcf(t16, a.b16, 0x2c), ldcf(t16, a.b16, 0x30));   // 0x1a8 dw11, dw12
        rz = fma(ldcf(t16, a.b16, 0x28), ndcX, rz);       // 0x1b0 dw10
        float Pz = lmul(rz, depth);                       // v24 @0x1c4
        float rx = fma(ndcY, ldcf(t16, a.b16, 0x14), ldcf(t16, a.b16, 0x18));   // 0x1cc dw5, dw6
        float ry = fma(ndcY, ldcf(t16, a.b16, 0x20), ldcf(t16, a.b16, 0x24));   // 0x1d4 dw8, dw9
        rx = fma(ldcf(t16, a.b16, 0x10), ndcX, rx);       // 0x1dc dw4
        ry = fma(ldcf(t16, a.b16, 0x1c), ndcX, ry);       // 0x1e0 dw7
        float Px = lmul(rx, depth);                       // v21 @0x1f8
        float Py = lmul(ry, depth);                       // v17 @0x1fc
        float ov = fma(C_OCT, float(bfe(rw, 13, 13)), -1.0f);   // 0x1e4/0x200/0x208
        float ou = fma(C_OCT, float(rw & 0x1fffu), -1.0f);      // 0x1ec/0x204/0x214
        float av = fabs(ov);                              // 0x220
        float dd = 1.0f - fabs(ou);                       // 0x228
        float au = fabs(ou);                              // 0x230
        dd = dd - fabs(ov);                               // 0x238
        float r = 1.0f - fabs(dd);                        // 0x240
        if (r < 0.0f || r > 0.0f) {                       // 0x248 v_cmpx_lg_f32
            float ir = 1.0f / r;                          // 0x24c
            float qq = av - au;                           // 0x250
            qq = fma(qq, ir, 1.0f);                       // 0x254
            phi = lmul(C_PI4, qq);                        // 0x25c
        }
        float rev = lmul(C_REV, phi);                     // 0x268
        float s = fma(-r, r, 2.0f);                       // 0x26c
        bool nu = (0.0f > ou);                            // 0x274
        uint bz = pr.z & 0x07000000u;                     // 0x280
        rev = trunc(rev);                                 // 0x288
        s = sqrt(s);                                      // 0x28c
        float fr = fma(phi, C_REV, -rev);                 // 0x290
        float cs = cospi(2.0f * fr);                      // 0x298 v_cos (revolutions)
        float k = lmul(s, r);                             // 0x29c
        float z1 = fma(-r, r, 1.0f);                      // 0x2a0
        uint F4 = F & 4u;                                 // v16 @0x2a8 (s0 = F4 == 0, used at 0x2f2c)
        v16 = F4;
        float sn = sinpi(2.0f * fr);                      // 0x2ac v_sin
        float Dx = nu ? -fabs(cs) : fabs(cs);             // 0x2b8/0x2c0
        bool nv = (0.0f > ov);                            // 0x2c8
        Dx = lmul(Dx, k);                                 // 0x2d4
        float Dy = nv ? -fabs(sn) : fabs(sn);             // 0x2cc/0x2d8
        bool nd = (0.0f > dd);                            // 0x2e0
        Dy = lmul(Dy, k);                                 // 0x2ec
        float Dz = nd ? -fabs(z1) : fabs(z1);             // 0x2e4/0x2f0
        float3 D = float3(Dx, Dy, Dz);

        // ---- C (0x2f8-0x410): start distance, origin.
        float tb = 0.0f;                                  // 0x300
        bool c3 = (bz == 0x03000000u) && (F4 == 0u);      // 0x2f8/0x304
        if (c3) {
            float x = as_type<float>(load_format_x(reinterpret_cast<const device uchar *>(t386), a.n386, a.f386, v0)); // 0x31c
            float dw68 = ldcf(b3, a.bb3, 0x110), dw69 = ldcf(b3, a.bb3, 0x114);
            float dw70 = ldcf(b3, a.bb3, 0x118), dw71 = ldcf(b3, a.bb3, 0x11c);
            float dl = dw69 - dw68;                       // 0x334
            float w = sat(fma(x, dw70, dw71));            // 0x340
            dl = fma(dl, w, dw68);                        // 0x348
            tb = min(dl, x);                              // 0x350
        }
        float off = c3 ? C_008 : C_002;                   // 0x358-0x380
        bool late = (0x77u < v5) && ((F & 1u) == 1u);     // 0x364/0x378/0x388
        float t0 = late ? off : tb;                       // v14 @0x390
        float bx = 0.0f, by = 0.0f, bzz = 0.0f;
        if (t0 == 0.0f) {                                 // 0x39c
            float l = lmul(Px, Px); l = fma(Py, Py, l); l = fma(Pz, Pz, l);   // 0x3a4-0x3b8
            float dw25 = ldcf(b3, a.bb3, 0x64);
            l = rsqrt(l);                                 // 0x3bc
            float nx = lmul(Px, l), ny = lmul(Py, l), nz = lmul(Pz, l);       // 0x3c0-0x3c8
            bx = lmul(nx, -dw25);                         // 0x3d0
            by = lmul(ny, -dw25);                         // 0x3d8
            bzz = lmul(nz, -dw25);                        // 0x3e0
        }
        Px = fma(t0, Dx, Px);                             // 0x3f4
        Py = fma(t0, Dy, Py);                             // 0x3f8
        Pz = fma(t0, Dz, Pz);                             // 0x3fc
        uint F8 = F & 8u;                                 // 0x400
        float3 O = float3(Px + bx, Py + by, Pz + bzz);    // v10, v12, v13 @0x408-0x410

        // ---- D (0x414-0x504): cascade. (Its records past the view's end read 0: such a
        // record keeps the point inside and ends the loop, as on the console; UNSURE 10.)
        uint ci = 0u;
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        for (uint i = 0u;; i++) {
            float4 c = float4(ldcf(t12, a.b12, 0x4b0u + 16u * i), ldcf(t12, a.b12, 0x4b4u + 16u * i),
                              ldcf(t12, a.b12, 0x4b8u + 16u * i), ldcf(t12, a.b12, 0x4bcu + 16u * i));
            float sz = ldcf(t12, a.b12, 0x50cu + 16u * i);
            cx = fma(c.w, O.x, c.x);                      // 0x430/0x47c
            cy = fma(c.w, O.y, c.y);                      // 0x440/0x484
            cz = fma(sz, O.z, c.z);                       // 0x438/0x48c
            ci = i;                                       // 0x4b4
            bool more = false;
            if (fabs(cx) > 1.0f || fabs(cy) > 1.0f || fabs(cz) > 1.0f)       // 0x49c-0x4c4
                more = (ldc(t12, a.b12, 0x72c) - 1u) > i;  // 0x4d0-0x4e8
            if (!more) break;
        }
        float ux = fma(cx, 0.5f, 0.5f), uy = fma(cy, 0.5f, 0.5f), uz = fma(cz, 0.5f, 0.5f);   // 0x50c-0x51c

        // ---- E (0x524-0x63c): t-max.
        float tm;
        if ((1.0f < uy) || (1.0f < ux) || (1.0f < uz)) {
            tm = ldcf(b3, a.bb3, 0xa4);                   // 0x548 dw41
        } else if ((0.0f <= ux) && (0.0f <= uy) && (0.0f <= uz) && (F8 != 0u)) {
            int ii = cvt_i32(float(ci));                  // 0x590/0x5a4
            float av2 = as_type<float>(ldc(t12, a.b12, uint(ii) * 16u + 1052u));   // 0x5ac (dw 263 + 4 ci)
            float n = float(ldc(t12, a.b12, 0x408));      // 0x5b8 dw258
            float kk = lmul(C_2SQRT3, ldcf(b3, a.bb3, 0xa0));   // 0x5bc dw40
            n = 1.0f / n;                                 // 0x5c8
            tm = lmul(lmul(kk, av2), n);                  // 0x5d0/0x5d4
        } else {
            tm = ldcf(b3, a.bb3, 0xa4);                   // 0x5e0/0x5ec
        }
        float R = ldcf(t12, a.b12, 0x7c8);                // s34 = t12 dw498
        float o2 = lmul(O.x, O.x); o2 = fma(O.y, O.y, o2); o2 = fma(O.z, O.z, o2);   // 0x5f4/0x618/0x638
        float tmax = (0.0f <= tm) ? tm : C_10000;         // v28 @0x61c/0x63c
        bool o_nan = isnan(O.x) || isnan(O.y) || isnan(O.z);   // s7 @0x620-0x650
        float olen = sqrt(o2);                            // 0x64c
        bool finite = !o_nan && !(isinf(O.x) || isinf(O.y) || isinf(O.z))
                   && !(isnan(D.x) || isnan(D.y) || isnan(D.z))
                   && !(isinf(D.x) || isinf(D.y) || isinf(D.z));         // F: the chain s35..s38
        float3 Ob = float3(fma(C_BIAS, D.x, O.x), fma(C_BIAS, D.y, O.y), fma(C_BIAS, D.z, O.z));   // O' (0x7fc-0x814 / 0x1644-0x1654)

        // ---- F (0x658): far or near.
        if (olen > fabs(R)) {
            // FAR: defaults 0x664-0x6ec.
            r39 = 0xffffffffu; r21 = 0u; r20 = 0.0f; r23 = -1.0f; r15 = 31u;
            r18 = 0xffffffffu; r19 = 0xffffffffu; r22 = 0xffffffffu; r25 = 0.0f; r26 = 0u; r24 = 0u;
            if (finite) {
                st[2] += 1u;
                float v21f = C_10000;                     // nearest M & 0x200 t
                uint v25i = 31u;                          // its InstanceID & 0x3ff
                Hit h = trace_t1(t356, meta356, t340, a.n340, Ob, D, tmax, v21f, v25i, st);
                float v28 = h.hit ? h.t : tmax;           // the committed t / extent
                // Result block 0x1210-0x1478 (the cap paths, s1 = v45 == -1, left out).
                r15 = (v21f <= v28) ? v25i : 31u;         // 0x1214/0x122c
                if (h.hit) {
                    st[3] += 1u;
                    uint contrib = instance_contribution(meta356, h.inst);   // 0x12ac
                    r39 = h.geo + contrib;                // 0x1324
                    r18 = h.geo;                          // 0x1328/0x1384
                    r19 = h.inst & 0xffffu;               // 0x13bc-0x13e0
                    r22 = h.prim;                         // 0x13f0-0x1444
                    r23 = v28 + C_BIAS;                   // 0x1458
                    r24 = h.front ? 1u : 0u;              // 0x1450/0x1460
                    r25 = h.bary.x; r20 = h.bary.y; r26 = 1u; r21 = 1u;   // 0x146c-0x1478
                }
            }
            r17 = 0u; r29 = 0u; r27 = 0u;                 // 0x1480-0x1488
        } else {
            // NEAR (also |O| NaN): defaults 0x1494-0x14cc.
            r39 = 0xffffffffu; r21 = 0u; r20 = 0.0f; r23 = -1.0f; r15 = 31u;
            r18 = 0xffffffffu; r19 = 0xffffffffu; r22 = 0xffffffffu; r25 = 0.0f; r26 = 0u; r24 = 0u;
            r27 = 0u; r29 = 0u; r17 = 0u;
            if (finite) {
                st[4] += 1u;
                NearSide ns;
                ns.v23 = C_10000; ns.v24 = C_10000; ns.v32 = C_10000; ns.v31 = 0u;
                ns.v15 = C_10000; ns.v27 = 31u; ns.v50 = 0u;
                Hit h = trace_near(t355, meta355, t340, a.n340, Ob, D, tmax, true, ns, st);
                float v37 = h.hit ? h.t : tmax;
                // Result block 0x21b0-0x21dc.
                r17 = (ns.v24 < v37) ? ns.v50 : 0u;       // 0x21b4/0x21cc
                r15 = (ns.v15 <= v37) ? ns.v27 : 31u;     // 0x21d0/0x21d8
                float v38 = 0.0f;                         // 0x21c0
                uint v40 = 0u;                            // 0x21c4
                bool far_meta = false;
                if (h.hit) {
                    st[5] += 1u;
                } else {
                    // 3.3 (0x21e0-0x2c58): the sphere's exit, and the retry on t356.
                    float tsph = 0.0f;                    // 0x21f0
                    if (!(R <= 0.0f)) {                   // 0x21e8-0x21f8
                        float oo = lmul(Ob.y, Ob.y);  float od = lmul(Ob.y, D.y);    // 0x21fc/0x2200
                        oo = fma(Ob.x, Ob.x, oo);     od = fma(Ob.x, D.x, od);       // 0x2204/0x2208
                        oo = fma(Ob.z, Ob.z, oo);     od = fma(Ob.z, D.z, od);       // 0x220c/0x2210
                        float qq = fma(R, R, -oo);    qq = fma(od, od, qq);          // 0x2214/0x221c
                        tsph = sqrt(qq) - od;                                        // 0x2220/0x2224
                    }
                    v38 = tsph;
                    float ext = tmax - tsph;              // 0x222c
                    if (0.0f < ext) {                     // 0x223c
                        st[6] += 1u;
                        float3 O2 = float3(fma(tsph, D.x, Ob.x), fma(tsph, D.y, Ob.y), fma(tsph, D.z, Ob.z));   // 0x2274-0x227c
                        h = trace_near(t356, meta356, t340, a.n340, O2, D, ext, false, ns, st);
                        v37 = h.hit ? h.t : ext;          // 0x2c50
                        v40 = 1u;                         // 0x2c54
                        far_meta = true;                  // v41/v42 = t356 base (0x2c48/0x2c4c)
                        if (h.hit) st[7] += 1u;
                    }
                }
                // ---- A.1 (part 2, 0x2c5c-0x2eec), all lanes that reached the post of T2
                // (the cap path, v25 >= s32, left out).
                r39 = 0xffffffffu; r27 = 0u; r20 = 0.0f; r21 = 0u;                   // 0x2c64-0x2c70
                bool sp = (ns.v23 <= v37);                // 0x2c7c
                r23 = -1.0f; r19 = 0xffffffffu; r22 = 0xffffffffu; r26 = 0u;         // 0x2c80-0x2c8c
                r29 = sp ? 1u : 0u;                       // 0x2c90
                r24 = 0u; r25 = 0.0f; r18 = 0xffffffffu;  // 0x2c9c/0x2ca8/0x2cb4
                if (h.hit) {                              // 0x2cb8
                    const device InstanceMeta *meta = far_meta ? meta356 : meta355;
                    uint contrib = instance_contribution(meta, h.inst);   // 0x2d10/0x2d1c
                    r39 = h.geo + contrib;                // 0x2d88
                    r18 = h.geo;                          // 0x2da8-0x2df8
                    r19 = h.inst & 0xffffu;               // 0x2e24-0x2e48
                    r22 = h.prim;                         // 0x2eac
                    r27 = (ns.v32 <= v37) ? ns.v31 : 0u;  // 0x2eb8/0x2ec4
                    float e = v38 + C_BIAS;               // 0x2ebc
                    r23 = e + v37;                        // 0x2ed0
                    r24 = h.front ? 1u : 0u;              // 0x2ec8/0x2ed4
                    r25 = h.bary.x; r20 = h.bary.y; r21 = v40; r26 = 1u;   // 0x2ee0-0x2eec
                }
            }
        }

        // ---- B (part 2, 0x2ef0-0x2f30): rays with no usable hit; C/D: traversal 4.
        bool needT4path = (r26 == 0u);                    // 0x2efc-0x2f14 (|| v18 == 0x3ff: capped, never here)
        bool hitLane = (r26 != 0u);                       // vcc @0x2f10
        if (needT4path) {
            r28 = 0u;                                     // 0x2f28
            if (F4 == 0u) {                               // 0x2f2c
                st[8] += 1u;
                float tB, tF;
                bool back = trace_t357(t357, O, D, tB, tF);
                // D (0x3818-0x38d4; the cap flag v49 is never set here).
                uint v30 = 0u; uint v29 = 0u;             // 0x382c/0x3830
                if (back) {                               // 0x381c-0x3838
                    float c115 = ldcf(b3, a.bb3, 0x1cc), c123 = ldcf(b3, a.bb3, 0x1ec);
                    bool backFirst = tB < tF;             // 0x3850
                    float lo = C_0001 - c115;             // 0x385c
                    float hi = C_0001 + c115;             // 0x3868
                    float lo2 = C_0001 - c123;            // 0x3874
                    bool aa = (hi > tF) && (lo < tB);     // 0x3880/0x3888/0x3898
                    bool bb = tB >= lo2;                  // 0x3890
                    v29 = bb ? 1u : 0u;                   // 0x38a0
                    v30 = (aa || (backFirst && bb)) ? 0xffffffffu : 0u;   // 0x389c-0x38ac
                }
                r28 = (v30 == 0xffffffffu) ? 1u : 0u;     // 0x38b8/0x38c8
                r29 = (v30 == 0xffffffffu && v29 != 0u) ? 1u : 0u;        // 0x38c0-0x38d4
                if (r28 != 0u) st[9] += 1u;
            }
            v16 = ldc(b3, a.bb3, 0x4c);                   // 0x2f20/0x38e4 cb3 dw19: the miss bin
        } else {
            // ---- E (0x38ec-0x42b4): the hit's bin, then traversal 5.
            uint hg = r39 & 0x3fffu;                      // 0x38f4
            uint sel = r21 | v16;                         // 0x38fc (far flag | F4)
            uint m0 = material(t340, a.n340, hg);         // 0x3908
            v16 = (m0 < 0xffc00000u) ? hg : 0xffffu;      // 0x391c/0x3928
            r28 = 0u;                                     // 0x3934
            if (sel == 0u) {                              // 0x3938
                st[10] += 1u;
                float tB, tF;
                bool back = trace_t357(t357, O, D, tB, tF);
                // E.2 (0x4220-0x42b4), ref = the primary distance v23.
                uint v31 = 0u;                            // 0x4234
                if (back) {
                    float c115 = ldcf(b3, a.bb3, 0x1cc);
                    bool aa = ((c115 + r23) > tF) && ((r23 - c115) < tB);   // 0x4250-0x426c
                    v31 = 0xffffffffu;                    // 0x4268
                    if (!aa) {
                        float c123 = ldcf(b3, a.bb3, 0x1ec);
                        v31 = ((tB < tF) && (tB >= r23 - c123)) ? 0xffffffffu : 0u;   // 0x4288-0x42a0
                    }
                }
                r28 = (v31 == 0xffffffffu) ? 1u : 0u;     // 0x42ac/0x42b4
                if (r28 != 0u) st[11] += 1u;
            }
        }

        r30 = 0u;                                         // 0x42c0
        if (hitLane) {                                    // 0x42c4
            // ---- F (0x42cc-0x4808): grid B, one cell.
            float3 P = float3(fma(r23, D.x, O.x), fma(r23, D.y, O.y), fma(r23, D.z, O.z));   // 0x42dc-0x42e4
            float3 Q = float3(fma(C_M025, D.x, P.x), fma(C_M025, D.y, P.y), fma(C_M025, D.z, P.z));   // 0x4300-0x4310
            uint L = 0u;
            float gx, gy, gz;
            for (;;) {                                    // 0x4388 head, back edge 0x440c
                float4 g = float4(ldcf(t12, a.b12, 0x634u + 16u * L), ldcf(t12, a.b12, 0x638u + 16u * L),
                                  ldcf(t12, a.b12, 0x63cu + 16u * L), ldcf(t12, a.b12, 0x640u + 16u * L));
                float sz = ldcf(t12, a.b12, 0x690u + 16u * L);
                gx = fma(g.w, Q.x, g.x); gy = fma(g.w, Q.y, g.y); gz = fma(sz, Q.z, g.z);   // 0x431c-0x432c / 0x4370-0x4380
                bool out = (fabs(gx) >= 1.0f) || (fabs(gy) >= 1.0f) || (fabs(gz) >= 1.0f);   // 0x4388-0x43c8
                if (!(out && ((ldc(t12, a.b12, 0x730) - 1u) > L))) break;   // 0x43d8-0x4408
                L++;                                      // 0x4344
            }
            if (!(1.0f < fabs(gx) || 1.0f < fabs(gy) || 1.0f < fabs(gz))) {   // 0x4414-0x4434
                uint NXY = ldc(t12, a.b12, 0x58c), NZ = ldc(t12, a.b12, 0x590);   // 0x443c
                float fXY = float(NXY), fZ = float(NZ);   // 0x446c/0x4470
                float gux = fma(gx, 0.5f, 0.5f), guy = fma(gy, 0.5f, 0.5f), guz = fma(gz, 0.5f, 0.5f);
                int xb = cvt_i32(fma(fXY, gux, -0.5f)), yb = cvt_i32(fma(fXY, guy, -0.5f)), zb = cvt_i32(fma(fZ, guz, -0.5f));
                float xv = lmul(fXY, gux), yv = lmul(fXY, guy), zv = lmul(fZ, guz);
                float best = 0.0f;                        // v34
                int bxc = -1, byc = -1, bzc = -1;         // v33, v32, v31
                for (int xo = 0; xo < 2; xo++) {          // s19 = 0, 4 (0x44b0-0x4790)
                    for (int c = 0; c < 4; c++) {
                        int x = xb + xo, y = yb + CELLS[c].x, z = zb + CELLS[c].y;
                        if (uint(x) >= NXY || uint(y) >= NXY || uint(z) >= NZ) continue;   // 0x44b4-0x44d8 (unsigned)
                        if (!(-1 < (x | y | z))) continue;                                 // 0x44e0/0x44ec
                        float sc = cell_score(x, y, z, xv, yv, zv, D);
                        if (sc > best) { best = sc; bxc = x; byc = y; bzc = z; }           // 0x4550-0x456c
                    }
                }
                if (bxc != -1) {                          // 0x4798
                    uint Lc = cvt_u32(float(L));          // 0x47a0/0x47c0 (identity)
                    uint idx = uint(bzc) + NZ * (uint(byc) + NXY * (uint(bxc) + NXY * Lc));   // 0x47a4-0x47f0 (wraps)
                    stt(u10, a.n10, a.f10, idx, 64u);            // 0x4800 (the integer 64: UNSURE 3 of part 2)
                    st[15] += 1u;
                }
            }

            // ---- G (0x4808-0x4dcc): grid A, all 8 cells.
            float dmax = ldcf(b3, a.bb3, 0xa0);           // 0x4810 dw40
            r23 = r23 + t0;                               // 0x4818 (the stored distance)
            if ((C_32 > depth) && (dmax >= r23)) {        // 0x481c/0x4828
                uint LA = 0u;
                float hx, hy, hz;
                bool out;
                for (;;) {                                // 0x48c0 head, back edge 0x4934
                    float4 g = float4(ldcf(t12, a.b12, 0x4b0u + 16u * LA), ldcf(t12, a.b12, 0x4b4u + 16u * LA),
                                      ldcf(t12, a.b12, 0x4b8u + 16u * LA), ldcf(t12, a.b12, 0x4bcu + 16u * LA));
                    float sz = ldcf(t12, a.b12, 0x50cu + 16u * LA);
                    hx = fma(g.w, P.x, g.x); hy = fma(g.w, P.y, g.y); hz = fma(sz, P.z, g.z);   // 0x4858-0x4868 / 0x48a8-0x48b8
                    out = (fabs(hx) > 1.0f) || (fabs(hy) > 1.0f) || (fabs(hz) > 1.0f);   // 0x48c0-0x48ec
                    if (!(out && ((ldc(t12, a.b12, 0x72c) - 1u) > LA))) break;           // 0x4900-0x4930
                    LA++;
                }
                if (!out) {                               // 0x493c-0x4944
                    uint NXY = ldc(t12, a.b12, 0x408), NZ = ldc(t12, a.b12, 0x40c);   // 0x494c
                    uint mark = ldc(b3, a.bb3, 0x74);     // 0x495c dw29
                    float fXY = float(NXY), fZ = float(NZ);
                    float hux = fma(hx, 0.5f, 0.5f), huy = fma(hy, 0.5f, 0.5f), huz = fma(hz, 0.5f, 0.5f);
                    int xb = cvt_i32(fma(fXY, hux, -0.5f)), yb = cvt_i32(fma(fXY, huy, -0.5f)), zb = cvt_i32(fma(fZ, huz, -0.5f));
                    float xv = lmul(fXY, hux), yv = lmul(fXY, huy), zv = lmul(fZ, huz);
                    uint Lc = cvt_u32(float(LA));         // 0x4964/0x4984 (identity)
                    for (int xo = 0; xo < 2; xo++) {      // s11 = 0, 4
                        for (int c = 0; c < 4; c++) {
                            int x = xb + xo, y = yb + CELLS[c].x, z = zb + CELLS[c].y;
                            if (uint(x) >= NXY || uint(y) >= NXY || uint(z) >= NZ) continue;   // 0x49cc-0x49f0
                            if (!(-1 < (x | y | z))) continue;                                 // 0x49f8/0x4a04
                            float sc = cell_score(x, y, z, xv, yv, zv, D);
                            if (0.0f < sc) {              // 0x4a6c
                                uint idx = uint(z) + NZ * (uint(y) + NXY * (uint(x) + NXY * Lc));   // 0x4a78-0x4ab0
                                stt(u9, a.n9, a.f9, idx, mark); // 0x4ac4 / 0x4bbc / 0x4cbc / 0x4dac
                                st[14] += 1u;
                            }
                        }
                    }
                }
            }
            r30 = r26;                                    // 0x4dd0
        }
    }

    // ---- H (0x4dd4-0x4f1c): the ray's record, every lane with a slot. Fields are ORed
    // unmasked, as the program does (2047 * bary >= 2048 spills into the next field).
    // (UNSURE 1 of part 2: v_cvt_u32_f32 dst_sel:WORD_1 taken as UNUSED_PAD.)
    uint f16 = uint(as_type<ushort>(half(r23)));          // 0x4df4 (round to nearest even, 0x4dec)
    uint A = (r15 << 27)                                  // 0x4e60
           | ((r29 != 0u) ? 0x8000u : 0u)                 // 0x4e30
           | (cvt_u32(lmul(C_2047, r20)) << 16)           // 0x4df8/0x4e90
           | (f16 & 0x7fffu);                             // 0x4e98
    uint B = (r19 << 17)                                  // 0x4e68
           | ((r27 << 10) & 0x0001fc00u)                  // 0x4e20/0x4e88
           | (r18 & 0x3ffu);                              // 0x4ea0
    uint C = ((r30 != 0u) ? 0x80000000u : 0u)             // 0x4e3c
           | ((r24 != 0u) ? 0x40000000u : 0u)             // 0x4e0c
           | ((r21 != 0u) ? 0x20000000u : 0u)             // 0x4e6c
           | ((r28 != 0u) ? 0x10000000u : 0u)             // 0x4e00
           | ((r22 << 11) & 0x0ffff800u)                  // 0x4e28/0x4e78
           | cvt_u32(lmul(C_2047, r25));                  // 0x4de4/0x4e54
    uint v25 = (v0 << 1) + v0;                            // 0x4eb0
    stt(u44, a.n44, a.f44, v25, A);                              // 0x4f04
    stt(u44, a.n44, a.f44, v25 + 1u, B);                         // 0x4f0c
    stt(u44, a.n44, a.f44, v25 + 2u, C);                         // 0x4f14
    stt(u46, a.n46, a.f46, v0, r17);                             // 0x4f1c

    // ---- I (0x4f24-0x50c8): the ray's bin, and SIMD-coalesced bin histogram
    // (one global atomic per distinct bin in the active wave).
    if (v16 != 0xffffu) {
        stt(u42, a.n42, a.f42, (v6 << 7) + v5, v16);             // 0x4f5c
    }
    }
    simd_hist_add(u45, a.n45, v16, v16 != 0xffffu);              // 0x509c
    for (uint i = 0u; i < 16u; ++i) {
        simd_stat_add(stats, i, st[i]);
    }
}
