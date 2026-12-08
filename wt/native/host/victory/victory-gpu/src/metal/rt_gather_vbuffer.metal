// `XH_GPU_RT=metal`: native Metal 3 ray-tracing kernel replacing the title's twin
// world-space GI probe V-buffer tracers:
//   - `b58eb3ca6ee46427` (`CS_IrradianceCache_GatherVBuffer_WithFar_cc76bb5a`)  [PRIMARY=0]
//   - `3592426e3e9142d8` (`CS_Primary_GatherVBuffer_WithFar_cc76bb5a`)          [PRIMARY=1]
//
// Compiled with `rt_common.metal` prepended. Every resource offset, ray trace (T1..T8),
// `t340` material flag filter, near->far sphere fallback, two-phase distance extension,
// secondary `t357` visibility check, miss transmittance LUT, Grid A/B voxel marking,
// `u44`/`u43`/`u45`/`u46`/`u47`/`u48`/`u49` records, and `u36` octahedral border atlas
// matches the disassembled RDNA2 ISA of both programs.

struct GatherArgs {
    uint b339;
    uint f339;
    uint b12;
    uint n340;
    uint n348;
    uint n347;
    uint n341;
    uint n64;
    uint n65;
    uint n358;
    uint n7;
    uint b_prev_idx;
    uint f_prev_idx;
    uint b0;
    uint bb3;
    uint n44;
    uint f44;
    uint n10;
    uint f10;
    uint n46;
    uint n43;
    uint f43;
    uint n48;
    uint n45;
    uint n47;
    uint f47;
    uint n49;
    uint f49;
    uint n9;
    uint f9;
    uint nheap;
    uint nmeta_near;
    uint nmeta_far;
    uint has_prev_tex;
    uint _pad0;
    uint _pad1;
};

// 1D texture view occupying the same 24-byte `IRDescriptorTableEntry` layout as `HeapEntry`.
struct HeapEntry1D {
    const device uchar *buffer;
    texture1d<float> texture;
    ulong metadata;
};

static inline uint ldc(const device uchar *p, uint bytes, uint off) {
    return (off + 4u <= bytes) ? ld(p, ulong(off)) : 0u;
}

static inline float ldcf(const device uchar *p, uint bytes, uint off) {
    return as_type<float>(ldc(p, bytes, off));
}

static inline int cvt_i32(float x) {
    return int(clamp(x, -2147483648.0f, 2147483520.0f));
}

static inline uint mad_u24(uint a, uint b, uint c) {
    return ((a & 0x00ffffffu) * (b & 0x00ffffffu)) + c;
}

static inline uint2 load_format_xy(const device uchar *p, uint bytes, uint format, uint index) {
    // 16-bit 2-channel formats (R16G16_TYPELESS=33..R16G16_SINT=37) -> 4 bytes/elem
    if (format >= 33u && format <= 37u) {
        ulong at = ulong(index) * 4ul;
        if (at + 4ul > ulong(bytes)) return uint2(0u);
        uint w = ld(p, at);
        return uint2(w & 0xffffu, w >> 16);
    }
    // 32-bit 2-channel formats (R32G32_TYPELESS=15..R32G32_SINT=18) or structured/raw (0) -> 8 bytes/elem
    ulong at = ulong(index) * 8ul;
    if (at + 8ul > ulong(bytes)) return uint2(0u);
    return uint2(ld(p, at), ld(p, at + 4ul));
}

static inline uint hld(HeapP heap, uint nheap, uint index, ulong byte) {
    return heap_ld(heap, nheap, index, byte);
}

static inline uint hld16(HeapP heap, uint nheap, uint index, uint byte) {
    if (index >= nheap || heap[index].buffer == nullptr) return 0u;
    if (ulong(byte) + 2ul > (heap[index].metadata & 0xfffffffful)) return 0u;
    return uint(*reinterpret_cast<const device ushort *>(heap[index].buffer + ulong(byte)));
}

static inline uint mat_dw(const device uchar *t340, uint n340, uint rec, uint dw) {
    return (rec < n340) ? ld(t340, ulong(rec) * 116ul + ulong(dw) * 4ul) : 0u;
}

static inline uint3 cluster_tri(HeapP heap, uint nheap, uint IB, uint prim) {
    uint h0 = hld(heap, nheap, IB, 0ul), h1 = hld(heap, nheap, IB, 4ul);
    uint base = ((h0 << 4) & 0x001ffff0u) | 12u;
    uint W = hld(heap, nheap, IB, ulong(base + (prim << 2)));
    uint r = (W >> 17) & 0x7ff0u;
    uint G0 = hld(heap, nheap, IB, ulong(r + 12u)), G1 = hld(heap, nheap, IB, ulong(r + 16u));
    uint X = ((G0 << 2) & 0x10000u) | (G1 & 0xffffu);
    uint ib = base + (h1 << 2) + (X << 1);
    uint iA = hld16(heap, nheap, IB, ib + ((W << 1) & 0xfeu));
    uint iB = hld16(heap, nheap, IB, ib + ((W >> 6) & 0xfeu));
    uint iC = hld16(heap, nheap, IB, ib + ((W >> 13) & 0xfeu));
    return uint3(iA, iB, iC);
}

static inline float2 uv_at(HeapP heap, uint nheap, uint VB, uint i, uint fmt, uint stride, uint vbase) {
    uint ad = mad_u24(i, stride, vbase);
    if (fmt == 2u) {
        return float2(as_type<float>(hld(heap, nheap, VB, ulong(ad))),
                      as_type<float>(hld(heap, nheap, VB, ulong(ad) + 4ul)));
    }
    float sc = as_type<float>(hld(heap, nheap, VB, 124ul));
    uint w = hld(heap, nheap, VB, ulong(ad));
    float x = fmax(float(as_type<short>(ushort(w & 0xffffu))) / 32767.0f, -1.0f);
    float y = fmax(float(as_type<short>(ushort(w >> 16))) / 32767.0f, -1.0f);
    return float2(lmul(x, sc), lmul(y, sc));
}

// The four (y, z) offsets of an x column in the console ISA's exact order (`b58eb3ca` 7e98..8168).
constant int2 GATHER_CELLS[4] = { int2(0, 0), int2(0, 1), int2(1, 0), int2(1, 1) };

static inline bool grid_b(const device uchar *t12, uint b12, float3 P, bool up, float3 R, thread uint &idx) {
    uint L = 0u;
    float cx, cy, cz;
    uint count = ldc(t12, b12, 0x730u);
    for (;;) {
        float4 g = float4(ldcf(t12, b12, 0x634u + 16u * L), ldcf(t12, b12, 0x638u + 16u * L),
                          ldcf(t12, b12, 0x63cu + 16u * L), ldcf(t12, b12, 0x640u + 16u * L));
        float gz = ldcf(t12, b12, 0x690u + 16u * L);
        cx = fma(g.w, P.x, g.x);
        cy = fma(g.w, P.y, g.y);
        cz = fma(gz, P.z, g.z);
        bool out = (fabs(cx) >= 1.0f) || (fabs(cy) >= 1.0f) || (fabs(cz) >= 1.0f);
        if (!(out && ((count - 1u) > L)) || L >= 15u) break;
        L++;
    }
    if (1.0f < fabs(cx) || 1.0f < fabs(cy) || 1.0f < fabs(cz)) return false;
    uint NXY = ldc(t12, b12, 0x58cu), NZ = ldc(t12, b12, 0x590u);
    if (NXY == 0u || NZ == 0u) return false;
    float fZ = float(NZ), fXY = float(NXY);
    float ux = fma(cx, 0.5f, 0.5f), uy = fma(cy, 0.5f, 0.5f), uz = fma(cz, 0.5f, 0.5f);
    int zb = cvt_i32(fma(fZ, uz, -0.5f)), xb = cvt_i32(fma(fXY, ux, -0.5f)), yb = cvt_i32(fma(fXY, uy, -0.5f));
    float zv = lmul(fZ, uz), xv = lmul(fXY, ux), yv = lmul(fXY, uy);
    float best = 0.0f;
    int bx = -1, by = -1, bz = -1;
    for (int xo = 0; xo < 2; xo++) {
        for (int k = 0; k < 4; k++) {
            int x = xb + xo, y = yb + GATHER_CELLS[k].x, z = zb + GATHER_CELLS[k].y;
            if (uint(x) >= NXY || uint(y) >= NXY || uint(z) >= NZ) continue;
            if (!(-1 < (x | y | z))) continue;
            float dy = (0.5f - yv) + float(y), dx = (0.5f - xv) + float(x), dz = (0.5f - zv) + float(z);
            float r = rsqrt(fma(dz, dz, fma(dx, dx, lmul(dy, dy))));
            float sc;
            if (up) {
                sc = saturate(lmul(r, dz));
            } else {
                float nx = lmul(r, dx), ny = lmul(r, dy), nz = lmul(r, dz);
                sc = saturate(fma(nz, -R.z, fma(-R.x, nx, lmul(-R.y, ny))));
            }
            if (sc > best) { bx = x; by = y; bz = z; }
            best = max(sc, best);
        }
    }
    if (bx == -1) return false;
    idx = uint(bz) + NZ * uint(by) + (NZ * uint(bx)) * NXY + ((NXY * L) * NXY) * NZ;
    return true;
}

// Counters for `[xhost] rt-metal` report line.
#define GS_LANES 0
#define GS_NEAR_RAYS 1
#define GS_NEAR_HITS 2
#define GS_FAR_RAYS 3
#define GS_FAR_HITS 4
#define GS_RETRIES 5
#define GS_PHASE2 6
#define GS_PHASE2_HITS 7
#define GS_BACKFACE 8
#define GS_MISSES 9
#define GS_T357_FLAGS 10
#define GS_MAT_FLAGS 11
#define GS_U45_ADDS 12
#define GS_U10_MARKS 13
#define GS_U9_MARKS 14
#define GS_NOT_FINITE 15

static inline void stat_inc(thread uint *st, uint slot) {
    st[slot] += 1u;
}

// Per-traversal side state (carried into NEAR->FAR retries without reset, matching ISA).
struct SideState {
    float t1000;
    float t800;
    uint id800;
    float t3c;
    uint packed3c;
    float t200;
    uint id200;
    float t_back;
};

static inline SideState init_side() {
    SideState s;
    s.t1000 = 10000.0f;
    s.t800 = 10000.0f;
    s.id800 = 0u;
    s.t3c = 10000.0f;
    s.packed3c = 0u;
    s.t200 = 10000.0f;
    s.id200 = 31u;
    s.t_back = 10000.0f;
    return s;
}

struct TraceOut {
    bool valid_or_bad; // true = normal hit OR backface-invalidated/capped; false = true miss
    bool is_far;
    uint geom_idx;     // 0x3ff = backface/capped, 0xffffffff = true miss
    uint inst_idx;
    uint prim_id;
    uint mat_rec;
    uint front;
    float t_hit;
    float2 bary;
    uint flag1000;
    uint id800;
    uint id200;
    uint packed3c;
};

static inline TraceOut make_miss(thread const SideState &s) {
    TraceOut o;
    o.valid_or_bad = false;
    o.is_far = false;
    o.geom_idx = 0xffffffffu;
    o.inst_idx = 0xffffffffu;
    o.prim_id = 0xffffffffu;
    o.mat_rec = 0xffffffffu;
    o.front = 0u;
    o.t_hit = -1.0f;
    o.bary = float2(0.0f, 0.0f);
    o.flag1000 = 0u;
    o.id800 = 0u;
    o.id200 = s.id200;
    o.packed3c = s.packed3c;
    return o;
}

// Trace mode: 0 = NEAR (t355), 1 = FAR-direct (t356), 2 = FAR-retry (t356, carries side state)
static inline TraceOut trace_one(
    instance_acceleration_structure scene,
    const device InstanceMeta *meta,
    uint nmeta,
    const device uchar *t340,
    uint n340,
    float3 O,
    float3 D,
    float tmax,
    float t_add,
    uint mode,
    thread SideState &side,
    bool defer_backface,
    thread uint *st)
{
    if (mode == 0u) stat_inc(st, GS_NEAR_RAYS);
    else stat_inc(st, GS_FAR_RAYS);

    // Console ISA (`b58eb3ca` 0x650..0x7bc, `3592426e` 0x734..0x800) only treats NaN/Inf ray
    // origin/direction as non-finite. A zero `tmax` (e.g. reused probe ray whose previous frame
    // stored `u36 = 0.0f` after a backface invalidation, giving `tmax1 = 0.0f`) is valid and
    // simply misses Phase 1 so Phase 2 extends from `t_start = 0.0f`.
    if (isinf(O.x) || isinf(O.y) || isinf(O.z) || isnan(O.x) || isnan(O.y) || isnan(O.z) ||
        isinf(D.x) || isinf(D.y) || isinf(D.z) || isnan(D.x) || isnan(D.y) || isnan(D.z) ||
        isinf(tmax) || isnan(tmax)) {
        stat_inc(st, GS_NOT_FINITE);
        return make_miss(side);
    }
    if (!(tmax > 0.0f)) {
        return make_miss(side);
    }

    // All traversals T1..T6, T8: mask 0x58, cull none, closest hit, t in [0, tmax).
    // Console ISA forces opacity field = 2 (`v_and_or_b32 ..., 3, 8` at 12a4, 205c,
    // 2f8c, 3e84, 4a84, 568c, 756c, 8a04) so EVERY triangle — including BLAS-opaque
    // geometry — enters the t340 material & backface filter (`2164: v_cmpx_ne_u32 1, v53`
    // is always true because `2 | (leaf48 & 1)` is 2 or 3). Without `non_opaque`,
    // opaque backfaces commit as valid hits (backface=0, never invalidating probes
    // inside walls) and opaque glass/portals/water (`M0 & 0x3da00`) block GI rays!
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.set_opacity_cull_mode(opacity_cull_mode::none);
    params.force_opacity(forced_opacity::non_opaque);
    params.accept_any_intersection(false);

    intersection_query<triangle_data, instancing> q;
    q.reset(ray(O, D, 0.0f, tmax), scene, 0x58u, params);

    uint iters = 0u;
    while (q.next()) {
        if (++iters >= 0xffffu) break;
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        float cur_extent = (q.get_committed_intersection_type() == intersection_type::triangle)
            ? q.get_committed_distance()
            : tmax;
        if (t < 0.0f || t >= cur_extent) continue;

        uint inst = q.get_candidate_instance_id();
        uint geom = q.get_candidate_geometry_id();
        uint prim = q.get_candidate_primitive_id();
        uint contrib = (inst < nmeta) ? instance_contribution(meta, inst) : 0u;
        uint user_id = (inst < nmeta) ? instance_user_id(meta, inst) : 0u;
        uint rec = contrib + geom;
        uint M0 = mat_dw(t340, n340, rec, 0u);

        if ((M0 & 0x1000u) != 0u) {
            if (mode != 1u) side.t1000 = min(side.t1000, t);
            continue;
        }
        if ((M0 & 0x800u) != 0u) {
            if (mode != 1u && t < side.t800) {
                side.t800 = t;
                side.id800 = (user_id & 0x3ffu) + 1u;
            }
            continue;
        }
        if ((M0 & 0x3c000u) != 0u) {
            if ((M0 & 0x20000u) == 0u && t < side.t3c) {
                side.t3c = t;
                if (mode == 0u) {
                    side.packed3c = (prim << 15) | (rec & 0x3fffu) | 0x4000u;
                }
            }
            continue;
        }

        uint M1 = mat_dw(t340, n340, rec, 1u);
        bool is_front = q.is_candidate_triangle_front_facing();
        bool accept_side = is_front || ((M0 & 0x100u) != 0u);
        bool is_water = (M0 & 0x200u) != 0u;

        if (!accept_side && (M1 & 4u) == 0u && !is_water) {
            side.t_back = min(side.t_back, t);
        }
        if (is_water && mode != 2u && t < side.t200) {
            side.t200 = t;
            side.id200 = user_id & 0x3ffu;
        }
        if (accept_side && !is_water) {
            q.commit_triangle_intersection();
        }
    }

    bool committed = (q.get_committed_intersection_type() == intersection_type::triangle);
    float best_t = committed ? q.get_committed_distance() : tmax;
    uint best_inst = committed ? q.get_committed_instance_id() : 0xffffffffu;
    uint best_geom = committed ? q.get_committed_geometry_id() : 0xffffffffu;
    uint best_prim = committed ? q.get_committed_primitive_id() : 0xffffffffu;
    uint best_contrib = (committed && best_inst < nmeta) ? instance_contribution(meta, best_inst) : 0u;
    uint best_rec = committed ? (best_contrib + best_geom) : 0xffffffffu;
    uint best_front = (committed && q.is_committed_triangle_front_facing()) ? 1u : 0u;
    float2 best_bary = committed ? q.get_committed_triangle_barycentric_coord() : float2(0.0f, 0.0f);

    TraceOut o = make_miss(side);
    if (committed || iters >= 0xffffu) {
        if (mode == 0u) stat_inc(st, GS_NEAR_HITS);
        else stat_inc(st, GS_FAR_HITS);

        o.flag1000 = (mode != 1u && side.t1000 <= best_t) ? 1u : 0u;
        bool bad = (iters >= 0xffffu) || (best_t > side.t_back + 1e-4f);
        o.valid_or_bad = true;
        if (bad) {
            stat_inc(st, GS_BACKFACE);
            o.is_far = (mode != 0u);
            o.geom_idx = 0x3ffu;
            o.inst_idx = 0xffffffffu;
            o.prim_id = 0xffffffffu;
            o.mat_rec = 0xffffffffu;
            o.front = 0u;
            o.t_hit = min(best_t, side.t_back) + t_add;
            o.bary = float2(0.0f, 0.0f);
            o.id800 = 0u;
        } else {
            o.is_far = (mode != 0u);
            o.geom_idx = best_geom;
            o.inst_idx = best_inst & 0xffffu;
            o.prim_id = best_prim;
            o.mat_rec = best_rec;
            o.front = best_front;
            o.t_hit = best_t + t_add;
            o.bary = best_bary;
            o.id800 = (mode != 1u && side.t800 <= best_t) ? side.id800 : 0u;
        }
        if (mode != 2u && side.t200 > best_t) {
            o.id200 = 31u;
        }
        if (mode == 0u && side.t3c >= best_t) {
            o.packed3c = 0u;
        }
        return o;
    }

    // No front/two-sided hit: check backface invalidation (deferred when NEAR will retry FAR,
    // matching ISA `b58eb3ca` 0x506c..0x9198 where FAR retry runs whenever NEAR did not commit).
    if (!defer_backface && side.t_back < 10000.0f) {
        stat_inc(st, GS_BACKFACE);
        o.valid_or_bad = true;
        o.is_far = false;
        o.geom_idx = 0x3ffu;
        o.t_hit = side.t_back + t_add;
        o.flag1000 = (mode != 1u && side.t1000 <= side.t_back) ? 1u : 0u;
        if (mode != 2u && side.t200 > side.t_back) {
            o.id200 = 31u;
        }
        return o;
    }

    // True miss (or NEAR miss carrying `side.t_back` into FAR retry).
    o.flag1000 = (mode != 1u && side.t1000 < 10000.0f) ? 1u : 0u;
    return o;
}

static inline float sphere_exit_t(float3 P, float3 D, float R) {
    if (R <= 0.0f) return 0.0f;
    float b = dot(P, D);
    float disc = fma(R, R, -dot(P, P)) + b * b;
    return sqrt(max(disc, 0.0f)) - b;
}

static inline TraceOut trace_phase(
    instance_acceleration_structure t355,
    instance_acceleration_structure t356,
    const device InstanceMeta *meta_near,
    uint nmeta_near,
    const device InstanceMeta *meta_far,
    uint nmeta_far,
    const device uchar *t340,
    uint n340,
    float3 P,
    float3 D,
    float tmax,
    float R,
    bool allow_far,
    thread uint *st)
{
    SideState side = init_side();
    if (!allow_far) {
        return trace_one(t355, meta_near, nmeta_near, t340, n340, P, D, tmax, 0.0f, 0u, side, false, st);
    }
    if (length(P) > fabs(R)) {
        return trace_one(t356, meta_far, nmeta_far, t340, n340, P, D, tmax, 0.0f, 1u, side, false, st);
    }
    float tsph = sphere_exit_t(P, D, R);
    float ext = tmax - tsph;
    bool will_retry = (ext > 0.0f);
    TraceOut near_res = trace_one(t355, meta_near, nmeta_near, t340, n340, P, D, tmax, 0.0f, 0u, side, will_retry, st);
    if (near_res.valid_or_bad) {
        return near_res;
    }
    if (will_retry) {
        stat_inc(st, GS_RETRIES);
        // Carries `side` (including `side.t_back`) from NEAR into FAR-retry, matching ISA (T5->T8, T4->T6).
        return trace_one(t356, meta_far, nmeta_far, t340, n340, P + tsph * D, D, ext, tsph, 2u, side, false, st);
    }
    return near_res;
}

static inline bool trace_t357(instance_acceleration_structure t357, float3 O, float3 D, float t_hit) {
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.set_opacity_cull_mode(opacity_cull_mode::none);
    params.force_opacity(forced_opacity::non_opaque);
    params.accept_any_intersection(false);

    intersection_query<triangle_data, instancing> q;
    q.reset(ray(O, D, 0.0f, 10000.0f), t357, 0xffu, params);

    float tF = 10000.0f;
    float tB = 10000.0f;
    bool back = false;
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if (t < 0.0f || t >= tB) continue;
        if (q.is_candidate_triangle_front_facing()) {
            tF = min(tF, t);
        } else {
            q.commit_triangle_intersection();
            tB = t;
            back = true;
        }
    }
    if (!back) return false;
    bool aa = (t_hit > tF) && (t_hit < tB);
    return aa || ((tB < tF) && (tB >= t_hit - 0.1f));
}

static inline void store_u36(texture2d<float, access::write> u36, uint x, uint y, float dist) {
    if (x < u36.get_width() && y < u36.get_height()) {
        u36.write(float4(dist, 0.0f, 0.0f, 0.0f), uint2(x, y));
    }
}

kernel void cs_gather_vbuffer(
    instance_acceleration_structure t355 [[buffer(0)]],
    instance_acceleration_structure t356 [[buffer(1)]],
    instance_acceleration_structure t357 [[buffer(2)]],
    const device InstanceMeta *meta_near [[buffer(3)]],
    const device InstanceMeta *meta_far [[buffer(4)]],
    const device uchar *t339 [[buffer(5)]],
    const device uchar *t12 [[buffer(6)]],
    const device uchar *t340 [[buffer(7)]],
    const device uchar *t348 [[buffer(8)]],
    const device uchar *t347 [[buffer(9)]],
    const device uchar *t341 [[buffer(10)]],
    const device uchar *t64 [[buffer(11)]],
    const device uchar *t65 [[buffer(12)]],
    const device uchar *t358 [[buffer(13)]],
    const device uchar *t7 [[buffer(14)]],
    const device uchar *t_prev_idx [[buffer(15)]],
    const device uchar *b0 [[buffer(16)]],
    const device uchar *b3 [[buffer(17)]],
    device uchar *u44 [[buffer(18)]],
    device uchar *u10 [[buffer(19)]],
    device atomic_uint *u46 [[buffer(20)]],
    device uchar *u43 [[buffer(21)]],
    device atomic_uint *u48 [[buffer(22)]],
    device atomic_uint *u45 [[buffer(23)]],
    device uchar *u47 [[buffer(24)]],
    device uchar *u49 [[buffer(25)]],
    device uchar *u9 [[buffer(26)]],
    XH_HEAP_PARAM(HeapP, heap) [[buffer(27)]],
    constant GatherArgs &args [[buffer(28)]],
    device atomic_uint *stats [[buffer(29)]],
    texture2d<float, access::read> prev_tex [[texture(0)]],
    texture2d<float, access::write> u36 [[texture(1)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    XH_HEAP_LOCAL(HeapP, heap)
    uint st[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    stat_inc(st, GS_LANES);

#ifdef PRIMARY
    uint N = ldc(t12, args.b12, 0x588u);
    if (N == 0u) {
        simd_stat_add(stats, GS_LANES, st[GS_LANES]);
        return;
    }
    uint groups_per_probe = max((N * N) >> 5, 1u);
    uint probe_req_idx = gid.x / groups_per_probe;
    uint sub = gid.x % groups_per_probe;
    uint tiles_x = max(N >> 3, 1u);
    uint tile_x = sub % tiles_x;
    uint tile_y = sub / tiles_x;
    uint rx = (tile_x << 3) + tid.x;
    uint ry = (tile_y << 2) + tid.y;
    uint seed_ray = N * rx + ry;
#else
    uint N = 8u;
    uint probe_req_idx = gid.x >> 1;
    uint ray_local = ((gid.x & 1u) << 5) + tid.x;
    uint rx = ray_local & 7u;
    uint ry = ray_local >> 3;
    uint seed_ray = ray_local;
#endif

    uint2 req = load_format_xy(t339, args.b339, args.f339, probe_req_idx);
    uint w0 = req.x;
    uint probe_id = req.y;
    uint linear = w0 & 0x0fffffffu;
    uint cascade = w0 >> 29;
    bool with_far_p1 = (int(w0) < 0);

#ifdef PRIMARY
    uint dim_xy = ldc(t12, args.b12, 0x408u);
    uint dim_z = ldc(t12, args.b12, 0x40cu);
    uint cas_off = 0x410u + cascade * 16u;
    uint cas_z_off = 0x46cu + cascade * 16u;
    uint ray_idx = probe_id * N * N + ry * N + rx;
#else
    uint dim_xy = ldc(t12, args.b12, 0x58cu);
    uint dim_z = ldc(t12, args.b12, 0x590u);
    uint cas_off = 0x594u + cascade * 16u;
    uint cas_z_off = 0x5f0u + cascade * 16u;
    uint ray_idx = (probe_id << 6) + ray_local;
#endif
    if (dim_xy == 0u || dim_z == 0u) {
        simd_stat_add(stats, GS_LANES, st[GS_LANES]);
        return;
    }

    uint cell_x = linear / (dim_xy * dim_z);
    uint cell_y = (linear / dim_z) % dim_xy;
    uint cell_z = linear % dim_z;

    float cx = ldcf(t12, args.b12, cas_off);
    float cy = ldcf(t12, args.b12, cas_off + 4u);
    float cz = ldcf(t12, args.b12, cas_off + 8u);
    float ext_xy = ldcf(t12, args.b12, cas_off + 12u);
    float ext_z = ldcf(t12, args.b12, cas_z_off);

    float nx = ((float(cell_x) + 0.5f) / float(dim_xy)) * 2.0f - 1.0f;
    float ny = ((float(cell_y) + 0.5f) / float(dim_xy)) * 2.0f - 1.0f;
    float nz = ((float(cell_z) + 0.5f) / float(dim_z)) * 2.0f - 1.0f;
    float3 O = float3(fma(ext_xy, nx, cx), fma(ext_xy, ny, cy), fma(ext_z, nz, cz));

    // PRNG jitter & concentric equal-area octahedral direction.
    float3 cam_ref = float3(ldcf(b0, args.b0, 0xc0u), ldcf(b0, args.b0, 0xc4u), ldcf(b0, args.b0, 0xc8u));
    float jitter_scale = ldcf(b3, args.bb3, 0x08u);
    uint fx = as_type<uint>(floor((O.x - 0.25f) - cam_ref.x)) & 0x00ffffffu;
    uint fy = as_type<uint>(floor((O.y - 0.25f) - cam_ref.y)) & 0x00ffffffu;
    uint fz = as_type<uint>(floor((O.z - 0.25f) - cam_ref.z)) & 0x00ffffffu;
    const uint K = 0x00c083c5u;
    const uint C = 0x3c6ef35fu;
    uint hx = fx * K + C;
    uint hy = fy * K + C;
    uint hz = fz * K + C;
    uint hr = mad_u24(seed_ray, K, C);
    uint h0 = mad_u24(hy, hr, hx);
    uint h1 = mad_u24(h0, hz, hy);
    uint h2 = mad_u24(h0, h1, hz);
    uint h3 = mad_u24(h1, h2, hr);
    h0 ^= h0 >> 12;
    h1 ^= h1 >> 12;
    h2 ^= h2 >> 12;
    h3 ^= h3 >> 12;
    uint r0 = mad_u24(h1, h3, h0);
    uint r1 = mad_u24(r0, h2, h1);
    float jx = fma(float(r0 & 0x00ffffffu), 5.960464477539063e-8f, -0.5f);
    float jy = fma(float(r1 & 0x00ffffffu), 5.960464477539063e-8f, -0.5f);

    float invN = 1.0f / float(N);
    float u = fma((float(rx) + 0.5f + jitter_scale * jx) * invN, 2.0f, -1.0f);
    float v = fma((float(ry) + 0.5f + jitter_scale * jy) * invN, 2.0f, -1.0f);
    float d = (1.0f - fabs(u)) - fabs(v);
    float r = 1.0f - fabs(d);
    float phi = (r != 0.0f) ? (((fabs(v) - fabs(u)) / r + 1.0f) * 0.785398185f) : 0.0f;
    float sin_t = sqrt(max(fma(-r, r, 2.0f), 0.0f)) * r;
    float3 D = float3(
        copysign(cos(phi), u) * sin_t,
        copysign(sin(phi), v) * sin_t,
        copysign(fma(-r, r, 1.0f), d)
    );

    // Phase 1 tmax1 (from previous frame probe distance if valid, else min(20, max_dist1)).
#ifdef PRIMARY
    float max_dist1 = ldcf(b3, args.bb3, 0x40u);
    float max_dist2 = max_dist1;
    uint scroll_off = 0x140u + cascade * 16u;
    uint cascade_stride = ldc(b3, args.bb3, 0x10u);
#else
    float max_dist1 = ldcf(b3, args.bb3, 0x44u);
    float max_dist2 = ldcf(b3, args.bb3, 0x40u);
    uint scroll_off = 0x190u + cascade * 16u;
    uint cascade_stride = ldc(b3, args.bb3, 0x14u);
#endif
    float dist = min(20.0f, max_dist1);
    int ox = int(ldc(b3, args.bb3, scroll_off));
    int oy = int(ldc(b3, args.bb3, scroll_off + 4u));
    int oz = int(ldc(b3, args.bb3, scroll_off + 8u));
    int px = int(cell_x) + ox;
    int py = int(cell_y) + oy;
    int pz = int(cell_z) + oz;
    bool prev_valid = (px >= 0 && py >= 0 && pz >= 0 &&
                       uint(px) < dim_xy && uint(py) < dim_xy && uint(pz) < dim_z);
    if (prev_valid && cascade > 0u) {
        int qxy = int(dim_xy >> 2);
        int qz = int(dim_z >> 2);
        bool in_hole = (px > qxy && px < 3 * qxy - 1 &&
                        py > qxy && py < 3 * qxy - 1 &&
                        pz > qz && pz < 3 * qz - 1);
        if (in_hole) prev_valid = false;
    }
    if (prev_valid && args.has_prev_tex != 0u && args.b_prev_idx >= 4u) {
        uint prev_lin = uint(px) * dim_xy * dim_z + uint(py) * dim_z + uint(pz) + cascade * cascade_stride;
        uint entry = load_format_x(t_prev_idx, args.b_prev_idx, args.f_prev_idx, prev_lin);
        if ((entry & 0x20000000u) == 0u) {
            uint ptx = entry & 0x7fu;
            uint pty = (entry >> 7) & 0x3ffu;
            uint pitch = N + 2u;
            uint sx = ptx * pitch + 1u + rx;
            uint sy = pty * pitch + 1u + ry;
            if (sx < prev_tex.get_width() && sy < prev_tex.get_height()) {
                float prev_dist = prev_tex.read(uint2(sx, sy)).x;
                dist = min(max_dist1, prev_dist * 1.1f);
            }
        }
    }
    float tmax1 = (0.0f <= dist) ? dist : 10000.0f;
    float R = ldcf(t12, args.b12, 0x7c8u);

    // Phase 1 trace.
    TraceOut res = trace_phase(t355, t356, meta_near, args.nmeta_near, meta_far, args.nmeta_far,
                               t340, args.n340, O, D, tmax1, R, with_far_p1, st);

    // Phase 2 extension if Phase 1 had a true miss.
    if (!res.valid_or_bad) {
        stat_inc(st, GS_PHASE2);
        float t_start = 0.9f * tmax1;
        float3 O2 = O + t_start * D;
        float tmax2 = (max_dist2 >= 0.0f) ? max_dist2 : 10000.0f;
        TraceOut p2 = trace_phase(t355, t356, meta_near, args.nmeta_near, meta_far, args.nmeta_far,
                                  t340, args.n340, O2, D, tmax2, R, true, st);
        // Merge Phase 1 side state with Phase 2 results (matches ISA 0x5e28..0x5e90).
        uint m_id200 = (p2.id200 == 31u) ? res.id200 : p2.id200;
        uint m_packed3c = (p2.packed3c == 0u) ? res.packed3c : p2.packed3c;
        uint m_flag1000 = (p2.flag1000 != 0u) ? p2.flag1000 : res.flag1000;
        uint m_id800 = (p2.id800 == 0u) ? res.id800 : p2.id800;
        res = p2;
        res.id200 = m_id200;
        res.packed3c = m_packed3c;
        res.flag1000 = m_flag1000;
        res.id800 = m_id800;
        if (res.valid_or_bad) {
            stat_inc(st, GS_PHASE2_HITS);
            res.t_hit += t_start;
        }
    }

    // Water-plane (M0 & 0x200) Grid B / Grid A marking & u47 store.
    if (res.id200 != 31u && res.id200 < args.n348) {
        uint hw = ld(t348, ulong(res.id200) * 4ul);
        float c50 = ldcf(b0, args.b0, 0xc8u);
        float inv_dz = (D.z != 0.0f) ? (1.0f / D.z) : 0.0f;
        float tp = max(1e-4f, (fma(h2f(hw), 1.0f, -O.z) + c50) * inv_dz);
        float3 Pw = O + tp * D;

        uint bidx = 0u;
        if (grid_b(t12, args.b12, Pw, true, D, bidx) && bidx < args.n10) {
            store_format_x(u10, args.f10, bidx, 64u);
            stat_inc(st, GS_U10_MARKS);
        }

#ifdef PRIMARY
        // Primary only: Grid A (u9) water-plane 2x2x2 marking when d2 < 400 and inside camera frustum.
        if (args.n9 > 0u) {
            float3 Ps = float3(rint(Pw.x * (1.0f / 3.0f)) * 3.0f, rint(Pw.y * (1.0f / 3.0f)) * 3.0f, Pw.z);
            if (dot(Ps, Ps) < 400.0f) {
                float4 r0v = float4(ldcf(b0, args.b0, 0x160u), ldcf(b0, args.b0, 0x164u), ldcf(b0, args.b0, 0x168u), ldcf(b0, args.b0, 0x16cu));
                float4 r1v = float4(ldcf(b0, args.b0, 0x170u), ldcf(b0, args.b0, 0x174u), ldcf(b0, args.b0, 0x178u), ldcf(b0, args.b0, 0x17cu));
                float4 r2v = float4(ldcf(b0, args.b0, 0x180u), ldcf(b0, args.b0, 0x184u), ldcf(b0, args.b0, 0x188u), ldcf(b0, args.b0, 0x18cu));
                float4 r3v = float4(ldcf(b0, args.b0, 0x190u), ldcf(b0, args.b0, 0x194u), ldcf(b0, args.b0, 0x198u), ldcf(b0, args.b0, 0x19cu));
                float4 clip = r0v * Pw.x + r1v * Pw.y + r2v * Pw.z + r3v;
                float invw = (clip.w != 0.0f) ? (1.0f / clip.w) : 0.0f;
                float ndc_x = clip.x * invw;
                float ndc_y = clip.y * invw;
                float ndc_z = clip.z * invw;
                float fu = fma(ndc_x, 0.5f, 0.5f);
                float fv = fma(-ndc_y, 0.5f, 0.5f);
                if (ndc_z > 0.0f && fu >= 0.0f && fu <= 1.0f && fv >= 0.0f && fv <= 1.0f) {
                    uint LA = 0u;
                    float ax, ay, az;
                    uint cntA = ldc(t12, args.b12, 0x72cu);
                    for (;;) {
                        float4 g = float4(ldcf(t12, args.b12, 0x4b0u + 16u * LA), ldcf(t12, args.b12, 0x4b4u + 16u * LA),
                                          ldcf(t12, args.b12, 0x4b8u + 16u * LA), ldcf(t12, args.b12, 0x4bcu + 16u * LA));
                        float gz = ldcf(t12, args.b12, 0x50cu + 16u * LA);
                        ax = fma(g.w, Ps.x, g.x);
                        ay = fma(g.w, Ps.y, g.y);
                        az = fma(gz, Ps.z, g.z);
                        bool out = (fabs(ax) > 1.0f) || (fabs(ay) > 1.0f) || (fabs(az) > 1.0f);
                        if (!(out && ((cntA - 1u) > LA)) || LA >= 15u) break;
                        LA++;
                    }
                    if (!(1.0f < fabs(ax) || 1.0f < fabs(ay) || 1.0f < fabs(az))) {
                        float ux = fma(ax, 0.5f, 0.5f), uy = fma(ay, 0.5f, 0.5f), uz = fma(az, 0.5f, 0.5f);
                        int xb = cvt_i32(fma(float(dim_xy), ux, -0.5f));
                        int yb = cvt_i32(fma(float(dim_xy), uy, -0.5f));
                        int zb = cvt_i32(fma(float(dim_z), uz, -0.5f));
                        for (int dx = 0; dx < 2; dx++) {
                            for (int dy = 0; dy < 2; dy++) {
                                for (int dz = 0; dz < 2; dz++) {
                                    int x = xb + dx, y = yb + dy, z = zb + dz;
                                    if (x >= 0 && y >= 0 && z >= 0 &&
                                        uint(x) < dim_xy && uint(y) < dim_xy && uint(z) < dim_z) {
                                        uint aidx = uint(z) + dim_z * uint(y) + (dim_z * uint(x)) * dim_xy + ((dim_xy * LA) * dim_xy) * dim_z;
                                        if (aidx < args.n9) {
                                            store_format_x(u9, args.f9, aidx, 2u);
                                            stat_inc(st, GS_U9_MARKS);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
#endif
        if (probe_id < args.n47) {
            store_format_x(u47, args.f47, probe_id, hw & 0xffffu);
        }
    }

    // Post-trace hit / miss / capped-backface processing.
    bool normal_hit = res.valid_or_bad && (res.geom_idx != 0x3ffu);
    uint flag_u48 = 0u;
    uint u46_add = 0u;
    float u36_dist = 10000.0f;

    uint u45_bin = 0xffffffffu;
    if (!normal_hit) {
        if (!res.valid_or_bad) {
            stat_inc(st, GS_MISSES);
            u46_add = 0u;
            u36_dist = 10000.0f;
        } else {
#ifdef PRIMARY
            u46_add = (N * N) << 1;
#else
            u46_add = 128u;
#endif
            u36_dist = 0.0f;
            res.front = 0u;
        }

        // Miss transmittance RGB (only on true miss with packed3c bit 14 set & material bit 16 set).
        float3 rgb = float3(1.0f, 1.0f, 1.0f);
        if (!res.valid_or_bad && ((res.packed3c >> 14) & 1u) != 0u) {
            uint rec = res.packed3c & 0x3fffu;
            uint M0 = mat_dw(t340, args.n340, rec, 0u);
            if ((M0 & 0x10000u) != 0u) {
                uint IB = mat_dw(t340, args.n340, rec, 3u);
                uint VB = mat_dw(t340, args.n340, rec, 4u);
                uint prim = (res.packed3c >> 15) & 0xffffu;
                uint3 ix = cluster_tri(heap, args.nheap, IB, prim);

                uint d27 = mat_dw(t340, args.n340, rec, 27u);
                uint tintIdx = (d27 < args.n7) ? (ld(t7, ulong(d27) * 48ul) & 0xffffu) : 0u;

                uint vh12 = hld(heap, args.nheap, VB, 12ul);
                uint vbase = (vh12 >> 7) & 0x01fffffcu;
                uint vstride = (vh12 >> 3) & 60u;
                uint fmt = vh12 & 15u;
                float2 uvA = uv_at(heap, args.nheap, VB, ix.x, fmt, vstride, vbase);
                float2 uvB = uv_at(heap, args.nheap, VB, ix.y, fmt, vstride, vbase);
                float2 uvC = uv_at(heap, args.nheap, VB, ix.z, fmt, vstride, vbase);
                float2 uv = (uvA + uvB + uvC) * (1.0f / 3.0f);

                uint texIdx = mat_dw(t340, args.n340, rec, 13u);
                float3 texRGB = float3(1.0f, 1.0f, 1.0f);
                if (texIdx < args.nheap && heap[texIdx].buffer == nullptr) {
                    constexpr sampler s_clamp(address::clamp_to_edge, filter::linear, mip_filter::linear);
                    texRGB = heap[texIdx].texture.sample(s_clamp, uv, level(0.0f)).rgb;
                }

                float rowF = (tintIdx < args.n65) ? as_type<float>(ld(t65, ulong(tintIdx) * 8ul)) : -1.0f;
                if (rowF < 0.0f) {
                    rowF = h2f(mat_dw(t340, args.n340, rec, 28u));
                }

                uint vh4 = hld(heap, args.nheap, VB, 4ul);
                uint cstride = (vh4 >> 3) & 60u;
                uint cbase = (vh4 >> 7) & 0x01fffffcu;
                float bA = float((hld(heap, args.nheap, VB, ulong(mad_u24(cstride, ix.x, cbase))) >> 16) & 0xffu);
                float bB = float((hld(heap, args.nheap, VB, ulong(mad_u24(cstride, ix.y, cbase))) >> 16) & 0xffu);
                float bC = float((hld(heap, args.nheap, VB, ulong(mad_u24(cstride, ix.z, cbase))) >> 16) & 0xffu);

                uint lutIdx = mat_dw(t340, args.n340, rec, 15u);
                float3 lutSum = float3(3.0f, 3.0f, 3.0f);
                if (lutIdx < args.nheap && heap[lutIdx].buffer == nullptr) {
#ifdef XH_DIRECT_HEAP
                    texture1d<float> tx1d = heap.tex_as<texture1d<float>>(lutIdx);
#else
                    texture1d<float> tx1d = reinterpret_cast<const device HeapEntry1D *>(heap)[lutIdx].texture;
#endif
                    uint w = tx1d.get_width();
                    if (w > 0u) {
                        uint low3 = w & 7u;
                        uint rowStride = 256u >> low3;
                        uint numRows = max(w >> (8u - low3), 1u);
                        uint row = cvt_u32(rowF);
                        if (row >= numRows) row = numRows - 1u;
                        uint rowBase = row * rowStride;
                        uint cA = min(rowBase + cvt_u32(bA + 0.5f), w - 1u);
                        uint cB = min(rowBase + cvt_u32(bB + 0.5f), w - 1u);
                        uint cC = min(rowBase + cvt_u32(bC + 0.5f), w - 1u);
                        lutSum = tx1d.read(cA).rgb + tx1d.read(cB).rgb + tx1d.read(cC).rgb;
                    }
                }
                rgb = (texRGB * (1.0f / 3.0f)) * lutSum;
            }
        }

        uint r5 = cvt_u32(max(0.0322580636f, rgb.x) * 31.0f);
        uint g5 = cvt_u32(max(0.0322580636f, rgb.y) * 31.0f);
        uint b5 = cvt_u32(max(0.0322580636f, rgb.z) * 31.0f);
        uint w = (b5 << 10) | (g5 << 5) | r5;
#ifdef PRIMARY
        uint bit7 = 0x80u;
#else
        uint bit7 = (!res.valid_or_bad) ? 0x80u : 0x00u;
#endif
        uint base43 = 6u * ray_idx;
        if (base43 + 5u < args.n43) {
            store_format_x(u43, args.f43, base43 + 0u, 0u);
            store_format_x(u43, args.f43, base43 + 1u, 0u);
            store_format_x(u43, args.f43, base43 + 2u, ((g5 << 5) | r5) & 0xffu);
            store_format_x(u43, args.f43, base43 + 3u, ((w >> 8) & 0x7fu) | bit7);
            store_format_x(u43, args.f43, base43 + 4u, 0u);
            store_format_x(u43, args.f43, base43 + 5u, 0u);
        }
    } else {
        u46_add = 1u;
        uint hg = res.mat_rec & 0x3fffu;
        uint M0 = mat_dw(t340, args.n340, hg, 0u);
        if (hg < args.n340 && M0 < 0xffc00000u && hg < args.n45) {
            u45_bin = hg;
            stat_inc(st, GS_U45_ADDS);
        }

        // Secondary t357 visibility + material bit-10 fallback (NEAR normal hits only).
        if (!res.is_far) {
            bool f357 = trace_t357(t357, O, D, res.t_hit);
            bool fmat = false;
            if (f357) {
                stat_inc(st, GS_T357_FLAGS);
            } else {
                uint M1 = mat_dw(t340, args.n340, hg, 1u);
                if (((M1 >> 10) & 1u) != 0u) {
                    uint inst_slot = res.inst_idx & 0x7fffu;
                    uint inst_dw12 = (inst_slot < args.n341) ? ld(t341, ulong(inst_slot) * 64ul + 48ul) : 0u;
                    uint obj_idx = (inst_dw12 >> 10) & 0x1fffu;
                    if (obj_idx < args.n347) {
                        int obj_dw5 = int(ld(t347, ulong(obj_idx) * 68ul + 20ul));
                        uint obj_dw12 = ld(t347, ulong(obj_idx) * 68ul + 48ul);
                        if (obj_dw5 >= 0 && obj_dw12 != 0u) {
                            uint IB = mat_dw(t340, args.n340, hg, 3u);
                            uint VB = mat_dw(t340, args.n340, hg, 4u);
                            uint iA = cluster_tri(heap, args.nheap, IB, res.prim_id).x;
                            uint vh4 = hld(heap, args.nheap, VB, 4ul);
                            uint cstride = (vh4 >> 3) & 60u;
                            uint cbase = (vh4 >> 7) & 0x01fffffcu;
                            uint vc = hld(heap, args.nheap, VB, ulong(mad_u24(cstride, iA, cbase)));
                            uint part_idx = (vc >> 24) & 0xffu;
                            uint remap = hld(heap, args.nheap, obj_dw12, ulong(part_idx) * 4ul);
                            uint part_off = (remap < 256u) ? remap : 0u;
                            uint base_off = hld(heap, args.nheap, obj_dw12, 256ul * 4ul);
                            uint entry_idx = base_off + part_off;
                            uint sub_idx = (uint(obj_dw5) < args.n7) ? (ld(t7, ulong(obj_dw5) * 48ul + 12ul) >> 16) : 0u;
                            uint t64_w6 = (sub_idx < args.n64) ? ld(t64, ulong(sub_idx) * 32ul + 24ul) : 0u;
                            uint t358_w12 = (entry_idx < args.n358) ? ld(t358, ulong(entry_idx) * 100ul + 48ul) : 0u;
                            fmat = (((t64_w6 >> 17) & (t358_w12 >> 3) & 1u) != 0u);
                        } else {
                            fmat = (as_type<float>(ld(t347, ulong(obj_idx) * 68ul + 8ul)) > 0.0f);
                        }
                    }
                    if (fmat) stat_inc(st, GS_MAT_FLAGS);
                }
            }
            if (f357 || fmat) {
                flag_u48 = 1u;
            }
        }

        // u49 store (normal hits only).
        if (ray_idx < args.n49) {
            store_format_x(u49, args.f49, ray_idx, res.packed3c);
        }

#ifdef PRIMARY
        u36_dist = res.t_hit;
        bool mark_grid_b = (res.front != 0u);
#else
        u36_dist = ((M0 & 7u) == 3u) ? -res.t_hit : res.t_hit;
        bool mark_grid_b = true;
#endif
        if (mark_grid_b) {
            float3 Q = O + (res.t_hit - 0.25f) * D;
            uint bidx = 0u;
            if (grid_b(t12, args.b12, Q, false, D, bidx) && bidx < args.n10) {
                store_format_x(u10, args.f10, bidx, 64u);
                stat_inc(st, GS_U10_MARKS);
            }
        }
    }

    // SIMD-coalesced bin histogram u45 (one atomic per distinct bin in the wave).
    simd_hist_add(u45, args.n45, u45_bin, u45_bin != 0xffffffffu);

    // Wave-reduced per-probe counters u46 and u48 (all lanes in a group share probe_id).
    uint wave_sum = simd_sum(u46_add);
    if (simd_is_first() && wave_sum != 0u && probe_id < args.n46) {
        atomic_fetch_add_explicit(&u46[probe_id], wave_sum, memory_order_relaxed);
    }
    uint wave_u48 = simd_sum(flag_u48);
    if (simd_is_first() && wave_u48 != 0u && probe_id < args.n48) {
        atomic_fetch_add_explicit(&u48[probe_id], wave_u48, memory_order_relaxed);
    }

    // Ray hit record u44 (3 words/ray, written by ALL lanes).
    uint t16 = uint(as_type<ushort>(half(res.t_hit))) & 0x7fffu;
    uint word0 = (res.id200 << 27) | (cvt_u32(2047.0f * res.bary.y) << 16) | (res.flag1000 != 0u ? 0x8000u : 0u) | t16;
    uint word1 = (res.inst_idx << 17) | ((res.id800 << 10) & 0x0001fc00u) | (res.geom_idx & 0x3ffu);
    uint word2 = (res.valid_or_bad ? 0x80000000u : 0u) |
                 (res.front != 0u ? 0x40000000u : 0u) |
                 (res.is_far ? 0x20000000u : 0u) |
                 (flag_u48 != 0u ? 0x10000000u : 0u) |
                 ((res.prim_id << 11) & 0x0ffff800u) |
                 cvt_u32(2047.0f * res.bary.x);
    uint base44 = 3u * ray_idx;
    if (base44 + 2u < args.n44) {
        store_format_x(u44, args.f44, base44 + 0u, word0);
        store_format_x(u44, args.f44, base44 + 1u, word1);
        store_format_x(u44, args.f44, base44 + 2u, word2);
    }

    // Output probe distance atlas u36 + 1px octahedral border replication.
    uint bx = (probe_id & 0x7fu) * (N + 2u);
    uint by = (probe_id >> 7) * (N + 2u);
    store_u36(u36, bx + 1u + rx, by + 1u + ry, u36_dist);
    if (rx == 0u) {
        store_u36(u36, bx, by + N - ry, u36_dist);
        if (ry == 0u) store_u36(u36, bx + N + 1u, by + N + 1u, u36_dist);
        if (ry == N - 1u) store_u36(u36, bx + N + 1u, by, u36_dist);
    }
    if (ry == 0u) {
        store_u36(u36, bx + N - rx, by, u36_dist);
    }
    if (rx == N - 1u) {
        store_u36(u36, bx + N + 1u, by + N - ry, u36_dist);
        if (ry == N - 1u) store_u36(u36, bx, by, u36_dist);
        if (ry == 0u) store_u36(u36, bx, by + N + 1u, u36_dist);
    }
    if (ry == N - 1u) {
        store_u36(u36, bx + N - rx, by + N + 1u, u36_dist);
    }
    for (uint i = 0u; i < 16u; ++i) {
        simd_stat_add(stats, i, st[i]);
    }
}
