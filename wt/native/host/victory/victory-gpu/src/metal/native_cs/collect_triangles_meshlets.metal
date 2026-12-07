// CS_CollectTriangles_Meshlets (title program 6b82bc7d22016cb5), group of 1024 threads.
// Notes: analysis/decoded/wave64/collect_triangles_meshlets.md
//
// One group works on one job (record gid.z of the job list): a meshlet mesh whose triangles are
// tested against a cull volume (facing a direction, then touching a box or a sphere). The
// triangles that pass are noted as bits in the group's shared memory; thread 0 then takes room
// for their indices from the index heap's allocator, and the passing triangles' vertex indices
// are written there, packed.
//
// Thread t of group x works on triangles x * 1024 + t, + 1024, + 2048, ... up to the job's count,
// as the program does (so one group in x covers a whole job; groups further along x repeat part
// of it, in the program as here).
//
// The program uses the view heap: the two buffers a job names by heap index (its meshlet stream
// and its vertex stream) are not in the program's resource list. The host's copy of the heap is
// resource 12 (buffer 13), 24 bytes a slot, `args.len[12]` its length in bytes.

#define CTM_MASK_DWORDS 8183u // the pass bits the program clears: triangles 0 .. 261855
#define CTM_NONE 0xffffffffu

struct CtmBuf {
    const device uchar *p;
    uint len;
};

static inline uint ctm_ld(CtmBuf b, uint off) { return ncs_ld(b.p, b.len, off); }
static inline float ctm_ldf(CtmBuf b, uint off) { return ncs_ldf(b.p, b.len, off); }

// A dword of record `index` of a view of `stride`-byte records (the console checks the record
// number of an indexed load, not a wrapped byte offset).
static inline uint ctm_ld_rec(CtmBuf b, uint index, uint stride, uint off) {
    ulong o = ulong(index) * ulong(stride) + ulong(off);
    return (o + 4ul <= ulong(b.len)) ? *reinterpret_cast<const device uint *>(b.p + o) : 0u;
}

// A slot of the host's copy of the title's view heap.
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(NcsHeapP, NcsHeapEntry, const device uchar *, buffer, texture2d<float>, texture, metadata)
#else
struct NcsHeapEntry {
    const device uchar *buffer; // the view's memory, or null
    texture2d<float> texture;
    ulong metadata; // low half: the view's length in bytes
};
typedef const device NcsHeapEntry *NcsHeapP;
#endif

// The view in heap slot `index`. A slot past the heap's end or without a buffer is an empty view:
// every load from it gives 0. `nothing` is any valid pointer (never read through: the length is 0).
static inline CtmBuf ctm_heap(NcsHeapP heap, uint heap_len, uint index, const device uchar *nothing) {
    index &= 0x07ffffffu; // (the program shifts the index left by 5 to find the descriptor)
    CtmBuf b;
    b.p = nothing;
    b.len = 0u;
    if (index < heap_len / 24u) {
        const device uchar *p = heap[index].buffer;
        if (p != nullptr) {
            b.p = p;
            b.len = uint(heap[index].metadata & 0xfffffffful);
        }
    }
    return b;
}

// ---- the meshlet stream ----
// dword 0: meshlet count (17 bits) | bone field (12 bits, at 17) | bit 29 | bit 30; dword 1:
// triangle count. Then at byte 12 the meshlets (16 bytes each), the triangles (a dword each), the
// meshlets' vertex tables (16 bits a vertex).

// The 16-bit value at byte `addr` (a multiple of 2).
static inline uint ctm_u16(CtmBuf a, uint addr) {
    uint w = ctm_ld(a, addr & 0x7ffffffcu);
    return ((addr >> 1) & 1u) != 0u ? (w >> 16) : (w & 0xffffu);
}

// The three vertex indices of triangle `tri`: its dword is three 7-bit corners (at 0, 7, 14) and
// its meshlet (11 bits, at 21); a corner is an entry of the meshlet's vertex table.
static inline uint3 ctm_triangle(CtmBuf a, uint tri_base, uint vtx_base, uint tri) {
    uint td = ctm_ld(a, (tri << 2) + tri_base);
    uint mo = (td >> 17) & 0x7ff0u;
    uint m0 = ctm_ld(a, mo + 12u);
    uint m1 = ctm_ld(a, mo + 16u);
    uint vb = ((((m0 << 2) & 0x10000u) | (m1 & 0xffffu)) << 1) + vtx_base;
    return uint3(ctm_u16(a, vb + ((td << 1) & 0xfeu)), ctm_u16(a, vb + ((td >> 6) & 0xfeu)), ctm_u16(a, vb + ((td >> 13) & 0xfeu)));
}

// ---- the vertex stream ----

struct CtmQuant {
    float3 scale;
    float3 bias;
    uint order;
};

// A position: three floats, or 24 + 24 + 16 bits in 8 bytes, scaled and biased, the 16-bit
// component being the axis `order` says.
static inline float3 ctm_position(CtmBuf b, uint addr, bool quantized, CtmQuant q) {
    if (!quantized) {
        return float3(ctm_ldf(b, addr), ctm_ldf(b, addr + 4u), ctm_ldf(b, addr + 8u));
    }
    uint d0 = ctm_ld(b, addr);
    uint d1 = ctm_ld(b, addr + 4u);
    float c0 = fma(q.scale.x, float(d0 >> 8), q.bias.x);
    float c1 = fma(q.scale.y, float((d0 & 0xffu) | ((d1 & 0xffffu) << 8)), q.bias.y);
    float c2 = fma(q.scale.z, float(d1 >> 16), q.bias.z);
    if (q.order == 0u) {
        return float3(c2, c1, c0);
    }
    if (q.order == 1u) {
        return float3(c1, c2, c0);
    }
    return float3(c0, c1, c2);
}

// The bone of vertex `vi`. `packed`: the stream's own table (the header's bit 30, asked for by
// the job's flag 4): one bone for the whole mesh (bit 29), or 1 << field bytes a vertex. Else the
// first of the vertex's blend indices (4 x 8 bits when the element is 4 bytes, 4 x 16 when 8).
static inline uint ctm_bone(CtmBuf b, uint vi, uint off, uint size, bool packed, bool one, uint field) {
    if (packed) {
        if (one) {
            return field;
        }
        uint a = off + (vi << (field & 31u));
        uint w = ctm_ld(b, a & 0xfffffffcu);
        return (w >> ((a << 3) & 24u)) & (field != 0u ? 0xffffu : 0xffu);
    }
    uint w = ctm_ld(b, vi * size + off);
    return size == 4u ? (w & 0xffu) : (size == 8u ? (w & 0xffffu) : w);
}

// Bone to matrix slot through the rank table: 16 bones a dword, their presence in the low half,
// the slots before them in the high half. A bone that is there gets its slot + 1, others 0; the
// bits above 12 pass through.
static inline uint ctm_remap(CtmBuf t, uint table, uint x) {
    uint word = ctm_ld(t, ((x >> 2) & 0x3fcu) + table);
    uint bit = 1u << (x & 15u);
    uint low = word & 0xffffu;
    uint r = x & 0xfffff000u;
    if ((low & bit) != 0u) {
        r |= (word >> 16) + popcount(low & (bit - 1u)) + 1u;
    }
    return r;
}

struct CtmMat {
    float4 r0;
    float4 r1;
    float4 r2;
};

// The matrix at a byte offset (the program's scalar loads) and matrix number `index` (its
// indexed loads).
static inline CtmMat ctm_mat_bytes(CtmBuf b, uint off) {
    CtmMat m;
    m.r0 = float4(ctm_ldf(b, off), ctm_ldf(b, off + 4u), ctm_ldf(b, off + 8u), ctm_ldf(b, off + 12u));
    m.r1 = float4(ctm_ldf(b, off + 16u), ctm_ldf(b, off + 20u), ctm_ldf(b, off + 24u), ctm_ldf(b, off + 28u));
    m.r2 = float4(ctm_ldf(b, off + 32u), ctm_ldf(b, off + 36u), ctm_ldf(b, off + 40u), ctm_ldf(b, off + 44u));
    return m;
}
static inline float4 ctm_row(CtmBuf b, uint index, uint off) {
    return as_type<float4>(uint4(ctm_ld_rec(b, index, 48u, off), ctm_ld_rec(b, index, 48u, off + 4u), ctm_ld_rec(b, index, 48u, off + 8u), ctm_ld_rec(b, index, 48u, off + 12u)));
}
static inline CtmMat ctm_mat_index(CtmBuf b, uint index) {
    CtmMat m;
    m.r0 = ctm_row(b, index, 0u);
    m.r1 = ctm_row(b, index, 16u);
    m.r2 = ctm_row(b, index, 32u);
    return m;
}

static inline float ctm_row_apply(float4 r, float3 p) { return fma(r.z, p.z, fma(r.y, p.y, ncs_mul_legacy(r.x, p.x))) + r.w; }
static inline float3 ctm_apply(CtmMat m, float3 p) { return float3(ctm_row_apply(m.r0, p), ctm_row_apply(m.r1, p), ctm_row_apply(m.r2, p)); }

// ---- the cull ----

// A dot product in the program's order: y first, then x and z fused onto it.
static inline float ctm_dot(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, ncs_mul_legacy(a.y, b.y))); }
// v_max_f32: a NaN loses to a number.
static inline float ctm_max(float a, float b) { return (a != a) ? b : ((b != b) ? a : ((a < b) ? b : a)); }
static inline float ctm_max0(float a) { return (a > 0.0f) ? a : 0.0f; }
static inline float3 ctm_fma3(float k, float3 a, float3 b) { return float3(fma(k, a.x, b.x), fma(k, a.y, b.y), fma(k, a.z, b.z)); }
// a * v - w, v scaled exactly once (fused), w a rounded product.
static inline float3 ctm_scale_sub(float a, float3 v, float3 w) { return float3(fma(a, v.x, -w.x), fma(a, v.y, -w.y), fma(a, v.z, -w.z)); }
static inline float3 ctm_mul3(float a, float3 v) { return float3(ncs_mul_legacy(a, v.x), ncs_mul_legacy(a, v.y), ncs_mul_legacy(a, v.z)); }

struct CtmCull {
    float4 ax0; // the box: three axes (xyz) and half extents (w); ax2.xyz is also the direction faced
    float4 ax1;
    float4 ax2;
    float3 centre;
    float3 sphere;
    float rr; // the sphere's radius, squared
    uint flags; // 1: the sphere, not the box; 2: either facing
    float least; // the least facing that passes
};

static inline bool ctm_cull(CtmCull c, float3 p0, float3 p1, float3 p2) {
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 n = float3(fma(e2.z, e1.y, -ncs_mul_legacy(e2.y, e1.z)), fma(e2.x, e1.z, -ncs_mul_legacy(e2.z, e1.x)), fma(e2.y, e1.x, -ncs_mul_legacy(e2.x, e1.y)));
    float nn = ctm_dot(n, n);
    float inv = 1.0f / sqrt(nn); // v_rsq_f32
    float f = ctm_dot(c.ax2.xyz, ctm_mul3(inv, n));
    if ((c.flags & 2u) != 0u) {
        f = fabs(f);
    }
    f = (f > 0.0f) ? ((f < 1.0f) ? f : 1.0f) : 0.0f; // (clamp: NaN gives 0)
    if (!(c.least < f)) {
        return false;
    }
    if ((c.flags & 1u) == 0u) {
        // The box against the sphere about the triangle's centroid through its farthest corner.
        float3 sum = (p1 + p0) + p2;
        float third = as_type<float>(0x3eaaaaabu);
        float3 o0 = ctm_fma3(-third, sum, p0);
        float3 o1 = ctm_fma3(-third, sum, p1);
        float3 o2 = ctm_fma3(-third, sum, p2);
        float d0 = ctm_dot(o0, o0);
        float d1 = ctm_dot(o1, o1);
        float d2 = ctm_dot(o2, o2);
        float3 g = ctm_fma3(third, sum, -c.centre);
        float m0 = ctm_max0(fabs(ctm_dot(c.ax0.xyz, g)) - c.ax0.w);
        float m1 = ctm_max0(fabs(ctm_dot(c.ax1.xyz, g)) - c.ax1.w);
        float m2 = ctm_max0(fabs(ctm_dot(c.ax2.xyz, g)) - c.ax2.w);
        float away = fma(m2, m2, fma(m0, m0, ncs_mul_legacy(m1, m1)));
        return away <= ctm_max(ctm_max(d0, d1), d2);
    }
    // The sphere against the triangle: seven separating tests (the plane, three corners, three
    // edges).
    float rr = c.rr;
    float3 a = p0 - c.sphere;
    float3 b = p1 - c.sphere;
    float3 cc = p2 - c.sphere;
    float d = ctm_dot(a, n);
    bool apart = ncs_mul_legacy(d, d) > ncs_mul_legacy(rr, nn);
    float aa = ctm_dot(a, a);
    float ab = ctm_dot(a, b);
    float ac = ctm_dot(a, cc);
    float bb = ctm_dot(b, b);
    float bc = ctm_dot(b, cc);
    float c2 = ctm_dot(cc, cc);
    apart = apart || ((rr < aa) && (ab > aa) && (ac > aa));
    apart = apart || ((rr < bb) && (ab > bb) && (bc > bb));
    apart = apart || ((rr < c2) && (ac > c2) && (bc > c2));
    float3 eab = e1;
    float3 ebc = p2 - p1;
    float3 eca = p0 - p2;
    float lab = ctm_dot(eab, eab);
    float lbc = ctm_dot(ebc, ebc);
    float lca = ctm_dot(eca, eca);
    float3 q1 = ctm_scale_sub(lab, a, ctm_mul3(ab - aa, eab));
    float3 q2 = ctm_scale_sub(lbc, b, ctm_mul3(bc - bb, ebc));
    float3 q3 = ctm_scale_sub(lca, cc, ctm_mul3(ac - c2, eca));
    float3 qc = ctm_scale_sub(lab, cc, q1);
    float3 qa = ctm_scale_sub(lbc, a, q2);
    float3 qb = ctm_scale_sub(lca, b, q3);
    apart = apart || ((ctm_dot(q1, q1) > ncs_mul_legacy(rr, ncs_mul_legacy(lab, lab))) && (0.0f < ctm_dot(q1, qc)));
    apart = apart || ((ctm_dot(q2, q2) > ncs_mul_legacy(rr, ncs_mul_legacy(lbc, lbc))) && (0.0f < ctm_dot(q2, qa)));
    apart = apart || ((ctm_dot(q3, q3) > ncs_mul_legacy(rr, ncs_mul_legacy(lca, lca))) && (0.0f < ctm_dot(q3, qb)));
    return !apart;
}

// A store to element `e` of the typed index view: 16 bits unsigned (what the program's own
// sizes say: 6 bytes a triangle, byte offset / 2), or 32 where the view is R32Uint. (A vertex
// index is a 16-bit value of the meshlet stream: nothing is cut off.)
static inline void ctm_store_index(device uchar *p, uint len, uint fmt, uint e, uint v) {
    if (fmt == 53u) {
        if (ulong(e) * 4ul + 4ul <= ulong(len)) {
            *reinterpret_cast<device uint *>(p + ulong(e) * 4ul) = v;
        }
    } else if (ulong(e) * 2ul + 2ul <= ulong(len)) {
        *reinterpret_cast<device ushort *>(p + ulong(e) * 2ul) = ushort(v);
    }
}

[[max_total_threads_per_threadgroup(1024)]]
kernel void cs_collect_triangles_meshlets(
    constant NativeArgs &args [[buffer(0)]],
    const device uchar *r0 [[buffer(1)]],   // used[0]: matrices, 3 rows of 4 floats (48 bytes each)
    const device uchar *r1 [[buffer(2)]],   // used[1]: the bone rank tables
    const device uchar *r2 [[buffer(3)]],   // used[2]: cull volumes (92 bytes each)
    const device uchar *r3 [[buffer(4)]],   // used[3]: the jobs (52 bytes each), one a group in z
    const device uchar *r4 [[buffer(5)]],   // used[4]: cull flags, the state words' stride, the least facing
    device uchar *r5 [[buffer(6)]],         // used[5]: the index heap as bytes: its allocator's word, block tags
    device uchar *r6 [[buffer(7)]],         // used[6]: per stretch of the heap, the lowest block end (atomic min)
    device uchar *r7 [[buffer(8)]],         // used[7]: per output slot, a state word
    device uchar *r8 [[buffer(9)]],         // used[8]: the index heap as typed elements: the indices collected
    device uchar *r9 [[buffer(10)]],        // used[9]: per output slot, a record of 20 bytes (count, 1, first, 0, 0)
    const device uchar *r10 [[buffer(11)]], // used[10]: the allocator's constants
    const device uchar *r11 [[buffer(12)]], // used[11]: root constants: which cull volume
    XH_HEAP_PARAM(NcsHeapP, heap) [[buffer(13)]], // the view heap: the jobs' meshlet and vertex streams
    uint lid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    XH_HEAP_LOCAL(NcsHeapP, heap)
    // The group's shared memory (the program's LDS: dwords 4.. are `mask`, 0..3 `head`).
    threadgroup atomic_uint mask[CTM_MASK_DWORDS]; // bit t: triangle t passed
    threadgroup atomic_uint head[4]; // 0: the highest passing triangle + 1; 2: how many passed; 3: where their indices go (bytes)

    uint job = gid.z * 52u;
    uint count = ncs_ld(r3, args.len[3], job);
    uint slot = ncs_ld(r3, args.len[3], job + 44u);
    uint tri0 = (gid.x << 10) + lid;
    CtmBuf mesh = ctm_heap(heap, args.len[12], ncs_ld(r3, args.len[3], job + 4u), r3);
    uint mesh0 = ctm_ld(mesh, 0u);
    uint tri_base = ((mesh0 << 4) & 0x1ffff0u) | 12u;
    uint vtx_base = tri_base + (ctm_ld(mesh, 4u) << 2);

    if (lid == 0u) {
        atomic_store_explicit(&head[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&head[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&head[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&head[3], CTM_NONE, memory_order_relaxed);
    }
    // (only the bits this job can set: the program clears all 8183 dwords)
    uint cleared = min(CTM_MASK_DWORDS, (count >> 5) + 1u);
    for (uint d = lid; d < cleared; d += 1024u) {
        atomic_store_explicit(&mask[d], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- which triangles pass ----
    uint highest = 0u; // (the highest passing triangle + 1)
    if (tri0 < count) {
        uint vertices_at = ncs_ld(r3, args.len[3], job + 8u);
        uint d3 = ncs_ld(r3, args.len[3], job + 12u);
        uint d4 = ncs_ld(r3, args.len[3], job + 16u);
        uint d5 = ncs_ld(r3, args.len[3], job + 20u);
        uint rank_table = ncs_ld(r3, args.len[3], job + 24u);
        uint rank_first = ncs_ld(r3, args.len[3], job + 28u);
        uint matrix_first = ncs_ld(r3, args.len[3], job + 32u);
        uint flags = ncs_ld(r3, args.len[3], job + 36u);
        uint own_matrix = ncs_ld(r3, args.len[3], job + 40u);
        uint only_bone = ncs_ld(r3, args.len[3], job + 48u);
        CtmBuf verts = ctm_heap(heap, args.len[12], vertices_at, r3);
        CtmBuf mats;
        mats.p = r0;
        mats.len = args.len[0];
        CtmBuf ranks;
        ranks.p = r1;
        ranks.len = args.len[1];

        uint pos_at = d3 >> 8, pos_size = d3 & 15u;
        uint hide_at = d4 >> 8, hide_size = d4 & 15u;
        uint bone_at = d5 >> 8, bone_size = d5 & 15u;
        bool hide_test = (flags & 2u) != 0u;
        bool quantized = (flags & 1u) != 0u;
        uint field = (mesh0 >> 17) & 0xfffu;
        bool bit29 = ((mesh0 >> 29) & 1u) != 0u;
        bool bit30 = ((mesh0 >> 30) & 1u) != 0u;
        bool packed = (flags & 4u) != 0u && bit30;

        CtmQuant quant;
        quant.bias = float3(ctm_ldf(verts, 0x60u), ctm_ldf(verts, 0x64u), ctm_ldf(verts, 0x68u));
        quant.order = ctm_ld(verts, 0x6cu);
        quant.scale = float3(ctm_ldf(verts, 0x70u), ctm_ldf(verts, 0x74u), ctm_ldf(verts, 0x78u));

        uint volume = ncs_ld(r11, args.len[11], 0u) * 92u;
        CtmCull cull;
        cull.ax0 = float4(ncs_ldf(r2, args.len[2], volume), ncs_ldf(r2, args.len[2], volume + 4u), ncs_ldf(r2, args.len[2], volume + 8u), ncs_ldf(r2, args.len[2], volume + 12u));
        cull.ax1 = float4(ncs_ldf(r2, args.len[2], volume + 16u), ncs_ldf(r2, args.len[2], volume + 20u), ncs_ldf(r2, args.len[2], volume + 24u), ncs_ldf(r2, args.len[2], volume + 28u));
        cull.ax2 = float4(ncs_ldf(r2, args.len[2], volume + 32u), ncs_ldf(r2, args.len[2], volume + 36u), ncs_ldf(r2, args.len[2], volume + 40u), ncs_ldf(r2, args.len[2], volume + 44u));
        cull.centre = float3(ncs_ldf(r2, args.len[2], volume + 48u), ncs_ldf(r2, args.len[2], volume + 52u), ncs_ldf(r2, args.len[2], volume + 56u));
        cull.sphere = float3(ncs_ldf(r2, args.len[2], volume + 64u), ncs_ldf(r2, args.len[2], volume + 68u), ncs_ldf(r2, args.len[2], volume + 72u));
        float radius = ncs_ldf(r2, args.len[2], volume + 76u);
        cull.rr = ncs_mul_legacy(radius, radius);
        cull.flags = ncs_ld(r4, args.len[4], 0u);
        cull.least = ncs_ldf(r4, args.len[4], 8u);

        // How the corners are placed: 0 as they are, 1 all by one matrix, 2 each by its bone's.
        uint placing = 2u;
        bool none = false;
        CtmMat one;
        one.r0 = float4(0.0f);
        one.r1 = float4(0.0f);
        one.r2 = float4(0.0f);
        if (d5 == 0u) {
            if (bit29 && bit30) {
                // One bone for the whole mesh. (The job's bone filter is put to the slot the
                // rank table gives here; with per-vertex bones it is put to the bones.)
                uint bone = field;
                if (rank_table != CTM_NONE) {
                    bone = ctm_remap(ranks, rank_table, field + rank_first);
                }
                none = only_bone != CTM_NONE && only_bone != bone;
                one = ctm_mat_bytes(mats, ((bone & 0xfffu) + matrix_first) * 48u);
                placing = 1u;
            } else if (own_matrix != CTM_NONE) {
                one = ctm_mat_bytes(mats, ((own_matrix & 0xfffu) + matrix_first) * 48u);
                placing = 1u;
            } else {
                placing = 0u;
            }
        }

        for (uint tri = tri0;;) {
            uint3 vi = ctm_triangle(mesh, tri_base, vtx_base, tri);
            bool pass = !none;
            if (pass && hide_test) {
                // (the top byte of the first corner's element in the job's second stream)
                pass = (ctm_ld(verts, vi.x * hide_size + hide_at) >> 24) == 0u;
            }
            if (pass) {
                float3 p0 = ctm_position(verts, vi.x * pos_size + pos_at, quantized, quant);
                float3 p1 = ctm_position(verts, vi.y * pos_size + pos_at, quantized, quant);
                float3 p2 = ctm_position(verts, vi.z * pos_size + pos_at, quantized, quant);
                if (placing == 1u) {
                    p0 = ctm_apply(one, p0);
                    p1 = ctm_apply(one, p1);
                    p2 = ctm_apply(one, p2);
                } else if (placing == 2u) {
                    uint b0 = ctm_bone(verts, vi.x, bone_at, bone_size, packed, bit29, field);
                    uint b1 = ctm_bone(verts, vi.y, bone_at, bone_size, packed, bit29, field);
                    uint b2 = ctm_bone(verts, vi.z, bone_at, bone_size, packed, bit29, field);
                    pass = only_bone == CTM_NONE || only_bone == b0 || only_bone == b1 || only_bone == b2;
                    if (pass) {
                        uint s0 = b0, s1 = b1, s2 = b2;
                        if (rank_table != CTM_NONE) {
                            s0 = ctm_remap(ranks, rank_table, rank_first + b0);
                            s1 = ctm_remap(ranks, rank_table, rank_first + b1);
                            s2 = ctm_remap(ranks, rank_table, rank_first + b2);
                        }
                        p0 = ctm_apply(ctm_mat_index(mats, matrix_first + (s0 & 0xfffu)), p0);
                        p1 = ctm_apply(ctm_mat_index(mats, matrix_first + (s1 & 0xfffu)), p1);
                        p2 = ctm_apply(ctm_mat_index(mats, matrix_first + (s2 & 0xfffu)), p2);
                    }
                }
                if (pass) {
                    pass = ctm_cull(cull, p0, p1, p2);
                }
            }
            if (pass) {
                uint d = tri >> 5;
                if (d < CTM_MASK_DWORDS) {
                    atomic_fetch_or_explicit(&mask[d], 1u << (tri & 31u), memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&head[2], 1u, memory_order_relaxed);
                highest = max(highest, tri + 1u);
            }
            uint next = tri + 1024u;
            if (count <= next || next < tri) {
                break;
            }
            tri = next;
        }
    }
    atomic_fetch_max_explicit(&head[0], highest, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- room for the indices: thread 0 takes it from the heap's allocator ----
    if (lid == 0u) {
        uint passed = min(atomic_load_explicit(&head[2], memory_order_relaxed), 0x3fee0u);
        atomic_store_explicit(&head[2], passed, memory_order_relaxed);
        if (passed != 0u) {
            uint page_mask = ncs_ld(r10, args.len[10], 0x08u);
            uint page_shift = ncs_ld(r10, args.len[10], 0x0cu) & 31u;
            uint pages_more = ncs_ld(r10, args.len[10], 0x10u);
            uint tag_bytes = ncs_ld(r10, args.len[10], 0x14u);
            uint stretch_first = ncs_ld(r10, args.len[10], 0x18u);
            uint word_at = ncs_ld(r10, args.len[10], 0x1cu);
            uint bytes = ((((page_mask + passed * 6u) & ~page_mask) + page_mask) & ~page_mask); // (6 bytes a triangle, to whole pages)
            uint pages = bytes >> page_shift;
            uint want = pages + pages_more;
            // The allocator's word: free pages (24 bits) under a count of changes (7 bits).
            uint left = 0u, change = 0u;
            bool got = false;
            for (;;) {
                uint was = ncs_ld(r5, args.len[5], word_at);
                left = was & 0x00ffffffu;
                if (left < want) {
                    break;
                }
                change = (was & 0x7f000000u) + 0x01000000u;
                uint now = (change & 0x7f000000u) | ((was - want) & 0x00ffffffu);
                if (ncs_atomic_cmpswap(r5, args.len[5], word_at, was, now) == was) {
                    got = true;
                    break;
                }
            }
            uint at = CTM_NONE;
            if (got) {
                uint taken = pages << page_shift;
                uint upper = ((word_at - tag_bytes) - ((left - want) << page_shift)) - tag_bytes;
                at = upper - taken;
                uint tag = (pages & 0x00ffffffu) | change | 0x80000000u;
                ncs_st(r5, args.len[5], upper, tag);
                ncs_st(r5, args.len[5], upper + 4u, 0xf0070000u);
                uint lower = at - tag_bytes;
                ncs_st(r5, args.len[5], lower, tag);
                ncs_st(r5, args.len[5], lower + 4u, slot * 20u + 8u);
            }
            if (at != CTM_NONE) {
                uint stretches = ncs_ld(r10, args.len[10], 0x24u);
                uint stretch = ncs_ld(r10, args.len[10], 0x28u);
                uint end = (pages << page_shift) + tag_bytes + at;
                uint x = end - stretch_first;
                // (the program divides by a reciprocal; this is its quotient, by 0 too)
                uint q = stretch != 0u ? x / stretch : (x != 0u ? x + 1u : 2u);
                if (q < stretches) {
                    ncs_atomic_umin(r6, args.len[6], q << 2, end);
                }
                atomic_store_explicit(&head[3], at, memory_order_relaxed);
            } else {
                atomic_store_explicit(&head[2], 0u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- the indices of the triangles that passed ----
    // The program: each wave of 64, each round of its loop, adds its count of passing lanes to a
    // counter in shared memory and its lanes take the places from there in lane order; which wave
    // gets to the counter first is not fixed. Here: the order of a group that runs its waves one
    // after another (wave, then round, then lane), each thread counting the bits before its own.
    uint top = atomic_load_explicit(&head[0], memory_order_relaxed) - 1u;
    uint at = atomic_load_explicit(&head[3], memory_order_relaxed);
    if (at != CTM_NONE && !(tri0 > top)) {
        uint wave = lid >> 6, lane = lid & 63u;
        uint dwords = min(CTM_MASK_DWORDS, (top >> 5) + 1u);
        uint before = 0u; // passing triangles of the waves below
        for (uint d = gid.x << 5; d < dwords; d += 32u) {
            for (uint j = 0u; j < 2u * wave && d + j < dwords; ++j) {
                before += popcount(atomic_load_explicit(&mask[d + j], memory_order_relaxed));
            }
        }
        uint first = at >> 1;
        for (uint tri = tri0;;) {
            // The wave's 64 triangles of this round are two dwords of the mask.
            uint d = (tri >> 5) & ~1u;
            uint c0 = d < dwords ? atomic_load_explicit(&mask[d], memory_order_relaxed) : 0u;
            uint c1 = d + 1u < dwords ? atomic_load_explicit(&mask[d + 1u], memory_order_relaxed) : 0u;
            bool mine;
            uint below;
            if (lane < 32u) {
                mine = ((c0 >> lane) & 1u) != 0u;
                below = popcount(c0 & ((1u << lane) - 1u));
            } else {
                mine = ((c1 >> (lane - 32u)) & 1u) != 0u;
                below = popcount(c0) + popcount(c1 & ((1u << (lane - 32u)) - 1u));
            }
            if (mine) {
                uint e = (before + below) * 3u + first;
                uint3 vi = ctm_triangle(mesh, tri_base, vtx_base, tri);
                ctm_store_index(r8, args.len[8], args.fmt[8], e, vi.x);
                ctm_store_index(r8, args.len[8], args.fmt[8], e + 1u, vi.y);
                ctm_store_index(r8, args.len[8], args.fmt[8], e + 2u, vi.z);
            }
            before += popcount(c0) + popcount(c1);
            uint next = tri + 1024u;
            if (next > top || next < tri) {
                break;
            }
            tri = next;
        }
    }

    // ---- the job's output records ----
    if (lid == 0u) {
        uint indices = atomic_load_explicit(&head[2], memory_order_relaxed) * 3u;
        uint record = slot * 20u;
        ncs_st(r9, args.len[9], record, indices);
        ncs_st(r9, args.len[9], record + 4u, 1u);
        ncs_st(r9, args.len[9], record + 8u, atomic_load_explicit(&head[3], memory_order_relaxed) >> 1);
        ncs_st(r9, args.len[9], record + 12u, 0u);
        ncs_st(r9, args.len[9], record + 16u, 0u);
        uint state = ncs_ld(r4, args.len[4], 4u) * slot;
        uint was = ncs_ld(r7, args.len[7], state);
        ncs_st(r7, args.len[7], state, (indices & 0x0fffffffu) | (was & 0x70000000u) | 0x80000000u);
    }
}
