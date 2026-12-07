// CS_BuildProjDecalTrailProjectionBoxInstances (listing 3b02415f67c6b0d8, group of 512), by hand.
//
// One group per decal batch (the group's index is the batch). The group picks the live trails of
// its batch out of the 1024 trail records, sorts them by their key, reserves one instance per
// trail node in the instance buffer (one atomic add of the batch's node total), and writes for
// every node a 64-byte projection-box instance: the node's and the next node's position and
// packed frame on the (skinned) mesh triangle the node is attached to.
//
// The console does the pick with its 64-lane waves (a count of the wave added to a counter in the
// group's shared memory, each lane taking base + its rank); here the group's shared arrays and
// barriers do it, in the order "wave by wave, records 0..511 of a wave before its 512..1023",
// which is one of the orders the console can produce. The sort that follows is the console's own
// network, pass for pass, so the order after it is the console's wherever the keys differ.
//
// Notes: analysis/decoded/wave64/decal_trail_boxes.md.

// One slot of the host's copy of the title's view heap, as `rt_common.metal` has it (HeapEntry):
// the mesh buffers are picked by heap index (r1 dwords 56 and 60), not through the `used` list.
// OPEN in the contract: this kernel takes the heap at [[buffer(10)]] and its length in bytes
// (24 a slot) in args.len[9].
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(NcsHeapP, NcsHeapEntry, const device uchar *, buffer, texture2d<float>, texture, metadata)
#else
struct NcsHeapEntry {
    const device uchar *buffer;
    texture2d<float> texture;
    ulong metadata; // low half: the buffer view's length in bytes
};
typedef const device NcsHeapEntry *NcsHeapP;
#endif
struct DtbHeap {
    NcsHeapP e;
    uint count;
};

// A dword of the buffer view in heap slot `slot` at byte `off`: 0 past the heap, past the view,
// or where the slot holds no buffer.
static inline uint dtb_hld(DtbHeap h, uint slot, uint off) {
    if (slot >= h.count) return 0u;
    const device uchar *p = h.e[slot].buffer;
    if (p == nullptr) return 0u;
    return ncs_ld(p, uint(h.e[slot].metadata & 0xfffffffful), off);
}
static inline float dtb_hldf(DtbHeap h, uint slot, uint off) { return as_type<float>(dtb_hld(h, slot, off)); }

// Record `index`, byte `off` of a view with records of `stride` bytes (checked, no 32-bit wrap).
static inline uint dtb_rec(const device uchar *p, uint len, uint stride, uint index, uint off) {
    ulong at = ulong(index) * ulong(stride) + ulong(off);
    return (at + 4ul <= ulong(len)) ? ncs_ld(p, len, uint(at)) : 0u;
}
static inline float dtb_recf(const device uchar *p, uint len, uint stride, uint index, uint off) {
    return as_type<float>(dtb_rec(p, len, stride, index, off));
}
static inline void dtb_rec_st(device uchar *p, uint len, uint stride, uint index, uint off, uint v) {
    ulong at = ulong(index) * ulong(stride) + ulong(off);
    if (at + 4ul <= ulong(len)) ncs_st(p, len, uint(at), v);
}

static inline float dtb_sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); } // the `clamp` output modifier
// v_cvt_u32_f32: toward zero, saturating, 0 for no number.
static inline uint dtb_f2u(float x) { return (x > 0.0f) ? ((x >= 4294967296.0f) ? 0xffffffffu : uint(x)) : 0u; }
static inline float3 dtb_leg3(float3 a, float s) {
    return float3(ncs_mul_legacy(a.x, s), ncs_mul_legacy(a.y, s), ncs_mul_legacy(a.z, s));
}
// 10:10:10 unsigned, each field to [-1, 1] (0x3b002008 = 2/1023).
static inline float3 dtb_unpack10(uint w) {
    const float k = as_type<float>(0x3b002008u);
    return float3(fma(k, float(w & 0x3ffu), -1.0f), fma(k, float((w >> 10) & 0x3ffu), -1.0f), fma(k, float((w >> 20) & 0x3ffu), -1.0f));
}
// A unit vector's component to 10 bits: saturate(v * 0.5 + 0.5) * 1023, truncated.
static inline uint dtb_q10(float v) { return dtb_f2u(ncs_mul_legacy(1023.0f, dtb_sat(fma(v, 0.5f, 0.5f)))); }
static inline uint dtb_pack10(float3 v) { return dtb_q10(v.x) + (dtb_q10(v.y) << 10) + (dtb_q10(v.z) << 20); }

// The mesh a node is attached to: r1's record (120 bytes), with the mesh header's skinning bits.
struct DtbMesh {
    uint flags;       // dw0: bit 0 quantised positions, bit 1 octahedral normals, bits 2|3 "has header"
    uint bone_base;   // dw20: first bone matrix in r0 (0xffffffff: no mesh)
    uint slot_hdr;    // dw56: heap slot whose first dword is the header
    uint slot_vb;     // dw60: heap slot of the vertex data
    uint pos_off, pos_stride; // dw64, dw68
    uint nrm_off, nrm_stride; // dw72, dw76
    uint w0_off, w0_stride;   // dw88, dw92: weights 0..3 (a byte each)
    uint w1_off, w1_stride;   // dw96, dw100: weights 4..7
    uint i0_off, i0_stride;   // dw104, dw108: bone indices 0..3
    uint i1_off, i1_stride;   // dw112, dw116: bone indices 4..7
    uint rigid;       // header bit 30: one bone a vertex, weight 1
    uint rigid_const; // header bit 29: that bone is the header's field for every vertex
    uint rigid_field; // header bits 17..28: the bone, or log2 of the per-vertex index's bytes
};

// A skinned vertex: position, normal (not unit), the 3x3 of its blended bone matrix by rows.
struct DtbVert {
    float3 p, n, a0, a1, a2;
};

// Four bone indices at byte `at` of the vertex data: bytes, words or dwords by the stream's stride.
static inline uint4 dtb_indices(DtbHeap h, uint vb, uint stride, uint at) {
    if (stride == 4u) {
        uint w = dtb_hld(h, vb, at);
        return uint4(w & 0xffu, (w >> 8) & 0xffu, (w >> 16) & 0xffu, w >> 24);
    }
    if (stride == 8u) {
        uint a = dtb_hld(h, vb, at), b = dtb_hld(h, vb, at + 4u);
        return uint4(a & 0xffffu, a >> 16, b & 0xffffu, b >> 16);
    }
    return uint4(dtb_hld(h, vb, at), dtb_hld(h, vb, at + 4u), dtb_hld(h, vb, at + 8u), dtb_hld(h, vb, at + 12u));
}
// Four weights, a byte each over 255 (0x3b808081).
static inline float4 dtb_weights(uint w) {
    const float k = as_type<float>(0x3b808081u);
    return float4(ncs_mul_legacy(k, float(w & 0xffu)), ncs_mul_legacy(k, float((w >> 8) & 0xffu)),
                  ncs_mul_legacy(k, float((w >> 16) & 0xffu)), ncs_mul_legacy(k, float(w >> 24)));
}

// Listing 0x7f4..0x1550 (and its five repeats): vertex `vtx` of mesh `m`, skinned.
static DtbVert dtb_vertex(DtbHeap h, const device uchar *r0, uint n0, DtbMesh m, uint vtx) {
    const uint vb = m.slot_vb;

    // Position: three floats, or 24:24:16 bits scaled and offset by the vertex data's own header.
    uint po = m.pos_stride * vtx + m.pos_off;
    float3 p;
    if ((m.flags & 1u) == 0u) {
        p = float3(dtb_hldf(h, vb, po), dtb_hldf(h, vb, po + 4u), dtb_hldf(h, vb, po + 8u));
    } else {
        float o0 = dtb_hldf(h, vb, 96u), o1 = dtb_hldf(h, vb, 100u), o2 = dtb_hldf(h, vb, 104u);
        uint mode = dtb_hld(h, vb, 108u);
        float s0 = dtb_hldf(h, vb, 112u), s1 = dtb_hldf(h, vb, 116u), s2 = dtb_hldf(h, vb, 120u);
        uint lo = dtb_hld(h, vb, po), hi = dtb_hld(h, vb, po + 4u);
        float f0 = float(lo >> 8);                               // bits 8..31
        float f2 = float(hi >> 16);                              // bits 48..63
        float f1 = float((lo & 0xffu) | ((hi & 0xffffu) << 8));  // bits 0..7 and 32..47 (v_perm_b32 0x0c060500)
        float q0 = fma(f0, s0, o0);
        float q2 = fma(f2, s2, o2);
        float q1 = fma(f1, s1, o1);
        // Which axis got the 16-bit field.
        p = (mode == 0u) ? float3(q2, q1, q0) : ((mode == 1u) ? float3(q1, q2, q0) : float3(q0, q1, q2));
    }

    // Normal: 10:10:10, or octahedral in 10:10 (bit 31 set) or 8:8 bits.
    uint nw = dtb_hld(h, vb, m.nrm_stride * vtx + m.nrm_off);
    float3 n;
    if ((m.flags & 2u) == 0u) {
        n = dtb_unpack10(nw);
    } else {
        float a, b;
        if (int(nw) < 0) {
            const float k = as_type<float>(0x3b002008u);
            a = fma(k, float(nw & 0x3ffu), -1.0f);
            b = fma(k, float((nw >> 10) & 0x3ffu), -1.0f);
        } else {
            const float k = as_type<float>(0x3c008081u); // 2/255
            a = fma(k, float(nw & 0xffu), -1.0f);
            b = fma(k, float((nw >> 8) & 0xffu), -1.0f);
        }
        float z = 1.0f - fabs(a);
        z = z - fabs(b);
        float t = dtb_sat(-z);
        float b2 = ((0.0f <= b) ? -t : t) + b;
        float a2 = ((0.0f <= a) ? -t : t) + a;
        float l = ncs_mul_legacy(b2, b2);
        l = fma(a2, a2, l);
        l = fma(z, z, l);
        float r = rsqrt(l);
        n = float3(ncs_mul_legacy(a2, r), ncs_mul_legacy(b2, r), ncs_mul_legacy(r, z));
    }

    // Bones and weights.
    uint idx[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float w[8] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    if (m.rigid != 0u) {
        uint bone = m.rigid_field;
        if (m.rigid_const == 0u) {
            uint a = (vtx << (m.rigid_field & 31u)) + m.i0_off;
            uint word = dtb_hld(h, vb, a & ~3u);
            bone = (word >> ((a << 3) & 24u)) & ((m.rigid_field != 0u) ? 0xffffu : 0xffu);
        }
        idx[0] = bone;
        // (The listing also fetches a second index from the i1 stream here; its weight chain
        // stops at weight 1 == 0 before using it.)
    } else {
        uint4 ia = dtb_indices(h, vb, m.i0_stride, m.i0_stride * vtx + m.i0_off);
        uint4 ib = dtb_indices(h, vb, m.i1_stride, m.i1_stride * vtx + m.i1_off);
        float4 wa = dtb_weights(dtb_hld(h, vb, m.w0_stride * vtx + m.w0_off));
        float4 wb = dtb_weights(dtb_hld(h, vb, m.w1_stride * vtx + m.w1_off));
        idx[0] = ia.x; idx[1] = ia.y; idx[2] = ia.z; idx[3] = ia.w;
        idx[4] = ib.x; idx[5] = ib.y; idx[6] = ib.z; idx[7] = ib.w;
        w[0] = wa.x; w[1] = wa.y; w[2] = wa.z; w[3] = wa.w;
        w[4] = wb.x; w[5] = wb.y; w[6] = wb.z; w[7] = wb.w;
    }

    // The blended 3x4 (rows of r0's 48-byte records): bone 0 always, each next one only while
    // the weights so far were all non-zero.
    float mm[12];
    {
        uint b = (idx[0] & 0xfffu) + m.bone_base;
        for (uint k = 0u; k < 12u; ++k) mm[k] = ncs_mul_legacy(dtb_recf(r0, n0, 48u, b, 4u * k), w[0]);
    }
    for (uint j = 1u; j < 8u; ++j) {
        if (!(w[j] < 0.0f || w[j] > 0.0f)) break; // v_cmpx_lg_f32 0, w
        uint b = (idx[j] & 0xfffu) + m.bone_base;
        for (uint k = 0u; k < 12u; ++k) mm[k] = fma(dtb_recf(r0, n0, 48u, b, 4u * k), w[j], mm[k]);
    }

    DtbVert v;
    v.a0 = float3(mm[0], mm[1], mm[2]);
    v.a1 = float3(mm[4], mm[5], mm[6]);
    v.a2 = float3(mm[8], mm[9], mm[10]);
    float x = ncs_mul_legacy(mm[0], p.x); x = fma(mm[1], p.y, x); x = fma(mm[2], p.z, x);
    float y = ncs_mul_legacy(mm[4], p.x); y = fma(mm[5], p.y, y); y = fma(mm[6], p.z, y);
    float z = ncs_mul_legacy(mm[8], p.x); z = fma(mm[9], p.y, z); z = fma(mm[10], p.z, z);
    v.p = float3(x + mm[3], y + mm[7], z + mm[11]);
    float nx = ncs_mul_legacy(mm[0], n.x); nx = fma(mm[1], n.y, nx); nx = fma(mm[2], n.z, nx);
    float ny = ncs_mul_legacy(mm[4], n.x); ny = fma(mm[5], n.y, ny); ny = fma(mm[6], n.z, ny);
    float nz = ncs_mul_legacy(mm[8], n.x); nz = fma(mm[9], n.y, nz); nz = fma(mm[10], n.z, nz);
    v.n = float3(nx, ny, nz);
    return v;
}

// A node on its triangle: position, unit normal and the 3x3, each blended over the three skinned
// vertices by the node's barycentric weights (all zero for a node without a mesh).
struct DtbNode {
    float3 p, n, a0, a1, a2;
};
static inline float3 dtb_blend(float3 q0, float3 q1, float3 q2, float3 b) {
    float3 r = dtb_leg3(q0, b.x);
    r = fma(q1, float3(b.y), r);
    return fma(q2, float3(b.z), r);
}
// Listing 0x7f4..0x3044 (node) and 0x3270..0x5aa4 (next node). d4/d8: the node's dwords 4 and 8.
static DtbNode dtb_node(DtbHeap h, const device uchar *r0, uint n0, DtbMesh m, uint d4, uint d8, float3 bary) {
    DtbVert v0 = dtb_vertex(h, r0, n0, m, d4 >> 16);
    DtbVert v1 = dtb_vertex(h, r0, n0, m, d8 & 0xffffu);
    DtbVert v2 = dtb_vertex(h, r0, n0, m, d8 >> 16);
    DtbNode o;
    o.p = dtb_blend(v0.p, v1.p, v2.p, bary);
    o.a0 = dtb_blend(v0.a0, v1.a0, v2.a0, bary);
    o.a1 = dtb_blend(v0.a1, v1.a1, v2.a1, bary);
    o.a2 = dtb_blend(v0.a2, v1.a2, v2.a2, bary);
    float3 n = dtb_blend(v0.n, v1.n, v2.n, bary);
    float l = ncs_mul_legacy(n.y, n.y);
    l = fma(n.x, n.x, l);
    l = fma(n.z, n.z, l);
    float r = rsqrt(l);
    o.n = float3(ncs_mul_legacy(r, n.x), ncs_mul_legacy(r, n.y), ncs_mul_legacy(n.z, r));
    return o;
}

// The node's frame, packed 10:10:10 each: the normal, the trail direction made square to it
// (t2 = (n x t) x n) and the side vector c = n x t. `dir` is the node's packed direction (dw24),
// taken through the node's 3x3 first. Listing 0x3050..0x322c and 0x5ab0..0x5c28.
struct DtbFrame {
    uint n, t2, c;
};
static DtbFrame dtb_frame(DtbNode nd, uint dir) {
    float3 d = dtb_unpack10(dir);
    float tx = ncs_mul_legacy(nd.a0.x, d.x); tx = fma(nd.a0.y, d.y, tx); tx = fma(nd.a0.z, d.z, tx);
    float ty = ncs_mul_legacy(nd.a1.x, d.x); ty = fma(nd.a1.y, d.y, ty); ty = fma(nd.a1.z, d.z, ty);
    float tz = ncs_mul_legacy(nd.a2.x, d.x); tz = fma(nd.a2.y, d.y, tz); tz = fma(nd.a2.z, d.z, tz);
    float l = ncs_mul_legacy(ty, ty);
    l = fma(tx, tx, l);
    l = fma(tz, tz, l);
    float r = rsqrt(l);
    ty = ncs_mul_legacy(r, ty);
    tz = ncs_mul_legacy(r, tz);
    tx = ncs_mul_legacy(r, tx);
    float3 n = nd.n;
    float k0 = ncs_mul_legacy(ty, n.z), k1 = ncs_mul_legacy(tz, n.x), k2 = ncs_mul_legacy(tx, n.y);
    float cx = fma(tz, n.y, -k0);
    float cy = fma(tx, n.z, -k1);
    float cz = fma(ty, n.x, -k2);
    float j0 = ncs_mul_legacy(cx, n.z), j1 = ncs_mul_legacy(cy, n.x), j2 = ncs_mul_legacy(cz, n.y);
    float uy = fma(cz, n.x, -j0);
    float uz = fma(cx, n.y, -j1);
    float ux = fma(cy, n.z, -j2);
    DtbFrame f;
    f.n = dtb_pack10(n);
    f.t2 = dtb_pack10(float3(ux, uy, uz));
    f.c = dtb_pack10(float3(cx, cy, cz));
    return f;
}

// One compare-exchange of the sort: entries lo < hi of the five shared arrays change places when
// key[hi] < key[lo]. (Each pass gives every thread a pair of its own.)
static inline void dtb_cmpxchg(threadgroup uint *key, threadgroup uint *ta, threadgroup uint *tb, threadgroup uint *tc,
                               threadgroup uint *td, uint lo, uint hi) {
    uint kh = key[hi], kl = key[lo];
    if (kh < kl) {
        uint a = ta[lo], b = tb[lo], c = tc[lo], d = td[lo];
        key[hi] = kl;
        key[lo] = kh;
        ta[lo] = ta[hi]; tb[lo] = tb[hi]; tc[lo] = tc[hi]; td[lo] = td[hi];
        ta[hi] = a; tb[hi] = b; tc[hi] = c; td[hi] = d;
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void cs_decal_trail_boxes(
    constant NativeArgs &args [[buffer(0)]],
    const device uchar *r0 [[buffer(1)]],  // used[0]: bone matrices, 48 bytes (3 rows of 4 floats)
    const device uchar *r1 [[buffer(2)]],  // used[1]: mesh attachment records, 120 bytes
    const device uchar *r2 [[buffer(3)]],  // used[2]: 16-byte records, float at +8: a width scale
    const device uchar *r3 [[buffer(4)]],  // used[3]: trail type records, 284 bytes, floats at +20 and +24
    device uchar *r4 [[buffer(5)]],        // used[4]: batch records, 1472 bytes (reads +172, writes +180)
    device uchar *r5 [[buffer(6)]],        // used[5]: instances, 64 bytes; byte 12 is the allocation counter
    const device uchar *r6 [[buffer(7)]],  // used[6]: trail records, 200 bytes (a UAV the program only reads)
    const device uchar *r7 [[buffer(8)]],  // used[7]: trail nodes, 32 bytes (a UAV the program only reads)
    device uchar *r8 [[buffer(9)]],        // used[8]: raw; 20 bytes a batch, +4 receives the instance count
    XH_HEAP_PARAM(NcsHeapP, heap_e) [[buffer(10)]], // the view heap (not in `used`): see the top of the file
    uint lid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    XH_HEAP_LOCAL(NcsHeapP, heap_e)
    // The group's shared memory (the console's LDS: keys at 0, A/B/C/D at 0x1008.., counters).
    threadgroup uint t_key[1024]; // trail's sort key (r6 +4); 0xffffffff where no trail
    threadgroup uint t_a[1024];   // r6 +8: trail type (r3's record, and the instance's tag)
    threadgroup uint t_b[1024];   // r6 +20: node count
    threadgroup uint t_c[1024];   // r6 +16 >> 5: first node (r7's record)
    threadgroup uint t_d[1024];   // the trail's record index in r6
    threadgroup uchar t_acc[512]; // bit 0: this thread's record `lid` is picked, bit 1: `lid + 512`
    threadgroup uint t_wave[16];  // per console wave: picked among records < 512, among records >= 512
    threadgroup uint t_base;      // the batch's first instance (LDS 0x5008)

    const uint group = gid.x;
    const uint wave = lid >> 6;
    DtbHeap heap;
    heap.e = heap_e;
    heap.count = args.len[9] / 24u;

    // ---- 0x34..0x200: the live trails of this batch among records lid and lid + 512.
    uint acc = 0u;
    uint key2[2], a2[2], b2[2], c2[2];
    for (uint k = 0u; k < 2u; ++k) {
        uint t = lid + 512u * k;
        uint f = dtb_rec(r6, args.len[6], 200u, t, 0u);
        uint g = dtb_rec(r6, args.len[6], 200u, t, 24u);
        key2[k] = dtb_rec(r6, args.len[6], 200u, t, 4u);
        a2[k] = dtb_rec(r6, args.len[6], 200u, t, 8u);
        c2[k] = dtb_rec(r6, args.len[6], 200u, t, 16u) >> 5;
        b2[k] = dtb_rec(r6, args.len[6], 200u, t, 20u);
        if ((f & 1u) == 1u && (g & 0xffffu) == group) acc |= 1u << k;
        t_key[t] = 0xffffffffu;
        t_a[t] = 0u; t_b[t] = 0u; t_c[t] = 0u; t_d[t] = 0u; // (the console leaves these unset)
    }
    t_acc[lid] = uchar(acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The count of each console wave (s_bcnt1_i32_b64 of the picked lanes), per pass of the loop.
    if ((lid & 63u) == 0u) {
        uint n0 = 0u, n1 = 0u;
        for (uint l = 0u; l < 64u; ++l) {
            uint x = t_acc[lid + l];
            n0 += x & 1u;
            n1 += x >> 1;
        }
        t_wave[2u * wave] = n0;
        t_wave[2u * wave + 1u] = n1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each picked record goes to (the counter before its wave's add) + (picked lanes below it:
    // v_mbcnt). The waves' adds are taken in wave order, a wave's first pass before its second.
    {
        uint base = 0u;
        for (uint w = 0u; w < wave; ++w) base += t_wave[2u * w] + t_wave[2u * w + 1u];
        uint below0 = 0u, below1 = 0u;
        for (uint l = wave << 6; l < lid; ++l) {
            uint x = t_acc[l];
            below0 += x & 1u;
            below1 += x >> 1;
        }
        uint at[2];
        at[0] = base + below0;
        at[1] = base + t_wave[2u * wave] + below1;
        for (uint k = 0u; k < 2u; ++k) {
            if ((acc >> k) & 1u) {
                t_key[at[k]] = key2[k];
                t_a[at[k]] = a2[k];
                t_b[at[k]] = b2[k];
                t_c[at[k]] = c2[k];
                t_d[at[k]] = lid + 512u * k;
            }
        }
    }
    // Trails picked (the console's counter, LDS 0x1004, once every wave has added to it).
    uint n = 0u;
    for (uint w = 0u; w < 16u; ++w) n += t_wave[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 0x224..0x2fc, thread 0: the batch's node total (the waves' sums of the picked counts,
    // LDS 0x1000) reserves the instances; the batch record and the batch's 20-byte record get it.
    if (lid == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < n; ++i) total += t_b[i];
        uint first = ncs_atomic_add(r5, args.len[5], 12u, total);
        dtb_rec_st(r4, args.len[4], 1472u, group, 180u, first);
        ncs_st(r8, args.len[8], group * 20u + 4u, total);
        t_base = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 0x300..0x584: the console's sorting network over the next power of two of n, a barrier
    // after each pass. n is the same for every thread, so every thread meets the same barriers.
    uint n2 = 0u;
    if (n >= 2u) n2 = ((n & (n - 1u)) == 0u) ? n : (1u << ((32u - clz(n)) & 31u));
    const bool sorter = lid < (n2 >> 1);
    for (uint blk = 2u; blk <= n2 && blk != 0u; blk <<= 1) {
        if (sorter) { // 0x360: the block's mirror pairs
            uint first = (lid << 1) & ~(blk - 1u);
            uint k = lid & ((blk >> 1) - 1u);
            dtb_cmpxchg(t_key, t_a, t_b, t_c, t_d, first + k, first + (blk - 1u) - k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = blk; s >= 4u; s >>= 1) { // 0x470: halves of the block, down to neighbours
            if (sorter) {
                uint dist = s >> 2;
                uint lo = ((lid << 1) & ~((s >> 1) - 1u)) + (lid & (dist - 1u));
                dtb_cmpxchg(t_key, t_a, t_b, t_c, t_d, lo, lo + dist);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 0x588..0x5cb8: the trails in sorted order; thread lid does nodes lid, lid + 512, ...
    // of each. A trail's instances follow the previous trail's.
    if (n == 0u) return;
    uint base = t_base;
    const uint mesh_base = dtb_rec(r4, args.len[4], 1472u, group, 172u);
    for (uint e = 0u; e < n; ++e) {
        const uint first_node = t_c[e], trail = t_d[e], type = t_a[e], count = t_b[e];
        if (lid < count) {
            // Half the trail's width: (r3.f20 + (1 - r6.f168) * r3.f24) / 2.
            float fade = 1.0f - dtb_recf(r6, args.len[6], 200u, trail, 168u);
            float w0 = ncs_ldf(r3, args.len[3], type * 284u + 20u);
            float w1 = ncs_ldf(r3, args.len[3], type * 284u + 24u);
            float half_width = fma(fade, w1, w0) * 0.5f;
            const uint tag = (type << 16) | trail;

            for (uint i = lid; i < count;) {
                // The node, and the one it joins to: the next, unless that one starts a new strip
                // (bit 16 of its first dword) or there is none.
                uint na = i + first_node;
                uint a4 = dtb_rec(r7, args.len[7], 32u, na, 4u);
                uint a8 = dtb_rec(r7, args.len[7], 32u, na, 8u);
                float3 abary = float3(dtb_recf(r7, args.len[7], 32u, na, 12u), dtb_recf(r7, args.len[7], 32u, na, 16u),
                                      dtb_recf(r7, args.len[7], 32u, na, 20u));
                uint adir = dtb_rec(r7, args.len[7], 32u, na, 24u);
                uint a28 = dtb_rec(r7, args.len[7], 32u, na, 28u);
                uint j = i;
                if (i + 1u <= count) {
                    uint f = dtb_rec(r7, args.len[7], 32u, i + 1u + first_node, 0u);
                    j = (((f >> 16) & 1u) == 1u) ? i : (i + 1u);
                }
                uint nb = j + first_node;

                // The mesh the node sits on.
                uint mr = mesh_base + (a4 & 0xffffu);
                DtbMesh m;
                m.flags = dtb_rec(r1, args.len[1], 120u, mr, 0u);
                m.bone_base = dtb_rec(r1, args.len[1], 120u, mr, 20u);
                m.slot_hdr = dtb_rec(r1, args.len[1], 120u, mr, 56u) & 0x07ffffffu; // (index << 5 is the heap's byte)
                m.slot_vb = dtb_rec(r1, args.len[1], 120u, mr, 60u) & 0x07ffffffu;
                m.pos_off = dtb_rec(r1, args.len[1], 120u, mr, 64u);
                m.pos_stride = dtb_rec(r1, args.len[1], 120u, mr, 68u);
                m.nrm_off = dtb_rec(r1, args.len[1], 120u, mr, 72u);
                m.nrm_stride = dtb_rec(r1, args.len[1], 120u, mr, 76u);
                m.w0_off = dtb_rec(r1, args.len[1], 120u, mr, 88u);
                m.w0_stride = dtb_rec(r1, args.len[1], 120u, mr, 92u);
                m.w1_off = dtb_rec(r1, args.len[1], 120u, mr, 96u);
                m.w1_stride = dtb_rec(r1, args.len[1], 120u, mr, 100u);
                m.i0_off = dtb_rec(r1, args.len[1], 120u, mr, 104u);
                m.i0_stride = dtb_rec(r1, args.len[1], 120u, mr, 108u);
                m.i1_off = dtb_rec(r1, args.len[1], 120u, mr, 112u);
                m.i1_stride = dtb_rec(r1, args.len[1], 120u, mr, 116u);
                m.rigid = 0u;
                m.rigid_const = 0u;
                m.rigid_field = 0u;
                float scale = dtb_recf(r2, args.len[2], 16u, dtb_rec(r1, args.len[1], 120u, mr, 8u), 8u);

                DtbNode A, B;
                A.p = float3(0.0f); A.n = float3(0.0f); A.a0 = float3(0.0f); A.a1 = float3(0.0f); A.a2 = float3(0.0f);
                B = A;
                if (m.bone_base != 0xffffffffu) {
                    if ((m.flags & 12u) == 12u) {
                        uint hw = dtb_hld(heap, m.slot_hdr, 0u);
                        m.rigid = (hw >> 30) & 1u;
                        m.rigid_const = (hw >> 29) & 1u;
                        m.rigid_field = (hw >> 17) & 0xfffu;
                    }
                    A = dtb_node(heap, r0, args.len[0], m, a4, a8, abary);
                    uint b4 = dtb_rec(r7, args.len[7], 32u, nb, 4u);
                    uint b8 = dtb_rec(r7, args.len[7], 32u, nb, 8u);
                    float3 bbary = float3(dtb_recf(r7, args.len[7], 32u, nb, 12u), dtb_recf(r7, args.len[7], 32u, nb, 16u),
                                          dtb_recf(r7, args.len[7], 32u, nb, 20u));
                    B = dtb_node(heap, r0, args.len[0], m, b4, b8, bbary);
                }
                DtbFrame fa = dtb_frame(A, adir);
                DtbFrame fb = dtb_frame(B, dtb_rec(r7, args.len[7], 32u, nb, 24u));

                // The instance (0x5c00..0x5c7c).
                uint o = base + i;
                dtb_rec_st(r5, args.len[5], 64u, o, 0u, as_type<uint>(A.p.x));
                dtb_rec_st(r5, args.len[5], 64u, o, 4u, as_type<uint>(A.p.y));
                dtb_rec_st(r5, args.len[5], 64u, o, 8u, as_type<uint>(A.p.z));
                dtb_rec_st(r5, args.len[5], 64u, o, 12u, fa.n);
                dtb_rec_st(r5, args.len[5], 64u, o, 16u, fa.t2);
                dtb_rec_st(r5, args.len[5], 64u, o, 20u, a28);
                dtb_rec_st(r5, args.len[5], 64u, o, 24u, as_type<uint>(B.p.x));
                dtb_rec_st(r5, args.len[5], 64u, o, 28u, as_type<uint>(B.p.y));
                dtb_rec_st(r5, args.len[5], 64u, o, 32u, as_type<uint>(B.p.z));
                dtb_rec_st(r5, args.len[5], 64u, o, 36u, fb.n);
                dtb_rec_st(r5, args.len[5], 64u, o, 40u, fb.t2);
                dtb_rec_st(r5, args.len[5], 64u, o, 44u, dtb_rec(r7, args.len[7], 32u, nb, 28u));
                dtb_rec_st(r5, args.len[5], 64u, o, 48u, as_type<uint>(ncs_mul_legacy(half_width, scale)));
                dtb_rec_st(r5, args.len[5], 64u, o, 52u, fa.c);
                dtb_rec_st(r5, args.len[5], 64u, o, 56u, (a4 << 16) | group);
                dtb_rec_st(r5, args.len[5], 64u, o, 60u, tag);

                uint next = i + 512u;
                if (next < i) break; // (a count within 512 of 2^32 would not end on the console)
                i = next;
            }
        }
        base += count;
    }
}
