// CS_CollectTriangles (title program 6832a9da15c2e584, group of 1024), written by hand for Metal.
// (no #include: common.metal comes first)
//
// One group works on one mesh record (group z of the dispatch): every triangle of the mesh is
// brought to world space, tested against one view record (facing, then an oriented box or a
// sphere), the ones that pass are counted and marked in a bit mask in the group's shared memory;
// thread 0 then takes room for count * 3 16-bit indices from a shared allocator, and all threads
// copy the indices of the marked triangles there, packed. Thread 0 last writes the draw arguments.
// Decoded in analysis/decoded/wave64/collect_triangles.md (listing offsets in the comments below).
//
// The program uses the view heap: a mesh's index buffer and its vertex buffer are not in the
// program's `used` list, the mesh record names them by heap slot (dwords 1 and 2). The host's copy
// of the heap is resource 12 ([[buffer(13)]]), 24 bytes a slot, `args.len[12]` its length in bytes.
// With it comes its table of strides, resource 13 ([[buffer(14)]]), a dword a slot, `args.len[13]`
// bytes: the low 30 bits are the size of an element of the slot's view, which is how the kernel
// knows whether a mesh's indices are 16-bit (2) or 32-bit (4); anything else is taken as 16-bit.

#define CT_MASK_WORDS 8188u    // the console's shared memory is 8192 dwords: 4 of state, then the mask
#define CT_MAX_COUNT 0x3fee0u  // 8183 * 32: what the program clamps the count to (0x3168)
#define CT_R16 23u             // MTLPixelFormatR16Uint
#define CT_R32 53u             // MTLPixelFormatR32Uint

// ---------------------------------------------------------------------------------------------
// Accesses the common part has no helper for.

// A slot of the host's copy of the title's view heap.
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(NcsHeapP, NcsHeapEntry, const device uchar *, buffer, texture2d<float>, texture, metadata)
#else
struct NcsHeapEntry {
    const device uchar *buffer; // the view's memory, or null
    texture2d<float> texture;
    ulong metadata;             // low half: the view's length in bytes
};
typedef const device NcsHeapEntry *NcsHeapP;
#endif
struct CtBuf {
    const device uchar *p;
    uint len;
};
// The view in heap slot `index` (0x158, 0x208: the descriptor at the heap's base + (index << 5)).
// A slot past the heap's end or without a buffer is an empty view: every load from it gives 0
// (`nothing` is any valid pointer, never read through).
static inline CtBuf ct_heap(NcsHeapP heap, uint heapLen, uint index, const device uchar *nothing) {
    index &= 0x07ffffffu;
    CtBuf b;
    b.p = nothing;
    b.len = 0u;
    if (index < heapLen / 24u) {
        const device uchar *p = heap[index].buffer;
        if (p != nullptr) {
            b.p = p;
            b.len = uint(heap[index].metadata & 0xfffffffful);
        }
    }
    return b;
}

// A typed buffer's element (buffer_load_format_x, idxen): checked by element, zero past the end.
static inline uint ct_ld_elem(const device uchar *p, uint len, uint fmt, uint i) {
    if (fmt == CT_R16) {
        ulong o = ulong(i) * 2ul;
        return (o + 2ul <= ulong(len)) ? uint(*reinterpret_cast<const device ushort *>(p + o)) : 0u;
    }
    if (fmt == CT_R32) {
        ulong o = ulong(i) * 4ul;
        return (o + 4ul <= ulong(len)) ? *reinterpret_cast<const device uint *>(p + o) : 0u;
    }
    return 0u;
}
// buffer_store_format_xyzw of an unsigned value into a one-channel unsigned format: the value is
// clamped to what the element holds; a store past the end is dropped.
static inline void ct_st_elem(device uchar *p, uint len, uint fmt, uint i, uint v) {
    if (fmt == CT_R16) {
        ulong o = ulong(i) * 2ul;
        if (o + 2ul <= ulong(len)) *reinterpret_cast<device ushort *>(p + o) = ushort(min(v, 0xffffu));
    } else if (fmt == CT_R32) {
        ulong o = ulong(i) * 4ul;
        if (o + 4ul <= ulong(len)) *reinterpret_cast<device uint *>(p + o) = v;
    }
}
// A dword of record `index` of a view with a stride (idxen): checked without wrapping.
static inline float ct_ldf_rec(const device uchar *p, uint len, uint index, uint stride, uint dword) {
    ulong o = ulong(index) * ulong(stride) + ulong(dword) * 4ul;
    return (o + 4ul <= ulong(len)) ? as_type<float>(*reinterpret_cast<const device uint *>(p + o)) : 0.0f;
}
static inline uint ct_atomic_load(device uchar *p, uint len, uint off) {
    return (ulong(off) + 4ul <= ulong(len)) ? atomic_load_explicit(ncs_atom(p, off), memory_order_relaxed) : 0u;
}
// The program's unsigned division (0x3310..0x3368, the usual reciprocal sequence): exact for a
// divisor that is not zero; for zero the sequence leaves mulhi(n, 0xffffffff) + 2.
static inline uint ct_udiv(uint n, uint d) { return d == 0u ? mulhi(n, 0xffffffffu) + 2u : n / d; }

// ---------------------------------------------------------------------------------------------
// The arithmetic. Every product that starts a sum is v_mul_legacy_f32, every later term is fused
// (v_fmac_f32 / v_fma_f32), in the listing's order; the program's three copies of this arithmetic
// (0x8a8, 0x13b8, 0x2228 and their twins behind the vertex flag test) are the same expressions.

// Every dot product but a matrix row: y first, then x, then z.
static inline float ct_dot(float3 a, float3 b) { return fma(a.z, b.z, fma(a.x, b.x, ncs_mul_legacy(a.y, b.y))); }
static inline float3 ct_ml3(float a, float3 b) { return float3(ncs_mul_legacy(a, b.x), ncs_mul_legacy(a, b.y), ncs_mul_legacy(a, b.z)); }
// v_rsq_f32.
static inline float ct_rsq(float x) { return 1.0f / sqrt(x); }

struct CtXform { float4 r0, r1, r2; }; // 3 rows of 4: 48 bytes of used[0]

// The transform at a byte offset the program made with a 32-bit multiply (s_buffer_load, 0x12ec, 0x2210).
static inline CtXform ct_xform_at(const device uchar *p, uint len, uint off) {
    CtXform m;
    m.r0 = float4(ncs_ldf(p, len, off), ncs_ldf(p, len, off + 4u), ncs_ldf(p, len, off + 8u), ncs_ldf(p, len, off + 12u));
    m.r1 = float4(ncs_ldf(p, len, off + 16u), ncs_ldf(p, len, off + 20u), ncs_ldf(p, len, off + 24u), ncs_ldf(p, len, off + 28u));
    m.r2 = float4(ncs_ldf(p, len, off + 32u), ncs_ldf(p, len, off + 36u), ncs_ldf(p, len, off + 40u), ncs_ldf(p, len, off + 44u));
    return m;
}
// The transform of an index (buffer_load_dwordx4 ... idxen, 0x8e0).
static inline CtXform ct_xform_idx(const device uchar *p, uint len, uint index) {
    CtXform m;
    m.r0 = float4(ct_ldf_rec(p, len, index, 48u, 0u), ct_ldf_rec(p, len, index, 48u, 1u), ct_ldf_rec(p, len, index, 48u, 2u), ct_ldf_rec(p, len, index, 48u, 3u));
    m.r1 = float4(ct_ldf_rec(p, len, index, 48u, 4u), ct_ldf_rec(p, len, index, 48u, 5u), ct_ldf_rec(p, len, index, 48u, 6u), ct_ldf_rec(p, len, index, 48u, 7u));
    m.r2 = float4(ct_ldf_rec(p, len, index, 48u, 8u), ct_ldf_rec(p, len, index, 48u, 9u), ct_ldf_rec(p, len, index, 48u, 10u), ct_ldf_rec(p, len, index, 48u, 11u));
    return m;
}
// ((m0 * x + m1 * y) + m2 * z) + m3 for each row (0x914..0x958).
static inline float3 ct_apply(CtXform m, float3 p) {
    return float3(fma(m.r0.z, p.z, fma(m.r0.y, p.y, ncs_mul_legacy(m.r0.x, p.x))) + m.r0.w,
                  fma(m.r1.z, p.z, fma(m.r1.y, p.y, ncs_mul_legacy(m.r1.x, p.x))) + m.r1.w,
                  fma(m.r2.z, p.z, fma(m.r2.y, p.y, ncs_mul_legacy(m.r2.x, p.x))) + m.r2.w);
}

struct CtView {
    float4 ax0, ax1, ax2; // the box: an axis and its half extent each; ax2.xyz is also the facing direction
    float3 centre;        // the box's centre
    float3 sphere;        // the sphere's centre
    float r2;             // its radius squared (v_mul_legacy_f32, 0x1d4)
    uint cfg;             // used[4] dword 0: bit 0 sphere instead of box, bit 1 both faces
    float thr;            // used[4] dword 2: the least facing
};

// The test of a world-space triangle (0x9f0..0xa7c, then the box 0xa90..0xbc4 or the sphere 0x18a0..0x1b8c).
static inline bool ct_cull(float3 w0, float3 w1, float3 w2, CtView v) {
    float3 e1 = w1 - w0;
    float3 e2 = w2 - w0;
    float3 n = float3(fma(e2.z, e1.y, -ncs_mul_legacy(e2.y, e1.z)),
                      fma(e2.x, e1.z, -ncs_mul_legacy(e2.z, e1.x)),
                      fma(e2.y, e1.x, -ncs_mul_legacy(e2.x, e1.y)));
    float len2 = ct_dot(n, n);
    float d = ct_dot(v.ax2.xyz, ct_ml3(ct_rsq(len2), n));
    if ((v.cfg & 2u) != 0u) d = fabs(d);
    float facing = fmin(fmax(d, 0.0f), 1.0f); // v_max_f32 x, x clamp: NaN gives 0
    if (!(v.thr < facing)) return false;

    if ((v.cfg & 1u) == 0u) {
        // The triangle's bounding sphere about its centroid against the box.
        const float third = as_type<float>(0x3eaaaaabu);
        const float3 nthird = float3(as_type<float>(0xbeaaaaabu));
        float3 s = (w1 + w0) + w2;
        float3 d0 = fma(nthird, s, w0);
        float3 d1 = fma(nthird, s, w1);
        float3 d2 = fma(nthird, s, w2);
        float3 c = fma(float3(third), s, -v.centre);
        float q0 = fmax(0.0f, fabs(ct_dot(v.ax0.xyz, c)) - v.ax0.w);
        float q1 = fmax(0.0f, fabs(ct_dot(v.ax1.xyz, c)) - v.ax1.w);
        float q2 = fmax(0.0f, fabs(ct_dot(v.ax2.xyz, c)) - v.ax2.w);
        float dist2 = fma(q2, q2, fma(q0, q0, ncs_mul_legacy(q1, q1)));
        float reach2 = fmax(fmax(ct_dot(d0, d0), ct_dot(d1, d1)), ct_dot(d2, d2));
        return dist2 <= reach2;
    }

    // The triangle against the sphere: the separating axes of the plane, the corners and the edges.
    float3 a = w0 - v.sphere;
    float3 b = w1 - v.sphere;
    float3 c = w2 - v.sphere;
    float dn = ct_dot(a, n);
    bool apart = ncs_mul_legacy(dn, dn) > ncs_mul_legacy(v.r2, len2);
    float aa = ct_dot(a, a), ab = ct_dot(a, b), ac = ct_dot(a, c);
    float bb = ct_dot(b, b), bc = ct_dot(b, c), cc = ct_dot(c, c);
    apart = apart || ((v.r2 < aa) && (ab > aa) && (ac > aa));
    apart = apart || ((v.r2 < bb) && (ab > bb) && (bc > bb));
    apart = apart || ((v.r2 < cc) && (ac > cc) && (bc > cc));
    float3 bcv = w2 - w1;
    float3 cav = w0 - w2;
    float l1 = ct_dot(e1, e1), l2 = ct_dot(bcv, bcv), l3 = ct_dot(cav, cav);
    float3 q1 = fma(float3(l1), a, -ct_ml3(ab - aa, e1));
    float3 q2 = fma(float3(l2), b, -ct_ml3(bc - bb, bcv));
    float3 q3 = fma(float3(l3), c, -ct_ml3(ac - cc, cav));
    float3 qc = fma(float3(l1), c, -q1);
    float3 qa = fma(float3(l2), a, -q2);
    float3 qb = fma(float3(l3), b, -q3);
    apart = apart || ((ct_dot(q1, q1) > ncs_mul_legacy(v.r2, ncs_mul_legacy(l1, l1))) && (0.0f < ct_dot(q1, qc)));
    apart = apart || ((ct_dot(q2, q2) > ncs_mul_legacy(v.r2, ncs_mul_legacy(l2, l2))) && (0.0f < ct_dot(q2, qa)));
    apart = apart || ((ct_dot(q3, q3) > ncs_mul_legacy(v.r2, ncs_mul_legacy(l3, l3))) && (0.0f < ct_dot(q3, qb)));
    return !apart;
}

// ---------------------------------------------------------------------------------------------
// The mesh.

struct CtMesh {
    uint posOff, posStride;   // record dword 3: byte offset << 8 | stride
    uint flagOff, flagStride; // record dword 4
    uint boneOff, boneStride; // record dword 5 (the whole dword 0: no bone stream)
    uint boneStream;
    uint remapOff;            // record dword 6: byte offset of the bone table in used[1], -1: none
    uint remapBase;           // record dword 7
    uint xformBase;           // record dword 8
    uint flags;               // record dword 9: bit 0 packed positions, bit 1 the vertex flag test
    uint boneFilter;          // record dword 12: -1 none
    // packed positions: what the vertex buffer says at 0x60 and 0x70
    float3 bias, scale;
    uint swizzle;
};

static inline float3 ct_position(const device uchar *vb, uint vlen, CtMesh m, uint index) {
    uint off = index * m.posStride + m.posOff;
    if ((m.flags & 1u) == 0u) return float3(ncs_ldf(vb, vlen, off), ncs_ldf(vb, vlen, off + 4u), ncs_ldf(vb, vlen, off + 8u));
    // 0x4ac..0x534: 24 bits, 24 bits (8 of the first dword, 16 of the second), 16 bits.
    uint d0 = ncs_ld(vb, vlen, off);
    uint d1 = ncs_ld(vb, vlen, off + 4u);
    float a = fma(m.scale.z, float(d1 >> 16), m.bias.z);
    float b = fma(m.scale.y, float((d0 & 0xffu) | ((d1 & 0xffffu) << 8)), m.bias.y); // v_perm_b32 0x0c060500
    float c = fma(m.scale.x, float(d0 >> 8), m.bias.x);
    if (m.swizzle == 0u) return float3(a, b, c);
    return m.swizzle == 1u ? float3(b, a, c) : float3(c, b, a);
}

// A vertex's bone (0x668..0x6e4): a byte, 16 bits or the dword by the stream's stride.
static inline uint ct_bone(const device uchar *vb, uint vlen, CtMesh m, uint index) {
    uint raw = ncs_ld(vb, vlen, index * m.boneStride + m.boneOff);
    return m.boneStride == 4u ? (raw & 0xffu) : (m.boneStride == 8u ? (raw & 0xffffu) : raw);
}

// The bone table of used[1] (0x6f8..0x768): per 16 bones a dword, the low half says which are
// there, the high half how many are there before them. `look` picks the dword and the bit, `keep`
// gives the bits from 12 up of the result.
static inline uint ct_remap(const device uchar *r1, uint len1, uint remapOff, uint look, uint keep) {
    uint entry = ncs_ld(r1, len1, remapOff + ((look >> 2) & 0x3fcu));
    uint have = entry & 0xffffu;
    uint bit = 1u << (look & 15u);
    uint high = keep & 0xfffff000u;
    return (have & bit) != 0u ? (((entry >> 16) + popcount(have & (bit - 1u)) + 1u) | high) : high;
}

// ---------------------------------------------------------------------------------------------

[[max_total_threads_per_threadgroup(1024)]]
kernel void cs_collect_triangles(
    constant NativeArgs &args [[buffer(0)]],
    const device uchar *r0 [[buffer(1)]],   // used[0]: transforms, 48 bytes each (3 rows of 4 floats)
    const device uchar *r1 [[buffer(2)]],   // used[1]: bone tables
    const device uchar *r2 [[buffer(3)]],   // used[2]: view records, 92 bytes each
    const device uchar *r3 [[buffer(4)]],   // used[3]: mesh records, 52 bytes each
    const device uchar *r4 [[buffer(5)]],   // used[4]: the pass's settings (flags, stride of used[7], least facing)
    device uchar *r5 [[buffer(6)]],         // used[5]: the index heap as bytes: its head word, block headers and footers
    device uchar *r6 [[buffer(7)]],         // used[6]: per page of the heap, the lowest block end in it
    device uchar *r7 [[buffer(8)]],         // used[7]: per output slot, a status word
    device uchar *r8 [[buffer(9)]],         // used[8]: the index heap as elements (typed): the collected indices
    device uchar *r9 [[buffer(10)]],        // used[9]: per output slot, 5 dwords of draw arguments
    const device uchar *r10 [[buffer(11)]], // used[10]: the allocator's constants
    const device uchar *r11 [[buffer(12)]], // used[11]: root constants: dword 0 the view record's index
    XH_HEAP_PARAM(NcsHeapP, heap) [[buffer(13)]], // the view heap: the meshes' index and vertex buffers
    const device uint *strides [[buffer(14)]],      // the heap's table of strides: a dword a slot
    uint lid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    XH_HEAP_LOCAL(NcsHeapP, heap)
    // The console's shared memory: dword 0 the highest triangle that passed (signed, -1 none),
    // dword 1 a counter the waves share while they write (not needed here), dword 2 the count,
    // dword 3 where the indices go (-1: nowhere), dwords 4.. one bit per triangle.
    threadgroup atomic_int tg_max;
    threadgroup atomic_uint tg_count;
    threadgroup atomic_uint tg_alloc;
    threadgroup atomic_uint tg_mask[CT_MASK_WORDS];


    // 0x34..0xd8
    if (lid == 0u) {
        atomic_store_explicit(&tg_max, -1, memory_order_relaxed);
        atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_alloc, 0xffffffffu, memory_order_relaxed);
    }
    for (uint i = lid; i < CT_MASK_WORDS; i += 1024u) atomic_store_explicit(&tg_mask[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- every thread: the triangles tri0, tri0 + 1024, ... of the mesh (0xdc..0x3138) ----
    const uint rec = gid.z * 52u;
    const uint tri0 = (gid.x << 10) + lid;
    const uint triCount = ncs_ld(r3, args.len[3], rec);
    const uint ibSlot = ncs_ld(r3, args.len[3], rec + 4u) & 0x07ffffffu;
    const CtBuf ibView = ct_heap(heap, args.len[12], ibSlot, r3);
    const device uchar *ib = ibView.p;
    const uint ibLen = ibView.len;
    // The size of an index, from the slot's entry in the table of strides.
    const uint ibSize = ibSlot < args.len[13] / 4u ? (strides[ibSlot] & 0x3fffffffu) : 0u;
    const uint ibFmt = ibSize == 4u ? CT_R32 : CT_R16;
    const uint outSlot = ncs_ld(r3, args.len[3], rec + 44u);
    int highest = -1;

    if (tri0 < triCount) {
        const CtBuf vbView = ct_heap(heap, args.len[12], ncs_ld(r3, args.len[3], rec + 8u), r3);
        const device uchar *vb = vbView.p;
        const uint vbLen = vbView.len;
        CtMesh m;
        const uint posDesc = ncs_ld(r3, args.len[3], rec + 12u);
        const uint flagDesc = ncs_ld(r3, args.len[3], rec + 16u);
        m.boneStream = ncs_ld(r3, args.len[3], rec + 20u);
        m.remapOff = ncs_ld(r3, args.len[3], rec + 24u);
        m.remapBase = ncs_ld(r3, args.len[3], rec + 28u);
        m.xformBase = ncs_ld(r3, args.len[3], rec + 32u);
        m.flags = ncs_ld(r3, args.len[3], rec + 36u);
        const uint xformOne = ncs_ld(r3, args.len[3], rec + 40u);
        m.boneFilter = ncs_ld(r3, args.len[3], rec + 48u);
        m.posOff = posDesc >> 8;
        m.posStride = posDesc & 15u;
        m.flagOff = flagDesc >> 8;
        m.flagStride = flagDesc & 15u;
        m.boneOff = m.boneStream >> 8;
        m.boneStride = m.boneStream & 15u;
        m.bias = float3(ncs_ldf(vb, vbLen, 0x60u), ncs_ldf(vb, vbLen, 0x64u), ncs_ldf(vb, vbLen, 0x68u));
        m.swizzle = ncs_ld(vb, vbLen, 0x6cu);
        m.scale = float3(ncs_ldf(vb, vbLen, 0x70u), ncs_ldf(vb, vbLen, 0x74u), ncs_ldf(vb, vbLen, 0x78u));

        CtView v;
        const uint view = ncs_ld(r11, args.len[11], 0u) * 92u;
        v.ax0 = float4(ncs_ldf(r2, args.len[2], view), ncs_ldf(r2, args.len[2], view + 4u), ncs_ldf(r2, args.len[2], view + 8u), ncs_ldf(r2, args.len[2], view + 12u));
        v.ax1 = float4(ncs_ldf(r2, args.len[2], view + 16u), ncs_ldf(r2, args.len[2], view + 20u), ncs_ldf(r2, args.len[2], view + 24u), ncs_ldf(r2, args.len[2], view + 28u));
        v.ax2 = float4(ncs_ldf(r2, args.len[2], view + 32u), ncs_ldf(r2, args.len[2], view + 36u), ncs_ldf(r2, args.len[2], view + 40u), ncs_ldf(r2, args.len[2], view + 44u));
        v.centre = float3(ncs_ldf(r2, args.len[2], view + 48u), ncs_ldf(r2, args.len[2], view + 52u), ncs_ldf(r2, args.len[2], view + 56u));
        v.sphere = float3(ncs_ldf(r2, args.len[2], view + 64u), ncs_ldf(r2, args.len[2], view + 68u), ncs_ldf(r2, args.len[2], view + 72u));
        const float radius = ncs_ldf(r2, args.len[2], view + 76u);
        v.r2 = ncs_mul_legacy(radius, radius);
        v.cfg = ncs_ld(r4, args.len[4], 0u);
        v.thr = ncs_ldf(r4, args.len[4], 8u);

        // A mesh without a bone stream has one transform, or none, for all its triangles
        // (0x2c0..0x358, 0x12e0, 0x21e0..0x221c). What says which is the first DWORD of the
        // index buffer, read as bytes: bits 29 and 30 set make bits 17..28 the mesh's bone.
        bool perVertex = m.boneStream != 0u;
        bool none = false;      // the mesh's bone is not the one asked for: no triangle passes
        bool transformed = false;
        CtXform one;
        one.r0 = one.r1 = one.r2 = float4(0.0f);
        if (!perVertex) {
            const uint first = ncs_ld(ib, ibLen, 0u);
            if ((first & 0x60000000u) != 0x60000000u) {
                if (xformOne != 0xffffffffu) {
                    transformed = true;
                    one = ct_xform_at(r0, args.len[0], ((xformOne & 0xfffu) + m.xformBase) * 48u);
                }
            } else {
                uint bone = (first >> 17) & 0xfffu;
                if (m.remapOff != 0xffffffffu) bone = ct_remap(r1, args.len[1], m.remapOff, (first >> 17) + m.remapBase, bone + m.remapBase);
                // (here the bone asked for is compared with the bone AFTER the table, 0x21e8)
                none = !(m.boneFilter == 0xffffffffu || m.boneFilter == bone);
                transformed = true;
                one = ct_xform_at(r0, args.len[0], ((bone & 0xfffu) + m.xformBase) * 48u);
            }
        }

        if (!none) {
            uint tri = tri0;
            while (true) {
                bool pass = true;
                const uint i0 = ct_ld_elem(ib, ibLen, ibFmt, tri * 3u);
                // 0x360..0x394: the byte at +3 of the first vertex's flag dword must be 0.
                if ((m.flags & 2u) != 0u) pass = (ncs_ld(vb, vbLen, i0 * m.flagStride + m.flagOff) >> 24) == 0u;
                if (pass) {
                    const uint i1 = ct_ld_elem(ib, ibLen, ibFmt, tri * 3u + 1u);
                    const uint i2 = ct_ld_elem(ib, ibLen, ibFmt, tri * 3u + 2u);
                    float3 w0 = ct_position(vb, vbLen, m, i0);
                    float3 w1 = ct_position(vb, vbLen, m, i1);
                    float3 w2 = ct_position(vb, vbLen, m, i2);
                    if (perVertex) {
                        // 0x640..0x8a4: the bone asked for is compared with the vertices' own bones.
                        const uint b0 = ct_bone(vb, vbLen, m, i0);
                        const uint b1 = ct_bone(vb, vbLen, m, i1);
                        const uint b2 = ct_bone(vb, vbLen, m, i2);
                        pass = m.boneFilter == 0xffffffffu || m.boneFilter == b0 || m.boneFilter == b1 || m.boneFilter == b2;
                        if (pass) {
                            uint x0 = b0, x1 = b1, x2 = b2;
                            if (m.remapOff != 0xffffffffu) {
                                x0 = ct_remap(r1, args.len[1], m.remapOff, m.remapBase + b0, m.remapBase + b0);
                                x1 = ct_remap(r1, args.len[1], m.remapOff, m.remapBase + b1, m.remapBase + b1);
                                x2 = ct_remap(r1, args.len[1], m.remapOff, m.remapBase + b2, m.remapBase + b2);
                            }
                            w0 = ct_apply(ct_xform_idx(r0, args.len[0], m.xformBase + (x0 & 0xfffu)), w0);
                            w1 = ct_apply(ct_xform_idx(r0, args.len[0], m.xformBase + (x1 & 0xfffu)), w1);
                            w2 = ct_apply(ct_xform_idx(r0, args.len[0], m.xformBase + (x2 & 0xfffu)), w2);
                        }
                    } else if (transformed) {
                        w0 = ct_apply(one, w0);
                        w1 = ct_apply(one, w1);
                        w2 = ct_apply(one, w2);
                    }
                    if (pass) pass = ct_cull(w0, w1, w2, v);
                }
                if (pass) {
                    // 0x21a0..0x21c8: mark, count, remember the highest.
                    highest = max(highest, int(tri));
                    const uint word = tri >> 5;
                    if (word < CT_MASK_WORDS) atomic_fetch_or_explicit(&tg_mask[word], 1u << (tri & 31u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
                }
                const uint next = tri + 1024u;
                if (next < tri || next >= triCount) break; // (a count the index would wrap past never ends on the console)
                tri = next;
            }
        }
    }
    atomic_fetch_max_explicit(&tg_max, highest, memory_order_relaxed); // 0x3140
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- thread 0: room for the indices (0x3150..0x33bc) ----
    if (lid == 0u) {
        const uint count = min(CT_MAX_COUNT, atomic_load_explicit(&tg_count, memory_order_relaxed));
        atomic_store_explicit(&tg_count, count, memory_order_relaxed);
        if (count != 0u) {
            const uint alignMask = ncs_ld(r10, args.len[10], 8u);
            const uint shift = ncs_ld(r10, args.len[10], 12u) & 31u;
            const uint spare = ncs_ld(r10, args.len[10], 16u);    // blocks a header and a footer take
            const uint edge = ncs_ld(r10, args.len[10], 20u);     // bytes of a header (and of a footer)
            const uint pageBase = ncs_ld(r10, args.len[10], 24u);
            const uint head = ncs_ld(r10, args.len[10], 28u);     // where the head word is in used[5]
            const uint bytes = (((alignMask + count * 6u) & ~alignMask) + alignMask) & ~alignMask;
            const uint blocks = bytes >> shift;
            const uint need = blocks + spare;

            // The head word: free blocks in the low 24 bits, a count of takes in bits 24..30.
            uint start = 0xffffffffu; // the first byte of the indices; -1: no room
            uint mark = 0u;
            while (true) {
                const uint old = ct_atomic_load(r5, args.len[5], head);
                if ((old & 0x00ffffffu) < need) break;
                mark = (old & 0x7f000000u) + 0x01000000u;
                const uint want = (mark & 0x7f000000u) | ((old - need) & 0x00ffffffu);
                if (ncs_atomic_cmpswap(r5, args.len[5], head, old, want) == old) {
                    const uint top = ((head - edge) - (((old & 0x00ffffffu) - need) << shift)) - edge; // the header
                    start = top - (blocks << shift);
                    const uint tag = 0x80000000u | (blocks & 0x00ffffffu) | mark;
                    ncs_st(r5, args.len[5], top, tag);
                    ncs_st(r5, args.len[5], top + 4u, 0xf0070000u);
                    ncs_st(r5, args.len[5], start - edge, tag);
                    ncs_st(r5, args.len[5], start - edge + 4u, outSlot * 20u + 8u);
                    break;
                }
            }
            if (start != 0xffffffffu) {
                // 0x32f0..0x3384: the page the block ends in learns of it.
                const uint pages = ncs_ld(r10, args.len[10], 36u);
                const uint pageBytes = ncs_ld(r10, args.len[10], 40u);
                const uint end = (blocks << shift) + edge + start;
                const uint page = ct_udiv(end - pageBase, pageBytes);
                if (page < pages) ncs_atomic_umin(r6, args.len[6], page << 2, end);
                atomic_store_explicit(&tg_alloc, start, memory_order_relaxed);
            } else {
                atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- every thread: the indices of its marked triangles (0x33cc..0x3578) ----
    // On the console a wave (64 threads) adds its marked triangles to a counter of the group and
    // each takes the counter's old value plus the marked ones below it in the wave; which wave
    // comes first is not determined. Here a triangle goes after all marked triangles below it,
    // which is the order the console gives when the waves take their turns in order: the 64
    // triangles of a wave's turn are two words of the mask.
    const uint lastTri = uint(atomic_load_explicit(&tg_max, memory_order_relaxed));
    const uint alloc = atomic_load_explicit(&tg_alloc, memory_order_relaxed);
    if (alloc != 0xffffffffu && !(tri0 > lastTri)) {
        const uint lane = lid & 63u;
        const uint bit = 1u << (lane & 31u);
        uint word = (tri0 - lane) >> 5;
        uint before = 0u; // marked triangles of the group below this wave's turn
        for (uint i = (gid.x << 10) >> 5; i < word; ++i) before += (i < CT_MASK_WORDS) ? popcount(atomic_load_explicit(&tg_mask[i], memory_order_relaxed)) : 0u;
        uint tri = tri0;
        while (true) {
            const uint lo = (word < CT_MASK_WORDS) ? atomic_load_explicit(&tg_mask[word], memory_order_relaxed) : 0u;
            const uint hi = (word + 1u < CT_MASK_WORDS) ? atomic_load_explicit(&tg_mask[word + 1u], memory_order_relaxed) : 0u;
            const uint own = lane < 32u ? lo : hi;
            if ((own & bit) != 0u) {
                const uint rank = before + (lane < 32u ? 0u : popcount(lo)) + popcount(own & (bit - 1u));
                const uint dst = rank * 3u + (alloc >> 1);
                const uint src = tri * 3u;
                const uint i0 = ct_ld_elem(ib, ibLen, ibFmt, src);
                const uint i1 = ct_ld_elem(ib, ibLen, ibFmt, src + 1u);
                const uint i2 = ct_ld_elem(ib, ibLen, ibFmt, src + 2u);
                ct_st_elem(r8, args.len[8], args.fmt[8], dst, i0);
                ct_st_elem(r8, args.len[8], args.fmt[8], dst + 1u, i1);
                ct_st_elem(r8, args.len[8], args.fmt[8], dst + 2u, i2);
            }
            const uint next = tri + 1024u;
            if (next < tri || next > lastTri) break;
            tri = next;
            for (uint i = 0u; i < 32u; ++i) {
                const uint w = word + i;
                before += (w < CT_MASK_WORDS) ? popcount(atomic_load_explicit(&tg_mask[w], memory_order_relaxed)) : 0u;
            }
            word += 32u;
        }
    }

    // ---- thread 0: the draw arguments and the slot's status (0x3590..0x3620) ----
    if (lid == 0u) {
        const uint indices = atomic_load_explicit(&tg_count, memory_order_relaxed) * 3u;
        const uint at = outSlot * 20u;
        ncs_st(r9, args.len[9], at, indices);
        ncs_st(r9, args.len[9], at + 4u, 1u);
        ncs_st(r9, args.len[9], at + 8u, atomic_load_explicit(&tg_alloc, memory_order_relaxed) >> 1);
        ncs_st(r9, args.len[9], at + 12u, 0u);
        ncs_st(r9, args.len[9], at + 16u, 0u);
        const uint status = ncs_ld(r4, args.len[4], 4u) * outSlot;
        const uint was = ncs_ld(r7, args.len[7], status);
        ncs_st(r7, args.len[7], status, 0x80000000u | (was & 0x70000000u) | (indices & 0x0fffffffu));
    }
}
