// CS_BuildProjDecalTrailVertexBufferFromNodes (title program 1d434307d981352a, group of 512).
// (no #include: common.metal comes first)
//
// One group builds the vertices of one trail batch (the group's x index): it picks the live
// trails of that batch out of up to 1024 trail records, orders them by their key, takes room
// for 6 vertices a node from the vertex buffer's counter, writes the batch's draw arguments,
// and then every thread writes the quads of the nodes it owns (node n of a trail belongs to
// thread n mod 512). A node sits on a triangle of a (skinned) mesh: its three corners are
// fetched from the mesh's vertex buffer, which the program picks from the title's resource
// heap by an index it reads from the mesh record, skinned with up to eight matrices each and
// blended with the node's three weights.
//
// The console program is written for 64-lane waves. What it did with the wave is done here
// with the group's shared memory: see decal_trail_vertices.md (analysis/decoded/wave64).

#define DV_F(bits) as_type<float>(uint(bits))
#define DV_K10 DV_F(0x3b002008u)    // 2 / 1023
#define DV_KANG DV_F(0x3bc9422cu)   // 2 pi / 1023
#define DV_NEG_PI DV_F(0xc0490fdbu) // -pi
#define DV_K8 DV_F(0x3c008081u)     // 2 / 255
#define DV_K7 DV_F(0x3c810204u)     // 2 / 127
#define DV_K255 DV_F(0x3b808081u)   // 1 / 255
#define DV_INV_2PI DV_F(0x3e22f983u) // 0.15915494
#define DV_LIFT DV_F(0x3ba3d70au)   // 0.005
#define DV_NONE 0xffffffffu

static inline float dv_f(uint bits) { return as_type<float>(bits); }
static inline uint dv_u(float f) { return as_type<uint>(f); }
static inline float dv_sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); } // the `clamp` modifier (no number gives 0)
static inline bool dv_lg(float x) { return x < 0.0f || x > 0.0f; }        // v_cmp_lg_f32 0, x
// v_sin_f32 / v_cos_f32 take turns; a half turn's sine and a quarter turn's cosine are exactly 0.
static inline float dv_turn_part(float x) { return x == 0.0f ? x : x - rint(x); }
static inline float dv_sin_turns(float x) {
    float p = dv_turn_part(x);
    float a = p * 6.2831855f;
    return fabs(p) == 0.5f ? 0.0f : sin(a);
}
static inline float dv_cos_turns(float x) {
    float p = dv_turn_part(x);
    float a = p * 6.2831855f;
    return fabs(p) == 0.25f ? 0.0f : cos(a);
}
// v_cvt_pk_u8_f32: to nearest even, kept in a byte.
static inline uint dv_byte(float x) { return uint(fmin(fmax(rint(x), 0.0f), 255.0f)); }
// A unit component as 10 bits: 1023 * clamp(c / 2 + 1 / 2).
static inline uint dv_unit10(float c) { return uint(ncs_mul_legacy(1023.0f, dv_sat(fma(c, 0.5f, 0.5f)))); }
static inline float dv_dec10(uint bits) { return fma(DV_K10, float(bits & 0x3ffu), -1.0f); }

// Dword `off / 4` of record `rec` of a view with a stride (an indexed access of the console:
// past the last record a load gives 0 and a store is dropped).
static inline uint dv_rld(const device uchar *p, uint len, uint stride, uint rec, uint off) {
    ulong b = ulong(rec) * ulong(stride) + ulong(off);
    return (b + 4ul <= ulong(len)) ? *reinterpret_cast<const device uint *>(p + b) : 0u;
}
static inline void dv_rst(device uchar *p, uint len, uint stride, uint rec, uint off, uint v) {
    ulong b = ulong(rec) * ulong(stride) + ulong(off);
    if (b + 4ul <= ulong(len)) *reinterpret_cast<device uint *>(p + b) = v;
}

// The view heap (the contract's item of that name): the host's copy of the title's resource
// heap, 24 bytes a slot, indexed by the title's own descriptor index. The program picks the
// mesh's vertex buffer and skin header from it by indices it reads from the mesh record.
#ifdef XH_DIRECT_HEAP
XH_HEAP_TYPE(NcsHeapP, NcsHeapEntry, const device uchar *, buffer, texture2d<float>, texture, metadata)
#else
struct NcsHeapEntry {
    const device uchar *buffer; // the view's memory, or null
    texture2d<float> texture;
    ulong metadata;             // low half: the view's length in bytes
};
typedef constant NcsHeapEntry *NcsHeapP;
#endif
struct DvView {
    const device uchar *p;
    uint len; // 0: no view (a slot past the heap's count, or a null buffer)
};
static inline DvView dv_view(NcsHeapP heap, uint heap_len, uint slot) {
    DvView v;
    v.p = nullptr;
    v.len = 0u;
    if ((ulong(slot) + 1ul) * 24ul <= ulong(heap_len)) {
        const device uchar *p = heap[slot].buffer;
        if (p != nullptr) {
            v.p = p;
            v.len = uint(heap[slot].metadata);
        }
    }
    return v;
}
static inline uint dv_vld(DvView v, uint off) {
    return (ulong(off) + 4ul <= ulong(v.len)) ? *reinterpret_cast<const device uint *>(v.p + (off & ~3u)) : 0u;
}
static inline float dv_vldf(DvView v, uint off) { return as_type<float>(dv_vld(v, off)); }

// What the program reads of a mesh record (120 bytes, resource 2).
struct DvMesh {
    uint flags;      // +0: bit 0 quantized positions, bit 1 packed normal and tangent, bits 2-3 both set: a skin header view
    uint mat_base;   // +20: first matrix of the instance in resource 0
    uint hdr_slot;   // +56: heap index of the skin header view
    uint vb_slot;    // +60: heap index of the vertex buffer view
    uint pos_off, pos_stride; // +64, +68
    uint nrm_off, nrm_stride; // +72, +76
    uint tan_off, tan_stride; // +80, +84
    uint w0_off, w0_stride;   // +88, +92: weights of bones 0-3
    uint w1_off, w1_stride;   // +96, +100: weights of bones 4-7
    uint i0_off, i0_stride;   // +104, +108: bones 0-3
    uint i1_off, i1_stride;   // +112, +116: bones 4-7
};

// A corner of the node's triangle in the world.
struct DvCorner {
    float pos[3];
    float nrm[3];
    float tan[3];
    float m[9];   // the blended matrix's 3x3 part, rows
    uint idx[8];  // its bones
    float wgt[8]; // and their weights
};

// What a node stands on: the triangle's point, frame and bones under its three weights.
struct DvSurf {
    float pos[3];
    float lift[3]; // 0.005 along the corners' summed normal
    float nrm[3];
    float tan[3];
    float m[9];
    uint idx[8];
    float wgt[8];
};

// One bone index of a skin header's index stream: element `vi` of `1 << shift` bytes at `off`.
static inline uint dv_bone(DvView vb, uint vi, uint shift, uint off) {
    uint at = (vi << (shift & 31u)) + off;
    uint w = dv_vld(vb, at & ~3u);
    return (w >> ((at << 3) & 24u)) & (shift != 0u ? 0xffffu : 0xffu);
}

// Four bones and their weights of a vertex without a skin header.
static inline void dv_bones4(DvView vb, uint vi, uint i_off, uint i_stride, uint w_off, uint w_stride, thread uint *idx, thread float *wgt) {
    uint at = i_stride * vi + i_off;
    if (i_stride == 4u) {
        uint w = dv_vld(vb, at);
        idx[0] = w & 0xffu;
        idx[1] = (w >> 8) & 0xffu;
        idx[2] = (w >> 16) & 0xffu;
        idx[3] = w >> 24;
    } else if (i_stride == 8u) {
        uint a = dv_vld(vb, at), b = dv_vld(vb, at + 4u);
        idx[0] = a & 0xffffu;
        idx[1] = a >> 16;
        idx[2] = b & 0xffffu;
        idx[3] = b >> 16;
    } else {
        idx[0] = dv_vld(vb, at);
        idx[1] = dv_vld(vb, at + 4u);
        idx[2] = dv_vld(vb, at + 8u);
        idx[3] = dv_vld(vb, at + 12u);
    }
    uint w = dv_vld(vb, w_stride * vi + w_off);
    wgt[0] = ncs_mul_legacy(DV_K255, float(w & 0xffu));
    wgt[1] = ncs_mul_legacy(DV_K255, float((w >> 8) & 0xffu));
    wgt[2] = ncs_mul_legacy(DV_K255, float((w >> 16) & 0xffu));
    wgt[3] = ncs_mul_legacy(DV_K255, float(w >> 24));
}

// Vertex `vi` of the mesh: position, normal and tangent decoded, skinned, in the world.
static void dv_corner(thread DvCorner &o, uint vi, thread const DvMesh &m, DvView hdr, DvView vb, const device uchar *r0, uint len0) {
    // The skin header's word (listing 0x938, 0x1828, 0x2708).
    uint has_skin = 0u, one_bone = 0u, shift = 0u;
    if ((m.flags & 12u) == 12u) {
        uint w = dv_vld(hdr, 0u);
        has_skin = (w >> 30) & 1u;
        one_bone = (w >> 29) & 1u;
        shift = (w >> 17) & 0xfffu;
    }

    // Position (0x99c): three floats, or 24 + 24 + 16 bits under the view's scale and offset.
    uint po = m.pos_stride * vi + m.pos_off;
    float p0, p1, p2;
    if ((m.flags & 1u) == 0u) {
        p0 = dv_vldf(vb, po);
        p1 = dv_vldf(vb, po + 4u);
        p2 = dv_vldf(vb, po + 8u);
    } else {
        float o0 = dv_vldf(vb, 96u), o1 = dv_vldf(vb, 100u), o2 = dv_vldf(vb, 104u);
        uint mode = dv_vld(vb, 108u);
        float s0 = dv_vldf(vb, 112u), s1 = dv_vldf(vb, 116u), s2 = dv_vldf(vb, 120u);
        uint q0 = dv_vld(vb, po), q1 = dv_vld(vb, po + 4u);
        float a = float(q0 >> 8);
        float b = float((q0 & 0xffu) | ((q1 & 0xffffu) << 8)); // v_perm_b32 0x0c060500
        float c = float(q1 >> 16);
        p0 = fma(c, s2, o2);
        p2 = fma(a, s0, o0);
        p1 = fma(b, s1, o1);
        if (mode != 0u) {
            bool one = mode == 1u;
            float t = one ? p1 : p2;
            p1 = one ? p0 : p1;
            p2 = one ? p2 : p0;
            p0 = t;
        }
    }

    // Normal and tangent (0xb24).
    float n0, n1, n2, t0, t1, t2;
    uint nw = dv_vld(vb, m.nrm_stride * vi + m.nrm_off);
    if ((m.flags & 2u) == 0u) {
        // Two words of 10:10:10.
        n0 = dv_dec10(nw);
        n1 = dv_dec10(nw >> 10);
        n2 = dv_dec10(nw >> 20);
        uint tw = dv_vld(vb, m.tan_stride * vi + m.tan_off);
        t0 = dv_dec10(tw);
        t1 = dv_dec10(tw >> 10);
        t2 = dv_dec10(tw >> 20);
    } else if (int(nw) < 0) {
        // One word: the normal folded onto 10 + 10 bits, the tangent as an angle around it (0xc80).
        float x = dv_dec10(nw);
        float y = dv_dec10(nw >> 10);
        float ang = fma(DV_KANG, float((nw >> 20) & 0x3ffu), DV_NEG_PI);
        float z = 1.0f - fabs(x);
        bool y_up = 0.0f <= y;
        bool x_up = 0.0f <= x;
        float whole = trunc(ncs_mul_legacy(DV_INV_2PI, ang));
        z = z - fabs(y);
        float fold = dv_sat(-z);
        ang = fma(ang, DV_INV_2PI, -whole);
        y = (y_up ? -fold : fold) + y;
        x = (x_up ? -fold : fold) + x;
        float r = rsqrt(fma(z, z, fma(x, x, ncs_mul_legacy(y, y))));
        n2 = ncs_mul_legacy(r, z);
        n1 = ncs_mul_legacy(y, r);
        float sn = dv_sin_turns(ang);
        n0 = ncs_mul_legacy(x, r);
        float cs = dv_cos_turns(ang);
        float sg = (0.0f <= n2) ? 1.0f : -1.0f;
        float a = 1.0f / fma(r, z, sg);
        float sx = ncs_mul_legacy(sg, n0);
        t2 = fma(sx, cs, -ncs_mul_legacy(n1, sn));
        float b = ncs_mul_legacy(n1, a);
        float c = ncs_mul_legacy(a, n0);
        float d = ncs_mul_legacy(b, n0);
        b = fma(b, n1, -sg);
        c = fma(c, sx, -1.0f);
        float sd = ncs_mul_legacy(sg, d);
        t0 = fma(c, cs, -ncs_mul_legacy(d, sn));
        t1 = fma(sd, cs, -ncs_mul_legacy(b, sn));
    } else {
        // One word: both folded, 8 + 8 bits the normal, 7 + 7 the tangent (0xda8).
        float a = fma(DV_K8, float(nw & 0xffu), -1.0f);
        float b = fma(DV_K8, float((nw >> 8) & 0xffu), -1.0f);
        float c = fma(DV_K7, float((nw >> 16) & 0x7fu), -1.0f);
        float d = fma(DV_K7, float((nw >> 23) & 0x7fu), -1.0f);
        float nz = (1.0f - fabs(a)) - fabs(b);
        float tz = (1.0f - fabs(c)) - fabs(d);
        float nf = dv_sat(-nz), tf = dv_sat(-tz);
        float b2 = ((0.0f <= b) ? -nf : nf) + b;
        float d2 = ((0.0f <= d) ? -tf : tf) + d;
        float a2 = ((0.0f <= a) ? -nf : nf) + a;
        float c2 = ((0.0f <= c) ? -tf : tf) + c;
        float nr = rsqrt(fma(nz, nz, fma(a2, a2, ncs_mul_legacy(b2, b2))));
        float tr = rsqrt(fma(tz, tz, fma(c2, c2, ncs_mul_legacy(d2, d2))));
        n0 = ncs_mul_legacy(a2, nr);
        n1 = ncs_mul_legacy(b2, nr);
        n2 = ncs_mul_legacy(nr, nz);
        t0 = ncs_mul_legacy(c2, tr);
        t1 = ncs_mul_legacy(d2, tr);
        t2 = ncs_mul_legacy(tr, tz);
    }

    // Bones (0xeb4): with a skin header one bone of weight 1 (the header's own, or the
    // vertex's from the index stream); without, eight indices and weights.
    for (uint k = 0u; k < 8u; k++) {
        o.idx[k] = 0u;
        o.wgt[k] = 0.0f;
    }
    o.wgt[0] = 1.0f;
    o.wgt[4] = 1.0f;
    if (has_skin != 0u) {
        o.idx[0] = one_bone == 0u ? dv_bone(vb, vi, shift, m.i0_off) : shift;
        o.idx[4] = one_bone == 0u ? dv_bone(vb, vi, shift, m.i1_off) : shift;
    } else {
        dv_bones4(vb, vi, m.i0_off, m.i0_stride, m.w0_off, m.w0_stride, &o.idx[0], &o.wgt[0]);
        dv_bones4(vb, vi, m.i1_off, m.i1_stride, m.w1_off, m.w1_stride, &o.idx[4], &o.wgt[4]);
    }

    // The matrices under their weights (0x141c): the first always, each next one only while
    // every weight before it was not 0.
    float R[12];
    for (uint k = 0u; k < 8u; k++) {
        float w = o.wgt[k];
        if (k != 0u && !dv_lg(w)) break;
        uint rec = (o.idx[k] & 0xfffu) + m.mat_base;
        for (uint e = 0u; e < 12u; e++) {
            float v = dv_f(dv_rld(r0, len0, 48u, rec, 4u * e));
            R[e] = k == 0u ? ncs_mul_legacy(v, w) : fma(v, w, R[e]);
        }
    }

    // Into the world (0x179c).
    for (uint r = 0u; r < 3u; r++) {
        float rx = R[4u * r], ry = R[4u * r + 1u], rz = R[4u * r + 2u], rw = R[4u * r + 3u];
        float p = fma(rz, p2, fma(ry, p1, ncs_mul_legacy(rx, p0)));
        o.pos[r] = p + rw;
        o.nrm[r] = fma(rz, n2, fma(ry, n1, ncs_mul_legacy(rx, n0)));
        o.tan[r] = fma(rz, t2, fma(ry, t1, ncs_mul_legacy(rx, t0)));
        o.m[3u * r] = rx;
        o.m[3u * r + 1u] = ry;
        o.m[3u * r + 2u] = rz;
    }
}

// b0 * a + b1 * b + b2 * c, as the program accumulates it.
static inline float dv_mix(float a, float b, float c, float b0, float b1, float b2) {
    return fma(c, b2, fma(b, b1, ncs_mul_legacy(a, b0)));
}

// The node's place on its triangle (0x874 - 0x370c).
static void dv_surface(thread DvSurf &s, uint inst, uint mat_base, uint va, uint vb_i, uint vc, float b0, float b1, float b2,
                       const device uchar *r0, uint len0, const device uchar *r2, uint len2, NcsHeapP heap, uint heap_len) {
    DvMesh m;
    m.flags = dv_rld(r2, len2, 120u, inst, 0u);
    m.mat_base = mat_base;
    // (The program forms the descriptor's byte offset, index << 5, in 32 bits.)
    m.hdr_slot = dv_rld(r2, len2, 120u, inst, 56u) & 0x07ffffffu;
    m.vb_slot = dv_rld(r2, len2, 120u, inst, 60u) & 0x07ffffffu;
    m.pos_off = dv_rld(r2, len2, 120u, inst, 64u);
    m.pos_stride = dv_rld(r2, len2, 120u, inst, 68u);
    m.nrm_off = dv_rld(r2, len2, 120u, inst, 72u);
    m.nrm_stride = dv_rld(r2, len2, 120u, inst, 76u);
    m.tan_off = dv_rld(r2, len2, 120u, inst, 80u);
    m.tan_stride = dv_rld(r2, len2, 120u, inst, 84u);
    m.w0_off = dv_rld(r2, len2, 120u, inst, 88u);
    m.w0_stride = dv_rld(r2, len2, 120u, inst, 92u);
    m.w1_off = dv_rld(r2, len2, 120u, inst, 96u);
    m.w1_stride = dv_rld(r2, len2, 120u, inst, 100u);
    m.i0_off = dv_rld(r2, len2, 120u, inst, 104u);
    m.i0_stride = dv_rld(r2, len2, 120u, inst, 108u);
    m.i1_off = dv_rld(r2, len2, 120u, inst, 112u);
    m.i1_stride = dv_rld(r2, len2, 120u, inst, 116u);

    DvView vb = dv_view(heap, heap_len, m.vb_slot);
    DvView hdr;
    hdr.p = vb.p;
    hdr.len = 0u;
    if ((m.flags & 12u) == 12u) hdr = dv_view(heap, heap_len, m.hdr_slot);

    DvCorner a, b, c;
    dv_corner(a, va, m, hdr, vb, r0, len0);
    dv_corner(b, vb_i, m, hdr, vb, r0, len0);
    dv_corner(c, vc, m, hdr, vb, r0, len0);

    float sum[3];
    for (uint k = 0u; k < 3u; k++) {
        s.pos[k] = dv_mix(a.pos[k], b.pos[k], c.pos[k], b0, b1, b2);
        s.nrm[k] = dv_mix(a.nrm[k], b.nrm[k], c.nrm[k], b0, b1, b2);
        s.tan[k] = dv_mix(a.tan[k], b.tan[k], c.tan[k], b0, b1, b2);
        sum[k] = (b.nrm[k] + a.nrm[k]) + c.nrm[k];
    }
    for (uint k = 0u; k < 9u; k++) s.m[k] = dv_mix(a.m[k], b.m[k], c.m[k], b0, b1, b2);
    for (uint k = 0u; k < 8u; k++) {
        s.idx[k] = a.idx[k];
        s.wgt[k] = a.wgt[k];
    }

    float nr = rsqrt(fma(s.nrm[2], s.nrm[2], fma(s.nrm[0], s.nrm[0], ncs_mul_legacy(s.nrm[1], s.nrm[1]))));
    float tr = rsqrt(fma(s.tan[2], s.tan[2], fma(s.tan[0], s.tan[0], ncs_mul_legacy(s.tan[1], s.tan[1]))));
    float sr = rsqrt(fma(sum[2], sum[2], fma(sum[0], sum[0], ncs_mul_legacy(sum[1], sum[1]))));
    for (uint k = 0u; k < 3u; k++) {
        s.nrm[k] = ncs_mul_legacy(nr, s.nrm[k]);
        s.tan[k] = ncs_mul_legacy(tr, s.tan[k]);
        s.lift[k] = ncs_mul_legacy(ncs_mul_legacy(DV_LIFT, sum[k]), sr);
    }
}

// A vertex of the trail (56 bytes, resource 5).
struct DvVertex {
    float pos[3]; // +0
    uint nrm;     // +12: 10:10:10
    uint tan;     // +16: 10:10:10, bit 30 set
    float u;      // +20: 0 one edge, 1 the other
    float v;      // +24: the node's distance over the trail's length (resource 4, +16)
    uint idx0;    // +28
    uint wgt0;    // +32
    uint idx1;    // +36
    uint wgt1;    // +40
    uint dist;    // +44: the node's distance (its dword 7)
    uint tag;     // +48: the node's dword 1 << 16 | the batch
    uint trail;   // +52: the trail's dword 2 << 16 | the trail
};
static inline void dv_put(device uchar *r5, uint len5, uint at, thread const DvVertex &o) {
    dv_rst(r5, len5, 56u, at, 0u, dv_u(o.pos[0]));
    dv_rst(r5, len5, 56u, at, 4u, dv_u(o.pos[1]));
    dv_rst(r5, len5, 56u, at, 8u, dv_u(o.pos[2]));
    dv_rst(r5, len5, 56u, at, 12u, o.nrm);
    dv_rst(r5, len5, 56u, at, 16u, o.tan);
    dv_rst(r5, len5, 56u, at, 20u, dv_u(o.u));
    dv_rst(r5, len5, 56u, at, 24u, dv_u(o.v));
    dv_rst(r5, len5, 56u, at, 28u, o.idx0);
    dv_rst(r5, len5, 56u, at, 32u, o.wgt0);
    dv_rst(r5, len5, 56u, at, 36u, o.idx1);
    dv_rst(r5, len5, 56u, at, 40u, o.wgt1);
    dv_rst(r5, len5, 56u, at, 44u, o.dist);
    dv_rst(r5, len5, 56u, at, 48u, o.tag);
    dv_rst(r5, len5, 56u, at, 52u, o.trail);
}

// One exchange of the title's sorting network: the smaller key to the lower slot (i < j).
static inline void dv_order(threadgroup uint *key, threadgroup uint *ax, threadgroup uint *an, threadgroup uint *af, threadgroup uint *at, uint i, uint j) {
    uint ki = key[i], kj = key[j];
    if (kj < ki) {
        key[i] = kj;
        key[j] = ki;
        uint t = ax[i];
        ax[i] = ax[j];
        ax[j] = t;
        t = an[i];
        an[i] = an[j];
        an[j] = t;
        t = af[i];
        af[i] = af[j];
        af[j] = t;
        t = at[i];
        at[i] = at[j];
        at[j] = t;
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void cs_decal_trail_vertices(
    constant NativeArgs &args [[buffer(0)]],
    const device uchar *r0 [[buffer(1)]], // used[0]: matrices, 48 bytes (3 rows of 4 floats)
    const device uchar *r1 [[buffer(2)]], // used[1]: batch records, 1472 bytes; +172 the batch's first mesh record
    const device uchar *r2 [[buffer(3)]], // used[2]: mesh records, 120 bytes
    const device uchar *r3 [[buffer(4)]], // used[3]: 16-byte records; +8 a width
    const device uchar *r4 [[buffer(5)]], // used[4]: 284-byte records; +16 a length, +20 and +24 the width's scale
    device uchar *r5 [[buffer(6)]],       // used[5]: the vertices, 56 bytes; the dword at byte 12 counts them
    const device uchar *r6 [[buffer(7)]], // used[6]: trails, 200 bytes (a UAV the program only reads)
    const device uchar *r7 [[buffer(8)]], // used[7]: nodes, 32 bytes (a UAV the program only reads)
    device uchar *r8 [[buffer(9)]],       // used[8]: draw arguments, 16 bytes a batch
    XH_HEAP_PARAM(NcsHeapP, heap) [[buffer(10)]], // the view heap (after the 9 used resources); args.len[9] its bytes
    uint lid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    XH_HEAP_LOCAL(NcsHeapP, heap)
    // The console's LDS, as arrays: the live trails of the batch, one slot each.
    threadgroup uint lds_key[1024];   // LDS 0x0000: the trail's key (dword 1); 0xffffffff where no trail is
    threadgroup uint lds_x[1024];     // LDS 0x100c: the trail's dword 2 (its record in resource 4)
    threadgroup uint lds_n[1024];     // LDS 0x200c: its nodes
    threadgroup uint lds_f[1024];     // LDS 0x300c: its first node
    threadgroup uint lds_t[1024];     // LDS 0x400c: the trail's index
    threadgroup uint lds_base;        // LDS 0x1000: the batch's first vertex
    threadgroup atomic_uint lds_total; // LDS 0x1004: the batch's vertices
    // LDS 0x1008 (the count of live trails) is the sum of these: the live trails each console
    // wave found in its first and in its second pass (wave w: entries 2w and 2w + 1).
    threadgroup atomic_uint lds_wave[16];
    threadgroup uchar lds_sel[512];   // per thread: bit 0 its first trail is live, bit 1 its second

    const uint batch = gid.x;
    const uint wave = lid >> 6, lane = lid & 63u;

    // 0x34 - 0xe4: the keys start at 0xffffffff, the counters at 0. (The other arrays are not
    // set by the program; they are zeroed here so that nothing is read unset.)
    for (uint t = lid; t < 1024u; t += 512u) {
        lds_key[t] = DV_NONE;
        lds_x[t] = 0u;
        lds_n[t] = 0u;
        lds_f[t] = 0u;
        lds_t[t] = 0u;
    }
    if (lid == 0u) {
        lds_base = 0u;
        atomic_store_explicit(&lds_total, 0u, memory_order_relaxed);
        for (uint k = 0u; k < 16u; k++) atomic_store_explicit(&lds_wave[k], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 0xe8 - 0x2b8: each thread looks at trails lid and lid + 512. A trail is live for this
    // batch when bit 0 of its dword 0 is set and the low word of its dword 6 is the batch.
    uint sel = 0u, verts = 0u;
    uint t_key[2], t_x[2], t_first[2], t_nodes[2];
    for (uint pass = 0u; pass < 2u; pass++) {
        uint t = lid + 512u * pass;
        uint d0 = dv_rld(r6, args.len[6], 200u, t, 0u);
        uint d5 = dv_rld(r6, args.len[6], 200u, t, 20u);
        uint d6 = dv_rld(r6, args.len[6], 200u, t, 24u);
        t_key[pass] = dv_rld(r6, args.len[6], 200u, t, 4u);
        t_x[pass] = dv_rld(r6, args.len[6], 200u, t, 8u);
        t_first[pass] = dv_rld(r6, args.len[6], 200u, t, 16u) >> 5;
        t_nodes[pass] = d5 + 1u;
        if ((d0 & 1u) == 1u && (d6 & 0xffffu) == batch) {
            sel |= 1u << pass;
            verts += (d5 << 1) + (d5 << 2) + 6u;
            atomic_fetch_add_explicit(&lds_wave[2u * wave + pass], 1u, memory_order_relaxed);
        }
    }
    lds_sel[lid] = uchar(sel);
    atomic_fetch_add_explicit(&lds_total, verts, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The slots: wave by wave, a wave's first pass before its second, by lane within a pass
    // (the order the console gives when its waves reach the LDS counter in wave order).
    uint count = 0u, before = 0u, own_first = 0u;
    for (uint w = 0u; w < 8u; w++) {
        uint c0 = atomic_load_explicit(&lds_wave[2u * w], memory_order_relaxed);
        uint c1 = atomic_load_explicit(&lds_wave[2u * w + 1u], memory_order_relaxed);
        if (w < wave) before += c0 + c1;
        if (w == wave) own_first = c0;
        count += c0 + c1;
    }
    if (sel != 0u) {
        uint below0 = 0u, below1 = 0u;
        for (uint l = 0u; l < lane; l++) {
            uint s = lds_sel[(wave << 6) + l];
            below0 += s & 1u;
            below1 += s >> 1;
        }
        for (uint pass = 0u; pass < 2u; pass++) {
            if ((sel >> pass & 1u) == 0u) continue;
            uint slot = before + (pass == 0u ? below0 : own_first + below1);
            lds_key[slot] = t_key[pass];
            lds_x[slot] = t_x[pass];
            lds_n[slot] = t_nodes[pass];
            lds_f[slot] = t_first[pass];
            lds_t[slot] = lid + 512u * pass;
        }
    }

    // 0x2bc - 0x360: thread 0 takes the batch's vertices from the buffer's counter and writes
    // the batch's draw arguments.
    if (lid == 0u) {
        uint total = atomic_load_explicit(&lds_total, memory_order_relaxed);
        uint first = ncs_atomic_add(r5, args.len[5], 12u, total);
        lds_base = first;
        uint at = batch << 4;
        bool none = total == 0u;
        ncs_st(r8, args.len[8], at, total);
        ncs_st(r8, args.len[8], at | 4u, none ? 0u : 1u);
        ncs_st(r8, args.len[8], at | 8u, none ? 0u : first + 2u);
        ncs_st(r8, args.len[8], at | 12u, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 0x364 - 0x5ec: the slots in ascending key order, by the title's own network (a bitonic
    // sort over the next power of two, one exchange a thread a step). `count` is the same in
    // every thread, so every thread meets every barrier.
    if (count >= 2u) {
        uint size = count;
        if ((count & (count - 1u)) != 0u) size = 1u << ((32u - clz(count)) & 31u);
        const bool works = lid < (size >> 1);
        for (uint k = 2u; k <= size; k <<= 1) {
            if (works) {
                uint lo = (2u * lid) & ~(k - 1u);
                uint p = lid & ((k >> 1) - 1u);
                dv_order(lds_key, lds_x, lds_n, lds_f, lds_t, lo + p, lo + (k - 1u) - p);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = k >> 1; h >= 2u; h >>= 1) {
                uint d = h >> 1;
                if (works) {
                    uint i = ((2u * lid) & ~(h - 1u)) + (lid & (d - 1u));
                    dv_order(lds_key, lds_x, lds_n, lds_f, lds_t, i, i + d);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // 0x5f0 - 0x3dc8: the vertices. No thread needs another from here on.
    if (count == 0u) return;
    const uint mesh_first = dv_rld(r1, args.len[1], 1472u, batch, 172u);
    uint vfirst = lds_base;
    for (uint s = 0u; s < count; s++) {
        const uint nodes = lds_n[s];
        if (lid < nodes) {
            const uint x = lds_x[s], first = lds_f[s], trail = lds_t[s];
            const float fade = dv_f(dv_rld(r6, args.len[6], 200u, trail, 168u));
            const float span = dv_f(dv_rld(r4, args.len[4], 284u, x, 16u));
            const float w_add = dv_f(dv_rld(r4, args.len[4], 284u, x, 20u));
            const float w_mul = dv_f(dv_rld(r4, args.len[4], 284u, x, 24u));
            const float inv_length = 1.0f / span;
            const float w_scale = fma(w_mul, 1.0f - fade, w_add);
            const uint trail_tag = (x << 16) | trail;

            for (uint n = lid; n < nodes; n += 512u) {
                const uint node = n + first;
                const uint d0 = dv_rld(r7, args.len[7], 32u, node, 0u);
                const uint d1 = dv_rld(r7, args.len[7], 32u, node, 4u);
                const uint d2 = dv_rld(r7, args.len[7], 32u, node, 8u);
                const float b0 = dv_f(dv_rld(r7, args.len[7], 32u, node, 12u));
                const float b1 = dv_f(dv_rld(r7, args.len[7], 32u, node, 16u));
                const float b2 = dv_f(dv_rld(r7, args.len[7], 32u, node, 20u));
                const uint d6 = dv_rld(r7, args.len[7], 32u, node, 24u);
                const uint d7 = dv_rld(r7, args.len[7], 32u, node, 28u);
                // The quad to the next node is made unless this is the last node or the next
                // one starts anew (bit 17 of its dword 0).
                bool joins = false;
                if (n + 1u < nodes) joins = ((dv_rld(r7, args.len[7], 32u, (n + 1u) + first, 0u) >> 15) & 2u) == 0u;
                const bool starts = ((d0 >> 16) & 1u) == 1u;

                const uint inst = mesh_first + (d1 & 0xffffu);
                const uint w_rec = dv_rld(r2, args.len[2], 120u, inst, 8u);
                const uint mat_base = dv_rld(r2, args.len[2], 120u, inst, 20u);
                const float width = ncs_mul_legacy(dv_f(dv_rld(r3, args.len[3], 16u, w_rec, 8u)), w_scale);

                DvSurf sf;
                for (uint k = 0u; k < 3u; k++) {
                    sf.pos[k] = 0.0f;
                    sf.lift[k] = 0.0f;
                    sf.nrm[k] = 0.0f;
                    sf.tan[k] = 0.0f;
                }
                for (uint k = 0u; k < 9u; k++) sf.m[k] = 0.0f;
                for (uint k = 0u; k < 8u; k++) {
                    sf.idx[k] = 0u;
                    sf.wgt[k] = 0.0f;
                }
                if (mat_base != DV_NONE) {
                    dv_surface(sf, inst, mat_base, d1 >> 16, d2 & 0xffffu, d2 >> 16, b0, b1, b2, r0, args.len[0], r2, args.len[2], heap, args.len[9]);
                }

                // 0x3714: the trail's direction (the node's dword 6, 10:10:10) through the
                // blended matrix, crossed with the normal: the quad's side.
                const float dx = dv_dec10(d6), dy = dv_dec10(d6 >> 10), dz = dv_dec10(d6 >> 20);
                float px = sf.lift[0] + sf.pos[0];
                float py = sf.lift[1] + sf.pos[1];
                float pz = sf.lift[2] + sf.pos[2];
                const float wx = fma(sf.m[2], dz, fma(sf.m[1], dy, ncs_mul_legacy(sf.m[0], dx)));
                const float wy = fma(sf.m[5], dz, fma(sf.m[4], dy, ncs_mul_legacy(sf.m[3], dx)));
                const float wz = fma(sf.m[8], dz, fma(sf.m[7], dy, ncs_mul_legacy(sf.m[6], dx)));
                const float cy = fma(wx, sf.nrm[2], -ncs_mul_legacy(wz, sf.nrm[0]));
                const float cx = fma(wz, sf.nrm[1], -ncs_mul_legacy(wy, sf.nrm[2]));
                const float cz = fma(wy, sf.nrm[0], -ncs_mul_legacy(wx, sf.nrm[1]));
                const float cr = rsqrt(fma(cz, cz, fma(cx, cx, ncs_mul_legacy(cy, cy))));
                const float sx = ncs_mul_legacy(cx, cr);
                const float sy = ncs_mul_legacy(cy, cr);
                const float sz = ncs_mul_legacy(cr, cz);

                DvVertex o;
                o.nrm = (dv_unit10(sf.nrm[1]) << 10) + dv_unit10(sf.nrm[0]) + (dv_unit10(sf.nrm[2]) << 20);
                o.tan = ((dv_unit10(sf.tan[1]) << 10) + dv_unit10(sf.tan[0])) + (dv_unit10(sf.tan[2]) << 20) + 0x40000000u;
                o.idx0 = (sf.idx[0] & 0xffu) | ((sf.idx[1] & 0xffu) << 8) | ((sf.idx[2] & 0xffu) << 16) | (sf.idx[3] << 24);
                o.idx1 = (sf.idx[4] & 0xffu) | ((sf.idx[5] & 0xffu) << 8) | ((sf.idx[6] & 0xffu) << 16) | (sf.idx[7] << 24);
                o.wgt0 = 0u;
                o.wgt1 = 0u;
                for (uint k = 0u; k < 4u; k++) {
                    o.wgt0 |= dv_byte(ncs_mul_legacy(255.0f, dv_sat(sf.wgt[k]))) << (8u * k);
                    o.wgt1 |= dv_byte(ncs_mul_legacy(255.0f, dv_sat(sf.wgt[4u + k]))) << (8u * k);
                }
                o.v = ncs_mul_legacy(dv_f(d7), inv_length);
                o.dist = d7;
                o.tag = (d1 << 16) | batch;
                o.trail = trail_tag;

                // A node has 6 vertices; 2, 3 and 5 are its own edge. 0, 1 and 4 are the edge
                // of the node before: written by that node if it joins, by this one if it starts.
                const uint at = vfirst + (n << 2) + (n << 1);
                const float half_width = ncs_mul_legacy(0.5f, width);
                o.u = 0.0f;
                o.pos[0] = fma(sx, half_width, px);
                o.pos[1] = fma(sy, half_width, py);
                o.pos[2] = fma(sz, half_width, pz);
                dv_put(r5, args.len[5], at + 2u, o);
                dv_put(r5, args.len[5], at + 3u, o);
                if (starts) dv_put(r5, args.len[5], at, o);
                if (joins) dv_put(r5, args.len[5], at + 6u, o);
                o.u = 1.0f;
                o.pos[0] = fma(-sx, width, o.pos[0]);
                o.pos[1] = fma(-sy, width, o.pos[1]);
                o.pos[2] = fma(-sz, width, o.pos[2]);
                dv_put(r5, args.len[5], at + 5u, o);
                if (starts) {
                    dv_put(r5, args.len[5], at + 1u, o);
                    dv_put(r5, args.len[5], at + 4u, o);
                }
                if (joins) {
                    dv_put(r5, args.len[5], at + 7u, o);
                    dv_put(r5, args.len[5], at + 10u, o);
                }
                if (n + 512u < n) break; // (never with a sane node count)
            }
        }
        vfirst += (nodes << 1) + (nodes << 2);
    }
}
