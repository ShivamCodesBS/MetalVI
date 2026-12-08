// CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar 6d7fe7745ab9c6d8, written by hand for
// Metal's own ray structures (XH_GPU_RT=metal). Decoded from the title's program:
// analysis/decoded/work-rt/6d7fe774-part1.md (thread and ray setup, path A's far / near traversals
// TA1 / TA2, the material word and alpha test, the far result block), -part2.md (path B's TB1 /
// TB2, the layout, the sphere exits), -part3.md (the retries TA3 / TB3, the near result blocks)
// and -part4.md (the joint hit record at 0x9024, the last traversal T3 on t356, every store and
// atomic; its correction of part 1: v14..v18 are live). Offsets in comments are byte offsets in
// that program. Each of the program's seven traversal loops is one Metal query here.
//
// One thread group (32 threads, the console's wave; v0 = the thread index) is one entry of the
// group list t405: up to 32 pixels of t408. Wave-wide scalar decisions on uniform data (the mode
// s13 = b500 dword 0, b500 dwords 2 and 3, b17 words, the radius) are computed per thread.
// Nothing crosses lanes except the two bin histograms, which are one atomic add a lane here.
//
// What has no counterpart with a hardware query: the traversals' stacks in group memory and
// their iteration cap (b17 dword 107, s67). A query never runs out of steps, so no lane is ever
// "capped": every path the program takes for a capped lane is left out where it would be, and
// said so there.
//
// The triangle's geometric normal: the console rebuilds it after a hit from the leaf's vertices
// (part 1 0x1d98-0x2170, part 2 0x4938-0x4c78, part 3 0x74fc-0x7844, part 4 0x8b44-0x8e98),
// with the bottom level's quantisation (+60) and rotation table. Metal's query has no vertex
// positions: the host's structure builder attaches each triangle's object-space unit normal,
// normalize(cross(normalize(P0 - P2), normalize(P1 - P2))) in index order, as per-primitive data
// (rt_accel::PRIMITIVE_DATA_BYTES). That is the console's n before its instance transform; the
// leaf layout, the per-axis scale and the rotation tables (code bytes 0xbaa0 / 0xc3a0 / 0xcca0 /
// 0xd5a0) only undo the console's own leaf layout and are not needed. What follows them is kept:
// the instance's ObjectToWorld 3x3, the sign by front face, no renormalisation.

struct Args {
    // Root constants b500 dword 0 (the mode s13), dword 2 (s8), dword 3 (s9).
    uint rc0, rc2, rc3;
    // Typed views read with buffer_load_format_x: bytes and DXGI format (0: structured / raw).
    uint b405, f405, b408, f408;
    // Bytes of the views read with s_buffer_load / by byte; elements of the indexed ones.
    uint b16, b17, b12t, n339, b0, n347, n340, n341, n346, bb12, b13;
    // Typed views written with buffer_store_format_xyzw (elements of the format), u50 (8-byte
    // elements), the two histograms (words).
    uint n10, f10, n50, n41, f41, n43, f43, n42, n40;
    // The view heap's slot count, the instance counts of t355 and t354, the test hook's length
    // (0 in the title's dispatch).
    uint nheap, nmeta355, nmeta354, ndbg;
    uint pad;
};

// ---- Bounded loads and stores: past a view's end a load reads 0 and a store is dropped.
static inline uint ldc(const device uchar *p, uint bytes, uint byte) { return (ulong(byte) + 4ul <= ulong(bytes)) ? ld(p, byte) : 0u; }
static inline float ldcf(const device uchar *p, uint bytes, uint byte) { return as_type<float>(ldc(p, bytes, byte)); }
// Word `dw` of element `i` of a structured view of `stride` words.
static inline uint elem(const device uint *p, uint n, uint i, uint stride, uint dw) { return i < n ? p[i * stride + dw] : 0u; }
static inline void stt(device uchar *p, uint n, uint f, uint i, uint v) { if (i < n) store_format_x(p, f, i, v); }

// v_cvt_i32_f32: toward zero, clamped, NaN to 0.
static inline int cvt_i32(float x) { return isnan(x) ? 0 : int(clamp(x, -2147483648.0f, 2147483520.0f)); }
// The clamp output modifier: NaN to 0.
static inline float sat(float x) { return isnan(x) ? 0.0f : clamp(x, 0.0f, 1.0f); }
static inline float fconst(uint bits) { return as_type<float>(bits); }
// v_mad_u32_u24: the low 24 bits of both factors.
static inline uint mad_u24(uint a, uint b, uint c) { return (a & 0xffffffu) * (b & 0xffffffu) + c; }

#define C_4095   fconst(0x39800801u)  // 2.4420024e-4 (1 / 4095)
#define C_PULL   fconst(0x3a03126fu)  // 5.0000005e-4
#define C_10000  fconst(0x461c4000u)  // 10000.0
#define C_7      fconst(0x40e00000u)  // 7.0
#define C_M5     fconst(0xc0a00000u)  // -5.0
#define C_3      fconst(0x40400000u)  // 3.0
#define C_01     fconst(0x3dcccccdu)  // 0.1
#define C_1EM4   fconst(0x38d1b717u)  // 1.0e-4
#define C_2M24   fconst(0x33800000u)  // 2^-24
#define C_M2M24  fconst(0xb3800000u)  // -2^-24
#define C_025    fconst(0x3e800000u)  // 0.25
#define C_001    fconst(0x3c23d70au)  // 0.01
#define C_255    fconst(0x437f0000u)  // 255.0
#define C_1EM5   fconst(0x3727c5acu)  // 9.9999997e-6
#define C_0125   fconst(0x3e000000u)  // 0.125
#define C_500    fconst(0x43fa0000u)  // 500.0
#define C_65408  fconst(0x477f8000u)  // 65408.0
#define C_2M16   fconst(0x37800000u)  // 2^-16
#define C_2047   fconst(0x44ffe000u)  // 2047.0
#define C_M1000  fconst(0xc47a0000u)  // -1000.0

// The InstanceInclusionMask: s52 = readfirstlane(s13 == 2 ? 0xC5 : 0xD5) (0x430/0x46c), used by
// every primary and retry traversal (0xf30, 0x28c8, 0x3bc0, 0x5460, 0x6640, 0x7d70); T3 takes
// any mask bit (dw48 > 0x00ffffff, 0xa6e4).
constant uint MASK_A = 0xC5u;
constant uint MASK_B = 0xD5u;
constant uint MASK_T3 = 0xFFu;

// The alpha test's literal sampler {0, 0x00c00000, 0x18500000, 0} (0x8cc-0x8e0, 0xb54-0xb68,
// 0x3480-0x349c, 0x70d0, 0x8688; part 2 section 1): wrap, bilinear, mip linear (max LOD 12: the
// LOD computed here never exceeds it for a texture of <= 4096 texels). The tail's
// {0x92, 0x00c00000, 0x14000000, 0} (0x9748, part 4 UNSURE 3): clamp to edge, point, mip point.
constexpr sampler alpha_sampler(address::repeat, filter::linear, mip_filter::linear);
constexpr sampler point_sampler(address::clamp_to_edge, filter::nearest, mip_filter::nearest);

// The five textures the program reads as one float that may be depth views on Metal (t331
// linear depth, t59 the depth gathered for the screen test, t396 the previous depth, t101 and
// t102): one pipeline per combination, by these defines (the host's variant bits).
#ifdef D331
#define T331 depth2d<float>
#else
#define T331 texture2d<float>
#endif
#ifdef D59
#define T59 depth2d<float>
#else
#define T59 texture2d<float>
#endif
#ifdef D396
#define T396 depth2d<float>
#else
#define T396 texture2d<float>
#endif
#ifdef D101
#define T101 depth2d<float>
#else
#define T101 texture2d<float>
#endif
#ifdef D102
#define T102 depth2d<float>
#else
#define T102 texture2d<float>
#endif

// image_load outside the image: 0.
static inline uint uread(texture2d<uint> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)).x : 0u; }
static inline float fread_x(texture2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)).x : 0.0f; }
static inline float fread_x(depth2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : 0.0f; }
static inline float4 fread4(texture2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : float4(0.0f); }
// image_gather4_lz of the red channel (part 4 UNSURE 4: dmask 1).
static inline float4 gather_r(texture2d<float> t, float2 c) { return t.gather(point_sampler, c); }
static inline float4 gather_r(depth2d<float> t, float2 c) { return t.gather(point_sampler, c); }

// ---- The view heap (bindless: HEAP(idx << 5) = slot idx). A dword of the buffer view in slot
// `index` at `byte`: 0 past the heap, past the view, or for a slot that holds no buffer view.
// (A raw load at a byte that is not a multiple of 4 is assembled from bytes.)
static inline uint hld(HeapP heap, uint nheap, uint index, ulong byte) {
    if (index >= nheap) return 0u;
    const device uchar *p = heap[index].buffer;
    if (p == nullptr) return 0u;
    if (byte + 4ul > (heap[index].metadata & 0xfffffffful)) return 0u;
    if ((byte & 3ul) == 0ul) return ld(p, byte);
    return uint(p[byte]) | uint(p[byte + 1ul]) << 8 | uint(p[byte + 2ul]) << 16 | uint(p[byte + 3ul]) << 24;
}
// u16(a) of part 1 3.0: the 16-bit half of the dword at (a & 0x7ffffffc) that bit 1 of a picks.
static inline uint hld16(HeapP heap, uint nheap, uint index, uint a) {
    uint w = hld(heap, nheap, index, ulong(a & 0x7ffffffcu));
    return ((a >> 1) & 1u) == 1u ? (w >> 16) : (w & 0xffffu);
}

// Same 24-byte `IRDescriptorTableEntry` layout as `HeapEntry`, viewing slot `entry[1]` as a
// `texture_buffer<uint>` when bit 63 of `metadata` is set (`heaps::Mirror` typed buffer views).
struct HeapEntryTbuf {
    const device uchar *buffer;
    texture_buffer<uint> tbuf;
    ulong metadata;
};

// `buffer_load_format_x idxen` on a bindless heap buffer view: when `metadata` bit 63 is set,
// `heaps::Mirror` populated a Metal `texture_buffer` whose width is `first + view_elements`
// (`first = (metadata >> 32) & 0xff`, `byte_len = metadata & 0xffffffff`), so we derive the
// exact element byte width (2 for R16_UINT, 1 for R8_UINT, 4 for 32-bit/structured/raw views)
// and read straight from `buffer` without assuming 4 bytes per element.
static inline uint hld_fmt_x(HeapP heap, uint nheap, uint index, uint elem) {
    if (index >= nheap) return 0u;
    const device uchar *p = heap[index].buffer;
    if (p == nullptr) return 0u;
    ulong meta = heap[index].metadata;
    uint byte_len = uint(meta & 0xfffffffful);
    uint stride = 4u;
    if ((meta >> 63) != 0ul) {
        uint first = uint((meta >> 32) & 0xfful);
#ifdef XH_DIRECT_HEAP
        uint w = heap.tex_as<texture_buffer<uint>>(index).get_width();
#else
        const device HeapEntryTbuf *tb = reinterpret_cast<const device HeapEntryTbuf *>(heap);
        uint w = tb[index].tbuf.get_width();
#endif
        if (w > first) {
            uint elems = w - first;
            uint s = byte_len / elems;
            if (s == 1u || s == 2u || s == 4u) stride = s;
        }
    }
    ulong at = ulong(elem) * ulong(stride);
    if (at + ulong(stride) > ulong(byte_len)) return 0u;
    if (stride == 2u) return uint(p[at]) | (uint(p[at + 1ul]) << 8);
    if (stride == 1u) return uint(p[at]);
    if ((at & 3ul) == 0ul) return ld(p, at);
    return uint(p[at]) | (uint(p[at + 1ul]) << 8) | (uint(p[at + 2ul]) << 16) | (uint(p[at + 3ul]) << 24);
}

// t339: material records, 116 bytes (29 words) an element; idxen past the records reads 0.
static inline uint mat(const device uint *t339, uint n339, uint r, uint dw) { return elem(t339, n339, r, 29u, dw); }

// The instance records (rt_common.metal), bounded by the instance count.
static inline uint inst_dw48(const device InstanceMeta *m, uint n, uint i) { return i < n ? m[i].id_mask : 0u; }
static inline uint inst_dw52(const device InstanceMeta *m, uint n, uint i) { return i < n ? m[i].contribution_flags : 0u; }

// ---- What a traversal decides its non-opaque candidates with.
struct Ctx {
    HeapP heap;
    uint nheap;
    const device uint *t339;
    uint n339;
    bool aflag;       // v28 == -1 (part 1 C): alpha-test non-opaque candidates
    uint budget;      // v19: alpha failures a ray may pay for
    float k;          // v20: the LOD distance factor
    thread uint *sc;
};

// The triangle's three vertex indices from the heap buffer IB (the cluster scheme; part 1 3.0
// 0x1520-0x1780, part 2 section 5 0x4040-0x42a0, part 4 9.2 0xad78-0xafe8).
static uint3 cluster_tri(HeapP heap, uint nheap, uint IB, uint prim) {
    uint h0 = hld(heap, nheap, IB, 0ul), h1 = hld(heap, nheap, IB, 4ul);    // buffer_load_dwordx2, no index
    uint base = ((h0 << 4) & 0x001ffff0u) | 12u;                            // 0x1544
    uint W = hld(heap, nheap, IB, ulong(base + (prim << 2)));                // 0x1550/0x1578
    uint r = (W >> 17) & 0x7ff0u;                                            // 0x1590/0x159c
    uint G0 = hld(heap, nheap, IB, ulong(r + 12u)), G1 = hld(heap, nheap, IB, ulong(r + 16u));   // 0x15c8 offset:12
    uint X = ((G0 << 2) & 0x10000u) | (G1 & 0xffffu);                        // 0x15e0-0x15f8
    uint ib = base + (h1 << 2) + (X << 1);                                   // 0x160c v_add3_u32
    uint iA = hld16(heap, nheap, IB, ib + ((W << 1) & 0xfeu));               // 0x161c
    uint iB = hld16(heap, nheap, IB, ib + ((W >> 6) & 0xfeu));               // 0x1688
    uint iC = hld16(heap, nheap, IB, ib + ((W >> 13) & 0xfeu));              // 0x1700
    return uint3(iA, iB, iC);
}

// UV(i) from the heap buffer VB: two floats (fmt 2) or 16_16_SNORM times VB's dword 31
// (v_mul_f32, IEEE) (0x17bc-0x18a0, 0x42dc-0x43b8).
static float2 uv_at(HeapP heap, uint nheap, uint VB, uint i, uint fmt, uint stride, uint vbase) {
    uint ad = mad_u24(i, stride, vbase);
    if (fmt == 2u) return float2(as_type<float>(hld(heap, nheap, VB, ulong(ad))), as_type<float>(hld(heap, nheap, VB, ulong(ad) + 4ul)));
    float sc = as_type<float>(hld(heap, nheap, VB, 124ul));                  // offset:124
    uint w = hld(heap, nheap, VB, ulong(ad));                                // tbuffer_load_format_xy 16_16_SNORM
    float x = fmax(float(as_type<short>(ushort(w & 0xffffu))) / 32767.0f, -1.0f);
    float y = fmax(float(as_type<short>(ushort(w >> 16))) / 32767.0f, -1.0f);
    return float2(x * sc, y * sc);
}

// The alpha of a candidate (part 1 3.0 ALPHA_TEST from rec2 on; part 2 section 5 ALPHA_PASS),
// `Ow` the traversal's world origin and `t` measured from it (the retries' O' and t: part 3).
// `type3`: path A's LOD 3 for a material of type 3 (g0 & 7 == 3); path B has no such case.
static float alpha_of(thread const Ctx &c, uint rec, uint prim, float bi, float bj, float t, float3 Ow, bool type3) {
    uint g0 = mat(c.t339, c.n339, rec, 0u), g1 = mat(c.t339, c.n339, rec, 1u);
    uint g3 = mat(c.t339, c.n339, rec, 3u), g4 = mat(c.t339, c.n339, rec, 4u), g13 = mat(c.t339, c.n339, rec, 13u);
    float g17 = as_type<float>(mat(c.t339, c.n339, rec, 17u)), g18 = as_type<float>(mat(c.t339, c.n339, rec, 18u));
    float g19 = as_type<float>(mat(c.t339, c.n339, rec, 19u)), g20 = as_type<float>(mat(c.t339, c.n339, rec, 20u));
    float w = (1.0f - bi) - bj;                                              // 0x14e4/0x14f8
    uint3 ix = cluster_tri(c.heap, c.nheap, g3, prim);
    bool flip = ((g1 >> 6) & 1u) == 1u;                                      // 0x1754-0x1784
    uint i0 = flip ? ix.z : ix.x, i1 = ix.y, i2 = flip ? ix.x : ix.z;        // 0x1788/0x178c
    // VB = HEAP(g4 << 5): the console takes the first active lane's descriptor (readfirstlane,
    // no waterfall: part 1 UNSURE 6); the thread's own here.
    uint vh = hld(c.heap, c.nheap, g4, 12ul);                                // offset:12
    uint vbase = (vh >> 7) & 0x01fffffcu, vstride = (vh >> 3) & 60u, fmt = vh & 15u;   // 0x17a0-0x17b4
    float2 uv0 = uv_at(c.heap, c.nheap, g4, i0, fmt, vstride, vbase);
    float2 uv1 = uv_at(c.heap, c.nheap, g4, i1, fmt, vstride, vbase);
    float2 uv2 = uv_at(c.heap, c.nheap, g4, i2, fmt, vstride, vbase);
    float u = bi * uv1.x;  u = u + w * uv0.x;  u = u + bj * uv2.x;          // 0x18b4/0x18c8/0x18d8
    float v = bi * uv1.y;  v = v + w * uv0.y;  v = v + bj * uv2.y;          // 0x18b8/0x18cc/0x18dc
    u = g17 * u + g19;  v = g18 * v + g20;                                   // 0x18e4/0x18ec
    float on = Ow.y * Ow.y;  on = on + Ow.x * Ow.x;  on = on + Ow.z * Ow.z;  // 0x18ac/0x18c4/0x18d4
    on = sqrt(on);                                                           // 0x18e0
    float dl = on * 0.0f + 0.0f;  dl = dl + (0.0f + c.k) * t;                // 0x18f4/0x18fc
    // TX = HEAP(g13 << 5). A slot past the heap, or one that holds no 2D texture (a buffer view,
    // or a typed buffer's texture-buffer view, metadata bit 63) reads alpha 0.
    if (!(g13 < c.nheap) || (c.heap[g13].metadata >> 63) != 0ul || is_null_texture(c.heap[g13].texture)) return 0.0f;
    texture2d<float> tx = c.heap[g13].texture;
    // The console reads width / height / base level from the image descriptor (0x191c-0x1994;
    // part 1 UNSURE 5: height and base level are the LAST waterfall group's, per thread here).
    // Metal's view is the title's view from its base level on: its level-0 size is the
    // console's (W >> base level, H >> base level), base level 0.
    float mw = float(int(tx.get_width())), mh = float(int(tx.get_height())); // 0x19ac-0x19c8
    float l1 = max(0.0f, log2(dl + dl) + C_7);                               // 0x19b8-0x19e8
    float l2 = max(0.0f, (log2(min(mw, mh)) + -1.0f) + C_M5);                // 0x19d8-0x19f8
    float lod = (type3 && (g0 & 7u) == 3u) ? C_3 : min(l1, l2);              // 0x19fc/0x1a00
    // The entry's min-LOD clamp (the host's: the title view's clamp, the first resident level)
    // is honoured, as the converter's shaders do.
    lod = max(lod, as_type<float>(uint(c.heap[g13].metadata & 0xfffffffful)));
    return tx.sample(alpha_sampler, float2(u, v), level(lod)).w;             // 0x1a30 dmask 0x8
}

// Path A's ALPHA_TEST (part 1 3.0, TA1 0x13a0-0x1a78, TA2 0x2e60-0x3548, TA3 0x6ab0-0x718c):
// true = commit. A failure adds 1 to the ray's count, or the whole budget for a type-3 material.
static bool alpha_test_A(thread const Ctx &c, uint dw48, uint dw52, uint geo, uint prim, float bi, float bj, float t, float3 Ow, thread uint &fails) {
    if (((dw48 >> 23) & 1u) == 0u) return true;                              // 0x13c4-0x13cc: InstanceID bit 23
    c.sc[13] += 1u;
    uint rec2 = (dw52 & 0x3fffu) + geo;                                      // 0x13d8-0x1444 (14 bits; ok: always here)
    float alpha = alpha_of(c, rec2, prim, bi, bj, t, Ow, true);
    if (C_01 <= alpha) {                                                     // 0x1a54 (NaN: reject)
        c.sc[14] += 1u;
        return true;
    }
    fails += ((mat(c.t339, c.n339, rec2, 0u) & 7u) == 3u) ? c.budget : 1u;   // 0x1a4c/0x1a5c/0x1a68
    return false;
}

// Path B's ALPHA_PASS (part 2 section 5; TB1 0x3f68-0x4568, TB2 0x5808-0x5e28, TB3 0x8118-0x8730):
// the reference is t339 dword 21, no InstanceID gate, no type-3 LOD.
static bool alpha_pass_B(thread const Ctx &c, uint rec, uint prim, float bi, float bj, float t, float3 Ow) {
    c.sc[13] += 1u;
    float ref = as_type<float>(mat(c.t339, c.n339, rec, 21u));               // offset 84
    float alpha = alpha_of(c, rec, prim, bi, bj, t, Ow, false);
    bool ok = alpha >= ref;                                                  // 0x4558 (NaN: false)
    if (ok) c.sc[14] += 1u;
    return ok;
}

// ---- What the traversals record about the candidates they do not commit (per traversal
// tables: part 1 3.1.6 / 3.2.6, part 2 3.6 / 6.2.6, part 3 2.6 / 4.6).
struct Side {
    float t200;  uint id200;   // nearest M & 0x200 candidate: t, InstanceID & 0x3ff (31 = none)
    float t800;  uint id800;   // nearest M & 0x800 candidate: t, (InstanceID & 0x3ff) + 1 (0 = none)
    float t1000;               // smallest t of the M & 0x1000 candidates (path A)
    float t3c;                 // nearest M & 0x3c000 candidate's t
    uint packed;               // the packed 0x3c000 record
    uint fails;                // the alpha failure count
};
static inline Side side_init() {
    Side s;
    s.t200 = C_10000; s.id200 = 31u; s.t800 = C_10000; s.id800 = 0u;
    s.t1000 = C_10000; s.t3c = C_10000; s.packed = 0u; s.fails = 0u;
    return s;
}

// Which traversal: path A's test order and alpha test, and the records it keeps.
#define TR_A     1u    // path A: M tested 0x1000, 0x800, 0x3c000, 0x200; rec 24-bit; ALPHA_TEST
#define TR_R200  2u    // keeps the nearest 0x200 candidate
#define TR_R800  4u    // keeps the nearest 0x800 candidate
#define TR_R1000 8u    // keeps the smallest 0x1000 t
#define TR_PACK  16u   // builds the packed 0x3c000 record
#define TR_R3C   32u   // keeps the (dead) nearest 0x3c000 t only
// TA1 (far): A, 0x200 (v34/v40), 0x3c000 dead (v36).                         part 1 3.1.6
// TA2 (near): A, 0x1000 (v27), 0x800 (v30/v31), packed (v36/v22), 0x200 (v40/v45). part 1 3.2.6
// TA3 (retry): A, 0x1000, 0x800, 0x3c000 dead; 0x200 not recorded.            part 3 2.6
// TB1 (far): 0x200 (v27/v38), 0x3c000 dead.                                  part 2 3.6
// TB2 (near): 0x200 (v39/v43), 0x800 (v31/v30), packed (v35/v22).             part 2 6.2.6
// TB3 (retry): 0x800 only (0x3c000 dead; 0x200 not recorded).                part 3 4.6
#define K_TA1 (TR_A | TR_R200 | TR_R3C)
#define K_TA2 (TR_A | TR_R200 | TR_R800 | TR_R1000 | TR_PACK)
#define K_TA3 (TR_A | TR_R800 | TR_R1000 | TR_R3C)
#define K_TB1 (TR_R200 | TR_R3C)
#define K_TB2 (TR_R200 | TR_R800 | TR_PACK)
#define K_TB3 (TR_R800 | TR_R3C)

// What a committed triangle gives (native-tracers.md section 4) and the world geometric normal
// of the result blocks: n (the per-primitive data) through the instance's ObjectToWorld 3x3
// (rows a0..a2, a4..a6, a8..a10: world.x = a0 nx + a1 ny + a2 nz, mul then mac, mac), times +1
// for a front face (HitKind 0xFE) and -1 for a back face, not renormalised (0x2114-0x2164,
// 0x4cb0-0x4d08, 0x787c-0x78d8, 0x8ed0-0x8f2c).
struct Hit {
    bool hit;
    float t;
    uint inst;      // instance_id = InstanceIndex (instance dword +112)
    uint geo;       // GeometryIndex (leaf dw48 >> 8)
    uint prim;      // the leaf's primitive index (+52 / +56)
    bool front;
    float2 bary;    // the hardware's i, j: Metal's barycentric (x, y) (part 1 3.1.8)
    float3 nw;      // world normal x, y, z (v47, v46, v45)
};

template <typename Q>
static inline float current_extent(thread Q &q, float tmax) {
    return q.get_committed_intersection_type() == intersection_type::triangle ? q.get_committed_distance() : tmax;
}

template <typename Q>
static Hit committed_hit(thread Q &q, float tmax) {
    Hit h;
    h.hit = false; h.t = tmax; h.inst = 0u; h.geo = 0u; h.prim = 0u; h.front = false; h.bary = float2(0.0f); h.nw = float3(0.0f);
    if (q.get_committed_intersection_type() != intersection_type::triangle) return h;
    float t = q.get_committed_distance();
    // (Metal's range includes its end; the console's t-max is exclusive.)
    if (!(t < tmax)) return h;
    h.hit = true;
    h.t = t;
    h.inst = q.get_committed_instance_id();
    h.geo = q.get_committed_geometry_id();
    h.prim = q.get_committed_primitive_id();
    h.front = q.is_committed_triangle_front_facing();
    h.bary = q.get_committed_triangle_barycentric_coord();
    // The console's "ok && k < 4" (both pointers set, a triangle of the leaf) holds for every
    // triangle a query commits.
    float3 n = float3(*(const device packed_float3 *)q.get_committed_primitive_data());
    float4x3 m = q.get_committed_object_to_world_transform();               // m[column][row]
    float s = h.front ? 1.0f : -1.0f;
    float wx = n.x * m[0][0];  wx = wx + m[1][0] * n.y;  wx = wx + m[2][0] * n.z;
    float wy = n.x * m[0][1];  wy = wy + m[1][1] * n.y;  wy = wy + m[2][1] * n.z;
    float wz = n.x * m[0][2];  wz = wz + m[1][2] * n.y;  wz = wz + m[2][2] * n.z;
    h.nw = float3(s * wx, s * wy, s * wz);
    return h;
}

// ---- One primary or retry traversal: ray (O, D) over [0, tmax), mask `mask`, back faces culled
// (the loops' constant 1, instance flags honoured: rt_accel's instance options), closest hit
// (the extent shrinks to each commit, the search never ends early). Opaque triangles (geometry
// bit 0 with the instance's FORCE_(NON_)OPAQUE: what rt_accel builds Metal's opacity from) are
// committed by Metal; non-opaque ones are decided here by M and the alpha gate.
static Hit trace(instance_acceleration_structure tlas, const device InstanceMeta *meta, uint nmeta, uint mask,
                 float3 O, float3 D, float tmax, uint kind, thread Side &s, thread const Ctx &c)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::back);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(O, D, 0.0f, tmax), tlas, mask, p);
    const bool A = (kind & TR_A) != 0u;
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        // t-min 0 inclusive, t-max exclusive (e.g. 0x113c/0x114c; NaN t: UNSURE 4, never from a query).
        if ((0.0f > t) || (t >= current_extent(q, tmax))) continue;
        uint inst = q.get_candidate_instance_id();
        uint geo = q.get_candidate_geometry_id();
        uint dw48 = inst_dw48(meta, nmeta, inst), dw52 = inst_dw52(meta, nmeta, inst);
        // rec: path A (dw52 & 0xffffff) + geo (part 1 3.0; TA3 0x6910), path B (dw52 & 0x3fff) +
        // geo (0x3e84/0x3e90, 0x5730, 0x8034; part 2 UNSURE 10). (ok: always.)
        uint rec = (A ? (dw52 & 0x00ffffffu) : (dw52 & 0x3fffu)) + geo;
        uint M = mat(c.t339, c.n339, rec, 0u);
        c.sc[11] += 1u;
        bool want = false;
        bool r3c = false;
        if (A) {
            if ((M & 0x1000u) != 0u) {
                if ((kind & TR_R1000) != 0u) s.t1000 = min(s.t1000, t);                  // 0x2e28 / 0x6a78
            } else if ((M & 0x800u) != 0u) {
                if ((kind & TR_R800) != 0u && t < s.t800) { s.id800 = (dw48 & 0x3ffu) + 1u; s.t800 = t; }   // 0x2dbc / 0x6a24
            } else if ((M & 0x3c000u) != 0u) {
                r3c = true;
            } else if ((M & 0x200u) != 0u) {
                if ((kind & TR_R200) != 0u && t < s.t200) { s.t200 = t; s.id200 = dw48 & 0x3ffu; }       // 0x12c0 / 0x2c50
            } else {
                want = true;
            }
        } else {
            if ((M & 0x200u) != 0u) {
                if ((kind & TR_R200) != 0u && t < s.t200) { s.t200 = t; s.id200 = dw48 & 0x3ffu; }       // 0x45f4 / 0x5fb4
            } else if ((M & 0x800u) != 0u) {
                if ((kind & TR_R800) != 0u && t < s.t800) { s.t800 = t; s.id800 = (dw48 & 0x3ffu) + 1u; } // 0x5f4c / 0x8794
            } else if ((M & 0x3c000u) != 0u) {
                r3c = true;
            } else {
                want = true;
            }
        }
        if (r3c) {
            if ((kind & TR_PACK) != 0u) {
                // 0x2cb8-0x2d94 / 0x5e58-0x5f24: bit 31 from any such candidate with M & 0x20000
                // (UNSURE 11 of part 1: which ones the query meets, in its order); the nearest
                // one without 0x20000 gives the record.
                uint b17 = M & 0x20000u;
                uint v = (b17 << 14) | s.packed;
                if (t < s.t3c) {
                    if (b17 == 0u) {
                        uint prim = q.get_candidate_primitive_id();
                        v = (v & 0x80000000u) | rec;                                         // v_and_or_b32 (rec not masked)
                        v = v | ((prim << 15) & 0x7fff8000u) | 0x00004000u;                  // v_or3_b32
                    }
                    s.t3c = t;
                }
                s.packed = v;
            } else if ((kind & TR_R3C) != 0u) {
                if (t < s.t3c) s.t3c = t;                                                    // dead (reset before use)
            }
        }
        if (want) {
            float2 b = q.get_candidate_triangle_barycentric_coord();
            uint prim = q.get_candidate_primitive_id();
            if (A) {
                // 0x1374-0x1384 / 0x2e34 / 0x6a84-0x6aac: tested only with alpha testing on and
                // failures < budget (unsigned); else committed untested.
                if (c.aflag && s.fails < c.budget) want = alpha_test_A(c, dw48, dw52, geo, prim, b.x, b.y, t, O, s.fails);
            } else {
                // 0x3f48-0x3f5c / 0x57e8 / 0x80f8: !(v34 >= v19 || alpha disabled).
                if (!(s.fails >= c.budget || !c.aflag)) {
                    want = alpha_pass_B(c, rec, prim, b.x, b.y, t, O);
                    if (!want) s.fails += 1u;                                                // 0x4564 / 0x5e28 / 0x8730
                }
            }
        }
        if (want) {
            q.commit_triangle_intersection();
            c.sc[12] += 1u;
        }
    }
    // (The capped lanes, v33 == -1 / v32 == -1 / count >= s67, never happen: left out.)
    return committed_hit(q, tmax);
}

// ---- T3 (part 4 section 8, 0xa244-0xab48): t356 from O exactly, [0, 10000), mask 0xFF, no face
// culled (constant 0, 0xa850), opacity forced non-opaque (0xa854). A front-facing candidate only
// lowers the nearest front t (v13); a back-facing one is committed (the closest back face: v12).
static bool trace_t3(instance_acceleration_structure tlas, float3 O, float3 D, thread float &tB, thread float &tF, thread uint *sc)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::none);
    p.set_opacity_cull_mode(opacity_cull_mode::none);
    p.force_opacity(forced_opacity::non_opaque);
    p.accept_any_intersection(false);
    intersection_query<instancing, triangle_data> q;
    tB = C_10000;
    tF = C_10000;
    bool back = false;
    q.reset(ray(O, D, 0.0f, C_10000), tlas, MASK_T3, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        if ((0.0f > t) || (t >= tB)) continue;                                   // 0xa8e4, 0xa8f4
        if (q.is_candidate_triangle_front_facing()) {
            tF = min(tF, t);                                                     // 0xa954/0xa964
        } else {
            tB = t;                                                              // 0xa968-0xa978
            back = true;
            q.commit_triangle_intersection();
            sc[17] += 1u;
        }
    }
    // (The capped flag v52 == -1 never happens: left out.)
    return back;
}

// The four cells of an x column of the 2 x 2 x 2 neighbourhood, in the program's order
// (0x9258, 0x9300, 0x939c, 0x942c): (y, z) offsets.
constant int2 CELLS[4] = { int2(0, 0), int2(0, 1), int2(1, 0), int2(1, 1) };

// Grid B (t12 records 0x634 + 16 L / 0x690 + 16 L, count 0x730, dims 0x58c / 0x590): the cell
// of the 2 x 2 x 2 neighbourhood of P with the best score, its index in `idx`. `up`: the
// water-plane score sat(+Z component of the cell direction) (part 4 section 3); else the
// direction against the ray, sat(-R . dir) (section 7). Fused arithmetic as the decode has it.
static bool grid_b(const device uchar *t12, uint b12, float3 P, bool up, float3 R, thread uint &idx)
{
    uint L = 0u;
    float cx, cy, cz;
    for (;;) {                                                                   // 0x90e8-0x91b4 / 0x9d88-0x9e54
        float4 g = float4(ldcf(t12, b12, 0x634u + 16u * L), ldcf(t12, b12, 0x638u + 16u * L),
                          ldcf(t12, b12, 0x63cu + 16u * L), ldcf(t12, b12, 0x640u + 16u * L));
        float gz = ldcf(t12, b12, 0x690u + 16u * L);
        cx = fma(g.w, P.x, g.x); cy = fma(g.w, P.y, g.y); cz = fma(gz, P.z, g.z);
        bool out = (fabs(cx) >= 1.0f) || (fabs(cy) >= 1.0f) || (fabs(cz) >= 1.0f);
        if (!(out && ((ldc(t12, b12, 0x730u) - 1u) > L))) break;                 // s_cmp_gt_u32 (unsigned)
        L++;
    }
    if (1.0f < fabs(cx) || 1.0f < fabs(cy) || 1.0f < fabs(cz)) return false;    // 0x91bc-0x91dc (strict)
    uint NXY = ldc(t12, b12, 0x58cu), NZ = ldc(t12, b12, 0x590u);
    float fZ = float(NZ), fXY = float(NXY);
    float ux = fma(cx, 0.5f, 0.5f), uy = fma(cy, 0.5f, 0.5f), uz = fma(cz, 0.5f, 0.5f);
    int zb = cvt_i32(fma(fZ, uz, -0.5f)), xb = cvt_i32(fma(fXY, ux, -0.5f)), yb = cvt_i32(fma(fXY, uy, -0.5f));
    float zv = lmul(fZ, uz), xv = lmul(fXY, ux), yv = lmul(fXY, uy);
    float best = 0.0f;
    int bx = -1, by = -1, bz = -1;
    for (int xo = 0; xo < 2; xo++) {
        for (int k = 0; k < 4; k++) {
            int x = xb + xo, y = yb + CELLS[k].x, z = zb + CELLS[k].y;
            if (uint(x) >= NXY || uint(y) >= NXY || uint(z) >= NZ) continue;     // unsigned
            if (!(-1 < (x | y | z))) continue;
            float dy = (0.5f - yv) + float(y), dx = (0.5f - xv) + float(x), dz = (0.5f - zv) + float(z);
            float r = rsqrt(fma(dz, dz, fma(dx, dx, lmul(dy, dy))));
            float sc;
            if (up) {
                sc = sat(lmul(r, dz));                                           // 0x92d4
            } else {
                float nx = lmul(r, dx), ny = lmul(r, dy), nz = lmul(r, dz);      // 0x9f74-0x9f7c
                sc = sat(fma(nz, -R.z, fma(-R.x, nx, lmul(-R.y, ny))));          // 0x9f80-0x9f90
            }
            if (sc > best) { bx = x; by = y; bz = z; }                           // strict: the first max wins
            best = max(sc, best);
        }
    }
    if (bx == -1) return false;
    uint Lu = cvt_u32(float(L));                                                 // 0x94c8/0x94e4 (identity)
    idx = uint(bz) + NZ * uint(by) + (NZ * uint(bx)) * NXY + ((NXY * Lu) * NXY) * NZ;   // 0x94cc-0x9510 (wraps)
    return true;
}

// The colour word of part 4 9.1 / 9.3 (DEC): bits 0 / 9 / 18 signs, 1-8 / 10-17 / 19-26
// magnitudes (times 2), bits 27-31 the shared exponent.
static inline float3 dec_mag(uint c) { return float3(float(c & 0x1feu), float((c >> 9) & 0x1feu), float((c >> 18) & 0x1feu)); }
static inline float3 dec_sgn(uint c) { return float3((c & 1u) ? -1.0f : 1.0f, ((c >> 9) & 1u) ? -1.0f : 1.0f, ((c >> 18) & 1u) ? -1.0f : 1.0f); }
static inline float dec_exp(uint c) { return exp2(float(int(c >> 27) - 24)); }

// Counters for the host's report line (see rt_vbuffer.rs `stats_line`).
#define S_LANES 0
#define S_TRACED 1
#define S_PATH_A 2
#define S_PATH_B 3
#define S_FAR 4
#define S_FAR_HIT 5
#define S_NEAR 6
#define S_NEAR_HIT 7
#define S_RETRY 8
#define S_RETRY_HIT 9
#define S_NOT_FINITE 10
#define S_SCREEN 15
#define S_T3 16
#define S_T3_FLAG 18
#define S_U41_RAY 19
#define S_U41_SCREEN 20
#define S_U43 21
#define S_U32 22
#define S_U36 23
#define S_U38 24
#define S_U10_WATER 25
#define S_U10_GRID 26
#define S_U50 27
#define S_U42 28
#define S_U40 29

kernel void cs_raytrace_vbuffer(
    instance_acceleration_structure t355 [[buffer(0)]],    // FAR top level (T5 dword 8)
    instance_acceleration_structure t354 [[buffer(1)]],    // NEAR top level (T5 dword 32)
    instance_acceleration_structure t356 [[buffer(2)]],    // T3's top level (T5 dword 56)
    const device InstanceMeta *meta355 [[buffer(3)]],
    const device InstanceMeta *meta354 [[buffer(4)]],
    const device uchar *t405 [[buffer(5)]],                // group headers (T5 dword 16, typed)
    const device uchar *t408 [[buffer(6)]],                // packed pixels (T5 dword 24, typed)
    const device uchar *t16 [[buffer(7)]],                 // view constants (T5 dword 48)
    const device uchar *b17 [[buffer(8)]],                 // constants (T4 dword 1032)
    const device uchar *t12 [[buffer(9)]],                 // radius, grid B (T4 dword 200)
    const device uint *t339 [[buffer(10)]],                // material records, 29 words (T4 dword 144)
    const device uchar *b0 [[buffer(11)]],                 // constants (T5 dword 168)
    const device uint *t347 [[buffer(12)]],                // water heights (T4 dword 160)
    const device uint *t340 [[buffer(13)]],                // near instance records, 16 words (T5 dword 40)
    const device uint *t341 [[buffer(14)]],                // far instance records, 16 words (T5 dword 0)
    const device uint *t346 [[buffer(15)]],                // object records, 17 words (T4 dword 8)
    const device uchar *b12 [[buffer(16)]],                // constants (T4 dword 1056)
    const device uchar *t13 [[buffer(17)]],                // frame constants (T4 dword 224)
    device uchar *u10 [[buffer(18)]],                      // grid B marks (T5 dword 96, typed)
    device uint *u50 [[buffer(19)]],                       // object marks, 2 words (T5 dword 104)
    device uchar *u41 [[buffer(20)]],                      // ray records, 3 a pixel (T5 dword 128, typed)
    device uchar *u43 [[buffer(21)]],                      // packed 0x3c000 records (T5 dword 112, typed)
    device atomic_uint *u42 [[buffer(22)]],                // list A histogram (T5 dword 88)
    device atomic_uint *u40 [[buffer(23)]],                // list B histogram (T5 dword 120)
    XH_HEAP_PARAM(HeapP, heap) [[buffer(24)]],           // the ResourceHeap (user data 10)
    constant Args &a [[buffer(25)]],
    device atomic_uint *stats [[buffer(26)]],
    // A test hook, length 0 in the title's dispatch: the world normal of record p (x, y, z, 1 if
    // the lane has a hit record) at p = the record index.
    device float4 *dbg [[buffer(27)]],
    texture2d<uint> u37 [[texture(0)]],                    // VBuffer word (T5 dword 160)
    T331 t331 [[texture(1)]],                              // linear depth (T5 dword 80)
    T59 t59 [[texture(2)]],                                // depth for the screen test (T4 dword 752)
    texture2d<float> t410 [[texture(3)]],                  // screen normals (T5 dword 72)
    texture2d<float> t212 [[texture(4)]],                  // motion vectors (T4 dword 528)
    T396 t396 [[texture(5)]],                              // previous linear depth (T5 dword 64)
    T101 t101 [[texture(6)]],                              // (T4 dword 1000)
    T102 t102 [[texture(7)]],                              // (T4 dword 608)
    texture2d<uint, access::write> u38 [[texture(8)]],     // surface colour (T5 dword 136)
    texture2d<float, access::read_write> u32i [[texture(9)]],   // distance in .x (T5 dword 144)
    texture2d<uint, access::write> u36 [[texture(10)]],    // bin image (T5 dword 152)
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    XH_HEAP_LOCAL(HeapP, heap)
    // ---- 2.A (0x0-0x2ac): thread -> pixel.
    const uint tid = local.x;                                                    // v0
    const uint s13 = a.rc0;                                                      // 0x44 mode
    uint hdr = load_format_x(t405, a.b405, a.f405, group.x);                     // 0x50 (s12 = group id: UNSURE 1)
    uint cnt1 = (hdr >> 27) - 1u;                                                // 0x64/0x68
    uint sc[30] = {};
    uint out_v15 = 0xffffu, out_v14 = 0xffffu;
    // (UNSURE 3: a count of 0 wraps to 0xffffffff and every lane loads an entry.)
    // Keep all lanes convergent until the trailing SIMD reductions (no early `return;`).
    if (cnt1 >= tid) {                                                           // 0x6c/0xbc: v14 = v15 = 0xffff, nothing
    uint e = load_format_x(t408, a.b408, a.f408, (hdr & 0x07ffffffu) + tid);     // 0x90
    uint x = e & 0xffffu, y = e >> 16;                                           // 0x9c/0xa4
    sc[S_LANES] = 1u;
    uint T = uread(u37, x, y);                                                   // 0xe4
    float Aw = ldcf(b17, a.b17, s13 == 0u ? 0u : s13 == 1u ? 16u : 32u);         // v7 @0x11c (dw0 / dw4 / dw8)
    float Bw = ldcf(b17, a.b17, s13 == 0u ? 48u : s13 == 1u ? 64u : 80u);        // v8 @0x154 (dw12 / dw16 / dw20)
    uint yy = y, xx = x;                                                         // v17, v18 (live to 0x95c4: part 4 16)
    if (!(Aw == Bw)) {                                                           // 0x160-0x168 (NaN: this side)
        float ky = ldcf(b17, a.b17, 4u * (4u * s13 + 3u)) * ldcf(b17, a.b17, 4u * (4u * s13 + 13u));   // 0x190 (s13 not clamped)
        float kx = ldcf(b17, a.b17, 4u * (4u * s13 + 2u)) * ldcf(b17, a.b17, 4u * (4u * s13 + 12u));   // 0x198
        uint am = cvt_u32(rint(ky)) * y;                                         // 0x1ac-0x1c8
        uint bm = cvt_u32(rint(kx)) * x;                                         // 0x1b0-0x1d0
        uint h1 = am * 1664525u + 0x3c6ef35fu;                                   // 0x1d8/0x1e0
        uint h2 = (h1 + bm) * 1664525u + 0x3c6ef35fu;                            // 0x1e8-0x1f4
        uint t2 = h2 >> 16;                                                      // 0x204
        h1 = h2 * 1664525u + h1;                                                 // 0x1fc/0x208
        h1 = h1 ^ (h1 >> 16);                                                    // 0x20c
        h2 = (t2 ^ h2) + h1 * 1664525u;                                          // 0x214/0x21c
        h1 = h2 * 1664525u + h1;                                                 // 0x224/0x22c
        uint bx = ((h2 ^ (h2 >> 16)) + ldc(b17, a.b17, 4u * (128u + 4u * s13))) & 1u;   // 0x230-0x24c
        uint by = ((h1 ^ (h1 >> 16)) + ldc(b17, a.b17, 4u * (129u + 4u * s13))) & 1u;   // 0x234-0x250
        xx = bm + bx;                                                            // 0x254
        yy = am + by;                                                            // 0x258
    }
    if (T != 0xffffffffu && ((T >> 29) & 1u) == 0u && (T & 0x80000000u) != 0u) { // 0x270, 0x294-0x2ac
    sc[S_TRACED] = 1u;

    // ---- 2.B (0x2b0-0x534): normal, view ray, reflection, origin. (Unfused: mul, then add.)
    float ou = float(T & 0xfffu) * C_4095;                                       // 0x2c0/0x2e0/0x2f4
    float ov = float(bfe(T, 12, 12)) * C_4095;                                   // 0x2c8/0x2e4/0x2fc
    float yc = float(yy) + 0.5f;                                                 // 0x2d8/0x2ec
    float xc = float(xx) + 0.5f;                                                 // 0x2e8/0x360
    const bool s2m = (T >> 30) == 3u;                                            // 0x30c
    ou = ou * 2.0f + -1.0f;                                                      // 0x314
    ov = ov * 2.0f + -1.0f;                                                      // 0x31c
    float depth = fread_x(t331, x, y);                                           // 0x334 (original x, y)
    float nzo = (1.0f - fabs(ou)) - fabs(ov);                                    // 0x344/0x364
    uint s1w = (s13 == 1u) ? ldc(b17, a.b17, 178u * 4u) : ldc(b17, a.b17, 177u * 4u);   // 0x35c-0x398
    float tt = sat(max(-nzo, -nzo));                                             // 0x380
    float nxo = ou + ((0.0f <= ou) ? -tt : tt);                                  // 0x3a4/0x3c8
    float nyo = ov + ((0.0f <= ov) ? -tt : tt);                                  // 0x3ac/0x3cc
    uint BW = (s13 == 2u) ? ldc(b17, a.b17, 179u * 4u) : s1w;                   // 0x3d0
    float ndcY = (ldcf(t16, a.b16, 0x50u) * yc) * -2.0f + 1.0f;                  // 0x3c0/0x3d4 (dw20)
    float ndcX = (ldcf(t16, a.b16, 0x4cu) * xc) * 2.0f + -1.0f;                  // 0x3c4/0x3dc (dw19)
    float n2 = nyo * nyo;  n2 = n2 + nxo * nxo;  n2 = n2 + nzo * nzo;            // 0x3ec/0x404/0x41c
    float ry = ldcf(t16, a.b16, 0x20u) * ndcY;  ry = ry + ldcf(t16, a.b16, 0x1cu) * ndcX;  ry = ldcf(t16, a.b16, 0x24u) + ry;   // dw8, dw7, dw9
    float rx = ldcf(t16, a.b16, 0x14u) * ndcY;  rx = rx + ldcf(t16, a.b16, 0x10u) * ndcX;  rx = ldcf(t16, a.b16, 0x18u) + rx;   // dw5, dw4, dw6
    float rz = ldcf(t16, a.b16, 0x2cu) * ndcY;  rz = rz + ldcf(t16, a.b16, 0x28u) * ndcX;  rz = ldcf(t16, a.b16, 0x30u) + rz;   // dw11, dw10, dw12
    float rn = rsqrt(n2);                                                        // 0x43c
    float r2 = ry * ry;  r2 = r2 + rx * rx;  r2 = r2 + rz * rz;                  // 0x440/0x45c/0x474
    const bool bit28clear = (T & 0x10000000u) == 0u;                             // s1 @0x448 (read at 0xa268)
    const bool bit26 = ((T >> 26) & 1u) == 1u;                                   // s0 @0x454 (read at 0xb57c)
    const bool bit27 = ((T >> 27) & 1u) == 1u;                                   // vcc @0x460
    const uint v13 = T & 0x08000000u;                                            // 0x3b4 (read at 0x9c54)
    float Ny = nyo * rn, Nz = nzo * rn, Nx = nxo * rn;                           // 0x470-0x47c
    float ri = rsqrt(r2);                                                        // 0x488
    float Vy = ry * -ri, Vx = rx * -ri, Vz = rz * -ri;                           // 0x494-0x4a4 (to the camera; live: part 4 16)
    float d = Vy * Ny;  d = (-Vx) * Nx + (-d);  d = (-Vz) * Nz + d;              // 0x4ac-0x4b8
    float d2 = d + d;                                                            // 0x4c0
    float Rx = (-Nx) * d2 + (-Vx);                                               // 0x4c4
    float Ry = (-Ny) * d2 + (-Vy);                                               // 0x4cc
    float Rz = (-Nz) * d2 + (-Vz);                                               // 0x4d4
    const float3 R = float3(Rx, Ry, Rz);
    float zRx = 0.0f * Rx, zRz = 0.0f * Rz, zRy = 0.0f * Ry;                     // 0x4dc-0x4f4 (IEEE: NaN for inf)
    float Pz = rz * depth, Px = rx * depth, Py = ry * depth;                     // 0x4e8-0x4f0
    float qz = 0.0f * Rz + Pz, qx = 0.0f * Rx + Px, qy = 0.0f * Ry + Py;         // 0x4f8-0x508
    float Oz = C_PULL * (-Pz) + qz;                                              // 0x510
    float Ox = C_PULL * (-Px) + qx;                                              // 0x51c
    float Oy = C_PULL * (-Py) + qy;                                              // 0x528
    const float3 O = float3(Ox, Oy, Oz);                                         // v8, v10, v11

    // ---- 2.C (0x534-0x5ec): the alpha budget and enable flag.
    bool c0 = !((s13 != 0u) || s2m || ((T & 0x08000000u) == 0u));               // 0x450/0x48c/0x490
    uint lo = bfe(BW, 8, 8), hi = BW & 0xffu;                                    // v19, v20
    if (c0) { lo = min(lo, 1u); hi = min(hi, 1u); }                              // 0x534-0x548
    float H = h2f(BW >> 16);                                                     // 0x54c/0x554
    float f = sat(depth * (1.0f / H));                                           // 0x560/0x568
    float bud = float(lo);  bud = bud + (float(hi) - float(lo)) * f;             // 0x550-0x570
    uint budget = cvt_u32(ceil(bud));                                            // 0x574/0x578
    bool aflag = false;                                                          // v28
    if (bit27 && budget != 0u) aflag = (((1u << (s13 & 31u)) & ldc(b17, a.b17, 154u * 4u)) & 0x7fffffffu) != 0u;   // 0x57c-0x5b4
    float kL = ldcf(b17, a.b17, s13 == 0u ? 43u * 4u : s13 == 1u ? 92u * 4u : 158u * 4u);   // 0x5cc-0x5e4

    // ---- 2.D (0x5f0-0x8f4, 0x8f8-0xb7c): far or near, path A (mode 2) or B.
    float o2 = Oy * Oy;  o2 = o2 + Ox * Ox;  o2 = o2 + Oz * Oz;                  // 0x5f8/0x614/0x634
    float Oy0 = 0.0f + Oy, Ox0 = 0.0f + Ox, Oz0 = 0.0f + Oz;                     // 0x60c-0x618
    bool onan = isnan(Oy0) || isnan(Ox0) || isnan(Oz0);                          // s26
    float olen = sqrt(o2);                                                       // 0x648
    const float Rad = ldcf(t12, a.b12t, 0x7c8u);                                 // s53 = t12 dw498
    const bool far = olen > fabs(Rad);                                           // 0x66c (NaN: near)
    const bool pathA = (s13 == 2u);                                              // 0x640/0x674
    const uint mask = pathA ? MASK_A : MASK_B;
    bool finite = !onan && !(isinf(Ox0) || isinf(Oy0) || isinf(Oz0))
               && !(isnan(Ry) || isnan(Rx) || isnan(Rz)) && !(isinf(Ry) || isinf(Rx) || isinf(Rz));
    const float3 Ow = float3(zRx + Ox0, zRy + Oy0, zRz + Oz0);                   // the traversals' world origin (= O)

    // The hit record (part 4 0.3) and its defaults (0x680-0x6b4 / 0x226c-0x22b0 / 0x4e08-0x4e4c).
    uint v21 = 31u, v22 = 0u, v23 = 0xffffffffu, v24 = 0xffffffffu, v25 = 0xffffffffu, v35 = 0xffffffffu;
    uint v34 = 0u, v40 = 0u, v27 = 0u, v42 = 0u, v43 = 0u;
    float v36 = -1.0f, v41 = 0.0f, v26 = 0.0f;
    float3 Nw = float3(0.0f);                                                    // v47, v46, v45

    Ctx cx;
    cx.heap = heap; cx.nheap = a.nheap; cx.t339 = t339; cx.n339 = a.n339;
    cx.aflag = aflag; cx.budget = budget; cx.k = kL; cx.sc = sc;

    if (!finite) {
        sc[S_NOT_FINITE] += 1u;
    } else {
        sc[pathA ? S_PATH_A : S_PATH_B] += 1u;
        if (far) {
            // ---- TA1 (part 1 3.1, 0xb80-0x1bfc) / TB1 (part 2 3, 0x3810-0x479c): t355 from O.
            sc[S_FAR] += 1u;
            Side s = side_init();
            Hit h = trace(t355, meta355, a.nmeta355, mask, Ow, R, C_10000, pathA ? K_TA1 : K_TB1, s, cx);
            float tc = h.hit ? h.t : C_10000;                                    // v22
            // Result block 0x1c00-0x2250 / 0x47a0-0x4dfc (the cap paths left out).
            v21 = (s.t200 <= tc) ? s.id200 : 31u;                                // 0x1c04/0x1c18, 0x47a4/0x47b8
            if (h.hit) {
                sc[S_FAR_HIT] += 1u;
                v24 = h.geo + (inst_dw52(meta355, a.nmeta355, h.inst) & 0x00ffffffu);   // 0x1ca8-0x1d24 (24 bits)
                v23 = h.geo;                                                     // 0x1d28-0x1d90
                Nw = h.nw;
                v25 = h.inst & 0xffffu;                                          // 0x2194-0x21b8
                v35 = h.prim;                                                    // 0x21c0-0x2220
                v36 = 0.0f + tc;                                                 // 0x2234
                v34 = h.front ? 1u : 0u;                                         // 0x222c/0x2238
                v41 = h.bary.x; v26 = h.bary.y; v40 = 1u; v27 = 1u;              // 0x2244-0x2250
            }
            // 0x2254 / 0x4df0: v22 = v43 = v42 = 0 (the defaults).
        } else {
            // ---- TA2 (part 1 3.2, 0x2528-0x36cc) / TB2 (part 2 6, 0x50c0-0x615c): t354 from O.
            sc[S_NEAR] += 1u;
            Side s = side_init();
            Hit h = trace(t354, meta354, a.nmeta354, mask, Ow, R, C_10000, pathA ? K_TA2 : K_TB2, s, cx);
            float tc = h.hit ? h.t : C_10000;                                    // v39 (A) / v38 (B)
            // 0x36d0-0x3808 / 0x6160-0x6298.
            v22 = (s.t3c < tc) ? s.packed : 0u;                                  // 0x36d4/0x36e8, 0x6164/0x617c
            v21 = (s.t200 <= tc) ? s.id200 : 31u;                                // 0x36ec/0x36f8, 0x6180/0x618c
            float tsph = 0.0f;                                                   // v44 (A) / v39 (B)
            bool fromFar = false;                                                // v48 (A) / v44 (B)
            const device InstanceMeta *hm = meta354;
            uint hn = a.nmeta354;
            if (h.hit) {
                sc[S_NEAR_HIT] += 1u;
            } else {
                if (Rad > 0.0f) {                                                // 0x3704-0x3714 / 0x6198 (NaN: skipped)
                    float oo = Ow.y * Ow.y;  float od = Ow.y * R.y;              // 0x3718/0x371c
                    oo = Ow.x * Ow.x + oo;   od = Ow.x * R.x + od;               // 0x3720/0x3724
                    oo = Ow.z * Ow.z + oo;   od = Ow.z * R.z + od;               // 0x3728/0x372c
                    oo = Rad * (-Rad) + oo;                                      // 0x3730
                    float qq = od * od + (-oo);                                  // 0x3738
                    tsph = sqrt(qq) - od;                                        // 0x3740/0x3744: the sphere's exit
                }
                float ext = C_10000 - tsph;                                      // 0x374c / 0x61e0
                if (0.0f < ext) {                                                // 0x3760 / 0x61f4
                    // ---- TA3 (part 3 2, 0x62a0-0x731c) / TB3 (part 3 4, 0x79d0-0x896c): t355
                    // from O' = O + tsph R, [0, 10000 - tsph); the records and the failure
                    // count go on from the near query.
                    sc[S_RETRY] += 1u;
                    float3 O2 = float3(R.x * tsph + Ow.x, R.y * tsph + Ow.y, R.z * tsph + Ow.z);   // 0x37a0-0x37b0 (in place)
                    h = trace(t355, meta355, a.nmeta355, mask, O2, R, ext, pathA ? K_TA3 : K_TB3, s, cx);
                    tc = h.hit ? h.t : ext;                                      // 0x732c / 0x897c
                    fromFar = true;                                              // 0x7334 / 0x8984
                    hm = meta355; hn = a.nmeta355;                               // 0x7324 / 0x8974
                    if (h.hit) sc[S_RETRY_HIT] += 1u;
                }
            }
            // ---- The near result block (part 3 3.2 / 5.2, part 4 1; 0x733c-0x79c8 / 0x898c-0x9020).
            // v43: path A the 0x1000 record in front of the hit (0x735c); path B the folded
            // `10000 <= t` (0x89ac, part 4 UNSURE 12). Both raw t (part 3 UNSURE 2).
            v43 = pathA ? ((s.t1000 <= tc) ? 1u : 0u) : ((C_10000 <= tc) ? 1u : 0u);
            if (h.hit) {
                v24 = h.geo + (inst_dw52(hm, hn, h.inst) & 0x00ffffffu);         // 0x73f0-0x7478 / 0x8a44-0x8acc
                v23 = h.geo;                                                     // 0x7474-0x74e8 / 0x8ac8-0x8b3c
                Nw = h.nw;
                v25 = h.inst & 0xffffu;                                          // 0x7900-0x7924 / 0x8f54-0x8f78
                v35 = h.prim;                                                    // 0x7934-0x798c / 0x8f80-0x8fe0
                v42 = (s.t800 <= tc) ? s.id800 : 0u;                             // 0x7998 (A: v30 <= v39 ? v31) / 0x8fec (B: v31 <= v38 ? v30)
                v36 = tsph + (0.0f + tc);                                        // 0x799c/0x79ac / 0x8ff0/0x9000
                v34 = h.front ? 1u : 0u;                                         // 0x79a4/0x79b0
                v41 = h.bary.x; v26 = h.bary.y;                                  // 0x79bc/0x79c0
                v27 = fromFar ? 1u : 0u;                                         // 0x79c4 / 0x9018
                v40 = 1u;                                                        // 0x9020
            }
        }
    }

    // ---- 3. The join (0x9024): the water-plane cell mark (0x9024-0x9520), modes 0 and 1.
    if (s13 != 2u && v21 != 31u) {                                               // 0x9040-0x904c
        uint hw = elem(t347, a.n347, v21, 1u, 0u);                               // 0x905c (low half: fp16)
        float c50 = ldcf(b0, a.b0, 50u * 4u);                                    // 0x9064
        float iz = (Rz < 0.0f || Rz > 0.0f) ? 1.0f / Rz : 0.0f;                  // 0x906c-0x908c (v_cmp_lg)
        float tp = fma(h2f(hw), 1.0f, -Oz);                                      // 0x9094 v_fma_mix_f32 (fused)
        tp = c50 + tp;                                                           // 0x90a0
        tp = lmul(tp, iz);                                                       // 0x90a8
        tp = max(C_1EM4, tp);                                                    // 0x90ac
        float3 Pw = float3(fma(tp, Rx, Ox), fma(tp, Ry, Oy), fma(tp, Rz, Oz));   // 0x90b4-0x90c4
        uint idx;
        if (grid_b(t12, a.b12t, Pw, true, R, idx)) {
            if (idx < a.n10) sc[S_U10_WATER] += 1u;
            stt(u10, a.n10, a.f10, idx, 64u);                                    // 0x951c (the integer 64)
        }
    }

    // ---- 4. Misses (0x9524-0x9578). (`v23 == 0x3ff`, capped, never happens.)
    uint v14 = 0xffffu, v15 = 0xffffu, v16 = 0u, v19 = 0u;
    float v17 = -1.0f, v18 = -1.0f;                                              // screen u, v (section 5)
    bool none = (v40 == 0u);                                                     // 0x9528-0x9538
    if (none) {
        v36 = -1.0f;                                                             // 0x9564
        v14 = ldc(b17, a.b17, 156u * 4u);                                        // 0x956c: the miss bin
    } else {
        // ---- 5. The screen-space reuse test (0x957c-0x9b74) -> v19.
        uint seedW = ldc(b17, a.b17, 96u * 4u);                                  // 0x957c
        float Hx = Rx * v36 + Ox, Hy = Ry * v36 + Oy, Hz = Rz * v36 + Oz;        // 0x95a0/0x95b0/0x95d0
        uint hx = mad_u24(0x00c083c5u, xx, 0x3c6ef35fu);                         // 0x95b8
        uint hy = mad_u24(0x00c083c5u, yy, 0x3c6ef35fu);                         // 0x95c4
        uint k1 = ((seedW & 8u) & 0xffffffu) * 0x00c083c5u + 0x3c6ef35fu;        // 0x95dc-0x95fc
        uint ha = mad_u24(hy, k1, hx), hb = mad_u24(ha, k1, hy), hc = mad_u24(ha, hb, k1);   // 0x9608-0x9638
        ha ^= ha >> 12;  hb ^= hb >> 12;  hc ^= hc >> 12;
        float rnd1 = float(mad_u24(hb, hc, ha) & 0x00ffffffu) * C_2M24;          // 0x9670-0x96b8
        float cxp = ldcf(b0, a.b0, 100u * 4u) + (ldcf(b0, a.b0, 96u * 4u) * Hz + (ldcf(b0, a.b0, 92u * 4u) * Hy + ldcf(b0, a.b0, 88u * 4u) * Hx));
        float cyp = ldcf(b0, a.b0, 101u * 4u) + (ldcf(b0, a.b0, 97u * 4u) * Hz + (ldcf(b0, a.b0, 93u * 4u) * Hy + ldcf(b0, a.b0, 89u * 4u) * Hx));
        float czp = ldcf(b0, a.b0, 102u * 4u) + (ldcf(b0, a.b0, 98u * 4u) * Hz + (ldcf(b0, a.b0, 94u * 4u) * Hy + ldcf(b0, a.b0, 90u * 4u) * Hx));
        float cwp = ldcf(b0, a.b0, 103u * 4u) + (ldcf(b0, a.b0, 99u * 4u) * Hz + (ldcf(b0, a.b0, 95u * 4u) * Hy + ldcf(b0, a.b0, 91u * 4u) * Hx));
        float iw = 1.0f / cwp;                                                   // 0x9664
        float su = (cxp * iw) * 0.5f + 0.5f;                                     // 0x969c/0x96b0
        float sv = (-(cyp * iw)) * 0.5f + 0.5f;                                  // 0x9698/0x96a8
        float zw = czp * iw;                                                     // 0x96a0
        bool pick = true;                                                        // v38 = -1 @0x9658
        if (s13 == 0u) pick = ldcf(b17, a.b17, 191u * 4u) > rnd1;                // 0x96c4-0x96d4
        float tryF = pick ? 1.0f : 0.0f;                                         // 0x96dc/0x96e8
        bool ss = false;
        if (a.rc3 != 0u) ss = pick && (0.0f < zw) && (sat(su) == su) && (sat(sv) == sv);   // 0x96e4-0x9728
        if (ss) {                                                                // 0x9738
            float4 d4 = gather_r(t59, float2(su, sv));                           // 0x9768
            float dmin = min(min(min(d4.x, d4.y), d4.z), d4.w);                  // 0x977c/0x9788
            float rv = Ry * Vy;  rv = Rx * Vx + rv;  rv = Rz * Vz + rv;          // 0x9784-0x9794
            float t2w = ldcf(t16, a.b16, 8u), t3w = ldcf(t16, a.b16, 12u);       // t16 dw2, dw3
            float il = 1.0f / ((t3w + 1.0f) - dmin);                             // 0x9770-0x9798
            float lin = t2w * il;                                                // 0x979c
            float dz = (-t2w) * il + cwp;                                        // 0x97a0
            float acc = tryF * ((fabs(dz) < C_01 * lin) ? 1.0f : 0.0f);          // 0x97a8-0x97cc
            if (rv > C_001 * rnd1) {                                             // 0x97b8/0x97d0
                int ix = cvt_i32(ldcf(t16, a.b16, 17u * 4u) * su), iy = cvt_i32(ldcf(t16, a.b16, 18u * 4u) * sv);   // 0x97ec-0x97f8
                float3 cc = fread4(t410, uint(ix), uint(iy)).xyz;                // 0x97fc
                uint w = cvt_u32(C_255 * cc.x) | (cvt_u32(C_255 * cc.y) << 8) | (cvt_u32(C_255 * cc.z) << 16);   // 0x980c-0x9838
                float su2 = (float(w & 0xfffu) * C_4095) * 2.0f + -1.0f;         // 0x9840-0x9868
                float sv2 = (float(bfe(w, 12, 12)) * C_4095) * 2.0f + -1.0f;     // 0x9848-0x9870
                float snz = (1.0f - fabs(su2)) - fabs(sv2);                      // 0x9878/0x9884
                float stt2 = sat(max(-snz, -snz));                               // 0x988c
                float sny = sv2 + ((0.0f <= sv2) ? -stt2 : stt2);                // 0x9880-0x98a0
                float snx = su2 + ((0.0f <= su2) ? -stt2 : stt2);                // 0x989c-0x98ac
                float srn = rsqrt(snz * snz + (snx * snx + sny * sny));          // 0x98b0-0x98bc
                sny = sny * srn; snx = snx * srn; snz = snz * srn;               // 0x98c0-0x98c8
                float ff = snx * (-Rx) + (-(sny * Ry));  ff = Rz * (-snz) + ff;  // 0x98cc-0x98d8
                acc = acc * ((0.0f < ff) ? 1.0f : 0.0f);                         // 0x98e0-0x98ec
            }
            uint k2 = ((seedW & 7u) & 0xffffffu) * 0x00c083c5u + 0x3c6ef35fu;    // 0x98f4-0x990c
            uint a2 = mad_u24(hy, k2, hx), b2 = mad_u24(a2, k2, hy), c2 = mad_u24(a2, b2, k2);   // 0x9914-0x9928
            a2 ^= a2 >> 12;  b2 ^= b2 >> 12;  c2 ^= c2 >> 12;
            float nr2 = C_M2M24 * float(mad_u24(b2, c2, a2) & 0x00ffffffu);      // 0x9958-0x9990
            float edge = max(fabs(su * 2.0f + -1.0f), fabs(sv * 2.0f + -1.0f));  // 0x9960-0x9978
            float lim = ldcf(b17, a.b17, 4u * (4u * s13 + 14u)) * -2.0f + 1.0f;  // 0x9988
            lim = C_01 * nr2 + lim;                                              // 0x9998
            float a3 = acc * ((edge < lim) ? 1.0f : 0.0f);                       // 0x99a0-0x99ac
            v19 = 0u;
            if (0.0f < a3) {                                                     // 0x99b4
                v19 = 1u;
                if (s13 == 0u && ldc(b17, a.b17, 170u * 4u) == 0u) {             // 0x99c0-0x99dc
                    float2 mv = t212.sample(point_sampler, float2(su, sv), level(0.0f)).xy;   // 0x9a08
                    float u2 = ldcf(t16, a.b16, 19u * 4u) * mv.x + su;           // 0x9a14
                    float v2 = ldcf(t16, a.b16, 20u * 4u) * mv.y + sv;           // 0x9a1c
                    bool ok2 = false;
                    if (sat(u2) == u2 && sat(v2) == v2) {                        // 0x9a24-0x9a48
                        float4 p4 = gather_r(t396, float2(u2, v2));              // 0x9a78
                        float bias = ldcf(b17, a.b17, 193u * 4u);                // 0x9a6c
                        float4 qv = fabs(p4) + bias;                             // 0x9a88-0x9aa0
                        float e0 = fabs(qv.x - lin) * (1.0f / max(C_1EM5, qv.x));
                        float e1 = fabs(qv.y - lin) * (1.0f / max(C_1EM5, qv.y));
                        float e2 = fabs(qv.z - lin) * (1.0f / max(C_1EM5, qv.z));
                        float e3 = fabs(qv.w - lin) * (1.0f / max(C_1EM5, qv.w));
                        float m = min(min(min(e0, e1), e2), e3);                 // 0x9b08/0x9b10
                        float big = (C_0125 < m) ? 1.0f : 0.0f;                  // 0x9b14/0x9b1c
                        ok2 = 0.5f > big;                                        // 0x9b24/0x9b28
                    }
                    v19 = ok2 ? 1u : 0u;                                         // 0x9b34/0x9b38
                }
                bool fac = false;
                if (v19 != 0u) {                                                 // 0x9b48
                    float nv = Nw.y * Vy;  nv = Nw.x * Vx + nv;  nv = Nw.z * Vz + nv;   // 0x9b4c-0x9b54
                    fac = C_01 <= nv;                                            // 0x9b58/0x9b60
                }
                v19 = fac ? 1u : 0u;                                             // 0x9b6c/0x9b70
            }
        }
        v17 = su; v18 = sv;                                                      // 0x96b0 / 0x9698
        if (v19 != 0u) sc[S_SCREEN] += 1u;

        // ---- 6. Traced hits: material bins, object mark (0x9b78-0x9d34).
        v14 = 0xffffu; v16 = 0u; v15 = 0xffffu;                                  // 0x9b7c-0x9b8c
        if (v19 == 0u) {
            uint hg = v24 & 0x3fffu;                                             // 0x9b98
            uint M = mat(t339, a.n339, hg, 0u);                                  // 0x9bb4
            if (M < 0xffc00000u) {                                               // 0x9bc0
                uint M1 = mat(t339, a.n339, hg, 1u);                             // 0x9bd8
                uint binA = 0xffffu, binB = hg;
                if (a.rc2 != 0u) {                                               // 0x9be8 (s8 = b500 dword 2)
                    bool keepB = s2m && ((ldc(b17, a.b17, 176u * 4u) & (1u << (s13 & 31u))) != 0u);   // 0x9bf0-0x9c1c
                    binA = keepB ? 0xffffu : hg;  binB = keepB ? hg : 0xffffu;   // 0x9c20-0x9c4c
                }
                v15 = binA; v16 = binB;
                bool mk = (((M1 & 0x200u) | v13) != 0u) && ((M1 & 0x110u) == 0u);   // 0x9c54-0x9c74
                if (mk) {
                    uint ii = v25 & 0x7fffu;                                     // 0x9c80
                    uint rr = (v27 == 0u) ? elem(t340, a.n340, ii, 16u, 12u) : elem(t341, a.n341, ii, 16u, 12u);   // 0x9c8c-0x9cc4
                    if (((rr & 0x40000000u) | (M & 1u)) != 0u) {                 // 0x9cd0-0x9ce4
                        uint oi = bfe(rr, 10, 13);                               // 0x9cf4
                        if (oi < a.n50) {
                            u50[oi * 2u] = elem(t346, a.n346, oi, 17u, 6u);       // 0x9d10/0x9d20
                            u50[oi * 2u + 1u] = ldc(b17, a.b17, 194u * 4u);       // 0x9cfc/0x9d28
                            sc[S_U50] += 1u;
                        }
                    }
                }
                v14 = v16;                                                       // 0x9d34
            }

            // ---- 7. Grid B at H - 0.25 R (0x9d38-0xa240).
            float3 Q = float3(Hx - lmul(C_025, Rx), Hy - lmul(C_025, Ry), Hz - lmul(C_025, Rz));   // 0x9668-0x9688, 0x9d4c-0x9d54
            uint idx;
            if (grid_b(t12, a.b12t, Q, false, R, idx)) {
                if (idx < a.n10) sc[S_U10_GRID] += 1u;
                stt(u10, a.n10, a.f10, idx, 64u);                                // 0xa23c
            }

            // ---- 8. T3 and its flag (0xa244-0xab54): hits from the near structure only.
            v16 = 0u;                                                            // 0xa248
            if (v27 == 0u && bit28clear && (s13 != 2u || C_500 > depth)) {      // 0xa250-0xa268
                sc[S_T3] += 1u;
                float tB, tF;
                bool back = trace_t3(t356, O, R, tB, tF, sc);
                bool f3 = false;
                if (back) {                                                      // 0xaabc-0xaae8
                    float c180 = ldcf(b17, a.b17, 180u * 4u), c181 = ldcf(b17, a.b17, 181u * 4u);   // 0xaaf0
                    bool aa = ((c180 + v36) > tF) && ((v36 - c180) < tB);        // 0xaafc-0xab14
                    f3 = true;                                                   // 0xab10
                    if (!aa) f3 = (tB < tF) && (tB >= (v36 - c181));             // 0xab20-0xab34
                }
                v16 = f3 ? 1u : 0u;                                              // 0xab40/0xab44
                if (f3) sc[S_T3_FLAG] += 1u;
            }
            v43 = 0u;                                                            // 0xab54
        }

        // ---- 9. Mode 0: the hit's surface colour -> u38 (0xab58-0xb374).
        if (s13 == 0u) {
            uint hg = v24 & 0x3fffu;                                             // 0xab64
            float Cx = 0.0f, Cy = 0.0f, Cz = 0.0f;
            uint M1 = mat(t339, a.n339, hg, 1u);                                 // 0xab74
            if ((M1 & 0x130u) == 0u) {                                           // 0xab88/0xab90
                uint aIdx = mat(t339, a.n339, hg, 5u);                           // 0xaba4
                uint K = mat(t339, a.n339, hg, 22u);                             // 0xabac
                float sc = dec_exp(K);
                float3 mg = dec_mag(K), sg = dec_sgn(K);
                Cx = lmul(lmul(sg.x, mg.x), sc);                                 // 0xabc8-0xac48
                Cy = lmul(lmul(sg.y, mg.y), sc);
                Cz = lmul(lmul(sg.z, mg.z), sc);
                if ((M1 & 8u) == 0u && aIdx != 0u) {                             // 0xabb4-0xac4c
                    // 9.2: the vertex indices from IB = HEAP(dw3 << 5).
                    uint ibIdx = mat(t339, a.n339, hg, 3u);
                    int d6 = int(mat(t339, a.n339, hg, 6u));
                    uint d7 = mat(t339, a.n339, hg, 7u), d8 = mat(t339, a.n339, hg, 8u);
                    float w = (1.0f - v41) - v26;                                // 0xac74/0xac7c
                    uint3 ix;
                    if (d6 < 0) {
                        ix = cluster_tri(heap, a.nheap, ibIdx, v35);             // 0xad78-0xafe8 (no flip here)
                    } else {
                        // buffer_load_format_x idxen on the heap view (supports R16_UINT, R8_UINT, and 32-bit views).
                        uint first = (uint(d6) & 0x7fffffffu) + (v35 << 1) + v35;   // 0xaca0-0xacb8
                        ix = uint3(hld_fmt_x(heap, a.nheap, ibIdx, first),
                                   hld_fmt_x(heap, a.nheap, ibIdx, first + 1u),
                                   hld_fmt_x(heap, a.nheap, ibIdx, first + 2u));
                    }
                    // 9.3: VA = HEAP(dw5 << 5), element (i + dw7) * dw8 + 1.
                    uint c0w = hld_fmt_x(heap, a.nheap, aIdx, (ix.x + d7) * d8 + 1u);
                    uint c1w = hld_fmt_x(heap, a.nheap, aIdx, (ix.y + d7) * d8 + 1u);
                    uint c2w = hld_fmt_x(heap, a.nheap, aIdx, (ix.z + d7) * d8 + 1u);
                    float s0 = lmul(dec_exp(c0w), w);                            // 0xb0bc
                    float3 m0 = dec_mag(c0w), g0 = dec_sgn(c0w);
                    Cx = lmul(lmul(s0, m0.x), g0.x);  Cy = lmul(lmul(s0, m0.y), g0.y);  Cz = lmul(lmul(s0, m0.z), g0.z);   // 0xb0d0-0xb0ec
                    float s1 = lmul(dec_exp(c1w), v41);                          // 0xb1a4
                    float3 m1 = dec_mag(c1w), g1 = dec_sgn(c1w);
                    Cx = fma(lmul(s1, m1.x), g1.x, Cx);  Cy = fma(lmul(s1, m1.y), g1.y, Cy);  Cz = fma(lmul(s1, m1.z), g1.z, Cz);   // 0xb1b0-0xb1c4
                    float s2 = lmul(dec_exp(c2w), v26);                          // 0xb264
                    float3 m2 = dec_mag(c2w), g2 = dec_sgn(c2w);
                    Cx = fma(lmul(s2, m2.x), g2.x, Cx);  Cy = fma(lmul(s2, m2.y), g2.y, Cy);  Cz = fma(lmul(s2, m2.z), g2.z, Cz);   // 0xb270-0xb284
                }
            }
            // 9.4 (0xb288-0xb374).
            float ax = clamp(fabs(Cx), 0.0f, C_65408), ay = clamp(fabs(Cy), 0.0f, C_65408), az = clamp(fabs(Cz), 0.0f, C_65408);
            uint sgb = (!(0.0f <= Cx) ? 1u : 0u) | (!(0.0f <= Cy) ? 0x200u : 0u) | (!(0.0f <= Cz) ? 0x40000u : 0u);
            float mx = max(max(max(C_2M16, ax), ay), az);                        // 0xb2e0/0xb2fc
            uint E = (as_type<uint>(mx) + 0x07804000u) & 0x7f800000u;            // 0xb30c/0xb31c
            uint ex = (E << 4) + 0x10000000u;                                    // 0xb32c
            uint qxw = as_type<uint>(as_type<float>(E) + ax) & 0x1feu;           // 0xb338/0xb344
            uint qyw = as_type<uint>(as_type<float>(E) + ay) << 9;               // 0xb324/0xb33c
            uint qzw = as_type<uint>(as_type<float>(E) + az) << 18;              // 0xb328/0xb340
            uint word = sgb | qxw | ((qzw | ex | qyw) & 0xfffbfc00u);            // 0xb34c-0xb35c
            if (x < u38.get_width() && y < u38.get_height()) {
                u38.write(uint4(word), uint2(x, y));                             // 0xb374
                sc[S_U38] += 1u;
            }
        }
    }

    // ---- 10. Distance, ray records, screen records (0xb37c-0xb730), every traced lane.
    if (x < u32i.get_width() && y < u32i.get_height()) {
        float4 old = u32i.read(uint2(x, y));                                     // 0xb394 dmask 0xe
        u32i.write(float4(v36, old.y, old.z, old.w), uint2(x, y));               // 0xb3a0
        sc[S_U32] += 1u;
    }
    float pf = fma(Aw, float(y), float(x));                                      // 0xb3e8-0xb3f4 (fused; part 1's A word)
    uint p3 = cvt_u32(lmul(3.0f, pf));                                           // 0xb3f8/0xb400
    if (v19 == 0u) {
        // Fields ORed unmasked as the program does (part 4 UNSURE 14). fp16 round to nearest
        // even (0xb440).
        uint f16 = uint(as_type<ushort>(half(v36)));                             // 0xb448
        uint RA = (v21 << 27)                                                    // 0xb468
                | (cvt_u32(lmul(C_2047, v26)) << 16)                             // 0xb424/0xb464/0xb4a0
                | ((v43 != 0u) ? 0x8000u : 0u)                                   // 0xb454/0xb4c0
                | (f16 & 0x7fffu);                                               // 0xb4cc
        uint RB = (v25 << 17)                                                    // 0xb484
                | ((v42 << 10) & 0x0001fc00u)                                    // 0xb46c/0xb488
                | (v23 & 0x3ffu);                                                // 0xb490
        uint RC = ((v40 != 0u) ? 0x80000000u : 0u)                               // 0xb410/0xb434
                | ((v34 != 0u) ? 0x40000000u : 0u)                               // 0xb40c/0xb42c
                | ((v27 != 0u) ? 0x20000000u : 0u)                               // 0xb458/0xb4a8
                | ((v16 != 0u) ? 0x10000000u : 0u)                               // 0xb44c/0xb4b4
                | ((v35 << 11) & 0x0ffff800u)                                    // 0xb420/0xb470
                | cvt_u32(lmul(C_2047, v41));                                    // 0xb418/0xb478
        if (p3 + 2u < a.n41) sc[S_U41_RAY] += 1u;
        stt(u41, a.n41, a.f41, p3, RA);                                          // 0xb52c
        stt(u41, a.n41, a.f41, p3 + 1u, RB);                                     // 0xb534
        stt(u41, a.n41, a.f41, p3 + 2u, RC);                                     // 0xb53c
        uint pi = cvt_u32(pf);                                                   // 0xb4f8
        if (pi < a.n43) sc[S_U43] += 1u;
        stt(u43, a.n43, a.f43, pi, v22);                                         // 0xb544
    } else {
        float hh = C_M1000;                                                      // 0xb554
        if (int(v22) >= 0) {                                                     // 0xb560
            if (v21 == 31u) {                                                    // 0xb56c
                if (bit26 && v17 != -1.0f && v18 != -1.0f) {                     // 0xb57c-0xb59c (NaN passes)
                    uint sx = cvt_u32(ldcf(t16, a.b16, 17u * 4u) * v17), sy = cvt_u32(ldcf(t16, a.b16, 18u * 4u) * v18);   // 0xb5c0-0xb5cc
                    hh = (ldcf(b12, a.bb12, 709u * 4u) == -1.0f) ? C_M1000 : ldcf(b12, a.bb12, 588u * 4u);   // 0xb5b8-0xb5f8
                    float d1 = fread_x(t101, sx, sy), d2 = fread_x(t102, sx, sy);   // 0xb610/0xb618
                    if (0.0f < d1 || 0.0f < d2) {                                // 0xb624-0xb63c
                        if (d2 > d1) {
                            hh = ldcf(t13, a.b13, 220u * 4u);                    // 0xb648-0xb668
                        } else {
                            float l = lmul(ldcf(t16, a.b16, 8u), 1.0f / ((ldcf(t16, a.b16, 12u) + 1.0f) - d1));   // 0xb698-0xb6bc
                            float rz2 = fma(ldcf(t16, a.b16, 40u), fma(v17, 2.0f, -1.0f),
                                            fma(fma(v18, -2.0f, 1.0f), ldcf(t16, a.b16, 44u), ldcf(t16, a.b16, 48u)));   // 0xb690-0xb6b8
                            hh = fma(l, rz2, -ldcf(b0, a.b0, 50u * 4u));         // 0xb6c4
                        }
                    }
                }
            } else {
                hh = h2f(elem(t347, a.n347, v21, 1u, 0u));                       // 0xb6d8/0xb6e4
            }
        }
        if (p3 + 1u < a.n41) sc[S_U41_SCREEN] += 1u;
        stt(u41, a.n41, a.f41, p3, as_type<uint>(hh));                           // 0xb720
        stt(u41, a.n41, a.f41, p3 + 1u, 0u);                                     // 0xb728
        v15 = 0xffffu;                                                           // 0xb714
        v14 = ldc(b17, a.b17, 188u * 4u);                                        // 0xb6ec/0xb730: the screen bin
    }

    // ---- 11. The bin image (0xb734-0xb7bc).
    bool in36 = x < u36.get_width() && y < u36.get_height();
    if (v15 == 0xffffu) {
        if (v14 != 0xffffu && in36) {
            u36.write(uint4(v14), uint2(x, y));                                  // 0xb780
            sc[S_U36] += 1u;
        }
    } else if (in36) {
        u36.write(uint4(v15 | 0x8000u), uint2(x, y));                            // 0xb7b8
        sc[S_U36] += 1u;
    }

    out_v15 = v15;
    out_v14 = v14;

    // The test hook (no store of the program): the hit record's world normal.
    uint pd = cvt_u32(pf);
    if (pd < a.ndbg) dbg[pd] = float4(Nw, v40 != 0u ? 1.0f : 0.0f);
    }
    }

    // ---- 12. The two bin histograms (0xb7c0-0xba88): convergent SIMD-coalesced atomics.
    bool w42 = (out_v15 != 0xffffu && out_v15 < a.n42);
    if (w42) sc[S_U42] += 1u;
    simd_hist_add(u42, a.n42, out_v15, w42);                                     // 0xb8fc
    bool w40 = (out_v14 != 0xffffu && out_v14 < a.n40);
    if (w40) sc[S_U40] += 1u;
    simd_hist_add(u40, a.n40, out_v14, w40);                                     // 0xba5c

    for (uint si = 0u; si < 30u; si++) simd_stat_add(stats, si, sc[si]);
}
