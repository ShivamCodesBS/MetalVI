// The title's CS_CollisionRaytraced (caf96a3229145fa6) as a hand-written Metal kernel: particles of
// one emitter moved from their previous to their current position along a ray against the scene
// (t383), and on a hit bounced off the hit triangle's interpolated vertex normal. Written from
// `analysis/decoded/work-rt/caf96a32-part1.md` (A-E: record, curves, drop test, size, the ray) and
// `-part2.md` (setup, traversal interface, any-hit, response, stores, the counter). The comments
// give the program's byte offsets (0x...) so the kernel can be read against the decode line by line.
//
// One thread = one particle, as on the console (one group = the console's wave of 64 along x). The
// program has no cross-lane data flow except (a) three descriptor/stride reads of the any-hit taken
// from the wave's first active lane (part 2, UNSURE 1: here each thread's own) and (b) the final
// counter atomic (one subtraction per killed particle here). The traversal loop is one Metal
// `intersection_query` (part 2, section 2): its LDS stacks, restarts and the iteration cap
// (`s43 > 0xfffe`, part 2 2.8) have no counterpart: a lane is never "capped" here, so the response's
// `v46 == 0x3ff` capped marker can only come from a geometry index 0x3ff (UNSURE 3, kept).
//
// The program multiplies with v_mul_legacy (lmul), fuses only where it says v_fma / v_fmac, and
// does two unfused multiply-adds (v_mad_legacy, v_mac at 0x4abc / 0x4b2c): no contraction here.
#pragma METAL fp contract(off)

struct Args {
    uint dw0;     // root constant b500 dw0 (user data 6): the emitter
    uint b259;    // t259 bytes
    uint f259;    // t259's DXGI format (buffer_load_format_x)
    uint b260;    // t260 bytes (s_buffer_load)
    uint b269;    // t269 bytes (s_buffer_load)
    uint n31;     // u31 records (96 bytes)
    uint n389;    // t389 elements (12 bytes)
    uint n368;    // t368 records (116 bytes)
    uint b13;     // t13 bytes
    uint n369;    // t369 elements (64 bytes)
    uint b12;     // t12 bytes
    uint n32;     // u32 words
    uint b0;      // b0 bytes
    uint b34;     // b34 bytes
    uint nheap;   // view heap slots
    uint nmeta;   // t383's instance records
};

static inline float fc(uint bits) { return as_type<float>(bits); }
// The clamp output modifier: NaN to 0.
static inline float sat(float x) { return isnan(x) ? 0.0f : clamp(x, 0.0f, 1.0f); }
// v_mad_u32_u24: low 24 bits of both factors, product + c mod 2^32.
static inline uint mad_u24(uint a, uint b, uint c) { return (a & 0xffffffu) * (b & 0xffffffu) + c; }
static inline float4 lmul4(float4 a, float4 b) { return float4(lmul(a.x, b.x), lmul(a.y, b.y), lmul(a.z, b.z), lmul(a.w, b.w)); }
// s_buffer_load / raw loads past the view's end: 0.
static inline uint ldb(const device uchar *p, uint bytes, ulong byte) { return (byte + 4ul <= ulong(bytes)) ? ld(p, byte) : 0u; }

#define C_HMUL   0x00c083c5u           // 12616645: hash multiplier
#define C_HINC   0x3c6ef35fu           // 1013904223: hash increment
#define C_0001   fc(0x3a83126fu)       // 0.001
#define C_1_255  fc(0x3b808081u)       // 1 / 255
#define C_2M24   fc(0x33800000u)       // 2^-24
#define C_2M23   fc(0x34000000u)       // 2^-23
#define C_1_32   fc(0x3d000000u)       // 0.03125
#define C_M32    fc(0xc2000000u)       // -32.0
#define C_32     fc(0x42000000u)       // 32.0
#define C_10000  fc(0x461c4000u)       // 10000.0
#define C_2_1023 fc(0x3b002008u)       // 2 / 1023
#define C_2_255  fc(0x3c008081u)       // 2 / 255
#define C_001    fc(0x3c23d70au)       // 0.01
#define C_M001   fc(0xbc23d70au)       // -0.01
#define C_127    fc(0x42fe0000u)       // 127.0

// The curve samples' literal sampler {0x92, 0x00c00000, 0x14500000, 0} (part 1, 1.6): clamp to
// edge, bilinear, level 0 (image_sample_lz). The alpha test's {0, 0x00c00000, 0x18500000, 0}
// (0x22d4-0x2308): wrap, bilinear, mip linear (image_sample_l). t265's {0, 0x00c00000,
// 0x14500000, 0} (0x4ae4-0x4b04): wrap, bilinear, level 0.
constexpr sampler curve_sampler(address::clamp_to_edge, filter::linear);
constexpr sampler alpha_sampler(address::repeat, filter::linear, mip_filter::linear);
constexpr sampler ground_sampler(address::repeat, filter::linear);

// image_load outside the image: 0.
static inline float4 tload(texture2d<float> t, uint x, uint y) { return (x < t.get_width() && y < t.get_height()) ? t.read(uint2(x, y)) : float4(0.0f); }

// ---- The view heap (bindless: HEAP(idx << 5) of part 2 = slot idx).
// A dword of the buffer view in slot `index` at `byte`: 0 past the heap, past the view, or for a
// slot that holds no buffer view (a texture slot: no buffer address, and its metadata word is a
// min-LOD, not a length). (Raw loads at a byte that is not a multiple of 4, which only the normal
// fetch's `i * R10 + R9` can give, are assembled from bytes.)
static inline uint hld(HeapP heap, uint nheap, uint index, ulong byte) {
    if (index >= nheap) return 0u;
    const device uchar *p = heap[index].buffer;
    if (p == nullptr) return 0u;
    if (byte + 4ul > (heap[index].metadata & 0xfffffffful)) return 0u;
    if ((byte & 3ul) == 0ul) return ld(p, byte);
    return uint(p[byte]) | uint(p[byte + 1ul]) << 8 | uint(p[byte + 2ul]) << 16 | uint(p[byte + 3ul]) << 24;
}
// u16(A, a) of part 2: the 16-bit half of the dword at (a & 0x7ffffffc) that bit 1 of a picks.
static inline uint hld16(HeapP heap, uint nheap, uint index, uint a) {
    uint w = hld(heap, nheap, index, ulong(a & 0x7ffffffcu));
    return ((a >> 1) & 1u) == 1u ? (w >> 16) : (w & 0xffffu);
}

// t368 (material records, 29 dwords): idxen past the records reads 0.
static inline uint mat(const device uchar *t368, uint n368, uint r, uint dw) { return r < n368 ? ld(t368, ulong(r) * 116ul + ulong(dw) * 4ul) : 0u; }

// ---- B. EvalCurve (part 1, B): N = 1, 2 or 4 components; every operation is per component and
// the components never mix, so all four are computed and the caller takes the first N.
struct CurveIn {
    texture2d<float> t270;
    texture2d<float> t271;
    const device uchar *t269;
    uint b269;
    ulong e;          // s104 = dw0 * 1420
    float tNorm;
    uint w19, w20, w21;  // the particle's weight dwords (rec dw19..21)
    uint nL, k;       // E[0x4e4], E[0x578]
};
struct Curve { float4 acc; float4 mult; };

static inline uint E(const thread CurveIn &c, uint off) { return ldb(c.t269, c.b269, c.e + ulong(off)); }

// Layer i of curve `id`: whether it applies (V != 0), its sample s and the two weights.
static bool layer(const thread CurveIn &c, uint id, uint i, uint bit, thread float4 &s, thread float &wm, thread float &wl) {
    float4 vt = tload(c.t271, (i >> 2) + ((id << 2) & 12u), id >> 2);     // image_load dmask:0xf
    uint q = i & 3u;
    float V = q == 0u ? vt.x : q == 1u ? vt.y : q == 2u ? vt.z : vt.w;    // 3 x v_cndmask
    if (V == 0.0f) return false;                                           // v_cmp_eq_f32 0, V
    uint fromP = E(c, 0x518u + 4u * i) & bit;
    uint mmode = E(c, 0x548u + 4u * i) & bit;
    uint W0, W1, W2;
    if (fromP != 0u) { W0 = c.w19; W1 = c.w20; W2 = c.w21; }
    else { W0 = E(c, 0x4d8u); W1 = E(c, 0x4dcu); W2 = E(c, 0x4e0u); }
    s = c.t271.sample(curve_sampler, float2(c.tNorm, V), level(0.0f));
    uint b = i + 1u;                                                       // weight byte index
    uint Wd = ((b >> 2) == 1u) ? W1 : W0;
    Wd = ((b >> 2) == 2u) ? W2 : Wd;                                       // (b >> 2) == 3 (i = 11): W0 (UNSURE 5 of part 1)
    float w = sat(lmul(float(bfe(Wd, 8u * (b & 3u), 8u)), C_1_255));       // v_bfe_u32, v_cvt_f32_ubyte0, clamp
    wm = (mmode != 0u) ? w : 0.0f;
    wl = (mmode != 0u) ? 0.0f : w;
    return true;
}

static Curve eval_curve(const thread CurveIn &c, uint id) {
    // ---- base value
    float4 hd = tload(c.t270, id & 15u, id >> 4);                          // header texel
    float4 base;
    if (!isnan(hd.x)) {
        base = hd;
    } else {
        float V = isnan(hd.z) ? 0.0f : lmul(C_0001, hd.z);
        V = V + hd.w;
        base = c.t270.sample(curve_sampler, float2(c.tNorm, V), level(0.0f));
    }
    Curve r;
    r.acc = base;
    r.mult = float4(1.0f);
    uint bit = 1u << (id & 31u);
    // ---- normal layers (nL not clamped: UNSURE 5 of part 1, transcribed)
    if (c.nL != 0u) {
        for (uint i = 0u; i < c.nL; i++) {
            if ((E(c, 0x4e8u + 4u * i) & bit) == 0u || i == c.k) continue;
            float4 s; float wm, wl;
            if (!layer(c, id, i, bit, s, wm, wl)) continue;
            float4 t1 = s + float4(-1.0f);
            float4 t2 = s - base;                                          // delta against BASE
            float4 fm = fma(t1, float4(wm), float4(1.0f));
            r.acc = fma(t2, float4(wl), r.acc);
            r.mult = lmul4(fm, r.mult);
        }
    }
    // ---- the special layer k, last, a true lerp against the accumulated value
    if (c.nL > c.k) {
        uint i = c.k;
        float4 s; float wm, wl;
        if ((E(c, 0x4e8u + 4u * i) & bit) != 0u && layer(c, id, i, bit, s, wm, wl)) {
            float4 t1 = s + float4(-1.0f);
            float4 t2 = s - r.acc;
            float4 fm = fma(t1, float4(wm), float4(1.0f));
            r.acc = fma(t2, float4(wl), r.acc);
            r.mult = lmul4(fm, r.mult);
        }
    }
    return r;
}

// HASH1 (part 1, C; 0x6e8-0x728).
static inline uint hash1(uint h0, uint K) {
    uint a = mad_u24(C_HMUL, K, h0);
    uint b = mad_u24(C_HMUL, a, K);
    a = (a >> 12) ^ a;
    b = (b >> 12) ^ b;
    a = mad_u24(C_HMUL, b, a);
    return (a & 0x00ffffffu) ^ (a >> 12);
}

// ---- 2.7 ANYHIT: a non-opaque candidate decided by its material word and the alpha test.
// MESH_TRI (part 2, 4.1): the triangle's three vertex indices from mesh buffer A.
static uint3 mesh_tri(HeapP heap, uint nheap, uint A, uint prim) {
    uint hdr0 = hld(heap, nheap, A, 0ul), hdr1 = hld(heap, nheap, A, 4ul);   // buffer_load_dwordx2 (no offen)
    // (The any-hit takes pbase from the wave's first lane (v_readfirstlane s16, 0x2bc8, UNSURE 1):
    // a per-thread port uses the thread's own, which the response does too.)
    uint pbase = ((hdr0 << 4) & 0x001ffff0u) | 12u;                       // v_and_or_b32
    uint P = hld(heap, nheap, A, ulong((prim << 2) + pbase));             // v_lshl_add_u32
    uint mo = (P >> 17) & 0x7ff0u;
    uint Q0 = hld(heap, nheap, A, ulong(mo + 12u)), Q1 = hld(heap, nheap, A, ulong(mo + 16u));   // offen offset:12
    uint ib = ((Q0 << 2) & 0x10000u) | (Q1 & 0xffffu);
    uint base16 = pbase + (hdr1 << 2) + (ib << 1);                         // v_add3_u32
    uint i0 = hld16(heap, nheap, A, base16 + ((P << 1) & 0xfeu));
    uint i1 = hld16(heap, nheap, A, base16 + ((P >> 6) & 0xfeu));
    uint i2 = hld16(heap, nheap, A, base16 + ((P >> 13) & 0xfeu));
    return uint3(i0, i1, i2);
}

// UV(i) of 2.7 from vertex buffer B: two floats (fmt 2) or 16_16_SNORM times dword 31 of B.
static float2 uv_at(HeapP heap, uint nheap, uint B, uint i, uint fmt, uint stride, uint off) {
    uint ad = mad_u24(i, stride, off);                                       // v_mad_u32_u24
    if (fmt == 2u) return float2(fc(hld(heap, nheap, B, ulong(ad))), fc(hld(heap, nheap, B, ulong(ad) + 4ul)));
    float sc = fc(hld(heap, nheap, B, 124ul));                             // offset:124
    uint w = hld(heap, nheap, B, ulong(ad));                               // tbuffer_load_format_xy 16_16_SNORM
    float x = fmax(float(as_type<short>(ushort(w & 0xffffu))) / 32767.0f, -1.0f);
    float y = fmax(float(as_type<short>(ushort(w >> 16))) / 32767.0f, -1.0f);
    return float2(lmul(x, sc), lmul(y, sc));
}

static bool any_hit(const device InstanceMeta *meta, uint nmeta, uint inst, uint geo, uint prim, float bi, float bj,
                    const device uchar *t368, uint n368, HeapP heap, uint nheap, thread uint *sc)
{
    uint dw52 = inst < nmeta ? meta[inst].contribution_flags : 0u;
    // ok = (v34 != 0) && (v35 != 0) holds for every triangle a query reports.
    uint rec = (dw52 & 0x3fffu) + geo;                                     // v70 @0x2a1c-0x2a8c (mask BEFORE the add)
    uint M = mat(t368, n368, rec, 0u);                                     // 0x2a94
    if ((M & 0x3c000u) != 0u) {                                            // 0x2aa0/0x2aac: candidate ignored
        sc[6] += 1u;
        return false;
    }
    uint d1 = mat(t368, n368, rec, 1u), d3 = mat(t368, n368, rec, 3u), d4 = mat(t368, n368, rec, 4u), d13 = mat(t368, n368, rec, 13u);
    float4 st = float4(fc(mat(t368, n368, rec, 17u)), fc(mat(t368, n368, rec, 18u)), fc(mat(t368, n368, rec, 19u)), fc(mat(t368, n368, rec, 20u)));
    float thr = fc(mat(t368, n368, rec, 21u));                             // 0x2ae4
    float w0 = (1.0f - bi) - bj;                                           // 0x2b5c/0x2b70
    uint3 ix = mesh_tri(heap, nheap, d3, prim);                            // 0x2b78-0x2e00
    bool flip = ((d1 >> 6) & 1u) == 1u;                                    // 0x2dd4/0x2df0
    uint va = flip ? ix.z : ix.x, vb = ix.y, vc = flip ? ix.x : ix.z;      // 0x2e04-0x2e0c
    // B = HEAP(d4 << 5) (v_readfirstlane, no waterfall: UNSURE 1; the thread's own here).
    uint H = hld(heap, nheap, d4, 12ul);                                   // 0x2e14 offset:12
    uint fmt = H & 15u, stride = (H >> 3) & 60u, off = (H >> 7) & 0x1fffffcu;   // 0x2e20-0x2e3c (stride: the first lane's, UNSURE 1)
    float2 ua = uv_at(heap, nheap, d4, va, fmt, stride, off);
    float2 ub = uv_at(heap, nheap, d4, vb, fmt, stride, off);
    float2 uc = uv_at(heap, nheap, d4, vc, fmt, stride, off);
    float u = lmul(ua.x, w0), v = lmul(ua.y, w0);                          // 0x2f30/0x2f34
    u = fma(ub.x, bi, u); v = fma(ub.y, bi, v);                            // 0x2f40/0x2f44
    u = fma(uc.x, bj, u); v = fma(uc.y, bj, v);                            // 0x2f48/0x2f4c
    u = fma(u, st.x, st.z); v = fma(v, st.y, st.w);                        // 0x2f50/0x2f58 (R17, R19 / R18, R20)
    // The alpha texture HEAP(d13 << 5), image_sample_l dmask 0x8 at LOD 0 (0x3020-0x304c compute
    // min(0, ...) = 0). The entry's min-LOD clamp (the host's: the title view's clamp and the first
    // resident level) is honoured, as the converter's shaders do: LOD max(0, clamp).
    // A slot past the heap, or one that holds no 2D texture (a buffer view: no texture, or a typed
    // buffer's texture-buffer view, metadata bit 63) reads alpha 0 (the console's: undefined data).
    float alpha = 0.0f;
    if (d13 < nheap && (heap[d13].metadata >> 63) == 0ul && !is_null_texture(heap[d13].texture)) {
        float lod = fmax(0.0f, as_type<float>(uint(heap[d13].metadata & 0xfffffffful)));
        alpha = heap[d13].texture.sample(alpha_sampler, float2(u, v), level(lod)).w;
    }
    if (alpha >= thr) sc[7] += 1u;
    return alpha >= thr;                                                   // 0x3090 v_cmp_ge_f32 (NaN: false)
}

// ---- 2.1-2.9: the traversal. Ray (O, D) over [0, ext): t-min 0 inclusive (0x2984), t-max
// exclusive and shrinking to each committed t (closest hit, 2.6); instance mask s41 (2.4); no
// face culled (2.5: the constant 0); opaque triangles (geometry flag bit 0 with instance flags
// bits 2-3, what rt_accel builds Metal's opacity from) committed by Metal, non-opaque ones decided
// by ANYHIT. What 2.9 reads back from the structure comes from the query (native-tracers.md 4).
struct Hit {
    bool hit;
    float t;
    float bi, bj;     // the hardware's i, j: Metal's barycentric (x, y)
    uint inst;        // Metal's instance index = InstanceIndex (instance dword +112)
    uint geo;         // GeometryIndex (leaf dword +48 >> 8)
    uint prim;        // the leaf's primitive index (+52 / +56)
};

static Hit trace(instance_acceleration_structure tlas, const device InstanceMeta *meta, uint nmeta, uint mask,
                 float3 O, float3 D, float ext, const device uchar *t368, uint n368,
                 HeapP heap, uint nheap, thread uint *sc)
{
    Hit h;
    h.hit = false; h.t = ext; h.bi = 0.0f; h.bj = 0.0f; h.inst = 0u; h.geo = 0u; h.prim = 0u;
    // A zero step (l2 == 0, part 1 E / part 2 UNSURE 7) gives D = (0, 0, 0), which passes the
    // finiteness tests; what the console's node test does with it is not defined by the code.
    // Chosen: no triangle is hit (no point but the origin lies on such a ray, and Metal's query
    // is not defined for a zero direction).
    if (D.x == 0.0f && D.y == 0.0f && D.z == 0.0f) return h;
    // (Nothing lies in [0, ext) for ext <= 0; ext is never NaN after the setup's fallback.)
    if (!(ext > 0.0f)) return h;
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_triangle_cull_mode(triangle_cull_mode::none);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(O, D, 0.0f, ext), tlas, mask, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        float tmax = q.get_committed_intersection_type() == intersection_type::triangle ? q.get_committed_distance() : ext;
        if (!(t >= 0.0f) || !(t < tmax)) continue;                         // 0x2984-0x29a8 (reject 0 > t, t >= tmax)
        sc[5] += 1u;
        float2 b = q.get_candidate_triangle_barycentric_coord();
        if (any_hit(meta, nmeta, q.get_candidate_instance_id(), q.get_candidate_geometry_id(), q.get_candidate_primitive_id(),
                    b.x, b.y, t368, n368, heap, nheap, sc)) {
            q.commit_triangle_intersection();                              // 0x30a4-0x30d4 (the lane goes on)
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        float t = q.get_committed_distance();
        // (Metal's range includes its end; the console's t-max is exclusive.)
        if (t < ext) {
            float2 b = q.get_committed_triangle_barycentric_coord();
            h.hit = true;
            h.t = t;
            h.bi = b.x;
            h.bj = b.y;
            h.inst = q.get_committed_instance_id();
            h.geo = q.get_committed_geometry_id();
            h.prim = q.get_committed_primitive_id();
        }
    }
    return h;
}

// ---- 4.2 VNORMAL: decoders of the packed vertex normals.
static float3 oct(float x, float y) {
    float z = (1.0f - fabs(x)) - fabs(y);
    float t = sat(fmax(-z, -z));                                           // v_max_f32 -z, -z clamp
    float yy = ((0.0f <= y) ? -t : t) + y;
    float xx = ((0.0f <= x) ? -t : t) + x;
    float l2 = lmul(yy, yy); l2 = fma(xx, xx, l2); l2 = fma(z, z, l2);
    float r = rsqrt(l2);
    return float3(lmul(xx, r), lmul(yy, r), lmul(r, z));
}
static float3 oct10(uint w) { return oct(fma(C_2_1023, float(w & 0x3ffu), -1.0f), fma(C_2_1023, float(bfe(w, 10u, 10u)), -1.0f)); }
static float3 oct8(uint w) { return oct(fma(C_2_255, float(w & 0xffu), -1.0f), fma(C_2_255, float((w >> 8) & 0xffu), -1.0f)); }
static float3 un10x3(uint w) {
    return float3(fma(C_2_1023, float(w & 0x3ffu), -1.0f), fma(C_2_1023, float(bfe(w, 10u, 10u)), -1.0f), fma(C_2_1023, float(bfe(w, 20u, 10u)), -1.0f));
}

struct NormalSrc { uint R4, R5, R7, R8, R9, R10, R11, R12; };

static float3 vnormal(HeapP heap, uint nheap, NormalSrc m, uint i) {
    uint ad = i * m.R10 + m.R9;                                            // v_mul_lo_u32 + v_add (0x37b8/0x37dc)
    if (m.R12 == 0u) {
        if (m.R5 == 0u) {
            if (m.R11 > 1u) {                                              // v_cmpx_lt_u32 1, R11
                uint w = hld(heap, nheap, m.R4, ulong(ad));
                return (int(w) < 0) ? oct10(w) : oct8(w);
            }
            float3 n = float3(0.0f, 0.0f, 1.0f);
            if (m.R11 == 0u) n = un10x3(hld(heap, nheap, m.R4, ulong(ad)));
            return n;
        }
        // C = HEAP(R5 << 5): buffer_load_format_x idxen, element (i + R7) * R8. The 32-bit
        // result is used as packed bits (part 2, UNSURE 5): taken as a view of 32-bit elements.
        uint e = (i + m.R7) * m.R8;
        uint w = hld(heap, nheap, m.R5, ulong(e) * 4ul);
        if (m.R11 == 2u) return (int(w) < 0) ? oct10(w) : oct8(w);
        return oct10(w);
    }
    return un10x3(hld(heap, nheap, m.R4, ulong(ad)));
}

// Counters for the host's report line: particles (valid), dropped before the ray (C), rays left
// out by the finiteness tests (E), rays traced, hits, non-opaque candidates, candidates ignored by
// the material word, candidates the alpha test accepted, responses, particles brought to rest,
// particles killed, ground bytes sampled from t265.
kernel void cs_collision_raytraced(
    instance_acceleration_structure t383 [[buffer(0)]],  // T1 dword 24
    const device InstanceMeta *meta [[buffer(1)]],        // t383's instance records
    const device uchar *t259 [[buffer(2)]],               // counts (T1 dword 16, typed)
    const device uchar *t260 [[buffer(3)]],               // bases, 12 bytes (T1 dword 40)
    const device uchar *t269 [[buffer(4)]],               // emitters, 1420 bytes (T1 dword 48)
    device uchar *u31 [[buffer(5)]],                      // particle records, 96 bytes (T1 dword 80)
    const device uchar *t389 [[buffer(6)]],               // previous positions, 12 bytes (T1 dword 8)
    const device uchar *t368 [[buffer(7)]],               // material records, 116 bytes (T0 dword 288)
    const device uchar *t13 [[buffer(8)]],                // (T0 dword 440)
    const device uchar *t369 [[buffer(9)]],               // normal matrices, 64 bytes (T1 dword 32)
    const device uchar *t12 [[buffer(10)]],               // (T0 dword 400)
    device atomic_uint *u32 [[buffer(11)]],               // emitter counts (T1 dword 88)
    const device uchar *b0 [[buffer(12)]],                // (T1 dword 96)
    const device uchar *b34 [[buffer(13)]],               // curve ids (T1 dword 104)
    XH_HEAP_PARAM(HeapP, heap) [[buffer(14)]],          // the ResourceHeap (user data 8)
    constant Args &a [[buffer(15)]],
    device atomic_uint *stats [[buffer(16)]],
    texture2d<float> t270 [[texture(0)]],                 // curve headers / base curves (T1 dword 72)
    texture2d<float> t271 [[texture(1)]],                 // layer tables / layer curves (T1 dword 64)
    texture2d<float> t265 [[texture(2)]],                 // ground mask (T1 dword 56)
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    XH_HEAP_LOCAL(HeapP, heap)
    // ---- A. Entry, particle index, record (0x0-0x17c)
    const uint dw0 = a.dw0;
    uint count = load_format_x(t259, a.b259, a.f259, dw0);                 // 0x34/0x94
    uint gid = (group.x << 6) + local.x;                                   // 0x48 v_lshl_add_u32 v26, s10, 6, v0
    // Threads past the count load nothing, store nothing and kill nothing (v37 = 0).
    // Keep all lanes convergent for the trailing SIMD reductions (no early `return;`).
    uint sc[12] = {};
    uint v37 = 0u;                                                         // death flag (0x16c / 0xc0c / 0x3468)
    if (count > gid) {                                                     // 0xd0 v_cmpx_gt_u32 (unsigned)
    sc[0] = 1u;
    uint base = ldb(t260, a.b260, 12ul * ulong(dw0) + 8ul);                // 0xe0-0xf0
    uint p = base + gid;                                                   // 0xfc
    const bool in31 = p < a.n31;
    uint rec[24];
    for (uint i = 0u; i < 24u; i++) rec[i] = in31 ? ld(u31, ulong(p) * 96ul + ulong(i) * 4ul) : 0u;   // 0x100-0x160

    const ulong e = ulong(dw0) * 1420ul;                                   // s104 @0x234
    #define EM(off) ldb(t269, a.b269, e + ulong(off))
    #define EMF(off) fc(EM(off))

    // ---- B. Curves (0x180-0x2060)
    CurveIn c;
    c.t270 = t270; c.t271 = t271; c.t269 = t269; c.b269 = a.b269; c.e = e;
    c.tNorm = sat(lmul(fc(rec[17]), 1.0f / fc(rec[16])));                 // 0x1c8/0x1d0 v_rcp_f32, v_mul_legacy clamp
    c.w19 = rec[19]; c.w20 = rec[20]; c.w21 = rec[21];
    c.nL = EM(0x4e4);                                                      // s7 @0x254
    c.k = EM(0x578);                                                       // s56 @0x4a0
    #define B34(dw) ldb(b34, a.b34, ulong(dw) * 4ul)

    // ---- C. C1 random scalar, C2, collision-chance drop (0x680-0xc18)
    Curve k1 = eval_curve(c, B34(22));                                     // C1: b34 dw22
    float X = lmul(k1.mult.x, k1.acc.x);                                   // 0x69c
    float Yd = fma(k1.mult.y, k1.acc.y, -X);                               // 0x6c0
    uint h0 = mad_u24(C_HMUL, rec[14], C_HINC);                              // 0x6d0
    Yd = lmul(C_2M24, Yd);                                                 // 0x6dc
    uint r37 = hash1(h0, C_HINC + 37u * C_HMUL);                           // 0x6e8-0x728 (0x5841fed8)
    float C1 = fma(Yd, float(r37), X);                                     // 0x72c/0x730
    Curve k2 = eval_curve(c, B34(23));                                     // C2: b34 dw23 (1 component)
    float C2 = lmul(k2.mult.x, k2.acc.x);                                  // 0xb54
    uint r38 = hash1(h0, C_HINC + 38u * C_HMUL);                           // 0xb2c-0xba8 (0x5902829d)
    float rc = lmul(C_2M24, float(r38));                                   // 0xbb0/0xbb8
    bool drop = ((rec[19] & 12u) != 0u) || (fc(rec[12]) == 0.0f) || (EMF(0x380) < rc);   // 0xbac, 0xb7c, 0xbc4
    bool skip = true;
    if (!drop) skip = EMF(0x37c) > c.tNorm;                                // 0xbe4-0xbfc v_cmp_gt_f32

    if (skip) {
        sc[1] += 1u;
    } else {
        // ---- D. Size, extents (0xc1c-0x2060)
        Curve k3 = eval_curve(c, B34(9));                                  // C3
        Curve k4 = eval_curve(c, B34(10));                                 // C4
        Curve k5 = eval_curve(c, B34(11));                                 // C5
        Curve k6 = eval_curve(c, B34(12));                                 // C6 (b34 dw12 reloaded, s40 @0x19f8)
        float c3x = lmul(k3.mult.x, k3.acc.x), c3y = lmul(k3.mult.y, k3.acc.y);   // 0x10ac
        float c4x = lmul(k4.mult.x, k4.acc.x), c4y = lmul(k4.mult.y, k4.acc.y);   // 0x151c
        float4 a5 = k5.acc, m5 = k5.mult, a6 = k6.acc, m6 = k6.mult;
        uint F = EM(0x258);                                                // s7 @0x1f00
        float dy = c4y - c3y;                                              // 0x1f0c
        float dx = c4x - c3x;                                              // 0x1f18
        const uint K10 = C_HINC + 10u * C_HMUL;                            // 0x43f41911
        uint ha = mad_u24(C_HMUL, K10, h0);                                  // 0x1f1c
        float hx = lmul(a5.x, m5.x) * 0.5f;                                // 0x1f28 div:2
        float hy = lmul(a5.y, m5.y) * 0.5f;                                // 0x1f30
        float hz = lmul(a5.z, m5.z) * 0.5f;                                // 0x1f38
        uint hb = mad_u24(C_HMUL, ha, K10);                                  // 0x1f40
        ha = (ha >> 12) ^ ha;
        hb = (hb >> 12) ^ hb;
        bool same = ((F >> 7) & 1u) == 1u;                                 // 0x1f60-0x1f78
        ha = mad_u24(C_HMUL, hb, ha);                                        // 0x1f68
        hb = mad_u24(C_HMUL, ha, hb);                                        // 0x1f84
        uint ra = (ha & 0x00ffffffu) ^ (ha >> 12);
        uint rb = (hb & 0x00ffffffu) ^ (hb >> 12);
        float fa = lmul(float(ra), C_2M24);                                // 0x1fc8/0x1fd0
        float fb = lmul(float(rb), C_2M24);                                // 0x1fcc/0x1fd8
        float sx0 = fma(fa, dx, c3x);                                      // 0x1fe0
        fb = same ? fa : fb;                                               // 0x1fe4
        float S = EMF(0x264);
        float Sx = lmul(S, EMF(0x26c));                                    // 0x1ff0
        float sy0 = fma(fb, dy, c3y);                                      // 0x1ffc
        float Sy = lmul(S, EMF(0x270));                                    // 0x2000
        float sizeX = lmul(Sx, sx0);                                       // 0x2008
        float hw = lmul(a5.w, m5.w) * 0.5f;                                // 0x200c div:2
        float sizeY = lmul(Sy, sy0);                                       // 0x2018
        float eZ = lmul(hz, sizeX);                                        // 0x201c
        float eW = lmul(hw, sizeX);                                        // 0x2020
        float eX = lmul(hx, sizeY);                                        // 0x2024
        float eY = lmul(hy, sizeY);                                        // 0x2028
        if ((F & 4u) == 0u) {                                              // 0x2014 (uniform)
            float d12 = fc(rec[12]);
            float q0 = lmul(lmul(a6.x, d12), m6.x);                        // 0x2034/0x2044
            float q1 = lmul(lmul(a6.y, d12), m6.y);
            float q2 = lmul(lmul(a6.z, d12), m6.z);
            float q3 = lmul(lmul(a6.w, d12), m6.w);
            eX = fma(S, q0, eX);                                           // 0x2054
            eY = fma(S, q1, eY);
            eZ = fma(S, q2, eZ);
            eW = fma(S, q3, eW);                                           // 0x2060
        }

        // ---- E. The ray from the previous position to the current one (0x2064-0x2260)
        bool in389 = p < a.n389;
        float3 P0 = in389 ? float3(fc(ld(t389, ulong(p) * 12ul)), fc(ld(t389, ulong(p) * 12ul + 4ul)), fc(ld(t389, ulong(p) * 12ul + 8ul))) : float3(0.0f);   // 0x2064
        float3 pos = float3(fc(rec[0]), fc(rec[1]), fc(rec[2]));
        uint g0 = ldb(b0, a.b0, 52ul * 4ul), g1 = ldb(b0, a.b0, 53ul * 4ul), g2 = ldb(b0, a.b0, 54ul * 4ul), g3 = ldb(b0, a.b0, 55ul * 4ul);   // 0x209c
        int ox = (int(g3 << 16)) >> 16;                                    // s_bfe_i32 width 16 offset 0
        int oy = int(g3) >> 16;                                            // s_bfe_i32 width 16 offset 16
        float fox = float(ox), foy = float(oy);                            // 0x20b8/0x20bc
        float ddy = pos.y - P0.y;                                          // 0x20c4
        float cx = lmul(C_1_32, P0.x);                                     // 0x20c8
        float cy = lmul(C_1_32, P0.y);                                     // 0x20d0
        float ddx = pos.x - P0.x;                                          // 0x20d8
        float oxr = P0.x - fc(g0);                                         // 0x20dc
        float l2 = lmul(ddy, ddy);                                         // 0x20e0
        cx = trunc(cx); cy = trunc(cy);                                    // 0x20e4/0x20e8
        float oyr = P0.y - fc(g1);                                         // 0x20ec
        float ddz = pos.z - P0.z;                                          // 0x20f0
        l2 = fma(ddx, ddx, l2);                                            // 0x20f4
        float tx = cx - fox;                                               // 0x20f8
        oxr = fma(C_M32, cx, oxr);                                         // 0x20fc
        float ty = cy - foy;                                               // 0x2104
        oyr = fma(C_M32, cy, oyr);                                         // 0x2108
        l2 = fma(ddz, ddz, l2);                                            // 0x2110
        float ozr = P0.z - fc(g2);                                         // 0x2114
        oxr = fma(C_32, tx, oxr);                                          // 0x2118
        oyr = fma(C_32, ty, oyr);                                          // 0x2120
        float il = rsqrt(l2);                                              // 0x2128 (+inf for l2 == 0)
        float3 D = float3(lmul(il, ddx), lmul(il, ddy), lmul(il, ddz));    // 0x2148-0x2150
        float3 O = float3(oxr, oyr, ozr);
        bool rayout = isnan(O.z) || isnan(O.x) || isnan(O.y) || isinf(O.y) || isinf(O.x) || isinf(O.z)
                   || isnan(D.y) || isnan(D.x) || isnan(D.z) || isinf(D.y) || isinf(D.x) || isinf(D.z);   // 0x212c-0x2260

        // Hit data at 0x3454 (defaults of part 1 E for RAYOUT lanes: no hit).
        Hit h;
        h.hit = false;
        if (rayout) {
            sc[2] += 1u;
        } else {
            // ---- Setup (0x2264-0x23b8, part 2 2.2)
            uint mbits = EM(0x384);                                        // s12 @0x2274
            uint s41 = ((mbits & 1u) != 0u ? 0x40u : 0u) | ((mbits & 14u) != 0u ? 0x80u : 0u);   // 0x22e8-0x230c
            float e1 = fmax(eX, eY), e2 = fmax(eZ, eW);                    // 0x2344/0x2348
            float r = sqrt(fma(e2, e2, lmul(e1, e1)));                     // 0x2360/0x236c/0x2374
            float len = sqrt(l2);                                          // 0x2370
            r = lmul(EMF(0x36c), r);                                       // 0x237c
            float rad = fmax(EMF(0x370), r);                               // 0x2380
            float ext = len + rad;                                         // 0x2388
            ext = (0.0f <= ext) ? ext : C_10000;                           // 0x239c/0x23a8
            sc[3] += 1u;
            h = trace(t383, meta, a.nmeta, s41, O, D, ext, t368, a.n368, heap, a.nheap, sc);
            if (h.hit) sc[4] += 1u;
        }

        // ---- 4.0 Gates (0x3454-0x34e0). v46 = GeometryIndex for a hit (0x3ff: no response; a
        // capped lane cannot occur here).
        bool respond = h.hit && h.geo != 0x3ffu;
        uint ri = 0u;
        if (respond) {
            uint contrib = h.inst < a.nmeta ? (meta[h.inst].contribution_flags & 0x00ffffffu) : 0u;   // 0x32a0/0x32ac
            ri = (h.geo + contrib) & 0x3fffu;                              // 0x3318, 0x347c
            uint R1 = mat(t368, a.n368, ri, 1u);                           // 0x3488
            if ((R1 & 0x110u) != 0u) respond = false;                      // 0x3494-0x34a4
        }
        if (respond) {
            uint R2 = mat(t368, a.n368, ri, 2u);                           // 0x34b4
            uint mid = ldb(t13, a.b13, 0x710ul);                           // 0x34d0 t13 element 0 dword 452
            if (R2 != mid) respond = false;                                // 0x34dc
        }
        if (respond) {
            sc[8] += 1u;
            // ---- 4.1 (0x34e4-0x37e8)
            uint ii = (h.inst & 0xffffu) & 0x7fffu;                        // I.dw112 & 0xffff (0x33ac), & 0x7fff (0x34ec)
            uint R0 = mat(t368, a.n368, ri, 0u);
            uint R3 = mat(t368, a.n368, ri, 3u);
            NormalSrc m;
            m.R9 = mat(t368, a.n368, ri, 9u); m.R10 = mat(t368, a.n368, ri, 10u);
            m.R11 = mat(t368, a.n368, ri, 11u); m.R12 = mat(t368, a.n368, ri, 12u);
            m.R4 = mat(t368, a.n368, ri, 4u); m.R5 = mat(t368, a.n368, ri, 5u);
            m.R7 = mat(t368, a.n368, ri, 7u); m.R8 = mat(t368, a.n368, ri, 8u);
            float bi = h.bi, bj = h.bj;
            float wA = 1.0f - bi;                                          // 0x3518
            bool in369 = ii < a.n369;
            #define M369(off) (in369 ? fc(ld(t369, ulong(ii) * 64ul + ulong(off))) : 0.0f)
            float3 M0 = float3(M369(0), M369(4), M369(8));                 // 0x3524
            float3 M1 = float3(M369(16), M369(20), M369(24));              // 0x352c
            float3 M2 = float3(M369(32), M369(36), M369(40));              // 0x3534
            float w0 = wA - bj;                                            // 0x3564
            uint3 ix = mesh_tri(heap, a.nheap, R3, h.prim);                // (no R1 bit-6 swap here: UNSURE 2)
            // ---- 4.2
            float3 n0 = vnormal(heap, a.nheap, m, ix.x);
            float3 n1 = vnormal(heap, a.nheap, m, ix.y);
            float3 n2 = vnormal(heap, a.nheap, m, ix.z);
            // ---- 4.3 (0x46c4-0x4a1c)
            float nx = lmul(n0.x, w0);                                     // 0x46c4
            float ny = lmul(n0.y, w0);
            float nz = lmul(n0.z, w0);
            float hy = P0.y - pos.y;                                       // 0x46d8
            nx = fma(n1.x, bi, nx); ny = fma(n1.y, bi, ny); nz = fma(n1.z, bi, nz);   // 0x46dc-0x46e4
            float spd = lmul(C_001, fc(rec[12]));                          // 0x46f0
            nx = fma(n2.x, bj, nx); ny = fma(n2.y, bj, ny); nz = fma(n2.z, bj, nz);   // 0x46f8-0x4700
            float tp = h.t + C_M001;                                       // 0x4704
            bool m64clear = (R0 & 64u) == 0u;                              // 0x470c/0x4724
            spd = lmul(spd, C1);                                           // 0x4714
            const uint K36 = C_HINC + 36u * C_HMUL;                        // 0x57817b13
            tp = fmax(0.0f, tp);                                           // 0x4720
            float l = lmul(ny, ny);                                        // 0x4728
            float hz2 = P0.z - pos.z;                                      // 0x472c
            hy = fma(tp, D.y, hy);                                         // 0x4738
            l = fma(nx, nx, l);                                            // 0x4744
            hz2 = fma(tp, D.z, hz2);                                       // 0x4748
            l = fma(nz, nz, l);                                            // 0x474c
            float rr = rsqrt(l);                                           // 0x4750
            bool force = ((EM(0x384) >> 16) & 1u) == 1u;                   // 0x473c-0x47bc
            float ox_ = lmul(rr, nx), oy_ = lmul(rr, ny), oz_ = lmul(nz, rr);   // 0x475c-0x4764
            uint ha = mad_u24(C_HMUL, K36, h0);                              // 0x4768
            float Ny_ = lmul(ox_, M1.x);                                   // 0x4778
            float Nx_ = lmul(ox_, M0.x);                                   // 0x477c
            float Nz_ = lmul(ox_, M2.x);                                   // 0x4780
            uint hb = mad_u24(C_HMUL, ha, K36);                              // 0x4784
            uint a1 = (ha >> 12) ^ ha;                                     // 0x4790/0x47a4
            Ny_ = fma(M1.y, oy_, Ny_); Nx_ = fma(M0.y, oy_, Nx_); Nz_ = fma(M2.y, oy_, Nz_);   // 0x4794-0x479c
            Ny_ = fma(M1.z, oz_, Ny_); Nx_ = fma(M0.z, oz_, Nx_); Nz_ = fma(M2.z, oz_, Nz_);   // 0x47a8-0x47b0
            float hx2 = P0.x - pos.x;                                      // 0x47b4
            uint b1 = (hb >> 12) ^ hb;                                     // 0x47b8/0x47c4
            hx2 = fma(tp, D.x, hx2);                                       // 0x47c0
            a1 = mad_u24(C_HMUL, b1, a1);                                    // 0x47c8
            b1 = mad_u24(C_HMUL, a1, b1);                                    // 0x47d4
            uint ra = (a1 & 0x00ffffffu) ^ (a1 >> 12);                     // 0x47e0-0x47ec
            uint rb = (b1 & 0x00ffffffu) ^ (b1 >> 12);                     // 0x47f0-0x4800
            float rx = lmul(fma(C_2M23, float(ra), -1.0f), C2);            // 0x47fc/0x4804/0x4814
            float L = lmul(Ny_, Ny_);                                      // 0x4818
            float ry = lmul(fma(C_2M23, float(rb), -1.0f), C2);            // 0x4810/0x481c/0x482c
            L = fma(Nx_, Nx_, L); L = fma(Nz_, Nz_, L);                    // 0x4828/0x4830
            float qn = rsqrt(L);                                           // 0x4834
            float3 N = float3(lmul(qn, Nx_), lmul(qn, Ny_), lmul(qn, Nz_));   // 0x4838-0x4840 (v28, v26, v27)
            float3 dir = float3(fc(rec[9]), fc(rec[10]), fc(rec[11]));
            float vn = lmul(dir.y, N.y);                                   // 0x4844
            float dist = lmul(hy, N.y);                                    // 0x4848
            vn = fma(dir.x, N.x, vn);                                      // 0x484c
            dist = fma(hx2, N.x, dist);                                    // 0x4850
            vn = fma(dir.z, N.z, vn) * 2.0f;                               // 0x4854 mul:2
            dist = fma(hz2, N.z, dist);                                    // 0x485c
            uint fl = rec[19] | 2u;                                        // 0x4860
            float3 R = float3(fma(-vn, N.x, dir.x), fma(-vn, N.y, dir.y), fma(-vn, N.z, dir.z));   // 0x4864-0x4874
            float s = fma(-ry, ry, 1.0f);                                  // 0x487c
            float Tz = lmul(R.x, N.y);                                     // 0x4884
            float Tx = lmul(R.y, N.z);                                     // 0x4888
            float Ty = lmul(R.z, N.x);                                     // 0x488c
            s = fma(-rx, rx, s);                                           // 0x4890
            Tz = fma(R.y, N.x, -Tz);                                       // 0x4898
            Tx = fma(R.z, N.y, -Tx);                                       // 0x48a0
            Ty = fma(R.x, N.z, -Ty);                                       // 0x48a8
            s = sqrt(fmax(C_0001, s));                                     // 0x48b0/0x48b8
            float Vx = lmul(s, R.x), Vy = lmul(s, R.y), Vz = lmul(s, R.z); // 0x48bc-0x48c4
            Vx = fma(rx, Tx, Vx); Vy = fma(rx, Ty, Vy); Vz = fma(rx, Tz, Vz);   // 0x48c8-0x48d0
            float Uy = fma(Tz, R.x, -lmul(Tx, R.z));                       // 0x48d4/0x48d8
            float t39 = lmul(Tz, R.y);                                     // 0x48e0
            Vy = fma(ry, Uy, Vy);                                          // 0x48e4
            float Ux = fma(Ty, R.z, -t39);                                 // 0x48e8
            float t38 = lmul(Ty, R.x);                                     // 0x48f0
            float W = lmul(Vy, Vy);                                        // 0x48f4
            Vx = fma(ry, Ux, Vx);                                          // 0x48f8
            float Uz = fma(Tx, R.y, -t38);                                 // 0x48fc
            W = fma(Vx, Vx, W);                                            // 0x4904
            Vz = fma(ry, Uz, Vz);                                          // 0x4908
            W = fma(Vz, Vz, W);                                            // 0x490c
            float wq = rsqrt(W);                                           // 0x4910
            Vy = lmul(Vy, wq); Vx = lmul(Vx, wq); Vz = lmul(Vz, wq);       // 0x4914-0x491c
            float dv = lmul(Vy, N.y); dv = fma(Vx, N.x, dv); dv = fma(Vz, N.z, dv);   // 0x4920-0x4928
            bool keepR = 0.0f > dv;                                        // 0x492c
            dir = keepR ? R : float3(Vx, Vy, Vz);                          // 0x4934-0x4944 (R not renormalised)
            if (m64clear || force) {                                       // 0x494c/0x4950
                float s2 = lmul(spd, spd);                                 // 0x4960
                uint fl6 = rec[19] | 6u;                                   // 0x496c
                if (!(EMF(0x374) < s2)) {                                  // 0x4974 (NaN: rest)
                    fl = fl6;
                    spd = 0.0f;
                    sc[9] += 1u;
                }
            }
            pos.x = fma(dist, N.x, pos.x);                                 // 0x499c
            pos.y = fma(dist, N.y, pos.y);                                 // 0x49a4
            pos.z = fma(dist, N.z, pos.z);                                 // 0x49b0
            uint r47 = hash1(h0, C_HINC + 47u * C_HMUL);                   // 0x49b4-0x49fc (0x5fc7248a)
            float fk = lmul(C_2M24, float(r47));                           // 0x4a04/0x4a08
            bool die = EMF(0x378) >= fk;                                   // 0x4a14
            rec[19] = die ? (fl | 8u) : fl;                                // 0x4a00/0x4a18
            v37 = die ? 1u : 0u;                                           // 0x4a1c
            rec[12] = as_type<uint>(spd);
            rec[9] = as_type<uint>(dir.x); rec[10] = as_type<uint>(dir.y); rec[11] = as_type<uint>(dir.z);
            rec[0] = as_type<uint>(pos.x); rec[1] = as_type<uint>(pos.y); rec[2] = as_type<uint>(pos.z);
        }
    }

    // ---- 5. Join (0x4a24): every valid particle. The ground byte (uniform E[0x384] bit 4).
    if ((EM(0x384) & 16u) != 0u) {                                         // 0x4a28-0x4a44
        float b = C_127;                                                   // 0x4a4c
        if (((rec[19] >> 2) & 1u) == 1u) {                                 // 0x4a48-0x4a5c (current flags)
            float px = fc(rec[0]), py = fc(rec[1]);
            float d158 = fc(ldb(t12, a.b12, 158ul * 4ul)), d159 = fc(ldb(t12, a.b12, 159ul * 4ul));
            float d160 = fc(ldb(t12, a.b12, 160ul * 4ul)), d161 = fc(ldb(t12, a.b12, 161ul * 4ul));   // 0x4a70
            float gy = fma(py, -d160, d159);                               // 0x4a80
            float gx = fma(d160, px, d158);                                // 0x4a88
            float ir = 1.0f / d161;                                        // 0x4a90
            float kk = d161 + (-1.0f);                                     // 0x4a94
            float ay = fma(gy, 2.0f, -1.0f), ax = fma(gx, 2.0f, -1.0f);    // 0x4a9c/0x4aa4
            float d = sqrt(fma(ax, ax, lmul(ay, ay)));                     // 0x4aac-0x4ab4
            d = kk + d;                                                    // 0x4ab8
            float mt = lmul(-d, ir);
            float fade = sat(mt + 1.0f);                                   // 0x4abc v_mad_legacy (unfused) clamp
            b = C_127;                                                     // 0x4ac4
            if (0.0f < fade) {                                             // 0x4acc
                sc[11] += 1u;
                float d162 = fc(ldb(t12, a.b12, 162ul * 4ul)), d163 = fc(ldb(t12, a.b12, 163ul * 4ul));   // 0x4ad4
                // image_sample_lz with no dmask printed: .x (part 2, UNSURE 6).
                float tx = t265.sample(ground_sampler, float2(d162 + gx, d163 + gy), level(0.0f)).x;   // 0x4af4-0x4b08
                float cc = lmul(fade, fma(tx, 2.0f, -1.0f));               // 0x4b20/0x4b28
                float m127 = C_127 * cc;
                b = C_127 + m127;                                          // 0x4b2c v_mac_f32 (unfused)
            }
        }
        // v_cvt_pk_u8_f32 v25, v26, 3, 0 (0x4b38): the hardware's float-to-u8 rule is not in the
        // code (part 2, UNSURE 8). Chosen: round to nearest even, clamped to [0, 255], NaN to 0 (the
        // rule of the RDNA float-to-integer pack conversions as Mesa's ACO uses this instruction
        // for unorm packing); b is in [0, 254] here.
        uint u8 = isnan(b) ? 0u : uint(clamp(rint(b), 0.0f, 255.0f));
        rec[13] = (rec[13] & 0x00ffffffu) | (u8 << 24);                    // 0x4b40
    }

    // ---- 6. The stores (0x4b4c-0x4bac): the whole record, every valid particle; past u31's
    // records the console's stores are dropped.
    if (in31) {
        for (uint i = 0u; i < 24u; i++) *reinterpret_cast<device uint *>(u31 + ulong(p) * 96ul + ulong(i) * 4ul) = rec[i];
    }
    }

    // ---- 0x4bb4-0x4bf8: u32[dw0] += -(killed lanes of the wave): convergent SIMD-coalesced atomic.
    uint killed = simd_sum(v37 != 0u ? 1u : 0u);
    if (killed != 0u && simd_is_first()) {
        if (dw0 < a.n32) atomic_fetch_sub_explicit(&u32[dw0], killed, memory_order_relaxed);
    }
    if (v37 != 0u) sc[10] += 1u;
    for (uint si = 0u; si < 12u; si++) simd_stat_add(stats, si, sc[si]);
}
