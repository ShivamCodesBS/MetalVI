// ComputeSkinningRigidVelocity (8f9eb68d0c6dd5cf), written by hand from the translator's output.
// One thread a vtx: find the vtx's mesh record, decode position / normal / tangent, blend up to
// eight bone matrices (this frame and the last), optional wind bend, optional object matrix, then write
// the skinned position, the packed normal+tangent word and the packed motion vector.
// See ComputeSkinningRigidVelocity.md for the layout and every deliberate choice.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[12];
    device uchar *sv255;
};

// ---- checked buffer access (as the game's build: _ldc / _stc) ----
// A view with its length in words. A load whose word index is not below the length goes through the
// null address (reads zero on Apple GPUs), a store there goes to address 1024 (dropped): no branch.
struct View { device uint *p; uint n; };
static inline View viewOf(constant uchar *_rh, uint handle)
{
    constant _Buf *b = _BUF(handle);
    return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u};
}
static inline uint ld(View v, uint o)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline void st(View v, uint o, uint x)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(1024ul);
    *q = x;
}
static inline float ldf(View v, uint o) { return as_type<float>(ld(v, o)); }
static inline uint2 ld2(View v, uint o) { return uint2(ld(v, o), ld(v, o + 4u)); }
static inline float3 ld3f(View v, uint o) { return as_type<float3>(uint3(ld(v, o), ld(v, o + 4u), ld(v, o + 8u))); }
static inline uint4 ld4(View v, uint o) { return uint4(ld(v, o), ld(v, o + 4u), ld(v, o + 8u), ld(v, o + 12u)); }
static inline float4 ld4f(View v, uint o) { return as_type<float4>(ld4(v, o)); }

// ---- arithmetic helpers ----
// The console's multiply: a zero operand wins over an infinity or NaN in the other (and gives +0).
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float b) { return select(a * b, float3(0.0f), (a == 0.0f) | bool3(b == 0.0f)); }
static inline float4 zmul(float4 a, float b) { return select(a * b, float4(0.0f), (a == 0.0f) | bool4(b == 0.0f)); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
static inline bool nonzero(float x) { return (0.0f < x) || (0.0f > x); }   // false for NaN
static inline float3 normalized(float3 v)
{
    float r = rsqrt(fma(v.z, v.z, fma(v.x, v.x, v.y * v.y)));
    return zmul(v, r);
}

// A 3x4 bone matrix: three rows of four.
struct Mat34 { float4 r0, r1, r2; };
static inline float3 rotate(Mat34 m, float3 v)
{
    float3 cx = float3(m.r0.x, m.r1.x, m.r2.x), cy = float3(m.r0.y, m.r1.y, m.r2.y), cz = float3(m.r0.z, m.r1.z, m.r2.z);
    return fma(cz, float3(v.z), fma(cy, float3(v.y), zmul(cx, v.x)));
}
static inline float3 transform(Mat34 m, float3 v) { return rotate(m, v) + float3(m.r0.w, m.r1.w, m.r2.w); }
// A matrix is usable only if its diagonal has no zero (and no NaN).
static inline bool usable(Mat34 m) { return nonzero(m.r0.x) && nonzero(m.r1.y) && nonzero(m.r2.z); }

// Three rows of a bone matrix at byte offset o. One length check for the twelve words when they
// are all inside the view (always, for real data); word by word, as the checked original, when not.
static inline Mat34 ld_bone(View v, uint o)
{
    uint i = o >> 2u;
    if (i + 12u <= v.n && i < 0x40000000u) {
        device packed_float4 *q = reinterpret_cast<device packed_float4 *>(v.p + i);
        return Mat34{float4(q[0]), float4(q[1]), float4(q[2])};
    }
    return Mat34{ld4f(v, o), ld4f(v, o + 16u), ld4f(v, o + 32u)};
}

// Bone index through the mesh's bone-remap table: a 4096-bit set, 16 bits a word with the running
// count of set bits in the word's upper half.
static inline uint remap_bone(View misc, uint table, uint bone)
{
    uint word = ld(misc, (1020u & (bone >> 2u)) + table);
    uint mask = word & 0xffffu;
    uint bit = 1u << (bone & 15u);
    return (mask & bit) != 0u ? (word >> 16u) + popcount(mask & (bit - 1u)) + 1u : 0u;
}

static inline uint4 load_bone_indices(View vb, uint2 stream, uint local)
{
    if (stream.y == 16u) return ld4(vb, (local << 4u) + stream.x);
    if (stream.y == 8u) {
        uint2 h = ld2(vb, (local << 3u) + stream.x);
        return uint4(h.x & 65535u, h.x >> 16u, h.y & 65535u, h.y >> 16u);
    }
    uint b = ld(vb, local * stream.y + stream.x);
    return uint4(b & 255u, (b >> 8u) & 255u, (b >> 16u) & 255u, b >> 24u);
}
static inline float4 load_weights(View vb, uint2 stream, uint local)
{
    uint w = ld(vb, local * stream.y + stream.x);
    return 0.003921569f * float4(uint4(w, w >> 8u, w >> 16u, w >> 24u) & 255u);
}

// The weighted sum of bone matrices, this frame's palette and the last one's together.
struct Blend {
    View bones, misc;
    uint remapTable, nowBase, lastBase;
    Mat34 now, last;
    uint slot(uint bone) const
    {
        if (remapTable != 0xffffffffu) bone = remap_bone(misc, remapTable, bone);
        return bone & 4095u;
    }
    void first(uint bone, float w)
    {
        uint b = slot(bone);
        Mat34 a = ld_bone(bones, (b + nowBase) * 48u), l = ld_bone(bones, (lastBase + b) * 48u);
        now = Mat34{zmul(a.r0, w), zmul(a.r1, w), zmul(a.r2, w)};
        last = Mat34{zmul(l.r0, w), zmul(l.r1, w), zmul(l.r2, w)};
    }
    void add(uint bone, float w)
    {
        uint b = slot(bone);
        Mat34 a = ld_bone(bones, (b + nowBase) * 48u), l = ld_bone(bones, (lastBase + b) * 48u);
        float4 wv = float4(w);
        now = Mat34{fma(a.r0, wv, now.r0), fma(a.r1, wv, now.r1), fma(a.r2, wv, now.r2)};
        last = Mat34{fma(l.r0, wv, last.r0), fma(l.r1, wv, last.r1), fma(l.r2, wv, last.r2)};
    }
};

// Octahedral unit vector from two [-1, 1] coordinates.
static inline float3 oct_decode(float ox, float oy)
{
    float oz = (1.0f - fabs(ox)) - fabs(oy);
    float t = sat(-oz);
    float x = ((0.0f <= ox) ? -t : t) + ox;
    float y = ((0.0f <= oy) ? -t : t) + oy;
    float r = rsqrt(fma(oz, oz, fma(x, x, y * y)));
    return float3(zmul(x, r), zmul(y, r), zmul(r, oz));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint tableA = _ab.ud[4], tableB = _ab.ud[5], firstRecord = _ab.ud[6], recordCount = _ab.ud[7];
    const uint flags = _ab.ud[8], windOffset = _ab.ud[9];
    const uint vtx = (_gid.x << 5u) + _lid.x;

    // ---- the mesh record that owns this vtx ----
    // The original has every thread walk the records in order until one's vertex range holds its
    // vertex (first match wins, at most 4096 looked at). Here the 32 threads of a group share the walk:
    // thread k reads records k, k+32, ... and marks, for each of the group's 32 consecutive vertices a
    // record covers, the lowest such record index. Same answer, a 32nd of the loads.
    View records = viewOf(_rh, (tableA + 448u) >> 5u);
    threadgroup atomic_uint owner[32];
    atomic_store_explicit(&owner[_lid.x], 0xffffffffu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint groupBase = _gid.x << 5u;
        const uint looked = min(recordCount, 4096u);
        for (uint i = _lid.x; i < looked; i += 32u) {
            uint2 range = ld2(records, (i + firstRecord) * 176u + 64u);
            uint end = range.x + range.y;                 // may wrap, then nothing matches (as in the original)
            if (end <= groupBase || end <= range.x) continue;
            uint lo = range.x > groupBase ? range.x - groupBase : 0u;
            uint hi = min(end - groupBase, 32u);
            for (uint v = lo; v < hi; v++) atomic_fetch_min_explicit(&owner[v], i, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint record = atomic_load_explicit(&owner[_lid.x], memory_order_relaxed);
    if (record != 0xffffffffu) record += firstRecord;
    if (record == 0xffffffffu) return;

    const uint R = record * 176u;
    uint2 positionStream = ld2(records, R);            // offset, stride
    uint2 normalStream = ld2(records, R + 8u);
    uint2 tangentStream = ld2(records, R + 16u);
    uint2 boneStream = ld2(records, R + 24u);
    uint2 palette = ld2(records, R + 56u);             // .x first bone, .y output texture and stride
    uint firstVertex = ld(records, R + 64u);
    uint vertexBuffer = ld(records, R + 72u);
    uint outBase = ld(records, R + 76u) & 0x00ffffffu;
    float rigid = ldf(records, R + 100u);
    uint boneBase = uint(ldf(records, R + 116u));
    uint objectOffset = ld(records, R + 124u);
    uint2 instance = ld2(records, R + 168u);           // floats: object slot, last frame's first bone

    const bool remapFlag = (flags & 2u) != 0u;
    const uint outTexture = palette.y & 0x00ffffffu;
    const uint outStride = palette.y >> 24u;
    const uint local = vtx - firstVertex;
    const uint outVertex = outBase + vtx;
    uint remapTable = 0xffffffffu;
    if (remapFlag) remapTable = uint(ldf(records, R + 96u));
    const bool noRemap = remapTable == 0xffffffffu;

    View vb = viewOf(_rh, vertexBuffer & 0x07ffffffu);
    View misc = viewOf(_rh, (tableA + 736u) >> 5u);
    View bones = viewOf(_rh, (tableA + 32u) >> 5u);

    // ---- position ----
    float3 p;
    if (positionStream.y == 12u) {
        p = ld3f(vb, local * 12u + positionStream.x);
    } else {
        // 24:24:16 fixed point, scale and bias in the vtx buffer's header; the header's mode word
        // says which axis each field is.
        uint4 bias = ld4(vb, 96u);
        float3 scale = ld3f(vb, 112u);
        uint2 w = ld2(vb, local * positionStream.y + positionStream.x);
        float a = fma(float(w.x >> 8u), scale.x, as_type<float>(bias.x));
        float b = fma(float((w.x & 255u) | ((w.y & 0xffffu) << 8u)), scale.y, as_type<float>(bias.y));
        float c = fma(float(w.y >> 16u), scale.z, as_type<float>(bias.z));
        p = bias.w == 0u ? float3(c, b, a) : bias.w == 1u ? float3(b, c, a) : float3(a, b, c);
    }

    // ---- normal, tangent, handedness ----
    float3 n, t;
    float handed;
    uint nw = ld(vb, local * normalStream.y + normalStream.x);
    if (tangentStream.y == 0u) {
        if (int(nw) < 0) {
            // octahedral normal (10:10) and the tangent as an angle (10) about it
            n = oct_decode(fma(0.0019550342f, float(nw & 1023u), -1.0f), fma(0.0019550342f, float((nw >> 10u) & 1023u), -1.0f));
            float angle = fma(float((nw >> 20u) & 1023u), 0.0061419215f, -3.1415927f);
            float turns = fma(angle, 0.15915494f, -trunc(0.15915494f * angle));
            float f = (turns == 0.0f) ? turns : (turns - rint(turns));
            float s = (fabs(f) == 0.5f) ? 0.0f : sin(f * 6.2831855f);
            float c = (fabs(f) == 0.25f) ? 0.0f : cos(f * 6.2831855f);
            // branchless orthonormal basis about n (sign = copysign(1, n.z))
            float sgn = (0.0f <= n.z) ? 1.0f : -1.0f;
            float inv = 1.0f / (n.z + sgn);
            float sx = zmul(sgn, n.x);
            float yi = zmul(n.y, inv);
            float xy = zmul(yi, n.x);
            float m11 = fma(zmul(inv, n.x), sx, -1.0f);
            t.x = fma(m11, c, -zmul(xy, s));
            t.y = fma(zmul(sgn, xy), c, -zmul(fma(yi, n.y, -sgn), s));
            t.z = fma(sx, c, -zmul(n.y, s));
        } else {
            // two octahedral vectors, 8:8 and 7:7
            n = oct_decode(fma(0.007843138f, float(nw & 255u), -1.0f), fma(0.007843138f, float((nw >> 8u) & 255u), -1.0f));
            t = oct_decode(fma(0.015748031f, float((nw >> 16u) & 127u), -1.0f), fma(0.015748031f, float((nw >> 23u) & 127u), -1.0f));
        }
        handed = ((nw >> 30u) & 1u) != 0u ? -1.0f : 1.0f;
    } else {
        // separate 10:10:10 normal and tangent words
        uint tw = ld(vb, local * tangentStream.y + tangentStream.x);
        n = fma(float3(0.0019550342f), float3(uint3(nw, nw >> 10u, nw >> 20u) & 1023u), float3(-1.0f));
        t = fma(float3(0.0019550342f), float3(uint3(tw, tw >> 10u, tw >> 20u) & 1023u), float3(-1.0f));
        handed = tw > 0x3fffffffu ? 1.0f : -1.0f;
    }

    // ---- bone indices and weights ----
    // Rigid meshes: one bone, weight 1. Skinned: one or two sets of four byte weights with four
    // indices each (dwords, words or bytes by the stream's stride).
    uint4 boneA = uint4(0u), boneB = uint4(0u);
    float4 weightA = float4(1.0f, 0.0f, 0.0f, 0.0f), weightB = float4(0.0f);
    bool twoSets = false;
    if (nonzero(rigid)) {
        uint b = boneStream.x;
        if (boneStream.y != 0u) {
            uint o = local * boneStream.y + boneStream.x;
            b = (ld(vb, o & 0xfffffffcu) >> ((o << 3u) & 24u)) & (boneStream.y == 2u ? 65535u : 255u);
        }
        boneA.x = b + boneBase;
    } else {
        uint2 secondStream = ld2(records, R + 40u);
        twoSets = secondStream.y != 0u;
        boneA = load_bone_indices(vb, boneStream, local) + boneBase;
        weightA = load_weights(vb, ld2(records, R + 32u), local);
        if (twoSets) {
            boneB = load_bone_indices(vb, secondStream, local) + boneBase;
            weightB = load_weights(vb, ld2(records, R + 48u), local);
        }
    }

    // ---- blend this frame's and last frame's matrices ----
    // Weights are used in order and the first zero (or NaN) one ends the list, as in the original.
    Blend blend;
    blend.bones = bones;
    blend.misc = misc;
    blend.remapTable = remapTable;
    blend.nowBase = palette.x;
    blend.lastBase = uint(as_type<float>(instance.y));
    blend.first(boneA.x, weightA.x);
    if (nonzero(weightA.y)) {
        blend.add(boneA.y, weightA.y);
        if (nonzero(weightA.z)) {
            blend.add(boneA.z, weightA.z);
            if (nonzero(weightA.w)) {
                blend.add(boneA.w, weightA.w);
                if (twoSets && nonzero(weightB.x)) {
                    blend.add(boneB.x, weightB.x);
                    if (nonzero(weightB.y)) {
                        blend.add(boneB.y, weightB.y);
                        if (nonzero(weightB.z)) {
                            blend.add(boneB.z, weightB.z);
                            if (nonzero(weightB.w)) blend.add(boneB.w, weightB.w);
                        }
                    }
                }
            }
        }
    }
    const Mat34 now = blend.now, last = blend.last;

    // ---- wind bend (meshes without a remap table and with bone base 0, when the frame has wind) ----
    const bool wind = noRemap && boneBase == 0u && remapFlag && windOffset != 0xffffffffu;
    if (wind) {
        float4 g16 = ld4f(misc, windOffset + 16u);
        if (0.0f >= (g16.y - g16.x)) {
            p = float3(0.0f);
        } else {
            float limit = ldf(misc, windOffset + 80u);
            float radius = as_type<float>(532487669u + uint(int(as_type<uint>(fma(p.z, p.z, p.y * p.y))) >> 1u));   // rough sqrt
            if (!(limit == 0.0f || limit > radius)) {
                float3 c2 = ld3f(misc, objectOffset + 32u), c3 = ld3f(misc, objectOffset + 48u);
                float3 c0 = ld3f(misc, objectOffset), c1 = ld3f(misc, objectOffset + 16u);
                float4 g32 = ld4f(misc, windOffset + 32u), g64 = ld4f(misc, windOffset + 64u);
                float4 g0 = ld4f(misc, windOffset), g48 = ld4f(misc, windOffset + 48u);
                float3 camera = ld4f(viewOf(_rh, (tableB + 256u) >> 5u), 0u).xyz;
                float3 s = transform(now, p);
                float3 world = camera + fma(float3(s.z), c2, fma(float3(s.y), c1, fma(float3(s.x), c0, c3)));
                float span = g16.y - g32.y;
                float invLength = 1.0f / g16.w;
                float da = g32.x - fma(g48.z, world.z, fma(g48.x, world.x, zmul(g48.y, world.y)));
                float db = g64.w - fma(g64.z, world.z, fma(g64.x, world.x, zmul(g64.y, world.y)));
                float gate = (0.0f > fma(span, invLength, -radius)) ? 0.0f : 1.0f;
                float squash = (as_type<uint>(db) & 0x7fffffffu) == 0u ? db : fmin(0.0f, db);
                float push = zmul(g0.w, sat(zmul(zmul(((as_type<uint>(da) & 0x7fffffffu) == 0u ? 0.0f : fmax(0.0f, da)), gate), 1.0f / g0.x)));
                float bend = 0.0f;
                if (0.0f <= da) {
                    float d = span - g32.w;
                    float u = sat(zmul(zmul(g16.w, fma(-d, invLength, radius)), 1.0f / (g16.y - d)));
                    float v = sat(zmul(push, 1.0f / (g16.z - g32.y)));
                    bend = zmul(fma(zmul(v * v, zmul(0.70000005f, g32.z)), fma(v, -2.0f, 3.0f), 0.5f),
                                sat(fma(zmul(u * u, g48.w - g32.x), (-2.0f * u) + 3.0f, da)));
                }
                float y = fma(g0.y, bend, p.y), z = fma(g0.z, bend, p.z);
                p = float3(fma(push, p.x, p.x), fma(y, squash, y), fma(z, squash, z));
            }
        }
    }

    // ---- skin ----
    float3 skinned = float3(0.0f);
    if (usable(now)) {
        skinned = transform(now, p);
        n = normalized(rotate(now, n));
        t = normalized(rotate(now, t));
    }

    // ---- object matrix (columns c0..c3 in the misc buffer) ----
    float3 lastIn = p;
    if (remapFlag && !wind && objectOffset != 0xffffffffu) {
        float3 c0 = ld3f(misc, objectOffset), c1 = ld3f(misc, objectOffset + 16u);
        float3 c2 = ld3f(misc, objectOffset + 32u), c3 = ld3f(misc, objectOffset + 48u);
        skinned = fma(c2, float3(skinned.z), fma(c1, float3(skinned.y), fma(c0, float3(skinned.x), c3)));
        n = fma(float3(n.z), c2, fma(float3(n.y), c1, zmul(c0, n.x)));
        t = fma(float3(t.z), c2, fma(float3(t.y), c1, zmul(c0, t.x)));
        lastIn = fma(c2, float3(p.z), fma(c1, float3(p.y), zmul(c0, p.x))) + c3;
    }
    float3 before = usable(last) ? transform(last, lastIn) : skinned;

    // ---- pack normal (octahedral 10:10) and tangent (angle about it, 10 bits) ----
    float s = 1.0f / ((fabs(n.y) + fabs(n.x)) + fabs(n.z));
    float fold = sat(zmul(n.z, -s));
    float ox = fma(n.x, s, (0.0f <= zmul(n.x, s)) ? fold : -fold);
    float oy = fma(n.y, s, (0.0f <= zmul(n.y, s)) ? fold : -fold);
    uint packed = uint(fma(1023.0f, sat(fma(ox, 0.5f, 0.5f)), 0.5f)) | (uint(fma(1023.0f, sat(fma(oy, 0.5f, 0.5f)), 0.5f)) << 10u);
    {
        // the normal as the reader will decode it, and the tangent's angle in that normal's basis
        float oz = (1.0f - fabs(ox)) - fabs(oy);
        float tt = sat(-oz);
        float x = ((0.0f <= ox) ? -tt : tt) + ox;
        float y = ((0.0f <= oy) ? -tt : tt) + oy;
        float r = rsqrt(fma(oz, oz, fma(x, x, y * y)));
        float dx = zmul(x, r), dy = zmul(y, r);
        float sgn = (0.0f <= zmul(r, oz)) ? 1.0f : -1.0f;
        float sx = zmul(sgn, dx);
        float inv = 1.0f / fma(r, oz, sgn);
        float yi = zmul(dy, inv);
        float xy = zmul(yi, dx);
        float cosA = fma(t.z, sx, fma(t.x, fma(zmul(inv, dx), sx, -1.0f), zmul(t.y, zmul(sgn, xy))));
        float lo = fmin(cosA, -1.0f);
        float cl = isnan(cosA) ? fmin(lo, 1.0f) : fmax(lo, fmin(fmax(cosA, -1.0f), 1.0f));
        float a = fabs(cl);
        float root = sqrt(1.0f - a);
        float poly = fma(a, fma(a, fma(a, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        float acosA = !(0.0f <= cl) ? fma(-root, poly, 3.1415927f) : root * poly;
        float side = (0.0f > fma(t.z, dy, fma(t.x, xy, zmul(t.y, fma(yi, dy, -sgn))))) ? 0.15915494f : -0.15915494f;
        packed |= uint(fma(1023.0f, sat(fma(side, acosA, 0.5f)), 0.5f)) << 20u;
    }
    packed |= (0.0f > handed) ? 0xc0000000u : 0x80000000u;

    // ---- outputs ----
    View positions = viewOf(_rh, (tableB + 224u) >> 5u);
    uint3 pb = as_type<uint3>(skinned);
    st(positions, outVertex * 12u, pb.x);
    st(positions, outVertex * 12u + 4u, pb.y);
    st(positions, outVertex * 12u + 8u, pb.z);
    const uint texel = outVertex * outStride;
    _TEX(_Tbfw, outTexture).write(float4(as_type<float>(packed)), uint(texel));

    if (palette.y > 0x01ffffffu) {
        // motion in the object's frame: this frame's object matrix on the new position minus last
        // frame's on the old one, packed as three magnitudes sharing one exponent plus sign bits.
        View objects = viewOf(_rh, (tableB + 64u) >> 5u);
        uint slot = uint(as_type<float>(instance.x)) << 1u;
        uint o = slot * 64u, lo = (slot | 1u) * 64u;
        float3 a3 = ld3f(objects, o + 48u), a0 = ld3f(objects, o), a1 = ld3f(objects, o + 16u), a2 = ld3f(objects, o + 32u);
        float3 b0 = ld3f(objects, lo), b1 = ld3f(objects, lo + 16u), b3 = ld3f(objects, lo + 48u), b2 = ld3f(objects, lo + 32u);
        float3 here = fma(a2, float3(skinned.z), fma(a1, float3(skinned.y), fma(a0, float3(skinned.x), a3)));
        float3 d = fma(-b2, float3(before.z), fma(-b1, float3(before.y), fma(-b0, float3(before.x), here)) - b3);
        float3 m = fabs(d);
        float3 lo3 = fmin(m, float3(0.0f));
        float3 c = select(fmax(lo3, fmin(fmax(m, float3(0.0f)), float3(65408.0f))), fmin(lo3, float3(65408.0f)), isnan(m));
        float big = fmax(fmax(fmax(1.5258789e-5f, c.x), c.y), c.z);
        uint eBits = 0x7f800000u & (125845504u + as_type<uint>(big));
        uint3 q = as_type<uint3>(float3(as_type<float>(eBits)) + c);
        uint v = ((!(0.0f <= d.x)) ? 1u : 0u) | ((0.0f <= d.y) ? 0u : 512u) | ((0.0f <= d.z) ? 0u : 262144u) | (510u & q.x);
        v |= 0xfffbfc00u & ((q.z << 18u) | ((eBits << 4u) + 268435456u) | (q.y << 9u));
        _TEX(_Tbfw, outTexture).write(float4(as_type<float>(v)), uint(1u + texel));
    }
}
