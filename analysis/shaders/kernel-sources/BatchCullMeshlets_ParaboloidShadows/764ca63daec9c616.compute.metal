#pragma clang fp contract(off)
// CS_BatchCullMeshlets_ParaboloidShadows (764ca63daec9c616), hand-written.
// One thread group per batch, one thread per meshlet (64 a group). A meshlet that survives the
// enabled tests (normal cone, light-range sphere, shadow-volume planes, frustum, hierarchical
// depth) is appended to the output list.
// Interface (main0, resource layout) is the translator's; see BatchCullMeshlets_ParaboloidShadows.md.
#include <metal_stdlib>
using namespace metal;

// ---- interface, as the host binds it -------------------------------------------------------
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
typedef texture2d<float, access::sample> _T2fs;
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

// ---- raw loads (byte offset, word aligned, unchecked like the original's) ------------------
// A buffer view with its length in words. The game builds the translated function with checked
// accesses (_ldc: a load whose word index is not below the view's length reads zero), and the host
// gives a hand-written kernel no checks, so every load goes through here. As in the translated
// source the check does not branch: past the end the load goes through the null address, which
// reads zero on Apple GPUs.
struct View { device uint *p; uint n; uint bytes; };
static inline View viewOf(constant _Buf *b) { return View{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u, uint(b->meta)}; }
static inline uint ldU(View v, uint o)
{
    uint i = o >> 2u;
    device uint *q = i < v.n ? v.p + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline float ldF(View p, uint o) { return as_type<float>(ldU(p, o)); }
static inline float2 ld2(View p, uint o) { return float2(ldF(p, o), ldF(p, o + 4u)); }
static inline float3 ld3(View p, uint o) { return float3(ldF(p, o), ldF(p, o + 4u), ldF(p, o + 8u)); }
static inline float4 ld4(View p, uint o) { return float4(ldF(p, o), ldF(p, o + 4u), ldF(p, o + 8u), ldF(p, o + 12u)); }
static inline int sext16(uint v) { return int(v << 16u) >> 16; }

// The console's multiply: a zero operand wins over an infinity. Used only where an infinity
// can really arrive (a reciprocal or reciprocal square root of zero); see the .md.
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// x*x + y*y + z*z in the original's rounding order.
static inline float lengthSq(float3 v) { return fma(v.z, v.z, fma(v.y, v.y, v.x * v.x)); }

// ---- 3x4 transform: world = ax*p.x + ay*p.y + az*p.z + t -----------------------------------
// Stored as 12 floats: ax.xyz, t.x, ay.xyz, t.y, az.xyz, t.z.
struct Xform { float3 ax, ay, az, t; };

static inline Xform loadXform(View p, uint o)
{
    float4 r0 = ld4(p, o), r1 = ld4(p, o + 16u), r2 = ld4(p, o + 32u);
    return Xform{ r0.xyz, r1.xyz, r2.xyz, float3(r0.w, r1.w, r2.w) };
}
static inline float3 rotate(Xform m, float3 v) { return fma(float3(v.z), m.az, fma(float3(v.y), m.ay, v.x * m.ax)); }

// ---- per-view constants (456-byte record), byte offsets ------------------------------------
enum : uint {
    kViewBatchBase      = 0,    // byte offset of batch record 0 in the scene buffer
    kViewTransformBase  = 4,    // byte offset of the plain 48-byte transform table
    kViewMatrix         = 12,   // 4 columns of 4 floats, world (camera relative) -> view
    kViewProj           = 76,   // 16 floats, column major, view -> clip
    kViewWorldToClip    = 140,  // 16 floats, column major, world (camera relative) -> clip
    kViewCameraOrigin   = 204,  // float3, subtracted from instance translations
    kViewCameraCell     = 216,  // two int16: camera's 32-unit cell (x low, y high)
    kViewDirection      = 220,  // float3, cone test for parallel projection
    kViewEye            = 232,  // float3, cone test for perspective projection
    kViewLightSphere    = 244,  // float4: light position, range (<= 0: no range test)
    kViewPlanes         = 260,  // up to 12 planes of 4 floats (xyz normal, w distance)
    kViewPlaneCount     = 452,
};
enum : uint { kCullCone = 1, kCullFrustum = 2, kCullOcclusion = 4, kConeParallel = 8 };

// ---- tests ----------------------------------------------------------------------------------

// Sphere against the four side planes (left, right, top, bottom), planes taken from the
// projection matrix and normalised over all four components, as the original does.
static bool sphereInFrustum(View view, float3 center, float radius)
{
    if (!(0.0f < radius)) return false;

    float3 v = fma(float3(center.z), ld3(view, kViewMatrix + 32u),
               fma(float3(center.y), ld3(view, kViewMatrix + 16u), center.x * ld3(view, kViewMatrix)))
             + ld3(view, kViewMatrix + 48u);

    const uint P = kViewProj;
    float4 rowX = float4(ldF(view, P),       ldF(view, P + 16u), ldF(view, P + 32u), ldF(view, P + 48u));
    float4 rowY = float4(ldF(view, P + 4u),  ldF(view, P + 20u), ldF(view, P + 36u), ldF(view, P + 52u));
    float4 rowW = float4(ldF(view, P + 12u), ldF(view, P + 28u), ldF(view, P + 44u), ldF(view, P + 60u));

    float4 planes[4] = { rowW + rowX, rowW - rowX, rowW - rowY, rowW + rowY };
    for (int i = 0; i < 4; ++i) {
        float4 p = planes[i];
        float inv = rsqrt(fma(p.z, p.z, fma(p.w, p.w, fma(p.x, p.x, p.y * p.y))));
        float d = fma(v.z, inv * p.z, fma(inv, p.w, fma(v.x, inv * p.x, v.y * (inv * p.y))));
        if (!(d >= -radius)) return false;
    }
    return true;
}

// The sphere's bounding box against the depth pyramid (reversed depth: 1 is near, the pyramid
// keeps the farthest value). Visible unless the box's nearest depth is behind every covered texel.
static bool boxVisibleInDepthPyramid(View view, float2 pyramidSize, _T2fs pyramid,
                                     float3 center, float radius)
{
    float4 c0 = ld4(view, kViewWorldToClip),       c1 = ld4(view, kViewWorldToClip + 16u);
    float4 c2 = ld4(view, kViewWorldToClip + 32u), c3 = ld4(view, kViewWorldToClip + 48u);
    float3 lo = center - radius, hi = center + radius;

    float4 clip[8];
    float nearest = -1.0f;
    for (int i = 0; i < 8; ++i) {
        float3 p = float3((i & 1) ? hi.x : lo.x, (i & 2) ? hi.y : lo.y, (i & 4) ? hi.z : lo.z);
        float4 c = c3 + fma(float4(p.z), c2, fma(float4(p.y), c1, p.x * c0));
        clip[i] = c;
        float depth = (c.z <= c.w) ? mulz(c.z, 1.0f / c.w) : 1.0f;
        nearest = fmax(nearest, depth);
    }
    if (!(1.0f > nearest)) return true;             // touches or crosses the near plane

    float2 ndcMin = float2(1.0f), ndcMax = float2(-1.0f);
    for (int i = 0; i < 8; ++i) {
        float inv = 1.0f / clip[i].w;
        float2 ndc = float2(mulz(clip[i].x, inv), mulz(clip[i].y, inv));
        ndcMin = fmin(ndcMin, ndc);
        ndcMax = fmax(ndcMax, ndc);
    }

    // Texel rectangle on the pyramid's power-of-two base level.
    float baseW = exp2(floor(log2(pyramidSize.x * 0.5f)));
    float baseH = exp2(floor(log2(pyramidSize.y * 0.5f)));
    float x0 = floor(mulz(baseW, fma(ndcMin.x,  0.5f, 0.5f)));
    float x1 = ceil (mulz(baseW, fma(ndcMax.x,  0.5f, 0.5f)));
    float y0 = floor(mulz(baseH, fma(ndcMax.y, -0.5f, 0.5f)));
    float y1 = ceil (mulz(baseH, fma(ndcMin.y, -0.5f, 0.5f)));

    // Finest level where the rectangle is at most 4x4 texels: try one finer than the estimate.
    float coarse = fmax(0.0f, -1.0f + ceil(log2(fmax(x1 - x0, y1 - y0))));
    float level  = fmax(0.0f, -1.0f + coarse);
    float scale = 0.0f;
    int tx = 0, ty = 0, cols = 0, rows = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        scale = exp2(-level);
        tx = int(floor(mulz(scale, x0)));
        ty = int(floor(mulz(scale, y0)));
        cols = int(uint(int(ceil(mulz(scale, x1)))) - uint(tx));
        rows = int(uint(int(ceil(mulz(scale, y1)))) - uint(ty));
        if (cols <= 4 && rows <= 4) break;
        level = coarse;
    }

    float u = (0.5f + float(tx)) * (1.0f / floor(mulz(scale, baseW)));
    float v = (0.5f + float(ty)) * (1.0f / floor(mulz(scale, baseH)));

    float farthest = 1.0f;
    if (cols > 0 && rows > 0) {
        uint lod = uint(rint(fmax(level, 0.0f)));
        bool none = is_null_texture(pyramid);
        float w = float(none ? 0u : pyramid.get_width(lod));
        float h = float(none ? 0u : pyramid.get_height(lod));
        float su = u * w;
        float sv = v * h;
        float fx = floor(su - 0.5f);
        float fy = floor(sv - 0.5f);
        cols = min(cols, 4);
        rows = min(rows, 4);
        for (int j = 0; j < rows; ++j) {
            uint y = uint(int(fmin(fmax(fy + float(j), 0.0f), h - 1.0f)));
            for (int i = 0; i < cols; ++i) {
                uint x = uint(int(fmin(fmax(fx + float(i), 0.0f), w - 1.0f)));
                farthest = fmin(farthest, pyramid.read(uint2(x, y), lod).x);
            }
        }
    }
    return nearest >= farthest;
}

// Append one survivor: bump the batch's counter, store the id at base + old count.
static inline void appendMeshlet(constant uchar *_rh, uint table, uint counterOffset, uint listBase, uint id)
{
    View counters = viewOf(_BUF((table + 128u) >> 5u));
    // the translated source's guard: a counter not wholly inside the view is not bumped and reads 0
    uint n = ulong(counterOffset) + 4ul <= ulong(counters.bytes)
        ? atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counters.p + (counterOffset >> 2u)), 1u, memory_order_relaxed) : 0u;
    _TEX(_Tbfw, (table + 96u) >> 5u).write(float4(as_type<float>(id)), uint(listBase + n));
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    const uint table = _ab.ud[4];
    View view  = viewOf(_BUF((table + 32u) >> 5u));
    View scene = viewOf(_BUF((_ab.ud[6] << 5u) >> 5u));

    // ---- batch record: 24 bytes, one per thread group ----
    const uint batch = ldU(view, kViewBatchBase) + _gid.x * 24u;
    const uint w0 = ldU(scene, batch);
    const uint w1 = ldU(scene, batch + 4u);
    const uint w2 = ldU(scene, batch + 8u);
    const uint w3 = ldU(scene, batch + 12u);
    const uint w4 = ldU(scene, batch + 16u);

    const uint flags       = w0 >> 24u;
    const uint instance    = w3 >> 16u;
    const uint meshlet     = (w3 & 0xffffu) + _lid.x;
    const uint id          = (instance << 16u) | meshlet;
    const uint listBase    = w4 & 0xfffffu;
    const uint counterOffs = ((w4 >> 20u) & 1023u) * (_ab.ud[5] & 0x3ffffffu);
    const bool skinned     = int(w4) < 0;

    View mesh = viewOf(_BUF(w0 & 0xffffffu));
    const uint meshHeader = ldU(mesh, 0u);
    if (!((meshHeader & 0x1ffffu) > meshlet)) return;
    const uint record = 12u + (meshlet << 4u);          // 16 bytes a meshlet

    // pass-wide switches ride in the counter-stride word
    const float4 lightSphere = ld4(view, kViewLightSphere);
    const bool testSphere = ((_ab.ud[5] >> 28u) & 1u) != 0u && lightSphere.w > 0.0f;
    const bool testPlanes = (_ab.ud[5] & 0x08000000u) != 0u;

    if ((flags & 7u) == 0u && !testSphere && !testPlanes) {   // nothing to test: every meshlet goes out
        appendMeshlet(_rh, table, counterOffs, listBase, id);
        return;
    }

    // ---- object transform (camera relative) ----
    const uint boneBase = (w2 << 4u) & 0x0ffffff0u;     // also the base of the instance index table
    Xform m;
    if (((w1 >> 30u) & 1u) == 0u) {
        m = loadXform(scene, ldU(view, kViewTransformBase) + (w1 & 0xffffffu) * 48u);
    } else {
        uint slot = instance;
        if (!skinned) {
            uint stride = (w2 >> 22u) & 252u;
            if (stride != 0u)
                slot = ldU(scene, instance * stride + boneBase) & (0xffffffffu >> (24u & ~(w2 >> 27u)));
        }
        const uint at = slot * ((w1 >> 22u) & 252u) + ((w1 & 0xffffffu) << 4u);
        m = loadXform(scene, at);

        float3 origin = ld3(view, kViewCameraOrigin);
        uint cameraCell = ldU(view, kViewCameraCell);
        int cellX = sext16(cameraCell), cellY = sext16(cameraCell >> 16u);
        float2 t = m.t.xy - origin.xy;
        if (((w1 >> 30u) & 2u) == 0u) {
            // translation is absolute: rebase it onto the camera's 32-unit cell
            float2 q = trunc(0.03125f * m.t.xy);
            t = fma(float2(32.0f), q - float2(float(cellX), float(cellY)), fma(float2(-32.0f), q, t));
        } else {
            // translation is relative to the instance's own cell
            uint cell = ldU(scene, at + 100u);
            t.x += float(int((uint(sext16(cell)) - uint(cellX)) << 5u));
            t.y += float(int((uint(sext16(cell >> 16u)) - uint(cellY)) << 5u));
        }
        m.t = float3(t, m.t.z - origin.z);
    }

    // ---- skinned batches: one bone a meshlet ----
    if (skinned) {
        int bone;
        if ((meshHeader & 0x20000000u) == 0u) {
            // int16 table after the meshlet records and two more arrays
            uint at = ((((meshHeader << 4u) & 0x1ffff0u) | 12u) + (ldU(mesh, 8u) << 1u) + (ldU(mesh, 4u) << 2u))
                    + (meshlet << 1u);
            uint word = ldU(mesh, at);
            bone = int(((at >> 1u) & 1u) == 1u ? word : word << 16u) >> 16;
        } else {
            bone = int((meshHeader >> 17u) & 0xfffu);
        }
        if (bone < 0) {                                 // no bone: passes untested
            appendMeshlet(_rh, table, counterOffs, listBase, id);
            return;
        }
        uint index = uint(bone);
        const uint w5 = ldU(scene, batch + 20u);
        const uint remapBase = (w5 << 4u) & 0x0ffffff0u;
        if (remapBase != 0u) {
            // sparse bone palette: 16-bit occupancy mask + running count per 16 bones
            index += ((w5 >> 24u) << 8u) | (w2 >> 24u);
            uint word = ldU(scene, remapBase + ((index >> 2u) & 0x3fcu));
            uint mask = word & 0xffffu, bit = 1u << (index & 15u), page = index & 0xfffff000u;
            index = (mask & bit) != 0u ? (((word >> 16u) + popcount(mask & (bit - 1u)) + 1u) | page) : page;
        }
        // bone matrix is row major 3x4: column j = (b[j], b[4+j], b[8+j])
        const uint at = boneBase + index * 48u;
        float4 b0 = ld4(scene, at), b1 = ld4(scene, at + 16u), b2 = ld4(scene, at + 32u);
        Xform s;
        s.ax = rotate(m, float3(b0.x, b1.x, b2.x));
        s.ay = rotate(m, float3(b0.y, b1.y, b2.y));
        s.az = rotate(m, float3(b0.z, b1.z, b2.z));
        s.t  = rotate(m, float3(b0.w, b1.w, b2.w)) + m.t;
        m = s;
    }

    // ---- meshlet bounds: quantised centre (3 x 12 bits, 4-bit exponent), half-float radius ----
    const uint p0 = ldU(mesh, record + 8u);
    const uint p1 = ldU(mesh, record + 12u);
    float extent = float(1u << (((p0 >> 28u) + 7u) & 31u));
    float3 q = float3(float(p0 & 0xfffu), float((p0 >> 12u) & 0xfffu), float(p1 & 0xfffu));
    float3 local = fma(float3(0.0004884005f * extent), q, float3(-extent));
    float3 center = rotate(m, local) + m.t;
    float maxScale = fmax(fmax(sqrt(lengthSq(m.ax)), sqrt(lengthSq(m.ay))), sqrt(lengthSq(m.az)));
    // fma with +0 (not a bare product) so a negative-zero radius becomes +0, as in the original
    float radius = fma(maxScale, float(as_type<half>(ushort(ldU(mesh, record) >> 16u))), 0.0f);

    // ---- normal cone: octahedral axis (2 x 6 bits) and cutoff (6 bits); absent when all zero ----
    if ((flags & kCullCone) != 0u && (p1 >> 14u) != 0u) {
        const float k = 0.031746034f;                   // 2/63
        float a = fma(k, float((p1 >> 14u) & 63u), -1.0f);
        float b = fma(k, float((p1 >> 20u) & 63u), -1.0f);
        float z = (1.0f - fabs(a)) - fabs(b);
        float fold = fmin(fmax(-z, 0.0f), 1.0f);
        float3 axis = float3(((0.0f <= a) ? -fold : fold) + a, ((0.0f <= b) ? -fold : fold) + b, z);
        axis *= rsqrt(fma(axis.z, axis.z, fma(axis.x, axis.x, axis.y * axis.y)));
        float cutoff = fma(k, float(p1 >> 26u), -1.0f);

        float3 n = rotate(m, axis);
        float inv = rsqrt(fma(n.z, n.z, fma(n.x, n.x, n.y * n.y)));
        n = float3(mulz(inv, n.x), mulz(inv, n.y), mulz(inv, n.z));   // zero-scale transform: n = 0

        bool facing;
        if ((flags & kConeParallel) == 0u) {
            float3 d = center - ld3(view, kViewEye);
            float dist = sqrt(fma(d.z, d.z, fma(d.y, d.y, d.x * d.x)));
            facing = fma(d.z, n.z, fma(d.x, n.x, d.y * n.y)) < fma(cutoff, -dist, radius);
        } else {
            float3 dir = ld3(view, kViewDirection);
            facing = fma(dir.z, n.z, fma(dir.x, n.x, dir.y * n.y)) > cutoff;
        }
        if (!facing) return;
    }

    // ---- light range: the meshlet's sphere must reach into the light's ----
    if (testSphere) {
        float3 d = center - lightSphere.xyz;
        if (!(sqrt(fma(d.z, d.z, fma(d.y, d.y, d.x * d.x))) < fabs(lightSphere.w + radius))) return;
    }

    // ---- shadow-volume planes: the sphere must not be wholly behind any ----
    if (testPlanes) {
        if (!(0.0f < radius)) return;
        // The console keeps 12 planes in registers and indexes them; past 12 it would read
        // unrelated registers. The buffer holds 12, so the count is clamped (see the .md).
        const uint planeCount = min(ldU(view, kViewPlaneCount), 12u);
        // The planes wholly inside the view (all of them, in practice) are loaded without a check a
        // plane; any beyond go word by word through the checked load.
        const uint first = kViewPlanes >> 2u;
        const uint whole = view.n >= first ? min(planeCount, (view.n - first) >> 2u) : 0u;
        for (uint i = 0u; i < whole; ++i) {
            float4 p = float4(*reinterpret_cast<device packed_float4 *>(view.p + first + (i << 2u)));
            float d = fma(center.x, p.x, fma(center.y, p.y, fma(center.z, p.z, p.w)));
            // plane 0 is tested as "d >= -r", the others as "not (-r > d)": they differ for a NaN
            if (i == 0u ? !(d >= -radius) : (-radius > d)) return;
        }
        for (uint i = whole; i < planeCount; ++i) {
            float4 p = ld4(view, kViewPlanes + (i << 4u));
            float d = fma(center.x, p.x, fma(center.y, p.y, fma(center.z, p.z, p.w)));
            if (i == 0u ? !(d >= -radius) : (-radius > d)) return;
        }
    }

    if ((flags & kCullFrustum) != 0u && !sphereInFrustum(view, center, radius)) return;

    if ((flags & kCullOcclusion) != 0u) {
        float2 pyramidSize = ld2(viewOf(_BUF(table >> 5u)), 68u);
        if (!boxVisibleInDepthPyramid(view, pyramidSize, _TEX(_T2fs, (table + 64u) >> 5u), center, radius)) return;
    }

    appendMeshlet(_rh, table, counterOffs, listBase, id);
}
