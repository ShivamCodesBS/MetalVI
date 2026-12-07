#pragma clang fp contract(off)
// CS_ProjDecalResolve_Vectorized (c4183d3cbee28e8e), hand-written.
// Resolves projected decals into the G-buffer for one 8x8 pixel tile per thread group.
// Behaviour and interface follow the translated source (translated/c4183d3cbee28e8e.compute.metal);
// see ProjDecalResolve_Vectorized.md for the decode and for every deliberate departure.
#include <metal_stdlib>
using namespace metal;

// ---- interface: identical to the translated function (the host binds by this) ----
struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
#define _SMP(i) (reinterpret_cast<constant _Smp *>(_sh + ulong(i) * 24ul)->s)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

// ---- small helpers ----
static inline uint ldu(device uchar *p, uint o) { return *reinterpret_cast<device uint *>(p + (o & ~3u)); }
static inline float ldf(device uchar *p, uint o) { return as_type<float>(ldu(p, o)); }
static inline float3 ld3(device uchar *p, uint o) { return float3(ldf(p, o), ldf(p, o + 4u), ldf(p, o + 8u)); }
static inline float halfLo(uint w) { return float(as_type<half>(ushort(w & 65535u))); }
static inline float halfHi(uint w) { return float(as_type<half>(ushort(w >> 16u))); }
static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// The console's multiply: a zero operand wins over an infinity or NaN in the other.
static inline float zmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
static inline float3 zmul(float3 a, float3 b) { return select(a * b, float3(0.0f), (a == float3(0.0f)) | (b == float3(0.0f))); }
static inline bool isInfinite(float x) { return (as_type<uint>(x) & 0x7fffffffu) == 0x7f800000u; }
static inline float lengthSqZXY(float3 v) { return fma(v.z, v.z, fma(v.x, v.x, v.y * v.y)); }
// a.z*v.z + a.x*v.x + a.y*v.y in the original's order; only the innermost product is zero-wins there.
static inline float dotZ(float3 a, float3 v) { return fma(a.z, v.z, fma(a.x, v.x, zmul(a.y, v.y))); }
static inline uint lowestBitShift(uint mask) { return mask == 0u ? 31u : ctz(mask); }
static inline uint fieldOf(uint value, uint mask) { return (mask & value) >> lowestBitShift(mask); }

// Octahedral unfold: returns the un-normalised vector.
static inline float3 octUnfold(float2 o)
{
    float z = (1.0f - fabs(o.x)) - fabs(o.y);
    float t = sat(-z);
    return float3(((0.0f <= o.x) ? -t : t) + o.x, ((0.0f <= o.y) ? -t : t) + o.y, z);
}
static inline float3 octNormal(float2 o)
{
    float3 v = octUnfold(o);
    return v * rsqrt(lengthSqZXY(v));
}

static inline float srgbToLinear(float c)
{
    return (0.04045f < c) ? exp2(2.4f * log2(0.94786733f * (0.055f + c))) : 0.07739938f * c;
}
static inline float linearToSrgb(float c)
{
    return (0.0031308f < c) ? fma(exp2(0.41666666f * log2(c)), 1.055f, -0.055f) : 12.92f * c;
}

static inline float4 sampleTop(constant uchar *_rh, constant _AB &_ab, uint handle, float2 uv)
{
    return _TEX(_T2fs, (handle << 5u) >> 5u).sample(_ab.ss[0].s, uv, level(0.0f));
}

// ---- geometry streams ----
struct Geometry {
    device uchar *p;
    uint positions, normals;   // stream words: format in bits 0..4, stride/4 in bits 5..8, offset/4 from bit 9
    float3 bias, scale;        // quantised positions only
    uint order;                // quantised positions only: component order
};
static inline uint streamAddress(uint stream, uint index) { return (60u & (stream >> 3u)) * index + (33554428u & (stream >> 7u)); }

static inline float3 fetchPosition(const Geometry g, uint index)
{
    uint format = g.positions & 31u;
    uint at = streamAddress(g.positions, index);
    if (format == 3u) return ld3(g.p, at);
    if (format != 2u) return float3(0.0f);
    uint w0 = ldu(g.p, at), w1 = ldu(g.p, at + 4u);
    float a = fma(float(w0 >> 8u), g.scale.x, g.bias.x);
    float b = fma(float((w0 & 255u) | ((w1 & 255u) << 8u) | (((w1 >> 8u) & 255u) << 16u)), g.scale.y, g.bias.y);
    float c = fma(float(w1 >> 16u), g.scale.z, g.bias.z);
    if (g.order == 0u) return float3(c, b, a);
    if (g.order == 1u) return float3(b, c, a);
    return float3(a, b, c);
}

static inline float3 fetchNormal(const Geometry g, uint index)
{
    uint format = g.normals & 31u;
    if (format != 1u && format != 7u) return float3(0.0f);
    uint w = ldu(g.p, streamAddress(g.normals, index));
    if (format == 7u)
        return fma(float3(0.0019550342f), float3(float(w & 1023u), float((w >> 10u) & 1023u), float((w >> 20u) & 1023u)), float3(-1.0f));
    float2 o = (int(w) < 0)
        ? fma(float2(0.0019550342f), float2(float(w & 1023u), float((w >> 10u) & 1023u)), float2(-1.0f))
        : fma(float2(0.007843138f), float2(float(w & 255u), float((w >> 8u) & 255u)), float2(-1.0f));
    return octNormal(o);
}

// 16-bit vertex index out of a packed index block.
static inline uint packedIndex(device uchar *p, uint at)
{
    uint w = ldu(p, at & 2147483644u);
    return ((at >> 1u) & 1u) == 1u ? (w >> 16u) : (w & 65535u);
}

// ---- decals ----
struct Surface {
    float3 position, dPositionDx, dPositionDy;   // decal-space surface point and its screen derivatives
    float3 normal;                               // G-buffer (visibility) normal
    float3 dViewDx, dViewDy;                     // view-space position derivatives
    float3 geomNormal;                           // interpolated vertex normal
    float3 baseLinear, materialRef;
    float variantBlend;
    uint setId, setBase, layer, variantOffset;
    device uchar *sets, *decals, *textureSets;
};
struct Layers {
    float rough, metal;
    float3 colour, normal;
    float keepNormal, minSpec, keepAux, keepColour;
};

static inline float2 atlasUv(uint grid, uint cell, float u, float v)
{
    uint shift = grid & 31u;
    float2 cellSize = 0.003921569f * float2(float((grid >> 16u) & 255u), float(grid >> 24u));
    return cellSize * float2(u + float((cell & ((1u << shift) - 1u)) & 255u), v + float(cell >> shift));
}
static inline float rampFade(uint ramp, float upper, float mask)
{
    float lower = halfLo(ramp), floorNeg = -halfHi(ramp);
    float t = sat(zmul((-1.0f + lower) + mask, 1.0f / lower));
    return sat(zmul(fma(t, 1.0f, floorNeg), 1.0f / fma(upper, 1.0f, floorNeg)));
}
static inline float thresholdFade(float edge, float mask)
{
    if (!(edge > fma(0.95f, edge, 0.0f))) return 1.0f;
    return sat(zmul(fma(edge, 1.0f, -mask), 1.0f / fma(0.050000012f, edge, 0.0f)));
}

static void applyDecal(constant uchar *_rh, constant _AB &_ab, const Surface s, uint slot, thread Layers &acc)
{
    device uchar *D = s.decals;
    uint rec = (slot + ldu(s.sets, s.setBase + 160u)) * 420u;
    uint var = rec + s.variantOffset;

    // Decal centre: 11:10:11 packed inside the set's bounds.
    uint packed = as_type<uint>(_TEX(_T2fs, (_ab.ud[4] + 1888u) >> 5u).read(uint2(uint(int(ldf(D, rec))), s.setId), 0u).x);
    float3 origin = ld3(s.sets, s.setBase + 128u), extent = ld3(s.sets, s.setBase + 144u);
    float3 centre = fma(float3(0.0004885198f, 0.0009775171f, 0.0004885198f) * extent,
                        0.5f + float3(float(packed >> 21u), float((packed >> 11u) & 1023u), float(packed & 2047u)), origin);

    uint w192 = ldu(D, var + 192u);
    float invRadius = 1.0f / fma(halfLo(w192), ldf(D, rec + 12u), 0.0f);
    float3 rel = zmul(s.position - centre, float3(invRadius));
    float dist2 = lengthSqZXY(rel);
    if (!(1.0f > dist2)) return;

    // Planar projection and its screen derivatives.
    float3 axisU = ld3(D, rec + 32u), axisV = ld3(D, rec + 48u);
    float4 proj = float4(ldf(D, var + 220u), ldf(D, var + 224u), ldf(D, var + 228u), ldf(D, var + 232u));
    float3 corner = fma(float3(proj.x), axisV, fma(float3(-proj.y), axisU, centre));
    float3 e = s.position - corner;
    float3 ex = (s.dPositionDx + s.position) - corner;
    float3 ey = (s.dPositionDy + s.position) - corner;
    float u = sat(dotZ(axisU, e) * proj.z);
    float v = sat(proj.w * fma(axisV.z, -e.z, -fma(axisV.x, e.x, zmul(axisV.y, e.y))));
    float2 dUvDx = float2(fma(dotZ(axisU, ex), proj.z, -u), fma(-proj.w, dotZ(axisV, ex), -v));
    float2 dUvDy = float2(fma(dotZ(axisU, ey), proj.z, -u), fma(-proj.w, dotZ(axisV, ey), -v));

    device uchar *T = s.textureSets;
    uint ts = ldu(D, var + 144u) * 32u;
    uint cells = ldu(D, var + 152u);
    float2 uv = atlasUv(ldu(T, ts + 24u), cells & 255u, u, v);
    float4 base = sampleTop(_rh, _ab, ldu(T, ts), uv);

    // Mask atlas: three cells, or the base alpha when the decal has no masks of its own.
    uint maskGrid = ldu(T, ts + 28u), maskTex = ldu(T, ts + 16u);
    bool ownMasks = (ldu(D, var + 148u) & 1u) == 0u;
    float maskA = base.w, maskC = base.w;
    if (ownMasks) maskA = sampleTop(_rh, _ab, maskTex, atlasUv(maskGrid, (cells >> 8u) & 255u, u, v)).x;
    float maskB = sampleTop(_rh, _ab, maskTex, atlasUv(maskGrid, (cells >> 16u) & 255u, u, v)).x;
    if (ownMasks) maskC = sampleTop(_rh, _ab, maskTex, atlasUv(maskGrid, cells >> 24u, u, v)).x;

    uint w180 = ldu(D, var + 180u), w188 = ldu(D, var + 188u);
    float fade = rampFade(ldu(D, var + 176u), halfLo(w180), maskA);
    float second = halfHi(w188);
    if (0.0f < second || 0.0f > second) fade = rampFade(ldu(D, var + 184u), halfLo(w188), maskB) * fade;

    uint w196 = ldu(D, var + 196u), w200 = ldu(D, var + 200u), w204 = ldu(D, var + 204u);
    uint flags = ldu(D, rec + 28u);
    float specCut = thresholdFade(halfLo(w196), maskC);
    float normalWeight = halfLo(w204);
    if (((flags >> 3u) & 1u) == 1u) normalWeight = fma(ldf(s.sets, s.setBase + ((s.layer << 2u) + 192u)), normalWeight, 0.0f);

    float2 surfaceMap = sampleTop(_rh, _ab, ldu(T, ts + 8u), uv).xy;
    float2 tilt = fma(sampleTop(_rh, _ab, ldu(T, ts + 4u), uv).xy, float2(2.0f), float2(-1.0f));

    // Cotangent frame from the view-position and uv derivatives.
    float3 n = s.normal;
    float3 rx = fma(s.dViewDx.yzx, n.zxy, -zmul(s.dViewDx.zxy, n.yzx));
    float3 ry = fma(s.dViewDy.zxy, n.yzx, -zmul(s.dViewDy.yzx, n.zxy));
    float3 tangent = fma(ry, float3(dUvDx.x), zmul(rx, float3(dUvDy.x)));
    float3 bitangent = fma(ry, float3(dUvDx.y), zmul(rx, float3(dUvDy.y)));
    float frameScale = rsqrt(fmax(lengthSqZXY(tangent), lengthSqZXY(bitangent)));
    if (isInfinite(frameScale)) frameScale = 0.0f;

    uint w208 = ldu(D, var + 208u), w212 = ldu(D, var + 212u);
    float strength = halfLo(w208);
    float tiltX = fma(tilt.x, strength, 0.0f), tiltY = fma(tilt.y, strength, 0.0f);
    float up = sqrt(fmax(0.0001f, fma(-tilt.x, tilt.x, fma(-tilt.y, tilt.y, 1.0f))));
    float upWeight = fmax(0.0001f, up * fade);
    float3 bent = fma(float3(upWeight), n,
                      fma(float3(tiltY), zmul(float3(frameScale), bitangent), zmul(zmul(tangent, float3(tiltX)), float3(frameScale))));
    float3 decalNormal = zmul(float3(rsqrt(lengthSqZXY(bent))), bent);

    // Coverage.
    float edge = sat(2.857143f * -(-0.65f + dist2) + 1.0f);
    float facing = sat(dotZ(ld3(D, rec + 16u), s.geomNormal));
    float cover = ((fma(base.w, halfHi(w180), 0.0f) * fade) * edge) * sat(facing + facing);

    // Colour: texture times the decal tint, pulled towards a flat colour.
    uint w160 = ldu(D, var + 160u), w164 = ldu(D, var + 164u), w168 = ldu(D, var + 168u);
    uint tintBytes = ldu(D, rec + 140u), flatBytes = ldu(D, var + 216u);
    float3 texel = fma(float3(0.003921569f), float3(halfLo(w160), halfHi(w160), halfLo(w164)), float3(0.0f)) * base.xyz;
    float3 tint = float3(float(tintBytes & 255u), float((tintBytes >> 8u) & 255u), float((tintBytes >> 16u) & 255u));
    float3 flat = 0.003921569f * float3(float(flatBytes & 255u), float((flatBytes >> 8u) & 255u), float((flatBytes >> 16u) & 255u));
    float flatMix = 0.003921569f * float(flatBytes >> 24u);
    float3 colour = fma(fma(-texel, tint, flat), float3(flatMix), texel * tint);

    float auxScale = halfHi(w200);
    float auxWeight = fma(cover, auxScale, 0.0f);
    float keep = 1.0f - sampleTop(_rh, _ab, ldu(T, ts + 20u), uv).x;
    float colourWeight = (fma(halfLo(w200), halfHi(w164), 0.0f) * cover) * keep;

    // Optional match of the decal's brightness to the surface underneath.
    float specScale = halfHi(w204);
    float blend = fma(-fma(-thresholdFade(halfHi(w212), maskC), specScale, 1.0f), fade, 1.0f) * s.variantBlend;
    float rangeRef = halfHi(ldu(D, rec + 300u)), floorRef = halfLo(ldu(D, rec + 304u));
    float lumRange = fma(blend, fma(halfHi(w208), 1.0f, -rangeRef), rangeRef);
    float lumFloor = fma(blend, fma(halfLo(w212), 1.0f, -floorRef), floorRef);
    if (0.0f < lumRange) {
        float3 under = fma(float3(blend), s.baseLinear - s.materialRef, s.materialRef);
        float lum = sat(fma(0.0721f, under.z, fma(0.2125f, under.x, 0.7154f * under.y)));
        colour = fma(sat(zmul(1.0f / lumRange, lum)), 1.0f - lumFloor, lumFloor) * colour;
    }

    float spec = fma(-fma(fade, halfHi(w196), 0.0f), fma(-specCut, specScale, 1.0f), 1.0f);
    if (((flags >> 4u) & 1u) == 1u) auxWeight = keep * auxWeight;
    float normalMix = cover * normalWeight;
    float rough = fma(sat(fma(halfHi(w168), 1.0f, surfaceMap.y)), auxScale, 0.0f);
    float metal = fma(sat(fma(halfLo(w168), 1.0f, surfaceMap.x)), auxScale, 0.0f);

    acc.rough = fma(auxWeight, rough - acc.rough, acc.rough);
    acc.metal = fma(auxWeight, metal - acc.metal, acc.metal);
    acc.colour = fma(float3(colourWeight), colour - acc.colour, acc.colour);
    acc.normal = fma(float3(normalMix), decalNormal - acc.normal, acc.normal);
    acc.keepNormal = (1.0f - normalMix) * acc.keepNormal;
    acc.minSpec = fmin(acc.minSpec, spec);
    acc.keepAux = (1.0f - auxWeight) * acc.keepAux;
    acc.keepColour = (1.0f - colourWeight) * acc.keepColour;
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup atomic_uint _l0[1];

    // Lane number inside the 64-thread wave: the two 32-wide SIMD groups take 0..31 and 32..63.
    atomic_store_explicit(&_l0[0u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint waveBase = simd_broadcast_first(atomic_fetch_add_explicit(&_l0[0u], (_lane == 0u) ? 32u : 0u, memory_order_relaxed));
    uint lane = (waveBase + _lane) % 64u;

    uint sceneTable = _ab.ud[4], frameTable = _ab.ud[5];
    device uchar *params = _BUF((frameTable + 416u) >> 5u)->p;
    uint4 dims = uint4(ldu(params, 0u), ldu(params, 4u), ldu(params, 8u), ldu(params, 12u));

    // One tile per group, taken from the end of the tile list.
    uint tileSlot = dims.w * dims.z + (_gid.x ^ 4294967295u);
    uint tile = ldu(_BUF((frameTable + 160u) >> 5u)->p, tileSlot * 4u);
    if (tile == 4294967295u) return;

    // Lanes walk the 8x8 tile in 2x2 quads (lane^1 is the x neighbour, lane^2 the y neighbour).
    uint pairs = lane >> 1u;
    uint px = ((6u & pairs) | (1u & lane)) | ((tile << 3u) & 524280u);
    uint py = (((tile >> 16u) & 65535u) << 3u) + (((lane >> 3u) & 536870910u) | (pairs & 1u));
    uint2 pixel = uint2(px, py);
    bool inBounds = px < dims.x && py < dims.y;

    device uchar *camera = _BUF((frameTable + 64u) >> 5u)->p;
    float2 texel = float2(ldf(camera, 76u), ldf(camera, 80u));
    float fx = float(px), fy = float(py);
    float2 ndc = float2(fma(fx + fx, texel.x, -1.0f), fma(-(fy + fy), texel.y, 1.0f));

    // Per-lane surface state. Lanes without a decal surface still hand their neighbours the
    // values the wave's registers hold at that point (see the .md, "helper lanes").
    float3 viewPos = float3(0.0f), position = float3(0.0f);
    float3 normal = float3(0.0f), geomNormalRaw = float3(0.0f);
    float alpha = 0.0f;
    uint setId = 0u, layer = 0u, variant = 0u, material = 0u;
    bool active = false;

    if (inBounds) {
        uint4 vis = as_type<uint4>(_TEX(_T2fs, (frameTable + 96u) >> 5u).read(pixel, 0u));
        viewPos = float3(fy + 0.5f, fx + 0.5f, as_type<float>(vis.w));
        position = float3(ndc.x, 0.0f, 0.0f);

        if (vis.y != 0u) {
            uint primitive = vis.x & 524287u;
            uint instance = (vis.y & 65535u) - 1u;
            uint draw = vis.y >> 16u;

            // Visibility normal (8:8 octahedral in the top bytes) and barycentrics (24:24).
            float3 folded = octUnfold(fma(float2(0.007843138f), float2(float(vis.z >> 24u), float(vis.w >> 24u)), float2(-1.0f)));
            normal = folded * rsqrt(lengthSqZXY(folded));
            float b0 = float(vis.z & 16777215u), b1 = float(vis.w & 16777215u);
            float w0 = sat(5.960465e-8f * b0);
            float w1 = sat(5.960465e-8f * b1);
            float w2 = sat((-b0 * 5.960465e-8f) + 1.0f) - w1;

            // View-space position from depth. A zero operand must win here: the reciprocal is
            // infinite when depth sits exactly on the plane.
            float2 uvPixel = texel * float2(fx + 0.5f, fy + 0.5f);
            float depth = _TEX(_T2fs, (sceneTable + 2368u) >> 5u)
                              .read(uint2(uint(ldf(camera, 68u) * uvPixel.x), uint(ldf(camera, 72u) * uvPixel.y)), 0u).x;
            float viewZ = zmul(ldf(camera, 8u), 1.0f / ((ldf(camera, 12u) + 1.0f) - depth));
            float3 ray = float3(fma(ldf(camera, 16u), ndc.x, fma(ldf(camera, 20u), ndc.y, ldf(camera, 24u))),
                                fma(ldf(camera, 28u), ndc.x, fma(ldf(camera, 32u), ndc.y, ldf(camera, 36u))),
                                fma(ldf(camera, 40u), ndc.x, fma(ndc.y, ldf(camera, 44u), ldf(camera, 48u))));
            viewPos = zmul(float3(viewZ), ray);

            device uchar *draws = _BUF((sceneTable + 1376u) >> 5u)->p;
            device uchar *instances = _BUF((sceneTable + 3456u) >> 5u)->p;
            uint drawInfo = ldu(draws, draw * 48u + 28u);
            uint setSlot = ldu(draws, draw * 48u + 32u) & 65535u;
            uint instanceBits = ldu(instances, instance * 12u + 8u);
            layer = fieldOf(instanceBits, ldu(params, 16u));
            variant = fieldOf(instanceBits, ldu(params, 20u));
            setId = ldu(_BUF((sceneTable + 960u) >> 5u)->p, setSlot * 8u);
            material = drawInfo >> 16u;
            position = float3(as_type<float>(primitive), as_type<float>(drawInfo), folded.z);

            if (setSlot != 0u && !(63u < layer) && setId != 4294967295u) {
                // Triangle's three vertex indices.
                uint indexHandle = ldu(instances, instance * 12u);
                uint i0, i1, i2;
                if (int(indexHandle) < 0) {
                    device uchar *m = _BUF((indexHandle << 5u) >> 5u)->p;
                    uint tableBase = ((ldu(m, 0u) << 4u) & 2097136u) | 12u;
                    uint tri = ldu(m, (primitive << 2u) + tableBase);
                    uint cluster = 12u + (32752u & (tri >> 17u));
                    uint first = (tableBase + (ldu(m, 4u) << 2u)) + ((((ldu(m, cluster) << 2u) & 65536u) | (65535u & ldu(m, cluster + 4u))) << 1u);
                    i0 = packedIndex(m, first + (254u & (tri << 1u)));
                    i1 = packedIndex(m, first + (254u & (tri >> 6u)));
                    i2 = packedIndex(m, first + (254u & (tri >> 13u)));
                } else {
                    _Tbfr indices = _TEX(_Tbfr, (indexHandle << 5u) >> 5u);
                    uint firstIndex = 3u * ((primitive << 8u) >> 8u);
                    i0 = as_type<uint>(indices.read(firstIndex).x);
                    i1 = as_type<uint>(indices.read(firstIndex + 1u).x);
                    i2 = as_type<uint>(indices.read(firstIndex + 2u).x);
                }

                Geometry g;
                g.p = _BUF((ldu(instances, instance * 12u + 4u) << 5u) >> 5u)->p;
                g.positions = ldu(g.p, 0u);
                g.normals = ldu(g.p, 8u);
                g.bias = float3(0.0f); g.scale = float3(0.0f); g.order = 0u;
                if ((g.positions & 31u) == 2u) {
                    g.bias = ld3(g.p, 96u);
                    g.order = ldu(g.p, 108u);
                    g.scale = ld3(g.p, 112u);
                }
                position = fma(fetchPosition(g, i2), float3(w2), fma(fetchPosition(g, i1), float3(w1), fetchPosition(g, i0) * w0));
                geomNormalRaw = fma(fetchNormal(g, i2), float3(w2), fma(fetchNormal(g, i1), float3(w1), fetchNormal(g, i0) * w0));

                // Decal-receive weight: the original reads it at the first vertex for all three corners.
                uint weights = ldu(g.p, 4u);
                uint weightAt = streamAddress(weights, i0);
                float weight = 0.0f;
                if ((weights & 31u) == 6u) weight = 0.003921569f * float(ldu(g.p, weightAt) >> 24u);
                else if ((weights & 31u) == 4u) weight = ldf(g.p, 12u + weightAt);
                alpha = fma(weight, w2, fma(weight, w1, weight * w0));
                active = 0.0f < alpha;
            }
        }
    }

    // Screen derivatives across the 2x2 quad, taken while every lane of the group is still here.
    uint quad = _lane & 4294967292u;
    float3 positionCorner = simd_shuffle(position, ushort(quad));
    float3 viewCorner = simd_shuffle(viewPos, ushort(quad));
    Surface s;
    s.position = position;
    s.dPositionDx = simd_shuffle(position, ushort(quad | 1u)) - positionCorner;
    s.dPositionDy = simd_shuffle(position, ushort(quad | 2u)) - positionCorner;
    s.dViewDx = simd_shuffle(viewPos, ushort(quad | 1u)) - viewCorner;
    s.dViewDy = simd_shuffle(viewPos, ushort(quad | 2u)) - viewCorner;
    s.normal = normal;

    _T2fw albedoTex = _TEX(_T2fw, (frameTable + 352u) >> 5u);
    float4 albedo = float4(0.0f);
    Layers acc;
    // A lane with no decal surface hands its quad neighbours what the wave's registers hold there:
    // the bent normal's x and y registers still carry the surface point's x and y, the z register viewPos.x.
    float3 bentNormal = float3(position.x, position.y, viewPos.x);
    float specKeep = 0.0f;

    if (active) {
        albedoTex.fence();
        albedo = albedoTex.read(pixel, 0u);
        s.baseLinear = float3(srgbToLinear(albedo.x), srgbToLinear(albedo.y), srgbToLinear(albedo.z));

        // Stored G-buffer normal: 12:12 octahedral over three bytes.
        _T2fw auxTex = _TEX(_T2fw, (frameTable + 320u) >> 5u);
        auxTex.fence();
        float4 aux = auxTex.read(pixel, 0u);
        uint packed = (uint(255.0f * aux.y) | (uint(255.0f * aux.z) << 8u)) | (uint(255.0f * aux.w) << 16u);
        float3 storedNormal = octNormal(fma(float2(0.0004884005f), float2(float(packed & 4095u), float((packed >> 12u) & 4095u)), float2(-1.0f)));

        s.geomNormal = zmul(float3(rsqrt(lengthSqZXY(geomNormalRaw))), geomNormalRaw);
        uint refRow = ldu(_BUF((sceneTable + 32u) >> 5u)->p, material * 416u + 356u) * 60u;
        s.materialRef = 1.0f / ld3(_BUF((sceneTable + 384u) >> 5u)->p, refRow);
        s.variantBlend = (variant != 1u) ? 1.0f : 0.0f;
        s.variantOffset = 92u * variant;
        s.setId = setId;
        s.layer = layer;
        s.sets = _BUF((sceneTable + 1280u) >> 5u)->p;
        s.setBase = setId * 1472u;
        s.decals = _BUF((sceneTable + 544u) >> 5u)->p;
        s.textureSets = _BUF((sceneTable + 768u) >> 5u)->p;

        acc.rough = 0.0f; acc.metal = 0.0f;
        acc.colour = s.baseLinear;
        acc.normal = float3(0.0f);
        acc.keepNormal = 1.0f; acc.minSpec = 1.0f; acc.keepAux = 1.0f; acc.keepColour = 1.0f;

        // Decals present both in the tile and on this surface's layer: four 32-bit words.
        device uchar *tileMasks = _BUF((frameTable + 128u) >> 5u)->p;
        uint tileAt = tileSlot * 16u, layerAt = s.setBase + (448u + (layer << 4u));
        for (uint word = 0u; word < 4u; ++word) {
            uint pending = ldu(tileMasks, tileAt + 4u * word) & ldu(s.sets, layerAt + 4u * word);
            while (pending != 0u) {
                uint bit = ctz(pending);
                pending ^= 1u << bit;
                applyDecal(_rh, _ab, s, (word << 5u) + bit, acc);
            }
        }

        // Turn the accumulated decal normal from the visibility normal's frame into the stored
        // normal's frame: a rotation between the two, weighted by the decals' strength.
        specKeep = acc.minSpec * alpha;
        float3 n = s.normal;
        float cosine = dotZ(n, storedNormal);
        float3 axis = float3(0.0f);
        float turn = 0.0f;
        if (0.0001f <= fabs(-1.0f + cosine)) {
            float sum = 1.0f + cosine;
            float3 towards = storedNormal;
            if (0.0001f > fabs(sum)) {
                bool zMajor = fabs(n.z) > fabs(n.x) && fabs(n.z) > fabs(n.y);
                towards = zMajor ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
            }
            axis = fma(towards.zxy, n.yzx, -(towards.yzx * n.zxy));
            turn = -1.0f + sum;
        }
        float4 q = float4(axis * specKeep, fma(turn, specKeep, 1.0f));
        float qScale = rsqrt(fma(q.z, q.z, fma(q.w, q.w, fma(q.x, q.x, q.y * q.y))));
        q = float4(zmul(float3(qScale), q.xyz), zmul(q.w, qScale));

        float lengthSq = lengthSqZXY(acc.normal);
        float3 decalNormal = (1e-5f < lengthSq) ? rsqrt(lengthSq) * acc.normal : float3(0.0f);
        float3 t = fma(float3(q.w), decalNormal, fma(q.yzx, decalNormal.zxy, -(q.zxy * decalNormal.yzx)));
        bentNormal = fma(float3(2.0f), fma(t.zxy, q.yzx, -(t.yzx * q.zxy)), decalNormal);
    }

    // The active lanes are back together: screen derivative of the bent normal.
    float3 bentCorner = simd_shuffle(bentNormal, ushort(quad));
    float3 dBentDx = simd_shuffle(bentNormal, ushort(quad | 1u)) - bentCorner;
    float3 dBentDy = simd_shuffle(bentNormal, ushort(quad | 2u)) - bentCorner;
    if (!active) return;
    float spread = lengthSqZXY(dBentDy) + lengthSqZXY(dBentDx);

    float auxMix = (1.0f - acc.keepAux) * alpha;
    float normalMix = (1.0f - acc.keepNormal) * alpha;
    float colourMix = (1.0f - acc.keepColour) * alpha;

    // Quantise the bent normal as the G-buffer would store it (12:12 octahedral) and unfold it again.
    // With no decal normal the vector is zero and the reciprocal infinite: the zero must win.
    float invL1 = 1.0f / ((fabs(bentNormal.y) + fabs(bentNormal.x)) + fabs(bentNormal.z));
    float fold = sat(zmul(bentNormal.z, -invL1));
    float ox = fma(2047.5f, fma(bentNormal.x, invL1, (0.0f <= zmul(bentNormal.x, invL1)) ? fold : -fold), 2047.5f);
    float oy = fma(2047.5f, fma(bentNormal.y, invL1, (0.0f <= zmul(bentNormal.y, invL1)) ? fold : -fold), 2047.5f);
    uint quantised = ((uint(oy) << 12u) | uint(ox)) & 16777215u;
    float3 unfolded = octUnfold(fma(float2(0.0004884005f), float2(float(quantised & 4095u), float((quantised >> 12u) & 4095u)), float2(-1.0f)));
    float unfoldedScale = rsqrt(lengthSqZXY(unfolded));

    device uchar *globals = _BUF((sceneTable + 736u) >> 5u)->p;
    float rangeLow = ldf(globals, 1728u);
    float invRange = 1.0f / (ldf(globals, 1732u) - rangeLow);
    if (isInfinite(invRange)) invRange = fabs(invRange);
    float brightness = sat(zmul(invRange, fmax(fmax(acc.colour.x, acc.colour.y), acc.colour.z) - rangeLow));
    float specBase = fma(-0.0416f, brightness, 1.0f);

    // Albedo: decal colour, darkened by metalness, back to sRGB. Material id in w is kept.
    float3 diffuse = sat(1.0f - acc.metal) * acc.colour;
    albedoTex.write(float4(linearToSrgb(diffuse.x), linearToSrgb(diffuse.y), linearToSrgb(diffuse.z), albedo.w), pixel);

    // Smoothness, with the bent normal's screen variance added to the roughness.
    _T2fw auxTex = _TEX(_T2fw, (frameTable + 320u) >> 5u);
    auxTex.fence();
    float4 aux = auxTex.read(pixel, 0u);
    float variance = zmul(0.15915494f * spread, ldf(globals, 1568u) + 1.0f);
    float smooth = sat(1.0f - (sqrt(fmin(0.18f, variance)) + acc.rough));
    auxTex.write(float4(fma(smooth - aux.x, auxMix, aux.x), aux.y, aux.z, aux.w), pixel);

    // Specular colour.
    _T2fw specTex = _TEX(_T2fw, (frameTable + 224u) >> 5u);
    specTex.fence();
    float4 spec = specTex.read(pixel, 0u);
    float3 specNew = sqrt(1.0f - sqrt(fma(float3(acc.metal), -fma(float3(-0.0416f), float3(brightness), acc.colour), float3(specBase))));
    specTex.write(float4(fma(specNew - spec.xyz, float3(colourMix), spec.xyz), spec.w), pixel);

    // Signed square-root coded channel, scaled back by the decals' minimum specular factor
    // unless the pixel's material class (21, 22 or 29) keeps it.
    _T2fw codedTex = _TEX(_T2fw, (frameTable + 256u) >> 5u);
    codedTex.fence();
    float4 coded = codedTex.read(pixel, 0u);
    uint materialClass = uint(255.0f * albedo.w) & 31u;
    bool locked = materialClass == 21u || materialClass == 22u || materialClass == 29u;
    float reduce = locked ? 0.0f : 1.0f - specKeep;
    float signedValue = fma(coded.x, 2.0f, -1.0f);
    float squared = (2.879521f * fabs(signedValue)) * signedValue;
    float codeScale = ldf(globals, 308u);
    float scaled = fma(squared, codeScale, -((codeScale * squared) * reduce));
    float restored = zmul(scaled, 1.0f / (2.879521f * codeScale));
    codedTex.write(float4(sat(fma(copysign(sqrt(fabs(restored)), restored), 0.5f, 0.5f)), coded.y, coded.z, coded.w), pixel);

    // World normal.
    _T2fw normalTex = _TEX(_T2fw, (frameTable + 192u) >> 5u);
    normalTex.fence();
    float4 stored = normalTex.read(pixel, 0u);
    float halfScale = 0.5f * unfoldedScale;
    float3 normalNew = float3(fma(halfScale, unfolded.x, 0.5f), fma(halfScale, unfolded.y, 0.5f), fma(0.5f * unfolded.z, unfoldedScale, 0.5f));
    normalTex.write(float4(fma(normalNew - stored.xyz, float3(normalMix), stored.xyz), stored.w * (1.0f - normalMix)), pixel);

    // Last target fades out under the decals.
    _T2fw fadeTex = _TEX(_T2fw, (frameTable + 288u) >> 5u);
    fadeTex.fence();
    float4 faded = fadeTex.read(pixel, 0u);
    fadeTex.write(float4(fma(float3(auxMix), -faded.xyz, faded.xyz), faded.w * (1.0f - auxMix)), pixel);
}
