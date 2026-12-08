// CS_RaytraceShadows_Mixed 0873f80dd84a3c5c, written by hand for Metal's own ray structures
// (XH_GPU_RT=metal). Decoded from the title's program: analysis/decoded/work-rt/0873f80d.md;
// offsets in comments are byte offsets in that program. Its three traversal loops are one
// hardware query each. (This file follows rt_common.metal.)
//
// One thread group (32 threads, the console's wave) is one entry of t405: a count and the
// first of its pixels in t408. For each listed pixel the program finds the point a reflection
// ray reached (the surface, moved along the reflected view ray by the distance kept in u40) and
// casts one ray from it against the light; where that ray is stopped it sets the sign bit of
// the distance in u40.

struct ReflArgs {
    uint dw0, dw1, dw2, dw3;   // the root constants
    uint has_a, has_b;         // the top levels t354 and t355 are built
    uint u40_words;            // the length of u40
    uint pad;
};

// A ray that ends at its first accepted triangle, t in [t_min, t_max): loops 1 to 3 (section 3.4).
static bool stopped(instance_acceleration_structure scene, float3 origin, float3 direction, float t_min, float t_max, uint mask, bool cull)
{
    if (!(t_min < t_max)) return false;
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.accept_any_intersection(true);
    inter.force_opacity(forced_opacity::opaque);
    inter.set_triangle_cull_mode(cull ? triangle_cull_mode::back : triangle_cull_mode::none);
    auto hit = inter.intersect(ray(origin, direction, t_min, t_max), scene, mask);
    return hit.type == intersection_type::triangle && hit.distance < t_max;
}

kernel void cs_raytrace_shadows_mixed(
    instance_acceleration_structure scene_a [[buffer(0)]],   // t354: loop 1
    instance_acceleration_structure scene_b [[buffer(1)]],   // t355: loops 2 and 3
    const device uint *t405 [[buffer(2)]],
    const device uint *t408 [[buffer(3)]],
    device uint *u40 [[buffer(4)]],
    const device uchar *b17 [[buffer(5)]],
    const device uchar *b20 [[buffer(6)]],
    const device uchar *t16 [[buffer(7)]],
    const device uchar *t10 [[buffer(8)]],
    constant ReflArgs &args [[buffer(9)]],
    // For the host's rt-metal line: pixels listed, pixels that cast a ray, rays stopped.
    device atomic_uint *stats [[buffer(10)]],
    texture2d<uint> t330 [[texture(0)]],
    texture2d<float> t331 [[texture(1)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    uint tid = local.x;
    uint dw0 = args.dw0;

    // A (0x0-0x228): the list entry, the pixel, the random offset.
    uint e = t405[group.x];
    uint cnt1 = (e >> 27) - 1u;                       // (a count of 0: all 32 threads)
    if (!(cnt1 >= tid)) return;
    uint ent = t408[(e & 0x07ffffffu) + tid];
    uint y = ent >> 16, x = ent & 0xffffu;
    uint2 at = min(uint2(x, y), uint2(t330.get_width() - 1u, t330.get_height() - 1u));
    uint g = t330.read(at).x;
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    uint r = (dw0 == 0u) ? 0u : (dw0 == 1u) ? 1u : 2u;
    float qa = ldf(b17, 16ul * r);
    float qb = ldf(b17, 16ul * (r + 3u));
    uint px = x, py = y;
    if (!(qa == qb)) {
        // (0x13c-0x228; the rows by dw0 itself, not clamped as above: section 5, item 7)
        float r0z = ldf(b17, 16ul * dw0 + 8ul), r0w = ldf(b17, 16ul * dw0 + 12ul);
        float r3x = ldf(b17, 16ul * (dw0 + 3u)), r3y = ldf(b17, 16ul * (dw0 + 3u) + 4ul);
        uint sy = cvt_u32(rint(lmul(r3y, r0w)));
        uint sx = cvt_u32(rint(lmul(r3x, r0z)));
        uint seed_x = ld(b17, 16ul * (dw0 + 32u)), seed_y = ld(b17, 16ul * (dw0 + 32u) + 4ul);
        uint ay = sy * y;
        uint ax = sx * x;
        uint h0 = ay * 1664525u + 1013904223u;
        uint h1 = (h0 + ax) * 1664525u + 1013904223u;
        uint t9 = h1 >> 16;
        h0 = h1 * 1664525u + h0;
        h0 = (h0 >> 16) ^ h0;
        h1 = (t9 ^ h1) + h0 * 1664525u;
        h0 = h1 * 1664525u + h0;
        px = ((((h1 >> 16) ^ h1) + seed_x) & 1u) + ax;
        py = ((((h0 >> 16) ^ h0) + seed_y) & 1u) + ay;
    }

    // B (0x22c-0x4cc): the surface, the reflected view ray, the point it reached.
    if (!(g != 0xffffffffu && (g & 0xa8000000u) == 0x88000000u)) return;
    float W = ldf(b17, 16ul * dw0);
    float yf = float(y), xf = float(x);
    float pyf = (float(py) + 0.5f) * 2.0f;
    float pxf = (float(px) + 0.5f) * 2.0f;
    float u = 4.8840049e-4f * float(g & 0xfffu) - 1.0f;
    float v = 4.8840049e-4f * float(bfe(g, 12, 12)) - 1.0f;
    uint idx = cvt_u32(lmul(3.0f, W * yf + xf));
    float dep = t331.read(at).x;
    float z = 1.0f - fabs(u) - fabs(v);
    bool cv = 0.0f <= v, cu = 0.0f <= u;
    float t = saturate(-z);
    if (idx >= args.u40_words) return;                // (outside the buffer: nothing to read or set)
    uint w = u40[idx];
    u += cu ? -t : t;
    v += cv ? -t : t;
    float ndc_y = -pyf * ldf(t16, 0x50) + 1.0f;
    float ndc_x = pxf * ldf(t16, 0x4c) - 1.0f;
    float ry = ndc_y * ldf(t16, 0x20) + ldf(t16, 0x24) + ldf(t16, 0x1c) * ndc_x;
    float rx = ndc_y * ldf(t16, 0x14) + ldf(t16, 0x18) + ldf(t16, 0x10) * ndc_x;
    float rz = ndc_y * ldf(t16, 0x2c) + ldf(t16, 0x30) + ldf(t16, 0x28) * ndc_x;
    float nr = rsqrt(lmul(v, v) + u * u + z * z);
    float il = rsqrt(lmul(ry, ry) + rx * rx + rz * rz);
    float3 N = float3(lmul(u, nr), lmul(v, nr), lmul(nr, z));
    float3 D = float3(lmul(il, rx), lmul(il, ry), lmul(il, rz));
    float dd = (lmul(D.y, N.y) + D.x * N.x + D.z * N.z) * 2.0f;
    float3 R = D - float3(lmul(dd, N.x), lmul(dd, N.y), lmul(dd, N.z));
    float3 V = float3(lmul(dep, rx), lmul(dep, ry), lmul(dep, rz));
    uint wlo = w & 0x7fffu;
    float h = h2f(wlo);
    float3 P = h * R + V;                              // the origin of every loop
    // (0x460-0x4c8) inside the view of b20's matrix (dwords 148-163, a column a four)?
    float cx = lmul(ldf(b20, 148 * 4), P.x) + ldf(b20, 152 * 4) * P.y + ldf(b20, 156 * 4) * P.z + ldf(b20, 160 * 4);
    float cw = lmul(ldf(b20, 151 * 4), P.x) + ldf(b20, 155 * 4) * P.y + ldf(b20, 159 * 4) * P.z + ldf(b20, 163 * 4);
    bool on_screen = false;
    if (fabs(cx) < cw) {
        float cy = lmul(ldf(b20, 149 * 4), P.x) + ldf(b20, 153 * 4) * P.y + ldf(b20, 157 * 4) * P.z + ldf(b20, 161 * 4);
        float cz = lmul(ldf(b20, 150 * 4), P.x) + ldf(b20, 154 * 4) * P.y + ldf(b20, 158 * 4) * P.z + ldf(b20, 162 * 4);
        on_screen = (fabs(cy) < cw) && (0.0f <= cz);
    }

    // C (0x4d0-0x6d4): covered by a cascade?; which pixels cast a ray; the ray.
    bool covered = on_screen;
    if (args.dw1 == 0u) {
        float a = lmul(ldf(b20, 0), P.x) + ldf(b20, 4 * 4) * P.y + ldf(b20, 8 * 4) * P.z;
        float b = lmul(ldf(b20, 1 * 4), P.x) + ldf(b20, 5 * 4) * P.y + ldf(b20, 9 * 4) * P.z;
        float m0 = max(fabs(ldf(b20, 36 * 4) * a + ldf(b20, 52 * 4)), fabs(ldf(b20, 37 * 4) * b + ldf(b20, 53 * 4)));
        float m2 = max(fabs(ldf(b20, 44 * 4) * a + ldf(b20, 60 * 4)), fabs(ldf(b20, 45 * 4) * b + ldf(b20, 61 * 4)));
        float m1 = max(fabs(ldf(b20, 40 * 4) * a + ldf(b20, 56 * 4)), fabs(ldf(b20, 41 * 4) * b + ldf(b20, 57 * 4)));
        float m = min3(m0, m1, m2) * 16.666668f - 7.0f;
        covered = 1.0f > m;
    }
    bool path_b = args.dw3 == 0u;
    if ((path_b || on_screen) && covered) return;
    float t_min = lmul(0.01f, h);
    float t_max = float(args.dw2);
    float3 dir = float3(0.0f) - float3(ldf(t10, 0x110), ldf(t10, 0x114), ldf(t10, 0x118));
    atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);

    // The loops (section 3): loop 1 over t354 (instances of mask bit 7, no face culled);
    // loops 2 and 3 over t355 (mask bit 6, back faces culled unless the instance says otherwise).
    bool occluded;
    if (path_b) {
        occluded = args.has_b != 0u && stopped(scene_b, P, dir, t_min, t_max, 0x40u, true);
    } else {
        bool hit_a = args.has_a != 0u && stopped(scene_a, P, dir, t_min, t_max, 0x80u, false);
        occluded = hit_a;
        if (!hit_a && !covered) occluded = args.has_b != 0u && stopped(scene_b, P, dir, t_min, t_max, 0x40u, true);
    }

    // The store (0x1d98-0x1dc4, 0x1df8-0x1e24): the word with the distance's sign bit set.
    if (occluded) {
        u40[idx] = w | 0x8000u;
        atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);
    }
}
