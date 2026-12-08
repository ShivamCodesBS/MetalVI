// CS_TraceShadowRays_Checkerboard 559d9f0184e15fe3, written by hand for Metal's own ray
// structures (XH_GPU_RT=metal). Decoded from the title's program, block by block:
// analysis/decoded/work-rt/559d9f01-part1.md (everything before the traversal) and
// 559d9f01-part2.md (the traversal's interface and the outputs). Offsets in comments are
// byte offsets in that program. The title's traversal loop is one hardware query here.
//
// One thread group (4 x 8 threads, the console's wave of 32) is one record of the tile
// list: an 8 x 8 pixel tile and ONE light. A thread takes one pixel of each horizontal
// pair, the one the frame's checkerboard parity picks.

// 12 + 12 bit octahedral normal in three bytes (0x19c-0x2cc; the same code at 0x6dc-0x79c).
static inline float3 oct24(float3 bytes01) {
    uint b0 = cvt_u32(bytes01.x * 255.0f);
    uint b1 = cvt_u32(bytes01.y * 255.0f);
    uint b2 = cvt_u32(bytes01.z * 255.0f);
    uint p = (b1 << 8) | b0;
    uint p24 = (b2 << 16) | p;
    float ou = float(p & 0xfffu) * 2.4420026e-4f * 2.0f - 1.0f;
    float ov = float(bfe(p24, 12, 12)) * 2.4420026e-4f * 2.0f - 1.0f;
    float nz = 1.0f - fabs(ou) - fabs(ov);
    float tt = saturate(-nz);
    ov += (0.0f <= ov) ? -tt : tt;
    ou += (0.0f <= ou) ? -tt : tt;
    return float3(ou, ov, nz) * rsqrt(ov * ov + ou * ou + nz * nz);
}

// Two-channel octahedral normal (0xc98-0xcfc).
static inline float3 oct2(float2 uv01) {
    float u = uv01.x * 2.0f - 1.0f;
    float v = uv01.y * 2.0f - 1.0f;
    float z = 1.0f - fabs(u) - fabs(v);
    float t = saturate(-z);
    v += (0.0f <= v) ? -t : t;
    u += (0.0f <= u) ? -t : t;
    return float3(u, v, z) * rsqrt(v * v + u * u + z * z);
}

// Material id -> flag word (0x2d0-0x4dc).
constant uint MATERIAL_FLAGS[32] = {
    0x0, 0x1, 0x4, 0x2, 0x40, 0x10, 0x80, 0x8, 0x1000, 0x200, 0x4000, 0x8000,
    0x18000, 0x5, 0x8001, 0x18001, 0x3, 0x1001, 0xC, 0x2C, 0xA, 0x422, 0x622, 0x240,
    0x8040, 0x8200, 0x21000, 0x21010, 0x40000, 0x2020, 0x0, 0x0
};

struct Args {
    uint stencil_in_x; // the stencil view gives its value in x (Metal) and not in y (the console)
    uint pad0;
    uint pad1;
    uint pad2;
};

// What the code before the traversal leaves (part 1's hand-off table).
struct Ray {
    bool in_bounds;    // E: the pixel is inside the view
    bool light_traces; // F: the light has its ray-shadow bit
    bool skip;         // I: back-facing and not traced
    float3 origin;     // v11, v14, v13
    float3 direction;  // v18, v19, v53
    float t_max;       // v17 (before the skip zeroing)
    float n_dot_l;     // v15
    float bias;        // v16
    float falloff;     // v54
    float view_scale;  // v7
    float3 position;   // v9, v10, v8
    uint px, py, parity, v5;
    ulong light;       // s94: the light record's byte in t47
};

#ifdef DEPTH_TEXTURE
#define DEPTH_T depth2d<float>
#else
#define DEPTH_T texture2d<float>
#endif

// The resources the code before the traversal reads.
#define RAY_INPUTS \
    texture2d<float> t116, texture2d<float> t115, texture2d<float> t118, texture2d<float> t119, \
    texture2d<float> t117, texture2d<float> t122, texture2d<float> t128, DEPTH_T t59, texture2d<uint> t120, \
    sampler detail_sampler, const device uchar *t16, const device uchar *t13, const device uchar *t22, \
    const device uchar *t47, const device uchar *t124, const device uchar *t125, const device uchar *t7, \
    const device uchar *t64, const device uchar *b6, const device uchar *b0, uint stencil_in_x
#define RAY_INPUT_NAMES \
    t116, t115, t118, t119, t117, t122, t128, t59, t120, detail_sampler, t16, t13, t22, t47, t124, t125, t7, t64, b6, b0, stencil_in_x

static Ray make_ray(RAY_INPUTS, uint2 tile_record, uint lx, uint ly)
{
    Ray r;
    r.in_bounds = false; r.light_traces = false; r.skip = true;
    r.origin = float3(0.0f); r.direction = float3(0.0f, 0.0f, 1.0f);
    r.t_max = 0.0f; r.n_dot_l = 0.0f; r.bias = 0.0f; r.falloff = 0.0f; r.view_scale = 0.0f; r.position = float3(0.0f); r.light = 0ul;

    // A (0x0-0x13c): the tile record, the pixel.
    uint dw1 = tile_record.y;
    uint light = bfe(dw1, 22, 9);
    uint tile_x = bfe(dw1, 0, 11), tile_y = bfe(dw1, 11, 11);
    ulong L = ulong(light) * 512ul;               // s94
    uint frame = ld(t13, 0x5f0);               // s88
    uint py = (tile_y << 3) + ly;                 // v56
    uint parity = (frame ^ ly) & 1u;              // v58
    uint v5 = (lx << 1) | parity;
    uint px = (tile_x << 3) + v5;                 // v55
    r.px = px; r.py = py; r.parity = parity; r.v5 = v5;
    // (A tile at the view's edge has pixels outside it: they read the edge texel and are dropped at E.)
    uint2 at = min(uint2(px, py), uint2(t116.get_width() - 1u, t116.get_height() - 1u));
    float pyf = float(py), pxf = float(px);
    float pyc = pyf + 0.5f, pxc = pxf + 0.5f;

    // B (0x13c-0x2cc): the pixel's surface.
    float3 g116 = t116.read(at).yzw;
    float g115w = t115.read(at).w;
    float4 g118 = t118.read(at);
    float4 g119 = t119.read(at);
#ifdef DEPTH_TEXTURE
    float dev_depth = t59.read(at);
#else
    float dev_depth = t59.read(at).x;
#endif
    float s36 = ldf(t16, 0x08), s37 = ldf(t16, 0x0c);
    float3 row_x = float3(ldf(t16, 0x10), ldf(t16, 0x14), ldf(t16, 0x18));
    float3 row_y = float3(ldf(t16, 0x1c), ldf(t16, 0x20), ldf(t16, 0x24));
    float3 row_z = float3(ldf(t16, 0x28), ldf(t16, 0x2c), ldf(t16, 0x30));
    float width = ldf(t16, 0x44), height = ldf(t16, 0x48);
    float inv_width = ldf(t16, 0x4c), inv_height = ldf(t16, 0x50);

    float3 N = oct24(g116);                        // (v59, v21, v4)
    float ndc_x = (inv_width * pxc) * 2.0f - 1.0f;
    float ndc_y = (inv_height * pyc) * -2.0f + 1.0f;
    float3 ndc = float3(ndc_x, ndc_y, 1.0f);
    float3 view_ray = float3(dot(row_x, ndc), dot(row_y, ndc), dot(row_z, ndc)); // (v6, v14, v13)
    uint mat_id = cvt_u32(g115w * 255.0f) & 31u;
    uint obj_id = (cvt_u32(g118.w * 255.0f) << 8) | cvt_u32(g118.z * 255.0f);   // v15

    // C: the material's flags.
    uint f = MATERIAL_FLAGS[mat_id];               // v62

    // D (0x4e0-0xd00): the position; the normal the offset is made along.
    float w31 = 1.0f - g118.y;
    float vs = s36 * (1.0f / ((s37 + 1.0f) - dev_depth));    // v7
    float3 P0 = view_ray * vs;                     // (v9, v10, v8)
    float3 P = P0;                                 // (v11, v14, v13)
    float3 N2 = float3(0.0f, 0.0f, 1.0f);          // (v24, v26, v25)
    if ((f & 0x80u) == 0u) {
        float3 g117 = t117.read(at).yzw;        // v32, v33, v34
        uint f_out = f;
        if ((f & 0x2400u) == 0u) {
            // D.A1 (0x568-0x678): only the flag word may change.
            if ((f & 5u) == 5u) { }
            else if ((f & 0x8001u) == 0x8001u) { }
            else if ((f & 3u) == 3u) { }
            else if ((f & 0x1001u) == 0x1001u) { }
            else if ((f & 12u) == 12u) { f_out = (0.0f < g117.z) ? (f | 16u) : f; }
            else if ((f & 10u) == 10u) { f_out = (0.0f < g117.z) ? (f | 16u) : f; }
            else if ((f & 0x8040u) != 0x8040u && (f & 0x5211u) == 0u) {
                f_out = (f != 0u && 0.0f < g117.z) ? (f | 16u) : f;
            }
        } else {
            // D.A2 (0x688-0xc78): layered normals (materials 21, 22, 29).
            uint lin = cvt_u32(width * pyf + pxf);
            uint word = ld(t124, ulong(lin >> 5) * 4ul);
            float4 g122 = t122.read(at);
            uint bit = (1u << (lin & 31u)) & word;
            float a39 = 1.0f - g122.w;
            float3 N3 = oct24(g122.xyz);           // (v6, v60, v37)
            float3 S = N;                          // (v52, v51, v50)
            uint sel40 = 0u;
            float a42 = 0.0f;
            if ((f & 0x2000u) == 0u) {
                // D.A2a
                if ((f & 0x400u) != 0u) {
                    uint e0 = cvt_u32(g118.x * 255.0f);
                    uint y1 = cvt_u32(g119.y * 255.0f);
                    uint x1 = cvt_u32(g119.x * 255.0f);
                    sel40 = bfe(e0, 6, 1);
                    float3 T = float3(1.0f, 0.0f, 0.0f), C = float3(0.0f, 1.0f, 0.0f), B = float3(0.0f, 0.0f, 1.0f);
                    float3 D = N;
                    uint idx = ((y1 << 8) & 0x700u) | x1;
                    w31 = 1.0f - g117.z;
                    float k18 = ((y1 & 8u) == 0u) ? g119.z : 0.0f;
                    if (idx != 0x7ffu) {
                        const device uchar *e = t125 + ulong(idx) * 32ul;
                        float3 A = float3(ldf(e, 0), ldf(e, 4), ldf(e, 8));
                        B = float3(ldf(e, 12), ldf(e, 16), ldf(e, 20));
                        float d = dot(A, B);
                        float3 tv = A - B * d;
                        T = tv * rsqrt(dot(tv, tv));
                        // (0x8d0-0x914: components as the program computes them)
                        float cy = A.z * B.x - A.x * B.z;
                        float cx = A.y * B.z - A.z * B.y;
                        float cz = A.x * B.y - A.y * B.x;
                        C = float3(cx, cy, cz) * rsqrt(cy * cy + cx * cx + cz * cz);
                        if (1.0f > g119.z) {
                            float s2 = ldf(b6, 0x38), s3 = ldf(b6, 0x3c);
                            float wgt = 1.0f - g119.z;
                            float2 dn = t128.sample(detail_sampler, float2(s3 * g117.x, s3 * g117.y), level(0.0f)).xy;
                            float dy_ = s2 * (dn.y * 2.0f - 1.0f);
                            float dx_ = s2 * (dn.x * 2.0f - 1.0f);
                            float3 q = C * dy_ + T * dx_;
                            float3 n = q * wgt + N;
                            D = n * rsqrt(dot(n, n));
                        }
                    }
                    float3 E = N3 - D;
                    bool big = 0.019607844f < k18;
                    bool has_idx = idx != 0x7ffu;
                    D += a39 * E;
                    S = N;
                    N3 = D * rsqrt(dot(D, D));
                    f_out = f | 1u;
                    if (big && has_idx) {
                        float b = g117.y * 2.0f - 1.0f;
                        float a = g117.x * 2.0f - 1.0f;
                        float s28 = ldf(b6, 0x50), s29 = ldf(b6, 0x54), s30 = ldf(b6, 0x58);
                        float3 Ev = C * b + T * a;
                        float rr = sqrt(b * b + a * a);
                        float pw = saturate(rr * s28);
                        float di = rsqrt(dot(Ev, Ev));
                        float3 g = Ev * (-di) - B;
                        g = s29 * g + B;
                        pw = exp2(s30 * log2(pw));
                        g += (B - g) * pw;
                        g = g * rsqrt(dot(g, g));
                        float3 h = g - N;
                        float3 sv = N + k18 * h;
                        S = sv * rsqrt(dot(sv, sv));
                        f_out = f | 0x805u;
                    }
                    a42 = a39;
                }
            } else {
                // D.A2b (0xb58-0xc00)
                bool has_bit = bit != 0u;
                f_out = f | 16u;
                float k18 = has_bit ? a39 : 0.0f;
                uint t = (cvt_u32(g119.x * 255.0f) & 0x80u) | bit;
                if (t != 0u) sel40 = bfe(cvt_u32(g118.x * 255.0f), 6, 1);
                w31 = 1.0f - g117.z;
                if (has_bit) {
                    a42 = a39;
                    float3 n = (N3 - N) * k18 + N;
                    N3 = n * rsqrt(dot(n, n));
                }
                S = N;
            }
            if (((f_out & 0x400u) | bit) != 0u && sel40 != 0u) {
                S += (N3 - S) * a42;
                S = S * rsqrt(dot(S, S));
            }
            N = S;
        }
        f = f_out;
    } else {
        // D.B (0xc98-0xcfc): a second normal (material 6).
        N2 = oct2(g119.zw);
    }

    // E (0xd04): outside the view nothing is traced.
    r.view_scale = vs;
    r.position = P0;
    r.light = L;
    if (width <= pxf || height <= pyf) return r;
    r.in_bounds = true;

    // F (0xd44-0xdbc): the light.
    const device uchar *lt = t47 + L;
    float3 light_pos = float3(ldf(lt, 0), ldf(lt, 4), ldf(lt, 8));
    uint dw3 = ld(lt, 12), dw4 = ld(lt, 16), dw5 = ld(lt, 20), dw6 = ld(lt, 24);
    uint dw34 = ld(lt, 0x88);
    float dist = length(light_pos - P);
    float rlo = h2f(dw34), rhi = h2f(dw34 >> 16);
    r.falloff = saturate((dist - rlo) * (1.0f / (rhi - rlo)));
    if ((dw6 & 0x10000000u) == 0u) return r;
    r.light_traces = true;

    // G (0xdc0-0xf08): where the ray goes.
    uint4 st4 = t120.read(at);
    uint st = stencil_in_x != 0u ? st4.x : st4.y;
    float3 o = float3(h2f(dw5), h2f(dw5 >> 16), h2f(dw6));
    uint dw16 = ld(lt, 64);
    bool wlt1 = 1.0f > w31;
    o = o * rsqrt(dot(o, o));
    float od = float((dw16 >> 24) & 0xffu) * 0.003921569f;
    float3 target = o * od + light_pos;
    float3 td = target - P;
    uint f2 = (wlt1 && ((f >> 10) & 1u) == 1u) ? (f & 0x7f7ffu) : f;
    bool b10 = ((f2 >> 10) & 1u) == 1u;
    bool b4 = ((f2 >> 4) & 1u) == 1u;
    bool b7 = ((f2 >> 7) & 1u) == 1u;
    float td2 = dot(td, td);
    float tdist = sqrt(td2);
    float3 R = td * rsqrt(td2);                    // (v18, v19, v53)
    bool st_is_1 = (st & 3u) == 1u;
    bool use_n = ((st & 7u) == 5u) || ((f & 0x80u) == 0u);
    float3 Nb = use_n ? N : N2;                    // (v37, v21, v22)
    bool push_through = (!st_is_1 && b4) || b7;    // s3

    // H (0xf0c-0x1150): a light with a profile is sampled inside its cone.
    if ((dw4 & 0x3fe00u) != 0x3fe00u) {
        uint ay = cvt_u32(pyc);
        uint ax = cvt_u32(0.5f * pxc);
        uint fr = frame & 0xffffffu;
        uint h16 = 0xc083c5u * (ay & 0xffffffu) + 0x3c6ef35fu;
        uint h17 = 0xc083c5u * (ax & 0xffffffu) + 0x3c6ef35fu;
        uint sd = 0x3c6ef35fu + fr * 0xc083c5u;
        h17 = (h16 & 0xffffffu) * (sd & 0xffffffu) + h17;
        h16 = (h17 & 0xffffffu) * (sd & 0xffffffu) + h16;
        uint x18 = (h17 >> 12) ^ h17;
        uint x19 = (h16 >> 12) ^ h16;
        h16 = (h17 & 0xffffffu) * (h16 & 0xffffffu) + sd;
        float pscale = ldf(t22, ulong(bfe(dw4, 9, 9)) * 0x88ul + 0x60ul);
        h16 = (h16 >> 12) ^ h16;
        h17 = (x19 & 0xffffffu) * (h16 & 0xffffffu) + x18;
        h16 = (h17 & 0xffffffu) * (h16 & 0xffffffu) + x19;
        float id2 = 1.0f / max(1.0e-4f, td2);
        float rnd1 = float(h16 & 0xffffffu) * 5.9604645e-8f * 2.0f - 1.0f;
        float rnd2 = float(h17 & 0xffffffu) * 5.9604645e-8f * 2.0f - 1.0f;
        float srcsz = max(0.01f, pscale * h2f(dw3 >> 16) * 0.33333334f);
        float tanr = sqrt(srcsz * srcsz * id2);
        float3 W = td * (1.0f / tdist);
        bool not_pole = 0.99f > fabs(W.z);
        float c26 = not_pole ? 0.0f : 1.0f, c30 = not_pole ? 1.0f : 0.0f;
        float uy = W.x * c30 - W.z * c26;
        float ux = W.z * 0.0f - W.y * c30;
        float uz = -0.0f * W.x + W.y * c26;
        float3 T1 = float3(ux, uy, uz) * rsqrt(uy * uy + ux * ux + uz * uz);
        float3 T2 = float3(W.y * T1.z - W.z * T1.y, W.z * T1.x - W.x * T1.z, W.x * T1.y - W.y * T1.x);
        float phi, rad;
        if (fabs(rnd2) > fabs(rnd1)) {
            phi = 0.78539819f * (rnd1 * (1.0f / rnd2));
            rad = rnd2;
        } else {
            phi = (rnd2 * (1.0f / rnd1)) * -0.78539819f + 1.5707964f;
            rad = rnd1;
        }
        float dy2 = tanr * (rad * sin(phi));
        float dx2 = tanr * (rad * cos(phi));
        float cz = sqrt(1.0f - (dy2 * dy2 + dx2 * dx2));
        R = W * cz + T1 * dx2 + T2 * dy2;
    }

    // I (0x1154-0x1284): the origin leaves the surface.
    float obias = 0.0f;
    if (obj_id != 0xffffu) {
        uint a = ld(t7, ulong(obj_id) * 48ul + 12ul) >> 16;
        uint b = ld(t64, ulong(a) * 32ul + 24ul);
        obias = ((b & 0x00400000u) == 0u) ? float((b >> 24) & 0xffu) * 0.003921569f : 0.05f;
    }
    float ndl = dot(R, Nb);
    bool back = 0.0f > ndl;
    r.skip = false;
    if (push_through && back) {
        P += 0.1f * -Nb;
        r.bias = -0.1f;
    } else {
        float k = st_is_1 ? 0.0f : 0.005f * (0.5f * vs);
        r.bias = max3(0.002f, k, obias);
        P += Nb * r.bias;
        r.skip = !(b10 || !back);
    }
    r.n_dot_l = ndl;

    // J (0x1288-0x13d4): how far, and the light's box.
    float t_max = tdist - h2f(ld(lt, 0x68));
    if (ld(lt, 0x1fc) != 0u) {
        float3 m0 = float3(ldf(lt, 0x1c0), ldf(lt, 0x1c4), ldf(lt, 0x1c8));
        float3 m1 = float3(ldf(lt, 0x1d0), ldf(lt, 0x1d4), ldf(lt, 0x1d8));
        float3 m2 = float3(ldf(lt, 0x1e0), ldf(lt, 0x1e4), ldf(lt, 0x1e8));
        float3 half_extent = float3(ldf(lt, 0x1cc), ldf(lt, 0x1dc), ldf(lt, 0x1ec));
        float3 dl = float3(dot(m0, R), dot(m1, R), dot(m2, R));
        float3 inv = 1.0f / dl;
        float3 oo = P - float3(ldf(b0, 0xc0), ldf(b0, 0xc4), ldf(b0, 0xc8));
        oo += float3(ldf(lt, 0x1f0), ldf(lt, 0x1f4), ldf(lt, 0x1f8));
        float3 lo = float3(dot(m0, oo), dot(m1, oo), dot(m2, oo));
        float3 n = (-half_extent - lo) * inv;
        float3 p = (half_extent - lo) * inv;
        float t_near = max3(min(n.x, p.x), min(n.y, p.y), min(n.z, p.z));
        float t_far = min3(max(n.x, p.x), max(n.y, p.y), max(n.z, p.z));
        float th = !(t_far < t_near) ? t_near : -1.0f;
        t_max = !(0.0f <= th) ? t_max : min(t_max, th);
    }
    r.origin = P;
    r.direction = R;
    r.t_max = t_max;
    return r;
}

// A cell of the tile's 8 x 8 grid of halves (the console's group memory from byte 2052; index
// x * 8 + y). The console reads up to 8 cells before the grid for a pixel in column 0 or row 0
// of column 0: leftovers of its traversal stack. Here those read as 0, which no neighbour test
// passes (part 2, "UNSURE 5").
static inline half cell(threadgroup half *grid, int index) { return index < 0 ? half(0.0h) : grid[index]; }

kernel void cs_trace_shadow_rays_checkerboard(
    instance_acceleration_structure scene [[buffer(0)]],
    const device uint *u49 [[buffer(1)]],        // the tile list: two words a record
    const device uchar *t16 [[buffer(2)]],
    const device uchar *t13 [[buffer(3)]],
    const device uchar *t22 [[buffer(4)]],
    const device uchar *t47 [[buffer(5)]],
    const device uchar *t124 [[buffer(6)]],
    const device uchar *t125 [[buffer(7)]],
    const device uchar *t7 [[buffer(8)]],
    const device uchar *t64 [[buffer(9)]],
    const device uchar *b6 [[buffer(10)]],
    const device uchar *b0 [[buffer(11)]],
    const device uchar *b5 [[buffer(12)]],
    const device int *t72 [[buffer(13)]],
    device atomic_uint *u31 [[buffer(14)]],
    device uint *u48 [[buffer(15)]],
    constant Args &args [[buffer(16)]],
    // What a run says about the kernel (the host's `rt-metal` line): pixels in the view, rays
    // traced, rays that met something, pixels of a light that traces nothing, pixels not traced
    // (facing away), tiles kept pixel by pixel, tiles resolved as one value, tiles already per pixel.
    device atomic_uint *stats [[buffer(17)]],
    texture2d<float> t116 [[texture(0)]],
    texture2d<float> t115 [[texture(1)]],
    texture2d<float> t118 [[texture(2)]],
    texture2d<float> t119 [[texture(3)]],
    texture2d<float> t117 [[texture(4)]],
    texture2d<float> t122 [[texture(5)]],
    texture2d<float> t128 [[texture(6)]],
    DEPTH_T t59 [[texture(7)]],
    texture2d<uint> t120 [[texture(8)]],
    texture2d<uint, access::read_write> u43 [[texture(9)]],
    texture2d<uint, access::write> u44 [[texture(10)]],
    texture2d<uint, access::write> u38 [[texture(11)]],
    sampler detail_sampler [[sampler(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]])
{
    threadgroup half g_grid[64];
    threadgroup uint g_tile;

    uint lx = local.x, ly = local.y;
    uint lane = ly * 4u + lx;
    uint stencil_in_x = args.stencil_in_x;
    uint2 tile_record = uint2(u49[group.x * 2u], u49[group.x * 2u + 1u]);
    uint tile_word = tile_record.x;                 // s82
    uint tile_x = bfe(tile_record.y, 0, 11), tile_y = bfe(tile_record.y, 11, 11);

    Ray r = make_ray(RAY_INPUT_NAMES, tile_record, lx, ly);
    const device uchar *lt = t47 + r.light;

    // The traversal (0x13d8-0x20b8) as one query: instances whose mask has bit 6 or 7, back
    // faces culled unless the instance says otherwise, 0 <= t < t-max, the first accepted
    // triangle ends it. Every triangle counts as opaque (the loop reads no opacity).
    bool no_trace = false;
    float hit_dist = -1000.0f;
    float vis = 0.0f;
    bool did_ray = false;
    bool did_occ = false;
    bool did_notrace = false;
    bool did_skip = false;
    if (r.in_bounds && !r.light_traces) {
        vis = 1.0f;
        did_notrace = true;
    } else if (r.in_bounds) {
        float t_max = r.skip ? 0.0f : r.t_max;
        t_max = -r.bias * fabs(r.n_dot_l) + t_max;          // v15 @0x13f8
        bool occluded = false;
        // Guard against NaN/Inf/zero-length rays (e.g. sky pixels or degenerate area-light cone)
        // which otherwise trigger full-BVH fallback traversal on Apple Silicon RT hardware.
        bool ray_ok = !r.skip && isfinite(t_max) && t_max > 0.0f && t_max < 1.0e6f
            && all(isfinite(r.origin)) && all(isfinite(r.direction))
            && dot(r.direction, r.direction) > 1.0e-12f;
        if (ray_ok) {
            intersector<triangle_data, instancing> inter;
            inter.assume_geometry_type(geometry_type::triangle);
            inter.accept_any_intersection(true);
            inter.force_opacity(forced_opacity::opaque);
            inter.set_triangle_cull_mode(triangle_cull_mode::back);
            auto hit = inter.intersect(ray(r.origin, r.direction, 0.0f, t_max), scene, 0xC0u);
            did_ray = true;
            if (hit.type == intersection_type::triangle) {
                occluded = true;
                t_max = hit.distance;
                did_occ = true;
            }
        }
        did_skip = r.skip;
        no_trace = r.skip || occluded;                      // s1 @0x20e4
        hit_dist = occluded ? t_max : -1000.0f;             // v32 @0x20e8
        vis = no_trace ? 0.0f : 1.0f;                       // v27
    }
    uint st0 = simd_sum(uint(r.in_bounds));
    uint st1 = simd_sum(uint(did_ray));
    uint st2 = simd_sum(uint(did_occ));
    uint st3 = simd_sum(uint(did_notrace));
    uint st4 = simd_sum(uint(did_skip));
    if (lane == 0u) {
        if (st0 != 0u) atomic_fetch_add_explicit(&stats[0], st0, memory_order_relaxed);
        if (st1 != 0u) atomic_fetch_add_explicit(&stats[1], st1, memory_order_relaxed);
        if (st2 != 0u) atomic_fetch_add_explicit(&stats[2], st2, memory_order_relaxed);
        if (st3 != 0u) atomic_fetch_add_explicit(&stats[3], st3, memory_order_relaxed);
        if (st4 != 0u) atomic_fetch_add_explicit(&stats[4], st4, memory_order_relaxed);
    }

    // B.1: the pixel's own cell: its linear depth, negative where it is in shadow. The pair's
    // other pixel is 0 (0x296c; nothing reads the grid before the first barrier, so it is
    // written here). A pixel outside the view leaves 0 too (the console: whatever was there).
    uint own_x = r.v5;
    uint other_x = own_x ^ 1u;
    g_grid[own_x * 8u + ly] = r.in_bounds ? half((0.5f > vis ? -1.0f : 1.0f) * r.view_scale) : half(0.0h);
    g_grid[other_x * 8u + ly] = half(0.0h);

    // B.2 (0x2130-0x21c0): how wide the penumbra is at this pixel.
    float3 light_pos = float3(ldf(lt, 0), ldf(lt, 4), ldf(lt, 8));
    uint dw3 = ld(lt, 12), dw4 = ld(lt, 16);
    float3 to_light = light_pos - r.position;
    float il = rsqrt(lmul(to_light.y, to_light.y) + to_light.x * to_light.x + to_light.z * to_light.z);
    float rad = h2f(dw3 >> 16) * 0.33333334f;
    float dd = 1.0f / lmul(ldf(b5, 0xc0), r.view_scale);
    uint profile = (dw4 >> 9) & 0x1ffu;
    float m24 = ldf(t22, ulong(profile) * 136ul + 0x60ul);
    float q = max(0.01f, lmul(m24, rad));
    q = max(0.0f, lmul(lmul(hit_dist, il), q));
    float ratio = (hit_dist != -1000.0f) ? lmul(q, dd) : 10000.0f;

    // B.3: this pixel's value.
    float falloff = r.falloff;
    float val = saturate(vis + falloff);
    uint s21 = ld(b5, 0x88);
    bool four = (s21 & 1u) == 1u;
    float scale = four ? 15.0f : 255.0f;
    // B.3-B.4 (0x2218-0x27d4): SIMD32 wave reductions (exact 32-lane group = 1 Metal SIMD group).
    float wave_min = simd_min(ratio);
    float first = simd_broadcast_first(val);
    bool all_same = simd_all(val == first);
    float sum = simd_sum(val);
    float sum_sq = simd_sum(val * val);

    if (lane == 0u) {
        uint l21 = ld(lt, 0x54);
        bool v8f = true;
        if ((tile_record.y >> 31) == 0u) {
            uint l35 = ld(lt, 0x8c);
            float wm = (wave_min != 10000.0f) ? float(cvt_u32(wave_min)) : 0.0f;
            v8f = !(4.0f < wm) || (((l35 >> 1) & 1u) != 0u);
        }
        uint i72 = l21 & 0x1ffu;
        int off_x = t72[i72 * 2u], off_y = t72[i72 * 2u + 1u];
        bool skip = v8f || (all_same && tile_word < 256u);
        int tx = off_x / 8 + int(tile_x);
        int ty = off_y / 8 + int(tile_y);
        uint tile_out = tile_word;
        if (tile_word > 255u) {
            if (!skip) {
                uint slot = atomic_fetch_add_explicit(&u31[4], 1u, memory_order_relaxed);
                uint w1 = (tile_y << 16) | tile_x;
                uint w0 = (((uint(ty) & 0x3ffu) | 0x800u) << 14) | (uint(tx) & 0x3fffu);
                u48[slot * 3u] = w0; u48[slot * 3u + 1u] = w1; u48[slot * 3u + 2u] = 0u;
            }
        } else {
            float inv_n = 1.0f / 32.0f;
            float thr = as_type<float>(atomic_load_explicit(&u31[3], memory_order_relaxed));
            float mean = sum * inv_n;
            float var = sum_sq * inv_n - mean * mean;
            bool resolved = !(thr < var) || all_same;
            int res = -1;
            if (!resolved) {
                uint px = skip ? 0u : uint(tx);
                uint py = skip ? 0u : uint(ty);
                uint fl = skip ? 0u : 0x02000000u;
                uint w1 = skip ? 0u : ((tile_y << 16) | tile_x);
                uint slot = atomic_fetch_add_explicit(&u31[0], 1u, memory_order_relaxed);
                uint cap = ld(b5, 0x54);
                if (slot < cap) {
                    atomic_fetch_max_explicit(&u31[1], slot, memory_order_relaxed);
                    if (!skip) {
                        uint slot2 = atomic_fetch_add_explicit(&u31[4], 1u, memory_order_relaxed);
                        uint w0 = fl | ((py << 14) & 0x00ffc000u) | (px & 0x3fffu);
                        u48[slot2 * 3u] = w0; u48[slot2 * 3u + 1u] = w1; u48[slot2 * 3u + 2u] = 0u;
                    }
                    res = int(slot);
                }
            }
            uint outv = (res == -1) ? cvt_u32(mean * scale + 0.5f) : uint(res) + 256u;
            tile_out = outv;
            if (res == -1) {
                float inv_scale = 1.0f / scale;
                float k = 1.0f;
                if (profile != 0x1ffu) k = saturate((1.0f - ldf(t22, ulong(profile) * 136ul + 0x68ul)) * 2.0f);
                uint l24 = ld(lt, 0x60);
                float qv = lmul(float(outv), inv_scale);
                float pv = lmul(float(tile_word), inv_scale);
                qv = lmul(lmul(qv - 1.0f, 0.003921569f), k);
                qv = qv * float(l24 >> 24) + 1.0f;
                pv = lmul(pv, qv);
                outv = cvt_u32(scale * pv + 0.5f);
            }
            if (uint(tx) < u38.get_width() && uint(ty) < u38.get_height()) u38.write(uint4(outv), uint2(uint(tx), uint(ty)));
        }
        g_tile = tile_out;
        atomic_fetch_add_explicit(&stats[tile_word > 255u ? 7 : (tile_out > 255u ? 5 : 6)], 1u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // B.5 (0x27d8-0x2cf8): the pixel's own texel, where the tile was not resolved as a whole.
    uint tw = g_tile;
    if (tw < 256u) return;
    uint per_row = ld(b5, 0x50);
    if (per_row == 0u) return;
    float inv_scale = 1.0f / scale;
    uint xin = four ? lx : own_x;
    float base = lmul(float(tile_word), inv_scale);
    uint s3 = four ? 4u : 8u;
    float prev_lo = base, prev_hi = base;
    if (tile_word >= 256u) {
        uint n = tile_word - 256u;
        uint2 c = uint2(s3 * (n % per_row) + xin, ((n / per_row) << 3) + ly);
        uint raw = (c.x < u43.get_width() && c.y < u43.get_height()) ? u43.read(c).x : 0u;
        if (!four) {
            prev_lo = prev_hi = lmul(float(raw), 0.003921569f);
        } else {
            prev_lo = lmul(float(raw & 15u), 0.06666667f);
            prev_hi = lmul(float((raw >> 4) & 15u), 0.06666667f);
        }
    }
    // The pair's untraced pixel takes its four traced neighbours of like depth.
    uint yd = min(ly + 1u, 7u);
    uint xr = min(other_x + 1u, 7u);
    uint n2 = tw - 256u;
    float c2 = ldf(t16, 0x08), c3 = ldf(t16, 0x0c);
#ifdef DEPTH_TEXTURE
    float nd = t59.read(min(uint2((tile_x << 3) + other_x, r.py), uint2(t59.get_width() - 1u, t59.get_height() - 1u)));
#else
    float nd = t59.read(min(uint2((tile_x << 3) + other_x, r.py), uint2(t59.get_width() - 1u, t59.get_height() - 1u))).x;
#endif
    int nb = int(other_x * 8u + ly);
    half h_u = cell(g_grid, nb - 1);
    half h_d = g_grid[other_x * 8u + yd];
    half h_l = cell(g_grid, nb - 8);
    half h_r = g_grid[xr * 8u + ly];
    float ln = lmul(c2, 1.0f / ((c3 + 1.0f) - nd));
    uint2 oc = uint2(s3 * (n2 % per_row) + xin, ((n2 / per_row) << 3) + ly);
    float e_u = -ln * (1.0f / fabs(float(h_u))) + 1.0f;
    float e_d = -ln * (1.0f / fabs(float(h_d))) + 1.0f;
    float e_l = -ln * (1.0f / fabs(float(h_l))) + 1.0f;
    float e_r = -ln * (1.0f / fabs(float(h_r))) + 1.0f;
    float w_u = (0.025f < fabs(e_u)) ? 0.0f : 1.0f;
    float w_d = (0.025f < fabs(e_d)) ? 0.0f : 1.0f;
    float w_l = (0.025f < fabs(e_l)) ? 0.0f : 1.0f;
    float w_r = (0.025f < fabs(e_r)) ? 0.0f : 1.0f;
    float sw = ((w_d + w_u) + w_l) + w_r;
    float nv = val;
    if (0.0f < sw) {
        float acc = lmul(w_d, (h_d > 0.0h) ? 1.0f : 0.0f);
        acc += w_u * ((h_u > 0.0h) ? 1.0f : 0.0f);
        acc += w_r * ((h_r > 0.0h) ? 1.0f : 0.0f);
        acc += w_l * ((h_l > 0.0h) ? 1.0f : 0.0f);
        nv = lmul(1.0f / sw, acc);
    }
    float nval = saturate(nv + falloff);
    if (oc.x >= u43.get_width() || oc.y >= u43.get_height()) return;

    if (!four) {
        // (8 bits a pixel: the console stores the neighbour's value, then the pixel's own, to
        // the same texel: 0x2b94, 0x2bc4. The second is what stays.)
        u43.write(uint4(cvt_u32(255.0f * val + 0.5f)), oc);
        return;
    }
    // 4 bits a pixel: a texel holds the pair, the even pixel in the low half.
    bool par = r.parity != 0u;
    float p_lo = (tile_word < 256u) ? base : prev_lo;
    float p_hi = (tile_word < 256u) ? base : prev_hi;
    float v_e = par ? nval : val;
    float v_o = par ? val : nval;
    float k = 0.003921569f;
    if (profile != 0x1ffu) k = 0.003921569f * saturate((1.0f - ldf(t22, ulong(profile) * 136ul + 0x68ul)) * 2.0f);
    uint l24 = ld(lt, 0x60);
    k = lmul(k, float(l24 >> 24));
    v_e = k * (v_e - 1.0f) + 1.0f;
    v_o = k * (v_o - 1.0f) + 1.0f;
    float lo = 15.0f * saturate(lmul(v_e, p_lo)) + 0.5f;
    float hi = 15.0f * saturate(lmul(v_o, p_hi)) + 0.5f;
    uint packed = (cvt_u32(hi) << 4) | cvt_u32(lo);
    u43.write(uint4(packed), oc);
    u44.write(uint4(packed), oc);
}
