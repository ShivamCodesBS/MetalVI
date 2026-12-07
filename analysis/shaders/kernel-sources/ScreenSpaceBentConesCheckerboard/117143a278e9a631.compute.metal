// ScreenSpaceBentConesCheckerboard (117143a278e9a631), written by hand from the console listing
// (console.txt) and the translator's output (kdump/translated.metal). See
// ScreenSpaceBentConesCheckerboard.md for what it does and for every departure from the console's
// arithmetic. Interface (main0, resources, thread-group size) is the translated function's.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
struct _Smp { sampler s; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture2d<float, access::sample> _T2fs;
typedef texture2d<float, access::read_write> _T2fw;
typedef texture_buffer<float, access::read> _Tbfr;
struct _AB {
    uint ud[8];
    constant _Smp *ss;
};

// ---- the console's arithmetic, as the translator writes it ----

// A buffer view with its length in 32-bit words. The game builds the translated function with
// checked loads (_ldc): a load past the view's length reads zero. Every load here is bounded the
// same way (no branch: past the end it reads through the null address, as the translated function does).
struct Words { device uint *p; uint n; };
static inline Words words(constant _Buf *b) { return Words{reinterpret_cast<device uint *>(b->p), uint(b->meta) >> 2u}; }
static inline uint ldu(Words v, uint o) { uint i = o >> 2u; device uint *q = (i < v.n) ? v.p + i : reinterpret_cast<device uint *>(0ul); return *q; }
static inline float ldf(Words v, uint o) { return as_type<float>(ldu(v, o)); }
static inline float3 ld3(Words p, uint o) { return float3(ldf(p, o), ldf(p, o + 4u), ldf(p, o + 8u)); }

// The console's "legacy" multiply: a zero operand wins over an infinity or a NaN.
static inline float mulz(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
// MUL: a legacy multiply whose operands are finite whenever the inputs are (see the .md), so the
// plain product is the same number. -DBENT_ZERO_WINS_ALL turns every one back into mulz.
#ifdef BENT_ZERO_WINS_ALL
#define MUL(a, b) mulz((a), (b))
#else
#define MUL(a, b) ((a) * (b))
#endif

static inline float sat(float x) { return fmin(fmax(x, 0.0f), 1.0f); }
// min / max of two zeros of unlike sign: the console gives -0 / +0.
static inline float minz(float a, float b) {
    uint u = as_type<uint>(a) | as_type<uint>(b);
    return ((u & 0x7fffffffu) == 0u) ? as_type<float>(u) : fmin(a, b);
}
static inline float maxz(float a, float b) {
    uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    return (((ua | ub) & 0x7fffffffu) == 0u) ? as_type<float>(ua & ub) : fmax(a, b);
}
static inline bool nan_bits(float a) { return (as_type<uint>(a) & 0x7fffffffu) > 0x7f800000u; }
static inline float med3(float a, float b, float c) {
    float lo = fmin(a, b), hi = fmax(a, b);
    float m = fmax(lo, fmin(hi, c));
    return (nan_bits(a) || nan_bits(b) || nan_bits(c)) ? fmin(lo, c) : m;
}
static inline float fract1(float x) { float f = fract(x); return (f >= 1.0f) ? 0.99999994f : f; }

// The console's sine and cosine take turns, not radians.
static inline float turns(float radians) { return fma(radians, 0.15915494f, -trunc(MUL(0.15915494f, radians))); }
static inline float turn_frac(float t) { float f = t - rint(t); return (t == 0.0f) ? t : f; }
static inline float sin_frac(float f) { float s = sin(f * 6.2831855f); return (fabs(f) == 0.5f) ? 0.0f : s; }
static inline float cos_frac(float f) { float c = cos(f * 6.2831855f); return (fabs(f) == 0.25f) ? 0.0f : c; }
static inline float sin_rad(float a) { return sin_frac(turn_frac(turns(a))); }
static inline float cos_rad(float a) { return cos_frac(turn_frac(turns(a))); }

// The title's arc cosine for [0, 1] (its branch for negative arguments cannot be taken: the
// argument is always a saturated value).
static inline float acos01(float c) {
    float p = fma(-0.0187293f, c, 0.074261f);
    p = fma(c, p, -0.2121144f);
    p = fma(c, p, 1.5707288f);
    return sqrt(1.0f - c) * p;
}
// -1, 0 or 1.
static inline float sign0(float x) {
    return (0.0f < x || 0.0f > x) ? as_type<float>(0x3f800000u | (as_type<uint>(x) & 0x80000000u)) : 0.0f;
}
// The title's cheap 1 / sqrt: the magic number alone, no refinement step.
static inline float quick_rsqrt(float x) { return as_type<float>(0x5f3759dfu - uint(as_type<int>(x) >> 1u)); }
static inline float sq3(float y, float x, float z) { return fma(z, z, fma(x, x, MUL(y, y))); }

// ---- the horizon search ----

struct View {
    _T2fs depth;       // half-resolution depth, bilinear
    sampler smp;
    float2 inv_size;   // 1 / target size
    float2 ndc_scale;  // 2 / projection scale
    float2 ndc_bias;   // 1 / projection scale
    float z_scale;     // depth to view z: z_scale / (z_bias - depth)
    float z_bias;
    float3 P;          // view position of the pixel (x, y, z)
    float3 V;          // unit vector from the pixel to the eye
    float falloff;     // distance falloff over the pixel's z
};

// One tap of a slice: the cosine of the horizon angle the tap's depth gives, faded towards `base`
// (the cosine at the tangent plane) with the tap's distance in z.
static inline float horizon_tap(const View v, float2 pixel, float base) {
    float2 uv = float2(MUL(v.inv_size.x, pixel.x), MUL(v.inv_size.y, pixel.y));
    float r = 1.0f / (v.z_bias - v.depth.sample(v.smp, uv, level(0.0f)).x);
    float z = mulz(v.z_scale, r);
    float dz = fma(v.z_scale, r, -v.P.z);
    float dy = fma(fma(v.ndc_scale.y, uv.y, -v.ndc_bias.y), z, -v.P.y);
    float dx = fma(fma(v.ndc_scale.x, uv.x, -v.ndc_bias.x), z, -v.P.x);
    float k = quick_rsqrt(sq3(dy, dx, dz));
    float d = fma(dz, v.V.z, fma(dx, v.V.x, MUL(dy, v.V.y)));
    float f = MUL(fabs(dz), v.falloff);
    float w = sat(MUL(f, f));
    return fma(fma(d, -k, base), w, MUL(k, d));
}

struct Slice {
    float tz;       // the bent vector's part along the view axis
    float b;        // its part along the slice direction
    float vis;      // the slice's visibility
    float weight;   // length of the normal projected on the slice, floored at 0.15
};

// One slice: direction (c, s) in the screen, two taps each way at `near` and `far` pixels.
static inline Slice trace_slice(const View v, float3 n, float c, float s, float2 centre, float2 near, float2 far) {
    float3 V = v.V;
    // The normal projected on the slice plane.
    float zc = MUL(V.z, c), zs = MUL(s, V.z);
    float axis = fma(c, V.y, -MUL(s, V.x));
    float q = fma(-n.z, axis, fma(n.x, zs, MUL(n.y, zc)));
    float k = quick_rsqrt(sq3(zc, zs, axis));
    float pn_x = fma(k, -MUL(q, zs), n.x);
    float pn_y = fma(MUL(q, zc), k, -n.y);
    float pn_z = fma(-MUL(axis, q), k, -n.z);
    float dir_v = fma(c, V.x, MUL(s, V.y));
    float pn_v = fma(pn_z, V.z, fma(pn_x, V.x, MUL(pn_y, V.y)));
    float len2 = sq3(pn_y, pn_x, pn_z);
    float side = fma(-MUL(V.z, dir_v), pn_z, fma(fma(V.x, -dir_v, c), pn_x, MUL(fma(V.y, -dir_v, s), pn_y)));
    // Zero wins kept: the projected normal can be the zero vector, and then rsqrt is infinite.
    float cos_n = sat(mulz(pn_v, rsqrt(len2)));
    float ac = acos01(cos_n);
    float sgn = sign0(side);
    float n_angle = MUL(sgn, ac);

    // Horizons: the forward pair against cos(n + pi/2), the backward pair against cos(n - pi/2).
    float base_f = cos_rad(fma(sgn, ac, 1.5707964f));
    float h_f = maxz(fmax(horizon_tap(v, centre + near, base_f), -1.0f), horizon_tap(v, centre + far, base_f));
    float base_b = cos_rad(fma(sgn, ac, -1.5707964f));
    float h_b = maxz(fmax(horizon_tap(v, centre - near, base_b), -1.0f), horizon_tap(v, centre - far, base_b));

    // Cosines to angles (a fitted arc cosine), clamped to the hemisphere about the normal.
    float hm = fmax(-1.5707964f, fma(-fma(-0.698131f, MUL(h_b, h_b), -0.872664f), h_b, fma(-sgn, ac, -1.5707964f)));
    float hp = fmin(1.5707964f, fma(fma(-0.698131f, MUL(h_f, h_f), -0.872664f), h_f, fma(-sgn, ac, 1.5707964f)));
    float g0 = fma(sgn, ac, hm), g1 = fma(sgn, ac, hp);

    float sin_n = sin_rad(n_angle);
    float sin_h = sin_rad(hp) + sin_rad(hm);
    float f3m = turn_frac(turns(fma(3.0f, g0, -n_angle)));
    float f3p = turn_frac(turns(fma(3.0f, g1, -n_angle)));
    float f1m = turn_frac(turns(fma(sgn, ac, g0)));
    float f1p = turn_frac(turns(fma(sgn, ac, g1)));

    Slice r;
    float tz = fma(8.0f, cos_n, -cos_frac(f3m)) - cos_frac(f3p);
    r.tz = MUL(-0.083333336f, fma(-3.0f, cos_frac(f1p) + cos_frac(f1m), tz));
    float b = fma(16.0f, sin_n, -sin_frac(f3m)) - sin_frac(f3p);
    b = fma(-3.0f, sin_frac(f1p) + sin_frac(f1m), b);
    r.b = MUL(0.083333336f, fma(6.0f, sin_h, b));
    float vis = -cos_rad(fma(g0, 2.0f, -n_angle)) - cos_rad(fma(g1, 2.0f, -n_angle));
    r.vis = fma((g1 + g0) * 2.0f, sin_n, fma(2.0f, cos_n, vis));
    float len = sqrt(len2);
    r.weight = fma(0.15f, 1.0f - len, len);
    return r;
}

// ---- the checkerboard fill ----

struct Fill {
    float3 n;      // sum of weighted unit vectors
    float weight;  // sum of weights
    float len;     // sum of weighted lengths
    float lo, hi;  // least and greatest length seen (the pixel's own included)
};

// One neighbour of the thread group's store (xyz: its bent vector, w: its view z), weighted by how
// near its depth is to the depth of the pixel being filled. Every multiply keeps zero-wins: a
// skipped neighbour's vector is zero and its rsqrt infinite, and the console's own sums go NaN there.
static inline void fill_from(float4 s, float max_z, float z_other, bool first, thread Fill &a) {
    if (!(max_z > s.w)) return;
    float w = sat(mulz(6.6666665f, -mulz(fabs(s.w - z_other), 1.0f / fmax(1e-5f, s.w))) + 1.0f);
    float len2 = fma(s.z, s.z, fma(s.y, s.y, mulz(s.x, s.x)));
    float3 ws = float3(mulz(w, s.x), mulz(w, s.y), mulz(w, s.z));
    float rs = rsqrt(len2), len = sqrt(len2);
    if (first) {
        a.n = float3(mulz(ws.x, rs), mulz(ws.y, rs), mulz(ws.z, rs));
        a.len = mulz(len, w);
        a.weight = w;
    } else {
        a.n = float3(fma(ws.x, rs, a.n.x), fma(ws.y, rs, a.n.y), fma(ws.z, rs, a.n.z));
        a.len = fma(len, w, a.len);
        a.weight = w + a.weight;
    }
    a.lo = minz(a.lo, len);
    a.hi = maxz(a.hi, len);
}

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float4 store[64];        // per thread: bent vector (xyz), view z (w)
    threadgroup atomic_uint blend[2];    // per 4x8 threads: sum of weights << 16 | sum of values

    const uint table_a = _ab.ud[4], table_b = _ab.ud[5];
    Words cam = words(_BUF((table_b + 32u) >> 5u));
    Words cb = words(_BUF((table_b + 288u) >> 5u));
    _T2fs depth_full = _TEX(_T2fs, (table_a + 3008u) >> 5u);
    _T2fw out_bent = _TEX(_T2fw, (table_b + 224u) >> 5u);

    const uint gx = (_gid.x << 3u) + _lid.x, gy = (_gid.y << 3u) + _lid.y;
    const uint px = (gy & 1u) | (gx << 1u);   // this thread's pixel of the pair; px ^ 1 is the other
    const uint slot = (_lid.x << 3u) + _lid.y;
    const uint blend_slot = _lid.x >> 2u;
    const bool lead = (((gx << 1u) | gy) & 7u) == 0u;
    const float fx = float(px), fy = float(gy);

    const float2 size = float2(ldf(cb, 16u), ldf(cb, 20u));
    const float2 inv_size = float2(ldf(cb, 24u), ldf(cb, 28u));
    const float z_scale = ldf(cam, 8u);
    const float z_bias = ldf(cam, 12u) + 1.0f;
    const float2 depth_scale = float2(ldf(cam, 68u), ldf(cam, 72u));
    const float ty = inv_size.y * fy;

    const uint2 dpix = uint2(uint(depth_scale.x * (inv_size.x * fx)), uint(depth_scale.y * ty));
    const float depth_abs = fabs(depth_full.read(dpix, 0u).x);
    const float z = mulz(z_scale, 1.0f / (z_bias - depth_abs));

    // Sky, or a tile the mask rules out: nothing traced, nothing blended.
    bool skip = true;
    if (depth_abs != 0.0f) {
        Words frame = words(_BUF((table_a + 3936u) >> 5u));
        if (ldu(frame, 2520u) == 0u || ldu(frame, 2524u) == 0u)
            skip = false;
        else
            skip = as_type<uint>(_TEX(_T2fs, (table_a + 1792u) >> 5u).read(dpix >> 4u, 0u).x) != 0u;
    }

    float3 bent = float3(0.0f);
    if (!skip) {
        Words mats = words(_BUF((table_b + 256u) >> 5u));
        const float4 gn = _TEX(_T2fs, (table_b + 96u) >> 5u).read(uint2(px, gy), 0u);
        const uint noise_at = (px & 127u) | ((gy << 7u) & 16256u) | ((ldu(cb, 40u) << 14u) & 114688u);
        const uint noise = as_type<uint>(_TEX(_Tbfr, (table_a + 1536u) >> 5u).read(noise_at).x);

        // The normal: two 12-bit octahedral coordinates in three bytes, a flag in the fourth's top bit.
        const uint b0 = uint(MUL(255.0f, gn.x)), b1 = uint(MUL(255.0f, gn.y));
        const uint b2 = uint(MUL(255.0f, gn.z)), b3 = uint(MUL(255.0f, gn.w));
        const uint packed = (b2 << 16u) | (b1 << 8u) | b0;
        const float ox = fma(0.0004884005f, float(packed & 4095u), -1.0f);
        const float oy = fma(0.0004884005f, float((packed >> 12u) & 4095u), -1.0f);
        const float oz = (1.0f - fabs(ox)) - fabs(oy);
        const float fold = sat(-oz);
        const float nx = ((0.0f <= ox) ? -fold : fold) + ox;
        const float ny = ((0.0f <= oy) ? -fold : fold) + oy;
        const float nrs = rsqrt(fma(oz, oz, fma(nx, nx, MUL(ny, ny))));
        const float3 wn = float3(MUL(nx, nrs), MUL(ny, nrs), MUL(nrs, oz));
        const float3 r8 = ld3(mats, 128u), r9 = ld3(mats, 144u), r10 = ld3(mats, 160u);
        float3 n;   // in view space, in the order the slices use it
        n.x = fma(r8.z, wn.z, fma(r8.y, wn.y, MUL(r8.x, wn.x)));
        n.y = fma(r9.z, wn.z, fma(r9.y, wn.y, MUL(r9.x, wn.x)));
        n.z = fma(r10.z, wn.z, fma(r10.y, wn.y, MUL(r10.x, wn.x)));

        // Search radius in pixels: wider for flagged surfaces, and fading with distance (tanh squared).
        const float reach = fmin(10.0f, MUL(0.02f, z));
        const float e_up = exp2(1.442695f * reach), e_down = exp2(fma(-1.442695f, reach, 0.0f));
        const float fade_t = sat((e_up - e_down) * (1.0f / (e_up + e_down)));
        const float fade = MUL(fade_t, fade_t);
        const float r_scale = ldf(cb, 196u);
        const float r_kind = ((b3 >> 7u) & 1u) != 0u ? ldf(cb, 204u) : ldf(cb, 200u);
        const float r_near = med3(MUL(r_scale, r_kind), 1.0f, ldf(cb, 208u));
        const float radius = fma(fade, fma(r_scale, r_kind, -r_near), r_near);

        View v;
        v.depth = _TEX(_T2fs, (table_b + 160u) >> 5u);
        v.smp = _ab.ss[0].s;
        v.inv_size = inv_size;
        v.ndc_bias = float2(1.0f / ldf(mats, 64u), 1.0f / ldf(mats, 84u));
        v.ndc_scale = v.ndc_bias + v.ndc_bias;
        v.z_scale = z_scale;
        v.z_bias = z_bias;
        const float2 centre = float2(0.5f + fx, 0.5f + fy);
        const float ndc_y = fma(v.ndc_scale.y, MUL(inv_size.y, centre.y), -v.ndc_bias.y);
        const float ndc_x = fma(MUL(inv_size.x, centre.x), v.ndc_scale.x, -v.ndc_bias.x);
        // Zero wins kept: a zero projection scale (a constants view that is absent or too short reads
        // zero) makes the ndc terms infinite while z is zero.
        v.P = float3(mulz(ndc_x, z), mulz(ndc_y, z), z);
        const float inv_len = rsqrt(fma(-z, -z, fma(v.P.y, v.P.y, MUL(v.P.x, v.P.x))));
        // Zero wins kept: with a zero depth scale the position is the zero vector and inv_len infinite
        // (made-up seed 65536; the console's V is then zero, not NaN).
        v.V = float3(mulz(inv_len, -v.P.x), mulz(inv_len, -v.P.y), mulz(-z, inv_len));
        v.falloff = MUL(ldf(cb, 252u), 1.0f / z);

        // Per-pixel noise: a rotation (low byte) and a step jitter (next byte).
        const float jitter = 0.5f + float((noise >> 8u) & 255u);
        const float spin = 0.5f + float(noise & 255u);
        const float j0 = fract1(MUL(0.00390625f, jitter)) * 0.5f;
        const float j1 = fract1(fma(0.00390625f, jitter, 1.0f)) * 0.5f;
        const float j2 = (fract1(fma(0.00390625f, jitter, 2.0f)) + 1.0f) * 0.5f;
        const float j3 = (fract1(fma(0.00390625f, jitter, 3.0f)) + 1.0f) * 0.5f;
        const float fa = turn_frac(fma(0.0009765625f, spin, -trunc(MUL(0.0009765625f, spin))));
        const float fb = turn_frac(turns(fma(0.0061359233f, spin, 1.5707964f)));
        const float sin_a = sin_frac(fa), cos_a = cos_frac(fa);
        const float sin_b = sin_frac(fb), cos_b = cos_frac(fb);
        const float step_a0 = fma(MUL(j0, j0), radius, 1.3f), step_a1 = fma(MUL(j2, j2), radius, 1.3f);
        const float step_b0 = fma(MUL(j1, j1), radius, 1.3f), step_b1 = fma(MUL(j3, j3), radius, 1.3f);

        const Slice sb = trace_slice(v, n, cos_b, sin_b, centre,
            float2(rint(MUL(step_b0, cos_b)), rint(MUL(step_b0, sin_b))),
            float2(rint(MUL(step_b1, cos_b)), rint(MUL(step_b1, sin_b))));
        const Slice sa = trace_slice(v, n, cos_a, sin_a, centre,
            float2(rint(MUL(step_a0, cos_a)), rint(MUL(step_a0, sin_a))),
            float2(rint(MUL(step_a1, cos_a)), rint(MUL(step_a1, sin_a))));

        // A frame about the view vector. Zero wins kept: on the optical axis the screen part of
        // V is zero and its rsqrt infinite.
        const float3 V = v.V;
        const float l2 = fma(V.y, V.y, MUL(V.x, V.x));
        const float rl = rsqrt(l2), l = sqrt(l2);
        const float ty_ = mulz(V.y, rl), tx_ = mulz(-V.x, rl);
        const float up1 = V.z + 1.0f;
        const bool off_axis = -1.0f < V.z;
        const float m_xy = off_axis ? MUL(MUL(ty_, up1), tx_) : 0.0f;
        const float m_yy = off_axis ? fma(MUL(ty_, ty_), up1, -V.z) : 1.0f;
        const float m_xx = off_axis ? fma(MUL(tx_, tx_), up1, -V.z) : 1.0f;
        const float lx = MUL(l, tx_), ly = MUL(ty_, l);
        const float lx0 = off_axis ? lx : 0.0f, lx1 = off_axis ? lx : -0.0f;
        const float ly0 = off_axis ? ly : 0.0f, ly1 = off_axis ? ly : -0.0f;
        const float m_zz = fmin(-V.z, 1.0f);

        const float ac_ = MUL(sa.b, cos_a), as_ = MUL(sa.b, sin_a);
        const float bc_ = MUL(sb.b, cos_b), bs_ = MUL(sb.b, sin_b);
        const float ax = fma(sa.tz, lx0, fma(as_, m_xy, MUL(ac_, m_yy)));
        const float bx = fma(sb.tz, lx0, fma(bs_, m_xy, MUL(bc_, m_yy)));
        const float ay = fma(sa.tz, -ly1, fma(as_, m_xx, MUL(ac_, m_xy)));
        const float by = fma(sb.tz, -ly1, fma(bs_, m_xx, MUL(bc_, m_xy)));
        const float az = fma(sa.tz, m_zz, fma(as_, ly0, MUL(ac_, -lx1)));
        const float bz = fma(sb.tz, m_zz, fma(bs_, ly0, MUL(bc_, -lx1)));
        const float X = fma(bx, sb.weight, MUL(ax, sa.weight));
        const float Y = fma(ay, sa.weight, MUL(by, sb.weight));
        const float Z = fma(az, sa.weight, MUL(bz, sb.weight));
        const float ao = fmax(0.01f, MUL(0.125f, fma(sb.vis, sb.weight, MUL(sa.vis, sa.weight))));

        // To world space, length = visibility. Zero wins kept at the normalisation.
        const float3 m0 = ld3(mats, 0u), m1 = ld3(mats, 16u), m2 = ld3(mats, 32u);
        const float w0 = fma(-m0.z, Z, fma(m0.x, X, -MUL(m0.y, Y)));
        const float w1 = fma(-m1.z, Z, fma(m1.x, X, -MUL(m1.y, Y)));
        const float w2 = fma(-m2.z, Z, fma(m2.x, X, -MUL(m2.y, Y)));
        const float wrs = rsqrt(fma(w2, w2, fma(w0, w0, MUL(w1, w1))));
        bent = float3(mulz(MUL(w0, ao), wrs), mulz(MUL(w1, ao), wrs), mulz(MUL(w2, ao), wrs));
    }

    store[slot] = float4(bent, z);
    if (lead) atomic_store_explicit(&blend[blend_slot], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The pair's other pixel: the depth-weighted mean of this pixel and its three neighbours in
    // the thread group (clamped at the group's edge).
    Fill fill;
    fill.n = float3(0.0f);
    fill.weight = 0.0f;
    fill.len = 0.0f;
    fill.lo = fill.hi = sqrt(fma(bent.z, bent.z, fma(bent.y, bent.y, mulz(bent.x, bent.x))));
    if (!skip) {
        const uint2 opix = uint2(uint(depth_scale.x * (inv_size.x * float(px ^ 1u))), uint(depth_scale.y * ty));
        const float z_other = mulz(z_scale, 1.0f / (z_bias - fabs(depth_full.read(opix, 0u).x)));
        const float max_z = ldf(cam, 56u);
        const int lx = int(_lid.x), ly = int(_lid.y);
        const int side = (gy & 1u) != 0u ? -1 : 1;
        fill_from(store[slot], max_z, z_other, true, fill);
        fill_from(store[uint(clamp(lx + side, 0, 7) * 8 + ly)], max_z, z_other, false, fill);
        fill_from(store[uint(lx * 8 + clamp(ly + 1, 0, 7))], max_z, z_other, false, fill);
        fill_from(store[uint(lx * 8 + clamp(ly - 1, 0, 7))], max_z, z_other, false, fill);
    }
    float3 other = bent;
    if (0.0f < fill.weight) {
        const float r = 1.0f / fill.weight;
        const float my = mulz(fill.n.y, r), mx = mulz(fill.n.x, r), mz = mulz(fill.n.z, r);
        const float len = mulz(fill.len, r);
        const float rs = rsqrt(fma(mz, mz, fma(mx, mx, mulz(my, my))));
        other = float3(mulz(mulz(len, mx), rs), mulz(mulz(len, my), rs), mulz(mulz(len, mz), rs));
    }

    const float2 motion = _TEX(_T2fs, (table_a + 2080u) >> 5u).read(uint2(px, gy), 0u).xy;
    out_bent.write(float4(fma(bent.x, 0.5f, 0.5f), fma(bent.y, 0.5f, 0.5f), fma(bent.z, 0.5f, 0.5f), 0.0f), uint2(px, gy));
    out_bent.write(float4(fma(other.x, 0.5f, 0.5f), fma(other.y, 0.5f, 0.5f), fma(other.z, 0.5f, 0.5f), 0.0f), uint2(px ^ 1u, gy));

    // How far last frame's result can be trusted here: reprojected depths must agree, and the
    // surface's stored length class must lie outside the range of lengths just found.
    float trust = 1.0f;
    const float2 prev = float2((0.5f + fx) + motion.x, (0.5f + fy) + motion.y);
    const int2 ip = int2(int(prev.x), int(prev.y));
    if (ldu(cb, 32u) != 0u && (ip.x | ip.y) > -1 && !skip && size.x > float(ip.x) && size.y > float(ip.y)) {
        const float2 uv = float2(mulz(ldf(cam, 76u), prev.x), mulz(ldf(cam, 80u), prev.y));
        const float4 g = _TEX(_T2fs, (table_b + 64u) >> 5u).gather(_ab.ss[1].s, uv, int2(0), component::x);
        const float4 pz = fabs(g);
        const float4 e = fabs(pz - z);
        const float4 eb = fabs(ldf(cb, 268u) + (pz - z));
        const float e_max = maxz(maxz(maxz(e.x, e.y), e.z), e.w);
        const float eb_max = maxz(maxz(maxz(eb.x, eb.y), eb.z), eb.w);
        const float rz = 1.0f / fmax(1e-5f, z);
        if (0.125f > minz(mulz(e_max, rz), mulz(eb_max, rz))) {
            const float max_z = ldf(cam, 56u);
            if (max_z > pz.y && max_z > pz.x && max_z > pz.z && max_z > pz.w) {
                const uint id = as_type<uint>(_TEX(_T2fs, (table_b + 128u) >> 5u).read(uint2(ip), 0u).x);
                const float band = ldf(cb, 188u);
                float gain = 1.0f / (ldf(cb, 184u) - band);
                if ((as_type<uint>(gain) & 0x7fffffffu) == 0x7f800000u) gain = fabs(gain);
                const float cls = float((id >> 4u) & 3u);
                const float inside = med3(mulz(0.33333334f, cls), fill.lo, fill.hi);
                trust = sat(mulz(gain, fabs(fma(0.33333334f, cls, -inside)) - band));
            }
        }
    }

    // Mean of the trust over 4x8 threads (8x8 pixels), written by the block's first thread.
    if (!skip)
        atomic_fetch_add_explicit(&blend[blend_slot], 0x00ff0000u | uint(mulz(255.0f, trust)), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lead) return;

    float mean = 1.0f;
    if (!skip) {
        const uint sum = atomic_load_explicit(&blend[blend_slot], memory_order_relaxed);
        const float weight = mulz(0.003921569f, float(sum >> 16u));
        if (0.0f < weight) mean = mulz(mulz(0.003921569f, float(sum & 0xffffu)), 1.0f / weight);
    }
    _TEX(_T2fw, (table_b + 192u) >> 5u).write(float4(sat(mean), z, 0.0f, 0.0f), uint2((gx >> 2u) & 536870911u, gy >> 3u));
}
