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

struct _AB {
    uint ud[8];
    device uchar *sv255;
    constant _Smp *ss;
};

struct BufView {
    device const uint *p;
    uint words;
};

static inline BufView buf_view(constant uchar *_rh, uint slot) {
    constant _Buf *b = _BUF(slot);
    return { reinterpret_cast<device const uint *>(b->p), uint(b->meta) >> 2u };
}

static inline uint ld1(BufView b, uint byte_off) {
    uint i = byte_off >> 2u;
    device const uint *q = (i < b.words) ? (b.p + i) : reinterpret_cast<device const uint *>(0ul);
    return *q;
}

static inline float ld1f(BufView b, uint byte_off) {
    return as_type<float>(ld1(b, byte_off));
}

static inline uint2 ld2(BufView b, uint byte_off) {
    uint i = byte_off >> 2u;
    return uint2(
        *((i < b.words) ? (b.p + i) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 1u < b.words) ? (b.p + i + 1u) : reinterpret_cast<device const uint *>(0ul)));
}

static inline uint3 ld3(BufView b, uint byte_off) {
    uint i = byte_off >> 2u;
    return uint3(
        *((i < b.words) ? (b.p + i) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 1u < b.words) ? (b.p + i + 1u) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 2u < b.words) ? (b.p + i + 2u) : reinterpret_cast<device const uint *>(0ul)));
}

static inline float3 ld3f(BufView b, uint byte_off) {
    return as_type<float3>(ld3(b, byte_off));
}

static inline uint4 ld4(BufView b, uint byte_off) {
    uint i = byte_off >> 2u;
    return uint4(
        *((i < b.words) ? (b.p + i) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 1u < b.words) ? (b.p + i + 1u) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 2u < b.words) ? (b.p + i + 2u) : reinterpret_cast<device const uint *>(0ul)),
        *((i + 3u < b.words) ? (b.p + i + 3u) : reinterpret_cast<device const uint *>(0ul)));
}

static inline float4 ld4f(BufView b, uint byte_off) {
    return as_type<float4>(ld4(b, byte_off));
}

static inline float mulz(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static inline float sat(float x) {
    return fmin(fmax(x, 0.0f), 1.0f);
}

static inline float zmax(float a, float b) {
    uint ab = as_type<uint>(a);
    uint bb = as_type<uint>(b);
    return (((ab | bb) & 0x7fffffffu) == 0u) ? as_type<float>(ab & bb) : fmax(a, b);
}

static inline float zmin(float a, float b) {
    uint ab = as_type<uint>(a);
    uint bb = as_type<uint>(b);
    return (((ab | bb) & 0x7fffffffu) == 0u) ? as_type<float>(ab | bb) : fmin(a, b);
}

static inline float med3(float a, float b, float c) {
    float lo = fmin(a, b);
    float hi = fmax(a, b);
    bool any_nan = isnan(a) || isnan(b) || isnan(c);
    return any_nan ? fmin(lo, c) : fmax(lo, fmin(hi, c));
}

static inline float fract_clamp(float x) {
    float f = fract(x);
    return (f >= 1.0f) ? 0.99999994f : f;
}

static inline float ign_noise(float x, float y, uint frame_idx) {
    float off = 5.588238f * float(frame_idx & 63u);
    float a = fract_clamp(fma(0.06711056f, off + x, mulz(0.00583715f, off + y)));
    return fract_clamp(52.982918f * a);
}

static inline float clip_plane_t(float d0, float d1) {
    if (!(0.0f > d0)) return 0.0f;
    return sat(mulz(-0.0f - d0, 1.0f / (d1 - d0)));
}

static inline float3 unpack_oct_normal(float ox, float oy) {
    float nz = (1.0f - fabs(ox)) - fabs(oy);
    float t = sat(-nz);
    float nx = ox + ((0.0f <= ox) ? -t : t);
    float ny = oy + ((0.0f <= oy) ? -t : t);
    float rlen = rsqrt(fma(nz, nz, fma(nx, nx, ny * ny)));
    return float3(mulz(nx, rlen), mulz(ny, rlen), mulz(nz, rlen));
}

static inline float srgb_to_linear_ch(float c) {
    float lin_lo = mulz(0.07739938f, c);
    float lg = log2(0.9478673f * (c + 0.055f));
    float lin_hi = exp2(2.4f * lg);
    return (0.04045f >= c) ? lin_lo : lin_hi;
}

static inline float linear_to_srgb_ch(float c) {
    float s_lo = mulz(12.92f, c);
    float lg = log2(c);
    float s_hi = fma(1.055f, exp2(0.41666666f * lg), -0.055f);
    return (0.0031308f >= c) ? s_lo : s_hi;
}

static inline float3 unpack_strand_pos(uint3 raw, float3 box_min, float3 box_ext) {
    float x = float(raw.x & 0xffffu) * 1.5259022e-5f;
    float y = float(raw.y & 0xffffu) * 1.5259022e-5f;
    float z = float(raw.z & 0xffffu) * 1.5259022e-5f;
    return float3(
        fma(x, box_ext.x, box_min.x),
        fma(y, box_ext.y, box_min.y),
        fma(z, box_ext.z, box_min.z));
}

static inline float3 unpack_strand_prev_pos(uint3 raw, float3 cur_pos) {
    float dx = float(as_type<half>(ushort(raw.x >> 16u)));
    float dy = float(as_type<half>(ushort(raw.y >> 16u)));
    float dz = float(as_type<half>(ushort(raw.z >> 16u)));
    return float3(
        fma(cur_pos.x, 1.0f, -0.0f - dx),
        fma(cur_pos.y, 1.0f, -0.0f - dy),
        fma(cur_pos.z, 1.0f, -0.0f - dz));
}

static inline float3 strand_tangent_local(uint3 p_prev, uint3 p_next, float3 box_min, float3 box_ext) {
    float3 bmin_neg = float3(0.0f - box_min.x, 0.0f - box_min.y, 0.0f - box_min.z);
    float px = float(p_prev.x & 0xffffu) * 1.5259022e-5f;
    float py = float(p_prev.y & 0xffffu) * 1.5259022e-5f;
    float pz = float(p_prev.z & 0xffffu) * 1.5259022e-5f;
    float nx = float(p_next.x & 0xffffu) * 1.5259022e-5f;
    float ny = float(p_next.y & 0xffffu) * 1.5259022e-5f;
    float nz = float(p_next.z & 0xffffu) * 1.5259022e-5f;
    float dx = fma(box_ext.x, nx, box_min.x + fma(-0.0f - px, box_ext.x, bmin_neg.x));
    float dy = fma(box_ext.y, ny, box_min.y + fma(-0.0f - py, box_ext.y, bmin_neg.y));
    float dz = fma(box_ext.z, nz, box_min.z + fma(-0.0f - pz, box_ext.z, bmin_neg.z));
    float rlen = rsqrt(fmax(1.1920929e-7f, fma(dz, dz, fma(dx, dx, dy * dy))));
    return float3(mulz(rlen, dx), mulz(rlen, dy), mulz(rlen, dz));
}

static inline float3 unpack_half3(uint2 raw) {
    return float3(
        float(as_type<half>(ushort(raw.x & 0xffffu))),
        float(as_type<half>(ushort(raw.x >> 16u))),
        float(as_type<half>(ushort(raw.y & 0xffffu))));
}

struct HairOut {
    uint meta; // bit 31: valid, bits 0..15: mat_id, bits 16..20: shading_model, bit 21: flags_bit11
    float3 tangent;
    float3 scatter_raw;
    float3 albedo;
    float2 vel;
    float scatter_param;
    float ao_val;
    float spec_val;
    float alpha;
    float wet_sat;
    float smoothness;
};

[[kernel, max_total_threads_per_threadgroup(32)]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _flat [[thread_index_in_threadgroup]],
    uint _lane [[thread_index_in_simdgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    uint ud4 = _ab.ud[4];
    uint ud5 = _ab.ud[5];

    BufView b_tiles = buf_view(_rh, (ud5 + 32u) >> 5u);
    if (_gid.x >= ld1(b_tiles, 28u)) {
        return;
    }

    uint4 cfg = ld4(buf_view(_rh, (ud5 + 448u) >> 5u), 0u);
    uint width = cfg.x;
    uint height = cfg.y;
    uint tile_packed = ld1(b_tiles, (_gid.x + cfg.z * 7u + 8u) << 2u);
    uint px = (tile_packed & 0xffffu) + (_flat & 3u);
    uint py = (tile_packed >> 16u) + ((_flat >> 2u) & 7u);
    if (width <= px || height <= py) {
        return;
    }

    uint2 pix = uint2(px, py);
    float4 vis_f = _TEX(_T2fs, (ud5 + 96u) >> 5u).read(pix, 0u);
    uint vis0 = as_type<uint>(vis_f.x);
    uint vis1 = as_type<uint>(vis_f.y);
    if ((vis0 | vis1) == 0u) {
        return;
    }

    float vis_depth = sat(float(vis1 >> 8u) * 5.960465e-8f) + 2.9802326e-8f;
    float cur_depth = _TEX(_T2fs, (ud5 + 64u) >> 5u).read(pix, 0u).x;
    if (!(vis_depth >= cur_depth)) {
        return;
    }

    uint lod_raw = (vis0 >> 1u) & 7u;
    bool has_lod = (lod_raw != 0u);
    uint lod_idx = has_lod ? (lod_raw - 1u) : 0u;
    uint inst_key = (((vis0 >> 27u) | (vis1 << 5u)) & 8191u) + 1u;
    uint prim = (vis0 >> 4u) & 8388607u;

    float f_width = float(width);
    float f_height = float(height);
    float inv_h = 1.0f / f_height;
    float radius_scale = (inv_h == 0.0f) ? 0.0f : (2.8235295f * inv_h);
    uint frame_num = ld1(buf_view(_rh, (ud4 + 416u) >> 5u), 1520u);

    HairOut out;
    out.meta = 0u;

    for (uint iter = 0u; iter < 32u; ++iter) {
        uint cur_key = simd_broadcast_first(inst_key);
        if (cur_key == inst_key) {
            uint inst_off = (cur_key - 1u) * 336u;
            BufView b_inst = buf_view(_rh, (ud4 + 672u) >> 5u);
            BufView b_mesh = buf_view(_rh, (ud4 + 576u) >> 5u);

            uint mesh_off = ld1(b_inst, inst_off + 88u) * 176u;
            uint mesh_id = ld1(b_mesh, mesh_off);

            uint pack84 = ld1(b_inst, inst_off + 84u);
            uint pts_count = has_lod ? (pack84 >> 24u) : ((pack84 >> 16u) & 255u);
            uint2 inst_counts = ld2(b_inst, inst_off + 256u);
            uint total_strands = ld1(b_inst, inst_off + 268u) + inst_counts.y;

            uint segs_per_strand = pts_count - 1u;
            float f_segs = float(segs_per_strand);
            float fprim = float(prim);
            float q0 = trunc(mulz(fprim, 1.0f / f_segs));
            float rem = f_segs * (-0.0f - q0) + fprim;
            uint strand_idx_full = uint(q0) + uint(fabs(rem) >= f_segs);
            uint strand_idx = strand_idx_full & 8388607u;

            if (total_strands > strand_idx) {
                uint seg_idx = (prim - strand_idx_full * segs_per_strand) & 8388607u;
                uint strand_off16 = strand_idx << 4u;

                uint base_off;
                if (has_lod) {
                    uint2 lod_info = ld2(b_inst, inst_off + 124u);
                    base_off = lod_info.x + lod_info.y * lod_idx + strand_off16 * pts_count;
                } else {
                    base_off = ld1(b_inst, inst_off + 108u) + strand_off16 * pts_count;
                }

                uint last_pt_u = pts_count - 1u;
                int max_pt = max(0, int(last_pt_u));
                uint i0 = uint(min(int(seg_idx), max_pt));
                uint i0_prev = uint(max(0, int(i0 - 1u)));
                uint i1 = uint(min(int(i0 + 1u), max_pt));
                uint i1_next = uint(min(int(i1 + 1u), max_pt));

                uint4 box_raw = ld4(b_inst, inst_off + 92u);
                float3 box_min = float3(
                    float(as_type<half>(ushort(box_raw.y & 0xffffu))),
                    float(as_type<half>(ushort(box_raw.z & 0xffffu))),
                    float(as_type<half>(ushort(box_raw.w & 0xffffu))));
                float3 box_ext = float3(
                    float(as_type<half>(ushort(box_raw.y >> 16u))),
                    float(as_type<half>(ushort(box_raw.z >> 16u))),
                    float(as_type<half>(ushort(box_raw.w >> 16u))));

                BufView b_pts = buf_view(_rh, (ud4 + 480u) >> 5u);
                uint4 cp0 = ld4(b_pts, base_off + (i0 << 4u));
                uint4 cp1 = (i1 == i0) ? cp0 : ld4(b_pts, base_off + (i1 << 4u));
                uint3 cp0_prev = (i0_prev == i0) ? cp0.xyz : ld3(b_pts, base_off + (i0_prev << 4u));
                uint3 cp1_prev = (i1 == i0) ? cp0_prev : cp0.xyz;
                uint3 cp1_next = (i1_next == i1) ? cp1.xyz : ld3(b_pts, base_off + (i1_next << 4u));

                uint lut_band = (ld1(b_pts, base_off + 12u) << 4u) & 48u;
                float arc0 = (i0 != 0u) ? float(as_type<half>(ushort(cp0.w & 0xffffu))) : 0.0f;
                float arc1 = (i1 != 0u) ? float(as_type<half>(ushort(cp1.w & 0xffffu))) : 0.0f;
                float total_arc = (last_pt_u != 0u)
                    ? float(as_type<half>(ushort(ld1(b_pts, base_off + 12u + (last_pt_u << 4u)) & 0xffffu)))
                    : 0.0f;

                float3 p0_loc = unpack_strand_pos(cp0.xyz, box_min, box_ext);
                float3 p1_loc = unpack_strand_pos(cp1.xyz, box_min, box_ext);
                float3 t0_loc = strand_tangent_local(cp0_prev, cp1.xyz, box_min, box_ext);
                float3 t1_loc = strand_tangent_local(cp1_prev, cp1_next, box_min, box_ext);

                // Phase 1: Previous-frame clip coords
                BufView b_cam = buf_view(_rh, (ud5 + 416u) >> 5u);
                float3 pc0_a, pc1_a, pvp3_xyw;
                {
                    float3 p0_prev_loc = unpack_strand_prev_pos(cp0.xyz, p0_loc);
                    float3 p1_prev_loc = unpack_strand_prev_pos(cp1.xyz, p1_loc);
                    float4 pw0 = ld4f(b_mesh, mesh_off + 96u);
                    float4 pw1 = ld4f(b_mesh, mesh_off + 112u);
                    float4 pw2 = ld4f(b_mesh, mesh_off + 128u);
                    float3 p0_pw = float3(
                        fma(pw0.x, p0_prev_loc.x, fma(pw0.y, p0_prev_loc.y, fma(pw0.z, p0_prev_loc.z, pw0.w))),
                        fma(pw1.x, p0_prev_loc.x, fma(pw1.y, p0_prev_loc.y, fma(pw1.z, p0_prev_loc.z, pw1.w))),
                        fma(pw2.x, p0_prev_loc.x, fma(pw2.y, p0_prev_loc.y, fma(pw2.z, p0_prev_loc.z, pw2.w))));
                    float3 p1_pw = float3(
                        fma(pw0.x, p1_prev_loc.x, fma(pw0.y, p1_prev_loc.y, fma(pw0.z, p1_prev_loc.z, pw0.w))),
                        fma(pw1.x, p1_prev_loc.x, fma(pw1.y, p1_prev_loc.y, fma(pw1.z, p1_prev_loc.z, pw1.w))),
                        fma(pw2.x, p1_prev_loc.x, fma(pw2.y, p1_prev_loc.y, fma(pw2.z, p1_prev_loc.z, pw2.w))));
                    float4 pvp0 = ld4f(b_cam, 26u * 16u);
                    float4 pvp1 = ld4f(b_cam, 27u * 16u);
                    float4 pvp2 = ld4f(b_cam, 28u * 16u);
                    float4 pvp3 = ld4f(b_cam, 29u * 16u);
                    pc0_a = float3(
                        fma(pvp2.x, p0_pw.z, fma(pvp1.x, p0_pw.y, mulz(pvp0.x, p0_pw.x))),
                        fma(pvp2.y, p0_pw.z, fma(pvp1.y, p0_pw.y, mulz(pvp0.y, p0_pw.x))),
                        fma(pvp2.w, p0_pw.z, fma(pvp1.w, p0_pw.y, mulz(pvp0.w, p0_pw.x))));
                    pc1_a = float3(
                        fma(pvp2.x, p1_pw.z, fma(pvp1.x, p1_pw.y, mulz(pvp0.x, p1_pw.x))),
                        fma(pvp2.y, p1_pw.z, fma(pvp1.y, p1_pw.y, mulz(pvp0.y, p1_pw.x))),
                        fma(pvp2.w, p1_pw.z, fma(pvp1.w, p1_pw.y, mulz(pvp0.w, p1_pw.x))));
                    pvp3_xyw = float3(pvp3.x, pvp3.y, pvp3.w);
                }

                // Phase 2: Current-frame World & ViewProj
                float3 p0_w, p1_w, t0_w, t1_w;
                float4 c0_a, c1_a, c0, c1;
                {
                    float4 w0 = ld4f(b_mesh, mesh_off + 48u);
                    float4 w1 = ld4f(b_mesh, mesh_off + 64u);
                    float4 w2 = ld4f(b_mesh, mesh_off + 80u);
                    p0_w = float3(
                        fma(w0.x, p0_loc.x, fma(w0.y, p0_loc.y, fma(w0.z, p0_loc.z, w0.w))),
                        fma(w1.x, p0_loc.x, fma(w1.y, p0_loc.y, fma(w1.z, p0_loc.z, w1.w))),
                        fma(w2.x, p0_loc.x, fma(w2.y, p0_loc.y, fma(w2.z, p0_loc.z, w2.w))));
                    p1_w = float3(
                        fma(w0.x, p1_loc.x, fma(w0.y, p1_loc.y, fma(w0.z, p1_loc.z, w0.w))),
                        fma(w1.x, p1_loc.x, fma(w1.y, p1_loc.y, fma(w1.z, p1_loc.z, w1.w))),
                        fma(w2.x, p1_loc.x, fma(w2.y, p1_loc.y, fma(w2.z, p1_loc.z, w2.w))));
                    t0_w = float3(
                        fma(w0.x, t0_loc.x, fma(w0.y, t0_loc.y, mulz(w0.z, t0_loc.z))),
                        fma(w1.x, t0_loc.x, fma(w1.y, t0_loc.y, mulz(w1.z, t0_loc.z))),
                        fma(w2.x, t0_loc.x, fma(w2.y, t0_loc.y, mulz(w2.z, t0_loc.z))));
                    t1_w = float3(
                        fma(w0.x, t1_loc.x, fma(w0.y, t1_loc.y, mulz(w0.z, t1_loc.z))),
                        fma(w1.x, t1_loc.x, fma(w1.y, t1_loc.y, mulz(w1.z, t1_loc.z))),
                        fma(w2.x, t1_loc.x, fma(w2.y, t1_loc.y, mulz(w2.z, t1_loc.z))));

                    float4 vp0 = ld4f(b_cam, 22u * 16u);
                    float4 vp1 = ld4f(b_cam, 23u * 16u);
                    float4 vp2 = ld4f(b_cam, 24u * 16u);
                    float4 vp3 = ld4f(b_cam, 25u * 16u);
                    c0_a = float4(
                        fma(vp2.x, p0_w.z, fma(vp1.x, p0_w.y, mulz(vp0.x, p0_w.x))),
                        fma(vp2.y, p0_w.z, fma(vp1.y, p0_w.y, mulz(vp0.y, p0_w.x))),
                        fma(vp2.z, p0_w.z, fma(vp1.z, p0_w.y, mulz(vp0.z, p0_w.x))),
                        fma(vp2.w, p0_w.z, fma(vp1.w, p0_w.y, mulz(vp0.w, p0_w.x))));
                    c1_a = float4(
                        fma(vp2.x, p1_w.z, fma(vp1.x, p1_w.y, mulz(vp0.x, p1_w.x))),
                        fma(vp2.y, p1_w.z, fma(vp1.y, p1_w.y, mulz(vp0.y, p1_w.x))),
                        fma(vp2.z, p1_w.z, fma(vp1.z, p1_w.y, mulz(vp0.z, p1_w.x))),
                        fma(vp2.w, p1_w.z, fma(vp1.w, p1_w.y, mulz(vp0.w, p1_w.x))));
                    c0 = vp3 + c0_a;
                    c1 = vp3 + c1_a;
                }

                // Frustum clip
                float s0 = fmax(clip_plane_t(c0.w + c0.x, c1.w + c1.x), clip_plane_t(c0.w - c0.x, c1.w - c1.x));
                float e0 = fmax(clip_plane_t(c1.w + c1.x, c0.w + c0.x), clip_plane_t(c1.w - c1.x, c0.w - c0.x));
                s0 = fmax(fmax(s0, clip_plane_t(c0.w - c0.y, c1.w - c1.y)), clip_plane_t(c0.w + c0.y, c1.w + c1.y));
                e0 = fmax(fmax(e0, clip_plane_t(c1.w - c1.y, c0.w - c0.y)), clip_plane_t(c1.w + c1.y, c0.w + c0.y));

                float dc_z = c1_a.z - c0_a.z;
                float t_z0 = (0.0f > c0.z) ? sat(mulz(-0.0f - c0.z, 1.0f / dc_z)) : 0.0f;
                float t_z1 = (0.0f > c1.z) ? sat(mulz(-0.0f - c1.z, 1.0f / (c0_a.z - c1_a.z))) : 0.0f;
                s0 = fmax(fmax(s0, t_z0), clip_plane_t(c0.w - c0.z, c1.w - c1.z));
                e0 = fmax(fmax(e0, t_z1), clip_plane_t(c1.w - c1.z, c0.w - c0.z));

                float t1_clip = 1.0f - e0;
                float dc_x = c1_a.x - c0_a.x;
                float dc_y = c1_a.y - c0_a.y;
                float dc_w = c1_a.w - c0_a.w;

                float4 cc0 = float4(fma(s0, dc_x, c0.x), fma(s0, dc_y, c0.y), fma(s0, dc_z, c0.z), fma(s0, dc_w, c0.w));
                float4 cc1 = float4(fma(t1_clip, dc_x, c0.x), fma(t1_clip, dc_y, c0.y), fma(t1_clip, dc_z, c0.z), fma(t1_clip, dc_w, c0.w));

                float inv_w0 = 1.0f / cc0.w;
                float inv_w1 = 1.0f / cc1.w;
                float inv_z0 = 1.0f / mulz(cc0.z, inv_w0);
                float inv_z1 = 1.0f / mulz(cc1.z, inv_w1);
                float half_iw0 = (inv_w0 == 0.0f) ? 0.0f : (0.5f * inv_w0);
                float half_iw1 = (inv_w1 == 0.0f) ? 0.0f : (0.5f * inv_w1);

                float u0 = sat(fma(half_iw0, cc0.x, 0.5f));
                float v0_raw = fma(half_iw0, cc0.y, 0.5f);
                float v0_s = sat(v0_raw);
                float v0_inv = sat(1.0f - v0_raw);
                float u1 = sat(fma(half_iw1, cc1.x, 0.5f));
                float v1_s = sat(fma(half_iw1, cc1.y, 0.5f));

                float dx_px = mulz(f_width, u1 - u0);
                float dy_px = mulz(f_height, v0_s - v1_s);
                float px_rel_x = fma(f_width, -0.0f - u0, float(px) + 0.5f);
                float px_rel_y = fma(f_height, -0.0f - v0_inv, float(py) + 0.5f);
                float s_seg = sat(mulz(fma(px_rel_x, dx_px, mulz(px_rel_y, dy_px)), 1.0f / fma(dx_px, dx_px, dy_px * dy_px)));

                float z_interp = 1.0f / fma(inv_z1 - inv_z0, s_seg, inv_z0);

                // Screen pos & motion vector
                float inv_cw = 1.0f / fma(s_seg, dc_w, c0.w);
                float ndc_cur_x = mulz(fma(s_seg, dc_x, c0.x), inv_cw);
                float ndc_cur_y = mulz(fma(s_seg, dc_y, c0.y), inv_cw);
                float scr_x = mulz(f_width, fma(ndc_cur_x, 0.5f, 0.5f));
                float scr_y = mulz(f_height, fma(ndc_cur_y, -0.5f, 0.5f));

                float inv_pcw = 1.0f / fma(s_seg, pc1_a.z - pc0_a.z, pvp3_xyw.z + pc0_a.z);
                float prev_clip_x = fma(s_seg, pc1_a.x - pc0_a.x, pvp3_xyw.x + pc0_a.x);
                float prev_clip_y = fma(s_seg, pc1_a.y - pc0_a.y, pvp3_xyw.y + pc0_a.y);
                float vel_x_raw = mulz(f_width, fma(prev_clip_x, inv_pcw, -0.0f - ndc_cur_x) * 0.5f);
                float vel_y_raw = mulz(f_height, fma(-0.0f - prev_clip_y, inv_pcw, ndc_cur_y) * 0.5f);
                float vel_x = isfinite(vel_x_raw) ? vel_x_raw : 0.0f;
                float vel_y = isfinite(vel_y_raw) ? vel_y_raw : 0.0f;

                // Perspective-correct interpolation
                float iz0_tx = mulz(inv_z0, t0_w.x);
                float iz0_ty = mulz(inv_z0, t0_w.y);
                float iz0_tz = mulz(inv_z0, t0_w.z);
                float3 tang_interp = float3(
                    mulz(fma(fma(inv_z1, t1_w.x, -0.0f - iz0_tx), s_seg, iz0_tx), z_interp),
                    mulz(fma(fma(inv_z1, t1_w.y, -0.0f - iz0_ty), s_seg, iz0_ty), z_interp),
                    mulz(fma(fma(inv_z1, t1_w.z, -0.0f - iz0_tz), s_seg, iz0_tz), z_interp));

                float iz0_px = mulz(inv_z0, p0_loc.x);
                float iz0_py = mulz(inv_z0, p0_loc.y);
                float iz0_pz = mulz(inv_z0, p0_loc.z);
                float3 pos_loc_i = float3(
                    mulz(fma(fma(inv_z1, p1_loc.x, -0.0f - iz0_px), s_seg, iz0_px), z_interp),
                    mulz(fma(fma(inv_z1, p1_loc.y, -0.0f - iz0_py), s_seg, iz0_py), z_interp),
                    mulz(fma(fma(inv_z1, p1_loc.z, -0.0f - iz0_pz), s_seg, iz0_pz), z_interp));

                float iz0_arc = mulz(inv_z0, arc0);
                float arc_i = mulz(fma(fma(inv_z1, arc1, -0.0f - iz0_arc), s_seg, iz0_arc), z_interp);

                uint3 inst_sh = ld3(b_inst, inst_off + 132u);
                uint inst_flags = ld1(b_inst, inst_off + 80u);
                uint3 root_data = ld3(b_pts, inst_counts.x + strand_idx * 12u);

                float alpha_val = 1.0f / (1.0f + float((inst_sh.z >> 8u) & 255u) * radius_scale);

                float arc_u_raw = sat(mulz(arc_i, 1.0f / total_arc));
                float arc_scale = ((inst_flags & 1u) != 0u)
                    ? (1.0f / fmax(0.0001f, total_arc))
                    : float(as_type<half>(ushort(box_raw.x >> 16u)));
                float lut_u = sat(mulz(arc_scale, arc_i));

                uint lut_i = min(uint(lut_u * 15.0f), 14u);
                float lut_t = sat(fma(15.0f, lut_u, -0.0f - float(lut_i & 255u)));
                uint lut_x0 = lut_i | lut_band;
                uint lut_x1 = (1u | lut_band) + lut_i;

                uint lut_row0 = (inst_sh.x >> 16u) & 255u;
                uint lut_row1 = inst_sh.x >> 24u;
                float4 lut0_a = _TEX(_T2fs, (ud4 + 992u) >> 5u).read(uint2(lut_x0, lut_row0), 0u);
                float4 lut0_b = _TEX(_T2fs, (ud4 + 992u) >> 5u).read(uint2(lut_x1, lut_row0), 0u);
                float4 lut1_a = _TEX(_T2fs, (ud4 + 1024u) >> 5u).read(uint2(lut_x0, lut_row1), 0u);
                float4 lut1_b = _TEX(_T2fs, (ud4 + 1024u) >> 5u).read(uint2(lut_x1, lut_row1), 0u);

                float rough_base = fma(lut0_b.x - lut0_a.x, lut_t, lut0_a.x);
                float ao_scale_base = fma(lut0_b.y - lut0_a.y, lut_t, lut0_a.y);
                float scat_base = (((inst_flags >> 10u) & 1u) != 0u) ? fma(lut0_b.z - lut0_a.z, lut_t, lut0_a.z) : 0.0f;
                float3 col_base = float3(
                    fma(lut1_b.x - lut1_a.x, lut_t, lut1_a.x),
                    fma(lut1_b.y - lut1_a.y, lut_t, lut1_a.y),
                    fma(lut1_b.z - lut1_a.z, lut_t, lut1_a.z));
                uint shading_model = (((inst_flags >> 12u) & 1u) != 0u) ? 0u : 6u;

                float t_rlen = rsqrt(fma(tang_interp.z, tang_interp.z, fma(tang_interp.x, tang_interp.x, tang_interp.y * tang_interp.y)));
                float3 T = float3(mulz(t_rlen, tang_interp.x), mulz(t_rlen, tang_interp.y), mulz(t_rlen, tang_interp.z));

                // Scalp/head scatter normal
                bool root_is_single = (((root_data.y >> 24u) & 1u) != 0u);
                uint root_vtx = root_data.y & 0xffffffu;

                float3 n_raw;
                {
                    float4 w0 = ld4f(b_mesh, mesh_off + 48u);
                    float4 w1 = ld4f(b_mesh, mesh_off + 64u);
                    float4 w2 = ld4f(b_mesh, mesh_off + 80u);
                    if ((inst_flags & 512u) == 0u) {
                        float ox = fma(0.007843138f, float((root_data.x >> 16u) & 255u), -1.0f);
                        float oy = fma(0.007843138f, float(root_data.x >> 24u), -1.0f);
                        float3 n_loc = unpack_oct_normal(ox, oy);
                        n_raw = float3(
                            fma(w0.x, n_loc.x, fma(w0.y, n_loc.y, mulz(w0.z, n_loc.z))),
                            fma(w1.x, n_loc.x, fma(w1.y, n_loc.y, mulz(w1.z, n_loc.z))),
                            fma(w2.x, n_loc.x, fma(w2.y, n_loc.y, mulz(w2.z, n_loc.z))));
                    } else {
                        float iz0_wx = mulz(inv_z0, p0_w.x);
                        float iz0_wy = mulz(inv_z0, p0_w.y);
                        float iz0_wz = mulz(inv_z0, p0_w.z);
                        float wx = fma(fma(fma(inv_z1, p1_w.x, -0.0f - iz0_wx), s_seg, iz0_wx), z_interp, -0.0f - w0.w);
                        float wy = fma(fma(fma(inv_z1, p1_w.y, -0.0f - iz0_wy), s_seg, iz0_wy), z_interp, -0.0f - w1.w);
                        float wz = fma(fma(fma(inv_z1, p1_w.z, -0.0f - iz0_wz), s_seg, iz0_wz), z_interp, -0.0f - w2.w);

                        uint2 head_raw = ld2(b_mesh, mesh_off + 148u);
                        float hx = float(as_type<half>(ushort(head_raw.y & 0xffffu)));
                        float hy = float(as_type<half>(ushort(head_raw.y >> 16u)));
                        float hz = float(as_type<half>(ushort(head_raw.x >> 16u)));

                        float dx = ((wx - mulz(w0.x, hx)) - mulz(w0.y, hy)) - mulz(w0.z, hz);
                        float dy = ((wy - mulz(w1.x, hx)) - mulz(w1.y, hy)) - mulz(w1.z, hz);
                        float dz = ((wz - mulz(w2.x, hx)) - mulz(w2.y, hy)) - mulz(w2.z, hz);
                        float dz_pos = zmax(0.0f, dz);
                        float dp = fma(dz_pos, T.z, fma(dx, T.x, mulz(dy, T.y)));
                        n_raw = float3(
                            fma(-0.0f - mulz(0.5f, T.x), dp, dx),
                            fma(-0.0f - mulz(0.5f, T.y), dp, dy),
                            fma(-0.0f - mulz(0.5f, T.z), dp, dz_pos));
                    }
                }

                // Scalp vertex attributes (sv255 CBV/SRV branches eliminated; share idx_off_base with decals!)
                float attr_mud = float(inst_sh.y & 255u) * 0.003921569f;
                float attr_ao = 0.5f;
                float attr_wet = float((inst_sh.y >> 16u) & 255u) * 0.003921569f;
                float spec_val = float(inst_sh.y >> 24u) * 0.003921569f;

                BufView b_scalp = buf_view(_rh, ld1(b_inst, inst_off + 288u));
                uint2 scalp64 = ld2(b_scalp, 64u); // .x = idx_off_base, .y = guide_pts_off
                uint scalp_type = ld1(b_scalp, 168u);

                uint decal_hdr = ld1(b_inst, inst_off + 312u);
                uint v0_idx = 0u, v1_idx = 0u, v2_idx = 0u;
                float bw0 = 0.0f, bw1 = 0.0f, bw2 = 0.0f;
                if (scalp_type == 3u || decal_hdr != 0u) {
                    uint tri_id = root_data.x & 0xffffu;
                    uint2 idx_pair = ld2(b_scalp, scalp64.x + ((tri_id * 6u) & 524284u));
                    bool odd_tri = ((tri_id & 1u) != 0u);
                    uint i_a = odd_tri ? (idx_pair.x >> 16u) : (idx_pair.x & 0xffffu);
                    uint i_b = odd_tri ? (idx_pair.y & 0xffffu) : (idx_pair.x >> 16u);
                    uint i_c = odd_tri ? (idx_pair.y >> 16u) : (idx_pair.y & 0xffffu);

                    float b0_raw = float(root_data.y & 4095u);
                    float b1_raw = float((root_data.y >> 12u) & 4095u);
                    bw0 = root_is_single ? 1.0f : (b0_raw * 0.00024420026f);
                    bw1 = root_is_single ? 0.0f : (b1_raw * 0.00024420026f);
                    bw2 = root_is_single ? 0.0f : fma(-0.00024420026f, b1_raw + b0_raw, 1.0f);
                    v0_idx = root_is_single ? root_vtx : i_a;
                    v1_idx = root_is_single ? root_vtx : i_b;
                    v2_idx = root_is_single ? root_vtx : i_c;
                }

                if (scalp_type == 3u) {
                    uint3 scalp_offs = ld3(b_scalp, 176u);

                    float4 base_ao = float4(0.5f);
                    if (scalp_offs.y != 0u) {
                        uint packed_ao = ld1(b_scalp, scalp_offs.y);
                        base_ao = float4(
                            float(packed_ao & 255u) * 0.003921569f,
                            float((packed_ao >> 8u) & 255u) * 0.003921569f,
                            float((packed_ao >> 16u) & 255u) * 0.003921569f,
                            float(packed_ao >> 24u) * 0.003921569f);
                    }

                    float4 ao_curve = base_ao;
                    if (scalp_offs.z != 0u) {
                        uint c_a = ld1(b_scalp, scalp_offs.z + (v0_idx << 2u));
                        uint c_b = ld1(b_scalp, scalp_offs.z + (v1_idx << 2u));
                        uint c_c = ld1(b_scalp, scalp_offs.z + (v2_idx << 2u));
                        float4 vtx_ao;
                        vtx_ao.x = fma(float(c_c & 255u), bw2, fma(float(c_b & 255u), bw1, float(c_a & 255u) * bw0)) * 0.003921569f;
                        vtx_ao.y = fma(float((c_c >> 8u) & 255u), bw2, fma(float((c_b >> 8u) & 255u), bw1, float((c_a >> 8u) & 255u) * bw0)) * 0.003921569f;
                        vtx_ao.z = fma(float((c_c >> 16u) & 255u), bw2, fma(float((c_b >> 16u) & 255u), bw1, float((c_a >> 16u) & 255u) * bw0)) * 0.003921569f;
                        vtx_ao.w = fma(float(c_c >> 24u), bw2, fma(float(c_b >> 24u), bw1, float(c_a >> 24u) * bw0)) * 0.003921569f;
                        ao_curve = float4(
                            fma(vtx_ao.x - base_ao.x, 0.5f, base_ao.x),
                            fma(vtx_ao.y - base_ao.y, 0.5f, base_ao.y),
                            fma(vtx_ao.z - base_ao.z, 0.5f, base_ao.z),
                            fma(vtx_ao.w - base_ao.w, 0.5f, base_ao.w));
                    }

                    float seg_a, seg_b, t_lo, t_hi;
                    if (arc_u_raw > 0.6666667f) {
                        seg_a = ao_curve.z; seg_b = ao_curve.w; t_lo = 0.6666667f; t_hi = 1.0f;
                    } else if (arc_u_raw > 0.33333334f) {
                        seg_a = ao_curve.y; seg_b = ao_curve.z; t_lo = 0.33333334f; t_hi = 0.6666667f;
                    } else {
                        seg_a = ao_curve.x; seg_b = ao_curve.y; t_lo = 0.0f; t_hi = 0.33333334f;
                    }
                    float st = sat(mulz(arc_u_raw - t_lo, 1.0f / (t_hi - t_lo)));
                    attr_ao = fma(mulz(st * st, seg_b - seg_a), (-2.0f * st) + 3.0f, seg_a);

                    if (scalp_offs.x != 0u) {
                        uint m_a = ld1(b_scalp, scalp_offs.x + (v0_idx << 2u));
                        uint m_b = ld1(b_scalp, scalp_offs.x + (v1_idx << 2u));
                        uint m_c = ld1(b_scalp, scalp_offs.x + (v2_idx << 2u));
                        attr_mud = fma(float(m_c & 255u), bw2, fma(float(m_b & 255u), bw1, float(m_a & 255u) * bw0)) * 0.003921569f;
                        attr_wet = fma(float((m_c >> 16u) & 255u), bw2, fma(float((m_b >> 16u) & 255u), bw1, float((m_a >> 16u) & 255u) * bw0)) * 0.003921569f;
                    }
                }

                float ao_out = sat(mulz(attr_ao, ao_scale_base));
                float wet_mod = mulz(fma(attr_ao, -0.5f, 1.0f), attr_wet);
                float mud_mod = mulz(fma(attr_ao - 1.0f, 0.5f, 1.0f), attr_mud);

                // Root texture + palette tint
                float2 root_uv = float2(
                    float(as_type<half>(ushort(root_data.z & 0xffffu))),
                    float(as_type<half>(ushort(root_data.z >> 16u))));

                uint2 tex_ids = ld2(b_inst, inst_off + 304u);
                float3 albedo = col_base;
                if (tex_ids.x != 0u) {
                    float4 tex_c = _TEX(_T2fs, (tex_ids.x << 5u) >> 5u).sample(_ab.ss[0].s, root_uv, level(0.0f));
                    float3 tint = tex_c.xyz;
                    if (tex_ids.y != 0u) {
                        uint2 pal_cfg = ld2(b_inst, inst_off + 144u);
                        uint pal_slot = (tex_ids.y << 5u) >> 5u;
                        float pal_step = float(as_type<half>(ushort(pal_cfg.x >> 16u)));
                        uint r0 = pal_cfg.y & 255u;
                        uint r1 = (pal_cfg.y >> 8u) & 255u;
                        uint r2 = (pal_cfg.y >> 16u) & 255u;

                        float3 p_c0 = _TEX(_T2fs, pal_slot).sample(_ab.ss[1].s, float2(tex_c.y, mulz(pal_step, float(r0) + 0.5f)), level(0.0f)).xyz;
                        tint = p_c0;
                        if (r1 != 255u) {
                            float3 p_c1 = _TEX(_T2fs, pal_slot).sample(_ab.ss[1].s, float2(tex_c.y, mulz(pal_step, float(r1) + 0.5f)), level(0.0f)).xyz;
                            tint = float3(
                                fma(p_c1.x - p_c0.x, tex_c.x, p_c0.x),
                                fma(p_c1.y - p_c0.y, tex_c.x, p_c0.y),
                                fma(p_c1.z - p_c0.z, tex_c.x, p_c0.z));
                        }
                        if (r2 != 255u) {
                            float3 p_c2 = _TEX(_T2fs, pal_slot).sample(_ab.ss[1].s, float2(tex_c.y, mulz(pal_step, float(r2) + 0.5f)), level(0.0f)).xyz;
                            tint = float3(
                                fma(p_c2.x - tint.x, tex_c.z, tint.x),
                                fma(p_c2.y - tint.y, tex_c.z, tint.y),
                                fma(p_c2.z - tint.z, tex_c.z, tint.z));
                        }
                    }
                    float blend_w = mulz(float(inst_sh.z & 255u), mulz(0.003921569f, tex_c.w));
                    albedo = float3(
                        fma(blend_w, fma(tint.x, col_base.x, -0.0f - col_base.x), col_base.x),
                        fma(blend_w, fma(tint.y, col_base.y, -0.0f - col_base.y), col_base.y),
                        fma(blend_w, fma(tint.z, col_base.z, -0.0f - col_base.z), col_base.z));
                }

                // Wetness & weather modulation
                uint skel_idx = (int(mesh_id) < 0) ? 0xffffffffu : (ld1(buf_view(_rh, (ud4 + 800u) >> 5u), mesh_id * 48u + 28u) >> 16u);
                uint wet_off = skel_idx * 416u;
                BufView b_wet_cfg = buf_view(_rh, ud4 >> 5u);
                float wet_amt = 0.0f;
                if (int(skel_idx) > -1) {
                    float4 w_heights = ld4f(b_wet_cfg, wet_off);
                    float w_scale = ld1f(b_wet_cfg, wet_off + 76u);
                    float w_rain_k = ld1f(b_wet_cfg, wet_off + 108u);
                    float2 w_clamps = as_type<float2>(ld2(b_wet_cfg, wet_off + 400u));
                    float2 g_rain = as_type<float2>(ld2(buf_view(_rh, (ud4 + 416u) >> 5u), 1444u));

                    float inv_ws = 1.0f / w_scale;
                    float z_h = (w_heights.w >= 0.0f) ? pos_loc_i.z : 0.0f;
                    float rain_w = mulz(sat(g_rain.y + mulz(g_rain.x, w_rain_k)), wet_mod);
                    float h_t0 = sat(mulz(z_h - w_heights.x, inv_ws));
                    float h_v0 = fma(w_heights.w - w_heights.z, h_t0, w_heights.z);
                    float h_t1 = sat(mulz(-0.0f - (z_h - w_heights.y), inv_ws) + 1.0f);
                    float h_wet = mulz(h_v0, h_t1);
                    float m0 = fabs(zmax(w_clamps.x, h_wet));
                    wet_amt = zmax(zmax(w_clamps.y, m0), rain_w);
                }

                float rough_cur = rough_base;
                float scat_cur = scat_base;
                uint sm_cur = shading_model;
                float wet_cur = wet_amt;

                if ((ld1(b_wet_cfg, wet_off + 364u) & 32u) != 0u) {
                    float m_a = sat(mulz(4.571429f, mud_mod - 0.03125f));
                    float m_b = sat(mulz(1.4545455f, mud_mod - 0.25f));
                    float4 m_p0 = ld4f(b_wet_cfg, wet_off + 244u);
                    float3 m_p1 = ld3f(b_wet_cfg, wet_off + 212u);
                    float m_wet_sub = ld1f(b_wet_cfg, wet_off + 352u);

                    float m_a2 = sat(fma(-0.0f - m_wet_sub, wet_amt, sat(mulz(m_p0.w, m_a))));
                    float m_b2 = sat(fma(-0.0f - m_wet_sub, wet_amt, sat(mulz(m_p0.w, m_b))));
                    float m_cov = fma(m_p1.z, sat(100.0f * m_a2), fma(m_p1.x, m_b2, mulz(m_p1.y, m_a2)));

                    float snow_amt = 0.0f;
                    if (m_cov != 0.0f) {
                        uint ch = simd_broadcast_first(uint(ld1f(b_wet_cfg, wet_off + 192u)));
                        float4 m_tex = _TEX(_T2fs, (ud4 + 896u) >> 5u).sample(_ab.ss[2].s, root_uv, level(0.0f));
                        float m_ch = (ch == 3u) ? m_tex.w : ((ch == 2u) ? m_tex.z : ((ch == 1u) ? m_tex.y : m_tex.x));
                        float4 m_c = ld4f(b_wet_cfg, wet_off + 308u);

                        float mc = sat(mulz(1.14f, m_ch - 0.125f));
                        float nmc = -0.0f - mc;
                        float s0_v = fma(nmc, m_p1.x, 1.0f);
                        float s1_v = fma(nmc, m_p1.y, 1.0f);
                        float s2_v = fma(nmc, m_p1.z, 1.0f);
                        float t0_v = fma(mc, m_p1.x, -0.0f - mulz(m_c.x, fma(s0_v, s0_v, -0.0f - s0_v)));
                        float t1_v = fma(mc, m_p1.y, -0.0f - mulz(m_c.y, fma(s1_v, s1_v, -0.0f - s1_v)));
                        float sum_v = fma(-0.0f - m_c.x, fma(s2_v, s2_v, -0.0f - s2_v),
                            fma(t1_v, m_a2, fma(t0_v, m_b2, mulz(m_p1.z, mc))));
                        float val = sat(mulz(1.0f / m_c.z, sat(sum_v)));
                        snow_amt = (m_c.w < val) ? val : 0.0f;
                    }

                    if (snow_amt != 0.0f) {
                        float3 m_col = ld3f(b_wet_cfg, wet_off + 180u);
                        float m_noise = _TEX(_T2fs, (ud4 + 960u) >> 5u).sample(_ab.ss[2].s, root_uv, level(0.0f)).z;
                        float l_mc = mulz(0.0721f, m_col.z) + (mulz(0.7154f, m_col.y) + mulz(0.2125f, m_col.x));
                        float l_al = fma(0.0721f, albedo.z, fma(0.2125f, albedo.x, mulz(0.7154f, albedo.y)));
                        float diff_l = sat(mulz(10.0f, fma(snow_amt, -0.0f - l_mc, l_al)));
                        float k_dark = sat(mulz(mulz(mulz(0.5f, snow_amt), diff_l), fma(sat(l_al), 2.0f, 1.0f)));
                        float k_rat = sat(mulz(mulz(l_mc, snow_amt), 1.0f / fmax(1e-6f, l_al)));
                        float k_alb = fma(k_rat - 1.0f, k_dark, 1.0f);
                        float nk_alb = -0.0f - k_alb;
                        if (0.0001f < snow_amt) {
                            albedo = float3(
                                fma(fma(nk_alb, albedo.x, m_col.x), snow_amt, mulz(k_alb, albedo.x)),
                                fma(fma(nk_alb, albedo.y, m_col.y), snow_amt, mulz(k_alb, albedo.y)),
                                fma(fma(nk_alb, albedo.z, m_col.z), snow_amt, mulz(k_alb, albedo.z)));
                            float r_w = sat(mulz(m_p0.z, snow_amt));
                            rough_cur = fma(r_w, fma(m_p0.y - m_p0.x, m_noise, m_p0.x - rough_base), rough_base);
                        }
                    }

                    float ign1 = ign_noise(scr_x, scr_y, frame_num + 3u);
                    if (snow_amt > fmax(0.0001f, ign1)) {
                        scat_cur = 0.0f;
                        sm_cur = 0u;
                    }
                    wet_cur = sat(wet_amt);
                }

                float inv_rgh = 1.0f - rough_cur;
                float wet_sat = sat(wet_cur);
                float inv_rgh_sat = sat(inv_rgh);
                float sm_out = sat(fma(-0.0f - (fma(inv_rgh_sat, 0.3f, 0.7f) - inv_rgh_sat), wet_sat, sat(1.0f - inv_rgh)));

                // 8x8x8 Voxel grid attenuation
                uint vox_base = ld1(b_mesh, mesh_off + 4u);
                if (vox_base != 0u) {
                    float ign2 = ign_noise(scr_x, scr_y, frame_num + 61u);
                    uint3 vox_bounds = ld3(b_mesh, mesh_off + 160u);
                    float bx0 = float(as_type<half>(ushort(vox_bounds.x & 0xffffu)));
                    float bx1 = float(as_type<half>(ushort(vox_bounds.x >> 16u)));
                    float by0 = float(as_type<half>(ushort(vox_bounds.y & 0xffffu)));
                    float by1 = float(as_type<half>(ushort(vox_bounds.y >> 16u)));
                    float bz0 = float(as_type<half>(ushort(vox_bounds.z & 0xffffu)));
                    float bz1 = float(as_type<half>(ushort(vox_bounds.z >> 16u)));

                    float ux = sat(mulz(pos_loc_i.x - bx0, 1.0f / (bx1 - bx0)));
                    float uy = sat(mulz(pos_loc_i.y - by0, 1.0f / (by1 - by0)));
                    float uz = sat(mulz(pos_loc_i.z - bz0, 1.0f / (bz1 - bz0)));
                    uint ix = min(uint(ux * 7.0f), 6u);
                    uint iy = min(uint(uy * 7.0f), 6u);
                    uint iz = min(uint(uz * 7.0f), 6u);
                    float fx = sat(fma(7.0f, ux, -0.0f - float(ix & 255u)));
                    float fy = sat(fma(7.0f, uy, -0.0f - float(iy & 255u)));
                    float fz = sat(fma(7.0f, uz, -0.0f - float(iz & 255u)));

                    BufView b_vox = buf_view(_rh, (ud4 + 1088u) >> 5u);
                    uint vo = vox_base + ((iz << 8u) | (iy << 5u) | (ix << 2u));
                    uint2 v00 = ld2(b_vox, vo + 0xffffffffu);
                    uint2 v01 = ld2(b_vox, vo + 31u);
                    uint2 v10 = ld2(b_vox, vo + 255u);
                    uint2 v11 = ld2(b_vox, vo + 287u);

                    float c000 = float((v00.x >> 8u) & 255u), c100 = float((v00.y >> 8u) & 255u);
                    float c010 = float((v01.x >> 8u) & 255u), c110 = float((v01.y >> 8u) & 255u);
                    float c001 = float((v10.x >> 8u) & 255u), c101 = float((v10.y >> 8u) & 255u);
                    float c011 = float((v11.x >> 8u) & 255u), c111 = float((v11.y >> 8u) & 255u);

                    float x00 = fma(c100 - c000, fx, c000);
                    float x10 = fma(c110 - c010, fx, c010);
                    float x01 = fma(c101 - c001, fx, c001);
                    float x11 = fma(c111 - c011, fx, c011);

                    float y0 = fma(mulz(0.003921569f, x10 - x00), fy, x00 * 0.003921569f);
                    float y1_d = fma(mulz(0.003921569f, x11 - x01), fy, fma(0.003921569f, x01, -0.0f - y0));
                    float vox_w = fma(y1_d, fz, y0);

                    bool vox_over = (vox_w > fmax(0.003921569f, ign2));
                    scat_cur = vox_over ? 0.0f : fma(-0.0f - vox_w, scat_cur, scat_cur);
                    sm_cur = vox_over ? 0u : sm_cur;
                    albedo = float3(
                        fma(vox_w, 0.04f - albedo.x, albedo.x),
                        fma(vox_w, 0.04f - albedo.y, albedo.y),
                        fma(vox_w, 0.04f - albedo.z, albedo.z));
                    sm_out = fma(vox_w, 1.0f - sm_out, sm_out);
                }

                // Ped damage / blood / mud decals (pre-AND masks to skip guide-strand walk when no active decals!)
                if (decal_hdr != 0u) {
                    BufView b_dmg_hdr = buf_view(_rh, (ud4 + 736u) >> 5u);
                    BufView b_inst_mask = buf_view(_rh, (ud4 + 704u) >> 5u);
                    uint dmg_idx = (decal_hdr & 0xffffu) - 1u;
                    uint dmg_off = dmg_idx * 1472u;
                    uint mask_off = dmg_off + 448u + ((decal_hdr >> 16u) << 4u);
                    uint inst_mask_base = ld1(b_inst, inst_off + 152u);

                    uint4 hdr_masks = ld4(b_dmg_hdr, mask_off);
                    uint4 inst_masks = ld4(b_inst_mask, inst_mask_base);
                    uint4 active_masks = hdr_masks & inst_masks;

                    if ((active_masks.x | active_masks.y | active_masks.z | active_masks.w) != 0u) {
                        uint guide_pts_off = scalp64.y;
                        uint guide_cnt = pack84 & 255u;
                        uint g_base0 = guide_cnt * (v0_idx & 0xffffffu);
                        uint g_base1 = guide_cnt * (v1_idx & 0xffffffu);
                        uint g_base2 = guide_cnt * (v2_idx & 0xffffffu);

                        float arc_lo = 0.0f;
                        float arc_hi = 0.0f;
                        uint seg_lo = 0u;
                        uint seg_hi = 0u;
                        if (guide_cnt >= 2u) {
                            float max_bw = zmax(zmax(bw0, bw1), bw2);
                            uint dom_base = (max_bw == bw2) ? g_base2 : ((max_bw == bw1) ? g_base1 : g_base0);
                            float3 p_cur = unpack_half3(ld2(b_scalp, guide_pts_off + (dom_base << 3u)));
                            seg_hi = 1u;
                            for (uint step = 0u; step < 256u; ++step) {
                                float3 p_nxt = unpack_half3(ld2(b_scalp, guide_pts_off + ((dom_base + seg_hi) << 3u)));
                                float dx = fma(p_nxt.x, 1.0f, -0.0f - p_cur.x);
                                float dy = fma(p_nxt.y, 1.0f, -0.0f - p_cur.y);
                                float dz = fma(p_nxt.z, 1.0f, -0.0f - p_cur.z);
                                float d2 = fma(dz, dz, fma(dx, dx, dy * dy));
                                arc_hi = ((0.0f < d2) ? sqrt(d2) : 0.0f) + arc_lo;
                                if (med3(arc_i, arc_lo, arc_hi) == arc_i) {
                                    break;
                                }
                                uint nxt_seg = seg_hi + 1u;
                                if (nxt_seg >= guide_cnt) {
                                    arc_lo = arc_hi;
                                    seg_lo = seg_hi;
                                    break;
                                }
                                seg_lo = seg_hi;
                                seg_hi = nxt_seg;
                                arc_lo = arc_hi;
                                p_cur = p_nxt;
                            }
                        }

                        float gt = sat(mulz(arc_i - arc_lo, 1.0f / (arc_hi - arc_lo)));
                        float3 gp00 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base0 + seg_lo) << 3u)));
                        float3 gp01 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base0 + seg_hi) << 3u)));
                        float3 gp10 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base1 + seg_lo) << 3u)));
                        float3 gp11 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base1 + seg_hi) << 3u)));
                        float3 gp20 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base2 + seg_lo) << 3u)));
                        float3 gp21 = unpack_half3(ld2(b_scalp, guide_pts_off + ((g_base2 + seg_hi) << 3u)));

                        float3 p_lo = float3(
                            fma(bw2, gp20.x, fma(bw1, gp10.x, fma(gp00.x, bw0, 0.0f))),
                            fma(bw2, gp20.y, fma(bw1, gp10.y, fma(gp00.y, bw0, 0.0f))),
                            fma(bw2, gp20.z, fma(bw1, gp10.z, fma(gp00.z, bw0, 0.0f))));
                        float3 p_hi = float3(
                            fma(bw2, gp21.x, fma(bw1, gp11.x, fma(gp01.x, bw0, 0.0f))),
                            fma(bw2, gp21.y, fma(bw1, gp11.y, fma(gp01.y, bw0, 0.0f))),
                            fma(bw2, gp21.z, fma(bw1, gp11.z, fma(gp01.z, bw0, 0.0f))));
                        float pos_x = fma(gt, p_hi.x - p_lo.x, p_lo.x);
                        float pos_y = fma(gt, p_hi.y - p_lo.y, p_lo.y);
                        float pos_z = fma(gt, p_hi.z - p_lo.z, p_lo.z);

                        uint decal_base = ld1(b_dmg_hdr, dmg_off + 160u);
                        float3 dmg_org = ld3f(b_dmg_hdr, dmg_off + 128u);
                        float3 dmg_ext = ld3f(b_dmg_hdr, dmg_off + 144u);
                        float3 dmg_step = float3(
                            mulz(0.0004885198f, dmg_ext.x),
                            mulz(0.0009775171f, dmg_ext.y),
                            mulz(0.0004885198f, dmg_ext.z));
                        float decal_weight = float(ld1(b_inst, inst_off + 148u) >> 24u) * 0.015686275f;
                        float alb0_luma = sat(fma(0.0721f, albedo.z, fma(0.2125f, albedo.x, mulz(0.7154f, albedo.y))));

                        BufView b_decal = buf_view(_rh, (ud4 + 288u) >> 5u);
                        BufView b_atlas = buf_view(_rh, (ud4 + 448u) >> 5u);
                        uint decal_pos_tex = (ud4 + 864u) >> 5u;

                        uint masks_arr[4] = { active_masks.x, active_masks.y, active_masks.z, active_masks.w };
                        for (uint w = 0u; w < 4u; ++w) {
                            uint m = masks_arr[w];
                            while (m != 0u) {
                                uint bit = ctz(m);
                                m &= (m - 1u);
                                uint d_off = ((w << 5u) + bit + decal_base) * 420u;

                                uint pos_x_idx = uint(int(ld1f(b_decal, d_off)));
                                uint pos_pk = simd_broadcast_first(as_type<uint>(_TEX(_T2fs, decal_pos_tex).read(uint2(pos_x_idx, dmg_idx), 0u).x));
                                float rad_a = ld1f(b_decal, d_off + 12u);
                                float rad_b = float(as_type<half>(ushort(ld1(b_decal, d_off + 376u) & 0xffffu)));
                                float inv_rad = 1.0f / mulz(rad_a, rad_b);

                                float cy = dmg_org.y + mulz(float((pos_pk >> 11u) & 1023u) + 0.5f, dmg_step.y);
                                float cx = dmg_org.x + mulz(float(pos_pk >> 21u) + 0.5f, dmg_step.x);
                                float cz = dmg_org.z + mulz(float(pos_pk & 2047u) + 0.5f, dmg_step.z);

                                float dy = mulz(inv_rad, pos_y - cy);
                                float dx = mulz(inv_rad, pos_x - cx);
                                float dz = mulz(inv_rad, pos_z - cz);
                                float dist2 = fma(dz, dz, fma(dx, dx, dy * dy));

                                if (1.0f > dist2) {
                                    uint4 d28 = ld4(b_decal, d_off + 28u);
                                    uint d_flags = d28.x;
                                    float3 ax_u = as_type<float3>(d28.yzw);
                                    float3 ax_v = ld3f(b_decal, d_off + 48u);
                                    float4 proj = ld4f(b_decal, d_off + 404u);

                                    float cy2 = (cy - mulz(proj.y, ax_u.y)) + mulz(proj.x, ax_v.y);
                                    float cx2 = (cx - mulz(proj.y, ax_u.x)) + mulz(proj.x, ax_v.x);
                                    float cz2 = (cz - mulz(proj.y, ax_u.z)) + mulz(proj.x, ax_v.z);
                                    float ry = pos_y - cy2;
                                    float rx = pos_x - cx2;
                                    float rz = pos_z - cz2;
                                    float du = fma(ax_u.z, rz, fma(ax_u.x, rx, mulz(ax_u.y, ry)));
                                    float dv = fma(ax_v.z, -0.0f - rz, -0.0f - fma(ax_v.x, rx, mulz(ax_v.y, ry)));
                                    float u_loc = sat(mulz(du, proj.z));
                                    float v_loc = sat(mulz(proj.w, dv));

                                    uint3 d328 = ld3(b_decal, d_off + 328u);
                                    uint atlas_off = d328.x << 5u;
                                    uint alb_tex_slot = (ld1(b_atlas, atlas_off) << 5u) >> 5u;
                                    uint rgh_tex_slot = (ld1(b_atlas, atlas_off | 8u) << 5u) >> 5u;
                                    uint4 a16 = ld4(b_atlas, atlas_off | 16u);
                                    uint mask_tex_slot = (a16.x << 5u) >> 5u;
                                    uint alpha_tex_slot = (a16.y << 5u) >> 5u;

                                    uint sh_a = a16.z & 31u;
                                    uint tile_a = d328.z & 255u;
                                    float u_alb = mulz(float((a16.z >> 16u) & 255u) * 0.003921569f, float(tile_a & ((1u << sh_a) - 1u)) + u_loc);
                                    float v_alb = mulz(float(a16.z >> 24u) * 0.003921569f, float(tile_a >> sh_a) + v_loc);

                                    float4 d_col = _TEX(_T2fs, alb_tex_slot).sample(_ab.ss[1].s, float2(u_alb, v_alb), level(0.0f));
                                    float alpha_tex_x = _TEX(_T2fs, alpha_tex_slot).sample(_ab.ss[1].s, float2(u_alb, v_alb), level(0.0f)).x;
                                    float rgh_tex_y = _TEX(_T2fs, rgh_tex_slot).sample(_ab.ss[1].s, float2(u_alb, v_alb), level(0.0f)).y;

                                    uint3 d344 = ld3(b_decal, d_off + 344u);
                                    uint4 d360 = ld4(b_decal, d_off + 360u);
                                    uint d384 = ld1(b_decal, d_off + 384u);
                                    uint3 d392 = ld3(b_decal, d_off + 392u);
                                    uint d140 = ld1(b_decal, d_off + 140u);

                                    uint sh_m = a16.w & 31u;
                                    float mu_scale = float((a16.w >> 16u) & 255u) * 0.003921569f;
                                    float mv_scale = float(a16.w >> 24u) * 0.003921569f;

                                    float m1_raw = d_col.w;
                                    if ((d328.y & 1u) == 0u) {
                                        uint tile_m1 = (d328.z >> 8u) & 255u;
                                        float u_m1 = mulz(mu_scale, float(tile_m1 & ((1u << sh_m) - 1u)) + u_loc);
                                        float v_m1 = mulz(mv_scale, float(tile_m1 >> sh_m) + v_loc);
                                        m1_raw = _TEX(_T2fs, mask_tex_slot).sample(_ab.ss[1].s, float2(u_m1, v_m1), level(0.0f)).x;
                                    }
                                    float m1_inv_k = float(as_type<half>(ushort(d360.x & 0xffffu)));
                                    float m1_lo = float(as_type<half>(ushort(d360.x >> 16u)));
                                    float m1_hi = float(as_type<half>(ushort(d360.y & 0xffffu)));
                                    float m1_s = sat(mulz((m1_inv_k - 1.0f) + m1_raw, 1.0f / m1_inv_k));
                                    float m1_val = sat(mulz(m1_s - m1_lo, 1.0f / (m1_hi - m1_lo)));

                                    float use_m2 = float(as_type<half>(ushort(d360.w >> 16u)));
                                    float m2_val = 1.0f;
                                    if (use_m2 != 0.0f) {
                                        uint tile_m2 = (d328.z >> 16u) & 255u;
                                        float u_m2 = mulz(mu_scale, float(tile_m2 & ((1u << sh_m) - 1u)) + u_loc);
                                        float v_m2 = mulz(mv_scale, float(tile_m2 >> sh_m) + v_loc);
                                        float m2_raw = _TEX(_T2fs, mask_tex_slot).sample(_ab.ss[1].s, float2(u_m2, v_m2), level(0.0f)).x;
                                        float m2_inv_k = float(as_type<half>(ushort(d360.z & 0xffffu)));
                                        float m2_lo = float(as_type<half>(ushort(d360.z >> 16u)));
                                        float m2_hi = float(as_type<half>(ushort(d360.w & 0xffffu)));
                                        float m2_s = sat(mulz((m2_inv_k - 1.0f) + m2_raw, 1.0f / m2_inv_k));
                                        m2_val = sat(mulz(m2_s - m2_lo, 1.0f / (m2_hi - m2_lo)));
                                    }

                                    float alpha_mul = float(as_type<half>(ushort(d360.y >> 16u)));
                                    float dist_fade = sat(mulz(2.857143f, -0.0f - (dist2 - 0.65f)) + 1.0f);
                                    float m_all = mulz(mulz(mulz(mulz(alpha_mul, d_col.w), m1_val), m2_val), dist_fade);

                                    float col_sc_r = mulz(0.003921569f, float(as_type<half>(ushort(d344.x & 0xffffu))));
                                    float col_sc_g = mulz(0.003921569f, float(as_type<half>(ushort(d344.x >> 16u))));
                                    float col_sc_b = mulz(0.003921569f, float(as_type<half>(ushort(d344.y & 0xffffu))));
                                    float col_a_k = float(as_type<half>(ushort(d344.y >> 16u)));
                                    float rgh_bias = float(as_type<half>(ushort(d344.z >> 16u)));
                                    float col_a_m = float(as_type<half>(ushort(d384 & 0xffffu)));
                                    float wet_k = float(as_type<half>(ushort(d384 >> 16u)));

                                    float cr = mulz(col_sc_r, d_col.x);
                                    float cg = mulz(col_sc_g, d_col.y);
                                    float cb = mulz(col_sc_b, d_col.z);

                                    float b0 = float(d140 & 255u);
                                    float b1 = float((d140 >> 8u) & 255u);
                                    float b2 = float((d140 >> 16u) & 255u);

                                    float tint_r = float(d392.z & 255u) * 0.003921569f;
                                    float tint_g = float((d392.z >> 8u) & 255u) * 0.003921569f;
                                    float tint_b = float((d392.z >> 16u) & 255u) * 0.003921569f;
                                    float tint_w = float(d392.z >> 24u) * 0.003921569f;

                                    float dr = fma(tint_w, fma(-0.0f - cr, b0, tint_r), mulz(b0, cr));
                                    float dg = fma(tint_w, fma(-0.0f - cg, b1, tint_g), mulz(b1, cg));
                                    float db = fma(tint_w, fma(-0.0f - cb, b2, tint_b), mulz(b2, cb));

                                    float luma_div = float(as_type<half>(ushort(d392.x >> 16u)));
                                    if (luma_div > 0.0f) {
                                        float luma_min = float(as_type<half>(ushort(d392.y & 0xffffu)));
                                        float l_scale = fma(sat(mulz(1.0f / luma_div, alb0_luma)), 1.0f - luma_min, luma_min);
                                        dr = mulz(l_scale, dr);
                                        dg = mulz(l_scale, dg);
                                        db = mulz(l_scale, db);
                                    }

                                    float inv_at = 1.0f - alpha_tex_x;
                                    float a_wet = mulz(wet_k, m_all);
                                    float sm_alpha = (((d_flags >> 4u) & 1u) != 0u) ? mulz(inv_at, a_wet) : a_wet;
                                    float col_alpha = mulz(mulz(mulz(col_a_k, col_a_m), m_all), inv_at);
                                    float sm_decal = mulz(wet_k, sat(rgh_tex_y + rgh_bias));

                                    float w_alb = sat(mulz(col_alpha, decal_weight));
                                    float w_sm = sat(mulz(sm_alpha, decal_weight));

                                    albedo = float3(
                                        fma(w_alb, dr - albedo.x, albedo.x),
                                        fma(w_alb, dg - albedo.y, albedo.y),
                                        fma(w_alb, db - albedo.z, albedo.z));
                                    sm_out = fma(w_sm, sm_decal - sm_out, sm_out);
                                }
                            }
                        }
                    }
                }

                out.meta = 0x80000000u | (mesh_id & 0xffffu) | ((sm_cur & 31u) << 16u) | (((inst_flags >> 11u) & 1u) << 21u);
                out.tangent = T;
                out.scatter_raw = n_raw;
                out.albedo = albedo;
                out.vel = float2(vel_x, vel_y);
                out.scatter_param = scat_cur;
                out.ao_val = ao_out;
                out.spec_val = spec_val;
                out.alpha = alpha_val;
                out.wet_sat = wet_sat;
                out.smoothness = sm_out;
            }
            break;
        }
    }

    if ((out.meta & 0x80000000u) == 0u) {
        return;
    }

    if (simd_is_first()) {
        _TEX(_T2fw, (ud5 + 128u) >> 5u).write(float4(1.0f), uint2(px >> 4u, py >> 4u));
    }

    // 1. Velocity RMW
    uint t_vel_slot = (ud5 + 160u) >> 5u;
    float4 cur_vel = _TEX(_T2fw, t_vel_slot).read(pix, 0u);
    bool vel_valid = (4096.0f > fabs(cur_vel.x)) && (4096.0f > fabs(cur_vel.y));
    float blend_a = vel_valid ? out.alpha : 1.0f;
    float vx0 = vel_valid ? cur_vel.x : out.vel.x;
    float vy0 = vel_valid ? cur_vel.y : out.vel.y;
    float vx_out = fma(out.vel.x - vx0, blend_a, vx0);
    float vy_out = fma(out.vel.y - vy0, blend_a, vy0);
    _TEX(_T2fw, t_vel_slot).write(float4(vx_out, vy_out, vx_out, vx_out), pix);

    // 2. Albedo RMW
    uint sm_cur = (out.meta >> 16u) & 31u;
    uint t_alb_slot = (ud5 + 384u) >> 5u;
    float4 cur_alb = _TEX(_T2fw, t_alb_slot).read(pix, 0u);
    float lin_r = srgb_to_linear_ch(cur_alb.x);
    float lin_g = srgb_to_linear_ch(cur_alb.y);
    float lin_b = srgb_to_linear_ch(cur_alb.z);
    float out_r = linear_to_srgb_ch(fma(out.albedo.x - lin_r, blend_a, lin_r));
    float out_g = linear_to_srgb_ch(fma(out.albedo.y - lin_g, blend_a, lin_g));
    float out_b = linear_to_srgb_ch(fma(out.albedo.z - lin_b, blend_a, lin_b));
    _TEX(_T2fw, t_alb_slot).write(float4(out_r, out_g, out_b, float(sm_cur) * 0.003921569f), pix);

    // 3. Normal + Detail + Roughness RMW
    uint t_nrm_slot = (ud5 + 352u) >> 5u;
    uint t_det_slot = (ud5 + 192u) >> 5u;
    uint t_rgh_slot = (ud5 + 224u) >> 5u;
    float4 cur_nrm = _TEX(_T2fw, t_nrm_slot).read(pix, 0u);
    float4 cur_det = _TEX(_T2fw, t_det_slot).read(pix, 0u);
    float cur_rgh_w = _TEX(_T2fw, t_rgh_slot).read(pix, 0u).w;

    float3 T = out.tangent;
    float3 cam_dir = ld4f(buf_view(_rh, (ud5 + 416u) >> 5u), 10u * 16u).xyz;
    float3 B_raw = float3(
        fma(T.y, cam_dir.z, -0.0f - mulz(cam_dir.y, T.z)),
        fma(T.z, cam_dir.x, -0.0f - mulz(cam_dir.z, T.x)),
        fma(T.x, cam_dir.y, -0.0f - mulz(cam_dir.x, T.y)));
    float b_rlen = rsqrt(fma(B_raw.z, B_raw.z, fma(B_raw.x, B_raw.x, B_raw.y * B_raw.y)));
    float3 B = float3(mulz(B_raw.x, b_rlen), mulz(B_raw.y, b_rlen), mulz(B_raw.z, b_rlen));
    float3 N_cyl = float3(
        fma(B.y, T.z, -0.0f - mulz(B.z, T.y)),
        fma(B.z, T.x, -0.0f - mulz(B.x, T.z)),
        fma(B.x, T.y, -0.0f - mulz(B.y, T.x)));
    float rnd_s = fma(ign_noise(float(px), float(py), frame_num + 18u), 2.0f, -1.0f);
    float rnd_c = sqrt(sat(fma(-0.0f - rnd_s, rnd_s, 1.0f)));
    float3 hair_n = float3(
        fma(N_cyl.x, rnd_c, mulz(B.x, rnd_s)),
        fma(N_cyl.y, rnd_c, mulz(B.y, rnd_s)),
        fma(N_cyl.z, rnd_c, mulz(B.z, rnd_s)));

    uint npk = uint(mulz(255.0f, cur_nrm.y))
             | (uint(mulz(255.0f, cur_nrm.z)) << 8u)
             | (uint(mulz(255.0f, cur_nrm.w)) << 16u);
    float3 base_n = unpack_oct_normal(
        fma(0.0004884005f, float(npk & 4095u), -1.0f),
        fma(0.0004884005f, float((npk >> 12u) & 4095u), -1.0f));

    if (0.0f < (1.0f - cur_det.w)) {
        float3 dn = float3(
            fma(base_n.x, cur_det.w, fma(cur_det.x, 2.0f, -1.0f)),
            fma(base_n.y, cur_det.w, fma(cur_det.y, 2.0f, -1.0f)),
            fma(cur_det.w, base_n.z, fma(cur_det.z, 2.0f, -1.0f)));
        float dn_rlen = rsqrt(fma(dn.z, dn.z, fma(dn.x, dn.x, dn.y * dn.y)));
        base_n = float3(mulz(dn_rlen, dn.x), mulz(dn_rlen, dn.y), mulz(dn_rlen, dn.z));
    }

    float3 bn = float3(
        fma(hair_n.x - base_n.x, blend_a, base_n.x),
        fma(hair_n.y - base_n.y, blend_a, base_n.y),
        fma(hair_n.z - base_n.z, blend_a, base_n.z));
    float bn_rlen = rsqrt(fma(bn.z, bn.z, fma(bn.x, bn.x, bn.y * bn.y)));
    float3 N_out = float3(mulz(bn_rlen, bn.x), mulz(bn.y, bn_rlen), mulz(bn.z, bn_rlen));

    float inv_l1 = 1.0f / ((fabs(N_out.y) + fabs(N_out.x)) + fabs(N_out.z));
    float ox_p = mulz(N_out.x, inv_l1);
    float oy_p = mulz(N_out.y, inv_l1);
    float oz_fold = sat(mulz(N_out.z, -0.0f - inv_l1));
    float ex = fma(N_out.x, inv_l1, (0.0f <= ox_p) ? oz_fold : (-0.0f - oz_fold));
    float ey = fma(N_out.y, inv_l1, (0.0f <= oy_p) ? oz_fold : (-0.0f - oz_fold));
    uint qx = uint(fma(2047.5f, ex, 2047.5f));
    uint qy = uint(fma(2047.5f, ey, 2047.5f));
    uint qpk = qx | (qy << 12u);

    _TEX(_T2fw, t_nrm_slot).write(float4(
        fma(sat(1.0f - out.smoothness) - cur_nrm.x, blend_a, cur_nrm.x),
        float(qx & 255u) * 0.003921569f,
        float((qpk >> 8u) & 255u) * 0.003921569f,
        float((qpk >> 16u) & 255u) * 0.003921569f), pix);
    _TEX(_T2fw, t_det_slot).write(float4(0.5f, 0.5f, 0.5f, 1.0f), pix);
    _TEX(_T2fw, t_rgh_slot).write(float4(0.0f, 0.0f, 0.0f, fma(-0.0f - (1.0f - cur_rgh_w), 1.0f - blend_a, 1.0f)), pix);

    // 4. Specular / AO & 5. Material / Wetness writes
    float env_h = float(as_type<half>(ushort(ld1(buf_view(_rh, (ud4 + 352u) >> 5u), 504u) >> 16u)));
    float wet_val = mulz(0.50392157f - env_h, 0.99f * out.wet_sat);
    float spec_sqrt = sqrt(1.0f - sqrt(fma(-0.0f - blend_a, fma(out.spec_val, 0.046460956f, -0.04f), 0.96f)));
    _TEX(_T2fw, (ud5 + 256u) >> 5u).write(float4(spec_sqrt, spec_sqrt, spec_sqrt, mulz(blend_a, out.scatter_param)), pix);
    _TEX(_T2fw, (ud5 + 288u) >> 5u).write(float4(0.5f, wet_val, float(out.meta & 255u) * 0.003921569f, float((out.meta >> 8u) & 255u) * 0.003921569f), pix);

    // 6. Hair tangent frame + scatter normal (only when sm_cur == 6)
    if (sm_cur == 6u) {
        float3 n_raw = out.scatter_raw;
        float n_rlen = rsqrt(fma(n_raw.z, n_raw.z, fma(n_raw.x, n_raw.x, n_raw.y * n_raw.y)));
        float3 scatter_n = float3(mulz(n_rlen, n_raw.x), mulz(n_rlen, n_raw.y), mulz(n_rlen, n_raw.z));

        float sgn = (0.0f <= N_out.z) ? 1.0f : -1.0f;
        float inv_nz = 1.0f / (sgn + N_out.z);
        float a_xy = mulz(inv_nz, N_out.y);
        float b_xy = mulz(a_xy, N_out.x);
        float tr2 = rsqrt(fma(T.z, T.z, fma(T.x, T.x, T.y * T.y)));
        float3 Tn = float3(mulz(tr2, T.x), mulz(tr2, T.y), mulz(tr2, T.z));

        float bx_x = fma(a_xy, N_out.y, -0.0f - sgn);
        float s_nx = mulz(sgn, N_out.x);
        float by_y = fma(mulz(s_nx, N_out.x), inv_nz, -1.0f);
        float bx_y = mulz(b_xy, sgn);

        float tx_proj = fma(Tn.z, N_out.y, fma(Tn.x, b_xy, mulz(Tn.y, bx_x)));
        float ty_proj = fma(Tn.z, s_nx, fma(Tn.x, by_y, mulz(Tn.y, bx_y)));

        float atx = fabs(tx_proj);
        float aty = fabs(ty_proj);
        float ang_enc = 1.4142135f * zmin(atx, aty);

        uint oct_bits = ((0.0f > tx_proj) ? 4u : 0u)
                      | ((0.0f > ty_proj) ? 2u : 0u)
                      | ((atx < aty) ? 1u : 0u);
        uint ao_q = uint(fma(15.0f, sat(out.ao_val), 0.5f));
        uint flag_b = ((out.meta & (1u << 21u)) != 0u) ? 128u : 0u;
        float pack_b = float((oct_bits << 4u) | flag_b | ao_q) * 0.003921569f;

        float inv_sl1 = 1.0f / ((fabs(scatter_n.y) + fabs(scatter_n.x)) + fabs(scatter_n.z));
        float sox = mulz(scatter_n.x, inv_sl1);
        float soy = mulz(scatter_n.y, inv_sl1);
        float soz_fold = sat(mulz(scatter_n.z, -0.0f - inv_sl1));
        float sex = fma(scatter_n.x, inv_sl1, (0.0f <= sox) ? soz_fold : (-0.0f - soz_fold));
        float sey = fma(scatter_n.y, inv_sl1, (0.0f <= soy) ? soz_fold : (-0.0f - soz_fold));

        _TEX(_T2fw, (ud5 + 320u) >> 5u).write(
            float4(ang_enc, pack_b, fma(sex, 0.5f, 0.5f), fma(sey, 0.5f, 0.5f)), pix);
    }
}
