#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))

static inline uint _ldc(device uchar *p, ulong len, uint o) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(0ul);
    return *q;
}
static inline void _stc(device uchar *p, ulong len, uint o, uint v) {
    uint i = o >> 2;
    device uint *q = (i < (uint(len) >> 2)) ? reinterpret_cast<device uint *>(p) + i : reinterpret_cast<device uint *>(1024ul);
    *q = v;
}

struct _AB {
    uint ud[8];
};

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint _s[3];
    uint base = _ab.ud[5];
    constant _Buf *b_main = _BUF(base >> 5u);

    if (_lid.x == 0u) {
        constant _Buf *b_reloc = _BUF((base + 96u) >> 5u);
        constant _Buf *b_const = _BUF((base + 128u) >> 5u);
        constant _Buf *b_amin  = _BUF((base + 32u) >> 5u);
        constant _Buf *b_aux   = _BUF((base + 64u) >> 5u);

        uint reloc_off = _gid.x * 8u;
        uint src_base = _ldc(b_reloc->p, b_reloc->meta, reloc_off);
        uint dst_base = _ldc(b_reloc->p, b_reloc->meta, reloc_off + 4u);

        uint shift = _ldc(b_const->p, b_const->meta, 12u) & 31u;
        uint hdr_off = _ldc(b_const->p, b_const->meta, 20u);
        uint pool_base = _ldc(b_const->p, b_const->meta, 24u);
        uint max_bins = _ldc(b_const->p, b_const->meta, 36u);
        uint bin_size = _ldc(b_const->p, b_const->meta, 40u);

        float inv_bin = 1.0f / float(bin_size);
        float rcp_f = (inv_bin == 0.0f) ? 0.0f : (4294966800.0f * inv_bin);
        uint rcp0 = uint(rcp_f);
        uint rcp_corr = uint((ulong(rcp0) * ulong((0u - bin_size) * rcp0)) >> 32ul);
        ulong rcp = ulong(rcp0 + rcp_corr);

        uint src_hdr = src_base - hdr_off;
        uint hdr_word = _ldc(b_main->p, b_main->meta, src_hdr);
        uint cleared_hdr = hdr_word & 0x7fffffffu;
        _stc(b_main->p, b_main->meta, src_hdr, cleared_hdr);

        uint payload_bytes = (cleared_hdr & 0x00ffffffu) << shift;
        uint end_off = src_base + payload_bytes;
        uint end_word = _ldc(b_main->p, b_main->meta, end_off);
        _stc(b_main->p, b_main->meta, end_off, end_word & 0x7fffffffu);

        uint rel_src = src_hdr - pool_base;
        uint q0 = uint((ulong(rel_src) * rcp) >> 32ul);
        uint r0 = rel_src - q0 * bin_size;
        bool c0 = (bin_size <= r0);
        uint q1 = c0 ? (q0 + 1u) : q0;
        uint r1 = c0 ? (r0 - bin_size) : r0;
        uint bin0 = (bin_size <= r1) ? (q1 + 1u) : q1;

        if (bin0 < max_bins) {
            uint amin_off = bin0 << 2u;
            if ((amin_off >> 2u) < (uint(b_amin->meta) >> 2u)) {
                atomic_fetch_min_explicit(
                    reinterpret_cast<device atomic_uint *>(b_amin->p + (amin_off & ~3u)),
                    src_hdr, memory_order_relaxed);
            }
        }

        uint hdr_w0 = _ldc(b_main->p, b_main->meta, src_hdr);
        uint hdr_w1 = _ldc(b_main->p, b_main->meta, src_hdr + 4u);
        _stc(b_aux->p, b_aux->meta, hdr_w1, dst_base >> 1u);

        uint dst_hdr = dst_base - hdr_off;
        _stc(b_main->p, b_main->meta, dst_hdr + 4u, hdr_w1);

        uint copy_bytes = (hdr_w0 & 0x00ffffffu) << shift;
        _s[0] = dst_base;
        _s[1] = src_base;
        _s[2] = copy_bytes;

        if (dst_base != 0xffffffffu) {
            uint dst_hdr_word = _ldc(b_main->p, b_main->meta, dst_hdr);
            uint dst_end = (dst_base + hdr_off) + ((dst_hdr_word & 0x00ffffffu) << shift);
            uint rel_dst = dst_end - pool_base;
            uint dq0 = uint((ulong(rel_dst) * rcp) >> 32ul);
            uint dr0 = rel_dst - dq0 * bin_size;
            bool dc0 = (bin_size <= dr0);
            uint dq1 = dc0 ? (dq0 + 1u) : dq0;
            uint dr1 = dc0 ? (dr0 - bin_size) : dr0;
            uint bin1 = (bin_size <= dr1) ? (dq1 + 1u) : dq1;
            if (bin1 < max_bins) {
                uint amin_off = bin1 << 2u;
                if ((amin_off >> 2u) < (uint(b_amin->meta) >> 2u)) {
                    atomic_fetch_min_explicit(
                        reinterpret_cast<device atomic_uint *>(b_amin->p + (amin_off & ~3u)),
                        dst_end, memory_order_relaxed);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint copy_bytes = _s[2];
    uint off = _lid.x << 4u;
    if (off >= copy_bytes) {
        return;
    }

    uint dst_base = _s[0];
    uint src_base = _s[1];
    device uchar *mp = b_main->p;
    ulong mlen = b_main->meta;
    uint mlen_u32 = uint(mlen) & ~3u;

    // Max offset written/read by any thread within the 4096-iter cap (capped at 4 MiB).
    uint capped_bytes = min(copy_bytes, 4096u * 1024u);
    uint max_span = ((capped_bytes - 1u) & ~15u) + 16u;

    // Uniform fast path: entire copy range [src_base, src_base + max_span) and [dst_base, dst_base + max_span)
    // is in-bounds with no 32-bit wraparound.
    if (max_span <= mlen_u32 && src_base <= mlen_u32 - max_span && dst_base <= mlen_u32 - max_span) {
        if (((src_base | dst_base) & 15u) == 0u) {
            device uint4 *src4 = reinterpret_cast<device uint4 *>(mp + src_base);
            device uint4 *dst4 = reinterpret_cast<device uint4 *>(mp + dst_base);
            uint idx = _lid.x;
            uint end_idx = (capped_bytes + 15u) >> 4u;
            for (; idx < end_idx; idx += 64u) {
                dst4[idx] = src4[idx];
            }
        } else {
            device uint *src1 = reinterpret_cast<device uint *>(mp + (src_base & ~3u));
            device uint *dst1 = reinterpret_cast<device uint *>(mp + (dst_base & ~3u));
            uint idx = _lid.x << 2u;
            uint end_idx = ((capped_bytes + 15u) >> 4u) << 2u;
            for (; idx < end_idx; idx += 256u) {
                uint w0 = src1[idx];
                uint w1 = src1[idx + 1u];
                uint w2 = src1[idx + 2u];
                uint w3 = src1[idx + 3u];
                dst1[idx]      = w0;
                dst1[idx + 1u] = w1;
                dst1[idx + 2u] = w2;
                dst1[idx + 3u] = w3;
            }
        }
        return;
    }

    // Checked fallback path (for OOB or 32-bit wraparound).
    for (uint iter = 0u; ; ++iter) {
        uint do_ = dst_base + off;
        // If do_ is past buffer end and cannot wrap around 32-bit within remaining iterations, all remaining stores are OOB no-ops.
        if (do_ >= mlen_u32 && do_ <= 0xffbffff0u) {
            break;
        }
        uint so = src_base + off;
        uint w0 = _ldc(mp, mlen, so);
        uint w1 = _ldc(mp, mlen, so + 4u);
        uint w2 = _ldc(mp, mlen, so + 8u);
        uint w3 = _ldc(mp, mlen, so + 12u);
        _stc(mp, mlen, do_,       w0);
        _stc(mp, mlen, do_ + 4u,  w1);
        _stc(mp, mlen, do_ + 8u,  w2);
        _stc(mp, mlen, do_ + 12u, w3);

        uint next_off = off + 1024u;
        if (next_off >= copy_bytes) {
            break;
        }
        if (iter + 1u >= 4096u) {
            return;
        }
        off = next_off;
    }
}
