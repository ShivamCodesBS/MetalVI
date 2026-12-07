#include <metal_stdlib>
using namespace metal;

struct DetileParams {
    uint64_t src_base;
    uint64_t slice_size;
    uint64_t mip_offset;
    uint64_t dst_base;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_slices;
    uint32_t pitch;
    uint32_t dst_row_pitch;
    uint32_t dst_depth_pitch;
    uint32_t element_bytes;
    uint32_t is_linear;
    uint32_t block_log2;
    uint32_t tail_x;
    uint32_t tail_y;
    uint32_t x_shift;
    uint32_t y_shift;
    uint32_t z_shift;
    uint32_t x_mask;
    uint32_t y_mask;
    uint32_t z_mask;
    uint32_t x_count;
    uint32_t y_count;
    uint32_t z_count;
    uint32_t src_aligned;
    uint32_t _pad0;
    uchar x_bits[8];
    uchar y_bits[8];
    uchar z_bits[8];
};

static inline uint scatter_bits(uint coord, constant uchar* bits, uint count) {
    uint out = 0;
    for (uint i = 0; i < count; ++i) {
        out |= ((coord >> i) & 1u) << uint(bits[i]);
    }
    return out;
}

kernel void detile_subresource(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant DetileParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.depth_or_slices) {
        return;
    }

    uint64_t src_off;
    if (p.is_linear != 0u) {
        src_off = p.src_base
            + uint64_t(gid.z) * p.slice_size
            + p.mip_offset
            + (uint64_t(gid.y) * uint64_t(p.pitch) + uint64_t(gid.x)) * uint64_t(p.element_bytes);
    } else {
        uint s = gid.z >> p.z_shift;
        uint z_in = gid.z & p.z_mask;
        uint tx = gid.x + p.tail_x;
        uint ty = gid.y + p.tail_y;
        uint bx = tx >> p.x_shift;
        uint by = ty >> p.y_shift;
        uint blocks_per_row = p.pitch >> p.x_shift;
        uint64_t block_idx = uint64_t(by) * uint64_t(blocks_per_row) + uint64_t(bx);
        uint in_block = scatter_bits(tx & p.x_mask, p.x_bits, p.x_count)
            | scatter_bits(ty & p.y_mask, p.y_bits, p.y_count)
            | scatter_bits(z_in, p.z_bits, p.z_count);
        src_off = p.src_base
            + uint64_t(s) * p.slice_size
            + p.mip_offset
            + (block_idx << p.block_log2)
            + uint64_t(in_block);
    }

    uint64_t dst_off = p.dst_base
        + uint64_t(gid.z) * uint64_t(p.dst_depth_pitch)
        + uint64_t(gid.y) * uint64_t(p.dst_row_pitch)
        + uint64_t(gid.x) * uint64_t(p.element_bytes);

    if (p.src_aligned != 0u) {
        if (p.element_bytes == 16u) {
            *reinterpret_cast<device uint4*>(dst + dst_off) = *reinterpret_cast<const device uint4*>(src + src_off);
            return;
        } else if (p.element_bytes == 8u) {
            *reinterpret_cast<device uint2*>(dst + dst_off) = *reinterpret_cast<const device uint2*>(src + src_off);
            return;
        } else if (p.element_bytes == 4u) {
            *reinterpret_cast<device uint*>(dst + dst_off) = *reinterpret_cast<const device uint*>(src + src_off);
            return;
        } else if (p.element_bytes == 2u) {
            *reinterpret_cast<device ushort*>(dst + dst_off) = *reinterpret_cast<const device ushort*>(src + src_off);
            return;
        } else if (p.element_bytes == 1u) {
            dst[dst_off] = src[src_off];
            return;
        }
    }

    for (uint i = 0; i < p.element_bytes; ++i) {
        dst[dst_off + i] = src[src_off + i];
    }
}

struct HashJob {
    uint64_t src_gpu_addr;
    uint32_t byte_len;
    uint32_t whole;
};

static inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 0x00000100000001b3ul;
    return (h << 23) | (h >> 41);
}

static inline uint64_t load_u64_unaligned(const device uchar* p) {
    return uint64_t(p[0])
        | (uint64_t(p[1]) << 8)
        | (uint64_t(p[2]) << 16)
        | (uint64_t(p[3]) << 24)
        | (uint64_t(p[4]) << 32)
        | (uint64_t(p[5]) << 40)
        | (uint64_t(p[6]) << 48)
        | (uint64_t(p[7]) << 56);
}

kernel void fingerprint_batch(
    const device HashJob* jobs [[buffer(0)]],
    device uint64_t* out_hashes [[buffer(1)]],
    constant uint32_t& job_count [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgid >= job_count) {
        return;
    }

    HashJob job = jobs[tgid];
    uint64_t h = 0xcbf29ce484222325ul ^ (uint64_t(tid) * 0x9e3779b97f4a7c15ul);
    const device uchar* base = reinterpret_cast<const device uchar*>(job.src_gpu_addr);
    bool aligned8 = (job.src_gpu_addr & 7ul) == 0ul;

    if (job.src_gpu_addr != 0ul && job.byte_len > 0u) {
        if (job.whole != 0u) {
            uint words = job.byte_len >> 3;
            if (aligned8) {
                const device uint64_t* p64 = reinterpret_cast<const device uint64_t*>(job.src_gpu_addr);
                for (uint w = tid; w < words; w += 64u) {
                    h = mix64(h, p64[w] ^ uint64_t(w));
                }
            } else {
                for (uint w = tid; w < words; w += 64u) {
                    h = mix64(h, load_u64_unaligned(base + uint64_t(w) * 8ul) ^ uint64_t(w));
                }
            }
            if (tid == 0u) {
                uint rem = job.byte_len & 7u;
                if (rem != 0u) {
                    uint64_t tail = 0ul;
                    uint off = words << 3;
                    for (uint b = 0u; b < rem; ++b) {
                        tail |= uint64_t(base[off + b]) << (b * 8u);
                    }
                    h = mix64(h, tail ^ 0x55aa55aa55aa55aaul);
                }
            }
        } else if (job.byte_len >= 64u) {
            uint places = min(job.byte_len / 64u, 256u);
            uint denom = max(max(places, 2u) - 1u, 1u);
            uint step = (job.byte_len - 64u) / denom;
            for (uint i = tid; i < places; i += 64u) {
                uint at = min(i * step, job.byte_len - 64u);
                if (aligned8 && ((at & 7u) == 0u)) {
                    const device uint64_t* p64 = reinterpret_cast<const device uint64_t*>(job.src_gpu_addr + uint64_t(at));
                    for (uint w = 0u; w < 8u; ++w) {
                        h = mix64(h, p64[w] ^ uint64_t(i * 8u + w));
                    }
                } else {
                    const device uchar* p = base + uint64_t(at);
                    for (uint w = 0u; w < 8u; ++w) {
                        h = mix64(h, load_u64_unaligned(p + w * 8u) ^ uint64_t(i * 8u + w));
                    }
                }
            }
        } else if (tid == 0u) {
            for (uint b = 0u; b < job.byte_len; ++b) {
                h = mix64(h, uint64_t(base[b]) ^ uint64_t(b));
            }
        }
    }

    threadgroup uint64_t lanes[64];
    lanes[tid] = h;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint64_t total = 0xcbf29ce484222325ul ^ uint64_t(job.byte_len);
        for (uint i = 0u; i < 64u; ++i) {
            total = mix64(total, lanes[i]);
        }
        out_hashes[tgid] = total;
    }
}
