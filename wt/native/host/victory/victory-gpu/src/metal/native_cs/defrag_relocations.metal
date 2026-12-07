// CS_DefragHeap_ComputeRelocations, group of 128 (title programs 02384a60fda6f2d0 and
// 22338086ea4c5364: one program, the second with three pairs of independent register moves and
// one commutative AND written the other way round). Decoded in
// `analysis/decoded/wave64/defrag_relocations.md`.
//
// One step of a heap defragmentation. The heap is a chain of blocks, each a header of `hdr`
// bytes, a payload and a footer of `hdr` bytes; the first dword of header and footer is the
// block's tag: bit 31 "in use", bits 24..30 a generation, bits 0..23 the payload's size in units
// of `1 << shift` bytes. The program lists the free blocks from the front of the heap and the
// blocks in use from its back, gives each block in use the first free block before it that has
// room (carving the room off that free block's front), writes the tags of the new blocks and of
// what is left of the free ones, and leaves a list of (from, to) payload offsets and its length
// for whatever copies the payloads.
//
// The console does the two walks as one 64-lane wave each (lane L steps L blocks on, lane 63
// hands the place to the next round) and the placing as 128 threads racing with compare-and-swap
// on group memory. Here a walk is one thread following the chain, and the placing is one thread
// taking the blocks in the order the console's waves take them when the first wave gets there
// first (so the result is one the console produces, and the same every run); the other threads
// do the part of the placing that does not depend on order.

enum : uint {
    DEFRAG_MOST = 1024u,           // entries a list holds: the room the program's own group memory has for each
    DEFRAG_NONE = 0xffffffffu,
    DEFRAG_SIZE = 0x00ffffffu,     // a tag's size field
    DEFRAG_GENERATION = 0x7f000000u,
    DEFRAG_IN_USE = 0x80000000u,
    DEFRAG_HEADER_MARK = 0x010ca7e0u, // the dword after a new block's header tag
    DEFRAG_FOOTER_MARK = 0xf0070000u, // and after its footer tag
    // (a walk on the console has no bound. This one stops a chain that never ends, which on the
    // console never returns; no heap is near four million blocks.)
    DEFRAG_WALK_MOST = 1u << 22,
};

// What a free block's tag has room for, in units: nothing once the block is in use.
static inline uint defrag_room(uint tag) { return (tag & DEFRAG_IN_USE) != 0u ? 0u : (tag & DEFRAG_SIZE); }

[[max_total_threads_per_threadgroup(128)]]
kernel void cs_defrag_relocations(
    constant NativeArgs &args [[buffer(0)]],
    device uchar *heap [[buffer(1)]],         // used[0]: the heap's bytes (read and written)
    device uchar *next_args [[buffer(2)]],    // used[1]: three dwords, the count of moves and 1, 1 (written)
    device uchar *moves [[buffer(3)]],        // used[2]: records of two dwords, payload offset from and to (written)
    const device uchar *params [[buffer(4)]], // used[3]: the pass's constants
    uint lid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    // The free blocks from the front, in heap order: tag, and where the block's footer is (which
    // stays where it is however much is carved off the block's front).
    threadgroup uint free_tag[DEFRAG_MOST];
    threadgroup uint free_foot[DEFRAG_MOST];
    // The blocks in use from the back, last first: (footer) tag, and where the block's header is.
    threadgroup uint used_tag[DEFRAG_MOST];
    threadgroup uint used_head[DEFRAG_MOST];
    // Per block in use: the first free block that could take it before anything is placed
    // (DEFRAG_NONE: the program's search ends without one).
    threadgroup uint used_start[DEFRAG_MOST];
    // Per 32 free blocks: no more room in any of them than this, and their greatest footer offset.
    threadgroup uint span_room[DEFRAG_MOST / 32u];
    threadgroup uint span_foot[DEFRAG_MOST / 32u];
    threadgroup uint count[2]; // free blocks listed, blocks in use listed

    const uint heap_len = args.len[0];
    const uint params_len = args.len[3];
    const uint shift = ncs_ld(params, params_len, 0x0c) & 31u; // (a shift takes its low five bits)
    const uint overhead = ncs_ld(params, params_len, 0x10);    // units a block needs beyond its payload
    const uint hdr = ncs_ld(params, params_len, 0x14);         // bytes of a header, and of a footer
    const uint first = ncs_ld(params, params_len, 0x18);       // offset of the first block's header
    const uint last = ncs_ld(params, params_len, 0x1c);        // offset of the last block's footer
    // (the program's lists have room for 1024 entries each and it does not check: more than that
    // overruns them into each other. The title's value is taken to be at most 1024.)
    const uint most = min(ncs_ld(params, params_len, 0x20), uint(DEFRAG_MOST));

    // --- The walks (console: wave 0 forward at 0xd4..0x348, wave 1 backward at 0x364..0x5d8). ---
    // A console round is 64 blocks and the round ends the walk once the list is full; blocks
    // after the last entry that fits only add to a count that is then cut to `most`, so stopping
    // at the entry that fills the list leaves the same list and the same count.
    if (lid == 0u) {
        uint n = 0u;
        if (first != DEFRAG_NONE) {
            uint at = first; // a block's header
            for (uint step = 0u; n < most && step < DEFRAG_WALK_MOST; ++step) {
                const uint tag = ncs_ld(heap, heap_len, at);
                const uint foot = at + hdr + ((tag & DEFRAG_SIZE) << shift);
                // free, and of two units or more
                if ((tag & DEFRAG_IN_USE) == 0u && (tag & 0x00fffffeu) > 1u) {
                    free_tag[n] = tag;
                    free_foot[n] = foot;
                    ++n;
                }
                at = foot + hdr;
                if (at > last) break;
            }
        }
        count[0] = n;
    }
    if (lid == 64u) {
        uint n = 0u;
        if (last != DEFRAG_NONE) {
            uint at = last; // a block's footer
            for (uint step = 0u; n < most && step < DEFRAG_WALK_MOST; ++step) {
                const uint tag = ncs_ld(heap, heap_len, at);
                const uint head = at - hdr - ((tag & DEFRAG_SIZE) << shift);
                if ((tag & DEFRAG_IN_USE) != 0u) {
                    used_tag[n] = tag;
                    used_head[n] = head;
                    ++n;
                }
                at = head - hdr;
                if (int(at) < int(first)) break; // (signed on the console, where the forward walk's test is not)
            }
        }
        count[1] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint free_count = count[0];
    const uint used_count = count[1];

    // --- Placing, the part that no order changes. ---
    // The program's search for block i goes up the free list and ends at the first entry whose
    // footer is not before the block (nothing is moved towards the back) or that has room. Room
    // only shrinks while blocks are placed and footers stay, so no entry before the first that
    // has room now can ever take the block: the search proper starts there.
    if (lid < DEFRAG_MOST / 32u) {
        uint room = 0u, foot = 0u;
        for (uint j = lid * 32u; j < min(lid * 32u + 32u, free_count); ++j) {
            room = max(room, defrag_room(free_tag[j]));
            foot = max(foot, free_foot[j]);
        }
        span_room[lid] = room;
        span_foot[lid] = foot;
    }
    for (uint i = lid; i < used_count; i += 128u) { // (the title's own share of the blocks per thread)
        const uint head = used_head[i];
        const uint need = (used_tag[i] & DEFRAG_SIZE) + overhead;
        uint start = DEFRAG_NONE;
        for (uint j = 0u; j < free_count; ++j) {
            if (free_foot[j] >= head) break;
            if (defrag_room(free_tag[j]) >= need) {
                start = j;
                break;
            }
        }
        used_start[i] = start;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Placing (console 0x61c..0x8e4: each thread takes blocks lid, lid + 128, ..., tries the
    // free entries in order and claims room with a compare-and-swap; a wave's 64 threads go
    // through the entries together, the lower lane first at each). One thread, the blocks in the
    // order of wave 0 running before wave 1: blocks 0..63, 128..191, ..., then 64..127, ...
    uint moved = 0u;
    if (lid == 0u) {
        for (uint wave = 0u; wave < 2u; ++wave) {
            for (uint round = wave * 64u; round < used_count; round += 128u) {
                for (uint i = round; i < min(round + 64u, used_count); ++i) {
                    uint j = used_start[i];
                    if (j == DEFRAG_NONE) continue;
                    const uint head = used_head[i];
                    const uint size = used_tag[i] & DEFRAG_SIZE;
                    const uint need = size + overhead;
                    const uint from = head + hdr;
                    uint to = from;
                    while (j < free_count) {
                        const uint span = j >> 5;
                        const uint span_end = min((span + 1u) << 5, free_count);
                        if (span_room[span] < need) {
                            // None of these has room. If one of them is not before the block the
                            // program's search ends at it; else it passes them all.
                            if (span_foot[span] >= head) break;
                            j = span_end;
                            continue;
                        }
                        const bool whole_span = (j & 31u) == 0u;
                        uint room_seen = 0u;
                        bool ended = false;
                        for (; j < span_end; ++j) {
                            const uint foot = free_foot[j];
                            if (foot >= head) {
                                ended = true;
                                break;
                            }
                            const uint tag = free_tag[j];
                            const uint room = defrag_room(tag);
                            if (room >= need) {
                                // Fewer than three units left over: the block takes all of it.
                                const uint rest = room - need;
                                const bool all = rest < 3u;
                                const uint left = all ? room : rest;
                                const uint generation = (tag & DEFRAG_GENERATION) + 0x01000000u;
                                free_tag[j] = (all ? uint(DEFRAG_IN_USE) : 0u) | (generation & DEFRAG_GENERATION) | (left & DEFRAG_SIZE);
                                const uint got = all ? room : size;
                                // The new block's footer: the free block's own, or just under
                                // the header of what is left of it.
                                const uint to_foot = all ? foot : foot - (left << shift) - (hdr << 1);
                                const uint to_tag = generation | (got & DEFRAG_SIZE) | DEFRAG_IN_USE;
                                to = to_foot - (got << shift);
                                // (footer first, then header: the console's order)
                                ncs_st(heap, heap_len, to_foot, to_tag);
                                ncs_st(heap, heap_len, to_foot + 4u, DEFRAG_FOOTER_MARK);
                                ncs_st(heap, heap_len, to - hdr, to_tag);
                                ncs_st(heap, heap_len, to - hdr + 4u, DEFRAG_HEADER_MARK);
                                ended = true;
                                break;
                            }
                            room_seen = max(room_seen, room);
                        }
                        if (ended) break;
                        if (whole_span) span_room[span] = room_seen; // (all 32 looked at: none has more)
                    }
                    if (to != from) {
                        ncs_st(moves, args.len[2], moved * 8u, from);
                        ncs_st(moves, args.len[2], moved * 8u + 4u, to);
                        ++moved;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // --- The tags (console 0x8f8..0x9d4): what is left of each free block into its footer, and
    // each listed block in use's footer tag into its header.
    for (uint j = lid; j < free_count; j += 128u) ncs_st(heap, heap_len, free_foot[j], free_tag[j]);
    for (uint i = lid; i < used_count; i += 128u) ncs_st(heap, heap_len, used_head[i], used_tag[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // --- (console 0x9e8..0xa64) and the footer's tag into the header its size now points back at.
    for (uint j = lid; j < free_count; j += 128u) {
        const uint foot = free_foot[j];
        const uint tag = ncs_ld(heap, heap_len, foot);
        ncs_st(heap, heap_len, foot - hdr - ((tag & DEFRAG_SIZE) << shift), tag);
    }
    // (console 0xa80: thread 0)
    if (lid == 0u) {
        ncs_st(next_args, args.len[1], 0u, moved);
        ncs_st(next_args, args.len[1], 4u, 1u);
        ncs_st(next_args, args.len[1], 8u, 1u);
    }
}
