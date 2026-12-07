// Direct bind, stage 3 (`XH_GPU_DIRECT_BIND=stage3`): how a hand-written kernel that picks views
// by their index in the title's view heap reads the title's OWN records, in place of the host's
// copy of the heap (`heaps::Mirror`, 24 bytes a slot). `direct::kernel_source` puts
// `#define XH_DIRECT_HEAP 1` and this text before the kernel's source; without the define a
// kernel is compiled as before, against the copy.
//
// The kernel is given the ROOT BLOCK where it was given the copy (40 bytes, the block a
// translated direct-bind program has at buffer 0: `draw.rs`, `victory_shader::emit::direct`):
// the GPU's address of the title's view heap (32-byte records, slot i at byte 32 * i), of the
// page table (the GPU's address of each 64 KiB page of title memory), of the texture table (16
// bytes a view id: the texture, its least level, flags), the first page, and the host's zeros.
// A record's dwords: 0 the tag; 3 kind (1 buffer, 2 texture) | flags | format << 8;
// 4 a buffer's address (low half) or a texture view's id; 5 in its high half a typed buffer
// view's id; 6 the length in bytes; 7 a buffer view's page-table entry.
//
// `XhHeap[i]` gives the slot as the copy had it, field for field, so a kernel's body stays as
// written:
//   a texture view (made):       no buffer; the texture; the least level (float bits)
//   a typed buffer view (made):  the memory; its texture-buffer object; length | first << 32 | 1 << 63
//   a plain buffer view:         the memory; no texture (a null handle); the length
//   anything else (no record, a null view, memory not mapped, a texture not made yet):
//                                the zeros; the null texture; 0
#include <metal_stdlib>
using namespace metal;

struct XhRoot { ulong heap; ulong pages; ulong tex; ulong page0; ulong null; };              // 40 bytes
struct XhRec { uint tag; uint h1; uint h2; uint d3; uint d4; uint d5; uint len; uint d7; };   // 32 bytes
struct XhTexRaw { ulong resource; uint low; uint flags; };                                   // 16 bytes
template <typename T> struct XhTexE { T t; uint low; uint flags; };                          // the same 16 bytes
// A slot's three words: the buffer's address for the GPU (0: a texture's slot), where the
// slot's texture handle is to be read from, and the metadata word.
struct XhSlot { ulong gpu; ulong tex; ulong meta; };
static inline XhSlot xh_slot(const device uchar *root, uint i) {
    const device XhRoot *r = reinterpret_cast<const device XhRoot *>(root);
    const device XhRec *c = reinterpret_cast<const device XhRec *>(r->heap + ulong(i) * 32ul);
    uint d3 = c->d3;
    // (bit 5: a null view, which the copy gave its null entry)
    uint kind = (c->tag == 0x45495676u && (d3 & 32u) == 0u) ? (d3 & 15u) : 0u;
    bool isbuf = kind == 1u, istex = kind == 2u;
    // (what is no buffer view reads the entry never filled)
    ulong entry = reinterpret_cast<const device ulong *>(r->pages)[isbuf ? c->d7 : 2097151u];
    bool buf = isbuf && entry != 0ul;
    bool typed = buf && (d3 & 0xff00u) != 0u;
    uint id = istex ? c->d4 : (typed ? c->d5 >> 16 : 0u);
    const device XhTexRaw *t0 = reinterpret_cast<const device XhTexRaw *>(r->tex);
    const device XhTexRaw *t = t0 + (id & 131071u);
    // (an id whose entry still reads the null texture: the view is not made, or held back)
    bool made = (istex || typed) && t->resource != t0->resource;
    bool tex = istex && made;
    typed = typed && made;
    XhSlot s;
    s.gpu = tex ? 0ul : (buf ? entry + ulong(c->d4 & 65535u) : r->null);
    s.tex = (tex || typed) ? ulong(r->tex) + ulong(id & 131071u) * 16ul : (buf ? r->null : ulong(r->tex));
    s.meta = tex ? ulong(t->low) : (buf ? (ulong(c->len) | (typed ? (ulong(t->flags & 255u) << 32) | (1ul << 63) : 0ul)) : 0ul);
    return s;
}

// The heap type of a kernel: `Heap` stands where the kernel had a pointer to its entries
// (`Entry`: a first field of type `BufT`, a texture of type `TexT`, the metadata word; the
// field names are the kernel's). `heap.tex_as<T>(i)` is slot i's texture handle read as a
// texture of another type (a 1D texture, a texture buffer).
#define XH_HEAP_TYPE(Heap, Entry, BufT, bufF, TexT, texF, metaF) \
struct Entry { BufT bufF; TexT texF; ulong metaF; }; \
struct Heap { \
    const device uchar *root; \
    Entry operator[](uint i) const thread { \
        XhSlot s = xh_slot(root, i); \
        return Entry{(BufT)s.gpu, reinterpret_cast<const device XhTexE<TexT> *>(s.tex)->t, s.meta}; \
    } \
    template <typename T> T tex_as(uint i) const thread { return reinterpret_cast<const device XhTexE<T> *>(xh_slot(root, i).tex)->t; } \
};
// A kernel's heap parameter and, first in its body, the heap made from it.
#define XH_HEAP_PARAM(Heap, name) const device uchar *name##_root
#define XH_HEAP_LOCAL(Heap, name) Heap name{name##_root};
