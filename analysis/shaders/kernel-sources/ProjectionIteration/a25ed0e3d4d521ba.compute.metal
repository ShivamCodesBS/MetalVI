// ProjectionIteration (a25ed0e3d4d521ba), hand-written.
// One Jacobi step of a 3D pressure solve: for voxel p = 4*group + thread + 1, the new pressure is
// (sum of the six neighbours' pressure - h^2 * divergence) / 6, a NaN neighbour taking the centre's
// value, and a NaN centre leaving the output untouched. The group stages its 6x6x6 block of pressure
// (4x4x4 plus a one-voxel border) in group memory as the translated function does, the same texels at
// the same coordinates, behind ONE barrier (the translated function: six). See ProjectionIteration.md.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture3d<float, access::read_write> _T3fw;
struct _AB {
    uint ud[8];
};

// A neighbour's pressure, or the centre's where the neighbour is NaN (the console's class test).
static inline float orCentre(float n, float c) { return isnan(n) ? c : n; }

[[kernel]] void main0(
    uint3 _lid [[thread_position_in_threadgroup]],
    uint3 _gid [[threadgroup_position_in_grid]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup float block[6][6][6];   // [x][y][z], voxel (4g + i) at index i, i = 0..5

    const uint table = _ab.ud[5];
    _T3fw texIn = _TEX(_T3fw, (table + 64u) >> 5u);    // .x pressure, .y divergence
    _T3fw texOut = _TEX(_T3fw, (table + 32u) >> 5u);   // .x .z .w new pressure, .y kept

    const uint3 l = _lid;
    const uint3 base = _gid << 2u;                      // the block's corner voxel (index 0)
    const uint3 p = base + l + 1u;
    const float2 centre = texIn.read(p, 0u).xy;
    block[l.x + 1u][l.y + 1u][l.z + 1u] = centre.x;

    // The border: threads with y = 0..3 fill the faces x- / x+ / y- / y+ (4x4 each, indexed by the
    // thread's other two coordinates), threads with z = 0, 1 the faces z- / z+.
    {
        uint3 q;   // block index of the border voxel this thread fills
        if (l.y < 2u) {
            q = uint3(l.x + 1u, l.y == 0u ? 0u : 5u, l.z + 1u);
        } else {
            q = uint3(l.y == 2u ? 0u : 5u, l.x + 1u, l.z + 1u);
        }
        block[q.x][q.y][q.z] = texIn.read(base + q, 0u).x;
    }
    if (l.z < 2u) {
        const uint3 q = uint3(l.x + 1u, l.y + 1u, l.z == 0u ? 0u : 5u);
        block[q.x][q.y][q.z] = texIn.read(base + q, 0u).x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float c = centre.x;
    if (isnan(c)) {
        return;
    }
    const uint3 b = l + 1u;
    const float xm = orCentre(block[b.x - 1u][b.y][b.z], c);
    const float xp = orCentre(block[b.x + 1u][b.y][b.z], c);
    const float ym = orCentre(block[b.x][b.y - 1u][b.z], c);
    const float yp = orCentre(block[b.x][b.y + 1u][b.z], c);
    const float zm = orCentre(block[b.x][b.y][b.z - 1u], c);
    const float zp = orCentre(block[b.x][b.y][b.z + 1u], c);

    // Cell size from the constant buffer, dword 42, read as the checked load reads it.
    constant _Buf *cb = _BUF(table >> 5u);
    const float h = (uint(cb->meta) >> 2u) > 42u ? reinterpret_cast<device float *>(cb->p)[42] : 0.0f;
    const float h2 = h * h;   // the console's zero-wins form gives the same: only h = +-0 differs, to +0 both ways

    const float sum = ((((xp + xm) + yp) + ym) + zp) + zm;
    const float r = fma(-0.0f - h2, centre.y, sum);
    const float q = (r == 0.0f) ? 0.0f : 0.16666667f * r;
    const float keptY = texOut.read(p, 0u).y;
    texOut.write(float4(q, keptY, q, q), p);
}
