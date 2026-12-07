// IrradianceCache_RegisterAllocationRequests (e07a678d3f79d4cd), hand-written.
// Sibling of Primary_RegisterAllocationRequests (14264103296aa43a).
// 4x4x4 threadgroup (64 threads = 2 SIMD groups of 32). Each thread checks one voxel in the
// cascaded 3D irradiance cache grid (excluding the inner core of cascades > 0) and reads its
// request marker. Active voxels compact into a request list via one group-wide device atomic add
// and write a distance-and-view-weighted priority-tagged voxel index; inactive voxels write -1
// to the allocation map. Eliminates wave64 emulation (31 barriers & 49 TG atomics -> 2 barriers & 0 TG atomics).
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct _Buf { device uchar *p; ulong tex; ulong meta; };
template <typename T> struct _Tex { ulong va; T t; ulong meta; };
#define _BUF(i) (reinterpret_cast<constant _Buf *>(_rh + ulong(i) * 24ul))
#define _TEX(T, i) (reinterpret_cast<constant _Tex<T> *>(_rh + ulong(i) * 24ul)->t)
typedef texture_buffer<float, access::read_write> _Tbfw;
struct _AB {
    uint ud[8];
};

static inline uint ldc(constant _Buf *b, uint o)
{
    const uint i = o >> 2u;
    return (i < (uint(b->meta) >> 2u)) ? reinterpret_cast<device uint *>(b->p)[i] : 0u;
}

static inline uint atomicAddChecked(constant _Buf *b, uint o, uint val)
{
    const uint aligned = o & ~3u;
    if (ulong(aligned) + 4ul <= ulong(uint(b->meta))) {
        return atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(b->p + aligned),
            val,
            memory_order_relaxed);
    }
    return 0u;
}

static inline float mulz(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

static inline uint consoleDivPrep(uint d)
{
    const float r = 1.0f / float(d);
    const float s = (r == 0.0f) ? 0.0f : 4294966800.0f * r;
    const uint e = uint(s);
    return e + mulhi(e, (0u - d) * e);
}

static inline uint2 consoleDivMod(uint n, uint d, uint e2)
{
    uint q = mulhi(n, e2);
    uint rem = n - q * d;
    if (d <= rem) { rem -= d; q += 1u; }
    if (d <= rem) { q += 1u; }
    return uint2(q, rem);
}

[[kernel]] void main0(
    uint3 _gid [[threadgroup_position_in_grid]],
    uint _lane [[thread_index_in_simdgroup]],
    uint _sg [[simdgroup_index_in_threadgroup]],
    constant uchar *_rh [[buffer(0)]],
    constant uchar *_sh [[buffer(1)]],
    constant _AB &_ab [[buffer(2)]])
{
    threadgroup uint shared[3]; // [0]: sg0 active count, [1]: sg1 active count, [2]: group base offset

    const uint scene = _ab.ud[4];
    const uint frame = _ab.ud[5];

    // Flat thread index 0..63 matching wave64 numbering (two 32-lane SIMD groups).
    const uint t = (_sg << 5u) + _lane;
    const uint lx = t & 3u;
    const uint ly = (t >> 2u) & 3u;
    const uint lz = t >> 4u;

    const uint x = (_gid.x << 2u) + lx;
    const uint y = (_gid.y << 2u) + ly;
    const uint zRaw = (_gid.z << 2u) + lz;

    constant _Buf *bGrid = _BUF((scene + 640u) >> 5u);
    const uint gridXY = ldc(bGrid, 1420u);
    const uint gridZ = ldc(bGrid, 1424u);

    constant _Buf *bCB = _BUF((frame + 160u) >> 5u);
    const uint cascadeStride = ldc(bCB, 20u);

    const uint e2Z = consoleDivPrep(gridZ);
    const uint2 casZ = consoleDivMod(zRaw, gridZ, e2Z);
    const uint cascade = casZ.x;
    const uint z = casZ.y;

    const uint localIdx = (gridZ * y + z) + (gridZ * x) * gridXY;
    const uint voxelIdx = localIdx + cascadeStride * cascade;

    const bool nonNeg = (int(-1) < int(x | y | z));
    bool inShell = nonNeg && (x < gridXY) && (y < gridXY);
    if (inShell && cascade != 0u) {
        const uint qXY = gridXY >> 2u;
        const uint qZ = gridZ >> 2u;
        const bool pastLow = (qXY < x) && (qXY < y) && (qZ < z);
        if (pastLow) {
            const uint hiXY = qXY * 3u - 1u;
            const uint hiZ = qZ * 3u - 1u;
            inShell = (hiXY <= x) || (hiXY <= y) || (hiZ <= z);
        }
    }

    _Tbfw reqBuf = _TEX(_Tbfw, frame >> 5u);
    bool active = false;
    if (inShell) {
        reqBuf.fence();
        const uint marker = as_type<uint>(reqBuf.read(voxelIdx).x);
        active = (marker != 0u);
    }

    // Group-wide compaction across the two 32-lane SIMD groups (2 barriers, 0 TG atomics).
    const uint sgMask = uint(uint64_t(simd_ballot(active)));
    if (_lane == 0u) {
        shared[_sg] = popcount(sgMask);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint count0 = shared[0];
    const uint totalActive = count0 + shared[1];
    if (_sg == 0u && _lane == 0u && totalActive != 0u) {
        shared[2] = atomicAddChecked(_BUF((frame + 96u) >> 5u), 44u, totalActive);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        const uint baseIdx = shared[2];
        const uint myRank = popcount(sgMask & ((1u << _lane) - 1u)) + (_sg != 0u ? count0 : 0u);
        const uint outIdx = baseIdx + myRank;

        // Reconstruct voxel coords from localIdx with exact console division semantics.
        const uint gridZXY = gridZ * gridXY;
        const uint e2XY = consoleDivPrep(gridXY);
        const uint e2ZXY = consoleDivPrep(gridZXY);

        const uint2 dmZ = consoleDivMod(localIdx, gridZ, e2Z);
        const uint rZ = dmZ.y;
        const uint rY = consoleDivMod(dmZ.x, gridXY, e2XY).y;
        const uint qX = consoleDivMod(localIdx, gridZXY, e2ZXY).x;

        const uint casOff = cascade << 4u;
        const uint offBounds = 1428u + casOff;
        const float c0 = as_type<float>(ldc(bGrid, offBounds + 0u));
        const float c1 = as_type<float>(ldc(bGrid, offBounds + 4u));
        const float c2 = as_type<float>(ldc(bGrid, offBounds + 8u));
        const float c3 = as_type<float>(ldc(bGrid, offBounds + 12u));
        const float cZScale = as_type<float>(ldc(bGrid, 1520u + casOff));

        const float invXY = 1.0f / float(gridXY);
        const float invZ = 1.0f / float(gridZ);

        const float ny = fma(mulz(0.5f + float(rY), invXY), 2.0f, -1.0f);
        const float nx = fma(mulz(0.5f + float(qX), invXY), 2.0f, -1.0f);
        const float nz = fma(mulz(0.5f + float(rZ), invZ), 2.0f, -1.0f);

        const float wy = fma(c3, ny, c1);
        const float wx = fma(c3, nx, c0);
        const float wz = fma(cZScale, nz, c2);

        const float d2 = fma(wz, wz, fma(wx, wx, mulz(wy, wy)));
        const float invLen = rsqrt(d2);
        const float dist = sqrt(d2);

        const float dy = mulz(invLen, wy);
        const float dx = mulz(invLen, wx);
        const float dz = mulz(invLen, wz);

        constant _Buf *bCam = _BUF((frame + 128u) >> 5u);
        const float camX = as_type<float>(ldc(bCam, 160u));
        const float camY = as_type<float>(ldc(bCam, 164u));
        const float camZ = as_type<float>(ldc(bCam, 168u));

        const float dotY = mulz(camY, dy);
        const float dotXY = fma(dx, -0.0f - camX, -0.0f - dotY);
        const float dotXYZ = fma(-0.0f - dz, camZ, dotXY);
        const float frontFactor = fma((0.0f < dotXYZ) ? 1.0f : 0.0f, 0.25f, 0.75f);

        const float tNorm = fmin(fmax(mulz(as_type<float>(3145929327u), -250.0f + dist), 0.0f), 1.0f);
        const float p255 = mulz(255.0f, tNorm);
        const uint prio = uint(mulz(p255, frontFactor));
        const uint packed = (prio << 24u) | (voxelIdx & 8388607u);
        const float outVal = as_type<float>(packed);
        _TEX(_Tbfw, (frame + 32u) >> 5u).write(float4(outVal), outIdx);
    } else {
        const float negOne = as_type<float>(0xffffffffu);
        _TEX(_Tbfw, (frame + 64u) >> 5u).write(float4(negOne), voxelIdx);
    }
}
