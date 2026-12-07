// `XH_GPU_RT_FASTMATH=1` only (`rt_common.rs` `fast_source`): put after rt_common.metal's
// `using namespace` lines when the tracer kernels are compiled with fast math. Without the
// switch this text is not part of any kernel.
//
// Fast math lets the compiler assume no value is NaN or infinite, so a float test for them may
// fold to false, and `(a == 0 || b == 0) ? 0 : a * b` may fold to `a * b`. Everything here tests
// the bits as integers instead, which the compiler cannot reason about that way.

static inline bool xh_isnan(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline bool xh_isinf(float x) { return (as_type<uint>(x) & 0x7fffffffu) == 0x7f800000u; }
static inline bool xh_isfinite(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }
static inline bool2 xh_isnan(float2 x) { return (as_type<uint2>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline bool3 xh_isnan(float3 x) { return (as_type<uint3>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline bool4 xh_isnan(float4 x) { return (as_type<uint4>(x) & 0x7fffffffu) > 0x7f800000u; }
static inline bool2 xh_isinf(float2 x) { return (as_type<uint2>(x) & 0x7fffffffu) == 0x7f800000u; }
static inline bool3 xh_isinf(float3 x) { return (as_type<uint3>(x) & 0x7fffffffu) == 0x7f800000u; }
static inline bool4 xh_isinf(float4 x) { return (as_type<uint4>(x) & 0x7fffffffu) == 0x7f800000u; }
static inline bool2 xh_isfinite(float2 x) { return (as_type<uint2>(x) & 0x7f800000u) != 0x7f800000u; }
static inline bool3 xh_isfinite(float3 x) { return (as_type<uint3>(x) & 0x7f800000u) != 0x7f800000u; }
static inline bool4 xh_isfinite(float4 x) { return (as_type<uint4>(x) & 0x7f800000u) != 0x7f800000u; }
#define isnan(x) xh_isnan(x)
#define isinf(x) xh_isinf(x)
#define isfinite(x) xh_isfinite(x)

// A product that can never be 0 times infinity (`fast_source` names it for `x * x` and for a
// nonzero finite constant times anything): plain.
static inline float pmul(float a, float b) { return a * b; }

// A negated comparison `!(a < b)` is true for NaN; fast math may turn it into `a >= b`, which
// is not. `fast_source` writes it `!xh_lt(a, b)`: false when either is NaN, tested on the bits.
// (Integer operands: the comparison as written.)
static inline bool xh_ordered(float a, float b) { return !xh_isnan(a) && !xh_isnan(b); }
static inline bool xh_lt(float a, float b) { return xh_ordered(a, b) && a < b; }
static inline bool xh_le(float a, float b) { return xh_ordered(a, b) && a <= b; }
static inline bool xh_gt(float a, float b) { return xh_ordered(a, b) && a > b; }
static inline bool xh_ge(float a, float b) { return xh_ordered(a, b) && a >= b; }
template <typename T, typename U> static inline enable_if_t<!is_floating_point_v<T> && !is_floating_point_v<U>, bool> xh_lt(T a, U b) { return a < b; }
template <typename T, typename U> static inline enable_if_t<!is_floating_point_v<T> && !is_floating_point_v<U>, bool> xh_le(T a, U b) { return a <= b; }
template <typename T, typename U> static inline enable_if_t<!is_floating_point_v<T> && !is_floating_point_v<U>, bool> xh_gt(T a, U b) { return a > b; }
template <typename T, typename U> static inline enable_if_t<!is_floating_point_v<T> && !is_floating_point_v<U>, bool> xh_ge(T a, U b) { return a >= b; }
