//! What the hand-written tracer kernels of `XH_GPU_RT=metal` share on the host's side: finding
//! the title's resources by the table offsets its programs load them from, and the formats a
//! kernel's texture arguments must have. The Metal side is `rt_common.metal`.

use objc2_metal::{MTLMathMode, MTLPixelFormat, MTLTexture};

use super::exec::Run;
use super::heaps::{self, Use};
use super::{Buffer, Texture};

pub(super) fn is_depth(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::Depth16Unorm
            | MTLPixelFormat::Depth32Float
            | MTLPixelFormat::Depth24Unorm_Stencil8
            | MTLPixelFormat::Depth32Float_Stencil8
    )
}

pub(super) fn is_stencil(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::Stencil8 | MTLPixelFormat::X32_Stencil8 | MTLPixelFormat::X24_Stencil8
    )
}

pub(super) fn is_uint(f: MTLPixelFormat) -> bool {
    is_stencil(f)
        || matches!(
            f,
            MTLPixelFormat::R8Uint
                | MTLPixelFormat::R16Uint
                | MTLPixelFormat::R32Uint
                | MTLPixelFormat::RG8Uint
                | MTLPixelFormat::RG16Uint
                | MTLPixelFormat::RG32Uint
                | MTLPixelFormat::RGBA8Uint
                | MTLPixelFormat::RGBA16Uint
                | MTLPixelFormat::RGBA32Uint
        )
}

pub(super) fn is_sint(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::R8Sint
            | MTLPixelFormat::R16Sint
            | MTLPixelFormat::R32Sint
            | MTLPixelFormat::RG8Sint
            | MTLPixelFormat::RG16Sint
            | MTLPixelFormat::RG32Sint
            | MTLPixelFormat::RGBA8Sint
            | MTLPixelFormat::RGBA16Sint
            | MTLPixelFormat::RGBA32Sint
    )
}

/// The texture the title's view at `handle` is.
pub(super) fn texture(run: &mut Run<'_>, heap: usize, handle: u64) -> Option<Texture> {
    let host = run.host;
    let mirror = heaps::of(host, heap)?;
    let index = mirror.index(handle)?;
    match mirror.sync(host, &mut run.views, (run.epoch, run.frame), index, true)? {
        Use::Texture(t, _)
        | Use::DepthTwinUav(_, t)
        | Use::Typed(_, t, _)
        | Use::ArenaTyped(t, _) => Some(t),
        Use::Buffer(..) | Use::ArenaBuffer | Use::ResidentTexture => None,
    }
}

/// The title memory of the buffer view at `handle`, at least `least` bytes of it.
pub(super) fn buffer(
    run: &mut Run<'_>,
    handle: u64,
    least: usize,
    writes: bool,
) -> Option<(Buffer, usize)> {
    let host = run.host;
    let (at, len) = heaps::buffer_range(handle)?;
    let v = run
        .views
        .of(host, at as usize, (len as usize).max(least), writes)?;
    Some((v.buffer, v.offset))
}

pub(super) fn peek(at: u64, words: &mut [u32]) -> bool {
    let mut bytes = vec![0u8; words.len() * 4];
    if at == 0 || !crate::null::read_into(at as *const u8, &mut bytes) {
        return false;
    }
    for (w, b) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *w = u32::from_le_bytes(b.try_into().unwrap());
    }
    true
}

/// What the title put in a descriptor slot and the host texture a kernel gets for it: the
/// view (its resource), the texture's address, its parent's if it is a view of another, its
/// format and size. For lines that say whether two programs see the same image.
pub(super) fn describe(run: &mut Run<'_>, heap: usize, handle: u64) -> String {
    let view = crate::descriptor::view(handle);
    match texture(run, heap, handle) {
        Some(t) => {
            let parent = t
                .parentTexture()
                .map_or(std::ptr::null(), |p| objc2::rc::Retained::as_ptr(&p));
            format!(
                "{view:x?} -> texture {:p} (of {parent:p}) {:?} {}x{}",
                objc2::rc::Retained::as_ptr(&t.0),
                t.pixelFormat(),
                t.width(),
                t.height()
            )
        }
        None => format!("{view:x?} -> no texture"),
    }
}

/// The sun-shadow ray kernels' images at their last dispatch (by kernel), and what the
/// title's raster shadow kernels read as the rays' result (`CS_ShadowRenderTiled*`: t266 at
/// table 0 byte 0x6e0, the half-resolution depth t267 at 0x6a0;
/// `analysis/decoded/work-rt/sun-shadow-ray-tiles-flow.md`): said when either changes, a few
/// times a run. One line answers whether the raster kernels read the image the rays wrote.
pub(super) static SUN_RAYS: std::sync::Mutex<std::collections::BTreeMap<&'static str, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

pub(super) fn note_sun_rays(
    run: &mut Run<'_>,
    heap: usize,
    kernel: &'static str,
    u44: u64,
    history: u64,
    previous_depth: u64,
) {
    let line = format!(
        "u44 {}; history t366 {}; previous depth t365 {}",
        describe(run, heap, u44),
        describe(run, heap, history),
        describe(run, heap, previous_depth)
    );
    SUN_RAYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(kernel, line);
}

pub(super) fn note_raster_shadow(run: &mut Run<'_>, heap: usize, hash: &str, table0: u64) {
    static SAID: std::sync::Mutex<(String, u32)> = std::sync::Mutex::new((String::new(), 0));
    let rays = SUN_RAYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join(" | ");
    let line = format!(
        "reads rays t266 {}; half depth t267 {}; RAY KERNELS: {rays}",
        describe(run, heap, table0 + 0x6e0),
        describe(run, heap, table0 + 0x6a0)
    );
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.0 != line && said.1 < 12 {
        eprintln!(
            "[xhost] rt-metal: sun shadow images, frame {}, raster kernel {hash} {line}",
            run.frame
        );
        said.0 = line;
        said.1 += 1;
    }
}

/// `XH_GPU_RT_FASTMATH=1`: the hand-written tracer kernels compile with `MTLMathMode::Fast`
/// and the text `fast_source` makes of them. Off (the default): `MTLMathMode::Safe` and the
/// source as written, as before.
pub(super) fn fast_math() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_RT_FASTMATH").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] rt-metal: XH_GPU_RT_FASTMATH=1: the tracer kernels compile with fast math (NaN and infinity tested on the bits, zero-wins products kept)");
        }
        on
    })
}

/// The math mode and the source a tracer kernel compiles with. With the switch off: `Safe` and
/// `source` itself. On: `Fast` and `fast_source(source)`; a source the rewrite refuses compiles
/// as before (`Safe`, as written), and the refusal is said once a kernel with what it found.
pub(super) fn prepare(source: &str) -> (MTLMathMode, std::borrow::Cow<'_, str>) {
    if !fast_math() {
        return (MTLMathMode::Safe, std::borrow::Cow::Borrowed(source));
    }
    match fast_source(source) {
        Ok((text, counts)) => {
            static SAID: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if !said.contains(&source.len()) {
                said.push(source.len());
                eprintln!(
                    "[xhost] rt-metal: fast math: {} bytes of kernel source: {counts}",
                    source.len()
                );
            }
            (MTLMathMode::Fast, std::borrow::Cow::Owned(text))
        }
        Err(found) => {
            eprintln!(
                "[xhost] rt-metal: XH_GPU_RT_FASTMATH refused for a kernel of {} bytes, compiled safe as before: {found}",
                source.len()
            );
            (MTLMathMode::Safe, std::borrow::Cow::Borrowed(source))
        }
    }
}

/// rt_common.metal's zero-wins product as written (Safe mode).
const LMUL_SAFE: &str = "static inline float lmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }";
/// The same under fast math: the zero tests on the bits (a test for +0 or -0), and the product's
/// bits kept or cleared by an integer mask, which the compiler can neither fold into `a * b` nor
/// fuse with a following add: the result is the safe form's, bit for bit, for every input.
const LMUL_FAST: &str = "static inline float lmul(float a, float b) { uint keep = ((as_type<uint>(a) << 1) == 0u || (as_type<uint>(b) << 1) == 0u) ? 0u : 0xffffffffu; return as_type<float>(as_type<uint>(a * b) & keep); }";
/// rt_common.metal's v_cvt_u32_f32 as written: NaN goes to 0 through `clamp`'s NaN rule, which
/// fast math does not keep.
const CVT_U32_SAFE: &str =
    "static inline uint cvt_u32(float x) { return uint(clamp(x, 0.0f, 4294967040.0f)); }";
const CVT_U32_FAST: &str = "static inline uint cvt_u32(float x) { return xh_isnan(x) ? 0u : uint(clamp(x, 0.0f, 4294967040.0f)); }";
/// Where the fast prelude goes: after rt_common.metal's `using namespace` lines.
const ANCHOR: &str = "using namespace metal::raytracing;\n";

/// What [`fast_source`] did to one source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FastCounts {
    /// `lmul` calls kept (the bit-tested zero-wins form).
    pub kept: usize,
    /// `lmul(x, x)` made plain.
    pub squares: usize,
    /// `lmul` of a nonzero finite constant made plain.
    pub constants: usize,
    /// `!(a < b)` and its kin written NaN-safe.
    pub negated: usize,
}

impl std::fmt::Display for FastCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} zero-wins products kept, {} squares and {} constant products plain, {} negated comparisons NaN-safe",
            self.kept, self.squares, self.constants, self.negated
        )
    }
}

/// The source of a tracer kernel (rt_common.metal followed by the kernel's own) for fast math:
/// 1. `rt_fastmath.metal` after rt_common.metal's `using namespace` lines (NaN and infinity
///    tests on the bits, by macro over `isnan`, `isinf`, `isfinite`);
/// 2. `lmul` and `cvt_u32` replaced by forms that stay exact under fast math;
/// 3. `lmul(a, b)` that can never be 0 times infinity written `pmul` (a plain product): `x * x`
///    (the same expression twice) and a nonzero finite constant (a literal or a `#define`d
///    `fc(0x...u)` / `fconst(0x...u)`) times anything; the plain product differs from the
///    zero-wins one only in the sign of a zero result, which fast math does not keep anyway;
/// 4. `!(a OP b)` with one comparison and no nested parentheses written `!xh_OP(a, b)`.
///
/// Err: what was not found where it was expected.
pub(super) fn fast_source(source: &str) -> Result<(String, FastCounts), String> {
    let at = source
        .find(ANCHOR)
        .ok_or("no `using namespace metal::raytracing;` line")?
        + ANCHOR.len();
    for (what, n) in [
        ("lmul", source.matches(LMUL_SAFE).count()),
        ("cvt_u32", source.matches(CVT_U32_SAFE).count()),
    ] {
        if n != 1 {
            return Err(format!(
                "{n} definitions of {what} in today's form, 1 expected"
            ));
        }
    }
    let mut text = String::with_capacity(source.len() + 4096);
    text.push_str(&source[..at]);
    text.push_str(include_str!("rt_fastmath.metal"));
    text.push_str(&source[at..].replacen(LMUL_SAFE, LMUL_FAST, 1).replacen(
        CVT_U32_SAFE,
        CVT_U32_FAST,
        1,
    ));
    let constants = float_defines(&text);
    let mut counts = FastCounts::default();
    let text = rewrite_lmul(&text, &constants, &mut counts);
    let text = rewrite_negated(&text, &mut counts);
    Ok((text, counts))
}

/// `#define NAME fc(0x...u)` / `fconst(0x...u)` / a float literal, with nonzero finite values.
fn float_defines(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        if words.next() != Some("#define") {
            continue;
        }
        let (Some(name), Some(value)) = (words.next(), words.next()) else {
            continue;
        };
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            continue;
        }
        if constant_value(value).is_some_and(|v| v != 0.0 && v.is_finite()) {
            names.push(name.to_owned());
        }
    }
    names
}

/// The value of `fc(0x...u)`, `fconst(0x...u)` or a float literal (`2.0f`, `-0.5`, `1e-4f`).
fn constant_value(text: &str) -> Option<f32> {
    let t = text.trim();
    for f in ["fc(", "fconst("] {
        if let Some(hex) = t.strip_prefix(f).and_then(|r| r.strip_suffix(')')) {
            let hex = hex.trim().strip_prefix("0x")?.trim_end_matches(['u', 'U']);
            return u32::from_str_radix(hex, 16).ok().map(f32::from_bits);
        }
    }
    let lit = t.strip_suffix('f').unwrap_or(t);
    // (a float literal: digits with a point or an exponent; an integer is not a float here)
    if lit.contains(['.', 'e', 'E'])
        && lit
            .bytes()
            .all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b))
    {
        lit.parse::<f32>().ok()
    } else {
        None
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The text of a call's two arguments: `open` is the index just after `(`. Returns the first
/// argument's range, the second's, and the index of the closing `)`.
fn two_args(text: &[u8], open: usize) -> Option<((usize, usize), (usize, usize), usize)> {
    let (mut depth, mut comma) = (0i32, None);
    for (i, &b) in text.iter().enumerate().skip(open) {
        match b {
            b'(' | b'[' => depth += 1,
            b')' | b']' if depth > 0 => depth -= 1,
            b')' => return comma.map(|c| ((open, c), (c + 1, i), i)),
            b',' if depth == 0 => {
                if comma.is_some() {
                    return None;
                }
                comma = Some(i);
            }
            b';' | b'{' | b'}' => return None,
            _ => {}
        }
    }
    None
}

fn rewrite_lmul(text: &str, constants: &[String], counts: &mut FastCounts) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut i = 0;
    while let Some(k) = text[i..].find("lmul(") {
        let at = i + k;
        i = at + 5;
        if at > 0 && is_ident(bytes[at - 1]) {
            continue;
        }
        let Some(((a0, a1), (b0, b1), _)) = two_args(bytes, at + 5) else {
            continue;
        };
        let (a, b) = (text[a0..a1].trim(), text[b0..b1].trim());
        // (the definition itself: `float a, float b`)
        if a.starts_with("float ") {
            continue;
        }
        let simple = |s: &str| !s.is_empty() && s.bytes().all(|c| is_ident(c) || c == b'.');
        let constant = |s: &str| {
            constants.iter().any(|c| c == s)
                || constant_value(s).is_some_and(|v| v != 0.0 && v.is_finite())
        };
        if simple(a) && a == b {
            counts.squares += 1;
        } else if constant(a) || constant(b) {
            counts.constants += 1;
        } else {
            counts.kept += 1;
            continue;
        }
        out.push_str(&text[from..at]);
        out.push_str("pmul(");
        from = at + 5;
    }
    out.push_str(&text[from..]);
    out
}

fn rewrite_negated(text: &str, counts: &mut FastCounts) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut i = 0;
    while let Some(k) = text[i..].find("!(") {
        let at = i + k;
        i = at + 2;
        // (`!(` inside a comment is left alone: the line's text before it holds `//`)
        let line_start = text[..at].rfind('\n').map_or(0, |n| n + 1);
        if text[line_start..at].contains("//") {
            continue;
        }
        let Some(close) = text[at + 2..].find([')', '(']).map(|n| at + 2 + n) else {
            continue;
        };
        if bytes[close] != b')' {
            continue;
        }
        let inner = &text[at + 2..close];
        if inner.contains("&&")
            || inner.contains("||")
            || inner.contains('?')
            || inner.contains(',')
            || inner.contains("<<")
            || inner.contains(">>")
            || inner.contains("->")
            || inner.contains("==")
            || inner.contains("!=")
        {
            continue;
        }
        let ops: Vec<(usize, &str)> = ["<=", ">=", "<", ">"]
            .iter()
            .flat_map(|op| inner.match_indices(op).map(|(p, o)| (p, o)))
            .collect();
        // (one comparison: `<=` also matches `<` at the same place)
        let mut places: Vec<usize> = ops.iter().map(|(p, _)| *p).collect();
        places.sort_unstable();
        places.dedup();
        if places.len() != 1 {
            continue;
        }
        let p = places[0];
        let op = if inner[p..].starts_with("<=") {
            ("<=", "xh_le")
        } else if inner[p..].starts_with(">=") {
            (">=", "xh_ge")
        } else if inner[p..].starts_with('<') {
            ("<", "xh_lt")
        } else {
            (">", "xh_gt")
        };
        let (lhs, rhs) = (inner[..p].trim(), inner[p + op.0.len()..].trim());
        if lhs.is_empty() || rhs.is_empty() {
            continue;
        }
        out.push_str(&text[from..at]);
        out.push_str(&format!("!{}({lhs}, {rhs})", op.1));
        from = close + 1;
        i = close + 1;
        counts.negated += 1;
    }
    out.push_str(&text[from..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tracer's source as its module builds it (rt_common.metal followed by its own).
    fn sources() -> Vec<(&'static str, String)> {
        let common = include_str!("rt_common.metal");
        vec![
            (
                "collision",
                format!("{common}{}", include_str!("rt_collision.metal")),
            ),
            (
                "distant_shadow_32",
                format!("{common}{}", include_str!("rt_distant_shadow_32.metal")),
            ),
            (
                "distant_shadow_leak_plug",
                format!(
                    "{common}#define LEAK_PLUG 1\n{}",
                    include_str!("rt_distant_shadow_32.metal")
                ),
            ),
            (
                "distant_shadow_upsample",
                format!(
                    "{common}{}",
                    include_str!("rt_distant_shadow_upsample.metal")
                ),
            ),
            (
                "distant_shadow_leak_plug_upsample",
                format!(
                    "{common}#define LEAK_PLUG 1\n{}",
                    include_str!("rt_distant_shadow_upsample.metal")
                ),
            ),
            (
                "gather_vbuffer",
                format!("{common}{}", include_str!("rt_gather_vbuffer.metal")),
            ),
            (
                "reflection_shadows",
                format!("{common}{}", include_str!("rt_reflection_shadows.metal")),
            ),
            (
                "screen_probes",
                format!("{common}{}", include_str!("rt_screen_probes.metal")),
            ),
            (
                "shadow_rays",
                format!("{common}{}", include_str!("rt_shadow_rays.metal")),
            ),
            (
                "vbuffer",
                format!("{common}{}", include_str!("rt_vbuffer.metal")),
            ),
        ]
    }

    /// The rewrite takes every tracer's source, keeps every `lmul` it does not make plain, and
    /// leaves no `isnan`/`isinf`/`isfinite` to the compiler's float rules. With
    /// `XH_RT_FASTMATH_DUMP=<dir>` it also writes both texts, for compiling them offline.
    #[test]
    fn fast_source_takes_every_tracer() {
        let dump = std::env::var_os("XH_RT_FASTMATH_DUMP").map(std::path::PathBuf::from);
        for (name, source) in sources() {
            let (text, counts) = fast_source(&source).unwrap_or_else(|e| panic!("{name}: {e}"));
            let calls = |t: &str, f: &str| {
                t.match_indices(f)
                    .filter(|(i, _)| *i == 0 || !is_ident(t.as_bytes()[i - 1]))
                    .count()
            };
            // (the definition of lmul and the kept calls; pmul: its definition and the plain ones)
            assert_eq!(
                calls(&source, "lmul("),
                calls(&text, "lmul(") + counts.squares + counts.constants,
                "{name}"
            );
            assert_eq!(
                calls(&text, "pmul("),
                1 + counts.squares + counts.constants,
                "{name}"
            );
            assert!(text.contains("#define isnan(x) xh_isnan(x)"), "{name}");
            eprintln!("{name}: {counts}");
            if let Some(dir) = &dump {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(dir.join(format!("{name}.safe.metal")), &source).unwrap();
                std::fs::write(dir.join(format!("{name}.fast.metal")), &text).unwrap();
            }
        }
    }

    #[test]
    fn plain_only_where_zero_times_infinity_cannot_be() {
        let constants = vec!["C_3".to_owned()];
        let mut c = FastCounts::default();
        let t = rewrite_lmul(
            "a = lmul(x, x) + lmul(C_3, y) + lmul(2.0f, y) + lmul(y, 0.0f) + lmul(r, dz) + lmul(lmul(s, m.x), g) + lmul(d.x, d.x) + lmul(f(x), f(x));",
            &constants,
            &mut c,
        );
        assert_eq!(
            t,
            "a = pmul(x, x) + pmul(C_3, y) + pmul(2.0f, y) + lmul(y, 0.0f) + lmul(r, dz) + lmul(lmul(s, m.x), g) + pmul(d.x, d.x) + lmul(f(x), f(x));"
        );
        assert_eq!(
            c,
            FastCounts {
                kept: 5,
                squares: 2,
                constants: 2,
                negated: 0
            }
        );
        assert_eq!(
            float_defines(
                "#define C_3 fconst(0x40400000u) // 3\n#define C_0 fc(0x00000000u)\n#define C_INF fc(0x7f800000u)\n#define N 4\n#define H 0.5f\n"
            ),
            vec!["C_3".to_owned(), "H".to_owned()]
        );
    }

    #[test]
    fn negated_comparisons_nan_safe() {
        let mut c = FastCounts::default();
        let t = rewrite_negated(
            "if (!(t >= 0.0f) || !(t < tmax)) x = !(a <= b) ? 1 : 0; y = !(f(a) < b); z = !(p && q); w = !(u >> 2 < v); // !(k < 1)\n",
            &mut c,
        );
        assert_eq!(
            t,
            "if (!xh_ge(t, 0.0f) || !xh_lt(t, tmax)) x = !xh_le(a, b) ? 1 : 0; y = !(f(a) < b); z = !(p && q); w = !(u >> 2 < v); // !(k < 1)\n"
        );
        assert_eq!(c.negated, 3);
    }

    #[test]
    fn values_of_constants() {
        assert_eq!(constant_value("fc(0x3e800000u)"), Some(0.25));
        assert_eq!(constant_value("fconst(0xc30c0000u)"), Some(-140.0));
        assert_eq!(constant_value("-0.5f"), Some(-0.5));
        assert_eq!(constant_value("4"), None);
        assert_eq!(constant_value("1.0f / x"), None);
    }
}
