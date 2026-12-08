//! DXGI format numbers (as the title's descriptions carry them, console
//! additions included) as Metal pixel formats.
//!
//! Apple GPUs take the block-compressed formats natively
//! (`supportsBCTextureCompression`, checked when the device is made), so a
//! detiled BCn texture uploads as it is. What Metal lacks gets a stand-in
//! whose memory layout differs from the title's ([`Format::exact`] false):
//! such a texture can be rendered to and sampled, but not filled from title
//! memory without a conversion nobody wrote yet.

use objc2_metal::MTLPixelFormat as P;

/// What a host texture of this kind is to Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    Color,
    /// Block compressed (4x4 texel blocks).
    Block,
    Depth,
    DepthStencil,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Format {
    pub(crate) metal: P,
    pub(crate) class: Class,
    /// Whether the Metal format stores texels as the DXGI one does, so that
    /// title memory uploads without conversion.
    pub(crate) exact: bool,
    /// The DXGI format is typeless: views name the real one, and the host
    /// texture is made so that it can be viewed in another format.
    pub(crate) typeless: bool,
}

const fn color(metal: P) -> Option<Format> {
    Some(Format { metal, class: Class::Color, exact: true, typeless: false })
}
const fn typeless(metal: P) -> Option<Format> {
    Some(Format { metal, class: Class::Color, exact: true, typeless: true })
}
const fn block(metal: P, typeless: bool) -> Option<Format> {
    Some(Format { metal, class: Class::Block, exact: true, typeless })
}
const fn stand_in(metal: P, class: Class) -> Option<Format> {
    Some(Format { metal, class, exact: false, typeless: false })
}

/// The Metal format of a texture whose description names DXGI format
/// `dxgi`; `depth` says the resource is a depth buffer (its typeless
/// formats then are depth formats, not colour ones).
///
/// `None`: 96-bit RGB, 1-bit, packed 4:2:2 and video formats, and the
/// console's 189-191, which Metal has nothing for and the title has not
/// been seen to use.
pub(crate) fn of(dxgi: u32, depth: bool) -> Option<Format> {
    use Class::{Depth, DepthStencil};
    let depth_format = |metal, exact| Some(Format { metal, class: Depth, exact, typeless: false });
    match dxgi {
        // 32-bit depth, typeless or as depth; as colour below.
        39 | 40 if depth => depth_format(P::Depth32Float, true),
        41 if depth => depth_format(P::Depth32Float, true),
        53 | 55 if depth => depth_format(P::Depth16Unorm, true),
        55 => depth_format(P::Depth16Unorm, true),
        40 => depth_format(P::Depth32Float, true),
        // 32-bit depth with stencil: the same planes.
        19..=22 => Some(Format { metal: P::Depth32Float_Stencil8, class: DepthStencil, exact: true, typeless: false }),
        // 24-bit depth with stencil does not exist on Apple GPUs, nor the
        // console's 16-bit depth with stencil: 32-bit float depth stands in.
        44..=47 | 118..=120 => stand_in(P::Depth32Float_Stencil8, DepthStencil),

        1 => typeless(P::RGBA32Float),
        2 => color(P::RGBA32Float),
        3 => color(P::RGBA32Uint),
        4 => color(P::RGBA32Sint),
        9 => typeless(P::RGBA16Float),
        10 => color(P::RGBA16Float),
        11 => color(P::RGBA16Unorm),
        12 => color(P::RGBA16Uint),
        13 => color(P::RGBA16Snorm),
        14 => color(P::RGBA16Sint),
        15 => typeless(P::RG32Float),
        16 => color(P::RG32Float),
        17 => color(P::RG32Uint),
        18 => color(P::RG32Sint),
        23 => typeless(P::RGB10A2Unorm),
        24 => color(P::RGB10A2Unorm),
        25 => color(P::RGB10A2Uint),
        26 => color(P::RG11B10Float),
        27 => typeless(P::RGBA8Unorm),
        28 => color(P::RGBA8Unorm),
        29 => color(P::RGBA8Unorm_sRGB),
        30 => color(P::RGBA8Uint),
        31 => color(P::RGBA8Snorm),
        32 => color(P::RGBA8Sint),
        33 => typeless(P::RG16Float),
        34 => color(P::RG16Float),
        35 => color(P::RG16Unorm),
        36 => color(P::RG16Uint),
        37 => color(P::RG16Snorm),
        38 => color(P::RG16Sint),
        39 => typeless(P::R32Float),
        41 => color(P::R32Float),
        42 => color(P::R32Uint),
        43 => color(P::R32Sint),
        48 => typeless(P::RG8Unorm),
        49 => color(P::RG8Unorm),
        50 => color(P::RG8Uint),
        51 => color(P::RG8Snorm),
        52 => color(P::RG8Sint),
        53 => typeless(P::R16Float),
        54 => color(P::R16Float),
        56 => color(P::R16Unorm),
        57 => color(P::R16Uint),
        58 => color(P::R16Snorm),
        59 => color(P::R16Sint),
        60 => typeless(P::R8Unorm),
        61 => color(P::R8Unorm),
        62 => color(P::R8Uint),
        63 => color(P::R8Snorm),
        64 => color(P::R8Sint),
        65 => color(P::A8Unorm),
        67 => color(P::RGB9E5Float),
        70 => block(P::BC1_RGBA, true),
        71 => block(P::BC1_RGBA, false),
        72 => block(P::BC1_RGBA_sRGB, false),
        73 => block(P::BC2_RGBA, true),
        74 => block(P::BC2_RGBA, false),
        75 => block(P::BC2_RGBA_sRGB, false),
        76 => block(P::BC3_RGBA, true),
        77 => block(P::BC3_RGBA, false),
        78 => block(P::BC3_RGBA_sRGB, false),
        79 => block(P::BC4_RUnorm, true),
        80 => block(P::BC4_RUnorm, false),
        81 => block(P::BC4_RSnorm, false),
        82 => block(P::BC5_RGUnorm, true),
        83 => block(P::BC5_RGUnorm, false),
        84 => block(P::BC5_RGSnorm, false),
        // The 16-bit packed formats: the same bits per channel; the channel
        // order inside the word is to be checked once something samples one
        // (shortcut: not verified against a sampled texel).
        85 => color(P::B5G6R5Unorm),
        86 => color(P::BGR5A1Unorm),
        115 => color(P::ABGR4Unorm),
        87 => color(P::BGRA8Unorm),
        // No alpha channel in the title's format: Metal keeps one, and what
        // reads it must take it as one.
        88 => color(P::BGRA8Unorm),
        90 => typeless(P::BGRA8Unorm),
        91 => color(P::BGRA8Unorm_sRGB),
        92 => typeless(P::BGRA8Unorm),
        93 => color(P::BGRA8Unorm_sRGB),
        94 => block(P::BC6H_RGBUfloat, true),
        95 => block(P::BC6H_RGBUfloat, false),
        96 => block(P::BC6H_RGBFloat, false),
        97 => block(P::BC7_RGBAUnorm, true),
        98 => block(P::BC7_RGBAUnorm, false),
        99 => block(P::BC7_RGBAUnorm_sRGB, false),
        // The console's 10-bit float colour with 2-bit alpha (7e3 and 6e4):
        // 16-bit float has the range and more precision.
        116 | 117 => stand_in(P::RGBA16Float, Class::Color),
        _ => None,
    }
}

/// Backing Metal format for a texture given its DXGI format and creation flags.
///
/// Non-depth `DXGI_FORMAT_R32_TYPELESS` (`39`) created with `UNORDERED_ACCESS`
/// and single-sample colour storage is backed by `MTLPixelFormat::R32Uint`
/// instead of `R32Float` so Metal permits `MTLTextureUsage::ShaderAtomic` on
/// the backing texture (required for 3D `image_atomic_*` across slices > 0 on
/// Apple Silicon) while `MTLTextureUsage::PixelFormatView` still allows
/// `R32Float`, `R32Uint`, and `R32Sint` views seamlessly.
pub(crate) fn backing(dxgi: u32, format: Format, unordered: bool, depth: bool, samples: u32) -> Format {
    if dxgi == 39 && unordered && !depth && samples <= 1 && format.class == Class::Color && format.typeless {
        Format { metal: P::R32Uint, ..format }
    } else {
        format
    }
}

/// DXGI's name for a format number, for the log.
pub(crate) fn name(dxgi: u32) -> &'static str {
    const NAMES: [&str; 100] = [
        "UNKNOWN",
        "R32G32B32A32_TYPELESS",
        "R32G32B32A32_FLOAT",
        "R32G32B32A32_UINT",
        "R32G32B32A32_SINT",
        "R32G32B32_TYPELESS",
        "R32G32B32_FLOAT",
        "R32G32B32_UINT",
        "R32G32B32_SINT",
        "R16G16B16A16_TYPELESS",
        "R16G16B16A16_FLOAT",
        "R16G16B16A16_UNORM",
        "R16G16B16A16_UINT",
        "R16G16B16A16_SNORM",
        "R16G16B16A16_SINT",
        "R32G32_TYPELESS",
        "R32G32_FLOAT",
        "R32G32_UINT",
        "R32G32_SINT",
        "R32G8X24_TYPELESS",
        "D32_FLOAT_S8X24_UINT",
        "R32_FLOAT_X8X24_TYPELESS",
        "X32_TYPELESS_G8X24_UINT",
        "R10G10B10A2_TYPELESS",
        "R10G10B10A2_UNORM",
        "R10G10B10A2_UINT",
        "R11G11B10_FLOAT",
        "R8G8B8A8_TYPELESS",
        "R8G8B8A8_UNORM",
        "R8G8B8A8_UNORM_SRGB",
        "R8G8B8A8_UINT",
        "R8G8B8A8_SNORM",
        "R8G8B8A8_SINT",
        "R16G16_TYPELESS",
        "R16G16_FLOAT",
        "R16G16_UNORM",
        "R16G16_UINT",
        "R16G16_SNORM",
        "R16G16_SINT",
        "R32_TYPELESS",
        "D32_FLOAT",
        "R32_FLOAT",
        "R32_UINT",
        "R32_SINT",
        "R24G8_TYPELESS",
        "D24_UNORM_S8_UINT",
        "R24_UNORM_X8_TYPELESS",
        "X24_TYPELESS_G8_UINT",
        "R8G8_TYPELESS",
        "R8G8_UNORM",
        "R8G8_UINT",
        "R8G8_SNORM",
        "R8G8_SINT",
        "R16_TYPELESS",
        "R16_FLOAT",
        "D16_UNORM",
        "R16_UNORM",
        "R16_UINT",
        "R16_SNORM",
        "R16_SINT",
        "R8_TYPELESS",
        "R8_UNORM",
        "R8_UINT",
        "R8_SNORM",
        "R8_SINT",
        "A8_UNORM",
        "R1_UNORM",
        "R9G9B9E5_SHAREDEXP",
        "R8G8_B8G8_UNORM",
        "G8R8_G8B8_UNORM",
        "BC1_TYPELESS",
        "BC1_UNORM",
        "BC1_UNORM_SRGB",
        "BC2_TYPELESS",
        "BC2_UNORM",
        "BC2_UNORM_SRGB",
        "BC3_TYPELESS",
        "BC3_UNORM",
        "BC3_UNORM_SRGB",
        "BC4_TYPELESS",
        "BC4_UNORM",
        "BC4_SNORM",
        "BC5_TYPELESS",
        "BC5_UNORM",
        "BC5_SNORM",
        "B5G6R5_UNORM",
        "B5G5R5A1_UNORM",
        "B8G8R8A8_UNORM",
        "B8G8R8X8_UNORM",
        "R10G10B10_XR_BIAS_A2_UNORM",
        "B8G8R8A8_TYPELESS",
        "B8G8R8A8_UNORM_SRGB",
        "B8G8R8X8_TYPELESS",
        "B8G8R8X8_UNORM_SRGB",
        "BC6H_TYPELESS",
        "BC6H_UF16",
        "BC6H_SF16",
        "BC7_TYPELESS",
        "BC7_UNORM",
        "BC7_UNORM_SRGB",
    ];
    match dxgi {
        115 => "B4G4R4A4_UNORM",
        116 => "R10G10B10_7E3_A2_FLOAT (console)",
        117 => "R10G10B10_6E4_A2_FLOAT (console)",
        118 => "D16_UNORM_S8_UINT (console)",
        119 => "R16_UNORM_X8_TYPELESS (console)",
        120 => "X16_TYPELESS_G8_UINT (console)",
        189 => "R10G10B10_SNORM_A2_UNORM (console)",
        190 => "R4G4_UNORM (console)",
        191 => "R24G8 colour (console)",
        n => NAMES.get(n as usize).copied().unwrap_or("?"),
    }
}

/// The format a view of a texture is in on the host: the view's own if it
/// names one the texture can be seen as, else the texture's. Depth textures
/// have one format on Metal (a shader that reads depth as `R32_FLOAT`
/// samples the depth texture itself).
pub(crate) fn of_view(view: u32, texture: Format, depth: bool) -> P {
    if view == 0 || matches!(texture.class, Class::Depth | Class::DepthStencil) {
        return texture.metal;
    }
    match of(view, depth) {
        // (The title's narrow integer format of a texture widened for
        // atomics: the texture, `atomic_textures`.)
        Some(f) if f.class == texture.class && !f.typeless && super::atomic_textures::same(f.metal, texture.metal) => texture.metal,
        Some(f) if f.class == texture.class && !f.typeless => f.metal,
        _ => texture.metal,
    }
}

/// Bytes of one element (a texel, or a 4x4 block) of a colour or
/// block-compressed Metal format; `None` for depth formats.
pub(crate) fn texel_bytes(p: P) -> Option<u64> {
    Some(match p {
        P::RGBA32Float | P::RGBA32Uint | P::RGBA32Sint => 16,
        P::RGBA16Float | P::RGBA16Unorm | P::RGBA16Uint | P::RGBA16Snorm | P::RGBA16Sint => 8,
        P::RG32Float | P::RG32Uint | P::RG32Sint => 8,
        P::RGB10A2Unorm | P::RGB10A2Uint | P::RG11B10Float | P::RGB9E5Float => 4,
        P::RGBA8Unorm | P::RGBA8Unorm_sRGB | P::RGBA8Uint | P::RGBA8Snorm | P::RGBA8Sint => 4,
        P::BGRA8Unorm | P::BGRA8Unorm_sRGB => 4,
        P::RG16Float | P::RG16Unorm | P::RG16Uint | P::RG16Snorm | P::RG16Sint => 4,
        P::R32Float | P::R32Uint | P::R32Sint => 4,
        P::RG8Unorm | P::RG8Uint | P::RG8Snorm | P::RG8Sint => 2,
        P::R16Float | P::R16Unorm | P::R16Uint | P::R16Snorm | P::R16Sint => 2,
        P::B5G6R5Unorm | P::BGR5A1Unorm | P::ABGR4Unorm => 2,
        P::R8Unorm | P::R8Uint | P::R8Snorm | P::R8Sint | P::A8Unorm => 1,
        P::BC1_RGBA | P::BC1_RGBA_sRGB | P::BC4_RUnorm | P::BC4_RSnorm => 8,
        P::BC2_RGBA | P::BC2_RGBA_sRGB | P::BC3_RGBA | P::BC3_RGBA_sRGB => 16,
        P::BC5_RGUnorm | P::BC5_RGSnorm | P::BC6H_RGBUfloat | P::BC6H_RGBFloat => 16,
        P::BC7_RGBAUnorm | P::BC7_RGBAUnorm_sRGB => 16,
        _ => return None,
    })
}

/// Whether a shader reads the format as integers (it cannot be sampled
/// with a filtering sampler, nor read as `float4`).
pub(crate) fn integer(p: P) -> bool {
    matches!(
        p,
        P::RGBA32Uint
            | P::RGBA32Sint
            | P::RGBA16Uint
            | P::RGBA16Sint
            | P::RG32Uint
            | P::RG32Sint
            | P::RGB10A2Uint
            | P::RGBA8Uint
            | P::RGBA8Sint
            | P::RG16Uint
            | P::RG16Sint
            | P::R32Uint
            | P::R32Sint
            | P::RG8Uint
            | P::RG8Sint
            | P::R16Uint
            | P::R16Sint
            | P::R8Uint
            | P::R8Sint
    )
}

/// Whether an integer format is signed.
pub(crate) fn signed(p: P) -> bool {
    matches!(p, P::RGBA32Sint | P::RGBA16Sint | P::RG32Sint | P::RGBA8Sint | P::RG16Sint | P::R32Sint | P::RG8Sint | P::R16Sint | P::R8Sint)
}

/// A 16-bit float as `f32`.
fn half(bits: u16) -> f32 {
    let (sign, exponent, fraction) = (bits >> 15, (bits >> 10) & 0x1f, bits & 0x3ff);
    let magnitude = match exponent {
        0 => f32::from(fraction) * 2f32.powi(-24),
        31 => {
            if fraction == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + f32::from(fraction) / 1024.0) * 2f32.powi(i32::from(e) - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// One texel for the log: its channels where the format is one of the
/// common target formats, its bytes otherwise.
pub(crate) fn describe_texel(p: P, texel: &[u8]) -> String {
    let word = |i: usize| u32::from_le_bytes(texel[4 * i..4 * i + 4].try_into().unwrap_or_default());
    let short = |i: usize| u16::from_le_bytes(texel[2 * i..2 * i + 2].try_into().unwrap_or_default());
    match (p, texel.len()) {
        (P::RGBA8Unorm | P::RGBA8Unorm_sRGB, 4) => format!("rgba({},{},{},{})", texel[0], texel[1], texel[2], texel[3]),
        (P::BGRA8Unorm | P::BGRA8Unorm_sRGB, 4) => format!("rgba({},{},{},{})", texel[2], texel[1], texel[0], texel[3]),
        (P::RGB10A2Unorm, 4) => {
            let w = word(0);
            format!("rgb10a2({},{},{},{})", w & 0x3ff, (w >> 10) & 0x3ff, (w >> 20) & 0x3ff, w >> 30)
        }
        (P::RGBA16Float, 8) => format!("rgba16f({:.4},{:.4},{:.4},{:.4})", half(short(0)), half(short(1)), half(short(2)), half(short(3))),
        (P::RGBA32Float, 16) => format!(
            "rgba32f({:.4},{:.4},{:.4},{:.4})",
            f32::from_bits(word(0)),
            f32::from_bits(word(1)),
            f32::from_bits(word(2)),
            f32::from_bits(word(3))
        ),
        (P::R32Float, 4) => format!("r32f({:.4})", f32::from_bits(word(0))),
        (P::R8Unorm, 1) => format!("r8({})", texel[0]),
        _ => format!("{texel:02x?}"),
    }
}

/// Converts a D3D12 float clear colour to `MTLClearColor` using D3D11.3
/// §5.2.3.1 float-to-integer rules for integer render target formats.
///
/// Metal's raw full-clear turns `+inf` into `0` on `UINT32`, `-1` into
/// `0xffffffff`, and `+inf` into `0x80000000` on `SINT32` (corrupting DoF
/// and bitmask targets). Clamping and truncating before passing to Metal
/// preserves exact D3D12 semantics across all integer formats.
pub(crate) fn clear_color(pixel: P, color: [f32; 4]) -> objc2_metal::MTLClearColor {
    let uint = |c: f32, max: f64| -> f64 {
        if c.is_nan() || c <= 0.0 {
            0.0
        } else {
            f64::from(c).min(max).trunc()
        }
    };
    let sint = |c: f32, min: f64, max: f64| -> f64 {
        if c.is_nan() {
            0.0
        } else {
            f64::from(c).clamp(min, max).trunc()
        }
    };
    let channels = match pixel {
        P::R8Uint | P::RG8Uint | P::RGBA8Uint => color.map(|c| uint(c, u8::MAX as f64)),
        P::R16Uint | P::RG16Uint | P::RGBA16Uint => color.map(|c| uint(c, u16::MAX as f64)),
        P::R32Uint | P::RG32Uint | P::RGBA32Uint => color.map(|c| uint(c, u32::MAX as f64)),
        P::RGB10A2Uint => [uint(color[0], 1023.0), uint(color[1], 1023.0), uint(color[2], 1023.0), uint(color[3], 3.0)],
        P::R8Sint | P::RG8Sint | P::RGBA8Sint => color.map(|c| sint(c, i8::MIN as f64, i8::MAX as f64)),
        P::R16Sint | P::RG16Sint | P::RGBA16Sint => color.map(|c| sint(c, i16::MIN as f64, i16::MAX as f64)),
        P::R32Sint | P::RG32Sint | P::RGBA32Sint => color.map(|c| sint(c, i32::MIN as f64, i32::MAX as f64)),
        _ => color.map(f64::from),
    };
    objc2_metal::MTLClearColor {
        red: channels[0],
        green: channels[1],
        blue: channels[2],
        alpha: channels[3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_color_converts_integer_formats_per_d3d11_3() {
        let u32c = clear_color(P::R32Uint, [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0]);
        assert_eq!((u32c.red, u32c.green, u32c.blue, u32c.alpha), (u32::MAX as f64, 0.0, 0.0, 0.0));

        let s32c = clear_color(P::R32Sint, [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -42.9]);
        assert_eq!((s32c.red, s32c.green, s32c.blue, s32c.alpha), (i32::MAX as f64, i32::MIN as f64, 0.0, -42.0));

        let rgb10a2 = clear_color(P::RGB10A2Uint, [2000.5, -5.0, 511.9, f32::INFINITY]);
        assert_eq!((rgb10a2.red, rgb10a2.green, rgb10a2.blue, rgb10a2.alpha), (1023.0, 0.0, 511.0, 3.0));

        let f32c = clear_color(P::RGBA16Float, [f32::INFINITY, -0.5, 1.25, 0.0]);
        assert!(f32c.red.is_infinite() && f32c.red.is_sign_positive());
        assert_eq!((f32c.green, f32c.blue, f32c.alpha), (-0.5, 1.25, 0.0));
    }

    #[test]
    fn every_format_the_layout_library_sizes_has_a_metal_format_or_is_known_missing() {
        // Formats with a console layout (`victory_formats::texture::format`).
        let missing: Vec<u32> = (1..=120)
            .filter(|&f| victory_formats::texture::format(f).is_some())
            .filter(|&f| of(f, false).is_none() && of(f, true).is_none())
            .collect();
        // 89: the XR bias format; nothing else.
        assert_eq!(missing, [89]);
    }

    #[test]
    fn depth_resources_get_depth_formats() {
        assert_eq!(of(39, true).unwrap().metal, P::Depth32Float);
        assert_eq!(of(39, false).unwrap().metal, P::R32Float);
        assert_eq!(of(53, true).unwrap().metal, P::Depth16Unorm);
        assert_eq!(of(53, false).unwrap().metal, P::R16Float);
        let d24 = of(44, true).unwrap();
        assert_eq!((d24.metal, d24.exact, d24.class), (P::Depth32Float_Stencil8, false, Class::DepthStencil));
        assert_eq!(of(19, true).unwrap().exact, true);
        assert_eq!(of(118, true).unwrap().metal, P::Depth32Float_Stencil8);
    }

    #[test]
    fn element_sizes_agree_with_the_resource_table() {
        // Exact colour and block formats store what the title's memory
        // holds: the same bytes per element as the size table says.
        for dxgi in 1..=120 {
            let Some(f) = of(dxgi, false) else { continue };
            if !f.exact || matches!(f.class, Class::Depth | Class::DepthStencil) {
                continue;
            }
            let (bytes, block) = crate::resource::element(dxgi).unwrap();
            assert_eq!(texel_bytes(f.metal), Some(bytes), "format {dxgi} {}", name(dxgi));
            assert_eq!(block == 4, f.class == Class::Block, "format {dxgi}");
        }
    }

    #[test]
    fn views_keep_the_class_of_their_texture() {
        let rgba = of(27, false).unwrap();
        assert_eq!(of_view(29, rgba, false), P::RGBA8Unorm_sRGB);
        assert_eq!(of_view(0, rgba, false), P::RGBA8Unorm);
        // A block-compressed view of a colour texture is no view of it.
        assert_eq!(of_view(71, rgba, false), P::RGBA8Unorm);
        let depth = of(39, true).unwrap();
        assert_eq!(of_view(41, depth, true), P::Depth32Float);
        assert_eq!(name(28), "R8G8B8A8_UNORM");
        assert_eq!(name(99), "BC7_UNORM_SRGB");
    }

    #[test]
    fn texels_are_described() {
        assert_eq!(describe_texel(P::BGRA8Unorm, &[3, 2, 1, 255]), "rgba(1,2,3,255)");
        assert_eq!(describe_texel(P::RGB10A2Unorm, &0xc00f_fbffu32.to_le_bytes()), "rgb10a2(1023,1022,0,3)");
        let halves: Vec<u8> = [0x3c00u16, 0xc000, 0x3800, 0].iter().flat_map(|h| h.to_le_bytes()).collect();
        assert_eq!(describe_texel(P::RGBA16Float, &halves), "rgba16f(1.0000,-2.0000,0.5000,0.0000)");
        assert_eq!(half(0x0001), 2f32.powi(-24));
        assert!(half(0x7c00).is_infinite() && half(0x7e00).is_nan());
        assert!(integer(P::R8Uint) && !integer(P::R8Unorm));
        assert!(signed(P::R8Sint) && integer(P::R8Sint) && !signed(P::R8Uint));
    }

    #[test]
    fn r32_typeless_uav_uses_r32uint_backing_and_preserves_views() {
        let base = of(39, false).unwrap();
        assert_eq!((base.metal, base.class, base.exact, base.typeless), (P::R32Float, Class::Color, true, true));

        let uav = backing(39, base, true, false, 1);
        assert_eq!((uav.metal, uav.class, uav.exact, uav.typeless), (P::R32Uint, Class::Color, true, true));
        assert_eq!(of_view(41, uav, false), P::R32Float);
        assert_eq!(of_view(42, uav, false), P::R32Uint);
        assert_eq!(of_view(43, uav, false), P::R32Sint);

        // Without UNORDERED_ACCESS, multisampled, or depth: unchanged.
        assert_eq!(backing(39, base, false, false, 1).metal, P::R32Float);
        assert_eq!(backing(39, base, true, false, 4).metal, P::R32Float);
        let depth = of(39, true).unwrap();
        assert_eq!(backing(39, depth, true, true, 1).metal, P::Depth32Float);
    }
}
