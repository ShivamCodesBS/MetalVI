//! Sampler states: the title's sampler descriptors (D3D12's description, or
//! the console's own with the hardware's fields) and the immediate samplers
//! of translated shaders, as `MTLSamplerState`s that argument buffers can
//! name (`supportArgumentBuffers`).
//!
//! One state per distinct description, kept for the run: a title has a few
//! dozen.

use std::collections::HashMap;
use std::sync::Mutex;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCompareFunction, MTLDevice, MTLSamplerAddressMode, MTLSamplerBorderColor,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState,
};

use super::{Host, Shared};

pub(crate) type Sampler = Shared<ProtocolObject<dyn MTLSamplerState>>;

/// A sampler in D3D12's terms (`D3D12_SAMPLER_DESC`, enumerations as their
/// numbers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Desc {
    /// `D3D12_FILTER`: bit 0 linear mips, 4 linear magnification, 0x10
    /// linear minification, 0x40 anisotropic, 0x80 comparison.
    pub(crate) filter: u32,
    pub(crate) address: [u32; 3],
    pub(crate) bias: f32,
    pub(crate) anisotropy: u32,
    pub(crate) comparison: u32,
    pub(crate) border: [f32; 4],
    pub(crate) min_lod: f32,
    pub(crate) max_lod: f32,
}

impl Desc {
    /// `D3D12_SAMPLER_DESC` as 13 words.
    pub(crate) fn of_words(w: &[u32; 13]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        Desc {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            bias: f(4),
            anisotropy: w[5],
            comparison: w[6],
            border: [f(7), f(8), f(9), f(10)],
            min_lod: f(11),
            max_lod: f(12),
        }
    }

    /// The console's sampler description (27 words): flags, magnification,
    /// minification, mip and depth filters, filter mode, three address
    /// modes, minimum and maximum LOD, LOD bias, secondary bias,
    /// anisotropy, its bias and threshold, comparison, border colour, then
    /// tuning words. (As `crate::sampler::console` reads it for D3D12.)
    pub(crate) fn of_console(w: &[u32; 27]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        let (mag, min, mip, mode, compare) = (w[1], w[2], w[3], w[5], w[16]);
        let linear = |x: u32| u32::from(x == 1 || x == 3);
        let aniso = mag >= 2 || min >= 2;
        // A real test (less ... greater-or-equal) makes a comparison sampler.
        let compares = (2..=7).contains(&compare);
        let reduction = match mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2)
        };
        let finite = |v: f32, fallback: f32| {
            if v.is_nan() {
                fallback
            } else {
                v.clamp(-f32::MAX, f32::MAX)
            }
        };
        let min_lod = finite(f(9), 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if mip == 0 {
            min_lod
        } else {
            finite(f(10), min_lod).max(min_lod)
        };
        Desc {
            filter: reduction << 7 | filter,
            address: [w[6], w[7], w[8]],
            bias: if f(11).is_nan() {
                0.0
            } else {
                f(11).clamp(-16.0, 15.99)
            },
            anisotropy: if aniso { w[13].clamp(1, 16) } else { 1 },
            comparison: if reduction == 1 { compare } else { 1 },
            border: [f(17), f(18), f(19), f(20)],
            min_lod,
            max_lod,
        }
    }

    /// A translated shader's immediate sampler (`D3D12_STATIC_SAMPLER_DESC`'s
    /// values; its border is the enumeration).
    pub(crate) fn of_static(s: &victory_shader::emit::StaticSampler) -> Desc {
        let border = match s.border {
            0 => [0.0; 4],
            1 => [0.0, 0.0, 0.0, 1.0],
            _ => [1.0; 4],
        };
        Desc {
            filter: s.filter,
            address: s.address,
            bias: s.mip_lod_bias,
            anisotropy: s.max_anisotropy,
            comparison: s.comparison,
            border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
        }
    }

    fn key(&self) -> [u32; 12] {
        let b = self.border.map(f32::to_bits);
        [
            self.filter,
            self.address[0],
            self.address[1],
            self.address[2],
            self.anisotropy,
            self.comparison,
            b[0],
            b[1],
            b[2],
            b[3],
            self.min_lod.to_bits(),
            self.max_lod.to_bits(),
        ]
    }
}

fn address(mode: u32) -> MTLSamplerAddressMode {
    match mode {
        1 => MTLSamplerAddressMode::Repeat,
        2 => MTLSamplerAddressMode::MirrorRepeat,
        4 => MTLSamplerAddressMode::ClampToBorderColor,
        5 => MTLSamplerAddressMode::MirrorClampToEdge,
        _ => MTLSamplerAddressMode::ClampToEdge,
    }
}

/// D3D12's comparison function (1 never ... 8 always) as Metal's.
pub(crate) fn compare(function: u32) -> MTLCompareFunction {
    match function {
        2 => MTLCompareFunction::Less,
        3 => MTLCompareFunction::Equal,
        4 => MTLCompareFunction::LessEqual,
        5 => MTLCompareFunction::Greater,
        6 => MTLCompareFunction::NotEqual,
        7 => MTLCompareFunction::GreaterEqual,
        8 => MTLCompareFunction::Always,
        _ => MTLCompareFunction::Never,
    }
}

static STATES: Mutex<Option<HashMap<[u32; 12], Option<Sampler>>>> = Mutex::new(None);

/// The sampler state of a description. Its LOD bias is not in the state:
/// the converter's shaders take it from the descriptor entry.
pub(crate) fn state(host: &Host, desc: &Desc) -> Option<Sampler> {
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    states
        .get_or_insert_with(HashMap::new)
        .entry(desc.key())
        .or_insert_with(|| {
            let d = MTLSamplerDescriptor::new();
            let filter = desc.filter;
            let aniso = filter & 0x40 != 0;
            let pick = |linear: bool| {
                if linear {
                    MTLSamplerMinMagFilter::Linear
                } else {
                    MTLSamplerMinMagFilter::Nearest
                }
            };
            d.setMinFilter(pick(aniso || filter & 0x10 != 0));
            d.setMagFilter(pick(aniso || filter & 0x4 != 0));
            d.setMipFilter(if filter & 1 != 0 {
                MTLSamplerMipFilter::Linear
            } else {
                MTLSamplerMipFilter::Nearest
            });
            d.setSAddressMode(address(desc.address[0]));
            d.setTAddressMode(address(desc.address[1]));
            d.setRAddressMode(address(desc.address[2]));
            d.setMaxAnisotropy(if aniso {
                desc.anisotropy.clamp(1, 16) as usize
            } else {
                1
            });
            // The reduction field: 1 is a comparison sampler (2 and 3, the
            // minimum and maximum filters, have no Metal counterpart and
            // sample plainly: shortcut).
            if (filter >> 7) & 3 == 1 {
                d.setCompareFunction(compare(desc.comparison));
            }
            // Metal has three border colours.
            let [r, g, b, a] = desc.border;
            d.setBorderColor(if a < 0.5 {
                MTLSamplerBorderColor::TransparentBlack
            } else if r + g + b > 1.5 {
                MTLSamplerBorderColor::OpaqueWhite
            } else {
                MTLSamplerBorderColor::OpaqueBlack
            });
            let min = if desc.min_lod.is_nan() {
                0.0
            } else {
                desc.min_lod.clamp(0.0, 1000.0)
            };
            let max = if desc.max_lod.is_nan() {
                1000.0
            } else {
                desc.max_lod.clamp(min, 1000.0)
            };
            d.setLodMinClamp(min);
            d.setLodMaxClamp(max);
            d.setSupportArgumentBuffers(true);
            host.device.newSamplerStateWithDescriptor(&d).map(Shared)
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode_as_the_d3d12_ones() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = Desc::of_console(&w);
        assert_eq!((d.filter, d.address, d.max_lod), (0x5, [3, 3, 3], 1000.0));
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(
            (Desc::of_console(&w).filter, Desc::of_console(&w).comparison),
            (0x85, 4)
        );
        w[16] = 1;
        assert_eq!(Desc::of_console(&w).filter, 0x5);
        // Without a mip filter sampling stays at the minimum LOD.
        w[3] = 0;
        w[9] = 3.0f32.to_bits();
        let d = Desc::of_console(&w);
        assert_eq!((d.min_lod, d.max_lod), (3.0, 3.0));
        assert_eq!(compare(4), MTLCompareFunction::LessEqual);
        assert_eq!(compare(99), MTLCompareFunction::Never);
    }

    #[test]
    fn one_state_per_description() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let words = [
            0x15u32,
            1,
            1,
            1,
            0,
            16,
            4,
            0,
            0,
            0,
            0,
            0,
            1000.0f32.to_bits(),
        ];
        let a = state(host, &Desc::of_words(&words)).unwrap();
        let b = state(host, &Desc::of_words(&words)).unwrap();
        assert!(std::ptr::eq(&*a.0, &*b.0));
    }
}
