//! Textures that programs change with atomic operations (the console's
//! `image_atomic_*`, DXIL's `atomicBinOp` on a typed view): what Metal needs
//! of them. Decoded and proven in `analysis/decoded/streaming.md`, section 14.
//!
//! The title's alpha pre-pass (506 pixel programs: `PS_AlphaPrepass*`,
//! `PS_PedAlphaPrepass*`, the breakable glass and particle ones) ORs 1 or 2
//! into one texel of a quarter-resolution **R8_UINT** texture for every
//! fourth pixel it shades (`image_atomic_or v3, v[1:2]`, coordinates the
//! pixel's shifted right by two). The console's GPU does that on the texel's
//! one byte. Metal's texture atomics exist for `R32Uint`, `R32Sint` and
//! `RG32Uint` only: they check the coordinates against the texture's size
//! and then address FOUR bytes a texel in the texture's own (Morton) order,
//! whatever the texture's format is. On an `R8Uint` texture three quarters
//! of the stores therefore go past the end of the texture's memory, as
//! 32-bit words with bit 0 and/or bit 1 OR-ed in, into whatever the GPU has
//! mapped behind it: title memory wrapped as a no-copy buffer among it. That
//! was the title's fault at world entry (streamed chunks with `x | 1`,
//! `x | 2`, `x | 3` in every 32-bit word of a stretch; runs qa to qi, wm3,
//! ww1, ww2, wa2, wa16, wa26, xa9).
//!
//! So: a title texture with unordered access whose format is one integer
//! channel of 8 or 16 bits is made with 32 bits a texel here ([`format`]),
//! and every texture Metal has atomics for is made with the right to them
//! ([`usage`]). Programs read and write such a texture as integers either
//! way; what differs is copies between it and memory (refused as for every
//! format "stored differently on the host": `Format::exact`).
//!
//! `XH_GPU_ATOMIC_TEXTURES=0`: as before (the fault comes back).
//!
//! shortcut: typeless 8- and 16-bit textures (their views name the format)
//! and the depth planes' twins (`plane.rs`: `R16Uint`, `R8Uint`) keep their
//! texel size: an atomic through an integer view of one of those would still
//! go astray. None of the title's programs is known to do that (section 14).

use objc2_metal::{MTLPixelFormat as P, MTLTextureType, MTLTextureUsage};

use super::format::{Class, Format};

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_ATOMIC_TEXTURES").map_or(true, |v| v.trim() != "0"))
}

/// The format with four bytes a texel that stands for an integer format
/// with fewer, if `p` is one channel of 8 or 16 bits.
pub(crate) fn widened(p: P) -> Option<P> {
    match p {
        P::R8Uint | P::R16Uint => Some(P::R32Uint),
        P::R8Sint | P::R16Sint => Some(P::R32Sint),
        _ => None,
    }
}

/// The host format of a title texture of `format`: widened when programs
/// may change it atomically (it has unordered access).
pub(crate) fn format(format: Format, unordered: bool) -> Format {
    match widened(format.metal) {
        Some(metal) if on() && unordered && format.class == Class::Color && !format.typeless => {
            Format {
                metal,
                exact: false,
                ..format
            }
        }
        _ => format,
    }
}

/// Whether a view in Metal format `view` of a texture stored as `texture`
/// is the texture itself: the view names the title's narrow format and the
/// texture is its widened form.
pub(crate) fn same(view: P, texture: P) -> bool {
    view != texture && widened(view) == Some(texture)
}

/// Whether a texture of this format and shape with unordered access is made
/// with `MTLTextureUsageShaderAtomic` (Metal stops the process on a
/// description with that right in any other format).
pub(crate) fn usage(p: P, kind: MTLTextureType, samples: u32) -> MTLTextureUsage {
    let atomic = matches!(p, P::R32Uint | P::R32Sint | P::RG32Uint)
        && samples <= 1
        && matches!(
            kind,
            MTLTextureType::Type1D
                | MTLTextureType::Type1DArray
                | MTLTextureType::Type2D
                | MTLTextureType::Type2DArray
                | MTLTextureType::Type3D
        );
    if on() && atomic {
        MTLTextureUsage::ShaderAtomic
    } else {
        MTLTextureUsage::empty()
    }
}

/// One image atomic of a console program: where in its tables the image's
/// descriptor lies (in dwords from the table's start; `None`: not found by
/// [`sites`]), and the bytes a texel Metal's atomic addresses for it (4, or 8
/// for a 64-bit operation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) offset_dwords: Option<u32>,
    pub(crate) bytes: u64,
}

/// The image atomics of the console program in `container`, each once.
pub(crate) fn sites(container: &[u8]) -> Vec<Site> {
    use victory_shader::{Container, FourCC, gfx10, native_programs};
    let Ok(c) = Container::parse(container) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Vec::new();
    };
    let Ok(programs) = native_programs(part.data) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for p in &programs {
        let Ok(code) = gfx10::decode(&p.patched_code()) else {
            continue;
        };
        let lines: Vec<String> = code
            .iter()
            .filter(|i| {
                i.name()
                    .is_some_and(|n| n == "s_load_dwordx8" || n.starts_with("image_atomic_"))
            })
            .map(|i| i.text(p.wave64))
            .collect();
        for site in sites_of(lines.iter().map(String::as_str)) {
            if !found.contains(&site) {
                found.push(site);
            }
        }
    }
    found
}

/// [`sites`] over the program's text: an image's descriptor is eight scalar
/// registers loaded from a table (`s_load_dwordx8 s[0:7], s[8:9], 0x001e20`),
/// and the atomic names those registers (`image_atomic_or v3, v[1:2], s[0:7]
/// ...`; a data mask of two components, four for a compare-and-swap, is a
/// 64-bit operation). The load nearest before the atomic is taken: the
/// programs load a descriptor right before its use.
fn sites_of<'a>(lines: impl Iterator<Item = &'a str>) -> Vec<Site> {
    let registers = |text: &str| -> Option<(u32, u32)> {
        let inner = text
            .trim()
            .trim_end_matches(',')
            .strip_prefix("s[")?
            .strip_suffix(']')?;
        let (a, b) = inner.split_once(':')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    };
    let mut loaded: Vec<((u32, u32), u32)> = Vec::new();
    let mut found = Vec::new();
    for line in lines {
        let mut words = line.split_whitespace();
        let Some(name) = words.next() else { continue };
        let operands: Vec<&str> = words.collect();
        if name == "s_load_dwordx8" {
            let (Some(to), Some(offset)) = (
                operands.first().and_then(|o| registers(o)),
                operands
                    .get(2)
                    .and_then(|o| u32::from_str_radix(o.trim_start_matches("0x"), 16).ok()),
            ) else {
                continue;
            };
            loaded.retain(|(r, _)| *r != to);
            loaded.push((to, offset / 4));
        } else if let Some(op) = name.strip_prefix("image_atomic_") {
            let mask = operands
                .iter()
                .find_map(|o| o.strip_prefix("dmask:0x"))
                .and_then(|m| u32::from_str_radix(m, 16).ok())
                .unwrap_or(1);
            let wide = if op.contains("cmpswap") {
                mask == 0xf
            } else {
                mask == 3
            };
            let image = operands
                .iter()
                .filter_map(|o| registers(o))
                .find(|(a, b)| b - a == 7);
            let offset_dwords =
                image.and_then(|r| loaded.iter().rev().find(|(l, _)| *l == r).map(|(_, o)| *o));
            let site = Site {
                offset_dwords,
                bytes: if wide { 8 } else { 4 },
            };
            if !found.contains(&site) {
                found.push(site);
            }
        }
    }
    found
}

/// Whether a texture seen in Metal format `view` cannot take an atomic that
/// addresses `bytes` a texel: its texels are narrower, so the stores would
/// go past its memory.
pub(crate) fn too_narrow(view: P, bytes: u64) -> bool {
    on() && super::format::texel_bytes(view).is_some_and(|texel| texel < bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_host;
    use crate::metal::textures::HostTexture;
    use crate::resource::ResourceDesc;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::*;

    /// The alpha pre-pass mask at 1280x720: a quarter of each side.
    const W: usize = 320;
    const H: usize = 180;
    /// What the pre-pass programs do, for every texel: OR 1 or 2 in.
    const KERNEL: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void xh_or(texture2d<uint, access::read_write> t [[texture(0)]], uint2 g [[thread_position_in_grid]]) {\n\
            if (g.x >= 320 || g.y >= 180) return;\n\
            t.atomic_fetch_or(g, uint4(1 + ((g.x >> 4) & 1)));\n\
        }\n";
    fn mask(x: usize) -> u32 {
        1 + ((x as u32 >> 4) & 1)
    }

    fn run(host: &crate::metal::Host, texture: &ProtocolObject<dyn MTLTexture>) {
        let library = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(KERNEL), None)
            .expect("the kernel compiles");
        let function = library
            .newFunctionWithName(&NSString::from_str("xh_or"))
            .unwrap();
        let state = host
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .expect("a pipeline");
        let commands = host.queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoder().unwrap();
        encoder.setComputePipelineState(&state);
        // SAFETY: texture slot 0 of the kernel.
        unsafe { encoder.setTexture_atIndex(Some(texture), 0) };
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: W,
                height: H,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 4,
                depth: 1,
            },
        );
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        assert_eq!(
            commands.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            commands.error()
        );
    }

    const BEHIND: usize = 4 << 20;

    /// A texture at the start of a heap and a zeroed buffer right behind
    /// it: what a store past the texture's memory lands in.
    fn placed(
        host: &crate::metal::Host,
        pixel: MTLPixelFormat,
        usage: MTLTextureUsage,
    ) -> (
        Retained<ProtocolObject<dyn MTLTexture>>,
        Retained<ProtocolObject<dyn MTLBuffer>>,
    ) {
        // SAFETY: a plain 2D texture.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel, W, H, false,
            )
        };
        descriptor.setUsage(usage);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let size = host
            .device
            .heapTextureSizeAndAlignWithDescriptor(&descriptor);
        let at = size.size.next_multiple_of(16384);
        let heap_descriptor = MTLHeapDescriptor::new();
        heap_descriptor.setType(MTLHeapType::Placement);
        heap_descriptor.setStorageMode(MTLStorageMode::Shared);
        heap_descriptor.setSize(at + BEHIND);
        let heap = host
            .device
            .newHeapWithDescriptor(&heap_descriptor)
            .expect("a heap");
        // SAFETY: offsets inside the heap, on its alignment.
        let texture =
            unsafe { heap.newTextureWithDescriptor_offset(&descriptor, 0) }.expect("a texture");
        // SAFETY: as above.
        let buffer = unsafe {
            heap.newBufferWithLength_options_offset(
                BEHIND,
                MTLResourceOptions::StorageModeShared,
                at,
            )
        }
        .expect("a buffer");
        // SAFETY: a shared buffer of `BEHIND` bytes.
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), BEHIND) }
            .fill(0);
        (texture, buffer)
    }

    fn words(buffer: &ProtocolObject<dyn MTLBuffer>) -> &[u32] {
        // SAFETY: the shared buffer of `placed`, which the GPU is done with.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u32>(), BEHIND / 4) }
    }

    fn desc(format: u32, flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: W as u64,
            height: H as u32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }
    const R8_UINT: u32 = 62;
    const R16_UINT: u32 = 57;
    const TARGET_AND_UNORDERED: u32 = 1 | 4;

    #[test]
    fn narrow_integer_formats_with_unordered_access_are_widened_and_views_follow() {
        use crate::metal::format;
        for (dxgi, wide) in [
            (R8_UINT, P::R32Uint),
            (R16_UINT, P::R32Uint),
            (64, P::R32Sint),
            (59, P::R32Sint),
        ] {
            let title = format::of(dxgi, false).unwrap();
            let host = super::format(title, true);
            assert_eq!(
                (host.metal, host.exact, host.class),
                (wide, false, Class::Color),
                "dxgi {dxgi}"
            );
            // Without unordered access no program can change it atomically.
            assert_eq!(super::format(title, false), title);
            // The title's views name its own format: they are the texture.
            assert_eq!(format::of_view(dxgi, host, false), wide);
            assert_eq!(format::of_view(0, host, false), wide);
        }
        // Formats Metal's atomics address rightly, and others, stay.
        for dxgi in [42, 43, 17, 28, 61, 50, 10] {
            let title = format::of(dxgi, false).unwrap();
            assert_eq!(super::format(title, true), title, "dxgi {dxgi}");
        }
        // A real R32_UINT texture keeps its other views.
        assert_eq!(
            format::of_view(41, format::of(39, false).unwrap(), false),
            P::R32Float
        );
    }

    #[test]
    fn the_image_atomics_of_a_program_are_found_with_their_descriptors() {
        // The alpha pre-pass's (PS_PedAlphaPrepass 001159bb), a 64-bit one
        // (the hair visibility buffer's), a compare-and-swap, and one whose
        // descriptor was loaded out of sight.
        let text = [
            "s_load_dwordx4 s[0:3], s[8:9], 0x001dc0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x001e20",
            "image_atomic_or v3, v[1:2], s[0:7] dim:SQ_RSRC_IMG_2D unorm",
            "s_load_dwordx8 s[20:27], s[8:9], 0x000100",
            "image_atomic_umax v[0:1], v[6:7], s[20:27] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
            "image_atomic_or v3, v[1:2], s[0:7] dim:SQ_RSRC_IMG_2D unorm",
            "s_load_dwordx8 s[0:7], s[8:9], 0x000040",
            "image_atomic_cmpswap v[2:3], v[0:1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            "image_atomic_or v4, [v7,v1], s[12:19] dim:SQ_RSRC_IMG_2D unorm",
        ];
        assert_eq!(
            sites_of(text.into_iter()),
            vec![
                Site {
                    offset_dwords: Some(0x1e20 / 4),
                    bytes: 4
                },
                Site {
                    offset_dwords: Some(0x100 / 4),
                    bytes: 8
                },
                Site {
                    offset_dwords: Some(0x40 / 4),
                    bytes: 4
                },
                Site {
                    offset_dwords: None,
                    bytes: 4
                },
            ]
        );
        assert!(
            too_narrow(P::R8Uint, 4) && too_narrow(P::R16Unorm, 4) && too_narrow(P::R32Uint, 8)
        );
        assert!(
            !too_narrow(P::R32Uint, 4)
                && !too_narrow(P::RG32Uint, 8)
                && !too_narrow(P::RGBA16Float, 4)
                && !too_narrow(P::Depth32Float, 4)
        );
    }

    /// The real container of an alpha pre-pass program, when the captured
    /// shaders are on this machine: the mask's OR (u5 of its table), and the
    /// pre-pass's two others (a 32-bit minimum through u2, a 64-bit maximum
    /// through u4).
    #[test]
    fn the_alpha_prepass_container_has_its_site() {
        let path =
            "/path/to/GTA/analysis/shaders/captured-world/shaders/001159bb19434797.pixel.dxbc";
        let Ok(container) = std::fs::read(path) else {
            return;
        };
        let mut found = sites(&container);
        found.sort_by_key(|s| s.offset_dwords);
        assert_eq!(
            found,
            vec![
                Site {
                    offset_dwords: Some(1928),
                    bytes: 4
                },
                Site {
                    offset_dwords: Some(1968),
                    bytes: 8
                },
                Site {
                    offset_dwords: Some(1976),
                    bytes: 4
                }
            ]
        );
    }

    /// The proof of what the fault was, on this machine's GPU: the mask as
    /// the host made it until now (`R8Uint`), the pre-pass's atomic OR over
    /// it, and the words behind the texture's memory. Not asserted (it is
    /// Metal's behaviour outside its contract, on Apple's GPUs: 33,024 words
    /// with 1 or 2 OR-ed in, in Morton order, up to 146,812 bytes behind a
    /// texture of 98,304); printed when it happens.
    #[test]
    fn an_atomic_on_an_8_bit_texture_stores_behind_it() {
        let Some(host) = test_host() else { return };
        let (texture, buffer) = placed(
            host,
            P::R8Uint,
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget,
        );
        run(host, &texture);
        let hit: Vec<usize> = words(&buffer)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0)
            .map(|(i, _)| i)
            .collect();
        let values: std::collections::BTreeSet<u32> =
            hit.iter().map(|&i| words(&buffer)[i]).collect();
        eprintln!(
            "R8Uint {W}x{H}: {} words changed behind the texture, the last {} bytes behind it, values {values:?}",
            hit.len(),
            hit.last().map_or(0, |i| i * 4)
        );
    }

    #[test]
    fn the_alpha_prepass_mask_takes_its_atomics_and_nothing_behind_it_changes() {
        let Some(host) = test_host() else { return };
        // The format and rights the host texture of an R8_UINT (and an
        // R16_UINT) target with unordered access gets.
        for dxgi in [R8_UINT, R16_UINT] {
            let format = super::format(crate::metal::format::of(dxgi, false).unwrap(), true);
            let usage = MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget
                | super::usage(format.metal, MTLTextureType::Type2D, 1);
            assert!(usage.contains(MTLTextureUsage::ShaderAtomic));
            let (texture, buffer) = placed(host, format.metal, usage);
            let zero = vec![0u8; W * H * 4];
            let all = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: W,
                    height: H,
                    depth: 1,
                },
            };
            // SAFETY: rows of four bytes a texel for the whole level.
            unsafe {
                texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    all,
                    0,
                    std::ptr::NonNull::new(zero.as_ptr().cast_mut().cast()).unwrap(),
                    W * 4,
                )
            };
            run(host, &texture);
            assert_eq!(
                words(&buffer).iter().filter(|w| **w != 0).count(),
                0,
                "dxgi {dxgi}: stores behind the texture"
            );
            let mut texels = vec![0u32; W * H];
            // SAFETY: as above.
            unsafe {
                texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    std::ptr::NonNull::new(texels.as_mut_ptr().cast()).unwrap(),
                    W * 4,
                    all,
                    0,
                )
            };
            for (i, t) in texels.iter().enumerate() {
                assert_eq!(
                    *t,
                    mask(i % W),
                    "dxgi {dxgi}: texel {} of row {}",
                    i % W,
                    i / W
                );
            }
        }
    }

    #[test]
    fn the_host_texture_of_the_mask_is_made_for_atomics() {
        let Some(host) = test_host() else { return };
        let texture =
            HostTexture::make(host, &desc(R8_UINT, TARGET_AND_UNORDERED), 0x7000).unwrap();
        assert_eq!(
            (texture.format.metal, texture.format.exact),
            (P::R32Uint, false)
        );
        let metal = texture.texture();
        assert_eq!(metal.pixelFormat(), P::R32Uint);
        // (Metal does not say back that a texture has the atomic right.)
        assert!(
            metal
                .usage()
                .contains(MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget),
            "{:?}",
            metal.usage()
        );
        // (Made as a target, so zeroed.) The pre-pass over it, and every
        // texel read back.
        run(host, metal);
        let texels =
            crate::metal::textures::read_texels(host, metal, 0, 0, (0, 0), (W as u32, H as u32), 4)
                .unwrap();
        for (i, t) in texels.chunks_exact(4).enumerate() {
            assert_eq!(
                u32::from_le_bytes([t[0], t[1], t[2], t[3]]),
                mask(i % W),
                "texel {} of row {}",
                i % W,
                i / W
            );
        }
        // One the title only reads stays as it is.
        let read = HostTexture::make(host, &desc(R8_UINT, 0), 0).map(|t| t.format.metal);
        assert!(matches!(read, Ok(P::R8Uint) | Err(_)), "{read:?}");
    }

    /// Metal stops the process on a description it does not accept: every
    /// description [`usage`] can add the right to is made here once.
    #[test]
    fn metal_makes_every_texture_the_atomic_right_is_given_to() {
        let Some(host) = test_host() else { return };
        for pixel in [P::R32Uint, P::R32Sint, P::RG32Uint] {
            for (kind, target) in [
                (MTLTextureType::Type1D, false),
                (MTLTextureType::Type1DArray, false),
                (MTLTextureType::Type2D, true),
                (MTLTextureType::Type2DArray, true),
                (MTLTextureType::Type3D, true),
            ] {
                for (mips, viewed) in [(1usize, false), (4, false), (1, true), (4, true)] {
                    let one_d =
                        matches!(kind, MTLTextureType::Type1D | MTLTextureType::Type1DArray);
                    // (Metal has one level for one-dimensional textures.)
                    if one_d && mips > 1 {
                        continue;
                    }
                    let atomic = super::usage(pixel, kind, 1);
                    assert!(atomic.contains(MTLTextureUsage::ShaderAtomic));
                    let mut usage =
                        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | atomic;
                    if target {
                        usage |= MTLTextureUsage::RenderTarget;
                    }
                    if viewed {
                        usage |= MTLTextureUsage::PixelFormatView;
                    }
                    let descriptor = MTLTextureDescriptor::new();
                    descriptor.setTextureType(kind);
                    descriptor.setPixelFormat(pixel);
                    // SAFETY: small sizes within every limit.
                    unsafe {
                        descriptor.setWidth(64);
                        descriptor.setHeight(if one_d { 1 } else { 32 });
                        descriptor.setDepth(if kind == MTLTextureType::Type3D { 8 } else { 1 });
                        descriptor.setMipmapLevelCount(mips);
                        descriptor.setArrayLength(
                            if matches!(
                                kind,
                                MTLTextureType::Type1DArray | MTLTextureType::Type2DArray
                            ) {
                                3
                            } else {
                                1
                            },
                        );
                    }
                    descriptor.setUsage(usage);
                    descriptor.setStorageMode(MTLStorageMode::Private);
                    assert!(
                        host.device.newTextureWithDescriptor(&descriptor).is_some(),
                        "{pixel:?} {kind:?} mips {mips} viewed {viewed}"
                    );
                }
            }
        }
        // No right where Metal has no atomics.
        assert!(super::usage(P::R8Uint, MTLTextureType::Type2D, 1).is_empty());
        assert!(super::usage(P::R32Uint, MTLTextureType::Type2DMultisample, 4).is_empty());
        assert!(super::usage(P::R32Uint, MTLTextureType::TypeCube, 1).is_empty());
        assert!(super::usage(P::R32Float, MTLTextureType::Type2D, 1).is_empty());
    }
}
