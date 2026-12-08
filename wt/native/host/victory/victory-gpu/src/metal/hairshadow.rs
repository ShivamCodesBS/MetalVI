//! The sun shadow of 16-pixel screen tiles round hair and silhouettes:
//! which of the title's raster kernels a tile's class word sends it to, a
//! census and a picture of that for a dumped frame, and `XH_GPU_SHADOW_HAIR`,
//! the class-word edit that sends every tile down the same per-pixel path.
//!
//! What the title does (disassemblies: `analysis/host/agents/lighting/work/sh/`,
//! `analysis/host/agents/hair/work/`). `CS_ShadowTileClassify` 9991e29f gives
//! each tile a class word (u17, index 2 x tiles + tile). Bit 0 puts a tile on
//! a raster list; `CS_CalcRasterClassificationListCounts` eae3498e
//! (0x144-0x258) picks the list from bits 1, 4, 9, 10, 11 and flag bit 8 of
//! b26 dword 0, and a ray list 18 + bit 6 + 2 x bit 13 when `word & 0x2004`.
//! A word of 0 is on no list: the tile keeps the 0 `CS_ShadowUnifiedClearRaster`
//! 0c028454 cleared the shadow image (R8Unorm, `TL_PS_*` read it as t71) to.
//! The `CS_ShadowRenderTiled*` kernels each take one list (b27 dword 0 & 31)
//! and write a per-pixel shadow (191ecaed 0x7d90-0x7db8). The list program
//! never makes lists 0, 4, 7, 8, 16 or 17 (7, 8, 16, 17 are the
//! `...MiscHair*` kernels': they run with zero groups in every dumped frame),
//! and the hair pixels are not in the sun cascades the raster kernels sample
//! (hair is the compute strand rasteriser's; on the console its shadow is the
//! rays'). So a hair pixel in a rastered tile comes out lit wherever the
//! cascades have nothing in front of it, and the same hair one tile further
//! in, where the classifier left the word 0 (run rq1: the head's inside) or
//! sent it to another kernel, keeps another value: the blocks.
//!
//! The screen-space hair programs (`CS_GenerateShadowMasks_SampleHairScreenSpace`
//! 2889c213, `..._HairOnly_SampleHairScreenSpace` 888af37a) are never bound in
//! any run log (sn3, so2, rq1: no "first bind"): the title takes the plain
//! `CS_GenerateShadowMasks_HairOnly` 0a5ecfee / `_Checkerboard_NoHair` 5cf00dc3
//! (8-pixel tiles, local lights, the packed mask; not read by the hair
//! lighting). Making them translate changes nothing on screen.

/// The lists a class word goes on: (raster list, ray list), as eae3498e
/// computes them (offsets 0x144-0x258); `flags` is b26 dword 0.
pub(crate) fn lists_of(word: u32, flags: u32) -> (Option<u8>, Option<u8>) {
    if word & 1 == 0 {
        return (None, None);
    }
    let bit = |b: u32| word >> b & 1 != 0;
    let s4 = !bit(9) && (word & 16 != 0 || flags >> 8 & 1 != 0);
    let (b10, b11) = (bit(10), bit(11));
    let raster = if !bit(1) {
        match (b11, b10, s4) {
            (false, true, _) => 6,
            (false, false, true) => 3,
            (false, false, false) => 1,
            (true, true, _) => 15,
            (true, false, true) => 12,
            (true, false, false) => 10,
        }
    } else if s4 {
        match (b11, b10) {
            (false, false) => 2,
            (false, true) => 5,
            (true, false) => 11,
            (true, true) => 14,
        }
    } else if b10 {
        13
    } else {
        9
    };
    let ray = (word & 0x2004 != 0).then(|| 18 + u8::from(bit(6)) + if bit(13) { 2 } else { 0 });
    (Some(raster), ray)
}

/// `XH_GPU_SHADOW_HAIR` (acts only with `XH_GPU_SHADOW_NO_RAYS` on, in its
/// edit of the words): bits cleared from and set on every tile's word after
/// the ray bits are cleared.
/// - `raster`: bit 0 on every word: a tile the classifier left at 0 gets a
///   per-pixel shadow too (the head's inside in run rq1).
/// - `cascades`: bit 1 on every word.
/// - `uniform`: bits 0 and 1 on every word: one kernel family for all tiles,
///   so a pixel's shadow no longer depends on its tile's class.
/// - `nocascades`: bit 0 on, bit 1 off on every word.
///
/// shortcut: a per-pixel test against the sun cascades everywhere costs the
/// GPU the raster kernels' time over every tile (about 3.4 ms a frame for
/// the tiles they do now); hair still has no shadow of its own (no hair in
/// the cascades): a backlit head is lit where the cascades see nothing in
/// front of it, evenly instead of in squares.
pub(crate) fn mode() -> (u32, u32) {
    static MODE: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_SHADOW_HAIR").as_deref() {
        Ok("raster") => (0, 1),
        Ok("cascades") => (0, 2),
        Ok("uniform") => (0, 3),
        Ok("nocascades") => (2, 1),
        _ => (0, 0),
    })
}

/// Tiles on each list (0-17 raster, 18-21 rays, 22: on none).
pub(crate) fn census(words: &[u32], flags: u32) -> [u32; 23] {
    let mut n = [0u32; 23];
    for &word in words {
        match lists_of(word, flags) {
            (None, _) => n[22] += 1,
            (Some(r), ray) => {
                n[r as usize] += 1;
                if let Some(ray) = ray {
                    n[ray as usize] += 1;
                }
            }
        }
    }
    n
}

/// The census as text: `list:count` for the lists that have tiles.
pub(crate) fn census_text(n: &[u32; 23]) -> String {
    let v: Vec<String> = n
        .iter()
        .enumerate()
        .filter(|(_, c)| **c != 0)
        .map(|(l, c)| {
            if l == 22 {
                format!("none:{c}")
            } else {
                format!("{l}:{c}")
            }
        })
        .collect();
    v.join(" ")
}

/// A colour a raster list (black: on no list); a tile also on a ray list
/// gets a white corner.
fn colour(list: Option<u8>) -> [u8; 3] {
    const P: [[u8; 3]; 18] = [
        [128, 128, 128],
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
        [250, 190, 212],
        [0, 128, 128],
        [220, 190, 255],
        [170, 110, 40],
        [255, 250, 200],
        [128, 0, 0],
        [170, 255, 195],
        [128, 128, 0],
    ];
    list.map_or([0, 0, 0], |l| P[l as usize % 18])
}

/// A picture of the tiles' raster lists, 16 pixels a tile, as a 24-bit BMP
/// (list colours above; a white 4-pixel corner on tiles also on a ray list;
/// grid lines dark). The legend goes to the log with the census.
pub(crate) fn picture(
    words: &[u32],
    across: usize,
    flags: u32,
    path: &std::path::Path,
) -> std::io::Result<()> {
    if across == 0 {
        return Ok(());
    }
    let down = words.len() / across;
    let (w, h) = (across * 16, down * 16);
    let row = (w * 3 + 3) & !3;
    let mut out = Vec::with_capacity(54 + row * h);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&((54 + row * h) as u32).to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        let start = out.len();
        for x in 0..w {
            let (lists, ray) = lists_of(words[(y / 16) * across + x / 16], flags);
            let (px, py) = (x % 16, y % 16);
            let c = if px == 0 || py == 0 {
                [32, 32, 32]
            } else if ray.is_some() && px < 5 && py < 5 {
                [255, 255, 255]
            } else {
                colour(lists)
            };
            out.extend_from_slice(&[c[2], c[1], c[0]]);
        }
        out.resize(start + row, 0);
    }
    std::fs::write(path, out)
}

/// The title's per-tile raster shadow kernels (`CS_ShadowRenderTiled*`): each
/// takes the list named by b27 dword 0 & 31 (240cb516 0xc0); the collector in
/// `draw.rs` `shadow_no_rays` logs which.
pub(crate) const RASTER_KERNELS: [(&str, &str); 18] = [
    ("191ecaed66eea3b1", "Cascades"),
    ("65de113e23fa4fdd", "Misc"),
    ("be6ce5d849d51127", "CascadesCB"),
    ("804b342cb4b9d1e9", "MiscCB"),
    ("ab5455fc6abb804f", "CascadesAlpha"),
    ("922e1d0ee1e19a85", "CascadesAlphaCB"),
    ("31d703207b51549a", "MiscAlpha"),
    ("240cb516c1af0bc3", "MiscHair"),
    ("1d44a723bdebbf27", "MiscHairAlpha"),
    ("ce79e9eba7ae0348", "CascadesPPPC"),
    ("466ec41d3f9d24c0", "MiscPPPC"),
    ("20b78ee12ecdb57d", "CascadesCBPPPC"),
    ("56f3bf2d9388e5a7", "MiscCBPPPC"),
    ("d7db57731ada919b", "CascadesAlphaPPPC"),
    ("f133e35efed2a48a", "CascadesAlphaCBPPPC"),
    ("fa0bd10a35bfef3c", "MiscAlphaPPPC"),
    ("b4b0427232707598", "MiscHairPPPC"),
    ("abd7a22106898c66", "MiscHairAlphaPPPC"),
];

/// The last frame (`Run::frame`) in which the tiled sun shadow chain ran.
static CHAIN_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// The clear or the classifier of the sun shadow chain was dispatched.
pub(crate) fn chain_ran(frame: u32) {
    CHAIN_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the chain ran in `frame` (before now).
pub(crate) fn chain_ran_in(frame: u32) -> bool {
    CHAIN_FRAME.load(std::sync::atomic::Ordering::Relaxed) == frame
}

/// Pixel programs gated by b5 dword 12 that read t71 and the class words
/// (`XH_GPU_SHADOW_STALE`): `TL_PS_PBR_MATERIAL_HAIR`.
pub(crate) const STALE_READERS: [&str; 1] = ["e5a6ec7657990b89"];

#[cfg(test)]
mod tests {
    use super::*;

    const FLAGS: u32 = 0x3f27_7f84; // b26 dword 0 in run rd3: flag bit 8 set

    #[test]
    fn lists_as_the_title_makes_them() {
        assert_eq!(lists_of(0, FLAGS), (None, None));
        assert_eq!(lists_of(0x4, FLAGS), (None, None));
        assert_eq!(lists_of(0x1, FLAGS), (Some(3), None));
        assert_eq!(lists_of(0x1, 0), (Some(1), None));
        assert_eq!(lists_of(0x3, FLAGS), (Some(2), None));
        assert_eq!(lists_of(0x203, FLAGS), (Some(9), None));
        assert_eq!(lists_of(0x603, FLAGS), (Some(13), None));
        assert_eq!(lists_of(0x401, FLAGS), (Some(6), None));
        assert_eq!(lists_of(0x45, FLAGS), (Some(3), Some(19)));
        assert_eq!(lists_of(0x2001, FLAGS), (Some(3), Some(20)));
        assert_eq!(lists_of(0x2045, FLAGS), (Some(3), Some(21)));
    }

    #[test]
    fn census_counts_every_tile() {
        let n = census(&[0, 1, 3, 0x45], FLAGS);
        assert_eq!((n[22], n[3], n[2], n[19]), (1, 2, 1, 1));
        assert_eq!(census_text(&n), "2:1 3:2 19:1 none:1");
    }
}
