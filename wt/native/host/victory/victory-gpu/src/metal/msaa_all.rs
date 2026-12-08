//! `XH_GPU_CONSERVATIVE_MSAA=all` (off by default; with `XH_GPU_CONSERVATIVE` at 4, its
//! default): every targetless conservative draw whose pixel program does not shade per
//! sample is made as the 4 draws into a pass of 4 samples at programmable positions
//! (`draw::conservative_msaa`, which tests the same 16 points of a pixel as the 16 shifted
//! draws), not only the allow-listed `ps_light_proxy_conservative` 5ad3a82b1c3cc63a of `=1`.
//!
//! Whether a pixel program shades per sample is read when its stage is made
//! (`shader::make`), from what is there without the translator: the console program's
//! `SPI_PS_INPUT_ADDR` (the sample-rate barycentrics, the ancillary VGPR that carries the
//! sample id, the sample coverage VGPR), the container's signature names (`SV_SampleIndex`,
//! `SV_Coverage`, `SV_InnerCoverage`), and the translated metallib's AIR metadata
//! (`air.sample_id`, `air.sample_mask`, which any `[[sample_id]]` or `[[sample_mask]]`
//! argument or output leaves there). A program none of these says anything of takes the 4
//! draws; one any of them names, or one that could not be read, stays on the 16 draws and is
//! counted (`conservative_x16_draws_left`), with the reason logged once for its hash.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::super::pipeline::HostPipeline;

/// Draws made as 4 draws into a pass of 4 samples (`=1` or `=all`).
pub(crate) static MSAA_DRAWS: AtomicU64 = AtomicU64::new(0);
/// Conservative draws on the grid of 4 x 4 that stayed 16 shifted draws under `=all`.
pub(crate) static X16_LEFT: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_CONSERVATIVE_MSAA=all`.
pub(crate) fn all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_CONSERVATIVE_MSAA").is_ok_and(|v| v.trim() == "all");
        if on {
            eprintln!("[xhost] XH_GPU_CONSERVATIVE_MSAA=all: targetless conservative draws whose pixel program does not shade per sample are 4 draws into a pass of 4 samples at programmable positions (the same 16 points), not 16 shifted draws");
        }
        on
    })
}

/// What each pixel program made in this process was found to be: `Ok` when it does not
/// shade per sample, else why it stays on 16 draws.
fn verdicts() -> &'static Mutex<HashMap<String, Result<(), &'static str>>> {
    static V: OnceLock<Mutex<HashMap<String, Result<(), &'static str>>>> = OnceLock::new();
    V.get_or_init(Default::default)
}

/// At the making of a pixel stage (`shader::make`): what its container and its metallib
/// say of shading per sample, kept under its hash. Nothing under `=all` off.
pub(crate) fn note(hash: &str, container: &[u8], metallib: &[u8]) {
    if !all() {
        return;
    }
    let found = verdict(container, metallib);
    verdicts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(hash.to_owned())
        .or_insert(found);
}

/// `SPI_PS_INPUT_ADDR` bits that mean the program runs per sample or reads which sample it
/// is: the sample-rate perspective (0) and linear (4) barycentrics, the ancillary VGPR (13,
/// which carries the sample id) and the sample coverage (14).
const PER_SAMPLE_INPUTS: [(u32, &str); 4] = [
    (
        0,
        "interpolates at sample positions (perspective sample barycentrics in SPI_PS_INPUT_ADDR)",
    ),
    (
        4,
        "interpolates at sample positions (linear sample barycentrics in SPI_PS_INPUT_ADDR)",
    ),
    (
        13,
        "reads the ancillary VGPR, which carries the sample id (SPI_PS_INPUT_ADDR)",
    ),
    (14, "reads the sample coverage (SPI_PS_INPUT_ADDR)"),
];

/// `Ok` when nothing read says the program shades per sample; else the first reason found.
pub(crate) fn verdict(container: &[u8], metallib: &[u8]) -> Result<(), &'static str> {
    use victory_shader::native::StageIo;
    use victory_shader::{Container, FourCC, HwStage};
    let has = |bytes: &[u8], what: &[u8]| {
        bytes
            .windows(what.len())
            .any(|w| w.eq_ignore_ascii_case(what))
    };
    if has(metallib, b"air.sample_id") {
        return Err("the translated program takes [[sample_id]] (air.sample_id in its metallib)");
    }
    if has(metallib, b"air.sample_mask") {
        return Err(
            "the translated program reads or writes [[sample_mask]] (air.sample_mask in its metallib)",
        );
    }
    for (name, why) in [
        (&b"SV_SampleIndex"[..], "its signature names SV_SampleIndex"),
        (b"SV_InnerCoverage", "its signature names SV_InnerCoverage"),
        (b"SV_Coverage", "its signature names SV_Coverage"),
    ] {
        if has(container, name) {
            return Err(why);
        }
    }
    let Ok(c) = Container::parse(container) else {
        return Err("its container does not parse");
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Err("its container has no native program part");
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return Err("its native programs do not read");
    };
    let Some(StageIo::Ps { input_addr, .. }) = programs
        .iter()
        .find(|p| p.stage == HwStage::Ps)
        .map(|p| &p.io)
    else {
        return Err("no native pixel program with pixel inputs in its container");
    };
    for (bit, why) in PER_SAMPLE_INPUTS {
        if input_addr >> bit & 1 != 0 {
            return Err(why);
        }
    }
    Ok(())
}

/// Whether the conservative draw of `pipeline` on the grid of 4 takes the 4 draws into a
/// pass of 4 samples: the hashes of `=1` or a list as before, and under `=all` any pixel
/// program found not to shade per sample. Each pixel hash is logged once, matched or not.
pub(crate) fn wanted(pipeline: &HostPipeline) -> bool {
    let pixel = match &pipeline.pixel {
        Some(Ok(p)) => p,
        _ => {
            if all() {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) == 0 {
                    tracing::info!(
                        "XH_GPU_CONSERVATIVE_MSAA=all: a conservative draw with no pixel program on the host stays 16 shifted draws"
                    );
                }
            }
            return false;
        }
    };
    if super::conservative_msaa(&pixel.hash) {
        return true;
    }
    if !all() {
        return false;
    }
    static SAID: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let found = verdicts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(pixel.hash.as_str())
        .copied()
        .unwrap_or(Err("its pixel stage was not looked at when it was made"));
    let mut said = SAID
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !said.contains(pixel.hash.as_str()) {
        said.insert(pixel.hash.clone());
        match found {
            Ok(()) => {
                tracing::info!(pixel = %pixel.hash, "XH_GPU_CONSERVATIVE_MSAA=all: a pixel program matched: its conservative draws are 4 draws into a pass of 4 samples")
            }
            Err(why) => {
                tracing::info!(pixel = %pixel.hash, why, "XH_GPU_CONSERVATIVE_MSAA=all: a pixel program stays on 16 shifted draws")
            }
        }
    }
    found.is_ok()
}

/// Counts a targetless conservative draw: made as 4 draws into 4 samples, or (on the grid of
/// 4 under `=all`) left as 16.
pub(crate) fn counted(grid: u32, msaa: bool) {
    if msaa {
        MSAA_DRAWS.fetch_add(1, Relaxed);
    } else if grid == 4 && all() {
        X16_LEFT.fetch_add(1, Relaxed);
    }
}

/// The stats line (`XH_STATS`), since the last one, while `=all` is on or a draw took 4
/// samples.
pub(crate) fn stats_line(frames: u64) {
    static LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let now = (MSAA_DRAWS.load(Relaxed), X16_LEFT.load(Relaxed));
    if !all() && now.0 == 0 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (msaa, left) = (now.0 - last.0, now.1 - last.1);
    *last = now;
    tracing::info!(
        frames,
        conservative_msaa_draws = msaa,
        conservative_x16_draws_left = left,
        "XH_GPU_CONSERVATIVE_MSAA (since the last line): targetless conservative draws made as 4 draws into a pass of 4 samples, and those on the grid of 4 that stayed 16 shifted draws (the reason is logged once per pixel hash)"
    );
}

#[cfg(test)]
mod tests {
    use super::verdict;

    #[test]
    fn sample_markers_in_the_metallib_or_signature_keep_16_draws() {
        assert!(verdict(b"", b"xx air.sample_id yy").is_err());
        assert!(verdict(b"", b"xx air.sample_mask_in yy").is_err());
        assert!(verdict(b"..sv_sampleindex..", b"").is_err());
        assert!(verdict(b"..SV_Coverage..", b"").is_err());
        // (Nothing to read: not taken.)
        assert!(verdict(b"not a container", b"air.position").is_err());
    }

    /// The light proxies' pixel program, from the captured containers, when they are on disk.
    #[test]
    fn the_light_proxy_pixel_program_takes_4_samples() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../../analysis/shaders/captured/shaders/5ad3a82b1c3cc63a.pixel.dxbc"
        );
        let Ok(container) = std::fs::read(file) else {
            return;
        };
        assert_eq!(verdict(&container, b""), Ok(()));
    }

    /// Of all captured pixel containers on disk: how many take the 4 samples (a census; it
    /// asserts only that the reader reads them).
    #[test]
    fn census_of_captured_pixel_programs() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../../analysis/shaders/captured/shaders"
        );
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut by: std::collections::BTreeMap<&'static str, u32> = Default::default();
        for e in entries.flatten() {
            let path = e.path();
            if !path.to_string_lossy().ends_with(".pixel.dxbc") {
                continue;
            }
            let Ok(c) = std::fs::read(&path) else {
                continue;
            };
            *by.entry(verdict(&c, b"").err().unwrap_or("takes 4 samples"))
                .or_default() += 1;
            // (That the inputs are read at all: programs that read the pixel position.)
            let addr = victory_shader::Container::parse(&c)
                .ok()
                .and_then(|c| {
                    c.part(victory_shader::FourCC::DXIL)
                        .and_then(|p| victory_shader::native_programs(p.data).ok())
                })
                .and_then(|p| {
                    p.into_iter().find_map(|p| match p.io {
                        victory_shader::native::StageIo::Ps { input_addr, .. } => Some(input_addr),
                        _ => None,
                    })
                });
            if addr.is_some_and(|a| a & 0xf00 != 0) {
                *by.entry("(of all: reads the pixel position)").or_default() += 1;
            }
        }
        eprintln!("{by:#?}");
        assert!(
            by.get("its container does not parse").copied().unwrap_or(0)
                < by.values().sum::<u32>().max(1)
        );
    }
}
