//! The title's console wave64 compute programs that only the last forms of [`super::emit`]
//! give 32-lane waves: the wave-wide branches ([`super::widen`]) tried after every other form
//! failed, and the exact forms once more with `s_wqm` the identity
//! ([`crate::structure::with_compute_wqm`]). Run on the captured containers of the title
//! (`XH_DUMP_SHADERS`; the directory in `VICTORY_CAPTURE`, else the capture of the world on
//! this machine), and skipped where they are not there.
//!
//! What these show: each program translates on a host of 32-lane waves and asks for waves of
//! 32 (Apple's converter refuses `WaveSize(64)`: "compile 6 (UnsupportedWaveSize)"). That the
//! wave-wide form computes what the console does is shown by `wave64_tests` on a 32-lane
//! D3D12 device (`a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide`), which the
//! programs here use unchanged.

use std::path::PathBuf;

use super::lower;

fn capture() -> Option<PathBuf> {
    let dir = std::env::var_os("VICTORY_CAPTURE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/path/to/GTA/analysis/shaders/captured-world/shaders"));
    dir.is_dir().then_some(dir)
}

/// `hash`'s compute container translated for a host of 32-lane waves, and the wave size it
/// asks for; None (and a line) where the capture is not on this machine.
fn translated(hash: &str) -> Option<(Result<super::HostShader, crate::ShaderError>, Option<u32>)> {
    let Some(dir) = capture() else {
        eprintln!("no capture of the title on this machine; {hash} not translated");
        return None;
    };
    let Ok(container) = std::fs::read(dir.join(format!("{hash}.compute.dxbc"))) else {
        eprintln!("{hash} is not in the capture; not translated");
        return None;
    };
    // (as on Metal: 32-lane waves, no 64-bit floats)
    let was = lower::THREAD_MAX_WAVE.replace(Some(32));
    let doubles = lower::TEST_DOUBLES.replace(Some(false));
    super::LAST_WAVE.set(None);
    let r = super::translate(&container);
    let wave = super::LAST_WAVE.get().flatten();
    lower::THREAD_MAX_WAVE.set(was);
    lower::TEST_DOUBLES.set(doubles);
    Some((r, wave))
}

fn runs_in_waves_of_32(hash: &str, what: &str) {
    let Some((r, wave)) = translated(hash) else {
        return;
    };
    if let Err(e) = &r {
        panic!("{what} ({hash}): {e}");
    }
    assert_eq!(wave, Some(32), "{what} ({hash}) asks for waves of {wave:?}");
    // and no 64-bit floats, which Metal does not have (Apple's converter aborts on them)
    let dxil = r.expect("translated").dxil;
    let c = crate::dxbc::Container::parse(&dxil).expect("the DXIL container");
    let features = c.part(crate::dxbc::FourCC::SFI0).map_or(0, |p| p.data[0]);
    assert_eq!(features & 1, 0, "{what} ({hash}) declares 64-bit floats");
}

// Refused before as "a lane mask exchanged where not every lane runs": a spin loop on a
// flag in a buffer (`buffer_load_dword ... glc`, at most 65,536 rounds) that the wave leaves
// when some lane saw the flag (SCC of `s_orn2_b64`, at 0x218), inside a per-lane branch.

#[test]
fn fsr4_pass_7_runs_in_waves_of_32() {
    runs_in_waves_of_32("17af85f170e66f30", "fsr4_model_v07_fp8_no_scale_pass7");
}

#[test]
fn fsr4_pass_8_runs_in_waves_of_32() {
    runs_in_waves_of_32("477b52e73ddeb6f2", "fsr4_model_v07_fp8_no_scale_pass8");
}

#[test]
fn fsr4_pass_9_runs_in_waves_of_32() {
    runs_in_waves_of_32("8b437ab61d8008fe", "fsr4_model_v07_fp8_no_scale_pass9");
}

// Translated before for waves of 64 only (LDS written and read inside lane branches in a
// group of one console wave), which the converter refuses. They count their lanes as a wave
// sum of 1.0 in doubles (`v_add_f64` over DPP rows, 0x5c4 to 0x680 in the first), which
// `Lower::f64_count_sum` and `Lower::f64_sum_in_f32` make without doubles.

#[test]
fn tiled_volumetrics_run_in_waves_of_32() {
    runs_in_waves_of_32("5dc3b25986622949", "CS_TransmissionVolumetrics_Tiled");
}

#[test]
fn tiled_volumetrics_of_local_lights_run_in_waves_of_32() {
    runs_in_waves_of_32(
        "6f225b641c5b0708",
        "CS_TransmissionVolumetrics_Tiled_LocalLights",
    );
}

// Refused before by the converter (waves of 64): the early-out left out, a sampler built
// inside a skip under the mask saved before `s_wqm_b64 exec, exec` was not known after the
// join ("a descriptor neither loaded nor built" at 0x4d0), so no form of 32-lane waves was
// left. With `s_wqm` the identity, and the descriptor known by the lanes that run the access.

#[test]
fn the_glass_prefilter_runs_in_waves_of_32() {
    runs_in_waves_of_32("2da4beb386509b77", "CS_AlphTransmissionPrefilterMip");
}
