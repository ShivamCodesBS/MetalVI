//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "win64"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `victory census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
pub mod dstorage;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
// xhost: module loading, debug output and exits are xenora-host's services off Windows.
#[cfg(windows)]
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
pub mod rpcrt4;
pub mod speech;
pub mod storage;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    // xhost: the numbered stubs' handlers, before any interface table reaches the title.
    xgameruntime::install();
    let mut all = vec![
        #[cfg(windows)]
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    // xhost: not registered off Windows (nothing of the title imports it there).
    #[cfg(windows)]
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xsystem::module());
    all
}

/// What the audio hardware modules have done so far, for the runtime's counters: the
/// decoders that feed the title's mixer, and the DSP's blocks (computed, or silent for want of a response).
pub fn audio_counters() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(
        "decoded: opus {} packets ({} frames, {} bad), xma {} frames ({} bad); dsp blocks answered with silence {}, computed {} ({} ms)",
        apu::PACKETS.load(Relaxed),
        apu::FRAMES.load(Relaxed),
        apu::BAD_PACKETS.load(Relaxed),
        audio::XMA_FRAMES.load(Relaxed),
        audio::XMA_BAD_FRAMES.load(Relaxed),
        dsp::BLOCKS.load(Relaxed),
        dsp::COMPUTED.load(Relaxed),
        dsp::NANOS.load(Relaxed) / 1_000_000,
    )
}
