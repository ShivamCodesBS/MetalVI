//! The Metal host backend (macOS): the half of the console's D3D12 that
//! `host.rs` is on Windows, behind the seam `null.rs` describes.
//!
//! Chosen when the process runs on macOS unless `XH_GPU=null` names the "no
//! host backend" mode. What this pass does and does not do:
//!
//! * **Real**: a Metal device and queue; host textures for the title's
//!   render targets, depth buffers and (on demand) the textures it fills
//!   itself, detiled from title memory ([`textures`]); views of title
//!   memory as Metal buffers without copying ([`buffers`]); the title's
//!   command lists recorded call by call ([`record`]) and run at
//!   `ExecuteCommandLists` ([`exec`]): clears, copies between textures and
//!   buffers, bottom-of-pipe writes, with every draw and dispatch turned
//!   into a full draw record; `PresentX` showing the title's plane texture
//!   in the window's `CAMetalLayer` ([`present`]).
//! * **Title shaders**: the title's shaders are console machine code that
//!   `victory-shader` turns into DXIL, and Apple's Metal Shader Converter
//!   turns DXIL into Metal libraries (`xenora-shader-metal`, driven by
//!   [`shader`]). A pipeline whose stages translate gets Metal pipeline
//!   states ([`pipeline`]), and its draws and dispatches are encoded with
//!   the converter's binding model ([`draw`], [`heaps`]). What does not
//!   translate, build or encode is skipped and counted under its reason
//!   ([`stats`]), never approximated.
//! * **Debug visualisation** (`XH_GPU_DEBUG=1`, [`present`]): bars drawn by
//!   a hand-written shader over the presented frame. It is labelled in the
//!   log and is not the title's output. `XH_GPU_WIREFRAME=1` ([`wire`]):
//!   the title's geometry as lines in flat colours, its pixel stages
//!   replaced, shown from an overlay of the backend's: not title output
//!   either.
//!
//! Environment: `XH_GPU=null` (no backend), `XH_GPU_DEBUG=1` (overlay),
//! `XH_GPU_UPLOAD_TEST=<n>` (each second, upload up to `n` of the title's
//! own textures that nothing used yet and log the result: exercises the
//! detiling and upload path on real data while no draw samples them),
//! `XH_GPU_SCREENSHOT=<dir>` (write what was presented as BMP files),
//! `XH_GPU_WIREFRAME=1` or `after:<seconds>` (the wireframe view, from the
//! start or from that long after it), `XH_GPU_KEEP_VIEWS=0` (buffers over
//! title memory made anew in every submission, not kept until the memory
//! service reports their mapping replaced), `XH_GPU_RESIDENCY_SET=0` (what
//! heap entries point at named to every encoder, not made resident through
//! a residency set on the queue), `XH_GPU_TRACE_CALLS=<n>` and
//! `XH_GPU_HEAP_SYNC_TEST=1` (debugging aids), `XH_GPU_EAGER_SHADERS=0`
//! (translate a pipeline's shaders at its first draw, not when the title
//! creates it), `XH_SHADER_METAL_CACHE=<dir>` and `XH_METALIRCONVERTER`
//! (the shader crate's cache and converter).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

pub(crate) mod ablate;
pub(crate) mod ambient;
pub(crate) mod archive;
pub(crate) mod arena;
pub(crate) mod atomic_textures;
pub(crate) mod blame;
pub(crate) mod budget;
pub(crate) mod buffers;
pub(crate) mod clear;
pub(crate) mod detile;
pub(crate) mod direct;
pub(crate) mod directory;
pub(crate) mod validate;
/// For a fatal fault's handler (`xenora_host::dbg::FAULT_NOTE`).
pub use directory::fault_note as directory_fault_note;
/// For the host's hook on the structure builder's exports (`xenora_host::bvh_hook::RECORD`).
pub use directory::record_build as directory_record_build;
/// For the report of a trap the title raised itself (`xenora_host::dbg::BUILDER_NOTE`).
pub use directory::register_note as directory_register_note;
/// For the title-exception report (`xenora_host::dbg::FLOAT_POINTER_NOTE`).
pub use directory::float_pointer_note as directory_float_pointer_note;

/// Live runtime graphics settings adjustable from the in-game `F10` HUD overlay.
pub mod live_settings {
    pub fn rcas() -> f32 { super::present::rcas_sharpness() }
    pub fn set_rcas(v: f32) { super::present::set_rcas_sharpness(v); }
    pub fn exposure_ev() -> f32 { super::present::exposure_ev() }
    pub fn set_exposure_ev(v: f32) { super::present::set_exposure_ev(v); }
    pub fn destipple() -> f32 { super::lit::destipple() }
    pub fn set_destipple(v: f32) { super::lit::set_destipple(v); }
    pub fn framegen_mode() -> u8 { super::framegen::mode_code() }
    pub fn set_framegen_mode(code: u8) { super::framegen::set_mode_code(code); }
    pub fn framegen_pace() -> bool { super::framegen::pace_enabled() }
    pub fn set_framegen_pace(on: bool) { super::framegen::set_pace_enabled(on); }
    pub fn present_drain() -> bool { super::present::present_drain_full() }
    pub fn set_present_drain(on: bool) { super::present::set_present_drain_full(on); }
    pub fn async_queue() -> usize { super::exec::behind_most() }
    pub fn set_async_queue(n: usize) { super::exec::set_behind_most(n); }
}

/// Stable hex digest of the shader translator + active `XH_SHADER_*` / `VICTORY_*`
/// switches. Changes only when shader translation output can change (not on unrelated
/// `victory-gpu` / `victory-hle` rebuilds).
pub fn shader_fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    let backend = std::env::var("XH_SHADER_BACKEND").unwrap_or_else(|_| "dxil".into());
    h.update(backend.trim().to_ascii_lowercase().as_bytes());
    h.update(&[0]);
    let tx = victory_shader::emit::translation_fingerprint();
    h.update(&(tx.len() as u64).to_le_bytes());
    h.update(&tx);
    let msl = victory_shader::emit::msl_fingerprint();
    h.update(&(msl.len() as u64).to_le_bytes());
    h.update(&msl);
    h.finalize().to_hex().to_string()
}
pub(crate) mod draw;
pub(crate) mod drawn;
pub(crate) mod dump;
pub(crate) mod exec;
pub(crate) mod flow;
pub(crate) mod format;
pub(crate) mod g0;
pub(crate) mod gputime;
pub(crate) mod hairshadow;
pub(crate) mod heaplayout;
pub(crate) mod heaps;
pub(crate) mod lit;
pub(crate) mod framegen;
pub(crate) mod metalfx;
pub mod ffx;
pub(crate) mod indirect;
pub(crate) mod passdesc;
pub(crate) mod pipeline;
pub(crate) mod plane;
pub(crate) mod present;
pub(crate) mod readable;
pub(crate) mod record;
pub(crate) mod rootsig;
pub mod rt_accel;
pub(crate) mod native_cs;
pub(crate) mod capture_cs;
pub(crate) mod rt_common;
pub(crate) mod rt_collision;
pub(crate) mod rt_distant_shadow_32;
pub(crate) mod rt_distant_shadow_leak_plug;
pub(crate) mod rt_distant_shadow_leak_plug_upsample;
pub(crate) mod rt_gather_vbuffer;
pub(crate) mod rt_distant_shadow_upsample;
pub(crate) mod rt_reflection_shadows;
pub(crate) mod rt_screen_probes;
pub(crate) mod rt_shadow_rays;
pub(crate) mod rt_tracers;
pub(crate) mod rt_vbuffer;
pub(crate) mod sampler;
pub(crate) mod shader;
pub(crate) mod standin;
pub(crate) mod stats;
pub use stats::{memory_census, memory_census_ranges, memory_owner_ranges};
pub(crate) mod texback;
pub(crate) mod textures;
pub(crate) mod watch;
pub(crate) mod wire;

/// A Metal object shared between the title's threads. Devices, queues,
/// libraries and pipeline states say they are free-threaded in the
/// bindings; resources (textures, buffers) are documented as such by Apple
/// but not marked, which this adds. Command buffers and encoders are not
/// and never go in one.
pub(crate) struct Shared<T: objc2::Message>(pub(crate) Retained<T>);
// SAFETY: see above: only ever wraps Metal resources and layers, whose
// methods may be called from any thread.
unsafe impl<T: objc2::Message> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: objc2::Message> Sync for Shared<T> {}
impl<T: objc2::Message> std::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T: objc2::Message> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Shared(self.0.clone())
    }
}

pub(crate) type Texture = Shared<ProtocolObject<dyn objc2_metal::MTLTexture>>;
pub(crate) type Buffer = Shared<ProtocolObject<dyn objc2_metal::MTLBuffer>>;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_UNTRACKED_BUFFERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XH_GPU_UNTRACKED_BUFFERS=1` (off by default): allocates `StorageModeShared`
/// Metal buffers with `MTLResourceOptions::HazardTrackingModeUntracked` so the
/// AGX Metal driver skips per-draw/per-dispatch buffer hazard-graph synthesis on
/// the CPU, relying on explicit pass-boundary `MTLFence` synchronization and
/// intra-pass `memoryBarrierWithScope` barriers.
pub(crate) fn untracked_buffers() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_UNTRACKED_BUFFERS.with(|t| t.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_UNTRACKED_BUFFERS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("XH_GPU_UNTRACKED_BUFFERS=1: shared GPU buffers use HazardTrackingModeUntracked with explicit pass fences");
        }
        on
    })
}

#[inline]
pub(crate) fn shared_buffer_options() -> objc2_metal::MTLResourceOptions {
    if untracked_buffers() {
        objc2_metal::MTLResourceOptions::StorageModeShared
            | objc2_metal::MTLResourceOptions::HazardTrackingModeUntracked
    } else {
        objc2_metal::MTLResourceOptions::StorageModeShared
    }
}

/// The command queue everything is submitted to: the current one. After a
/// command buffer the GPU gave up (a hang, an address fault) it ignores
/// what the same queue submits next ("ignored for causing prior GPU
/// errors"), so the backend goes on with a new queue ([`Queue::renew`]).
/// The earlier ones are kept: command buffers of theirs may still be about.
pub(crate) struct Queue {
    now: std::sync::atomic::AtomicPtr<ProtocolObject<dyn MTLCommandQueue>>,
    renewed: std::sync::atomic::AtomicU64,
}

impl Queue {
    fn new(queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Queue {
        Queue { now: std::sync::atomic::AtomicPtr::new(Retained::into_raw(queue)), renewed: std::sync::atomic::AtomicU64::new(0) }
    }

    /// A new queue on `device` from now on; false if none was made (or too
    /// many were already: something fails every time).
    pub(crate) fn renew(&self, device: &ProtocolObject<dyn MTLDevice>) -> bool {
        if self.renewed.load(Ordering::Relaxed) >= 64 {
            return false;
        }
        let Some(queue) = device.newCommandQueue() else { return false };
        heaps::requeue(&queue);
        arena::requeue(&queue);
        textures::requeue_heaps(&queue);
        self.renewed.fetch_add(1, Ordering::Relaxed);
        // (The one before is not released.)
        self.now.store(Retained::into_raw(queue), Ordering::Release);
        true
    }
}

impl std::ops::Deref for Queue {
    type Target = ProtocolObject<dyn MTLCommandQueue>;
    fn deref(&self) -> &Self::Target {
        // SAFETY: a queue made by `new` or `renew`, never released.
        unsafe { &*self.now.load(Ordering::Acquire) }
    }
}

pub(crate) struct Host {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Queue,
    /// `XH_GPU_DEBUG=1`.
    pub(crate) debug: bool,
}

impl Host {
    /// The system's default device and one queue on it.
    pub(crate) fn new() -> Option<Host> {
        archive::prune_usage_db();
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue()?;
        let overlay = std::env::var("XH_GPU_DEBUG").is_ok_and(|v| v != "0" && !v.is_empty());
        tracing::info!(
            device = %device.name(),
            unified_memory = device.hasUnifiedMemory(),
            bc_textures = device.supportsBCTextureCompression(),
            working_set_mb = device.recommendedMaxWorkingSetSize() >> 20,
            max_buffer_mb = device.maxBufferLength() >> 20,
            debug_overlay = overlay,
            wireframe = wire::enabled(),
            shader_translator = shader::available(),
            "Metal host backend: clears, copies and presentation are real; draws and dispatches run with the title's shaders as the shader translator and the Metal Shader Converter make them, and are counted and skipped where they do not"
        );
        if !device.supportsBCTextureCompression() {
            tracing::warn!("this Metal device has no BC texture compression: the title's block-compressed textures cannot be uploaded");
        }
        Some(Host { device, queue: Queue::new(queue), debug: overlay })
    }
}

/// The backend, made on first use; `None` in the "no host backend" mode
/// (`XH_GPU=null`, or no Metal device) and in this crate's own unit tests,
/// which use [`test_host`] where they want one (and [`on_in_this_test`] to
/// have the seam's hooks see it).
pub(crate) fn host() -> Option<&'static Host> {
    #[cfg(test)]
    {
        if IN_TEST.get() { test_host() } else { None }
    }
    #[cfg(not(test))]
    {
        static HOST: OnceLock<Option<Host>> = OnceLock::new();
        HOST.get_or_init(|| {
            if std::env::var("XH_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("null")) {
                tracing::info!("XH_GPU=null: no host backend (lists are counted and dropped)");
                return None;
            }
            let host = objc2::rc::autoreleasepool(|_| Host::new());
            if host.is_none() {
                tracing::warn!("no Metal device: no host backend");
            } else if std::env::var("XH_GPU_KEEP_VIEWS").map_or(true, |v| v != "0") {
                // (`XH_GPU_KEEP_VIEWS=0`: buffers over title memory are
                // made anew in every submission, as before.)
                buffers::listen();
                if arena::enabled() {
                    let _ = readable::listen();
                }
            }
            host
        })
        .as_ref()
    }
}

/// Which backend runs the title's lists: `"metal"` or `"null"`.
pub fn backend() -> &'static str {
    if host().is_some() { "metal" } else { "null" }
}

pub use stats::{HudSnapshot, hud_snapshot};

/// The window's `CAMetalLayer` (a retained-by-us pointer to one) and its
/// drawable size in pixels: presents go there from now on. Called by the
/// runtime on the main thread when it has made the title's window.
///
/// # Safety
/// `layer` is a valid `CAMetalLayer`.
pub unsafe fn attach_layer(layer: *mut c_void, width: u32, height: u32) {
    if let Some(host) = host() {
        // SAFETY: the caller's contract.
        unsafe { present::attach(host, layer, width, height) };
    }
}

static CLOSING: AtomicBool = AtomicBool::new(false);

/// The process is about to end (the window was closed): nothing is
/// presented any more, and what was presented so far is summed up.
pub fn closing() {
    if CLOSING.swap(true, Ordering::SeqCst) {
        return;
    }
    if host().is_some() {
        present::wait_idle();
        stats::final_line();
    }
}

pub(crate) fn is_closing() -> bool {
    CLOSING.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Turns the backend on for the calling test thread: the seam's hooks then
/// see [`test_host`] as [`host`] does in a run.
#[cfg(test)]
pub(crate) fn on_in_this_test(on: bool) {
    IN_TEST.set(on);
}

/// A test's own backend; `None` where the machine has no Metal device.
#[cfg(test)]
pub(crate) fn test_host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(Host::new).as_ref()
}
