//! The macOS side of the title's window (part of the `xhost` binary).
//!
//! AppKit wants the process's real main thread, so `main` hands it over
//! here once the title is loaded: the guest's main thread is a pthread of
//! its own (started by `main` just before), and this thread runs the
//! `NSApplication` run loop until the process ends.
//!
//! The title creates its window through the `CreateWindowExA` service, which
//! records it (`services::sys_misc::windows`). A timer on the run loop looks
//! for that record and then opens an `NSWindow` whose content view is backed
//! by a `CAMetalLayer`, which is handed to the Metal backend
//! (`victory_gpu::metal::attach_layer`) to present into.
//!
//! Size: the title asks for a size in pixels (1920x1080 on the console,
//! whatever it renders at). The window's content is that many *pixels* of
//! the display: on a Retina display its size in points is the request
//! divided by the backing scale, so the drawable is exactly the requested
//! size. A request larger than the screen is scaled down to fit, keeping
//! its shape.
//!
//! `XH_WINDOW_SIZE=<w>x<h>` (pixels) sets the window's size instead; without
//! it the window is as large as the title's output (`XH_TITLE_OUTPUT`, else
//! what the title asked for). The window can be resized, keeping its shape.
//! `XH_WINDOW_MODE=fullscreen`: the window goes into macOS full screen once
//! it is open (Ctrl-Cmd-F, in the menu, switches at any time). Whenever the
//! content's size changes, the layer's drawable is given the content's
//! shape, no larger than the picture shown in it needs ([`drawable_for`]);
//! the present pass places the title's picture in it keeping its shape.
//!
//! Closing the window, or Quit (Cmd-Q) from the menu, ends the process:
//! the backend is told (it sums up its run), output is flushed, and the
//! process exits with status 0 without running exit handlers, because the
//! guest's threads are still running title code and must not see the
//! runtime torn down under them.
//!
//! `XH_WINDOW=0`, or a process without a window server session: no window
//! and no AppKit; the main thread only waits for the guest, as before (the
//! Metal backend still runs, unseen).
//! `XH_WINDOW_TEST=close:<seconds>` or `quit:<seconds>`: that long after the
//! window opened, do what the user's click on its close button
//! (`performClose:`) or Quit in the menu (`terminate:`) does, so that a run
//! nobody watches can check both ways out.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSBackingStoreType, NSEvent, NSMenu, NSMenuItem,
    NSResponder, NSScreen, NSView, NSWindow, NSWindowStyleMask,
};
use objc2_foundation::{
    NSActivityOptions, NSNotification, NSObject, NSObjectProtocol, NSPoint, NSProcessInfo, NSRect, NSSize, NSString, NSTimer,
};
use objc2_quartz_core::CAMetalLayer;
use xenora_host::services::sys_misc;

/// Ends the process now: see the module notes for why not through `exit`.
pub fn end(code: i32, why: &str) -> ! {
    eprintln!("[xhost] {why}: ending the process with status {code}");
    victory_gpu::metal::closing();
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: flushes C streams, then leaves without exit handlers.
    unsafe {
        libc::fflush(std::ptr::null_mut());
        libc::_exit(code)
    }
}

/// One point in the title-bar HUD's rolling window.
struct HudSample {
    at: std::time::Instant,
    frames: u64,
    presented: u64,
    interpolated: u64,
    gpu_micros: u64,
    cpu_micros: u64,
    uploaded_bytes: u64,
}

/// Live performance telemetry state kept on the AppKit main thread (`XH_TITLE_HUD`, default on).
struct HudState {
    enabled: bool,
    base_title: String,
    ram_total_bytes: u64,
    ncpus: f64,
    last_update: std::time::Instant,
    window: VecDeque<HudSample>,
}

fn title_hud_enabled() -> bool {
    std::env::var("XH_TITLE_HUD").map_or(true, |v| v.trim() != "0")
}

fn process_cpu_micros() -> u64 {
    // SAFETY: zeroed rusage filled by the kernel for the calling process.
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &raw mut ru) != 0 {
            return 0;
        }
        let user = (ru.ru_utime.tv_sec as u64).saturating_mul(1_000_000).saturating_add(ru.ru_utime.tv_usec as u64);
        let sys = (ru.ru_stime.tv_sec as u64).saturating_mul(1_000_000).saturating_add(ru.ru_stime.tv_usec as u64);
        user.saturating_add(sys)
    }
}

fn process_ram_bytes() -> u64 {
    // SAFETY: out-parameter call with `rusage_info_v4` for the calling process.
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut info).cast()) == 0 {
            if info.ri_phys_footprint > 0 { info.ri_phys_footprint } else { info.ri_resident_size }
        } else {
            0
        }
    }
}

fn system_ram_and_cpus() -> (u64, f64) {
    let mut mem: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: read-only sysctl queries into stack scalars.
    unsafe {
        libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut mem).cast(), &raw mut len, std::ptr::null_mut(), 0);
    }
    let ncpus = std::thread::available_parallelism().map_or(1.0, |n| n.get() as f64);
    (mem, ncpus)
}

#[allow(clippy::too_many_arguments)]
fn format_hud_title(
    base: &str,
    fps: f64,
    fg_native_fps: Option<f64>,
    frame_ms: f64,
    gpu_pct: f64,
    gpu_ms: f64,
    cpu_pct: f64,
    ram_bytes: u64,
    ram_total_bytes: u64,
    vram_bytes: u64,
    vram_budget_bytes: u64,
) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    let ram_gb = ram_bytes as f64 / GIB;
    let ram_total_gb = ram_total_bytes as f64 / GIB;
    let vram_gb = vram_bytes as f64 / GIB;
    let vram_budget_gb = vram_budget_bytes as f64 / GIB;
    let ram_part = if ram_total_bytes > 0 {
        format!("RAM {ram_gb:.1}/{ram_total_gb:.0} GB")
    } else {
        format!("RAM {ram_gb:.1} GB")
    };
    let vram_part = if vram_budget_bytes > 0 {
        format!("VRAM {vram_gb:.1}/{vram_budget_gb:.1} GB")
    } else {
        format!("VRAM {vram_gb:.1} GB")
    };
    let fps_part = match fg_native_fps {
        Some(native) => format!("{fps:.1} FPS [FG · {native:.1} native] ({frame_ms:.0} ms)"),
        None => format!("{fps:.1} FPS ({frame_ms:.0} ms)"),
    };
    let gfx_part = {
        static SCALE_LABEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let scale = SCALE_LABEL.get_or_init(|| {
            let s: f32 = std::env::var("XH_TITLE_RENDER_SCALE")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0.6667);
            let w = ((1920.0 * s) / 16.0).round() as u32 * 16;
            let h = ((1080.0 * s) / 8.0).round() as u32 * 8;
            format!("{w}x{h} ({:.0}%)", s * 100.0)
        });
        static GI_BUDGET: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let gi_b = GI_BUDGET.get_or_init(|| {
            let v = std::env::var("XH_TITLE_GI").unwrap_or_default();
            if v.trim().is_empty() { "Full".to_owned() } else { v.trim().to_owned() }
        });
        let gi_q = xenora_host::title_settings::display_quality(xenora_host::title_settings::QualityField::GlobalIllum);
        let gi_part = if gi_q == "Default" {
            format!("GI:{gi_b}")
        } else {
            format!("GI:{gi_b}/{gi_q}")
        };
        let dist = xenora_host::title_settings::display(xenora_host::title_settings::DistanceField::Render);
        format!("{scale} · {gi_part} · Dist:{dist}")
    };
    let exec_part = {
        let mode = if victory_gpu::metal::live_settings::present_drain() { "Serial" } else { "Overlap" };
        let q = victory_gpu::metal::live_settings::async_queue();
        if q == 0 {
            format!("{mode}/Sync")
        } else {
            format!("{mode} Q{q}")
        }
    };
    let trace_part = {
        let gpu_t = std::env::var("XH_GPU_PASS_TIMES").is_ok_and(|v| v.trim() == "1")
            || std::env::var("METAL_CAPTURE_ENABLED").is_ok_and(|v| v.trim() == "1")
            || std::env::var("XH_GPU_DUMP").is_ok_and(|v| !v.trim().is_empty());
        let cpu_t = std::env::var("XH_GPU_BIND_TIMERS").is_ok_and(|v| v.trim() == "1");
        match (cpu_t, gpu_t) {
            (true, true) => " · [TRACE: CPU+GPU]",
            (true, false) => " · [TRACE: CPU]",
            (false, true) => " · [TRACE: GPU]",
            (false, false) => "",
        }
    };
    format!(
        "{base} — {fps_part} · {gfx_part} · {exec_part}{trace_part} · GPU {gpu_pct:.0}% ({gpu_ms:.0} ms) · CPU {cpu_pct:.0}% · {ram_part} · {vram_part}"
    )
}

impl HudState {
    fn new(base_title: String) -> Self {
        let now = std::time::Instant::now();
        let (ram_total_bytes, ncpus) = system_ram_and_cpus();
        let snap = victory_gpu::metal::hud_snapshot();
        let mut window = VecDeque::with_capacity(8);
        window.push_back(HudSample {
            at: now,
            frames: snap.frames,
            presented: snap.presented,
            interpolated: snap.interpolated,
            gpu_micros: snap.gpu_micros,
            cpu_micros: process_cpu_micros(),
            uploaded_bytes: snap.uploaded_bytes,
        });
        Self {
            enabled: title_hud_enabled(),
            base_title,
            ram_total_bytes,
            ncpus,
            last_update: now,
            window,
        }
    }

    fn tick(&mut self, window: &NSWindow) {
        if !self.enabled {
            return;
        }
        let now = std::time::Instant::now();
        if now.duration_since(self.last_update).as_millis() < 500 {
            return;
        }
        self.last_update = now;
        let snap = victory_gpu::metal::hud_snapshot();
        let cpu_micros = process_cpu_micros();
        let ram_bytes = process_ram_bytes();
        self.window.push_back(HudSample {
            at: now,
            frames: snap.frames,
            presented: snap.presented,
            interpolated: snap.interpolated,
            gpu_micros: snap.gpu_micros,
            cpu_micros,
            uploaded_bytes: snap.uploaded_bytes,
        });
        // Keep ~1.5 s of history so low-FPS scenes (3–6 FPS) stay smooth without flickering to 0.
        while self.window.len() > 2 && now.duration_since(self.window[1].at).as_millis() >= 1500 {
            self.window.pop_front();
        }
        let oldest = self.window.front().expect("non-empty hud window");
        let dt = now.duration_since(oldest.at).as_secs_f64().max(1e-3);
        let d_frames = snap.frames.saturating_sub(oldest.frames);
        let d_presented = snap.presented.saturating_sub(oldest.presented);
        let d_interpolated = snap.interpolated.saturating_sub(oldest.interpolated);
        let d_gpu_us = snap.gpu_micros.saturating_sub(oldest.gpu_micros);
        let d_cpu_us = cpu_micros.saturating_sub(oldest.cpu_micros);

        let (fps, fg_native_fps, frame_ms) = if d_interpolated > 0 && d_presented > 0 {
            let pres_fps = d_presented as f64 / dt;
            let native_fps = d_frames as f64 / dt;
            (pres_fps, Some(native_fps), (dt * 1000.0) / d_presented as f64)
        } else if d_frames > 0 {
            let fps = d_frames as f64 / dt;
            (fps, None, (dt * 1000.0) / d_frames as f64)
        } else if snap.last_frame_us > 0 {
            let ms = snap.last_frame_us as f64 / 1000.0;
            (1000.0 / ms, None, ms)
        } else {
            (0.0, None, 0.0)
        };
        let gpu_pct = ((d_gpu_us as f64) / (dt * 1e6) * 100.0).clamp(0.0, 100.0);
        let gpu_ms = if d_frames > 0 {
            (d_gpu_us as f64 / 1000.0) / d_frames as f64
        } else {
            d_gpu_us as f64 / 1000.0
        };
        let cpu_pct = ((d_cpu_us as f64) / (dt * 1e6) / self.ncpus * 100.0).clamp(0.0, 100.0);

        let title = format_hud_title(
            &self.base_title,
            fps,
            fg_native_fps,
            frame_ms,
            gpu_pct,
            gpu_ms,
            cpu_pct,
            ram_bytes,
            self.ram_total_bytes,
            snap.vram_bytes,
            snap.vram_budget_bytes,
        );
        window.setTitle(&NSString::from_str(&title));
        let d_uploaded = snap.uploaded_bytes.saturating_sub(oldest.uploaded_bytes);
        let upload_mb_per_frame = if d_frames > 0 {
            (d_uploaded as f64 / (1024.0 * 1024.0)) / d_frames as f64
        } else {
            0.0
        };
        crate::overlay::update_perf(crate::overlay::PerfMetrics {
            shown_fps: fps,
            native_fps: fg_native_fps.unwrap_or(fps),
            frame_ms,
            gpu_pct,
            gpu_ms,
            cpu_pct,
            ram_gb: ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_ram_gb: self.ram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_gb: snap.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_vram_gb: snap.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            textures_mb: snap.textures_bytes >> 20,
            streamed_mb: snap.streamed_textures_bytes >> 20,
            rt_accel_mb: snap.rt_accel_bytes >> 20,
            buffers_mb: snap.buffers_bytes >> 20,
            mirror_mb: snap.mirror_pieces_mb,
            upload_mb_per_frame,
        });
    }
}

/// What the main thread keeps of the window.
struct Shown {
    hwnd: usize,
    window: Retained<NSWindow>,
    _layer: Retained<CAMetalLayer>,
    opened: std::time::Instant,
    /// Whether mouse look has the pointer (hidden and held in place).
    captured: bool,
    hud: HudState,
    /// The layer's drawable size now, and the size of the picture the title puts out.
    drawable: (u32, u32),
    picture: (u32, u32),
}

/// The main screen's full-screen area in points: the screen less the strip beside the camera
/// housing, where there is one (a full-screen window is put below it). `None` off the main
/// thread or without a screen.
pub fn screen_area() -> Option<(f64, f64)> {
    let mtm = MainThreadMarker::new()?;
    let screen = NSScreen::mainScreen(mtm)?;
    let frame = screen.frame().size;
    let top = screen.safeAreaInsets().top.max(0.0);
    (frame.width >= 1.0 && frame.height - top >= 1.0).then_some((frame.width, frame.height - top))
}

/// `XH_WINDOW_MODE=fullscreen` (default: a window).
fn fullscreen_wanted() -> bool {
    std::env::var("XH_WINDOW_MODE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("fullscreen"))
}

/// `XH_WINDOW_SIZE=<w>x<h>`: the window's content in pixels (it is still made to fit the screen).
fn asked_window_size() -> Option<(u32, u32)> {
    let spec = std::env::var("XH_WINDOW_SIZE").ok().filter(|s| !s.trim().is_empty())?;
    let size = spec.trim().split_once(['x', 'X']).and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))).filter(|&(w, h)| w >= 320 && h >= 180);
    if size.is_none() {
        eprintln!("[xhost] XH_WINDOW_SIZE={spec}: expected <width>x<height> in pixels, at least 320x180; the window keeps the title's size");
    }
    size
}

/// The drawable for a content area of `content` pixels that shows a picture of `picture`
/// pixels: the content's shape (so that nothing is stretched), as large as the content, but
/// no larger than the picture needs to fit in it at its own size.
pub fn drawable_for(content: (u32, u32), picture: (u32, u32)) -> (u32, u32) {
    let (cw, ch) = (f64::from(content.0.max(1)), f64::from(content.1.max(1)));
    let needs = (f64::from(picture.0.max(1)) / cw).max(f64::from(picture.1.max(1)) / ch).min(1.0);
    (((cw * needs).round() as u32).max(1), ((ch * needs).round() as u32).max(1))
}

/// The content's size in pixels now.
fn content_pixels(window: &NSWindow) -> (u32, u32) {
    let scale = window.backingScaleFactor();
    let bounds = window.contentView().map(|v| v.bounds().size).unwrap_or(NSSize::new(1.0, 1.0));
    (((bounds.width * scale).round() as u32).max(1), ((bounds.height * scale).round() as u32).max(1))
}

/// `XH_WINDOW_TEST`: whether to quit (else close the window), and after
/// how many seconds.
fn self_test() -> Option<(bool, f64)> {
    let value = std::env::var("XH_WINDOW_TEST").ok()?;
    let (what, seconds) = value.split_once(':')?;
    let seconds = seconds.trim().parse().ok()?;
    match what {
        "close" => Some((false, seconds)),
        "quit" => Some((true, seconds)),
        _ => None,
    }
}

thread_local! {
    static SHOWN: RefCell<Option<Shown>> = const { RefCell::new(None) };
}

/// The content size in points and the drawable size in pixels for a
/// request of `(w, h)` pixels on a screen with `visible` points of room at
/// `scale` pixels per point.
pub fn sizes((w, h): (u32, u32), visible: (f64, f64), scale: f64) -> ((f64, f64), (u32, u32)) {
    let scale = if scale > 0.0 { scale } else { 1.0 };
    let (w, h) = (w.max(1), h.max(1));
    let (points_w, points_h) = (f64::from(w) / scale, f64::from(h) / scale);
    // Room for the title bar too.
    let room = (visible.0, (visible.1 - 40.0).max(1.0));
    let shrink = (room.0 / points_w).min(room.1 / points_h).min(1.0);
    if shrink >= 1.0 {
        return ((points_w, points_h), (w, h));
    }
    let (points_w, points_h) = ((points_w * shrink).floor().max(1.0), (points_h * shrink).floor().max(1.0));
    ((points_w, points_h), ((points_w * scale) as u32, (points_h * scale) as u32))
}

/// Opens the window for the title's `info`.
fn open(mtm: MainThreadMarker, info: &sys_misc::WindowInfo) {
    let screen = NSScreen::mainScreen(mtm);
    let (visible, scale) = match &screen {
        Some(s) => {
            let frame = s.visibleFrame();
            ((frame.size.width, frame.size.height), s.backingScaleFactor())
        }
        None => ((1920.0, 1080.0), 1.0),
    };
    let asked = (info.width.max(1) as u32, info.height.max(1) as u32);
    // The picture the title puts out, and the window for it.
    let picture = xenora_host::patch::asked_output().unwrap_or(asked);
    let wanted = asked_window_size().unwrap_or(picture);
    let (points, content) = sizes(wanted, visible, scale);
    let pixels = drawable_for(content, picture);
    let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(points.0, points.1));
    let style = NSWindowStyleMask::Titled | NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable | NSWindowStyleMask::Resizable;
    let fullscreen = fullscreen_wanted();
    // SAFETY: a plain window; it is not released when closed (we hold it).
    let window = unsafe {
        let window = NSWindow::initWithContentRect_styleMask_backing_defer(mtm.alloc(), rect, style, NSBackingStoreType::Buffered, false);
        window.setReleasedWhenClosed(false);
        window
    };
    let base_title = if info.title.is_empty() { "xhost".to_owned() } else { info.title.clone() };
    window.setTitle(&NSString::from_str(&base_title));
    let layer = CAMetalLayer::new();
    layer.setContentsScale(scale);
    // The game view takes the keyboard (so that keys the title reads are not handed up to the
    // window, which beeps at every key nobody answers) and passes the mouse to host input.
    // SAFETY: NSView's designated initializer, on the class that only adds event methods.
    let view: Retained<GameView> = unsafe { msg_send![GameView::alloc(mtm), initWithFrame: rect] };
    view.setWantsLayer(true);
    view.setLayer(Some(&layer));
    window.setContentView(Some(&view));
    window.setAcceptsMouseMovedEvents(true);
    window.makeFirstResponder(Some(&view));
    if !fullscreen {
        // (Resized by its corner, the window keeps the picture's shape.)
        window.setContentAspectRatio(NSSize::new(points.0, points.1));
    }
    window.setContentMinSize(NSSize::new(320.0, 180.0));
    // SAFETY: NSWindowCollectionBehaviorFullScreenPrimary (1 << 7): the window may go full screen.
    unsafe {
        let _: () = msg_send![&*window, setCollectionBehavior: 1usize << 7];
    }
    window.center();
    // SAFETY: a valid CAMetalLayer; the backend keeps its own reference.
    unsafe { victory_gpu::metal::attach_layer(Retained::as_ptr(&layer).cast_mut().cast(), pixels.0, pixels.1) };
    // `XH_WINDOW_NO_FOCUS=1` (the scripted test runs set it): the window is shown but
    // does not become the active application, so it neither takes the keyboard from
    // whoever is typing elsewhere nor reads their keys as the title's (Esc is Menu:
    // runs wf1 to wl1 were paused by Esc presses meant for another application).
    // Clicking the window makes it active as usual.
    if std::env::var_os("XH_WINDOW_NO_FOCUS").is_some_and(|v| v != "0") {
        window.orderFront(None);
        if fullscreen {
            eprintln!("[xhost] XH_WINDOW_MODE=fullscreen is not followed with XH_WINDOW_NO_FOCUS=1: a full-screen window would take the screen");
        }
    } else {
        window.makeKeyAndOrderFront(None);
        // Cooperative activation: the window comes forward if the system lets
        // a process started from a terminal do so, and takes nobody's focus.
        NSApplication::sharedApplication(mtm).activate();
        if fullscreen {
            window.toggleFullScreen(None);
        }
    }
    eprintln!(
        "[xhost] window {:#x} {:?}: the title asked for {}x{}, puts out {}x{}{}; content {}x{} points at scale {scale}, drawable {}x{} pixels; NSWindow number {} (backend: {})",
        info.hwnd,
        info.title,
        asked.0,
        asked.1,
        picture.0,
        picture.1,
        if fullscreen { ", going full screen" } else { "" },
        points.0,
        points.1,
        pixels.0,
        pixels.1,
        window.windowNumber(),
        victory_gpu::metal::backend(),
    );
    SHOWN.with(|s| {
        *s.borrow_mut() = Some(Shown {
            hwnd: info.hwnd,
            window,
            _layer: layer,
            opened: std::time::Instant::now(),
            captured: false,
            hud: HudState::new(base_title),
            drawable: pixels,
            picture,
        })
    });
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements; the class is only
    // used on the main thread.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "XHostAppDelegate"]
    struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    unsafe impl NSApplicationDelegate for AppDelegate {
        #[unsafe(method(applicationShouldTerminateAfterLastWindowClosed:))]
        fn should_terminate_after_last_window_closed(&self, _sender: &NSApplication) -> bool {
            true
        }

        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _notification: &NSNotification) {
            if sys_misc::mouse_captured() {
                set_pointer_associated(true);
            }
            end(0, "the window was closed or the application quit");
        }
    }

    impl AppDelegate {
        /// The timer: opens the window once the title has created its own.
        #[unsafe(method(xhostPoll:))]
        fn poll(&self, _timer: &NSTimer) {
            // Host input reads the keyboard only while we are the active application.
            sys_misc::set_app_active(NSApplication::sharedApplication(self.mtm()).isActive());
            let shown = SHOWN.with(|s| {
                let mut borrow = s.borrow_mut();
                borrow.as_mut().map(|s| {
                    // The content was resized (by hand, or into or out of full screen):
                    // the drawable takes its shape.
                    let now = drawable_for(content_pixels(&s.window), s.picture);
                    if now != s.drawable {
                        s._layer.setContentsScale(s.window.backingScaleFactor());
                        s._layer.setDrawableSize(NSSize::new(f64::from(now.0), f64::from(now.1)));
                        eprintln!("[xhost] window: content resized, drawable {}x{} pixels (was {}x{})", now.0, now.1, s.drawable.0, s.drawable.1);
                        s.drawable = now;
                    }
                    // Mouse look: the pointer is the game's while we are in front with the
                    // window's keyboard. The release keys (`XH_MOUSE_RELEASE`, default Control+Option
                    // as in VMware), Cmd-Tab or anything else that takes the focus free it, and then
                    // only a click inside the game picture takes it back: a click on the title bar,
                    // a resize or a drag does not.
                    // The pointer is taken only once no mouse button is held: during the click
                    // that brings the window forward, macOS shows the pointer again after it
                    // was hidden, and it stayed in the middle of the window, visible and still.
                    let want = sys_misc::mouse_look_on()
                        && NSApplication::sharedApplication(self.mtm()).isActive()
                        && s.window.isKeyWindow();
                    if s.captured && (!want || release_keys_held()) {
                        release_pointer();
                    }
                    let released = POINTER_RELEASED.load(std::sync::atomic::Ordering::Relaxed);
                    let take = want && !released && (s.captured || NSEvent::pressedMouseButtons() == 0);
                    if take != s.captured {
                        capture_pointer(&s.window, take);
                        s.captured = take;
                    } else if s.captured {
                        keep_pointer_hidden();
                    }
                    s.hud.tick(&s.window);
                    (s.window.clone(), s.opened.elapsed().as_secs_f64())
                })
            });
            let Some((window, open_for)) = shown else {
                if let Some(info) = sys_misc::windows().first() {
                    open(self.mtm(), info);
                }
                return;
            };
            // XH_WINDOW_TEST: once.
            thread_local! {
                static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            if let Some((quit, after)) = self_test()
                && open_for >= after
                && !DONE.replace(true)
            {
                if quit {
                    eprintln!("[xhost] XH_WINDOW_TEST: quitting as the menu's Quit does");
                    NSApplication::sharedApplication(self.mtm()).terminate(None);
                } else {
                    eprintln!("[xhost] XH_WINDOW_TEST: closing the window as a click on its close button does");
                    window.performClose(None);
                }
            }
        }
    }
);

define_class!(
    // SAFETY: NSView has no subclassing requirements beyond its initializer; the class only
    // answers responder methods, on the main thread.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "XHostGameView"]
    struct GameView;

    unsafe impl NSObjectProtocol for GameView {}

    impl GameView {
        /// Keys come to this view: host input reads the keyboard's state itself
        /// (`CGEventSourceKeyState`), so the events are only taken, never passed on (the
        /// window would beep at each). Menu keys (Cmd-Q, Ctrl-Cmd-F) are matched before this.
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        /// A click inside the game picture while another application is in front brings the
        /// window forward and also gives the pointer back to the game (one click, not two).
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            if crate::overlay::handle_key(event.keyCode(), self) {
                return;
            }
            if sys_misc::mouse_captured() && release_keys_held() {
                release_pointer();
            }
        }

        #[unsafe(method(keyUp:))]
        fn key_up(&self, _event: &NSEvent) {}

        #[unsafe(method(flagsChanged:))]
        fn flags_changed(&self, _event: &NSEvent) {
            // The release keys give the pointer back (the poll lets go of it within 50 ms).
            if sys_misc::mouse_captured() && release_keys_held() {
                release_pointer();
            }
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, event: &NSEvent) {
            motion(event);
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            motion(event);
        }

        #[unsafe(method(rightMouseDragged:))]
        fn right_mouse_dragged(&self, event: &NSEvent) {
            motion(event);
        }

        #[unsafe(method(otherMouseDragged:))]
        fn other_mouse_dragged(&self, event: &NSEvent) {
            motion(event);
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, _event: &NSEvent) {
            // A click in the game picture after a release: mouse look takes the pointer again
            // once the button is up; the click itself does not reach the game.
            POINTER_RELEASED.store(false, std::sync::atomic::Ordering::Relaxed);
            button(sys_misc::MOUSE_LEFT, true);
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, _event: &NSEvent) {
            button(sys_misc::MOUSE_LEFT, false);
        }

        #[unsafe(method(rightMouseDown:))]
        fn right_mouse_down(&self, _event: &NSEvent) {
            POINTER_RELEASED.store(false, std::sync::atomic::Ordering::Relaxed);
            button(sys_misc::MOUSE_RIGHT, true);
        }

        #[unsafe(method(rightMouseUp:))]
        fn right_mouse_up(&self, _event: &NSEvent) {
            button(sys_misc::MOUSE_RIGHT, false);
        }

        #[unsafe(method(otherMouseDown:))]
        fn other_mouse_down(&self, _event: &NSEvent) {
            POINTER_RELEASED.store(false, std::sync::atomic::Ordering::Relaxed);
            button(sys_misc::MOUSE_MIDDLE, true);
        }

        #[unsafe(method(otherMouseUp:))]
        fn other_mouse_up(&self, _event: &NSEvent) {
            button(sys_misc::MOUSE_MIDDLE, false);
        }
    }
);

/// Pointer motion, counted only while mouse look has the pointer.
fn motion(event: &NSEvent) {
    if sys_misc::mouse_captured() {
        sys_misc::add_mouse_motion(event.deltaX(), event.deltaY());
    }
}

fn button(which: u8, down: bool) {
    if sys_misc::mouse_captured() || !down {
        sys_misc::set_mouse_button(which, down);
    }
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGAssociateMouseAndMouseCursorPosition(connected: u32) -> i32;
    fn CGWarpMouseCursorPosition(point: NSPoint) -> i32;
    fn CGMainDisplayID() -> u32;
    fn CGDisplayHideCursor(display: u32) -> i32;
    fn CGDisplayShowCursor(display: u32) -> i32;
    fn CGCursorIsVisible() -> u32;
}

/// Set when mouse look lets go of the pointer (the release keys, or the window losing the
/// focus): it stays free until a click inside the game picture.
static POINTER_RELEASED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn release_pointer() {
    if !POINTER_RELEASED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[xhost] input: the pointer is free; click inside the game to give it back");
    }
}

/// `XH_MOUSE_RELEASE`: the keys that free the pointer, joined by `+` (default `Ctrl+Alt`,
/// Control+Option as in VMware; `off` for none). Names: `Ctrl`, `Alt` (or `Option`), `Shift`
/// and `Cmd` for either side, the sided `LCtrl` .. `RAlt`, `LShift`, `RShift`, `LCmd`, `RCmd`,
/// letters, digits, `F1`-`F12` and the other names of `XH_KEY_MAP`. Each name is a list of
/// macOS virtual key codes, any one of which counts.
fn release_keys() -> &'static [Vec<u16>] {
    static KEYS: std::sync::LazyLock<Vec<Vec<u16>>> = std::sync::LazyLock::new(|| {
        let spec = std::env::var("XH_MOUSE_RELEASE").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| "Ctrl+Alt".into());
        if ["off", "none", "0"].iter().any(|o| spec.trim().eq_ignore_ascii_case(o)) {
            eprintln!("[xhost] input: XH_MOUSE_RELEASE=off: no keys free the pointer (Cmd-Tab still does)");
            return Vec::new();
        }
        let keys: Option<Vec<Vec<u16>>> = spec.split('+').map(mac_keys_by_name).collect();
        match keys {
            Some(k) if !k.is_empty() => {
                eprintln!("[xhost] input: {} frees the pointer (XH_MOUSE_RELEASE)", spec.trim());
                k
            }
            _ => {
                eprintln!("[xhost] input: XH_MOUSE_RELEASE={spec:?} has a name not known; Ctrl+Alt frees the pointer");
                vec![vec![0x3B, 0x3E], vec![0x3A, 0x3D]]
            }
        }
    });
    &KEYS
}

/// Whether every key of `XH_MOUSE_RELEASE` is held now.
fn release_keys_held() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
    }
    let keys = release_keys();
    // SAFETY: plain queries (0: the login session's combined keyboard state).
    !keys.is_empty() && keys.iter().all(|any| any.iter().any(|&k| unsafe { CGEventSourceKeyState(0, k) }))
}

/// macOS virtual key codes for a key name of `XH_MOUSE_RELEASE`.
fn mac_keys_by_name(name: &str) -> Option<Vec<u16>> {
    const LETTERS: &[u8; 26] = &[
        0x00, 0x0B, 0x08, 0x02, 0x0E, 0x03, 0x05, 0x04, 0x22, 0x26, 0x28, 0x25, 0x2E, 0x2D, 0x1F, 0x23, 0x0C, 0x0F, 0x01, 0x11,
        0x20, 0x09, 0x0D, 0x07, 0x10, 0x06,
    ];
    const DIGITS: &[u8; 10] = &[0x1D, 0x12, 0x13, 0x14, 0x15, 0x17, 0x16, 0x1A, 0x1C, 0x19];
    const FKEYS: &[u16; 12] = &[0x7A, 0x78, 0x63, 0x76, 0x60, 0x61, 0x62, 0x64, 0x65, 0x6D, 0x67, 0x6F];
    const NAMED: &[(&str, &[u16])] = &[
        ("Ctrl", &[0x3B, 0x3E]), ("Control", &[0x3B, 0x3E]), ("Alt", &[0x3A, 0x3D]), ("Option", &[0x3A, 0x3D]),
        ("Shift", &[0x38, 0x3C]), ("Cmd", &[0x37, 0x36]), ("Command", &[0x37, 0x36]),
        ("LCtrl", &[0x3B]), ("RCtrl", &[0x3E]), ("LAlt", &[0x3A]), ("RAlt", &[0x3D]), ("LShift", &[0x38]), ("RShift", &[0x3C]),
        ("LCmd", &[0x37]), ("RCmd", &[0x36]),
        ("Enter", &[0x24, 0x4C]), ("Esc", &[0x35]), ("Tab", &[0x30]), ("Backspace", &[0x33]), ("Space", &[0x31]),
        ("Up", &[0x7E]), ("Down", &[0x7D]), ("Left", &[0x7B]), ("Right", &[0x7C]),
        ("Home", &[0x73]), ("End", &[0x77]), ("PageUp", &[0x74]), ("PageDown", &[0x79]), ("Delete", &[0x75]),
        ("Minus", &[0x1B]), ("Equals", &[0x18]), ("Comma", &[0x2B]), ("Period", &[0x2F]), ("Slash", &[0x2C]),
        ("Semicolon", &[0x29]), ("Quote", &[0x27]), ("LBracket", &[0x21]), ("RBracket", &[0x1E]), ("Backslash", &[0x2A]),
        ("Grave", &[0x32]), ("CapsLock", &[0x39]),
    ];
    let name = name.trim();
    if name.len() == 1 {
        let c = name.as_bytes()[0].to_ascii_uppercase();
        return match c {
            b'A'..=b'Z' => Some(vec![u16::from(LETTERS[usize::from(c - b'A')])]),
            b'0'..=b'9' => Some(vec![u16::from(DIGITS[usize::from(c - b'0')])]),
            _ => None,
        };
    }
    if let Some(n) = name.strip_prefix(['F', 'f']).and_then(|n| n.parse::<usize>().ok()).filter(|n| (1..=12).contains(n)) {
        return Some(vec![FKEYS[n - 1]]);
    }
    NAMED.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, k)| k.to_vec())
}

/// How many times mouse look hid the pointer since it took it (each is undone on letting go).
static POINTER_HIDES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn hide_pointer() {
    // SAFETY: plain calls.
    unsafe { CGDisplayHideCursor(CGMainDisplayID()) };
    POINTER_HIDES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// While mouse look has the pointer: hides it again if the system showed it.
fn keep_pointer_hidden() {
    // SAFETY: a plain query.
    if unsafe { CGCursorIsVisible() } != 0 {
        hide_pointer();
    }
}

/// Whether moving the mouse moves the pointer (off: the pointer stays where it is and only
/// the motion is reported).
fn set_pointer_associated(on: bool) {
    // SAFETY: a plain call.
    unsafe { CGAssociateMouseAndMouseCursorPosition(u32::from(on)) };
}

/// Takes the pointer for mouse look (put in the middle of the window, hidden, held still)
/// or gives it back.
fn capture_pointer(window: &NSWindow, take: bool) {
    let mtm = window.mtm();
    if take {
        // The middle of the content, in the global display space (origin top left of the
        // first screen), so that clicks land in the window whatever brought it forward.
        let frame = window.contentRectForFrameRect(window.frame());
        let top = NSScreen::screens(mtm).firstObject().map_or(frame.size.height, |s| s.frame().size.height);
        let middle = NSPoint::new(frame.origin.x + frame.size.width / 2.0, top - (frame.origin.y + frame.size.height / 2.0));
        // SAFETY: a plain call.
        unsafe { CGWarpMouseCursorPosition(middle) };
        set_pointer_associated(false);
        hide_pointer();
        sys_misc::set_mouse_captured(true);
        eprintln!("[xhost] input: mouse look has the pointer (XH_MOUSE_RELEASE keys or Cmd-Tab give it back, a click in the game takes it again; XH_MOUSE_LOOK=0 turns it off)");
    } else {
        sys_misc::set_mouse_captured(false);
        set_pointer_associated(true);
        for _ in 0..POINTER_HIDES.swap(0, std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: a plain call, one for each hide.
            unsafe { CGDisplayShowCursor(CGMainDisplayID()) };
        }
        eprintln!("[xhost] input: mouse look let go of the pointer");
    }
}

impl AppDelegate {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: NSObject's designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// The application menu: Quit, on Cmd-Q.
fn menu(mtm: MainThreadMarker, app: &NSApplication) {
    let bar = NSMenu::new(mtm);
    let item = NSMenuItem::new(mtm);
    let menu = NSMenu::new(mtm);
    // SAFETY: `terminate:` is NSApplication's action; the item has no
    // explicit target, so it goes up the responder chain to the application.
    let quit = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(mtm.alloc(), &NSString::from_str("Quit xhost"), Some(sel!(terminate:)), &NSString::from_str("q"))
    };
    // SAFETY: `toggleFullScreen:` is NSWindow's action; with no target it goes to the key window.
    // Its key is Ctrl-Cmd-F (NSEventModifierFlagControl 1 << 18, NSEventModifierFlagCommand 1 << 20).
    let full = unsafe {
        let item = NSMenuItem::initWithTitle_action_keyEquivalent(mtm.alloc(), &NSString::from_str("Toggle Full Screen"), Some(sel!(toggleFullScreen:)), &NSString::from_str("f"));
        let _: () = msg_send![&*item, setKeyEquivalentModifierMask: (1usize << 18) | (1usize << 20)];
        item
    };
    menu.addItem(&full);
    menu.addItem(&quit);
    item.setSubmenu(Some(&menu));
    bar.addItem(&item);
    app.setMainMenu(Some(&bar));
}

/// Whether the process can reach the window server (it cannot from a
/// remote login without a console session, where AppKit would not start).
fn window_server() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGSessionCopyCurrentDictionary() -> *const std::ffi::c_void;
    }
    // SAFETY: a plain query; the dictionary (one small object, asked for
    // once) is left to the process.
    !unsafe { CGSessionCopyCurrentDictionary() }.is_null()
}

/// Runs the main thread for the rest of the process: the AppKit run loop,
/// or (`XH_WINDOW=0`) a wait for the guest thread.
pub fn run(guest: libc::pthread_t) -> ! {
    let wanted = std::env::var("XH_WINDOW").map_or(true, |v| v != "0");
    let mtm = MainThreadMarker::new().filter(|_| wanted && window_server());
    let Some(mtm) = mtm else {
        eprintln!(
            "[xhost] no window ({}): the main thread waits for the guest",
            if wanted { "this process has no window server session" } else { "XH_WINDOW=0" }
        );
        // SAFETY: a thread `main` created and nobody else joins.
        unsafe { libc::pthread_join(guest, std::ptr::null_mut()) };
        end(0, "the guest's main thread ended");
    };
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
    stay_awake();
    let delegate = AppDelegate::new(mtm);
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    menu(mtm, &app);
    // SAFETY: the delegate lives as long as the process (leaked below) and
    // implements the selector with this signature.
    let _timer = unsafe {
        NSTimer::scheduledTimerWithTimeInterval_target_selector_userInfo_repeats(
            0.05,
            &*(Retained::as_ptr(&delegate) as *const AnyObject),
            sel!(xhostPoll:),
            None,
            true,
        )
    };
    std::mem::forget(delegate);
    eprintln!("[xhost] AppKit runs on the main thread; the window opens when the title creates one");
    app.run();
    // `run` returns only if the application is stopped without terminating.
    end(0, "the application's run loop ended");
}

/// Tells the system that this application does work the user is waiting for, for as long
/// as it runs.
///
/// Without that, an application whose window is behind others, on another space or shows
/// nothing new (the null backend never presents) is put to nap half a minute or so after
/// it starts: every thread of the process drops to the background band (`ps -M` shows
/// priority 4 with the throttle mark, where 31 is normal), which on Apple silicon means
/// the efficiency cores only and late wake-ups. Measured on the null backend with the
/// title in its world: 7 frames a second napping against the title's own cap of 30
/// otherwise, and a thread woken by `SetEvent` running again after 0.2 to 1.2 ms on
/// average instead of 0.04. A thread's own request for a higher class does not lift it.
/// `XH_NAP=1` leaves the system's default, to measure the difference.
///
/// `XH_QOS_SPLIT=1` holds the activity even with `XH_NAP=1` (a run whose window is not
/// in front, `XH_WINDOW_NO_FOCUS=1`, is otherwise clamped as a background process, and
/// the classes the split gives would not hold), and says that it does.
fn stay_awake() {
    if xenora_host::services::thread::qos::split_on() {
        eprintln!(
            "[xhost] XH_QOS_SPLIT=1: the process holds a user-initiated, latency-critical activity for as long as it runs{}",
            if std::env::var("XH_NAP").is_ok_and(|v| v == "1") { " (XH_NAP=1 is overridden)" } else { " (as without the split)" }
        );
    } else if std::env::var("XH_NAP").is_ok_and(|v| v == "1") {
        eprintln!("[xhost] XH_NAP=1: the system may put the process to nap while its window is not in front");
        return;
    }
    let activity = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
        NSActivityOptions::UserInitiated | NSActivityOptions::LatencyCritical,
        &NSString::from_str("the title is running"),
    );
    // Held until the process ends.
    std::mem::forget(activity);
}

/// The window handle the open window belongs to, for tests of the glue.
#[allow(dead_code)]
pub fn shown() -> Option<usize> {
    SHOWN.with(|s| s.borrow().as_ref().map(|s| s.hwnd))
}

#[cfg(test)]
mod tests {
    use super::{format_hud_title, process_cpu_micros, process_ram_bytes, sizes, system_ram_and_cpus};

    #[test]
    fn the_drawable_is_the_requested_size_when_it_fits() {
        // A Retina display with room: half as many points, the exact pixels.
        assert_eq!(sizes((1920, 1080), (1470.0, 900.0), 2.0), ((960.0, 540.0), (1920, 1080)));
        // The drawable has the content's shape and is no larger than the picture needs.
        assert_eq!(drawable_for((1920, 1080), (1920, 1080)), (1920, 1080));
        assert_eq!(drawable_for((2940, 1838), (1920, 1200)), (1920, 1200), "a full screen larger than the picture");
        assert_eq!(drawable_for((2940, 1838), (1920, 1080)), (1920, 1200), "a 16:9 picture in it: bars above and below");
        assert_eq!(drawable_for((1280, 800), (2560, 1600)), (1280, 800), "a picture larger than the content");
        // An ordinary display: one point per pixel.
        assert_eq!(sizes((1920, 1080), (2560.0, 1400.0), 1.0), ((1920.0, 1080.0), (1920, 1080)));
        // Too large for the screen: scaled down, same shape.
        let (points, pixels) = sizes((3840, 2160), (1470.0, 900.0), 2.0);
        assert_eq!(points, (1470.0, 826.0));
        assert_eq!(pixels, (2940, 1652));
        assert_eq!(sizes((0, 0), (100.0, 100.0), 0.0).1, (1, 1));
    }

    #[test]
    fn title_hud_formats_telemetry_and_reads_host_stats() {
        let gib = 1u64 << 30;
        let title = format_hud_title("GTA VI", 5.4, None, 185.2, 62.4, 114.6, 34.8, 8 * gib, 16 * gib, 5 * gib, 11 * gib);
        assert_eq!(title, "GTA VI — 5.4 FPS (185 ms) · GPU 62% (115 ms) · CPU 35% · RAM 8.0/16 GB · VRAM 5.0/11.0 GB");
        let fg_title = format_hud_title("GTA VI", 10.8, Some(5.4), 92.6, 68.0, 118.0, 36.0, 8 * gib, 16 * gib, 5 * gib, 11 * gib);
        assert_eq!(fg_title, "GTA VI — 10.8 FPS [FG · 5.4 native] (93 ms) · GPU 68% (118 ms) · CPU 36% · RAM 8.0/16 GB · VRAM 5.0/11.0 GB");
        let (ram_total, ncpus) = system_ram_and_cpus();
        assert!(ram_total > 0 && ncpus >= 1.0);
        assert!(process_ram_bytes() > 0);
        let _ = process_cpu_micros();
    }
}
