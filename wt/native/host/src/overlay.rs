//! Native in-window `F9` performance panel (top-right) and `F10` full scrollable
//! live settings HUD (top-left, OpenVI-CE style) overlaid directly on top of the
//! game's `NSWindow` content view (works in windowed & fullscreen, zero GPU cost).
//!
//! Controls:
//! - `F9`: toggle English performance panel (FPS, sparkline, 1%/0.1% lows, GPU/CPU/RAM/VRAM)
//! - `F10` / `Esc`: toggle / close settings HUD
//! - `Up` / `Down`: scroll through all settings
//! - `Left` / `Right`: adjust selected setting (live items apply immediately; launch items save to config.json)
//! - `Enter`: execute action row (Save to config.json / Reset Live Defaults)

#![allow(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};
use objc2_app_kit::{NSColor, NSView};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::NSString;
use victory_gpu::metal::live_settings as live;

const VISIBLE_ROWS: usize = 14;

// macOS virtual key codes
const VK_F8: u16 = 100;
const VK_F9: u16 = 101;
const VK_F10: u16 = 109;
const VK_ESC: u16 = 53;
const VK_BACKSPACE: u16 = 51;
const VK_FORWARD_DELETE: u16 = 117;
const VK_RETURN: u16 = 36;
const VK_LEFT: u16 = 123;
const VK_RIGHT: u16 = 124;
const VK_DOWN: u16 = 125;
const VK_UP: u16 = 126;

#[derive(Clone, Copy, Default)]
pub struct PerfMetrics {
    pub shown_fps: f64,
    pub native_fps: f64,
    pub frame_ms: f64,
    pub gpu_pct: f64,
    pub gpu_ms: f64,
    pub cpu_pct: f64,
    pub ram_gb: f64,
    pub total_ram_gb: f64,
    pub vram_gb: f64,
    pub max_vram_gb: f64,
    pub textures_mb: u64,
    pub streamed_mb: u64,
    pub rt_accel_mb: u64,
    pub buffers_mb: u64,
    pub mirror_mb: u64,
    pub upload_mb_per_frame: f64,
}

struct PerfPanelState {
    container: Retained<AnyObject>,
    header: Retained<AnyObject>,
    graph: Retained<AnyObject>,
    body: Retained<AnyObject>,
    visible: bool,
    history_ms: std::collections::VecDeque<f64>,
    peak_vram_gb: f64,
}

#[derive(Clone, Copy)]
enum SettingKind {
    LiveFg,
    LivePace,
    LivePresentDrain,
    LiveAsyncQueue,
    LiveRcas,
    LiveEv,
    LiveDestipple,
    LiveDistance(xenora_host::title_settings::DistanceField),
    LiveQuality(xenora_host::title_settings::QualityField),
    EnvCycle { key: &'static str, options: &'static [(&'static str, &'static str)] },
    ActionSave,
    ActionReset,
}

struct SettingItem {
    label: &'static str,
    note: &'static str,
    kind: SettingKind,
}

const ITEMS: &[SettingItem] = &[
    SettingItem { label: "Frame Gen",       note: "LIVE · Instant frame interpolation mode",            kind: SettingKind::LiveFg },
    SettingItem { label: "FG Pacer",        note: "LIVE · Evenly pace generated sub-frames",            kind: SettingKind::LivePace },
    SettingItem { label: "CPU/GPU Exec",    note: "LIVE · Serial (safe textures) vs Overlap (CPU+GPU parallel)", kind: SettingKind::LivePresentDrain },
    SettingItem { label: "Async Queue",     note: "LIVE · Max GPU submissions queued ahead of CPU (0=Sync..24)", kind: SettingKind::LiveAsyncQueue },
    SettingItem { label: "RCAS Sharp",      note: "LIVE · FidelityFX contrast-adaptive sharpening",     kind: SettingKind::LiveRcas },
    SettingItem { label: "Exposure EV",     note: "LIVE · Present-pass exposure stops (-2..+2 EV)",     kind: SettingKind::LiveEv },
    SettingItem { label: "Destipple",       note: "LIVE · Lit-scene stipple filter passes (0..2)",      kind: SettingKind::LiveDestipple },
    SettingItem {
        label: "Render Distance",
        note: "LIVE · Object detail / draw distance (0.25x..4.00x, CNF-larp)",
        kind: SettingKind::LiveDistance(xenora_host::title_settings::DistanceField::Render),
    },
    SettingItem {
        label: "Grass Distance",
        note: "LIVE · Grass detail / draw distance (0.25x..4.00x, CNF-larp)",
        kind: SettingKind::LiveDistance(xenora_host::title_settings::DistanceField::Grass),
    },
    SettingItem {
        label: "Texture Dist.",
        note: "LIVE · Texture LOD streaming distance (0.25x..4.00x, CNF-larp)",
        kind: SettingKind::LiveDistance(xenora_host::title_settings::DistanceField::Texture),
    },
    SettingItem {
        label: "Sun Shadows",
        note: "LIVE · Sun shadow quality (reallocates shadow targets live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::SunShadows),
    },
    SettingItem {
        label: "GI Quality",
        note: "LIVE · Global illumination quality (reallocates GI targets live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::GlobalIllum),
    },
    SettingItem {
        label: "Local Shadows",
        note: "LIVE · Local light shadow quality (reallocates targets live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::LocalShadows),
    },
    SettingItem {
        label: "Reflections",
        note: "LIVE · Reflection quality (reallocates targets live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::Reflections),
    },
    SettingItem {
        label: "Subsurface",
        note: "LIVE · Skin & foliage subsurface scattering quality (live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::Subsurface),
    },
    SettingItem {
        label: "Volumetrics",
        note: "LIVE · Volumetric fog & lighting quality (live)",
        kind: SettingKind::LiveQuality(xenora_host::title_settings::QualityField::Volumetrics),
    },
    SettingItem {
        label: "Render Scale",
        note: "NEXT · 128px-aligned internal width (67% = 1280x720 FSR4 Max)",
        kind: SettingKind::EnvCycle {
            key: "XH_TITLE_RENDER_SCALE",
            options: &[
                ("0.3334", "640x360 (33%)"),
                ("0.4001", "768x432 (40%)"),
                ("0.4667", "896x504 (47%)"),
                ("0.5334", "1024x576 (53%)"),
                ("0.6001", "1152x648 (60%)"),
                ("0.6667", "1280x720 (67%)"),
                ("1.0",    "1920x1080 (100%)"),
            ],
        },
    },
    SettingItem {
        label: "Upscaler",
        note: "NEXT · MetalFX temporal upscale or native",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_UPSCALER",
            options: &[("metalfx", "MetalFX"), ("native", "Native"), ("off", "Off")],
        },
    },
    SettingItem {
        label: "Window Mode",
        note: "NEXT · Windowed or fullscreen on launch",
        kind: SettingKind::EnvCycle {
            key: "XH_WINDOW_MODE",
            options: &[("window", "Window"), ("fullscreen", "Fullscreen")],
        },
    },
    SettingItem {
        label: "Console Mode",
        note: "NEXT · Series S enables FSR/MetalFX; Series X uses TAA2",
        kind: SettingKind::EnvCycle {
            key: "XH_CONSOLE_MODE",
            options: &[("0x60", "Series S (0x60)"), ("0x64", "Series X (0x64)")],
        },
    },
    SettingItem {
        label: "Metal RT",
        note: "NEXT · Native Apple Silicon hardware ray tracing",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_RT",
            options: &[("metal", "Metal RT"), ("off", "Off")],
        },
    },
    SettingItem {
        label: "RT Resolve",
        note: "NEXT · Ray-tracing hit resolve shaders (Auto follows RT)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_RT_RESOLVE",
            options: &[("", "Auto"), ("1", "Force On"), ("0", "Force Off")],
        },
    },
    SettingItem {
        label: "Title GI",
        note: "NEXT · RT GI probe/clip budgets (p3,p4 recommended)",
        kind: SettingKind::EnvCycle {
            key: "XH_TITLE_GI",
            options: &[("", "Full GI"), ("p3,p4", "p3,p4 (Rec)"), ("p1,p2,p3,p4,p6", "p1..p6 (Fast)"), ("p5", "p5 (Lowest)")],
        },
    },
    SettingItem {
        label: "Texture Max",
        note: "NEXT · BC-compressed art texture cap (uncompressed stays full)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_TEXTURE_MAX",
            options: &[("256", "256px"), ("512", "512px"), ("1024", "1024px"), ("2048", "2048px"), ("", "Full")],
        },
    },
    SettingItem {
        label: "Texture Detail",
        note: "NEXT · Coarsen streamed BC art textures by 1-2 mip levels (Doomsday/CNF)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_TEXTURE_DETAIL",
            options: &[("0", "Full"), ("1", "-1 Mip"), ("2", "-2 Mips")],
        },
    },
    SettingItem {
        label: "Tex By Use",
        note: "NEXT · Promote drawn textures lazily (prevents arena churn)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_TEXTURE_BY_USE",
            options: &[("1", "On"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Tex Heap MB",
        note: "NEXT · Streamed texture budget in MiB",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_HEAP_TEXTURE_MB",
            options: &[("2400", "2400 MB"), ("4000", "4000 MB"), ("8000", "8000 MB"), ("12000", "12000 MB"), ("16000", "16000 MB")],
        },
    },
    SettingItem {
        label: "GPU Budget MB",
        note: "NEXT · Explicit Metal working-set cap (0 = Auto)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_BUDGET_MB",
            options: &[("0", "Auto"), ("8000", "8000 MB"), ("12000", "12000 MB"), ("16000", "16000 MB"), ("24000", "24000 MB")],
        },
    },
    SettingItem {
        label: "Shader Backend",
        note: "NEXT · Direct AIR emitter (fast) or Apple DXIL converter",
        kind: SettingKind::EnvCycle {
            key: "XH_SHADER_BACKEND",
            options: &[("air", "AIR (Fast)"), ("dxil", "DXIL Converter"), ("msl", "MSL")],
        },
    },
    SettingItem {
        label: "Lane Pairs",
        note: "NEXT · Wave64->Wave32 lane-pair lowering, zero cross-wave barriers (CNF)",
        kind: SettingKind::EnvCycle {
            key: "XH_SHADER_PAIRS",
            options: &[("0", "Off"), ("1", "On")],
        },
    },
    SettingItem {
        label: "Direct Bind",
        note: "NEXT · Stage 2 (all) draws water; Stage 3 skips water",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_DIRECT_BIND",
            options: &[("all", "Stage 2 (all)"), ("stage3", "Stage 3"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Cons. MSAA",
        note: "NEXT · 4x MSAA conservative raster (faster than 0)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_CONSERVATIVE_MSAA",
            options: &[("all", "All (Rec)"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Entry After Res",
        note: "NEXT · Hold texture slots null until residency commit (0 = water fix)",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_HEAP_ENTRY_AFTER_RESIDENCY",
            options: &[("0", "Off (Water Fix)"), ("1", "On")],
        },
    },
    SettingItem {
        label: "Water TexBack",
        note: "NEXT · Copy GPU ocean heightfields back to CPU memory",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_TEXTURE_BACK",
            options: &[("1", "Water Maps"), ("small", "All <=512px"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Water XOR",
        note: "NEXT · Include XOR-tiled water render targets in TexBack",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_TEXTURE_BACK_XOR",
            options: &[("1", "On"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Shader Workers",
        note: "NEXT · Background shader compiler thread count",
        kind: SettingKind::EnvCycle {
            key: "XH_GPU_WORKERS",
            options: &[("4", "4"), ("6", "6"), ("8", "8"), ("12", "12"), ("14", "14"), ("16", "16")],
        },
    },
    SettingItem {
        label: "QoS Split",
        note: "NEXT · Pin helper threads to E-cores during play (warmup uses P-cores)",
        kind: SettingKind::EnvCycle {
            key: "XH_QOS_SPLIT",
            options: &[("1", "On"), ("0", "Off")],
        },
    },
    SettingItem {
        label: "Mem Pin",
        note: "NEXT · Wire guest RAM (keep Off on 48GB Macs to avoid VM lock)",
        kind: SettingKind::EnvCycle {
            key: "XH_MEM_PIN",
            options: &[("0", "Off (48GB Rec)"), ("1", "On")],
        },
    },
    SettingItem {
        label: "Audio",
        note: "NEXT · Enable or mute game audio on launch",
        kind: SettingKind::EnvCycle {
            key: "XH_AUDIO",
            options: &[("1", "On"), ("0", "Muted")],
        },
    },
    SettingItem {
        label: "Audio Gain",
        note: "NEXT · Master audio gain multiplier",
        kind: SettingKind::EnvCycle {
            key: "XH_AUDIO_GAIN",
            options: &[("0.5", "50%"), ("0.8", "80%"), ("1.0", "100%"), ("1.2", "120%"), ("1.5", "150%")],
        },
    },
    SettingItem {
        label: "DStorage Cache",
        note: "NEXT · Persistent decoded BCPack SSD cache",
        kind: SettingKind::EnvCycle {
            key: "XH_DSTORAGE_CACHE",
            options: &[("1", "On"), ("0", "Off")],
        },
    },
    SettingItem { label: "Save to config.json", note: "Press Enter to write all changes to Capri config.json", kind: SettingKind::ActionSave },
    SettingItem { label: "Reset Live Defaults", note: "Press Enter to restore live RCAS / EV / Destipple / FG", kind: SettingKind::ActionReset },
];

struct HudState {
    container: Retained<AnyObject>,
    title_label: Retained<AnyObject>,
    row_labels: Vec<Retained<AnyObject>>,
    note_label: Retained<AnyObject>,
    visible: bool,
    selected: usize,
    scroll: usize,
    staged: BTreeMap<String, String>,
    dirty: bool,
    flash_note: Option<String>,
}

thread_local! {
    static HUD: RefCell<Option<HudState>> = const { RefCell::new(None) };
    static PERF: RefCell<Option<PerfPanelState>> = const { RefCell::new(None) };
}

fn config_json_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join("Library/Application Support/Capri/config.json"))
}

fn load_staged_env() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(path) = config_json_path()
        && let Ok(text) = std::fs::read_to_string(path)
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(obj) = v.get("envValues").and_then(|e| e.as_object())
    {
        for (k, val) in obj {
            if let Some(s) = val.as_str() {
                map.insert(k.clone(), s.to_owned());
            }
        }
    }
    map
}

fn save_staged_env(staged: &BTreeMap<String, String>) -> Result<(), String> {
    let path = config_json_path().ok_or_else(|| "HOME not set".to_owned())?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("read: {e}"))?;
    let mut root: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("parse: {e}"))?;
    let obj = root
        .as_object_mut()
        .and_then(|m| m.get_mut("envValues"))
        .and_then(|e| e.as_object_mut())
        .ok_or_else(|| "missing envValues".to_owned())?;
    // Sync current live settings into envValues too.
    obj.insert("XH_GPU_RCAS".into(), serde_json::Value::String(format!("{:.2}", live::rcas())));
    obj.insert("XH_GPU_EXPOSURE_EV".into(), serde_json::Value::String(format!("{:.1}", live::exposure_ev())));
    obj.insert("XH_GPU_LIT_DESTIPPLE".into(), serde_json::Value::String(format!("{}", live::destipple().round() as i32)));
    let fg_val = match live::framegen_mode() {
        1 => "metalfx",
        2 => "mvfg2",
        3 => "mvfg3",
        4 => "mvfg4",
        _ => "off",
    };
    obj.insert("XH_GPU_FRAMEGEN".into(), serde_json::Value::String(fg_val.into()));
    obj.insert("XH_GPU_FRAMEGEN_PACE".into(), serde_json::Value::String(if live::framegen_pace() { "1" } else { "0" }.into()));
    obj.insert("XH_GPU_PRESENT_DRAIN".into(), serde_json::Value::String(if live::present_drain() { "1" } else { "0" }.into()));
    obj.insert("XH_GPU_ASYNC".into(), serde_json::Value::String(live::async_queue().to_string()));
    for f in [
        xenora_host::title_settings::DistanceField::Render,
        xenora_host::title_settings::DistanceField::Grass,
        xenora_host::title_settings::DistanceField::Texture,
    ] {
        obj.insert(f.env_key().into(), serde_json::Value::String(xenora_host::title_settings::config_value(f)));
    }
    for q in xenora_host::title_settings::QualityField::ALL {
        obj.insert(q.env_key().into(), serde_json::Value::String(xenora_host::title_settings::config_quality_value(q)));
    }
    for (k, v) in staged {
        obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    let out = serde_json::to_string_pretty(&root).map_err(|e| format!("encode: {e}"))?;
    std::fs::write(&path, format!("{out}\n")).map_err(|e| format!("write: {e}"))?;
    Ok(())
}

fn make_text(frame: CGRect, text: &str, size: f64, bold: bool, alpha: f64) -> Retained<AnyObject> {
    unsafe {
        let raw: *mut AnyObject = msg_send![class!(NSTextField), alloc];
        let ptr: *mut AnyObject = msg_send![raw, initWithFrame: frame];
        let lbl = Retained::from_raw(ptr).expect("NSTextField initWithFrame");
        let _: () = msg_send![&*lbl, setStringValue: &*NSString::from_str(text)];
        let _: () = msg_send![&*lbl, setBezeled: Bool::NO];
        let _: () = msg_send![&*lbl, setDrawsBackground: Bool::NO];
        let _: () = msg_send![&*lbl, setEditable: Bool::NO];
        let _: () = msg_send![&*lbl, setSelectable: Bool::NO];
        let font: Retained<AnyObject> = if bold {
            msg_send![class!(NSFont), monospacedSystemFontOfSize: size, weight: 0.4f64]
        } else {
            msg_send![class!(NSFont), monospacedSystemFontOfSize: size, weight: 0.0f64]
        };
        let _: () = msg_send![&*lbl, setFont: &*font];
        let color = NSColor::colorWithWhite_alpha(1.0, alpha);
        let _: () = msg_send![&*lbl, setTextColor: &*color];
        lbl
    }
}

fn build_hud(parent: &NSView) -> HudState {
    let bounds = parent.bounds();
    let w = 410.0;
    let h = 440.0;
    let x = 20.0;
    let y = (bounds.size.height - h - 20.0).max(20.0);

    let container = unsafe {
        let raw: *mut AnyObject = msg_send![class!(NSView), alloc];
        let ptr: *mut AnyObject = msg_send![raw, initWithFrame: CGRect::new(CGPoint::new(x, y), CGSize::new(w, h))];
        let v = Retained::from_raw(ptr).expect("NSView initWithFrame");
        let _: () = msg_send![&*v, setWantsLayer: Bool::YES];
        let _: () = msg_send![&*v, setAutoresizingMask: 8usize]; // NSViewMinYMargin
        let layer: Option<Retained<AnyObject>> = msg_send![&*v, layer];
        if let Some(layer) = layer {
            let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.05, 0.06, 0.10, 0.88);
            let bg_cg: *const std::ffi::c_void = msg_send![&*bg, CGColor];
            let border = NSColor::colorWithSRGBRed_green_blue_alpha(0.95, 0.30, 0.65, 0.55);
            let border_cg: *const std::ffi::c_void = msg_send![&*border, CGColor];
            let _: () = msg_send![&*layer, setBackgroundColor: bg_cg];
            let _: () = msg_send![&*layer, setCornerRadius: 12.0f64];
            let _: () = msg_send![&*layer, setBorderWidth: 1.0f64];
            let _: () = msg_send![&*layer, setBorderColor: border_cg];
        }
        v
    };

    let title_label = make_text(
        CGRect::new(CGPoint::new(14.0, h - 30.0), CGSize::new(w - 28.0, 20.0)),
        "CAPRI SETTINGS [F10]",
        12.5,
        true,
        0.96,
    );
    let note_label = make_text(
        CGRect::new(CGPoint::new(14.0, 28.0), CGSize::new(w - 28.0, 18.0)),
        "",
        10.5,
        false,
        0.78,
    );
    let hint = make_text(
        CGRect::new(CGPoint::new(14.0, 10.0), CGSize::new(w - 28.0, 16.0)),
        "↑/↓ Scroll · ←/→ Change · Enter Action · F10/Esc Close",
        10.0,
        false,
        0.52,
    );
    unsafe {
        let pink = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.38, 0.72, 1.0);
        let _: () = msg_send![&*title_label, setTextColor: &*pink];
        let _: () = msg_send![&*container, addSubview: &*title_label];
        let _: () = msg_send![&*container, addSubview: &*note_label];
        let _: () = msg_send![&*container, addSubview: &*hint];
    }

    let mut row_labels = Vec::with_capacity(VISIBLE_ROWS);
    for idx in 0..VISIBLE_ROWS {
        let ry = h - 58.0 - (idx as f64) * 24.0;
        let lbl = make_text(
            CGRect::new(CGPoint::new(14.0, ry), CGSize::new(w - 28.0, 20.0)),
            "",
            12.0,
            false,
            0.88,
        );
        unsafe {
            let _: () = msg_send![&*container, addSubview: &*lbl];
        }
        row_labels.push(lbl);
    }

    unsafe {
        let _: () = msg_send![parent, addSubview: &*container];
    }

    let mut hud = HudState {
        container,
        title_label,
        row_labels,
        note_label,
        visible: true,
        selected: 0,
        scroll: 0,
        staged: load_staged_env(),
        dirty: false,
        flash_note: None,
    };
    refresh(&mut hud);
    hud
}

fn fg_name(code: u8) -> &'static str {
    match code {
        0 => "Off",
        1 => "MetalFX 2x",
        2 => "MVFG 2x",
        3 => "MVFG 3x",
        4 => "MVFG 4x",
        _ => "Off",
    }
}

fn current_env_value(staged: &BTreeMap<String, String>, key: &str, default: &str) -> String {
    if let Some(v) = staged.get(key) {
        return v.clone();
    }
    std::env::var(key).unwrap_or_else(|_| default.to_owned())
}

fn format_row(hud: &HudState, idx: usize) -> String {
    let item = &ITEMS[idx];
    let val = match item.kind {
        SettingKind::LiveFg => format!("< {} >", fg_name(live::framegen_mode())),
        SettingKind::LivePace => format!("< {} >", if live::framegen_pace() { "On" } else { "Off" }),
        SettingKind::LivePresentDrain => format!("< {} >", if live::present_drain() { "Serial (Safe)" } else { "Overlap (Fast)" }),
        SettingKind::LiveAsyncQueue => {
            let n = live::async_queue();
            if n == 0 { "< Sync (0) >".to_owned() } else { format!("< {n} >") }
        }
        SettingKind::LiveRcas => format!("< {:.2} >", live::rcas()),
        SettingKind::LiveEv => format!("< {:+.1} EV >", live::exposure_ev()),
        SettingKind::LiveDestipple => format!("< {} >", live::destipple().round() as i32),
        SettingKind::LiveDistance(f) => format!("< {} >", xenora_host::title_settings::display(f)),
        SettingKind::LiveQuality(q) => format!("< {} >", xenora_host::title_settings::display_quality(q)),
        SettingKind::EnvCycle { key, options } => {
            let cur = current_env_value(&hud.staged, key, options[0].0);
            let shown = options.iter().find(|&&(v, _)| v == cur).map_or(cur.as_str(), |&(_, l)| l);
            format!("< {shown} >")
        }
        SettingKind::ActionSave => {
            if hud.dirty {
                "[ Save * ]".to_owned()
            } else {
                "[ Saved ]".to_owned()
            }
        }
        SettingKind::ActionReset => "[ Enter ]".to_owned(),
    };
    format!("{:<16} {:>20}", item.label, val)
}

fn refresh(hud: &mut HudState) {
    if hud.selected < hud.scroll {
        hud.scroll = hud.selected;
    } else if hud.selected >= hud.scroll + VISIBLE_ROWS {
        hud.scroll = hud.selected + 1 - VISIBLE_ROWS;
    }
    let header_txt = format!(
        "CAPRI SETTINGS [F10]      {:>2} / {}{}",
        hud.selected + 1,
        ITEMS.len(),
        if hud.dirty { " *" } else { "" }
    );
    let cyan = NSColor::colorWithSRGBRed_green_blue_alpha(0.35, 0.95, 1.0, 1.0);
    let dim = NSColor::colorWithWhite_alpha(1.0, 0.78);
    let live_col = NSColor::colorWithSRGBRed_green_blue_alpha(0.55, 0.98, 0.70, 0.92);
    unsafe {
        let _: () = msg_send![&*hud.title_label, setStringValue: &*NSString::from_str(&header_txt)];
    }
    for slot in 0..VISIBLE_ROWS {
        let idx = hud.scroll + slot;
        let lbl = &hud.row_labels[slot];
        if idx >= ITEMS.len() {
            unsafe {
                let _: () = msg_send![&**lbl, setStringValue: &*NSString::from_str("")];
            }
            continue;
        }
        let is_sel = idx == hud.selected;
        let prefix = if is_sel { "▸ " } else { "  " };
        let full = format!("{prefix}{}", format_row(hud, idx));
        let is_live = matches!(
            ITEMS[idx].kind,
            SettingKind::LiveFg
                | SettingKind::LivePace
                | SettingKind::LiveRcas
                | SettingKind::LiveEv
                | SettingKind::LiveDestipple
                | SettingKind::LiveDistance(_)
        );
        let color = if is_sel {
            &cyan
        } else if is_live {
            &live_col
        } else {
            &dim
        };
        unsafe {
            let _: () = msg_send![&**lbl, setStringValue: &*NSString::from_str(&full)];
            let _: () = msg_send![&**lbl, setTextColor: &**color];
        }
    }
    let note = hud.flash_note.as_deref().unwrap_or(ITEMS[hud.selected].note);
    unsafe {
        let _: () = msg_send![&*hud.note_label, setStringValue: &*NSString::from_str(note)];
    }
}

fn adjust(hud: &mut HudState, delta: i32) {
    hud.flash_note = None;
    match ITEMS[hud.selected].kind {
        SettingKind::LiveFg => {
            let cur = live::framegen_mode() as i32;
            live::set_framegen_mode((cur + delta).rem_euclid(5) as u8);
            hud.dirty = true;
        }
        SettingKind::LivePace => {
            live::set_framegen_pace(!live::framegen_pace());
            hud.dirty = true;
        }
        SettingKind::LivePresentDrain => {
            live::set_present_drain(!live::present_drain());
            hud.dirty = true;
        }
        SettingKind::LiveAsyncQueue => {
            const DEPTHS: &[usize] = &[0, 4, 8, 16, 24];
            let cur = live::async_queue();
            let pos = DEPTHS.iter().position(|&d| d >= cur).unwrap_or(DEPTHS.len() - 1) as i32;
            let next = (pos + delta).rem_euclid(DEPTHS.len() as i32) as usize;
            live::set_async_queue(DEPTHS[next]);
            hud.dirty = true;
        }
        SettingKind::LiveRcas => {
            let next = ((live::rcas() * 20.0).round() as i32 + delta).clamp(0, 20) as f32 / 20.0;
            live::set_rcas(next);
            hud.dirty = true;
        }
        SettingKind::LiveEv => {
            let next = ((live::exposure_ev() * 10.0).round() as i32 + delta).clamp(-20, 20) as f32 / 10.0;
            live::set_exposure_ev(next);
            hud.dirty = true;
        }
        SettingKind::LiveDestipple => {
            let cur = live::destipple().round() as i32;
            live::set_destipple((cur + delta).clamp(0, 2) as f32);
            hud.dirty = true;
        }
        SettingKind::LiveDistance(f) => {
            xenora_host::title_settings::step(f, delta);
            hud.dirty = true;
        }
        SettingKind::LiveQuality(q) => {
            xenora_host::title_settings::step_quality(q, delta);
            hud.dirty = true;
        }
        SettingKind::EnvCycle { key, options } => {
            let cur = current_env_value(&hud.staged, key, options[0].0);
            let pos = options.iter().position(|&(v, _)| v == cur).unwrap_or(0) as i32;
            let next = (pos + delta).rem_euclid(options.len() as i32) as usize;
            hud.staged.insert(key.to_owned(), options[next].0.to_owned());
            hud.dirty = true;
        }
        SettingKind::ActionSave => match save_staged_env(&hud.staged) {
            Ok(()) => {
                hud.dirty = false;
                hud.flash_note = Some("Saved to Capri config.json!".to_owned());
            }
            Err(e) => {
                hud.flash_note = Some(format!("Save failed: {e}"));
            }
        },
        SettingKind::ActionReset => {
            live::set_rcas(0.35);
            live::set_exposure_ev(0.0);
            live::set_destipple(1.0);
            live::set_framegen_mode(1);
            live::set_framegen_pace(true);
            live::set_present_drain(true);
            live::set_async_queue(24);
            xenora_host::title_settings::reset_all();
            hud.dirty = true;
            hud.flash_note = Some("Live defaults restored.".to_owned());
        }
    }
}

fn build_perf_panel(parent: &NSView) -> PerfPanelState {
    let bounds = parent.bounds();
    let w = 320.0;
    let h = 316.0;
    let x = (bounds.size.width - w - 20.0).max(20.0);
    let y = (bounds.size.height - h - 20.0).max(20.0);

    let container = unsafe {
        let raw: *mut AnyObject = msg_send![class!(NSView), alloc];
        let ptr: *mut AnyObject = msg_send![raw, initWithFrame: CGRect::new(CGPoint::new(x, y), CGSize::new(w, h))];
        let v = Retained::from_raw(ptr).expect("NSView initWithFrame");
        let _: () = msg_send![&*v, setWantsLayer: Bool::YES];
        let _: () = msg_send![&*v, setAutoresizingMask: 9usize]; // NSViewMinXMargin | NSViewMinYMargin
        let layer: Option<Retained<AnyObject>> = msg_send![&*v, layer];
        if let Some(layer) = layer {
            let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.05, 0.06, 0.09, 0.86);
            let bg_cg: *const std::ffi::c_void = msg_send![&*bg, CGColor];
            let border = NSColor::colorWithSRGBRed_green_blue_alpha(0.45, 0.75, 1.0, 0.35);
            let border_cg: *const std::ffi::c_void = msg_send![&*border, CGColor];
            let _: () = msg_send![&*layer, setBackgroundColor: bg_cg];
            let _: () = msg_send![&*layer, setCornerRadius: 10.0f64];
            let _: () = msg_send![&*layer, setBorderWidth: 1.0f64];
            let _: () = msg_send![&*layer, setBorderColor: border_cg];
        }
        v
    };

    let header = make_text(
        CGRect::new(CGPoint::new(12.0, h - 34.0), CGSize::new(w - 24.0, 24.0)),
        "-- fps   --.- ms",
        16.0,
        true,
        0.98,
    );
    let graph = make_text(
        CGRect::new(CGPoint::new(12.0, h - 56.0), CGSize::new(w - 24.0, 18.0)),
        "────────────────────────────────",
        11.0,
        false,
        0.85,
    );
    let body = make_text(
        CGRect::new(CGPoint::new(12.0, 10.0), CGSize::new(w - 24.0, h - 72.0)),
        "Loading perf telemetry…",
        11.5,
        false,
        0.88,
    );
    unsafe {
        let blue = NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.78, 0.98, 0.95);
        let _: () = msg_send![&*graph, setTextColor: &*blue];
        let _: () = msg_send![&*container, addSubview: &*header];
        let _: () = msg_send![&*container, addSubview: &*graph];
        let _: () = msg_send![&*container, addSubview: &*body];
        let _: () = msg_send![parent, addSubview: &*container];
    }

    PerfPanelState {
        container,
        header,
        graph,
        body,
        visible: true,
        history_ms: std::collections::VecDeque::with_capacity(64),
        peak_vram_gb: 0.0,
    }
}

/// Updates the `F9` performance panel every HUD tick (called on the AppKit main thread).
pub fn update_perf(m: PerfMetrics) {
    PERF.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(p) = slot.as_mut() else { return };
        if m.frame_ms > 0.5 && m.frame_ms < 2000.0 {
            p.history_ms.push_back(m.frame_ms);
            while p.history_ms.len() > 60 {
                p.history_ms.pop_front();
            }
        }
        if m.vram_gb > p.peak_vram_gb {
            p.peak_vram_gb = m.vram_gb;
        }
        if !p.visible {
            return;
        }
        let header_txt = if m.native_fps > 0.1 && (m.shown_fps - m.native_fps).abs() > 1.0 {
            format!("{:>2.0} ({:>2.0}) fps   {:>5.1} ms", m.native_fps, m.shown_fps, m.frame_ms)
        } else {
            format!("{:>2.0} fps        {:>5.1} ms", m.shown_fps, m.frame_ms)
        };
        const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        let mut spark = String::with_capacity(32);
        let tail_start = p.history_ms.len().saturating_sub(30);
        for &ms in p.history_ms.iter().skip(tail_start) {
            let norm = ((ms - 16.0) / 84.0).clamp(0.0, 1.0);
            let idx = (norm * 7.0).round() as usize;
            spark.push(BARS[idx]);
        }
        let mut sorted: Vec<f64> = p.history_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct_ms = |q: f64| -> f64 {
            if sorted.is_empty() {
                m.frame_ms
            } else {
                let i = ((sorted.len() - 1) as f64 * q).round() as usize;
                sorted[i.min(sorted.len() - 1)]
            }
        };
        let p99_ms = pct_ms(0.99);
        let p999_ms = pct_ms(0.999);
        let max_ms = sorted.last().copied().unwrap_or(m.frame_ms);
        let fps_of = |ms: f64| if ms > 0.1 { 1000.0 / ms } else { 0.0 };

        let fmt_mb = |mb: u64| -> String {
            if mb >= 1024 {
                format!("{:>4.1} GB", mb as f64 / 1024.0)
            } else {
                format!("{:>4} MB", mb)
            }
        };
        let body_txt = format!(
            "1% low     {:>4.0} fps  {:>5.1} ms\n\
             0.1% low   {:>4.0} fps  {:>5.1} ms\n\
             Longest    {:>4.0} fps  {:>5.1} ms\n\
             GPU        {:>3.0}%   {:>5.1} ms  {:.1} MB/f\n\
             CPU        {:>3.0}%\n\
             RAM        {:>4.1} / {:>4.0} GB\n\
             VRAM       {:>4.1} / {:>4.1} GB  (pk {:.1})\n\
             ──────────────────────────────\n\
             Textures   {}  (stream {})\n\
             RT BVH     {}  Buffers {}\n\
             Mirrors    {}\n\
             ──────────────────────────────\n\
             Frame Gen  {}\n\
             RCAS / EV  {:.2} / {:+.1} EV\n\
             [F8] Teleport · [F9] Hide · [F10] Settings",
            fps_of(p99_ms), p99_ms,
            fps_of(p999_ms), p999_ms,
            fps_of(max_ms), max_ms,
            m.gpu_pct, m.gpu_ms, m.upload_mb_per_frame,
            m.cpu_pct,
            m.ram_gb, m.total_ram_gb,
            m.vram_gb, m.max_vram_gb, p.peak_vram_gb,
            fmt_mb(m.textures_mb), fmt_mb(m.streamed_mb),
            fmt_mb(m.rt_accel_mb), fmt_mb(m.buffers_mb),
            fmt_mb(m.mirror_mb),
            fg_name(live::framegen_mode()),
            live::rcas(), live::exposure_ev(),
        );
        unsafe {
            let _: () = msg_send![&*p.header, setStringValue: &*NSString::from_str(&header_txt)];
            let _: () = msg_send![&*p.graph, setStringValue: &*NSString::from_str(&spark)];
            let _: () = msg_send![&*p.body, setStringValue: &*NSString::from_str(&body_txt)];
        }
    });
    refresh_tp_live();
}

// ---------------------------------------------------------------------------
// In-game `F8` Viewpoints / Teleport & Time-of-Day HUD
// ---------------------------------------------------------------------------

const TP_VISIBLE_ROWS: usize = 10;

struct TpHudState {
    container: Retained<AnyObject>,
    title_label: Retained<AnyObject>,
    pose_label: Retained<AnyObject>,
    row_labels: Vec<Retained<AnyObject>>,
    note_label: Retained<AnyObject>,
    visible: bool,
    selected: usize,
    scroll: usize,
    hour: u32,
    lock_time: bool,
    weather_idx: u32,
    spots: Vec<xenora_host::world_control::Viewpoint>,
    flash: Option<String>,
}

thread_local! {
    static TP_HUD: RefCell<Option<TpHudState>> = const { RefCell::new(None) };
}

fn tp_row_count(tp: &TpHudState) -> usize {
    4 + tp.spots.len()
}

fn build_tp_hud(parent: &NSView) -> TpHudState {
    let bounds: CGRect = unsafe { msg_send![parent, bounds] };
    let w = 440.0f64;
    let h = 360.0f64;
    let x = 20.0f64;
    let y = (bounds.size.height - h - 20.0).max(20.0);

    let container = unsafe {
        let raw: *mut AnyObject = msg_send![class!(NSView), alloc];
        let ptr: *mut AnyObject = msg_send![raw, initWithFrame: CGRect::new(CGPoint::new(x, y), CGSize::new(w, h))];
        let v = Retained::from_raw(ptr).expect("NSView initWithFrame");
        let _: () = msg_send![&*v, setWantsLayer: Bool::YES];
        let _: () = msg_send![&*v, setAutoresizingMask: 8usize];
        let layer: Option<Retained<AnyObject>> = msg_send![&*v, layer];
        if let Some(layer) = layer {
            let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.04, 0.07, 0.11, 0.90);
            let bg_cg: *const std::ffi::c_void = msg_send![&*bg, CGColor];
            let border = NSColor::colorWithSRGBRed_green_blue_alpha(0.25, 0.85, 1.0, 0.60);
            let border_cg: *const std::ffi::c_void = msg_send![&*border, CGColor];
            let _: () = msg_send![&*layer, setBackgroundColor: bg_cg];
            let _: () = msg_send![&*layer, setCornerRadius: 12.0f64];
            let _: () = msg_send![&*layer, setBorderWidth: 1.0f64];
            let _: () = msg_send![&*layer, setBorderColor: border_cg];
        }
        v
    };

    let title_label = make_text(
        CGRect::new(CGPoint::new(14.0, h - 28.0), CGSize::new(w - 28.0, 20.0)),
        "CAPRI VIEWPOINTS & ENV [F8]",
        12.5,
        true,
        0.96,
    );
    let pose_label = make_text(
        CGRect::new(CGPoint::new(14.0, h - 48.0), CGSize::new(w - 28.0, 18.0)),
        "Pos: waiting for player in world...",
        10.5,
        false,
        0.82,
    );
    let note_label = make_text(
        CGRect::new(CGPoint::new(14.0, 28.0), CGSize::new(w - 28.0, 18.0)),
        "",
        10.5,
        false,
        0.82,
    );
    let hint = make_text(
        CGRect::new(CGPoint::new(14.0, 10.0), CGSize::new(w - 28.0, 16.0)),
        "↑/↓ Select · ←/→ Adjust · Enter TP/Apply · Del Remove · F8/Esc Close",
        10.0,
        false,
        0.52,
    );
    unsafe {
        let cyan = NSColor::colorWithSRGBRed_green_blue_alpha(0.32, 0.90, 1.0, 1.0);
        let _: () = msg_send![&*title_label, setTextColor: &*cyan];
        let _: () = msg_send![&*container, addSubview: &*title_label];
        let _: () = msg_send![&*container, addSubview: &*pose_label];
        let _: () = msg_send![&*container, addSubview: &*note_label];
        let _: () = msg_send![&*container, addSubview: &*hint];
    }

    let mut row_labels = Vec::with_capacity(TP_VISIBLE_ROWS);
    for idx in 0..TP_VISIBLE_ROWS {
        let ry = h - 74.0 - (idx as f64) * 23.0;
        let lbl = make_text(
            CGRect::new(CGPoint::new(14.0, ry), CGSize::new(w - 28.0, 20.0)),
            "",
            11.5,
            false,
            0.90,
        );
        unsafe {
            let _: () = msg_send![&*container, addSubview: &*lbl];
        }
        row_labels.push(lbl);
    }
    unsafe {
        let _: () = msg_send![parent, addSubview: &*container];
    }

    let mut tp = TpHudState {
        container,
        title_label,
        pose_label,
        row_labels,
        note_label,
        visible: true,
        selected: 0,
        scroll: 0,
        hour: 12,
        lock_time: xenora_host::world_control::is_time_locked(),
        weather_idx: 0,
        spots: xenora_host::world_control::load_viewpoints(),
        flash: None,
    };
    refresh_tp(&mut tp);
    tp
}

fn refresh_tp_live() {
    TP_HUD.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(tp) = slot.as_mut() else { return };
        if !tp.visible {
            return;
        }
        let pose_txt = match xenora_host::world_control::current_pose() {
            Some(p) => {
                let cam = match (p.cam_yaw_deg, p.cam_pitch_deg) {
                    (Some(y), Some(pt)) => format!(" · Cam: {y:.1}°/{pt:.1}°"),
                    _ => format!(" · Hdg: {:.1}°", p.heading_deg),
                };
                format!(
                    "Pos: ({:.1}, {:.1}, {:.1}){cam}{}",
                    p.x,
                    p.y,
                    p.z,
                    if p.in_vehicle { " [VEH]" } else { "" }
                )
            }
            None => "Pos: waiting for player in world...".to_owned(),
        };
        unsafe {
            let _: () = msg_send![&*tp.pose_label, setStringValue: &*NSString::from_str(&pose_txt)];
        }
    });
}

fn refresh_tp(tp: &mut TpHudState) {
    let total = tp_row_count(tp);
    if tp.selected >= total {
        tp.selected = total.saturating_sub(1);
    }
    if tp.selected < tp.scroll {
        tp.scroll = tp.selected;
    } else if tp.selected >= tp.scroll + TP_VISIBLE_ROWS {
        tp.scroll = tp.selected + 1 - TP_VISIBLE_ROWS;
    }

    let header = format!(
        "CAPRI VIEWPOINTS & ENV [F8]   {:>2} / {}",
        tp.selected + 1,
        total
    );
    let pose_txt = match xenora_host::world_control::current_pose() {
        Some(p) => {
            let cam = match (p.cam_yaw_deg, p.cam_pitch_deg) {
                (Some(y), Some(pt)) => format!(" · Cam: {y:.1}°/{pt:.1}°"),
                _ => format!(" · Hdg: {:.1}°", p.heading_deg),
            };
            format!(
                "Pos: ({:.1}, {:.1}, {:.1}){cam}{}",
                p.x,
                p.y,
                p.z,
                if p.in_vehicle { " [VEH]" } else { "" }
            )
        }
        None => "Pos: waiting for player in world...".to_owned(),
    };
    let wname = xenora_host::world_control::WEATHER_NAMES
        .get(tp.weather_idx as usize)
        .copied()
        .unwrap_or("?");
    let status = tp.flash.clone().unwrap_or_else(xenora_host::world_control::last_status);

    unsafe {
        let _: () = msg_send![&*tp.title_label, setStringValue: &*NSString::from_str(&header)];
        let _: () = msg_send![&*tp.pose_label, setStringValue: &*NSString::from_str(&pose_txt)];
        let _: () = msg_send![&*tp.note_label, setStringValue: &*NSString::from_str(&status)];
        let sel_color = NSColor::colorWithSRGBRed_green_blue_alpha(0.35, 0.95, 1.0, 1.0);
        let norm_color = NSColor::colorWithSRGBRed_green_blue_alpha(0.88, 0.90, 0.94, 0.90);
        for (slot_idx, lbl) in tp.row_labels.iter().enumerate() {
            let idx = tp.scroll + slot_idx;
            if idx >= total {
                let _: () = msg_send![&**lbl, setStringValue: &*NSString::from_str("")];
                continue;
            }
            let prefix = if idx == tp.selected { "▸ " } else { "  " };
            let text = match idx {
                0 => format!("{prefix}{:<20} [ Enter ]", "Save Current Spot"),
                1 => format!("{prefix}{:<20} < {:02}:00 >  [Enter]", "Time of Day", tp.hour),
                2 => format!("{prefix}{:<20} < {} >", "Lock Time", if tp.lock_time { "ON" } else { "OFF" }),
                3 => format!("{prefix}{:<20} < {} > [Enter]", "Weather", wname),
                n => {
                    let vp = &tp.spots[n - 4];
                    format!(
                        "{prefix}{:<12} ({:.0}, {:.0}, {:.0}) [TP]",
                        vp.name, vp.x, vp.y, vp.z
                    )
                }
            };
            let _: () = msg_send![&**lbl, setStringValue: &*NSString::from_str(&text)];
            let _: () = msg_send![&**lbl, setTextColor: if idx == tp.selected { &*sel_color } else { &*norm_color }];
        }
    }
}

fn tp_adjust(tp: &mut TpHudState, delta: i32) {
    tp.flash = None;
    match tp.selected {
        0 if delta == 0 => {
            match xenora_host::world_control::save_current_viewpoint(Some(tp.hour), 0, Some(tp.weather_idx)) {
                Ok(vp) => {
                    tp.spots = xenora_host::world_control::load_viewpoints();
                    tp.flash = Some(format!("Saved '{}' ({:.1}, {:.1}, {:.1})", vp.name, vp.x, vp.y, vp.z));
                }
                Err(e) => tp.flash = Some(e),
            }
        }
        1 => {
            if delta != 0 {
                tp.hour = ((tp.hour as i32 + delta).rem_euclid(24)) as u32;
                if tp.lock_time {
                    xenora_host::world_control::set_lock_time(true, tp.hour, 0);
                }
            } else {
                xenora_host::world_control::queue_time(tp.hour, 0);
                tp.flash = Some(format!("Set clock -> {:02}:00", tp.hour));
            }
        }
        2 => {
            tp.lock_time = !tp.lock_time;
            xenora_host::world_control::set_lock_time(tp.lock_time, tp.hour, 0);
            tp.flash = Some(if tp.lock_time {
                format!("Clock locked at {:02}:00", tp.hour)
            } else {
                "Clock unlocked".to_owned()
            });
        }
        3 => {
            let n = xenora_host::world_control::WEATHER_NAMES.len() as i32;
            if delta != 0 {
                tp.weather_idx = ((tp.weather_idx as i32 + delta).rem_euclid(n)) as u32;
            } else {
                xenora_host::world_control::queue_weather(tp.weather_idx);
                let wname = xenora_host::world_control::WEATHER_NAMES
                    .get(tp.weather_idx as usize)
                    .copied()
                    .unwrap_or("?");
                tp.flash = Some(format!("Locked weather -> {wname}"));
            }
        }
        n if n >= 4 && delta == 0 => {
            let vp = tp.spots[n - 4].clone();
            xenora_host::world_control::queue_teleport(vp.x, vp.y, vp.z, vp.heading_deg);
            if let (Some(cy), Some(cp)) = (vp.cam_yaw_deg, vp.cam_pitch_deg) {
                xenora_host::world_control::queue_camera_angle(cy, cp);
            }
            if let Some(h) = vp.hour {
                tp.hour = h;
                xenora_host::world_control::queue_time(h, vp.minute);
            }
            if let Some(w) = vp.weather {
                tp.weather_idx = w;
                xenora_host::world_control::queue_weather(w);
            }
            tp.flash = Some(format!("Teleporting -> '{}' ({:.1}, {:.1}, {:.1})", vp.name, vp.x, vp.y, vp.z));
        }
        _ => {}
    }
}

fn sync_hud_capture_flag() {
    let f8_open = TP_HUD.with(|cell| cell.borrow().as_ref().is_some_and(|t| t.visible));
    let f10_open = HUD.with(|cell| cell.borrow().as_ref().is_some_and(|h| h.visible));
    xenora_host::world_control::set_hud_menu_open(f8_open || f10_open);
}

/// Handles `keyDown` inside the game view. Returns `true` if the key was consumed by the
/// in-game `F8` viewpoints HUD, `F9` perf panel, or `F10` settings HUD.
pub fn handle_key(key_code: u16, parent: &NSView) -> bool {
    if key_code == VK_F8 {
        // Hide F10 settings HUD if open so the two top-left panels never overlap.
        HUD.with(|cell| {
            if let Some(hud) = cell.borrow_mut().as_mut() {
                hud.visible = false;
                unsafe {
                    let _: () = msg_send![&*hud.container, setHidden: Bool::YES];
                }
            }
        });
        TP_HUD.with(|cell| {
            let mut slot = cell.borrow_mut();
            if let Some(tp) = slot.as_mut() {
                tp.visible = !tp.visible;
                unsafe {
                    let _: () = msg_send![&*tp.container, setHidden: Bool::new(!tp.visible)];
                }
                if tp.visible {
                    tp.spots = xenora_host::world_control::load_viewpoints();
                    tp.flash = None;
                    refresh_tp(tp);
                }
            } else {
                *slot = Some(build_tp_hud(parent));
            }
        });
        sync_hud_capture_flag();
        return true;
    }
    let tp_consumed = TP_HUD.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(tp) = slot.as_mut() else {
            return false;
        };
        if !tp.visible {
            return false;
        }
        match key_code {
            VK_ESC => {
                tp.visible = false;
                unsafe {
                    let _: () = msg_send![&*tp.container, setHidden: Bool::YES];
                }
                true
            }
            VK_UP => {
                let total = tp_row_count(tp);
                tp.selected = if tp.selected == 0 { total - 1 } else { tp.selected - 1 };
                refresh_tp(tp);
                true
            }
            VK_DOWN => {
                let total = tp_row_count(tp);
                tp.selected = (tp.selected + 1) % total;
                refresh_tp(tp);
                true
            }
            VK_LEFT => {
                tp_adjust(tp, -1);
                refresh_tp(tp);
                true
            }
            VK_RIGHT => {
                tp_adjust(tp, 1);
                refresh_tp(tp);
                true
            }
            VK_RETURN => {
                tp_adjust(tp, 0);
                refresh_tp(tp);
                true
            }
            VK_BACKSPACE | VK_FORWARD_DELETE if tp.selected >= 4 => {
                let idx = tp.selected - 4;
                match xenora_host::world_control::delete_viewpoint(idx) {
                    Ok(name) => {
                        tp.spots = xenora_host::world_control::load_viewpoints();
                        let total = tp_row_count(tp);
                        if tp.selected >= total {
                            tp.selected = total.saturating_sub(1);
                        }
                        tp.flash = Some(format!("Deleted '{name}'"));
                    }
                    Err(e) => tp.flash = Some(e),
                }
                refresh_tp(tp);
                true
            }
            _ => false,
        }
    });
    if tp_consumed {
        sync_hud_capture_flag();
        return true;
    }
    if key_code == VK_F9 {
        PERF.with(|cell| {
            let mut slot = cell.borrow_mut();
            if let Some(p) = slot.as_mut() {
                p.visible = !p.visible;
                unsafe {
                    let _: () = msg_send![&*p.container, setHidden: Bool::new(!p.visible)];
                }
            } else {
                *slot = Some(build_perf_panel(parent));
            }
        });
        return true;
    }
    if key_code == VK_F10 {
        TP_HUD.with(|cell| {
            if let Some(tp) = cell.borrow_mut().as_mut() {
                tp.visible = false;
                unsafe {
                    let _: () = msg_send![&*tp.container, setHidden: Bool::YES];
                }
            }
        });
    }
    let f10_consumed = HUD.with(|cell| {
        let mut slot = cell.borrow_mut();
        if key_code == VK_F10 {
            if let Some(hud) = slot.as_mut() {
                hud.visible = !hud.visible;
                unsafe {
                    let _: () = msg_send![&*hud.container, setHidden: Bool::new(!hud.visible)];
                }
                if hud.visible {
                    hud.flash_note = None;
                    refresh(hud);
                }
            } else {
                *slot = Some(build_hud(parent));
            }
            return true;
        }
        let Some(hud) = slot.as_mut() else {
            return false;
        };
        if !hud.visible {
            return false;
        }
        match key_code {
            VK_ESC => {
                hud.visible = false;
                unsafe {
                    let _: () = msg_send![&*hud.container, setHidden: Bool::YES];
                }
                true
            }
            VK_UP => {
                hud.flash_note = None;
                hud.selected = if hud.selected == 0 { ITEMS.len() - 1 } else { hud.selected - 1 };
                refresh(hud);
                true
            }
            VK_DOWN => {
                hud.flash_note = None;
                hud.selected = (hud.selected + 1) % ITEMS.len();
                refresh(hud);
                true
            }
            VK_LEFT => {
                adjust(hud, -1);
                refresh(hud);
                true
            }
            VK_RIGHT => {
                adjust(hud, 1);
                refresh(hud);
                true
            }
            VK_RETURN if matches!(ITEMS[hud.selected].kind, SettingKind::ActionSave | SettingKind::ActionReset) => {
                adjust(hud, 0);
                refresh(hud);
                true
            }
            _ => false,
        }
    });
    if f10_consumed {
        sync_hud_capture_flag();
    }
    f10_consumed
}
