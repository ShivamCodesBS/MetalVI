//! In-game player pose reader, clean teleport, time-of-day lock, and weather lock
//! for `game_scarlett_master.exe` on native ARM64 macOS (via FEXCore `guest::call`).
//!
//! RVAs and byte signatures match the verified `game_scarlett_master.exe` build:
//! - `g_pLocalPlayerPed`: `base + 0xab5_6e38`
//! - `g_pLocalPlayerVehicle`: `base + 0xab7_60c8`
//! - `CEntity::SetMatrix`: `vtable + 0x170` (`(entity, &mat34, 1, 1, 1)`)
//! - `CLOCK_SetTimeOfDayExact`: `base + 0x1ab_9b20` (`(hour, min, sec)`)
//! - `WEATHER_SetWeatherTypeImmediate`: `base + 0x237_1e60` (`(weather_idx, flags)`)
//!
//! Invoked on the game's own update thread from `title_settings::needs_update_marshal`,
//! and driven either from the in-game `F8` Viewpoints HUD (`overlay.rs`) or via env vars:
//! - `XH_TELEPORT="x,y,z[,heading]"`
//! - `XH_TIME_OF_DAY="HH[:MM]"`
//! - `XH_LOCK_TIME=1`
//! - `XH_WEATHER=<0..14>`

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const PLAYER_PED: usize = 0xab5_6e38;
const PLAYER_VEHICLE: usize = 0xab7_60c8;
const ACTIVE_CAMERA_TRANSFORM: usize = 0xa02_cf40;
const SET_CLOCK_EXACT: usize = 0x1ab_9b20;
const SET_WEATHER_IMMEDIATE: usize = 0x237_1e60;
const PLAYER_POS_FN: usize = 0x4f9_3c60;
const ENTITY_SET_MATRIX_SITE: usize = 0x33b_d001;
const SET_MATRIX_VTABLE_OFF: usize = 0x170;
const MAX_IMAGE_SPAN: usize = 0x2000_0000;

const SIG_PLAYER_POS: [u8; 32] = [
    0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0x05, 0xcd, 0x31, 0xbc, 0x05, 0x48, 0x89, 0xca, 0x48, 0x85,
    0xc0, 0x74, 0x1b, 0xc5, 0xf8, 0x28, 0x40, 0x70, 0x48, 0x8d, 0x4c, 0x24, 0x20, 0xc5, 0xf8, 0x29,
];
const SIG_SET_MATRIX: [u8; 27] = [
    0x48, 0x8b, 0x03, 0x48, 0x8d, 0x56, 0x10, 0x48, 0x89, 0xd9, 0x41, 0xb0, 0x01, 0x41, 0xb1, 0x01,
    0xc6, 0x44, 0x24, 0x20, 0x01, 0xff, 0x90, 0x70, 0x01, 0x00, 0x00,
];
const SIG_SET_CLOCK: [u8; 16] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5, 0xfc, 0x10, 0x05, 0x91, 0x32, 0x0a, 0x09, 0x45,
];
const SIG_SET_WEATHER: [u8; 16] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x39, 0x0d, 0x14, 0x40, 0x7d, 0x08, 0x76, 0x4f, 0x89, 0xd6,
];

pub const WEATHER_NAMES: &[&str] = &[
    "ExtraSunny",
    "Clear",
    "Clouds",
    "Smog",
    "Foggy",
    "Overcast",
    "Rain",
    "Thunder",
    "Clearing",
    "Neutral",
    "Snow",
    "Blizzard",
    "LightSnow",
    "Xmas",
    "Halloween",
];

#[derive(Clone, Copy, Debug, Default)]
pub struct WorldPose {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub heading_deg: f32,
    pub cam_yaw_deg: Option<f32>,
    pub cam_pitch_deg: Option<f32>,
    pub in_vehicle: bool,
}

#[derive(Clone, Debug)]
pub struct Viewpoint {
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub heading_deg: Option<f32>,
    pub cam_yaw_deg: Option<f32>,
    pub cam_pitch_deg: Option<f32>,
    pub hour: Option<u32>,
    pub minute: u32,
    pub weather: Option<u32>,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct Mat34 {
    cols: [[f32; 4]; 4],
}

/// Packs world-space `(x, y, z)` into RAGE's 16-byte sector-relative `cols[3]`:
/// `[local_x, local_y, z, f32::from_bits((sec_y as u16) << 16 | (sec_x as u16))]`
/// where each sector is 32m × 32m. Enables teleporting across any chunk on the map.
fn pack_sector_pos(x: f32, y: f32, z: f32) -> [f32; 4] {
    let sx = (x / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i32 as i16;
    let sy = (y / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i32 as i16;
    let lx = x - f32::from(sx) * 32.0;
    let ly = y - f32::from(sy) * 32.0;
    let sector_bits = u32::from(sx as u16) | (u32::from(sy as u16) << 16);
    [lx, ly, z, f32::from_bits(sector_bits)]
}

/// Unpacks RAGE's 16-byte sector-relative `cols[3]` (`CEntity + 0x70`) to true world `(x, y, z)`.
fn unpack_sector_pos(raw: [f32; 4]) -> (f32, f32, f32) {
    let bits = raw[3].to_bits();
    let sx = (bits & 0xffff) as u16 as i16;
    let sy = (bits >> 16) as u16 as i16;
    let x = f32::from(sx) * 32.0 + raw[0];
    let y = f32::from(sy) * 32.0 + raw[1];
    (x, y, raw[2])
}

impl Mat34 {
    fn for_teleport(existing: &Mat34, x: f32, y: f32, z: f32, heading_deg: Option<f32>) -> Self {
        let mut out = *existing;
        if let Some(deg) = heading_deg {
            let rad = deg.to_radians();
            let (s, c) = rad.sin_cos();
            out.cols[0] = [c, s, 0.0, existing.cols[0][3]];
            out.cols[1] = [-s, c, 0.0, existing.cols[1][3]];
            out.cols[2] = [0.0, 0.0, 1.0, existing.cols[2][3]];
        }
        out.cols[3] = pack_sector_pos(x, y, z);
        out
    }

    fn world_pos(&self) -> (f32, f32, f32) {
        unpack_sector_pos(self.cols[3])
    }

    fn heading_deg(&self) -> f32 {
        let rad = self.cols[0][1].atan2(self.cols[0][0]);
        let mut deg = rad.to_degrees();
        if deg < 0.0 {
            deg += 360.0;
        }
        deg
    }
}

#[derive(Clone, Copy, Default)]
struct Caps {
    teleport_ok: bool,
    clock_ok: bool,
    weather_ok: bool,
}

struct Pending {
    teleport: Option<(f32, f32, f32, Option<f32>)>,
    /// Target camera angle `(yaw_rad, pitch_rad, remaining_frames)` steered via `look_pull`.
    cam_target: Option<(f32, f32, u32)>,
    time: Option<(u32, u32)>,
    weather: Option<u32>,
    lock_time: bool,
    locked_hour: u32,
    locked_min: u32,
    env_delay_ticks: u32,
    env_applied: bool,
    status: String,
}

impl Pending {
    const fn new() -> Self {
        Self {
            teleport: None,
            cam_target: None,
            time: None,
            weather: None,
            lock_time: false,
            locked_hour: 12,
            locked_min: 0,
            env_delay_ticks: 0,
            env_applied: false,
            status: String::new(),
        }
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static CAPS: OnceLock<Caps> = OnceLock::new();
static LIVE_POSE: Mutex<Option<WorldPose>> = Mutex::new(None);
static PENDING: Mutex<Pending> = Mutex::new(Pending::new());
static HAS_WORK: AtomicBool = AtomicBool::new(false);
/// True while an interactive Capri overlay HUD (`F8` or `F10`) is visible so
/// `gameinput` masks navigation keys (arrows, Enter, Esc, Backspace/Delete).
static HUD_MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// One-shot full-res screenshot destination requested via `XH_LIVE_CMD` (`shot <path.bmp>`).
static LIVE_SHOT: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Pending live `present_drain` override requested via `XH_LIVE_CMD` (`present_drain 0|1`).
static LIVE_DRAIN_CMD: Mutex<Option<bool>> = Mutex::new(None);

pub fn take_live_shot() -> Option<PathBuf> {
    LIVE_SHOT.lock().ok()?.take()
}

pub fn take_live_drain_cmd() -> Option<bool> {
    LIVE_DRAIN_CMD.lock().ok()?.take()
}

fn poll_live_cmd() {
    static CMD_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    static TICK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(path) = CMD_PATH
        .get_or_init(|| std::env::var_os("XH_LIVE_CMD").filter(|p| !p.is_empty()).map(PathBuf::from))
        .as_ref()
    else {
        return;
    };
    if TICK.fetch_add(1, Ordering::Relaxed) % 15 != 0 {
        return;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    if text.trim().is_empty() {
        return;
    }
    let _ = std::fs::write(path, "");
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "time" if parts.len() >= 2 => {
                let mut it = parts[1].split(':');
                if let Some(h) = it.next().and_then(|s| s.parse::<u32>().ok()) {
                    let m = it.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                    set_lock_time(true, h, m);
                    eprintln!("[xhost] live_cmd: time {:02}:{:02} (locked)", h % 24, m % 60);
                }
            }
            "weather" if parts.len() >= 2 => {
                if let Ok(w) = parts[1].parse::<u32>() {
                    queue_weather(w);
                    eprintln!("[xhost] live_cmd: weather {w}");
                }
            }
            "tp" if parts.len() >= 4 => {
                if let (Ok(x), Ok(y), Ok(z)) = (parts[1].parse(), parts[2].parse(), parts[3].parse()) {
                    let hdg = parts.get(4).and_then(|s| s.parse().ok());
                    queue_teleport(x, y, z, hdg);
                    if let (Some(cy), Some(cp)) = (
                        parts.get(5).and_then(|s| s.parse().ok()),
                        parts.get(6).and_then(|s| s.parse().ok()),
                    ) {
                        queue_camera_angle(cy, cp);
                    }
                }
            }
            "quality" if parts.len() >= 3 => {
                use crate::title_settings::{QualityField, set_quality};
                let field = match parts[1] {
                    "sun" => Some(QualityField::SunShadows),
                    "gi" => Some(QualityField::GlobalIllum),
                    "local" => Some(QualityField::LocalShadows),
                    "refl" => Some(QualityField::Reflections),
                    "sss" => Some(QualityField::Subsurface),
                    "vol" => Some(QualityField::Volumetrics),
                    _ => None,
                };
                if let Some(f) = field {
                    let v = parts[2].parse::<i32>().ok();
                    set_quality(f, v);
                    eprintln!("[xhost] live_cmd: quality {:?}={v:?}", f);
                }
            }
            "dist" if parts.len() >= 3 => {
                use crate::title_settings::{DistanceField, set_distance};
                let field = match parts[1] {
                    "render" => Some(DistanceField::Render),
                    "grass" => Some(DistanceField::Grass),
                    "tex" => Some(DistanceField::Texture),
                    _ => None,
                };
                if let Some(f) = field {
                    let v = parts[2].parse::<f32>().ok();
                    set_distance(f, v);
                    eprintln!("[xhost] live_cmd: dist {:?}={v:?}", f);
                }
            }
            "present_drain" if parts.len() >= 2 => {
                let on = parts[1] != "0";
                *LIVE_DRAIN_CMD.lock().unwrap_or_else(|e| e.into_inner()) = Some(on);
                eprintln!("[xhost] live_cmd: present_drain={on}");
            }
            "shot" if parts.len() >= 2 => {
                let p = PathBuf::from(parts[1..].join(" "));
                *LIVE_SHOT.lock().unwrap_or_else(|e| e.into_inner()) = Some(p.clone());
                eprintln!("[xhost] live_cmd: shot -> {}", p.display());
            }
            _ => {}
        }
    }
}

pub fn set_hud_menu_open(open: bool) {
    HUD_MENU_OPEN.store(open, Ordering::Release);
}

pub fn is_hud_menu_open() -> bool {
    HUD_MENU_OPEN.load(Ordering::Acquire)
}

/// Safe kernel-checked memory read so probing guest pointers can never fault.
fn read_mem(addr: usize, out: &mut [u8]) -> bool {
    if addr < 0x10000 {
        return false;
    }
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out_size: *mut u64) -> i32;
    }
    let mut got = 0u64;
    // SAFETY: kernel copies into `out` or returns non-zero without faulting.
    unsafe {
        mach_vm_read_overwrite(mach_task_self_, addr as u64, out.len() as u64, out.as_mut_ptr() as u64, &mut got) == 0
            && got == out.len() as u64
    }
}

fn read_usize(addr: usize) -> Option<usize> {
    let mut buf = [0u8; 8];
    read_mem(addr, &mut buf).then(|| usize::from_le_bytes(buf))
}

fn read_mat34(entity: usize) -> Option<Mat34> {
    let mut raw = [0u8; 64];
    if !read_mem(entity + 0x40, &mut raw) {
        return None;
    }
    let mut cols = [[0.0f32; 4]; 4];
    for (c, col) in cols.iter_mut().enumerate() {
        for (r, val) in col.iter_mut().enumerate() {
            let off = (c * 4 + r) * 4;
            *val = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        }
    }
    Some(Mat34 { cols })
}

/// Called once from `title_settings::install` with the mapped main image bounds.
pub fn init(base: usize, size: usize) {
    BASE.store(base, Ordering::Release);
    let check = |rva: usize, sig: &[u8]| -> bool {
        if rva + sig.len() > size {
            return false;
        }
        let mut buf = vec![0u8; sig.len()];
        read_mem(base + rva, &mut buf) && buf.as_slice() == sig
    };
    let caps = Caps {
        teleport_ok: check(PLAYER_POS_FN, &SIG_PLAYER_POS) && check(ENTITY_SET_MATRIX_SITE, &SIG_SET_MATRIX),
        clock_ok: check(SET_CLOCK_EXACT, &SIG_SET_CLOCK),
        weather_ok: check(SET_WEATHER_IMMEDIATE, &SIG_SET_WEATHER),
    };
    let _ = CAPS.set(caps);
    eprintln!(
        "[xhost] world_control: verified hooks (teleport={}, clock={}, weather={})",
        caps.teleport_ok, caps.clock_ok, caps.weather_ok
    );

    // Pre-parse optional deterministic env vars so they apply as soon as player ped spawns.
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut any_env = false;
    if let Ok(raw) = std::env::var("XH_TELEPORT") {
        let nums: Vec<f32> = raw.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if nums.len() >= 3 {
            p.teleport = Some((nums[0], nums[1], nums[2], nums.get(3).copied()));
            if let (Some(&yaw_deg), Some(&pitch_deg)) = (nums.get(4), nums.get(5)) {
                p.cam_target = Some((yaw_deg.to_radians(), pitch_deg.to_radians(), 90));
            }
            p.env_delay_ticks = std::env::var("XH_TELEPORT_DELAY_TICKS")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            any_env = true;
        }
    }
    if let Ok(raw) = std::env::var("XH_TIME_OF_DAY") {
        let mut it = raw.trim().split(':');
        if let Some(h) = it.next().and_then(|s| s.parse::<u32>().ok()) {
            let m = it.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            p.time = Some((h % 24, m % 60));
            p.locked_hour = h % 24;
            p.locked_min = m % 60;
            any_env = true;
        }
    }
    if std::env::var("XH_LOCK_TIME").is_ok_and(|v| v.trim() == "1") {
        p.lock_time = true;
        any_env = true;
    }
    if let Ok(raw) = std::env::var("XH_WEATHER") {
        if let Ok(idx) = raw.trim().parse::<u32>() {
            p.weather = Some(idx);
            any_env = true;
        }
    }
    if !any_env {
        p.env_applied = true;
    } else {
        HAS_WORK.store(true, Ordering::Release);
    }
}

pub fn current_pose() -> Option<WorldPose> {
    *LIVE_POSE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn last_status() -> String {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).status.clone()
}

pub fn is_time_locked() -> bool {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).lock_time
}

pub fn queue_teleport(x: f32, y: f32, z: f32, heading_deg: Option<f32>) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.teleport = Some((x, y, z, heading_deg));
    HAS_WORK.store(true, Ordering::Release);
}

pub fn queue_camera_angle(yaw_deg: f32, pitch_deg: f32) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.cam_target = Some((yaw_deg.to_radians(), pitch_deg.to_radians(), 60));
}

/// Reads the live camera `(yaw_rad, pitch_rad)` from `g_mActiveCameraTransform` (`+0x10` forward vector).
pub fn read_camera_angles(base: usize) -> Option<(f32, f32)> {
    let mut fwd = [0u8; 12];
    if !read_mem(base + ACTIVE_CAMERA_TRANSFORM + 0x10, &mut fwd) {
        return None;
    }
    let fx = f32::from_le_bytes([fwd[0], fwd[1], fwd[2], fwd[3]]);
    let fy = f32::from_le_bytes([fwd[4], fwd[5], fwd[6], fwd[7]]);
    let fz = f32::from_le_bytes([fwd[8], fwd[9], fwd[10], fwd[11]]);
    if !fx.is_finite() || !fy.is_finite() || !fz.is_finite() || (fx * fx + fy * fy + fz * fz) < 0.1 {
        return None;
    }
    let yaw = fx.atan2(fy);
    let pitch = fz.clamp(-0.995, 0.995).asin();
    Some((yaw, pitch))
}

fn wrap_pi(mut a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Closed-loop camera angle steer called from `mouse_camera::look_pull_marshal`.
/// Returns `Some((dHeading, dPitch))` in radians to write to `LookInputBlock` until
/// the live camera matches the saved viewpoint's yaw/pitch within ~0.1°.
pub fn take_camera_steer(base: usize) -> Option<(f32, f32)> {
    let mut p = PENDING.lock().ok()?;
    if p.env_delay_ticks > 0 || p.teleport.is_some() {
        return None;
    }
    let (target_yaw, target_pitch, remaining) = p.cam_target?;
    if remaining == 0 {
        p.cam_target = None;
        return None;
    }
    let (cur_yaw, cur_pitch) = read_camera_angles(base)?;
    let yaw_err = wrap_pi(target_yaw - cur_yaw);
    let pitch_err = target_pitch - cur_pitch;
    if yaw_err.abs() < 0.002 && pitch_err.abs() < 0.002 {
        p.cam_target = None;
        return None;
    }
    p.cam_target = Some((target_yaw, target_pitch, remaining - 1));
    // Sign convention matches `mouse_camera.rs`: negative dHeading turns clockwise (+yaw),
    // positive dPitch pitches up (+pitch).
    let dh = (-yaw_err * 0.85).clamp(-0.6, 0.6);
    let dp = (pitch_err * 0.85).clamp(-0.4, 0.4);
    Some((dh, dp))
}

pub fn queue_time(hour: u32, minute: u32) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.time = Some((hour % 24, minute % 60));
    p.locked_hour = hour % 24;
    p.locked_min = minute % 60;
    HAS_WORK.store(true, Ordering::Release);
}

pub fn set_lock_time(lock: bool, hour: u32, minute: u32) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.lock_time = lock;
    p.locked_hour = hour % 24;
    p.locked_min = minute % 60;
    if lock {
        p.time = Some((hour % 24, minute % 60));
        HAS_WORK.store(true, Ordering::Release);
    }
}

pub fn queue_weather(idx: u32) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.weather = Some(idx);
    HAS_WORK.store(true, Ordering::Release);
}

fn read_live_entity(base: usize) -> Option<(usize, bool, Mat34)> {
    let ped = read_usize(base + PLAYER_PED)?;
    if ped == 0 {
        return None;
    }
    let veh = read_usize(base + PLAYER_VEHICLE).unwrap_or(0);
    let (entity, in_veh) = if veh != 0 { (veh, true) } else { (ped, false) };
    let mat = read_mat34(entity)?;
    Some((entity, in_veh, mat))
}

/// Called every frame on the game's update thread from `title_settings::needs_update_marshal`.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn tick_on_game_thread() {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let Some(caps) = CAPS.get().copied() else {
        return;
    };

    // Always keep the live pose + camera angle updated for the F8 HUD.
    let live = read_live_entity(base);
    let cam = read_camera_angles(base);
    if let Some((_, in_vehicle, mat)) = live {
        let (wx, wy, wz) = mat.world_pos();
        *LIVE_POSE.lock().unwrap_or_else(|e| e.into_inner()) = Some(WorldPose {
            x: wx,
            y: wy,
            z: wz,
            heading_deg: mat.heading_deg(),
            cam_yaw_deg: cam.map(|(y, _)| y.to_degrees()),
            cam_pitch_deg: cam.map(|(_, p)| p.to_degrees()),
            in_vehicle,
        });
    } else {
        *LIVE_POSE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        return; // Player not in world yet; defer any queued teleport/env ops.
    }

    if !HAS_WORK.load(Ordering::Acquire) {
        poll_live_cmd();
        if !HAS_WORK.load(Ordering::Acquire) {
            return;
        }
    } else {
        poll_live_cmd();
    }

    let (tp, time_op, weather_op, lock_time, lh, lm) = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let tp = if p.env_delay_ticks > 0 {
            p.env_delay_ticks -= 1;
            None
        } else {
            p.teleport.take()
        };
        let time_op = p.time.take();
        let weather_op = p.weather.take();
        p.env_applied = true;
        if !p.lock_time && p.teleport.is_none() {
            HAS_WORK.store(false, Ordering::Release);
        }
        (tp, time_op, weather_op, p.lock_time, p.locked_hour, p.locked_min)
    };

    let mut notes = Vec::new();

    if let Some((x, y, z, heading)) = tp {
        if caps.teleport_ok {
            if let Some((entity, in_veh, existing)) = live {
                if let Some(vtable) = read_usize(entity) {
                    if let Some(set_fn) = read_usize(vtable + SET_MATRIX_VTABLE_OFF) {
                        if set_fn >= base && set_fn < base.saturating_add(MAX_IMAGE_SPAN) {
                            let target = Mat34::for_teleport(&existing, x, y, z, heading);
                            // SAFETY: verified CEntity::SetMatrix vtable slot on the game update thread.
                            unsafe {
                                let _ = crate::guest::call(set_fn, &[entity as u64, (&raw const target) as u64, 1, 1, 1]);
                            }
                            let kind = if in_veh { "veh" } else { "ped" };
                            let msg = format!("TP {kind} -> ({x:.1}, {y:.1}, {z:.1})");
                            eprintln!("[xhost] world_control: {msg}");
                            notes.push(msg);
                        }
                    }
                }
            }
        } else {
            notes.push("TP unavailable (sig mismatch)".to_owned());
        }
    }

    let apply_clock = time_op.or_else(|| lock_time.then_some((lh, lm)));
    if let Some((h, m)) = apply_clock {
        if caps.clock_ok {
            // SAFETY: byte-verified CLOCK_SetTimeOfDayExact(hour, min, 0) on the game update thread.
            unsafe {
                let _ = crate::guest::call(base + SET_CLOCK_EXACT, &[u64::from(h), u64::from(m), 0]);
            }
            if time_op.is_some() {
                notes.push(format!("Clock {h:02}:{m:02}"));
            }
        }
    }

    if let Some(w) = weather_op {
        if caps.weather_ok {
            // SAFETY: byte-verified WEATHER_SetWeatherTypeImmediate(idx, 1) (flags=1 locks weather).
            unsafe {
                let _ = crate::guest::call(base + SET_WEATHER_IMMEDIATE, &[u64::from(w), 1]);
            }
            let wname = WEATHER_NAMES.get(w as usize).copied().unwrap_or("?");
            let msg = format!("Weather {wname} (locked)");
            eprintln!("[xhost] world_control: {msg}");
            notes.push(msg);
        }
    }

    if !notes.is_empty() {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).status = notes.join(" · ");
    }
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn tick_on_game_thread() {}

// ---------------------------------------------------------------------------
// Persistent viewpoints.tsv in ~/Library/Application Support/Capri/
// Format: name\tx\ty\tz\theading\thour\tminute\tweather\tcam_yaw\tcam_pitch
// ---------------------------------------------------------------------------

pub fn viewpoints_path() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Application Support/Capri/viewpoints.tsv")
    } else {
        PathBuf::from("viewpoints.tsv")
    }
}

pub fn load_viewpoints() -> Vec<Viewpoint> {
    let path = viewpoints_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .filter_map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 4 {
                return None;
            }
            Some(Viewpoint {
                name: cols[0].trim().to_owned(),
                x: cols[1].trim().parse().ok()?,
                y: cols[2].trim().parse().ok()?,
                z: cols[3].trim().parse().ok()?,
                heading_deg: cols.get(4).and_then(|s| s.trim().parse().ok()),
                hour: cols.get(5).and_then(|s| s.trim().parse().ok()),
                minute: cols.get(6).and_then(|s| s.trim().parse().ok()).unwrap_or(0),
                weather: cols.get(7).and_then(|s| s.trim().parse().ok()),
                cam_yaw_deg: cols.get(8).and_then(|s| s.trim().parse().ok()),
                cam_pitch_deg: cols.get(9).and_then(|s| s.trim().parse().ok()),
            })
        })
        .collect()
}

pub fn save_viewpoints(list: &[Viewpoint]) -> Result<(), String> {
    let path = viewpoints_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut text = String::from("# name\tx\ty\tz\theading\thour\tminute\tweather\tcam_yaw\tcam_pitch\n");
    for vp in list {
        let hdg = vp.heading_deg.map(|v| format!("{v:.2}")).unwrap_or_default();
        let hr = vp.hour.map(|v| v.to_string()).unwrap_or_default();
        let wx = vp.weather.map(|v| v.to_string()).unwrap_or_default();
        let cy = vp.cam_yaw_deg.map(|v| format!("{v:.2}")).unwrap_or_default();
        let cp = vp.cam_pitch_deg.map(|v| format!("{v:.2}")).unwrap_or_default();
        text.push_str(&format!(
            "{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            vp.name.replace('\t', " "),
            vp.x,
            vp.y,
            vp.z,
            hdg,
            hr,
            vp.minute,
            wx,
            cy,
            cp
        ));
    }
    std::fs::write(&path, text).map_err(|e| e.to_string())
}

pub fn save_current_viewpoint(hour: Option<u32>, minute: u32, weather: Option<u32>) -> Result<Viewpoint, String> {
    let pose = current_pose().ok_or_else(|| "Player not in world yet".to_owned())?;
    let mut list = load_viewpoints();
    let name = format!("Spot {}", list.len() + 1);
    let vp = Viewpoint {
        name,
        x: pose.x,
        y: pose.y,
        z: pose.z,
        heading_deg: Some(pose.heading_deg),
        cam_yaw_deg: pose.cam_yaw_deg,
        cam_pitch_deg: pose.cam_pitch_deg,
        hour,
        minute,
        weather,
    };
    list.push(vp.clone());
    save_viewpoints(&list)?;
    eprintln!(
        "[xhost] world_control: saved '{}' at ({:.2}, {:.2}, {:.2}, hdg {:.1}, cam {:?}/{:?}) to {}",
        vp.name,
        vp.x,
        vp.y,
        vp.z,
        pose.heading_deg,
        pose.cam_yaw_deg,
        pose.cam_pitch_deg,
        viewpoints_path().display()
    );
    Ok(vp)
}

pub fn delete_viewpoint(index: usize) -> Result<String, String> {
    let mut list = load_viewpoints();
    if index >= list.len() {
        return Err("Viewpoint index out of range".to_owned());
    }
    let removed = list.remove(index);
    save_viewpoints(&list)?;
    eprintln!(
        "[xhost] world_control: deleted '{}' from {}",
        removed.name,
        viewpoints_path().display()
    );
    Ok(removed.name)
}
