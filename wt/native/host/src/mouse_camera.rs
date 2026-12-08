//! Direct 1:1 mouse camera (`XH_MOUSE_CAMERA=direct`, default on when mouse look is active),
//! ported from `CNF-larp`'s `crates/larp-hle/src/mousehook.rs` (originally Darner, GPL-3.0).
//!
//! Hooks `look_pull` (`RVA 0x00e4_e3d0`, verified byte-for-byte on disk in
//! `game_scarlett_master.exe`), the consumer that fills `LookInputBlock` `(dHeading, dPitch)`
//! radian deltas for the title's look cameras. When `look_pull` returns, raw macOS mouse
//! motion since the last call, scaled by `XH_MOUSE_CAMERA_SENS` (default `0.0015` rad/pt)
//! and the title's own zoom scale (`[block + 0x30]`, `[block + 0x34]`), is added directly to
//! `[block + 0x00]` (heading) and `[block + 0x04]` (pitch): zero stick deadzone, zero
//! smoothing, zero acceleration.
//!
//! While the weapon/radio wheel (`hud_quick_select`) is open, or while the title has not
//! polled the camera recently (menus, world map), mouse motion automatically falls back to
//! the emulated right stick. Set `XH_MOUSE_CAMERA=stick` (or `0`/`off`) to disable.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

const LOOK_PULL_RVA: usize = 0x00e4_e3d0;
// push r15; push r14; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x58 (exact 12-byte boundary)
const LOOK_PULL_PROLOGUE: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58,
];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c;
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2;
const HUD_SHOP_MENU: u32 = 0x4ce0_2008;

/// Radians per mouse point at sensitivity 1.0 (matches Darner/CNF-larp).
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// Camera counts as live while the title polled it within the last 100 ms.
const LIVE_US: u64 = 100_000;
/// A second look camera polling within 1.5 ms receives the same frame's motion.
const BLEND_US: u64 = 1_500;

static BASE: AtomicUsize = AtomicUsize::new(0);
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
static MOTION: Mutex<(f64, f64)> = Mutex::new((0.0, 0.0));
static BLEND_LATCH: Mutex<(usize, u64, f64, f64)> = Mutex::new((0, 0, 0.0, 0.0));
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn parse_direct_camera(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no" | "stick" | "emulated"),
    }
}

static WANTED: LazyLock<bool> =
    LazyLock::new(|| parse_direct_camera(std::env::var("XH_MOUSE_CAMERA").ok().as_deref()));

static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    let base = std::env::var("XH_MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS);
    let mult = std::env::var("XH_MOUSE_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.05..=10.0).contains(v))
        .unwrap_or(1.0);
    base * mult
});

static INVERT_Y: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("XH_MOUSE_INVERT_Y")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "on" | "true"))
});

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Raw mouse motion in points from macOS `NSEvent` while the pointer is captured.
pub fn add_motion(dx: f64, dy: f64) {
    if BASE.load(Ordering::Relaxed) != 0
        && let Ok(mut m) = MOTION.lock()
    {
        m.0 += dx;
        m.1 += dy;
    }
}

/// Drops buffered mouse motion (when pointer capture is released or radial wheel opens).
pub fn clear_motion() {
    if let Ok(mut m) = MOTION.lock() {
        *m = (0.0, 0.0);
    }
}

/// Whether the direct 1:1 mouse camera is currently driving the camera (so `gameinput`
/// should suppress emulated right-stick mouse deltas).
pub fn camera_live() -> bool {
    if BASE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    last != 0 && now_us().saturating_sub(last) < LIVE_US && !is_radial_wheel_active()
}

fn take_motion(block: usize) -> (f64, f64) {
    let now = now_us();
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner());
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
        return (last_dx, last_dy);
    }
    let (dx, dy) = MOTION
        .lock()
        .map(|mut m| std::mem::take(&mut *m))
        .unwrap_or_default();
    let (dx, dy) = if last == 0 || now.saturating_sub(last) >= LIVE_US {
        (0.0, 0.0)
    } else {
        (dx, dy)
    };
    *latch = (block, now, dx, dy);
    (dx, dy)
}

unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => unsafe {
                let comp = ((entry + 8) as *const u64).read_unaligned();
                if !ptr_ok(comp) {
                    return false;
                }
                let vtbl = (comp as *const u64).read_unaligned();
                if !ptr_ok(vtbl)
                    || ((vtbl + 0x28) as *const u64).read_unaligned()
                        != (base + HUD_STD_STATE_VFN) as u64
                {
                    return false;
                }
                if ((comp + 0x3a) as *const u8).read() != 2
                    || ((comp + 0x38) as *const u16).read_unaligned() != 0
                {
                    return false;
                }
                let vis = ((comp + 0x34) as *const u32).read_unaligned();
                return (vis & 2) != 0 || (vis & 1) == 0;
            },
        }
    }
    false
}

unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Whether the title is showing its weapon/radio wheel (`hud_quick_select`) without pause/shop.
pub fn is_radial_wheel_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return false;
        }
        if let Some((entries, count)) = hud_table(base) {
            if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
            {
                return false;
            }
            return hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
        }
    }
    false
}

fn encode_jmp_r10(target: u64) -> [u8; 13] {
    let mut out = [0u8; 13];
    out[0] = 0x49;
    out[1] = 0xBA;
    out[2..10].copy_from_slice(&target.to_le_bytes());
    out[10] = 0x41;
    out[11] = 0xFF;
    out[12] = 0xE2;
    out
}

fn encode_jmp_rax(target: u64) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0] = 0x48;
    out[1] = 0xB8;
    out[2..10].copy_from_slice(&target.to_le_bytes());
    out[10] = 0xFF;
    out[11] = 0xE0;
    out
}

fn build_trampoline(look_pull_addr: u64) -> [u8; 25] {
    let mut out = [0u8; 25];
    out[..12].copy_from_slice(&LOOK_PULL_PROLOGUE);
    out[12..25].copy_from_slice(&encode_jmp_r10(look_pull_addr + 12));
    out
}

/// Installs the direct 1:1 mouse camera hook into `game_scarlett_master.exe` before guest code runs.
///
/// # Safety
/// `base..base + size` must be the mapped main title image before any guest code executes.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) {
    static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    if LOOK_PULL_RVA + LOOK_PULL_PROLOGUE.len() > size {
        return;
    }
    let addr = base + LOOK_PULL_RVA;
    let found = unsafe { std::slice::from_raw_parts(addr as *const u8, LOOK_PULL_PROLOGUE.len()) };
    if found != LOOK_PULL_PROLOGUE {
        eprintln!("[xhost] mouse_camera: look_pull prologue mismatch; keeping stick mouse");
        return;
    }

    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE).max(0x1000) as usize };
    let tramp_mem = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if tramp_mem == libc::MAP_FAILED {
        eprintln!("[xhost] mouse_camera: mmap failed for trampoline");
        return;
    }

    let tramp = build_trampoline(addr as u64);
    let tramp_addr = tramp_mem as usize;
    unsafe {
        std::ptr::copy_nonoverlapping(tramp.as_ptr(), tramp_addr as *mut u8, tramp.len());
        libc::mprotect(tramp_mem, page_size, libc::PROT_READ);
    }
    TRAMPOLINE.store(tramp_addr, Ordering::Release);

    let stub = crate::guest::stub_unique(look_pull_marshal);
    let patch = encode_jmp_rax(stub as u64);
    let page = addr & !(page_size - 1);
    let span = ((addr + patch.len() + page_size - 1) & !(page_size - 1)) - page;
    let ok = unsafe {
        if libc::mprotect(page as *mut libc::c_void, span, libc::PROT_READ | libc::PROT_WRITE) != 0
        {
            false
        } else {
            std::ptr::copy_nonoverlapping(patch.as_ptr(), addr as *mut u8, patch.len());
            libc::mprotect(page as *mut libc::c_void, span, libc::PROT_READ);
            true
        }
    };
    if ok {
        BASE.store(base, Ordering::Release);
        eprintln!(
            "[xhost] mouse_camera: direct 1:1 camera hook installed (look_pull={addr:#x}, XH_MOUSE_CAMERA=direct)"
        );
    }
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn install(_base: usize, _size: usize) {}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn look_pull_marshal(frame: &mut crate::guest::Frame) {
    let block = unsafe { frame.int(0) };
    let arg1 = unsafe { frame.int(1) };
    let tramp = TRAMPOLINE.load(Ordering::Acquire);
    let ret = unsafe { crate::guest::call(tramp, &[block, arg1]) };
    frame.set_rax(ret);

    if !ptr_ok(block) {
        return;
    }
    let base = BASE.load(Ordering::Relaxed);
    // Programmatic camera angle restoration from `world_control` (F8 teleport / XH_TELEPORT):
    // runs even when the pointer is not captured or F8 HUD is open.
    if let Some((dh, dp)) = crate::world_control::take_camera_steer(base) {
        unsafe {
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            heading_ptr.write_unaligned(dh);
            pitch_ptr.write_unaligned(dp);
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8).add(0x8c).cast::<f32>().write_unaligned(1.0);
            (block as *mut u8).add(0x90).cast::<u32>().write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
        clear_motion();
        return;
    }
    if !*WANTED {
        return;
    }
    if !crate::services::sys_misc::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        return;
    }
    if is_radial_wheel_active() {
        clear_motion();
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    if dx == 0.0 && dy == 0.0 {
        return;
    }
    let sens = *CAMERA_SENS;
    let invert_y = *INVERT_Y;
    unsafe {
        let zoom_x = (block as *const u8).add(0x30).cast::<f32>().read_unaligned();
        let zoom_y = (block as *const u8).add(0x34).cast::<f32>().read_unaligned();
        let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) {
            zoom_x
        } else {
            1.0
        };
        let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) {
            zoom_y
        } else {
            1.0
        };
        let dh = -(dx as f32) * sens * sx;
        let dp = if invert_y { dy as f32 } else { -(dy as f32) } * sens * sy;
        let heading_ptr = (block as *mut u8).cast::<f32>();
        let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
        let cur_h = heading_ptr.read_unaligned();
        let cur_p = pitch_ptr.read_unaligned();
        heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
        pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
        let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
        (block as *mut u8)
            .add(0x8c)
            .cast::<f32>()
            .write_unaligned(1.0);
        (block as *mut u8)
            .add(0x90)
            .cast::<u32>()
            .write_unaligned(now_ms);
        (block as *mut u8).add(0x94).write(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_camera_env_parsing() {
        assert!(parse_direct_camera(None));
        assert!(parse_direct_camera(Some("")));
        assert!(parse_direct_camera(Some("direct")));
        assert!(parse_direct_camera(Some("1")));
        assert!(!parse_direct_camera(Some("0")));
        assert!(!parse_direct_camera(Some("off")));
        assert!(!parse_direct_camera(Some("stick")));
    }

    #[test]
    fn look_pull_trampoline_encoding_is_exact() {
        let addr = 0x1_40E4_E3D0u64;
        let t = build_trampoline(addr);
        assert_eq!(&t[..12], &LOOK_PULL_PROLOGUE);
        assert_eq!(&t[12..14], &[0x49, 0xBA]);
        assert_eq!(
            u64::from_le_bytes(t[14..22].try_into().unwrap()),
            addr + 12
        );
        assert_eq!(&t[22..25], &[0x41, 0xFF, 0xE2]);
    }
}
