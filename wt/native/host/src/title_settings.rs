//! Live title graphics settings (Render Distance, Grass Distance, Texture Distance),
//! ported from `CNF-larp`'s `larp-game/src/settings.rs` & `larp-hle/src/settings.rs`.
//!
//! Hooks two functions in `game_scarlett_master.exe` (verified byte-for-byte on disk):
//! - `frame_settings_mgr_apply` (`RVA 0x1D7_0C40`): captures the title's own defaults
//!   and applies any configured overrides (`XH_RENDER_DISTANCE`, `XH_GRASS_DISTANCE`,
//!   `XH_TEXTURE_DISTANCE`) on every settings-block apply.
//! - `frame_settings_mgr_needs_update` (`RVA 0x4F_6C90`): called once per frame on the
//!   title's job graph. When the user changes a distance slider live in the F10 HUD,
//!   copies the manager's current 0x6F8-byte block (`manager + 0x848`), writes the new
//!   `f32` field(s), and invokes the manager's own `frame_settings_mgr_set` (`vtable + 0x40`)
//!   so the title commits the change on the very same frame with zero race conditions.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

const BLOCK_SIZE: usize = 0x6F8;
const CURRENT_AT: usize = 0x848;
const PENDING_FLAG_AT: usize = 0x2488;
const RESTART_FLAG_AT: usize = 0x248B;
const SET_SLOT: usize = 0x40;

const APPLY_RVA: usize = 0x1D7_0C40;
const APPLY_PROLOGUE: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];

const NEEDS_UPDATE_RVA: usize = 0x4F_6C90;
// mov edx, [rcx+0x840]; mov al, 1; cmp edx, 1; je +0x29 (target = entry + 0x36)
const NEEDS_UPDATE_PROLOGUE: [u8; 13] = [
    0x8B, 0x91, 0x40, 0x08, 0x00, 0x00,
    0xB0, 0x01,
    0x83, 0xFA, 0x01,
    0x74, 0x29,
];
const NEEDS_UPDATE_JE_TARGET_OFFSET: usize = 13 + 0x29; // 0x36

/// Live `When::Now` `f32` distance fields in the title's 0x6F8 settings block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceField {
    /// `object_detail_distance` (`lod_scale`, offset `0x524`).
    Render = 0,
    /// `grass_lod` (offset `0x518`).
    Grass = 1,
    /// `texture_distance_all` (`tex_lod_scale_global`, offset `0x528`).
    Texture = 2,
}

impl DistanceField {
    const ALL: [DistanceField; 3] = [Self::Render, Self::Grass, Self::Texture];

    pub const fn offset(self) -> usize {
        match self {
            Self::Render => 0x524,
            Self::Grass => 0x518,
            Self::Texture => 0x528,
        }
    }

    pub const fn env_key(self) -> &'static str {
        match self {
            Self::Render => "XH_RENDER_DISTANCE",
            Self::Grass => "XH_GRASS_DISTANCE",
            Self::Texture => "XH_TEXTURE_DISTANCE",
        }
    }
}

/// Offered multipliers (`None` = title default).
pub const CHOICES: &[Option<f32>] = &[
    None,
    Some(0.25),
    Some(0.50),
    Some(0.75),
    Some(1.00),
    Some(1.50),
    Some(2.00),
    Some(4.00),
];

/// Live `When::Reset` `i32` quality fields in the title's 0x6F8 settings block
/// (0 = Low, 1 = Medium, 2 = High, 3 = Ultra). Applying via `SettingsManager::set`
/// triggers the title's own live renderer resource reset without relaunching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityField {
    SunShadows = 0,
    GlobalIllum = 1,
    LocalShadows = 2,
    Reflections = 3,
    Subsurface = 4,
    Volumetrics = 5,
}

impl QualityField {
    pub const ALL: [QualityField; 6] = [
        Self::SunShadows,
        Self::GlobalIllum,
        Self::LocalShadows,
        Self::Reflections,
        Self::Subsurface,
        Self::Volumetrics,
    ];

    pub const fn offset(self) -> usize {
        match self {
            Self::SunShadows => 0x4A0,
            Self::GlobalIllum => 0x4A8,
            Self::LocalShadows => 0x4B8,
            Self::Reflections => 0x4C4,
            Self::Subsurface => 0x4C8,
            Self::Volumetrics => 0x5E0,
        }
    }

    pub const fn env_key(self) -> &'static str {
        match self {
            Self::SunShadows => "XH_SUN_SHADOW_QUALITY",
            Self::GlobalIllum => "XH_GI_QUALITY",
            Self::LocalShadows => "XH_LOCAL_SHADOW_QUALITY",
            Self::Reflections => "XH_REFLECTION_QUALITY",
            Self::Subsurface => "XH_SSS_QUALITY",
            Self::Volumetrics => "XH_VOLUMETRIC_QUALITY",
        }
    }
}

pub const QUALITY_CHOICES: &[Option<i32>] = &[None, Some(0), Some(1), Some(2), Some(3)];

struct State {
    /// Current user choice (`None` = title's own default).
    selected: [Option<f32>; 3],
    /// Title's original default value captured on first `frame_settings_mgr_apply`.
    title_default: [Option<f32>; 3],
    /// Live quality overrides (`None` = title default, else 0..3).
    quality: [Option<i32>; 6],
    /// Title's original quality defaults captured on first `frame_settings_mgr_apply`.
    quality_default: [Option<i32>; 6],
    /// Whether `selected` was initialized from environment variables.
    env_loaded: bool,
}

impl State {
    const fn new() -> Self {
        Self {
            selected: [None; 3],
            title_default: [None; 3],
            quality: [None; 6],
            quality_default: [None; 6],
            env_loaded: false,
        }
    }

    fn ensure_env(&mut self) {
        if self.env_loaded {
            return;
        }
        self.env_loaded = true;
        for f in DistanceField::ALL {
            if let Ok(raw) = std::env::var(f.env_key()) {
                self.selected[f as usize] = parse_choice(&raw);
            }
        }
        for q in QualityField::ALL {
            if let Ok(raw) = std::env::var(q.env_key()) {
                self.quality[q as usize] = parse_quality(&raw);
            }
        }
    }
}

static STATE: Mutex<State> = Mutex::new(State::new());
static QUEUED: AtomicBool = AtomicBool::new(false);
static APPLY_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static NEEDS_UPDATE_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

fn parse_choice(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("default") || s.eq_ignore_ascii_case("auto") {
        return None;
    }
    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// Current selected multiplier for `field` (`None` = title default).
pub fn get(field: DistanceField) -> Option<f32> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    st.selected[field as usize]
}

/// Formatted label for the F10 HUD (`"Default"` or `"0.75x"`).
pub fn display(field: DistanceField) -> String {
    match get(field) {
        None => "Default".to_owned(),
        Some(v) => format!("{v:.2}x"),
    }
}

/// Config value for `config.json` (`""` for Default, else `"0.75"`).
pub fn config_value(field: DistanceField) -> String {
    match get(field) {
        None => String::new(),
        Some(v) => format!("{v:.2}"),
    }
}

/// Cycles `field` by `delta` (`-1` or `+1`) and queues a live update for the next frame.
pub fn step(field: DistanceField, delta: i32) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    let cur = st.selected[field as usize];
    let idx = CHOICES
        .iter()
        .position(|&c| match (c, cur) {
            (None, None) => true,
            (Some(a), Some(b)) => (a - b).abs() < 0.01,
            _ => false,
        })
        .unwrap_or(0) as i32;
    let next = (idx + delta).rem_euclid(CHOICES.len() as i32) as usize;
    st.selected[field as usize] = CHOICES[next];
    QUEUED.store(true, Ordering::Release);
}

pub fn set_distance(field: DistanceField, val: Option<f32>) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    st.selected[field as usize] = val;
    QUEUED.store(true, Ordering::Release);
}

pub fn set_quality(field: QualityField, val: Option<i32>) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    st.quality[field as usize] = val;
    QUEUED.store(true, Ordering::Release);
}

fn parse_quality(raw: &str) -> Option<i32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "auto" => None,
        "0" | "low" => Some(0),
        "1" | "med" | "medium" => Some(1),
        "2" | "high" => Some(2),
        "3" | "ultra" => Some(3),
        _ => None,
    }
}

pub fn get_quality(field: QualityField) -> Option<i32> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    st.quality[field as usize]
}

pub fn display_quality(field: QualityField) -> &'static str {
    match get_quality(field) {
        None => "Default",
        Some(0) => "Low",
        Some(1) => "Medium",
        Some(2) => "High",
        Some(3) => "Ultra",
        _ => "Custom",
    }
}

pub fn config_quality_value(field: QualityField) -> String {
    match get_quality(field) {
        None => String::new(),
        Some(v) => v.to_string(),
    }
}

pub fn step_quality(field: QualityField, delta: i32) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    let cur = st.quality[field as usize];
    let idx = QUALITY_CHOICES.iter().position(|&c| c == cur).unwrap_or(0) as i32;
    let next = (idx + delta).rem_euclid(QUALITY_CHOICES.len() as i32) as usize;
    st.quality[field as usize] = QUALITY_CHOICES[next];
    QUEUED.store(true, Ordering::Release);
}

/// Resets all live distance & quality overrides back to title defaults and queues a live update.
pub fn reset_all() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.ensure_env();
    if st.selected.iter().any(Option::is_some) || st.quality.iter().any(Option::is_some) {
        st.selected = [None; 3];
        st.quality = [None; 6];
        QUEUED.store(true, Ordering::Release);
    }
}

/// Encodes `mov r10, target; jmp r10` (13 bytes, clobbers only volatile `r10`, preserves `rax`/`EFLAGS`).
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

/// Encodes `mov rax, target; jmp rax` (12 bytes, clobbers only volatile `rax`, preserves `rcx/rdx/r8/r9`).
fn encode_jmp_rax(target: u64) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0] = 0x48;
    out[1] = 0xB8;
    out[2..10].copy_from_slice(&target.to_le_bytes());
    out[10] = 0xFF;
    out[11] = 0xE0;
    out
}

/// Builds the 25-byte trampoline for `frame_settings_mgr_apply`:
/// original 12-byte prologue + `mov r10, apply+12; jmp r10`.
fn build_apply_trampoline(apply_addr: u64) -> [u8; 25] {
    let mut out = [0u8; 25];
    out[..12].copy_from_slice(&APPLY_PROLOGUE);
    out[12..25].copy_from_slice(&encode_jmp_r10(apply_addr + 12));
    out
}

/// Builds the 39-byte trampoline for `frame_settings_mgr_needs_update`:
/// original 11-byte prefix (`mov edx, [rcx+0x840]; mov al, 1; cmp edx, 1`) +
/// `jne +13` (`0x75 0x0D`) + `jmp r10 (entry+0x36)` + `jmp r10 (entry+13)`.
fn build_needs_update_trampoline(needs_update_addr: u64) -> [u8; 39] {
    let mut out = [0u8; 39];
    out[..11].copy_from_slice(&NEEDS_UPDATE_PROLOGUE[..11]);
    out[11] = 0x75; // jne rel8
    out[12] = 13;   // skip the 13-byte `jmp_r10` taken branch
    out[13..26].copy_from_slice(&encode_jmp_r10(needs_update_addr + NEEDS_UPDATE_JE_TARGET_OFFSET as u64));
    out[26..39].copy_from_slice(&encode_jmp_r10(needs_update_addr + 13));
    out
}

/// Installs the live settings manager hooks into `game_scarlett_master.exe` before any guest code runs.
///
/// # Safety
/// `base..base + size` must be the mapped main title image before any title code executes.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::world_control::init(base, size);
    if APPLY_RVA + APPLY_PROLOGUE.len() > size || NEEDS_UPDATE_RVA + NEEDS_UPDATE_PROLOGUE.len() > size {
        return;
    }
    let apply_addr = base + APPLY_RVA;
    let needs_addr = base + NEEDS_UPDATE_RVA;
    // SAFETY: verified within mapped image bounds.
    let apply_bytes = unsafe { std::slice::from_raw_parts(apply_addr as *const u8, APPLY_PROLOGUE.len()) };
    let needs_bytes = unsafe { std::slice::from_raw_parts(needs_addr as *const u8, NEEDS_UPDATE_PROLOGUE.len()) };
    if apply_bytes != APPLY_PROLOGUE || needs_bytes != NEEDS_UPDATE_PROLOGUE {
        eprintln!("[xhost] title_settings: prologue mismatch; live render distance hooks skipped");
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
        eprintln!("[xhost] title_settings: mmap failed for trampolines");
        return;
    }

    let apply_tramp = build_apply_trampoline(apply_addr as u64);
    let needs_tramp = build_needs_update_trampoline(needs_addr as u64);
    let apply_tramp_addr = tramp_mem as usize;
    let needs_tramp_addr = tramp_mem as usize + 64;
    unsafe {
        std::ptr::copy_nonoverlapping(apply_tramp.as_ptr(), apply_tramp_addr as *mut u8, apply_tramp.len());
        std::ptr::copy_nonoverlapping(needs_tramp.as_ptr(), needs_tramp_addr as *mut u8, needs_tramp.len());
        // On ARM64 FEXCore translates guest x86-64 code from readable memory.
        libc::mprotect(tramp_mem, page_size, libc::PROT_READ);
    }
    APPLY_TRAMPOLINE.store(apply_tramp_addr, Ordering::Release);
    NEEDS_UPDATE_TRAMPOLINE.store(needs_tramp_addr, Ordering::Release);

    let apply_stub = crate::guest::stub_unique(apply_marshal);
    let needs_stub = crate::guest::stub_unique(needs_update_marshal);
    let apply_patch = encode_jmp_rax(apply_stub as u64);
    let needs_patch = encode_jmp_r10(needs_stub as u64);

    let patch_site = |addr: usize, bytes: &[u8]| -> bool {
        let page = addr & !(page_size - 1);
        let span = ((addr + bytes.len() + page_size - 1) & !(page_size - 1)) - page;
        unsafe {
            if libc::mprotect(page as *mut libc::c_void, span, libc::PROT_READ | libc::PROT_WRITE) != 0 {
                return false;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len());
            libc::mprotect(page as *mut libc::c_void, span, libc::PROT_READ);
            true
        }
    };

    if patch_site(apply_addr, &apply_patch) && patch_site(needs_addr, &needs_patch) {
        eprintln!(
            "[xhost] title_settings: hooked SettingsManager (apply={apply_addr:#x}, needs_update={needs_addr:#x}) for live Render/Grass/Texture Distance"
        );
    }
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn install(_base: usize, _size: usize) {}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn apply_marshal(frame: &mut crate::guest::Frame) {
    let manager = unsafe { frame.int(0) };
    let block = unsafe { frame.int(1) } as *mut u8;
    let flag = unsafe { frame.int(2) };
    if !block.is_null() {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.ensure_env();
        for f in DistanceField::ALL {
            let idx = f as usize;
            let ptr = unsafe { block.add(f.offset()).cast::<f32>() };
            let cur = unsafe { ptr.read_unaligned() };
            if st.title_default[idx].is_none() {
                st.title_default[idx] = Some(cur);
            }
            if let Some(val) = st.selected[idx] {
                unsafe { ptr.write_unaligned(val) };
            }
        }
        for q in QualityField::ALL {
            let idx = q as usize;
            let ptr = unsafe { block.add(q.offset()).cast::<i32>() };
            let cur = unsafe { ptr.read_unaligned() };
            if st.quality_default[idx].is_none() {
                st.quality_default[idx] = Some(cur);
            }
            if let Some(val) = st.quality[idx] {
                unsafe { ptr.write_unaligned(val) };
            }
        }
    }
    let tramp = APPLY_TRAMPOLINE.load(Ordering::Acquire);
    let ret = unsafe { crate::guest::call(tramp, &[manager, block as u64, flag]) };
    frame.set_rax(ret);
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn needs_update_marshal(frame: &mut crate::guest::Frame) {
    let manager = unsafe { frame.int(0) } as usize;
    if QUEUED.load(Ordering::Acquire) && manager != 0 {
        let busy = unsafe {
            ((manager + PENDING_FLAG_AT) as *const u8).read() != 0
                || ((manager + RESTART_FLAG_AT) as *const u8).read() != 0
        };
        if !busy {
            let mut copy = [0u128; BLOCK_SIZE.div_ceil(16)];
            let block = copy.as_mut_ptr().cast::<u8>();
            unsafe {
                std::ptr::copy_nonoverlapping((manager + CURRENT_AT) as *const u8, block, BLOCK_SIZE);
            }
            let mut changed_any = false;
            {
                let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
                st.ensure_env();
                for f in DistanceField::ALL {
                    let idx = f as usize;
                    if let Some(val) = st.selected[idx].or(st.title_default[idx]) {
                        let ptr = unsafe { block.add(f.offset()).cast::<f32>() };
                        if (unsafe { ptr.read_unaligned() } - val).abs() > 1e-6 {
                            unsafe { ptr.write_unaligned(val) };
                            changed_any = true;
                        }
                    }
                }
                for q in QualityField::ALL {
                    let idx = q as usize;
                    if let Some(val) = st.quality[idx].or(st.quality_default[idx]) {
                        let ptr = unsafe { block.add(q.offset()).cast::<i32>() };
                        if unsafe { ptr.read_unaligned() } != val {
                            unsafe { ptr.write_unaligned(val) };
                            changed_any = true;
                        }
                    }
                }
            }
            QUEUED.store(false, Ordering::Release);
            if changed_any {
                let vtable = unsafe { *(manager as *const usize) };
                if vtable != 0 {
                    let set_fn = unsafe { *((vtable + SET_SLOT) as *const usize) };
                    if set_fn != 0 {
                        let _ = unsafe { crate::guest::call(set_fn, &[manager as u64, block as u64]) };
                    }
                }
            }
        }
    }
    unsafe { crate::world_control::tick_on_game_thread() };
    let tramp = NEEDS_UPDATE_TRAMPOLINE.load(Ordering::Acquire);
    let ret = unsafe { crate::guest::call(tramp, &[manager as u64]) };
    frame.set_rax(ret);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trampoline_and_patch_encodings_are_exact() {
        let apply_addr = 0x1_41D7_0C40u64;
        let apply_t = build_apply_trampoline(apply_addr);
        assert_eq!(&apply_t[..12], &APPLY_PROLOGUE);
        assert_eq!(&apply_t[12..14], &[0x49, 0xBA]);
        assert_eq!(u64::from_le_bytes(apply_t[14..22].try_into().unwrap()), apply_addr + 12);
        assert_eq!(&apply_t[22..25], &[0x41, 0xFF, 0xE2]);

        let needs_addr = 0x1_404F_6C90u64;
        let needs_t = build_needs_update_trampoline(needs_addr);
        assert_eq!(&needs_t[..11], &NEEDS_UPDATE_PROLOGUE[..11]);
        assert_eq!(&needs_t[11..13], &[0x75, 13]);
        assert_eq!(u64::from_le_bytes(needs_t[15..23].try_into().unwrap()), needs_addr + 0x36);
        assert_eq!(u64::from_le_bytes(needs_t[28..36].try_into().unwrap()), needs_addr + 13);

        let jmp = encode_jmp_rax(0x7000_1234_5678);
        assert_eq!(jmp.len(), 12);
        assert_eq!(&jmp[0..2], &[0x48, 0xB8]);
        assert_eq!(&jmp[10..12], &[0xFF, 0xE0]);
    }

    #[test]
    fn choice_parsing_and_stepping() {
        assert_eq!(parse_choice(""), None);
        assert_eq!(parse_choice("default"), None);
        assert_eq!(parse_choice("0.75"), Some(0.75));
        assert_eq!(parse_choice("-1"), None);

        reset_all();
        assert_eq!(get(DistanceField::Render), None);
        step(DistanceField::Render, 1);
        assert_eq!(get(DistanceField::Render), Some(0.25));
        step(DistanceField::Render, -1);
        assert_eq!(get(DistanceField::Render), None);
        step(DistanceField::Render, -1);
        assert_eq!(get(DistanceField::Render), Some(4.0));
        reset_all();
        assert_eq!(get(DistanceField::Render), None);
    }
}
