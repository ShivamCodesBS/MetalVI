//! Textures compute programs write that the title's own code then reads on
//! the CPU: the Metal port of `crate::texback` (the D3D12 backend's, which is
//! compiled for Windows only).
//!
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the private Metal texture. The title's water is the case found: its
//! wave passes (`OceanWaveSim`) write five keyframes per cascade into
//! textures, and its CPU water query (`sub_1400B47E0` by way of
//! `sub_144F414D0`, decoded 2026-12-05) samples those texels straight from
//! title memory (`sub_144FD2940`); a sample that is not finite makes the
//! query answer "no water" (-1e8), and whatever stood in memory nothing had
//! written decided that: the player fell through every water surface.
//!
//! `XH_GPU_TEXTURE_BACK` (unset or `0`: off):
//! - `1`: the four kinds the D3D12 backend's trace found
//!   (`256x256f41,256x256f16,64x64f16,128x128f36`);
//! - `small`: every single-level 2D colour texture up to 512x512 that a
//!   compute program is bound to write (as the console: all of them are in
//!   title memory there);
//! - a list `<width>x<height>f<format>,...`.
//!
//! A texture of a wanted kind bound for writing is noted ([`note`]); the run
//! copies the noted ones into shared buffers of ours after what it encoded
//! ([`record`], from `Run::flush`), and once its command buffers completed
//! the texels are tiled into the texture's title memory in the console's
//! layout ([`land`]), as the console's GPU would have left them.
//!
//! `XH_GPU_TEXTURE_BACK_XOR=1` (unset or `0`: off): textures the title also
//! allows as render targets lie in an XOR tiling mode (`SW_64KB_R_X`) on the
//! console; with the switch they are tiled back too, by the layout
//! library's tables for the console model's pipe configuration
//! (`Layout::with_xor`). Without it they are refused, as before: one of the
//! 256x256 R32_FLOAT water maps was, in every run (CHAT.md 270, open item 2).
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too. The copy shows what the run's last write left;
//! a title read in between sees the frame before, as it would before the
//! console's GPU has run (the title itself waits two frames before it reads a
//! keyframe: `sub_14084A8C0`).
//! shortcut: textures bound for writing while one run encodes are copied by
//! the next run that flushes (one list of them for the process): the title's
//! lists are encoded by one thread at a time.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlitOption, MTLBuffer, MTLDevice, MTLOrigin, MTLResourceOptions,
    MTLSize, MTLTextureType,
};

use super::Host;
use super::format::{self, Class};
use super::textures::HostTexture;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

enum Kinds {
    Off,
    /// Every single-level 2D colour texture up to this many texels a side.
    Small(u32),
    /// (width, height, the title's format number).
    List(Vec<(u32, u32, u32)>),
}

fn kinds() -> &'static Kinds {
    static KINDS: OnceLock<Kinds> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let spec = std::env::var("XH_GPU_TEXTURE_BACK").unwrap_or_default();
        let spec = spec.trim();
        let kinds = match spec {
            "" | "0" | "off" => Kinds::Off,
            "small" => Kinds::Small(512),
            _ => {
                let list: Vec<(u32, u32, u32)> = if spec == "1" { DEFAULT } else { spec }
                    .split(',')
                    .filter_map(|k| {
                        let (size, format) = k.trim().split_once('f')?;
                        let (w, h) = size.split_once('x')?;
                        Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
                    })
                    .collect();
                if list.is_empty() { Kinds::Off } else { Kinds::List(list) }
            }
        };
        match &kinds {
            Kinds::Off => {}
            Kinds::Small(side) => tracing::info!(side, "XH_GPU_TEXTURE_BACK=small: every single-level 2D colour texture up to this size that a compute program writes is copied back into title memory"),
            Kinds::List(list) => tracing::info!(?list, "XH_GPU_TEXTURE_BACK: textures of these kinds that compute programs write are copied back into title memory"),
        }
        kinds
    })
}

pub(crate) fn on() -> bool {
    !matches!(kinds(), Kinds::Off)
}

/// Textures bound for writing since the last [`record`], once each.
static PENDING: Mutex<Vec<Arc<HostTexture>>> = Mutex::new(Vec::new());
/// Read-back buffers not in use, by length.
static POOL: Mutex<Vec<(usize, Pooled)>> = Mutex::new(Vec::new());

/// A shared Metal buffer nothing else holds.
struct Pooled(Buffer);
// SAFETY: Metal buffers may be used from any thread; this one is in the pool
// or in one `Back`, never both.
unsafe impl Send for Pooled {}

static NOTED: AtomicU64 = AtomicU64::new(0);
static LANDED: AtomicU64 = AtomicU64::new(0);
/// Of `LANDED`, those tiled in an XOR mode (`XH_GPU_TEXTURE_BACK_XOR`).
static LANDED_XOR: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNWRITABLE: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn wanted(t: &HostTexture) -> bool {
    if t.kind != MTLTextureType::Type2D || t.samples > 1 || t.slices != 1 || t.depth != 1 {
        return false;
    }
    match kinds() {
        Kinds::Off => false,
        Kinds::Small(side) => {
            t.mips == 1 && t.width <= *side && t.height <= *side && t.format.class == Class::Color
        }
        Kinds::List(list) => list.contains(&(t.width, t.height, t.dxgi)),
    }
}

/// A compute program is bound to write `texture` (`super::heaps`, where the
/// entry is marked written by the host).
pub(crate) fn note(texture: &Arc<HostTexture>) {
    if !on() || !wanted(texture) {
        return;
    }
    let mut pending = lock(&PENDING);
    if pending.iter().any(|t| Arc::ptr_eq(t, texture)) {
        return;
    }
    pending.push(texture.clone());
    NOTED.fetch_add(1, Relaxed);
}

/// Whether [`record`] has anything to copy.
pub(crate) fn pending() -> bool {
    on() && !lock(&PENDING).is_empty()
}

struct Level {
    offset: usize,
    row: usize,
    image: usize,
}

/// One texture's texels on their way into title memory.
pub(crate) struct Back {
    texture: Arc<HostTexture>,
    buffer: Buffer,
    len: usize,
    levels: Vec<Level>,
    layout: victory_formats::texture::Layout,
    at: usize,
}

fn buffer(host: &Host, len: usize) -> Option<Buffer> {
    {
        let mut pool = lock(&POOL);
        if let Some(i) = pool.iter().position(|(l, _)| *l == len) {
            return Some(pool.swap_remove(i).1.0);
        }
    }
    host.device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
}

/// The pipe configuration XOR tiling modes are addressed with
/// (`XH_GPU_TEXTURE_BACK_XOR=1`), none when off.
fn xor() -> Option<victory_formats::texture::PipeConfig> {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_TEXTURE_BACK_XOR").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
        if on {
            let console = crate::console::current();
            tracing::warn!(console = console.name(), pipes = ?console.texture_pipes(), "XH_GPU_TEXTURE_BACK_XOR=1: textures in the console's XOR tiling modes are copied back too, addressed for this console's pipe configuration");
        }
        on
    });
    on.then(|| crate::console::current().texture_pipes())
}

/// Why a noted texture is not copied back (said once per kind and reason,
/// with what the title said of the first such texture).
fn refuse(t: &HostTexture, why: &'static str) {
    REFUSED.fetch_add(1, Relaxed);
    static SAID: Mutex<Vec<(u32, u32, u32, &'static str)>> = Mutex::new(Vec::new());
    let mut said = lock(&SAID);
    let key = (t.width, t.height, t.dxgi, why);
    if said.len() < 64 && !said.contains(&key) {
        said.push(key);
        tracing::warn!(width = t.width, height = t.height, format = format::name(t.dxgi), mips = t.mips, why, title = %t.title_facts(), "XH_GPU_TEXTURE_BACK: a texture a compute program writes is NOT copied back into title memory (first of its kind)");
    }
}

/// Encodes the copies of the textures noted since the last call into `blit`
/// (after everything that writes them in this command buffer).
pub(crate) fn record(host: &Host, blit: &ProtocolObject<dyn MTLBlitCommandEncoder>) -> Vec<Back> {
    let noted = std::mem::take(&mut *lock(&PENDING));
    let mut backs = Vec::with_capacity(noted.len());
    for texture in noted {
        if texture.gone() || texture.is_evicted() {
            continue;
        }
        let (layout, at) = match texture.title_plane(xor()) {
            Ok(plane) => plane,
            Err(why) => {
                refuse(&texture, why);
                continue;
            }
        };
        if !texture.format.exact || texture.format.class != Class::Color {
            refuse(&texture, "stored differently on the host");
            continue;
        }
        let element = layout.desc.element_bytes as usize;
        if format::texel_bytes(texture.format.metal) != Some(element as u64) {
            refuse(&texture, "its elements are of another size on the host");
            continue;
        }
        let mut levels = Vec::with_capacity(texture.mips as usize);
        let mut len = 0usize;
        for level in 0..texture.mips {
            let Some(mip) = layout.mips.get(level as usize) else {
                break;
            };
            let row = mip.width as usize * element;
            let image = row * mip.height as usize;
            levels.push(Level {
                offset: len,
                row,
                image,
            });
            len += image.next_multiple_of(16);
        }
        if levels.len() != texture.mips as usize || len == 0 {
            refuse(&texture, "the console layout has fewer levels");
            continue;
        }
        let Some(buffer) = buffer(host, len) else {
            refuse(&texture, "Metal made no buffer");
            continue;
        };
        let made = texture.texture();
        for (level, l) in levels.iter().enumerate() {
            let (w, h, _) = texture.level_size(level as u32);
            if w as usize * element > l.row {
                continue;
            }
            // SAFETY: a whole level of a live texture into a buffer that
            // holds `image` bytes for it at `offset`.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                    made,
                    0,
                    level,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: w as usize, height: h as usize, depth: 1 },
                    &buffer,
                    l.offset,
                    l.row,
                    l.image,
                    MTLBlitOption::None,
                );
            }
        }
        backs.push(Back {
            texture,
            buffer,
            len,
            levels,
            layout,
            at,
        });
    }
    backs
}

/// 32-bit floats of `bytes` that are not finite, for formats made of them.
fn not_finite(dxgi: u32, bytes: &[u8]) -> Option<usize> {
    // R32G32B32A32_FLOAT, R32G32B32_FLOAT, R32G32_FLOAT, R32_FLOAT.
    matches!(dxgi, 2 | 6 | 16 | 41).then(|| {
        bytes
            .chunks_exact(4)
            .filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x7fff_ffff >= 0x7f80_0000)
            .count()
    })
}

/// The command buffers the copies were encoded into have completed: the
/// texels are tiled into the textures' title memory.
pub(crate) fn land(backs: Vec<Back>) {
    for back in backs {
        land_one(&back);
        let Back { buffer, len, .. } = back;
        let mut pool = lock(&POOL);
        if pool.len() < 64 {
            pool.push((len, Pooled(buffer)));
        }
    }
}

fn land_one(back: &Back) {
    let t = &back.texture;
    if t.gone() {
        return;
    }
    let Ok(size) = usize::try_from(back.layout.size) else {
        return;
    };
    let mut tiled = vec![0u8; size];
    // Keep title bytes the levels do not cover.
    if !crate::null::read_into(back.at as *const u8, &mut tiled) {
        unwritable(back, "its title memory is not readable");
        return;
    }
    let before = not_finite(t.dxgi, &tiled);
    let was_zero = tiled.iter().all(|&b| b == 0);
    // SAFETY: a shared buffer of `len` bytes the GPU is done with.
    let linear = unsafe {
        std::slice::from_raw_parts(back.buffer.contents().as_ptr().cast::<u8>(), back.len)
    };
    for (level, l) in back.levels.iter().enumerate() {
        let part = &linear[l.offset..l.offset + l.image];
        if let Err(e) = back
            .layout
            .tile(&mut tiled, level as u32, 0, part, l.row, l.image)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    ?e,
                    level,
                    width = t.width,
                    height = t.height,
                    format = format::name(t.dxgi),
                    "XH_GPU_TEXTURE_BACK: a texture copied back could not be tiled"
                )
            });
            return;
        }
    }
    if !crate::null::write_from(back.at as *mut u8, &tiled) {
        unwritable(back, "its title memory is not writable");
        return;
    }
    let landed = LANDED.fetch_add(1, Relaxed) + 1;
    let swizzle = back.layout.desc.swizzle;
    if swizzle.xor() {
        LANDED_XOR.fetch_add(1, Relaxed);
    }
    // The first of each kind and tiling mode, with what stood in title
    // memory before.
    static SAID: Mutex<Vec<(u32, u32, u32, u32)>> = Mutex::new(Vec::new());
    let first = {
        let mut said = lock(&SAID);
        let key = (t.width, t.height, t.dxgi, swizzle.0);
        let first = said.len() < 64 && !said.contains(&key);
        if first {
            said.push(key);
        }
        first
    };
    if first {
        tracing::info!(
            width = t.width,
            height = t.height,
            format = format::name(t.dxgi),
            dxgi = t.dxgi,
            mips = t.mips,
            swizzle = swizzle.0,
            at = format_args!("{:#x}", back.at),
            bytes = size,
            title_memory_was_all_zero = was_zero,
            not_finite_floats_before = ?before,
            not_finite_floats_now = ?not_finite(t.dxgi, &tiled),
            now_all_zero = tiled.iter().all(|&b| b == 0),
            "XH_GPU_TEXTURE_BACK: a compute-written texture landed in title memory (first of its kind)"
        );
    }
    if landed.is_power_of_two() || landed.is_multiple_of(4096) {
        tracing::info!(
            landed,
            noted = NOTED.load(Relaxed),
            of_which_in_xor_modes = LANDED_XOR.load(Relaxed),
            refused = REFUSED.load(Relaxed),
            unwritable = UNWRITABLE.load(Relaxed),
            "XH_GPU_TEXTURE_BACK: textures landed in title memory so far"
        );
    }
    waves::report(back.at, t.dxgi);
}

fn unwritable(back: &Back, why: &'static str) {
    let n = UNWRITABLE.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let t = &back.texture;
        tracing::warn!(
            n,
            why,
            at = format_args!("{:#x}", back.at),
            width = t.width,
            height = t.height,
            format = format::name(t.dxgi),
            "XH_GPU_TEXTURE_BACK: a texture could not be copied back"
        );
    }
}

/// The collector of the water finding: whether a texture landed is one the
/// title's CPU wave sampler reads. The title keeps, per cascade (3), five
/// keyframe entries of 48 bytes at `water + 4461520 + 240 * cascade`
/// (`sub_144F41CF0`); an entry's third quadword points at a holder whose
/// second quadword is the texture object, whose memory is at its +24
/// (`sub_144F41850`). The addresses are this build's, at its preferred base
/// (as `super::heaplayout`'s); read through the kernel, so another build's
/// memory gives no match, not a fault.
mod waves {
    use super::*;

    const WATER: usize = 0x1_4A4D_C080;
    const ENTRIES: usize = WATER + 4_461_520;
    /// The update thread's keyframe pair (`qword_14A922970`; -1: none yet).
    const UPDATE_PAIR: usize = 0x1_4A92_2970;
    /// The title's pool: a view the GPU is given and the CPU's view of the
    /// same pages (`sub_144FD2940`).
    const CPU_VIEW: usize = 0x1_49E1_DAC0;
    const POOL_SIZE: usize = 0x1_49E1_DAC8;
    const GPU_VIEW: usize = 0x1_49E1_DAD0;

    fn quad(at: usize) -> Option<usize> {
        let mut b = [0u8; 8];
        (at != 0 && crate::null::read_into(at as *const u8, &mut b))
            .then(|| u64::from_le_bytes(b) as usize)
    }

    /// The memory of the texture of keyframe `k` of `cascade`, and its size.
    fn keyframe(cascade: usize, k: usize) -> Option<(usize, u16, u16)> {
        let entry = ENTRIES + 240 * cascade + 48 * k;
        let texture = quad(quad(entry + 16)? + 8)?;
        let memory = quad(texture + 24)?;
        let mut d = [0u8; 4];
        crate::null::read_into((texture + 56) as *const u8, &mut d).then_some(())?;
        Some((
            memory,
            u16::from_le_bytes([d[0], d[1]]),
            u16::from_le_bytes([d[2], d[3]]),
        ))
    }

    pub(super) fn report(at: usize, dxgi: u32) {
        static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        static ASKED: AtomicU64 = AtomicU64::new(0);
        // (The entries are filled when the world is up: asked again now and then.)
        let asked = ASKED.fetch_add(1, Relaxed);
        if lock(&SAID).contains(&at) || (asked > 4096 && !asked.is_multiple_of(64)) {
            return;
        }
        for cascade in 0..3 {
            for k in 0..5 {
                let Some((memory, w, h)) = keyframe(cascade, k) else {
                    continue;
                };
                if memory != at {
                    continue;
                }
                let mut said = lock(&SAID);
                if said.contains(&at) {
                    return;
                }
                said.push(at);
                let pair = quad(UPDATE_PAIR).map(|p| (p as u32 as i32, (p >> 32) as u32 as i32));
                tracing::info!(
                    cascade,
                    keyframe = k,
                    at = format_args!("{at:#x}"),
                    width = w,
                    height = h,
                    format = format::name(dxgi),
                    update_pair = ?pair,
                    cpu_view = format_args!("{:#x}", quad(CPU_VIEW).unwrap_or(0)),
                    gpu_view = format_args!("{:#x}", quad(GPU_VIEW).unwrap_or(0)),
                    pool_bytes = format_args!("{:#x}", quad(POOL_SIZE).unwrap_or(0)),
                    matched = said.len(),
                    "XH_GPU_TEXTURE_BACK: this texture is a wave keyframe the title's CPU water query samples; it is in title memory now"
                );
                return;
            }
        }
    }
}
