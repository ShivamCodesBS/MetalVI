//! xhost: an opt-in dump of what the title hands to pipeline creation
//! (`XH_DUMP_SHADERS=<dir>`), for the offline shader work in
//! `host/shader-metal`. Nothing here changes what creation does.
//!
//! Under `<dir>`:
//!
//! * `shaders/<hash>.<stage>.dxbc`: each shader container, once, as passed
//!   (`<hash>` is the first 16 hex digits of its BLAKE3, the hash the logs
//!   name shaders by; stage is `vertex`, `pixel`, `domain`, `hull`,
//!   `geometry`, `compute`, `amplification` or `mesh`);
//! * `roots/<hash>.rts0`: each serialized root signature the title creates;
//! * `pipelines/<key>.json`: one sidecar per distinct pipeline (shaders, root
//!   signature and state all equal: one file): how it was created, which
//!   shaders belong together, and the graphics state with the console's
//!   numbers as given (`*_host` fields carry the PC format the Windows
//!   backend would use: `resource::pc_format`, `resource::target_format`).
//!
//! The stream form is read subobject by subobject like `create_stream`
//! does. The plain graphics description is read at the PC offsets of
//! `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (`"layout": "pc"` in the sidecar):
//! "both descriptions start as on PC" is all the port knows of it, so the
//! state of such a sidecar is as good as that assumption.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::{Bytecode, ComputeHead, GRAPHICS_STAGES, GraphicsHead, StreamDesc, subobject};
use crate::object::This;

struct Dump {
    dir: PathBuf,
    /// Containers and root signatures already written, by file name.
    written: HashSet<String>,
    /// Sidecars already written, by key.
    pipelines: HashSet<String>,
    /// Live root signature objects: address to blob hash.
    roots: HashMap<usize, String>,
    seq: u64,
}

fn dump() -> Option<&'static Mutex<Dump>> {
    static DUMP: OnceLock<Option<Mutex<Dump>>> = OnceLock::new();
    DUMP.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("XH_DUMP_SHADERS").filter(|d| !d.is_empty())?);
        for sub in ["shaders", "roots", "pipelines"] {
            if let Err(e) = std::fs::create_dir_all(dir.join(sub)) {
                eprintln!(
                    "[xhost] XH_DUMP_SHADERS: cannot create {}: {e}",
                    dir.join(sub).display()
                );
                return None;
            }
        }
        eprintln!(
            "[xhost] XH_DUMP_SHADERS: dumping pipeline creation to {}",
            dir.display()
        );
        Some(Mutex::new(Dump {
            dir,
            written: HashSet::new(),
            pipelines: HashSet::new(),
            roots: HashMap::new(),
            seq: 0,
        }))
    })
    .as_ref()
}

fn hash16(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_owned()
}

impl Dump {
    fn file(&mut self, sub: &str, name: String, bytes: &[u8]) {
        if !self.written.insert(format!("{sub}/{name}")) {
            return;
        }
        let path = self.dir.join(sub).join(&name);
        if !path.exists()
            && let Err(e) = std::fs::write(&path, bytes)
        {
            eprintln!("[xhost] XH_DUMP_SHADERS: {}: {e}", path.display());
        }
    }

    /// Writes the container of a stage and returns its sidecar entry.
    fn shader(&mut self, stage: &str, code: &Bytecode) -> Option<String> {
        if code.code.is_null() || code.size == 0 {
            return None;
        }
        // SAFETY: the title passes `size` bytes of shader code (as `copy` reads them).
        let bytes = unsafe { std::slice::from_raw_parts(code.code, code.size) };
        let hash = hash16(bytes);
        self.file("shaders", format!("{hash}.{stage}.dxbc"), bytes);
        Some(format!(
            "{{\"stage\":\"{stage}\",\"hash\":\"{hash}\",\"size\":{}}}",
            bytes.len()
        ))
    }

    fn root(&self, root: This) -> String {
        match self.roots.get(&(root as usize)) {
            Some(hash) => format!("\"{hash}\""),
            None => "null".to_owned(),
        }
    }

    fn pipeline(&mut self, kind: &str, root: This, shaders: &[String], state: &str) {
        let body = format!(
            "\"kind\":\"{kind}\",\"root_signature\":{},\"shaders\":[{}]{state}",
            self.root(root),
            shaders.join(",")
        );
        let key = hash16(body.as_bytes());
        if !self.pipelines.insert(key.clone()) {
            return;
        }
        self.seq += 1;
        let path = self.dir.join("pipelines").join(format!("{key}.json"));
        if !path.exists() {
            let text = format!("{{\"seq\":{},{body}}}\n", self.seq);
            if let Err(e) = std::fs::write(&path, text) {
                eprintln!("[xhost] XH_DUMP_SHADERS: {}: {e}", path.display());
            }
        }
    }
}

/// `root::create`: a root signature object and its serialized form.
pub(crate) fn root_created(object: usize, blob: &[u8]) {
    let Some(d) = dump() else { return };
    let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
    let hash = hash16(blob);
    d.file("roots", format!("{hash}.rts0"), blob);
    d.roots.insert(object, hash);
}

/// `create_graphics`: the plain graphics description.
pub(super) fn graphics(desc: &GraphicsHead) {
    let Some(d) = dump() else { return };
    let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
    let shaders: Vec<String> = GRAPHICS_STAGES
        .iter()
        .zip(&desc.stages)
        .filter_map(|(s, c)| d.shader(s, c))
        .collect();
    // The rest of the description at its PC offsets, read through the kernel:
    // nothing here has checked that the title's description is that long.
    let mut raw = [0u8; PC_GRAPHICS_DESC];
    let mut state = State::default();
    let mut text = String::from(",\"layout\":\"pc\"");
    if read((desc as *const GraphicsHead).cast(), &mut raw) {
        state.blend = Some(raw[0x78..0x78 + 328].to_vec());
        state.sample_mask = Some(u32_at(&raw, 0x1c0));
        state.rasterizer = Some(raw[0x1c4..0x1c4 + 44].to_vec());
        state.depth = Some((raw[0x1f0..0x1f0 + 52].to_vec(), None));
        state.inputs = inputs(u64_at(&raw, 0x228) as usize, u32_at(&raw, 0x230));
        state.strip_cut = Some(u32_at(&raw, 0x238));
        state.topology = Some(u32_at(&raw, 0x23c));
        let count = u32_at(&raw, 0x240);
        state.targets = Some((count, std::array::from_fn(|i| u32_at(&raw, 0x244 + 4 * i))));
        state.depth_format = Some(u32_at(&raw, 0x264));
        state.samples = Some((u32_at(&raw, 0x268), u32_at(&raw, 0x26c)));
    } else {
        text.push_str(",\"unreadable\":true");
    }
    text.push_str(&state.json());
    d.pipeline("graphics", desc.root, &shaders, &text);
}

/// `create_compute` (and `create_compute_x`, which forwards to it).
pub(super) fn compute(desc: &ComputeHead) {
    let Some(d) = dump() else { return };
    let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
    let shaders: Vec<String> = d.shader("compute", &desc.stage).into_iter().collect();
    d.pipeline("compute", desc.root, &shaders, "");
}

/// `create_stream`: the subobjects, as `create_stream` walks them.
pub(super) fn stream(desc: &StreamDesc) {
    let Some(d) = dump() else { return };
    if desc.stream.is_null() {
        return;
    }
    let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
    let mut shaders = Vec::new();
    let mut state = State::default();
    let mut root: This = std::ptr::null();
    let mut kinds = Vec::new();
    let mut unknown = None;
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes (as `create_stream` reads it).
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            unknown = Some((kind, at));
            break;
        };
        if at + size > desc.size {
            break;
        }
        kinds.push(kind);
        // SAFETY: a whole subobject of this kind lies at `at`.
        let sub = unsafe { std::slice::from_raw_parts(desc.stream.add(at), size) };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(d.shader(stage, code));
        }
        match kind {
            0 => root = u64_at(sub, 8) as usize as This,
            8 => state.blend = Some(sub[4..4 + 328].to_vec()),
            9 => state.sample_mask = Some(u32_at(sub, 4)),
            10 => state.rasterizer = Some(sub[4..4 + 44].to_vec()),
            11 => state.depth = Some((sub[4..4 + 52].to_vec(), None)),
            21 => state.depth = Some((sub[4..4 + 52].to_vec(), Some(u32_at(sub, 4 + 52) != 0))),
            12 => state.inputs = inputs(u64_at(sub, 8) as usize, u32_at(sub, 16)),
            13 => state.strip_cut = Some(u32_at(sub, 4)),
            14 => state.topology = Some(u32_at(sub, 4)),
            15 => {
                state.targets = Some((
                    u32_at(sub, 36),
                    std::array::from_fn(|i| u32_at(sub, 4 + 4 * i)),
                ))
            }
            16 => state.depth_format = Some(u32_at(sub, 4)),
            17 => state.samples = Some((u32_at(sub, 4), u32_at(sub, 8))),
            20 => state.flags = Some(u32_at(sub, 4)),
            _ => {}
        }
        at += size;
    }
    let mut text = format!(",\"stream_size\":{},\"subobjects\":{kinds:?}", desc.size);
    if let Some((kind, at)) = unknown {
        let _ = write!(
            text,
            ",\"unknown_subobject\":{{\"kind\":{kind},\"at\":{at}}}"
        );
    }
    text.push_str(&state.json());
    d.pipeline("stream", root, &shaders, &text);
}

/// `sizeof(D3D12_GRAPHICS_PIPELINE_STATE_DESC)` on x64.
const PC_GRAPHICS_DESC: usize = 0x290;

/// The graphics state a description names; `None`: not named (D3D12's default applies).
#[derive(Default)]
struct State {
    /// `D3D12_BLEND_DESC`, 328 bytes.
    blend: Option<Vec<u8>>,
    sample_mask: Option<u32>,
    /// `D3D12_RASTERIZER_DESC`, 44 bytes.
    rasterizer: Option<Vec<u8>>,
    /// `D3D12_DEPTH_STENCIL_DESC`, 52 bytes, and `DepthBoundsTestEnable` of the `1` form.
    depth: Option<(Vec<u8>, Option<bool>)>,
    inputs: Option<Vec<String>>,
    strip_cut: Option<u32>,
    topology: Option<u32>,
    targets: Option<(u32, [u32; 8])>,
    depth_format: Option<u32>,
    samples: Option<(u32, u32)>,
    flags: Option<u32>,
}

impl State {
    fn json(&self) -> String {
        let mut s = String::new();
        if let Some(t) = self.topology {
            let _ = write!(s, ",\"topology_type\":{t}");
        }
        if let Some((count, formats)) = self.targets {
            let n = count.min(8) as usize;
            let host: Vec<u32> = formats[..n]
                .iter()
                .map(|&f| crate::resource::target_format(crate::resource::pc_format(f)))
                .collect();
            let _ = write!(
                s,
                ",\"num_render_targets\":{count},\"rt_formats\":{:?},\"rt_formats_host\":{host:?}",
                &formats[..n]
            );
        }
        if let Some(f) = self.depth_format {
            let _ = write!(
                s,
                ",\"depth_format\":{f},\"depth_format_host\":{}",
                crate::resource::pc_format(f)
            );
        }
        if let Some((count, quality)) = self.samples {
            let _ = write!(s, ",\"sample_count\":{count},\"sample_quality\":{quality}");
        }
        if let Some(m) = self.sample_mask {
            let _ = write!(s, ",\"sample_mask\":{m}");
        }
        if let Some(c) = self.strip_cut {
            let _ = write!(s, ",\"strip_cut\":{c}");
        }
        if let Some(f) = self.flags {
            let _ = write!(s, ",\"flags\":{f}");
        }
        if let Some(b) = &self.blend {
            let targets: Vec<String> = (0..8)
                .map(|i| {
                    let t = &b[8 + 40 * i..];
                    format!(
                        "{{\"enable\":{},\"logic_op_enable\":{},\"src\":{},\"dst\":{},\"op\":{},\"src_alpha\":{},\"dst_alpha\":{},\"op_alpha\":{},\"logic_op\":{},\"write_mask\":{}}}",
                        u32_at(t, 0) != 0,
                        u32_at(t, 4) != 0,
                        u32_at(t, 8),
                        u32_at(t, 12),
                        u32_at(t, 16),
                        u32_at(t, 20),
                        u32_at(t, 24),
                        u32_at(t, 28),
                        u32_at(t, 32),
                        t[36]
                    )
                })
                .collect();
            let _ = write!(
                s,
                ",\"blend\":{{\"alpha_to_coverage\":{},\"independent\":{},\"targets\":[{}]}}",
                u32_at(b, 0) != 0,
                u32_at(b, 4) != 0,
                targets.join(",")
            );
        }
        if let Some(r) = &self.rasterizer {
            let _ = write!(
                s,
                ",\"rasterizer\":{{\"fill_mode\":{},\"cull_mode\":{},\"front_ccw\":{},\"depth_bias\":{},\"depth_bias_clamp\":{},\"slope_scaled_depth_bias\":{},\"depth_clip\":{},\"multisample\":{},\"antialiased_line\":{},\"forced_sample_count\":{},\"conservative\":{}}}",
                u32_at(r, 0),
                u32_at(r, 4),
                u32_at(r, 8) != 0,
                u32_at(r, 12) as i32,
                float(u32_at(r, 16)),
                float(u32_at(r, 20)),
                u32_at(r, 24) != 0,
                u32_at(r, 28) != 0,
                u32_at(r, 32) != 0,
                u32_at(r, 36),
                u32_at(r, 40)
            );
        }
        if let Some((d, bounds)) = &self.depth {
            let face = |f: &[u8]| {
                format!(
                    "{{\"fail\":{},\"depth_fail\":{},\"pass\":{},\"func\":{}}}",
                    u32_at(f, 0),
                    u32_at(f, 4),
                    u32_at(f, 8),
                    u32_at(f, 12)
                )
            };
            let _ = write!(
                s,
                ",\"depth_stencil\":{{\"depth_enable\":{},\"depth_write_mask\":{},\"depth_func\":{},\"stencil_enable\":{},\"stencil_read_mask\":{},\"stencil_write_mask\":{},\"front\":{},\"back\":{},\"depth_bounds\":{}}}",
                u32_at(d, 0) != 0,
                u32_at(d, 4),
                u32_at(d, 8),
                u32_at(d, 12) != 0,
                d[16],
                d[17],
                face(&d[20..]),
                face(&d[36..]),
                bounds.map_or("null".to_owned(), |b| b.to_string())
            );
        }
        if let Some(inputs) = &self.inputs {
            let _ = write!(s, ",\"input_layout\":[{}]", inputs.join(","));
        }
        s
    }
}

/// A float as JSON (not a number: null).
fn float(bits: u32) -> String {
    let f = f32::from_bits(bits);
    if f.is_finite() {
        format!("{f}")
    } else {
        "null".to_owned()
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

/// Title memory through the kernel: false where a page of it is not readable.
fn read(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(not(windows))]
    return crate::null::read_into(src, dst);
    #[cfg(windows)]
    {
        let _ = (src, dst);
        false
    }
}

/// The elements of a `D3D12_INPUT_LAYOUT_DESC` (32 bytes each on x64), as sidecar entries.
fn inputs(elements: usize, count: u32) -> Option<Vec<String>> {
    if elements == 0 || count == 0 {
        return Some(Vec::new());
    }
    let mut raw = vec![0u8; 32 * count.min(64) as usize];
    if !read(elements as *const u8, &mut raw) {
        return None;
    }
    Some(
        raw.as_chunks::<32>()
            .0
            .iter()
            .map(|e| {
                // The semantic name: a C string in title memory, printable ASCII kept.
                let mut name = [0u8; 64];
                let at = u64_at(e, 0) as usize as *const u8;
                let mut text = String::new();
                // (a name near the end of a mapping: byte by byte once the block read fails)
                let got = if read(at, &mut name) { 64 } else { (0..64).take_while(|&i| read(at.wrapping_add(i), &mut name[i..=i])).count() };
                for &c in name[..got].iter().take_while(|&&c| c != 0) {
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        text.push(c as char);
                    }
                }
                let format = u32_at(e, 12);
                format!(
                    "{{\"semantic\":\"{text}\",\"index\":{},\"format\":{format},\"format_host\":{},\"slot\":{},\"offset\":{},\"class\":{},\"step\":{}}}",
                    u32_at(e, 8),
                    crate::resource::pc_format(format),
                    u32_at(e, 16),
                    u32_at(e, 20),
                    u32_at(e, 24),
                    u32_at(e, 28)
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offsets `graphics` reads are those of the PC description.
    #[test]
    fn pc_description_offsets() {
        // root 8, five stages of 16, stream output 32: the blend description.
        assert_eq!(8 + 5 * 16 + 32, 0x78);
        // blend 328, sample mask 4, rasterizer 44, depth-stencil 52, then the
        // pointer-aligned input layout of 16.
        assert_eq!(0x78 + 328, 0x1c0);
        assert_eq!(0x1c4 + 44, 0x1f0);
        assert_eq!((0x1f0usize + 52).next_multiple_of(8), 0x228);
        // strip cut, topology, count, eight formats, depth format, samples,
        // node mask, cached pipeline (pointer-aligned), flags.
        assert_eq!(0x244 + 32, 0x264);
        assert_eq!((0x270usize + 4).next_multiple_of(8) + 16 + 4, 0x28c);
        assert_eq!(0x28cusize.next_multiple_of(8), PC_GRAPHICS_DESC);
    }

    #[test]
    fn state_reads_as_json() {
        let mut blend = vec![0u8; 328];
        blend[8..12].copy_from_slice(&1u32.to_le_bytes());
        blend[8 + 36] = 15;
        let state = State {
            blend: Some(blend),
            topology: Some(3),
            targets: Some((2, [28, 86, 0, 0, 0, 0, 0, 0])),
            depth_format: Some(118),
            depth: Some((vec![0u8; 52], Some(true))),
            rasterizer: Some(vec![0u8; 44]),
            inputs: Some(Vec::new()),
            ..Default::default()
        };
        let json = state.json();
        assert!(
            json.starts_with(
                ",\"topology_type\":3,\"num_render_targets\":2,\"rt_formats\":[28, 86]"
            )
        );
        assert!(json.contains("\"depth_format\":118,\"depth_format_host\":45"));
        assert!(json.contains("\"targets\":[{\"enable\":true,"));
        assert!(json.contains("\"write_mask\":15}"));
        assert!(json.contains("\"depth_bounds\":true"));
        assert!(json.ends_with(",\"input_layout\":[]"));
        assert_eq!(float(f32::NAN.to_bits()), "null");
        assert_eq!(float(1.5f32.to_bits()), "1.5");
    }
}
