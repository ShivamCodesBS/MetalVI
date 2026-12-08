//! What each program reads and writes (`XH_GPU_FLOW=<seconds>`, a
//! measuring mode), and the lean form of the wireframe view that is derived
//! from it.
//!
//! From `<seconds>` after the start, every call that is encoded leaves what
//! its program was bound to read and write: the views its tables name
//! (textures by host texture, buffers by the title buffer their bytes lie
//! in), its root views, a draw's vertex and index buffers and its targets,
//! the memory indirect records are read from, and the copies between them
//! (into title memory among them: what the CPU reads back). Written to
//! `gpu-flow.tsv` in the state directory every tenth frame and at the end;
//! `analysis/host/draw_run/lean.py` turns it into the list of what feeds
//! only pixel shading.
//!
//! Not seen: what a program picks from the whole heap by an index it
//! computes (the program is marked `picks`), and what the title's CPU reads
//! of memory the GPU wrote in place. `lean.py` keeps every program that
//! writes title memory for that reason.
//!
//! `XH_GPU_WIREFRAME=after:<seconds>,lean`: the programs and target layouts
//! of the list ([`LEAN`], or the file `XH_GPU_LEAN_LIST` names) are not
//! run: counted as skipped under their own reason. What they would have
//! written stays as it was: a host texture as Metal made it (zeros) or as
//! its last writer left it; nothing that is kept reads it (that is how the
//! list is derived).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::{Mutex, OnceLock};

use super::record::DrawState;
use super::textures::HostTexture;

fn from() -> Option<(u64, std::time::Instant)> {
    static FROM: OnceLock<Option<(u64, std::time::Instant)>> = OnceLock::new();
    *FROM.get_or_init(|| {
        std::env::var("XH_GPU_FLOW")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map(|after| (after, std::time::Instant::now()))
    })
}

/// The mode is on and collecting.
pub(crate) fn on() -> bool {
    !cfg!(test)
        && from().is_some_and(|(after, since)| since.elapsed().as_secs() >= after)
        && super::stats::world()
}

/// A texture (by host texture) or the title buffer an address lies in.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Res(String);

pub(crate) fn texture(texture: &HostTexture) -> Res {
    Res(format!(
        "tex:{:x}:{}:{}x{}x{}",
        std::ptr::from_ref(texture) as usize,
        super::format::name(texture.dxgi),
        texture.width,
        texture.height,
        texture.depth.max(texture.slices)
    ))
}

/// The title buffer `address` lies in (by its end), else the 64 KiB of
/// memory around it.
pub(crate) fn memory(address: u64) -> Res {
    match super::textures::buffer_end(address as usize) {
        Some(end) => Res(format!("buf:{end:x}")),
        None => Res(format!("mem:{:x}", address >> 16)),
    }
}

/// Title memory the CPU reads back (the destination of a read back).
pub(crate) fn cpu() -> Res {
    Res("cpu".to_owned())
}

/// What the view the title recorded at `handle` is of.
pub(crate) fn view(handle: u64) -> Option<Res> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Constant(address, _) => (address != 0).then(|| memory(address)),
        View::Shader(resource, _) | View::Unordered(resource, _, _) => {
            match crate::resource::buffer_bytes(resource as crate::object::This) {
                Some((data, _)) => Some(memory(data as u64)),
                None => {
                    super::textures::existing(resource as crate::object::This).map(|t| texture(&t))
                }
            }
        }
        View::Placed(_, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // (Placed textures have no host texture the GPU writes.)
            (resource[0] == 1 && address != 0).then(|| memory(address))
        }
        View::Sampler(_) | View::ConsoleSampler(_) => None,
    }
}

#[derive(Default)]
struct Flow {
    /// `kind program resource [detail]` lines, each once.
    lines: BTreeSet<String>,
    calls: BTreeMap<String, u64>,
    frames: u64,
}

static FLOW: Mutex<Option<Flow>> = Mutex::new(None);

fn with(f: impl FnOnce(&mut Flow)) {
    f(FLOW
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default));
}

/// `program` (stage and hash) read (`R`) or wrote (`W`) `resource`.
pub(crate) fn uses(program: &str, resource: &Res, writes: bool) {
    with(|flow| {
        flow.lines.insert(format!(
            "{}\t{program}\t{}",
            if writes { "W" } else { "R" },
            resource.0
        ));
    });
}

/// A call of `program` was encoded; `picks`: it picks from the whole heap.
pub(crate) fn call(program: &str, picks: bool) {
    with(|flow| {
        *flow
            .calls
            .entry(format!("{program}\t{}", u8::from(picks)))
            .or_default() += 1;
    });
}

/// A draw of `program` (its geometry stage): its vertex and index buffers,
/// and its targets under the name of their layout (`overlay`: the pass is
/// one the wireframe view shows).
pub(crate) fn draw(program: &str, state: &DrawState, overlay: bool) {
    let layout = layout(state);
    with(|flow| {
        for v in state.vertex.iter().flatten().filter(|v| v.address != 0) {
            flow.lines
                .insert(format!("R\t{program}\t{}", memory(v.address).0));
        }
        if let Some(index) = state.index.filter(|i| i.address != 0) {
            flow.lines
                .insert(format!("R\t{program}\t{}", memory(index.address).0));
        }
        for target in state.targets.color.iter().flatten() {
            flow.lines.insert(format!(
                "T\t{program}\t{}\tcolour\t{}\t{layout}",
                texture(&target.texture).0,
                u8::from(overlay)
            ));
        }
        if let Some(target) = &state.targets.depth {
            flow.lines.insert(format!(
                "T\t{program}\t{}\tdepth\t{}\t{layout}",
                texture(&target.texture).0,
                u8::from(overlay)
            ));
        }
        // (The viewport a layout is drawn with: a title that scales its
        // resolution draws into a part of its targets.)
        if let Some(v) = state.viewports.first() {
            flow.lines
                .insert(format!("V\tviewport\t{layout}\t{}x{}", v.width, v.height));
        }
    });
}

/// Indirect records were read from `address` for `program`.
pub(crate) fn arguments(program: &str, address: u64) {
    with(|flow| {
        flow.lines
            .insert(format!("A\t{program}\t{}", memory(address).0));
    });
}

/// A copy from `from` to `to` ([`cpu`]: a read back into title memory).
pub(crate) fn copy(from: &Res, to: &Res) {
    with(|flow| {
        flow.lines.insert(format!("C\tcopy\t{}\t{}", from.0, to.0));
    });
}

/// A frame was presented.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let mut write_now = false;
    with(|flow| {
        flow.frames += 1;
        write_now = flow.frames.is_multiple_of(10);
    });
    if write_now {
        write();
    }
}

pub(crate) fn write() {
    use std::fmt::Write;
    if cfg!(test) || from().is_none() {
        return;
    }
    let flow = FLOW.lock().unwrap_or_else(|e| e.into_inner());
    let Some(flow) = flow.as_ref() else { return };
    let mut text = format!("# frames\t{}\n", flow.frames);
    for (program, calls) in &flow.calls {
        let _ = writeln!(text, "P\t{program}\t{calls}");
    }
    for line in &flow.lines {
        let _ = writeln!(text, "{line}");
    }
    let _ = std::fs::write(xenora_host::paths::state_dir().join("gpu-flow.tsv"), text);
}

/// The name of a draw's target layout: formats and sizes, as the lean list
/// holds them.
pub(crate) fn layout(state: &DrawState) -> String {
    let one = |t: &Option<super::textures::Target>| match t {
        Some(t) => {
            let (w, h) = t.size();
            format!("{} {w}x{h}", super::format::name(t.texture.dxgi))
        }
        None => "none".to_owned(),
    };
    let color: Vec<String> = state.targets.color.iter().map(one).collect();
    format!("[{}] depth {}", color.join(", "), one(&state.targets.depth))
}

/// What the lean view leaves out: compute programs by hash, and the target
/// layouts of draws.
pub(crate) struct Lean {
    programs: HashSet<String>,
    layouts: HashSet<String>,
}

/// The list as derived by `analysis/host/draw_run/lean.py` from a flow of
/// the first scene of the world (see the file's head for the run and the
/// rule). One entry a line: `program <hash>` or `layout <name>`.
const LEAN: &str = include_str!("lean_list.txt");

/// The lean list, if `XH_GPU_WIREFRAME` asks for the lean view.
pub(crate) fn lean() -> Option<&'static Lean> {
    static LIST: OnceLock<Option<Lean>> = OnceLock::new();
    LIST.get_or_init(|| {
        let asked = |name: &str| std::env::var(name).is_ok_and(|v| v.split(',').any(|part| part.trim() == "lean"));
        if cfg!(test) || !(asked("XH_GPU_WIREFRAME") || asked("XH_GPU_VIEW")) {
            return None;
        }
        let text = match std::env::var("XH_GPU_LEAN_LIST") {
            Ok(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| {
                tracing::error!(path, error = %e, "XH_GPU_LEAN_LIST cannot be read: the built-in list is used");
                LEAN.to_owned()
            }),
            Err(_) => LEAN.to_owned(),
        };
        let mut lean = Lean { programs: HashSet::new(), layouts: HashSet::new() };
        for line in text.lines() {
            if let Some(hash) = line.strip_prefix("program ") {
                lean.programs.insert(hash.split_whitespace().next().unwrap_or("").to_owned());
            } else if let Some(layout) = line.strip_prefix("layout ") {
                lean.layouts.insert(layout.trim().to_owned());
            }
        }
        tracing::warn!(programs = lean.programs.len(), layouts = lean.layouts.len(), "XH_GPU_WIREFRAME lean: compute programs and draws whose outputs feed only pixel shading are not run (counted as skipped)");
        Some(lean)
    })
    .as_ref()
}

impl Lean {
    pub(crate) fn program(&self, hash: &str) -> bool {
        self.programs.contains(hash)
    }

    pub(crate) fn layout(&self, state: &DrawState) -> bool {
        !self.layouts.is_empty() && self.layouts.contains(&layout(state))
    }
}
