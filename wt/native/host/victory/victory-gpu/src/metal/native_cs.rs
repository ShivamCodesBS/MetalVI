//! Hand-written Metal kernels for the title's compute programs that need the console's 64-lane
//! waves.
//!
//! An Apple GPU runs 32 lanes to a wave. A program whose lanes work together across all 64 of a
//! console wave (a count over the lanes below, lane 63's value, the wave's mask used as a number,
//! shared memory touched without a barrier inside one wave) has no translation here: both shader
//! chains refuse it and its dispatches were skipped. Each such program has a kernel in
//! `native_cs/`, written from the decoded program (`analysis/decoded/wave64/`): the same effect on
//! memory, with the group and its shared memory doing what the wave did.
//!
//! Binding is not the title programs' (no view heap, no argument buffer). Entry i of the program's
//! own list of used resources is the plain bytes of that view at buffer 1 + i, and buffer 0 says
//! how many bytes each has and, for a typed view, its element format (`NativeArgs` in
//! `native_cs/common.metal`). The kernel checks every access against that, as the console does.
//!
//! `XH_GPU_NATIVE_CS=0`: off (the programs are skipped, as before).

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLSize};
use victory_shader::{ResourceType, RootType, UsedResource};

use super::draw::{THREAD_DIMENSIONS, table};
use super::exec::Run;
use super::heaps;
use super::record::{Call, DrawCall, RootArgument};
use super::{Host, Shared};

const COMMON: &str = include_str!("native_cs/common.metal");

/// The most resources a program names (`NativeArgs` has room for this many).
const MOST: usize = 16;

struct Program {
    /// The title program's containers (variants that do the same thing).
    hashes: &'static [&'static str],
    title: &'static str,
    kernel: &'static str,
    source: &'static str,
    /// The title's group size: the kernel is dispatched in groups of it.
    group: usize,
    /// The program picks views by their index in the title's view heap: the kernel gets the
    /// host's copy of the heap as one more resource after the program's own, and after it the
    /// heap's table of strides (a dword a slot: a view's record size, a typed view's element size).
    heap: bool,
}

/// The kernels. One is listed here once it leaves the memory the console program leaves on the
/// test cases of `analysis/decoded/wave64/` (`tools/native_harness.swift` against `xsm-ref`).
const PROGRAMS: &[Program] = &[
    Program {
        hashes: &["02384a60fda6f2d0", "22338086ea4c5364"],
        title: "CS_DefragHeap_ComputeRelocations",
        kernel: "cs_defrag_relocations",
        source: include_str!("native_cs/defrag_relocations.metal"),
        group: 128,
        heap: false,
    },
    Program {
        hashes: &["6832a9da15c2e584"],
        title: "CS_CollectTriangles",
        kernel: "cs_collect_triangles",
        source: include_str!("native_cs/collect_triangles.metal"),
        group: 1024,
        heap: true,
    },
    Program {
        hashes: &["6b82bc7d22016cb5"],
        title: "CS_CollectTriangles_Meshlets",
        kernel: "cs_collect_triangles_meshlets",
        source: include_str!("native_cs/collect_triangles_meshlets.metal"),
        group: 1024,
        heap: true,
    },
    Program {
        hashes: &["1d434307d981352a"],
        title: "CS_BuildProjDecalTrailVertexBufferFromNodes",
        kernel: "cs_decal_trail_vertices",
        source: include_str!("native_cs/decal_trail_vertices.metal"),
        group: 512,
        heap: true,
    },
    Program {
        hashes: &["3b02415f67c6b0d8"],
        title: "CS_BuildProjDecalTrailProjectionBoxInstances",
        kernel: "cs_decal_trail_boxes",
        source: include_str!("native_cs/decal_trail_boxes.metal"),
        group: 512,
        heap: true,
    },
];

struct Made {
    state: Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>,
}

static MADE: [OnceLock<Made>; 8] = [const { OnceLock::new() }; 8];
/// Per program: dispatches run, dispatches refused.
static TALLY: [[AtomicU64; 2]; 8] = [const { [const { AtomicU64::new(0) }; 2] }; 8];
static LAST_REFUSAL: std::sync::Mutex<[&'static str; 8]> = std::sync::Mutex::new([""; 8]);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_NATIVE_CS").map_or(true, |v| v.trim() != "0"))
}

fn program(hash: &str) -> Option<usize> {
    PROGRAMS.iter().position(|p| p.hashes.contains(&hash))
}

/// Whether the title program `hash` has a kernel here.
pub(crate) fn has(hash: &str) -> bool {
    on() && program(hash).is_some()
}

fn compile(host: &Host, p: &Program) -> Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (the title's code tests for NaN; the standard functions stay in their fast forms)
    options.setMathMode(objc2_metal::MTLMathMode::Safe);
    let source = format!("{COMMON}\n{}", p.source);
    // (Direct bind, stage 3: a kernel that reads the title's view heap reads its records.)
    let source = if p.heap { super::direct::kernel_source(&source).into_owned() } else { source };
    let library: Retained<ProtocolObject<dyn MTLLibrary>> = match host.device.newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options)) {
        Ok(library) => library,
        Err(e) => {
            eprintln!("[xhost] native-cs: the kernel for {} does not compile: {}", p.title, e.localizedDescription());
            return None;
        }
    };
    let function = library.newFunctionWithName(&NSString::from_str(p.kernel))?;
    match super::rt_common::make_compute_pipeline(host, &function, [p.group as u32, 1, 1]) {
        Ok(state) if state.maxTotalThreadsPerThreadgroup() >= p.group => Some(Shared(state)),
        Ok(state) => {
            eprintln!("[xhost] native-cs: the kernel for {} runs at most {} threads a group, the title's group is {}", p.title, state.maxTotalThreadsPerThreadgroup(), p.group);
            None
        }
        Err(e) => {
            eprintln!("[xhost] native-cs: no pipeline for the kernel of {}: {}", p.title, e.localizedDescription());
            None
        }
    }
}

/// What entry `u` of the program's resources is in this call: the title memory behind it.
enum Bound {
    /// `[at, at + len)`, and a typed view's element format (Metal's number for it).
    Memory { at: u64, len: u64, format: u32 },
    /// Root constants.
    Words(Vec<u32>),
    /// A null view, or a table the title did not set.
    Nothing,
}

fn bound(record: &DrawCall<'_>, u: &UsedResource) -> Result<Bound, &'static str> {
    let root = record.root();
    match u.root {
        RootType::Table => {
            let Some(handle) = table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4) else { return Ok(Bound::Nothing) };
            Ok(match heaps::buffer_typed(handle) {
                Some((at, len, typed)) => {
                    let format = match typed {
                        Some(dxgi) => super::format::of(dxgi, false).map(|f| f.metal.0 as u32).ok_or("native kernel: a typed view in a format Metal has nothing for")?,
                        None => 0,
                    };
                    Bound::Memory { at, len, format }
                }
                None => Bound::Nothing,
            })
        }
        RootType::Constants => Ok(match root.0.get(usize::from(u.slot)) {
            Some(RootArgument::Constants(words)) => Bound::Words(words.clone()),
            _ => Bound::Nothing,
        }),
        // (none of the programs has one; a root view names no length)
        _ => Err("native kernel: a root view among the program's resources"),
    }
}

/// Runs the kernel that stands for the title compute program `hash` (whose container is
/// `container`) for the dispatch `record`. `None`: no kernel for it.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>, hash: &str, container: &[u8]) -> Option<Result<(), &'static str>> {
    if !on() {
        return None;
    }
    let k = program(hash)?;
    let ran = encode(run, record, k, container);
    match &ran {
        Ok(()) => {
            TALLY[k][0].fetch_add(1, Ordering::Relaxed);
        }
        Err(why) => {
            if TALLY[k][1].fetch_add(1, Ordering::Relaxed) == 0 {
                eprintln!("[xhost] native-cs: {} ({hash}) first refused: {why}", PROGRAMS[k].title);
            }
            LAST_REFUSAL.lock().unwrap_or_else(|e| e.into_inner())[k] = why;
        }
    }
    Some(ran)
}

fn encode(run: &mut Run<'_>, record: &DrawCall<'_>, k: usize, container: &[u8]) -> Result<(), &'static str> {
    let p = &PROGRAMS[k];
    let host = run.host;
    let made = MADE[k].get_or_init(|| Made { state: compile(host, p) });
    let Some(state) = &made.state else { return Err("native kernel: it did not compile (said at the first use)") };
    let used = super::shader::used_resources(container);
    if used.is_empty() || used.len() + 2 * usize::from(p.heap) > MOST {
        return Err("native kernel: the program's resource list is empty or longer than the kernel's arguments");
    }
    // The groups the title asks for.
    enum Groups {
        Given([u32; 3]),
        /// Records of three counts each in a buffer, read by the GPU when the dispatch runs.
        Records(super::Buffer, usize, usize, usize),
    }
    let groups = match record.call {
        Call::Dispatch { groups, flags } => {
            // (counted in threads: whole groups of them. The kernels are not told where the
            // title's count ends inside the last group.)
            let size = [p.group as u32, 1, 1];
            let g = if flags & THREAD_DIMENSIONS != 0 { std::array::from_fn(|i| groups[i].div_ceil(size[i])) } else { groups };
            if g.contains(&0) {
                return Ok(());
            }
            Groups::Given(g)
        }
        Call::Indirect { signature, stride, kind, max, arguments, count } => {
            if !matches!(kind, super::indirect::DISPATCH | super::indirect::DISPATCH_SINGLE) {
                return Err("an indirect execution of a kind its pipeline does not run");
            }
            let commands = run.indirect_commands(signature, kind, stride, max, arguments, count)?;
            if commands == 0 {
                return Ok(());
            }
            // The records as the CPU can bound them where the title's memory already holds
            // them; where the GPU may still be writing them, the GPU reads them itself.
            if !run.gpu_writes_pending {
                let records = run.indirect_records(kind, stride, commands, arguments, record.state)?;
                let Some(first) = records.first() else { return Ok(()) };
                if records.len() > 1 {
                    return Err("native kernel: an indirect dispatch of more than one record");
                }
                Groups::Given([first[0], first[1], first[2]])
            } else {
                let Some(view) = run.views.of(host, arguments as usize, stride as usize * commands, false) else {
                    return Err("indirect arguments in memory that is not there");
                };
                Groups::Records(view.buffer, view.offset, stride as usize, commands)
            }
        }
        _ => return Err("a draw with a compute pipeline"),
    };
    // What each resource is, before anything is encoded: a refusal leaves no half-bound pass.
    let mut args = [0u32; 2 * MOST];
    let mut memory: Vec<Option<(super::Buffer, usize)>> = Vec::with_capacity(used.len());
    let mut words: Vec<Option<Vec<u32>>> = Vec::with_capacity(used.len());
    let mut said = String::new();
    for (i, u) in used.iter().enumerate() {
        let (mut m, mut w) = (None, None);
        match bound(record, u)? {
            Bound::Memory { at, len, format } => {
                let len = len.min(u64::from(u32::MAX));
                let writes = u.kind == ResourceType::Uav;
                let Some(view) = run.views.of(host, at as usize, len as usize, writes) else {
                    return Err("native kernel: a view of memory that is not there");
                };
                args[i] = len as u32;
                args[MOST + i] = format;
                said.push_str(&format!(" r{i}={at:#x}+{len:#x}{}", if format != 0 { format!("/fmt{format}") } else { String::new() }));
                m = Some((view.buffer, view.offset));
            }
            Bound::Words(v) => {
                args[i] = 4 * v.len() as u32;
                said.push_str(&format!(" r{i}={v:x?}"));
                w = Some(v);
            }
            Bound::Nothing => said.push_str(&format!(" r{i}=null")),
        }
        memory.push(m);
        words.push(w);
    }
    if TALLY[k][0].load(Ordering::Relaxed) < 3 {
        eprintln!("[xhost] native-cs: {} frame {} call {:?}:{said}", p.title, run.frame, record.call);
    }
    // (A pass of its own: the pass the title's programs share remembers what is bound in it.)
    run.end_pass();
    let encoder = run.compute_encoder()?;
    encoder.setLabel(Some(&NSString::from_str(p.kernel)));
    encoder.setComputePipelineState(&state.0);
    let nothing = heaps::unbound(host).ok_or("Metal made no buffer")?;
    // (the heap's views made current and named for this pass; 24 bytes a slot)
    let heap = if p.heap { Some(run.native_heap(&encoder, record).ok_or("native kernel: no view heap")?) } else { None };
    if let Some(mirror) = &heap {
        args[used.len()] = mirror.count().saturating_mul(24);
        args[used.len() + 1] = mirror.strides.as_ref().map_or(0, |s| s.length() as u32);
    }
    // SAFETY: live buffers at offsets inside them; the bytes handed to `setBytes` are copied at
    // the call.
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of_val(&args), 0);
        for i in 0..used.len() {
            match (&memory[i], &words[i]) {
                (Some((buffer, offset)), _) => encoder.setBuffer_offset_atIndex(Some(buffer), *offset, 1 + i),
                (None, Some(v)) if !v.is_empty() => encoder.setBytes_length_atIndex(NonNull::from(&v[0]).cast(), 4 * v.len(), 1 + i),
                _ => encoder.setBuffer_offset_atIndex(Some(&nothing), 0, 1 + i),
            }
        }
        if let Some(mirror) = &heap {
            encoder.setBuffer_offset_atIndex(Some(&mirror.buffer), 0, 1 + used.len());
            encoder.setBuffer_offset_atIndex(Some(mirror.strides.as_ref().unwrap_or(&nothing)), 0, 2 + used.len());
        }
    }
    let per_group = MTLSize { width: p.group, height: 1, depth: 1 };
    if super::g0::no_work() {
        super::g0::NO_WORK_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        match groups {
            Groups::Given(g) => encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: g[0] as usize, height: g[1] as usize, depth: g[2] as usize }, per_group),
            Groups::Records(buffer, offset, stride, commands) => {
                for i in 0..commands {
                    // SAFETY: each record (three group counts) lies inside the buffer over the arguments.
                    unsafe { encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&buffer, offset + i * stride, per_group) };
                }
            }
        }
    }
    run.end_pass();
    run.gpu_writes_pending = true;
    Ok(())
}

/// `a1bf269d5b19f025` — `CS_SortRayTiles` (2-pass SIMD-accelerated radix sort, ported from CNF-larp).
pub(super) const HASH_SORT_RAY_TILES: &str = "a1bf269d5b19f025";
const SORT_RAY_TILES_MSL: &str = include_str!("native_cs/sort_ray_tiles.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct SortRayTilesArgs {
    list_a_len: u32,
    list_b_len: u32,
    counts_len: u32,
    consts_len: u32,
    elem_stride: u32,
}

fn sort_ray_tiles_pso(host: &Host) -> Option<&'static Shared<ProtocolObject<dyn MTLComputePipelineState>>> {
    static PSO: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> = OnceLock::new();
    PSO.get_or_init(|| {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(SORT_RAY_TILES_MSL), Some(&options))
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "sort_ray_tiles MSL compile failed"))
            .ok()?;
        let func = lib.newFunctionWithName(&NSString::from_str("cs_sort_ray_tiles"))?;
        super::rt_common::make_compute_pipeline(host, &func, [256, 1, 1])
            .map(Shared)
            .map_err(|e| tracing::error!(error = %e.localizedDescription(), "sort_ray_tiles PSO failed"))
            .ok()
    })
    .as_ref()
}

/// Dispatches `CS_SortRayTiles` (`a1bf269d5b19f025`) using Metal SIMD prefix sums.
pub(super) fn dispatch_sort_ray_tiles(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    if !on() {
        return Err("native_cs disabled");
    }
    let Call::Dispatch { groups, flags } = record.call else {
        return Err("sort_ray_tiles: non-direct dispatch");
    };
    let g = if flags & THREAD_DIMENSIONS != 0 {
        [groups[0].div_ceil(256), groups[1], groups[2]]
    } else {
        groups
    };
    if g.contains(&0) {
        return Ok(());
    }
    let Some(pso) = sort_ray_tiles_pso(run.host) else {
        return Err("sort_ray_tiles: PSO unavailable");
    };
    let t0 = table(record.root(), 0).ok_or("sort_ray_tiles: missing table 0")?;
    let t1 = table(record.root(), 1).ok_or("sort_ray_tiles: missing table 1")?;

    let (consts_at, consts_len) = heaps::buffer_range(t0 + 0xca0).ok_or("sort_ray_tiles: missing consts")?;
    let (counts_at, counts_len) = heaps::buffer_range(t1).ok_or("sort_ray_tiles: missing counts")?;
    let (list_a_at, list_a_len) = heaps::buffer_range(t1 + 0x20).ok_or("sort_ray_tiles: missing list_a")?;
    let (list_b_at, list_b_len) = heaps::buffer_range(t1 + 0x40).ok_or("sort_ray_tiles: missing list_b")?;

    let host = run.host;
    let consts_v = run.views.of(host, consts_at as usize, (consts_len as usize).max(0x980), false).ok_or("sort_ray_tiles: consts view")?;
    let counts_v = run.views.of(host, counts_at as usize, (counts_len as usize).max(32), false).ok_or("sort_ray_tiles: counts view")?;
    let list_a_v = run.views.of(host, list_a_at as usize, (list_a_len as usize).max(4), true).ok_or("sort_ray_tiles: list_a view")?;
    let list_b_v = run.views.of(host, list_b_at as usize, (list_b_len as usize).max(4), true).ok_or("sort_ray_tiles: list_b view")?;

    let elem_stride = 4u32;

    let args = SortRayTilesArgs {
        list_a_len: list_a_len.min(u64::from(u32::MAX)) as u32,
        list_b_len: list_b_len.min(u64::from(u32::MAX)) as u32,
        counts_len: counts_len.min(u64::from(u32::MAX)) as u32,
        consts_len: consts_len.min(u64::from(u32::MAX)) as u32,
        elem_stride,
    };

    let enc = run.compute_encoder()?;
    enc.setComputePipelineState(&pso.0);
    unsafe {
        enc.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of::<SortRayTilesArgs>(), 0);
        enc.setBuffer_offset_atIndex(Some(&consts_v.buffer.0), consts_v.offset, 1);
        enc.setBuffer_offset_atIndex(Some(&counts_v.buffer.0), counts_v.offset, 2);
        enc.setBuffer_offset_atIndex(Some(&list_a_v.buffer.0), list_a_v.offset, 3);
        enc.setBuffer_offset_atIndex(Some(&list_b_v.buffer.0), list_b_v.offset, 4);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: g[0] as usize, height: g[1] as usize, depth: g[2] as usize },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
    run.gpu_writes_pending = true;
    Ok(())
}

/// For the log: every program with a kernel that was dispatched at all.
pub(crate) fn line() -> Option<String> {
    let why = *LAST_REFUSAL.lock().unwrap_or_else(|e| e.into_inner());
    let parts: Vec<String> = PROGRAMS
        .iter()
        .enumerate()
        .filter_map(|(k, p)| {
            let (ran, refused) = (TALLY[k][0].load(Ordering::Relaxed), TALLY[k][1].load(Ordering::Relaxed));
            (ran + refused != 0).then(|| format!("{} ran {ran} refused {refused}{}", p.title, if refused != 0 { format!(" ({})", why[k]) } else { String::new() }))
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel compiles on this GPU and takes the title's group size. What they compute is
    /// tested outside the crate, against the CPU reference executor of the console programs
    /// (`analysis/decoded/wave64/tools/test_all.sh`).
    #[test]
    fn every_kernel_compiles_and_takes_the_titles_group() {
        let Some(host) = crate::metal::test_host() else { return };
        for p in PROGRAMS {
            assert!(compile(host, p).is_some(), "{}", p.title);
        }
        assert!(sort_ray_tiles_pso(host).is_some(), "cs_sort_ray_tiles");
    }
}
