//! `xsm-diff <capture dir | containers...>`: compute programs that touch nothing but buffers,
//! run on the GPU both ways over the same memory: the converter's function (DXIL through
//! Apple's Metal Shader Converter) and the direct chain's (victory-shader's own Metal
//! Shading Language source). The memory each leaves is compared dword for dword.
//!
//! What a program finds: every view-heap slot is a buffer of its own (`REGION` bytes of a
//! fixed pseudo-random pattern of small integers, small floats and multiples of 32), root
//! views are one-entry tables of such buffers, every user-data dword is 64. Both functions
//! are compiled with bounds checks, so a stray index reads zero or is dropped the same way
//! in both. The converter's function runs twice first: a program whose two runs differ
//! (threads racing for the same dword) is counted as such and not compared.
//!
//! This says the two functions compute the same thing from the same memory on this GPU.
//! It does not say either is what the console computes, and it covers no texture, sampler,
//! draw stage or program that reads title memory by address (those are skipped and counted).
//!
//! Options: `--cache <dir>` (the converter chain's cache), `--only <hash prefix>`,
//! `--limit <n>`, `--groups <n>` (thread groups dispatched, default 2), `--out <tsv>`.
//!
//! `XSM_DIFF_REF=1` adds a third party: the CPU reference executor
//! (`xenora_shader_metal::reference`), which runs the console program itself, wave by wave,
//! over the same memory. Per program compared it says whether the executor's memory equals
//! the converter chain's after the dispatch (two more columns in the table, a second list
//! in the summary: `SAME` is agreement by the console's rules as the executor has them). A
//! program whose two GPU runs differ is no evidence either way, and one the translated
//! program runs with title memory by address or host-computed user data is not compared
//! (the console program has neither). Where the
//! memories differ the executor runs again with what the chains do differently from the
//! console where the bench's made-up memory leads a program there: 32-bit denormals kept
//! (the console flushes them by the executor's default; the GPU does not), addresses
//! wrapping at 32 bits, dword accesses at odd bytes moved down to 4 bytes; and with the
//! float forms a GPU may compute in place of the console's (`v_rsq_f32` as a division by a
//! square root, `v_fma_f32` not fused, `v_mad_f32` fused, halves rounded toward zero); and, for a program whose threads
//! read or overwrite each other's stores, with all waves of the dispatch stepping together
//! in place of the executor's order of record (such a program's result depends on the order
//! its threads ran in, on the console as on the GPU). A verdict `SAME WITH ...` names
//! the ones it took, so a last-bit difference names its instruction family. What is left
//! is `ONLY ...` when every differing dword is a float result a few units in the last place
//! apart (with the families the program ran: `rsq`, `sqrt`, `sin/cos`...), a NaN of other
//! bits, or the tail of a store that ran past a view's end into the bench's next region;
//! `DIFFERENT, AND THE RESULT DEPENDS ON THE ORDER OF THE THREADS` when the executor saw
//! threads read or overwrite each other's stores; else `DIFFERENT`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer as _, MTLCommandBufferStatus, MTLCommandEncoder as _,
    MTLCommandQueue, MTLComputeCommandEncoder as _, MTLComputePipelineState, MTLDevice,
    MTLLibrary as _, MTLResourceOptions, MTLResourceUsage, MTLSize,
};
use victory_shader::emit::{MslConfig, translate_msl};
use xenora_shader_metal::reference::{self, Binding, Resource, View};
use xenora_shader_metal::{
    ArgumentKind, MetalShader, Options, RootViews, Stage, StageInfo, Translator, metal,
};

const SLOTS: usize = 512;
const REGION: usize = 32 << 10;
/// The translator's own root views, one after another in one buffer: the heap slots'
/// strides and addresses, the directory of title memory (empty: every access by address
/// finds no copy and is noted), and the notes of such accesses.
const STRIDES: usize = victory_shader::emit::SLOT_STRIDES_BYTES as usize;
const DIRECTORY: usize = victory_shader::emit::MEMORY_PAGES as usize * 8;
const FAULTS: usize = victory_shader::emit::MEMORY_FAULTS as usize * 4;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct Bench {
    device: metal::Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    data: Buffer,
    heap: Buffer,
    args: Buffer,
    own: Buffer,
    tables: Buffer,
    groups: usize,
}

fn bytes(b: &Buffer) -> &mut [u8] {
    // SAFETY: a shared buffer's contents, used by one thread while no command buffer runs.
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<u8>(), b.length()) }
}

impl Bench {
    fn fill(&self, seed: u64) {
        let mut x = seed | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for dword in bytes(&self.data).chunks_exact_mut(4) {
            let (kind, r) = (next() % 4, next());
            let v: u32 = match kind {
                0 | 1 => (r % 64) as u32,
                2 => ((r % 2001) as f32 / 500.0 - 2.0).to_bits(),
                _ => (r % 64) as u32 * 32,
            };
            dword.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// Runs `pipeline` over freshly filled memory; the memory afterwards.
    fn run(
        &self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        threads: [u32; 3],
        seed: u64,
    ) -> Result<(Vec<u8>, f64), String> {
        self.fill(seed);
        bytes(&self.own)[STRIDES + DIRECTORY..].fill(0);
        let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
        let encoder = commands.computeCommandEncoder().ok_or("no encoder")?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: buffers of this bench at their bind points; the sizes are the kernel's own.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.heap), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&self.heap), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&self.args), 0, 2);
        }
        encoder.useResource_usage(
            self.data.as_ref(),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        encoder.useResource_usage(self.heap.as_ref(), MTLResourceUsage::Read);
        encoder.useResource_usage(self.tables.as_ref(), MTLResourceUsage::Read);
        encoder.useResource_usage(
            self.own.as_ref(),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: self.groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads[0].max(1) as usize,
                height: threads[1].max(1) as usize,
                depth: threads[2].max(1) as usize,
            },
        );
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err(commands.error().map_or_else(
                || "the command buffer did not complete".to_owned(),
                |e| e.localizedDescription().to_string(),
            ));
        }
        let mut after = bytes(&self.data).to_vec();
        after.extend_from_slice(&bytes(&self.own)[STRIDES + DIRECTORY..]);
        // (with the time the GPU spent on it, in milliseconds)
        Ok((
            after,
            (commands.GPUEndTime() - commands.GPUStartTime()) * 1e3,
        ))
    }
}

/// What the reference executor is given for a program of the bench: every heap slot's region
/// as a resource, each table's views where the program looks for them, 64 in every user-data
/// dword that is a number, and the root views' regions by address.
fn reference_binding(
    program: &victory_shader::NativeProgram,
    converted: &MetalShader,
    before: &[u8],
) -> Result<Binding, String> {
    use victory_shader::{ResourceType, RootType};
    let mut b = Binding::default();
    for slot in 0..SLOTS {
        // (the last slot is the bench's empty one)
        let bytes = if slot == SLOTS - 1 {
            Vec::new()
        } else {
            before[slot * REGION..(slot + 1) * REGION].to_vec()
        };
        b.resources.push(Resource { bytes, format: 0 });
    }
    // What the translated program asks the host to compute is not something the console
    // program has: only the bias of a root view (the bench's 64, as every dword) is followed.
    let mut biased = Vec::new();
    for u in &converted.host.user_data {
        match u.root {
            RootType::Other(code) if code == victory_shader::emit::USER_VIEW_BIAS => {
                biased.push(u.slot)
            }
            RootType::Other(code) => {
                return Err(format!(
                    "the translated program reads host-computed user data ({code:#x}): title memory by address"
                ));
            }
            _ => {}
        }
    }
    // The bench's root views: buffers from the heap's end, in the order of the arguments.
    let mut regions = Vec::new();
    for e in &converted.arguments.entries {
        if let ArgumentKind::RootView { slot, .. } = e.kind
            && slot < 253
        {
            regions.push((slot, SLOTS - 2 - regions.len()));
        }
    }
    let words = program
        .layout
        .iter()
        .map(|p| usize::from(p.user_data) + p.sgprs.max(1) as usize)
        .max()
        .unwrap_or(0)
        .max(32);
    b.user_data = vec![64; words];
    for p in &program.layout {
        let at = usize::from(p.user_data);
        match p.root {
            RootType::Table => {
                // The chains read the view at heap index (64 + offset) / 32 whatever the
                // table; here each table has an address of its own, so that a slot two tables
                // name is read with each one's stride.
                b.user_data[at] = Binding::table(p.user_data) + 64;
                for slot in 0..SLOTS {
                    let dword = (32 * slot as u32).wrapping_sub(64) / 4;
                    let used = program
                        .used
                        .iter()
                        .filter(|u| {
                            u.root == RootType::Table
                                && u.user_data == p.user_data
                                && u.table_offset_dwords <= dword
                                && slot >= 2
                        })
                        .max_by_key(|u| u.table_offset_dwords);
                    // A constant buffer's rows are 16 bytes; a view no entry names has the
                    // bench's stride table's 4.
                    let stride = match used {
                        Some(u) if u.kind == ResourceType::Cbv => 16,
                        Some(u) => u.stride,
                        None => 4,
                    };
                    b.views.insert(
                        u64::from(Binding::table(p.user_data)) + 32 * slot as u64,
                        View {
                            resource: slot,
                            stride,
                        },
                    );
                }
            }
            RootType::Descriptor => {
                let region = regions
                    .iter()
                    .find(|r| r.0 == p.slot)
                    .ok_or_else(|| {
                        format!(
                            "root parameter {} is a view the converter's arguments do not list",
                            p.slot
                        )
                    })?
                    .1;
                let address =
                    Binding::address(region) + if biased.contains(&p.slot) { 64 } else { 0 };
                b.user_data[at] = address as u32;
                b.user_data[at + 1] = (address >> 32) as u32;
            }
            // (the translated program takes the heaps' bases as 0 and reads no user data for them)
            RootType::ResourceHeap | RootType::SamplerHeap => b.user_data[at] = 0,
            _ => {}
        }
    }
    // Views picked from the heap itself: slot by slot, with the bench's stride table's 4.
    for slot in 0..SLOTS {
        b.views.insert(
            32 * slot as u64,
            View {
                resource: slot,
                stride: 4,
            },
        );
    }
    Ok(b)
}

/// The dwords of the bench's data in which the executor's memory differs from `gpu`.
fn reference_differences(b: &Binding, gpu: &[u8]) -> Vec<usize> {
    let mut found = Vec::new();
    for (slot, r) in b.resources.iter().enumerate().take(SLOTS - 1) {
        let theirs = &gpu[slot * REGION..(slot + 1) * REGION];
        if r.bytes != theirs {
            found.extend(
                r.bytes
                    .chunks_exact(4)
                    .zip(theirs.chunks_exact(4))
                    .enumerate()
                    .filter(|(_, (x, y))| x != y)
                    .map(|(i, _)| slot * REGION / 4 + i),
            );
        }
    }
    found
}

/// The reference executor's verdict on a program whose GPU result is determined: a short
/// one for the summary and its detail. `gpu` is the converter chain's memory after the
/// dispatch, `direct` the direct chain's.
fn reference_verdict(
    container: &[u8],
    converted: &MetalShader,
    before: &[u8],
    gpu: &[u8],
    direct: &[u8],
    groups: usize,
) -> (String, String) {
    let program = match reference::program(container) {
        Ok(p) => p,
        Err(e) => return ("not run: no program".to_owned(), e),
    };
    if gpu[SLOTS * REGION..].iter().any(|&x| x != 0) {
        return (
            "not compared: the GPU program noted accesses by address".to_owned(),
            String::new(),
        );
    }
    // The settings by which the chains differ from the console: bit 0 denormals kept, bit 1
    // addresses wrapping, bit 2 dword accesses moved down to 4 bytes, bits 3-6 the float
    // forms (`reference::RSQ_AS_DIVISION`, `FMA_NOT_FUSED`, `MAD_FUSED`,
    // `HALVES_TOWARD_ZERO`), bit 7 all waves stepping together.
    let first_run = std::cell::Cell::new(30_000_000u64);
    // (`XSM_DIFF_REF_BASE=<bits>`: these settings turned around in every run, to see what
    // the comparison makes of one of them: 1 starts from denormals kept)
    let base: u32 = std::env::var("XSM_DIFF_REF_BASE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let run = |chain: u32| -> Result<(Binding, reference::Report), String> {
        let chain = chain ^ base;
        let mut binding = reference_binding(&program, converted, before)?;
        // (a program that does not end here in this many instructions is given up: the
        // chains leave a loop after 2^20 rounds, the executor does not)
        let options = reference::Options {
            float_mode: if chain & 1 != 0 { 0xF0 } else { 0xC0 },
            wrap32: chain & 2 != 0,
            align_dwords: chain & 4 != 0,
            float_forms: (chain >> 3 & 15) as u8,
            together: chain & 128 != 0,
            max_instructions: first_run.get(),
        };
        let report = reference::run_bound(&program, &mut binding, [groups as u32, 1, 1], &options)?;
        Ok((binding, report))
    };
    let first = run(0);
    if let Ok((_, report)) = &first {
        // (the other settings' runs get a few times what the first one took)
        first_run.set(4 * report.instructions + 100_000);
    }
    let (binding, report) = match first {
        Ok(r) => r,
        Err(e) if e.contains("host-computed") => {
            return ("not compared: host-computed user data".to_owned(), e);
        }
        Err(e) if e.contains("not implemented") => {
            return ("not run: an instruction not implemented".to_owned(), e);
        }
        Err(e) if e.contains("no end within") => {
            return ("not run: no end in 30 million instructions".to_owned(), e);
        }
        Err(e) => return ("not run: refused".to_owned(), e),
    };
    let differing = reference_differences(&binding, gpu);
    let describe = |report: &reference::Report| {
        let families: Vec<String> = report
            .float_ops
            .iter()
            .map(|(k, n)| format!("{k} {n}"))
            .collect();
        format!(
            "{} instructions; float families: {}; denormals {}; halves {}; atomics {}; racy stores {}; loads of other threads' stores {}; out of range {}; wrapped {}; odd bytes {}",
            report.instructions,
            if families.is_empty() {
                "none".to_owned()
            } else {
                families.join(", ")
            },
            report.denormals,
            report.halves,
            report.atomics,
            report.racy_stores,
            report.cross_thread_loads,
            report.out_of_range.iter().sum::<u64>(),
            report.wrapped,
            report.unaligned,
        )
    };
    let notes = describe(&report);
    if differing.is_empty() {
        let touched = gpu[..SLOTS * REGION]
            .chunks_exact(4)
            .zip(before.chunks_exact(4))
            .filter(|(x, y)| x != y)
            .count();
        let verdict = if touched == 0 {
            "same, but the program changed no memory"
        } else {
            "SAME"
        };
        return (
            verdict.to_owned(),
            format!("{touched} dwords written; {notes}"),
        );
    }
    // The chains' settings, the fewest first: one of these runs may be what the GPU did.
    // The run nearest to the GPU's memory is the one shown below.
    let names = [
        "DENORMALS KEPT",
        "ADDRESSES WRAPPING",
        "ODD BYTES MOVED DOWN",
        "RSQ AS 1/SQRT",
        "FMA NOT FUSED",
        "MAD FUSED",
        "HALVES TOWARD ZERO",
        "ALL WAVES STEPPING TOGETHER",
    ];
    let named = |chain: u32| {
        (0..8)
            .filter(|k| chain >> k & 1 != 0)
            .map(|k| names[k])
            .collect::<Vec<_>>()
            .join(", ")
    };
    // (only the settings the first run shows the program can tell apart)
    let applies = [
        report.denormals != 0,
        report.wrapped != 0,
        report.unaligned != 0,
        report.float_ops.contains_key("rsq"),
        report.float_ops.contains_key("fma"),
        report.float_ops.contains_key("mad"),
        report.halves != 0,
        report.racy_stores != 0 || report.cross_thread_loads != 0,
    ];
    let can: u32 = (0..8).filter(|&k| applies[k]).map(|k| 1 << k).sum();
    // (at most 48 more runs: the single settings and pairs come first)
    let mut order: Vec<u32> = (1..256).filter(|c| c & !can == 0).collect();
    order.sort_by_key(|c: &u32| c.count_ones());
    order.truncate(48);
    let mut nearest = (0u32, binding, report, differing);
    for chain in order {
        let Ok((other, other_report)) = run(chain) else {
            continue;
        };
        let left = reference_differences(&other, gpu);
        if left.is_empty() {
            return (
                format!("SAME WITH {}", named(chain)),
                format!(
                    "{} dwords differ by the console's rules; {notes}",
                    nearest.3.len()
                ),
            );
        }
        if left.len() < nearest.3.len() {
            nearest = (chain, other, other_report, left);
        }
    }
    let (chain, binding, report, differing) = nearest;
    let notes = if chain == 0 {
        notes
    } else {
        format!("nearest with {}: {}", named(chain), describe(&report))
    };
    let word = |m: &[u8], i: usize| u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap());
    let mine = |i: usize| word(&binding.resources[4 * i / REGION].bytes, i % (REGION / 4));
    // Float results a few units in the last place apart: as one 32-bit float, or as two
    // halves (16-bit floats packed in a dword), each equal, that near, or both NaN. Two NaNs
    // that differ in sign or payload count apart: what a NaN's bits are after an operation
    // is the machine's own business.
    let nan16 = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
    let near16 = |p: u32, q: u32| (p ^ q) & 0x8000 == 0 && (p & 0x7FFF).abs_diff(q & 0x7FFF) <= 8;
    let soft16 = |p: u32, q: u32| near16(p, q) || nan16(p) && nan16(q);
    let nans = |i: usize| {
        let (a, b) = (mine(i), word(gpu, i));
        f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
            || (nan16(a >> 16) && nan16(b >> 16) || nan16(a & 0xFFFF) && nan16(b & 0xFFFF))
                && soft16(a >> 16, b >> 16)
                && soft16(a & 0xFFFF, b & 0xFFFF)
    };
    let close = |i: usize| {
        let (a, b) = (mine(i), word(gpu, i));
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        // (normal numbers of one sign, at most 64 steps apart: small integers are neither)
        let whole = x.is_normal() && y.is_normal() && (a ^ b) >> 31 == 0 && a.abs_diff(b) <= 64;
        !nans(i) && (whole || near16(a & 0xFFFF, b & 0xFFFF) && near16(a >> 16, b >> 16))
    };
    // A store of several dwords that begins in a view and ends past it: the executor drops
    // the dwords past the end, the GPU chain puts them in the bench's next region. Seen as
    // one of the first dwords of a slot the executor left alone, after accesses out of range
    // in the slot before.
    let spilled = |i: usize| {
        let (slot, at) = (4 * i / REGION, i % (REGION / 4));
        at < 3
            && slot > 0
            && mine(i) == word(before, i)
            && report.out_of_range.get(slot - 1).is_some_and(|&n| n != 0)
    };
    // (the dwords that are none of these come first in what is shown)
    let mut differing = differing;
    differing.sort_by_key(|&i| close(i) || nans(i) || spilled(i));
    let show: Vec<String> = differing
        .iter()
        .take(4)
        .map(|&i| {
            format!(
                "slot {} +{:#x}: {:#x} (before {:#x}) against the GPU's {:#x}",
                4 * i / REGION,
                4 * i % REGION,
                mine(i),
                word(before, i),
                word(gpu, i)
            )
        })
        .collect();
    let count = |f: &dyn Fn(usize) -> bool| differing.iter().filter(|&&i| f(i)).count();
    let (near, payloads, past) = (
        count(&close),
        count(&nans),
        count(&|i| spilled(i) && !close(i) && !nans(i)),
    );
    let detail = format!(
        "{} dwords ({near} a few last-place units apart, {payloads} NaNs of other bits, {past} past a view's end); {}; {notes}",
        differing.len(),
        show.join("; ")
    );
    // (where the two chains differ, the executor may side with the other one)
    if gpu != direct && reference_differences(&binding, direct).is_empty() {
        let with = if chain == 0 {
            String::new()
        } else {
            format!(" WITH {}", named(chain))
        };
        return (
            format!("SAME AS THE DIRECT CHAIN{with} (the two chains differ)"),
            detail,
        );
    }
    if near + payloads + past == differing.len()
        && (near == 0 || !report.float_ops.is_empty() || report.halves != 0)
    {
        let kinds: Vec<&str> = [
            (near, "FLOAT LAST BITS"),
            (payloads, "NaN BITS"),
            (past, "STORES PAST A VIEW'S END"),
        ]
        .iter()
        .filter(|k| k.0 != 0)
        .map(|k| k.1)
        .collect();
        let with = if chain == 0 {
            String::new()
        } else {
            format!(" WITH {}", named(chain))
        };
        let families = if near == 0 {
            String::new()
        } else {
            format!(
                " ({})",
                report
                    .float_ops
                    .keys()
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        return (format!("ONLY {}{families}{with}", kinds.join(", ")), detail);
    }
    // A program whose threads read or overwrite each other's stores has no one result.
    if report.racy_stores != 0 || report.cross_thread_loads != 0 {
        return (
            "DIFFERENT, AND THE RESULT DEPENDS ON THE ORDER OF THE THREADS".to_owned(),
            detail,
        );
    }
    ("DIFFERENT".to_owned(), detail)
}

fn main() {
    let mut it = std::env::args().skip(1);
    let mut inputs: Vec<PathBuf> = Vec::new();
    let (mut cache, mut only, mut out) = (None, None::<String>, None);
    let (mut limit, mut groups) = (usize::MAX, 2usize);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} takes a value"));
        match a.as_str() {
            "--cache" => cache = Some(PathBuf::from(value("--cache"))),
            "--only" => only = Some(value("--only")),
            "--out" => out = Some(PathBuf::from(value("--out"))),
            "--limit" => limit = value("--limit").parse().expect("--limit takes a number"),
            "--groups" => groups = value("--groups").parse().expect("--groups takes a number"),
            other if other.starts_with("--") => panic!("unknown option {other}"),
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for input in &inputs {
        let list: Vec<PathBuf> = if input.is_dir() {
            let dir = if input.join("shaders").is_dir() {
                input.join("shaders")
            } else {
                input.clone()
            };
            let mut l: Vec<PathBuf> = std::fs::read_dir(&dir)
                .expect("the capture's shaders")
                .filter_map(|e| Some(e.ok()?.path()))
                .collect();
            l.sort();
            l
        } else {
            vec![input.clone()]
        };
        for path in list {
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let Some(hash) = name.strip_suffix(".compute.dxbc") else {
                continue;
            };
            if only.as_ref().is_none_or(|o| hash.starts_with(o.as_str())) {
                files.push((hash.to_owned(), path));
            }
        }
    }
    files.truncate(limit);
    if files.is_empty() {
        eprintln!("usage: xsm-diff <capture dir | compute containers...> [options]");
        std::process::exit(2);
    }
    let mut options = Options {
        root_views: RootViews::Tables,
        ..Options::default()
    };
    options.convert.compatibility_flags = 1;
    // A view index past the bench's heap reads its last slot, which is empty.
    victory_shader::emit::set_view_heap_limit(SLOTS as u32 - 1);
    let translator = Translator::with_cache(options, cache).expect("the converter");
    // (`XSM_DIFF_AIR=1`: the direct chain's AIR form instead of its source form)
    let air = std::env::var("XSM_DIFF_AIR").is_ok_and(|v| v == "1");
    let config = MslConfig {
        bounds_check: true,
        root_views_tables: true,
        air,
        ..MslConfig::default()
    };
    let device = metal::system_default_device().expect("a Metal device");
    let shared = MTLResourceOptions::StorageModeShared;
    let bench = Bench {
        queue: device.newCommandQueue().expect("a command queue"),
        data: device
            .newBufferWithLength_options(SLOTS * REGION, shared)
            .expect("the data"),
        heap: device
            .newBufferWithLength_options(SLOTS * 24, shared)
            .expect("the heap"),
        args: device
            .newBufferWithLength_options(16 << 10, shared)
            .expect("the arguments"),
        own: device
            .newBufferWithLength_options(STRIDES + DIRECTORY + FAULTS, shared)
            .expect("the translator's own views"),
        tables: device
            .newBufferWithLength_options(64 * 24, shared)
            .expect("the root views' tables"),
        device,
        groups,
    };
    for (i, entry) in bytes(&bench.heap).chunks_exact_mut(24).enumerate() {
        entry[..8].copy_from_slice(&(bench.data.gpuAddress() + (i * REGION) as u64).to_le_bytes());
        entry[8..16].fill(0);
        entry[16..].copy_from_slice(&(REGION as u64).to_le_bytes());
        if i == SLOTS - 1 {
            entry.fill(0);
        }
    }
    // Every slot's buffer view has elements of four bytes; no slot has a title address.
    bytes(&bench.own).fill(0);
    for dword in bytes(&bench.own)[..SLOTS * 4].chunks_exact_mut(4) {
        dword.copy_from_slice(&4u32.to_le_bytes());
    }

    // (`XSM_DIFF_REF=1`: the CPU reference executor's verdict beside each comparison)
    let with_reference = std::env::var("XSM_DIFF_REF").is_ok_and(|v| v == "1");
    // The executor's verdict on the program being worked on, for the row `note` writes.
    let reference_said: std::cell::RefCell<Option<(String, String)>> =
        std::cell::RefCell::new(None);
    let mut reference_counts: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut counts: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut rows = String::from(if with_reference {
        "hash\tresult\tdetail\treference\treference detail\n"
    } else {
        "hash\tresult\tdetail\n"
    });
    let mut note = |hash: &str, result: &str, detail: String| {
        let e = counts
            .entry(result.to_owned())
            .or_insert((0, hash.to_owned()));
        e.0 += 1;
        let short = |text: &str, most: usize| {
            text.replace(['\n', '\t'], " ")
                .chars()
                .take(most)
                .collect::<String>()
        };
        rows.push_str(&format!("{hash}\t{result}\t{}", short(&detail, 300)));
        if with_reference {
            let (verdict, detail) = reference_said.borrow_mut().take().unwrap_or_default();
            if !verdict.is_empty() {
                reference_counts
                    .entry(verdict.clone())
                    .or_insert((0, hash.to_owned()))
                    .0 += 1;
            }
            rows.push_str(&format!("\t{verdict}\t{}", short(&detail, 700)));
        }
        rows.push('\n');
    };
    let mut lost = false;
    for (n, (hash, path)) in files.iter().enumerate() {
        if n % 200 == 0 && n > 0 {
            eprintln!("{n} of {}", files.len());
        }
        if lost {
            note(hash, "not run: the GPU refused further work", String::new());
            continue;
        }
        let container = std::fs::read(path).expect("the container");
        objc2::rc::autoreleasepool(|_| {
            let direct = match std::panic::catch_unwind(|| translate_msl(&container, &config)) {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => return note(hash, "skipped: no MSL form", e.to_string()),
                Err(_) => {
                    return note(
                        hash,
                        "skipped: no MSL form",
                        "the translator panicked".to_owned(),
                    );
                }
            };
            let (host, direct) = direct;
            let _ = &host;
            // (each macro is named once where the source defines it)
            if direct.source.matches("_TEX(").count() > 1
                || direct.source.matches("_SMP(").count() > 1
                || direct.source.contains("_ab.ss")
                || direct.source.contains("%struct._")
            {
                return note(hash, "skipped: textures or samplers", String::new());
            }
            let converted = match translator.translate(&container, Stage::Compute, None) {
                Ok(c) => c,
                Err(e) => return note(hash, "skipped: the converter chain has none", e.category()),
            };
            let StageInfo::Compute { threads } = converted.reflection.stage else {
                return note(hash, "skipped: not a compute program", String::new());
            };
            // One argument buffer for both: their layouts are the root signature's.
            let layout: Vec<(u32, u64)> = converted
                .arguments
                .entries
                .iter()
                .map(|e| (e.offset, u64::from(e.size)))
                .collect();
            let direct_layout: Vec<(u32, u64)> =
                direct.root_locations.iter().map(|l| (l.3, l.4)).collect();
            if layout != direct_layout {
                return note(
                    hash,
                    "DIFFERENT ARGUMENT LAYOUT",
                    format!("{layout:?} against {direct_layout:?}"),
                );
            }
            let args = bytes(&bench.args);
            args.fill(0);
            let mut view = 0usize;
            for e in &converted.arguments.entries {
                let at = e.offset as usize;
                match e.kind {
                    ArgumentKind::UserData { dwords } => {
                        for k in 0..dwords as usize {
                            args[at + 4 * k..at + 4 * k + 4].copy_from_slice(&64u32.to_le_bytes());
                        }
                    }
                    ArgumentKind::RootView { slot: 255, .. } => {
                        args[at..at + 8].copy_from_slice(&bench.own.gpuAddress().to_le_bytes())
                    }
                    ArgumentKind::RootView { slot: 254, .. } => args[at..at + 8]
                        .copy_from_slice(&(bench.own.gpuAddress() + STRIDES as u64).to_le_bytes()),
                    ArgumentKind::RootView { slot: 253, .. } => args[at..at + 8].copy_from_slice(
                        &(bench.own.gpuAddress() + (STRIDES + DIRECTORY) as u64).to_le_bytes(),
                    ),
                    ArgumentKind::RootView { table, .. } => {
                        // (buffers from the heap's end: tables index its start)
                        let slot = SLOTS - 2 - view;
                        let memory = bench.data.gpuAddress() + (slot * REGION) as u64;
                        let entry = &mut bytes(&bench.tables)[view * 24..view * 24 + 24];
                        entry[..8].copy_from_slice(&memory.to_le_bytes());
                        entry[8..16].fill(0);
                        entry[16..].copy_from_slice(&(REGION as u64).to_le_bytes());
                        let address = if table {
                            bench.tables.gpuAddress() + (view * 24) as u64
                        } else {
                            memory
                        };
                        view += 1;
                        args[at..at + 8].copy_from_slice(&address.to_le_bytes());
                    }
                    _ => {}
                }
            }
            let reference = match metal::Function::new(&bench.device, &converted)
                .and_then(|f| metal::compute_pipeline(&bench.device, &f))
            {
                Ok(p) => p,
                Err(e) => {
                    return note(
                        hash,
                        "skipped: the converter's function makes no pipeline",
                        e,
                    );
                }
            };
            // `XSM_DIFF_SOURCES=<dir>`: `<hash>.compute.metal` there in place of the emitter's
            // source (to try a change by hand); `XSM_DIFF_MATH=fast`: compiled with fast math.
            let source = std::env::var_os("XSM_DIFF_SOURCES")
                .and_then(|d| {
                    std::fs::read_to_string(PathBuf::from(d).join(format!("{hash}.compute.metal")))
                        .ok()
                })
                .unwrap_or_else(|| direct.source.clone());
            // `XSM_DIFF_LIBS=<dir>`: `<hash>.compute.metallib` there in place of compiling the
            // source (a library the metal compiler made with other settings).
            let made_ahead = std::env::var_os("XSM_DIFF_LIBS").and_then(|d| {
                std::fs::read(PathBuf::from(d).join(format!("{hash}.compute.metallib"))).ok()
            });
            let made_ahead = match made_ahead {
                None if air => match xenora_shader_metal::msl::compiler()
                    .ok_or_else(|| "no Metal toolchain".to_owned())
                    .and_then(|c| xenora_shader_metal::msl::assemble(c, &source))
                {
                    Ok(bytes) => Some(bytes),
                    Err(e) => return note(hash, "MSL DOES NOT COMPILE OR MAKE A PIPELINE", e),
                },
                other => other,
            };
            let library = if let Some(bytes) = made_ahead {
                use objc2_metal::MTLDevice as _;
                bench
                    .device
                    .newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&bytes))
                    .map_err(|e| e.localizedDescription().to_string())
            } else if std::env::var("XSM_DIFF_MATH").is_ok_and(|v| v == "fast") {
                use objc2_metal::MTLDevice as _;
                let o = objc2_metal::MTLCompileOptions::new();
                o.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version3_1);
                bench
                    .device
                    .newLibraryWithSource_options_error(
                        &objc2_foundation::NSString::from_str(&source),
                        Some(&o),
                    )
                    .map_err(|e| e.localizedDescription().to_string())
            } else {
                metal::Function::library_from_source(&bench.device, &source)
            };
            let made = library.and_then(|library| {
                let function = library
                    .newFunctionWithName(&objc2_foundation::NSString::from_str(
                        victory_shader::emit::MSL_ENTRY,
                    ))
                    .ok_or("no function")?;
                bench
                    .device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| e.localizedDescription().to_string())
            });
            let ours = match made {
                Ok(p) => p,
                Err(e) => return note(hash, "MSL DOES NOT COMPILE OR MAKE A PIPELINE", e),
            };
            // (`XSM_DIFF_SEED=<n>`: the memory the n-th program of a whole run finds, for one program run alone)
            let n = std::env::var("XSM_DIFF_SEED")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(n);
            let seed = 0x9e37_79b9_7f4a_7c15 ^ (n as u64) << 8;
            let before = {
                bench.fill(seed);
                // (with the notes of accesses by address, empty before a run)
                let mut all = bytes(&bench.data).to_vec();
                all.resize(all.len() + FAULTS, 0);
                all
            };
            let ran = |p: &ProtocolObject<dyn MTLComputePipelineState>| bench.run(p, threads, seed);
            let (a, b, c, times) = match (ran(&reference), ran(&reference), ran(&ours)) {
                (Ok(a), Ok(b), Ok(c)) => {
                    // (once more each for the times: the first run of a pipeline pays for its start)
                    // (the least of three each, turn about: one sample of a short pass is mostly noise)
                    let mut again = (f64::MAX, f64::MAX);
                    for _ in 0..3 {
                        again.0 = again.0.min(ran(&reference).map_or(f64::MAX, |r| r.1));
                        again.1 = again.1.min(ran(&ours).map_or(f64::MAX, |r| r.1));
                    }
                    (
                        a.0,
                        b.0,
                        c.0,
                        format!("GPU ms: converter {:.3}, direct {:.3}", again.0, again.1),
                    )
                }
                (a, b, c) => {
                    let text = [a.err(), b.err(), c.err()]
                        .into_iter()
                        .flatten()
                        .next()
                        .unwrap_or_default();
                    lost = text.contains("ignored") || text.contains("lost");
                    return note(hash, "GPU ERROR", text);
                }
            };
            if with_reference {
                *reference_said.borrow_mut() = Some(if a != b {
                    (
                        "no evidence: the GPU's two runs differ".to_owned(),
                        String::new(),
                    )
                } else {
                    reference_verdict(&container, &converted, &before, &a, &c, bench.groups)
                });
            }
            if a != b {
                return note(
                    hash,
                    "not compared: the converter's own two runs differ",
                    String::new(),
                );
            }
            if a == c {
                let touched = a
                    .chunks_exact(4)
                    .zip(before.chunks_exact(4))
                    .filter(|(x, y)| x != y)
                    .count();
                return note(
                    hash,
                    if touched == 0 {
                        "same, but the program changed no memory"
                    } else {
                        "SAME"
                    },
                    format!("{touched} dwords written; {times}"),
                );
            }
            let differing: Vec<usize> = a
                .chunks_exact(4)
                .zip(c.chunks_exact(4))
                .enumerate()
                .filter(|(_, (x, y))| x != y)
                .map(|(i, _)| i)
                .collect();
            let show: Vec<String> = differing
                .iter()
                .take(4)
                .map(|&i| {
                    let w = |m: &[u8]| u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap());
                    format!(
                        "slot {} +{:#x}: {:#x} (before {:#x}) against {:#x}",
                        4 * i / REGION,
                        4 * i % REGION,
                        w(&a),
                        w(&before),
                        w(&c)
                    )
                })
                .collect();
            note(
                hash,
                "DIFFERENT",
                format!("{} dwords; {}", differing.len(), show.join("; ")),
            );
        });
    }
    let mut text = format!(
        "compute programs of {} run both ways ({} thread groups each)\n\n",
        inputs[0].display(),
        groups
    );
    for (result, (count, example)) in &counts {
        text.push_str(&format!("{count:>6}  {result}  [{example}]\n"));
    }
    if with_reference {
        text.push_str("\nthe CPU reference executor against the converter chain's memory, per program run\n\n");
        for (verdict, (count, example)) in &reference_counts {
            text.push_str(&format!("{count:>6}  {verdict}  [{example}]\n"));
        }
    }
    print!("{text}");
    if let Some(path) = out {
        std::fs::write(&path, rows).expect("the results file");
        std::fs::write(path.with_extension("summary.txt"), text).expect("the summary");
    }
}
