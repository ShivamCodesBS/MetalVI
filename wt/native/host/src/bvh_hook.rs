//! The title's calls into its structure builder (`XboxBvhBuilder.dll`, a bundled guest
//! module), seen on their way in: each build, rehydration, copy and post-build query names
//! the memory the builder's GPU stages will write (destination, scratch, post-build
//! information) and read (an update's or a copy's source). Their exact sizes come from the
//! builder itself: its own `GetRaytracingAccelerationStructurePrebuildInfo` is called on the
//! build's inputs. What is learnt goes to the GPU backend ([`RECORD`]), which lets the
//! builder's stages write there and nowhere else. The call then goes on to the builder
//! unchanged.
//!
//! Layouts (d3d12.h, and `ValidateRehydrateAccelerationStructureBuildDesc`'s reads in the
//! dll): a build description is `Dest u64 @0, Inputs @8 (Type u32, Flags u32, NumDescs u32 @0x10,
//! DescsLayout u32 @0x14, pointer @0x18), Source u64 @0x20, Scratch u64 @0x28`, 48 bytes; the
//! prebuild information is three u64 (result max size, scratch size, update scratch size);
//! a post-build information description is `DestBuffer u64, InfoType u32` (16 bytes).

use std::sync::{Mutex, OnceLock};

/// The GPU backend's recorder: (range kind: 0 destination, 1 scratch, 2 source, 3
/// post-build information; first byte; length).
pub static RECORD: OnceLock<fn(u32, u64, u64)> = OnceLock::new();

#[derive(Clone, Copy, PartialEq)]
enum Export {
    Build,
    BuildBatched2,
    RehydrateBatched,
    Rehydrate,
    Copy,
}

struct Hooked {
    stub: usize,
    export: Export,
    target: usize,
}

static HOOKED: Mutex<Vec<Hooked>> = Mutex::new(Vec::new());
static PREBUILD: OnceLock<usize> = OnceLock::new();
pub const PREBUILD_EXPORT: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";

fn export_of(name: &str) -> Option<Export> {
    Some(
        if name.starts_with("?BuildRaytracingAccelerationStructureBatched2X@") {
            Export::BuildBatched2
        } else if name.starts_with("?BuildRaytracingAccelerationStructure@") {
            Export::Build
        } else if name.starts_with("?RehydrateRaytracingAccelerationStructureBatched") {
            Export::RehydrateBatched
        } else if name.starts_with("?RehydrateRaytracingAccelerationStructureX@") {
            Export::Rehydrate
        } else if name.starts_with("?CopyRaytracingAccelerationStructure@") {
            Export::Copy
        } else {
            return None;
        },
    )
}

/// For `module::resolve`: an import of `dll!name` bound to the guest address `target`
/// becomes a hook in front of it, when it is one of the builder's calls and a recorder is
/// set; `prebuild` is the builder's prebuild-information export.
pub fn wrap(dll: &str, name: &str, target: usize, prebuild: Option<usize>) -> Option<usize> {
    if dll != "xboxbvhbuilder.dll" || RECORD.get().is_none() {
        return None;
    }
    let export = export_of(name)?;
    if let Some(p) = prebuild {
        let _ = PREBUILD.set(p);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let stub = crate::guest::stub_unique(marshal);
        HOOKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Hooked {
                stub,
                export,
                target,
            });
        eprintln!(
            "[xhost] structure builder: {name} hooked (its ranges recorded for the GPU backend)"
        );
        Some(stub)
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = (export, target);
        None
    }
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`'s size.
const BATCHED2_STRIDE: u64 = 80;

fn read64(at: u64) -> u64 {
    // SAFETY: guest memory the title passed the builder; a read the builder makes too.
    unsafe { (at as *const u64).read_unaligned() }
}

fn read32(at: u64) -> u32 {
    // SAFETY: as `read64`.
    unsafe { (at as *const u32).read_unaligned() }
}

/// The builder's own sizes for a build's inputs: (result max, scratch, update scratch).
fn prebuild(this: u64, inputs: u64, stream: u64) -> Option<[u64; 3]> {
    let at = *PREBUILD.get()?;
    let mut info = [0u64; 3];
    // SAFETY: the builder's export (this, inputs, stream description: none, out), on the
    // thread that is calling the builder, with the builder's own object.
    unsafe { crate::guest::call(at, &[this, inputs, stream, info.as_mut_ptr() as u64]) };
    Some(info)
}

/// The ranges of one build description at `desc`.
/// A build's inputs, recorded as read-only ranges so the stages that read them
/// (LoadInstances, LoadTriangles) have them mapped before they run, not learnt from
/// faults after (a build runs once: its first and only dispatch read zeros, run wa10).
/// Inputs @8: Type u32 (0 top level, 1 bottom level), Flags, NumDescs @0x10, DescsLayout
/// @0x14 (0 array, 1 array of pointers), pointer @0x18. A top level's pointer is the
/// instance descriptions (64 bytes each); a bottom level's, geometry descriptions of 56
/// bytes: Type @0 (0 triangles), Transform3x4 @8, IndexFormat @16, VertexFormat @20,
/// IndexCount @24, VertexCount @28, IndexBuffer @32, VertexBuffer start @40, stride @48;
/// for procedural geometry (type 1) AABBs: count @8, start @16, stride @24.
fn record_inputs(record: fn(u32, u64, u64), inputs: u64) {
    let (kind, n, layout, at) = (
        read32(inputs),
        u64::from(read32(inputs + 8)),
        read32(inputs + 12),
        read64(inputs + 16),
    );
    if at == 0 || n == 0 {
        return;
    }
    let n = n.min(1 << 20);
    if kind == 0 {
        if layout == 0 {
            record(2, at, n * 64);
        } else {
            record(2, at, n * 8);
            for i in 0..n.min(1 << 16) {
                record(2, read64(at + i * 8), 64);
            }
        }
        return;
    }
    for i in 0..n.min(1 << 16) {
        let g = if layout == 0 {
            at + i * 56
        } else {
            read64(at + i * 8)
        };
        if g == 0 {
            continue;
        }
        if read32(g) == 0 {
            let (index_format, index_count, vertex_count) = (
                read32(g + 16),
                u64::from(read32(g + 24)),
                u64::from(read32(g + 28)),
            );
            let (transform, index, vertex, stride) = (
                read64(g + 8),
                read64(g + 32),
                read64(g + 40),
                read64(g + 48),
            );
            // (DXGI R16_UINT 57, R32_UINT 42; none: 0.)
            let index_bytes = match index_format {
                57 => 2,
                42 => 4,
                _ => 0,
            };
            record(2, transform, 48);
            record(2, index, index_count * index_bytes);
            record(2, vertex, vertex_count * stride.max(1));
        } else {
            let (count, start, stride) = (read64(g + 8), read64(g + 16), read64(g + 24));
            record(2, start, count.min(1 << 24) * stride.max(1));
        }
    }
}

fn record_desc(record: fn(u32, u64, u64), this: u64, desc: u64, stream: u64) {
    let (dest, inputs, source, scratch) = (
        read64(desc),
        desc + 8,
        read64(desc + 0x20),
        read64(desc + 0x28),
    );
    record_inputs(record, inputs);
    let update = read32(desc + 12) & 0x20 != 0;
    match prebuild(this, inputs, stream) {
        Some([result, scratch_size, update_scratch]) if result != 0 => {
            record(0, dest, result);
            record(
                1,
                scratch,
                if update { update_scratch } else { scratch_size },
            );
            if update && source != 0 && source != dest {
                record(2, source, result);
            }
        }
        _ => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "[xhost] structure builder: no prebuild size for a build at {dest:#x}: not recorded"
                );
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn marshal(frame: &mut crate::guest::Frame) {
    let found = HOOKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|h| h.stub == frame.stub)
        .map(|h| (h.export, h.target));
    let Some((export, target)) = found else {
        eprintln!(
            "[xhost] structure builder hook {:#x} has no record",
            frame.stub
        );
        std::process::abort();
    };
    // SAFETY: the frame of the call the title made (five arguments at most).
    let args: Vec<u64> = (0..5).map(|i| unsafe { frame.int(i) }).collect();
    if let Some(&record) = RECORD.get() {
        let this = args[0];
        match export {
            // (this, list, desc, post-build count, post-build descs)
            Export::Build => {
                record_desc(record, this, args[2], 0);
                for i in 0..args[3].min(64) {
                    let post = args[4] + i * 16;
                    record(3, read64(post), 16);
                }
            }
            // (this, list, count, descs[, ...]): 48-byte descriptions.
            Export::RehydrateBatched => {
                for i in 0..args[2].min(1 << 16) {
                    record_desc(record, this, args[3] + i * 48, 0);
                }
            }
            // (this, device, desc)
            Export::Rehydrate => record_desc(record, this, args[2], 0),
            // (this, list, dest, source, mode): the destination as large as the source's
            // header says (`totalSizeIn64BNodes`, a finished structure); compaction (mode 1)
            // writes no more than that.
            Export::Copy => {
                let size = u64::from(read32(args[3] + 4)) * 64;
                if size != 0 && size <= 256 << 20 {
                    record(0, args[2], size);
                    record(2, args[3], size);
                }
            }
            // (this, list, count, descs): 80-byte `..._BATCHED_DESC2` (GDK d3d12_xs.h; the dll
            // steps `index * 5 * 16` and reads the post-build count at +0x30 and descriptions at
            // +0x38): the build description @0, post-build count @0x30, descriptions @0x38, the
            // XDXR stream description @0x40 (its options change the sizes: passed to prebuild).
            Export::BuildBatched2 => {
                for i in 0..args[2].min(1 << 16) {
                    let d = args[3] + i * BATCHED2_STRIDE;
                    record_desc(record, this, d, d + 0x40);
                    let (n, posts) = (u64::from(read32(d + 0x30)), read64(d + 0x38));
                    for k in 0..n.min(64) {
                        record(3, read64(posts + k * 16), 16);
                    }
                }
            }
        }
    }
    let count = match export {
        Export::Build | Export::Copy => 5,
        Export::RehydrateBatched | Export::BuildBatched2 => 5,
        Export::Rehydrate => 3,
    };
    // SAFETY: the builder's export, with the arguments the title passed it.
    let result = unsafe { crate::guest::call(target, &args[..count]) };
    frame.set_rax(result);
}
