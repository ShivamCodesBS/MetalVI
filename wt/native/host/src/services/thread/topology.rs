//! Processor topology, affinity and CPU feature queries.
//!
//! Must agree with `teb::LOGICAL_PROCESSORS` (16) and `teb::PHYSICAL_CORES` (8): one
//! processor group, SMT sibling pairs (0,1), (2,3), ..., two 4-core CCXs (Zen 2).
//! Affinity is advisory: stored and reported, never applied.

use std::sync::atomic::Ordering;

use super::{ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, thread_or_err};
use crate::registry::Registry;
use crate::teb;

pub const ALL_PROCESSORS: u64 = (1u64 << teb::LOGICAL_PROCESSORS) - 1;
const THREADS_PER_CORE: u32 = teb::LOGICAL_PROCESSORS / teb::PHYSICAL_CORES;
const CORES_PER_CCX: u32 = 4;

/// Active processor mask for the currently configured `teb::logical_processors()`.
#[inline]
pub fn all_processors() -> u64 {
    (1u64 << teb::logical_processors()) - 1
}

const ENTRY_SIZE: usize = 32;
const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_CACHE: u32 = 2;
const RELATION_PROCESSOR_PACKAGE: u32 = 3;
const CACHE_UNIFIED: u32 = 0;
const CACHE_INSTRUCTION: u32 = 1;
const CACHE_DATA: u32 = 2;
const LTP_PC_SMT: u8 = 1;

/// One SYSTEM_LOGICAL_PROCESSOR_INFORMATION (x64 layout: mask @0, relationship @8, union @16).
#[derive(Clone, Copy)]
enum Info {
    Core(u64),
    Cache {
        mask: u64,
        level: u8,
        assoc: u8,
        size: u32,
        kind: u32,
    },
    Package(u64),
    Numa(u64, u32),
}

impl Info {
    fn encode(self) -> [u8; ENTRY_SIZE] {
        let mut b = [0u8; ENTRY_SIZE];
        let (mask, rel) = match self {
            Info::Core(m) => {
                b[16] = if THREADS_PER_CORE > 1 { LTP_PC_SMT } else { 0 };
                (m, RELATION_PROCESSOR_CORE)
            }
            Info::Cache {
                mask,
                level,
                assoc,
                size,
                kind,
            } => {
                b[16] = level;
                b[17] = assoc;
                b[18..20].copy_from_slice(&64u16.to_le_bytes());
                b[20..24].copy_from_slice(&size.to_le_bytes());
                b[24..28].copy_from_slice(&kind.to_le_bytes());
                (mask, RELATION_CACHE)
            }
            Info::Package(m) => (m, RELATION_PROCESSOR_PACKAGE),
            Info::Numa(m, node) => {
                b[16..20].copy_from_slice(&node.to_le_bytes());
                (m, RELATION_NUMA_NODE)
            }
        };
        b[0..8].copy_from_slice(&mask.to_le_bytes());
        b[8..12].copy_from_slice(&rel.to_le_bytes());
        b
    }
}

fn topology_for(physical: u32) -> Vec<Info> {
    let mut v = Vec::new();
    let active = (1u64 << (physical * THREADS_PER_CORE)) - 1;
    let core_mask = |c: u32| ((1u64 << THREADS_PER_CORE) - 1) << (c * THREADS_PER_CORE);
    for c in 0..physical {
        let m = core_mask(c);
        v.push(Info::Core(m));
        v.push(Info::Cache {
            mask: m,
            level: 1,
            assoc: 8,
            size: 32 << 10,
            kind: CACHE_DATA,
        });
        v.push(Info::Cache {
            mask: m,
            level: 1,
            assoc: 8,
            size: 32 << 10,
            kind: CACHE_INSTRUCTION,
        });
        v.push(Info::Cache {
            mask: m,
            level: 2,
            assoc: 8,
            size: 512 << 10,
            kind: CACHE_UNIFIED,
        });
        if (c + 1) % CORES_PER_CCX == 0 || c + 1 == physical {
            let ccx_start = c - (c % CORES_PER_CCX);
            let ccx: u64 = (ccx_start..=c).map(core_mask).fold(0, |a, b| a | b);
            v.push(Info::Cache {
                mask: ccx,
                level: 3,
                assoc: 16,
                size: 4 << 20,
                kind: CACHE_UNIFIED,
            });
        }
    }
    v.push(Info::Package(active));
    v.push(Info::Numa(active, 0));
    v
}

fn topology() -> Vec<Info> {
    topology_for(teb::physical_cores())
}

guest_fn! {
    fn GetLogicalProcessorInformation(buf: *mut u8, len: *mut u32) -> i32 {
        if len.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let entries = topology();
        let need = (entries.len() * ENTRY_SIZE) as u32;
        let have = unsafe { len.read_unaligned() };
        unsafe { len.write_unaligned(need) };
        if buf.is_null() || have < need {
            teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        for (i, e) in entries.into_iter().enumerate() {
            let b = e.encode();
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.add(i * ENTRY_SIZE), ENTRY_SIZE) };
        }
        1
    }
}

/// Validates a console 16-thread affinity mask and folds any upper bits into `0..logical`
/// when `XH_GUEST_CORES` clamps the active logical processor count below 16.
fn fold_affinity_mask_for(mask: u64, logical: u32) -> Option<u64> {
    if mask == 0 || (mask & !ALL_PROCESSORS) != 0 {
        return None;
    }
    let active = (1u64 << logical) - 1;
    let mut folded = mask & active;
    let mut rest = mask >> logical;
    while rest != 0 {
        folded |= rest & active;
        rest >>= logical;
    }
    Some(folded)
}

fn fold_affinity_mask(mask: u64) -> Option<u64> {
    fold_affinity_mask_for(mask, teb::logical_processors())
}

/// GROUP_AFFINITY: KAFFINITY Mask @0, WORD Group @8, WORD Reserved[3] (16 bytes).
unsafe fn write_group_affinity(p: *mut u8, mask: u64) {
    unsafe {
        std::ptr::write_bytes(p, 0, 16);
        (p as *mut u64).write_unaligned(mask);
    }
}

guest_fn! {
    fn GetThreadGroupAffinity(h: u64, out: *mut u8) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        if out.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        unsafe { write_group_affinity(out, t.affinity.load(Ordering::Relaxed)) };
        1
    }
}

guest_fn! {
    fn SetThreadGroupAffinity(h: u64, ga: *const u8, prev: *mut u8) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        if ga.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let (mask, group) = unsafe { ((ga as *const u64).read_unaligned(), (ga.add(8) as *const u16).read_unaligned()) };
        let Some(folded) = (group == 0).then(|| fold_affinity_mask(mask)).flatten() else {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let old = t.affinity.swap(folded, Ordering::Relaxed);
        if !prev.is_null() {
            unsafe { write_group_affinity(prev, old) };
        }
        1
    }
}

guest_fn! {
    /// Returns the previous mask, 0 on failure.
    fn SetThreadAffinityMask(h: u64, mask: u64) -> u64 {
        let Some(t) = thread_or_err(h) else { return 0 };
        let Some(folded) = fold_affinity_mask(mask) else {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        t.affinity.swap(folded, Ordering::Relaxed)
    }
}

guest_fn! {
    /// PROCESSOR_NUMBER: WORD Group, BYTE Number, BYTE Reserved.
    fn SetThreadIdealProcessorEx(h: u64, ideal: *const u8, prev: *mut u8) -> i32 {
        let Some(t) = thread_or_err(h) else { return 0 };
        if ideal.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let (group, number) = unsafe { ((ideal as *const u16).read_unaligned(), ideal.add(2).read()) };
        if group != 0 || number as u32 >= teb::LOGICAL_PROCESSORS {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mapped = (number as u32) % teb::logical_processors();
        let old = t.ideal.swap(mapped, Ordering::Relaxed);
        if !prev.is_null() {
            unsafe {
                (prev as *mut u16).write_unaligned(0);
                prev.add(2).write(old as u8);
                prev.add(3).write(0);
            }
        }
        1
    }
}

/// `PF_*` feature ids present on an AMD Zen 2 under Windows 10 x64.
const PRESENT: &[u32] = &[
    2,  // PF_COMPARE_EXCHANGE_DOUBLE
    3,  // PF_MMX_INSTRUCTIONS_AVAILABLE
    6,  // PF_XMMI_INSTRUCTIONS_AVAILABLE (SSE)
    8,  // PF_RDTSC_INSTRUCTION_AVAILABLE
    9,  // PF_PAE_ENABLED
    10, // PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2)
    11, // PF_SSE_DAZ_MODE_AVAILABLE
    12, // PF_NX_ENABLED
    13, // PF_SSE3_INSTRUCTIONS_AVAILABLE
    14, // PF_COMPARE_EXCHANGE128
    17, // PF_XSAVE_ENABLED
    20, // PF_SECOND_LEVEL_ADDRESS_TRANSLATION
    21, // PF_VIRT_FIRMWARE_ENABLED
    22, // PF_RDWRFSGSBASE_AVAILABLE
    23, // PF_FASTFAIL_AVAILABLE
    28, // PF_RDRAND_INSTRUCTION_AVAILABLE
    32, // PF_RDTSCP_INSTRUCTION_AVAILABLE
    33, // PF_RDPID_INSTRUCTION_AVAILABLE
    35, // PF_MONITORX_INSTRUCTION_AVAILABLE
    36, // PF_SSSE3_INSTRUCTIONS_AVAILABLE
    37, // PF_SSE4_1_INSTRUCTIONS_AVAILABLE
    38, // PF_SSE4_2_INSTRUCTIONS_AVAILABLE
    39, // PF_AVX_INSTRUCTIONS_AVAILABLE
    40, // PF_AVX2_INSTRUCTIONS_AVAILABLE
];

guest_fn! {
    fn IsProcessorFeaturePresent(feature: u32) -> i32 {
        PRESENT.contains(&feature) as i32
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        GetLogicalProcessorInformation,
        GetThreadGroupAffinity,
        SetThreadGroupAffinity,
        SetThreadAffinityMask,
        SetThreadIdealProcessorEx,
        IsProcessorFeaturePresent,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles::CURRENT_THREAD;

    fn u64_at(b: &[u8], o: usize) -> u64 {
        u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }
    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    #[test]
    fn logical_processor_information() {
        unsafe { teb::setup_thread() };
        let mut len = 0u32;
        assert_eq!(
            unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) },
            0
        );
        assert_eq!(teb::last_error(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(len % 32, 0);
        let mut short = len - 32;
        let mut buf = vec![0u8; len as usize];
        assert_eq!(
            unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut short) },
            0
        );
        assert_eq!(short, len);
        assert_eq!(
            unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) },
            1
        );
        let entries: Vec<&[u8]> = buf.chunks(32).collect();
        let of = |rel: u32| entries.iter().filter(move |e| u32_at(e, 8) == rel);
        let cores: Vec<u64> = of(RELATION_PROCESSOR_CORE).map(|e| u64_at(e, 0)).collect();
        assert_eq!(cores.len(), teb::PHYSICAL_CORES as usize);
        assert_eq!(cores[0], 0b11);
        assert_eq!(cores[7], 0b11 << 14);
        assert!(of(RELATION_PROCESSOR_CORE).all(|e| e[16] == LTP_PC_SMT));
        assert_eq!(cores.iter().fold(0, |a, b| a | b), ALL_PROCESSORS);
        assert_eq!(of(RELATION_NUMA_NODE).count(), 1);
        assert_eq!(of(RELATION_PROCESSOR_PACKAGE).count(), 1);
        let l3: Vec<u64> = of(RELATION_CACHE)
            .filter(|e| e[16] == 3)
            .map(|e| u64_at(e, 0))
            .collect();
        assert_eq!(l3, vec![0xFF, 0xFF00]);
        let l1d = of(RELATION_CACHE)
            .find(|e| e[16] == 1 && u32_at(e, 24) == CACHE_DATA)
            .unwrap();
        assert_eq!(u32_at(l1d, 20), 32 << 10);
        assert_eq!(u16::from_le_bytes([l1d[18], l1d[19]]), 64);
    }

    #[test]
    fn affinity_and_features() {
        unsafe { teb::setup_thread() };
        let mut ga = [0u8; 16];
        assert_eq!(
            unsafe { GetThreadGroupAffinity(CURRENT_THREAD, ga.as_mut_ptr()) },
            1
        );
        assert_eq!(u64_at(&ga, 0), 0xFFFF);
        assert_eq!(
            unsafe { SetThreadAffinityMask(CURRENT_THREAD, 0x0C) },
            0xFFFF
        );
        assert_eq!(
            unsafe { SetThreadAffinityMask(CURRENT_THREAD, 0x1_0000) },
            0
        );
        assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        let mut new = [0u8; 16];
        new[0] = 0x30;
        let mut prev = [0xFFu8; 16];
        assert_eq!(
            unsafe { SetThreadGroupAffinity(CURRENT_THREAD, new.as_ptr(), prev.as_mut_ptr()) },
            1
        );
        assert_eq!(u64_at(&prev, 0), 0x0C);
        assert!(prev[8..].iter().all(|&b| b == 0));
        unsafe { GetThreadGroupAffinity(CURRENT_THREAD, ga.as_mut_ptr()) };
        assert_eq!(u64_at(&ga, 0), 0x30);
        new[8] = 1; // group 1 does not exist
        assert_eq!(
            unsafe { SetThreadGroupAffinity(CURRENT_THREAD, new.as_ptr(), std::ptr::null_mut()) },
            0
        );
        let ideal = [0u8, 0, 5, 0];
        let mut old = [0xFFu8; 4];
        assert_eq!(
            unsafe { SetThreadIdealProcessorEx(CURRENT_THREAD, ideal.as_ptr(), old.as_mut_ptr()) },
            1
        );
        assert!(old[2] < 16 && old[0] == 0 && old[1] == 0);
        let bad = [0u8, 0, 16, 0];
        assert_eq!(
            unsafe {
                SetThreadIdealProcessorEx(CURRENT_THREAD, bad.as_ptr(), std::ptr::null_mut())
            },
            0
        );

        for f in [3, 6, 10, 13, 14, 17, 23, 36, 37, 38, 39, 40] {
            assert_eq!(unsafe { IsProcessorFeaturePresent(f) }, 1, "feature {f}");
        }
        for f in [0, 1, 7, 15, 18, 19, 29, 30, 31, 41, 1000] {
            assert_eq!(unsafe { IsProcessorFeaturePresent(f) }, 0, "feature {f}");
        }
    }

    #[test]
    fn clamped_cores_fold_affinity_and_cover_l3_ccx() {
        assert_eq!(teb::clamp_guest_cores(1), 2);
        assert_eq!(teb::clamp_guest_cores(6), 6);
        assert_eq!(teb::clamp_guest_cores(7), 8);
        assert_eq!(teb::clamp_guest_cores(32), 16);

        assert_eq!(fold_affinity_mask_for(0, 6), None);
        assert_eq!(fold_affinity_mask_for(0x1_0000, 6), None);
        assert_eq!(fold_affinity_mask_for(1 << 14, 6), Some(1 << 2));
        assert_eq!(fold_affinity_mask_for(0xFFFF, 8), Some(0xFF));

        let entries = topology_for(3); // 6 logical, 3 physical cores
        let encoded: Vec<[u8; ENTRY_SIZE]> = entries.into_iter().map(Info::encode).collect();
        let l3_union = encoded
            .iter()
            .filter(|e| u32_at(e, 8) == RELATION_CACHE && e[16] == 3)
            .map(|e| u64_at(e, 0))
            .fold(0, |a, b| a | b);
        assert_eq!(l3_union, 0b11_1111);
    }
}
