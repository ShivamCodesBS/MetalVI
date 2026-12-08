//! `XH_MEM_PIN` (on by default since 2026-12-02; `0` turns it off): touched pages of the process's
//! own memory are wired (`mlock`), so the system can neither compress them nor swap them out, until
//! `XH_MEM_PIN_MAX_MB` megabytes HAVE BEEN wired in all; then it stops for good. That running sum is
//! deliberate: it is the behaviour of run `pf_4` (the walk through the city without its 1 to 3 s
//! stalls at an 11.5 GB footprint). A bound on what is wired at the moment kept wiring new memory
//! all through the run and made a 14 to 15.5 GB footprint (`pf_6`, `pf_7`).
//!
//! A thread walks the address space every `XH_MEM_PIN_MS` (250): for each readable region
//! that is not a submap, not backed by a file (`XH_MEM_PIN=all` takes those too) and not
//! wired yet, it asks which pages exist (`mach_vm_page_range_query`: present, or held by
//! the compressor or swap) and wires runs of those. Pages never touched are left alone:
//! wiring a reservation would make it real. A page touched later is taken at the next
//! pass. `XH_MEM_PIN_MAX_MB` (7500) bounds what this wires; past it, and at the first
//! refusal by the system, a line says so and what was found. One line every 5 s.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[repr(C, packed(4))]
#[derive(Default, Clone, Copy)]
struct Submap {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    offset: u64,
    user_tag: u32,
    pages_resident: u32,
    pages_shared_now_private: u32,
    pages_swapped_out: u32,
    pages_dirtied: u32,
    ref_count: u32,
    shadow_depth: u16,
    external_pager: u8,
    share_mode: u8,
    is_submap: i32,
    behavior: i32,
    object_id: u32,
    user_wired_count: u16,
    pages_reusable: u32,
    object_id_full: u64,
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
    fn mach_vm_page_range_query(
        task: u32,
        address: u64,
        size: u64,
        dispositions: u64,
        count: *mut u64,
    ) -> i32;
}

const PAGE: u64 = 0x4000;
/// `<mach/vm_statistics.h>` `VM_PAGE_QUERY_PAGE_*` bits returned by `mach_vm_page_range_query`.
const PAGE_DIRTY: i32 = 0x0008;
const PAGE_PAGED_OUT: i32 = 0x0010;
const PAGE_REUSABLE: i32 = 0x0800;
const PAGE_WIRED: i32 = 0x1000;

/// VM user tags managed by Metal/IOGPU (`VM_MEMORY_IOSURFACE`, `VM_MEMORY_IOACCELERATOR`).
const GRAPHICS_TAGS: [u32; 2] = [88, 100];

static PINNED: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);

#[inline]
fn want_pin(disp: i32) -> bool {
    (disp & (PAGE_DIRTY | PAGE_PAGED_OUT)) != 0 && (disp & (PAGE_REUSABLE | PAGE_WIRED)) == 0
}

#[inline]
fn overlaps_any(start: u64, end: u64, spans: &[(usize, usize)]) -> bool {
    spans.iter().any(|&(lo, len)| {
        let lo = lo as u64;
        let hi = lo.saturating_add(len as u64);
        start < hi && end > lo
    })
}

/// Whether pinning is on: a give-back of wired pages must unwire them first.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XH_MEM_PIN").is_ok_and(|v| v == "0"))
}

/// Before memory is given back to the system (`MADV_FREE`): wired pages are not freed, so unwire.
pub fn before_give_back(start: usize, len: usize) {
    if ACTIVE.load(Ordering::Relaxed) {
        unsafe { libc::munlock(start as *const libc::c_void, len) };
    }
}

#[derive(Default)]
struct Pass {
    regions: u64,
    wired_already_mb: u64,
    new_bytes: u64,
    were_out_bytes: u64,
    refused: u64,
    last_errno: i32,
    file_skipped_mb: u64,
}

fn pass(files: bool, budget: u64, p: &mut Pass) {
    let task = unsafe { mach_task_self_ };
    let mut at = 0u64;
    let mut disp = vec![0i32; 4096];
    let mut alias_spans = super::freed::pools();
    if let Some(raw_pool) = super::phys::pool_range() {
        alias_spans.push(raw_pool);
    }
    let skip_gpu_win = super::filed::on();
    loop {
        let (mut size, mut depth, mut info, mut count) = (
            0u64,
            0u32,
            Submap::default(),
            (std::mem::size_of::<Submap>() / 4) as u32,
        );
        let kr = unsafe {
            mach_vm_region_recurse(
                task,
                &mut at,
                &mut size,
                &mut depth,
                (&mut info as *mut Submap).cast(),
                &mut count,
            )
        };
        if kr != 0 {
            break;
        }
        let (start, end) = (at, at + size);
        at = end;
        p.regions += 1;
        if info.is_submap != 0 || info.protection & 1 == 0 || GRAPHICS_TAGS.contains(&info.user_tag)
        {
            continue;
        }
        // Skip the physical backing pool (`1 << 44`), `RegisterPagePoolX` pool views,
        // and GPU-only `XH_MEM_FILE_BACKED` windows so `mlock` never double/triple-charges
        // `pmap->ledger` (`phys_footprint`) on non-CPU `mach_vm_remap` aliases or blocks
        // file-backed texture reclamation.
        if overlaps_any(start, end, &alias_spans)
            || (skip_gpu_win && super::filed::in_gpu_window(start as usize, (end - start) as usize))
        {
            continue;
        }
        if info.user_wired_count != 0 {
            p.wired_already_mb += size >> 20;
            continue;
        }
        if info.external_pager != 0 && !files {
            p.file_skipped_mb += (info.pages_resident as u64 * PAGE) >> 20;
            continue;
        }
        if info.pages_resident == 0 && info.pages_swapped_out == 0 {
            continue;
        }
        let mut a = start.next_multiple_of(PAGE);
        while a < end & !(PAGE - 1) {
            let n = (((end & !(PAGE - 1)) - a) / PAGE).min(disp.len() as u64);
            let mut got = n;
            if unsafe {
                mach_vm_page_range_query(task, a, n * PAGE, disp.as_mut_ptr() as u64, &mut got)
            } != 0
                || got == 0
            {
                break;
            }
            let mut i = 0usize;
            while i < got as usize {
                if !want_pin(disp[i]) {
                    i += 1;
                    continue;
                }
                let j0 = i;
                let mut out = 0u64;
                while i < got as usize && want_pin(disp[i]) {
                    out += u64::from(disp[i] & PAGE_PAGED_OUT != 0);
                    i += 1;
                }
                let len = (i - j0) as u64 * PAGE;
                if PINNED.load(Ordering::Relaxed) + len > budget {
                    p.refused += 1;
                    p.last_errno = -1;
                    return;
                }
                if unsafe {
                    libc::mlock((a + j0 as u64 * PAGE) as *const libc::c_void, len as usize)
                } == 0
                {
                    PINNED.fetch_add(len, Ordering::Relaxed);
                    p.new_bytes += len;
                    p.were_out_bytes += out * PAGE;
                } else {
                    p.refused += 1;
                    p.last_errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                }
            }
            a += got * PAGE;
        }
    }
}

pub fn start() {
    if !on() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let files = std::env::var("XH_MEM_PIN").is_ok_and(|v| v == "all");
        let ms = std::env::var("XH_MEM_PIN_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0).unwrap_or(250);
        let budget = std::env::var("XH_MEM_PIN_MAX_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(7500) << 20;
        ACTIVE.store(true, Ordering::Relaxed);
        eprintln!("[xhost] XH_MEM_PIN: wiring every touched page ({}), a pass every {ms} ms, at most {} MB", if files { "files too" } else { "not file mappings" }, budget >> 20);
        let _ = std::thread::Builder::new().name("xhost-pin".into()).spawn(move || {
            let (mut since, mut sum, mut passes, mut pass_us, mut said) = (std::time::Instant::now(), Pass::default(), 0u64, 0u64, 0u64);
            loop {
                std::thread::sleep(std::time::Duration::from_millis(ms));
                let t = std::time::Instant::now();
                let mut p = Pass::default();
                pass(files, budget, &mut p);
                pass_us += t.elapsed().as_micros() as u64;
                passes += 1;
                sum.new_bytes += p.new_bytes;
                sum.were_out_bytes += p.were_out_bytes;
                sum.refused += p.refused;
                if p.refused != 0 {
                    sum.last_errno = p.last_errno;
                }
                (sum.regions, sum.wired_already_mb, sum.file_skipped_mb) = (p.regions, p.wired_already_mb, p.file_skipped_mb);
                if since.elapsed().as_secs() >= 5 {
                    if sum.refused != 0 && said < 20 {
                        said += 1;
                        eprintln!("[xhost] XH_MEM_PIN: REFUSED {} runs of pages since the last line ({}): those stay unwired", sum.refused, if sum.last_errno == -1 { "over XH_MEM_PIN_MAX_MB".to_string() } else { format!("mlock errno {}", sum.last_errno) });
                    }
                    eprintln!("[xhost] XH_MEM_PIN: wired {} MB in all, {} MB since the last line (of which {} MB were compressed or swapped out), regions {} (wired {} MB by address range), file pages left alone {} MB, {} passes of {} us each", PINNED.load(Ordering::Relaxed) >> 20, sum.new_bytes >> 20, sum.were_out_bytes >> 20, sum.regions, sum.wired_already_mb, sum.file_skipped_mb, passes, pass_us / passes.max(1));
                    (since, sum, passes, pass_us) = (std::time::Instant::now(), Pass::default(), 0, 0);
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn want_pin_skips_clean_reusable_and_already_wired_pages() {
        const PAGE_PRESENT: i32 = 0x0001;
        assert!(!want_pin(0));
        assert!(
            !want_pin(PAGE_PRESENT),
            "clean zero-fill page must not be dirtied by mlock"
        );
        assert!(want_pin(PAGE_PRESENT | PAGE_DIRTY));
        assert!(want_pin(PAGE_PAGED_OUT));
        assert!(!want_pin(PAGE_PRESENT | PAGE_DIRTY | PAGE_REUSABLE));
        assert!(
            !want_pin(PAGE_PRESENT | PAGE_DIRTY | PAGE_WIRED),
            "already-wired physical page must not double-charge pmap ledger"
        );
        assert!(!want_pin(PAGE_PAGED_OUT | PAGE_WIRED));
    }

    #[test]
    fn overlaps_any_detects_pool_aliases() {
        let spans = [
            (0x76_0000_0000usize, 0x1_0000_0000usize),
            (1usize << 44, 1usize << 36),
        ];
        assert!(!overlaps_any(0x70_0000_0000, 0x70_1000_0000, &spans));
        assert!(overlaps_any(0x76_8000_0000, 0x76_8800_0000, &spans));
        assert!(overlaps_any(0x1000_2000_0000, 0x1000_2800_0000, &spans));
    }
}
