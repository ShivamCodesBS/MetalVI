//! Which image owns an address, and which RUNTIME_FUNCTION describes it.
//!
//! Function tables come from two places: the `.pdata` of loaded guest modules,
//! and tables registered at run time with `add_function_table` (the equivalent
//! of `RtlAddFunctionTable`; today only the unit tests use it).

use std::sync::RwLock;

use super::RuntimeFunction;
use crate::module;

/// A range of guest code together with its sorted function table.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub base: usize,
    pub size: usize,
    pub pdata: usize,
    pub count: usize,
}

static DYNAMIC: RwLock<Vec<Image>> = RwLock::new(Vec::new());

/// Register a function table for code outside any loaded module. `table` must
/// stay valid and sorted by begin address for as long as it is registered.
pub fn add_function_table(base: usize, size: usize, table: *const RuntimeFunction, count: usize) {
    DYNAMIC.write().unwrap().push(Image {
        base,
        size,
        pdata: table as usize,
        count,
    });
}

pub fn remove_function_table(table: *const RuntimeFunction) -> bool {
    let mut v = DYNAMIC.write().unwrap();
    let n = v.len();
    v.retain(|i| i.pdata != table as usize);
    v.len() != n
}

/// The guest image containing `pc`, if any. Host code is never inside one.
pub fn image_for(pc: usize) -> Option<Image> {
    if let Some(m) = module::find_by_addr(pc) {
        return Some(Image {
            base: m.base,
            size: m.size,
            pdata: m.pdata,
            count: m.pdata_count,
        });
    }
    DYNAMIC
        .read()
        .unwrap()
        .iter()
        .find(|i| pc >= i.base && pc < i.base + i.size)
        .copied()
}

/// Binary search of an image's function table. Entries whose unwind-data
/// field has bit 0 set are indirections to another entry (as on Windows).
pub unsafe fn lookup_in(img: &Image, pc: usize) -> *const RuntimeFunction {
    if img.pdata == 0 || pc < img.base || pc - img.base > u32::MAX as usize {
        return std::ptr::null();
    }
    let rva = (pc - img.base) as u32;
    let table = img.pdata as *const RuntimeFunction;
    let (mut lo, mut hi) = (0usize, img.count);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let e = unsafe { table.add(mid).read_unaligned() };
        if rva < e.begin {
            hi = mid;
        } else if rva >= e.end {
            lo = mid + 1;
        } else {
            let mut p = unsafe { table.add(mid) };
            if e.unwind & 1 != 0 {
                p = (img.base + (e.unwind & !1) as usize) as *const RuntimeFunction;
            }
            return p;
        }
    }
    std::ptr::null()
}

/// (image base, function entry) for `pc`; the entry is null for leaf code.
pub unsafe fn function_entry(pc: usize) -> Option<(usize, *const RuntimeFunction)> {
    let img = image_for(pc)?;
    Some((img.base, unsafe { lookup_in(&img, pc) }))
}

guest_fn! {
    /// `PVOID RtlPcToFileHeader(PVOID PcValue, PVOID *BaseOfImage)`
    fn RtlPcToFileHeader(pc: usize, base_out: *mut usize) -> usize {
        let base = image_for(pc).map_or(0, |i| i.base);
        if !base_out.is_null() {
            unsafe { base_out.write_unaligned(base) };
        }
        base
    }
}

guest_fn! {
    /// `PRUNTIME_FUNCTION RtlLookupFunctionEntry(DWORD64 ControlPc, PDWORD64 ImageBase, PUNWIND_HISTORY_TABLE)`.
    /// The history table is a lookup cache on Windows; it is accepted and left untouched.
    fn RtlLookupFunctionEntry(pc: usize, image_base: *mut usize, _history: usize) -> *const RuntimeFunction {
        let Some(img) = image_for(pc) else { return std::ptr::null() };
        let fe = unsafe { lookup_in(&img, pc) };
        if !fe.is_null() && !image_base.is_null() {
            unsafe { image_base.write_unaligned(img.base) };
        }
        fe
    }
}
