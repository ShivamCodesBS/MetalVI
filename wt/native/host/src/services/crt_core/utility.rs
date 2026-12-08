//! api-ms-win-crt-utility: rand, qsort, bsearch.

use std::cell::Cell;
use std::ffi::c_void;

use super::{EINVAL, set_errno};
use crate::cpu;
use crate::registry::Registry;

thread_local! {
    static SEED: Cell<u32> = const { Cell::new(1) };
}

guest_fn! {
    fn srand(seed: u32) {
        SEED.set(seed);
    }
}

guest_fn! {
    /// MSVC LCG, per thread.
    fn rand() -> i32 {
        let s = SEED.get().wrapping_mul(214013).wrapping_add(2531011);
        SEED.set(s);
        ((s >> 16) & 0x7fff) as i32
    }
}

guest_fn! {
    fn rand_s(out: *mut u32) -> i32 {
        if out.is_null() {
            set_errno(EINVAL);
            return EINVAL;
        }
        unsafe { out.write_unaligned(libc::arc4random()) };
        0
    }
}

fn cmp_result(r: u64) -> i32 {
    r as u32 as i32
}

guest_fn! {
    /// Stable merge sort over an index permutation, so an inconsistent guest comparator cannot corrupt
    /// memory or panic; the elements are moved only once at the end.
    fn qsort(base: *mut u8, num: usize, width: usize, cmp: usize) {
        if base.is_null() || cmp == 0 || width == 0 || num < 2 {
            return;
        }
        if num.checked_mul(width).is_none_or(|t| t > isize::MAX as usize) {
            set_errno(EINVAL);
            return;
        }
        let at = |i: usize| unsafe { base.add(i * width) } as u64;
        let mut idx: Vec<usize> = (0..num).collect();
        let mut tmp = idx.clone();
        let mut run = 1;
        while run < num {
            let mut lo = 0;
            while lo < num {
                let mid = (lo + run).min(num);
                let hi = (lo + 2 * run).min(num);
                let (mut i, mut j, mut k) = (lo, mid, lo);
                while i < mid && j < hi {
                    if cmp_result(unsafe { cpu::call2(cmp, at(idx[j]), at(idx[i])) }) < 0 {
                        tmp[k] = idx[j];
                        j += 1;
                    } else {
                        tmp[k] = idx[i];
                        i += 1;
                    }
                    k += 1;
                }
                while i < mid {
                    tmp[k] = idx[i];
                    i += 1;
                    k += 1;
                }
                while j < hi {
                    tmp[k] = idx[j];
                    j += 1;
                    k += 1;
                }
                lo = hi;
            }
            std::mem::swap(&mut idx, &mut tmp);
            run *= 2;
        }
        let mut copy = vec![0u8; num * width];
        unsafe {
            std::ptr::copy_nonoverlapping(base, copy.as_mut_ptr(), num * width);
            for (dst_i, &src_i) in idx.iter().enumerate() {
                std::ptr::copy_nonoverlapping(copy.as_ptr().add(src_i * width), base.add(dst_i * width), width);
            }
        }
    }
}

guest_fn! {
    fn bsearch(key: *const c_void, base: *const u8, num: usize, width: usize, cmp: usize) -> *mut c_void {
        if key.is_null() || base.is_null() || cmp == 0 || width == 0 {
            if num != 0 || width == 0 {
                set_errno(EINVAL);
            }
            return std::ptr::null_mut();
        }
        let (mut lo, mut hi) = (0usize, num);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let p = unsafe { base.add(mid * width) };
            let c = cmp_result(unsafe { cpu::call2(cmp, key as u64, p as u64) });
            if c == 0 {
                return p as *mut c_void;
            } else if c < 0 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        std::ptr::null_mut()
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, srand, rand, rand_s, qsort, bsearch);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rand_sequence() {
        unsafe {
            srand(1);
            assert_eq!((rand(), rand(), rand()), (41, 18467, 6334));
            srand(1);
            assert_eq!(rand(), 41);
            // per-thread state: a new thread starts from seed 1
            assert_eq!(std::thread::spawn(|| rand()).join().unwrap(), 41);
            let mut v = 0;
            assert_eq!(rand_s(&mut v), 0);
            assert_eq!(rand_s(std::ptr::null_mut()), EINVAL);
        }
    }

    unsafe extern "win64" fn cmp_i32(a: *const c_void, b: *const c_void) -> i32 {
        let (a, b) = unsafe { (*(a as *const i32), *(b as *const i32)) };
        a.cmp(&b) as i32
    }
    /// Returns a value with garbage in the upper 32 bits of rax.
    unsafe extern "win64" fn cmp_high_garbage(a: *const c_void, b: *const c_void) -> u64 {
        let r = unsafe { cmp_i32(a, b) } as u32 as u64;
        r | 0xDEAD_BEEF_0000_0000
    }
    unsafe extern "win64" fn cmp_chaos(_: *const c_void, _: *const c_void) -> i32 {
        1
    }

    #[test]
    fn qsort_and_bsearch() {
        unsafe {
            let mut v = [5i32, -3, 9, 0, 9, 2, -8, 7, 1];
            qsort(
                v.as_mut_ptr() as *mut u8,
                v.len(),
                4,
                cmp_i32 as *const () as usize,
            );
            assert_eq!(v, [-8, -3, 0, 1, 2, 5, 7, 9, 9]);
            let mut v = [3i32, 1, 2];
            qsort(
                v.as_mut_ptr() as *mut u8,
                3,
                4,
                cmp_high_garbage as *const () as usize,
            );
            assert_eq!(v, [1, 2, 3]);
            let mut big: Vec<i32> = (0..1000).map(|i| (i * 7919) % 1009).collect();
            qsort(
                big.as_mut_ptr() as *mut u8,
                big.len(),
                4,
                cmp_i32 as *const () as usize,
            );
            assert!(big.windows(2).all(|w| w[0] <= w[1]));
            let mut v = [1i32, 2, 3, 4];
            qsort(
                v.as_mut_ptr() as *mut u8,
                4,
                4,
                cmp_chaos as *const () as usize,
            ); // must not crash or lose elements
            let mut s = v;
            s.sort();
            assert_eq!(s, [1, 2, 3, 4]);
            // wide elements
            let mut pairs = [[3u8, 0, 0], [1, 0, 0], [2, 0, 0]];
            unsafe extern "win64" fn cmp_first(a: *const c_void, b: *const c_void) -> i32 {
                unsafe { *(a as *const u8) as i32 - *(b as *const u8) as i32 }
            }
            qsort(
                pairs.as_mut_ptr() as *mut u8,
                3,
                3,
                cmp_first as *const () as usize,
            );
            assert_eq!(pairs, [[1, 0, 0], [2, 0, 0], [3, 0, 0]]);

            let sorted = [-8i32, -3, 0, 1, 2, 5, 7, 9];
            let k = 5i32;
            let hit = bsearch(
                &k as *const i32 as *const c_void,
                sorted.as_ptr() as *const u8,
                8,
                4,
                cmp_i32 as *const () as usize,
            );
            assert_eq!(hit as usize, sorted.as_ptr().add(5) as usize);
            let k = 4i32;
            assert!(
                bsearch(
                    &k as *const i32 as *const c_void,
                    sorted.as_ptr() as *const u8,
                    8,
                    4,
                    cmp_i32 as *const () as usize
                )
                .is_null()
            );
        }
    }
}
