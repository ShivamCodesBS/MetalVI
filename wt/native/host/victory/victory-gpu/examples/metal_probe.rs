//! What Metal can see of title memory in this process (x86-64 under Rosetta 2
//! on Apple silicon): the experiment behind the buffer strategy described in
//! `src/metal/buffers.rs`. Run with
//! `cargo run -p victory-gpu --example metal_probe`.
//!
//! It asks, each by trying it:
//! * which pointer alignments and lengths `newBufferWithBytesNoCopy` takes
//!   (the process sees 4 KiB pages, the hardware has 16 KiB ones);
//! * whether such a buffer really is the memory (CPU writes seen by the GPU
//!   after creation, GPU writes seen by the CPU at the same address);
//! * which kinds of mapping it takes (anonymous, read-only, with a hole of
//!   no access, an alias made with `mach_vm_remap`, heap memory);
//! * what creating and using them costs against copying.
#![cfg_attr(not(target_os = "macos"), allow(unused))]

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    probe::run();
}

#[cfg(target_os = "macos")]
mod probe {
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::time::Instant;

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::ProtocolObject;
    use objc2_metal::*;

    type Device = Retained<ProtocolObject<dyn MTLDevice>>;
    type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
    type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

    const K4: usize = 4 << 10;
    const K16: usize = 16 << 10;

    unsafe extern "C" {
        static mach_task_self_: u32;
        static vm_page_size: usize;
        static vm_kernel_page_size: usize;
        fn mach_vm_remap(
            target: u32,
            address: *mut u64,
            size: u64,
            mask: u64,
            flags: i32,
            src_task: u32,
            src_address: u64,
            copy: i32,
            cur: *mut i32,
            max: *mut i32,
            inheritance: u32,
        ) -> i32;
    }

    /// `len` bytes of anonymous memory starting on a 16 KiB boundary plus
    /// `skew` (a multiple of 4 KiB).
    fn map(len: usize, skew: usize, prot: i32) -> *mut u8 {
        // SAFETY: a fresh anonymous mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len + 2 * K16,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        let base = (p as usize + K4).next_multiple_of(K16) + skew;
        base as *mut u8
    }

    fn no_copy(device: &Device, at: *mut u8, len: usize) -> Option<Buffer> {
        // SAFETY: the memory outlives the buffer (never unmapped here).
        unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(at.cast::<c_void>())?,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
    }

    /// Copies `len` bytes between buffers on the GPU and waits.
    fn gpu_copy(
        queue: &Queue,
        from: &Buffer,
        from_at: usize,
        to: &Buffer,
        to_at: usize,
        len: usize,
    ) -> bool {
        autoreleasepool(|_| {
            let Some(commands) = queue.commandBuffer() else {
                return false;
            };
            let Some(blit) = commands.blitCommandEncoder() else {
                return false;
            };
            // SAFETY: both ranges lie inside their buffers.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    from, from_at, to, to_at, len,
                )
            };
            blit.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            commands.status() == MTLCommandBufferStatus::Completed
        })
    }

    fn fill(at: *mut u8, len: usize, seed: u8) {
        for i in 0..len {
            // SAFETY: inside the mapping.
            unsafe {
                at.add(i)
                    .write((i as u8).wrapping_mul(31).wrapping_add(seed))
            };
        }
    }
    fn holds(at: *const u8, len: usize, seed: u8) -> bool {
        // SAFETY: inside the mapping.
        (0..len)
            .all(|i| unsafe { at.add(i).read() } == (i as u8).wrapping_mul(31).wrapping_add(seed))
    }

    pub fn run() {
        let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
        let queue = device.newCommandQueue().expect("no command queue");
        // SAFETY: plain reads of process constants.
        let (page, kernel_page) = unsafe { (vm_page_size, vm_kernel_page_size) };
        println!("device: {}", device.name());
        println!(
            "unified memory {}, BC textures {}, max buffer {} MiB, recommended working set {} MiB",
            device.hasUnifiedMemory(),
            device.supportsBCTextureCompression(),
            device.maxBufferLength() >> 20,
            device.recommendedMaxWorkingSetSize() >> 20
        );
        // SAFETY: a plain query.
        let sysconf = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        println!(
            "page size: sysconf {sysconf}, vm_page_size {page}, vm_kernel_page_size {kernel_page}"
        );

        println!("\n-- newBufferWithBytesNoCopy: pointer offset from a 16 KiB boundary x length");
        for skew in [0, K4, 2 * K4, 3 * K4, 256, K4 + 2048] {
            for len in [
                K4,
                2 * K4,
                3 * K4,
                K16,
                K16 + K4,
                4 * K16,
                15 * K4,
                1 << 20,
                100,
                K16 + 1,
            ] {
                let at = map(
                    len.next_multiple_of(K4),
                    skew,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
                let made = no_copy(&device, at, len);
                let shared = made.as_ref().map(|buffer| {
                    // The buffer's contents pointer, and both directions.
                    let same = buffer.contents().as_ptr().cast::<u8>() == at;
                    let plain = device
                        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                        .unwrap();
                    fill(at, len, 7);
                    let read = gpu_copy(&queue, buffer, 0, &plain, 0, len)
                        && holds(plain.contents().as_ptr().cast(), len, 7);
                    // Written after creation, with no call to Metal between.
                    fill(at, len, 99);
                    let late = gpu_copy(&queue, buffer, 0, &plain, 0, len)
                        && holds(plain.contents().as_ptr().cast(), len, 99);
                    fill(plain.contents().as_ptr().cast(), len, 42);
                    let written = gpu_copy(&queue, &plain, 0, buffer, 0, len) && holds(at, len, 42);
                    (same, read, late, written)
                });
                println!(
                    "offset {:>5} len {:>8}: {}",
                    skew,
                    len,
                    match shared {
                        None => "refused".to_owned(),
                        Some((same, read, late, written)) => format!(
                            "made; contents is the pointer {same}, GPU reads it {read}, GPU reads later CPU writes {late}, CPU reads GPU writes {written}"
                        ),
                    }
                );
            }
        }

        println!("\n-- kinds of memory (16 KiB aligned, 64 KiB)");
        let len = 4 * K16;
        // Read-only memory.
        {
            let at = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            fill(at, len, 3);
            // SAFETY: our mapping.
            unsafe { libc::mprotect(at.cast(), len, libc::PROT_READ) };
            let made = no_copy(&device, at, len);
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let read = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 3)
            });
            println!(
                "read-only pages: made {}, GPU reads it {read}",
                made.is_some()
            );
        }
        // A 4 KiB page of no access in the middle.
        {
            let at = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            fill(at, len, 5);
            // SAFETY: our mapping.
            let hole = unsafe { libc::mprotect(at.add(K16 + K4).cast(), K4, libc::PROT_NONE) };
            let made = no_copy(&device, at, len);
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let read = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, K16)
                    && holds(plain.contents().as_ptr().cast(), K16, 5)
            });
            println!(
                "a 4 KiB no-access page inside (mprotect {hole}): made {}, GPU reads the part before it {read}",
                made.is_some()
            );
        }
        // Never touched (no physical pages yet), then written.
        {
            let at = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            let made = no_copy(&device, at, len);
            fill(at, len, 9);
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let read = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 9)
            });
            println!(
                "untouched at creation, written after: made {}, GPU reads it {read}",
                made.is_some()
            );
        }
        // Decommitted and committed again under a live buffer (MAP_FIXED
        // replacement, as the runtime's VirtualFree/VirtualAlloc do).
        {
            let at = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            fill(at, len, 1);
            let made = no_copy(&device, at, len);
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let before = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 1)
            });
            // SAFETY: replaces our own mapping in place.
            let again = unsafe {
                libc::mmap(
                    at.cast(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            assert_eq!(again.cast::<u8>(), at);
            fill(at, len, 77);
            let after = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 77)
            });
            println!(
                "mapping replaced under a live buffer: GPU read it before {before}, reads the new pages after {after} (false: the buffer still names the old pages)"
            );
        }
        // An alias of other pages (the runtime's physical page pool).
        {
            let source = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            fill(source, len, 11);
            let alias = map(len, 0, libc::PROT_NONE);
            let mut to = alias as u64;
            let (mut cur, mut max) = (0, 0);
            // SAFETY: over our own reservation (flags: fixed, overwrite).
            let kr = unsafe {
                mach_vm_remap(
                    mach_task_self_,
                    &mut to,
                    len as u64,
                    0,
                    0x4000,
                    mach_task_self_,
                    source as u64,
                    0,
                    &mut cur,
                    &mut max,
                    1,
                )
            };
            let made = (kr == 0).then(|| no_copy(&device, alias, len)).flatten();
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let read = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 11)
            });
            // Written through the other address after creation.
            fill(source, len, 12);
            let late = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 12)
            });
            println!(
                "mach_vm_remap alias (kr {kr}): made {}, GPU reads it {read}, and writes made at the other address {late}",
                made.is_some()
            );
        }
        // Heap memory (64 KiB aligned, as the title's allocator hands out).
        {
            let mut p = std::ptr::null_mut();
            // SAFETY: a plain allocation.
            unsafe { libc::posix_memalign(&mut p, 64 << 10, len) };
            fill(p.cast(), len, 13);
            let made = no_copy(&device, p.cast(), len);
            let plain = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let read = made.as_ref().is_some_and(|b| {
                gpu_copy(&queue, b, 0, &plain, 0, len)
                    && holds(plain.contents().as_ptr().cast(), len, 13)
            });
            println!(
                "posix_memalign(64 KiB): made {}, GPU reads it {read}",
                made.is_some()
            );
        }

        println!("\n-- cost");
        for mb in [1usize, 16, 256, 1024] {
            let len = mb << 20;
            let at = map(len, 0, libc::PROT_READ | libc::PROT_WRITE);
            // Touch every page: title memory in use is resident.
            for i in (0..len).step_by(K4) {
                // SAFETY: inside the mapping.
                unsafe { at.add(i).write(1) };
            }
            let t = Instant::now();
            let made = no_copy(&device, at, len);
            let create = t.elapsed();
            let plain = device
                .newBufferWithLength_options(K16, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let t = Instant::now();
            let ok = made
                .as_ref()
                .is_some_and(|b| gpu_copy(&queue, b, len - K16, &plain, 0, K16));
            let first_use = t.elapsed();
            let t = Instant::now();
            let ok2 = made
                .as_ref()
                .is_some_and(|b| gpu_copy(&queue, b, len / 2, &plain, 0, K16));
            let second_use = t.elapsed();
            // Against copying it into a buffer Metal allocates.
            let t = Instant::now();
            let shadow = device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let alloc = t.elapsed();
            let t = Instant::now();
            // SAFETY: both are `len` bytes.
            unsafe { std::ptr::copy_nonoverlapping(at, shadow.contents().as_ptr().cast(), len) };
            let copy = t.elapsed();
            let t = Instant::now();
            // SAFETY: both are `len` bytes.
            unsafe { std::ptr::copy_nonoverlapping(at, shadow.contents().as_ptr().cast(), len) };
            let copy_again = t.elapsed();
            println!(
                "{mb:>5} MiB: no-copy create {create:?} (made {}), first GPU use {first_use:?} ({ok}), next {second_use:?} ({ok2}); shadow: allocate {alloc:?}, first copy {copy:?}, copy again {copy_again:?}",
                made.is_some()
            );
            drop(made);
            // SAFETY: our mapping (the slack around it stays).
            unsafe { libc::munmap(at.cast(), len) };
        }
        // Many small ones: one per title buffer resource.
        {
            let each = 4 * K16;
            let n = 20_000;
            let at = map(each * n, 0, libc::PROT_READ | libc::PROT_WRITE);
            let t = Instant::now();
            let mut made = Vec::with_capacity(n);
            for i in 0..n {
                // SAFETY: inside the mapping.
                match no_copy(&device, unsafe { at.add(i * each) }, each) {
                    Some(b) => made.push(b),
                    None => break,
                }
            }
            let took = t.elapsed();
            println!(
                "{} no-copy buffers of 64 KiB made in {took:?} ({:?} each); device allocated size {} MiB",
                made.len(),
                took / made.len().max(1) as u32,
                device.currentAllocatedSize() >> 20
            );
            let plain = device
                .newBufferWithLength_options(K16, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let t = Instant::now();
            let ok = autoreleasepool(|_| {
                let commands = queue.commandBuffer().unwrap();
                let blit = commands.blitCommandEncoder().unwrap();
                for b in made.iter().take(2000) {
                    // SAFETY: inside both buffers.
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            b, 0, &plain, 0, 64,
                        )
                    };
                }
                blit.endEncoding();
                commands.commit();
                commands.waitUntilCompleted();
                commands.status() == MTLCommandBufferStatus::Completed
            });
            println!(
                "one command buffer reading 2000 of them: {:?} ({ok})",
                t.elapsed()
            );
        }
    }
}
