//! xhost — runs the guest executable in-process and reports what it needs.
//!
//! Usage: xhost <path-to-game-exe> [-- guest args]
//! Environment:
//!   XH_TRACE=1        log every import call (first few per import, then sparsely)
//!   XH_UNIMPL=zero    unimplemented imports log once and return 0 instead of aborting
//!   XH_DUMP_UNIMPL=<file>  write the list of unimplemented imports and exit
//!   XH_HOST_DLLS=a.dll,b.dll   do not load these bundled DLLs; use host services instead
//!   XH_AUDIO=0        no sound device: what the title renders is dropped (services/sys_misc/audio_out.rs,
//!                     which also has XH_AUDIO_GAIN, XH_AUDIO_DUMP and XH_AUDIO_LOG)
//!   XH_PATCH=0        do not replace untranslated instructions in the mapped image (src/patch.rs)
//!   XH_DUMP_THREADS, XH_PEEK, XH_PROBE, XH_SAMPLE   debugging aids, see src/dbg.rs and src/prof.rs
//!   VICTORY_LOG=<filter>   log filter of the console layer (victory/), e.g. `warn` or
//!                          `victory_gpu=info,warn`; default `info`
//!   XH_WINDOW=0       no window: the main thread only waits for the guest
//!   XH_GPU=null       no host GPU backend (lists are counted and dropped); otherwise Metal
//!   XH_GPU_DEBUG=1    the Metal backend's debug bars over the presented frame
//!   XH_GPU_SCREENSHOT=<dir>   once a second, the presented drawable as a BMP file
//!   XH_GPU_UPLOAD_TEST=<n>    once a second, detile and upload up to n unused title textures
//!
//! Threads: the process's real main thread belongs to AppKit (`platform`); the
//! guest's main thread is a pthread started from it once the title is loaded.

#![allow(unsafe_op_in_unsafe_fn)]

use xenora_host::{cpu, crash, module, registry, services, teb, thunk};

/// Counts the Rust heap by the thread that made each block (`services/memory/census.rs`).
#[global_allocator]
static HEAP: services::memory::census::Counting = services::memory::census::Counting;

#[cfg(target_os = "macos")]
mod platform;
// Where the guest's code is translated (a native arm64 host): the translator's glue.
#[cfg(target_arch = "aarch64")]
mod translated;

use std::path::PathBuf;
use std::sync::atomic::Ordering;

const DLL_PROCESS_ATTACH: u64 = 1;

extern "C" fn guest_main(_: *mut libc::c_void) -> *mut libc::c_void {
    unsafe {
        teb::setup_thread();
        // Dependencies first, the executable last.
        for m in module::init_order() {
            if let Some(tls) = &m.tls {
                for &cb in &tls.callbacks {
                    eprintln!(
                        "[xhost] TLS callback {} of {}",
                        module::describe(cb),
                        m.name
                    );
                    cpu::call3(cb, m.base as u64, DLL_PROCESS_ATTACH, 0);
                }
            }
            if m.is_dll && m.entry != 0 {
                eprintln!("[xhost] DllMain {}", m.name);
                let ok = cpu::call3(m.entry, m.base as u64, DLL_PROCESS_ATTACH, 0);
                if ok as u32 == 0 {
                    eprintln!("[xhost] warning: DllMain of {} returned FALSE", m.name);
                }
            }
        }
        let exe = module::main_module().expect("no executable loaded");
        eprintln!(
            "[xhost] entering {} at {}",
            exe.name,
            module::describe(exe.entry)
        );
        let code = cpu::call0(exe.entry);
        eprintln!("[xhost] guest entry returned {code:#x}");
        #[cfg(target_os = "macos")]
        platform::end(code as i32, "the guest's entry point returned");
        #[cfg(not(target_os = "macos"))]
        std::process::exit(code as i32);
    }
}

/// One game on the machine at a time, whoever starts it (a script, a
/// person, another agent): the title takes most of a 16 GiB Mac and two of
/// them took the Mac down. An exclusive `flock` on `/tmp/xhost-game.lock`,
/// held until this process ends however it ends (the kernel lets it go), so
/// there is never a stale lock. A second start says who holds it and exits
/// with 75 (EX_TEMPFAIL). Small test executables (under 64 MiB) are not
/// the game and take no lock.
fn game_lock(exe: &std::path::Path) {
    use std::io::{Read, Seek, Write};
    use std::os::fd::AsRawFd;
    if std::fs::metadata(exe).map_or(true, |m| m.len() < 64 << 20) {
        return;
    }
    const PATH: &str = "/tmp/xhost-game.lock";
    let Ok(mut file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(PATH)
    else {
        eprintln!("[xhost] the game lock {PATH} cannot be opened: starting without it");
        return;
    };
    // SAFETY: a file descriptor of ours.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let mut holder = String::new();
        let _ = file.read_to_string(&mut holder);
        eprintln!(
            "[xhost] another game instance is running ({}): not starting a second one (lock {PATH})",
            holder.trim()
        );
        std::process::exit(75);
    }
    let _ = file.set_len(0);
    let _ = file.rewind();
    let _ = writeln!(
        file,
        "pid {} state {}",
        std::process::id(),
        std::env::var("XH_STATE_DIR").unwrap_or_default()
    );
    // Held for the life of the process.
    std::mem::forget(file);
}

fn main() {
    // (First: malloc by site, `XH_MEM_SITES=1`, sees every allocation from here on.)
    services::memory::sites::start();
    let mut args = std::env::args().skip(1);
    let Some(exe) = args.next() else {
        eprintln!("usage: xhost <path-to-game-exe>");
        std::process::exit(2);
    };
    // Rosetta only reports AVX/AVX2/FMA/BMI in CPUID when this variable is set at
    // process start (it executes those instructions either way), and the guest checks CPUID.
    #[cfg(target_arch = "x86_64")]
    if std::env::var_os("ROSETTA_ADVERTISE_AVX").is_none() {
        use std::os::unix::process::CommandExt;
        let err = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args(std::env::args_os().skip(1))
            .env("ROSETTA_ADVERTISE_AVX", "1")
            .exec();
        eprintln!("[xhost] re-exec failed: {err}");
        std::process::exit(1);
    }
    let exe = PathBuf::from(exe);
    game_lock(&exe);
    let dir = exe
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    thunk::TRACE_ENABLED.store(std::env::var_os("XH_TRACE").is_some(), Ordering::Relaxed);
    if std::env::var("XH_CALL_COUNT").is_ok_and(|v| v == "1") {
        thunk::COUNT_ONLY.store(true, Ordering::Relaxed);
        // A line every ten seconds: the total so far (per frame: against the frame
        // numbers of the Metal progress lines), and every minute the imports called most.
        let _ = std::thread::Builder::new()
            .name("xh-call-count".into())
            .spawn(|| {
                let mut round = 0u32;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    round += 1;
                    let (total, most) = thunk::call_report(if round % 6 == 0 { 24 } else { 0 });
                    eprintln!("[xhost] XH_CALL_COUNT: import calls so far total={total}");
                    if !most.is_empty() {
                        let list: Vec<String> =
                            most.iter().map(|(name, n)| format!("{name} {n}")).collect();
                        eprintln!("[xhost] XH_CALL_COUNT: called most: {}", list.join(", "));
                    }
                }
            });
    }
    thunk::UNIMPL_RETURNS_ZERO.store(
        std::env::var("XH_UNIMPL").is_ok_and(|v| v == "zero"),
        Ordering::Relaxed,
    );
    let overrides: Vec<String> = std::env::var("XH_HOST_DLLS")
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    crash::install();
    #[cfg(target_arch = "aarch64")]
    translated::install();
    let _ = xenora_host::dbg::FATAL_HOOK.set(victory_gpu::null::writes_report);
    let _ = xenora_host::dbg::FAULT_NOTE.set(victory_gpu::metal::directory_fault_note);
    // (Only with the title's own ray tracing on: the hook calls the builder once more per build.)
    if !victory_gpu::metal::rt_accel::on()
        && std::env::var("XH_GPU_EMPTY_BVH").is_ok_and(|v| v.trim().eq_ignore_ascii_case("real"))
    {
        let _ = xenora_host::bvh_hook::RECORD.set(victory_gpu::metal::directory_record_build);
        let _ = xenora_host::dbg::FLOAT_POINTER_NOTE
            .set(victory_gpu::metal::directory_float_pointer_note);
        let _ = xenora_host::dbg::BUILDER_NOTE.set(victory_gpu::metal::directory_register_note);
    }
    let _ = services::memory::census::GPU.set(victory_gpu::metal::memory_census);
    let _ = services::memory::census::GPU_RANGES.set(victory_gpu::metal::memory_census_ranges);
    let _ = services::memory::owners::GPU_OWNERS.set(victory_gpu::metal::memory_owner_ranges);
    // (`XH_GPU_UPSCALER=metalfx`: the FidelityFX loader's ffxDispatch and ffxCreateContext become the host's.)
    victory_gpu::metal::ffx::install();
    victory_gpu::metal::rt_accel::install();
    services::memory::zeros::start();
    thunk::init();
    let mut reg = registry::Registry::default();
    services::register_all(&mut reg);
    // The console-only DLLs (xgameruntime, d3d12_xs, xg_xs, AcpHal, xapu, chad, GameInput,
    // XCRDAPI): the ported VIctory layer, registered by export name like the services above.
    victory_core::logging::init("info");
    victory_hle::xhost::register(&mut reg);
    registry::install(reg);
    eprintln!("[xhost] {} host services registered", registry::count());

    module::set_game_dir(&dir, overrides);
    victory_hle::xhost::start(&exe);
    let m = match module::load(&exe) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[xhost] cannot load {}: {e}", exe.display());
            std::process::exit(1);
        }
    };
    teb::init_peb(m.base);
    // (Instructions Rosetta does not run are replaced in the image; the translator of the
    // arm64 host runs them itself.)
    #[cfg(target_arch = "x86_64")]
    xenora_host::patch::apply_to_main_image();
    if let Some(area) = platform::screen_area() {
        xenora_host::patch::offer_screen_area(area);
    }
    xenora_host::patch::apply_title_switches();
    xenora_host::dbg::arm_probes();
    let _ = xenora_host::dbg::COUNTER_HOOK.set(|| {
        format!(
            "frames presented {}; {}",
            victory_gpu::queue::frames_presented(),
            victory_hle::modules::audio_counters()
        )
    });
    let _ = xenora_host::dbg::FRAME_HOOK.set(victory_gpu::queue::frames_presented);
    if let Some(path) = std::env::var_os("XH_DUMP_UNIMPL") {
        // Every import that was bound to a stub, one `dll!name` per line.
        let mut names: Vec<String> = thunk::unimplemented_report()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        names.sort();
        let _ = std::fs::write(&path, names.join("\n") + "\n");
        eprintln!(
            "[xhost] wrote {} unimplemented imports to {}",
            names.len(),
            path.to_string_lossy()
        );
        return;
    }

    // The guest's main thread is a separate pthread, started from here; the
    // process's real main thread then runs the macOS UI run loop for the rest
    // of the process (the window opens when the title creates its own).
    let guest = unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        libc::pthread_attr_init(&mut attr);
        libc::pthread_attr_setstacksize(&mut attr, m.stack_reserve.max(8 << 20));
        let mut t: libc::pthread_t = std::mem::zeroed();
        let r = libc::pthread_create(&mut t, &attr, guest_main, std::ptr::null_mut());
        assert_eq!(r, 0, "pthread_create failed");
        t
    };
    #[cfg(target_os = "macos")]
    platform::run(guest);
    #[cfg(not(target_os = "macos"))]
    unsafe {
        libc::pthread_join(guest, std::ptr::null_mut());
    }
}

/// (Here and not beside the function: the library's own unit tests do not build for arm64.)
#[cfg(test)]
mod report_tests {
    use xenora_host::dbg::stack_pointers;

    #[test]
    fn stack_pointers_are_one_a_page_and_not_the_registers() {
        let words = [
            0u64,
            0x2_1d9d_0010,
            0x7fff_0000_1000,
            0x2_1d9d_0ff8,
            0x4_3716_0040,
            0x2_2000_0000,
            0x4_3716_8000,
            0x5_0000_0000,
        ];
        let physical = |v: u64| (0x2_0000_0000..0x6_0000_0000).contains(&v);
        // One a 64 KiB page, in stack order, with the slot's offset; the register's page left out.
        assert_eq!(
            stack_pointers(&words, &[0x2_2000_0abc], physical, 16),
            vec![(8, 0x2_1d9d_0010), (32, 0x4_3716_0040), (56, 0x5_0000_0000)]
        );
        assert_eq!(
            stack_pointers(&words, &[], physical, 2),
            vec![(8, 0x2_1d9d_0010), (32, 0x4_3716_0040)]
        );
        assert!(stack_pointers(&words, &[], |_| false, 16).is_empty());
    }
}
