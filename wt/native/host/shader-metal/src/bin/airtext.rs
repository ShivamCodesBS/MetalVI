//! `xsm-airtext <container> <out dir> [--draw] [--unchecked] [--lib]`: a program's AIR text as the
//! game's `XH_SHADER_BACKEND=air` chain emits it (compute: checked loads and stores, bit 0 of
//! `XH_SHADER_METAL_COMPAT`, 1 unless set; `--draw`: a draw stage's configuration, flag 16 only:
//! position invariance, no checks), written as `<hash>.ll`, and the same after the toolchain's
//! `air-as` and `air-opt -O2` as `<hash>.opt.ll` (for counting what the optimiser leaves).
//! `--lib`: also the metallib exactly as `xsm-kdiff --air` builds its reference
//! (`msl::compile_kept` without a cache), as `<hash>.metallib`: with a `VICTORY_ABL_*` switch set
//! it is an ablated reference to give `xsm-kdiff` as the candidate (`HANDOFF-TRANSLATOR.md`
//! gate 1). Writes nothing else; no cache.

use std::path::PathBuf;
use std::process::Command;

use victory_shader::emit::{MslConfig, translate_msl};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || args[i - 1] != "--load-form"))
        .map(|(_, a)| a)
        .collect();
    let (Some(container), Some(out)) = (pos.first(), pos.get(1)) else {
        eprintln!("usage: xsm-airtext <container> <out dir> [--draw] [--unchecked] [--lib]");
        std::process::exit(2);
    };
    let has = |f: &str| args.iter().any(|a| a == f);
    let draw = has("--draw");
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_doubles(false);
    let compat = std::env::var("XH_SHADER_METAL_COMPAT")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(1);
    let config = if draw {
        MslConfig {
            position_invariant: true,
            air: true,
            ..MslConfig::default()
        }
    } else {
        MslConfig {
            bounds_check: !has("--unchecked") && compat & 1 != 0,
            air: true,
            ..MslConfig::default()
        }
    };
    let data = std::fs::read(container).expect("the container");
    let hash = PathBuf::from(container)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .split('.')
        .next()
        .unwrap_or_default()
        .to_owned();
    // (`--load-form <clamp>,<square>`: the host's per-program choice, `with_load_form`, as the
    // runtime asks for it)
    let form = args
        .iter()
        .position(|a| a == "--load-form")
        .and_then(|i| args.get(i + 1))
        .map(|v| {
            let (c, q) = v.split_once(',').unwrap_or((v, "0"));
            (c.parse::<u8>().unwrap_or(0), q == "1")
        });
    let text = match std::panic::catch_unwind(|| {
        victory_shader::emit::with_load_form(form, || translate_msl(&data, &config))
    }) {
        Ok(Ok((_, t))) => t.source,
        Ok(Err(e)) => {
            println!("{hash} NOT TRANSLATED: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            println!("{hash} NOT TRANSLATED: panic");
            std::process::exit(1);
        }
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).expect("the out dir");
    let ll = out.join(format!("{hash}.ll"));
    std::fs::write(&ll, &text).expect("write .ll");
    let Some(compiler) = xenora_shader_metal::msl::compiler() else {
        println!("{hash} no Metal toolchain (set DEVELOPER_DIR)");
        std::process::exit(1);
    };
    let tools = compiler.parent().expect("the toolchain");
    let air = out.join(format!("{hash}.air"));
    let opt = out.join(format!("{hash}.opt.ll"));
    let ok = Command::new(tools.join("air-as"))
        .arg(&ll)
        .arg("-o")
        .arg(&air)
        .status()
        .is_ok_and(|s| s.success())
        && Command::new(tools.join("air-opt"))
            .args(["-O2", "-S"])
            .arg(&air)
            .arg("-o")
            .arg(&opt)
            .status()
            .is_ok_and(|s| s.success());
    let _ = std::fs::remove_file(&air);
    if !ok {
        println!("{hash} air-as or air-opt failed");
        std::process::exit(1);
    }
    if has("--lib") {
        match xenora_shader_metal::msl::compile_kept(None, compiler, &text) {
            Ok(lib) => {
                std::fs::write(out.join(format!("{hash}.metallib")), lib).expect("write metallib")
            }
            Err(e) => {
                println!("{hash} metallib failed: {}", e.lines().next().unwrap_or(""));
                std::process::exit(1);
            }
        }
    }
    println!("{hash} ok");
}
