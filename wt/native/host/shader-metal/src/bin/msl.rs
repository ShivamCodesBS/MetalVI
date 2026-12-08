//! `xsm-msl <capture dir | container files...>`: every captured shader container through
//! victory-shader's direct Metal Shading Language emitter (`victory_shader::emit::translate_msl`,
//! `XH_SHADER_BACKEND=msl`), each source compiled on the system default device
//! (`newLibraryWithSource`), and a table of what did not translate or compile, by reason.
//! A shader counts as compiled only when Metal made its library and found its function.
//!
//! Options: `--dump <dir>` (each source as `<hash>.<stage>.metal`, a refusal's text beside
//! it as `.err`), `--ref <dir>` (the same shader through the DXIL chain and Apple's
//! converter, its metallib as `<hash>.<stage>.metallib`: what the emitter is checked
//! against, read with `llvm-dis`), `--cache <dir>` (the converter chain's cache for
//! `--ref`), `--only <hash prefix>`, `--stage <name>`, `--jobs <n>`, `--no-compile`,
//! `--out <tsv>` (per-shader results), `--bounds` (bounds-checked buffer accesses),
//! `--limit <n>` (the first n shaders).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLDevice as _, MTLLanguageVersion, MTLLibrary as _, MTLMathMode,
};
use victory_shader::emit::{MslConfig, translate_msl};
use xenora_shader_metal::{Options, Stage, Translator, metal};

struct ShaderFile {
    hash: String,
    stage: String,
    path: PathBuf,
}

struct Outcome {
    /// `ok`, `translate`, `compile`, `function`.
    step: &'static str,
    /// The refusal's text (empty when `ok`).
    what: String,
    source_len: usize,
    translate: Duration,
    compile: Duration,
}

fn parallel<T: Send>(count: usize, jobs: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(count));
    std::thread::scope(|s| {
        for _ in 0..jobs.min(count.max(1)) {
            // (deep recursion in the structured emitter on long programs)
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        mine.push((i, objc2::rc::autoreleasepool(|_| work(i))));
                    }
                    done.lock().unwrap().append(&mut mine);
                })
                .expect("a worker thread");
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, t)| t).collect()
}

/// A message with its numbers and names taken out, so that the same refusal of different
/// shaders counts as one.
fn generalize(s: &str) -> String {
    let first = s
        .lines()
        .find(|l| l.contains("error:"))
        .unwrap_or(s.lines().next().unwrap_or(""));
    let first = first.split("error:").last().unwrap_or(first).trim();
    let mut out = String::new();
    let mut in_number = false;
    for ch in first.chars() {
        if ch.is_ascii_digit() {
            if !in_number {
                out.push('#');
            }
            in_number = true;
        } else {
            in_number = false;
            out.push(ch);
        }
    }
    out.chars().take(160).collect()
}

fn main() {
    let mut it = std::env::args().skip(1);
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut dump = None;
    let mut reference = None;
    let mut cache = None;
    let mut only: Option<String> = None;
    let mut stage: Option<String> = None;
    let mut jobs = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut compile = true;
    let mut out = None;
    let mut limit = usize::MAX;
    let mut config = MslConfig::default();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} takes a value"));
        match a.as_str() {
            "--dump" => dump = Some(PathBuf::from(value("--dump"))),
            "--ref" => reference = Some(PathBuf::from(value("--ref"))),
            "--cache" => cache = Some(PathBuf::from(value("--cache"))),
            "--only" => only = Some(value("--only")),
            "--stage" => stage = Some(value("--stage")),
            "--jobs" => jobs = value("--jobs").parse().expect("--jobs takes a number"),
            "--limit" => limit = value("--limit").parse().expect("--limit takes a number"),
            "--out" => out = Some(PathBuf::from(value("--out"))),
            "--no-compile" => compile = false,
            "--bounds" => config.bounds_check = true,
            "--air" => config.air = true,
            other if other.starts_with("--") => panic!("unknown option {other}"),
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    if inputs.is_empty() {
        eprintln!("usage: xsm-msl <capture dir | containers...> [options]");
        std::process::exit(2);
    }
    let mut files = Vec::new();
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
            let mut parts = name.split('.');
            let (Some(hash), Some(stage_name), Some("dxbc")) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if only.as_ref().is_some_and(|o| !hash.starts_with(o.as_str()))
                || stage.as_ref().is_some_and(|s| s != stage_name)
            {
                continue;
            }
            files.push(ShaderFile {
                hash: hash.to_owned(),
                stage: stage_name.to_owned(),
                path,
            });
        }
    }
    files.truncate(limit);
    for dir in dump.iter().chain(&reference) {
        std::fs::create_dir_all(dir).expect("the output directory");
    }
    // (as `Translator` sets them: Apple GPUs run 32 lanes and have no 64-bit floats)
    // (`XSM_WAVE=64`: the program as the console runs it, 64 lanes to a wave. No Apple GPU runs
    // that: for reading (`--dump --no-compile`), the wave functions standing for 64-lane ones.)
    victory_shader::emit::set_host_max_wave(
        std::env::var("XSM_WAVE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32),
    );
    victory_shader::emit::set_host_doubles(false);
    let device = metal::system_default_device().expect("a Metal device");
    // (`--bounds`: the reference with the converter's bounds checks too)
    let mut reference_options = Options::default();
    reference_options.convert.compatibility_flags = u32::from(config.bounds_check);
    let translator = reference
        .as_ref()
        .map(|_| Translator::with_cache(reference_options, cache.clone()).expect("the converter"));
    let started = Instant::now();
    let done = AtomicUsize::new(0);
    let results = parallel(files.len(), jobs.max(1), |i| {
        let f = &files[i];
        let container = std::fs::read(&f.path).expect("the container");
        let t0 = Instant::now();
        let translated = std::panic::catch_unwind(|| translate_msl(&container, &config));
        let translate = t0.elapsed();
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n % 500 == 0 {
            eprintln!(
                "{n} of {} ({:.0} s)",
                files.len(),
                started.elapsed().as_secs_f64()
            );
        }
        if let (Some(dir), Some(translator)) = (&reference, &translator)
            && let Some(st) = Stage::from_name(&f.stage)
        {
            match translator.translate(&container, st, None) {
                Ok(shader) => {
                    let _ = std::fs::write(
                        dir.join(format!("{}.{}.metallib", f.hash, f.stage)),
                        &shader.metallib,
                    );
                    let _ = std::fs::write(
                        dir.join(format!("{}.{}.json", f.hash, f.stage)),
                        &shader.reflection_json,
                    );
                }
                Err(e) => {
                    let _ = std::fs::write(
                        dir.join(format!("{}.{}.err", f.hash, f.stage)),
                        e.to_string(),
                    );
                }
            }
        }
        let output = match translated {
            Ok(Ok((_, o))) => o,
            Ok(Err(e)) => {
                return Outcome {
                    step: "translate",
                    what: e.to_string(),
                    source_len: 0,
                    translate,
                    compile: Duration::ZERO,
                };
            }
            Err(panic) => {
                let what = panic
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                return Outcome {
                    step: "translate",
                    what: format!("panicked: {what}"),
                    source_len: 0,
                    translate,
                    compile: Duration::ZERO,
                };
            }
        };
        if let Some(dir) = &dump {
            let _ = std::fs::write(
                dir.join(format!("{}.{}.metal", f.hash, f.stage)),
                &output.source,
            );
            let _ = std::fs::write(
                dir.join(format!("{}.{}.msl.json", f.hash, f.stage)),
                &output.reflection_json,
            );
        }
        if !compile {
            return Outcome {
                step: "ok",
                what: String::new(),
                source_len: output.source.len(),
                translate,
                compile: Duration::ZERO,
            };
        }
        if config.air {
            // (AIR text: assembled by the toolchain, the library made of its bytes)
            let t1 = Instant::now();
            let made = xenora_shader_metal::msl::compiler()
                .ok_or_else(|| "no Metal toolchain".to_owned())
                .and_then(|c| xenora_shader_metal::msl::assemble(c, &output.source))
                .and_then(|bytes| {
                    let library = device
                        .newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&bytes))
                        .map_err(|e| e.localizedDescription().to_string())?;
                    library
                        .newFunctionWithName(&NSString::from_str("main0"))
                        .map(|_| ())
                        .ok_or_else(|| "the library has no function main0".to_owned())
                });
            let compile = t1.elapsed();
            let (step, what) = match made {
                Ok(()) => ("ok", String::new()),
                Err(e) => ("compile", e),
            };
            if let (Some(dir), false) = (&dump, what.is_empty()) {
                let _ = std::fs::write(dir.join(format!("{}.{}.err", f.hash, f.stage)), &what);
            }
            return Outcome {
                step,
                what,
                source_len: output.source.len(),
                translate,
                compile,
            };
        }
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(objc2_metal::MTLMathFloatingPointFunctions::Fast);
        let t1 = Instant::now();
        let made = device
            .newLibraryWithSource_options_error(&NSString::from_str(&output.source), Some(&opts));
        let compile = t1.elapsed();
        let (step, what) = match made {
            Ok(library) => match library.newFunctionWithName(&NSString::from_str("main0")) {
                Some(_) => ("ok", String::new()),
                None => ("function", "the library has no function main0".to_owned()),
            },
            Err(e) => ("compile", e.localizedDescription().to_string()),
        };
        if let (Some(dir), false) = (&dump, what.is_empty()) {
            let _ = std::fs::write(dir.join(format!("{}.{}.err", f.hash, f.stage)), &what);
        }
        Outcome {
            step,
            what,
            source_len: output.source.len(),
            translate,
            compile,
        }
    });
    let wall = started.elapsed();

    // Per stage: counts by step; then the refusals by generalised text.
    let mut by_stage: BTreeMap<&str, [usize; 4]> = BTreeMap::new();
    let mut reasons: BTreeMap<(&'static str, String), (usize, String)> = BTreeMap::new();
    let (mut bytes, mut t_translate, mut t_compile) = (0usize, Duration::ZERO, Duration::ZERO);
    for (f, r) in files.iter().zip(&results) {
        let row = by_stage.entry(f.stage.as_str()).or_default();
        row[0] += 1;
        match r.step {
            "ok" => row[3] += 1,
            "translate" => row[1] += 1,
            _ => row[2] += 1,
        }
        if r.step != "ok" {
            let e = reasons
                .entry((r.step, generalize(&r.what)))
                .or_insert((0, f.hash.clone()));
            e.0 += 1;
        }
        bytes += r.source_len;
        t_translate += r.translate;
        t_compile += r.compile;
    }
    let mut text = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(
        text,
        "direct MSL emission of {} ({} shaders; compile on the device: {})",
        inputs[0].display(),
        files.len(),
        if compile {
            "yes"
        } else {
            "NO: translated only"
        }
    );
    let _ = writeln!(
        text,
        "\n{:<10} {:>9} {:>17} {:>15} {:>9}",
        "stage", "captured", "translate failed", "compile failed", "ok"
    );
    let mut total = [0usize; 4];
    for (stage, row) in &by_stage {
        let _ = writeln!(
            text,
            "{:<10} {:>9} {:>17} {:>15} {:>9}",
            stage, row[0], row[1], row[2], row[3]
        );
        for k in 0..4 {
            total[k] += row[k];
        }
    }
    let _ = writeln!(
        text,
        "{:<10} {:>9} {:>17} {:>15} {:>9}",
        "all", total[0], total[1], total[2], total[3]
    );
    let _ = writeln!(text, "\nrefusals (step, count, an example shader, text)");
    let mut list: Vec<_> = reasons.into_iter().collect();
    list.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for ((step, what), (n, example)) in &list {
        let _ = writeln!(text, "{n:>6}  {step:<9}  [{example}]  {what}");
    }
    let _ = writeln!(
        text,
        "\nMSL bytes {bytes}; translate {:.1} s, compile {:.1} s (summed over threads); wall {:.1} s on {jobs} threads",
        t_translate.as_secs_f64(),
        t_compile.as_secs_f64(),
        wall.as_secs_f64()
    );
    print!("{text}");
    if let Some(path) = out {
        let mut tsv =
            String::from("hash\tstage\tstep\tmsl_bytes\ttranslate_ms\tcompile_ms\twhat\n");
        for (f, r) in files.iter().zip(&results) {
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}",
                f.hash,
                f.stage,
                r.step,
                r.source_len,
                r.translate.as_secs_f64() * 1e3,
                r.compile.as_secs_f64() * 1e3,
                r.what
                    .replace(['\n', '\t'], " ")
                    .chars()
                    .take(400)
                    .collect::<String>()
            );
        }
        std::fs::write(&path, tsv).expect("the results file");
        let summary = Path::new(&path).with_extension("summary.txt");
        std::fs::write(summary, &text).expect("the summary");
    }
}
