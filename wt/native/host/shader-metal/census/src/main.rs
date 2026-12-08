//! `xsm-census <capture dir>`: the first half of the shader chain alone.
//! Every captured container (`XH_DUMP_SHADERS`) goes through
//! `victory_shader::emit::translate`; the DXIL is kept for the conversion
//! step, and what does not translate is counted by victory-shader's reason.
//!
//! This tool depends on victory-shader only, so unlike `xsm-validate` (whose
//! converter library is x86-64) it runs natively:
//!
//! ```text
//! cargo run -p xenora-shader-census --target aarch64-apple-darwin -- <capture dir>
//! ```
//!
//! Options: `--dxil <dir>` (write `<hash>.<stage>.dxil` there), `--out <tsv>`
//! (per-shader rows; default `<capture>/../translation.tsv`, the summary
//! beside it as `translation-summary.txt`), `--wave <lanes>` (the host's
//! widest wave for victory-shader, default 32 as on Apple GPUs; 0: unknown),
//! `--doubles` (a host with 64-bit floats; Apple GPUs have none),
//! `--jobs <n>`.
//!
//! Times are of this build on this machine: natively they say nothing of the
//! x86-64 build under Rosetta that `xhost` runs.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use victory_shader::{HwStage, ShaderError};

struct Row {
    hash: String,
    stage: String,
    container_len: usize,
    time: Duration,
    result: Result<Translated, ShaderError>,
}

struct Translated {
    stage: HwStage,
    dxil_len: usize,
    user_data_dwords: u32,
    root_cbvs: Vec<u8>,
    root_srvs: Vec<u8>,
    root_uavs: Vec<u8>,
    samplers: usize,
}

/// victory-shader's refusal without its code offset.
fn category(e: &ShaderError) -> String {
    match e {
        ShaderError::NotDxbc => "not a DXBC container".into(),
        ShaderError::Malformed(what) => format!("malformed: {what}"),
        ShaderError::Isa { reason, .. } => format!("GFX10 code: {reason}"),
        ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
    }
}

fn stats(mut values: Vec<Duration>) -> String {
    values.sort();
    let at = |q: f64| {
        values
            .get(((values.len().max(1) - 1) as f64 * q).round() as usize)
            .copied()
            .unwrap_or_default()
    };
    format!(
        "n {:>5}  median {:>9.3} ms  p95 {:>9.3} ms  max {:>10.3} ms  total {:>8.2} s",
        values.len(),
        at(0.5).as_secs_f64() * 1e3,
        at(0.95).as_secs_f64() * 1e3,
        at(1.0).as_secs_f64() * 1e3,
        values.iter().sum::<Duration>().as_secs_f64()
    )
}

fn main() {
    let mut capture = None;
    let (mut dxil, mut out) = (None, None);
    let mut wave = 32u32;
    let mut doubles = false;
    let mut jobs = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut value = || {
            it.next().unwrap_or_else(|| {
                eprintln!("{a} takes a value");
                std::process::exit(2)
            })
        };
        match a.as_str() {
            "--dxil" => dxil = Some(PathBuf::from(value())),
            "--out" => out = Some(PathBuf::from(value())),
            "--wave" => wave = value().parse().unwrap_or(32),
            "--jobs" => jobs = value().parse().unwrap_or(jobs).max(1),
            "--doubles" => doubles = true,
            _ => capture = Some(PathBuf::from(&a)),
        }
    }
    let Some(capture) = capture else {
        eprintln!(
            "usage: xsm-census <capture dir> [--dxil <dir>] [--out <tsv>] [--wave <lanes>] [--doubles] [--jobs <n>]"
        );
        std::process::exit(2);
    };
    let out = out.unwrap_or_else(|| {
        capture
            .parent()
            .unwrap_or(Path::new("."))
            .join("translation.tsv")
    });
    if let Some(dir) = &dxil
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        eprintln!("{}: {e}", dir.display());
        std::process::exit(1);
    }
    victory_shader::emit::set_host_max_wave(wave);
    // (as on Apple GPUs, which have no 64-bit floats, unless `--doubles`)
    victory_shader::emit::set_host_doubles(doubles);

    let mut files: Vec<(String, String, PathBuf)> = std::fs::read_dir(capture.join("shaders"))
        .map(|d| {
            d.flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let mut parts = name.strip_suffix(".dxbc")?.split('.');
                    Some((parts.next()?.to_owned(), parts.next()?.to_owned(), e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    eprintln!("{} containers, {jobs} jobs, host wave {wave}", files.len());
    let started = Instant::now();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((hash, stage, path)) = files.get(i) else {
                        break;
                    };
                    let bytes = std::fs::read(path).unwrap_or_default();
                    let t = Instant::now();
                    let result = victory_shader::emit::translate(&bytes);
                    let time = t.elapsed();
                    if let (Ok(h), Some(dir)) = (&result, &dxil)
                        && let Err(e) =
                            std::fs::write(dir.join(format!("{hash}.{stage}.dxil")), &h.dxil)
                    {
                        eprintln!("{hash}: {e}");
                    }
                    let result = result.map(|h| Translated {
                        stage: h.stage,
                        dxil_len: h.dxil.len(),
                        user_data_dwords: h.user_data_dwords(),
                        samplers: h.samplers.len(),
                        root_cbvs: h.root_cbvs,
                        root_srvs: h.root_srvs,
                        root_uavs: h.root_uavs,
                    });
                    rows.lock().unwrap().push(Row {
                        hash: hash.clone(),
                        stage: stage.clone(),
                        container_len: bytes.len(),
                        time,
                        result,
                    });
                }
            });
        }
    });
    let wall = started.elapsed();
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.hash.cmp(&b.hash));

    let mut tsv = String::from(
        "hash\tstage\tcontainer_bytes\tresult\tcategory\terror\tdxil_bytes\ttranslate_ms\tprogram\tuser_data_dwords\troot_cbvs\troot_srvs\troot_uavs\timmediate_samplers\n",
    );
    for r in &rows {
        let ms = r.time.as_secs_f64() * 1e3;
        let _ = match &r.result {
            Ok(t) => writeln!(
                tsv,
                "{}\t{}\t{}\ttranslated\t\t\t{}\t{ms:.3}\t{:?}\t{}\t{:?}\t{:?}\t{:?}\t{}",
                r.hash,
                r.stage,
                r.container_len,
                t.dxil_len,
                t.stage,
                t.user_data_dwords,
                t.root_cbvs,
                t.root_srvs,
                t.root_uavs,
                t.samplers
            ),
            Err(e) => writeln!(
                tsv,
                "{}\t{}\t{}\ttranslate_failed\t{}\t{e}\t\t{ms:.3}\t\t\t\t\t\t",
                r.hash,
                r.stage,
                r.container_len,
                category(e)
            ),
        };
    }
    if let Err(e) = std::fs::write(&out, tsv) {
        eprintln!("{}: {e}", out.display());
    }

    let mut summary = format!(
        "victory-shader translation of {} (host wave {wave}; {} build, {})\n\n{:<10} {:>9} {:>11} {:>7}\n",
        capture.display(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        std::env::consts::ARCH,
        "stage",
        "captured",
        "translated",
        "failed"
    );
    let mut by_stage: BTreeMap<&str, [usize; 2]> = BTreeMap::new();
    let mut categories: BTreeMap<(String, &str), (usize, &str)> = BTreeMap::new();
    for r in &rows {
        let counts = by_stage.entry(&r.stage).or_default();
        match &r.result {
            Ok(_) => counts[0] += 1,
            Err(e) => {
                counts[1] += 1;
                categories
                    .entry((category(e), &r.stage))
                    .or_insert((0, &r.hash))
                    .0 += 1;
            }
        }
    }
    let mut all = [0; 2];
    for (stage, c) in &by_stage {
        let _ = writeln!(
            summary,
            "{stage:<10} {:>9} {:>11} {:>7}",
            c[0] + c[1],
            c[0],
            c[1]
        );
        all = [all[0] + c[0], all[1] + c[1]];
    }
    let _ = writeln!(
        summary,
        "{:<10} {:>9} {:>11} {:>7}",
        "all",
        all[0] + all[1],
        all[0],
        all[1]
    );
    let _ = writeln!(
        summary,
        "\nfailures by victory-shader's reason (an example shader)"
    );
    for ((category, stage), (n, example)) in &categories {
        let _ = writeln!(summary, "{n:>6}  {stage:<8} {category}  [{example}]");
    }
    let _ = writeln!(summary, "\ntranslation time, this build");
    for stage in by_stage.keys() {
        let _ = writeln!(
            summary,
            "{stage:<10} {}",
            stats(
                rows.iter()
                    .filter(|r| &r.stage == stage)
                    .map(|r| r.time)
                    .collect()
            )
        );
    }
    let _ = writeln!(
        summary,
        "{:<10} {}",
        "all",
        stats(rows.iter().map(|r| r.time).collect())
    );
    let _ = writeln!(
        summary,
        "wall {:.1} s on {jobs} threads",
        wall.as_secs_f64()
    );
    let (containers, dxils): (usize, usize) = rows.iter().fold((0, 0), |(c, d), r| {
        (
            c + r.container_len,
            d + r.result.as_ref().map_or(0, |t| t.dxil_len),
        )
    });
    let _ = writeln!(summary, "bytes: containers {containers} -> DXIL {dxils}");
    print!("{summary}");
    let path = out.with_file_name("translation-summary.txt");
    if let Err(e) = std::fs::write(&path, &summary) {
        eprintln!("{}: {e}", path.display());
    }
}
