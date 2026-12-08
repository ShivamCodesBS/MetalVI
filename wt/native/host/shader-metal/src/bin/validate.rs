//! `xsm-validate <capture dir>`: runs every captured shader container
//! (`XH_DUMP_SHADERS`) through the chain, makes an `MTLLibrary` of each on the
//! system default device, builds the pipeline state of every captured
//! pipeline, and reports what worked. Nothing is counted as working that did
//! not: a shader that does not convert is a failure in the table, and a
//! pipeline one of whose shaders failed is listed as not built.
//!
//! ```text
//! cd host && cargo build -p xenora-shader-metal && \
//!   ./target/x86_64-apple-darwin/debug/xsm-validate /path/to/GTA/analysis/shaders/captured
//! ```
//!
//! Options: `--out <tsv>` (per-shader results; default
//! `<capture>/../validation.tsv`, with `validation-pipelines.tsv` and
//! `validation-summary.txt` beside it), `--cache <dir>` / `--no-cache`,
//! `--jobs <n>`, `--only <hash prefix>` and `--stage <name>` (shaders, and
//! the pipelines made of them alone), `--no-pipelines`, `--root-views tables`, `--min-macos <version>`, `--compat <flags>` (the converter's
//! compatibility flags; 1: bounds checks),
//! `--backend msl` (victory-shader's own Metal Shading Language source through the `metal`
//! compiler instead of DXIL through the converter),
//! `--gpu-family <n>`, `--wave <lanes>` (victory-shader's host wave width;
//! 0: unknown).
//!
//! The converter is a large C++ library, and a shader that makes it abort
//! would take the run with it. So each conversion leaves a marker under
//! `<cache>/inflight` while it runs; a run that finds markers from a run that
//! died converts each of those shaders alone in a child process (`--probe`),
//! and the ones that kill the child are listed under `<cache>/crashed` and
//! reported as such instead of being tried again.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use objc2_metal::MTLDevice as _;
use serde_json::Value;
use xenora_shader_metal::metal::{self, BlendTarget, Function, GraphicsState, InputElement};
use xenora_shader_metal::{Error, MetalShader, Options, RootViews, Stage, Translator};

struct Args {
    /// `--probe <hash>`: convert this one shader and exit.
    probe: Option<String>,
    capture: PathBuf,
    out: PathBuf,
    cache: Option<PathBuf>,
    jobs: usize,
    only: Option<String>,
    /// `--stage <name>`: shaders of this stage only.
    stage: Option<String>,
    pipelines: bool,
    options: Options,
}

fn args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut capture = None;
    let mut out = None;
    let mut cache = None;
    let mut no_cache = false;
    let mut jobs = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut only = None;
    let mut pipelines = true;
    let mut options = Options::default();
    let mut probe = None;
    let mut stage = None;
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} takes a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--cache" => cache = Some(PathBuf::from(value("--cache")?)),
            "--no-cache" => no_cache = true,
            "--jobs" => {
                jobs = value("--jobs")?
                    .parse()
                    .map_err(|_| "--jobs takes a number")?
            }
            "--only" => only = Some(value("--only")?),
            "--probe" => probe = Some(value("--probe")?),
            "--stage" => stage = Some(value("--stage")?),
            "--no-pipelines" => pipelines = false,
            "--root-views" => {
                options.root_views = match value("--root-views")?.as_str() {
                    "tables" => RootViews::Tables,
                    "descriptors" => RootViews::Descriptors,
                    other => return Err(format!("--root-views {other}: tables or descriptors")),
                }
            }
            "--backend" => {
                options.backend = match value("--backend")?.as_str() {
                    "msl" => xenora_shader_metal::Backend::Msl,
                    "air" => xenora_shader_metal::Backend::Air,
                    "converter" => xenora_shader_metal::Backend::Converter,
                    other => return Err(format!("--backend {other}: msl or converter")),
                }
            }
            "--min-macos" => options.convert.min_macos = value("--min-macos")?,
            "--compat" => {
                options.convert.compatibility_flags = value("--compat")?
                    .parse()
                    .map_err(|_| "--compat takes a number")?
            }
            "--gpu-family" => {
                options.convert.gpu_family = Some(
                    value("--gpu-family")?
                        .parse()
                        .map_err(|_| "--gpu-family takes a number")?,
                )
            }
            "--wave" => {
                options.host_max_wave = value("--wave")?
                    .parse()
                    .map_err(|_| "--wave takes a number")?
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ => capture = Some(PathBuf::from(a)),
        }
    }
    let capture = capture.ok_or("usage: xsm-validate <capture dir> [options]")?;
    let out = out.unwrap_or_else(|| {
        capture
            .parent()
            .unwrap_or(Path::new("."))
            .join("validation.tsv")
    });
    let cache = if no_cache {
        None
    } else {
        // (without a loaded game there is no state directory to ask xhost for)
        Some(cache.unwrap_or_else(|| {
            match std::env::var_os("XH_SHADER_METAL_CACHE").or_else(|| {
                std::env::var_os("XH_STATE_DIR")
                    .map(|d| PathBuf::from(d).join("shader-metal").into_os_string())
            }) {
                Some(dir) => PathBuf::from(dir),
                None => capture
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join("shader-metal-cache"),
            }
        }))
    };
    Ok(Args {
        probe,
        capture,
        out,
        cache,
        jobs: jobs.max(1),
        only,
        stage,
        pipelines,
        options,
    })
}

/// Runs `work` over `0..count` on `jobs` threads, each item inside an autorelease pool.
fn parallel<T: Send>(count: usize, jobs: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(count));
    std::thread::scope(|s| {
        for _ in 0..jobs.min(count.max(1)) {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    mine.push((i, objc2::rc::autoreleasepool(|_| work(i))));
                }
                done.lock().unwrap().append(&mut mine);
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, t)| t).collect()
}

struct ShaderFile {
    hash: String,
    stage_name: String,
    path: PathBuf,
}

struct ShaderResult {
    container_len: usize,
    /// The chain's result.
    shader: Result<MetalShader, Error>,
    /// The library and function, when the chain gave a metallib.
    function: Option<Result<Function, String>>,
    library_time: Duration,
}

impl ShaderResult {
    /// Why no pipeline can be built with this shader (`None`: one can).
    fn unusable(&self) -> Option<String> {
        match (&self.shader, &self.function) {
            (Err(e), _) => Some(e.category()),
            (Ok(_), Some(Err(_))) => Some("library creation failed".into()),
            (Ok(_), None) => Some("no library".into()),
            (Ok(_), Some(Ok(_))) => None,
        }
    }
}

struct Pipeline {
    key: String,
    kind: String,
    /// (stage name, shader hash)
    shaders: Vec<(String, String)>,
    state: GraphicsState,
}

fn pipeline(path: &Path) -> Result<Pipeline, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let u = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64).unwrap_or(0) as u32;
    let b = |v: &Value, key: &str| v.get(key).and_then(Value::as_bool).unwrap_or(false);
    let list = |v: &Value, key: &str| {
        v.get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let shaders = list(&v, "shaders")
        .iter()
        .map(|s| {
            (
                s.get("stage")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                s.get("hash")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect();
    let blend = v.get("blend").cloned().unwrap_or(Value::Null);
    let state = GraphicsState {
        topology_type: u(&v, "topology_type"),
        rt_formats: list(&v, "rt_formats_host")
            .iter()
            .map(|f| f.as_u64().unwrap_or(0) as u32)
            .collect(),
        depth_format: u(&v, "depth_format_host"),
        sample_count: u(&v, "sample_count").max(1),
        alpha_to_coverage: b(&blend, "alpha_to_coverage"),
        independent_blend: b(&blend, "independent"),
        blend: list(&blend, "targets")
            .iter()
            .map(|t| BlendTarget {
                enable: b(t, "enable"),
                src: u(t, "src"),
                dst: u(t, "dst"),
                op: u(t, "op"),
                src_alpha: u(t, "src_alpha"),
                dst_alpha: u(t, "dst_alpha"),
                op_alpha: u(t, "op_alpha"),
                write_mask: u(t, "write_mask") as u8,
            })
            .collect(),
        inputs: list(&v, "input_layout")
            .iter()
            .map(|e| InputElement {
                semantic: e
                    .get("semantic")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                index: u(e, "index"),
                format: u(e, "format_host"),
                slot: u(e, "slot"),
                offset: u(e, "offset"),
                per_instance: u(e, "class") == 1,
                step_rate: u(e, "step"),
            })
            .collect(),
    };
    Ok(Pipeline {
        key: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned(),
        kind: v
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        shaders,
        state,
    })
}

/// What the Metal pipeline state of a captured pipeline depends on: captured
/// pipelines that differ only in what Metal sets at draw time (rasterizer,
/// depth-stencil state) share one.
fn metal_key(p: &Pipeline) -> String {
    format!("{:?}{:?}", p.shaders, p.state)
}

#[derive(Clone)]
enum Built {
    Ok(Duration),
    /// A shader of it did not get as far as a function: (stage, why).
    Skipped(String),
    Failed(String),
}

fn build(device: &metal::Device, p: &Pipeline, shaders: &HashMap<&str, ShaderResult>) -> Built {
    let mut found: Vec<(&str, &MetalShader, &Function)> = Vec::new();
    for (stage, hash) in &p.shaders {
        let Some(r) = shaders.get(hash.as_str()) else {
            return Built::Skipped(format!("{stage} shader {hash} is not in the capture"));
        };
        if let Some(why) = r.unusable() {
            return Built::Skipped(format!("{stage} shader: {why}"));
        }
        let (Ok(shader), Some(Ok(function))) = (&r.shader, &r.function) else {
            unreachable!()
        };
        found.push((stage, shader, function));
    }
    let find = |stage: &str| {
        found
            .iter()
            .find(|(s, ..)| *s == stage)
            .map(|(_, shader, f)| (*shader, *f))
    };
    let started = Instant::now();
    let made = if p.kind == "compute" {
        match find("compute") {
            Some((_, f)) => metal::compute_pipeline(device, f).map(drop),
            None => Err("no compute shader".into()),
        }
    } else if found
        .iter()
        .any(|(s, ..)| !matches!(*s, "vertex" | "pixel" | "mesh"))
    {
        return Built::Skipped(format!(
            "stages {:?}: only vertex, mesh, pixel and compute are translated",
            found.iter().map(|(s, ..)| *s).collect::<Vec<_>>()
        ));
    } else if let Some(ms) = find("mesh") {
        metal::mesh_pipeline(device, ms, find("pixel").map(|(_, f)| f), &p.state).map(drop)
    } else if let Some(vs) = find("vertex") {
        metal::render_pipeline(device, vs, find("pixel").map(|(_, f)| f), &p.state).map(drop)
    } else {
        Err("no vertex or mesh shader".into())
    };
    match made {
        Ok(()) => Built::Ok(started.elapsed()),
        Err(e) => Built::Failed(e),
    }
}

fn clean(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// An error text with what differs from shader to shader taken out, so that
/// equal causes count together.
fn generalize(s: &str) -> String {
    let mut out = String::new();
    let mut digits = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !digits {
                out.push('#');
            }
            digits = true;
        } else {
            digits = false;
            out.push(c);
        }
    }
    out.chars().take(160).collect()
}

struct Stats {
    values: Vec<Duration>,
}

impl Stats {
    fn of(mut values: Vec<Duration>) -> Stats {
        values.sort();
        Stats { values }
    }
    fn at(&self, q: f64) -> Duration {
        if self.values.is_empty() {
            return Duration::ZERO;
        }
        self.values[((self.values.len() - 1) as f64 * q).round() as usize]
    }
    fn total(&self) -> Duration {
        self.values.iter().sum()
    }
    fn line(&self) -> String {
        format!(
            "n {:>5}  median {:>9.3} ms  p95 {:>9.3} ms  max {:>9.3} ms  total {:>8.2} s",
            self.values.len(),
            self.at(0.5).as_secs_f64() * 1e3,
            self.at(0.95).as_secs_f64() * 1e3,
            self.at(1.0).as_secs_f64() * 1e3,
            self.total().as_secs_f64()
        )
    }
}

fn main() {
    let args = match args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let translator = match Translator::with_cache(args.options.clone(), args.cache.clone()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let Some(device) = metal::system_default_device() else {
        eprintln!("no Metal device");
        std::process::exit(1);
    };
    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "converter: {}",
        translator.converter_path().display()
    );
    let _ = writeln!(summary, "device: {}", device.name());
    let _ = writeln!(summary, "options: {:?}", args.options);
    let _ = writeln!(
        summary,
        "cache: {}",
        args.cache
            .as_ref()
            .map_or("none".to_owned(), |d| d.display().to_string())
    );

    // The shaders.
    let mut files: Vec<ShaderFile> = std::fs::read_dir(args.capture.join("shaders"))
        .map(|d| {
            d.flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let mut parts = name.strip_suffix(".dxbc")?.split('.');
                    let (hash, stage) = (parts.next()?.to_owned(), parts.next()?.to_owned());
                    Some(ShaderFile {
                        hash,
                        stage_name: stage,
                        path: e.path(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    if let Some(only) = &args.only {
        files.retain(|f| f.hash.starts_with(only.as_str()));
    }
    if let Some(stage) = &args.stage {
        // (one stage, or several with commas between: the draw stages together, so that
        // their pipelines are built too)
        files.retain(|f| stage.split(',').any(|s| s == f.stage_name));
    }
    files.sort_by(|a, b| a.hash.cmp(&b.hash));
    let convert = |f: &ShaderFile| -> (usize, Result<MetalShader, Error>) {
        let bytes = match std::fs::read(&f.path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{}: {e}", f.path.display());
                Vec::new()
            }
        };
        let shader = match Stage::from_name(&f.stage_name) {
            // (`XSM_RECT_CONT=<corner>`: vertex shaders as the second half of rectangle lists.)
            // (`XSM_MESH_CAP=<n>`: mesh shaders declare at most n vertices, as the runtime does for one Metal refuses as too large.)
            // (`XH_SHADER_CLAMP_LOADS`, `XH_SHADER_SQUARE_PLAIN`: the forms the runtime asks for, so
            // that a warm with the game's settings fills the entries the game reads: `policy`)
            Some(stage) => victory_shader::emit::with_load_form(
                xenora_shader_metal::policy::load_form(&f.hash, &bytes, stage).0,
                || {
                    translator.translate_variant(
                        &bytes,
                        stage,
                        None,
                        std::env::var("XSM_MESH_CAP")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .filter(|_| stage == xenora_shader_metal::Stage::Mesh)
                            .unwrap_or(0),
                        None,
                        std::env::var("XSM_RECT_CONT")
                            .ok()
                            .and_then(|v| v.parse().ok()),
                    )
                },
            ),
            None => Err(Error::Translate(victory_shader::ShaderError::Unsupported {
                offset: 0,
                what: "a stage victory-shader does not translate",
            })),
        };
        (bytes.len(), shader)
    };
    if let Some(hash) = &args.probe {
        // A child of a run that is finding out which shader killed the last one.
        if let Some(f) = files.iter().find(|f| &f.hash == hash) {
            let (_, shader) = convert(f);
            if let Ok(shader) = &shader {
                let _ = Function::new(&device, shader);
            }
        }
        return;
    }
    // Markers of conversions under way, and the shaders known to kill the converter.
    let state = args
        .cache
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("xsm-validate"));
    let (inflight, crashed_dir) = (state.join("inflight"), state.join("crashed"));
    for dir in [&inflight, &crashed_dir] {
        let _ = std::fs::create_dir_all(dir);
    }
    let names = |dir: &Path| -> Vec<String> {
        std::fs::read_dir(dir)
            .map(|d| {
                d.flatten()
                    .filter_map(|e| e.file_name().into_string().ok())
                    .collect()
            })
            .unwrap_or_default()
    };
    for hash in names(&inflight) {
        eprintln!("{hash} was being converted when a run died: converting it alone");
        let status = std::env::current_exe().and_then(|exe| {
            std::process::Command::new(exe)
                .args(std::env::args_os().skip(1))
                .args(["--probe", &hash])
                .status()
        });
        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!("  {hash}: the child ended with {s}");
                let _ = std::fs::write(crashed_dir.join(&hash), s.to_string());
            }
            Err(e) => eprintln!("  {hash}: no child: {e}"),
        }
        let _ = std::fs::remove_file(inflight.join(&hash));
    }
    let crashed: HashMap<String, String> = names(&crashed_dir)
        .into_iter()
        .map(|hash| {
            let how = std::fs::read_to_string(crashed_dir.join(&hash)).unwrap_or_default();
            (hash, how)
        })
        .collect();
    eprintln!("{} shader containers, {} jobs", files.len(), args.jobs);
    let started = Instant::now();
    let progress = AtomicUsize::new(0);
    let results: Vec<ShaderResult> = parallel(files.len(), args.jobs, |i| {
        let f = &files[i];
        let n = progress.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(1000) {
            eprintln!("  {n} shaders, {:.1} s", started.elapsed().as_secs_f64());
        }
        if let Some(how) = crashed.get(&f.hash) {
            let container_len = std::fs::metadata(&f.path).map_or(0, |m| m.len() as usize);
            return ShaderResult {
                container_len,
                shader: Err(Error::ConverterDied(how.clone())),
                function: None,
                library_time: Duration::ZERO,
            };
        }
        let marker = inflight.join(&f.hash);
        let _ = std::fs::write(&marker, b"");
        let (container_len, shader) = convert(f);
        // `XSM_DUMP_LIBS=<dir>`: each converted shader's metallib and reflection, for looking at them with other tools.
        if let (Some(dir), Ok(s)) = (std::env::var_os("XSM_DUMP_LIBS"), &shader) {
            let dir = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(
                dir.join(format!("{}.{}.metallib", f.hash, s.entry_point)),
                &s.metallib,
            );
            let _ = std::fs::write(dir.join(format!("{}.json", f.hash)), &s.reflection_json);
        }
        let library_started = Instant::now();
        let function = shader.as_ref().ok().map(|s| Function::new(&device, s));
        let _ = std::fs::remove_file(&marker);
        ShaderResult {
            container_len,
            shader,
            function,
            library_time: library_started.elapsed(),
        }
    });
    let shader_wall = started.elapsed();
    let by_hash: HashMap<&str, ShaderResult> =
        files.iter().map(|f| f.hash.as_str()).zip(results).collect();

    // The pipelines.
    let mut pipelines: Vec<Pipeline> = Vec::new();
    if args.pipelines {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(args.capture.join("pipelines"))
            .map(|d| {
                d.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "json"))
                    .collect()
            })
            .unwrap_or_default();
        paths.sort();
        let parsed = parallel(paths.len(), args.jobs, |i| pipeline(&paths[i]));
        for (path, p) in paths.iter().zip(parsed) {
            match p {
                Ok(p) => {
                    if (args.only.is_none() && args.stage.is_none())
                        || p.shaders
                            .iter()
                            .all(|(_, h)| by_hash.contains_key(h.as_str()))
                    {
                        pipelines.push(p);
                    }
                }
                Err(e) => eprintln!("{}: {e}", path.display()),
            }
        }
    }
    let mut distinct: Vec<usize> = Vec::new();
    let mut slot_of: Vec<usize> = Vec::with_capacity(pipelines.len());
    {
        let mut seen: HashMap<String, usize> = HashMap::new();
        for (i, p) in pipelines.iter().enumerate() {
            let slot = *seen.entry(metal_key(p)).or_insert_with(|| {
                distinct.push(i);
                distinct.len() - 1
            });
            slot_of.push(slot);
        }
    }
    eprintln!(
        "{} captured pipelines, {} distinct Metal pipeline states",
        pipelines.len(),
        distinct.len()
    );
    let started = Instant::now();
    let progress = AtomicUsize::new(0);
    let built: Vec<Built> = parallel(distinct.len(), args.jobs, |i| {
        let n = progress.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(2000) {
            eprintln!(
                "  {n} pipeline states, {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }
        build(&device, &pipelines[distinct[i]], &by_hash)
    });
    let pipeline_wall = started.elapsed();

    // Per shader: the pipelines it is part of.
    let mut per_shader: HashMap<&str, [usize; 3]> = HashMap::new();
    let mut first_failure: HashMap<&str, String> = HashMap::new();
    for (p, &slot) in pipelines.iter().zip(&slot_of) {
        for (_, hash) in &p.shaders {
            let Some((hash, _)) = by_hash.get_key_value(hash.as_str()) else {
                continue;
            };
            let counts = per_shader.entry(hash).or_default();
            match &built[slot] {
                Built::Ok(_) => counts[0] += 1,
                Built::Skipped(_) => counts[1] += 1,
                Built::Failed(e) => {
                    counts[2] += 1;
                    first_failure.entry(hash).or_insert_with(|| e.clone());
                }
            }
        }
    }

    // The per-shader table.
    let mut tsv = String::from(
        "hash\tstage\tcontainer_bytes\tresult\tcategory\terror\tdxil_bytes\tmetallib_bytes\ttranslate_ms\tconvert_ms\tcached\tlibrary\tlibrary_error\tthreads_per_group\targument_buffer_bytes\tpipelines_built\tpipelines_not_built\tpipelines_failed\tfirst_pipeline_error\n",
    );
    for f in &files {
        let r = &by_hash[f.hash.as_str()];
        let counts = per_shader.get(f.hash.as_str()).copied().unwrap_or_default();
        let (result, category, error, numbers) = match &r.shader {
            Ok(s) => (
                "converted",
                String::new(),
                String::new(),
                format!(
                    "{}\t{}\t{:.3}\t{:.3}\t{}",
                    s.dxil_len,
                    s.metallib.len(),
                    s.timing.translate.as_secs_f64() * 1e3,
                    s.timing.convert.as_secs_f64() * 1e3,
                    s.timing.cached
                ),
            ),
            Err(e) => {
                let result = match e {
                    Error::Convert(_) | Error::Reflection(_) | Error::ConverterDied(_) => {
                        "convert_failed"
                    }
                    _ => "translate_failed",
                };
                (
                    result,
                    e.category(),
                    clean(&e.to_string()),
                    "\t\t\t\t".to_owned(),
                )
            }
        };
        let (library, library_error) = match &r.function {
            Some(Ok(_)) => ("ok", String::new()),
            Some(Err(e)) => ("failed", clean(e)),
            None => ("", String::new()),
        };
        let (threads, arguments) = match &r.shader {
            Ok(s) => (
                s.threads_per_group()
                    .map_or(String::new(), |t| format!("{}x{}x{}", t[0], t[1], t[2])),
                s.arguments.size.to_string(),
            ),
            Err(_) => (String::new(), String::new()),
        };
        let _ = writeln!(
            tsv,
            "{}\t{}\t{}\t{result}\t{category}\t{error}\t{numbers}\t{library}\t{library_error}\t{threads}\t{arguments}\t{}\t{}\t{}\t{}",
            f.hash,
            f.stage_name,
            r.container_len,
            counts[0],
            counts[1],
            counts[2],
            first_failure
                .get(f.hash.as_str())
                .map_or(String::new(), |e| clean(e))
        );
    }
    if let Some(parent) = args.out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = std::fs::write(&args.out, &tsv) {
        eprintln!("{}: {e}", args.out.display());
    }
    if args.pipelines {
        let mut tsv = String::from("pipeline\tkind\tshaders\tresult\tdetail\tbuild_ms\n");
        for (p, &slot) in pipelines.iter().zip(&slot_of) {
            let shaders: Vec<String> = p.shaders.iter().map(|(s, h)| format!("{s}:{h}")).collect();
            let (result, detail, ms) = match &built[slot] {
                Built::Ok(t) => (
                    "built",
                    String::new(),
                    format!("{:.3}", t.as_secs_f64() * 1e3),
                ),
                Built::Skipped(why) => ("not_built", clean(why), String::new()),
                Built::Failed(e) => ("failed", clean(e), String::new()),
            };
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{result}\t{detail}\t{ms}",
                p.key,
                p.kind,
                shaders.join("+")
            );
        }
        let path = args.out.with_file_name("validation-pipelines.tsv");
        if let Err(e) = std::fs::write(&path, &tsv) {
            eprintln!("{}: {e}", path.display());
        }
    }

    // The summary.
    let stages: Vec<&str> = {
        let mut s: Vec<&str> = files.iter().map(|f| f.stage_name.as_str()).collect();
        s.sort();
        s.dedup();
        s
    };
    let count = |stage: &str, pred: &dyn Fn(&ShaderResult) -> bool| {
        files
            .iter()
            .filter(|f| f.stage_name == stage && pred(&by_hash[f.hash.as_str()]))
            .count()
    };
    let _ = writeln!(summary, "\nSHADERS by stage");
    let _ = writeln!(
        summary,
        "{:<10} {:>9} {:>17} {:>15} {:>15} {:>9}",
        "stage", "captured", "translate failed", "convert failed", "library failed", "usable"
    );
    let mut totals = [0usize; 5];
    for stage in &stages {
        let row = [
            count(stage, &|_| true),
            count(
                stage,
                &|r| matches!(&r.shader, Err(e) if !matches!(e, Error::Convert(_) | Error::Reflection(_) | Error::ConverterDied(_))),
            ),
            count(stage, &|r| {
                matches!(
                    &r.shader,
                    Err(Error::Convert(_) | Error::Reflection(_) | Error::ConverterDied(_))
                )
            }),
            count(stage, &|r| matches!(&r.function, Some(Err(_)))),
            count(stage, &|r| r.unusable().is_none()),
        ];
        for (t, v) in totals.iter_mut().zip(row) {
            *t += v;
        }
        let _ = writeln!(
            summary,
            "{:<10} {:>9} {:>17} {:>15} {:>15} {:>9}",
            stage, row[0], row[1], row[2], row[3], row[4]
        );
    }
    let _ = writeln!(
        summary,
        "{:<10} {:>9} {:>17} {:>15} {:>15} {:>9}",
        "all", totals[0], totals[1], totals[2], totals[3], totals[4]
    );

    let mut categories: BTreeMap<(String, &str), usize> = BTreeMap::new();
    let mut payloads: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut library_errors: BTreeMap<String, usize> = BTreeMap::new();
    for f in &files {
        let r = &by_hash[f.hash.as_str()];
        if let Err(e) = &r.shader {
            *categories
                .entry((e.category(), f.stage_name.as_str()))
                .or_default() += 1;
            if let Error::Convert(c) = e {
                let entry = payloads
                    .entry(format!(
                        "{} {} ({}): {}",
                        c.step,
                        c.code,
                        c.code_name(),
                        generalize(&c.payload)
                    ))
                    .or_insert((0, f.hash.clone()));
                entry.0 += 1;
            }
        }
        if let Some(Err(e)) = &r.function {
            *library_errors.entry(generalize(e)).or_default() += 1;
        }
    }
    let _ = writeln!(summary, "\nFAILURE CATEGORIES (shaders)");
    let mut sorted: Vec<_> = categories.into_iter().collect();
    sorted.sort_by_key(|a| std::cmp::Reverse(a.1));
    for ((category, stage), n) in sorted {
        let _ = writeln!(summary, "{n:>6}  {stage:<8} {category}");
    }
    if !payloads.is_empty() {
        let _ = writeln!(
            summary,
            "\nCONVERTER ERRORS (code and payload, numbers generalized; an example shader)"
        );
        let mut sorted: Vec<_> = payloads.into_iter().collect();
        sorted.sort_by_key(|a| std::cmp::Reverse(a.1.0));
        for (text, (n, example)) in sorted {
            let _ = writeln!(summary, "{n:>6}  {text}  [{example}]");
        }
    }
    if !library_errors.is_empty() {
        let _ = writeln!(summary, "\nLIBRARY CREATION ERRORS");
        for (text, n) in library_errors {
            let _ = writeln!(summary, "{n:>6}  {text}");
        }
    }

    let fresh = |r: &ShaderResult| matches!(&r.shader, Ok(s) if !s.timing.cached);
    let converted: Vec<&ShaderResult> = by_hash.values().filter(|r| r.shader.is_ok()).collect();
    let timing = |pick: &dyn Fn(&MetalShader) -> Duration| {
        Stats::of(
            converted
                .iter()
                .filter_map(|r| r.shader.as_ref().ok())
                .map(pick)
                .collect(),
        )
    };
    let _ = writeln!(
        summary,
        "\nTIMES (converted shaders; as measured when each was converted)"
    );
    let _ = writeln!(
        summary,
        "victory-shader translate   {}",
        timing(&|s| s.timing.translate).line()
    );
    let _ = writeln!(
        summary,
        "converter compile          {}",
        timing(&|s| s.timing.convert).line()
    );
    let _ = writeln!(
        summary,
        "both                       {}",
        timing(&|s| s.timing.translate + s.timing.convert).line()
    );
    let _ = writeln!(
        summary,
        "newLibraryWithData+function {}",
        Stats::of(
            by_hash
                .values()
                .filter(|r| r.function.is_some())
                .map(|r| r.library_time)
                .collect()
        )
        .line()
    );
    let _ = writeln!(
        summary,
        "this run: {} converted now, {} read from the cache; shader phase {:.1} s wall on {} threads",
        converted.iter().filter(|r| fresh(r)).count(),
        converted.iter().filter(|r| !fresh(r)).count(),
        shader_wall.as_secs_f64(),
        args.jobs
    );
    let sizes = |pick: &dyn Fn(&MetalShader) -> usize| -> usize {
        converted
            .iter()
            .filter_map(|r| r.shader.as_ref().ok())
            .map(pick)
            .sum()
    };
    let _ = writeln!(
        summary,
        "bytes: containers {} -> DXIL {} -> metallib {}",
        by_hash.values().map(|r| r.container_len).sum::<usize>(),
        sizes(&|s| s.dxil_len as usize),
        sizes(&|s| s.metallib.len())
    );

    if args.pipelines {
        let _ = writeln!(
            summary,
            "\nPIPELINES by kind (captured; distinct Metal pipeline states in brackets)"
        );
        let _ = writeln!(
            summary,
            "{:<14} {:>16} {:>16} {:>26} {:>16}",
            "stages", "captured", "built", "not built (shader failed)", "failed in Metal"
        );
        let mut rows: BTreeMap<String, [[usize; 2]; 4]> = BTreeMap::new();
        let mut first_of_slot = vec![true; distinct.len()];
        for (p, &slot) in pipelines.iter().zip(&slot_of) {
            let kind = p
                .shaders
                .iter()
                .map(|(s, _)| s.as_str())
                .collect::<Vec<_>>()
                .join("+");
            let first = std::mem::replace(&mut first_of_slot[slot], false);
            let column = match &built[slot] {
                Built::Ok(_) => 1,
                Built::Skipped(_) => 2,
                Built::Failed(_) => 3,
            };
            for kind in [kind.as_str(), "all"] {
                let row = rows.entry(kind.to_owned()).or_default();
                for c in [0, column] {
                    row[c][0] += 1;
                    row[c][1] += usize::from(first);
                }
            }
        }
        let cell = |c: [usize; 2]| format!("{} [{}]", c[0], c[1]);
        for (kind, row) in &rows {
            if kind != "all" {
                let _ = writeln!(
                    summary,
                    "{:<14} {:>16} {:>16} {:>26} {:>16}",
                    kind,
                    cell(row[0]),
                    cell(row[1]),
                    cell(row[2]),
                    cell(row[3])
                );
            }
        }
        if let Some(row) = rows.get("all") {
            let _ = writeln!(
                summary,
                "{:<14} {:>16} {:>16} {:>26} {:>16}",
                "all",
                cell(row[0]),
                cell(row[1]),
                cell(row[2]),
                cell(row[3])
            );
        }
        let mut reasons: BTreeMap<String, [usize; 2]> = BTreeMap::new();
        let mut first_of_slot = vec![true; distinct.len()];
        for &slot in &slot_of {
            let first = std::mem::replace(&mut first_of_slot[slot], false);
            let reason = match &built[slot] {
                Built::Ok(_) => continue,
                Built::Skipped(why) => format!("not built: {why}"),
                Built::Failed(e) => format!("FAILED: {}", generalize(e)),
            };
            let r = reasons.entry(reason).or_default();
            r[0] += 1;
            r[1] += usize::from(first);
        }
        let _ = writeln!(summary, "\nPIPELINE REASONS (captured [distinct])");
        let mut sorted: Vec<_> = reasons.into_iter().collect();
        sorted.sort_by_key(|a| std::cmp::Reverse(a.1[0]));
        for (reason, n) in sorted {
            let _ = writeln!(summary, "{:>6} [{:>5}]  {reason}", n[0], n[1]);
        }
        let times = Stats::of(
            built
                .iter()
                .filter_map(|b| if let Built::Ok(t) = b { Some(*t) } else { None })
                .collect(),
        );
        let _ = writeln!(summary, "\npipeline state creation    {}", times.line());
        let _ = writeln!(
            summary,
            "pipeline phase {:.1} s wall on {} threads",
            pipeline_wall.as_secs_f64(),
            args.jobs
        );
    }
    print!("{summary}");
    let path = args.out.with_file_name("validation-summary.txt");
    if let Err(e) = std::fs::write(&path, &summary) {
        eprintln!("{}: {e}", path.display());
    }
}
