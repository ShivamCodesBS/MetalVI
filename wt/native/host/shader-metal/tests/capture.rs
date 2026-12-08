//! The chain on real shaders: needs a capture (`XH_DUMP_SHADERS`), the
//! converter library and a Metal device, so every test is `#[ignore]`d.
//!
//! `XSM_CAPTURE=<capture dir> cargo test -p xenora-shader-metal --test capture -- --ignored`
//! (default capture: `/path/to/GTA/analysis/shaders/captured`).

use std::path::PathBuf;

use xenora_shader_metal::rootsig::{HostRootSignature, Visibility};
use xenora_shader_metal::{ArgumentKind, Options, RootViews, Stage, Translator, metal};

fn capture() -> PathBuf {
    std::env::var_os("XSM_CAPTURE").map_or_else(
        || PathBuf::from("/path/to/GTA/analysis/shaders/captured"),
        PathBuf::from,
    )
}

/// The first `count` containers of a stage, by name.
fn containers(stage: &str, count: usize) -> Vec<Vec<u8>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(capture().join("shaders"))
        .expect("the capture's shaders")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(&format!(".{stage}.dxbc")))
        .collect();
    paths.sort();
    paths
        .iter()
        .take(count)
        .map(|p| std::fs::read(p).expect("a container"))
        .collect()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("xsm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
#[ignore = "needs a capture, the converter and a Metal device"]
fn shaders_of_each_stage_become_metal_functions() {
    let translator = Translator::with_cache(Options::default(), None).unwrap();
    let device = metal::system_default_device().expect("a Metal device");
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Mesh, Stage::Compute] {
        let mut made = 0;
        for container in containers(stage.name(), 8) {
            let Ok(shader) = translator.translate(&container, stage, None) else {
                continue;
            };
            assert_eq!(shader.stage, stage);
            assert_eq!(shader.entry_point, "main");
            // The argument buffer covers the user data the shader reads.
            let user = shader.arguments.entries.iter().find_map(|e| match e.kind {
                ArgumentKind::UserData { dwords } => Some(dwords),
                _ => None,
            });
            assert_eq!(user.unwrap_or(0), shader.host.user_data_dwords());
            assert!(
                shader
                    .arguments
                    .entries
                    .iter()
                    .all(|e| e.offset + e.size <= shader.arguments.size)
            );
            metal::Function::new(&device, &shader).unwrap();
            made += 1;
        }
        assert!(
            made > 0,
            "no {} shader of the first eight converts",
            stage.name()
        );
    }
}

#[test]
#[ignore = "needs a capture and the converter"]
fn the_cache_returns_what_was_converted() {
    let dir = scratch("cache");
    let translator = Translator::with_cache(Options::default(), Some(dir.clone())).unwrap();
    let container = &containers("pixel", 1)[0];
    let first = translator.translate(container, Stage::Pixel, None).unwrap();
    let second = translator.translate(container, Stage::Pixel, None).unwrap();
    assert!(!first.timing.cached && second.timing.cached);
    assert_eq!(first.metallib, second.metallib);
    assert_eq!(first.reflection, second.reflection);
    assert_eq!(first.arguments, second.arguments);
    assert_eq!(first.host, second.host);
    assert_eq!(first.root_signature, second.root_signature);
    // Other options are another entry.
    let tables = Translator::with_cache(
        Options {
            root_views: RootViews::Tables,
            ..Options::default()
        },
        Some(dir.clone()),
    )
    .unwrap();
    assert!(
        !tables
            .translate(container, Stage::Pixel, None)
            .unwrap()
            .timing
            .cached
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A root signature for two stages, as the Windows backend lays one out:
/// each shader compiles against it and finds its own parameters after the
/// other stage's.
#[test]
#[ignore = "needs a capture and the converter"]
fn a_pipeline_wide_signature_converts() {
    let translator = Translator::with_cache(Options::default(), None).unwrap();
    let pick = |stage: Stage| {
        containers(stage.name(), 64)
            .into_iter()
            .find(|c| matches!(translator.translate(c, stage, None), Ok(s) if s.host.user_data_dwords() > 0))
            .expect("a shader that reads user data")
    };
    let (vs, ps) = (pick(Stage::Vertex), pick(Stage::Pixel));
    let host = |c: &[u8]| victory_shader::emit::translate(c).unwrap();
    let (vs_host, ps_host) = (host(&vs), host(&ps));
    let root = HostRootSignature::for_pipeline(
        &[(&vs_host, Stage::Vertex), (&ps_host, Stage::Pixel)],
        RootViews::Descriptors,
    );
    assert!(
        root.params
            .iter()
            .any(|p| p.visibility == Visibility::Vertex)
    );
    assert!(
        root.params
            .iter()
            .any(|p| p.visibility == Visibility::Pixel)
    );
    let blob = root.serialize();
    let v = translator
        .translate(&vs, Stage::Vertex, Some(&blob))
        .unwrap();
    let p = translator
        .translate(&ps, Stage::Pixel, Some(&blob))
        .unwrap();
    // One layout for both: the same entries, the pixel stage's user data after the vertex stage's.
    assert_eq!(v.arguments, p.arguments);
    assert_eq!(v.root_signature, root);
    let user: Vec<u32> = v
        .arguments
        .entries
        .iter()
        .filter(|e| matches!(e.kind, ArgumentKind::UserData { .. }))
        .map(|e| e.offset)
        .collect();
    assert_eq!(user.len(), 2);
    assert!(user[0] < user[1]);
}

/// A pixel shader the title declares with a `uint` target (SV_Target1 of
/// `1cd9bc634417a981`, written to R32_UINT, a material-id target) keeps it
/// integer: the converter's reflection marks the target in `rt_index_int`.
#[test]
#[ignore = "needs a capture and the converter"]
fn integer_targets_stay_integer_outputs() {
    let translator = Translator::with_cache(Options::default(), None).unwrap();
    let path = capture().join("shaders/1cd9bc634417a981.pixel.dxbc");
    let Ok(container) = std::fs::read(&path) else {
        return;
    };
    let shader = translator
        .translate(&container, Stage::Pixel, None)
        .unwrap();
    eprintln!("{}", shader.reflection_json);
    match shader.reflection.stage {
        xenora_shader_metal::StageInfo::Fragment(f) => {
            assert_eq!((f.num_render_targets, f.rt_index_int), (2, 0b10))
        }
        other => panic!("{other:?}"),
    }
}

/// `XSM_REFLECT=<hash>,...`: prints the converter's fragment reflection of
/// those captured pixel shaders (how many targets, which integer).
#[test]
#[ignore = "needs a capture, the converter and a Metal device"]
fn print_fragment_reflection() {
    let Ok(list) = std::env::var("XSM_REFLECT") else {
        return;
    };
    let translator = Translator::with_cache(Options::default(), None).unwrap();
    for hash in list.split(',') {
        let path = capture().join("shaders").join(format!("{hash}.pixel.dxbc"));
        let Ok(bytes) = std::fs::read(&path) else {
            println!("{hash}: no container");
            continue;
        };
        match translator.translate(&bytes, Stage::Pixel, None) {
            Ok(s) => println!("{hash}: {:?}", s.reflection.stage),
            Err(e) => println!("{hash}: error {e}"),
        }
    }
}
