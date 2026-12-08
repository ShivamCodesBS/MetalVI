//! Compiles the C++ shim against the local FEXCore build and links its static libraries.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let spike = PathBuf::from(
        std::env::var("FEX_SPIKE_DIR")
            .unwrap_or_else(|_| "/path/to/GTA/analysis/host/fexcore".into()),
    );
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let target = std::env::var("TARGET").unwrap();
    assert!(
        target.starts_with("aarch64-apple"),
        "fexbridge is the arm64 backend: build with --target aarch64-apple-darwin (got {target})"
    );
    println!("cargo:rerun-if-changed=shim/fexbridge.cpp");
    println!("cargo:rerun-if-changed=shim/fexbridge.h");
    println!("cargo:rerun-if-changed=shim/context.cpp");
    println!("cargo:rerun-if-changed=shim/context.h");
    println!("cargo:rerun-if-env-changed=FEX_SPIKE_DIR");
    println!("cargo:rerun-if-changed=macos-compat");
    // (The macOS stand-ins for Linux headers are this crate's own: `build-fexcore.sh` builds
    // FEXCore with the same ones.)
    let compat = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("macos-compat");
    let (fex, build) = (spike.join("src/FEX"), spike.join("build"));
    // (context.cpp: guest exceptions, the state read and written, resumes and faults.)
    let mut objects = Vec::new();
    for source in ["fexbridge", "context"] {
        let object = out.join(format!("{source}.o"));
        let mut cc = Command::new("clang++");
        cc.args([
            "-std=gnu++20",
            "-O3",
            "-mcpu=native",
            "-g",
            "-arch",
            "arm64",
            "-fPIC",
            "-c",
        ])
        .arg(format!("shim/{source}.cpp"))
        .arg("-o")
        .arg(&object);
        cc.arg("-isystem")
            .arg(compat.join("include"))
            .arg("-include")
            .arg(compat.join("fex_macos_compat.h"));
        for define in [
            "ARCHITECTURE_arm64=1",
            "FEX_DISABLE_TELEMETRY=1",
            "FEXCORE_HAS_PRESERVE_ALL_ATTR=1",
            "FEXCORE_PRESERVE_ALL_ATTR=__attribute__((preserve_all))",
            "FEX_HAS_PRESERVE_ALL_ATTR=1",
            "FEX_PRESERVE_ALL_ATTR=__attribute__((preserve_all))",
            "_LARGEFILE64_SOURCE",
            "NDEBUG",
        ] {
            cc.arg(format!("-D{define}"));
        }
        for include in [
            build.clone(),
            fex.clone(),
            fex.join("Source"),
            build.join("Source"),
            build.join("FEXCore/Source"),
            fex.join("FEXCore/include"),
            build.join("include"),
            fex.join("External/unordered_dense/include"),
            fex.join("External/fmt/include"),
            fex.join("External/xxhash"),
            fex.join("External/range-v3/include"),
        ] {
            cc.arg("-I").arg(include);
        }
        let status = cc.status().expect("clang++ runs");
        assert!(status.success(), "the shim does not compile");
        objects.push(object);
    }
    let archive = out.join("libfexbridge_shim.a");
    let _ = std::fs::remove_file(&archive);
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(&archive)
            .args(&objects)
            .status()
            .expect("ar runs")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fexbridge_shim");
    for (dir, lib) in [
        ("FEXCore/Source", "FEXCore"),
        ("FEXCore/Source", "FEXCore_Base"),
        ("FEXCore/Source", "JemallocDummy"),
        ("External/fmt", "fmt"),
        ("External/xxhash/cmake_unofficial", "xxhash"),
        ("External/cephes", "cephes_128bit"),
        ("External/SoftFloat-3e", "softfloat_3e"),
    ] {
        println!(
            "cargo:rustc-link-search=native={}",
            build.join(dir).display()
        );
        println!("cargo:rustc-link-lib=static={lib}");
    }
    println!("cargo:rustc-link-lib=c++");
}
