//! The direct chain (`XH_SHADER_BACKEND=msl`): `container` →
//! `victory_shader::emit::translate_msl` → Metal Shading Language source → Apple's `metal`
//! compiler → metallib. No DXIL and no Metal Shader Converter.
//!
//! The source is compiled ahead of the run where the compiler is there (Xcode's Metal
//! Toolchain: `xcodebuild -downloadComponent MetalToolchain`), and the metallib is what
//! the cache keeps, so a later run loads it as it loads a converted one. Without the
//! compiler the cache keeps the source, and the library is made from it when the shader
//! is first used (`newLibraryWithSource`, as slow as a compilation every run).
//!
//! Both ways compile with the same settings ([`LANGUAGE`], safe math: no reassociation and
//! no assumption about NaN, which the title's code tests for; the standard functions in
//! their fast forms, as the converter calls them).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Shaders the direct chain refused that went through the converter instead, this process.
pub static FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The Metal Shading Language version the sources are written to.
pub const LANGUAGE: &str = "metal3.1";

/// Whether cached bytes are a metallib (else: source to compile on the device).
pub fn is_metallib(bytes: &[u8]) -> bool {
    bytes.starts_with(b"MTLB")
}

/// Where Xcode is looked for when `DEVELOPER_DIR` does not lead to a `metal` compiler.
pub(crate) const DEVELOPER_DIRS: [&str; 2] = [
    "/Applications/Xcode.app/Contents/Developer",
    "/Applications/Xcode.app/Contents/Developer",
];

/// Whether `XH_METAL_COMPILER=0` asks for no compiler: sources are compiled on the device
/// when a library is made (the MSL chain only; the AIR chain cannot work without the
/// toolchain).
pub fn on_device_chosen() -> bool {
    std::env::var("XH_METAL_COMPILER").is_ok_and(|v| v.trim() == "0")
}

/// Apple's `metal` compiler: `XH_METAL_COMPILER`, else what `xcrun` finds (`None`: the
/// Metal Toolchain is not installed; `XH_METAL_COMPILER=0`: not used).
///
/// A given path that is not a file is said once and then looked up as without it: the
/// toolchain's mount folder gets a new name at every boot, so a path written down before a
/// restart is stale after it, and with no compiler the AIR chain refused every shader into
/// the converter, which took the process down in its linker (run `tt_2`).
pub fn compiler() -> Option<&'static Path> {
    static COMPILER: OnceLock<Option<PathBuf>> = OnceLock::new();
    COMPILER
        .get_or_init(|| {
            if on_device_chosen() {
                return None;
            }
            if let Some(given) = std::env::var_os("XH_METAL_COMPILER").filter(|v| !v.is_empty()) {
                let given = PathBuf::from(given);
                if given.is_file() {
                    return Some(given);
                }
                eprintln!(
                    "[xhost] shader-metal: XH_METAL_COMPILER={} is not a file (a path from before a restart?): the compiler is looked up with xcrun instead",
                    given.display()
                );
            }
            let find = |developer: Option<&str>| -> Option<PathBuf> {
                let mut c = Command::new("/usr/bin/xcrun");
                c.args(["-sdk", "macosx", "-f", "metal"]);
                if let Some(d) = developer {
                    c.env("DEVELOPER_DIR", d);
                }
                let out = c.output().ok()?;
                let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
                (out.status.success() && path.is_file()).then_some(path)
            };
            find(None).or_else(|| DEVELOPER_DIRS.iter().find_map(|d| Path::new(d).is_dir().then(|| find(Some(d))).flatten()))
        })
        .as_deref()
}

/// What tells one build of the compiler from another, for the cache's key: the first line
/// of `metal --version` ("Apple metal version 32023.922 (metalfe-32023.922.4)") and the
/// file's size; "device" when sources are compiled on the device instead.
///
/// Not the path: the Metal Toolchain is mounted under a folder whose name ends in a random
/// suffix made at every boot (`...MetalToolchain-v27.2.47.0.kIp8e8`, after a restart
/// `.X6SSAr`), and a key holding it lost the whole cache at each restart (run `tt_3`:
/// 6,815 shaders compiled again, under 1 fps for minutes). The version's other lines are
/// left out: `InstalledDir` holds the same path, and `Target` names the running system's
/// version, which is not the compiler's. Where `--version` does not answer, the path with
/// the mount folder's suffix taken off stands in for it. One process start, once.
pub fn compiler_identity() -> Vec<u8> {
    match (compiler(), compiler_name()) {
        (Some(path), Some(name)) => {
            let mut id = b"metal compiler: ".to_vec();
            id.extend(name.as_bytes());
            id.push(0);
            id.extend(std::fs::metadata(path).map_or(0, |m| m.len()).to_le_bytes());
            id
        }
        _ => b"device".to_vec(),
    }
}

/// The name [`compiler_identity`] gives the compiler: its version line, else its path
/// without the mount folder's suffix (`None`: no compiler).
pub fn compiler_name() -> Option<&'static str> {
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    NAME.get_or_init(|| {
        compiler().map(|path| version_line(path).unwrap_or_else(|| without_mount_suffix(path)))
    })
    .as_deref()
}

/// The first line of `compiler --version`.
fn version_line(compiler: &Path) -> Option<String> {
    let out = Command::new(compiler).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    (out.status.success() && line.contains("metal")).then(|| line.to_owned())
}

/// `path` with the random suffix of the Metal Toolchain's mount folder taken off
/// (`com.apple.MobileAsset.MetalToolchain-v27.2.47.0.X6SSAr` reads as
/// `com.apple.MobileAsset.MetalToolchain-v27.2.47.0`); other paths as they are.
pub fn without_mount_suffix(path: &Path) -> String {
    let text = path.to_string_lossy();
    text.split('/')
        .map(|part| {
            if part.starts_with("com.apple.MobileAsset.MetalToolchain-")
                && let Some((head, tail)) = part.rsplit_once('.')
                && tail.len() == 6
                && tail.bytes().all(|b| b.is_ascii_alphanumeric())
                && !tail.bytes().all(|b| b.is_ascii_digit())
            {
                head
            } else {
                part
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// The key's compiler identity as it was made before the version took the path's place
/// (the path and the file's size), for each path whose entries are carried over to the
/// current key: the current compiler's own path, and those of `XH_SHADER_CARRY_FROM`
/// (paths separated by `:`, as the compiler was mounted in earlier boots). A path is taken
/// only if it is the current compiler's but for the mount folder's suffix (the same
/// toolchain version); the size is the current file's (the same build has the same size).
/// `XH_SHADER_CARRY=0`: nothing is carried over. Empty when sources compile on the device.
///
/// A key change alone would throw the whole warm cache away once more; with these, an entry
/// missing under the new key is looked for under the old ones and, when found, given a
/// second name under the new key (a hard link: the old entry is neither changed nor removed,
/// nothing is compiled).
pub fn carry_identities() -> &'static [Vec<u8>] {
    static CARRY: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    CARRY.get_or_init(|| {
        let Some(current) = compiler() else { return Vec::new() };
        if std::env::var("XH_SHADER_CARRY").is_ok_and(|v| v.trim() == "0") {
            eprintln!("[xhost] shader-metal: XH_SHADER_CARRY=0: cache entries kept under the compiler's path are not carried over");
            return Vec::new();
        }
        let len = std::fs::metadata(current).map_or(0, |m| m.len());
        let version = without_mount_suffix(current);
        let mut paths = vec![current.to_path_buf()];
        if let Some(given) = std::env::var_os("XH_SHADER_CARRY_FROM") {
            for p in std::env::split_paths(&given).filter(|p| !p.as_os_str().is_empty()) {
                if without_mount_suffix(&p) == version {
                    if !paths.contains(&p) {
                        paths.push(p);
                    }
                } else {
                    eprintln!(
                        "[xhost] shader-metal: XH_SHADER_CARRY_FROM: {} is not carried from: it is not the current compiler {} but for the mount folder's suffix",
                        p.display(),
                        current.display()
                    );
                }
            }
        }
        // (Each path as `xcrun` gives it, `/var/run/...`, and as `/private/var/run/...`, the
        // same folder: a key held the text it was given.)
        let mut ids: Vec<Vec<u8>> = Vec::new();
        for p in &paths {
            let text = p.as_os_str().as_encoded_bytes();
            let other = match (text.strip_prefix(b"/private/var/"), text.strip_prefix(b"/var/")) {
                (Some(rest), _) => Some([b"/var/".as_slice(), rest].concat()),
                (None, Some(rest)) => Some([b"/private/var/".as_slice(), rest].concat()),
                _ => None,
            };
            for form in std::iter::once(text.to_vec()).chain(other) {
                let mut id = form;
                id.extend(len.to_le_bytes());
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        eprintln!(
            "[xhost] shader-metal: compiler key \"{}\" ({len} bytes); cache entries missing under it are carried over from the path-keyed entries of {} path(s): {}",
            compiler_name().unwrap_or("?"),
            paths.len(),
            paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
        ids
    })
}

/// Cache entries (translations and libraries) found under an old key of
/// [`carry_identities`] and given a name under the current key, this process.
pub static CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts one entry carried over, said at 1, 2, 4, ... of them.
pub(crate) fn count_carried() {
    let n = CARRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        eprintln!(
            "[xhost] shader-metal: {n} cache entries carried over from the compiler's path-keyed name (hard links; nothing compiled)"
        );
    }
}

/// `source` as a metallib (`Err`: the compiler's messages).
pub fn compile(compiler: &Path, source: &str) -> Result<Vec<u8>, String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let stem = format!("xsm-msl-{}-{n}", std::process::id());
    let (input, output) = (
        dir.join(format!("{stem}.metal")),
        dir.join(format!("{stem}.metallib")),
    );
    std::fs::write(&input, source).map_err(|e| format!("{}: {e}", input.display()))?;
    let ran = Command::new(compiler)
        .args([
            "-w",
            &format!("-std={LANGUAGE}"),
            "-fmetal-math-mode=safe",
            "-fmetal-math-fp32-functions=fast",
            "-mmacosx-version-min=15.0",
            "-o",
        ])
        .arg(&output)
        .arg(&input)
        .output();
    let result = match ran {
        Err(e) => Err(format!("{}: {e}", compiler.display())),
        Ok(out) if !out.status.success() => Err(String::from_utf8_lossy(&out.stderr).into_owned()),
        Ok(_) => std::fs::read(&output).map_err(|e| format!("{}: {e}", output.display())),
    };
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    match result {
        Ok(bytes) if is_metallib(&bytes) => Ok(bytes),
        Ok(_) => Err("the compiler's output is not a metallib".to_owned()),
        Err(e) => Err(e),
    }
}

/// [`compile`], with the metallib kept under `dir` by what it was made from: the source's
/// text, the compiler and the settings. A change to the emitter that leaves a shader's
/// source as it was (or changes only what is said about it, such as its reflection)
/// costs that shader no compilation, and Metal's own pipeline cache still knows its
/// functions.
/// `XH_AIR_OPT=0`: skip Apple's `air-opt -O2` pass before `metallib` (on by default).
fn air_opt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_AIR_OPT").map_or(true, |v| v.trim() != "0"))
}

pub fn compile_kept(dir: Option<&Path>, compiler: &Path, source: &str) -> Result<Vec<u8>, String> {
    // (AIR text starts with its file name line; source with an include)
    let is_air = source.starts_with("source_filename");
    let compile = |compiler: &Path, source: &str| {
        if is_air {
            assemble(compiler, source)
        } else {
            compile(compiler, source)
        }
    };
    let Some(dir) = dir else {
        return compile(compiler, source);
    };
    let kept_at = |identity: &[u8]| {
        let mut h = blake3::Hasher::new();
        h.update(if is_air && air_opt_enabled() {
            b"msl library 2 air-opt-O2"
        } else {
            b"msl library 1"
        });
        h.update(LANGUAGE.as_bytes());
        h.update(identity);
        h.update(source.as_bytes());
        let hex = h.finalize().to_hex();
        dir.join("msl-libraries")
            .join(&hex[..2])
            .join(format!("{}.metallib", &hex[2..]))
    };
    let path = kept_at(&compiler_identity());
    if let Ok(bytes) = std::fs::read(&path)
        && is_metallib(&bytes)
    {
        KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Ok(bytes);
    }
    // (made under the key that held the compiler's path: named under this one too)
    for old in carry_identities() {
        let from = kept_at(old);
        if let Ok(bytes) = std::fs::read(&from)
            && is_metallib(&bytes)
        {
            if crate::cache::link_file(&from, &path) {
                count_carried();
            }
            KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(bytes);
        }
    }
    // (made by a run that kept its cache elsewhere, `XH_SHADER_METAL_CACHE_ALSO`: brought over)
    if let Some(also) = crate::cache::also_dir().filter(|also| *also != dir)
        && let Ok(relative) = path.strip_prefix(dir)
    {
        let from = also.join(relative);
        if let Ok(bytes) = std::fs::read(&from)
            && is_metallib(&bytes)
        {
            if crate::cache::link_file(&from, &path) {
                crate::cache::count_brought();
            }
            KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(bytes);
        }
    }
    let bytes = compile(compiler, source)?;
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_ok()
    {
        // (written whole, then renamed: two writers of one library both leave it whole)
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = parent.join(format!(
            ".{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if std::fs::write(&temp, &bytes).is_ok() && std::fs::rename(&temp, &path).is_err() {
            let _ = std::fs::remove_file(&temp);
        }
    }
    Ok(bytes)
}

/// Libraries [`compile_kept`] found already made, this process.
pub static KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `text` (AIR as LLVM text, `victory_shader`'s `air.rs`) as a metallib: the toolchain's
/// `air-as`, then `metallib`. They lie beside the `metal` compiler.
pub fn assemble(compiler: &Path, text: &str) -> Result<Vec<u8>, String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tools = compiler.parent().ok_or("the compiler has no directory")?;
    let dir = std::env::temp_dir();
    let stem = format!("xsm-air-{}-{n}", std::process::id());
    let (input, object, opted, output) = (
        dir.join(format!("{stem}.ll")),
        dir.join(format!("{stem}.air")),
        dir.join(format!("{stem}.opt.air")),
        dir.join(format!("{stem}.metallib")),
    );
    std::fs::write(&input, text).map_err(|e| format!("{}: {e}", input.display()))?;
    let run = |tool: &str, extra: &[&str], from: &Path, to: &Path| -> Result<(), String> {
        let out = Command::new(tools.join(tool))
            .args(extra)
            .arg(from)
            .arg("-o")
            .arg(to)
            .output()
            .map_err(|e| format!("{tool}: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!("{tool}: {}", String::from_utf8_lossy(&out.stderr)))
        }
    };
    let result = if air_opt_enabled() {
        run("air-as", &[], &input, &object)
            .and_then(|()| run("air-opt", &["-O2"], &object, &opted))
            .and_then(|()| run("metallib", &[], &opted, &output))
            .and_then(|()| std::fs::read(&output).map_err(|e| format!("{}: {e}", output.display())))
    } else {
        run("air-as", &[], &input, &object)
            .and_then(|()| run("metallib", &[], &object, &output))
            .and_then(|()| std::fs::read(&output).map_err(|e| format!("{}: {e}", output.display())))
    };
    for f in [&input, &object, &opted, &output] {
        let _ = std::fs::remove_file(f);
    }
    match result {
        Ok(bytes) if is_metallib(&bytes) => Ok(bytes),
        Ok(_) => Err("the tools' output is not a metallib".to_owned()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_suffix_is_taken_off_and_nothing_else() {
        let boot = |s: &str| {
            format!(
                "/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.{s}/Metal.xctoolchain/usr/bin/metal"
            )
        };
        let a = without_mount_suffix(Path::new(&boot("kIp8e8")));
        assert_eq!(a, without_mount_suffix(Path::new(&boot("X6SSAr"))));
        assert_eq!(
            a,
            "/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0/Metal.xctoolchain/usr/bin/metal"
        );
        // (another toolchain version stays another name)
        assert_ne!(
            a,
            without_mount_suffix(Path::new(
                &boot("X6SSAr").replace("v27.2.47.0", "v27.3.1.0")
            ))
        );
        let xcode = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal";
        assert_eq!(without_mount_suffix(Path::new(xcode)), xcode);
    }
}
