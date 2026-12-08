//! The host's per-program choice of exact emitted forms (`victory_shader::emit::with_load_form`),
//! shared by the runtime (`victory-gpu` `metal/shader.rs`) and the cache warmer (`xsm-validate`)
//! so that both ask for the same form of a program and so hit the same cache entry.
//!
//! `XH_SHADER_CLAMP_LOADS=<spec>` (compute programs; unset: none, today's form and cache keys):
//! checked buffer loads in the clamped form (form 2 of `air.rs` `dwords_load`: the loaded value
//! selected, every address inside the view or today's null; constant-memory loads tagged
//! invariant), and a zero-wins product of a value with itself as a plain product. Same bits
//! as the form before (HANDOFF-TRANSLATOR.md gate 4). `<spec>`: `all`, or `all,-<p>,-<p>...`
//! (all but these), or `<p>,<p>...` (only these); each `<p>` is a program's 16-digit hash or a
//! prefix of its debug name without the `_xxxxxxxx` suffix (`CS_RaytracingResolve`).
//!
//! `XH_SHADER_SQUARE_PLAIN=1` (draw stages: mesh, vertex, pixel; off: today's form and keys):
//! a zero-wins product of a value with itself as a plain product.

use std::sync::OnceLock;

use crate::Stage;

/// What [`load_form`] decided for one program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// Nothing asked: the form and cache key of before.
    None,
    /// Compute, built clamped.
    Clamped,
    /// Compute, excluded by name (`all,-<p>`).
    Excluded,
    /// A draw stage with `x * x` plain.
    SquarePlain,
}

type Spec = (bool, Vec<String>, Vec<String>);

fn spec() -> &'static Option<Spec> {
    static SPEC: OnceLock<Option<Spec>> = OnceLock::new();
    SPEC.get_or_init(|| {
        let spec = std::env::var("XH_SHADER_CLAMP_LOADS")
            .ok()
            .filter(|s| !s.trim().is_empty())?;
        let (mut all, mut only, mut not) = (false, Vec::new(), Vec::new());
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if part == "all" {
                all = true;
            } else if let Some(p) = part.strip_prefix('-') {
                not.push(p.to_owned());
            } else {
                only.push(part.to_owned());
            }
        }
        Some((all, only, not))
    })
}

/// The policy as read, for a log line: `None` when `XH_SHADER_CLAMP_LOADS` is unset.
pub fn describe() -> Option<String> {
    spec()
        .as_ref()
        .map(|(all, only, not)| format!("all={all} only={only:?} excluded={not:?}"))
}

fn square_plain_draws() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_SHADER_SQUARE_PLAIN").is_ok_and(|v| v.trim() == "1"))
}

/// The program's debug name (`CS_RaytracingResolve_ae7b7f3c`: the text before `_Wrapped`
/// in its container), or empty.
pub fn program_name(container: &[u8]) -> String {
    let Some(end) = container.windows(8).position(|w| w == b"_Wrapped") else {
        return String::new();
    };
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    String::from_utf8_lossy(&container[start..end]).into_owned()
}

/// Whether `p` names the program of `hash` and debug name `name`.
fn names(p: &str, hash: &str, name: &str) -> bool {
    if p.len() == 16 && p.bytes().all(|b| b.is_ascii_hexdigit()) {
        return p.eq_ignore_ascii_case(hash);
    }
    let base = match name.rsplit_once('_') {
        Some((b, tail)) if tail.len() == 8 && tail.bytes().all(|c| c.is_ascii_hexdigit()) => b,
        _ => name,
    };
    !p.is_empty() && base.starts_with(p)
}

/// The form to ask for (`victory_shader::emit::with_load_form`) and why.
pub fn load_form(hash: &str, container: &[u8], stage: Stage) -> (Option<(u8, bool)>, Choice) {
    if stage != Stage::Compute {
        return if square_plain_draws() {
            (Some((0, true)), Choice::SquarePlain)
        } else {
            (None, Choice::None)
        };
    }
    let Some((all, only, not)) = spec() else {
        return (None, Choice::None);
    };
    let name = program_name(container);
    if not.iter().any(|p| names(p, hash, &name)) {
        return (None, Choice::Excluded);
    }
    if *all || only.iter().any(|p| names(p, hash, &name)) {
        (Some((2, true)), Choice::Clamped)
    } else {
        (None, Choice::None)
    }
}

#[cfg(test)]
mod tests {
    use super::names;

    #[test]
    fn names_by_prefix_or_hash() {
        assert!(names(
            "CS_RaytracingResolve",
            "d84c0ca92452e526",
            "CS_RaytracingResolve_ae7b7f3c"
        ));
        assert!(!names(
            "CS_RaytracingResolveX",
            "d84c0ca92452e526",
            "CS_RaytracingResolve_ae7b7f3c"
        ));
        assert!(names("d84c0ca92452e526", "d84c0ca92452e526", ""));
        assert!(!names(
            "CS_Primary",
            "2fe078146e7045ff",
            "CS_IrradianceCache_Shade_823aad37"
        ));
        // (the suffix is not part of the name a prefix is matched against)
        assert!(!names(
            "CS_Primary_Shade_e18",
            "2fe078146e7045ff",
            "CS_Primary_Shade_e186f854"
        ));
    }
}
