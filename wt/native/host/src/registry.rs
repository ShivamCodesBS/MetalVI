//! Table of host-implemented guest-callable functions ("services").
//!
//! Lookup is by function name; API-set DLL names (`api-ms-win-*`) and their
//! classic hosts (kernel32, ucrtbase, ...) are treated as one namespace.
//! Ordinal imports are registered as `"dll.dll#ordinal"`.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Default)]
pub struct Registry {
    map: HashMap<String, usize>,
    /// Names added more than once, in order (each the last one to win); see `duplicates`.
    duplicates: Vec<String>,
}

impl Registry {
    pub fn add(&mut self, name: &str, addr: usize) {
        if self.map.insert(name.to_string(), addr).is_some() {
            self.duplicates.push(name.to_string());
            eprintln!("[xhost] warning: service {name} registered twice; last one wins");
        }
    }
    pub fn add_ordinal(&mut self, dll: &str, ordinal: u32, addr: usize) {
        self.add(&format!("{}#{}", dll.to_ascii_lowercase(), ordinal), addr);
    }
    /// Names registered more than once (the later registration replaced the earlier).
    pub fn duplicates(&self) -> &[String] {
        &self.duplicates
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();

pub fn install(r: Registry) {
    let _ = REGISTRY.set(RwLock::new(r));
}

pub fn lookup(name: &str) -> Option<usize> {
    REGISTRY.get()?.read().unwrap().map.get(name).copied()
}

pub fn lookup_ordinal(dll: &str, ordinal: u32) -> Option<usize> {
    lookup(&format!("{}#{}", dll.to_ascii_lowercase(), ordinal))
}

pub fn count() -> usize {
    REGISTRY.get().map(|r| r.read().unwrap().len()).unwrap_or(0)
}
