//! Guest module loader: maps PE images, applies relocations, binds imports.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::pe::{self, PeInfo};
use crate::{registry, teb, thunk};

pub struct TlsInfo {
    pub raw_start: usize,
    pub raw_size: usize,
    pub zero_fill: usize,
    pub index_addr: usize,
    pub callbacks: Vec<usize>,
    pub index: u32,
}

pub struct Module {
    /// Lower-case file name, e.g. `msvcp140.dll`.
    pub name: String,
    pub path: PathBuf,
    pub base: usize,
    pub size: usize,
    /// Absolute entry point, 0 if none.
    pub entry: usize,
    pub is_dll: bool,
    pub stack_reserve: usize,
    pub exports: HashMap<String, usize>,
    pub ordinals: HashMap<u32, usize>,
    /// Export name or `#ordinal` -> `DLL.Function` forwarder string.
    pub forwards: HashMap<String, String>,
    pub pdata: usize,
    pub pdata_count: usize,
    pub tls: Option<TlsInfo>,
    pub info: PeInfo,
}

#[derive(Clone, Debug)]
pub enum Sym {
    Name(String),
    Ordinal(u32),
}

impl Sym {
    pub fn label(&self) -> String {
        match self {
            Sym::Name(n) => n.clone(),
            Sym::Ordinal(o) => format!("#{o}"),
        }
    }
}

static MODULES: RwLock<Vec<Arc<Module>>> = RwLock::new(Vec::new());
static INIT_ORDER: Mutex<Vec<Arc<Module>>> = Mutex::new(Vec::new());
static GAME_DIR: OnceLock<PathBuf> = OnceLock::new();
static GAME_FILES: OnceLock<HashMap<String, PathBuf>> = OnceLock::new();
/// Bundled DLLs that must NOT be loaded from the game folder (host implements them instead).
static HOST_OVERRIDES: OnceLock<Vec<String>> = OnceLock::new();

/// Exports of guest DLLs replaced by host functions (`set_export_override`):
/// (dll, export name, host address, the DLL's own address once it is loaded).
static EXPORT_OVERRIDES: Mutex<Vec<(String, String, usize, usize)>> = Mutex::new(Vec::new());

/// From now on, export `name` of guest DLL `dll` (lower case) resolves to
/// `host` (an address the guest can call) for every import and
/// `GetProcAddress`; the DLL's own function stays callable through
/// [`original_export`]. Takes effect for DLLs loaded after the call.
pub fn set_export_override(dll: &str, name: &str, host: usize) {
    EXPORT_OVERRIDES
        .lock()
        .unwrap()
        .push((normalize(dll), name.to_string(), host, 0));
}

/// The DLL's own address of an overridden export (0 until the DLL is loaded).
pub fn original_export(dll: &str, name: &str) -> usize {
    let dll = normalize(dll);
    EXPORT_OVERRIDES
        .lock()
        .unwrap()
        .iter()
        .find(|o| o.0 == dll && o.1 == name)
        .map_or(0, |o| o.3)
}

pub fn set_game_dir(dir: &Path, overrides: Vec<String>) {
    let mut files = HashMap::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Some(n) = e.file_name().to_str() {
                files.insert(n.to_ascii_lowercase(), e.path());
            }
        }
    }
    let _ = GAME_DIR.set(dir.to_path_buf());
    let _ = GAME_FILES.set(files);
    let _ = HOST_OVERRIDES.set(overrides);
}

pub fn game_dir() -> &'static Path {
    GAME_DIR.get().expect("game dir not set")
}

pub fn all() -> Vec<Arc<Module>> {
    MODULES.read().unwrap().clone()
}

pub fn init_order() -> Vec<Arc<Module>> {
    INIT_ORDER.lock().unwrap().clone()
}

pub fn find(name: &str) -> Option<Arc<Module>> {
    let n = normalize(name);
    MODULES
        .read()
        .unwrap()
        .iter()
        .find(|m| m.name == n)
        .cloned()
}

pub fn find_by_addr(addr: usize) -> Option<Arc<Module>> {
    MODULES
        .read()
        .unwrap()
        .iter()
        .find(|m| addr >= m.base && addr < m.base + m.size)
        .cloned()
}

pub fn main_module() -> Option<Arc<Module>> {
    MODULES.read().unwrap().iter().find(|m| !m.is_dll).cloned()
}

/// Lower-case, strip any directory, and add `.dll` when no extension is given.
pub fn normalize(name: &str) -> String {
    let n = name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    if n.contains('.') {
        n
    } else {
        format!("{n}.dll")
    }
}

/// `module+0xRVA` (plus the enclosing function start for images with .pdata).
pub fn describe(addr: usize) -> String {
    match find_by_addr(addr) {
        Some(m) => {
            let rva = addr - m.base;
            match m.function_start(rva as u32) {
                Some(f) if f as usize != rva => format!(
                    "{}+{:#x} (fn {:#x}+{:#x})",
                    m.name,
                    rva,
                    f,
                    rva - f as usize
                ),
                _ => format!("{}+{:#x}", m.name, rva),
            }
        }
        None => format!("{addr:#x}"),
    }
}

impl Module {
    pub fn rva(&self, rva: u32) -> usize {
        self.base + rva as usize
    }

    /// Start RVA of the function containing `rva`, from the exception table.
    pub fn function_start(&self, rva: u32) -> Option<u32> {
        if self.pdata == 0 {
            return None;
        }
        let entry = |i: usize| unsafe {
            let p = (self.pdata + i * 12) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let (mut lo, mut hi) = (0usize, self.pdata_count);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let (b, e) = entry(mid);
            if rva < b {
                hi = mid;
            } else if rva >= e {
                lo = mid + 1;
            } else {
                return Some(b);
            }
        }
        None
    }

    pub fn export(&self, sym: &Sym) -> Option<Result<usize, String>> {
        match sym {
            Sym::Name(n) => {
                if let Some(a) = self.exports.get(n) {
                    return Some(Ok(*a));
                }
                self.forwards.get(n).map(|f| Err(f.clone()))
            }
            Sym::Ordinal(o) => {
                if let Some(a) = self.ordinals.get(o) {
                    return Some(Ok(*a));
                }
                self.forwards.get(&format!("#{o}")).map(|f| Err(f.clone()))
            }
        }
    }
}

unsafe fn rd<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

unsafe fn cstr(addr: usize) -> String {
    unsafe {
        std::ffi::CStr::from_ptr(addr as *const libc::c_char)
            .to_string_lossy()
            .into_owned()
    }
}

fn page_up(v: usize) -> usize {
    (v + 0xFFF) & !0xFFF
}

/// Resolve one import to a callable address. Never fails: unknown symbols get
/// a stub that reports the name when (and only if) it is actually called.
pub fn resolve(dll: &str, sym: &Sym) -> usize {
    let dll_l = normalize(dll);
    let label = sym.label();
    if let Some(m) = load_bundled(&dll_l) {
        match m.export(sym) {
            Some(Ok(a)) => {
                // (The structure builder's calls: their ranges recorded first, `bvh_hook`.)
                let prebuild = || {
                    m.export(&Sym::Name(crate::bvh_hook::PREBUILD_EXPORT.to_string()))
                        .and_then(|r| r.ok())
                };
                if let Some(hook) = crate::bvh_hook::wrap(&dll_l, &label, a, prebuild()) {
                    return hook;
                }
                return thunk::traced(&dll_l, &label, a);
            }
            Some(Err(fwd)) => {
                if let Some((fdll, fname)) = fwd.split_once('.') {
                    let fsym = match fname.strip_prefix('#').and_then(|o| o.parse().ok()) {
                        Some(o) => Sym::Ordinal(o),
                        None => Sym::Name(fname.to_string()),
                    };
                    return resolve(fdll, &fsym);
                }
            }
            None => {}
        }
        eprintln!("[xhost] warning: {dll_l} is loaded but does not export {label}");
        return thunk::unimplemented(&dll_l, &label);
    }
    let host = match sym {
        Sym::Name(n) => registry::lookup(n),
        Sym::Ordinal(o) => registry::lookup_ordinal(&dll_l, *o),
    };
    match host {
        Some(a) => thunk::traced(&dll_l, &label, a),
        None => thunk::unimplemented(&dll_l, &label),
    }
}

/// Load a DLL that ships in the game folder, if there is one by this name.
pub fn load_bundled(dll_l: &str) -> Option<Arc<Module>> {
    if let Some(m) = find(dll_l) {
        return Some(m);
    }
    if HOST_OVERRIDES
        .get()
        .is_some_and(|o| o.iter().any(|x| x == dll_l))
    {
        return None;
    }
    let path = GAME_FILES.get()?.get(dll_l)?.clone();
    match load(&path) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("[xhost] failed to load bundled {dll_l}: {e}");
            None
        }
    }
}

pub fn load(path: &Path) -> Result<Arc<Module>, String> {
    let name = normalize(
        &path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("?")
            .to_string(),
    );
    if let Some(m) = find(&name) {
        return Ok(m);
    }
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let info = pe::parse(&data)?;
    let size = page_up(info.size_of_image as usize);

    // Map at the preferred base when it is free (hint, not MAP_FIXED); otherwise relocate.
    let base = unsafe {
        let p = libc::mmap(
            info.image_base as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err(format!("mmap of {size:#x} bytes failed"));
        }
        p as usize
    };
    let delta = base as i64 - info.image_base as i64;

    unsafe {
        let hdr = (info.size_of_headers as usize).min(data.len());
        std::ptr::copy_nonoverlapping(data.as_ptr(), base as *mut u8, hdr);
        for s in &info.sections {
            let n = (s.raw_size.min(s.vsize.max(s.raw_size)) as usize)
                .min(data.len().saturating_sub(s.raw_off as usize));
            let n = n.min(size.saturating_sub(s.rva as usize));
            if n > 0 && s.raw_off != 0 {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(s.raw_off as usize),
                    (base + s.rva as usize) as *mut u8,
                    n,
                );
            }
        }
    }
    drop(data);

    if delta != 0 {
        let (rva, sz) = info.dirs[pe::DIR_BASERELOC];
        if sz == 0 {
            return Err(format!(
                "{name}: preferred base {:#x} unavailable and image has no relocations",
                info.image_base
            ));
        }
        unsafe { apply_relocs(base, rva as usize, sz as usize, delta)? };
    }

    let (mut exports, mut ordinals, forwards) = unsafe { read_exports(base, &info) };
    for o in EXPORT_OVERRIDES
        .lock()
        .unwrap()
        .iter_mut()
        .filter(|o| o.0 == name)
    {
        if let Some(own) = exports.get(&o.1).copied() {
            o.3 = own;
            exports.insert(o.1.clone(), o.2);
            for a in ordinals.values_mut().filter(|a| **a == own) {
                *a = o.2;
            }
            eprintln!(
                "[xhost]   {name}: export {} ({own:#x}) replaced by the host's",
                o.1
            );
        }
    }
    let (pd_rva, pd_size) = info.dirs[pe::DIR_EXCEPTION];
    let tls = unsafe { read_tls(base, &info) };

    let module = Arc::new(Module {
        name: name.clone(),
        path: path.to_path_buf(),
        base,
        size,
        entry: if info.entry_rva != 0 {
            base + info.entry_rva as usize
        } else {
            0
        },
        is_dll: info.is_dll,
        stack_reserve: info.stack_reserve as usize,
        exports,
        ordinals,
        forwards,
        pdata: if pd_size != 0 {
            base + pd_rva as usize
        } else {
            0
        },
        pdata_count: pd_size as usize / 12,
        tls,
        info: info.clone(),
    });
    MODULES.write().unwrap().push(module.clone());
    // (For `guest::call`: an address in an image is the guest's own code, no stub.)
    crate::guest::note_image(base, size);
    if let Some(t) = &module.tls {
        let idx = teb::register_tls_module(module.clone());
        debug_assert_eq!(idx, t.index);
        unsafe { (t.index_addr as *mut u32).write_unaligned(idx) };
    }
    eprintln!(
        "[xhost] mapped {name} at {base:#x}..{:#x}{} ({} exports, {} functions)",
        base + size,
        if delta != 0 { " (relocated)" } else { "" },
        module.exports.len(),
        module.pdata_count
    );

    let stats = unsafe { bind_imports(&module) };
    eprintln!(
        "[xhost]   {name}: {} imports bound ({} host, {} bundled, {} unimplemented)",
        stats.0 + stats.1 + stats.2,
        stats.0,
        stats.1,
        stats.2
    );
    if module.info.dirs[pe::DIR_DELAY_IMPORT].1 != 0 {
        eprintln!("[xhost]   {name}: has delay-load imports (not bound)");
    }

    unsafe { protect_sections(&module) };
    INIT_ORDER.lock().unwrap().push(module.clone());
    Ok(module)
}

unsafe fn apply_relocs(base: usize, rva: usize, size: usize, delta: i64) -> Result<(), String> {
    let mut off = 0usize;
    while off + 8 <= size {
        let block = base + rva + off;
        let (page, bsize): (u32, u32) = unsafe { (rd(block), rd(block + 4)) };
        if bsize < 8 {
            break;
        }
        for i in 0..(bsize as usize - 8) / 2 {
            let e: u16 = unsafe { rd(block + 8 + i * 2) };
            match e >> 12 {
                0 => {}
                10 => unsafe {
                    let p = (base + page as usize + (e & 0xFFF) as usize) as *mut i64;
                    p.write_unaligned(p.read_unaligned().wrapping_add(delta));
                },
                t => return Err(format!("unsupported relocation type {t}")),
            }
        }
        off += bsize as usize;
    }
    Ok(())
}

type ExportTables = (
    HashMap<String, usize>,
    HashMap<u32, usize>,
    HashMap<String, String>,
);

unsafe fn read_exports(base: usize, info: &PeInfo) -> ExportTables {
    let mut names = HashMap::new();
    let mut ords = HashMap::new();
    let mut fwds = HashMap::new();
    let (rva, size) = info.dirs[pe::DIR_EXPORT];
    if size == 0 {
        return (names, ords, fwds);
    }
    unsafe {
        let d = base + rva as usize;
        let ord_base: u32 = rd(d + 16);
        let nfuncs: u32 = rd(d + 20);
        let nnames: u32 = rd(d + 24);
        let funcs = base + rd::<u32>(d + 28) as usize;
        let name_ptrs = base + rd::<u32>(d + 32) as usize;
        let name_ords = base + rd::<u32>(d + 36) as usize;
        let is_fwd = |frva: u32| frva >= rva && frva < rva + size;
        for i in 0..nfuncs {
            let frva: u32 = rd(funcs + i as usize * 4);
            if frva == 0 {
                continue;
            }
            if is_fwd(frva) {
                fwds.insert(format!("#{}", ord_base + i), cstr(base + frva as usize));
            } else {
                ords.insert(ord_base + i, base + frva as usize);
            }
        }
        for i in 0..nnames {
            let n = cstr(base + rd::<u32>(name_ptrs + i as usize * 4) as usize);
            let idx: u16 = rd(name_ords + i as usize * 2);
            let frva: u32 = rd(funcs + idx as usize * 4);
            if frva == 0 {
                continue;
            }
            if is_fwd(frva) {
                fwds.insert(n, cstr(base + frva as usize));
            } else {
                names.insert(n, base + frva as usize);
            }
        }
    }
    (names, ords, fwds)
}

unsafe fn read_tls(base: usize, info: &PeInfo) -> Option<TlsInfo> {
    let (rva, size) = info.dirs[pe::DIR_TLS];
    if size == 0 {
        return None;
    }
    unsafe {
        let d = base + rva as usize;
        // The directory holds VAs; relocations (if any) have already rebased them.
        let start: usize = rd(d);
        let end: usize = rd(d + 8);
        let index_addr: usize = rd(d + 16);
        let cb_array: usize = rd(d + 24);
        let zero_fill: u32 = rd(d + 32);
        let mut callbacks = Vec::new();
        if cb_array != 0 {
            let mut p = cb_array;
            loop {
                let cb: usize = rd(p);
                if cb == 0 {
                    break;
                }
                callbacks.push(cb);
                p += 8;
            }
        }
        Some(TlsInfo {
            raw_start: start,
            raw_size: end.saturating_sub(start),
            zero_fill: zero_fill as usize,
            index_addr,
            callbacks,
            index: teb::next_tls_index(),
        })
    }
}

/// Returns (host, bundled, unimplemented) counts.
unsafe fn bind_imports(m: &Arc<Module>) -> (usize, usize, usize) {
    let (rva, size) = m.info.dirs[pe::DIR_IMPORT];
    let mut stats = (0, 0, 0);
    if size == 0 {
        return stats;
    }
    unsafe {
        let mut d = m.base + rva as usize;
        loop {
            let oft: u32 = rd(d);
            let name_rva: u32 = rd(d + 12);
            let ft: u32 = rd(d + 16);
            if name_rva == 0 {
                break;
            }
            let dll = cstr(m.base + name_rva as usize);
            let dll_l = normalize(&dll);
            let lookup = m.base + if oft != 0 { oft } else { ft } as usize;
            let iat = m.base + ft as usize;
            let mut i = 0usize;
            loop {
                let ent: u64 = rd(lookup + i * 8);
                if ent == 0 {
                    break;
                }
                let sym = if ent >> 63 != 0 {
                    Sym::Ordinal((ent & 0xFFFF) as u32)
                } else {
                    Sym::Name(cstr(m.base + (ent as usize & 0x7FFF_FFFF) + 2))
                };
                let bundled = find(&dll_l).is_some() || load_bundled(&dll_l).is_some();
                let addr = resolve(&dll, &sym);
                let host = match &sym {
                    Sym::Name(n) => registry::lookup(n).is_some(),
                    Sym::Ordinal(o) => registry::lookup_ordinal(&dll_l, *o).is_some(),
                };
                if bundled {
                    stats.1 += 1;
                } else if host {
                    stats.0 += 1;
                } else {
                    stats.2 += 1;
                }
                ((iat + i * 8) as *mut usize).write_unaligned(addr);
                i += 1;
            }
            d += 20;
        }
    }
    stats
}

unsafe fn protect_sections(m: &Module) {
    unsafe {
        crate::services::memory::vm::host_protect(
            m.base,
            page_up(m.info.size_of_headers as usize),
            libc::PROT_READ,
        );
        for s in &m.info.sections {
            let mut prot = 0;
            if s.chars & pe::SCN_MEM_READ != 0 {
                prot |= libc::PROT_READ;
            }
            if s.chars & pe::SCN_MEM_WRITE != 0 {
                prot |= libc::PROT_READ | libc::PROT_WRITE;
            }
            if s.chars & pe::SCN_MEM_EXECUTE != 0 {
                prot |= libc::PROT_READ | libc::PROT_EXEC;
            }
            let start = m.base + (s.rva as usize & !0xFFF);
            let len = page_up(s.vsize.max(s.raw_size) as usize + (s.rva as usize & 0xFFF));
            if crate::services::memory::vm::host_protect(start, len, prot) != 0 {
                eprintln!("[xhost] warning: mprotect failed for {}:{}", m.name, s.name);
            }
        }
    }
}

/// Test fixture: the game dir is process-wide (a OnceLock), so every test that needs one
/// must share it. Creates a temp "game folder" containing `data/archive.rpf`.
#[cfg(test)]
pub fn test_game_dir() -> &'static Path {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let g = std::env::temp_dir().join(format!("xhost-tests-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&g);
        std::fs::create_dir_all(g.join("data")).unwrap();
        std::fs::write(g.join("data").join("archive.rpf"), b"pristine game data").unwrap();
        set_game_dir(&g, vec![]);
        let _ = crate::paths::state_dir();
    });
    game_dir()
}
