//! The on-disk cache of conversions: one file per key under a directory,
//! written whole and renamed into place. A file that does not read back (a
//! torn write, an older format) is a miss.
//!
//! The key covers everything a conversion depends on (see
//! [`Translator::key`](crate::Translator)): the container, the stage, the
//! root signature given or how one is derived, the converter options,
//! victory-shader's own fingerprint (its source and every switch it reads)
//! and the converter library's bytes. Converter failures are cached too:
//! they are as deterministic as successes and as slow to reach.

use std::path::{Path, PathBuf};

use victory_shader::RootType;
use victory_shader::emit::{StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;

use crate::converter::{ConvertError, ResourceLocation};
use crate::{HostBindings, Stage};

/// The format of cache files; part of the key and of each file.
pub(crate) const FORMAT: &[u8; 4] = b"XSM2";

/// What a cache file holds: everything a [`MetalShader`](crate::MetalShader)
/// is rebuilt from, or the converter's failure.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Entry {
    Converted(Box<Stored>),
    Failed(ConvertError),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stored {
    pub stage: Stage,
    pub metallib: Vec<u8>,
    pub entry_point: String,
    pub reflection_json: String,
    pub needs_function_constants: bool,
    /// The root signature compiled against, serialized.
    pub root_signature: Vec<u8>,
    pub resources: Vec<ResourceLocation>,
    pub root_resources: Vec<ResourceLocation>,
    pub host: HostBindings,
    pub dxil_len: u32,
    pub translate_micros: u64,
    pub convert_micros: u64,
}

pub(crate) fn path(dir: &Path, key: &blake3::Hash) -> PathBuf {
    let hex = key.to_hex();
    dir.join(&hex[..2]).join(format!("{}.xsm", &hex[2..]))
}

pub(crate) fn load(dir: &Path, key: &blake3::Hash) -> Option<Entry> {
    load_with(dir, key, also_dir())
}

/// [`load`] with the second, read-only folder given ([`also_dir`]).
pub(crate) fn load_with(dir: &Path, key: &blake3::Hash, also: Option<&Path>) -> Option<Entry> {
    let own = path(dir, key);
    if let Some(entry) = std::fs::read(&own).ok().and_then(|bytes| decode(&bytes)) {
        return Some(entry);
    }
    // (Not in the cache folder: in the second, read-only one?)
    let also = also.filter(|also| *also != dir)?;
    let from = path(also, key);
    let entry = decode(&std::fs::read(&from).ok()?)?;
    if link_file(&from, &own) {
        count_brought();
    }
    Some(entry)
}

/// `XH_SHADER_METAL_CACHE_ALSO=<dir>` (unset: none): a second cache folder that is only
/// read. An entry (a conversion here, a library in `msl::compile_kept`) missing in the
/// cache folder is looked for there under the same key and, when found, given a name in
/// the cache folder too (a hard link, or a copy where the folders are on different
/// disks), so that the cache folder fills with what this build's runs use and nothing
/// has to be compiled again. Nothing is written to or removed from the second folder.
///
/// For a cache folder that moves (Capri keeps its shaders in its own data folder since
/// 2026-12-04; earlier builds kept them inside the game folder, 98 GB in 1.9 million files
/// on the development machine): the new folder starts empty and the old one stays where
/// it is.
pub(crate) fn also_dir() -> Option<&'static Path> {
    static ALSO: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    ALSO.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("XH_SHADER_METAL_CACHE_ALSO").filter(|d| !d.is_empty())?);
        if !dir.is_dir() {
            eprintln!("[xhost] shader-metal: XH_SHADER_METAL_CACHE_ALSO={} is not a folder: not used", dir.display());
            return None;
        }
        eprintln!(
            "[xhost] shader-metal: XH_SHADER_METAL_CACHE_ALSO={}: entries missing in the cache folder are looked for there and brought over (hard links or copies; that folder is only read)",
            dir.display()
        );
        Some(dir)
    })
    .as_deref()
}

/// Entries found in the second folder ([`also_dir`]) and given a name in the cache folder,
/// this process.
pub static BROUGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts one entry brought over, said at 1, 2, 4, ... of them.
pub(crate) fn count_brought() {
    let n = BROUGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        eprintln!(
            "[xhost] shader-metal: {n} cache entries brought over from XH_SHADER_METAL_CACHE_ALSO (nothing compiled)"
        );
    }
}

/// Stores an entry; a failure to write only costs the next run a conversion.
pub(crate) fn store(dir: &Path, key: &blake3::Hash, entry: &Entry) -> std::io::Result<()> {
    let path = path(dir, key);
    let parent = path.parent().expect("a cache file lies in a directory");
    std::fs::create_dir_all(parent)?;
    // Unique per writer: two threads (or processes) converting the same
    // shader each rename a whole file into place.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = parent.join(format!(".{}.{n}.tmp", std::process::id()));
    std::fs::write(&temp, encode(entry))?;
    std::fs::rename(&temp, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp);
    })
}

/// Gives the entry under `from` a second name under `to` (a carried-over entry,
/// [`crate::msl::carry_identities`]). `from` is neither changed nor removed: a hard link,
/// or where none can be made a copy written whole and renamed into place. Whether `to`
/// is there now and was not before.
pub(crate) fn carry(dir: &Path, from: &blake3::Hash, to: &blake3::Hash) -> bool {
    link_file(&path(dir, from), &path(dir, to))
}

/// [`carry`] for two files.
pub(crate) fn link_file(from: &Path, to: &Path) -> bool {
    let Some(parent) = to.parent() else {
        return false;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return false;
    }
    match std::fs::hard_link(from, to) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(_) => {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let temp = parent.join(format!(
                ".{}.c{}.tmp",
                std::process::id(),
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            let made = std::fs::copy(from, &temp).is_ok() && std::fs::rename(&temp, to).is_ok();
            if !made {
                let _ = std::fs::remove_file(&temp);
            }
            made
        }
    }
}

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.0.extend_from_slice(v);
    }
    fn locations(&mut self, v: &[ResourceLocation]) {
        self.u32(v.len() as u32);
        for l in v {
            for x in [l.kind, l.space, l.slot, l.top_level_offset] {
                self.u32(x);
            }
            self.u64(l.size_bytes);
            self.bytes(l.name.as_bytes());
        }
    }
}

struct R<'a>(&'a [u8]);

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = usize::try_from(self.u64()?).ok()?;
        self.take(n)
    }
    fn string(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?.to_vec()).ok()
    }
    fn locations(&mut self) -> Option<Vec<ResourceLocation>> {
        let n = self.u32()?;
        (0..n)
            .map(|_| {
                Some(ResourceLocation {
                    kind: self.u32()?,
                    space: self.u32()?,
                    slot: self.u32()?,
                    top_level_offset: self.u32()?,
                    size_bytes: self.u64()?,
                    name: self.string()?,
                })
            })
            .collect()
    }
}

fn stage_code(stage: Stage) -> u8 {
    match stage {
        Stage::Vertex => 0,
        Stage::Pixel => 1,
        Stage::Compute => 2,
        Stage::Mesh => 3,
        Stage::Amplification => 4,
    }
}

fn root_code(root: RootType) -> (u32, u32) {
    match root {
        RootType::Constants => (0, 0),
        RootType::Descriptor => (1, 0),
        RootType::Table => (2, 0),
        RootType::ImmediateSampler => (3, 0),
        RootType::ResourceHeap => (4, 0),
        RootType::SamplerHeap => (5, 0),
        RootType::Other(n) => (6, n),
    }
}

pub(crate) fn encode(entry: &Entry) -> Vec<u8> {
    let mut w = W(Vec::new());
    w.0.extend_from_slice(FORMAT);
    match entry {
        Entry::Failed(e) => {
            w.u8(1);
            w.bytes(e.step.as_bytes());
            w.u32(e.code);
            w.bytes(e.payload.as_bytes());
        }
        Entry::Converted(s) => {
            w.u8(0);
            w.u8(stage_code(s.stage));
            w.bytes(&s.metallib);
            w.bytes(s.entry_point.as_bytes());
            w.bytes(s.reflection_json.as_bytes());
            w.u8(u8::from(s.needs_function_constants));
            w.bytes(&s.root_signature);
            w.locations(&s.resources);
            w.locations(&s.root_resources);
            let h = &s.host;
            w.u32(h.user_data.len() as u32);
            for u in &h.user_data {
                let (kind, n) = root_code(u.root);
                for x in [u.index, u32::from(u.slot), kind, n, u.dword] {
                    w.u32(x);
                }
            }
            w.u32(h.samplers.len() as u32);
            for (words, s) in h.samplers.iter().zip(&h.static_samplers) {
                for x in words {
                    w.u32(*x);
                }
                for x in [
                    s.filter,
                    s.address[0],
                    s.address[1],
                    s.address[2],
                    s.mip_lod_bias.to_bits(),
                    s.max_anisotropy,
                    s.comparison,
                    s.border,
                    s.min_lod.to_bits(),
                    s.max_lod.to_bits(),
                ] {
                    w.u32(x);
                }
            }
            for slots in [&h.root_cbvs, &h.root_srvs, &h.root_uavs] {
                w.bytes(slots);
            }
            w.u32(h.root_indexed_views.len() as u32);
            for v in &h.root_indexed_views {
                for x in [
                    u32::from(v.table_slot),
                    u32::from(v.constant_slot),
                    v.constant_dword,
                    v.byte_offset,
                    u32::from(v.shift),
                ] {
                    w.u32(x);
                }
            }
            w.u32(s.dxil_len);
            w.u64(s.translate_micros);
            w.u64(s.convert_micros);
        }
    }
    w.0
}

pub(crate) fn decode(bytes: &[u8]) -> Option<Entry> {
    let mut r = R(bytes);
    if r.take(4)? != FORMAT {
        return None;
    }
    let entry = match r.u8()? {
        1 => {
            let step = match r.bytes()? {
                b"root signature" => "root signature",
                b"compile" => "compile",
                b"metallib" => "metallib",
                b"reflection" => "reflection",
                _ => return None,
            };
            Entry::Failed(ConvertError {
                step,
                code: r.u32()?,
                payload: r.string()?,
            })
        }
        0 => {
            let stage = match r.u8()? {
                0 => Stage::Vertex,
                1 => Stage::Pixel,
                2 => Stage::Compute,
                3 => Stage::Mesh,
                4 => Stage::Amplification,
                _ => return None,
            };
            let metallib = r.bytes()?.to_vec();
            let entry_point = r.string()?;
            let reflection_json = r.string()?;
            let needs_function_constants = r.u8()? != 0;
            let root_signature = r.bytes()?.to_vec();
            let resources = r.locations()?;
            let root_resources = r.locations()?;
            let user_data = (0..r.u32()?)
                .map(|_| {
                    let (index, slot, kind, n, dword) =
                        (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                    let root = match kind {
                        0 => RootType::Constants,
                        1 => RootType::Descriptor,
                        2 => RootType::Table,
                        3 => RootType::ImmediateSampler,
                        4 => RootType::ResourceHeap,
                        5 => RootType::SamplerHeap,
                        6 => RootType::Other(n),
                        _ => return None,
                    };
                    Some(UserData {
                        index,
                        slot: u8::try_from(slot).ok()?,
                        root,
                        dword,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            let mut samplers = Vec::new();
            let mut static_samplers = Vec::new();
            for _ in 0..r.u32()? {
                samplers.push([r.u32()?, r.u32()?, r.u32()?, r.u32()?]);
                static_samplers.push(StaticSampler {
                    filter: r.u32()?,
                    address: [r.u32()?, r.u32()?, r.u32()?],
                    mip_lod_bias: f32::from_bits(r.u32()?),
                    max_anisotropy: r.u32()?,
                    comparison: r.u32()?,
                    border: r.u32()?,
                    min_lod: f32::from_bits(r.u32()?),
                    max_lod: f32::from_bits(r.u32()?),
                });
            }
            let root_cbvs = r.bytes()?.to_vec();
            let root_srvs = r.bytes()?.to_vec();
            let root_uavs = r.bytes()?.to_vec();
            let root_indexed_views = (0..r.u32()?)
                .map(|_| {
                    Some(RootIndexedView {
                        table_slot: u8::try_from(r.u32()?).ok()?,
                        constant_slot: u8::try_from(r.u32()?).ok()?,
                        constant_dword: r.u32()?,
                        byte_offset: r.u32()?,
                        shift: u8::try_from(r.u32()?).ok()?,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            Entry::Converted(Box::new(Stored {
                stage,
                metallib,
                entry_point,
                reflection_json,
                needs_function_constants,
                root_signature,
                resources,
                root_resources,
                host: HostBindings {
                    user_data,
                    samplers,
                    static_samplers,
                    root_cbvs,
                    root_srvs,
                    root_uavs,
                    root_indexed_views,
                },
                dxil_len: r.u32()?,
                translate_micros: r.u64()?,
                convert_micros: r.u64()?,
            }))
        }
        _ => return None,
    };
    r.0.is_empty().then_some(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> Stored {
        Stored {
            stage: Stage::Mesh,
            metallib: vec![1, 2, 3, 4, 5],
            entry_point: "main".into(),
            reflection_json: "{\"ShaderType\":\"Mesh\"}".into(),
            needs_function_constants: true,
            root_signature: vec![9; 40],
            resources: vec![ResourceLocation {
                kind: 3,
                space: 1,
                slot: 255,
                top_level_offset: 64,
                size_bytes: 8,
                name: "t".into(),
            }],
            root_resources: Vec::new(),
            host: HostBindings {
                user_data: vec![
                    UserData {
                        index: 3,
                        slot: 7,
                        root: RootType::Table,
                        dword: 0,
                    },
                    UserData {
                        index: 0x104,
                        slot: 2,
                        root: RootType::Other(9),
                        dword: 1,
                    },
                ],
                samplers: vec![[1, 2, 3, 4]],
                static_samplers: vec![StaticSampler::from_words([1, 2, 3, 4])],
                root_cbvs: vec![1],
                root_srvs: vec![2, 255],
                root_uavs: vec![],
                root_indexed_views: vec![RootIndexedView {
                    table_slot: 1,
                    constant_slot: 2,
                    constant_dword: 3,
                    byte_offset: 64,
                    shift: 5,
                }],
            },
            dxil_len: 1234,
            translate_micros: 1500,
            convert_micros: 20_000,
        }
    }

    #[test]
    fn entries_read_back() {
        for entry in [
            Entry::Converted(Box::new(stored())),
            Entry::Failed(ConvertError {
                step: "compile",
                code: 7,
                payload: "an instruction".into(),
            }),
        ] {
            let bytes = encode(&entry);
            assert_eq!(decode(&bytes), Some(entry));
            // Truncated or extended files are misses, as is another format.
            assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
            let mut more = bytes.clone();
            more.push(0);
            assert_eq!(decode(&more), None);
            let mut other = bytes;
            other[3] ^= 1;
            assert_eq!(decode(&other), None);
        }
    }

    #[test]
    fn files_store_and_load() {
        let dir = std::env::temp_dir().join(format!("xsm-cache-test-{}", std::process::id()));
        let key = blake3::hash(b"key");
        assert_eq!(load(&dir, &key), None);
        let entry = Entry::Converted(Box::new(stored()));
        store(&dir, &key, &entry).unwrap();
        assert_eq!(load(&dir, &key), Some(entry));
        assert_eq!(load(&dir, &blake3::hash(b"another")), None);
        // A torn file is a miss.
        std::fs::write(path(&dir, &key), b"XSM2\0").unwrap();
        assert_eq!(load(&dir, &key), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_entry_of_the_second_folder_is_brought_over_and_that_folder_left_as_it_was() {
        let base = std::env::temp_dir().join(format!("xsm-cache-also-test-{}", std::process::id()));
        let (dir, also) = (base.join("own"), base.join("earlier"));
        let (key, other) = (blake3::hash(b"key"), blake3::hash(b"other"));
        let entry = Entry::Converted(Box::new(stored()));
        store(&also, &key, &entry).unwrap();
        let before = std::fs::read(path(&also, &key)).unwrap();
        // Without the second folder it is a miss, and nothing is made.
        assert_eq!(load_with(&dir, &key, None), None);
        assert!(!path(&dir, &key).exists());
        // With it: found, and named in the cache folder from then on.
        assert_eq!(load_with(&dir, &key, Some(&also)), Some(entry.clone()));
        assert_eq!(std::fs::read(path(&dir, &key)).unwrap(), before);
        assert_eq!(load_with(&dir, &key, None), Some(entry.clone()));
        // The second folder holds what it held: one entry, the same bytes.
        assert_eq!(std::fs::read(path(&also, &key)).unwrap(), before);
        assert_eq!(
            std::fs::read_dir(path(&also, &key).parent().unwrap())
                .unwrap()
                .count(),
            1
        );
        // A key neither folder has is a miss; the cache folder's own entry wins over the
        // second folder's.
        assert_eq!(load_with(&dir, &other, Some(&also)), None);
        let mine = Entry::Failed(ConvertError {
            step: "compile",
            code: 7,
            payload: "mine".into(),
        });
        store(&dir, &other, &mine).unwrap();
        store(&also, &other, &entry).unwrap();
        assert_eq!(load_with(&dir, &other, Some(&also)), Some(mine));
        // A torn entry in the second folder is a miss and is not brought over.
        let torn = blake3::hash(b"torn");
        std::fs::create_dir_all(path(&also, &torn).parent().unwrap()).unwrap();
        std::fs::write(path(&also, &torn), b"XSM2\0").unwrap();
        assert_eq!(load_with(&dir, &torn, Some(&also)), None);
        assert!(!path(&dir, &torn).exists());
        // The same folder given twice is the cache folder alone.
        assert_eq!(load_with(&also, &blake3::hash(b"none"), Some(&also)), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
