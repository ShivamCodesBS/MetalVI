//! Persistent DirectStorage decoded-result cache (`XH_DSTORAGE_CACHE`, on by
//! default; `0` turns it off): the bytes a BCPack request (with or without zlib
//! before it) from a file decoded to, kept across runs so repeat loads/streaming
//! read the store and copy instead of inflating and running BCPack decode.
//!
//! Adapted from CNF (`gamingwithhomie/larp` `crates/larp-hle/src/modules/dstorage/store.rs`)
//! and Darner (`tyr0nsur/Darner` `crates/darner-hle/src/modules/dstorage/store.rs`),
//! GPL-3.0-or-later, ported to POSIX (`pread`/`pwrite`/`flock`/`statvfs`) for macOS.

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `XH_DSTORAGE_CACHE`: keep decoded BCPack results across runs (on by default;
/// `0` / `false` / `off` disables it).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XH_DSTORAGE_CACHE") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

/// `XH_DSTORAGE_CACHE_CHECK=1`: verify every hit against a fresh decode (slow;
/// for validating the store).
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK.get_or_init(|| std::env::var("XH_DSTORAGE_CACHE_CHECK").is_ok_and(|v| v.trim() == "1"))
}

const MAGIC: &[u8; 16] = b"capri dstorage\0\0";
/// On-disk layout and key format version.
const FORMAT: u32 = 1;
/// Magic (16) + BLAKE3 identity (32).
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"CDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Max decoded bytes queued for the background writer.
const QUEUE_BYTES: u64 = 128 << 20;
const DEFAULT_CAP_GB: u64 = 32;
/// Stop writing when the volume has less than 4 GiB free.
const FREE_RESERVE: u64 = 4 << 30;
/// Re-check free disk space after writing this many bytes.
const FREE_CHECK_EVERY: u64 = 256 << 20;
/// Periodic stats log interval (seconds).
const REPORT_EVERY: u64 = 30;

const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
#[cfg(test)]
const CLOSED: u8 = 4;

#[derive(Default)]
struct Counts {
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    bad: AtomicU64,
    memory: AtomicU64,
    unready: AtomicU64,
    unknown_file: AtomicU64,
    stored: AtomicU64,
    stored_bytes: AtomicU64,
    duplicates: AtomicU64,
    dropped: AtomicU64,
    over_cap: AtomicU64,
    checked: AtomicU64,
    different: AtomicU64,
}

pub(crate) struct Store {
    dir: PathBuf,
    data: PathBuf,
    cap: u64,
    state: AtomicU8,
    writing: AtomicBool,
    full: AtomicBool,
    pending: AtomicU64,
    closing: AtomicBool,
    entries: AtomicU64,
    data_end: AtomicU64,
    counts: Counts,
    index: RwLock<HashMap<u64, Loc>>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        RECORD_HEAD as u64 + u64::from(self.path_len) + u64::from(self.len)
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<&'static Store> = OnceLock::new();

fn cap_from_env() -> u64 {
    std::env::var("XH_DSTORAGE_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB)
        .saturating_mul(1 << 30)
}

pub(crate) fn open(dir: PathBuf) {
    if STORE.get().is_some() {
        return;
    }
    let store = Store::open(dir, cap_from_env());
    let _ = STORE.set(store);
}

pub(crate) fn global() -> Option<&'static Store> {
    STORE.get().copied()
}

impl Store {
    pub(crate) fn open(dir: PathBuf, cap: u64) -> &'static Store {
        let store: &'static Store = Box::leak(Box::new(Store {
            data: dir.join("data.bin"),
            dir,
            cap,
            state: AtomicU8::new(LOADING),
            writing: AtomicBool::new(true),
            full: AtomicBool::new(false),
            pending: AtomicU64::new(0),
            closing: AtomicBool::new(false),
            entries: AtomicU64::new(0),
            data_end: AtomicU64::new(0),
            counts: Counts::default(),
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }));
        let started = std::thread::Builder::new()
            .name("dstorage store".into())
            .spawn(move || match store.load() {
                Ok(files) => {
                    store.state.store(READY, Relaxed);
                    store.write(files);
                }
                Err(error) => {
                    store.state.store(FAILED, Relaxed);
                    tracing::warn!(
                        dir = %store.dir.display(),
                        %error,
                        "dstorage cache: cannot be opened; nothing is stored or served"
                    );
                }
            });
        if started.is_err() {
            store.state.store(FAILED, Relaxed);
        }
        store
    }
}

fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for part in victory_formats::bcpack::IDENTITY {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    *hash.finalize().as_bytes()
}

fn header() -> [u8; HEADER as usize] {
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    header
}

struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
}

#[cfg(unix)]
fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !out.is_empty() {
        match file.read_at(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !bytes.is_empty() {
        match file.write_at(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn lock_exclusive(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: valid file descriptor owned by `file`.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn lock_exclusive(_file: &std::fs::File) -> std::io::Result<()> {
    Ok(())
}

fn crc32(bytes: &[u8]) -> u32 {
    zlib_rs::crc32::crc32(0, bytes)
}

#[cfg(unix)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid NUL-terminated path and aligned `statvfs` out buffer.
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let frsize = if stat.f_frsize > 0 { stat.f_frsize as u64 } else { stat.f_bsize as u64 };
    Some((stat.f_bavail as u64).saturating_mul(frsize))
}

#[cfg(windows)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut())
    };
    (ok != 0).then_some(free)
}

fn index_record(key: &Key, loc: &Loc) -> [u8; INDEX_RECORD] {
    let mut record = [0u8; INDEX_RECORD];
    record[..KEY].copy_from_slice(&key.0);
    record[KEY..KEY + 8].copy_from_slice(&loc.offset.to_le_bytes());
    for (i, word) in [loc.path_len, loc.len, loc.crc].iter().enumerate() {
        record[KEY + 8 + i * 4..KEY + 12 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    let own = crc32(&record[..INDEX_RECORD - 4]);
    record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
    record
}

fn parse_index_record(record: &[u8]) -> Option<(Key, Loc)> {
    let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
    if record.len() != INDEX_RECORD || crc32(&record[..INDEX_RECORD - 4]) != word(INDEX_RECORD - 4)
    {
        return None;
    }
    let loc = Loc {
        offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
        path_len: word(KEY + 8),
        len: word(KEY + 12),
        crc: word(KEY + 16),
    };
    Some((Key(record[..KEY].try_into().ok()?), loc))
}

impl Store {
    fn load(&self) -> std::io::Result<Files> {
        let dir = &self.dir;
        std::fs::create_dir_all(dir)?;
        let open = |name: &str| {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(dir.join(name))
        };
        let (data, index) = (open("data.bin")?, open("index.bin")?);
        lock_exclusive(&index)?;
        let header = header();
        let ours = |file: &std::fs::File| {
            let mut found = [0u8; HEADER as usize];
            read_all_at(file, &mut found, 0).is_ok() && found == header
        };
        if !(ours(&data) && ours(&index)) {
            let had = data.metadata()?.len();
            data.set_len(0)?;
            index.set_len(0)?;
            write_all_at(&data, &header, 0)?;
            write_all_at(&index, &header, 0)?;
            self.data_end.store(HEADER, Relaxed);
            tracing::info!(
                dir = %dir.display(),
                emptied_mb = had >> 20,
                cap_gb = self.cap >> 30,
                "dstorage cache: initialized new store"
            );
            return Ok(Files { data, index, data_end: HEADER, index_end: HEADER });
        }
        let data_len = data.metadata()?.len();
        let index_len = index.metadata()?.len();
        let whole = (index_len.saturating_sub(HEADER)) as usize / INDEX_RECORD;
        let mut records = vec![0u8; whole * INDEX_RECORD];
        read_all_at(&index, &mut records, HEADER)?;
        let mut map = HashMap::with_capacity(whole);
        let mut good = Vec::with_capacity(records.len());
        let (mut data_end, mut bad) = (HEADER, 0u64);
        for record in records.chunks_exact(INDEX_RECORD) {
            let Some((key, loc)) = parse_index_record(record) else {
                bad += 1;
                continue;
            };
            if loc.offset < HEADER || loc.offset.saturating_add(loc.record_len()) > data_len {
                bad += 1;
                continue;
            }
            map.insert(key.hash(), loc);
            good.extend_from_slice(record);
            data_end = data_end.max(loc.offset + loc.record_len());
        }
        let torn = index_len - HEADER - (whole * INDEX_RECORD) as u64;
        let index_end = HEADER + good.len() as u64;
        if bad > 0 {
            write_all_at(&index, &good, HEADER)?;
        }
        if index_len > index_end {
            index.set_len(index_end)?;
        }
        if data_len > data_end {
            data.set_len(data_end)?;
        }
        self.entries.store(map.len() as u64, Relaxed);
        self.data_end.store(data_end, Relaxed);
        tracing::info!(
            dir = %dir.display(),
            entries = map.len(),
            mb = data_end >> 20,
            cap_gb = self.cap >> 30,
            bad_records = bad,
            torn_index_bytes = torn,
            unindexed_data_bytes = data_len - data_end,
            "dstorage cache: loaded"
        );
        *self.index.write().unwrap_or_else(|e| e.into_inner()) = map;
        Ok(Files { data, index, data_end, index_end })
    }

    fn write(&self, mut files: Files) {
        let mut since_free_check = FREE_CHECK_EVERY;
        let mut reported = std::time::Instant::now();
        loop {
            let entry = {
                let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(entry) = queue.pop_front() {
                        break Some(entry);
                    }
                    if self.closing.load(Relaxed) {
                        #[cfg(test)]
                        self.state.store(CLOSED, Relaxed);
                        return;
                    }
                    if reported.elapsed().as_secs() >= REPORT_EVERY {
                        break None;
                    }
                    let wait = std::time::Duration::from_secs(REPORT_EVERY);
                    queue =
                        self.wake.wait_timeout(queue, wait).unwrap_or_else(|e| e.into_inner()).0;
                }
            };
            if reported.elapsed().as_secs() >= REPORT_EVERY {
                self.report();
                reported = std::time::Instant::now();
            }
            let Some(entry) = entry else { continue };
            if !self.writing.load(Relaxed) || self.full.load(Relaxed) {
                continue;
            }
            let hash = entry.key.hash();
            if self.index.read().unwrap_or_else(|e| e.into_inner()).contains_key(&hash) {
                self.counts.duplicates.fetch_add(1, Relaxed);
                continue;
            }
            let bytes = &entry.bytes.0;
            let loc = Loc {
                offset: files.data_end,
                path_len: entry.path.len() as u32,
                len: bytes.len() as u32,
                crc: crc32(bytes),
            };
            if since_free_check >= FREE_CHECK_EVERY {
                since_free_check = 0;
                if let Some(free) = free_bytes(&self.dir)
                    && free < FREE_RESERVE + loc.record_len()
                {
                    self.full.store(true, Relaxed);
                    tracing::info!(
                        free_mb = free >> 20,
                        "dstorage cache: disk nearly full; stopping cache writes for this run"
                    );
                    self.counts.over_cap.fetch_add(1, Relaxed);
                    continue;
                }
            }
            if files.data_end + loc.record_len() > self.cap {
                if !self.full.swap(true, Relaxed) {
                    tracing::info!(
                        cap_gb = self.cap >> 30,
                        "dstorage cache: cap reached (XH_DSTORAGE_CACHE_GB); stopping cache writes"
                    );
                }
                self.counts.over_cap.fetch_add(1, Relaxed);
                continue;
            }
            let mut head = Vec::with_capacity(RECORD_HEAD + entry.path.len());
            head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
            head.extend_from_slice(&loc.path_len.to_le_bytes());
            head.extend_from_slice(&entry.key.0);
            head.extend_from_slice(entry.path.as_bytes());
            let record = index_record(&entry.key, &loc);
            let written = write_all_at(&files.data, &head, loc.offset)
                .and_then(|()| write_all_at(&files.data, bytes, loc.offset + head.len() as u64))
                .and_then(|()| write_all_at(&files.index, &record, files.index_end));
            if let Err(error) = written {
                self.writing.store(false, Relaxed);
                tracing::warn!(%error, "dstorage cache: write failed; stopping cache writes");
                self.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                continue;
            }
            files.data_end += loc.record_len();
            files.index_end += INDEX_RECORD as u64;
            since_free_check += loc.record_len();
            let entries = {
                let mut index = self.index.write().unwrap_or_else(|e| e.into_inner());
                index.insert(hash, loc);
                index.len()
            };
            self.counts.stored.fetch_add(1, Relaxed);
            self.counts.stored_bytes.fetch_add(u64::from(loc.len), Relaxed);
            self.entries.store(entries as u64, Relaxed);
            self.data_end.store(files.data_end, Relaxed);
        }
    }

    #[cfg(test)]
    fn close(&self) {
        self.closing.store(true, Relaxed);
        self.wake.notify_all();
        let began = std::time::Instant::now();
        while self.state.load(Relaxed) != CLOSED {
            assert!(began.elapsed().as_secs() < 10, "the writer did not stop");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn report(&self) {
        let c = &self.counts;
        let take = |a: &AtomicU64| a.swap(0, Relaxed);
        let (hits, misses, stored) = (take(&c.hits), take(&c.misses), take(&c.stored));
        let (bad, dropped, over_cap) = (take(&c.bad), take(&c.dropped), take(&c.over_cap));
        if hits + misses + stored + bad + dropped + over_cap == 0 {
            return;
        }
        let state = if self.full.load(Relaxed) {
            "full"
        } else if !self.writing.load(Relaxed) {
            "not writing"
        } else {
            "on"
        };
        tracing::info!(
            state,
            served = hits,
            served_mb = take(&c.hit_bytes) >> 20,
            not_found = misses,
            bad_entries = bad,
            memory_source = take(&c.memory),
            not_read_yet = take(&c.unready),
            file_not_known = take(&c.unknown_file),
            stored,
            stored_mb = take(&c.stored_bytes) >> 20,
            already_stored = take(&c.duplicates),
            queue_full = dropped,
            over_cap,
            entries = self.entries.load(Relaxed),
            store_mb = self.data_end.load(Relaxed) >> 20,
            checked = take(&c.checked),
            different = take(&c.different),
            "dstorage cache"
        );
    }
}

pub(crate) struct FileId {
    path: Box<str>,
    path_hash: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Box<str> = path.to_lowercase().into();
        let time = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        Some(FileId { path_hash: fnv(path.as_bytes()), path, size: meta.len(), time })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Key {
    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate = if decoding & ZLIB != 0 { request.intermediate_size } else { 0 };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small =
            [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }

    fn hash(&self) -> u64 {
        fnv(&self.0)
    }
}

pub(crate) struct Wanted<'a> {
    store: &'static Store,
    key: Key,
    size: u32,
    file: &'a FileId,
}

impl Store {
    pub(crate) fn wanted<'a>(
        &'static self,
        request: &Request,
        file: Option<&'a FileId>,
    ) -> Option<Wanted<'a>> {
        if request.options & BCPACK == 0 {
            return None;
        }
        match self.state.load(Relaxed) {
            LOADING | READY => {}
            _ => return None,
        }
        if request.options & MEMORY_SOURCE != 0 {
            self.counts.memory.fetch_add(1, Relaxed);
            return None;
        }
        let Some(file) = file else {
            self.counts.unknown_file.fetch_add(1, Relaxed);
            return None;
        };
        Some(Wanted { store: self, key: Key::of(file, request), size: request.destination_size, file })
    }
}

pub(crate) struct Stored {
    record: Vec<u8>,
    start: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.record[self.start..]
    }
}

enum Unread {
    NoReader,
    Bad,
}

pub(crate) struct Kept(Vec<u8>, &'static Store);

impl Drop for Kept {
    fn drop(&mut self) {
        self.1.pending.fetch_sub(self.0.len() as u64, Relaxed);
    }
}

impl Wanted<'_> {
    pub(crate) fn get(&self) -> Option<Stored> {
        let store = self.store;
        if store.state.load(Relaxed) != READY {
            store.counts.unready.fetch_add(1, Relaxed);
            return None;
        }
        let hash = self.key.hash();
        let Some(loc) =
            store.index.read().unwrap_or_else(|e| e.into_inner()).get(&hash).copied()
        else {
            store.counts.misses.fetch_add(1, Relaxed);
            return None;
        };
        match self.read(loc) {
            Ok(stored) => {
                store.counts.hits.fetch_add(1, Relaxed);
                store.counts.hit_bytes.fetch_add(u64::from(loc.len), Relaxed);
                Some(stored)
            }
            Err(Unread::NoReader) => {
                store.counts.unready.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                let n = store.counts.bad.fetch_add(1, Relaxed);
                if n < 4 {
                    tracing::warn!(
                        path = &*self.file.path,
                        offset = loc.offset,
                        len = loc.len,
                        "dstorage cache: stored entry failed integrity check; decoding instead"
                    );
                }
                let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
                if index.get(&hash) == Some(&loc) {
                    index.remove(&hash);
                }
                None
            }
        }
    }

    fn read(&self, loc: Loc) -> Result<Stored, Unread> {
        thread_local! {
            static READERS: std::cell::RefCell<Vec<(usize, Option<std::fs::File>)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        if loc.len != self.size || loc.path_len as usize != self.file.path.len() {
            return Err(Unread::Bad);
        }
        let store = self.store;
        let Ok(len) = usize::try_from(loc.record_len()) else {
            return Err(Unread::Bad);
        };
        let mut record = vec![0u8; len];
        let read = READERS.with_borrow_mut(|readers| {
            let at = store as *const Store as usize;
            let i = match readers.iter().position(|(s, _)| *s == at) {
                Some(i) => i,
                None => {
                    let file = OpenOptions::new().read(true).open(&store.data).ok();
                    readers.push((at, file));
                    readers.len() - 1
                }
            };
            readers[i].1.as_ref().map(|f| read_all_at(f, &mut record, loc.offset).is_ok())
        });
        let Some(read) = read else {
            return Err(Unread::NoReader);
        };
        let start = RECORD_HEAD + loc.path_len as usize;
        let ok = read
            && record[..4] == RECORD_MAGIC.to_le_bytes()
            && record[4..8] == loc.path_len.to_le_bytes()
            && record[8..RECORD_HEAD] == self.key.0
            && record[RECORD_HEAD..start] == *self.file.path.as_bytes()
            && record.len() - start == self.size as usize
            && crc32(&record[start..]) == loc.crc;
        if ok { Ok(Stored { record, start }) } else { Err(Unread::Bad) }
    }

    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        let store = self.store;
        if !store.writing.load(Relaxed) || store.state.load(Relaxed) == FAILED {
            return None;
        }
        if store.full.load(Relaxed) {
            store.counts.over_cap.fetch_add(1, Relaxed);
            return None;
        }
        if bytes.len() != self.size as usize {
            return None;
        }
        let n = bytes.len() as u64;
        if store.pending.fetch_add(n, Relaxed) + n > QUEUE_BYTES {
            store.pending.fetch_sub(n, Relaxed);
            store.counts.dropped.fetch_add(1, Relaxed);
            return None;
        }
        Some(Kept(bytes.to_vec(), store))
    }

    pub(crate) fn put(self, bytes: Kept) {
        let entry = Entry { key: self.key, path: self.file.path.clone(), bytes };
        self.store.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(entry);
        self.store.wake.notify_one();
    }

    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        let counts = &self.store.counts;
        counts.checked.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = counts.different.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage cache: stored result differs from fresh decode"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_ready(store: &Store) {
        let began = std::time::Instant::now();
        while store.state.load(Relaxed) == LOADING {
            assert!(began.elapsed().as_secs() < 5, "store did not load");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(store.state.load(Relaxed), READY);
    }

    fn dummy_request(offset: u64, size: u32) -> Request {
        Request {
            options: BCPACK & (1 << 1), // BC1
            destination: std::ptr::null_mut(),
            page_offset: 0,
            destination_size: size,
            source: std::ptr::null(),
            offset,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    #[test]
    fn round_trip_persists_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("archive.rpf");
        std::fs::write(&src_path, b"dummy archive payload").unwrap();
        let src = std::fs::File::open(&src_path).unwrap();
        let fid = FileId::of("archive.rpf", &src).unwrap();
        let payload = vec![0xABu8; 4096];
        let req = dummy_request(0x2000, payload.len() as u32);

        let cache_dir = dir.path().join("cache");
        let s1 = Store::open(cache_dir.clone(), 16 << 20);
        wait_ready(s1);
        let w = s1.wanted(&req, Some(&fid)).unwrap();
        assert!(w.get().is_none());
        let kept = w.keep(&payload).unwrap();
        w.put(kept);
        s1.close();

        // Reopen a fresh store on the same directory and confirm hit + exact bytes.
        let s2 = Store::open(cache_dir, 16 << 20);
        wait_ready(s2);
        let w2 = s2.wanted(&req, Some(&fid)).unwrap();
        let hit = w2.get().expect("expected persistent cache hit");
        assert_eq!(hit.bytes(), payload.as_slice());
        s2.close();
    }

    #[test]
    fn corrupt_data_is_rejected_and_evicted() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("a.rpf");
        std::fs::write(&src_path, b"x").unwrap();
        let src = std::fs::File::open(&src_path).unwrap();
        let fid = FileId::of("a.rpf", &src).unwrap();
        let payload = vec![0x55u8; 512];
        let req = dummy_request(0, payload.len() as u32);

        let cache_dir = dir.path().join("cache");
        let s1 = Store::open(cache_dir.clone(), 16 << 20);
        wait_ready(s1);
        let w = s1.wanted(&req, Some(&fid)).unwrap();
        let kept = w.keep(&payload).unwrap();
        w.put(kept);
        s1.close();

        // Flip a byte in data.bin payload.
        let data_path = cache_dir.join("data.bin");
        let mut raw = std::fs::read(&data_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&data_path, raw).unwrap();

        let s2 = Store::open(cache_dir, 16 << 20);
        wait_ready(s2);
        let w2 = s2.wanted(&req, Some(&fid)).unwrap();
        assert!(w2.get().is_none(), "corrupted payload must be rejected");
        s2.close();
    }
}
