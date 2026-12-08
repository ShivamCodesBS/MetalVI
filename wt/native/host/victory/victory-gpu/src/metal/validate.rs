//! A CPU check of the title's ray-tracing structures in title memory
//! (`XH_GPU_BVH_VALIDATE=1`, with `XH_GPU_EMPTY_BVH=real`): for the top level
//! a tracer is given, its header, every node reachable from its root, every
//! instance's bottom level and that one's nodes, and per page whether the
//! directory has it mapped. It separates (a) structures wrong in memory, (b)
//! right but not visible to the tracers, (c) visible and the rays still miss.
//!
//! Format (`analysis/host/agents/gdk-raytracing/REPORT-1127.md`, from the
//! GDK's headers): a 64-byte header (word 0 version, `totalSizeIn64BNodes` at
//! 4, `numElements` at 12, `offsetToNodes` at 40, `rootNodePtr` at 48); a node
//! pointer's low three bits are its kind (0-3 triangle, 4 box16, 5 box32, 6
//! instance, 7 procedural), the node at `base + (pointer >> 3) * 64`; box
//! nodes hold four child pointers at 0-15 (`0xffff_ffff` none); a triangle
//! leaf four float3 vertices at 0-47; an instance node (128 bytes) its bottom
//! level's address at dword 15 (byte 60) in 256-byte units.

/// What a walk found.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Report {
    pub header_ok: bool,
    pub size: usize,
    pub nodes: u64,
    pub boxes: u64,
    pub triangles: u64,
    pub instances: u64,
    pub procedural: u64,
    pub bad_triangles: u64,
    /// Bottom levels named by instances (distinct), and those with a sane
    /// header whose walk had no failure.
    pub bottoms: u64,
    pub bottoms_ok: u64,
    /// Pages (64 KiB) the walk read, and of those the directory has mapped.
    pub pages: u64,
    pub pages_mapped: u64,
    /// The first failure: address and kind.
    pub first_failure: Option<(u64, &'static str)>,
    /// Every page read (64 KiB, by address): what a snapshot keeps.
    pub page_list: Vec<u64>,
}

const PAGE: u64 = 64 << 10;
const NODES_MAX: u64 = 1 << 20;

/// The structure at `base` (a top level when `top`), read through `read`
/// (address, bytes: false when unreadable); `mapped` says whether the
/// directory has a page mapped; `bottom_ok` caches bottom-level walks.
pub fn walk(
    base: u64,
    top: bool,
    read: &dyn Fn(u64, &mut [u8]) -> bool,
    mapped: &dyn Fn(u64) -> bool,
) -> Report {
    let mut r = Report::default();
    let mut pages = std::collections::HashSet::new();
    let mut note_page = |r: &mut Report, at: u64| {
        if pages.insert(at / PAGE) {
            r.pages += 1;
            r.page_list.push(at / PAGE * PAGE);
            r.pages_mapped += u64::from(mapped(at / PAGE * PAGE));
        }
    };
    let fail = |r: &mut Report, at: u64, why: &'static str| {
        if r.first_failure.is_none() {
            r.first_failure = Some((at, why));
        }
    };
    let mut header = [0u8; 64];
    note_page(&mut r, base);
    if base == 0 || !read(base, &mut header) {
        fail(&mut r, base, "header unreadable");
        return r;
    }
    let w = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
    let Some(size) = super::directory::structure_size(&header) else {
        fail(&mut r, base, "header not sane");
        return r;
    };
    r.header_ok = true;
    r.size = size;
    let end = base + size as u64;
    let mut stack = vec![w(48)];
    let mut bottoms = std::collections::HashSet::new();
    while let Some(p) = stack.pop() {
        if p == u32::MAX || (p as i32) < 0 {
            continue;
        }
        r.nodes += 1;
        if r.nodes > NODES_MAX {
            fail(&mut r, base, "more nodes than a structure holds (a cycle?)");
            break;
        }
        let kind = p & 7;
        let at = base + u64::from(p >> 3) * 64;
        let len = match kind {
            5 | 6 => 128,
            _ => 64,
        };
        if at < base + 64 || at + len > end {
            fail(&mut r, at, "node outside the structure");
            continue;
        }
        note_page(&mut r, at);
        let mut node = [0u8; 128];
        if !read(at, &mut node[..len as usize]) {
            fail(&mut r, at, "node unreadable");
            continue;
        }
        let dword = |i: usize| u32::from_le_bytes(node[i * 4..i * 4 + 4].try_into().unwrap());
        match kind {
            4 | 5 => {
                r.boxes += 1;
                for c in 0..4 {
                    stack.push(dword(c));
                }
            }
            0..=3 => {
                r.triangles += 1;
                if (0..12).any(|i| !f32::from_bits(dword(i)).is_finite()) {
                    r.bad_triangles += 1;
                    fail(&mut r, at, "triangle with a vertex not finite");
                }
            }
            6 => {
                r.instances += 1;
                if top {
                    let bottom = u64::from(dword(15)) << 8;
                    bottoms.insert(bottom);
                }
            }
            _ => r.procedural += 1,
        }
    }
    for b in bottoms {
        r.bottoms += 1;
        let sub = walk(b, false, read, mapped);
        r.pages += sub.pages;
        r.page_list.extend(sub.page_list.iter().copied());
        r.pages_mapped += sub.pages_mapped;
        r.bad_triangles += sub.bad_triangles;
        if sub.header_ok && sub.first_failure.is_none() {
            r.bottoms_ok += 1;
        } else if r.first_failure.is_none() {
            r.first_failure = sub.first_failure.map(|(a, k)| {
                (
                    a,
                    if k == "header not sane" {
                        "a bottom level's header not sane"
                    } else {
                        k
                    },
                )
            });
        }
    }
    r
}

/// `XH_GPU_BVH_SNAPSHOT=<dir>`: the pages a walk read, written once as
/// `page-<address>.bin` with a `manifest.txt` (the top level's address, the
/// frame, the walk's findings): the title memory an offline check (or a
/// harness that replays the tracers) needs, taken from one run.
pub fn snapshot(
    dir: &std::path::Path,
    top: u64,
    frame: u32,
    report: &Report,
    read: &dyn Fn(u64, &mut [u8]) -> bool,
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dir)?;
    let mut written = 0;
    let mut manifest = format!("top {top:#x}\nframe {frame}\nreport {report:?}\n");
    let mut seen = std::collections::HashSet::new();
    for &page in &report.page_list {
        if !seen.insert(page) {
            continue;
        }
        let mut bytes = vec![0u8; PAGE as usize];
        let ok = read(page, &mut bytes);
        manifest += &format!(
            "page {page:#x} {}\n",
            if ok { "read" } else { "unreadable" }
        );
        if ok {
            std::fs::write(dir.join(format!("page-{page:x}.bin")), &bytes)?;
            written += 1;
        }
    }
    std::fs::write(dir.join("manifest.txt"), manifest)?;
    Ok(written)
}

/// A snapshot read back: its pages as a reader (`walk` over a snapshot gives
/// the run's findings again, offline).
pub fn load(
    dir: &std::path::Path,
) -> std::io::Result<(u64, std::collections::BTreeMap<u64, Vec<u8>>)> {
    let manifest = std::fs::read_to_string(dir.join("manifest.txt"))?;
    let top = manifest
        .lines()
        .find_map(|l| l.strip_prefix("top 0x"))
        .and_then(|h| u64::from_str_radix(h, 16).ok())
        .unwrap_or(0);
    let mut pages = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if let Some(hex) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("page-"))
            .and_then(|n| n.strip_suffix(".bin"))
            && let Ok(at) = u64::from_str_radix(hex, 16)
        {
            pages.insert(at, std::fs::read(&path)?);
        }
    }
    Ok((top, pages))
}

/// A reader over loaded pages.
pub fn reader(
    pages: &std::collections::BTreeMap<u64, Vec<u8>>,
) -> impl Fn(u64, &mut [u8]) -> bool + '_ {
    move |at, out| {
        for (i, o) in out.iter_mut().enumerate() {
            let a = at + i as u64;
            match pages.get(&(a / PAGE * PAGE)) {
                Some(p) => *o = p[(a % PAGE) as usize],
                None => return false,
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn header(size_64b: u32, elements: u32, root: u32) -> [u8; 64] {
        let mut h = [0u8; 64];
        h[4..8].copy_from_slice(&size_64b.to_le_bytes());
        h[12..16].copy_from_slice(&elements.to_le_bytes());
        h[40..44].copy_from_slice(&64u32.to_le_bytes());
        h[48..52].copy_from_slice(&root.to_le_bytes());
        h
    }

    struct Memory(BTreeMap<u64, u8>);
    impl Memory {
        fn put(&mut self, at: u64, bytes: &[u8]) {
            for (i, b) in bytes.iter().enumerate() {
                self.0.insert(at + i as u64, *b);
            }
        }
        fn read(&self, at: u64, out: &mut [u8]) -> bool {
            for (i, o) in out.iter_mut().enumerate() {
                match self.0.get(&(at + i as u64)) {
                    Some(b) => *o = *b,
                    None => return false,
                }
            }
            true
        }
    }

    /// A top level with one box node over one instance, whose bottom level
    /// has a box over a triangle leaf: all found, all valid.
    fn world(bad_vertex: bool) -> Memory {
        let mut m = Memory(BTreeMap::new());
        let (top, bottom) = (0x7000_0000u64, 0x7001_0000u64);
        // Top: header, box32 at 64 bytes (pointer (1 << 3) | 5), instance at 192 ((3 << 3) | 6).
        m.put(top, &header(5, 1, (1 << 3) | 5));
        let mut b = [0u8; 128];
        b[0..4].copy_from_slice(&((3u32 << 3) | 6).to_le_bytes());
        for c in 1..4 {
            b[c * 4..c * 4 + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        m.put(top + 64, &b);
        let mut inst = [0u8; 128];
        inst[60..64].copy_from_slice(&((bottom >> 8) as u32).to_le_bytes());
        m.put(top + 192, &inst);
        // Bottom: header, box16 at 64 ((1 << 3) | 4), triangle leaf at 128 ((2 << 3) | 0).
        m.put(bottom, &header(3, 1, (1 << 3) | 4));
        let mut bb = [0u8; 64];
        bb[0..4].copy_from_slice(&(2u32 << 3).to_le_bytes());
        for c in 1..4 {
            bb[c * 4..c * 4 + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        m.put(bottom + 64, &bb);
        let mut tri = [0u8; 64];
        for i in 0..12 {
            let v = if bad_vertex && i == 4 {
                f32::NAN
            } else {
                i as f32
            };
            tri[i * 4..i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        m.put(bottom + 128, &tri);
        m
    }

    #[test]
    fn a_sound_world_walks_whole() {
        let m = world(false);
        let r = walk(0x7000_0000, true, &|a, o| m.read(a, o), &|_| true);
        assert!(r.header_ok);
        assert_eq!(
            (
                r.boxes,
                r.instances,
                r.bottoms,
                r.bottoms_ok,
                r.triangles,
                r.bad_triangles
            ),
            (1, 1, 1, 1, 0, 0)
        );
        assert_eq!(r.first_failure, None);
        assert_eq!(r.pages, r.pages_mapped);
    }

    #[test]
    fn failures_are_named_where_they_are() {
        let m = world(true);
        let r = walk(0x7000_0000, true, &|a, o| m.read(a, o), &|p| {
            p < 0x7001_0000
        });
        assert_eq!(r.bottoms_ok, 0);
        assert_eq!(
            r.first_failure.map(|f| f.1),
            Some("triangle with a vertex not finite")
        );
        assert!(
            r.pages_mapped < r.pages,
            "the bottom level's page is not mapped"
        );
        // Garbage in the header (wa25: num_elements a float's bits).
        let mut g = world(false);
        g.put(0x7000_0000 + 12, &1_117_885_096u32.to_le_bytes());
        let r = walk(0x7000_0000, true, &|a, o| g.read(a, o), &|_| true);
        assert_eq!(r.first_failure.map(|f| f.1), Some("header not sane"));
    }

    /// A snapshot written and read back walks to the same findings.
    #[test]
    fn a_snapshot_replays_the_walk() {
        let m = world(false);
        let r = walk(0x7000_0000, true, &|a, o| m.read(a, o), &|_| true);
        let dir = std::env::temp_dir().join(format!("bvh-snapshot-test-{}", std::process::id()));
        // (Pages the test memory does not fill whole read as unreadable there:
        // fill them for the snapshot.)
        let full = |a: u64, o: &mut [u8]| {
            for (i, b) in o.iter_mut().enumerate() {
                *b = m.0.get(&(a + i as u64)).copied().unwrap_or(0);
            }
            true
        };
        assert_eq!(snapshot(&dir, 0x7000_0000, 1, &r, &full).unwrap(), 2);
        let (top, pages) = load(&dir).unwrap();
        let again = walk(top, true, &reader(&pages), &|_| true);
        assert_eq!(
            (again.boxes, again.instances, again.bottoms_ok),
            (r.boxes, r.instances, r.bottoms_ok)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
