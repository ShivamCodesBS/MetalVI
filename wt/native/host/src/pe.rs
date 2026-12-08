//! Minimal PE32+ (x86-64) header parsing. Mapping lives in `module.rs`.

pub const DIR_EXPORT: usize = 0;
pub const DIR_IMPORT: usize = 1;
pub const DIR_EXCEPTION: usize = 3;
pub const DIR_BASERELOC: usize = 5;
pub const DIR_TLS: usize = 9;
pub const DIR_DELAY_IMPORT: usize = 13;

pub const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
pub const SCN_MEM_READ: u32 = 0x4000_0000;
pub const SCN_MEM_WRITE: u32 = 0x8000_0000;

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub rva: u32,
    pub vsize: u32,
    pub raw_off: u32,
    pub raw_size: u32,
    pub chars: u32,
}

#[derive(Debug, Clone)]
pub struct PeInfo {
    pub image_base: u64,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub entry_rva: u32,
    pub is_dll: bool,
    pub stack_reserve: u64,
    pub sections: Vec<Section>,
    /// (rva, size) for each of the 16 data directories.
    pub dirs: [(u32, u32); 16],
}

fn u16_at(d: &[u8], o: usize) -> Result<u16, String> {
    d.get(o..o + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| format!("truncated at {o:#x}"))
}
fn u32_at(d: &[u8], o: usize) -> Result<u32, String> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("truncated at {o:#x}"))
}
fn u64_at(d: &[u8], o: usize) -> Result<u64, String> {
    d.get(o..o + 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("truncated at {o:#x}"))
}

pub fn parse(d: &[u8]) -> Result<PeInfo, String> {
    if u16_at(d, 0)? != 0x5A4D {
        return Err("not an MZ image".into());
    }
    let pe = u32_at(d, 0x3C)? as usize;
    if u32_at(d, pe)? != 0x0000_4550 {
        return Err("missing PE signature".into());
    }
    let coff = pe + 4;
    if u16_at(d, coff)? != 0x8664 {
        return Err("not an AMD64 image".into());
    }
    let nsec = u16_at(d, coff + 2)? as usize;
    let opt_size = u16_at(d, coff + 16)? as usize;
    let chars = u16_at(d, coff + 18)?;
    let opt = coff + 20;
    if u16_at(d, opt)? != 0x20B {
        return Err("not PE32+".into());
    }
    let ndirs = (u32_at(d, opt + 108)? as usize).min(16);
    let mut dirs = [(0u32, 0u32); 16];
    for (i, dir) in dirs.iter_mut().enumerate().take(ndirs) {
        *dir = (u32_at(d, opt + 112 + i * 8)?, u32_at(d, opt + 116 + i * 8)?);
    }
    let mut sections = Vec::with_capacity(nsec);
    let sec0 = opt + opt_size;
    for i in 0..nsec {
        let s = sec0 + i * 40;
        let raw = d.get(s..s + 8).ok_or("truncated section table")?;
        let name = String::from_utf8_lossy(raw)
            .trim_end_matches('\0')
            .to_string();
        sections.push(Section {
            name,
            vsize: u32_at(d, s + 8)?,
            rva: u32_at(d, s + 12)?,
            raw_size: u32_at(d, s + 16)?,
            raw_off: u32_at(d, s + 20)?,
            chars: u32_at(d, s + 36)?,
        });
    }
    Ok(PeInfo {
        image_base: u64_at(d, opt + 24)?,
        entry_rva: u32_at(d, opt + 16)?,
        size_of_image: u32_at(d, opt + 56)?,
        size_of_headers: u32_at(d, opt + 60)?,
        stack_reserve: u64_at(d, opt + 72)?,
        is_dll: chars & 0x2000 != 0,
        sections,
        dirs,
    })
}
