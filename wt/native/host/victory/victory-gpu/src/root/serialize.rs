//! Root signature serialization without a host `d3d12.dll` (xhost port).
//!
//! On Windows the serializers forward to the host's. Off Windows the same
//! bytes are produced here: a DXBC container with one `RTS0` part, which is
//! what the title hands back to `CreateRootSignature` and what a backend
//! parses for the binding layout. The part's layout (all offsets from the
//! part's start):
//!
//! ```text
//! header      version, parameter count, parameters offset,
//!             sampler count, samplers offset, flags
//! parameters  type, visibility, payload offset            (12 bytes each)
//! payloads    table: range count, ranges offset, then the ranges
//!             (20 bytes in 1.0; 24 with flags from 1.1)
//!             constants: register, space, count
//!             descriptor: register, space (and flags from 1.1)
//! samplers    52 bytes each (56 with flags in 1.2)
//! ```

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use super::Desc;
use crate::object::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, HRESULT, Iid, S_OK, guid};

/// `D3D_ROOT_SIGNATURE_VERSION_1_0`, `_1_1`, `_1_2`: also the part's version word.
const V1_0: u32 = 1;
const V1_1: u32 = 2;
const V1_2: u32 = 3;

const TABLE: u32 = 0;
const CONSTANTS: u32 = 1;
/// Root descriptors: constant buffer 2, shader resource 3, unordered access 4.
const LAST_DESCRIPTOR: u32 = 4;

/// A root parameter as titles pass it (both versions are 32 bytes): type,
/// then a union (table: range count and ranges; constants: three words;
/// descriptor: two words, three from 1.1), then visibility.
#[repr(C)]
struct Parameter {
    kind: u32,
    payload: [u64; 2],
    visibility: u32,
}
const _: () = assert!(size_of::<Parameter>() == 32);

/// The serialized bytes of `desc` at `version`, or why not.
///
/// # Safety
/// `desc` describes memory laid out as that version's description: its
/// parameter, range and sampler arrays hold the counts it states.
pub(super) unsafe fn part(desc: &Desc, version: u32) -> Result<Vec<u8>, HRESULT> {
    if !(V1_0..=V1_2).contains(&version) {
        return Err(E_INVALIDARG);
    }
    let (range_words, descriptor_words) = if version == V1_0 { (5, 2) } else { (6, 3) };
    let sampler_words = if version == V1_2 { 14 } else { 13 };
    if (desc.parameter_count > 0 && desc.parameters.is_null())
        || (desc.sampler_count > 0 && desc.samplers.is_null())
    {
        return Err(E_INVALIDARG);
    }
    // SAFETY: the caller's contract; a count of zero reads nothing.
    let parameters: &[Parameter] = match desc.parameter_count {
        0 => &[],
        n => unsafe { std::slice::from_raw_parts(desc.parameters.cast(), n as usize) },
    };
    let mut out: Vec<u32> = vec![
        version,
        desc.parameter_count,
        24,
        desc.sampler_count,
        0,
        desc.flags,
    ];
    let table_at = out.len();
    out.resize(table_at + 3 * parameters.len(), 0);
    for (i, p) in parameters.iter().enumerate() {
        let payload_at = out.len() as u32 * 4;
        out[table_at + 3 * i..][..3].copy_from_slice(&[p.kind, p.visibility, payload_at]);
        // The union's words, as the title wrote them.
        let words = |n: usize| -> Vec<u32> {
            // SAFETY: inside the parameter's 16 payload bytes.
            (0..n)
                .map(|k| unsafe { (&raw const p.payload).cast::<u32>().add(k).read_unaligned() })
                .collect()
        };
        match p.kind {
            TABLE => {
                let count = p.payload[0] as u32;
                let ranges = p.payload[1] as *const u32;
                if count > 0 && ranges.is_null() {
                    return Err(E_INVALIDARG);
                }
                out.extend([count, payload_at + 8]);
                for k in 0..count as usize * range_words {
                    // SAFETY: `count` ranges of `range_words` words each.
                    out.push(unsafe { ranges.add(k).read_unaligned() });
                }
            }
            CONSTANTS => out.extend(words(3)),
            kind if kind <= LAST_DESCRIPTOR => out.extend(words(descriptor_words)),
            _ => return Err(E_INVALIDARG),
        }
    }
    out[4] = out.len() as u32 * 4;
    for k in 0..desc.sampler_count as usize * sampler_words {
        // SAFETY: `sampler_count` samplers of `sampler_words` words each.
        out.push(unsafe { desc.samplers.cast::<u32>().add(k).read_unaligned() });
    }
    Ok(out.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// A DXBC container holding `part` as its one `RTS0` part.
pub(super) fn container(part: &[u8]) -> Vec<u8> {
    const HEADER: usize = 4 + 16 + 4 + 4 + 4 + 4;
    let total = HEADER + 8 + part.len();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0u8; 16]);
    out.extend(1u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend((HEADER as u32).to_le_bytes());
    out.extend(b"RTS0");
    out.extend((part.len() as u32).to_le_bytes());
    out.extend(part);
    let checksum = checksum(&out[20..]);
    out[4..20].copy_from_slice(&checksum);
    out
}

/// The container's checksum over everything after it: MD5's rounds with the
/// format's own last block (the bit count leads it, and `bits >> 2 | 1`
/// ends it), and no further finishing.
fn checksum(data: &[u8]) -> [u8; 16] {
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let (blocks, rest) = data.as_chunks::<64>();
    for block in blocks {
        md5_block(&mut state, block);
    }
    let bits = (data.len() as u32).wrapping_mul(8);
    let mut last = [0u8; 64];
    if rest.len() >= 56 {
        // No room for both counts: the rest and its end mark first.
        last[..rest.len()].copy_from_slice(rest);
        last[rest.len()] = 0x80;
        md5_block(&mut state, &last);
        last = [0; 64];
    } else {
        last[4..4 + rest.len()].copy_from_slice(rest);
        last[4 + rest.len()] = 0x80;
    }
    last[..4].copy_from_slice(&bits.to_le_bytes());
    last[60..].copy_from_slice(&(bits >> 2 | 1).to_le_bytes());
    md5_block(&mut state, &last);
    let mut out = [0; 16];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..][..4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// One MD5 round over a 64-byte block (RFC 1321).
fn md5_block(state: &mut [u32; 4], block: &[u8; 64]) {
    const SHIFTS: [[u32; 4]; 4] = [
        [7, 12, 17, 22],
        [5, 9, 14, 20],
        [4, 11, 16, 23],
        [6, 10, 15, 21],
    ];
    let words: [u32; 16] = std::array::from_fn(|i| {
        u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ])
    });
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => (b & c | !b & d, i),
            1 => (d & b | !d & c, (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), 7 * i % 16),
        };
        // The sine table, computed as the RFC defines it.
        let k = (((i + 1) as f64).sin().abs() * 4_294_967_296.0) as u32;
        let rotated = a
            .wrapping_add(f)
            .wrapping_add(k)
            .wrapping_add(words[g])
            .rotate_left(SHIFTS[i / 16][i % 4]);
        (a, d, c, b) = (d, c, b, b.wrapping_add(rotated));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}

/// `ID3DBlob` (`ID3D10Blob`).
const BLOB_IID: Iid = guid(
    0x8ba5fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);
const UNKNOWN_IID: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// A blob as titles hold it: IUnknown, then the buffer's address and size.
#[repr(C)]
struct Blob {
    methods: *const [*const (); 5],
    references: AtomicU32,
    bytes: Vec<u8>,
}

struct BlobMethods([*const (); 5]);
// SAFETY: function addresses only.
unsafe impl Sync for BlobMethods {}

static BLOB_METHODS: BlobMethods = BlobMethods([
    xh_guest::slot!(blob_query),
    xh_guest::slot!(blob_add_ref),
    xh_guest::slot!(blob_release),
    xh_guest::slot!(blob_pointer),
    xh_guest::slot!(blob_size),
]);

#[xh_guest::guest]
extern "win64" fn blob_query(this: *mut Blob, iid: *const Iid, out: *mut *mut Blob) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title passes an interface id (null is tolerated).
    let known = unsafe { iid.as_ref() }.is_some_and(|iid| *iid == BLOB_IID || *iid == UNKNOWN_IID);
    // SAFETY: checked non-null.
    unsafe { out.write(if known { this } else { std::ptr::null_mut() }) };
    if known {
        blob_add_ref(this);
        S_OK
    } else {
        E_NOINTERFACE
    }
}
#[xh_guest::guest]
extern "win64" fn blob_add_ref(this: *mut Blob) -> u32 {
    // SAFETY: a blob we handed out and the title still holds.
    unsafe { &*this }.references.fetch_add(1, Ordering::Relaxed) + 1
}
#[xh_guest::guest]
extern "win64" fn blob_release(this: *mut Blob) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.references.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; made by `Box::into_raw` in `blob`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}
#[xh_guest::guest]
extern "win64" fn blob_pointer(this: *mut Blob) -> *const c_void {
    // SAFETY: as above.
    unsafe { &*this }.bytes.as_ptr().cast()
}
#[xh_guest::guest]
extern "win64" fn blob_size(this: *mut Blob) -> usize {
    // SAFETY: as above.
    unsafe { &*this }.bytes.len()
}

/// A blob holding `bytes`, with one reference (the title's).
fn blob(bytes: Vec<u8>) -> *mut c_void {
    Box::into_raw(Box::new(Blob {
        methods: &BLOB_METHODS.0,
        references: AtomicU32::new(1),
        bytes,
    }))
    .cast()
}

/// What both serializers do once they have the description and its
/// version: the container in a blob at `out`, no error blob (ours has
/// nothing to say beyond the result).
///
/// # Safety
/// As [`part`].
pub(super) unsafe fn serialize(
    desc: &Desc,
    version: u32,
    out: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    if !error.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { error.write(std::ptr::null_mut()) };
    }
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller's contract.
    match unsafe { part(desc, version) } {
        Ok(part) => {
            // SAFETY: checked non-null.
            unsafe { out.write(blob(container(&part))) };
            S_OK
        }
        Err(hr) => {
            // SAFETY: checked non-null.
            unsafe { out.write(std::ptr::null_mut()) };
            hr
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// An empty 1.0 root signature: the format's fixed header and a 24-byte
    /// part. (The checksum's algorithm was checked against containers a
    /// real toolchain wrote; none can be kept in the repository.)
    #[test]
    fn the_container_holds_one_part() {
        let desc = Desc {
            parameter_count: 0,
            parameters: std::ptr::null(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 1,
        };
        // SAFETY: no arrays.
        let part = unsafe { part(&desc, V1_0) }.unwrap();
        assert_eq!(words(&part), [1, 0, 24, 0, 24, 1]);
        let dxbc = container(&part);
        assert_eq!(&dxbc[..4], b"DXBC");
        assert_eq!(words(&dxbc[20..36]), [1, 68, 1, 36]);
        assert_eq!(&dxbc[36..40], b"RTS0");
        assert_eq!(words(&dxbc[40..44]), [24]);
        assert_eq!(&dxbc[44..], part);
        // The checksum covers everything after it.
        assert_eq!(dxbc[4..20], checksum(&dxbc[20..]));
        assert_ne!(dxbc[4..20], [0; 16]);
    }

    /// The rounds are MD5's: with MD5's own last block they give MD5.
    #[test]
    fn the_rounds_are_md5s() {
        let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        let mut block = [0u8; 64];
        block[..3].copy_from_slice(b"abc");
        block[3] = 0x80;
        block[56] = 24;
        md5_block(&mut state, &block);
        let digest: Vec<u8> = state.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            digest,
            [
                0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1,
                0x7f, 0x72
            ]
        );
        // Both shapes of the last block (short and long rests) run.
        assert_ne!(checksum(&[1; 10]), checksum(&[1; 60]));
        assert_ne!(checksum(&[1; 56]), checksum(&[1; 55]));
    }

    #[test]
    fn parameters_keep_their_payloads_by_version() {
        // A table of two ranges, constants, and a descriptor.
        let ranges_1_1: [[u32; 6]; 2] = [[0, 4, 0, 0, 2, 0xffff_ffff], [1, 1, 3, 1, 0, 7]];
        let table = Parameter {
            kind: TABLE,
            payload: [2, ranges_1_1.as_ptr() as u64],
            visibility: 5,
        };
        let constants = Parameter {
            kind: CONSTANTS,
            payload: [2 | 1 << 32, 16],
            visibility: 0,
        };
        let descriptor = Parameter {
            kind: 2,
            payload: [3 | 4 << 32, 8],
            visibility: 1,
        };
        let sampler: [u32; 13] = std::array::from_fn(|i| 100 + i as u32);
        let parameters = [table, constants, descriptor];
        let desc = Desc {
            parameter_count: 3,
            parameters: parameters.as_ptr().cast(),
            sampler_count: 1,
            samplers: sampler.as_ptr().cast(),
            flags: 0x21,
        };
        // SAFETY: the arrays above, in the 1.1 layout.
        let w = words(&unsafe { part(&desc, V1_1) }.unwrap());
        assert_eq!(w[..6], [2, 3, 24, 1, 4 * (w.len() as u32 - 13), 0x21]);
        // The parameter table: type, visibility, payload offset.
        assert_eq!(w[6..15], [0, 5, 60, 1, 0, 116, 2, 1, 128]);
        // The table: two ranges right behind it.
        assert_eq!(w[15..17], [2, 68]);
        assert_eq!(w[17..29], ranges_1_1.concat());
        assert_eq!(w[29..32], [2, 1, 16]);
        assert_eq!(w[32..35], [3, 4, 8]);
        assert_eq!(w[35..], sampler);

        // In 1.0 a descriptor has no flags (and ranges five words).
        let lone = [Parameter {
            kind: 3,
            payload: [9 | 1 << 32, 0xdead],
            visibility: 0,
        }];
        let desc = Desc {
            parameter_count: 1,
            parameters: lone.as_ptr().cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0,
        };
        // SAFETY: one parameter.
        let w = words(&unsafe { part(&desc, V1_0) }.unwrap());
        assert_eq!(w, [1, 1, 24, 0, 44, 0, 3, 0, 36, 9, 1]);
        // An unknown parameter type or version is refused.
        let bad = [Parameter {
            kind: 9,
            payload: [0, 0],
            visibility: 0,
        }];
        let desc = Desc {
            parameter_count: 1,
            parameters: bad.as_ptr().cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0,
        };
        // SAFETY: one parameter.
        assert_eq!(unsafe { part(&desc, V1_0) }, Err(E_INVALIDARG));
        // SAFETY: as above.
        assert_eq!(unsafe { part(&desc, 7) }, Err(E_INVALIDARG));
    }

    #[test]
    fn the_blob_is_a_counted_buffer() {
        let desc = Desc {
            parameter_count: 0,
            parameters: std::ptr::null(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0,
        };
        let mut out = std::ptr::null_mut();
        let mut error = 1 as *mut c_void;
        // SAFETY: no arrays; valid out pointers.
        assert_eq!(
            unsafe { serialize(&desc, V1_0, &mut out, &mut error) },
            S_OK
        );
        assert!(error.is_null());
        let blob = out.cast::<Blob>();
        assert_eq!(blob_size(blob), 68);
        // SAFETY: the blob's own buffer.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(blob_pointer(blob).cast::<u8>(), 4) },
            b"DXBC"
        );
        let mut same = std::ptr::null_mut();
        assert_eq!(blob_query(blob, &BLOB_IID, &mut same), S_OK);
        assert_eq!(same, blob);
        assert_eq!(blob_query(blob, &[0x5a; 16], &mut same), E_NOINTERFACE);
        assert_eq!(blob_release(blob), 1);
        assert_eq!(blob_release(blob), 0);
    }
}
