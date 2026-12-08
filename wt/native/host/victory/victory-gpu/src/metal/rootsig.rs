//! The binding layout of a root signature, parsed from the serialized blob
//! the title creates it from (a DXBC container with an `RTS0` part; the
//! layout is described in `root/serialize.rs`, which writes it).
//!
//! A draw record carries the root arguments by parameter index
//! (`record::RootArguments`); this says what each parameter is: which
//! shader registers a table's ranges cover, where root constants go, and
//! which register a root view is. The shader pass needs both to build the
//! argument buffers its translated shaders read.

/// `D3D12_ROOT_PARAMETER_TYPE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Parameter {
    Table(Vec<Range>),
    Constants {
        register: u32,
        space: u32,
        count: u32,
    },
    /// A root descriptor: constant buffer (2), shader resource (3) or
    /// unordered access (4) by GPU address.
    View {
        kind: u32,
        register: u32,
        space: u32,
        flags: u32,
    },
}

/// One range of a descriptor table (`D3D12_DESCRIPTOR_RANGE1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Range {
    /// 0 shader resources, 1 unordered access, 2 constant buffers, 3 samplers.
    pub(crate) kind: u32,
    /// `u32::MAX`: unbounded.
    pub(crate) count: u32,
    pub(crate) register: u32,
    pub(crate) space: u32,
    pub(crate) flags: u32,
    /// Descriptors from the table's start; `u32::MAX`: after the range before.
    pub(crate) offset: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Layout {
    /// The part's version word: 1 (1.0), 2 (1.1), 3 (1.2).
    pub(crate) version: u32,
    pub(crate) flags: u32,
    /// Each parameter and its shader visibility.
    pub(crate) parameters: Vec<(Parameter, u32)>,
    /// Static samplers as their words (13; 14 with flags in 1.2).
    pub(crate) static_samplers: Vec<Vec<u32>>,
}

impl Layout {
    /// Whether shaders index the descriptor heaps directly
    /// (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` or the sampler heap's flag).
    pub(crate) fn heap_indexed(&self) -> bool {
        self.flags & 0xc00 != 0
    }
}

/// The `RTS0` part of a DXBC container, or `blob` itself if it is a bare part.
fn rts0(blob: &[u8]) -> Option<&[u8]> {
    if blob.get(..4) != Some(b"DXBC") {
        return Some(blob);
    }
    let word =
        |at: usize| Some(u32::from_le_bytes(blob.get(at..at + 4)?.try_into().ok()?) as usize);
    let parts = word(28)?;
    (0..parts).find_map(|i| {
        let at = word(32 + 4 * i)?;
        let size = word(at + 4)?;
        (blob.get(at..at + 4)? == b"RTS0")
            .then(|| blob.get(at + 8..at + 8 + size))
            .flatten()
    })
}

/// The layout a serialized root signature describes; `None` if the blob is
/// not one.
pub(crate) fn parse(blob: &[u8]) -> Option<Layout> {
    let part = rts0(blob)?;
    let word = |at: usize| {
        Some(u32::from_le_bytes(
            part.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let (version, count, at, samplers, samplers_at, flags) = (
        word(0)?,
        word(4)?,
        word(8)?,
        word(12)?,
        word(16)?,
        word(20)?,
    );
    if !(1..=3).contains(&version) || count > 64 || samplers > 2048 {
        return None;
    }
    let (range_words, has_flags) = if version == 1 { (5, false) } else { (6, true) };
    let mut parameters = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let entry = at as usize + 12 * i;
        let (kind, visibility, payload) =
            (word(entry)?, word(entry + 4)?, word(entry + 8)? as usize);
        let parameter = match kind {
            0 => {
                let (ranges, ranges_at) = (word(payload)?, word(payload + 4)? as usize);
                if ranges > 4096 {
                    return None;
                }
                let mut table = Vec::with_capacity(ranges as usize);
                for r in 0..ranges as usize {
                    let w = |k: usize| word(ranges_at + 4 * (r * range_words + k));
                    table.push(Range {
                        kind: w(0)?,
                        count: w(1)?,
                        register: w(2)?,
                        space: w(3)?,
                        flags: if has_flags { w(4)? } else { 0 },
                        offset: w(range_words - 1)?,
                    });
                }
                Parameter::Table(table)
            }
            1 => Parameter::Constants {
                register: word(payload)?,
                space: word(payload + 4)?,
                count: word(payload + 8)?,
            },
            2..=4 => Parameter::View {
                kind,
                register: word(payload)?,
                space: word(payload + 4)?,
                flags: if has_flags { word(payload + 8)? } else { 0 },
            },
            _ => return None,
        };
        parameters.push((parameter, visibility));
    }
    let sampler_words = if version == 3 { 14 } else { 13 };
    let mut static_samplers = Vec::with_capacity(samplers as usize);
    for s in 0..samplers as usize {
        let words: Option<Vec<u32>> = (0..sampler_words)
            .map(|k| word(samplers_at as usize + 4 * (s * sampler_words + k)))
            .collect();
        static_samplers.push(words?);
    }
    Some(Layout {
        version,
        flags,
        parameters,
        static_samplers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the serializer writes for a title's description comes back as
    /// that description: a table of two ranges, constants, a root view and
    /// a static sampler, in versions 1.0 and 1.1.
    #[test]
    fn serialized_signatures_parse_back() {
        use crate::object::{S_OK, slot};
        use crate::root::{Desc, serialize};
        #[repr(C)]
        struct Parameter32 {
            kind: u32,
            payload: [u64; 2],
            visibility: u32,
        }
        for version in [1u32, 2] {
            let ranges_1_0: [[u32; 5]; 2] = [[0, 4, 0, 0, 0xffff_ffff], [1, 1, 3, 1, 7]];
            let ranges_1_1: [[u32; 6]; 2] = [[0, 4, 0, 0, 2, 0xffff_ffff], [1, 1, 3, 1, 0, 7]];
            let ranges = if version == 1 {
                ranges_1_0.as_ptr() as u64
            } else {
                ranges_1_1.as_ptr() as u64
            };
            let parameters = [
                Parameter32 {
                    kind: 0,
                    payload: [2, ranges],
                    visibility: 5,
                },
                Parameter32 {
                    kind: 1,
                    payload: [2u64 | 1 << 32, 16],
                    visibility: 0,
                },
                Parameter32 {
                    kind: 2,
                    payload: [3u64 | 4 << 32, 8],
                    visibility: 1,
                },
            ];
            let sampler = [0x15u32, 1, 1, 1, 0, 16, 4, 2, 0, 0x7f7f_ffff, 9, 0, 5];
            let desc = Desc::test(
                3,
                parameters.as_ptr().cast(),
                1,
                sampler.as_ptr().cast(),
                0x0400_0401,
            );
            let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(serialize(&desc, version, &mut blob, &mut error), S_OK);
            let blob = blob.cast_const().cast::<crate::object::Object>();
            let data = slot::<test_fn!(fn(crate::object::This) -> *const u8)>(blob, 0x18)(blob);
            let size = slot::<test_fn!(fn(crate::object::This) -> usize)>(blob, 0x20)(blob);
            // SAFETY: the blob's own bytes.
            let layout = parse(unsafe { std::slice::from_raw_parts(data, size) }).unwrap();
            assert_eq!(
                (layout.version, layout.flags),
                (version, 0x401),
                "console flags are dropped by the serializer"
            );
            assert!(layout.heap_indexed());
            let flags = |f| if version == 1 { 0 } else { f };
            assert_eq!(
                layout.parameters,
                [
                    (
                        Parameter::Table(vec![
                            Range {
                                kind: 0,
                                count: 4,
                                register: 0,
                                space: 0,
                                flags: flags(2),
                                offset: 0xffff_ffff
                            },
                            Range {
                                kind: 1,
                                count: 1,
                                register: 3,
                                space: 1,
                                flags: 0,
                                offset: 7
                            },
                        ]),
                        5
                    ),
                    (
                        Parameter::Constants {
                            register: 2,
                            space: 1,
                            count: 16
                        },
                        0
                    ),
                    (
                        Parameter::View {
                            kind: 2,
                            register: 3,
                            space: 4,
                            flags: flags(8)
                        },
                        1
                    ),
                ]
            );
            assert_eq!(layout.static_samplers, [sampler.to_vec()]);
            slot::<test_fn!(fn(crate::object::This) -> u32)>(blob, 0x10)(blob);
        }
    }

    #[test]
    fn what_is_not_a_root_signature_is_refused() {
        assert_eq!(parse(&[]), None);
        assert_eq!(parse(&[1, 2, 3, 4]), None);
        assert_eq!(parse(b"DXBC"), None);
        // A header that promises parameters the blob does not hold.
        let words = [1u32, 3, 24, 0, 24, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(parse(&bytes), None);
        // No parameters at all is a signature.
        let words = [2u32, 0, 24, 0, 24, 1];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            parse(&bytes),
            Some(Layout {
                version: 2,
                flags: 1,
                ..Default::default()
            })
        );
    }
}
