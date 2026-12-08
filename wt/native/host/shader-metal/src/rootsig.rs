//! The HOST root signature a translated shader is compiled against.
//!
//! Not the console's `RTS0` blob: `victory_shader::emit` gives every
//! translated shader bindings of its own (see that module's notes), and the
//! Windows backend builds a root signature from them
//! (`victory-gpu/src/pipeline/host.rs`, `HostPipeline::new`). This module
//! builds the same thing, in the same parameter order:
//!
//! 1. the stage's user data: `b0, space0` as 32-bit root constants,
//!    [`HostShader::user_data_dwords`] of them (absent when the shader reads
//!    none);
//! 2. its root CBVs `b<slot>, space1`, root SRVs `t<slot>, space1` and root
//!    UAVs `u<slot>, space1`, in that order, `slot` the title's root parameter
//!    index (or one of victory-shader's own: `SLOT_STRIDES`, `SLOT_MEMORY`,
//!    `SLOT_FAULTS`);
//! 3. its immediate samplers as static samplers `s<n>, space0`;
//!
//! with `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED`
//! (every other view and sampler is `ResourceDescriptorHeap[i]` /
//! `SamplerDescriptorHeap[i]`) and, for graphics, `ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`.
//!
//! On Windows one root signature spans the pipeline's stages (each stage's
//! parameters have that stage's visibility). Metal binds buffers per stage,
//! so here the default is one root signature **per shader**
//! ([`HostRootSignature::for_shader`]): its top-level argument buffer is
//! bound to that stage alone, and a translation depends on nothing but its
//! own container. [`HostRootSignature::for_pipeline`] builds the Windows
//! layout for callers that want one argument buffer for all stages.
//!
//! [`HostRootSignature::serialize`] and [`HostRootSignature::parse`] use
//! D3D12's serialized form (version 1.1; a `DXBC` container with one `RTS0`
//! part, or the bare part), so a signature can be passed around as bytes
//! and hashed.

use victory_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES,
    USER_DATA_SPACE,
};

use crate::Stage;

/// `D3D12_ROOT_SIGNATURE_FLAGS` bits used here.
pub mod flags {
    pub const ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT: u32 = 0x1;
    pub const CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED: u32 = 0x400;
    pub const SAMPLER_HEAP_DIRECTLY_INDEXED: u32 = 0x800;
}

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Visibility {
    All = 0,
    Vertex = 1,
    Hull = 2,
    Domain = 3,
    Geometry = 4,
    Pixel = 5,
    Amplification = 6,
    Mesh = 7,
}

impl Visibility {
    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::All,
            1 => Self::Vertex,
            2 => Self::Hull,
            3 => Self::Domain,
            4 => Self::Geometry,
            5 => Self::Pixel,
            6 => Self::Amplification,
            7 => Self::Mesh,
            _ => return None,
        })
    }

    /// The visibility of a stage's own parameters in a pipeline-wide signature.
    pub fn of(stage: Stage) -> Self {
        match stage {
            Stage::Vertex => Self::Vertex,
            Stage::Pixel => Self::Pixel,
            Stage::Mesh => Self::Mesh,
            Stage::Amplification => Self::Amplification,
            Stage::Compute => Self::All,
        }
    }
}

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RangeKind {
    Srv = 0,
    Uav = 1,
    Cbv = 2,
    Sampler = 3,
}

/// `D3D12_DESCRIPTOR_RANGE1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Range {
    pub kind: RangeKind,
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
    pub flags: u32,
    /// `u32::MAX`: appended.
    pub offset: u32,
}

/// A root descriptor's kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewKind {
    Cbv,
    Srv,
    Uav,
}

/// `D3D12_ROOT_PARAMETER1` without its visibility.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ParamKind {
    Table(Vec<Range>),
    Constants {
        register: u32,
        space: u32,
        dwords: u32,
    },
    View {
        kind: ViewKind,
        register: u32,
        space: u32,
        flags: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Param {
    pub kind: ParamKind,
    pub visibility: Visibility,
}

/// `D3D12_STATIC_SAMPLER_DESC`, the enumerations as their D3D12 values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub register: u32,
    pub space: u32,
    pub visibility: Visibility,
}

/// What a root parameter of a host signature is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// The stage's user-data dwords (`b0, space0`).
    UserData { dwords: u32 },
    /// A root view of the title's root parameter `slot`, or one of
    /// victory-shader's own slots (253, 254, 255).
    RootView { kind: ViewKind, slot: u8 },
}

/// How root SRVs and UAVs of the title are declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RootViews {
    /// Root descriptors: the top-level argument buffer holds the buffer's GPU
    /// address (no size: reads past the end are not bounded). What the Windows
    /// backend does with `VICTORY_ROOT_SRV_DIRECT=1`.
    #[default]
    Descriptors,
    /// One-view descriptor tables (the Windows default): the argument buffer
    /// holds the address of a one-entry descriptor table, whose entry carries
    /// the view's length. victory-shader's own slots stay root descriptors.
    Tables,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct HostRootSignature {
    pub params: Vec<Param>,
    pub static_samplers: Vec<StaticSampler>,
    pub flags: u32,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RootSignatureError {
    #[error("not a serialized root signature: {0}")]
    Malformed(&'static str),
    #[error("serialized root signature version {0} (1 and 2 are known)")]
    Version(u32),
}

/// `D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE`, as the Windows backend declares root views.
const DATA_VOLATILE: u32 = 2;
/// `D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | DATA_VOLATILE`.
const RANGE_VOLATILE: u32 = 1 | 2;

impl HostRootSignature {
    /// The signature of one shader on its own: every parameter visible to all
    /// stages (it is bound to that stage only).
    pub fn for_shader(host: &HostShader, stage: Stage, views: RootViews) -> Self {
        let mut s = HostRootSignature {
            flags: Self::flags_for(stage == Stage::Compute),
            ..Default::default()
        };
        s.push_stage(host, Visibility::All, views);
        s
    }

    /// One signature for all stages of a pipeline, as the Windows backend
    /// builds it: the stages in order (vertex or mesh, then pixel; or the
    /// compute stage), each stage's parameters with its visibility.
    pub fn for_pipeline(stages: &[(&HostShader, Stage)], views: RootViews) -> Self {
        let compute = matches!(stages, [(_, Stage::Compute)]);
        let mut s = HostRootSignature {
            flags: Self::flags_for(compute),
            ..Default::default()
        };
        for (host, stage) in stages {
            s.push_stage(host, Visibility::of(*stage), views);
        }
        s
    }

    fn flags_for(compute: bool) -> u32 {
        let input = if compute {
            0
        } else {
            flags::ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
        };
        input | flags::CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | flags::SAMPLER_HEAP_DIRECTLY_INDEXED
    }

    fn push_stage(&mut self, host: &HostShader, visibility: Visibility, views: RootViews) {
        let dwords = host.user_data_dwords();
        if dwords > 0 {
            self.params.push(Param {
                kind: ParamKind::Constants {
                    register: 0,
                    space: USER_DATA_SPACE,
                    dwords,
                },
                visibility,
            });
        }
        for (slots, kind) in [
            (&host.root_cbvs, ViewKind::Cbv),
            (&host.root_srvs, ViewKind::Srv),
            (&host.root_uavs, ViewKind::Uav),
        ] {
            for &slot in slots {
                let ours = match kind {
                    ViewKind::Uav => slot == SLOT_FAULTS,
                    _ => slot == SLOT_STRIDES || slot == SLOT_MEMORY,
                };
                let table = views == RootViews::Tables && kind != ViewKind::Cbv && !ours;
                let kind = if table {
                    ParamKind::Table(vec![Range {
                        kind: if kind == ViewKind::Uav {
                            RangeKind::Uav
                        } else {
                            RangeKind::Srv
                        },
                        count: 1,
                        base_register: u32::from(slot),
                        space: ROOT_CBV_SPACE,
                        flags: RANGE_VOLATILE,
                        offset: 0,
                    }])
                } else {
                    ParamKind::View {
                        kind,
                        register: u32::from(slot),
                        space: ROOT_CBV_SPACE,
                        flags: DATA_VOLATILE,
                    }
                };
                self.params.push(Param { kind, visibility });
            }
        }
        for (n, s) in host.static_samplers.iter().enumerate() {
            self.static_samplers.push(StaticSampler {
                filter: s.filter,
                address: s.address,
                mip_lod_bias: s.mip_lod_bias,
                max_anisotropy: s.max_anisotropy,
                comparison: s.comparison,
                border: s.border,
                min_lod: s.min_lod,
                max_lod: s.max_lod,
                register: n as u32,
                space: SAMPLER_SPACE,
                visibility,
            });
        }
    }

    /// What each parameter is for, by parameter index, where it is one of the
    /// shapes [`for_shader`](Self::for_shader) and
    /// [`for_pipeline`](Self::for_pipeline) make (`None`: something else).
    pub fn roles(&self) -> Vec<Option<Role>> {
        self.params
            .iter()
            .map(|p| match &p.kind {
                ParamKind::Constants {
                    register: 0,
                    space,
                    dwords,
                } if *space == USER_DATA_SPACE => Some(Role::UserData { dwords: *dwords }),
                ParamKind::View {
                    kind,
                    register,
                    space,
                    ..
                } if *space == ROOT_CBV_SPACE => Some(Role::RootView {
                    kind: *kind,
                    slot: u8::try_from(*register).ok()?,
                }),
                ParamKind::Table(ranges) => match ranges[..] {
                    [
                        Range {
                            kind,
                            count: 1,
                            base_register,
                            space,
                            ..
                        },
                    ] if space == ROOT_CBV_SPACE => {
                        let kind = match kind {
                            RangeKind::Srv => ViewKind::Srv,
                            RangeKind::Uav => ViewKind::Uav,
                            RangeKind::Cbv => ViewKind::Cbv,
                            RangeKind::Sampler => return None,
                        };
                        Some(Role::RootView {
                            kind,
                            slot: u8::try_from(base_register).ok()?,
                        })
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    /// D3D12's serialized form, version 1.1, in a `DXBC` container (its
    /// checksum left zero: nothing here verifies it).
    pub fn serialize(&self) -> Vec<u8> {
        let mut d: Vec<u8> = Vec::new();
        let put = |d: &mut Vec<u8>, v: u32| d.extend_from_slice(&v.to_le_bytes());
        let header = 24;
        let params_at = header;
        let samplers_at = params_at + 12 * self.params.len();
        let mut payload_at = samplers_at + 52 * self.static_samplers.len();
        put(&mut d, 2);
        put(&mut d, self.params.len() as u32);
        put(&mut d, params_at as u32);
        put(&mut d, self.static_samplers.len() as u32);
        put(&mut d, samplers_at as u32);
        put(&mut d, self.flags);
        let mut payloads: Vec<u8> = Vec::new();
        for p in &self.params {
            let kind = match &p.kind {
                ParamKind::Table(_) => 0,
                ParamKind::Constants { .. } => 1,
                ParamKind::View {
                    kind: ViewKind::Cbv,
                    ..
                } => 2,
                ParamKind::View {
                    kind: ViewKind::Srv,
                    ..
                } => 3,
                ParamKind::View {
                    kind: ViewKind::Uav,
                    ..
                } => 4,
            };
            put(&mut d, kind);
            put(&mut d, p.visibility as u32);
            put(&mut d, (payload_at + payloads.len()) as u32);
            match &p.kind {
                ParamKind::Table(ranges) => {
                    put(&mut payloads, ranges.len() as u32);
                    let ranges_at = payload_at + payloads.len() + 4;
                    put(&mut payloads, ranges_at as u32);
                    for r in ranges {
                        for v in [
                            r.kind as u32,
                            r.count,
                            r.base_register,
                            r.space,
                            r.flags,
                            r.offset,
                        ] {
                            put(&mut payloads, v);
                        }
                    }
                }
                ParamKind::Constants {
                    register,
                    space,
                    dwords,
                } => {
                    for v in [*register, *space, *dwords] {
                        put(&mut payloads, v);
                    }
                }
                ParamKind::View {
                    register,
                    space,
                    flags,
                    ..
                } => {
                    for v in [*register, *space, *flags] {
                        put(&mut payloads, v);
                    }
                }
            }
        }
        for s in &self.static_samplers {
            for v in [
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
                s.register,
                s.space,
                s.visibility as u32,
            ] {
                put(&mut d, v);
            }
        }
        debug_assert_eq!(d.len(), payload_at);
        payload_at += payloads.len();
        d.extend_from_slice(&payloads);
        debug_assert_eq!(d.len(), payload_at);

        let mut out = Vec::with_capacity(44 + d.len());
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0; 16]);
        put(&mut out, 1);
        put(&mut out, (44 + d.len()) as u32);
        put(&mut out, 1);
        put(&mut out, 36);
        out.extend_from_slice(b"RTS0");
        put(&mut out, d.len() as u32);
        out.extend_from_slice(&d);
        out
    }

    /// Reads D3D12's serialized form (versions 1.0 and 1.1; a `DXBC`
    /// container with an `RTS0` part, or the part's data alone).
    pub fn parse(blob: &[u8]) -> Result<Self, RootSignatureError> {
        use RootSignatureError::Malformed;
        let d = rts0(blob)?;
        let u = |at: usize| -> Result<u32, RootSignatureError> {
            d.get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")))
                .ok_or(Malformed("truncated"))
        };
        let version = u(0)?;
        if !matches!(version, 1 | 2) {
            return Err(RootSignatureError::Version(version));
        }
        let (count, params_at, sampler_count, samplers_at) = (
            u(4)? as usize,
            u(8)? as usize,
            u(12)? as usize,
            u(16)? as usize,
        );
        if count > 64 || sampler_count > 2048 {
            return Err(Malformed("too many parameters"));
        }
        let mut s = HostRootSignature {
            flags: u(20)?,
            ..Default::default()
        };
        for i in 0..count {
            let at = params_at + 12 * i;
            let visibility =
                Visibility::from_u32(u(at + 4)?).ok_or(Malformed("shader visibility"))?;
            let p = u(at + 8)? as usize;
            let kind = match u(at)? {
                0 => {
                    let (n, ranges_at) = (u(p)? as usize, u(p + 4)? as usize);
                    if n > 4096 {
                        return Err(Malformed("too many ranges"));
                    }
                    let size = if version == 1 { 20 } else { 24 };
                    let mut ranges = Vec::with_capacity(n);
                    for r in 0..n {
                        let at = ranges_at + size * r;
                        let kind = match u(at)? {
                            0 => RangeKind::Srv,
                            1 => RangeKind::Uav,
                            2 => RangeKind::Cbv,
                            3 => RangeKind::Sampler,
                            _ => return Err(Malformed("descriptor range type")),
                        };
                        let (flags, offset) = if version == 1 {
                            (0, u(at + 16)?)
                        } else {
                            (u(at + 16)?, u(at + 20)?)
                        };
                        ranges.push(Range {
                            kind,
                            count: u(at + 4)?,
                            base_register: u(at + 8)?,
                            space: u(at + 12)?,
                            flags,
                            offset,
                        });
                    }
                    ParamKind::Table(ranges)
                }
                1 => ParamKind::Constants {
                    register: u(p)?,
                    space: u(p + 4)?,
                    dwords: u(p + 8)?,
                },
                k @ 2..=4 => ParamKind::View {
                    kind: [ViewKind::Cbv, ViewKind::Srv, ViewKind::Uav][k as usize - 2],
                    register: u(p)?,
                    space: u(p + 4)?,
                    flags: if version == 1 { 0 } else { u(p + 8)? },
                },
                _ => return Err(Malformed("root parameter type")),
            };
            s.params.push(Param { kind, visibility });
        }
        for i in 0..sampler_count {
            let at = samplers_at + 52 * i;
            s.static_samplers.push(StaticSampler {
                filter: u(at)?,
                address: [u(at + 4)?, u(at + 8)?, u(at + 12)?],
                mip_lod_bias: f32::from_bits(u(at + 16)?),
                max_anisotropy: u(at + 20)?,
                comparison: u(at + 24)?,
                border: u(at + 28)?,
                min_lod: f32::from_bits(u(at + 32)?),
                max_lod: f32::from_bits(u(at + 36)?),
                register: u(at + 40)?,
                space: u(at + 44)?,
                visibility: Visibility::from_u32(u(at + 48)?)
                    .ok_or(Malformed("sampler visibility"))?,
            });
        }
        Ok(s)
    }
}

/// The `RTS0` data of `blob`: the part of a `DXBC` container, or `blob` itself.
fn rts0(blob: &[u8]) -> Result<&[u8], RootSignatureError> {
    use RootSignatureError::Malformed;
    if !blob.starts_with(b"DXBC") {
        return Ok(blob);
    }
    let u = |at: usize| -> Result<usize, RootSignatureError> {
        blob.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")) as usize)
            .ok_or(Malformed("truncated container"))
    };
    for i in 0..u(28)?.min(64) {
        let at = u(32 + 4 * i)?;
        if blob.get(at..at + 4) == Some(b"RTS0") {
            let size = u(at + 4)?;
            return blob
                .get(at + 8..at + 8 + size)
                .ok_or(Malformed("truncated RTS0 part"));
        }
    }
    Err(Malformed("no RTS0 part"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> HostRootSignature {
        HostRootSignature {
            params: vec![
                Param {
                    kind: ParamKind::Constants {
                        register: 0,
                        space: 0,
                        dwords: 12,
                    },
                    visibility: Visibility::Vertex,
                },
                Param {
                    kind: ParamKind::View {
                        kind: ViewKind::Cbv,
                        register: 3,
                        space: 1,
                        flags: 2,
                    },
                    visibility: Visibility::Vertex,
                },
                Param {
                    kind: ParamKind::Table(vec![Range {
                        kind: RangeKind::Srv,
                        count: 1,
                        base_register: 7,
                        space: 1,
                        flags: 3,
                        offset: 0,
                    }]),
                    visibility: Visibility::Pixel,
                },
                Param {
                    kind: ParamKind::View {
                        kind: ViewKind::Uav,
                        register: 253,
                        space: 1,
                        flags: 2,
                    },
                    visibility: Visibility::Pixel,
                },
            ],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 3, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 1,
                comparison: 4,
                border: 0,
                min_lod: 0.0,
                max_lod: 15.0,
                register: 0,
                space: 0,
                visibility: Visibility::Pixel,
            }],
            flags: 0xc01,
        }
    }

    #[test]
    fn serialized_signatures_read_back() {
        let s = sample();
        let blob = s.serialize();
        assert_eq!(&blob[..4], b"DXBC");
        assert_eq!(
            u32::from_le_bytes(blob[24..28].try_into().unwrap()) as usize,
            blob.len()
        );
        assert_eq!(HostRootSignature::parse(&blob), Ok(s.clone()));
        // The bare part reads the same.
        assert_eq!(HostRootSignature::parse(&blob[44..]), Ok(s));
    }

    #[test]
    fn roles_name_what_parameters_are_for() {
        assert_eq!(
            sample().roles(),
            [
                Some(Role::UserData { dwords: 12 }),
                Some(Role::RootView {
                    kind: ViewKind::Cbv,
                    slot: 3
                }),
                Some(Role::RootView {
                    kind: ViewKind::Srv,
                    slot: 7
                }),
                Some(Role::RootView {
                    kind: ViewKind::Uav,
                    slot: 253
                }),
            ]
        );
    }

    #[test]
    fn nonsense_is_refused() {
        assert!(HostRootSignature::parse(&[]).is_err());
        assert_eq!(
            HostRootSignature::parse(&[9, 0, 0, 0, 0, 0, 0, 0]),
            Err(RootSignatureError::Version(9))
        );
        let mut blob = sample().serialize();
        blob.truncate(blob.len() - 5);
        assert!(HostRootSignature::parse(&blob).is_err());
        assert!(HostRootSignature::parse(b"DXBC").is_err());
    }

    /// The layout of a stage: user data, CBVs, SRVs, UAVs; our own slots stay
    /// root descriptors when the title's become tables.
    #[test]
    fn a_stage_is_laid_out_as_on_windows() {
        let host = HostShader {
            stage: victory_shader::HwStage::Ps,
            dxil: Vec::new(),
            user_data: vec![victory_shader::emit::UserData {
                index: 5,
                slot: 2,
                root: victory_shader::RootType::Table,
                dword: 0,
            }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![4],
            root_srvs: vec![6, SLOT_STRIDES],
            root_uavs: vec![9],
            root_indexed_views: Vec::new(),
        };
        let s = HostRootSignature::for_shader(&host, Stage::Pixel, RootViews::Descriptors);
        assert_eq!(s.flags, 0xc01);
        assert_eq!(
            s.roles(),
            [
                Some(Role::UserData { dwords: 8 }),
                Some(Role::RootView {
                    kind: ViewKind::Cbv,
                    slot: 4
                }),
                Some(Role::RootView {
                    kind: ViewKind::Srv,
                    slot: 6
                }),
                Some(Role::RootView {
                    kind: ViewKind::Srv,
                    slot: 255
                }),
                Some(Role::RootView {
                    kind: ViewKind::Uav,
                    slot: 9
                }),
            ]
        );
        assert!(s.params.iter().all(|p| p.visibility == Visibility::All));
        let t = HostRootSignature::for_pipeline(&[(&host, Stage::Pixel)], RootViews::Tables);
        assert_eq!(t.roles(), s.roles());
        assert!(matches!(t.params[2].kind, ParamKind::Table(_)));
        assert!(matches!(t.params[3].kind, ParamKind::View { .. }));
        assert!(matches!(t.params[4].kind, ParamKind::Table(_)));
        assert!(t.params.iter().all(|p| p.visibility == Visibility::Pixel));
        let c = HostRootSignature::for_shader(&host, Stage::Compute, RootViews::Descriptors);
        assert_eq!(c.flags, 0xc00);
    }
}
