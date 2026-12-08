//! Apple's Metal Shader Converter (`libmetalirconverter.dylib`), loaded at
//! run time from `XH_METALIRCONVERTER` (default: the copy inside the user's
//! CrossOver install; it is used in place, never copied).
//!
//! The function and structure definitions are `saxaboom`'s, generated from
//! Apple's `metal_irconverter.h` 2.1. The dylib used here is newer
//! (D3DMetal 3.0, source version 32.47: every function of the 2.1 header and
//! 28 more), so this layer goes through the raw bindings instead of
//! `saxaboom`'s safe wrappers, which panic on error codes they do not know,
//! and it never lets the library hand a value into a Rust `enum`: stages and
//! error codes are read as integers. What was checked against this dylib's
//! code (disassembly of the entry points) rather than assumed:
//!
//! * `IRResourceLocation` is 32 bytes (type, space, slot, top-level offset,
//!   size, name) as in the bindings;
//! * `IRVersionedCSInfo`, `VSInfo`, `FSInfo` and `MSInfo` are written at the
//!   offsets of the 2.1 structures;
//! * `IRErrorGetCode` is a plain 32-bit load, the payload a virtual call that
//!   returns text for the errors seen here.

use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use saxaboom::ffi;

use crate::rootsig::{HostRootSignature, ParamKind, ViewKind};

/// Where the converter is looked for when `XH_METALIRCONVERTER` is unset.
/// (The library inside CrossOver's D3DMetal framework: x86-64 only. A native arm64 host
/// loads Apple's own universal build, installed by the Metal Shader Converter package.)
#[cfg(target_arch = "x86_64")]
pub const DEFAULT_DYLIB: &str = "/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/lib64/apple_gptk/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib";
#[cfg(not(target_arch = "x86_64"))]
pub const DEFAULT_DYLIB: &str = "/usr/local/lib/libmetalirconverter.dylib";
/// Another build of the converter whose cached conversions are good enough to draw with
/// when this process's own converter has not converted a shader yet: the cache is keyed by
/// the converter's file, and the x86-64 host has filled it through the other library.
#[cfg(not(target_arch = "x86_64"))]
pub const OTHER_DYLIB: Option<&str> = Some(
    "/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/lib64/apple_gptk/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
);
#[cfg(target_arch = "x86_64")]
pub const OTHER_DYLIB: Option<&str> = Some("/usr/local/lib/libmetalirconverter.dylib");

/// `IRShaderStage` values (the same in the 2.1 header and this dylib).
pub mod ir_stage {
    pub const VERTEX: u32 = 1;
    pub const FRAGMENT: u32 = 2;
    pub const MESH: u32 = 5;
    pub const AMPLIFICATION: u32 = 6;
    pub const COMPUTE: u32 = 8;
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum LoadError {
    #[error(
        "Metal Shader Converter not found at {path}: set XH_METALIRCONVERTER to the path of libmetalirconverter.dylib (it ships inside Apple's Game Porting Toolkit and CrossOver's D3DMetal.framework, and with Apple's Metal Shader Converter package)"
    )]
    Missing { path: PathBuf },
    #[error("Metal Shader Converter at {path} does not load: {reason}")]
    Load { path: PathBuf, reason: String },
}

/// A failure the converter reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertError {
    /// Which call failed: `root signature`, `compile`, `metallib`, `reflection`.
    pub step: &'static str,
    /// `IRErrorCode` as the library returned it (0 when it gave no error object).
    pub code: u32,
    /// The error object's payload text (empty when there is none).
    pub payload: String,
}

impl ConvertError {
    /// The 2.1 header's name for [`code`](Self::code).
    pub fn code_name(&self) -> &'static str {
        error_name(self.code)
    }
}

impl std::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: IRErrorCode {} ({})",
            self.step,
            self.code,
            self.code_name()
        )?;
        if !self.payload.is_empty() {
            write!(f, ": {}", self.payload)?;
        }
        Ok(())
    }
}

impl std::error::Error for ConvertError {}

/// `IRErrorCode` by the 2.1 header's names.
pub fn error_name(code: u32) -> &'static str {
    match code {
        0 => "NoError",
        1 => "ShaderRequiresRootSignature",
        2 => "UnrecognizedRootSignatureDescriptor",
        3 => "UnrecognizedParameterTypeInRootSignature",
        4 => "ResourceNotReferencedByRootSignature",
        5 => "ShaderIncompatibleWithDualSourceBlending",
        6 => "UnsupportedWaveSize",
        7 => "UnsupportedInstruction",
        8 => "CompilationError",
        9 => "FailedToSynthesizeStageInFunction",
        10 => "FailedToSynthesizeStreamOutFunction",
        11 => "FailedToSynthesizeIndirectIntersectionFunction",
        12 => "UnableToVerifyModule",
        13 => "UnableToLinkModule",
        14 => "UnrecognizedDXILHeader",
        15 => "InvalidRaytracingAttribute",
        16 => "NullHullShaderInputOutputMismatch",
        17 => "InvalidRaytracingUserAttributeSize",
        18 => "IncorrectHitgroupType",
        19 => "Unknown",
        _ => "(not in the 2.1 header)",
    }
}

/// What the converter is told besides the shader and its root signature.
/// Part of the cache key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ConvertOptions {
    /// `IRCompilerSetMinimumDeploymentTarget(macOS, ...)`; empty: the
    /// converter's default (this dylib's `IRCompilerCreate` sets macOS 15.0.0).
    pub min_macos: String,
    /// `IRCompilerSetMinimumGPUFamily` (`IRGPUFamily`: 1006.. Apple6.., 5001
    /// Metal3); `None`: the converter's default (this dylib's: 1006, Apple6).
    pub gpu_family: Option<u32>,
    /// `IRCompatibilityFlags`; 0: none.
    pub compatibility_flags: u32,
    /// `IRCompilerValidationFlags`; 0: not set, which leaves the converter's
    /// default (this dylib's `IRCompilerCreate` sets every flag).
    pub validation_flags: i32,
    /// `IRCompilerSetIntRTMask`: bit per render target of an integer format
    /// (a property of the pipeline, so `None` unless the caller knows it).
    pub int_rt_mask: Option<u8>,
    /// `IRCompilerSetDualSourceBlendingConfiguration(ForceEnabled)`: a pixel
    /// shader whose second colour output is the second source of its first
    /// target's blend (`color(0), index(1)`), for pipelines that blend with
    /// SRC1 factors. False: the converter's default.
    pub dual_source: bool,
}

/// `IRResourceLocation`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceLocation {
    /// `IRResourceType`: 0 table, 1 constant, 2 CBV, 3 SRV, 4 UAV, 5 sampler.
    pub kind: u32,
    pub space: u32,
    pub slot: u32,
    /// Byte offset in the top-level argument buffer.
    pub top_level_offset: u32,
    pub size_bytes: u64,
    pub name: String,
}

/// What one conversion produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compiled {
    pub metallib: Vec<u8>,
    /// `IRShaderStage` of the output object.
    pub stage: u32,
    pub entry_point: String,
    /// `IRShaderReflectionCopyJSONString`, verbatim.
    pub reflection_json: String,
    pub needs_function_constants: bool,
    /// The top-level resources the shader uses.
    pub resources: Vec<ResourceLocation>,
    /// The top-level layout the root signature defines.
    pub root_resources: Vec<ResourceLocation>,
}

pub struct Converter {
    f: ffi::metal_irconverter,
    path: PathBuf,
}

/// The path the converter is loaded from.
pub fn dylib_path() -> PathBuf {
    std::env::var_os("XH_METALIRCONVERTER")
        .filter(|p| !p.is_empty())
        .map_or_else(|| PathBuf::from(DEFAULT_DYLIB), PathBuf::from)
}

impl Converter {
    /// The process's converter, loaded on first use.
    pub fn get() -> Result<&'static Converter, LoadError> {
        static CONVERTER: OnceLock<Result<Converter, LoadError>> = OnceLock::new();
        CONVERTER
            .get_or_init(|| Converter::load(&dylib_path()))
            .as_ref()
            .map_err(Clone::clone)
    }

    pub fn load(path: &Path) -> Result<Converter, LoadError> {
        if !path.is_file() {
            return Err(LoadError::Missing {
                path: path.to_owned(),
            });
        }
        // SAFETY: loading Apple's library runs its initialisers; the functions
        // are then looked up by the names of its public header.
        let f = unsafe { ffi::metal_irconverter::new(path) }.map_err(|e| LoadError::Load {
            path: path.to_owned(),
            reason: e.to_string(),
        })?;
        Ok(Converter {
            f,
            path: path.to_owned(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// DXIL (a `DXBC` container with a `DXIL` part) to a Metal library, under `root`.
    pub fn compile(
        &self,
        dxil: &[u8],
        root: &HostRootSignature,
        options: &ConvertOptions,
    ) -> Result<Compiled, ConvertError> {
        let f = &self.f;
        // SAFETY: every pointer handed over is alive for the call that takes
        // it; objects the library returns are destroyed by the guards below.
        unsafe {
            // The root signature, from a description laid out as the header's
            // (D3D12's) structures.
            let mut ranges: Vec<Vec<ffi::IRDescriptorRange1>> = root
                .params
                .iter()
                .map(|p| match &p.kind {
                    ParamKind::Table(ranges) => ranges
                        .iter()
                        .map(|r| ffi::IRDescriptorRange1 {
                            RangeType: std::mem::transmute::<u32, ffi::IRDescriptorRangeType>(
                                r.kind as u32,
                            ),
                            NumDescriptors: r.count,
                            BaseShaderRegister: r.base_register,
                            RegisterSpace: r.space,
                            Flags: ffi::IRDescriptorRangeFlags(r.flags),
                            OffsetInDescriptorsFromTableStart: r.offset,
                        })
                        .collect(),
                    _ => Vec::new(),
                })
                .collect();
            let mut params: Vec<ffi::IRRootParameter1> = root
                .params
                .iter()
                .zip(&mut ranges)
                .map(|(p, ranges)| {
                    let (kind, u) = match &p.kind {
                        ParamKind::Table(_) => (
                            ffi::IRRootParameterType::DescriptorTable,
                            ffi::IRRootParameter1_u {
                                DescriptorTable: ffi::IRRootDescriptorTable1 {
                                    NumDescriptorRanges: ranges.len() as u32,
                                    pDescriptorRanges: ranges.as_mut_ptr(),
                                },
                            },
                        ),
                        ParamKind::Constants {
                            register,
                            space,
                            dwords,
                        } => (
                            ffi::IRRootParameterType::_32BitConstants,
                            ffi::IRRootParameter1_u {
                                Constants: ffi::IRRootConstants {
                                    ShaderRegister: *register,
                                    RegisterSpace: *space,
                                    Num32BitValues: *dwords,
                                },
                            },
                        ),
                        ParamKind::View {
                            kind,
                            register,
                            space,
                            flags,
                        } => (
                            match kind {
                                ViewKind::Cbv => ffi::IRRootParameterType::CBV,
                                ViewKind::Srv => ffi::IRRootParameterType::SRV,
                                ViewKind::Uav => ffi::IRRootParameterType::UAV,
                            },
                            ffi::IRRootParameter1_u {
                                Descriptor: ffi::IRRootDescriptor1 {
                                    ShaderRegister: *register,
                                    RegisterSpace: *space,
                                    Flags: ffi::IRRootDescriptorFlags(*flags),
                                },
                            },
                        ),
                    };
                    ffi::IRRootParameter1 {
                        ParameterType: kind,
                        u_1: u,
                        ShaderVisibility: std::mem::transmute::<u32, ffi::IRShaderVisibility>(
                            p.visibility as u32,
                        ),
                    }
                })
                .collect();
            // (the enumerations of a static sampler are D3D12's values; the
            // structure is plain 32-bit fields, written as such)
            let mut samplers: Vec<[u32; 13]> = root
                .static_samplers
                .iter()
                .map(|s| {
                    [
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
                    ]
                })
                .collect();
            const _: () = assert!(size_of::<ffi::IRStaticSamplerDescriptor>() == 52);
            let desc = ffi::IRVersionedRootSignatureDescriptor {
                version: ffi::IRRootSignatureVersion::_1_1,
                u_1: ffi::IRVersionedRootSignatureDescriptor_u {
                    desc_1_1: ffi::IRRootSignatureDescriptor1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_mut_ptr(),
                        NumStaticSamplers: samplers.len() as u32,
                        pStaticSamplers: samplers.as_mut_ptr().cast(),
                        Flags: ffi::IRRootSignatureFlags(root.flags),
                    },
                },
            };
            let mut error = std::ptr::null_mut();
            let signature = (f.IRRootSignatureCreateFromDescriptor)(&desc, &mut error);
            let signature = Guard(signature, f.IRRootSignatureDestroy);
            if !error.is_null() || signature.0.is_null() {
                return Err(self.error("root signature", error));
            }

            let compiler = Guard((f.IRCompilerCreate)(), f.IRCompilerDestroy);
            if compiler.0.is_null() {
                return Err(ConvertError {
                    step: "compile",
                    code: 0,
                    payload: "IRCompilerCreate returned null".into(),
                });
            }
            (f.IRCompilerSetGlobalRootSignature)(compiler.0, signature.0);
            if !options.min_macos.is_empty()
                && let Ok(version) = CString::new(options.min_macos.as_str())
            {
                (f.IRCompilerSetMinimumDeploymentTarget)(
                    compiler.0,
                    ffi::IROperatingSystem::macOS,
                    version.as_ptr(),
                );
            }
            if let Some(family) = options.gpu_family {
                let set: unsafe extern "C" fn(*mut ffi::IRCompiler, u32) =
                    std::mem::transmute(f.IRCompilerSetMinimumGPUFamily);
                set(compiler.0, family);
            }
            // (Without this crate's own bit, which Apple's converter does not know.)
            if options.compatibility_flags
                & !(crate::COMPAT_DIRECT_BIND | crate::COMPAT_DIRECT_STRIDES)
                != 0
            {
                (f.IRCompilerSetCompatibilityFlags)(
                    compiler.0,
                    ffi::IRCompatibilityFlags(
                        options.compatibility_flags
                            & !(crate::COMPAT_DIRECT_BIND | crate::COMPAT_DIRECT_STRIDES),
                    ),
                );
            }
            if options.validation_flags != 0 {
                (f.IRCompilerSetValidationFlags)(
                    compiler.0,
                    ffi::IRCompilerValidationFlags(options.validation_flags),
                );
            }
            if let Some(mask) = options.int_rt_mask {
                (f.IRCompilerSetIntRTMask)(compiler.0, mask);
            }
            if options.dual_source {
                (f.IRCompilerSetDualSourceBlendingConfiguration)(
                    compiler.0,
                    ffi::IRDualSourceBlendingConfiguration::ForceEnabled,
                );
            }

            let input = Guard(
                (f.IRObjectCreateFromDXIL)(
                    dxil.as_ptr(),
                    dxil.len(),
                    ffi::IRBytecodeOwnership::Copy,
                ),
                f.IRObjectDestroy,
            );
            if input.0.is_null() {
                return Err(ConvertError {
                    step: "compile",
                    code: 0,
                    payload: "IRObjectCreateFromDXIL returned null".into(),
                });
            }
            let mut error = std::ptr::null_mut();
            let output = (f.IRCompilerAllocCompileAndLink)(
                compiler.0,
                c"main".as_ptr(),
                input.0,
                &mut error,
            );
            let output = Guard(output, f.IRObjectDestroy);
            if !error.is_null() || output.0.is_null() {
                return Err(self.error("compile", error));
            }

            // The stage as an integer: a newer library may know stages the
            // bindings' enumeration does not.
            let stage_of: unsafe extern "C" fn(*const ffi::IRObject) -> u32 =
                std::mem::transmute(f.IRObjectGetMetalIRShaderStage);
            let stage = stage_of(output.0);
            let binary_of: unsafe extern "C" fn(
                *const ffi::IRObject,
                u32,
                *mut ffi::IRMetalLibBinary,
            ) -> bool = std::mem::transmute(f.IRObjectGetMetalLibBinary);
            let lib = Guard((f.IRMetalLibBinaryCreate)(), f.IRMetalLibBinaryDestroy);
            if lib.0.is_null() || !binary_of(output.0, stage, lib.0) {
                return Err(ConvertError {
                    step: "metallib",
                    code: 0,
                    payload: format!("IRObjectGetMetalLibBinary failed for stage {stage}"),
                });
            }
            let size = (f.IRMetalLibGetBytecodeSize)(lib.0);
            let mut metallib = vec![0u8; size];
            let written = (f.IRMetalLibGetBytecode)(lib.0, metallib.as_mut_ptr());
            if written != size {
                return Err(ConvertError {
                    step: "metallib",
                    code: 0,
                    payload: format!("IRMetalLibGetBytecode wrote {written} of {size} bytes"),
                });
            }

            let reflection_of: unsafe extern "C" fn(
                *const ffi::IRObject,
                u32,
                *mut ffi::IRShaderReflection,
            ) -> bool = std::mem::transmute(f.IRObjectGetReflection);
            let reflection = Guard((f.IRShaderReflectionCreate)(), f.IRShaderReflectionDestroy);
            if reflection.0.is_null() || !reflection_of(output.0, stage, reflection.0) {
                return Err(ConvertError {
                    step: "reflection",
                    code: 0,
                    payload: format!("IRObjectGetReflection failed for stage {stage}"),
                });
            }
            let entry_point = text((f.IRShaderReflectionGetEntryPointFunctionName)(
                reflection.0,
            ));
            let json = (f.IRShaderReflectionCopyJSONString)(reflection.0);
            let reflection_json = text(json);
            if !json.is_null() {
                (f.IRShaderReflectionReleaseString)(json);
            }
            let needs_function_constants =
                (f.IRShaderReflectionNeedsFunctionConstants)(reflection.0);
            let resources = locations(
                (f.IRShaderReflectionGetResourceCount)(reflection.0),
                |out| (f.IRShaderReflectionGetResourceLocations)(reflection.0, out),
            );
            let root_resources =
                locations((f.IRRootSignatureGetResourceCount)(signature.0), |out| {
                    (f.IRRootSignatureGetResourceLocations)(signature.0, out)
                });
            Ok(Compiled {
                metallib,
                stage,
                entry_point,
                reflection_json,
                needs_function_constants,
                resources,
                root_resources,
            })
        }
    }

    /// Takes over (and destroys) an error object.
    unsafe fn error(&self, step: &'static str, error: *mut ffi::IRError) -> ConvertError {
        if error.is_null() {
            return ConvertError {
                step,
                code: 0,
                payload: "the call returned null without an error object".into(),
            };
        }
        // SAFETY: a live error object of the library's.
        unsafe {
            let code = (self.f.IRErrorGetCode)(error);
            let payload = text((self.f.IRErrorGetPayload)(error).cast());
            (self.f.IRErrorDestroy)(error);
            ConvertError {
                step,
                code,
                payload,
            }
        }
    }
}

/// A library object and its destructor.
struct Guard<T>(*mut T, unsafe extern "C" fn(*mut T));

impl<T> Drop for Guard<T> {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the object was made by the library and is destroyed once.
            unsafe { (self.1)(self.0) }
        }
    }
}

/// A C string of the library's (empty for null), invalid UTF-8 replaced.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: the library hands out NUL-terminated text.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

unsafe fn locations(
    count: usize,
    fill: impl FnOnce(*mut ffi::IRResourceLocation),
) -> Vec<ResourceLocation> {
    // Raw 32-byte records: the type is read as an integer, not as the
    // bindings' enumeration.
    const _: () = assert!(size_of::<ffi::IRResourceLocation>() == 32);
    let mut raw = vec![[0u64; 4]; count];
    fill(raw.as_mut_ptr().cast());
    raw.iter()
        .map(|r| ResourceLocation {
            kind: r[0] as u32,
            space: (r[0] >> 32) as u32,
            slot: r[1] as u32,
            top_level_offset: (r[1] >> 32) as u32,
            size_bytes: r[2],
            // SAFETY: the name points into the reflection or signature, alive here.
            name: unsafe { text(r[3] as usize as *const c_char) },
        })
        .collect()
}
