//! `MTLLibrary`, `MTLFunction` and pipeline state objects from translated
//! shaders: what the validation harness builds, and the pipeline-creation
//! half a renderer needs.
//!
//! The graphics state is given in D3D12's terms and numbers
//! ([`GraphicsState`]; the capture's sidecars hold them), and mapped here:
//!
//! * render target and depth formats by [`pixel_format`] (the 24-bit depth
//!   formats, which Apple GPUs lack, as `Depth32Float_Stencil8`);
//! * vertex input: the converter turns each vertex input of the DXIL into a
//!   `[[stage_in]]` attribute at
//!   [`STAGE_IN_ATTRIBUTE_START`](crate::runtime::STAGE_IN_ATTRIBUTE_START)
//!   plus its reflection index; the `MTLVertexDescriptor` gives that
//!   attribute the format, offset and slot of the input layout element with
//!   the same semantic, reading buffer index
//!   [`VERTEX_BUFFER_BIND_POINT`](crate::runtime::VERTEX_BUFFER_BIND_POINT)
//!   plus the slot. D3D12 names a vertex buffer's stride when it is bound,
//!   not in the pipeline, so the layouts use `MTLBufferLayoutStrideDynamic`
//!   (`setVertexBuffer:offset:attributeStride:atIndex:` at draw time);
//! * blend factors, operations and write masks by value; a target of an
//!   integer format does not blend (as on D3D12).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLColorWriteMask, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLFunction, MTLLibrary,
    MTLMeshRenderPipelineDescriptor, MTLPipelineOption, MTLPixelFormat, MTLPrimitiveTopologyClass,
    MTLRenderPipelineColorAttachmentDescriptorArray, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLVertexDescriptor, MTLVertexFormat, MTLVertexStepFunction,
};

use crate::reflection::StageInfo;
use crate::{MetalShader, runtime};

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type RenderPipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
pub type ComputePipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// `MTLBufferLayoutStrideDynamic` (`NSUIntegerMax`).
pub const STRIDE_DYNAMIC: usize = usize::MAX;

/// The console's rectangle-list topology type (three vertices a rectangle).
pub const TOPOLOGY_RECTANGLES: u32 = 19;

pub fn system_default_device() -> Option<Device> {
    MTLCreateSystemDefaultDevice()
}

fn text(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

/// A shader's library and its one function.
pub struct Function {
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub function: Retained<ProtocolObject<dyn MTLFunction>>,
}

impl Function {
    /// `newLibraryWithData` on the metallib, then its entry point.
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        shader: &MetalShader,
    ) -> Result<Function, String> {
        if shader.reflection.needs_function_constants {
            return Err(format!(
                "the shader needs function constants ({:?}), which nothing here supplies",
                shader.reflection.function_constants
            ));
        }
        let library = if crate::msl::is_metallib(&shader.metallib) {
            let data = dispatch2::DispatchData::from_bytes(&shader.metallib);
            device
                .newLibraryWithData_error(&data)
                .map_err(|e| format!("newLibraryWithData: {}", text(&e)))?
        } else {
            // The direct chain without the `metal` compiler: the source itself.
            Self::library_from_source(device, &String::from_utf8_lossy(&shader.metallib))?
        };
        let function = library
            .newFunctionWithName(&NSString::from_str(&shader.entry_point))
            .ok_or_else(|| format!("the library has no function named {:?}", shader.entry_point))?;
        Ok(Function { library, function })
    }
}

impl Function {
    /// A library of Metal Shading Language source, compiled as the direct chain's sources
    /// are ([`crate::msl`]: its language version, safe math).
    pub fn library_from_source(
        device: &ProtocolObject<dyn MTLDevice>,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
        let options = objc2_metal::MTLCompileOptions::new();
        options.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version3_1);
        options.setMathMode(objc2_metal::MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(objc2_metal::MTLMathFloatingPointFunctions::Fast);
        device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|e| format!("newLibraryWithSource: {}", text(&e)))
    }
}

/// `D3D12_INPUT_ELEMENT_DESC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElement {
    pub semantic: String,
    pub index: u32,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub slot: u32,
    /// Byte offset (`u32::MAX`: appended after the previous element of the slot).
    pub offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

/// `D3D12_RENDER_TARGET_BLEND_DESC` (D3D12's values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendTarget {
    pub enable: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
    pub write_mask: u8,
}

/// The part of a D3D12 graphics pipeline description a Metal render pipeline
/// state holds (rasterizer and depth-stencil state are set at draw time on
/// Metal: cull mode, depth bias, `MTLDepthStencilState`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GraphicsState {
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE` (1 points, 2 lines, 3 triangles; the
    /// console's 19 rectangles and 32 quads are drawn as triangles).
    pub topology_type: u32,
    /// `DXGI_FORMAT` of each render target.
    pub rt_formats: Vec<u32>,
    /// `DXGI_FORMAT` of the depth-stencil target (0: none).
    pub depth_format: u32,
    pub sample_count: u32,
    pub alpha_to_coverage: bool,
    /// Each target blends by its own entry (else all by the first).
    pub independent_blend: bool,
    pub blend: Vec<BlendTarget>,
    pub inputs: Vec<InputElement>,
}

/// The Metal pixel format of a DXGI format, for render targets and
/// depth-stencil targets (`None`: no mapping here).
pub fn pixel_format(dxgi: u32) -> Option<MTLPixelFormat> {
    use MTLPixelFormat as F;
    Some(match dxgi {
        2 => F::RGBA32Float,
        3 => F::RGBA32Uint,
        4 => F::RGBA32Sint,
        10 => F::RGBA16Float,
        11 => F::RGBA16Unorm,
        12 => F::RGBA16Uint,
        13 => F::RGBA16Snorm,
        14 => F::RGBA16Sint,
        16 => F::RG32Float,
        17 => F::RG32Uint,
        18 => F::RG32Sint,
        24 => F::RGB10A2Unorm,
        25 => F::RGB10A2Uint,
        26 => F::RG11B10Float,
        28 => F::RGBA8Unorm,
        29 => F::RGBA8Unorm_sRGB,
        30 => F::RGBA8Uint,
        31 => F::RGBA8Snorm,
        32 => F::RGBA8Sint,
        34 => F::RG16Float,
        35 => F::RG16Unorm,
        36 => F::RG16Uint,
        37 => F::RG16Snorm,
        38 => F::RG16Sint,
        41 => F::R32Float,
        42 => F::R32Uint,
        43 => F::R32Sint,
        49 => F::RG8Unorm,
        50 => F::RG8Uint,
        51 => F::RG8Snorm,
        52 => F::RG8Sint,
        54 => F::R16Float,
        56 => F::R16Unorm,
        57 => F::R16Uint,
        58 => F::R16Snorm,
        59 => F::R16Sint,
        61 => F::R8Unorm,
        62 => F::R8Uint,
        63 => F::R8Snorm,
        64 => F::R8Sint,
        65 => F::A8Unorm,
        67 => F::RGB9E5Float,
        85 => F::B5G6R5Unorm,
        86 => F::BGR5A1Unorm,
        87 | 88 => F::BGRA8Unorm,
        91 | 93 => F::BGRA8Unorm_sRGB,
        115 => F::ABGR4Unorm,
        // Depth: D32_FLOAT_S8X24, D32_FLOAT, D24_UNORM_S8 (not on Apple GPUs), D16.
        20 | 45 => F::Depth32Float_Stencil8,
        40 => F::Depth32Float,
        55 => F::Depth16Unorm,
        _ => return None,
    })
}

/// Whether a DXGI depth-stencil format has stencil.
pub fn has_stencil(dxgi: u32) -> bool {
    matches!(dxgi, 20 | 45)
}

pub fn integer_format(dxgi: u32) -> bool {
    matches!(
        dxgi,
        3 | 4 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64
    )
}

/// The Metal vertex format of an input element's DXGI format and its size in bytes.
pub fn vertex_format(dxgi: u32) -> Option<(MTLVertexFormat, u32)> {
    use MTLVertexFormat as F;
    Some(match dxgi {
        2 => (F::Float4, 16),
        3 => (F::UInt4, 16),
        4 => (F::Int4, 16),
        6 => (F::Float3, 12),
        7 => (F::UInt3, 12),
        8 => (F::Int3, 12),
        10 => (F::Half4, 8),
        11 => (F::UShort4Normalized, 8),
        12 => (F::UShort4, 8),
        13 => (F::Short4Normalized, 8),
        14 => (F::Short4, 8),
        16 => (F::Float2, 8),
        17 => (F::UInt2, 8),
        18 => (F::Int2, 8),
        24 => (F::UInt1010102Normalized, 4),
        28 => (F::UChar4Normalized, 4),
        30 => (F::UChar4, 4),
        31 => (F::Char4Normalized, 4),
        32 => (F::Char4, 4),
        34 => (F::Half2, 4),
        35 => (F::UShort2Normalized, 4),
        36 => (F::UShort2, 4),
        37 => (F::Short2Normalized, 4),
        38 => (F::Short2, 4),
        41 => (F::Float, 4),
        42 => (F::UInt, 4),
        43 => (F::Int, 4),
        49 => (F::UChar2Normalized, 2),
        50 => (F::UChar2, 2),
        51 => (F::Char2Normalized, 2),
        52 => (F::Char2, 2),
        54 => (F::Half, 2),
        56 => (F::UShortNormalized, 2),
        57 => (F::UShort, 2),
        58 => (F::ShortNormalized, 2),
        59 => (F::Short, 2),
        61 => (F::UCharNormalized, 1),
        62 => (F::UChar, 1),
        63 => (F::CharNormalized, 1),
        64 => (F::Char, 1),
        87 => (F::UChar4Normalized_BGRA, 4),
        _ => return None,
    })
}

pub fn blend_factor(d3d: u32) -> Option<MTLBlendFactor> {
    use MTLBlendFactor as B;
    Some(match d3d {
        1 => B::Zero,
        2 => B::One,
        3 => B::SourceColor,
        4 => B::OneMinusSourceColor,
        5 => B::SourceAlpha,
        6 => B::OneMinusSourceAlpha,
        7 => B::DestinationAlpha,
        8 => B::OneMinusDestinationAlpha,
        9 => B::DestinationColor,
        10 => B::OneMinusDestinationColor,
        11 => B::SourceAlphaSaturated,
        14 => B::BlendColor,
        15 => B::OneMinusBlendColor,
        16 => B::Source1Color,
        17 => B::OneMinusSource1Color,
        18 => B::Source1Alpha,
        19 => B::OneMinusSource1Alpha,
        20 => B::BlendAlpha,
        21 => B::OneMinusBlendAlpha,
        _ => return None,
    })
}

pub fn blend_operation(d3d: u32) -> Option<MTLBlendOperation> {
    use MTLBlendOperation as O;
    Some(match d3d {
        1 => O::Add,
        2 => O::Subtract,
        3 => O::ReverseSubtract,
        4 => O::Min,
        5 => O::Max,
        _ => return None,
    })
}

/// D3D12's write mask (red 1, green 2, blue 4, alpha 8) as Metal's.
pub fn write_mask(d3d: u8) -> MTLColorWriteMask {
    let mut m = MTLColorWriteMask::empty();
    for (bit, colour) in [
        (1, MTLColorWriteMask::Red),
        (2, MTLColorWriteMask::Green),
        (4, MTLColorWriteMask::Blue),
        (8, MTLColorWriteMask::Alpha),
    ] {
        if d3d & bit != 0 {
            m |= colour;
        }
    }
    m
}

fn colour_attachments(
    attachments: &MTLRenderPipelineColorAttachmentDescriptorArray,
    state: &GraphicsState,
) -> Result<(), String> {
    for (i, &format) in state.rt_formats.iter().enumerate() {
        if format == 0 {
            continue;
        }
        let pixel = pixel_format(format)
            .ok_or_else(|| format!("render target format {format} has no Metal format here"))?;
        // SAFETY: at most eight targets, each index below Metal's limit.
        let a = unsafe { attachments.objectAtIndexedSubscript(i) };
        a.setPixelFormat(pixel);
        let Some(b) = state.blend.get(if state.independent_blend { i } else { 0 }) else {
            continue;
        };
        a.setWriteMask(write_mask(b.write_mask));
        if b.enable && !integer_format(format) {
            let factor =
                |f| blend_factor(f).ok_or_else(|| format!("blend factor {f} has no Metal factor"));
            let operation = |o| {
                blend_operation(o)
                    .ok_or_else(|| format!("blend operation {o} has no Metal operation"))
            };
            a.setBlendingEnabled(true);
            a.setSourceRGBBlendFactor(factor(b.src)?);
            a.setDestinationRGBBlendFactor(factor(b.dst)?);
            a.setRgbBlendOperation(operation(b.op)?);
            a.setSourceAlphaBlendFactor(factor(b.src_alpha)?);
            a.setDestinationAlphaBlendFactor(factor(b.dst_alpha)?);
            a.setAlphaBlendOperation(operation(b.op_alpha)?);
        }
    }
    Ok(())
}

/// The depth and stencil attachment formats of a DXGI depth-stencil format.
fn depth_formats(dxgi: u32) -> Result<(MTLPixelFormat, MTLPixelFormat), String> {
    if dxgi == 0 {
        return Ok((MTLPixelFormat::Invalid, MTLPixelFormat::Invalid));
    }
    let depth = pixel_format(dxgi)
        .ok_or_else(|| format!("depth format {dxgi} has no Metal format here"))?;
    Ok((
        depth,
        if has_stencil(dxgi) {
            depth
        } else {
            MTLPixelFormat::Invalid
        },
    ))
}

/// The vertex descriptor of a translated vertex shader under an input layout.
pub fn vertex_descriptor(
    vertex: &MetalShader,
    inputs: &[InputElement],
) -> Result<Retained<MTLVertexDescriptor>, String> {
    let StageInfo::Vertex(info) = &vertex.reflection.stage else {
        return Err(format!(
            "not a vertex shader's reflection: {}",
            vertex.reflection.shader_type
        ));
    };
    let descriptor = MTLVertexDescriptor::vertexDescriptor();
    // Appended elements start where D3D12 places them: at the next multiple
    // of min(4, size) after the slot's previous element.
    let mut next = [0u32; 32];
    let placed: Vec<(&InputElement, u32)> = inputs
        .iter()
        .map(|e| {
            let slot = e.slot.min(31) as usize;
            let size = vertex_format(e.format).map_or(0, |(_, size)| size);
            let offset = if e.offset == u32::MAX {
                next[slot].next_multiple_of(size.clamp(1, 4))
            } else {
                e.offset
            };
            next[slot] = offset.saturating_add(size);
            (e, offset)
        })
        .collect();
    for input in &info.inputs {
        let (element, offset) = placed
            .iter()
            .find(|(e, _)| format!("{}{}", e.semantic.to_ascii_lowercase(), e.index) == input.name)
            .ok_or_else(|| {
                format!(
                    "vertex input {:?} has no element in the input layout",
                    input.name
                )
            })?;
        let (format, _) = vertex_format(element.format).ok_or_else(|| {
            format!(
                "input element format {} has no Metal vertex format here",
                element.format
            )
        })?;
        let buffer = runtime::VERTEX_BUFFER_BIND_POINT as usize + element.slot as usize;
        // SAFETY: attribute and buffer indices below Metal's limits (31).
        unsafe {
            let a = descriptor.attributes().objectAtIndexedSubscript(
                runtime::STAGE_IN_ATTRIBUTE_START as usize + input.index as usize,
            );
            a.setFormat(format);
            a.setOffset(*offset as usize);
            a.setBufferIndex(buffer);
            let l = descriptor.layouts().objectAtIndexedSubscript(buffer);
            l.setStride(STRIDE_DYNAMIC);
            if element.per_instance {
                l.setStepFunction(MTLVertexStepFunction::PerInstance);
                l.setStepRate(element.step_rate.max(1) as usize);
            } else {
                l.setStepFunction(MTLVertexStepFunction::PerVertex);
                l.setStepRate(1);
            }
        }
    }
    Ok(descriptor)
}

pub fn topology_class(d3d: u32) -> MTLPrimitiveTopologyClass {
    match d3d {
        1 => MTLPrimitiveTopologyClass::Point,
        2 => MTLPrimitiveTopologyClass::Line,
        0 => MTLPrimitiveTopologyClass::Unspecified,
        _ => MTLPrimitiveTopologyClass::Triangle,
    }
}

/// A render pipeline state of a translated vertex shader and (optionally) pixel shader.
pub fn render_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    vertex: (&MetalShader, &Function),
    fragment: Option<&Function>,
    state: &GraphicsState,
) -> Result<RenderPipeline, String> {
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(Some(&vertex.1.function));
    d.setFragmentFunction(fragment.map(|f| &*f.function));
    d.setVertexDescriptor(Some(&*vertex_descriptor(vertex.0, &state.inputs)?));
    colour_attachments(&d.colorAttachments(), state)?;
    let (depth, stencil) = depth_formats(state.depth_format)?;
    d.setDepthAttachmentPixelFormat(depth);
    d.setStencilAttachmentPixelFormat(stencil);
    d.setRasterSampleCount(state.sample_count.max(1) as usize);
    d.setAlphaToCoverageEnabled(state.alpha_to_coverage);
    // SAFETY: a topology class of the enumeration.
    unsafe { d.setInputPrimitiveTopology(topology_class(state.topology_type)) };
    device
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| text(&e))
}

/// A mesh render pipeline state of a translated mesh shader and (optionally) pixel shader.
pub fn mesh_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    mesh: (&MetalShader, &Function),
    fragment: Option<&Function>,
    state: &GraphicsState,
) -> Result<RenderPipeline, String> {
    let StageInfo::Mesh(info) = &mesh.0.reflection.stage else {
        return Err(format!(
            "not a mesh shader's reflection: {}",
            mesh.0.reflection.shader_type
        ));
    };
    let d = MTLMeshRenderPipelineDescriptor::new();
    // SAFETY: functions of the stages they are set for.
    unsafe {
        d.setMeshFunction(Some(&mesh.1.function));
        d.setFragmentFunction(fragment.map(|f| &*f.function));
        d.setRasterSampleCount(state.sample_count.max(1) as usize);
    }
    d.setMaxTotalThreadsPerMeshThreadgroup(info.num_threads.iter().product::<u32>().max(1) as usize);
    d.setPayloadMemoryLength(info.max_payload_size_in_bytes as usize);
    colour_attachments(&d.colorAttachments(), state)?;
    let (depth, stencil) = depth_formats(state.depth_format)?;
    d.setDepthAttachmentPixelFormat(depth);
    d.setStencilAttachmentPixelFormat(stencil);
    d.setAlphaToCoverageEnabled(state.alpha_to_coverage);
    device
        .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            &d,
            MTLPipelineOption::None,
            None,
        )
        .map_err(|e| text(&e))
}

/// A compute pipeline state of a translated compute shader.
pub fn compute_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    compute: &Function,
) -> Result<ComputePipeline, String> {
    device
        .newComputePipelineStateWithFunction_error(&compute.function)
        .map_err(|e| text(&e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_map() {
        assert_eq!(pixel_format(28), Some(MTLPixelFormat::RGBA8Unorm));
        assert_eq!(pixel_format(87), Some(MTLPixelFormat::BGRA8Unorm));
        assert_eq!(
            pixel_format(45),
            Some(MTLPixelFormat::Depth32Float_Stencil8)
        );
        assert_eq!(pixel_format(9999), None);
        assert!(has_stencil(20) && !has_stencil(40));
        assert_eq!(vertex_format(16), Some((MTLVertexFormat::Float2, 8)));
        assert_eq!(vertex_format(30), Some((MTLVertexFormat::UChar4, 4)));
        assert_eq!(
            write_mask(0b1001),
            MTLColorWriteMask::Red | MTLColorWriteMask::Alpha
        );
        assert_eq!(write_mask(15), MTLColorWriteMask::All);
    }
}
