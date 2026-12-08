//! The converter's reflection of a compiled shader, read from its JSON form
//! (`IRShaderReflectionCopyJSONString`): the one form that names every field,
//! so it does not depend on structure layouts.

use serde_json::Value;

/// One entry of the top-level argument buffer, as the reflection lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopLevelEntry {
    /// Byte offset in the argument buffer.
    pub offset: u32,
    pub size: u32,
    /// `Constant`, `CBV`, `SRV`, `UAV`, `Table` or `Sampler`.
    pub kind: String,
    /// Register and space (`u32::MAX` for the static sampler table).
    pub slot: u32,
    pub space: u32,
}

/// A vertex input or output (`columnCount` components of `elementType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribute {
    /// The semantic in lower case with its index (`position0`, `color1`).
    pub name: String,
    /// For an input: its Metal attribute index is
    /// [`STAGE_IN_ATTRIBUTE_START`](crate::runtime::STAGE_IN_ATTRIBUTE_START) plus this.
    pub index: u32,
    /// `Float`, `Uint`, `Int`...
    pub element_type: String,
    pub columns: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexInfo {
    pub vertex_id_index: i64,
    pub instance_id_index: i64,
    /// The shader reads the draw arguments
    /// ([`DRAW_ARGUMENTS_BIND_POINT`](crate::runtime::DRAW_ARGUMENTS_BIND_POINT)).
    pub needs_draw_params: bool,
    pub output_size_in_bytes: u32,
    pub inputs: Vec<Attribute>,
    pub outputs: Vec<Attribute>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentInfo {
    pub num_render_targets: u32,
    pub rt_index_int: u32,
    pub discards: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshInfo {
    pub max_vertex_output_count: u32,
    pub max_primitive_output_count: u32,
    /// `Point`, `Line` or `Triangle`.
    pub primitive_topology: String,
    pub max_payload_size_in_bytes: u32,
    pub num_threads: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmplificationInfo {
    pub max_payload_size_in_bytes: u32,
    pub num_threads: [u32; 3],
}

/// Per-stage reflection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageInfo {
    Vertex(VertexInfo),
    Fragment(FragmentInfo),
    /// Threads per threadgroup.
    Compute {
        threads: [u32; 3],
    },
    Mesh(MeshInfo),
    Amplification(AmplificationInfo),
    /// A shader type this crate does not read (its name).
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reflection {
    /// `Vertex`, `Fragment`, `Compute`, `Mesh`...
    pub shader_type: String,
    pub entry_point: String,
    /// The shader has Metal function constants that must be given values
    /// when its `MTLFunction` is made.
    pub needs_function_constants: bool,
    /// (name, type) of each function constant.
    pub function_constants: Vec<(String, String)>,
    pub top_level: Vec<TopLevelEntry>,
    pub stage: StageInfo,
}

impl Reflection {
    pub fn parse(json: &str) -> Result<Reflection, String> {
        let v: Value = serde_json::from_str(json).map_err(|e| format!("reflection JSON: {e}"))?;
        let u = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64).unwrap_or(0) as u32;
        let s = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
        let b = |v: &Value, key: &str| v.get(key).and_then(Value::as_bool).unwrap_or(false);
        let three = |v: &Value, key: &str| {
            let a = v.get(key).and_then(Value::as_array);
            std::array::from_fn(|i| {
                a.and_then(|a| a.get(i))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32
            })
        };
        let attributes = |v: &Value, key: &str| -> Vec<Attribute> {
            v.get(key)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|e| Attribute {
                            name: s(e, "name"),
                            index: u(e, "index"),
                            element_type: s(e, "elementType"),
                            columns: u(e, "columnCount"),
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let shader_type = s(&v, "ShaderType");
        if shader_type.is_empty() {
            return Err("reflection JSON: no ShaderType".into());
        }
        let state = v.get("state").cloned().unwrap_or(Value::Null);
        let stage = match shader_type.as_str() {
            "Vertex" => StageInfo::Vertex(VertexInfo {
                vertex_id_index: state
                    .get("vertex_id_index")
                    .and_then(Value::as_i64)
                    .unwrap_or(-1),
                instance_id_index: state
                    .get("instance_id_index")
                    .and_then(Value::as_i64)
                    .unwrap_or(-1),
                needs_draw_params: b(&state, "needs_draw_params"),
                output_size_in_bytes: u(&state, "vertex_output_size_in_bytes"),
                inputs: attributes(&state, "vertex_inputs"),
                outputs: attributes(&state, "vertex_outputs"),
            }),
            "Fragment" => StageInfo::Fragment(FragmentInfo {
                num_render_targets: u(&state, "num_render_targets"),
                rt_index_int: u(&state, "rt_index_int"),
                discards: b(&state, "discards"),
            }),
            "Compute" => StageInfo::Compute {
                threads: three(&state, "tg_size"),
            },
            "Mesh" => StageInfo::Mesh(MeshInfo {
                max_vertex_output_count: u(&state, "max_vertex_output_count"),
                max_primitive_output_count: u(&state, "max_primitive_output_count"),
                primitive_topology: s(&state, "primitive_topology"),
                max_payload_size_in_bytes: u(&state, "max_payload_size_in_bytes"),
                num_threads: three(&state, "num_threads"),
            }),
            "Amplification" => StageInfo::Amplification(AmplificationInfo {
                max_payload_size_in_bytes: u(&state, "max_payload_size_in_bytes"),
                num_threads: three(&state, "num_threads"),
            }),
            other => StageInfo::Other(other.to_owned()),
        };
        Ok(Reflection {
            shader_type,
            entry_point: s(&v, "EntryPoint"),
            needs_function_constants: b(&v, "NeedsFunctionConstants"),
            function_constants: v
                .get("FunctionConstants")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|c| (s(c, "name"), s(c, "type"))).collect())
                .unwrap_or_default(),
            top_level: v
                .get("TopLevelArgumentBuffer")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|e| TopLevelEntry {
                            offset: u(e, "EltOffset"),
                            size: u(e, "Size"),
                            kind: s(e, "Type"),
                            slot: u(e, "Slot"),
                            space: u(e, "Space"),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            stage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reflection as the converter printed it for a vertex shader of ours
    /// (shortened: fields this module does not read are left out).
    #[test]
    fn a_vertex_reflection_reads() {
        let json = r#"{"EntryPoint":"main","FunctionConstants":[],"NeedsFunctionConstants":false,
            "ShaderType":"Vertex","TopLevelArgumentBuffer":[{"EltOffset":0,"Name":"","Size":48,"Slot":0,"Space":0,"Type":"Constant"},
            {"EltOffset":48,"Name":"","Size":8,"Slot":4294967295,"Space":4294967295,"Type":"Table"}],
            "state":{"instance_id_index":3,"needs_draw_params":false,"vertex_id_index":2,
            "vertex_inputs":[{"columnCount":4,"elementType":"Float","index":0,"name":"color0"},{"columnCount":2,"elementType":"Float","index":1,"name":"position0"}],
            "vertex_output_size_in_bytes":96,"vertex_outputs":[{"columnCount":4,"elementType":"Float","index":7,"name":"sv_position0"}]}}"#;
        let r = Reflection::parse(json).unwrap();
        assert_eq!(
            (r.shader_type.as_str(), r.entry_point.as_str()),
            ("Vertex", "main")
        );
        assert_eq!(r.top_level.len(), 2);
        assert_eq!(
            (
                r.top_level[1].offset,
                r.top_level[1].slot,
                r.top_level[1].kind.as_str()
            ),
            (48, u32::MAX, "Table")
        );
        let StageInfo::Vertex(vs) = &r.stage else {
            panic!("not a vertex stage")
        };
        assert_eq!(
            (
                vs.vertex_id_index,
                vs.instance_id_index,
                vs.output_size_in_bytes
            ),
            (2, 3, 96)
        );
        assert_eq!(
            vs.inputs[1],
            Attribute {
                name: "position0".into(),
                index: 1,
                element_type: "Float".into(),
                columns: 2
            }
        );
        assert_eq!(vs.outputs[0].name, "sv_position0");
    }

    #[test]
    fn other_stages_read() {
        let r =
            Reflection::parse(r#"{"ShaderType":"Compute","state":{"tg_size":[64,1,1]}}"#).unwrap();
        assert_eq!(
            r.stage,
            StageInfo::Compute {
                threads: [64, 1, 1]
            }
        );
        let r = Reflection::parse(
            r#"{"ShaderType":"Mesh","state":{"max_payload_size_in_bytes":0,"max_primitive_output_count":128,"max_vertex_output_count":64,"num_threads":[128,1,1],"primitive_topology":"Triangle"}}"#,
        )
        .unwrap();
        let StageInfo::Mesh(ms) = &r.stage else {
            panic!("not a mesh stage")
        };
        assert_eq!(
            (
                ms.max_vertex_output_count,
                ms.max_primitive_output_count,
                ms.num_threads
            ),
            (64, 128, [128, 1, 1])
        );
        let r = Reflection::parse(r#"{"ShaderType":"Fragment","state":{"discards":true,"num_render_targets":2,"rt_index_int":1}}"#)
            .unwrap();
        assert_eq!(
            r.stage,
            StageInfo::Fragment(FragmentInfo {
                num_render_targets: 2,
                rt_index_int: 1,
                discards: true
            })
        );
        assert!(Reflection::parse("{}").is_err());
        assert!(Reflection::parse("not json").is_err());
    }
}
