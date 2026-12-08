//! The title's own ray tracers (`CS_TraceShadowRays_Checkerboard` and
//! relatives) translate, and the way they reach their structure is the one
//! the host fills: the acceleration structure's descriptor is loaded from a
//! table and its bytes used as an address (`XB_GetBasePointer`), which the
//! lowering takes from the host's word of the view's title address
//! ([`super::shader::USER_VIEW_ADDRESS`], or by heap slot through
//! [`super::shader::SLOT_STRIDES`]); every node read after it goes through
//! the memory directory ([`super::shader::SLOT_MEMORY`], faults to
//! [`super::shader::SLOT_FAULTS`], views from
//! [`super::shader::USER_MEMORY_BASE`]).
//!
//! The programs are the captured ones (`analysis/shaders/captured-world`);
//! where the capture is not on this machine the test says so and passes.

use super::shader::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, USER_MEMORY_BASE, USER_VIEW_ADDRESS};
use crate::native::RootType;

const CAPTURE: &str = "/path/to/GTA/analysis/shaders/captured-world/shaders";

/// The tracers by hash.
const TRACERS: [&str; 11] = [
    "559d9f0184e15fe3", // CS_TraceShadowRays_Checkerboard
    "0873f80dd84a3c5c", // CS_RaytraceShadows_Mixed
    "a1b20bc47e3c9597", // CS_RTDistantShadowTrace*
    "17829ac71aab4e8d",
    "e8c962358d862e3f",
    "afeea48bbb9913ad",
    "f22a76fcb967ee59", // CS_ScreenProbes_TraceRays_*
    "6d7fe7745ab9c6d8", // CS_RaytraceVBuffer_*
    "f607780aa8e502d0", // CS_IrradianceCache_ShadowTrace_WithFar
    "32ed072b9f845048", // CS_LaserLightShadowRaytracing
    "caf96a3229145fa6", // CS_CollisionRaytraced
];

#[test]
fn the_title_tracers_read_their_structure_through_the_directory() {
    let mut seen = 0;
    for hash in TRACERS {
        let Ok(container) = std::fs::read(format!("{CAPTURE}/{hash}.compute.dxbc")) else {
            continue;
        };
        seen += 1;
        let shader = super::translate(&container).unwrap_or_else(|e| panic!("{hash}: {e:?}"));
        assert!(
            shader.root_srvs.contains(&SLOT_MEMORY),
            "{hash}: no memory directory"
        );
        assert!(
            shader.root_uavs.contains(&SLOT_FAULTS),
            "{hash}: no fault buffer"
        );
        let kinds: Vec<RootType> = shader.user_data.iter().map(|u| u.root).collect();
        assert!(
            kinds.contains(&RootType::Other(USER_MEMORY_BASE)),
            "{hash}: no memory views' base"
        );
        // The structure's own title address, from the host.
        let by_table = kinds.contains(&RootType::Other(USER_VIEW_ADDRESS));
        let by_slot = shader.root_srvs.contains(&SLOT_STRIDES);
        assert!(
            by_table || by_slot,
            "{hash}: the structure's address is not the host's ({kinds:?})"
        );
    }
    if seen == 0 {
        eprintln!("no captured tracers at {CAPTURE}: nothing checked");
    }
}

/// Every stage of the title's structure builder (`XboxBvhBuilder.dll`, all
/// families: rehydration, instances, builds, refits): translates. Their
/// stores by address go through the directory's dropped-store marker, which
/// once emitted a value before its definition in some of them ("forward
/// reference outside a phi", runs sl1 and sl2).
#[test]
fn the_title_builder_stages_translate() {
    const BUILDER: [&str; 37] = [
        "4ddd6f9702fab2a7",
        "caa78b8ca62bc3d6",
        "28918b7150a7aad5",
        "5e68767498c57eb6",
        "190fbf0ebe040169",
        "35e51bb27a463294",
        "7bb5b1b91d283a28",
        "f6e47efa50226beb",
        "3df629ffc3d0a2a6",
        "3b90165a77d95cdf",
        "5c09eb42b7a3c362",
        "f94e5d8bf4e1cf05",
        "6f6a359d1166bb27",
        "c85822de2e41cfaa",
        "4b5aedc0e96b0770",
        "198f6dfd2b81bcea",
        "9205d2655bf8cc88",
        "cb9647e77864cb3a",
        "bb55c842c391589f",
        "14394a322f6dd5c2",
        "e63d22c4def9ba6a",
        "e95858837a9aa22d",
        "f6eb6498409ca974",
        "f28a33a89eaa2caa",
        "a197f50cd8481541",
        "ffd93c8a029ff016",
        "5552dac6a2b7a1fd",
        "162216b9cfd91aaf",
        "b0fc38d36f25b863",
        "a63e2dfc25ba3155",
        "894c91654720595f",
        "3cea4534bbc15632",
        "5279ae36796c31fc",
        "5062bc7a48e842f8",
        "c42a31951201f9a0",
        "ffd93c8a029ff016",
        "5552dac6a2b7a1fd",
    ];
    let mut failed = Vec::new();
    for hash in BUILDER {
        let Ok(container) = std::fs::read(format!("{CAPTURE}/{hash}.compute.dxbc")) else {
            continue;
        };
        match std::panic::catch_unwind(|| super::translate(&container)) {
            Ok(Ok(shader)) => assert!(
                shader.root_srvs.contains(&SLOT_MEMORY),
                "{hash}: no memory directory"
            ),
            Ok(Err(e)) => failed.push(format!("{hash}: {e:?}")),
            Err(_) => failed.push(format!("{hash}: panicked")),
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
