//! For the report of a failed command buffer (`exec::Run::report_failed`): what each
//! render pass of it attaches, written when the pass begins (`note`), and the device's
//! memory figures at the failure (`memory`). Runs we1 and wa12 ended on four
//! "Insufficient Memory" command buffers of three calls (VS_Clear's triangle and a UI
//! draw): this says next time which textures those passes drew into, their shapes and
//! storage, whether they were made at their first use in that frame
//! (`textures::made_this_frame`), and how much the device had allocated against its
//! recommended working set.

use objc2_metal::{MTLDevice, MTLRenderPassDescriptor, MTLResource, MTLTexture};

/// One line for each attachment of `pass`.
pub(crate) fn describe(pass: &MTLRenderPassDescriptor, frame: u32) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut one = |what: String,
                   texture: Option<
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLTexture>>,
    >,
                   level: usize,
                   slice: usize| {
        let Some(t) = texture else { return };
        // (A view's memory is its parent's.)
        let parent = t.parentTexture();
        let owner = parent.as_deref().unwrap_or(&*t);
        let _ = writeln!(
            out,
            "  {what}: {}x{}x{} levels {} slices {} samples {} format {} storage {} usage {:#x} allocated {} KB, level {level} slice {slice}{}{}",
            t.width(),
            t.height(),
            t.depth(),
            t.mipmapLevelCount(),
            t.arrayLength(),
            t.sampleCount(),
            t.pixelFormat().0,
            owner.storageMode().0,
            t.usage().0,
            owner.allocatedSize() >> 10,
            if parent.is_some() { " (a view)" } else { "" },
            if super::textures::made_this_frame(owner, frame) {
                ", MADE AT ITS FIRST USE IN THIS FRAME"
            } else {
                ""
            }
        );
    };
    for i in 0..8 {
        // SAFETY: indices below Metal's eight colour attachments.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(i) };
        one(format!("colour {i}"), a.texture(), a.level(), a.slice());
    }
    let d = pass.depthAttachment();
    one("depth".into(), d.texture(), d.level(), d.slice());
    let s = pass.stencilAttachment();
    one("stencil".into(), s.texture(), s.level(), s.slice());
    // SAFETY: plain getters.
    let (w, h, layers) = unsafe {
        (
            pass.renderTargetWidth(),
            pass.renderTargetHeight(),
            pass.renderTargetArrayLength(),
        )
    };
    if w != 0 || h != 0 || layers != 0 {
        let _ = writeln!(out, "  render target size {w}x{h} layers {layers}");
    }
    out
}

/// The device's memory at the failure.
pub(crate) fn memory(device: &objc2::runtime::ProtocolObject<dyn MTLDevice>) -> String {
    format!(
        "device: allocated {} MB of a recommended working set of {} MB; host textures live {} MB\n",
        device.currentAllocatedSize() >> 20,
        device.recommendedMaxWorkingSetSize() >> 20,
        super::textures::LIVE_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20
    )
}
