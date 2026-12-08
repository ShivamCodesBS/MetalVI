//! XNetworking as an offline console answers it: the network stack is up
//! (titles wait for that before anything else) but reaches nothing, the
//! connectivity hint never changes, and the title's security allow list,
//! which comes from the service, cannot be fetched.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, add_ref, missing, put, text, token,
};

pub const PROVIDER: Guid = Guid::new(
    0x37e5_6907,
    0x2f10,
    0x41e8,
    [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
);

/// As the title (2026) asks for it; the slots it calls (0x18-0x88)
/// take the same arguments as under the provider's own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0xbf23_46b2,
    0x39af,
    0x4658,
    [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
);

pub static OBJECT: Object = Object::new("networking", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`: what needs the service.
pub const UNREACHABLE: HRESULT = 0x8007_04CF_u32 as i32;

/// The documented default for the preferred local UDP multiplayer port.
const UDP_PORT: u16 = 3074;

/// The connectivity hint: level, cost, interface type, then four flags.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectivityHint {
    pub level: u32,
    pub cost: u32,
    pub interface_type: u32,
    pub initialized: bool,
    pub approaching_data_limit: bool,
    pub over_data_limit: bool,
    pub roaming: bool,
}

/// Initialized, no connectivity (level 1), cost unknown (0).
const OFFLINE: ConnectivityHint = ConnectivityHint {
    level: 1,
    cost: 0,
    interface_type: 0,
    initialized: true,
    approaching_data_limit: false,
    over_data_limit: false,
    roaming: false,
};

type This = *const Object;

#[xh_guest::guest]
extern "win64" fn udp_port(_: This, out: *mut u16) -> HRESULT {
    put(out, UDP_PORT)
}

/// Tells our port queries apart from other calls on the same block.
static PORT: u8 = 0;

#[xh_guest::guest]
extern "win64" fn udp_port_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::finished_with(block, (&raw const PORT).cast(), Ok(xasync::bytes(UDP_PORT)))
}
#[xh_guest::guest]
extern "win64" fn udp_port_result(_: This, block: *mut AsyncBlock, out: *mut u16) -> HRESULT {
    xasync::result(block, (&raw const PORT).cast(), out)
}

static SECURITY: u8 = 0;

fn wide(text: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated UTF-16 string or null.
    (!text.is_null()).then(|| unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    })
}

/// The allow list comes from the service: unreachable offline.
#[xh_guest::guest]
extern "win64" fn security_info_async(
    _: This,
    url: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        url = text(url).unwrap_or_default(),
        "security information: offline"
    );
    xasync::finished(block, (&raw const SECURITY).cast(), UNREACHABLE)
}
#[xh_guest::guest]
extern "win64" fn security_info_utf16_async(
    _: This,
    url: *const u16,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        url = wide(url).unwrap_or_default(),
        "security information (utf16): offline"
    );
    xasync::finished(block, (&raw const SECURITY).cast(), UNREACHABLE)
}
#[xh_guest::guest]
extern "win64" fn security_info_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    xasync::XAsyncGetResultSize(block, out)
}
#[xh_guest::guest]
extern "win64" fn security_info_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    _info: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        (&raw const SECURITY).cast(),
        size,
        buffer.cast(),
        used,
    )
}

/// No security information can exist offline, so no certificate passes.
#[xh_guest::guest]
extern "win64" fn verify_certificate(
    _: This,
    _request: *mut c_void,
    _info: *const c_void,
) -> HRESULT {
    UNREACHABLE
}

#[xh_guest::guest]
extern "win64" fn connectivity_hint(_: This, out: *mut ConnectivityHint) -> HRESULT {
    put(out, OFFLINE)
}

/// The hint and preferred port never change offline, so callbacks never run.
#[xh_guest::guest]
extern "win64" fn register(
    _: This,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, token())
}
#[xh_guest::guest]
extern "win64" fn unregister(_: This, _token: u64, _wait: bool) -> bool {
    true
}

static VTABLE: Methods<18> = Methods([
    crate::missing_slot!(0),
    xh_guest::slot!(add_ref),
    xh_guest::slot!(add_ref),
    xh_guest::slot!(udp_port),                  // 0x18
    xh_guest::slot!(udp_port_async),            // 0x20
    xh_guest::slot!(udp_port_result),           // 0x28
    xh_guest::slot!(register),                  // 0x30 port changed (never)
    xh_guest::slot!(unregister),                // 0x38
    xh_guest::slot!(security_info_async),       // 0x40
    xh_guest::slot!(security_info_size),        // 0x48
    xh_guest::slot!(security_info_result),      // 0x50
    xh_guest::slot!(security_info_utf16_async), // 0x58
    xh_guest::slot!(security_info_size),        // 0x60
    xh_guest::slot!(security_info_result),      // 0x68
    xh_guest::slot!(verify_certificate),        // 0x70
    xh_guest::slot!(connectivity_hint),         // 0x78
    xh_guest::slot!(register),                  // 0x80 hint changed (never)
    xh_guest::slot!(unregister),                // 0x88
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    #[test]
    fn offline_but_initialized() {
        let this: This = &OBJECT;
        type Hint = test_fn!(fn(This, *mut ConnectivityHint) -> HRESULT);
        let mut hint = OFFLINE;
        hint.initialized = false;
        assert_eq!(method::<Hint>(&OBJECT, 0x78)(this, &mut hint), S_OK);
        assert!(hint.initialized && hint.level == 1);
        assert_eq!(size_of::<ConnectivityHint>(), 16);

        type Begin = test_fn!(fn(This, *mut AsyncBlock) -> HRESULT);
        type Port = test_fn!(fn(This, *mut AsyncBlock, *mut u16) -> HRESULT);
        let mut b = block();
        assert_eq!(method::<Begin>(&OBJECT, 0x20)(this, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut port = 0;
        assert_eq!(method::<Port>(&OBJECT, 0x28)(this, &mut b, &mut port), S_OK);
        assert_eq!(port, 3074);

        type Register = test_fn!(fn(
            This,
            *const c_void,
            *mut c_void,
            *const c_void,
            *mut u64,
        ) -> HRESULT);
        type Unregister = test_fn!(fn(This, u64, bool) -> bool);
        let mut token = 0;
        assert_eq!(
            method::<Register>(&OBJECT, 0x30)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        assert!(method::<Unregister>(&OBJECT, 0x38)(this, token, false));

        type Url = test_fn!(fn(This, *const c_char, *mut AsyncBlock) -> HRESULT);
        type Size = test_fn!(fn(This, *mut AsyncBlock, *mut usize) -> HRESULT);
        let mut b = block();
        let url = c"https://example.invalid/";
        assert_eq!(
            method::<Url>(&OBJECT, 0x40)(this, url.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x48)(this, &mut b, &mut size),
            UNREACHABLE
        );

        type UrlUtf16 = test_fn!(fn(This, *const u16, *mut AsyncBlock) -> HRESULT);
        let mut b = block();
        let url_utf16: Vec<u16> = "https://example.invalid/\0".encode_utf16().collect();
        assert_eq!(
            method::<UrlUtf16>(&OBJECT, 0x58)(this, url_utf16.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x60)(this, &mut b, &mut size),
            UNREACHABLE
        );

        token = 0;
        assert_eq!(
            method::<Register>(&OBJECT, 0x80)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        assert!(method::<Unregister>(&OBJECT, 0x88)(this, token, false));
    }
}
