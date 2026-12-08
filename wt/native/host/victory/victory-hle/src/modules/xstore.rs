//! XStore as an offline console answers it: the game's own licence is
//! local and active (a full, owned game); the user owns no add-ons; what
//! needs the store service (catalog, consumables, purchase and update
//! pages, collection ids, update checks) fails with the documented store
//! network error.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xasync::{self, AsyncBlock, E_ILLEGAL_METHOD_CALL, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, put_string, text, token,
};
use super::xpackage;
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0x0dd1_12ac,
    0x7c24,
    0x448c,
    [0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c],
);
/// As the title (2026) asks for it; every slot it calls takes
/// the public API's arguments in the 2020 order.
pub const IID_2026: Guid = Guid::new(
    0xb09d_803c,
    0x2414,
    0x4a05,
    [0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44],
);
/// The same table extended by durables licensing (0x238, 0x240).
pub const DURABLES_IID: Guid = Guid::new(
    0x2d42_fea5,
    0xe71d,
    0x4b76,
    [0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d],
);

pub static OBJECT: Object = Object::new("store", &VTABLE);
pub const INTERFACES: &[Interface] = &[
    (PROVIDER, IID_2026, &OBJECT),
    (PROVIDER, DURABLES_IID, &OBJECT),
];

/// The documented "failed to communicate with the store network".
pub const NETWORK_ERROR: HRESULT = 0x8924_5301_u32 as i32;

type This = *const Object;
type Handle = *const c_void;

/// Contexts and product queries hold nothing (queries are always empty),
/// so their handles are fixed addresses. A licence handle says whether it
/// is valid by which address it is.
static CONTEXT: u8 = 0;
static QUERY: u8 = 0;
static VALID: u8 = 0;
static INVALID: u8 = 0;
fn handle(of: &'static u8) -> Handle {
    (of as *const u8).cast()
}

/// Identifies our calls on a block: one per result shape.
static FAILED: u8 = 0;
static QUERY_CALL: u8 = 0;
static LICENSE_CALL: u8 = 0;
static GAME_LICENSE: u8 = 0;

fn offline(block: *mut AsyncBlock, what: &str) -> HRESULT {
    tracing::info!(what, "store call: offline");
    xasync::finished(block, (&raw const FAILED).cast(), NETWORK_ERROR)
}
/// The result functions of calls that failed: their status.
#[xh_guest::guest]
extern "win64" fn status(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

#[xh_guest::guest]
extern "win64" fn create_context(_: This, _user: *const c_void, out: *mut Handle) -> HRESULT {
    put(out, handle(&CONTEXT))
}
#[xh_guest::guest]
extern "win64" fn close(_: This, _: Handle) {}

#[xh_guest::guest]
extern "win64" fn associated_products_async(
    _: This,
    _: Handle,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "associated products")
}

/// The user owns no add-ons: an empty query.
#[xh_guest::guest]
extern "win64" fn entitled_products_async(
    _: This,
    _: Handle,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    xasync::finished_with(
        block,
        (&raw const QUERY_CALL).cast(),
        Ok(xasync::bytes(handle(&QUERY))),
    )
}
#[xh_guest::guest]
extern "win64" fn query_result(_: This, block: *mut AsyncBlock, out: *mut Handle) -> HRESULT {
    xasync::result(block, (&raw const QUERY_CALL).cast(), out)
}
/// Empty, so the callback never runs.
#[xh_guest::guest]
extern "win64" fn enumerate_products(
    _: This,
    _: Handle,
    _: *mut c_void,
    _: *const c_void,
) -> HRESULT {
    S_OK
}
#[xh_guest::guest]
extern "win64" fn has_more_pages(_: This, _: Handle) -> bool {
    false
}
/// There is no next page to ask for.
#[xh_guest::guest]
extern "win64" fn next_page_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    xasync::finished(block, (&raw const QUERY_CALL).cast(), E_ILLEGAL_METHOD_CALL)
}

fn license_for(owned: bool, block: *mut AsyncBlock) -> HRESULT {
    let license = handle(if owned { &VALID } else { &INVALID });
    xasync::finished_with(
        block,
        (&raw const LICENSE_CALL).cast(),
        Ok(xasync::bytes(license)),
    )
}
/// Only the game's own package is installed, so only its licence is valid.
#[xh_guest::guest]
extern "win64" fn license_for_package_async(
    _: This,
    _: Handle,
    package: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    let ours = text(package).is_some_and(|p| p == xpackage::identifier());
    license_for(ours, block)
}
/// The user owns no durables: their licences are not valid.
#[xh_guest::guest]
extern "win64" fn license_for_durables_async(
    _: This,
    _: Handle,
    store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        store_id = text(store_id).unwrap_or_default(),
        "durable not owned"
    );
    license_for(false, block)
}
#[xh_guest::guest]
extern "win64" fn license_result(_: This, block: *mut AsyncBlock, out: *mut Handle) -> HRESULT {
    xasync::result(block, (&raw const LICENSE_CALL).cast(), out)
}
#[xh_guest::guest]
extern "win64" fn is_license_valid(_: This, license: Handle) -> bool {
    license == handle(&VALID)
}

/// The game licence, as the public API lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: bool,
    pub is_trial_owned_by_this_user: bool,
    pub is_disc_license: bool,
    pub is_trial: bool,
    pub trial_seconds_remaining: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration: i64,
}

/// A full, active licence for the game's SKU (`<store id>/0010`, the
/// store's first SKU), not a trial, without expiry.
fn game_license() -> GameLicense {
    let mut sku = [0u8; 18];
    let id = format!("{}/0010", runtime::title().store_id);
    let len = id.len().min(sku.len() - 1);
    sku[..len].copy_from_slice(&id.as_bytes()[..len]);
    GameLicense {
        sku_store_id: sku,
        is_active: true,
        is_trial_owned_by_this_user: false,
        is_disc_license: false,
        is_trial: false,
        trial_seconds_remaining: 0,
        trial_unique_id: [0; 64],
        expiration: 0,
    }
}

#[xh_guest::guest]
extern "win64" fn game_license_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    let license = xasync::bytes(game_license());
    xasync::finished_with(block, (&raw const GAME_LICENSE).cast(), Ok(license))
}
#[xh_guest::guest]
extern "win64" fn game_license_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut GameLicense,
) -> HRESULT {
    xasync::result(block, (&raw const GAME_LICENSE).cast(), out)
}

#[xh_guest::guest]
extern "win64" fn consumable_balance_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "consumable balance")
}
#[xh_guest::guest]
extern "win64" fn report_fulfillment_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    _quantity: u32,
    _tracking_id: *const c_void,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "consumable fulfillment")
}
/// Collections and purchase ids alike.
#[xh_guest::guest]
extern "win64" fn user_id_async(
    _: This,
    _: Handle,
    _ticket: *const c_char,
    _publisher_user_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "user store id")
}
#[xh_guest::guest]
extern "win64" fn size_status(_: This, block: *mut AsyncBlock, _out: *mut usize) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}
#[xh_guest::guest]
extern "win64" fn string_status(
    _: This,
    block: *mut AsyncBlock,
    _: usize,
    _: *mut c_char,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}
#[xh_guest::guest]
extern "win64" fn count_status(_: This, block: *mut AsyncBlock, _out: *mut u32) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}
#[xh_guest::guest]
extern "win64" fn array_status(_: This, block: *mut AsyncBlock, _: u32, _: *mut c_void) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

#[xh_guest::guest]
extern "win64" fn purchase_ui_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    _name: *const c_char,
    _json: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "purchase page")
}
#[xh_guest::guest]
extern "win64" fn product_page_ui_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "product page")
}
#[xh_guest::guest]
extern "win64" fn redeem_ui_async(
    _: This,
    _: Handle,
    _token: *const c_char,
    _allowed: *const *const c_char,
    _allowed_count: usize,
    _disallow_csv: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "redeem page")
}
#[xh_guest::guest]
extern "win64" fn updates_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    offline(block, "update check")
}
/// Installing updates or packages by id alike.
#[xh_guest::guest]
extern "win64" fn install_async(
    _: This,
    _: Handle,
    _ids: *const *const c_char,
    _count: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline(block, "package download")
}

/// The game's own store id maps to its installation; nothing else is
/// installed, and any other id gets the documented E_INVALIDARG (not
/// XPackage's "could not resolve" error).
#[xh_guest::guest]
extern "win64" fn package_identifier(
    _: This,
    store_id: *const c_char,
    size: usize,
    buffer: *mut u8,
) -> HRESULT {
    let title = runtime::title();
    match text(store_id) {
        Some(id) if !title.store_id.is_empty() && id == title.store_id => {
            put_string(&xpackage::identifier(), size, buffer, std::ptr::null_mut())
        }
        _ => E_INVALIDARG,
    }
}

/// Licences never change offline, so these callbacks never run.
#[xh_guest::guest]
extern "win64" fn register(
    _: This,
    _: Handle,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, token())
}
#[xh_guest::guest]
extern "win64" fn unregister(_: This, _: Handle, _token: u64, _wait: bool) -> bool {
    true
}

static VTABLE: Methods<77> = Methods([
    crate::missing_slot!(0),
    xh_guest::slot!(add_ref),
    xh_guest::slot!(add_ref),
    xh_guest::slot!(create_context),             // 0x18
    xh_guest::slot!(close),                      // 0x20
    xh_guest::slot!(associated_products_async),  // 0x28
    xh_guest::slot!(query_result),               // 0x30
    crate::missing_slot!(7),                     // 0x38 products by id
    crate::missing_slot!(8),                     // 0x40
    xh_guest::slot!(entitled_products_async),    // 0x48
    xh_guest::slot!(query_result),               // 0x50
    crate::missing_slot!(11),                    // 0x58 product for the game
    crate::missing_slot!(12),                    // 0x60
    crate::missing_slot!(13),                    // 0x68 product for a package
    crate::missing_slot!(14),                    // 0x70
    xh_guest::slot!(enumerate_products),         // 0x78
    xh_guest::slot!(has_more_pages),             // 0x80
    xh_guest::slot!(next_page_async),            // 0x88
    xh_guest::slot!(query_result),               // 0x90
    xh_guest::slot!(close),                      // 0x98 a product query
    xh_guest::slot!(license_for_package_async),  // 0xa0
    xh_guest::slot!(license_result),             // 0xa8
    xh_guest::slot!(is_license_valid),           // 0xb0
    xh_guest::slot!(close),                      // 0xb8 a licence
    crate::missing_slot!(24),                    // 0xc0 can acquire for store id
    crate::missing_slot!(25),                    // 0xc8
    crate::missing_slot!(26),                    // 0xd0 can acquire for package
    crate::missing_slot!(27),                    // 0xd8
    xh_guest::slot!(game_license_async),         // 0xe0
    xh_guest::slot!(game_license_result),        // 0xe8
    crate::missing_slot!(30),                    // 0xf0 add-on licences
    crate::missing_slot!(31),                    // 0xf8
    crate::missing_slot!(32),                    // 0x100
    xh_guest::slot!(consumable_balance_async),   // 0x108
    xh_guest::slot!(count_status),               // 0x110
    xh_guest::slot!(report_fulfillment_async),   // 0x118
    xh_guest::slot!(count_status),               // 0x120
    xh_guest::slot!(user_id_async),              // 0x128 collections id
    xh_guest::slot!(size_status),                // 0x130
    xh_guest::slot!(string_status),              // 0x138
    xh_guest::slot!(user_id_async),              // 0x140 purchase id
    xh_guest::slot!(size_status),                // 0x148
    xh_guest::slot!(string_status),              // 0x150
    crate::missing_slot!(43),                    // 0x158 licence token
    crate::missing_slot!(44),                    // 0x160
    crate::missing_slot!(45),                    // 0x168
    crate::missing_slot!(46),                    // 0x170
    crate::missing_slot!(47),                    // 0x178
    crate::missing_slot!(48),                    // 0x180
    xh_guest::slot!(purchase_ui_async),          // 0x188
    xh_guest::slot!(status),                     // 0x190
    crate::missing_slot!(51),                    // 0x198 rate and review
    crate::missing_slot!(52),                    // 0x1a0
    xh_guest::slot!(redeem_ui_async),            // 0x1a8
    xh_guest::slot!(status),                     // 0x1b0
    xh_guest::slot!(updates_async),              // 0x1b8
    xh_guest::slot!(count_status),               // 0x1c0
    xh_guest::slot!(array_status),               // 0x1c8
    crate::missing_slot!(58),                    // 0x1d0 download updates
    crate::missing_slot!(59),                    // 0x1d8
    xh_guest::slot!(install_async),              // 0x1e0 updates
    xh_guest::slot!(status),                     // 0x1e8
    xh_guest::slot!(install_async),              // 0x1f0 packages by store id
    xh_guest::slot!(count_status),               // 0x1f8
    xh_guest::slot!(array_status),               // 0x200
    xh_guest::slot!(package_identifier),         // 0x208
    xh_guest::slot!(register),                   // 0x210 game licence changed
    xh_guest::slot!(unregister),                 // 0x218
    xh_guest::slot!(register),                   // 0x220 package licence lost
    xh_guest::slot!(unregister),                 // 0x228
    crate::missing_slot!(70),                    // 0x230
    xh_guest::slot!(license_for_durables_async), // 0x238
    xh_guest::slot!(license_result),             // 0x240
    crate::missing_slot!(73),                    // 0x248 associated products page
    crate::missing_slot!(74),                    // 0x250
    xh_guest::slot!(product_page_ui_async),      // 0x258
    xh_guest::slot!(status),                     // 0x260
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    #[test]
    fn offline_async_calls_report_network_error_from_their_result_slots() {
        assert!(VTABLE.0.len() > 0x260 / 8);

        let this: This = &OBJECT;
        type StoreIdAsync = test_fn!(fn(This, Handle, *const c_char, *mut AsyncBlock) -> HRESULT);
        type ReportFulfillmentAsync = test_fn!(
            fn(This, Handle, *const c_char, u32, *const c_void, *mut AsyncBlock) -> HRESULT
        );
        type PurchaseUiAsync = test_fn!(
            fn(
                This,
                Handle,
                *const c_char,
                *const c_char,
                *const c_char,
                *mut AsyncBlock,
            ) -> HRESULT
        );
        type RedeemUiAsync = test_fn!(
            fn(
                This,
                Handle,
                *const c_char,
                *const *const c_char,
                usize,
                bool,
                *mut AsyncBlock,
            ) -> HRESULT
        );
        type StatusResult = test_fn!(fn(This, *mut AsyncBlock) -> HRESULT);
        type CountResult = test_fn!(fn(This, *mut AsyncBlock, *mut u32) -> HRESULT);

        let mut b = block();
        assert_eq!(
            method::<StoreIdAsync>(&OBJECT, 0x258)(
                this,
                handle(&CONTEXT),
                c"9DUMMY".as_ptr(),
                &mut b,
            ),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        assert_eq!(
            method::<StatusResult>(&OBJECT, 0x260)(this, &mut b),
            NETWORK_ERROR
        );

        let mut b = block();
        let mut remaining = 7u32;
        assert_eq!(
            method::<ReportFulfillmentAsync>(&OBJECT, 0x118)(
                this,
                handle(&CONTEXT),
                c"9DUMMY".as_ptr(),
                1,
                std::ptr::null(),
                &mut b,
            ),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        assert_eq!(
            method::<CountResult>(&OBJECT, 0x120)(this, &mut b, &mut remaining),
            NETWORK_ERROR
        );
        assert_eq!(remaining, 7);

        let mut b = block();
        assert_eq!(
            method::<PurchaseUiAsync>(&OBJECT, 0x188)(
                this,
                handle(&CONTEXT),
                c"9DUMMY".as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut b,
            ),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        assert_eq!(
            method::<StatusResult>(&OBJECT, 0x190)(this, &mut b),
            NETWORK_ERROR
        );

        let mut b = block();
        assert_eq!(
            method::<RedeemUiAsync>(&OBJECT, 0x1a8)(
                this,
                handle(&CONTEXT),
                c"DUMMY-TOKEN".as_ptr(),
                std::ptr::null(),
                0,
                false,
                &mut b,
            ),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        assert_eq!(
            method::<StatusResult>(&OBJECT, 0x1b0)(this, &mut b),
            NETWORK_ERROR
        );

        let mut b = block();
        let mut balance = 3u32;
        assert_eq!(
            method::<StoreIdAsync>(&OBJECT, 0x108)(
                this,
                handle(&CONTEXT),
                c"9DUMMY".as_ptr(),
                &mut b,
            ),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        assert_eq!(
            method::<CountResult>(&OBJECT, 0x110)(this, &mut b, &mut balance),
            NETWORK_ERROR
        );
        assert_eq!(balance, 3);
    }

    #[test]
    fn the_game_is_licensed_and_the_store_is_offline() {
        let this: This = &OBJECT;
        assert_eq!(size_of::<GameLicense>(), 104);
        type Begin = test_fn!(fn(This, Handle, *mut AsyncBlock) -> HRESULT);
        type Result = test_fn!(fn(This, *mut AsyncBlock, *mut GameLicense) -> HRESULT);
        let mut b = block();
        assert_eq!(
            method::<Begin>(&OBJECT, 0xe0)(this, handle(&CONTEXT), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut license = std::mem::MaybeUninit::<GameLicense>::zeroed();
        assert_eq!(
            method::<Result>(&OBJECT, 0xe8)(this, &mut b, license.as_mut_ptr()),
            S_OK
        );
        // SAFETY: written by the call.
        let license = unsafe { license.assume_init() };
        assert!(license.is_active && !license.is_trial);

        let mut b = block();
        assert_eq!(
            method::<Begin>(&OBJECT, 0x1b8)(this, handle(&CONTEXT), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), NETWORK_ERROR);
        type Count = test_fn!(fn(This, *mut AsyncBlock, *mut u32) -> HRESULT);
        assert_eq!(
            method::<Count>(&OBJECT, 0x1c0)(this, &mut b, &mut 0),
            NETWORK_ERROR
        );

        type Durable = test_fn!(fn(This, Handle, *const c_char, *mut AsyncBlock) -> HRESULT);
        type License = test_fn!(fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT);
        let mut b = block();
        let durable = method::<Durable>(&OBJECT, 0x238);
        assert_eq!(
            durable(this, handle(&CONTEXT), c"9XYZ".as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut l = std::ptr::null();
        assert_eq!(
            method::<License>(&OBJECT, 0x240)(this, &mut b, &mut l),
            S_OK
        );
        assert!(!method::<test_fn!(fn(This, Handle) -> bool)>(&OBJECT, 0xb0)(this, l));
    }

    #[test]
    fn a_store_id_without_a_package_is_an_invalid_argument() {
        type Query = test_fn!(fn(This, *const c_char, usize, *mut u8) -> HRESULT);
        let query = method::<Query>(&OBJECT, 0x208);
        let mut id = [0u8; 33];
        assert_eq!(
            query(&OBJECT, c"9NOTINSTALLED".as_ptr(), 33, id.as_mut_ptr()),
            E_INVALIDARG
        );
    }
}
