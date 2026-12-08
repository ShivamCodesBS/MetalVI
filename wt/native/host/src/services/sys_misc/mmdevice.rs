//! The audio render endpoint a title reaches through COM: the MMDevice API
//! (`CoCreateInstance(CLSID_MMDeviceEnumerator)`) with one default endpoint that can be
//! activated as `IAudioClient` (mix format only) and `ISpatialAudioClient` (object-based
//! rendering: `ISpatialAudioObjectRenderStream` / `ISpatialAudioObject`).
//!
//! The endpoint: 48 kHz, stereo mix format, mono 32-bit float audio objects, 10 ms periods.
//! A started stream's event is signalled whenever the output device needs another period
//! (`audio_out`: the device's clock paces the title); the title then fills one buffer per
//! audio object between `BeginUpdatingAudioObjects` and `EndUpdatingAudioObjects`, and at
//! the end of the update the objects are mixed to stereo and queued for the device.
//!
//! Mixing: an object is a point source, at its speaker's place for a static object or
//! where the title put it for a dynamic one, and is panned between the left and right
//! output with constant power by its lateral angle (30 degrees or more to one side is
//! that side alone, as a pair of stereo speakers stands). Static objects other than the
//! front left, right and centre are taken 3 dB down, which makes the usual stereo fold
//! of a channel bed (centre and surrounds at -3 dB, low frequency at -6 dB). The title
//! in hand asks for front left and right only when the mix format has two channels and
//! folds down itself, so its samples pass through unchanged. No distance attenuation:
//! the title applies its own through the object's volume.
//!
//! `XH_AUDIO_PERIODS=1` prints a line for every period the title renders (when, how many
//! buffers it fetched and wrote, the peak); the output's own switches are in `audio_out`.
//!
//! Interface layouts and semantics follow mmdeviceapi.h, audioclient.h and
//! spatialaudioclient.h.
//!
//! Why it exists: without an endpoint the game takes its "no device" path, whose mixer
//! output routine (game+0x5267720) returns with its lock still held when there are no
//! output streams; the first mix step then blocks the audio mix thread forever.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Once};

use super::audio_out::{self, Source};
use super::com::Guid;

type Hresult = i32;
const S_OK: Hresult = 0;
const E_NOINTERFACE: Hresult = 0x8000_4002_u32 as i32;
const E_POINTER: Hresult = 0x8000_4003_u32 as i32;
const E_INVALIDARG: Hresult = 0x8007_0057_u32 as i32;
const E_NOTFOUND: Hresult = 0x8007_0490_u32 as i32;
const E_NOTIMPL: Hresult = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: Hresult = 0x8007_000E_u32 as i32;
const AUDCLNT_E_UNSUPPORTED_FORMAT: Hresult = 0x8889_0008_u32 as i32;
const SPTLAUDCLNT_E_OUT_OF_ORDER: Hresult = 0x8889_0101_u32 as i32;
const SPTLAUDCLNT_E_NO_MORE_OBJECTS: Hresult = 0x8889_0103_u32 as i32;
const SPTLAUDCLNT_E_STREAM_NOT_STOPPED: Hresult = 0x8889_010A_u32 as i32;
const SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE: Hresult = 0x8889_010B_u32 as i32;
const SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE: Hresult = 0x8889_010C_u32 as i32;

const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid {
    Guid { d1, d2, d3, d4 }
}

pub const CLSID_MM_DEVICE_ENUMERATOR: Guid = guid(
    0xBCDE0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
const IID_IUNKNOWN: Guid = guid(0x00000000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
pub const IID_IMM_DEVICE_ENUMERATOR: Guid = guid(
    0xA95664D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
const IID_IMM_DEVICE_COLLECTION: Guid = guid(
    0x0BD7A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
const IID_IMM_DEVICE: Guid = guid(
    0xD666063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
const IID_IPROPERTY_STORE: Guid = guid(
    0x886D8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
pub const IID_IAUDIO_CLIENT: Guid = guid(
    0x1CB9AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
pub const IID_ISPATIAL_AUDIO_CLIENT: Guid = guid(
    0xBBF8E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
const IID_IAUDIO_FORMAT_ENUMERATOR: Guid = guid(
    0xDCDAA858,
    0x895A,
    0x4A22,
    [0xA5, 0xEB, 0x67, 0xBD, 0xA5, 0x06, 0x09, 0x6D],
);
const IID_ISPATIAL_STREAM_BASE: Guid = guid(
    0xFEAAF403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
pub const IID_ISPATIAL_STREAM: Guid = guid(
    0xBAB5F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);
const IID_ISPATIAL_OBJECT_BASE: Guid = guid(
    0xCCE0B8F2,
    0x8D4D,
    0x4EFB,
    [0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0],
);
const IID_ISPATIAL_OBJECT: Guid = guid(
    0xDDE28967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D],
);
/// PKEY_AudioEndpoint_FormFactor's format id (property id 0).
const PKEY_AUDIO_ENDPOINT_FMTID: Guid = guid(
    0x1DA5D803,
    0xD492,
    0x4EDD,
    [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
);

fn same(a: *const Guid, b: &Guid) -> bool {
    if a.is_null() {
        return false;
    }
    let a = unsafe { a.read_unaligned() };
    a.d1 == b.d1 && a.d2 == b.d2 && a.d3 == b.d3 && a.d4 == b.d4
}

// ---------------------------------------------------------------------------------------------
// The endpoint's fixed properties
// ---------------------------------------------------------------------------------------------

pub const SAMPLE_RATE: u32 = audio_out::RATE;
/// Frames per processing period (10 ms), which is what `BeginUpdatingAudioObjects` reports.
pub const PERIOD_FRAMES: u32 = audio_out::PERIOD as u32;
const MIX_CHANNELS: u16 = 2;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const DEVICE_STATE_ACTIVE: u32 = 1;
const E_RENDER: u32 = 0;
const E_ALL: u32 = 2;
const FORM_FACTOR_SPEAKERS: u32 = 1;
const VT_UI4: u16 = 19;
const VT_BLOB: u16 = 65;

/// `AudioObjectType`: one bit per static (speaker) object, bit 0 for dynamic objects.
const AUDIO_OBJECT_DYNAMIC: u32 = 1;
/// Static object types and where the speaker is (x right, y up, -z forward; metres).
const STATIC_OBJECTS: [(u32, [f32; 3]); 17] = [
    (0x2, [-1.0, 0.0, -1.0]),     // FrontLeft
    (0x4, [1.0, 0.0, -1.0]),      // FrontRight
    (0x8, [0.0, 0.0, -1.0]),      // FrontCenter
    (0x10, [0.0, 0.0, 0.0]),      // LowFrequency
    (0x20, [-1.0, 0.0, 0.0]),     // SideLeft
    (0x40, [1.0, 0.0, 0.0]),      // SideRight
    (0x80, [-1.0, 0.0, 1.0]),     // BackLeft
    (0x100, [1.0, 0.0, 1.0]),     // BackRight
    (0x200, [-1.0, 1.0, -1.0]),   // TopFrontLeft
    (0x400, [1.0, 1.0, -1.0]),    // TopFrontRight
    (0x800, [-1.0, 1.0, 1.0]),    // TopBackLeft
    (0x1000, [1.0, 1.0, 1.0]),    // TopBackRight
    (0x2000, [-1.0, -1.0, -1.0]), // BottomFrontLeft
    (0x4000, [1.0, -1.0, -1.0]),  // BottomFrontRight
    (0x8000, [-1.0, -1.0, 1.0]),  // BottomBackLeft
    (0x10000, [1.0, -1.0, 1.0]),  // BottomBackRight
    (0x20000, [0.0, 0.0, 1.0]),   // BackCenter
];
const ALL_STATIC: u32 = 0x3FFFE;

/// `WAVEFORMATEX` (packed to 18 bytes on Windows).
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
pub struct WaveFormatEx {
    pub format_tag: u16,
    pub channels: u16,
    pub samples_per_sec: u32,
    pub avg_bytes_per_sec: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub cb_size: u16,
}

/// `WAVEFORMATEXTENSIBLE`.
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits: u16,
    channel_mask: u32,
    sub_format: Guid,
}

const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = guid(
    0x00000003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

/// The one format audio objects are accepted in: mono 32-bit float at the endpoint's rate.
static OBJECT_FORMAT: WaveFormatEx = WaveFormatEx {
    format_tag: WAVE_FORMAT_IEEE_FLOAT,
    channels: 1,
    samples_per_sec: SAMPLE_RATE,
    avg_bytes_per_sec: SAMPLE_RATE * 4,
    block_align: 4,
    bits_per_sample: 32,
    cb_size: 0,
};

fn is_object_format(p: *const WaveFormatEx) -> bool {
    if p.is_null() {
        return false;
    }
    let f = unsafe { p.read_unaligned() };
    let (tag, ch, rate, bits) = (
        f.format_tag,
        f.channels,
        f.samples_per_sec,
        f.bits_per_sample,
    );
    let float = tag == WAVE_FORMAT_IEEE_FLOAT
        || (tag == WAVE_FORMAT_EXTENSIBLE && {
            let sub = unsafe {
                (p as *const WaveFormatExtensible)
                    .read_unaligned()
                    .sub_format
            };
            sub.d1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.d1
        });
    float && ch == 1 && rate == SAMPLE_RATE && bits == 32
}

// ---------------------------------------------------------------------------------------------
// COM plumbing: every object is `Com<T>`, a vtable pointer, a reference count and its data.
// ---------------------------------------------------------------------------------------------

#[repr(C)]
pub struct Com<T> {
    vtbl: *const usize,
    refs: AtomicU32,
    data: T,
}

fn new_com<T>(vtbl: &'static [usize], data: T) -> *mut Com<T> {
    Box::into_raw(Box::new(Com {
        vtbl: vtbl.as_ptr(),
        refs: AtomicU32::new(1),
        data,
    }))
}

unsafe fn add_ref<T>(this: *mut Com<T>) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::SeqCst) + 1 }
}

/// Drops the object when the count reaches zero.
unsafe fn release<T>(this: *mut Com<T>) -> u32 {
    unsafe {
        let left = (*this).refs.fetch_sub(1, Ordering::SeqCst) - 1;
        if left == 0 {
            drop(Box::from_raw(this));
        }
        left
    }
}

unsafe fn query<T>(
    this: *mut Com<T>,
    iid: *const Guid,
    out: *mut *mut c_void,
    accepted: &[&Guid],
) -> Hresult {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        if same(iid, &IID_IUNKNOWN) || accepted.iter().any(|g| same(iid, g)) {
            add_ref(this);
            out.write_unaligned(this as *mut c_void);
            S_OK
        } else {
            out.write_unaligned(std::ptr::null_mut());
            E_NOINTERFACE
        }
    }
}

/// QueryInterface / AddRef / Release for `Com<$ty>` answering to the listed interface ids.
macro_rules! unknown {
    ($qi:ident, $add:ident, $rel:ident, $ty:ty, [$($iid:expr),*]) => {
        guest_fn! { fn $qi(this: *mut Com<$ty>, iid: *const Guid, out: *mut *mut c_void) -> Hresult { query(this, iid, out, &[$(&$iid),*]) } }
        guest_fn! { fn $add(this: *mut Com<$ty>) -> u32 { add_ref(this) } }
        guest_fn! { fn $rel(this: *mut Com<$ty>) -> u32 { release(this) } }
    };
}

macro_rules! vtable {
    ($name:ident: $($f:ident),* $(,)?) => {
        static $name: std::sync::LazyLock<Vec<usize>> = std::sync::LazyLock::new(|| vec![$($crate::guest_addr!($f)),*]);
    };
}

fn vt(v: &'static std::sync::LazyLock<Vec<usize>>) -> &'static [usize] {
    v.as_slice()
}

// ---------------------------------------------------------------------------------------------
// IMMDeviceEnumerator, IMMDeviceCollection, IMMDevice, IPropertyStore
// ---------------------------------------------------------------------------------------------

pub struct Enumerator;
/// Holds the render endpoint (`count` 1) or nothing (a capture-only or inactive-only query).
pub struct Collection {
    count: u32,
}
pub struct Device;
pub struct PropertyStore;

unknown!(
    enum_qi,
    enum_add,
    enum_rel,
    Enumerator,
    [IID_IMM_DEVICE_ENUMERATOR]
);
unknown!(
    coll_qi,
    coll_add,
    coll_rel,
    Collection,
    [IID_IMM_DEVICE_COLLECTION]
);
unknown!(dev_qi, dev_add, dev_rel, Device, [IID_IMM_DEVICE]);
unknown!(
    store_qi,
    store_add,
    store_rel,
    PropertyStore,
    [IID_IPROPERTY_STORE]
);

/// Create the enumerator (the object `CoCreateInstance` returns).
pub fn create_enumerator() -> *mut c_void {
    static NOTE: Once = Once::new();
    NOTE.call_once(|| {
        eprintln!("[xhost] audio endpoint: one render device ({SAMPLE_RATE} Hz, {MIX_CHANNELS} channels, {} dynamic objects)", max_dynamic())
    });
    new_com(vt(&ENUMERATOR_VTBL), Enumerator) as *mut c_void
}

guest_fn! {
    fn enum_endpoints(_this: *mut Com<Enumerator>, flow: u32, state_mask: u32, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        if flow > E_ALL || state_mask == 0 || state_mask > 0xF {
            out.write_unaligned(std::ptr::null_mut());
            return E_INVALIDARG;
        }
        // The collection holds the render endpoint when the query covers it (it is active).
        let count = ((flow == E_RENDER || flow == E_ALL) && state_mask & DEVICE_STATE_ACTIVE != 0) as u32;
        out.write_unaligned(new_com(vt(&COLLECTION_VTBL), Collection { count }) as *mut c_void);
        S_OK
    }
}

guest_fn! {
    fn enum_default(_this: *mut Com<Enumerator>, flow: u32, role: u32, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(std::ptr::null_mut());
        if flow >= E_ALL || role > 2 {
            return E_INVALIDARG;
        }
        if flow != E_RENDER {
            return E_NOTFOUND; // no capture device
        }
        out.write_unaligned(new_com(vt(&DEVICE_VTBL), Device) as *mut c_void);
        S_OK
    }
}

const DEVICE_ID: &str = "{0.0.0.00000000}.{78686f73-7400-4000-8000-000000000001}";

guest_fn! {
    fn enum_get_device(_this: *mut Com<Enumerator>, id: *const u16, out: *mut *mut c_void) -> Hresult {
        if out.is_null() || id.is_null() {
            return E_POINTER;
        }
        let mut n = 0;
        while *id.add(n) != 0 {
            n += 1;
        }
        let wanted = String::from_utf16_lossy(std::slice::from_raw_parts(id, n));
        if wanted.eq_ignore_ascii_case(DEVICE_ID) {
            out.write_unaligned(new_com(vt(&DEVICE_VTBL), Device) as *mut c_void);
            S_OK
        } else {
            out.write_unaligned(std::ptr::null_mut());
            E_NOTFOUND
        }
    }
}

// The endpoint never changes, so notification clients are accepted and never called.
guest_fn! {
    fn enum_register(_this: *mut Com<Enumerator>, client: *mut c_void) -> Hresult {
        if client.is_null() { E_POINTER } else { S_OK }
    }
}
guest_fn! {
    fn enum_unregister(_this: *mut Com<Enumerator>, client: *mut c_void) -> Hresult {
        if client.is_null() { E_POINTER } else { S_OK }
    }
}

vtable!(ENUMERATOR_VTBL: enum_qi, enum_add, enum_rel, enum_endpoints, enum_default, enum_get_device, enum_register, enum_unregister);

guest_fn! {
    fn coll_count(this: *mut Com<Collection>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned((*this).data.count);
        S_OK
    }
}

guest_fn! {
    fn coll_item(this: *mut Com<Collection>, index: u32, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        if index >= (*this).data.count {
            out.write_unaligned(std::ptr::null_mut());
            return E_INVALIDARG;
        }
        out.write_unaligned(new_com(vt(&DEVICE_VTBL), Device) as *mut c_void);
        S_OK
    }
}

vtable!(COLLECTION_VTBL: coll_qi, coll_add, coll_rel, coll_count, coll_item);

guest_fn! {
    fn dev_activate(_this: *mut Com<Device>, iid: *const Guid, _clsctx: u32, _params: *const c_void, out: *mut *mut c_void) -> Hresult {
        if out.is_null() || iid.is_null() {
            return E_POINTER;
        }
        if same(iid, &IID_IAUDIO_CLIENT) {
            out.write_unaligned(new_com(vt(&AUDIO_CLIENT_VTBL), AudioClient) as *mut c_void);
            S_OK
        } else if same(iid, &IID_ISPATIAL_AUDIO_CLIENT) {
            out.write_unaligned(new_com(vt(&SPATIAL_CLIENT_VTBL), SpatialClient) as *mut c_void);
            S_OK
        } else {
            out.write_unaligned(std::ptr::null_mut());
            let i = super::com::format_guid(&iid.read_unaligned());
            super::log_once(&format!("mmdev-activate:{i}"), || format!("[xhost] audio endpoint: IMMDevice::Activate of {i} is not provided -> E_NOINTERFACE"));
            E_NOINTERFACE
        }
    }
}

guest_fn! {
    fn dev_open_store(_this: *mut Com<Device>, access: u32, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        if access > 2 {
            out.write_unaligned(std::ptr::null_mut());
            return E_INVALIDARG;
        }
        out.write_unaligned(new_com(vt(&STORE_VTBL), PropertyStore) as *mut c_void);
        S_OK
    }
}

guest_fn! {
    /// The id is the caller's to free with `CoTaskMemFree` (our task allocator is malloc).
    fn dev_get_id(_this: *mut Com<Device>, out: *mut *mut u16) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        let w: Vec<u16> = DEVICE_ID.encode_utf16().chain([0]).collect();
        let p = libc::malloc(w.len() * 2) as *mut u16;
        std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
        out.write_unaligned(p);
        S_OK
    }
}

guest_fn! {
    fn dev_get_state(_this: *mut Com<Device>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(DEVICE_STATE_ACTIVE);
        S_OK
    }
}

vtable!(DEVICE_VTBL: dev_qi, dev_add, dev_rel, dev_activate, dev_open_store, dev_get_id, dev_get_state);

guest_fn! {
    fn store_count(_this: *mut Com<PropertyStore>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(1);
        S_OK
    }
}

/// `PROPERTYKEY`: a format id and a property id.
#[repr(C)]
pub struct PropertyKey {
    fmtid: Guid,
    pid: u32,
}

guest_fn! {
    fn store_get_at(_this: *mut Com<PropertyStore>, index: u32, key: *mut PropertyKey) -> Hresult {
        if key.is_null() {
            return E_POINTER;
        }
        if index != 0 {
            return E_INVALIDARG;
        }
        key.write_unaligned(PropertyKey { fmtid: PKEY_AUDIO_ENDPOINT_FMTID, pid: 0 });
        S_OK
    }
}

guest_fn! {
    /// A property the store does not hold reads as VT_EMPTY with S_OK, as on Windows.
    fn store_get_value(_this: *mut Com<PropertyStore>, key: *const PropertyKey, out: *mut u8) -> Hresult {
        if key.is_null() || out.is_null() {
            return E_POINTER;
        }
        std::ptr::write_bytes(out, 0, 24);
        if same(&raw const (*key).fmtid, &PKEY_AUDIO_ENDPOINT_FMTID) && (&raw const (*key).pid).read_unaligned() == 0 {
            (out as *mut u16).write_unaligned(VT_UI4);
            (out.add(8) as *mut u32).write_unaligned(FORM_FACTOR_SPEAKERS);
        }
        S_OK
    }
}

const STG_E_ACCESSDENIED: Hresult = 0x8003_0005_u32 as i32;
guest_fn! { fn store_set_value(_this: *mut Com<PropertyStore>, _key: *const PropertyKey, _value: *const u8) -> Hresult { STG_E_ACCESSDENIED } }
guest_fn! { fn store_commit(_this: *mut Com<PropertyStore>) -> Hresult { S_OK } }

vtable!(STORE_VTBL: store_qi, store_add, store_rel, store_count, store_get_at, store_get_value, store_set_value, store_commit);

// ---------------------------------------------------------------------------------------------
// IAudioClient: only the mix format is provided (the title reads the channel count).
// ---------------------------------------------------------------------------------------------

pub struct AudioClient;
unknown!(ac_qi, ac_add, ac_rel, AudioClient, [IID_IAUDIO_CLIENT]);

guest_fn! {
    /// The mix format, allocated for the caller to free with `CoTaskMemFree`.
    fn ac_get_mix_format(_this: *mut Com<AudioClient>, out: *mut *mut WaveFormatEx) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        let block = MIX_CHANNELS * 4;
        let f = WaveFormatExtensible {
            format: WaveFormatEx {
                format_tag: WAVE_FORMAT_EXTENSIBLE,
                channels: MIX_CHANNELS,
                samples_per_sec: SAMPLE_RATE,
                avg_bytes_per_sec: SAMPLE_RATE * block as u32,
                block_align: block,
                bits_per_sample: 32,
                cb_size: 22,
            },
            valid_bits: 32,
            channel_mask: 0x3, // front left | front right
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        };
        let p = libc::malloc(size_of::<WaveFormatExtensible>()) as *mut WaveFormatExtensible;
        p.write_unaligned(f);
        out.write_unaligned(p as *mut WaveFormatEx);
        S_OK
    }
}

guest_fn! {
    /// Shared-mode streams through `IAudioClient` are not provided; a title that asks for
    /// one is told so (the documented failure for a method the device does not support).
    fn ac_unsupported(_this: *mut Com<AudioClient>) -> Hresult {
        super::log_once("mmdev-audioclient", || "[xhost] STUB IAudioClient: only GetMixFormat is provided (no shared-mode stream)".to_string());
        E_NOTIMPL
    }
}

vtable!(AUDIO_CLIENT_VTBL:
    ac_qi, ac_add, ac_rel,
    ac_unsupported, // Initialize
    ac_unsupported, // GetBufferSize
    ac_unsupported, // GetStreamLatency
    ac_unsupported, // GetCurrentPadding
    ac_unsupported, // IsFormatSupported
    ac_get_mix_format,
    ac_unsupported, // GetDevicePeriod
    ac_unsupported, // Start
    ac_unsupported, // Stop
    ac_unsupported, // Reset
    ac_unsupported, // SetEventHandle
    ac_unsupported, // GetService
);

// ---------------------------------------------------------------------------------------------
// ISpatialAudioClient and IAudioFormatEnumerator
// ---------------------------------------------------------------------------------------------

pub struct SpatialClient;
pub struct FormatEnumerator;
unknown!(
    sc_qi,
    sc_add,
    sc_rel,
    SpatialClient,
    [IID_ISPATIAL_AUDIO_CLIENT]
);
unknown!(
    fe_qi,
    fe_add,
    fe_rel,
    FormatEnumerator,
    [IID_IAUDIO_FORMAT_ENUMERATOR]
);

guest_fn! {
    fn sc_static_position(_this: *mut Com<SpatialClient>, kind: u32, x: *mut f32, y: *mut f32, z: *mut f32) -> Hresult {
        if x.is_null() || y.is_null() || z.is_null() {
            return E_POINTER;
        }
        match STATIC_OBJECTS.iter().find(|o| o.0 == kind) {
            Some((_, p)) => {
                x.write_unaligned(p[0]);
                y.write_unaligned(p[1]);
                z.write_unaligned(p[2]);
                S_OK
            }
            None => E_INVALIDARG,
        }
    }
}

guest_fn! {
    fn sc_native_mask(_this: *mut Com<SpatialClient>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(0x2 | 0x4); // the device itself has front left and front right
        S_OK
    }
}

/// Dynamic objects the endpoint offers. None by default, as a stereo device without a
/// spatial renderer reports on Windows; `XH_AUDIO_DYNAMIC=<n>` offers n (up to 64), which
/// are then panned like everything else.
fn max_dynamic() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_AUDIO_DYNAMIC")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
            .min(64)
    })
}

guest_fn! {
    fn sc_max_dynamic(_this: *mut Com<SpatialClient>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(max_dynamic());
        S_OK
    }
}

guest_fn! {
    fn sc_format_enumerator(_this: *mut Com<SpatialClient>, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(new_com(vt(&FORMAT_ENUM_VTBL), FormatEnumerator) as *mut c_void);
        S_OK
    }
}

guest_fn! {
    fn sc_max_frames(_this: *mut Com<SpatialClient>, format: *const WaveFormatEx, out: *mut u32) -> Hresult {
        if out.is_null() || format.is_null() {
            return E_POINTER;
        }
        if !is_object_format(format) {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        out.write_unaligned(PERIOD_FRAMES);
        S_OK
    }
}

guest_fn! {
    fn sc_format_supported(_this: *mut Com<SpatialClient>, format: *const WaveFormatEx) -> Hresult {
        if format.is_null() {
            E_POINTER
        } else if is_object_format(format) {
            S_OK
        } else {
            AUDCLNT_E_UNSUPPORTED_FORMAT
        }
    }
}

guest_fn! {
    fn sc_stream_available(_this: *mut Com<SpatialClient>, iid: *const Guid, _info: *const c_void) -> Hresult {
        if same(iid, &IID_ISPATIAL_STREAM) { S_OK } else { E_NOINTERFACE }
    }
}

/// `SpatialAudioObjectRenderStreamActivationParams`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StreamParams {
    pub object_format: *const WaveFormatEx,
    pub static_mask: u32,
    pub min_dynamic: u32,
    pub max_dynamic: u32,
    pub category: u32,
    pub event: u64,
    pub notify: *mut c_void,
}

guest_fn! {
    /// `params` is a PROPVARIANT holding a VT_BLOB with the activation parameters.
    fn sc_activate_stream(_this: *mut Com<SpatialClient>, params: *const u8, iid: *const Guid, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(std::ptr::null_mut());
        if params.is_null() || iid.is_null() {
            return E_POINTER;
        }
        if !same(iid, &IID_ISPATIAL_STREAM) && !same(iid, &IID_ISPATIAL_STREAM_BASE) {
            return E_NOINTERFACE;
        }
        let vt_tag = (params as *const u16).read_unaligned();
        let size = (params.add(8) as *const u32).read_unaligned();
        let blob = (params.add(16) as *const *const StreamParams).read_unaligned();
        if vt_tag != VT_BLOB || (size as usize) < size_of::<StreamParams>() || blob.is_null() {
            return E_INVALIDARG;
        }
        let p = blob.read_unaligned();
        if p.static_mask & !(ALL_STATIC | AUDIO_OBJECT_DYNAMIC) != 0 || p.min_dynamic > p.max_dynamic || p.event == 0 {
            return E_INVALIDARG;
        }
        if !is_object_format(p.object_format) {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        activate_stream(&p, max_dynamic(), out)
    }
}

vtable!(SPATIAL_CLIENT_VTBL:
    sc_qi, sc_add, sc_rel, sc_static_position, sc_native_mask, sc_max_dynamic, sc_format_enumerator, sc_max_frames,
    sc_format_supported, sc_stream_available, sc_activate_stream);

guest_fn! {
    fn fe_count(_this: *mut Com<FormatEnumerator>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(1);
        S_OK
    }
}

guest_fn! {
    /// The format stays ours (the caller must not free it), as the interface documents.
    fn fe_format(_this: *mut Com<FormatEnumerator>, index: u32, out: *mut *const WaveFormatEx) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        if index != 0 {
            out.write_unaligned(std::ptr::null());
            return E_INVALIDARG;
        }
        out.write_unaligned(&raw const OBJECT_FORMAT);
        S_OK
    }
}

vtable!(FORMAT_ENUM_VTBL: fe_qi, fe_add, fe_rel, fe_count, fe_format);

// ---------------------------------------------------------------------------------------------
// Mixing to stereo
// ---------------------------------------------------------------------------------------------

/// Left and right gain of a point source at `p` (x right, y up, -z forward): constant
/// power between the two outputs by the lateral angle, front and back alike, with 30
/// degrees or more to a side being that side alone. A source with no lateral place
/// (the origin, straight above) is in the middle.
pub fn stereo_gains(p: [f32; 3]) -> (f32, f32) {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, FRAC_PI_6};
    let across = (p[0] * p[0] + p[2] * p[2]).sqrt();
    if !(across > 0.0 && across.is_finite()) {
        return (FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    }
    let lateral = (p[0] / across).clamp(-1.0, 1.0).asin();
    let pan = lateral / FRAC_PI_6;
    if pan <= -1.0 {
        (1.0, 0.0)
    } else if pan >= 1.0 {
        (0.0, 1.0)
    } else {
        let angle = (pan + 1.0) * FRAC_PI_4;
        (angle.cos(), angle.sin())
    }
}

/// The gains of a static object: its speaker's place, and 3 dB down for every speaker
/// but the front three.
fn static_gains(kind: u32) -> (f32, f32) {
    let place = STATIC_OBJECTS
        .iter()
        .find(|o| o.0 == kind)
        .map_or([0.0; 3], |o| o.1);
    let (l, r) = stereo_gains(place);
    let level = if matches!(kind, 0x2 | 0x4 | 0x8) {
        1.0
    } else {
        std::f32::consts::FRAC_1_SQRT_2
    };
    (l * level, r * level)
}

const STATIC_NAMES: [&str; 17] = [
    "FrontLeft",
    "FrontRight",
    "FrontCenter",
    "LowFrequency",
    "SideLeft",
    "SideRight",
    "BackLeft",
    "BackRight",
    "TopFrontLeft",
    "TopFrontRight",
    "TopBackLeft",
    "TopBackRight",
    "BottomFrontLeft",
    "BottomFrontRight",
    "BottomBackLeft",
    "BottomBackRight",
    "BackCenter",
];

/// The object types of a mask, by name.
fn kind_names(mask: u32) -> String {
    let mut names: Vec<&str> = Vec::new();
    if mask & AUDIO_OBJECT_DYNAMIC != 0 {
        names.push("Dynamic");
    }
    names.extend(
        STATIC_OBJECTS
            .iter()
            .zip(STATIC_NAMES)
            .filter(|(o, _)| mask & o.0 != 0)
            .map(|(_, n)| n),
    );
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(" ")
    }
}

// ---------------------------------------------------------------------------------------------
// ISpatialAudioObjectRenderStream and ISpatialAudioObject
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct StreamState {
    /// Between BeginUpdatingAudioObjects and EndUpdatingAudioObjects.
    updating: bool,
    /// Activated objects; they live as long as the stream.
    objects: Vec<*mut Com<Object>>,
    /// Periods the title has rendered, and frames it handed over.
    updates: u64,
    frames: u64,
}
// Raw object pointers are only touched under the stream's mutex.
unsafe impl Send for StreamState {}

pub struct Stream {
    /// The stream as the output device sees it: the queue of mixed frames and the
    /// title's period event.
    source: Arc<Source>,
    static_mask: u32,
    /// Dynamic objects the stream was granted.
    dynamic: u32,
    /// For the log: streams are numbered as they are made.
    number: u32,
    state: Mutex<StreamState>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        audio_out::output().remove_source(&self.source);
        for &o in &self.state.lock().unwrap().objects {
            unsafe { drop(Box::from_raw(o)) };
        }
    }
}

/// What an object's buffer holds until the title writes it: a value far below anything
/// audible (-598 dBFS) that tells a buffer the title filled, with silence if need be,
/// from one it only fetched. Harmless if it is left in or added to.
const UNWRITTEN: f32 = f32::from_bits(0x0DEA_D5A7);

pub struct Object {
    kind: u32,
    /// The title released it or ended its stream of audio: it gets no more buffers.
    active: AtomicBool,
    /// This period's audio, `PERIOD_FRAMES` mono float samples, [`UNWRITTEN`] when fetched.
    buffer: Box<[f32]>,
    /// GetBuffer was called in the current update.
    fetched: AtomicBool,
    /// Frames of this period's buffer that count (fewer after SetEndOfStream).
    valid: AtomicU32,
    /// The amplitude multiplier (bits of an f32), 1 until the title sets one.
    volume: AtomicU32,
    /// Where a dynamic object is (bits of f32s; the origin until the title says).
    place: [AtomicU32; 3],
}

impl Object {
    fn new(kind: u32) -> Object {
        Object {
            kind,
            active: AtomicBool::new(true),
            buffer: vec![0.0f32; PERIOD_FRAMES as usize].into_boxed_slice(),
            fetched: AtomicBool::new(false),
            valid: AtomicU32::new(PERIOD_FRAMES),
            volume: AtomicU32::new(1.0f32.to_bits()),
            place: [const { AtomicU32::new(0) }; 3],
        }
    }

    /// Left and right gain for this period, volume included.
    fn gains(&self) -> (f32, f32) {
        let (l, r) = if self.kind == AUDIO_OBJECT_DYNAMIC {
            stereo_gains(std::array::from_fn(|i| {
                f32::from_bits(self.place[i].load(Ordering::Relaxed))
            }))
        } else {
            static_gains(self.kind)
        };
        let volume = f32::from_bits(self.volume.load(Ordering::Relaxed));
        (l * volume, r * volume)
    }
}

static STREAMS: AtomicU32 = AtomicU32::new(0);

/// `XH_AUDIO_PERIODS=1`: a line for every period the title renders (a hundred a second).
fn debug_periods() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_AUDIO_PERIODS").is_ok_and(|v| v == "1"))
}

/// Makes the stream `params` describe on an endpoint that offers `endpoint_dynamic`
/// dynamic objects (the parameters have been checked).
unsafe fn activate_stream(
    p: &StreamParams,
    endpoint_dynamic: u32,
    out: *mut *mut c_void,
) -> Hresult {
    if p.min_dynamic > endpoint_dynamic {
        return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
    }
    let Some(source) = audio_out::output().add_source(p.event) else {
        eprintln!(
            "[xhost] audio endpoint: more render streams than the output mixes; this one is refused"
        );
        return E_OUTOFMEMORY;
    };
    audio_out::start_device();
    let dynamic = p.max_dynamic.min(endpoint_dynamic);
    let number = STREAMS.fetch_add(1, Ordering::SeqCst) + 1;
    eprintln!(
        "[xhost] audio endpoint: render stream {number}: static objects {:#x} ({}), dynamic objects asked {}..{} granted {dynamic}, category {}",
        p.static_mask,
        kind_names(p.static_mask & ALL_STATIC),
        p.min_dynamic,
        p.max_dynamic,
        p.category,
    );
    let stream = Stream {
        source,
        static_mask: p.static_mask & ALL_STATIC,
        dynamic,
        number,
        state: Mutex::new(StreamState::default()),
    };
    unsafe { out.write_unaligned(new_com(vt(&STREAM_VTBL), stream) as *mut c_void) };
    S_OK
}

unknown!(
    st_qi,
    st_add,
    st_rel,
    Stream,
    [IID_ISPATIAL_STREAM, IID_ISPATIAL_STREAM_BASE]
);

/// Dynamic objects the stream can still activate.
unsafe fn free_dynamic(s: &Stream, st: &StreamState) -> u32 {
    let active = st
        .objects
        .iter()
        .filter(|&&o| unsafe {
            (*o).data.kind == AUDIO_OBJECT_DYNAMIC && (*o).data.active.load(Ordering::SeqCst)
        })
        .count() as u32;
    s.dynamic.saturating_sub(active)
}

guest_fn! {
    fn st_available_dynamic(this: *mut Com<Stream>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        let s = &(*this).data;
        out.write_unaligned(free_dynamic(s, &s.state.lock().unwrap()));
        S_OK
    }
}

guest_fn! {
    fn st_get_service(_this: *mut Com<Stream>, _iid: *const Guid, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(std::ptr::null_mut());
        E_NOINTERFACE
    }
}

guest_fn! {
    /// From now on the stream's event is signalled whenever the device needs a period.
    fn st_start(this: *mut Com<Stream>) -> Hresult {
        let s = &(*this).data;
        if !s.source.started() {
            eprintln!("[xhost] audio endpoint: render stream {} started", s.number);
        }
        audio_out::output().start(&s.source);
        S_OK
    }
}

guest_fn! {
    fn st_stop(this: *mut Com<Stream>) -> Hresult {
        let s = &(*this).data;
        if s.source.started() {
            eprintln!("[xhost] audio endpoint: render stream {} stopped", s.number);
        }
        audio_out::output().stop(&s.source, false);
        S_OK
    }
}

guest_fn! {
    /// Only a stopped stream can be reset; its objects are deactivated and what it had
    /// queued for the device is dropped.
    fn st_reset(this: *mut Com<Stream>) -> Hresult {
        let s = &(*this).data;
        if s.source.started() {
            return SPTLAUDCLNT_E_STREAM_NOT_STOPPED;
        }
        audio_out::output().stop(&s.source, true);
        let mut st = s.state.lock().unwrap();
        st.updating = false;
        for &o in &st.objects {
            (*o).data.active.store(false, Ordering::SeqCst);
        }
        S_OK
    }
}

guest_fn! {
    fn st_begin(this: *mut Com<Stream>, dynamic: *mut u32, frames: *mut u32) -> Hresult {
        if dynamic.is_null() || frames.is_null() {
            return E_POINTER;
        }
        let s = &(*this).data;
        let mut st = s.state.lock().unwrap();
        if st.updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        st.updating = true;
        for &o in &st.objects {
            (*o).data.fetched.store(false, Ordering::SeqCst);
        }
        dynamic.write_unaligned(free_dynamic(s, &st));
        frames.write_unaligned(PERIOD_FRAMES);
        S_OK
    }
}

guest_fn! {
    /// Takes the period's audio: every buffer the title fetched in this update is mixed
    /// to stereo by its object's place and volume, and the period is queued for the
    /// device (silence if no buffer was fetched: the period still passes).
    fn st_end(this: *mut Com<Stream>) -> Hresult {
        let s = &(*this).data;
        let mut st = s.state.lock().unwrap();
        if !st.updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        st.updating = false;
        st.updates += 1;
        if st.updates == 1 {
            // (`XH_QOS_SPLIT`: this thread never goes below the utility class.)
            crate::services::thread::mark_audio_current();
            eprintln!(
                "[xhost] audio endpoint: render stream {}: the title renders on thread {:#x} (priority {})",
                s.number,
                crate::teb::current_thread_id(),
                crate::services::thread::current_priority()
            );
        }
        let mut mix = [0.0f32; PERIOD_FRAMES as usize * 2];
        let (mut fetched, mut written) = (0u64, 0u64);
        for &o in &st.objects {
            let o = &(*o).data;
            if !o.fetched.load(Ordering::SeqCst) {
                continue;
            }
            fetched += 1;
            let valid = (o.valid.swap(PERIOD_FRAMES, Ordering::SeqCst) as usize).min(o.buffer.len());
            if o.buffer.iter().all(|v| v.to_bits() == UNWRITTEN.to_bits()) {
                continue;
            }
            written += 1;
            let (l, r) = o.gains();
            for (frame, &v) in mix.chunks_exact_mut(2).zip(&o.buffer[..valid]) {
                frame[0] += v * l;
                frame[1] += v * r;
            }
        }
        // Buffers fetched and none written: the title has no audio ready for this period
        // (its mixer is behind). The period is not queued as silence; it is asked for
        // again in a moment.
        let not_ready = fetched != 0 && written == 0;
        if !not_ready {
            st.frames += fetched * PERIOD_FRAMES as u64;
        }
        if debug_periods() {
            // What each period was and how long after the one before it came.
            static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
            let now = std::time::Instant::now();
            let since = LAST.lock().unwrap().replace(now).map_or(0.0, |t| (now - t).as_secs_f64() * 1000.0);
            let peak = mix.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let zeros_at_end = mix.iter().rev().take_while(|v| **v == 0.0).count() / 2;
            eprintln!("[xhost] audio period: stream {} update {} after {since:.2} ms, {fetched} buffers, {written} written, peak {peak:.4}, {zeros_at_end} zero frames at its end, {} queued", s.number, st.updates, s.source.queued());
        }
        drop(st);
        if not_ready {
            audio_out::output().not_ready(&s.source);
        } else {
            audio_out::output().deliver(&s.source, &mix);
        }
        S_OK
    }
}

guest_fn! {
    fn st_activate_object(this: *mut Com<Stream>, kind: u32, out: *mut *mut c_void) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned(std::ptr::null_mut());
        let s = &(*this).data;
        let mut st = s.state.lock().unwrap();
        if kind == AUDIO_OBJECT_DYNAMIC {
            if free_dynamic(s, &st) == 0 {
                return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
            }
            // A dynamic object the title has let go is handed out again, as new.
            if let Some(&o) = st.objects.iter().find(|&&o| (*o).data.kind == kind && !(*o).data.active.load(Ordering::SeqCst)) {
                (*o).data = Object::new(kind);
                (*o).refs.store(1, Ordering::SeqCst);
                out.write_unaligned(o as *mut c_void);
                return S_OK;
            }
        } else {
            if !STATIC_OBJECTS.iter().any(|o| o.0 == kind) {
                return E_INVALIDARG;
            }
            if s.static_mask & kind == 0 {
                return SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE;
            }
            if let Some(&o) = st.objects.iter().find(|&&o| (*o).data.kind == kind) {
                if (*o).data.active.swap(true, Ordering::SeqCst) {
                    return SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE;
                }
                // Activated again after its release or end of stream.
                (*o).refs.store(1, Ordering::SeqCst);
                (*o).data.fetched.store(false, Ordering::SeqCst);
                out.write_unaligned(o as *mut c_void);
                return S_OK;
            }
        }
        let o = new_com(vt(&OBJECT_VTBL), Object::new(kind));
        let (l, r) = (*o).data.gains();
        eprintln!("[xhost] audio endpoint: render stream {}: object {} (to the left output at {l:.3}, to the right at {r:.3})", s.number, kind_names(kind));
        st.objects.push(o);
        out.write_unaligned(o as *mut c_void);
        S_OK
    }
}

vtable!(STREAM_VTBL:
    st_qi, st_add, st_rel, st_available_dynamic, st_get_service, st_start, st_stop, st_reset, st_begin, st_end,
    st_activate_object);

guest_fn! {
    fn ob_qi(this: *mut Com<Object>, iid: *const Guid, out: *mut *mut c_void) -> Hresult {
        query(this, iid, out, &[&IID_ISPATIAL_OBJECT, &IID_ISPATIAL_OBJECT_BASE])
    }
}
guest_fn! { fn ob_add(this: *mut Com<Object>) -> u32 { add_ref(this) } }

guest_fn! {
    /// The stream owns the object's memory; the last release only deactivates it.
    fn ob_rel(this: *mut Com<Object>) -> u32 {
        let left = (*this).refs.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
        if left == 0 {
            (*this).data.active.store(false, Ordering::SeqCst);
        }
        left
    }
}

guest_fn! {
    /// The buffer for this period: silence until the title writes it, valid until
    /// EndUpdatingAudioObjects.
    fn ob_get_buffer(this: *mut Com<Object>, buffer: *mut *mut u8, len: *mut u32) -> Hresult {
        if buffer.is_null() || len.is_null() {
            return E_POINTER;
        }
        let o = &mut (*this).data;
        if !o.active.load(Ordering::SeqCst) {
            buffer.write_unaligned(std::ptr::null_mut());
            len.write_unaligned(0);
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        if !o.fetched.swap(true, Ordering::SeqCst) {
            o.buffer.fill(UNWRITTEN);
        }
        buffer.write_unaligned(o.buffer.as_mut_ptr() as *mut u8);
        len.write_unaligned(PERIOD_FRAMES * 4);
        S_OK
    }
}

guest_fn! {
    /// The object's audio ends `frames` frames into this period's buffer.
    fn ob_end_of_stream(this: *mut Com<Object>, frames: u32) -> Hresult {
        if frames > PERIOD_FRAMES {
            return E_INVALIDARG;
        }
        (*this).data.valid.store(frames, Ordering::SeqCst);
        (*this).data.active.store(false, Ordering::SeqCst);
        S_OK
    }
}

guest_fn! {
    fn ob_is_active(this: *mut Com<Object>, out: *mut i32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned((*this).data.active.load(Ordering::SeqCst) as i32);
        S_OK
    }
}

guest_fn! {
    fn ob_type(this: *mut Com<Object>, out: *mut u32) -> Hresult {
        if out.is_null() {
            return E_POINTER;
        }
        out.write_unaligned((*this).data.kind);
        S_OK
    }
}

const SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED: Hresult = 0x8889_0104_u32 as i32;

guest_fn! {
    /// A place belongs to a dynamic object; a static one is where its speaker is.
    fn ob_set_position(this: *mut Com<Object>, x: f32, y: f32, z: f32) -> Hresult {
        let o = &(*this).data;
        if o.kind != AUDIO_OBJECT_DYNAMIC {
            return SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED;
        }
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return E_INVALIDARG;
        }
        for (place, v) in o.place.iter().zip([x, y, z]) {
            place.store(v.to_bits(), Ordering::Relaxed);
        }
        S_OK
    }
}

guest_fn! {
    /// The amplitude multiplier of the object's audio, kept until it is set again.
    fn ob_set_volume(this: *mut Com<Object>, volume: f32) -> Hresult {
        if !(volume.is_finite() && volume >= 0.0) {
            return E_INVALIDARG;
        }
        (*this).data.volume.store(volume.to_bits(), Ordering::Relaxed);
        S_OK
    }
}

vtable!(OBJECT_VTBL: ob_qi, ob_add, ob_rel, ob_get_buffer, ob_end_of_stream, ob_is_active, ob_type, ob_set_position, ob_set_volume);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::sync::{CreateEventA, WaitForSingleObject};
    use crate::teb;

    /// Method `index` of a COM object, as the guest calls it.
    unsafe fn method(obj: *mut c_void, index: usize) -> usize {
        unsafe { *(*(obj as *const *const usize)).add(index) }
    }
    unsafe fn call1(obj: *mut c_void, index: usize) -> Hresult {
        unsafe { crate::cpu::call1(method(obj, index), obj as u64) as Hresult }
    }
    unsafe fn call2(obj: *mut c_void, index: usize, a: u64) -> Hresult {
        unsafe { crate::cpu::call2(method(obj, index), obj as u64, a) as Hresult }
    }
    unsafe fn call3(obj: *mut c_void, index: usize, a: u64, b: u64) -> Hresult {
        unsafe { crate::cpu::call3(method(obj, index), obj as u64, a, b) as Hresult }
    }
    unsafe fn call4(obj: *mut c_void, index: usize, a: u64, b: u64, c: u64) -> Hresult {
        unsafe { crate::cpu::call4(method(obj, index), obj as u64, a, b, c) as Hresult }
    }
    unsafe fn call5(obj: *mut c_void, index: usize, a: u64, b: u64, c: u64, d: u64) -> Hresult {
        unsafe { crate::cpu::call5(method(obj, index), obj as u64, a, b, c, d) as Hresult }
    }
    const RELEASE: usize = 2;
    fn p<T>(v: &mut T) -> u64 {
        v as *mut T as u64
    }

    /// The default endpoint, reached the way the game does it (game+0x43aea20).
    unsafe fn default_device() -> (*mut c_void, *mut c_void) {
        unsafe {
            let e = create_enumerator();
            let mut dev = std::ptr::null_mut::<c_void>();
            assert_eq!(call4(e, 4, 0, 0, p(&mut dev)), S_OK);
            assert!(!dev.is_null());
            (e, dev)
        }
    }

    #[test]
    fn enumerator_lists_one_active_render_endpoint() {
        unsafe {
            let e = create_enumerator();
            assert_eq!(
                call2(e, 6, 0x1000),
                S_OK,
                "RegisterEndpointNotificationCallback"
            );
            let mut coll = std::ptr::null_mut::<c_void>();
            assert_eq!(
                call4(e, 3, 0, 1, p(&mut coll)),
                S_OK,
                "EnumAudioEndpoints(eRender, ACTIVE)"
            );
            let mut n = 99u32;
            assert_eq!(call2(coll, 3, p(&mut n)), S_OK);
            assert_eq!(n, 1);
            let mut dev = std::ptr::null_mut::<c_void>();
            assert_eq!(call3(coll, 4, 0, p(&mut dev)), S_OK);
            assert_eq!(call3(coll, 4, 1, p(&mut dev)), E_INVALIDARG);
            assert_eq!(call1(coll, RELEASE), 0);

            // Capture endpoints: an empty collection, and no default device.
            assert_eq!(call4(e, 3, 1, 1, p(&mut coll)), S_OK);
            assert_eq!(call2(coll, 3, p(&mut n)), S_OK);
            assert_eq!(n, 0);
            call1(coll, RELEASE);
            let mut none = 1usize as *mut c_void;
            assert_eq!(call4(e, 4, 1, 0, p(&mut none)), E_NOTFOUND);
            assert!(none.is_null());
            assert_eq!(
                call4(e, 3, 0, 0, p(&mut coll)),
                E_INVALIDARG,
                "empty state mask"
            );

            // Unknown interface: E_NOINTERFACE and a null pointer; IUnknown works.
            let mut q = 1usize as *mut c_void;
            assert_eq!(
                call3(e, 0, &IID_IMM_DEVICE as *const Guid as u64, p(&mut q)),
                E_NOINTERFACE
            );
            assert!(q.is_null());
            assert_eq!(
                call3(e, 0, &IID_IUNKNOWN as *const Guid as u64, p(&mut q)),
                S_OK
            );
            assert_eq!(q, e);
            assert_eq!(call1(e, RELEASE), 1);
            assert_eq!(call2(e, 7, 0x1000), S_OK);
            assert_eq!(call1(e, RELEASE), 0);
        }
    }

    #[test]
    fn device_properties_id_and_mix_format() {
        unsafe {
            let (e, dev) = default_device();
            let mut id = std::ptr::null_mut::<u16>();
            assert_eq!(call2(dev, 5, p(&mut id)), S_OK);
            let mut n = 0;
            while *id.add(n) != 0 {
                n += 1;
            }
            assert_eq!(
                String::from_utf16_lossy(std::slice::from_raw_parts(id, n)),
                DEVICE_ID
            );
            // The same id opens the same device.
            let mut again = std::ptr::null_mut::<c_void>();
            assert_eq!(call3(e, 5, id as u64, p(&mut again)), S_OK);
            call1(again, RELEASE);
            libc::free(id as *mut libc::c_void);

            let mut store = std::ptr::null_mut::<c_void>();
            assert_eq!(call3(dev, 4, 0, p(&mut store)), S_OK);
            let key = PropertyKey {
                fmtid: PKEY_AUDIO_ENDPOINT_FMTID,
                pid: 0,
            };
            let mut pv = [0xFFu8; 24];
            assert_eq!(
                call3(
                    store,
                    5,
                    &key as *const PropertyKey as u64,
                    pv.as_mut_ptr() as u64
                ),
                S_OK
            );
            assert_eq!(u16::from_le_bytes([pv[0], pv[1]]), VT_UI4);
            assert_eq!(
                u32::from_le_bytes(pv[8..12].try_into().unwrap()),
                FORM_FACTOR_SPEAKERS
            );
            let other = PropertyKey {
                fmtid: IID_IMM_DEVICE,
                pid: 2,
            };
            assert_eq!(
                call3(
                    store,
                    5,
                    &other as *const PropertyKey as u64,
                    pv.as_mut_ptr() as u64
                ),
                S_OK
            );
            assert_eq!(
                u16::from_le_bytes([pv[0], pv[1]]),
                0,
                "VT_EMPTY for a property the store lacks"
            );
            call1(store, RELEASE);

            let mut client = std::ptr::null_mut::<c_void>();
            assert_eq!(
                call5(
                    dev,
                    3,
                    &IID_IAUDIO_CLIENT as *const Guid as u64,
                    1,
                    0,
                    p(&mut client)
                ),
                S_OK
            );
            let mut fmt = std::ptr::null_mut::<WaveFormatEx>();
            assert_eq!(call2(client, 8, p(&mut fmt)), S_OK);
            let f = fmt.read_unaligned();
            assert_eq!(
                (
                    f.format_tag,
                    f.channels,
                    f.samples_per_sec,
                    f.bits_per_sample,
                    f.cb_size
                ),
                (0xFFFE, 2, 48_000, 32, 22)
            );
            assert_eq!((f.block_align, f.avg_bytes_per_sec), (8, 48_000 * 8));
            libc::free(fmt as *mut libc::c_void);
            assert_eq!(
                call1(client, 10),
                E_NOTIMPL,
                "IAudioClient::Start is not provided"
            );
            call1(client, RELEASE);

            let mut q = 1usize as *mut c_void;
            assert_eq!(
                call5(
                    dev,
                    3,
                    &IID_IPROPERTY_STORE as *const Guid as u64,
                    1,
                    0,
                    p(&mut q)
                ),
                E_NOINTERFACE
            );
            assert!(q.is_null());
            call1(dev, RELEASE);
            call1(e, RELEASE);
        }
    }

    /// A PROPVARIANT (VT_BLOB) around the stream parameters, as the game builds it.
    fn blob(params: &StreamParams) -> [u64; 3] {
        [
            VT_BLOB as u64,
            size_of::<StreamParams>() as u64,
            params as *const StreamParams as u64,
        ]
    }

    unsafe fn spatial_client() -> (*mut c_void, *const WaveFormatEx) {
        unsafe {
            let (e, dev) = default_device();
            let mut client = std::ptr::null_mut::<c_void>();
            assert_eq!(
                call5(
                    dev,
                    3,
                    &IID_ISPATIAL_AUDIO_CLIENT as *const Guid as u64,
                    1,
                    0,
                    p(&mut client)
                ),
                S_OK
            );
            call1(dev, RELEASE);
            call1(e, RELEASE);
            let mut fe = std::ptr::null_mut::<c_void>();
            assert_eq!(call2(client, 6, p(&mut fe)), S_OK);
            let mut n = 0u32;
            assert_eq!(call2(fe, 3, p(&mut n)), S_OK);
            assert_eq!(n, 1);
            let mut fmt = std::ptr::null::<WaveFormatEx>();
            assert_eq!(call3(fe, 4, 0, p(&mut fmt)), S_OK);
            let mut none = fmt;
            assert_eq!(call3(fe, 4, 1, p(&mut none)), E_INVALIDARG);
            assert!(none.is_null());
            call1(fe, RELEASE);
            (client, fmt)
        }
    }

    #[test]
    fn spatial_client_formats_and_positions() {
        unsafe {
            let (client, fmt) = spatial_client();
            let f = fmt.read_unaligned();
            assert_eq!(
                (
                    f.format_tag,
                    f.channels,
                    f.samples_per_sec,
                    f.bits_per_sample,
                    f.block_align
                ),
                (3, 1, 48_000, 32, 4)
            );
            assert_eq!(
                call2(client, 8, fmt as u64),
                S_OK,
                "IsAudioObjectFormatSupported"
            );
            let mut stereo = f;
            stereo.channels = 2;
            assert_eq!(
                call2(client, 8, &stereo as *const WaveFormatEx as u64),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );
            let mut frames = 0u32;
            assert_eq!(call3(client, 7, fmt as u64, p(&mut frames)), S_OK);
            assert_eq!(frames, 480);
            let mut dynamic = 9u32;
            assert_eq!(call2(client, 5, p(&mut dynamic)), S_OK);
            assert_eq!(dynamic, 0);

            let (mut x, mut y, mut z) = (9.0f32, 9.0f32, 9.0f32);
            assert_eq!(
                call5(client, 3, 0x2, p(&mut x), p(&mut y), p(&mut z)),
                S_OK,
                "front left"
            );
            assert_eq!((x, y, z), (-1.0, 0.0, -1.0));
            assert_eq!(
                call5(client, 3, 0x1000, p(&mut x), p(&mut y), p(&mut z)),
                S_OK,
                "top back right"
            );
            assert_eq!((x, y, z), (1.0, 1.0, 1.0));
            assert_eq!(
                call5(client, 3, 0x6, p(&mut x), p(&mut y), p(&mut z)),
                E_INVALIDARG,
                "two types at once"
            );
            assert_eq!(
                call5(client, 3, 1, p(&mut x), p(&mut y), p(&mut z)),
                E_INVALIDARG,
                "dynamic has no position"
            );
            call1(client, RELEASE);
        }
    }

    #[test]
    fn stream_activation_checks_its_parameters() {
        unsafe {
            teb::setup_thread();
            let (client, fmt) = spatial_client();
            let event = CreateEventA(0, 0, 0, std::ptr::null());
            let iid = &IID_ISPATIAL_STREAM as *const Guid as u64;
            let mut stream = 1usize as *mut c_void;
            let good = StreamParams {
                object_format: fmt,
                static_mask: 0x6,
                min_dynamic: 0,
                max_dynamic: 0,
                category: 6,
                event,
                notify: std::ptr::null_mut(),
            };

            let mut v = blob(&good);
            v[0] = 19; // not a blob
            assert_eq!(
                call4(client, 10, v.as_ptr() as u64, iid, p(&mut stream)),
                E_INVALIDARG
            );
            assert!(stream.is_null());
            let no_event = StreamParams { event: 0, ..good };
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&no_event).as_ptr() as u64,
                    iid,
                    p(&mut stream)
                ),
                E_INVALIDARG
            );
            let bad_mask = StreamParams {
                static_mask: 0x40000,
                ..good
            };
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&bad_mask).as_ptr() as u64,
                    iid,
                    p(&mut stream)
                ),
                E_INVALIDARG
            );
            let wants_dynamic = StreamParams {
                min_dynamic: 4,
                max_dynamic: 8,
                ..good
            };
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&wants_dynamic).as_ptr() as u64,
                    iid,
                    p(&mut stream)
                ),
                SPTLAUDCLNT_E_NO_MORE_OBJECTS
            );
            let mut stereo = fmt.read_unaligned();
            stereo.channels = 2;
            let bad_format = StreamParams {
                object_format: &stereo,
                ..good
            };
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&bad_format).as_ptr() as u64,
                    iid,
                    p(&mut stream)
                ),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&good).as_ptr() as u64,
                    &IID_IMM_DEVICE as *const Guid as u64,
                    p(&mut stream)
                ),
                E_NOINTERFACE
            );

            assert_eq!(
                call4(client, 10, blob(&good).as_ptr() as u64, iid, p(&mut stream)),
                S_OK
            );
            assert!(!stream.is_null());
            assert_eq!(call1(stream, RELEASE), 0);
            call1(client, RELEASE);
            crate::handles::close(event);
        }
    }

    #[test]
    fn stream_signals_each_period_and_takes_one_buffer_per_object() {
        unsafe {
            teb::setup_thread();
            let (client, fmt) = spatial_client();
            let event = CreateEventA(0, 0, 0, std::ptr::null()); // auto-reset, like the game's
            let params = StreamParams {
                object_format: fmt,
                static_mask: 0x6,
                min_dynamic: 0,
                max_dynamic: 0,
                category: 6,
                event,
                notify: std::ptr::null_mut(),
            };
            let mut stream = std::ptr::null_mut::<c_void>();
            assert_eq!(
                call4(
                    client,
                    10,
                    blob(&params).as_ptr() as u64,
                    &IID_ISPATIAL_STREAM as *const Guid as u64,
                    p(&mut stream)
                ),
                S_OK
            );
            let source = (*(stream as *mut Com<Stream>)).data.source.clone();
            let out = audio_out::output();

            // Not started: the event is left alone.
            out.pace();
            assert_eq!(WaitForSingleObject(event, 0), 258, "no period before Start");
            assert_eq!(call1(stream, 7), S_OK, "Reset of a stopped stream");

            assert_eq!(call1(stream, 5), S_OK, "Start");
            assert_eq!(call1(stream, 7), SPTLAUDCLNT_E_STREAM_NOT_STOPPED);
            // The stream holds nothing for the device yet: the first period is asked for.
            assert_eq!(WaitForSingleObject(event, 0), 0, "period event after Start");
            assert!(source.periods.load(Ordering::Relaxed) >= 1);

            let (mut dynamic, mut frames) = (9u32, 0u32);
            assert_eq!(
                call3(stream, 8, p(&mut dynamic), p(&mut frames)),
                S_OK,
                "BeginUpdatingAudioObjects"
            );
            assert_eq!((dynamic, frames), (0, 480));
            assert_eq!(
                call3(stream, 8, p(&mut dynamic), p(&mut frames)),
                SPTLAUDCLNT_E_OUT_OF_ORDER,
                "Begin twice"
            );

            let mut left = std::ptr::null_mut::<c_void>();
            assert_eq!(
                call3(stream, 10, 0x2, p(&mut left)),
                S_OK,
                "activate front left"
            );
            let mut dup = 1usize as *mut c_void;
            assert_eq!(
                call3(stream, 10, 0x2, p(&mut dup)),
                SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE
            );
            assert!(dup.is_null());
            assert_eq!(
                call3(stream, 10, 0x8, p(&mut dup)),
                SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE,
                "not in the stream's mask"
            );
            assert_eq!(
                call3(stream, 10, 0x1, p(&mut dup)),
                SPTLAUDCLNT_E_NO_MORE_OBJECTS,
                "no dynamic objects"
            );
            assert_eq!(
                call3(stream, 10, 0x6, p(&mut dup)),
                E_INVALIDARG,
                "not a single type"
            );

            let (mut buf, mut len) = (std::ptr::null_mut::<f32>(), 0u32);
            assert_eq!(call3(left, 3, p(&mut buf), p(&mut len)), S_OK, "GetBuffer");
            assert_eq!(len, 480 * 4);
            let samples = std::slice::from_raw_parts_mut(buf, 480);
            assert!(
                samples.iter().all(|&s| s == UNWRITTEN && s.abs() < 1e-29),
                "nothing audible until written"
            );
            samples.fill(0.5);
            // A second GetBuffer in the same update returns the same, still written, buffer.
            let (mut buf2, mut len2) = (std::ptr::null_mut::<f32>(), 0u32);
            assert_eq!(call3(left, 3, p(&mut buf2), p(&mut len2)), S_OK);
            assert_eq!((buf2, len2, *buf2), (buf, len, 0.5));
            let mut kind = 0u32;
            assert_eq!(call2(left, 6, p(&mut kind)), S_OK);
            assert_eq!(kind, 0x2);

            assert_eq!(call1(stream, 9), S_OK, "EndUpdatingAudioObjects");
            assert_eq!(
                call1(stream, 9),
                SPTLAUDCLNT_E_OUT_OF_ORDER,
                "End without Begin"
            );
            {
                let st = (*(stream as *mut Com<Stream>)).data.state.lock().unwrap();
                assert_eq!((st.updates, st.frames), (1, 480));
            }
            // The period is queued for the device, and the next one is asked for.
            assert_eq!(source.queued(), 480);
            assert_eq!(WaitForSingleObject(event, 0), 0);

            // The next period starts unwritten again. The title fetches the buffer and
            // writes nothing (its mixer has no audio ready): nothing is queued, and the
            // period is asked for again a moment later.
            assert_eq!(call3(stream, 8, p(&mut dynamic), p(&mut frames)), S_OK);
            assert_eq!(call3(left, 3, p(&mut buf), p(&mut len)), S_OK);
            assert_eq!(*buf, UNWRITTEN);
            assert_eq!(call1(stream, 9), S_OK);
            assert_eq!(source.queued(), 480);
            assert_eq!(source.not_ready.load(Ordering::Relaxed), 1);
            std::thread::sleep(std::time::Duration::from_millis(5));
            out.pace(); // what the pacing thread does every 2 ms
            assert_eq!(
                WaitForSingleObject(event, 0),
                0,
                "the period is asked for again"
            );
            // Written silence is a period like any other.
            assert_eq!(call3(stream, 8, p(&mut dynamic), p(&mut frames)), S_OK);
            assert_eq!(call3(left, 3, p(&mut buf), p(&mut len)), S_OK);
            std::slice::from_raw_parts_mut(buf, 480).fill(0.0);
            assert_eq!(call1(stream, 9), S_OK);
            assert_eq!(source.queued(), 960);

            // End of stream deactivates the object; it can be activated again.
            let mut active = 0i32;
            assert_eq!(call2(left, 5, p(&mut active)), S_OK);
            assert_eq!(active, 1);
            assert_eq!(call2(left, 4, 0), S_OK, "SetEndOfStream");
            assert_eq!(call2(left, 5, p(&mut active)), S_OK);
            assert_eq!(active, 0);
            assert_eq!(
                call3(left, 3, p(&mut buf), p(&mut len)),
                SPTLAUDCLNT_E_OUT_OF_ORDER
            );
            let mut again = std::ptr::null_mut::<c_void>();
            assert_eq!(call3(stream, 10, 0x2, p(&mut again)), S_OK);
            assert_eq!(again, left);

            // Stop: no further periods are asked for; what is queued stays until a Reset.
            assert_eq!(call1(stream, 6), S_OK, "Stop");
            while WaitForSingleObject(event, 0) == 0 {}
            out.pace();
            assert_eq!(WaitForSingleObject(event, 0), 258);
            assert_eq!(source.queued(), 960);

            // A started stream whose event the title already closed is skipped, not an error.
            assert_eq!(call1(stream, 5), S_OK);
            crate::handles::close(event);
            assert_eq!(call3(stream, 8, p(&mut dynamic), p(&mut frames)), S_OK);
            assert_eq!(
                call1(stream, 9),
                S_OK,
                "a period with no buffer fetched still passes"
            );
            assert_eq!(source.queued(), 1440);

            assert_eq!(call1(stream, RELEASE), 0);
            assert!(!source.started(), "a released stream stops");
            call1(client, RELEASE);
        }
    }

    #[test]
    fn point_sources_are_panned_with_constant_power() {
        use std::f32::consts::FRAC_1_SQRT_2;
        let near =
            |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6;
        // The speakers of a channel bed: left and right alone, the centre in both at
        // -3 dB, surrounds and heights to their side at -3 dB, low frequency at -6 dB.
        assert_eq!(static_gains(0x2), (1.0, 0.0));
        assert_eq!(static_gains(0x4), (0.0, 1.0));
        assert!(near(static_gains(0x8), (FRAC_1_SQRT_2, FRAC_1_SQRT_2)));
        assert!(near(static_gains(0x10), (0.5, 0.5)));
        assert!(near(static_gains(0x20), (FRAC_1_SQRT_2, 0.0)));
        assert!(near(static_gains(0x100), (0.0, FRAC_1_SQRT_2)));
        assert!(near(static_gains(0x200), (FRAC_1_SQRT_2, 0.0)));
        assert!(near(static_gains(0x20000), (0.5, 0.5)));
        // Dynamic places: straight ahead, behind and at the origin are the middle; 15
        // degrees to the right is three quarters of the way; power is constant.
        assert!(near(
            stereo_gains([0.0, 0.0, -2.0]),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
        ));
        assert!(near(
            stereo_gains([0.0, 0.0, 3.0]),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
        ));
        assert!(near(
            stereo_gains([0.0, 5.0, 0.0]),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
        ));
        let quarter = stereo_gains([15f32.to_radians().sin(), 0.0, -15f32.to_radians().cos()]);
        assert!(
            near(
                quarter,
                (
                    (3.0 * std::f32::consts::FRAC_PI_8).cos(),
                    (3.0 * std::f32::consts::FRAC_PI_8).sin()
                )
            ),
            "{quarter:?}"
        );
        assert_eq!(
            stereo_gains([-4.0, 1.0, 2.0]),
            (1.0, 0.0),
            "well to the left, behind"
        );
        for x in [-0.4f32, -0.1, 0.2, 0.45] {
            let (l, r) = stereo_gains([x, 0.3, -1.0]);
            assert!((l * l + r * r - 1.0).abs() < 1e-6);
        }
        assert_eq!(kind_names(0x6), "FrontLeft FrontRight");
        assert_eq!(kind_names(0x20001), "Dynamic BackCenter");
    }

    #[test]
    fn a_period_is_the_objects_mixed_by_place_and_volume() {
        unsafe {
            teb::setup_thread();
            let (client, fmt) = spatial_client();
            let event = CreateEventA(0, 0, 0, std::ptr::null());
            // A bed of left, right and centre, and two dynamic objects on an endpoint that
            // offers four.
            let params = StreamParams {
                object_format: fmt,
                static_mask: 0xE,
                min_dynamic: 0,
                max_dynamic: 2,
                category: 6,
                event,
                notify: std::ptr::null_mut(),
            };
            let mut stream = std::ptr::null_mut::<c_void>();
            assert_eq!(activate_stream(&params, 4, &mut stream), S_OK);
            let source = (*(stream as *mut Com<Stream>)).data.source.clone();
            let object = |kind: u64| {
                let mut o = std::ptr::null_mut::<c_void>();
                assert_eq!(call3(stream, 10, kind, p(&mut o)), S_OK);
                o
            };
            let fill = |o: *mut c_void, value: f32, frames: usize| {
                let (mut buf, mut len) = (std::ptr::null_mut::<f32>(), 0u32);
                assert_eq!(call3(o, 3, p(&mut buf), p(&mut len)), S_OK);
                std::slice::from_raw_parts_mut(buf, frames).fill(value);
            };
            let (left, right, centre, a, b) = (
                object(0x2),
                object(0x4),
                object(0x8),
                object(0x1),
                object(0x1),
            );
            let mut none = 1usize as *mut c_void;
            assert_eq!(
                call3(stream, 10, 0x1, p(&mut none)),
                SPTLAUDCLNT_E_NO_MORE_OBJECTS,
                "two were granted"
            );
            let mut free = 9u32;
            assert_eq!(call2(stream, 3, p(&mut free)), S_OK);
            assert_eq!(free, 0);

            // Places and volumes: static objects take a volume but no place.
            assert_eq!(
                ob_set_position(left.cast(), 1.0, 0.0, 0.0),
                SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED
            );
            assert_eq!(ob_set_volume(right.cast(), 0.5), S_OK);
            assert_eq!(ob_set_volume(right.cast(), -1.0), E_INVALIDARG);
            assert_eq!(
                ob_set_position(a.cast(), 3.0, 0.0, -1.0),
                S_OK,
                "far to the right"
            );
            assert_eq!(ob_set_position(a.cast(), f32::NAN, 0.0, 0.0), E_INVALIDARG);
            assert_eq!(
                ob_set_volume(b.cast(), 0.25),
                S_OK,
                "at the origin: the middle"
            );

            let (mut dynamic, mut frames) = (9u32, 0u32);
            assert_eq!(call3(stream, 8, p(&mut dynamic), p(&mut frames)), S_OK);
            assert_eq!((dynamic, frames), (0, 480));
            fill(left, 0.5, 480);
            fill(right, 0.5, 480);
            fill(a, 0.125, 480);
            fill(b, 0.5, 480);
            // The centre's audio ends after 100 frames of this period.
            fill(centre, 0.25, 480);
            assert_eq!(call2(centre, 4, 100), S_OK, "SetEndOfStream");
            assert_eq!(call1(stream, 9), S_OK);

            let mut mixed = vec![0.0f32; 960];
            assert_eq!(source_frames(&source, &mut mixed), 480);
            let h = std::f32::consts::FRAC_1_SQRT_2;
            let both = 0.25 * h + 0.5 * 0.25 * h; // the centre, and b in the middle
            let near = |got: f32, want: f32| (got - want).abs() < 1e-6;
            assert!(
                near(mixed[0], 0.5 + both) && near(mixed[1], 0.5 * 0.5 + 0.125 + both),
                "{:?}",
                &mixed[..2]
            );
            let rest = 0.5 * 0.25 * h;
            assert!(
                near(mixed[2 * 100], 0.5 + rest) && near(mixed[2 * 100 + 1], 0.25 + 0.125 + rest),
                "{:?}",
                &mixed[200..202]
            );
            assert!(near(mixed[958], 0.5 + rest));

            // The next period: only the left object is fetched; the centre is gone and a
            // released dynamic object makes room for a new one, which starts afresh.
            assert_eq!(call1(b, RELEASE), 0);
            assert_eq!(call3(stream, 8, p(&mut dynamic), p(&mut frames)), S_OK);
            assert_eq!(dynamic, 1);
            fill(left, -0.5, 480);
            let again = object(0x1);
            assert_eq!(again, b);
            fill(again, 0.5, 480);
            assert_eq!(call1(stream, 9), S_OK);
            assert_eq!(source_frames(&source, &mut mixed), 480);
            assert!(
                near(mixed[0], -0.5 + 0.5 * h) && near(mixed[1], 0.5 * h),
                "{:?}",
                &mixed[..2]
            );

            assert_eq!(call1(stream, RELEASE), 0);
            call1(client, RELEASE);
            crate::handles::close(event);
        }
    }

    /// What a stream has queued for the device, taken the way the device takes it.
    fn source_frames(source: &Arc<Source>, out: &mut [f32]) -> usize {
        source.take_for_test(out)
    }
}
