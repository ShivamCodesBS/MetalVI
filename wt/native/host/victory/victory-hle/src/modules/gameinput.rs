//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3; on macOS GameController.framework, see `gc`); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// The mouse as a pad (right stick and triggers), merged into the keyboard's stand-in.
    fn mouse(&mut self) -> PadState {
        PadState::default()
    }
}

/// `XH_PAD_KEYS` (default on; `0` turns it off): the fuller keyboard map for playing
/// without a pad, on top of `FALLBACK_BUTTONS`: Space and keypad Enter are A, R is X,
/// F is Y (and G the left stick click, which F had), P is Menu, either Shift is the
/// right trigger and either Control the left trigger.
fn play_keys() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| !std::env::var("XH_PAD_KEYS").is_ok_and(|v| v == "0"));
    *ON
}

/// Extra keys of `play_keys` (virtual key, button).
const PLAY_BUTTONS: [(u8, u32); 5] = [
    (0x20, A), // Space
    (b'R', X),
    (b'F', Y),
    (b'G', LEFT_STICK),
    (b'P', MENU),
];

fn fallback(keys: &[KeyState]) -> PadState {
    static MAP: LazyLock<Vec<(u8, Control)>> = LazyLock::new(|| {
        let mut map = default_map(play_keys());
        if let Ok(spec) = std::env::var("XH_KEY_MAP") {
            let skipped = apply_key_map(&mut map, &spec);
            eprintln!(
                "[xhost] input: XH_KEY_MAP applied ({} bindings){}",
                map.len(),
                if skipped.is_empty() {
                    String::new()
                } else {
                    format!("; not understood: {}", skipped.join(", "))
                }
            );
        }
        map
    });
    stand_in(keys, &MAP)
}

/// What a key drives on the stand-in pad: a button, a trigger, or one direction of a stick.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Control {
    Button(u32),
    LeftTrigger,
    RightTrigger,
    LeftX(f32),
    LeftY(f32),
    RightX(f32),
    RightY(f32),
}

/// The names `XH_KEY_MAP` gives the stand-in pad's controls.
const CONTROLS: [(&str, Control); 24] = [
    ("A", Control::Button(A)),
    ("B", Control::Button(B)),
    ("X", Control::Button(X)),
    ("Y", Control::Button(Y)),
    ("LB", Control::Button(LEFT_SHOULDER)),
    ("RB", Control::Button(RIGHT_SHOULDER)),
    ("LT", Control::LeftTrigger),
    ("RT", Control::RightTrigger),
    ("View", Control::Button(VIEW)),
    ("Menu", Control::Button(MENU)),
    ("LS", Control::Button(LEFT_STICK)),
    ("RS", Control::Button(RIGHT_STICK)),
    ("DUp", Control::Button(UP)),
    ("DDown", Control::Button(DOWN)),
    ("DLeft", Control::Button(LEFT)),
    ("DRight", Control::Button(RIGHT)),
    ("MoveUp", Control::LeftY(1.0)),
    ("MoveDown", Control::LeftY(-1.0)),
    ("MoveLeft", Control::LeftX(-1.0)),
    ("MoveRight", Control::LeftX(1.0)),
    ("LookUp", Control::RightY(1.0)),
    ("LookDown", Control::RightY(-1.0)),
    ("LookLeft", Control::RightX(-1.0)),
    ("LookRight", Control::RightX(1.0)),
];

/// Mouse buttons, reported among the keys under their Windows virtual keys while mouse look
/// has the pointer; they drive the stand-in pad only, never the keyboard device.
const VK_MOUSE_LEFT: u8 = 0x01;
const VK_MOUSE_RIGHT: u8 = 0x02;
const VK_MOUSE_MIDDLE: u8 = 0x04;

fn is_mouse_key(vk: u8) -> bool {
    matches!(vk, VK_MOUSE_LEFT | VK_MOUSE_RIGHT | VK_MOUSE_MIDDLE)
}

/// Key names of `XH_KEY_MAP` (case is ignored): letters and digits as themselves, and these.
const KEY_NAMES: [(&str, u8); 35] = [
    ("Space", 0x20),
    ("Enter", 0x0D),
    ("Esc", 0x1B),
    ("Tab", 0x09),
    ("Backspace", 0x08),
    ("Up", 0x26),
    ("Down", 0x28),
    ("Left", 0x25),
    ("Right", 0x27),
    ("LShift", 0xA0),
    ("RShift", 0xA1),
    ("LCtrl", 0xA2),
    ("RCtrl", 0xA3),
    ("LAlt", 0xA4),
    ("RAlt", 0xA5),
    ("Home", 0x24),
    ("End", 0x23),
    ("PageUp", 0x21),
    ("PageDown", 0x22),
    ("Delete", 0x2E),
    ("Minus", 0xBD),
    ("Equals", 0xBB),
    ("Comma", 0xBC),
    ("Period", 0xBE),
    ("Slash", 0xBF),
    ("Semicolon", 0xBA),
    ("Quote", 0xDE),
    ("LBracket", 0xDB),
    ("RBracket", 0xDD),
    ("Backslash", 0xDC),
    ("Grave", 0xC0),
    ("CapsLock", 0x14),
    ("Mouse1", VK_MOUSE_LEFT),
    ("Mouse2", VK_MOUSE_RIGHT),
    ("Mouse3", VK_MOUSE_MIDDLE),
];

fn key_by_name(name: &str) -> Option<u8> {
    let name = name.trim();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0].to_ascii_uppercase());
    }
    if let Some(n) = name
        .strip_prefix(['F', 'f'])
        .and_then(|n| n.parse::<u8>().ok())
        .filter(|n| (1..=12).contains(n))
    {
        return Some(0x6F + n);
    }
    KEY_NAMES
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map(|&(_, vk)| vk)
}

/// The default keys of the stand-in pad (virtual key, control); `play` adds `PLAY_BUTTONS`,
/// the Shift and Control triggers, and makes F the Y button.
fn default_map(play: bool) -> Vec<(u8, Control)> {
    let mut map: Vec<(u8, Control)> = FALLBACK_BUTTONS
        .iter()
        .filter(|&&(vk, bit)| !(play && vk == b'F' && bit == LEFT_STICK))
        .map(|&(vk, bit)| (vk, Control::Button(bit)))
        .collect();
    if play {
        map.extend(
            PLAY_BUTTONS
                .iter()
                .map(|&(vk, bit)| (vk, Control::Button(bit))),
        );
        map.extend([
            (0xA2, Control::LeftTrigger),
            (0xA3, Control::LeftTrigger),
            (0xA0, Control::RightTrigger),
            (0xA1, Control::RightTrigger),
        ]);
    }
    map.extend([
        (b'Z', Control::LeftTrigger),
        (b'C', Control::RightTrigger),
        (b'W', Control::LeftY(1.0)),
        (b'S', Control::LeftY(-1.0)),
        (b'A', Control::LeftX(-1.0)),
        (b'D', Control::LeftX(1.0)),
        (b'I', Control::RightY(1.0)),
        (b'K', Control::RightY(-1.0)),
        (b'J', Control::RightX(-1.0)),
        (b'L', Control::RightX(1.0)),
        (VK_MOUSE_LEFT, Control::RightTrigger),
        (VK_MOUSE_RIGHT, Control::LeftTrigger),
        (VK_MOUSE_MIDDLE, Control::Button(RIGHT_STICK)),
    ]);
    map
}

/// `XH_KEY_MAP=<control>=<key>|<key>;...`: each control named replaces all its keys (none
/// after `=` leaves it without keys); controls not named keep theirs. Controls are the names
/// of `CONTROLS`, keys those of `key_by_name`. Returns the entries it did not understand.
fn apply_key_map(map: &mut Vec<(u8, Control)>, spec: &str) -> Vec<String> {
    let mut skipped = Vec::new();
    for entry in spec
        .split([';', ','])
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        let Some((name, keys)) = entry.split_once(['=', ':']) else {
            skipped.push(entry.to_owned());
            continue;
        };
        let Some(&(_, control)) = CONTROLS
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name.trim()))
        else {
            skipped.push(entry.to_owned());
            continue;
        };
        let keys: Vec<Option<u8>> = keys
            .split(['|', '+', ' '])
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(key_by_name)
            .collect();
        if keys.iter().any(Option::is_none) {
            skipped.push(entry.to_owned());
            continue;
        }
        map.retain(|&(_, c)| c != control);
        map.extend(keys.into_iter().flatten().map(|vk| (vk, control)));
    }
    skipped
}

/// The stand-in pad for the keys held, by `map`.
fn stand_in(keys: &[KeyState], map: &[(u8, Control)]) -> PadState {
    let mut pad = PadState::default();
    for &(vk, control) in map {
        if !keys.iter().any(|k| k.virtual_key == vk) {
            continue;
        }
        match control {
            Control::Button(bit) => pad.buttons |= bit,
            Control::LeftTrigger => pad.left_trigger = 1.0,
            Control::RightTrigger => pad.right_trigger = 1.0,
            Control::LeftX(d) => pad.left_x += d,
            Control::LeftY(d) => pad.left_y += d,
            Control::RightX(d) => pad.right_x += d,
            Control::RightY(d) => pad.right_y += d,
        }
    }
    for axis in [
        &mut pad.left_x,
        &mut pad.left_y,
        &mut pad.right_x,
        &mut pad.right_y,
    ] {
        *axis = axis.clamp(-1.0, 1.0);
    }
    pad
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `VICTORY_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("VICTORY_ONE_PAD").is_none_or(|v| v != "0")
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

use crate::callback::{GuestFn, IntoOpt, guest_callback};
guest_callback!(DeviceCallback, OptDeviceCallback = fn(u64, *mut c_void, *const Device, u64, u32, u32));

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        std::thread::spawn(move || {
            crate::title_thread();
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            (pads, (source.keys(), source.mouse()))
        };
        let events = self.state().poll(&self.devices, self.one_pad, pads, keys);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            // SAFETY: the title's device callback.
            unsafe {
                xh_guest::call!(
                    r.callback.addr(),
                    fn(u64, *mut c_void, *const Device, u64, u32, u32),
                    r.token,
                    r.context as *mut c_void,
                    &self.devices[e.device],
                    e.timestamp,
                    e.current,
                    e.previous,
                )
            };
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        (keys, mouse): (Vec<KeyState>, PadState),
    ) -> Vec<Event> {
        let now = now();
        let stand_in = |keys: &[KeyState]| merged(fallback(keys), mouse);
        let board = |keys: Vec<KeyState>| -> Vec<KeyState> {
            keys.into_iter()
                .filter(|k| !is_mouse_key(k.virtual_key))
                .collect()
        };
        let mut events = std::mem::take(&mut self.pending);
        if one_pad {
            let pad = pads.into_iter().flatten().fold(stand_in(&keys), merged);
            self.update(devices, FALLBACK, Some(Value::Pad(pad)), now, &mut events);
            self.update(
                devices,
                KEYBOARD,
                Some(Value::Keys(board(keys))),
                now,
                &mut events,
            );
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then(|| Value::Pad(stand_in(&keys)));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(
            devices,
            KEYBOARD,
            Some(Value::Keys(board(keys))),
            now,
            &mut events,
        );
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    Box::new(mac::Host::default())
}

/// Controllers on macOS through GameController.framework (Xbox, PlayStation and other
/// pads paired with the Mac), read as the extended gamepad profile.
///
/// Threads: `+[GCController controllers]` and the profile's element values are polled
/// from the hub's poll thread, under the hub's source mutex (Apple documents polling
/// as allowed from any thread; unchecked here). Controller discovery itself runs on
/// the main run loop, which `platform.rs` runs for the window, so a controller shows
/// in the list a moment after it connects; the list is re-read once a second.
/// `shouldMonitorBackgroundEvents` keeps input flowing while the window is not the
/// active application. `XH_CONTROLLER=0` turns all of this off.
#[cfg(target_os = "macos")]
mod gc {
    use std::collections::HashMap;
    use std::ffi::{CStr, c_char};
    use std::ptr::null_mut;
    use std::time::{Duration, Instant};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{class, msg_send, sel};

    use super::*;

    #[link(name = "GameController", kind = "framework")]
    #[link(name = "CoreHaptics", kind = "framework")]
    unsafe extern "C" {
        static GCHapticsLocalityDefault: *const AnyObject;
        static GCHapticsLocalityLeftHandle: *const AnyObject;
        static GCHapticsLocalityRightHandle: *const AnyObject;
        static CHHapticEventTypeHapticContinuous: *const AnyObject;
        static CHHapticEventParameterIDHapticIntensity: *const AnyObject;
        static CHHapticEventParameterIDHapticSharpness: *const AnyObject;
        static CHHapticDynamicParameterIDHapticIntensityControl: *const AnyObject;
    }

    type Obj = Retained<AnyObject>;

    const REFRESH: Duration = Duration::from_secs(1);
    /// Continuous haptic event length (1 hour); restarted transparently if ever elapsed.
    const CONTINUOUS_SECS: f64 = 3600.0;

    /// One CoreHaptics motor (left handle, right handle, or default fallback).
    /// Uses `CHHapticPatternPlayer` (`createPlayerWithPattern:error:`) rather than the
    /// advanced player, which crashes `gamecontrollerd.haptics` on Switch Pro Controllers.
    struct Motor {
        engine: Obj,
        player: Obj,
        running: bool,
        last_level: f32,
    }

    impl Motor {
        fn new(haptics: &AnyObject, locality: *const AnyObject, sharpness: f32) -> Option<Self> {
            if locality.is_null() {
                return None;
            }
            // SAFETY: GCDeviceHaptics.createEngineWithLocality: returns a retained/autoreleased
            // CHHapticEngine or nil when the locality is unavailable.
            let engine: Option<Obj> =
                unsafe { msg_send![haptics, createEngineWithLocality: locality] };
            let engine = engine?;
            let mut err: *mut AnyObject = null_mut();
            let started: Bool = unsafe { msg_send![&*engine, startAndReturnError: &mut err] };
            if !started.as_bool() {
                return None;
            }

            let intensity_param: Option<Obj> = unsafe {
                let alloc: *mut AnyObject = msg_send![class!(CHHapticEventParameter), alloc];
                let raw: *mut AnyObject = msg_send![
                    alloc,
                    initWithParameterID: CHHapticEventParameterIDHapticIntensity,
                    value: 1.0_f32
                ];
                Retained::from_raw(raw)
            };
            let sharpness_param: Option<Obj> = unsafe {
                let alloc: *mut AnyObject = msg_send![class!(CHHapticEventParameter), alloc];
                let raw: *mut AnyObject = msg_send![
                    alloc,
                    initWithParameterID: CHHapticEventParameterIDHapticSharpness,
                    value: sharpness
                ];
                Retained::from_raw(raw)
            };
            let (intensity_param, sharpness_param) = (intensity_param?, sharpness_param?);
            let params_ptrs: [*const AnyObject; 2] = [&*intensity_param, &*sharpness_param];
            let params_arr: Option<Obj> = unsafe {
                msg_send![
                    class!(NSArray),
                    arrayWithObjects: params_ptrs.as_ptr(),
                    count: 2_usize
                ]
            };
            let params_arr = params_arr?;

            let event: Option<Obj> = unsafe {
                let alloc: *mut AnyObject = msg_send![class!(CHHapticEvent), alloc];
                let raw: *mut AnyObject = msg_send![
                    alloc,
                    initWithEventType: CHHapticEventTypeHapticContinuous,
                    parameters: &*params_arr,
                    relativeTime: 0.0_f64,
                    duration: CONTINUOUS_SECS
                ];
                Retained::from_raw(raw)
            };
            let event = event?;
            let event_ptr: *const AnyObject = &*event;
            let events_arr: Option<Obj> = unsafe {
                msg_send![
                    class!(NSArray),
                    arrayWithObjects: &event_ptr,
                    count: 1_usize
                ]
            };
            let empty_arr: Option<Obj> = unsafe { msg_send![class!(NSArray), array] };
            let (events_arr, empty_arr) = (events_arr?, empty_arr?);

            err = null_mut();
            let pattern: Option<Obj> = unsafe {
                let alloc: *mut AnyObject = msg_send![class!(CHHapticPattern), alloc];
                let raw: *mut AnyObject = msg_send![
                    alloc,
                    initWithEvents: &*events_arr,
                    parameters: &*empty_arr,
                    error: &mut err
                ];
                Retained::from_raw(raw)
            };
            let pattern = pattern?;

            err = null_mut();
            let player: Option<Obj> =
                unsafe { msg_send![&*engine, createPlayerWithPattern: &*pattern, error: &mut err] };
            let player = player?;

            Some(Self {
                engine,
                player,
                running: false,
                last_level: 0.0,
            })
        }

        fn send_intensity(&self, level: f32) -> bool {
            let param: Option<Obj> = unsafe {
                let alloc: *mut AnyObject = msg_send![class!(CHHapticDynamicParameter), alloc];
                let raw: *mut AnyObject = msg_send![
                    alloc,
                    initWithParameterID: CHHapticDynamicParameterIDHapticIntensityControl,
                    value: level,
                    relativeTime: 0.0_f64
                ];
                Retained::from_raw(raw)
            };
            let Some(param) = param else { return false };
            let ptr: *const AnyObject = &*param;
            let arr: Option<Obj> =
                unsafe { msg_send![class!(NSArray), arrayWithObjects: &ptr, count: 1_usize] };
            let Some(arr) = arr else { return false };
            let mut err: *mut AnyObject = null_mut();
            let ok: Bool = unsafe {
                msg_send![&*self.player, sendParameters: &*arr, atTime: 0.0_f64, error: &mut err]
            };
            ok.as_bool()
        }

        fn set(&mut self, level: f32) {
            let level = level.clamp(0.0, 1.0);
            let want_on = level > 0.005;
            if want_on == self.running && (level - self.last_level).abs() < 0.01 {
                return;
            }
            if !want_on {
                if self.running {
                    let _ = self.send_intensity(0.0);
                    let mut err: *mut AnyObject = null_mut();
                    let _: Bool =
                        unsafe { msg_send![&*self.player, stopAtTime: 0.0_f64, error: &mut err] };
                    self.running = false;
                }
                self.last_level = 0.0;
                return;
            }

            if !self.running {
                let mut err: *mut AnyObject = null_mut();
                let ok: Bool =
                    unsafe { msg_send![&*self.player, startAtTime: 0.0_f64, error: &mut err] };
                if !ok.as_bool() {
                    // Engine may have been reset by gamecontrollerd; restart and retry once.
                    err = null_mut();
                    let _: Bool =
                        unsafe { msg_send![&*self.engine, startAndReturnError: &mut err] };
                    err = null_mut();
                    let retry: Bool =
                        unsafe { msg_send![&*self.player, startAtTime: 0.0_f64, error: &mut err] };
                    if !retry.as_bool() {
                        return;
                    }
                }
                self.running = true;
            }

            if !self.send_intensity(level) {
                // Retry once after engine restart.
                let mut err: *mut AnyObject = null_mut();
                let _: Bool = unsafe { msg_send![&*self.engine, startAndReturnError: &mut err] };
                err = null_mut();
                let _: Bool =
                    unsafe { msg_send![&*self.player, startAtTime: 0.0_f64, error: &mut err] };
                let _ = self.send_intensity(level);
            }
            self.last_level = level;
        }

        fn stop(&mut self) {
            // (The engine itself stops when it is released with this motor.)
            self.set(0.0);
        }
    }

    struct ControllerHaptics {
        left: Option<Motor>,
        right: Option<Motor>,
        fallback: Option<Motor>,
        unavailable: bool,
    }

    impl ControllerHaptics {
        fn create(controller: &AnyObject) -> Self {
            let haptics: Option<Obj> = unsafe { msg_send![controller, haptics] };
            let Some(haptics) = haptics else {
                return Self {
                    left: None,
                    right: None,
                    fallback: None,
                    unavailable: true,
                };
            };
            let localities: Option<Obj> = unsafe { msg_send![&*haptics, supportedLocalities] };
            let supports = |loc: *const AnyObject| -> bool {
                let Some(set) = &localities else { return false };
                if loc.is_null() {
                    return false;
                }
                let has: Bool = unsafe { msg_send![&**set, containsObject: loc] };
                has.as_bool()
            };

            let left = if supports(unsafe { GCHapticsLocalityLeftHandle }) {
                Motor::new(&haptics, unsafe { GCHapticsLocalityLeftHandle }, 0.15)
            } else {
                None
            };
            let right = if supports(unsafe { GCHapticsLocalityRightHandle }) {
                Motor::new(&haptics, unsafe { GCHapticsLocalityRightHandle }, 0.85)
            } else {
                None
            };

            if left.is_some() || right.is_some() {
                eprintln!(
                    "[xhost] input: haptics active for {} (dual-motor)",
                    name(controller)
                );
                return Self {
                    left,
                    right,
                    fallback: None,
                    unavailable: false,
                };
            }

            let fallback = Motor::new(&haptics, unsafe { GCHapticsLocalityDefault }, 0.35);
            if fallback.is_some() {
                eprintln!(
                    "[xhost] input: haptics active for {} (single-motor)",
                    name(controller)
                );
                Self {
                    left: None,
                    right: None,
                    fallback,
                    unavailable: false,
                }
            } else {
                Self {
                    left: None,
                    right: None,
                    fallback: None,
                    unavailable: true,
                }
            }
        }

        fn set(&mut self, low: f32, high: f32) {
            if self.unavailable {
                return;
            }
            if self.left.is_some() || self.right.is_some() {
                if let Some(m) = &mut self.left {
                    m.set(low);
                }
                if let Some(m) = &mut self.right {
                    m.set(high);
                }
            } else if let Some(m) = &mut self.fallback {
                m.set(low.max(high));
            }
        }

        fn stop(&mut self) {
            if let Some(m) = &mut self.left {
                m.stop();
            }
            if let Some(m) = &mut self.right {
                m.stop();
            }
            if let Some(m) = &mut self.fallback {
                m.stop();
            }
        }
    }

    #[derive(Default)]
    pub(super) struct Pads {
        /// Controllers with an extended gamepad, in the framework's order (host slots).
        list: Vec<Obj>,
        /// Lazily initialized CoreHaptics motors per controller pointer.
        haptics: HashMap<usize, ControllerHaptics>,
        refreshed: Option<Instant>,
        started: bool,
        off: bool,
        rumble_off: bool,
        announced_input: bool,
    }

    // SAFETY: the objects are only touched under the hub's source mutex, and the
    // framework's controller objects may be used from any thread.
    unsafe impl Send for Pads {}

    fn text(string: Option<Obj>) -> String {
        let Some(string) = string else {
            return String::new();
        };
        // SAFETY: an NSString answers UTF8String with a C string it owns.
        let chars: *const c_char = unsafe { msg_send![&*string, UTF8String] };
        if chars.is_null() {
            return String::new();
        }
        // SAFETY: checked non-null; valid while `string` lives.
        unsafe { CStr::from_ptr(chars) }
            .to_string_lossy()
            .into_owned()
    }

    fn name(controller: &AnyObject) -> String {
        // SAFETY: plain property reads.
        let vendor: Option<Obj> = unsafe { msg_send![controller, vendorName] };
        let category: Option<Obj> = unsafe { msg_send![controller, productCategory] };
        format!("{} ({})", text(vendor), text(category))
    }

    fn extended(controller: &AnyObject) -> Option<Obj> {
        // SAFETY: nil for a controller without the profile (a micro gamepad).
        unsafe { msg_send![controller, extendedGamepad] }
    }

    fn analog(button: Option<Obj>) -> f32 {
        let Some(button) = button else { return 0.0 };
        // SAFETY: GCControllerButtonInput.value.
        let value: f32 = unsafe { msg_send![&*button, value] };
        value
    }

    fn pressed(button: Option<Obj>) -> bool {
        let Some(button) = button else { return false };
        // SAFETY: GCControllerButtonInput.isPressed.
        let on: Bool = unsafe { msg_send![&*button, isPressed] };
        on.as_bool()
    }

    /// A direction pad's two axes, up and right positive.
    fn stick(pad: Option<Obj>) -> (f32, f32) {
        let Some(pad) = pad else { return (0.0, 0.0) };
        // SAFETY: GCControllerDirectionPad.xAxis/yAxis, each an axis input with `value`.
        let x: Option<Obj> = unsafe { msg_send![&*pad, xAxis] };
        let y: Option<Obj> = unsafe { msg_send![&*pad, yAxis] };
        let axis = |a: Option<Obj>| {
            let Some(a) = a else { return 0.0 };
            // SAFETY: GCControllerAxisInput.value.
            let value: f32 = unsafe { msg_send![&*a, value] };
            value
        };
        (axis(x), axis(y))
    }

    /// One controller's current state in the title's layout. Menu is Start, "options"
    /// (View on an Xbox pad, Create on a DualSense) is View.
    fn read(controller: &AnyObject) -> Option<PadState> {
        let gamepad = extended(controller)?;
        let g: &AnyObject = &gamepad;
        macro_rules! part {
            ($name:ident) => {{
                // SAFETY: GCExtendedGamepad's element properties (nullable for optional ones).
                let part: Option<Obj> = unsafe { msg_send![g, $name] };
                part
            }};
        }
        let mut buttons = 0;
        for (on, bit) in [
            (pressed(part!(buttonA)), A),
            (pressed(part!(buttonB)), B),
            (pressed(part!(buttonX)), X),
            (pressed(part!(buttonY)), Y),
            (pressed(part!(leftShoulder)), LEFT_SHOULDER),
            (pressed(part!(rightShoulder)), RIGHT_SHOULDER),
            (pressed(part!(buttonMenu)), MENU),
            (pressed(part!(buttonOptions)), VIEW),
            (pressed(part!(leftThumbstickButton)), LEFT_STICK),
            (pressed(part!(rightThumbstickButton)), RIGHT_STICK),
        ] {
            if on {
                buttons |= bit;
            }
        }
        // DualShock 4 / DualSense touchpad click also maps to View.
        let has_touchpad: Bool = unsafe { msg_send![g, respondsToSelector: sel!(touchpadButton)] };
        if has_touchpad.as_bool() && pressed(part!(touchpadButton)) {
            buttons |= VIEW;
        }
        if let Some(dpad) = part!(dpad) {
            let g: &AnyObject = &dpad;
            for (name, bit) in [(0, UP), (1, DOWN), (2, LEFT), (3, RIGHT)] {
                // SAFETY: GCControllerDirectionPad.up/down/left/right, buttons.
                let button: Option<Obj> = unsafe {
                    match name {
                        0 => msg_send![g, up],
                        1 => msg_send![g, down],
                        2 => msg_send![g, left],
                        _ => msg_send![g, right],
                    }
                };
                if pressed(button) {
                    buttons |= bit;
                }
            }
        }
        let (left_x, left_y) = stick(part!(leftThumbstick));
        let (right_x, right_y) = stick(part!(rightThumbstick));
        Some(PadState {
            buttons,
            left_trigger: analog(part!(leftTrigger)),
            right_trigger: analog(part!(rightTrigger)),
            left_x,
            left_y,
            right_x,
            right_y,
        })
    }

    impl Pads {
        fn start(&mut self) {
            self.started = true;
            self.off = std::env::var("XH_CONTROLLER").is_ok_and(|v| v == "0");
            self.rumble_off = std::env::var("XH_RUMBLE").is_ok_and(|v| v == "0");
            if self.off {
                eprintln!("[xhost] input: controllers off (XH_CONTROLLER=0)");
                return;
            }
            let class = class!(GCController);
            // SAFETY: a class property of macOS 11.3 and later; asked first.
            unsafe {
                let has: Bool =
                    msg_send![class, respondsToSelector: sel!(setShouldMonitorBackgroundEvents:)];
                if has.as_bool() {
                    let _: () = msg_send![class, setShouldMonitorBackgroundEvents: Bool::YES];
                }
            }
        }

        /// Re-reads the framework's list of connected controllers; logs changes.
        fn refresh(&mut self) {
            // SAFETY: NSArray of GCController, `count` and `objectAtIndex:`.
            let array: Option<Obj> = unsafe { msg_send![class!(GCController), controllers] };
            let mut now: Vec<Obj> = Vec::new();
            if let Some(array) = array {
                let count: usize = unsafe { msg_send![&*array, count] };
                for i in 0..count {
                    let item: Option<Obj> = unsafe { msg_send![&*array, objectAtIndex: i] };
                    if let Some(item) = item
                        && extended(&item).is_some()
                    {
                        now.push(item);
                    }
                }
            }
            for c in &now {
                if !self
                    .list
                    .iter()
                    .any(|o| Retained::as_ptr(o) == Retained::as_ptr(c))
                {
                    eprintln!("[xhost] input: controller connected: {}", name(c));
                }
            }
            for c in &self.list {
                if !now
                    .iter()
                    .any(|o| Retained::as_ptr(o) == Retained::as_ptr(c))
                {
                    eprintln!("[xhost] input: controller disconnected: {}", name(c));
                    if let Some(mut h) = self.haptics.remove(&(Retained::as_ptr(c) as usize)) {
                        h.stop();
                    }
                }
            }
            self.list = now;
        }

        pub(super) fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            autoreleasepool(|_| {
                if !self.started {
                    self.start();
                }
                if self.off || self.rumble_off {
                    return;
                }
                let Some(controller) = self.list.get(slot) else {
                    return;
                };
                let key = Retained::as_ptr(controller) as usize;
                let haptics = self
                    .haptics
                    .entry(key)
                    .or_insert_with(|| ControllerHaptics::create(controller));
                haptics.set(
                    f32::from(low) / f32::from(u16::MAX),
                    f32::from(high) / f32::from(u16::MAX),
                );
            });
        }

        pub(super) fn pad(&mut self, slot: usize) -> Option<PadState> {
            autoreleasepool(|_| {
                if !self.started {
                    self.start();
                }
                if self.off {
                    return None;
                }
                // Slot 0 comes first in every poll: the list is refreshed there.
                if slot == 0 && self.refreshed.is_none_or(|t| t.elapsed() >= REFRESH) {
                    self.refreshed = Some(Instant::now());
                    self.refresh();
                }
                let state = read(self.list.get(slot)?)?;
                let active = state.buttons != 0
                    || [
                        state.left_trigger,
                        state.right_trigger,
                        state.left_x,
                        state.left_y,
                        state.right_x,
                        state.right_y,
                    ]
                    .iter()
                    .any(|v| v.abs() > 0.25);
                if active && !self.announced_input {
                    self.announced_input = true;
                    eprintln!(
                        "[xhost] input: first controller reading with input (slot {slot}): buttons {:#x}, left {:.2},{:.2}, right {:.2},{:.2}",
                        state.buttons, state.left_x, state.left_y, state.right_x, state.right_y
                    );
                }
                Some(state)
            })
        }
    }
}

/// Mouse look: pointer motion as the right stick (the buttons are keys of the stand-in pad's
/// map, `Mouse1` to `Mouse3`: by default the right trigger, fire; the left trigger, aim; the
/// right stick's click). The stick is the pointer's speed over the last `XH_MOUSE_WINDOW_MS`
/// (default 70: about one or two of the title's frames, which read the stick once each),
/// full at `XH_MOUSE_FULL` points a second (default 1200; lower is more sensitive) divided by
/// `XH_MOUSE_SENS` (default 1; 2 is twice as sensitive), and starts
/// at `XH_MOUSE_FLOOR` (default 0.2) so that slow motion gets past the title's dead zone.
/// `XH_MOUSE_INVERT_Y=1` turns vertical look around.
#[cfg(not(windows))]
mod mouse_look {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use super::PadState;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct Tuning {
        pub window: Duration,
        pub full: f64,
        pub floor: f64,
        pub invert_y: bool,
    }

    impl Tuning {
        pub fn from_env() -> Self {
            let num = |name: &str, default: f64| {
                std::env::var(name)
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(default)
            };
            let tuning = Self {
                window: Duration::from_secs_f64(
                    num("XH_MOUSE_WINDOW_MS", 70.0).clamp(8.0, 500.0) / 1000.0,
                ),
                full: (num("XH_MOUSE_FULL", 1200.0) / num("XH_MOUSE_SENS", 1.0).clamp(0.05, 20.0))
                    .max(1.0),
                floor: num("XH_MOUSE_FLOOR", 0.2).min(0.9),
                invert_y: std::env::var("XH_MOUSE_INVERT_Y").is_ok_and(|v| v.trim() == "1"),
            };
            eprintln!(
                "[xhost] input: mouse look over {} ms, full stick at {} points/s, floor {}{}",
                tuning.window.as_millis(),
                tuning.full,
                tuning.floor,
                if tuning.invert_y {
                    ", vertical inverted"
                } else {
                    ""
                }
            );
            tuning
        }
    }

    /// The right stick for motion of (`dx`, `dy`) points (x right, y down) over `secs`.
    pub(super) fn stick(dx: f64, dy: f64, secs: f64, t: &Tuning) -> (f32, f32) {
        let (vx, vy) = (dx / secs, -dy / secs);
        let speed = vx.hypot(vy);
        if speed < 1e-6 {
            return (0.0, 0.0);
        }
        let amount = (t.floor + (1.0 - t.floor) * speed / t.full).min(1.0);
        let y = vy / speed * amount;
        (
            (vx / speed * amount) as f32,
            (if t.invert_y { -y } else { y }) as f32,
        )
    }

    /// The motion of the last `window`, from the host's running count.
    #[derive(Default)]
    pub(super) struct Look {
        tuning: Option<Tuning>,
        recent: VecDeque<(Instant, f64, f64)>,
    }

    impl Look {
        pub fn read(&mut self, (dx, dy): (f64, f64), now: Instant) -> PadState {
            let t = *self.tuning.get_or_insert_with(Tuning::from_env);
            if dx != 0.0 || dy != 0.0 {
                self.recent.push_back((now, dx, dy));
            }
            while self
                .recent
                .front()
                .is_some_and(|&(at, _, _)| now.duration_since(at) > t.window)
            {
                self.recent.pop_front();
            }
            let (sx, sy) = self
                .recent
                .iter()
                .fold((0.0, 0.0), |(x, y), &(_, dx, dy)| (x + dx, y + dy));
            let (right_x, right_y) = stick(sx, sy, t.window.as_secs_f64(), &t);
            PadState {
                right_x,
                right_y,
                ..Default::default()
            }
        }
    }
}

/// Host input on macOS: the keyboard while our application is the active one, scripted
/// keys (`XH_KEYS`), and controllers from GameController.framework (`gc`). The keyboard's
/// stand-in pad merges with them (`one_pad`).
#[cfg(not(windows))]
mod mac {
    use std::sync::LazyLock;
    use std::time::{Duration, Instant};

    use super::{KeyState, PadState, Source};

    /// A key we report: macOS virtual key code (ANSI layout position), Windows virtual
    /// key, Windows scan code (set 1; 0xE0xx when extended).
    pub(super) const KEYS: [(u16, u8, u32); 80] = [
        (0x00, b'A', 0x1E),
        (0x0B, b'B', 0x30),
        (0x08, b'C', 0x2E),
        (0x02, b'D', 0x20),
        (0x0E, b'E', 0x12),
        (0x03, b'F', 0x21),
        (0x05, b'G', 0x22),
        (0x04, b'H', 0x23),
        (0x22, b'I', 0x17),
        (0x26, b'J', 0x24),
        (0x28, b'K', 0x25),
        (0x25, b'L', 0x26),
        (0x2E, b'M', 0x32),
        (0x2D, b'N', 0x31),
        (0x1F, b'O', 0x18),
        (0x23, b'P', 0x19),
        (0x0C, b'Q', 0x10),
        (0x0F, b'R', 0x13),
        (0x01, b'S', 0x1F),
        (0x11, b'T', 0x14),
        (0x20, b'U', 0x16),
        (0x09, b'V', 0x2F),
        (0x0D, b'W', 0x11),
        (0x07, b'X', 0x2D),
        (0x10, b'Y', 0x15),
        (0x06, b'Z', 0x2C),
        (0x1D, b'0', 0x0B),
        (0x12, b'1', 0x02),
        (0x13, b'2', 0x03),
        (0x14, b'3', 0x04),
        (0x15, b'4', 0x05),
        (0x17, b'5', 0x06),
        (0x16, b'6', 0x07),
        (0x1A, b'7', 0x08),
        (0x1C, b'8', 0x09),
        (0x19, b'9', 0x0A),
        (0x24, 0x0D, 0x1C),   // Return
        (0x35, 0x1B, 0x01),   // Escape
        (0x30, 0x09, 0x0F),   // Tab
        (0x33, 0x08, 0x0E),   // Delete (backspace)
        (0x31, 0x20, 0x39),   // Space
        (0x7E, 0x26, 0xE048), // Up
        (0x7D, 0x28, 0xE050), // Down
        (0x7B, 0x25, 0xE04B), // Left
        (0x7C, 0x27, 0xE04D), // Right
        (0x38, 0xA0, 0x2A),   // left Shift
        (0x3C, 0xA1, 0x36),   // right Shift
        (0x3B, 0xA2, 0x1D),   // left Control
        (0x3E, 0xA3, 0xE01D), // right Control
        (0x3A, 0xA4, 0x38),   // left Option (Alt)
        (0x3D, 0xA5, 0xE038), // right Option
        (0x73, 0x24, 0xE047), // Home
        (0x77, 0x23, 0xE04F), // End
        (0x74, 0x21, 0xE049), // Page Up
        (0x79, 0x22, 0xE051), // Page Down
        (0x75, 0x2E, 0xE053), // Forward Delete
        (0x7A, 0x70, 0x3B),
        (0x78, 0x71, 0x3C),
        (0x63, 0x72, 0x3D),
        (0x76, 0x73, 0x3E),
        (0x60, 0x74, 0x3F),
        (0x61, 0x75, 0x40),
        (0x62, 0x76, 0x41),
        (0x64, 0x77, 0x42),
        (0x65, 0x78, 0x43),
        (0x6D, 0x79, 0x44),
        (0x67, 0x7A, 0x57),
        (0x6F, 0x7B, 0x58), // F1 to F12
        (0x1B, 0xBD, 0x0C), // minus
        (0x18, 0xBB, 0x0D), // equals
        (0x2B, 0xBC, 0x33), // comma
        (0x2F, 0xBE, 0x34), // period
        (0x2C, 0xBF, 0x35), // slash
        (0x29, 0xBA, 0x27), // semicolon
        (0x27, 0xDE, 0x28), // quote
        (0x21, 0xDB, 0x1A), // left bracket
        (0x1E, 0xDD, 0x1B), // right bracket
        (0x2A, 0xDC, 0x2B), // backslash
        (0x32, 0xC0, 0x29), // grave
        (0x39, 0x14, 0x3A), // Caps Lock
    ];

    fn key_state(vk: u8) -> KeyState {
        let scan_code = KEYS.iter().find(|k| k.1 == vk).map_or(0, |k| k.2);
        // No characters (code point 0): titles read scan codes and virtual keys, as on Windows.
        KeyState {
            scan_code,
            virtual_key: vk,
            ..Default::default()
        }
    }

    /// `<seconds>:<key>,...` holds each key for 0.2 s that long after input starts;
    /// `<from>-<to>:<key>` holds it all that time. A key is a letter, a digit, or `Enter`,
    /// `Esc`, `Tab`, `Back`, `Space`, `Up`, `Down`, `Left`, `Right`. Entries that do not
    /// parse are dropped.
    pub(super) fn parse_script(list: &str) -> Vec<(Duration, Duration, u8)> {
        let keys = list.split(',').filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = match key.trim() {
                "Enter" => 0x0D,
                "Esc" => 0x1B,
                "Tab" => 0x09,
                "Back" => 0x08,
                "Space" => 0x20,
                "Up" => 0x26,
                "Down" => 0x28,
                "Left" => 0x25,
                "Right" => 0x27,
                k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                    k.as_bytes()[0].to_ascii_uppercase()
                }
                _ => return None,
            };
            let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
            let (from, to) = match at.split_once('-') {
                Some((from, to)) => (time(from)?, time(to)?),
                None => (time(at)?, time(at)? + Duration::from_millis(200)),
            };
            Some((from, to, vk))
        });
        keys.collect()
    }

    /// The scripted keys held `now` after input started.
    pub(super) fn scripted_at(script: &[(Duration, Duration, u8)], now: Duration) -> Vec<u8> {
        script
            .iter()
            .filter(|&&(from, to, _)| (from..to).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect()
    }

    /// `XH_KEYS`: keys pressed by the clock, with or without a window (for runs nobody
    /// watches). They reach the title as the keyboard and, through it, the stand-in pad.
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let script = parse_script(&std::env::var("XH_KEYS").unwrap_or_default());
            if !script.is_empty() {
                eprintln!(
                    "[xhost] input: {} scripted key presses (XH_KEYS)",
                    script.len()
                );
            }
            (Instant::now(), script)
        });
        scripted_at(&SCRIPT.1, SCRIPT.0.elapsed())
    }

    /// Keys of `KEYS` held down on the keyboard right now.
    #[cfg(target_os = "macos")]
    fn held() -> Vec<u8> {
        #[link(name = "CoreGraphics", kind = "framework")]
        unsafe extern "C" {
            fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
        }
        /// kCGEventSourceStateCombinedSessionState: the login session's keyboard state.
        const SESSION: i32 = 0;
        // SAFETY: plain queries.
        let mut down: Vec<u8> = KEYS
            .iter()
            .filter(|k| unsafe { CGEventSourceKeyState(SESSION, k.0) })
            .map(|k| k.1)
            .collect();
        // Keypad Enter (macOS 0x4C) is Return to the title, as on Windows; it is not in
        // `KEYS` because the table keeps one row per Windows virtual key.
        // SAFETY: a plain query.
        if unsafe { CGEventSourceKeyState(SESSION, 0x4C) } && !down.contains(&0x0D) {
            down.push(0x0D);
        }
        down
    }

    #[cfg(not(target_os = "macos"))]
    fn held() -> Vec<u8> {
        Vec::new()
    }

    #[derive(Default)]
    pub(super) struct Host {
        /// Controllers from GameController.framework.
        #[cfg(target_os = "macos")]
        pads: super::gc::Pads,
        look: super::mouse_look::Look,
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            #[cfg(target_os = "macos")]
            {
                self.pads.pad(slot)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = slot;
                None
            }
        }

        fn keys(&mut self) -> Vec<KeyState> {
            let mut down = scripted();
            // The keyboard only while our application is the active one, as the Windows
            // host reads it only while the title's window has the focus.
            if xenora_host::services::sys_misc::app_active() {
                let held: Vec<u8> = held().into_iter().filter(|vk| !down.contains(vk)).collect();
                // A run's log says when the real keyboard reached the title (a scripted
                // run that someone also typed into is not the run its script describes):
                // one line each time the set of held keys changes.
                static LAST: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
                if let Ok(mut last) = LAST.lock() {
                    if *last != held {
                        if !held.is_empty() {
                            eprintln!(
                                "[xhost] input: keyboard keys held (the window is active): {held:02x?}"
                            );
                        }
                        *last = held.clone();
                    }
                }
                down.extend(held);
            }
            // Mouse buttons while mouse look has the pointer, as keys of the stand-in pad's map.
            if xenora_host::services::sys_misc::mouse_captured() {
                let bits = xenora_host::services::sys_misc::mouse_buttons();
                for (bit, vk) in [
                    (1u8, super::VK_MOUSE_LEFT),
                    (2, super::VK_MOUSE_RIGHT),
                    (4, super::VK_MOUSE_MIDDLE),
                ] {
                    if bits & bit != 0 {
                        down.push(vk);
                    }
                }
            }
            down.into_iter().map(key_state).collect()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            #[cfg(target_os = "macos")]
            {
                self.pads.rumble(slot, low, high);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (slot, low, high);
            }
        }

        fn mouse(&mut self) -> PadState {
            use xenora_host::services::sys_misc;
            if !sys_misc::mouse_captured() {
                return PadState::default();
            }
            self.look
                .read(sys_misc::take_mouse_motion(), Instant::now())
        }
    }
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
#[xh_guest::guest]
pub extern "win64" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

#[xh_guest::guest]
extern "win64" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
#[xh_guest::guest]
extern "win64" fn add_ref(_: *const c_void) -> u32 {
    1
}

#[xh_guest::guest]
extern "win64" fn timestamp(_: This) -> u64 {
    now()
}

#[xh_guest::guest]
extern "win64" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
#[xh_guest::guest]
extern "win64" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
#[xh_guest::guest]
extern "win64" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
#[xh_guest::guest]
extern "win64" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
#[xh_guest::guest]
extern "win64" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
#[xh_guest::guest]
extern "win64" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: OptDeviceCallback,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback.opt() else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
#[xh_guest::guest]
extern "win64" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
#[xh_guest::guest]
extern "win64" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
#[xh_guest::guest]
extern "win64" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
#[xh_guest::guest]
extern "win64" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
#[xh_guest::guest]
extern "win64" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
#[xh_guest::guest]
extern "win64" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
#[xh_guest::guest]
extern "win64" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
#[xh_guest::guest]
extern "win64" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
#[xh_guest::guest]
extern "win64" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    xh_guest::slot!(no_interface),        // 0x00
    xh_guest::slot!(add_ref),             // 0x08 AddRef
    xh_guest::slot!(add_ref),             // 0x10 Release
    xh_guest::slot!(timestamp),           // 0x18
    xh_guest::slot!(current_reading),     // 0x20
    xh_guest::slot!(next_reading),        // 0x28
    xh_guest::slot!(previous_reading),    // 0x30
    xh_guest::slot!(temporal_reading),    // 0x38
    xh_guest::slot!(register_reading),    // 0x40
    xh_guest::slot!(register_device),     // 0x48
    xh_guest::slot!(register_other),      // 0x50 guide button
    xh_guest::slot!(register_other),      // 0x58 keyboard layout
    xh_guest::slot!(stop_callback),       // 0x60
    xh_guest::slot!(unregister_callback), // 0x68
    xh_guest::slot!(create_dispatcher),   // 0x70
    xh_guest::slot!(create_aggregate),    // 0x78
    xh_guest::slot!(find_by_id),          // 0x80
    xh_guest::slot!(find_device),         // 0x88 by object
    xh_guest::slot!(find_device),         // 0x90 by platform handle
    xh_guest::slot!(find_device),         // 0x98 by platform string
    xh_guest::slot!(enable_oem_device),   // 0xa0
    xh_guest::slot!(set_focus_policy),    // 0xa8
]);

#[xh_guest::guest]
extern "win64" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
#[xh_guest::guest]
extern "win64" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
#[xh_guest::guest]
extern "win64" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let one_pad = device.hub().one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let mut source = lock(&device.hub().source);
    if one_pad {
        // The one pad is every host pad.
        for slot in 0..PADS {
            if source.pad(slot).is_some() {
                source.rumble(slot, speed(low), speed(high));
            }
        }
    } else {
        source.rumble(device.index, speed(low), speed(high));
    }
}
#[xh_guest::guest(abi)]
extern "win64" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    report_unsupported(SLOT)
}

fn report_unsupported(slot: usize) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{slot:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

/// xhost: a table entry `unsupported::<SLOT>` (`SLOT` a byte offset). Where the guest is
/// translated: a numbered stub per slot (`UNSUPPORTED_STUBS`, by `SLOT / 8`).
#[cfg(target_arch = "x86_64")]
macro_rules! unsupported_slot {
    ($slot:literal) => {
        unsupported::<$slot> as *const ()
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! unsupported_slot {
    ($slot:literal) => {
        (&raw const UNSUPPORTED_STUBS[$slot / 8]).cast::<()>()
    };
}

#[cfg(not(target_arch = "x86_64"))]
const UNSUPPORTED_KIND: u8 = b'I';
#[cfg(not(target_arch = "x86_64"))]
static UNSUPPORTED_STUBS: [[u8; 12]; 32] = super::xgameruntime::special_stubs(UNSUPPORTED_KIND);

#[cfg(not(target_arch = "x86_64"))]
fn unsupported_called(id: u32, frame: &mut xh_guest::Frame) {
    xh_guest::Ret::put(report_unsupported((id & 0xff_ffff) as usize * 8), frame);
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn install() {
    xh_guest::set_special(UNSUPPORTED_KIND, unsupported_called);
}

static DEVICE: Table<21> = Table([
    xh_guest::slot!(no_interface),  // 0x00
    xh_guest::slot!(add_ref),       // 0x08 AddRef
    xh_guest::slot!(add_ref),       // 0x10 Release
    xh_guest::slot!(device_info),   // 0x18
    xh_guest::slot!(device_status), // 0x20
    unsupported_slot!(0x28),        // battery
    unsupported_slot!(0x30),        // force feedback
    unsupported_slot!(0x38),        //
    unsupported_slot!(0x40),        //
    unsupported_slot!(0x48),        // haptics
    xh_guest::slot!(set_rumble),    // 0x50
    unsupported_slot!(0x58),        // input synchronization
    unsupported_slot!(0x60),        //
    unsupported_slot!(0x68),        // power off
    unsupported_slot!(0x70),        // raw device access
    unsupported_slot!(0x78),        //
    unsupported_slot!(0x80),        //
    unsupported_slot!(0x88),        //
    unsupported_slot!(0x90),        //
    unsupported_slot!(0x98),        //
    unsupported_slot!(0xa0),        //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
#[xh_guest::guest]
extern "win64" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
#[xh_guest::guest]
extern "win64" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
#[xh_guest::guest]
extern "win64" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
#[xh_guest::guest]
extern "win64" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
#[xh_guest::guest]
extern "win64" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
#[xh_guest::guest]
extern "win64" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
#[xh_guest::guest]
extern "win64" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
#[xh_guest::guest]
extern "win64" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
#[xh_guest::guest]
extern "win64" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
#[xh_guest::guest]
extern "win64" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    xh_guest::slot!(no_interface),      // 0x00
    xh_guest::slot!(reading_add_ref),   // 0x08
    xh_guest::slot!(reading_release),   // 0x10
    xh_guest::slot!(input_kind),        // 0x18
    xh_guest::slot!(sequence_number),   // 0x20
    xh_guest::slot!(reading_timestamp), // 0x28
    xh_guest::slot!(reading_device),    // 0x30
    xh_guest::slot!(nothing),           // 0x38 raw report
    xh_guest::slot!(nothing),           // 0x40 controller axes, buttons, switches
    xh_guest::slot!(nothing),           // 0x48
    xh_guest::slot!(nothing),           // 0x50
    xh_guest::slot!(nothing),           // 0x58
    xh_guest::slot!(nothing),           // 0x60
    xh_guest::slot!(nothing),           // 0x68
    xh_guest::slot!(key_count),         // 0x70
    xh_guest::slot!(key_state),         // 0x78
    xh_guest::slot!(nothing),           // 0x80 mouse
    xh_guest::slot!(nothing),           // 0x88 touch
    xh_guest::slot!(nothing),           // 0x90
    xh_guest::slot!(nothing),           // 0x98 motion
    xh_guest::slot!(nothing),           // 0xa0 arcade stick
    xh_guest::slot!(nothing),           // 0xa8 flight stick
    xh_guest::slot!(gamepad_state),     // 0xb0
    xh_guest::slot!(nothing),           // 0xb8 racing wheel
    xh_guest::slot!(nothing),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: xh_guest::slot!(GameInputCreate) as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            #[allow(unused_mut)]
            let mut pad = convert(&state.Gamepad);
            // The scripted keys (`VICTORY_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            #[cfg(feature = "diagnostics")]
            if slot == 0 {
                for vk in scripted() {
                    if let Some(&(_, button)) =
                        super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk)
                    {
                        pad.buttons |= button;
                    }
                }
            }
            Some(pad)
        }

        fn keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            let mut down = scripted();
            #[cfg(not(feature = "diagnostics"))]
            let mut down = Vec::new();
            if focused() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter()
                .map(|vk| KeyState {
                    // SAFETY: plain query.
                    scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }
    }

    /// Debugging aid: `VICTORY_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
    /// time), with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    #[cfg(feature = "diagnostics")]
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let list = std::env::var("VICTORY_KEYS").unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let vk = match key.trim() {
                    "Enter" => 0x0D,
                    "Esc" => 0x1B,
                    "Tab" => 0x09,
                    "Back" => 0x08,
                    "Up" => 0x26,
                    "Down" => 0x28,
                    "Left" => 0x25,
                    "Right" => 0x27,
                    k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                        k.as_bytes()[0].to_ascii_uppercase()
                    }
                    _ => return None,
                };
                let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
                let (from, to) = match at.split_once('-') {
                    Some((from, to)) => (time(from)?, time(to)?),
                    None => (time(at)?, time(at)? + Duration::from_millis(200)),
                };
                Some((from, to, vk))
            });
            (Instant::now(), keys.collect())
        });
        let (start, keys) = &*SCRIPT;
        let now = start.elapsed();
        keys.iter()
            .filter(|&&(from, to, _)| (from..to).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect()
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f =
            crate::test_native(unsafe { *(*(object as *const *const *const ())).add(offset / 8) });
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    #[xh_guest::guest]
    extern "win64" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = test_fn!(
            fn(
                This,
                *const Device,
                u32,
                u32,
                u32,
                *mut c_void,
                Option<DeviceCallback>,
                *mut u64,
            ) -> HRESULT
        );
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let record = crate::callback::host_callback!(DeviceCallback, record);
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = test_fn!(fn(This, u32, *const Device, Out) -> HRESULT);
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = test_fn!(fn(This, *const Reading, u32, *const Device, Out) -> HRESULT);
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get = slot::<test_fn!(fn(*const Reading, *mut PadState) -> bool), _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<test_fn!(fn(*const Reading) -> u64), _>(reading, 0x28);
        let sequence = slot::<test_fn!(fn(*const Reading, u32) -> u64), _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<test_fn!(fn(*const Reading) -> u32), _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<test_fn!(fn(*const Reading) -> u32), _>(r, 0x70);
        let state = slot::<test_fn!(fn(*const Reading, u32, *mut KeyState) -> u32), _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = Some(PadState {
            buttons: A,
            left_y: -0.5,
            ..Default::default()
        });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.state().slots[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<test_fn!(fn(This, u64, u64) -> bool), _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    // xhost: its callback is nested in the test (no record where the guest is translated).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<test_fn!(fn(This, u64, u64) -> bool), _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = test_fn!(
            fn(
                This,
                *const Device,
                u32,
                u32,
                u32,
                *mut c_void,
                Option<DeviceCallback>,
                *mut u64,
            ) -> HRESULT
        );
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<test_fn!(fn(This, u64, u64) -> bool), _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<test_fn!(fn(*const Device) -> *const u8), _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = test_fn!(fn(This, *const [u8; 32], Out) -> HRESULT);
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = test_fn!(fn(*const Device, *const [f32; 4]));
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }
}

#[cfg(all(test, not(windows)))]
mod mac_tests {
    use std::time::Duration;

    use super::mac::{KEYS, parse_script, scripted_at};
    use super::*;

    #[test]
    fn script_entries_parse_and_hold_for_their_time() {
        let s = parse_script("12:Enter, 3.5-4.5:w,7:Esc,bogus,9:NoSuchKey,x:Enter,5:Space");
        assert_eq!(
            s,
            vec![
                (Duration::from_secs(12), Duration::from_millis(12_200), 0x0D),
                (
                    Duration::from_millis(3500),
                    Duration::from_millis(4500),
                    b'W'
                ),
                (Duration::from_secs(7), Duration::from_millis(7200), 0x1B),
                (Duration::from_secs(5), Duration::from_millis(5200), 0x20),
            ]
        );
        assert_eq!(scripted_at(&s, Duration::from_millis(4000)), vec![b'W']);
        assert_eq!(scripted_at(&s, Duration::from_millis(12_100)), vec![0x0D]);
        assert_eq!(
            scripted_at(&s, Duration::from_millis(12_200)),
            Vec::<u8>::new(),
            "released after 0.2 s"
        );
        assert_eq!(scripted_at(&s, Duration::ZERO), Vec::<u8>::new());
        assert!(parse_script("").is_empty());
    }

    #[test]
    fn key_table_is_consistent_and_covers_the_stand_in_pad() {
        for (i, a) in KEYS.iter().enumerate() {
            for b in &KEYS[i + 1..] {
                assert!(
                    a.0 != b.0 && a.1 != b.1 && a.2 != b.2,
                    "duplicate in the key table: {a:x?} {b:x?}"
                );
            }
        }
        // Every key of the stand-in pad (buttons, sticks, triggers) can be typed.
        let stand_in = FALLBACK_BUTTONS.iter().map(|b| b.0).chain(*b"ZCWASDIJKL");
        for vk in stand_in {
            assert!(
                KEYS.iter().any(|k| k.1 == vk),
                "virtual key {vk:#x} of the stand-in pad is not in the key table"
            );
        }
        // Spot checks against the Windows scan code set: Enter, Esc, Up (extended), A.
        let scan = |vk: u8| KEYS.iter().find(|k| k.1 == vk).unwrap().2;
        assert_eq!(
            (scan(0x0D), scan(0x1B), scan(0x26), scan(b'A')),
            (0x1C, 0x01, 0xE048, 0x1E)
        );
    }

    #[test]
    fn enter_on_the_keyboard_is_a_on_the_stand_in_pad() {
        let keys = [KeyState {
            scan_code: 0x1C,
            virtual_key: 0x0D,
            ..Default::default()
        }];
        assert_eq!(fallback(&keys).buttons, A);
        assert_eq!(fallback(&[]).buttons, 0);
    }

    #[test]
    #[cfg(not(windows))]
    fn mouse_motion_is_the_right_stick() {
        use super::mouse_look::{Look, Tuning, stick};
        let t = Tuning {
            window: Duration::from_millis(100),
            full: 1000.0,
            floor: 0.2,
            invert_y: false,
        };
        assert_eq!(stick(0.0, 0.0, 0.1, &t), (0.0, 0.0));
        // 50 points right in 0.1 s: 500 points/s, half of full, past the floor.
        let (x, y) = stick(50.0, 0.0, 0.1, &t);
        assert!((x - 0.6).abs() < 1e-6 && y == 0.0, "{x} {y}");
        // Up the screen (y down negative) is up on the stick; fast motion stops at full.
        assert_eq!(stick(0.0, -500.0, 0.1, &t), (0.0, 1.0));
        let inv = Tuning {
            invert_y: true,
            ..t
        };
        assert_eq!(stick(0.0, -500.0, 0.1, &inv), (0.0, -1.0));
        // Slow motion still gets past the dead zone.
        assert!(stick(1.0, 0.0, 0.1, &t).0 >= 0.2);
        // The stick is the motion of the last window, then rests; buttons are the triggers.
        let mut look = Look::default();
        let start = Instant::now();
        let pad = look.read((30.0, 0.0), start);
        assert!(pad.right_x > 0.0 && pad.right_y == 0.0);
        assert_eq!(
            look.read((0.0, 0.0), start + Duration::from_secs(1)),
            PadState::default()
        );
    }

    #[test]
    fn the_key_map_can_be_changed() {
        let held = |vks: &[u8]| -> Vec<KeyState> {
            vks.iter()
                .map(|&virtual_key| KeyState {
                    virtual_key,
                    ..Default::default()
                })
                .collect()
        };
        let mut map = default_map(true);
        // The defaults: mouse buttons are the triggers, W is forward, Space is A.
        assert_eq!(
            stand_in(&held(&[VK_MOUSE_LEFT, VK_MOUSE_RIGHT]), &map).right_trigger,
            1.0
        );
        assert_eq!(stand_in(&held(&[VK_MOUSE_RIGHT]), &map).left_trigger, 1.0);
        assert_eq!(stand_in(&held(&[b'W', b'D']), &map).left_y, 1.0);
        assert_eq!(stand_in(&held(&[0x20]), &map).buttons, A);
        // Jump on Space alone, sprint on Left Shift, fire on F; a bad entry is reported.
        let skipped = apply_key_map(&mut map, "X=Space; A=LShift; rt=f|Mouse1; Nope=Q; B=Tab");
        assert_eq!(skipped, vec!["Nope=Q".to_owned()]);
        assert_eq!(stand_in(&held(&[0x20]), &map).buttons, X);
        assert_eq!(stand_in(&held(&[0xA0]), &map).buttons, A);
        assert_eq!(
            stand_in(&held(&[0xA0]), &map).right_trigger,
            0.0,
            "Shift is no longer the right trigger"
        );
        assert_eq!(stand_in(&held(&[b'F']), &map).right_trigger, 1.0);
        assert_eq!(
            stand_in(&held(&[0x09]), &map).buttons,
            B | VIEW,
            "Tab keeps View and is also B"
        );
        assert_eq!(stand_in(&held(&[b'R']), &map).buttons, 0, "R lost X");
        // An emptied control has no keys; opposite keys cancel.
        apply_key_map(&mut map, "Menu=");
        assert_eq!(stand_in(&held(&[0x1B, b'P']), &map).buttons, 0);
        assert_eq!(stand_in(&held(&[b'A', b'D']), &map).left_x, 0.0);
        assert_eq!(
            (
                key_by_name("f12"),
                key_by_name("mouse2"),
                key_by_name("7"),
                key_by_name("Hyper")
            ),
            (Some(0x7B), Some(2), Some(b'7'), None)
        );
    }
}
