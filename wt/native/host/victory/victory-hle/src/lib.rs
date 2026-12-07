//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.
// xhost: what only the Windows half uses is unused off Windows; the vendored code keeps its shape.
#![cfg_attr(not(windows), allow(unused, deprecated))]

// xhost: the type of a host function of the title's convention as the tests call it, after
// reading its slot with `xh_guest::native_of` where the guest is translated (the slot holds a
// record's address there).
#[cfg(all(test, target_arch = "x86_64"))]
macro_rules! test_fn {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { extern "win64" fn($($t),*) $(-> $r)? };
}
#[cfg(all(test, not(target_arch = "x86_64")))]
macro_rules! test_fn {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { extern "C" fn($($t),*) $(-> $r)? };
}

/// xhost: for tests: the host function behind a table slot (`native_of` where the guest is
/// translated; the slot itself on x86-64).
#[cfg(test)]
pub(crate) fn test_native(slot: *const ()) -> *const () {
    #[cfg(not(target_arch = "x86_64"))]
    if let Some(native) = xh_guest::native_of(slot as usize) {
        return native as *const ();
    }
    slot
}

// xhost: the Win32 items the kept modules use, served by xenora-host.
#[cfg(not(windows))]
extern crate winshim as windows_sys;

mod host;
#[cfg(windows)]
mod image_watch;
#[cfg(not(windows))]
pub mod xhost;
#[cfg(all(windows, feature = "diagnostics"))]
pub use victory_gpu::frame_phase;

pub mod modules;
mod registry;
pub mod runtime;

pub use host::HostPolicy;

/// A thread of ours that will call into the title (a callback) or use its
/// handles is first made one the title's code can run on. Nothing to do on
/// Windows, where every thread is.
pub(crate) fn title_thread() {
    #[cfg(not(windows))]
    xhost::title_thread();
}
pub use registry::{HleExport, HleModule, registry};
pub use victory_gpu::console;
#[cfg(all(windows, feature = "diagnostics"))]
pub use victory_gpu::replay;

#[cfg(windows)]
pub use victory_gpu::pipeline::known as known_pipelines;

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("Sleep")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn shared_api_sets_pass_through_to_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep")),
            Some(Provenance::Host)
        );
        // Console-only DLLs never pass through.
        assert_eq!(
            r.classify("xmem.dll", &name("XMemSetAllocationHooks")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn overrides_win_over_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify(
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &name("GetModuleHandleW")
            ),
            Some(Provenance::Hle)
        );
    }

    // #510: the RPC runtime's GUID calls are ours, so the DLL itself stays
    // outside the host policy (its own `ws2_32` imports would be a network
    // path `modules::net` never sees).
    #[cfg(windows)]
    #[test]
    fn the_rpc_runtime_is_implemented_here() {
        let r = HleResolver::new(HostPolicy::none());
        for call in [
            "UuidCreate",
            "UuidCreateSequential",
            "UuidFromStringA",
            "UuidFromStringW",
            "UuidToStringA",
            "UuidToStringW",
            "RpcStringFreeA",
            "RpcStringFreeW",
        ] {
            assert_eq!(
                r.classify("rpcrt4.dll", &name(call)),
                Some(Provenance::Hle),
                "{call}"
            );
        }
        // A call we do not implement is not passed to the host either.
        assert_eq!(r.classify("rpcrt4.dll", &name("RpcServerRegisterIf")), None);
    }
}

/// xhost: functions the title hands this crate (completion routines, queue callbacks,
/// enumeration callbacks) and host functions stored where such a function goes.
///
/// On x86-64 such a function is an `extern "win64" fn` pointer, as the crate was written.
/// Where the guest is translated it is a guest address ([`Address`]): guest code, or the
/// stub of a host function (`#[xh_guest::guest]`), called with `xh_guest::call!`.
/// `guest_callback!(Name, OptName = fn(A, B) -> R)` defines `Name` (the function) and
/// `OptName` (a parameter of a function the guest calls that may be null: `Option<Name>` on
/// x86-64; on arm64 an `Option` of a type of this crate cannot take the `Arg` trait, so a
/// word of its own, read with [`IntoOpt::opt`]).
pub(crate) mod callback {
    /// The address of a callback (see the module).
    pub trait GuestFn: Copy {
        fn addr(self) -> usize;
        /// # Safety
        /// `address` is a function of this callback's signature.
        unsafe fn from_addr(address: usize) -> Self;
    }

    /// A guest address that is not null.
    #[cfg(not(target_arch = "x86_64"))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct Address(pub std::num::NonZeroUsize);

    #[cfg(not(target_arch = "x86_64"))]
    impl GuestFn for Address {
        fn addr(self) -> usize {
            self.0.get()
        }
        unsafe fn from_addr(address: usize) -> Self {
            Address(std::num::NonZeroUsize::new(address).expect("a callback at address 0"))
        }
    }

    /// A guest address that may be null: a parameter.
    #[cfg(not(target_arch = "x86_64"))]
    #[derive(Clone, Copy, Debug)]
    #[repr(transparent)]
    pub struct MaybeAddress(pub usize);

    #[cfg(not(target_arch = "x86_64"))]
    impl xh_guest::Arg for MaybeAddress {
        unsafe fn take(frame: &xh_guest::Frame, slot: &mut usize) -> Self {
            MaybeAddress(unsafe { <usize as xh_guest::Arg>::take(frame, slot) })
        }
    }

    /// A nullable callback parameter as an `Option` (see the module).
    pub trait IntoOpt {
        type Fn;
        fn opt(self) -> Option<Self::Fn>;
    }
    impl<T> IntoOpt for Option<T> {
        type Fn = T;
        fn opt(self) -> Option<T> {
            self
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    impl IntoOpt for MaybeAddress {
        type Fn = Address;
        fn opt(self) -> Option<Address> {
            std::num::NonZeroUsize::new(self.0).map(Address)
        }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! guest_callback {
        ($v:vis $name:ident, $opt:ident = fn($($t:ty),* $(,)?) $(-> $r:ty)?) => {
            $v type $name = extern "win64" fn($($t),*) $(-> $r)?;
            #[allow(dead_code)]
            $v type $opt = Option<$name>;
            impl $crate::callback::GuestFn for $name {
                fn addr(self) -> usize {
                    self as usize
                }
                unsafe fn from_addr(address: usize) -> Self {
                    // SAFETY: as the caller promises.
                    unsafe { std::mem::transmute::<usize, $name>(address) }
                }
            }
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! guest_callback {
        ($v:vis $name:ident, $opt:ident = fn($($t:ty),* $(,)?) $(-> $r:ty)?) => {
            $v type $name = $crate::callback::Address;
            #[allow(dead_code)]
            $v type $opt = $crate::callback::MaybeAddress;
        };
    }
    pub(crate) use guest_callback;

    /// A host function marked `#[xh_guest::guest]` as a callback of type `$ty`.
    macro_rules! host_callback {
        ($ty:ty, $($p:ident)::+) => {
            // SAFETY: the function has the callback's signature.
            unsafe { <$ty as $crate::callback::GuestFn>::from_addr(xh_guest::addr!($($p)::+)) }
        };
    }
    pub(crate) use host_callback;
}
