//! FastRPC through the system's `libcdsprpc.so`, which talks to the
//! `adsprpc` kernel driver.
//!
//! The library is public to apps (`/vendor/etc/public.libraries.txt`), but
//! SELinux decides which processes may reach the driver. Since Android 12,
//! apps and `adb shell` usually may not open its node themselves: the
//! library gets it from the vendor's DSP service (`IDspService`), for the
//! processes the vendor allows. Where none is allowed, every query fails.

use std::{
    ffi::{CStr, c_int, c_void},
    sync::OnceLock,
};

/// `CDSP_DOMAIN_ID`.
pub(super) const CDSP: u32 = 3;

/// `DSPRPC_GET_DSP_INFO`, a request of `remote_handle_control`.
const GET_DSP_INFO: u32 = 2;

/// Attributes of the DSP, from `enum remote_dsp_attributes`.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(super) enum Attribute {
    DomainSupport = 0,
    UnsignedPd = 1,
    Hvx128 = 3,
    VtcmPage = 4,
    VtcmCount = 5,
    ArchVersion = 6,
    HmxDepth = 7,
    HmxSpatial = 8,
}

#[repr(C)]
struct Capability {
    domain: u32,
    attribute: u32,
    capability: u32,
}

type HandleControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;

/// Loads the library, once, for `remote_handle_control`.
fn handle_control() -> Option<HandleControl> {
    static LOADED: OnceLock<Option<HandleControl>> = OnceLock::new();
    *LOADED.get_or_init(|| unsafe {
        let library = libc::dlopen(c"libcdsprpc.so".as_ptr(), libc::RTLD_NOW);
        if library.is_null() {
            return None;
        }
        let name: &CStr = c"remote_handle_control";
        let f = libc::dlsym(library, name.as_ptr());
        (!f.is_null()).then(|| std::mem::transmute::<*mut c_void, HandleControl>(f))
    })
}

pub(super) fn available() -> bool {
    handle_control().is_some()
}

/// An attribute of the DSP of `domain`, if the library tells it.
pub(super) fn capability(domain: u32, attribute: Attribute) -> Option<u32> {
    let handle_control = handle_control()?;
    let mut cap = Capability {
        domain,
        attribute: attribute as u32,
        capability: 0,
    };
    let status = unsafe {
        handle_control(
            GET_DSP_INFO,
            &mut cap as *mut _ as *mut c_void,
            size_of::<Capability>() as u32,
        )
    };
    (status == 0).then_some(cap.capability)
}
