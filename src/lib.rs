//! NPU abstraction.
//!
//! Models are expressed in an operation-based [IR](ir) and run by a
//! [`Session`]. Neural processing units are driven without a vendor runtime:
//! AMD XDNA through the `amdxdna` kernel driver and Intel's NPU 4 through
//! `intel_vpu` on Linux, Qualcomm Hexagon on Android, and the Apple Neural
//! Engine through its system framework on macOS and iOS. The host CPU runs
//! whatever a device cannot.

pub mod aie2;
#[cfg(target_os = "linux")]
pub mod amdxdna;
// Plans and lowers MIL everywhere; runs it on Apple platforms.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod ane;
mod cpu;
// Generates code everywhere; runs it on Android.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod hexagon;
pub mod ir;
#[cfg(target_os = "linux")]
mod ivpu;
#[cfg(target_os = "linux")]
mod linux;
mod palette;
mod session;
#[cfg(target_os = "linux")]
mod xdna;

// The NPU backend of the platform.
#[cfg(target_vendor = "apple")]
use ane as device;
#[cfg(target_os = "android")]
use hexagon as device;
#[cfg(target_os = "linux")]
use linux as device;

use std::fmt;

pub use ir::{
    Bf16, DType, Element, F16, Graph, NodeId, Op, P4_PALETTE, Q4_BLOCK, Reduce, TensorType, Unary,
    dequantize_q4, quantize_q4, quantize_q8,
};
pub use palette::{add_moments, dequantize_p4, quantize_p4};
pub use session::{Entry, Fallback, Session, SessionDesc};

/// An NPU that sessions run on.
#[derive(Clone, Debug)]
pub struct Device {
    /// Human-readable name.
    pub name: String,
    /// How the library reaches it.
    pub driver: String,
    /// Further facts, named in the device's own terms.
    pub details: Vec<(String, String)>,
}

/// The NPU that [`Session::new`] runs on, or why sessions run on the CPU.
pub fn device() -> Result<Device, NotSupportedError> {
    #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
    return device::device();
    #[cfg(not(any(target_os = "linux", target_vendor = "apple", target_os = "android")))]
    Err(NotSupportedError::NoSupportedDeviceFound)
}

/// Error from the underlying platform during initialization.
#[derive(Debug)]
pub struct PlatformError(String);

impl PlatformError {
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PlatformError {}

#[derive(Debug)]
pub enum NotSupportedError {
    Platform(PlatformError),
    NoSupportedDeviceFound,
    /// A device node exists, but the process may not open it.
    /// Typically the user is missing the `render` group.
    PermissionDenied(std::path::PathBuf),
}

impl fmt::Display for NotSupportedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Platform(ref e) => write!(f, "platform error: {e}"),
            Self::NoSupportedDeviceFound => f.write_str("no supported device found"),
            Self::PermissionDenied(ref path) => write!(
                f,
                "permission denied opening {} (is the user in the `render` group?)",
                path.display()
            ),
        }
    }
}

impl std::error::Error for NotSupportedError {}

impl From<PlatformError> for NotSupportedError {
    fn from(error: PlatformError) -> Self {
        Self::Platform(error)
    }
}
