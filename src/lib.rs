//! NPU abstraction.
//!
//! Models are expressed in an operation-based [IR](ir) and run by a
//! [`Session`]. Neural processing units are driven without a vendor runtime:
//! AMD XDNA through the `amdxdna` kernel driver and Intel's NPU 4 through
//! `intel_vpu` on Linux, and the Apple Neural Engine through its system
//! framework on macOS and iOS. The host CPU runs whatever a device cannot.
//!
//! Resources of the XDNA driver follow the
//! [blade](https://github.com/kvark/blade) conventions: they are plain `Copy`
//! handles, created and destroyed explicitly through its `Context`.

pub mod aie2;
#[cfg(target_os = "linux")]
pub mod amdxdna;
#[cfg(target_vendor = "apple")]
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

#[cfg(target_os = "linux")]
pub use amdxdna::{Buffer, CommandEncoder, Context, HwContext, SyncPoint};
pub use ir::{
    Bf16, DType, Element, F16, Graph, NodeId, Op, Q4_BLOCK, Reduce, TensorType, Unary,
    dequantize_q4, quantize_q4, quantize_q8,
};
pub use session::{Entry, Session, SessionDesc};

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

/// Error indicating an NPU device failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    /// The device has been lost and can no longer be used.
    DeviceLost,
    /// The device (or its memory heap) ran out of memory.
    OutOfMemory,
    /// The driver rejected the request.
    Driver(String),
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DeviceLost => f.write_str("device lost"),
            Self::OutOfMemory => f.write_str("out of memory"),
            Self::Driver(ref message) => write!(f, "driver error: {message}"),
        }
    }
}

impl std::error::Error for DeviceError {}

#[derive(Clone, Debug)]
pub struct ContextDesc {
    /// Force selection of a specific device, by its accel node index
    /// (`/dev/accel/accel{N}`).
    pub device_index: Option<u32>,
    /// Size of the device memory heap that [`Memory::Device`] buffers are
    /// sub-allocated from. The driver caps it (64 MiB on XDNA1).
    pub heap_size: u64,
}

impl Default for ContextDesc {
    fn default() -> Self {
        Self {
            device_index: None,
            heap_size: 64 << 20,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DeviceInformation {
    /// Human-readable name of the NPU.
    pub device_name: String,
    /// The kernel driver used to talk to the NPU.
    pub driver_name: String,
    /// Further information about the driver.
    pub driver_info: String,
    /// The device node, e.g. `/dev/accel/accel0`.
    pub path: std::path::PathBuf,
    /// PCI vendor, device, and revision IDs.
    pub pci_id: [u16; 3],
}

/// One kind of tile in the AIE array, occupying a contiguous range of rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileRows {
    pub start: u16,
    pub count: u16,
    pub dma_channels: u16,
    pub locks: u16,
    pub events: u16,
}

/// Geometry of the AI Engine (AIE) array.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArrayInfo {
    /// AIE architecture version: 1.1 is AIE-ML (XDNA1), 2.0 is AIE2P (XDNA2).
    pub version: [u32; 2],
    pub columns: u16,
    pub rows: u16,
    /// Interface tiles that move data between the array and memory.
    pub shim: TileRows,
    /// Memory tiles.
    pub mem: TileRows,
    /// Compute tiles.
    pub core: TileRows,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Clock {
    pub name: String,
    pub frequency_mhz: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    pub array: ArrayInfo,
    /// NPU firmware version: major, minor, patch, build.
    pub firmware_version: Option<[u32; 4]>,
    pub clocks: Vec<Clock>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// Sub-allocated from the per-context device heap, which the firmware maps
    /// into a device address window. Used for instruction streams and
    /// configuration images; the heap is small.
    Device,
    /// Regular host memory. The NPU reaches it through the IOMMU at the same
    /// virtual address as the CPU (shared virtual addressing).
    Shared,
}

#[derive(Debug)]
pub struct BufferDesc<'a> {
    pub name: &'a str,
    pub size: u64,
    pub memory: Memory,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug)]
pub struct BufferPiece {
    pub buffer: Buffer,
    pub offset: u64,
}

#[cfg(target_os = "linux")]
impl From<Buffer> for BufferPiece {
    fn from(buffer: Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

#[cfg(target_os = "linux")]
impl BufferPiece {
    /// CPU pointer to this piece.
    pub fn data(&self) -> *mut u8 {
        debug_assert!(self.offset <= self.buffer.size());
        unsafe { self.buffer.data().add(self.offset as usize) }
    }
    /// Address of this piece as seen by the NPU.
    pub fn device_address(&self) -> u64 {
        self.buffer.device_address() + self.offset
    }
}

#[cfg(target_os = "linux")]
impl Buffer {
    pub fn at(self, offset: u64) -> BufferPiece {
        BufferPiece {
            buffer: self,
            offset,
        }
    }
}

/// Direction of a cache synchronization between the CPU and the NPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncDirection {
    /// Make CPU writes visible to the NPU.
    ToDevice,
    /// Make NPU writes visible to the CPU.
    FromDevice,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    Realtime,
    High,
    #[default]
    Normal,
    Low,
}

#[derive(Debug)]
pub struct HwContextDesc<'a> {
    pub name: &'a str,
    /// Number of compute tiles to reserve. The driver rounds this up to
    /// whole columns of the array.
    pub num_tiles: u32,
    pub priority: Priority,
}

/// A compute unit (CU) of a hardware context: a configuration image (PDI)
/// that programs the partition, plus the firmware function to run it with.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug)]
pub struct ComputeUnitDesc {
    /// The PDI, in [`Memory::Device`] memory.
    pub image: Buffer,
    pub function: u8,
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct CommandEncoderDesc<'a> {
    pub name: &'a str,
    /// The hardware context that commands are submitted to.
    pub hw_context: HwContext,
}
