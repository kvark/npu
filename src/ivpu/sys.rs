//! Raw kernel interface of the `intel_vpu` DRM accel driver.
//!
//! Mirrors `/usr/include/drm/ivpu_accel.h`; layouts are checked against the
//! C sizes at compile time.

use std::{io, mem::size_of, os::fd::RawFd};

const fn ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'd' as u64) << 8) | nr
}
const fn iow<T>(nr: u64) -> u64 {
    ioc(1, DRM_COMMAND_BASE + nr, size_of::<T>())
}
const fn iowr<T>(nr: u64) -> u64 {
    ioc(3, DRM_COMMAND_BASE + nr, size_of::<T>())
}

const DRM_COMMAND_BASE: u64 = 0x40;

#[repr(C)]
#[derive(Debug, Default)]
pub struct GetParam {
    pub param: u32,
    pub index: u32,
    pub value: u64,
}

pub const PARAM_DEVICE_ID: u32 = 0;
pub const PARAM_DEVICE_REVISION: u32 = 1;
pub const PARAM_CORE_CLOCK_RATE: u32 = 3;
pub const PARAM_FW_API_VERSION: u32 = 8;
pub const PARAM_UNIQUE_INFERENCE_ID: u32 = 10;
pub const PARAM_TILE_CONFIG: u32 = 11;
/// Index of [`PARAM_FW_API_VERSION`] for the job command interface.
pub const API_JOB_COMMANDS: u32 = 3;
/// Index of [`PARAM_FW_API_VERSION`] for inferences.
pub const API_INFERENCE: u32 = 7;

#[repr(C)]
#[derive(Debug, Default)]
pub struct BoCreate {
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
    pub vpu_addr: u64,
}

pub const BO_SHAVE_MEM: u32 = 0x1;
pub const BO_MAPPABLE: u32 = 0x2;

#[repr(C)]
#[derive(Debug, Default)]
pub struct BoInfo {
    pub handle: u32,
    pub flags: u32,
    pub vpu_addr: u64,
    pub mmap_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct Submit {
    pub buffers_ptr: u64,
    pub buffer_count: u32,
    pub engine: u32,
    pub flags: u32,
    pub commands_offset: u32,
    pub priority: u32,
}

pub const ENGINE_COMPUTE: u32 = 0;

#[repr(C)]
#[derive(Debug, Default)]
pub struct BoWait {
    pub handle: u32,
    pub flags: u32,
    /// Absolute CLOCK_MONOTONIC time.
    pub timeout_ns: i64,
    pub job_status: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct GemClose {
    pub handle: u32,
    pub pad: u32,
}

pub const GET_PARAM: u64 = iowr::<GetParam>(0x00);
pub const BO_CREATE: u64 = iowr::<BoCreate>(0x02);
pub const BO_INFO: u64 = iowr::<BoInfo>(0x03);
pub const SUBMIT: u64 = iow::<Submit>(0x05);
pub const BO_WAIT: u64 = iowr::<BoWait>(0x06);
pub const GEM_CLOSE: u64 = ioc(1, 0x09, size_of::<GemClose>());

/// `drm_prime_handle`, of DRM itself: a buffer as a DMA-BUF.
#[repr(C)]
#[derive(Debug, Default)]
pub struct PrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

/// Flags of a DMA-BUF that closes on exec, and maps for writing.
pub const PRIME_FLAGS: u32 = (libc::O_CLOEXEC | libc::O_RDWR) as u32;
pub const PRIME_HANDLE_TO_FD: u64 = ioc(3, 0x2D, size_of::<PrimeHandle>());

const _: () = assert!(size_of::<GetParam>() == 16);
const _: () = assert!(size_of::<BoCreate>() == 24);
const _: () = assert!(size_of::<BoInfo>() == 32);
const _: () = assert!(size_of::<Submit>() == 32);
const _: () = assert!(size_of::<BoWait>() == 24);
const _: () = assert!(size_of::<PrimeHandle>() == 12);
const _: () = assert!(PRIME_HANDLE_TO_FD == 0xC00C_642D);

pub fn ioctl<T>(fd: RawFd, request: u64, arg: &mut T) -> io::Result<()> {
    loop {
        let ret = unsafe { libc::ioctl(fd, request as _, arg as *mut T) };
        if ret == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EINTR) | Some(libc::EAGAIN) => continue,
            _ => return Err(error),
        }
    }
}
