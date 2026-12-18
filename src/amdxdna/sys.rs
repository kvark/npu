//! Raw kernel interface of the `amdxdna` DRM accel driver.
//!
//! Mirrors `/usr/include/drm/amdxdna_accel.h` and the parts of `drm.h` we need.
//! Layouts are checked against the C sizes at compile time.
#![allow(dead_code)]

use std::mem::size_of;

const fn ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'd' as u64) << 8) | nr
}
const fn iow<T>(nr: u64) -> u64 {
    ioc(1, nr, size_of::<T>())
}
const fn iowr<T>(nr: u64) -> u64 {
    ioc(3, nr, size_of::<T>())
}

const DRM_COMMAND_BASE: u64 = 0x40;

// --- generic DRM ---

#[repr(C)]
#[derive(Debug, Default)]
pub struct DrmVersion {
    pub major: i32,
    pub minor: i32,
    pub patchlevel: i32,
    pub name_len: usize,
    pub name: u64,
    pub date_len: usize,
    pub date: u64,
    pub desc_len: usize,
    pub desc: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct DrmSyncobjTimelineWait {
    pub handles: u64,
    pub points: u64,
    /// Absolute CLOCK_MONOTONIC time.
    pub timeout_nsec: i64,
    pub count_handles: u32,
    pub flags: u32,
    pub first_signaled: u32,
    pub pad: u32,
    pub deadline_nsec: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

pub const DRM_CLOEXEC: u32 = 0o2000000;
pub const DRM_RDWR: u32 = 0o2;

pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;

pub const DRM_IOCTL_VERSION: u64 = iowr::<DrmVersion>(0x00);
pub const DRM_IOCTL_GEM_CLOSE: u64 = iow::<DrmGemClose>(0x09);
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u64 = iowr::<DrmPrimeHandle>(0x2D);
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: u64 = iowr::<DrmSyncobjTimelineWait>(0xCA);

// --- ERT command packets (from XRT's `ert.h`) ---

/// Packet header: state [3:0], extra CU masks [11:10], payload word count
/// [22:12], opcode [27:23], type [31:28].
pub const fn ert_header(state: u32, count: u32, opcode: u32) -> u32 {
    state | (count << 12) | (opcode << 23)
}
pub const fn ert_header_state(header: u32) -> u32 {
    header & 0xF
}

pub const ERT_START_CU: u32 = 0;
pub const ERT_START_NPU: u32 = 20;

pub const ERT_CMD_STATE_NEW: u32 = 1;
pub const ERT_CMD_STATE_QUEUED: u32 = 2;
pub const ERT_CMD_STATE_RUNNING: u32 = 3;
pub const ERT_CMD_STATE_COMPLETED: u32 = 4;
pub const ERT_CMD_STATE_SUBMITTED: u32 = 7;

pub fn ert_state_name(state: u32) -> &'static str {
    match state {
        1 => "new",
        2 => "queued",
        3 => "running",
        4 => "completed",
        5 => "error",
        6 => "abort",
        7 => "submitted",
        8 => "timeout",
        9 => "no response",
        10 => "soft kernel error",
        _ => "unknown",
    }
}

/// Maximum register-map words the firmware accepts for `ERT_START_CU`
/// (`execute_buffer_req::payload` in the driver).
pub const ERT_START_CU_MAX_PAYLOAD_WORDS: usize = 19;

// --- amdxdna ---

/// Returned in `vaddr`/`xdna_addr` when the address is not (yet) known.
pub const AMDXDNA_INVALID_ADDR: u64 = !0;

pub const AMDXDNA_QOS_REALTIME_PRIORITY: u32 = 0x100;
pub const AMDXDNA_QOS_HIGH_PRIORITY: u32 = 0x180;
pub const AMDXDNA_QOS_NORMAL_PRIORITY: u32 = 0x200;
pub const AMDXDNA_QOS_LOW_PRIORITY: u32 = 0x280;

#[repr(C)]
#[derive(Debug, Default)]
pub struct QosInfo {
    pub gops: u32,
    pub fps: u32,
    pub dma_bandwidth: u32,
    pub latency: u32,
    pub frame_exec_time: u32,
    pub priority: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct CreateHwctx {
    pub ext: u64,
    pub ext_flags: u64,
    pub qos_p: u64,
    pub umq_bo: u32,
    pub log_buf_bo: u32,
    pub max_opc: u32,
    pub num_tiles: u32,
    pub mem_size: u32,
    pub umq_doorbell: u32,
    pub handle: u32,
    pub syncobj_handle: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct DestroyHwctx {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct CuConfig {
    pub cu_bo: u32,
    pub cu_func: u8,
    pub pad: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct ConfigHwctx {
    pub handle: u32,
    pub param_type: u32,
    pub param_val: u64,
    pub param_val_size: u32,
    pub pad: u32,
}

pub const DRM_AMDXDNA_HWCTX_CONFIG_CU: u32 = 0;

/// `amdxdna_hwctx_param_config_cu` header; followed by `num_cus` [`CuConfig`]s.
#[repr(C)]
#[derive(Debug, Default)]
pub struct HwctxParamConfigCu {
    pub num_cus: u16,
    pub pad: [u16; 3],
}

pub const AMDXDNA_BO_SHMEM: u32 = 1;
pub const AMDXDNA_BO_DEV_HEAP: u32 = 2;
pub const AMDXDNA_BO_DEV: u32 = 3;
pub const AMDXDNA_BO_CMD: u32 = 4;

#[repr(C)]
#[derive(Debug, Default)]
pub struct CreateBo {
    pub flags: u64,
    pub vaddr: u64,
    pub size: u64,
    pub ty: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct GetBoInfo {
    pub ext: u64,
    pub ext_flags: u64,
    pub handle: u32,
    pub pad: u32,
    pub map_offset: u64,
    pub vaddr: u64,
    pub xdna_addr: u64,
}

pub const SYNC_DIRECT_TO_DEVICE: u32 = 0;
pub const SYNC_DIRECT_FROM_DEVICE: u32 = 1;

#[repr(C)]
#[derive(Debug, Default)]
pub struct SyncBo {
    pub handle: u32,
    pub direction: u32,
    pub offset: u64,
    pub size: u64,
}

pub const AMDXDNA_CMD_SUBMIT_EXEC_BUF: u32 = 0;

#[repr(C)]
#[derive(Debug, Default)]
pub struct ExecCmd {
    pub ext: u64,
    pub ext_flags: u64,
    pub hwctx: u32,
    pub ty: u32,
    pub cmd_handles: u64,
    pub args: u64,
    pub cmd_count: u32,
    pub arg_count: u32,
    pub seq: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct GetInfo {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

pub const DRM_AMDXDNA_QUERY_AIE_METADATA: u32 = 1;
pub const DRM_AMDXDNA_QUERY_AIE_VERSION: u32 = 2;
pub const DRM_AMDXDNA_QUERY_CLOCK_METADATA: u32 = 3;
pub const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryAieVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryAieTileMetadata {
    pub row_count: u16,
    pub row_start: u16,
    pub dma_channel_count: u16,
    pub lock_count: u16,
    pub event_reg_count: u16,
    pub pad: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryAieMetadata {
    pub col_size: u32,
    pub cols: u16,
    pub rows: u16,
    pub version: QueryAieVersion,
    pub core: QueryAieTileMetadata,
    pub mem: QueryAieTileMetadata,
    pub shim: QueryAieTileMetadata,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryClock {
    pub name: [u8; 16],
    pub freq_mhz: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryClockMetadata {
    pub mp_npu_clock: QueryClock,
    pub h_clock: QueryClock,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryFirmwareVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: u32,
}

pub const DRM_IOCTL_AMDXDNA_CREATE_HWCTX: u64 = iowr::<CreateHwctx>(DRM_COMMAND_BASE);
pub const DRM_IOCTL_AMDXDNA_DESTROY_HWCTX: u64 = iowr::<DestroyHwctx>(DRM_COMMAND_BASE + 1);
pub const DRM_IOCTL_AMDXDNA_CONFIG_HWCTX: u64 = iowr::<ConfigHwctx>(DRM_COMMAND_BASE + 2);
pub const DRM_IOCTL_AMDXDNA_CREATE_BO: u64 = iowr::<CreateBo>(DRM_COMMAND_BASE + 3);
pub const DRM_IOCTL_AMDXDNA_GET_BO_INFO: u64 = iowr::<GetBoInfo>(DRM_COMMAND_BASE + 4);
pub const DRM_IOCTL_AMDXDNA_SYNC_BO: u64 = iowr::<SyncBo>(DRM_COMMAND_BASE + 5);
pub const DRM_IOCTL_AMDXDNA_EXEC_CMD: u64 = iowr::<ExecCmd>(DRM_COMMAND_BASE + 6);
pub const DRM_IOCTL_AMDXDNA_GET_INFO: u64 = iowr::<GetInfo>(DRM_COMMAND_BASE + 7);

// Sizes of the C structs on x86_64 / aarch64.
const _: () = {
    assert!(size_of::<DrmVersion>() == 64);
    assert!(size_of::<DrmGemClose>() == 8);
    assert!(size_of::<DrmPrimeHandle>() == 12);
    assert!(DRM_IOCTL_PRIME_HANDLE_TO_FD == 0xC00C_642D);
    assert!(size_of::<DrmSyncobjTimelineWait>() == 48);
    assert!(size_of::<QosInfo>() == 24);
    assert!(size_of::<CreateHwctx>() == 56);
    assert!(size_of::<DestroyHwctx>() == 8);
    assert!(size_of::<CuConfig>() == 8);
    assert!(size_of::<ConfigHwctx>() == 24);
    assert!(size_of::<CreateBo>() == 32);
    assert!(size_of::<GetBoInfo>() == 48);
    assert!(size_of::<SyncBo>() == 24);
    assert!(size_of::<ExecCmd>() == 56);
    assert!(size_of::<GetInfo>() == 16);
    assert!(size_of::<QueryAieVersion>() == 8);
    assert!(size_of::<QueryAieTileMetadata>() == 16);
    assert!(size_of::<QueryAieMetadata>() == 64);
    assert!(size_of::<QueryClock>() == 24);
    assert!(size_of::<QueryClockMetadata>() == 48);
    assert!(size_of::<QueryFirmwareVersion>() == 16);
    // Cross-check against the value the Python probe derived from the header.
    assert!(DRM_IOCTL_AMDXDNA_GET_INFO == 0xC010_6447);
};
