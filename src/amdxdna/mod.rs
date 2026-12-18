//! Backend for AMD XDNA NPUs through the `amdxdna` DRM accel driver.
//!
//! Resources follow the [blade](https://github.com/kvark/blade) conventions:
//! they are plain `Copy` handles, created and destroyed explicitly through a
//! [`Context`].

pub mod pdi;
mod sys;

use std::{
    ffi::CStr,
    fmt, fs, io,
    mem::size_of,
    os::{
        fd::{AsRawFd as _, FromRawFd as _, OwnedFd, RawFd},
        unix::fs::OpenOptionsExt as _,
    },
    path::{Path, PathBuf},
    ptr,
};

use crate::{NotSupportedError, PlatformError};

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
    pub path: PathBuf,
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

#[derive(Clone, Copy, Debug)]
pub struct BufferPiece {
    pub buffer: Buffer,
    pub offset: u64,
}

impl From<Buffer> for BufferPiece {
    fn from(buffer: Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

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
#[derive(Clone, Copy, Debug)]
pub struct ComputeUnitDesc {
    /// The PDI, in [`Memory::Device`] memory.
    pub image: Buffer,
    pub function: u8,
}

#[derive(Debug)]
pub struct CommandEncoderDesc<'a> {
    pub name: &'a str,
    /// The hardware context that commands are submitted to.
    pub hw_context: HwContext,
}

const ACCEL_DIR: &str = "/dev/accel";
const DRIVER_NAME_PREFIX: &str = "amdxdna";
/// Operations per cycle passed at context creation; the driver only uses it
/// for QoS bookkeeping. Matches what XRT passes.
const DEFAULT_MAX_OPC: u32 = 0x800;

fn ioctl<T>(fd: RawFd, request: u64, arg: &mut T) -> io::Result<()> {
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

fn device_error(op: &str, error: io::Error) -> DeviceError {
    match error.raw_os_error() {
        Some(libc::ENOMEM) | Some(libc::ENOSPC) => DeviceError::OutOfMemory,
        Some(libc::ENODEV) => DeviceError::DeviceLost,
        _ => DeviceError::Driver(format!("{op}: {error}")),
    }
}

fn get_info<T: Default>(fd: RawFd, param: u32) -> io::Result<T> {
    let mut out = T::default();
    let mut request = sys::GetInfo {
        param,
        buffer_size: size_of::<T>() as u32,
        buffer: &mut out as *mut T as u64,
    };
    ioctl(fd, sys::DRM_IOCTL_AMDXDNA_GET_INFO, &mut request)?;
    Ok(out)
}

fn c_string(bytes: &[u8]) -> String {
    CStr::from_bytes_until_nul(bytes)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(bytes).into_owned())
}

/// Returns `(driver_name, driver_info)`.
fn query_version(fd: RawFd) -> io::Result<(String, String)> {
    let mut name = [0u8; 64];
    let mut date = [0u8; 64];
    let mut desc = [0u8; 256];
    let mut version = sys::DrmVersion {
        name_len: name.len(),
        name: name.as_mut_ptr() as u64,
        date_len: date.len(),
        date: date.as_mut_ptr() as u64,
        desc_len: desc.len(),
        desc: desc.as_mut_ptr() as u64,
        ..Default::default()
    };
    ioctl(fd, sys::DRM_IOCTL_VERSION, &mut version)?;
    let name = &name[..version.name_len.min(name.len())];
    let desc = &desc[..version.desc_len.min(desc.len())];
    Ok((
        String::from_utf8_lossy(name).into_owned(),
        format!(
            "{}.{}.{} {}",
            version.major,
            version.minor,
            version.patchlevel,
            String::from_utf8_lossy(desc)
        ),
    ))
}

/// Lists `(index, path)` of accel nodes, sorted by index.
fn accel_nodes(only: Option<u32>) -> Vec<(u32, PathBuf)> {
    let Ok(entries) = fs::read_dir(ACCEL_DIR) else {
        return Vec::new();
    };
    let mut nodes = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let index = entry
                .file_name()
                .to_str()?
                .strip_prefix("accel")?
                .parse::<u32>()
                .ok()?;
            Some((index, entry.path()))
        })
        .filter(|&(index, _)| only.is_none_or(|i| i == index))
        .collect::<Vec<_>>();
    nodes.sort();
    nodes
}

/// PCI vendor, device and revision IDs of the accel nodes that a context of
/// `desc` tries, in turn, without opening them.
pub fn pci_ids(desc: &ContextDesc) -> Vec<[u16; 3]> {
    let nodes = accel_nodes(desc.device_index).into_iter();
    nodes.map(|(index, _)| pci_id(index)).collect()
}

/// Reads PCI vendor, device, and revision IDs of an accel node from sysfs.
fn pci_id(index: u32) -> [u16; 3] {
    let dir = Path::new("/sys/class/accel")
        .join(format!("accel{index}"))
        .join("device");
    let read = |name: &str| {
        fs::read_to_string(dir.join(name))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
            .unwrap_or(0)
    };
    [read("vendor"), read("device"), read("revision")]
}

fn device_name([vendor, device, revision]: [u16; 3]) -> String {
    match (vendor, device) {
        (0x1022, 0x1502) => "AMD NPU1 (XDNA, Phoenix/Hawk Point)".to_string(),
        (0x1022, 0x17f0) => format!("AMD XDNA 2 NPU (Strix and later) rev {revision:02x}"),
        _ => format!("AMD NPU [{vendor:04x}:{device:04x}] rev {revision:02x}"),
    }
}

fn query_capabilities(fd: RawFd) -> io::Result<Capabilities> {
    let meta: sys::QueryAieMetadata = get_info(fd, sys::DRM_AMDXDNA_QUERY_AIE_METADATA)?;
    let rows = |t: sys::QueryAieTileMetadata| TileRows {
        start: t.row_start,
        count: t.row_count,
        dma_channels: t.dma_channel_count,
        locks: t.lock_count,
        events: t.event_reg_count,
    };
    let firmware_version =
        get_info::<sys::QueryFirmwareVersion>(fd, sys::DRM_AMDXDNA_QUERY_FIRMWARE_VERSION)
            .map(|v| [v.major, v.minor, v.patch, v.build])
            .inspect_err(|e| log::info!("Firmware version query failed: {e}"))
            .ok();
    let clocks = get_info::<sys::QueryClockMetadata>(fd, sys::DRM_AMDXDNA_QUERY_CLOCK_METADATA)
        .map(|c| {
            [c.mp_npu_clock, c.h_clock]
                .iter()
                .map(|clock| Clock {
                    name: c_string(&clock.name),
                    frequency_mhz: clock.freq_mhz,
                })
                .collect()
        })
        .inspect_err(|e| log::info!("Clock query failed: {e}"))
        .unwrap_or_default();
    Ok(Capabilities {
        array: ArrayInfo {
            version: [meta.version.major, meta.version.minor],
            columns: meta.cols,
            rows: meta.rows,
            shim: rows(meta.shim),
            mem: rows(meta.mem),
            core: rows(meta.core),
        },
        firmware_version,
        clocks,
    })
}

/// Maps `size` bytes of a BO at an address aligned to `align` (a power of two).
unsafe fn map_aligned(fd: RawFd, offset: u64, size: usize, align: usize) -> io::Result<*mut u8> {
    debug_assert!(align.is_power_of_two());
    let reserve_size = size + align;
    unsafe {
        let reserve = libc::mmap(
            ptr::null_mut(),
            reserve_size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if reserve == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let start = reserve as usize;
        let aligned = (start + align - 1) & !(align - 1);
        let mapped = libc::mmap(
            aligned as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            offset as libc::off_t,
        );
        if mapped == libc::MAP_FAILED {
            let error = io::Error::last_os_error();
            libc::munmap(reserve, reserve_size);
            return Err(error);
        }
        if aligned > start {
            libc::munmap(reserve, aligned - start);
        }
        let end = aligned + size;
        let reserve_end = start + reserve_size;
        if reserve_end > end {
            libc::munmap(end as *mut libc::c_void, reserve_end - end);
        }
        Ok(mapped as *mut u8)
    }
}

unsafe fn map(fd: RawFd, offset: u64, size: usize) -> io::Result<*mut u8> {
    let mapped = unsafe {
        libc::mmap(
            ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            offset as libc::off_t,
        )
    };
    if mapped == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(mapped as *mut u8)
    }
}

/// Writes back and invalidates the cache lines over a range.
#[cfg(target_arch = "x86_64")]
fn flush_cache(data: *const u8, size: usize) {
    use std::arch::x86_64::{_mm_clflush, _mm_mfence};
    const LINE: usize = 64;
    let start = data as usize & !(LINE - 1);
    let end = data as usize + size;
    // `clflush` is in the x86-64 baseline and ordered with respect to writes;
    // the fences order it with everything else.
    unsafe {
        _mm_mfence();
        for line in (start..end).step_by(LINE) {
            _mm_clflush(line as *const u8);
        }
        _mm_mfence();
    }
}

fn page_size() -> u64 {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

/// The per-context device heap that [`Memory::Device`] buffers come from.
#[derive(Debug)]
struct Heap {
    handle: u32,
    data: *mut u8,
    size: usize,
    device_address: u64,
}

pub struct Context {
    file: fs::File,
    info: DeviceInformation,
    capabilities: Capabilities,
    heap: Heap,
}

// The raw pointers refer to driver mappings that live as long as the context.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("info", &self.info)
            .field("heap", &self.heap)
            .finish()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    handle: u32,
    data: *mut u8,
    size: u64,
    device_address: u64,
    /// Size of the CPU mapping owned by this buffer; zero when the buffer
    /// lives inside the device heap mapping.
    mapping_size: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

#[cfg(test)]
impl Buffer {
    /// A buffer of no memory, to encode commands for.
    pub(crate) fn unbacked(size: usize) -> Self {
        Self {
            handle: 0,
            data: ptr::null_mut(),
            size: size as u64,
            device_address: 1 << 32,
            mapping_size: 0,
        }
    }
}

impl Buffer {
    /// CPU pointer to the start of the buffer.
    pub fn data(&self) -> *mut u8 {
        self.data
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Address of the buffer as seen by the NPU.
    pub fn device_address(&self) -> u64 {
        self.device_address
    }
}

/// A hardware context: a partition of the AIE array owned by this process,
/// plus the timeline that its commands complete on.
#[derive(Clone, Copy, Debug)]
pub struct HwContext {
    handle: u32,
    /// Timeline that submissions to this context signal.
    syncobj: u32,
}

const COMMAND_BUFFER_SIZE: u64 = 4096;
/// The opcode of the firmware's kernel that runs a transaction.
const OPCODE_TRANSACTION: u64 = 3;
/// Buffer arguments a transaction can take.
pub const TRANSACTION_ARGUMENTS: usize = 5;

/// Records commands for a hardware context into a command buffer.
pub struct CommandEncoder {
    name: String,
    hw_context: HwContext,
    buffer: Buffer,
    /// Handles of the buffers the recorded command references. The driver
    /// keeps them alive and pinned while the command runs.
    buffers: Vec<u32>,
    recorded: bool,
}

impl CommandEncoder {
    pub fn start(&mut self) {
        self.buffers.clear();
        self.recorded = false;
    }

    /// Records a run of compute unit `compute_unit` with the given register
    /// map (its kernel arguments). `buffers` must list every buffer the
    /// arguments point into.
    ///
    /// The driver takes one command per submission for now.
    pub fn dispatch(&mut self, compute_unit: u32, registers: &[u32], buffers: &[Buffer]) {
        assert!(
            !self.recorded,
            "Only one command per submission is supported"
        );
        assert!(compute_unit < 32);
        assert!(
            registers.len() <= sys::ERT_START_CU_MAX_PAYLOAD_WORDS,
            "Register map of {} words exceeds the firmware limit",
            registers.len()
        );
        let words = self.buffer.data as *mut u32;
        unsafe {
            words.add(1).write(1 << compute_unit);
            ptr::copy_nonoverlapping(registers.as_ptr(), words.add(2), registers.len());
            // The header goes last: it carries the "new" state.
            words.write_volatile(sys::ert_header(
                sys::ERT_CMD_STATE_NEW,
                1 + registers.len() as u32,
                sys::ERT_START_CU,
            ));
        }
        self.buffers.extend(buffers.iter().map(|b| b.handle));
        self.recorded = true;
    }

    /// Records a run of a transaction, `words` long in `instructions`, by the
    /// firmware on compute unit 0. Address patches name `arguments` by index.
    pub fn transaction(&mut self, instructions: Buffer, words: u32, arguments: &[Buffer]) {
        assert!(arguments.len() <= TRANSACTION_ARGUMENTS);
        let split = |value: u64| [value as u32, (value >> 32) as u32];
        let mut registers = Vec::with_capacity(5 + 2 * TRANSACTION_ARGUMENTS);
        registers.extend(split(OPCODE_TRANSACTION));
        registers.extend(split(instructions.device_address()));
        registers.push(words);
        for i in 0..TRANSACTION_ARGUMENTS {
            registers.extend(split(arguments.get(i).map_or(0, |b| b.device_address())));
        }
        let buffers: Vec<Buffer> = std::iter::once(instructions)
            .chain(arguments.to_vec())
            .collect();
        self.dispatch(0, &registers, &buffers);
    }
}

/// A submitted command. Its final state is read from the encoder's command
/// buffer, so wait for it before recording into that encoder again.
#[derive(Clone, Debug)]
pub struct SyncPoint {
    syncobj: u32,
    seq: u64,
    command: *const u32,
}

unsafe impl Send for SyncPoint {}
unsafe impl Sync for SyncPoint {}

impl Context {
    pub fn init(desc: ContextDesc) -> Result<Self, NotSupportedError> {
        let mut denied = None;
        for (index, path) in accel_nodes(desc.device_index) {
            let file = match fs::OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(&path)
            {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                    log::warn!("Permission denied opening {}", path.display());
                    denied = Some(path);
                    continue;
                }
                Err(e) => {
                    log::warn!("Failed to open {}: {e}", path.display());
                    continue;
                }
            };
            let (driver_name, driver_info) = match query_version(file.as_raw_fd()) {
                Ok(version) => version,
                Err(e) => {
                    log::warn!("Failed to query the driver of {}: {e}", path.display());
                    continue;
                }
            };
            if !driver_name.starts_with(DRIVER_NAME_PREFIX) {
                log::info!("Skipping {}: driver {driver_name}", path.display());
                continue;
            }
            let pci_id = pci_id(index);
            let info = DeviceInformation {
                device_name: device_name(pci_id),
                driver_name,
                driver_info,
                path,
                pci_id,
            };
            return Self::init_device(file, info, &desc).map_err(Into::into);
        }
        Err(match denied {
            Some(path) => NotSupportedError::PermissionDenied(path),
            None => NotSupportedError::NoSupportedDeviceFound,
        })
    }

    fn init_device(
        file: fs::File,
        info: DeviceInformation,
        desc: &ContextDesc,
    ) -> Result<Self, PlatformError> {
        let fd = file.as_raw_fd();
        let capabilities = query_capabilities(fd)
            .map_err(|e| PlatformError::new(format!("capability query failed: {e}")))?;
        let heap = Self::create_heap(fd, desc.heap_size)
            .map_err(|e| PlatformError::new(format!("device heap creation failed: {e}")))?;
        log::info!(
            "Initialized {} ({}) at {}, heap of {} MiB at device address {:#x}",
            info.device_name,
            info.driver_info,
            info.path.display(),
            heap.size >> 20,
            heap.device_address,
        );
        Ok(Self {
            file,
            info,
            capabilities,
            heap,
        })
    }

    fn create_heap(fd: RawFd, size: u64) -> io::Result<Heap> {
        let mut create = sys::CreateBo {
            size,
            ty: sys::AMDXDNA_BO_DEV_HEAP,
            ..Default::default()
        };
        ioctl(fd, sys::DRM_IOCTL_AMDXDNA_CREATE_BO, &mut create)?;
        let handle = create.handle;
        let result = (|| {
            let bo = Self::bo_info(fd, handle)?;
            let size = size as usize;
            let align = size.next_power_of_two();
            let data = unsafe { map_aligned(fd, bo.map_offset, size, align)? };
            // The device address is only known once the heap is mapped.
            let bo = Self::bo_info(fd, handle)?;
            Ok(Heap {
                handle,
                data,
                size,
                device_address: bo.xdna_addr,
            })
        })();
        if result.is_err() {
            Self::close_bo(fd, handle);
        }
        result
    }

    fn bo_info(fd: RawFd, handle: u32) -> io::Result<sys::GetBoInfo> {
        let mut info = sys::GetBoInfo {
            handle,
            ..Default::default()
        };
        ioctl(fd, sys::DRM_IOCTL_AMDXDNA_GET_BO_INFO, &mut info)?;
        Ok(info)
    }

    fn close_bo(fd: RawFd, handle: u32) {
        let mut close = sys::DrmGemClose { handle, pad: 0 };
        if let Err(e) = ioctl(fd, sys::DRM_IOCTL_GEM_CLOSE, &mut close) {
            log::error!("Failed to close BO {handle}: {e}");
        }
    }

    fn fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    pub fn device_information(&self) -> &DeviceInformation {
        &self.info
    }

    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// Creates a buffer holding `data`, made visible to the NPU.
    pub fn upload<T: Copy>(
        &self,
        name: &str,
        memory: Memory,
        data: &[T],
    ) -> Result<Buffer, DeviceError> {
        let size = size_of_val(data);
        let buffer = self.create_buffer(BufferDesc {
            name,
            size: size.max(1) as u64,
            memory,
        })?;
        unsafe { (buffer.data()).copy_from_nonoverlapping(data.as_ptr() as *const u8, size) };
        self.sync_buffer(buffer.into(), buffer.size(), SyncDirection::ToDevice)?;
        Ok(buffer)
    }

    pub fn create_buffer(&self, desc: BufferDesc) -> Result<Buffer, DeviceError> {
        let ty = match desc.memory {
            Memory::Device => sys::AMDXDNA_BO_DEV,
            Memory::Shared => sys::AMDXDNA_BO_SHMEM,
        };
        let buffer = self.create_bo(ty, desc.size)?;
        log::debug!("Created buffer '{}': {buffer:?}", desc.name);
        Ok(buffer)
    }

    fn create_bo(&self, ty: u32, size: u64) -> Result<Buffer, DeviceError> {
        let fd = self.fd();
        let alloc_size = match ty {
            sys::AMDXDNA_BO_DEV => size,
            _ => size.next_multiple_of(page_size()),
        };
        let mut create = sys::CreateBo {
            size: alloc_size,
            ty,
            ..Default::default()
        };
        ioctl(fd, sys::DRM_IOCTL_AMDXDNA_CREATE_BO, &mut create)
            .map_err(|e| device_error("create BO", e))?;
        let handle = create.handle;
        let result = (|| {
            let bo = Self::bo_info(fd, handle).map_err(|e| device_error("BO info", e))?;
            let (data, mapping_size) = if bo.vaddr != 0 && bo.vaddr != sys::AMDXDNA_INVALID_ADDR {
                // Device BOs live inside the heap mapping.
                (bo.vaddr as *mut u8, 0)
            } else {
                let size = alloc_size as usize;
                let data =
                    unsafe { map(fd, bo.map_offset, size) }.map_err(|e| device_error("mmap", e))?;
                (data, size)
            };
            // The driver binds the process address space to the NPU (SVA with a
            // PASID per client), so host BOs without an `xdna_addr` are reached
            // through their CPU virtual address.
            let device_address = if bo.xdna_addr == sys::AMDXDNA_INVALID_ADDR {
                data as u64
            } else {
                bo.xdna_addr
            };
            Ok(Buffer {
                handle,
                data,
                size,
                device_address,
                mapping_size,
            })
        })();
        if result.is_err() {
            Self::close_bo(fd, handle);
        }
        result
    }

    pub fn destroy_buffer(&self, buffer: Buffer) {
        if buffer.mapping_size != 0 {
            unsafe {
                libc::munmap(buffer.data as *mut libc::c_void, buffer.mapping_size);
            }
        }
        Self::close_bo(self.fd(), buffer.handle);
    }

    /// A DMA-BUF of `buffer`'s memory, for other devices to import.
    pub fn export_buffer(&self, buffer: Buffer) -> Result<OwnedFd, DeviceError> {
        let mut prime = sys::DrmPrimeHandle {
            handle: buffer.handle,
            flags: sys::DRM_CLOEXEC | sys::DRM_RDWR,
            fd: -1,
        };
        ioctl(self.fd(), sys::DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut prime)
            .map_err(|e| device_error("export BO", e))?;
        Ok(unsafe { OwnedFd::from_raw_fd(prime.fd) })
    }

    /// Synchronizes CPU caches for `size` bytes of `piece` in `direction`.
    pub fn sync_buffer(
        &self,
        piece: BufferPiece,
        size: u64,
        direction: SyncDirection,
    ) -> Result<(), DeviceError> {
        debug_assert!(piece.offset + size <= piece.buffer.size);
        // The driver's cache maintenance is the same for both directions:
        // `clflush`, which writes back and invalidates, over the whole BO
        // whatever the range. On x86 we flush just the range ourselves.
        let _ = direction;
        #[cfg(target_arch = "x86_64")]
        {
            flush_cache(piece.data(), size as usize);
            Ok(())
        }
        // With `FROM_DEVICE` the driver additionally syncs hardware-context
        // debug buffers, and until Linux 7.0 it does so unconditionally,
        // failing with EINVAL for any other BO. We have no debug buffers, so
        // always ask for `TO_DEVICE`.
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut sync = sys::SyncBo {
                handle: piece.buffer.handle,
                direction: sys::SYNC_DIRECT_TO_DEVICE,
                offset: piece.offset,
                size,
            };
            ioctl(self.fd(), sys::DRM_IOCTL_AMDXDNA_SYNC_BO, &mut sync)
                .map_err(|e| device_error("sync BO", e))
        }
    }

    pub fn create_hw_context(&self, desc: HwContextDesc) -> Result<HwContext, DeviceError> {
        let qos = sys::QosInfo {
            priority: match desc.priority {
                Priority::Realtime => sys::AMDXDNA_QOS_REALTIME_PRIORITY,
                Priority::High => sys::AMDXDNA_QOS_HIGH_PRIORITY,
                Priority::Normal => sys::AMDXDNA_QOS_NORMAL_PRIORITY,
                Priority::Low => sys::AMDXDNA_QOS_LOW_PRIORITY,
            },
            ..Default::default()
        };
        let mut create = sys::CreateHwctx {
            qos_p: &qos as *const sys::QosInfo as u64,
            max_opc: DEFAULT_MAX_OPC,
            num_tiles: desc.num_tiles,
            ..Default::default()
        };
        ioctl(self.fd(), sys::DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &mut create)
            .map_err(|e| device_error("create hardware context", e))?;
        let context = HwContext {
            handle: create.handle,
            syncobj: create.syncobj_handle,
        };
        log::debug!("Created hardware context '{}': {context:?}", desc.name);
        Ok(context)
    }

    pub fn destroy_hw_context(&self, context: HwContext) {
        let mut destroy = sys::DestroyHwctx {
            handle: context.handle,
            pad: 0,
        };
        if let Err(e) = ioctl(
            self.fd(),
            sys::DRM_IOCTL_AMDXDNA_DESTROY_HWCTX,
            &mut destroy,
        ) {
            log::error!("Failed to destroy hardware context {}: {e}", context.handle);
        }
    }

    /// Programs the compute units of a hardware context. Can be done once per
    /// context. The images are flushed to the device here.
    pub fn configure_hw_context(
        &self,
        context: HwContext,
        units: &[ComputeUnitDesc],
    ) -> Result<(), DeviceError> {
        let mut param = Vec::with_capacity(
            size_of::<sys::HwctxParamConfigCu>() + units.len() * size_of::<sys::CuConfig>(),
        );
        param.extend_from_slice(&(units.len() as u16).to_ne_bytes());
        param.extend_from_slice(&[0; 6]);
        for unit in units {
            self.sync_buffer(unit.image.into(), unit.image.size, SyncDirection::ToDevice)?;
            param.extend_from_slice(&unit.image.handle.to_ne_bytes());
            param.push(unit.function);
            param.extend_from_slice(&[0; 3]);
        }
        let mut config = sys::ConfigHwctx {
            handle: context.handle,
            param_type: sys::DRM_AMDXDNA_HWCTX_CONFIG_CU,
            param_val: param.as_ptr() as u64,
            param_val_size: param.len() as u32,
            pad: 0,
        };
        ioctl(self.fd(), sys::DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &mut config)
            .map_err(|e| device_error("configure compute units", e))
    }

    pub fn create_command_encoder(
        &self,
        desc: CommandEncoderDesc,
    ) -> Result<CommandEncoder, DeviceError> {
        let buffer = self.create_bo(sys::AMDXDNA_BO_CMD, COMMAND_BUFFER_SIZE)?;
        Ok(CommandEncoder {
            name: desc.name.to_string(),
            hw_context: desc.hw_context,
            buffer,
            buffers: Vec::new(),
            recorded: false,
        })
    }

    pub fn destroy_command_encoder(&self, encoder: &mut CommandEncoder) {
        self.destroy_buffer(encoder.buffer);
    }

    pub fn submit(&self, encoder: &mut CommandEncoder) -> Result<SyncPoint, DeviceError> {
        assert!(encoder.recorded, "Nothing recorded in '{}'", encoder.name);
        let mut exec = sys::ExecCmd {
            hwctx: encoder.hw_context.handle,
            ty: sys::AMDXDNA_CMD_SUBMIT_EXEC_BUF,
            cmd_handles: encoder.buffer.handle as u64,
            args: encoder.buffers.as_ptr() as u64,
            cmd_count: 1,
            arg_count: encoder.buffers.len() as u32,
            ..Default::default()
        };
        ioctl(self.fd(), sys::DRM_IOCTL_AMDXDNA_EXEC_CMD, &mut exec)
            .map_err(|e| device_error("submit", e))?;
        encoder.recorded = false;
        Ok(SyncPoint {
            syncobj: encoder.hw_context.syncobj,
            seq: exec.seq,
            command: encoder.buffer.data as *const u32,
        })
    }

    /// Whether the driver has marked a submission as ended, from its command
    /// header in memory, without a system call: [`Self::wait_for`] then says
    /// how it ended.
    pub fn ended(&self, sync_point: &SyncPoint) -> bool {
        let header = unsafe { sync_point.command.read_volatile() };
        !matches!(
            sys::ert_header_state(header),
            sys::ERT_CMD_STATE_NEW
                | sys::ERT_CMD_STATE_QUEUED
                | sys::ERT_CMD_STATE_RUNNING
                | sys::ERT_CMD_STATE_SUBMITTED
        )
    }

    /// Waits for a submission to finish. Returns `Ok(false)` on timeout, and
    /// an error if the command finished in any state but "completed".
    pub fn wait_for(&self, sync_point: &SyncPoint, timeout_ms: u32) -> Result<bool, DeviceError> {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        #[allow(clippy::useless_conversion)] // `time_t` and `c_long` are 32-bit on some targets
        let deadline = (i64::from(now.tv_sec) * 1_000_000_000 + i64::from(now.tv_nsec))
            .saturating_add(timeout_ms as i64 * 1_000_000);
        let handles = [sync_point.syncobj];
        let points = [sync_point.seq];
        let mut wait = sys::DrmSyncobjTimelineWait {
            handles: handles.as_ptr() as u64,
            points: points.as_ptr() as u64,
            timeout_nsec: deadline,
            count_handles: 1,
            flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL
                | sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            ..Default::default()
        };
        match ioctl(self.fd(), sys::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &mut wait) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(libc::ETIME) => return Ok(false),
            Err(e) => return Err(device_error("wait", e)),
        }
        // The driver writes the final state into the command header.
        let header = unsafe { sync_point.command.read_volatile() };
        match sys::ert_header_state(header) {
            sys::ERT_CMD_STATE_COMPLETED => Ok(true),
            state => Err(DeviceError::Driver(format!(
                "command finished in state '{}' ({state})",
                sys::ert_state_name(state)
            ))),
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.heap.data as *mut libc::c_void, self.heap.size);
        }
        Self::close_bo(self.fd(), self.heap.handle);
    }
}
