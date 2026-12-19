//! Runs graphs on Intel NPUs of the 40xx family, the NPU 4 of Lunar Lake,
//! through the `intel_vpu` kernel driver.
//!
//! Each run of operations that the NPU takes, such as a transformer whole,
//! is one inference, [planned](plan) and encoded when the session is made, as
//! a [schedule] that runs itself. The DPUs of the tiles take matrix products
//! and attention, of `bf16` operands into `f32` results: activations are
//! rounded as they read them, and weights as they are set. Those in `int8`
//! stay integers, as halves of 4 bits that the DPUs multiply by in turn,
//! with their scales in the weights tables, and those of
//! [`DType::P4`] stay indices of a palette that the DPUs have. The [SHAVE cores](shave) take the
//! rest, in `f32`, by [kernels] made for the graph.

mod dma;
mod dpu;
mod kernels;
mod plan;
mod schedule;
mod shave;
mod sys;

use std::{
    collections::HashMap,
    fs, io,
    os::{
        fd::{AsRawFd as _, FromRawFd as _, OwnedFd},
        unix::fs::OpenOptionsExt as _,
    },
    path::{Path, PathBuf},
};

use crate::{
    Bf16, DType, Device, F16, NotSupportedError, PlatformError,
    ir::{Graph, NodeId, Op},
    palette,
    session::Step,
};

/// The NPU 4 of Lunar Lake, of the 40xx family.
const DEVICE_40XX: u64 = 0x643e;
/// Major version of the inference interface that [`schedule`] follows.
const INFERENCE_MAJOR: u64 = 11;
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Places in a command buffer: of its header, past its first 128 bytes the
/// firmware keeps, and of the commands past it.
const COMMAND_HEADER: usize = 128;
const COMMANDS: usize = 64;
/// Places of the two timestamps around an inference.
const TIMESTAMPS: usize = 1024;
/// Ticks of timestamps in a second.
const TIMESTAMP_HZ: u64 = 19_200_000;

/// A buffer the NPU and the host share.
struct Bo {
    handle: u32,
    address: u64,
    data: *mut u8,
    size: usize,
}

// The mapping is the buffer's own, wherever its owner goes.
unsafe impl Send for Bo {}

impl Bo {
    /// The host's view, which callers write apart from what the NPU uses.
    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.data, self.size) }
    }
}

/// An open NPU of the 40xx family.
struct Npu {
    file: fs::File,
    path: PathBuf,
    /// Tiles in use: the first, up to one fused off.
    tiles: u32,
    clock_hz: u64,
}

fn platform(what: &str, e: io::Error) -> NotSupportedError {
    PlatformError::new(format!("{what}: {e}")).into()
}

impl Npu {
    /// The first NPU of the 40xx family.
    fn open() -> Result<Self, NotSupportedError> {
        let entries = fs::read_dir("/sys/class/accel")
            .map_err(|_| NotSupportedError::NoSupportedDeviceFound)?;
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|name| name.starts_with("accel"))
            .collect();
        names.sort();
        let read = |name: &str, file: &str| {
            let path = Path::new("/sys/class/accel")
                .join(name)
                .join("device")
                .join(file);
            let text = fs::read_to_string(path).ok()?;
            u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
        };
        let name = names
            .iter()
            .find(|name| {
                read(name, "vendor") == Some(0x8086) && read(name, "device") == Some(DEVICE_40XX)
            })
            .ok_or(NotSupportedError::NoSupportedDeviceFound)?;
        let path = Path::new("/dev/accel").join(name);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_CLOEXEC)
            .open(&path)
            .map_err(|e| match e.kind() {
                io::ErrorKind::PermissionDenied => {
                    NotSupportedError::PermissionDenied(path.clone())
                }
                _ => platform("open", e),
            })?;
        let mut npu = Self {
            file,
            path,
            tiles: 0,
            clock_hz: 0,
        };
        let api = npu
            .param(sys::PARAM_FW_API_VERSION, sys::API_INFERENCE)
            .map_err(|e| platform("API version", e))?;
        if api >> 16 != INFERENCE_MAJOR {
            log::info!(
                "Inference interface {}.{} is not {INFERENCE_MAJOR}",
                api >> 16,
                api & 0xFFFF
            );
            return Err(NotSupportedError::NoSupportedDeviceFound);
        }
        let fused = npu
            .param(sys::PARAM_TILE_CONFIG, 0)
            .map_err(|e| platform("tiles", e))?;
        npu.tiles = (!fused & 0x3F).trailing_ones();
        npu.clock_hz = npu
            .param(sys::PARAM_CORE_CLOCK_RATE, 0)
            .unwrap_or(TIMESTAMP_HZ);
        Ok(npu)
    }

    fn param(&self, param: u32, index: u32) -> io::Result<u64> {
        let mut request = sys::GetParam {
            param,
            index,
            value: 0,
        };
        sys::ioctl(self.file.as_raw_fd(), sys::GET_PARAM, &mut request)?;
        Ok(request.value)
    }

    fn buffer(&self, size: usize) -> io::Result<Bo> {
        self.buffer_of(size, sys::BO_MAPPABLE)
    }

    /// A buffer of the code of the SHAVE cores, in their reach.
    fn shave_buffer(&self, size: usize) -> io::Result<Bo> {
        self.buffer_of(size, sys::BO_MAPPABLE | sys::BO_SHAVE_MEM)
    }

    /// `bo` as a DMA-BUF, for another device.
    fn export(&self, bo: &Bo) -> io::Result<OwnedFd> {
        let mut prime = sys::PrimeHandle {
            handle: bo.handle,
            flags: sys::PRIME_FLAGS,
            fd: -1,
        };
        sys::ioctl(self.file.as_raw_fd(), sys::PRIME_HANDLE_TO_FD, &mut prime)?;
        Ok(unsafe { OwnedFd::from_raw_fd(prime.fd) })
    }

    fn buffer_of(&self, size: usize, flags: u32) -> io::Result<Bo> {
        let fd = self.file.as_raw_fd();
        let size = size.max(1).next_multiple_of(4096);
        let mut create = sys::BoCreate {
            size: size as u64,
            flags,
            ..Default::default()
        };
        sys::ioctl(fd, sys::BO_CREATE, &mut create)?;
        let mut info = sys::BoInfo {
            handle: create.handle,
            ..Default::default()
        };
        sys::ioctl(fd, sys::BO_INFO, &mut info)?;
        let protection = libc::PROT_READ | libc::PROT_WRITE;
        let data = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                protection,
                libc::MAP_SHARED,
                fd,
                info.mmap_offset as _,
            )
        };
        if data == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Bo {
            handle: create.handle,
            address: create.vpu_addr,
            data: data as *mut u8,
            size,
        })
    }

    fn destroy(&self, bo: &Bo) {
        unsafe { libc::munmap(bo.data as *mut _, bo.size) };
        let mut close = sys::GemClose {
            handle: bo.handle,
            pad: 0,
        };
        let _ = sys::ioctl(self.file.as_raw_fd(), sys::GEM_CLOSE, &mut close);
    }

    fn submit(&self, handles: &[u32]) -> io::Result<()> {
        let mut submit = sys::Submit {
            buffers_ptr: handles.as_ptr() as u64,
            buffer_count: handles.len() as u32,
            engine: sys::ENGINE_COMPUTE,
            flags: 0,
            commands_offset: COMMAND_HEADER as u32,
            priority: 0,
        };
        sys::ioctl(self.file.as_raw_fd(), sys::SUBMIT, &mut submit)
    }

    /// The status of the job of `command`, once done, waiting up to `timeout`,
    /// or `None` if it is not done by then.
    fn wait(&self, command: &Bo, timeout: std::time::Duration) -> io::Result<Option<u32>> {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        let deadline = now.tv_sec * 1_000_000_000 + now.tv_nsec + timeout.as_nanos() as i64;
        let mut wait = sys::BoWait {
            handle: command.handle,
            timeout_ns: if timeout.is_zero() { 0 } else { deadline },
            ..Default::default()
        };
        match sys::ioctl(self.file.as_raw_fd(), sys::BO_WAIT, &mut wait) {
            Ok(()) => Ok(Some(wait.job_status)),
            Err(e) if e.raw_os_error() == Some(libc::ETIMEDOUT) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// The NPU that sessions run on.
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    let npu = Npu::open()?;
    let param = |p, i| npu.param(p, i).unwrap_or(0);
    let version = |v: u64| format!("{}.{}", v >> 16, v & 0xFFFF);
    let details = vec![
        ("node".to_string(), npu.path.display().to_string()),
        (
            "PCI".to_string(),
            format!(
                "8086:{:04x} rev {:02x}",
                param(sys::PARAM_DEVICE_ID, 0),
                param(sys::PARAM_DEVICE_REVISION, 0)
            ),
        ),
        ("tiles".to_string(), npu.tiles.to_string()),
        (
            "clock".to_string(),
            format!("{} MHz", param(sys::PARAM_CORE_CLOCK_RATE, 0) / 1_000_000),
        ),
        (
            "job interface".to_string(),
            version(param(sys::PARAM_FW_API_VERSION, sys::API_JOB_COMMANDS)),
        ),
        (
            "inference interface".to_string(),
            version(param(sys::PARAM_FW_API_VERSION, sys::API_INFERENCE)),
        ),
    ];
    Ok(Device {
        name: "Intel NPU 4 (Lunar Lake)".to_string(),
        driver: "intel_vpu".to_string(),
        details,
    })
}

/// Which operations the NPU takes, with why not the others: in runs, each one
/// inference, that have a product or attention for the DPUs at least.
fn refusals(graph: &Graph) -> Vec<Option<String>> {
    let ids: Vec<NodeId> = (0..graph.nodes().len() as NodeId)
        .filter(|&id| graph.node(id).op.computes())
        .collect();
    let mut refusals = vec![None; graph.nodes().len()];
    for &id in &ids {
        refusals[id as usize] = plan::takes(graph, id).err();
    }
    loop {
        let mut refused = Vec::new();
        for run in ids.split(|&id| refusals[id as usize].is_some()) {
            let dense = |&id: &NodeId| {
                matches!(graph.node(id).op, Op::MatMul { .. } | Op::Attention { .. })
            };
            if !run.iter().any(dense) {
                let why = "not next to a matrix product";
                refused.extend(run.iter().map(|&id| (id, why)));
            }
        }
        // The NPU keeps copies of states for attention up to date as it
        // writes to them.
        let written = |&id: &NodeId| {
            matches!(graph.node(id).op, Op::Write) && refusals[id as usize].is_some()
        };
        let written: Vec<NodeId> = (ids.iter().filter(|id| written(id)))
            .map(|&id| graph.storage(id))
            .collect();
        for &id in ids.iter().filter(|&&id| refusals[id as usize].is_none()) {
            let node = graph.node(id);
            if let Op::Attention { .. } = node.op
                && (node.inputs[1..3].iter()).any(|&i| written.contains(&graph.storage(i)))
            {
                refused.push((id, "the CPU writes the keys or values"));
            }
        }
        if refused.is_empty() {
            return refusals;
        }
        for (id, why) in refused {
            refusals[id as usize] = Some(why.to_string());
        }
    }
}

/// An inference of a run of the plan.
struct Segment {
    command: Bo,
    inference: Bo,
    parameters: plan::Parameters,
    parameters_bo: Bo,
    /// Transfers to places that follow positions.
    moved: Vec<schedule::Moved>,
    /// Where palettes are in the inference, and whose they are.
    palettes: Vec<(usize, (u64, u32))>,
    /// Positions, by index, with the most each may be.
    most: Vec<(usize, u32)>,
}

/// A copy of a state, with the place of that in the pool.
struct Mirrored {
    offset: usize,
    size: usize,
    mirror: plan::Mirror,
}

pub(crate) struct Backend {
    npu: Npu,
    pool: Bo,
    /// Copies of parameters and of states, for the NPU alone.
    weights: Bo,
    /// The SHAVE runtime and its kernels.
    shave: Bo,
    /// By parameter name and whether transposed, with the owning entry index.
    matrices: HashMap<(String, bool), (usize, plan::Matrix)>,
    /// Addresses of parameters as `f32` vectors by name, with owning entry index.
    vectors: HashMap<String, (usize, u64)>,
    mirrors: Vec<Mirrored>,
    /// Whether other devices may write to the pool.
    exported: std::cell::Cell<bool>,
    refusals: Vec<Vec<Option<String>>>,
    segments: Vec<Segment>,
    /// The segment running.
    running: Option<usize>,
    /// Ticks of timestamps each segment took, over all runs, if timed.
    timing: Option<Vec<u64>>,
}

/// What [`Backend::prepare`] opens and plans that [`Backend::new`] builds from.
pub(crate) struct Prepared {
    npu: Npu,
    plans: Vec<Vec<Step>>,
    /// `(entry, nodes)` for each NPU segment across all graphs.
    runs: Vec<(usize, Vec<NodeId>)>,
    refusals: Vec<Vec<Option<String>>>,
}

impl Backend {
    /// Plans `graphs` and finds parameters only the NPU reads, from copies
    /// of their own.
    pub(crate) fn prepare(
        graphs: &[Graph],
        _desc: &crate::SessionDesc,
    ) -> (Vec<Vec<NodeId>>, Option<Prepared>) {
        let npu = match Npu::open() {
            Ok(npu) => npu,
            Err(e) => {
                log::info!("No Intel NPU: {e}");
                return (vec![Vec::new(); graphs.len()], None);
            }
        };
        let mut plans = Vec::with_capacity(graphs.len());
        let mut runs: Vec<(usize, Vec<NodeId>)> = Vec::new();
        let mut all_refusals = Vec::with_capacity(graphs.len());
        let mut all_unstored = Vec::with_capacity(graphs.len());
        for (entry, graph) in graphs.iter().enumerate() {
            let refusals = refusals(graph);
            let mut plan = Vec::new();
            let mut readers: HashMap<NodeId, bool> = HashMap::new();
            for id in 0..graph.nodes().len() as NodeId {
                let node = graph.node(id);
                let on_npu = node.op.computes() && refusals[id as usize].is_none();
                for (i, &input) in node.inputs.iter().enumerate() {
                    if matches!(graph.node(input).op, Op::Parameter { .. }) {
                        let only = readers.entry(input).or_insert(true);
                        *only &= on_npu && plan::copied(graph, id, i).is_some();
                    }
                }
                if on_npu {
                    if !matches!(plan.last(), Some(Step::Npu(_))) {
                        plan.push(Step::Npu(runs.len()));
                        runs.push((entry, Vec::new()));
                    }
                    runs.last_mut().unwrap().1.push(id);
                } else if node.op.computes() {
                    plan.push(Step::Cpu(id));
                }
            }
            let outputs = graph.outputs();
            let mut unstored: Vec<NodeId> = (readers.into_iter())
                .filter(|&(id, only)| only && !outputs.contains(&id))
                .map(|(id, _)| id)
                .collect();
            unstored.sort();
            all_unstored.push(unstored);
            plans.push(plan);
            all_refusals.push(refusals);
        }
        (
            all_unstored,
            Some(Prepared {
                npu,
                plans,
                runs,
                refusals: all_refusals,
            }),
        )
    }

    pub(crate) fn new(
        graphs: &[Graph],
        prepared: Option<Prepared>,
        all_offsets: &[Vec<usize>],
        pool_size: usize,
        desc: &crate::SessionDesc,
    ) -> Option<(Self, Vec<Vec<Step>>)> {
        let Prepared {
            npu,
            plans,
            runs,
            refusals,
        } = prepared?;
        let buffer = |size| match npu.buffer(size) {
            Ok(bo) => Some(bo),
            Err(e) => {
                log::warn!("No NPU buffer of {size} bytes: {e}");
                None
            }
        };

        // Places, from the start of their buffer until that is there, shared
        // across entries by parameter name / state pool offset.
        let mut weights_size = 0;
        let mut take = |size: usize| {
            let place = weights_size as u64;
            weights_size += size.next_multiple_of(64);
            place
        };
        let mut matrices: HashMap<(String, bool), (usize, plan::Matrix)> = HashMap::new();
        let mut vectors: HashMap<String, (usize, u64)> = HashMap::new();
        let mut mirrors: HashMap<(usize, bool), (usize, plan::Mirror)> = HashMap::new();
        let param_name = |graph: &Graph, id: NodeId| match graph.node(id).op {
            Op::Parameter { ref name } => name.clone(),
            _ => unreachable!(),
        };
        for &(entry, ref run) in &runs {
            let graph = &graphs[entry];
            let offsets = &all_offsets[entry];
            for &id in run {
                let node = graph.node(id);
                for (i, &input) in node.inputs.iter().enumerate() {
                    let ty = &graph.node(input).ty;
                    match plan::copied(graph, id, i) {
                        Some(plan::Copied::Matrix { transposed }) => {
                            let name = param_name(graph, input);
                            matrices.entry((name, transposed)).or_insert_with(|| {
                                let (n, k) = match transposed {
                                    true => (ty.shape[0], ty.shape[1]),
                                    false => (ty.shape[1], ty.shape[0]),
                                };
                                let at = |address: u64| {
                                    let planes = plan::planes(ty.dtype, k);
                                    plan::Matrix::new(
                                        address, n as u32, k as u32, planes, npu.tiles,
                                    )
                                };
                                (entry, at(take(at(0).size())))
                            });
                        }
                        Some(plan::Copied::Vector) => {
                            let name = param_name(graph, input);
                            vectors
                                .entry(name)
                                .or_insert_with(|| (entry, take(4 * ty.num_elements())));
                        }
                        None => {}
                    }
                }
                if let Op::Attention { .. } = node.op {
                    for (i, values) in [(1, false), (2, true)] {
                        let state = graph.storage(node.inputs[i]);
                        let offset = offsets[state as usize];
                        let ty = &graph.node(state).ty;
                        mirrors.entry((offset, values)).or_insert_with(|| {
                            let mut mirror = plan::Mirror::new(&ty.shape, values);
                            mirror.address = take(mirror.size());
                            (ty.size(), mirror)
                        });
                    }
                }
            }
        }
        let pool = buffer(pool_size)?;
        let weights = buffer(weights_size)?;
        (matrices.values_mut()).for_each(|(_, matrix)| matrix.offset(weights.address));
        (vectors.values_mut()).for_each(|(_, address)| *address += weights.address);
        for (_, mirror) in mirrors.values_mut() {
            mirror.write_table(&mut weights.bytes()[mirror.address as usize..]);
            mirror.address += weights.address;
        }
        let kernels = plan::Kernels::new(runs.iter().flat_map(|&(entry, ref run)| {
            let graph = &graphs[entry];
            run.iter().filter_map(move |&id| plan::kernel(graph, id))
        }));
        let shave = match npu.shave_buffer(kernels.code.len()) {
            Ok(bo) => bo,
            Err(e) => {
                log::warn!("No buffer of SHAVE code: {e}");
                return None;
            }
        };
        shave.bytes()[..kernels.code.len()].copy_from_slice(&kernels.code);

        // Per-entry readers and local lookup views into the shared buffers.
        let all_readers: Vec<Vec<Vec<NodeId>>> = graphs
            .iter()
            .map(|graph| {
                let mut readers = vec![Vec::new(); graph.nodes().len()];
                for id in
                    (0..graph.nodes().len() as NodeId).filter(|&id| graph.node(id).op.computes())
                {
                    for &input in &graph.node(id).inputs {
                        readers[graph.storage(input) as usize].push(id);
                    }
                }
                readers
            })
            .collect();
        let entry_places: Vec<_> = graphs
            .iter()
            .zip(all_offsets)
            .map(|(graph, offsets)| {
                let mut entry_matrices = HashMap::new();
                let mut entry_vectors = HashMap::new();
                let mut entry_mirrors = HashMap::new();
                for (id, node) in graph.nodes().iter().enumerate() {
                    let id = id as NodeId;
                    match node.op {
                        Op::Parameter { ref name } => {
                            for transposed in [false, true] {
                                if let Some(&(_, matrix)) =
                                    matrices.get(&(name.clone(), transposed))
                                {
                                    entry_matrices.insert((id, transposed), matrix);
                                }
                            }
                            if let Some(&(_, address)) = vectors.get(name) {
                                entry_vectors.insert(id, address);
                            }
                        }
                        Op::State { .. } => {
                            let offset = offsets[id as usize];
                            for values in [false, true] {
                                if let Some(&(_, mirror)) = mirrors.get(&(offset, values)) {
                                    entry_mirrors.insert((id, values), mirror);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                (entry_matrices, entry_vectors, entry_mirrors)
            })
            .collect();

        let mut segments = Vec::new();
        for &(entry, ref run) in &runs {
            let graph = &graphs[entry];
            let offsets = &all_offsets[entry];
            let (ref entry_matrices, ref entry_vectors, ref entry_mirrors) = entry_places[entry];
            let readers = &all_readers[entry];
            let parameters = plan::Parameters::new(graph, run, &kernels);
            if !parameters.fit() {
                log::warn!("Too many positions for the NPU");
                return None;
            }
            let parameters_bo = buffer(parameters.size)?;
            parameters.write(&kernels, parameters_bo.bytes());
            let places = plan::Places {
                graph,
                pool: pool.address,
                offsets,
                matrices: entry_matrices,
                vectors: entry_vectors,
                mirrors: entry_mirrors,
                kernels: &kernels,
                runtime: shave.address,
                parameters: &parameters,
                parameters_address: parameters_bo.address,
            };
            let escapes = |id: NodeId| {
                let outputs = graph.outputs().iter();
                let mut read = outputs.map(|&output| graph.storage(output));
                let mut readers = readers[id as usize].iter();
                read.any(|output| output == id)
                    || readers.any(|reader| run.binary_search(reader).is_err())
            };
            let schedule = match plan::plan(&places, npu.tiles, run, &escapes) {
                Ok(schedule) => schedule,
                Err(e) => {
                    log::warn!("No schedule for the NPU: {e}");
                    return None;
                }
            };
            let inference = buffer(schedule.size())?;
            let moved = schedule.encode(inference.address, inference.bytes());
            let palettes = schedule.palettes();
            let command = buffer(4096)?;
            let id = npu
                .param(sys::PARAM_UNIQUE_INFERENCE_ID, 0)
                .unwrap_or(segments.len() as u64 + 1);
            encode_command(&command, &inference, id, desc.timing);
            let most = parameters.most(graph, run);
            segments.push(Segment {
                command,
                inference,
                parameters,
                parameters_bo,
                moved,
                palettes,
                most,
            });
        }
        log::info!(
            "Intel NPU runs {} segments on {} tiles, with {} MB of weights",
            segments.len(),
            npu.tiles,
            weights_size >> 20
        );
        let timing = desc.timing.then(|| vec![0; segments.len()]);
        let mirrors = mirrors
            .into_iter()
            .map(|((offset, _), (size, mirror))| Mirrored {
                offset,
                size,
                mirror,
            })
            .collect();
        Some((
            Self {
                npu,
                pool,
                weights,
                shave,
                matrices,
                vectors,
                mirrors,
                exported: std::cell::Cell::new(false),
                refusals,
                segments,
                running: None,
                timing,
            },
            plans,
        ))
    }

    /// Host memory of all values.
    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool.data
    }

    /// The memory of all values as a DMA-BUF.
    pub(crate) fn export(&self) -> OwnedFd {
        self.exported.set(true);
        self.npu.export(&self.pool).expect("Exporting the pool")
    }

    /// Follows what the host wrote to states in the NPU's copies of them. The
    /// NPU snoops the host's caches, so there is nothing else to do.
    pub(crate) fn flush(&self, offset: usize, size: usize) {
        for mirrored in &self.mirrors {
            let start = offset.max(mirrored.offset);
            let end = (offset + size).min(mirrored.offset + mirrored.size);
            if start < end {
                let state = &self.pool.bytes()[mirrored.offset..][..mirrored.size];
                let range = start - mirrored.offset..end - mirrored.offset;
                let place = (mirrored.mirror.address - self.weights.address) as usize;
                let copy = &mut self.weights.bytes()[place..];
                mirrored.mirror.follow(state, range, copy);
            }
        }
    }

    pub(crate) fn invalidate(&self, _offset: usize, _size: usize) {}

    /// Why the NPU does not take a node.
    pub(crate) fn refusal(&self, entry: usize, _graph: &Graph, id: NodeId) -> String {
        self.refusals[entry][id as usize]
            .clone()
            .unwrap_or_default()
    }

    /// Writes the NPU's copies of a parameter: as a matrix, rows of output
    /// channels in `bf16`, with their weights tables, or as an `f32` vector.
    pub(crate) fn set_parameter(&self, entry: usize, graph: &Graph, id: NodeId, data: &[u8]) {
        let Op::Parameter { ref name } = graph.node(id).op else {
            return;
        };
        let ty = &graph.node(id).ty;
        let pair = |i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
        let float = |i: usize| f32::from_le_bytes(data[4 * i..][..4].try_into().unwrap());
        let copy =
            |address: u64| &mut self.weights.bytes()[(address - self.weights.address) as usize..];
        if let Some(&(owner, address)) = self.vectors.get(name)
            && owner == entry
        {
            let words = copy(address).as_chunks_mut::<4>().0;
            for (i, word) in words[..ty.num_elements()].iter_mut().enumerate() {
                let value = match ty.dtype {
                    DType::F32 => float(i),
                    DType::BF16 => Bf16(pair(i)).to_f32(),
                    DType::F16 => F16(pair(i)).to_f32(),
                    other => unreachable!("A vector in {other:?}"),
                };
                *word = value.to_le_bytes();
            }
        }
        for transposed in [false, true] {
            let Some(&(owner, matrix)) = self.matrices.get(&(name.clone(), transposed)) else {
                continue;
            };
            if owner != entry {
                continue;
            }
            let n = ty.shape[usize::from(!transposed)];
            let k = matrix.k as usize;
            let (address, weights) = (self.weights.address, self.weights.bytes());
            // Scales of all the channels of the NPU, from those of rows.
            let padded = |scales: &[[u8; 4]]| {
                let mut scales: Vec<f32> = scales.iter().map(|&s| f32::from_le_bytes(s)).collect();
                scales.resize(matrix.n as usize, 0.0);
                scales
            };
            match (ty.dtype, plan::planes(ty.dtype, k)) {
                (DType::Q8, 2) => {
                    let (scales, values) = data.split_at(4 * n);
                    let value = |o: usize, kk: usize| match o < n {
                        true => values[o * k + kk] as i8,
                        false => 0,
                    };
                    matrix.write_halves(address, &padded(scales.as_chunks().0), weights, value);
                    self.set_palettes(&matrix, &plan::halves());
                    continue;
                }
                // The indices are as the DPU takes them.
                (DType::P4, 1) => {
                    let (palette, scales, indices) = palette::parts(data, k);
                    let row = k as u32 / 2;
                    matrix.write_chunks(address, &padded(scales), weights, row, |first, chunk| {
                        let rest = &indices[(first * k / 2).min(indices.len())..];
                        let count = chunk.len().min(rest.len());
                        chunk[..count].copy_from_slice(&rest[..count]);
                        chunk[count..].fill(0);
                    });
                    self.set_palettes(&matrix, &[palette]);
                    continue;
                }
                _ => {}
            }
            let mut scales = vec![1f32; n];
            let value: Box<dyn Fn(usize) -> Bf16 + Sync> = match ty.dtype {
                DType::F32 => Box::new(|i| Bf16::from_f32(float(i))),
                DType::BF16 => Box::new(|i| Bf16(pair(i))),
                DType::F16 => Box::new(|i| Bf16::from_f32(F16(pair(i)).to_f32())),
                DType::Q8 => {
                    scales = (0..n).map(float).collect();
                    let values = &data[4 * n..];
                    Box::new(move |i| Bf16::from_f32(values[i] as i8 as f32))
                }
                DType::P4 => {
                    let (palette, row_scales, indices) = palette::parts(data, k);
                    scales = padded(row_scales);
                    let palette = palette.map(Bf16::from_f32);
                    Box::new(move |i| palette[(indices[i / 2] >> (4 * (i % 2)) & 15) as usize])
                }
                DType::Q4 | DType::U32 => unreachable!("Weights in {:?}", ty.dtype),
            };
            // Rows past the last channel are zeros, scaled by 0.
            scales.resize(matrix.n as usize, 0.0);
            matrix.write(address, &scales, weights, |o, kk| {
                let index = if transposed { o * k + kk } else { kk * n + o };
                if o < n { value(index) } else { Bf16(0) }
            });
        }
    }

    /// Gives the tasks of the DPUs that take the planes of `matrix` what
    /// their 4 bits stand for.
    fn set_palettes(&self, matrix: &plan::Matrix, palettes: &[[f32; 16]]) {
        for segment in &self.segments {
            for &(place, palette) in &segment.palettes {
                for (plane, values) in (0..).zip(palettes) {
                    if palette == matrix.palette(plane) {
                        let bytes = dpu::palette(values);
                        segment.inference.bytes()[place..][..bytes.len()].copy_from_slice(&bytes);
                    }
                }
            }
        }
    }

    /// Starts a segment.
    pub(crate) fn start_segment(
        &mut self,
        _entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        if !self.segment_done() {
            return Err("the NPU still runs a segment it did not end in time".into());
        }
        // One that ended since its time ran out failed all the same.
        self.running = None;
        if self.exported.get() {
            self.flush(0, self.pool.size);
        }
        let segment = &self.segments[index];
        let positions: Vec<u32> = (segment.parameters.positions.iter())
            .map(|&id| {
                debug_assert_eq!(graph.node(id).ty.dtype, DType::U32);
                let bytes = &self.pool.bytes()[offsets[id as usize]..][..4];
                u32::from_le_bytes(bytes.try_into().unwrap())
            })
            .collect();
        for &(index, most) in &segment.most {
            let position = positions[index];
            if position > most {
                return Err(format!("position {position} is past {most}"));
            }
        }
        (segment.parameters).set(&positions, segment.parameters_bo.bytes());
        for moved in &segment.moved {
            let by = positions[moved.moving.position] as u64 * moved.moving.stride as u64;
            let target = &mut segment.inference.bytes()[moved.place..][..8];
            target.copy_from_slice(&(moved.target + by).to_le_bytes());
        }
        let buffers = [
            &segment.command,
            &segment.inference,
            &segment.parameters_bo,
            &self.pool,
            &self.weights,
            &self.shave,
        ];
        let handles = buffers.map(|bo| bo.handle);
        (self.npu.submit(&handles)).map_err(|e| format!("the NPU does not take a segment: {e}"))?;
        self.running = Some(index);
        Ok(())
    }

    /// Whether no segment is running, or the one running is over, as
    /// [`Self::finish_segment`] then finds it.
    pub(crate) fn segment_done(&self) -> bool {
        let Some(index) = self.running else {
            return true;
        };
        let waited = (self.npu).wait(&self.segments[index].command, std::time::Duration::ZERO);
        !matches!(waited, Ok(None))
    }

    /// Waits for the segment running, and says how it failed, if it did.
    pub(crate) fn finish_segment(&mut self) -> Result<(), String> {
        let index = self.running.expect("No segment running");
        let command = &self.segments[index].command;
        let status = match self.npu.wait(command, TIMEOUT) {
            Ok(Some(status)) => status,
            // It keeps its buffers: nothing starts until it is over.
            Ok(None) => return Err(format!("the NPU did not end a segment in {TIMEOUT:?}")),
            Err(e) => return Err(format!("waiting for the NPU: {e}")),
        };
        self.running = None;
        if status != 0 {
            return Err(format!("the NPU failed a segment, status {status:#x}"));
        }
        if let Some(ref mut timing) = self.timing {
            let bytes = &command.bytes()[TIMESTAMPS..][..16];
            let [start, end] =
                [0, 8].map(|o| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()));
            timing[index] += end.wrapping_sub(start);
        }
        Ok(())
    }

    /// Cycles of the NPU's clock each segment took, over all runs, if the
    /// session asked.
    pub(crate) fn timing(&self) -> Vec<(String, Vec<u64>)> {
        let Some(ref timing) = self.timing else {
            return Vec::new();
        };
        let cycles = |&ticks: &u64| {
            (ticks as u128 * self.npu.clock_hz as u128 / TIMESTAMP_HZ as u128) as u64
        };
        vec![("segments".to_string(), timing.iter().map(cycles).collect())]
    }
}

/// Writes a command buffer that runs an inference, between two timestamps
/// if `timed`. The command gives the size of the host-parsed part: with that
/// of the whole inference, the firmware refuses inferences with SHAVE tasks.
fn encode_command(command: &Bo, inference: &Bo, id: u64, timed: bool) {
    let mut commands: Vec<u8> = Vec::new();
    // Each command: its type and size, then its fields.
    let mut put = |kind: u32, fields: &[u64]| {
        let size = 8 + 8 * fields.len() as u32;
        commands.extend((kind | size << 16).to_le_bytes());
        commands.extend(0u32.to_le_bytes());
        commands.extend(fields.iter().flat_map(|field| field.to_le_bytes()));
    };
    let timestamp = |slot: usize| command.address + (TIMESTAMPS + 8 * slot) as u64;
    if timed {
        put(0x0100, &[timestamp(0)]);
    }
    let parsed = schedule::HOST_PARSED_BYTES as u64;
    put(0x0306, &[id, inference.address, parsed]);
    if timed {
        put(0x0100, &[timestamp(1)]);
    }
    let bytes = command.bytes();
    bytes.fill(0);
    let header = COMMAND_HEADER;
    bytes[header + COMMANDS..][..commands.len()].copy_from_slice(&commands);
    let total = (COMMANDS + commands.len()) as u32;
    bytes[header..header + 4].copy_from_slice(&total.to_le_bytes());
    bytes[header + 4..header + 8].copy_from_slice(&(COMMANDS as u32).to_le_bytes());
    bytes[header + 8..header + 12].copy_from_slice(&(4u32 << 16 | 15).to_le_bytes());
    bytes[header + 40..header + 48].copy_from_slice(&command.address.to_le_bytes());
}

impl Drop for Backend {
    fn drop(&mut self) {
        if self.running.is_some() {
            // Its buffers go only once it is over, however it ends.
            _ = self.finish_segment();
        }
        let buffers = self
            .segments
            .iter()
            .flat_map(|s| [&s.command, &s.inference, &s.parameters_bo]);
        let shared = [&self.pool, &self.weights, &self.shave];
        for bo in buffers.chain(shared) {
            self.npu.destroy(bo);
        }
    }
}
