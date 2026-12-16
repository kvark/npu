//! Runs graphs on Intel NPUs of the 40xx family, the NPU 4 of Lunar Lake,
//! through the `intel_vpu` kernel driver.
//!
//! Matrix products by weights run on the NPU, the rest on the host. A run of
//! consecutive products becomes one [inference](inference), made when the
//! session is: a [pipeline](pipeline) of the DPUs of the tiles. The DPUs take
//! `bf16` operands, into `f32` results: activations are rounded to `bf16` as
//! the NPU reads them, and weights go to `bf16` as they are set, `int8` ones
//! exactly, with their scales in the weights tables. Sums and products of
//! values between products, which would break a run, run on the SHAVE cores
//! in `f32`, by code of the [`shave`] module.

mod dpu;
mod inference;
mod pipeline;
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
    session::Step,
};

/// The NPU 4 of Lunar Lake, of the 40xx family.
const DEVICE_40XX: u64 = 0x643e;
/// Major version of the inference interface that [`inference`] follows.
const INFERENCE_MAJOR: u64 = 11;
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Most columns of the activations of a product.
const MOST_COLUMNS: usize = 8192;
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
    fn wait(&self, command: &Bo, timeout: std::time::Duration) -> Option<u32> {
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
            Ok(()) => Some(wait.job_status),
            Err(e) if e.raw_os_error() == Some(libc::ETIMEDOUT) => None,
            Err(e) => panic!("Waiting for the NPU: {e}"),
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

/// Whether the NPU takes node `id`: a product of `f32` or `bf16`
/// activations by weights, or why not.
fn takes(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let Op::MatMul { transpose_b } = node.op else {
        return Err("no NPU kernel".into());
    };
    let (x, b) = (graph.node(node.inputs[0]), graph.node(node.inputs[1]));
    if !matches!(b.op, Op::Parameter { .. }) || b.ty.shape.len() != 2 {
        return Err("weights are not a parameter matrix".into());
    }
    if !matches!(x.ty.dtype, DType::F32 | DType::BF16) {
        return Err(format!("activations in {:?}", x.ty.dtype));
    }
    if !matches!(node.ty.dtype, DType::F32 | DType::BF16) {
        return Err(format!("output in {:?}", node.ty.dtype));
    }
    if !transpose_b && b.ty.dtype == DType::Q8 {
        return Err("int8 weights not transposed".into());
    }
    if b.ty.dtype == DType::Q4 {
        return Err("4-bit weights".into());
    }
    let k = *x.ty.shape.last().unwrap();
    if k % 16 != 0 || k > MOST_COLUMNS {
        return Err(format!(
            "{k} columns, not a multiple of 16 up to {MOST_COLUMNS}"
        ));
    }
    Ok(())
}

/// The operation of the SHAVE cores that node `id` is, if they take it: a
/// sum or a product of two `f32` values of one shape.
fn elementwise(graph: &Graph, id: NodeId) -> Option<shave::Vector> {
    let node = graph.node(id);
    let op = match node.op {
        Op::Add => shave::Vector::Add,
        Op::Mul => shave::Vector::Mul,
        _ => return None,
    };
    let (a, b) = (
        &graph.node(node.inputs[0]).ty,
        &graph.node(node.inputs[1]).ty,
    );
    let f32s = a.dtype == DType::F32 && b.dtype == DType::F32;
    (f32s && a.shape == b.shape).then_some(op)
}

/// The operations of the SHAVE cores of the graph, by node: those that
/// products read, through others of them, so that they spare the host a
/// step between two inferences.
fn shaved(graph: &Graph) -> Vec<Option<shave::Vector>> {
    let count = graph.nodes().len();
    let mut read = vec![false; count];
    let mut shaved = vec![None; count];
    for id in (0..count as NodeId).rev() {
        let inputs = &graph.node(id).inputs;
        if takes(graph, id).is_ok() {
            read[graph.storage(inputs[0]) as usize] = true;
        } else if read[id as usize] {
            shaved[id as usize] = elementwise(graph, id);
            for &input in inputs.iter().filter(|_| shaved[id as usize].is_some()) {
                read[graph.storage(input) as usize] = true;
            }
        }
    }
    shaved
}

/// Work of a segment: a product or an elementwise operation, by index.
#[derive(Clone, Copy)]
enum Work {
    Product(usize),
    Elementwise(usize),
}

/// An elementwise operation the SHAVE cores take.
struct Elementwise {
    node: NodeId,
    a: NodeId,
    b: NodeId,
    op: shave::Vector,
}

/// A product the NPU takes.
struct Product {
    node: NodeId,
    x: NodeId,
    weights: NodeId,
    /// Rows and columns of `x`, and columns of the result.
    m: usize,
    k: usize,
    n: usize,
    transposed: bool,
    /// Places of its weights and its weights table in the weights buffer.
    weights_offset: usize,
    table_offset: usize,
    channels: u32,
}

/// An inference of a run of the plan.
struct Segment {
    command: Bo,
    inference: Bo,
}

pub(crate) struct Backend {
    npu: Npu,
    pool: Bo,
    weights: Bo,
    /// The SHAVE runtime and its kernels, if any segment needs them.
    shave: Option<Bo>,
    products: Vec<Product>,
    segments: Vec<Segment>,
    /// The segment running.
    running: Option<usize>,
    /// Ticks of timestamps each segment took, over all runs, if timed.
    timing: Option<Vec<u64>>,
}

/// What [`Backend::prepare`] opens and plans that [`Backend::new`] builds from.
pub(crate) struct Prepared {
    npu: Npu,
    plan: Vec<Step>,
    runs: Vec<Vec<Work>>,
    products: Vec<Product>,
    elementwises: Vec<Elementwise>,
}

impl Backend {
    /// Plans the graph and finds parameters only products of the NPU read,
    /// from copies of their own.
    pub(crate) fn prepare(
        graph: &Graph,
        _desc: &crate::SessionDesc,
    ) -> (Vec<NodeId>, Option<Prepared>) {
        let npu = match Npu::open() {
            Ok(npu) => npu,
            Err(e) => {
                log::info!("No Intel NPU: {e}");
                return (Vec::new(), None);
            }
        };
        let shaved = shaved(graph);
        // Plan: runs of products and the elementwise operations between
        // them, broken by steps of the host.
        let mut plan = Vec::new();
        let mut runs: Vec<Vec<Work>> = Vec::new();
        let mut products: Vec<Product> = Vec::new();
        let mut elementwises: Vec<Elementwise> = Vec::new();
        let mut readers: HashMap<NodeId, bool> = HashMap::new();
        for id in 0..graph.nodes().len() as NodeId {
            let node = graph.node(id);
            let on_npu = takes(graph, id).is_ok();
            for (i, &input) in node.inputs.iter().enumerate() {
                if matches!(graph.node(input).op, Op::Parameter { .. }) {
                    let only = readers.entry(input).or_insert(true);
                    *only &= on_npu && i == 1;
                }
            }
            if on_npu {
                let x = graph.storage(node.inputs[0]);
                if !matches!(plan.last(), Some(Step::Npu(_))) {
                    plan.push(Step::Npu(runs.len()));
                    runs.push(Vec::new());
                }
                let (xt, bt) = (
                    &graph.node(node.inputs[0]).ty,
                    &graph.node(node.inputs[1]).ty,
                );
                let k = *xt.shape.last().unwrap();
                let Op::MatMul { transpose_b } = node.op else {
                    unreachable!()
                };
                runs.last_mut().unwrap().push(Work::Product(products.len()));
                products.push(Product {
                    node: id,
                    x,
                    weights: node.inputs[1],
                    m: xt.num_elements() / k,
                    k,
                    n: if transpose_b {
                        bt.shape[0]
                    } else {
                        bt.shape[1]
                    },
                    transposed: transpose_b,
                    weights_offset: 0,
                    table_offset: 0,
                    channels: 0,
                });
            } else if let (Some(op), Some(&Step::Npu(_))) = (shaved[id as usize], plan.last()) {
                runs.last_mut()
                    .unwrap()
                    .push(Work::Elementwise(elementwises.len()));
                elementwises.push(Elementwise {
                    node: id,
                    a: graph.storage(node.inputs[0]),
                    b: graph.storage(node.inputs[1]),
                    op,
                });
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
        (
            unstored,
            Some(Prepared {
                npu,
                plan,
                runs,
                products,
                elementwises,
            }),
        )
    }

    pub(crate) fn new(
        graph: &Graph,
        prepared: Option<Prepared>,
        offsets: &[usize],
        pool_size: usize,
        desc: &crate::SessionDesc,
    ) -> Option<(Self, Vec<Step>)> {
        let Prepared {
            npu,
            plan,
            runs,
            mut products,
            elementwises,
        } = prepared?;

        // Places: weights and tables of each product.
        let mut weights_size = 0;
        let of_products = |run: &[Work]| -> Vec<usize> {
            let indices = run.iter().map(|&work| match work {
                Work::Product(p) => Some(p),
                Work::Elementwise(_) => None,
            });
            indices.flatten().collect()
        };
        let layouts: Vec<pipeline::Layout> = (runs.iter())
            .map(|run| {
                let shapes = of_products(run)
                    .into_iter()
                    .map(|p| (products[p].m as u32, products[p].k as u32));
                pipeline::Layout::new(shapes)
            })
            .collect();
        for (run, layout) in runs.iter().zip(&layouts) {
            for p in of_products(run) {
                let product = &mut products[p];
                let (m, k) = (product.m, product.k);
                let Some((_, channels)) =
                    layout.blocks(m as u32, k as u32, product.n as u32, npu.tiles)
                else {
                    log::warn!("Product {} does not fit the NPU", product.node);
                    return None;
                };
                product.channels = channels;
                product.weights_offset = weights_size;
                weights_size += (product.n.next_multiple_of(16) * k * 2).next_multiple_of(64);
                product.table_offset = weights_size;
                weights_size += (product.n.next_multiple_of(16) * 16).next_multiple_of(64);
            }
        }
        let buffer = |size| match npu.buffer(size) {
            Ok(bo) => Some(bo),
            Err(e) => {
                log::warn!("No NPU buffer of {size} bytes: {e}");
                None
            }
        };
        let pool = buffer(pool_size)?;
        let weights = buffer(weights_size)?;
        // The SHAVE runtime, then a kernel of each operation.
        let mut kernels: HashMap<shave::Vector, u32> = HashMap::new();
        let mut code = shave::runtime();
        for e in &elementwises {
            kernels.entry(e.op).or_insert_with(|| {
                code.resize(code.len().next_multiple_of(64), 0);
                let entry = shave::WINDOW + code.len() as u32;
                code.extend(shave::elementwise(e.op));
                entry
            });
        }
        let shave = match elementwises.is_empty() {
            true => None,
            false => match npu.shave_buffer(code.len()) {
                Ok(bo) => {
                    bo.bytes()[..code.len()].copy_from_slice(&code);
                    Some(bo)
                }
                Err(e) => {
                    log::warn!("No buffer of SHAVE code: {e}");
                    return None;
                }
            },
        };

        let mut segments = Vec::new();
        for (run, &layout) in runs.iter().zip(&layouts) {
            let mut pipeline = pipeline::Pipeline::new(npu.tiles, layout);
            for &work in run.iter() {
                let p = match work {
                    Work::Product(p) => p,
                    Work::Elementwise(e) => {
                        let e = &elementwises[e];
                        let at = |node: NodeId| pool.address + offsets[node as usize] as u64;
                        pipeline.elementwise(&pipeline::Elementwise {
                            a: at(e.a),
                            b: at(e.b),
                            output: at(e.node),
                            count: graph.node(e.node).ty.num_elements() as u32,
                            window: shave.as_ref().unwrap().address,
                            entry: kernels[&e.op],
                        });
                        continue;
                    }
                };
                let product = &products[p];
                pipeline.product(&pipeline::Product {
                    m: product.m as u32,
                    k: product.k as u32,
                    n: product.n as u32,
                    x: pool.address + offsets[product.x as usize] as u64,
                    in_bf16: graph.node(product.x).ty.dtype == DType::BF16,
                    out_bf16: graph.node(product.node).ty.dtype == DType::BF16,
                    weights: weights.address + product.weights_offset as u64,
                    table: weights.address + product.table_offset as u64,
                    output: pool.address + offsets[product.node as usize] as u64,
                });
            }
            let (builder, last) = pipeline.finish();
            let inference = buffer(builder.size())?;
            builder.encode(inference.address, last, inference.bytes());
            let command = buffer(4096)?;
            let id = npu
                .param(sys::PARAM_UNIQUE_INFERENCE_ID, 0)
                .unwrap_or(segments.len() as u64 + 1);
            encode_command(&command, &inference, id, desc.timing);
            segments.push(Segment { command, inference });
        }
        log::info!(
            "Intel NPU runs {} segments on {} tiles, with {} MB of weights",
            segments.len(),
            npu.tiles,
            weights_size >> 20
        );
        let timing = desc.timing.then(|| vec![0; segments.len()]);
        Some((
            Self {
                npu,
                pool,
                weights,
                shave,
                products,
                segments,
                running: None,
                timing,
            },
            plan,
        ))
    }

    /// Host memory of all values.
    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool.data
    }

    /// The memory of all values as a DMA-BUF.
    pub(crate) fn export(&self) -> OwnedFd {
        self.npu.export(&self.pool).expect("Exporting the pool")
    }

    /// Buffers are coherent: the NPU snoops the host's caches.
    pub(crate) fn flush(&self, _offset: usize, _size: usize) {}

    pub(crate) fn invalidate(&self, _offset: usize, _size: usize) {}

    /// Why the NPU does not take a node.
    pub(crate) fn refusal(&self, graph: &Graph, id: NodeId) -> String {
        match elementwise(graph, id) {
            Some(_) => "not between products".to_string(),
            None => takes(graph, id).err().unwrap_or_default(),
        }
    }

    /// Writes the NPU's copies of a parameter, for each product by it: rows
    /// of output channels, in `bf16`, then the weights table.
    pub(crate) fn set_parameter(&self, graph: &Graph, id: NodeId, data: &[u8]) {
        let ty = &graph.node(id).ty;
        let weights = self.weights.bytes();
        for product in self.products.iter().filter(|p| p.weights == id) {
            let (k, n) = (product.k, product.n);
            let rows = n.next_multiple_of(16);
            let row_bytes = k * 2;
            let target = &mut weights[product.weights_offset..][..rows * row_bytes];
            // The index of weight `kk` of output channel `o`, as stored.
            let index = |o: usize, kk: usize| {
                if product.transposed {
                    o * k + kk
                } else {
                    kk * n + o
                }
            };
            let mut scales = vec![1f32; n];
            let value: Box<dyn Fn(usize) -> Bf16> = match ty.dtype {
                DType::F32 => Box::new(|i| {
                    Bf16::from_f32(f32::from_le_bytes(data[4 * i..][..4].try_into().unwrap()))
                }),
                DType::BF16 => {
                    Box::new(|i| Bf16(u16::from_le_bytes([data[2 * i], data[2 * i + 1]])))
                }
                DType::F16 => Box::new(|i| {
                    Bf16::from_f32(F16(u16::from_le_bytes([data[2 * i], data[2 * i + 1]])).to_f32())
                }),
                DType::Q8 => {
                    let scale =
                        |o: usize| f32::from_le_bytes(data[4 * o..][..4].try_into().unwrap());
                    scales
                        .iter_mut()
                        .enumerate()
                        .for_each(|(o, s)| *s = scale(o));
                    let values = &data[4 * n..];
                    Box::new(move |i| Bf16::from_f32(values[i] as i8 as f32))
                }
                DType::Q4 => unreachable!("Weights of 4 bits"),
                DType::U32 => unreachable!("Weights in u32"),
            };
            for (o, row) in target.chunks_exact_mut(row_bytes).enumerate() {
                for (kk, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let bits = match o < n {
                        true => value(index(o, kk)).0,
                        false => 0,
                    };
                    *pair = bits.to_le_bytes();
                }
            }
            let mut table = Vec::new();
            pipeline::table(k as u32, product.channels, &scales, &mut table);
            weights[product.table_offset..][..table.len()].copy_from_slice(&table);
        }
    }

    /// Starts a segment.
    pub(crate) fn start_segment(&mut self, index: usize, _graph: &Graph, _offsets: &[usize]) {
        assert!(self.running.is_none(), "A segment is running");
        let segment = &self.segments[index];
        let mut handles = vec![
            segment.command.handle,
            segment.inference.handle,
            self.pool.handle,
            self.weights.handle,
        ];
        handles.extend(self.shave.as_ref().map(|bo| bo.handle));
        self.npu.submit(&handles).expect("Submitting to the NPU");
        self.running = Some(index);
    }

    /// Whether no segment is running, or the one running is done.
    pub(crate) fn segment_done(&self) -> bool {
        let Some(index) = self.running else {
            return true;
        };
        let Some(status) = self
            .npu
            .wait(&self.segments[index].command, std::time::Duration::ZERO)
        else {
            return false;
        };
        assert_eq!(status, 0, "The NPU failed a segment, status {status:#x}");
        true
    }

    /// Waits for the segment running.
    pub(crate) fn finish_segment(&mut self) {
        let index = self.running.take().expect("No segment running");
        let command = &self.segments[index].command;
        let status = self.npu.wait(command, TIMEOUT).expect("The NPU timed out");
        assert_eq!(status, 0, "The NPU failed a segment, status {status:#x}");
        if let Some(ref mut timing) = self.timing {
            let bytes = &command.bytes()[TIMESTAMPS..][..16];
            let [start, end] =
                [0, 8].map(|o| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()));
            timing[index] += end.wrapping_sub(start);
        }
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
    let parsed = inference::HOST_PARSED_BYTES as u64;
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
            self.finish_segment();
        }
        let buffers = self
            .segments
            .iter()
            .flat_map(|s| [&s.command, &s.inference]);
        let shared = [&self.pool, &self.weights].into_iter().chain(&self.shave);
        for bo in buffers.chain(shared) {
            self.npu.destroy(bo);
        }
    }
}
