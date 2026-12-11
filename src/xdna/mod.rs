//! Runs graphs on AMD XDNA NPUs, through the kernel driver.
//!
//! The array is set up once per session: eight cores (two rows of four
//! columns) run the same [program](core::program), each fed by a shim DMA
//! channel of its own. An operation splits into tasks for the cores: rows of
//! a matrix product, slices of a lane-wise one. A run of consecutive
//! operations the NPU supports becomes one transaction: for each operation
//! it writes commands and DMA tasks, then waits for the results to land in
//! host memory.

mod core;
mod math;

use std::collections::HashMap;

use crate::{
    Bf16, BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, DType, HwContextDesc,
    Memory, SyncDirection,
    aie2::{BufferDescriptor, Direction, Lock, Partition, Port, Program, Tile},
    amdxdna::{Buffer, CommandEncoder, Context, HwContext},
    ir::{Graph, NodeId, Op},
    session::Step,
};

const COLUMNS: u8 = 4;
/// Rows of the cores in use, each fed by one shim DMA channel.
const CORE_ROWS: [u8; 2] = [2, 3];
const CORES: usize = COLUMNS as usize * CORE_ROWS.len();
const PARTITION: Partition = Partition {
    columns: COLUMNS,
    rows: 6,
};
/// mlir-aie's DPU kernel opcode for "run a transaction instruction stream".
const OPCODE_TRANSACTION: u64 = 3;
/// Buffer arguments of every transaction.
const ARG_POOL: u8 = 0;
const ARG_WEIGHTS: u8 = 1;
const TIMEOUT_MS: u32 = 10_000;

/// Byte ranges of the pool.
type Range = (usize, usize);

struct Segment {
    instructions: Buffer,
    words: u32,
    /// Ranges of the pool the NPU reads or writes, then those it writes.
    touched: Vec<Range>,
    written: Vec<Range>,
}

/// A core's share of an operation: its command, its input streamed from host
/// memory, and where its output goes.
struct Task {
    core: usize,
    command: Vec<u32>,
    /// Buffer argument, byte offset and length of each input, in whole pairs
    /// of chunks.
    inputs: Vec<(u8, usize, usize)>,
    /// Byte offset in the pool and length in words of the output.
    output: (usize, usize),
}

/// An operation: tasks on distinct cores, done together.
type Operation = Vec<Task>;

pub(crate) struct Backend {
    context: Context,
    hw: HwContext,
    encoder: CommandEncoder,
    image: Buffer,
    pool: Buffer,
    weights: Buffer,
    /// Byte offset of the NPU layout of each matrix in `weights`.
    weight_offsets: HashMap<NodeId, usize>,
    segments: Vec<Segment>,
}

/// Input of `bytes` from `offset` of buffer `arg`, read in pairs of chunks.
fn input(arg: u8, offset: usize, bytes: usize) -> (u8, usize, usize) {
    (
        arg,
        offset,
        core::chunk_pairs(bytes) * 2 * core::CHUNK_BYTES,
    )
}

/// `count` items over the cores: the first index and count of each share.
fn shares(count: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let cores = count.min(CORES);
    (0..cores).scan(0, move |first, core| {
        let share = count / cores + (core < count % cores) as usize;
        *first += share;
        Some((core, *first - share, share))
    })
}

/// How the NPU runs a node, if it does. `weights` gives the offset of the
/// NPU layout of a matrix, allocating it on first use.
fn lower(
    graph: &Graph,
    id: NodeId,
    offsets: &[usize],
    routines: &[u32],
    weights: &mut impl FnMut(NodeId) -> usize,
) -> Option<Vec<Operation>> {
    let node = graph.node(id);
    let value = |i: usize| graph.node(node.inputs[i]);
    let offset = |i: usize| offsets[node.inputs[i] as usize];
    let y = offsets[id as usize];
    if !node
        .inputs
        .iter()
        .all(|&i| graph.node(i).ty.dtype == DType::F32)
        && !matches!(node.op, Op::MatMul { .. } | Op::RmsNorm { .. })
    {
        return None;
    }
    match node.op {
        Op::MatMul { transpose_b: true } => {
            let (x, w) = (value(0), value(1));
            let &[rows, columns] = &w.ty.shape[..] else {
                return None;
            };
            let supported = matches!(w.op, Op::Parameter { .. })
                && w.ty.dtype == DType::BF16
                && x.ty.dtype == DType::F32
                && rows.is_multiple_of(core::BLOCK)
                && columns.is_multiple_of(2 * core::CHUNK)
                && columns <= core::MAX_COLUMNS
                && rows / core::BLOCK
                    <= CORES * ((core::memory::END - core::memory::Y) as usize / 64);
            if !supported {
                return None;
            }
            let matrix = weights(node.inputs[1]);
            let block_bytes = core::BLOCK * columns * 2;
            let tokens = x.ty.num_elements() / columns;
            let operation = |t: usize| {
                let x = offset(0) + t * columns * 4;
                shares(rows / core::BLOCK).map(move |(core, first, blocks)| Task {
                    core,
                    command: vec![
                        core::command::MATRIX_VECTOR,
                        (columns / 64) as u32,
                        blocks as u32,
                        core::chunk_pairs(columns * 4) as u32,
                    ],
                    inputs: vec![
                        input(ARG_POOL, x, columns * 4),
                        (
                            ARG_WEIGHTS,
                            matrix + first * block_bytes,
                            blocks * block_bytes,
                        ),
                    ],
                    output: (
                        y + (t * rows + first * core::BLOCK) * 4,
                        blocks * core::BLOCK,
                    ),
                })
            };
            Some((0..tokens).map(|t| operation(t).collect()).collect())
        }
        Op::Add | Op::Mul | Op::Silu => {
            let count = node.ty.num_elements();
            let supported = count.is_multiple_of(16) && count <= CORES * core::MAX_LANES;
            if !supported {
                return None;
            }
            let routine = match node.op {
                Op::Add => core::Routine::Add,
                Op::Mul => core::Routine::Mul,
                _ => core::Routine::Silu,
            };
            let operation = shares(count / 16).map(|(core, first, vectors)| {
                let (start, bytes) = (first * 64, vectors * 64);
                Task {
                    core,
                    command: vec![
                        core::command::MAP,
                        routines[routine as usize],
                        (node.inputs.len() == 2) as u32,
                        core::chunk_pairs(bytes) as u32,
                    ],
                    inputs: (0..node.inputs.len())
                        .map(|i| input(ARG_POOL, offset(i) + start, bytes))
                        .collect(),
                    output: (y + start, vectors * 16),
                }
            });
            Some(vec![operation.collect()])
        }
        Op::RmsNorm { eps } => {
            let (x, w) = (value(0), value(1));
            let length = w.ty.num_elements();
            let supported = x.ty.dtype == DType::F32
                && w.ty.dtype == DType::BF16
                && length.is_multiple_of(16)
                && length <= core::MAX_LANES;
            if !supported {
                return None;
            }
            let rows = x.ty.num_elements() / length;
            // 1 / (2 length) in three parts.
            let scale = 0.5 / length as f32;
            let h = Bf16::from_f32(scale);
            let m = Bf16::from_f32(scale - h.to_f32());
            let l = Bf16::from_f32(scale - h.to_f32() - m.to_f32());
            let task = |row: usize| Task {
                core: row % CORES,
                command: vec![
                    core::command::RMS_NORM,
                    core::chunk_pairs(length * 4) as u32,
                    core::chunk_pairs(length * 2) as u32,
                    (length / 16) as u32,
                    h.0 as u32 | (m.0 as u32) << 16,
                    l.0 as u32,
                    (eps / 2.0).to_bits(),
                ],
                inputs: vec![
                    input(ARG_POOL, offset(0) + row * length * 4, length * 4),
                    input(ARG_POOL, offset(1), length * 2),
                ],
                output: (y + row * length * 4, length),
            };
            let rows: Vec<_> = (0..rows).collect();
            Some(
                rows.chunks(CORES)
                    .map(|rows| rows.iter().map(|&r| task(r)).collect())
                    .collect(),
            )
        }
        _ => None,
    }
}

fn core_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, CORE_ROWS[index % 2])
}

/// Everything that stays for the session: core code, routes, locks.
fn setup(code: &[u8]) -> Program {
    let mut p = Program::default();
    let constants = math::table();
    let lock = |id, value| Some(Lock { id, value });
    let w_bd = |index: usize| BufferDescriptor {
        address: core::memory::W[index],
        length: (core::CHUNK_BYTES / 4) as u32,
        acquire: lock(core::lock::W_FREE, -1),
        release: lock(core::lock::W_FULL, 1),
        next: Some(2 - index as u8),
        ..Default::default()
    };
    for index in 0..CORES {
        let tile = core_tile(index);
        p.load_core(tile, code);
        p.block_write(tile, core::memory::CONSTANTS, &constants);
        p.reset_channel(tile, Direction::S2MM, 0);
        p.reset_channel(tile, Direction::MM2S, 0);
        for id in 0..16 {
            p.set_lock(tile, id, 0);
        }
        for (id, value) in core::lock::INITIAL {
            p.set_lock(tile, id, value);
        }
        // Input forever, into each buffer in turn.
        p.buffer_descriptor(tile, 1, &w_bd(0));
        p.buffer_descriptor(tile, 2, &w_bd(1));
        p.start_dma(tile, Direction::S2MM, 0, 1, 1, false);
        p.enable_core(tile);
    }
    for column in 0..COLUMNS {
        let [shim, memory, low, high] = [0, 1, 2, 3].map(|row| Tile::new(column, row));
        let inputs = [0, 1].map(|ch| p.shim_dma_port(shim, Direction::MM2S, ch));
        let outputs = [0, 1].map(|ch| p.shim_dma_port(shim, Direction::S2MM, ch));
        // Up: channel 0 to the low core, 1 to the high one.
        p.connect(shim, inputs[0], Port::North(1));
        p.connect(memory, Port::South(1), Port::North(1));
        p.connect(low, Port::South(1), Port::Dma(0));
        p.connect(shim, inputs[1], Port::North(2));
        p.connect(memory, Port::South(2), Port::North(2));
        p.connect(low, Port::South(2), Port::North(2));
        p.connect(high, Port::South(2), Port::Dma(0));
        // Down, the same way.
        p.connect(low, Port::Dma(0), Port::South(3));
        p.connect(memory, Port::North(3), Port::South(3));
        p.connect(shim, Port::North(3), outputs[0]);
        p.connect(high, Port::Dma(0), Port::South(2));
        p.connect(low, Port::North(2), Port::South(2));
        p.connect(memory, Port::North(2), Port::South(2));
        p.connect(shim, Port::North(2), outputs[1]);
        for channel in 0..2 {
            p.enable_tokens(shim, Direction::S2MM, channel);
        }
    }
    p
}

/// Writes the commands and DMA tasks of an operation, then waits for it.
fn encode(p: &mut Program, operation: &Operation) {
    let lock = |id, value| Some(Lock { id, value });
    for task in operation {
        let tile = core_tile(task.core);
        let y_bd = BufferDescriptor {
            address: core::memory::Y,
            length: task.output.1 as u32,
            acquire: lock(core::lock::Y_FULL, -1),
            release: lock(core::lock::Y_FREE, 1),
            ..Default::default()
        };
        p.buffer_descriptor(tile, 3, &y_bd);
        p.start_dma(tile, Direction::MM2S, 0, 3, 1, false);
        p.block_write(tile, core::memory::COMMAND + 4, &task.command[1..]);
        p.write(tile, core::memory::COMMAND, task.command[0]);

        // The shim: inputs up, chained, and the output down.
        let shim = Tile::new(tile.column, 0);
        let channel = (task.core % 2) as u8;
        let ids = [2 * channel, 2 * channel + 1];
        assert!(task.inputs.len() <= ids.len());
        for (i, &(arg, offset, bytes)) in task.inputs.iter().enumerate() {
            let bd = BufferDescriptor {
                address: offset as u32,
                length: (bytes / 4) as u32,
                next: (i + 1 < task.inputs.len()).then(|| ids[i + 1]),
                ..Default::default()
            };
            p.shim_buffer_descriptor(shim, ids[i], &bd, arg);
        }
        p.start_dma(shim, Direction::MM2S, channel, ids[0], 1, false);
        let (offset, words) = task.output;
        let bd = BufferDescriptor {
            address: offset as u32,
            length: words as u32,
            ..Default::default()
        };
        p.shim_buffer_descriptor(shim, 4 + channel, &bd, ARG_POOL);
        p.start_dma(shim, Direction::S2MM, channel, 4 + channel, 1, true);
    }
    for task in operation {
        let tile = core_tile(task.core);
        p.wait_dma(tile.column, Direction::S2MM, (task.core % 2) as u8);
    }
}

impl Backend {
    /// Sets up the NPU for a graph whose values are at `offsets` in a pool
    /// of `pool_size` bytes, or `None` if there is no NPU.
    pub(crate) fn new(
        graph: &Graph,
        offsets: &[usize],
        pool_size: usize,
    ) -> Option<(Self, Vec<Step>)> {
        let context = match Context::init(ContextDesc::default()) {
            Ok(context) => context,
            Err(e) => {
                log::info!("No NPU: {e:?}");
                return None;
            }
        };
        let buffer = |name, size: usize, memory| {
            context
                .create_buffer(BufferDesc {
                    name,
                    size: size.max(1) as u64,
                    memory,
                })
                .unwrap()
        };

        let core = core::program();
        // Plan: NPU segments and CPU nodes in turn.
        let mut plan = Vec::new();
        let mut segments: Vec<Vec<Operation>> = Vec::new();
        let mut weight_offsets = HashMap::new();
        let mut weights_size = 0;
        let mut weights = |id: NodeId| {
            *weight_offsets.entry(id).or_insert_with(|| {
                let offset = weights_size;
                weights_size += graph.node(id).ty.size();
                offset
            })
        };
        for id in 0..graph.nodes().len() as NodeId {
            match lower(graph, id, offsets, &core.routines, &mut weights) {
                Some(ops) => {
                    if !matches!(plan.last(), Some(Step::Npu(_))) {
                        plan.push(Step::Npu(segments.len()));
                        segments.push(Vec::new());
                    }
                    segments.last_mut().unwrap().extend(ops);
                }
                None if graph.node(id).op.computes() => plan.push(Step::Cpu(id)),
                None => {}
            }
        }

        let hw = context
            .create_hw_context(HwContextDesc {
                name: "session",
                num_tiles: (COLUMNS * 4) as u32,
                priority: Default::default(),
            })
            .unwrap();
        let pdi = crate::amdxdna::pdi::empty();
        let image = buffer("pdi", pdi.len(), Memory::Device);
        unsafe {
            image
                .data()
                .copy_from_nonoverlapping(pdi.as_ptr(), pdi.len())
        };
        context
            .sync_buffer(image.into(), image.size(), SyncDirection::ToDevice)
            .unwrap();
        context
            .configure_hw_context(hw, &[ComputeUnitDesc { image, function: 0 }])
            .unwrap();
        let encoder = context
            .create_command_encoder(CommandEncoderDesc {
                name: "session",
                hw_context: hw,
            })
            .unwrap();
        // Vectors are read in whole chunks, past their end.
        let pool = buffer("pool", pool_size + 2 * core::CHUNK_BYTES, Memory::Shared);
        let weights = buffer("weights", weights_size, Memory::Shared);

        let upload = |program: &Program| {
            let words = program.transaction(PARTITION);
            let instructions = buffer("instructions", words.len() * 4, Memory::Device);
            unsafe {
                (instructions.data() as *mut u32)
                    .copy_from_nonoverlapping(words.as_ptr(), words.len())
            };
            context
                .sync_buffer(
                    instructions.into(),
                    instructions.size(),
                    SyncDirection::ToDevice,
                )
                .unwrap();
            (instructions, words.len() as u32)
        };
        let segments = segments
            .iter()
            .map(|operations| {
                let mut p = Program::default();
                let (mut touched, mut written) = (Vec::new(), Vec::new());
                for operation in operations {
                    encode(&mut p, operation);
                    for task in operation {
                        let inputs = task.inputs.iter().filter(|i| i.0 == ARG_POOL);
                        touched.extend(inputs.map(|&(_, offset, bytes)| (offset, bytes)));
                        written.push((task.output.0, task.output.1 * 4));
                    }
                }
                touched.extend_from_slice(&written);
                let (instructions, words) = upload(&p);
                Segment {
                    instructions,
                    words,
                    touched,
                    written,
                }
            })
            .collect();

        let (instructions, words) = upload(&setup(&core.code));
        let mut backend = Self {
            context,
            hw,
            encoder,
            image,
            pool,
            weights,
            weight_offsets,
            segments,
        };
        backend.submit(instructions, words);
        backend.context.destroy_buffer(instructions);
        log::info!(
            "NPU runs {} segments, with {} MB of weights",
            backend.segments.len(),
            weights_size >> 20
        );
        Some((backend, plan))
    }

    /// Host memory of all values.
    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool.data()
    }

    /// Updates the NPU's copy of a parameter: blocks of 16 rows, transposed.
    pub(crate) fn set_parameter(&self, graph: &Graph, id: NodeId, data: &[u8]) {
        let Some(&offset) = self.weight_offsets.get(&id) else {
            return;
        };
        let shape = &graph.node(id).ty.shape;
        let (rows, columns) = (shape[0], shape[1]);
        let source =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const Bf16, rows * columns) };
        let target = unsafe {
            std::slice::from_raw_parts_mut(
                self.weights.data().add(offset) as *mut Bf16,
                rows * columns,
            )
        };
        let mut index = 0;
        for block in source.chunks(core::BLOCK * columns) {
            for column in 0..columns {
                for row in 0..core::BLOCK {
                    target[index] = block[row * columns + column];
                    index += 1;
                }
            }
        }
        let piece = self.weights.at(offset as u64);
        let size = (rows * columns * 2) as u64;
        (self.context)
            .sync_buffer(piece, size, SyncDirection::ToDevice)
            .unwrap();
    }

    fn submit(&mut self, instructions: Buffer, words: u32) {
        // The "MLIR_AIE" kernel's registers: opcode, instructions, their
        // count in words, five buffer arguments.
        let split = |value: u64| [value as u32, (value >> 32) as u32];
        let mut registers = Vec::with_capacity(15);
        registers.extend(split(OPCODE_TRANSACTION));
        registers.extend(split(instructions.device_address()));
        registers.push(words);
        for argument in [
            self.pool.device_address(),
            self.weights.device_address(),
            0,
            0,
            0,
        ] {
            registers.extend(split(argument));
        }
        self.encoder.start();
        let buffers = [instructions, self.pool, self.weights];
        self.encoder.dispatch(0, &registers, &buffers);
        let sync_point = self.context.submit(&mut self.encoder).unwrap();
        let done = self.context.wait_for(&sync_point, TIMEOUT_MS).unwrap();
        assert!(done, "NPU timed out");
    }

    pub(crate) fn run_segment(&mut self, index: usize) {
        let segment = &self.segments[index];
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::ToDevice)
                .unwrap();
        };
        segment.touched.iter().for_each(sync);
        let (instructions, words) = (segment.instructions, segment.words);
        self.submit(instructions, words);
        let segment = &self.segments[index];
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::FromDevice)
                .unwrap();
        };
        segment.written.iter().for_each(sync);
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.context.destroy_command_encoder(&mut self.encoder);
        self.context.destroy_hw_context(self.hw);
        for segment in self.segments.drain(..) {
            self.context.destroy_buffer(segment.instructions);
        }
        for buffer in [self.pool, self.weights, self.image] {
            self.context.destroy_buffer(buffer);
        }
    }
}
