//! Runs graphs on AMD XDNA NPUs, through the kernel driver.
//!
//! The array is set up once per session: eight cores (two rows of four
//! columns) run the same [program](core::program), each fed by a shim DMA
//! channel of its own. A run of consecutive operations the NPU supports
//! becomes one transaction: for each operation it writes commands and DMA
//! tasks, then waits for the results to land in host memory.

mod core;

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
    /// Ranges the NPU reads, then writes.
    inputs: Vec<Range>,
    outputs: Vec<Range>,
}

/// `y = W x` for one row of `x`.
struct MatrixVector {
    weights: NodeId,
    x: usize,
    y: usize,
}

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

/// Whether the NPU runs a node, and how.
fn lower(graph: &Graph, id: NodeId, offsets: &[usize]) -> Option<Vec<MatrixVector>> {
    let node = graph.node(id);
    let Op::MatMul { transpose_b: true } = node.op else {
        return None;
    };
    let (x, w) = (graph.node(node.inputs[0]), graph.node(node.inputs[1]));
    let &[rows, columns] = &w.ty.shape[..] else {
        return None;
    };
    let supported = matches!(w.op, Op::Parameter { .. })
        && w.ty.dtype == DType::BF16
        && x.ty.dtype == DType::F32
        && rows.is_multiple_of(core::BLOCK)
        && columns.is_multiple_of(2 * core::CHUNK)
        && columns <= core::MAX_COLUMNS
        && rows / core::BLOCK <= CORES * ((core::memory::END - core::memory::Y) as usize / 64);
    let count = x.ty.num_elements() / columns;
    supported.then(|| {
        (0..count)
            .map(|t| MatrixVector {
                weights: node.inputs[1],
                x: offsets[node.inputs[0] as usize] + t * columns * 4,
                y: offsets[id as usize] + t * rows * 4,
            })
            .collect()
    })
}

fn core_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, CORE_ROWS[index % 2])
}

/// Everything that stays for the session: core code, routes, locks.
fn setup() -> Program {
    let mut p = Program::default();
    let code = core::program();
    let lock = |id, value| Some(Lock { id, value });
    let w_bd = |index: usize| BufferDescriptor {
        address: core::memory::W[index],
        length: (core::BLOCK * core::CHUNK / 2) as u32,
        acquire: lock(core::lock::W_FREE, -1),
        release: lock(core::lock::W_FULL, 1),
        next: Some(2 - index as u8),
        ..Default::default()
    };
    for index in 0..CORES {
        let tile = core_tile(index);
        p.load_core(tile, &code);
        p.reset_channel(tile, Direction::S2MM, 0);
        p.reset_channel(tile, Direction::MM2S, 0);
        for id in 0..16 {
            p.set_lock(tile, id, 0);
        }
        for (id, value) in core::lock::INITIAL {
            p.set_lock(tile, id, value);
        }
        p.buffer_descriptor(tile, 1, &w_bd(0));
        p.buffer_descriptor(tile, 2, &w_bd(1));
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

impl MatrixVector {
    fn encode(&self, p: &mut Program, graph: &Graph, weight_offsets: &HashMap<NodeId, usize>) {
        let shape = &graph.node(self.weights).ty.shape;
        let (rows, columns) = (shape[0], shape[1]);
        let blocks = rows / core::BLOCK;
        let block_bytes = core::BLOCK * columns * 2;
        let lock = |id, value| Some(Lock { id, value });
        let mut first_block = 0;
        let mut waits = Vec::new();
        for index in 0..CORES {
            let count = blocks / CORES + (index < blocks % CORES) as usize;
            if count == 0 {
                continue;
            }
            let tile = core_tile(index);
            p.block_write(
                tile,
                core::memory::COMMAND,
                &[
                    core::command::MATRIX_VECTOR,
                    (columns / 64) as u32,
                    count as u32,
                ],
            );
            // Restart the input chain: the vector, then weights forever.
            p.reset_channel(tile, Direction::S2MM, 0);
            p.set_lock(tile, core::lock::W_FREE, 2);
            p.set_lock(tile, core::lock::W_FULL, 0);
            let x_bd = BufferDescriptor {
                address: core::memory::X,
                length: columns as u32,
                acquire: lock(core::lock::X_FREE, -1),
                release: lock(core::lock::X_FULL, 1),
                next: Some(1),
                ..Default::default()
            };
            let y_bd = BufferDescriptor {
                address: core::memory::Y,
                length: (count * core::BLOCK) as u32,
                acquire: lock(core::lock::Y_FULL, -1),
                release: lock(core::lock::Y_FREE, 1),
                ..Default::default()
            };
            p.buffer_descriptor(tile, 0, &x_bd);
            p.buffer_descriptor(tile, 3, &y_bd);
            p.start_dma(tile, Direction::S2MM, 0, 0, 1, false);
            p.start_dma(tile, Direction::MM2S, 0, 3, 1, false);
            p.set_lock(tile, core::lock::COMMAND, 1);

            // The shim: the vector and this core's weights up, its rows down.
            let shim = Tile::new(tile.column, 0);
            let channel = (index % 2) as u8;
            let host = |address: usize, length: usize, next| BufferDescriptor {
                address: address as u32,
                length: length as u32,
                next,
                ..Default::default()
            };
            let weights = weight_offsets[&self.weights] + first_block * block_bytes;
            let (x_id, w_id, y_id) = (2 * channel, 2 * channel + 1, 4 + channel);
            p.shim_buffer_descriptor(shim, x_id, &host(self.x, columns, Some(w_id)), ARG_POOL);
            let w_bd = host(weights, count * block_bytes / 4, None);
            p.shim_buffer_descriptor(shim, w_id, &w_bd, ARG_WEIGHTS);
            p.start_dma(shim, Direction::MM2S, channel, x_id, 1, false);
            let y = self.y + first_block * core::BLOCK * 4;
            let y_bd = host(y, count * core::BLOCK, None);
            p.shim_buffer_descriptor(shim, y_id, &y_bd, ARG_POOL);
            p.start_dma(shim, Direction::S2MM, channel, y_id, 1, true);
            waits.push((tile.column, channel));
            first_block += count;
        }
        for (column, channel) in waits {
            p.wait_dma(column, Direction::S2MM, channel);
        }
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

        // Plan: NPU segments and CPU nodes in turn.
        let mut plan = Vec::new();
        let mut segments: Vec<Vec<MatrixVector>> = Vec::new();
        let mut weight_offsets = HashMap::new();
        let mut weights_size = 0;
        for id in 0..graph.nodes().len() as NodeId {
            match lower(graph, id, offsets) {
                Some(ops) => {
                    for op in ops.iter() {
                        weight_offsets.entry(op.weights).or_insert_with(|| {
                            let offset = weights_size;
                            weights_size += graph.node(op.weights).ty.size();
                            offset
                        });
                    }
                    if !matches!(plan.last(), Some(Step::Npu(_))) {
                        plan.push(Step::Npu(segments.len()));
                        segments.push(Vec::new());
                    }
                    segments.last_mut().unwrap().extend(ops);
                }
                None => plan.push(Step::Cpu(id)),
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
        let pool = buffer("pool", pool_size, Memory::Shared);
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
            .map(|ops| {
                let mut p = Program::default();
                let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
                for op in ops {
                    op.encode(&mut p, graph, &weight_offsets);
                    let shape = &graph.node(op.weights).ty.shape;
                    inputs.push((op.x, shape[1] * 4));
                    outputs.push((op.y, shape[0] * 4));
                }
                let (instructions, words) = upload(&p);
                Segment {
                    instructions,
                    words,
                    inputs,
                    outputs,
                }
            })
            .collect();

        let (instructions, words) = upload(&setup());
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
        segment.inputs.iter().chain(&segment.outputs).for_each(sync);
        let (instructions, words) = (segment.instructions, segment.words);
        self.submit(instructions, words);
        let segment = &self.segments[index];
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::FromDevice)
                .unwrap();
        };
        segment.outputs.iter().for_each(sync);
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
