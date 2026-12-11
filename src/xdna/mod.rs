//! Runs graphs on AMD XDNA NPUs, through the kernel driver.
//!
//! The array is set up once per session: eight cores (two rows of four
//! columns) run the same [program](core::program), each fed by a shim DMA
//! channel of its own, and the memory tiles keep values between operations,
//! see [`transport`]. An operation splits into tasks for the cores: rows of
//! a matrix product, slices of a lane-wise one. A run of consecutive
//! operations the NPU supports becomes one transaction: for each operation
//! it writes commands and DMA tasks, then waits for its receipt. Operations
//! that depend on the position of the run get encoded again before each, in
//! place.
//!
//! States are the NPU's: the host makes them visible to it only when it
//! writes them, and never reads them back.

mod core;
mod lower;
mod math;
mod transport;

use std::{cell::Cell, ops::Range as Words};

use crate::{
    ArrayInfo, BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, DType, Device,
    HwContextDesc, Memory, NotSupportedError, SyncDirection,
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
/// Buffer arguments of every transaction.
const ARG_POOL: u8 = 0;
const ARG_WEIGHTS: u8 = 1;
const ARG_COMMANDS: u8 = 2;
const TIMEOUT_MS: u32 = 10_000;

/// Byte ranges of the pool.
type Range = (usize, usize);

struct Segment {
    instructions: Buffer,
    words: u32,
    /// Values the host writes that the NPU reads, made visible before, and
    /// values the NPU writes that the host reads, made visible after.
    flushed: Vec<Range>,
    invalidated: Vec<Range>,
    dynamic: Vec<Dynamic>,
}

/// A node lowered again for each run: its words, the offset of its first
/// command, and the transport of its operations.
struct Dynamic {
    node: NodeId,
    words: Words<usize>,
    first: usize,
    planned: Vec<Planned>,
}

use lower::{Lowered, Lowerer, Operation};
use transport::{Commands, Planned};

pub(crate) struct Backend {
    context: Context,
    hw: HwContext,
    encoder: CommandEncoder,
    image: Buffer,
    pool: Buffer,
    weights: Buffer,
    commands: Buffer,
    lowerer: Lowerer,
    segments: Vec<Segment>,
}

fn core_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, CORE_ROWS[index % 2])
}

/// Everything that stays for the session: core code, routes, locks, and
/// the input of idle cores.
fn setup(code: &[u8], commands: Buffer) -> Program {
    let mut p = Program::default();
    let constants = math::table();
    let lock = |id, value| Some(Lock { id, value });
    for index in 0..CORES {
        let tile = core_tile(index);
        p.load_core(tile, code);
        p.block_write(tile, core::memory::CONSTANTS, &constants);
        for (direction, channel) in [
            (Direction::S2MM, 0),
            (Direction::S2MM, 1),
            (Direction::MM2S, 0),
        ] {
            p.reset_channel(tile, direction, channel);
        }
        for id in 0..16 {
            p.set_lock(tile, id, 0);
        }
        for (id, value) in core::lock::INITIAL {
            p.set_lock(tile, id, value);
        }
        // Input forever, into each buffer in turn: streamed by chunks,
        // broadcast by packets.
        let buffers = core::memory::W.into_iter().zip(core::memory::IN);
        for (i, (streamed, broadcast)) in (0..2u8).zip(buffers) {
            let streamed = BufferDescriptor {
                address: streamed,
                length: (core::CHUNK_BYTES / 4) as u32,
                acquire: lock(core::lock::W_FREE, -1),
                release: lock(core::lock::W_FULL, 1),
                next: Some(2 - i),
                ..Default::default()
            };
            p.buffer_descriptor(tile, 1 + i, &streamed);
            let broadcast = BufferDescriptor {
                address: broadcast,
                length: core::MAX_INPUT as u32,
                acquire: lock(core::lock::IN_FREE, -1),
                release: lock(core::lock::IN_FULL, 1),
                next: Some(5 - i),
                ..Default::default()
            };
            p.buffer_descriptor(tile, 4 + i, &broadcast);
        }
        p.finish_on_tlast(tile, 1);
        p.start_dma(tile, Direction::S2MM, 0, 1, 1, false);
        p.start_dma(tile, Direction::S2MM, 1, 4, 1, false);
        p.enable_core(tile);
    }
    let nop = BufferDescriptor {
        length: (core::CHUNK_BYTES / 4) as u32,
        ..Default::default()
    };
    let nop_address = commands.device_address() + transport::NOP_COMMAND as u64;
    for column in 0..COLUMNS {
        let [shim, memory, low, high] = [0, 1, 2, 3].map(|row| Tile::new(column, row));
        for channel in 0..2 {
            p.reset_channel(memory, Direction::S2MM, channel);
            p.reset_channel(memory, Direction::MM2S, channel);
            p.shim_buffer_descriptor_at(shim, 8 * channel + transport::NOP_BD, &nop, nop_address);
        }
        let inputs = [0, 1].map(|ch| p.shim_dma_port(shim, Direction::MM2S, ch));
        // Up: channel 0 to the low core, 1 to the high one.
        p.connect(shim, inputs[0], Port::North(1));
        p.connect(memory, Port::South(1), Port::North(1));
        p.connect(low, Port::South(1), Port::Dma(0));
        p.connect(shim, inputs[1], Port::North(2));
        p.connect(memory, Port::South(2), Port::North(2));
        p.connect(low, Port::South(2), Port::North(2));
        p.connect(high, Port::South(2), Port::Dma(0));
        // Outputs down to the memory tile.
        p.connect(low, Port::Dma(0), Port::South(0));
        p.connect(memory, Port::North(0), Port::Dma(0));
        p.connect(high, Port::Dma(0), Port::South(1));
        p.connect(low, Port::North(1), Port::South(1));
        p.connect(memory, Port::North(1), Port::Dma(1));
        // Packets from memory tile 1, along the low cores.
        let from = match column {
            0 => Port::East(0),
            1 => Port::South(4),
            _ => Port::West(0),
        };
        let mut to = vec![Port::Dma(1), Port::North(4)];
        to.extend((column == 1).then_some(Port::West(0)));
        to.extend((column == 1 || column == 2).then_some(Port::East(0)));
        for to in to {
            p.connect(low, from, to);
        }
        p.connect(high, Port::South(4), Port::Dma(1));
    }
    let (shim, memory) = (Tile::new(1, 0), Tile::new(1, 1));
    p.connect(memory, Port::Dma(0), Port::North(4));
    p.connect(memory, Port::Dma(1), Port::South(3));
    let output = p.shim_dma_port(shim, Direction::S2MM, 0);
    p.connect(shim, Port::North(3), output);
    p.enable_tokens(shim, Direction::S2MM, 0);
    p
}

/// Whether the code is for an array: AIE-ML, version 1.1 to the driver,
/// with a row of shim tiles and a row of memory tiles under the cores.
fn supports(array: &ArrayInfo) -> bool {
    let (shim, memory) = (array.shim, array.mem);
    array.version == [1, 1]
        && array.rows == PARTITION.rows as u16
        && array.columns >= COLUMNS as u16
        && (shim.start, shim.count, memory.start, memory.count) == (0, 1, 1, 1)
}

/// The NPU that sessions run on.
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    let context = Context::init(ContextDesc::default())?;
    let capabilities = context.capabilities();
    let array = &capabilities.array;
    if !supports(array) {
        return Err(NotSupportedError::NoSupportedDeviceFound);
    }
    let info = context.device_information();
    let [vendor, id, revision] = info.pci_id;
    let mut details = vec![
        ("node".to_string(), info.path.display().to_string()),
        (
            "PCI".to_string(),
            format!("{vendor:04x}:{id:04x} rev {revision:02x}"),
        ),
    ];
    if let Some([major, minor, patch, build]) = capabilities.firmware_version {
        let version = format!("{major}.{minor}.{patch}.{build}");
        details.push(("firmware".to_string(), version));
    }
    let [major, minor] = array.version;
    details.push((
        "array".to_string(),
        format!(
            "AIE {major}.{minor}, {} columns x {} rows",
            array.columns, array.rows
        ),
    ));
    for (kind, rows) in [
        ("shim", array.shim),
        ("mem", array.mem),
        ("core", array.core),
    ] {
        details.push((
            format!("{kind} rows"),
            format!(
                "{}..{}: {} DMA channels, {} locks",
                rows.start,
                rows.start + rows.count,
                rows.dma_channels,
                rows.locks
            ),
        ));
    }
    for clock in &capabilities.clocks {
        let frequency = format!("{} MHz", clock.frequency_mhz);
        details.push((format!("{} clock", clock.name), frequency));
    }
    Ok(Device {
        name: info.device_name.clone(),
        driver: format!("{} {}", info.driver_name, info.driver_info),
        details,
    })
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
        let array = &context.capabilities().array;
        if !supports(array) {
            log::info!("No NPU this code is for: {array:?}");
            return None;
        }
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
        // Plan: NPU segments and CPU nodes in turn. Lowering at position 0
        // tells which nodes depend on it.
        let lowerer = Lowerer::new(graph, pool_size, &core.routines);
        let mut plan = Vec::new();
        let mut segments: Vec<Vec<(NodeId, bool, Vec<Operation>)>> = Vec::new();
        for id in 0..graph.nodes().len() as NodeId {
            let dynamic = Cell::new(false);
            let position = |_| {
                dynamic.set(true);
                0
            };
            match lowerer.lower(graph, offsets, id, &position) {
                Lowered::Npu(ops) => {
                    if !matches!(plan.last(), Some(Step::Npu(_))) {
                        plan.push(Step::Npu(segments.len()));
                        segments.push(Vec::new());
                    }
                    segments.last_mut().unwrap().push((id, dynamic.get(), ops));
                }
                Lowered::Cpu if graph.node(id).op.computes() => plan.push(Step::Cpu(id)),
                Lowered::Cpu | Lowered::Absorbed => {}
            }
        }
        // Values the host writes for a run, and those it reads: inputs, and
        // what goes in and out of CPU steps. Sessions make other values the
        // host writes visible as it sets them.
        let range = |id: NodeId| (offsets[id as usize], graph.node(id).ty.size());
        let cpu_steps = (plan.iter()).filter_map(|step| match *step {
            Step::Cpu(id) => Some(id),
            Step::Npu(_) => None,
        });
        let inputs = (0..graph.nodes().len() as NodeId)
            .filter(|&id| matches!(graph.node(id).op, Op::Input { .. }));
        let host_written: Vec<Range> = inputs.chain(cpu_steps.clone()).map(range).collect();
        let host_read: Vec<Range> = cpu_steps
            .flat_map(|id| graph.node(id).inputs.clone())
            .chain(graph.outputs().iter().copied())
            .map(range)
            .collect();
        // Those of `values` that `ranges` overlap.
        let overlapping = |values: &[Range], ranges: &[Range]| {
            let overlap = |a: &Range, b: &Range| a.0 < b.0 + b.1 && b.0 < a.0 + a.1;
            let mut found: Vec<Range> = (values.iter())
                .filter(|v| ranges.iter().any(|r| overlap(v, r)))
                .copied()
                .collect();
            found.sort();
            found.dedup();
            found
        };
        let weights_size = lowerer.weights_size;
        let states: Vec<Range> = (0..graph.nodes().len() as NodeId)
            .filter(|&id| matches!(graph.node(id).op, Op::State { .. }))
            .map(range)
            .collect();
        let operations: Vec<&Operation> = (segments.iter().flatten())
            .flat_map(|(_, _, operations)| operations)
            .collect();
        let mut planned = transport::plan(&operations, &host_read, &states).into_iter();

        let hw = context
            .create_hw_context(HwContextDesc {
                name: "session",
                num_tiles: (COLUMNS * 4) as u32,
                priority: Default::default(),
            })
            .unwrap();
        let pdi = crate::amdxdna::pdi::empty();
        let image = context.upload("pdi", Memory::Device, &pdi).unwrap();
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
        let pool_size = lowerer.pool_size + core::CHUNK_BYTES;
        let pool = buffer("pool", pool_size, Memory::Shared);
        let weights = buffer("weights", weights_size, Memory::Shared);
        let tasks: usize = (planned.as_slice().iter())
            .flat_map(|p| p.loads.iter().map(|(load, _)| load))
            .chain(operations)
            .map(|operation| operation.tasks.len())
            .sum();
        let size = Commands::size(tasks);
        let mut commands = Commands::new(buffer("commands", size, Memory::Shared));

        let upload = |program: &Program| {
            let words = program.transaction(PARTITION);
            let instructions = context.upload("instructions", Memory::Device, &words);
            (instructions.unwrap(), words.len() as u32)
        };
        let segments = segments
            .iter()
            .map(|nodes| {
                let mut p = Program::default();
                let (mut touched, mut written, mut dynamic) = (Vec::new(), Vec::new(), Vec::new());
                for &(id, depends, ref operations) in nodes {
                    let (start, first) = (p.commands.len(), commands.next);
                    let planned: Vec<Planned> = planned.by_ref().take(operations.len()).collect();
                    for (operation, planned) in operations.iter().zip(&planned) {
                        let buffers = [pool, weights, commands.buffer];
                        for (load, transport) in &planned.loads {
                            transport::encode(&mut p, load, transport, buffers, &mut commands);
                        }
                        let transport = &planned.transport;
                        transport::encode(&mut p, operation, transport, buffers, &mut commands);
                        let loads = planned.loads.iter().map(|(load, _)| load);
                        for task in loads.chain([operation]).flat_map(|o| &o.tasks) {
                            let inputs = task.inputs.iter().filter(|i| i.arg == ARG_POOL);
                            touched.extend(inputs.map(|i| (i.offset, i.bytes)));
                        }
                        for task in &operation.tasks {
                            let outputs = task.outputs.iter();
                            written.extend(outputs.map(|&(offset, words)| (offset, words * 4)));
                        }
                    }
                    if depends {
                        dynamic.push(Dynamic {
                            node: id,
                            words: p.word(start)..p.word(p.commands.len()),
                            first,
                            planned,
                        });
                    }
                }
                let (instructions, words) = upload(&p);
                Segment {
                    instructions,
                    words,
                    flushed: overlapping(&host_written, &touched),
                    invalidated: overlapping(&host_read, &written),
                    dynamic,
                }
            })
            .collect();

        let commands = commands.buffer;
        let size = commands.size();
        (context.sync_buffer(commands.into(), size, SyncDirection::ToDevice)).unwrap();
        let (instructions, words) = upload(&setup(&core.code, commands));
        let mut backend = Self {
            context,
            hw,
            encoder,
            image,
            pool,
            weights,
            commands,
            lowerer,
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

    /// Makes what the host wrote to bytes of the pool visible to the NPU.
    pub(crate) fn flush(&self, offset: usize, size: usize) {
        let piece = self.pool.at(offset as u64);
        (self.context)
            .sync_buffer(piece, size as u64, SyncDirection::ToDevice)
            .unwrap();
    }

    /// Updates the NPU's copies of a parameter: blocks of 16 rows,
    /// transposed. `int8` ones go as nibbles, see `core::int8_block`, with
    /// their scales.
    pub(crate) fn set_parameter(&self, graph: &Graph, id: NodeId, data: &[u8]) {
        let Some(placements) = self.lowerer.placements.get(&id) else {
            return;
        };
        let ty = &graph.node(id).ty;
        let (rows, columns) = (ty.shape[0], ty.shape[1]);
        let block = core::BLOCK * columns;
        let target = |offset: usize, bytes: usize| unsafe {
            std::slice::from_raw_parts_mut(self.weights.data().add(offset), bytes)
        };
        let sync = |offset: usize, bytes: usize| {
            let piece = self.weights.at(offset as u64);
            (self.context)
                .sync_buffer(piece, bytes as u64, SyncDirection::ToDevice)
                .unwrap();
        };
        for placement in placements {
            let first = placement.block * core::BLOCK;
            match ty.dtype {
                DType::BF16 => {
                    let source = |row: usize, column: usize| {
                        let at = 2 * ((first + row) * columns + column);
                        [data[at], data[at + 1]]
                    };
                    let weights = target(placement.offset, block * 2);
                    for (i, value) in weights.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        *value = source(i % core::BLOCK, i / core::BLOCK);
                    }
                    sync(placement.offset, block * 2);
                }
                DType::Q8 => {
                    let (scales, values) = data.split_at(rows * 4);
                    let stored = |row: usize, column: usize| {
                        (values[(first + row) * columns + column] as i8 as i32 + 128) as u8
                    };
                    let weights = target(placement.offset, block);
                    // Tiles of 8 columns by 4 rows, a column at a time.
                    for (t, bytes) in weights.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        let (group, tile) = (t / 4, t % 4);
                        bytes.fill(0);
                        for k in 0..64 {
                            let (high, lane) = (k / 32, k % 32);
                            let (column, row) = (8 * group + lane / 4, 4 * tile + lane % 4);
                            let nibble = stored(row, column) >> (4 * high) & 15;
                            bytes[k / 2] |= nibble << (4 * (k % 2));
                        }
                    }
                    sync(placement.offset, block);
                    let scales = &scales[first * 4..][..core::BLOCK * 4];
                    target(placement.scales, scales.len()).copy_from_slice(scales);
                    sync(placement.scales, scales.len());
                }
                _ => unreachable!(),
            }
        }
    }

    fn submit(&mut self, instructions: Buffer, words: u32) {
        self.encoder.start();
        let arguments = [self.pool, self.weights, self.commands];
        (self.encoder).transaction(instructions, words, &arguments);
        let sync_point = self.context.submit(&mut self.encoder).unwrap();
        let done = self.context.wait_for(&sync_point, TIMEOUT_MS).unwrap();
        assert!(done, "NPU timed out");
    }

    /// Runs a segment of the plan, at the positions the pool holds.
    pub(crate) fn run_segment(&mut self, index: usize, graph: &Graph, offsets: &[usize]) {
        let pool = self.pool.data();
        let pos = |id: NodeId| unsafe { *(pool.add(offsets[id as usize]) as *const u32) } as usize;
        for table in &self.lowerer.tables {
            let half = table.dim / 2;
            let data = unsafe {
                std::slice::from_raw_parts_mut(pool.add(table.offset) as *mut f32, table.dim)
            };
            for i in 0..half {
                let rotation =
                    crate::cpu::rotation(pos(table.pos) as f32, i, table.theta, table.dim);
                (data[i], data[half + i]) = rotation;
            }
            self.flush(table.offset, table.dim * 4);
        }
        let segment = &self.segments[index];
        for dynamic in &segment.dynamic {
            let (words, first) = (&dynamic.words, dynamic.first);
            let Lowered::Npu(operations) = self.lowerer.lower(graph, offsets, dynamic.node, &pos)
            else {
                unreachable!()
            };
            let mut p = Program::default();
            let buffers = [self.pool, self.weights, self.commands];
            let mut commands = Commands {
                buffer: self.commands,
                next: first,
            };
            assert_eq!(operations.len(), dynamic.planned.len());
            for (operation, planned) in operations.iter().zip(&dynamic.planned) {
                for (load, transport) in &planned.loads {
                    transport::encode(&mut p, load, transport, buffers, &mut commands);
                }
                transport::encode(
                    &mut p,
                    operation,
                    &planned.transport,
                    buffers,
                    &mut commands,
                );
            }
            let piece = self.commands.at(first as u64);
            let size = (commands.next - first) as u64;
            (self.context)
                .sync_buffer(piece, size, SyncDirection::ToDevice)
                .unwrap();
            let new = p.words();
            assert_eq!(new.len(), words.len(), "Operations changed shape");
            let target = segment.instructions.data() as *mut u32;
            unsafe {
                target
                    .add(words.start)
                    .copy_from_nonoverlapping(new.as_ptr(), new.len())
            };
            let piece = segment.instructions.at(words.start as u64 * 4);
            (self.context)
                .sync_buffer(piece, words.len() as u64 * 4, SyncDirection::ToDevice)
                .unwrap();
        }
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::ToDevice)
                .unwrap();
        };
        segment.flushed.iter().for_each(sync);
        let (instructions, words) = (segment.instructions, segment.words);
        self.submit(instructions, words);
        let segment = &self.segments[index];
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::FromDevice)
                .unwrap();
        };
        segment.invalidated.iter().for_each(sync);
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.context.destroy_command_encoder(&mut self.encoder);
        self.context.destroy_hw_context(self.hw);
        for segment in self.segments.drain(..) {
            self.context.destroy_buffer(segment.instructions);
        }
        for buffer in [self.pool, self.weights, self.commands, self.image] {
            self.context.destroy_buffer(buffer);
        }
    }
}
