//! Runs graphs on AMD XDNA NPUs, through the kernel driver.
//!
//! The array is set up once per session: eight cores (two rows of four
//! columns) run the same [program](core::program), each fed by a shim DMA
//! channel of its own. An operation splits into tasks for the cores: rows of
//! a matrix product, slices of a lane-wise one. A run of consecutive
//! operations the NPU supports becomes one transaction: for each operation
//! it writes commands and DMA tasks, then waits for the results to land in
//! host memory. Operations that depend on the position of the run get
//! encoded again before each, in place.
//!
//! States are the NPU's: the host makes them visible to it only when it
//! writes them, and never reads them back.

mod core;
mod lower;
mod math;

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
/// Shim descriptors of a channel's inputs, of its 8: the rest are outputs.
const INPUT_BDS: u8 = 5;

/// Byte ranges of the pool.
type Range = (usize, usize);

struct Segment {
    instructions: Buffer,
    words: u32,
    /// Values the host writes that the NPU reads, made visible before, and
    /// values the NPU writes that the host reads, made visible after.
    flushed: Vec<Range>,
    invalidated: Vec<Range>,
    /// Nodes lowered again for each run, with their words and the offset
    /// of their first command.
    dynamic: Vec<(NodeId, Words<usize>, usize)>,
}

use lower::{Input, Lowered, Lowerer, Operation};

/// Chunks of host memory that hold commands, handed out in turn.
struct Commands {
    buffer: Buffer,
    next: usize,
}

impl Commands {
    /// Writes a command in the next chunk: the input that goes first.
    fn put(&mut self, command: &[u32]) -> Input {
        assert!(command.len() <= core::COMMAND_WORDS);
        assert!(self.next + core::CHUNK_BYTES <= self.buffer.size() as usize);
        let words = unsafe { self.buffer.data().add(self.next) } as *mut u32;
        unsafe { words.copy_from_nonoverlapping(command.as_ptr(), command.len()) };
        let offset = self.next;
        self.next += core::CHUNK_BYTES;
        Input {
            arg: ARG_COMMANDS,
            offset,
            bytes: core::CHUNK_BYTES,
            rows: None,
        }
    }
}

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

/// Writes the DMA tasks of an operation, with its commands, then waits for
/// it. Transfers must stay inside their `buffers`, by argument.
fn encode(p: &mut Program, operation: &Operation, buffers: [Buffer; 3], commands: &mut Commands) {
    let sizes = buffers.map(|b| b.size() as usize);
    let lock = |id, value| Some(Lock { id, value });
    for task in operation {
        let streamed: usize = task.inputs.iter().map(|i| i.bytes).sum();
        assert_eq!(
            streamed,
            core::input_bytes(&task.command),
            "Input of {task:?}"
        );
        let command = commands.put(&task.command);
        for input in std::iter::once(&command).chain(&task.inputs) {
            let end = match input.rows {
                Some((row, stride)) => input.offset + (input.bytes / row - 1) * stride + row,
                None => input.offset + input.bytes,
            };
            assert!(
                end <= sizes[input.arg as usize],
                "Past the buffer: {task:?}"
            );
        }
        for &(offset, words) in &task.outputs {
            let end = offset + words * 4;
            assert!(end <= sizes[ARG_POOL as usize], "Past the buffer: {task:?}");
        }
        let tile = core_tile(task.core);
        let words: usize = task.outputs.iter().map(|o| o.1).sum();
        let y_bd = BufferDescriptor {
            address: task.local,
            length: words as u32,
            acquire: lock(core::lock::Y_FULL, -1),
            release: lock(core::lock::Y_FREE, 1),
            ..Default::default()
        };
        p.buffer_descriptor(tile, 3, &y_bd);
        p.start_dma(tile, Direction::MM2S, 0, 3, 1, false);

        // The shim: inputs up and outputs down, each a chain of descriptors.
        let shim = Tile::new(tile.column, 0);
        let channel = (task.core % 2) as u8;
        // Descriptors from `first`, `room` of them at most.
        let chain =
            |p: &mut Program, [first, room]: [u8; 2], parts: Vec<(u8, BufferDescriptor)>| {
                assert!(parts.len() <= room as usize, "Too many parts: {task:?}");
                let count = parts.len();
                for (i, (arg, mut bd)) in parts.into_iter().enumerate() {
                    bd.next = (i + 1 < count).then_some(first + i as u8 + 1);
                    let address = buffers[arg as usize].device_address() + bd.address as u64;
                    p.shim_buffer_descriptor_at(shim, first + i as u8, &bd, address);
                }
            };
        let bd = |offset: usize, words: usize| BufferDescriptor {
            address: offset as u32,
            length: words as u32,
            ..Default::default()
        };
        let inputs = (std::iter::once(&command).chain(&task.inputs))
            .map(|input| {
                let mut bd = bd(input.offset, input.bytes / 4);
                // Rows by groups of a chunk: wraps take 10 bits.
                if let Some((row, stride)) = input.rows {
                    let group = core::CHUNK_BYTES / row;
                    assert!(input.bytes.is_multiple_of(group * row));
                    let [row, stride, group] = [row / 4, stride / 4, group].map(|v| v as u32);
                    bd.dimensions = vec![(1, row), (stride, group), (group * stride, 0)];
                }
                (input.arg, bd)
            })
            .collect();
        chain(p, [8 * channel, INPUT_BDS], inputs);
        p.start_dma(shim, Direction::MM2S, channel, 8 * channel, 1, false);
        let outputs = (task.outputs.iter())
            .map(|&(offset, words)| (ARG_POOL, bd(offset, words)))
            .collect();
        chain(p, [8 * channel + INPUT_BDS, 8 - INPUT_BDS], outputs);
        p.start_dma(
            shim,
            Direction::S2MM,
            channel,
            8 * channel + INPUT_BDS,
            1,
            true,
        );
    }
    for task in operation {
        let tile = core_tile(task.core);
        p.wait_dma(tile.column, Direction::S2MM, (task.core % 2) as u8);
    }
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
        let tasks: usize = (segments.iter().flatten())
            .flat_map(|(_, _, operations)| operations)
            .map(Vec::len)
            .sum();
        let mut commands = Commands {
            buffer: buffer("commands", tasks * core::CHUNK_BYTES, Memory::Shared),
            next: 0,
        };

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
                    for operation in operations {
                        encode(
                            &mut p,
                            operation,
                            [pool, weights, commands.buffer],
                            &mut commands,
                        );
                        for task in operation {
                            let inputs = task.inputs.iter().filter(|i| i.arg == ARG_POOL);
                            touched.extend(inputs.map(|i| (i.offset, i.bytes)));
                            let outputs = task.outputs.iter();
                            written.extend(outputs.map(|&(offset, words)| (offset, words * 4)));
                        }
                    }
                    if depends {
                        dynamic.push((id, p.word(start)..p.word(p.commands.len()), first));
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
        let (instructions, words) = upload(&setup(&core.code));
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
        for &(id, ref words, first) in &segment.dynamic {
            let Lowered::Npu(operations) = self.lowerer.lower(graph, offsets, id, &pos) else {
                unreachable!()
            };
            let mut p = Program::default();
            let buffers = [self.pool, self.weights, self.commands];
            let mut commands = Commands {
                buffer: self.commands,
                next: first,
            };
            for operation in &operations {
                encode(&mut p, operation, buffers, &mut commands);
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
