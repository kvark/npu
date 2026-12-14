//! Runs graphs on AMD XDNA NPUs, through the kernel driver.
//!
//! The array is set up once per session: eight cores (two rows of four
//! columns) run the same [program](core::program), each fed by a shim DMA
//! channel of its own, which also feeds a partner in the rows above, and
//! the memory tiles keep values between operations,
//! see [`transport`]. An operation splits into tasks for the cores: rows of
//! a matrix product, slices of a lane-wise one. A run of consecutive
//! operations the NPU supports becomes one transaction, which writes the
//! commands and DMA tasks of each operation while the one before runs.
//! Operations that depend on the position of the run get encoded again
//! before each, in place.
//!
//! States are the NPU's: the host makes them visible to it only when it
//! writes them, and never reads them back.

mod core;
mod core2p;
mod lower;
mod math;
mod math2p;
mod transport;

use std::{
    cell::{Cell, RefCell},
    ops::Range as Words,
};

use crate::{
    ArrayInfo, Bf16, BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, DType, Device,
    HwContextDesc, Memory, NotSupportedError, SyncDirection,
    aie2::{Arch, BufferDescriptor, Direction, Lock, Partition, Port, Program, Tile},
    amdxdna::{Buffer, CommandEncoder, Context, HwContext, SyncPoint},
    ir::{Graph, NodeId, Op},
    session::Step,
};

const COLUMNS: u8 = 4;
/// Rows of the cores in use, each fed by one shim DMA channel.
const CORE_ROWS: [u8; 2] = [2, 3];
/// Rows of their partners, which take the same streams, broadcast.
const PARTNER_ROWS: [u8; 2] = [4, 5];
const CORES: usize = COLUMNS as usize * CORE_ROWS.len();
const PARTITION: Partition = Partition {
    columns: COLUMNS,
    rows: 6,
};
/// mlir-aie's DPU kernel opcode for "run a transaction instruction stream".
/// Buffer arguments of every transaction.
const ARG_POOL: u8 = 0;
const ARG_WEIGHTS: u8 = 1;
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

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
    /// Values that the host rounds to `bf16` before, for GEMMs: offsets of
    /// the value and of its copy, and values.
    rounded: Vec<(usize, usize, usize)>,
    /// The dynamic nodes lowered for the next run, as the NPU ran the last.
    ahead: Option<Ahead>,
}

/// Words of the dynamic nodes of a segment, and the positions they took:
/// nodes and values.
struct Ahead {
    positions: Vec<(NodeId, usize)>,
    words: Vec<Vec<u32>>,
}

/// A node lowered again for each run: its words, where the transaction is
/// before it, and the transport of its operations.
struct Dynamic {
    node: NodeId,
    words: Words<usize>,
    cursor: Cursor,
    planned: Vec<Planned>,
}

use lower::{Lowered, Lowerer, Operation};
use transport::{Cursor, Host, Planned};

pub(crate) struct Backend {
    context: Context,
    arch: Arch,
    hw: HwContext,
    encoder: CommandEncoder,
    image: Buffer,
    pool: Buffer,
    weights: Buffer,
    /// Where receipts go in the pool.
    receipt: usize,
    lowerer: Lowerer,
    segments: Vec<Segment>,
    timing: Option<Timing>,
    /// The segment running, and when it is done.
    running: Option<(usize, SyncPoint)>,
}

/// Cycles the cores counted, see [`core::timing`].
struct Timing {
    /// Where the cores' counts land in the pool after each segment.
    offset: usize,
    /// The counts last read, and the cycles since the session started.
    last: Vec<u32>,
    cycles: Vec<u64>,
}

fn core_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, CORE_ROWS[index % 2])
}

fn partner_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, PARTNER_ROWS[index % 2])
}

/// Everything that stays for the session: core code, routes, locks and
/// input buffers.
fn setup(core: &core::Core, arch: Arch) -> Program {
    let mut p = Program::default();
    let constants = match arch {
        Arch::Aie2 => math::table(),
        Arch::Aie2p => math2p::table(),
    };
    let lock = |id, value| Some(Lock { id, value });
    let cores = (0..CORES).map(|i| (i, core_tile(i), &core.code));
    let partners = (0..CORES).map(|i| (i, partner_tile(i), &core.partner));
    for (index, tile, code) in cores.chain(partners) {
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
        p.write(tile, core::memory::OWN, core::own_command(index));
        // Input forever into rings of buffers, from descriptor `first` of
        // S2MM `channel`: streamed by chunks, and broadcast by packets.
        let rings = [
            (
                0,
                core::lock::W_FREE,
                core::memory::W.map(|a| (a, core::CHUNK_BYTES)).to_vec(),
            ),
            (1, core::lock::IN_FREE, {
                let commands = (core::memory::COMMANDS, CORES * core::COMMAND_WORDS * 4);
                let values = core::memory::IN.map(|a| (a, core::MAX_INPUT * 4));
                vec![commands, values[0], values[1]]
            }),
        ];
        p.finish_on_tlast(tile, 1);
        for (channel, free, buffers) in rings {
            let first = 1 + channel * core::memory::W.len() as u8;
            for (i, &(address, bytes)) in buffers.iter().enumerate() {
                let bd = BufferDescriptor {
                    address,
                    length: (bytes / 4) as u32,
                    acquire: lock(free, -1),
                    release: lock(free + 1, 1),
                    next: Some(first + ((i + 1) % buffers.len()) as u8),
                    ..Default::default()
                };
                p.buffer_descriptor(tile, first + i as u8, &bd);
            }
            p.start_dma(tile, Direction::S2MM, channel, first, 1, false);
        }
        p.enable_core(tile);
    }
    for column in 0..COLUMNS {
        let [shim, memory, low, high, low_partner, high_partner] =
            [0, 1, 2, 3, 4, 5].map(|row| Tile::new(column, row));
        for channel in 0..4 {
            p.reset_channel(memory, Direction::S2MM, channel);
        }
        for channel in 0..2 {
            p.reset_channel(memory, Direction::MM2S, channel);
        }
        let inputs = [0, 1].map(|ch| p.shim_dma_port(shim, Direction::MM2S, ch));
        // Up: channel 0 to the low core and its partner, 1 to the high ones.
        p.connect(shim, inputs[0], Port::North(1));
        p.connect(memory, Port::South(1), Port::North(1));
        p.connect(low, Port::South(1), Port::Dma(0));
        p.connect(low, Port::South(1), Port::North(1));
        p.connect(high, Port::South(1), Port::North(1));
        p.connect(low_partner, Port::South(1), Port::Dma(0));
        p.connect(shim, inputs[1], Port::North(2));
        p.connect(memory, Port::South(2), Port::North(2));
        p.connect(low, Port::South(2), Port::North(2));
        p.connect(high, Port::South(2), Port::Dma(0));
        p.connect(high, Port::South(2), Port::North(2));
        p.connect(low_partner, Port::South(2), Port::North(2));
        p.connect(high_partner, Port::South(2), Port::Dma(0));
        // Outputs down to the memory tile.
        p.connect(low, Port::Dma(0), Port::South(0));
        p.connect(memory, Port::North(0), Port::Dma(0));
        p.connect(high, Port::Dma(0), Port::South(1));
        p.connect(low, Port::North(1), Port::South(1));
        p.connect(memory, Port::North(1), Port::Dma(1));
        // And those of the partners, to channels 2 and 3.
        p.connect(low_partner, Port::Dma(0), Port::South(2));
        p.connect(high, Port::North(2), Port::South(2));
        p.connect(low, Port::North(2), Port::South(2));
        p.connect(memory, Port::North(2), Port::Dma(2));
        p.connect(high_partner, Port::Dma(0), Port::South(3));
        p.connect(low_partner, Port::North(3), Port::South(3));
        p.connect(high, Port::North(3), Port::South(3));
        p.connect(low, Port::North(3), Port::South(3));
        p.connect(memory, Port::North(3), Port::Dma(3));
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
        p.connect(high, Port::South(4), Port::North(4));
        p.connect(low_partner, Port::South(4), Port::Dma(1));
        p.connect(low_partner, Port::South(4), Port::North(4));
        p.connect(high_partner, Port::South(4), Port::Dma(1));
    }
    p.connect(Tile::new(1, 1), Port::Dma(0), Port::North(4));
    // Down to host memory from memory tiles 1 and 2 in turn.
    for column in transport::HALVES {
        let (shim, memory) = (Tile::new(column, 0), Tile::new(column, 1));
        p.connect(memory, Port::Dma(1), Port::South(3));
        let output = p.shim_dma_port(shim, Direction::S2MM, 0);
        p.connect(shim, Port::North(3), output);
        p.enable_tokens(shim, Direction::S2MM, 0);
    }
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

/// The architecture of the cores of an NPU, by its PCI device ID: the
/// driver gives both as AIE 1.1.
fn arch(context: &Context) -> Option<Arch> {
    match context.device_information().pci_id {
        [0x1022, 0x1502, _] => Some(Arch::Aie2),
        [0x1022, 0x17f0, _] => Some(Arch::Aie2p),
        _ => None,
    }
}

/// A block of `int8` rows from row `first` of `values`, as AIE2P takes
/// them, see `core2p::products_int8`: signed bytes, for each 8 columns two
/// matrices of 8 columns by 8 rows, a row of 8 columns at a time.
fn int8_tiles(values: &[u8], first: usize, columns: usize, block: &mut [u8]) {
    for (i, value) in block.iter_mut().enumerate() {
        let row = 8 * (i / 64 % 2) + i % 8;
        let column = 8 * (i / 128) + i % 64 / 8;
        *value = values[(first + row) * columns + column];
    }
}

/// Where value `i` of the weights of a block of rows goes in a tile, in
/// the order the cores take them: its row and column. Tiles take 8 columns
/// by 4 rows on AIE2, a column at a time, and 2 columns by 16 rows on
/// AIE2P, a row at a time, 4 tiles for each 8 columns either way.
fn tile_position(arch: Arch, i: usize) -> (usize, usize) {
    let (group, tile, lane) = (i / 128, i / 32 % 4, i % 32);
    match arch {
        Arch::Aie2 => (4 * tile + lane % 4, 8 * group + lane / 4),
        Arch::Aie2p => (lane / 2, 8 * group + 2 * tile + lane % 2),
    }
}

/// The NPU that sessions run on.
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    let context = Context::init(ContextDesc::default())?;
    let capabilities = context.capabilities();
    let array = &capabilities.array;
    if !supports(array) || arch(&context).is_none() {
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
    /// Parameters the device keeps elsewhere, which need no space in the
    /// pool: none.
    pub(crate) fn unstored(_graph: &Graph, _desc: &crate::SessionDesc) -> Vec<NodeId> {
        Vec::new()
    }

    /// Sets up the NPU for a graph whose values are at `offsets` in a pool
    /// of `pool_size` bytes, or `None` if there is no NPU.
    pub(crate) fn new(
        graph: &Graph,
        offsets: &[usize],
        pool_size: usize,
        desc: &crate::SessionDesc,
    ) -> Option<(Self, Vec<Step>)> {
        let context = match Context::init(ContextDesc::default()) {
            Ok(context) => context,
            Err(e) => {
                log::info!("No NPU: {e:?}");
                return None;
            }
        };
        let array = &context.capabilities().array;
        let Some(arch) = arch(&context).filter(|_| supports(array)) else {
            log::info!("No NPU this code is for: {array:?}");
            return None;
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

        let core = core::program(desc, arch);
        // Plan: NPU segments and CPU nodes in turn. Lowering at position 0
        // tells which nodes depend on it.
        let mut lowerer = Lowerer::new(graph, pool_size, &core.routines, arch);
        if desc.bf16_activations {
            let host = |id| matches!(lowerer.lower(graph, offsets, id, &|_| 0), Lowered::Cpu);
            let host: Vec<bool> = (0..graph.nodes().len() as NodeId).map(host).collect();
            lowerer.place_halves(graph, &|id| host[id as usize]);
        }
        let mut plan = Vec::new();
        let mut segments: Vec<Vec<(NodeId, bool, Vec<Operation>)>> = Vec::new();
        let mut rounded: Vec<Vec<(usize, usize, usize)>> = Vec::new();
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
                        rounded.push(Vec::new());
                    }
                    segments.last_mut().unwrap().push((id, dynamic.get(), ops));
                    if let Some((x, half)) = lowerer.rounded(graph, id) {
                        let values = graph.node(x).ty.num_elements();
                        let copy = (offsets[x as usize], half, values);
                        let rounded = rounded.last_mut().unwrap();
                        if !rounded.contains(&copy) {
                            rounded.push(copy);
                        }
                    }
                }
                Lowered::Cpu if graph.node(id).op.computes() => plan.push(Step::Cpu(id)),
                Lowered::Cpu | Lowered::Absorbed => {}
            }
        }
        // Vectors are read in whole chunks, past their end, then receipts,
        // then counts of time.
        let receipt = lowerer.pool_size + core::CHUNK_BYTES;
        let timing = desc.timing.then(|| Timing {
            offset: receipt + 64,
            last: vec![0; CORES * core::timing::WORDS],
            cycles: vec![0; CORES * core::timing::WORDS],
        });
        let counts = timing.as_ref().map(|t| (t.offset, t.last.len() * 4));
        for segment in segments.iter_mut() {
            let times = counts.map(|(offset, _)| lower::times(offset));
            segment.extend(times.map(|operation| (0, false, vec![operation])));
        }
        // Values the host writes for a run, and those it reads: inputs, and
        // what goes in and out of CPU steps. Sessions make other values the
        // host writes visible as it sets them, and outputs as it reads them.
        let range = |id: NodeId| (offsets[id as usize], graph.node(id).ty.size());
        let cpu_steps = (plan.iter()).filter_map(|step| match *step {
            Step::Cpu(id) => Some(id),
            Step::Npu(_) => None,
        });
        let inputs = (0..graph.nodes().len() as NodeId)
            .filter(|&id| matches!(graph.node(id).op, Op::Input { .. }));
        let host_written: Vec<Range> = inputs.chain(cpu_steps.clone()).map(range).collect();
        let run_read: Vec<Range> = cpu_steps
            .flat_map(|id| graph.node(id).inputs.clone())
            .map(range)
            .chain(counts)
            .collect();
        let outputs = graph.outputs().iter().map(|&id| range(id));
        let host_read: Vec<Range> = run_read.iter().copied().chain(outputs).collect();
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
        let end = counts.map_or(receipt + 64, |(offset, size)| offset + size);
        let pool = buffer("pool", end, Memory::Shared);
        let weights = buffer("weights", weights_size, Memory::Shared);
        let host = Host {
            buffers: [pool, weights],
            receipt,
        };

        let upload = |program: &Program| {
            let words = program.transaction(PARTITION);
            let instructions = context.upload("instructions", Memory::Device, &words);
            (instructions.unwrap(), words.len() as u32)
        };
        let segments = (segments.iter().zip(rounded))
            .map(|(nodes, rounded)| {
                let mut p = Program::default();
                let (mut touched, mut written, mut dynamic) = (Vec::new(), Vec::new(), Vec::new());
                let mut cursor = Cursor::default();
                for &(id, depends, ref operations) in nodes {
                    let (start, first) = (p.commands.len(), cursor);
                    let planned: Vec<Planned> = planned.by_ref().take(operations.len()).collect();
                    transport::encode_all(&mut p, operations, &planned, &mut cursor, host);
                    for (operation, planned) in operations.iter().zip(&planned) {
                        let loads = planned.loads.iter().map(|(load, _)| load);
                        for task in loads.chain([operation]).flat_map(|o| &o.tasks) {
                            let inputs = task.inputs.iter().filter(|i| i.arg == ARG_POOL);
                            touched.extend(inputs.map(|i| i.span()));
                        }
                        for task in &operation.tasks {
                            let outputs = task.outputs.iter();
                            written.extend(outputs.map(|&part| task.span(part)));
                        }
                    }
                    if depends {
                        dynamic.push(Dynamic {
                            node: id,
                            words: p.word(start)..p.word(p.commands.len()),
                            cursor: first,
                            planned,
                        });
                    }
                }
                cursor.finish(&mut p);
                let (instructions, words) = upload(&p);
                Segment {
                    instructions,
                    words,
                    flushed: overlapping(&host_written, &touched),
                    invalidated: overlapping(&run_read, &written),
                    dynamic,
                    rounded,
                    ahead: None,
                }
            })
            .collect();

        let (instructions, words) = upload(&setup(&core, arch));
        let mut backend = Self {
            context,
            arch,
            hw,
            encoder,
            image,
            pool,
            weights,
            receipt,
            lowerer,
            segments,
            timing,
            running: None,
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

    /// A DMA-BUF of the pool, for other devices to import.
    pub(crate) fn export(&self) -> std::os::fd::OwnedFd {
        self.context.export_buffer(self.pool).unwrap()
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

    /// Makes what the NPU wrote to bytes of the pool visible to the host.
    pub(crate) fn invalidate(&self, offset: usize, size: usize) {
        let piece = self.pool.at(offset as u64);
        (self.context)
            .sync_buffer(piece, size as u64, SyncDirection::FromDevice)
            .unwrap();
    }

    /// Why the NPU does not take a node.
    pub(crate) fn refusal(&self, graph: &Graph, id: NodeId) -> String {
        self.lowerer.refusal(graph, id)
    }

    /// Updates the NPU's copies of a parameter: blocks of 16 rows, in tiles,
    /// see [`tile_position`]. `int8` ones go as nibbles on AIE2, see
    /// `core::products`, and as bytes on AIE2P, see `core2p::products_int8`,
    /// with their scales.
    pub(crate) fn set_parameter(&self, graph: &Graph, id: NodeId, data: &[u8]) {
        let Some(placements) = self.lowerer.placements.get(&id) else {
            return;
        };
        let ty = &graph.node(id).ty;
        let (rows, columns) = (ty.shape[0], ty.shape[1]);
        let block = core::BLOCK * columns;
        let target = |offset: usize, bytes: usize| {
            assert!(
                offset + bytes <= self.weights.size() as usize,
                "Past the weights"
            );
            unsafe { std::slice::from_raw_parts_mut(self.weights.data().add(offset), bytes) }
        };
        let sync = |offset: usize, bytes: usize| {
            let piece = self.weights.at(offset as u64);
            (self.context)
                .sync_buffer(piece, bytes as u64, SyncDirection::ToDevice)
                .unwrap();
        };
        for placement in placements {
            let first = placement.block * core::BLOCK;
            if let Some(stride) = placement.stride {
                // Tiles as below, a chunk a step, and the scales of `int8`
                // rows in every step: on AIE2, `int8` ones in `bf16`.
                if (self.arch, ty.dtype) == (Arch::Aie2p, DType::Q8) {
                    let mut bytes = vec![0; block];
                    int8_tiles(&data[rows * 4..], first, columns, &mut bytes);
                    let scales = &data[first * 4..][..core::BLOCK * 4];
                    for (step, chunk) in bytes.chunks(core::CHUNK_BYTES).enumerate() {
                        let at = placement.offset + step * stride;
                        target(at, chunk.len()).copy_from_slice(chunk);
                        sync(at, chunk.len());
                        let at = placement.scales + step * stride;
                        target(at, scales.len()).copy_from_slice(scales);
                        sync(at, scales.len());
                    }
                    continue;
                }
                let source = |row: usize, column: usize| match ty.dtype {
                    DType::BF16 => {
                        let at = 2 * ((first + row) * columns + column);
                        [data[at], data[at + 1]]
                    }
                    _ => {
                        let at = rows * 4 + (first + row) * columns + column;
                        Bf16::from_f32(data[at] as i8 as f32).0.to_le_bytes()
                    }
                };
                let tiles: Vec<[u8; 2]> = (0..block)
                    .map(|i| {
                        let (row, column) = tile_position(self.arch, i);
                        source(row, column)
                    })
                    .collect();
                let chunks = tiles.as_flattened().chunks(core::CHUNK_BYTES);
                let scales = &data[first * 4..][..core::BLOCK * 4];
                for (step, chunk) in chunks.enumerate() {
                    let at = placement.offset + step * stride;
                    target(at, chunk.len()).copy_from_slice(chunk);
                    sync(at, chunk.len());
                    if ty.dtype == DType::Q8 {
                        let at = placement.scales + step * stride;
                        target(at, scales.len()).copy_from_slice(scales);
                        sync(at, scales.len());
                    }
                }
                continue;
            }
            match ty.dtype {
                DType::BF16 => {
                    let source = |row: usize, column: usize| {
                        let at = 2 * ((first + row) * columns + column);
                        [data[at], data[at + 1]]
                    };
                    let weights = target(placement.offset, block * 2);
                    for (i, value) in weights.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let (row, column) = tile_position(self.arch, i);
                        *value = source(row, column);
                    }
                    sync(placement.offset, block * 2);
                }
                DType::Q8 if self.arch == Arch::Aie2p => {
                    let (scales, values) = data.split_at(rows * 4);
                    int8_tiles(values, first, columns, target(placement.offset, block));
                    sync(placement.offset, block);
                    let scales = &scales[first * 4..][..core::BLOCK * 4];
                    target(placement.scales, scales.len()).copy_from_slice(scales);
                    sync(placement.scales, scales.len());
                }
                DType::Q8 => {
                    let (scales, values) = data.split_at(rows * 4);
                    let stored = |row: usize, column: usize| {
                        (values[(first + row) * columns + column] as i8 as i32 + 128) as u8
                    };
                    let weights = target(placement.offset, block);
                    // Tiles as for `bf16`, of nibbles: the low ones, then the
                    // high ones.
                    for (t, bytes) in weights.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        bytes.fill(0);
                        for k in 0..64 {
                            let (high, lane) = (k / 32, k % 32);
                            let (row, column) = tile_position(self.arch, 32 * t + lane);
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
        let sync_point = self.start(instructions, words);
        self.wait(&sync_point);
    }

    fn start(&mut self, instructions: Buffer, words: u32) -> SyncPoint {
        self.encoder.start();
        let arguments = [self.pool, self.weights];
        (self.encoder).transaction(instructions, words, &arguments);
        self.context.submit(&mut self.encoder).unwrap()
    }

    fn wait(&self, sync_point: &SyncPoint) {
        // Spin rather than sleep: a core that sleeps through the NPU's work
        // wakes at a low clock for the host's work after it.
        let start = std::time::Instant::now();
        while !self.context.wait_for(sync_point, 0).unwrap() {
            assert!(start.elapsed() < TIMEOUT, "NPU timed out");
        }
    }

    /// The words of the dynamic nodes of a segment, at the positions `pos`
    /// gives.
    fn lower_dynamic(
        &self,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
        pos: &dyn Fn(NodeId) -> usize,
    ) -> Ahead {
        let positions = RefCell::new(Vec::new());
        let read = |id: NodeId| {
            let value = pos(id);
            positions.borrow_mut().push((id, value));
            value
        };
        let host = Host {
            buffers: [self.pool, self.weights],
            receipt: self.receipt,
        };
        let words = (self.segments[index].dynamic.iter())
            .map(|dynamic| {
                let Lowered::Npu(operations) =
                    self.lowerer.lower(graph, offsets, dynamic.node, &read)
                else {
                    unreachable!()
                };
                let mut p = Program::default();
                let mut cursor = dynamic.cursor;
                transport::encode_all(&mut p, &operations, &dynamic.planned, &mut cursor, host);
                p.words()
            })
            .collect();
        Ahead {
            positions: positions.into_inner(),
            words,
        }
    }

    /// Starts a segment of the plan, at the positions the pool holds, for
    /// the host to work on what it does not touch until
    /// [`Self::finish_segment`].
    pub(crate) fn start_segment(&mut self, index: usize, graph: &Graph, offsets: &[usize]) {
        assert!(self.running.is_none(), "A segment is running");
        let pool = self.pool.data();
        let pos = |id: NodeId| unsafe { *(pool.add(offsets[id as usize]) as *const u32) } as usize;
        for table in &self.lowerer.tables {
            let half = table.dim / 2;
            let data = unsafe {
                std::slice::from_raw_parts_mut(pool.add(table.offset) as *mut f32, table.dim)
            };
            for i in 0..half {
                let frequency = crate::cpu::frequency(i, table.theta, table.dim);
                let rotation = crate::cpu::rotation(pos(table.pos) as f32, frequency);
                (data[i], data[half + i]) = rotation;
            }
            self.flush(table.offset, table.dim * 4);
        }
        // Lowered as the last run went, if at these positions.
        let ahead = (self.segments[index].ahead.take())
            .filter(|a| a.positions.iter().all(|&(id, value)| pos(id) == value));
        let lowered = ahead.unwrap_or_else(|| self.lower_dynamic(index, graph, offsets, &pos));
        let segment = &self.segments[index];
        for (dynamic, new) in segment.dynamic.iter().zip(&lowered.words) {
            let words = &dynamic.words;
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
        for &(from, to, values) in &segment.rounded {
            let (from, to) = unsafe { (pool.add(from) as *const f32, pool.add(to) as *mut Bf16) };
            let (from, to) = unsafe {
                (
                    std::slice::from_raw_parts(from, values),
                    std::slice::from_raw_parts_mut(to, values),
                )
            };
            for (to, &from) in to.iter_mut().zip(from) {
                *to = Bf16::from_f32(from);
            }
            sync(&(to.as_ptr() as usize - pool as usize, values * 2));
        }
        let (instructions, words) = (segment.instructions, segment.words);
        let sync_point = self.start(instructions, words);
        // The next run is likely at the next positions.
        let most = self.lowerer.positions;
        if lowered.positions.iter().all(|&(_, value)| value + 1 < most) {
            let next = self.lower_dynamic(index, graph, offsets, &|id| pos(id) + 1);
            self.segments[index].ahead = Some(next);
        }
        self.running = Some((index, sync_point));
    }

    /// Whether no segment is running, or the one running is done.
    pub(crate) fn segment_done(&self) -> bool {
        (self.running.as_ref())
            .is_none_or(|(_, sync_point)| self.context.wait_for(sync_point, 0).unwrap())
    }

    /// Waits for the segment running, and makes what it wrote visible.
    pub(crate) fn finish_segment(&mut self) {
        let (index, sync_point) = self.running.take().expect("No segment running");
        self.wait(&sync_point);
        let pool = self.pool.data();
        let segment = &self.segments[index];
        let sync = |&(offset, size): &Range| {
            let piece = self.pool.at(offset as u64);
            (self.context)
                .sync_buffer(piece, size as u64, SyncDirection::FromDevice)
                .unwrap();
        };
        segment.invalidated.iter().for_each(sync);
        if let Some(ref mut timing) = self.timing {
            let counts = unsafe { pool.add(timing.offset) } as *const u32;
            let counts = unsafe { std::slice::from_raw_parts(counts, timing.last.len()) };
            for ((last, cycles), &count) in
                timing.last.iter_mut().zip(&mut timing.cycles).zip(counts)
            {
                *cycles += count.wrapping_sub(*last) as u64;
                *last = count;
            }
        }
    }

    /// Cycles the cores counted since the session started, if it asked: in
    /// each phase, then waiting in each, by core.
    pub(crate) fn timing(&self) -> Vec<(String, Vec<u64>)> {
        let Some(ref timing) = self.timing else {
            return Vec::new();
        };
        let phases = core::timing::PHASES.iter().map(|phase| phase.to_string());
        let waits = core::timing::PHASES
            .iter()
            .map(|phase| format!("{phase} wait"));
        let by_core = |index| {
            let words = timing.cycles.chunks(core::timing::WORDS);
            words.map(|counts: &[u64]| counts[index]).collect()
        };
        phases
            .chain(waits)
            .enumerate()
            .map(|(i, name)| (name, by_core(i)))
            .collect()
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
