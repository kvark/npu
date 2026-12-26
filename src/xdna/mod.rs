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
    collections::HashSet,
    ops::Range as Words,
    sync::{
        Condvar, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use crate::{
    Bf16, DType, Device, NotSupportedError,
    aie2::{Arch, BufferDescriptor, Direction, Lock, Partition, Port, Program, Tile},
    amdxdna::{
        ArrayInfo, Buffer, BufferDesc, CommandEncoder, CommandEncoderDesc, ComputeUnitDesc,
        Context, ContextDesc, HwContext, HwContextDesc, Memory, SyncDirection, SyncPoint,
    },
    ir::{Graph, NodeId, Op},
    session::{Fallback, Step},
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
    /// Values that the host rounds to `bf16` before, for GEMMs.
    rounded: Vec<lower::Rounded>,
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

/// Sessions of this process, each told apart by its number, and the one
/// whose state the array holds, unless a [`Turn`] has it. A context made
/// takes the array too, from whoever held it.
static SESSIONS: AtomicUsize = AtomicUsize::new(0);
static LAST: Mutex<Option<usize>> = Mutex::new(Some(usize::MAX));
static LEFT: Condvar = Condvar::new();

/// The array, taken from other sessions until this goes: who runs a segment
/// keeps it until the segment is done. A lock's guard would stay on its
/// thread, and sessions move.
struct Turn {
    /// The session whose state the array holds, if any is known to.
    last: usize,
}

impl Turn {
    fn take() -> Self {
        let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match last.take() {
                Some(last) => return Self { last },
                None => last = LEFT.wait(last).unwrap_or_else(PoisonError::into_inner),
            }
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        // Work that failed leaves a state unknown.
        let last = match std::thread::panicking() {
            true => usize::MAX,
            false => self.last,
        };
        *LAST.lock().unwrap_or_else(PoisonError::into_inner) = Some(last);
        LEFT.notify_one();
    }
}

/// Per-entry NPU state inside a multi-graph [`Backend`].
struct EntryBackend {
    /// Setup ID tracked in [`LAST`], and index into [`Backend::setups`].
    setup_index: usize,
    setup_id: usize,
    lowerer: Lowerer,
    segments: Vec<Segment>,
}

pub(crate) struct Backend {
    context: Context,
    arch: Arch,
    hw: HwContext,
    /// Setup transaction buffers (`(buffer, words)`), shared across entries
    /// whose combined kernels fit in core program memory.
    setups: Vec<(Buffer, u32)>,
    encoder: CommandEncoder,
    image: Buffer,
    pool: Buffer,
    weights: Buffer,
    /// Bytes of the weights the host wrote since the NPU last ran, from the
    /// first to the end of the last, which it then sees at once.
    changed: Cell<(usize, usize)>,
    /// Where receipts go in the pool.
    receipt: usize,
    /// Per-graph lowering and segments, or `None` when the CPU runs the whole
    /// entry while another entry uses the NPU.
    entries: Vec<Option<EntryBackend>>,
    timing: Option<Timing>,
    /// The `(entry, segment)` running, when it is done, and the array until then.
    running: Option<(usize, usize, SyncPoint, Turn)>,
}

/// Cycles the cores counted, see [`core::timing`].
struct Timing {
    /// Where the cores' counts land in the pool after each segment.
    offset: usize,
    /// The counts last read, and the cycles since the session started.
    last: Vec<u32>,
    cycles: Vec<u64>,
}

/// The bytes of `values` that `ranges` overlap, in order and merged. A
/// segment flushes no more of what the host wrote than it reads or writes:
/// it may read a little of a large value, such as a cache of keys past an
/// input that it reads in whole chunks, and flushing all of the value took
/// most of the host's time for each segment.
fn overlaps(values: &[Range], ranges: &[Range]) -> Vec<Range> {
    let mut found: Vec<Range> = (values.iter())
        .flat_map(|v| {
            ranges.iter().filter_map(|r| {
                let (start, end) = (v.0.max(r.0), (v.0 + v.1).min(r.0 + r.1));
                (start < end).then(|| (start, end - start))
            })
        })
        .collect();
    found.sort();
    let mut merged: Vec<Range> = Vec::with_capacity(found.len());
    for (start, size) in found {
        match merged.last_mut() {
            Some(last) if start <= last.0 + last.1 => last.1 = last.1.max(start + size - last.0),
            _ => merged.push((start, size)),
        }
    }
    merged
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
    arch_of(context.device_information().pci_id)
}

/// The architecture of an NPU by its PCI IDs.
fn arch_of(pci_id: [u16; 3]) -> Option<Arch> {
    match pci_id {
        [0x1022, 0x1502, _] => Some(Arch::Aie2),
        [0x1022, 0x17f0, _] => Some(Arch::Aie2p),
        _ => None,
    }
}

/// A block of `int8` rows from row `first` of `values`, as AIE2P takes
/// them, see `core2p::products_int8`: signed bytes, for each 8 columns two
/// matrices of 8 columns by 8 rows, a row of 8 columns at a time.
fn int8_tiles(values: &[u8], first: usize, columns: usize, block: &mut [u8]) {
    // Value `i`: row `8 (i / 64 % 2) + i % 8` and column
    // `8 (i / 128) + i % 64 / 8`.
    let rows = &values[first * columns..][..core::BLOCK * columns];
    let mut bytes = block.iter_mut();
    for group in (0..columns).step_by(8) {
        for half in rows.chunks_exact(8 * columns) {
            for column in group..group + 8 {
                for row in half.chunks_exact(columns) {
                    *bytes.next().unwrap() = row[column];
                }
            }
        }
    }
}

/// The entries of each block of columns of a block of 4-bit rows in turn,
/// then its chunks of integers, from the stream of [`q4_block`].
fn q4_split(block: &[u8], columns: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut entries, mut integers) = (Vec::new(), Vec::new());
    let mut chunks = block.chunks(core::CHUNK_BYTES);
    let blocks = columns / crate::Q4_BLOCK;
    for span in (0..blocks).step_by(core::Q4_ENTRIES) {
        let count = core::Q4_ENTRIES.min(blocks - span);
        entries.extend_from_slice(&chunks.next().unwrap()[..count * core::Q4_ENTRY]);
        for _ in 0..count / 4 {
            integers.extend_from_slice(chunks.next().unwrap());
        }
    }
    (entries, integers)
}

/// A block of 4-bit rows from row `first` of `rows`, as AIE2P takes them,
/// see `core2p::products_q4`: for each [`core::Q4_ENTRIES`] blocks of
/// columns, a chunk of their [entries](core::Q4_ENTRY), then their integers
/// in chunks of [`core::Q4_CHUNK`] columns, of 4 blocks of 4 groups of 8
/// columns, each as two matrices of 8 columns by 8 rows, a row of 8 columns
/// at a time, two integers to a byte, the low nibble first.
fn q4_block(data: &[u8], rows: usize, columns: usize, first: usize, block: &mut [u8]) {
    let blocks = columns / crate::Q4_BLOCK;
    let (scales, rest) = data.split_at(rows * blocks * 2);
    let (zeros, integers) = rest.split_at(rows * blocks);
    let nibble = |row: usize, column: usize| {
        integers[(row * columns + column) / 2] >> (4 * (column % 2)) & 15
    };
    block.fill(0);
    let mut chunks = block.as_chunks_mut::<{ core::CHUNK_BYTES }>().0.iter_mut();
    for span in (0..blocks).step_by(core::Q4_ENTRIES) {
        let count = core::Q4_ENTRIES.min(blocks - span);
        let entries = chunks.next().unwrap();
        let entries = entries.as_chunks_mut::<{ core::Q4_ENTRY }>().0;
        for (j, entry) in entries.iter_mut().take(count).enumerate() {
            for r in 0..core::BLOCK {
                let at = (first + r) * blocks + span + j;
                entry[2 * r..2 * r + 2].copy_from_slice(&scales[2 * at..2 * at + 2]);
                entry[32 + r] = (zeros[at] as i8).wrapping_neg() as u8;
            }
        }
        for c in 0..count / 4 {
            let chunk = chunks.next().unwrap();
            // Value `v`: of block `v / 512` of the chunk, group
            // `v / 128 % 4`, row `8 (v / 64 % 2) + v % 8`, and column
            // `v % 64 / 8` of the group: pairs of rows in bytes.
            let mut bytes = chunk.iter_mut();
            for b in 0..4 {
                let start = (span + 4 * c + b) * crate::Q4_BLOCK;
                for g in 0..4 {
                    for half in 0..2 {
                        let rows = first + 8 * half;
                        for column in start + 8 * g..start + 8 * g + 8 {
                            for pair in 0..4 {
                                let row = rows + 2 * pair;
                                let low = nibble(row, column);
                                let high = nibble(row + 1, column);
                                *bytes.next().unwrap() = low | high << 4;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A block of rows of the weights, `columns` long, in the order the cores
/// take them: tiles of 8 columns by 4 rows on AIE2, a column at a time, and
/// of 2 columns by 16 rows on AIE2P, a row at a time, 4 tiles for each 8
/// columns either way.
fn tiles<T: Copy>(arch: Arch, block: &[T], columns: usize) -> Vec<T> {
    let mut tiled = Vec::with_capacity(block.len());
    for group in (0..columns).step_by(8) {
        for tile in 0..4 {
            let value = |row: usize, column: usize| block[row * columns + column];
            match arch {
                Arch::Aie2 => (group..group + 8)
                    .for_each(|c| tiled.extend((4 * tile..4 * tile + 4).map(|r| value(r, c)))),
                Arch::Aie2p => (0..core::BLOCK).for_each(|r| {
                    let first = group + 2 * tile;
                    tiled.extend((first..first + 2).map(|c| value(r, c)))
                }),
            }
        }
    }
    tiled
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
        let label = match clock.name.to_ascii_lowercase().ends_with("clock") {
            true => clock.name.clone(),
            false => format!("{} clock", clock.name),
        };
        details.push((label, format!("{} MHz", clock.frequency_mhz)));
    }
    Ok(Device {
        name: info.device_name.clone(),
        driver: format!("{} {}", info.driver_name, info.driver_info),
        details,
    })
}

/// The lowering of a graph whose values take `pool_size` bytes, allocating
/// weights from `weights`, with the nodes of `host` on the CPU.
fn lowering(
    graph: &Graph,
    pool_size: usize,
    weights: &mut lower::WeightPool,
    routines: &[u32],
    arch: Arch,
    host: HashSet<NodeId>,
) -> Lowerer {
    let lower = |weights: &mut lower::WeightPool, refused| {
        let host = host.clone();
        let mut lowerer = Lowerer::new(graph, pool_size, weights, routines, arch, host, refused);
        lowerer.take_full_attention(graph);
        let offsets = vec![0; graph.nodes().len()];
        let host = |id| matches!(lowerer.lower(graph, &offsets, id, &|_| 0), Lowered::Cpu);
        let host: Vec<bool> = (0..graph.nodes().len() as NodeId).map(host).collect();
        lowerer.place_halves(graph, &|id| host[id as usize]);
        lowerer
    };
    // Products whose `x` the NPU makes take no padded copy of it: the CPU
    // runs them, and so may make more of the copies, never fewer. So for
    // windows of images that the NPU makes, but not a GEMM.
    let pads = graph.nodes().iter().any(|node| {
        let columns = |id: NodeId| *graph.node(id).ty.shape.last().unwrap();
        let windows = matches!(node.op, Op::Im2col { .. });
        windows
            || matches!(node.op, Op::MatMul { .. })
                && lower::padded(columns(node.inputs[1])) != columns(node.inputs[1])
    });
    let refused = match pads {
        true => lower(&mut lower::WeightPool::default(), Default::default()).unpadded(graph),
        false => Default::default(),
    };
    lower(weights, refused)
}

/// Whether a value's crossing status counts toward host<->NPU sync bytes.
fn synced_value(graph: &Graph, id: NodeId) -> bool {
    !matches!(
        graph.node(id).op,
        Op::Parameter { .. } | Op::Constant { .. } | Op::State { .. }
    )
}

/// About how long a run takes as `lowerer` places its nodes, with the CPU's
/// seconds by `weight`: segments of the NPU and steps of the CPU in turn,
/// and the values that go between them.
#[cfg_attr(not(test), allow(dead_code))]
fn estimate(graph: &Graph, lowerer: &Lowerer, weight: f64, cost: &lower::Cost) -> f64 {
    let count = graph.nodes().len();
    let offsets = vec![0; count];
    let (mut on_npu, mut seconds, mut open) = (vec![false; count], 0.0, false);
    for id in 0..count as NodeId {
        match lowerer.lower(graph, &offsets, id, &|_| 0) {
            Lowered::Npu(operations) => {
                if !open {
                    seconds += cost.segment;
                    open = true;
                }
                let macs = lowerer.macs(graph, id) / operations.len() as f64;
                seconds += operations
                    .iter()
                    .map(|o| o.seconds(macs, cost))
                    .sum::<f64>();
                on_npu[id as usize] = true;
            }
            Lowered::Absorbed => on_npu[id as usize] = true,
            Lowered::Cpu if graph.node(id).op.computes() => {
                seconds += weight * crate::cpu::seconds(graph, id);
                open = false;
            }
            Lowered::Cpu => {}
        }
    }
    let mut crossing = vec![false; count];
    let takers = (0..count as NodeId).filter(|&id| graph.node(id).op.computes());
    for id in takers {
        for &input in &graph.node(id).inputs {
            let value = lower::source(graph, input);
            if synced_value(graph, value) && on_npu[value as usize] != on_npu[id as usize] {
                crossing[value as usize] = true;
            }
        }
    }
    for &output in graph.outputs() {
        let value = lower::source(graph, output);
        let state = matches!(graph.node(value).op, Op::Write);
        crossing[value as usize] |= on_npu[value as usize] && !state;
    }
    let bytes: usize = (0..count)
        .filter(|&id| crossing[id])
        .map(|id| graph.node(id as NodeId).ty.size())
        .sum();
    seconds + bytes as f64 / cost.sync
}

/// The nodes that run on the CPU though the NPU takes them, by the
/// estimates of both, plus the initial lowering (reused when `host` is empty),
/// or `None` for the CPU to take all. Segments go to the CPU one at a time,
/// in order, each if the estimate of the run drops.
fn place(
    graph: &Graph,
    arch: Arch,
    cost: &lower::Cost,
    desc: &crate::SessionDesc,
) -> Option<(HashSet<NodeId>, Lowerer)> {
    let weight = desc.cpu_weight as f64;
    let first = lowering(
        graph,
        0,
        &mut lower::WeightPool::default(),
        &[0; core::ROUTINES],
        arch,
        HashSet::new(),
    );
    if weight.is_infinite() {
        return Some((HashSet::new(), first));
    }
    let count = graph.nodes().len();
    let offsets = vec![0; count];
    struct SegCost {
        nodes: Vec<NodeId>,
        npu_seconds: f64,
        cpu_seconds: f64,
    }
    let mut on_npu = vec![false; count];
    let mut segments: Vec<SegCost> = Vec::new();
    let mut cur_nodes: Vec<NodeId> = Vec::new();
    let mut cur_npu = 0.0;
    let mut cur_cpu = 0.0;
    let mut open = false;
    let mut base_seconds = 0.0;
    for id in 0..count as NodeId {
        match first.lower(graph, &offsets, id, &|_| 0) {
            Lowered::Npu(operations) => {
                if !open {
                    cur_npu += cost.segment;
                    open = true;
                }
                let macs = first.macs(graph, id) / operations.len() as f64;
                cur_npu += operations
                    .iter()
                    .map(|o| o.seconds(macs, cost))
                    .sum::<f64>();
                cur_cpu += weight * crate::cpu::seconds(graph, id);
                on_npu[id as usize] = true;
                cur_nodes.push(id);
            }
            Lowered::Absorbed => {
                cur_cpu += weight * crate::cpu::seconds(graph, id);
                on_npu[id as usize] = true;
                cur_nodes.push(id);
            }
            Lowered::Cpu if graph.node(id).op.computes() => {
                base_seconds += weight * crate::cpu::seconds(graph, id);
                if open {
                    segments.push(SegCost {
                        nodes: std::mem::take(&mut cur_nodes),
                        npu_seconds: std::mem::take(&mut cur_npu),
                        cpu_seconds: std::mem::take(&mut cur_cpu),
                    });
                    open = false;
                } else {
                    cur_nodes.clear();
                    cur_cpu = 0.0;
                }
            }
            Lowered::Cpu => {}
        }
    }
    if open {
        segments.push(SegCost {
            nodes: cur_nodes,
            npu_seconds: cur_npu,
            cpu_seconds: cur_cpu,
        });
    }

    // Precompute consumers and output-read flags so each segment move
    // evaluates its sync-byte delta in O(|segment|) without re-lowering.
    let mut consumers: Vec<Vec<NodeId>> = vec![Vec::new(); count];
    for id in (0..count as NodeId).filter(|&id| graph.node(id).op.computes()) {
        for &input in &graph.node(id).inputs {
            let value = lower::source(graph, input);
            if synced_value(graph, value) {
                consumers[value as usize].push(id);
            }
        }
    }
    let mut read_output = vec![false; count];
    for &output in graph.outputs() {
        let value = lower::source(graph, output);
        if !matches!(graph.node(value).op, Op::Write) {
            read_output[value as usize] = true;
        }
    }
    let is_crossing = |v: NodeId, on_npu: &[bool]| -> bool {
        let side = on_npu[v as usize];
        (read_output[v as usize] && side)
            || consumers[v as usize]
                .iter()
                .any(|&u| on_npu[u as usize] != side)
    };
    let initial_sync: usize = (0..count as NodeId)
        .filter(|&v| is_crossing(v, &on_npu))
        .map(|v| graph.node(v).ty.size())
        .sum();
    let npu_total: f64 = segments.iter().map(|s| s.npu_seconds).sum();
    let mut best = base_seconds + npu_total + initial_sync as f64 / cost.sync;
    let computing = (0..count as NodeId).filter(|&id| graph.node(id).op.computes());
    let cpu = weight
        * computing
            .map(|id| crate::cpu::seconds(graph, id))
            .sum::<f64>();
    log::info!(
        "Estimates: {:.2} ms with the NPU, {:.2} on the CPU",
        best * 1e3,
        cpu * 1e3
    );
    if cpu <= best {
        return None;
    }

    let mut host = HashSet::new();
    let mut touched = Vec::new();
    let seg_count = segments.len();
    let mut moved = 0usize;
    for seg in segments {
        touched.clear();
        for &id in &seg.nodes {
            touched.push(id);
            for &input in &graph.node(id).inputs {
                let value = lower::source(graph, input);
                if synced_value(graph, value) {
                    touched.push(value);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        let before: usize = touched
            .iter()
            .copied()
            .filter(|&v| is_crossing(v, &on_npu))
            .map(|v| graph.node(v).ty.size())
            .sum();
        for &id in &seg.nodes {
            on_npu[id as usize] = false;
        }
        let after: usize = touched
            .iter()
            .copied()
            .filter(|&v| is_crossing(v, &on_npu))
            .map(|v| graph.node(v).ty.size())
            .sum();
        let candidate =
            best - seg.npu_seconds + seg.cpu_seconds + (after as f64 - before as f64) / cost.sync;
        if candidate < best {
            best = candidate;
            host.extend(seg.nodes);
            moved += 1;
        } else {
            for &id in &seg.nodes {
                on_npu[id as usize] = true;
            }
        }
    }
    if moved < seg_count {
        Some((host, first))
    } else {
        None
    }
}

/// What [`Backend::prepare`] finds that [`Backend::new`] takes: for each
/// graph, the nodes that the CPU keeps, or `None` if it takes them all; or
/// why the CPU takes all of every graph.
pub(crate) type Prepared = Result<Vec<Option<HashSet<NodeId>>>, Fallback>;

impl Backend {
    /// Places the nodes of each graph, and finds the parameters the device
    /// keeps elsewhere, which need no space in the pool: matrices that only
    /// the NPU reads, from its copies in the weights.
    pub(crate) fn prepare(
        graphs: &[Graph],
        desc: &crate::SessionDesc,
    ) -> (Vec<Vec<NodeId>>, Prepared) {
        let none = |fallback| (vec![Vec::new(); graphs.len()], Err(fallback));
        // The NPU that a context takes, unopened: if it goes unused after
        // all, so does this.
        let ids = crate::amdxdna::pci_ids(&ContextDesc::default());
        let Some(arch) = ids.into_iter().find_map(arch_of) else {
            return none(Fallback::NoNpu("no AMD NPU this code is for".into()));
        };
        let cost = lower::Cost::for_device(arch, None);
        let placed: Vec<Option<(HashSet<NodeId>, Lowerer)>> =
            graphs.iter().map(|g| place(g, arch, &cost, desc)).collect();
        if placed.iter().all(Option::is_none) {
            return none(Fallback::Estimated);
        }
        let mut unstored = Vec::with_capacity(graphs.len());
        let mut hosts = Vec::with_capacity(graphs.len());
        for (graph, entry) in graphs.iter().zip(placed) {
            let Some((host, first)) = entry else {
                unstored.push(Vec::new());
                hosts.push(None);
                continue;
            };
            let lowerer = if host.is_empty() {
                first
            } else {
                lowering(
                    graph,
                    0,
                    &mut lower::WeightPool::default(),
                    &[0; core::ROUTINES],
                    arch,
                    host.clone(),
                )
            };
            let offsets = vec![0; graph.nodes().len()];
            let cpu = |&id: &NodeId| {
                let lowered = lowerer.lower(graph, &offsets, id, &|_| 0);
                graph.node(id).op.computes() && matches!(lowered, Lowered::Cpu)
            };
            let read: HashSet<NodeId> = (0..graph.nodes().len() as NodeId)
                .filter(cpu)
                .flat_map(|id| graph.node(id).inputs.iter().copied())
                .chain(graph.outputs().iter().copied())
                .map(|id| graph.storage(id))
                .collect();
            let placed_params = lowerer.placements.keys().copied();
            unstored.push(placed_params.filter(|id| !read.contains(id)).collect());
            hosts.push(Some(host));
        }
        (unstored, Ok(hosts))
    }

    /// Sets up the NPU for `graphs` whose values are at `all_offsets` in a
    /// shared pool of `pool_size` bytes, or says why the CPU runs them.
    pub(crate) fn new(
        graphs: &[Graph],
        hosts: Prepared,
        all_offsets: &[Vec<usize>],
        pool_size: usize,
        desc: &crate::SessionDesc,
    ) -> Result<(Self, Vec<Vec<Step>>), Fallback> {
        let hosts = hosts?;
        let context = Context::init(ContextDesc::default())
            .map_err(|e| Fallback::NoNpu(format!("the AMD NPU does not open: {e:?}")))?;
        let array = &context.capabilities().array;
        let Some(arch) = arch(&context).filter(|_| supports(array)) else {
            return Err(Fallback::NoNpu(format!(
                "no NPU this code is for: {array:?}"
            )));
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

        let routines = core::routines(desc, arch);
        let bit = |id: u32| 1 << id;
        let (load, times) = (bit(core::command::LOAD), bit(core::command::TIMES));

        // First pass: lower each NPU entry, accumulating pool extensions
        // (tables/halves) and sharing packed weights in one `WeightPool`.
        struct Staged {
            lowerer: Lowerer,
            segments: Vec<Vec<(NodeId, bool, Vec<Operation>)>>,
            rounded: Vec<Vec<lower::Rounded>>,
        }
        let mut next_pool = pool_size;
        let mut weight_pool = lower::WeightPool::default();
        let mut plans: Vec<Vec<Step>> = Vec::with_capacity(graphs.len());
        let mut staged: Vec<Option<Staged>> = Vec::with_capacity(graphs.len());
        for ((graph, offsets), host) in graphs.iter().zip(all_offsets).zip(hosts) {
            let Some(host) = host else {
                let plan = (0..graph.nodes().len() as NodeId)
                    .filter(|&id| graph.node(id).op.computes())
                    .map(Step::Cpu)
                    .collect();
                plans.push(plan);
                staged.push(None);
                continue;
            };
            let mut lowerer = lowering(graph, next_pool, &mut weight_pool, &routines, arch, host);
            let kernels = lowerer.kernels(graph) | load | times;
            let paired = kernels & bit(core::command::FULL_ATTENTION) != 0;
            if paired && !core::fits(desc, arch, kernels) {
                log::info!("Partners take full attention alone, for room");
                lowerer.unpair();
            }
            next_pool = lowerer.pool_size;
            let mut plan = Vec::new();
            let mut segments: Vec<Vec<(NodeId, bool, Vec<Operation>)>> = Vec::new();
            let mut rounded: Vec<Vec<lower::Rounded>> = Vec::new();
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
                        if let Some(copy) = lowerer.rounded(graph, offsets, id) {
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
            plans.push(plan);
            staged.push(Some(Staged {
                lowerer,
                segments,
                rounded,
            }));
        }

        // Vectors are read in whole chunks, past their end, then receipts,
        // then counts of time.
        let receipt = next_pool + core::CHUNK_BYTES;
        let timing = desc.timing.then(|| Timing {
            offset: receipt + 64,
            last: vec![0; CORES * core::timing::WORDS],
            cycles: vec![0; CORES * core::timing::WORDS],
        });
        let counts = timing.as_ref().map(|t| (t.offset, t.last.len() * 4));
        for entry in staged.iter_mut().flatten() {
            for segment in entry.segments.iter_mut() {
                let times = counts.map(|(offset, _)| lower::times(offset));
                segment.extend(times.map(|operation| (0, false, vec![operation])));
            }
        }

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

        // Plan transport and determine kernel masks per entry.
        struct PlannedEntry {
            host_written: Vec<Range>,
            run_read: Vec<Range>,
            planned: Vec<Vec<Planned>>,
            kernels: u32,
        }
        let mut planned_entries: Vec<Option<PlannedEntry>> = Vec::with_capacity(graphs.len());
        for (((graph, offsets), plan), entry) in
            graphs.iter().zip(all_offsets).zip(&plans).zip(&staged)
        {
            let Some(ref entry) = *entry else {
                planned_entries.push(None);
                continue;
            };
            let range = |id: NodeId| (offsets[id as usize], graph.node(id).ty.size());
            let cpu_steps = plan.iter().filter_map(|step| match *step {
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
            let states: Vec<Range> = (0..graph.nodes().len() as NodeId)
                .filter(|&id| matches!(graph.node(id).op, Op::State { .. }))
                .map(range)
                .collect();
            let operations: Vec<Vec<&Operation>> = (entry.segments.iter())
                .map(|nodes| nodes.iter().flat_map(|node| &node.2).collect())
                .collect();
            let planned = transport::plan(&operations, &host_read, &states);
            let loads =
                (planned.iter().flatten()).flat_map(|p| p.loads.iter().map(|(load, _)| load));
            let kernels = lower::kernels(operations.iter().flatten().copied().chain(loads));
            planned_entries.push(Some(PlannedEntry {
                host_written,
                run_read,
                planned,
                kernels,
            }));
        }

        // Share one core program across all entries when their combined
        // kernels fit, avoiding reloads when switching between entries.
        let union_kernels: u32 = planned_entries
            .iter()
            .flatten()
            .fold(0, |acc, e| acc | e.kernels);
        let shared_program = core::fits(desc, arch, union_kernels);

        let mut array = Turn::take();
        array.last = usize::MAX;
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
        drop(array);
        let encoder = context
            .create_command_encoder(CommandEncoderDesc {
                name: "session",
                hw_context: hw,
            })
            .unwrap();
        let end = counts.map_or(receipt + 64, |(offset, size)| offset + size);
        let pool = buffer("pool", end, Memory::Shared);
        // Zeroed pages from the OS sit dirty in CPU caches until written back;
        // evicting them later would overwrite NPU-only values in DDR.
        context
            .sync_buffer(pool.into(), pool.size(), SyncDirection::ToDevice)
            .unwrap();
        let next_weights = weight_pool.size;
        let weights = buffer("weights", next_weights, Memory::Shared);
        let host = Host {
            buffers: [pool, weights],
            receipt,
        };

        let upload = |program: &Program| {
            let words = program.transaction(PARTITION);
            let instructions = context.upload("instructions", Memory::Device, &words);
            (instructions.unwrap(), words.len() as u32)
        };
        let mut setups = Vec::new();
        let shared_setup_id = if shared_program {
            let core = core::program(desc, arch, union_kernels);
            setups.push(upload(&setup(&core, arch)));
            Some(SESSIONS.fetch_add(1, Ordering::Relaxed))
        } else {
            None
        };

        let mut entries = Vec::with_capacity(graphs.len());
        let mut total_segments = 0;
        for (entry, planned_entry) in staged.into_iter().zip(planned_entries) {
            let (Some(entry), Some(planned_entry)) = (entry, planned_entry) else {
                entries.push(None);
                continue;
            };
            let segments: Vec<Segment> = (entry
                .segments
                .iter()
                .zip(entry.rounded)
                .zip(planned_entry.planned))
            .map(|((nodes, rounded), planned)| {
                let mut planned = planned.into_iter();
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
                let touched_or_written: Vec<Range> =
                    touched.iter().chain(&written).copied().collect();
                Segment {
                    instructions,
                    words,
                    flushed: overlaps(&planned_entry.host_written, &touched_or_written),
                    invalidated: overlapping(&planned_entry.run_read, &written),
                    dynamic,
                    rounded,
                    ahead: None,
                }
            })
            .collect();
            total_segments += segments.len();
            let (setup_index, setup_id) = match shared_setup_id {
                Some(id) => (0, id),
                None => {
                    let core = core::program(desc, arch, planned_entry.kernels);
                    let idx = setups.len();
                    setups.push(upload(&setup(&core, arch)));
                    (idx, SESSIONS.fetch_add(1, Ordering::Relaxed))
                }
            };
            entries.push(Some(EntryBackend {
                setup_index,
                setup_id,
                lowerer: entry.lowerer,
                segments,
            }));
        }

        let backend = Self {
            context,
            arch,
            hw,
            setups,
            encoder,
            image,
            pool,
            weights,
            changed: Cell::new((usize::MAX, 0)),
            receipt,
            entries,
            timing,
            running: None,
        };
        log::info!(
            "NPU runs {total_segments} segments, with {} MB of weights",
            next_weights >> 20
        );
        Ok((backend, plans))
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

    /// Why the CPU runs a node.
    pub(crate) fn refusal(&self, entry: usize, graph: &Graph, id: NodeId) -> Fallback {
        match self.entries[entry] {
            Some(ref e) => e.lowerer.refusal(graph, id),
            None => Fallback::Estimated,
        }
    }

    /// Updates the NPU's copies of a parameter: blocks of 16 rows, in
    /// [`tiles`]. `int8` ones go as nibbles on AIE2, see `core::products`,
    /// and as bytes on AIE2P, see `core2p::products_int8`, with their
    /// scales. Those of GEMMs go a chunk a step, with the scales of `int8`
    /// rows in every step: on AIE2, `int8` ones in `bf16`.
    pub(crate) fn set_parameter(&self, entry: usize, graph: &Graph, id: NodeId, data: &[u8]) {
        let Some(ref entry) = self.entries[entry] else {
            return;
        };
        let Some(placements) = entry.lowerer.placements.get(&id) else {
            return;
        };
        let ty = &graph.node(id).ty;
        let (rows, columns) = (ty.shape[0], ty.shape[1]);
        let block = core::BLOCK * columns;
        let stored = lower::padded(columns);
        let (weights, size) = (self.weights.data() as usize, self.weights.size() as usize);
        // The NPU sees them once it runs next, see `start`: `changed` covers
        // them.
        let write = |changed: &mut (usize, usize), offset: usize, bytes: &[u8]| {
            if bytes.is_empty() {
                return;
            }
            let end = offset + bytes.len();
            assert!(end <= size, "Past the weights");
            // Placements take bytes of their own, whatever thread writes them.
            let target = unsafe { (weights as *mut u8).add(offset) };
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, bytes.len()) };
            *changed = (changed.0.min(offset), changed.1.max(end));
        };
        let (scales, values) = data.split_at(rows * 4 * (ty.dtype == DType::Q8) as usize);
        let arch = self.arch;
        let place = |placement: &lower::Placement, changed: &mut (usize, usize)| {
            let first = placement.block * core::BLOCK;
            let gemm = placement.steps.is_some();
            // GEMMs of 4-bit rows take the entries of the blocks of columns
            // of each step where the scales of `int8` ones go.
            let mut entries = Vec::new();
            let bytes = match (ty.dtype, arch) {
                (DType::Q4, _) => {
                    let mut bytes = vec![0; core::block_bytes(DType::Q4, columns)];
                    q4_block(values, rows, columns, first, &mut bytes);
                    match gemm {
                        true => {
                            let integers;
                            (entries, integers) = q4_split(&bytes, columns);
                            integers
                        }
                        false => bytes,
                    }
                }
                (DType::BF16, arch) => {
                    let block = &values.as_chunks::<2>().0[first * columns..][..block];
                    if stored == columns {
                        tiles(arch, block, columns).into_flattened()
                    } else {
                        // Zeros past the columns, for those of `x`'s copy.
                        let mut rows = vec![[0; 2]; core::BLOCK * stored];
                        for (to, from) in rows.chunks_mut(stored).zip(block.chunks(columns)) {
                            to[..columns].copy_from_slice(from);
                        }
                        tiles(arch, &rows, stored).into_flattened()
                    }
                }
                (_, Arch::Aie2p) => {
                    let mut bytes = vec![0; block];
                    int8_tiles(values, first, columns, &mut bytes);
                    bytes
                }
                (_, Arch::Aie2) if gemm => {
                    let tiled = tiles(Arch::Aie2, &values[first * columns..][..block], columns);
                    let bf16 = |&v: &u8| Bf16::from_f32(v as i8 as f32).0.to_le_bytes();
                    tiled.iter().flat_map(bf16).collect()
                }
                // Tiles of nibbles of `int8 + 128`: of 32 values, the low
                // ones, then the high ones.
                (_, Arch::Aie2) => {
                    let tiled = tiles(Arch::Aie2, &values[first * columns..][..block], columns);
                    let lanes = tiled.as_chunks::<32>().0.iter();
                    (lanes.flat_map(|lanes| {
                        let pairs = lanes.as_chunks::<2>().0;
                        let nibbles = |s: u32| pairs.iter().map(move |p| p.map(|v| (v ^ 128) >> s));
                        (nibbles(0).map(|[a, b]| a & 15 | b << 4))
                            .chain(nibbles(4).map(|[a, b]| a | b << 4))
                    }))
                    .collect()
                }
            };
            let scales: &[u8] = match ty.dtype {
                DType::Q8 => &scales[first * 4..][..core::BLOCK * 4],
                _ => &[],
            };
            match placement.steps {
                Some(steps) => {
                    let chunks = bytes.chunks(core::CHUNK_BYTES).skip(steps.first);
                    for (step, chunk) in chunks.take(steps.count).enumerate() {
                        write(changed, placement.offset + step * steps.stride, chunk);
                        let scales = match ty.dtype {
                            DType::Q4 => {
                                let at = (steps.first + step) * core::Q4_STEP_ENTRIES;
                                &entries[at..][..core::Q4_STEP_ENTRIES]
                            }
                            _ => scales,
                        };
                        write(changed, placement.scales + step * steps.stride, scales);
                    }
                }
                None => {
                    write(changed, placement.offset, &bytes);
                    write(changed, placement.scales, scales);
                }
            }
        };
        // Blocks go to places of their own, so the CPU's threads share the
        // blocks of a large parameter.
        let threads = crate::cpu::threads().min(placements.len());
        let mut changed = self.changed.get();
        if data.len() < 1 << 20 || threads <= 1 {
            placements.iter().for_each(|p| place(p, &mut changed));
        } else {
            let share = placements.len().div_ceil(threads);
            let first = AtomicUsize::new(changed.0);
            let end = AtomicUsize::new(changed.1);
            crate::cpu::on_threads(threads, &|seat| {
                let start = seat * share;
                if let Some(part) = placements.get(start..(start + share).min(placements.len())) {
                    let mut local = (usize::MAX, 0);
                    part.iter().for_each(|p| place(p, &mut local));
                    first.fetch_min(local.0, Ordering::Relaxed);
                    end.fetch_max(local.1, Ordering::Relaxed);
                }
            });
            changed = (first.into_inner(), end.into_inner());
        }
        self.changed.set(changed);
    }

    fn start(
        &mut self,
        setup_index: usize,
        setup_id: usize,
        instructions: Buffer,
        words: u32,
    ) -> Result<(SyncPoint, Turn), String> {
        let mut array = Turn::take();
        if array.last != setup_id {
            array.last = usize::MAX;
            let (setup, setup_words) = self.setups[setup_index];
            let sync_point = self.transact(setup, setup_words);
            self.wait(&sync_point)?;
            array.last = setup_id;
        }
        Ok((self.transact(instructions, words), array))
    }

    fn transact(&mut self, instructions: Buffer, words: u32) -> SyncPoint {
        let (first, end) = self.changed.replace((usize::MAX, 0));
        if first < end {
            let piece = self.weights.at(first as u64);
            (self.context)
                .sync_buffer(piece, (end - first) as u64, SyncDirection::ToDevice)
                .unwrap();
        }
        self.encoder.start();
        let arguments = [self.pool, self.weights];
        (self.encoder).transaction(instructions, words, &arguments);
        self.context.submit(&mut self.encoder).unwrap()
    }

    fn wait(&self, sync_point: &SyncPoint) -> Result<(), String> {
        // Poll the command's state in memory, which the driver writes as it
        // ends, without system calls: a core that sleeps through the NPU's
        // work wakes late, and at a low clock for the host's work after,
        // which slows decoding by a sixth. Past a while, nap, not to burn a
        // core on long segments.
        const SPIN: std::time::Duration = std::time::Duration::from_millis(2);
        const NAP: std::time::Duration = std::time::Duration::from_micros(50);
        let start = std::time::Instant::now();
        while !self.done(sync_point) {
            let elapsed = start.elapsed();
            if elapsed >= TIMEOUT {
                return Err(format!("the NPU did not end its work in {TIMEOUT:?}"));
            }
            match elapsed < SPIN {
                true => std::hint::spin_loop(),
                false => std::thread::sleep(NAP),
            }
        }
        Ok(())
    }

    /// Whether a submission is done, with a system call only once it ended.
    fn done(&self, sync_point: &SyncPoint) -> bool {
        self.context.ended(sync_point) && self.context.wait_for(sync_point, 0).unwrap()
    }

    /// The words of the dynamic nodes of a segment, at the positions `pos`
    /// gives.
    fn lower_dynamic(
        &self,
        entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
        pos: &dyn Fn(NodeId) -> usize,
    ) -> Ahead {
        let e = self.entries[entry].as_ref().unwrap();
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
        let words = (e.segments[index].dynamic.iter())
            .map(|dynamic| {
                let Lowered::Npu(operations) = e.lowerer.lower(graph, offsets, dynamic.node, &read)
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
    pub(crate) fn start_segment(
        &mut self,
        entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        assert!(self.running.is_none(), "A segment is running");
        let pool = self.pool.data();
        let pos = |id: NodeId| unsafe { *(pool.add(offsets[id as usize]) as *const u32) } as usize;
        let e = self.entries[entry].as_ref().unwrap();
        for table in &e.lowerer.tables {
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
        let ahead = (self.entries[entry].as_mut().unwrap().segments[index]
            .ahead
            .take())
        .filter(|a| a.positions.iter().all(|&(id, value)| pos(id) == value));
        let lowered =
            ahead.unwrap_or_else(|| self.lower_dynamic(entry, index, graph, offsets, &pos));
        let e = self.entries[entry].as_ref().unwrap();
        let segment = &e.segments[index];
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
        for copy in &segment.rounded {
            let (from, to) = unsafe {
                let from = pool.add(copy.from) as *const f32;
                let to = pool.add(copy.to) as *mut Bf16;
                (
                    std::slice::from_raw_parts(from, copy.rows * copy.columns),
                    std::slice::from_raw_parts_mut(to, copy.span()),
                )
            };
            // Columns past those of `x` stay zeros, from the start, as do
            // pixels around images.
            for (row, from) in from.chunks(copy.columns).enumerate() {
                let to = &mut to[copy.at(row)..][..copy.columns];
                for (to, &from) in to.iter_mut().zip(from) {
                    *to = Bf16::from_f32(from);
                }
            }
            sync(&(copy.to, copy.span() * 2));
        }
        let (setup_index, setup_id, instructions, words, most) = (
            e.setup_index,
            e.setup_id,
            segment.instructions,
            segment.words,
            e.lowerer.positions,
        );
        let (sync_point, array) = self.start(setup_index, setup_id, instructions, words)?;
        // The next run is likely at the next positions.
        if lowered.positions.iter().all(|&(_, value)| value + 1 < most) {
            let next = self.lower_dynamic(entry, index, graph, offsets, &|id| pos(id) + 1);
            self.entries[entry].as_mut().unwrap().segments[index].ahead = Some(next);
        }
        self.running = Some((entry, index, sync_point, array));
        Ok(())
    }

    /// Whether no segment is running, or the one running is done.
    pub(crate) fn segment_done(&self) -> bool {
        (self.running.as_ref()).is_none_or(|(_, _, sync_point, _)| self.done(sync_point))
    }

    /// Waits for the segment running, and makes what it wrote visible.
    pub(crate) fn finish_segment(&mut self) -> Result<(), String> {
        let (entry, index, sync_point, mut array) =
            self.running.take().expect("No segment running");
        if let Err(e) = self.wait(&sync_point) {
            array.last = usize::MAX;
            return Err(e);
        }
        drop(array);
        let pool = self.pool.data();
        let segment = &self.entries[entry].as_ref().unwrap().segments[index];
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
        Ok(())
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
        for entry in self.entries.drain(..).flatten() {
            for segment in entry.segments {
                self.context.destroy_buffer(segment.instructions);
            }
        }
        for (setup, _) in self.setups.drain(..) {
            self.context.destroy_buffer(setup);
        }
        for buffer in [self.pool, self.weights, self.image] {
            self.context.destroy_buffer(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TensorType, Unary};

    #[test]
    fn overlaps_clipped() {
        // A large value that a read past another just reaches, a value read
        // in two overlapping pieces, one read whole, and one not read.
        let values = [(1000, 1 << 20), (0, 100), (200, 100), (400, 50)];
        let ranges = [(900, 200), (0, 60), (40, 30), (200, 100)];
        assert_eq!(
            overlaps(&values, &ranges),
            [(0, 70), (200, 100), (1000, 100)]
        );
        assert!(overlaps(&values, &[]).is_empty());
    }

    /// Lowers a graph, plans its segments and encodes them at `positions`,
    /// as sessions do but with no device. Returns the plan, as `n` for each
    /// node the NPU runs and `c` for each the CPU does, and where in the pool
    /// each segment loads from.
    fn encode(graph: &Graph, arch: Arch, positions: &[usize]) -> (String, Vec<Vec<usize>>) {
        let (offsets, size) = crate::session::layout(graph, &[]);
        let lowerer = lowering(
            graph,
            size,
            &mut lower::WeightPool::default(),
            &[0; core::ROUTINES],
            arch,
            HashSet::new(),
        );
        let range = |id: NodeId| (offsets[id as usize], graph.node(id).ty.size());
        let mut host: Vec<Range> = graph.outputs().iter().copied().map(range).collect();
        let mut plan = String::new();
        let mut segments: Vec<Vec<(NodeId, Vec<Operation>)>> = Vec::new();
        for id in 0..graph.nodes().len() as NodeId {
            match lowerer.lower(graph, &offsets, id, &|_| positions[0]) {
                Lowered::Npu(operations) => {
                    if !plan.ends_with('n') {
                        segments.push(Vec::new());
                    }
                    plan.push('n');
                    segments.last_mut().unwrap().push((id, operations));
                }
                Lowered::Cpu if graph.node(id).op.computes() => {
                    plan.push('c');
                    host.extend(graph.node(id).inputs.iter().copied().map(range));
                }
                Lowered::Cpu | Lowered::Absorbed => {}
            }
        }
        let states: Vec<Range> = (0..graph.nodes().len() as NodeId)
            .filter(|&id| matches!(graph.node(id).op, Op::State { .. }))
            .map(range)
            .collect();
        let operations: Vec<Vec<&Operation>> = (segments.iter())
            .map(|nodes| nodes.iter().flat_map(|node| &node.1).collect())
            .collect();
        let planned = transport::plan(&operations, &host, &states);
        let loads = (planned.iter())
            .map(|segment| segment.iter().flat_map(|p| &p.loads))
            .map(|loads| loads.map(|(load, _)| load.tasks[0].outputs[0].0).collect())
            .collect();
        let receipt = lowerer.pool_size + core::CHUNK_BYTES;
        let host = Host {
            buffers: [receipt + 64, lowerer.weights_size.max(1)].map(Buffer::unbacked),
            receipt,
        };
        for &position in positions {
            for (nodes, planned) in segments.iter().zip(&planned) {
                let (mut program, mut cursor) = (Program::default(), Cursor::default());
                let mut first = 0;
                for &(id, _) in nodes {
                    let lowered = lowerer.lower(graph, &offsets, id, &|_| position);
                    let Lowered::Npu(operations) = lowered else {
                        unreachable!()
                    };
                    let planned = &planned[first..][..operations.len()];
                    transport::encode_all(&mut program, &operations, planned, &mut cursor, host);
                    first += operations.len();
                }
                cursor.finish(&mut program);
            }
        }
        (plan, loads)
    }

    #[test]
    fn takes_products_of_any_shape() {
        let products = |arch, dtype, tokens: usize, [rows, columns]: [usize; 2], norm| {
            let value = |width| TensorType::f32(&[tokens, width]);
            let mut plans = [0; 4].map(|_| String::new());
            for (end, plan) in plans.iter_mut().enumerate() {
                let mut g = Graph::new();
                let mut x = g.input("x", value(columns));
                if norm {
                    let w = g.parameter("norm", TensorType::new(&[columns], DType::BF16));
                    x = g.rms_norm(x, w, 1e-5);
                }
                let product = |g: &mut Graph, name| {
                    let w = g.parameter(name, TensorType::new(&[rows, columns], dtype));
                    g.matmul_bt(x, w)
                };
                let outputs = match end {
                    0 => ["a", "b"].map(|name| product(&mut g, name)).to_vec(),
                    1 => {
                        let residual = g.input("residual", value(rows));
                        let a = product(&mut g, "a");
                        vec![g.add(residual, a)]
                    }
                    // Either product of a SwiGLU first.
                    _ => {
                        let mut pair = ["a", "b"].map(|name| product(&mut g, name));
                        if end == 3 {
                            pair.reverse();
                        }
                        let gate = g.unary(Unary::Silu, pair[0]);
                        vec![g.mul(gate, pair[1])]
                    }
                };
                g.set_outputs(&outputs);
                *plan = encode(&g, arch, &[0]).0;
            }
            assert_eq!(plans[2], plans[3], "{arch:?} {dtype:?}, {tokens} tokens");
        };
        for arch in [Arch::Aie2, Arch::Aie2p] {
            for dtype in [DType::BF16, DType::Q8, DType::Q4] {
                for tokens in [1, 2, 3, 16, 17, 33, 100, 257] {
                    for shape in [[16, 64], [576, 1536], [1024, 8192]] {
                        for norm in [false, true] {
                            products(arch, dtype, tokens, shape, norm);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn takes_full_attention_of_few_heads() {
        for heads in 1..=9 {
            let mut g = Graph::new();
            let rows = TensorType::f32(&[1500, heads, 64]);
            let [q, k, v] = ["q", "k", "v"].map(|name| g.input(name, rows.clone()));
            let y = g.full_attention(q, k, v);
            g.set_outputs(&[y]);
            assert_eq!(encode(&g, Arch::Aie2, &[0]).0, "n");
        }
    }

    /// The CPU writes the second `t` over the first, which memory tiles
    /// still hold.
    #[test]
    fn segments_load_what_the_host_writes() {
        let mut g = Graph::new();
        let [x, z] = ["x", "z"].map(|name| g.input(name, TensorType::f32(&[1, 576])));
        let t = g.unary(Unary::Erf, x);
        let y = g.mul(t, z);
        let t = g.unary(Unary::Erf, y);
        let mut y = g.mul(t, z);
        for _ in 0..4 {
            y = g.mul(y, z);
        }
        g.set_outputs(&[y]);
        let (plan, loads) = encode(&g, Arch::Aie2, &[0]);
        assert_eq!(plan, "cncnnnnn");
        assert_eq!(loads[0], loads[1]);
    }

    #[test]
    fn cost_scaling_and_fast_placement() {
        let aie2 = lower::Cost::for_device(Arch::Aie2, None);
        let aie2p = lower::Cost::for_device(Arch::Aie2p, None);
        assert!((aie2.macs - 3.5e11).abs() < 1.0);
        assert!(aie2p.macs > 3.0 * aie2.macs);
        let half = lower::Cost::for_device(Arch::Aie2, Some(514));
        assert!((half.macs - aie2.macs * 0.5).abs() < 1e6);

        // Multi-segment graph with one tiny NPU segment (better on CPU) and
        // one large GEMM segment (better on NPU): fast O(N) placement must
        // match brute-force re-lowering with `estimate`.
        let mut g = Graph::new();
        let small_x = g.input("sx", TensorType::f32(&[1, 64]));
        let small_w = g.parameter("sw", TensorType::new(&[64, 64], DType::BF16));
        let s = g.matmul_bt(small_x, small_w);
        let s = g.unary(Unary::Erf, s);
        let big_x = g.input("bx", TensorType::f32(&[128, 576]));
        let big_w = g.parameter("bw", TensorType::new(&[1536, 576], DType::BF16));
        let b = g.matmul_bt(big_x, big_w);
        g.set_outputs(&[s, b]);

        let desc = crate::SessionDesc::default();
        let (fast_host, _) = place(&g, Arch::Aie2, &aie2, &desc).unwrap();
        // Verify fast_host moved the small matmul to CPU and kept the large GEMM on NPU.
        assert!(fast_host.contains(&2), "small matmul should move to CPU");
        assert!(!fast_host.contains(&6), "large GEMM should stay on NPU");

        // Compare against brute-force `estimate` on every segment.
        let lower_with = |h: HashSet<NodeId>| {
            lowering(
                &g,
                0,
                &mut lower::WeightPool::default(),
                &[0; core::ROUTINES],
                Arch::Aie2,
                h,
            )
        };
        let weight = desc.cpu_weight as f64;
        let base = estimate(&g, &lower_with(HashSet::new()), weight, &aie2);
        let moved_small = estimate(&g, &lower_with(fast_host.clone()), weight, &aie2);
        assert!(moved_small < base);
    }
}
