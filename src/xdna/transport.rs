//! Values on chip, and what each operation writes to move them.
//!
//! Outputs of operations gather in memory tiles 1 and 2: those of cores 0
//! to 3 in the first, of 4 to 7 in the second, through the memory tiles of
//! their columns, which write their neighbors' memory too. An output takes
//! a slot: the same addresses of both, a half of it each, and a lock of
//! each, which counts the cores done with its half.
//!
//! Memory tile 1 sends what an operation takes up to every core, in two
//! packets, and down to host memory the values that the host or states
//! need, after a receipt of the whole output that the transaction waits
//! for: the operation is done when it arrives. Values the host writes come
//! on chip through operations that load them.

use super::{
    ARG_COMMANDS, ARG_POOL, CORES, Range,
    core::{self, CHUNK_BYTES},
    core_tile,
    lower::{self, Input, Operation},
};
use crate::{
    aie2::{
        BufferDescriptor, Direction, Lock, MEMORY_TILE_BYTES, MEMORY_TILE_LOCKS, Program, Side,
        Tile,
    },
    amdxdna::Buffer,
};

/// Columns of the memory tiles that hold the halves of outputs.
const HALVES: [u8; 2] = [1, 2];
/// Bytes of memory tiles before the slots: the word of empty packets.
const RESERVED: u32 = 64;
/// Memory tile descriptors: of gathers by channel, of the packets up and of
/// the writes down.
const GATHER_BDS: [u8; 2] = [0, 24];
const BROADCAST_BD: u8 = 1;
const WRITER_BD: u8 = 25;
/// Shim descriptors of a channel's input, from `8 * channel`: one of the
/// empty command, and those of a command with its input.
pub(super) const NOP_BD: u8 = 0;
const INPUT_BDS: [u8; 2] = [1, 4];
/// Shim descriptors of the writes down, all in column 1.
const WRITER_BDS: [u8; 6] = [5, 6, 7, 13, 14, 15];
/// Chunks of the commands buffer: the empty command and receipts.
pub(super) const NOP_COMMAND: usize = 0;
const RECEIPTS: usize = CHUNK_BYTES;
const FIRST_COMMAND: usize = 2 * CHUNK_BYTES;

/// Where an output gathers: halves at `address` of memory tiles 1 and 2,
/// each counted by lock `lock` of its tile.
#[derive(Clone, Copy, Debug)]
struct Slot {
    address: u32,
    lock: u8,
    /// Words of each half, and the cores that write each.
    words: [usize; 2],
    writers: [u8; 2],
}

/// Words of an output that an operation takes.
#[derive(Clone, Copy, Debug)]
struct Source {
    slot: Slot,
    first: usize,
    words: usize,
}

/// How an operation moves values on chip.
#[derive(Clone, Debug)]
pub(super) struct Transport {
    slot: Slot,
    /// What goes in each of `memory::IN`.
    sources: Vec<Source>,
    /// Whether each part of the output, in order, goes to host memory.
    written: Vec<bool>,
}

/// An operation's transport, after the operations that load what it takes.
pub(super) struct Planned {
    pub loads: Vec<(Operation, Transport)>,
    pub transport: Transport,
}

/// A part of an output: its offset in the pool, words and first word in the
/// output.
#[derive(Clone, Copy)]
struct Part {
    offset: usize,
    words: usize,
    position: usize,
}

/// Parts of an operation's output, with the words and writers of each half.
fn parts(operation: &Operation) -> (Vec<Part>, [usize; 2], [u8; 2]) {
    let (mut parts, mut words, mut writers) = (Vec::new(), [0; 2], [0; 2]);
    let mut position = 0;
    for task in &operation.tasks {
        let half = task.core / (CORES / 2);
        assert!(words[1] == 0 || half == 1, "Tasks out of order");
        for &(offset, count) in &task.outputs {
            parts.push(Part {
                offset,
                words: count,
                position,
            });
            position += count;
            words[half] += count;
        }
        writers[half] += 1;
    }
    (parts, words, writers)
}

fn overlap(a: Range, b: Range) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

/// An operation to plan.
struct Entry {
    /// The operation, if it loads values for the next one given.
    load: Option<Operation>,
    /// Entries whose outputs go in `memory::IN`, with the first word and
    /// words of each.
    sources: Vec<(usize, usize, usize)>,
    parts: Vec<Part>,
    words: [usize; 2],
    writers: [u8; 2],
}

impl Entry {
    fn new(operation: &Operation, sources: Vec<(usize, usize, usize)>) -> Self {
        let (parts, words, writers) = parts(operation);
        Self {
            load: None,
            sources,
            parts,
            words,
            writers,
        }
    }
}

/// Where values of the pool are in the latest output with any of them, if
/// they are all in it, in order: its entry and first word. Values of states
/// stay in host memory.
fn find(entries: &[Entry], range: Range, states: &[Range]) -> Option<(usize, usize)> {
    for (index, entry) in entries.iter().enumerate().rev() {
        let mut parts: Vec<Part> = (entry.parts.iter())
            .filter(|p| overlap((p.offset, p.words * 4), range))
            .copied()
            .collect();
        if parts.is_empty() {
            continue;
        }
        parts.sort_by_key(|p| p.offset);
        let delta = |p: &Part| p.offset as isize - 4 * p.position as isize;
        let (first, last) = (parts[0], parts[parts.len() - 1]);
        let whole = first.offset <= range.0
            && last.offset + last.words * 4 >= range.0 + range.1
            && parts
                .windows(2)
                .all(|w| w[0].offset + w[0].words * 4 == w[1].offset)
            && parts.iter().all(|p| delta(p) == delta(&first))
            && !states.iter().any(|&s| overlap(s, range));
        return whole.then(|| (index, ((range.0 as isize - delta(&first)) / 4) as usize));
    }
    None
}

/// Plans the transport of operations, in the order they run. The host reads
/// `host` from host memory.
pub(super) fn plan(operations: &[&Operation], host: &[Range], states: &[Range]) -> Vec<Planned> {
    // What each operation takes, and loads of what is not on chip.
    let (mut entries, mut loaded) = (Vec::<Entry>::new(), Vec::new());
    for operation in operations {
        assert!(operation.broadcasts.len() <= core::memory::IN.len());
        let mut sources = Vec::new();
        for &range in &operation.broadcasts {
            let (entry, first) = find(&entries, range, states).unwrap_or_else(|| {
                let load = lower::load(range);
                let entry = Entry::new(&load, Vec::new());
                entries.push(Entry {
                    load: Some(load),
                    ..entry
                });
                loaded.push(range);
                (entries.len() - 1, 0)
            });
            sources.push((entry, first, range.1 / 4));
        }
        entries.push(Entry::new(operation, sources));
    }
    let mut last: Vec<usize> = (0..entries.len()).collect();
    for (index, entry) in entries.iter().enumerate() {
        for &(source, _, _) in &entry.sources {
            last[source] = index;
        }
    }

    // Slots, first fit, freed after the last operation that takes them.
    let mut live: Vec<(Slot, usize)> = Vec::new();
    let mut slots = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        live.retain(|&(_, last)| last >= index);
        live.sort_by_key(|(slot, _)| slot.address);
        let bytes = (4 * entry.words[0].max(entry.words[1])).next_multiple_of(64) as u32;
        let mut address = RESERVED;
        for (slot, _) in &live {
            if address + bytes <= slot.address {
                break;
            }
            let size = 4 * slot.words[0].max(slot.words[1]) as u32;
            address = address.max(slot.address + size.next_multiple_of(64));
        }
        assert!(
            address + bytes <= MEMORY_TILE_BYTES,
            "Out of memory tile space"
        );
        let lock = (0..MEMORY_TILE_LOCKS)
            .find(|&id| live.iter().all(|(slot, _)| slot.lock != id))
            .expect("Out of memory tile locks");
        let slot = Slot {
            address,
            lock,
            words: entry.words,
            writers: entry.writers,
        };
        live.push((slot, last[index]));
        slots.push(slot);
    }

    // Transports, by operation.
    let mut planned = Vec::with_capacity(operations.len());
    let mut loads = Vec::new();
    for (index, entry) in entries.into_iter().enumerate() {
        let written = (entry.parts.iter())
            .map(|p| {
                let range = (p.offset, p.words * 4);
                let needed = |ranges: &[Range]| ranges.iter().any(|&r| overlap(r, range));
                entry.load.is_none() && (needed(host) || needed(states) || needed(&loaded))
            })
            .collect();
        let sources = (entry.sources.iter())
            .map(|&(source, first, words)| Source {
                slot: slots[source],
                first,
                words,
            })
            .collect();
        let transport = Transport {
            slot: slots[index],
            sources,
            written,
        };
        match entry.load {
            Some(load) => loads.push((load, transport)),
            None => planned.push(Planned {
                loads: std::mem::take(&mut loads),
                transport,
            }),
        }
    }
    planned
}

/// Chunks of host memory that hold commands, handed out in turn.
pub(super) struct Commands {
    pub buffer: Buffer,
    pub next: usize,
}

impl Commands {
    /// Bytes for the commands of `tasks` tasks.
    pub fn size(tasks: usize) -> usize {
        FIRST_COMMAND + tasks * CHUNK_BYTES
    }

    /// Hands out chunks of `buffer` past the empty command, which it writes.
    pub fn new(buffer: Buffer) -> Self {
        unsafe { buffer.data().write_bytes(0, FIRST_COMMAND) };
        Self {
            buffer,
            next: FIRST_COMMAND,
        }
    }

    /// Writes a command in the next chunk: the input that goes first.
    fn put(&mut self, command: &[u32]) -> Input {
        assert!(command.len() <= core::COMMAND_WORDS);
        assert!(self.next + CHUNK_BYTES <= self.buffer.size() as usize);
        let words = unsafe { self.buffer.data().add(self.next) } as *mut u32;
        unsafe { words.copy_from_nonoverlapping(command.as_ptr(), command.len()) };
        let offset = self.next;
        self.next += CHUNK_BYTES;
        Input {
            arg: ARG_COMMANDS,
            offset,
            bytes: CHUNK_BYTES,
            rows: None,
        }
    }
}

/// Descriptors of a memory tile, chained from `first`.
fn chain(p: &mut Program, tile: Tile, first: u8, bds: Vec<BufferDescriptor>) {
    let count = bds.len();
    for (i, mut bd) in bds.into_iter().enumerate() {
        bd.next = (i + 1 < count).then_some(first + i as u8 + 1);
        p.buffer_descriptor(tile, first + i as u8, &bd);
    }
}

/// Descriptors of a shim, chained through `ids`, in host memory at the
/// device address of each.
fn shim_chain(p: &mut Program, shim: Tile, ids: &[u8], bds: Vec<(u64, BufferDescriptor)>) {
    assert!(bds.len() <= ids.len(), "Too many parts");
    let count = bds.len();
    for (i, (address, mut bd)) in bds.into_iter().enumerate() {
        bd.next = (i + 1 < count).then(|| ids[i + 1]);
        p.shim_buffer_descriptor_at(shim, ids[i], &bd, address);
    }
}

/// A run of words of a slot: from memory tile 1 itself or its east
/// neighbor, past the lock of that half counting all of its writers.
fn read(slot: Slot, half: usize, first: usize, words: usize) -> BufferDescriptor {
    let side = [Side::Own, Side::East][half];
    let count = slot.writers[half] as i8;
    BufferDescriptor {
        address: slot.address + 4 * first as u32,
        length: words as u32,
        acquire: Some(Lock {
            id: slot.lock,
            value: -count,
        }),
        release: Some(Lock {
            id: slot.lock,
            value: count,
        }),
        side,
        ..Default::default()
    }
}

/// Writes the DMA tasks of an operation, with its commands, then waits for
/// its receipt. Transfers must stay inside their `buffers`, by argument.
pub(super) fn encode(
    p: &mut Program,
    operation: &Operation,
    transport: &Transport,
    buffers: [Buffer; 3],
    commands: &mut Commands,
) {
    let sizes = buffers.map(|b| b.size() as usize);
    let address = |arg: u8, offset: usize| buffers[arg as usize].device_address() + offset as u64;
    let lock = |id, value| Some(Lock { id, value });
    let Transport {
        slot,
        ref sources,
        ref written,
    } = *transport;
    let sender = Tile::new(HALVES[0], 1);
    for column in HALVES {
        p.set_lock(Tile::new(column, 1), slot.lock, 0);
    }

    // Commands and the rest of the input, an empty command for idle cores.
    for core in 0..CORES {
        let tile = core_tile(core);
        let (shim, channel) = (Tile::new(tile.column, 0), (core % 2) as u8);
        let Some(task) = operation.tasks.iter().find(|t| t.core == core) else {
            p.start_dma(
                shim,
                Direction::MM2S,
                channel,
                8 * channel + NOP_BD,
                1,
                false,
            );
            continue;
        };
        let streamed: usize = task.inputs.iter().map(|i| i.bytes).sum();
        assert_eq!(
            streamed,
            core::input_bytes(&task.command),
            "Input of {task:?}"
        );
        let command = commands.put(&task.command);
        let inputs = (std::iter::once(&command).chain(&task.inputs))
            .map(|input| {
                let end = match input.rows {
                    Some((row, stride)) => input.offset + (input.bytes / row - 1) * stride + row,
                    None => input.offset + input.bytes,
                };
                assert!(
                    end <= sizes[input.arg as usize],
                    "Past the buffer: {task:?}"
                );
                let mut bd = BufferDescriptor {
                    length: (input.bytes / 4) as u32,
                    ..Default::default()
                };
                // Rows by groups of a chunk: wraps take 10 bits.
                if let Some((row, stride)) = input.rows {
                    let group = CHUNK_BYTES / row;
                    assert!(input.bytes.is_multiple_of(group * row));
                    let [row, stride, group] = [row / 4, stride / 4, group].map(|v| v as u32);
                    bd.dimensions = vec![(1, row), (stride, group), (group * stride, 0)];
                }
                (address(input.arg, input.offset), bd)
            })
            .collect();
        let [first, count] = INPUT_BDS;
        let ids: Vec<u8> = (first..first + count).map(|id| 8 * channel + id).collect();
        shim_chain(p, shim, &ids, inputs);
        p.start_dma(shim, Direction::MM2S, channel, ids[0], 1, false);
    }

    // Outputs to the slot, a gather each.
    let mut position = [0; 2];
    let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut written = written.iter();
    for task in &operation.tasks {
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
        let half = task.core / (CORES / 2);
        let side = [Side::East, Side::Own, Side::Own, Side::West][tile.column as usize];
        let channel = (task.core % 2) as u8;
        let gather = BufferDescriptor {
            address: slot.address + 4 * position[half] as u32,
            length: words as u32,
            release: lock(slot.lock, 1),
            side,
            ..Default::default()
        };
        let memory = Tile::new(tile.column, 1);
        p.buffer_descriptor(memory, GATHER_BDS[channel as usize], &gather);
        p.start_dma(
            memory,
            Direction::S2MM,
            channel,
            GATHER_BDS[channel as usize],
            1,
            false,
        );
        // Runs of what goes down: half, first word, words and offset.
        for &(offset, count) in &task.outputs {
            let end = offset + count * 4;
            assert!(end <= sizes[ARG_POOL as usize], "Past the buffer: {task:?}");
            if *written.next().unwrap() {
                match runs.last_mut() {
                    Some(run)
                        if run.0 == half
                            && run.1 + run.2 == position[half]
                            && run.3 + run.2 * 4 == offset =>
                    {
                        run.2 += count
                    }
                    _ => runs.push((half, position[half], count, offset)),
                }
            }
            position[half] += count;
        }
    }

    // Up: what goes in each input buffer, or a word.
    let mut packets = Vec::new();
    for index in 0..core::memory::IN.len() {
        let Some(&Source { slot, first, words }) = sources.get(index) else {
            packets.push(BufferDescriptor {
                length: 1,
                ..Default::default()
            });
            continue;
        };
        let middle = slot.words[0];
        let mut pieces = Vec::new();
        if first < middle {
            pieces.push(read(slot, 0, first, words.min(middle - first)));
        }
        if first + words > middle {
            let start = first.max(middle);
            pieces.push(read(slot, 1, start - middle, first + words - start));
        }
        let count = pieces.len();
        for (i, mut piece) in pieces.into_iter().enumerate() {
            piece.continues = i + 1 < count;
            packets.push(piece);
        }
    }
    chain(p, sender, BROADCAST_BD, packets);
    p.start_dma(sender, Direction::MM2S, 0, BROADCAST_BD, 1, false);

    // Down: a word of each half once all of it is there, then the runs.
    let shim = Tile::new(HALVES[0], 0);
    let halves: Vec<usize> = (0..2).filter(|&h| slot.writers[h] > 0).collect();
    let mut reads: Vec<_> = halves.iter().map(|&h| read(slot, h, 0, 1)).collect();
    let receipt = BufferDescriptor {
        length: halves.len() as u32,
        ..Default::default()
    };
    let mut writes = vec![(address(ARG_COMMANDS, RECEIPTS), receipt)];
    for (half, first, words, offset) in runs {
        let mut bd = read(slot, half, first, words);
        (bd.acquire, bd.release) = (None, None);
        reads.push(bd);
        let bd = BufferDescriptor {
            length: words as u32,
            ..Default::default()
        };
        writes.push((address(ARG_POOL, offset), bd));
    }
    chain(p, sender, WRITER_BD, reads);
    shim_chain(p, shim, &WRITER_BDS, writes);
    p.start_dma(sender, Direction::MM2S, 1, WRITER_BD, 1, false);
    p.start_dma(shim, Direction::S2MM, 0, WRITER_BDS[0], 1, true);
    p.wait_dma(shim.column, Direction::S2MM, 0);
}
