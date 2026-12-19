//! Values on chip, and what each operation writes to move them.
//!
//! Outputs of operations gather in memory tiles 1 and 2: those of cores 0
//! to 3 and their partners in the first, of 4 to 7 and theirs in the
//! second, through the memory tiles of their columns, which write their
//! neighbors' memory too. An output takes
//! a slot: the same addresses of both, a half of it each, and a lock of
//! each, which counts the cores done with its half.
//!
//! Memory tile 1 sends what an operation takes up to every core: the
//! commands, which the transaction writes in memory tile 1, and two
//! packets of values. Memory tiles 1 and 2 take turns to send down to host
//! memory the values that the host, states or later streams need once each
//! half of the output is whole, and a word of any half they send none of:
//! the operation is done when all of that arrives. Values the host writes
//! come on chip through operations that load them.
//!
//! An output of several rows takes them in turn in each half, every core's
//! part of a row after the part of the core before: it goes down by rows,
//! and does not go up again.
//!
//! [`DEPTH`] operations run at a time: each takes descriptors and commands
//! of its own, which the operation that many later takes again, once the
//! transaction has waited for its receipt. An operation that streams what
//! another writes to host memory waits for its receipt too.

use super::{
    ARG_POOL, CORES, Range,
    core::{self, CHUNK_BYTES, COMMAND_WORDS},
    core_tile,
    lower::{self, Operation},
    partner_tile,
};
use crate::{
    aie2::{
        BufferDescriptor, Direction, Lock, MEMORY_TILE_BYTES, MEMORY_TILE_LOCKS, Program, Side,
        Tile,
    },
    amdxdna::Buffer,
};

/// Operations at a time.
const DEPTH: usize = 2;
/// Columns of the memory tiles that hold the halves of outputs.
pub(super) const HALVES: [u8; 2] = [1, 2];
/// Bytes of the commands of an operation, which memory tile 1 holds past
/// the word of empty packets, for each operation at a time.
const COMMAND_BYTES: u32 = (CORES * COMMAND_WORDS * 4) as u32;
const COMMANDS: u32 = 64;
/// Bytes of memory tiles before the slots.
const RESERVED: u32 = COMMANDS + DEPTH as u32 * COMMAND_BYTES;
/// Memory tile descriptors of an operation at a time, by its place: of
/// gathers by channel, of the packets up and of the writes down.
const GATHER_BDS: [u8; 4] = [0, 24, 12, 36];
const BROADCAST_BDS: u8 = 2;
const WRITER_BDS: u8 = 26;
/// Packets up and writes down take this many descriptors at most.
const CHAIN: u8 = 5;
/// Shim descriptors of a channel's input, from `8 * channel`, by place.
const INPUT_BDS: [[u8; 3]; DEPTH] = [[0, 1, 2], [3, 4, 5]];
/// Core descriptors of the output, by place, past those of the input.
const OUTPUT_BDS: [u8; DEPTH] = [12, 13];
const _: () = assert!(core::memory::W.len() + 3 < OUTPUT_BDS[0] as usize);
/// Shim descriptors of the writes down, in the column of the place's memory
/// tile.
const SHIM_WRITER_BDS: [u8; 4] = [6, 7, 14, 15];
/// Most runs of host memory that an operation writes.
pub(super) const WRITTEN_RUNS: usize = SHIM_WRITER_BDS.len();
/// Most steps of a dimension of descriptors: wraps take 10 bits.
const MAX_WRAP: usize = 1023;
/// Most runs of inputs that repeat: iterations wrap in 6 bits.
pub(super) const MAX_RUNS: usize = 64;

/// Where an output gathers: halves at `address` of memory tiles 1 and 2,
/// each counted by lock `lock` of its tile.
#[derive(Clone, Copy, Debug)]
struct Slot {
    address: u32,
    lock: u8,
    /// Words of a row of each half, rows, and the cores that write each.
    words: [usize; 2],
    rows: usize,
    writers: [u8; 2],
}

impl Slot {
    fn bytes(&self) -> u32 {
        (4 * self.rows * self.words[0].max(self.words[1])).next_multiple_of(64) as u32
    }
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
    /// How many operations before is the last that writes what it streams.
    depends: Option<usize>,
    /// How many operations before is the last that streams or writes what it
    /// writes to host memory (WAR/WAW).
    after: Option<usize>,
}

/// An operation's transport, after the operations that load what it takes.
pub(super) struct Planned {
    pub loads: Vec<(Operation, Transport)>,
    pub transport: Transport,
}

/// A part of an output: its offset in the pool, words and first word in the
/// output.
#[derive(Clone, Copy, Debug)]
struct Part {
    offset: usize,
    words: usize,
    position: usize,
    /// Bytes from one row to the next in the pool, and rows.
    stride: usize,
    rows: usize,
    /// See [`Task::lines`](lower::Task::lines).
    lines: Option<(usize, usize)>,
}

impl Part {
    /// The bytes of the pool that it takes.
    fn span(&self) -> Range {
        let last = match self.lines {
            Some(lines) => lower::lined(self.rows - 1, self.stride, lines),
            None => (self.rows - 1) * self.stride,
        };
        (self.offset, last + self.words * 4)
    }

    /// Whether it takes bytes that `other` takes: of rows of one stride, not
    /// in lines, only where their columns overlap too.
    fn crosses(&self, other: &Part) -> bool {
        let rows = |p: &Part| {
            p.rows > 1 && p.lines.is_none() && p.offset % p.stride + p.words * 4 <= p.stride
        };
        let columns = |p: &Part| (p.offset % p.stride, p.words * 4);
        overlap(self.span(), other.span())
            && (self.stride != other.stride
                || !rows(self)
                || !rows(other)
                || overlap(columns(self), columns(other)))
    }
}

/// Parts of an operation's output, with the words and writers of each half.
fn parts(operation: &Operation) -> (Vec<Part>, [usize; 2], [u8; 2]) {
    let (mut parts, mut words, mut writers) = (Vec::new(), [0; 2], [0; 2]);
    let mut position = 0;
    for task in &operation.tasks {
        let half = task.core / (CORES / 2);
        assert!(words[1] == 0 || half == 1, "Tasks out of order");
        for &(offset, count, stride) in &task.outputs {
            parts.push(Part {
                offset,
                words: count,
                position,
                stride,
                rows: task.rows,
                lines: task.lines,
            });
            position += count;
            words[half] += count;
        }
        writers[half] += 1 + task.partner.is_some_and(|rows| rows > 0) as u8;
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
    /// What it streams from the pool.
    streamed: Vec<Range>,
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
            streamed: streamed(operation).collect(),
        }
    }
}

/// Where values of the pool are in the latest output with any of them, of
/// the last `window` entries, if they are all in it, in order: its entry and
/// first word. Values of states stay in host memory.
fn find(
    entries: &[Entry],
    window: usize,
    range: Range,
    states: &[Range],
) -> Option<(usize, usize)> {
    let start = entries.len().saturating_sub(window);
    for (index, entry) in entries.iter().enumerate().skip(start).rev() {
        let mut parts: Vec<Part> = (entry.parts.iter())
            .filter(|p| overlap(p.span(), range))
            .copied()
            .collect();
        if parts.is_empty() {
            continue;
        }
        if parts.iter().any(|p| p.rows > 1) {
            return None;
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

/// Plans the transport of the operations of each segment, in the order they
/// run. The host reads `host` from host memory.
///
/// Segments pass values through host memory alone: they may run out of
/// order, and the host writes values in between, some over what is on chip.
pub(super) fn plan(
    segments: &[Vec<&Operation>],
    host: &[Range],
    states: &[Range],
) -> Vec<Vec<Planned>> {
    let taken: Vec<Vec<Range>> = (segments.iter())
        .map(|operations| operations.iter().flat_map(|o| taken(o)).collect())
        .collect();
    let plan = |(index, operations): (usize, &Vec<&Operation>)| {
        let others = (taken.iter().enumerate()).filter(|&(other, _)| other != index);
        let host: Vec<Range> = (host.iter())
            .chain(others.flat_map(|(_, ranges)| ranges))
            .copied()
            .collect();
        plan_segment(operations, &host, states)
    };
    segments.iter().enumerate().map(plan).collect()
}

/// What an operation takes from the pool.
fn taken(operation: &Operation) -> impl Iterator<Item = Range> {
    (operation.broadcasts.iter().copied()).chain(streamed(operation))
}

/// What an operation streams from the pool.
fn streamed(operation: &Operation) -> impl Iterator<Item = Range> {
    (operation.tasks.iter())
        .flat_map(|task| &task.inputs)
        .filter(|input| input.arg == ARG_POOL)
        .map(|input| input.span())
}

/// Plans the operations of a segment. Values stay on chip for as many of
/// them as memory tiles have slots for, and come back from host memory after
/// that.
fn plan_segment(operations: &[&Operation], host: &[Range], states: &[Range]) -> Vec<Planned> {
    let mut window = operations.len();
    loop {
        if let Some(planned) = plan_within(operations, window, host, states) {
            return planned;
        }
        assert!(window > 0, "Out of memory tiles");
        window /= 2;
    }
}

/// The plan, if values that operations take within `window` of the
/// operation that outputs them fit on chip.
fn plan_within(
    operations: &[&Operation],
    window: usize,
    host: &[Range],
    states: &[Range],
) -> Option<Vec<Planned>> {
    // What each operation takes, and loads of what is not on chip.
    let (mut entries, mut loaded) = (Vec::<Entry>::new(), Vec::new());
    for operation in operations {
        assert!(operation.broadcasts.len() <= core::memory::IN.len());
        let mut sources = Vec::new();
        for &range in &operation.broadcasts {
            let (entry, first) = find(&entries, window, range, states).unwrap_or_else(|| {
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

    // Slots at the bottom, or the top, for large ones to take turns, or past
    // another, freed once the last operation that takes them is done.
    let mut live: Vec<(Slot, usize)> = Vec::new();
    let mut slots = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        live.retain(|&(_, last)| last + DEPTH > index);
        let mut slot = Slot {
            address: RESERVED,
            lock: 0,
            words: entry.words,
            rows: entry.parts.iter().map(|p| p.rows).max().unwrap_or(1),
            writers: entry.writers,
        };
        let bytes = slot.bytes();
        let clear = |address: u32| {
            address >= RESERVED
                && address + bytes <= MEMORY_TILE_BYTES
                && (live.iter())
                    .all(|(o, _)| o.address + o.bytes() <= address || address + bytes <= o.address)
        };
        let top = MEMORY_TILE_BYTES.saturating_sub(bytes) & !63;
        let past = live.iter().map(|(o, _)| o.address + o.bytes());
        slot.address = [RESERVED, top]
            .into_iter()
            .chain(past)
            .find(|&a| clear(a))?;
        slot.lock =
            (0..MEMORY_TILE_LOCKS).find(|&id| live.iter().all(|(slot, _)| slot.lock != id))?;
        live.push((slot, last[index]));
        slots.push(slot);
    }

    // Transports, by operation. Rows of states count as the whole state.
    let whole = |r: Range| {
        states
            .iter()
            .find(|&&s| overlap(s, r))
            .copied()
            .unwrap_or(r)
    };
    let streams: Vec<Range> = entries.iter().flat_map(|e| e.streamed.clone()).collect();
    let mut planned = Vec::with_capacity(operations.len());
    let (mut loads, mut writes, mut reads) = (Vec::new(), Vec::<(usize, Part)>::new(), Vec::new());
    for (index, entry) in entries.into_iter().enumerate() {
        let written: Vec<bool> = (entry.parts.iter())
            .map(|p| {
                let range = p.span();
                let needed = |ranges: &[Range]| ranges.iter().any(|&r| overlap(r, range));
                entry.load.is_none()
                    && (needed(host) || needed(states) || needed(&loaded) || needed(&streams))
            })
            .collect();
        let depends = (writes.iter().rev())
            .find(|(_, w)| entry.streamed.iter().any(|&r| overlap(whole(r), w.span())))
            .map(|&(j, _)| index - j);
        // Parts in a state count as the whole state.
        let outputs: Vec<Part> = (entry.parts.iter().zip(&written))
            .filter(|p| *p.1)
            .map(|(p, _)| match whole(p.span()) {
                (offset, bytes) if (offset, bytes) != p.span() => Part {
                    offset,
                    words: bytes.div_ceil(4),
                    rows: 1,
                    ..*p
                },
                _ => *p,
            })
            .collect();
        let rewritten = (writes.iter())
            .filter(|(_, w)| outputs.iter().any(|o| o.crosses(w)))
            .map(|&(j, _)| j);
        let read = (reads.iter())
            .filter(|&&(_, r)| outputs.iter().any(|o| overlap(o.span(), r)))
            .map(|&(j, _)| j);
        let after = rewritten.chain(read).max().map(|j| index - j);
        writes.extend(outputs.into_iter().map(|o| (index, o)));
        reads.extend(entry.streamed.iter().map(|&r| (index, whole(r))));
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
            depends,
            after,
        };
        match entry.load {
            Some(load) => loads.push((load, transport)),
            None => planned.push(Planned {
                loads: std::mem::take(&mut loads),
                transport,
            }),
        }
    }
    Some(planned)
}

/// Host memory that operations take and write: the pool, with a word for
/// receipts past its values, and the weights.
#[derive(Clone, Copy)]
pub(super) struct Host {
    pub buffers: [Buffer; 2],
    pub receipt: usize,
}

/// Descriptors of a memory tile, chained from `first`.
fn chain(p: &mut Program, tile: Tile, first: u8, bds: Vec<BufferDescriptor>) {
    let count = bds.len();
    assert!(count <= CHAIN as usize, "Too many parts");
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

/// Dimensions of `rows` runs of `words`, `step` words apart, if more than
/// one. For shims, the last dimension goes on until the length.
fn rows_of(words: usize, step: usize, rows: usize, shim: bool) -> Vec<(u32, u32)> {
    if rows == 1 {
        return Vec::new();
    }
    assert!(rows <= MAX_WRAP, "{rows} rows");
    // Rows of many words go in pieces.
    let piece = (1..=MAX_WRAP)
        .rev()
        .find(|p| words.is_multiple_of(*p))
        .unwrap();
    let mut dimensions = vec![(1, piece as u32)];
    if piece < words {
        dimensions.push((piece as u32, (words / piece) as u32));
    }
    let wrap = if shim && dimensions.len() == 2 {
        0
    } else {
        rows
    };
    dimensions.push((step as u32, wrap as u32));
    dimensions
}

/// A run of words of each of `rows` rows of a slot, from memory tile
/// `writer`: in its own memory or its neighbor's, past the lock of that half
/// counting all of its writers.
fn read(
    slot: Slot,
    writer: usize,
    half: usize,
    [first, words, rows]: [usize; 3],
) -> BufferDescriptor {
    let side = [[Side::Own, Side::East], [Side::West, Side::Own]][writer][half];
    let count = slot.writers[half] as i8;
    BufferDescriptor {
        address: slot.address + 4 * first as u32,
        length: (words * rows) as u32,
        dimensions: rows_of(words, slot.words[half], rows, false),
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

/// Where a transaction is: operations encoded, and receipts waited for.
#[derive(Clone, Copy, Default)]
pub(super) struct Cursor {
    encoded: usize,
    waited: usize,
}

impl Cursor {
    /// Waits for the receipts of the first `count` operations, each from
    /// the shim of the memory tile that wrote it down.
    fn wait(&mut self, p: &mut Program, count: usize) {
        while self.waited < count {
            p.wait_dma(HALVES[self.waited % DEPTH], Direction::S2MM, 0);
            self.waited += 1;
        }
    }

    /// Waits for all operations encoded.
    pub fn finish(mut self, p: &mut Program) {
        self.wait(p, self.encoded);
    }
}

/// Encodes operations of a transaction, each after the loads it takes.
pub(super) fn encode_all(
    p: &mut Program,
    operations: &[Operation],
    planned: &[Planned],
    cursor: &mut Cursor,
    host: Host,
) {
    assert_eq!(operations.len(), planned.len());
    for (operation, planned) in operations.iter().zip(planned) {
        let loads = planned
            .loads
            .iter()
            .map(|(load, transport)| (load, transport));
        for (operation, transport) in loads.chain([(operation, &planned.transport)]) {
            let sequence = cursor.encoded;
            let before = transport
                .after
                .map_or(0, |d| (sequence + 1).saturating_sub(d));
            let after = transport
                .depends
                .map_or(0, |d| (sequence + 1).saturating_sub(d));
            cursor.wait(p, (sequence + 1).saturating_sub(DEPTH).max(before));
            // What it streams from the host starts once what it depends on
            // is there, the rest before.
            let streams = encode(p, operation, transport, sequence, host);
            cursor.wait(p, after);
            for (shim, channel, bd, runs) in streams {
                p.start_dma(shim, Direction::MM2S, channel, bd, runs, false);
            }
            cursor.encoded += 1;
        }
    }
}

/// Writes the commands and DMA tasks of an operation, `sequence` of a
/// transaction, once the one that took its place before is done. Returns
/// the streams from the host to start, by shim, channel, descriptor and
/// runs, once those that it depends on are done. Transfers must stay inside
/// their buffers.
fn encode(
    p: &mut Program,
    operation: &Operation,
    transport: &Transport,
    sequence: usize,
    host: Host,
) -> Vec<(Tile, u8, u8, u8)> {
    let mut streams = Vec::new();
    let sizes = host.buffers.map(|b| b.size() as usize);
    let address =
        |arg: u8, offset: usize| host.buffers[arg as usize].device_address() + offset as u64;
    let lock = |id, value| Some(Lock { id, value });
    let Transport {
        slot,
        ref sources,
        ref written,
        ..
    } = *transport;
    let place = sequence % DEPTH;
    let sender = Tile::new(HALVES[0], 1);
    let writer = Tile::new(HALVES[place], 1);
    for column in HALVES {
        p.set_lock(Tile::new(column, 1), slot.lock, 0);
    }

    // Commands, empty for idle cores, and the rest of the input.
    let mut commands = vec![0; CORES * COMMAND_WORDS];
    let commands_at = COMMANDS + place as u32 * COMMAND_BYTES;
    for task in &operation.tasks {
        assert!(task.command.len() <= COMMAND_WORDS);
        let command = &mut commands[task.core * COMMAND_WORDS..];
        command[..task.command.len()].copy_from_slice(&task.command);
        let streamed: usize = task.inputs.iter().map(|i| i.streamed()).sum();
        assert_eq!(
            streamed,
            core::input_bytes(&task.command),
            "Input of {task:?}"
        );
        // The kernel, above the chunks for the core or its partner to drop,
        // if they do not share the task.
        let shared = task.partner.is_some_and(|rows| rows > 0);
        let chunks = streamed / CHUNK_BYTES * !shared as usize;
        assert!(chunks < 1 << 16, "Too much input: {task:?}");
        command[0] = command[0] << 16 | chunks as u32;
        let inputs = (task.inputs.iter())
            .map(|input| {
                let (offset, bytes) = input.span();
                // Rows again from their second word, past the last.
                let again = |(row, _, rows)| (input.bytes > row * rows) as usize;
                let past = (input.lines.is_none() as usize) * input.rows.map_or(0, again);
                assert!(
                    offset + bytes + 4 * past <= sizes[input.arg as usize],
                    "Past the buffer: {task:?}"
                );
                let mut bd = BufferDescriptor {
                    length: (input.bytes / 4) as u32,
                    ..Default::default()
                };
                if let Some((step, runs)) = input.repeat.filter(|r| r.1 > 1) {
                    bd.iteration = Some(((step / 4) as u32, runs as u32));
                }
                if let (Some((row, stride, _)), Some((rows, line))) = (input.rows, input.lines) {
                    assert!(rows <= MAX_WRAP, "Rows in lines: {task:?}");
                    let dimensions = [(1, row / 4), (stride / 4, rows), (line / 4, 0)];
                    bd.dimensions = dimensions.map(|(s, w)| (s as u32, w as u32)).to_vec();
                } else if let Some((row, stride, rows)) = input.rows {
                    let [row, stride] = [row / 4, stride / 4].map(|v| v as u32);
                    bd.dimensions = if rows <= MAX_WRAP {
                        vec![(1, row), (stride, rows as u32), (1, 0)]
                    } else {
                        // By groups of a chunk.
                        let group = (CHUNK_BYTES / 4) as u32 / row;
                        assert!(input.bytes == rows * row as usize * 4 && group * row == 256);
                        vec![(1, row), (stride, group), (group * stride, 0)]
                    };
                }
                (address(input.arg, input.offset), bd)
            })
            .collect::<Vec<_>>();
        // Inputs that repeat go last, in a task of their own.
        let tile = core_tile(task.core);
        let (shim, channel) = (Tile::new(tile.column, 0), (task.core % 2) as u8);
        let ids = INPUT_BDS[place].map(|id| 8 * channel + id);
        assert!(inputs.len() <= ids.len(), "Too many inputs: {task:?}");
        let once = task
            .inputs
            .iter()
            .take_while(|i| i.repeat.is_none())
            .count();
        let runs = task.inputs.last().and_then(|i| i.repeat).map_or(1, |r| r.1);
        let repeats = task.inputs[once..]
            .iter()
            .all(|i| i.repeat.is_some_and(|r| r.1 == runs));
        assert!(repeats && runs <= MAX_RUNS, "Inputs repeat apart: {task:?}");
        let mut inputs = inputs;
        let again = inputs.split_off(once);
        for (ids, inputs, runs) in [(&ids[..once], inputs, 1), (&ids[once..], again, runs)] {
            if !inputs.is_empty() {
                shim_chain(p, shim, ids, inputs);
                streams.push((shim, channel, ids[0], runs as u8));
            }
        }
    }
    p.block_write(sender, commands_at, &commands);

    // Outputs to the slot, a gather each.
    let mut position = [0; 2];
    let mut runs: Vec<(usize, Part)> = Vec::new();
    let mut written = written.iter();
    for task in &operation.tasks {
        let words: usize = task.outputs.iter().map(|o| o.1).sum();
        let half = task.core / (CORES / 2);
        let column = core_tile(task.core).column;
        // Rows of the core, then of its partner.
        let rows = match task.partner {
            Some(rows) => vec![
                (core_tile(task.core), 0, rows),
                (partner_tile(task.core), rows, task.rows - rows),
            ],
            None => vec![(core_tile(task.core), 0, task.rows)],
        };
        for (index, (tile, first, rows)) in rows.into_iter().enumerate().filter(|r| r.1.2 > 0) {
            let apart = |(step, unit): (usize, usize)| {
                let (step, unit) = (step as u32, unit as u32);
                vec![(1, unit), (step, words as u32 / unit), (unit, 0)]
            };
            let output = BufferDescriptor {
                address: task.local,
                length: (words * rows) as u32,
                dimensions: task.apart.map_or(Vec::new(), apart),
                acquire: lock(core::lock::Y_FULL, -1),
                release: lock(core::lock::Y_FREE, 1),
                ..Default::default()
            };
            p.buffer_descriptor(tile, OUTPUT_BDS[place], &output);
            p.start_dma(tile, Direction::MM2S, 0, OUTPUT_BDS[place], 1, false);
            let side = [Side::East, Side::Own, Side::Own, Side::West][column as usize];
            let channel = (2 * index + task.core % 2) as u8;
            let at = position[half] + first * slot.words[half];
            let gather = BufferDescriptor {
                address: slot.address + 4 * at as u32,
                length: (words * rows) as u32,
                dimensions: rows_of(words, slot.words[half], rows, false),
                release: lock(slot.lock, 1),
                side,
                ..Default::default()
            };
            let (memory, id) = (
                Tile::new(column, 1),
                GATHER_BDS[channel as usize] + place as u8,
            );
            p.buffer_descriptor(memory, id, &gather);
            p.start_dma(memory, Direction::S2MM, channel, id, 1, false);
        }
        // Runs of what goes down, by half, from a word of its rows.
        for &(offset, count, stride) in &task.outputs {
            let end = offset + count * 4;
            assert!(end <= sizes[ARG_POOL as usize], "Past the buffer: {task:?}");
            if *written.next().unwrap() {
                match runs.last_mut() {
                    Some((h, run))
                        if *h == half
                            && run.position + run.words == position[half]
                            && run.offset + run.words * 4 == offset
                            && (run.stride, run.rows, run.lines)
                                == (stride, task.rows, task.lines) =>
                    {
                        run.words += count
                    }
                    _ => runs.push((
                        half,
                        Part {
                            offset,
                            words: count,
                            position: position[half],
                            stride,
                            rows: task.rows,
                            lines: task.lines,
                        },
                    )),
                }
            }
            position[half] += count;
        }
    }

    // Up: the commands, then what goes in each input buffer, or a word.
    let mut packets = vec![BufferDescriptor {
        address: commands_at,
        length: COMMAND_BYTES / 4,
        ..Default::default()
    }];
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
            pieces.push(read(slot, 0, 0, [first, words.min(middle - first), 1]));
        }
        if first + words > middle {
            let start = first.max(middle);
            pieces.push(read(slot, 0, 1, [start - middle, first + words - start, 1]));
        }
        let count = pieces.len();
        for (i, mut piece) in pieces.into_iter().enumerate() {
            piece.continues = i + 1 < count;
            packets.push(piece);
        }
    }
    let first = BROADCAST_BDS + place as u8 * CHAIN;
    chain(p, sender, first, packets);
    p.start_dma(sender, Direction::MM2S, 0, first, 1, false);

    // Down, once all of a half is there: its runs, or a word of it as a
    // receipt if it has none.
    let shim = Tile::new(HALVES[place], 0);
    let quiet: Vec<usize> = (0..2)
        .filter(|&h| slot.writers[h] > 0 && runs.iter().all(|r| r.0 != h))
        .collect();
    let receipt = |h| BufferDescriptor {
        length: 1,
        dimensions: Vec::new(),
        ..read(slot, place, h, [0, 1, 1])
    };
    let mut reads: Vec<_> = quiet.iter().map(|&h| receipt(h)).collect();
    let mut writes = Vec::new();
    if !quiet.is_empty() {
        let receipt = BufferDescriptor {
            length: quiet.len() as u32,
            ..Default::default()
        };
        writes.push((address(ARG_POOL, host.receipt), receipt));
    }
    for (i, &(half, run)) in runs.iter().enumerate() {
        let mut bd = read(slot, place, half, [run.position, run.words, run.rows]);
        // Runs of a half after its first.
        if i > 0 && runs[i - 1].0 == half {
            (bd.acquire, bd.release) = (None, None);
        }
        reads.push(bd);
        let dimensions = match run.lines {
            Some((rows, line)) => {
                assert!(
                    run.words <= MAX_WRAP && rows <= MAX_WRAP,
                    "Rows in lines: {run:?}"
                );
                let [words, stride, rows, line] = [run.words, run.stride / 4, rows, line / 4];
                [(1, words), (stride, rows), (line, 0)]
                    .map(|(s, w)| (s as u32, w as u32))
                    .to_vec()
            }
            None => rows_of(run.words, run.stride / 4, run.rows, true),
        };
        let bd = BufferDescriptor {
            length: (run.words * run.rows) as u32,
            dimensions,
            ..Default::default()
        };
        writes.push((address(ARG_POOL, run.offset), bd));
    }
    let first = WRITER_BDS + place as u8 * CHAIN;
    chain(p, writer, first, reads);
    shim_chain(p, shim, &SHIM_WRITER_BDS, writes);
    p.start_dma(writer, Direction::MM2S, 1, first, 1, false);
    p.start_dma(shim, Direction::S2MM, 0, SHIM_WRITER_BDS[0], 1, true);
    streams
}

#[cfg(test)]
mod tests {
    use super::Part;

    #[test]
    fn crosses() {
        // Columns of 64 words of rows of 2 KiB, as products write them.
        let part = |offset, words, stride, rows| Part {
            offset,
            words,
            position: 0,
            stride,
            rows,
            lines: None,
        };
        let left = part(4096, 64, 2048, 100);
        assert!(!left.crosses(&part(4096 + 256, 64, 2048, 100)));
        assert!(left.crosses(&part(4096 + 128, 64, 2048, 100)));
        assert!(left.crosses(&part(4096 + 256, 64, 1024, 100)));
        assert!(left.crosses(&part(4096 + 256, 64, 0, 1)));
        assert!(!left.crosses(&part(4096 + 100 * 2048, 512, 2048, 2)));
    }
}
