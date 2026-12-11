//! Exchanges a vector between eight cores for many rounds, on chip, in one
//! transaction. In a round, every core makes its slice of the vector from
//! the next core's slice of the last vector, plus one.
//!
//! Each core sends its slice down to the memory tile of its column. Memory
//! tiles 0 and 1 gather theirs in memory tile 1, and 2 and 3 in memory tile
//! 2, neighbors writing each other's memory. Memory tile 1 then sends both
//! halves up to every core, along the lower row of cores, and down to the
//! host to check. Cores take vectors in two buffers in turn, by one
//! descriptor of any length that ends with the packet.

use npu::{
    CommandEncoderDesc, ComputeUnitDesc, ContextDesc, HwContextDesc, Memory, SyncDirection,
    aie2::{
        Assembler, BufferDescriptor, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, Direction, Lock,
        Partition, Port, Program, Side, Tile,
        isa::{Reg::*, *},
    },
};

const COLUMNS: u8 = 4;
const CORES: usize = 2 * COLUMNS as usize;
const PARTITION: Partition = Partition {
    columns: COLUMNS,
    rows: 6,
};
/// Core memory: two buffers of vectors, then the core's slice.
const VECTORS: [u32; 2] = [0x1000, 0x5000];
const SLICE: u32 = 0x9000;
/// Core locks.
const X_FREE: u8 = 0;
const X_FULL: u8 = 1;
const Y_FREE: u8 = 2;
const Y_FULL: u8 = 3;
/// Locks of the memory tiles that hold halves of the vector, counting the
/// slices of a half.
const HALF_FREE: u8 = 0;
const HALF_FULL: u8 = 1;
const ROUNDS: usize = 201;

fn core_tile(index: usize) -> Tile {
    Tile::new(index as u8 / 2, 2 + index as u8 % 2)
}

/// Core `index`: sends its slice, already in memory, then makes each next
/// one.
fn core_code(index: usize, slice: usize, rounds: usize) -> Vec<u8> {
    assert!(slice.is_multiple_of(16) && slice <= 256);
    let lock = |id| CORE_LOCAL_LOCKS + id;
    let next = ((index + 1) % CORES * slice * 4) as u32;
    let mut a = Assembler::default();
    a.emit(mova(R(0), -1));
    a.emit(mova(R(1), 1));
    a.emit(mova(R(2), rounds as i32));
    a.emit(vbcst32(X(2), R(0)));
    a.emit(movxm(P(0), CORE_LOCAL_MEMORY + VECTORS[0] + next));
    a.emit(movxm(P(2), CORE_LOCAL_MEMORY + VECTORS[1] + next));
    a.emit(movxm(P(1), CORE_LOCAL_MEMORY + SLICE));
    a.emit(release(lock(Y_FULL), R(1)));
    let (top, end) = (a.label(), a.label());
    a.bind(top);
    for vector in [P(0), P(2)] {
        a.emit(acquire(lock(X_FULL), R(0)));
        a.emit(acquire(lock(Y_FREE), R(0)));
        for offset in (0..slice as i32 * 4).step_by(64) {
            a.emit(vlda(W(0), vector, offset));
            a.emit(vlda(W(1), vector, offset + 32));
            a.emit(vsub32(X(1), X(0), X(2)));
            a.emit(vst(W(2), P(1), offset));
            a.emit(vst(W(3), P(1), offset + 32));
        }
        a.emit(release(lock(X_FREE), R(1)));
        a.emit(release(lock(Y_FULL), R(1)));
        a.emit(add_imm(R(2), R(2), -1));
        a.emit(jz(R(2), end));
    }
    a.emit(jump(top));
    a.bind(end);
    a.emit(done());
    a.finish().bytes
}

/// Routes of the gather and the broadcast.
fn routes(p: &mut Program) {
    for column in 0..COLUMNS {
        let [memory, low, high] = [1, 2, 3].map(|row| Tile::new(column, row));
        p.connect(low, Port::Dma(0), Port::South(0));
        p.connect(memory, Port::North(0), Port::Dma(0));
        p.connect(high, Port::Dma(0), Port::South(1));
        p.connect(low, Port::North(1), Port::South(1));
        p.connect(memory, Port::North(1), Port::Dma(1));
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
    p.connect(memory, Port::Dma(0), Port::South(2));
    let output = p.shim_dma_port(shim, Direction::S2MM, 0);
    p.connect(shim, Port::North(2), output);
}

/// The transaction of `rounds`, writing every vector to `output`.
fn program(codes: &[Vec<u8>], slice: usize, rounds: usize, output: u64) -> Program {
    let mut p = Program::default();
    let length = |words: usize| words as u32;
    let lock = |id, value| Some(Lock { id, value });
    let memories = (0..COLUMNS).map(|column| Tile::new(column, 1));
    let shim = Tile::new(1, 0);
    // Channels stop before locks change, which runs start after.
    for index in 0..CORES {
        p.reset_channel(core_tile(index), Direction::S2MM, 1);
        p.reset_channel(core_tile(index), Direction::MM2S, 0);
    }
    for memory in memories.clone() {
        p.reset_channel(memory, Direction::S2MM, 0);
        p.reset_channel(memory, Direction::S2MM, 1);
        p.reset_channel(memory, Direction::MM2S, 0);
    }
    for index in 0..CORES {
        for (id, value) in [(X_FREE, 2), (X_FULL, 0), (Y_FREE, 0), (Y_FULL, 0)] {
            p.set_lock(core_tile(index), id, value);
        }
    }
    for column in [1, 2] {
        p.set_lock(Tile::new(column, 1), HALF_FREE, 4);
        p.set_lock(Tile::new(column, 1), HALF_FULL, 0);
    }
    routes(&mut p);

    // The host takes every vector, from the first.
    let host = BufferDescriptor {
        length: length((rounds + 1) * CORES * slice),
        ..Default::default()
    };
    p.shim_buffer_descriptor_at(shim, 0, &host, output);
    p.enable_tokens(shim, Direction::S2MM, 0);
    p.start_dma(shim, Direction::S2MM, 0, 0, 1, true);
    // Slices in from each core, and halves out from memory tile 1.
    for (column, memory) in memories.enumerate() {
        let side = [Side::East, Side::Own, Side::Own, Side::West][column];
        for row in 0..2 {
            let id = 24 * row as u8;
            let bd = BufferDescriptor {
                address: ((2 * (column % 2) + row) * slice * 4) as u32,
                length: length(slice),
                acquire: lock(HALF_FREE, -1),
                release: lock(HALF_FULL, 1),
                next: Some(id),
                side,
                ..Default::default()
            };
            p.buffer_descriptor(memory, id, &bd);
            p.start_dma(memory, Direction::S2MM, row as u8, id, 1, false);
        }
    }
    // Both halves in one packet.
    let half = |side, next| BufferDescriptor {
        length: length(4 * slice),
        acquire: lock(HALF_FULL, -4),
        release: lock(HALF_FREE, 4),
        next: Some(next),
        side,
        continues: side == Side::Own,
        ..Default::default()
    };
    let memory = Tile::new(1, 1);
    p.buffer_descriptor(memory, 1, &half(Side::Own, 2));
    p.buffer_descriptor(memory, 2, &half(Side::East, 1));
    p.start_dma(memory, Direction::MM2S, 0, 1, 1, false);
    // Cores: every vector in, their slice out.
    let room = VECTORS[1] - VECTORS[0];
    assert!(room >= 4 * length(CORES * slice) && rounds < 255);
    for (index, code) in codes.iter().enumerate() {
        let tile = core_tile(index);
        p.load_core(tile, code);
        let first: Vec<u32> = (0..slice).map(|k| (index * slice + k) as u32).collect();
        p.block_write(tile, SLICE, &first);
        p.finish_on_tlast(tile, 1);
        let x = BufferDescriptor {
            address: VECTORS[0],
            length: room / 4,
            acquire: lock(X_FREE, -1),
            release: lock(X_FULL, 1),
            iteration: Some((room / 4, 2)),
            ..Default::default()
        };
        let y = BufferDescriptor {
            address: SLICE,
            length: length(slice),
            acquire: lock(Y_FULL, -1),
            release: lock(Y_FREE, 1),
            next: Some(1),
            ..Default::default()
        };
        p.buffer_descriptor(tile, 0, &x);
        p.buffer_descriptor(tile, 1, &y);
        p.start_dma(tile, Direction::S2MM, 1, 0, rounds as u8 + 1, false);
        p.start_dma(tile, Direction::MM2S, 0, 1, 1, false);
    }
    for index in 0..CORES {
        p.enable_core(core_tile(index));
    }
    p.wait_dma(shim.column, Direction::S2MM, 0);
    p
}

fn main() {
    let context = npu::Context::init(ContextDesc::default()).expect("NPU");
    let image = context.upload("pdi", Memory::Device, &npu::amdxdna::pdi::empty());
    let image = image.unwrap();
    let hw = context
        .create_hw_context(HwContextDesc {
            name: "exchange",
            num_tiles: COLUMNS as u32 * 4,
            priority: Default::default(),
        })
        .unwrap();
    context
        .configure_hw_context(hw, &[ComputeUnitDesc { image, function: 0 }])
        .unwrap();
    let mut encoder = context
        .create_command_encoder(CommandEncoderDesc {
            name: "exchange",
            hw_context: hw,
        })
        .unwrap();

    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let (slices, rounds) = match args[..] {
        [slice, rounds] => (vec![slice], vec![rounds]),
        _ => (vec![16, 64, 256], vec![1, ROUNDS]),
    };
    for slice in slices {
        let length = CORES * slice;
        // The best time of a few runs, in microseconds.
        let times = rounds.iter().map(|&rounds| {
            let codes: Vec<_> = (0..CORES).map(|i| core_code(i, slice, rounds)).collect();
            let output = vec![0u32; (rounds + 1) * length];
            let output = context.upload("output", Memory::Shared, &output).unwrap();
            let program = program(&codes, slice, rounds, output.device_address());
            let words = program.transaction(PARTITION);
            let instructions = context.upload("instructions", Memory::Device, &words);
            let instructions = instructions.unwrap();
            let best = (0..5)
                .map(|_| {
                    encoder.start();
                    encoder.transaction(instructions, words.len() as u32, &[output]);
                    let start = std::time::Instant::now();
                    let sync_point = context.submit(&mut encoder).unwrap();
                    assert!(context.wait_for(&sync_point, 5000).unwrap(), "Timed out");
                    start.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min);
            context
                .sync_buffer(output.into(), output.size(), SyncDirection::FromDevice)
                .unwrap();
            let count = (rounds + 1) * length;
            let got = unsafe { std::slice::from_raw_parts(output.data() as *const u32, count) };
            for (round, vector) in got.chunks(length).enumerate() {
                for (j, &value) in vector.iter().enumerate() {
                    let expected = ((j + round * slice) % length + round) as u32;
                    assert_eq!(value, expected, "Round {round}, value {j}");
                }
            }
            context.destroy_buffer(instructions);
            context.destroy_buffer(output);
            (rounds, best)
        });
        let times: Vec<_> = times.collect();
        for &(rounds, best) in &times {
            println!("{slice} values per core, {rounds} rounds: {best:.0} us");
        }
        if let [(one, first), (many, last)] = times[..] {
            let each = (last - first) / (many - one) as f64;
            println!("{slice} values per core: {each:.2} us per round");
        }
    }
}
