//! Multiplies a bf16 matrix by a bf16 vector on one compute tile and checks
//! the f32 result against the CPU.
//!
//! Usage: gemv [rows] [columns]

use npu::{
    Bf16, BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, HwContextDesc, Memory,
    SyncDirection,
    aie2::{
        Assembler, BufferDescriptor, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, Direction, Lock,
        Partition, Port, Program, Tile,
        isa::{Reg::*, *},
    },
};

/// mlir-aie's DPU kernel opcode for "run a transaction instruction stream".
const OPCODE_TRANSACTION: u64 = 3;
/// Rows of a block: the lanes of an accumulator.
const BLOCK: usize = 16;
/// Columns of a block in one buffer of weights.
const CHUNK: usize = 32;

// Core memory: the vector, double buffered weights, the result.
const X_ADDRESS: u32 = 0x0000;
const W_ADDRESS: [u32; 2] = [0x1000, 0x1400];
const Y_ADDRESS: u32 = 0x2000;

// Locks: free and full, for the vector, weights and result.
const X_FREE: u8 = 0;
const X_FULL: u8 = 1;
const W_FREE: u8 = 2;
const W_FULL: u8 = 3;
const Y_FREE: u8 = 4;
const Y_FULL: u8 = 5;

/// The core: for each block of rows, accumulate products of weight columns
/// and broadcast vector elements, two columns per `vmac`.
fn core_code(columns: usize, blocks: usize) -> Vec<u8> {
    let lock = |id| CORE_LOCAL_LOCKS + id;
    let mut a = Assembler::default();
    let (minus_one, one, mode, shift, zero) = (R(0), R(1), R(2), R(3), R(4));
    let (blocks_left, chunks_left) = (R(5), R(6));
    let (x_start, x, w0, w1, y) = (P(0), P(1), P(2), P(3), P(4));
    let (zeros, acc) = (X(11), Bm(0));
    a.emit(mova(minus_one, -1));
    a.emit(mova(one, 1));
    a.emit(mova(mode, MODE_BF16_ELEMENTWISE));
    a.emit(mova(shift, -16));
    a.emit(mova(zero, 0));
    a.emit(mova(blocks_left, blocks as i32));
    let addresses = [X_ADDRESS, W_ADDRESS[0], W_ADDRESS[1], Y_ADDRESS];
    for (p, address) in [x_start, w0, w1, y].into_iter().zip(addresses) {
        a.emit(movxm(p, CORE_LOCAL_MEMORY + address));
    }
    a.emit(vbcst16(zeros, zero));
    a.emit(acquire(lock(X_FULL), minus_one));
    a.emit(acquire(lock(Y_FREE), minus_one));

    let block_loop = a.label();
    a.bind(block_loop);
    a.emit(vmul(acc, zeros, zeros, mode));
    a.emit(mov(x, x_start));
    a.emit(mova(chunks_left, (columns / CHUNK / 2) as i32));
    let chunk_loop = a.label();
    a.bind(chunk_loop);
    for w in [w0, w1] {
        a.emit(acquire(lock(W_FULL), minus_one));
        for j in 0..CHUNK / 2 {
            // Three register sets in rotation, for the scheduler to overlap.
            let s = (j % 3) as u8;
            let (weights, xs, high) = (X(3 * s), X(3 * s + 1), X(3 * s + 2));
            let (pair, odd) = (R(8 + 2 * s), R(9 + 2 * s));
            a.emit(lda(pair, x, 4 * j as i32));
            a.emit(lshl(odd, pair, shift));
            a.emit(vbcst16(xs, pair));
            a.emit(vbcst16(high, odd));
            a.emit(vmov(W(2 * (3 * s + 1) + 1), W(2 * (3 * s + 2))));
            a.emit(vlda(W(6 * s), w, 64 * j as i32));
            a.emit(vlda(W(6 * s + 1), w, 64 * j as i32 + 32));
            a.emit(vmac(acc, acc, weights, xs, mode));
        }
        a.emit(release(lock(W_FREE), one));
        a.emit(padda(x, (CHUNK * 2) as i32));
    }
    a.emit(add_imm(chunks_left, chunks_left, -1));
    a.emit(jnz(chunks_left, chunk_loop));
    a.emit(vst_acc(Am(0), y, 0));
    a.emit(vst_acc(Am(1), y, 32));
    a.emit(padds(y, 64));
    a.emit(add_imm(blocks_left, blocks_left, -1));
    a.emit(jnz(blocks_left, block_loop));

    a.emit(release(lock(Y_FULL), one));
    a.emit(release(lock(X_FREE), one));
    a.emit(done());
    a.finish().bytes
}

/// Buffer arguments of the run.
const ARG_WEIGHTS: u8 = 0;
const ARG_X: u8 = 1;
const ARG_Y: u8 = 2;

fn program(code: &[u8], columns: usize, blocks: usize) -> Program {
    let (shim, memory, core) = (Tile::new(0, 0), Tile::new(0, 1), Tile::new(0, 2));
    let mut p = Program::default();
    p.load_core(core, code);
    for (direction, channel) in [
        (Direction::S2MM, 0),
        (Direction::S2MM, 1),
        (Direction::MM2S, 0),
    ] {
        p.reset_channel(core, direction, channel);
    }
    for id in 0..16 {
        p.set_lock(core, id, 0);
    }
    p.set_lock(core, X_FREE, 1);
    p.set_lock(core, W_FREE, 2);
    p.set_lock(core, Y_FREE, 1);

    // The vector and the weights up, the result down.
    let x_in = p.shim_dma_port(shim, Direction::MM2S, 0);
    let w_in = p.shim_dma_port(shim, Direction::MM2S, 1);
    let y_out = p.shim_dma_port(shim, Direction::S2MM, 0);
    p.connect(shim, x_in, Port::North(1));
    p.connect(memory, Port::South(1), Port::North(1));
    p.connect(core, Port::South(1), Port::Dma(0));
    p.connect(shim, w_in, Port::North(2));
    p.connect(memory, Port::South(2), Port::North(2));
    p.connect(core, Port::South(2), Port::Dma(1));
    p.connect(core, Port::Dma(0), Port::South(3));
    p.connect(memory, Port::North(3), Port::South(3));
    p.connect(shim, Port::North(3), y_out);

    let lock = |id, value| Some(Lock { id, value });
    let x_bd = BufferDescriptor {
        address: X_ADDRESS,
        length: (columns / 2) as u32,
        acquire: lock(X_FREE, -1),
        release: lock(X_FULL, 1),
        ..Default::default()
    };
    let w_bd = |address, next| BufferDescriptor {
        address,
        length: (BLOCK * CHUNK / 2) as u32,
        acquire: lock(W_FREE, -1),
        release: lock(W_FULL, 1),
        next: Some(next),
        ..Default::default()
    };
    let y_bd = BufferDescriptor {
        address: Y_ADDRESS,
        length: (blocks * BLOCK) as u32,
        acquire: lock(Y_FULL, -1),
        release: lock(Y_FREE, 1),
        ..Default::default()
    };
    p.buffer_descriptor(core, 0, &x_bd);
    p.buffer_descriptor(core, 1, &w_bd(W_ADDRESS[0], 2));
    p.buffer_descriptor(core, 2, &w_bd(W_ADDRESS[1], 1));
    p.buffer_descriptor(core, 3, &y_bd);
    p.start_dma(core, Direction::S2MM, 0, 0, 1, false);
    p.start_dma(core, Direction::S2MM, 1, 1, 1, false);
    p.start_dma(core, Direction::MM2S, 0, 3, 1, false);
    p.enable_core(core);

    let host = |length: usize| BufferDescriptor {
        length: length as u32,
        ..Default::default()
    };
    p.shim_buffer_descriptor(shim, 0, &host(columns / 2), ARG_X);
    p.start_dma(shim, Direction::MM2S, 0, 0, 1, false);
    p.shim_buffer_descriptor(shim, 1, &host(blocks * BLOCK * columns / 2), ARG_WEIGHTS);
    p.start_dma(shim, Direction::MM2S, 1, 1, 1, false);
    p.shim_buffer_descriptor(shim, 2, &host(blocks * BLOCK), ARG_Y);
    p.enable_tokens(shim, Direction::S2MM, 0);
    p.start_dma(shim, Direction::S2MM, 0, 2, 1, true);
    p.wait_dma(0, Direction::S2MM, 0);
    p
}

/// Pseudo-random numbers in [-1, 1).
fn noise(seed: u32) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|a| a.parse::<usize>().unwrap());
    let rows = args.next().unwrap_or(576);
    let columns = args.next().unwrap_or(576);
    assert!(rows.is_multiple_of(BLOCK) && columns.is_multiple_of(2 * CHUNK));
    let blocks = rows / BLOCK;

    let mut random = noise(1);
    let w: Vec<Bf16> = (0..rows * columns)
        .map(|_| Bf16::from_f32(random()))
        .collect();
    let x: Vec<Bf16> = (0..columns).map(|_| Bf16::from_f32(random())).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            let row = &w[r * columns..][..columns];
            let dot = row.iter().zip(&x);
            dot.map(|(a, b)| a.to_f32() as f64 * b.to_f32() as f64)
                .sum::<f64>() as f32
        })
        .collect();
    // Each block of rows, transposed: columns of 16 weights.
    let mut blocked = Vec::with_capacity(w.len());
    for block in 0..blocks {
        for c in 0..columns {
            blocked.extend((0..BLOCK).map(|i| w[(block * BLOCK + i) * columns + c]));
        }
    }

    let code = core_code(columns, blocks);
    let insts: Vec<u8> = (program(&code, columns, blocks).transaction(Partition {
        columns: 1,
        rows: 6,
    }))
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    println!("{rows}x{columns}: {} bytes of core code", code.len());

    let context = npu::Context::init(ContextDesc::default()).expect("NPU");
    let upload = |name, bytes: &[u8], memory| {
        let buffer = context
            .create_buffer(BufferDesc {
                name,
                size: bytes.len() as u64,
                memory,
            })
            .unwrap();
        unsafe {
            buffer
                .data()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
        context
            .sync_buffer(buffer.into(), buffer.size(), SyncDirection::ToDevice)
            .unwrap();
        buffer
    };
    let as_bytes = |v: &[Bf16]| {
        v.iter()
            .flat_map(|b| b.0.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let image = upload("pdi", &npu::amdxdna::pdi::empty(), Memory::Device);
    let instructions = upload("instructions", &insts, Memory::Device);
    let weights = upload("weights", &as_bytes(&blocked), Memory::Shared);
    let x_buffer = upload("x", &as_bytes(&x), Memory::Shared);
    let y_buffer = upload("y", &vec![0; rows * 4], Memory::Shared);

    let hw = context
        .create_hw_context(HwContextDesc {
            name: "gemv",
            num_tiles: context.capabilities().array.core.count as u32,
            priority: Default::default(),
        })
        .unwrap();
    context
        .configure_hw_context(hw, &[ComputeUnitDesc { image, function: 0 }])
        .unwrap();
    let mut registers = Vec::new();
    let push64 = |r: &mut Vec<u32>, value: u64| r.extend([value as u32, (value >> 32) as u32]);
    push64(&mut registers, OPCODE_TRANSACTION);
    push64(&mut registers, instructions.device_address());
    registers.push((insts.len() / 4) as u32);
    for buffer in [weights, x_buffer, y_buffer] {
        push64(&mut registers, buffer.device_address());
    }
    for _ in 0..2 {
        push64(&mut registers, 0);
    }
    let mut encoder = context
        .create_command_encoder(CommandEncoderDesc {
            name: "gemv",
            hw_context: hw,
        })
        .unwrap();

    let y = unsafe { std::slice::from_raw_parts(y_buffer.data() as *const f32, rows) };
    let mut worst = 0f32;
    for run in 0..3 {
        encoder.start();
        encoder.dispatch(0, &registers, &[instructions, weights, x_buffer, y_buffer]);
        let start = std::time::Instant::now();
        let sync_point = context.submit(&mut encoder).unwrap();
        assert!(context.wait_for(&sync_point, 5000).unwrap(), "Timed out");
        let elapsed = start.elapsed();
        context
            .sync_buffer(y_buffer.into(), y_buffer.size(), SyncDirection::FromDevice)
            .unwrap();
        worst = (y.iter().zip(&expected))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let rate = (blocked.len() * 2) as f64 / elapsed.as_secs_f64() / 1e9;
        println!(
            "run {run}: {elapsed:?} ({rate:.2} GB/s of weights), y[0..4] = {:?}, expected {:?}, worst error {worst}",
            &y[..4],
            &expected[..4]
        );
    }

    context.destroy_command_encoder(&mut encoder);
    context.destroy_hw_context(hw);
    for buffer in [weights, x_buffer, y_buffer, instructions, image] {
        context.destroy_buffer(buffer);
    }
    if worst > 1e-3 {
        std::process::exit(1);
    }
}
