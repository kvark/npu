//! Adds one to 1024 integers on one compute tile. Everything is generated
//! here: the core's machine code, the array configuration and the data
//! movement.

use npu::{
    BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, HwContextDesc, Memory,
    SyncDirection,
    aie2::{
        Assembler, BufferDescriptor, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, Direction, Lock,
        Partition, Port, Program, Tile,
        isa::{Reg::*, *},
    },
};

const COUNT: usize = 1024;
const CHUNK: usize = 32;
/// Double buffers in core memory: input, then output.
const BUFFERS: [[u32; 2]; 2] = [[32768, 49152], [1024, 16384]];
/// mlir-aie's DPU kernel opcode for "run a transaction instruction stream".
const OPCODE_TRANSACTION: u64 = 3;

/// The core: wait for a chunk of input and room for output, add one to each
/// integer, hand both buffers back.
fn core_code() -> Vec<u8> {
    let lock = |id| CORE_LOCAL_LOCKS + id;
    let mut a = Assembler::default();
    a.emit(mova(R(0), -1));
    a.emit(mova(R(1), 1));
    a.emit(mova(R(2), (COUNT / CHUNK / 2) as i32));
    for (i, &address) in BUFFERS.as_flattened().iter().enumerate() {
        a.emit(movxm(P(i as u8), CORE_LOCAL_MEMORY + address));
    }
    let top = a.label();
    a.bind(top);
    for (input, output) in [(P(0), P(2)), (P(1), P(3))] {
        a.emit(acquire(lock(3), R(0)));
        a.emit(acquire(lock(0), R(0)));
        for i in 0..CHUNK as u8 {
            let value = R(4 + i % 16);
            a.emit(lda(value, input, 4 * i as i32));
            a.emit(add_imm(value, value, 1));
            a.emit(st(value, output, 4 * i as i32));
        }
        a.emit(release(lock(2), R(1)));
        a.emit(release(lock(1), R(1)));
    }
    a.emit(add_imm(R(2), R(2), -1));
    a.emit(jnz(R(2), top));
    a.emit(done());
    a.finish().bytes
}

fn program(code: &[u8]) -> Program {
    let (shim, memory, core) = (Tile::new(0, 0), Tile::new(0, 1), Tile::new(0, 2));
    let mut p = Program::default();
    p.load_core(core, code);
    p.reset_channel(core, Direction::S2MM, 0);
    p.reset_channel(core, Direction::MM2S, 0);
    for id in 0..16 {
        p.set_lock(core, id, 0);
    }
    p.set_lock(core, 0, 2);
    p.set_lock(core, 2, 2);
    // Host to core and back, through the memory tile.
    let input = p.shim_dma_port(shim, Direction::MM2S, 0);
    p.connect(shim, input, Port::North(1));
    p.connect(memory, Port::South(1), Port::North(1));
    p.connect(core, Port::South(1), Port::Dma(0));
    p.connect(core, Port::Dma(0), Port::South(3));
    p.connect(memory, Port::North(3), Port::South(3));
    let output = p.shim_dma_port(shim, Direction::S2MM, 0);
    p.connect(shim, Port::North(3), output);
    // Double buffers in core memory.
    let lock = |id, value| Some(Lock { id, value });
    let chunk = |address, acquire, release, next| BufferDescriptor {
        address,
        length: CHUNK as u32,
        acquire: lock(acquire, -1),
        release: lock(release, 1),
        next: Some(next),
        ..Default::default()
    };
    let [[in0, in1], [out0, out1]] = BUFFERS;
    p.buffer_descriptor(core, 0, &chunk(in0, 2, 3, 1));
    p.buffer_descriptor(core, 1, &chunk(in1, 2, 3, 0));
    p.buffer_descriptor(core, 2, &chunk(out0, 1, 0, 3));
    p.buffer_descriptor(core, 3, &chunk(out1, 1, 0, 2));
    p.start_dma(core, Direction::S2MM, 0, 0, 1, false);
    p.start_dma(core, Direction::MM2S, 0, 2, 1, false);
    p.enable_core(core);
    // The run: stream the input buffer in and the output buffer out.
    let whole = BufferDescriptor {
        length: COUNT as u32,
        ..Default::default()
    };
    p.shim_buffer_descriptor(shim, 0, &whole, 0);
    p.start_dma(shim, Direction::MM2S, 0, 0, 1, false);
    p.shim_buffer_descriptor(shim, 1, &whole, 1);
    p.enable_tokens(shim, Direction::S2MM, 0);
    p.start_dma(shim, Direction::S2MM, 0, 1, 1, true);
    p.wait_dma(0, Direction::S2MM, 0);
    p
}

fn main() {
    let code = core_code();
    let pdi = npu::amdxdna::pdi::empty();
    let partition = Partition {
        columns: 1,
        rows: 6,
    };
    let insts: Vec<u8> = (program(&code).transaction(partition).into_iter())
        .flat_map(u32::to_le_bytes)
        .collect();

    let context = npu::Context::init(ContextDesc::default()).expect("NPU");
    let tiles_per_column = context.capabilities().array.core.count as u32;

    let upload = |name, bytes: &[u8]| {
        let buffer = context
            .create_buffer(BufferDesc {
                name,
                size: bytes.len() as u64,
                memory: Memory::Device,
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
    let image = upload("pdi", &pdi);
    let instructions = upload("instructions", &insts);

    let hw = context
        .create_hw_context(HwContextDesc {
            name: "add_one",
            num_tiles: tiles_per_column,
            priority: Default::default(),
        })
        .unwrap();
    context
        .configure_hw_context(hw, &[ComputeUnitDesc { image, function: 0 }])
        .unwrap();

    let io_desc = |name| BufferDesc {
        name,
        size: (COUNT * size_of::<i32>()) as u64,
        memory: Memory::Shared,
    };
    let input = context.create_buffer(io_desc("input")).unwrap();
    let output = context.create_buffer(io_desc("output")).unwrap();
    let input_data = unsafe { std::slice::from_raw_parts_mut(input.data() as *mut i32, COUNT) };
    let output_data = unsafe { std::slice::from_raw_parts_mut(output.data() as *mut i32, COUNT) };
    for (i, value) in input_data.iter_mut().enumerate() {
        *value = i as i32 + 1;
    }
    output_data.fill(0);
    for buffer in [input, output] {
        context
            .sync_buffer(buffer.into(), buffer.size(), SyncDirection::ToDevice)
            .unwrap();
    }

    // Register map of the "MLIR_AIE" kernel: opcode: u64, instr: u64,
    // ninstr: u32, then five buffer addresses (bo0..bo4).
    let mut registers = Vec::new();
    let push64 = |r: &mut Vec<u32>, value: u64| r.extend([value as u32, (value >> 32) as u32]);
    push64(&mut registers, OPCODE_TRANSACTION);
    push64(&mut registers, instructions.device_address());
    registers.push((insts.len() / 4) as u32);
    push64(&mut registers, input.device_address());
    push64(&mut registers, output.device_address());
    for _ in 0..3 {
        push64(&mut registers, 0);
    }

    let mut encoder = context
        .create_command_encoder(CommandEncoderDesc {
            name: "add_one",
            hw_context: hw,
        })
        .unwrap();
    let mut wrong = 0;
    for run in 0..3 {
        output_data.fill(0);
        context
            .sync_buffer(output.into(), output.size(), SyncDirection::ToDevice)
            .unwrap();
        encoder.start();
        encoder.dispatch(0, &registers, &[instructions, input, output]);
        let start = std::time::Instant::now();
        let sync_point = context.submit(&mut encoder).unwrap();
        match context.wait_for(&sync_point, 5000) {
            Ok(true) => {}
            Ok(false) => panic!("Timed out"),
            Err(e) => panic!("Failed: {e}"),
        }
        let elapsed = start.elapsed();
        context
            .sync_buffer(output.into(), output.size(), SyncDirection::FromDevice)
            .unwrap();
        wrong = (0..COUNT)
            .filter(|&i| output_data[i] != input_data[i] + 1)
            .count();
        println!(
            "run {run}: {elapsed:?}, output[0..8] = {:?}, mismatches: {wrong}/{COUNT}",
            &output_data[..8]
        );
    }

    context.destroy_command_encoder(&mut encoder);
    context.destroy_hw_context(hw);
    for buffer in [input, output, instructions, image] {
        context.destroy_buffer(buffer);
    }
    if wrong != 0 {
        std::process::exit(1);
    }
}
