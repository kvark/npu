//! Runs mlir-aie's `vector_scalar_add` design: adds one to 1024 integers.
//!
//! Usage: add_one <main.pdi> <insts.bin>
//! (both produced by compiling `programming_examples/basic/vector_scalar_add`).

use npu::{
    BufferDesc, CommandEncoderDesc, ComputeUnitDesc, ContextDesc, HwContextDesc, Memory,
    SyncDirection,
};

const COUNT: usize = 1024;
/// mlir-aie's DPU kernel opcode for "run a transaction instruction stream".
const OPCODE_TRANSACTION: u64 = 3;

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(pdi_path), Some(insts_path)) = (args.next(), args.next()) else {
        eprintln!("Usage: add_one <main.pdi> <insts.bin>");
        std::process::exit(2);
    };
    let pdi = std::fs::read(pdi_path).expect("read PDI");
    let insts = std::fs::read(insts_path).expect("read instructions");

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
