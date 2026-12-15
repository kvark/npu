//! Multiplies a `bf16` matrix by a vector on the NPU, checks the result
//! against the CPU and times it.
//!
//! Usage: gemv [rows] [columns]

use std::time::Instant;

use npu::{Bf16, DType, Graph, Session, SessionDesc, TensorType};

const RUNS: u32 = 1000;

/// Pseudo-random numbers in [-1, 1).
fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..count).map(|_| next()).collect()
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|a| a.parse::<usize>().expect("a number"));
    let rows = args.next().unwrap_or(576);
    let columns = args.next().unwrap_or(576);
    let device = match npu::device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("No NPU: {e}");
            std::process::exit(1);
        }
    };

    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, columns]));
    let w = g.parameter("w", TensorType::new(&[rows, columns], DType::BF16));
    let y = g.matmul_bt(x, w);
    g.set_outputs(&[y]);

    let w: Vec<Bf16> = (noise(rows * columns, 1).into_iter())
        .map(Bf16::from_f32)
        .collect();
    let x = noise(columns, 2);
    // On the NPU, even where the CPU would be faster.
    let desc = SessionDesc {
        cpu_weight: f32::INFINITY,
        ..SessionDesc::default()
    };
    let mut npu = Session::with_desc(g.clone(), &desc);
    let mut cpu = Session::new_cpu(g);
    if let Some((_, why)) = npu.cpu_operations().first() {
        eprintln!("{} can't multiply {rows}x{columns}: {why}", device.name);
        std::process::exit(1);
    }
    for session in [&mut npu, &mut cpu] {
        session.set("w", &w);
        session.set("x", &x);
    }
    // The first run may prepare the device for the graph.
    let start = Instant::now();
    npu.run();
    let first = start.elapsed();
    cpu.run();

    let (a, b) = (npu.output::<f32>(0), cpu.output::<f32>(0));
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let error = a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let time = |session: &mut Session| {
        let start = Instant::now();
        for _ in 0..RUNS {
            session.run();
        }
        start.elapsed() / RUNS
    };
    let (on_npu, on_cpu) = (time(&mut npu), time(&mut cpu));
    println!("{rows}x{columns} on {}", device.name);
    println!("  off by {:.1e} of the scale of the result", error / scale);
    println!("  {on_npu:.1?} per run, {first:.1?} the first time (the CPU: {on_cpu:.1?})");
}
