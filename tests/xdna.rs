//! The NPU against the CPU reference. Needs an XDNA NPU.

use npu::{Bf16, DType, Graph, Session, TensorType};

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

/// Sessions take the whole NPU, so tests take turns.
static NPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs a graph on the NPU and the CPU, with random inputs and parameters,
/// and compares outputs relative to their largest value.
fn compare(g: Graph, tolerance: f32) {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut npu = Session::new(g.clone());
    assert!(npu.has_npu(), "No NPU");
    let mut cpu = Session::new_cpu(g);
    for (seed, node) in cpu.graph().clone().nodes().iter().enumerate() {
        let (npu::Op::Input { name } | npu::Op::Parameter { name }) = &node.op else {
            continue;
        };
        let values = noise(node.ty.num_elements(), seed as u32 + 1);
        match node.ty.dtype {
            DType::F32 => {
                npu.set(name, &values);
                cpu.set(name, &values);
            }
            DType::BF16 => {
                let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                npu.set(name, &values);
                cpu.set(name, &values);
            }
            DType::U32 => unimplemented!(),
        }
    }
    for _ in 0..2 {
        npu.run();
        cpu.run();
        for index in 0..cpu.graph().outputs().len() {
            let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
                / scale;
            assert!(worst <= tolerance, "Output {index} is off by {worst}");
        }
    }
}

#[test]
fn matrix_vector() {
    for (rows, columns, tokens) in [(16, 64, 1), (576, 576, 1), (1536, 576, 2), (576, 1536, 1)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, columns]));
        let w = g.parameter("w", TensorType::new(&[rows, columns], DType::BF16));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        compare(g, 1e-4);
    }
}

#[test]
fn segments() {
    // NPU, CPU, NPU, with two products in one segment.
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 576]));
    let w1 = g.parameter("w1", TensorType::new(&[192, 576], DType::BF16));
    let w2 = g.parameter("w2", TensorType::new(&[576, 576], DType::BF16));
    let w3 = g.parameter("w3", TensorType::new(&[64, 576], DType::BF16));
    let a = g.matmul_bt(x, w1);
    let b = g.matmul_bt(x, w2);
    let c = g.silu(b);
    let d = g.matmul_bt(c, w3);
    g.set_outputs(&[a, d]);
    compare(g, 1e-4);
}
