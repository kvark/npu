//! The Intel NPU against the CPU reference. Needs an Intel NPU 4, but on
//! machines without one, the tests pass vacuously.

#![cfg(target_os = "linux")]

use npu::{Bf16, DType, Graph, Session, SessionDesc, TensorType, Unary};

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

/// Sessions take turns on the NPU.
static NPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A session of `g` on an Intel NPU, or none without one.
fn on_npu(g: Graph, bf16_activations: bool) -> Option<Session> {
    if !npu::device().is_ok_and(|device| device.driver == "intel_vpu") {
        eprintln!("Skipping: no Intel NPU");
        return None;
    }
    let desc = SessionDesc {
        bf16_activations,
        ..SessionDesc::default()
    };
    let session = Session::with_desc(g, &desc);
    assert!(session.has_npu(), "No NPU");
    Some(session)
}

/// Runs `g` on the NPU and the CPU, where `cpu_nodes` operations stay on the
/// CPU either way, twice, and compares the outputs relative to their scale.
fn compare(g: Graph, cpu_nodes: usize, bf16_activations: bool, tolerance: f32) {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut npu) = on_npu(g.clone(), bf16_activations) else {
        return;
    };
    let operations = npu.cpu_operations();
    assert_eq!(
        npu.cpu_nodes(),
        cpu_nodes,
        "Operations on the CPU: {operations:?}"
    );
    let mut cpu = Session::new_cpu(g);
    let nodes = cpu.graph().nodes().to_vec();
    for (seed, node) in nodes.iter().enumerate() {
        let npu::Op::Parameter { name } = &node.op else {
            continue;
        };
        let values = noise(node.ty.num_elements(), seed as u32 + 1);
        match node.ty.dtype {
            DType::F32 => {
                npu.set(name, &values);
                cpu.set(name, &values);
            }
            DType::Q8 => {
                let bytes = npu::quantize_q8(&values, *node.ty.shape.last().unwrap());
                npu.set_bytes(name, &bytes);
                cpu.set_bytes(name, &bytes);
            }
            _ => {
                let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                npu.set(name, &values);
                cpu.set(name, &values);
            }
        }
    }
    for run in 0..2 {
        for (seed, node) in nodes.iter().enumerate() {
            let npu::Op::Input { name } = &node.op else {
                continue;
            };
            let values = noise(node.ty.num_elements(), (seed + 1000 * run) as u32 + 1);
            npu.set(name, &values);
            cpu.set(name, &values);
        }
        npu.run();
        cpu.run();
        for index in 0..cpu.graph().outputs().len() {
            let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let errors = a.iter().zip(b).map(|(a, b)| (a - b).abs() / scale);
            let (at, worst) =
                errors.enumerate().fold(
                    (0, 0.0),
                    |m, (i, e)| if e > m.1 || e.is_nan() { (i, e) } else { m },
                );
            assert!(
                worst <= tolerance,
                "Output {index} of run {run} is off by {worst} at {at}: {} instead of {}",
                a[at],
                b[at]
            );
        }
    }
}

/// Products by weights of each type, transposed or not, of shapes that do
/// and do not fill chunks of 16 channels, in both precisions of activations.
/// Weights in `f32` round to `bf16`.
#[test]
fn products() {
    let shapes = [
        [1, 64, 32],
        [7, 576, 1536],
        [130, 1536, 100],
        [1, 2048, 8200],
    ];
    for [m, k, n] in shapes {
        for (dtype, transposed) in [(DType::BF16, true), (DType::F32, false), (DType::Q8, true)] {
            for bf16_activations in [false, true] {
                let mut g = Graph::new();
                let x = g.input("x", TensorType::f32(&[m, k]));
                let shape = if transposed { [n, k] } else { [k, n] };
                let w = g.parameter("w", TensorType::new(&shape, dtype));
                let y = if transposed {
                    g.matmul_bt(x, w)
                } else {
                    g.matmul(x, w)
                };
                g.set_outputs(&[y]);
                let rounded = bf16_activations || dtype == DType::F32;
                let tolerance = if rounded { 1e-2 } else { 1e-4 };
                compare(g, 0, bf16_activations, tolerance);
            }
        }
    }
}

/// A block of a transformer's MLP: products on the NPU, in one segment
/// where they share their input, the rest on the CPU.
#[test]
fn mlp() {
    let (t, d, h) = (33, 576, 1536);
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[t, d]));
    let norm = g.parameter("norm", TensorType::f32(&[d]));
    let gate = g.parameter("gate", TensorType::new(&[h, d], DType::BF16));
    let up = g.parameter("up", TensorType::new(&[h, d], DType::BF16));
    let down = g.parameter("down", TensorType::new(&[d, h], DType::Q8));
    let n = g.rms_norm(x, norm, 1e-5);
    let a = g.matmul_bt(n, gate);
    let b = g.matmul_bt(n, up);
    let a = g.unary(Unary::Silu, a);
    let c = g.mul(a, b);
    let y = g.matmul_bt(c, down);
    let y = g.add(x, y);
    g.set_outputs(&[y]);
    for bf16_activations in [false, true] {
        let tolerance = if bf16_activations { 1e-2 } else { 1e-4 };
        compare(g.clone(), 4, bf16_activations, tolerance);
    }
}

/// Products of activations the NPU made: in one inference if they are
/// rounded, else in two, the host splitting them between.
#[test]
fn chained() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[20, 128]));
    let a = g.parameter("a", TensorType::new(&[256, 128], DType::BF16));
    let b = g.parameter("b", TensorType::new(&[64, 256], DType::BF16));
    let y = g.matmul_bt(x, a);
    let z = g.matmul_bt(y, b);
    g.set_outputs(&[z]);
    compare(g.clone(), 0, true, 2e-2);
    compare(g, 0, false, 1e-4);
}

/// Sums and products of values between products of `bf16` activations, on
/// a SHAVE core in `f32`: of many chunks and of a few values. In parts, the
/// host splits activations between, so it takes them.
#[test]
fn elementwise() {
    for [m, k, n] in [[130, 256, 1536], [3, 64, 112]] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[m, k]));
        let r = g.input("r", TensorType::f32(&[m, n]));
        let s = g.input("s", TensorType::f32(&[m, n]));
        let w = g.parameter("w", TensorType::new(&[n, k], DType::BF16));
        let v = g.parameter("v", TensorType::new(&[k, n], DType::BF16));
        let y = g.matmul_bt(x, w);
        let y = g.add(y, r);
        let y = g.mul(y, s);
        let z = g.matmul_bt(y, v);
        g.set_outputs(&[y, z]);
        compare(g.clone(), 0, true, 2e-2);
        compare(g, 2, false, 1e-4);
    }
}

/// Operations the NPU does not take say why.
#[test]
fn refusals() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[3, 40]));
    let w = g.parameter("w", TensorType::new(&[64, 40], DType::BF16));
    let y = g.matmul_bt(x, w);
    let z = g.unary(Unary::Silu, y);
    g.set_outputs(&[z]);
    let Some(session) = on_npu(g, false) else {
        return;
    };
    let refusals = [
        (y, "40 columns, not a multiple of 16 up to 4096".to_string()),
        (z, "no NPU kernel".to_string()),
    ];
    assert_eq!(session.cpu_operations(), refusals);
}
