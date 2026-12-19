//! The NPU against the CPU reference. Needs an XDNA NPU, but on CI
//! machines, which have none, the tests pass vacuously.

#![cfg(target_os = "linux")]

mod common;

use npu::{Bf16, DType, Fallback, Graph, Session, SessionDesc, TensorType, Unary};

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

/// A session of `g` on the NPU, all that it takes however small, or none
/// on CI machines and those of another NPU.
fn on_npu(g: Graph, desc: &SessionDesc) -> Option<Session> {
    if npu::device().is_ok_and(|device| device.driver == "intel_vpu") {
        eprintln!("Skipping: an Intel NPU");
        return None;
    }
    let desc = SessionDesc {
        cpu_weight: f32::INFINITY,
        ..desc.clone()
    };
    let session = Session::with_desc(g, &desc);
    if !session.has_npu() && std::env::var_os("CI").is_some() {
        eprintln!("Skipping: no NPU");
        return None;
    }
    assert!(session.has_npu(), "No NPU");
    Some(session)
}

/// Runs `g` on the NPU and the CPU, where `cpu_nodes` operations stay on the
/// CPU either way, and compares the outputs relative to their scale.
fn compare(g: Graph, cpu_nodes: usize, tolerance: f32) {
    compare_at(g, cpu_nodes, tolerance, &[0, 0]);
}

/// Like [`compare`], for a run at each position: `u32` inputs hold it, and
/// the others are random again.
fn compare_at(g: Graph, cpu_nodes: usize, tolerance: f32, positions: &[u32]) {
    compare_with(g, &SessionDesc::default(), cpu_nodes, tolerance, positions);
}

/// Like [`compare_at`], for a session of `desc`.
fn compare_with(g: Graph, desc: &SessionDesc, cpu_nodes: usize, tolerance: f32, positions: &[u32]) {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut npu) = on_npu(g.clone(), desc) else {
        return;
    };
    // GEMMs on AIE2P take no norm or bias, yet, and AIE2 takes no 4-bit
    // weights or GELU: theirs go to the CPU on top.
    let operations = npu.cpu_operations();
    let by_arch = [
        "GEMMs on AIE2P take no norm",
        "GEMMs on AIE2P take no bias",
        "4-bit weights on AIE2",
        "GELU on AIE2P alone",
    ];
    let refused = (operations.iter())
        .filter(|(_, why)| matches!(why, Fallback::Refused(why) if by_arch.contains(&why.as_str())))
        .count();
    assert_eq!(
        npu.cpu_nodes() - refused,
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
            DType::Q4 => {
                let bytes = npu::quantize_q4(&values, *node.ty.shape.last().unwrap());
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
    for (run, &position) in positions.iter().enumerate() {
        for (seed, node) in nodes.iter().enumerate() {
            let npu::Op::Input { name } = &node.op else {
                continue;
            };
            let count = node.ty.num_elements();
            match node.ty.dtype {
                DType::U32 => {
                    npu.set(name, &vec![position; count]);
                    cpu.set(name, &vec![position; count]);
                }
                DType::BF16 => {
                    let values: Vec<Bf16> = noise(count, (seed + 1000 * run) as u32 + 1)
                        .into_iter()
                        .map(Bf16::from_f32)
                        .collect();
                    npu.set(name, &values);
                    cpu.set(name, &values);
                }
                _ => {
                    let values = noise(count, (seed + 1000 * run) as u32 + 1);
                    npu.set(name, &values);
                    cpu.set(name, &values);
                }
            }
        }
        npu.run();
        cpu.run();
        for (index, &out_id) in cpu.graph().outputs().iter().enumerate() {
            let (a, b): (Vec<f32>, Vec<f32>) = match cpu.graph().node(out_id).ty.dtype {
                DType::BF16 => (
                    npu.output::<Bf16>(index)
                        .iter()
                        .map(|v| v.to_f32())
                        .collect(),
                    cpu.output::<Bf16>(index)
                        .iter()
                        .map(|v| v.to_f32())
                        .collect(),
                ),
                _ => (
                    npu.output::<f32>(index).to_vec(),
                    cpu.output::<f32>(index).to_vec(),
                ),
            };
            let (at, worst) = common::worst(&a, &b);
            assert!(
                worst <= tolerance,
                "Output {index} at position {position} is off by {worst} at {at}: {} instead of {}",
                a[at],
                b[at]
            );
        }
    }
}

/// Operations the NPU does not take say why.
#[test]
fn refusals() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 4096]));
    let w = g.parameter("w", TensorType::new(&[64, 4096], DType::BF16));
    let y = g.matmul_bt(x, w);
    let z = g.unary(Unary::Silu, y);
    let x = g.input("tokens", TensorType::f32(&[5, 576]));
    let w = g.parameter("v", TensorType::new(&[576, 64], DType::BF16));
    let v = g.matmul(x, w);
    g.set_outputs(&[z, v]);
    let Some(session) = on_npu(g, &SessionDesc::default()) else {
        return;
    };
    let refusals = [
        (y, Fallback::Refused("4096 columns, over 2048".into())),
        (
            v,
            Fallback::Refused("a product by a matrix not transposed".into()),
        ),
    ];
    assert_eq!(session.cpu_operations(), refusals);
}

/// A graph the CPU runs sooner, by the estimates, says so rather than that
/// there is no NPU.
#[test]
fn estimated_fallback() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    if !npu::device().is_ok_and(|device| device.driver.starts_with("amdxdna")) {
        eprintln!("Skipping: no AMD NPU");
        return;
    }
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let w = g.parameter("w", TensorType::new(&[64, 64], DType::BF16));
    let y = g.matmul_bt(x, w);
    g.set_outputs(&[y]);
    let session = Session::new(g);
    assert_eq!(session.fallback(), Some(&Fallback::Estimated));
    assert_eq!(session.cpu_operations(), [(y, Fallback::Estimated)]);
}

#[test]
fn matrix_vector() {
    for dtype in [DType::BF16, DType::Q8] {
        for (rows, columns, tokens) in [
            (16, 64, 1),
            (576, 576, 1),
            (1536, 576, 2),
            (576, 1536, 1),
            (8192, 576, 1),
            (64, 64, 5),
            (960, 576, 16),
            (576, 1536, 37),
            (16384, 576, 20),
            (960, 576, 150),
        ] {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[tokens, columns]));
            let w = g.parameter("w", TensorType::new(&[rows, columns], dtype));
            let y = g.matmul_bt(x, w);
            g.set_outputs(&[y]);
            compare(g, 0, 1e-2);
        }
    }
}

/// Products of 4-bit rows, by blocks of 32 columns, of one token: spans of
/// 16 blocks of columns and what is left of them.
#[test]
fn matrix_vector_q4() {
    for (rows, columns) in [
        (16, 128),
        (16, 512),
        (64, 640),
        (576, 1280),
        (256, 2048),
        (2048, 1280),
        (8192, 640),
    ] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[1, columns]));
        let w = g.parameter("w", TensorType::new(&[rows, columns], DType::Q4));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        compare(g, 0, 2e-2);
    }
}

/// Products of 4-bit rows with several tokens, as GEMMs: steps of 128
/// columns, groups of 4 blocks and what is left of them, and parts of the
/// columns past 64 steps.
#[test]
fn matrix_q4_tokens() {
    for (tokens, rows, columns) in [
        (2, 16, 128),
        (3, 48, 256),
        (8, 64, 640),
        (16, 576, 1280),
        (17, 256, 2048),
        (40, 2048, 1280),
        (5, 64, 8320),
    ] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, columns]));
        let w = g.parameter("w", TensorType::new(&[rows, columns], DType::Q4));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        compare(g, 0, 2e-2);
    }
}

#[test]
fn segments() {
    // NPU, CPU, NPU, with two products in one segment: the NPU takes heads
    // of multiples of 32 only.
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 576]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let w1 = g.parameter("w1", TensorType::new(&[192, 576], DType::BF16));
    let w2 = g.parameter("w2", TensorType::new(&[576, 576], DType::BF16));
    let w3 = g.parameter("w3", TensorType::new(&[64, 576], DType::BF16));
    let a = g.matmul_bt(x, w1);
    let b = g.matmul_bt(x, w2);
    let heads = g.reshape(b, &[1, 12, 48]);
    let c = g.rope(heads, pos, 10000.0);
    let c = g.reshape(c, &[1, 576]);
    let d = g.matmul_bt(c, w3);
    g.set_outputs(&[a, d]);
    compare(g, 1, 1e-2);
}

/// Segments that run in another order than planned: the second waits for
/// nothing, and the first takes `x` too.
#[test]
fn segments_out_of_order() {
    let mut g = Graph::new();
    let [x, y, z] = ["x", "y", "z"].map(|name| g.input(name, TensorType::f32(&[1, 576])));
    let a = g.unary(Unary::Erf, y);
    let first = g.mul(a, x);
    let b = g.unary(Unary::Erf, first);
    let second = g.mul(x, z);
    g.set_outputs(&[b, second]);
    compare_at(g, 2, 1e-2, &[0, 0, 0]);
}

/// Sessions that run in turn, of other code and other products: each takes
/// the array back from the one before, and from one made in between. Then
/// on threads of their own, at once: each waits for the other's segment.
#[test]
fn sessions_in_turn() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let session = |rows: usize, timing: bool| {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[4, 576]));
        let w = g.parameter("w", TensorType::new(&[rows, 576], DType::BF16));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        let desc = SessionDesc {
            timing,
            ..SessionDesc::default()
        };
        let mut session = on_npu(g, &desc)?;
        let w: Vec<Bf16> = noise(rows * 576, 1)
            .into_iter()
            .map(Bf16::from_f32)
            .collect();
        session.set("w", &w);
        session.set("x", &noise(4 * 576, 2));
        Some(session)
    };
    let run = |s: &mut Session| {
        s.run();
        s.output::<f32>(0).to_vec()
    };
    let Some(mut a) = session(64, false) else {
        return;
    };
    let first = run(&mut a);
    let Some(mut b) = session(192, true) else {
        return;
    };
    assert_eq!(run(&mut a), first);
    let other = run(&mut b);
    assert_eq!(run(&mut a), first);
    assert_eq!(run(&mut b), other);
    std::thread::scope(|scope| {
        for (mut session, expected) in [(a, first), (b, other)] {
            scope.spawn(move || {
                for _ in 0..50 {
                    assert_eq!(session.try_run(), Ok(()));
                    assert_eq!(session.output::<f32>(0), expected);
                }
            });
        }
    });
}

#[test]
fn lane_wise() {
    for count in [16, 576, 1536, 4096] {
        let mut g = Graph::new();
        let a = g.input("a", TensorType::f32(&[1, count]));
        let b = g.input("b", TensorType::f32(&[1, count]));
        let sum = g.add(a, b);
        let product = g.mul(a, b);
        g.set_outputs(&[sum, product]);
        compare(g, 0, 1e-2);
    }
}

#[test]
fn silu() {
    for count in [16, 1536] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[1, count]));
        let y = g.unary(Unary::Silu, x);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-2);
    }
}

#[test]
fn gelu() {
    for count in [16, 1536] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[1, count]));
        let y = g.unary(Unary::GeluTanh, x);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-2);
    }
}

#[test]
fn rms_norm() {
    for (rows, length) in [(1, 64), (1, 576), (3, 1536)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[rows, length]));
        let w = g.parameter("w", TensorType::new(&[length], DType::BF16));
        let y = g.rms_norm(x, w, 1e-5);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-2);
    }
}

#[test]
fn layer_norm() {
    for (rows, length) in [(1, 512), (3, 384), (9, 512)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[rows, length]));
        let [w, b] = ["w", "b"].map(|name| g.parameter(name, TensorType::f32(&[length])));
        let y = g.layer_norm(x, w, b, 1e-5);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-2);
    }
}

/// Whether the NPU is AIE2P, which takes GELU and 4-bit weights: AIE2
/// leaves them to the CPU.
fn aie2p() -> bool {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 16]));
    let y = g.unary(Unary::GeluTanh, x);
    g.set_outputs(&[y]);
    on_npu(g, &SessionDesc::default()).is_some_and(|npu| npu.cpu_nodes() == 0)
}

/// GELU in its `tanh` form, as `x sigmoid(2 u)`, which keeps tiny values.
fn gelu_tanh(x: f64) -> f64 {
    let u = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    x / (1.0 + (-2.0 * u).exp())
}

/// Lane-wise functions over a wide range, value by value.
#[test]
fn ranges() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let count = 4096;
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, count]));
    let w = g.parameter("w", TensorType::new(&[count], DType::BF16));
    let silu = g.unary(Unary::Silu, x);
    let norm = g.rms_norm(x, w, 1e-5);
    let gelu = g.unary(Unary::GeluTanh, x);
    g.set_outputs(&[silu, norm, gelu]);
    let Some(mut npu) = on_npu(g.clone(), &SessionDesc::default()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    let ones = vec![Bf16::from_f32(1.0); count];
    for amplitude in [1e-3, 1.0, 30.0, 80.0, 200.0] {
        let x: Vec<f32> = (0..count)
            .map(|i| amplitude * (2.0 * i as f32 / count as f32 - 1.0))
            .collect();
        for session in [&mut npu, &mut cpu] {
            session.set("x", &x);
            session.set("w", &ones);
            session.run();
        }
        for index in 0..3 {
            let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                // GELU goes as `exp(-0.07 x^3)` for negative `x`, which the
                // NPU takes in `bf16`: it may be that of `x` moved as much.
                let (low, high) = match index {
                    2 => [1.0 - 1.0 / 128.0, 1.0 + 1.0 / 128.0]
                        .map(|by| gelu_tanh(x[i] as f64 * by) as f32)
                        .into_iter()
                        .fold((b, b), |(low, high), y| (low.min(y), high.max(y))),
                    _ => (b, b),
                };
                // Past `exp(80)`, values that should vanish are tiny.
                let margin = 2e-2 * b.abs() + 1e-30;
                assert!(
                    low - margin <= a && a <= high + margin,
                    "Output {index} at {}: {a} instead of {b}",
                    x[i]
                );
            }
        }
    }
}

/// RMS norms of values that `bf16` holds exactly, by weights of 1, alone
/// and before a GEMM. Products by them are exact, so the NPU must follow
/// the CPU to about 2^-16, though `1 / (2 length)` and `1 / rms` are not
/// `bf16` numbers.
#[test]
fn exact_norms() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let (tokens, rows) = (8, 64);
    for length in [576, 960] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, length]));
        let n = g.parameter("n", TensorType::new(&[length], DType::BF16));
        let w = g.parameter("w", TensorType::new(&[rows, length], DType::BF16));
        let alone = g.rms_norm(x, n, 1e-5);
        let h = g.rms_norm(x, n, 1e-5);
        let y = g.matmul_bt(h, w);
        g.set_outputs(&[alone, y]);
        let Some(mut npu) = on_npu(g.clone(), &SessionDesc::default()) else {
            return;
        };
        let operations = npu.cpu_operations();
        assert!(operations.is_empty(), "On the CPU: {operations:?}");
        let mut cpu = Session::new_cpu(g);
        // Tokens of different scales, for different `1 / rms`.
        let x: Vec<f32> = (noise(tokens * length, 1).into_iter().enumerate())
            .map(|(i, v)| Bf16::from_f32(v * (1 + i / length) as f32).to_f32())
            .collect();
        let ones = vec![Bf16::from_f32(1.0); length];
        let w: Vec<Bf16> = (noise(rows * length, 2).into_iter())
            .map(Bf16::from_f32)
            .collect();
        for session in [&mut npu, &mut cpu] {
            session.set("x", &x);
            session.set("n", &ones);
            session.set("w", &w);
            session.run();
        }
        for index in 0..2 {
            let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
            let (at, worst) = common::worst(a, b);
            assert!(
                worst <= 1e-4,
                "Output {index} of rows of {length} is off by {worst} at {at}: {} instead of {}",
                a[at],
                b[at]
            );
        }
    }
}

#[test]
fn chained() {
    for tokens in [1, 4] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, 576]));
        let w = g.parameter("w", TensorType::new(&[576, 576], DType::BF16));
        let y = g.matmul_bt(x, w);
        let z = g.add(x, y);
        g.set_outputs(&[y, z]);
        compare(g, 0, 1e-2);
    }
}

/// GEMMs past 2048 columns, in parts of the columns that add up: plain,
/// and with a residual.
#[test]
fn wide() {
    for dtype in [DType::BF16, DType::Q8] {
        let (tokens, columns, rows) = (40, 5120, 256);
        let mut g = Graph::new();
        let [x, x2] = ["x", "x2"].map(|name| g.input(name, TensorType::f32(&[tokens, columns])));
        let r = g.input("r", TensorType::f32(&[tokens, rows]));
        let [w, w2] =
            ["w", "w2"].map(|name| g.parameter(name, TensorType::new(&[rows, columns], dtype)));
        let y = g.matmul_bt(x, w);
        let z = g.matmul_bt(x2, w2);
        let z = g.add(r, z);
        g.set_outputs(&[y, z]);
        compare(g, 0, 2e-2);
    }
}

/// Biases in the products of GEMMs, by a product of the same input without
/// one. The residual after a bias stays on the CPU.
#[test]
fn biases() {
    for dtype in [DType::BF16, DType::Q8] {
        let (tokens, columns) = (72, 512);
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, columns]));
        let [wq, wk, wo] = ["q", "k", "o"]
            .map(|name| g.parameter(name, TensorType::new(&[columns, columns], dtype)));
        let [bq, bo] = ["bq", "bo"].map(|name| g.parameter(name, TensorType::f32(&[columns])));
        let q = g.matmul_bt(x, wq);
        let q = g.add_bias(q, bq);
        let k = g.matmul_bt(x, wk);
        let o = g.matmul_bt(q, wo);
        let o = g.add_bias(o, bo);
        let o = g.add(x, o);
        g.set_outputs(&[q, k, o]);
        compare_with(g, &SessionDesc::default(), 1, 2e-2, &[0]);
    }
}

/// ReLUs after products, of tokens alone and of GEMMs: plain, after a bias,
/// after a residual, after parts of the columns with and without a bias,
/// and on their own.
#[test]
fn relus() {
    for tokens in [1, 40] {
        let (columns, rows) = (512, 128);
        let wide = if tokens == 1 { columns } else { 2304 };
        let mut g = Graph::new();
        let r = g.input("r", TensorType::f32(&[tokens, rows]));
        let [x, xb, xr] =
            ["x", "xb", "xr"].map(|name| g.input(name, TensorType::f32(&[tokens, columns])));
        let xw = g.input("xw", TensorType::f32(&[tokens, wide]));
        let [w, wb, wr] = ["w", "wb", "wr"]
            .map(|name| g.parameter(name, TensorType::new(&[rows, columns], DType::BF16)));
        let ww = g.parameter("ww", TensorType::new(&[rows, wide], DType::BF16));
        let b = g.parameter("b", TensorType::f32(&[rows]));
        let plain = g.matmul_bt(x, w);
        let plain = g.unary(Unary::Relu, plain);
        let biased = g.matmul_bt(xb, wb);
        let biased = g.add_bias(biased, b);
        let biased = g.unary(Unary::Relu, biased);
        let residual = g.matmul_bt(xr, wr);
        let residual = g.add(r, residual);
        let residual = g.unary(Unary::Relu, residual);
        let parts = g.matmul_bt(xw, ww);
        let parts = g.unary(Unary::Relu, parts);
        let xw2 = g.input("xw2", TensorType::f32(&[tokens, wide]));
        let ww2 = g.parameter("ww2", TensorType::new(&[rows, wide], DType::BF16));
        let b2 = g.parameter("b2", TensorType::f32(&[rows]));
        let biased_parts = g.matmul_bt(xw2, ww2);
        let biased_parts = g.add_bias(biased_parts, b2);
        let biased_parts = g.unary(Unary::Relu, biased_parts);
        let alone = g.unary(Unary::Relu, r);
        g.set_outputs(&[plain, biased, residual, parts, biased_parts, alone]);
        compare(g, 0, 2e-2);
    }
}

/// Convolutions as products of windows of images, which the NPU reads from
/// copies of the images in `bf16` with zeros around them: of images that
/// the host writes, of 3 x 3 and 1 x 1 windows, strided or not, with zeros
/// or not, of lines longer than a group of tokens, of rows of windows
/// longer than the steps of a part, of columns not a multiple of 64, and of
/// an image that a GEMM writes for them alone, and of lines past what a
/// buffer descriptor wraps. The CPU makes those of an image that the NPU
/// makes otherwise.
#[test]
fn windows() {
    let mut g = Graph::new();
    let rows = 64;
    let weights = |g: &mut Graph, name: &str, columns: usize| {
        g.parameter(name, TensorType::new(&[rows, columns], DType::BF16))
    };
    let conv = |g: &mut Graph, x, name: &str, kernel: [usize; 2], stride, padding| {
        let c = g.node(x).ty.shape[3];
        let w = weights(g, name, kernel[0] * kernel[1] * c);
        let windows = g.im2col_2d(x, kernel, stride, padding);
        g.matmul_bt(windows, w)
    };
    let x = g.input("x", TensorType::f32(&[2, 9, 10, 64]));
    let same = conv(&mut g, x, "same", [3, 3], [1, 1], [1, 1]);
    let b = g.parameter("b", TensorType::f32(&[rows]));
    let same = g.add_bias(same, b);
    let same = g.unary(Unary::Relu, same);
    let strided = conv(&mut g, x, "strided", [3, 3], [2, 2], [1, 1]);
    // Of the same image, without zeros around it.
    let unpadded = conv(&mut g, x, "unpadded", [1, 1], [2, 2], [0, 0]);
    // An image of windows and of a plain product: copies of each.
    let x2 = g.input("x2", TensorType::f32(&[2, 9, 10, 64]));
    let down = conv(&mut g, x2, "down", [1, 1], [2, 2], [0, 0]);
    let flat = g.reshape(x2, &[180, 64]);
    let w1 = weights(&mut g, "w1", 64);
    let plain = g.matmul_bt(flat, w1);
    // Lines of 80, past a group, and 288 columns, past a multiple of 64.
    let long = g.input("long", TensorType::f32(&[1, 3, 80, 32]));
    let long = conv(&mut g, long, "wlong", [3, 3], [1, 1], [1, 1]);
    let long = g.unary(Unary::Relu, long);
    // Rows of windows of 96 steps, in two parts each.
    let deep = g.input("deep", TensorType::f32(&[1, 4, 5, 1024]));
    let deep = conv(&mut g, deep, "wdeep", [3, 3], [1, 1], [1, 1]);
    // A line, as of a convolution along it.
    let line = g.input("line", TensorType::f32(&[100, 64]));
    let wl = weights(&mut g, "wl", 3 * 64);
    let line = g.im2col(line, 3, 2);
    let line = g.matmul_bt(line, wl);
    // An image that a GEMM writes, of a bias and a ReLU, for windows that
    // add a residual.
    let x3 = g.input("x3", TensorType::f32(&[180, 64]));
    let r = g.input("r", TensorType::f32(&[180, rows]));
    let w3 = weights(&mut g, "w3", 64);
    let b3 = g.parameter("b3", TensorType::f32(&[rows]));
    let made = g.matmul_bt(x3, w3);
    let made = g.add_bias(made, b3);
    let made = g.unary(Unary::Relu, made);
    let made = g.reshape(made, &[2, 9, 10, rows]);
    let after = conv(&mut g, made, "after", [3, 3], [1, 1], [1, 1]);
    let after = g.add(r, after);
    let after = g.unary(Unary::Relu, after);
    // A line past 1023 tokens, which no group of tokens crosses: of the
    // host, and one that a GEMM writes.
    let wide = g.input("wide", TensorType::f32(&[1100, 64]));
    let ww = weights(&mut g, "ww", 3 * 64);
    let wide = g.im2col(wide, 3, 1);
    let wide = g.matmul_bt(wide, ww);
    let x4 = g.input("x4", TensorType::f32(&[1100, 64]));
    let w4 = weights(&mut g, "w4", 64);
    let made = g.matmul_bt(x4, w4);
    let made = g.reshape(made, &[1, 1, 1100, rows]);
    let wider = conv(&mut g, made, "wider", [1, 3], [1, 1], [0, 1]);
    // An image that the NPU makes, not by a GEMM: the CPU makes windows.
    let small = g.input("small", TensorType::f32(&[1, 4, 4, 32]));
    let small = g.unary(Unary::Relu, small);
    let small = conv(&mut g, small, "wsmall", [3, 3], [1, 1], [1, 1]);
    let outputs = [
        same, strided, unpadded, down, plain, long, deep, line, after, wide, wider, small,
    ];
    g.set_outputs(&outputs);
    compare(g, 1, 2e-2);
}

/// Products of one input that go to host memory in four runs: their results
/// are apart in the pool, and one of them splits between the halves of the
/// output.
#[test]
fn results_apart() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let products: Vec<_> = [96, 64, 64]
        .into_iter()
        .enumerate()
        .map(|(i, rows)| {
            let w = g.parameter(&format!("w{i}"), TensorType::new(&[rows, 64], DType::BF16));
            g.matmul_bt(x, w)
        })
        .collect();
    g.set_outputs(&products);
    compare(g, 0, 1e-2);
}

/// More values on chip at once than memory tiles have slots for: those
/// taken long after they are made come back from host memory.
#[test]
fn long_lived() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let values: Vec<_> = (0..80).map(|_| g.unary(Unary::Silu, x)).collect();
    let sum = (values[1..].iter()).fold(values[0], |sum, &value| g.add(sum, value));
    g.set_outputs(&[sum]);
    compare(g, 0, 1e-2);
}

/// A transformer layer without attention: products fused with the norms
/// before them, and with residuals and `silu(gate) * up` after them.
#[test]
fn fused() {
    for (tokens, dtype) in [
        (1, DType::BF16),
        (3, DType::BF16),
        (21, DType::BF16),
        (1, DType::Q8),
        (2, DType::Q8),
        (21, DType::Q8),
        (70, DType::BF16),
        (70, DType::Q8),
        (130, DType::BF16),
    ] {
        let mut g = Graph::new();
        let matrix = |g: &mut Graph, name: &str, rows, columns| {
            g.parameter(name, TensorType::new(&[rows, columns], dtype))
        };
        let x = g.input("x", TensorType::f32(&[tokens, 576]));
        let n1 = g.parameter("n1", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, n1, 1e-5);
        let [wq, wk, wv] =
            [("q", 576), ("k", 192), ("v", 192)].map(|(n, r)| matrix(&mut g, n, r, 576));
        let q = g.matmul_bt(h, wq);
        let k = g.matmul_bt(h, wk);
        let v = g.matmul_bt(h, wv);
        let wo = matrix(&mut g, "o", 576, 576);
        let o = g.matmul_bt(q, wo);
        let x = g.add(x, o);
        let n2 = g.parameter("n2", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, n2, 1e-5);
        let [wg, wu] = ["gate", "up"].map(|n| matrix(&mut g, n, 1536, 576));
        let gate = g.matmul_bt(h, wg);
        let up = g.matmul_bt(h, wu);
        let gate = g.unary(Unary::Silu, gate);
        let m = g.mul(gate, up);
        let wd = matrix(&mut g, "down", 576, 1536);
        let down = g.matmul_bt(m, wd);
        let x = g.add(x, down);
        g.set_outputs(&[k, v, x]);
        compare(g, 0, 2e-2);
    }
}

/// `f(gate) * up` after products, then the product down, for `f` SiLU
/// and GELU, as in Gemma's MLPs. The product down is of `bf16` rows: those
/// of 8 bits or 4 take `x` in `i8`, which loses much of values as uneven as
/// these.
#[test]
fn glu() {
    let aie2p = aie2p();
    for (tokens, dtype, f) in [
        (1, DType::BF16, Unary::GeluTanh),
        (3, DType::BF16, Unary::GeluTanh),
        (21, DType::BF16, Unary::GeluTanh),
        (1, DType::Q4, Unary::Silu),
        (1, DType::Q4, Unary::GeluTanh),
        (70, DType::Q4, Unary::Silu),
        (70, DType::Q4, Unary::GeluTanh),
    ] {
        // AIE2 runs neither on the NPU, nor so what they would fuse with.
        if (f == Unary::GeluTanh || dtype == DType::Q4) && !aie2p {
            eprintln!("Skipping {f:?} of {dtype:?} products: AIE2 has no GELU or 4-bit weights");
            continue;
        }
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, 768]));
        let [wg, wu] = ["gate", "up"].map(|n| g.parameter(n, TensorType::new(&[1536, 768], dtype)));
        let gate = g.matmul_bt(x, wg);
        let up = g.matmul_bt(x, wu);
        let gate = g.unary(f, gate);
        let m = g.mul(gate, up);
        let wd = g.parameter("down", TensorType::new(&[768, 1536], DType::BF16));
        let down = g.matmul_bt(m, wd);
        g.set_outputs(&[down]);
        compare(g, 0, 2e-2);
    }
}

#[test]
fn rope() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 9, 64]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let y = g.rope(x, pos, 1e5);
    g.set_outputs(&[y]);
    compare_at(g, 0, 1e-2, &[0, 1, 7, 100, 1000]);
}

/// A layer's attention, with its products, through positions of a cache.
/// Products of random weights make scores in the tens, where the softmax
/// magnifies their rounding: [`attention_alone`] checks the kernel closely.
#[test]
fn attention() {
    let mut g = Graph::new();
    let matrix = |g: &mut Graph, name: &str, rows| {
        g.parameter(name, TensorType::new(&[rows, 576], DType::BF16))
    };
    let x = g.input("x", TensorType::f32(&[1, 576]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let n = g.parameter("n", TensorType::new(&[576], DType::BF16));
    let h = g.rms_norm(x, n, 1e-5);
    let [q, k, v] = [("q", 576), ("k", 192), ("v", 192)].map(|(name, rows)| {
        let w = matrix(&mut g, name, rows);
        g.matmul_bt(h, w)
    });
    let q = g.reshape(q, &[1, 9, 64]);
    let k = g.reshape(k, &[1, 3, 64]);
    let v = g.reshape(v, &[1, 3, 64]);
    let q = g.rope(q, pos, 1e5);
    let k = g.rope(k, pos, 1e5);
    let caches = ["k_cache", "v_cache"].map(|name| g.state(name, TensorType::f32(&[64, 3, 64])));
    let k = g.write(caches[0], k, pos);
    let v = g.write(caches[1], v, pos);
    let a = g.attention(q, k, v, pos);
    let a = g.reshape(a, &[1, 576]);
    let wo = matrix(&mut g, "o", 576);
    let o = g.matmul_bt(a, wo);
    let x = g.add(x, o);
    g.set_outputs(&[a, x]);
    let positions: Vec<u32> = (0..20).chain([40, 63]).collect();
    compare_at(g, 0, 2e-1, &positions);
}

/// Attention alone: `q` from the input, `k` and `v` through a rope.
#[test]
fn attention_alone() {
    let mut g = Graph::new();
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let q = g.input("q", TensorType::f32(&[1, 9, 64]));
    let [k, v] = ["k", "v"].map(|name| {
        let x = g.input(name, TensorType::f32(&[1, 3, 64]));
        let x = g.rope(x, pos, 1e5);
        let cache = g.state(&format!("{name}_cache"), TensorType::f32(&[64, 3, 64]));
        g.write(cache, x, pos)
    });
    let a = g.attention(q, k, v, pos);
    g.set_outputs(&[a]);
    let positions: Vec<u32> = (0..20).chain([40, 63]).collect();
    compare_at(g, 0, 1e-2, &positions);
}

/// Attention over all rows, in `bf16`, over rows of `k` and `v` past a
/// whole block, which pairs of heads share: of a tile of 4 queries, which a
/// partner takes alone, of an odd count of them, and of more than a core
/// and its partner take.
#[test]
fn full_attention() {
    for (tokens, rows) in [(4, 100), (76, 100), (140, 36)] {
        let mut g = Graph::new();
        let q = g.input("q", TensorType::f32(&[tokens, 4, 64]));
        let [k, v] = ["k", "v"].map(|name| g.input(name, TensorType::f32(&[rows, 2, 64])));
        let a = g.full_attention(q, k, v);
        g.set_outputs(&[a]);
        compare_with(g, &SessionDesc::default(), 0, 1e-2, &[0]);
    }
}

/// Full attention that partners take alone, as the programs of cores have
/// no room for it: in a session that counts its time, with products of one
/// token and of many, and a map.
#[test]
fn full_attention_alone() {
    let (tokens, rows, width) = (76, 100, 256);
    let mut g = Graph::new();
    let q = g.input("q", TensorType::f32(&[tokens, 4, 64]));
    let [k, v] = ["k", "v"].map(|name| g.input(name, TensorType::f32(&[rows, 2, 64])));
    let a = g.full_attention(q, k, v);
    let x = g.input("x", TensorType::f32(&[tokens, width]));
    let [m, m2] =
        ["m", "m2"].map(|name| g.parameter(name, TensorType::new(&[width, width], DType::BF16)));
    let y = g.matmul_bt(x, m);
    let t = g.input("t", TensorType::f32(&[1, width]));
    let u = g.matmul_bt(t, m2);
    let u = g.mul(u, t);
    g.set_outputs(&[a, y, u]);
    let desc = SessionDesc {
        timing: true,
        ..SessionDesc::default()
    };
    compare_with(g, &desc, 0, 1e-2, &[0]);
}

/// By the estimates, the CPU takes a product of one token whole, and the
/// NPU one of many.
#[test]
fn placed_by_estimates() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let graph = |tokens: usize| {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, 576]));
        let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        g
    };
    if on_npu(graph(1), &SessionDesc::default()).is_none() {
        return;
    }
    assert!(!Session::new(graph(1)).has_npu());
    assert!(Session::new(graph(512)).has_npu());
}

/// Values in the exported memory: written and read through a mapping of
/// it, as a GPU would.
#[test]
fn exported() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let (tokens, columns, rows) = (4, 576, 1536);
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[tokens, columns]));
    let w = g.parameter("w", TensorType::new(&[rows, columns], DType::BF16));
    let y = g.matmul_bt(x, w);
    g.set_outputs(&[y]);
    let Some(mut npu) = on_npu(g.clone(), &SessionDesc::default()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    let w: Vec<Bf16> = noise(rows * columns, 1)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();
    let x = noise(tokens * columns, 2);
    npu.set("w", &w);
    cpu.set("w", &w);
    cpu.set("x", &x);
    cpu.run();

    let memory = npu.export().unwrap();
    let fd = std::os::fd::AsRawFd::as_raw_fd(&memory);
    let size = unsafe { libc::lseek(fd, 0, libc::SEEK_END) } as usize;
    let (x_at, y_at) = (npu.offset("x"), npu.output_offset(0));
    assert!(x_at + x.len() * 4 <= size && y_at + tokens * rows * 4 <= size);
    let flags = libc::PROT_READ | libc::PROT_WRITE;
    let map = unsafe { libc::mmap(std::ptr::null_mut(), size, flags, libc::MAP_SHARED, fd, 0) };
    assert_ne!(map, libc::MAP_FAILED);
    let base = map as *mut u8;
    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), base.add(x_at) as *mut f32, x.len()) };
    npu.run();
    let y = unsafe { std::slice::from_raw_parts(base.add(y_at) as *const f32, tokens * rows) };
    let (_, worst) = common::worst(y, cpu.output::<f32>(0));
    assert!(worst <= 1e-2, "Off by {worst}");
    unsafe { libc::munmap(map, size) };
}

/// GEMMs of columns not a multiple of 64, as SmolVLA's 720: the host's
/// copy of `x` in `bf16` pads its rows with zeros, as the weights do theirs.
#[test]
fn padded_gemm() {
    for tokens in [50, 7] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, 720]));
        let n = g.parameter("n", TensorType::new(&[720], DType::BF16));
        let n2 = g.parameter("n2", TensorType::new(&[720], DType::BF16));
        let wq = g.parameter("wq", TensorType::new(&[960, 720], DType::BF16));
        let bq = g.parameter("bq", TensorType::f32(&[960]));
        let wg = g.parameter("wg", TensorType::new(&[256, 720], DType::BF16));
        let wu = g.parameter("wu", TensorType::new(&[256, 720], DType::BF16));
        let wd = g.parameter("wd", TensorType::new(&[720, 256], DType::BF16));
        let h = g.rms_norm(x, n, 1e-5);
        let q = g.matmul_bt(h, wq);
        let q = g.add_bias(q, bq);
        let h2 = g.rms_norm(x, n2, 1e-5);
        let gate = g.matmul_bt(h2, wg);
        let up = g.matmul_bt(h2, wu);
        let gate = g.unary(Unary::Silu, gate);
        let m = g.mul(gate, up);
        let d = g.matmul_bt(m, wd);
        let y = g.add(x, d);
        g.set_outputs(&[q, y]);
        // The norms go to the CPU, which makes the copies of what they give.
        compare(g, 2, 2e-2);
    }
}

/// A padded product takes no `x` that the NPU makes, for the host's copy.
#[test]
fn padded_gemm_of_npu_values() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[50, 64]));
    let w0 = g.parameter("w0", TensorType::new(&[720, 64], DType::BF16));
    let w1 = g.parameter("w1", TensorType::new(&[64, 720], DType::BF16));
    let a = g.matmul_bt(x, w0);
    let b = g.matmul_bt(a, w1);
    g.set_outputs(&[b]);
    let Some(session) = on_npu(g, &SessionDesc::default()) else {
        return;
    };
    let why = "720 columns, not a multiple of 64, of a value made on the NPU";
    assert_eq!(
        session.cpu_operations(),
        [(b, Fallback::Refused(why.into()))]
    );
}

/// Native `DType::BF16` GEMMs on the NPU: `bf16` inputs and outputs directly
/// with zero shadow buffers, including chained products, SwiGLU, and `f32` bias.
#[test]
fn bf16_gemm() {
    for (tokens, dtype) in [(16, DType::BF16), (37, DType::BF16), (20, DType::Q8)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::bf16(&[tokens, 576]));
        let wq = g.parameter("wq", TensorType::new(&[576, 576], dtype));
        let bq = g.parameter("bq", TensorType::f32(&[576]));
        let wg = g.parameter("wg", TensorType::new(&[1536, 576], dtype));
        let wu = g.parameter("wu", TensorType::new(&[1536, 576], dtype));
        let wd = g.parameter("wd", TensorType::new(&[576, 1536], dtype));
        let q = g.matmul_bt(x, wq);
        let q = g.add_bias(q, bq);
        let gate = g.matmul_bt(q, wg);
        let up = g.matmul_bt(q, wu);
        let gate = g.unary(Unary::Silu, gate);
        let m = g.mul(gate, up);
        let y = g.matmul_bt(m, wd);
        g.set_outputs(&[q, y]);
        // On AIE2P, `Q8` uses `f32` slicing so `BF16` `Q8` GEMMs fall back to CPU;
        // check `BF16` weights run 100% on NPU everywhere.
        if dtype == DType::BF16 {
            compare(g, 0, 2e-2);
        } else {
            let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
            let Some(mut npu) = on_npu(g.clone(), &SessionDesc::default()) else {
                return;
            };
            let mut cpu = Session::new_cpu(g);
            for (seed, node) in cpu.graph().nodes().to_vec().iter().enumerate() {
                match &node.op {
                    npu::Op::Parameter { name } => {
                        let v = noise(node.ty.num_elements(), seed as u32 + 1);
                        if node.ty.dtype == DType::Q8 {
                            let bytes = npu::quantize_q8(&v, *node.ty.shape.last().unwrap());
                            npu.set_bytes(name, &bytes);
                            cpu.set_bytes(name, &bytes);
                        } else {
                            npu.set(name, &v);
                            cpu.set(name, &v);
                        }
                    }
                    npu::Op::Input { name } => {
                        let v: Vec<Bf16> = noise(node.ty.num_elements(), seed as u32 + 1)
                            .into_iter()
                            .map(Bf16::from_f32)
                            .collect();
                        npu.set(name, &v);
                        cpu.set(name, &v);
                    }
                    _ => {}
                }
            }
            npu.run();
            cpu.run();
            for index in 0..2 {
                let a: Vec<f32> = npu
                    .output::<Bf16>(index)
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let b: Vec<f32> = cpu
                    .output::<Bf16>(index)
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let (_, worst) = common::worst(&a, &b);
                assert!(worst <= 2e-2, "Output {index} off by {worst}");
            }
        }
    }
}

/// Multi-entry session sharing weights and KV cache states across a batched
/// prefill entry and a single-token decode entry, exercising both CPU→NPU and
/// NPU→CPU state handoffs and temporary-buffer cache coherency.
#[test]
fn multi_entry_prefill_and_decode() {
    let build = |tokens: usize| {
        let mut g = Graph::new();
        let matrix = |g: &mut Graph, name: &str, rows| {
            g.parameter(name, TensorType::new(&[rows, 576], DType::BF16))
        };
        let x = g.input("x", TensorType::f32(&[tokens, 576]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let n = g.parameter("n", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, n, 1e-5);
        let [q, k, v] = [("q", 576), ("k", 192), ("v", 192)].map(|(name, rows)| {
            let w = matrix(&mut g, name, rows);
            g.matmul_bt(h, w)
        });
        let q = g.reshape(q, &[tokens, 9, 64]);
        let k = g.reshape(k, &[tokens, 3, 64]);
        let v = g.reshape(v, &[tokens, 3, 64]);
        let q = g.rope(q, pos, 1e5);
        let k = g.rope(k, pos, 1e5);
        let k_cache = g.state("k_cache", TensorType::f32(&[64, 3, 64]));
        let v_cache = g.state("v_cache", TensorType::f32(&[64, 3, 64]));
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, 576]);
        let wo = matrix(&mut g, "o", 576);
        let o = g.matmul_bt(a, wo);
        let y = g.add(x, o);
        g.set_outputs(&[y]);
        g
    };

    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    // Test both small prefill (5 tokens, CPU prefill -> NPU decode) and larger
    // prefill (16 tokens, NPU GEMM prefill -> NPU MATRIX decode sharing the
    // unified block-major BF16 weight buffer).
    for prefill_tokens in [5usize, 16] {
        let g0 = build(prefill_tokens);
        let g1 = build(1);
        let mut npu = Session::with_graphs(vec![g0.clone(), g1.clone()], &SessionDesc::default());
        if !npu.has_npu() {
            return;
        }
        assert_eq!(npu.cpu_nodes_of(1), 0, "decode entry should run on NPU");
        let cpu_desc = SessionDesc {
            npu: false,
            ..SessionDesc::default()
        };
        let mut cpu = Session::with_graphs(vec![g0, g1], &cpu_desc);
        for (seed, node) in cpu.graph_of(0).nodes().to_vec().iter().enumerate() {
            if let npu::Op::Parameter { ref name } = node.op {
                let v: Vec<Bf16> = noise(node.ty.num_elements(), seed as u32 + 1)
                    .into_iter()
                    .map(Bf16::from_f32)
                    .collect();
                npu.set(name, &v);
                cpu.set(name, &v);
            }
        }

        // Turn 1 prefill -> decode x 2 -> Turn 2 prefill -> decode.
        let t = prefill_tokens as u32;
        let steps: &[(usize, usize, u32)] = &[
            (0, prefill_tokens, 0),
            (1, 1, t),
            (1, 1, t + 1),
            (0, prefill_tokens, t + 2),
            (1, 1, 2 * t + 2),
        ];
        for (step, &(entry, tokens, pos)) in steps.iter().enumerate() {
            let x = noise(tokens * 576, 100 + step as u32);
            for s in [&mut npu, &mut cpu] {
                let mut e = s.entry(entry);
                e.set("x", &x);
                e.set("pos", &[pos]);
                e.run();
            }
            let (_, worst) = common::worst(
                npu.output_of::<f32>(entry, 0),
                cpu.output_of::<f32>(entry, 0),
            );
            assert!(
                worst <= 2e-1,
                "prefill={prefill_tokens} step {step} (entry {entry}, pos {pos}) off by {worst}"
            );
        }
    }
}
