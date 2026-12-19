//! The Intel NPU against the CPU reference. Needs an Intel NPU 4, but on
//! machines without one, the tests pass vacuously.

#![cfg(target_os = "linux")]

use npu::{Bf16, DType, Fallback, Graph, Session, TensorType, Unary};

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
fn on_npu(g: Graph) -> Option<Session> {
    if !npu::device().is_ok_and(|device| device.driver == "intel_vpu") {
        eprintln!("Skipping: no Intel NPU");
        return None;
    }
    let session = Session::new(g);
    assert!(session.has_npu(), "No NPU");
    Some(session)
}

/// Runs `g` on the NPU and the CPU, where `cpu_nodes` operations stay on the
/// CPU either way, twice, and compares the outputs relative to their scale.
fn compare(g: Graph, cpu_nodes: usize, tolerance: f32) {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut npu) = on_npu(g.clone()) else {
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
            DType::P4 => {
                let bytes = npu::quantize_p4(&values, *node.ty.shape.last().unwrap(), None);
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
            if node.ty.dtype == DType::BF16 {
                let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                npu.set(name, &values);
                cpu.set(name, &values);
            } else {
                npu.set(name, &values);
                cpu.set(name, &values);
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
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let errors = a.iter().zip(&b).map(|(a, b)| (a - b).abs() / scale);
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
/// and do not fill chunks of 16 channels, and whose `int8` weights do and do
/// not go as halves. Activations and `f32` weights round to `bf16`.
#[test]
fn products() {
    let shapes = [
        [1, 64, 32],
        [5, 48, 96],
        [7, 576, 1536],
        [5, 1536, 80],
        [130, 1536, 100],
        [1, 2048, 8200],
    ];
    for [m, k, n] in shapes {
        for x_dtype in [DType::F32, DType::BF16] {
            let weights = [
                (DType::BF16, true),
                (DType::F32, false),
                (DType::Q8, true),
                (DType::P4, true),
            ];
            for (dtype, transposed) in weights {
                let mut g = Graph::new();
                let x = g.input("x", TensorType::new(&[m, k], x_dtype));
                let shape = if transposed { [n, k] } else { [k, n] };
                let w = g.parameter("w", TensorType::new(&shape, dtype));
                let y = if transposed {
                    g.matmul_bt(x, w)
                } else {
                    g.matmul(x, w)
                };
                g.set_outputs(&[y]);
                compare(g, 0, 1e-2);
            }
        }
    }
}

/// A block of a transformer's MLP, in one inference.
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
    compare(g, 0, 1e-2);
}

/// Products of activations the NPU made, in one inference.
#[test]
fn chained() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[20, 128]));
    let a = g.parameter("a", TensorType::new(&[256, 128], DType::BF16));
    let b = g.parameter("b", TensorType::new(&[64, 256], DType::BF16));
    let y = g.matmul_bt(x, a);
    let z = g.matmul_bt(y, b);
    g.set_outputs(&[z]);
    compare(g, 0, 2e-2);
}

/// Sums and products of values between products: of a few values, of many,
/// and of more than the memory of the tiles holds.
#[test]
fn elementwise() {
    for [m, k, n] in [[130, 256, 1536], [3, 64, 112], [2600, 256, 1536]] {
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
        compare(g, 0, 2e-2);
    }
}

/// Functions of each value, biases, norms and slices of a product's rows, of
/// widths that fill vectors or do not.
#[test]
fn functions() {
    for [m, n] in [[1, 48], [23, 208], [64, 100], [2600, 1536]] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[m, 64]));
        let w = g.parameter("w", TensorType::new(&[n, 64], DType::BF16));
        let bias = g.parameter("bias", TensorType::new(&[n], DType::BF16));
        let y = g.matmul_bt(x, w);
        let y = g.add_bias(y, bias);
        let y = g.affine(y, 0.2, 0.1);
        let mut outputs = vec![y];
        for function in [
            Unary::Neg,
            Unary::Abs,
            Unary::Exp,
            Unary::Tanh,
            Unary::Sigmoid,
            Unary::Relu,
            Unary::Silu,
            Unary::GeluTanh,
        ] {
            outputs.push(g.unary(function, y));
        }
        outputs.push(g.slice(y, 0, m / 3, m.div_ceil(2)));
        outputs.push(g.slice(y, 1, 16, 21));
        if n % 16 == 0 {
            let norm = g.parameter("norm", TensorType::f32(&[n]));
            outputs.push(g.rms_norm(y, norm, 1e-5));
        }
        g.set_outputs(&outputs);
        compare(g, 0, 1e-2);
    }
}

/// Graphs at random, of values few and many, narrow and wide: for plans of
/// all lengths, with units of the NPU idle for parts of them.
#[test]
fn random() {
    for seed in 0..120 {
        let mut draws = noise(200, 7919 * seed + 1).into_iter();
        let mut pick = |n: usize| ((draws.next().unwrap() + 1.0) / 2.0 * n as f32) as usize;
        let mut g = Graph::new();
        let (mut rows, mut width) = ([1, 6, 65, 300, 1200][pick(5)], 16 * (1 + pick(90)));
        let mut x = g.input("x", TensorType::f32(&[rows, width]));
        let mut outputs = Vec::new();
        for i in 0..5 + pick(10) {
            let vector = |g: &mut Graph| g.parameter(&format!("v{i}"), TensorType::f32(&[width]));
            x = match pick(7) {
                0 => {
                    let v = vector(&mut g);
                    g.rms_norm(x, v, 1e-3)
                }
                1 => {
                    let v = vector(&mut g);
                    g.add_bias(x, v)
                }
                2 => {
                    let y = g.unary(Unary::Sigmoid, x);
                    g.mul(x, y)
                }
                3 if rows % 2 == 0 && width <= 4096 => {
                    (rows, width) = (rows / 2, width * 2);
                    g.reshape(x, &[rows, width])
                }
                4 => {
                    let start = pick(rows);
                    rows = 1 + pick(rows - start);
                    g.slice(x, 0, start, rows)
                }
                _ => {
                    let n = 16 * (1 + pick(90));
                    let w =
                        TensorType::new(&[n, width], [DType::BF16, DType::Q8, DType::P4][pick(3)]);
                    let w = g.parameter(&format!("w{i}"), w);
                    let y = g.matmul_bt(x, w);
                    let y = g.affine(y, 1.0 / (width as f32).sqrt(), 0.0);
                    width = n;
                    outputs.push(y);
                    y
                }
            };
        }
        if !outputs.is_empty() {
            outputs.push(x);
            outputs.dedup();
            g.set_outputs(&outputs);
            compare(g, 0, 3e-2);
        }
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
    let Some(session) = on_npu(g) else {
        return;
    };
    let refusals = [
        (
            y,
            Fallback::Refused("40 columns, not a multiple of 16 up to 8192".into()),
        ),
        (z, Fallback::Refused("not next to a matrix product".into())),
    ];
    assert_eq!(session.cpu_operations(), refusals);
}

/// A run that the NPU cannot take says so, and the session runs after it.
#[test]
fn failures() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let w = g.parameter("w", TensorType::new(&[64, 64], DType::BF16));
    let y = g.matmul_bt(x, w);
    let y = g.reshape(y, &[1, 1, 64]);
    let cache = TensorType::f32(&[4, 1, 64]);
    let (keys, values) = (g.state("k", cache.clone()), g.state("v", cache));
    let (keys, values) = (g.write(keys, y, pos), g.write(values, y, pos));
    let a = g.attention(y, keys, values, pos);
    g.set_outputs(&[a]);
    let Some(mut session) = on_npu(g) else {
        return;
    };
    assert_eq!(session.cpu_operations(), []);
    session.set("x", &noise(64, 1));
    session.set("pos", &[4u32]);
    assert_eq!(session.try_run(), Err("position 4 is past 3".to_string()));
    session.set("pos", &[3u32]);
    assert_eq!(session.try_run(), Ok(()));
}

/// Layers of a transformer with caches, in one inference: prompts of some
/// tokens, then more at later positions, against the CPU.
#[test]
fn layers() {
    let _turn = NPU.lock().unwrap_or_else(|e| e.into_inner());
    const LENGTH: usize = 200;
    let (d, hidden, heads, kv_heads) = (576, 1536, 9, 3);
    let width = d / heads;
    let build = |tokens: usize| {
        let mut g = Graph::new();
        let mut x = g.input("x", TensorType::f32(&[tokens, d]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let mut outputs = Vec::new();
        for layer in 0..2 {
            let mut w = |name: &str, shape: &[usize]| {
                let dtype = [DType::F32, DType::BF16][shape.len() - 1];
                g.parameter(&format!("{name}{layer}"), TensorType::new(shape, dtype))
            };
            let (norm, after) = (w("norm", &[d]), w("after", &[d]));
            let (q, o) = (w("q", &[d, d]), w("o", &[d, d]));
            let (k, v) = (
                w("k", &[kv_heads * width, d]),
                w("v", &[kv_heads * width, d]),
            );
            let (gate, up) = (w("gate", &[hidden, d]), w("up", &[hidden, d]));
            let down = w("down", &[d, hidden]);
            let cache = TensorType::f32(&[LENGTH, kv_heads, width]);
            let [keys, values] = ["keys", "values"].map(|n| format!("{n}{layer}"));
            let (keys, values) = (g.state(&keys, cache.clone()), g.state(&values, cache));
            let h = g.rms_norm(x, norm, 1e-5);
            let [q, k, v] = [(q, heads), (k, kv_heads), (v, kv_heads)].map(|(w, heads)| {
                let y = g.matmul_bt(h, w);
                g.reshape(y, &[tokens, heads, width])
            });
            let (q, k) = (g.rope(q, pos, 1e4), g.rope(k, pos, 1e4));
            let (keys, values) = (g.write(keys, k, pos), g.write(values, v, pos));
            let a = g.attention(q, keys, values, pos);
            let a = g.reshape(a, &[tokens, d]);
            let a = g.matmul_bt(a, o);
            x = g.add(x, a);
            let h = g.rms_norm(x, after, 1e-5);
            let (a, b) = (g.matmul_bt(h, gate), g.matmul_bt(h, up));
            let a = g.unary(Unary::Silu, a);
            let h = g.mul(a, b);
            let h = g.matmul_bt(h, down);
            x = g.add(x, h);
            outputs.extend([keys, values]);
        }
        let last = g.slice(x, 0, tokens - 1, 1);
        g.set_outputs(&[&[x, last][..], &outputs].concat());
        g
    };
    for (tokens, positions) in [
        (1, [0, 1, 130, 199]),
        (23, [0, 23, 100, 177]),
        (130, [0, 1, 70, 5]),
    ] {
        let Some(mut npu) = on_npu(build(tokens)) else {
            return;
        };
        assert_eq!(npu.cpu_operations(), []);
        let mut cpu = Session::new_cpu(build(tokens));
        for session in [&mut npu, &mut cpu] {
            let nodes = session.graph().nodes().to_vec();
            for (seed, node) in (1..).zip(&nodes) {
                let values = noise(node.ty.num_elements(), seed);
                match node.op {
                    npu::Op::Parameter { ref name } if node.ty.dtype == DType::F32 => {
                        session.set(name, &values);
                    }
                    npu::Op::Parameter { ref name } => {
                        let scale = 3.0 / (node.ty.shape[1] as f32).sqrt();
                        let values = values.into_iter().map(|v| Bf16::from_f32(v * scale));
                        session.set(name, &values.collect::<Vec<_>>());
                    }
                    // As if from a prompt.
                    npu::Op::State { ref name } => session.set(name, &values),
                    _ => {}
                }
            }
        }
        for (run, position) in (1..).zip(positions) {
            for session in [&mut npu, &mut cpu] {
                session.set("x", &noise(tokens * d, 100 + run));
                session.set("pos", &[position]);
                session.run();
            }
            for index in 0..cpu.graph().outputs().len() {
                let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
                let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let error = |(a, b): (&f32, &f32)| (a - b).abs() / scale;
                let worst = a
                    .iter()
                    .zip(b)
                    .map(error)
                    .fold(0f32, |m, e| if e > m || e.is_nan() { e } else { m });
                assert!(
                    worst < 2e-2,
                    "{tokens} tokens at {position}: output {index} is off by {worst}"
                );
            }
        }
    }
}
