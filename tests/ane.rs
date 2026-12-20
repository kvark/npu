//! The Apple Neural Engine against the CPU reference. Needs a Mac, iPhone or
//! iPad with one.
//!
//! The Neural Engine computes in `fp16`, and its activation functions are
//! approximations: tolerances are those of the hardware.

#![cfg(target_vendor = "apple")]

mod common;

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

/// A session of `g` on the Neural Engine, or none on CI machines.
fn on_npu(g: Graph) -> Option<Session> {
    match Session::try_with_desc(g, &SessionDesc::default()) {
        Ok(session) => Some(session),
        Err(e) if std::env::var_os("CI").is_some() => {
            eprintln!("Skipping: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// Runs `g` on the Neural Engine and the CPU, where `cpu_nodes` operations
/// stay on the CPU either way, and compares the outputs relative to their
/// scale.
fn compare(g: Graph, cpu_nodes: usize, tolerance: f32) {
    compare_at(g, cpu_nodes, tolerance, &[0, 0]);
}

/// Like [`compare`], for a run at each position: `u32` inputs hold it, and
/// the others are random again.
fn compare_at(g: Graph, cpu_nodes: usize, tolerance: f32, positions: &[u32]) {
    compare_scaled(g, cpu_nodes, tolerance, positions, 1.0);
}

/// Like [`compare_at`], with matrices of weights scaled by `scale`.
fn compare_scaled(g: Graph, cpu_nodes: usize, tolerance: f32, positions: &[u32], scale: f32) {
    let Some(mut npu) = on_npu(g.clone()) else {
        return;
    };
    assert_eq!(npu.cpu_nodes(), cpu_nodes, "Operations on the CPU");
    let mut cpu = Session::new_cpu(g);
    let nodes = cpu.graph().nodes().to_vec();
    for (seed, node) in nodes.iter().enumerate() {
        let npu::Op::Parameter { name } = &node.op else {
            continue;
        };
        let scale = if node.ty.shape.len() == 2 { scale } else { 1.0 };
        let values: Vec<f32> = (noise(node.ty.num_elements(), seed as u32 + 1).into_iter())
            .map(|v| v * scale)
            .collect();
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
    let mut worst_overall = 0f32;
    for (run, &position) in positions.iter().enumerate() {
        for (seed, node) in nodes.iter().enumerate() {
            let npu::Op::Input { name } = &node.op else {
                continue;
            };
            let count = node.ty.num_elements();
            if node.ty.dtype == DType::U32 {
                npu.set(name, &vec![position; count]);
                cpu.set(name, &vec![position; count]);
            } else {
                let values = noise(count, (seed + 1000 * run) as u32 + 1);
                npu.set(name, &values);
                cpu.set(name, &values);
            }
        }
        npu.run();
        cpu.run();
        for index in 0..cpu.graph().outputs().len() {
            let (a, b) = (npu.output::<f32>(index), cpu.output::<f32>(index));
            let (at, worst) = common::worst(a, b);
            worst_overall = worst_overall.max(worst);
            assert!(
                worst <= tolerance,
                "Output {index} at position {position} is off by {worst} at {at}: {} instead of {}",
                a[at],
                b[at]
            );
        }
    }
    eprintln!("worst relative error {worst_overall:.2e}");
}

#[test]
fn matrix_vector() {
    for dtype in [DType::BF16, DType::Q8] {
        for (rows, columns, tokens) in [(16, 64, 1), (576, 576, 1), (1536, 576, 2), (576, 1536, 1)]
        {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[tokens, columns]));
            let w = g.parameter("w", TensorType::new(&[rows, columns], dtype));
            let y = g.matmul_bt(x, w);
            g.set_outputs(&[y]);
            compare(g, 0, 1e-3);
        }
    }
}

/// Products wider than a tensor may be, made in parts.
#[test]
fn wide_product() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let w = g.parameter("w", TensorType::new(&[40000, 64], DType::BF16));
    let y = g.matmul_bt(x, w);
    g.set_outputs(&[y]);
    compare(g, 0, 1e-3);
}

/// Products of a weight matrix as stored, and of two activations.
#[test]
fn products() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[3, 64]));
    let w = g.parameter("w", TensorType::new(&[64, 96], DType::F32));
    let y = g.matmul(x, w);
    let a = g.input("a", TensorType::f32(&[96, 32]));
    let z = g.matmul(y, a);
    g.set_outputs(&[y, z]);
    compare(g, 0, 1e-3);
}

#[test]
fn segments() {
    // Neural Engine, CPU, Neural Engine: the gather stays on the CPU.
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 576]));
    let ids = g.input("ids", TensorType::new(&[2], DType::U32));
    let w1 = g.parameter("w1", TensorType::new(&[192, 576], DType::BF16));
    let table = g.parameter("table", TensorType::new(&[16, 192], DType::BF16));
    let a = g.matmul_bt(x, w1);
    let rows = g.gather(table, ids);
    let rows = g.reshape(rows, &[1, 384]);
    let a2 = g.reshape(a, &[1, 192]);
    let w2 = g.parameter("w2", TensorType::new(&[64, 384], DType::BF16));
    let b = g.matmul_bt(rows, w2);
    let c = g.mul(a2, a2);
    g.set_outputs(&[b, c]);
    compare(g, 1, 1e-3);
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
        compare(g, 0, 1e-3);
    }
}

#[test]
fn silu() {
    for count in [16, 1536] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[1, count]));
        let y = g.unary(Unary::Silu, x);
        g.set_outputs(&[y]);
        compare(g, 0, 2e-3);
    }
}

/// SiLU over a wide range, value by value.
#[test]
fn silu_ranges() {
    let count = 4096;
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, count]));
    let y = g.unary(Unary::Silu, x);
    g.set_outputs(&[y]);
    let Some(mut npu) = on_npu(g.clone()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    for amplitude in [1e-3, 1.0, 30.0, 200.0] {
        let x: Vec<f32> = (0..count)
            .map(|i| amplitude * (2.0 * i as f32 / count as f32 - 1.0))
            .collect();
        for session in [&mut npu, &mut cpu] {
            session.set("x", &x);
            session.run();
        }
        let (a, b) = (npu.output::<f32>(0), cpu.output::<f32>(0));
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                (a - b).abs() <= 2e-3 * b.abs().max(amplitude.min(1.0)),
                "At {}: {a} instead of {b}",
                x[i]
            );
        }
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
        compare(g, 0, 3e-3);
    }
}

/// Norms of inputs far from 1, both ways.
#[test]
fn rms_norm_ranges() {
    let count = 576;
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, count]));
    let w = g.parameter("w", TensorType::new(&[count], DType::BF16));
    let y = g.rms_norm(x, w, 1e-5);
    g.set_outputs(&[y]);
    let Some(mut npu) = on_npu(g.clone()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    let ones = vec![Bf16::from_f32(1.0); count];
    for amplitude in [1e-2, 1.0, 100.0, 1000.0] {
        let x: Vec<f32> = noise(count, 7).iter().map(|v| v * amplitude).collect();
        for session in [&mut npu, &mut cpu] {
            session.set("x", &x);
            session.set("w", &ones);
            session.run();
        }
        let (a, b) = (npu.output::<f32>(0), cpu.output::<f32>(0));
        let errors = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        let worst = errors.fold(
            0f32,
            |m, e| if e.is_nan() { f32::INFINITY } else { m.max(e) },
        );
        eprintln!("amplitude {amplitude}: off by {worst:.2e}");
        assert!(worst <= 5e-3, "Amplitude {amplitude}: off by {worst}");
    }
}

#[test]
fn chained() {
    for tokens in [1, 5] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, 576]));
        let w = g.parameter("w", TensorType::new(&[576, 576], DType::BF16));
        let y = g.matmul_bt(x, w);
        let z = g.add(x, y);
        g.set_outputs(&[y, z]);
        compare(g, 0, 1e-3);
    }
}

/// A transformer layer without attention.
#[test]
fn fused() {
    for tokens in [1, 3] {
        let mut g = Graph::new();
        let matrix = |g: &mut Graph, name: &str, rows, columns| {
            g.parameter(name, TensorType::new(&[rows, columns], DType::BF16))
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
        // Weights of the scale of a trained layer's.
        compare_scaled(g, 0, 3e-3, &[0, 0], 0.05);
    }
}

#[test]
fn rope() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 9, 64]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let y = g.rope(x, pos, 1e5);
    g.set_outputs(&[y]);
    compare_at(g, 0, 2e-3, &[0, 1, 7, 100, 1000]);
}

/// A layer's attention, with its products, through positions of a cache.
#[test]
fn attention() {
    for tokens in [1, 2] {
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
        let caches =
            ["k_cache", "v_cache"].map(|name| g.state(name, TensorType::f32(&[64, 3, 64])));
        let k = g.write(caches[0], k, pos);
        let v = g.write(caches[1], v, pos);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, 576]);
        let wo = matrix(&mut g, "o", 576);
        let o = g.matmul_bt(a, wo);
        let x = g.add(x, o);
        g.set_outputs(&[a, x]);
        let positions: Vec<u32> = (0..20).step_by(tokens).chain([40, 62]).collect();
        compare_scaled(g, 0, 5e-3, &positions, 0.05);
    }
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
    compare_at(g, 0, 5e-3, &positions);
}

/// A cache that is an output as well: the write stays on the CPU, and the
/// attention reads the whole cache.
#[test]
fn attention_over_written_state() {
    let mut g = Graph::new();
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let q = g.input("q", TensorType::f32(&[1, 3, 64]));
    let [k, v] = ["k", "v"].map(|name| {
        let x = g.input(name, TensorType::f32(&[1, 3, 64]));
        let cache = g.state(&format!("{name}_cache"), TensorType::f32(&[16, 3, 64]));
        g.write(cache, x, pos)
    });
    let a = g.attention(q, k, v, pos);
    g.set_outputs(&[a, k]);
    let positions: Vec<u32> = (0..6).collect();
    compare_at(g, 2, 5e-3, &positions);
}

/// States set by the host, then reset.
#[test]
fn states() {
    let mut g = Graph::new();
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let q = g.input("q", TensorType::f32(&[1, 1, 64]));
    let [k, v] = ["k", "v"].map(|name| {
        let x = g.input(name, TensorType::f32(&[1, 1, 64]));
        let cache = g.state(&format!("{name}_cache"), TensorType::f32(&[8, 1, 64]));
        g.write(cache, x, pos)
    });
    let a = g.attention(q, k, v, pos);
    g.set_outputs(&[a]);
    let Some(mut npu) = on_npu(g.clone()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    assert_eq!(npu.cpu_nodes(), 0);
    for session in [&mut npu, &mut cpu] {
        session.set("k_cache", &noise(8 * 64, 1));
        session.set("v_cache", &noise(8 * 64, 2));
        session.set("q", &noise(64, 3));
        session.set("k", &noise(64, 4));
        session.set("v", &noise(64, 5));
        session.set("pos", &[5u32]);
        session.run();
    }
    let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-2);
    assert!(close(npu.output(0), cpu.output(0)), "With set states");
    for session in [&mut npu, &mut cpu] {
        session.reset();
        session.run();
    }
    assert!(close(npu.output(0), cpu.output(0)), "After a reset");
}

#[test]
fn whisper_ops() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[16, 64]));
    let w = g.parameter("ln_w", TensorType::f32(&[64]));
    let b = g.parameter("ln_b", TensorType::f32(&[64]));
    let h = g.layer_norm(x, w, b, 1e-5);
    let wq = g.parameter("wq", TensorType::new(&[64, 64], DType::BF16));
    let bq = g.parameter("bq", TensorType::f32(&[64]));
    let q = g.matmul_bt(h, wq);
    let q = g.add_bias(q, bq);
    let k = g.matmul_bt(h, wq);
    let v = g.matmul_bt(h, wq);
    let v = g.add_bias(v, bq);
    let [qh, kh, vh] = [q, k, v].map(|t| g.reshape(t, &[16, 2, 32]));
    let a = g.full_attention(qh, kh, vh);
    let a = g.reshape(a, &[16, 64]);
    let y = g.add(x, a);
    let y = g.gelu(y);
    g.set_outputs(&[y]);
    compare(g, 0, 5e-3);
}
