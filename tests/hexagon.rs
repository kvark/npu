//! The Hexagon DSP against the CPU reference. Runs on Android, on a phone
//! whose DSP takes unsigned modules: `tools/android-run.sh` runs the tests
//! there. Without a DSP, on CI, the tests pass vacuously.

#![cfg(target_os = "android")]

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

/// A session of `g` on the DSP, or none on CI machines.
fn on_dsp(g: Graph) -> Option<Session> {
    let session = Session::new(g);
    if !session.has_npu() && std::env::var_os("CI").is_some() {
        eprintln!("Skipping: no DSP");
        return None;
    }
    assert!(session.has_npu(), "No DSP");
    Some(session)
}

/// Runs `g` on the DSP and the CPU, where `cpu_nodes` operations stay on the
/// CPU either way, and compares the outputs relative to their scale.
fn compare(g: Graph, cpu_nodes: usize, tolerance: f32) {
    compare_at(g, cpu_nodes, tolerance, &[0, 0]);
}

/// Like [`compare`], for a run at each position: `u32` inputs hold it, and
/// the others are random again.
fn compare_at(g: Graph, cpu_nodes: usize, tolerance: f32, positions: &[u32]) {
    let Some(mut dsp) = on_dsp(g.clone()) else {
        return;
    };
    assert_eq!(dsp.cpu_nodes(), cpu_nodes, "Operations on the CPU");
    let mut cpu = Session::new_cpu(g);
    let nodes = cpu.graph().nodes().to_vec();
    for (seed, node) in nodes.iter().enumerate() {
        let npu::Op::Parameter { name } = &node.op else {
            continue;
        };
        let values = noise(node.ty.num_elements(), seed as u32 + 1);
        match node.ty.dtype {
            DType::F32 => {
                dsp.set(name, &values);
                cpu.set(name, &values);
            }
            DType::Q8 => {
                let bytes = npu::quantize_q8(&values, *node.ty.shape.last().unwrap());
                dsp.set_bytes(name, &bytes);
                cpu.set_bytes(name, &bytes);
            }
            _ => {
                let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                dsp.set(name, &values);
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
            if node.ty.dtype == DType::U32 {
                dsp.set(name, &vec![position; count]);
                cpu.set(name, &vec![position; count]);
            } else {
                let values = noise(count, (seed + 1000 * run) as u32 + 1);
                dsp.set(name, &values);
                cpu.set(name, &values);
            }
        }
        dsp.run();
        cpu.run();
        for index in 0..cpu.graph().outputs().len() {
            let (a, b) = (dsp.output::<f32>(index), cpu.output::<f32>(index));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let errors = a.iter().zip(b).map(|(a, b)| (a - b).abs() / scale);
            let (at, worst) =
                errors.enumerate().fold(
                    (0, 0.0),
                    |m, (i, e)| if e.is_nan() || e > m.1 { (i, e) } else { m },
                );
            assert!(
                worst <= tolerance,
                "Output {index} at position {position} is off by {worst} at {at}: {} instead of {}",
                a[at],
                b[at]
            );
        }
    }
}

#[test]
fn lane_wise() {
    for count in [16, 33, 576, 1536, 4100] {
        let mut g = Graph::new();
        let a = g.input("a", TensorType::f32(&[1, count]));
        let b = g.input("b", TensorType::f32(&[1, count]));
        let sum = g.add(a, b);
        let product = g.mul(a, b);
        g.set_outputs(&[sum, product]);
        compare(g, 0, 1e-6);
    }
}

#[test]
fn silu() {
    for count in [16, 1536, 1000] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[1, count]));
        let y = g.silu(x);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-6);
    }
}

/// SiLU over a wide range, value by value.
#[test]
fn silu_ranges() {
    let count = 4096;
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, count]));
    let y = g.silu(x);
    g.set_outputs(&[y]);
    let Some(mut dsp) = on_dsp(g.clone()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    for amplitude in [1e-3, 1.0, 30.0, 80.0, 200.0] {
        let x: Vec<f32> = (0..count)
            .map(|i| amplitude * (2.0 * i as f32 / count as f32 - 1.0))
            .collect();
        dsp.set("x", &x);
        cpu.set("x", &x);
        dsp.run();
        cpu.run();
        for (i, (a, b)) in dsp
            .output::<f32>(0)
            .iter()
            .zip(cpu.output::<f32>(0))
            .enumerate()
        {
            let error = (a - b).abs() / b.abs().max(1e-3);
            assert!(error <= 1e-5, "silu({}) = {a}, not {b}", x[i]);
        }
    }
}

/// GELU over a wide range, value by value: within 1e-6 of erf's, where the
/// CPU computes it in `f64`.
#[test]
fn gelu_ranges() {
    let count = 4096;
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, count]));
    let y = g.gelu(x);
    g.set_outputs(&[y]);
    let Some(mut dsp) = on_dsp(g.clone()) else {
        return;
    };
    assert_eq!(dsp.cpu_nodes(), 0);
    let mut cpu = Session::new_cpu(g);
    for amplitude in [1e-3, 1.0, 5.0, 30.0, 200.0] {
        let x: Vec<f32> = (0..count)
            .map(|i| amplitude * (2.0 * i as f32 / count as f32 - 1.0))
            .collect();
        dsp.set("x", &x);
        cpu.set("x", &x);
        dsp.run();
        cpu.run();
        for (i, (a, b)) in dsp
            .output::<f32>(0)
            .iter()
            .zip(cpu.output::<f32>(0))
            .enumerate()
        {
            let error = (a - b).abs() / x[i].abs().max(1e-3);
            assert!(error <= 1e-6, "gelu({}) = {a}, not {b}", x[i]);
        }
    }
}

/// A bias for every row, and layer norms, as in Whisper.
#[test]
fn biases_and_layer_norms() {
    for (rows, length) in [(1, 384), (3, 1536), (750, 384), (5, 32)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[rows, length]));
        let b = g.parameter("b", TensorType::f32(&[length]));
        let w = g.parameter("w", TensorType::f32(&[length]));
        let biased = g.add_bias(x, b);
        let y = g.layer_norm(biased, w, b, 1e-5);
        g.set_outputs(&[biased, y]);
        compare(g, 0, 1e-5);
    }
}

#[test]
fn rms_norm() {
    for dtype in [DType::F32, DType::BF16] {
        for (rows, length) in [(1, 64), (1, 576), (3, 1536), (5, 32)] {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[rows, length]));
            let w = g.parameter("w", TensorType::new(&[length], dtype));
            let y = g.rms_norm(x, w, 1e-5);
            g.set_outputs(&[y]);
            compare(g, 0, 1e-6);
        }
    }
}

#[test]
fn matrix_vector() {
    for dtype in [DType::F32, DType::BF16, DType::Q8] {
        for (rows, columns, tokens) in [
            (32, 64, 1),
            (576, 576, 1),
            (1536, 576, 2),
            (576, 1536, 1),
            (192, 576, 5),
            (8192, 576, 1),
        ] {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[tokens, columns]));
            let w = g.parameter("w", TensorType::new(&[rows, columns], dtype));
            let y = g.matmul_bt(x, w);
            g.set_outputs(&[y]);
            compare(g, 0, 1e-5);
        }
    }
}

/// Products of many rows, which run on HMX for `bf16` and `int8` weights.
#[test]
fn matrices() {
    for dtype in [DType::F32, DType::BF16, DType::Q8] {
        for (rows, columns, tokens) in [
            (64, 64, 16),
            (576, 576, 33),
            (1536, 576, 64),
            (576, 1536, 100),
            (192, 576, 40),
        ] {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[tokens, columns]));
            let w = g.parameter("w", TensorType::new(&[rows, columns], dtype));
            let y = g.matmul_bt(x, w);
            g.set_outputs(&[y]);
            eprintln!("{dtype:?} {rows}x{columns}, {tokens} tokens");
            compare(g, 0, 1e-5);
        }
    }
}

/// `int8` rows of any length.
#[test]
fn odd_int8_rows() {
    for columns in [100, 200, 333] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[2, columns]));
        let w = g.parameter("w", TensorType::new(&[64, columns], DType::Q8));
        let y = g.matmul_bt(x, w);
        g.set_outputs(&[y]);
        compare(g, 0, 1e-5);
    }
}

#[test]
fn products() {
    for dtype in [DType::F32, DType::BF16] {
        for (m, k, n) in [(1, 64, 64), (3, 100, 128), (2, 576, 192)] {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[m, k]));
            let w = g.parameter("w", TensorType::new(&[k, n], dtype));
            let y = g.matmul(x, w);
            g.set_outputs(&[y]);
            compare(g, 0, 1e-5);
        }
    }
}

/// Products of two activations.
#[test]
fn activations() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[4, 64]));
    let y = g.input("y", TensorType::f32(&[96, 64]));
    let z = g.input("z", TensorType::f32(&[64, 32]));
    let bt = g.matmul_bt(x, y);
    let plain = g.matmul(x, z);
    g.set_outputs(&[bt, plain]);
    compare(g, 0, 1e-5);
}

#[test]
fn rope() {
    for (tokens, heads, dim) in [(1, 9, 64), (3, 3, 64), (2, 2, 128)] {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, heads, dim]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let y = g.rope(x, pos, 10000.0);
        g.set_outputs(&[y]);
        compare_at(g, 0, 1e-6, &[0, 7, 100]);
    }
}

/// Keys and values written to states, then attended to.
#[test]
fn attention() {
    for (tokens, heads, kv_heads, dim) in [(1, 9, 3, 64), (3, 4, 4, 32), (2, 8, 2, 128)] {
        let mut g = Graph::new();
        let q = g.input("q", TensorType::f32(&[tokens, heads, dim]));
        let k = g.input("k", TensorType::f32(&[tokens, kv_heads, dim]));
        let v = g.input("v", TensorType::f32(&[tokens, kv_heads, dim]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let cache = TensorType::f32(&[64, kv_heads, dim]);
        let k_cache = g.state("k_cache", cache.clone());
        let v_cache = g.state("v_cache", cache);
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, pos);
        g.set_outputs(&[a]);
        compare_at(g, 0, 1e-5, &[0, 1, 2, 30, 40, 60]);
    }
}

/// Attention over all rows, as in Whisper's encoder and its decoder's
/// attention to it.
#[test]
fn full_attention() {
    for (tokens, rows, heads, dim) in [(1, 64, 6, 64), (32, 96, 4, 32), (3, 32, 2, 128)] {
        let mut g = Graph::new();
        let q = g.input("q", TensorType::f32(&[tokens, heads, dim]));
        let k = g.input("k", TensorType::f32(&[rows, heads, dim]));
        let v = g.input("v", TensorType::f32(&[rows, heads, dim]));
        let a = g.full_attention(q, k, v);
        g.set_outputs(&[a]);
        compare(g, 0, 1e-5);
    }
}

/// A layer of a Llama model, as in SmolLM2: one segment after the lookup.
#[test]
fn layer() {
    for (tokens, dtype) in [(1, DType::BF16), (1, DType::Q8), (4, DType::BF16)] {
        let (hidden, heads, kv_heads, intermediate) = (576, 9, 3, 1536);
        let dim = hidden / heads;
        let mut g = Graph::new();
        let ids = g.input("ids", TensorType::new(&[tokens], DType::U32));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let embed = g.parameter("embed", TensorType::new(&[256, hidden], DType::BF16));
        let x = g.gather(embed, ids);
        let weight = |g: &mut Graph, name: &str, rows: usize, columns: usize| {
            g.parameter(name, TensorType::new(&[rows, columns], dtype))
        };
        let norm = g.parameter("norm1", TensorType::new(&[hidden], DType::BF16));
        let h = g.rms_norm(x, norm, 1e-5);
        let wq = weight(&mut g, "q", hidden, hidden);
        let wk = weight(&mut g, "k", kv_heads * dim, hidden);
        let wv = weight(&mut g, "v", kv_heads * dim, hidden);
        let q = g.matmul_bt(h, wq);
        let k = g.matmul_bt(h, wk);
        let v = g.matmul_bt(h, wv);
        let q = g.reshape(q, &[tokens, heads, dim]);
        let k = g.reshape(k, &[tokens, kv_heads, dim]);
        let v = g.reshape(v, &[tokens, kv_heads, dim]);
        let q = g.rope(q, pos, 10000.0);
        let k = g.rope(k, pos, 10000.0);
        let cache = TensorType::f32(&[128, kv_heads, dim]);
        let k_cache = g.state("k_cache", cache.clone());
        let v_cache = g.state("v_cache", cache);
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, hidden]);
        let wo = weight(&mut g, "o", hidden, hidden);
        let o = g.matmul_bt(a, wo);
        let x = g.add(x, o);
        let norm = g.parameter("norm2", TensorType::new(&[hidden], DType::BF16));
        let h = g.rms_norm(x, norm, 1e-5);
        let gate = weight(&mut g, "gate", intermediate, hidden);
        let up = weight(&mut g, "up", intermediate, hidden);
        let gate = g.matmul_bt(h, gate);
        let up = g.matmul_bt(h, up);
        let gate = g.silu(gate);
        let h = g.mul(gate, up);
        let down = weight(&mut g, "down", hidden, intermediate);
        let down = g.matmul_bt(h, down);
        let x = g.add(x, down);
        g.set_outputs(&[x]);
        compare_at(g, 1, 1e-4, &[0, 1, 5, 20]);
    }
}

/// A layer of Qwen3: heads of 128 normalized per head, the prompt's 32
/// tokens on HMX.
#[test]
fn qwen_layer() {
    for (tokens, dtype) in [(32, DType::BF16), (1, DType::BF16), (32, DType::Q8)] {
        let (hidden, heads, kv_heads, dim, intermediate) = (1024, 16, 8, 128, 3072);
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[tokens, hidden]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let weight = |g: &mut Graph, name: &str, rows: usize, columns: usize| {
            g.parameter(name, TensorType::new(&[rows, columns], dtype))
        };
        let vector = |g: &mut Graph, name: &str, n: usize| {
            g.parameter(name, TensorType::new(&[n], DType::BF16))
        };
        let norm = vector(&mut g, "norm1", hidden);
        let h = g.rms_norm(x, norm, 1e-6);
        let wq = weight(&mut g, "q", heads * dim, hidden);
        let wk = weight(&mut g, "k", kv_heads * dim, hidden);
        let wv = weight(&mut g, "v", kv_heads * dim, hidden);
        let q = g.matmul_bt(h, wq);
        let k = g.matmul_bt(h, wk);
        let v = g.matmul_bt(h, wv);
        let q = g.reshape(q, &[tokens, heads, dim]);
        let k = g.reshape(k, &[tokens, kv_heads, dim]);
        let v = g.reshape(v, &[tokens, kv_heads, dim]);
        let qn = vector(&mut g, "q_norm", dim);
        let kn = vector(&mut g, "k_norm", dim);
        let q = g.rms_norm(q, qn, 1e-6);
        let k = g.rms_norm(k, kn, 1e-6);
        let q = g.rope(q, pos, 1e6);
        let k = g.rope(k, pos, 1e6);
        let cache = TensorType::f32(&[128, kv_heads, dim]);
        let k_cache = g.state("k_cache", cache.clone());
        let v_cache = g.state("v_cache", cache);
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, heads * dim]);
        let wo = weight(&mut g, "o", hidden, heads * dim);
        let o = g.matmul_bt(a, wo);
        let x = g.add(x, o);
        let norm = vector(&mut g, "norm2", hidden);
        let h = g.rms_norm(x, norm, 1e-6);
        let gate = weight(&mut g, "gate", intermediate, hidden);
        let up = weight(&mut g, "up", intermediate, hidden);
        let gate = g.matmul_bt(h, gate);
        let up = g.matmul_bt(h, up);
        let gate = g.silu(gate);
        let h = g.mul(gate, up);
        let down = weight(&mut g, "down", hidden, intermediate);
        let down = g.matmul_bt(h, down);
        let x = g.add(x, down);
        g.set_outputs(&[x, k]);
        eprintln!("{tokens} tokens of {dtype:?}");
        compare_at(g, 0, 1e-4, &[0, 32, 64]);
    }
}

/// Whether `a` is `b`, to a step of `f32` (as sums of `qf32` give).
fn close(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .zip(b)
        .all(|(a, b)| (a - b).abs() <= 2e-7 * b.abs().max(1.0))
}

/// States keep their values between runs, and a reset zeroes them.
#[test]
fn states() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 64]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let state = g.state("s", TensorType::f32(&[4, 64]));
    let written = g.write(state, x, pos);
    let flat = g.reshape(written, &[1, 256]);
    let y = g.add(flat, flat);
    g.set_outputs(&[y]);
    let Some(mut dsp) = on_dsp(g.clone()) else {
        return;
    };
    let mut cpu = Session::new_cpu(g);
    for (position, value) in [(0u32, 1.0f32), (2, 2.0), (1, 3.0)] {
        for s in [&mut dsp, &mut cpu] {
            s.set("x", &[value; 64]);
            s.set("pos", &[position]);
            s.run();
        }
        assert!(
            close(dsp.output(0), cpu.output(0)),
            "After position {position}"
        );
    }
    dsp.reset();
    cpu.reset();
    for s in [&mut dsp, &mut cpu] {
        s.set("x", &[5.0; 64]);
        s.set("pos", &[3]);
        s.run();
    }
    assert!(close(dsp.output(0), cpu.output(0)), "After a reset");
}
