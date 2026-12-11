//! Semantics of the IR operations, as computed by the CPU reference.

use npu::{Bf16, DType, Graph, Session, TensorType};

#[test]
fn matmul_bf16_weights() {
    let mut g = Graph::new();
    let a = g.input("a", TensorType::f32(&[1, 2]));
    let w = g.parameter("w", TensorType::new(&[3, 2], DType::BF16));
    let y = g.matmul_bt(a, w);
    g.set_outputs(&[y]);
    let mut s = Session::new_cpu(g);
    s.set("a", &[1.0f32, 2.0]);
    let w: Vec<Bf16> = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5].map(Bf16::from_f32).to_vec();
    s.set("w", &w);
    s.run();
    assert_eq!(s.output::<f32>(0), [5.0, 11.0, 0.0]);
}

#[test]
fn rope_at_origin_is_identity() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 2, 4]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let y = g.rope(x, pos, 10000.0);
    g.set_outputs(&[y]);
    let mut s = Session::new_cpu(g);
    let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
    s.set("x", &data);
    s.set("pos", &[0u32]);
    s.run();
    assert_eq!(s.output::<f32>(0), data);
}

/// A cache written in one run is attended to in the next.
#[test]
fn attention_over_state() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 1, 2]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let cache = g.state("cache", TensorType::f32(&[4, 1, 2]));
    let cache = g.write(cache, x, pos);
    // Equal keys give a plain average of the values seen so far.
    let zero = g.input("zero", TensorType::f32(&[1, 1, 2]));
    let y = g.attention(zero, cache, cache, pos);
    g.set_outputs(&[y]);
    let mut s = Session::new_cpu(g);
    s.set("zero", &[0.0f32; 2]);
    let mut outputs = Vec::new();
    for (i, value) in [[1.0f32, 2.0], [3.0, 6.0]].iter().enumerate() {
        s.set("x", value);
        s.set("pos", &[i as u32]);
        s.run();
        outputs.push(s.output::<f32>(0).to_vec());
    }
    assert_eq!(outputs, [[1.0, 2.0], [2.0, 4.0]]);
}

fn run(g: Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    let mut s = Session::new_cpu(g);
    for (name, data) in inputs {
        s.set(name, data);
    }
    s.run();
    s.output::<f32>(0).to_vec()
}

fn close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance, "{i}: {x} and {y}");
    }
}

#[test]
fn bias_repeats_over_rows() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[2, 3]));
    let b = g.input("b", TensorType::f32(&[3]));
    let y = g.add_bias(x, b);
    g.set_outputs(&[y]);
    let y = run(
        g,
        &[
            ("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ("b", &[10.0, 20.0, 30.0]),
        ],
    );
    assert_eq!(y, [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
}

#[test]
fn gelu_values() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[4]));
    let y = g.gelu(x);
    g.set_outputs(&[y]);
    let y = run(g, &[("x", &[0.0, 1.0, -1.0, 3.0])]);
    // x Φ(x), from tables of the normal distribution.
    close(&y, &[0.0, 0.8413447, -0.15865526, 2.9959502], 1e-6);
}

#[test]
fn layer_norm_values() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[1, 4]));
    let w = g.input("w", TensorType::f32(&[4]));
    let b = g.input("b", TensorType::f32(&[4]));
    let y = g.layer_norm(x, w, b, 0.0);
    g.set_outputs(&[y]);
    let inputs = [
        ("x", &[1.0f32, 2.0, 3.0, 4.0][..]),
        ("w", &[1.0, 1.0, 2.0, 2.0]),
        ("b", &[0.0, 1.0, 0.0, 1.0]),
    ];
    // Mean 2.5, variance 1.25.
    let s = 1.25f32.sqrt();
    close(
        &run(g, &inputs),
        &[-1.5 / s, 1.0 - 0.5 / s, 1.0 / s, 1.0 + 3.0 / s],
        1e-6,
    );
}

#[test]
fn im2col_windows() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[4, 2]));
    let y = g.im2col(x, 3, 2);
    g.set_outputs(&[y]);
    let data: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    // Rows -1, 0, 1 and 1, 2, 3 of x.
    let y = run(g, &[("x", &data)]);
    assert_eq!(
        y,
        [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
}

/// Full attention of a query is causal attention from the last row.
#[test]
fn full_attention_sees_all_rows() {
    let build = |full: bool| {
        let mut g = Graph::new();
        let q = g.input("q", TensorType::f32(&[1, 2, 2]));
        let k = g.input("k", TensorType::f32(&[3, 1, 2]));
        let v = g.input("v", TensorType::f32(&[3, 1, 2]));
        let y = if full {
            g.full_attention(q, k, v)
        } else {
            let pos = g.parameter("pos", TensorType::new(&[1], DType::U32));
            g.attention(q, k, v, pos)
        };
        g.set_outputs(&[y]);
        let mut s = Session::new_cpu(g);
        s.set("q", &[0.5f32, -1.0, 1.0, 2.0]);
        s.set("k", &[1.0f32, 0.0, 0.0, 1.0, -1.0, 1.0]);
        s.set("v", &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        if !full {
            s.set("pos", &[2u32]);
        }
        s.run();
        s.output::<f32>(0).to_vec()
    };
    assert_eq!(build(true), build(false));
}

/// Constants, broadcasts and permutations put values where their shapes
/// say.
#[test]
fn constant_broadcast_permute() {
    let mut g = Graph::new();
    let c = g.constant(&[2, 1], &[1.0f32, 2.0]);
    let b = g.broadcast(c, &[2, 3]);
    let values: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let x = g.constant(&[2, 3, 4], &values);
    let p = g.permute(x, &[2, 0, 1]);
    g.set_outputs(&[b, p]);
    let mut s = Session::new_cpu(g);
    s.run();
    assert_eq!(s.output::<f32>(0), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    // Element `[a, b, c]` of the result is `[b, c, a]` of `x`.
    let want: Vec<f32> = (0..4)
        .flat_map(|a| (0..2).flat_map(move |b| (0..3).map(move |c| (b * 12 + c * 4 + a) as f32)))
        .collect();
    assert_eq!(s.output::<f32>(1), want);
}
