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
