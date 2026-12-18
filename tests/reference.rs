//! Semantics of the IR operations, as computed by the CPU reference.

mod common;

use npu::{Bf16, DType, F16, Graph, Reduce, Session, TensorType, Unary};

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

/// Products of fewer, as many and more columns than threads: each output
/// once.
#[test]
fn matmul_columns_apart() {
    let (rows, k) = (1024, 832);
    for columns in [1, 2, 3, 5, 7, 16, 17, 33] {
        let mut g = Graph::new();
        let a = g.input("a", TensorType::f32(&[rows, k]));
        let b = g.input("b", TensorType::f32(&[columns, k]));
        let y = g.matmul_bt(a, b);
        g.set_outputs(&[y]);
        let b: Vec<f32> = (0..columns * k).map(|i| (i / k + 1) as f32).collect();
        let y = run(g, &[("a", &vec![1.0; rows * k]), ("b", &b)]);
        let expected = (0..rows * columns).map(|i| ((i % columns + 1) * k) as f32);
        assert!(y.iter().copied().eq(expected), "{columns} columns");
    }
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

/// Adds of more values than a thread takes, of a row that repeats and of
/// as many values, in pieces that end within rows.
#[test]
fn adds_on_threads() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::f32(&[100001, 3]));
    let b = g.input("b", TensorType::f32(&[3]));
    let y = g.add_bias(x, b);
    let y = g.add(y, x);
    g.set_outputs(&[y]);
    let x: Vec<f32> = (0..100001 * 3).map(|i| i as f32).collect();
    let y = run(g, &[("x", &x), ("b", &[0.5, 1.5, 2.5])]);
    let expected: Vec<f32> = (0..x.len())
        .map(|i| 2.0 * i as f32 + [0.5, 1.5, 2.5][i % 3])
        .collect();
    assert_eq!(y, expected);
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

/// A convolution is the product of its windows, channels last, with its
/// weights `[O, KH, KW, C]`.
#[test]
fn im2col_convolutions() {
    let wave = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<f32>>();
    for (kernel, stride, padding, [h, w]) in [
        ([3, 3], [1, 1], [1, 1], [5, 6]),
        ([3, 3], [2, 2], [1, 1], [7, 6]),
        ([7, 7], [2, 2], [3, 3], [9, 11]),
        ([1, 1], [2, 2], [0, 0], [6, 5]),
        ([2, 3], [1, 2], [0, 1], [4, 7]),
    ] {
        let (n, c, o) = (2, 3, 4);
        let [kh, kw] = kernel;
        let x = wave(n * c * h * w, 0.37);
        let weights = wave(o * c * kh * kw, 0.61);
        let mut g = Graph::new();
        let xi = g.input("x", TensorType::f32(&[n, c, h, w]));
        let wi = g.input("w", TensorType::f32(&[o, c, kh, kw]));
        let y = g.conv(xi, wi, stride, padding, 1);
        g.set_outputs(&[y]);
        let expected = run(g, &[("x", &x), ("w", &weights)]);

        let mut g = Graph::new();
        let xi = g.input("x", TensorType::f32(&[n, c, h, w]));
        let wi = g.input("w", TensorType::f32(&[o, c, kh, kw]));
        let last = g.permute(xi, &[0, 2, 3, 1]);
        let windows = g.im2col_2d(last, kernel, stride, padding);
        let wl = g.permute(wi, &[0, 2, 3, 1]);
        let wl = g.reshape(wl, &[o, kh * kw * c]);
        let y = g.matmul_bt(windows, wl);
        let [_, _, oh, ow] = expected_shape(n, o, [h, w], kernel, stride, padding);
        let y = g.reshape(y, &[n, oh, ow, o]);
        let y = g.permute(y, &[0, 3, 1, 2]);
        g.set_outputs(&[y]);
        // Sums of up to 147 products in the tens round apart.
        close(&run(g, &[("x", &x), ("w", &weights)]), &expected, 1e-3);
    }
}

fn expected_shape(
    n: usize,
    o: usize,
    [h, w]: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> [usize; 4] {
    let side = |i: usize, size| (size + 2 * padding[i] - kernel[i]) / stride[i] + 1;
    [n, o, side(0, h), side(1, w)]
}

/// Copies large enough for threads to share: permutes, windows of images
/// and their maxima, against their definitions.
#[test]
fn copies_on_threads() {
    let wave = |n: usize| {
        (0..n)
            .map(|i| (i as f32 * 0.013).sin())
            .collect::<Vec<f32>>()
    };
    let index = |shape: &[usize], at: &[usize]| {
        (shape.iter().zip(at)).fold(0, |i, (&side, &a)| i * side + a)
    };
    let from = [4, 30, 50, 60];
    let x = wave(from.iter().product());
    for perm in [[0, 2, 3, 1], [0, 3, 1, 2], [3, 1, 0, 2]] {
        let mut g = Graph::new();
        let xi = g.input("x", TensorType::f32(&from));
        let y = g.permute(xi, &perm);
        g.set_outputs(&[y]);
        let got = run(g, &[("x", &x)]);
        let to = perm.map(|a| from[a]);
        let mut at = [0; 4];
        for (i, &v) in got.iter().enumerate() {
            let mut rest = i;
            for axis in (0..4).rev() {
                at[perm[axis]] = rest % to[axis];
                rest /= to[axis];
            }
            assert_eq!(v, x[index(&from, &at)], "{perm:?} at {i}");
        }
    }

    let [n, h, w, c] = [2, 64, 64, 16];
    let x = wave(n * h * w * c);
    let mut g = Graph::new();
    let xi = g.input("x", TensorType::f32(&[n, h, w, c]));
    let y = g.im2col_2d(xi, [3, 3], [2, 2], [1, 1]);
    g.set_outputs(&[y]);
    let got = run(g, &[("x", &x)]);
    let (oh, ow) = (h / 2, w / 2);
    for (r, row) in got.chunks_exact(9 * c).enumerate() {
        let (image, i, j) = (r / (oh * ow), r / ow % oh, r % ow);
        for (k, &v) in row.iter().enumerate() {
            let (y, x0, ch) = (
                (2 * i + k / (3 * c)) as isize - 1,
                (2 * j + k / c % 3) as isize - 1,
                k % c,
            );
            let inside = (0..h as isize).contains(&y) && (0..w as isize).contains(&x0);
            let expected = match inside {
                true => x[index(&[n, h, w, c], &[image, y as usize, x0 as usize, ch])],
                false => 0.0,
            };
            assert_eq!(v, expected, "row {r}, {k}");
        }
    }

    let [n, c, h, w] = [2, 16, 64, 64];
    let x = wave(n * c * h * w);
    let mut g = Graph::new();
    let xi = g.input("x", TensorType::f32(&[n, c, h, w]));
    let y = g.max_pool(xi, [3, 3], [2, 2], [1, 1]);
    g.set_outputs(&[y]);
    let got = run(g, &[("x", &x)]);
    let (oh, ow) = (h / 2, w / 2);
    for (o, &v) in got.iter().enumerate() {
        let (plane, i, j) = (o / (oh * ow), o / ow % oh, o % ow);
        let mut max = f32::NEG_INFINITY;
        for (dy, dx) in (0..3).flat_map(|dy| (0..3).map(move |dx| (dy, dx))) {
            let (y, x0) = ((2 * i + dy) as isize - 1, (2 * j + dx) as isize - 1);
            if (0..h as isize).contains(&y) && (0..w as isize).contains(&x0) {
                max = max.max(x[(plane * h + y as usize) * w + x0 as usize]);
            }
        }
        assert_eq!(v, max, "{o}");
    }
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

/// Attention in a window takes the last rows up to each query's own, as
/// attention to those rows alone does.
#[test]
fn windowed_attention_sees_its_last_rows() {
    let q = [0.5f32, -1.0, 1.0, 2.0];
    let k: Vec<f32> = (0..12).map(|i| (i * 7 % 5) as f32 / 2.0 - 1.0).collect();
    let v: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let mut g = Graph::new();
    let qs = g.input("q", TensorType::f32(&[2, 1, 2]));
    let ks = g.input("k", TensorType::f32(&[6, 1, 2]));
    let vs = g.input("v", TensorType::f32(&[6, 1, 2]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let y = g.windowed_attention(qs, ks, vs, pos, 2);
    g.set_outputs(&[y]);
    let mut s = Session::new_cpu(g);
    s.set("q", &q);
    s.set("k", &k);
    s.set("v", &v);
    s.set("pos", &[3u32]);
    s.run();
    // Query t, at row 3 + t, sees rows 2 + t and 3 + t.
    let mut expected = Vec::new();
    for t in 0..2 {
        let mut g = Graph::new();
        let qs = g.input("q", TensorType::f32(&[1, 1, 2]));
        let ks = g.input("k", TensorType::f32(&[2, 1, 2]));
        let vs = g.input("v", TensorType::f32(&[2, 1, 2]));
        let y = g.full_attention(qs, ks, vs);
        g.set_outputs(&[y]);
        let rows = (2 + t) * 2..(4 + t) * 2;
        let inputs: [(&str, &[f32]); 3] = [
            ("q", &q[t * 2..][..2]),
            ("k", &k[rows.clone()]),
            ("v", &v[rows]),
        ];
        expected.extend(run(g, &inputs));
    }
    close(s.output::<f32>(0), &expected, 1e-6);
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

/// Functions of each value, and of each row.
#[test]
fn functions_and_rows() {
    let mut g = Graph::new();
    let x = g.constant(&[2, 3], &[-1.0f32, 0.0, 2.0, 3.0, -4.0, 0.5]);
    let relu = g.unary(Unary::Relu, x);
    let affine = g.affine(x, 2.0, 1.0);
    let sum = g.reduce(Reduce::Sum, x);
    let max = g.reduce(Reduce::Max, x);
    let (ones, zeros) = (
        g.constant(&[3], &[1.0f32; 3]),
        g.constant(&[3], &[0.0f32; 3]),
    );
    let norm = g.layer_norm(x, ones, zeros, 0.0);
    let y = g.constant(&[5], &[0.1f32, 0.5, 1.0, -2.0, 1.0]);
    let erf = g.unary(Unary::Erf, y);
    let gelu = g.unary(Unary::Gelu, y);
    g.set_outputs(&[relu, affine, sum, max, norm, erf, gelu]);
    let mut s = Session::new_cpu(g);
    s.run();
    assert_eq!(s.output::<f32>(0), [0.0, 0.0, 2.0, 3.0, 0.0, 0.5]);
    assert_eq!(s.output::<f32>(1), [-1.0, 1.0, 5.0, 7.0, -7.0, 2.0]);
    assert_eq!(s.output::<f32>(2), [1.0, -0.5]);
    assert_eq!(s.output::<f32>(3), [2.0, 3.0]);
    // Rows of mean 0 and variance 1.
    for row in s.output::<f32>(4).chunks(3) {
        let mean = row.iter().sum::<f32>() / 3.0;
        let variance = row.iter().map(|v| v * v).sum::<f32>() / 3.0;
        assert!(
            mean.abs() < 1e-6 && (variance - 1.0).abs() < 1e-6,
            "{row:?}"
        );
    }
    // Erf of the first four, GELU of the last.
    let want = [
        0.112462916,
        0.520499878,
        0.842700793,
        -0.995322265,
        0.841344746,
    ];
    let got = s.output::<f32>(5)[..4]
        .iter()
        .chain(&s.output::<f32>(6)[4..]);
    for (&got, want) in got.zip(want) {
        let error = (got as f64 - want).abs();
        assert!(error <= 3e-7 * want.abs(), "{got} for {want}");
    }
}

/// Windows of convolutions and pooling, with padding and groups.
#[test]
fn convolution_and_pooling() {
    let mut g = Graph::new();
    // A channel of 0..9, and one of ones.
    let values: Vec<f32> = (0..9).map(|v| v as f32).chain([1.0; 9]).collect();
    let x = g.constant(&[1, 2, 3, 3], &values);
    let w = g.constant(&[1, 2, 2, 2], &[1.0f32; 8]);
    let sums = g.conv(x, w, [1, 1], [0, 0], 1);
    let w = g.constant(&[2, 1, 1, 1], &[2.0f32, 3.0]);
    let centers = g.conv(x, w, [2, 2], [1, 1], 2);
    let max = g.max_pool(x, [2, 2], [2, 2], [1, 1]);
    g.set_outputs(&[sums, centers, max]);
    let mut s = Session::new_cpu(g);
    s.run();
    assert_eq!(s.output::<f32>(0), [12.0, 16.0, 24.0, 28.0]);
    let center = |v| [0.0, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(s.output::<f32>(1), [center(8.0), center(3.0)].concat());
    assert_eq!(s.output::<f32>(2), [0.0, 2.0, 6.0, 8.0, 1.0, 1.0, 1.0, 1.0]);
}

/// Joins, parts, products in batches, and attention to every row.
#[test]
fn concat_slice_batches_attention() {
    let mut g = Graph::new();
    let a = g.constant(&[2, 1, 2], &[1.0f32, 2.0, 3.0, 4.0]);
    let values: Vec<f32> = (5..13).map(|v| v as f32).collect();
    let b = g.constant(&[2, 2, 2], &values);
    let joined = g.concat(&[a, b], 1);
    let part = g.slice(joined, 1, 1, 2);
    let products = g.matmul_bt(a, b);
    // Equal keys give a plain average of the values each query sees.
    let q = g.constant(&[2, 1, 2], &[0.0f32; 4]);
    let kv = g.constant(&[3, 1, 2], &[1.0f32, 2.0, 3.0, 6.0, 5.0, 10.0]);
    let full = g.full_attention(q, kv, kv);
    let pos = g.constant(&[1], &[0u32]);
    let causal = g.attention(q, kv, kv, pos);
    g.set_outputs(&[joined, part, products, full, causal]);
    let mut s = Session::new_cpu(g);
    s.run();
    let want = [
        1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0,
    ];
    assert_eq!(s.output::<f32>(0), want);
    assert_eq!(s.output::<f32>(1), values);
    assert_eq!(s.output::<f32>(2), [17.0, 23.0, 67.0, 81.0]);
    assert_eq!(s.output::<f32>(3), [3.0, 6.0, 3.0, 6.0]);
    assert_eq!(s.output::<f32>(4), [1.0, 2.0, 2.0, 4.0]);
}

/// Comparisons fail on values that are not finite, and pass on zeros.
#[test]
fn comparisons() {
    let b = [0.5, -2.0, 1.0];
    assert_eq!(common::worst(&[0.0; 3], &[0.0; 3]), (0, 0.0));
    assert_eq!(common::worst(&b, &b), (0, 0.0));
    assert_eq!(common::worst(&[0.5, -2.0, 0.0], &b), (2, 0.5));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(common::worst(&[0.5, bad, 1.0], &b), (1, f32::INFINITY));
    }
}

/// Values of the CPU's pool are aligned to cache lines.
#[test]
fn values_aligned() {
    let mut g = Graph::new();
    let x = g.input("x", TensorType::new(&[3], DType::BF16));
    let y = g.input("y", TensorType::f32(&[5]));
    g.set_outputs(&[x, y]);
    let s = Session::new_cpu(g);
    assert_eq!(s.output::<Bf16>(0).as_ptr() as usize % 64, 0);
    assert_eq!(s.output::<f32>(1).as_ptr() as usize % 64, 0);
}

/// Native `BF16` and `F16` activations, KV-cache states, and `Op::Cast` match
/// the equivalent `f32` graph within half-float rounding.
#[test]
fn half_float_ops() {
    let build = |dtype: DType| {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::new(&[2, 4], dtype));
        let w = g.parameter("w", TensorType::new(&[4, 4], dtype));
        let nw = g.parameter("nw", TensorType::new(&[4], dtype));
        let nb = g.parameter("nb", TensorType::new(&[4], dtype));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let n = g.rms_norm(x, nw, 1e-5);
        let ln = g.layer_norm(x, nw, nb, 1e-5);
        let y = g.matmul_bt(n, w);
        let y = g.add(y, ln);
        let y = g.silu(y);
        let heads = g.reshape(y, &[2, 1, 4]);
        let r = g.rope(heads, pos, 10000.0);
        let k_cache = g.state("k", TensorType::new(&[4, 1, 4], dtype));
        let v_cache = g.state("v", TensorType::new(&[4, 1, 4], dtype));
        let k = g.write(k_cache, r, pos);
        let v = g.write(v_cache, heads, pos);
        let a = g.attention(r, k, v, pos);
        let joined = g.concat(&[a, heads], 1);
        let sliced = g.slice(joined, 1, 0, 1);
        let out = g.cast(sliced, DType::F32);
        g.set_outputs(&[out, a]);
        g
    };

    let x_f32 = [0.5f32, -1.0, 0.25, 0.75, -0.5, 0.25, 1.0, -0.75];
    let w_f32 = [
        0.5f32, -0.25, 0.75, 0.25, -0.5, 0.5, 0.25, -0.75, 0.25, 0.75, -0.5, 0.5, 0.75, 0.25,
        -0.25, -0.5,
    ];
    let nw_f32 = [1.0f32, 0.5, 1.5, 0.75];
    let nb_f32 = [0.1f32, -0.2, 0.3, -0.1];

    let mut ref_s = Session::new_cpu(build(DType::F32));
    ref_s.set("x", &x_f32);
    ref_s.set("w", &w_f32);
    ref_s.set("nw", &nw_f32);
    ref_s.set("nb", &nb_f32);
    ref_s.set("pos", &[0u32]);
    ref_s.run();
    let expected = ref_s.output::<f32>(0).to_vec();

    for (dtype, tol) in [(DType::BF16, 2e-2), (DType::F16, 5e-3)] {
        let mut s = Session::new_cpu(build(dtype));
        match dtype {
            DType::BF16 => {
                s.set("x", &x_f32.map(Bf16::from_f32));
                s.set("w", &w_f32.map(Bf16::from_f32));
                s.set("nw", &nw_f32.map(Bf16::from_f32));
                s.set("nb", &nb_f32.map(Bf16::from_f32));
            }
            DType::F16 => {
                s.set("x", &x_f32.map(F16::from_f32));
                s.set("w", &w_f32.map(F16::from_f32));
                s.set("nw", &nw_f32.map(F16::from_f32));
                s.set("nb", &nb_f32.map(F16::from_f32));
            }
            _ => unreachable!(),
        }
        s.set("pos", &[0u32]);
        s.run();
        let got = s.output::<f32>(0);
        let (_, worst) = common::worst(got, &expected);
        assert!(
            worst <= tol,
            "{dtype:?} off by {worst}: {got:?} vs {expected:?}"
        );
        // Native half-float output matches the cast output.
        let native: Vec<f32> = match dtype {
            DType::BF16 => s.output::<Bf16>(1).iter().map(|v| v.to_f32()).collect(),
            DType::F16 => s.output::<F16>(1).iter().map(|v| v.to_f32()).collect(),
            _ => unreachable!(),
        };
        assert_eq!(got, &native[..]);
    }
}

/// Every function at two or three points, to nine digits from elsewhere.
#[test]
fn unary_values() {
    let points = [0.25f32, 2.0, -1.5];
    let expected: [(Unary, &[f32]); 16] = [
        (Unary::Neg, &[-0.25, -2.0, 1.5]),
        (Unary::Abs, &[0.25, 2.0, 1.5]),
        (Unary::Exp, &[1.284_025_4, 7.389_056, 0.223_130_16]),
        (Unary::Log, &[-1.386_294_4, std::f32::consts::LN_2]),
        (Unary::Recip, &[4.0, 0.5, -0.666_666_7]),
        (Unary::Sqrt, &[0.5, std::f32::consts::SQRT_2]),
        (Unary::Rsqrt, &[2.0, 0.707_106_77]),
        (Unary::Erf, &[0.276_326_4, 0.995_322_3, -0.966_105_16]),
        (Unary::Sin, &[0.247_403_96, 0.909_297_4, -0.997_495]),
        (Unary::Cos, &[0.968_912_4, -0.416_146_84, 0.070_737_2]),
        (Unary::Tanh, &[0.244_918_66, 0.964_027_6, -0.905_148_27]),
        (Unary::Sigmoid, &[0.562_176_5, 0.880_797_1, 0.182_425_52]),
        (Unary::Relu, &[0.25, 2.0, 0.0]),
        (Unary::Silu, &[0.140_544_12, 1.761_594_2, -0.273_638_28]),
        (Unary::Gelu, &[0.149_676_59, 1.954_499_7, -0.100_210_8]),
        (Unary::GeluTanh, &[0.149_675_35, 1.954_597_7, -0.100_428_42]),
    ];
    for (f, expected) in expected {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[expected.len()]));
        let y = g.unary(f, x);
        g.set_outputs(&[y]);
        let y = run(g, &[("x", &points[..expected.len()])]);
        for (y, e) in y.iter().zip(expected) {
            assert!((y - e).abs() <= 1e-6 * e.abs(), "{f:?}: {y} for {e}");
        }
    }
}

/// Products with a matrix and its rows, in each type that weights take.
#[test]
fn weights_of_every_type() {
    let columns = 32;
    let mut w = vec![0.0f32; 2 * columns];
    (w[0], w[1], w[columns + 2], w[columns + 31]) = (3.0, -2.0, 2.0, 4.0);
    // Scales of the rows, and integers.
    let mut q8 = [0.5f32, 2.0].map(f32::to_le_bytes).concat();
    q8.extend((w.iter().enumerate()).map(|(i, &v)| [v * 2.0, v / 2.0][i / columns] as i8 as u8));
    // Scales, zeros of 7 and 1, and nibbles, the low first.
    let scales = [0.5f32, 2.0].map(|s| Bf16::from_f32(s).0.to_le_bytes());
    let mut q4 = scales.concat();
    q4.extend([7, 1]);
    let nibble = |i: usize| [w[i] * 2.0 + 7.0, w[i] / 2.0 + 1.0][i / columns] as u8;
    q4.extend((0..columns).map(|i| nibble(2 * i) | nibble(2 * i + 1) << 4));
    // A palette, scales of the rows, and indices, the low first.
    let palette = [0.0, 6.0, -4.0, 1.0, 2.0];
    let entries = (0..npu::P4_PALETTE).map(|i| palette.get(i).copied().unwrap_or(9.0));
    let mut p4: Vec<u8> = (entries.flat_map(|v| Bf16::from_f32(v).0.to_le_bytes())).collect();
    p4.extend([0.5f32, 2.0].map(f32::to_le_bytes).concat());
    let index = |i: usize| {
        let value = w[i] / [0.5, 2.0][i / columns];
        palette.iter().position(|&p| p == value).unwrap() as u8
    };
    p4.extend((0..columns).map(|i| index(2 * i) | index(2 * i + 1) << 4));
    let bytes = |dtype| -> Vec<u8> {
        let values = w.iter();
        match dtype {
            DType::F32 => values.flat_map(|v| v.to_le_bytes()).collect(),
            DType::BF16 => (values.flat_map(|&v| Bf16::from_f32(v).0.to_le_bytes())).collect(),
            DType::F16 => (values.flat_map(|&v| F16::from_f32(v).0.to_le_bytes())).collect(),
            DType::Q8 => q8.clone(),
            DType::Q4 => q4.clone(),
            DType::P4 => p4.clone(),
            DType::U32 => unreachable!(),
        }
    };
    // 1 to 32, then ones but for -1 in the second column.
    let mut x: Vec<f32> = (1..=columns).map(|i| i as f32).collect();
    x.extend((0..columns).map(|i| if i == 1 { -1.0 } else { 1.0 }));
    let dtypes = [
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::Q8,
        DType::Q4,
        DType::P4,
    ];
    for dtype in dtypes {
        let mut g = Graph::new();
        let matrix = g.parameter("w", TensorType::new(&[2, columns], dtype));
        let input = g.input("x", TensorType::f32(&[2, columns]));
        let ids = g.constant(&[3], &[1u32, 0, 1]);
        let outputs = [g.matmul_bt(input, matrix), g.gather(matrix, ids)];
        g.set_outputs(&outputs);
        let mut s = Session::new_cpu(g);
        s.set_bytes("w", &bytes(dtype));
        s.set("x", &x);
        s.run();
        assert_eq!(s.output::<f32>(0), [-1.0, 134.0, 5.0, 6.0], "{dtype:?}");
        let (first, second) = w.split_at(columns);
        let rows = [second, first, second].concat();
        assert_eq!(s.output::<f32>(1), rows, "{dtype:?}");
    }
}

#[test]
fn products_by_hand() {
    let mut g = Graph::new();
    let a = g.constant(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
    let b = g.constant(&[2, 3], &[1.0f32, 0.0, 2.0, -1.0, 3.0, 1.0]);
    let c = g.constant(&[2, 2], &[4.0f32, -5.0, 0.5, 0.0]);
    let outputs = [g.matmul(a, b), g.mul(a, c)];
    g.set_outputs(&outputs);
    let mut s = Session::new_cpu(g);
    s.run();
    assert_eq!(s.output::<f32>(0), [-1.0, 6.0, 4.0, -1.0, 12.0, 10.0]);
    assert_eq!(s.output::<f32>(1), [4.0, -10.0, 1.5, 0.0]);
}

/// Norms whose `eps` makes their roots whole.
#[test]
fn norms_by_hand() {
    let mut g = Graph::new();
    let x = g.constant(&[2, 2], &[3.0f32, 4.0, -4.0, 3.0]);
    let w = g.constant(&[2], &[2.0f32, 0.5]);
    // The root of (9 + 16) / 2 + 3.5 is 4.
    let rms = g.rms_norm(x, w, 3.5);
    let x = g.constant(&[1, 4], &[1.0f32, 2.0, 3.0, 4.0]);
    let w = g.constant(&[4], &[3.0f32, 3.0, 3.0, 6.0]);
    let b = g.constant(&[4], &[0.0f32, 1.0, 0.0, 0.0]);
    // The root of a variance of 1.25 and 1 is 1.5.
    let layer = g.layer_norm(x, w, b, 1.0);
    g.set_outputs(&[rms, layer]);
    let mut s = Session::new_cpu(g);
    s.run();
    close(s.output::<f32>(0), &[1.5, 0.5, -2.0, 0.375], 1e-6);
    close(s.output::<f32>(1), &[-3.0, 0.0, 1.0, 6.0], 1e-6);
}

/// Pairs half a head apart turn by `position` and by `position / 100`.
#[test]
fn rope_values() {
    let mut g = Graph::new();
    let x = g.constant(&[2, 1, 4], &[1.0f32, 2.0, 3.0, 4.0].repeat(2));
    let pos = g.constant(&[1], &[1u32]);
    let y = g.rope(x, pos, 10000.0);
    g.set_outputs(&[y]);
    let expected = [
        [-1.984_110_6, 1.959_900_7, 2.462_377_9, 4.019_799_7],
        [-3.144_039_1, 1.919_605_3, -0.339_143_08, 4.039_197_4],
    ];
    close(&run(g, &[]), &expected.concat(), 1e-6);
}

/// Heads whose scores, over the root of 4, are logarithms: weights of 3 to
/// 1, then 1 to 7. Both take the only head of keys and values.
#[test]
fn attention_weights() {
    let mut g = Graph::new();
    let q = g.constant(&[1, 2, 4], &[2.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    let (a, b) = (3f32.ln(), 7f32.ln());
    let k = g.constant(&[2, 1, 4], &[a, 0.0, 0.0, 0.0, 0.0, b, 0.0, 0.0]);
    let v = g.constant(&[2, 1, 4], &[4.0f32, 0.0, 0.0, 1.0, 0.0, 8.0, 0.0, 1.0]);
    let y = g.full_attention(q, k, v);
    g.set_outputs(&[y]);
    let expected = [3.0, 2.0, 0.0, 1.0, 0.5, 7.0, 0.0, 1.0];
    close(&run(g, &[]), &expected, 1e-5);
}
