//! Reference implementation of every operation on the host CPU.
//!
//! It defines what the operations compute, runs whatever a device cannot,
//! and is what device results are checked against.

use crate::{
    ir::{
        Bf16, DType, F16, Graph, Node, NodeId, Op, Q4_BLOCK, Q4Blocks, Reduce, TensorType, Unary,
    },
    palette,
};

/// A value as stored in memory, readable as `f32`.
pub trait Scalar: Copy + Send + Sync {
    fn to_f32(self) -> f32;
}

impl Scalar for f32 {
    fn to_f32(self) -> f32 {
        self
    }
}

impl Scalar for Bf16 {
    fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

impl Scalar for F16 {
    fn to_f32(self) -> f32 {
        F16::to_f32(self)
    }
}

impl Scalar for i8 {
    fn to_f32(self) -> f32 {
        self as f32
    }
}

/// Storage of one tensor.
#[derive(Clone, Copy)]
pub(crate) struct Tensor<'a> {
    pub data: *mut u8,
    pub ty: &'a TensorType,
}

impl Tensor<'_> {
    /// # Safety
    /// The storage holds `ty` and nothing else accesses it mutably.
    unsafe fn slice<T>(&self) -> &[T] {
        let len = self.ty.size() / size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.data as *const T, len) }
    }

    /// The scales and the integers of a [`DType::Q8`] tensor.
    ///
    /// # Safety
    /// As for [`Self::slice`].
    unsafe fn q8(&self) -> (&[f32], &[i8]) {
        let count = self.ty.num_elements();
        let rows = count / self.ty.shape[self.ty.shape.len() - 1];
        unsafe {
            let scales = std::slice::from_raw_parts(self.data as *const f32, rows);
            let values = std::slice::from_raw_parts(self.data.add(rows * 4) as *const i8, count);
            (scales, values)
        }
    }

    /// # Safety
    /// The storage holds `ty` and nothing else accesses it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut<T>(&self) -> &mut [T] {
        let len = self.ty.size() / size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.data as *mut T, len) }
    }
}

/// Raw-element data movement for `F32` (`u32`) and `BF16`/`F16` (`u16`).
unsafe fn execute_copy<T: Copy + Default + Send + Sync>(
    node: &Node,
    inputs: &[Tensor],
    output: Tensor,
) {
    let shape = |i: usize| &inputs[i].ty.shape[..];
    unsafe {
        let out = output.slice_mut::<T>();
        match node.op {
            Op::Broadcast => {
                let (x, from, to) = (inputs[0].slice::<T>(), shape(0), &node.ty.shape);
                for (i, out) in out.iter_mut().enumerate() {
                    // Coordinates from the last axis; repeated axes read 0.
                    let (mut rest, mut source, mut stride) = (i, 0, 1);
                    for (&f, &t) in from.iter().zip(to).rev() {
                        if f != 1 {
                            source += rest % t * stride;
                        }
                        rest /= t;
                        stride *= f;
                    }
                    *out = x[source];
                }
            }
            Op::Permute { ref perm } => {
                let (x, from) = (inputs[0].slice::<T>(), shape(0));
                let mut strides = vec![1; from.len()];
                for axis in (1..from.len()).rev() {
                    strides[axis - 1] = strides[axis] * from[axis];
                }
                // Rows of the last axis of the result, each from one start
                // at one stride of `x`.
                let (to, last) = (&node.ty.shape, node.ty.shape.len() - 1);
                let (run, step) = (to[last], strides[perm[last]]);
                let rows = (COPY_PIECE / run).max(1);
                parallel(out, rows * run, LANE_WORK * out.len(), |i, piece| {
                    for (r, row) in piece.chunks_mut(run).enumerate() {
                        let (mut rest, mut source) = (i * rows + r, 0);
                        for (&t, &axis) in to[..last].iter().zip(&perm[..last]).rev() {
                            source += rest % t * strides[axis];
                            rest /= t;
                        }
                        match step {
                            1 => row.copy_from_slice(&x[source..][..run]),
                            _ => {
                                for (j, out) in row.iter_mut().enumerate() {
                                    *out = x[source + j * step];
                                }
                            }
                        }
                    }
                });
            }
            Op::Concat { axis } => {
                // A block of each input in turn, at each index of the axes
                // before `axis`.
                let inner: usize = node.ty.shape[axis + 1..].iter().product();
                let mut at = 0;
                while at < out.len() {
                    for input in inputs {
                        let block = input.ty.shape[axis] * inner;
                        let index = at / (node.ty.shape[axis] * inner);
                        let source = &input.slice::<T>()[index * block..][..block];
                        out[at..at + block].copy_from_slice(source);
                        at += block;
                    }
                }
            }
            Op::Slice { axis, start } => {
                let inner: usize = shape(0)[axis + 1..].iter().product();
                let (whole, part) = (shape(0)[axis] * inner, node.ty.shape[axis] * inner);
                let blocks = inputs[0].slice::<T>().chunks_exact(whole);
                for (o, block) in out.chunks_exact_mut(part).zip(blocks) {
                    o.copy_from_slice(&block[start * inner..][..part]);
                }
            }
            Op::Im2col {
                kernel: [kh, kw],
                stride,
                padding,
            } => {
                let &[_, h, w, c] = shape(0) else {
                    unreachable!()
                };
                let x = inputs[0].slice::<T>();
                let ow = (w + 2 * padding[1] - kw) / stride[1] + 1;
                let oh = (h + 2 * padding[0] - kh) / stride[0] + 1;
                // Index along a side of the window's `k`th pixel at `o`.
                let at = |o: usize, k: usize, side: usize, axis: usize| {
                    (stride[axis] * o + k)
                        .checked_sub(padding[axis])
                        .filter(|&i| i < side)
                };
                let length = kh * kw * c;
                let rows = (COPY_PIECE / length).max(1);
                parallel(out, rows * length, LANE_WORK * out.len(), |piece, block| {
                    for (r, row) in block.chunks_exact_mut(length).enumerate() {
                        let r = piece * rows + r;
                        let (image, i, j) = (r / (oh * ow), r / ow % oh, r % ow);
                        for (y, line) in row.chunks_exact_mut(kw * c).enumerate() {
                            let Some(y) = at(i, y, h, 0) else {
                                line.fill(T::default());
                                continue;
                            };
                            let source = &x[(image * h + y) * w * c..][..w * c];
                            // Pixels of the line inside the image are one run.
                            let first = (0..kw).find(|&k| at(j, k, w, 1).is_some());
                            let last = (0..kw).rev().find(|&k| at(j, k, w, 1).is_some());
                            let (Some(first), Some(last)) = (first, last) else {
                                line.fill(T::default());
                                continue;
                            };
                            let start = at(j, first, w, 1).unwrap() * c;
                            line[..first * c].fill(T::default());
                            line[first * c..(last + 1) * c]
                                .copy_from_slice(&source[start..][..(last + 1 - first) * c]);
                            line[(last + 1) * c..].fill(T::default());
                        }
                    }
                });
            }
            Op::Write => {
                let value = inputs[1].slice::<T>();
                let start = inputs[2].slice::<u32>()[0] as usize * (value.len() / shape(1)[0]);
                out[start..start + value.len()].copy_from_slice(value);
            }
            _ => unreachable!(),
        }
    }
}

/// Reads a float tensor as `&[f32]`, widening `BF16`/`F16` into `scratch`.
unsafe fn as_f32<'a>(t: Tensor<'a>, scratch: &'a mut Option<Vec<f32>>) -> &'a [f32] {
    unsafe {
        match t.ty.dtype {
            DType::F32 => std::slice::from_raw_parts(t.data as *const f32, t.ty.num_elements()),
            DType::BF16 => {
                let buf = scratch.insert(t.slice::<Bf16>().iter().map(|v| v.to_f32()).collect());
                buf.as_slice()
            }
            DType::F16 => {
                let buf = scratch.insert(t.slice::<F16>().iter().map(|v| v.to_f32()).collect());
                buf.as_slice()
            }
            other => unreachable!("expected float tensor, got {other:?}"),
        }
    }
}

/// Writes `f32` values into a `BF16` or `F16` output tensor.
unsafe fn store_float(src: &[f32], dst: Tensor) {
    unsafe {
        match dst.ty.dtype {
            DType::BF16 => {
                for (o, &v) in dst.slice_mut::<Bf16>().iter_mut().zip(src) {
                    *o = Bf16::from_f32(v);
                }
            }
            DType::F16 => {
                for (o, &v) in dst.slice_mut::<F16>().iter_mut().zip(src) {
                    *o = F16::from_f32(v);
                }
            }
            other => unreachable!("expected half-float output, got {other:?}"),
        }
    }
}

/// Computes `node` from its `inputs` into `output`. Nodes whose result
/// aliases an input are updated in place, with `output` pointing there.
///
/// # Safety
/// Tensors must match the node's types, and `output` must not overlap the
/// inputs other than through [`Op::alias`].
pub(crate) unsafe fn execute(node: &Node, inputs: &[Tensor], output: Tensor) {
    let dtype = |i: usize| inputs[i].ty.dtype;
    let shape = |i: usize| &inputs[i].ty.shape[..];
    unsafe {
        match node.op {
            Op::Input { .. }
            | Op::Parameter { .. }
            | Op::State { .. }
            | Op::Constant { .. }
            | Op::Reshape => unreachable!(),
            Op::Broadcast
            | Op::Permute { .. }
            | Op::Concat { .. }
            | Op::Slice { .. }
            | Op::Im2col { .. }
            | Op::Write => {
                match node.ty.dtype.size() {
                    4 => execute_copy::<u32>(node, inputs, output),
                    2 => execute_copy::<u16>(node, inputs, output),
                    s => unreachable!("copy of {s}-byte elements"),
                }
                return;
            }
            Op::Cast => {
                let mut scratch = None;
                let src = as_f32(inputs[0], &mut scratch);
                match output.ty.dtype {
                    DType::F32 => output.slice_mut::<f32>().copy_from_slice(src),
                    DType::BF16 | DType::F16 => store_float(src, output),
                    other => unreachable!("cast to {other:?}"),
                }
                return;
            }
            _ => {}
        }
        let mut out_buf =
            (output.ty.dtype != DType::F32).then(|| vec![0.0f32; output.ty.num_elements()]);
        let out: &mut [f32] = match out_buf {
            Some(ref mut buf) => buf,
            None => output.slice_mut::<f32>(),
        };
        let (mut s0, mut s1, mut s2) = (None, None, None);
        match node.op {
            Op::Gather => {
                let ids = inputs[1].slice::<u32>();
                match dtype(0) {
                    DType::F32 => gather(inputs[0].slice::<f32>(), ids, out),
                    DType::BF16 => gather(inputs[0].slice::<Bf16>(), ids, out),
                    DType::F16 => gather(inputs[0].slice::<F16>(), ids, out),
                    DType::Q8 => {
                        let (scales, values) = inputs[0].q8();
                        gather(values, ids, out);
                        let d = out.len() / ids.len();
                        for (row, &id) in out.chunks_exact_mut(d).zip(ids) {
                            row.iter_mut().for_each(|v| *v *= scales[id as usize]);
                        }
                    }
                    DType::Q4 => {
                        let d = out.len() / ids.len();
                        let data = inputs[0].slice::<u8>();
                        for (row, &id) in out.chunks_exact_mut(d).zip(ids) {
                            let id = id as usize;
                            crate::ir::dequantize_q4(data, d, id..id + 1, row);
                        }
                    }
                    DType::P4 => {
                        let d = out.len() / ids.len();
                        let parts = palette::parts(inputs[0].slice::<u8>(), d);
                        for (row, &id) in out.chunks_exact_mut(d).zip(ids) {
                            palette::row(parts, id as usize, row);
                        }
                    }
                    DType::U32 => unreachable!(),
                }
            }
            Op::MatMul { transpose_b } => {
                let (rank, a) = (shape(0).len(), as_f32(inputs[0], &mut s0));
                let (m, k) = (shape(0)[rank - 2], shape(0)[rank - 1]);
                let dims = [m, k, node.ty.shape[rank - 1]];
                match dtype(1) {
                    DType::F32 => batched(a, inputs[1].slice::<f32>(), out, dims, transpose_b),
                    DType::BF16 => batched(a, inputs[1].slice::<Bf16>(), out, dims, transpose_b),
                    DType::F16 => batched(a, inputs[1].slice::<F16>(), out, dims, transpose_b),
                    // Scales of the rows of `b`: of the columns of the result.
                    DType::Q8 => {
                        assert!(transpose_b, "Q8 is for the rows of a transposed matrix");
                        let (scales, values) = inputs[1].q8();
                        batched(a, values, out, dims, true);
                        let n = dims[2];
                        for (row, out_row) in out.chunks_exact_mut(n).enumerate() {
                            let scales = &scales[row / m * n..][..n];
                            out_row.iter_mut().zip(scales).for_each(|(v, s)| *v *= s);
                        }
                    }
                    // The rows of `b` of each product follow those of the one
                    // before.
                    DType::Q4 => {
                        assert!(transpose_b, "Q4 is for the rows of a transposed matrix");
                        let n = dims[2];
                        let products = inputs[1].ty.num_elements() / (k * n);
                        let pairs = a.chunks_exact(m * k).zip(out.chunks_exact_mut(m * n));
                        for (i, (a, out)) in pairs.take(products).enumerate() {
                            matmul_q4(a, inputs[1].slice::<u8>(), i * n, out, dims);
                        }
                    }
                    DType::P4 => {
                        assert!(transpose_b, "P4 is for the rows of a transposed matrix");
                        let n = dims[2];
                        let parts = palette::parts(inputs[1].slice::<u8>(), k);
                        let pairs = a.chunks_exact(m * k).zip(out.chunks_exact_mut(m * n));
                        for (i, (a, out)) in pairs.enumerate() {
                            matmul_p4(a, parts, i * n, out, dims);
                        }
                    }
                    DType::U32 => unreachable!(),
                }
            }
            Op::Add | Op::Mul => {
                let (a, b) = (as_f32(inputs[0], &mut s0), as_f32(inputs[1], &mut s1));
                let f = if node.op == Op::Add {
                    |x: f32, y: f32| x + y
                } else {
                    |x: f32, y: f32| x * y
                };
                // `b` repeats over the rows of `a`, or is as long: pieces of
                // its rows, or of its lanes.
                let whole = b.len() == a.len();
                let row = if whole { LANES } else { b.len() };
                let len = row * (LANES / row).max(1);
                parallel(out, len, LANE_WORK * out.len(), |i, out| {
                    let a = &a[i * len..][..out.len()];
                    let b = if whole { &b[i * len..][..out.len()] } else { b };
                    for (o_row, a_row) in out.chunks_exact_mut(b.len()).zip(a.chunks_exact(b.len()))
                    {
                        for ((o, &x), &y) in o_row.iter_mut().zip(a_row).zip(b) {
                            *o = f(x, y);
                        }
                    }
                });
            }
            Op::Unary(Unary::Gelu) => {
                let x = as_f32(inputs[0], &mut s0);
                parallel(out, LANES, LANE_WORK * out.len(), |i, out| {
                    gelus(&x[i * LANES..], out)
                });
            }
            Op::Unary(f) => {
                let x = as_f32(inputs[0], &mut s0);
                parallel(out, LANES, LANE_WORK * out.len(), |i, out| {
                    for (o, &x) in out.iter_mut().zip(&x[i * LANES..]) {
                        *o = unary(f, x);
                    }
                });
            }
            Op::Affine { scale, offset } => {
                let x = as_f32(inputs[0], &mut s0);
                parallel(out, LANES, LANE_WORK * out.len(), |i, out| {
                    for (o, &x) in out.iter_mut().zip(&x[i * LANES..]) {
                        *o = x * scale + offset;
                    }
                });
            }
            Op::Reduce(f) => {
                let x = as_f32(inputs[0], &mut s0);
                let rows = x.chunks_exact(x.len() / out.len());
                for (o, row) in out.iter_mut().zip(rows) {
                    *o = match f {
                        Reduce::Sum => row.iter().sum(),
                        Reduce::Max => row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)),
                    };
                }
            }
            Op::RmsNorm { eps } => {
                let x = as_f32(inputs[0], &mut s0);
                match dtype(1) {
                    DType::F32 => rms_norm(x, inputs[1].slice::<f32>(), eps, out),
                    DType::BF16 => rms_norm(x, inputs[1].slice::<Bf16>(), eps, out),
                    DType::F16 => rms_norm(x, inputs[1].slice::<F16>(), eps, out),
                    DType::Q8 | DType::Q4 | DType::P4 | DType::U32 => unreachable!(),
                }
            }
            Op::LayerNorm { eps } => {
                let x = as_f32(inputs[0], &mut s0);
                let (w, b) = (inputs[1], inputs[2]);
                match dtype(1) {
                    DType::F32 => layer_norm(x, [w.slice::<f32>(), b.slice()], eps, out),
                    DType::BF16 => layer_norm(x, [w.slice::<Bf16>(), b.slice()], eps, out),
                    DType::F16 => layer_norm(x, [w.slice::<F16>(), b.slice()], eps, out),
                    DType::Q8 | DType::Q4 | DType::P4 | DType::U32 => unreachable!(),
                }
            }
            Op::Rope { theta } => {
                let &[_, heads, dim] = shape(0) else {
                    unreachable!()
                };
                let pos = inputs[1].slice::<u32>()[0];
                rope(as_f32(inputs[0], &mut s0), pos, theta, [heads, dim], out);
            }
            Op::Attention { causal, window } => {
                let (&[_, hq, d], &[s, hkv, _]) = (shape(0), shape(1)) else {
                    unreachable!()
                };
                let q = as_f32(inputs[0], &mut s0);
                let k = as_f32(inputs[1], &mut s1);
                let v = as_f32(inputs[2], &mut s2);
                let pos = causal.then(|| inputs[3].slice::<u32>()[0] as usize);
                attention(q, k, v, [s, hq, hkv, d], pos, window, out);
            }
            Op::Conv {
                stride,
                padding,
                groups,
            } => {
                let windows = Windows::new(shape(0), &node.ty.shape, shape(1), stride, padding);
                let x = as_f32(inputs[0], &mut s0);
                let channels = [shape(0)[1], node.ty.shape[1], groups];
                match dtype(1) {
                    DType::F32 => conv(x, inputs[1].slice::<f32>(), out, windows, channels),
                    DType::BF16 => conv(x, inputs[1].slice::<Bf16>(), out, windows, channels),
                    DType::F16 => conv(x, inputs[1].slice::<F16>(), out, windows, channels),
                    DType::Q8 | DType::Q4 | DType::P4 | DType::U32 => unreachable!(),
                }
            }
            Op::MaxPool {
                window,
                stride,
                padding,
            } => {
                let size = [0, 0, window[0], window[1]];
                let windows = Windows::new(shape(0), &node.ty.shape, &size, stride, padding);
                let ([h, w], [oh, ow]) = (windows.input, windows.output);
                let x = as_f32(inputs[0], &mut s0);
                let work = LANE_WORK * out.len() * window[0] * window[1];
                parallel(out, oh * ow, work, |p, out| {
                    let plane = &x[p * h * w..][..h * w];
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = f32::NEG_INFINITY;
                        for offset in windows.offsets() {
                            if let Some(at) = windows.at([i / ow, i % ow], offset) {
                                *o = o.max(plane[at]);
                            }
                        }
                    }
                });
            }
            _ => unreachable!(),
        }
        if let Some(ref buf) = out_buf {
            store_float(buf, output);
        }
    }
}

/// `f(x)`.
pub(crate) fn unary(f: Unary, x: f32) -> f32 {
    match f {
        Unary::Neg => -x,
        Unary::Abs => x.abs(),
        Unary::Exp => x.exp(),
        Unary::Log => x.ln(),
        Unary::Recip => 1.0 / x,
        Unary::Sqrt => x.sqrt(),
        Unary::Rsqrt => 1.0 / x.sqrt(),
        Unary::Erf => erf(x),
        Unary::Sin => x.sin(),
        Unary::Cos => x.cos(),
        Unary::Tanh => x.tanh(),
        Unary::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Unary::Relu => x.max(0.0),
        Unary::Silu => x / (1.0 + (-x).exp()),
        Unary::Gelu => gelu(x),
        Unary::GeluTanh => {
            // 0.797.. is sqrt(2 / pi).
            let inner = 2.0 * 0.797_884_6 * (x + 0.044715 * x * x * x);
            x / (1.0 + (-inner).exp())
        }
    }
}

fn gather<T: Scalar>(table: &[T], ids: &[u32], out: &mut [f32]) {
    let d = out.len() / ids.len();
    for (row, &id) in out.chunks_exact_mut(d).zip(ids) {
        let src = &table[id as usize * d..][..d];
        for (o, &x) in row.iter_mut().zip(src) {
            *o = x.to_f32();
        }
    }
}

fn dot<T: Scalar>(a: &[f32], b: &[T]) -> f32 {
    // The same sums in wider registers, where the processor has them.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { dot_avx2(a, b) };
    }
    dot_any(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_avx2<T: Scalar>(a: &[f32], b: &[T]) -> f32 {
    dot_any(a, b)
}

/// `row` to `exp(row - max) / sum`, in place.
#[inline(always)]
fn softmax(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    row.iter_mut().for_each(|x| *x = exp_negative(*x - max));
    let sum: f32 = row.iter().sum();
    row.iter_mut().for_each(|p| *p /= sum);
}

/// `exp(x)` for `x <= 0`, within an ulp or two, in steps that vectorize:
/// `x = n ln(2) + r` with `|r| <= ln(2) / 2`, and `exp(r)` by its series.
#[inline(always)]
fn exp_negative(x: f32) -> f32 {
    const ROUND: f32 = 1.5 * (1 << 23) as f32;
    let x = x.max(-87.0);
    let rounded = x * std::f32::consts::LOG2_E + ROUND;
    let n = rounded - ROUND;
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let mut p = 1.0 / 720.0;
    for c in [120.0, 24.0, 6.0, 2.0, 1.0] {
        p = p * r + 1.0 / c;
    }
    p = p * r + 1.0;
    // `n` is in the low bits of `rounded`: a conversion would not vectorize.
    let bits = (rounded.to_bits())
        .wrapping_sub(ROUND.to_bits())
        .wrapping_add(127);
    p * f32::from_bits(bits << 23)
}

/// `out = gelu(x)`, in wider registers where the processor has them.
fn gelus(x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { gelus_avx2(x, out) };
    }
    gelus_any(x, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn gelus_avx2(x: &[f32], out: &mut [f32]) {
    gelus_any(x, out)
}

#[inline(always)]
fn gelus_any(x: &[f32], out: &mut [f32]) {
    for (o, &x) in out.iter_mut().zip(x) {
        *o = gelu(x);
    }
}

/// `x (1 + erf(x / sqrt 2)) / 2` in steps that vectorize, by Numerical
/// Recipes' approximation of `erfc(z) = t exp(p(t) - z^2)`, of fractional
/// error below 1.2e-7, for `z = |x| / sqrt 2` and `t = 1 / (1 + z / 2)`:
/// with `h = x erfc(z) / 2`, it is `x - h` if `x` is positive, `h`
/// otherwise, near in proportion to it either way.
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = ERFC.iter().rev().fold(0.0, |p, &c| p * t + c as f32);
    let h = 0.5 * x * t * exp_negative(p - z * z);
    if x > 0.0 { x - h } else { h }
}

#[inline(always)]
fn dot_any<T: Scalar>(a: &[f32], b: &[T]) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let ((a_chunks, a_tail), (b_chunks, b_tail)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i].to_f32();
        }
    }
    let tail: f32 = a_tail
        .iter()
        .zip(b_tail)
        .map(|(&x, &y)| x * y.to_f32())
        .sum();
    sum(acc) + tail
}

/// The sum of the lanes of a product.
#[inline(always)]
fn sum<const N: usize>(mut acc: [f32; N]) -> f32 {
    // Halves at a time, for a few adds in a row rather than a lane each. On
    // ARM, that has LLVM keep the lanes in pairs, half its registers, and
    // products take three times as long: there, the lanes one after another.
    if !cfg!(target_arch = "x86_64") {
        return acc.iter().sum();
    }
    let mut width = N;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            acc[i] += acc[i + width];
        }
    }
    acc[0]
}

/// Multiply-adds per thread worth splitting a matrix product for.
const MIN_WORK_PER_THREAD: usize = 1 << 20;

/// Threads the machine runs at once. Asking reads files of the system.
pub(crate) fn threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Values a piece of a lane-wise operation takes, for threads.
const LANES: usize = 1 << 14;

/// Work of a value of a lane-wise operation, in multiply-adds: about the
/// terms of `erf`, as threads speed up even an add, of memory, by 2.5×.
const LANE_WORK: usize = 16;
/// Elements of the pieces that threads copy at a time.
const COPY_PIECE: usize = 1 << 12;

/// Threads for `count` pieces of `work` multiply-adds in all.
/// A job of the pool: a function of the seat that runs it, whose borrows
/// last until every seat is done.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn(usize) + Sync));
unsafe impl Send for Job {}

/// The pool's round: its job, the seats left and those running it.
struct Round {
    number: u64,
    job: Option<Job>,
    seats: usize,
    busy: usize,
    panicked: bool,
}

/// Threads kept for the process, as spawning them takes about 10 us each.
struct Pool {
    /// The number of the round, for workers to watch without the lock.
    number: std::sync::atomic::AtomicU64,
    round: std::sync::Mutex<Round>,
    start: std::sync::Condvar,
    end: std::sync::Condvar,
    /// One round at a time.
    caller: std::sync::Mutex<()>,
}

fn pool() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        for _ in 1..threads() {
            std::thread::spawn(|| work_in(pool()));
        }
        Pool {
            number: std::sync::atomic::AtomicU64::new(0),
            round: std::sync::Mutex::new(Round {
                number: 0,
                job: None,
                seats: 0,
                busy: 0,
                panicked: false,
            }),
            start: std::sync::Condvar::new(),
            end: std::sync::Condvar::new(),
            caller: std::sync::Mutex::new(()),
        }
    })
}

/// A worker: takes a seat at each round that has one left. Between rounds
/// it naps, to start the next at once and at speed, and after a while of
/// none it sleeps.
fn work_in(pool: &Pool) {
    use std::sync::atomic::Ordering;
    const NAP: std::time::Duration = std::time::Duration::from_micros(20);
    const NAPS: std::time::Duration = std::time::Duration::from_millis(5);
    let mut seen = 0;
    loop {
        let since = std::time::Instant::now();
        while pool.number.load(Ordering::Acquire) == seen && since.elapsed() < NAPS {
            std::thread::sleep(NAP);
        }
        let round = pool.round.lock().unwrap();
        let mut round = pool.start.wait_while(round, |r| r.number == seen).unwrap();
        seen = round.number;
        let Some(job) = round.job.filter(|_| round.seats > 0) else {
            continue;
        };
        let seat = round.seats;
        (round.seats, round.busy) = (seat - 1, round.busy + 1);
        drop(round);
        let run = std::panic::AssertUnwindSafe(|| unsafe { (*job.0)(seat) });
        let ok = std::panic::catch_unwind(run).is_ok();
        let mut round = pool.round.lock().unwrap();
        round.busy -= 1;
        round.panicked |= !ok;
        pool.end.notify_all();
    }
}

/// Runs `f` on `threads` threads at once, each with its seat, this one with
/// seat 0.
pub(crate) fn on_threads(threads: usize, f: &(dyn Fn(usize) + Sync)) {
    let pool = pool();
    let caller = match threads > 1 {
        true => pool.caller.try_lock().ok(),
        false => return f(0),
    };
    // Another round is on: threads of its own.
    let Some(_caller) = caller else {
        return std::thread::scope(|scope| {
            for seat in 1..threads {
                scope.spawn(move || f(seat));
            }
            f(0)
        });
    };
    // The job ends before this returns, with every seat that took it.
    let job = Job(unsafe {
        std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(f)
    });
    {
        let mut round = pool.round.lock().unwrap();
        round.number += 1;
        (round.job, round.seats, round.panicked) = (Some(job), threads - 1, false);
        pool.number
            .store(round.number, std::sync::atomic::Ordering::Release);
        pool.start.notify_all();
    }
    // Seats no worker took yet, this one takes.
    let mut seat = 0;
    let mut ok = true;
    loop {
        ok &= std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(seat))).is_ok();
        let mut round = pool.round.lock().unwrap();
        if round.seats == 0 {
            break;
        }
        seat = round.seats;
        round.seats -= 1;
    }
    let round = pool.round.lock().unwrap();
    let mut round = pool.end.wait_while(round, |r| r.busy > 0).unwrap();
    round.job = None;
    assert!(ok && !round.panicked, "A thread of the pool panicked");
}

/// Threads for `count` pieces of `work` in all.
pub(crate) fn threads_for(count: usize, work: usize) -> usize {
    threads().min(count).min(work / MIN_WORK_PER_THREAD).max(1)
}

/// Threads that node `id` takes on the host, at position 0 if it has one.
fn width(graph: &Graph, id: NodeId) -> usize {
    let node = graph.node(id);
    let shape = |i: usize| &graph.node(node.inputs[i]).ty.shape[..];
    let out = node.ty.num_elements();
    match node.op {
        Op::MatMul { transpose_b: true } => {
            let rank = shape(0).len();
            let [m, k] = [shape(0)[rank - 2], shape(0)[rank - 1]];
            let n = node.ty.shape[rank - 1];
            threads_for(n, m * k * n)
        }
        Op::RmsNorm { .. } => threads_for(out / shape(1)[0], 2 * out),
        Op::LayerNorm { .. } => threads_for(out / shape(1)[0], 3 * out),
        Op::Add | Op::Mul | Op::Unary(_) | Op::Affine { .. } => {
            threads_for(out.div_ceil(LANES), LANE_WORK * out)
        }
        Op::Rope { .. } => {
            let &[rows, heads, dim] = shape(0) else {
                unreachable!()
            };
            threads_for(rows, rope_work(rows, heads, dim))
        }
        Op::Attention { causal, window } => {
            let (&[rows, hq, d], &[s, ..]) = (shape(0), shape(1)) else {
                unreachable!()
            };
            let length = if causal { rows.div_ceil(2) } else { s };
            let length = if window > 0 {
                length.min(window)
            } else {
                length
            };
            threads_for(rows, 2 * rows * length * hq * d)
        }
        Op::Conv { groups, .. } => {
            let (&[_, c, ..], &[_, _, kh, kw]) = (shape(0), shape(1)) else {
                unreachable!()
            };
            let planes = out / node.ty.shape[2..].iter().product::<usize>();
            threads_for(planes, out * c / groups * kh * kw)
        }
        Op::Permute { .. } => {
            let run = *node.ty.shape.last().unwrap();
            threads_for(
                out.div_ceil((COPY_PIECE / run).max(1) * run),
                LANE_WORK * out,
            )
        }
        Op::Im2col { .. } => {
            let length = node.ty.shape[1];
            threads_for(
                out.div_ceil((COPY_PIECE / length).max(1) * length),
                LANE_WORK * out,
            )
        }
        Op::MaxPool { window, .. } => {
            let planes = out / node.ty.shape[2..].iter().product::<usize>();
            threads_for(planes, LANE_WORK * out * window[0] * window[1])
        }
        _ => 1,
    }
}

/// The CPU's costs, measured on a Ryzen 7 7840HS with its threads, for
/// placing nodes on it or on an NPU.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod cost {
    /// A step's own cost.
    pub const STEP: f64 = 1e-6;
    /// Bytes a second of weights and other values that steps stream.
    pub const BANDWIDTH: f64 = 2.5e10;
    /// Multiply-adds a second of products of many tokens.
    pub const MACS: f64 = 1.55e11;
    /// Multiply-adds a second of products of 4-bit matrices, whose values
    /// are unpacked for each row that takes them: their arithmetic bounds
    /// them rather than memory. Measured on a Ryzen AI 9 HX 370, as is the
    /// next.
    pub const Q4_MACS: f64 = 8e10;
    /// The same, of each thread of such a product, as small ones take few.
    pub const Q4_THREAD_MACS: f64 = 1.5e10;
    /// Multiply-adds a second of attention: 35 G over 187 rows, 67 G over
    /// 1500.
    pub const ATTENTION: f64 = 5e10;
    /// Seconds a value of sums and products.
    pub const LANE: f64 = 0.5e-9;
    /// Seconds a value of other lane-wise functions, norms and ropes.
    pub const FUNCTION: f64 = 1e-9;
}

/// About how long node `id` takes on the host, at position 0 if it has one:
/// the stream of its weights or values, and its arithmetic.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn seconds(graph: &Graph, id: NodeId) -> f64 {
    let node = graph.node(id);
    let input = |i: usize| &graph.node(node.inputs[i]).ty;
    let out = node.ty.num_elements() as f64;
    let work = match node.op {
        Op::MatMul { .. } | Op::Conv { .. } => {
            // Weights of a convolution are `[O, C / groups, KH, KW]`.
            let w = &input(1).shape;
            let macs = match node.op {
                Op::Conv { .. } => out * (w[1] * w[2] * w[3]) as f64,
                _ => out * *input(0).shape.last().unwrap() as f64,
            };
            let rate = match input(1).dtype {
                DType::Q4 | DType::P4 => {
                    (cost::Q4_THREAD_MACS * width(graph, id) as f64).min(cost::Q4_MACS)
                }
                _ => cost::MACS,
            };
            input(1).size() as f64 / cost::BANDWIDTH + macs / rate
        }
        // Rows of a causal attention see half of each other, at position 0,
        // and those in its window at most.
        Op::Attention { causal, window } => {
            let rows = match causal {
                true => node.ty.shape[0].div_ceil(2),
                false => input(1).shape[0],
            };
            let rows = if window == 0 { rows } else { rows.min(window) };
            2.0 * out * rows as f64 / cost::ATTENTION
        }
        Op::Add | Op::Mul | Op::Affine { .. } => out * cost::LANE,
        Op::Unary(_)
        | Op::RmsNorm { .. }
        | Op::LayerNorm { .. }
        | Op::Rope { .. }
        | Op::Reduce(_) => out * cost::FUNCTION,
        // A write takes the rows of its value alone.
        Op::Write => 2.0 * input(1).size() as f64 / cost::BANDWIDTH,
        _ => 2.0 * node.ty.size() as f64 / cost::BANDWIDTH,
    };
    cost::STEP + work
}

fn matmul<T: Scalar>(a: &[f32], b: &[T], out: &mut [f32], [m, k, n]: [usize; 3], bt: bool) {
    if !bt {
        out.fill(0.0);
        for (a_row, out_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
            for (&x, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
                for (o, &y) in out_row.iter_mut().zip(b_row) {
                    *o += x * y.to_f32();
                }
            }
        }
        return;
    }
    on_columns(out, n, m * n * k, &|n0, rows| {
        for (r, a_row) in a.chunks_exact(k).enumerate() {
            for (j, o) in rows.row_mut(r).iter_mut().enumerate() {
                *o = dot(a_row, &b[(n0 + j) * k..][..k]);
            }
        }
    });
}

/// The product of `[m, k]` rows and rows `first..first + n` of a
/// [`DType::Q4`] matrix of `k` columns, transposed. Its values are taken as
/// they are, a block at a time.
fn matmul_q4(a: &[f32], b: &[u8], first: usize, out: &mut [f32], [m, k, n]: [usize; 3]) {
    // The values of each block of `a` in the order of the nibbles of `b`:
    // those of the low ones, then those of the high ones.
    let mut ordered = vec![0.0; m * k];
    let blocks = ordered.as_chunks_mut::<Q4_BLOCK>().0.iter_mut();
    for (ordered, a) in blocks.zip(a.as_chunks::<Q4_BLOCK>().0) {
        for (i, pair) in a.as_chunks::<2>().0.iter().enumerate() {
            (ordered[i], ordered[Q4_BLOCK / 2 + i]) = (pair[0], pair[1]);
        }
    }
    let (scales, zeros, integers) = crate::ir::q4_parts(b, k);
    let blocks = k / Q4_BLOCK;
    on_columns(out, n, m * n * k, &|n0, rows| {
        for j in 0..rows.cols {
            let at = (first + n0 + j) * blocks;
            let row = (
                &scales[at..][..blocks],
                &zeros[at..][..blocks],
                &integers[at..][..blocks],
            );
            for (r, a) in ordered.chunks_exact(k).enumerate() {
                rows.row_mut(r)[j] = dot_q4(a, row);
            }
        }
    });
}

/// The product of `[m, k]` rows and rows `first..first + n` of a
/// [`DType::P4`] matrix of `k` columns, transposed: each of its rows is
/// unpacked for the rows that take it.
fn matmul_p4(a: &[f32], b: palette::Parts, first: usize, out: &mut [f32], [m, k, n]: [usize; 3]) {
    on_columns(out, n, m * n * k, &|n0, rows| {
        let mut weights = vec![0.0; k];
        for j in 0..rows.cols {
            palette::row(b, first + n0 + j, &mut weights);
            for (r, a) in a.chunks_exact(k).enumerate() {
                rows.row_mut(r)[j] = dot(a, &weights);
            }
        }
    });
}

/// The product of `a`, its blocks in the order of the nibbles, and a row of
/// a [`DType::Q4`] matrix: its scales, zeros and integers.
fn dot_q4(a: &[f32], row: Q4Blocks) -> f32 {
    // The same sums in wider registers, where the processor has them.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { dot_q4_avx2(a, row) };
    }
    dot_q4_any(a, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_q4_avx2(a: &[f32], row: Q4Blocks) -> f32 {
    dot_q4_any(a, row)
}

#[inline(always)]
fn dot_q4_any(a: &[f32], (scales, zeros, integers): Q4Blocks) -> f32 {
    const HALF: usize = Q4_BLOCK / 2;
    let mut acc = [0.0f32; HALF];
    let blocks = a.as_chunks::<Q4_BLOCK>().0.iter().zip(scales).zip(zeros);
    for (((a, &scale), &zero), integers) in blocks.zip(integers) {
        let (scale, zero) = (Bf16(u16::from_le_bytes(scale)).to_f32(), zero as f32);
        for i in 0..HALF {
            let low = (integers[i] & 15) as f32 - zero;
            let high = (integers[i] >> 4) as f32 - zero;
            acc[i] += scale * (a[i] * low + a[HALF + i] * high);
        }
    }
    sum(acc)
}

/// Raw output pointer shared across threads writing disjoint ranges.
struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline]
    fn ptr(&self) -> *mut T {
        self.0
    }
}

/// Disjoint column slice of an output matrix owned by one thread.
struct RowsMut {
    base: *mut f32,
    stride: usize,
    cols: usize,
    rows: usize,
}

impl RowsMut {
    #[inline]
    fn row_mut(&mut self, row: usize) -> &mut [f32] {
        debug_assert!(row < self.rows);
        unsafe { std::slice::from_raw_parts_mut(self.base.add(row * self.stride), self.cols) }
    }
}

/// Runs `f` on threads for `work` multiply-adds in all, each on a part of
/// the `n` columns of the rows of `out`: with the first column of its part,
/// and its pieces of the rows. Each reads its part of a transposed matrix
/// once.
fn on_columns(out: &mut [f32], n: usize, work: usize, f: &(dyn Fn(usize, &mut RowsMut) + Sync)) {
    let rows = out.len() / n;
    let threads = threads_for(n, work);
    let bound = |t: usize| t * n / threads;
    let base = SyncPtr(out.as_mut_ptr());
    on_threads(threads, &|t| {
        let n0 = bound(t);
        let cols = bound(t + 1) - n0;
        let mut slice = RowsMut {
            base: unsafe { base.ptr().add(n0) },
            stride: n,
            cols,
            rows,
        };
        f(n0, &mut slice);
    });
}

/// Coefficients of Numerical Recipes' approximation of `erfc`, from `t^0`.
const ERFC: [f64; 10] = [
    -1.26551223,
    1.00002368,
    0.37409196,
    0.09678418,
    -0.18628806,
    0.27886807,
    -1.13520398,
    1.48851587,
    -0.82215223,
    0.17087277,
];

/// The error function, from Numerical Recipes' approximation of `erfc`, of
/// fractional error below 1.2e-7.
pub(crate) fn erf(x: f32) -> f32 {
    let z = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = ERFC.iter().rev().fold(0.0, |acc, &c| acc * t + c);
    let erfc = t * (poly - z * z).exp();
    (if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }) as f32
}

/// Products of `[m, k]` and `[k, n]` matrices, one after the other.
fn batched<T: Scalar>(a: &[f32], b: &[T], out: &mut [f32], [m, k, n]: [usize; 3], bt: bool) {
    let pairs = a.chunks_exact(m * k).zip(b.chunks_exact(k * n));
    for ((a, b), out) in pairs.zip(out.chunks_exact_mut(m * n)) {
        matmul(a, b, out, [m, k, n], bt);
    }
}

fn rms_norm<T: Scalar>(x: &[f32], weight: &[T], eps: f32, out: &mut [f32]) {
    let d = weight.len();
    parallel(out, d, 2 * out.len(), |r, out_row| {
        let row = &x[r * d..][..d];
        let mean_square = dot(row, row) / d as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for ((o, &v), &w) in out_row.iter_mut().zip(row).zip(weight) {
            *o = v * scale * w.to_f32();
        }
    });
}

fn layer_norm<T: Scalar>(x: &[f32], [weight, bias]: [&[T]; 2], eps: f32, out: &mut [f32]) {
    let d = weight.len();
    parallel(out, d, 3 * out.len(), |r, out_row| {
        let row = &x[r * d..][..d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        for (((o, &v), &w), &b) in out_row.iter_mut().zip(row).zip(weight).zip(bias) {
            *o = (v - mean) * scale * w.to_f32() + b.to_f32();
        }
    });
}

/// Where the windows of a convolution or a pooling are in a plane.
struct Windows {
    input: [usize; 2],
    output: [usize; 2],
    size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
}

impl Windows {
    /// Of `[N, C, H, W]` planes into `[N, O, OH, OW]` ones, with windows the
    /// size of the last two axes of `kernel`.
    fn new(
        input: &[usize],
        output: &[usize],
        kernel: &[usize],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> Self {
        Self {
            input: [input[2], input[3]],
            output: [output[2], output[3]],
            size: [kernel[2], kernel[3]],
            stride,
            padding,
        }
    }

    /// Offsets within a window.
    fn offsets(&self) -> impl Iterator<Item = [usize; 2]> {
        let [kh, kw] = self.size;
        (0..kh).flat_map(move |ky| (0..kw).map(move |kx| [ky, kx]))
    }

    /// The index in the input plane of `offset` in the window of output
    /// `[y, x]`, unless it is padding.
    fn at(&self, output: [usize; 2], offset: [usize; 2]) -> Option<usize> {
        let coordinate = |axis: usize| {
            let i =
                (output[axis] * self.stride[axis] + offset[axis]).checked_sub(self.padding[axis]);
            i.filter(|&i| i < self.input[axis])
        };
        Some(coordinate(0)? * self.input[1] + coordinate(1)?)
    }
}

/// Runs `f` on each `len`-long piece of `out` (the last may be shorter),
/// with its index, on threads for `work` multiply-adds in all: each takes
/// the next piece when free, for pieces of uneven work.
fn parallel<T: Send>(out: &mut [T], len: usize, work: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let count = out.len().div_ceil(len);
    let threads = threads_for(count, work);
    if threads == 1 {
        for (i, piece) in out.chunks_mut(len).enumerate() {
            f(i, piece);
        }
        return;
    }
    let total = out.len();
    let base = SyncPtr(out.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(threads, &|_| {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let start = i * len;
            if start >= total {
                break;
            }
            let size = len.min(total - start);
            let piece = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(start), size) };
            f(i, piece);
        }
    });
}

/// A convolution, given the channels of the input and of the output, and
/// the groups.
fn conv<T: Scalar>(
    x: &[f32],
    w: &[T],
    out: &mut [f32],
    windows: Windows,
    [c, o, groups]: [usize; 3],
) {
    let ([h, wide], [oh, ow], [kh, kw]) = (windows.input, windows.output, windows.size);
    let per_group = c / groups;
    // A plane of the output for each channel of each image.
    let work = out.len() * per_group * kh * kw;
    parallel(out, oh * ow, work, |index, plane| {
        let (n, channel) = (index / o, index % o);
        let first = channel / (o / groups) * per_group;
        plane.fill(0.0);
        for i in 0..per_group {
            let input = &x[(n * c + first + i) * h * wide..][..h * wide];
            let kernel = &w[(channel * per_group + i) * kh * kw..][..kh * kw];
            for (offset, weight) in windows.offsets().zip(kernel) {
                let weight = weight.to_f32();
                for (j, out) in plane.iter_mut().enumerate() {
                    if let Some(at) = windows.at([j / ow, j % ow], offset) {
                        *out += weight * input[at];
                    }
                }
            }
        }
    });
}

/// The frequency of pair `i` of a rope of heads of `dim`.
pub(crate) fn frequency(i: usize, theta: f32, dim: usize) -> f32 {
    theta.powf(-2.0 * i as f32 / dim as f32)
}

/// Cosine and sine of the angle of a pair of a rope at `position`.
pub(crate) fn rotation(position: f32, frequency: f32) -> (f32, f32) {
    let (sin, cos) = (position * frequency).sin_cos();
    (cos, sin)
}

fn rope_work(rows: usize, heads: usize, dim: usize) -> usize {
    rows * heads * dim
}

/// Rotations of `rows` from position `pos`, each row's cosines then sines,
/// kept for the next ropes at the same positions: of `q` and `k`, in every
/// layer, of each chunk of tokens.
pub(crate) fn rotations(pos: u32, rows: usize, theta: f32, dim: usize) -> std::sync::Arc<[f32]> {
    type Table = ((u32, usize, u32, usize), std::sync::Arc<[f32]>);
    const KEPT: usize = 8;
    thread_local! {
        static LAST: std::cell::RefCell<Vec<Table>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (pos, rows, theta.to_bits(), dim);
    LAST.with_borrow_mut(|last| {
        if let Some((_, table)) = last.iter().find(|(k, _)| *k == key) {
            return table.clone();
        }
        let half = dim / 2;
        let frequencies: Vec<f32> = (0..half).map(|i| frequency(i, theta, dim)).collect();
        let table: std::sync::Arc<[_]> = (0..rows)
            .flat_map(|t| {
                let position = (pos as usize + t) as f32;
                let (cos, sin): (Vec<_>, Vec<_>) =
                    frequencies.iter().map(|&f| rotation(position, f)).unzip();
                [cos, sin].concat()
            })
            .collect();
        if last.len() == KEPT {
            last.remove(0);
        }
        last.push((key, table.clone()));
        table
    })
}

fn rope(x: &[f32], pos: u32, theta: f32, [heads, dim]: [usize; 2], out: &mut [f32]) {
    let (half, rows) = (dim / 2, out.len() / (heads * dim));
    let table = rotations(pos, rows, theta, dim);
    parallel(
        out,
        heads * dim,
        rope_work(rows, heads, dim),
        |t, out_row| {
            let (cos, sin) = table[t * dim..][..dim].split_at(half);
            let heads = x[t * heads * dim..][..heads * dim].chunks_exact(dim);
            for (head, out) in heads.zip(out_row.chunks_exact_mut(dim)) {
                let ((x1, x2), (o1, o2)) = (head.split_at(half), out.split_at_mut(half));
                for i in 0..half {
                    o1[i] = x1[i] * cos[i] - x2[i] * sin[i];
                    o2[i] = x2[i] * cos[i] + x1[i] * sin[i];
                }
            }
        },
    );
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    [s, hq, hkv, d]: [usize; 4],
    pos: Option<usize>,
    window: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (d as f32).sqrt();
    let rows = out.len() / (hq * d);
    let length = pos.map_or(s, |pos| pos + rows.div_ceil(2));
    let length = if window > 0 {
        length.min(window)
    } else {
        length
    };
    thread_local! {
        static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    parallel(out, hq * d, 2 * rows * length * hq * d, |t, out_row| {
        // Causal from `pos`, or over everything; of those, the last
        // `window`.
        let len = pos.map_or(s, |pos| pos + t + 1);
        assert!(len <= s, "attention past the end of the cache");
        let first = if window > 0 {
            len.saturating_sub(window)
        } else {
            0
        };
        let queries = &q[t * hq * d..][..hq * d];
        let kv = [k, v].map(|rows| &rows[first * hkv * d..]);
        let need = (hq / hkv) * (len - first);
        SCORES.with_borrow_mut(|scores| {
            if scores.len() < need {
                scores.resize(need, 0.0);
            }
            attention_row(
                queries,
                kv,
                [hkv, d, len - first],
                scale,
                &mut scores[..need],
                out_row,
            );
        });
    });
}

/// Attention of a row of queries of all heads.
fn attention_row(
    q: &[f32],
    kv: [&[f32]; 2],
    dims: [usize; 3],
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    // Inlined whole in wider registers, where the processor has them.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { attention_row_avx2(q, kv, dims, scale, scores, out) };
    }
    attention_row_any(q, kv, dims, scale, scores, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn attention_row_avx2(
    q: &[f32],
    kv: [&[f32]; 2],
    dims: [usize; 3],
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    attention_row_any(q, kv, dims, scale, scores, out)
}

#[inline(always)]
fn attention_row_any(
    q: &[f32],
    [k, v]: [&[f32]; 2],
    [hkv, d, len]: [usize; 3],
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    // The heads of a head of keys and values take each of its rows in turn,
    // for one read of it.
    let group = q.len() / d / hkv;
    for kv in 0..hkv {
        let queries = &q[kv * group * d..][..group * d];
        for j in 0..len {
            let key = &k[(j * hkv + kv) * d..][..d];
            for (h, query) in queries.chunks_exact(d).enumerate() {
                scores[h * len + j] = dot_any(query, key) * scale;
            }
        }
        scores.chunks_exact_mut(len).for_each(softmax);
        let outputs = &mut out[kv * group * d..][..group * d];
        outputs.fill(0.0);
        for j in 0..len {
            let value = &v[(j * hkv + kv) * d..][..d];
            for (h, o) in outputs.chunks_exact_mut(d).enumerate() {
                let p = scores[h * len + j];
                for (o, &x) in o.iter_mut().zip(value) {
                    *o += p * x;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn products_of_nibbles() {
        // Two products of three rows, of matrices of enough rows for threads.
        let [m, k, n] = [3, 512, 2051];
        let values: Vec<f32> = (0..2 * n * k)
            .map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 512.0)
            .collect();
        let b = crate::quantize_q4(&values, k);
        let mut unpacked = vec![0.0; values.len()];
        crate::dequantize_q4(&b, k, 0..2 * n, &mut unpacked);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) / 64.0)
            .collect();
        assert!(super::threads_for(n, m * n * k) > 1 || super::threads() == 1);
        for product in 0..2 {
            let (mut out, mut expected) = (vec![0.0; m * n], vec![0.0; m * n]);
            super::matmul_q4(&a, &b, product * n, &mut out, [m, k, n]);
            let rows = &unpacked[product * n * k..][..n * k];
            super::matmul(&a, rows, &mut expected, [m, k, n], true);
            for (o, e) in out.iter().zip(&expected) {
                assert!((o - e).abs() <= 1e-4 * e.abs().max(1.0), "{o} for {e}");
            }
        }
    }

    #[test]
    fn every_seat_runs() {
        let threads = super::threads().min(8);
        for _ in 0..200 {
            let seats = std::sync::Mutex::new(Vec::new());
            super::on_threads(threads, &|seat| seats.lock().unwrap().push(seat));
            let mut seats = seats.into_inner().unwrap();
            seats.sort_unstable();
            assert_eq!(seats, (0..threads).collect::<Vec<_>>());
        }
    }
}
