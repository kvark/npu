//! From a segment of a graph to a MIL program.
//!
//! Values that come from outside the segment are inputs, and so are tables
//! that depend on the position of the run: cosines and sines of rope
//! angles, and attention masks. Programs are static, so attention covers a
//! whole cache. A write to a cache that attention reads is taken in: the
//! attention covers the cache as it was and the rows written after it, and
//! the host stores the rows once the program has run.

use std::{collections::HashMap, io, ops::Range};

use super::mil::Builder;
use crate::ir::{Graph, NodeId, Op, Unary};

/// Longest last dimension of a tensor.
pub(super) const MAX_WIDTH: usize = 16384;

/// Large enough a negative score for `exp` to vanish, small enough to stay
/// finite in `fp16` when added to a score.
pub(super) const MASKED: f32 = -30000.0;

/// What the Neural Engine runs of a graph, in order.
#[derive(Debug, Default)]
pub(super) struct Segment {
    /// Operations, writes taken in by attention included.
    pub nodes: Vec<NodeId>,
    /// The writes, which the host carries out after the program.
    pub writes: Vec<NodeId>,
    /// Values needed past the segment.
    pub outputs: Vec<NodeId>,
}

/// Where an input of a program comes from.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Source {
    /// A value of the pool, at every run.
    Value(NodeId),
    /// The Neural Engine's copy of a state.
    State(NodeId),
    /// Cosines, or sines, of the rope angles at positions `pos[0] + t`:
    /// `[T, 1, D / 2]`.
    Rotation {
        pos: NodeId,
        theta: f32,
        tokens: usize,
        dim: usize,
        sine: bool,
    },
    /// What query `t` may not see of attention rows: `[T, L]`, of `rows`
    /// cache rows and, if `fresh`, `T` rows written by the program.
    Mask {
        pos: NodeId,
        tokens: usize,
        rows: usize,
        fresh: bool,
    },
}

pub(super) struct Program {
    pub text: String,
    /// Bytes of the blob file of the constants.
    pub weights: u64,
    /// Constant tensors in the blob file.
    pub tensors: u32,
    /// Names, sources and shapes of the inputs.
    pub inputs: Vec<(String, Source, Vec<usize>)>,
    /// Names of the outputs, with the values and the range of their last
    /// dimension they hold.
    pub outputs: Vec<(String, NodeId, Range<usize>)>,
}

/// Follows reshapes back to the node that holds the data.
pub(super) fn root(graph: &Graph, mut id: NodeId) -> NodeId {
    while graph.node(id).op == Op::Reshape {
        id = graph.node(id).inputs[0];
    }
    id
}

/// Matrix products whose results are too wide for one tensor, made in parts.
pub(super) fn split(graph: &Graph, id: NodeId) -> bool {
    let node = graph.node(id);
    matches!(node.op, Op::MatMul { .. })
        && matches!(
            graph.node(root(graph, node.inputs[1])).op,
            Op::Parameter { .. }
        )
        && node.ty.shape[1] > MAX_WIDTH
}

struct Lowerer<'a, W> {
    graph: &'a Graph,
    /// Elements of a parameter, in a range.
    parameter: &'a dyn Fn(NodeId, Range<usize>) -> Vec<f32>,
    b: Builder<W>,
    vars: HashMap<NodeId, String>,
    /// Parts of the results of split products.
    parts: HashMap<NodeId, Vec<(String, Range<usize>)>>,
    inputs: Vec<(String, Source, Vec<usize>)>,
}

impl<W: io::Write> Lowerer<'_, W> {
    fn shape(&self, id: NodeId) -> Vec<usize> {
        self.graph.node(id).ty.shape.clone()
    }

    fn input(&mut self, source: Source, shape: Vec<usize>) -> String {
        if let Some((name, ..)) = self.inputs.iter().find(|i| i.1 == source) {
            return name.clone();
        }
        let name = format!("in{}", self.inputs.len());
        self.b.input(&name, &shape);
        self.inputs.push((name.clone(), source, shape));
        name
    }

    /// The variable holding a value: computed before in the segment, a
    /// constant, or an input.
    fn value(&mut self, id: NodeId) -> String {
        if let Some(var) = self.vars.get(&id) {
            return var.clone();
        }
        let node = self.graph.node(id);
        let var = match node.op {
            Op::Reshape => {
                let source = self.value(node.inputs[0]);
                let shape = self.shape(id);
                let dims = self.ints(&shape);
                self.b
                    .op(&shape, &format!("reshape(shape = {dims}, x = {source})"))
            }
            Op::Parameter { .. } => {
                let values = (self.parameter)(id, 0..node.ty.num_elements());
                self.b.tensor(&node.ty.shape, values.into_iter())
            }
            _ => self.input(Source::Value(id), node.ty.shape.clone()),
        };
        self.vars.insert(id, var.clone());
        var
    }

    fn ints(&mut self, values: &[usize]) -> String {
        let values: Vec<i64> = values.iter().map(|&v| v as i64).collect();
        self.b.ints(&values)
    }

    fn binary(&mut self, op: &str, shape: &[usize], x: &str, y: &str) -> String {
        self.b.op(shape, &format!("{op}(x = {x}, y = {y})"))
    }

    fn slice(&mut self, x: &str, begin: &[usize], end: &[usize]) -> String {
        let shape: Vec<usize> = begin.iter().zip(end).map(|(b, e)| e - b).collect();
        let (begin, end) = (self.ints(begin), self.ints(end));
        self.b.op(
            &shape,
            &format!("slice_by_index(begin = {begin}, end = {end}, x = {x})"),
        )
    }

    fn transpose(&mut self, x: &str, shape: &[usize], perm: &[usize]) -> String {
        let result: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        let perm = self.ints(perm);
        self.b
            .op(&result, &format!("transpose(perm = {perm}, x = {x})"))
    }

    fn reshape(&mut self, x: &str, shape: &[usize]) -> String {
        let dims = self.ints(shape);
        self.b
            .op(shape, &format!("reshape(shape = {dims}, x = {x})"))
    }

    fn matmul(&mut self, shape: &[usize], x: &str, y: &str, transpose_y: bool) -> String {
        let (tx, ty) = (self.b.boolean(false), self.b.boolean(transpose_y));
        self.b.op(
            shape,
            &format!("matmul(transpose_x = {tx}, transpose_y = {ty}, x = {x}, y = {y})"),
        )
    }

    fn lower(&mut self, id: NodeId, writes: &[NodeId]) {
        let node = self.graph.node(id);
        let inputs = node.inputs.clone();
        let shape = node.ty.shape.clone();
        let var = match node.op {
            Op::Cast => self.value(node.inputs[0]),
            Op::MatMul { transpose_b } => {
                let x = self.value(inputs[0]);
                let b = root(self.graph, inputs[1]);
                if !matches!(self.graph.node(b).op, Op::Parameter { .. }) {
                    let y = self.value(inputs[1]);
                    self.matmul(&shape, &x, &y, transpose_b)
                } else {
                    // A linear layer, of weights `[N, K]`.
                    let (k, n) = (self.shape(inputs[0])[1], shape[1]);
                    // Transposed on the host, whole; otherwise a part at a
                    // time, as the weights of a large vocabulary are many.
                    let transposed = (!transpose_b).then(|| {
                        let w = (self.parameter)(inputs[1], 0..n * k);
                        (0..n * k)
                            .map(|i| w[(i % k) * n + i / k])
                            .collect::<Vec<_>>()
                    });
                    let mut parts = Vec::new();
                    for start in (0..n).step_by(MAX_WIDTH) {
                        let end = (start + MAX_WIDTH).min(n);
                        let rows = match &transposed {
                            Some(w) => w[start * k..end * k].to_vec(),
                            None => (self.parameter)(inputs[1], start * k..end * k),
                        };
                        let weight = self.b.tensor(&[end - start, k], rows.into_iter());
                        let part = self.b.op(
                            &[shape[0], end - start],
                            &format!("linear(weight = {weight}, x = {x})"),
                        );
                        parts.push((part, start..end));
                    }
                    if parts.len() > 1 {
                        self.parts.insert(id, parts);
                        return;
                    }
                    parts.pop().unwrap().0
                }
            }
            Op::Add | Op::Mul => {
                let (x, y) = (self.value(inputs[0]), self.value(inputs[1]));
                let op = if node.op == Op::Add { "add" } else { "mul" };
                self.binary(op, &shape, &x, &y)
            }
            Op::Unary(Unary::Silu) => {
                // `x / (1 + exp(-x))`: the Neural Engine's own `silu`, and
                // `sigmoid`, are off by percents.
                let x = self.value(inputs[0]);
                let minus = self.b.scalar(-1.0);
                let negated = self.binary("mul", &shape, &x, &minus);
                let exp = self.b.op(&shape, &format!("exp(x = {negated})"));
                let one = self.b.scalar(1.0);
                let denominator = self.binary("add", &shape, &exp, &one);
                self.binary("real_div", &shape, &x, &denominator)
            }
            Op::Unary(Unary::Gelu | Unary::GeluTanh) => {
                // `x / (1 + exp(-2 sqrt(2 / pi) * (t + 0.044715 t^3)))`, with
                // `t` clamped to [-6, 6] so `t^2` never overflows `fp16` while
                // large positive/negative `x` still map to `x` and `0`.
                let x = self.value(inputs[0]);
                let lo = self.b.scalar(-6.0);
                let hi = self.b.scalar(6.0);
                let t = self.binary("maximum", &shape, &x, &lo);
                let t = self.binary("minimum", &shape, &t, &hi);
                let t2 = self.binary("mul", &shape, &t, &t);
                let c = self.b.scalar(0.044_715);
                let ct2 = self.binary("mul", &shape, &t2, &c);
                let one = self.b.scalar(1.0);
                let poly = self.binary("add", &shape, &ct2, &one);
                let scale = self.b.scalar(-2.0 * (2.0 / std::f32::consts::PI).sqrt());
                let st = self.binary("mul", &shape, &t, &scale);
                let u = self.binary("mul", &shape, &st, &poly);
                let exp = self.b.op(&shape, &format!("exp(x = {u})"));
                let denominator = self.binary("add", &shape, &exp, &one);
                self.binary("real_div", &shape, &x, &denominator)
            }
            Op::LayerNorm { eps } => {
                let x = self.value(inputs[0]);
                let axes = self.b.ints(&[-1]);
                let epsilon = self.b.scalar(eps);
                let normalized = self.b.op(
                    &shape,
                    &format!("layer_norm(axes = {axes}, epsilon = {epsilon}, x = {x})"),
                );
                let weight = self.value(inputs[1]);
                let scaled = self.binary("mul", &shape, &normalized, &weight);
                let bias = self.value(inputs[2]);
                self.binary("add", &shape, &scaled, &bias)
            }
            Op::RmsNorm { eps } => {
                // `x / sqrt(mean(x²) + eps)` is a layer norm of `x` next to
                // `-x`, whose mean is zero.
                let x = self.value(inputs[0]);
                let d = *shape.last().unwrap();
                let rank = shape.len();
                let mut doubled = shape.clone();
                doubled[rank - 1] = 2 * d;
                let minus = self.b.scalar(-1.0);
                let negated = self.binary("mul", &shape, &x, &minus);
                let (axis, interleave) = (self.b.int(rank as i32 - 1), self.b.boolean(false));
                let both = self.b.op(
                    &doubled,
                    &format!(
                        "concat(axis = {axis}, interleave = {interleave}, values = ({x}, {negated}))"
                    ),
                );
                let axes = self.b.ints(&[-1]);
                let epsilon = self.b.scalar(eps);
                let normalized = self.b.op(
                    &doubled,
                    &format!("layer_norm(axes = {axes}, epsilon = {epsilon}, x = {both})"),
                );
                let begin = vec![0; rank];
                let half = self.slice(&normalized, &begin, &shape);
                let weight = self.value(inputs[1]);
                self.binary("mul", &shape, &half, &weight)
            }
            Op::Rope { theta } => {
                let x = self.value(inputs[0]);
                let &[tokens, heads, dim] = &shape[..] else {
                    unreachable!()
                };
                let half = dim / 2;
                let pos = root(self.graph, inputs[1]);
                let [cos, sin] = [false, true].map(|sine| {
                    let source = Source::Rotation {
                        pos,
                        theta,
                        tokens,
                        dim,
                        sine,
                    };
                    self.input(source, vec![tokens, 1, half])
                });
                let x1 = self.slice(&x, &[0, 0, 0], &[tokens, heads, half]);
                let x2 = self.slice(&x, &[0, 0, half], &[tokens, heads, dim]);
                let part = [tokens, heads, half];
                let a = self.binary("mul", &part, &x1, &cos);
                let b = self.binary("mul", &part, &x2, &sin);
                let first = self.binary("sub", &part, &a, &b);
                let c = self.binary("mul", &part, &x2, &cos);
                let d = self.binary("mul", &part, &x1, &sin);
                let second = self.binary("add", &part, &c, &d);
                let (axis, interleave) = (self.b.int(2), self.b.boolean(false));
                self.b.op(
                    &shape,
                    &format!(
                        "concat(axis = {axis}, interleave = {interleave}, values = ({first}, {second}))"
                    ),
                )
            }
            Op::Write => {
                debug_assert!(writes.contains(&id));
                return;
            }
            Op::Attention { .. } => self.attention(id, writes),
            _ => unreachable!("{:?} on the Neural Engine", node.op),
        };
        self.vars.insert(id, var);
    }

    /// Scores of each head of a group against the keys, masked if causal,
    /// softmax, then the weighted values.
    fn attention(&mut self, id: NodeId, writes: &[NodeId]) -> String {
        let node = self.graph.node(id);
        let Op::Attention { causal, .. } = node.op else {
            unreachable!()
        };
        let inputs = node.inputs.clone();
        let &[tokens, heads, dim] = &self.shape(inputs[0])[..] else {
            unreachable!()
        };
        let &[rows, kv_heads, _] = &self.shape(inputs[1])[..] else {
            unreachable!()
        };
        let group = heads / kv_heads;
        let fresh = causal && writes.contains(&inputs[1]);
        // Keys and values: the cache, then the rows written by the program.
        let cached = |this: &mut Self, input: NodeId| {
            if !fresh {
                return this.value(input);
            }
            let write = this.graph.node(input);
            let state = write.inputs[0];
            let old = this.input(Source::State(state), this.shape(state));
            let new = this.value(write.inputs[1]);
            let (axis, interleave) = (this.b.int(0), this.b.boolean(false));
            this.b.op(
                &[rows + tokens, kv_heads, dim],
                &format!(
                    "concat(axis = {axis}, interleave = {interleave}, values = ({old}, {new}))"
                ),
            )
        };
        let length = rows + if fresh { tokens } else { 0 };
        let [k, v] = [inputs[1], inputs[2]].map(|input| {
            let x = cached(self, input);
            self.transpose(&x, &[length, kv_heads, dim], &[1, 0, 2])
        });
        let q = self.value(inputs[0]);
        let scale = self.b.scalar(1.0 / (dim as f32).sqrt());
        let q = self.binary("mul", &[tokens, heads, dim], &q, &scale);
        let q = self.transpose(&q, &[tokens, heads, dim], &[1, 0, 2]);
        let q = self.reshape(&q, &[kv_heads, group * tokens, dim]);
        let scores = self.matmul(&[kv_heads, group * tokens, length], &q, &k, true);
        let shape = [kv_heads, group, tokens, length];
        let scores = self.reshape(&scores, &shape);
        let scores = if causal {
            let pos = root(self.graph, inputs[3]);
            let mask = Source::Mask {
                pos,
                tokens,
                rows,
                fresh,
            };
            let mask = self.input(mask, vec![tokens, length]);
            self.binary("add", &shape, &scores, &mask)
        } else {
            scores
        };
        let axis = self.b.int(3);
        let weights = (self.b).op(&shape, &format!("softmax(axis = {axis}, x = {scores})"));
        let weights = self.reshape(&weights, &[kv_heads, group * tokens, length]);
        let out = self.matmul(&[kv_heads, group * tokens, dim], &weights, &v, false);
        let out = self.reshape(&out, &[heads, tokens, dim]);
        self.transpose(&out, &[heads, tokens, dim], &[1, 0, 2])
    }
}

/// Lowers a segment, with `parameter` giving the values of a parameter, and
/// its constants written to `blobs`, which say they hold `tensors`.
pub(super) fn lower<W: io::Write>(
    graph: &Graph,
    segment: &Segment,
    parameter: &dyn Fn(NodeId, Range<usize>) -> Vec<f32>,
    blobs: W,
    tensors: u32,
) -> (Program, W) {
    let mut l = Lowerer {
        graph,
        parameter,
        b: Builder::new(blobs, tensors),
        vars: HashMap::new(),
        parts: HashMap::new(),
        inputs: Vec::new(),
    };
    for &id in &segment.nodes {
        l.lower(id, &segment.writes);
    }
    let mut outputs = Vec::new();
    for &id in &segment.outputs {
        let parts = match l.parts.remove(&id) {
            Some(parts) => parts,
            None => vec![(
                l.vars[&id].clone(),
                0..*graph.node(id).ty.shape.last().unwrap(),
            )],
        };
        for (var, columns) in parts {
            l.b.output(&var);
            outputs.push((var, id, columns));
        }
    }
    let (weights, tensors) = (l.b.size(), l.b.tensors());
    let (text, blobs) = l.b.finish();
    let program = Program {
        text,
        weights,
        tensors,
        inputs: l.inputs,
        outputs,
    };
    (program, blobs)
}
