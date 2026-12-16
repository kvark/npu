//! Which operations the DSP runs, and the commands it runs them by.
//!
//! Runs of consecutive operations the DSP supports are segments, each a
//! list of commands for the [program](super::program). The pool holds, past
//! the session's values, `f32` copies of `bf16` weights of RMS norms,
//! weights packed for HMX, the tables of rope angles, and every worker's
//! scratch memory.
//!
//! What depends on the position of a run is filled in at the run, by
//! [`Patch`]es.

use super::{
    kernels::{Kernel, Weights},
    matmul_hmx,
    program::COMMAND_WORDS,
};
use crate::{
    ir::{DType, Graph, NodeId, Op, Unary},
    session::Step,
};

/// The pool's alignment past the session's values: a vector.
const VECTOR: usize = 128;
/// Bytes kernels may read past the end of a value.
const OVERREAD: usize = 2 * VECTOR;

pub(super) type Command = [u32; COMMAND_WORDS];

/// A value of a command that depends on the position, a `u32` in the pool.
pub(super) enum Patch {
    /// Word `word` of command `command` becomes `base + position * scale`,
    /// for a position up to `limit`.
    Word {
        command: usize,
        word: usize,
        position: usize,
        base: u32,
        scale: u32,
        limit: u32,
    },
    /// The table of a rope: for rows `0..rows`, the cosines then the sines
    /// of the angles of pairs `0..half`, at `position + row`.
    Rope {
        table: usize,
        position: usize,
        rows: usize,
        half: usize,
        theta: f32,
    },
}

pub(super) struct Segment {
    pub commands: Vec<Command>,
    pub patches: Vec<Patch>,
}

/// A `bf16` parameter the DSP reads as `f32`, at `offset`.
pub(super) struct Widened {
    pub entry: usize,
    pub id: NodeId,
    pub name: String,
    pub offset: usize,
}

/// Weights `[N, K]` of matrix products on HMX, which the host packs as
/// [`matmul_hmx::pack`] does, at `offset`, with the scales of the columns
/// at `scales`.
pub(super) struct Packed {
    pub entry: usize,
    pub id: NodeId,
    pub name: String,
    pub offset: usize,
    pub scales: usize,
    pub n: usize,
    pub k: usize,
    /// Codes of `int8` weights, a byte each, rather than `f16` values.
    pub int8: bool,
}

/// Matrix products of at least this many rows run on HMX, if they can.
pub(super) const HMX_ROWS: usize = 16;

pub(super) struct Plan {
    pub steps: Vec<Step>,
    pub segments: Vec<Segment>,
    pub widened: Vec<Widened>,
    pub packed: Vec<Packed>,
    /// The size of the VTCM that HMX may use, if it may.
    hmx: Option<usize>,
    /// Where the scratch memory of worker 0 is, and of each the size.
    pub scratch: usize,
    pub scratch_size: usize,
    /// The size of the pool.
    pub size: usize,
}

/// Whether HMX computes the matrix product `id`, with `vtcm` bytes of VTCM
/// and `workers`, of which one runs HMX as others feed it.
fn on_hmx(graph: &Graph, id: NodeId, vtcm: Option<usize>, workers: usize) -> bool {
    let node = graph.node(id);
    let (Op::MatMul { transpose_b: true }, Some(vtcm)) = (&node.op, vtcm) else {
        return false;
    };
    let i = &node.inputs;
    let (&[m, k], n) = (&graph.node(i[0]).ty.shape[..], node.ty.shape[1]) else {
        return false;
    };
    let weights = graph.node(graph.storage(i[1]));
    node.ty.dtype == DType::F32
        && graph.node(i[0]).ty.dtype == DType::F32
        && matches!(weights.ty.dtype, DType::BF16 | DType::Q8)
        && matches!(weights.op, Op::Parameter { .. })
        && workers >= 2
        && m >= HMX_ROWS
        && k % 32 == 0
        && n % 32 == 0
        && matmul_hmx::layout(m, k).1 <= vtcm
}

/// Parameters that only matrix products on HMX read, from packed copies.
pub(super) fn hmx_only(graph: &Graph, vtcm: Option<usize>, workers: usize) -> Vec<NodeId> {
    let users = graph.users();
    let mut outputs = vec![false; graph.nodes().len()];
    for &id in graph.outputs() {
        outputs[id as usize] = true;
    }
    (0..graph.nodes().len() as NodeId)
        .filter(|&id| {
            if !matches!(graph.node(id).op, Op::Parameter { .. }) || outputs[id as usize] {
                return false;
            }
            let mut stack = users[id as usize].clone();
            let mut used = false;
            while let Some(user) = stack.pop() {
                if graph.node(user).op == Op::Reshape {
                    if outputs[user as usize] {
                        return false;
                    }
                    stack.extend(&users[user as usize]);
                    continue;
                }
                used = true;
                if !on_hmx(graph, user, vtcm, workers) {
                    return false;
                }
                let inputs = &graph.node(user).inputs;
                if graph.storage(inputs[1]) != id || graph.storage(inputs[0]) == id {
                    return false;
                }
            }
            used
        })
        .collect()
}

/// Whether the DSP computes a node.
/// Why the DSP does not take a node.
pub(super) fn refusal(graph: &Graph, id: NodeId) -> &'static str {
    match graph.node(id).op {
        Op::MatMul { .. }
        | Op::Add
        | Op::Mul
        | Op::Unary(Unary::Silu | Unary::Gelu)
        | Op::LayerNorm { .. }
        | Op::RmsNorm { .. }
        | Op::Rope { .. }
        | Op::Write
        | Op::Attention { .. } => "shapes or types the DSP does not take",
        _ => "no DSP kernel",
    }
}

fn supported(graph: &Graph, id: NodeId) -> bool {
    let node = graph.node(id);
    let i = &node.inputs;
    let shape = |id: NodeId| &graph.node(id).ty.shape[..];
    let dtype = |id: NodeId| graph.node(id).ty.dtype;
    if node.ty.dtype != DType::F32 || i.is_empty() || dtype(i[0]) != DType::F32 {
        return false;
    }
    match node.op {
        Op::MatMul { transpose_b } => {
            let (&[_, k], n) = (shape(i[0]), shape(id)[1]) else {
                return false;
            };
            // Rows of `b` are fetched ahead by 16-bit sizes.
            match (transpose_b, dtype(i[1])) {
                (true, DType::F32) => k % 32 == 0 && n % 32 == 0 && k < 1 << 14,
                (true, DType::BF16) => k % 64 == 0 && n % 32 == 0 && k < 1 << 15,
                (true, DType::Q8) => n % 32 == 0 && k < 1 << 16,
                (false, DType::F32) => n % 32 == 0,
                (false, DType::BF16) => n % 64 == 0,
                _ => false,
            }
        }
        Op::Add | Op::Mul if shape(i[0]) == shape(i[1]) => dtype(i[1]) == DType::F32,
        // A bias, added to every row.
        Op::Add => {
            let n = *shape(id).last().unwrap();
            shape(i[1]) == [n] && n % 32 == 0 && dtype(i[1]) == DType::F32
        }
        Op::Unary(Unary::Silu | Unary::Gelu) => true,
        Op::LayerNorm { .. } => {
            let d = *shape(id).last().unwrap();
            d % 32 == 0 && dtype(i[1]) == DType::F32 && dtype(i[2]) == DType::F32
        }
        Op::RmsNorm { .. } => {
            let d = *shape(id).last().unwrap();
            let weight = graph.node(graph.storage(i[1]));
            d % 32 == 0
                && match weight.ty.dtype {
                    DType::F32 => true,
                    DType::BF16 => matches!(weight.op, Op::Parameter { .. }),
                    _ => false,
                }
        }
        Op::Rope { .. } => shape(id)[2] % 64 == 0,
        Op::Write => dtype(i[1]) == DType::F32,
        Op::Attention { window: 0, .. } => {
            let (&[_, _, d], &[s, _, _]) = (shape(i[0]), shape(i[1])) else {
                return false;
            };
            dtype(i[1]) == DType::F32 && dtype(i[2]) == DType::F32 && d % 32 == 0 && s % 32 == 0
        }
        _ => false,
    }
}

fn bits(value: f32) -> u32 {
    value.to_bits()
}

/// Units of `count` for each of `workers` in the low half, and for each but
/// the first in the high half.
fn halves(count: usize, workers: usize) -> u32 {
    let (all, helpers) = (per(count, workers), per(count, workers - 1));
    assert!(all < 1 << 16 && helpers < 1 << 16);
    all | helpers << 16
}

/// Units of `count` for each of `workers`.
fn per(count: usize, workers: usize) -> u32 {
    count.div_ceil(workers) as u32
}

impl Plan {
    /// Plans a single graph whose values take `size` bytes at `offsets`, for
    /// `workers` workers. `None` if the DSP computes nothing.
    /// HMX computes matrix products that it can, in `hmx` bytes of VTCM.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(
        graph: &Graph,
        offsets: &[usize],
        size: usize,
        workers: usize,
        hmx: Option<usize>,
    ) -> Option<Self> {
        let (mut plan, mut plans) = Self::new_all(
            std::slice::from_ref(graph),
            &[offsets.to_vec()],
            size,
            workers,
            hmx,
        )?;
        plan.steps = plans.pop().unwrap();
        Some(plan)
    }

    /// Plans `graphs` sharing a pool of `size` bytes, deduplicating packed HMX
    /// weights and widened norm parameters across entries by parameter name.
    pub fn new_all(
        graphs: &[Graph],
        all_offsets: &[Vec<usize>],
        size: usize,
        workers: usize,
        hmx: Option<usize>,
    ) -> Option<(Self, Vec<Vec<Step>>)> {
        let mut plan = Self {
            steps: Vec::new(),
            segments: Vec::new(),
            widened: Vec::new(),
            packed: Vec::new(),
            hmx,
            scratch: 0,
            scratch_size: 0,
            size: size.next_multiple_of(VECTOR),
        };
        let mut all_steps = Vec::with_capacity(graphs.len());
        for (entry, (graph, offsets)) in graphs.iter().zip(all_offsets).enumerate() {
            let mut steps = Vec::new();
            let mut open = false;
            for (id, node) in graph.nodes().iter().enumerate() {
                let id = id as NodeId;
                if !node.op.computes() {
                    continue;
                }
                if !supported(graph, id) && !on_hmx(graph, id, hmx, workers) {
                    steps.push(Step::Cpu(id));
                    open = false;
                    continue;
                }
                if !open {
                    steps.push(Step::Npu(plan.segments.len()));
                    plan.segments.push(Segment {
                        commands: Vec::new(),
                        patches: Vec::new(),
                    });
                    open = true;
                }
                plan.command(entry, graph, offsets, id, workers);
            }
            all_steps.push(steps);
        }
        if plan.segments.is_empty() {
            return None;
        }
        plan.scratch = plan.size;
        plan.scratch_size = plan.scratch_size.next_multiple_of(VECTOR);
        plan.size += workers * plan.scratch_size + OVERREAD;
        Some((plan, all_steps))
    }

    /// Space in the pool for `bytes`, past the values.
    fn allocate(&mut self, bytes: usize) -> usize {
        let offset = self.size;
        self.size += bytes.next_multiple_of(VECTOR);
        offset
    }

    /// Adds the command of node `id` to the last segment.
    fn command(
        &mut self,
        entry: usize,
        graph: &Graph,
        offsets: &[usize],
        id: NodeId,
        workers: usize,
    ) {
        let node = graph.node(id);
        let i = &node.inputs;
        let shape = |id: NodeId| graph.node(id).ty.shape.clone();
        let at = |id: NodeId| offsets[id as usize] as u32;
        let segment = self.segments.len() - 1;
        let index = self.segments[segment].commands.len();
        let mut words: Vec<u32> = match node.op {
            Op::Add if shape(i[0]) != shape(i[1]) => {
                let n = *node.ty.shape.last().unwrap();
                let rows = node.ty.num_elements() / n;
                vec![
                    Kernel::AddRows as u32,
                    at(i[0]),
                    at(i[1]),
                    at(id),
                    rows as u32,
                    n as u32,
                    per(rows, workers),
                ]
            }
            Op::LayerNorm { eps } => {
                let d = *node.ty.shape.last().unwrap();
                let rows = node.ty.num_elements() / d;
                vec![
                    Kernel::LayerNorm as u32,
                    at(i[0]),
                    at(i[1]),
                    at(i[2]),
                    at(id),
                    rows as u32,
                    d as u32,
                    per(rows, workers),
                    bits(1.0 / d as f32),
                    bits(eps),
                ]
            }
            Op::Add | Op::Mul | Op::Unary(Unary::Silu | Unary::Gelu) => {
                let kernel = match node.op {
                    Op::Add => Kernel::Add,
                    Op::Mul => Kernel::Mul,
                    Op::Unary(Unary::Silu) => Kernel::Silu,
                    _ => Kernel::Gelu,
                };
                let n = node.ty.num_elements();
                let b = if matches!(node.op, Op::Unary(_)) {
                    i[0]
                } else {
                    i[1]
                };
                vec![
                    kernel as u32,
                    at(i[0]),
                    at(b),
                    at(id),
                    n as u32,
                    per(n / 32, workers),
                ]
            }
            Op::Write => {
                let (state, value) = (shape(i[0]), shape(i[1]));
                let n = graph.node(i[1]).ty.num_elements();
                let row = (n / value[0] * 4) as u32;
                self.segments[segment].patches.push(Patch::Word {
                    command: index,
                    word: 3,
                    position: offsets[i[2] as usize],
                    base: at(i[0]),
                    scale: row,
                    limit: (state[0] - value[0]) as u32,
                });
                let per = per(n / 32, workers);
                vec![Kernel::Copy as u32, at(i[1]), at(i[1]), 0, n as u32, per]
            }
            Op::MatMul { transpose_b } => {
                let (&[m, k], n) = (&shape(i[0])[..], shape(id)[1]) else {
                    unreachable!()
                };
                let dtype = graph.node(i[1]).ty.dtype;
                if on_hmx(graph, id, self.hmx, workers) {
                    let weights = graph.storage(i[1]);
                    let Op::Parameter { ref name } = graph.node(weights).op else {
                        unreachable!()
                    };
                    // int8 weights stay a byte each, half the memory and the
                    // reads of f16; the kernel widens them in VTCM.
                    let int8 = dtype == DType::Q8;
                    let packed = match self
                        .packed
                        .iter()
                        .find(|p| p.name == *name && p.n == n && p.k == k)
                    {
                        Some(p) => (p.offset, p.scales),
                        None => {
                            let offset = self.allocate([2, 1][int8 as usize] * n * k);
                            let scales = self.allocate(4 * n);
                            self.packed.push(Packed {
                                entry,
                                id: weights,
                                name: name.clone(),
                                offset,
                                scales,
                                n,
                                k,
                                int8,
                            });
                            (offset, scales)
                        }
                    };
                    let (parts, _) = matmul_hmx::layout(m, k);
                    let mut words = vec![
                        Kernel::MatMulHmx as u32,
                        at(i[0]),
                        // Offsets are of whole vectors: bit 0 marks int8.
                        packed.0 as u32 | int8 as u32,
                        at(id),
                        m as u32,
                        k as u32,
                        n as u32,
                        packed.1 as u32,
                        halves(m.div_ceil(32) * 16, workers),
                        // Vectors of a group's weights, in the pool.
                        halves(k / 32 * [16, 8][int8 as usize], workers),
                    ];
                    words.extend(parts.iter().map(|&p| p as u32));
                    assert_eq!(words.len(), matmul_hmx::WORDS);
                    words
                } else if transpose_b {
                    let weights = match dtype {
                        DType::F32 => Weights::F32,
                        DType::BF16 => Weights::Bf16,
                        _ => Weights::Q8,
                    };
                    let phases = weights.phases();
                    let (kernel, row, values, scales) = match weights {
                        Weights::F32 => (Kernel::MatMulF32, 4 * k, at(i[1]), 0),
                        Weights::Bf16 => (Kernel::MatMulBf16, 2 * k, at(i[1]), 0),
                        Weights::Q8 => (Kernel::MatMulQ8, k, at(i[1]) + 4 * n as u32, at(i[1])),
                    };
                    let vectors = k.div_ceil(32 * phases);
                    // Prepared rows, and for int8 their sums.
                    let sums = if weights == Weights::Q8 { m } else { 0 };
                    let prepared = (m * vectors * phases + sums) * VECTOR;
                    self.scratch_size = self.scratch_size.max(prepared);
                    vec![
                        kernel as u32,
                        at(i[0]),
                        values,
                        at(id),
                        m as u32,
                        k as u32,
                        n as u32,
                        per(n / 32, workers),
                        vectors as u32,
                        row as u32,
                        scales,
                    ]
                } else {
                    let (kernel, row, block) = match dtype {
                        DType::F32 => (Kernel::ProductF32, 4 * n, 32),
                        _ => (Kernel::ProductBf16, 2 * n, 64),
                    };
                    vec![
                        kernel as u32,
                        at(i[0]),
                        at(i[1]),
                        at(id),
                        m as u32,
                        k as u32,
                        n as u32,
                        per(n / block, workers),
                        row as u32,
                    ]
                }
            }
            Op::RmsNorm { eps } => {
                let d = *node.ty.shape.last().unwrap();
                let rows = node.ty.num_elements() / d;
                let weight = graph.storage(i[1]);
                let weight_at = if graph.node(weight).ty.dtype == DType::BF16 {
                    let Op::Parameter { ref name } = graph.node(weight).op else {
                        unreachable!()
                    };
                    match self.widened.iter().find(|w| w.name == *name) {
                        Some(w) => w.offset as u32,
                        None => {
                            let offset = self.allocate(d * 4);
                            self.widened.push(Widened {
                                entry,
                                id: weight,
                                name: name.clone(),
                                offset,
                            });
                            offset as u32
                        }
                    }
                } else {
                    at(i[1])
                };
                vec![
                    Kernel::RmsNorm as u32,
                    at(i[0]),
                    weight_at,
                    at(id),
                    rows as u32,
                    d as u32,
                    per(rows, workers),
                    bits(1.0 / d as f32),
                    bits(eps),
                ]
            }
            Op::Rope { theta } => {
                let &[t, h, d] = &shape(id)[..] else {
                    unreachable!()
                };
                let table = self.allocate(t * d * 4);
                self.segments[segment].patches.push(Patch::Rope {
                    table,
                    position: offsets[i[1] as usize],
                    rows: t,
                    half: d / 2,
                    theta,
                });
                let words = [at(i[0]), table as u32, at(id), t as u32, h as u32];
                [&[Kernel::Rope as u32][..], &words, &[d as u32 / 2]].concat()
            }
            Op::Attention { causal, .. } => {
                let (&[t, hq, d], &[s, hkv, _]) = (&shape(i[0])[..], &shape(i[1])[..]) else {
                    unreachable!()
                };
                self.scratch_size = self.scratch_size.max(s * 4);
                if causal {
                    self.segments[segment].patches.push(Patch::Word {
                        command: index,
                        word: 8,
                        position: offsets[i[3] as usize],
                        base: 1,
                        scale: 1,
                        limit: (s - t) as u32,
                    });
                }
                vec![
                    Kernel::Attention as u32,
                    at(i[0]),
                    at(i[1]),
                    at(i[2]),
                    at(id),
                    d as u32,
                    hq as u32,
                    (hq / hkv) as u32,
                    // Rows seen at t = 0: patched for each run if causal.
                    if causal { 0 } else { s as u32 },
                    bits(1.0 / (d as f32).sqrt()),
                    per(t * hq, workers),
                    (hkv * d * 4) as u32,
                    (t * hq) as u32,
                    causal as u32,
                ]
            }
            _ => unreachable!(),
        };
        assert!(words.len() <= COMMAND_WORDS);
        words.resize(COMMAND_WORDS, 0);
        self.segments[segment]
            .commands
            .push(words.try_into().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::Plan;
    use crate::{
        ir::{DType, Graph, TensorType},
        session::Step,
    };

    /// A layer of a Llama model plans as one segment, its embedding lookup
    /// aside.
    #[test]
    fn llama_layer() {
        let mut g = Graph::new();
        let ids = g.input("ids", TensorType::new(&[1], DType::U32));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let embed = g.parameter("embed", TensorType::new(&[100, 576], DType::BF16));
        let x = g.gather(embed, ids);
        let w = g.parameter("norm", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, w, 1e-5);
        let wq = g.parameter("q", TensorType::new(&[576, 576], DType::Q8));
        let q = g.matmul_bt(h, wq);
        let q = g.reshape(q, &[1, 9, 64]);
        let q = g.rope(q, pos, 1e4);
        let wk = g.parameter("k", TensorType::new(&[192, 576], DType::BF16));
        let k = g.matmul_bt(h, wk);
        let k = g.reshape(k, &[1, 3, 64]);
        let k = g.rope(k, pos, 1e4);
        let cache = g.state("cache", TensorType::f32(&[64, 3, 64]));
        let k = g.write(cache, k, pos);
        let a = g.attention(q, k, k, pos);
        let a = g.reshape(a, &[1, 576]);
        let y = g.silu(a);
        let y = g.add(y, x);
        g.set_outputs(&[y]);

        let mut offsets = Vec::new();
        let mut size = 0;
        for node in g.nodes() {
            match node.op.alias() {
                Some(input) => offsets.push(offsets[node.inputs[input] as usize]),
                None => {
                    offsets.push(size);
                    size += node.ty.size().next_multiple_of(64);
                }
            }
        }
        let plan = Plan::new(&g, &offsets, size, 4, Some(1 << 22)).unwrap();
        assert!(matches!(plan.steps[..], [Step::Cpu(_), Step::Npu(0)]));
        assert_eq!(plan.segments[0].commands.len(), 9);
        assert_eq!(plan.segments[0].patches.len(), 4);
        assert_eq!(plan.widened.len(), 1);
        assert!(plan.packed.is_empty(), "One row is not for HMX");
        assert!(plan.size >= size + 4 * plan.scratch_size);
    }

    /// Products of many rows run on HMX, with their weights packed once.
    #[test]
    fn products_on_hmx() {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[64, 576]));
        let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
        let y = g.matmul_bt(x, w);
        let z = g.matmul_bt(x, w);
        let y = g.add(y, z);
        g.set_outputs(&[y]);
        let offsets: Vec<usize> = (0..g.nodes().len()).map(|i| i << 20).collect();
        let size = g.nodes().len() << 20;
        let plan = Plan::new(&g, &offsets, size, 4, Some(1 << 22)).unwrap();
        let kinds: Vec<u32> = plan.segments[0].commands.iter().map(|c| c[0]).collect();
        let hmx = super::Kernel::MatMulHmx as u32;
        assert_eq!(kinds, [hmx, hmx, super::Kernel::Add as u32]);
        assert_eq!(plan.packed.len(), 1);
        assert_eq!(super::hmx_only(&g, Some(1 << 22), 4), [w]);
        let plan = Plan::new(&g, &offsets, size, 4, None).unwrap();
        assert!(plan.packed.is_empty(), "Without HMX");

        // Parameter reshaped to two (N, K) layouts packs twice, and a 1-input
        // user does not panic in `hmx_only`.
        let mut g = Graph::new();
        let x1 = g.input("x1", TensorType::f32(&[64, 64]));
        let x2 = g.input("x2", TensorType::f32(&[64, 128]));
        let w = g.parameter("w", TensorType::new(&[128, 64], DType::BF16));
        let w2 = g.reshape(w, &[64, 128]);
        let y1 = g.matmul_bt(x1, w);
        let y2 = g.matmul_bt(x2, w2);
        let p = g.parameter("p", TensorType::f32(&[64]));
        let p_act = g.silu(p);
        g.set_outputs(&[y1, y2, p_act]);
        let offsets: Vec<usize> = (0..g.nodes().len()).map(|i| i << 20).collect();
        let size = g.nodes().len() << 20;
        assert_eq!(super::hmx_only(&g, Some(1 << 22), 4), [w]);
        let plan = Plan::new(&g, &offsets, size, 4, Some(1 << 22)).unwrap();
        assert_eq!(plan.packed.len(), 2);
        assert_eq!(
            [
                (plan.packed[0].n, plan.packed[0].k),
                (plan.packed[1].n, plan.packed[1].k)
            ],
            [(128, 64), (64, 128)]
        );

        // Two graphs sharing a weight deduplicate packed HMX weights across entries.
        let build = |rows: usize| {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[rows, 576]));
            let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
            let y = g.matmul_bt(x, w);
            g.set_outputs(&[y]);
            g
        };
        let (g0, g1) = (build(64), build(32));
        let off0: Vec<usize> = (0..g0.nodes().len()).map(|i| i << 20).collect();
        let off1: Vec<usize> = (0..g1.nodes().len()).map(|i| i << 20).collect();
        let size = g0.nodes().len() << 20;
        let (plan, _) = Plan::new_all(&[g0, g1], &[off0, off1], size, 4, Some(1 << 22)).unwrap();
        assert_eq!(plan.packed.len(), 1);
    }
}
