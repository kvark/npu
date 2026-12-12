//! From nodes of a graph to operations of the cores: which nodes run
//! together, and what each core does for them.
//!
//! Matrix products of one input become one operation, along with an RMS
//! norm of the input and, after them, a residual addition or `silu(gate) *
//! up`: those nodes are absorbed. So are writes to states that only
//! attention on the NPU reads: values go straight to their rows. Lowering
//! those, and attention, takes the position of the run, so they are lowered
//! again for every run.
//!
//! Every core of an operation takes the same values, those in its
//! `broadcasts`, and streams the rest of its input.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    ARG_POOL, ARG_WEIGHTS, CORES, Range,
    core::{self, Routine, command, input_address, memory},
};
use crate::{
    Bf16, DType,
    ir::{Graph, NodeId, Op, Unary},
};

/// Part of a core's input: bytes from an offset of a buffer argument.
#[derive(Debug)]
pub(super) struct Input {
    pub arg: u8,
    pub offset: usize,
    pub bytes: usize,
    /// Bytes of a row and from one row to the next, for rows apart.
    pub rows: Option<(usize, usize)>,
}

/// A core's share of an operation: its command, its input streamed from host
/// memory, and where its output goes.
#[derive(Debug)]
pub(super) struct Task {
    pub core: usize,
    pub command: Vec<u32>,
    /// In whole chunks.
    pub inputs: Vec<Input>,
    /// Core memory that the output streams from.
    pub local: u32,
    /// Byte offsets in the pool and lengths in words of the output's parts.
    pub outputs: Vec<(usize, usize)>,
}

/// Tasks on distinct cores in order, done together.
#[derive(Debug)]
pub(super) struct Operation {
    pub tasks: Vec<Task>,
    /// Values of the pool that every core takes, in `memory::IN`.
    pub broadcasts: Vec<Range>,
}

/// Where a block of 16 rows of a matrix goes in the weights, transposed: its
/// index, its offset, and for `int8` weights that of its scales.
#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub block: usize,
    pub offset: usize,
    pub scales: usize,
}

pub(super) enum Lowered {
    Cpu,
    Npu(Vec<Operation>),
    /// Part of an operation of another node.
    Absorbed,
}

/// Cosines, then sines, of the angles of rope at the position in `pos`: at
/// `offset` in the pool, past the values of the graph.
pub(super) struct Table {
    pub offset: usize,
    pub theta: f32,
    pub dim: usize,
    pub pos: NodeId,
}

/// Matrix products of one input.
struct Linear {
    products: Vec<NodeId>,
    /// An RMS norm that the input comes from.
    norm: Option<NodeId>,
    end: End,
    /// Offset and bytes of the weights of each core's share.
    shares: Vec<(usize, usize)>,
}

enum End {
    /// The products are the results.
    Plain,
    /// `residual + product`, of the only product.
    Residual { add: NodeId, residual: NodeId },
    /// `silu(gate) * up`: the multiplication, of the products `[gate, up]`.
    SwiGlu(NodeId),
}

/// Input of `bytes` from `offset` of buffer `arg`, read in whole chunks.
fn input(arg: u8, offset: usize, bytes: usize) -> Input {
    Input {
        arg,
        offset,
        bytes: core::chunks(bytes) * core::CHUNK_BYTES,
        rows: None,
    }
}

/// Loads values of the pool on chip, as they are.
pub(super) fn load((offset, bytes): Range) -> Operation {
    let task = |(core, first, chunks): (usize, usize, usize)| {
        let start = first * core::CHUNK_BYTES;
        let words = (chunks * core::CHUNK_BYTES).min(bytes - start) / 4;
        Task {
            core,
            command: vec![command::LOAD, chunks as u32],
            inputs: vec![input(ARG_POOL, offset + start, words * 4)],
            local: memory::Y,
            outputs: vec![(offset + start, words)],
        }
    };
    Operation {
        tasks: shares(core::chunks(bytes)).map(task).collect(),
        broadcasts: Vec::new(),
    }
}

/// `count` items over the cores: the core, first index and count of each
/// share.
fn shares(count: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let cores = count.min(CORES);
    (0..cores).scan(0, move |first, core| {
        let share = count / cores + (core < count % cores) as usize;
        *first += share;
        Some((core, *first - share, share))
    })
}

/// Words of an RMS norm's command: `1 / (2 length)` in three `bf16` parts,
/// then `eps / 2`.
fn norm_words(length: usize, eps: f32) -> [u32; 3] {
    let scale = 0.5 / length as f32;
    let h = Bf16::from_f32(scale);
    let m = Bf16::from_f32(scale - h.to_f32());
    let l = Bf16::from_f32(scale - h.to_f32() - m.to_f32());
    [
        h.0 as u32 | (m.0 as u32) << 16,
        l.0 as u32,
        (eps / 2.0).to_bits(),
    ]
}

/// Why the NPU does not take something, unless `ok`.
/// Operations a node takes at most. Each takes the weights or vectors it
/// needs again, and instructions of its own: past four, the CPU is faster.
const MAX_OPERATIONS: usize = 4;

/// A node that takes `count` operations, or why it may not.
fn operations(count: usize, what: impl FnOnce() -> String) -> Result<(), String> {
    require(count <= MAX_OPERATIONS, || {
        format!("{}, over {MAX_OPERATIONS} operations", what())
    })
}

fn require(ok: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why()) }
}

/// Whether the NPU takes a matrix product, or why not.
fn takes_product(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let Op::MatMul { transpose_b } = node.op else {
        return Err("not a product".into());
    };
    let (x, w) = (graph.node(node.inputs[0]), graph.node(node.inputs[1]));
    require(transpose_b, || {
        "a product by a matrix not transposed".into()
    })?;
    let weights = matches!(w.op, Op::Parameter { .. });
    require(weights, || "a product of two activations".into())?;
    let dtype = w.ty.dtype;
    let quantized = matches!(dtype, DType::BF16 | DType::Q8);
    require(quantized, || format!("weights in {dtype:?}"))?;
    let dtype = x.ty.dtype;
    require(dtype == DType::F32, || format!("an input in {dtype:?}"))?;
    let &[rows, columns] = &w.ty.shape[..] else {
        return Err(format!("weights of shape {:?}", w.ty.shape));
    };
    let block = core::BLOCK;
    require(rows.is_multiple_of(block), || {
        format!("{rows} rows, not a multiple of {block}")
    })?;
    let chunk = 2 * core::CHUNK;
    require(columns.is_multiple_of(chunk), || {
        format!("{columns} columns, not a multiple of {chunk}")
    })?;
    let most = core::MAX_COLUMNS.min(core::MAX_INPUT);
    require(columns <= most, || {
        format!("{columns} columns, over {most}")
    })?;
    let most = (memory::SCALES - memory::Y) as usize / (4 * block) * block * CORES;
    require(rows <= most, || format!("{rows} rows, over {most}"))?;
    // An operation a token.
    let tokens = x.ty.num_elements() / columns;
    operations(tokens, || format!("{tokens} tokens"))
}

/// Whether the NPU takes an RMS norm, or why not.
fn takes_norm(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let Op::RmsNorm { .. } = node.op else {
        return Err("not an RMS norm".into());
    };
    let (x, w) = (graph.node(node.inputs[0]), graph.node(node.inputs[1]));
    let dtype = x.ty.dtype;
    require(dtype == DType::F32, || format!("an input in {dtype:?}"))?;
    let dtype = w.ty.dtype;
    require(dtype == DType::BF16, || format!("weights in {dtype:?}"))?;
    let length = w.ty.num_elements();
    require(length.is_multiple_of(16), || {
        format!("rows of {length}, not a multiple of 16")
    })?;
    let most = core::MAX_INPUT;
    require(length <= most, || format!("rows of {length}, over {most}"))?;
    // Rows of a core each, as many as an input buffer holds.
    let rows = x.ty.num_elements() / length;
    let each = CORES.min(core::MAX_INPUT / length);
    operations(rows.div_ceil(each), || format!("{rows} rows"))
}

/// Whether the NPU takes rope: of one token, from a table per position. Or
/// why not.
fn takes_rope(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let Op::Rope { .. } = node.op else {
        return Err("not rope".into());
    };
    let &[tokens, heads, dim] = &node.ty.shape[..] else {
        return Err(format!("values of shape {:?}", node.ty.shape));
    };
    require(tokens == 1, || format!("{tokens} tokens at a time"))?;
    let dtype = node.ty.dtype;
    require(dtype == DType::F32, || format!("values in {dtype:?}"))?;
    require(dim.is_multiple_of(32), || {
        format!("heads of {dim}, not a multiple of 32")
    })?;
    let head = dim * 4;
    let fits = heads * dim <= core::MAX_INPUT
        && heads.div_ceil(CORES) * head <= (memory::END - memory::Y) as usize
        && head <= (memory::W[0] - memory::X) as usize;
    require(fits, || format!("{heads} heads of {dim}, too many"))
}

/// Whether the NPU takes attention, of one token, given the rows of `k` and
/// `v`: the shapes of `q` and of the states. Or why not.
fn takes_attention(q: &[usize], state: &[usize]) -> Result<(), String> {
    let (&[tokens, hq, d], &[s, hkv, _]) = (q, state) else {
        return Err(format!("queries of shape {q:?} over states of {state:?}"));
    };
    require(tokens == 1, || format!("{tokens} queries at a time"))?;
    require(hq.is_multiple_of(hkv), || {
        format!("{hq} heads over {hkv} of keys")
    })?;
    require(
        d.is_multiple_of(64) && core::CHUNK_BYTES.is_multiple_of(d * 4),
        || format!("heads of {d}, not 64 or 128 or 256"),
    )?;
    let group = hq / hkv;
    let fits = group * d <= core::MAX_QUERY && hq * d <= core::MAX_INPUT;
    require(fits, || format!("{hq} heads of {d}, too many"))?;
    let rows = core::CHUNK_BYTES / (d * 4);
    require(s.is_multiple_of(rows), || {
        format!("{s} rows of keys, not a multiple of {rows}")
    })?;
    let (scores, most) = (group * s.next_multiple_of(16), core::MAX_SCORES);
    require(scores <= most, || {
        format!("{group} heads of {s} scores, over {most}")
    })
}

/// Whether the NPU takes a lane-wise operation, or why not.
fn takes_map(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let count = node.ty.num_elements();
    for &input in &node.inputs {
        let ty = &graph.node(input).ty;
        let dtype = ty.dtype;
        require(dtype == DType::F32, || format!("an input in {dtype:?}"))?;
        let values = ty.num_elements();
        require(values == count, || {
            format!("an input of {values} values, not {count}")
        })?;
    }
    require(count.is_multiple_of(16), || {
        format!("{count} values, not a multiple of 16")
    })?;
    // As many as an input buffer holds at a time.
    operations(count.div_ceil(core::MAX_INPUT), || {
        format!("{count} values")
    })
}

/// Groups matrix products by their input and the type of their weights,
/// with what goes around them, by their first product.
fn linears(graph: &Graph, users: &[Vec<NodeId>]) -> BTreeMap<NodeId, Linear> {
    let outputs: HashSet<NodeId> = graph.outputs().iter().copied().collect();
    let only_user = |id: NodeId| match users[id as usize][..] {
        [user] if !outputs.contains(&id) => Some(user),
        _ => None,
    };
    let mut groups = BTreeMap::<(NodeId, bool), Vec<NodeId>>::new();
    for id in 0..graph.nodes().len() as NodeId {
        if takes_product(graph, id).is_ok() {
            let [x, w] = graph.node(id).inputs[..] else {
                unreachable!()
            };
            let quantized = graph.node(w).ty.dtype == DType::Q8;
            groups.entry((x, quantized)).or_default().push(id);
        }
    }
    let swiglu = |gate: NodeId, up: NodeId| {
        let silu = only_user(gate).filter(|&s| graph.node(s).op == Op::Unary(Unary::Silu))?;
        let mul = only_user(silu)?;
        let node = graph.node(mul);
        let operands = node.inputs[..] == [silu, up] || node.inputs[..] == [up, silu];
        (matches!(node.op, Op::Mul) && operands && only_user(up) == Some(mul)).then_some(mul)
    };
    let residual = |product: NodeId| {
        let add = only_user(product)?;
        let node = graph.node(add);
        let &[a, b] = &node.inputs[..] else {
            return None;
        };
        let residual = if a == product { b } else { a };
        let fits = graph.node(product).ty.shape.last().copied()? <= core::MAX_INPUT;
        let same = graph.node(residual).ty == graph.node(product).ty;
        (matches!(node.op, Op::Add) && same && fits && residual < product)
            .then_some(End::Residual { add, residual })
    };
    groups
        .into_iter()
        .flat_map(|((x, _), mut products)| {
            let norm = (takes_norm(graph, x).is_ok()
                && !outputs.contains(&x)
                && users[x as usize].iter().all(|u| products.contains(u)))
            .then_some(x);
            let end = match products[..] {
                [product] => residual(product),
                [a, b] => [(a, b), (b, a)].into_iter().find_map(|(gate, up)| {
                    let mul = swiglu(gate, up)?;
                    products = vec![gate, up];
                    Some(End::SwiGlu(mul))
                }),
                _ => None,
            };
            // Results of plain products go down a run each, and one may
            // split between halves: three at a time fit the four runs an
            // operation writes.
            let ends = match end {
                Some(end) => vec![(products, end)],
                None => (products.chunks(3))
                    .map(|chunk| (chunk.to_vec(), End::Plain))
                    .collect(),
            };
            ends.into_iter().map(move |(products, end)| {
                let first = *products.iter().min().unwrap();
                let linear = Linear {
                    products,
                    norm,
                    end,
                    shares: Vec::new(),
                };
                (first, linear)
            })
        })
        .collect()
}

/// How a session's graph runs on the NPU: decided once, then lowered for
/// each position.
pub(super) struct Lowerer {
    routines: Vec<u32>,
    linears: BTreeMap<NodeId, Linear>,
    absorbed: HashSet<NodeId>,
    /// Writes to states, by the node whose value they take.
    writes: HashMap<NodeId, NodeId>,
    attention: HashSet<NodeId>,
    /// Why the NPU does not take attention, or the writes it reads.
    refusals: HashMap<NodeId, String>,
    /// Offset of the table of each rope node.
    ropes: HashMap<NodeId, usize>,
    pub tables: Vec<Table>,
    pub placements: HashMap<NodeId, Vec<Placement>>,
    pub weights_size: usize,
    /// Bytes of the pool, with the tables.
    pub pool_size: usize,
}

/// A node's value, past reshapes.
fn source(graph: &Graph, mut id: NodeId) -> NodeId {
    while let Op::Reshape = graph.node(id).op {
        id = graph.node(id).inputs[0];
    }
    id
}

impl Lowerer {
    /// Plans the NPU's part in a graph whose values take `pool_size` bytes.
    pub fn new(graph: &Graph, pool_size: usize, routines: &[u32]) -> Self {
        let nodes = graph.nodes();
        let mut users = vec![Vec::new(); nodes.len()];
        for (id, node) in nodes.iter().enumerate() {
            for &input in &node.inputs {
                users[input as usize].push(id as NodeId);
            }
        }
        let mut linears = linears(graph, &users);
        let mut lowerer = Self {
            routines: routines.to_vec(),
            linears: BTreeMap::new(),
            absorbed: HashSet::new(),
            writes: HashMap::new(),
            attention: HashSet::new(),
            refusals: HashMap::new(),
            ropes: HashMap::new(),
            tables: Vec::new(),
            placements: HashMap::new(),
            weights_size: 0,
            pool_size,
        };

        // Weights by shares of the cores, in units of the operation: blocks
        // in turn of the two products of `silu(gate) * up`. `int8` ones take
        // a chunk of scales before every few blocks.
        for linear in linears.values_mut() {
            let matrices: Vec<_> = (linear.products.iter())
                .map(|&p| graph.node(p).inputs[1])
                .collect();
            let ty = &graph.node(matrices[0]).ty;
            let block_bytes = core::BLOCK * ty.shape[1] * ty.dtype.size();
            let quantized = ty.dtype == DType::Q8;
            let blocks_of = |m: NodeId| graph.node(m).ty.shape[0] / core::BLOCK;
            let (blocks, per_unit): (Vec<(NodeId, usize)>, usize) = match linear.end {
                End::SwiGlu(_) => {
                    let pairs = (0..blocks_of(matrices[0]))
                        .flat_map(|i| matrices.iter().map(move |&m| (m, i)));
                    (pairs.collect(), 2)
                }
                _ => {
                    let all = matrices
                        .iter()
                        .flat_map(|&m| (0..blocks_of(m)).map(move |i| (m, i)));
                    (all.collect(), 1)
                }
            };
            let size = &mut lowerer.weights_size;
            for (_, first, units) in shares(blocks.len() / per_unit) {
                let start = *size;
                let mut scales = 0;
                for (k, &(matrix, block)) in blocks[first * per_unit..][..units * per_unit]
                    .iter()
                    .enumerate()
                {
                    if quantized && k.is_multiple_of(core::SCALED_BLOCKS) {
                        scales = *size;
                        *size += core::CHUNK_BYTES;
                    }
                    let offset = *size;
                    *size += block_bytes;
                    let scales = scales + k % core::SCALED_BLOCKS * core::BLOCK * 4;
                    let placement = Placement {
                        block,
                        offset,
                        scales,
                    };
                    lowerer
                        .placements
                        .entry(matrix)
                        .or_default()
                        .push(placement);
                }
                linear.shares.push((start, *size - start));
            }
            let absorbed = &mut lowerer.absorbed;
            absorbed.extend(&linear.products[1..]);
            absorbed.extend(linear.norm);
            match linear.end {
                End::Plain => {}
                End::Residual { add, .. } => {
                    absorbed.insert(add);
                }
                End::SwiGlu(mul) => {
                    absorbed.insert(mul);
                    absorbed.extend(&graph.node(mul).inputs);
                }
            }
        }
        let plain: HashSet<NodeId> = (linears.values())
            .filter(|l| matches!(l.end, End::Plain))
            .flat_map(|l| l.products.iter().copied())
            .collect();

        // Attention, with the writes of its rows: values made on the NPU, for
        // the writes only.
        let only_user = |id: NodeId| match users[id as usize][..] {
            [user] => Some(user),
            _ => None,
        };
        for id in 0..nodes.len() as NodeId {
            let node = graph.node(id);
            let Op::Attention { causal: true } = node.op else {
                continue;
            };
            let writes = node.inputs[1..3].iter().map(|&write| {
                let w = graph.node(write);
                let Op::Write = w.op else {
                    return Err("keys or values not written to a state".to_string());
                };
                let (state, value) = (w.inputs[0], source(graph, w.inputs[1]));
                let mut chain = value;
                while chain != write {
                    chain = only_user(chain).ok_or("keys or values with other users")?;
                }
                let on_npu = plain.contains(&value) || takes_rope(graph, value).is_ok();
                require(on_npu, || "keys or values made on the CPU".into())?;
                let only = matches!(graph.node(state).op, Op::State { .. })
                    && users[state as usize] == [write]
                    && users[write as usize] == [id];
                require(only, || "a state with other users".into())?;
                let dtype = w.ty.dtype;
                require(dtype == DType::F32, || format!("a state in {dtype:?}"))?;
                takes_attention(&graph.node(node.inputs[0]).ty.shape, &w.ty.shape)?;
                Ok((value, write))
            });
            match writes.collect::<Result<Vec<_>, _>>() {
                Ok(writes) => {
                    for (value, write) in writes {
                        lowerer.writes.insert(value, write);
                        lowerer.absorbed.insert(write);
                    }
                    lowerer.attention.insert(id);
                }
                Err(why) => {
                    for &write in &node.inputs[1..3] {
                        if let Op::Write = graph.node(write).op {
                            let why = "the attention that reads it is on the CPU".into();
                            lowerer.refusals.insert(write, why);
                        }
                    }
                    lowerer.refusals.insert(id, why);
                }
            }
        }

        // Tables of rope, one per angles and position.
        let mut tables = HashMap::new();
        for id in 0..nodes.len() as NodeId {
            let node = graph.node(id);
            let Op::Rope { theta } = node.op else {
                continue;
            };
            if takes_rope(graph, id).is_err() {
                continue;
            }
            let (dim, pos) = (node.ty.shape[2], node.inputs[1]);
            let offset = *tables
                .entry((theta.to_bits(), dim, pos))
                .or_insert_with(|| {
                    let offset = lowerer.pool_size;
                    lowerer.pool_size += (dim * 4).next_multiple_of(64);
                    lowerer.tables.push(Table {
                        offset,
                        theta,
                        dim,
                        pos,
                    });
                    offset
                });
            lowerer.ropes.insert(id, offset);
        }
        lowerer.linears = linears;
        lowerer
    }

    /// Why the NPU does not take a node.
    pub fn refusal(&self, graph: &Graph, id: NodeId) -> String {
        if let Some(why) = self.refusals.get(&id) {
            return why.clone();
        }
        let why = match graph.node(id).op {
            Op::MatMul { .. } => takes_product(graph, id),
            Op::RmsNorm { .. } => takes_norm(graph, id),
            Op::Rope { .. } => takes_rope(graph, id),
            Op::Add | Op::Mul | Op::Unary(Unary::Silu) => takes_map(graph, id),
            _ => Ok(()),
        };
        why.err().unwrap_or_else(|| "no NPU kernel".into())
    }

    /// Lowers a node, given the position each node of positions holds.
    pub fn lower(
        &self,
        graph: &Graph,
        offsets: &[usize],
        id: NodeId,
        pos: &dyn Fn(NodeId) -> usize,
    ) -> Lowered {
        let context = Context {
            lowerer: self,
            graph,
            offsets,
            pos,
        };
        match self.linears.get(&id) {
            Some(linear) => Lowered::Npu(context.linear(linear)),
            None if self.absorbed.contains(&id) => Lowered::Absorbed,
            None => context.node(id).map_or(Lowered::Cpu, Lowered::Npu),
        }
    }
}

struct Context<'a> {
    lowerer: &'a Lowerer,
    graph: &'a Graph,
    offsets: &'a [usize],
    pos: &'a dyn Fn(NodeId) -> usize,
}

impl Context<'_> {
    fn offset(&self, id: NodeId) -> usize {
        self.offsets[id as usize]
    }

    /// Where a node's value goes: its own storage, or a row of a state.
    fn destination(&self, id: NodeId) -> usize {
        let Some(&write) = self.lowerer.writes.get(&id) else {
            return self.offset(id);
        };
        let w = self.graph.node(write);
        let value = &self.graph.node(w.inputs[1]).ty;
        let row = value.size() / value.shape[0];
        self.offset(w.inputs[0]) + (self.pos)(w.inputs[2]) * row
    }

    fn linear(&self, linear: &Linear) -> Vec<Operation> {
        let graph = self.graph;
        let x = graph.node(linear.products[0]).inputs[0];
        let source = linear.norm.map_or(x, |norm| graph.node(norm).inputs[0]);
        let matrices: Vec<_> = (linear.products.iter())
            .map(|&p| graph.node(p).inputs[1])
            .collect();
        let columns = graph.node(matrices[0]).ty.shape[1];
        let rows = |i: usize| graph.node(matrices[i]).ty.shape[0];
        let tokens = graph.node(x).ty.num_elements() / columns;
        let dtype = graph.node(matrices[0]).ty.dtype;
        let block_bytes = core::BLOCK * columns * dtype.size();

        // Rows of the result, per token: the first, count and node of each
        // part.
        let parts: Vec<(usize, usize, NodeId)> = match linear.end {
            End::Plain => (linear.products.iter().enumerate())
                .scan(0, |row, (i, &p)| {
                    *row += rows(i);
                    Some((*row - rows(i), rows(i), p))
                })
                .collect(),
            End::Residual { add, .. } => vec![(0, rows(0), add)],
            End::SwiGlu(mul) => vec![(0, rows(0), mul)],
        };
        let (routine, residual) = match linear.end {
            End::Plain => (Routine::Identity, None),
            End::Residual { residual, .. } => (Routine::Add, Some(residual)),
            End::SwiGlu(_) => (Routine::SiluMul, None),
        };
        let total: usize = parts.iter().map(|p| p.1).sum();
        let blocks = if matches!(linear.end, End::SwiGlu(_)) {
            2
        } else {
            1
        };
        let norm = linear.norm.map(|norm| {
            let Op::RmsNorm { eps } = graph.node(norm).op else {
                unreachable!()
            };
            (graph.node(norm).inputs[1], norm_words(columns, eps))
        });

        let operation = |t: usize| {
            let task = |(core, first, units): (usize, usize, usize)| {
                let mut inputs = Vec::new();
                let mut command = vec![
                    command::MATRIX,
                    (block_bytes / core::CHUNK_BYTES) as u32,
                    (columns / 16) as u32,
                    1,
                ];
                match norm {
                    Some((weight, words)) => {
                        inputs.push(input(ARG_POOL, self.offset(weight), columns * 2));
                        command.push(core::chunks(columns * 2) as u32);
                        command.extend(words);
                    }
                    None => command.extend([0; 4]),
                }
                command.push(self.lowerer.routines[routine as usize]);
                let (start, end) = (first * core::BLOCK, (first + units) * core::BLOCK);
                let output = core::local(memory::Y);
                command.push(match (residual, blocks) {
                    (Some(_), _) => input_address(1, start * 4),
                    (None, 2) => output,
                    (None, _) => 0,
                });
                command.extend([units as u32, blocks as u32, (dtype == DType::Q8) as u32]);
                command.extend([0, 0, output]);
                let (weights, bytes) = linear.shares[core];
                inputs.push(input(ARG_WEIGHTS, weights, bytes));
                let outputs = (parts.iter())
                    .filter_map(|&(row, count, node)| {
                        let (a, b) = (start.max(row), end.min(row + count));
                        let offset = self.destination(node) + (t * count + a - row) * 4;
                        (a < b).then(|| (offset, b - a))
                    })
                    .collect();
                Task {
                    core,
                    command,
                    inputs,
                    local: memory::Y,
                    outputs,
                }
            };
            let mut broadcasts = vec![(self.offset(source) + t * columns * 4, columns * 4)];
            broadcasts.extend(residual.map(|r| (self.offset(r) + t * total * 4, total * 4)));
            Operation {
                tasks: shares(total / core::BLOCK).map(task).collect(),
                broadcasts,
            }
        };
        (0..tokens).map(operation).collect()
    }

    /// Operations of a node on its own, if the NPU takes it.
    fn node(&self, id: NodeId) -> Option<Vec<Operation>> {
        let graph = self.graph;
        let node = graph.node(id);
        let y = self.offset(id);
        let offset = |i: usize| self.offset(node.inputs[i]);
        let routines = &self.lowerer.routines;
        match node.op {
            Op::Add | Op::Mul | Op::Unary(Unary::Silu) if takes_map(graph, id).is_ok() => {
                let count = node.ty.num_elements();
                let routine = match node.op {
                    Op::Add => Routine::Add,
                    Op::Mul => Routine::Mul,
                    _ => Routine::Silu,
                };
                // `f(b)` takes the only input. Pieces of what input buffers
                // hold, from byte `piece`.
                let b = node.inputs.len() - 1;
                let operation = |piece: usize| {
                    let task = |(core, first, vectors): (usize, usize, usize)| {
                        let start = first * 64;
                        Task {
                            core,
                            command: vec![
                                command::MAP,
                                routines[routine as usize],
                                input_address(0, start),
                                vectors as u32,
                                input_address(b, start),
                            ],
                            inputs: Vec::new(),
                            local: memory::Y,
                            outputs: vec![(y + piece + start, vectors * 16)],
                        }
                    };
                    let bytes = (count * 4 - piece).min(core::MAX_INPUT * 4);
                    Operation {
                        tasks: shares(bytes / 64).map(task).collect(),
                        broadcasts: (0..node.inputs.len())
                            .map(|i| (offset(i) + piece, bytes))
                            .collect(),
                    }
                };
                Some(
                    (0..count * 4)
                        .step_by(core::MAX_INPUT * 4)
                        .map(operation)
                        .collect(),
                )
            }
            Op::RmsNorm { eps } if takes_norm(graph, id).is_ok() => {
                let length = graph.node(node.inputs[1]).ty.num_elements();
                let (rows, bytes) = (node.ty.num_elements() / length, length * 4);
                let task = |core: usize, row: usize| {
                    let mut command = vec![
                        command::RMS_NORM,
                        input_address(0, core * bytes),
                        core::chunks(length * 2) as u32,
                        (length / 16) as u32,
                    ];
                    command.extend(norm_words(length, eps));
                    Task {
                        core,
                        command,
                        inputs: vec![input(ARG_POOL, offset(1), length * 2)],
                        local: memory::Y,
                        outputs: vec![(y + row * bytes, length)],
                    }
                };
                // Rows of a few at a time, a core each.
                let rows: Vec<_> = (0..rows).collect();
                let each = CORES.min(core::MAX_INPUT / length);
                let operations = rows.chunks(each).map(|rows| Operation {
                    tasks: rows.iter().enumerate().map(|(c, &r)| task(c, r)).collect(),
                    broadcasts: vec![(offset(0) + rows[0] * bytes, rows.len() * bytes)],
                });
                Some(operations.collect())
            }
            Op::Rope { .. } if takes_rope(graph, id).is_ok() => {
                let dim = node.ty.shape[2];
                let (table, head) = (self.lowerer.ropes[&id], dim * 4);
                let y = self.destination(id);
                let task = |(core, first, heads): (usize, usize, usize)| Task {
                    core,
                    command: vec![
                        command::ROPE,
                        heads as u32,
                        (dim / 32) as u32,
                        input_address(0, first * head),
                        core::chunks(head) as u32,
                        (head / 2) as u32,
                    ],
                    inputs: vec![input(ARG_POOL, table, head)],
                    local: memory::Y,
                    outputs: vec![(y + first * head, heads * dim)],
                };
                let heads = node.ty.shape[1];
                Some(vec![Operation {
                    tasks: shares(heads).map(task).collect(),
                    broadcasts: vec![(offset(0), heads * head)],
                }])
            }
            Op::Attention { .. } if self.lowerer.attention.contains(&id) => {
                Some(self.attention(id))
            }
            _ => None,
        }
    }

    /// Attention of a token: a task per group of heads that share rows.
    fn attention(&self, id: NodeId) -> Vec<Operation> {
        let node = self.graph.node(id);
        let [q, k, v, pos] = node.inputs[..] else {
            unreachable!()
        };
        let (&[_, hq, d], &[s, hkv, _]) = (
            &self.graph.node(q).ty.shape[..],
            &self.graph.node(k).ty.shape[..],
        ) else {
            unreachable!()
        };
        let (group, row) = (hq / hkv, d * 4);
        let length = (self.pos)(pos) + 1;
        assert!(length <= s, "Attention past the end of the cache");
        let vectors = length.div_ceil(16);
        let rows = length.next_multiple_of(core::CHUNK_BYTES / row);
        let scale = 1.0 / (d as f32).sqrt();
        let task = |core: usize, head: usize| {
            let rows_of = |state: NodeId| Input {
                arg: ARG_POOL,
                offset: self.offset(state) + head * row,
                bytes: rows * row,
                rows: Some((row, hkv * row)),
            };
            Task {
                core,
                command: vec![
                    command::ATTENTION,
                    group as u32,
                    (d / 64) as u32,
                    input_address(0, head * group * row),
                    core::chunks(rows * row) as u32,
                    (core::CHUNK_BYTES / row) as u32,
                    vectors as u32,
                    (vectors * 16 - length) as u32,
                    (vectors * 64) as u32,
                    scale.to_bits(),
                    row as u32,
                    (group * d / 16) as u32,
                ],
                inputs: vec![rows_of(k), rows_of(v)],
                local: memory::Y,
                outputs: vec![(self.offset(id) + head * group * row, group * d)],
            }
        };
        let heads: Vec<_> = (0..hkv).collect();
        let operations = heads.chunks(CORES).map(|heads| {
            let tasks = heads.iter().enumerate();
            Operation {
                tasks: tasks.map(|(core, &head)| task(core, head)).collect(),
                broadcasts: vec![(self.offset(q), hq * row)],
            }
        });
        operations.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TensorType;

    #[test]
    fn fuses_a_layer() {
        let mut g = Graph::new();
        let matrix = |g: &mut Graph, name: &str, rows, columns| {
            g.parameter(name, TensorType::new(&[rows, columns], DType::BF16))
        };
        let x = g.input("x", TensorType::f32(&[1, 576]));
        let pos = g.input("pos", TensorType::new(&[1], DType::U32));
        let n1 = g.parameter("n1", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, n1, 1e-5);
        let [q, k, v] = [("q", 576), ("k", 192), ("v", 192)].map(|(name, rows)| {
            let w = matrix(&mut g, name, rows, 576);
            g.matmul_bt(h, w)
        });
        let qkv = q;
        let q = g.reshape(q, &[1, 9, 64]);
        let k = g.reshape(k, &[1, 3, 64]);
        let v = g.reshape(v, &[1, 3, 64]);
        let q = g.rope(q, pos, 1e5);
        let k = g.rope(k, pos, 1e5);
        let k_cache = g.state("k", TensorType::f32(&[64, 3, 64]));
        let v_cache = g.state("v", TensorType::f32(&[64, 3, 64]));
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[1, 576]);
        let wo = matrix(&mut g, "o", 576, 576);
        let o = g.matmul_bt(a, wo);
        let x = g.add(x, o);
        let n2 = g.parameter("n2", TensorType::new(&[576], DType::BF16));
        let h = g.rms_norm(x, n2, 1e-5);
        let wg = matrix(&mut g, "gate", 1536, 576);
        let wu = matrix(&mut g, "up", 1536, 576);
        let gate = g.matmul_bt(h, wg);
        let up = g.matmul_bt(h, wu);
        let gate = g.unary(Unary::Silu, gate);
        let m = g.mul(gate, up);
        let wd = matrix(&mut g, "down", 576, 1536);
        let down = g.matmul_bt(m, wd);
        let x = g.add(x, down);
        g.set_outputs(&[x]);

        // Each value apart, so that offsets tell them.
        let offsets: Vec<_> = (0..g.nodes().len()).map(|i| i << 20).collect();
        let lowerer = Lowerer::new(&g, 1 << 30, &[0; 5]);
        let mut kinds = String::new();
        let mut dynamic = Vec::new();
        for id in 0..g.nodes().len() as NodeId {
            let depends = std::cell::Cell::new(false);
            let lowered = lowerer.lower(&g, &offsets, id, &|_| {
                depends.set(true);
                5
            });
            if depends.get() {
                dynamic.push(id);
            }
            if g.node(id).op.computes() {
                kinds.push(match lowered {
                    Lowered::Cpu => 'c',
                    Lowered::Npu(_) => 'n',
                    Lowered::Absorbed => '-',
                });
            }
        }
        // norm, q k v, rope q k, write k v, attention, o add, norm,
        // gate up silu mul, down add
        assert_eq!(kinds, "-n--nn--nn--n---n-");
        let rope_k = g.node(k).inputs[1];
        let attention = g.node(a).inputs[0];
        assert_eq!(dynamic, [qkv, rope_k, attention]);

        // Every core reads all of its input, at any position.
        for position in [0, 5, 8, 63] {
            for id in 0..g.nodes().len() as NodeId {
                let Lowered::Npu(operations) = lowerer.lower(&g, &offsets, id, &|_| position)
                else {
                    continue;
                };
                for task in operations.iter().flat_map(|o| &o.tasks) {
                    let streamed: usize = task.inputs.iter().map(|i| i.bytes).sum();
                    assert_eq!(streamed, core::input_bytes(&task.command), "{task:?}");
                }
            }
        }

        // Rows of the caches at position 5.
        let lowered = |id| match lowerer.lower(&g, &offsets, id, &|_| 5) {
            Lowered::Npu(operations) => operations,
            _ => unreachable!(),
        };
        let row = 3 * 64 * 4;
        let cache = |state: NodeId| offsets[state as usize] + 5 * row;
        let rope = lowered(rope_k);
        assert_eq!(rope[0].tasks[0].outputs, [(cache(k_cache), 64)]);
        let qkv = lowered(qkv);
        let last = qkv[0].tasks.last().unwrap();
        // The last of 60 blocks over 8 cores: 7 blocks, of the rows of v.
        assert_eq!(
            last.outputs.last(),
            Some(&(cache(v_cache) + row - 112 * 4, 112))
        );
        let size = (576 + 192 + 192 + 576 + 2 * 1536 + 1536) * 576 * 2;
        assert_eq!(lowerer.weights_size, size);
    }
}
