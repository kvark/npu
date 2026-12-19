//! Plans a run of operations as one [`Schedule`].
//!
//! Values are split by rows, along their first axis, over the tiles, and stay
//! in CMX, as `f32`, from one operation to the next. Each has a place in DDR
//! too, where it goes if a later run or the host reads it, or to make room.
//! An operation whose values do not fit takes them from there, some rows at a
//! time.
//!
//! Weights come from DDR ahead of the products by them, in chunks of output
//! channels, to a ring of their own in CMX, broadcast to the tiles that
//! multiply by them. Of one row, each tile takes chunks of its own, as it
//! has no rows of its own. The rows of caches that attention reads are such
//! weights too: see [`Mirror`].
//!
//! Weights in `int8` are two halves of 4 bits, which the DPU multiplies by
//! one after the other, for a SHAVE core to add the results. Those of
//! [`DType::P4`] are 4 bits as they come, for one product. What the 4 bits
//! stand for is a palette of each task, set with the weights.

use std::{collections::HashMap, sync::Mutex};

use super::{
    dma::{Shape, Transfer, cmx, linear},
    dpu,
    kernels::{Binary, Kernel, LANES, SCORES, SCRATCH_BYTES, SLACK, has},
    schedule::{Barrier, DATA, Idle, Moving, Schedule, Step},
    shave,
};
use crate::{
    cpu,
    ir::{Bf16, DType, Graph, NodeId, Op},
};

/// Bytes of CMX that weights take turns in, and most of them in a chunk.
const RING: u32 = 0xA_8000;
const CHUNK: u32 = 0x3_8000;
/// Bytes of CMX for what every run needs: see [`Parameters`].
const FIXED: u32 = 0x1000;
/// Bytes of CMX for values.
const ARENA: std::ops::Range<u32> = DATA.start + FIXED..DATA.end - RING;
/// Most channels of a tensor of the DPU.
const MOST_CHANNELS: u32 = 8192;
/// Bytes of what an idle DPU multiplies: a weights table, weights and
/// activations of 16 channels, then room for the result.
const IDLE_BYTES: u32 = 256 + 512 + 64;
const POSITIONS: u32 = SCRATCH_BYTES + IDLE_BYTES;

fn padded(width: u32) -> u32 {
    width.next_multiple_of(LANES)
}

/// Rows of a value, its first axis, and values in each.
fn rows(graph: &Graph, id: NodeId) -> (u32, u32) {
    let ty = &graph.node(id).ty;
    let rows = if ty.shape.len() > 1 { ty.shape[0] } else { 1 };
    (rows as u32, (ty.num_elements() / rows.max(1)) as u32)
}

/// The weights of a product in DDR.
#[derive(Clone, Copy)]
pub(crate) struct Matrix {
    /// Output channels, a multiple of 16, and weights of each.
    pub n: u32,
    pub k: u32,
    /// Planes of 4 bits that the weights come in, see [`planes`].
    planes: u32,
    /// Output channels of a chunk.
    channels: u32,
    /// Where the weights table is, and the weights, if not in chunks that
    /// each follow a table of their own.
    table: u64,
    weights: Option<u64>,
    /// The state it mirrors, if any.
    state: Option<NodeId>,
}

struct Chunk {
    first: u32,
    n: u32,
    table: u64,
    weights: u64,
}

impl Matrix {
    /// The weights of a product, with tables, at `address`, in chunks for
    /// each of `tiles` to take as many.
    pub(crate) fn new(address: u64, n: u32, k: u32, planes: u32, tiles: u32) -> Self {
        Self {
            n: padded(n),
            k,
            planes,
            channels: padded(n.div_ceil(tiles)).min(Self::channels(k, planes)),
            table: address,
            weights: None,
            state: None,
        }
    }

    /// Most output channels of a chunk by `k` weights.
    fn channels(k: u32, planes: u32) -> u32 {
        let most = CHUNK / (Self::row_of(k, planes) + dpu::TABLE_ROW) / LANES * LANES;
        most.clamp(LANES, MOST_CHANNELS)
    }

    /// Bytes of the weights of a channel.
    fn row(&self) -> u32 {
        Self::row_of(self.k, self.planes)
    }

    fn row_of(k: u32, planes: u32) -> u32 {
        if planes == 0 { 2 * k } else { planes * k / 2 }
    }

    /// Whose palette the weights of plane `plane` are indices of, for
    /// [`dpu::Product::palette`].
    pub(crate) fn palette(&self, plane: u32) -> (u64, u32) {
        (self.table, plane)
    }

    /// Bytes of chunk after chunk, each a table and weights.
    pub(crate) fn size(&self) -> usize {
        self.n as usize * (self.row() + dpu::TABLE_ROW) as usize
    }

    /// Moves it by `bytes`.
    pub(crate) fn offset(&mut self, bytes: u64) {
        self.table += bytes;
    }

    /// Writes a matrix of its own to the buffer at `address`: `scales` of
    /// its output channels, and the weight of each from each input channel.
    pub(crate) fn write(
        &self,
        address: u64,
        scales: &[f32],
        out: &mut [u8],
        value: impl Fn(usize, usize) -> Bf16 + Sync,
    ) {
        self.write_chunks(address, scales, out, 2 * self.k, |first, weights| {
            let rows = weights.chunks_exact_mut(2 * self.k as usize);
            for (o, row) in (first..).zip(rows) {
                for (kk, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *pair = value(o, kk).0.to_le_bytes();
                }
            }
        });
    }

    /// Like [`Self::write`], for `int8` weights as halves, see [`halves`].
    pub(crate) fn write_halves(
        &self,
        address: u64,
        scales: &[f32],
        out: &mut [u8],
        value: impl Fn(usize, usize) -> i8 + Sync,
    ) {
        let row = self.k as usize / 2;
        self.write_chunks(address, scales, out, self.k / 2, |first, weights| {
            let (high, low) = weights.split_at_mut(weights.len() / 2);
            for (i, (high, low)) in high.iter_mut().zip(low).enumerate() {
                let (o, kk) = (first + i / row, 2 * (i % row));
                let [a, b] = [kk, kk + 1].map(|kk| value(o, kk) as u8 ^ 0x80);
                *high = a >> 4 | b & 0xF0;
                *low = a & 0xF | b << 4;
            }
        });
    }

    /// Writes the weights table of each chunk, of `row` bytes a channel of a
    /// plane, and its weights by the first of its channels: chunks that each
    /// follow a table of their own, a thread taking the next.
    pub(crate) fn write_chunks(
        &self,
        address: u64,
        scales: &[f32],
        out: &mut [u8],
        row: u32,
        write: impl Fn(usize, &mut [u8]) + Sync,
    ) {
        debug_assert!(self.weights.is_none());
        let channel = (self.row() + dpu::TABLE_ROW) as usize;
        let own = &mut out[(self.table - address) as usize..][..self.size()];
        let chunks = own.chunks_mut(self.channels as usize * channel);
        let chunks = Mutex::new((0..).step_by(self.channels as usize).zip(chunks));
        let threads = cpu::threads_for(self.chunks() as usize, self.size());
        cpu::on_threads(threads, &|_| {
            loop {
                let next = chunks.lock().unwrap().next();
                let Some((first, chunk)) = next else {
                    break;
                };
                let n = chunk.len() / channel;
                let (tables, weights) = chunk.split_at_mut(n * dpu::TABLE_ROW as usize);
                table(row, &scales[first..][..n], tables);
                write(first, weights);
            }
        });
    }

    fn chunks(&self) -> u32 {
        self.n.div_ceil(self.channels)
    }

    fn chunk(&self, index: u32) -> Chunk {
        let first = index * self.channels;
        let n = self.channels.min(self.n - first);
        let row = self.row() as u64;
        let (table, weights) = match self.weights {
            Some(weights) => (self.table, weights + first as u64 * row),
            None => {
                let table = self.table + first as u64 * (row + dpu::TABLE_ROW as u64);
                (table, table + (n * dpu::TABLE_ROW) as u64)
            }
        };
        Chunk {
            first,
            n,
            table,
            weights,
        }
    }
}

/// The weights table of `scales.len()` output channels, a multiple of 16, of
/// `row` bytes of weights each.
pub(crate) fn table(row: u32, scales: &[f32], out: &mut [u8]) {
    for ((o, &scale), entry) in (0..).zip(scales).zip(out.as_chunks_mut::<16>().0) {
        let words = [o * row, 0xFF_FFFF, scale.to_bits(), 0];
        for (word, bytes) in words.iter().zip(entry.as_chunks_mut::<4>().0) {
            *bytes = word.to_le_bytes();
        }
    }
}

/// A copy of a state `[S, H, D]` that attention reads, in `bf16`: for each
/// head, its keys as `S` channels of `D` weights, or its values as `D`
/// channels of `S`. `S` is rounded up to a multiple of [`SCORES`].
#[derive(Clone, Copy)]
pub(crate) struct Mirror {
    pub values: bool,
    pub heads: u32,
    pub width: u32,
    pub length: u32,
    /// Where it is: a weights table, then the matrix of each head.
    pub address: u64,
}

impl Mirror {
    /// Of a state of `shape`, at no place yet.
    pub(crate) fn new(shape: &[usize], values: bool) -> Self {
        Self {
            values,
            heads: shape[1] as u32,
            width: shape[2] as u32,
            length: (shape[0] as u32).next_multiple_of(SCORES),
            address: 0,
        }
    }

    /// Writes the weights table, at the start of `out`: scores are over the
    /// root of the width.
    pub(crate) fn write_table(&self, out: &mut [u8]) {
        let scale = match self.values {
            true => 1.0,
            false => 1.0 / (self.width as f32).sqrt(),
        };
        let (n, k) = self.shape();
        let scales = vec![scale; Matrix::channels(k, 0).min(n) as usize];
        table(2 * k, &scales, out);
    }

    /// Copies what changed in `state`, bytes `range` of it, to `out`.
    pub(crate) fn follow(&self, state: &[u8], range: std::ops::Range<usize>, out: &mut [u8]) {
        let (heads, width) = (self.heads as usize, self.width as usize);
        let row = heads * width;
        let out = out[self.table_bytes() as usize..].as_chunks_mut::<2>().0;
        let (first, last) = (range.start / 4, range.end.div_ceil(4));
        let values = state.as_chunks::<4>().0[..last].iter().enumerate();
        for (i, &value) in values.skip(first) {
            let (position, head, w) = (i / row, i % row / width, i % width);
            let place = match self.values {
                true => w * self.length as usize + position,
                false => position * width + w,
            };
            let place = head * (self.head_bytes() / 2) as usize + place;
            out[place] = Bf16::from_f32(f32::from_le_bytes(value)).0.to_le_bytes();
        }
    }

    /// Output channels of the matrices, and weights of each.
    pub(crate) fn shape(&self) -> (u32, u32) {
        match self.values {
            true => (self.width, self.length),
            false => (self.length, self.width),
        }
    }

    pub(crate) fn table_bytes(&self) -> u64 {
        let (n, k) = self.shape();
        (Matrix::channels(k, 0).min(n) * dpu::TABLE_ROW) as u64
    }

    pub(crate) fn head_bytes(&self) -> u64 {
        2 * self.width as u64 * self.length as u64
    }

    pub(crate) fn size(&self) -> usize {
        (self.table_bytes() + self.heads as u64 * self.head_bytes()) as usize
    }

    fn matrix(&self, state: NodeId, head: u32) -> Matrix {
        let (n, k) = self.shape();
        let first = self.address + self.table_bytes();
        Matrix {
            n,
            k,
            planes: 0,
            channels: Matrix::channels(k, 0),
            table: self.address,
            weights: Some(first + head as u64 * self.head_bytes()),
            state: Some(state),
        }
    }
}

/// How an operation takes a parameter.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Copied {
    /// As the weights of products, whose channels are its rows if
    /// transposed.
    Matrix { transposed: bool },
    /// As an `f32` vector.
    Vector,
}

/// How node `id`, which the NPU takes, reads input `index` of it, if from a
/// copy of a parameter.
pub(crate) fn copied(graph: &Graph, id: NodeId, index: usize) -> Option<Copied> {
    let node = graph.node(id);
    match node.op {
        Op::MatMul { transpose_b } if index == 1 => Some(Copied::Matrix {
            transposed: transpose_b,
        }),
        Op::RmsNorm { .. } if index == 1 => Some(Copied::Vector),
        Op::Add | Op::Mul if index == 1 && broadcast(graph, id) => Some(Copied::Vector),
        _ => None,
    }
}

/// Planes of 4 bits that the NPU has weights of type `ty` by `k` in, each
/// with a palette that the DPU turns them to `bf16` by: the two halves of
/// `int8`, the indices of [`DType::P4`], or none, for weights in `bf16`.
/// Those of a channel take whole units of 16 bytes.
pub(crate) fn planes(ty: DType, k: usize) -> u32 {
    match ty {
        DType::Q8 if k.is_multiple_of(32) => 2,
        DType::P4 if k.is_multiple_of(32) => 1,
        _ => 0,
    }
}

/// What the halves of `int8` weights stand for: the high ones, then the low.
pub(crate) fn halves() -> [[f32; 16]; 2] {
    let high = std::array::from_fn(|i| 16.0 * i as f32 - 128.0);
    let low = std::array::from_fn(|i| i as f32);
    [high, low]
}

/// Whether the second input of a sum or a product is a parameter that each
/// row of the first takes whole.
fn broadcast(graph: &Graph, id: NodeId) -> bool {
    let [a, b] = [0, 1].map(|i| graph.node(id).inputs[i]);
    let parameter = matches!(graph.node(b).op, Op::Parameter { .. });
    parameter && rows(graph, a).1 == graph.node(b).ty.num_elements() as u32
}

/// The kernel of the SHAVE cores that a node takes.
pub(crate) fn kernel(graph: &Graph, id: NodeId) -> Option<Kernel> {
    let node = graph.node(id);
    let width = node.ty.shape.last().copied().unwrap_or(1) as u32;
    Some(match node.op {
        Op::MatMul { .. } => {
            let weights = &graph.node(node.inputs[1]).ty;
            if planes(weights.dtype, weights.shape[1]) < 2 {
                return None;
            }
            Kernel::Binary(Binary::Add)
        }
        Op::Add => Kernel::Binary(Binary::Add),
        Op::Mul => Kernel::Binary(Binary::Mul),
        Op::Unary(function) if has(function) => Kernel::Unary(function),
        Op::Affine { scale, offset } => Kernel::Affine {
            scale: scale.to_bits(),
            offset: offset.to_bits(),
        },
        Op::RmsNorm { eps } => Kernel::RmsNorm {
            width,
            eps: eps.to_bits(),
        },
        Op::Rope { .. } => Kernel::Rope { width },
        Op::Attention { causal, .. } => Kernel::Softmax { causal },
        _ => return None,
    })
}

/// Whether the NPU takes node `id`, or why not. Attention also needs it to
/// take all writes to the states it reads.
pub(crate) fn takes(graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let input = |i: usize| graph.node(node.inputs[i]);
    let check = |holds: bool, why: &str| if holds { Ok(()) } else { Err(why.to_string()) };
    let width = node.ty.shape.last().copied().unwrap_or(1);
    let whole = || check(width % 16 == 0, "rows are not a multiple of 16");
    let known = |i: usize| {
        let op = &graph.node(graph.storage(node.inputs[i])).op;
        check(matches!(op, Op::Input { .. }), "position is not an input")
    };
    match node.op {
        Op::MatMul { transpose_b } => {
            let (x, b) = (input(0), input(1));
            let parameter = matches!(b.op, Op::Parameter { .. }) && b.ty.shape.len() == 2;
            check(parameter, "weights are not a parameter matrix")?;
            let floats = [DType::F32, DType::BF16];
            if !floats.contains(&x.ty.dtype) {
                return Err(format!("activations in {:?}", x.ty.dtype));
            }
            if !floats.contains(&node.ty.dtype) {
                return Err(format!("output in {:?}", node.ty.dtype));
            }
            check(
                transpose_b || b.ty.dtype != DType::Q8,
                "int8 weights not transposed",
            )?;
            check(b.ty.dtype != DType::Q4, "4-bit weights")?;
            let k = *x.ty.shape.last().unwrap();
            if k % 16 != 0 || k > MOST_CHANNELS as usize {
                return Err(format!(
                    "{k} columns, not a multiple of 16 up to {MOST_CHANNELS}"
                ));
            }
            let several = rows(graph, node.inputs[0]).1 as usize > k;
            check(
                !several || width % 16 == 0,
                "matrices of rows that are not a multiple of 16",
            )?;
        }
        Op::Add | Op::Mul => {
            let same = input(0).ty.num_elements() == input(1).ty.num_elements();
            check(
                same || broadcast(graph, id),
                "second operand is neither of the same shape nor a parameter",
            )?;
        }
        Op::Unary(function) => check(has(function), "no NPU kernel")?,
        Op::Affine { .. } => {}
        Op::RmsNorm { .. } => {
            whole()?;
            let parameter = matches!(input(1).op, Op::Parameter { .. });
            check(parameter, "weights are not a parameter")?;
        }
        Op::Rope { .. } => {
            check(width % 32 == 0, "heads are not a multiple of 32")?;
            known(1)?;
        }
        Op::Slice { .. } => {}
        Op::Write => known(2)?,
        Op::Attention { causal, window } => {
            check(causal, "not causal")?;
            check(window == 0, "in a window")?;
            whole()?;
            known(3)?;
            let states = [1, 2].map(|i| &graph.node(graph.storage(node.inputs[i])).op);
            let states = states.iter().all(|op| matches!(op, Op::State { .. }));
            check(states, "keys and values are not states")?;
            let long = input(1).ty.shape[0].next_multiple_of(SCORES as usize);
            check(long <= MOST_CHANNELS as usize, "too many keys")?;
        }
        _ => return Err("no NPU kernel".into()),
    }
    // Products round; the rest takes and gives `f32`.
    if !matches!(node.op, Op::MatMul { .. }) {
        let operands = match node.op {
            Op::RmsNorm { .. } | Op::Rope { .. } | Op::Slice { .. } => 1,
            Op::Write => 2,
            Op::Attention { .. } => 3,
            _ => node.inputs.len(),
        };
        let mut types = (0..operands)
            .filter(|&i| copied(graph, id, i).is_none())
            .map(|i| input(i).ty.dtype)
            .chain([node.ty.dtype]);
        if let Some(other) = types.find(|&dtype| dtype != DType::F32) {
            return Err(format!("values in {other:?}"));
        }
    }
    // With room for the constants and the turns of a kernel.
    const SPARE: u32 = 0x1_0000;
    let demand = Demand::new(graph, id);
    check(
        demand.bytes(1) + demand.temporary(1).iter().sum::<u32>()
            <= ARENA.end - ARENA.start - SPARE,
        "rows are too long",
    )
}

/// Where a value in CMX comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    /// The storage of a node, in the pool.
    Value(NodeId),
    /// A parameter, as a vector.
    Vector(NodeId),
    /// Constants of a kernel.
    Constants(Kernel),
    /// Rows of cosines and sines, by index in [`Parameters`].
    Turns(usize),
}

/// A value in CMX: rows of `width` values, padded to whole vectors, in `f32`
/// or `bf16`, split over the tiles or whole in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Item {
    source: Source,
    rows: u32,
    width: u32,
    split: bool,
    half: bool,
}

impl Item {
    fn value(graph: &Graph, id: NodeId, half: bool) -> Self {
        let (rows, width) = rows(graph, id);
        Self {
            source: Source::Value(graph.storage(id)),
            rows,
            width,
            split: true,
            half,
        }
    }

    fn whole(source: Source, width: u32) -> Self {
        Self {
            source,
            rows: 1,
            width,
            split: false,
            half: false,
        }
    }

    fn row_bytes(&self) -> u32 {
        padded(self.width) * if self.half { 2 } else { 4 }
    }

    /// Bytes of CMX for `rows` of it.
    fn bytes(&self, rows: u32) -> u32 {
        let rows = if self.split { rows } else { self.rows };
        (rows * self.row_bytes() + SLACK).next_multiple_of(64)
    }
}

/// What an operation needs in CMX.
struct Demand {
    reads: Vec<Item>,
    write: Option<Item>,
    /// Bytes of temporary memory for each row, by use.
    temporary: Vec<u32>,
}

impl Demand {
    /// But for the constants and the turns of kernels.
    fn new(graph: &Graph, id: NodeId) -> Self {
        let node = graph.node(id);
        let value = |i: usize| Item::value(graph, node.inputs[i], false);
        let vector = |i: usize| {
            let width = graph.node(node.inputs[i]).ty.num_elements() as u32;
            Item::whole(Source::Vector(node.inputs[i]), width)
        };
        let mut write = Some(Item::value(graph, id, false));
        let mut temporary = Vec::new();
        let reads = match node.op {
            Op::MatMul { .. } => {
                let k = *graph.node(node.inputs[0]).ty.shape.last().unwrap() as u32;
                let mut item = Item::value(graph, node.inputs[0], true);
                let m = item.width / k;
                let n = padded(*node.ty.shape.last().unwrap() as u32);
                let planes = planes(graph.node(node.inputs[1]).ty.dtype, k as usize);
                let chunk = 4 * m * Matrix::channels(k, planes).min(n);
                let halves = planes == 2;
                if halves {
                    temporary.push(chunk);
                }
                if m * item.rows == 1 {
                    // Each tile takes some of the output channels.
                    item.split = false;
                } else if halves || n > MOST_CHANNELS {
                    temporary.push(chunk);
                }
                vec![item]
            }
            Op::Add | Op::Mul if broadcast(graph, id) => vec![value(0), vector(1)],
            Op::Add | Op::Mul => {
                let a = value(0);
                let b = Item {
                    source: Source::Value(graph.storage(node.inputs[1])),
                    ..a
                };
                vec![a, b]
            }
            Op::RmsNorm { .. } => vec![value(0), vector(1)],
            Op::Write => {
                write = None;
                temporary.push(2 * value(1).width);
                vec![value(1)]
            }
            Op::Attention { .. } => {
                let (q, k) = (&node.ty.shape, &graph.node(node.inputs[1]).ty.shape);
                let heads = (q[1] / k[1]) as u32;
                let width = q[2] as u32;
                let length = (k[0] as u32).next_multiple_of(SCORES);
                temporary = vec![
                    2 * heads * width,
                    4 * heads * length,
                    2 * heads * length,
                    4 * heads * width,
                ];
                vec![value(0)]
            }
            _ => vec![value(0)],
        };
        Self {
            reads,
            write,
            temporary,
        }
    }

    fn bytes(&self, rows: u32) -> u32 {
        let items = self.reads.iter().chain(&self.write);
        items.map(|item| item.bytes(rows)).sum()
    }

    /// Bytes of each temporary for so many rows.
    fn temporary(&self, rows: u32) -> Vec<u32> {
        let place = |&bytes: &u32| (bytes * rows + SLACK).next_multiple_of(64);
        self.temporary.iter().map(place).collect()
    }
}

/// Rows of cosines and sines for a [`Op::Rope`].
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Turns {
    /// The index of the position of the first row.
    pub position: usize,
    pub rows: u32,
    pub width: u32,
    pub theta: f32,
}

/// Bytes past the code that the cores may fetch ahead: an inference fails if
/// they are not there.
const FETCHED: usize = 1024;

/// Code of the SHAVE cores: the runtime and kernels, with the entry and the
/// constants of each.
pub(crate) struct Kernels {
    pub code: Vec<u8>,
    places: HashMap<Kernel, (u32, Vec<u32>)>,
    idle: u32,
}

impl Kernels {
    pub(crate) fn new(kernels: impl Iterator<Item = Kernel>) -> Self {
        let mut code = shave::runtime();
        let mut push = |kernel: &[u8]| {
            code.resize(code.len().next_multiple_of(64), 0);
            let entry = shave::WINDOW + code.len() as u32;
            code.extend(kernel);
            entry
        };
        let mut nothing = shave::Assembler::default();
        nothing.ret();
        let idle = push(&nothing.finish());
        let mut places = HashMap::new();
        for kernel in kernels {
            places.entry(kernel).or_insert_with(|| {
                let (code, constants) = kernel.generate();
                (push(&code), constants)
            });
        }
        code.resize(code.len() + FETCHED, 0);
        Self { code, places, idle }
    }
}

/// What a run takes from a buffer of its own, which the host writes: the
/// constants of its kernels, then what depends on positions.
pub(crate) struct Parameters {
    /// The inputs that give positions.
    pub positions: Vec<NodeId>,
    /// With their places.
    pub turns: Vec<(Turns, usize)>,
    constants: HashMap<Kernel, usize>,
    pub size: usize,
}

impl Parameters {
    pub(crate) fn new(graph: &Graph, run: &[NodeId], kernels: &Kernels) -> Self {
        let mut this = Self {
            positions: Vec::new(),
            turns: Vec::new(),
            constants: HashMap::new(),
            size: FIXED as usize,
        };
        for &id in run {
            let node = graph.node(id);
            if let Some(kernel) = kernel(graph, id) {
                let (_, ref constants) = kernels.places[&kernel];
                // Runs read a vector even of none.
                let bytes = 64 * constants.len().max(1);
                this.constants.entry(kernel).or_insert_with(|| {
                    this.size += bytes;
                    this.size - bytes
                });
            }
            let position = match node.op {
                Op::Rope { .. } => 1,
                Op::Write => 2,
                Op::Attention { .. } => 3,
                _ => continue,
            };
            let position = graph.storage(node.inputs[position]);
            if !this.positions.contains(&position) {
                this.positions.push(position);
            }
            if let Some(turns) = this.turns_of(graph, id)
                && this.turns.iter().all(|&(other, _)| other != turns)
            {
                this.turns.push((turns, this.size));
                this.size += 4 * (turns.rows * turns.width) as usize;
            }
        }
        this
    }

    /// Whether positions fit where they go.
    pub(crate) fn fit(&self) -> bool {
        POSITIONS as usize + 4 * self.positions.len() <= FIXED as usize
    }

    fn position(&self, graph: &Graph, id: NodeId) -> usize {
        let position = graph.storage(id);
        let mut positions = self.positions.iter();
        positions.position(|&p| p == position).unwrap()
    }

    fn turns_of(&self, graph: &Graph, id: NodeId) -> Option<Turns> {
        let node = graph.node(id);
        let Op::Rope { theta } = node.op else {
            return None;
        };
        Some(Turns {
            position: self.position(graph, node.inputs[1]),
            rows: node.ty.shape[0] as u32,
            width: node.ty.shape[2] as u32,
            theta,
        })
    }

    /// The most that positions may be for rows to be within their states, by
    /// the index of the position.
    pub(crate) fn most(&self, graph: &Graph, run: &[NodeId]) -> Vec<(usize, u32)> {
        let most = run.iter().filter_map(|&id| {
            let node = graph.node(id);
            let (state, rows, position) = match node.op {
                Op::Write => (0, 1, 2),
                Op::Attention { .. } => (1, 0, 3),
                _ => return None,
            };
            let [all, new] = [state, rows].map(|i| graph.node(node.inputs[i]).ty.shape[0]);
            let position = self.position(graph, node.inputs[position]);
            Some((position, all.saturating_sub(new) as u32))
        });
        most.collect()
    }

    /// Writes what does not depend on positions.
    pub(crate) fn write(&self, kernels: &Kernels, out: &mut [u8]) {
        out[..self.size].fill(0);
        // Products of nothing, by scales of 0.
        let idle = &mut out[SCRATCH_BYTES as usize..][..IDLE_BYTES as usize];
        table(LANES, &[0.0; LANES as usize], idle);
        for (kernel, &place) in &self.constants {
            let values = kernels.places[kernel].1.iter().flat_map(|&c| [c; 16]);
            for (value, bytes) in values.zip(out[place..].as_chunks_mut::<4>().0) {
                *bytes = value.to_le_bytes();
            }
        }
    }

    /// Writes the positions.
    pub(crate) fn set(&self, positions: &[u32], out: &mut [u8]) {
        let words = out[POSITIONS as usize..].as_chunks_mut::<4>().0;
        for (word, position) in words.iter_mut().zip(positions) {
            *word = position.to_le_bytes();
        }
        for &(turns, place) in &self.turns {
            let table = cpu::rotations(
                positions[turns.position],
                turns.rows as usize,
                turns.theta,
                turns.width as usize,
            );
            for (value, bytes) in table.iter().zip(out[place..].as_chunks_mut::<4>().0) {
                *bytes = value.to_le_bytes();
            }
        }
    }
}

/// Places of what runs read and write in DDR.
pub(crate) struct Places<'a> {
    pub graph: &'a Graph,
    pub pool: u64,
    pub offsets: &'a [usize],
    pub matrices: &'a HashMap<(NodeId, bool), Matrix>,
    pub vectors: &'a HashMap<NodeId, u64>,
    /// By state, and whether of values.
    pub mirrors: &'a HashMap<(NodeId, bool), Mirror>,
    pub kernels: &'a Kernels,
    pub runtime: u64,
    /// Of the run.
    pub parameters: &'a Parameters,
    pub parameters_address: u64,
}

/// Rows of each tile: the first, and how many.
type Share = Vec<(u32, u32)>;

struct Held {
    item: Item,
    place: u32,
    bytes: u32,
    /// Whether DDR has it too.
    saved: bool,
}

/// Weights in the ring.
struct Loaded {
    weights: u64,
    mask: u32,
    place: u32,
    bytes: u32,
    /// The state they mirror, if any, and whether that changed since.
    state: Option<NodeId>,
    stale: bool,
    /// The link of the chain that is past their last use.
    used: usize,
}

struct Planner<'a> {
    places: &'a Places<'a>,
    tiles: u32,
    schedule: Schedule,
    /// Storage that others read after the run.
    escapes: &'a dyn Fn(NodeId) -> bool,
    /// The operation being planned, by index.
    at: usize,
    /// Of each operation, what it reads.
    reads: Vec<Vec<Source>>,
    held: Vec<Held>,
    ring: Vec<Loaded>,
    ring_head: u32,
    /// The link past the last use of all that the ring has lost. Chunks wait
    /// for it even where they only take what others left of a lost one.
    ring_free: usize,
    /// The last fetch was by the second engine.
    second: bool,
    /// The link past the last write to each state.
    written: HashMap<NodeId, usize>,
}

/// A schedule of `run`, whose `escapes` others read after it.
pub(crate) fn plan(
    places: &Places,
    tiles: u32,
    run: &[NodeId],
    escapes: &dyn Fn(NodeId) -> bool,
) -> Result<Schedule, String> {
    let fixed = DATA.start + SCRATCH_BYTES;
    let idle = Idle {
        dpu: dpu::product(&dpu::Product {
            m: 1,
            k: LANES,
            n: LANES,
            x: fixed + 256,
            weights: fixed + 256,
            palette: None,
            table: fixed,
            output: fixed + 256 + 512,
            channels: LANES,
            first: 0,
        }),
        shave: shave::Task {
            entry: places.kernels.idle,
            arguments: [0; 12],
        },
    };
    let mut planner = Planner {
        places,
        tiles,
        schedule: Schedule::new(tiles, places.runtime, idle),
        escapes,
        at: 0,
        reads: Vec::new(),
        held: Vec::new(),
        ring: Vec::new(),
        ring_head: DATA.end - RING,
        ring_free: 0,
        second: false,
        written: HashMap::new(),
    };
    planner.reads = (run.iter())
        .map(|&id| planner.demand(id).reads.iter().map(|r| r.source).collect())
        .collect();
    let all = (1 << tiles) - 1;
    let fixed = linear(places.parameters_address, cmx(all, DATA.start), FIXED);
    planner.transfers(vec![fixed]);
    for (at, &id) in run.iter().enumerate() {
        planner.at = at;
        planner.operation(id);
    }
    planner.schedule.finish()?;
    Ok(planner.schedule)
}

impl Planner<'_> {
    fn demand(&self, id: NodeId) -> Demand {
        let graph = self.places.graph;
        let mut demand = Demand::new(graph, id);
        if let Some(turns) = self.places.parameters.turns_of(graph, id) {
            let mut all = self.places.parameters.turns.iter();
            demand.reads.push(Item {
                source: Source::Turns(all.position(|&(t, _)| t == turns).unwrap()),
                rows: turns.rows,
                width: turns.width,
                split: true,
                half: false,
            });
        }
        if let Some(kernel) = kernel(graph, id) {
            let constants = self.places.kernels.places[&kernel].1.len() as u32;
            let item = Item::whole(Source::Constants(kernel), LANES * constants.max(1));
            demand.reads.push(item);
        }
        demand
    }

    /// Where a value is in DDR, and whether in `bf16`.
    fn home(&self, source: Source) -> (u64, bool) {
        let places = self.places;
        let parameter = |offset: usize| places.parameters_address + offset as u64;
        match source {
            Source::Value(id) => {
                let half = places.graph.node(id).ty.dtype == DType::BF16;
                (places.pool + places.offsets[id as usize] as u64, half)
            }
            Source::Vector(id) => (places.vectors[&id], false),
            Source::Constants(ref kernel) => {
                (parameter(places.parameters.constants[kernel]), false)
            }
            Source::Turns(index) => (parameter(places.parameters.turns[index].1), false),
        }
    }

    /// The mask of all tiles.
    fn all(&self) -> u32 {
        (1 << self.tiles) - 1
    }

    /// Rows split over the tiles.
    fn share(&self, rows: u32) -> Share {
        let each = rows.div_ceil(self.tiles);
        (0..self.tiles)
            .map(|tile| {
                let first = (tile * each).min(rows);
                (first, each.min(rows - first))
            })
            .collect()
    }

    /// Adds a step of transfers, over both engines.
    fn transfers(&mut self, transfers: Vec<Transfer>) {
        let steps = transfers.into_iter().enumerate();
        let steps: Vec<Step> = steps
            .map(|(i, transfer)| Step::Transfer(i % 2, transfer, None))
            .collect();
        if !steps.is_empty() {
            self.schedule.step(steps, &[]);
        }
    }

    /// Transfers of the rows of `item` between DDR and `place` of each tile.
    fn between(&self, item: &Item, place: u32, share: &Share, load: bool) -> Vec<Transfer> {
        let (home, home_half) = self.home(item.source);
        let home_row = item.width * if home_half { 2 } else { 4 };
        let row = item.width * if item.half { 2 } else { 4 };
        let shape = |width: u32, rows: u32, stride: u32| match width == stride {
            true => Shape::linear(width * rows),
            false => Shape::rows(width, rows, stride),
        };
        let one = |mask: u32, first: u32, rows: u32| {
            let ddr = (
                home + first as u64 * home_row as u64,
                shape(home_row, rows, home_row),
            );
            let tile = (cmx(mask, place), shape(row, rows, item.row_bytes()));
            let ((src, src_shape), (dst, dst_shape)) = if load { (ddr, tile) } else { (tile, ddr) };
            let to_bf16 = if load {
                item.half && !home_half
            } else {
                home_half && !item.half
            };
            Transfer {
                src,
                dst,
                src_shape,
                dst_shape,
                to_bf16,
            }
        };
        match item.split {
            true => (0..self.tiles)
                .zip(share)
                .filter(|&(_, &(_, count))| count > 0)
                .map(|(tile, &(first, count))| one(1 << tile, first, count))
                .collect(),
            false => vec![one(self.all(), 0, item.rows)],
        }
    }

    /// When an operation reads `source` next, past this one.
    fn next_use(&self, source: Source) -> Option<usize> {
        let mut later = self.reads[self.at + 1..].iter();
        later.position(|reads| reads.contains(&source))
    }

    /// Saves and forgets values held, by index.
    fn evict(&mut self, indices: &[usize]) {
        let mut stores = Vec::new();
        for &index in indices {
            let held = &self.held[index];
            let wanted = self.reads[self.at].contains(&held.item.source)
                || self.next_use(held.item.source).is_some();
            if !held.saved && wanted {
                let share = self.share(held.item.rows);
                stores.extend(self.between(&held.item, held.place, &share, false));
            }
        }
        self.transfers(stores);
        let mut index = 0;
        self.held.retain(|_| {
            index += 1;
            !indices.contains(&(index - 1))
        });
    }

    /// Places for each of `sizes`, making room by values that are not in
    /// `reads`, or none if that does not do.
    fn allocate(&mut self, sizes: &[u32], reads: &[Item]) -> Option<Vec<u32>> {
        let mut evicted = Vec::new();
        loop {
            let mut taken: Vec<(u32, u32)> = Vec::new();
            let gone: Vec<(u32, u32)> = evicted
                .iter()
                .map(|&i: &usize| (self.held[i].place, self.held[i].bytes))
                .collect();
            let kept: Vec<(u32, u32)> = self
                .held
                .iter()
                .map(|held| (held.place, held.bytes))
                .filter(|range| !gone.contains(range))
                .collect();
            for &bytes in sizes {
                let all: Vec<(u32, u32)> = kept.iter().chain(&taken).copied().collect();
                match first_gap(bytes, all) {
                    Some(place) => taken.push((place, bytes)),
                    None => break,
                }
            }
            if taken.len() == sizes.len() {
                self.evict(&evicted);
                return Some(taken.iter().map(|&(place, _)| place).collect());
            }
            let candidates = (0..self.held.len())
                .filter(|i| !evicted.contains(i) && !reads.contains(&self.held[*i].item));
            let far = |&i: &usize| {
                let next = self.next_use(self.held[i].item.source);
                next.unwrap_or(usize::MAX)
            };
            evicted.push(candidates.max_by_key(far)?);
        }
    }

    /// Plans an operation.
    fn operation(&mut self, id: NodeId) {
        let graph = self.places.graph;
        if let Op::Slice { axis: 0, start } = graph.node(id).op {
            self.slice_rows(id, start as u32);
        } else {
            self.compute(id);
        }
        // What nothing reads later goes.
        let dead = |held: &Held| self.next_use(held.item.source).is_none();
        let dead: Vec<bool> = self.held.iter().map(dead).collect();
        let mut dead = dead.into_iter();
        self.held.retain(|_| !dead.next().unwrap());
    }

    /// Holds the result of the operation, and saves it if others read it.
    fn hold(&mut self, id: NodeId, item: Item, place: u32) {
        let saved = (self.escapes)(self.places.graph.storage(id));
        if saved {
            let share = self.share(item.rows);
            let stores = self.between(&item, place, &share, false);
            self.transfers(stores);
        }
        self.held.push(Held {
            item,
            place,
            bytes: item.bytes(self.share(item.rows)[0].1),
            saved,
        });
    }

    fn compute(&mut self, id: NodeId) {
        let demand = self.demand(id);
        let mut items = demand.reads.iter().chain(&demand.write);
        let split = items.find(|item| item.split).unwrap();
        let share = self.share(split.rows);
        let most = share[0].1;
        let room = ARENA.end - ARENA.start;
        let needs = |rows: u32| {
            let least = if matches!(self.places.graph.node(id).op, Op::Attention { .. }) {
                1
            } else {
                rows
            };
            demand.bytes(rows) + demand.temporary(least).iter().sum::<u32>()
        };
        let block = (1..=most).rev().find(|&rows| needs(rows) <= room);
        let block = block.expect("A row does not fit");
        // Temporaries of attention take what is left.
        let inner = (1..=block)
            .rev()
            .find(|&rows| demand.bytes(block) + demand.temporary(rows).iter().sum::<u32>() <= room)
            .unwrap();
        let temporary = demand.temporary(inner);
        if block < most {
            return self.in_blocks(id, &demand, &share, block, inner);
        }
        // Values that are only in CMX as another number of rows.
        let stale: Vec<usize> = (0..self.held.len())
            .filter(|&i| {
                let held = &self.held[i];
                let wanted =
                    |read: &&Item| read.source == held.item.source && read.rows != held.item.rows;
                !held.saved && demand.reads.iter().any(|read| wanted(&read))
            })
            .collect();
        if !stale.is_empty() {
            self.evict(&stale);
        }
        let place = |this: &Self, item: &Item| {
            let held = this.held.iter().find(|held| held.item == *item);
            held.map(|held| held.place)
        };
        let full = |item: &Item| Item {
            half: false,
            split: item.split || item.half,
            ..*item
        };
        let mut places = None;
        for _ in 0..2 {
            let missing: Vec<Item> = (demand.reads.iter())
                .filter(|item| place(self, item).is_none())
                .copied()
                .collect();
            let sizes: Vec<u32> = (missing.iter().chain(&demand.write))
                .map(|item| item.bytes(most))
                .chain(temporary.iter().copied())
                .collect();
            // The `f32` values that `bf16` ones come from stay if they can.
            let kept: Vec<Item> = (demand.reads.iter())
                .flat_map(|item| [*item, full(item)])
                .collect();
            let found = match self.allocate(&sizes, &kept) {
                Some(found) => Some(found),
                None => self.allocate(&sizes, &demand.reads),
            };
            if let Some(found) = found {
                places = Some((missing, found));
                break;
            }
            // Too scattered: all over again.
            let all: Vec<usize> = (0..self.held.len()).collect();
            self.evict(&all);
        }
        let (missing, found) = places.expect("An operation does not fit");
        let mut loads = Vec::new();
        for (item, &to) in missing.iter().zip(&found) {
            match place(self, &full(item)) {
                Some(from) if item.half => {
                    for (tile, &(_, count)) in (0..self.tiles).zip(&share) {
                        if count > 0 {
                            let mask = if item.split { 1 << tile } else { self.all() };
                            loads.push(Transfer {
                                src: cmx(1 << tile, from),
                                dst: cmx(mask, to),
                                src_shape: Shape::linear(count * 2 * item.row_bytes()),
                                dst_shape: Shape::linear(count * item.row_bytes()),
                                to_bf16: true,
                            });
                        }
                    }
                }
                _ => loads.extend(self.between(item, to, &share, true)),
            }
        }
        self.transfers(loads);
        for (item, &place) in missing.iter().zip(&found) {
            self.held.push(Held {
                item: *item,
                place,
                bytes: item.bytes(most),
                saved: true,
            });
        }
        let reads: Vec<u32> = (demand.reads.iter())
            .map(|item| place(self, item).unwrap())
            .collect();
        let found = &found[missing.len()..];
        let (write, temporary) = found.split_at(demand.write.iter().len());
        self.emit(id, &reads, write.first().copied(), temporary, inner, &share);
        if let Some(item) = demand.write {
            self.finish_result(id, item, write[0], &share);
        }
    }

    /// Results of products come in `f32`: to `bf16` if the graph says so.
    fn finish_result(&mut self, id: NodeId, item: Item, place: u32, share: &Share) {
        let (_, home_half) = self.home(item.source);
        if !home_half {
            return self.hold(id, item, place);
        }
        // To DDR, whence products read it.
        let stores = self.between(&item, place, share, false);
        self.transfers(stores);
    }

    /// Plans an operation through DDR, `block` rows of each tile at a time.
    fn in_blocks(&mut self, id: NodeId, demand: &Demand, share: &Share, block: u32, inner: u32) {
        let all: Vec<usize> = (0..self.held.len()).collect();
        self.evict(&all);
        let mut place = ARENA.start;
        let mut take = |bytes: u32| {
            place += bytes;
            place - bytes
        };
        let reads: Vec<u32> = (demand.reads.iter())
            .map(|item| take(item.bytes(block)))
            .collect();
        let write = demand.write.map(|item| take(item.bytes(block)));
        let temporary: Vec<u32> = demand.temporary(inner).into_iter().map(take).collect();
        for done in (0..share[0].1).step_by(block as usize) {
            let part = rows_past(share, done, block);
            let loads = demand.reads.iter().zip(&reads);
            let loads = loads
                .filter(|(item, _)| item.split || done == 0)
                .flat_map(|(item, &place)| self.between(item, place, &part, true))
                .collect();
            self.transfers(loads);
            self.emit(id, &reads, write, &temporary, inner, &part);
            if let (Some(ref item), Some(place)) = (demand.write, write) {
                let stores = self.between(item, place, &part, false);
                self.transfers(stores);
            }
        }
    }

    /// Rows of a value from `start`, which other tiles may hold.
    fn slice_rows(&mut self, id: NodeId, start: u32) {
        let demand = self.demand(id);
        let (from, to) = (demand.reads[0], demand.write.unwrap());
        let share = self.share(to.rows);
        let most = share[0].1;
        let sizes = [to.bytes(most)];
        if sizes[0] > ARENA.end - ARENA.start {
            // From DDR to DDR, some rows at a time.
            let all: Vec<usize> = (0..self.held.len()).collect();
            self.evict(&all);
            let fits = |&rows: &u32| to.bytes(rows) <= ARENA.end - ARENA.start;
            let block = (1..=most).rev().find(fits).expect("A row does not fit");
            for done in (0..most).step_by(block as usize) {
                let part = rows_past(&share, done, block);
                let shifted = part.iter().map(|&(first, count)| (start + first, count));
                let loads = self.between(&from, ARENA.start, &shifted.collect(), true);
                self.transfers(loads);
                let stores = self.between(&to, ARENA.start, &part, false);
                self.transfers(stores);
            }
            return;
        }
        let place = match self.allocate(&sizes, &[from]) {
            Some(places) => places[0],
            None => {
                let all: Vec<usize> = (0..self.held.len()).collect();
                self.evict(&all);
                self.allocate(&sizes, &[]).expect("A slice does not fit")[0]
            }
        };
        // Values in DDR alone are whole there.
        if let Some(index) = (self.held.iter())
            .position(|held| held.item.source == from.source && !held.saved && held.item != from)
        {
            self.evict(&[index]);
        }
        let held = self.held.iter().find(|held| held.item == from);
        let loads = match held {
            Some(held) => {
                let (row, sources) = (from.row_bytes(), self.share(from.rows));
                let mut moves = Vec::new();
                for (tile, &(first, count)) in (0..self.tiles).zip(&share) {
                    for (other, &(begin, size)) in (0..self.tiles).zip(&sources) {
                        let low = (start + first).max(begin);
                        let high = (start + first + count).min(begin + size);
                        if low < high {
                            moves.push(linear(
                                cmx(1 << other, held.place + (low - begin) * row),
                                cmx(1 << tile, place + (low - start - first) * row),
                                (high - low) * row,
                            ));
                        }
                    }
                }
                moves
            }
            None => {
                let shifted = share.iter().map(|&(first, count)| (start + first, count));
                self.between(&from, place, &shifted.collect(), true)
            }
        };
        self.transfers(loads);
        self.hold(id, to, place);
    }

    /// Adds a step of the SHAVE cores: a kernel with the arguments of each
    /// tile past the constants and the scratch memory.
    fn shave(&mut self, kernel: Kernel, constants: u32, tasks: Vec<(u32, Vec<u32>)>) {
        let entry = self.places.kernels.places[&kernel].0;
        let steps = tasks.into_iter().map(|(tile, rest)| {
            let mut arguments = [0; 12];
            arguments[0] = shave::CMX + constants;
            arguments[1] = shave::CMX + DATA.start;
            arguments[2..][..rest.len()].copy_from_slice(&rest);
            Step::Shave(tile, shave::Task { entry, arguments })
        });
        let steps = steps.collect();
        self.schedule.step(steps, &[]);
    }

    /// Plans the work of an operation on rows of each tile in CMX.
    fn emit(
        &mut self,
        id: NodeId,
        reads: &[u32],
        write: Option<u32>,
        temporary: &[u32],
        inner: u32,
        share: &Share,
    ) {
        let graph = self.places.graph;
        let node = graph.node(id);
        let (_, row) = rows(graph, id);
        let at = |place: u32| shave::CMX + place;
        let out = write.unwrap_or_default();
        let active: Vec<(u32, u32, u32)> = (0..self.tiles)
            .zip(share)
            .filter(|&(_, &(_, count))| count > 0)
            .map(|(tile, &(first, count))| (tile, first, count))
            .collect();
        let each = |arguments: &dyn Fn(u32, u32) -> Vec<u32>| -> Vec<(u32, Vec<u32>)> {
            (active.iter())
                .map(|&(tile, first, count)| (tile, arguments(first, count)))
                .collect()
        };
        let constants = reads[reads.len() - 1];
        let width = node.ty.shape.last().copied().unwrap_or(1) as u32;
        match node.op {
            Op::MatMul { transpose_b } => {
                let matrix = self.places.matrices[&(node.inputs[1], transpose_b)];
                let x = Item::value(graph, node.inputs[0], true);
                if x.rows * x.width == matrix.k {
                    return self.product_of_row(matrix, reads[0], out, temporary, constants);
                }
                let m: Vec<u32> = (share.iter())
                    .map(|&(_, count)| count * x.width / matrix.k)
                    .collect();
                let mask = active.iter().fold(0, |mask, &(tile, ..)| mask | 1 << tile);
                let rounds = (0..matrix.chunks()).map(|index| vec![(matrix, index, mask)]);
                self.product(rounds.collect(), reads[0], out, &m, temporary, constants);
            }
            Op::Add | Op::Mul => {
                let vectors = row.div_ceil(LANES);
                let repeated = broadcast(graph, id);
                let tasks = each(&|_, count| {
                    let (vectors, rows) = match repeated {
                        true => (vectors, count),
                        false => (vectors * count, 1),
                    };
                    vec![at(reads[0]), at(reads[1]), at(out), vectors, rows, 0]
                });
                self.shave(kernel(graph, id).unwrap(), constants, tasks);
            }
            Op::Unary(_) | Op::Affine { .. } => {
                let vectors = row.div_ceil(LANES);
                let tasks = each(&|_, count| vec![at(reads[0]), at(out), vectors * count]);
                self.shave(kernel(graph, id).unwrap(), constants, tasks);
            }
            Op::RmsNorm { .. } => {
                let tasks = each(&|_, count| {
                    vec![at(reads[0]), at(reads[1]), at(out), count * row / width]
                });
                self.shave(kernel(graph, id).unwrap(), constants, tasks);
            }
            Op::Rope { .. } => {
                let heads = row / width;
                let tasks =
                    each(&|_, count| vec![at(reads[0]), at(reads[1]), at(out), count, heads]);
                self.shave(kernel(graph, id).unwrap(), constants, tasks);
            }
            Op::Slice { axis, start } => {
                let shape = &graph.node(node.inputs[0]).ty.shape;
                let inner: usize = shape[axis + 1..].iter().product();
                let outer: usize = shape[1..axis].iter().product();
                let bytes = |count: usize| 4 * (count * inner) as u32;
                let from = Item::value(graph, node.inputs[0], false).row_bytes();
                let to = Item::value(graph, id, false).row_bytes();
                let (taken, whole) = (bytes(node.ty.shape[axis]), bytes(shape[axis]));
                let moves = active.iter().map(|&(tile, _, count)| Transfer {
                    src: cmx(1 << tile, reads[0] + bytes(start)),
                    dst: cmx(1 << tile, out),
                    src_shape: Shape {
                        width: taken,
                        dims: [(outer as u32, whole), (count, from)],
                    },
                    dst_shape: Shape {
                        width: taken,
                        dims: [(outer as u32, taken), (count, to)],
                    },
                    to_bf16: false,
                });
                let moves = moves.collect();
                self.transfers(moves);
            }
            Op::Write => self.write(id, reads[0], temporary[0], &active),
            Op::Attention { .. } => {
                self.attention(id, reads[0], constants, out, temporary, inner, &active);
            }
            _ => unreachable!("No plan of {:?}", node.op),
        }
    }

    /// Brings chunks of weights, each to the tiles of a mask that no other
    /// has, and gives their places and the barriers posted once they are
    /// there, unless all were.
    fn weights(&mut self, chunks: &[(Matrix, Chunk, u32)]) -> (Vec<u32>, Vec<Barrier>) {
        // Products by planes take a step each.
        let steps = chunks[0].0.planes.max(1) as usize;
        let used = self.schedule.position() + steps;
        let found = chunks.iter().map(|&(_, ref chunk, mask)| {
            (self.ring.iter())
                .position(|l| !l.stale && l.weights == chunk.weights && l.mask == mask)
        });
        if let Some(found) = found.collect::<Option<Vec<usize>>>() {
            let places = found.into_iter().map(|index| {
                self.ring[index].used = used;
                self.ring[index].place
            });
            return (places.collect(), Vec::new());
        }
        let bytes = |matrix: &Matrix, chunk: &Chunk| chunk.n * (dpu::TABLE_ROW + matrix.row());
        let most = chunks.iter().map(|(matrix, chunk, _)| bytes(matrix, chunk));
        let most = most.max().unwrap();
        if self.ring_head + most > DATA.end {
            self.ring_head = DATA.end - RING;
        }
        let place = self.ring_head;
        self.ring_head += most.next_multiple_of(64);
        let masks = chunks.iter().fold(0, |masks, &(_, _, mask)| masks | mask);
        let mut free = self.ring_free;
        self.ring.retain(|l| {
            let apart =
                l.place + l.bytes <= place || place + most <= l.place || l.mask & masks == 0;
            if !apart {
                free = free.max(l.used);
            }
            apart
        });
        self.ring_free = free;
        let mut after = free;
        let mut transfers = [Vec::new(), Vec::new()];
        for &(ref matrix, ref chunk, mask) in chunks {
            let bytes = bytes(matrix, chunk);
            if let Some(state) = matrix.state {
                after = after.max(self.written.get(&state).copied().unwrap_or(0));
            }
            self.ring.push(Loaded {
                weights: chunk.weights,
                mask,
                place,
                bytes,
                state: matrix.state,
                stale: false,
                used,
            });
            let to = cmx(mask, place);
            let table_bytes = chunk.n * dpu::TABLE_ROW;
            self.second = !self.second;
            let transfers = &mut transfers[usize::from(self.second)];
            if chunk.weights == chunk.table + table_bytes as u64 {
                transfers.push(linear(chunk.table, to, bytes));
            } else {
                let weights = to + table_bytes as u64;
                transfers.push(linear(chunk.table, to, table_bytes));
                transfers.push(linear(chunk.weights, weights, bytes - table_bytes));
            }
        }
        let fetches = (0..).zip(&transfers).filter(|(_, t)| !t.is_empty());
        let loaded = fetches.map(|(engine, t)| self.schedule.fetch(engine, t, after));
        let loaded = loaded.collect();
        (vec![place; chunks.len()], loaded)
    }

    /// The product of a row that all tiles have, for the first to have. Each
    /// tile takes as many chunks.
    fn product_of_row(
        &mut self,
        matrix: Matrix,
        x: u32,
        out: u32,
        temporary: &[u32],
        constants: u32,
    ) {
        let chunks = matrix.chunks();
        let each = chunks.div_ceil(self.tiles);
        let rounds = (0..each).map(|round| {
            let indices = (0..self.tiles).map(|tile| (tile, tile * each + round));
            let indices = indices.filter(|&(_, index)| index < chunks);
            indices
                .map(|(tile, index)| (matrix, index, 1 << tile))
                .collect()
        });
        let rounds = rounds.collect();
        let m = vec![1; self.tiles as usize];
        self.product(rounds, x, out, &m, temporary, constants);
        let width = each * matrix.channels;
        let gathers = (1..self.tiles).filter(|tile| tile * width < matrix.n);
        let gathers = gathers.map(|tile| {
            let place = out + 4 * tile * width;
            let bytes = 4 * width.min(matrix.n - tile * width);
            linear(cmx(1 << tile, place), cmx(1, place), bytes)
        });
        let gathers = gathers.collect();
        self.transfers(gathers);
    }

    /// Products of `m` rows of each tile, all of one shape, in rounds of a
    /// chunk for each tile: of which matrix, its index, and the mask of the
    /// tiles that take it. Of halves, `temporary` has room for the results by
    /// the low ones of a chunk. Then, if the DPU cannot write the results of
    /// several rows in their place, it has room for those of a chunk.
    fn product(
        &mut self,
        rounds: Vec<Vec<(Matrix, u32, u32)>>,
        x: u32,
        out: u32,
        m: &[u32],
        temporary: &[u32],
        constants: u32,
    ) {
        for round in rounds {
            let chunks = round.into_iter();
            let chunks = chunks.map(|(matrix, index, mask)| (matrix, matrix.chunk(index), mask));
            let chunks: Vec<(Matrix, Chunk, u32)> = chunks.collect();
            let (places, mut loaded) = self.weights(&chunks);
            // A step for each plane of the weights.
            let planes = chunks[0].0.planes;
            let mut steps: Vec<Vec<Step>> = (0..planes.max(1)).map(|_| Vec::new()).collect();
            let (mut sums, mut moves) = (Vec::new(), Vec::new());
            for (&(ref matrix, ref chunk, mask), place) in chunks.iter().zip(places) {
                let band = temporary.get(steps.len() - 1);
                let tiles = (0..self.tiles).filter(|tile| mask >> tile & 1 == 1);
                for (tile, m) in tiles.map(|tile| (tile, m[tile as usize])) {
                    if m == 0 {
                        continue;
                    }
                    // Rows of their own, or parts of wider ones.
                    let (output, first, channels) = match band {
                        _ if m == 1 => (out + 4 * chunk.first, 0, chunk.n),
                        Some(&band) => (band, 0, chunk.n),
                        None => (out, chunk.first, matrix.n),
                    };
                    let outputs = [output].into_iter().chain(temporary.first().copied());
                    let mut weights = place + chunk.n * dpu::TABLE_ROW;
                    for ((steps, plane), output) in steps.iter_mut().zip(0..).zip(outputs) {
                        let product = dpu::Product {
                            m,
                            k: matrix.k,
                            n: chunk.n,
                            x,
                            weights,
                            palette: (plane < planes).then(|| matrix.palette(plane)),
                            table: place,
                            output,
                            channels,
                            first,
                        };
                        steps.push(Step::Dpu(tile, Box::new(dpu::product(&product))));
                        weights += chunk.n * matrix.k / 2;
                    }
                    if planes == 2 {
                        let [high, low] = [output, temporary[0]].map(|place| shave::CMX + place);
                        let vectors = m * chunk.n / LANES;
                        sums.push((tile, vec![high, low, high, vectors, 1, 0]));
                    }
                    if m > 1 && band.is_some() {
                        moves.push(Transfer {
                            src: cmx(1 << tile, output),
                            dst: cmx(1 << tile, out + 4 * chunk.first),
                            src_shape: Shape::linear(4 * chunk.n * m),
                            dst_shape: Shape::rows(4 * chunk.n, m, 4 * matrix.n),
                            to_bf16: false,
                        });
                    }
                }
            }
            for steps in steps {
                self.schedule.step(steps, &std::mem::take(&mut loaded));
            }
            if !sums.is_empty() {
                self.shave(Kernel::Binary(Binary::Add), constants, sums);
            }
            self.transfers(moves);
        }
    }

    /// Writes rows to a state, and to its mirrors.
    fn write(&mut self, id: NodeId, value: u32, temporary: u32, active: &[(u32, u32, u32)]) {
        let graph = self.places.graph;
        let node = graph.node(id);
        let state = graph.storage(id);
        let item = Item::value(graph, node.inputs[1], false);
        let position = self.places.parameters.position(graph, node.inputs[2]);
        let (home, _) = self.home(Source::Value(state));
        let mirrors = [false, true].map(|values| self.places.mirrors.get(&(state, values)));
        let mut turned = Vec::new();
        let mut stores = Vec::new();
        for &(tile, first, count) in active {
            let bytes = 4 * item.width;
            let src = cmx(1 << tile, value);
            let padded = bytes < item.row_bytes();
            stores.push((
                Transfer {
                    src,
                    dst: home + first as u64 * bytes as u64,
                    src_shape: match padded {
                        true => Shape::rows(bytes, count, item.row_bytes()),
                        false => Shape::linear(bytes * count),
                    },
                    dst_shape: match padded {
                        true => Shape::rows(bytes, count, bytes),
                        false => Shape::linear(bytes * count),
                    },
                    to_bf16: false,
                },
                bytes,
            ));
            for mirror in mirrors.into_iter().flatten() {
                let start = mirror.address + mirror.table_bytes();
                if !mirror.values {
                    let width = mirror.width;
                    let dims = |row: u32, head: u32| [(count, row), (mirror.heads, head)];
                    stores.push((
                        Transfer {
                            src,
                            dst: start + (first * 2 * width) as u64,
                            src_shape: Shape {
                                width: 4 * width,
                                dims: dims(bytes, 4 * width),
                            },
                            dst_shape: Shape {
                                width: 2 * width,
                                dims: dims(2 * width, mirror.head_bytes() as u32),
                            },
                            to_bf16: true,
                        },
                        2 * width,
                    ));
                    continue;
                }
                // Each value of a row to a row of its own: at once for one,
                // through CMX for more.
                let stride = 2 * mirror.length;
                let dst = start + 2 * first as u64;
                let elements = |width: u32, row: u32, value: u32| Shape {
                    width,
                    dims: [(count, row), (item.width, value)],
                };
                if count == 1 {
                    let transfer = Transfer {
                        src,
                        dst,
                        src_shape: Shape::rows(4, item.width, 4),
                        dst_shape: Shape::rows(2, item.width, stride),
                        to_bf16: true,
                    };
                    stores.push((transfer, 2));
                    continue;
                }
                turned.push(Transfer {
                    src,
                    dst: cmx(1 << tile, temporary),
                    src_shape: elements(4, bytes, 4),
                    dst_shape: elements(2, 2, 2 * count),
                    to_bf16: true,
                });
                let transfer = Transfer {
                    src: cmx(1 << tile, temporary),
                    dst,
                    src_shape: Shape::linear(2 * count * item.width),
                    dst_shape: Shape::rows(2 * count, item.width, stride),
                    to_bf16: false,
                };
                stores.push((transfer, 2));
            }
        }
        self.transfers(turned);
        let steps = stores.into_iter().enumerate();
        let steps = steps.map(|(i, (transfer, stride))| {
            Step::Transfer(i % 2, transfer, Some(Moving { position, stride }))
        });
        let steps = steps.collect();
        self.schedule.step(steps, &[]);
        self.written.insert(state, self.schedule.position());
        for loaded in self.ring.iter_mut().filter(|l| l.state == Some(state)) {
            loaded.stale = true;
        }
        self.held
            .retain(|held| held.item.source != Source::Value(state));
    }

    #[expect(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        id: NodeId,
        q: u32,
        constants: u32,
        out: u32,
        temporary: &[u32],
        block: u32,
        active: &[(u32, u32, u32)],
    ) {
        let graph = self.places.graph;
        let node = graph.node(id);
        let &[_, heads, width] = &node.ty.shape[..] else {
            unreachable!()
        };
        let states = [1, 2].map(|i| graph.storage(node.inputs[i]));
        let [keys, values] = [0, 1].map(|i| self.places.mirrors[&(states[i], i == 1)]);
        let (width, length) = (width as u32, keys.length);
        // Queries of each head of keys, which take turns on the tiles that
        // have no rows as well.
        let grouped = heads as u32 / keys.heads;
        let row = 4 * heads as u32 * width;
        let &[queries, scores, shares, results] = temporary else {
            unreachable!()
        };
        let chunk = [&keys, &values]
            .map(|mirror| {
                let (n, k) = mirror.shape();
                Matrix::channels(k, 0).min(n) * (2 * k + dpu::TABLE_ROW)
            })
            .into_iter()
            .max()
            .unwrap();
        let spread = active.len() as u32;
        let together = (self.tiles / spread).min(RING / chunk - 1).max(1);
        let position = self.places.parameters.position(graph, node.inputs[3]);
        let position = shave::CMX + DATA.start + POSITIONS + 4 * position as u32;
        let most = active.iter().map(|&(_, _, count)| count).max().unwrap();
        for start in (0..keys.heads).step_by(together as usize) {
            let taken = together.min(keys.heads - start);
            for done in (0..most).step_by(block as usize) {
                // Who does what: the tile of the rows, the one that takes
                // them, the head of keys, the rows past those done.
                let mut work = Vec::new();
                for (index, &(tile, first, count)) in (0..).zip(active) {
                    if count > done {
                        work.extend((0..taken).map(|i| {
                            let at = index + i * spread;
                            (tile, at, start + i, first + done, block.min(count - done))
                        }));
                    }
                }
                let places = |head: u32| done * row + head * grouped * 4 * width;
                let group = 4 * grouped * width;
                let gathers = work.iter().map(|&(tile, at, head, _, count)| Transfer {
                    src: cmx(1 << tile, q + places(head)),
                    dst: cmx(1 << at, queries),
                    src_shape: Shape::rows(group, count, row),
                    dst_shape: Shape::linear(group / 2 * count),
                    to_bf16: true,
                });
                let gathers = gathers.collect();
                self.transfers(gathers);

                let mut m = vec![0; self.tiles as usize];
                let mut masks = vec![0; taken as usize];
                for &(_, at, head, _, count) in &work {
                    m[at as usize] = count * grouped;
                    masks[(head - start) as usize] |= 1 << at;
                }
                let heads = |mirror: &Mirror, state: NodeId| {
                    let matrices = (start..).zip(&masks);
                    let matrices = matrices.map(|(head, &mask)| (mirror.matrix(state, head), mask));
                    let matrices: Vec<(Matrix, u32)> = matrices.collect();
                    let round = |index: u32| {
                        (matrices.iter())
                            .map(|&(matrix, mask)| (matrix, index, mask))
                            .collect()
                    };
                    (0..matrices[0].0.chunks()).map(round).collect()
                };
                self.product(heads(&keys, states[0]), queries, scores, &m, &[], constants);
                let tasks = work.iter().map(|&(_, at, _, first, count)| {
                    let scores = shave::CMX + scores;
                    let rest = [scores, scores, 4 * length, count, grouped, position, first];
                    (at, rest.to_vec())
                });
                let tasks = tasks.collect();
                self.shave(kernel(graph, id).unwrap(), constants, tasks);
                let rounds = work.iter().map(|&(_, at, _, _, count)| Transfer {
                    src: cmx(1 << at, scores),
                    dst: cmx(1 << at, shares),
                    src_shape: Shape::linear(4 * count * grouped * length),
                    dst_shape: Shape::linear(2 * count * grouped * length),
                    to_bf16: true,
                });
                let rounds = rounds.collect();
                self.transfers(rounds);
                self.product(
                    heads(&values, states[1]),
                    shares,
                    results,
                    &m,
                    &[],
                    constants,
                );
                let scatters = work.iter().map(|&(tile, at, head, _, count)| Transfer {
                    src: cmx(1 << at, results),
                    dst: cmx(1 << tile, out + places(head)),
                    src_shape: Shape::linear(group * count),
                    dst_shape: Shape::rows(group, count, row),
                    to_bf16: false,
                });
                let scatters = scatters.collect();
                self.transfers(scatters);
            }
        }
    }
}

/// Of the rows of each tile, up to `block` of those past the first `done`.
fn rows_past(share: &Share, done: u32, block: u32) -> Share {
    let part = share.iter().map(|&(first, count)| {
        let done = done.min(count);
        (first + done, block.min(count - done))
    });
    part.collect()
}

/// The first gap of `bytes` between ranges of the arena.
fn first_gap(bytes: u32, mut taken: Vec<(u32, u32)>) -> Option<u32> {
    taken.sort_unstable();
    let mut place = ARENA.start;
    for (start, size) in taken {
        if place + bytes <= start {
            return Some(place);
        }
        place = place.max(start + size);
    }
    (place + bytes <= ARENA.end).then_some(place)
}
