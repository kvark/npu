//! From nodes of a graph to operations of the cores: which nodes run
//! together, and what each core does for them.
//!
//! Matrix products of one input become one operation, along with an RMS
//! norm of the input and, after them, a bias, a residual addition or
//! `silu(gate) * up`, and a ReLU: those nodes are absorbed. So are writes to states that only
//! attention on the NPU reads: values go straight to their rows. Lowering
//! those, and attention, takes the position of the run, so they are lowered
//! again for every run.
//!
//! Every core of an operation takes the same values, those in its
//! `broadcasts`, and streams the rest of its input.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    ARG_POOL, ARG_WEIGHTS, CORES, Range,
    core::{self, GemmShape, Routine, command, input_address, memory},
    transport::{MAX_RUNS, WRITTEN_RUNS},
};
use crate::{
    Bf16, DType, Fallback, TensorType,
    aie2::Arch,
    ir::{Graph, NodeId, Op, Unary},
};

/// Part of a core's input: bytes from an offset of a buffer argument.
#[derive(Debug)]
pub(super) struct Input {
    pub arg: u8,
    pub offset: usize,
    pub bytes: usize,
    /// For rows apart: bytes of a row, from one row to the next, and rows.
    /// Bytes past them come from the rows again.
    pub rows: Option<(usize, usize, usize)>,
    /// For inputs that stream in turn again and again, last: bytes from one
    /// run to the next, and runs.
    pub repeat: Option<(usize, usize)>,
    /// For rows in lines: rows of a line, and bytes from one line to the
    /// next. Rows go on past the last, line after line, until the bytes.
    pub lines: Option<(usize, usize)>,
}

impl Input {
    /// The bytes of the buffer that it takes.
    pub fn span(&self) -> Range {
        let (step, runs) = self.repeat.unwrap_or((0, 1));
        let bytes = match (self.rows, self.lines) {
            (Some((row, stride, _)), Some(lines)) => {
                lined(self.bytes / row - 1, stride, lines) + row
            }
            (Some((row, stride, rows)), None) => (rows - 1) * stride + row,
            (None, _) => self.bytes,
        };
        (self.offset, (runs - 1) * step + bytes)
    }

    /// Bytes streamed, over all runs.
    pub fn streamed(&self) -> usize {
        self.bytes * self.repeat.map_or(1, |(_, runs)| runs)
    }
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
    /// For rows whose units of 16 values are not after each other: words
    /// from one to the next, and words of a unit.
    pub apart: Option<(usize, usize)>,
    /// For a task of the core's partner: rows of the output that the core
    /// makes, the partner making the rest. GEMMs share them; the partner
    /// takes attention alone.
    pub partner: Option<usize>,
    /// Parts of the output: the byte offset of the first row of each in the
    /// pool, its words, and bytes from one row to the next.
    pub outputs: Vec<(usize, usize, usize)>,
    /// Rows of the output.
    pub rows: usize,
    /// For rows of the output in lines, see [`Input::lines`].
    pub lines: Option<(usize, usize)>,
}

impl Task {
    /// The bytes of the pool that a part of the output takes.
    pub fn span(&self, (offset, words, stride): (usize, usize, usize)) -> Range {
        let last = match self.lines {
            Some(lines) => lined(self.rows - 1, stride, lines),
            None => (self.rows - 1) * stride,
        };
        (offset, last + words * 4)
    }
}

/// Bytes from the first row to row `row`, of rows `stride` apart in lines.
pub(super) fn lined(row: usize, stride: usize, (rows, line): (usize, usize)) -> usize {
    row / rows * line + row % rows * stride
}

/// Tasks on distinct cores in order, done together.
#[derive(Debug)]
pub(super) struct Operation {
    pub tasks: Vec<Task>,
    /// Values of the pool that every core takes, in `memory::IN`.
    pub broadcasts: Vec<Range>,
}

impl Operation {
    /// About how long the NPU takes for it, of `macs` multiply-adds: the
    /// firmware's work, and the longest stream of a core, or its products.
    pub fn seconds(&self, macs: f64, cost: &Cost) -> f64 {
        let mut bytes = [0; CORES];
        for task in &self.tasks {
            bytes[task.core] += task.inputs.iter().map(Input::streamed).sum::<usize>();
        }
        let stream = *bytes.iter().max().unwrap_or(&0) as f64 / cost.channel;
        cost.operation + stream.max(macs / cost.macs)
    }
}

/// The NPU's cost model for placing nodes on it or on the CPU, calibrated to a
/// Ryzen 7 7840HS (`Aie2`, 1028 MHz H Clock) and scaled by architecture and
/// clock frequency.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cost {
    /// A segment's submission, and the wait for it.
    pub segment: f64,
    /// The firmware's work on an operation of all cores.
    pub operation: f64,
    /// Bytes a second that the channel of a core streams from the host.
    pub channel: f64,
    /// Multiply-adds a second of products and attention of many rows.
    pub macs: f64,
    /// Bytes a second that the host makes visible to the NPU, or the NPU's
    /// to the host.
    pub sync: f64,
}

impl Cost {
    const BASE_CLOCK_MHZ: f64 = 1028.0;

    /// Cost model for `arch` running at `clock_mhz` (or its architecture
    /// default when the device is not opened).
    pub fn for_device(arch: Arch, clock_mhz: Option<u32>) -> Self {
        let (default_clock, macs_scale) = match arch {
            Arch::Aie2 => (1028, 1.0),
            // AIE2P cores execute 2x bf16 MACs per cycle (8x8x4 vs 8x4x4).
            Arch::Aie2p => (1800, 2.0),
        };
        let clock = clock_mhz.filter(|&c| c > 0).unwrap_or(default_clock) as f64;
        let clock_scale = (clock / Self::BASE_CLOCK_MHZ).clamp(0.5, 2.5);
        Self {
            segment: 150e-6,
            operation: 15e-6,
            channel: 4.1e9 * clock_scale.min(2.0),
            macs: 3.5e11 * macs_scale * clock_scale,
            sync: 2e10,
        }
    }
}

/// Where a block of 16 rows of a matrix goes in the weights, transposed: its
/// index, its offset, and for `int8` weights that of its scales.
#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub block: usize,
    pub offset: usize,
    pub scales: usize,
    /// For GEMMs, the steps of the columns of the block. Their weights are
    /// `bf16`, even of `int8` rows, which it holds exactly.
    pub steps: Option<Steps>,
}

/// Steps of the columns of a block of a GEMM: a chunk each, `stride` bytes
/// from the one before, as are the copies of its scales. From step `first`,
/// `count` of them.
#[derive(Clone, Copy)]
pub(super) struct Steps {
    pub stride: usize,
    pub first: usize,
    pub count: usize,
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

/// An add of a vector of a product's columns, and the vector.
type Bias = (NodeId, NodeId);

/// Matrix products of one input.
struct Linear {
    products: Vec<NodeId>,
    /// An RMS norm that the input comes from.
    norm: Option<NodeId>,
    /// For a GEMM of one product and no norm, see [`Bias`].
    bias: Option<Bias>,
    end: End,
    /// A ReLU of the result, of a single one, which the last part of the
    /// columns takes.
    relu: Option<NodeId>,
    /// Tokens of a group at most.
    tokens: usize,
    /// Groups of tokens of an operation: one on all cores, or two on half
    /// of them each.
    split: usize,
    /// Operations by rows: the shares of the cores in each.
    passes: Vec<Vec<Share>>,
    /// Ropes of the first products, which their cores take: by product.
    ropes: Vec<(NodeId, NodeId)>,
    /// For a GEMM of windows of an image, see [`Windows`].
    windows: Option<Windows>,
    /// For a GEMM that writes its result as an image in `bf16` alone, which
    /// windows of it take: the image.
    image: Option<Image>,
    /// For GEMMs whose groups of tokens are whole lines of their output, of
    /// windows or of an image: images, their lines, and tokens of a line.
    lines: Option<[usize; 3]>,
    /// Of GEMMs, the first token and count of each group.
    groups: Vec<Range>,
}

/// Windows of an image that a GEMM takes as `x`, as [`Op::Im2col`] makes
/// them: from a copy of the image in `bf16` with zeros around it, a row of
/// the window at a time, as parts of the columns.
#[derive(Clone, Copy, Debug)]
struct Windows {
    im2col: NodeId,
    image: Image,
    kernel: [usize; 2],
    stride: [usize; 2],
}

/// A value `[N, H, W, C]`, channels last, as a copy in `bf16` with
/// `padding` pixels of zeros around each image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Image {
    value: NodeId,
    shape: [usize; 4],
    padding: [usize; 2],
}

impl Image {
    /// Bytes of a pixel of the copy.
    fn pixel(&self) -> usize {
        self.shape[3] * 2
    }

    /// Bytes of a line of the copy.
    fn line(&self) -> usize {
        (self.shape[2] + 2 * self.padding[1]) * self.pixel()
    }

    /// Bytes of an image of the copy.
    fn plane(&self) -> usize {
        (self.shape[1] + 2 * self.padding[0]) * self.line()
    }

    /// Bytes from the start of the copy to pixel `[y, x]` of image `n`, past
    /// the zeros above and left of it.
    fn at(&self, n: usize, [y, x]: [usize; 2]) -> usize {
        n * self.plane() + y * self.line() + x * self.pixel()
    }
}

/// Groups of tokens of `[images, lines, tokens]` of `most` tokens at most:
/// even groups of whole lines of each image, or even pieces of each line
/// past `most`. The first token and count of each.
fn line_groups([images, lines, width]: [usize; 3], most: usize) -> Vec<Range> {
    if width > most {
        let pieces = width.div_ceil(most);
        let line = move |l: usize| parts(width, pieces).map(move |(_, f, c)| (l * width + f, c));
        return (0..images * lines).flat_map(line).collect();
    }
    let groups = lines.div_ceil(most / width);
    let image = move |n: usize| {
        let parts = parts(lines, groups);
        parts.map(move |(_, first, count)| ((n * lines + first) * width, count * width))
    };
    (0..images).flat_map(image).collect()
}

/// Tokens that a core of a GEMM of `count` tokens takes, padded, and
/// whether its partner takes as many.
fn group_tokens(count: usize) -> (usize, usize) {
    match paired(count) {
        true => (half(count), 2),
        false => (count.next_multiple_of(core::GEMM_GROUP), 1),
    }
}

/// The input of a GEMM's steps of windows from `first_step`, `steps` of
/// them of `step` columns, for its tokens from `first`, `count` of them
/// and `streamed` in all: rows of the window from the copy of the image at
/// `at`. Tokens are lines of `[images, lines, tokens]`, or pieces of one.
#[allow(clippy::too_many_arguments)]
fn windows_input(
    windows: &Windows,
    image: &Image,
    [_, lines, width]: [usize; 3],
    at: usize,
    step: usize,
    (first, count, streamed): (usize, usize, usize),
    (first_step, steps): Range,
) -> Input {
    let row = windows.kernel[1] * image.shape[3] / step;
    let (y, x) = (first_step / row, first_step % row);
    let (n, i, j) = (
        first / (lines * width),
        first / width % lines,
        first % width,
    );
    let [py, px] = [0, 1].map(|a| image.padding[a] - windows.image.padding[a]);
    let pixel = [i * windows.stride[0] + y + py, j * windows.stride[1] + px];
    let x_row = step * 2;
    Input {
        rows: Some((x_row, windows.stride[1] * image.pixel(), count)),
        repeat: Some((x_row, steps)),
        // A piece of a line goes as rows of any count do.
        lines: (j + count > width).then_some((width, windows.stride[0] * image.line())),
        ..input(
            ARG_POOL,
            at + image.at(n, pixel) + x * x_row,
            streamed * x_row,
        )
    }
}

/// Most tokens of a group of a GEMM of `shape`: of a core and its partner,
/// or of a core alone if they take too few.
fn most_tokens(shape: GemmShape) -> usize {
    match shape.paired_tokens() < core::GEMM_GROUP {
        true => shape.tokens(),
        false => 2 * shape.paired_tokens().min(shape.tokens()),
    }
}

/// A core's units of a linear's operation, and their weights.
struct Share {
    core: usize,
    first: usize,
    units: usize,
    weights: Range,
    /// Whether its rows go by a rope, as whole heads.
    rope: bool,
    /// Of GEMMs, the steps of the columns it takes: the first and their
    /// count.
    steps: Range,
}

enum End {
    /// The products are the results.
    Plain,
    /// `residual + product`, of the only product.
    Residual { add: NodeId, residual: NodeId },
    /// `f(gate) * up`, for `f` SiLU or GELU: the multiplication, of the
    /// products `[gate, up]`, and the routine that takes it.
    Glu(NodeId, Routine),
}

/// Input of `bytes` from `offset` of buffer `arg`, read in whole chunks.
fn input(arg: u8, offset: usize, bytes: usize) -> Input {
    Input {
        arg,
        offset,
        bytes: core::chunks(bytes) * core::CHUNK_BYTES,
        rows: None,
        repeat: None,
        lines: None,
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
            apart: None,
            partner: None,
            lines: None,
            outputs: vec![(offset + start, words, 0)],
            rows: 1,
        }
    };
    Operation {
        tasks: shares(core::chunks(bytes)).map(task).collect(),
        broadcasts: Vec::new(),
    }
}

/// The kernels that `operations` take, see [`core::program`].
pub(super) fn kernels<'a>(operations: impl IntoIterator<Item = &'a Operation>) -> u32 {
    let mut kernels = 0;
    for task in operations.into_iter().flat_map(|o| &o.tasks) {
        let id = task.command[0];
        kernels |= 1 << id;
        let flags = || task.command[core::matrix::FLAGS as usize];
        if id == command::MATRIX && flags() & core::matrix::ROPE != 0 {
            kernels |= 1 << command::ROPE;
        }
        let q4 = match id {
            command::MATRIX => flags() & core::matrix::Q4 != 0,
            command::GEMM => task.command[9] == core::weight_kind(DType::Q4),
            _ => false,
        };
        kernels |= (q4 as u32) << core::Q4_KERNEL;
        let paired = id == command::FULL_ATTENTION && task.partner.is_some_and(|rows| rows > 0);
        kernels |= (paired as u32) << core::PAIRED_KERNEL;
    }
    kernels
}

/// The cores' counts of time, to `offset` in the pool, see
/// [`core::timing`].
pub(super) fn times(offset: usize) -> Operation {
    let words = core::timing::WORDS;
    let task = |core| Task {
        core,
        command: vec![command::TIMES],
        inputs: Vec::new(),
        local: memory::TIMES,
        apart: None,
        partner: None,
        lines: None,
        outputs: vec![(offset + core * words * 4, words, 0)],
        rows: 1,
    };
    Operation {
        tasks: (0..CORES).map(task).collect(),
        broadcasts: Vec::new(),
    }
}

/// Columns of a product as the NPU takes them: a multiple of two chunks.
/// Rows of `bf16` weights past their columns are zeros, as are those of the
/// copies of `x` in `bf16` that the host makes for them; other products
/// take no more columns than they have.
pub(super) fn padded(columns: usize) -> usize {
    columns.next_multiple_of(2 * core::CHUNK)
}

/// Whether products of `tokens` take a GEMM: past two tokens, or past one
/// for 4-bit rows.
fn gemm(tokens: usize, dtype: DType) -> bool {
    // 4-bit rows take one token alone otherwise.
    let least = if dtype == DType::Q4 { 1 } else { 2 };
    tokens > least
}

/// Steps of the columns of a GEMM in parts that descriptors repeat, each
/// adding to what the one before wrote: the first step and the count of
/// each.
fn column_parts(steps: usize) -> Vec<Range> {
    let parts = parts(steps, steps.div_ceil(MAX_RUNS));
    parts.map(|(_, first, count)| (first, count)).collect()
}

/// Steps of the columns of each part of a linear's GEMM: of windows, by
/// rows of the window.
fn steps_of(graph: &Graph, arch: Arch, linear: &Linear) -> Vec<Range> {
    let ty = &graph.node(graph.node(linear.products[0]).inputs[1]).ty;
    let step = GemmShape::new(arch, ty.dtype).step;
    let Some(windows) = linear.windows else {
        return column_parts(padded(ty.shape[1]) / step);
    };
    let row = windows.kernel[1] * windows.image.shape[3] / step;
    let rows = (0..windows.kernel[0]).map(|y| (y, column_parts(row)));
    let parts = rows.flat_map(|(y, parts)| parts.into_iter().map(move |(f, c)| (y * row + f, c)));
    parts.collect()
}

/// Tokens of each of a core and its partner in a GEMM of `tokens`.
fn half(tokens: usize) -> usize {
    tokens.div_ceil(2).next_multiple_of(core::GEMM_GROUP)
}

/// Whether a core and its partner take a GEMM of `tokens`: if the partner
/// gets some.
fn paired(tokens: usize) -> bool {
    tokens > half(tokens)
}

/// `count` items over the cores: the core, first index and count of each
/// share.
fn shares(count: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    parts(count, CORES)
}

/// `count` items in at most `parts` even parts: the index, first item and
/// count of each.
fn parts(count: usize, parts: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let parts = count.min(parts);
    (0..parts).scan(0, move |first, index| {
        let part = count / parts + (index < count % parts) as usize;
        *first += part;
        Some((index, *first - part, part))
    })
}

/// Bytes of a half of an output in a memory tile, at most.
const MAX_SLOT: usize = 192 << 10;

/// Words of an RMS norm's command: `1 / (2 length)` in two `bf16` parts,
/// a word each, whose sum is within about 2^-16 of it, then `eps / 2`.
fn norm_words(length: usize, eps: f32) -> [u32; 3] {
    let scale = 0.5 / length as f64;
    let high = Bf16::from_f32(scale as f32);
    let low = Bf16::from_f32((scale - high.to_f32() as f64) as f32);
    [high.0 as u32, low.0 as u32, (eps / 2.0).to_bits()]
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
fn takes_product(arch: Arch, graph: &Graph, id: NodeId) -> Result<(), String> {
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
    let w_dtype = w.ty.dtype;
    let quantized = matches!(w_dtype, DType::BF16 | DType::Q8 | DType::Q4);
    require(quantized, || format!("weights in {w_dtype:?}"))?;
    let q4 = w_dtype == DType::Q4;
    let &[rows, columns] = &w.ty.shape[..] else {
        return Err(format!("weights of shape {:?}", w.ty.shape));
    };
    let block = core::BLOCK;
    require(rows.is_multiple_of(block), || {
        format!("{rows} rows, not a multiple of {block}")
    })?;
    let chunk = if q4 { core::Q4_CHUNK } else { 2 * core::CHUNK };
    let tokens = x.ty.num_elements() / columns;
    let is_gemm = gemm(tokens, w_dtype);
    let x_dtype = x.ty.dtype;
    // GEMMs of `bf16` weights take a copy of `x` in `bf16` that pads its
    // rows, see `padded`.
    let pads = is_gemm && w_dtype == DType::BF16 && x_dtype == DType::F32;
    require(columns.is_multiple_of(chunk) || pads, || {
        format!("{columns} columns, not a multiple of {chunk}")
    })?;
    let columns = padded(columns);
    let shape = GemmShape::new(arch, w_dtype);
    let ok_dtype = match x_dtype {
        DType::F32 => true,
        DType::BF16 => is_gemm && !shape.slices && columns / shape.step <= MAX_RUNS,
        _ => false,
    };
    require(ok_dtype, || format!("an input in {x_dtype:?}"))?;
    // GEMMs take any, in parts.
    let most = core::MAX_COLUMNS.min(core::MAX_INPUT);
    require(columns <= most || is_gemm, || {
        format!("{columns} columns, over {most}")
    })?;
    // Tokens past one go a few at a time, and rows in passes.
    let most = (memory::SCALES - memory::Y) as usize / (4 * block) * block * CORES;
    require(tokens > 1 || rows <= most, || {
        format!("{rows} rows, over {most}")
    })
}

/// Whether the NPU takes an RMS norm before products, or why not.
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
    require(length <= most, || format!("rows of {length}, over {most}"))
}

/// Whether the NPU takes an RMS norm on its own, or why not.
fn takes_norm_alone(graph: &Graph, id: NodeId) -> Result<(), String> {
    takes_norm(graph, id)?;
    // Rows of a core each, as many as an input buffer holds.
    let length = graph.node(graph.node(id).inputs[1]).ty.num_elements();
    let rows = graph.node(id).ty.num_elements() / length;
    let each = CORES.min(core::MAX_INPUT / length);
    operations(rows.div_ceil(each), || format!("{rows} rows"))
}

/// Whether the NPU takes a layer norm, or why not: of `w` and `b` that
/// stream in whole chunks each, reading past them.
fn takes_layer_norm(arch: Arch, graph: &Graph, id: NodeId) -> Result<(), String> {
    let node = graph.node(id);
    let Op::LayerNorm { .. } = node.op else {
        return Err("not a layer norm".into());
    };
    require(arch == Arch::Aie2, || "layer norms on AIE2 alone".into())?;
    for &input in &node.inputs {
        let dtype = graph.node(input).ty.dtype;
        require(dtype == DType::F32, || format!("an input in {dtype:?}"))?;
    }
    let length = graph.node(node.inputs[1]).ty.num_elements();
    require(length.is_multiple_of(16), || {
        format!("rows of {length}, not a multiple of 16")
    })?;
    let fits = 2 * core::chunks(length * 4) * core::CHUNK_BYTES
        <= (memory::TILES - memory::X) as usize
        && length * 2 <= (memory::W[0] - memory::TILES) as usize
        && length * 4 <= (memory::SCORES - memory::Y) as usize;
    require(fits, || format!("rows of {length}, too long"))?;
    let rows = node.ty.num_elements() / length;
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

/// Vectors of 16 scores of a head over `length` rows: an even number, which
/// the cores take two at a time.
fn attention_vectors(length: usize) -> usize {
    length.next_multiple_of(32) / 16
}

/// Whether the NPU takes attention over all rows, given the types of `q`,
/// `k` and `v`, or why not. Rows past those of `k` and `v` of their last
/// block are read, and taken as none.
fn takes_full_attention(arch: Arch, types: [&TensorType; 3]) -> Result<(), String> {
    require(arch == Arch::Aie2, || {
        "attention over all rows on AIE2 alone".into()
    })?;
    for ty in types {
        let dtype = ty.dtype;
        require(dtype == DType::F32, || format!("an input in {dtype:?}"))?;
    }
    let (q, k) = (&types[0].shape[..], &types[1].shape[..]);
    let (&[tokens, hq, d], &[rows, hkv, _]) = (q, k) else {
        return Err(format!("queries of shape {q:?} over rows of {k:?}"));
    };
    require(d == 64, || format!("heads of {d}, not 64"))?;
    require(hq.is_multiple_of(hkv), || format!("{hq} heads over {hkv}"))?;
    require(tokens.is_multiple_of(4) && rows.is_multiple_of(4), || {
        format!("{tokens} queries over {rows} rows, not multiples of 4")
    })?;
    let most = MAX_RUNS * core::KEY_BLOCK;
    require(rows <= most, || format!("{rows} rows, over {most}"))
}

/// Whether the NPU takes attention, of one token, given the rows of `k` and
/// `v`: the shapes of `q` and of the states. Or why not.
fn takes_attention(q: &[usize], state: &[usize]) -> Result<(), String> {
    let (&[tokens, hq, d], &[s, hkv, _]) = (q, state) else {
        return Err(format!("queries of shape {q:?} over states of {state:?}"));
    };
    require(tokens == 1, || format!("{tokens} queries at a time"))?;
    require(hq.is_multiple_of(hkv) && hq / hkv <= 4, || {
        format!("{hq} heads over {hkv} of keys, not up to 4 each")
    })?;
    require(d == 64, || format!("heads of {d}, not 64"))?;
    let group = hq / hkv;
    let fits = hq * d <= core::MAX_INPUT;
    require(fits, || format!("{hq} heads of {d}, too many"))?;
    let rows = core::CHUNK_BYTES / (d * 4);
    require(s.is_multiple_of(rows), || {
        format!("{s} rows of keys, not a multiple of {rows}")
    })?;
    let (scores, most) = (group * attention_vectors(s) * 16, core::MAX_SCORES);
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

fn takes_gelu(arch: Arch, graph: &Graph, id: NodeId) -> Result<(), String> {
    require(arch == Arch::Aie2p, || "GELU on AIE2P alone".into())?;
    takes_map(graph, id)
}

/// Groups matrix products by their input and the type of their weights,
/// with what goes around them, by their first product. Norms that GEMMs of
/// `arch` cannot take go to `refusals`.
fn linears(
    graph: &Graph,
    users: &[Vec<NodeId>],
    arch: Arch,
    host: &HashSet<NodeId>,
    refusals: &mut HashMap<NodeId, String>,
) -> BTreeMap<NodeId, Linear> {
    let refused: HashSet<NodeId> = refusals.keys().copied().collect();
    let outputs: HashSet<NodeId> = graph.outputs().iter().copied().collect();
    let only_user = |id: NodeId| match users[id as usize][..] {
        [user] if !outputs.contains(&id) && !host.contains(&user) => Some(user),
        _ => None,
    };
    let mut groups = BTreeMap::<(NodeId, u8), Vec<NodeId>>::new();
    for id in 0..graph.nodes().len() as NodeId {
        if takes_product(arch, graph, id).is_ok() && !host.contains(&id) && !refused.contains(&id) {
            let [x, w] = graph.node(id).inputs[..] else {
                unreachable!()
            };
            let dtype = graph.node(w).ty.dtype;
            if dtype == DType::Q4 && arch != Arch::Aie2p {
                refusals.insert(id, "4-bit weights on AIE2".into());
                continue;
            }
            groups.entry((x, dtype as u8)).or_default().push(id);
        }
    }
    let glu = |gate: NodeId, up: NodeId| {
        let f = only_user(gate)?;
        let routine = match graph.node(f).op {
            Op::Unary(Unary::Silu) => Routine::SiluMul,
            Op::Unary(Unary::GeluTanh) if arch == Arch::Aie2p => Routine::GeluMul,
            _ => return None,
        };
        let mul = only_user(f)?;
        let node = graph.node(mul);
        let operands = node.inputs[..] == [f, up] || node.inputs[..] == [up, f];
        let fused = matches!(node.op, Op::Mul) && operands && only_user(up) == Some(mul);
        fused.then_some(End::Glu(mul, routine))
    };
    // The other input of the only user of `value`, an add.
    let added = |value: NodeId| {
        let add = only_user(value)?;
        let node = graph.node(add);
        let &[a, b] = &node.inputs[..] else {
            return None;
        };
        let other = if a == value { b } else { a };
        matches!(node.op, Op::Add).then_some((add, other))
    };
    let residual = |product: NodeId| {
        let (add, residual) = added(product)?;
        let ty = &graph.node(product).ty;
        let fits = ty.dtype == DType::F32 && ty.shape.last().copied()? <= core::MAX_INPUT;
        let same = graph.node(residual).ty == *ty;
        (same && fits && residual < product).then_some(End::Residual { add, residual })
    };
    // Windows of an image of `f32`, for a GEMM alone, by steps of its
    // channels.
    let windows = |x: NodeId, products: &[NodeId], dtype: DType| {
        let Op::Im2col {
            kernel,
            stride,
            padding,
        } = graph.node(x).op
        else {
            return None;
        };
        let input = graph.node(x).inputs[0];
        let &[n, h, w, c] = &graph.node(input).ty.shape[..] else {
            unreachable!()
        };
        let shape = GemmShape::new(arch, dtype);
        let fits = !shape.slices
            && c.is_multiple_of(shape.step)
            && gemm(graph.node(x).ty.shape[0], dtype)
            && graph.node(input).ty.dtype == DType::F32
            && products.len() == 1
            && only_user(x) == Some(products[0])
            && !refused.contains(&x)
            && !host.contains(&x);
        let image = Image {
            value: source(graph, input),
            shape: [n, h, w, c],
            padding,
        };
        fits.then_some(Windows {
            im2col: x,
            image,
            kernel,
            stride,
        })
    };
    let bias = |product: NodeId| {
        let (add, vector) = added(product)?;
        let columns = *graph.node(product).ty.shape.last()?;
        let ty = &graph.node(vector).ty;
        let fits = columns <= CORES / 2 * core::gemm::BIAS_COLUMNS;
        (ty.shape == [columns] && ty.dtype == DType::F32 && fits).then_some((add, vector))
    };
    groups
        .into_iter()
        .flat_map(|((x, _), mut products)| {
            let w = graph.node(graph.node(products[0]).inputs[1]);
            let tokens = graph.node(x).ty.num_elements() / w.ty.shape[1];
            let single = tokens == 1;
            // A norm streams `x` in `f32`, not the padded copy.
            let unpadded = padded(w.ty.shape[1]) == w.ty.shape[1];
            let mut norm = (unpadded
                && takes_norm(graph, x).is_ok()
                && !host.contains(&x)
                && !outputs.contains(&x)
                && users[x as usize].iter().all(|u| products.contains(u)))
            .then_some(x);
            // Those of parts of the columns take one product, and add to it,
            // as windows do.
            let step = GemmShape::new(arch, w.ty.dtype).step;
            let gemm = gemm(tokens, w.ty.dtype);
            let windows = windows(x, &products, w.ty.dtype);
            let wide = gemm && (padded(w.ty.shape[1]) / step > MAX_RUNS || windows.is_some());
            let end = match products[..] {
                [product] => residual(product),
                [a, b] if !wide => [(a, b), (b, a)].into_iter().find_map(|(gate, up)| {
                    let end = glu(gate, up)?;
                    products = vec![gate, up];
                    Some(end)
                }),
                _ => None,
            };
            // Results of plain products go down a run each, and one may
            // split between halves: three at a time fit the four runs an
            // operation writes. Rows of several tokens go one product at a
            // time, and stream in with the weights of a norm or a residual:
            // not both. GEMMs take three products, as tokens alone do, and
            // on AIE2 the norm.
            let together = if (single || gemm) && !wide { 3 } else { 1 };
            if !single && matches!(end, Some(End::Residual { .. })) {
                norm = None;
            }
            if gemm
                && arch == Arch::Aie2p
                && let Some(norm) = norm.take()
            {
                refusals.insert(norm, "GEMMs on AIE2P take no norm".into());
            }
            // Products of GEMMs on AIE2 with a bias, and no norm, go alone:
            // a task streams three inputs at most, so with no residual
            // either. Of parts of the columns, the first takes the bias,
            // and the others what it wrote.
            let takes_bias = gemm && norm.is_none() && arch == Arch::Aie2;
            let biased = |p: NodeId| takes_bias.then(|| bias(p)).flatten();
            if gemm && arch == Arch::Aie2p {
                for (add, _) in products.iter().filter_map(|&p| bias(p)) {
                    refusals.insert(add, "GEMMs on AIE2P take no bias".into());
                }
            }
            let ends: Vec<(Vec<NodeId>, Option<Bias>, End)> = match end {
                Some(end) => vec![(products, None, end)],
                None => {
                    let (alone, rest): (Vec<NodeId>, Vec<NodeId>) =
                        products.iter().partition(|&&p| biased(p).is_some());
                    let alone = alone.into_iter().map(|p| (vec![p], biased(p), End::Plain));
                    let rest = rest
                        .chunks(together)
                        .map(|c| (c.to_vec(), None, End::Plain));
                    alone.chain(rest).collect()
                }
            };
            ends.into_iter().map(move |(products, bias, end)| {
                let first = *products.iter().min().unwrap();
                // What a ReLU would take: the only result.
                let result = match (&end, bias) {
                    (End::Plain, Some((add, _))) => Some(add),
                    (End::Plain, None) => (products.len() == 1).then(|| products[0]),
                    (&End::Residual { add, .. }, _) => Some(add),
                    (End::Glu(..), _) => None,
                };
                let relu = result
                    .and_then(only_user)
                    .filter(|&r| graph.node(r).op == Op::Unary(Unary::Relu));
                // Groups go by lines of the output.
                let out = |w: &Windows| {
                    let [n, h, width, _] = w.image.shape;
                    let side = |i: usize| {
                        ([h, width][i] + 2 * w.image.padding[i] - w.kernel[i]) / w.stride[i] + 1
                    };
                    [n, side(0), side(1)]
                };
                let linear = Linear {
                    products,
                    norm,
                    bias,
                    end,
                    relu,
                    tokens: 1,
                    passes: Vec::new(),
                    split: 1,
                    ropes: Vec::new(),
                    windows,
                    image: None,
                    lines: windows.as_ref().map(out),
                    groups: Vec::new(),
                };
                (first, linear)
            })
        })
        .collect()
}

impl Linear {
    /// Its only result, if one: of the products, their bias, a residual, or
    /// the ReLU after them.
    fn result(&self) -> Option<NodeId> {
        match (&self.end, self.relu, self.bias) {
            (End::Glu(..), _, _) => None,
            (_, Some(relu), _) => Some(relu),
            (End::Plain, None, Some((add, _))) => Some(add),
            (End::Plain, None, None) => (self.products.len() == 1).then(|| self.products[0]),
            (&End::Residual { add, .. }, None, _) => Some(add),
        }
    }
}

/// Images that windows take, by value, with the most zeros around them of
/// any; and the GEMMs that write them in `bf16` alone, for windows alone,
/// which then go by lines of the image. Those take one part of the columns.
fn producers(
    graph: &Graph,
    users: &[Vec<NodeId>],
    arch: Arch,
    linears: &mut BTreeMap<NodeId, Linear>,
) -> HashMap<NodeId, Image> {
    let mut images = HashMap::<NodeId, Image>::new();
    for windows in linears.values().filter_map(|l| l.windows) {
        let image = images.entry(windows.image.value).or_insert(windows.image);
        for (most, padding) in image.padding.iter_mut().zip(windows.image.padding) {
            *most = (*most).max(padding);
        }
    }
    let windowed: HashSet<NodeId> = (linears.values())
        .filter_map(|l| l.windows.map(|w| w.im2col))
        .collect();
    let outputs = graph.outputs();
    // Whether windows take all of a value, past reshapes.
    let for_windows = |value: NodeId| {
        let mut values = vec![value];
        while let Some(id) = values.pop() {
            if outputs.contains(&id) {
                return false;
            }
            for &user in &users[id as usize] {
                match graph.node(user).op {
                    Op::Reshape => values.push(user),
                    _ if windowed.contains(&user) => {}
                    _ => return false,
                }
            }
        }
        true
    };
    for linear in linears.values_mut() {
        let Some(image) = linear.result().and_then(|r| images.get(&r)) else {
            continue;
        };
        let [n, h, w, c] = image.shape;
        let ty = &graph.node(graph.node(linear.products[0]).inputs[1]).ty;
        let x = graph.node(linear.products[0]).inputs[0];
        let tokens = graph.node(x).ty.num_elements() / ty.shape[1];
        let lines = [n, h, w];
        let fits = gemm(tokens, ty.dtype)
            && !GemmShape::new(arch, ty.dtype).slices
            && tokens == n * h * w
            && ty.shape[0] == c
            && graph.node(image.value).ty.dtype == DType::F32
            && steps_of(graph, arch, linear).len() == 1
            && linear.lines.is_none_or(|l| l == lines)
            && for_windows(image.value);
        if fits {
            linear.image = Some(*image);
            linear.lines = Some(lines);
        }
    }
    images
}

/// Ropes that the cores of a linear of one token take on their rows: of
/// heads of 64, by one table, of its first products, each the only user of
/// its product through reshapes. Its norm's weights leave room for the
/// table.
fn ropes_of(graph: &Graph, users: &[Vec<NodeId>], linear: &Linear) -> Vec<(NodeId, NodeId)> {
    let outputs = graph.outputs();
    let x = graph.node(linear.products[0]).inputs[0];
    let columns = graph.node(x).ty.shape.last().copied().unwrap_or(0);
    let room = (core::matrix::TABLE - memory::X) as usize;
    let one = graph.node(x).ty.num_elements() == columns && columns * 2 <= room;
    if !one || !matches!(linear.end, End::Plain) {
        return Vec::new();
    }
    let rope = |product: NodeId| {
        let mut id = product;
        loop {
            let [user] = users[id as usize][..] else {
                return None;
            };
            if outputs.contains(&id) {
                return None;
            }
            match graph.node(user).op {
                Op::Reshape => id = user,
                Op::Rope { theta } => {
                    let node = graph.node(user);
                    let fits = takes_rope(graph, user).is_ok()
                        && node.ty.shape[2] == 64
                        && graph.node(product).ty.num_elements().is_multiple_of(64);
                    return fits.then_some((user, theta.to_bits(), node.inputs[1]));
                }
                _ => return None,
            }
        }
    };
    let found: Vec<_> = linear.products.iter().map(|&p| rope(p)).collect();
    let first = found.iter().take_while(|r| r.is_some()).count();
    let tables: HashSet<_> = found.iter().flatten().map(|r| (r.1, r.2)).collect();
    if found[first..].iter().any(Option::is_some) || tables.len() > 1 {
        return Vec::new();
    }
    let ropes = linear.products.iter().zip(found.iter().flatten());
    ropes.map(|(&p, r)| (p, r.0)).collect()
}

/// How a session's graph runs on the NPU: decided once, then lowered for
/// each position.
pub(super) struct Lowerer {
    routines: Vec<u32>,
    arch: Arch,
    linears: BTreeMap<NodeId, Linear>,
    absorbed: HashSet<NodeId>,
    /// Writes to states, by the node whose value they take.
    writes: HashMap<NodeId, NodeId>,
    /// Positions below this take rows of the states written.
    pub positions: usize,
    attention: HashSet<NodeId>,
    /// Attention over all rows, for sessions that round the inputs of GEMMs
    /// to `bf16`, see [`Lowerer::take_full_attention`].
    full_attention: HashSet<NodeId>,
    /// Whether cores take full attention with their partners, or leave it
    /// to them.
    paired: bool,
    /// Why the NPU does not take attention, the writes it reads, or norms.
    refusals: HashMap<NodeId, String>,
    /// Nodes that the CPU runs, as a lowering before found, see
    /// [`Lowerer::unpadded`].
    refused: HashSet<NodeId>,
    /// Offset of the table of each rope node.
    ropes: HashMap<NodeId, usize>,
    /// Rope nodes that run in the operation of the first, by it.
    together: HashMap<NodeId, Vec<NodeId>>,
    pub tables: Vec<Table>,
    pub placements: HashMap<NodeId, Vec<Placement>>,
    pub weights_size: usize,
    /// Bytes of the pool, with the tables and halves.
    pub pool_size: usize,
    /// For sessions that round the inputs of GEMMs to `bf16`: copies of
    /// them so, by value, see [`Lowerer::place_halves`].
    halves: HashMap<NodeId, Half>,
    /// Images that windows take, with the most zeros of any, by value, and
    /// their copies in `bf16` once placed.
    images: HashMap<NodeId, (Image, Option<Half>)>,
    /// Nodes that run on the CPU though the NPU would take them, see
    /// [`place`](super::place).
    host: HashSet<NodeId>,
}

/// A copy in `bf16` of a value: its offset in the pool, and whether the
/// host makes it, or the GEMM whose result it is.
#[derive(Clone, Copy)]
struct Half {
    offset: usize,
    host: bool,
}

/// A copy in `bf16` that the host makes of a value of `rows` of `columns`
/// in `f32`, at `from` in the pool, to rows `stride` long at `to`: past
/// their columns, zeros that no one writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounded {
    pub from: usize,
    pub to: usize,
    pub rows: usize,
    pub columns: usize,
    pub stride: usize,
    /// For the pixels of images, with zeros around them: pixels of a line,
    /// values from one line to the next, lines of an image, and values from
    /// one image to the next.
    pub lines: Option<[usize; 4]>,
}

impl Rounded {
    /// Values from `to` to row `row`.
    pub fn at(&self, row: usize) -> usize {
        match self.lines {
            Some([pixels, line, lines, image]) => {
                row / (pixels * lines) * image
                    + row / pixels % lines * line
                    + row % pixels * self.stride
            }
            None => row * self.stride,
        }
    }

    /// Values from `to` past the last row.
    pub fn span(&self) -> usize {
        self.at(self.rows - 1) + self.stride
    }
}

/// A node's value, past reshapes.
pub(super) fn source(graph: &Graph, mut id: NodeId) -> NodeId {
    while let Op::Reshape = graph.node(id).op {
        id = graph.node(id).inputs[0];
    }
    id
}

/// Key identifying a laid-out block group in the shared `weights` buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum WeightKey {
    /// Unified block-major `bf16` layout shared across `MATRIX` and `GEMM`,
    /// regardless of core/pass/rope/step partitioning.
    Bf16(Vec<(String, usize)>),
    /// Exact share layout for `int8`/`q4` (or oversized `bf16`), shared across
    /// entries or chunks whose share layout matches.
    Exact {
        dtype: DType,
        gemm: bool,
        steps: Range,
        blocks: Vec<(String, usize)>,
    },
}

/// Allocator for the shared `weights` buffer across all entry points of a
/// session, deduplicating identical weight layouts.
#[derive(Default)]
pub(super) struct WeightPool {
    pub size: usize,
    regions: HashMap<WeightKey, Range>,
}

/// Whether `bf16` weights can use the unified block-major layout: the 20-bit
/// shim DMA word stride fits `block_bytes` (up to 4 MiB per 16-row block).
fn unified_bf16(dtype: DType, block_bytes: usize) -> bool {
    dtype == DType::BF16 && block_bytes <= 4 << 20
}

impl Lowerer {
    /// Plans the NPU's part in a graph whose values take `pool_size` bytes,
    /// allocating weights from `weights` and reusing any matching layout
    /// already placed there.
    pub fn new(
        graph: &Graph,
        pool_size: usize,
        weights: &mut WeightPool,
        routines: &[u32],
        arch: Arch,
        host: HashSet<NodeId>,
        refused: HashMap<NodeId, String>,
    ) -> Self {
        let nodes = graph.nodes();
        let users = graph.users();
        let refused_ids = refused.keys().copied().collect();
        let mut refusals = refused;
        let mut linears = linears(graph, &users, arch, &host, &mut refusals);
        let images = producers(graph, &users, arch, &mut linears);
        let mut lowerer = Self {
            routines: routines.to_vec(),
            arch,
            linears: BTreeMap::new(),
            absorbed: HashSet::new(),
            writes: HashMap::new(),
            positions: usize::MAX,
            attention: HashSet::new(),
            full_attention: HashSet::new(),
            paired: true,
            refusals,
            ropes: HashMap::new(),
            together: HashMap::new(),
            tables: Vec::new(),
            placements: HashMap::new(),
            weights_size: weights.size,
            pool_size,
            halves: HashMap::new(),
            images: images
                .into_iter()
                .map(|(id, image)| (id, (image, None)))
                .collect(),
            host,
            refused: refused_ids,
        };

        // Weights by passes over the rows, then by shares of the cores, in
        // units of the operation: blocks in turn of the two products of
        // `silu(gate) * up`. `int8` ones take a chunk of scales before every
        // few blocks of a share.
        for (first, linear) in linears.iter_mut() {
            let matrices: Vec<_> = (linear.products.iter())
                .map(|&p| graph.node(p).inputs[1])
                .collect();
            let ty = &graph.node(matrices[0]).ty;
            let columns = padded(ty.shape[1]);
            let block_bytes = core::block_bytes(ty.dtype, columns);
            let kind = core::weight_kind(ty.dtype);
            let shape = GemmShape::new(arch, ty.dtype);
            let blocks_of = |m: NodeId| graph.node(m).ty.shape[0] / core::BLOCK;
            let (blocks, per_unit): (Vec<(NodeId, usize)>, usize) = match linear.end {
                End::Glu(..) => {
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
            let units = blocks.len() / per_unit;
            let x = graph.node(linear.products[0]).inputs[0];
            let tokens = graph.node(x).ty.num_elements() / ty.shape[1];
            // As many tokens at a time as fit with a unit each, in even
            // groups, then as many units as fit with them. The output takes
            // a residual streamed in whole chunks.
            let fits = |tokens: usize, units: usize| {
                let bytes = tokens * units * core::BLOCK * 4;
                core::output_address(columns, tokens).is_some_and(|out| {
                    out as usize + bytes.next_multiple_of(core::CHUNK_BYTES)
                        <= memory::SCALES as usize
                        && bytes * CORES / 2 <= MAX_SLOT
                })
            };
            let each = units.div_ceil(CORES);
            let gemm = gemm(tokens, ty.dtype);
            let column_parts = match gemm {
                true => steps_of(graph, arch, linear),
                false => vec![(0, 0)],
            };
            let even = |most: usize| {
                let groups = parts(tokens, tokens.div_ceil(most));
                groups
                    .map(|(_, first, count)| (first, count))
                    .collect::<Vec<_>>()
            };
            let (tokens, each, split, groups) = if tokens == 1 {
                (1, each, 1, even(1))
            } else if gemm {
                // In even groups of at most a GEMM's tokens, which a core
                // and its partner take half of each, or of fewer, halving;
                // or of whole lines, or pieces of them.
                // An operation takes a group on all cores, or two on half
                // of them, which then take twice the units. As many units as
                // fit. Of these, groups that a core and its partner take,
                // or one that a core takes, if any, then the fewest bytes
                // streamed to a core: `x` streams again for each operation.
                // Each half writes a run of each result: two groups take two
                // at most, of the four runs an operation writes.
                let residual = matches!(linear.end, End::Residual { .. }) || column_parts.len() > 1;
                let results = match linear.end {
                    End::Plain => linear.products.len(),
                    _ => 1,
                };
                let choice = |most: usize, split: usize| {
                    let groups = match linear.lines {
                        Some(lines) => line_groups(lines, most),
                        None => even(most),
                    };
                    let least = groups.iter().map(|g| g.1).min().unwrap();
                    let tokens = groups.iter().map(|g| g.1).max().unwrap();
                    let each_half = half(tokens);
                    let fits = |units: usize| {
                        let bytes = 2 * each_half * units * core::BLOCK * 4;
                        core::gemm_output(shape, each_half, units, per_unit, residual).is_some()
                            && bytes * CORES / 2 <= MAX_SLOT
                    };
                    let pairs = CORES / split;
                    let each = (1..=units.div_ceil(pairs))
                        .rev()
                        .find(|&u| fits(u))
                        .unwrap();
                    let passes = units.div_ceil(pairs * each);
                    let operations = groups.len().div_ceil(split) * passes;
                    let unit_bytes = units.div_ceil(pairs * passes) * per_unit * block_bytes;
                    let streamed = operations * (tokens * columns * 4 + unit_bytes);
                    // Steps of 4-bit rows take too much of the ring for a
                    // core and its partner: groups go to cores alone.
                    let alone = shape.paired_tokens() < core::GEMM_GROUP;
                    let paired = paired(least) || groups.len() == 1 || alone;
                    let runs = split * results <= WRITTEN_RUNS;
                    let cost = (!paired, streamed);
                    (groups.len() >= split && runs).then_some((cost, tokens, each, split, groups))
                };
                let most = most_tokens(shape);
                let sizes = std::iter::successors(Some(most), |&m| Some(m / 2).filter(|&m| m > 0));
                let choices = sizes.map_while(|most| choice(most, 1).map(|c| (most, c)));
                let choices = choices.flat_map(|(most, c)| [Some(c), choice(most, 2)]);
                let (_, tokens, each, split, groups) =
                    choices.flatten().min_by_key(|c| c.0).unwrap();
                (tokens, each, split, groups)
            } else {
                let most = (1..=tokens.min(core::MAX_TOKENS))
                    .rev()
                    .find(|&t| fits(t, 1))
                    .unwrap();
                let tokens = tokens.div_ceil(tokens.div_ceil(most));
                let each = (1..=each).rev().find(|&u| fits(tokens, u)).unwrap();
                (tokens, each, 1, even(tokens))
            };
            linear.tokens = tokens;
            linear.split = split;
            linear.groups = groups;
            let passes = units.div_ceil(CORES / split * each);
            let mut layout: Vec<Vec<(usize, usize, usize)>> = (parts(units, passes))
                .map(|(_, start, count)| {
                    let shares = parts(count, CORES / split);
                    shares
                        .map(|(c, first, units)| (c, start + first, units))
                        .collect()
                })
                .collect();
            // Ropes on AIE2 take whole heads of 4 units, on cores of their
            // own, in one pass.
            if arch == Arch::Aie2 {
                linear.ropes = ropes_of(graph, &users, linear);
                if linear.ropes.iter().any(|r| lowerer.host.contains(&r.1)) {
                    linear.ropes.clear();
                }
            }
            let roped: usize = (linear.ropes.iter())
                .map(|&(p, _)| graph.node(p).ty.num_elements() / core::BLOCK)
                .sum();
            if roped > 0 {
                let (heads, plain) = (roped / 4, units - roped);
                let most = |c: usize| {
                    let rest = (plain > 0).then(|| plain.div_ceil(CORES - c));
                    (heads.div_ceil(c) * 4).max(rest.unwrap_or(0))
                };
                let cores = (1..=CORES).filter(|&c| c < CORES || plain == 0);
                let cores = cores.min_by_key(|&c| most(c)).unwrap();
                if fits(tokens, most(cores)) {
                    let ropes = parts(heads, cores).map(|(c, h, n)| (c, 4 * h, 4 * n));
                    let rest =
                        parts(plain, CORES - cores).map(|(c, f, n)| (cores + c, roped + f, n));
                    layout = vec![ropes.chain(rest).collect()];
                } else {
                    linear.ropes.clear();
                }
            }
            let roped = if linear.ropes.is_empty() { 0 } else { roped };
            lowerer.absorbed.extend(linear.ropes.iter().map(|r| r.1));
            let param_name = |m: NodeId| match graph.node(m).op {
                Op::Parameter { ref name } => name.clone(),
                _ => unreachable!(),
            };
            if unified_bf16(ty.dtype, block_bytes) {
                let key =
                    WeightKey::Bf16(blocks.iter().map(|&(m, b)| (param_name(m), b)).collect());
                let base = match weights.regions.get(&key) {
                    Some(&(begin, _)) => begin,
                    None => {
                        let begin = weights.size;
                        for (k, &(matrix, block)) in blocks.iter().enumerate() {
                            let placement = Placement {
                                block,
                                offset: begin + k * block_bytes,
                                scales: 0,
                                steps: None,
                            };
                            lowerer
                                .placements
                                .entry(matrix)
                                .or_default()
                                .push(placement);
                        }
                        let total = blocks.len() * block_bytes;
                        weights.size += total;
                        weights.regions.insert(key, (begin, total));
                        begin
                    }
                };
                for (&steps, shares) in column_parts
                    .iter()
                    .flat_map(|p| layout.iter().map(move |s| (p, s)))
                {
                    let pass = shares
                        .iter()
                        .map(|&(core, first, units)| {
                            let first_block = first * per_unit;
                            let n_blocks = units * per_unit;
                            let offset =
                                base + first_block * block_bytes + steps.0 * core::CHUNK_BYTES;
                            Share {
                                core,
                                first,
                                units,
                                weights: (offset, n_blocks * block_bytes),
                                rope: first < roped,
                                steps,
                            }
                        })
                        .collect();
                    linear.passes.push(pass);
                }
            } else {
                for (&steps, shares) in column_parts
                    .iter()
                    .flat_map(|p| layout.iter().map(move |s| (p, s)))
                {
                    let mut pass = Vec::new();
                    for &(core, first, units) in shares {
                        let share = &blocks[first * per_unit..][..units * per_unit];
                        let key = WeightKey::Exact {
                            dtype: ty.dtype,
                            gemm,
                            steps,
                            blocks: share.iter().map(|&(m, b)| (param_name(m), b)).collect(),
                        };
                        let region = match weights.regions.get(&key) {
                            Some(&region) => region,
                            None => {
                                let size = &mut weights.size;
                                let begin = *size;
                                let mut scales = 0;
                                if gemm {
                                    // Steps of the columns, each with a chunk of scales,
                                    // then a chunk of every block; or for 4-bit rows, a
                                    // chunk of entries before every few blocks.
                                    let scales = core::gemm_scales(kind, share.len());
                                    let stride = (scales + share.len()) * core::CHUNK_BYTES;
                                    for (k, &(matrix, block)) in share.iter().enumerate() {
                                        let (offset, scales) = match ty.dtype {
                                            DType::Q4 => {
                                                let (group, j) =
                                                    (k / core::Q4_GROUP, k % core::Q4_GROUP);
                                                let at =
                                                    begin + (k - j + group) * core::CHUNK_BYTES;
                                                let entries = j * core::Q4_STEP_ENTRIES;
                                                (at + (1 + j) * core::CHUNK_BYTES, at + entries)
                                            }
                                            _ => (
                                                begin + (scales + k) * core::CHUNK_BYTES,
                                                begin + k * core::BLOCK * 4,
                                            ),
                                        };
                                        let placement = Placement {
                                            block,
                                            offset,
                                            scales,
                                            steps: Some(Steps {
                                                stride,
                                                first: steps.0,
                                                count: steps.1,
                                            }),
                                        };
                                        let placements = &mut lowerer.placements;
                                        placements.entry(matrix).or_default().push(placement);
                                    }
                                    *size += steps.1 * stride;
                                }
                                for (k, &(matrix, block)) in
                                    share.iter().enumerate().filter(|_| !gemm)
                                {
                                    if kind == 1 && k.is_multiple_of(core::SCALED_BLOCKS) {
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
                                        steps: None,
                                    };
                                    lowerer
                                        .placements
                                        .entry(matrix)
                                        .or_default()
                                        .push(placement);
                                }
                                let region = (begin, *size - begin);
                                weights.regions.insert(key, region);
                                region
                            }
                        };
                        pass.push(Share {
                            core,
                            first,
                            units,
                            weights: region,
                            rope: first < roped,
                            steps,
                        });
                    }
                    linear.passes.push(pass);
                }
            }
            lowerer.weights_size = weights.size;
            let absorbed = &mut lowerer.absorbed;
            absorbed.extend(linear.products.iter().filter(|&p| p != first));
            absorbed.extend(linear.norm);
            absorbed.extend(linear.bias.map(|(add, _)| add));
            absorbed.extend(linear.relu);
            absorbed.extend(linear.windows.map(|w| w.im2col));
            match linear.end {
                End::Plain => {}
                End::Residual { add, .. } => {
                    absorbed.insert(add);
                }
                End::Glu(mul, _) => {
                    absorbed.insert(mul);
                    absorbed.extend(&graph.node(mul).inputs);
                }
            }
        }
        let plain: HashSet<NodeId> = (linears.values())
            .filter(|l| matches!(l.end, End::Plain))
            .flat_map(|l| match (l.relu, l.bias) {
                (Some(relu), _) => vec![relu],
                (None, Some((add, _))) => vec![add],
                (None, None) => l.products.clone(),
            })
            .collect();

        // Attention, with the writes of its rows: values made on the NPU, for
        // the writes only.
        let only_user = |id: NodeId| match users[id as usize][..] {
            [user] => Some(user),
            _ => None,
        };
        for id in 0..nodes.len() as NodeId {
            let node = graph.node(id);
            let Op::Attention {
                causal: true,
                window,
            } = node.op
            else {
                continue;
            };
            if lowerer.host.contains(&id) {
                continue;
            }
            let writes = node.inputs[1..3].iter().map(|&write| {
                require(window == 0, || "attention in a window".into())?;
                let w = graph.node(write);
                let Op::Write = w.op else {
                    return Err("keys or values not written to a state".to_string());
                };
                if lowerer.host.contains(&write) {
                    return Err("keys or values written on the CPU".to_string());
                }
                let (state, value) = (w.inputs[0], source(graph, w.inputs[1]));
                let mut chain = value;
                while chain != write {
                    require(!graph.outputs().contains(&chain), || {
                        "keys or values are graph outputs".into()
                    })?;
                    chain = only_user(chain).ok_or("keys or values with other users")?;
                }
                let on_npu = plain.contains(&value)
                    || takes_rope(graph, value).is_ok() && !lowerer.host.contains(&value);
                require(on_npu, || "keys or values made on the CPU".into())?;
                let only = matches!(graph.node(state).op, Op::State { .. })
                    && users[state as usize] == [write]
                    && users[write as usize] == [id];
                require(only, || "a state with other users".into())?;
                let q_dtype = graph.node(node.inputs[0]).ty.dtype;
                require(q_dtype == DType::F32, || format!("queries in {q_dtype:?}"))?;
                let dtype = w.ty.dtype;
                require(dtype == DType::F32, || format!("a state in {dtype:?}"))?;
                takes_attention(&graph.node(node.inputs[0]).ty.shape, &w.ty.shape)?;
                Ok((value, write))
            });
            match writes.collect::<Result<Vec<_>, _>>() {
                Ok(writes) => {
                    for (value, write) in writes {
                        let rows = |id: NodeId| graph.node(id).ty.shape[0];
                        let [state, rows_in, _] = graph.node(write).inputs[..] else {
                            unreachable!()
                        };
                        let most = (rows(state) + 1).saturating_sub(rows(rows_in));
                        lowerer.positions = lowerer.positions.min(most);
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
            if takes_rope(graph, id).is_err() || lowerer.host.contains(&id) {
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
        // Ropes of the products of an operation, by one table, go in one
        // operation: two at most, with a buffer of input each.
        let mut groups = BTreeMap::<(usize, NodeId), Vec<NodeId>>::new();
        for id in 0..nodes.len() as NodeId {
            let Some(&table) = lowerer.ropes.get(&id) else {
                continue;
            };
            if lowerer.absorbed.contains(&id) {
                continue;
            }
            let product = source(graph, graph.node(id).inputs[0]);
            let linear = (linears.iter())
                .find(|(_, l)| matches!(l.end, End::Plain) && l.products.contains(&product));
            if let Some((&first, _)) = linear {
                groups.entry((table, first)).or_default().push(id);
            }
        }
        for ids in groups.values() {
            for ids in ids.chunks(memory::IN.len()) {
                lowerer.absorbed.extend(&ids[1..]);
                lowerer.together.insert(ids[0], ids.to_vec());
            }
        }
        // Layer norms read a chunk past their weights at most.
        let layer_norm = |id| takes_layer_norm(arch, graph, id as NodeId).is_ok();
        if (0..nodes.len()).any(layer_norm) {
            lowerer.pool_size += core::CHUNK_BYTES;
        }
        lowerer.linears = linears;
        lowerer
    }

    /// Places copies in `bf16` of the inputs of GEMMs, which streams half
    /// of them: of values that the host makes, as `host` tells, and of the
    /// results of GEMMs that only GEMMs take, which then go out in `bf16`
    /// alone.
    pub fn place_halves(&mut self, graph: &Graph, host: &dyn Fn(NodeId) -> bool) {
        let users = graph.users();
        let input = |linear: &Linear| graph.node(linear.products[0]).inputs[0];
        // Not those that slice `x` in `f32`.
        let gemms: Vec<&Linear> = (self.linears.values())
            .filter(|linear| {
                let w = &graph.node(graph.node(linear.products[0]).inputs[1]).ty;
                !GemmShape::new(self.arch, w.dtype).slices
                    && gemm(
                        graph.node(input(linear)).ty.num_elements() / w.shape[1],
                        w.dtype,
                    )
            })
            .collect();
        let by_gemms = |id: NodeId| {
            let products = gemms.iter().flat_map(|l| &l.products);
            let products: HashSet<NodeId> = products.copied().collect();
            !graph.outputs().contains(&id)
                && users[id as usize].iter().all(|u| products.contains(u))
        };
        // Images of windows: copies that the host makes, or GEMMs write, and
        // room past them for the rows that windows read past their last.
        let made: HashSet<NodeId> = (self.linears.values())
            .filter_map(|l| l.image.map(|image| image.value))
            .collect();
        let step = |l: &Linear| {
            let dtype = graph.node(graph.node(l.products[0]).inputs[1]).ty.dtype;
            GemmShape::new(self.arch, dtype).step
        };
        let mut values: Vec<NodeId> = self.images.keys().copied().collect();
        values.sort_unstable();
        for value in values {
            let host = host(value);
            if !host && !made.contains(&value) {
                continue;
            }
            let image = self.images[&value].0;
            let mut end = image.shape[0] * image.plane();
            for linear in self.linears.values() {
                let Some(windows) = linear.windows.filter(|w| w.image.value == value) else {
                    continue;
                };
                let lines = linear.lines.unwrap();
                for &(first, count) in &linear.groups {
                    let tokens = (first, count, 2 * group_tokens(count).0);
                    for steps in linear.passes.iter().map(|p| p[0].steps) {
                        let input =
                            windows_input(&windows, &image, lines, 0, step(linear), tokens, steps);
                        let (offset, bytes) = input.span();
                        end = end.max(offset + bytes);
                    }
                }
            }
            let offset = self.pool_size;
            self.pool_size += end.next_multiple_of(64);
            self.images.get_mut(&value).unwrap().1 = Some(Half { offset, host });
        }
        // Those of norms that GEMMs take stream as they are; not windows.
        let normed = gemms
            .iter()
            .filter(|l| l.norm.is_none() && l.windows.is_none());
        let inputs: Vec<NodeId> = normed.map(|&l| input(l)).collect();
        for x in inputs {
            if graph.node(x).ty.dtype == DType::BF16 || self.halves.contains_key(&x) {
                continue;
            }
            let made = gemms
                .iter()
                .any(|l| matches!(l.end, End::Glu(mul, _) if mul == x));
            let host = host(source(graph, x));
            if host || made && by_gemms(x) {
                let columns = *graph.node(x).ty.shape.last().unwrap();
                let rows = graph.node(x).ty.num_elements() / columns;
                let offset = self.pool_size;
                self.pool_size += (rows * padded(columns) * 2).next_multiple_of(64);
                self.halves.insert(x, Half { offset, host });
            }
        }
    }

    /// The kernels that operations of the NPU take, as for [`kernels`], at
    /// any offsets.
    pub fn kernels(&self, graph: &Graph) -> u32 {
        let offsets = vec![0; graph.nodes().len()];
        let lowered = (0..graph.nodes().len() as NodeId)
            .map(|id| self.lower(graph, &offsets, id, &|_| 0))
            .collect::<Vec<_>>();
        kernels(lowered.iter().flat_map(|lowered| match lowered {
            Lowered::Npu(operations) => operations.as_slice(),
            _ => &[],
        }))
    }

    /// Leaves full attention to partners, for programs of cores that would
    /// not fit with it.
    pub fn unpair(&mut self) {
        self.paired = false;
    }

    /// Takes attention over all rows, in `bf16`: for sessions that round the
    /// inputs of GEMMs so, whose partners have its kernel, and cores too if
    /// they have room for it. The pool goes on past the rows that its last
    /// blocks read.
    pub fn take_full_attention(&mut self, graph: &Graph) {
        let mut past = 0;
        for (id, node) in graph.nodes().iter().enumerate() {
            let Op::Attention {
                causal: false,
                window,
            } = node.op
            else {
                continue;
            };
            if self.host.contains(&(id as NodeId)) {
                continue;
            }
            if window != 0 {
                self.refusals
                    .insert(id as NodeId, "attention in a window".into());
                continue;
            }
            let types = [0, 1, 2].map(|i| &graph.node(node.inputs[i]).ty);
            match takes_full_attention(self.arch, types) {
                Ok(()) => {
                    let k = &types[1].shape;
                    let rows = k[0].next_multiple_of(core::KEY_BLOCK) - k[0];
                    past = past.max(rows * k[1] * k[2] * 4);
                    self.full_attention.insert(id as NodeId);
                }
                Err(why) => {
                    self.refusals.insert(id as NodeId, why);
                }
            }
        }
        self.pool_size += past;
    }

    /// The copy in `bf16` that the host makes of what a node's operations
    /// take, of the value at `offsets`.
    pub fn rounded(&self, graph: &Graph, offsets: &[usize], id: NodeId) -> Option<Rounded> {
        let linear = self.linears.get(&id)?;
        if let Some(windows) = linear.windows {
            let (image, half) = self.images[&windows.image.value];
            let half = half.filter(|half| half.host)?;
            let [n, h, w, c] = image.shape;
            return Some(Rounded {
                from: offsets[image.value as usize],
                to: half.offset + image.at(0, image.padding),
                rows: n * h * w,
                columns: c,
                stride: c,
                lines: Some([w, image.line() / 2, h, image.plane() / 2]),
            });
        }
        let x = graph.node(linear.products[0]).inputs[0];
        let half = self.halves.get(&x).filter(|half| half.host)?;
        let columns = *graph.node(x).ty.shape.last().unwrap();
        Some(Rounded {
            from: offsets[x as usize],
            to: half.offset,
            rows: graph.node(x).ty.num_elements() / columns,
            columns,
            stride: padded(columns),
            lines: None,
        })
    }

    /// What the CPU should run for products of padded columns to take a
    /// copy of `x` that the host makes: a norm that gives `x`, which is
    /// cheap, or else the products. And windows of images that neither the
    /// host nor a GEMM makes a copy of: the CPU makes them.
    pub fn unpadded(&self, graph: &Graph) -> HashMap<NodeId, String> {
        let mut refused = HashMap::new();
        for linear in self.linears.values() {
            if let Some(windows) = linear.windows {
                if self.images[&windows.image.value].1.is_none() {
                    let why = "windows of an image made on the NPU, not by a GEMM";
                    refused.insert(windows.im2col, why.to_string());
                }
                continue;
            }
            let x = graph.node(linear.products[0]).inputs[0];
            let columns = *graph.node(x).ty.shape.last().unwrap();
            if padded(columns) == columns || self.halves.get(&x).is_some_and(|half| half.host) {
                continue;
            }
            let made = source(graph, x);
            if let Op::RmsNorm { .. } | Op::LayerNorm { .. } = graph.node(made).op {
                let why = "a norm of rows that products pad, from the host's copy";
                refused.insert(made, why.to_string());
                continue;
            }
            let why = format!(
                "{columns} columns, not a multiple of {}, of a value made on the NPU",
                padded(1)
            );
            refused.extend(linear.products.iter().map(|&p| (p, why.clone())));
        }
        refused
    }

    /// Multiply-adds of the products or attention that a node's operations
    /// take, spread over their operations.
    pub fn macs(&self, graph: &Graph, id: NodeId) -> f64 {
        let columns = |p: NodeId| *graph.node(graph.node(p).inputs[0]).ty.shape.last().unwrap();
        let product = |p: NodeId| (graph.node(p).ty.num_elements() * columns(p)) as f64;
        if let Some(linear) = self.linears.get(&id) {
            return linear.products.iter().map(|&p| product(p)).sum();
        }
        let node = graph.node(id);
        match node.op {
            Op::Attention { causal, .. } => {
                let rows = match causal {
                    true => node.ty.shape[0].div_ceil(2),
                    false => graph.node(node.inputs[1]).ty.shape[0],
                };
                2.0 * (node.ty.num_elements() * rows) as f64
            }
            _ => 0.0,
        }
    }

    /// Why the CPU runs a node.
    pub fn refusal(&self, graph: &Graph, id: NodeId) -> Fallback {
        if self.host.contains(&id) {
            return Fallback::Estimated;
        }
        if let Some(why) = self.refusals.get(&id) {
            return Fallback::Refused(why.clone());
        }
        let why = match graph.node(id).op {
            Op::MatMul { .. } => takes_product(self.arch, graph, id),
            Op::RmsNorm { .. } => takes_norm_alone(graph, id),
            Op::LayerNorm { .. } => takes_layer_norm(self.arch, graph, id),
            Op::Rope { .. } => takes_rope(graph, id),
            Op::Add | Op::Mul | Op::Unary(Unary::Silu | Unary::Relu) => takes_map(graph, id),
            Op::Unary(Unary::GeluTanh) => takes_gelu(self.arch, graph, id),
            _ => Ok(()),
        };
        Fallback::Refused(why.err().unwrap_or_else(|| "no NPU kernel".into()))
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
        if self.host.contains(&id) || self.refused.contains(&id) {
            return Lowered::Cpu;
        }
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
        let (position, rows) = ((self.pos)(w.inputs[2]), w.ty.shape[0]);
        assert!(
            position + value.shape[0] <= rows,
            "Write at {position} past the end of a state of {rows} rows"
        );
        self.offset(w.inputs[0]) + position * row
    }

    fn linear(&self, linear: &Linear) -> Vec<Operation> {
        let graph = self.graph;
        let x = graph.node(linear.products[0]).inputs[0];
        let source = linear.norm.map_or(x, |norm| graph.node(norm).inputs[0]);
        let matrices: Vec<_> = (linear.products.iter())
            .map(|&p| graph.node(p).inputs[1])
            .collect();
        let columns = padded(graph.node(matrices[0]).ty.shape[1]);
        let rows = |i: usize| graph.node(matrices[i]).ty.shape[0];
        let tokens = graph.node(x).ty.num_elements() / graph.node(matrices[0]).ty.shape[1];
        let dtype = graph.node(matrices[0]).ty.dtype;
        let block_bytes = core::block_bytes(dtype, columns);

        // Rows of the result, per token: the first, count and node of each
        // part.
        let roped = |p: NodeId| linear.ropes.iter().find(|r| r.0 == p).map_or(p, |r| r.1);
        let results: Vec<(usize, usize, NodeId)> = match linear.end {
            _ if let Some(relu) = linear.relu => vec![(0, rows(0), relu)],
            End::Plain if let Some((add, _)) = linear.bias => vec![(0, rows(0), add)],
            End::Plain => (linear.products.iter().enumerate())
                .scan(0, |row, (i, &p)| {
                    *row += rows(i);
                    Some((*row - rows(i), rows(i), roped(p)))
                })
                .collect(),
            End::Residual { add, .. } => vec![(0, rows(0), add)],
            End::Glu(mul, _) => vec![(0, rows(0), mul)],
        };
        let (routine, residual) = match linear.end {
            End::Plain => (Routine::Identity, None),
            End::Residual { residual, .. } => (Routine::Add, Some(residual)),
            End::Glu(_, routine) => (routine, None),
        };
        // The ReLU goes with the last routine, of the last part.
        let relu = |routine: Routine| match (linear.relu, routine) {
            (None, routine) => routine,
            (Some(_), Routine::Identity) => Routine::Relu,
            (Some(_), Routine::Add) => Routine::AddRelu,
            (Some(_), routine) => unreachable!("A ReLU after {routine:?}"),
        };
        let total: usize = results.iter().map(|p| p.1).sum();
        let blocks = if matches!(linear.end, End::Glu(..)) {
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

        // A token's row goes up to every core, and with it the residual's.
        // Rows of more tokens stream to each, the residual's into the output.
        let operation = |first_token: usize, count: usize, pass: &[Share]| {
            let streamed = tokens > 1;
            let address = core::output_address(columns, count).unwrap();
            let output = core::local(address);
            let task = |share: &Share| {
                let mut inputs = Vec::new();
                let mut command = vec![
                    command::MATRIX,
                    (block_bytes / core::CHUNK_BYTES) as u32,
                    (columns / 16) as u32,
                    count as u32,
                ];
                match norm {
                    Some((weight, words)) => {
                        inputs.push(input(ARG_POOL, self.offset(weight), columns * 2));
                        command.push(core::chunks(columns * 2) as u32);
                        command.extend(words);
                    }
                    None => command.extend([0; 4]),
                }
                command.push(self.lowerer.routines[relu(routine) as usize]);
                let start = share.first * core::BLOCK;
                let end = start + share.units * core::BLOCK;
                command.push(match (residual, blocks, streamed) {
                    _ if share.rope => core::local(core::matrix::TABLE),
                    (Some(_), _, false) => input_address(1, start * 4),
                    (Some(_), _, true) | (None, 2, _) => output,
                    (None, _, _) => 0,
                });
                let flags = ((dtype == DType::Q8) as u32 * core::matrix::INT8)
                    | ((dtype == DType::Q4) as u32 * core::matrix::Q4)
                    | (share.rope as u32 * core::matrix::ROPE);
                command.extend([share.units as u32, blocks as u32, flags]);
                let (mut x_chunks, mut residual_chunks) = (0, 0);
                if streamed {
                    let bytes = count * columns * 4;
                    let offset = self.offset(source) + first_token * columns * 4;
                    inputs.push(input(ARG_POOL, offset, bytes));
                    x_chunks = core::chunks(bytes);
                }
                if share.rope {
                    let table = self.lowerer.ropes[&linear.ropes[0].1];
                    inputs.push(input(ARG_POOL, table, 64 * 4));
                    residual_chunks = core::chunks(64 * 4);
                }
                if let (Some(residual), true) = (residual, streamed) {
                    let row = (end - start) * 4;
                    let offset = self.offset(residual) + (first_token * total + start) * 4;
                    residual_chunks = core::chunks(count * row);
                    inputs.push(Input {
                        rows: Some((row, total * 4, count)),
                        ..input(ARG_POOL, offset, count * row)
                    });
                }
                command.extend([x_chunks as u32, residual_chunks as u32, output]);
                inputs.push(input(ARG_WEIGHTS, share.weights.0, share.weights.1));
                let outputs = (results.iter())
                    .filter_map(|&(row, rows, node)| {
                        let (a, b) = (start.max(row), end.min(row + rows));
                        let offset = self.destination(node) + (first_token * rows + a - row) * 4;
                        (a < b).then(|| (offset, b - a, rows * 4))
                    })
                    .collect();
                Task {
                    core: share.core,
                    command,
                    inputs,
                    local: address,
                    apart: None,
                    partner: None,
                    lines: None,
                    outputs,
                    rows: count,
                }
            };
            let broadcasts = if streamed {
                Vec::new()
            } else {
                let x = (self.offset(source), columns * 4);
                [x].into_iter()
                    .chain(residual.map(|r| (self.offset(r), total * 4)))
                    .collect()
            };
            Operation {
                tasks: pass.iter().map(task).collect(),
                broadcasts,
            }
        };
        // Many tokens take steps of columns: those of `x`, padded to 8 tokens
        // from the second word of their rows, and of the weights.
        // A core and its partner take `padded` tokens each, the partner
        // those past the core's, if it gets some. `x` and the residual
        // stream for both, or twice for a core alone.
        // Steps of the columns of all parts.
        let all_steps = (linear.passes.iter())
            .map(|p| p[0].steps.0 + p[0].steps.1)
            .max()
            .unwrap_or(0);
        // Where the copy of an image is, if placed: not yet when the
        // lowering only finds what the host makes, see
        // [`Lowerer::place_halves`].
        let copy = |value: NodeId| self.lowerer.images[&value].1.map_or(0, |half| half.offset);
        // An image that windows take, which the output goes to in `bf16`.
        let image = linear.image.map(|image| (image, copy(image.value)));
        let steps = |first_token: usize, count: usize, pass: &[Share], base: usize| {
            let (padded, halves) = group_tokens(count);
            let quads = padded / 4;
            let shape = GemmShape::new(self.lowerer.arch, dtype);
            // Parts of the columns past the first add to what it wrote.
            let (first_step, steps) = pass[0].steps;
            let (routine, residual) = match first_step {
                0 => (routine, residual.map(|r| self.offset(r))),
                _ => (Routine::Add, Some(self.destination(results[0].2))),
            };
            let last = first_step + steps == all_steps;
            let routine = if last { relu(routine) } else { routine };
            let kind = core::weight_kind(dtype);
            // Native `bf16` tensors or shadow copies in `bf16` that `x` comes
            // from or the output goes to, and the bytes of their values.
            let half = |id: NodeId| self.lowerer.halves.get(&id).map(|h| h.offset);
            let x_bf16 = linear.windows.is_some() || graph.node(source).ty.dtype == DType::BF16;
            let out_bf16 = image.is_some() || graph.node(results[0].2).ty.dtype == DType::BF16;
            let x_half = (!x_bf16)
                .then(|| half(x))
                .flatten()
                .filter(|_| !shape.slices);
            let out_half = (!out_bf16)
                .then(|| match linear.end {
                    End::Glu(mul, _) => half(mul),
                    _ => None,
                })
                .flatten();
            let x_size = if x_bf16 || x_half.is_some() { 2 } else { 4 };
            let out_size = if out_bf16 || out_half.is_some() { 2 } else { 4 };
            let flags = ((x_bf16 || x_half.is_some()) as u32 * core::gemm::X_BF16)
                | ((out_bf16 || out_half.is_some()) as u32 * core::gemm::OUTPUT_BF16);
            let task = |share: &Share| {
                let units = share.units;
                let address =
                    core::gemm_output(shape, padded, units, blocks, residual.is_some()).unwrap();
                let (start, row) = (share.first * core::BLOCK, units * core::BLOCK * 4);
                // The output over the products: units apart, tokens together.
                let block = padded * core::BLOCK * 4;
                let unit = core::BLOCK * out_size;
                let (token, apart) = match residual {
                    Some(_) => (row, None),
                    None => (unit, (units > 1).then_some((blocks * block / 4, unit / 4))),
                };
                let mut inputs = Vec::new();
                if let Some((weight, _)) = norm {
                    inputs.push(input(ARG_POOL, self.offset(weight), columns * 2));
                }
                // The first part of the columns takes the bias.
                let bias = linear.bias.filter(|_| first_step == 0);
                let bias_chunks = bias.map_or(0, |_| core::chunks(row));
                if let Some((_, vector)) = bias {
                    assert!(row <= core::gemm::BIAS_COLUMNS * 4, "Bias past its room");
                    inputs.push(input(ARG_POOL, self.offset(vector) + start * 4, row));
                }
                if let Some(residual) = residual {
                    let offset = residual + (first_token * total + start) * 4;
                    inputs.push(Input {
                        rows: Some((row, total * 4, count)),
                        ..input(ARG_POOL, offset, 2 * padded * row)
                    });
                }
                let x_row = shape.step * x_size;
                let n_blocks = units * blocks;
                let scales = core::gemm_scales(kind, n_blocks);
                let step = (scales + n_blocks) * core::CHUNK_BYTES;
                let x = x_half.unwrap_or(self.offset(source))
                    + (first_token * columns + first_step * shape.step) * x_size;
                let block_bytes = core::block_bytes(dtype, columns);
                let weights_input = if unified_bf16(dtype, block_bytes) {
                    Input {
                        rows: (n_blocks > 1).then_some((core::CHUNK_BYTES, block_bytes, n_blocks)),
                        repeat: Some((core::CHUNK_BYTES, steps)),
                        ..input(ARG_WEIGHTS, share.weights.0, n_blocks * core::CHUNK_BYTES)
                    }
                } else {
                    Input {
                        repeat: Some((step, steps)),
                        ..input(ARG_WEIGHTS, share.weights.0, step)
                    }
                };
                let x_input = match linear.windows {
                    Some(windows) => {
                        let image = self.lowerer.images[&windows.image.value].0;
                        let at = copy(windows.image.value);
                        let lines = linear.lines.unwrap();
                        let tokens = (first_token, count, 2 * padded);
                        let steps = (first_step, steps);
                        windows_input(&windows, &image, lines, at, shape.step, tokens, steps)
                    }
                    None => Input {
                        rows: Some((x_row, columns * x_size, count)),
                        repeat: Some((x_row, steps)),
                        ..input(ARG_POOL, x, 2 * padded * x_row)
                    },
                };
                inputs.extend([x_input, weights_input]);
                let mut command = vec![
                    command::GEMM,
                    steps as u32,
                    quads as u32,
                    core::chunks(padded * x_row) as u32,
                    (units * blocks) as u32,
                    token as u32,
                    blocks as u32,
                    units as u32,
                    self.lowerer.routines[routine as usize],
                    kind,
                    residual.map_or(0, |_| core::chunks(padded * row)) as u32,
                    core::local(address),
                ];
                command.extend(norm.map_or([0; 3], |(_, words)| words));
                command.push(flags | (bias_chunks as u32) << core::gemm::BIAS_SHIFT);
                let end = start + units * core::BLOCK;
                // Rows of an image go to its pixels, past the zeros: in
                // lines, unless they are a piece of one.
                let lines = image.and_then(|(image, _)| {
                    let w = image.shape[2];
                    (first_token % w + count > w).then_some((w, image.line()))
                });
                let row_at = |at: usize, rows: usize| match image {
                    Some((image, half)) => {
                        let [_, h, w, _] = image.shape;
                        let (n, y, x) =
                            (first_token / (h * w), first_token / w % h, first_token % w);
                        let [py, px] = image.padding;
                        half + image.at(n, [y + py, x + px])
                    }
                    None => at + first_token * rows * out_size,
                };
                let outputs = (results.iter())
                    .filter_map(|&(row, rows, node)| {
                        let (a, b) = (start.max(row), end.min(row + rows));
                        let at = row_at(out_half.unwrap_or(self.destination(node)), rows);
                        let offset = at + (a - row) * out_size;
                        (a < b).then(|| (offset, (b - a) * out_size / 4, rows * out_size))
                    })
                    .collect();
                Task {
                    core: base + share.core,
                    command,
                    inputs,
                    local: address,
                    apart,
                    partner: (halves == 2).then_some(padded),
                    lines,
                    outputs,
                    rows: count,
                }
            };
            pass.iter().map(task).collect::<Vec<_>>()
        };
        // Groups of tokens a pass at a time, each on its half of the cores
        // if they split; parts of the columns in turn, so that what one adds
        // to is long written.
        let groups = &linear.groups;
        let parts = linear.passes.chunk_by(|a, b| a[0].steps == b[0].steps);
        let operation = |groups: &[(usize, usize)], pass: &[Share]| match gemm(tokens, dtype) {
            true => Operation {
                tasks: (groups.iter().enumerate())
                    .flat_map(|(i, &(first, count))| steps(first, count, pass, i * CORES / 2))
                    .collect(),
                broadcasts: Vec::new(),
            },
            false => operation(groups[0].0, groups[0].1, pass),
        };
        let groups = || groups.chunks(linear.split);
        (parts.flat_map(|passes| groups().flat_map(move |g| passes.iter().map(move |p| (g, p)))))
            .map(|(groups, pass)| operation(groups, pass))
            .collect()
    }

    /// Operations of a node on its own, if the NPU takes it.
    fn node(&self, id: NodeId) -> Option<Vec<Operation>> {
        let graph = self.graph;
        let node = graph.node(id);
        let y = self.offset(id);
        let offset = |i: usize| self.offset(node.inputs[i]);
        let routines = &self.lowerer.routines;
        match node.op {
            Op::Add
            | Op::Mul
            | Op::Unary(Unary::Silu)
            | Op::Unary(Unary::Relu)
            | Op::Unary(Unary::GeluTanh)
                if match node.op {
                    Op::Unary(Unary::GeluTanh) => takes_gelu(self.lowerer.arch, graph, id),
                    _ => takes_map(graph, id),
                }
                .is_ok() =>
            {
                let count = node.ty.num_elements();
                let routine = match node.op {
                    Op::Add => Routine::Add,
                    Op::Mul => Routine::Mul,
                    Op::Unary(Unary::Silu) => Routine::Silu,
                    Op::Unary(Unary::Relu) => Routine::Relu,
                    _ => Routine::Gelu,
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
                            apart: None,
                            partner: None,
                            lines: None,
                            outputs: vec![(y + piece + start, vectors * 16, 0)],
                            rows: 1,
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
            Op::RmsNorm { eps } if takes_norm_alone(graph, id).is_ok() => {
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
                        apart: None,
                        partner: None,
                        lines: None,
                        outputs: vec![(y + row * bytes, length, 0)],
                        rows: 1,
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
            Op::LayerNorm { eps } if takes_layer_norm(self.lowerer.arch, graph, id).is_ok() => {
                let length = graph.node(node.inputs[1]).ty.num_elements();
                let (rows, bytes) = (node.ty.num_elements() / length, length * 4);
                let padded = core::chunks(bytes) * core::CHUNK_BYTES;
                let task = |core: usize, row: usize| {
                    let mut command = vec![
                        command::LAYER_NORM,
                        input_address(0, core * bytes),
                        core::chunks(2 * padded) as u32,
                        (length / 16) as u32,
                    ];
                    // The mean's settings: those of a norm with no `eps`.
                    command.extend(norm_words(length, 0.0));
                    command.extend(norm_words(length, eps));
                    command.push(core::local(memory::X) + padded as u32);
                    Task {
                        core,
                        command,
                        inputs: [1, 2].map(|i| input(ARG_POOL, offset(i), padded)).into(),
                        local: memory::Y,
                        apart: None,
                        partner: None,
                        lines: None,
                        outputs: vec![(y + row * bytes, length, 0)],
                        rows: 1,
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
                let ids = self.lowerer.together.get(&id).cloned();
                Some(vec![self.ropes(&ids.unwrap_or(vec![id]))])
            }
            Op::Attention { .. } if self.lowerer.attention.contains(&id) => {
                Some(self.attention(id))
            }
            Op::Attention { .. } if self.lowerer.full_attention.contains(&id) => {
                Some(self.full_attention(id))
            }
            _ => None,
        }
    }

    /// Rope nodes in one operation, each on cores in proportion to its
    /// heads, at least one, and from a buffer of input of its own.
    fn ropes(&self, ids: &[NodeId]) -> Operation {
        let heads = |id: NodeId| self.graph.node(id).ty.shape[1];
        let total: usize = ids.iter().map(|&id| heads(id)).sum();
        let mut cores: Vec<usize> = (ids.iter())
            .map(|&id| (heads(id) * CORES / total).max(1))
            .collect();
        while cores.iter().sum::<usize>() > CORES {
            *cores.iter_mut().max().unwrap() -= 1;
        }
        let (mut tasks, mut broadcasts, mut base) = (Vec::new(), Vec::new(), 0);
        for (i, (&id, &count)) in ids.iter().zip(&cores).enumerate() {
            let node = self.graph.node(id);
            let dim = node.ty.shape[2];
            let (table, head) = (self.lowerer.ropes[&id], dim * 4);
            let y = self.destination(id);
            tasks.extend(parts(heads(id), count).map(|(core, first, heads)| Task {
                core: base + core,
                command: vec![
                    command::ROPE,
                    heads as u32,
                    (dim / 32) as u32,
                    input_address(i, first * head),
                    core::chunks(head) as u32,
                    (head / 2) as u32,
                ],
                inputs: vec![input(ARG_POOL, table, head)],
                local: memory::Y,
                apart: None,
                partner: None,
                lines: None,
                outputs: vec![(y + first * head, heads * dim, 0)],
                rows: 1,
            }));
            broadcasts.push((self.offset(node.inputs[0]), heads(id) * head));
            base += count;
        }
        Operation { tasks, broadcasts }
    }

    /// Attention over all rows: a task of a core and its partner for each
    /// 128 rows of `q` of a head, with the rows of `k` and `v` of its head
    /// by blocks, each of `k` then of `v`. The core takes the first half of
    /// the tiles of 4 rows, the partner the rest; unpaired, the partner
    /// takes 64 rows alone.
    fn full_attention(&self, id: NodeId) -> Vec<Operation> {
        let node = self.graph.node(id);
        let [q, k, v] = [0, 1, 2].map(|i| node.inputs[i]);
        let (&[tokens, hq, d], &[rows, hkv, _]) = (
            &self.graph.node(q).ty.shape[..],
            &self.graph.node(k).ty.shape[..],
        ) else {
            unreachable!()
        };
        let pairs = 1 + self.lowerer.paired as usize;
        let (row, block, most) = (d * 4, core::KEY_BLOCK, 4 * pairs * core::QUERY_TILES);
        let blocks = rows.div_ceil(block);
        let last = (rows - (blocks - 1) * block) / 4;
        let mut command = vec![command::FULL_ATTENTION, 0, blocks as u32, last as u32];
        command.extend(core::full_constants());
        let task = |core: usize, (head, first): (usize, usize)| {
            let count = most.min(tokens - first);
            let at = |id: NodeId| self.offset(id) + (first * hq + head) * row;
            let keys = |state: NodeId| Input {
                arg: ARG_POOL,
                offset: self.offset(state) + head / (hq / hkv) * row,
                bytes: block * row,
                rows: Some((row, hkv * row, block)),
                repeat: Some((block * hkv * row, blocks)),
                lines: None,
            };
            let mut command = command.clone();
            let (tiles, mine) = (count / 4, count / 8 * self.lowerer.paired as usize);
            command[1] = (tiles | mine << 16) as u32;
            Task {
                core,
                command,
                inputs: vec![
                    Input {
                        arg: ARG_POOL,
                        offset: at(q),
                        bytes: count * row,
                        rows: Some((row, hq * row, count)),
                        repeat: None,
                        lines: None,
                    },
                    keys(k),
                    keys(v),
                ],
                local: core::full::QUERIES,
                apart: None,
                partner: Some(4 * mine),
                lines: None,
                outputs: vec![(at(id), d, hq * row)],
                rows: count,
            }
        };
        let shares: Vec<(usize, usize)> = (0..tokens)
            .step_by(most)
            .flat_map(|first| (0..hq).map(move |head| (head, first)))
            .collect();
        // Heads of the same rows go down in a run.
        let together = CORES.min(WRITTEN_RUNS * hq);
        let operations = shares.chunks(together).map(|shares| Operation {
            tasks: shares
                .iter()
                .enumerate()
                .map(|(core, &share)| task(core, share))
                .collect(),
            broadcasts: Vec::new(),
        });
        operations.collect()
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
        let vectors = attention_vectors(length);
        let rows = length.next_multiple_of(core::CHUNK_BYTES / row);
        let (scale, stride) = (1.0 / (d as f32).sqrt(), vectors * 64);
        let task = |core: usize, head: usize| {
            let rows_of = |state: NodeId| Input {
                arg: ARG_POOL,
                offset: self.offset(state) + head * row,
                bytes: rows * row,
                rows: Some((row, hkv * row, rows)),
                repeat: None,
                lines: None,
            };
            Task {
                core,
                command: [
                    command::ATTENTION,
                    group as u32,
                    core::chunks(rows * row) as u32,
                    vectors as u32,
                    (vectors * 16 - length) as u32,
                    stride as u32,
                    scale.to_bits(),
                ]
                .into_iter()
                .chain((0..4).map(|i| input_address(0, (head * group + i % group) * row)))
                .chain(
                    (0..4).map(|i| core::local(core::memory::SCORES) + (i % group * stride) as u32),
                )
                .collect(),
                inputs: vec![rows_of(k), rows_of(v)],
                local: memory::Y,
                apart: None,
                partner: Some(0),
                lines: None,
                outputs: vec![(self.offset(id) + head * group * row, group * d, 0)],
                rows: 1,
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
        let lowerer = Lowerer::new(
            &g,
            1 << 30,
            &mut WeightPool::default(),
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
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
        // norm, q k v with their ropes, write k v, attention, o add, norm,
        // gate up silu mul, down add
        assert_eq!(kinds, "-n------nn--n---n-");
        let attention = g.node(a).inputs[0];
        assert_eq!(dynamic, [qkv, attention]);

        // Every core reads all of its input, at any position.
        for position in [0, 5, 8, 63] {
            for id in 0..g.nodes().len() as NodeId {
                let Lowered::Npu(operations) = lowerer.lower(&g, &offsets, id, &|_| position)
                else {
                    continue;
                };
                for task in operations.iter().flat_map(|o| &o.tasks) {
                    let streamed: usize = task.inputs.iter().map(|i| i.streamed()).sum();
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
        // Heads of 64 rows, two a core: 9 of q, then 3 of k from the fifth
        // core, by their ropes; 12 units of v on the last two.
        let qkv = lowered(qkv);
        let tasks = &qkv[0].tasks;
        let flags = |t: &Task| t.command[core::matrix::FLAGS as usize] & core::matrix::ROPE;
        assert!(
            tasks[..6]
                .iter()
                .all(|t| t.command[10] == 8 && flags(t) != 0)
        );
        assert_eq!(tasks[4].outputs[1], (cache(k_cache), 64, 192 * 4));
        assert_eq!((tasks[7].command[10], flags(&tasks[7])), (6, 0));
        assert_eq!(tasks[7].outputs, [(cache(v_cache) + 96 * 4, 96, row)]);
        let size = (576 + 192 + 192 + 576 + 2 * 1536 + 1536) * 576 * 2;
        assert_eq!(lowerer.weights_size, size);

        // Exposing a pre-write key/value node as a graph output prevents
        // absorbing its Write into the producer.
        let mut g2 = g.clone();
        let roped_k = g2.node(k).inputs[1];
        let outputs: Vec<NodeId> = g2.outputs().iter().copied().chain([roped_k]).collect();
        g2.set_outputs(&outputs);
        let lowerer2 = Lowerer::new(
            &g2,
            1 << 30,
            &mut WeightPool::default(),
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
        assert!(lowerer2.writes.is_empty());

        // Prefill (GEMM) and decode (MATRIX) sharing BF16 weights occupy
        // exactly 1x weight memory in one `WeightPool`.
        let layer_graph = |tokens: usize, dtype: DType| {
            let mut g = Graph::new();
            let matrix = |g: &mut Graph, name: &str, rows, cols| {
                g.parameter(name, TensorType::new(&[rows, cols], dtype))
            };
            let x = g.input("x", TensorType::f32(&[tokens, 576]));
            let n = g.parameter("n", TensorType::new(&[576], DType::BF16));
            let h = g.rms_norm(x, n, 1e-5);
            let [q, k, v] = [("q", 576), ("k", 192), ("v", 192)].map(|(name, rows)| {
                let w = matrix(&mut g, name, rows, 576);
                g.matmul_bt(h, w)
            });
            let wo = matrix(&mut g, "o", 576, 576);
            let o = g.matmul_bt(q, wo);
            let x = g.add(x, o);
            let wg = matrix(&mut g, "gate", 1536, 576);
            let wu = matrix(&mut g, "up", 1536, 576);
            let wd = matrix(&mut g, "down", 576, 1536);
            let gate = g.matmul_bt(x, wg);
            let gate = g.unary(Unary::Silu, gate);
            let up = g.matmul_bt(x, wu);
            let m = g.mul(gate, up);
            let down = g.matmul_bt(m, wd);
            let y = g.add(x, down);
            g.set_outputs(&[y, k, v]);
            g
        };
        let mut pool = WeightPool::default();
        let prefill = layer_graph(64, DType::BF16);
        let decode = layer_graph(1, DType::BF16);
        let l_pre = Lowerer::new(
            &prefill,
            1 << 30,
            &mut pool,
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
        let after_pre = pool.size;
        let l_dec = Lowerer::new(
            &decode,
            1 << 30,
            &mut pool,
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
        assert_eq!(after_pre, size);
        assert_eq!(pool.size, size, "decode must reuse prefill's BF16 weights");
        assert!(
            l_dec.placements.is_empty(),
            "decode must not re-pack BF16 weights"
        );
        for (graph, lowerer) in [(&prefill, &l_pre), (&decode, &l_dec)] {
            let (offsets, _) = crate::session::layout(graph, &[]);
            for id in 0..graph.nodes().len() as NodeId {
                if let Lowered::Npu(ops) = lowerer.lower(graph, &offsets, id, &|_| 0) {
                    for task in ops.iter().flat_map(|o| &o.tasks) {
                        for input in &task.inputs {
                            if input.arg == ARG_WEIGHTS {
                                let (off, len) = input.span();
                                assert!(off + len <= pool.size);
                            }
                        }
                    }
                }
            }
        }

        // Two Q8 MATRIX entries (e.g. lm_head in prefill + decode) also share
        // their packed weights with zero duplication.
        let mut q8_pool = WeightPool::default();
        let q8_a = layer_graph(1, DType::Q8);
        let q8_b = layer_graph(1, DType::Q8);
        Lowerer::new(
            &q8_a,
            1 << 30,
            &mut q8_pool,
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
        let after_a = q8_pool.size;
        let l_b = Lowerer::new(
            &q8_b,
            1 << 30,
            &mut q8_pool,
            &[0; 5],
            Arch::Aie2,
            HashSet::new(),
            HashMap::new(),
        );
        assert_eq!(q8_pool.size, after_a);
        assert!(l_b.placements.is_empty());
    }
}
