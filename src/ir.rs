//! Operation-based IR: a model is a graph of tensor operations.
//!
//! Shapes are static. Activations and states are floating-point (`f32`,
//! `bf16`, or `f16`); parameters keep the type they are stored in, so that a
//! backend can consume `bf16`, `f16`, or quantized weights directly.
//! Values that outlive a run, like a KV cache, are [`Op::State`] nodes,
//! updated through [`Op::Write`].

use std::{collections::HashSet, fmt};

pub type NodeId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    F16,
    /// 8-bit integers, times an `f32` scale per row: the scales, then the
    /// integers row by row. See [`quantize_q8`].
    Q8,
    /// 4-bit unsigned integers in blocks of [`Q4_BLOCK`] columns, each block
    /// with a `bf16` scale and a zero point: `w = scale * (q - zero)`. The
    /// scales row by row, then the zero points, a byte each, then the
    /// integers row by row, two to a byte, the low nibble first. See
    /// [`quantize_q4`].
    Q4,
    /// 4-bit indices into a palette of [`P4_PALETTE`] `bf16` values that the
    /// tensor shares, times an `f32` scale per row: the palette, the scales,
    /// then the indices row by row, two to a byte, the low nibble first. See
    /// [`quantize_p4`](crate::quantize_p4).
    P4,
    U32,
}

/// Columns of a block of [`DType::Q4`].
pub const Q4_BLOCK: usize = 32;

/// Values of the palette of [`DType::P4`].
pub const P4_PALETTE: usize = 16;

impl DType {
    /// Bytes of an element, scales aside.
    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::Q8 | Self::Q4 | Self::P4 => 1,
        }
    }

    /// Whether values of this type are floating-point activations (`f32`,
    /// `bf16`, or `f16`).
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16)
    }
}

/// Rows of `columns` values as [`DType::Q8`], each scaled to the range of
/// `i8` by its largest magnitude. Panics unless the rows are whole.
pub fn quantize_q8(values: &[f32], columns: usize) -> Vec<u8> {
    assert!(
        columns > 0 && values.len().is_multiple_of(columns),
        "{} values are not rows of {columns}",
        values.len()
    );
    let rows = values.chunks_exact(columns);
    let largest = |row: &[f32]| row.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scales: Vec<f32> = rows.clone().map(|row| largest(row) / 127.0).collect();
    let mut bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    for (row, &scale) in rows.zip(&scales) {
        let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        bytes.extend(row.iter().map(|v| (v * inverse).round() as i8 as u8));
    }
    bytes
}

/// Rows of `columns` values as [`DType::Q4`]: each block of [`Q4_BLOCK`]
/// spread over the 16 integers from its least to its greatest, which zero
/// stays in reach of.
pub fn quantize_q4(values: &[f32], columns: usize) -> Vec<u8> {
    assert!(columns.is_multiple_of(Q4_BLOCK), "{columns} columns");
    assert!(
        columns > 0 && values.len().is_multiple_of(columns),
        "{} values are not rows of {columns}",
        values.len()
    );
    let mut scales = Vec::new();
    let mut zeros = Vec::new();
    let mut integers = Vec::new();
    for block in values.as_chunks::<Q4_BLOCK>().0 {
        let low = block.iter().fold(0f32, |m, &v| m.min(v));
        let high = block.iter().fold(0f32, |m, &v| m.max(v));
        let scale = Bf16::from_f32((high - low) / 15.0);
        let s = scale.to_f32();
        let zero = if s > 0.0 {
            (-low / s).round().clamp(0.0, 15.0)
        } else {
            0.0
        };
        scales.extend(scale.0.to_le_bytes());
        zeros.push(zero as u8);
        let quantize = |v: f32| match s > 0.0 {
            true => (v / s + zero).round().clamp(0.0, 15.0) as u8,
            false => zero as u8,
        };
        let pairs = block.as_chunks::<2>().0.iter();
        integers.extend(pairs.map(|p| quantize(p[0]) | quantize(p[1]) << 4));
    }
    scales.extend(zeros);
    scales.extend(integers);
    scales
}

/// The values of rows `rows` of a [`DType::Q4`] tensor of `columns`, into
/// `out`.
pub fn dequantize_q4(data: &[u8], columns: usize, rows: std::ops::Range<usize>, out: &mut [f32]) {
    let (scales, zeros, integers) = q4_parts(data, columns);
    // A block at a time: its scale and zero, then its pairs of values.
    let blocks = columns / Q4_BLOCK;
    let (first, count) = (rows.start * blocks, rows.len() * blocks);
    let out = out[..count * Q4_BLOCK].as_chunks_mut::<Q4_BLOCK>().0;
    let blocks = scales[first..][..count].iter().zip(&zeros[first..]);
    for ((out, (&scale, &zero)), integers) in out.iter_mut().zip(blocks).zip(&integers[first..]) {
        let (scale, zero) = (Bf16(u16::from_le_bytes(scale)).to_f32(), zero as f32);
        for (pair, &byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(integers) {
            pair[0] = scale * ((byte & 15) as f32 - zero);
            pair[1] = scale * ((byte >> 4) as f32 - zero);
        }
    }
}

/// The scales, zeros and integers of blocks of a [`DType::Q4`] tensor.
pub(crate) type Q4Blocks<'a> = (&'a [[u8; 2]], &'a [u8], &'a [[u8; Q4_BLOCK / 2]]);

/// The blocks of a [`DType::Q4`] tensor of `columns`, in the order of its
/// rows.
pub(crate) fn q4_parts(data: &[u8], columns: usize) -> Q4Blocks<'_> {
    let blocks = columns / Q4_BLOCK;
    let total = data.len() / (blocks * 3 + columns / 2);
    let (scales, rest) = data.split_at(total * blocks * 2);
    let (zeros, integers) = rest.split_at(total * blocks);
    (scales.as_chunks().0, zeros, integers.as_chunks().0)
}

/// A `bfloat16`: the upper half of an `f32`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    /// Rounds to nearest even.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let round = 0x7FFF + ((bits >> 16) & 1);
        Self((bits.wrapping_add(round) >> 16) as u16)
    }

    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// An IEEE 754 binary16 (`float16`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct F16(pub u16);

impl F16 {
    /// Rounds to nearest even, producing subnormals or infinities as needed.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let abs = bits & 0x7fff_ffff;
        if abs >= 0x7f80_0000 {
            return Self(sign | 0x7c00 | if abs > 0x7f80_0000 { 0x200 } else { 0 });
        }
        let exponent = (abs >> 23) as i32 - 127 + 15;
        if exponent >= 31 {
            return Self(sign | 0x7c00);
        }
        if exponent <= 0 {
            if exponent < -10 {
                return Self(sign);
            }
            let m = (abs & 0x7f_ffff) | 0x80_0000;
            let shift = (14 - exponent) as u32;
            let half = 1 << (shift - 1);
            let rest = m & ((1 << shift) - 1);
            let mut h = m >> shift;
            if rest > half || (rest == half && h & 1 == 1) {
                h += 1;
            }
            return Self(sign | h as u16);
        }
        let rounded = abs + 0xfff + ((abs >> 13) & 1);
        let h = (rounded >> 13) as i32 - (112 << 10);
        Self(sign | h.min(0x7c00) as u16)
    }

    pub fn to_f32(self) -> f32 {
        let sign = ((self.0 & 0x8000) as u32) << 16;
        let exponent = ((self.0 >> 10) & 0x1F) as u32;
        let mantissa = (self.0 & 0x3FF) as u32;
        let magnitude = match exponent {
            0 => (mantissa as f32 * 5.9604645e-8).to_bits(),
            0x1F => 0x7F80_0000 | (mantissa << 13),
            _ => ((exponent + 112) << 23) | (mantissa << 13),
        };
        f32::from_bits(sign | magnitude)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for super::Bf16 {}
    impl Sealed for super::F16 {}
    impl Sealed for u32 {}
}

/// A Rust type that tensor data can be read and written as: only those of
/// this crate, whose layout is of their [`DType`].
///
/// ```compile_fail
/// #[derive(Clone, Copy)]
/// struct Wide(f64);
/// impl npu::Element for Wide {
///     const DTYPE: npu::DType = npu::DType::F32;
/// }
/// ```
pub trait Element: Copy + 'static + sealed::Sealed {
    const DTYPE: DType;
}

impl Element for f32 {
    const DTYPE: DType = DType::F32;
}
impl Element for Bf16 {
    const DTYPE: DType = DType::BF16;
}
impl Element for F16 {
    const DTYPE: DType = DType::F16;
}
impl Element for u32 {
    const DTYPE: DType = DType::U32;
}

/// Functions of each value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Neg,
    Abs,
    Exp,
    Log,
    /// `1 / x`.
    Recip,
    Sqrt,
    /// `1 / sqrt(x)`.
    Rsqrt,
    Erf,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    /// `max(x, 0)`.
    Relu,
    /// `x * sigmoid(x)`.
    Silu,
    /// `x * (1 + erf(x / sqrt(2))) / 2`.
    Gelu,
    /// GELU in the tanh form: `x * sigmoid(2 sqrt(2 / pi) (x + 0.044715 x^3))`.
    GeluTanh,
}

/// Reductions of the last axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduce {
    Sum,
    Max,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorType {
    pub fn new(shape: &[usize], dtype: DType) -> Self {
        Self {
            shape: shape.to_vec(),
            dtype,
        }
    }

    pub fn f32(shape: &[usize]) -> Self {
        Self::new(shape, DType::F32)
    }

    pub fn bf16(shape: &[usize]) -> Self {
        Self::new(shape, DType::BF16)
    }

    pub fn f16(shape: &[usize]) -> Self {
        Self::new(shape, DType::F16)
    }

    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Bytes of the tensor, scales included.
    pub fn size(&self) -> usize {
        let scales = match self.dtype {
            DType::Q8 => self.num_elements() / self.shape.last().unwrap_or(&1) * 4,
            DType::Q4 => return self.num_elements() / Q4_BLOCK * 3 + self.num_elements() / 2,
            DType::P4 => {
                let rows = self.num_elements() / self.shape.last().unwrap_or(&1);
                return 2 * P4_PALETTE + 4 * rows + self.num_elements() / 2;
            }
            _ => 0,
        };
        self.num_elements() * self.dtype.size() + scales
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}{:?}", self.dtype, self.shape)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// Data provided for every run.
    Input {
        name: String,
    },
    /// Weights, bound once.
    Parameter {
        name: String,
    },
    /// Persistent, zero-initialized tensor that keeps its value between runs.
    State {
        name: String,
    },
    /// Values fixed with the graph, as little-endian bytes.
    Constant {
        data: Vec<u8>,
    },
    /// Same data, different shape.
    Reshape,
    /// Converts floating-point elements to the node's [`DType`].
    Cast,
    /// `x` repeated along its axes of 1 to a shape of the same rank.
    Broadcast,
    /// The axes of `x` in another order: axis `i` of the result is axis
    /// `perm[i]` of `x`.
    Permute {
        perm: Vec<usize>,
    },
    /// Inputs of the same shape but along `axis`, joined along it.
    Concat {
        axis: usize,
    },
    /// Part of `x` along `axis`, from `start`, as long as the result is.
    Slice {
        axis: usize,
        start: usize,
    },
    /// Rows of `table [V, D]` at `ids [N]`, giving `[N, D]`.
    Gather,
    /// `a [.., M, K]` times `b [.., K, N]`, or `b [.., N, K]` transposed, at
    /// each index of the leading axes, which the two share.
    MatMul {
        transpose_b: bool,
    },
    /// `a + b`, where `b` has the shape of `a` or of its last dimensions,
    /// repeated: a bias.
    Add,
    /// `a * b`, shaped as for [`Op::Add`].
    Mul,
    Unary(Unary),
    /// `x * scale + offset`.
    Affine {
        scale: f32,
        offset: f32,
    },
    /// The last axis of `x` reduced to one value.
    Reduce(Reduce),
    /// `x [.., D]` normalized by its root mean square, scaled by `weight [D]`.
    RmsNorm {
        eps: f32,
    },
    /// `x [.., D]` less its mean, divided by its standard deviation, scaled
    /// by `weight [D]` and offset by `bias [D]`.
    LayerNorm {
        eps: f32,
    },
    /// Windows of `x [N, H, W, C]`, channels last, for a convolution over
    /// `H` and `W`: row `(n, i, j)` of the result `[N OH OW, KH KW C]`
    /// holds the pixels of `x` from `(stride[0] i, stride[1] j) - padding`,
    /// a row of the window after another, zeros past the edges. `OH` and
    /// `OW` are as [`Op::Conv`] gives them. A convolution is then a matrix
    /// product, by weights `[O, KH, KW, C]`.
    Im2col {
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    /// Rotary position embedding of `x [T, H, D]` in the "rotate half" form,
    /// for positions `pos[0] + t`.
    Rope {
        theta: f32,
    },
    /// Stores `value [T, ..]` into rows `pos[0]..` of `state [S, ..]`.
    /// The result is the updated state.
    Write,
    /// Attention of `q [T, Hq, D]` over `k, v [S, Hkv, D]`, with scores
    /// scaled by `1 / sqrt(D)`. Heads are grouped when `Hkv < Hq`. Query `t`
    /// sees every row, or if `causal`, rows `0..=pos[0] + t`, with `pos` the
    /// fourth input: of those, the last `window` alone, unless it is 0.
    Attention {
        causal: bool,
        window: usize,
    },
    /// Convolution of `x [N, C, H, W]` by `w [O, C / groups, KH, KW]`: output
    /// channel `o` reads the input channels of group `o / (O / groups)`. The
    /// result is `[N, O, (H + 2 padding - KH) / stride + 1, ..]`.
    Conv {
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
    },
    /// Maxima of the windows of `x [N, C, H, W]`, placed as [`Op::Conv`]
    /// places them. Padding is never the maximum.
    MaxPool {
        window: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
}

impl Op {
    /// Whether running the operation does anything, unlike storage and
    /// reshapes.
    pub fn computes(&self) -> bool {
        !matches!(
            *self,
            Self::Input { .. }
                | Self::Parameter { .. }
                | Self::State { .. }
                | Self::Constant { .. }
                | Self::Reshape
        )
    }

    /// The input whose storage this operation's result shares, if any.
    pub fn alias(&self) -> Option<usize> {
        match *self {
            Self::Reshape | Self::Write => Some(0),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<NodeId>,
    pub ty: TensorType,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    outputs: Vec<NodeId>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    pub fn set_outputs(&mut self, outputs: &[NodeId]) {
        self.outputs = outputs.to_vec();
    }

    /// Root node whose storage `id` aliases (following [`Op::alias`]).
    pub(crate) fn storage(&self, mut id: NodeId) -> NodeId {
        while let Some(input) = self.node(id).op.alias() {
            id = self.node(id).inputs[input];
        }
        id
    }

    /// Consumers of each node, in node order.
    pub(crate) fn users(&self) -> Vec<Vec<NodeId>> {
        let mut users = vec![Vec::new(); self.nodes.len()];
        for (id, node) in self.nodes.iter().enumerate() {
            for &input in &node.inputs {
                users[input as usize].push(id as NodeId);
            }
        }
        users
    }

    /// Checks structural, type, and shape invariants of the graph.
    pub fn validate(&self) -> Result<(), String> {
        let count = self.nodes.len();
        let mut names = HashSet::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let id = index as NodeId;
            let err = |msg: String| Err(format!("node %{id}: {msg}"));
            let shape = &node.ty.shape[..];
            if shape.contains(&0) {
                return err(format!("zero dimension in shape {shape:?}"));
            }
            if node.ty.dtype == DType::Q8 && shape.is_empty() {
                return err("Q8 tensor cannot be scalar".into());
            }
            if node.ty.dtype == DType::Q4
                && shape.last().is_none_or(|&d| !d.is_multiple_of(Q4_BLOCK))
            {
                return err(format!(
                    "Q4 last dimension must be a multiple of {Q4_BLOCK}, got {shape:?}"
                ));
            }
            if node.ty.dtype == DType::P4 && shape.last().is_none_or(|&d| !d.is_multiple_of(2)) {
                return err(format!("P4 last dimension must be even, got {shape:?}"));
            }
            for &input in &node.inputs {
                if input as usize >= index {
                    return err(format!("input %{input} is out of topological order"));
                }
            }
            let expect = |n: usize| {
                if node.inputs.len() == n {
                    Ok(())
                } else {
                    err(format!("expected {n} inputs, got {}", node.inputs.len()))
                }
            };
            let check_pos = |pos: NodeId| {
                let ty = self.ty(pos);
                if ty.dtype != DType::U32 || ty.num_elements() == 0 {
                    err(format!("position %{pos} must be non-empty U32, got {ty}"))
                } else {
                    Ok(())
                }
            };
            let check_window = |side: usize, size: usize, stride: usize, pad: usize| {
                if size == 0 || stride == 0 || size > side + 2 * pad {
                    Err(format!(
                        "node %{id}: invalid window {size} stride {stride} padding {pad} for side {side}"
                    ))
                } else {
                    Ok((side + 2 * pad - size) / stride + 1)
                }
            };
            match node.op {
                Op::Input { ref name } | Op::Parameter { ref name } | Op::State { ref name } => {
                    expect(0)?;
                    if !names.insert(name.as_str()) {
                        return err(format!("duplicate name '{name}'"));
                    }
                }
                Op::Constant { ref data } => {
                    expect(0)?;
                    if data.len() != node.ty.size() {
                        return err(format!("constant has {} bytes for {}", data.len(), node.ty));
                    }
                }
                Op::Reshape => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    if x.dtype != node.ty.dtype
                        || x.num_elements() != node.ty.num_elements()
                        || x.size() != node.ty.size()
                    {
                        return err(format!("cannot reshape {x} to {}", node.ty));
                    }
                }
                Op::Cast => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    if !x.dtype.is_float() || !node.ty.dtype.is_float() || x.shape != node.ty.shape
                    {
                        return err(format!("cannot cast {x} to {}", node.ty));
                    }
                }
                Op::Broadcast => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    let fits = x.dtype.is_float()
                        && x.dtype == node.ty.dtype
                        && x.shape.len() == shape.len()
                        && x.shape.iter().zip(shape).all(|(&a, &b)| a == b || a == 1);
                    if !fits {
                        return err(format!("cannot broadcast {x} to {}", node.ty));
                    }
                }
                Op::Permute { ref perm } => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    let mut sorted = perm.clone();
                    sorted.sort_unstable();
                    let valid = x.dtype.is_float()
                        && x.dtype == node.ty.dtype
                        && sorted.iter().copied().eq(0..x.shape.len())
                        && perm
                            .iter()
                            .map(|&axis| x.shape[axis])
                            .eq(shape.iter().copied());
                    if !valid {
                        return err(format!("cannot permute {x} by {perm:?} to {}", node.ty));
                    }
                }
                Op::Concat { axis } => {
                    if node.inputs.is_empty() {
                        return err("concat requires at least one input".into());
                    }
                    let first = self.ty(node.inputs[0]);
                    if !first.dtype.is_float()
                        || first.dtype != node.ty.dtype
                        || axis >= first.shape.len()
                    {
                        return err(format!("invalid concat of {first} along axis {axis}"));
                    }
                    let mut expected = first.shape.clone();
                    expected[axis] = 0;
                    for &input in &node.inputs {
                        let ty = self.ty(input);
                        let same = ty.dtype == first.dtype
                            && ty.shape.len() == expected.len()
                            && ty
                                .shape
                                .iter()
                                .zip(&expected)
                                .enumerate()
                                .all(|(i, (a, b))| i == axis || a == b);
                        if !same {
                            return err(format!("incompatible concat input {ty}"));
                        }
                        expected[axis] += ty.shape[axis];
                    }
                    if expected != *shape {
                        return err(format!("concat shape {shape:?}, expected {expected:?}"));
                    }
                }
                Op::Slice { axis, start } => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    let valid = x.dtype.is_float()
                        && x.dtype == node.ty.dtype
                        && axis < x.shape.len()
                        && shape.len() == x.shape.len()
                        && start + shape[axis] <= x.shape[axis]
                        && x.shape
                            .iter()
                            .zip(shape)
                            .enumerate()
                            .all(|(i, (a, b))| i == axis || a == b);
                    if !valid {
                        return err(format!(
                            "cannot slice {x} along axis {axis} from {start} to {}",
                            node.ty
                        ));
                    }
                }
                Op::Gather => {
                    expect(2)?;
                    let (table, ids) = (self.ty(node.inputs[0]), self.ty(node.inputs[1]));
                    let (&[_, d], &[n]) = (&table.shape[..], &ids.shape[..]) else {
                        return err(format!("gather of {table} by {ids}"));
                    };
                    if table.dtype == DType::U32
                        || ids.dtype != DType::U32
                        || node.ty.dtype != DType::F32
                        || shape != [n, d]
                    {
                        return err(format!("invalid gather of {table} by {ids} -> {}", node.ty));
                    }
                }
                Op::MatMul { transpose_b } => {
                    expect(2)?;
                    let (a, b) = (self.ty(node.inputs[0]), self.ty(node.inputs[1]));
                    let rank = a.shape.len();
                    // Those quantized are by rows, of weights.
                    let taken = match b.dtype {
                        DType::Q8 | DType::Q4 | DType::P4 => transpose_b,
                        _ => b.dtype.is_float(),
                    };
                    if !a.dtype.is_float()
                        || !taken
                        || node.ty.dtype != a.dtype
                        || rank < 2
                        || b.shape.len() != rank
                        || a.shape[..rank - 2] != b.shape[..rank - 2]
                    {
                        return err(format!("cannot matmul {a} by {b} to {}", node.ty));
                    }
                    let (bk, n) = match transpose_b {
                        true => (b.shape[rank - 1], b.shape[rank - 2]),
                        false => (b.shape[rank - 2], b.shape[rank - 1]),
                    };
                    let mut expected = a.shape.clone();
                    expected[rank - 1] = n;
                    if a.shape[rank - 1] != bk || expected != *shape {
                        return err(format!("matmul shape mismatch: {a} x {b} -> {}", node.ty));
                    }
                }
                Op::Add | Op::Mul => {
                    expect(2)?;
                    let (a, b) = (self.ty(node.inputs[0]), self.ty(node.inputs[1]));
                    if !a.dtype.is_float()
                        || !b.dtype.is_float()
                        || node.ty != *a
                        || !a.shape.ends_with(&b.shape)
                    {
                        return err(format!(
                            "incompatible {:?} inputs {a}, {b} -> {}",
                            node.op, node.ty
                        ));
                    }
                }
                Op::Unary(_) | Op::Affine { .. } => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    if !x.dtype.is_float() || node.ty != *x {
                        return err(format!("invalid {:?} of {x} -> {}", node.op, node.ty));
                    }
                }
                Op::Reduce(_) => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    if !x.dtype.is_float() || x.shape.is_empty() || node.ty.dtype != x.dtype {
                        return err(format!("invalid reduce of {x} -> {}", node.ty));
                    }
                    let mut expected = x.shape.clone();
                    *expected.last_mut().unwrap() = 1;
                    if expected != *shape {
                        return err(format!("reduce shape {shape:?}, expected {expected:?}"));
                    }
                }
                Op::RmsNorm { .. } => {
                    expect(2)?;
                    let (x, w) = (self.ty(node.inputs[0]), self.ty(node.inputs[1]));
                    if !x.dtype.is_float()
                        || !w.dtype.is_float()
                        || node.ty != *x
                        || !x.shape.ends_with(&w.shape)
                        || w.shape.len() != 1
                    {
                        return err(format!("invalid rms_norm of {x}, {w} -> {}", node.ty));
                    }
                }
                Op::LayerNorm { .. } => {
                    expect(3)?;
                    let (x, w, b) = (
                        self.ty(node.inputs[0]),
                        self.ty(node.inputs[1]),
                        self.ty(node.inputs[2]),
                    );
                    if !x.dtype.is_float()
                        || !w.dtype.is_float()
                        || *w != *b
                        || node.ty != *x
                        || !x.shape.ends_with(&w.shape)
                        || w.shape.len() != 1
                    {
                        return err(format!(
                            "invalid layer_norm of {x}, {w}, {b} -> {}",
                            node.ty
                        ));
                    }
                }
                Op::Im2col {
                    kernel,
                    stride,
                    padding,
                } => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    let &[n, h, w, c] = &x.shape[..] else {
                        return err(format!("im2col input must be [N, H, W, C], got {x}"));
                    };
                    let oh = check_window(h, kernel[0], stride[0], padding[0])?;
                    let ow = check_window(w, kernel[1], stride[1], padding[1])?;
                    if !x.dtype.is_float()
                        || node.ty.dtype != x.dtype
                        || shape != [n * oh * ow, kernel[0] * kernel[1] * c]
                    {
                        return err(format!("invalid im2col output {}", node.ty));
                    }
                }
                Op::Rope { .. } => {
                    expect(2)?;
                    let x = self.ty(node.inputs[0]);
                    check_pos(node.inputs[1])?;
                    let pairs = x.shape.len() == 3 && x.shape[2].is_multiple_of(2);
                    if !x.dtype.is_float() || !pairs || node.ty != *x {
                        return err(format!("invalid rope of {x} -> {}", node.ty));
                    }
                }
                Op::Write => {
                    expect(3)?;
                    let (state, value) = (self.node(node.inputs[0]), self.ty(node.inputs[1]));
                    check_pos(node.inputs[2])?;
                    if !matches!(state.op, Op::State { .. } | Op::Write)
                        || !state.ty.dtype.is_float()
                        || value.dtype != state.ty.dtype
                        || state.ty.shape.is_empty()
                        || value.shape.len() != state.ty.shape.len()
                        || state.ty.shape[1..] != value.shape[1..]
                        || value.shape[0] > state.ty.shape[0]
                        || node.ty != state.ty
                    {
                        return err(format!(
                            "invalid write of {value} into {} -> {}",
                            state.ty, node.ty
                        ));
                    }
                }
                Op::Attention { causal, .. } => {
                    expect(3 + causal as usize)?;
                    if causal {
                        check_pos(node.inputs[3])?;
                    }
                    let (q, k, v) = (
                        self.ty(node.inputs[0]),
                        self.ty(node.inputs[1]),
                        self.ty(node.inputs[2]),
                    );
                    let (&[_, hq, d], &[_, hkv, dk]) = (&q.shape[..], &k.shape[..]) else {
                        return err(format!("invalid attention inputs {q}, {k}"));
                    };
                    if !q.dtype.is_float()
                        || !k.dtype.is_float()
                        || v.dtype != k.dtype
                        || k.shape != v.shape
                        || d != dk
                        || !hq.is_multiple_of(hkv)
                        || node.ty != *q
                    {
                        return err(format!("invalid attention {q}, {k}, {v} -> {}", node.ty));
                    }
                }
                Op::Conv {
                    stride,
                    padding,
                    groups,
                } => {
                    expect(2)?;
                    let (x, w) = (self.ty(node.inputs[0]), self.ty(node.inputs[1]));
                    let (&[n, c, h, wide], &[o, per_group, kh, kw]) = (&x.shape[..], &w.shape[..])
                    else {
                        return err(format!("invalid conv inputs {x}, {w}"));
                    };
                    if groups == 0
                        || !c.is_multiple_of(groups)
                        || !o.is_multiple_of(groups)
                        || c / groups != per_group
                        || !x.dtype.is_float()
                        || !w.dtype.is_float()
                        || node.ty.dtype != x.dtype
                    {
                        return err(format!("invalid conv of {x} by {w} with {groups} groups"));
                    }
                    let oh = check_window(h, kh, stride[0], padding[0])?;
                    let ow = check_window(wide, kw, stride[1], padding[1])?;
                    if shape != [n, o, oh, ow] {
                        return err(format!(
                            "conv shape {shape:?}, expected [{n}, {o}, {oh}, {ow}]"
                        ));
                    }
                }
                Op::MaxPool {
                    window,
                    stride,
                    padding,
                } => {
                    expect(1)?;
                    let x = self.ty(node.inputs[0]);
                    let &[n, c, h, w] = &x.shape[..] else {
                        return err(format!("invalid max_pool input {x}"));
                    };
                    if !x.dtype.is_float() || node.ty.dtype != x.dtype {
                        return err(format!("invalid max_pool of {x} -> {}", node.ty));
                    }
                    let oh = check_window(h, window[0], stride[0], padding[0])?;
                    let ow = check_window(w, window[1], stride[1], padding[1])?;
                    if shape != [n, c, oh, ow] {
                        return err(format!(
                            "max_pool shape {shape:?}, expected [{n}, {c}, {oh}, {ow}]"
                        ));
                    }
                }
            }
        }
        for (i, &out) in self.outputs.iter().enumerate() {
            if out as usize >= count {
                return Err(format!("output {i} references missing node %{out}"));
            }
        }
        Ok(())
    }

    fn ty(&self, id: NodeId) -> &TensorType {
        &self.node(id).ty
    }

    fn shape(&self, id: NodeId) -> &[usize] {
        &self.node(id).ty.shape
    }

    pub fn add_node(&mut self, op: Op, inputs: &[NodeId], ty: TensorType) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(Node {
            op,
            inputs: inputs.to_vec(),
            ty,
        });
        id
    }

    pub fn input(&mut self, name: &str, ty: TensorType) -> NodeId {
        let op = Op::Input {
            name: name.to_string(),
        };
        self.add_node(op, &[], ty)
    }

    pub fn parameter(&mut self, name: &str, ty: TensorType) -> NodeId {
        let op = Op::Parameter {
            name: name.to_string(),
        };
        self.add_node(op, &[], ty)
    }

    pub fn state(&mut self, name: &str, ty: TensorType) -> NodeId {
        let op = Op::State {
            name: name.to_string(),
        };
        self.add_node(op, &[], ty)
    }

    #[track_caller]
    pub fn constant<T: Element>(&mut self, shape: &[usize], data: &[T]) -> NodeId {
        let ty = TensorType::new(shape, T::DTYPE);
        assert_eq!(
            ty.num_elements(),
            data.len(),
            "constant data does not fill its shape"
        );
        let data = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, ty.size()) };
        let op = Op::Constant {
            data: data.to_vec(),
        };
        self.add_node(op, &[], ty)
    }

    #[track_caller]
    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(shape, self.ty(x).dtype);
        assert_eq!(ty.num_elements(), self.ty(x).num_elements());
        self.add_node(Op::Reshape, &[x], ty)
    }

    #[track_caller]
    pub fn cast(&mut self, x: NodeId, dtype: DType) -> NodeId {
        assert!(
            self.ty(x).dtype.is_float() && dtype.is_float(),
            "cannot cast {:?} to {dtype:?}",
            self.ty(x).dtype
        );
        if self.ty(x).dtype == dtype {
            return x;
        }
        let ty = TensorType::new(self.shape(x), dtype);
        self.add_node(Op::Cast, &[x], ty)
    }

    #[track_caller]
    pub fn broadcast(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let from = self.shape(x);
        let fits =
            from.len() == shape.len() && from.iter().zip(shape).all(|(&a, &b)| a == b || a == 1);
        assert!(fits, "cannot broadcast {from:?} to {shape:?}");
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "broadcast of float only, got {dtype:?}");
        self.add_node(Op::Broadcast, &[x], TensorType::new(shape, dtype))
    }

    #[track_caller]
    pub fn permute(&mut self, x: NodeId, perm: &[usize]) -> NodeId {
        let from = self.shape(x);
        let mut sorted = perm.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.iter().copied().eq(0..from.len()),
            "{perm:?} permutes no {from:?}"
        );
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "permute of float only, got {dtype:?}");
        let shape: Vec<usize> = perm.iter().map(|&axis| from[axis]).collect();
        let op = Op::Permute {
            perm: perm.to_vec(),
        };
        self.add_node(op, &[x], TensorType::new(&shape, dtype))
    }

    #[track_caller]
    pub fn gather(&mut self, table: NodeId, ids: NodeId) -> NodeId {
        let &[_, d] = self.shape(table) else {
            panic!("gather table must be 2D")
        };
        let &[n] = self.shape(ids) else {
            panic!("gather ids must be 1D")
        };
        assert_eq!(self.ty(ids).dtype, DType::U32);
        assert_ne!(self.ty(table).dtype, DType::U32, "gather of integers");
        self.add_node(Op::Gather, &[table, ids], TensorType::f32(&[n, d]))
    }

    #[track_caller]
    fn matmul_impl(&mut self, a: NodeId, b: NodeId, transpose_b: bool) -> NodeId {
        let dtype = self.ty(a).dtype;
        assert!(
            dtype.is_float(),
            "matmul input must be float, got {dtype:?}"
        );
        let (sa, sb) = (self.shape(a), self.shape(b));
        let rank = sa.len();
        assert!(rank >= 2 && sb.len() == rank, "matmul of {sa:?} by {sb:?}");
        assert_eq!(sa[..rank - 2], sb[..rank - 2], "matmul batches differ");
        let (bk, n) = match transpose_b {
            true => (sb[rank - 1], sb[rank - 2]),
            false => (sb[rank - 2], sb[rank - 1]),
        };
        assert_eq!(sa[rank - 1], bk, "matmul inner dimensions differ");
        let mut shape = sa.to_vec();
        shape[rank - 1] = n;
        let op = Op::MatMul { transpose_b };
        self.add_node(op, &[a, b], TensorType::new(&shape, dtype))
    }

    /// `a [M, K] x b [K, N]`, batched over leading axes.
    #[track_caller]
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.matmul_impl(a, b, false)
    }

    /// `a [M, K] x b [N, K]^T`, the layout of linear layer weights, batched
    /// over leading axes.
    #[track_caller]
    pub fn matmul_bt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.matmul_impl(a, b, true)
    }

    #[track_caller]
    fn binary(&mut self, op: Op, a: NodeId, b: NodeId) -> NodeId {
        assert_eq!(self.shape(a), self.shape(b), "{op:?} shapes differ");
        let dtype = self.ty(a).dtype;
        assert!(dtype.is_float(), "{op:?} of float only, got {dtype:?}");
        assert_eq!(self.ty(b).dtype, dtype, "{op:?} dtypes differ");
        let ty = TensorType::new(self.shape(a), dtype);
        self.add_node(op, &[a, b], ty)
    }

    /// `a + b`, where `b [..]` is repeated over the leading dimensions of
    /// `a`: a bias.
    #[track_caller]
    pub fn add_bias(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let (sa, sb) = (self.shape(a), self.shape(b));
        assert!(sa.ends_with(sb), "bias {sb:?} of {sa:?}");
        let dtype = self.ty(a).dtype;
        assert!(
            dtype.is_float() && self.ty(b).dtype.is_float(),
            "bias add of float only"
        );
        let ty = TensorType::new(sa, dtype);
        self.add_node(Op::Add, &[a, b], ty)
    }

    /// [`Unary::Silu`] of `x`.
    pub fn silu(&mut self, x: NodeId) -> NodeId {
        self.unary(Unary::Silu, x)
    }

    /// [`Unary::Gelu`] of `x`.
    pub fn gelu(&mut self, x: NodeId) -> NodeId {
        self.unary(Unary::Gelu, x)
    }

    /// Windows of `x [L, C]` for a convolution along `L`, padded by
    /// `kernel / 2`: row `t` of the result `[L', kernel C]` holds rows
    /// `stride t - kernel / 2 ..` of `x`, zeros past its ends, one after
    /// another. A convolution is then a matrix product, by weights
    /// `[C', kernel, C]`. See [`Op::Im2col`].
    #[track_caller]
    pub fn im2col(&mut self, x: NodeId, kernel: usize, stride: usize) -> NodeId {
        let &[l, c] = self.shape(x) else {
            panic!("im2col input must be [L, C]")
        };
        let x = self.reshape(x, &[1, 1, l, c]);
        self.im2col_2d(x, [1, kernel], [1, stride], [0, kernel / 2])
    }

    /// See [`Op::Im2col`].
    #[track_caller]
    pub fn im2col_2d(
        &mut self,
        x: NodeId,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> NodeId {
        let &[n, h, w, c] = self.shape(x) else {
            panic!("im2col input must be [N, H, W, C], got {:?}", self.shape(x))
        };
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "im2col of float only, got {dtype:?}");
        let oh = Self::windows(h, kernel[0], stride[0], padding[0]);
        let ow = Self::windows(w, kernel[1], stride[1], padding[1]);
        let ty = TensorType::new(&[n * oh * ow, kernel[0] * kernel[1] * c], dtype);
        let op = Op::Im2col {
            kernel,
            stride,
            padding,
        };
        self.add_node(op, &[x], ty)
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(Op::Add, a, b)
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(Op::Mul, a, b)
    }

    #[track_caller]
    fn elementwise(&mut self, op: Op, x: NodeId) -> NodeId {
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "{op:?} of float only, got {dtype:?}");
        let ty = TensorType::new(self.shape(x), dtype);
        self.add_node(op, &[x], ty)
    }

    pub fn unary(&mut self, f: Unary, x: NodeId) -> NodeId {
        self.elementwise(Op::Unary(f), x)
    }

    /// `x * scale + offset`.
    pub fn affine(&mut self, x: NodeId, scale: f32, offset: f32) -> NodeId {
        self.elementwise(Op::Affine { scale, offset }, x)
    }

    /// The last axis of `x` reduced to one value.
    #[track_caller]
    pub fn reduce(&mut self, f: Reduce, x: NodeId) -> NodeId {
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "reduction of float only, got {dtype:?}");
        let mut shape = self.shape(x).to_vec();
        *shape.last_mut().expect("reduction of a scalar") = 1;
        self.add_node(Op::Reduce(f), &[x], TensorType::new(&shape, dtype))
    }

    /// Checks that `weight` is a row of `x`.
    #[track_caller]
    fn check_row(&self, x: NodeId, weight: NodeId) {
        let (x, weight) = (self.shape(x), self.shape(weight));
        let row = weight.len() == 1 && x.ends_with(weight);
        assert!(row, "weight {weight:?} of rows of {x:?}");
    }

    #[track_caller]
    pub fn rms_norm(&mut self, x: NodeId, weight: NodeId, eps: f32) -> NodeId {
        let dtype = self.ty(x).dtype;
        assert!(
            dtype.is_float() && self.ty(weight).dtype.is_float(),
            "rms_norm of float only"
        );
        self.check_row(x, weight);
        let ty = TensorType::new(self.shape(x), dtype);
        self.add_node(Op::RmsNorm { eps }, &[x, weight], ty)
    }

    #[track_caller]
    pub fn layer_norm(&mut self, x: NodeId, weight: NodeId, bias: NodeId, eps: f32) -> NodeId {
        let dtype = self.ty(x).dtype;
        assert!(
            dtype.is_float() && self.ty(weight).dtype.is_float(),
            "layer_norm of float only"
        );
        self.check_row(x, weight);
        assert_eq!(self.ty(weight), self.ty(bias));
        let ty = TensorType::new(self.shape(x), dtype);
        self.add_node(Op::LayerNorm { eps }, &[x, weight, bias], ty)
    }

    #[track_caller]
    pub fn rope(&mut self, x: NodeId, pos: NodeId, theta: f32) -> NodeId {
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "rope of float only, got {dtype:?}");
        let &[_, _, dim] = self.shape(x) else {
            panic!("rope input must be [T, H, D]")
        };
        assert!(dim.is_multiple_of(2), "rope of heads of {dim}, not pairs");
        let ty = TensorType::new(self.shape(x), dtype);
        self.add_node(Op::Rope { theta }, &[x, pos], ty)
    }

    #[track_caller]
    pub fn write(&mut self, state: NodeId, value: NodeId, pos: NodeId) -> NodeId {
        assert!(matches!(self.node(state).op, Op::State { .. } | Op::Write));
        assert_eq!(self.shape(state)[1..], self.shape(value)[1..]);
        let dtype = self.ty(state).dtype;
        assert!(dtype.is_float(), "write state must be float, got {dtype:?}");
        assert_eq!(self.ty(value).dtype, dtype, "write dtypes differ");
        let ty = self.ty(state).clone();
        self.add_node(Op::Write, &[state, value, pos], ty)
    }

    /// Causal attention, from the position in `pos`, see [`Op::Attention`].
    #[track_caller]
    pub fn attention(&mut self, q: NodeId, k: NodeId, v: NodeId, pos: NodeId) -> NodeId {
        self.attention_impl(q, k, v, Some(pos), 0)
    }

    /// Causal attention, from the position in `pos`, of each query to the
    /// last `window` rows up to its own: a sliding window, see
    /// [`Op::Attention`].
    #[track_caller]
    pub fn windowed_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        pos: NodeId,
        window: usize,
    ) -> NodeId {
        assert!(window > 0, "attention in a window of no rows");
        self.attention_impl(q, k, v, Some(pos), window)
    }

    /// Attention over all rows, see [`Op::Attention`].
    #[track_caller]
    pub fn full_attention(&mut self, q: NodeId, k: NodeId, v: NodeId) -> NodeId {
        self.attention_impl(q, k, v, None, 0)
    }

    #[track_caller]
    fn attention_impl(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        pos: Option<NodeId>,
        window: usize,
    ) -> NodeId {
        let dtype = self.ty(q).dtype;
        let kv_dtype = self.ty(k).dtype;
        assert!(
            dtype.is_float() && kv_dtype.is_float() && self.ty(v).dtype == kv_dtype,
            "attention inputs must be float"
        );
        let (&[_, hq, d], &[_, hkv, dk]) = (self.shape(q), self.shape(k)) else {
            panic!("attention q must be [T, Hq, D] and k [S, Hkv, D]")
        };
        assert_eq!(self.shape(k), self.shape(v));
        assert!(d == dk && hq % hkv == 0, "attention head shapes mismatch");
        let ty = TensorType::new(self.shape(q), dtype);
        let op = Op::Attention {
            causal: pos.is_some(),
            window,
        };
        let inputs: Vec<NodeId> = [q, k, v].into_iter().chain(pos).collect();
        self.add_node(op, &inputs, ty)
    }

    #[track_caller]
    pub fn concat(&mut self, inputs: &[NodeId], axis: usize) -> NodeId {
        let mut shape = self.shape(inputs[0]).to_vec();
        let dtype = self.ty(inputs[0]).dtype;
        assert!(dtype.is_float(), "concat of float only, got {dtype:?}");
        assert!(axis < shape.len(), "concat along axis {axis} of {shape:?}");
        shape[axis] = 0;
        for &input in inputs {
            let other = self.shape(input);
            let fits = other.len() == shape.len()
                && (other.iter().zip(&shape).enumerate()).all(|(i, (a, b))| i == axis || a == b);
            assert!(fits, "cannot concat {other:?} to {shape:?}");
            assert_eq!(self.ty(input).dtype, dtype, "concat dtypes differ");
            shape[axis] += other[axis];
        }
        let op = Op::Concat { axis };
        self.add_node(op, inputs, TensorType::new(&shape, dtype))
    }

    /// `len` entries of `x` along `axis`, from `start`: `x` itself if
    /// that is all of them.
    #[track_caller]
    pub fn slice(&mut self, x: NodeId, axis: usize, start: usize, len: usize) -> NodeId {
        let mut shape = self.shape(x).to_vec();
        assert!(
            start + len <= shape[axis],
            "slice past the end of {shape:?}"
        );
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "slice of float only, got {dtype:?}");
        if len == shape[axis] {
            return x;
        }
        shape[axis] = len;
        let op = Op::Slice { axis, start };
        self.add_node(op, &[x], TensorType::new(&shape, dtype))
    }

    /// The output side of windows of `size` over `length` values.
    #[track_caller]
    fn windows(length: usize, size: usize, stride: usize, padding: usize) -> usize {
        assert!(
            size <= length + 2 * padding,
            "window of {size} over {length}"
        );
        (length + 2 * padding - size) / stride + 1
    }

    #[track_caller]
    pub fn conv(
        &mut self,
        x: NodeId,
        w: NodeId,
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
    ) -> NodeId {
        let (&[n, c, h, wide], &[o, per_group, kh, kw]) = (self.shape(x), self.shape(w)) else {
            panic!("conv of {:?} by {:?}", self.shape(x), self.shape(w))
        };
        assert!(c % groups == 0 && o % groups == 0, "{groups} groups");
        assert_eq!(c / groups, per_group, "conv channels mismatch");
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "conv of float only, got {dtype:?}");
        let shape = [
            n,
            o,
            Self::windows(h, kh, stride[0], padding[0]),
            Self::windows(wide, kw, stride[1], padding[1]),
        ];
        let op = Op::Conv {
            stride,
            padding,
            groups,
        };
        self.add_node(op, &[x, w], TensorType::new(&shape, dtype))
    }

    #[track_caller]
    pub fn max_pool(
        &mut self,
        x: NodeId,
        window: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> NodeId {
        let &[n, c, h, w] = self.shape(x) else {
            panic!("max pool of {:?}", self.shape(x))
        };
        let dtype = self.ty(x).dtype;
        assert!(dtype.is_float(), "max pool of float only, got {dtype:?}");
        let shape = [
            n,
            c,
            Self::windows(h, window[0], stride[0], padding[0]),
            Self::windows(w, window[1], stride[1], padding[1]),
        ];
        let op = Op::MaxPool {
            window,
            stride,
            padding,
        };
        self.add_node(op, &[x], TensorType::new(&shape, dtype))
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (id, node) in self.nodes.iter().enumerate() {
            write!(f, "%{id} = {:?}", node.op)?;
            for input in node.inputs.iter() {
                write!(f, " %{input}")?;
            }
            writeln!(f, " : {}", node.ty)?;
        }
        write!(f, "outputs {:?}", self.outputs)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn quantizes_rows() {
        let values = [0.5, -1.27, 0.25, 0.0, 0.0, 0.0];
        let bytes = super::quantize_q8(&values, 3);
        let scale = f32::from_le_bytes(bytes[..4].try_into().unwrap());
        assert_eq!(scale, 0.01);
        assert_eq!(&bytes[4..8], 0f32.to_le_bytes());
        let integers: Vec<i8> = bytes[8..].iter().map(|&b| b as i8).collect();
        assert_eq!(integers, [50, -127, 25, 0, 0, 0]);
    }

    #[test]
    #[should_panic(expected = "7 values are not rows of 3")]
    fn quantizes_whole_rows() {
        super::quantize_q8(&[0.0; 7], 3);
    }

    #[test]
    fn quantizes_blocks_of_nibbles() {
        let mut values: Vec<f32> = (0..64).map(|i| i as f32 / 4.0 - 2.0).collect();
        values[40] = 0.0;
        let bytes = super::quantize_q4(&values, 64);
        let ty = super::TensorType::new(&[1, 64], super::DType::Q4);
        assert_eq!(bytes.len(), ty.size());
        let mut out = vec![0.0; 64];
        super::dequantize_q4(&bytes, 64, 0..1, &mut out);
        for (block, (o, v)) in out.chunks(32).zip(values.chunks(32)).enumerate() {
            let scale = super::Bf16(u16::from_le_bytes([bytes[2 * block], bytes[2 * block + 1]]));
            for (o, v) in o.iter().zip(v) {
                assert!((o - v).abs() <= scale.to_f32() / 2.0 + 1e-6, "{o} for {v}");
            }
        }
        // Zero stays zero.
        assert_eq!(out[40], 0.0);
    }

    #[test]
    fn f16_round_trip() {
        for (value, bits) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (65504.0, 0x7BFF),
            (1e6, 0x7C00),
            (-1e6, 0xFC00),
            (5.9604645e-8, 0x0001),
            (-5.9604645e-8, 0x8001),
            (1.0 + 0.5 / 1024.0, 0x3C00),
            (1.0 + 1.5 / 1024.0, 0x3C02),
        ] {
            let h = super::F16::from_f32(value);
            assert_eq!(h.0, bits, "from_f32({value})");
            if value.abs() <= 65504.0 && value != 1.0 + 0.5 / 1024.0 && value != 1.0 + 1.5 / 1024.0
            {
                assert_eq!(h.to_f32().to_bits(), value.to_bits(), "to_f32({bits:#x})");
            }
        }
        assert!(super::F16::from_f32(f32::NAN).to_f32().is_nan());
    }

    #[test]
    fn dequantizes_any_rows() {
        let values: Vec<f32> = (0..4 * 96)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 16.0)
            .collect();
        let bytes = super::quantize_q4(&values, 96);
        let mut all = vec![0.0; values.len()];
        super::dequantize_q4(&bytes, 96, 0..4, &mut all);
        let mut some = vec![0.0; 2 * 96];
        super::dequantize_q4(&bytes, 96, 1..3, &mut some);
        assert_eq!(some, all[96..3 * 96]);
    }

    #[test]
    fn validates_graphs() {
        let mut ok = super::Graph::new();
        let x = ok.input("x", super::TensorType::f32(&[2, 4]));
        let w = ok.parameter("w", super::TensorType::bf16(&[4, 4]));
        let y = ok.matmul_bt(x, w);
        ok.set_outputs(&[y]);
        assert!(ok.validate().is_ok());

        // Missing output
        let mut bad = ok.clone();
        bad.set_outputs(&[99]);
        assert!(bad.validate().is_err());

        // Out-of-order input
        let mut bad = super::Graph::new();
        bad.add_node(super::Op::Reshape, &[1], super::TensorType::f32(&[4]));
        assert!(bad.validate().is_err());

        // Duplicate name
        let mut bad = super::Graph::new();
        bad.input("x", super::TensorType::f32(&[4]));
        bad.parameter("x", super::TensorType::f32(&[4]));
        assert!(bad.validate().is_err());

        // Wrong constant size
        let mut bad = super::Graph::new();
        bad.add_node(
            super::Op::Constant { data: vec![0; 2] },
            &[],
            super::TensorType::f32(&[4]),
        );
        assert!(bad.validate().is_err());

        // Shape mismatch via add_node
        let mut bad = super::Graph::new();
        let a = bad.input("a", super::TensorType::f32(&[2, 3]));
        let b = bad.input("b", super::TensorType::f32(&[2, 4]));
        bad.add_node(super::Op::Add, &[a, b], super::TensorType::f32(&[2, 3]));
        assert!(bad.validate().is_err());

        // Zero dimension
        let mut bad = super::Graph::new();
        bad.input("z", super::TensorType::f32(&[0, 4]));
        assert!(bad.validate().is_err());

        // What no kernel takes: the type of the second input, and the node.
        use super::{DType, Op, TensorType};
        let x = TensorType::f32(&[2, 32]);
        let eps = 1e-5;
        let integers = TensorType::new(&[4, 32], DType::U32);
        let quantized = |rows| TensorType::new(&[rows, 32], DType::Q8);
        let by_columns = Op::MatMul { transpose_b: false };
        for (op, weight, ty) in [
            (Op::RmsNorm { eps }, TensorType::f32(&[3, 32]), x.clone()),
            (
                Op::MatMul { transpose_b: true },
                integers,
                TensorType::f32(&[2, 4]),
            ),
            (by_columns, quantized(32), x.clone()),
        ] {
            let mut bad = super::Graph::new();
            let inputs = [bad.input("x", x.clone()), bad.parameter("w", weight)];
            bad.add_node(op, &inputs, ty);
            assert!(bad.validate().is_err(), "{:?}", bad.nodes()[2]);
        }
    }
}
