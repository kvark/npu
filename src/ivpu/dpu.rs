//! Registers of DPU tasks: matrix products as convolutions of 1 by 1.
//!
//! A product of `x [M, K]` by `w [N, K]` is a convolution of an image one
//! row high and `M` wide, of `K` channels, into `N` channels: the layouts of
//! both are already those of the DPU, which keeps the channels of a pixel
//! together and the weights of an output channel together. Its weights table
//! has a row of 4 words for each output channel: where its weights are, past
//! the start of the weights, that they are dense, and the scale and bias of
//! its results: see [`super::plan::table`]. Weights are in `bf16`, or 4 bits
//! each that a palette of the task turns to `bf16`.

use super::{dma, schedule::Writer};
use crate::ir::Bf16;

/// Bytes of a descriptor: an invariant, then a variant.
pub(crate) const BYTES: u32 = 576;
/// Place of the variant.
pub(crate) const VARIANT: u32 = 352;

/// Registers of a task, without what depends on where it goes.
#[derive(Clone)]
pub(crate) struct Dpu {
    invariant: [u32; 72],
    variant: [u32; 48],
    /// See [`Product::palette`].
    pub palette: Option<(u64, u32)>,
}

/// A product of `bf16` values in CMX, into `f32` values. Places are offsets in
/// the tile's CMX.
pub(crate) struct Product {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub x: u32,
    pub weights: u32,
    /// Whose palette the 4 bits of each weight are indices of, if they are
    /// not in `bf16`: of which matrix, and of which of its planes. Its
    /// values come with the weights, see [`palette`].
    pub palette: Option<(u64, u32)>,
    pub table: u32,
    /// The whole output, and which of its channels are the first of these.
    pub output: u32,
    pub channels: u32,
    pub first: u32,
}

/// Bytes of a row of the weights table.
pub(crate) const TABLE_ROW: u32 = 16;

const BF16: u32 = 5;
const PALETTE_OF_4_BITS: u32 = 3;
/// Data width of results in `f32`.
const ODU_32_BIT: u32 = 5;
/// How the ODU walks the output: in cuboids of 8 by 16.
const ODU_CUBOID_8X16: u32 = 2;

pub(crate) fn product(p: &Product) -> Dpu {
    let mut inv = [0u32; 72];
    let mut var = [0u32; 48];
    let size0 = p.m | 1 << 14;
    // cmx_slice*_low_addr, cmx_slice_size: their reset values.
    inv[0..4].fill(0x400_0000);
    inv[4] = 0x1_8000;
    // z_config: addresses as offsets.
    inv[8] = 1 << 31;
    // kernel_pad_cfg: a kernel of 1 by 1, dense, with the context reset.
    inv[9] = 1 << 5 | 1 << 9 | 1 << 15 | 1 << 16 | 1 << 21 | 1 << 30;
    if p.palette.is_some() {
        inv[9] |= PALETTE_OF_4_BITS << 13;
    }
    inv[10] = size0;
    inv[11] = p.k;
    // tensor_mode: weights and activations in bf16, a convolution.
    inv[13] = BF16 | BF16 << 4 | 1 << 11;
    inv[17..21].fill(p.x);
    inv[21] = 0x200;
    inv[23] = p.weights;
    // odu_cfg: in f32, written whole.
    inv[24] = ODU_32_BIT | 1 << 17 | ODU_CUBOID_8X16 << 25;
    // te_dim0, te_dim1: the output, less one.
    inv[28] = (p.channels - 1) << 13;
    inv[29] = p.m - 1;
    // PPE: the integer path bypassed, the float one taking the table's
    // scale and bias, without clamping, into f32.
    inv[37] = 0xc00 | 1 << 16;
    inv[38] = 1;
    inv[39] = 1 << 16;
    inv[40] = 0x7fff_ffff;
    inv[41] = 0x8000_0000;
    inv[46] = 0;
    inv[47] = p.output;

    var[1] = size0;
    var[2] = p.k;
    // offset_addr: the reset value, with dense storage elements.
    var[5] = 0x4000_0000 | 1 << 4;
    // dpu_cfg: start the ODU and IDU, update both after.
    var[40] = 0x143;
    var[41] = p.first << 13;
    var[43] = (p.first + p.n - 1) << 13;
    var[44] = p.m - 1;
    var[45] = p.k;
    var[46] = p.n;
    var[47] = p.table;
    Dpu {
        invariant: inv,
        variant: var,
        palette: p.palette,
    }
}

/// Where the palette is in a descriptor.
pub(crate) const PALETTE: usize = 4 * 56;

/// A palette as a descriptor has it: its values in `bf16`.
pub(crate) fn palette(values: &[f32; 16]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (pair, &value) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(values) {
        *pair = Bf16::from_f32(value).0.to_le_bytes();
    }
    bytes
}

/// Writes the invariant and the variant of a task of a DPU that goes to
/// `slot` of its tile, linked to the one at `next`.
pub(crate) fn encode(
    w: &mut Writer,
    o: usize,
    dpu: &Dpu,
    slot: u32,
    next: Option<u32>,
    wait: u128,
    post: u128,
) {
    let variant = |slot: u32| (slot + VARIANT) >> 5;
    for (r, &value) in dpu.invariant.iter().enumerate() {
        w.u32(o + 4 * r, value);
    }
    let v = o + VARIANT as usize;
    for (r, &value) in dpu.variant.iter().enumerate() {
        w.u32(v + 4 * r, value);
    }
    // The pad value field of tensor_mode holds the invariant's place.
    w.u32(o + 52, dpu.invariant[13] & 0xFFFF | (slot >> 5) << 16);
    w.u32(o + 220, 1);
    w.u64(o + 288, (wait >> 64) as u64);
    w.u64(o + 296, wait as u64);
    w.u64(o + 304, (post >> 64) as u64);
    w.u64(o + 312, post as u64);
    w.u16(o + 344, 1);
    // Variant: its invariant, the next of the list, the barriers again.
    w.u32(v, slot >> 5 | 1 << 16);
    let link = next.map_or(0, |slot| 1 << 15 | variant(slot) << 16);
    w.u32(v + 28, dpu.variant[7] | 1 << 14 | link);
    w.u64(v + 32, wait as u64);
    w.u64(v + 40, (wait >> 64) as u64);
    w.u64(v + 48, post as u64);
    w.u64(v + 56, (post >> 64) as u64);
    let s = variant(slot);
    w.u32(v + 160, dpu.variant[40] | (s & !1) << 16 | (s & 1) << 14);
    w.u64(v + 192, dma::cmx(0, slot));
}
