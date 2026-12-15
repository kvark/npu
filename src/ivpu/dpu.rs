//! Registers of DPU tasks: matrix products as convolutions of 1 by 1.
//!
//! A product of `x [M, K]` by `w [N, K]` is a convolution of an image one
//! row high and `M` wide, of `K` channels, into `N` channels: the layouts of
//! both are already those of the DPU, which keeps the channels of a pixel
//! together and the weights of an output channel together. Its weights table
//! has a row of 4 words for each output channel: where its weights are, past
//! the start of the weights, that they are dense, and the scale and bias of
//! its results: see [`super::pipeline::table`].

use super::inference::Dpu;

/// A product of `bf16` values in CMX, into `f32` values. Places are offsets in
/// the tile's CMX.
pub(crate) struct Product {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub x: u32,
    pub weights: u32,
    pub table: u32,
    pub output: u32,
}

/// Bytes of a row of the weights table.
pub(crate) const TABLE_ROW: u32 = 16;

const BF16: u32 = 5;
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
    inv[28] = (p.n - 1) << 13;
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
    var[43] = (p.n - 1) << 13;
    var[44] = p.m - 1;
    var[45] = p.k;
    var[46] = p.n;
    var[47] = p.table;
    Dpu {
        invariant: inv,
        variant: var,
    }
}
