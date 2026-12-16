//! Transfers of the DMA engines, between DDR and CMX, the memory of the
//! tiles, and between tiles.

use super::schedule::Writer;

/// Bytes of a descriptor, and the place of the address it writes to.
pub(crate) const BYTES: usize = 224;
pub(crate) const TARGET: usize = 48;
/// Address of CMX as the NPU sees it: tile `t` at bit `21 + t`, with several
/// such bits a broadcast to those tiles.
const CMX: u64 = 0x4000_0000;
/// CMX address of `offset` in each of the tiles of `mask`.
pub(crate) fn cmx(mask: u32, offset: u32) -> u64 {
    CMX | (mask as u64) << 21 | offset as u64
}

pub(crate) fn in_cmx(address: u64) -> bool {
    address >> 32 == 0 && address & CMX != 0
}

/// Bytes a transfer reads or writes: `width` contiguous, repeated along up to
/// two further dimensions of a count and a stride in bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub width: u32,
    pub dims: [(u32, u32); 2],
}

impl Shape {
    pub(crate) fn linear(width: u32) -> Self {
        Self {
            width,
            dims: [(1, 0); 2],
        }
    }

    pub(crate) fn rows(width: u32, rows: u32, stride: u32) -> Self {
        Self {
            width,
            dims: [(rows, stride), (1, 0)],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Transfer {
    pub src: u64,
    pub dst: u64,
    pub src_shape: Shape,
    pub dst_shape: Shape,
    /// Whether `f32` values read become `bf16` values written.
    pub to_bf16: bool,
}

/// `bytes` from one place to another.
pub(crate) fn linear(src: u64, dst: u64, bytes: u32) -> Transfer {
    Transfer {
        src,
        dst,
        src_shape: Shape::linear(bytes),
        dst_shape: Shape::linear(bytes),
        to_bf16: false,
    }
}

/// Writes a `DmaDescriptor` of the 40xx layout.
pub(crate) fn encode(
    w: &mut Writer,
    o: usize,
    t: &Transfer,
    next: Option<u64>,
    wait: u128,
    post: u128,
) {
    let dims = |s: &Shape| {
        1 + s
            .dims
            .iter()
            .rposition(|d| d.0 > 1)
            .map_or(0, |i| i as u64 + 1)
    };
    let num_dims = dims(&t.src_shape).max(dims(&t.dst_shape)) - 1;
    let empty = t.src_shape.width == 0;
    let conversion: u64 = if t.to_bf16 { 4 } else { 0 };
    let cfg = num_dims
        | 15 << 12
        | 15 << 16
        | 255 << 20
        | 1 << 28
        | 1 << 29
        | u64::from(empty) << 30
        | 1 << 31
        | conversion << 39;
    w.u64(o, next.unwrap_or(0));
    w.u64(o + 16, cfg);
    w.u32(o + 24, t.src_shape.width);
    w.u32(o + 28, t.dst_shape.width);
    w.u64(o + 40, t.src);
    w.u64(o + TARGET, t.dst);
    w.u64(o + 64, post as u64);
    w.u64(o + 72, wait as u64);
    w.u64(o + 80, (post >> 64) as u64);
    w.u64(o + 88, (wait >> 64) as u64);
    let [(src1, src_stride1), (src2, src_stride2)] = t.src_shape.dims;
    let [(dst1, dst_stride1), (dst2, dst_stride2)] = t.dst_shape.dims;
    w.u32(o + 96, src1 - 1);
    w.u32(o + 100, dst1 - 1);
    w.u32(o + 104, src_stride1);
    w.u32(o + 108, dst_stride1);
    w.u32(o + 112, src2 - 1);
    w.u32(o + 116, dst2 - 1);
    w.u32(o + 120, src_stride2);
    w.u32(o + 124, dst_stride2);
}
