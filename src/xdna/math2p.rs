//! Native `bf16` arithmetic on 32 lanes, for AIE2P cores.
//!
//! Values are 32 lanes of `f32` in the low half of a 2048-bit accumulator
//! `Dm(k)`, `Bm(4k)` then `Bm(4k + 1)`. Multipliers take 32 lanes of `bf16`
//! in a vector register into `f32` accumulators. Functions take the
//! accumulators they may clobber, and use `X(0)` to `X(9)`, `R(26)`, and
//! `R(16)`, which compares write.

use crate::aie2::{
    Assembler,
    aie2p::isa::{Reg::*, *},
};

/// Registers that functions rely on, set up by the caller.
#[derive(Clone, Copy)]
pub struct Env {
    /// The multiplier and adder configuration [`MODE_BF16`].
    pub mode: Reg,
    /// Shuffle mode `EVEN_16`.
    pub even: Reg,
    /// Points [`POINTER`] bytes into the [constant table](table).
    pub constants: Reg,
    /// The scalar -1.
    pub minus_one: Reg,
}

/// Where the pointer to the constant table points, for vector loads to
/// reach its entries.
pub const POINTER: u32 = 512;

/// The 512-bit quarter `i` of the accumulator `d`.
pub fn quarter(d: Reg, i: u8) -> Reg {
    match d {
        Dm(k) => Bm(4 * k + i),
        _ => unreachable!("{d:?}"),
    }
}

/// The low half of the accumulator `d`, the 32 lanes of a value.
pub fn value(d: Reg) -> Reg {
    match d {
        Dm(k) => Cm(2 * k),
        _ => unreachable!("{d:?}"),
    }
}

pub fn low(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n),
        _ => unreachable!("{reg:?}"),
    }
}

pub fn high(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n + 1),
        _ => unreachable!("{reg:?}"),
    }
}

const SCALAR: Reg = R(26);

/// `d = x y` in native `bf16`.
pub fn multiply(a: &mut Assembler, e: Env, d: Reg, x: Reg, y: Reg) {
    a.emit(vconv_bf16_x(X(0), value(x)));
    a.emit(vconv_bf16_x(X(1), value(y)));
    a.emit(vmul(d, X(0), X(1), e.mode));
}

/// Both quarters of the value `d` = entry `offset` of the table.
pub fn load_acc(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    for i in 0..2 {
        a.emit(vlda_x(quarter(d, i), e.constants, offset - POINTER as i32));
    }
}

pub fn load_x(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    a.emit(vlda_x(d, e.constants, offset - POINTER as i32));
}

/// 32 lanes of the `bf16` `value`, through `R(26)`.
pub fn broadcast(a: &mut Assembler, d: Reg, value: f32) {
    a.emit(movxm(SCALAR, value.to_bits() >> 16));
    a.emit(vbcst16(d, SCALAR));
}

/// `d = exp(x)`, or `exp(-x)`, for `x` that it keeps, through the
/// accumulators `r` and `t`.
pub fn exp(a: &mut Assembler, e: Env, d: Reg, x: Reg, negate: bool, [r, t]: [Reg; 2]) {
    // Floats in order are signed integers in order when positive, and
    // unsigned ones in reverse when negative.
    let (v0, v1, c) = (X(0), X(1), X(2));
    a.emit(vmov_x(v0, quarter(x, 0)));
    a.emit(vmov_x(v1, quarter(x, 1)));
    if negate {
        load_x(a, e, c, SIGN);
        a.emit(vsub32(v0, v0, c));
        a.emit(vsub32(v1, v1, c));
    }
    load_x(a, e, c, HIGHEST);
    a.emit(vmin(v0, v0, c, true));
    a.emit(vmin(v1, v1, c, true));
    load_x(a, e, c, LOWEST);
    a.emit(vmin(v0, v0, c, false));
    a.emit(vmin(v1, v1, c, false));
    a.emit(vmov_x(quarter(r, 0), v0));
    a.emit(vmov_x(quarter(r, 1), v1));
    // x = n ln(2) + r, with n an integer and |r| <= ln(2) / 2.
    a.emit(vconv_bf16_x(X(0), value(r)));
    broadcast(a, X(1), std::f32::consts::LOG2_E);
    a.emit(vmul(d, X(0), X(1), e.mode));
    load_acc(a, e, t, MAGIC);
    a.emit(vadd(d, d, t, e.mode));
    a.emit(vsub(d, d, t, e.mode));
    let (bits, k) = (X(6), X(7));
    a.emit(vconv_bf16_x(bits, value(d)));
    let ln2_hi = crate::Bf16::from_f32(std::f32::consts::LN_2).to_f32();
    let ln2_lo = crate::Bf16::from_f32((std::f64::consts::LN_2 - ln2_hi as f64) as f32).to_f32();
    for part in [ln2_hi, ln2_lo] {
        broadcast(a, k, part);
        a.emit(vmsc(r, r, bits, k, e.mode));
    }
    // 2^n in bf16 is the low half of 1.5 * 2^23 + 127 * 128 + 128 n.
    let (s, lows) = (X(9), X(8));
    load_acc(a, e, t, MAGIC_EXP);
    broadcast(a, k, 128.0);
    a.emit(vmac(t, t, bits, k, e.mode));
    a.emit(vmov_x(lows, quarter(t, 0)));
    a.emit(vmov_x(s, quarter(t, 1)));
    a.emit(vshuffle(s, lows, s, e.even));
    // exp(r) by degree-3 polynomial, then times 2^n.
    a.emit(vconv_bf16_x(X(0), value(r)));
    let degree = EXP_COEFFICIENTS.len() as i32 - 1;
    load_acc(a, e, d, EXP + 64 * degree);
    for k in (0..degree).rev() {
        a.emit(vconv_bf16_x(X(1), value(d)));
        load_acc(a, e, d, EXP + 64 * k);
        a.emit(vmac(d, d, X(1), X(0), e.mode));
    }
    a.emit(vconv_bf16_x(X(1), value(d)));
    a.emit(vmul(d, X(1), s, e.mode));
}

/// `d = 1 / y`, by Newton's method from a guess out of the bits of `y`,
/// through the accumulators `r` and `t`. `d` may be `y`.
pub fn reciprocal(a: &mut Assembler, e: Env, d: Reg, y: Reg, [r, t]: [Reg; 2]) {
    let (b0, b1, magic) = (X(6), X(7), X(8));
    a.emit(vmov_x(b0, quarter(y, 0)));
    a.emit(vmov_x(b1, quarter(y, 1)));
    load_x(a, e, magic, RECIPROCAL_MAGIC);
    a.emit(vsub32(b0, magic, b0));
    a.emit(vsub32(b1, magic, b1));
    a.emit(vmov_x(quarter(r, 0), b0));
    a.emit(vmov_x(quarter(r, 1), b1));
    a.emit(vconv_bf16_x(X(0), value(y)));
    // From here `d` is free, even if it is `y`.
    for _ in 0..2 {
        a.emit(vconv_bf16_x(X(1), value(r)));
        a.emit(vmul(t, X(0), X(1), e.mode));
        load_acc(a, e, d, TWO);
        a.emit(vsub(t, d, t, e.mode));
        a.emit(vconv_bf16_x(X(2), value(t)));
        a.emit(vmul(r, X(1), X(2), e.mode));
    }
    a.emit(vmov_dm(d, r));
}

/// `d = 1 / sqrt(2 h)` for `h` the same in all lanes, by Newton's method
/// from a guess out of the bits of `h`, through the accumulators `c` and
/// `t`. Scalar registers `bits` and `magic` get clobbered.
pub fn reciprocal_sqrt(
    a: &mut Assembler,
    e: Env,
    [d, h]: [Reg; 2],
    [c, t]: [Reg; 2],
    [bits, magic]: [Reg; 2],
) {
    // Out through memory, as all lanes hold the same bits.
    a.emit(vmov_x(X(8), quarter(h, 0)));
    first_lane(a, e, bits, X(8));
    a.emit(movxm(magic, RECIPROCAL_SQRT_MAGIC));
    a.emit(lshl(bits, bits, e.minus_one));
    a.emit(sub(bits, magic, bits));
    a.emit(vbcst32(X(8), bits));
    a.emit(vmov_x(quarter(d, 0), X(8)));
    a.emit(vmov_x(quarter(d, 1), X(8)));
    // y (3/2 - h y^2)
    a.emit(vconv_bf16_x(X(0), value(h)));
    load_acc(a, e, c, THREE_HALVES);
    for _ in 0..2 {
        a.emit(vconv_bf16_x(X(1), value(d)));
        a.emit(vmul(t, X(1), X(1), e.mode));
        a.emit(vconv_bf16_x(X(2), value(t)));
        a.emit(vmul(t, X(0), X(2), e.mode));
        a.emit(vsub(t, c, t, e.mode));
        a.emit(vconv_bf16_x(X(2), value(t)));
        a.emit(vmul(d, X(1), X(2), e.mode));
    }
}

/// The scalar `d` = the first 32 bits of the vector `v`.
pub fn first_lane(a: &mut Assembler, e: Env, d: Reg, v: Reg) {
    let offset = SCRATCH - POINTER as i32;
    match v {
        W(_) => a.emit(vst(v, e.constants, offset)),
        _ => a.emit(vst_x(v, e.constants, offset)),
    }
    a.emit(lda(d, e.constants, offset));
}

/// `d` = the greatest of the 32 lanes of `bf16` in `v`, in the first lane.
/// `shift` gets clobbered.
pub fn max_lanes(a: &mut Assembler, e: Env, d: Reg, v: Reg, shift: Reg) {
    let rotated = X(9);
    a.emit(vmov_x(d, v));
    a.emit(mova(shift, 32));
    for _ in 0..5 {
        a.emit(vshift(rotated, d, d, shift));
        a.emit(vmax_bf16(d, d, rotated));
        a.emit(lshl(shift, shift, e.minus_one));
    }
}

/// The first quarter of `d` = the sum of the lanes of quarter `i` of `v`,
/// in every lane, through the accumulator `t`. `shift` gets clobbered.
pub fn sum_quarter(a: &mut Assembler, e: Env, d: Reg, v: Reg, i: u8, t: Reg, shift: Reg) {
    let (lanes, rotated) = (X(8), X(9));
    a.emit(vmov_x(lanes, quarter(v, i)));
    a.emit(vmov_x(quarter(d, 0), lanes));
    a.emit(mova(shift, 32));
    for _ in 0..4 {
        a.emit(vshift(rotated, lanes, lanes, shift));
        a.emit(vmov_x(quarter(t, 0), rotated));
        a.emit(vadd(d, d, t, e.mode));
        a.emit(vmov_x(lanes, quarter(d, 0)));
        a.emit(lshl(shift, shift, e.minus_one));
    }
}

/// `d` = the sum of the 32 lanes of `v`, in every lane, through the
/// accumulator `t`. `shift` gets clobbered.
pub fn sum_lanes(a: &mut Assembler, e: Env, d: Reg, v: Reg, t: Reg, shift: Reg) {
    let lanes = X(8);
    a.emit(vmov_x(lanes, quarter(v, 1)));
    a.emit(vmov_x(quarter(t, 0), lanes));
    a.emit(vmov_x(lanes, quarter(v, 0)));
    a.emit(vmov_x(quarter(d, 0), lanes));
    a.emit(vadd(d, d, t, e.mode));
    sum_quarter(a, e, d, d, 0, t, shift);
    a.emit(vmov_x(quarter(d, 1), X(8)));
}

// The constant table: 64-byte entries, at these byte offsets.
const MAGIC: i32 = 0;
const MAGIC_EXP: i32 = 64;
const TWO: i32 = 2 * 64;
const THREE_HALVES: i32 = 3 * 64;
pub const ONE: i32 = 4 * 64;
pub const SIGN: i32 = 5 * 64;
const HIGHEST: i32 = 6 * 64;
const LOWEST: i32 = 7 * 64;
/// Where the pointer points, for scalar loads to reach.
const SCRATCH: i32 = 8 * 64;
/// Coefficients of `exp(r)` on `|r| <= ln(2) / 2`.
const EXP: i32 = 9 * 64;
const EXP_COEFFICIENTS: [f32; 4] = [1.0, 1.0, 0.5, 1.0 / 6.0];
const RECIPROCAL_MAGIC: i32 = 13 * 64;
pub const TABLE_BYTES: u32 = 14 * 64;
/// For `1 / sqrt(m)` from the bits of `m / 2`.
const RECIPROCAL_SQRT_MAGIC: u32 = 0x5F37_59DF - (1 << 22);
const _: () = assert!(SCRATCH == POINTER as i32);

/// The constant table, as words.
pub fn table() -> Vec<u32> {
    let f32s = |v: f32| [v.to_bits(); 16];
    let magic = 1.5 * (1 << 23) as f32;
    let mut words = Vec::new();
    words.extend(f32s(magic));
    words.extend(f32s(magic + (127 * 128) as f32));
    words.extend(f32s(2.0));
    words.extend(f32s(1.5));
    words.extend(f32s(1.0));
    words.extend([1 << 31; 16]);
    words.extend(f32s(80.0));
    words.extend(f32s(-80.0));
    words.extend([0; 16]);
    for c in EXP_COEFFICIENTS {
        words.extend(f32s(c));
    }
    words.extend([0x7EF3_11C3; 16]);
    assert_eq!(words.len() * 4, TABLE_BYTES as usize);
    words
}
