//! `bf16` arithmetic on 16 lanes, into `f32` accumulators.
//!
//! AIE2 multiplies `bf16` into `f32` accumulators, adding lanes `i` and
//! `i + 16` of its operands. Values live in 512-bit accumulators and convert
//! to `bf16` in the low half of a vector register, with zeros in the high
//! half, for one product per instruction.
//!
//! Functions use `X(0..10)`, `Bm(10..15)`, `R(17)` and `R(26)` as scratch,
//! and keep their inputs.

use crate::aie2::{
    Assembler,
    isa::{Reg::*, *},
};

/// Registers that routines rely on, set up by the caller.
#[derive(Clone, Copy)]
pub struct Env {
    /// Multiplier mode for `bf16` lane pairs.
    pub bf16: Reg,
    /// Accumulator mode for `f32` sums.
    pub f32: Reg,
    /// Shuffle mode [`shuffle::EVEN_16`].
    pub even: Reg,
    /// Points [`POINTER`] bytes into the [constant table](table).
    pub constants: Reg,
    /// 512 bits of zeros.
    pub zeros: Reg,
    /// The scalar -1.
    pub minus_one: Reg,
}

/// Where the pointer to the constant table points, for scalar loads to reach
/// its scratch and magic constants.
pub const POINTER: u32 = 1024;

pub fn low(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n),
        _ => unreachable!(),
    }
}

pub fn high(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n + 1),
        _ => unreachable!(),
    }
}

const COUNT: Reg = R(26);
const MASK: Reg = R(17);

fn acc_low(reg: Reg) -> Reg {
    match reg {
        Bm(n) => Am(2 * n),
        _ => unreachable!(),
    }
}

fn acc_high(reg: Reg) -> Reg {
    match reg {
        Bm(n) => Am(2 * n + 1),
        _ => unreachable!(),
    }
}

/// Runs `body` `count` times.
fn repeat(a: &mut Assembler, count: i32, body: impl FnOnce(&mut Assembler)) {
    a.emit(mova(COUNT, count));
    let top = a.label();
    a.bind(top);
    body(a);
    a.emit(add_imm(COUNT, COUNT, -1));
    a.emit(jnz(COUNT, top));
}

/// `d = [bf16(v) | 0]`.
pub fn bf16(a: &mut Assembler, e: Env, d: Reg, v: Reg) {
    a.emit(vconv_bf16(low(d), v));
    a.emit(vmov(high(d), low(e.zeros)));
}

/// `d = [1 | 0]` in `bf16`, through the scalar `s`.
pub fn ones(a: &mut Assembler, e: Env, d: Reg, s: Reg) {
    a.emit(movxm(s, 0x3F80));
    a.emit(vbcst16(d, s));
    a.emit(vmov(high(d), low(e.zeros)));
}

/// `[h | 0]` and `[l | 0]`: `v` in two `bf16` parts, whose sum is within
/// about 2^-16 of it. The accumulator `t`, which may be `v`, gets `v - h`;
/// `one` is [`ones`].
pub fn split(a: &mut Assembler, e: Env, [h, l]: [Reg; 2], v: Reg, t: Reg, one: Reg) {
    bf16(a, e, h, v);
    a.emit(vmsc(t, v, h, one, e.bf16));
    bf16(a, e, l, t);
}

/// `d = x y` within about 2^-16, for `x` and `y` in two `bf16` parts
/// each, as [`split`] makes them.
pub fn product(a: &mut Assembler, e: Env, d: Reg, [xh, xl]: [Reg; 2], [yh, yl]: [Reg; 2]) {
    a.emit(vmul(d, xh, yh, e.bf16));
    a.emit(vmac(d, d, xh, yl, e.bf16));
    a.emit(vmac(d, d, xl, yh, e.bf16));
}

/// `d = x y` for up to two `(d, x, y)` pairs.
pub fn multiplies(a: &mut Assembler, e: Env, values: &[(Reg, Reg, Reg)]) {
    for (i, &(d, x, y)) in values.iter().enumerate() {
        let (xb, yb) = (X(2 * i as u8), X(2 * i as u8 + 1));
        bf16(a, e, xb, x);
        bf16(a, e, yb, y);
        a.emit(vmul(d, xb, yb, e.bf16));
    }
}

/// `d = acc + x^2`, or `x^2`.
pub fn square(a: &mut Assembler, e: Env, d: Reg, acc: Option<Reg>, x: Reg) {
    bf16(a, e, X(0), x);
    a.emit(match acc {
        Some(acc) => vmac(d, acc, X(0), X(0), e.bf16),
        None => vmul(d, X(0), X(0), e.bf16),
    });
}

/// `d = v w` for `w` in `bf16` as `[w | 0]`.
pub fn scale(a: &mut Assembler, e: Env, d: Reg, v: Reg, w: Reg) {
    bf16(a, e, X(0), v);
    a.emit(vmul(d, X(0), w, e.bf16));
}

pub fn load_acc(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    a.emit(vlda_acc(acc_low(d), e.constants, offset - POINTER as i32));
    a.emit(vlda_acc(
        acc_high(d),
        e.constants,
        offset - POINTER as i32 + 32,
    ));
}

pub fn load_x(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    a.emit(vlda(low(d), e.constants, offset - POINTER as i32));
    a.emit(vlda(high(d), e.constants, offset - POINTER as i32 + 32));
}

/// `d = exp(±x)` for up to two `(d, x)` pairs.
pub fn exps(a: &mut Assembler, e: Env, values: &[(Reg, Reg)], negate: bool) {
    let r = [Bm(10), Bm(12)];
    let s = [Bm(11), Bm(13)];
    let c = Bm(14);
    let bits = [X(0), X(2)];
    let rb = [X(1), X(3)];
    let p = [X(4), X(5)];
    let (k, tmp) = (X(6), X(7));

    // Clamp ±x to [-80, 80] in `r[i]`.
    for (i, &(_, x)) in values.iter().enumerate() {
        a.emit(vmov_x(k, x));
        if negate {
            load_x(a, e, tmp, SIGN);
            a.emit(vsub32(k, k, tmp));
        }
        load_x(a, e, tmp, HIGHEST);
        a.emit(vmin(k, MASK, k, tmp, true));
        load_x(a, e, tmp, LOWEST);
        a.emit(vmin(k, MASK, k, tmp, false));
        a.emit(vmov_x(r[i], k));
    }
    // x = n ln(2) + r, with n an integer and |r| <= ln(2) / 2.
    load_x(a, e, k, LOG2E);
    load_acc(a, e, c, MAGIC);
    for (i, &(d, _)) in values.iter().enumerate() {
        bf16(a, e, p[i], r[i]);
        a.emit(vmul(d, p[i], k, e.bf16));
        a.emit(vadd(d, d, c, e.f32));
        a.emit(vsub(d, d, c, e.f32));
        a.emit(vconv_bf16(low(bits[i]), d));
        a.emit(vmov(high(bits[i]), low(bits[i])));
    }
    load_x(a, e, k, LN2);
    for i in 0..values.len() {
        a.emit(vmsc(r[i], r[i], bits[i], k, e.bf16));
    }
    // 2^n in bf16 is the low half of 1.5 * 2^23 + 127 * 128 + 128 n.
    load_acc(a, e, c, MAGIC_EXP);
    load_x(a, e, k, C128);
    for i in 0..values.len() {
        a.emit(vmac(s[i], c, bits[i], k, e.bf16));
    }
    // exp(r) by a degree-3 polynomial, then times 2^n.
    let degree = EXP_COEFFICIENTS.len() as i32 - 1;
    for (i, &(d, _)) in values.iter().enumerate() {
        bf16(a, e, rb[i], r[i]);
        load_acc(a, e, d, EXP + 64 * degree);
    }
    for deg in (0..degree).rev() {
        load_acc(a, e, c, EXP + 64 * deg);
        for (i, &(d, _)) in values.iter().enumerate() {
            bf16(a, e, p[i], d);
            a.emit(vmac(d, c, p[i], rb[i], e.bf16));
        }
    }
    for (i, &(d, _)) in values.iter().enumerate() {
        a.emit(vmov_x(tmp, s[i]));
        a.emit(vshuffle(k, tmp, tmp, e.even));
        a.emit(vmov(high(k), low(e.zeros)));
        bf16(a, e, p[i], d);
        a.emit(vmul(d, p[i], k, e.bf16));
    }
}

/// `d = 1 / y`, by Newton's method from a guess out of the bits of `y`.
pub fn reciprocal(a: &mut Assembler, e: Env, d: Reg, y: Reg) {
    reciprocals(a, e, &[(d, y)]);
}

/// `d = 1 / y` for up to two `(d, y)` pairs.
pub fn reciprocals(a: &mut Assembler, e: Env, values: &[(Reg, Reg)]) {
    let r = [Bm(10), Bm(12)];
    let t = [Bm(11), Bm(13)];
    let two = Bm(14);
    let yb = [X(0), X(2)];
    let rb = [X(1), X(3)];
    let tb = [X(4), X(5)];
    let magic = X(6);

    load_x(a, e, magic, RECIPROCAL_MAGIC);
    for (i, &(_, y)) in values.iter().enumerate() {
        a.emit(vmov_x(tb[i], y));
        a.emit(vsub32(tb[i], magic, tb[i]));
        a.emit(vmov_x(r[i], tb[i]));
        bf16(a, e, yb[i], y);
    }
    load_acc(a, e, two, TWO);
    for _ in 0..2 {
        for i in 0..values.len() {
            bf16(a, e, rb[i], r[i]);
            a.emit(vmsc(t[i], two, yb[i], rb[i], e.bf16));
            bf16(a, e, tb[i], t[i]);
            a.emit(vmul(r[i], rb[i], tb[i], e.bf16));
        }
    }
    for (i, &(d, _)) in values.iter().enumerate() {
        if d != r[i] {
            a.emit(vmov_x(X(0), r[i]));
            a.emit(vmov_x(d, X(0)));
        }
    }
}

/// `d = 1 / sqrt(2 h)` for `h` the same in all lanes, by Newton's method
/// from a guess out of the bits of `h`. Scalar registers `bits` and `magic`
/// get clobbered.
pub fn reciprocal_sqrt(a: &mut Assembler, e: Env, d: Reg, h: Reg, [bits, magic]: [Reg; 2]) {
    a.emit(vmov_x(X(8), h));
    first_lane(a, e, bits, low(X(8)));
    a.emit(lda(
        magic,
        e.constants,
        RECIPROCAL_SQRT_MAGIC - POINTER as i32,
    ));
    a.emit(lshl(bits, bits, e.minus_one));
    a.emit(sub(bits, magic, bits));
    a.emit(vbcst32(X(8), bits));
    a.emit(vmov_x(GUESS, X(8)));
    newton_reciprocal_sqrt(a, e, d, h);
}

/// [`reciprocal_sqrt`] of each lane of `h`: guesses a lane at a time,
/// through memory, which `lane` points into.
pub fn reciprocal_sqrt_lanes(
    a: &mut Assembler,
    e: Env,
    d: Reg,
    h: Reg,
    [bits, magic]: [Reg; 2],
    lane: Reg,
) {
    a.emit(mov(lane, e.constants));
    a.emit(padda(lane, SCRATCH - POINTER as i32));
    a.emit(vmov_x(X(8), h));
    a.emit(vst(low(X(8)), lane, 0));
    a.emit(vst(high(X(8)), lane, 32));
    a.emit(lda(
        magic,
        e.constants,
        RECIPROCAL_SQRT_MAGIC - POINTER as i32,
    ));
    repeat(a, 16, |a| {
        a.emit(lda(bits, lane, 0));
        a.emit(lshl(bits, bits, e.minus_one));
        a.emit(sub(bits, magic, bits));
        a.emit(st(bits, lane, 0));
        a.emit(padda(lane, 4));
    });
    a.emit(vlda(low(X(8)), lane, -64));
    a.emit(vlda(high(X(8)), lane, -32));
    a.emit(vmov_x(GUESS, X(8)));
    newton_reciprocal_sqrt(a, e, d, h);
}

/// Where the guess of [`newton_reciprocal_sqrt`] goes.
const GUESS: Reg = Bm(10);

/// `d = 1 / sqrt(2 h)` from a guess in [`GUESS`], close for each lane.
fn newton_reciprocal_sqrt(a: &mut Assembler, e: Env, d: Reg, h: Reg) {
    let (y, t, c) = (GUESS, Bm(11), Bm(12));
    let (hb, yb, tb) = (X(0), X(1), X(2));
    // y (3/2 - h y^2)
    bf16(a, e, hb, h);
    load_acc(a, e, c, THREE_HALVES);
    for _ in 0..2 {
        bf16(a, e, yb, y);
        a.emit(vmul(t, yb, yb, e.bf16));
        bf16(a, e, tb, t);
        a.emit(vmsc(t, c, hb, tb, e.bf16));
        bf16(a, e, tb, t);
        a.emit(vmul(y, yb, tb, e.bf16));
    }
    // `bf16` steps leave `y` within about 2^-8: one more from `bf16` parts,
    // as `y + y e` for `e = 1/2 - h y^2`, which is small, brings it to
    // about 2^-16.
    let (one, s) = (X(3), Bm(13));
    let (hp, yp, tp, eb) = ([X(0), X(4)], [X(1), X(5)], [X(2), X(6)], X(7));
    ones(a, e, one, MASK);
    split(a, e, hp, h, s, one);
    split(a, e, yp, y, s, one);
    product(a, e, t, yp, yp);
    split(a, e, tp, t, t, one);
    a.emit(vmsc(s, c, hp[0], tp[0], e.bf16));
    a.emit(vmsc(s, s, hp[0], tp[1], e.bf16));
    a.emit(vmsc(s, s, hp[1], tp[0], e.bf16));
    a.emit(vmsc(s, s, one, one, e.bf16));
    bf16(a, e, eb, s);
    a.emit(vmac(y, y, yp[0], eb, e.bf16));
    a.emit(vmov_x(X(8), y));
    a.emit(vmov_x(d, X(8)));
}

/// The scalar `d` = the first 32 bits of the 256-bit `v`.
pub fn first_lane(a: &mut Assembler, e: Env, d: Reg, v: Reg) {
    a.emit(vst(v, e.constants, SCRATCH - POINTER as i32));
    a.emit(lda(d, e.constants, SCRATCH - POINTER as i32));
}

/// `d` = the greatest of the 32 lanes of `bf16` in `v`, in the first lane,
/// for `v` whose halves are the same. `shift` and `mask` get clobbered.
pub fn max_lanes(a: &mut Assembler, e: Env, d: Reg, v: Reg, [shift, mask]: [Reg; 2]) {
    let rotated = X(9);
    a.emit(vmov_x(d, v));
    a.emit(mova(shift, 16));
    repeat(a, 4, |a| {
        a.emit(vshift(rotated, d, d, shift));
        a.emit(vmax_bf16(d, mask, d, rotated));
        a.emit(lshl(shift, shift, e.minus_one));
    });
}

/// `d` = the sum of the lanes of `v`, in every lane. `shift` gets clobbered.
pub fn sum_lanes(a: &mut Assembler, e: Env, d: Reg, v: Reg, shift: Reg) {
    let (rotated, t) = (X(9), Bm(10));
    a.emit(vmov_x(X(8), v));
    a.emit(vmov_x(d, X(8)));
    a.emit(mova(shift, 32));
    repeat(a, 4, |a| {
        a.emit(vshift(rotated, X(8), X(8), shift));
        a.emit(vmov_x(t, rotated));
        a.emit(vadd(d, d, t, e.f32));
        a.emit(vmov_x(X(8), d));
        a.emit(lshl(shift, shift, e.minus_one));
    });
}

// The constant table: 64-byte entries, at these byte offsets. Scalar loads
// reach only the entries near `POINTER` (1024).
const MAGIC: i32 = 0;
const MAGIC_EXP: i32 = 64;
pub const TWO: i32 = 2 * 64;
const THREE_HALVES: i32 = 3 * 64;
const C128: i32 = 4 * 64;
pub const RECIPROCAL_MAGIC: i32 = 5 * 64;
pub const ONE: i32 = 6 * 64;
/// Coefficients of `exp(r)` for `|r| <= ln(2) / 2`, from `r^0` to `r^3`.
const EXP: i32 = 7 * 64;
const EXP_COEFFICIENTS: [f32; 4] = [1.0, 1.0, 0.5, 1.0 / 6.0];
const SIGN: i32 = 11 * 64;
const HIGHEST: i32 = 12 * 64;
const LOWEST: i32 = 13 * 64;
/// `ln(2)` in two `bf16` parts, as `[h | l]`.
const LN2: i32 = 14 * 64;
const SCRATCH: i32 = 15 * 64;
const RECIPROCAL_SQRT_MAGIC: i32 = 16 * 64;
/// `log2(e)` in `bf16`, as `[h | 0]`.
const LOG2E: i32 = 17 * 64;
/// High bytes that make bytes below 16 into `bf16` numbers: `128 + n` for
/// the first 32 lanes, `16 (128 + n)` for the last 32.
pub const NIBBLES: i32 = 18 * 64;
pub const TABLE_BYTES: u32 = 19 * 64;

/// The constant table, as words.
pub fn table() -> Vec<u32> {
    use crate::Bf16;
    let f32s = |v: f32| [v.to_bits(); 16];
    let bf16s = |low: f32, high: f32| {
        let pair = |v: f32| Bf16::from_f32(v).0 as u32;
        [pair(low) | pair(low) << 16; 8]
            .into_iter()
            .chain([pair(high) | pair(high) << 16; 8])
    };
    let magic = 1.5 * (1 << 23) as f32;
    let mut words = Vec::new();
    words.extend(f32s(magic));
    words.extend(f32s(magic + (127 * 128) as f32));
    words.extend(f32s(2.0));
    words.extend(f32s(1.5));
    words.extend(bf16s(128.0, 0.0));
    words.extend([0x7EF3_11C3; 16]);
    words.extend(f32s(1.0));
    for c in EXP_COEFFICIENTS {
        words.extend(f32s(c));
    }
    words.extend([1 << 31; 16]);
    words.extend(f32s(80.0));
    words.extend(f32s(-80.0));
    let ln2_h = Bf16::from_f32(std::f32::consts::LN_2).to_f32();
    let ln2_l = (std::f64::consts::LN_2 - ln2_h as f64) as f32;
    words.extend(bf16s(ln2_h, ln2_l));
    words.extend([0; 16]);
    // For `1 / sqrt(m)` from the bits of `m / 2`.
    words.extend([0x5F37_59DF - (1 << 22); 16]);
    words.extend(bf16s(std::f32::consts::LOG2_E, 0.0));
    words.extend([0x4343_4343; 8].into_iter().chain([0x4545_4545; 8]));
    assert_eq!(words.len() * 4, TABLE_BYTES as usize);
    words
}
