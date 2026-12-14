//! `f32` arithmetic on 16 lanes.
//!
//! AIE2 multiplies only `bf16`, into `f32` accumulators. A factor is split
//! into three `bf16` parts that sum to it exactly, and a product adds the six
//! partial products above the rounding error of `f32`. The multiplier adds
//! lanes `i` and `i + 16` of its operands, so the parts are laid out to take
//! two partial products per instruction.
//!
//! Values live in 512-bit accumulators. Functions of one value at a time
//! use `X(0..11)`, `Bm(10..18)`, `R(17)`, `R(26)` and `P(4)` as scratch,
//! and keep their inputs. Those of several take the registers of a
//! [`Chain`] for each, so that their chains of latency overlap, and the
//! same scalars.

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
    /// Points 1 KiB into the [constant table](table).
    pub constants: Reg,
    /// 512 bits of zeros.
    pub zeros: Reg,
    /// The scalar -1.
    pub minus_one: Reg,
}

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

/// A factor's parts `h + m + l` as `[h|h]`, `[m|m]`, `[h|l]`.
#[derive(Clone, Copy)]
pub struct Left(pub [Reg; 3]);
/// A factor's parts as `[h|m]`, `[l|h]`.
#[derive(Clone, Copy)]
pub struct Right(pub [Reg; 2]);

/// Registers of one of the values that a function takes together with
/// others: parts of its factors, and accumulators, the first two for
/// splits and the rest for what the function keeps between steps.
#[derive(Clone, Copy)]
pub struct Chain {
    pub left: Left,
    pub right: Right,
    pub accs: [Reg; 5],
}

const L0: Left = Left([X(0), X(1), X(2)]);
const L1: Left = Left([X(5), X(6), X(7)]);
const R0: Right = Right([X(3), X(4)]);
const SPLIT: [Reg; 2] = [Bm(16), Bm(17)];
/// The registers of one value at a time.
const CHAIN: Chain = Chain {
    left: L0,
    right: R0,
    accs: [SPLIT[0], SPLIT[1], Bm(10), Bm(11), Bm(12)],
};
const COUNT: Reg = R(26);
const MASK: Reg = R(17);
const COEFFICIENT: Reg = P(4);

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

/// Splits `v` into either layout, or both.
pub fn split(a: &mut Assembler, e: Env, v: Reg, left: Option<Left>, right: Option<Right>) {
    split_by(a, e, v, left, right, SPLIT);
}

/// [`split`] through the accumulators `temps`.
fn split_by(
    a: &mut Assembler,
    e: Env,
    v: Reg,
    left: Option<Left>,
    right: Option<Right>,
    [f, r]: [Reg; 2],
) {
    let (h, m, l) = match (left, right) {
        (Some(Left([a1, a2, a3])), _) => (low(a1), low(a2), high(a3)),
        (None, Some(Right([b1, b3]))) => (low(b1), high(b1), low(b3)),
        (None, None) => return,
    };
    parts(a, e, v, [h, m, l], [f, r]);
    let mut copies = Vec::new();
    if let Some(Left([a1, a2, a3])) = left {
        copies.extend([(high(a1), h), (high(a2), m), (low(a3), h)]);
    }
    if let Some(Right([b1, b3])) = right {
        copies.extend([(low(b1), h), (high(b1), m), (low(b3), l), (high(b3), h)]);
    }
    for (d, s) in copies {
        if d != s {
            a.emit(vmov(d, s));
        }
    }
}

/// The parts `h + m + l` of `v`, each in a 256-bit register, through the
/// accumulators `temps`.
pub fn parts(a: &mut Assembler, e: Env, v: Reg, [h, m, l]: [Reg; 3], [f, r]: [Reg; 2]) {
    a.emit(vconv_bf16(h, v));
    a.emit(vconv_f32(f, h));
    a.emit(vsub(r, v, f, e.f32));
    a.emit(vconv_bf16(m, r));
    a.emit(vconv_f32(f, m));
    a.emit(vsub(r, r, f, e.f32));
    a.emit(vconv_bf16(l, r));
}

pub fn split_left(a: &mut Assembler, e: Env, v: Reg, left: Left) {
    split(a, e, v, Some(left), None);
}

pub fn split_right(a: &mut Assembler, e: Env, v: Reg, right: Right) {
    split(a, e, v, None, Some(right));
}

/// `d = acc + l r`, or `l r`.
pub fn product(a: &mut Assembler, e: Env, d: Reg, acc: Option<Reg>, l: Left, r: Right) {
    let (Left([a1, a2, a3]), Right([b1, b3])) = (l, r);
    a.emit(match acc {
        Some(acc) => vmac(d, acc, a1, b1, e.bf16),
        None => vmul(d, a1, b1, e.bf16),
    });
    a.emit(vmac(d, d, a2, b1, e.bf16));
    a.emit(vmac(d, d, a3, b3, e.bf16));
}

/// `d = acc - l r`.
pub fn product_sub(a: &mut Assembler, e: Env, d: Reg, acc: Reg, l: Left, r: Right) {
    let (Left([a1, a2, a3]), Right([b1, b3])) = (l, r);
    a.emit(vmsc(d, acc, a1, b1, e.bf16));
    a.emit(vmsc(d, d, a2, b1, e.bf16));
    a.emit(vmsc(d, d, a3, b3, e.bf16));
}

/// `d = x y`.
pub fn multiply(a: &mut Assembler, e: Env, d: Reg, x: Reg, y: Reg) {
    multiplies(a, e, &[(CHAIN, d, x, y)]);
}

/// `d = x y` for each `(chain, d, x, y)`.
pub fn multiplies(a: &mut Assembler, e: Env, values: &[(Chain, Reg, Reg, Reg)]) {
    for &(c, d, x, y) in values {
        let temps = [c.accs[0], c.accs[1]];
        split_by(a, e, x, Some(c.left), None, temps);
        split_by(a, e, y, None, Some(c.right), temps);
        product(a, e, d, None, c.left, c.right);
    }
}

/// `d = x x`.
pub fn square(a: &mut Assembler, e: Env, d: Reg, acc: Option<Reg>, x: Reg) {
    split(a, e, x, Some(L0), Some(R0));
    product(a, e, d, acc, L0, R0);
}

/// `d = v b` for `b` in `bf16`, as `[b|b]` and `[b|0]`.
pub fn scale(a: &mut Assembler, e: Env, d: Reg, v: Reg, pair: Reg, single: Reg) {
    scale_by(a, e, CHAIN, d, v, [pair, single]);
}

fn scale_by(a: &mut Assembler, e: Env, c: Chain, d: Reg, v: Reg, [pair, single]: [Reg; 2]) {
    split_by(a, e, v, Some(c.left), None, [c.accs[0], c.accs[1]]);
    a.emit(vmul(d, c.left.0[2], pair, e.bf16));
    a.emit(vmac(d, d, c.left.0[1], single, e.bf16));
}

pub fn load_acc(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    a.emit(vlda_acc(acc_low(d), e.constants, offset - 1024));
    a.emit(vlda_acc(acc_high(d), e.constants, offset - 1024 + 32));
}

pub fn load_x(a: &mut Assembler, e: Env, d: Reg, offset: i32) {
    a.emit(vlda(low(d), e.constants, offset - 1024));
    a.emit(vlda(high(d), e.constants, offset - 1024 + 32));
}

fn load_right(a: &mut Assembler, e: Env, Right([b1, b3]): Right, offset: i32) {
    load_x(a, e, b1, offset);
    load_x(a, e, b3, offset + 64);
}

/// `d = exp(±x)` for each `(chain, d, x)`, with the parts `k` and the
/// accumulator `c` for constants: none of the chains' first four
/// accumulators, nor parts but the second of their right ones.
pub fn exps(
    a: &mut Assembler,
    e: Env,
    values: &[(Chain, Reg, Reg)],
    negate: bool,
    k: Right,
    c: Reg,
) {
    // Floats in order are signed integers in order when positive, and
    // unsigned ones in reverse when negative.
    for &(chain, _, x) in values {
        let ([pair, single], r) = (chain.right.0, chain.accs[2]);
        a.emit(vmov_x(pair, x));
        if negate {
            load_x(a, e, single, SIGN);
            a.emit(vsub32(pair, pair, single));
        }
        load_x(a, e, single, HIGHEST);
        a.emit(vmin(pair, MASK, pair, single, true));
        load_x(a, e, single, LOWEST);
        a.emit(vmin(pair, MASK, pair, single, false));
        a.emit(vmov_x(r, pair));
    }
    // x = n ln(2) + r, with n an integer and |r| <= ln(2) / 2: ln(2) in
    // four parts, the first of which n times takes exactly.
    load_right(a, e, k, LOG2E);
    load_acc(a, e, c, MAGIC);
    for &(chain, n, _) in values {
        let (r, bits) = (chain.accs[2], chain.right.0[0]);
        split_by(
            a,
            e,
            r,
            Some(chain.left),
            None,
            [chain.accs[0], chain.accs[1]],
        );
        product(a, e, n, None, chain.left, k);
        a.emit(vadd(n, n, c, e.f32));
        a.emit(vsub(n, n, c, e.f32));
        a.emit(vconv_bf16(low(bits), n));
        a.emit(vmov(high(bits), low(bits)));
    }
    for part in LN2 {
        load_x(a, e, k.0[0], part);
        for &(chain, _, _) in values {
            let (r, bits) = (chain.accs[2], chain.right.0[0]);
            a.emit(vmsc(r, r, bits, k.0[0], e.bf16));
        }
    }
    // 2^n in bf16 is the low half of 1.5 * 2^23 + 127 * 128 + 128 n.
    load_acc(a, e, c, MAGIC_EXP);
    load_x(a, e, k.0[0], C128);
    for &(chain, _, _) in values {
        let (s, bits) = (chain.accs[3], chain.right.0[0]);
        a.emit(vmac(s, c, bits, k.0[0], e.bf16));
    }
    // exp(r) by its polynomial, then times 2^n.
    let degree = EXP_COEFFICIENTS.len() as i32 - 1;
    for &(chain, p, _) in values {
        let temps = [chain.accs[0], chain.accs[1]];
        split_by(a, e, chain.accs[2], None, Some(chain.right), temps);
        load_acc(a, e, p, EXP + 64 * degree);
    }
    a.emit(mov(COEFFICIENT, e.constants));
    a.emit(padda(COEFFICIENT, EXP + 64 * (degree - 1) - 1024));
    repeat(a, degree, |a| {
        a.emit(vlda_acc(acc_low(c), COEFFICIENT, 0));
        a.emit(vlda_acc(acc_high(c), COEFFICIENT, 32));
        a.emit(padda(COEFFICIENT, -64));
        for &(chain, p, _) in values {
            split_by(
                a,
                e,
                p,
                Some(chain.left),
                None,
                [chain.accs[0], chain.accs[1]],
            );
            product(a, e, p, Some(c), chain.left, chain.right);
        }
    });
    for &(chain, d, _) in values {
        let [pair, single] = chain.right.0;
        a.emit(vmov_x(single, chain.accs[3]));
        a.emit(vshuffle(pair, single, single, e.even));
        a.emit(vmov(low(single), low(pair)));
        a.emit(vmov(high(single), low(e.zeros)));
        scale_by(a, e, chain, d, d, [pair, single]);
    }
}

/// `d = 1 / y`, by Newton's method from a guess out of the bits of `y`.
pub fn reciprocal(a: &mut Assembler, e: Env, d: Reg, y: Reg) {
    reciprocals(a, e, &[(CHAIN, d, y)]);
}

/// `d = 1 / y` for each `(chain, d, y)`.
pub fn reciprocals(a: &mut Assembler, e: Env, values: &[(Chain, Reg, Reg)]) {
    for &(chain, _, y) in values {
        let ([bits, magic], r) = (chain.right.0, chain.accs[2]);
        a.emit(vmov_x(bits, y));
        load_x(a, e, magic, RECIPROCAL_MAGIC);
        a.emit(vsub32(bits, magic, bits));
        a.emit(vmov_x(r, bits));
    }
    repeat(a, 3, |a| {
        for &(chain, _, y) in values {
            let [split, _, r, t, two] = chain.accs;
            split_by(a, e, y, Some(chain.left), None, [two, t]);
            split_by(a, e, r, None, Some(chain.right), [split, chain.accs[1]]);
            product(a, e, t, None, chain.left, chain.right);
            load_acc(a, e, two, TWO);
            a.emit(vsub(t, two, t, e.f32));
            split_by(a, e, t, Some(chain.left), None, [split, chain.accs[1]]);
            product(a, e, r, None, chain.left, chain.right);
        }
    });
    for &(chain, d, _) in values {
        if d != chain.accs[2] {
            a.emit(vmov_x(chain.right.0[0], chain.accs[2]));
            a.emit(vmov_x(d, chain.right.0[0]));
        }
    }
}

/// `d = 1 / sqrt(2 h)` for `h` the same in all lanes, by Newton's method
/// from a guess out of the bits of `h`. Scalar registers `bits` and `magic`
/// get clobbered.
pub fn reciprocal_sqrt(a: &mut Assembler, e: Env, d: Reg, h: Reg, [bits, magic]: [Reg; 2]) {
    // Out through memory, as all lanes hold the same bits.
    a.emit(vmov_x(X(8), h));
    first_lane(a, e, bits, low(X(8)));
    a.emit(lda(magic, e.constants, RECIPROCAL_SQRT_MAGIC - 1024));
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
    a.emit(padda(lane, SCRATCH - 1024));
    a.emit(vmov_x(X(8), h));
    a.emit(vst(low(X(8)), lane, 0));
    a.emit(vst(high(X(8)), lane, 32));
    a.emit(lda(magic, e.constants, RECIPROCAL_SQRT_MAGIC - 1024));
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
    // y (3/2 - h y^2)
    split_left(a, e, h, L1);
    load_acc(a, e, c, THREE_HALVES);
    repeat(a, 3, |a| {
        split(a, e, y, Some(L0), Some(R0));
        product(a, e, t, None, L0, R0);
        split_right(a, e, t, R0);
        product(a, e, t, None, L1, R0);
        a.emit(vsub(t, c, t, e.f32));
        split_right(a, e, t, R0);
        product(a, e, y, None, L0, R0);
    });
    a.emit(vmov_x(X(8), y));
    a.emit(vmov_x(d, X(8)));
}

/// The scalar `d` = the first 32 bits of the 256-bit `v`.
pub fn first_lane(a: &mut Assembler, e: Env, d: Reg, v: Reg) {
    a.emit(vst(v, e.constants, SCRATCH - 1024));
    a.emit(lda(d, e.constants, SCRATCH - 1024));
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
// reach only the entries 1 KiB in, where the pointer is.
const MAGIC: i32 = 0;
const MAGIC_EXP: i32 = 64;
pub const TWO: i32 = 2 * 64;
const THREE_HALVES: i32 = 3 * 64;
const C128: i32 = 4 * 64;
pub const RECIPROCAL_MAGIC: i32 = 5 * 64;
pub const ONE: i32 = 6 * 64;
/// Coefficients of `exp(r)` for `|r| <= ln(2) / 2`, from `r^0` to `r^5`:
/// its polynomial through 6 Chebyshev nodes, within `1.1e-7` of it.
const EXP: i32 = 7 * 64;
const EXP_COEFFICIENTS: [f64; 6] = [
    1.000_000_075_454_897,
    1.000_000_010_771_57,
    0.499_988_693_783_032,
    0.166_665_052_604_085_5,
    0.041_917_507_249_632_38,
    0.008_369_148_490_818_804,
];
const SIGN: i32 = 13 * 64;
const SCRATCH: i32 = 14 * 64;
const RECIPROCAL_SQRT_MAGIC: i32 = 15 * 64;
const HIGHEST: i32 = 16 * 64;
const LOWEST: i32 = 17 * 64;
/// `ln(2)` in `bf16` parts, as `[h|0]`, `[m|l]`, `[k|0]`.
const LN2: [i32; 3] = [18 * 64, 19 * 64, 20 * 64];
/// A right split, two entries.
const LOG2E: i32 = 21 * 64;
/// High bytes that make bytes below 16 into `bf16` numbers: `128 + n` for
/// the first 32 lanes, `16 (128 + n)` for the last 32.
pub const NIBBLES: i32 = 23 * 64;
pub const TABLE_BYTES: u32 = 24 * 64;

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
    // Parts in bf16 that sum to `v`.
    let parts = |mut v: f64| {
        [0; 4].map(|_| {
            let part = Bf16::from_f32(v as f32).to_f32();
            v -= part as f64;
            part
        })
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
        words.extend(f32s(c as f32));
    }
    words.extend([1 << 31; 16]);
    words.extend([0; 16]);
    // For `1 / sqrt(m)` from the bits of `m / 2`.
    words.extend([0x5F37_59DF - (1 << 22); 16]);
    words.extend(f32s(80.0));
    words.extend(f32s(-80.0));
    let [h, m, l, k] = parts(std::f64::consts::LN_2);
    words.extend(bf16s(h, 0.0).chain(bf16s(m, l)).chain(bf16s(k, 0.0)));
    let [h, m, l, _] = parts(std::f64::consts::LOG2_E);
    words.extend(bf16s(h, m).chain(bf16s(l, h)));
    words.extend([0x4343_4343; 8].into_iter().chain([0x4545_4545; 8]));
    assert_eq!(words.len() * 4, TABLE_BYTES as usize);
    words
}
