//! Kernels of the SHAVE cores, generated for the operations of a graph.
//!
//! They take rows of `f32` values in the CMX of their tile, in vectors of 16,
//! and may read and write up to [`SLACK`] bytes past the last row. Their
//! first two arguments are the places of their constants, a vector of each,
//! and of [`SCRATCH_BYTES`] of scratch memory.

use super::shave::{Assembler, Instruction, Integer, Vector};
use crate::ir::Unary;

/// Bytes of a vector register.
const VECTOR: u32 = 64;
pub(crate) const LANES: u32 = 16;
/// Bytes past their values that kernels may touch.
pub(crate) const SLACK: u32 = 512;
pub(crate) const SCRATCH_BYTES: u32 = 256;
/// Values of a row of scores come in multiples of this.
pub(crate) const SCORES: u32 = 64;

/// Registers of every kernel: its arguments, and zero.
const ARGS: u32 = 18;
const ZERO: u32 = 17;
const CONSTANTS: u32 = 16;
const SCRATCH: u32 = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Binary {
    Add,
    Mul,
}

/// A kernel, with what its code is made for; `f32` values by their bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    /// Of `a`, `b` and the result, the vectors of a row, how many rows, and
    /// the bytes from a row of `b` to the next.
    Binary(Binary),
    /// Of `x`, the result and how many vectors.
    Unary(Unary),
    /// Of `x`, the result and how many vectors.
    Affine { scale: u32, offset: u32 },
    /// Of `x`, the weights, the result and how many rows.
    RmsNorm { width: u32, eps: u32 },
    /// Of `x`, rows of cosines then sines, the result, how many rows of
    /// those, and the heads that each turns.
    Rope { width: u32 },
    /// Of scores, the probabilities, the bytes of a row, how many tokens,
    /// the rows of each, the place of a position and what to add to it: the
    /// first token sees as many scores as that and one, the next one more.
    /// If not causal, each sees as many as that.
    Softmax { causal: bool },
}

struct Code {
    a: Assembler,
    constants: Vec<u32>,
}

fn load(dst: u32, base: u32, offset: u32) -> Instruction {
    Instruction::Load { dst, base, offset }
}
fn store(src: u32, base: u32, offset: u32) -> Instruction {
    Instruction::Store { src, base, offset }
}
fn op(op: Vector, dst: u32, a: u32, b: u32) -> Instruction {
    Instruction::Arithmetic { op, dst, a, b }
}
fn add(dst: u32, a: u32, b: u32) -> Instruction {
    op(Vector::Add, dst, a, b)
}
fn sub(dst: u32, a: u32, b: u32) -> Instruction {
    op(Vector::Sub, dst, a, b)
}
fn mul(dst: u32, a: u32, b: u32) -> Instruction {
    op(Vector::Mul, dst, a, b)
}
fn max(dst: u32, a: u32, b: u32) -> Instruction {
    Instruction::Extreme {
        max: true,
        dst,
        a,
        b,
    }
}
fn min(dst: u32, a: u32, b: u32) -> Instruction {
    Instruction::Extreme {
        max: false,
        dst,
        a,
        b,
    }
}

/// `f32` value whose bits minus those of a positive one are near its
/// reciprocal.
const RECIPROCAL: u32 = 0x7EF3_11C7;
const RECIPROCAL_ROOT: u32 = 0x5F37_5A86;
/// Less than any score, with room for what it is added to.
const LEAST: f32 = -1e30;
/// `1.5 * 2^23`: added to a small `f32`, it leaves its integer in the low bits.
const MAGIC: f32 = 12_582_912.0;
/// Of the polynomial of `2^x` in `-0.5..0.5`, from the highest power to the
/// first.
const EXP2: [f32; 5] = [
    0.001_333_355_8,
    0.009_618_129,
    0.055_504_11,
    0.240_226_5,
    std::f32::consts::LN_2,
];

/// Constants of [`exponential`], in the order it takes them, for powers of two
/// up to `most`.
fn exponential_constants(scale: f32, most: f32) -> Vec<u32> {
    let values = [scale * std::f32::consts::LOG2_E, -126.0, most, MAGIC];
    let mut bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    bits.push(MAGIC.to_bits() - 127);
    bits.push(1 << 23);
    bits.extend(EXP2.iter().map(|v| v.to_bits()));
    bits.push(1f32.to_bits());
    bits
}

/// `y = exp(scale * x)`, through temporaries `t` and `p`, by constants at
/// registers `c..`.
fn exponential(x: u32, y: u32, t: u32, p: u32, c: u32) -> Vec<Instruction> {
    let [scale, low, high, magic, bias, power, first] = [0, 1, 2, 3, 4, 5, 6].map(|i| c + i);
    let mut code = vec![
        mul(y, x, scale),
        max(y, y, low),
        min(y, y, high),
        add(t, y, magic),
        // The integer as a power of two, in `t`; what is left of it in `y`.
        sub(p, t, magic),
        op(Vector::SubInteger, t, t, bias),
        sub(y, y, p),
        op(Vector::MulInteger, t, t, power),
        mul(p, y, first),
    ];
    for i in 1..=EXP2.len() as u32 {
        code.push(add(p, p, first + i));
        if i < EXP2.len() as u32 {
            code.push(mul(p, p, y));
        }
    }
    code.push(mul(y, p, t));
    code
}

/// `r = 1 / x` for a positive `x`, through `t`, by constants
/// [`RECIPROCAL`] and 2.
fn reciprocal(x: u32, r: u32, t: u32, guess: u32, two: u32) -> Vec<Instruction> {
    let mut code = vec![op(Vector::SubInteger, r, guess, x)];
    for _ in 0..3 {
        code.extend([mul(t, x, r), sub(t, two, t), mul(r, r, t)]);
    }
    code
}

impl Code {
    /// Starts a kernel: its constants go to the last registers, in order.
    fn new(constants: Vec<u32>) -> (Self, u32) {
        let first = 32 - constants.len() as u32;
        let mut a = Assembler::default();
        a.li32(ZERO, 0);
        a.load(CONSTANTS, ARGS, 0);
        a.load(SCRATCH, ARGS, 1);
        a.settle();
        let loads: Vec<Instruction> = (0..constants.len() as u32)
            .map(|i| load(first + i, CONSTANTS, i))
            .collect();
        a.block(&loads);
        (Self { a, constants }, first)
    }

    /// Argument `index`, past those of every kernel, to `reg`.
    fn arguments(&mut self, regs: &[u32]) {
        for (i, &reg) in regs.iter().enumerate() {
            self.a.load(reg, ARGS, 2 + i as u32);
        }
        self.a.settle();
    }

    /// `body` as many times as `count` says, which counts down to zero: at
    /// least once.
    fn repeat(&mut self, count: u32, body: impl FnOnce(&mut Self)) {
        let next = self.a.label();
        self.a.bind(next);
        body(self);
        self.a.integer_byte(Integer::Sub, count, count, 1);
        self.a.branch_unequal(count, ZERO, next);
    }

    /// `body` unless `reg` is zero.
    fn unless_zero(&mut self, reg: u32, body: impl FnOnce(&mut Self)) {
        let (some, none) = (self.a.label(), self.a.label());
        self.a.branch_unequal(reg, ZERO, some);
        self.a.jump(none);
        self.a.bind(some);
        body(self);
        self.a.bind(none);
    }

    fn set(&mut self, dst: u32, src: u32) {
        self.a.integer_byte(Integer::Add, dst, src, 0);
    }

    /// Adds bytes to a register.
    fn advance(&mut self, reg: u32, bytes: u32) {
        match u8::try_from(bytes) {
            Ok(byte) => self.a.integer_byte(Integer::Add, reg, reg, byte),
            Err(_) => {
                self.a.li32(14, bytes);
                self.a.integer(Integer::Add, reg, reg, 14);
            }
        }
    }

    /// All lanes of `v` reduced, to each of its lanes, through `t`.
    fn across(&mut self, v: u32, t: u32, reduce: fn(u32, u32, u32) -> Instruction) {
        for bytes in [32, 16, 8, 4] {
            self.a.integer_byte(Integer::Add, 14, SCRATCH, bytes);
            self.a.block(&[
                store(v, SCRATCH, 0),
                store(v, SCRATCH, 1),
                load(t, 14, 0),
                reduce(v, v, t),
            ]);
        }
    }

    fn finish(mut self) -> (Vec<u8>, Vec<u32>) {
        self.a.ret();
        (self.a.finish(), self.constants)
    }
}

impl Kernel {
    /// The code of the kernel, and its constants.
    pub(crate) fn generate(self) -> (Vec<u8>, Vec<u32>) {
        match self {
            Self::Binary(op) => binary(op),
            Self::Unary(function) => unary(function),
            Self::Affine { scale, offset } => map(vec![scale, offset], 8, |x, _, c| {
                vec![mul(x, x, c), add(x, x, c + 1)]
            }),
            Self::RmsNorm { width, eps } => rms_norm(width, eps),
            Self::Rope { width } => rope(width),
            Self::Softmax { causal } => softmax(causal),
        }
    }
}

fn binary(function: Binary) -> (Vec<u8>, Vec<u32>) {
    const UNROLL: u32 = 8;
    let (a_at, b_at, out, vectors, rows, step) = (0, 1, 2, 3, 4, 5);
    let (a_now, b_now, out_now, count, row) = (6, 7, 8, 9, 10);
    let (mut code, _) = Code::new(Vec::new());
    code.arguments(&[a_at, b_at, out, vectors, rows, step]);
    code.a.integer_byte(Integer::Shl, row, vectors, 6);
    code.repeat(rows, |code| {
        code.set(a_now, a_at);
        code.set(b_now, b_at);
        code.set(out_now, out);
        code.a
            .integer_byte(Integer::Add, count, vectors, UNROLL as u8 - 1);
        code.a.integer_byte(Integer::Shr, count, count, 3);
        code.repeat(count, |code| {
            let function = match function {
                Binary::Add => add,
                Binary::Mul => mul,
            };
            let each = 0..UNROLL;
            let mut block = Vec::new();
            block.extend(each.clone().map(|i| load(i, a_now, i)));
            block.extend(each.clone().map(|i| load(8 + i, b_now, i)));
            block.extend(each.clone().map(|i| function(16 + i, i, 8 + i)));
            block.extend(each.map(|i| store(16 + i, out_now, i)));
            code.a.block(&block);
            for reg in [a_now, b_now, out_now] {
                code.advance(reg, UNROLL * VECTOR);
            }
        });
        code.a.integer(Integer::Add, a_at, a_at, row);
        code.a.integer(Integer::Add, b_at, b_at, step);
        code.a.integer(Integer::Add, out, out, row);
    });
    code.finish()
}

/// A kernel of a function of each value: `body` gives its code from the
/// register of a vector, which it leaves the result in, the first of two
/// temporaries, and the first constant.
fn map(
    constants: Vec<u32>,
    unroll: u32,
    body: impl Fn(u32, u32, u32) -> Vec<Instruction>,
) -> (Vec<u8>, Vec<u32>) {
    let (x_at, out, count) = (0, 1, 2);
    let (mut code, first) = Code::new(constants);
    code.arguments(&[x_at, out, count]);
    code.a
        .integer_byte(Integer::Add, count, count, unroll as u8 - 1);
    code.a
        .integer_byte(Integer::Shr, count, count, unroll.ilog2() as u8);
    code.repeat(count, |code| {
        let mut block: Vec<Instruction> = (0..unroll).map(|i| load(i, x_at, i)).collect();
        for i in 0..unroll {
            block.extend(body(i, unroll + 3 * i, first));
        }
        block.extend((0..unroll).map(|i| store(i, out, i)));
        code.a.block(&block);
        code.advance(x_at, unroll * VECTOR);
        code.advance(out, unroll * VECTOR);
    });
    code.finish()
}

/// Whether [`unary`] has the function.
pub(crate) fn has(function: Unary) -> bool {
    matches!(
        function,
        Unary::Neg
            | Unary::Abs
            | Unary::Exp
            | Unary::Tanh
            | Unary::Sigmoid
            | Unary::Relu
            | Unary::Silu
            | Unary::GeluTanh
    )
}

fn unary(function: Unary) -> (Vec<u8>, Vec<u32>) {
    let bits = |v: f32| v.to_bits();
    // `1 / (1 + exp(scale x))`, to `t`, by constants past those of the
    // exponential.
    let logistic = |scale: f32| {
        let mut constants = exponential_constants(scale, 126.0);
        constants.extend([RECIPROCAL, bits(2.0)]);
        let one = constants.len() as u32 - 3;
        let code = move |x: u32, t: u32, c: u32| {
            let mut code = exponential(x, t, t + 1, t + 2, c);
            code.push(add(t + 1, t, c + one));
            code.extend(reciprocal(t + 1, t, t + 2, c + one + 1, c + one + 2));
            code
        };
        (constants, code)
    };
    match function {
        Unary::Neg => map(vec![0], 8, |x, _, c| vec![sub(x, c, x)]),
        Unary::Abs => map(vec![0], 8, |x, t, c| vec![sub(t, c, x), max(x, x, t)]),
        Unary::Relu => map(vec![0], 8, |x, _, c| vec![max(x, x, c)]),
        // Up to infinity.
        Unary::Exp => map(exponential_constants(1.0, 128.0), 4, |x, t, c| {
            let mut code = exponential(x, t, t + 1, t + 2, c);
            code.push(max(x, t, t));
            code
        }),
        Unary::Sigmoid | Unary::Silu => {
            let (constants, body) = logistic(-1.0);
            map(constants, 4, |x, t, c| {
                let mut code = body(x, t, c);
                code.push(match function {
                    Unary::Silu => mul(x, x, t),
                    _ => mul(x, t, c + EXP2.len() as u32 + 6),
                });
                code
            })
        }
        Unary::Tanh => {
            // `1 - 2 / (1 + exp(2 x))`.
            let (constants, body) = logistic(2.0);
            let one = constants.len() as u32 - 3;
            map(constants, 4, |x, t, c| {
                let mut code = body(x, t, c);
                code.extend([add(t, t, t), sub(x, c + one, t)]);
                code
            })
        }
        Unary::GeluTanh => {
            // `x sigmoid(2 sqrt(2 / pi) (x + 0.044715 x^3))`.
            let inner = 2.0 * (2.0 / std::f32::consts::PI).sqrt();
            let (mut constants, body) = logistic(-inner);
            let cube = constants.len() as u32;
            constants.push(bits(0.044_715));
            map(constants, 2, |x, t, c| {
                let mut code = vec![
                    mul(t, x, x),
                    mul(t, t, c + cube),
                    mul(t, t, x),
                    add(12 + x, x, t),
                ];
                code.extend(body(12 + x, t, c));
                code.push(mul(x, x, t));
                code
            })
        }
        _ => unreachable!("No kernel of {function:?}"),
    }
}

/// Splits `count` in runs of `unroll`: how many whole ones, and what is left.
fn unrolled(count: u32, unroll: u32) -> (u32, u32) {
    (count / unroll, count % unroll)
}

fn rms_norm(width: u32, eps: u32) -> (Vec<u8>, Vec<u32>) {
    const UNROLL: u32 = 8;
    let vectors = width / LANES;
    let constants = vec![
        (1.0 / width as f32).to_bits(),
        eps,
        0.5f32.to_bits(),
        1.5f32.to_bits(),
    ];
    let (x_at, weights, out, rows) = (0, 1, 2, 3);
    let (x_now, w_now, out_now, count, scalar) = (4, 5, 6, 7, 8);
    let guess = 9;
    let (mut code, c) = Code::new(constants);
    let [inverse, eps, half, three_halves] = [c, c + 1, c + 2, c + 3];
    code.arguments(&[x_at, weights, out, rows]);
    code.a.li32(guess, RECIPROCAL_ROOT);
    code.repeat(rows, |code| {
        // The sum of squares, in four parts.
        let sums = 16;
        let squares = |from: u32, count: u32| {
            let mut block: Vec<Instruction> = (0..count).map(|i| load(i, from, i)).collect();
            for i in 0..count {
                block.push(mul(8 + i, i, i));
                block.push(add(sums + i % 4, sums + i % 4, 8 + i));
            }
            block
        };
        let (whole, rest) = unrolled(vectors, UNROLL);
        let clear: Vec<Instruction> = (0..4).map(|i| sub(sums + i, c, c)).collect();
        code.a.block(&clear);
        code.set(x_now, x_at);
        if whole > 0 {
            code.a.li32(count, whole);
            code.repeat(count, |code| {
                code.a.block(&squares(x_now, UNROLL));
                code.advance(x_now, UNROLL * VECTOR);
            });
        }
        code.a.block(&squares(x_now, rest));
        code.a.block(&[
            add(sums, sums, sums + 1),
            add(sums + 2, sums + 2, sums + 3),
            add(sums, sums, sums + 2),
        ]);
        code.across(sums, 0, add);
        // `1 / sqrt` of the mean, from a guess by its bits.
        let (mean, root, t) = (sums, 20, 21);
        code.a.block(&[
            mul(mean, mean, inverse),
            add(mean, mean, eps),
            store(mean, SCRATCH, 0),
            mul(mean, mean, half),
        ]);
        code.a.load(scalar, SCRATCH, 0);
        code.a.settle();
        code.a.integer_byte(Integer::Shr, scalar, scalar, 1);
        code.a.integer(Integer::Sub, scalar, guess, scalar);
        for lane in 0..LANES {
            code.a.store(scalar, SCRATCH, lane);
        }
        let mut block = vec![load(root, SCRATCH, 0)];
        for _ in 0..3 {
            block.extend([
                mul(t, root, root),
                mul(t, t, mean),
                sub(t, three_halves, t),
                mul(root, root, t),
            ]);
        }
        code.a.block(&block);
        let scale = |count: u32| {
            let each = 0..count;
            let mut block = Vec::new();
            block.extend(each.clone().map(|i| load(i, x_now, i)));
            block.extend(each.clone().map(|i| load(8 + i, w_now, i)));
            for i in each.clone() {
                block.extend([mul(i, i, root), mul(i, i, 8 + i)]);
            }
            block.extend(each.map(|i| store(i, out_now, i)));
            block
        };
        code.set(x_now, x_at);
        code.set(w_now, weights);
        code.set(out_now, out);
        if whole > 0 {
            code.a.li32(count, whole);
            code.repeat(count, |code| {
                code.a.block(&scale(UNROLL));
                for reg in [x_now, w_now, out_now] {
                    code.advance(reg, UNROLL * VECTOR);
                }
            });
        }
        code.a.block(&scale(rest));
        code.advance(x_at, width * 4);
        code.advance(out, width * 4);
    });
    code.finish()
}

fn rope(width: u32) -> (Vec<u8>, Vec<u32>) {
    const UNROLL: u32 = 4;
    let half = width / LANES / 2;
    let (x_at, table, out, rows, heads, count) = (0, 1, 2, 3, 4, 5);
    let (mut code, _) = Code::new(Vec::new());
    code.arguments(&[x_at, table, out, rows, heads]);
    code.repeat(rows, |code| {
        code.set(count, heads);
        code.repeat(count, |code| {
            for first in (0..half).step_by(UNROLL as usize) {
                let each = 0..UNROLL.min(half - first);
                let (cos, sin, x1, x2) = (0, 4, 8, 12);
                let mut block = Vec::new();
                for i in each.clone() {
                    let place = first + i;
                    block.extend([
                        load(cos + i, table, place),
                        load(sin + i, table, half + place),
                        load(x1 + i, x_at, place),
                        load(x2 + i, x_at, half + place),
                    ]);
                }
                for i in each.clone() {
                    block.extend([
                        mul(16 + i, x1 + i, cos + i),
                        mul(20 + i, x2 + i, sin + i),
                        mul(24 + i, x2 + i, cos + i),
                        mul(28 + i, x1 + i, sin + i),
                        sub(16 + i, 16 + i, 20 + i),
                        add(24 + i, 24 + i, 28 + i),
                    ]);
                }
                for i in each {
                    block.extend([
                        store(16 + i, out, first + i),
                        store(24 + i, out, half + first + i),
                    ]);
                }
                code.a.block(&block);
            }
            code.advance(x_at, width * 4);
            code.advance(out, width * 4);
        });
        code.advance(table, width * 4);
    });
    code.finish()
}

fn softmax(causal: bool) -> (Vec<u8>, Vec<u32>) {
    const UNROLL: u32 = 4;
    let mut constants = exponential_constants(1.0, 126.0);
    let extra = constants.len() as u32;
    constants.extend([RECIPROCAL, 2f32.to_bits(), 0, LEAST.to_bits()]);
    let (scores, out, stride, tokens, rows, position, first) = (0, 1, 2, 3, 4, 5, 6);
    let (seen, row, now, out_now, count, blocks, tail) = (7, 8, 9, 10, 11, 12, 13);
    let (end, spare) = (26, 27);
    let (mut code, c) = Code::new(constants);
    let [guess, two, zero, least] = [0, 1, 2, 3].map(|i| c + extra + i);
    code.arguments(&[scores, out, stride, tokens, rows, position, first]);
    code.a.load(seen, position, 0);
    code.a.settle();
    code.a.integer(Integer::Add, seen, seen, first);
    if causal {
        code.a.integer_byte(Integer::Add, seen, seen, 1);
    }
    code.repeat(tokens, |code| {
        // Blocks of 4 vectors that hold the scores seen.
        code.a.integer_byte(Integer::Add, blocks, seen, 63);
        code.a.integer_byte(Integer::Shr, blocks, blocks, 6);
        code.set(row, rows);
        code.repeat(row, |code| {
            // Scores past those seen, to the end of their block, give way:
            // `tail` vectors, the first of them in part.
            code.a.integer_byte(Integer::Shr, count, seen, 4);
            code.a.integer_byte(Integer::Shl, tail, blocks, 2);
            code.a.integer(Integer::Sub, tail, tail, count);
            code.a.integer_byte(Integer::Shl, now, count, 6);
            code.a.integer(Integer::Add, now, now, scores);
            code.unless_zero(tail, |code| {
                // A vector of zeros for those seen, then the least.
                code.a.integer_byte(Integer::Shl, count, count, 4);
                code.a.integer(Integer::Sub, count, seen, count);
                code.a.integer_byte(Integer::Shl, count, count, 2);
                code.a.integer_byte(Integer::Add, spare, SCRATCH, 64);
                code.a.integer(Integer::Sub, count, spare, count);
                code.a
                    .block(&[store(zero, SCRATCH, 0), store(least, SCRATCH, 1)]);
                code.a.block(&[
                    load(0, now, 0),
                    load(1, count, 0),
                    add(0, 0, 1),
                    store(0, now, 0),
                ]);
                code.a.integer_byte(Integer::Sub, tail, tail, 1);
                code.unless_zero(tail, |code| {
                    code.repeat(tail, |code| {
                        code.advance(now, VECTOR);
                        code.a.block(&[store(least, now, 0)]);
                    });
                });
            });
            // The most of them.
            let each = 0..UNROLL;
            let (most, sums) = (0, 1);
            let clear: Vec<Instruction> =
                each.clone().map(|i| add(most + i, least, zero)).collect();
            code.a.block(&clear);
            code.set(now, scores);
            code.set(count, blocks);
            code.repeat(count, |code| {
                let mut block: Vec<Instruction> =
                    each.clone().map(|i| load(4 + i, now, i)).collect();
                block.extend(each.clone().map(|i| max(most + i, most + i, 4 + i)));
                code.a.block(&block);
                code.advance(now, UNROLL * VECTOR);
            });
            code.a.block(&[max(0, 0, 1), max(2, 2, 3), max(most, 0, 2)]);
            code.across(most, 1, max);
            // Their exponentials, less the most, and the sum of those, in two
            // parts.
            code.a
                .block(&[add(sums, zero, zero), add(sums + 1, zero, zero)]);
            code.set(now, scores);
            code.set(out_now, out);
            code.set(count, blocks);
            code.repeat(count, |code| {
                let mut block: Vec<Instruction> =
                    each.clone().map(|i| load(3 + i, now, i)).collect();
                for i in each.clone() {
                    let (x, t, p) = (3 + i, 7 + i, 11 + i);
                    block.push(sub(x, x, most));
                    block.extend(exponential(x, x, t, p, c));
                    block.push(add(sums + i % 2, sums + i % 2, x));
                }
                block.extend(each.clone().map(|i| store(3 + i, out_now, i)));
                code.a.block(&block);
                code.advance(now, UNROLL * VECTOR);
                code.advance(out_now, UNROLL * VECTOR);
            });
            code.a.block(&[add(sums, sums, sums + 1)]);
            code.across(sums, 0, add);
            let inverse = 2;
            code.a.block(&reciprocal(sums, inverse, 0, guess, two));
            code.set(out_now, out);
            code.set(count, blocks);
            code.repeat(count, |code| {
                let mut block: Vec<Instruction> =
                    each.clone().map(|i| load(4 + i, out_now, i)).collect();
                block.extend(each.clone().map(|i| mul(4 + i, 4 + i, inverse)));
                block.extend(each.clone().map(|i| store(4 + i, out_now, i)));
                code.a.block(&block);
                code.advance(out_now, UNROLL * VECTOR);
            });
            // Zeros to the end of the row.
            code.a.integer(Integer::Add, end, out, stride);
            code.a.integer(Integer::Sub, count, end, out_now);
            code.a.integer_byte(Integer::Shr, count, count, 8);
            code.unless_zero(count, |code| {
                code.repeat(count, |code| {
                    let block: Vec<Instruction> =
                        each.clone().map(|i| store(zero, out_now, i)).collect();
                    code.a.block(&block);
                    code.advance(out_now, UNROLL * VECTOR);
                });
            });
            code.a.integer(Integer::Add, scores, scores, stride);
            code.a.integer(Integer::Add, out, out, stride);
        });
        if causal {
            code.a.integer_byte(Integer::Add, seen, seen, 1);
        }
    });
    code.finish()
}
