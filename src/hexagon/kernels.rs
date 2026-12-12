//! The kernels of the operations, and the vector arithmetic they share.
//!
//! A kernel takes its command in `r0`, the worker in `r1`, the number of
//! workers in `r2`, the address of the pool in `r3` and that of the
//! worker's scratch memory in `r4`. It may change all registers but `r29`
//! to `r31`, and returns with `jumpr r31`.
//!
//! Vectors hold 32 `f32` lanes. HVX on v68 computes in `qf32`, a format of
//! its own: products and sums of `sf` (IEEE single) or `qf32` values are
//! `qf32`, converted back to `sf` to be stored or compared. A `qf32` is a
//! 24-bit two's complement `m` over an 8-bit exponent `e`, and stands for
//! `(m + 1/2) 2^(e - 149)`: halfway between steps, so that sums carry no
//! bias, and results are within a step of what IEEE arithmetic gives.
//! Products of differences lose precision, unless converted to `sf` first.
//!
//! There is no conversion between integers and floats either. A float of
//! `1.5 * 2^23 + n` has the integer `n` in its low bits; but `qf32` steps
//! that large are of 2, so a difference with `1.5 * 2^23` gives odd
//! integers only, exactly.
//!
//! The order of instructions in a packet decides their slots: stores go
//! last, in slot 0, and vector multiplies first, in slots 2 and 3. The
//! check against LLVM catches mistakes.

use super::asm::{Asm, D, LR, Label, P, Q, R, V, W};

const CMD: R = R(0);
const WORKER: R = R(1);
const POOL: R = R(3);
const SCRATCH: R = R(4);

const P0: P = P(0);
const Q0: Q = Q(0);

fn r(n: u8) -> R {
    R(n)
}

fn v(n: u8) -> V {
    V(n)
}

/// `1.5 * 2^23`: in a float this large, the low bits are an integer.
const MAGIC: u32 = 0x4B40_0000;
/// Lowest finite `f32`, for masked scores.
const LOWEST: u32 = 0xFF7F_FFFF;
const ONE: u32 = 0x3F80_0000;
const TWO: u32 = 0x4000_0000;

/// Weights of matrix products, by how their vectors hold `f32` lanes: each
/// vector of 128 bytes is one or more phases, of every `phases`-th element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Weights {
    F32,
    Bf16,
    Q8,
}

impl Weights {
    /// Vectors of 32 `f32` lanes in a vector of weights.
    pub fn phases(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::Bf16 => 2,
            Self::Q8 => 4,
        }
    }
}

/// `d = cmd[word]`.
fn field(a: &mut Asm, d: R, word: usize) {
    a.memw(d, CMD, 4 * word as i32).end();
}

/// `d = pool + cmd[word]`.
fn address(a: &mut Asm, d: R, word: usize) {
    field(a, d, word);
    a.add(d, d, POOL).end();
}

/// `d` = a vector of `value` in every lane, through `tmp`.
pub(super) fn splat(a: &mut Asm, d: V, value: u32, tmp: R) {
    a.tfrx(tmp, value).end();
    a.vsplat(d, tmp).end();
}

fn zero(a: &mut Asm, d: V) {
    a.vxor(d, d, d).end();
}

/// This worker's part of `count` units, `per` units a worker: the first in
/// `start`, how many in `len` (none or less).
fn range(a: &mut Asm, start: R, len: R, count: R, per: R) {
    a.mpyi(start, WORKER, per).end();
    a.add(len, start, per).end();
    a.min(len, len, count).end();
    a.sub(len, len, start).end();
}

/// Repeats what `body` emits `count` times, counting down in `count`: none
/// unless positive. The body may use `loop0`.
pub(super) fn repeat(a: &mut Asm, count: R, body: impl FnOnce(&mut Asm)) {
    let top = a.label();
    let end = a.label();
    a.cmp_gti(P0, count, 0).end();
    a.jump_unless(P0, end).end();
    a.bind(top);
    body(a);
    a.addi(count, count, -1).end();
    a.cmp_gti(P0, count, 0).end();
    a.jump_if(P0, top).end();
    a.bind(end);
}

/// A hardware loop of `count` (at least 1) runs of `body`, whose last
/// packet `body` leaves open.
fn hardware_loop(a: &mut Asm, count: R, body: impl FnOnce(&mut Asm)) {
    let top = a.label();
    a.loop0(top, count).end();
    a.bind(top);
    body(a);
    a.endloop0();
}

/// Sums the lanes of `x`, `qf32`, into every lane. Changes `tmp` and `rt`.
fn sum_lanes(a: &mut Asm, x: V, tmp: V, rt: R) {
    for shift in [64, 32, 16, 8, 4] {
        a.tfri(rt, shift).end();
        a.vror(tmp, x, rt).end();
        a.vadd_qf_qf(x, x, tmp).end();
    }
}

/// The largest lane of `x`, `sf`, into every lane.
fn max_lanes(a: &mut Asm, x: V, tmp: V, rt: R) {
    for shift in [64, 32, 16, 8, 4] {
        a.tfri(rt, shift).end();
        a.vror(tmp, x, rt).end();
        a.vmax_sf(x, x, tmp).end();
    }
}

/// `d = 1 / sqrt(x)`, scalar `sf`: from a guess of its bits, three steps of
/// Newton's method. Changes `t0` to `t2`.
fn rsqrt(a: &mut Asm, d: R, x: R, [t0, t1, t2]: [R; 3]) {
    a.lsri(t0, x, 1).end();
    a.tfrx(t1, 0x5F37_59DF).end();
    a.sub(d, t1, t0).end();
    a.tfrx(t1, 0x3F00_0000).end();
    a.sfmpy(t1, x, t1).end(); // x / 2
    a.tfrx(t2, 0x3FC0_0000).end(); // 3 / 2
    for _ in 0..3 {
        a.sfmpy(t0, d, d).end();
        a.sfmpy(t0, t0, t1).end();
        a.sfsub(t0, t2, t0).end();
        a.sfmpy(d, d, t0).end();
    }
}

/// `d = 1 / x`, scalar `sf`, positive and normal: from a guess of its bits,
/// four steps of Newton's method. Changes `t0` and `t1`.
fn reciprocal(a: &mut Asm, d: R, x: R, [t0, t1]: [R; 2]) {
    a.tfrx(t0, 0x7EF3_11C3).end();
    a.sub(d, t0, x).end();
    a.tfrx(t1, TWO).end();
    for _ in 0..4 {
        a.sfmpy(t0, x, d).end();
        a.sfsub(t0, t1, t0).end();
        a.sfmpy(d, d, t0).end();
    }
}

/// Constants of [`exp`], in vector registers from `base` on: 13 of them.
#[derive(Clone, Copy)]
struct ExpConstants {
    base: u8,
}

impl ExpConstants {
    fn log2e(self) -> V {
        v(self.base)
    }
    fn magic(self) -> V {
        v(self.base + 1)
    }
    fn low(self) -> V {
        v(self.base + 2)
    }
    fn high(self) -> V {
        v(self.base + 3)
    }
    fn one(self) -> V {
        v(self.base + 4)
    }
    /// The coefficients of `f^8` to `f^1`.
    fn c(self, power: u8) -> V {
        v(self.base + 5 + (8 - power))
    }

    /// Loads the constants. Changes `tmp`.
    fn load(a: &mut Asm, base: u8, tmp: R) -> Self {
        let c = Self { base };
        splat(a, c.log2e(), std::f32::consts::LOG2_E.to_bits(), tmp);
        splat(a, c.magic(), MAGIC, tmp);
        splat(a, c.low(), (-126f32).to_bits(), tmp);
        splat(a, c.high(), 126f32.to_bits(), tmp);
        splat(a, c.one(), ONE, tmp);
        // `2^f = e^(f ln 2)`: the Taylor series, to within 1e-7 for `f` in
        // [-1, 1].
        let ln2 = std::f64::consts::LN_2;
        let coefficient = |power: i32| {
            let factorial: f64 = (1..=power).map(f64::from).product();
            (ln2.powi(power) / factorial) as f32
        };
        for power in 1..=8 {
            splat(a, c.c(power as u8), coefficient(power).to_bits(), tmp);
        }
        c
    }
}

/// `d = exp(x)`, `sf`, to about 2e-7 relative, for `x` down to about -87
/// (below, about 1e-38). Changes `t[..4]`; `d` may be `x`.
fn exp(a: &mut Asm, k: ExpConstants, d: V, x: V, t: [V; 4]) {
    let [tx, n, f, p] = t;
    // `x log2(e) = n + f`, `n` an odd integer and `f` in [-1, 1].
    a.vmpy_sf_sf(tx, x, k.log2e()).end();
    a.vconv_sf_qf(tx, tx).end();
    a.vmax_sf(tx, tx, k.low()).end();
    a.vmin_sf(tx, tx, k.high()).end();
    a.vadd_sf_sf(n, tx, k.magic()).end();
    a.vconv_sf_qf(n, n).end(); // 1.5 * 2^23 + n
    a.vsub_sf_sf(p, n, k.magic()).end();
    a.vconv_sf_qf(p, p).end(); // n
    a.vsub_sf_sf(f, tx, p).end();
    a.vconv_sf_qf(f, f).end(); // f
    a.vsub_w(n, n, k.magic()).end(); // n, as an integer
    // 2^f, by Horner's rule. (Products of `qf32` values that come from a
    // difference lose precision: factors are `sf`.)
    a.vmpy_sf_sf(p, k.c(8), f).end();
    for power in (1..=7).rev() {
        a.vadd_qf_sf(p, p, k.c(power)).end();
        a.vconv_sf_qf(p, p).end();
        a.vmpy_sf_sf(p, p, f).end();
    }
    a.vadd_qf_sf(p, p, k.one()).end();
    a.vconv_sf_qf(p, p).end();
    // Times 2^n: n added to the exponent.
    a.tfri(r(28), 23).end();
    a.vasl_w(n, n, r(28)).end();
    a.vadd_w(d, p, n).end();
}

/// The dispatch table's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Kernel {
    /// `out[i] = a[i] + b[i]`: `a, b, out, n, vectors per worker`.
    Add,
    /// `out[i] = a[i] * b[i]`: as [`Kernel::Add`].
    Mul,
    /// `out[i] = silu(a[i])`: as [`Kernel::Add`], without `b`.
    Silu,
    /// `out[i] = a[i]`, for words: as [`Kernel::Silu`].
    Copy,
    /// `out [M, N] = x [M, K] b [N, K]^T`:
    /// `x, b, out, M, K, N, groups of 32 columns per worker, vectors of b
    /// per row, bytes per row of b, scales`.
    MatMulF32,
    MatMulBf16,
    MatMulQ8,
    /// `out [M, N] = x [M, K] b [K, N]`:
    /// `x, b, out, M, K, N, blocks of columns per worker, bytes per row of
    /// b`. Blocks are of a vector of `b`.
    ProductF32,
    ProductBf16,
    /// `x [rows, D]` normalized, times `weight [D]`:
    /// `x, weight, out, rows, D, rows per worker, 1 / D, eps`.
    RmsNorm,
    /// Rope of `x [T, H, D]` by a table of `cos` then `sin`, for every `t`,
    /// of `D / 2`: `x, table, out, T, H, D / 2`. Done by worker 0.
    Rope,
    /// `out [M, N] = x [M, K] b [N, K]^T` on HMX, with weights packed
    /// ahead: see [`matmul_hmx`](super::matmul_hmx).
    MatMulHmx,
    /// Attention of `q [T, Hq, D]` over `k, v [S, Hkv, D]`:
    /// `q, k, v, out, D, Hq, heads per group, rows seen by the first
    /// query, scale, (t, head) pairs per worker, bytes per row of k,
    /// (t, head) pairs`.
    Attention,
    /// `gelu(x)`, of erf: `x, x, out, n, vectors per worker`.
    Gelu,
    /// `x [rows, D]` normalized to mean 0 and variance 1, times `weight
    /// [D]`, plus `bias [D]`: `x, weight, bias, out, rows, D, rows per
    /// worker, 1 / D, eps`.
    LayerNorm,
    /// `x [rows, N] + b [N]`: `x, b, out, rows, N, rows per worker`.
    AddRows,
}

impl Kernel {
    pub const ALL: [Kernel; 16] = [
        Kernel::Add,
        Kernel::Mul,
        Kernel::Silu,
        Kernel::Copy,
        Kernel::MatMulF32,
        Kernel::MatMulBf16,
        Kernel::MatMulQ8,
        Kernel::ProductF32,
        Kernel::ProductBf16,
        Kernel::RmsNorm,
        Kernel::Rope,
        Kernel::MatMulHmx,
        Kernel::Attention,
        Kernel::Gelu,
        Kernel::LayerNorm,
        Kernel::AddRows,
    ];

    /// The kernel's code. `lanes` is the address of a vector of the lane
    /// indices, in the code.
    pub fn emit(self, a: &mut Asm, lanes: Label) {
        match self {
            Self::Add => map(a, lanes, |a, setup| {
                if !setup {
                    a.vadd_sf_sf(v(2), v(0), v(1)).end();
                    a.vconv_sf_qf(v(2), v(2)).end();
                }
            }),
            Self::Mul => map(a, lanes, |a, setup| {
                if !setup {
                    a.vmpy_sf_sf(v(2), v(0), v(1)).end();
                    a.vconv_sf_qf(v(2), v(2)).end();
                }
            }),
            Self::Silu => silu(a, lanes),
            Self::Copy => map(a, lanes, |a, setup| {
                if !setup {
                    a.vassign(v(2), v(0)).end();
                }
            }),
            Self::MatMulF32 => matmul_bt(a, lanes, Weights::F32),
            Self::MatMulBf16 => matmul_bt(a, lanes, Weights::Bf16),
            Self::MatMulQ8 => matmul_bt(a, lanes, Weights::Q8),
            Self::ProductF32 => product(a, false),
            Self::ProductBf16 => product(a, true),
            Self::RmsNorm => rms_norm(a),
            Self::Rope => rope(a),
            Self::MatMulHmx => super::matmul_hmx::emit(a),
            Self::Attention => attention(a, lanes),
            Self::Gelu => gelu(a, lanes),
            Self::LayerNorm => layer_norm(a),
            Self::AddRows => add_rows(a),
        }
        a.jumpr(LR).end();
    }
}

/// Vector by vector, `out = f(a, b)`: `f` maps `v0` and `v1` to `v2`, with
/// `v3` to `v15` and `r8` to `r28` free. Its first call may set up
/// constants in `v16` and up, its second computes.
///
/// Whole vectors are split between the workers; worker 0 does the last
/// one, part of a vector, keeping the lanes past the end.
fn map(a: &mut Asm, lanes: Label, f: impl Fn(&mut Asm, bool)) {
    let tail = a.label();
    let ret = a.label();
    // r5..r7: a, b, out; r8: n; r9: vectors per worker.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(7), 3);
    field(a, r(8), 4);
    field(a, r(9), 5);
    f(a, true);
    a.lsri(r(12), r(8), 5).end();
    // r10: the first vector; r11: how many.
    range(a, r(10), r(11), r(12), r(9));
    a.asli(r(13), r(10), 7).end();
    a.add(r(14), r(5), r(13)).end();
    a.add(r(15), r(6), r(13)).end();
    a.add(r(16), r(7), r(13)).end();
    a.cmp_gti(P0, r(11), 0).end();
    a.jump_unless(P0, tail).end();
    hardware_loop(a, r(11), |a| {
        a.vmemu_pi(v(0), r(14), 1).end();
        a.vmemu_pi(v(1), r(15), 1).end();
        f(a, false);
        a.addi(r(16), r(16), 128).vmemu_st(r(16), 0, v(2));
    });

    a.bind(tail);
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, ret).end();
    a.andi(r(17), r(8), 31).end();
    a.cmp_gti(P0, r(17), 0).end();
    a.jump_unless(P0, ret).end();
    a.asli(r(13), r(12), 7).end();
    a.add(r(14), r(5), r(13)).end();
    a.add(r(15), r(6), r(13)).end();
    a.add(r(16), r(7), r(13)).end();
    a.vmemu(v(0), r(14), 0).end();
    a.vmemu(v(1), r(15), 0).end();
    f(a, false);
    a.adr(r(18), lanes).end();
    a.vmem(v(3), r(18), 0).end();
    a.vsplat(v(4), r(17)).end();
    a.vcmp_gt_w(Q0, v(4), v(3)).end();
    a.vmemu(v(5), r(16), 0).end();
    a.vmux(v(2), Q0, v(2), v(5)).end();
    a.vmemu_st(r(16), 0, v(2)).end();
    a.bind(ret);
}

/// `silu(x) = x / (1 + exp(-x))`, the division by Newton's method from a
/// guess of the bits of the reciprocal.
fn silu(a: &mut Asm, lanes: Label) {
    const K: ExpConstants = ExpConstants { base: 16 };
    let (sign, two, guess) = (v(29), v(30), v(31));
    map(a, lanes, |a, setup| {
        if setup {
            ExpConstants::load(a, K.base, r(28));
            splat(a, sign, 0x8000_0000, r(28));
            splat(a, two, TWO, r(28));
            splat(a, guess, 0x7EF3_11C3, r(28));
            return;
        }
        a.vxor(v(3), v(0), sign).end();
        exp(a, K, v(3), v(3), [v(4), v(5), v(6), v(7)]);
        a.vadd_sf_sf(v(3), v(3), K.one()).end();
        a.vconv_sf_qf(v(3), v(3)).end(); // d = 1 + exp(-x)
        a.vsub_w(v(4), guess, v(3)).end(); // r ~ 1 / d
        for _ in 0..3 {
            a.vmpy_sf_sf(v(5), v(3), v(4)).end();
            a.vconv_sf_qf(v(5), v(5)).end();
            a.vsub_sf_sf(v(5), two, v(5)).end();
            a.vconv_sf_qf(v(5), v(5)).end();
            a.vmpy_sf_sf(v(4), v(4), v(5)).end();
            a.vconv_sf_qf(v(4), v(4)).end();
        }
        a.vmpy_sf_sf(v(2), v(0), v(4)).end();
        a.vconv_sf_qf(v(2), v(2)).end();
    });
}

/// `gelu(x) = x (1 + erf(x / sqrt 2)) / 2`, with `erf(z) = 1 - p(t)
/// exp(-z^2)` for `z >= 0` and `t = 1 / (1 + 0.3275911 z)`, a polynomial
/// of Abramowitz and Stegun's (7.1.26), to within 1.5e-7. Then with `h = x
/// p(t) exp(-z^2) / 2`, of the sign of `x`, `gelu(x)` is `x - h` if `x` is
/// positive, `h` otherwise.
fn gelu(a: &mut Asm, lanes: Label) {
    const K: ExpConstants = ExpConstants { base: 16 };
    const P: f32 = 0.327_591_1;
    const A: [f32; 5] = [
        0.254_829_6,
        -0.284_496_74,
        1.421_413_8,
        -1.453_152,
        1.061_405_4,
    ];
    let (magnitude, two, guess) = (v(29), v(30), v(31));
    // r19: 1 / sqrt 2; r20: P; r21 to r25: A; r26: 1 / 2; r27: the sign.
    let coefficient = |i: usize| r(21 + i as u8);
    map(a, lanes, |a, setup| {
        if setup {
            ExpConstants::load(a, K.base, r(28));
            splat(a, magnitude, 0x7FFF_FFFF, r(28));
            splat(a, two, TWO, r(28));
            splat(a, guess, 0x7EF3_11C3, r(28));
            a.tfrx(r(19), std::f32::consts::FRAC_1_SQRT_2.to_bits())
                .end();
            a.tfrx(r(20), P.to_bits()).end();
            for (i, c) in A.iter().enumerate() {
                a.tfrx(coefficient(i), c.to_bits()).end();
            }
            a.tfrx(r(26), 0.5f32.to_bits()).end();
            a.tfrx(r(27), 0x8000_0000).end();
            return;
        }
        // v3: z = |x| / sqrt 2.
        a.vand(v(3), v(0), magnitude).end();
        a.vsplat(v(4), r(19)).end();
        a.vmpy_sf_sf(v(3), v(3), v(4)).end();
        a.vconv_sf_qf(v(3), v(3)).end();
        // v6: t, the reciprocal of v5 = 1 + P z, by Newton's method.
        a.vsplat(v(4), r(20)).end();
        a.vmpy_sf_sf(v(5), v(3), v(4)).end();
        a.vadd_qf_sf(v(5), v(5), K.one()).end();
        a.vconv_sf_qf(v(5), v(5)).end();
        a.vsub_w(v(6), guess, v(5)).end();
        for _ in 0..3 {
            a.vmpy_sf_sf(v(7), v(5), v(6)).end();
            a.vconv_sf_qf(v(7), v(7)).end();
            a.vsub_sf_sf(v(7), two, v(7)).end();
            a.vconv_sf_qf(v(7), v(7)).end();
            a.vmpy_sf_sf(v(6), v(6), v(7)).end();
            a.vconv_sf_qf(v(6), v(6)).end();
        }
        // v8: p(t), by Horner's rule.
        a.vsplat(v(8), coefficient(4)).end();
        for i in (0..4).rev() {
            a.vmpy_sf_sf(v(8), v(8), v(6)).end();
            a.vsplat(v(9), coefficient(i)).end();
            a.vadd_qf_sf(v(8), v(8), v(9)).end();
            a.vconv_sf_qf(v(8), v(8)).end();
        }
        a.vmpy_sf_sf(v(8), v(8), v(6)).end();
        a.vconv_sf_qf(v(8), v(8)).end();
        // v10: exp(-z^2).
        a.vmpy_sf_sf(v(10), v(3), v(3)).end();
        a.vconv_sf_qf(v(10), v(10)).end();
        a.vsplat(v(15), r(27)).end();
        a.vxor(v(10), v(10), v(15)).end();
        exp(a, K, v(10), v(10), [v(11), v(12), v(13), v(14)]);
        // v8: h; v9: x - h.
        a.vmpy_sf_sf(v(8), v(8), v(10)).end();
        a.vconv_sf_qf(v(8), v(8)).end();
        a.vmpy_sf_sf(v(8), v(8), v(0)).end();
        a.vconv_sf_qf(v(8), v(8)).end();
        a.vsplat(v(4), r(26)).end();
        a.vmpy_sf_sf(v(8), v(8), v(4)).end();
        a.vconv_sf_qf(v(8), v(8)).end();
        a.vsub_sf_sf(v(9), v(0), v(8)).end();
        a.vconv_sf_qf(v(9), v(9)).end();
        // Positive floats are positive integers, negative ones negative.
        zero(a, v(15));
        a.vcmp_gt_w(Q0, v(0), v(15)).end();
        a.vmux(v(2), Q0, v(9), v(8)).end();
    });
}

/// Sums of 32 vectors into one, a lane each, as they come: the vectors of
/// columns `c` and `c + 1` pair up, then pairs of pairs, and so on.
///
/// Pairing deals the words of the two (`vdeal`): even lanes then odd ones,
/// the first vector's before the second's. Adding them halves the lanes
/// each vector takes, in order.
struct Tree {
    /// Partial sums waiting for a partner, by level: `v20` to `v24`.
    base: u8,
    /// The result, `v25`; `v26` and `v27` for the deal.
    rt: R,
}

impl Tree {
    const BASE: u8 = 20;
    const RESULT: V = V(25);

    /// Adds the sum vector of column `column`, `qf32`, in `x` (changed).
    /// `rt` holds -4.
    fn push(&self, a: &mut Asm, column: usize, x: V) {
        let mut level = 0u8;
        let mut current = x;
        while column >> level & 1 == 1 {
            let earlier = v(self.base + level);
            a.vdeal(W(26), current, earlier, self.rt).end();
            let out = if column == 31 && level == 4 {
                Self::RESULT
            } else {
                current
            };
            a.vadd_qf_qf(out, v(26), v(27)).end();
            current = out;
            level += 1;
        }
        if level < 5 {
            a.vassign(v(self.base + level), current).end();
        }
    }
}

/// `out = x b^T`, `b` of `weights`. Every worker prepares `x` in its
/// scratch memory as `b`'s vectors need it, then computes groups of 32
/// columns, row by row: a column's sum of products in a vector, the vectors
/// of 32 columns summed by a [`Tree`].
///
/// Prepared, a row of `x` is padded with zeros to whole vectors of `b`,
/// each split into its phases: lane `i` of phase `p` of vector `c` is
/// element `c E + P i + p`, for `E` elements and `P` phases a vector of
/// `b`. `bf16` weights split into phases by shifts and masks.
///
/// `int8` weights `w` split by shifts, and become floats `2 w + 1` by the
/// magic number: the sums are of `x (2 w + 1)`, and `(sum - sum(x)) / 2`
/// is the product. The sums of the rows of `x` come first in the scratch
/// memory, a vector each.
fn matmul_bt(a: &mut Asm, lanes: Label, weights: Weights) {
    let phases = weights.phases();
    // r5: x; r6: b; r8: out; r9: M; r10: K; r11: N; r12: groups per worker;
    // r13: vectors of b per row; r14: bytes per row of b; r15: scales.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    field(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(11), 6);
    field(a, r(12), 7);
    field(a, r(13), 8);
    field(a, r(14), 9);
    address(a, r(15), 10);
    a.tfri(r(7), -4).end();
    // v16: bf16's high half; v17: the magic number; v18: zero; v19: lanes.
    splat(a, v(16), 0xFFFF_0000, r(28));
    splat(a, v(17), MAGIC, r(28));
    zero(a, v(18));
    a.adr(r(28), lanes).end();
    a.vmem(v(19), r(28), 0).end();

    // Prepare x, row by row: r16: row; r17: what is left of it; r20: where
    // the prepared row goes; r24: where its sum goes.
    a.tfr(r(24), SCRATCH).end();
    a.tfr(r(20), SCRATCH).end();
    if weights == Weights::Q8 {
        a.asli(r(28), r(9), 7).end();
        a.add(r(20), r(20), r(28)).end();
    }
    a.tfr(r(21), r(9)).end();
    a.asli(r(22), r(10), 2).end(); // bytes per row of x
    a.tfr(r(16), r(5)).end();
    repeat(a, r(21), |a| {
        a.tfr(r(17), r(10)).end();
        a.tfr(r(23), r(16)).end();
        zero(a, v(9));
        hardware_loop(a, r(13), |a| {
            for p in 0..phases as u8 {
                a.vmemu_pi(v(p), r(23), 1).end();
                a.vsplat(v(8), r(17)).end();
                a.vcmp_gt_w(Q0, v(8), v(19)).end();
                a.vmux(v(p), Q0, v(p), v(18)).end();
                a.addi(r(17), r(17), -32).end();
                if weights == Weights::Q8 {
                    a.vadd_qf_sf(v(9), v(9), v(p)).end();
                }
            }
            match weights {
                Weights::F32 => {}
                Weights::Bf16 => {
                    a.vdeal(W(0), v(1), v(0), r(7)).end();
                }
                Weights::Q8 => {
                    a.vdeal(W(4), v(1), v(0), r(7)).end();
                    a.vdeal(W(6), v(3), v(2), r(7)).end();
                    // Phases 0 and 2, then 1 and 3.
                    a.vdeal(W(0), v(6), v(4), r(7)).end();
                    a.vdeal(W(2), v(7), v(5), r(7)).end();
                    // In order.
                    a.vassign(v(4), v(1)).end();
                    a.vassign(v(1), v(2)).end();
                    a.vassign(v(2), v(4)).end();
                }
            }
            for p in 0..phases as u8 - 1 {
                a.vmem_st_pi(r(20), 1, v(p)).end();
            }
            a.vmem_st_pi(r(20), 1, v(phases as u8 - 1));
        });
        if weights == Weights::Q8 {
            sum_lanes(a, v(9), v(10), r(28));
            a.vmem_st_pi(r(24), 1, v(9)).end();
        }
        a.add(r(16), r(16), r(22)).end();
    });

    // This worker's groups: r16 the first, r17 how many.
    a.lsri(r(28), r(11), 5).end();
    range(a, r(16), r(17), r(28), r(12));
    // r18: b at the group; r19: out at the group; r15: scales at it.
    a.mpyi(r(28), r(16), r(14)).end();
    a.asli(r(28), r(28), 5).end();
    a.add(r(18), r(6), r(28)).end();
    a.asli(r(28), r(16), 7).end();
    a.add(r(19), r(8), r(28)).end();
    a.add(r(15), r(15), r(28)).end();
    // r26: bytes per row of out; r27: of prepared x.
    a.asli(r(26), r(11), 2).end();
    a.asli(r(27), r(13), 7 + phases.trailing_zeros()).end();
    // Shifts: r0..r3. For int8: v16, 1; v18, 1/2.
    a.tfri(r(0), 16).end();
    a.tfri(r(1), 24).end();
    a.tfri(r(2), 8).end();
    a.tfri(r(3), 23).end();
    if weights == Weights::Q8 {
        splat(a, v(16), 1, r(28));
        splat(a, v(18), 0x3F00_0000, r(28));
    }
    let tree = Tree {
        base: Tree::BASE,
        rt: r(7),
    };
    // The rows of b of a group, fetched to L2 ahead: r11:10 describes them,
    // `stride : width << 16 | height`.
    a.asli(r(10), r(14), 16).end();
    a.addi(r(10), r(10), 32).end();
    a.tfr(r(11), r(14)).end();
    // Not past the end of b: that faults.
    let none = a.label();
    a.cmp_gti(P0, r(17), 0).end();
    a.jump_unless(P0, none).end();
    a.l2fetch(r(18), D(10)).end();
    a.bind(none);
    repeat(a, r(17), |a| {
        let last = a.label();
        a.cmp_gti(P0, r(17), 1).end();
        a.jump_unless(P0, last).end();
        a.asli(r(5), r(14), 5).end();
        a.add(r(5), r(18), r(5)).end();
        a.l2fetch(r(5), D(10)).end();
        a.bind(last);
        // r20: prepared row; r21: out at the row; r22: rows left; r28: the
        // sum of the row.
        a.tfr(r(20), SCRATCH).end();
        a.tfr(r(28), SCRATCH).end();
        if weights == Weights::Q8 {
            a.asli(r(21), r(9), 7).end();
            a.add(r(20), r(20), r(21)).end();
        }
        a.tfr(r(21), r(19)).end();
        a.tfr(r(22), r(9)).end();
        repeat(a, r(22), |a| {
            a.tfr(r(24), r(18)).end();
            for column in 0..32 {
                // r23: b at the column; r25: prepared x.
                a.tfr(r(23), r(24)).end();
                a.tfr(r(25), r(20)).end();
                for p in 0..phases as u8 {
                    zero(a, v(4 + p));
                }
                column_sum(a, weights);
                match weights {
                    Weights::F32 => {}
                    Weights::Bf16 => {
                        a.vadd_qf_qf(v(4), v(4), v(5)).end();
                    }
                    Weights::Q8 => {
                        a.vadd_qf_qf(v(4), v(4), v(5)).end();
                        a.vadd_qf_qf(v(6), v(6), v(7)).end();
                        a.vadd_qf_qf(v(4), v(4), v(6)).end();
                    }
                }
                tree.push(a, column, v(4));
                a.add(r(24), r(24), r(14)).end();
            }
            if weights == Weights::Q8 {
                a.vmem_pi(v(1), r(28), 1).end();
                a.vsub_qf_qf(v(0), Tree::RESULT, v(1)).end();
                a.vconv_sf_qf(v(0), v(0)).end();
                a.vmemu(v(1), r(15), 0).end();
                a.vmpy_sf_sf(v(0), v(0), v(1)).end();
                a.vconv_sf_qf(v(0), v(0)).end();
                a.vmpy_sf_sf(v(0), v(0), v(18)).end();
            }
            a.vconv_sf_qf(
                v(0),
                if weights == Weights::Q8 {
                    v(0)
                } else {
                    Tree::RESULT
                },
            )
            .end();
            a.vmemu_st(r(21), 0, v(0)).end();
            a.add(r(21), r(21), r(26)).end();
            a.add(r(20), r(20), r(27)).end();
        });
        a.asli(r(28), r(14), 5).end();
        a.add(r(18), r(18), r(28)).end();
        a.addi(r(19), r(19), 128).end();
        a.addi(r(15), r(15), 128).end();
    });
}

/// The sum of products of a column of `b` at `r23` and prepared `x` at
/// `r25`, a vector a phase in `v4..`. Changes `v0` to `v3`, `v8` to `v15`.
fn column_sum(a: &mut Asm, weights: Weights) {
    hardware_loop(a, r(13), |a| match weights {
        Weights::F32 => {
            a.vmemu_pi(v(0), r(23), 1).end();
            a.vmem_pi(v(1), r(25), 1).end();
            a.vmpy_sf_sf(v(2), v(1), v(0)).end();
            a.vadd_qf_qf(v(4), v(4), v(2));
        }
        Weights::Bf16 => {
            a.vmemu_pi(v(0), r(23), 1).end();
            a.vmem_pi(v(1), r(25), 1).end();
            a.vmem_pi(v(2), r(25), 1).end();
            a.vasl_w(v(8), v(0), r(0)).end();
            a.vand(v(9), v(0), v(16)).end();
            a.vmpy_sf_sf(v(10), v(1), v(8)).end();
            a.vmpy_sf_sf(v(11), v(2), v(9)).end();
            a.vadd_qf_qf(v(4), v(4), v(10)).end();
            a.vadd_qf_qf(v(5), v(5), v(11));
        }
        Weights::Q8 => {
            a.vmemu_pi(v(0), r(23), 1).end();
            // Byte p of every word, sign extended, as 2 w + 1: shifted to
            // the top, then down to bit 1, and bit 0 set.
            for p in 0..4u8 {
                let w = v(8 + p);
                let top = [r(1), r(0), r(2)];
                if p < 3 {
                    a.vasl_w(w, v(0), top[p as usize]).end();
                    a.vasr_w(w, w, r(3)).end();
                } else {
                    a.vasr_w(w, v(0), r(3)).end();
                }
                a.vor(w, w, v(16)).end();
                a.vadd_w(w, w, v(17)).end();
                a.vsub_sf_sf(w, w, v(17)).end();
                a.vconv_sf_qf(w, w).end();
            }
            for p in 0..4u8 {
                a.vmem_pi(v(1), r(25), 1).end();
                a.vmpy_sf_sf(v(12 + p), v(1), v(8 + p)).end();
            }
            for p in 0..3u8 {
                a.vadd_qf_qf(v(4 + p), v(4 + p), v(12 + p)).end();
            }
            a.vadd_qf_qf(v(7), v(7), v(15));
        }
    });
}

/// `out = x b`: for a block of columns, a vector of `b`, the rows of `b`
/// times the elements of a row of `x`, summed. `bf16` columns split into
/// even and odd ones, shuffled back at the end.
fn product(a: &mut Asm, bf16: bool) {
    // r5: x; r6: b; r8: out; r9: M; r10: K; r11: N; r12: blocks per worker;
    // r14: bytes per row of b.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    field(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(11), 6);
    field(a, r(12), 7);
    field(a, r(14), 8);
    a.tfri(r(7), -4).end();
    a.tfri(r(0), 16).end();
    splat(a, v(16), 0xFFFF_0000, r(28));
    let block_shift = if bf16 { 6 } else { 5 };
    a.lsri(r(28), r(11), block_shift).end();
    range(a, r(16), r(17), r(28), r(12));
    // r18: b at the block; r19: out at the block.
    a.asli(r(28), r(16), 7).end();
    a.add(r(18), r(6), r(28)).end();
    a.asli(r(28), r(16), 7 + bf16 as u32).end();
    a.add(r(19), r(8), r(28)).end();
    a.asli(r(26), r(11), 2).end();
    a.asli(r(27), r(10), 2).end();
    repeat(a, r(17), |a| {
        // r20: x at the row; r21: out at the row; r22: rows left.
        a.tfr(r(20), r(5)).end();
        a.tfr(r(21), r(19)).end();
        a.tfr(r(22), r(9)).end();
        repeat(a, r(22), |a| {
            a.tfr(r(23), r(18)).end();
            a.tfr(r(25), r(20)).end();
            zero(a, v(4));
            zero(a, v(5));
            hardware_loop(a, r(10), |a| {
                a.memw(r(24), r(25), 0).end();
                a.vsplat(v(1), r(24)).end();
                a.vmemu(v(0), r(23), 0).end();
                a.add(r(23), r(23), r(14)).addi(r(25), r(25), 4).end();
                if bf16 {
                    a.vasl_w(v(8), v(0), r(0)).end();
                    a.vand(v(9), v(0), v(16)).end();
                    a.vmpy_sf_sf(v(10), v(1), v(8)).end();
                    a.vmpy_sf_sf(v(11), v(1), v(9)).end();
                    a.vadd_qf_qf(v(4), v(4), v(10)).end();
                    a.vadd_qf_qf(v(5), v(5), v(11));
                } else {
                    a.vmpy_sf_sf(v(10), v(1), v(0)).end();
                    a.vadd_qf_qf(v(4), v(4), v(10));
                }
            });
            a.vconv_sf_qf(v(4), v(4)).end();
            if bf16 {
                a.vconv_sf_qf(v(5), v(5)).end();
                a.vshuff(W(2), v(5), v(4), r(7)).end();
                a.vmemu_st(r(21), 0, v(2)).end();
                a.vmemu_st(r(21), 1, v(3)).end();
            } else {
                a.vmemu_st(r(21), 0, v(4)).end();
            }
            a.add(r(21), r(21), r(26)).end();
            a.add(r(20), r(20), r(27)).end();
        });
        a.addi(r(18), r(18), 128).end();
        a.addi(r(19), r(19), 128 << bf16 as i32).end();
    });
}

/// Rows split between workers: the mean of squares, by a tree of lanes,
/// then the scale, by Newton's method, then the products.
fn rms_norm(a: &mut Asm) {
    // r5: x; r6: weight; r8: out; r9: rows; r10: D; r12: rows per worker;
    // r13: 1 / D; r14: eps.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    field(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(12), 6);
    field(a, r(13), 7);
    field(a, r(14), 8);
    range(a, r(16), r(17), r(9), r(12));
    a.asli(r(27), r(10), 2).end(); // bytes per row
    a.mpyi(r(28), r(16), r(27)).end();
    a.add(r(18), r(5), r(28)).end();
    a.add(r(19), r(8), r(28)).end();
    a.lsri(r(15), r(10), 5).end(); // vectors per row
    a.tfri(r(26), 0).end();
    repeat(a, r(17), |a| {
        a.tfr(r(20), r(18)).end();
        zero(a, v(4));
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vmpy_sf_sf(v(1), v(0), v(0)).end();
            a.vadd_qf_qf(v(4), v(4), v(1));
        });
        sum_lanes(a, v(4), v(5), r(28));
        a.vconv_sf_qf(v(4), v(4)).end();
        a.vextract(r(21), v(4), r(26)).end();
        a.sfmpy(r(21), r(21), r(13)).end();
        a.sfadd(r(21), r(21), r(14)).end();
        rsqrt(a, r(22), r(21), [r(23), r(24), r(25)]);
        a.vsplat(v(6), r(22)).end();
        a.tfr(r(20), r(18)).end();
        a.tfr(r(23), r(6)).end();
        a.tfr(r(24), r(19)).end();
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vmemu_pi(v(1), r(23), 1).end();
            a.vmpy_sf_sf(v(2), v(0), v(6)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.vmpy_sf_sf(v(2), v(2), v(1)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.addi(r(24), r(24), 128).vmemu_st(r(24), 0, v(2));
        });
        a.add(r(18), r(18), r(27)).end();
        a.add(r(19), r(19), r(27)).end();
    });
}

/// Rows normalized by their mean and variance, each row by one worker in
/// three passes: the mean, the variance (of differences, in `sf` before
/// they are squared), the output.
fn layer_norm(a: &mut Asm) {
    // r5: x; r6: weight; r7: bias; r8: out; r9: rows; r10: D; r12: rows
    // per worker; r13: 1 / D; r14: eps.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(7), 3);
    address(a, r(8), 4);
    field(a, r(9), 5);
    field(a, r(10), 6);
    field(a, r(12), 7);
    field(a, r(13), 8);
    field(a, r(14), 9);
    range(a, r(16), r(17), r(9), r(12));
    a.asli(r(27), r(10), 2).end(); // bytes per row
    a.mpyi(r(28), r(16), r(27)).end();
    a.add(r(18), r(5), r(28)).end();
    a.add(r(19), r(8), r(28)).end();
    a.lsri(r(15), r(10), 5).end(); // vectors per row
    a.tfri(r(26), 0).end();
    repeat(a, r(17), |a| {
        // v6: the mean.
        a.tfr(r(20), r(18)).end();
        zero(a, v(4));
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vadd_qf_sf(v(4), v(4), v(0));
        });
        sum_lanes(a, v(4), v(5), r(28));
        a.vconv_sf_qf(v(4), v(4)).end();
        a.vextract(r(21), v(4), r(26)).end();
        a.sfmpy(r(21), r(21), r(13)).end();
        a.vsplat(v(6), r(21)).end();
        // v7: 1 / the standard deviation.
        a.tfr(r(20), r(18)).end();
        zero(a, v(4));
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vsub_sf_sf(v(1), v(0), v(6)).end();
            a.vconv_sf_qf(v(1), v(1)).end();
            a.vmpy_sf_sf(v(1), v(1), v(1)).end();
            a.vadd_qf_qf(v(4), v(4), v(1));
        });
        sum_lanes(a, v(4), v(5), r(28));
        a.vconv_sf_qf(v(4), v(4)).end();
        a.vextract(r(21), v(4), r(26)).end();
        a.sfmpy(r(21), r(21), r(13)).end();
        a.sfadd(r(21), r(21), r(14)).end();
        rsqrt(a, r(22), r(21), [r(23), r(24), r(25)]);
        a.vsplat(v(7), r(22)).end();
        a.tfr(r(20), r(18)).end();
        a.tfr(r(23), r(6)).end();
        a.tfr(r(25), r(7)).end();
        a.tfr(r(24), r(19)).end();
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vmemu_pi(v(1), r(23), 1).end();
            a.vmemu_pi(v(3), r(25), 1).end();
            a.vsub_sf_sf(v(2), v(0), v(6)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.vmpy_sf_sf(v(2), v(2), v(7)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.vmpy_sf_sf(v(2), v(2), v(1)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.vadd_sf_sf(v(2), v(2), v(3)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.addi(r(24), r(24), 128).vmemu_st(r(24), 0, v(2));
        });
        a.add(r(18), r(18), r(27)).end();
        a.add(r(19), r(19), r(27)).end();
    });
}

/// `b` added to every row of `x`, rows split between the workers.
fn add_rows(a: &mut Asm) {
    // r5: x; r6: b; r8: out; r9: rows; r10: N; r12: rows per worker.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    field(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(12), 6);
    range(a, r(16), r(17), r(9), r(12));
    a.asli(r(27), r(10), 2).end(); // bytes per row
    a.mpyi(r(28), r(16), r(27)).end();
    a.add(r(18), r(5), r(28)).end();
    a.add(r(19), r(8), r(28)).end();
    a.lsri(r(15), r(10), 5).end(); // vectors per row
    repeat(a, r(17), |a| {
        a.tfr(r(20), r(18)).end();
        a.tfr(r(23), r(6)).end();
        a.tfr(r(24), r(19)).end();
        hardware_loop(a, r(15), |a| {
            a.vmemu_pi(v(0), r(20), 1).end();
            a.vmemu_pi(v(1), r(23), 1).end();
            a.vadd_sf_sf(v(2), v(0), v(1)).end();
            a.vconv_sf_qf(v(2), v(2)).end();
            a.addi(r(24), r(24), 128).vmemu_st(r(24), 0, v(2));
        });
        a.add(r(18), r(18), r(27)).end();
        a.add(r(19), r(19), r(27)).end();
    });
}

/// `x1 cos - x2 sin` and `x2 cos + x1 sin`, for the halves `x1` and `x2`
/// of every head. Worker 0 does it all.
fn rope(a: &mut Asm) {
    let ret = a.label();
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, ret).end();
    // r5: x; r6: table; r8: out; r9: T; r10: H; r11: half.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    field(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(11), 6);
    a.asli(r(12), r(11), 2).end(); // bytes of a half
    a.lsri(r(13), r(11), 5).end(); // vectors of a half
    repeat(a, r(9), |a| {
        // r14: heads left; r6: cos of the row, r15: sin.
        a.tfr(r(14), r(10)).end();
        a.add(r(15), r(6), r(12)).end();
        repeat(a, r(14), |a| {
            a.tfr(r(16), r(5)).end();
            a.add(r(17), r(5), r(12)).end();
            a.tfr(r(18), r(8)).end();
            a.add(r(19), r(8), r(12)).end();
            a.tfr(r(20), r(6)).end();
            a.tfr(r(21), r(15)).end();
            hardware_loop(a, r(13), |a| {
                a.vmemu_pi(v(0), r(16), 1).end();
                a.vmemu_pi(v(1), r(17), 1).end();
                a.vmemu_pi(v(2), r(20), 1).end();
                a.vmemu_pi(v(3), r(21), 1).end();
                a.vmpy_sf_sf(v(4), v(0), v(2)).end();
                a.vmpy_sf_sf(v(5), v(1), v(3)).end();
                a.vmpy_sf_sf(v(6), v(1), v(2)).end();
                a.vmpy_sf_sf(v(7), v(0), v(3)).end();
                a.vsub_qf_qf(v(4), v(4), v(5)).end();
                a.vadd_qf_qf(v(6), v(6), v(7)).end();
                a.vconv_sf_qf(v(4), v(4)).end();
                a.vconv_sf_qf(v(6), v(6)).end();
                a.vmemu_st(r(18), 0, v(4)).end();
                a.addi(r(18), r(18), 128).addi(r(19), r(19), 128);
                a.vmemu_st(r(19), 0, v(6));
            });
            // The next head.
            a.asli(r(28), r(12), 1).end();
            a.add(r(5), r(5), r(28)).end();
            a.add(r(8), r(8), r(28)).end();
        });
        a.asli(r(28), r(12), 1).end();
        a.add(r(6), r(6), r(28)).end();
    });
    a.bind(ret);
}

/// For every (t, head) pair of this worker: the scores of the rows it sees,
/// 32 at a time by a [`Tree`], those past the end masked; their softmax,
/// in the scratch memory; and the sum of the rows of `v` they weigh. Query
/// `t` sees rows to `rows + t`, or to `rows` if attention is full.
fn attention(a: &mut Asm, lanes: Label) {
    // r5: q; r6: k; r8: v; r9: out; r10: D; r11: Hq; r12: heads per group;
    // r13: rows seen at t = 0; r14: scale, then 1 if causal; r15: pairs per
    // worker; r27: bytes per row of k and v.
    address(a, r(5), 1);
    address(a, r(6), 2);
    address(a, r(8), 3);
    address(a, r(9), 4);
    field(a, r(10), 5);
    field(a, r(11), 6);
    field(a, r(12), 7);
    field(a, r(13), 8);
    field(a, r(14), 9);
    field(a, r(15), 10);
    field(a, r(27), 11);
    a.tfri(r(7), -4).end();
    const K: ExpConstants = ExpConstants { base: 6 };
    ExpConstants::load(a, K.base, r(28));
    // v5: lanes; v29: lowest; v30: the scale.
    a.adr(r(28), lanes).end();
    a.vmem(v(5), r(28), 0).end();
    splat(a, v(29), LOWEST, r(28));
    a.vsplat(v(30), r(14)).end();
    field(a, r(14), 13);
    // This worker's pairs, from the first: r16: pair; r17: how many.
    // T is the number of pairs over Hq: the range gives the count.
    let pairs = r(28);
    field(a, pairs, 12);
    range(a, r(16), r(17), pairs, r(15));
    a.asli(r(26), r(10), 2).end(); // bytes per head
    a.lsri(r(15), r(10), 5).end(); // vectors per head
    // r18: t; r19: head of the pair, by subtracting Hq.
    a.tfri(r(18), 0).end();
    a.tfr(r(19), r(16)).end();
    let split = a.label();
    let split_done = a.label();
    a.bind(split);
    a.cmp_gt(P0, r(11), r(19)).end();
    a.jump_if(P0, split_done).end();
    a.sub(r(19), r(19), r(11)).end();
    a.addi(r(18), r(18), 1).end();
    a.jump(split).end();
    a.bind(split_done);
    let tree = Tree {
        base: Tree::BASE,
        rt: r(7),
    };
    repeat(a, r(17), |a| {
        // r20: kv head of the head, by subtracting the group size.
        a.tfri(r(20), 0).end();
        a.tfr(r(21), r(19)).end();
        let group = a.label();
        let group_done = a.label();
        a.bind(group);
        a.cmp_gt(P0, r(12), r(21)).end();
        a.jump_if(P0, group_done).end();
        a.sub(r(21), r(21), r(12)).end();
        a.addi(r(20), r(20), 1).end();
        a.jump(group).end();
        a.bind(group_done);
        // r21: rows seen; r22: groups of 32 of them; r23: q of the pair;
        // r24: k of the kv head.
        a.mpyi(r(21), r(18), r(14)).end();
        a.add(r(21), r(21), r(13)).end();
        a.addi(r(22), r(21), 31).end();
        a.lsri(r(22), r(22), 5).end();
        a.mpyi(r(23), r(16), r(26)).end();
        a.add(r(23), r(5), r(23)).end();
        a.mpyi(r(24), r(20), r(26)).end();
        a.add(r(24), r(6), r(24)).end();
        // Scores, a group at a time: r0: their place in the scratch; r1:
        // rows past the group's first.
        a.tfr(r(0), SCRATCH).end();
        a.tfr(r(1), r(21)).end();
        a.vassign(v(31), v(29)).end(); // the largest score
        a.tfr(r(2), r(22)).end();
        repeat(a, r(2), |a| {
            for column in 0..32 {
                a.tfr(r(3), r(23)).end();
                a.tfr(r(25), r(24)).end();
                zero(a, v(4));
                hardware_loop(a, r(15), |a| {
                    a.vmemu_pi(v(0), r(3), 1).end();
                    a.vmemu_pi(v(1), r(25), 1).end();
                    a.vmpy_sf_sf(v(2), v(0), v(1)).end();
                    a.vadd_qf_qf(v(4), v(4), v(2));
                });
                tree.push(a, column, v(4));
                a.add(r(24), r(24), r(27)).end();
            }
            a.vconv_sf_qf(v(0), Tree::RESULT).end();
            a.vmpy_sf_sf(v(0), v(0), v(30)).end();
            a.vconv_sf_qf(v(0), v(0)).end();
            a.vsplat(v(1), r(1)).end();
            a.vcmp_gt_w(Q0, v(1), v(5)).end();
            a.vmux(v(0), Q0, v(0), v(29)).end();
            a.vmax_sf(v(31), v(31), v(0)).end();
            a.vmem_st_pi(r(0), 1, v(0)).end();
            a.addi(r(1), r(1), -32).end();
        });
        max_lanes(a, v(31), v(0), r(28));
        // Their exponentials, and the sum in v28.
        a.tfr(r(0), SCRATCH).end();
        zero(a, v(28));
        hardware_loop(a, r(22), |a| {
            a.vmem(v(0), r(0), 0).end();
            a.vsub_sf_sf(v(0), v(0), v(31)).end();
            a.vconv_sf_qf(v(0), v(0)).end();
            exp(a, K, v(0), v(0), [v(1), v(2), v(3), v(4)]);
            a.vadd_qf_sf(v(28), v(28), v(0)).end();
            a.addi(r(0), r(0), 128).vmem_st(r(0), 0, v(0));
        });
        sum_lanes(a, v(28), v(0), r(28));
        a.vconv_sf_qf(v(28), v(28)).end();
        a.tfri(r(28), 0).end();
        a.vextract(r(1), v(28), r(28)).end();
        reciprocal(a, r(2), r(1), [r(3), r(25)]);
        a.vsplat(v(28), r(2)).end();
        // The weighted sum of v, a vector of the head at a time: r0: the
        // vector's place in v; r1: in out.
        a.mpyi(r(0), r(20), r(26)).end();
        a.add(r(0), r(8), r(0)).end();
        a.mpyi(r(1), r(16), r(26)).end();
        a.add(r(1), r(9), r(1)).end();
        a.tfr(r(2), r(15)).end();
        repeat(a, r(2), |a| {
            a.tfr(r(3), SCRATCH).end();
            a.tfr(r(25), r(0)).end();
            zero(a, v(4));
            hardware_loop(a, r(21), |a| {
                a.memw(r(24), r(3), 0).end();
                a.vsplat(v(1), r(24)).end();
                a.vmemu(v(0), r(25), 0).end();
                a.add(r(25), r(25), r(27)).addi(r(3), r(3), 4).end();
                a.vmpy_sf_sf(v(2), v(1), v(0)).end();
                a.vadd_qf_qf(v(4), v(4), v(2));
            });
            a.vconv_sf_qf(v(4), v(4)).end();
            a.vmpy_sf_sf(v(4), v(4), v(28)).end();
            a.vconv_sf_qf(v(4), v(4)).end();
            a.vmemu_st(r(1), 0, v(4)).end();
            a.addi(r(0), r(0), 128).addi(r(1), r(1), 128).end();
        });
        // The next pair.
        a.addi(r(16), r(16), 1).end();
        a.addi(r(19), r(19), 1).end();
        a.cmp_eq(P0, r(19), r(11)).end();
        let same_t = a.label();
        a.jump_unless(P0, same_t).end();
        a.tfri(r(19), 0).end();
        a.addi(r(18), r(18), 1).end();
        a.bind(same_t);
    });
}
