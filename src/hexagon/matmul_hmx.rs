//! Matrix products on HMX: `out [M, N] = x [M, K] b [N, K]^T`, with
//! weights packed ahead as tiles of `f16` (see [`pack`]).
//!
//! HMX multiplies `f16` and accumulates far more precisely, so results
//! follow `f32` arithmetic closely:
//!
//! - A row of `x` is scaled by a power of 2 that brings its largest value
//!   to [1, 2), and split into two `f16` parts: its top 11 bits, and what
//!   remains, rounded. Both multiply the weights into the accumulators.
//! - A column of the weights is scaled likewise for `bf16` weights, which
//!   `f16` then holds exactly; `int8` weights are integers in `f16`, and
//!   their scales are the columns' scales.
//! - The accumulators are stored as `f16`, and kept; the product of that
//!   tile by a negated identity leaves what the `f16` values miss, stored
//!   as `f16` too. The two sum to the result, which the scales of its row
//!   and column then scale back.
//!
//! The workers convert `x` to tiles in VTCM, and copy the weight tiles of
//! the first group of 32 columns. Then while worker 0 multiplies a group on
//! HMX, the others copy the weights of the next group, and convert the
//! results of the one before to `out`: weights and results take two
//! buffers each, in turn. At last, all convert the last results.

use super::{
    asm::{Asm, D, P, Q, R, V, W},
    hmx::{Activation, TILE},
    kernels::{repeat, splat},
    program::{DATA_CONTEXT, DATA_VTCM, HMX_LOCK, HMX_UNLOCK, barrier, call_import},
};

/// Words of the command, after the kernel: `x, packed weights, out, M, K,
/// N, scales of the columns, row pairs per worker, vectors of a group's
/// weights per worker`, then where in VTCM the parts are, from its start
/// (the first part of `x` is at 0): `second part of x, weights, negated
/// identity, bias, results, row scales`. Parts per worker are for all of
/// them in the low half, and for all but worker 0 in the high half.
pub(super) const WORDS: usize = 16;

/// The parts of VTCM, in bytes from its start, for `m` rows of `x` and
/// `k` columns: offsets of the parts of the command, and the size.
pub(super) fn layout(m: usize, k: usize) -> ([usize; 6], usize) {
    let (row_tiles, depth) = (m.div_ceil(32), k / 32);
    let x = row_tiles * depth * TILE;
    let weights = 2 * x;
    let identity = weights + 2 * depth * TILE;
    let bias = identity + TILE;
    let results = bias + TILE;
    let rows = results + 4 * row_tiles * TILE;
    let end = rows + row_tiles * 32 * 4;
    ([x, weights, identity, bias, results, rows], end)
}

/// Weights of a matrix product, `b [N, K]` (as the rows of a column), as
/// HMX takes them: for each group of 32 columns, `K / 32` tiles, each
/// element (row, column) at `f16` index `64 (row / 2) + 2 column + row %
/// 2`, the row of the tile along `K`. `values(n, k)` is element `k` of
/// column `n`, divided by `scales[n]`, which `f16` holds exactly. Codes of
/// `int8` weights take the same places, a byte each, which the kernel
/// widens to `f16` as it copies them.
pub(super) fn pack<T: Copy>(n: usize, k: usize, value: impl Fn(usize, usize) -> T, out: &mut [T]) {
    let depth = k / 32;
    for group in 0..n / 32 {
        for tile in 0..depth {
            let base = (group * depth + tile) * TILE / 2;
            for row in 0..32 {
                for column in 0..32 {
                    let index = 64 * (row / 2) + 2 * column + row % 2;
                    out[base + index] = value(32 * group + column, 32 * tile + row);
                }
            }
        }
    }
}

/// The `f16` nearest `x`, ties to even, subnormal or infinite as it falls.
pub(super) fn f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs >= 0x7f80_0000 {
        return sign | 0x7c00 | if abs > 0x7f80_0000 { 0x200 } else { 0 };
    }
    let exponent = (abs >> 23) as i32 - 127 + 15;
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    if exponent <= 0 {
        // Subnormal: the mantissa, with its leading 1, shifted to steps of
        // 2^-24, rounded.
        if exponent < -10 {
            return sign;
        }
        let m = (abs & 0x7f_ffff) | 0x80_0000;
        let shift = (14 - exponent) as u32;
        let half = 1 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let mut h = m >> shift;
        if rest > half || (rest == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let rounded = abs + 0xfff + ((abs >> 13) & 1);
    let h = (rounded >> 13) as i32 - (112 << 10);
    sign | h.min(0x7c00) as u16
}

fn r(n: u8) -> R {
    R(n)
}

fn v(n: u8) -> V {
    V(n)
}

const P0: P = P(0);
const Q0: Q = Q(0);
const Q1: Q = Q(1);

// Kernel state, kept through calls and barriers: the command, the worker,
// the workers, the pool, the VTCM, tiles along K, tiles along M, the group
// of columns.
const CMD: R = R(16);
const WORKER: R = R(17);
const WORKERS: R = R(18);
const POOL: R = R(19);
const VTCM: R = R(20);
const DEPTH: R = R(21);
const ROW_TILES: R = R(22);
const GROUP: R = R(23);

/// Constants of the conversions, in `v20` up.
const ABS: V = V(20);
const MANTISSA: V = V(21);
const IMPLICIT: V = V(22);
const SIGN: V = V(23);
const ONE: V = V(24);
const C13: V = V(25);
const C14: V = V(26);
const C31: V = V(27);
const C8: V = V(28);
const ROUND: V = V(29);
const ZERO: V = V(30);
const LOW: V = V(31);

fn constants(a: &mut Asm) {
    for (d, value) in [
        (ABS, 0x7fff_ffff),
        (MANTISSA, 0x7f_ffff),
        (IMPLICIT, 0x80_0000),
        (SIGN, 0x8000),
        (ONE, 1),
        (C13, 13),
        (C14, 14),
        (C31, 31),
        (C8, 8),
        (ROUND, 0xfff),
        (LOW, 0xffff),
    ] {
        splat(a, d, value, r(28));
    }
    a.vxor(ZERO, ZERO, ZERO).end();
}

/// `f16` bits of the parts of `x` (`f32`) scaled by `2^(112 - bias)`, in
/// the low halves of `hi` and `lo`: its top bits, and what remains,
/// rounded. `bias10` is `bias << 10`. Changes `t[..]`.
fn split(a: &mut Asm, x: V, bias: V, bias10: V, hi: V, lo: V, t: [V; 8]) {
    let [abs, e, ef, m, sh, sign, l, c] = t;
    a.vand(abs, x, ABS).end();
    a.tfri(r(28), 16).end();
    a.vlsr_w(sign, x, r(28)).end();
    a.vand(sign, sign, SIGN).end();
    a.tfri(r(28), 23).end();
    a.vlsr_w(e, abs, r(28)).end();
    a.vsub_w(ef, e, bias).end();
    a.vand(m, abs, MANTISSA).end();
    a.vor(m, m, IMPLICIT).end();
    // The top bits: of a normal `f16`, or of a subnormal one, shifted by
    // 14 - ef (at most 31).
    a.tfri(r(28), 13).end();
    a.vlsr_w(hi, abs, r(28)).end();
    a.vsub_w(hi, hi, bias10).end();
    a.vsub_w(sh, C14, ef).end();
    a.vmin_w(sh, sh, C31).end();
    a.vlsr_wv(lo, m, sh).end();
    a.vcmp_gt_w(Q0, ef, ZERO).end();
    a.vmux(hi, Q0, hi, lo).end();
    a.vor(hi, hi, sign).end();
    // What remains: the bits below, `l`, of 2^(e - 150) each.
    a.vmux(sh, Q0, C13, sh).end();
    a.vasl_wv(l, ONE, sh).end();
    a.vsub_w(l, l, ONE).end();
    a.vand(l, m, l).end();
    // As an `f32`: normalized by its leading zeros `c`, of exponent
    // e + 8 - c. None if `l` is 0, or that is not positive.
    a.vcl0_w(c, l).end();
    a.vasl_wv(m, l, c).end();
    a.tfri(r(28), 8).end();
    a.vlsr_w(m, m, r(28)).end();
    a.vand(m, m, MANTISSA).end();
    a.vadd_w(e, e, C8).end();
    a.vsub_w(e, e, c).end();
    a.vcmp_gt_w(Q1, e, ZERO).end();
    a.tfri(r(28), 23).end();
    a.vasl_w(e, e, r(28)).end();
    a.vor(abs, e, m).end();
    a.vmux(abs, Q1, abs, ZERO).end();
    a.vcmp_gt_w(Q1, l, ZERO).end();
    a.vmux(abs, Q1, abs, ZERO).end();
    // Rounded to `f16`, normal or subnormal.
    a.tfri(r(28), 23).end();
    a.vlsr_w(e, abs, r(28)).end();
    a.vsub_w(ef, e, bias).end();
    a.tfri(r(28), 13).end();
    a.vlsr_w(c, abs, r(28)).end();
    a.vand(c, c, ONE).end();
    a.vadd_w(c, c, ROUND).end();
    a.vadd_w(lo, abs, c).end();
    a.vlsr_w(lo, lo, r(28)).end();
    a.vsub_w(lo, lo, bias10).end();
    a.vand(m, abs, MANTISSA).end();
    a.vor(m, m, IMPLICIT).end();
    a.vsub_w(sh, C14, ef).end();
    a.vmin_w(sh, sh, C31).end();
    a.vsub_w(c, sh, ONE).end();
    a.vasl_wv(c, ONE, c).end();
    a.vadd_w(m, m, c).end();
    a.vlsr_wv(m, m, sh).end();
    a.vcmp_gt_w(Q0, ef, ZERO).end();
    a.vmux(lo, Q0, lo, m).end();
    a.vor(lo, lo, sign).end();
}

/// `f32` bits of the `f16` in the low half of `h`, scaled by
/// `2^(bias - 112)`; `bias23` is `bias << 23`. Changes `t[..]`.
fn widen(a: &mut Asm, d: V, h: V, bias: V, bias23: V, t: [V; 4]) {
    let [sign, hm, c, s] = t;
    a.vand(sign, h, SIGN).end();
    a.tfri(r(28), 16).end();
    a.vasl_w(sign, sign, r(28)).end();
    a.vand(hm, h, LOW).end();
    splat(a, s, 0x7fff, r(28));
    a.vand(hm, hm, s).end();
    // Normal.
    a.tfri(r(28), 13).end();
    a.vasl_w(d, hm, r(28)).end();
    a.vadd_w(d, d, bias23).end();
    // Subnormal: of exponent 22 - c + bias, normalized.
    a.vcl0_w(c, hm).end();
    a.vsub_w(s, c, C8).end();
    a.vasl_wv(s, hm, s).end();
    a.vand(s, s, MANTISSA).end();
    a.vsub_w(c, bias, c).end();
    splat(a, sign, 22, r(28));
    a.vadd_w(c, c, sign).end();
    a.tfri(r(28), 23).end();
    a.vasl_w(c, c, r(28)).end();
    a.vor(s, s, c).end();
    splat(a, c, 0x3ff, r(28));
    a.vcmp_gt_w(Q0, hm, c).end();
    a.vmux(d, Q0, d, s).end();
    a.vcmp_gt_w(Q0, hm, ZERO).end();
    a.vmux(d, Q0, d, ZERO).end();
    // The sign, again.
    a.vand(sign, h, SIGN).end();
    a.tfri(r(28), 16).end();
    a.vasl_w(sign, sign, r(28)).end();
    a.vor(d, d, sign).end();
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

/// This worker's part of `count` units, by the units per worker in
/// `cmd[word]`: of all workers, or of `helpers`, all but worker 0. The
/// first in `start`, how many in `len` (none or less). Changes `r28`.
fn range(a: &mut Asm, start: R, len: R, count: R, word: usize, helpers: bool) {
    field(a, r(28), word);
    if helpers {
        a.lsri(r(28), r(28), 16).end();
        a.addi(start, WORKER, -1).end();
        a.mpyi(start, start, r(28)).end();
    } else {
        a.tfrx(len, 0xffff).end();
        a.and(r(28), r(28), len).end();
        a.mpyi(start, WORKER, r(28)).end();
    }
    a.add(len, start, r(28)).end();
    a.min(len, len, count).end();
    a.sub(len, len, start).end();
}

/// `d = VTCM + cmd[word]`.
fn part(a: &mut Asm, d: R, word: usize) {
    a.memw(d, CMD, 4 * word as i32).end();
    a.add(d, d, VTCM).end();
}

/// The kernel. See [`WORDS`] for its command.
pub(super) fn emit(a: &mut Asm) {
    // A frame keeps the link register, for the calls. The dispatcher keeps
    // its own registers.
    a.allocframe(8).end();
    a.tfr(CMD, r(0)).end();
    a.tfr(WORKER, r(1)).end();
    a.tfr(WORKERS, r(2)).end();
    a.tfr(POOL, r(3)).end();
    a.adr_data(r(5), DATA_VTCM).end();
    a.memw(VTCM, r(5), 0).end();
    field(a, r(5), 4);
    a.addi(r(5), r(5), 31).end();
    a.lsri(ROW_TILES, r(5), 5).end();
    field(a, r(5), 5);
    a.lsri(DEPTH, r(5), 5).end();
    constants(a);

    // Worker 0: the negated identity, and a bias of zeros.
    let others = a.label();
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, others).end();
    part(a, r(6), 12);
    for _ in 0..TILE / 128 + 1 {
        a.vmem_st(r(6), 0, ZERO).end();
        a.addi(r(6), r(6), 128).end();
    }
    part(a, r(6), 12);
    a.tfrx(r(7), 0xbc00).end();
    a.tfrx(r(8), 0xbc00_0000).end();
    for j in 0..16 {
        a.memw_st(r(6), 136 * j, r(7)).end();
        a.memw_st(r(6), 136 * j + 4, r(8)).end();
    }
    a.bind(others);

    convert_x(a);
    a.barrier().end();
    a.tfr(r(2), WORKERS).end();
    barrier(a, r(2));

    // Worker 0 takes HMX.
    let not_first = a.label();
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, not_first).end();
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(0), r(5), 0).end();
    call_import(a, HMX_LOCK);
    part(a, r(6), 13);
    a.hmx_clear().end();
    a.hmx_bias(r(6)).end();
    a.bind(not_first);

    // The groups of 32 columns: r24 of them. The first group's weights.
    field(a, r(24), 6);
    a.lsri(r(24), r(24), 5).end();
    a.tfri(r(25), 0).end();
    copy_weights(a, r(25), false);
    a.barrier().end();
    a.tfr(r(2), WORKERS).end();
    barrier(a, r(2));
    a.tfri(GROUP, 0).end();
    let top = a.label();
    a.bind(top);
    let helper = a.label();
    let next = a.label();
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, helper).end();
    multiply(a, GROUP);
    a.jump(next).end();
    a.bind(helper);
    let no_copy = a.label();
    let no_results = a.label();
    a.addi(r(25), GROUP, 1).end();
    a.cmp_gt(P0, r(24), r(25)).end();
    a.jump_unless(P0, no_copy).end();
    copy_weights(a, r(25), true);
    a.bind(no_copy);
    a.cmp_gti(P0, GROUP, 0).end();
    a.jump_unless(P0, no_results).end();
    a.addi(r(25), GROUP, -1).end();
    convert_out(a, r(25), true);
    a.bind(no_results);
    a.bind(next);
    a.barrier().end();
    a.tfr(r(2), WORKERS).end();
    barrier(a, r(2));
    a.addi(GROUP, GROUP, 1).end();
    a.cmp_gt(P0, r(24), GROUP).end();
    a.jump_if(P0, top).end();
    a.addi(r(25), r(24), -1).end();
    convert_out(a, r(25), false);

    let done = a.label();
    a.cmp_eqi(P0, WORKER, 0).end();
    a.jump_unless(P0, done).end();
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(0), r(5), 0).end();
    call_import(a, HMX_UNLOCK);
    a.bind(done);
    a.dealloc_return().end();
}

/// This worker's row pairs of `x` to tiles in VTCM, both parts, with the
/// scale of each row, as the bias of its conversion, in the row scales.
fn convert_x(a: &mut Asm) {
    // r6: the pair; r7: pairs left.
    a.asli(r(9), ROW_TILES, 4).end();
    range(a, r(6), r(7), r(9), 8, false);
    repeat(a, r(7), |a| {
        // For both rows (r10, then r11), the start (r12, r13) and the bias
        // (v16, v18; and shifted by 10, v17, v19).
        a.asli(r(10), r(6), 1).end();
        a.addi(r(11), r(10), 1).end();
        for (row, start, bias, bias10) in [(10, 12, 16, 17), (11, 13, 18, 19)] {
            row_bias(a, r(row), r(start), v(bias), v(bias10));
        }
        // r14: the first tile's vector of the pair; r15: tiles left.
        a.lsri(r(14), r(6), 4).end();
        a.mpyi(r(14), r(14), DEPTH).end();
        a.asli(r(14), r(14), 11).end();
        a.andi(r(28), r(6), 15).end();
        a.asli(r(28), r(28), 7).end();
        a.add(r(14), r(14), r(28)).end();
        a.add(r(14), r(14), VTCM).end();
        field(a, r(9), 10);
        a.tfr(r(15), DEPTH).end();
        repeat(a, r(15), |a| {
            a.vmemu_pi(v(0), r(12), 1).end();
            a.vmemu_pi(v(1), r(13), 1).end();
            let t = [2, 3, 4, 5, 6, 7, 8, 9].map(v);
            split(a, v(0), v(16), v(17), v(10), v(11), t);
            split(a, v(1), v(18), v(19), v(12), v(13), t);
            a.vand(v(10), v(10), LOW).end();
            a.tfri(r(28), 16).end();
            a.vasl_w(v(12), v(12), r(28)).end();
            a.vor(v(10), v(10), v(12)).end();
            a.vand(v(11), v(11), LOW).end();
            a.vasl_w(v(13), v(13), r(28)).end();
            a.vor(v(11), v(11), v(13)).end();
            a.vmem_st(r(14), 0, v(10)).end();
            a.add(r(28), r(14), r(9)).end();
            a.vmem_st(r(28), 0, v(11)).end();
            a.addi(r(14), r(14), TILE as i32).end();
        });
        a.addi(r(6), r(6), 1).end();
    });
}

/// For `row` of `x`: where it starts, in `start`, and the bias of its
/// conversion, in every lane of `bias` (and `bias << 10` in `bias10`),
/// also kept in the row scales. A row past `x` reads the first, and its
/// bias makes it zeros. Changes `r24` to `r28`, `v0`, `v1`.
fn row_bias(a: &mut Asm, row: R, start: R, bias: V, bias10: V) {
    let past = a.label();
    let done = a.label();
    field(a, r(24), 4);
    a.cmp_gt(P0, r(24), row).end();
    address(a, start, 1);
    a.jump_unless(P0, past).end();
    field(a, r(25), 5);
    a.mpyi(r(25), r(25), row).end();
    a.asli(r(25), r(25), 2).end();
    a.add(start, start, r(25)).end();
    // The largest magnitude, as integers.
    a.vxor(v(0), v(0), v(0)).end();
    a.tfr(r(26), start).end();
    a.tfr(r(27), DEPTH).end();
    repeat(a, r(27), |a| {
        a.vmemu_pi(v(1), r(26), 1).end();
        a.vand(v(1), v(1), ABS).end();
        a.vmax_w(v(0), v(0), v(1)).end();
    });
    for shift in [64, 32, 16, 8, 4] {
        a.tfri(r(28), shift).end();
        a.vror(v(1), v(0), r(28)).end();
        a.vmax_w(v(0), v(0), v(1)).end();
    }
    a.tfri(r(28), 0).end();
    a.vextract(r(25), v(0), r(28)).end();
    // Its exponent e: the bias is e - 15, or 112 for a row of zeros, or
    // of values below 2^-112, which become zeros.
    a.lsri(r(25), r(25), 23).end();
    a.addi(r(26), r(25), -15).end();
    a.cmp_gti(P0, r(25), 14).end();
    a.tfri(r(25), 112).end();
    a.mux(r(25), P0, r(26), r(25)).end();
    a.jump(done).end();
    a.bind(past);
    a.tfri(r(25), 1000).end();
    a.bind(done);
    part(a, r(26), 15);
    a.asli(r(27), row, 2).end();
    a.add(r(26), r(26), r(27)).end();
    a.memw_st(r(26), 0, r(25)).end();
    a.vsplat(bias, r(25)).end();
    a.asli(r(25), r(25), 10).end();
    a.vsplat(bias10, r(25)).end();
}

/// This worker's vectors of the weight tiles of `group`, to its buffer in
/// VTCM: `f16` tiles as they are, `int8` ones widened to `f16` (marked by
/// bit 0 of the weights' offset). Changes `r6` to `r13`, `v0` to `v12`.
fn copy_weights(a: &mut Asm, group: R, helpers: bool) {
    let (int8, done) = (a.label(), a.label());
    field(a, r(13), 2);
    a.andi(r(13), r(13), 1).end();
    a.cmp_eqi(P0, r(13), 1).end();
    a.jump_if(P0, int8).end();
    copy_weights_of(a, group, helpers, false);
    a.jump(done).end();
    a.bind(int8);
    copy_weights_of(a, group, helpers, true);
    a.bind(done);
}

/// [`copy_weights`], of `int8` tiles or `f16` ones. A vector of `int8`
/// becomes two of `f16`, in order, of bits built from each code `c`, which
/// `f16` holds exactly: of `a = |c|` with `z` leading zeros (of 16), the
/// mantissa is `a << (z - 5)`, whose top bit, at bit 10, adds 1 to the
/// exponent `(29 - z) << 10`; for `a = 0` that is 0, and so is the
/// exponent, the smaller (unsigned) of it and the mantissa `<< 5`. Then the
/// sign of `c`. (The `qf16` subtraction of `1152` from `1152 + c` is no
/// exact path: its results that are multiples of 4 come out 1 higher.)
fn copy_weights_of(a: &mut Asm, group: R, helpers: bool, int8: bool) {
    // A group's tiles in the pool: 2^shift bytes each.
    let shift = if int8 { 10 } else { 11 };
    // r6: the first vector; r7: vectors; r8: from; r9: to.
    a.asli(r(9), DEPTH, shift - 7).end();
    range(a, r(6), r(7), r(9), 9, helpers);
    a.mpyi(r(8), group, DEPTH).end();
    a.asli(r(8), r(8), shift).end();
    address(a, r(9), 2);
    if int8 {
        a.addi(r(9), r(9), -1).end();
    }
    a.add(r(8), r(8), r(9)).end();
    a.asli(r(28), r(6), 7).end();
    a.add(r(8), r(8), r(28)).end();
    weight_buffer(a, r(9), group);
    a.add(r(9), r(9), r(28)).end();
    if int8 {
        a.add(r(9), r(9), r(28)).end();
    }
    // This worker's part of the next group, if any (of r24), fetched to L2
    // ahead: r11:10 is `width : width << 16 | 1`, of fewer than 2^16
    // bytes. Not past the weights: that faults.
    let none = a.label();
    a.cmp_gti(P0, r(7), 0).end();
    a.jump_unless(P0, none).end();
    a.addi(r(13), group, 1).end();
    a.cmp_gt(P0, r(24), r(13)).end();
    a.jump_unless(P0, none).end();
    a.asli(r(11), r(7), 7).end();
    a.asli(r(10), r(11), 16).end();
    a.addi(r(10), r(10), 1).end();
    a.asli(r(12), DEPTH, shift).end();
    a.add(r(12), r(8), r(12)).end();
    a.l2fetch(r(12), D(10)).end();
    a.bind(none);
    // The constants of the widening: 5, 29 and the sign, in halves; shifts
    // of 10 and 5.
    let (c5, c29, sign) = (v(4), v(5), v(6));
    if int8 {
        splat(a, c5, 0x0005_0005, r(12));
        splat(a, c29, 0x001d_001d, r(12));
        splat(a, sign, 0x8000_8000, r(12));
        a.tfri(r(12), 10).end();
        a.tfri(r(13), 5).end();
    }
    repeat(a, r(7), |a| {
        a.vmem_pi(v(0), r(8), 1).end();
        if int8 {
            let (abs, zeros, shift, mantissa, exponent, top) =
                (v(7), v(8), v(9), v(10), v(11), v(12));
            a.vunpack_b(W(2), v(0)).end();
            for t in [v(2), v(3)] {
                a.vabs_h(abs, t).end();
                a.vcl0_h(zeros, abs).end();
                a.vsub_h(shift, zeros, c5).end();
                a.vasl_hv(mantissa, abs, shift).end();
                a.vsub_h(exponent, c29, zeros).end();
                a.vasl_h(exponent, exponent, r(12)).end();
                a.vasl_h(top, mantissa, r(13)).end();
                a.vmin_uh(exponent, exponent, top).end();
                a.vadd_h(exponent, exponent, mantissa).end();
                a.vand(t, t, sign).end();
                a.vor(t, t, exponent).end();
                a.vmem_st_pi(r(9), 1, t).end();
            }
        } else {
            a.vmem_st_pi(r(9), 1, v(0)).end();
        }
    });
}

/// `d` = the buffer of the weights of `group` in VTCM. Changes `r12`.
fn weight_buffer(a: &mut Asm, d: R, group: R) {
    part(a, d, 11);
    a.andi(r(12), group, 1).end();
    a.mpyi(r(12), r(12), DEPTH).end();
    a.asli(r(12), r(12), 11).end();
    a.add(d, d, r(12)).end();
}

/// `d` = the buffer of the results of `group` in VTCM. Changes `r12`.
fn result_buffer(a: &mut Asm, d: R, group: R) {
    part(a, d, 14);
    a.andi(r(12), group, 1).end();
    a.mpyi(r(12), r(12), ROW_TILES).end();
    a.asli(r(12), r(12), 12).end();
    a.add(d, d, r(12)).end();
}

/// Worker 0: the products of `group` on HMX, for every tile of rows.
fn multiply(a: &mut Asm, group: R) {
    // r6: the row tile; r7: row tiles left; r8: its first tile of x, first
    // part; r9: the offset of the second part; r10: the results; r16: the
    // weights.
    a.tfri(r(6), 0).end();
    a.tfr(r(7), ROW_TILES).end();
    a.tfr(r(8), VTCM).end();
    field(a, r(9), 10);
    result_buffer(a, r(10), group);
    weight_buffer(a, r(26), group);
    a.tfrx(r(5), TILE as u32 - 1).end();
    repeat(a, r(7), |a| {
        for second in [false, true] {
            // r11: x; r12: the weights; r13: tiles left; r14: these tiles.
            if second {
                a.add(r(11), r(8), r(9)).end();
            } else {
                a.tfr(r(11), r(8)).end();
            }
            a.tfr(r(12), r(26)).end();
            a.tfr(r(13), DEPTH).end();
            repeat(a, r(13), |a| {
                a.tfri(r(14), 32).end();
                a.min(r(14), r(14), r(13)).end();
                a.asli(r(15), r(14), 11).end();
                a.addi(r(15), r(15), -1).end();
                a.hmx_activation(r(11), r(15), Activation::Deep);
                a.hmx_weight(r(12), r(15)).end();
                a.addi(r(15), r(15), 1).end();
                a.add(r(11), r(11), r(15)).end();
                a.add(r(12), r(12), r(15)).end();
                // The repeat counts one down.
                a.sub(r(13), r(13), r(14)).end();
                a.addi(r(13), r(13), 1).end();
            });
        }
        // The result as `f16`, kept; then what it misses.
        a.hmx_store_retain(r(10), r(5)).end();
        a.barrier().end();
        part(a, r(12), 12);
        a.hmx_activation(r(10), r(5), Activation::Deep);
        a.hmx_weight(r(12), r(5)).end();
        a.addi(r(11), r(10), TILE as i32).end();
        a.hmx_store(r(11), r(5)).end();
        a.hmx_clear().end();
        a.addi(r(10), r(10), 2 * TILE as i32).end();
        a.asli(r(28), DEPTH, 11).end();
        a.add(r(8), r(8), r(28)).end();
    });
}

/// This worker's row pairs of the results of `group`, to `out`.
fn convert_out(a: &mut Asm, group: R, helpers: bool) {
    // r6: the pair; r7: pairs left; r15: the results.
    a.asli(r(9), ROW_TILES, 4).end();
    range(a, r(6), r(7), r(9), 8, helpers);
    result_buffer(a, r(15), group);
    // v15: the scales of the group's columns.
    field(a, r(8), 7);
    a.add(r(8), r(8), POOL).end();
    a.asli(r(9), group, 7).end();
    a.add(r(8), r(8), r(9)).end();
    a.vmemu(v(15), r(8), 0).end();
    repeat(a, r(7), |a| {
        // r10: the vector of the pair in the results.
        a.lsri(r(10), r(6), 4).end();
        a.asli(r(10), r(10), 12).end();
        a.andi(r(28), r(6), 15).end();
        a.asli(r(28), r(28), 7).end();
        a.add(r(10), r(10), r(28)).end();
        a.add(r(10), r(10), r(15)).end();
        a.vmem(v(0), r(10), 0).end();
        a.addi(r(10), r(10), TILE as i32).end();
        a.vmem(v(1), r(10), 0).end();
        for half in 0..2u8 {
            // r12: the row; its bias in v16, shifted by 23 in v17.
            a.asli(r(12), r(6), 1).end();
            a.addi(r(12), r(12), half as i32).end();
            let skip = a.label();
            field(a, r(13), 4);
            a.cmp_gt(P0, r(13), r(12)).end();
            a.jump_unless(P0, skip).end();
            part(a, r(13), 15);
            a.asli(r(14), r(12), 2).end();
            a.add(r(13), r(13), r(14)).end();
            a.memw(r(13), r(13), 0).end();
            a.vsplat(v(16), r(13)).end();
            a.asli(r(13), r(13), 23).end();
            a.vsplat(v(17), r(13)).end();
            if half == 0 {
                a.vand(v(2), v(0), LOW).end();
                a.vand(v(3), v(1), LOW).end();
            } else {
                a.tfri(r(28), 16).end();
                a.vlsr_w(v(2), v(0), r(28)).end();
                a.vlsr_w(v(3), v(1), r(28)).end();
            }
            let t = [6, 7, 8, 9].map(v);
            widen(a, v(4), v(2), v(16), v(17), t);
            widen(a, v(5), v(3), v(16), v(17), t);
            a.vadd_sf_sf(v(4), v(4), v(5)).end();
            a.vconv_sf_qf(v(4), v(4)).end();
            a.vmpy_sf_sf(v(4), v(4), v(15)).end();
            a.vconv_sf_qf(v(4), v(4)).end();
            // out + 4 (row N + 32 group).
            field(a, r(13), 6);
            a.mpyi(r(13), r(13), r(12)).end();
            a.asli(r(14), group, 5).end();
            a.add(r(13), r(13), r(14)).end();
            a.asli(r(13), r(13), 2).end();
            address(a, r(14), 3);
            a.add(r(13), r(13), r(14)).end();
            a.vmemu_st(r(13), 0, v(4)).end();
            a.bind(skip);
        }
        a.addi(r(6), r(6), 1).end();
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16() {
        for (x, h) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (-2.5, 0xc100),
            (65504.0, 0x7bff),
            (1e6, 0x7c00),
            (6.1035156e-5, 0x0400),
            (5.9604645e-8, 0x0001),
            (1e-9, 0),
            (1.0 + 1.0 / 2048.0, 0x3c00),
            (1.0 + 3.0 / 2048.0, 0x3c02),
        ] {
            assert_eq!(super::f16(x), h, "{x}");
        }
    }
}
