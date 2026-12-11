//! The program of every core: wait for a command, run its kernel, repeat.
//!
//! A command is written to core memory by the transaction, after the DMA
//! setup that feeds the kernel; its first word, the kernel, goes last. Input
//! streams into two buffers in turn, set up once for the session: every
//! kernel takes an even number of chunks, so each starts at the first.
//!
//! Lane-wise operations share one kernel, which calls a routine per 16 lanes:
//! the host passes the routine's address in the command.

use super::math::{self, Env, Left, Right};
use crate::aie2::{Assembler, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, isa::Reg::*, isa::*};

/// Core memory.
pub mod memory {
    pub const COMMAND: u32 = 0x0000;
    pub const CONSTANTS: u32 = 0x0100;
    pub const X_HIGH: u32 = 0x0800;
    pub const X_LOW: u32 = 0x1800;
    /// Input buffers.
    pub const W: [u32; 2] = [0x2800, 0x2C00];
    /// The first operand of lane-wise kernels.
    pub const SCRATCH: u32 = 0x3000;
    pub const Y: u32 = 0x6000;
    pub const END: u32 = 0x1_0000;
}
/// Longest vector of a matrix product.
pub const MAX_COLUMNS: usize = (memory::X_LOW - memory::X_HIGH) as usize / 2;
/// Most `f32` values a lane-wise kernel takes per core.
pub const MAX_LANES: usize = (memory::Y - memory::SCRATCH) as usize / 4;

/// Locks, with their initial values.
pub mod lock {
    pub const W_FREE: u8 = 0;
    pub const W_FULL: u8 = 1;
    pub const Y_FREE: u8 = 2;
    pub const Y_FULL: u8 = 3;
    pub const INITIAL: [(u8, u8); 4] = [(W_FREE, 2), (W_FULL, 0), (Y_FREE, 1), (Y_FULL, 0)];
}

/// Bytes of an input buffer.
pub const CHUNK_BYTES: usize = 1024;
/// Rows of a matrix product per accumulator.
pub const BLOCK: usize = 16;
/// Columns of a block per buffer of weights.
pub const CHUNK: usize = CHUNK_BYTES / (2 * BLOCK);

/// Command words: the kernel, then its parameters. Inputs come in pairs of
/// chunks, in the order of the parameters that count them.
pub mod command {
    /// `y = W x`: columns / 64, blocks of rows, pairs of `x`. The weights
    /// follow `x`, in blocks of rows, transposed.
    pub const MATRIX_VECTOR: u32 = 1;
    /// `y = f(a)` or `f(a, b)` for a [routine](super::Routine): its address,
    /// whether it takes `b`, pairs of each input.
    pub const MAP: u32 = 2;
    /// `y = x / sqrt(mean(x^2) + eps) * w` for `w` in `bf16`: pairs of `x`,
    /// pairs of `w`, length / 16, `1 / (2 length)` in three `bf16` parts
    /// (two words), bits of `eps / 2`.
    pub const RMS_NORM: u32 = 3;
}

/// Lane-wise functions, `D = f(A, B)` or `f(B)`.
#[derive(Clone, Copy, Debug)]
pub enum Routine {
    Add,
    Mul,
    Silu,
}

/// A core's program, with the addresses of its routines.
pub struct Core {
    pub code: Vec<u8>,
    pub routines: [u32; 3],
}

/// Pairs of chunks taken by `bytes`.
pub fn chunk_pairs(bytes: usize) -> usize {
    bytes.div_ceil(2 * CHUNK_BYTES)
}

// Registers kept by all kernels. Kernels and routines take the rest.
const MINUS_ONE: Reg = R(0);
const ONE: Reg = R(1);
const MODE_BF16: Reg = R(2);
const SHIFT_HALF: Reg = R(3);
const ZERO: Reg = R(4);
const MODE_ACC: Reg = R(5);
const EVEN: Reg = R(21);
const ZEROS: Reg = X(11);
const CONSTANTS: Reg = P(6);
const COMMAND_POINTER: Reg = P(7);
const ENV: Env = Env {
    bf16: MODE_BF16,
    f32: MODE_ACC,
    even: EVEN,
    constants: CONSTANTS,
    zeros: ZEROS,
    minus_one: MINUS_ONE,
};
// Arguments and result of routines.
const A: Reg = Bm(0);
const B: Reg = Bm(1);
const D: Reg = Bm(2);

fn lock(id: u8) -> u8 {
    CORE_LOCAL_LOCKS + id
}

fn local(address: u32) -> u32 {
    CORE_LOCAL_MEMORY + address
}

pub fn program() -> Core {
    let mut a = Assembler::default();
    a.emit(mova(MINUS_ONE, -1));
    a.emit(mova(ONE, 1));
    a.emit(mova(MODE_BF16, MODE_BF16_ELEMENTWISE));
    a.emit(mova(SHIFT_HALF, -16));
    a.emit(mova(ZERO, 0));
    a.emit(mova(MODE_ACC, MODE_F32));
    a.emit(mova(EVEN, shuffle::EVEN_16));
    a.emit(vbcst16(ZEROS, ZERO));
    a.emit(movxm(COMMAND_POINTER, local(memory::COMMAND)));
    a.emit(movxm(CONSTANTS, local(memory::CONSTANTS) + 1024));
    // Wait for a kernel, and take it.
    let top = a.label();
    a.bind(top);
    let (kernel, test) = (R(19), R(20));
    a.emit(lda(kernel, COMMAND_POINTER, 0));
    a.emit(jz(kernel, top));
    a.emit(st(ZERO, COMMAND_POINTER, 0));
    type Kernel = fn(&mut Assembler);
    let kernels: [(u32, Kernel); 3] = [
        (command::MATRIX_VECTOR, matrix_vector),
        (command::MAP, map),
        (command::RMS_NORM, rms_norm),
    ];
    let labels: Vec<_> = kernels.iter().map(|_| a.label()).collect();
    for (&(id, _), &label) in kernels.iter().zip(&labels) {
        a.emit(add_imm(test, kernel, -(id as i32)));
        a.emit(jz(test, label));
    }
    a.emit(jump(top));
    for (&(_, kernel), &label) in kernels.iter().zip(&labels) {
        a.bind(label);
        kernel(&mut a);
        a.emit(jump(top));
    }

    let routines = [a.label(), a.label(), a.label()];
    let label = |r: Routine| routines[r as usize];
    a.bind(label(Routine::Add));
    a.emit(vadd(D, A, B, MODE_ACC));
    a.emit(ret());
    // Silu goes on to multiply.
    a.bind(label(Routine::Silu));
    let (e, one) = (Bm(3), Bm(4));
    math::exp(&mut a, ENV, e, B, true);
    math::load_acc(&mut a, ENV, one, math::ONE);
    a.emit(vadd(e, e, one, MODE_ACC));
    math::reciprocal(&mut a, ENV, A, e);
    a.bind(label(Routine::Mul));
    math::multiply(&mut a, ENV, D, A, B);
    a.emit(ret());

    let code = a.finish();
    Core {
        routines: routines.map(|label| code.address(label)),
        code: code.bytes,
    }
}

/// Runs `body` on each chunk of `pairs` pairs of input, `p` pointing at it.
fn each_chunk(a: &mut Assembler, pairs: Reg, p: Reg, body: impl FnOnce(&mut Assembler)) {
    let (count, next, sum) = (R(23), R(24), R(25));
    a.emit(add(count, pairs, pairs));
    a.emit(movxm(next, local(memory::W[0])));
    a.emit(movxm(sum, local(memory::W[0]) + local(memory::W[1])));
    let top = a.label();
    a.bind(top);
    a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
    a.emit(mov(p, next));
    body(a);
    a.emit(release(lock(lock::W_FREE), ONE));
    a.emit(sub(next, sum, next));
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

/// Runs `body` `count` times, which must not be zero.
fn repeat(a: &mut Assembler, count: Reg, body: impl FnOnce(&mut Assembler)) {
    let top = a.label();
    a.bind(top);
    body(a);
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

/// Copies `pairs` pairs of input chunks to `memory::SCRATCH`.
fn copy_input(a: &mut Assembler, pairs: Reg) {
    let (source, target, count) = (P(0), P(3), R(7));
    a.emit(movxm(target, local(memory::SCRATCH)));
    each_chunk(a, pairs, source, |a| {
        a.emit(mova(count, (CHUNK_BYTES / 256) as i32));
        repeat(a, count, |a| {
            for i in 0..8 {
                a.emit(vlda(W(i), source, 32 * i as i32));
                a.emit(vst(W(i), target, 32 * i as i32));
            }
            a.emit(padda(source, 256));
            a.emit(padds(target, 256));
        });
    });
}

fn load(a: &mut Assembler, d: Reg, p: Reg) {
    let Bm(n) = d else { unreachable!() };
    a.emit(vlda_acc(Am(2 * n), p, 0));
    a.emit(vlda_acc(Am(2 * n + 1), p, 32));
    a.emit(padda(p, 64));
}

fn store(a: &mut Assembler, s: Reg, p: Reg) {
    let Bm(n) = s else { unreachable!() };
    a.emit(vst_acc(Am(2 * n), p, 0));
    a.emit(vst_acc(Am(2 * n + 1), p, 32));
    a.emit(padds(p, 64));
}

/// `y = f(a, b)`, 16 lanes at a time: `a` from a copy, `b` as it comes.
fn map(a: &mut Assembler) {
    let (pairs, binary, count) = (R(6), R(8), R(7));
    let (routine, first, input, y) = (P(0), P(1), P(2), P(5));
    a.emit(lda(binary, COMMAND_POINTER, 8));
    a.emit(lda(pairs, COMMAND_POINTER, 12));
    let unary = a.label();
    a.emit(jz(binary, unary));
    copy_input(a, pairs);
    a.bind(unary);
    a.emit(lda(routine, COMMAND_POINTER, 4));
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(first, local(memory::SCRATCH)));
    a.emit(movxm(y, local(memory::Y)));
    each_chunk(a, pairs, input, |a| {
        a.emit(mova(count, (CHUNK_BYTES / 64) as i32));
        repeat(a, count, |a| {
            load(a, A, first);
            load(a, B, input);
            a.emit(call(routine));
            store(a, D, y);
        });
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// `y = x / sqrt(mean(x^2) + eps) * w`, for one row.
fn rms_norm(a: &mut Assembler) {
    let (pairs, weight_pairs, vectors, scalar, odd) = (R(6), R(8), R(9), R(10), R(11));
    let (first, input, y) = (P(1), P(2), P(5));
    a.emit(lda(pairs, COMMAND_POINTER, 4));
    a.emit(lda(weight_pairs, COMMAND_POINTER, 8));
    a.emit(lda(vectors, COMMAND_POINTER, 12));
    copy_input(a, pairs);
    let (x, sum, t, u) = (Bm(0), Bm(1), Bm(2), Bm(3));
    let (left, right) = (Left([X(0), X(1), X(2)]), Right([X(3), X(4)]));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
    a.emit(movxm(first, local(memory::SCRATCH)));
    repeat(a, vectors, |a| {
        load(a, x, first);
        math::square(a, ENV, sum, Some(sum), x);
    });
    math::sum_lanes(a, ENV, t, sum, scalar);
    // h = (mean(x^2) + eps) / 2, then 1 / sqrt(2 h).
    let [b1, b3] = right.0;
    a.emit(lda(scalar, COMMAND_POINTER, 16));
    a.emit(lshl(odd, scalar, SHIFT_HALF));
    a.emit(vbcst16(b1, scalar));
    a.emit(vbcst16(b3, odd));
    a.emit(vmov(math::high(b1), math::low(b3)));
    a.emit(lda(scalar, COMMAND_POINTER, 20));
    a.emit(vbcst16(b3, scalar));
    a.emit(vmov(math::high(b3), math::low(b1)));
    a.emit(lda(scalar, COMMAND_POINTER, 24));
    a.emit(vbcst32(X(10), scalar));
    a.emit(vmov_x(u, X(10)));
    math::split_left(a, ENV, t, left);
    math::product(a, ENV, sum, Some(u), left, right);
    math::reciprocal_sqrt(a, ENV, t, sum, [scalar, odd]);
    math::split_right(a, ENV, t, right);
    // x / sqrt(..) * w, the weights coming 32 vectors a chunk.
    let (count, pair, single) = (R(7), X(8), X(9));
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(first, local(memory::SCRATCH)));
    a.emit(movxm(y, local(memory::Y)));
    each_chunk(a, weight_pairs, input, |a| {
        a.emit(mova(count, (CHUNK_BYTES / 32) as i32));
        repeat(a, count, |a| {
            load(a, x, first);
            math::split_left(a, ENV, x, left);
            math::product(a, ENV, u, None, left, right);
            a.emit(vlda(math::low(pair), input, 0));
            a.emit(padda(input, 32));
            a.emit(vmov(math::high(pair), math::low(pair)));
            a.emit(vmov(math::low(single), math::low(pair)));
            a.emit(vmov(math::high(single), math::low(ZEROS)));
            math::scale(a, ENV, sum, u, pair, single);
            store(a, sum, y);
        });
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// `y = W x` for blocks of 16 rows of `W`, each block transposed: 16 rows
/// of each column together. `x` is `f32`, split into a high and a low `bf16`
/// part, each multiplied with two columns at a time.
fn matrix_vector(a: &mut Assembler) {
    let (columns, blocks, x_pairs, groups) = (R(6), R(7), R(18), R(16));
    let (x, x_high, x_low, w, y) = (P(0), P(1), P(2), P(3), P(5));
    a.emit(lda(columns, COMMAND_POINTER, 4));
    a.emit(lda(blocks, COMMAND_POINTER, 8));
    a.emit(lda(x_pairs, COMMAND_POINTER, 12));

    // Split `x`, 16 elements at a time.
    a.emit(movxm(x_high, local(memory::X_HIGH)));
    a.emit(movxm(x_low, local(memory::X_LOW)));
    each_chunk(a, x_pairs, x, |a| {
        a.emit(mova(groups, (CHUNK_BYTES / 64) as i32));
        repeat(a, groups, |a| {
            let (full, back, rest, high, low) = (Bm(4), Bm(5), Bm(6), W(20), W(21));
            load(a, full, x);
            a.emit(vconv_bf16(high, full));
            a.emit(vconv_f32(back, high));
            a.emit(vsub(rest, full, back, MODE_ACC));
            a.emit(vconv_bf16(low, rest));
            a.emit(vst(high, x_high, 0));
            a.emit(vst(low, x_low, 0));
            a.emit(padds(x_high, 32));
            a.emit(padds(x_low, 32));
        });
    });

    // Rows, a block at a time, the weights coming in chunks of `CHUNK`
    // columns: a chunk pair per 64 columns.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    repeat(a, blocks, |a| {
        let (acc_high, acc_low, sum) = (Bm(0), Bm(1), Bm(2));
        a.emit(vmul(acc_high, ZEROS, ZEROS, MODE_BF16));
        a.emit(vmul(acc_low, ZEROS, ZEROS, MODE_BF16));
        a.emit(movxm(x_high, local(memory::X_HIGH)));
        a.emit(movxm(x_low, local(memory::X_LOW)));
        each_chunk(a, columns, w, |a| {
            for j in 0..CHUNK as u8 / 2 {
                // Two register sets in turn, for the scheduler to overlap.
                let s = j % 2;
                let (weights, b_high, t_high, b_low, t_low) = (
                    X(5 * s),
                    X(5 * s + 1),
                    X(5 * s + 2),
                    X(5 * s + 3),
                    X(5 * s + 4),
                );
                let (pair_high, odd_high, pair_low, odd_low) =
                    (R(8 + 4 * s), R(9 + 4 * s), R(10 + 4 * s), R(11 + 4 * s));
                // Columns `2j` and `2j + 1` of `x`, broadcast to the low and
                // the high half of a vector.
                for (pair, odd, b, t, source) in [
                    (pair_high, odd_high, b_high, t_high, x_high),
                    (pair_low, odd_low, b_low, t_low, x_low),
                ] {
                    a.emit(lda(pair, source, 4 * j as i32));
                    a.emit(lshl(odd, pair, SHIFT_HALF));
                    a.emit(vbcst16(b, pair));
                    a.emit(vbcst16(t, odd));
                    a.emit(vmov(math::high(b), math::low(t)));
                }
                a.emit(vlda(math::low(weights), w, 64 * j as i32));
                a.emit(vlda(math::high(weights), w, 64 * j as i32 + 32));
                a.emit(vmac(acc_high, acc_high, weights, b_high, MODE_BF16));
                a.emit(vmac(acc_low, acc_low, weights, b_low, MODE_BF16));
            }
            a.emit(padda(x_high, CHUNK as i32 * 2));
            a.emit(padda(x_low, CHUNK as i32 * 2));
        });
        a.emit(vadd(sum, acc_high, acc_low, MODE_ACC));
        store(a, sum, y);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}
