//! The program of every core: wait for a command, run its kernel, repeat.
//!
//! A command is written to core memory by the transaction, along with the
//! DMA setup that feeds the kernel, and started by setting a lock.

use crate::aie2::{Assembler, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, isa::Reg::*, isa::*};

/// Core memory.
pub mod memory {
    pub const COMMAND: u32 = 0x0000;
    pub const X: u32 = 0x0100;
    pub const X_HIGH: u32 = 0x1A00;
    pub const X_LOW: u32 = 0x2600;
    pub const W: [u32; 2] = [0x3200, 0x3600];
    pub const Y: u32 = 0x4000;
    pub const END: u32 = 0x1_0000;
}
/// Longest vector of a matrix product.
pub const MAX_COLUMNS: usize = (memory::X_HIGH - memory::X) as usize / 4;

/// Locks, with their initial values.
pub mod lock {
    pub const COMMAND: u8 = 0;
    pub const X_FREE: u8 = 1;
    pub const X_FULL: u8 = 2;
    pub const W_FREE: u8 = 3;
    pub const W_FULL: u8 = 4;
    pub const Y_FREE: u8 = 5;
    pub const Y_FULL: u8 = 6;
    pub const INITIAL: [(u8, u8); 7] = [
        (COMMAND, 0),
        (X_FREE, 1),
        (X_FULL, 0),
        (W_FREE, 2),
        (W_FULL, 0),
        (Y_FREE, 1),
        (Y_FULL, 0),
    ];
}

/// Rows of a matrix product per accumulator.
pub const BLOCK: usize = 16;
/// Columns of a block per buffer of weights.
pub const CHUNK: usize = 32;

/// Command words: the kernel, then its parameters.
pub mod command {
    /// `y = W x`, with parameters: columns / 64, blocks of rows.
    pub const MATRIX_VECTOR: u32 = 1;
}

// Registers kept by all kernels.
const MINUS_ONE: Reg = R(0);
const ONE: Reg = R(1);
const MODE_BF16: Reg = R(2);
const SHIFT_HALF: Reg = R(3);
const MODE_ACC: Reg = R(5);
const ZEROS: Reg = X(11);
const COMMAND_POINTER: Reg = P(7);

fn lock(id: u8) -> u8 {
    CORE_LOCAL_LOCKS + id
}

fn local(address: u32) -> u32 {
    CORE_LOCAL_MEMORY + address
}

pub fn program() -> Vec<u8> {
    let mut a = Assembler::default();
    a.emit(mova(MINUS_ONE, -1));
    a.emit(mova(ONE, 1));
    a.emit(mova(MODE_BF16, MODE_BF16_ELEMENTWISE));
    a.emit(mova(SHIFT_HALF, -16));
    a.emit(mova(R(4), 0));
    a.emit(mova(MODE_ACC, MODE_F32));
    a.emit(vbcst16(ZEROS, R(4)));
    a.emit(movxm(COMMAND_POINTER, local(memory::COMMAND)));
    let top = a.label();
    a.bind(top);
    a.emit(acquire(lock(lock::COMMAND), MINUS_ONE));
    matrix_vector(&mut a);
    a.emit(jump(top));
    a.finish()
}

/// `y = W x` for blocks of 16 rows of `W`, each block transposed: 16 rows
/// of each column together. `x` is `f32`, split into a high and a low `bf16`
/// part, each multiplied with two columns at a time.
fn matrix_vector(a: &mut Assembler) {
    let (chunk_pairs, blocks, chunks_left, groups) = (R(6), R(7), R(18), R(16));
    let (x, x_high, x_low, w0, w1, y) = (P(0), P(1), P(2), P(3), P(4), P(5));
    a.emit(lda(chunk_pairs, COMMAND_POINTER, 4));
    a.emit(lda(blocks, COMMAND_POINTER, 8));

    // Split `x`, 16 elements at a time.
    a.emit(acquire(lock(lock::X_FULL), MINUS_ONE));
    a.emit(mova(R(17), 2));
    a.emit(lshl(groups, chunk_pairs, R(17)));
    for (p, address) in [
        (x, memory::X),
        (x_high, memory::X_HIGH),
        (x_low, memory::X_LOW),
    ] {
        a.emit(movxm(p, local(address)));
    }
    let split = a.label();
    a.bind(split);
    let (full, back, rest, high, low) = (Bm(4), Bm(5), Bm(6), W(20), W(21));
    a.emit(vlda_acc(Am(8), x, 0));
    a.emit(vlda_acc(Am(9), x, 32));
    a.emit(padda(x, 64));
    a.emit(vconv_bf16(high, full));
    a.emit(vconv_f32(back, high));
    a.emit(vsub(rest, full, back, MODE_ACC));
    a.emit(vconv_bf16(low, rest));
    a.emit(vst(high, x_high, 0));
    a.emit(vst(low, x_low, 0));
    a.emit(padds(x_high, 32));
    a.emit(padds(x_low, 32));
    a.emit(add_imm(groups, groups, -1));
    a.emit(jnz(groups, split));
    a.emit(release(lock(lock::X_FREE), ONE));

    // Rows, a block at a time.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    for (p, address) in [(w0, memory::W[0]), (w1, memory::W[1]), (y, memory::Y)] {
        a.emit(movxm(p, local(address)));
    }
    let block = a.label();
    a.bind(block);
    let (acc_high, acc_low, sum) = (Bm(0), Bm(1), Bm(2));
    a.emit(vmul(acc_high, ZEROS, ZEROS, MODE_BF16));
    a.emit(vmul(acc_low, ZEROS, ZEROS, MODE_BF16));
    a.emit(movxm(x_high, local(memory::X_HIGH)));
    a.emit(movxm(x_low, local(memory::X_LOW)));
    a.emit(mov(chunks_left, chunk_pairs));
    let chunk = a.label();
    a.bind(chunk);
    for w in [w0, w1] {
        a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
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
            // Columns `2j` and `2j + 1` of `x`, broadcast to the low and the
            // high half of a vector.
            for (pair, odd, b, t, source) in [
                (pair_high, odd_high, b_high, t_high, x_high),
                (pair_low, odd_low, b_low, t_low, x_low),
            ] {
                a.emit(lda(pair, source, 4 * j as i32));
                a.emit(lshl(odd, pair, SHIFT_HALF));
                a.emit(vbcst16(b, pair));
                a.emit(vbcst16(t, odd));
                a.emit(vmov(high_half(b), low_half(t)));
            }
            a.emit(vlda(low_half(weights), w, 64 * j as i32));
            a.emit(vlda(high_half(weights), w, 64 * j as i32 + 32));
            a.emit(vmac(acc_high, acc_high, weights, b_high, MODE_BF16));
            a.emit(vmac(acc_low, acc_low, weights, b_low, MODE_BF16));
        }
        a.emit(release(lock(lock::W_FREE), ONE));
        a.emit(padda(x_high, CHUNK as i32 * 2));
        a.emit(padda(x_low, CHUNK as i32 * 2));
    }
    a.emit(add_imm(chunks_left, chunks_left, -1));
    a.emit(jnz(chunks_left, chunk));
    a.emit(vadd(sum, acc_high, acc_low, MODE_ACC));
    a.emit(vst_acc(Am(4), y, 0));
    a.emit(vst_acc(Am(5), y, 32));
    a.emit(padds(y, 64));
    a.emit(add_imm(blocks, blocks, -1));
    a.emit(jnz(blocks, block));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

fn low_half(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n),
        _ => unreachable!(),
    }
}

fn high_half(reg: Reg) -> Reg {
    match reg {
        X(n) => W(2 * n + 1),
        _ => unreachable!(),
    }
}
