//! The program of every core: take a command, run its kernel, repeat.
//!
//! Every core takes three packets for each command, into buffers in turn:
//! the commands of all cores, in [`memory::COMMANDS`], then the values
//! that kernels take, in each of [`memory::IN`], maybe a word only. Kernels
//! work on them in place: commands give their addresses in core memory. The
//! rest of their input streams into two buffers in turn. Buffers are set up
//! once for the session.
//!
//! Lane-wise operations share one kernel, which calls a routine per 16 lanes:
//! the host passes the routine's address in the command.

use super::math::{self, Env, Left, Right, high, low};
use crate::aie2::{Assembler, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, isa::Reg::*, isa::*};

/// Core memory.
pub mod memory {
    /// The address of the core's own command.
    pub const OWN: u32 = 0x0000;
    /// See [`math::table`](super::math::table).
    pub const CONSTANTS: u32 = 0x0100;
    /// `x` of matrix products in `bf16` parts, see [`split`](super::split),
    /// and the tables and inputs of other kernels.
    pub const X: u32 = 0x0800;
    /// Buffers of streamed input.
    pub const W: [u32; 2] = [0x2800, 0x2C00];
    /// Commands of all cores, [`COMMAND_WORDS`](super::COMMAND_WORDS) each.
    pub const COMMANDS: u32 = 0x3000;
    /// Buffers of the values a command takes: `x` of matrix products is
    /// normalized in place in the first.
    pub const IN: [u32; 2] = [0x3200, 0x5200];
    pub const Y: u32 = 0x7200;
    /// Scores of attention, whose output goes to `Y`.
    pub const SCORES: u32 = 0x7A00;
    /// Scales of 16 blocks of rows of `int8` weights: a chunk.
    pub const SCALES: u32 = 0xFC00;
    pub const END: u32 = 0x1_0000;
}
const _: () = assert!(memory::CONSTANTS + math::TABLE_BYTES <= memory::X);
/// Longest vector of a matrix product.
pub const MAX_COLUMNS: usize = (memory::W[0] - memory::X) as usize / 4;
/// Most `f32` values of an input buffer.
pub const MAX_INPUT: usize = (memory::IN[1] - memory::IN[0]) as usize / 4;
/// Most values of `q` and of the output of attention per core: heads times
/// their length.
pub const MAX_QUERY: usize = (memory::SCORES - memory::Y) as usize / 4;
/// Most scores of attention per core: heads times rows, rounded up to 16.
pub const MAX_SCORES: usize = (memory::END - memory::SCORES) as usize / 4;
/// Score of rows past the last, whose weight comes out about zero.
const PAST_THE_END: f32 = -1e30;

/// Locks, with their initial values: each `FULL` lock follows its `FREE` one.
pub mod lock {
    pub const W_FREE: u8 = 0;
    pub const W_FULL: u8 = 1;
    pub const Y_FREE: u8 = 2;
    pub const Y_FULL: u8 = 3;
    pub const IN_FREE: u8 = 4;
    pub const IN_FULL: u8 = 5;
    pub const INITIAL: [(u8, u8); 6] = [
        (W_FREE, 2),
        (W_FULL, 0),
        (Y_FREE, 1),
        (Y_FULL, 0),
        (IN_FREE, 3),
        (IN_FULL, 0),
    ];
}

/// Bytes of an input buffer.
pub const CHUNK_BYTES: usize = 1024;
/// Rows of a matrix product per accumulator.
pub const BLOCK: usize = 16;
/// Columns of a block per buffer of weights.
pub const CHUNK: usize = CHUNK_BYTES / (2 * BLOCK);

/// Command words: the kernel, then its parameters. Streamed inputs come in
/// whole chunks, in the order of the parameters that count them.
pub mod command {
    /// Takes the two packets, and nothing else.
    pub const NOP: u32 = 0;
    /// Products of `x`, the first input, with blocks of 16 rows of `W`, in
    /// units of one or two blocks, each unit going through a
    /// [routine](super::Routine): `B` is the last block, `A` the one before
    /// or a row of the residual. Words: chunks of a block, columns / 16, 0,
    /// chunks of the weight of an [RMS norm](RMS_NORM) of `x` or 0, its scale
    /// (two words) and `eps / 2`, the routine, the address of the rows of the
    /// residual or 0, units, blocks per unit, whether the weights are `int8`.
    /// The weights come last, in blocks of rows, transposed. `int8` ones come
    /// as nibbles, a chunk of their scales before every
    /// [`SCALED_BLOCKS`](super::SCALED_BLOCKS) blocks.
    pub const MATRIX_VECTOR: u32 = 1;
    /// `y = f(b)` or `f(a, b)` for a routine: its address, the address of
    /// `a`, vectors of 16 lanes, the address of `b`.
    pub const MAP: u32 = 2;
    /// `y = x / sqrt(mean(x^2) + eps) * w` for `w` in `bf16`: the address of
    /// `x`, chunks of `w`, length / 16, the scale `1 / (2 length)` in three
    /// `bf16` parts (two words), bits of `eps / 2`.
    pub const RMS_NORM: u32 = 3;
    /// Rotary embedding of heads of `x`, by a table of the cosines of its
    /// angles followed by their sines: heads, vectors of 16 lanes per half a
    /// head, the address of `x`, chunks of the table, bytes of half a head.
    pub const ROPE: u32 = 4;
    /// Attention of a group of heads of `q` to the rows of `k` and `v` they
    /// share: heads, vectors of 64 lanes per head, the address of `q`,
    /// chunks of `k` and of `v`, rows per chunk, vectors of 16 scores per
    /// head, scores past the last row, bytes of a head's scores, the scale
    /// (bits of an `f32`), bytes of a row, vectors of 16 lanes of `q`. Rows
    /// of `k` and `v` come in whole chunks: those past the last get a weight
    /// of about zero.
    pub const ATTENTION: u32 = 5;
    /// Values from the stream as they are: chunks.
    pub const LOAD: u32 = 6;
}

/// Blocks of `int8` rows whose scales fill a chunk.
pub const SCALED_BLOCKS: usize = CHUNK_BYTES / (4 * BLOCK);
/// What an `int8` weight `q` adds up to from its nibbles made `bf16`: `q`
/// is stored as `q + 128`, and the high bytes add `128 + 16 * 128`.
const INT8_OFFSET: f32 = 2304.0;

/// Words of a command, at most.
pub const COMMAND_WORDS: usize = 16;
/// Packets for each command: the commands, then the values kernels take.
pub const PACKETS: usize = 3;

/// The address of the command of core `index`, for it to find.
pub fn own_command(index: usize) -> u32 {
    local(memory::COMMANDS) + (index * COMMAND_WORDS * 4) as u32
}

/// Bytes of input a command streams: the streams of its task must add up to
/// them, or the core waits forever, or leaves some for the next command.
pub fn input_bytes(command: &[u32]) -> usize {
    let word = |i: usize| command[i] as usize;
    let chunks = match command[0] {
        command::NOP | command::MAP => 0,
        command::MATRIX_VECTOR => {
            let blocks = word(10) * word(11);
            let scales = word(12) * blocks.div_ceil(SCALED_BLOCKS);
            word(4) + blocks * word(1) + scales
        }
        command::RMS_NORM => word(2),
        command::ROPE => word(4),
        command::ATTENTION => 2 * word(4),
        command::LOAD => word(1),
        other => panic!("No command {other}"),
    };
    chunks * CHUNK_BYTES
}

/// Lane-wise functions, `D = f(A, B)` or `f(B)`.
#[derive(Clone, Copy, Debug)]
pub enum Routine {
    Identity,
    Add,
    Mul,
    Silu,
    /// `silu(A) B`
    SiluMul,
}
const ROUTINES: usize = 5;

/// A core's program, with the addresses of its routines.
pub struct Core {
    pub code: Vec<u8>,
    pub routines: [u32; ROUTINES],
}

/// Chunks taken by `bytes`.
pub fn chunks(bytes: usize) -> usize {
    bytes.div_ceil(CHUNK_BYTES)
}

// Registers kept by all kernels. Kernels and routines take the rest.
const MINUS_ONE: Reg = R(0);
const ONE: Reg = R(1);
const MODE_BF16: Reg = R(2);
const SHIFT_HALF: Reg = R(3);
const ZERO: Reg = R(4);
const MODE_ACC: Reg = R(5);
const EVEN: Reg = R(21);
/// The input buffer that the next chunk lands in, from one command to the
/// next.
const NEXT: Reg = R(27);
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
/// `INT8_OFFSET` times the sum of `x`, in matrix products.
const OFFSET: Reg = Bm(7);
/// With `bf16` operands, the multiplier configuration of `MODE_ACC` takes a
/// 4 x 8 matrix times an 8 x 4 one, each row by row.
const MODE_MATRIX: Reg = MODE_ACC;

fn lock(id: u8) -> u8 {
    CORE_LOCAL_LOCKS + id
}

fn local(address: u32) -> u32 {
    CORE_LOCAL_MEMORY + address
}

/// The address in core memory of byte `offset` of input buffer `index`, for
/// commands.
pub fn input_address(index: usize, offset: usize) -> u32 {
    assert!(offset < MAX_INPUT * 4);
    local(memory::IN[index]) + offset as u32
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
    a.emit(movxm(P(0), local(memory::OWN)));
    a.emit(lda(COMMAND_POINTER, P(0), 0));
    a.emit(movxm(NEXT, local(memory::W[0])));
    a.emit(movxm(CONSTANTS, local(memory::CONSTANTS) + 1024));
    // Take a command, with what it takes, and its kernel.
    let top = a.label();
    a.bind(top);
    let (kernel, test) = (R(19), R(20));
    for _ in 0..PACKETS {
        a.emit(acquire(lock(lock::IN_FULL), MINUS_ONE));
    }
    a.emit(lda(kernel, COMMAND_POINTER, 0));
    type Kernel = fn(&mut Assembler);
    let kernels: [(u32, Kernel); 6] = [
        (command::MATRIX_VECTOR, matrix_vector),
        (command::MAP, map),
        (command::RMS_NORM, rms_norm),
        (command::ROPE, rope),
        (command::ATTENTION, attention),
        (command::LOAD, load_values),
    ];
    let (labels, finish): (Vec<_>, _) = (kernels.iter().map(|_| a.label()).collect(), a.label());
    for (&(id, _), &label) in kernels.iter().zip(&labels) {
        a.emit(add_imm(test, kernel, -(id as i32)));
        a.emit(jz(test, label));
    }
    a.emit(jump(finish));
    for (&(_, kernel), &label) in kernels.iter().zip(&labels) {
        a.bind(label);
        kernel(&mut a);
        a.emit(jump(finish));
    }
    a.bind(finish);
    for _ in 0..PACKETS {
        a.emit(release(lock(lock::IN_FREE), ONE));
    }
    a.emit(jump(top));

    let routines = [(); ROUTINES].map(|_| a.label());
    let label = |r: Routine| routines[r as usize];
    a.bind(label(Routine::Identity));
    copy_acc(&mut a, D, B);
    a.emit(ret());
    a.bind(label(Routine::Add));
    a.emit(vadd(D, A, B, MODE_ACC));
    a.emit(ret());
    a.bind(label(Routine::SiluMul));
    let (s, t) = (Bm(5), Bm(6));
    sigmoid(&mut a, s, A);
    math::multiply(&mut a, ENV, t, A, s);
    math::multiply(&mut a, ENV, D, t, B);
    a.emit(ret());
    // Silu goes on to multiply.
    a.bind(label(Routine::Silu));
    sigmoid(&mut a, A, B);
    a.bind(label(Routine::Mul));
    math::multiply(&mut a, ENV, D, A, B);
    a.emit(ret());

    let code = a.finish();
    Core {
        routines: routines.map(|label| code.address(label)),
        code: code.bytes,
    }
}

/// `d = 1 / (1 + exp(-x))`
fn sigmoid(a: &mut Assembler, d: Reg, x: Reg) {
    let (e, one) = (Bm(3), Bm(4));
    math::exp(a, ENV, e, x, true);
    math::load_acc(a, ENV, one, math::ONE);
    a.emit(vadd(e, e, one, MODE_ACC));
    math::reciprocal(a, ENV, d, e);
}

fn copy_acc(a: &mut Assembler, d: Reg, s: Reg) {
    a.emit(vmov_x(X(10), s));
    a.emit(vmov_x(d, X(10)));
}

/// Runs `body` on each of `chunks` chunks of input, which must not be zero,
/// `p` pointing at it.
fn each_chunk(a: &mut Assembler, chunks: Reg, p: Reg, body: impl FnOnce(&mut Assembler)) {
    let (count, sum) = (R(23), R(25));
    a.emit(mov(count, chunks));
    a.emit(movxm(sum, local(memory::W[0]) + local(memory::W[1])));
    let top = a.label();
    a.bind(top);
    a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
    a.emit(mov(p, NEXT));
    body(a);
    a.emit(release(lock(lock::W_FREE), ONE));
    a.emit(sub(NEXT, sum, NEXT));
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

/// Copies `chunks` chunks of input to `address`.
fn copy_input(a: &mut Assembler, chunks: Reg, address: u32) {
    copy_chunks(a, chunks, address, [P(0), P(3)], R(7));
}

/// [`copy_input`] with the registers it takes.
fn copy_chunks(
    a: &mut Assembler,
    chunks: Reg,
    address: u32,
    [source, target]: [Reg; 2],
    count: Reg,
) {
    a.emit(movxm(target, local(address)));
    each_chunk(a, chunks, source, |a| {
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

fn halves(reg: Reg) -> [Reg; 2] {
    let Bm(n) = reg else { unreachable!() };
    [Am(2 * n), Am(2 * n + 1)]
}

fn load(a: &mut Assembler, d: Reg, p: Reg) {
    load_at(a, d, p, 0);
    a.emit(padda(p, 64));
}

fn load_at(a: &mut Assembler, d: Reg, p: Reg, offset: i32) {
    let [low, high] = halves(d);
    a.emit(vlda_acc(low, p, offset));
    a.emit(vlda_acc(high, p, offset + 32));
}

fn store(a: &mut Assembler, s: Reg, p: Reg) {
    store_at(a, s, p, 0);
    a.emit(padds(p, 64));
}

fn store_at(a: &mut Assembler, s: Reg, p: Reg, offset: i32) {
    let [low, high] = halves(s);
    a.emit(vst_acc(low, p, offset));
    a.emit(vst_acc(high, p, offset + 32));
}

/// `d` = command word `index`.
fn param(a: &mut Assembler, d: Reg, index: i32) {
    a.emit(lda(d, COMMAND_POINTER, 4 * index));
}

/// `y = f(a, b)`, 16 lanes at a time.
fn map(a: &mut Assembler) {
    let count = R(7);
    let (routine, first, second, y) = (P(0), P(1), P(2), P(5));
    a.emit(lda(routine, COMMAND_POINTER, 4));
    a.emit(lda(first, COMMAND_POINTER, 8));
    a.emit(lda(second, COMMAND_POINTER, 16));
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    param(a, count, 3);
    repeat(a, count, |a| {
        load(a, A, first);
        load(a, B, second);
        a.emit(call(routine));
        store(a, D, y);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// See [`command::LOAD`].
fn load_values(a: &mut Assembler) {
    let chunks = R(6);
    param(a, chunks, 1);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    copy_input(a, chunks, memory::Y);
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// `x / sqrt(mean(x^2) + eps) * w`, for one row, into `memory::Y`.
fn rms_norm(a: &mut Assembler) {
    let (weight_chunks, vectors, x) = (R(8), R(9), R(6));
    param(a, x, 1);
    param(a, weight_chunks, 2);
    param(a, vectors, 3);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    normalize(a, [x, weight_chunks, vectors], 16, memory::Y);
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// `x` at the address in `x`, divided by its root mean square and scaled by
/// `w` from the input, to `output`. The scale and `eps / 2` are the command
/// words from byte `scale`.
fn normalize(a: &mut Assembler, [at, weight_chunks, vectors]: [Reg; 3], scale: i32, output: u32) {
    let (scalar, odd, count) = (R(10), R(11), R(12));
    let (first, input, y) = (P(1), P(2), P(5));
    let (x, sum, t, u) = (Bm(0), Bm(1), Bm(2), Bm(3));
    let (left, right) = (Left([X(0), X(1), X(2)]), Right([X(3), X(4)]));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
    a.emit(mov(first, at));
    repeat(a, vectors, |a| {
        load(a, x, first);
        math::square(a, ENV, sum, Some(sum), x);
    });
    math::sum_lanes(a, ENV, t, sum, scalar);
    // h = (mean(x^2) + eps) / 2, then 1 / sqrt(2 h).
    let [b1, b3] = right.0;
    a.emit(lda(scalar, COMMAND_POINTER, scale));
    a.emit(lshl(odd, scalar, SHIFT_HALF));
    a.emit(vbcst16(b1, scalar));
    a.emit(vbcst16(b3, odd));
    a.emit(vmov(high(b1), low(b3)));
    a.emit(lda(scalar, COMMAND_POINTER, scale + 4));
    a.emit(vbcst16(b3, scalar));
    a.emit(vmov(high(b3), low(b1)));
    a.emit(lda(scalar, COMMAND_POINTER, scale + 8));
    a.emit(vbcst32(X(10), scalar));
    a.emit(vmov_x(u, X(10)));
    math::split_left(a, ENV, t, left);
    math::product(a, ENV, sum, Some(u), left, right);
    math::reciprocal_sqrt(a, ENV, t, sum, [scalar, odd]);
    math::split_right(a, ENV, t, right);
    // x / sqrt(..) * w, the weights coming 32 vectors a chunk.
    let (pair, single) = (X(8), X(9));
    a.emit(mov(first, at));
    a.emit(movxm(y, local(output)));
    each_chunk(a, weight_chunks, input, |a| {
        a.emit(mova(count, (CHUNK_BYTES / 32) as i32));
        repeat(a, count, |a| {
            load(a, x, first);
            math::split_left(a, ENV, x, left);
            math::product(a, ENV, u, None, left, right);
            a.emit(vlda(low(pair), input, 0));
            a.emit(padda(input, 32));
            a.emit(vmov(high(pair), low(pair)));
            a.emit(vmov(low(single), low(pair)));
            a.emit(vmov(high(single), low(ZEROS)));
            math::scale(a, ENV, sum, u, pair, single);
            store(a, sum, y);
        });
    });
}

/// See [`command::MATRIX_VECTOR`].
fn matrix_vector(a: &mut Assembler) {
    // `x`, normalized in place or not.
    let (x, weight_chunks, vectors) = (R(6), R(8), R(9));
    param(a, weight_chunks, 4);
    param(a, vectors, 2);
    let ready = a.label();
    a.emit(jz(weight_chunks, ready));
    a.emit(movxm(x, local(memory::IN[0])));
    normalize(a, [x, weight_chunks, vectors], 20, memory::IN[0]);
    a.bind(ready);

    split(a);

    // Units of blocks of rows, the weights coming in chunks of `CHUNK`
    // columns.
    let (x, w, y, r) = (P(1), P(3), P(5), P(0));
    let (units, blocks, routine, flag) = (R(7), R(20), R(22), R(6));
    let scales = [R(28), R(29)];
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    a.emit(lda(r, COMMAND_POINTER, 36));
    a.emit(mova(scales[0], 0));
    param(a, units, 10);
    repeat(a, units, |a| {
        param(a, blocks, 11);
        repeat(a, blocks, |a| {
            copy_acc(a, A, B);
            a.emit(movxm(x, local(memory::X)));
            let (chunks, quantized) = (R(6), R(16));
            param(a, chunks, 1);
            let (bf16, done) = (a.label(), a.label());
            param(a, quantized, 12);
            a.emit(jz(quantized, bf16));
            int8_block(a, chunks, [x, w], scales);
            a.emit(jump(done));
            a.bind(bf16);
            bf16_block(a, chunks, [x, w]);
            a.bind(done);
        });
        let call_it = a.label();
        param(a, flag, 9);
        a.emit(jz(flag, call_it));
        load(a, A, r);
        a.bind(call_it);
        param(a, routine, 8);
        a.emit(mov(P(4), routine));
        a.emit(call(P(4)));
        store(a, D, y);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Splits `x` at `IN[0]` into `bf16` parts at `X`, 8 columns at a time:
/// their high parts, then their low ones. `OFFSET` = `INT8_OFFSET` times
/// the sum of the parts.
fn split(a: &mut Assembler) {
    let (x, parts, vectors, zip) = (P(1), P(2), R(9), R(10));
    a.emit(movxm(x, local(memory::IN[0])));
    a.emit(movxm(parts, local(memory::X)));
    a.emit(mova(zip, shuffle::ZIP_128_LOW));
    param(a, vectors, 2);
    let (sum, total, scale) = (OFFSET, Bm(8), Bm(9));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
    repeat(a, vectors, |a| {
        let (full, back, rest) = (Bm(4), Bm(5), Bm(6));
        // In the low halves of `X(10)` and `X(9)`.
        let (high_part, low_part, zipped) = (W(20), W(18), X(8));
        load(a, full, x);
        a.emit(vconv_bf16(high_part, full));
        a.emit(vconv_f32(back, high_part));
        a.emit(vsub(rest, full, back, MODE_ACC));
        a.emit(vconv_bf16(low_part, rest));
        a.emit(vshuffle(zipped, X(10), X(9), zip));
        a.emit(vst(low(zipped), parts, 0));
        a.emit(vst(high(zipped), parts, 32));
        a.emit(padds(parts, 64));
        a.emit(vconv_f32(rest, low_part));
        a.emit(vadd(back, back, rest, MODE_ACC));
        a.emit(vadd(sum, sum, back, MODE_ACC));
    });
    let scalar = R(10);
    math::sum_lanes(a, ENV, total, sum, scalar);
    a.emit(movxm(scalar, INT8_OFFSET.to_bits()));
    a.emit(vbcst32(X(10), scalar));
    a.emit(vmov_x(scale, X(10)));
    math::multiply(a, ENV, OFFSET, total, scale);
}

/// Columns `2j` and `2j + 1` of the high and the low part of `x`, into the
/// low and the high half of `b`: register set `s`.
fn broadcast(a: &mut Assembler, j: u8, s: u8, b: [Reg; 2], t: [Reg; 2], x: Reg) {
    let scalars = [(R(8 + 4 * s), R(9 + 4 * s)), (R(10 + 4 * s), R(11 + 4 * s))];
    let offset = 32 * (j as i32 / 4) + 4 * (j as i32 % 4);
    for i in 0..2 {
        let (pair, odd) = scalars[i];
        a.emit(lda(pair, x, offset + 16 * i as i32));
        a.emit(lshl(odd, pair, SHIFT_HALF));
        a.emit(vbcst16(b[i], pair));
        a.emit(vbcst16(t[i], odd));
        a.emit(vmov(high(b[i]), low(t[i])));
    }
}

/// `B` = a block of `bf16` rows times `x`, the weights in `chunks` chunks.
fn bf16_block(a: &mut Assembler, chunks: Reg, [x, w]: [Reg; 2]) {
    let (acc_high, acc_low) = (Bm(5), Bm(6));
    a.emit(vmul(acc_high, ZEROS, ZEROS, MODE_BF16));
    a.emit(vmul(acc_low, ZEROS, ZEROS, MODE_BF16));
    each_chunk(a, chunks, w, |a| {
        for j in 0..CHUNK as u8 / 2 {
            // Two register sets in turn, for the scheduler to overlap.
            let s = j % 2;
            let [weights, b_high, t_high, b_low, t_low] = [0, 1, 2, 3, 4].map(|i| X(5 * s + i));
            broadcast(a, j, s, [b_high, b_low], [t_high, t_low], x);
            a.emit(vlda(low(weights), w, 64 * j as i32));
            a.emit(vlda(high(weights), w, 64 * j as i32 + 32));
            a.emit(vmac(acc_high, acc_high, weights, b_high, MODE_BF16));
            a.emit(vmac(acc_low, acc_low, weights, b_low, MODE_BF16));
        }
        a.emit(padda(x, CHUNK as i32 * 4));
    });
    a.emit(vadd(B, acc_high, acc_low, MODE_ACC));
}

/// `B` = a block of `int8` rows times `x`, the weights in `chunks` chunks:
/// 8 columns at a time, a tile of 4 rows at a time. A tile takes 32 bytes,
/// its low nibbles and then its high ones, each 8 x 4 row by row. Made
/// `bf16` by high bytes, the nibbles of a weight `q` add up to
/// `q + INT8_OFFSET`, which [`OFFSET`] takes back before the scale of the
/// row. `scales`: blocks until the next chunk of scales, and the address of
/// those of this block.
fn int8_block(a: &mut Assembler, chunks: Reg, [x, w]: [Reg; 2], scales: [Reg; 2]) {
    let [left, at] = scales;
    let have = a.label();
    a.emit(jnz(left, have));
    copy_chunks(a, ONE, memory::SCALES, [P(4), P(3)], R(24));
    a.emit(movxm(at, local(memory::SCALES)));
    a.emit(mova(left, SCALED_BLOCKS as i32));
    a.bind(have);
    a.emit(add_imm(left, left, -1));

    // For each tile, products of its low and its high nibbles: lanes
    // `4 m + n` for row `n` of the tile, times the high part of `x` for
    // `m = 0` and the low part for `m = 1`.
    let lows = [Bm(3), Bm(4), Bm(5), Bm(6)];
    let highs = [Bm(10), Bm(11), Bm(12), Bm(13)];
    for acc in lows.into_iter().chain(highs) {
        a.emit(vmul(acc, ZEROS, ZEROS, MODE_BF16));
    }
    let (bytes, zip_low, zip_high, step) = (X(10), R(16), R(19), M(0));
    math::load_x(a, ENV, bytes, math::NIBBLES);
    a.emit(mova(zip_low, shuffle::ZIP_8_LOW));
    a.emit(mova(zip_high, shuffle::ZIP_8_HIGH));
    a.emit(mova(step, 32));
    // `x`, 4 x 8: the parts of 8 columns, then zeros.
    let parts = [X(8), X(9)];
    for p in parts {
        a.emit(vmov_x(p, ZEROS));
    }
    each_chunk(a, chunks, w, |a| {
        for g in 0..CHUNK as u8 / 4 {
            let p = parts[g as usize % 2];
            a.emit(vlda(low(p), x, 32 * g as i32));
            for (i, (low_acc, high_acc)) in lows.into_iter().zip(highs).enumerate() {
                // Two register sets in turn, for the scheduler to overlap.
                let s = i as u8 % 2;
                let (low_nibbles, high_nibbles) = (X(2 * s), X(2 * s + 1));
                a.emit(vldb_unpack(high_nibbles, w, step));
                a.emit(vshuffle(low_nibbles, high_nibbles, bytes, zip_low));
                a.emit(vshuffle(high_nibbles, high_nibbles, bytes, zip_high));
                a.emit(vmac(low_acc, low_acc, p, low_nibbles, MODE_MATRIX));
                a.emit(vmac(high_acc, high_acc, p, high_nibbles, MODE_MATRIX));
            }
        }
        a.emit(padda(x, CHUNK as i32 * 8));
    });
    // Rows in order: the first two quarters of each tile's lanes, added.
    let tiles = [X(0), X(1), X(2), X(3)];
    for ((&low_acc, &high_acc), &tile) in lows.iter().zip(&highs).zip(&tiles) {
        a.emit(vadd(low_acc, low_acc, high_acc, MODE_ACC));
        a.emit(vmov_x(tile, low_acc));
    }
    let (zip, low_quarters, high_quarters) = (R(16), R(19), R(24));
    a.emit(mova(zip, shuffle::ZIP_128_LOW));
    a.emit(mova(low_quarters, shuffle::ZIP_256_LOW));
    a.emit(mova(high_quarters, shuffle::ZIP_256_HIGH));
    a.emit(vshuffle(X(4), tiles[0], tiles[1], zip));
    a.emit(vshuffle(X(5), tiles[2], tiles[3], zip));
    let (high_parts, low_parts) = (Bm(3), Bm(4));
    a.emit(vshuffle(high_parts, X(4), X(5), low_quarters));
    a.emit(vshuffle(low_parts, X(4), X(5), high_quarters));
    a.emit(vadd(B, high_parts, low_parts, MODE_ACC));
    a.emit(vsub(B, B, OFFSET, MODE_ACC));
    let scale = Bm(8);
    a.emit(mov(P(4), at));
    load(a, scale, P(4));
    a.emit(mov(at, P(4)));
    math::multiply(a, ENV, B, B, scale);
}

/// See [`command::ROPE`].
fn rope(a: &mut Assembler) {
    let (chunks, half, scalar, heads, vectors) = (R(6), R(8), R(9), R(10), R(11));
    param(a, chunks, 4);
    copy_input(a, chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    param(a, half, 5);
    // Halves of a head of `x`, of the table and of `y`.
    let (x1, x2, cos, sin, y1, y2) = (P(1), P(3), P(2), P(0), P(5), P(4));
    let second = |a: &mut Assembler, d: Reg, s: Reg| {
        a.emit(mov(scalar, s));
        a.emit(add(scalar, scalar, half));
        a.emit(mov(d, scalar));
    };
    a.emit(lda(x1, COMMAND_POINTER, 12));
    a.emit(movxm(y1, local(memory::Y)));
    param(a, heads, 1);
    repeat(a, heads, |a| {
        second(a, x2, x1);
        second(a, y2, y1);
        a.emit(movxm(cos, local(memory::X)));
        second(a, sin, cos);
        param(a, vectors, 2);
        repeat(a, vectors, |a| {
            let (l1, l2) = (Left([X(0), X(1), X(2)]), Left([X(5), X(6), X(7)]));
            let (rc, rs) = (Right([X(3), X(4)]), Right([X(8), X(9)]));
            for (v, p) in [(Bm(0), x1), (Bm(1), x2), (Bm(2), cos), (Bm(3), sin)] {
                load(a, v, p);
            }
            math::split_left(a, ENV, Bm(0), l1);
            math::split_left(a, ENV, Bm(1), l2);
            math::split_right(a, ENV, Bm(2), rc);
            math::split_right(a, ENV, Bm(3), rs);
            // x1 cos - x2 sin, x2 cos + x1 sin
            math::product(a, ENV, Bm(4), None, l1, rc);
            math::product_sub(a, ENV, Bm(4), Bm(4), l2, rs);
            math::product(a, ENV, Bm(5), None, l2, rc);
            math::product(a, ENV, Bm(5), Some(Bm(5)), l1, rs);
            store(a, Bm(4), y1);
            store(a, Bm(5), y2);
        });
        // The next head starts where the second halves end.
        a.emit(mov(x1, x2));
        a.emit(mov(y1, y2));
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// See [`command::ATTENTION`]. Scores go to `memory::SCORES`, a head's
/// after another's.
fn attention(a: &mut Assembler) {
    let (chunks, stride, rows, row, score, heads) = (R(6), R(8), R(9), R(10), R(11), R(12));
    let (shift, scalar, blocks, mask, row_scores, temp, row_bytes) =
        (R(13), R(14), R(15), R(16), R(18), R(19), R(22));
    let (q, k, right, out) = (P(1), P(0), P(5), P(5));
    param(a, stride, 8);
    param(a, row_bytes, 10);

    // `q` times the scale, split for the right side of products, to X_HIGH.
    let scale = Bm(9);
    param(a, scalar, 9);
    a.emit(vbcst32(X(10), scalar));
    a.emit(vmov_x(scale, X(10)));
    a.emit(lda(q, COMMAND_POINTER, 12));
    a.emit(movxm(right, local(memory::X)));
    param(a, heads, 11);
    repeat(a, heads, |a| {
        let r @ Right([b1, b3]) = Right([X(3), X(4)]);
        load(a, Bm(0), q);
        math::multiply(a, ENV, Bm(1), Bm(0), scale);
        math::split_right(a, ENV, Bm(1), r);
        for (i, half) in [low(b1), high(b1), low(b3), high(b3)]
            .into_iter()
            .enumerate()
        {
            a.emit(vst(half, right, 32 * i as i32));
        }
        a.emit(padds(right, 128));
    });

    // Rows of `k` and `v`, each with the score of each head at hand: the
    // score in `score`, the row in `row`.
    let each_row = |a: &mut Assembler, body: &dyn Fn(&mut Assembler)| {
        a.emit(movxm(row_scores, local(memory::SCORES)));
        param(a, chunks, 4);
        each_chunk(a, chunks, P(2), |a| {
            a.emit(mov(row, P(2)));
            param(a, rows, 5);
            repeat(a, rows, |a| {
                a.emit(mov(score, row_scores));
                body(a);
                a.emit(add(row, row, row_bytes));
                a.emit(add_imm(row_scores, row_scores, 4));
            });
        });
    };
    // Four vectors of 16 lanes of a row at a time, by `vector`.
    let each_block = |a: &mut Assembler, vector: &dyn Fn(&mut Assembler, usize, Left)| {
        param(a, blocks, 2);
        repeat(a, blocks, |a| {
            for j in 0..4 {
                let n = 5 * (j as u8 % 2);
                vector(a, j, Left([X(n), X(n + 1), X(n + 2)]));
            }
        });
    };

    // Scores: `q k`, one row of `k` at a time.
    each_row(a, &|a| {
        a.emit(movxm(right, local(memory::X)));
        param(a, heads, 1);
        repeat(a, heads, |a| {
            let (acc, sum) = (Bm(0), Bm(5));
            a.emit(mov(k, row));
            a.emit(vmul(acc, ZEROS, ZEROS, MODE_BF16));
            each_block(a, &|a, j, l| {
                let v = Bm(1 + j as u8 % 2);
                let Left([l1, ..]) = l;
                let X(n) = l1 else { unreachable!() };
                let r @ Right([b1, b3]) = Right([X(n + 3), X(n + 4)]);
                load(a, v, k);
                math::split_left(a, ENV, v, l);
                for (i, half) in [low(b1), high(b1), low(b3), high(b3)]
                    .into_iter()
                    .enumerate()
                {
                    a.emit(vlda(half, right, 32 * i as i32));
                }
                a.emit(padda(right, 128));
                math::product(a, ENV, acc, Some(acc), l, r);
            });
            math::sum_lanes(a, ENV, sum, acc, shift);
            a.emit(vmov_x(X(8), sum));
            math::first_lane(a, ENV, scalar, low(X(8)));
            a.emit(mov(P(3), score));
            a.emit(st(scalar, P(3), 0));
            a.emit(add(score, score, stride));
        });
    });

    // Softmax, a head at a time, from a maximum in `bf16`: close enough to
    // keep `exp` in range.
    let (base, count, max, sum, total, inverse) = (score, rows, Bm(1), Bm(2), Bm(4), Bm(5));
    a.emit(movxm(base, local(memory::SCORES)));
    param(a, heads, 1);
    repeat(a, heads, |a| {
        let full = a.label();
        param(a, count, 7);
        a.emit(add(temp, base, stride));
        a.emit(mov(P(3), temp));
        a.emit(jz(count, full));
        a.emit(movxm(temp, PAST_THE_END.to_bits()));
        repeat(a, count, |a| {
            a.emit(padds(P(3), -4));
            a.emit(st(temp, P(3), 0));
        });
        a.bind(full);
        let (most, vector) = (X(10), X(9));
        a.emit(movxm(temp, PAST_THE_END.to_bits() >> 16));
        a.emit(vbcst16(most, temp));
        a.emit(mov(P(0), base));
        param(a, count, 6);
        repeat(a, count, |a| {
            load(a, Bm(0), P(0));
            a.emit(vconv_bf16(low(vector), Bm(0)));
            a.emit(vmov(high(vector), low(vector)));
            a.emit(vmax_bf16(most, mask, most, vector));
        });
        math::max_lanes(a, ENV, most, most, [shift, mask]);
        math::first_lane(a, ENV, scalar, low(most));
        a.emit(mova(temp, 16));
        a.emit(lshl(scalar, scalar, temp));
        a.emit(vbcst32(most, scalar));
        a.emit(vmov_x(max, most));
        // exp(score - max), and their sum.
        a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
        a.emit(mov(P(0), base));
        a.emit(mov(P(3), base));
        param(a, count, 6);
        repeat(a, count, |a| {
            load(a, Bm(0), P(0));
            a.emit(vsub(Bm(0), Bm(0), max, MODE_ACC));
            math::exp(a, ENV, Bm(3), Bm(0), false);
            a.emit(vadd(sum, sum, Bm(3), MODE_ACC));
            store(a, Bm(3), P(3));
        });
        math::sum_lanes(a, ENV, total, sum, shift);
        math::reciprocal(a, ENV, inverse, total);
        a.emit(mov(P(0), base));
        a.emit(mov(P(3), base));
        param(a, count, 6);
        repeat(a, count, |a| {
            load(a, Bm(0), P(0));
            math::multiply(a, ENV, Bm(3), Bm(0), inverse);
            store(a, Bm(3), P(3));
        });
        a.emit(add(base, base, stride));
    });

    // The output: the rows of `v` by their weights, in `Y`.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(out, local(memory::Y)));
    param(a, heads, 11);
    repeat(a, heads, |a| {
        a.emit(vst(low(ZEROS), out, 0));
        a.emit(vst(high(ZEROS), out, 32));
        a.emit(padds(out, 64));
    });
    each_row(a, &|a| {
        a.emit(movxm(out, local(memory::Y)));
        param(a, heads, 1);
        repeat(a, heads, |a| {
            let (v, weight, w) = (P(0), Bm(1), Right([X(3), X(4)]));
            a.emit(mov(P(3), score));
            a.emit(lda(scalar, P(3), 0));
            a.emit(vbcst32(X(10), scalar));
            a.emit(vmov_x(weight, X(10)));
            math::split_right(a, ENV, weight, w);
            a.emit(mov(v, row));
            each_block(a, &|a, j, l| {
                let (x, o, offset) = (Bm(2 + j as u8 % 2), Bm(4 + j as u8), 64 * j as i32);
                load(a, x, v);
                math::split_left(a, ENV, x, l);
                load_at(a, o, out, offset);
                math::product(a, ENV, o, Some(o), l, w);
                store_at(a, o, out, offset);
                if j == 3 {
                    a.emit(padds(out, 256));
                }
            });
            a.emit(add(score, score, stride));
        });
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

#[cfg(test)]
mod tests {
    /// Assembling checks registers, and that the code fits.
    #[test]
    fn assembles() {
        super::program();
    }
}
