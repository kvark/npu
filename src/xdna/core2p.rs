//! The program of AIE2P cores: the commands, buffers, locks, routines and
//! timing of [`core`](super::core), for cores that encode instructions
//! apart (see [`crate::aie2::aie2p`]).
//!
//! Values go 32 lanes at a time, see [`math2p`](super::math2p): where AIE2
//! routines take two values of 16 lanes, `A` and `A2`, these take the two
//! halves of one value. Matrix products take the weights of two columns by
//! 16 rows at a time, each value `W[r][c + j]` in lane `2 r + j`, and two
//! tokens at a time, token `k` in lanes `2 r + k`: lanes of `W` take `x` of
//! one token, those of `W` flipped, of the other. Their accumulators hold
//! the rows of both tokens in turn, and the products of 16 rows by 2 tokens
//! take as much memory as on AIE2.

use super::{
    core::{
        CHUNK_BYTES, Core, GemmShape, PACKETS, PAST_THE_END, RING, ROUTINES, Routine,
        SCALED_BLOCKS, attention, command, local, lock, memory, timing,
    },
    math2p::{self, Env, POINTER, high, low, quarter, value},
};
use crate::{
    SessionDesc,
    aie2::{
        Arch, Assembler, Label, MAX_CODE,
        aie2p::isa::{Reg::*, *},
        isa::shuffle,
    },
};

/// Shuffle modes of AIE2P past those of AIE2.
mod modes {
    /// 16-bit lanes of `a` in pairs, swapped.
    pub const FLIP_16: i32 = 38;
    /// 16-bit lanes of `a` and `b` in turn, from the first 16 of each.
    pub const ZIP_16_LOW: i32 = 18;
    /// 16-bit lanes of `a` and `b` in turn, from the last 16 of each.
    pub const ZIP_16_HIGH: i32 = 19;
    /// Even bytes of `a`, then of `b`.
    pub const EVEN_8: i32 = 0;
    /// 64-bit lanes of `a` and `b` in turn, from the first 4 of each.
    pub const ZIP_64_LOW: i32 = 14;
    /// 64-bit lanes of `a` and `b` in turn, from the last 4 of each.
    pub const ZIP_64_HIGH: i32 = 15;
}

/// What products of `int8` weights keep in [`memory::TILES`], see
/// [`slice_row`]: zeros in place of rows 4 to 7 for `MATRIX`, and the magic
/// numbers of the products of two tokens. GEMMs keep the magic numbers of
/// each token (32 bytes each) in [`memory::X`].
mod slices {
    use super::memory::{TILES, X};
    pub const ZEROS: u32 = TILES;
    pub const MAGIC: u32 = TILES + 256;
    const _: () = assert!(MAGIC + 256 <= super::memory::W[0]);
    pub const MAGICS: u32 = X;
    const _: () = assert!(MAGICS + 32 * 128 <= TILES);
}

/// Routines of products of `int8` weights, shared by `MATRIX` and `GEMM`.
#[derive(Clone, Copy)]
struct Int8 {
    /// See [`slice_row`].
    slice: Label,
    /// See [`pack_four`].
    pack: Label,
    /// See [`int8_chunk`].
    chunk: Label,
}

/// Routines of products of 4-bit rows, for programs that take them, see
/// [`Q4_KERNEL`](super::core::Q4_KERNEL).
#[derive(Clone, Copy)]
struct Q4 {
    /// See [`q4_vectors`].
    vectors: Label,
    /// See [`q4_entries`].
    entries: Label,
    /// See [`q4_chunk`].
    chunk: Label,
}

struct Coder {
    assembler: Assembler,
    marks: Option<Marks>,
    routines: [Label; ROUTINES],
    normalize: Label,
    /// `D = exp(-A)`, see [`math2p::exp`].
    exp: Label,
    /// `D = 1 / D`, see [`math2p::reciprocal`].
    reciprocal: Label,
    int8: Int8,
    partner: bool,
    q4: Option<Q4>,
}

impl std::ops::Deref for Coder {
    type Target = Assembler;
    fn deref(&self) -> &Assembler {
        &self.assembler
    }
}

impl std::ops::DerefMut for Coder {
    fn deref_mut(&mut self) -> &mut Assembler {
        &mut self.assembler
    }
}

#[derive(Clone, Copy)]
struct Marks {
    open: Label,
    acquire: Label,
}

// Registers kept by all kernels. Kernels and routines take the rest.
const MINUS_ONE: Reg = R(0);
const ONE: Reg = R(1);
const MODE: Reg = R(2);
const SHIFT_HALF: Reg = R(3);
const ZERO: Reg = R(4);
const EVEN: Reg = R(21);
const NEXT: Reg = R(27);
const ONES: Reg = X(10);
const ZEROS: Reg = X(11);
const CONSTANTS: Reg = P(6);
/// Points [`COMMAND_OFFSET`] bytes into the core's command, for scalar
/// loads to reach all its words.
const COMMAND_POINTER: Reg = P(7);
const COMMAND_OFFSET: i32 = 32;
/// Take the constant pointer to the timing words and back, see [`marks`].
const TO_TIMES: Reg = M(6);
const FROM_TIMES: Reg = M(7);
/// Takes pointers to `bf16` parts of `x` from one group of 8 columns to
/// the next.
const GROUP: Reg = M(2);
const ENV: Env = Env {
    mode: MODE,
    even: EVEN,
    constants: CONSTANTS,
    minus_one: MINUS_ONE,
};
// Arguments and results of routines, `D = f(A, B)`, 32 lanes: the lanes of
// AIE2's `A`, `B` and `D`, then those of `A2`, `B2` and `D2`. They take
// `T`, `U`, `X(0)` to `X(9)`, `R(16)` and `R(26)`.
const A: Reg = Dm(0);
const B: Reg = Dm(1);
const D: Reg = Dm(2);
const T: Reg = Dm(3);
const U: Reg = Dm(4);

/// The program, for the settings of a session and the kernels it takes, see
/// [`core::program`](super::core::program).
pub fn program(desc: &SessionDesc, kernels: u32) -> Core {
    let (code, routines) = build(desc, false, kernels);
    let (partner, theirs) = build(desc, true, kernels);
    assert_eq!(theirs, routines, "Routines apart");
    for code in [&code, &partner] {
        let size = code.len();
        assert!(size <= MAX_CODE, "Code is too big: {size} bytes");
    }
    Core {
        code,
        partner,
        routines,
    }
}

/// Opens `phase`, see [`timing`]. Takes `R(28)`.
fn open(a: &mut Coder, phase: usize) {
    let Some(marks) = a.marks else {
        return;
    };
    a.emit(movxm(R(28), local(memory::TIMES) + 4 * phase as u32));
    a.emit(call_label(marks.open));
}

fn acquire_input(a: &mut Coder) {
    match a.marks {
        Some(marks) => a.emit(call_label(marks.acquire)),
        None => a.emit(acquire(lock(lock::W_FULL), MINUS_ONE)),
    }
}

/// Bytes into the timing words that marks take the constant pointer to:
/// the last of them and the kept registers in reach.
const TIMES_BASE: i32 = 4 * 24;
/// What takes the constant pointer there.
const TIMES_SHIFT: i32 = (memory::TIMES as i32 + TIMES_BASE) - (memory::CONSTANTS + POINTER) as i32;

/// Bundles from an acquire to a read of the cycles that counts its wait:
/// the core waits at a later stage of the acquire than that of the read,
/// which next to it misses most of the wait, as measured on Strix.
const ACQUIRED: usize = 8;

/// The routines of [`Marks`], as on AIE2.
fn marks(a: &mut Assembler, marks: Marks) {
    let (taken, now, elapsed, open) = (R(28), R(30), R(29), P(5));
    let kept = [taken, now, R(31), elapsed, open];
    let times = CONSTANTS;
    let word = |index: usize| 4 * index as i32 - TIMES_BASE;
    let keep = |a: &mut Assembler| {
        a.emit(padda_by(times, TO_TIMES));
        for (i, &reg) in kept.iter().enumerate() {
            a.emit(st(reg, times, word(timing::KEPT + i)));
        }
    };
    let restore = |a: &mut Assembler| {
        for (i, &reg) in kept.iter().enumerate() {
            a.emit(lda(reg, times, word(timing::KEPT + i)));
        }
        a.emit(padda_by(times, FROM_TIMES));
    };
    let charge = |a: &mut Assembler| {
        a.emit(mov_cycles(now));
        a.emit(lda(elapsed, times, word(timing::LAST)));
        a.emit(st(now, times, word(timing::LAST)));
        a.emit(sub(elapsed, now, elapsed));
        a.emit(lda(open, times, word(timing::OPEN)));
        a.emit(lda(taken, open, 0));
        a.emit(add(taken, taken, elapsed));
        a.emit(st(taken, open, 0));
    };
    // Moves the open count to the waits of its phase, or back.
    let waits = |a: &mut Assembler, sign: i32| {
        a.emit(lda(elapsed, times, word(timing::OPEN)));
        a.emit(add_imm(
            elapsed,
            elapsed,
            sign * 4 * timing::PHASES.len() as i32,
        ));
        a.emit(st(elapsed, times, word(timing::OPEN)));
    };
    a.bind(marks.open);
    keep(a);
    charge(a);
    a.emit(lda(taken, times, word(timing::KEPT)));
    a.emit(st(taken, times, word(timing::OPEN)));
    restore(a);
    a.emit(ret());
    a.bind(marks.acquire);
    keep(a);
    charge(a);
    waits(a, 1);
    a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
    for _ in 1..ACQUIRED {
        a.emit(mov_cycles(now));
    }
    charge(a);
    waits(a, -1);
    restore(a);
    a.emit(ret());
}

pub(super) fn build(desc: &SessionDesc, partner: bool, kernels: u32) -> (Vec<u8>, [u32; ROUTINES]) {
    let mut assembler = Assembler::new(Arch::Aie2p);
    let routines = [(); ROUTINES].map(|_| assembler.label());
    let normalize_rows = assembler.label();
    let (exp, reciprocal) = (assembler.label(), assembler.label());
    let int8 = Int8 {
        slice: assembler.label(),
        pack: assembler.label(),
        chunk: assembler.label(),
    };
    let q4 = (kernels >> super::core::Q4_KERNEL & 1 != 0).then(|| Q4 {
        vectors: assembler.label(),
        entries: assembler.label(),
        chunk: assembler.label(),
    });
    let counted = (desc.timing && !partner).then(|| Marks {
        open: assembler.label(),
        acquire: assembler.label(),
    });
    let mut a = Coder {
        assembler,
        marks: counted,
        routines,
        normalize: normalize_rows,
        exp,
        reciprocal,
        int8,
        partner,
        q4,
    };
    // Routines first, as on AIE2.
    let start = a.label();
    a.emit(jump(start));
    let label = |r: Routine| routines[r as usize];
    a.bind(label(Routine::Identity));
    a.emit(vmov_dm(D, B));
    a.emit(ret());
    a.bind(label(Routine::Add));
    a.emit(vadd(D, A, B, MODE));
    a.emit(ret());
    // Silu of `B` is that of `A` by 1.
    a.bind(label(Routine::Silu));
    a.emit(vmov_dm(A, B));
    math2p::load_acc(&mut a, ENV, B, math2p::ONE);
    a.bind(label(Routine::SiluMul));
    silu(&mut a);
    a.bind(label(Routine::Mul));
    math2p::multiply(&mut a, ENV, D, A, B);
    a.emit(ret());
    // Gelu of `B` is that of `A` by 1.
    a.bind(label(Routine::Gelu));
    a.emit(vmov_dm(A, B));
    math2p::load_acc(&mut a, ENV, B, math2p::ONE);
    a.bind(label(Routine::GeluMul));
    gelu_mul(&mut a);
    a.emit(ret());
    // Floats that are not negative are the signed integers that are not,
    // in order: `max(x, 0)` of their bits is that of `x`.
    let positive = a.label();
    a.bind(label(Routine::AddRelu));
    a.emit(vadd(D, A, B, MODE));
    a.emit(jump(positive));
    a.bind(label(Routine::Relu));
    a.emit(vmov_dm(D, B));
    a.bind(positive);
    for q in 0..2 {
        a.emit(vmov_x(X(0), quarter(D, q)));
        a.emit(vmax(X(0), X(0), ZEROS, true));
        a.emit(vmov_x(quarter(D, q), X(0)));
    }
    a.emit(ret());
    a.bind(start);
    a.emit(mova(R(6), ROUND_TO_EVEN));
    a.emit(mov_rounding(R(6)));
    a.emit(mov_sign(false, false));
    a.emit(mov_sign(true, true));
    a.emit(mova(MINUS_ONE, -1));
    a.emit(mova(ONE, 1));
    a.emit(mova(MODE, MODE_BF16));
    a.emit(mova(SHIFT_HALF, -16));
    a.emit(mova(ZERO, 0));
    a.emit(mova(EVEN, shuffle::EVEN_16));
    a.emit(vbcst16(ZEROS, ZERO));
    a.emit(movxm(R(6), 0x3F80));
    a.emit(vbcst16(ONES, R(6)));
    a.emit(movxm(P(0), local(memory::OWN)));
    a.emit(lda(R(6), P(0), 0));
    a.emit(add_imm(R(6), R(6), COMMAND_OFFSET));
    a.emit(mov(COMMAND_POINTER, R(6)));
    a.emit(movxm(NEXT, local(memory::W[0])));
    a.emit(movxm(CONSTANTS, local(memory::CONSTANTS) + POINTER));
    a.emit(movxm(TO_TIMES, TIMES_SHIFT as u32));
    a.emit(movxm(FROM_TIMES, -TIMES_SHIFT as u32));
    a.emit(mova(GROUP, 32));
    if a.marks.is_some() {
        let times = P(1);
        let word = |index: usize| 4 * index as i32 - TIMES_BASE;
        a.emit(movxm(times, local(memory::TIMES) + TIMES_BASE as u32));
        for i in 0..timing::LAST.div_ceil(8) {
            a.emit(vst(low(ZEROS), times, 32 * i as i32 - TIMES_BASE));
        }
        a.emit(movxm(R(28), local(memory::TIMES) + 4 * timing::IDLE as u32));
        a.emit(st(R(28), times, word(timing::OPEN)));
        a.emit(mov_cycles(R(28)));
        a.emit(st(R(28), times, word(timing::LAST)));
    }
    let top = a.label();
    a.bind(top);
    let (kernel, test, low_half) = (R(19), R(20), R(6));
    for _ in 0..PACKETS {
        a.emit(acquire(lock(lock::IN_FULL), MINUS_ONE));
    }
    open(&mut a, timing::OTHER);
    param(&mut a, kernel, 0);
    a.emit(lshl(kernel, kernel, SHIFT_HALF));
    let chunks_to_drop = |a: &mut Coder| {
        param(a, low_half, 0);
        a.emit(mova(test, 16));
        a.emit(lshl(low_half, low_half, test));
        a.emit(lshl(low_half, low_half, SHIFT_HALF));
    };
    // Cores take attention to their partners, which take GEMMs with no
    // chunks to drop. Both drop the chunks of the rest, as on AIE2.
    type Kernel = fn(&mut Coder);
    let all: &[(u32, Kernel)] = match partner {
        false => &[
            (command::MATRIX, matrix),
            (command::GEMM, gemm),
            (command::MAP, map),
            (command::RMS_NORM, rms_norm),
            (command::ROPE, rope),
            (command::LOAD, load_values),
            (command::TIMES, times),
        ],
        true => &[(command::ATTENTION, attention), (command::GEMM, gemm)],
    };
    let taken = |&(id, _): &(u32, Kernel)| kernels >> id & 1 != 0;
    let kernels: Vec<_> = all.iter().copied().filter(taken).collect();
    let (labels, finish, drops) = (
        kernels.iter().map(|_| a.label()).collect::<Vec<_>>(),
        a.label(),
        a.label(),
    );
    for (&(id, _), &label) in kernels.iter().zip(&labels) {
        if partner && id == command::GEMM {
            chunks_to_drop(&mut a);
            a.emit(jnz(low_half, drops));
        }
        a.emit(add_imm(test, kernel, -(id as i32)));
        a.emit(jz(test, label));
    }
    chunks_to_drop(&mut a);
    a.emit(jz(low_half, finish));
    a.bind(drops);
    drop_chunks(&mut a, low_half);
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
    open(&mut a, timing::IDLE);
    a.emit(jump(top));
    a.bind(normalize_rows);
    normalize(&mut a);
    a.emit(ret());
    a.bind(exp);
    math2p::exp(&mut a, ENV, D, A, true, [T, U]);
    a.emit(ret());
    a.bind(reciprocal);
    math2p::reciprocal(&mut a, ENV, D, D, [T, U]);
    a.emit(ret());
    a.bind(int8.slice);
    slice_row(&mut a);
    a.emit(ret());
    a.bind(int8.pack);
    pack_four(&mut a);
    a.emit(ret());
    a.bind(int8.chunk);
    int8_chunk(&mut a);
    a.emit(ret());
    if let Some(q4) = q4 {
        a.bind(q4.vectors);
        q4_vectors(&mut a);
        a.emit(ret());
        a.bind(q4.entries);
        q4_entries(&mut a);
        a.emit(ret());
        a.bind(q4.chunk);
        q4_chunk(&mut a);
        a.emit(ret());
    }

    if let Some(routines) = a.marks {
        marks(&mut a, routines);
    }
    let code = a.assembler.finish();
    let routines = routines.map(|label| code.address(label));
    (code.bytes, routines)
}

/// Where a routine that calls others keeps [`Lr`]: in the scratch of the
/// constants, which no routine that it calls takes.
const KEPT_LINK: i32 = 28;

/// `A = silu(A)`, with `silu(x) = x / (1 + exp(-x))`, by calls to other
/// routines: [`Lr`] waits in memory meanwhile. `B` stays.
fn silu(a: &mut Coder) {
    a.emit(st(Lr, CONSTANTS, KEPT_LINK));
    let (exp, reciprocal, mul) = (a.exp, a.reciprocal, a.routines[Routine::Mul as usize]);
    a.emit(call_label(exp));
    math2p::load_acc(a, ENV, U, math2p::ONE);
    a.emit(vadd(D, D, U, MODE));
    a.emit(call_label(reciprocal));
    // `A` by `D`, with `B` kept in `U`, which the product leaves.
    a.emit(vmov_dm(U, B));
    a.emit(vmov_dm(B, D));
    a.emit(call_label(mul));
    a.emit(vmov_dm(A, D));
    a.emit(vmov_dm(B, U));
    a.emit(lda(Lr, CONSTANTS, KEPT_LINK));
}

/// `D = gelu(A) B`, with `gelu(x) = x sigmoid(c1 x + c3 x^3)`, the `tanh`
/// form, by calls to other routines: [`Lr`] waits in memory meanwhile.
fn gelu_mul(a: &mut Coder) {
    // 2 sqrt(2 / pi), and that by 0.044715.
    const C1: f32 = 1.595_769;
    const C3: f32 = 0.071_354_82;
    a.emit(st(Lr, CONSTANTS, KEPT_LINK));
    // `B = A B`, then `A = c1 x + c3 x^3`.
    math2p::multiply(a, ENV, B, A, B);
    let (x, power, c) = (X(2), X(3), X(4));
    a.emit(vconv_bf16_x(x, value(A)));
    a.emit(vmul(T, x, x, MODE));
    a.emit(vconv_bf16_x(power, value(T)));
    a.emit(vmul(T, power, x, MODE));
    a.emit(vconv_bf16_x(power, value(T)));
    math2p::broadcast(a, c, C3);
    a.emit(vmul(U, power, c, MODE));
    math2p::broadcast(a, c, C1);
    a.emit(vmac(A, U, x, c, MODE));
    // `D = 1 / (1 + exp(-A))`, then by `B`.
    let (exp, reciprocal) = (a.exp, a.reciprocal);
    a.emit(call_label(exp));
    math2p::load_acc(a, ENV, U, math2p::ONE);
    a.emit(vadd(D, D, U, MODE));
    a.emit(call_label(reciprocal));
    math2p::multiply(a, ENV, D, B, D);
    a.emit(lda(Lr, CONSTANTS, KEPT_LINK));
}

fn drop_chunks(a: &mut Coder, chunks: Reg) {
    let (count, scalar, top) = (R(23), R(25), a.label());
    a.emit(mov(count, chunks));
    a.bind(top);
    a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
    a.emit(release(lock(lock::W_FREE), ONE));
    next_buffer(a, scalar);
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

fn each_own_chunk(a: &mut Coder, chunks: Reg, p: Reg, body: impl FnOnce(&mut Coder)) {
    let (all, first, count) = (R(24), R(24), R(23));
    a.emit(lshl(all, chunks, ONE));
    each_chunk(a, all, p, |a| {
        let other = a.label();
        a.emit(lt(first, chunks, count));
        let skip = match a.partner {
            false => jz(first, other),
            true => jnz(first, other),
        };
        a.emit(skip);
        body(a);
        a.bind(other);
    });
}

fn each_chunk(a: &mut Coder, chunks: Reg, p: Reg, body: impl FnOnce(&mut Coder)) {
    let (count, scalar) = (R(23), R(25));
    a.emit(mov(count, chunks));
    let top = a.label();
    a.bind(top);
    acquire_input(a);
    a.emit(mov(p, NEXT));
    body(a);
    a.emit(release(lock(lock::W_FREE), ONE));
    next_buffer(a, scalar);
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

fn next_buffer(a: &mut Coder, scalar: Reg) {
    let shift = RING.leading_zeros() as i32 + 1;
    a.emit(mova(scalar, -(CHUNK_BYTES as i32)));
    a.emit(sub(NEXT, NEXT, scalar));
    a.emit(mova(scalar, shift));
    a.emit(lshl(NEXT, NEXT, scalar));
    a.emit(mova(scalar, -shift));
    a.emit(lshl(NEXT, NEXT, scalar));
    a.emit(movxm(scalar, local(memory::W[0])));
    a.emit(or(NEXT, NEXT, scalar));
}

fn each_pair(a: &mut Coder, chunks: Reg, [p, q]: [Reg; 2], body: impl FnOnce(&mut Coder)) {
    let (count, taken, scalar) = (R(23), R(24), R(25));
    a.emit(mov(count, chunks));
    let (top, alone) = (a.label(), a.label());
    a.bind(top);
    acquire_input(a);
    a.emit(mov(p, NEXT));
    a.emit(mov(q, NEXT));
    next_buffer(a, scalar);
    a.emit(mova(taken, 1));
    a.emit(add_imm(count, count, -1));
    a.emit(jz(count, alone));
    acquire_input(a);
    a.emit(mov(q, NEXT));
    next_buffer(a, scalar);
    a.emit(mova(taken, 2));
    a.emit(add_imm(count, count, -1));
    a.bind(alone);
    body(a);
    a.emit(release(lock(lock::W_FREE), taken));
    a.emit(jnz(count, top));
}

fn repeat(a: &mut Coder, count: Reg, body: impl FnOnce(&mut Coder)) {
    let top = a.label();
    a.bind(top);
    body(a);
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

fn copy_input(a: &mut Coder, chunks: Reg, address: u32) {
    a.emit(movxm(P(3), local(address)));
    copy_chunks(a, chunks, [P(0), P(3)], R(7));
}

fn copy_chunks(a: &mut Coder, chunks: Reg, pointers: [Reg; 2], count: Reg) {
    each_chunk(a, chunks, pointers[0], |a| copy_chunk(a, pointers, count));
}

fn copy_chunk(a: &mut Coder, [source, target]: [Reg; 2], count: Reg) {
    a.emit(mova(count, (CHUNK_BYTES / 256) as i32));
    repeat(a, count, |a| {
        for i in 0..8 {
            a.emit(vlda(W(i), source, 32 * i as i32));
            a.emit(vst(W(i), target, 32 * i as i32));
        }
        a.emit(padda(source, 256));
        a.emit(padds(target, 256));
    });
}

/// `d` = 32 lanes at `p`, which moves past them.
fn load(a: &mut Coder, d: Reg, p: Reg) {
    a.emit(vlda_x(quarter(d, 0), p, 0));
    a.emit(vlda_x(quarter(d, 1), p, 64));
    a.emit(padda(p, 128));
}

fn store(a: &mut Coder, s: Reg, p: Reg) {
    a.emit(vst_x(quarter(s, 0), p, 0));
    a.emit(vst_x(quarter(s, 1), p, 64));
    a.emit(padds(p, 128));
}

/// `d` = command word `index`.
fn param(a: &mut Coder, d: Reg, index: i32) {
    a.emit(lda(d, COMMAND_POINTER, 4 * index - COMMAND_OFFSET));
}

/// `p` = the address of command word `index`.
fn word_address(a: &mut Coder, p: Reg, index: i32) {
    a.emit(mov(p, COMMAND_POINTER));
    a.emit(mova(M(1), 4 * index - COMMAND_OFFSET));
    a.emit(padda_by(p, M(1)));
}

/// `y = f(a, b)`, 32 lanes at a time: past the last vector of 16 if they
/// are odd.
fn map(a: &mut Coder) {
    let count = R(7);
    let (routine, first, second, y) = (P(0), P(1), P(2), P(5));
    param(a, routine, 1);
    param(a, first, 2);
    param(a, second, 4);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    param(a, count, 3);
    a.emit(add_imm(count, count, 1));
    a.emit(lshl(count, count, MINUS_ONE));
    repeat(a, count, |a| {
        load(a, A, first);
        load(a, B, second);
        a.emit(call(routine));
        store(a, D, y);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

fn load_values(a: &mut Coder) {
    let chunks = R(6);
    param(a, chunks, 1);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    copy_input(a, chunks, memory::Y);
    a.emit(release(lock(lock::Y_FULL), ONE));
}

fn times(a: &mut Coder) {
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

fn rms_norm(a: &mut Coder) {
    let [x, y, vectors, settings] = NORMALIZE;
    let weight_chunks = R(9);
    param(a, x, 1);
    param(a, weight_chunks, 2);
    param(a, vectors, 3);
    copy_input(a, weight_chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    word_address(a, settings, 4);
    let normalize = a.normalize;
    a.emit(call_label(normalize));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Arguments of [`normalize`], as on AIE2.
const NORMALIZE: [Reg; 4] = [R(18), R(13), R(8), P(3)];

/// `vectors` of 16 values of `x` at the address in `at`, divided by their
/// root mean square and scaled by `w` in `bf16` at `memory::X`, to the
/// address in `out`, 16 lanes at a time. The scale and `eps / 2` are the
/// words `settings` points to. A subroutine.
fn normalize(a: &mut Coder) {
    let [at, out, vectors, settings] = NORMALIZE;
    let (scalar, odd, count) = (R(10), R(11), R(12));
    let (first, weights, y) = (P(1), P(2), P(5));
    let (x, sum, total) = (Dm(0), Dm(1), Dm(2));
    // The second half of each value stays zero.
    a.emit(vmov_x(quarter(x, 1), ZEROS));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE));
    a.emit(mov(first, at));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        a.emit(vlda_x(quarter(x, 0), first, 0));
        a.emit(padda(first, 64));
        a.emit(vconv_bf16_x(X(0), value(x)));
        a.emit(vmac(sum, sum, X(0), X(0), MODE));
    });
    math2p::sum_lanes(a, ENV, total, sum, T, scalar);
    // h = (mean(x^2) + eps) / 2, then 1 / sqrt(2 h).
    a.emit(lda(scalar, settings, 0));
    a.emit(vbcst16(X(1), scalar));
    a.emit(lda(scalar, settings, 8));
    a.emit(vbcst32(X(8), scalar));
    a.emit(vmov_x(quarter(T, 0), X(8)));
    a.emit(vmov_x(quarter(T, 1), X(8)));
    a.emit(vconv_bf16_x(X(0), value(total)));
    a.emit(vmac(sum, T, X(0), X(1), MODE));
    let inverse = Dm(2);
    math2p::reciprocal_sqrt(a, ENV, [inverse, sum], [x, T], [scalar, odd]);
    a.emit(vconv_bf16_x(X(3), value(inverse)));
    // x / sqrt(..) * w, 16 weights at a time.
    a.emit(vmov_x(quarter(x, 1), ZEROS));
    a.emit(mov(first, at));
    a.emit(mov(y, out));
    a.emit(movxm(weights, local(memory::X)));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        a.emit(vlda_x(quarter(x, 0), first, 0));
        a.emit(padda(first, 64));
        a.emit(vconv_bf16_x(X(0), value(x)));
        a.emit(vmul(sum, X(0), X(3), MODE));
        a.emit(vlda_post(low(X(6)), weights, 32));
        a.emit(vconv_bf16_x(X(0), value(sum)));
        a.emit(vmul(T, X(0), X(6), MODE));
        a.emit(vst_x(quarter(T, 0), y, 0));
        a.emit(padds(y, 64));
    });
}

/// `bf16` values of the rows of the tokens at `IN[0]`, a row `row` bytes,
/// for products with weights, in place. For each two columns `c` of each 8
/// the values of the first token in turn with those of the second,
/// `(x0[c], x1[c + 1])` and `(x0[c + 1], x1[c])`. One token takes zero in
/// place of a second.
fn split_bf16_parts(a: &mut Coder, row: Reg) {
    let (first, second) = (P(1), P(2));
    let (tokens, vectors, scalar, flip, zip) = (R(9), R(8), R(7), R(10), R(11));
    a.emit(movxm(scalar, local(memory::IN[0])));
    a.emit(mov(first, scalar));
    a.emit(mov(second, scalar));
    param(a, tokens, 3);
    let single = a.label();
    a.emit(add_imm(tokens, tokens, -1));
    a.emit(jz(tokens, single));
    a.emit(add(scalar, scalar, row));
    a.emit(mov(second, scalar));
    a.bind(single);
    a.emit(mova(flip, modes::FLIP_16));
    a.emit(mova(zip, modes::ZIP_16_LOW));
    param(a, vectors, 2);
    repeat(a, vectors, |a| {
        // 16 values of each token, the first's in the low halves.
        let (vals, flipped, other, pairs) = (X(0), X(2), X(3), X(4));
        a.emit(vlda_x(Bm(0), first, 0));
        a.emit(vlda_x(Bm(1), second, 0));
        a.emit(padda(second, 64));
        a.emit(vconv_bf16_x(vals, value(Dm(0))));
        let two = a.label();
        a.emit(jnz(tokens, two));
        a.emit(vmov(high(vals), low(ZEROS)));
        a.bind(two);
        a.emit(vshuffle(flipped, vals, vals, flip));
        a.emit(vmov(low(other), high(flipped)));
        a.emit(vshuffle(pairs, vals, other, zip));
        a.emit(vst_x(pairs, first, 0));
        a.emit(padds(first, 64));
    });
}

/// Native `int8` quantization of the rows of 1 or 2 tokens at `IN[0]`, a
/// row `row` bytes, packed in place into 32-byte groups of 4 rows x 8 cols
/// (`[t0, t1, 0, 0]`), with their magic numbers at [`slices::MAGIC`].
fn split_int8(a: &mut Coder, row: Reg) {
    let (blocks, base, tokens) = (R(10), R(14), R(13));
    let (end0, end1, scalar) = (R(15), R(19), R(12));
    let (x, out, magics) = (P(2), P(1), P(4));
    a.emit(movxm(base, local(memory::IN[0])));
    // 64 columns a block, of 16 a vector.
    param(a, blocks, 2);
    a.emit(mova(tokens, -2));
    a.emit(lshl(blocks, blocks, tokens));
    a.emit(movxm(magics, local(slices::MAGIC)));
    let (slice, pack) = (a.int8.slice, a.int8.pack);
    a.emit(mov(x, base));
    a.emit(mov(out, base));
    a.emit(call_label(slice));
    a.emit(mov(end0, out));
    param(a, tokens, 3);
    a.emit(add_imm(tokens, tokens, -1));
    let (single, ready) = (a.label(), a.label());
    a.emit(jz(tokens, single));
    a.emit(add(scalar, base, row));
    a.emit(mov(x, scalar));
    a.emit(mov(out, scalar));
    a.emit(call_label(slice));
    a.emit(mov(end1, out));
    a.emit(jump(ready));
    a.bind(single);
    a.emit(vst(low(ZEROS), magics, 0));
    a.bind(ready);
    a.emit(movxm(magics, local(slices::MAGIC)));
    for i in 1..4 {
        a.emit(vst_x(ZEROS, magics, 64 * i));
    }
    // Pack backwards from `blocks - 1` down to `0` so 256B/block never
    // overwrites unread 64B/block raw bytes of token 0.
    let (src0, src1, dst) = (P(2), P(3), P(1));
    a.emit(mov(src0, end0));
    a.emit(mov(src1, end1));
    a.emit(add(scalar, base, row));
    a.emit(mov(dst, scalar));
    repeat(a, blocks, |a| {
        a.emit(padda(src0, -64));
        a.emit(vlda_x(X(6), src0, 0));
        a.emit(vmov_x(X(7), ZEROS));
        let alone = a.label();
        a.emit(jz(tokens, alone));
        a.emit(padda(src1, -64));
        a.emit(vlda_x(X(7), src1, 0));
        a.bind(alone);
        a.emit(vmov_x(X(8), ZEROS));
        a.emit(vmov_x(X(9), ZEROS));
        a.emit(padds(dst, -256));
        a.emit(call_label(pack));
    });
}

/// Quantizes a row of a token in `f32` at `P(2)`, of `R(10)` times 64
/// columns, into 64 signed `i8` bytes per block at `P(1)` (which may alias
/// `P(2)`), and writes 8 copies (32 bytes) of its magic number at `P(4)`.
/// With greatest `|x|` below `2^(e - 126)`, `k = 132 - e` keeps
/// `|x * 2^k| < 64` so `round(x * 2^k)` fits in signed `i8` with no clamp,
/// and magic `1.5 * 2^(23 - k)` has exponent `e + 18`.
///
/// Advances `P(2)` past `256 * blocks`, `P(1)` past `64 * blocks`, and
/// `P(4)` by 32. Takes `R(5)`, `R(7)`, `R(9)`, `R(12)`, `R(16)` to `R(18)`,
/// `R(26)`, `M(5)`, `X(0)` to `X(9)`, `A`, `B`, `T`.
fn slice_row(a: &mut Coder) {
    let (blocks, count, shift, base) = (R(10), R(7), R(12), R(9));
    let (bits, mask, e) = (R(17), R(18), R(5));
    let (x, out, magics) = (P(2), P(1), P(4));
    let even = ZERO;
    const _: () = assert!(modes::EVEN_8 == 0);
    a.emit(mov(base, x));
    // The bits of the greatest `|x|`: the lesser of the word and that with
    // its sign flipped, unsigned, is that of `|x|`.
    let (greatest, sign) = (X(8), X(7));
    math2p::load_x(a, ENV, sign, math2p::SIGN);
    a.emit(vbcst16(greatest, ZERO));
    a.emit(mov(count, blocks));
    repeat(a, count, |a| {
        for i in 0..4 {
            a.emit(vlda_x(X(i), x, 64 * i as i32));
        }
        a.emit(padda(x, 256));
        for i in 0..4 {
            let flipped = X(4 + i % 2);
            a.emit(vsub32(flipped, X(i), sign));
            a.emit(vmin(X(i), X(i), flipped, false));
            a.emit(vmax(greatest, greatest, X(i), false));
        }
    });
    a.emit(mova(shift, 32));
    for _ in 0..4 {
        a.emit(vshift(X(9), greatest, greatest, shift));
        a.emit(vmax(greatest, greatest, X(9), false));
        a.emit(lshl(shift, shift, MINUS_ONE));
    }
    math2p::first_lane(a, ENV, e, greatest);
    // Its exponent, or that of 1 for none.
    a.emit(lshl(e, e, ONE));
    a.emit(mova(shift, -24));
    a.emit(lshl(e, e, shift));
    let some = a.label();
    a.emit(jnz(e, some));
    a.emit(mova(e, 127));
    a.bind(some);
    // Magic number `1.5 * 2^(23 - k)` with `k = 132 - e`, exponent `e + 18`.
    a.emit(movxm(mask, 0x40_0000));
    a.emit(mova(shift, 23));
    a.emit(add_imm(bits, e, 18));
    a.emit(lshl(bits, bits, shift));
    a.emit(or(bits, bits, mask));
    a.emit(vbcst32(X(8), bits));
    a.emit(vst(low(X(8)), magics, 0));
    a.emit(mova(M(5), 32));
    a.emit(padds_by(magics, M(5)));
    for q in 0..4 {
        a.emit(vmov_x(quarter(T, q), X(8)));
    }
    // Quantize 64 `f32` values at a time into 64 signed `i8` bytes.
    a.emit(mov(x, base));
    a.emit(mov(count, blocks));
    repeat(a, count, |a| {
        for q in 0..4 {
            a.emit(vlda_x(quarter(A, q), x, 64 * q as i32));
        }
        a.emit(padda(x, 256));
        a.emit(vadd(B, A, T, MODE));
        for q in 0..4 {
            a.emit(vmov_x(X(q), quarter(B, q)));
        }
        a.emit(vshuffle(X(4), X(0), X(1), even));
        a.emit(vshuffle(X(5), X(2), X(3), even));
        a.emit(vshuffle(X(6), X(4), X(5), even));
        a.emit(vst_x(X(6), out, 0));
        a.emit(padds(out, 64));
    });
}

/// Transposes 4 tokens' 64-byte quantized blocks in `X(6)` to `X(9)` into
/// 8 groups of 4 x 8 bytes, stored at `P(1)` (256 bytes). Takes `R(11)`,
/// `R(26)`, `X(0)` to `X(7)`.
fn pack_four(a: &mut Coder) {
    let (out, zip_low, zip_high) = (P(1), R(11), R(26));
    a.emit(mova(zip_low, modes::ZIP_64_LOW));
    a.emit(mova(zip_high, modes::ZIP_64_HIGH));
    let [s0, s1, s2, s3] = [X(6), X(7), X(8), X(9)];
    a.emit(vshuffle(X(0), s0, s2, zip_low));
    a.emit(vshuffle(X(1), s1, s3, zip_low));
    a.emit(vshuffle(X(2), s0, s2, zip_high));
    a.emit(vshuffle(X(3), s1, s3, zip_high));
    a.emit(vshuffle(X(4), X(0), X(1), zip_low));
    a.emit(vshuffle(X(5), X(0), X(1), zip_high));
    a.emit(vshuffle(X(6), X(2), X(3), zip_low));
    a.emit(vshuffle(X(7), X(2), X(3), zip_high));
    for (i, &rows) in [X(4), X(5), X(6), X(7)].iter().enumerate() {
        a.emit(vst_x(rows, out, 64 * i as i32));
    }
}

/// Products of a chunk of `int8` weights at `P(2)`, a block of 64 columns,
/// with the slices of two tokens, at `P(0)` and `P(1)`, see [`slice_row`],
/// added to `B` for rows 0 to 7 and `D` for rows 8 to 15: in each, row
/// `4 t + s` of slice `s` of token `t`, by 8 rows. The weights come 8
/// columns at a time, as two matrices of 8 columns by 8 rows, a row of 8
/// columns at a time. The products start from the words of their magic
/// numbers, in `A`, see [`magic_pair`], and less the numbers, go exactly
/// into `f32`, scaled. `P(0)` moves past the columns, `P(1)` by `M(3)`,
/// `P(2)` past the chunk. Takes `R(11)`, `X(0)` to `X(5)`, `T` and `U`.
fn int8_chunk(a: &mut Coder) {
    let (first, second, walk, step, mode) = (P(0), P(1), P(2), M(3), R(11));
    let (magic, totals, accs) = (A, [B, D], [T, U]);
    a.emit(movxm(mode, MODE_INT8 as u32));
    for g in 0..8 {
        let x = [X(0), X(1)][g % 2];
        let weights = [[X(2), X(3)], [X(4), X(5)]][g % 2];
        a.emit(vlda(low(x), first, 32 * g as i32));
        a.emit(vlda(high(x), second, 32 * g as i32));
        for (&acc, &w) in accs.iter().zip(&weights) {
            a.emit(vldb_x_post(w, walk, 64));
            let from = if g == 0 { magic } else { acc };
            a.emit(vmac_int(acc, from, x, w, mode));
        }
    }
    a.emit(padda(first, 256));
    a.emit(padda_by(second, step));
    for (&acc, &total) in accs.iter().zip(&totals) {
        a.emit(vsub(acc, acc, magic, MODE));
        a.emit(vadd(total, total, acc, MODE));
    }
}

/// See [`command::MATRIX`].
fn matrix(a: &mut Coder) {
    let chunks = R(6);
    open(a, timing::MATRIX);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    for (word, address) in [(4, Some(memory::X)), (13, Some(memory::IN[0])), (14, None)] {
        let skip = a.label();
        param(a, chunks, word);
        a.emit(jz(chunks, skip));
        match address {
            Some(address) => a.emit(movxm(P(3), local(address))),
            None => param(a, P(3), 15),
        }
        copy_chunks(a, chunks, [P(0), P(3)], R(7));
        a.bind(skip);
    }

    // Rows of tokens, normalized in place, then split.
    let [at, out, vectors, settings] = NORMALIZE;
    let (tokens, row, scalar) = (R(9), R(20), R(7));
    param(a, vectors, 2);
    a.emit(mova(scalar, 6));
    a.emit(lshl(row, vectors, scalar));
    let normalized = a.label();
    param(a, chunks, 4);
    a.emit(jz(chunks, normalized));
    param(a, tokens, 3);
    a.emit(movxm(at, local(memory::IN[0])));
    word_address(a, settings, 5);
    let normalize = a.normalize;
    repeat(a, tokens, |a| {
        a.emit(mov(out, at));
        a.emit(call_label(normalize));
        a.emit(add(at, at, row));
    });
    a.bind(normalized);
    let (int8, split_bf16, split) = (R(12), a.label(), a.label());
    param(a, int8, 12);
    a.emit(jz(int8, split_bf16));
    split_int8(a, row);
    a.emit(jump(split));
    a.bind(split_bf16);
    split_bf16_parts(a, row);
    a.bind(split);
    a.emit(movxm(P(3), local(slices::ZEROS)));
    for i in 0..4 {
        a.emit(vst_x(ZEROS, P(3), 64 * i));
    }

    // Units of blocks of rows.
    let (out, rows_a, units, blocks, stride) = (R(13), R(14), R(15), R(19), R(22));
    param(a, out, 15);
    param(a, rows_a, 9);
    param(a, units, 10);
    a.emit(mova(scalar, 6));
    a.emit(lshl(stride, units, scalar));
    a.emit(mova(R(28), 0));
    repeat(a, units, |a| {
        param(a, blocks, 11);
        repeat(a, blocks, |a| {
            let (int8, bf16, done) = (R(12), a.label(), a.label());
            param(a, int8, 12);
            a.emit(jz(int8, bf16));
            let q4 = a.q4.map(|q4| (q4, a.label()));
            if let Some((_, label)) = q4 {
                q4_flag(a, int8);
                a.emit(jnz(int8, label));
            }
            products_int8(a);
            a.emit(jump(done));
            if let Some((q4, label)) = q4 {
                a.bind(label);
                products_q4(a, q4);
                a.emit(jump(done));
            }
            a.bind(bf16);
            products(a);
            a.bind(done);
            rows(a);
        });
        a.emit(mova(scalar, 64));
        a.emit(add(out, out, scalar));
        a.emit(add(rows_a, rows_a, scalar));
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Accumulators that products take in turn, for the multiplier to overlap,
/// the first of which ends with their sum.
const ACCS: [Reg; 4] = [Dm(1), Dm(2), Dm(3), Dm(4)];

fn zero_accs(a: &mut Coder, accs: &[Reg]) {
    for &acc in accs {
        a.emit(vmul(acc, ZEROS, ZEROS, MODE));
    }
}

fn add_accs(a: &mut Coder) {
    let [s, t, u, v] = ACCS;
    a.emit(vadd(s, s, t, MODE));
    a.emit(vadd(u, u, v, MODE));
    a.emit(vadd(s, s, u, MODE));
}

/// Weights of the columns `2 p` and `2 p + 1` of a group, for each `p`:
/// pairs of registers, as they are and flipped.
type Weights<'a> = &'a dyn Fn(&mut Coder, usize) -> Vec<(Reg, Reg)>;

/// Products of a group of 8 columns by the parts of two tokens: the pairs
/// of parts where each of `pointers` points, by the weights of each two
/// columns from `weights`. `n` counts products, for the accumulators to
/// take in turn.
fn group(a: &mut Coder, pointers: &[Reg], weights: Weights) {
    let mut n = 0;
    let scalars = [R(6), R(7)];
    let broadcasts = [X(4), X(5), X(6)];
    for p in 0..4 {
        let pairs = weights(a, p);
        for &ptr in pointers {
            for which in 0..2 {
                let (s, x) = (scalars[n % 2], broadcasts[n % 3]);
                a.emit(lda(s, ptr, 8 * p as i32 + 4 * which as i32));
                a.emit(vbcst32(x, s));
                for &pair in &pairs {
                    let w = [pair.0, pair.1][which];
                    let acc = ACCS[n % 4];
                    a.emit(vmac(acc, acc, x, w, MODE));
                    n += 1;
                }
            }
        }
    }
}

/// Products of a block of rows with the pair of tokens, into `B`, the
/// rows of each in turn. Weights come 8 columns at a time, 2 columns at a
/// time in lanes `2 r + j`, 64 bytes of `bf16`.
fn products(a: &mut Coder) {
    let (chunks, w) = (R(10), P(3));
    let (first, walk) = (P(0), P(2));
    let flip = R(24);
    zero_accs(a, &ACCS);
    a.emit(mova(flip, modes::FLIP_16));
    a.emit(movxm(first, local(memory::IN[0])));
    param(a, chunks, 1);
    each_chunk(a, chunks, w, |a| {
        a.emit(mov(walk, w));
        let groups = R(8);
        a.emit(mova(groups, 4));
        repeat(a, groups, |a| {
            let weights = |a: &mut Coder, p: usize| {
                let (wr, flipped) = [(X(0), X(1)), (X(2), X(3))][p % 2];
                a.emit(vldb_x_post(wr, walk, 64));
                a.emit(vshuffle(flipped, wr, wr, flip));
                vec![(wr, flipped)]
            };
            group(a, &[first], &weights);
            a.emit(padda_by(first, GROUP));
        });
    });
    add_accs(a);
}

/// Products of a block of rows of `int8` weights with the quantized
/// tokens at `IN[0]`, see [`split_int8`], into `B` (rows 0 to 7) and `D`
/// (rows 8 to 15), see [`int8_chunk`].
fn products_int8(a: &mut Coder) {
    let (chunks, w) = (R(10), P(3));
    let (first, second, walk, constants) = (P(0), P(1), P(2), P(5));
    let step = M(3);
    let [left, at] = [R(28), R(29)];
    let have = a.label();
    a.emit(jnz(left, have));
    a.emit(movxm(P(3), local(memory::SCALES)));
    copy_chunks(a, ONE, [P(4), P(3)], R(6));
    a.emit(movxm(at, local(memory::SCALES)));
    a.emit(mova(left, SCALED_BLOCKS as i32));
    a.bind(have);
    a.emit(add_imm(left, left, -1));

    a.emit(movxm(constants, local(slices::MAGIC)));
    for q in 0..4 {
        a.emit(vlda_x(quarter(A, q), constants, 64 * q as i32));
    }
    zero_accs(a, &[B, D]);
    a.emit(movxm(first, local(memory::IN[0])));
    a.emit(movxm(second, local(slices::ZEROS)));
    a.emit(mova(step, 0));
    param(a, chunks, 1);
    let chunk = a.int8.chunk;
    each_chunk(a, chunks, w, |a| {
        a.emit(mov(walk, w));
        a.emit(call_label(chunk));
    });
}

/// Whether the weights of a `MATRIX` are 4-bit, into `r`: its flags past
/// the others than [`matrix::Q4`](super::core::matrix::Q4).
fn q4_flag(a: &mut Coder, r: Reg) {
    use super::core::matrix;
    const _: () = assert!(matrix::Q4 == 4 && matrix::INT8 < 4 && matrix::ROPE < 4);
    param(a, r, matrix::FLAGS);
    a.emit(lshl(r, r, MINUS_ONE));
    a.emit(lshl(r, r, MINUS_ONE));
}

/// Products of a block of 4-bit rows with the slices of a token, see
/// [`split_int8`], into `B` for rows 0 to 7 and `D` for rows 8 to 15, as
/// [`int8_chunk`] leaves them, each block of 32 columns by its scales.
///
/// The weights come as [`q4_chunks`](super::core::q4_chunks) says: a chunk
/// of entries for up to 16 blocks of columns, see `xdna::q4_block`, copied
/// to [`memory::SCALES`], then a chunk for each 4 of them. Each block of
/// columns takes its vectors, as [`q4_vectors`] makes them, and its
/// products, see [`q4_products`], with zeros for a second token: those of
/// the token in the low halves of `T` and `U` go by the scales, see
/// [`q4_scaled`].
fn products_q4(a: &mut Coder, q4: Q4) {
    let (first, second, walk, w, entry) = (P(0), P(1), P(2), P(3), P(5));
    let (left, count, scalar, columns) = (R(10), R(17), R(6), R(16));
    let (int8, zip32, zip64) = (R(18), R(11), R(12));
    a.emit(movxm(entry, local(slices::MAGIC)));
    for q in 0..4 {
        a.emit(vlda_x(quarter(A, q), entry, 64 * q as i32));
    }
    zero_accs(a, &[B, D]);
    a.emit(movxm(scalar, local(memory::IN[0])));
    a.emit(mov(first, scalar));
    a.emit(movxm(scalar, local(slices::ZEROS)));
    a.emit(mov(second, scalar));
    a.emit(movxm(int8, MODE_INT8 as u32));
    a.emit(mova(zip32, shuffle::ZIP_32_LOW));
    a.emit(mova(zip64, modes::ZIP_64_LOW));
    a.emit(mova(M(4), 64));
    // Blocks of columns: columns / 32.
    param(a, left, 2);
    a.emit(lshl(left, left, MINUS_ONE));
    let span = a.label();
    a.bind(span);
    a.emit(call_label(q4.entries));
    // Scalar loads reach 32 bytes back.
    a.emit(movxm(scalar, local(memory::SCALES) + 32));
    a.emit(mov(entry, scalar));
    // Up to 16 blocks of columns, 4 a chunk.
    let all = a.label();
    a.emit(mova(count, super::core::Q4_ENTRIES as i32));
    a.emit(lt(scalar, left, count));
    a.emit(jz(scalar, all));
    a.emit(mov(count, left));
    a.bind(all);
    a.emit(sub(left, left, count));
    a.emit(mova(scalar, -2));
    a.emit(lshl(count, count, scalar));
    each_chunk(a, count, w, |a| {
        a.emit(mov(walk, w));
        a.emit(mova(columns, 4));
        repeat(a, columns, |a| {
            // The zero points first, while the scales' registers are free,
            // then the scales once the weights' registers are, so the
            // products need not wait for either.
            q4_zero_points(a);
            q4_products(a, int8);
            q4_scales(a);
            for (acc, total, scales) in [(T, B, X(8)), (U, D, X(9))] {
                a.emit(vsub(acc, acc, A, MODE));
                q4_scaled(a, acc, X(0), scales, total);
            }
        });
    });
    a.emit(jnz(left, span));
}

/// A chunk of 4-bit rows, 4 blocks of 32 columns, with two tokens: from
/// their vectors at `P(4)`, see [`q4_vectors`], and the integers at `P(2)`,
/// which move past them, the slices of the first token at `P(0)`, which
/// moves past the columns, and of the second, or zeros, at `P(1)`, which
/// moves by `M(3)` a block of columns, and their magic numbers at `P(5)`.
/// Each block of columns takes its products, see [`q4_products`], those of
/// the first token in the low halves of `T` and `U`, of the second in the
/// high ones, each half by the scales, see [`q4_scale`], into `B` and `D`.
/// Takes `R(24)`, `MODE_INT8` in `R(18)`, `X(0)` to `X(9)` and `A`.
fn q4_chunk(a: &mut Coder) {
    let (second, vectors, magics, int8, columns) = (P(1), P(4), P(5), R(18), R(24));
    a.emit(mova(columns, 4));
    repeat(a, columns, |a| {
        for q in 0..4 {
            a.emit(vlda_x(quarter(A, q), magics, 64 * q as i32));
        }
        for (j, &v) in [X(6), X(7), X(8), X(9)].iter().enumerate() {
            a.emit(vlda_x(v, vectors, 64 * j as i32));
        }
        a.emit(padda(vectors, 256));
        q4_products(a, int8);
        a.emit(padda_by(second, M(3)));
        a.emit(vsub(T, T, A, MODE));
        a.emit(vsub(U, U, A, MODE));
        // Tokens 4..7 in the upper half through the accumulator free then:
        // `A`, then `T`.
        for (acc, total, scales, free) in [(T, B, X(8), A), (U, D, X(9), T)] {
            a.emit(vmov_cm(value(free), upper(acc)));
            q4_scale(a, acc, X(0), scales);
            q4_scale(a, free, X(1), scales);
            a.emit(vmov_cm(upper(acc), value(free)));
            a.emit(vadd(total, total, acc, MODE));
        }
    });
}

/// A chunk of entries of 4-bit rows from the stream into
/// [`memory::SCALES`], by calls: [`Lr`] waits in memory meanwhile. Takes
/// `P(2)`, `P(3)` and `R(7)`.
fn q4_entries(a: &mut Coder) {
    a.emit(st(Lr, CONSTANTS, KEPT_LINK));
    a.emit(movxm(P(3), local(memory::SCALES)));
    copy_chunks(a, ONE, [P(2), P(3)], R(7));
    a.emit(lda(Lr, CONSTANTS, KEPT_LINK));
}

/// From the entry 32 bytes before `P(5)`, which moves past it: the negated
/// zero points of each half of the rows as the columns of a matrix, in
/// `X(6)` and `X(7)`, and their scales, 4 times over, in `X(8)` and `X(9)`,
/// with the shuffle modes `ZIP_32_LOW` in `R(11)` and `ZIP_64_LOW` in
/// `R(12)`. Takes `X(0)`, `X(2)` to `X(5)`, `R(5)`, `R(7)`, `R(9)` and
/// `R(20)`.
fn q4_vectors(a: &mut Coder) {
    let zip64 = R(12);
    let [w0, w1, w2, w3] = [R(5), R(7), R(9), R(20)];
    q4_eights(a, X(6), [X(2), X(3)], 32, [w0, w1]);
    q4_eights(a, X(7), [X(4), X(5)], 40, [w2, w3]);
    // The first 4 scales of a half then the last 4, zipped by pairs.
    q4_eights(a, X(8), [X(2), X(3)], 0, [w0, w1]);
    q4_eights(a, X(9), [X(4), X(5)], 8, [w2, w3]);
    a.emit(vshuffle(X(8), X(8), X(9), zip64));
    q4_eights(a, X(9), [X(2), X(3)], 16, [w0, w1]);
    q4_eights(a, X(0), [X(4), X(5)], 24, [w2, w3]);
    a.emit(vshuffle(X(9), X(9), X(0), zip64));
    a.emit(padda(P(5), super::core::Q4_ENTRY as i32));
}

/// 64 bytes of the 8 bytes at `offset` into the entry 32 bytes before
/// `P(5)`, into `d`, by way of `t` and `u`, which `d` may be, with
/// `ZIP_32_LOW` in `R(11)`.
fn q4_eights(a: &mut Coder, d: Reg, [t, u]: [Reg; 2], offset: i32, [r, s]: [Reg; 2]) {
    let (entry, zip32) = (P(5), R(11));
    a.emit(lda(r, entry, offset - 32));
    a.emit(lda(s, entry, offset - 28));
    a.emit(vbcst32(t, r));
    a.emit(vbcst32(u, s));
    a.emit(vshuffle(d, t, u, zip32));
}

/// The negated zero points of the entry 32 bytes before `P(5)`, as
/// [`q4_vectors`] makes them, by way of `X(8)` and `X(9)`. Takes `R(5)`,
/// `R(7)`, `R(9)` and `R(20)`.
fn q4_zero_points(a: &mut Coder) {
    q4_eights(a, X(6), [X(6), X(8)], 32, [R(5), R(7)]);
    q4_eights(a, X(7), [X(7), X(9)], 40, [R(9), R(20)]);
}

/// The scales of the entry 32 bytes before `P(5)`, which moves past it, as
/// [`q4_vectors`] makes them, by way of `X(2)` and `X(3)`, with
/// `ZIP_64_LOW` in `R(12)`. Takes `R(5)`, `R(7)`, `R(9)` and `R(20)`.
fn q4_scales(a: &mut Coder) {
    let zip64 = R(12);
    q4_eights(a, X(8), [X(8), X(2)], 0, [R(5), R(7)]);
    q4_eights(a, X(9), [X(9), X(3)], 8, [R(9), R(20)]);
    a.emit(vshuffle(X(8), X(8), X(9), zip64));
    q4_eights(a, X(9), [X(9), X(2)], 16, [R(5), R(7)]);
    q4_eights(a, X(3), [X(3), X(2)], 24, [R(9), R(20)]);
    a.emit(vshuffle(X(9), X(9), X(3), zip64));
    a.emit(padda(P(5), super::core::Q4_ENTRY as i32));
}

/// The products of 4 groups of 8 columns of a block of 4-bit rows, at
/// `P(2)`, which moves past them, by `M(4)`, with the slices of a token at
/// `P(0)`, which moves past the columns, and of another or zeros at
/// `P(1)`, which stays, and with the negated zero points in `X(6)` and
/// `X(7)`: rows 0 to 7 into `T` and 8 to 15 into `U`, from the magic
/// numbers in `A`, see [`int8_chunk`].
fn q4_products(a: &mut Coder, int8: Reg) {
    let (first, second, walk) = (P(0), P(1), P(2));
    for g in 0..4 {
        let x = [X(0), X(1)][g % 2];
        let (y, weights) = [(Y(1), [X(2), X(3)]), (Y(2), [X(4), X(5)])][g % 2];
        a.emit(vlda(low(x), first, 32 * g as i32));
        a.emit(vlda(high(x), second, 32 * g as i32));
        a.emit(vldb_unpack(y, walk, M(4)));
        for (half, &acc) in [T, U].iter().enumerate() {
            let from = if g == 0 { A } else { acc };
            a.emit(vmac_int(acc, from, x, weights[half], int8));
            a.emit(vmac_int(acc, acc, x, X(6 + half as u8), int8));
        }
    }
    a.emit(padda(first, 128));
}

/// `total += t * scales` for the low half of `t` in native `bf16`.
fn q4_scaled(a: &mut Coder, t: Reg, h: Reg, scales: Reg, total: Reg) {
    a.emit(vconv_bf16_x(h, value(t)));
    a.emit(vmac(total, total, h, scales, MODE));
}

/// The low half of `t` by `scales`, in place, in native `bf16`.
fn q4_scale(a: &mut Coder, t: Reg, h: Reg, scales: Reg) {
    a.emit(vconv_bf16_x(h, value(t)));
    a.emit(vmul(t, h, scales, MODE));
}

/// The rows of the block for the tokens, from `B`: into the output if
/// another block of the unit follows, else through the routine.
fn rows(a: &mut Coder) {
    let (out, rows_a, blocks, stride) = (R(13), R(14), R(19), R(22));
    let (int8, flag, second, scalar) = (R(12), R(9), R(10), R(6));
    let (y, at) = (P(1), P(2));
    let (even, odd) = (R(11), R(7));
    let (bf16, plain) = (a.label(), a.label());
    param(a, int8, 12);
    a.emit(jz(int8, bf16));
    // `int8`: `quarter(B, 0)` holds `[t0 rows 0..7 | t1 rows 0..7]`,
    // `quarter(D, 0)` holds `[t0 rows 8..15 | t1 rows 8..15]`.
    a.emit(mova(even, shuffle::ZIP_256_LOW));
    a.emit(mova(odd, shuffle::ZIP_256_HIGH));
    a.emit(vmov_x(X(0), quarter(B, 0)));
    a.emit(vmov_x(X(1), quarter(D, 0)));
    a.emit(vshuffle(X(2), X(0), X(1), even));
    a.emit(vshuffle(X(3), X(0), X(1), odd));
    a.emit(vmov_x(quarter(B, 0), X(2)));
    a.emit(vmov_x(quarter(B, 1), X(3)));
    // 4-bit rows took their scales by block.
    if a.q4.is_some() {
        q4_flag(a, int8);
        a.emit(jnz(int8, plain));
    }
    let scales = R(29);
    a.emit(mov(P(4), scales));
    a.emit(vlda_x(quarter(A, 0), P(4), 0));
    a.emit(vlda_x(quarter(A, 1), P(4), 0));
    a.emit(padda(P(4), 64));
    a.emit(mov(scales, P(4)));
    let multiply = a.routines[Routine::Mul as usize];
    a.emit(call_label(multiply));
    a.emit(vmov_dm(B, D));
    a.emit(jump(plain));
    a.bind(bf16);
    // Lanes 2 r + k apart.
    a.emit(mova(even, shuffle::EVEN_32));
    a.emit(mova(odd, shuffle::ODD_32));
    a.emit(vmov_x(X(0), quarter(B, 0)));
    a.emit(vmov_x(X(1), quarter(B, 1)));
    a.emit(vshuffle(X(2), X(0), X(1), even));
    a.emit(vshuffle(X(3), X(0), X(1), odd));
    a.emit(vmov_x(quarter(B, 0), X(2)));
    a.emit(vmov_x(quarter(B, 1), X(3)));
    a.bind(plain);

    // Into the output, or through the routine. A second token goes
    // `stride` bytes past the first.
    param(a, second, 3);
    a.emit(add_imm(second, second, -1));
    let (last, stored) = (a.label(), a.label());
    a.emit(mov(y, out));
    a.emit(add_imm(flag, blocks, -1));
    a.emit(jz(flag, last));
    a.emit(vst_x(quarter(B, 0), y, 0));
    a.emit(jz(second, stored));
    a.emit(add(scalar, out, stride));
    a.emit(mov(y, scalar));
    a.emit(vst_x(quarter(B, 1), y, 0));
    a.emit(jump(stored));
    a.bind(last);
    let called = a.label();
    param(a, flag, 9);
    a.emit(jz(flag, called));
    a.emit(mov(at, rows_a));
    a.emit(vlda_x(quarter(A, 0), at, 0));
    a.emit(add(scalar, rows_a, stride));
    a.emit(mov(at, scalar));
    a.emit(vlda_x(quarter(A, 1), at, 0));
    a.bind(called);
    param(a, P(4), 8);
    a.emit(call(P(4)));
    a.emit(vst_x(quarter(D, 0), y, 0));
    a.emit(jz(second, stored));
    a.emit(add(scalar, out, stride));
    a.emit(mov(y, scalar));
    a.emit(vst_x(quarter(D, 1), y, 0));
    a.bind(stored);
}

/// See [`command::GEMM`].
fn gemm(a: &mut Coder) {
    let (chunks, steps, count) = (R(6), R(8), R(9));
    open(a, timing::OUTPUT);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    open(a, timing::GEMM);
    let residual = a.label();
    param(a, chunks, 10);
    a.emit(jz(chunks, residual));
    param(a, P(3), 11);
    each_own_chunk(a, chunks, P(0), |a| copy_chunk(a, [P(0), P(3)], R(7)));
    a.bind(residual);
    let tiles = P(2);
    a.emit(movxm(tiles, local(memory::ACCS)));
    gemm_tiles(a, count, [R(7), R(10)]);
    repeat(a, count, |a| {
        for i in 0..4 {
            a.emit(vst_x(ZEROS, tiles, 64 * i));
        }
        a.emit(padds(tiles, 256));
    });
    let total = R(13);
    param(a, steps, 1);
    a.emit(mov(total, steps));
    repeat(a, steps, |a| {
        open(a, timing::PARTS);
        let (int8, bf16, parted) = (R(12), a.label(), a.label());
        param(a, int8, 9);
        a.emit(jz(int8, bf16));
        gemm_slices(a);
        a.emit(jump(parted));
        a.bind(bf16);
        gemm_parts(a);
        a.bind(parted);
        open(a, timing::SCALES);
        let (scaled, again) = (a.label(), a.label());
        // A chunk of scales for `int8` rows, kind 1.
        param(a, chunks, 9);
        a.emit(add_imm(R(7), chunks, -1));
        a.emit(jnz(R(7), scaled));
        a.emit(sub(R(7), steps, total));
        a.emit(jnz(R(7), again));
        a.emit(movxm(P(3), local(memory::SCALES)));
        copy_chunks(a, chunks, [P(0), P(3)], R(7));
        a.emit(jump(scaled));
        a.bind(again);
        each_chunk(a, chunks, P(0), |_| {});
        a.bind(scaled);
        open(a, timing::PRODUCTS);
        let (int8, bf16, multiplied) = (R(12), a.label(), a.label());
        param(a, int8, 9);
        a.emit(jz(int8, bf16));
        let q4 = a.q4.map(|q4| (q4, a.label()));
        if let Some((_, label)) = q4 {
            a.emit(add_imm(int8, int8, -2));
            a.emit(jz(int8, label));
        }
        gemm_products_int8(a);
        a.emit(jump(multiplied));
        if let Some((q4, label)) = q4 {
            a.bind(label);
            gemm_products_q4(a, q4);
            a.emit(jump(multiplied));
        }
        a.bind(bf16);
        gemm_products(a);
        a.bind(multiplied);
    });
    open(a, timing::ROWS);
    gemm_rows(a);
    a.emit(release(lock(lock::Y_FULL), ONE));
    open(a, timing::OUTPUT);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(release(lock(lock::Y_FREE), ONE));
}

/// A step of `x` into [`memory::PARTS`]: for each two tokens, the pairs
/// of their `bf16` values of the step's columns, 128 bytes per pair.
fn gemm_parts(a: &mut Coder) {
    let (chunks, flip, zip, count) = (R(6), R(10), R(11), R(12));
    let (x, parts) = (P(0), P(1));
    a.emit(movxm(parts, local(memory::PARTS)));
    a.emit(mova(flip, modes::FLIP_16));
    param(a, chunks, 3);
    let done = a.label();
    let (flags, split) = (R(14), a.label());
    param(a, flags, 15);
    a.emit(mova(R(15), 31));
    a.emit(lshl(flags, flags, R(15)));
    a.emit(jz(flags, split));
    let zip_high = R(15);
    a.emit(mova(zip, modes::ZIP_16_LOW));
    a.emit(mova(zip_high, modes::ZIP_16_HIGH));
    // Rows of 64 bytes, 8 pairs of tokens a chunk.
    each_own_chunk(a, chunks, x, |a| {
        a.emit(mova(count, 8));
        repeat(a, count, |a| {
            a.emit(vlda_x(X(0), x, 0));
            a.emit(vlda_x(X(1), x, 64));
            a.emit(padda(x, 128));
            a.emit(vshuffle(X(2), X(1), X(1), flip));
            a.emit(vshuffle(X(3), X(0), X(2), zip));
            a.emit(vshuffle(X(4), X(0), X(2), zip_high));
            a.emit(vst_x(X(3), parts, 0));
            a.emit(vst_x(X(4), parts, 64));
            a.emit(padds(parts, 128));
        });
    });
    a.emit(jump(done));
    a.bind(split);
    a.emit(mova(zip, modes::ZIP_16_LOW));
    // Rows of 128 bytes, 4 pairs of tokens a chunk, 16 columns at a time.
    each_own_chunk(a, chunks, x, |a| {
        a.emit(mova(count, 4));
        repeat(a, count, |a| {
            for half in 0..2 {
                let (vals, flipped, other, pairs) = (X(0), X(2), X(3), X(4));
                a.emit(vlda_x(Bm(0), x, 64 * half));
                a.emit(vlda_x(Bm(1), x, 128 + 64 * half));
                a.emit(vconv_bf16_x(vals, value(Dm(0))));
                a.emit(vshuffle(flipped, vals, vals, flip));
                a.emit(vmov(low(other), high(flipped)));
                a.emit(vshuffle(pairs, vals, other, zip));
                a.emit(vst_x(pairs, parts, 64 * half));
            }
            a.emit(padda(x, 256));
            a.emit(padds(parts, 128));
        });
    });
    a.bind(done);
}

/// A step of `x` for `int8` / `Q4` weights: quantizes each token into raw
/// `i8` bytes in [`memory::TILES`] and writes 32 bytes of its magic number
/// into [`slices::MAGICS`]; every 4 tokens, transposes each 64-col block
/// into 256 bytes of 4 x 8-byte groups in [`memory::PARTS`].
fn gemm_slices(a: &mut Coder) {
    let (chunks, blocks, per_chunk, tokens) = (R(6), R(10), R(14), R(19));
    let (out_addr, left, b_loop, b_base) = (R(20), R(22), R(15), R(28));
    let (x, raw, walk, magics) = (P(2), P(1), P(3), P(4));
    let stride = M(3);
    // Steps of 64 columns for `int8` rows (kind 1, 4 tokens/chunk) and 128
    // for 4-bit rows (kind 2, 2 tokens/chunk).
    debug_assert_eq!(GemmShape::new(Arch::Aie2p, crate::DType::Q8).step, 64);
    debug_assert_eq!(GemmShape::new(Arch::Aie2p, crate::DType::Q4).step, 128);
    const _: () = assert!(CHUNK_BYTES == 1024);
    param(a, blocks, 9);
    a.emit(mova(per_chunk, 4));
    a.emit(mova(stride, 64));
    let q8 = a.label();
    a.emit(add_imm(R(7), blocks, -1));
    a.emit(jz(R(7), q8));
    a.emit(mova(per_chunk, 2));
    a.emit(mova(stride, 128));
    a.bind(q8);
    a.emit(movxm(out_addr, local(memory::PARTS)));
    a.emit(movxm(magics, local(slices::MAGICS)));
    a.emit(movxm(raw, local(memory::TILES)));
    a.emit(mova(left, 4));
    param(a, chunks, 3);
    let (slice, pack) = (a.int8.slice, a.int8.pack);
    each_own_chunk(a, chunks, x, |a| {
        a.emit(mov(tokens, per_chunk));
        repeat(a, tokens, |a| {
            a.emit(call_label(slice));
            a.emit(add_imm(left, left, -1));
            let more = a.label();
            a.emit(jnz(left, more));
            a.emit(movxm(b_base, local(memory::TILES)));
            a.emit(mov(b_loop, blocks));
            repeat(a, b_loop, |a| {
                a.emit(mov(walk, b_base));
                for t in 0..4 {
                    a.emit(vlda_x(X(6 + t), walk, 0));
                    a.emit(padda_by(walk, stride));
                }
                a.emit(mov(raw, out_addr));
                a.emit(call_label(pack));
                a.emit(padds(raw, 256));
                a.emit(mov(out_addr, raw));
                a.emit(mova(R(7), 64));
                a.emit(add(b_base, b_base, R(7)));
            });
            a.emit(movxm(raw, local(memory::TILES)));
            a.emit(mova(left, 4));
            a.bind(more);
        });
    });
}

/// Products of a step with `int8` weights: for each block, for each 8
/// tokens their products from [`memory::ACCS`], 512 bytes (`B` rows 0..7,
/// `D` rows 8..15), all of the block's columns, see [`int8_chunk`], and
/// back.
fn gemm_products_int8(a: &mut Coder) {
    let (chunks, eights, parts, size) = (R(6), R(12), R(9), R(7));
    let (first, second, walk, w, accs, magics) = (P(0), P(1), P(2), P(3), P(4), P(5));
    // Which `P(1)` also moves by, in vain.
    let (size, step) = (size, M(3));
    a.emit(movxm(accs, local(memory::ACCS)));
    a.emit(mova(size, 512));
    a.emit(mova(step, 512));
    param(a, chunks, 4);
    let chunk = a.int8.chunk;
    each_chunk(a, chunks, w, |a| {
        a.emit(movxm(magics, local(slices::MAGICS)));
        a.emit(movxm(parts, local(memory::PARTS)));
        param(a, eights, 2);
        a.emit(lshl(eights, eights, MINUS_ONE));
        repeat(a, eights, |a| {
            for q in 0..4 {
                a.emit(vlda_x(quarter(B, q), accs, 64 * q as i32));
                a.emit(vlda_x(quarter(D, q), accs, 256 + 64 * q as i32));
                a.emit(vlda_x(quarter(A, q), magics, 64 * q as i32));
            }
            a.emit(padda(magics, 256));
            a.emit(mov(first, parts));
            a.emit(mov(second, parts));
            a.emit(padda(second, 256));
            a.emit(add(parts, parts, size));
            a.emit(mov(walk, w));
            a.emit(call_label(chunk));
            for q in 0..4 {
                a.emit(vst_x(quarter(B, q), accs, 64 * q as i32));
                a.emit(vst_x(quarter(D, q), accs, 256 + 64 * q as i32));
            }
            a.emit(padda_by(accs, step));
        });
    });
}

/// Products of a step with 4-bit weights: for each
/// [`Q4_GROUP`](super::core::Q4_GROUP) blocks, their entries into
/// [`memory::SCALES`], then for each block, the vectors of its 4 blocks of
/// columns into [`memory::TILES`], see [`q4_vectors`], and for each 8
/// tokens their products from [`memory::ACCS`], as [`gemm_products_int8`]
/// has them, all of the block's columns, see [`q4_chunk`], and back.
fn gemm_products_q4(a: &mut Coder, q4: Q4) {
    let (first, second, walk, w, tiles, magics) = (P(0), P(1), P(2), P(3), P(4), P(5));
    let (left, count, eights, columns) = (R(10), R(17), R(19), R(24));
    let (accs, entry, parts, scalar) = (R(14), R(15), R(16), R(6));
    let (int8, zip32, zip64) = (R(18), R(11), R(12));
    a.emit(movxm(int8, MODE_INT8 as u32));
    a.emit(mova(zip32, shuffle::ZIP_32_LOW));
    a.emit(mova(zip64, modes::ZIP_64_LOW));
    a.emit(mova(M(4), 64));
    a.emit(mova(M(3), 128));
    a.emit(movxm(accs, local(memory::ACCS)));
    param(a, left, 4);
    let group = a.label();
    a.bind(group);
    a.emit(call_label(q4.entries));
    // Scalar loads reach 32 bytes back.
    a.emit(movxm(entry, local(memory::SCALES) + 32));
    let all = a.label();
    a.emit(mova(count, super::core::Q4_GROUP as i32));
    a.emit(lt(scalar, left, count));
    a.emit(jz(scalar, all));
    a.emit(mov(count, left));
    a.bind(all);
    a.emit(sub(left, left, count));
    each_chunk(a, count, w, |a| {
        a.emit(mov(P(5), entry));
        a.emit(movxm(tiles, local(memory::TILES)));
        a.emit(mova(columns, 4));
        repeat(a, columns, |a| {
            a.emit(call_label(q4.vectors));
            for (j, &v) in [X(6), X(7), X(8), X(9)].iter().enumerate() {
                a.emit(vst_x(v, tiles, 64 * j as i32));
            }
            a.emit(padds(tiles, 256));
        });
        a.emit(mov(entry, P(5)));
        a.emit(movxm(magics, local(slices::MAGICS)));
        a.emit(movxm(parts, local(memory::PARTS)));
        param(a, eights, 2);
        a.emit(lshl(eights, eights, MINUS_ONE));
        repeat(a, eights, |a| {
            a.emit(mov(tiles, accs));
            for q in 0..4 {
                a.emit(vlda_x(quarter(B, q), tiles, 64 * q as i32));
                a.emit(vlda_x(quarter(D, q), tiles, 256 + 64 * q as i32));
            }
            // Each 4 tokens' packed slices of 128 columns: 512 bytes.
            a.emit(mov(first, parts));
            a.emit(movxm(scalar, 512));
            a.emit(add(parts, parts, scalar));
            a.emit(mov(second, parts));
            a.emit(add(parts, parts, scalar));
            a.emit(mov(walk, w));
            a.emit(movxm(tiles, local(memory::TILES)));
            a.emit(call_label(q4.chunk));
            a.emit(mov(tiles, accs));
            for q in 0..4 {
                a.emit(vst_x(quarter(B, q), tiles, 64 * q as i32));
                a.emit(vst_x(quarter(D, q), tiles, 256 + 64 * q as i32));
            }
            a.emit(add(accs, accs, scalar));
            a.emit(padda(magics, 256));
        });
    });
    a.emit(jnz(left, group));
}

/// The high half of the accumulator `d`, 32 lanes of `f32`.
fn upper(d: Reg) -> Reg {
    match d {
        Dm(k) => Cm(2 * k + 1),
        _ => unreachable!("{d:?}"),
    }
}

/// Products of a step: for each block, its weights flipped into
/// [`memory::TILES`], then for each two tokens their accumulator from
/// [`memory::ACCS`], all of the block's columns, and back.
fn gemm_products(a: &mut Coder) {
    let (chunks, pairs, flip, count) = (R(6), R(11), R(10), R(12));
    let (w, parts, flipped, accs, walk) = (P(3), P(1), P(0), P(2), P(5));
    a.emit(movxm(accs, local(memory::ACCS)));
    a.emit(mova(flip, modes::FLIP_16));
    param(a, chunks, 4);
    each_chunk(a, chunks, w, |a| {
        a.emit(movxm(flipped, local(memory::TILES)));
        a.emit(mov(walk, w));
        a.emit(mova(count, (CHUNK_BYTES / 64) as i32));
        repeat(a, count, |a| {
            a.emit(vldb_x_post(X(0), walk, 64));
            a.emit(vshuffle(X(1), X(0), X(0), flip));
            a.emit(vst_x(X(1), flipped, 0));
            a.emit(padds(flipped, 64));
        });
        a.emit(movxm(parts, local(memory::PARTS)));
        param(a, pairs, 2);
        a.emit(lshl(pairs, pairs, ONE));
        repeat(a, pairs, |a| {
            a.emit(vlda_x(quarter(ACCS[0], 0), accs, 0));
            a.emit(vlda_x(quarter(ACCS[0], 1), accs, 64));
            zero_accs(a, &ACCS[1..]);
            a.emit(mov(walk, w));
            a.emit(movxm(flipped, local(memory::TILES)));
            let groups = R(9);
            a.emit(mova(groups, 4));
            repeat(a, groups, |a| {
                let weights = |a: &mut Coder, p: usize| {
                    let (wr, wf) = [(X(0), X(1)), (X(2), X(3))][p % 2];
                    a.emit(vldb_x_post(wr, walk, 64));
                    a.emit(vlda_x(wf, flipped, 0));
                    a.emit(padda(flipped, 64));
                    vec![(wr, wf)]
                };
                group(a, &[parts], &weights);
                a.emit(padda_by(parts, GROUP));
            });
            add_accs(a);
            a.emit(vst_x(quarter(ACCS[0], 0), accs, 0));
            a.emit(vst_x(quarter(ACCS[0], 1), accs, 64));
            a.emit(padds(accs, 128));
        });
    });
}

/// `count` = blocks of a GEMM times its tokens / 4, through `blocks` and
/// `quads`.
fn gemm_tiles(a: &mut Coder, count: Reg, [blocks, quads]: [Reg; 2]) {
    param(a, blocks, 4);
    param(a, quads, 2);
    a.emit(mova(count, 0));
    repeat(a, blocks, |a| a.emit(add(count, count, quads)));
}

/// The products as rows of tokens, in place, then through the routine into
/// the output, as on AIE2.
fn gemm_rows(a: &mut Coder) {
    let (count, tokens, scalar) = (R(9), R(10), R(11));
    let (even, odd) = (R(12), R(13));
    let (unzip, sorted) = (a.label(), a.label());
    param(a, scalar, 9);
    a.emit(jz(scalar, unzip));
    // `int8` / `Q4`: unzip each 8-token `(B, D)` pair (512 bytes) in place
    // into 8 sequential 64-byte token rows.
    let tiles = P(2);
    a.emit(movxm(tiles, local(memory::ACCS)));
    a.emit(mova(even, shuffle::ZIP_256_LOW));
    a.emit(mova(odd, shuffle::ZIP_256_HIGH));
    a.emit(mova(M(3), 512));
    gemm_tiles(a, count, [tokens, scalar]);
    a.emit(lshl(count, count, MINUS_ONE));
    repeat(a, count, |a| {
        for q in 0..4 {
            a.emit(vlda_x(quarter(B, q), tiles, 64 * q as i32));
            a.emit(vlda_x(quarter(D, q), tiles, 256 + 64 * q as i32));
        }
        for q in 0..4 {
            a.emit(vmov_x(X(0), quarter(B, q)));
            a.emit(vmov_x(X(1), quarter(D, q)));
            a.emit(vshuffle(X(2), X(0), X(1), even));
            a.emit(vshuffle(X(3), X(0), X(1), odd));
            a.emit(vst_x(X(2), tiles, 128 * q as i32));
            a.emit(vst_x(X(3), tiles, 128 * q as i32 + 64));
        }
        a.emit(padds_by(tiles, M(3)));
    });
    a.emit(jump(sorted));
    a.bind(unzip);
    let tiles = P(2);
    a.emit(movxm(tiles, local(memory::ACCS)));
    a.emit(mova(even, shuffle::EVEN_32));
    a.emit(mova(odd, shuffle::ODD_32));
    gemm_tiles(a, count, [tokens, scalar]);
    a.emit(lshl(count, count, ONE));
    repeat(a, count, |a| {
        a.emit(vlda_x(X(0), tiles, 0));
        a.emit(vlda_x(X(1), tiles, 64));
        a.emit(vshuffle(X(2), X(0), X(1), even));
        a.emit(vshuffle(X(3), X(0), X(1), odd));
        a.emit(vst_x(X(2), tiles, 0));
        a.emit(vst_x(X(3), tiles, 64));
        a.emit(padds(tiles, 128));
    });
    a.bind(sorted);

    let (b, scales) = (P(0), P(5));
    let [at, y, s_step, row] = [R(12), R(13), R(14), R(15)];
    let [b_unit, a_unit, y_unit, s_unit] = [R(5), R(18), R(19), R(20)];
    let [b_step, a_step, a_token, stride] = [R(22), R(23), R(24), R(25)];
    let [units, blocks, residual, int8, routine] = [R(28), R(29), R(30), R(31), R(7)];
    let y_step = R(6);
    // Scales of a unit converted to `bf16` once, kept in memory past the routine.
    let split = P(3);
    let scaled_by = |a: &mut Coder, v: Reg, offset: i32| {
        a.emit(vconv_bf16_x(X(0), value(v)));
        a.emit(vlda_x(X(1), split, offset));
        a.emit(vmul(v, X(0), X(1), MODE));
    };
    a.emit(movxm(split, local(memory::TILES)));
    let narrow = R(8);
    param(a, narrow, 15);
    a.emit(mova(scalar, -1));
    a.emit(lshl(narrow, narrow, scalar));
    param(a, stride, 5);
    param(a, blocks, 6);
    param(a, residual, 10);
    // Rows of `int8`, kind 1, alone take scales: kinds shift to the top
    // bit, where that of 4 bits, 2, leaves 0.
    param(a, int8, 9);
    a.emit(mova(R(11), 31));
    a.emit(lshl(int8, int8, R(11)));
    param(a, routine, 8);
    // The products of a block take 256 bytes for each 4 tokens.
    param(a, a_step, 2);
    a.emit(mova(scalar, 8));
    a.emit(lshl(a_step, a_step, scalar));
    a.emit(movxm(b_unit, local(memory::ACCS)));
    a.emit(mova(b_step, 0));
    a.emit(movxm(s_unit, local(memory::SCALES)));
    a.emit(mova(row, 64));
    a.emit(mov(s_step, row));
    let single = a.label();
    a.emit(add_imm(scalar, blocks, -1));
    a.emit(jz(scalar, single));
    a.emit(add(b_unit, b_unit, a_step));
    a.emit(add(s_unit, s_unit, row));
    a.emit(mov(b_step, a_step));
    a.emit(mova(s_step, 128));
    a.bind(single);
    a.emit(add(b_step, b_step, a_step));
    param(a, y_unit, 11);
    a.emit(movxm(a_unit, local(memory::ACCS)));
    a.emit(mov(a_step, b_step));
    a.emit(mov(a_token, row));
    a.emit(mov(y_step, b_step));
    let paired = a.label();
    a.emit(jz(residual, paired));
    a.emit(mov(a_unit, y_unit));
    a.emit(mov(a_step, row));
    a.emit(mov(a_token, stride));
    a.emit(mov(y_step, row));
    a.bind(paired);
    param(a, units, 7);
    repeat(a, units, |a| {
        a.emit(mov(b, b_unit));
        a.emit(mov(at, a_unit));
        a.emit(mov(y, y_unit));
        a.emit(mov(scales, s_unit));
        let plain = a.label();
        a.emit(jz(int8, plain));
        // The scales of `B`, then of `A`, in both halves.
        for (k, offset) in [(0, 0), (1, -64)] {
            a.emit(vlda_x(quarter(A, 0), scales, offset));
            a.emit(vlda_x(quarter(A, 1), scales, offset));
            a.emit(vconv_bf16_x(X(0), value(A)));
            a.emit(vst_x(X(0), split, 64 * k));
        }
        a.bind(plain);
        // Two tokens at a time: the first in the second halves.
        param(a, tokens, 2);
        a.emit(mova(scalar, 1));
        a.emit(lshl(tokens, tokens, scalar));
        repeat(a, tokens, |a| {
            let (scaled, loaded) = (a.label(), a.label());
            a.emit(vlda_x(quarter(B, 1), b, 0));
            a.emit(vlda_x(quarter(B, 0), b, 64));
            a.emit(padda(b, 128));
            a.emit(jz(int8, scaled));
            scaled_by(a, B, 0);
            a.bind(scaled);
            a.emit(add_imm(scalar, blocks, -1));
            a.emit(or(scalar, scalar, residual));
            a.emit(jz(scalar, loaded));
            for i in [1, 0] {
                a.emit(mov(P(4), at));
                a.emit(vlda_x(quarter(A, i), P(4), 0));
                a.emit(add(at, at, a_token));
            }
            a.emit(jnz(residual, loaded));
            a.emit(jz(int8, loaded));
            scaled_by(a, A, 64);
            a.bind(loaded);
            a.emit(mov(P(4), routine));
            a.emit(call(P(4)));
            for i in [1, 0] {
                let d = quarter(D, i);
                a.emit(mov(P(4), y));
                let (wide, stored) = (a.label(), a.label());
                a.emit(jz(narrow, wide));
                a.emit(vconv_bf16(low(X(8)), d));
                a.emit(vst(low(X(8)), P(4), 0));
                a.emit(jump(stored));
                a.bind(wide);
                a.emit(vst_x(d, P(4), 0));
                a.bind(stored);
                a.emit(add(y, y, stride));
            }
        });
        a.emit(add(b_unit, b_unit, b_step));
        a.emit(add(a_unit, a_unit, a_step));
        a.emit(add(y_unit, y_unit, y_step));
        a.emit(add(s_unit, s_unit, s_step));
    });
}

/// See [`command::ROPE`].
fn rope(a: &mut Coder) {
    let (chunks, half, scalar, heads, vectors) = (R(6), R(8), R(9), R(10), R(11));
    param(a, chunks, 4);
    copy_input(a, chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    param(a, half, 5);
    let (x1, x2, cos, sin, y1, y2) = (P(1), P(3), P(2), P(0), P(5), P(4));
    let second = |a: &mut Coder, d: Reg, s: Reg| {
        a.emit(mov(scalar, s));
        a.emit(add(scalar, scalar, half));
        a.emit(mov(d, scalar));
    };
    param(a, x1, 3);
    a.emit(movxm(y1, local(memory::Y)));
    param(a, heads, 1);
    repeat(a, heads, |a| {
        second(a, x2, x1);
        second(a, y2, y1);
        a.emit(movxm(cos, local(memory::X)));
        second(a, sin, cos);
        param(a, vectors, 2);
        repeat(a, vectors, |a| {
            for (v, p) in [(Dm(0), x1), (Dm(1), x2), (Dm(2), cos), (Dm(3), sin)] {
                a.emit(vlda_x(quarter(v, 0), p, 0));
                a.emit(padda(p, 64));
            }
            for i in 0..4 {
                a.emit(vconv_bf16_x(X(i), value(Dm(i))));
            }
            // x1 cos - x2 sin, x2 cos + x1 sin
            a.emit(vmul(Dm(0), X(0), X(2), MODE));
            a.emit(vmul(Dm(1), X(1), X(2), MODE));
            a.emit(vmsc(Dm(0), Dm(0), X(1), X(3), MODE));
            a.emit(vmac(Dm(1), Dm(1), X(0), X(3), MODE));
            a.emit(vst_x(quarter(Dm(0), 0), y1, 0));
            a.emit(padds(y1, 64));
            a.emit(vst_x(quarter(Dm(1), 0), y2, 0));
            a.emit(padds(y2, 64));
        });
        a.emit(mov(x1, x2));
        a.emit(mov(y1, y2));
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Scratch of attention past `q` in `bf16` at [`memory::X`]: the products
/// of 8 rows, then 8 rows of `v` in `bf16`.
const ATTENTION_ROWS: u32 = memory::X + 512;
const V_PARTS: u32 = ATTENTION_ROWS + 512;
const _: () = assert!(V_PARTS + 8 * 128 <= memory::W[0]);

/// Attention of a group of heads of `q` over rows of `k` and `v` that
/// stream in two chunks at a time, see [`command::ATTENTION`].
///
/// Scores take 8 columns of four heads at a time, lane `4 c + h`, from `q`
/// scaled and in `bf16` at [`memory::X`], and a row of `k` 8 columns at a
/// time, each in four lanes: the products of a row, folded into 16 lanes,
/// make those of four rows in turn by four units of four lanes, which add
/// up to their scores by head. Outputs take the weight of each row and
/// head, in all lanes, by its row of `v`, into `memory::Y`.
fn attention(a: &mut Coder) {
    open(a, timing::ATTENTION);
    let (count, chunks, scalar, stride) = (R(6), R(7), R(9), R(8));
    let at = [R(17), R(18), R(20), R(22)];
    let scores = |a: &mut Coder| {
        for (i, &r) in at.iter().enumerate() {
            param(a, r, attention::SCORES + i as i32);
        }
    };
    let next_rows = |a: &mut Coder| {
        for r in at {
            a.emit(add_imm(r, r, 32));
        }
    };
    param(a, stride, attention::STRIDE);

    // `q` scaled, as 8 columns of the four heads, in `bf16`.
    let (low_mode, high_mode) = (R(10), R(15));
    let queries = [P(0), P(1), P(2), P(3)];
    for (i, q) in queries.into_iter().enumerate() {
        param(a, q, attention::QUERIES + i as i32);
    }
    param(a, scalar, attention::SCALE);
    a.emit(lshl(scalar, scalar, SHIFT_HALF));
    let scale = X(9);
    a.emit(vbcst16(scale, scalar));
    a.emit(movxm(P(5), local(memory::X)));
    a.emit(mova(low_mode, shuffle::ZIP_32_LOW));
    a.emit(mova(high_mode, shuffle::ZIP_32_HIGH));
    a.emit(mova(count, 8));
    repeat(a, count, |a| {
        let [q0, q1, q2, q3] = queries;
        for (half, q) in [
            (low(X(5)), q0),
            (high(X(5)), q1),
            (low(X(6)), q2),
            (high(X(6)), q3),
        ] {
            a.emit(vlda_post(half, q, 32));
        }
        a.emit(vshuffle(X(7), X(5), X(6), low_mode));
        a.emit(vshuffle(X(8), X(5), X(6), high_mode));
        a.emit(vshuffle(X(3), X(7), X(8), low_mode));
        a.emit(vshuffle(X(4), X(7), X(8), high_mode));
        a.emit(vmov_x(quarter(A, 0), X(3)));
        a.emit(vmov_x(quarter(A, 1), X(4)));
        a.emit(vconv_bf16_x(X(0), value(A)));
        a.emit(vmul(B, X(0), scale, MODE));
        a.emit(vconv_bf16_x(X(0), value(B)));
        a.emit(vst_x(X(0), P(5), 0));
        a.emit(padds(P(5), 64));
    });

    // Scores, 8 rows at a time.
    scores(a);
    param(a, chunks, attention::CHUNKS);
    let (walk, rows_out, parts_q) = (P(2), P(3), P(5));
    let acc = D;
    each_pair(a, chunks, [P(0), P(1)], |a| {
        a.emit(mova(low_mode, modes::ZIP_16_LOW));
        a.emit(mova(high_mode, modes::ZIP_16_HIGH));
        a.emit(movxm(rows_out, local(ATTENTION_ROWS)));
        let two = R(19);
        a.emit(mova(two, 2));
        repeat(a, two, |a| {
            a.emit(mov(walk, P(0)));
            a.emit(mova(count, 4));
            repeat(a, count, |a| {
                a.emit(vmul(acc, ZEROS, ZEROS, MODE));
                a.emit(movxm(parts_q, local(memory::X)));
                let halves = R(12);
                a.emit(mova(halves, 2));
                repeat(a, halves, |a| {
                    load(a, A, walk);
                    a.emit(vconv_bf16_x(X(0), value(A)));
                    let (z, k, q) = (X(3), X(4), X(7));
                    for j in 0..4 {
                        let modes = [low_mode, high_mode];
                        a.emit(vshuffle(z, X(0), X(0), modes[j / 2]));
                        a.emit(vshuffle(k, z, z, modes[j % 2]));
                        a.emit(vlda_x(q, parts_q, 0));
                        a.emit(padda(parts_q, 64));
                        a.emit(vmac(acc, acc, k, q, MODE));
                    }
                });
                a.emit(vmov_x(X(0), quarter(acc, 1)));
                a.emit(vmov_x(quarter(T, 0), X(0)));
                a.emit(vadd(acc, acc, T, MODE));
                a.emit(vst_x(quarter(acc, 0), rows_out, 0));
                a.emit(padds(rows_out, 64));
            });
            a.emit(mov(P(0), P(1)));
        });
        // Four rows at a time, by units of four lanes, then by head.
        let [l128, h128, l256, h256] = [R(10), R(15), R(12), R(13)];
        for (&r, mode) in [l128, h128, l256, h256].iter().zip([
            shuffle::ZIP_128_LOW,
            shuffle::ZIP_128_HIGH,
            shuffle::ZIP_256_LOW,
            shuffle::ZIP_256_HIGH,
        ]) {
            a.emit(mova(r, mode));
        }
        a.emit(movxm(rows_out, local(ATTENTION_ROWS)));
        for (g, sum) in [(0, X(8)), (1, X(9))] {
            let rows = [X(0), X(1), X(2), X(3)];
            for (i, &r) in rows.iter().enumerate() {
                a.emit(vlda_x(r, rows_out, 256 * g + 64 * i as i32));
            }
            let [r0, r1, r2, r3] = rows;
            a.emit(vshuffle(X(4), r0, r1, l128));
            a.emit(vshuffle(X(5), r0, r1, h128));
            a.emit(vshuffle(X(6), r2, r3, l128));
            a.emit(vshuffle(X(7), r2, r3, h128));
            a.emit(vshuffle(r0, X(4), X(6), l256));
            a.emit(vshuffle(r1, X(4), X(6), h256));
            a.emit(vshuffle(r2, X(5), X(7), l256));
            a.emit(vshuffle(r3, X(5), X(7), h256));
            a.emit(vmov_x(quarter(A, 0), r0));
            a.emit(vmov_x(quarter(A, 1), r2));
            a.emit(vmov_x(quarter(B, 0), r1));
            a.emit(vmov_x(quarter(B, 1), r3));
            a.emit(vadd(A, A, B, MODE));
            a.emit(vmov_x(X(4), quarter(A, 1)));
            a.emit(vmov_x(quarter(B, 0), X(4)));
            a.emit(vadd(A, A, B, MODE));
            a.emit(vmov_x(sum, quarter(A, 0)));
        }
        let (even, odd) = (R(10), R(15));
        a.emit(mova(even, shuffle::EVEN_32));
        a.emit(mova(odd, shuffle::ODD_32));
        a.emit(vshuffle(X(0), X(8), X(9), even));
        a.emit(vshuffle(X(1), X(8), X(9), odd));
        a.emit(vshuffle(X(2), X(0), X(1), even));
        a.emit(vshuffle(X(3), X(0), X(1), odd));
        for (i, half) in [low(X(2)), high(X(2)), low(X(3)), high(X(3))]
            .into_iter()
            .enumerate()
        {
            a.emit(mov(P(3), at[i]));
            a.emit(vst(half, P(3), 0));
        }
        next_rows(a);
    });

    // Softmax, a head at a time, from a maximum in `bf16`: close enough to
    // keep `exp` in range. Vectors are even, and go two at a time.
    let (base, heads, temp, most, shift) = (R(11), R(12), R(19), R(14), R(13));
    let back = M(4);
    a.emit(mova(back, -4));
    a.emit(movxm(base, local(memory::SCORES)));
    param(a, heads, attention::GROUP);
    repeat(a, heads, |a| {
        let full = a.label();
        param(a, count, attention::PADDING);
        a.emit(add(temp, base, stride));
        a.emit(mov(P(3), temp));
        a.emit(jz(count, full));
        a.emit(movxm(temp, PAST_THE_END.to_bits()));
        repeat(a, count, |a| {
            a.emit(padds_by(P(3), back));
            a.emit(st(temp, P(3), 0));
        });
        a.bind(full);
        let (greatest, vector) = (X(8), X(1));
        a.emit(movxm(temp, PAST_THE_END.to_bits() >> 16));
        a.emit(vbcst16(greatest, temp));
        let pairs = |a: &mut Coder| {
            a.emit(mov(P(0), base));
            a.emit(mov(P(3), base));
            param(a, count, attention::VECTORS);
            a.emit(lshl(count, count, MINUS_ONE));
        };
        pairs(a);
        repeat(a, count, |a| {
            load(a, A, P(0));
            a.emit(vconv_bf16_x(vector, value(A)));
            a.emit(vmax_bf16(greatest, greatest, vector));
        });
        math2p::max_lanes(a, ENV, X(7), greatest, shift);
        math2p::first_lane(a, ENV, most, X(7));
        // exp(score - max), and their sum.
        let sum = B;
        a.emit(vmul(sum, ZEROS, ZEROS, MODE));
        pairs(a);
        let (exp, reciprocal) = (a.exp, a.reciprocal);
        let mul = a.routines[Routine::Mul as usize];
        repeat(a, count, |a| {
            // exp(-(max - score)).
            load(a, A, P(0));
            a.emit(vbcst16(X(0), most));
            a.emit(vmul(T, X(0), ONES, MODE));
            a.emit(vsub(A, T, A, MODE));
            a.emit(call_label(exp));
            a.emit(vadd(sum, sum, D, MODE));
            store(a, D, P(3));
        });
        math2p::sum_lanes(a, ENV, D, sum, T, shift);
        a.emit(call_label(reciprocal));
        a.emit(vmov_dm(B, D));
        pairs(a);
        repeat(a, count, |a| {
            load(a, A, P(0));
            a.emit(call_label(mul));
            store(a, D, P(3));
        });
        a.emit(add(base, base, stride));
    });

    // Outputs, 8 rows at a time: each row of `v` in `bf16`, then each
    // head's outputs, by the weight of each row.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(P(3), local(memory::Y)));
    a.emit(mova(count, 16));
    repeat(a, count, |a| {
        a.emit(vst_x(ZEROS, P(3), 0));
        a.emit(padds(P(3), 64));
    });
    scores(a);
    let next_weight = M(5);
    a.emit(mova(next_weight, 4));
    param(a, chunks, attention::CHUNKS);
    each_pair(a, chunks, [P(0), P(1)], |a| {
        a.emit(movxm(P(3), local(V_PARTS)));
        let two = R(19);
        a.emit(mova(two, 2));
        repeat(a, two, |a| {
            a.emit(mov(walk, P(0)));
            a.emit(mova(count, 4));
            repeat(a, count, |a| {
                for half in 0..2 {
                    load(a, A, walk);
                    a.emit(vconv_bf16_x(X(0), value(A)));
                    a.emit(vst_x(X(0), P(3), 64 * half));
                }
                a.emit(padds(P(3), 128));
            });
            a.emit(mov(P(0), P(1)));
        });
        let (outputs, weights, parts_v) = (P(5), P(4), P(3));
        let accs = [B, D];
        let w = T;
        a.emit(movxm(outputs, local(memory::Y)));
        let heads = R(12);
        a.emit(mova(heads, 4));
        repeat(a, heads, |a| {
            for (k, &acc) in accs.iter().enumerate() {
                for i in 0..2 {
                    let offset = 128 * k as i32 + 64 * i;
                    a.emit(vlda_x(quarter(acc, i as u8), outputs, offset));
                }
            }
            a.emit(mov(weights, at[0]));
            a.emit(movxm(parts_v, local(V_PARTS)));
            a.emit(mova(count, 8));
            repeat(a, count, |a| {
                a.emit(lda(scalar, weights, 0));
                a.emit(padda_by(weights, next_weight));
                a.emit(vbcst32(X(6), scalar));
                a.emit(vmov_x(quarter(w, 0), X(6)));
                a.emit(vmov_x(quarter(w, 1), X(6)));
                a.emit(vconv_bf16_x(X(6), value(w)));
                for (k, &acc) in accs.iter().enumerate() {
                    a.emit(vlda_x(X(0), parts_v, 64 * k as i32));
                    a.emit(vmac(acc, acc, X(6), X(0), MODE));
                }
                a.emit(padda(parts_v, 128));
            });
            for (k, &acc) in accs.iter().enumerate() {
                for i in 0..2 {
                    let offset = 128 * k as i32 + 64 * i;
                    a.emit(vst_x(quarter(acc, i as u8), outputs, offset));
                }
            }
            a.emit(padds(outputs, 256));
            // The next head's weights.
            let [w0, w1, w2, w3] = at;
            a.emit(mov(scalar, w0));
            a.emit(mov(w0, w1));
            a.emit(mov(w1, w2));
            a.emit(mov(w2, w3));
            a.emit(mov(w3, scalar));
        });
        next_rows(a);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}
