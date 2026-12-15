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
use crate::{
    SessionDesc,
    aie2::{
        Arch, Assembler, CORE_LOCAL_LOCKS, CORE_LOCAL_MEMORY, Label, MAX_CODE, isa::Reg::*, isa::*,
    },
};

/// Core memory.
pub mod memory {
    /// The address of the core's own command.
    pub const OWN: u32 = 0x0000;
    /// See [`math::table`](super::math::table).
    pub const CONSTANTS: u32 = 0x0100;
    /// Cycles the core counts, see [`timing`](super::timing).
    pub const TIMES: u32 = 0x0700;
    /// `INT8_OFFSET` times the sum of each token of matrix products.
    pub const SUMS: u32 = 0x0780;
    /// Tables and inputs of kernels: the weights of an RMS norm.
    pub const X: u32 = 0x0800;
    /// Products of matrix products of the current block, as 4 x 4 tiles of
    /// `f32` for each pair of tokens.
    pub const TILES: u32 = 0x1800;
    /// A ring of buffers of streamed input, which takes its size from a
    /// boundary of its size.
    pub const W: [u32; 8] = [
        0x2000, 0x2400, 0x2800, 0x2C00, 0x3000, 0x3400, 0x3800, 0x3C00,
    ];
    /// Commands of all cores, [`COMMAND_WORDS`](super::COMMAND_WORDS) each.
    pub const COMMANDS: u32 = 0x4000;
    /// Buffers of the values a command takes. Rows of matrix products are
    /// split into `bf16` parts in place from the first, past it if need be.
    pub const IN: [u32; 2] = [0x4200, 0x6200];
    pub const Y: u32 = 0x8200;
    /// Scores of attention, whose output goes to `Y`.
    pub const SCORES: u32 = 0x8A00;
    /// Scales of 16 blocks of rows of `int8` weights: a chunk.
    pub const SCALES: u32 = 0xFC00;
    pub const END: u32 = 0x1_0000;
    /// Parts of a step of tokens of a [GEMM](super::command::GEMM): for
    /// each four tokens, by 8 columns, their high parts, then low ones.
    pub const PARTS: u32 = SCALES - 0x2000;
    /// Products of a GEMM, as 4 x 4 tiles of `f32`: for each block of rows
    /// and four tokens, four rows by the tokens. The output takes the place
    /// of each unit's last block, or follows them if it has a residual.
    pub const ACCS: u32 = IN[0];
}
const _: () = assert!(memory::CONSTANTS + math::TABLE_BYTES <= memory::TIMES);
const _: () = assert!(memory::TIMES + 4 * timing::WORDS as u32 <= memory::SUMS);
/// Longest row of a matrix product, by the weights of its RMS norm.
pub const MAX_COLUMNS: usize = (memory::TILES - memory::X) as usize / 2;
/// Most tokens of a matrix product, by their sums and tiles.
pub const MAX_TOKENS: usize = (memory::W[0] - memory::TILES) as usize / 128;
const _: () = assert!(MAX_TOKENS * 4 <= (memory::X - memory::SUMS) as usize);
/// Bytes of the ring of input buffers.
pub(super) const RING: u32 = memory::W.len() as u32 * CHUNK_BYTES as u32;
const _: () = assert!(RING.is_power_of_two() && memory::W[0].is_multiple_of(RING));
/// How a GEMM goes: columns a step, and its products of a token and block
/// until the last step, by the bytes of their sums. On AIE2P, `int8` rows
/// take steps of 64 columns, a chunk of bytes each, and their products by
/// slice of `x`, see `core2p::gemm_products_int8`; 4-bit rows likewise, by
/// steps of 128 columns, see `core2p::gemm_products_q4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmShape {
    pub step: usize,
    pub spread: usize,
}

impl GemmShape {
    /// Steps of [`CHUNK`] columns, and products of their sums.
    const PLAIN: Self = Self {
        step: CHUNK,
        spread: 1,
    };

    pub fn new(arch: Arch, dtype: crate::DType) -> Self {
        match (arch, dtype) {
            (Arch::Aie2p, crate::DType::Q8) => Self {
                step: 2 * CHUNK,
                spread: 4,
            },
            (Arch::Aie2p, crate::DType::Q4) => Self {
                step: Q4_CHUNK,
                spread: 4,
            },
            _ => Self::PLAIN,
        }
    }

    /// Most tokens, by their parts of a step: 4 bytes a column.
    pub const fn tokens(self) -> usize {
        (memory::SCALES - memory::PARTS) as usize / (4 * self.step)
    }

    /// Most tokens of a core with its partner: the halves of a step of `x`
    /// in `f32` fit the ring together, for both to take theirs at once.
    pub const fn paired_tokens(self) -> usize {
        RING as usize / 2 / (4 * self.step)
    }
}
/// Most tokens of a core of AIE2 in a GEMM with its partner, and so with a
/// norm.
const PAIRED_TOKENS: usize = GemmShape::PLAIN.paired_tokens();
// The squares of each token of a GEMM with a norm, 16 lanes each.
const _: () = assert!(PAIRED_TOKENS * 64 <= (memory::W[0] - memory::TILES) as usize);
/// Tokens of a GEMM go this many at a time, the last maybe in part.
pub const GEMM_GROUP: usize = 16;
/// Most `f32` values of an input buffer.
pub const MAX_INPUT: usize = (memory::IN[1] - memory::IN[0]) as usize / 4;
// The output of attention, four heads of 64, then its 4 x 4 matrices.
const _: () = assert!(memory::Y + 2048 <= memory::SCORES);
/// Most scores of attention per core: heads times rows, rounded up to 16.
pub const MAX_SCORES: usize = (memory::END - memory::SCORES) as usize / 4;
/// Score of rows past the last, whose weight comes out about zero.
pub(super) const PAST_THE_END: f32 = -1e30;

/// Locks, with their initial values: each `FULL` lock follows its `FREE` one.
pub mod lock {
    pub const W_FREE: u8 = 0;
    pub const W_FULL: u8 = 1;
    pub const Y_FREE: u8 = 2;
    pub const Y_FULL: u8 = 3;
    pub const IN_FREE: u8 = 4;
    pub const IN_FULL: u8 = 5;
    pub const INITIAL: [(u8, u8); 6] = [
        (W_FREE, super::memory::W.len() as u8),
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
    /// Products of tokens of `x` with blocks of 16 rows of `W`, in units of
    /// one or two blocks, each unit going through a [routine](super::Routine)
    /// per token: `B` is the last block, `A` the one before or a row of the
    /// residual. Words: chunks of a block, columns / 16, tokens, chunks of
    /// the weight of an [RMS norm](RMS_NORM) of `x` or 0, its scale (two
    /// words) and `eps / 2`, the routine, the address of the rows of `A` or
    /// 0, units, blocks per unit, flags, chunks of `x` streamed or 0 for a
    /// token in `IN[0]`, chunks of the residual streamed to the rows of `A`,
    /// the address of the output. Rows of `A` and of the output are units
    /// of 16 values apart. Flags: whether the weights are `int8`,
    /// [`matrix::ROPE`](super::matrix::ROPE), and
    /// [`matrix::Q4`](super::matrix::Q4).
    ///
    /// The input streams in that order, the weights last, by blocks of 4
    /// tiles of 8 columns by 4 rows, row by row, for every 8 columns. `int8`
    /// ones come as nibbles on AIE2 and bytes on AIE2P, a chunk of their
    /// scales before every [`SCALED_BLOCKS`](super::SCALED_BLOCKS) blocks.
    /// 4-bit ones, on AIE2P, of one token, come as
    /// [`q4_chunks`](super::q4_chunks) says.
    pub const MATRIX: u32 = 1;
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
    /// share, as the words of [`attention`](super::attention) say. Rows of
    /// `k` and `v` come in whole chunks: those past the last get a weight
    /// of zero.
    pub const ATTENTION: u32 = 5;
    /// Values from the stream as they are: chunks.
    pub const LOAD: u32 = 6;
    /// The core's [`timing`](super::timing) as output.
    pub const TIMES: u32 = 8;
    /// Products of tokens of `x`, a multiple of 8, with blocks of 16 rows
    /// of `W` in `bf16`, or bytes for `int8` ones on AIE2P, in units through
    /// a routine as for [`MATRIX`]. Words: steps of columns, as
    /// [`GemmShape`](super::GemmShape) says, tokens / 4, chunks of `x` a
    /// step, blocks, bytes from a token of the output to the next, blocks
    /// per unit, units, the routine, the kind of weights, see
    /// [`weight_kind`](super::weight_kind), chunks of the residual, which
    /// is then `A`, the address of the output, the settings of an RMS norm
    /// of `x` or zeros, as for `RMS_NORM` (on AIE2 alone), and
    /// [`gemm`](super::gemm) flags. See
    /// [`gemm_output`](super::gemm_output).
    ///
    /// The weights of the norm or the bias stream first, then the residual,
    /// into the output. Then every step: the step's columns of `x`, a row of each
    /// token after the other, the scales, and a chunk of each block, as for
    /// `MATRIX`; for 4-bit rows, a chunk of entries before each
    /// [`Q4_GROUP`](super::Q4_GROUP) blocks. Products of the norm's tokens
    /// go by `1 / rms` of each.
    ///
    /// A core and its partner take the same command, and as many tokens
    /// each: the core the first, the partner the next. The residual and
    /// each step of `x` stream for both, their chunks counting a half; for
    /// a core alone, they stream twice.
    pub const GEMM: u32 = 7;
    /// Attention of up to 64 rows of a head of `q` over all the rows of
    /// `k` and `v` of its head, in `bf16`, by partners that round `x` to
    /// `bf16`, as the words of [`full`](super::full) say. The rows of `q`
    /// stream first, then each block of [`KEY_BLOCK`](super::KEY_BLOCK) rows
    /// of `k` and the same of `v`. Rows past the last of the last block can
    /// be anything.
    pub const FULL_ATTENTION: u32 = 9;
    /// `y = (x - mean(x)) / sqrt(var(x) + eps) * w + b` for `w` and `b` in
    /// `f32`: the address of `x`, chunks of `w` and `b`, length / 16, then
    /// as [`layer`](super::layer) says. Each streams in whole chunks to
    /// `memory::X`, `w` first.
    pub const LAYER_NORM: u32 = 10;
}

/// Flags of a [GEMM](command::GEMM): in programs that round `x` to `bf16`,
/// the first two; and in the high half, chunks of a bias of the columns
/// that the task makes, in `f32`, which streams after the weights of the
/// norm, if none, to `memory::X`, and adds to the products of each token.
pub mod gemm {
    /// The word of the flags.
    pub const FLAGS: i32 = 15;
    /// `x` streams in `bf16`, rounded to the nearest, ties to even.
    pub const X_BF16: u32 = 1;
    /// The output is in `bf16`: rows of tokens of 16 values a unit.
    pub const OUTPUT_BF16: u32 = 2;
    /// Where the chunks of the bias are.
    pub const BIAS_SHIFT: i32 = 16;
    /// Columns of a bias, at most: it takes the place of a norm's weights.
    pub const BIAS_COLUMNS: usize = (super::memory::TILES - super::memory::X) as usize / 4;
}

/// Blocks of `int8` rows whose scales fill a chunk.
pub const SCALED_BLOCKS: usize = CHUNK_BYTES / (4 * BLOCK);

/// Columns of a chunk of a block of 4-bit rows, see `core2p::products_q4`.
pub const Q4_CHUNK: usize = 2 * CHUNK_BYTES / BLOCK;
/// The bit of the kernels of a program, past those of the commands, for
/// products of 4-bit rows in `MATRIX` and `GEMM`, see [`program`].
pub const Q4_KERNEL: u32 = 31;
/// The bit of the kernels of a program for full attention that cores take
/// with their partners, which take it whatever.
pub const PAIRED_KERNEL: u32 = 30;
/// Bytes of the scales and zero points of a block of 4-bit rows, for a
/// block of [`Q4_BLOCK`](crate::Q4_BLOCK) columns: the scales in `bf16`, the
/// zero points negated, a byte each, then nothing.
pub const Q4_ENTRY: usize = 64;
/// Blocks of columns whose scales fill a chunk.
pub const Q4_ENTRIES: usize = CHUNK_BYTES / Q4_ENTRY;

/// Chunks of a block of 4-bit rows of `columns`: of each [`Q4_ENTRIES`]
/// blocks of columns, a chunk of their scales, then of their integers.
pub fn q4_chunks(columns: usize) -> usize {
    let blocks = columns / crate::Q4_BLOCK;
    columns / Q4_CHUNK + blocks.div_ceil(Q4_ENTRIES)
}

/// Bytes of the entries of a step of a GEMM of 4-bit rows, for each block:
/// those of its blocks of columns.
pub const Q4_STEP_ENTRIES: usize = Q4_CHUNK / crate::Q4_BLOCK * Q4_ENTRY;
/// Blocks of 4-bit rows whose entries of a step of a GEMM fill a chunk.
pub const Q4_GROUP: usize = CHUNK_BYTES / Q4_STEP_ENTRIES;

/// What weights a GEMM takes, as its word 9 says: 0 for `bf16`, 1 for
/// `int8`, which take a chunk of scales a step, or 2 for 4 bits, which take
/// a chunk of entries before each [`Q4_GROUP`] blocks of a step.
pub fn weight_kind(dtype: crate::DType) -> u32 {
    match dtype {
        crate::DType::Q8 => 1,
        crate::DType::Q4 => 2,
        _ => 0,
    }
}

/// Chunks of scales of a step of a GEMM by the kind of its weights, see
/// [`weight_kind`], for `blocks` of them.
pub fn gemm_scales(kind: u32, blocks: usize) -> usize {
    match kind {
        0 => 0,
        1 => 1,
        _ => blocks.div_ceil(Q4_GROUP),
    }
}

/// Bytes of a block of rows of `columns` in `dtype`, as cores take them.
pub fn block_bytes(dtype: crate::DType, columns: usize) -> usize {
    match dtype {
        crate::DType::Q4 => q4_chunks(columns) * CHUNK_BYTES,
        _ => BLOCK * columns * dtype.size(),
    }
}

/// What an `int8` weight `q` adds up to from its nibbles made `bf16`: `q`
/// is stored as `q + 128`, and the high bytes add `128 + 16 * 128`.
pub(super) const INT8_OFFSET: f32 = 2304.0;

/// Words of a command, at most.
pub const COMMAND_WORDS: usize = 16;
/// Packets for each command: the commands, then the values kernels take.
pub const PACKETS: usize = 3;

/// The address of the command of core `index`, for it to find.
pub fn own_command(index: usize) -> u32 {
    local(memory::COMMANDS) + (index * COMMAND_WORDS * 4) as u32
}

/// Chunks of the weights of a norm of `x` in a GEMM of `steps`.
pub fn gemm_norm_chunks(steps: usize) -> usize {
    chunks(steps * CHUNK * 2)
}

/// Bytes of input a command streams: the streams of its task must add up to
/// them, or the core waits forever, or leaves some for the next command.
pub fn input_bytes(command: &[u32]) -> usize {
    let word = |i: usize| command[i] as usize;
    let chunks = match command[0] {
        command::NOP | command::MAP | command::TIMES => 0,
        command::MATRIX => {
            let blocks = word(10) * word(11);
            let int8 = word(matrix::FLAGS as usize) & matrix::INT8 as usize;
            let scales = int8 * blocks.div_ceil(SCALED_BLOCKS);
            word(4) + word(13) + word(14) + blocks * word(1) + scales
        }
        command::RMS_NORM | command::LAYER_NORM => word(2),
        command::ROPE => word(4),
        command::ATTENTION => 2 * word(attention::CHUNKS as usize),
        command::FULL_ATTENTION => {
            let block = chunks(KEY_BLOCK * 256);
            (word(full::TILES as usize) & 0xFFFF) + 2 * block * word(full::BLOCKS as usize)
        }
        command::LOAD => word(1),
        command::GEMM => {
            let norm = if word(12) != 0 {
                gemm_norm_chunks(word(1))
            } else {
                0
            };
            let scales = gemm_scales(word(9) as u32, word(4));
            let bias = word(gemm::FLAGS as usize) >> gemm::BIAS_SHIFT;
            norm + bias + 2 * word(10) + word(1) * (2 * word(3) + scales + word(4))
        }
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
pub(super) const ROUTINES: usize = 5;

/// Cycles the core counts when a session asks: in each phase of its work,
/// and in each waiting for its stream, in that order in [`memory::TIMES`].
/// A mark charges the cycles since the last to the open phase.
pub mod timing {
    pub const PHASES: [&str; 10] = [
        "idle",
        "other",
        "matrix",
        "attention",
        "gemm output",
        "gemm",
        "gemm parts",
        "gemm scales",
        "gemm products",
        "gemm rows",
    ];
    pub const IDLE: usize = 0;
    pub const OTHER: usize = 1;
    pub const MATRIX: usize = 2;
    pub const ATTENTION: usize = 3;
    /// Waiting for the last output to go.
    pub const OUTPUT: usize = 4;
    pub const GEMM: usize = 5;
    pub const PARTS: usize = 6;
    pub const SCALES: usize = 7;
    pub const PRODUCTS: usize = 8;
    pub const ROWS: usize = 9;
    /// Words of the output: the counts, then the cycle of the last mark,
    /// the address of the open count, and registers that marks keep.
    pub const WORDS: usize = 32;
    pub(in crate::xdna) const LAST: usize = 2 * PHASES.len();
    pub(in crate::xdna) const OPEN: usize = LAST + 1;
    pub(in crate::xdna) const KEPT: usize = OPEN + 1;
}

/// The assembler of the program, the routines of its marks of time if it
/// counts it, and the labels of what kernels call.
struct Coder {
    assembler: Assembler,
    marks: Option<Marks>,
    /// The routines, for kernels to call too.
    routines: [Label; ROUTINES],
    /// Normalizes rows, see [`normalize`].
    normalize: Label,
    /// Turns heads by a rope, see [`rope_heads`], in programs that take
    /// ropes.
    rope: Option<Label>,
    /// Parts of `x` that GEMMs take: 1 to round it to `bf16`, or 2.
    parts: i32,
    /// Whether it is the program of a partner, which takes the second half
    /// of the tokens of GEMMs.
    partner: bool,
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

/// Routines that charge the cycles since the last mark to the open count,
/// see [`timing`], and keep every register.
#[derive(Clone, Copy)]
struct Marks {
    /// Then opens the count `R(28)` points to.
    open: Label,
    /// Then acquires a full input buffer, its wait charged to the waits of
    /// the open phase.
    acquire: Label,
}

/// Opens `phase`, see [`timing`]. Takes `R(28)`.
fn open(a: &mut Coder, phase: usize) {
    let Some(marks) = a.marks else {
        return;
    };
    a.emit(movxm(R(28), local(memory::TIMES) + 4 * phase as u32));
    a.emit(call_label(marks.open));
}

/// Acquires a full input buffer.
fn acquire_input(a: &mut Coder) {
    match a.marks {
        Some(marks) => a.emit(call_label(marks.acquire)),
        None => a.emit(acquire(lock(lock::W_FULL), MINUS_ONE)),
    }
}

/// The routines of [`Marks`]. They take the pointer to the constants to
/// [`memory::TIMES`] for a while, and keep every register.
fn marks(a: &mut Assembler, marks: Marks) {
    let (taken, now, elapsed, open) = (R(28), R(30), R(29), P(5));
    let kept = [taken, now, R(31), elapsed, open];
    let times = CONSTANTS;
    let shift = (memory::TIMES - memory::CONSTANTS) as i32 - 1024;
    let word = |index: usize| 4 * index as i32;
    let keep = |a: &mut Assembler| {
        a.emit(padda(times, shift));
        for (i, &reg) in kept.iter().enumerate() {
            a.emit(st(reg, times, word(timing::KEPT + i)));
        }
    };
    let restore = |a: &mut Assembler| {
        for (i, &reg) in kept.iter().enumerate() {
            a.emit(lda(reg, times, word(timing::KEPT + i)));
        }
        a.emit(padda(times, -shift));
    };
    // Leaves the address of the open count in `open`.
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
    let waits = 4 * timing::PHASES.len() as i32;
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
    a.emit(padda(open, waits));
    a.emit(st(open, times, word(timing::OPEN)));
    a.emit(acquire(lock(lock::W_FULL), MINUS_ONE));
    charge(a);
    a.emit(padda(open, -waits));
    a.emit(st(open, times, word(timing::OPEN)));
    restore(a);
    a.emit(ret());
}

/// A core's program, with the addresses of its routines.
pub struct Core {
    pub code: Vec<u8>,
    /// The program of partners, see [`partner`].
    pub partner: Vec<u8>,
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
// Arguments and results of routines, which take two values at a time:
// `D = f(A, B)` and `D2 = f(A2, B2)`. They keep `Bm(8)` and `Bm(9)`.
const A: Reg = Bm(0);
const B: Reg = Bm(1);
const D: Reg = Bm(2);
const A2: Reg = Bm(3);
const B2: Reg = Bm(4);
const D2: Reg = Bm(5);
/// Registers of the two values of routines.
const CHAINS: [math::Chain; 2] = [
    math::Chain {
        left: Left([X(0), X(1), X(2)]),
        right: Right([X(3), X(4)]),
        accs: [Bm(11), Bm(12), Bm(6), Bm(10), Bm(13)],
    },
    math::Chain {
        left: Left([X(5), X(6), X(7)]),
        right: Right([X(8), X(9)]),
        accs: [Bm(15), Bm(16), Bm(7), Bm(14), Bm(17)],
    },
];
/// With `bf16` operands, the multiplier configuration of `MODE_ACC` takes a
/// 4 x 8 matrix times an 8 x 4 one, each row by row.
const MODE_MATRIX: Reg = MODE_ACC;

pub(super) fn lock(id: u8) -> u8 {
    CORE_LOCAL_LOCKS + id
}

/// An address of core memory, as the core sees it.
pub fn local(address: u32) -> u32 {
    CORE_LOCAL_MEMORY + address
}

/// Where the output of a matrix product of rows of `tokens` goes in core
/// memory, with `columns` in each: past their parts, and the input buffers.
/// Tokens past two go four at a time, the last maybe in part.
pub fn output_address(columns: usize, tokens: usize) -> Option<u32> {
    let padded = if tokens <= 2 {
        tokens
    } else {
        tokens.next_multiple_of(4)
    };
    let end = (memory::IN[0] as usize + padded * columns * 4).next_multiple_of(64);
    (padded <= MAX_TOKENS).then(|| end.max(memory::Y as usize) as u32)
}

/// Where the output of a GEMM goes in core memory, if its products fit:
/// for `tokens` and units of `blocks` blocks of rows. With a `residual`,
/// streamed in whole chunks, it goes past the products, the rows of tokens
/// after each other. Without, each unit's goes over its last block, so the
/// units of a token are the tokens of its blocks apart.
pub fn gemm_output(
    shape: GemmShape,
    tokens: usize,
    units: usize,
    blocks: usize,
    residual: bool,
) -> Option<u32> {
    let block = tokens * BLOCK * 4;
    let products = memory::ACCS as usize + units * blocks * block * shape.spread;
    let (out, end) = match residual {
        true => (
            products,
            products + (units * block).next_multiple_of(CHUNK_BYTES),
        ),
        false => (memory::ACCS as usize + (blocks - 1) * block, products),
    };
    let fits = tokens <= shape.tokens() && end <= memory::PARTS as usize;
    // Scales of `int8` rows take a chunk at most.
    (fits && units * blocks <= SCALED_BLOCKS).then_some(out as u32)
}

/// The address in core memory of byte `offset` of input buffer `index`, for
/// commands.
pub fn input_address(index: usize, offset: usize) -> u32 {
    assert!(offset < MAX_INPUT * 4);
    local(memory::IN[index]) + offset as u32
}

/// The program, for the settings of a session, the cores' architecture and
/// the kernels it takes: bit `id` for each command that the session sends,
/// that of [`command::ROPE`] for ropes in products too, [`Q4_KERNEL`] for
/// products of 4-bit rows, and [`PAIRED_KERNEL`] for full attention of
/// cores too. Not all kernels fit together: see [`fits`].
pub fn program(desc: &SessionDesc, arch: Arch, kernels: u32) -> Core {
    if arch == Arch::Aie2p {
        return super::core2p::program(desc, kernels);
    }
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

/// Whether the programs of cores of `arch` and their partners fit, for the
/// settings of a session and the kernels it takes.
pub fn fits(desc: &SessionDesc, arch: Arch, kernels: u32) -> bool {
    let size = |partner| match arch {
        Arch::Aie2 => build(desc, partner, kernels).0.len(),
        Arch::Aie2p => super::core2p::build(desc, partner, kernels).0.len(),
    };
    size(false) <= MAX_CODE && size(true) <= MAX_CODE
}

/// Where programs keep their routines: first, whatever kernels follow.
pub fn routines(desc: &SessionDesc, arch: Arch) -> [u32; ROUTINES] {
    program(desc, arch, 0).routines
}

/// The program of cores, or with `partner`, of their partners, and the
/// addresses of its routines. A partner shares the stream of a core,
/// broadcast: it takes the second half of the tokens of each GEMM, and
/// drops the chunks of other commands, which the low half of their first
/// word counts, below the kernel.
fn build(desc: &SessionDesc, partner: bool, kernels: u32) -> (Vec<u8>, [u32; ROUTINES]) {
    let mut assembler = Assembler::default();
    let routines = [(); ROUTINES].map(|_| assembler.label());
    let normalize_rows = assembler.label();
    let counted = (desc.timing && !partner).then(|| Marks {
        open: assembler.label(),
        acquire: assembler.label(),
    });
    let ropes = kernels >> command::ROPE & 1 != 0 && !partner;
    let rope_rows = ropes.then(|| assembler.label());
    let mut a = Coder {
        assembler,
        marks: counted,
        routines,
        normalize: normalize_rows,
        rope: rope_rows,
        parts: if desc.bf16_activations { 1 } else { 2 },
        partner,
    };
    let start = a.label();
    a.emit(jump(start));
    let label = |r: Routine| routines[r as usize];
    let [c0, c1] = CHAINS;
    a.bind(label(Routine::Identity));
    copy_acc(&mut a, D, B);
    copy_acc(&mut a, D2, B2);
    a.emit(ret());
    a.bind(label(Routine::Add));
    a.emit(vadd(D, A, B, MODE_ACC));
    a.emit(vadd(D2, A2, B2, MODE_ACC));
    a.emit(ret());
    // Silu of `B` is that of `A` by 1.
    a.bind(label(Routine::Silu));
    for [x, by] in [[A, B], [A2, B2]] {
        copy_acc(&mut a, x, by);
        math::load_acc(&mut a, ENV, by, math::ONE);
    }
    a.bind(label(Routine::SiluMul));
    silu(&mut a);
    a.bind(label(Routine::Mul));
    math::multiplies(&mut a, ENV, &[(c0, D, A, B), (c1, D2, A2, B2)]);
    a.emit(ret());
    a.bind(start);
    a.emit(mova(R(6), ROUND_TO_EVEN));
    a.emit(mov_rounding(R(6)));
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
    if a.marks.is_some() {
        let times = P(1);
        a.emit(movxm(times, local(memory::TIMES)));
        for i in 0..timing::LAST.div_ceil(8) {
            a.emit(vst(low(ZEROS), times, 32 * i as i32));
        }
        a.emit(movxm(R(28), local(memory::TIMES) + 4 * timing::IDLE as u32));
        a.emit(st(R(28), times, 4 * timing::OPEN as i32));
        a.emit(mov_cycles(R(28)));
        a.emit(st(R(28), times, 4 * timing::LAST as i32));
    }
    // Take a command, with what it takes, and its kernel, above the chunks
    // that partners drop.
    let top = a.label();
    a.bind(top);
    let (kernel, test, low_half) = (R(19), R(20), R(6));
    for _ in 0..PACKETS {
        a.emit(acquire(lock(lock::IN_FULL), MINUS_ONE));
    }
    open(&mut a, timing::OTHER);
    a.emit(lda(kernel, COMMAND_POINTER, 0));
    a.emit(lshl(kernel, kernel, SHIFT_HALF));
    let chunks_to_drop = |a: &mut Coder| {
        a.emit(lda(low_half, COMMAND_POINTER, 0));
        a.emit(mova(test, 16));
        a.emit(lshl(low_half, low_half, test));
        a.emit(lshl(low_half, low_half, SHIFT_HALF));
    };
    // Partners take attention. Tasks with no chunks to drop are those a
    // core and its partner share: GEMMs, which partners check for, and full
    // attention, which cores do. Both drop the chunks of the rest.
    type Kernel = fn(&mut Coder);
    let all: &[(u32, Kernel)] = match (partner, desc.bf16_activations) {
        (false, false) => &[
            (command::MATRIX, matrix),
            (command::GEMM, gemm),
            (command::MAP, map),
            (command::RMS_NORM, rms_norm),
            (command::LAYER_NORM, layer_norm),
            (command::ROPE, rope),
            (command::LOAD, load_values),
            (command::TIMES, times),
        ],
        (false, true) => &[
            (command::MATRIX, matrix),
            (command::GEMM, gemm),
            (command::FULL_ATTENTION, full_attention),
            (command::MAP, map),
            (command::RMS_NORM, rms_norm),
            (command::LAYER_NORM, layer_norm),
            (command::ROPE, rope),
            (command::LOAD, load_values),
            (command::TIMES, times),
        ],
        (true, false) => &[(command::ATTENTION, attention), (command::GEMM, gemm)],
        (true, true) => &[
            (command::ATTENTION, attention),
            (command::FULL_ATTENTION, full_attention),
            (command::GEMM, gemm),
        ],
    };
    let paired = kernels >> PAIRED_KERNEL & 1 != 0;
    let taken = |&(id, _): &(u32, Kernel)| {
        kernels >> id & 1 != 0 && (partner || paired || id != command::FULL_ATTENTION)
    };
    let kernels: Vec<_> = all.iter().copied().filter(taken).collect();
    let (labels, finish, drops) = (
        kernels.iter().map(|_| a.label()).collect::<Vec<_>>(),
        a.label(),
        a.label(),
    );
    for (&(id, _), &label) in kernels.iter().zip(&labels) {
        let shared = match partner {
            true => command::GEMM,
            false => command::FULL_ATTENTION,
        };
        if id == shared {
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
    // Partners take neither: none of their kernels calls them.
    a.bind(normalize_rows);
    if !partner {
        normalize(&mut a);
    }
    a.emit(ret());
    if let Some(rope_rows) = a.rope {
        a.bind(rope_rows);
        rope_heads(&mut a);
        a.emit(ret());
    }

    if let Some(routines) = a.marks {
        marks(&mut a, routines);
    }
    let code = a.assembler.finish();
    let routines = routines.map(|label| code.address(label));
    (code.bytes, routines)
}

/// Drops `chunks` chunks of input, at least one.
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

/// Runs `body` on the chunks of the core's half of twice `chunks` chunks of
/// input, `p` pointing at each: the first half, or a partner's the second.
/// It drops the others.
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

/// `A = silu(A)` and `A2 = silu(A2)`, with `silu(x) = x / (1 + exp(-x))`.
fn silu(a: &mut Coder) {
    let [c0, c1] = CHAINS;
    let k = Right([c0.right.0[1], c1.right.0[1]]);
    math::exps(a, ENV, &[(c0, D, A), (c1, D2, A2)], true, k, c0.accs[4]);
    for (chain, d) in [(c0, D), (c1, D2)] {
        math::load_acc(a, ENV, chain.accs[4], math::ONE);
        a.emit(vadd(d, d, chain.accs[4], MODE_ACC));
    }
    let [s0, s1] = CHAINS.map(|chain| chain.accs[2]);
    math::reciprocals(a, ENV, &[(c0, s0, D), (c1, s1, D2)]);
    math::multiplies(a, ENV, &[(c0, A, A, s0), (c1, A2, A2, s1)]);
}

fn copy_acc(a: &mut Coder, d: Reg, s: Reg) {
    a.emit(vmov_x(X(10), s));
    a.emit(vmov_x(d, X(10)));
}

/// Runs `body` on each of `chunks` chunks of input, which must not be zero,
/// `p` pointing at it.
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

/// Takes `NEXT` to the next buffer of the ring: its offset in the ring is
/// the low bits.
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

/// Runs `body` on `chunks` chunks of input two at a time, `p` and `q`
/// pointing at them, and on the last alone, at both, if their count is odd.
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

/// Runs `body` `count` times, which must not be zero.
fn repeat(a: &mut Coder, count: Reg, body: impl FnOnce(&mut Coder)) {
    let top = a.label();
    a.bind(top);
    body(a);
    a.emit(add_imm(count, count, -1));
    a.emit(jnz(count, top));
}

/// Copies `chunks` chunks of input to `address`.
fn copy_input(a: &mut Coder, chunks: Reg, address: u32) {
    a.emit(movxm(P(3), local(address)));
    copy_chunks(a, chunks, [P(0), P(3)], R(7));
}

/// Copies `chunks` chunks of input to where `target` points, with the
/// registers it takes.
fn copy_chunks(a: &mut Coder, chunks: Reg, pointers: [Reg; 2], count: Reg) {
    each_chunk(a, chunks, pointers[0], |a| copy_chunk(a, pointers, count));
}

/// Copies a chunk from where `source` points to where `target` points.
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

fn halves(reg: Reg) -> [Reg; 2] {
    let Bm(n) = reg else { unreachable!() };
    [Am(2 * n), Am(2 * n + 1)]
}

fn load(a: &mut Coder, d: Reg, p: Reg) {
    load_at(a, d, p, 0);
    a.emit(padda(p, 64));
}

fn load_at(a: &mut Coder, d: Reg, p: Reg, offset: i32) {
    let [low, high] = halves(d);
    a.emit(vlda_acc(low, p, offset));
    a.emit(vlda_acc(high, p, offset + 32));
}

fn store(a: &mut Coder, s: Reg, p: Reg) {
    store_at(a, s, p, 0);
    a.emit(padds(p, 64));
}

fn store_at(a: &mut Coder, s: Reg, p: Reg, offset: i32) {
    let [low, high] = halves(s);
    a.emit(vst_acc(low, p, offset));
    a.emit(vst_acc(high, p, offset + 32));
}

/// `d` = command word `index`.
fn param(a: &mut Coder, d: Reg, index: i32) {
    a.emit(lda(d, COMMAND_POINTER, 4 * index));
}

/// `y = f(a, b)`, 16 lanes at a time.
fn map(a: &mut Coder) {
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
fn load_values(a: &mut Coder) {
    let chunks = R(6);
    param(a, chunks, 1);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    copy_input(a, chunks, memory::Y);
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// [`memory::TIMES`] as output.
fn times(a: &mut Coder) {
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// `x / sqrt(mean(x^2) + eps) * w`, for one row, into `memory::Y`.
fn rms_norm(a: &mut Coder) {
    let [x, y, vectors, settings, weights] = NORMALIZE;
    let weight_chunks = R(9);
    param(a, x, 1);
    param(a, weight_chunks, 2);
    param(a, vectors, 3);
    copy_input(a, weight_chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(movxm(y, local(memory::Y)));
    a.emit(movxm(weights, local(memory::X)));
    a.emit(mov(settings, COMMAND_POINTER));
    a.emit(padda(settings, 16));
    let normalize = a.normalize;
    a.emit(call_label(normalize));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Arguments of [`normalize`]: where the rows are, where they go, the
/// vectors in a row, the settings of the norm, and where its weights are.
const NORMALIZE: [Reg; 5] = [R(18), R(13), R(8), P(3), P(4)];

/// `vectors` of 16 values of `x` at the address in `at`, divided by their
/// root mean square and scaled by `w` in `bf16` at the address in `base`,
/// to the address in `out`. The scale and `eps / 2` are the words
/// `settings` points to. A subroutine, with the registers of [`NORMALIZE`].
fn normalize(a: &mut Coder) {
    let [at, out, vectors, settings, base] = NORMALIZE;
    let (scalar, odd, count) = (R(10), R(11), R(12));
    let (first, weights, y) = (P(1), P(2), P(5));
    let (x, sum, t, u) = (Bm(0), Bm(1), Bm(2), Bm(3));
    let (left, right) = (Left([X(0), X(1), X(2)]), Right([X(3), X(4)]));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
    a.emit(mov(first, at));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        load(a, x, first);
        math::square(a, ENV, sum, Some(sum), x);
    });
    math::sum_lanes(a, ENV, t, sum, scalar);
    half_mean_square(a, sum, t, settings, [scalar, odd]);
    math::reciprocal_sqrt(a, ENV, t, sum, [scalar, odd]);
    math::split_right(a, ENV, t, right);
    // x / sqrt(..) * w, 16 weights at a time.
    let (pair, single) = (X(8), X(9));
    a.emit(mov(first, at));
    a.emit(mov(y, out));
    a.emit(mov(weights, base));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        load(a, x, first);
        math::split_left(a, ENV, x, left);
        math::product(a, ENV, u, None, left, right);
        a.emit(vlda(low(pair), weights, 0));
        a.emit(padda(weights, 32));
        a.emit(vmov(high(pair), low(pair)));
        a.emit(vmov(low(single), low(pair)));
        a.emit(vmov(high(single), low(ZEROS)));
        math::scale(a, ENV, sum, u, pair, single);
        store(a, sum, y);
    });
}

/// `h = (mean + eps) / 2` of each lane, for the sums of squares in `sums`,
/// by the settings of a norm that `settings` points to: `1 / sqrt(2 h)` is
/// the norm's scale. It takes `X(0)` to `X(4)`, `X(10)`, `Bm(3)` and the
/// scratch of [`math`].
fn half_mean_square(a: &mut Coder, h: Reg, sums: Reg, settings: Reg, [scalar, odd]: [Reg; 2]) {
    let (left, right) = (Left([X(0), X(1), X(2)]), Right([X(3), X(4)]));
    let u = Bm(3);
    let [b1, b3] = right.0;
    a.emit(lda(scalar, settings, 0));
    a.emit(lshl(odd, scalar, SHIFT_HALF));
    a.emit(vbcst16(b1, scalar));
    a.emit(vbcst16(b3, odd));
    a.emit(vmov(high(b1), low(b3)));
    a.emit(lda(scalar, settings, 4));
    a.emit(vbcst16(b3, scalar));
    a.emit(vmov(high(b3), low(b1)));
    a.emit(lda(scalar, settings, 8));
    a.emit(vbcst32(X(10), scalar));
    a.emit(vmov_x(u, X(10)));
    math::split_left(a, ENV, sums, left);
    math::product(a, ENV, h, Some(u), left, right);
}

/// See [`command::LAYER_NORM`]: `x` less its mean, through [`normalize`]
/// by the high `bf16` parts of `w` and again by the low ones, in place,
/// which add up with `b`.
fn layer_norm(a: &mut Coder) {
    let [x, out, vectors, settings, base] = NORMALIZE;
    let (chunks, count, scalar, odd) = (R(9), R(12), R(10), R(11));
    let (first, weights, high_parts, low_parts, y) = (P(1), P(2), P(0), P(4), P(5));
    let (v, sum, t, mean) = (Bm(0), Bm(1), Bm(2), Bm(4));
    let parts = [low(X(0)), low(X(1)), low(X(2))];
    param(a, x, 1);
    param(a, chunks, 2);
    param(a, vectors, 3);
    copy_input(a, chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    // The mean, by settings with no `eps`.
    a.emit(mov(settings, COMMAND_POINTER));
    a.emit(padda(settings, 4 * layer::SETTINGS));
    a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
    a.emit(mov(first, x));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        load(a, v, first);
        a.emit(vadd(sum, sum, v, MODE_ACC));
    });
    math::sum_lanes(a, ENV, t, sum, scalar);
    half_mean_square(a, sum, t, settings, [scalar, odd]);
    a.emit(vadd(mean, sum, sum, MODE_ACC));
    // `x` less it, and the parts of `w`.
    a.emit(mov(first, x));
    a.emit(mov(y, x));
    a.emit(movxm(weights, local(memory::X)));
    a.emit(movxm(high_parts, local(memory::TILES)));
    a.emit(movxm(low_parts, local(memory::TILES) + layer::LOW_PARTS));
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        load(a, v, first);
        a.emit(vsub(v, v, mean, MODE_ACC));
        store(a, v, y);
        load(a, v, weights);
        math::parts(a, ENV, v, parts, [sum, t]);
        a.emit(vst(parts[0], high_parts, 0));
        a.emit(padda(high_parts, 32));
        a.emit(vst(parts[1], low_parts, 0));
        a.emit(padda(low_parts, 32));
    });
    a.emit(padda(settings, 12));
    let normalize = a.normalize;
    a.emit(movxm(out, local(memory::Y)));
    a.emit(movxm(base, local(memory::TILES)));
    a.emit(call_label(normalize));
    a.emit(mov(out, x));
    a.emit(movxm(base, local(memory::TILES) + layer::LOW_PARTS));
    a.emit(call_label(normalize));
    // Both, and `b`.
    a.emit(mov(first, x));
    a.emit(movxm(y, local(memory::Y)));
    a.emit(movxm(high_parts, local(memory::Y)));
    param(a, weights, layer::BIASES);
    a.emit(mov(count, vectors));
    repeat(a, count, |a| {
        load(a, v, first);
        load(a, sum, high_parts);
        a.emit(vadd(sum, sum, v, MODE_ACC));
        load(a, v, weights);
        a.emit(vadd(sum, sum, v, MODE_ACC));
        store(a, sum, y);
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Words of a [layer norm](command::LAYER_NORM).
pub mod layer {
    /// Where the settings of the mean go, then those of the norm, each as
    /// for [`RMS_NORM`](super::command::RMS_NORM): the mean's with no `eps`.
    pub const SETTINGS: i32 = 4;
    /// The address of `b`.
    pub const BIASES: i32 = 10;
    /// Bytes from the high parts of `w` to the low ones, in `memory::TILES`.
    pub const LOW_PARTS: u32 = 1024;
}

/// See [`command::MATRIX`].
fn matrix(a: &mut Coder) {
    // The input, in the order it streams: the weights of a norm, `x` and the
    // residual, each if streamed.
    let chunks = R(6);
    open(a, timing::MATRIX);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    for (word, address) in [(4, Some(memory::X)), (13, Some(memory::IN[0])), (14, None)] {
        let skip = a.label();
        param(a, chunks, word);
        a.emit(jz(chunks, skip));
        match address {
            Some(address) => a.emit(movxm(P(3), local(address))),
            None => a.emit(lda(P(3), COMMAND_POINTER, 4 * matrix::A)),
        }
        copy_chunks(a, chunks, [P(0), P(3)], R(7));
        a.bind(skip);
    }

    // Rows of tokens, normalized in place, then split.
    let [at, out, vectors, settings, weights] = NORMALIZE;
    let (tokens, row, scalar) = (R(16), R(20), R(9));
    param(a, vectors, 2);
    a.emit(mova(scalar, 6));
    a.emit(lshl(row, vectors, scalar));
    let normalized = a.label();
    param(a, chunks, 4);
    a.emit(jz(chunks, normalized));
    param(a, tokens, 3);
    a.emit(movxm(at, local(memory::IN[0])));
    a.emit(mov(settings, COMMAND_POINTER));
    a.emit(padda(settings, 20));
    a.emit(movxm(weights, local(memory::X)));
    let normalize = a.normalize;
    repeat(a, tokens, |a| {
        a.emit(mov(out, at));
        a.emit(call_label(normalize));
        a.emit(add(at, at, row));
    });
    a.bind(normalized);
    split(a);

    // The pair of tokens has its products in registers. With one token, the
    // pair takes it twice.
    let (out, rows_a, units, blocks) = (R(13), R(14), R(15), R(16));
    let (stride, second) = (R(22), R(24));
    param(a, tokens, 3);
    a.emit(mova(second, 0));
    let single = a.label();
    a.emit(add_imm(scalar, tokens, -1));
    a.emit(jz(scalar, single));
    a.emit(mov(second, row));
    a.bind(single);

    // Units of blocks of rows.
    a.emit(lda(out, COMMAND_POINTER, 60));
    param(a, rows_a, matrix::A);
    param(a, units, 10);
    a.emit(mova(scalar, 6));
    a.emit(lshl(stride, units, scalar));
    a.emit(mova(R(28), 0));
    repeat(a, units, |a| {
        param(a, blocks, 11);
        repeat(a, blocks, |a| {
            let (int8, bf16, done) = (R(12), a.label(), a.label());
            param(a, int8, matrix::FLAGS);
            a.emit(mova(scalar, 31));
            a.emit(lshl(int8, int8, scalar));
            a.emit(jz(int8, bf16));
            products(a, true);
            a.emit(jump(done));
            a.bind(bf16);
            products(a, false);
            a.bind(done);
            rows(a);
        });
        a.emit(mova(scalar, 64));
        a.emit(add(out, out, scalar));
        a.emit(add(rows_a, rows_a, scalar));
    });
    // Heads of 64 rows of the output by the table at the rows of `A`.
    let Some(rope) = a.rope else {
        a.emit(release(lock(lock::Y_FULL), ONE));
        return;
    };
    let plain = a.label();
    let flags = R(12);
    param(a, flags, matrix::FLAGS);
    a.emit(mova(scalar, -1));
    a.emit(lshl(flags, flags, scalar));
    a.emit(jz(flags, plain));
    let [heads, table, vectors, half] = ROPE;
    param(a, heads, 10);
    a.emit(mova(scalar, -2));
    a.emit(lshl(heads, heads, scalar));
    a.emit(mova(half, 128));
    a.emit(mova(vectors, 2));
    a.emit(lda(P(1), COMMAND_POINTER, 60));
    a.emit(mov(P(5), P(1)));
    a.emit(lda(table, COMMAND_POINTER, 4 * matrix::A));
    a.emit(call_label(rope));
    a.bind(plain);
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Words of a [`MATRIX`](command::MATRIX) command.
pub mod matrix {
    /// The rows of `A`, where the residual streams.
    pub const A: i32 = 9;
    pub const FLAGS: i32 = 12;
    /// Flags: the weights are `int8`.
    pub const INT8: u32 = 1;
    /// Flags: heads of 64 rows of the output go by the rope of the table
    /// that streams as the residual, angles of 32 values then their sines,
    /// to [`TABLE`].
    pub const ROPE: u32 = 2;
    /// Flags: the weights are 4-bit, on AIE2P. The highest flag, so that
    /// shifting the flags past the others tests it.
    pub const Q4: u32 = 4;
    /// Where the table of a rope goes: past the weights of a norm.
    pub const TABLE: u32 = super::memory::TILES - super::CHUNK_BYTES as u32;
}

/// See [`command::GEMM`].
fn gemm(a: &mut Coder) {
    let (chunks, steps, count) = (R(6), R(8), R(9));
    open(a, timing::OUTPUT);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    open(a, timing::GEMM);
    // The weights of the norm: of 16 steps a chunk.
    let (plain, residual) = (a.label(), a.label());
    let steps_a_chunk = CHUNK_BYTES / (2 * CHUNK);
    param(a, chunks, NORM);
    a.emit(jz(chunks, plain));
    param(a, chunks, 1);
    a.emit(add_imm(chunks, chunks, steps_a_chunk as i32 - 1));
    a.emit(mova(R(7), -(steps_a_chunk.trailing_zeros() as i32)));
    a.emit(lshl(chunks, chunks, R(7)));
    copy_input(a, chunks, memory::X);
    a.bind(plain);
    let unbiased = a.label();
    gemm_bias(a, chunks, R(7));
    a.emit(jz(chunks, unbiased));
    copy_input(a, chunks, memory::X);
    a.bind(unbiased);
    param(a, chunks, 10);
    a.emit(jz(chunks, residual));
    a.emit(lda(P(3), COMMAND_POINTER, 4 * 11));
    each_own_chunk(a, chunks, P(0), |a| copy_chunk(a, [P(0), P(3)], R(7)));
    a.bind(residual);
    // The products, and the squares of each token.
    let tiles = P(2);
    a.emit(movxm(tiles, local(memory::ACCS)));
    gemm_tiles(a, count, R(7));
    let zero = |a: &mut Coder| {
        for i in 0..8 {
            a.emit(vst([low(ZEROS), high(ZEROS)][i % 2], tiles, 32 * i as i32));
        }
        a.emit(padds(tiles, 256));
    };
    repeat(a, count, zero);
    a.emit(movxm(tiles, local(memory::TILES)));
    param(a, count, 2);
    repeat(a, count, zero);
    let total = R(13);
    param(a, steps, 1);
    a.emit(mov(total, steps));
    repeat(a, steps, |a| {
        open(a, timing::PARTS);
        gemm_parts(a);
        open(a, timing::SCALES);
        // Every step has the scales, which the first takes.
        let (scaled, again) = (a.label(), a.label());
        param(a, chunks, 9);
        a.emit(jz(chunks, scaled));
        a.emit(sub(R(7), steps, total));
        a.emit(jnz(R(7), again));
        a.emit(movxm(P(3), local(memory::SCALES)));
        copy_chunks(a, chunks, [P(0), P(3)], R(7));
        a.emit(jump(scaled));
        a.bind(again);
        each_chunk(a, chunks, P(0), |_| {});
        a.bind(scaled);
        open(a, timing::PRODUCTS);
        gemm_products(a);
    });
    open(a, timing::ROWS);
    let plain = a.label();
    param(a, count, NORM);
    a.emit(jz(count, plain));
    gemm_norm(a);
    a.bind(plain);
    // The products took it.
    a.emit(vbcst16(ZEROS, ZERO));
    gemm_rows(a);
    a.emit(release(lock(lock::Y_FULL), ONE));
    // The output may be where the next packets land: they wait for it to go.
    open(a, timing::OUTPUT);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(release(lock(lock::Y_FREE), ONE));
}

/// The first of the words of the settings of a GEMM's norm.
const NORM: i32 = 12;

/// `chunks` of a GEMM's bias, through `scalar`.
fn gemm_bias(a: &mut Coder, chunks: Reg, scalar: Reg) {
    param(a, chunks, gemm::FLAGS);
    a.emit(mova(scalar, -gemm::BIAS_SHIFT));
    a.emit(lshl(chunks, chunks, scalar));
}

/// `count` = blocks of a GEMM times its tokens / 4, through `scalar`.
fn gemm_tiles(a: &mut Coder, count: Reg, scalar: Reg) {
    let quads = R(26);
    param(a, scalar, 4);
    param(a, quads, 2);
    a.emit(mova(count, 0));
    repeat(a, scalar, |a| a.emit(add(count, count, quads)));
}

/// A chunk of 8 tokens of a step of `x`, at `P(0)`, by the weights of the
/// norm in place, 16 columns at a time by `[w|w]` in `weights`. The squares
/// of each token add to its 16 lanes at `P(3)`, which moves past them. Of
/// two parts each, `h + m`: `x w = [h|m] [w|w]` and `x^2 = [h|m] [h|m] +
/// [h|m] [m|h]`. Of 4 tokens at a time, read and written through pointers
/// of their own, for the chains to overlap.
fn gemm_norm_chunk(a: &mut Coder, weights: [Reg; 2]) {
    let (x_in, x, sums_in, sums, count) = (P(2), P(5), P(4), P(3), R(16));
    let row = (4 * CHUNK) as i32;
    let tokens = 4;
    a.emit(mov(x_in, P(0)));
    a.emit(mov(x, P(0)));
    a.emit(mova(count, CHUNK_BYTES as i32 / row / tokens));
    repeat(a, count, |a| {
        a.emit(mov(sums_in, sums));
        let parts = [X(0), X(2), X(4), X(6), X(9)];
        let masks = [X(1), X(3), X(5), X(7), X(11)];
        for t in 0..tokens {
            let total = Bm(12 + (t % 6) as u8);
            load_at(a, total, sums_in, 64 * t);
            for half in 0..2 {
                let n = (2 * t + half) as usize;
                let (v, f) = (Bm(2 * (n % 6) as u8), Bm(2 * (n % 6) as u8 + 1));
                let (hm, mh) = (parts[n % 5], masks[n % 5]);
                let offset = row * t + 64 * half;
                load_at(a, v, x_in, offset);
                a.emit(vconv_bf16(low(hm), v));
                a.emit(vconv_f32(f, low(hm)));
                a.emit(vsub(f, v, f, MODE_ACC));
                a.emit(vconv_bf16(high(hm), f));
                a.emit(vmov(low(mh), high(hm)));
                a.emit(vmov(high(mh), low(hm)));
                a.emit(vmac(total, total, hm, hm, MODE_BF16));
                a.emit(vmac(total, total, hm, mh, MODE_BF16));
                a.emit(vmul(v, hm, weights[half as usize], MODE_BF16));
                store_at(a, v, x, offset);
            }
            store_at(a, total, sums, 64 * t);
        }
        a.emit(padda(x_in, row * tokens));
        a.emit(padds(x, row * tokens));
        a.emit(padds(sums, 64 * tokens));
    });
}

/// The products of the tokens of a GEMM by `1 / rms` of each: of 4 tokens
/// at a time, as [`memory::ACCS`] has them, 4 lanes each.
fn gemm_norm(a: &mut Coder) {
    // The lanes of the squares of each token at `memory::TILES` add up in
    // pairs, by halves of vectors, in place: 16 tokens to a vector, a lane
    // each, in order.
    let (from, to, settings) = (P(2), P(3), P(5));
    let (levels, count, pairs) = (R(12), R(13), R(14));
    let (even, odd) = (R(10), R(11));
    a.emit(mova(even, shuffle::EVEN_32));
    a.emit(mova(odd, shuffle::ODD_32));
    param(a, pairs, 2);
    a.emit(lshl(pairs, pairs, ONE));
    a.emit(mova(levels, 4));
    repeat(a, levels, |a| {
        a.emit(movxm(from, local(memory::TILES)));
        a.emit(mov(to, from));
        a.emit(mov(count, pairs));
        repeat(a, count, |a| {
            for (i, x) in [X(0), X(1)].into_iter().enumerate() {
                a.emit(vlda(low(x), from, 64 * i as i32));
                a.emit(vlda(high(x), from, 64 * i as i32 + 32));
            }
            a.emit(padda(from, 128));
            a.emit(vshuffle(X(2), X(0), X(1), even));
            a.emit(vshuffle(X(3), X(0), X(1), odd));
            a.emit(vmov_x(Bm(0), X(2)));
            a.emit(vmov_x(Bm(1), X(3)));
            a.emit(vadd(Bm(0), Bm(0), Bm(1), MODE_ACC));
            store(a, Bm(0), to);
        });
        a.emit(lshl(pairs, pairs, MINUS_ONE));
    });

    // `1 / rms` of 16 tokens at a time, then 4 lanes of each for 4 tokens
    // at a time, past them.
    let (scalar, odd, zip_low, zip_high) = (R(10), R(11), R(14), R(15));
    let (sums, h, scale) = (Bm(1), Bm(2), Bm(4));
    a.emit(mova(zip_low, shuffle::ZIP_32_LOW));
    a.emit(mova(zip_high, shuffle::ZIP_32_HIGH));
    a.emit(mov(settings, COMMAND_POINTER));
    a.emit(padda(settings, 4 * NORM));
    a.emit(movxm(from, local(memory::TILES)));
    a.emit(movxm(to, local(memory::TILES) + QUADS));
    param(a, count, 2);
    a.emit(mova(scalar, -2));
    a.emit(lshl(count, count, scalar));
    repeat(a, count, |a| {
        load(a, sums, from);
        half_mean_square(a, h, sums, settings, [scalar, odd]);
        math::reciprocal_sqrt_lanes(a, ENV, scale, h, [scalar, odd], P(4));
        a.emit(vmov_x(X(8), scale));
        a.emit(vshuffle(X(9), X(8), X(8), zip_low));
        a.emit(vshuffle(X(10), X(8), X(8), zip_high));
        for (j, (pairs, zip)) in [
            (X(9), zip_low),
            (X(9), zip_high),
            (X(10), zip_low),
            (X(10), zip_high),
        ]
        .into_iter()
        .enumerate()
        {
            let quad = X(j as u8);
            a.emit(vshuffle(quad, pairs, pairs, zip));
            a.emit(vst(low(quad), to, 64 * j as i32));
            a.emit(vst(high(quad), to, 64 * j as i32 + 32));
        }
        a.emit(padds(to, 256));
    });

    // Tiles of each block and 4 tokens by the scales of the tokens, the
    // four of a block at once: of two parts `h + m` by three of the scale,
    // `[h|h] [s_h|s_m] + [m|h] [s_h|s_l]`.
    let (tiles, scales, blocks, quads) = (P(2), P(3), R(12), R(13));
    let scale = Bm(14);
    let [high_mid, high_low] = [X(10), X(11)];
    a.emit(movxm(tiles, local(memory::ACCS)));
    param(a, blocks, 4);
    repeat(a, blocks, |a| {
        a.emit(movxm(scales, local(memory::TILES) + QUADS));
        param(a, quads, 2);
        repeat(a, quads, |a| {
            let v = |j: u8| Bm(3 * j);
            for j in 0..4 {
                load_at(a, v(j), tiles, 64 * j as i32);
            }
            load(a, scale, scales);
            let parts = [low(high_mid), high(high_mid), high(high_low)];
            math::parts(a, ENV, scale, parts, [Bm(12), Bm(13)]);
            a.emit(vmov(low(high_low), low(high_mid)));
            for j in 0..4u8 {
                let (v, f, r) = (v(j), Bm(3 * j + 1), Bm(3 * j + 2));
                let (high_high, mid_high) = (X(2 * j), X(2 * j + 1));
                a.emit(vconv_bf16(low(high_high), v));
                a.emit(vconv_f32(f, low(high_high)));
                a.emit(vsub(r, v, f, MODE_ACC));
                a.emit(vconv_bf16(low(mid_high), r));
                a.emit(vmov(high(high_high), low(high_high)));
                a.emit(vmov(high(mid_high), low(high_high)));
                a.emit(vmul(v, high_high, high_mid, MODE_BF16));
                a.emit(vmac(v, v, mid_high, high_low, MODE_BF16));
            }
            for j in 0..4 {
                store_at(a, v(j), tiles, 64 * j as i32);
            }
            a.emit(padds(tiles, 256));
        });
    });
}

/// Where the scales of 4 tokens at a time of a GEMM's norm go, past the
/// squares of the tokens at [`memory::TILES`].
const QUADS: u32 = (PAIRED_TOKENS * 64 / 2) as u32;
const _: () =
    assert!(QUADS as usize + PAIRED_TOKENS * 16 <= (memory::W[0] - memory::TILES) as usize);

/// Splits a step of `x` into [`memory::PARTS`]: two tokens of 8 columns
/// make the lanes of an accumulator, and their high or low parts half of
/// the rows of a matrix operand. Rounded to `bf16`, the high parts alone.
fn gemm_parts(a: &mut Coder) {
    let chunks = R(6);
    let (x, parts) = (P(0), P(1));
    let row = (4 * CHUNK) as i32;
    a.emit(movxm(parts, local(memory::PARTS)));
    param(a, chunks, 3);
    let done = a.label();
    if a.parts == 1 {
        let (flags, split) = (R(14), a.label());
        param(a, flags, gemm::FLAGS);
        a.emit(mova(R(15), 31));
        a.emit(lshl(flags, flags, R(15)));
        a.emit(jz(flags, split));
        gemm_parts_bf16(a);
        a.emit(jump(done));
        a.bind(split);
    }
    // The weights of the norm for the step's columns, the step from the
    // steps left and in all that `gemm` counts, and the squares of each
    // token.
    let (normed, weights) = (R(16), P(2));
    let pairs = [X(8), X(10)];
    let plain = a.label();
    param(a, normed, NORM);
    a.emit(jz(normed, plain));
    a.emit(sub(normed, R(13), R(8)));
    a.emit(mova(R(17), (2 * CHUNK).trailing_zeros() as i32));
    a.emit(lshl(normed, normed, R(17)));
    a.emit(movxm(R(17), local(memory::X)));
    a.emit(add(normed, normed, R(17)));
    a.emit(mov(weights, normed));
    for (i, &pair) in pairs.iter().enumerate() {
        a.emit(vlda(low(pair), weights, 32 * i as i32));
        a.emit(vmov(high(pair), low(pair)));
    }
    a.emit(movxm(P(3), local(memory::TILES)));
    a.bind(plain);
    each_own_chunk(a, chunks, x, |a| {
        let plain = a.label();
        param(a, normed, NORM);
        a.emit(jz(normed, plain));
        gemm_norm_chunk(a, pairs);
        a.bind(plain);
        // Unrolled, for the quads to overlap each other and the next chunk.
        for quad in 0..CHUNK_BYTES as i32 / (4 * row) {
            // Groups of 8 columns in registers of their own, to overlap.
            for g in 0..CHUNK as u8 / 8 {
                let pairs = [Bm(2 + 4 * g), Bm(3 + 4 * g)];
                let (back, rest) = (Bm(4 + 4 * g), Bm(5 + 4 * g));
                let (high_parts, low_parts) = (X(2 * g), X(2 * g + 1));
                for (i, &pair) in pairs.iter().enumerate() {
                    let [first, second] = halves(pair);
                    let offset = 4 * row * quad + 2 * row * i as i32 + 32 * g as i32;
                    a.emit(vlda_acc(first, x, offset));
                    a.emit(vlda_acc(second, x, offset + row));
                }
                for (i, &pair) in pairs.iter().enumerate() {
                    let [high_part, low_part] =
                        [high_parts, low_parts].map(|p| [low(p), high(p)][i]);
                    a.emit(vconv_bf16(high_part, pair));
                    if a.parts == 2 {
                        a.emit(vconv_f32(back, high_part));
                        a.emit(vsub(rest, pair, back, MODE_ACC));
                        a.emit(vconv_bf16(low_part, rest));
                    }
                }
                let parts_of_x = [high_parts, low_parts];
                for (i, &part) in parts_of_x[..a.parts as usize].iter().enumerate() {
                    let offset = 128 * (CHUNK as i32 / 8) * quad + 128 * g as i32 + 64 * i as i32;
                    a.emit(vst(low(part), parts, offset));
                    a.emit(vst(high(part), parts, offset + 32));
                }
            }
        }
        a.emit(padds(parts, CHUNK_BYTES as i32));
    });
    a.bind(done);
}

/// A step of `x` in `bf16` into [`memory::PARTS`], as high parts: rows of
/// 32 columns, 16 tokens a chunk. Of four rows, two at a time, lanes of 128
/// bits in turn make two tokens of each 8 columns.
fn gemm_parts_bf16(a: &mut Coder) {
    let (chunks, low_mode, high_mode) = (R(6), R(14), R(15));
    let (x, parts) = (P(0), P(1));
    let row = (2 * CHUNK) as i32;
    a.emit(mova(low_mode, shuffle::ZIP_128_LOW));
    a.emit(mova(high_mode, shuffle::ZIP_128_HIGH));
    each_own_chunk(a, chunks, x, |a| {
        let quads = CHUNK_BYTES as i32 / (4 * row);
        for quad in 0..quads {
            let rows = [X(0), X(1), X(2), X(3)];
            for (t, &r) in rows.iter().enumerate() {
                let offset = 4 * row * quad + row * t as i32;
                a.emit(vlda(low(r), x, offset));
                a.emit(vlda(high(r), x, offset + 32));
            }
            // Of tokens 0 and 1, then 2 and 3: groups 0 and 1, then 2 and 3.
            let zips = [[X(4), X(5)], [X(6), X(7)]];
            for (pair, zip) in zips.iter().enumerate() {
                let (first, second) = (rows[2 * pair], rows[2 * pair + 1]);
                a.emit(vshuffle(zip[0], first, second, low_mode));
                a.emit(vshuffle(zip[1], first, second, high_mode));
            }
            // Store offsets take 10 bits, signed: two quads at a time.
            for (pair, zip) in zips.iter().enumerate() {
                for (k, &z) in zip.iter().enumerate() {
                    for (h, half) in [low(z), high(z)].into_iter().enumerate() {
                        let g = 2 * k + h;
                        let offset = 128 * (CHUNK as i32 / 8) * (quad % 2) + 128 * g as i32;
                        a.emit(vst(half, parts, offset + 32 * pair as i32));
                    }
                }
            }
            if quad % 2 == 1 {
                a.emit(padds(parts, 2 * 128 * (CHUNK as i32 / 8)));
            }
        }
    });
}

/// Products of a step: for each block and eight tokens, their tiles from
/// [`memory::ACCS`], all of the block's columns, and back. Weights of two
/// groups of 8 columns at a time, in `X(0)` to `X(7)`, the high or low
/// parts of the tokens in `X(8)` to `X(11)`.
fn gemm_products(a: &mut Coder) {
    let (chunks, fours, scalar) = (R(6), R(11), R(12));
    let (w, parts, far, tiles, walk) = (P(3), P(1), P(0), P(2), P(5));
    // Four quads at a time, by the same weights, and two at a time by
    // their parts.
    let accs: [[Reg; 4]; 4] = [
        [Bm(10), Bm(11), Bm(12), Bm(13)],
        [Bm(14), Bm(15), Bm(16), Bm(17)],
        [Bm(0), Bm(1), Bm(2), Bm(3)],
        [Bm(4), Bm(5), Bm(6), Bm(7)],
    ];
    a.emit(movxm(tiles, local(memory::ACCS)));
    param(a, chunks, 4);
    each_chunk(a, chunks, w, |a| {
        a.emit(movxm(parts, local(memory::PARTS)));
        param(a, fours, 2);
        a.emit(mova(scalar, -2));
        a.emit(lshl(fours, fours, scalar));
        repeat(a, fours, |a| {
            // Weights through the load B slot, in order. In the last phase
            // each quad ends first, for its tiles to go back while the
            // next ends.
            a.emit(mov(walk, w));
            a.emit(mov(far, parts));
            a.emit(padda(far, 1024));
            for half in 0..2 {
                for tile in 0..8 {
                    a.emit(vldb_post(low(X(tile)), walk, 32));
                    a.emit(vldb_post(high(X(tile)), walk, 32));
                }
                for part in 0..a.parts {
                    let last = half == 1 && part + 1 == a.parts;
                    for two in 0..2 {
                        for quad in 0..2 {
                            for g in 0..2 {
                                let x = X(8 + 2 * quad as u8 + g as u8);
                                let ptr = [parts, far][two];
                                let offset = 512 * quad + 256 * half + 128 * g + 64 * part;
                                a.emit(vlda(low(x), ptr, offset));
                                a.emit(vlda(high(x), ptr, offset + 32));
                            }
                        }
                        let order: [(usize, u8); 4] = match last {
                            false => [(0, 0), (1, 0), (0, 1), (1, 1)],
                            true => [(0, 0), (0, 1), (1, 0), (1, 1)],
                        };
                        // Each accumulator every fourth product at most, as
                        // the multiplier takes four cycles to add on.
                        for (quad, g) in order {
                            let at = 2 * two + quad;
                            // Tiles in as the first products take them.
                            if half + part == 0 && g == 0 {
                                for (j, &acc) in accs[at].iter().enumerate() {
                                    load_at(a, acc, tiles, 256 * at as i32 + 64 * j as i32);
                                }
                            }
                            for (j, &acc) in accs[at].iter().enumerate() {
                                let (x, w) = (X(8 + 2 * quad as u8 + g), X(4 * g + j as u8));
                                a.emit(vmac(acc, acc, x, w, MODE_MATRIX));
                            }
                            if last && g == 1 {
                                for (j, &acc) in accs[at].iter().enumerate() {
                                    store_at(a, acc, tiles, 256 * at as i32 + 64 * j as i32);
                                }
                            }
                        }
                    }
                }
            }
            a.emit(padds(tiles, 1024));
            a.emit(padda(parts, 1024));
            a.emit(padda(parts, 1024));
        });
    });
}

/// The products as rows of tokens, in place, then through the routine into
/// the output: `B` the last block of each unit, `A` the one before or the
/// residual's row, each by the scales of its rows if `int8`.
fn gemm_rows(a: &mut Coder) {
    let (count, tokens, scalar) = (R(9), R(10), R(11));
    let modes = [R(12), R(13), R(14), R(15)];
    let tiles = P(2);
    a.emit(movxm(tiles, local(memory::ACCS)));
    for (&mode, zip) in modes.iter().zip([
        shuffle::ZIP_128_LOW,
        shuffle::ZIP_128_HIGH,
        shuffle::ZIP_256_LOW,
        shuffle::ZIP_256_HIGH,
    ]) {
        a.emit(mova(mode, zip));
    }
    gemm_tiles(a, count, tokens);
    repeat(a, count, |a| {
        let t = [X(0), X(1), X(2), X(3)];
        for (j, &x) in t.iter().enumerate() {
            a.emit(vlda(low(x), tiles, 64 * j as i32));
            a.emit(vlda(high(x), tiles, 64 * j as i32 + 32));
        }
        for (d, [p, q], mode) in [
            (X(4), [t[0], t[1]], modes[0]),
            (X(5), [t[0], t[1]], modes[1]),
            (X(6), [t[2], t[3]], modes[0]),
            (X(7), [t[2], t[3]], modes[1]),
        ] {
            a.emit(vshuffle(d, p, q, mode));
        }
        for (d, [p, q], mode) in [
            (t[0], [X(4), X(6)], modes[2]),
            (t[1], [X(4), X(6)], modes[3]),
            (t[2], [X(5), X(7)], modes[2]),
            (t[3], [X(5), X(7)], modes[3]),
        ] {
            a.emit(vshuffle(d, p, q, mode));
        }
        for (j, &x) in t.iter().enumerate() {
            a.emit(vst(low(x), tiles, 64 * j as i32));
            a.emit(vst(high(x), tiles, 64 * j as i32 + 32));
        }
        a.emit(padds(tiles, 256));
    });

    // By unit, each token: addresses of `B`, `A`, the output and the
    // scales, and what they move by.
    let (b, scales) = (P(0), P(5));
    let [at, y, s_step, row] = [R(12), R(13), R(14), R(15)];
    let [b_unit, a_unit, y_unit, s_unit] = [R(16), R(18), R(19), R(20)];
    let [b_step, a_step, a_token, stride] = [R(22), R(23), R(24), R(25)];
    let [units, blocks, residual, int8, routine] = [R(28), R(29), R(30), R(31), R(7)];
    let y_step = R(6);
    let (scale_b, scale_a) = (Bm(8), Bm(9));
    // Scales of a unit split once, kept past the routine in memory.
    let (split, left, right) = (P(3), Left([X(0), X(1), X(2)]), Right([X(3), X(4)]));
    let scaled_by = |a: &mut Coder, v: Reg, offset: i32| {
        math::split_left(a, ENV, v, left);
        for (i, &r) in right.0.iter().enumerate() {
            a.emit(vlda(low(r), split, offset + 64 * i as i32));
            a.emit(vlda(high(r), split, offset + 64 * i as i32 + 32));
        }
        math::product(a, ENV, v, None, left, right);
    };
    a.emit(movxm(split, local(memory::TILES)));
    // Whether the output is in `bf16`.
    let narrow = R(8);
    if a.parts == 1 {
        param(a, narrow, gemm::FLAGS);
        for shift in [30, -31] {
            a.emit(mova(scalar, shift));
            a.emit(lshl(narrow, narrow, scalar));
        }
    }
    param(a, stride, 5);
    param(a, blocks, 6);
    param(a, residual, 10);
    param(a, int8, 9);
    param(a, routine, 8);
    // `B` is a block in, the last of the unit. The products of a block take
    // 256 bytes for each 4 tokens.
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
    // `A`: the block before, or the residual's row, which the output has.
    // The output is over `B` otherwise.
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
    // The bias of each unit, or zero.
    let (bias, unbiased) = (P(1), a.label());
    gemm_bias(a, scalar, R(17));
    a.emit(mov(bias, scalar));
    a.emit(jz(scalar, unbiased));
    a.emit(movxm(bias, local(memory::X)));
    a.bind(unbiased);
    param(a, units, 7);
    repeat(a, units, |a| {
        a.emit(mov(b, b_unit));
        a.emit(mov(at, a_unit));
        a.emit(mov(y, y_unit));
        a.emit(mov(scales, s_unit));
        let plain = a.label();
        a.emit(jz(int8, plain));
        load_at(a, scale_b, scales, 0);
        load_at(a, scale_a, scales, -64);
        for (k, scale) in [scale_b, scale_a].into_iter().enumerate() {
            math::split_right(a, ENV, scale, right);
            for (i, &r) in right.0.iter().enumerate() {
                let offset = 128 * k as i32 + 64 * i as i32;
                a.emit(vst(low(r), split, offset));
                a.emit(vst(high(r), split, offset + 32));
            }
        }
        a.bind(plain);
        // Two tokens at a time, the first in `A2` and `B2`, through the
        // routine.
        param(a, tokens, 2);
        a.emit(mova(scalar, 1));
        a.emit(lshl(tokens, tokens, scalar));
        let outputs = |a: &mut Coder| {
            let unbiased = a.label();
            a.emit(mov(scalar, bias));
            a.emit(jz(scalar, unbiased));
            load_at(a, Bm(8), bias, 0);
            a.emit(vadd(B, B, Bm(8), MODE_ACC));
            a.emit(vadd(B2, B2, Bm(8), MODE_ACC));
            a.bind(unbiased);
            a.emit(mov(P(4), routine));
            a.emit(call(P(4)));
            for d in [D2, D] {
                a.emit(mov(P(4), y));
                if a.parts == 1 {
                    let (wide, stored) = (a.label(), a.label());
                    a.emit(jz(narrow, wide));
                    a.emit(vconv_bf16(low(X(10)), d));
                    a.emit(vst(low(X(10)), P(4), 0));
                    a.emit(jump(stored));
                    a.bind(wide);
                    store_at(a, d, P(4), 0);
                    a.bind(stored);
                } else {
                    store_at(a, d, P(4), 0);
                }
                a.emit(add(y, y, stride));
            }
        };
        // Of `bf16` weights, without a turn: `A` comes from the products
        // when the routine takes none.
        let (scaled_rows, unit_done) = (a.label(), a.label());
        a.emit(jnz(int8, scaled_rows));
        repeat(a, tokens, |a| {
            for (b_reg, a_reg) in [(B2, A2), (B, A)] {
                load(a, b_reg, b);
                a.emit(mov(P(4), at));
                load_at(a, a_reg, P(4), 0);
                a.emit(add(at, at, a_token));
            }
            outputs(a);
        });
        a.emit(jump(unit_done));
        a.bind(scaled_rows);
        repeat(a, tokens, |a| {
            let two = R(17);
            a.emit(mova(two, 2));
            repeat(a, two, |a| {
                copy_acc(a, A2, A);
                copy_acc(a, B2, B);
                let loaded = a.label();
                load(a, B, b);
                scaled_by(a, B, 0);
                a.emit(add_imm(scalar, blocks, -1));
                a.emit(or(scalar, scalar, residual));
                a.emit(jz(scalar, loaded));
                a.emit(mov(P(4), at));
                load_at(a, A, P(4), 0);
                a.emit(add(at, at, a_token));
                a.emit(jnz(residual, loaded));
                scaled_by(a, A, 128);
                a.bind(loaded);
            });
            outputs(a);
        });
        a.bind(unit_done);
        let unbiased = a.label();
        a.emit(mov(scalar, bias));
        a.emit(jz(scalar, unbiased));
        a.emit(padda(bias, 64));
        a.bind(unbiased);
        a.emit(add(b_unit, b_unit, b_step));
        a.emit(add(a_unit, a_unit, a_step));
        a.emit(add(y_unit, y_unit, y_step));
        a.emit(add(s_unit, s_unit, s_step));
    });
}

/// Splits rows of tokens at `IN[0]` into `bf16` parts in place, 8 columns
/// at a time: their high parts, then their low ones. [`memory::SUMS`] gets
/// `INT8_OFFSET` times the sum of the parts of each.
fn split(a: &mut Coder) {
    let (x, parts, sums) = (P(1), P(2), P(0));
    let (tokens, vectors, zip, scalar) = (R(16), R(8), R(10), R(11));
    a.emit(movxm(x, local(memory::IN[0])));
    a.emit(movxm(parts, local(memory::IN[0])));
    a.emit(movxm(sums, local(memory::SUMS)));
    param(a, tokens, 3);
    repeat(a, tokens, |a| {
        let (sum, total, scale) = (Bm(7), Bm(8), Bm(9));
        a.emit(mova(zip, shuffle::ZIP_128_LOW));
        a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
        param(a, vectors, 2);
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
        math::sum_lanes(a, ENV, total, sum, scalar);
        a.emit(movxm(scalar, INT8_OFFSET.to_bits()));
        a.emit(vbcst32(X(10), scalar));
        a.emit(vmov_x(scale, X(10)));
        math::multiply(a, ENV, sum, total, scale);
        a.emit(vmov_x(X(8), sum));
        math::first_lane(a, ENV, scalar, low(X(8)));
        a.emit(st(scalar, sums, 0));
        a.emit(padds(sums, 4));
    });
}

/// Products of a block of rows with a pair of tokens, into
/// [`memory::TILES`]: 4 x 4 tiles of the products of 4 rows with the high
/// and low parts of the first token, then of the second.
///
/// Weights come 8 columns at a time, a tile of 8 columns by 4 rows at a
/// time, row by row: 64 bytes in `bf16`, or 32 bytes of nibbles in `int8`,
/// low then high. Made `bf16` by high bytes, the nibbles of a weight `q` add
/// up to `q + INT8_OFFSET`, which [`rows`] takes back.
fn products(a: &mut Coder, int8: bool) {
    let (chunks, w, tiles) = (R(19), P(3), P(5));
    let second = R(24);
    let (bytes, zip_low, zip_high, step) = (X(10), R(10), R(11), M(0));
    if int8 {
        // A chunk of scales before every few blocks.
        let [left, at] = [R(28), R(29)];
        let have = a.label();
        a.emit(jnz(left, have));
        a.emit(movxm(P(3), local(memory::SCALES)));
        copy_chunks(a, ONE, [P(4), P(3)], R(6));
        a.emit(movxm(at, local(memory::SCALES)));
        a.emit(mova(left, SCALED_BLOCKS as i32));
        a.bind(have);
        a.emit(add_imm(left, left, -1));
    }
    // Tiles of weights as `bf16`, of one tile in `int8`.
    let unpack = |a: &mut Coder, [low_nibbles, high_nibbles]: [Reg; 2]| {
        a.emit(vldb_unpack(high_nibbles, w, step));
        a.emit(vshuffle(low_nibbles, high_nibbles, bytes, zip_low));
        a.emit(vshuffle(high_nibbles, high_nibbles, bytes, zip_high));
    };
    let setup = |a: &mut Coder| {
        if int8 {
            math::load_x(a, ENV, bytes, math::NIBBLES);
            a.emit(mova(zip_low, shuffle::ZIP_8_LOW));
            a.emit(mova(zip_high, shuffle::ZIP_8_HIGH));
            a.emit(mova(step, 32));
        }
    };
    let (columns, groups) = if int8 { (64, 8) } else { (32, 4) };
    param(a, chunks, 1);

    // One pair, `x` of the first token at `P(0)`, of the second at `P(1)`.
    let (first, other) = (P(0), P(1));
    let lows = [Bm(10), Bm(11), Bm(12), Bm(13)];
    let highs = [Bm(14), Bm(15), Bm(16), Bm(17)];
    for acc in lows.into_iter().chain(highs) {
        a.emit(vmul(acc, ZEROS, ZEROS, MODE_BF16));
    }
    setup(a);
    let address = R(7);
    a.emit(movxm(address, local(memory::IN[0])));
    a.emit(mov(first, address));
    a.emit(add(address, address, second));
    a.emit(mov(other, address));
    each_chunk(a, chunks, w, |a| {
        for g in 0..groups {
            // Through the load B slot where offsets fit it, for `bf16`.
            let x = [X(8), X(9)][g % 2];
            let offset = 32 * g as i32;
            let load = if int8 { vlda } else { vldb };
            a.emit(load(low(x), first, offset));
            a.emit(load(high(x), other, offset));
            for (j, (low_acc, high_acc)) in lows.into_iter().zip(highs).enumerate() {
                // Two register sets in turn, for the scheduler to overlap.
                let s = (4 * g + j) as u8 % 2;
                let [t, u] = [X(2 * s), X(2 * s + 1)];
                if int8 {
                    unpack(a, [t, u]);
                    a.emit(vmac(low_acc, low_acc, x, t, MODE_MATRIX));
                    a.emit(vmac(high_acc, high_acc, x, u, MODE_MATRIX));
                } else {
                    let offset = 64 * (4 * g + j) as i32;
                    a.emit(vlda(low(t), w, offset));
                    a.emit(vlda(high(t), w, offset + 32));
                    a.emit(vmac(low_acc, low_acc, x, t, MODE_MATRIX));
                }
            }
        }
        a.emit(padda(first, 4 * columns));
        a.emit(padda(other, 4 * columns));
    });
    a.emit(movxm(tiles, local(memory::TILES)));
    for (j, (low_acc, high_acc)) in lows.into_iter().zip(highs).enumerate() {
        if int8 {
            a.emit(vadd(low_acc, low_acc, high_acc, MODE_ACC));
        }
        store_at(a, low_acc, tiles, 64 * j as i32);
    }
}

/// The rows of the block for each token, from [`memory::TILES`]: into the
/// output if another block of the unit follows, else through the routine.
fn rows(a: &mut Coder) {
    let (out, rows_a, blocks, int8, stride) = (R(13), R(14), R(16), R(12), R(22));
    let (tiles, sums, y, at) = (P(5), P(0), P(1), P(2));
    let (out_token, a_token, left, flag) = (R(6), R(7), R(8), R(9));
    let [zip_low, zip_high, halves_low, halves_high] = [R(10), R(11), R(18), R(19)];
    let (scale, other) = (Bm(8), Bm(9));
    let scaled = a.label();
    a.emit(jz(int8, scaled));
    let scales = R(29);
    a.emit(mov(P(4), scales));
    load(a, scale, P(4));
    a.emit(mov(scales, P(4)));
    a.bind(scaled);
    a.emit(mova(zip_low, shuffle::ZIP_128_LOW));
    a.emit(mova(zip_high, shuffle::ZIP_128_HIGH));
    a.emit(mova(halves_low, shuffle::ZIP_256_LOW));
    a.emit(mova(halves_high, shuffle::ZIP_256_HIGH));
    a.emit(movxm(tiles, local(memory::TILES)));
    a.emit(movxm(sums, local(memory::SUMS)));
    a.emit(mov(out_token, out));
    a.emit(mov(a_token, rows_a));
    param(a, left, 3);

    let token = |a: &mut Coder| {
        let (last, stored, called) = (a.label(), a.label(), a.label());
        a.emit(mov(y, out_token));
        a.emit(add_imm(flag, blocks, -1));
        a.emit(jz(flag, last));
        store_at(a, B, y, 0);
        a.emit(jump(stored));
        a.bind(last);
        param(a, flag, 9);
        a.emit(jz(flag, called));
        a.emit(mov(at, a_token));
        load_at(a, A, at, 0);
        a.bind(called);
        param(a, flag, 8);
        a.emit(mov(P(4), flag));
        a.emit(call(P(4)));
        store_at(a, D, y, 0);
        a.bind(stored);
        a.emit(add(out_token, out_token, stride));
        a.emit(add(a_token, a_token, stride));
        a.emit(add_imm(left, left, -1));
    };
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    // Rows in order: lanes of the first two quarters of each tile, added,
    // for the first token, of the last two for the second.
    let tile = [X(0), X(1), X(2), X(3)];
    for (j, &t) in tile.iter().enumerate() {
        a.emit(vlda(low(t), tiles, 64 * j as i32));
        a.emit(vlda(high(t), tiles, 64 * j as i32 + 32));
    }
    a.emit(padda(tiles, 256));
    for (mode, d, s) in [(zip_low, X(4), X(5)), (zip_high, X(6), X(7))] {
        a.emit(vshuffle(d, tile[0], tile[1], mode));
        a.emit(vshuffle(s, tile[2], tile[3], mode));
    }
    for (d, [h, l], [p, q]) in [
        (B, [Bm(3), Bm(4)], [X(4), X(5)]),
        (other, [Bm(5), Bm(6)], [X(6), X(7)]),
    ] {
        a.emit(vshuffle(h, p, q, halves_low));
        a.emit(vshuffle(l, p, q, halves_high));
        a.emit(vadd(d, h, l, MODE_ACC));
    }
    let plain = a.label();
    a.emit(jz(int8, plain));
    for (d, x, offset) in [(B, A, 0), (other, A2, 4)] {
        let (scalar, sum) = (R(9), Bm(6));
        a.emit(lda(scalar, sums, offset));
        a.emit(vbcst32(X(10), scalar));
        a.emit(vmov_x(sum, X(10)));
        a.emit(vsub(x, d, sum, MODE_ACC));
    }
    copy_acc(a, B, scale);
    copy_acc(a, B2, scale);
    let multiply = a.routines[Routine::Mul as usize];
    a.emit(call_label(multiply));
    copy_acc(a, B, D);
    copy_acc(a, other, D2);
    a.bind(plain);
    a.emit(padda(sums, 8));
    token(a);
    a.emit(jz(left, done));
    copy_acc(a, B, other);
    token(a);
    a.emit(jnz(left, top));
    a.bind(done);
}

/// See [`command::ROPE`].
fn rope(a: &mut Coder) {
    let [heads, table, vectors, half] = ROPE;
    let chunks = R(6);
    param(a, chunks, 4);
    copy_input(a, chunks, memory::X);
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    param(a, half, 5);
    a.emit(lda(P(1), COMMAND_POINTER, 12));
    a.emit(movxm(P(5), local(memory::Y)));
    param(a, heads, 1);
    param(a, vectors, 2);
    a.emit(movxm(table, local(memory::X)));
    let rope = a.rope.expect("Ropes");
    a.emit(call_label(rope));
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Arguments of [`rope_heads`]: heads, the address of the table, vectors
/// of a half of a head, and its bytes.
const ROPE: [Reg; 4] = [R(10), R(7), R(12), R(8)];

/// Heads of `x` at `P(1)` by the rope of the table, to `y` at `P(5)`, which
/// may be `x`. A subroutine, with the registers of [`ROPE`].
fn rope_heads(a: &mut Coder) {
    let [heads, table, vectors, half] = ROPE;
    let (scalar, count) = (R(9), R(11));
    let (x1, x2, cos, sin, y1, y2) = (P(1), P(3), P(2), P(0), P(5), P(4));
    let second = |a: &mut Coder, d: Reg, s: Reg| {
        a.emit(mov(scalar, s));
        a.emit(add(scalar, scalar, half));
        a.emit(mov(d, scalar));
    };
    repeat(a, heads, |a| {
        second(a, x2, x1);
        second(a, y2, y1);
        a.emit(mov(cos, table));
        second(a, sin, cos);
        a.emit(mov(count, vectors));
        repeat(a, count, |a| {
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
}

/// Words of an attention command, see [`attention()`]. Scores go to
/// `memory::SCORES`, a head's after another's.
pub(super) mod attention {
    /// Heads of `q` by each of `k` and `v`, at most 4.
    pub const GROUP: i32 = 1;
    /// Chunks of `k`, then as many of `v`, each of 4 rows of 64.
    pub const CHUNKS: i32 = 2;
    /// Vectors of 16 scores of each head, past the rows of an even number
    /// of chunks.
    pub const VECTORS: i32 = 3;
    /// Scores past the last row, in those vectors.
    pub const PADDING: i32 = 4;
    /// Bytes of the scores of a head.
    pub const STRIDE: i32 = 5;
    /// `1 / sqrt(64)`, as the bits of an `f32`, and exactly a `bf16`.
    pub const SCALE: i32 = 6;
    /// The address of each of four heads of `q` in the group, the first
    /// again past it.
    pub const QUERIES: i32 = 7;
    /// Where the scores of each of those heads go.
    pub const SCORES: i32 = 11;
}

/// `d += x y` of 4 x 8 by 8 x 4 matrices, from their parts `[h, m, l]`.
fn matrix_product(a: &mut Coder, d: Reg, [xh, xm, xl]: [Reg; 3], [yh, ym, yl]: [Reg; 3]) {
    for (x, y) in [(xh, yh), (xh, ym), (xm, yh), (xm, ym), (xh, yl), (xl, yh)] {
        a.emit(vmac(d, d, x, y, MODE_MATRIX));
    }
}

/// The three 512-bit parts of two vectors: those of `first` in their low
/// halves, of `second` in their high ones.
fn matrix_parts(a: &mut Coder, [first, second]: [Reg; 2], parts: [Reg; 3], temps: [Reg; 4]) {
    let [f0, f1, s0, s1] = temps;
    math::parts(a, ENV, first, parts.map(low), [f0, f1]);
    math::parts(a, ENV, second, parts.map(high), [s0, s1]);
}

/// Attention of a group of heads of `q` over rows of `k` and `v` that
/// stream in two chunks at a time, as products of 4 x 8 by 8 x 4 matrices:
/// scores of four rows by four heads, of rows of `k` by `q` transposed,
/// and outputs of four heads by four columns, of weights by rows of `v`.
/// Heads past the group take those of it again, and their results go
/// first, for the group's to take their place.
fn attention(a: &mut Coder) {
    open(a, timing::ATTENTION);
    let (count, chunks, mode_lo, mode_hi, scalar) = (R(6), R(7), R(10), R(15), R(14));
    // Where the scores of each head of 8 rows go, from the first 8.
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
    let (stride, rows, score, heads, shift, mask, temp) =
        (R(8), R(9), R(11), R(12), R(13), R(16), R(19));
    param(a, stride, attention::STRIDE);

    // `q` scaled and transposed, each 8 columns by the heads, in parts at
    // `X`: 192 bytes for each 8.
    let scale = [X(9), X(10)];
    param(a, scalar, attention::SCALE);
    a.emit(lshl(scalar, scalar, SHIFT_HALF));
    a.emit(vbcst16(scale[0], scalar));
    a.emit(vbcst16(scale[1], scalar));
    a.emit(vmov(high(scale[1]), low(ZEROS)));
    let queries = [P(0), P(1), P(2), P(3)];
    for (i, q) in queries.into_iter().enumerate() {
        param(a, q, attention::QUERIES + i as i32);
    }
    a.emit(movxm(P(5), local(memory::X)));
    a.emit(mova(mode_lo, shuffle::ZIP_32_LOW));
    a.emit(mova(mode_hi, shuffle::ZIP_32_HIGH));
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
        a.emit(vshuffle(X(7), X(5), X(6), mode_lo));
        a.emit(vshuffle(X(8), X(5), X(6), mode_hi));
        a.emit(vshuffle(Bm(0), X(7), X(8), mode_lo));
        a.emit(vshuffle(Bm(1), X(7), X(8), mode_hi));
        let [pair, single] = scale;
        math::scale(a, ENV, Bm(2), Bm(0), pair, single);
        math::scale(a, ENV, Bm(3), Bm(1), pair, single);
        let parts = [X(5), X(6), X(7)];
        matrix_parts(a, [Bm(2), Bm(3)], parts, [Bm(4), Bm(5), Bm(6), Bm(7)]);
        for (i, x) in parts.into_iter().enumerate() {
            a.emit(vst(low(x), P(5), 64 * i as i32));
            a.emit(vst(high(x), P(5), 64 * i as i32 + 32));
        }
        a.emit(padds(P(5), 192));
    });

    // Scores, 8 rows at a time: two 4 x 4 matrices of rows by heads, each
    // summed over blocks of 8 columns, then turned into heads by rows. The
    // stream of rows is slower than any of this.
    scores(a);
    a.emit(mova(mode_lo, shuffle::EVEN_32));
    a.emit(mova(mode_hi, shuffle::ODD_32));
    param(a, chunks, attention::CHUNKS);
    let accs = [Bm(10), Bm(12)];
    each_pair(a, chunks, [P(0), P(1)], |a| {
        a.emit(movxm(P(2), local(memory::X)));
        for acc in accs {
            a.emit(vmul(acc, ZEROS, ZEROS, MODE_MATRIX));
        }
        a.emit(mova(count, 8));
        repeat(a, count, |a| {
            let qt = [X(6), X(7), X(8)];
            for (i, x) in qt.into_iter().enumerate() {
                a.emit(vlda(low(x), P(2), 64 * i as i32));
                a.emit(vlda(high(x), P(2), 64 * i as i32 + 32));
            }
            let sets = [
                (
                    P(0),
                    [Bm(0), Bm(1)],
                    [X(0), X(1), X(2)],
                    [Bm(4), Bm(5), Bm(6), Bm(7)],
                ),
                (
                    P(1),
                    [Bm(2), Bm(3)],
                    [X(3), X(4), X(5)],
                    [Bm(8), Bm(9), Bm(14), Bm(15)],
                ),
            ];
            for (k, (p, rows, parts, temps)) in sets.into_iter().enumerate() {
                // Rows 0 and 1, then 2 and 3, by 8 columns.
                for (i, row) in rows.into_iter().enumerate() {
                    let [lo, hi] = halves(row);
                    a.emit(vlda_acc(lo, p, 512 * i as i32));
                    a.emit(vlda_acc(hi, p, 512 * i as i32 + 256));
                }
                matrix_parts(a, rows, parts, temps);
                matrix_product(a, accs[k], parts, qt);
            }
            a.emit(padda(P(0), 32));
            a.emit(padda(P(1), 32));
            a.emit(padda(P(2), 192));
        });
        a.emit(vmov_x(X(0), accs[0]));
        a.emit(vmov_x(X(1), accs[1]));
        a.emit(vshuffle(X(2), X(0), X(1), mode_lo));
        a.emit(vshuffle(X(3), X(0), X(1), mode_hi));
        a.emit(vshuffle(X(4), X(2), X(3), mode_lo));
        a.emit(vshuffle(X(5), X(2), X(3), mode_hi));
        for (i, half) in [
            (3, high(X(5))),
            (2, low(X(5))),
            (1, high(X(4))),
            (0, low(X(4))),
        ] {
            a.emit(mov(P(3), at[i]));
            a.emit(vst(half, P(3), 0));
        }
        next_rows(a);
    });

    // Softmax, a head at a time, from a maximum in `bf16`: close enough to
    // keep `exp` in range. Vectors are even, and go two at a time.
    // `inverse` is an argument of the routine that multiplies.
    let (base, count, max, sum, total, inverse) = (score, rows, Bm(1), Bm(2), Bm(4), B);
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
            a.emit(padds(P(3), -4));
            a.emit(st(temp, P(3), 0));
        });
        a.bind(full);
        let (most, vector) = (X(10), X(9));
        a.emit(movxm(temp, PAST_THE_END.to_bits() >> 16));
        a.emit(vbcst16(most, temp));
        a.emit(mov(P(0), base));
        param(a, count, attention::VECTORS);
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
        let pairs = |a: &mut Coder| {
            a.emit(mov(P(0), base));
            a.emit(mov(P(3), base));
            param(a, count, attention::VECTORS);
            a.emit(lshl(count, count, MINUS_ONE));
        };
        a.emit(vmul(sum, ZEROS, ZEROS, MODE_BF16));
        pairs(a);
        repeat(a, count, |a| {
            let ([x0, x1], [y0, y1]) = ([Bm(0), Bm(3)], [Bm(4), Bm(5)]);
            for x in [x0, x1] {
                load(a, x, P(0));
                a.emit(vsub(x, x, max, MODE_ACC));
            }
            let [c0, c1] = CHAINS;
            let k = Right([c0.right.0[1], c1.right.0[1]]);
            math::exps(a, ENV, &[(c0, y0, x0), (c1, y1, x1)], false, k, c0.accs[4]);
            for y in [y0, y1] {
                a.emit(vadd(sum, sum, y, MODE_ACC));
                store(a, y, P(3));
            }
        });
        math::sum_lanes(a, ENV, total, sum, shift);
        math::reciprocal(a, ENV, inverse, total);
        copy_acc(a, B2, inverse);
        pairs(a);
        let multiply = a.routines[Routine::Mul as usize];
        repeat(a, count, |a| {
            load(a, A, P(0));
            load(a, A2, P(0));
            a.emit(call_label(multiply));
            store(a, D, P(3));
            store(a, D2, P(3));
        });
        a.emit(add(base, base, stride));
    });

    // Outputs, by 8 rows at a time: for each 4 columns, a 4 x 4 matrix of
    // heads by them, at `Y + 1024`; then turned into rows of heads at `Y`.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    let outputs = local(memory::Y + 1024);
    a.emit(movxm(P(3), outputs));
    a.emit(mova(count, 16));
    repeat(a, count, |a| {
        a.emit(vst(low(ZEROS), P(3), 0));
        a.emit(vst(high(ZEROS), P(3), 32));
        a.emit(padds(P(3), 64));
    });
    scores(a);
    a.emit(mova(mode_lo, shuffle::EVEN_128));
    a.emit(mova(mode_hi, shuffle::ODD_128));
    param(a, chunks, attention::CHUNKS);
    let weights = [X(0), X(1), X(2)];
    each_pair(a, chunks, [P(0), P(1)], |a| {
        for (i, &r) in at.iter().enumerate() {
            a.emit(mov(P(2), r));
            a.emit(vlda_acc(halves(Bm(i as u8 / 2))[i % 2], P(2), 0));
        }
        matrix_parts(a, [Bm(0), Bm(1)], weights, [Bm(4), Bm(5), Bm(6), Bm(7)]);
        next_rows(a);
        a.emit(movxm(P(3), outputs));
        a.emit(mova(count, 4));
        repeat(a, count, |a| {
            // The outputs first: stores through the same pointer would wait
            // for each other's loads.
            for offset in (0..4).map(|i| 64 * i) {
                load_at(a, Bm(10 + offset as u8 / 64), P(3), offset);
            }
            for m in 0..2 {
                // Rows 0 to 3, and 4 to 7, of 8 columns: two by two, then 4
                // rows of 4 columns each.
                let loaded = [[X(3), X(4)], [X(5), X(6)]];
                for (&p, pair) in [P(0), P(1)].iter().zip(loaded) {
                    for (i, x) in pair.into_iter().enumerate() {
                        let offset = 512 * i as i32 + 32 * m;
                        a.emit(vlda(low(x), p, offset));
                        a.emit(vlda(high(x), p, offset + 256));
                    }
                }
                let [[x0, x1], [x2, x3]] = loaded;
                let columns = [[Bm(8), Bm(9)], [Bm(14), Bm(15)]];
                a.emit(vshuffle(columns[0][0], x0, x1, mode_lo));
                a.emit(vshuffle(columns[0][1], x2, x3, mode_lo));
                a.emit(vshuffle(columns[1][0], x0, x1, mode_hi));
                a.emit(vshuffle(columns[1][1], x2, x3, mode_hi));
                let sets = [
                    (
                        [X(7), X(8), X(9)],
                        [Bm(4), Bm(5), Bm(6), Bm(7)],
                        Bm(10 + 2 * m as u8),
                    ),
                    (
                        [X(3), X(4), X(5)],
                        [Bm(16), Bm(17), Bm(2), Bm(3)],
                        Bm(11 + 2 * m as u8),
                    ),
                ];
                for (j, (parts, temps, acc)) in sets.into_iter().enumerate() {
                    matrix_parts(a, columns[j], parts, temps);
                    matrix_product(a, acc, weights, parts);
                    store_at(a, acc, P(3), 128 * m + 64 * j as i32);
                }
            }
            a.emit(padda(P(0), 64));
            a.emit(padda(P(1), 64));
            a.emit(padds(P(3), 256));
        });
    });
    a.emit(movxm(P(3), outputs));
    a.emit(movxm(P(2), local(memory::Y)));
    a.emit(mova(count, 4));
    repeat(a, count, |a| {
        let c = [X(0), X(1), X(2), X(3)];
        for (i, x) in c.into_iter().enumerate() {
            a.emit(vlda(low(x), P(3), 64 * i as i32));
            a.emit(vlda(high(x), P(3), 64 * i as i32 + 32));
        }
        let [c0, c1, c2, c3] = c;
        a.emit(vshuffle(X(4), c0, c1, mode_lo));
        a.emit(vshuffle(X(5), c0, c1, mode_hi));
        a.emit(vshuffle(X(6), c2, c3, mode_lo));
        a.emit(vshuffle(X(7), c2, c3, mode_hi));
        a.emit(vshuffle(X(8), X(4), X(6), mode_lo));
        a.emit(vshuffle(X(9), X(5), X(7), mode_lo));
        a.emit(vshuffle(X(0), X(4), X(6), mode_hi));
        a.emit(vshuffle(X(1), X(5), X(7), mode_hi));
        for (h, x) in [X(8), X(9), X(0), X(1)].into_iter().enumerate() {
            a.emit(vst(low(x), P(2), 256 * h as i32));
            a.emit(vst(high(x), P(2), 256 * h as i32 + 32));
        }
        a.emit(padda(P(3), 256));
        a.emit(padds(P(2), 64));
    });
    a.emit(release(lock(lock::Y_FULL), ONE));
}

/// Rows of `k` and `v` of a block of a
/// [`FULL_ATTENTION`](command::FULL_ATTENTION).
pub const KEY_BLOCK: usize = 32;
/// Tiles of 4 queries of a [`FULL_ATTENTION`](command::FULL_ATTENTION), at
/// most.
pub const QUERY_TILES: usize = 16;

/// Words of a [`FULL_ATTENTION`](command::FULL_ATTENTION) command, and where
/// it keeps what it works on.
pub(super) mod full {
    use super::memory;
    /// Tiles of 4 queries, which a core and its partner share: the core
    /// takes the first, as many as the high half says, and the partner the
    /// rest.
    pub const TILES: i32 = 1;
    /// Blocks of rows of `k` and `v`.
    pub const BLOCKS: i32 = 2;
    /// Tiles of 4 rows of the last block that are rows of `k` and `v`.
    pub const LAST: i32 = 3;
    /// The [constants](constant), as 32-bit lanes, from this word on.
    pub const CONSTANTS_FROM: i32 = 4;

    /// `q` by `log2(e) / 8`, transposed, in `bf16`: for each tile of 4
    /// queries, tiles of 8 columns by the queries. The output goes over it,
    /// and over what follows, rows of 64 values.
    pub const QUERIES: u32 = memory::IN[0];
    /// Rows of `k` of a block in `bf16`, as tiles of 4 rows by 8 columns:
    /// those of each 8 columns, then of the next.
    pub const KEYS: u32 = memory::IN[1];
    /// What the scores of each tile of 4 rows start from: zeros, or for
    /// rows past the last, far below any score.
    pub const BIAS: u32 = KEYS + 4096;
    /// For each tile of queries, of the greatest score so far, `m`, as a
    /// tile of scores: `m + 8` in `bf16`, `m - 182` in `f32`, `m` in `bf16`.
    pub const MOST: u32 = BIAS + 512;
    /// Rows of `v` of a block in `bf16`, transposed, as tiles of 4 columns
    /// by 8 rows: those of each 4 columns, then of the next.
    pub const VALUES: u32 = memory::X;
    /// Scores of 8 tiles of 4 rows by 4 queries, in `f32`.
    pub const SCORES: u32 = memory::TILES;
    /// Their weights in `bf16`, as tiles of 8 rows by 4 queries.
    pub const WEIGHTS: u32 = SCORES + 512;
    /// See [`constant`].
    pub const CONSTANTS: u32 = WEIGHTS + 256;
    /// For each tile of queries, its outputs, transposed: 16 tiles of 4
    /// columns by 4 queries in `f32`, then the sums of its weights.
    pub const OUTPUTS: u32 = memory::Y;

    /// Constants, 64 bytes each, in `bf16` or `f32`.
    pub mod constant {
        pub const C129: i32 = 0;
        /// Of the polynomial of `2^f`, from `f^2` down.
        pub const C2: i32 = 64;
        pub const C1: i32 = 2 * 64;
        pub const C0: i32 = 3 * 64;
        /// `1.5 * 2^23 + 128 * 192`, whose low 16 bits less `128 * n` are
        /// those of `2^-n` in `bf16`, from its exponent down.
        pub const MAGIC: i32 = 4 * 64;
        pub const C192: i32 = 5 * 64;
        pub const C182: i32 = 6 * 64;
        pub const C8: i32 = 7 * 64;
        pub const ONES: i32 = 8 * 64;
        /// `log2(e) / 8` in two parts, `[h|h]` and `[l|0]`, the second
        /// from `l` in all lanes.
        pub const SCALE: [i32; 2] = [9 * 64, 10 * 64];
        /// `[128|0]`, from 128 in all lanes.
        pub const C128: i32 = 11 * 64;
        pub const COUNT: u32 = 12;
    }
}
const _: () = assert!(full::MOST + QUERY_TILES as u32 * 192 <= memory::Y);
const _: () = assert!(full::QUERIES + QUERY_TILES as u32 * 1024 <= memory::Y);
const _: () = assert!(full::VALUES + 4096 <= memory::TILES);
const _: () = assert!(full::CONSTANTS + full::constant::COUNT * 64 <= memory::W[0]);
const _: () = assert!(full::OUTPUTS + QUERY_TILES as u32 * 17 * 64 <= memory::SCALES);

/// The [constants](full::constant) of a
/// [`FULL_ATTENTION`](command::FULL_ATTENTION), in order, as 32-bit lanes:
/// two of each `bf16` one. Those of the low half alone, `[x|0]`, are `x` in
/// all lanes.
pub fn full_constants() -> [u32; full::constant::COUNT as usize] {
    let bf16 = |v: f32| {
        let bits = crate::Bf16::from_f32(v).0 as u32;
        bits << 16 | bits
    };
    let scale = std::f64::consts::LOG2_E / 8.0;
    let high = crate::Bf16::from_f32(scale as f32).to_f32();
    [
        bf16(129.0),
        bf16(0.238_428_94),
        0.703_448_f32.to_bits(),
        1.000_443_1_f32.to_bits(),
        (1.5 * (1 << 23) as f32 + 128.0 * 192.0).to_bits(),
        192f32.to_bits(),
        (-182f32).to_bits(),
        8f32.to_bits(),
        bf16(1.0),
        bf16(high),
        bf16((scale - high as f64) as f32),
        bf16(128.0),
    ]
}

/// `2^(t - 192)` of the two tiles of scores in `Bm(0)` and `Bm(1)`, for `t`
/// at most about 192, as a tile of 8 by 4 in `bf16` in `X(7)`, the first
/// in its low half. `n = round(t) - 192` from `bf16` lanes of `t` in
/// `[129, 256)`, which are whole, and `2^(t - round(t))` by its polynomial
/// on `[-0.5, 0.5]` makes `2^n` its exponent: by bits, as `n <= 0`. Takes
/// [`full_exp_ready`].
fn full_exp(a: &mut Coder) {
    let mask = R(16);
    let ([tb0, tb1], [f0, f1], [p0, p1], [e0, e1]) =
        ([X(0), X(1)], [X(2), X(3)], [X(4), X(5)], [X(6), X(7)]);
    let (c129, c2, c128, c1, c0, magic) = (X(8), X(9), X(10), Bm(12), Bm(13), Bm(14));
    let ([t0, t1], [r0, r1], [n0, n1]) = ([Bm(0), Bm(1)], [Bm(2), Bm(3)], [Bm(4), Bm(5)]);
    for (tb, t, r) in [(tb0, t0, r0), (tb1, t1, r1)] {
        a.emit(vconv_bf16(low(tb), t));
        a.emit(vmax_bf16(tb, mask, tb, c129));
        a.emit(vconv_f32(r, low(tb)));
        a.emit(vsub(r, t, r, MODE_ACC));
    }
    for (f, t, r) in [(f0, t0, r0), (f1, t1, r1)] {
        a.emit(vconv_bf16(low(f), r));
        a.emit(vmac(t, c1, f, c2, MODE_BF16));
    }
    for (p, f, t, r) in [(p0, f0, t0, r0), (p1, f1, t1, r1)] {
        a.emit(vconv_bf16(low(p), t));
        a.emit(vmac(r, c0, f, p, MODE_BF16));
    }
    for (n, tb) in [(n0, tb0), (n1, tb1)] {
        a.emit(vmsc(n, magic, tb, c128, MODE_BF16));
    }
    a.emit(vmov_x(e0, n0));
    a.emit(vmov_x(e1, n1));
    a.emit(vshuffle(e0, e0, e1, EVEN));
    a.emit(vconv_bf16(low(e1), r0));
    a.emit(vconv_bf16(high(e1), r1));
    a.emit(vsub32(e1, e1, e0));
}

/// Sets up the registers that [`full_exp`] takes: its constants, and halves
/// that its products take as zeros, or as anything but infinite.
fn full_exp_ready(a: &mut Coder) {
    use full::constant::*;
    a.emit(movxm(P(3), local(full::CONSTANTS)));
    for (x, offset) in [(X(8), C129), (X(9), C2)] {
        a.emit(vlda(low(x), P(3), offset));
        a.emit(vlda(high(x), P(3), offset + 32));
    }
    a.emit(vlda(low(X(10)), P(3), C128));
    a.emit(vmov(high(X(10)), low(ZEROS)));
    for (acc, offset) in [(Bm(12), C1), (Bm(13), C0), (Bm(14), MAGIC)] {
        load_at(a, acc, P(3), offset);
    }
    for x in [X(0), X(1), X(2), X(3), X(4), X(5)] {
        a.emit(vmov(high(x), low(ZEROS)));
    }
}

/// `d = 1 / s` for `s` above zero, by Newton's method from a guess out of
/// the bits of `s`, with `s` in two parts and the guess in `bf16`, which
/// each step takes to about twice its bits. Takes `t`, `X(4..8)` and the
/// count `R(14)`.
fn full_reciprocal(a: &mut Coder, d: Reg, s: Reg, t: Reg) {
    let (bits, magic, parts, guess, rest, count) = (X(4), X(5), X(6), X(7), X(4), R(14));
    a.emit(vmov_x(bits, s));
    math::load_x(a, ENV, magic, math::RECIPROCAL_MAGIC);
    a.emit(vsub32(bits, magic, bits));
    a.emit(vmov_x(d, bits));
    a.emit(vconv_bf16(low(parts), s));
    a.emit(vconv_f32(t, low(parts)));
    a.emit(vsub(t, s, t, MODE_ACC));
    a.emit(vconv_bf16(high(parts), t));
    a.emit(mova(count, 3));
    repeat(a, count, |a| {
        a.emit(vconv_bf16(low(guess), d));
        a.emit(vmov(high(guess), low(guess)));
        a.emit(vmul(t, parts, guess, MODE_BF16));
        math::load_acc(a, ENV, d, math::TWO);
        a.emit(vsub(t, d, t, MODE_ACC));
        a.emit(vconv_bf16(low(rest), t));
        a.emit(vconv_f32(d, low(rest)));
        a.emit(vsub(d, t, d, MODE_ACC));
        a.emit(vconv_bf16(high(rest), d));
        a.emit(vmul(d, rest, guess, MODE_BF16));
    });
}

/// The three steps of an unshuffle of the 64 `f32` lanes of four vectors:
/// the even lanes of all of them, then the odd ones. `modes` are
/// [`EVEN_32`](shuffle::EVEN_32) and [`ODD_32`](shuffle::ODD_32).
fn unshuffle(a: &mut Coder, from: [Reg; 4], to: [Reg; 4], [even, odd]: [Reg; 2]) {
    let [f0, f1, f2, f3] = from;
    let [t0, t1, t2, t3] = to;
    a.emit(vshuffle(t0, f0, f1, even));
    a.emit(vshuffle(t1, f2, f3, even));
    a.emit(vshuffle(t2, f0, f1, odd));
    a.emit(vshuffle(t3, f2, f3, odd));
}

/// Zeros the chunk `P(2)` points at once `R(9)`, which it counts down, is
/// below zero.
fn full_zero_past(a: &mut Coder) {
    let (valid, test, count, keep) = (R(9), R(15), R(14), a.label());
    a.emit(add_imm(valid, valid, -1));
    a.emit(lt(test, valid, ZERO));
    a.emit(jz(test, keep));
    a.emit(mova(count, (CHUNK_BYTES / 256) as i32));
    repeat(a, count, |a| {
        for i in 0..8 {
            a.emit(vst(low(ZEROS), P(2), 32 * i));
        }
        a.emit(padds(P(2), 256));
    });
    a.bind(keep);
}

/// Attention of up to 16 tiles of 4 queries over blocks of rows of `k` and
/// `v` as they stream, in `bf16`, as products of 4 x 8 by 8 x 4 matrices,
/// in base 2: `q` comes scaled by `log2(e) / 8`. For each block and tile of
/// queries, scores of 4 rows by the queries, of rows of `k` by `q`
/// transposed; their weights `2^(s - m - 10)` for the greatest score so
/// far `m`; and outputs of 4 columns by the queries, of `v` transposed by
/// the weights, and of a tile of ones for their sums. `m` goes up only past
/// `m + 8`, which then takes the outputs so far by `2^(m - m')`.
fn full_attention(a: &mut Coder) {
    use full::constant;
    open(a, timing::ATTENTION);
    let (exp, ready, zero, rescale, rescaled, end) = (
        a.label(),
        a.label(),
        a.label(),
        a.label(),
        a.label(),
        a.label(),
    );
    let zero_past = |a: &mut Coder, p: Reg| {
        a.emit(mov(P(2), p));
        a.emit(call_label(zero));
    };
    let (tiles, blocks, last, valid, tile) = (R(6), R(7), R(8), R(9), R(10));
    let (scalar, modes, count, test, mask, shift) =
        (R(11), [R(12), R(13)], R(14), R(15), R(16), R(18));
    // What it keeps goes over the last output.
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    // The core's tiles of queries, and those of its partner: or the other
    // way round.
    let others = mask;
    param(a, tiles, full::TILES);
    a.emit(mova(scalar, -16));
    a.emit(lshl(others, tiles, scalar));
    a.emit(mova(scalar, 16));
    a.emit(lshl(tiles, tiles, scalar));
    a.emit(mova(scalar, -16));
    a.emit(lshl(tiles, tiles, scalar));
    a.emit(sub(tiles, tiles, others));
    if !a.partner {
        a.emit(mov(scalar, tiles));
        a.emit(mov(tiles, others));
        a.emit(mov(others, scalar));
    }
    let drop_others = |a: &mut Coder| {
        let none = a.label();
        a.emit(jz(others, none));
        drop_chunks(a, others);
        a.bind(none);
    };
    param(a, blocks, full::BLOCKS);
    param(a, last, full::LAST);

    // Constants; outputs of zero; `m` far below any score; no bias.
    a.emit(movxm(P(3), local(full::CONSTANTS)));
    a.emit(mov(P(2), COMMAND_POINTER));
    a.emit(padda(P(2), 4 * full::CONSTANTS_FROM));
    a.emit(mova(count, full::constant::COUNT as i32));
    repeat(a, count, |a| {
        a.emit(lda(scalar, P(2), 0));
        a.emit(padda(P(2), 4));
        a.emit(vbcst32(X(0), scalar));
        a.emit(vst(low(X(0)), P(3), 0));
        a.emit(vst(high(X(0)), P(3), 32));
        a.emit(padds(P(3), 64));
    });
    a.emit(movxm(P(3), local(full::OUTPUTS)));
    a.emit(mova(scalar, 4));
    a.emit(lshl(count, tiles, scalar));
    a.emit(add(count, count, tiles));
    repeat(a, count, |a| {
        a.emit(vst(low(ZEROS), P(3), 0));
        a.emit(vst(high(ZEROS), P(3), 32));
        a.emit(padds(P(3), 64));
    });
    let least = crate::Bf16::from_f32(-16384.0).0 as u32;
    a.emit(movxm(scalar, least));
    a.emit(vbcst16(X(0), scalar));
    a.emit(movxm(scalar, (-16384f32 - 182.0).to_bits()));
    a.emit(vbcst32(X(1), scalar));
    a.emit(movxm(P(3), local(full::MOST)));
    a.emit(mov(count, tiles));
    repeat(a, count, |a| {
        for (i, x) in [X(0), X(1), X(0)].into_iter().enumerate() {
            a.emit(vst(low(x), P(3), 64 * i as i32));
            a.emit(vst(high(x), P(3), 64 * i as i32 + 32));
        }
        a.emit(padds(P(3), 192));
    });
    a.emit(movxm(P(3), local(full::BIAS)));
    a.emit(mova(count, 8));
    repeat(a, count, |a| {
        a.emit(vst(low(ZEROS), P(3), 0));
        a.emit(vst(high(ZEROS), P(3), 32));
        a.emit(padds(P(3), 64));
    });

    // `q`: each tile transposed by 8 columns, and scaled by `log2(e) / 8`
    // in two parts.
    let (pair, single) = (X(2), X(3));
    a.emit(movxm(P(3), local(full::CONSTANTS)));
    a.emit(vlda(low(pair), P(3), constant::SCALE[0]));
    a.emit(vlda(high(pair), P(3), constant::SCALE[0] + 32));
    a.emit(vlda(low(single), P(3), constant::SCALE[1]));
    a.emit(vmov(high(single), low(ZEROS)));
    a.emit(mova(modes[0], shuffle::ZIP_32_LOW));
    a.emit(mova(modes[1], shuffle::ZIP_32_HIGH));
    a.emit(movxm(P(3), local(full::QUERIES)));
    if a.partner {
        drop_others(a);
    }
    each_chunk(a, tiles, P(0), |a| {
        a.emit(mova(count, 8));
        repeat(a, count, |a| {
            for (i, half) in [low(X(5)), high(X(5)), low(X(6)), high(X(6))]
                .into_iter()
                .enumerate()
            {
                a.emit(vlda(half, P(0), 256 * i as i32));
            }
            let [lo, hi] = modes;
            a.emit(vshuffle(X(7), X(5), X(6), lo));
            a.emit(vshuffle(X(8), X(5), X(6), hi));
            a.emit(vshuffle(Bm(0), X(7), X(8), lo));
            a.emit(vshuffle(Bm(1), X(7), X(8), hi));
            for (v, half, parts, rest, product) in [
                (Bm(0), low(X(0)), X(1), Bm(2), Bm(3)),
                (Bm(1), high(X(0)), X(4), Bm(4), Bm(5)),
            ] {
                a.emit(vconv_bf16(low(parts), v));
                a.emit(vconv_f32(rest, low(parts)));
                a.emit(vsub(rest, v, rest, MODE_ACC));
                a.emit(vconv_bf16(high(parts), rest));
                a.emit(vmul(product, parts, pair, MODE_BF16));
                a.emit(vmac(product, product, parts, single, MODE_BF16));
                a.emit(vconv_bf16(half, product));
            }
            a.emit(vst(low(X(0)), P(3), 0));
            a.emit(vst(high(X(0)), P(3), 32));
            a.emit(padds(P(3), 64));
            a.emit(padda(P(0), 32));
        });
    });
    if !a.partner {
        drop_others(a);
    }

    let block = a.label();
    a.bind(block);
    // Rows past the last of the last block are zeros, with scores far
    // below any.
    let whole = a.label();
    a.emit(mova(valid, (KEY_BLOCK / 4) as i32));
    a.emit(add_imm(test, blocks, -1));
    a.emit(jnz(test, whole));
    a.emit(mov(valid, last));
    a.emit(mova(scalar, 8));
    a.emit(sub(count, scalar, last));
    a.emit(jz(count, whole));
    a.emit(mova(scalar, 6));
    a.emit(lshl(scalar, last, scalar));
    a.emit(movxm(test, local(full::BIAS)));
    a.emit(add(scalar, scalar, test));
    a.emit(mov(P(3), scalar));
    a.emit(movxm(scalar, (-16384f32).to_bits()));
    a.emit(vbcst32(X(0), scalar));
    repeat(a, count, |a| {
        a.emit(vst(low(X(0)), P(3), 0));
        a.emit(vst(high(X(0)), P(3), 32));
        a.emit(padds(P(3), 64));
    });
    a.bind(whole);
    a.emit(mov(R(22), valid));

    // Rows of `k`: each 4, by each 8 columns, to `bf16`.
    let chunks = R(20);
    a.emit(mova(chunks, chunks_of_block()));
    a.emit(movxm(P(3), local(full::KEYS)));
    each_chunk(a, chunks, P(0), |a| {
        zero_past(a, P(0));
        a.emit(mov(P(2), P(3)));
        a.emit(mova(count, 8));
        repeat(a, count, |a| {
            for (i, acc) in [Bm(0), Bm(1)].into_iter().enumerate() {
                let [lo, hi] = halves(acc);
                a.emit(vlda_acc(lo, P(0), 512 * i as i32));
                a.emit(vlda_acc(hi, P(0), 512 * i as i32 + 256));
            }
            a.emit(vconv_bf16(low(X(0)), Bm(0)));
            a.emit(vconv_bf16(high(X(0)), Bm(1)));
            a.emit(vst(low(X(0)), P(2), 0));
            a.emit(vst(high(X(0)), P(2), 32));
            a.emit(padds(P(2), 512));
            a.emit(padda(P(0), 32));
        });
        a.emit(padds(P(3), 64));
    });

    // Rows of `v`: each 8, by each 8 columns, transposed to `bf16`.
    a.emit(mov(valid, R(22)));
    a.emit(mova(modes[0], shuffle::EVEN_32));
    a.emit(mova(modes[1], shuffle::ODD_32));
    a.emit(mova(chunks, chunks_of_block()));
    a.emit(movxm(P(3), local(full::VALUES)));
    each_pair(a, chunks, [P(0), P(1)], |a| {
        zero_past(a, P(0));
        zero_past(a, P(1));
        a.emit(mov(P(2), P(3)));
        a.emit(mova(count, 8));
        repeat(a, count, |a| {
            let rows = [X(0), X(1), X(2), X(3)];
            for (i, x) in rows.into_iter().enumerate() {
                let p = [P(0), P(1)][i / 2];
                let at = 512 * (i % 2) as i32;
                a.emit(vlda(low(x), p, at));
                a.emit(vlda(high(x), p, at + 256));
            }
            let temps = [X(4), X(5), X(6), X(7)];
            let columns = [Bm(0), Bm(1), Bm(2), Bm(3)];
            unshuffle(a, rows, temps, modes);
            unshuffle(a, temps, rows, modes);
            unshuffle(a, rows, columns, modes);
            a.emit(vconv_bf16(low(X(8)), columns[0]));
            a.emit(vconv_bf16(high(X(8)), columns[1]));
            a.emit(vconv_bf16(low(X(9)), columns[2]));
            a.emit(vconv_bf16(high(X(9)), columns[3]));
            for (x, at) in [(X(8), 0), (X(9), 256)] {
                a.emit(vst(low(x), P(2), at));
                a.emit(vst(high(x), P(2), at + 32));
            }
            a.emit(padds(P(2), 512));
            a.emit(padda(P(0), 32));
            a.emit(padda(P(1), 32));
        });
        a.emit(padds(P(3), 64));
    });

    // Each tile of queries.
    let scores: [Reg; 8] = std::array::from_fn(|i| Bm(10 + i as u8));
    a.emit(movxm(P(5), local(full::QUERIES)));
    a.emit(movxm(P(4), local(full::MOST)));
    a.emit(movxm(P(1), local(full::OUTPUTS)));
    a.emit(mov(tile, tiles));
    let each_tile = a.label();
    a.bind(each_tile);
    // Scores, by 8 columns at a time.
    a.emit(movxm(P(3), local(full::BIAS)));
    for (i, &s) in scores.iter().enumerate() {
        load_at(a, s, P(3), 64 * i as i32);
    }
    a.emit(movxm(P(0), local(full::KEYS)));
    a.emit(movxm(P(2), local(full::KEYS) + 256));
    a.emit(mova(count, 8));
    repeat(a, count, |a| {
        let q = X(8);
        a.emit(vldb(low(q), P(5), 0));
        a.emit(vldb(high(q), P(5), 32));
        for (i, &s) in scores.iter().enumerate() {
            let k = X(i as u8);
            if i < 4 {
                a.emit(vlda(low(k), P(0), 64 * i as i32));
                a.emit(vlda(high(k), P(0), 64 * i as i32 + 32));
            } else {
                a.emit(vldb_post(low(k), P(2), 32));
                a.emit(vldb_post(high(k), P(2), 32));
            }
            a.emit(vmac(s, s, k, q, MODE_MATRIX));
        }
        a.emit(padds(P(0), 512));
        a.emit(padds(P(2), 256));
        a.emit(padds(P(5), 64));
    });
    // The greatest of each query in `bf16`, in every lane of it.
    for i in 0..4 {
        a.emit(vconv_bf16(low(X(i)), scores[2 * i as usize]));
        a.emit(vconv_bf16(high(X(i)), scores[2 * i as usize + 1]));
    }
    a.emit(vmax_bf16(X(0), mask, X(0), X(1)));
    a.emit(vmax_bf16(X(2), mask, X(2), X(3)));
    a.emit(vmax_bf16(X(0), mask, X(0), X(2)));
    for bytes in [32, 16, 8] {
        a.emit(mova(shift, bytes));
        a.emit(vshift(X(1), X(0), X(0), shift));
        a.emit(vmax_bf16(X(0), mask, X(0), X(1)));
    }
    a.emit(movxm(P(3), local(full::SCORES)));
    for (i, &s) in scores.iter().enumerate() {
        store_at(a, s, P(3), 64 * i as i32);
    }
    a.emit(vlda(low(X(1)), P(4), 0));
    a.emit(vlda(high(X(1)), P(4), 32));
    a.emit(vmax_bf16(X(2), mask, X(1), X(0)));
    a.emit(jnz(mask, rescale));
    a.bind(rescaled);

    // Weights, two tiles at a time.
    a.emit(call_label(ready));
    let most = Bm(15);
    load_at(a, most, P(4), 64);
    a.emit(movxm(P(3), local(full::SCORES)));
    a.emit(movxm(P(2), local(full::WEIGHTS)));
    a.emit(mova(count, 4));
    repeat(a, count, |a| {
        for (t, s) in [(Bm(0), Bm(6)), (Bm(1), Bm(7))] {
            load(a, s, P(3));
            a.emit(vsub(t, s, most, MODE_ACC));
        }
        a.emit(call_label(exp));
        a.emit(vst(low(X(7)), P(2), 0));
        a.emit(vst(high(X(7)), P(2), 32));
        a.emit(padds(P(2), 64));
    });

    // Outputs, by 4 tiles of 4 columns at a time, then the sums.
    let weights = [X(0), X(1), X(2), X(3)];
    a.emit(movxm(P(3), local(full::WEIGHTS)));
    for (i, x) in weights.into_iter().enumerate() {
        a.emit(vlda(low(x), P(3), 64 * i as i32));
        a.emit(vlda(high(x), P(3), 64 * i as i32 + 32));
    }
    let ones = X(4);
    a.emit(movxm(P(3), local(full::CONSTANTS)));
    a.emit(vlda(low(ones), P(3), constant::ONES));
    a.emit(vlda(high(ones), P(3), constant::ONES + 32));
    a.emit(movxm(P(0), local(full::VALUES)));
    a.emit(movxm(P(3), local(full::VALUES) + 32));
    a.emit(mov(P(2), P(1)));
    a.emit(mova(count, 4));
    repeat(a, count, |a| {
        let outputs = [Bm(0), Bm(1), Bm(2), Bm(3)];
        for (j, &o) in outputs.iter().enumerate() {
            load_at(a, o, P(2), 64 * j as i32);
        }
        for (j, &o) in outputs.iter().enumerate() {
            for (c, &w) in weights.iter().enumerate() {
                let v = X(5 + ((4 * j + c) % 6) as u8);
                a.emit(vlda(low(v), P(0), 64 * (4 * j + c) as i32));
                a.emit(vldb_post(high(v), P(3), 64));
                a.emit(vmac(o, o, v, w, MODE_MATRIX));
            }
        }
        for (j, &o) in outputs.iter().enumerate() {
            store_at(a, o, P(2), 64 * j as i32);
        }
        a.emit(padds(P(2), 256));
        a.emit(padda(P(0), 1024));
    });
    load_at(a, Bm(0), P(2), 0);
    for w in weights {
        a.emit(vmac(Bm(0), Bm(0), ones, w, MODE_MATRIX));
    }
    store_at(a, Bm(0), P(2), 0);
    a.emit(padda(P(1), 17 * 64));
    a.emit(padda(P(4), 192));
    a.emit(add_imm(tile, tile, -1));
    a.emit(jnz(tile, each_tile));
    a.emit(add_imm(blocks, blocks, -1));
    a.emit(jnz(blocks, block));

    // Rows of the output: each tile of queries by the inverse of its sums,
    // turned into rows by 16 columns at a time.
    a.emit(mova(modes[0], shuffle::EVEN_32));
    a.emit(mova(modes[1], shuffle::ODD_32));
    a.emit(movxm(P(1), local(full::OUTPUTS)));
    a.emit(movxm(P(3), local(full::QUERIES)));
    a.emit(mov(tile, tiles));
    repeat(a, tile, |a| {
        let (sums, inverse, rest) = (Bm(8), Bm(9), Bm(10));
        let (pair, single) = (X(8), X(9));
        a.emit(mov(P(2), P(1)));
        a.emit(padda(P(2), 16 * 64));
        load_at(a, sums, P(2), 0);
        full_reciprocal(a, inverse, sums, rest);
        a.emit(vconv_bf16(low(pair), inverse));
        a.emit(vmov(high(pair), low(pair)));
        a.emit(vconv_f32(rest, low(pair)));
        a.emit(vsub(rest, inverse, rest, MODE_ACC));
        a.emit(vconv_bf16(low(single), rest));
        a.emit(vmov(high(single), low(ZEROS)));
        a.emit(mov(P(2), P(3)));
        a.emit(mova(count, 4));
        repeat(a, count, |a| {
            let x = [X(0), X(1), X(2), X(3)];
            for (j, &v) in x.iter().enumerate() {
                let (o, t) = (Bm(j as u8), Bm(4 + j as u8));
                load_at(a, o, P(1), 64 * j as i32);
                a.emit(vconv_bf16(low(v), o));
                a.emit(vconv_f32(t, low(v)));
                a.emit(vsub(t, o, t, MODE_ACC));
                a.emit(vconv_bf16(high(v), t));
                a.emit(vmul(t, v, pair, MODE_BF16));
                a.emit(vmac(t, t, v, single, MODE_BF16));
                a.emit(vmov_x(v, t));
            }
            let temps = [X(4), X(5), X(6), X(7)];
            unshuffle(a, x, temps, modes);
            unshuffle(a, temps, x, modes);
            for (q, v) in x.into_iter().enumerate() {
                a.emit(vst(low(v), P(2), 256 * q as i32));
                a.emit(vst(high(v), P(2), 256 * q as i32 + 32));
            }
            a.emit(padda(P(1), 256));
            a.emit(padds(P(2), 64));
        });
        a.emit(padda(P(1), 64));
        a.emit(padds(P(3), 1024));
    });
    // The output goes before the next command takes the buffers of input.
    a.emit(release(lock(lock::Y_FULL), ONE));
    a.emit(acquire(lock(lock::Y_FREE), MINUS_ONE));
    a.emit(release(lock(lock::Y_FREE), ONE));
    a.emit(jump(end));

    // `m` goes up: to the greatest of each query, and the outputs so far by
    // `2^(m - m')`, two parts at a time.
    a.bind(rescale);
    let (m, factor) = (X(1), X(7));
    a.emit(vlda(low(m), P(4), 128));
    a.emit(vlda(high(m), P(4), 160));
    a.emit(vmax_bf16(m, mask, m, X(0)));
    a.emit(vst(low(m), P(4), 128));
    a.emit(vst(high(m), P(4), 160));
    a.emit(movxm(P(3), local(full::CONSTANTS)));
    let (new, c182, c8, c192, old) = (Bm(6), Bm(7), Bm(8), Bm(9), Bm(10));
    for (acc, offset) in [
        (c182, constant::C182),
        (c8, constant::C8),
        (c192, constant::C192),
    ] {
        load_at(a, acc, P(3), offset);
    }
    a.emit(vconv_f32(new, low(m)));
    a.emit(vadd(c8, new, c8, MODE_ACC));
    a.emit(vconv_bf16(low(X(2)), c8));
    a.emit(vmov(high(X(2)), low(X(2))));
    a.emit(vst(low(X(2)), P(4), 0));
    a.emit(vst(high(X(2)), P(4), 32));
    load_at(a, old, P(4), 64);
    a.emit(vadd(new, new, c182, MODE_ACC));
    store_at(a, new, P(4), 64);
    a.emit(vsub(Bm(0), old, new, MODE_ACC));
    a.emit(vadd(Bm(0), Bm(0), c192, MODE_ACC));
    copy_acc(a, Bm(1), Bm(0));
    a.emit(call_label(ready));
    a.emit(call_label(exp));
    a.emit(mov(P(2), P(1)));
    a.emit(mova(count, 17));
    repeat(a, count, |a| {
        let (o, rest, parts) = (Bm(0), Bm(1), X(0));
        load_at(a, o, P(2), 0);
        a.emit(vconv_bf16(low(parts), o));
        a.emit(vconv_f32(rest, low(parts)));
        a.emit(vsub(rest, o, rest, MODE_ACC));
        a.emit(vconv_bf16(high(parts), rest));
        a.emit(vmul(o, parts, factor, MODE_BF16));
        store(a, o, P(2));
    });
    a.emit(jump(rescaled));

    a.bind(exp);
    full_exp(a);
    a.emit(ret());
    a.bind(ready);
    full_exp_ready(a);
    a.emit(ret());
    a.bind(zero);
    full_zero_past(a);
    a.emit(ret());
    a.bind(end);
}

/// Chunks of each of `k` and `v` in a block of a
/// [`FULL_ATTENTION`](command::FULL_ATTENTION).
const fn chunks_of_block() -> i32 {
    (KEY_BLOCK * 256 / CHUNK_BYTES) as i32
}

#[cfg(test)]
mod tests {
    use super::command::*;

    /// Assembling checks registers, and that the code fits: of the kernels
    /// of a language model, and of an encoder and a decoder, as Whisper's.
    /// Cores of all of them take full attention with their partners, but
    /// have no room for it.
    #[test]
    fn assembles() {
        let language = [MATRIX, GEMM, MAP, RMS_NORM, ROPE, ATTENTION];
        let paired = super::PAIRED_KERNEL;
        let encoder = [GEMM, MAP, LAYER_NORM, FULL_ATTENTION, paired];
        let decoder = [MATRIX, GEMM, MAP, LAYER_NORM, ATTENTION];
        let q4 = 1 << super::Q4_KERNEL;
        let kernels =
            |ids: &[u32]| (ids.iter().chain(&[LOAD, TIMES])).fold(0, |k, &id| k | 1 << id);
        let sets = [
            kernels(&language),
            kernels(&language) | q4,
            kernels(&encoder),
            kernels(&decoder),
        ];
        for kernels in sets {
            for (timing, bf16_activations) in [(false, false), (true, false), (true, true)] {
                // Products of 4-bit rows that count their time with `x` in
                // `bf16` take MATRIX or GEMM, not both: 32 bytes short.
                if kernels & q4 != 0 && timing && bf16_activations {
                    continue;
                }
                for arch in [super::Arch::Aie2, super::Arch::Aie2p] {
                    let desc = crate::SessionDesc {
                        timing,
                        bf16_activations,
                        ..Default::default()
                    };
                    super::program(&desc, arch, kernels);
                }
            }
        }
        let desc = crate::SessionDesc {
            timing: true,
            bf16_activations: true,
            ..Default::default()
        };
        let all = kernels(&decoder) | kernels(&encoder);
        assert!(!super::fits(&desc, super::Arch::Aie2, all));
    }
}
