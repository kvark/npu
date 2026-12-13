//! AIE2 instructions: slot encodings and pipeline stages, transcribed from
//! llvm-aie's TableGen description of the architecture.
//!
//! The core is a VLIW machine with an exposed pipeline: an instruction reads
//! its operands and writes its results in fixed stages after issue, and
//! nothing stalls on registers. Every [`Inst`] carries these stages, so
//! [`Assembler`](super::Assembler) can schedule without further knowledge.

/// A functional slot of a bundle. `Lng` takes both `Alu` and `Mv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Lda,
    Ldb,
    St,
    Alu,
    Mv,
    Lng,
    Vec,
}

/// A register. Vector and accumulator registers use the hardware numbering:
/// `W(2n)` and `W(2n + 1)` are the halves of `X(n)`, and `Am(2n)`,
/// `Am(2n + 1)` are the halves of `Bm(n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reg {
    /// 32-bit scalar.
    R(u8),
    /// 20-bit pointer.
    P(u8),
    /// Pointer modifier.
    M(u8),
    Lc,
    Ls,
    Le,
    /// 256-bit vector: `wl{n/2}` or `wh{n/2}`.
    W(u8),
    /// 512-bit vector.
    X(u8),
    /// 256-bit accumulator: `amll{n/4}`, `amlh{n/4}`, `amhl{n/4}`, `amhh{n/4}`.
    Am(u8),
    /// 512-bit accumulator: `bml{n/2}` or `bmh{n/2}`. On AIE2P, the
    /// quarter `n % 4` of `Dm(n / 4)`, from the lowest.
    Bm(u8),
    /// AIE2P: 1024-bit vector, `X(2n)` then `X(2n + 1)`.
    Y(u8),
    /// AIE2P: 1024-bit accumulator, the half `n % 2` of `Dm(n / 2)`.
    Cm(u8),
    /// AIE2P: 2048-bit accumulator, the only kind the multiplier writes.
    Dm(u8),
    /// AIE2P: index register for register offsets of memory accesses.
    Dj(u8),
    /// The link register: where a routine returns to.
    Lr,
}

use Reg::*;

/// Number of register units tracked for dependencies.
pub(super) const UNITS: usize = 80 + 24 + 40;

impl Reg {
    /// Smallest register pieces this register covers, for dependencies.
    pub(super) fn units(self) -> std::ops::Range<usize> {
        let (start, count) = match self {
            R(n) if n < 32 => (n as usize, 1),
            P(n) if n < 8 => (32 + n as usize, 1),
            M(n) if n < 8 => (40 + n as usize, 1),
            Lc => (48, 1),
            Ls => (49, 1),
            Le => (50, 1),
            W(n) if n < 24 => (80 + n as usize, 1),
            X(n) if n < 12 => (80 + 2 * n as usize, 2),
            Am(n) if n < 36 => (104 + n as usize, 1),
            Bm(n) if n < 20 => (104 + 2 * n as usize, 2),
            Y(n) if n < 6 => (80 + 4 * n as usize, 4),
            Cm(n) if n < 10 => (104 + 4 * n as usize, 4),
            Dm(n) if n < 5 => (104 + 8 * n as usize, 8),
            Dj(n) if n < 8 => (51 + n as usize, 1),
            Lr => (59, 1),
            _ => panic!("No register {self:?}"),
        };
        start..start + count
    }
}

/// What, besides registers, orders an instruction against others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Plain,
    /// Reads data memory through a pointer register. Accesses through
    /// different pointers are taken to be to different buffers.
    Load(u8),
    /// Writes data memory through a pointer register.
    Store(u8),
    /// Acquires or releases a lock: the core may stall here.
    Lock,
    /// Halts the core.
    Done,
    /// Jumps after five delay slots: to a label, or where a register says.
    Jump(Option<super::Label>),
}

/// Register file ports that instructions of different slots compete for.
pub(super) mod port {
    pub const R_WA: u16 = 1 << 0;
    pub const R_RV: u16 = 1 << 1;
    pub const RS_WM: u16 = 1 << 2;
    pub const P_WM: u16 = 1 << 3;
    pub const M_WM: u16 = 1 << 4;
    pub const P_RM: u16 = 1 << 5;
    pub const W_WA: u16 = 1 << 6;
    pub const W_WM: u16 = 1 << 7;
    pub const W_RS: u16 = 1 << 8;
    pub const CM_WA: u16 = 1 << 9;
    pub const CM_RM: u16 = 1 << 10;
    pub const CM_WM: u16 = 1 << 11;
    pub const SEMAPHORE: u16 = 1 << 12;
}

#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub slot: Slot,
    pub bits: u64,
    /// Registers written, with the stage the result lands in.
    pub defs: [Option<(Reg, u8)>; 2],
    /// Registers read, with the stage they are read in.
    pub uses: [Option<(Reg, u8)>; 4],
    /// Ports taken: mask, first cycle after issue, number of cycles.
    pub ports: [(u16, u8, u8); 3],
    pub kind: Kind,
}

impl Inst {
    pub(super) fn new(slot: Slot, bits: u64) -> Self {
        Self {
            slot,
            bits,
            defs: [None; 2],
            uses: [None; 4],
            ports: [(0, 0, 0); 3],
            kind: Kind::Plain,
        }
    }
    pub(super) fn def(mut self, reg: Reg, stage: u8) -> Self {
        *self.defs.iter_mut().find(|d| d.is_none()).unwrap() = Some((reg, stage));
        self
    }
    pub(super) fn uses(mut self, regs: &[Reg], stage: u8) -> Self {
        for &reg in regs {
            *self.uses.iter_mut().find(|u| u.is_none()).unwrap() = Some((reg, stage));
        }
        self
    }
    pub(super) fn port(mut self, mask: u16, cycle: u8, count: u8) -> Self {
        if mask != 0 {
            *self.ports.iter_mut().find(|p| p.0 == 0).unwrap() = (mask, cycle, count);
        }
        self
    }
    pub(super) fn kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }
}

/// `value` in a `width`-bit field at bit `lo`; signed or unsigned.
pub(super) fn field(value: i64, width: u32, lo: u32) -> u64 {
    assert!(
        -(1 << (width - 1)) <= value && value < 1 << width,
        "{value} does not fit {width} bits"
    );
    ((value as u64) & ((1 << width) - 1)) << lo
}

/// A byte offset in units of `scale` bytes.
pub(super) fn scaled(offset: i32, scale: i32) -> i64 {
    assert_eq!(
        offset % scale,
        0,
        "Offset {offset} is not a multiple of {scale}"
    );
    (offset / scale) as i64
}

fn r(reg: Reg) -> i64 {
    match reg {
        R(n) => n as i64,
        _ => panic!("{reg:?} is not a scalar register"),
    }
}
fn p(reg: Reg) -> i64 {
    match reg {
        P(n) => n as i64,
        _ => panic!("{reg:?} is not a pointer register"),
    }
}
fn w(reg: Reg) -> i64 {
    match reg {
        W(n) => n as i64,
        _ => panic!("{reg:?} is not a 256-bit vector register"),
    }
}
fn x(reg: Reg) -> i64 {
    match reg {
        X(n) => n as i64,
        _ => panic!("{reg:?} is not a 512-bit vector register"),
    }
}
fn m(reg: Reg) -> i64 {
    match reg {
        M(n) => n as i64,
        _ => panic!("{reg:?} is not a modifier register"),
    }
}
fn am(reg: Reg) -> i64 {
    match reg {
        Am(n) => n as i64,
        _ => panic!("{reg:?} is not a 256-bit accumulator"),
    }
}
fn bm(reg: Reg) -> i64 {
    match reg {
        Bm(n) => n as i64,
        _ => panic!("{reg:?} is not a 512-bit accumulator"),
    }
}

/// Operand code of a scalar register in moves (`mMvSclSrc`, `mMvSclDst`).
fn scalar(reg: Reg) -> i64 {
    match reg {
        R(n) => (n as i64) << 2,
        P(n) => (n as i64) << 4 | 0b0011,
        M(n) => (n as i64) << 2 | 0b10,
        Lc => 87,
        Ls => 7,
        Le => 71,
        _ => panic!("{reg:?} is not a scalar register"),
    }
}

/// Operand code of a scalar register in loads, stores and `mova`.
fn load_scalar(reg: Reg) -> i64 {
    match reg {
        R(n) => (n as i64) << 2,
        P(n) => (n as i64) << 4 | 0b1101,
        M(n) => (n as i64) << 2 | 0b10,
        Lc => 0b0010101,
        _ => panic!("{reg:?} can't be loaded"),
    }
}

/// Port that writes a scalar register: from memory and `mova`, or from moves.
fn write_port(reg: Reg, load: bool) -> u16 {
    match reg {
        R(_) if load => port::R_WA,
        P(_) => port::P_WM | if load { 0 } else { port::RS_WM },
        M(_) => port::M_WM | if load { 0 } else { port::RS_WM },
        _ if load => 0,
        _ => port::RS_WM,
    }
}

/// Group of a 256-bit register for `vmov` and conversions: {low, high} half
/// of an {even, odd} 512-bit register.
fn half_group(reg: Reg) -> (i64, i64) {
    let n = w(reg);
    ((n & 1) << 1 | (n >> 1) & 1, n >> 2)
}

// Scalar ALU.

fn alu(op: i64, d: Reg, a: Reg, b: Reg) -> Inst {
    let bits = field(r(a), 5, 15) | field(r(d), 5, 10) | field(r(b), 5, 5) | op as u64;
    Inst::new(Slot::Alu, bits).def(d, 1).uses(&[a, b], 1)
}
pub fn add(d: Reg, a: Reg, b: Reg) -> Inst {
    alu(0b00001, d, a, b)
}
pub fn sub(d: Reg, a: Reg, b: Reg) -> Inst {
    alu(0b00011, d, a, b)
}
pub fn or(d: Reg, a: Reg, b: Reg) -> Inst {
    alu(0b01011, d, a, b)
}
/// Logical shift left by `b`, right if negative.
pub fn lshl(d: Reg, a: Reg, b: Reg) -> Inst {
    alu(0b11011, d, a, b)
}
/// `d = a < b`, signed.
pub fn lt(d: Reg, a: Reg, b: Reg) -> Inst {
    alu(0b10101, d, a, b)
}
/// `d = a + imm`, from -64 to 63.
pub fn add_imm(d: Reg, a: Reg, imm: i32) -> Inst {
    assert!((-64..64).contains(&imm), "{imm} is out of range");
    let bits = field(r(a), 5, 15) | field(r(d), 5, 10) | field(imm as i64, 7, 3) | 0b110;
    Inst::new(Slot::Alu, bits).def(d, 1).uses(&[a], 1)
}

// Moves.

/// Any 32-bit constant, in the long slot.
pub fn movxm(d: Reg, imm: u32) -> Inst {
    let imm = imm as i64;
    let bits = field(imm >> 12, 20, 22) | field(scalar(d), 7, 15) | field(imm & 0xFFF, 12, 3) | 1;
    Inst::new(Slot::Lng, bits)
        .def(d, 1)
        .port(write_port(d, false), 0, 1)
}
/// An 11-bit signed constant, in the load slot.
pub fn mova(d: Reg, imm: i32) -> Inst {
    let bits = field(imm as i64, 11, 10) | field(load_scalar(d), 7, 1) | 1;
    Inst::new(Slot::Lda, bits)
        .def(d, 1)
        .port(write_port(d, true), 0, 1)
}
/// A 10-bit signed constant, in the move slot.
pub fn mov_imm(d: Reg, imm: i32) -> Inst {
    let imm = imm as i64;
    let bits = field(scalar(d), 7, 15) | field(imm >> 1, 9, 6) | 0b11 << 4 | field(imm & 1, 1, 3);
    Inst::new(Slot::Mv, bits | 0b100)
        .def(d, 1)
        .port(write_port(d, false), 0, 1)
}
pub fn mov(d: Reg, s: Reg) -> Inst {
    let bits = field(scalar(d), 7, 15) | field(scalar(s), 7, 8) | 0b1011_0010;
    let inst = Inst::new(Slot::Mv, bits).def(d, 1).uses(&[s], 1);
    inst.port(write_port(d, false), 0, 1).port(port::P_RM, 0, 1)
}
/// How conversions round: to the nearest, ties to even, for `mode`.
pub const ROUND_TO_EVEN: i32 = 12;

/// Sets the mode of rounding of conversions, such as [`vconv_bf16`], to
/// that in `s`. By default they round toward minus infinity.
pub fn mov_rounding(s: Reg) -> Inst {
    let bits = field(49, 7, 15) | field(scalar(s), 7, 8) | 0b1011_0010;
    let inst = Inst::new(Slot::Mv, bits)
        .uses(&[s], 1)
        .port(port::P_RM, 0, 1);
    inst.kind(Kind::Lock)
}
/// The 64-bit cycle counter of the tile, into `R(n + 1)` and `R(n)` for an
/// even `n` from 16. It keeps its place among memory accesses and locks.
pub fn mov_cycles(d: Reg) -> Inst {
    let R(n) = d else { panic!("{d:?} for cycles") };
    assert!(n >= 16 && n.is_multiple_of(2), "R({n}) for cycles");
    let bits = field((n as i64 - 16) / 2, 3, 15) | 0x132;
    let inst = Inst::new(Slot::Mv, bits).def(d, 1).def(R(n + 1), 1);
    inst.port(write_port(d, false), 0, 1).kind(Kind::Lock)
}

// Scalar memory. Offsets are in bytes.

/// `d = [ptr + offset]`.
pub fn lda(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 4), 6, 12) | 0b1010 << 8;
    let bits = bits | field(load_scalar(d), 7, 1) | 1;
    let inst = Inst::new(Slot::Lda, bits).def(d, 7).uses(&[ptr], 1);
    inst.port(write_port(d, true), 6, 1)
        .kind(Kind::Load(p(ptr) as u8))
}
/// `[ptr + offset] = s`.
pub fn st(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 4), 6, 12) | 0b1010 << 8;
    let bits = bits | field(load_scalar(s), 7, 1);
    let inst = Inst::new(Slot::St, bits).uses(&[s, ptr], 1);
    inst.port(port::R_RV | port::P_RM, 0, 1)
        .kind(Kind::Store(p(ptr) as u8))
}
/// `ptr += offset`, in the load A slot.
pub fn padda(ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 4), 10, 8) | 0b11 << 6 | 0b1110;
    Inst::new(Slot::Lda, bits).def(ptr, 1).uses(&[ptr], 1)
}
/// `ptr += offset`, in the store slot.
pub fn padds(ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 4), 10, 8) | 0b11 << 6 | 0b1101;
    Inst::new(Slot::St, bits).def(ptr, 1).uses(&[ptr], 1)
}

// Vector memory: 256 bits at a time, at 32-byte aligned addresses.

/// `d = [ptr + offset]`.
pub fn vlda(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 32), 6, 12) | 0b1010 << 8;
    let bits = bits | field(w(d), 5, 3) | 0b111;
    let inst = Inst::new(Slot::Lda, bits).def(d, 7).uses(&[ptr], 1);
    inst.port(port::W_WA, 6, 1).kind(Kind::Load(p(ptr) as u8))
}
/// `d = [ptr]; ptr += step`.
pub fn vlda_post(d: Reg, ptr: Reg, step: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(step, 32), 7, 11) | 0b110 << 8;
    let bits = bits | field(w(d), 5, 3) | 0b111;
    let inst = Inst::new(Slot::Lda, bits)
        .def(d, 7)
        .def(ptr, 1)
        .uses(&[ptr], 1);
    inst.port(port::W_WA, 6, 1).kind(Kind::Load(p(ptr) as u8))
}
/// `d = [ptr + offset]`, in the load B slot.
pub fn vldb(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 13) | field(scaled(offset, 32), 3, 10) | 0b011 << 7;
    let bits = bits | field(w(d), 5, 2) | 0b01;
    Inst::new(Slot::Ldb, bits)
        .def(d, 7)
        .uses(&[ptr], 1)
        .kind(Kind::Load(p(ptr) as u8))
}
/// `d = [ptr]; ptr += step`, in the load B slot.
pub fn vldb_post(d: Reg, ptr: Reg, step: i32) -> Inst {
    let bits = field(p(ptr), 3, 13) | field(scaled(step, 32), 4, 9) | 0b01 << 7;
    let bits = bits | field(w(d), 5, 2) | 0b01;
    let inst = Inst::new(Slot::Ldb, bits).def(d, 7).def(ptr, 1);
    inst.uses(&[ptr], 1).kind(Kind::Load(p(ptr) as u8))
}
/// `d` = the 64 nibbles at `[ptr]` as bytes, the low nibble of each byte
/// first; `ptr += step`. In the load B slot.
pub fn vldb_unpack(d: Reg, ptr: Reg, step: Reg) -> Inst {
    let bits = field(p(ptr), 3, 13) | field(m(step), 3, 10) | 0b011 << 7;
    let bits = bits | field(x(d), 4, 3);
    let inst = Inst::new(Slot::Ldb, bits).def(d, 7).def(ptr, 1);
    inst.uses(&[ptr, step], 1).kind(Kind::Load(p(ptr) as u8))
}
/// `[ptr + offset] = s`.
pub fn vst(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 32), 6, 12) | 0b1010 << 8;
    let bits = bits | field(w(s), 5, 3) | 0b111;
    let inst = Inst::new(Slot::St, bits)
        .uses(&[s, ptr], 1)
        .port(port::W_RS, 0, 1);
    inst.kind(Kind::Store(p(ptr) as u8))
}
/// `d = [ptr + offset]`, for an accumulator: eight `f32` lanes.
pub fn vlda_acc(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 32), 6, 12) | 0b1010 << 8;
    let bits = bits | field(am(d), 6, 2) | 0b10;
    let inst = Inst::new(Slot::Lda, bits).def(d, 7).uses(&[ptr], 1);
    inst.port(port::CM_WM, 6, 1).kind(Kind::Load(p(ptr) as u8))
}
/// `[ptr + offset] = s`, for an accumulator: eight `f32` lanes.
pub fn vst_acc(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 18) | field(scaled(offset, 32), 6, 12) | 0b1010 << 8;
    let bits = bits | field(am(s), 6, 2) | 0b01;
    let inst = Inst::new(Slot::St, bits)
        .uses(&[s, ptr], 1)
        .port(port::CM_RM, 0, 1);
    inst.kind(Kind::Store(p(ptr) as u8))
}

// Vector moves.

/// Sets all 32 lanes of `d` to the low 16 bits of `s`.
pub fn vbcst16(d: Reg, s: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | 0b010 << 15 | field(r(s), 5, 10) | 0b0000111101;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::W_WM, 1, 1)
}
/// 16 lanes of a 32-bit scalar.
pub fn vbcst32(d: Reg, s: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | 0b100 << 15 | field(r(s), 5, 10) | 0b0000111101;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::W_WM, 1, 1)
}
/// Between 512-bit registers, vector or accumulator, bit for bit.
pub fn vmov_x(d: Reg, s: Reg) -> Inst {
    let (dst, write) = match d {
        Bm(n) => ((n as i64) << 1 | 1, port::CM_WM),
        X(n) => ((n as i64) << 2, port::W_WM),
        _ => panic!("{d:?} is not a 512-bit register"),
    };
    let src = match s {
        Bm(n) => (n as i64) << 4,
        X(n) => 0b11000 << 4 | n as i64,
        _ => panic!("{s:?} is not a 512-bit register"),
    };
    let bits = field(dst, 6, 16) | field(src, 9, 6) | 0b110110;
    let inst = Inst::new(Slot::Mv, bits).def(d, 2).uses(&[s], 1);
    match s {
        Bm(_) => inst.port(port::CM_RM, 0, 1).port(write, 1, 1),
        _ => inst.port(write, 1, 1),
    }
}

/// An operation on 16 lanes of 32 bits, in the move slot.
fn lanes32(op: u64, d: Reg, a: Reg, b: Reg) -> Inst {
    lanes(op, d, a, b, 0b10)
}
/// An operation on lanes of `size` (16 bits 0b01, 32 bits 0b10).
fn lanes(op: u64, d: Reg, a: Reg, b: Reg, size: u64) -> Inst {
    let bits = field(x(d), 4, 18) | op << 10 | field(x(a), 4, 6) | field(x(b), 4, 2) | size;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[a, b], 1)
        .port(port::W_WM, 1, 1)
}
/// `d = a - b`, as integers.
pub fn vsub32(d: Reg, a: Reg, b: Reg) -> Inst {
    lanes32(0b00000010, d, a, b)
}
/// `d = min(a, b)`, as signed integers or, unless `signed`, unsigned ones.
/// `mask` gets a bit per lane: whether `a >= b`. It must be `R(16..24)`.
pub fn vmin(d: Reg, mask: Reg, a: Reg, b: Reg, signed: bool) -> Inst {
    let code = r(mask) - 16;
    assert!((0..8).contains(&code), "{mask:?} cannot take a mask");
    let op = field(code, 3, 5) | 0b10000 | signed as u64;
    lanes32(op, d, a, b).def(mask, 2).port(port::RS_WM, 1, 1)
}
/// `d = max(a, b)` of 32 lanes of `bf16`. `mask` gets a bit per lane:
/// whether `a < b`. It must be `R(16..24)`.
pub fn vmax_bf16(d: Reg, mask: Reg, a: Reg, b: Reg) -> Inst {
    let code = r(mask) - 16;
    assert!((0..8).contains(&code), "{mask:?} cannot take a mask");
    lanes(field(code, 3, 5) | 0b10110, d, a, b, 0b01)
        .def(mask, 2)
        .port(port::RS_WM, 1, 1)
}
/// Rearranges the 1024 bits of `a` and `b` as the shuffle mode in `mode`
/// says, see [`shuffle`], into a vector or an accumulator.
pub fn vshuffle(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let (dst, write) = match d {
        X(n) => (n as i64 * 2, port::W_WM),
        // `bml{n/2}` and `bmh{n/2}`
        Bm(n) if n % 2 == 0 => (n as i64 + 1, port::CM_WM),
        Bm(n) => (n as i64 + 16, port::CM_WM),
        _ => panic!("{d:?} is not a 512-bit register"),
    };
    let bits = field(dst, 5, 17) | field(r(mode), 5, 10);
    let bits = bits | field(x(a), 4, 6) | field(x(b), 4, 2) | 0b11;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[a, b, mode], 1)
        .port(write, 1, 1)
}
/// Bytes `shift..shift + 64` of `a` followed by `b`.
pub fn vshift(d: Reg, a: Reg, b: Reg, shift: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | 0b010 << 15 | field(r(shift), 5, 10);
    let bits = bits | field(x(a), 4, 6) | field(x(b), 4, 2) | 0b11;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[a, b, shift], 1)
        .port(port::W_WM, 1, 1)
}

/// Shuffle modes.
pub mod shuffle {
    /// The low 16 bits of every 32: even 16-bit lanes of `a`, then of `b`.
    pub const EVEN_16: i32 = 2;
    /// Even 32-bit lanes of `a`, then of `b`.
    pub const EVEN_32: i32 = 4;
    /// Odd 32-bit lanes of `a`, then of `b`.
    pub const ODD_32: i32 = 5;
    /// Even 128-bit lanes of `a`, then of `b`.
    pub const EVEN_128: i32 = 8;
    /// Odd 128-bit lanes of `a`, then of `b`.
    pub const ODD_128: i32 = 9;
    /// 32-bit lanes of `a` and `b` in turn, from the first 8 of each.
    pub const ZIP_32_LOW: i32 = 16;
    /// 32-bit lanes of `a` and `b` in turn, from the last 8 of each.
    pub const ZIP_32_HIGH: i32 = 17;
    /// 8-bit lanes of `a` and `b` in turn, from the first 32 of each.
    pub const ZIP_8_LOW: i32 = 20;
    /// 8-bit lanes of `a` and `b` in turn, from the last 32 of each.
    pub const ZIP_8_HIGH: i32 = 21;
    /// 128-bit lanes of `a` and `b` in turn, from the first two of each.
    pub const ZIP_128_LOW: i32 = 12;
    /// 128-bit lanes of `a` and `b` in turn, from the last two of each.
    pub const ZIP_128_HIGH: i32 = 13;
    /// The low half of `a`, then that of `b`.
    pub const ZIP_256_LOW: i32 = 10;
    /// The high half of `a`, then that of `b`.
    pub const ZIP_256_HIGH: i32 = 11;
}

/// Between 256-bit registers.
pub fn vmov(d: Reg, s: Reg) -> Inst {
    let ((dg, dn), (sg, sn)) = (half_group(d), half_group(s));
    let bits = field(dg << 5 | dn << 2, 7, 15) | field((0b110000 | sg) << 3 | sn, 9, 6) | 0b111010;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::W_WM, 1, 1)
}

/// 16 lanes of `f32` to `bf16`, rounding as the control register says.
pub fn vconv_bf16(d: Reg, s: Reg) -> Inst {
    let bits = field(w(d), 5, 16) | field(bm(s), 5, 3) | 0b111;
    let inst = Inst::new(Slot::St, bits).def(d, 2).uses(&[s], 1);
    inst.port(port::CM_RM, 0, 1).port(port::W_WA, 1, 1)
}
/// 16 lanes of `bf16` to `f32`.
pub fn vconv_f32(d: Reg, s: Reg) -> Inst {
    let (group, n) = half_group(s);
    let bits = field(bm(d), 5, 17) | field(group << 3 | n, 5, 6) | 0b111110;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::CM_WM, 1, 1)
}

// Vector math, in `f32` accumulators. `mode` holds the multiplier
// configuration, see [`MODE_BF16_ELEMENTWISE`].

/// Lanes `i` of the product accumulate `a[i] * b[i] + a[i + 16] * b[i + 16]`.
pub const MODE_BF16_ELEMENTWISE: i32 = 0x3C;
/// Plain `f32` lanes, for adding and subtracting accumulators.
pub const MODE_F32: i32 = 0x1C;

/// `d = acc + a * b`.
pub fn vmac(d: Reg, acc: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = field(r(mode), 5, 21) | field(bm(acc), 5, 16) | field(x(a), 4, 12);
    let bits = bits | field(x(b), 4, 8) | field(bm(d), 5, 3) | 0b001;
    let inst = Inst::new(Slot::Vec, bits).def(d, 6).uses(&[a, b, mode], 1);
    inst.uses(&[acc], 3)
        .port(port::R_RV, 0, 1)
        .port(port::CM_WA, 5, 1)
}
/// `d = acc - a * b`.
pub fn vmsc(d: Reg, acc: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let mut inst = vmac(d, acc, a, b, mode);
    inst.bits ^= 0b100;
    inst
}
/// `d = a * b`.
pub fn vmul(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = field(r(mode), 5, 21) | 0b11111 << 16 | field(x(a), 4, 12);
    let bits = bits | field(x(b), 4, 8) | field(bm(d), 5, 3) | 0b001;
    let inst = Inst::new(Slot::Vec, bits).def(d, 6).uses(&[a, b, mode], 1);
    inst.port(port::R_RV, 0, 1).port(port::CM_WA, 5, 1)
}

fn vacc(op: u64, d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = field(r(mode), 5, 21) | field(bm(a), 5, 16) | field(bm(b), 5, 8);
    let inst = Inst::new(Slot::Vec, bits | field(bm(d), 5, 3) | op);
    let inst = inst.def(d, 6).uses(&[a, b], 3).uses(&[mode], 1);
    inst.port(port::R_RV, 0, 1)
        .port(port::CM_RM, 2, 1)
        .port(port::CM_WA, 5, 1)
}
/// `d = a + b`.
pub fn vadd(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    vacc(0b010, d, a, b, mode)
}
/// `d = a - b`.
pub fn vsub(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    vacc(0b110, d, a, b, mode)
}

// Synchronization and control.

/// Waits until lock `id` is at least `-value`, then adds `value`. A core
/// sees its own tile's locks from 48 on.
pub fn acquire(id: u8, value: Reg) -> Inst {
    let bits = field(id as i64, 6, 14) | 0b0001 << 10 | field(r(value), 5, 5) | 0b00100;
    let inst = Inst::new(Slot::Alu, bits).uses(&[value], 1);
    inst.port(port::SEMAPHORE, 1, 4).kind(Kind::Lock)
}
/// Adds `value` to lock `id`.
pub fn release(id: u8, value: Reg) -> Inst {
    let bits = field(id as i64, 6, 14) | field(r(value), 5, 5) | 0b00100;
    let inst = Inst::new(Slot::Alu, bits).uses(&[value], 1);
    inst.port(port::SEMAPHORE, 1, 4).kind(Kind::Lock)
}
pub fn done() -> Inst {
    Inst::new(Slot::Alu, 0b10000).kind(Kind::Done)
}
pub fn jump(target: super::Label) -> Inst {
    Inst::new(Slot::Lng, 0b10).kind(Kind::Jump(Some(target)))
}
/// Calls the routine at `target`, which [`ret`] leaves.
pub fn call_label(target: super::Label) -> Inst {
    Inst::new(Slot::Lng, 0b100).kind(Kind::Jump(Some(target)))
}
/// Calls the routine at the address in `target`, which [`ret`] leaves.
/// Calls don't nest.
pub fn call(target: Reg) -> Inst {
    let bits = field(p(target), 3, 7) | 0b010_1000;
    Inst::new(Slot::Alu, bits)
        .uses(&[target], 1)
        .kind(Kind::Jump(None))
}
/// Returns from a routine.
pub fn ret() -> Inst {
    Inst::new(Slot::Alu, 0b11_0000).kind(Kind::Jump(None))
}
/// Jumps if `cond` is not zero.
pub fn jnz(cond: Reg, target: super::Label) -> Inst {
    let bits = field(r(cond), 5, 37) | 0b1_0000_0000_0000_0110;
    Inst::new(Slot::Lng, bits)
        .uses(&[cond], 1)
        .kind(Kind::Jump(Some(target)))
}
/// Jumps if `cond` is zero.
pub fn jz(cond: Reg, target: super::Label) -> Inst {
    let bits = field(r(cond), 5, 37) | 0b0110;
    Inst::new(Slot::Lng, bits)
        .uses(&[cond], 1)
        .kind(Kind::Jump(Some(target)))
}

/// Puts a jump's target, a byte address, into its encoding.
pub(super) fn set_target(bits: u64, address: usize) -> u64 {
    bits | field(address as i64, 20, 17)
}

/// A bundle in the 128-bit format, which has every slot.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bundle {
    pub lda: Option<u64>,
    pub ldb: Option<u64>,
    pub st: Option<u64>,
    pub alu: Option<u64>,
    pub mv: Option<u64>,
    pub lng: Option<u64>,
    pub vec: Option<u64>,
}

impl Bundle {
    pub(super) fn slot(&mut self, slot: Slot) -> Option<&mut Option<u64>> {
        let (alu_mv, lng) = (self.alu.is_some() || self.mv.is_some(), self.lng.is_some());
        match slot {
            Slot::Lda => Some(&mut self.lda),
            Slot::Ldb => Some(&mut self.ldb),
            Slot::St => Some(&mut self.st),
            Slot::Vec => Some(&mut self.vec),
            Slot::Alu if !lng => Some(&mut self.alu),
            Slot::Mv if !lng => Some(&mut self.mv),
            Slot::Lng if !alu_mv => Some(&mut self.lng),
            _ => None,
        }
        .filter(|s| s.is_none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle(insts: &[Inst]) -> Vec<u8> {
        sized(insts, 16)
    }

    fn sized(insts: &[Inst], size: u8) -> Vec<u8> {
        let mut b = Bundle::default();
        for inst in insts {
            *b.slot(inst.slot).unwrap() = Some(inst.bits);
        }
        b.encode(crate::aie2::Arch::Aie2, size)
    }

    /// Bundles as Peano encodes them.
    #[test]
    fn matches_peano() {
        assert_eq!(
            bundle(&[mova(R(0), 0x20), movxm(P(4), 0x78000)]),
            [
                0xc0, 0x03, 0x00, 0x10, 0x00, 0x18, 0xe2, 0x01, 0, 0, 0, 0x08, 0, 0x04, 0, 0
            ]
        );
        assert_eq!(
            bundle(&[mova(R(1), -1), movxm(P(0), 0x7c000)]),
            [
                0xc0, 0x03, 0x00, 0x10, 0x00, 0x18, 0xf0, 0x01, 0, 0, 0, 0x48, 0xe0, 0xff, 0, 0
            ]
        );
        assert_eq!(
            sized(&[vldb_unpack(X(2), P(0), M(0))], 4),
            [0x19, 0x80, 0x0c, 0x38]
        );
        assert_eq!(
            sized(&[vldb_unpack(X(11), P(7), M(7))], 4),
            [0x19, 0xc0, 0xee, 0x3f]
        );
        assert_eq!(
            sized(&[vshuffle(X(4), X(2), X(0), R(1))], 4),
            [0x79, 0x90, 0x00, 0x1a]
        );
        assert_eq!(
            sized(&[vshuffle(Bm(2), X(0), X(0), R(0))], 4),
            [0x79, 0x00, 0xc0, 0x18]
        );
        assert_eq!(
            sized(&[vshuffle(Bm(1), X(0), X(0), R(0))], 4),
            [0x79, 0x00, 0x40, 0x1c]
        );
        assert_eq!(sized(&[vmov_x(X(0), Bm(3))], 4), [0xd9, 0x86, 0x01, 0x18]);
        assert_eq!(sized(&[mov_cycles(R(24))], 4), [0x59, 0x26, 0x40, 0x18]);
        // mov crRnd, r5
        assert_eq!(sized(&[mov_rounding(R(5))], 4), [0x59, 0x96, 0x12, 0x1b]);
        let mut call = call_label(crate::aie2::Assembler::default().label());
        call.bits = set_target(call.bits, 0x1230);
        assert_eq!(sized(&[call], 6), [0x15, 0x01, 0x00, 0x18, 0x09, 0x00]);
    }
}
