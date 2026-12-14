//! AIE2P instructions: slot encodings and pipeline stages, transcribed from
//! llvm-aie's TableGen description of the architecture, as
//! [`super::super::isa`] does for AIE2. Instructions of the same name do the
//! same, but immediates are narrower, and the multiplier and the adder take
//! and write only 2048-bit accumulators, [`Dm`].
//!
//! Registers keep the numbering of [`Reg`]: `Bm(4k)` to `Bm(4k + 3)` are
//! the quarters of `Dm(k)` from the lowest, and `Cm(2k)`, `Cm(2k + 1)` its
//! halves.

pub use super::super::isa::{Inst, Kind, Reg, Slot};
use super::super::isa::{Reg::*, field, scaled};

/// Register file ports that instructions of different slots compete for.
mod port {
    /// Scalars from loads and `mova`.
    pub const R_WA: u16 = 1 << 0;
    /// Scalars from moves.
    pub const L_WM: u16 = 1 << 1;
    /// Scalars into moves.
    pub const L_RM: u16 = 1 << 2;
    pub const P_WM: u16 = 1 << 3;
    pub const M_WM: u16 = 1 << 4;
    pub const P_RM: u16 = 1 << 5;
    /// Scalars into stores.
    pub const R_RS: u16 = 1 << 6;
    /// Vectors from the load A slot and conversions.
    pub const QEY_WA: u16 = 1 << 7;
    /// Vectors from the load B slot.
    pub const QEY_WB: u16 = 1 << 8;
    /// Vectors into stores.
    pub const QEY_RS: u16 = 1 << 9;
    /// Accumulators from loads and moves.
    pub const DM_WM: u16 = 1 << 10;
    /// Accumulators into moves and the adder.
    pub const DM_RM: u16 = 1 << 11;
    pub const LOCK: u16 = 1 << 12;
    pub const DJ_WM: u16 = 1 << 13;
    pub const M_RA: u16 = 1 << 14;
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
fn m(reg: Reg) -> i64 {
    match reg {
        M(n) => n as i64,
        _ => panic!("{reg:?} is not a modifier register"),
    }
}
fn dj(reg: Reg) -> i64 {
    match reg {
        Dj(n) => n as i64,
        _ => panic!("{reg:?} is not an index register"),
    }
}
fn x(reg: Reg) -> i64 {
    match reg {
        X(n) if n < 12 => n as i64,
        _ => panic!("{reg:?} is not a 512-bit vector register"),
    }
}
fn y(reg: Reg) -> i64 {
    match reg {
        Y(n) if n < 6 => n as i64,
        _ => panic!("{reg:?} is not a 1024-bit vector register"),
    }
}
/// `mWa` and the like: `wl` and `wh` of even and odd `X`.
fn w(reg: Reg) -> i64 {
    match reg {
        W(n) if n < 24 => {
            let (x, high) = (n as i64 / 2, n as i64 % 2);
            (x / 2) << 2 | (x % 2) << 1 | (1 - high)
        }
        _ => panic!("{reg:?} is not a 256-bit vector register"),
    }
}
/// `mBMm`.
fn bm(reg: Reg) -> i64 {
    match reg {
        Bm(n) if n < 20 => ((n as i64 / 4) << 2) | (n as i64 % 4),
        _ => panic!("{reg:?} is not a 512-bit accumulator"),
    }
}
/// `mCMm`.
fn cm(reg: Reg) -> i64 {
    match reg {
        Cm(n) if n < 10 => ((n as i64 / 2) << 1) | (n as i64 % 2),
        _ => panic!("{reg:?} is not a 1024-bit accumulator"),
    }
}
fn dm(reg: Reg) -> i64 {
    match reg {
        Dm(n) if n < 5 => n as i64,
        _ => panic!("{reg:?} is not a 2048-bit accumulator"),
    }
}
/// `mMvBMXDst` and `mMvBMXSrc`.
fn bm_or_x(reg: Reg) -> i64 {
    match reg {
        Bm(n) if n < 20 => (n as i64 / 4) << 3 | (n as i64 % 4) << 1,
        X(n) if n < 12 => (n as i64 >> 1) << 3 | (n as i64 & 1) << 2 | 1,
        _ => panic!("{reg:?} is not a 512-bit register"),
    }
}

/// Operand code of a scalar register in moves (`mMvSclDst`, `mMvSclSrc`).
fn scalar(reg: Reg) -> i64 {
    match reg {
        R(n) => (n as i64) << 2 | 0b01,
        P(n) => (n as i64) << 4 | 0b0110,
        M(n) => (n as i64) << 4,
        Dj(n) => (n as i64) << 4 | 0b1000,
        _ => panic!("{reg:?} is not a scalar register"),
    }
}
/// Operand code of a scalar register in loads and stores (`mLdaScl`,
/// `mSclSt`).
fn load_scalar(reg: Reg) -> i64 {
    match reg {
        R(n) => (n as i64) << 2 | 0b10,
        P(n) => (n as i64) << 4 | 0b0011,
        M(n) => (n as i64) << 4,
        Dj(n) => (n as i64) << 4 | 0b1000,
        Lr => 0b0000111,
        _ => panic!("{reg:?} can't be loaded"),
    }
}
/// Operand code of a scalar register in `mova` (`mLdaCg`).
fn mova_scalar(reg: Reg) -> i64 {
    match reg {
        R(n) => (n as i64) << 2,
        P(n) => (n as i64) << 4 | 0b1101,
        M(n) => (n as i64) << 4 | 0b0010,
        Dj(n) => (n as i64) << 4 | 0b1010,
        _ => panic!("{reg:?} can't take a constant"),
    }
}

/// Port that writes a scalar register: from memory and `mova`, or from moves.
fn write_port(reg: Reg, load: bool) -> u16 {
    match reg {
        R(_) if load => port::R_WA,
        R(_) => port::L_WM,
        P(_) => port::P_WM,
        M(_) => port::M_WM,
        Dj(_) => port::DJ_WM,
        _ => 0,
    }
}

/// Port that a move reads a scalar register through.
fn read_port(reg: Reg) -> u16 {
    match reg {
        R(_) => port::L_RM,
        P(_) => port::P_RM,
        _ => 0,
    }
}

// Scalar ALU: as on AIE2.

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
/// An 11-bit signed constant, in the load A slot.
pub fn mova(d: Reg, imm: i32) -> Inst {
    let bits = field(imm as i64, 11, 9) | field(mova_scalar(d), 7, 2);
    Inst::new(Slot::Lda, bits)
        .def(d, 1)
        .port(write_port(d, true), 0, 1)
}
/// An 11-bit signed constant, in the move slot.
pub fn mov_imm(d: Reg, imm: i32) -> Inst {
    let bits = field(scalar(d), 7, 15) | field(imm as i64, 11, 4) | 0b0101;
    Inst::new(Slot::Mv, bits)
        .def(d, 1)
        .port(write_port(d, false), 0, 1)
}
pub fn mov(d: Reg, s: Reg) -> Inst {
    let bits = field(scalar(d), 7, 15) | field(scalar(s), 7, 8) | 0b0000_0111;
    let inst = Inst::new(Slot::Mv, bits).def(d, 1).uses(&[s], 1);
    inst.port(write_port(d, false) | read_port(s), 0, 1)
}
/// How conversions round: to the nearest, ties to even, for `mode`.
pub const ROUND_TO_EVEN: i32 = 12;

/// Sets the mode of rounding of conversions, such as [`vconv_bf16`], to
/// that in `s`.
pub fn mov_rounding(s: Reg) -> Inst {
    const CR_RND: i64 = 0b1111011;
    let bits = field(CR_RND, 7, 15) | field(scalar(s), 7, 8) | 0b0000_0111;
    let inst = Inst::new(Slot::Mv, bits)
        .uses(&[s], 1)
        .port(read_port(s), 0, 1);
    inst.kind(Kind::Lock)
}
/// The 64-bit cycle counter of the tile, into `R(n + 1)` and `R(n)` for an
/// even `n`. It keeps its place among memory accesses and locks.
pub fn mov_cycles(d: Reg) -> Inst {
    let R(n) = d else { panic!("{d:?} for cycles") };
    assert!(n.is_multiple_of(2), "R({n}) for cycles");
    let bits = field(n as i64 / 2, 4, 18) | 0xA57;
    let inst = Inst::new(Slot::Mv, bits).def(d, 1).def(R(n + 1), 1);
    inst.port(port::L_WM, 0, 1).kind(Kind::Lock)
}

// Scalar memory. Offsets are in bytes.

/// The 4-bit offset of loads and stores, in units of `scale` bytes.
fn offset4(offset: i32, scale: i32) -> u64 {
    let units = scaled(offset, scale);
    assert!(
        (-8..8).contains(&units),
        "Offset {offset} is out of range for {scale}-byte steps"
    );
    field(units, 4, 13)
}

fn load(slot: Slot, bits: u64, d: Reg, ptr: Reg, port: u16) -> Inst {
    let inst = Inst::new(slot, bits).def(d, 7).uses(&[ptr], 1);
    inst.port(port, 6, 1).kind(Kind::Load(p(ptr) as u8))
}

/// `d = [ptr + offset]`, from -32 to 28.
pub fn lda(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 4) | 0b01 << 11;
    let bits = bits | field(load_scalar(d), 7, 4) | 0b1101;
    load(Slot::Lda, bits, d, ptr, write_port(d, true))
}
/// `d = [ptr + index]`.
pub fn lda_index(d: Reg, ptr: Reg, index: Reg) -> Inst {
    let bits = field(p(ptr), 3, 17) | field(dj(index), 3, 14);
    let bits = bits | field(load_scalar(d), 7, 4) | 0b1101;
    load(Slot::Lda, bits, d, ptr, write_port(d, true)).uses(&[index], 1)
}
/// `[ptr + offset] = s`, from -32 to 28.
pub fn st(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 4) | 0b01 << 11;
    let bits = bits | field(load_scalar(s), 7, 4) | 0b0011;
    let read = match s {
        R(_) => port::R_RS,
        Lr => 0,
        _ => port::P_RM,
    };
    let inst = Inst::new(Slot::St, bits).uses(&[s, ptr], 1);
    inst.port(read, 0, 1).kind(Kind::Store(p(ptr) as u8))
}
/// `ptr += offset`, in the load A slot: a multiple of 64 from -512 to 448.
pub fn padda(ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 64) | 0x18CF;
    Inst::new(Slot::Lda, bits).def(ptr, 1).uses(&[ptr], 1)
}
/// `ptr += offset`, in the store slot: a multiple of 64 from -512 to 448.
pub fn padds(ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 64) | 0x18B6;
    Inst::new(Slot::St, bits).def(ptr, 1).uses(&[ptr], 1)
}
/// `ptr += modifier`, in the load A slot.
pub fn padda_by(ptr: Reg, modifier: Reg) -> Inst {
    let bits = field(p(ptr), 3, 17) | field(m(modifier), 3, 14) | 0x10CF;
    let inst = Inst::new(Slot::Lda, bits)
        .def(ptr, 1)
        .uses(&[ptr, modifier], 1);
    inst.port(port::M_RA, 0, 1)
}
/// `ptr += modifier`, in the store slot.
pub fn padds_by(ptr: Reg, modifier: Reg) -> Inst {
    let bits = field(p(ptr), 3, 17) | field(m(modifier), 3, 14) | 0x10B6;
    Inst::new(Slot::St, bits)
        .def(ptr, 1)
        .uses(&[ptr, modifier], 1)
}

// Vector memory, at addresses aligned to the size.

/// `d = [ptr + offset]`, 256 bits: a multiple of 32 from -256 to 224.
pub fn vlda(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 32) | 0b01 << 11;
    let bits = bits | field(w(d), 5, 6) | 0b110011;
    load(Slot::Lda, bits, d, ptr, port::QEY_WA)
}
/// `d = [ptr + index]`, 256 bits.
pub fn vlda_index(d: Reg, ptr: Reg, index: Reg) -> Inst {
    let bits = field(p(ptr), 3, 17) | field(dj(index), 3, 14);
    let bits = bits | field(w(d), 5, 6) | 0b110011;
    load(Slot::Lda, bits, d, ptr, port::QEY_WA).uses(&[index], 1)
}
/// `d = [ptr]; ptr += step`, 256 bits: a multiple of 32 from -256 to 224.
pub fn vlda_post(d: Reg, ptr: Reg, step: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(step, 32) | 0b11 << 11;
    let bits = bits | field(w(d), 5, 6) | 0b110011;
    load(Slot::Lda, bits, d, ptr, port::QEY_WA).def(ptr, 1)
}
/// `d = [ptr + offset]`, 512 bits into a vector or an accumulator: a
/// multiple of 64 from -512 to 448.
pub fn vlda_x(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let base = field(p(ptr), 3, 17) | offset4(offset, 64) | 0b01 << 11;
    match d {
        X(_) => load(
            Slot::Lda,
            base | field(x(d), 4, 7) | 0b0110111,
            d,
            ptr,
            port::QEY_WA,
        ),
        _ => load(
            Slot::Lda,
            base | field(bm(d), 5, 6) | 0b101011,
            d,
            ptr,
            port::DM_WM,
        ),
    }
}
/// `d = [ptr + index]`, 512 bits into a vector or an accumulator.
pub fn vlda_x_index(d: Reg, ptr: Reg, index: Reg) -> Inst {
    let base = field(p(ptr), 3, 17) | field(dj(index), 3, 14);
    let inst = match d {
        X(_) => load(
            Slot::Lda,
            base | field(x(d), 4, 7) | 0b0110111,
            d,
            ptr,
            port::QEY_WA,
        ),
        _ => load(
            Slot::Lda,
            base | field(bm(d), 5, 6) | 0b101011,
            d,
            ptr,
            port::DM_WM,
        ),
    };
    inst.uses(&[index], 1)
}
/// `d = [ptr + offset]`, 256 bits, in the load B slot.
pub fn vldb(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 14) | offset4(offset, 32) >> 3 | 0b01 << 8;
    let bits = bits | field(w(d), 5, 3) | 0b001;
    load(Slot::Ldb, bits, d, ptr, port::QEY_WB)
}
/// `d = [ptr]; ptr += step`, 256 bits, in the load B slot.
pub fn vldb_post(d: Reg, ptr: Reg, step: i32) -> Inst {
    let bits = field(p(ptr), 3, 14) | offset4(step, 32) >> 3 | 0b11 << 8;
    let bits = bits | field(w(d), 5, 3) | 0b001;
    load(Slot::Ldb, bits, d, ptr, port::QEY_WB).def(ptr, 1)
}
/// `d = [ptr + offset]`, 512 bits, in the load B slot.
pub fn vldb_x(d: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 14) | offset4(offset, 64) >> 3 | 0b01 << 8;
    let bits = bits | field(x(d), 4, 4) | 0b1101;
    load(Slot::Ldb, bits, d, ptr, port::QEY_WB)
}
/// `d = [ptr]; ptr += step`, 512 bits, in the load B slot.
pub fn vldb_x_post(d: Reg, ptr: Reg, step: i32) -> Inst {
    let bits = field(p(ptr), 3, 14) | offset4(step, 64) >> 3 | 0b11 << 8;
    let bits = bits | field(x(d), 4, 4) | 0b1101;
    load(Slot::Ldb, bits, d, ptr, port::QEY_WB).def(ptr, 1)
}
/// `d` = the 128 nibbles at `[ptr]` as bytes, the low nibble of each byte
/// first, as the unpacking mode says; `ptr += step`. In the load B slot.
pub fn vldb_unpack(d: Reg, ptr: Reg, step: Reg) -> Inst {
    let bits = field(p(ptr), 3, 14) | field(m(step), 3, 11) | 0b010 << 8;
    let bits = bits | field(y(d), 3, 5) | 0b00011;
    let inst = load(Slot::Ldb, bits, d, ptr, port::QEY_WB).def(ptr, 1);
    inst.uses(&[step], 1)
}

fn store(bits: u64, s: Reg, ptr: Reg, read: u16) -> Inst {
    let inst = Inst::new(Slot::St, bits).uses(&[s, ptr], 1);
    inst.port(read, 0, 1).kind(Kind::Store(p(ptr) as u8))
}

/// `[ptr + offset] = s`, 256 bits: a multiple of 32 from -256 to 224.
pub fn vst(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let bits = field(p(ptr), 3, 17) | offset4(offset, 32) | 0b01 << 11;
    store(bits | field(w(s), 5, 6) | 0b010101, s, ptr, port::QEY_RS)
}
/// `[ptr + index] = s`, 256 bits.
pub fn vst_index(s: Reg, ptr: Reg, index: Reg) -> Inst {
    let bits = field(p(ptr), 3, 17) | field(dj(index), 3, 14);
    store(bits | field(w(s), 5, 6) | 0b010101, s, ptr, port::QEY_RS).uses(&[index], 1)
}
/// `[ptr + offset] = s`, 512 bits of a vector or an accumulator: a
/// multiple of 64 from -512 to 448.
pub fn vst_x(s: Reg, ptr: Reg, offset: i32) -> Inst {
    let base = field(p(ptr), 3, 17) | offset4(offset, 64) | 0b01 << 11;
    match s {
        X(_) => store(base | field(x(s), 4, 7) | 0b0100110, s, ptr, port::QEY_RS),
        _ => store(base | field(bm(s), 5, 6) | 0b001101, s, ptr, port::DM_RM),
    }
}
/// `[ptr + index] = s`, 512 bits of a vector or an accumulator.
pub fn vst_x_index(s: Reg, ptr: Reg, index: Reg) -> Inst {
    let base = field(p(ptr), 3, 17) | field(dj(index), 3, 14);
    let inst = match s {
        X(_) => store(base | field(x(s), 4, 7) | 0b0100110, s, ptr, port::QEY_RS),
        _ => store(base | field(bm(s), 5, 6) | 0b001101, s, ptr, port::DM_RM),
    };
    inst.uses(&[index], 1)
}

// Vector moves.

/// Sets all 32 lanes of `d` to the low 16 bits of `s`.
pub fn vbcst16(d: Reg, s: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | field(r(s), 5, 13) | 0xB97;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::L_RM, 0, 1)
}
/// 16 lanes of a 32-bit scalar.
pub fn vbcst32(d: Reg, s: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | field(r(s), 5, 13) | 0x1397;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::L_RM, 0, 1)
}
/// Between 512-bit registers, vector or accumulator, bit for bit.
pub fn vmov_x(d: Reg, s: Reg) -> Inst {
    let bits = field(bm_or_x(d), 6, 16) | field(bm_or_x(s), 6, 10) | 0x97;
    let inst = Inst::new(Slot::Mv, bits).def(d, 2).uses(&[s], 1);
    let inst = match s {
        Bm(_) => inst.port(port::DM_RM, 0, 1),
        _ => inst,
    };
    match d {
        Bm(_) => inst.port(port::DM_WM, 1, 1),
        _ => inst,
    }
}
/// Between 256-bit registers.
pub fn vmov(d: Reg, s: Reg) -> Inst {
    let bits = field(w(d), 5, 17) | field(w(s), 5, 11) | 0x117;
    Inst::new(Slot::Mv, bits).def(d, 2).uses(&[s], 1)
}
/// Between 1024-bit accumulators.
pub fn vmov_cm(d: Reg, s: Reg) -> Inst {
    let bits = field(cm(d), 4, 18) | field(cm(s), 4, 12) | 0x457;
    let inst = Inst::new(Slot::Mv, bits).def(d, 2).uses(&[s], 1);
    inst.port(port::DM_RM, 0, 1).port(port::DM_WM, 1, 1)
}
/// Between 2048-bit accumulators, in the vector slot.
pub fn vmov_dm(d: Reg, s: Reg) -> Inst {
    let bits = field(dm(d), 3, 18) | field(dm(s), 3, 15) | 0x74;
    Inst::new(Slot::Vec, bits).def(d, 6).uses(&[s], 4)
}

/// An operation on lanes of two vectors, in the move slot.
fn lanes(op: u64, d: Reg, a: Reg, b: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | field(x(a), 4, 14) | field(x(b), 4, 10) | op;
    Inst::new(Slot::Mv, bits).def(d, 2).uses(&[a, b], 1)
}
/// `d = a - b`, as 32-bit integers.
pub fn vsub32(d: Reg, a: Reg, b: Reg) -> Inst {
    lanes(0x36B, d, a, b)
}
/// Sets the control register `vaddsign0` or, with `sign1`, `vaddsign1`,
/// which say whether [`vmin`] compares signed integers.
pub fn mov_sign(sign1: bool, signed: bool) -> Inst {
    let dst = (sign1 as i64) << 6 | 0b010011;
    let bits = field(dst, 7, 15) | field(signed as i64, 11, 4) | 0b0101;
    Inst::new(Slot::Mv, bits).kind(Kind::Lock)
}
/// `d = min(a, b)` of 16 lanes of 32-bit integers, signed as the control
/// register `vaddsign0` or `vaddsign1` says, see [`mov_sign`]. `R(16)` gets a bit per lane:
/// whether `a >= b`.
pub fn vmin(d: Reg, a: Reg, b: Reg, sign1: bool) -> Inst {
    lanes(0b0001100010 | (sign1 as u64) << 4, d, a, b)
        .def(R(16), 2)
        .port(port::L_WM, 1, 1)
}
/// `d = max(a, b)` of 16 lanes of 32-bit integers, signed as for [`vmin`].
/// `R(16)` gets a bit per lane: whether `a < b`.
pub fn vmax(d: Reg, a: Reg, b: Reg, sign1: bool) -> Inst {
    lanes(0b0010000010 | (sign1 as u64) << 4, d, a, b)
        .def(R(16), 2)
        .port(port::L_WM, 1, 1)
}
/// `d = max(a, b)` of 32 lanes of `bf16`. `R(16)` gets a bit per lane:
/// whether `a < b`.
pub fn vmax_bf16(d: Reg, a: Reg, b: Reg) -> Inst {
    lanes(0x367, d, a, b).def(R(16), 2).port(port::L_WM, 1, 1)
}
/// Rearranges the 1024 bits of `a` and `b` as the shuffle mode in `mode`
/// says, into a vector or an accumulator of `Dm(0)` to `Dm(3)`.
pub fn vshuffle(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let (dst, op) = match d {
        X(_) => (x(d), 0b00011),
        Bm(n) if n < 16 => (bm(d), 0b01110),
        _ => panic!("{d:?} can't take a shuffle"),
    };
    let bits = field(dst, 4, 18) | field(x(a), 4, 14) | field(x(b), 4, 10);
    let inst = Inst::new(Slot::Mv, bits | field(r(mode), 5, 5) | op);
    let inst = inst.def(d, 2).uses(&[a, b, mode], 1).port(port::L_RM, 0, 1);
    match d {
        Bm(_) => inst.port(port::DM_WM, 1, 1),
        _ => inst,
    }
}
/// Bytes `shift..shift + 64` of `a` followed by `b`.
pub fn vshift(d: Reg, a: Reg, b: Reg, shift: Reg) -> Inst {
    let bits = field(x(d), 4, 18) | field(x(a), 4, 14) | field(x(b), 4, 10);
    Inst::new(Slot::Mv, bits | field(r(shift), 5, 5) | 0b10110)
        .def(d, 2)
        .uses(&[a, b, shift], 1)
        .port(port::L_RM, 0, 1)
}

/// 16 lanes of `f32` to `bf16`, rounding as the control register says.
pub fn vconv_bf16(d: Reg, s: Reg) -> Inst {
    let bits = field(w(d), 5, 15) | field(bm(s), 5, 6) | 0b101100;
    let inst = Inst::new(Slot::St, bits).def(d, 2).uses(&[s], 1);
    inst.port(port::DM_RM, 0, 1).port(port::QEY_WA, 1, 1)
}
/// 32 lanes of `f32` to `bf16`, rounding as the control register says.
pub fn vconv_bf16_x(d: Reg, s: Reg) -> Inst {
    let bits = field(x(d), 4, 16) | 0b00100 << 11 | field(cm(s), 4, 7) | 0b0101100;
    let inst = Inst::new(Slot::St, bits).def(d, 2).uses(&[s], 1);
    inst.port(port::DM_RM, 0, 1).port(port::QEY_WA, 1, 1)
}
/// 16 lanes of `bf16` to `f32`.
pub fn vconv_f32(d: Reg, s: Reg) -> Inst {
    let bits = field(bm(d), 5, 17) | field(w(s), 5, 11) | 0x197;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::DM_WM, 1, 1)
}
/// 32 lanes of `bf16` to `f32`.
pub fn vconv_f32_x(d: Reg, s: Reg) -> Inst {
    let bits = field(cm(d), 4, 18) | field(x(s), 4, 12) | 0xC57;
    Inst::new(Slot::Mv, bits)
        .def(d, 2)
        .uses(&[s], 1)
        .port(port::DM_WM, 1, 1)
}

// Vector math, in 2048-bit accumulators of `f32`. `mode` holds the
// multiplier configuration, see [`MODE_BF16`].

/// Lanes `i` of the product accumulate `a[i] * b[i]`, for 32 lanes of
/// `bf16`: the same configuration as AIE2's two-term one. Also for adding
/// and subtracting accumulators.
pub const MODE_BF16: i32 = 0x3C;
/// The product of two 8 x 8 matrices of signed bytes, row by row, into the
/// 64 words of the accumulator: `d[8 i + n] = sum of a[8 i + k] * b[8 k + n]`,
/// with [`vmac_int`] and [`vmul_int`].
pub const MODE_INT8: i32 = 0x308;

fn vmul_bits(d: Reg, acc: u64, a: Reg, b: Reg, mode: Reg) -> u64 {
    field(r(mode), 5, 21) | field(dm(d), 3, 18) | acc << 15 | field(x(a), 4, 11) | field(x(b), 4, 7)
}
/// `d = acc + a * b`.
pub fn vmac(d: Reg, acc: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = vmul_bits(d, dm(acc) as u64, a, b, mode) | 0b0000101;
    let inst = Inst::new(Slot::Vec, bits).def(d, 6).uses(&[a, b, mode], 1);
    inst.uses(&[acc], 4)
}
/// `d = acc + a * b`, of integers: for [`MODE_INT8`].
pub fn vmac_int(d: Reg, acc: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let mut inst = vmac(d, acc, a, b, mode);
    inst.bits &= !1;
    inst
}
/// `d = a * b`, of integers: for [`MODE_INT8`].
pub fn vmul_int(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let mut inst = vmul(d, a, b, mode);
    inst.bits &= !1;
    inst
}
/// `d = acc - a * b`.
pub fn vmsc(d: Reg, acc: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let mut inst = vmac(d, acc, a, b, mode);
    inst.bits |= 0b1000;
    inst
}
/// `d = a * b`.
pub fn vmul(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = vmul_bits(d, 0b111, a, b, mode) | 0b0000101;
    Inst::new(Slot::Vec, bits).def(d, 6).uses(&[a, b, mode], 1)
}

fn vacc(op: u64, d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    let bits = field(r(mode), 5, 21) | field(dm(d), 3, 18) | field(dm(a), 3, 15);
    let inst = Inst::new(Slot::Vec, bits | field(dm(b), 3, 12) | op);
    let inst = inst.def(d, 6).uses(&[a, b], 4).uses(&[mode], 1);
    inst.port(port::DM_RM, 3, 1)
}
/// `d = a + b`.
pub fn vadd(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    vacc(0b0000_1111_0101, d, a, b, mode)
}
/// `d = a - b`.
pub fn vsub(d: Reg, a: Reg, b: Reg, mode: Reg) -> Inst {
    vacc(0b0000_1111_1101, d, a, b, mode)
}

// Synchronization and control.

/// Waits until lock `id` is at least `-value`, then adds `value`. A core
/// sees its own tile's locks from 48 on.
pub fn acquire(id: u8, value: Reg) -> Inst {
    let bits = field(id as i64, 6, 14) | 0b0001 << 10 | field(r(value), 5, 5) | 0b10000;
    let inst = Inst::new(Slot::Alu, bits).uses(&[value], 1);
    inst.port(port::LOCK, 0, 4).kind(Kind::Lock)
}
/// Adds `value` to lock `id`.
pub fn release(id: u8, value: Reg) -> Inst {
    let bits = field(id as i64, 6, 14) | field(r(value), 5, 5) | 0b10000;
    let inst = Inst::new(Slot::Alu, bits).uses(&[value], 1);
    inst.port(port::LOCK, 0, 4).kind(Kind::Lock)
}
pub fn done() -> Inst {
    Inst::new(Slot::Alu, 1 << 12).kind(Kind::Done)
}
pub fn jump(target: super::super::Label) -> Inst {
    Inst::new(Slot::Lng, 0b10).kind(Kind::Jump(Some(target)))
}
/// Calls the routine at `target`, which [`ret`] leaves.
pub fn call_label(target: super::super::Label) -> Inst {
    Inst::new(Slot::Lng, 0b100).kind(Kind::Jump(Some(target)))
}
/// Calls the routine at the address in `target`, which [`ret`] leaves.
/// Calls nest only if [`Lr`] gets kept and put back.
pub fn call(target: Reg) -> Inst {
    let bits = 0b11 << 13 | field(p(target), 3, 7);
    Inst::new(Slot::Alu, bits)
        .uses(&[target], 1)
        .port(port::P_RM, 0, 1)
        .kind(Kind::Jump(None))
}
/// Returns from a routine, to where [`Lr`] says.
pub fn ret() -> Inst {
    let inst = Inst::new(Slot::Alu, 0b101 << 12).uses(&[Lr], 1);
    inst.kind(Kind::Jump(None))
}
/// Jumps if `cond` is not zero.
pub fn jnz(cond: Reg, target: super::super::Label) -> Inst {
    let bits = field(r(cond), 5, 37) | 1 << 16 | 0b0110;
    Inst::new(Slot::Lng, bits)
        .uses(&[cond], 1)
        .kind(Kind::Jump(Some(target)))
}
/// Jumps if `cond` is zero.
pub fn jz(cond: Reg, target: super::super::Label) -> Inst {
    let bits = field(r(cond), 5, 37) | 0b0110;
    Inst::new(Slot::Lng, bits)
        .uses(&[cond], 1)
        .kind(Kind::Jump(Some(target)))
}
