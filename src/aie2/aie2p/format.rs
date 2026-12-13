//! AIE2P bundle formats, as for AIE2 in `super::super::format`.
//!
//! The table comes from llvm-aie's `AIE2PCompositeFormats.td`, through
//! `llvm-tblgen --dump-json`: each format lists its fields from the most
//! significant bit.

use super::super::{
    format::{B, Field, S},
    isa::Slot::{self, *},
};

pub(in crate::aie2) fn width(slot: Slot) -> u32 {
    match slot {
        Lda | St | Alu => 20,
        Ldb => 17,
        Mv => 22,
        Lng => 42,
        Vec => 26,
    }
}

/// The no-operation of each slot, for slots a format has but a bundle
/// leaves empty.
pub(in crate::aie2) fn nop(slot: Slot) -> u64 {
    match slot {
        Lda => 0x2CF,
        Ldb => 0x4,
        St => 0x2B6,
        Alu | Lng => 0,
        Mv => 0x1A57,
        Vec => 0x70,
    }
}

#[rustfmt::skip]
pub(in crate::aie2) const FORMATS: [(u8, &[Field]); 77] = [
    (2, &[B(16, 0b0)]),
    (4, &[B(5, 0b10), S(Alu), B(7, 0b11000)]),
    (4, &[B(5, 0b0), S(Lda), B(7, 0b11000)]),
    (4, &[B(5, 0b111), S(Ldb), B(10, 0b11000)]),
    (4, &[B(5, 0b11), S(Mv), B(5, 0b11000)]),
    (4, &[B(5, 0b1), S(St), B(7, 0b11000)]),
    (4, &[S(Vec), B(6, 0b1000)]),
    (6, &[S(Alu), S(Mv), B(6, 0b100100)]),
    (6, &[S(Lda), S(Alu), B(8, 0b101100)]),
    (6, &[S(Lda), S(Ldb), B(11, 0b111100)]),
    (6, &[S(Lda), S(Mv), B(6, 0b10100)]),
    (6, &[S(Lda), S(St), B(8, 0b1100)]),
    (6, &[S(Ldb), B(3, 0b0), S(Alu), B(8, 0b11100)]),
    (6, &[S(Ldb), B(3, 0b0), S(Mv), B(6, 0b110100)]),
    (6, &[S(Ldb), B(3, 0b0), S(St), B(8, 0b1001100)]),
    (6, &[S(Lng), B(6, 0b100)]),
    (6, &[S(St), S(Alu), B(8, 0b1011100)]),
    (8, &[B(10, 0b0), S(Alu), B(2, 0b1), S(Vec), B(6, 0b100010)]),
    (8, &[S(Lda), S(Ldb), S(Alu), B(7, 0b10010)]),
    (8, &[S(Lda), S(Ldb), S(St), B(7, 0b110010)]),
    (8, &[S(Lda), B(12, 0b100), S(Vec), B(6, 0b100010)]),
    (8, &[B(5, 0b0), S(Ldb), B(10, 0b0), S(Vec), B(6, 0b100010)]),
    (8, &[B(5, 0b0), S(Mv), B(5, 0b110), S(Vec), B(6, 0b100010)]),
    (8, &[S(St), S(Ldb), S(Alu), B(7, 0b1010010)]),
    (8, &[S(St), B(10, 0b0), S(Mv), B(12, 0b10)]),
    (8, &[S(St), B(12, 0b10), S(Vec), B(6, 0b100010)]),
    (10, &[B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(6, 0b11010)]),
    (10, &[S(Lda), B(6, 0b0), S(Alu), S(Mv), B(12, 0b100010111010)]),
    (10, &[S(Lda), B(6, 0b0), S(Alu), B(2, 0b0), S(Vec), B(6, 0b101010)]),
    (10, &[S(Lda), B(1, 0b0), S(Ldb), B(8, 0b0), S(Mv), B(12, 0b111010111010)]),
    (10, &[S(Lda), B(1, 0b0), S(Ldb), B(10, 0b11101), S(Vec), B(6, 0b1010)]),
    (10, &[S(Lda), B(6, 0b0), S(Lng), B(12, 0b10111010)]),
    (10, &[S(Lda), B(1, 0b0), S(Mv), B(5, 0b10), S(Vec), B(6, 0b1010)]),
    (10, &[S(Lda), B(1, 0b0), S(St), B(12, 0b0), S(Alu), B(7, 0b1111010)]),
    (10, &[S(Lda), B(1, 0b0), S(St), B(5, 0b0), S(Mv), B(12, 0b1010111010)]),
    (10, &[S(Lda), B(1, 0b0), S(St), B(7, 0b1001), S(Vec), B(6, 0b1010)]),
    (10, &[B(4, 0b0), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(12, 0b100000111010)]),
    (10, &[B(4, 0b0), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b10), S(Vec), B(6, 0b101010)]),
    (10, &[B(4, 0b0), S(Ldb), B(5, 0b0), S(Lng), B(12, 0b111010)]),
    (10, &[B(4, 0b0), S(Ldb), S(Mv), B(5, 0b110), S(Vec), B(6, 0b1010)]),
    (10, &[B(5, 0b0), S(Lng), B(1, 0b0), S(Vec), B(6, 0b11010)]),
    (10, &[S(St), B(6, 0b0), S(Alu), S(Mv), B(12, 0b100100111010)]),
    (10, &[S(St), B(6, 0b0), S(Alu), B(2, 0b1), S(Vec), B(6, 0b101010)]),
    (10, &[S(St), B(1, 0b0), S(Ldb), B(8, 0b0), S(Mv), B(12, 0b11010111010)]),
    (10, &[S(St), B(1, 0b0), S(Ldb), B(10, 0b1), S(Vec), B(6, 0b1010)]),
    (10, &[S(St), B(6, 0b0), S(Lng), B(12, 0b100111010)]),
    (10, &[S(St), B(1, 0b0), S(Mv), B(5, 0b100), S(Vec), B(6, 0b1010)]),
    (12, &[S(Lda), B(1, 0b0), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(6, 0b110)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(12, 0b100010110110)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), S(St), B(14, 0b100110110)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b11), S(Vec), B(6, 0b100110)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Lng), B(12, 0b10110110)]),
    (12, &[S(Lda), S(Ldb), S(Mv), B(5, 0b10), S(Vec), B(6, 0b100110)]),
    (12, &[S(Lda), S(Ldb), S(St), B(5, 0b0), S(Mv), B(12, 0b11110110)]),
    (12, &[S(Lda), S(Ldb), B(1, 0b0), S(St), B(6, 0b1110), S(Vec), B(6, 0b100110)]),
    (12, &[S(Lda), B(1, 0b0), S(Lng), B(1, 0b0), S(Vec), B(6, 0b110)]),
    (12, &[S(Lda), B(1, 0b0), S(St), B(1, 0b0), S(Alu), S(Mv), B(12, 0b100001110110)]),
    (12, &[S(Lda), B(1, 0b0), S(St), B(1, 0b0), S(Alu), B(2, 0b0), S(Vec), B(6, 0b100110)]),
    (12, &[S(Lda), B(1, 0b0), S(St), B(1, 0b0), S(Lng), B(12, 0b1110110)]),
    (12, &[S(Ldb), S(Alu), S(Mv), B(5, 0b11010), S(Vec), B(6, 0b100110)]),
    (12, &[S(Ldb), S(Lng), B(5, 0b1010), S(Vec), B(6, 0b100110)]),
    (12, &[S(St), B(1, 0b0), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(6, 0b10110)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(12, 0b100000110110)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b1), S(Vec), B(6, 0b100110)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Lng), B(12, 0b110110)]),
    (12, &[S(St), S(Ldb), S(Mv), B(5, 0b110), S(Vec), B(6, 0b100110)]),
    (12, &[S(St), B(1, 0b0), S(Lng), B(1, 0b0), S(Vec), B(6, 0b10110)]),
    (14, &[S(Lda), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(St), B(12, 0b1111110)]),
    (14, &[S(Lda), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(6, 0b1110)]),
    (14, &[S(Lda), S(Ldb), S(Alu), B(2, 0b0), S(St), B(1, 0b0), S(Vec), B(6, 0b101110)]),
    (14, &[S(Lda), S(Ldb), S(Lng), B(1, 0b0), S(St), B(12, 0b1111110)]),
    (14, &[S(Lda), S(Ldb), S(Lng), B(1, 0b0), S(Vec), B(6, 0b1110)]),
    (14, &[S(Lda), S(St), B(18, 0b1), S(Mv), S(Vec), B(6, 0b101110)]),
    (14, &[S(St), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(6, 0b11110)]),
    (14, &[S(St), S(Ldb), S(Lng), B(1, 0b0), S(Vec), B(6, 0b11110)]),
    (16, &[S(Lda), S(Ldb), S(St), B(1, 0b0), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(1, 0b1)]),
    (16, &[S(Lda), S(Ldb), S(St), B(1, 0b0), S(Lng), B(1, 0b0), S(Vec), B(1, 0b1)]),
];
