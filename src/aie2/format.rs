//! Bundle formats: from 16 to 128 bits, holding different sets of slots.
//!
//! The table comes from llvm-aie's `AIE2CompositeFormats.td`: each format
//! lists its fields from the most significant bit.

use super::{
    Arch,
    isa::{
        Bundle,
        Slot::{self, *},
    },
};

#[derive(Clone, Copy)]
pub(super) enum Field {
    Slot(Slot),
    /// Fixed bits: their count, and value.
    Bits(u8, u16),
}
pub(super) use Field::{Bits as B, Slot as S};

#[rustfmt::skip]
const FORMATS: [(u8, &[Field]); 77] = [
    (2, &[B(16, 0b1)]),
    (4, &[S(Vec), B(2, 0b0), B(4, 0b1001)]),
    (4, &[B(5, 0b1), S(St), B(2, 0b1), B(4, 0b1001)]),
    (4, &[B(5, 0b11), S(Mv), B(1, 0b1), B(4, 0b1001)]),
    (4, &[B(5, 0b111), S(Ldb), B(7, 0b1), B(4, 0b1001)]),
    (4, &[B(5, 0b0), S(Lda), B(2, 0b1), B(4, 0b1001)]),
    (4, &[B(5, 0b10), S(Alu), B(3, 0b1), B(4, 0b1001)]),
    (6, &[S(St), S(Alu), B(4, 0b111), B(3, 0b101)]),
    (6, &[S(Lng), B(3, 0b10), B(3, 0b101)]),
    (6, &[B(5, 0b1), S(Ldb), S(St), B(3, 0b0), B(3, 0b101)]),
    (6, &[B(5, 0b0), S(Ldb), S(Mv), B(2, 0b0), B(3, 0b101)]),
    (6, &[B(5, 0b10), S(Ldb), S(Alu), B(4, 0b0), B(3, 0b101)]),
    (6, &[S(Lda), S(St), B(3, 0b110), B(3, 0b101)]),
    (6, &[S(Lda), S(Mv), B(2, 0b1), B(3, 0b101)]),
    (6, &[S(Lda), S(Ldb), B(8, 0b1111), B(3, 0b101)]),
    (6, &[S(Lda), S(Alu), B(4, 0b11), B(3, 0b101)]),
    (8, &[S(St), B(11, 0b10), S(Vec), B(2, 0b10), B(4, 0b11)]),
    (8, &[S(St), B(9, 0b0), S(Mv), B(8, 0b0), B(4, 0b11)]),
    (8, &[B(5, 0b0), S(Mv), B(5, 0b110), S(Vec), B(2, 0b10), B(4, 0b11)]),
    (8, &[B(5, 0b0), S(Ldb), B(11, 0b0), S(Vec), B(2, 0b10), B(4, 0b11)]),
    (8, &[S(St), S(Ldb), S(Alu), B(3, 0b101), B(4, 0b11)]),
    (8, &[S(Lda), B(11, 0b100), S(Vec), B(2, 0b10), B(4, 0b11)]),
    (8, &[S(Lda), S(Ldb), S(St), B(2, 0b11), B(4, 0b11)]),
    (8, &[S(Lda), S(Ldb), S(Alu), B(3, 0b1), B(4, 0b11)]),
    (8, &[B(10, 0b0), S(Alu), B(2, 0b1), S(Vec), B(2, 0b10), B(4, 0b11)]),
    (8, &[B(10, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b100), B(4, 0b11)]),
    (10, &[S(St), S(Mv), B(5, 0b100), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[S(St), B(5, 0b0), S(Alu), B(2, 0b1), S(Vec), B(2, 0b10), B(4, 0b1011)]),
    (10, &[S(St), B(5, 0b0), S(Lng), B(1, 0b0), B(7, 0b10011), B(4, 0b1011)]),
    (10, &[S(St), B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b10011), B(4, 0b1011)]),
    (10, &[S(St), S(Ldb), B(5, 0b0), B(6, 0b1), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[S(St), S(Ldb), B(9, 0b0), S(Mv), B(8, 0b1101011), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Ldb), S(Mv), B(5, 0b110), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b10), S(Vec), B(2, 0b10), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Ldb), B(5, 0b0), S(Lng), B(1, 0b0), B(7, 0b11), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b11), B(4, 0b1011)]),
    (10, &[S(Lda), S(St), B(6, 0b1001), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[S(Lda), S(St), B(4, 0b0), S(Mv), B(8, 0b101011), B(4, 0b1011)]),
    (10, &[S(Lda), S(St), B(11, 0b0), S(Alu), B(3, 0b111), B(4, 0b1011)]),
    (10, &[S(Lda), S(Mv), B(5, 0b10), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[S(Lda), S(Ldb), B(11, 0b11101), S(Vec), B(2, 0b0), B(4, 0b1011)]),
    (10, &[S(Lda), S(Ldb), B(9, 0b0), S(Mv), B(8, 0b11101011), B(4, 0b1011)]),
    (10, &[S(Lda), B(5, 0b0), S(Alu), B(2, 0b0), S(Vec), B(2, 0b10), B(4, 0b1011)]),
    (10, &[S(Lda), B(5, 0b0), S(Lng), B(1, 0b0), B(7, 0b1011), B(4, 0b1011)]),
    (10, &[S(Lda), B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b1011), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Lng), B(1, 0b0), S(Vec), B(2, 0b1), B(4, 0b1011)]),
    (10, &[B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(2, 0b1), B(4, 0b1011)]),
    (12, &[S(St), S(Lng), B(1, 0b0), S(Vec), B(2, 0b1), B(4, 0b111)]),
    (12, &[S(St), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(2, 0b1), B(4, 0b111)]),
    (12, &[S(St), S(Ldb), S(Mv), B(5, 0b110), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b1), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Lng), B(1, 0b0), B(7, 0b11), B(4, 0b111)]),
    (12, &[S(St), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b11), B(4, 0b111)]),
    (12, &[S(Ldb), B(1, 0b0), S(Lng), B(1, 0b0), B(4, 0b1010), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Ldb), B(1, 0b0), S(Alu), S(Mv), B(1, 0b1), B(4, 0b1010), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Lda), S(St), S(Alu), B(2, 0b0), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Lda), S(St), S(Lng), B(1, 0b0), B(7, 0b111), B(4, 0b111)]),
    (12, &[S(Lda), S(St), S(Alu), S(Mv), B(1, 0b1), B(7, 0b111), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), S(St), B(6, 0b1110), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), S(St), B(4, 0b0), S(Mv), B(8, 0b1111), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), S(St), B(9, 0b10011), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), S(Mv), B(5, 0b10), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), B(2, 0b11), S(Vec), B(2, 0b10), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Lng), B(1, 0b0), B(7, 0b1011), B(4, 0b111)]),
    (12, &[S(Lda), S(Ldb), B(5, 0b0), S(Alu), S(Mv), B(1, 0b1), B(7, 0b1011), B(4, 0b111)]),
    (12, &[S(Lda), S(Lng), B(1, 0b0), S(Vec), B(2, 0b0), B(4, 0b111)]),
    (12, &[S(Lda), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(2, 0b0), B(4, 0b111)]),
    (14, &[S(St), S(Ldb), S(Lng), B(1, 0b0), S(Vec), B(2, 0b1), B(4, 0b1111)]),
    (14, &[S(St), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(2, 0b1), B(4, 0b1111)]),
    (14, &[S(Lda), S(St), B(16, 0b1), S(Mv), S(Vec), B(2, 0b10), B(4, 0b1111)]),
    (14, &[S(Lda), S(Ldb), S(Alu), B(2, 0b0), S(St), S(Vec), B(2, 0b10), B(4, 0b1111)]),
    (14, &[S(Lda), S(Ldb), S(Lng), B(1, 0b0), S(St), B(7, 0b111), B(4, 0b1111)]),
    (14, &[S(Lda), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(St), B(7, 0b111), B(4, 0b1111)]),
    (14, &[S(Lda), S(Ldb), S(Lng), B(1, 0b0), S(Vec), B(2, 0b0), B(4, 0b1111)]),
    (14, &[S(Lda), S(Ldb), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(2, 0b0), B(4, 0b1111)]),
    (16, &[S(Ldb), S(Lda), S(St), S(Lng), B(1, 0b0), S(Vec), B(1, 0b0)]),
    (16, &[S(Ldb), S(Lda), S(St), S(Alu), S(Mv), B(1, 0b1), S(Vec), B(1, 0b0)]),
];

fn width(arch: Arch, slot: Slot) -> u32 {
    match arch {
        Arch::Aie2 => match slot {
            Lda | St => 21,
            Ldb => 16,
            Alu => 20,
            Mv => 22,
            Lng => 42,
            Vec => 26,
        },
        Arch::Aie2p => super::aie2p::format::width(slot),
    }
}

/// What an empty slot of a format holds.
fn nop(arch: Arch, slot: Slot) -> u64 {
    match arch {
        Arch::Aie2 => match slot {
            Mv => 0b111000,
            Vec => 0b01_1110_0000,
            _ => 0,
        },
        Arch::Aie2p => super::aie2p::format::nop(slot),
    }
}

fn formats(arch: Arch) -> &'static [(u8, &'static [Field])] {
    match arch {
        Arch::Aie2 => &FORMATS,
        Arch::Aie2p => &super::aie2p::format::FORMATS,
    }
}

impl Bundle {
    fn get(&self, slot: Slot) -> Option<u64> {
        match slot {
            Lda => self.lda,
            Ldb => self.ldb,
            St => self.st,
            Alu => self.alu,
            Mv => self.mv,
            Lng => self.lng,
            Vec => self.vec,
        }
    }

    fn fits(&self, fields: &[Field]) -> bool {
        [Lda, Ldb, St, Alu, Mv, Lng, Vec].into_iter().all(|slot| {
            self.get(slot).is_none() || fields.iter().any(|f| matches!(f, S(s) if *s == slot))
        })
    }

    /// Sizes in bytes of the formats that hold the bundle, without repeats.
    pub(super) fn sizes(&self, arch: Arch) -> impl Iterator<Item = u8> {
        let mut last = 0;
        formats(arch).iter().filter_map(move |&(size, fields)| {
            let new = size != last && self.fits(fields);
            new.then(|| {
                last = size;
                size
            })
        })
    }

    /// Encodes the bundle in a format of `size` bytes.
    pub(super) fn encode(&self, arch: Arch, size: u8) -> std::vec::Vec<u8> {
        let &(_, fields) = formats(arch)
            .iter()
            .find(|&&(s, fields)| s == size && self.fits(fields))
            .expect("No format fits");
        let bits = fields.iter().fold(0u128, |bits, &field| match field {
            S(slot) => {
                let encoding = self.get(slot).unwrap_or(nop(arch, slot));
                bits << width(arch, slot) | encoding as u128
            }
            B(count, value) => bits << count | value as u128,
        });
        bits.to_le_bytes()[..size as usize].to_vec()
    }
}
