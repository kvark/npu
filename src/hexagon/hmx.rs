//! Instructions of HMX, the matrix unit of Hexagon v68, in the forms that
//! v68 takes. HMX multiplies tiles of 32 x 32 `f16` values in VTCM and
//! accumulates the products in its own accumulators.
//!
//! LLVM has HMX only since version 24, without the forms of v68 that store
//! the accumulators. The encodings are the ones of LLVM's tests and of
//! rizin's (`test/db/asm/hexagon`); the test below checks them against
//! both. The check against LLVM reads these words as `nop`s.
//!
//! In a tile, element (`row`, `column`) is at `f16` index
//! `64 (row / 2) + 2 column + row % 2`: a vector holds two rows,
//! interleaved. Activations are tiles of rows of `x` by its columns,
//! weights tiles of `k` by output columns, and so are the results, by rows
//! of `x` and output columns.

use super::asm::{Asm, R};

/// Bytes of a tile.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const TILE: usize = 2048;

/// How an activation reads its tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum Activation {
    /// One tile.
    Plain,
    /// Tiles one after another, each multiplied by the next weight tile:
    /// a product as deep as the tiles.
    Deep,
}

#[allow(dead_code)]
impl Asm {
    /// `activation.hf = mxmem(Rs, Rt)`: tiles from `Rs`, through
    /// `Rs + Rt` for [`Activation::Deep`]. Takes a packet with a weight.
    pub fn hmx_activation(&mut self, s: R, t: R, form: Activation) -> &mut Self {
        let low = match form {
            Activation::Plain => 0xe4,
            Activation::Deep => 0xe2,
        };
        self.emit(0x9200_0000 | (s.0 as u32) << 16 | (t.0 as u32) << 8 | low)
    }

    /// `weight.hf = mxmem(Rs, Rt)`: the weight tiles of the activation in
    /// the same packet, from `Rs` through `Rs + Rt`.
    pub fn hmx_weight(&mut self, s: R, t: R) -> &mut Self {
        self.emit(0x9200_20ef | (s.0 as u32) << 16 | (t.0 as u32) << 8)
    }

    /// `bias = mxmem(Rs)`: 128 bytes of bias and conversion controls from
    /// `Rs`, a word an output column. Zero words leave results as they are.
    pub fn hmx_bias(&mut self, s: R) -> &mut Self {
        self.emit(0x9200_03ff | (s.0 as u32) << 16)
    }

    /// `mxmem(Rs, Rt):after.hf = acc`: the accumulators, as a tile of
    /// `f16`, to `Rs`, with the conversion controls `Rt` (2047).
    pub fn hmx_store(&mut self, s: R, t: R) -> &mut Self {
        self.emit(0xa6e0_2004 | (s.0 as u32) << 16 | (t.0 as u32) << 8)
    }

    /// `mxmem(Rs, Rt):after:retain.hf = acc`: as [`Asm::hmx_store`], and
    /// the accumulators keep their values.
    pub fn hmx_store_retain(&mut self, s: R, t: R) -> &mut Self {
        self.emit(0xa6e0_200c | (s.0 as u32) << 16 | (t.0 as u32) << 8)
    }

    /// `mxclracc.hf`: zeroes the accumulators.
    pub fn hmx_clear(&mut self) -> &mut Self {
        self.emit(0xa6e0_0013)
    }
}

/// Whether `word` is one of the instructions of this module, whatever its
/// registers and parse bits.
#[cfg(test)]
pub(super) fn is_hmx(word: u32) -> bool {
    let word = word & !(0x3 << 14);
    let registers = 0x1f << 16 | 0x1f << 8;
    let form = word & !registers;
    matches!(form, 0x9200_00e4 | 0x9200_00e2 | 0x9200_20ef)
        || word & !(0x1f << 16) == 0x9200_03ff
        || form == 0xa6e0_2004
        || form == 0xa6e0_200c
        || word == 0xa6e0_0013
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: u8) -> R {
        R(n)
    }

    /// The words of LLVM's `v73_hmx.s` and of rizin's tests.
    #[test]
    fn encodings() {
        let mut a = Asm::new();
        a.hmx_activation(r(0), r(1), Activation::Plain).end(); // 9200c1e4
        a.hmx_weight(r(2), r(3)).end(); // 9202e3ef
        a.hmx_clear().end(); // a6e0c013
        a.hmx_activation(r(31), r(0), Activation::Deep);
        a.hmx_weight(r(8), r(10)).end();
        a.hmx_bias(r(31)).end(); // ffc31f92
        a.hmx_store(r(0), r(31)).end(); // 04ffe0a6
        a.hmx_store(r(31), r(0)).end(); // 04e0ffa6
        a.hmx_store_retain(r(0), r(31)).end(); // 0cffe0a6
        let words = a.finish(0, 0);
        assert_eq!(words[0], 0x9200_c1e4);
        assert_eq!(words[1], 0x9202_e3ef);
        assert_eq!(words[2], 0xa6e0_c013);
        // rizin: `activation.hf = mxmem(LR,R0):deep` in a packet.
        assert_eq!(words[3], 0x921f_40e2);
        assert_eq!(words[4] & 0xff, 0xef);
        assert_eq!(words[5], 0x921f_c3ff);
        assert_eq!(words[6], 0xa6e0_ff04);
        assert_eq!(words[7], 0xa6ff_e004);
        assert_eq!(words[8], 0xa6e0_ff0c);
        assert!(words.iter().all(|&w| is_hmx(w)));
        assert!(!is_hmx(0x7f00_c000));
    }
}
