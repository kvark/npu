//! An assembler for Hexagon: instructions in packets, labels, and constant
//! extenders. Encodings are in [`isa`](super::isa).
//!
//! Instructions go into the open packet until [`Asm::end`] closes it. The
//! instructions of a packet execute together: a register written in it is
//! read with its old value by the others. Branch offsets are from the start
//! of the packet.

use super::isa::{ADDPCX, IMMEXT};

/// A scalar register, `r0` to `r31`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R(pub u8);
/// A pair of scalar registers, `r(n + 1):n`, by its even `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D(pub u8);
/// A predicate register, `p0` to `p3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P(pub u8);
/// A vector register, `v0` to `v31`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V(pub u8);
/// A pair of vector registers, `v(n + 1):n`, by its even `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W(pub u8);
/// A vector predicate register, `q0` to `q3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q(pub u8);

/// The stack pointer.
pub const SP: R = R(29);
/// The link register: where `call` returns to.
pub const LR: R = R(31);

/// A position in the code, bound once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

/// Bits 15 and 14 of every word: where its packet ends.
const PARSE: u32 = 0x3 << 14;
const PARSE_LAST: u32 = 0x3 << 14;
const PARSE_NOT_LAST: u32 = 0x1 << 14;
/// In the first word of a packet that ends a `loop0` body.
const PARSE_ENDLOOP0: u32 = 0x2 << 14;

/// A field of a word to fill with the offset to a label.
struct Fixup {
    /// The word, and the start of its packet.
    word: usize,
    packet: usize,
    label: Label,
    kind: FixupKind,
}

enum FixupKind {
    /// A signed offset of `bits`, in units of `1 << scale`.
    Branch {
        bits: u32,
        scale: u32,
        positions: &'static [u8],
    },
    /// An offset in `Rd = add(pc, ##offset)`: split between the constant
    /// extender, the word before, and six bits of this one.
    Extended,
    /// The same, to a byte of the module's data rather than to a label.
    Data { offset: usize },
}

#[derive(Default)]
pub struct Asm {
    words: Vec<u32>,
    /// The first word of the open packet.
    packet: usize,
    /// Word index of each label, once bound.
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Asm {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes of code so far, every packet closed.
    pub fn len(&self) -> usize {
        assert_eq!(self.packet, self.words.len(), "Open packet");
        self.words.len() * 4
    }

    /// Adds a word to the open packet.
    pub(super) fn emit(&mut self, word: u32) -> &mut Self {
        assert!(
            self.words.len() - self.packet < 4,
            "Packet of more than 4 words"
        );
        self.words.push(word);
        self
    }

    /// Adds a constant extender with bits 6 and up of `value`.
    pub(super) fn extend(&mut self, value: u32) {
        let word = IMMEXT.0 | Self::scatter(value >> 6, &IMMEXT.1);
        self.emit(word);
    }

    /// Spreads the bits of `value` over the word, bit `i` to `positions[i]`.
    pub(super) const fn scatter(value: u32, positions: &[u8]) -> u32 {
        let mut word = 0;
        let mut i = 0;
        while i < positions.len() {
            word |= ((value >> i) & 1) << positions[i];
            i += 1;
        }
        word
    }

    /// The bits of an immediate in units of `1 << scale`, checked to fit.
    pub(super) fn field(value: i64, bits: u32, scale: u32, signed: bool) -> u32 {
        assert_eq!(value & ((1 << scale) - 1), 0, "{value} is not aligned");
        let units = value >> scale;
        let range = match signed {
            true => -(1 << (bits - 1))..(1 << (bits - 1)),
            false => 0..1 << bits,
        };
        assert!(range.contains(&units), "{value} does not fit {bits} bits");
        (units as u32) & ((1u64 << bits) - 1) as u32
    }

    /// Adds a branch to `label`: `word` gets the offset.
    pub(super) fn branch(
        &mut self,
        word: u32,
        label: Label,
        bits: u32,
        scale: u32,
        positions: &'static [u8],
    ) -> &mut Self {
        self.fixups.push(Fixup {
            word: self.words.len(),
            packet: self.packet,
            label,
            kind: FixupKind::Branch {
                bits,
                scale,
                positions,
            },
        });
        self.emit(word)
    }

    /// `Rd = add(pc, ##label)`: the address of a label, with a constant
    /// extender.
    pub fn adr(&mut self, d: R, label: Label) -> &mut Self {
        self.extend(0);
        self.fixups.push(Fixup {
            word: self.words.len(),
            packet: self.packet,
            label,
            kind: FixupKind::Extended,
        });
        self.emit(ADDPCX.0 | d.0 as u32)
    }

    /// `Rd = add(pc, ##data + offset)`: the address of a byte of the
    /// module's writable data.
    pub fn adr_data(&mut self, d: R, offset: usize) -> &mut Self {
        self.extend(0);
        self.fixups.push(Fixup {
            word: self.words.len(),
            packet: self.packet,
            label: Label(usize::MAX),
            kind: FixupKind::Data { offset },
        });
        self.emit(ADDPCX.0 | d.0 as u32)
    }

    /// Closes the packet.
    pub fn end(&mut self) -> &mut Self {
        let words = &mut self.words[self.packet..];
        assert!(!words.is_empty(), "Empty packet");
        let last = words.len() - 1;
        for (i, word) in words.iter_mut().enumerate() {
            *word = (*word & !PARSE)
                | if i == last {
                    PARSE_LAST
                } else {
                    PARSE_NOT_LAST
                };
        }
        self.packet = self.words.len();
        self
    }

    /// Closes the packet as the last of a `loop0` body.
    pub fn endloop0(&mut self) -> &mut Self {
        // The end of a loop is in the parse bits of the first two words: a
        // packet of one instruction takes a `nop` first, in the slot above.
        if self.words.len() - self.packet < 2 {
            self.words.insert(self.packet, 0x7f00_0000);
            for fixup in &mut self.fixups {
                if fixup.word >= self.packet {
                    fixup.word += 1;
                }
            }
        }
        let first = self.packet;
        self.end();
        self.words[first] = (self.words[first] & !PARSE) | PARSE_ENDLOOP0;
        self
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    /// Binds a label to the next packet.
    pub fn bind(&mut self, label: Label) -> &mut Self {
        assert_eq!(self.packet, self.words.len(), "Label inside a packet");
        let slot = &mut self.labels[label.0];
        assert!(slot.is_none(), "Label bound twice");
        *slot = Some(self.words.len());
        self
    }

    /// Pads with zero words to a multiple of `align` bytes, for data.
    pub fn align(&mut self, align: usize) -> &mut Self {
        assert_eq!(self.packet, self.words.len(), "Open packet");
        while !(self.words.len() * 4).is_multiple_of(align) {
            self.words.push(0);
        }
        self.packet = self.words.len();
        self
    }

    /// Adds data words, outside of packets.
    pub fn data(&mut self, words: &[u32]) -> &mut Self {
        assert_eq!(self.packet, self.words.len(), "Open packet");
        self.words.extend_from_slice(words);
        self.packet = self.words.len();
        self
    }

    /// Byte offset of a bound label.
    pub fn offset(&self, label: Label) -> usize {
        self.labels[label.0].expect("Unbound label") * 4
    }

    /// The code, with offsets to labels filled in, for the code at byte
    /// `code` of the module and its data at `data`.
    pub fn finish(mut self, code: usize, data: usize) -> Vec<u32> {
        assert_eq!(self.packet, self.words.len(), "Open packet");
        for fixup in &self.fixups {
            let offset = match fixup.kind {
                FixupKind::Data { offset } => {
                    (data + offset) as i64 - (code + fixup.packet * 4) as i64
                }
                _ => {
                    let target = self.labels[fixup.label.0].expect("Unbound label");
                    (target as i64 - fixup.packet as i64) * 4
                }
            };
            match fixup.kind {
                FixupKind::Branch {
                    bits,
                    scale,
                    positions,
                } => {
                    let field = Self::field(offset, bits, scale, true);
                    self.words[fixup.word] |= Self::scatter(field, positions);
                }
                FixupKind::Extended | FixupKind::Data { .. } => {
                    let value = offset as u32;
                    self.words[fixup.word - 1] |= Self::scatter(value >> 6, &IMMEXT.1);
                    self.words[fixup.word] |= Self::scatter(value & 0x3f, &ADDPCX.1);
                }
            }
        }
        self.words
    }
}
