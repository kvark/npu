//! Code of the SHAVE cores, the vector processors of the tiles: a runtime
//! that the firmware starts on each inference, and kernels it calls.
//!
//! The firmware starts the runtime at its entry in the window that maps its
//! buffer at [`WINDOW`], and talks to it through two FIFOs of the core, which
//! read zero when empty. The work FIFO gives a task: the place of its
//! invocation in the tile's CMX, in units of 32 bytes. The control FIFO gives
//! [`END`] once the inference is over, when the runtime halts. For each task
//! the runtime waits for the barriers of the invocation, calls its kernel
//! with its arguments, then consumes those barriers and posts its own.
//!
//! Barriers are registers of the core, each mask of 128 barriers in four
//! words: bits 0-31, 32-63, 64-95 and 96-127, which an invocation holds at
//! byte 40, 44, 32 and 36 for those it waits for, and 56, 60, 48 and 52 for
//! those it posts. Writing a mask to [`CONSUME`] consumes those barriers, to
//! [`POST`] posts them; a word of [`READY`] has a bit set for each barrier
//! posted and not yet consumed by all.
//!
//! The code is a stream of bundles of variable length, each led by a byte
//! that says which slots follow. Kernels are called with their arguments in
//! `i18` and the return in `i30`; they keep `i20` to `i29`.

/// Where the runtime window maps the runtime's buffer, kernels included.
pub(crate) const WINDOW: u32 = 0x1C00_0000;
/// Address of CMX as the SHAVE cores see their tile's.
pub(crate) const CMX: u32 = 0x4000_0000;
/// The FIFOs of the first SHAVE core of a tile, at the same addresses on
/// each.
const WORK_FIFO: u32 = 0x2F00_C200;
const CONTROL_FIFO: u32 = 0x2F00_8200;
/// What the control FIFO gives at the end of an inference.
const END: u32 = 0xC000_0000;
/// Registers of barriers: each the first of four words.
const CONSUME: u32 = 0x2F01_2100;
const POST: u32 = 0x2F01_2140;
const READY: u32 = 0x2F01_21C0;
/// Places of the four words of a mask of barriers, past its first.
const MASK_WORDS: [u32; 4] = [0, 4, 0x20, 0x24];
/// Bytes of a kernel range, which goes before its invocation.
pub(crate) const RANGE_BYTES: u32 = 64;
/// Bytes of an invocation, and of the arguments past it.
pub(crate) const INVOCATION_BYTES: u32 = 96;
pub(crate) const ARGUMENTS_BYTES: u32 = 32;

/// A place in code, bound to an address once written.
#[derive(Clone, Copy)]
struct Label(usize);

/// Code being written: bytes, and branches to bind once their labels are.
#[derive(Default)]
struct Assembler {
    bytes: Vec<u8>,
    labels: Vec<Option<usize>>,
    /// Places of the offsets of branches, from where they count, and where
    /// they go.
    branches: Vec<(usize, usize, Label)>,
}

/// Operations of the integer unit, of two registers or a register and a
/// byte.
#[derive(Clone, Copy)]
enum Integer {
    Add = 0,
    Sub = 1,
    Shl = 12,
    Shr = 14,
}

/// Operations of the vector unit on `f32` lanes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Vector {
    Add = 0,
    Mul = 4,
}

/// Type of lanes of the vector unit: 16 of `f32` in each 64-byte register.
const F32_LANES: u32 = 2;

impl Assembler {
    fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.bytes.len());
    }

    fn put(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// A word of a slot: three or four bytes of it.
    fn slot(&mut self, lead: u8, word: u32, bytes: usize) {
        self.bytes.push(lead);
        self.put(&word.to_le_bytes()[..bytes]);
    }

    /// Waits for the results of what came before: seven cycles.
    fn stall(&mut self) {
        self.bytes.push(0x70);
    }

    fn li32(&mut self, reg: u32, value: u32) {
        let (high, low) = (value >> 16, value & 0xFFFF);
        self.slot(0xA9, 1 << 29 | high << 10 | reg << 5 | 3, 4);
        self.put(&(low << 6 | reg << 1).to_le_bytes()[..3]);
    }

    /// The word at `base + 4 * words` to `reg`.
    fn load(&mut self, reg: u32, base: u32, words: u32) {
        self.slot(
            0xC9,
            0x1C << 24 | words << 15 | base << 10 | reg << 5 | 2,
            4,
        );
    }

    /// The word where `address` says, of a register of the core too.
    fn load_at(&mut self, reg: u32, address: u32) {
        self.slot(0x49, 7 << 15 | address << 10 | reg << 5 | 29, 3);
    }
    fn store_at(&mut self, reg: u32, address: u32) {
        self.slot(0x49, 7 << 15 | address << 10 | reg << 5 | 25, 3);
    }

    fn integer(&mut self, op: Integer, dst: u32, a: u32, b: u32) {
        self.slot(0xC6, b << 15 | dst << 10 | a << 5 | op as u32, 3);
    }
    fn integer_byte(&mut self, op: Integer, dst: u32, a: u32, byte: u8) {
        let word = 1 << 23 | (byte as u32) << 15 | dst << 10 | a << 5 | op as u32;
        self.slot(0xC6, word, 3);
    }

    /// A branch of `lead` to `target`, of a 16-bit offset from its start,
    /// then `tail`.
    fn branch(&mut self, lead: u8, target: Label, tail: &[u8]) {
        let start = self.bytes.len();
        self.bytes.push(lead);
        self.branches.push((self.bytes.len(), start, target));
        self.put(&[0, 0]);
        self.put(tail);
    }

    fn jump(&mut self, target: Label) {
        self.branch(0xC7, target, &[1, 0x50]);
    }

    /// Goes to `target` if registers `a` and `b` differ.
    fn branch_unequal(&mut self, a: u32, b: u32, target: Label) {
        self.slot(0x81, b << 10 | a << 5, 3);
        self.branch(0xB5, target, &[1, 0xE3, 0x70]);
    }

    /// Calls where `i30` says, which returns to after this in `i30`.
    fn call(&mut self) {
        self.put(&[0x47, 0xF2, 1, 0x50]);
    }
    fn ret(&mut self) {
        self.put(&[0x47, 0xF1, 1, 0x50]);
    }
    fn halt(&mut self) {
        self.put(&[0x4A, 0xB8, 0x07]);
    }

    /// The two halves of a load or a store of vector register `reg` at the
    /// address in `base`, past `vectors` of 64 bytes.
    fn vector_words(reg: u32, base: u32, vectors: u32, store: bool) -> [u32; 2] {
        let offset = 0x80 | vectors;
        let common = offset << 16 | base << 10 | reg << 5 | if store { 6 } else { 2 };
        [0x8F00_8000 | common, 0x8B00_0000 | common]
    }
    fn vector_load(&mut self, reg: u32, base: u32, vectors: u32) {
        let [a, b] = Self::vector_words(reg, base, vectors, false);
        self.bytes.push(0xF9);
        self.put(&a.to_le_bytes());
        self.put(&b.to_le_bytes());
    }
    fn vector_store(&mut self, reg: u32, base: u32, vectors: u32) {
        let [a, b] = Self::vector_words(reg, base, vectors, true);
        self.bytes.push(0xF9);
        self.put(&a.to_le_bytes());
        self.put(&b.to_le_bytes());
    }

    /// `dst = a op b` on `f32` lanes, with a load of vector register `reg`
    /// at the address in `base`, which this bundle also carries.
    fn vector(&mut self, op: Vector, dst: u32, a: u32, b: u32, reg: u32, base: u32) {
        let word = 0xF3 | (op as u32) << 8 | a << 13 | dst << 18 | b << 23 | F32_LANES << 28;
        self.slot(0x0E, word, 4);
        for half in Self::vector_words(reg, base, 0, false) {
            self.put(&half.to_le_bytes());
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for &(at, from, label) in &self.branches {
            let target = self.labels[label.0].expect("Unbound label");
            let offset = i16::try_from(target as isize - from as isize).expect("Branch too far");
            self.bytes[at..at + 2].copy_from_slice(&offset.to_le_bytes());
        }
        self.bytes
    }
}

/// The runtime: what it does for each task, until the end.
pub(crate) fn runtime() -> Vec<u8> {
    // Registers that kernels keep: the FIFOs, zero, the end, barriers, CMX,
    // and the invocation of the task.
    let (work, control, zero, end, barriers, cmx, invocation, mask) =
        (20, 21, 22, 23, 24, 25, 26, 27);
    let mut a = Assembler::default();
    a.li32(work, WORK_FIFO);
    a.li32(control, CONTROL_FIFO);
    a.li32(zero, 0);
    a.li32(end, END);
    a.li32(barriers, CONSUME);
    a.li32(cmx, CMX);
    a.stall();
    let (poll, task, message) = (a.label(), a.label(), a.label());
    a.bind(poll);
    a.load_at(invocation, work);
    a.stall();
    a.branch_unequal(invocation, zero, task);
    a.load_at(invocation, control);
    a.stall();
    a.branch_unequal(invocation, zero, message);
    a.jump(poll);

    // It halts, as the firmware leaves no address to return to.
    a.bind(message);
    a.branch_unequal(invocation, end, poll);
    a.stall();
    a.stall();
    a.halt();

    a.bind(task);
    a.integer_byte(Integer::Shl, invocation, invocation, 5);
    a.stall();
    a.integer(Integer::Add, invocation, invocation, cmx);
    a.stall();
    // Each word of the barriers it waits for: until each bit set in it is
    // in that word of the ready ones.
    for (word, place) in [10, 11, 8, 9].into_iter().zip(MASK_WORDS) {
        let (wait, bit, more, set, next, ready) = (
            a.label(),
            a.label(),
            a.label(),
            a.label(),
            a.label(),
            a.label(),
        );
        a.load(mask, invocation, word);
        a.stall();
        a.bind(wait);
        a.li32(0, READY + place);
        a.stall();
        a.load_at(1, 0);
        a.stall();
        a.integer_byte(Integer::Add, 0, mask, 0);
        a.stall();
        a.bind(bit);
        a.branch_unequal(0, zero, more);
        a.jump(ready);
        a.bind(more);
        a.integer_byte(Integer::Shl, 2, 0, 31);
        a.integer_byte(Integer::Shl, 3, 1, 31);
        a.stall();
        a.branch_unequal(2, zero, set);
        a.jump(next);
        a.bind(set);
        a.branch_unequal(3, zero, next);
        a.jump(wait);
        a.bind(next);
        a.integer_byte(Integer::Shr, 0, 0, 1);
        a.integer_byte(Integer::Shr, 1, 1, 1);
        a.stall();
        a.jump(bit);
        a.bind(ready);
    }
    // The kernel, of the range before the invocation, and its arguments.
    a.integer_byte(Integer::Sub, 9, invocation, RANGE_BYTES as u8);
    a.stall();
    a.load(30, 9, 2);
    a.load(18, invocation, 2);
    a.stall();
    a.stall();
    a.call();
    a.stall();
    // Consumes what it waited for, then posts.
    let words = [10, 11, 8, 9]
        .into_iter()
        .zip(MASK_WORDS.map(|p| CONSUME + p));
    let posts = [14, 15, 12, 13]
        .into_iter()
        .zip(MASK_WORDS.map(|p| POST + p));
    for (word, register) in words.chain(posts) {
        a.load(1, invocation, word);
        a.li32(0, register);
        a.stall();
        a.store_at(1, 0);
        a.stall();
    }
    a.jump(poll);
    a.finish()
}

/// Vectors of 16 `f32` values that [`elementwise`] takes at a time.
const BLOCK_VECTORS: u32 = 8;
/// Values of `f32` that [`elementwise`] takes at a time.
pub(crate) const BLOCK_VALUES: u32 = BLOCK_VECTORS * 16;

/// A kernel of `out = a op b` on `f32` values, of its arguments: the
/// addresses of `a`, `b` and `out`, and the count of blocks of
/// [`BLOCK_VALUES`], at least one.
pub(crate) fn elementwise(op: Vector) -> Vec<u8> {
    let (args, a_at, b_at, out, step, count, zero) = (18, 10, 11, 12, 13, 14, 15);
    let mut a = Assembler::default();
    for (reg, word) in [(a_at, 0), (b_at, 1), (out, 2), (count, 3)] {
        a.load(reg, args, word);
    }
    a.li32(step, BLOCK_VECTORS * 64);
    a.li32(zero, 0);
    a.stall();
    let next = a.label();
    a.bind(next);
    // Operands to v0-v15, in pairs, results to v16-v23; v31 takes the loads
    // that the bundles of the vector unit carry.
    for vector in 0..BLOCK_VECTORS {
        a.vector_load(2 * vector, a_at, vector);
        a.vector_load(2 * vector + 1, b_at, vector);
    }
    a.stall();
    for vector in 0..BLOCK_VECTORS {
        a.vector(op, 16 + vector, 2 * vector, 2 * vector + 1, 31, a_at);
    }
    a.stall();
    for vector in 0..BLOCK_VECTORS {
        a.vector_store(16 + vector, out, vector);
    }
    for reg in [a_at, b_at, out] {
        a.integer(Integer::Add, reg, reg, step);
    }
    a.integer_byte(Integer::Sub, count, count, 1);
    a.stall();
    a.branch_unequal(count, zero, next);
    a.ret();
    a.finish()
}
