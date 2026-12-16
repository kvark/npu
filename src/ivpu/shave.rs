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
/// A place in code, bound to an address once written.
#[derive(Clone, Copy)]
pub(crate) struct Label(usize);

/// Code being written: bytes, and branches to bind once their labels are.
#[derive(Default)]
pub(crate) struct Assembler {
    bytes: Vec<u8>,
    labels: Vec<Option<usize>>,
    /// Places of the offsets of branches, from where they count, and where
    /// they go.
    branches: Vec<(usize, usize, Label)>,
}

/// Operations of the integer unit, of two registers or a register and a
/// byte.
#[derive(Clone, Copy)]
pub(crate) enum Integer {
    Add = 0,
    Sub = 1,
    Shl = 12,
    Shr = 14,
}

/// Operations of the vector unit on `f32` lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Vector {
    Add = 0,
    Sub = 2,
    /// Of `i32` lanes, which stay at its limits past them.
    SubInteger = 3,
    Mul = 4,
    MulInteger = 5,
}

/// An instruction on vector registers of 16 lanes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Instruction {
    Arithmetic {
        op: Vector,
        dst: u32,
        a: u32,
        b: u32,
    },
    /// The greater of two, or the lesser.
    Extreme {
        max: bool,
        dst: u32,
        a: u32,
        b: u32,
    },
    /// From the address in register `base`, past `offset` vectors.
    Load {
        dst: u32,
        base: u32,
        offset: u32,
    },
    Store {
        src: u32,
        base: u32,
        offset: u32,
    },
}

impl Instruction {
    fn reads(&self) -> [Option<u32>; 2] {
        match *self {
            Self::Arithmetic { a, b, .. } | Self::Extreme { a, b, .. } => [Some(a), Some(b)],
            Self::Load { .. } => [None, None],
            Self::Store { src, .. } => [Some(src), None],
        }
    }

    /// The register it writes, and after how many cycles that can be read:
    /// before, it still gives its last value.
    fn writes(&self) -> Option<(u32, usize)> {
        match *self {
            Self::Arithmetic {
                op: Vector::SubInteger,
                dst,
                ..
            } => Some((dst, 2)),
            Self::Arithmetic { dst, .. } => Some((dst, 3)),
            Self::Extreme { dst, .. } => Some((dst, 2)),
            Self::Load { dst, .. } => Some((dst, 9)),
            Self::Store { .. } => None,
        }
    }

    fn of_memory(&self) -> bool {
        matches!(self, Self::Load { .. } | Self::Store { .. })
    }
}

/// Type of lanes of the vector unit: 16 of `f32` in each 64-byte register.
const F32_LANES: u32 = 2;
/// What tells `f32` lanes to the unit of the greater and the lesser.
const F32_EXTREME: u32 = 0x18;

impl Assembler {
    pub(crate) fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub(crate) fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.bytes.len());
    }

    pub(crate) fn put(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// A word of a slot: three or four bytes of it.
    pub(crate) fn slot(&mut self, lead: u8, word: u32, bytes: usize) {
        self.bytes.push(lead);
        self.put(&word.to_le_bytes()[..bytes]);
    }

    /// Waits for the results of what came before: seven cycles.
    pub(crate) fn stall(&mut self) {
        self.bytes.push(0x70);
    }

    pub(crate) fn li32(&mut self, reg: u32, value: u32) {
        let (high, low) = (value >> 16, value & 0xFFFF);
        self.slot(0xA9, 1 << 29 | high << 10 | reg << 5 | 3, 4);
        self.put(&(low << 6 | reg << 1).to_le_bytes()[..3]);
    }

    /// The word at `base + 4 * words` to `reg`.
    pub(crate) fn load(&mut self, reg: u32, base: u32, words: u32) {
        self.slot(
            0xC9,
            0x1C << 24 | words << 15 | base << 10 | reg << 5 | 2,
            4,
        );
    }

    pub(crate) fn store(&mut self, reg: u32, base: u32, words: u32) {
        self.slot(
            0xC9,
            0x1C << 24 | words << 15 | base << 10 | reg << 5 | 6,
            4,
        );
    }

    /// Waits for scalars that came from memory.
    pub(crate) fn settle(&mut self) {
        self.stall();
    }

    /// Instructions in the order of `block` as far as what they read and
    /// write asks, one of arithmetic and one of memory in each cycle, which
    /// are done once the next code runs.
    pub(crate) fn block(&mut self, block: &[Instruction]) {
        let written = |i: &Instruction| i.writes().map(|(reg, _)| reg);
        let reads = |i: &Instruction, reg: u32| i.reads().contains(&Some(reg));
        // Those before each that it must follow, and the cycles from it to
        // the end of what follows it: the longest go first.
        let follows: Vec<Vec<usize>> = (0..block.len())
            .map(|index| {
                let this = &block[index];
                let before = |&before: &usize| {
                    let before = &block[before];
                    this.of_memory() && before.of_memory()
                        || written(before)
                            .is_some_and(|reg| reads(this, reg) || written(this) == Some(reg))
                        || written(this).is_some_and(|reg| reads(before, reg))
                };
                (0..index).filter(before).collect()
            })
            .collect();
        let mut path = vec![0; block.len()];
        for index in (0..block.len()).rev() {
            let latency = block[index].writes().map_or(1, |(_, latency)| latency);
            path[index] += latency;
            for &before in &follows[index] {
                path[before] = path[before].max(path[index]);
            }
        }
        let mut issued = vec![false; block.len()];
        // The cycle from which each register can be read.
        let mut ready = [0usize; 32];
        // When the last result of arithmetic lands: another in that cycle
        // would be lost.
        let mut landing = 0;
        let mut cycle = 0;
        while issued.contains(&false) {
            let can = |index: usize| {
                let this = &block[index];
                let clash = this.writes().is_some_and(|(reg, latency)| {
                    let lands = cycle + latency;
                    let arithmetic = matches!(this, Instruction::Arithmetic { .. });
                    ready[reg as usize] >= lands || arithmetic && lands == landing
                });
                !issued[index]
                    && !clash
                    && follows[index].iter().all(|&before| issued[before])
                    && (this.reads().iter().flatten()).all(|&r| ready[r as usize] <= cycle)
            };
            let first = |wanted: &dyn Fn(&Instruction) -> bool| {
                (0..block.len())
                    .filter(|&index| wanted(&block[index]) && can(index))
                    .max_by_key(|&index| (path[index], std::cmp::Reverse(index)))
            };
            let math = first(&|i| !i.of_memory());
            let alone = math.is_some_and(|i| matches!(block[i], Instruction::Extreme { .. }));
            let memory = match alone {
                true => None,
                false => first(&Instruction::of_memory),
            };
            if math.is_none() && memory.is_none() {
                // Until the first register that something waits for.
                let next = ready.iter().filter(|&&at| at > cycle).min();
                let next = next.expect("Instructions wait for each other");
                cycle += self.idle(next - cycle);
                continue;
            }
            let memory_words = memory.map(|i| match block[i] {
                Instruction::Load { dst, base, offset } => {
                    Self::vector_words(dst, base, offset, false)
                }
                Instruction::Store { src, base, offset } => {
                    Self::vector_words(src, base, offset, true)
                }
                _ => unreachable!(),
            });
            match (math.map(|i| block[i]), memory_words) {
                (Some(Instruction::Extreme { max, dst, a, b }), _) => {
                    let op = if max { 4 } else { 5 };
                    let word = F32_EXTREME << 20 | b << 15 | dst << 10 | a << 5 | op;
                    self.slot(0xC1, word, 4);
                }
                (Some(Instruction::Arithmetic { op, dst, a, b }), words) => {
                    let word =
                        (op as u32) << 8 | a << 13 | dst << 18 | b << 23 | F32_LANES << 28 | 0x13;
                    match words {
                        Some(words) => {
                            self.slot(0x0E, word | 7 << 5, 4);
                            words.iter().for_each(|w| self.put(&w.to_le_bytes()));
                        }
                        None => self.put(&(word | 1 << 5).to_le_bytes()),
                    }
                }
                (_, Some(words)) => {
                    self.bytes.push(0xF9);
                    words.iter().for_each(|w| self.put(&w.to_le_bytes()));
                }
                _ => unreachable!(),
            }
            for index in math.into_iter().chain(memory) {
                issued[index] = true;
                if let Some((reg, latency)) = block[index].writes() {
                    ready[reg as usize] = cycle + latency;
                    if let Instruction::Arithmetic { .. } = block[index] {
                        landing = cycle + latency;
                    }
                }
            }
            cycle += 1;
        }
        let end = ready.into_iter().max().unwrap_or(0);
        while cycle < end {
            cycle += self.idle(end - cycle);
        }
    }

    /// Waits for at least `cycles`, or less if more than eight, and gives how
    /// many it did.
    fn idle(&mut self, cycles: usize) -> usize {
        let cycles = cycles.clamp(2, 8);
        self.bytes.push((cycles as u8 - 1) << 4);
        cycles
    }

    /// The word where `address` says, of a register of the core too.
    pub(crate) fn load_at(&mut self, reg: u32, address: u32) {
        self.slot(0x49, 7 << 15 | address << 10 | reg << 5 | 29, 3);
    }
    pub(crate) fn store_at(&mut self, reg: u32, address: u32) {
        self.slot(0x49, 7 << 15 | address << 10 | reg << 5 | 25, 3);
    }

    pub(crate) fn integer(&mut self, op: Integer, dst: u32, a: u32, b: u32) {
        self.slot(0xC6, b << 15 | dst << 10 | a << 5 | op as u32, 3);
    }
    pub(crate) fn integer_byte(&mut self, op: Integer, dst: u32, a: u32, byte: u8) {
        let word = 1 << 23 | (byte as u32) << 15 | dst << 10 | a << 5 | op as u32;
        self.slot(0xC6, word, 3);
    }

    /// A branch of `lead` to `target`, of a 16-bit offset from its start,
    /// then `tail`.
    pub(crate) fn branch(&mut self, lead: u8, target: Label, tail: &[u8]) {
        let start = self.bytes.len();
        self.bytes.push(lead);
        self.branches.push((self.bytes.len(), start, target));
        self.put(&[0, 0]);
        self.put(tail);
    }

    pub(crate) fn jump(&mut self, target: Label) {
        self.branch(0xC7, target, &[1, 0x50]);
    }

    /// Goes to `target` if registers `a` and `b` differ. What comes within six
    /// cycles of a branch runs even if it is taken, so it waits for them.
    pub(crate) fn branch_unequal(&mut self, a: u32, b: u32, target: Label) {
        self.slot(0x81, b << 10 | a << 5, 3);
        self.branch(0xB5, target, &[1, 0xE3, 0x50]);
    }

    /// Calls where `i30` says, which returns to after this in `i30`.
    pub(crate) fn call(&mut self) {
        self.put(&[0x47, 0xF2, 1, 0x50]);
    }
    pub(crate) fn ret(&mut self) {
        self.put(&[0x47, 0xF1, 1, 0x50]);
    }
    pub(crate) fn halt(&mut self) {
        self.put(&[0x4A, 0xB8, 0x07]);
    }

    /// The two halves of a load or a store of vector register `reg` at the
    /// address in `base`, past `vectors` of 64 bytes.
    pub(crate) fn vector_words(reg: u32, base: u32, vectors: u32, store: bool) -> [u32; 2] {
        let offset = 0x80 | vectors;
        let common = offset << 16 | base << 10 | reg << 5 | if store { 6 } else { 2 };
        [0x8F00_8000 | common, 0x8B00_0000 | common]
    }
    pub(crate) fn finish(mut self) -> Vec<u8> {
        for &(at, from, label) in &self.branches {
            let target = self.labels[label.0].expect("Unbound label");
            let offset = i16::try_from(target as isize - from as isize).expect("Branch too far");
            self.bytes[at..at + 2].copy_from_slice(&offset.to_le_bytes());
        }
        self.bytes
    }
}

/// A task of a [`schedule`](super::schedule): a call of the kernel at
/// `entry`, with its arguments.
#[derive(Clone, Copy)]
pub(crate) struct Task {
    pub entry: u32,
    pub arguments: [u32; 12],
}

/// Bytes of a [`Task`] as [`runtime`] reads it.
pub(crate) const TASK_BYTES: u32 = 128;
/// Barriers that a task may wait for.
const WAITS: usize = 2;
/// Words of a task: its kernel, the place of its arguments and of the next
/// task; for each barrier it waits for, its register, and the shift that
/// brings its bit to the top; then registers and what to write there, to
/// consume those barriers and to post its own.
const ENTRY: u32 = 0;
const ARGUMENTS: u32 = 1;
const NEXT: u32 = 2;
const WAIT: u32 = 4;
const WRITES: u32 = 8;
const WRITE_COUNT: u32 = 4;
const ARGUMENT_WORDS: u32 = 16;

impl Task {
    /// The words of the task at `slot` of its tile's CMX.
    pub(crate) fn words(
        &self,
        slot: u32,
        next: Option<u32>,
        wait: u128,
        post: u128,
    ) -> [u32; TASK_BYTES as usize / 4] {
        let mut words = [0; TASK_BYTES as usize / 4];
        words[ENTRY as usize] = self.entry;
        words[ARGUMENTS as usize] = CMX + slot + 4 * ARGUMENT_WORDS;
        words[NEXT as usize] = next.map_or(0, |slot| CMX + slot);
        let bits: Vec<u32> = (0..128).filter(|b| wait >> b & 1 == 1).collect();
        assert!((1..=WAITS).contains(&bits.len()), "{} waits", bits.len());
        for i in 0..WAITS {
            let bit = bits[i.min(bits.len() - 1)];
            let at = WAIT as usize + 2 * i;
            words[at] = READY + MASK_WORDS[bit as usize / 32];
            words[at + 1] = 31 - bit % 32;
        }
        let masks = [(CONSUME, wait), (POST, post)];
        let mut writes = masks.iter().flat_map(|&(register, mask)| {
            (0..4).filter_map(move |i| {
                let word = (mask >> (32 * i)) as u32;
                (word != 0).then_some((register + MASK_WORDS[i], word))
            })
        });
        for i in 0..WRITE_COUNT as usize {
            let (register, word) = writes.next().unwrap_or((POST, 0));
            words[WRITES as usize + 2 * i] = register;
            words[WRITES as usize + 2 * i + 1] = word;
        }
        assert!(writes.next().is_none(), "Too many barriers");
        words[ARGUMENT_WORDS as usize..][..12].copy_from_slice(&self.arguments);
        words
    }
}

/// The runtime of schedules: runs each list of [`Task`]s whose place the work
/// FIFO gives, until the end.
pub(crate) fn runtime() -> Vec<u8> {
    let (work, control, zero, end, cmx, task) = (20, 21, 22, 23, 24, 25);
    let mut a = Assembler::default();
    a.li32(work, WORK_FIFO);
    a.li32(control, CONTROL_FIFO);
    a.li32(zero, 0);
    a.li32(end, END);
    a.li32(cmx, CMX);
    a.stall();
    let (poll, found, message, run) = (a.label(), a.label(), a.label(), a.label());
    a.bind(poll);
    a.load_at(task, work);
    a.stall();
    a.stall();
    a.branch_unequal(task, zero, found);
    a.load_at(task, control);
    a.stall();
    a.stall();
    a.branch_unequal(task, zero, message);
    a.jump(poll);
    a.bind(message);
    a.branch_unequal(task, end, poll);
    a.stall();
    a.stall();
    a.halt();

    a.bind(found);
    a.integer_byte(Integer::Shl, task, task, 5);
    a.stall();
    a.integer(Integer::Add, task, task, cmx);
    a.stall();
    a.bind(run);
    for i in 0..2 * WAITS as u32 {
        a.load(i, task, WAIT + i);
    }
    a.stall();
    a.stall();
    for i in 0..WAITS as u32 {
        let (wait, ready) = (a.label(), a.label());
        a.bind(wait);
        a.load_at(4, 2 * i);
        a.stall();
        a.stall();
        a.integer(Integer::Shl, 4, 4, 2 * i + 1);
        a.stall();
        a.integer_byte(Integer::Shr, 4, 4, 31);
        a.stall();
        a.branch_unequal(4, zero, ready);
        a.jump(wait);
        a.bind(ready);
    }
    a.load(30, task, ENTRY);
    a.load(18, task, ARGUMENTS);
    a.stall();
    a.stall();
    a.call();
    a.stall();
    for i in 0..2 * WRITE_COUNT {
        a.load(i, task, WRITES + i);
    }
    a.load(task, task, NEXT);
    a.stall();
    a.stall();
    for i in 0..WRITE_COUNT {
        a.store_at(2 * i + 1, 2 * i);
    }
    a.stall();
    a.branch_unequal(task, zero, run);
    a.jump(poll);
    a.finish()
}
