//! Schedules core instructions into bundles.
//!
//! Instructions come in program order and go to the earliest bundle where
//! their operands are ready, their results don't overtake earlier reads and
//! writes, and their slot and ports are free. Jumps end a block: their delay
//! slots take the block's last bundles, and every result lands before the
//! next block starts, so blocks can follow each other in any order.
//!
//! Memory accesses are ordered per pointer register: different pointers are
//! taken to point to different buffers.

use super::isa::{Bundle, Inst, Kind, UNITS, set_target};

/// A position in the code, for jumps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

const DELAY_SLOTS: usize = 5;
/// Stage of data memory accesses.
const MEMORY_STAGE: usize = 5;
/// Cycles from a lock to a memory access after it.
const LOCK_TO_MEMORY: usize = 4;
/// Cycles from a memory access to `done`.
const MEMORY_TO_DONE: usize = 6;
/// Program memory of a core.
const MAX_BUNDLES: usize = 16 * 1024 / 16;

pub struct Assembler {
    bundles: Vec<Bundle>,
    /// Ports taken in each cycle.
    ports: Vec<u16>,
    /// No instruction goes before this cycle.
    floor: usize,
    /// For each register unit: when it can be read (issue cycle plus stage),
    ready: [usize; UNITS],
    /// when it was last read,
    read: [usize; UNITS],
    /// and when it was last written.
    written: [usize; UNITS],
    /// When data memory was last read and written, through each pointer.
    loaded: [usize; 8],
    stored: [usize; 8],
    /// Earliest cycle for a lock, after the memory accesses before it,
    sync: usize,
    /// and for `done`.
    halt: usize,
    /// Earliest cycle for a memory access, after the locks before it.
    memory: usize,
    labels: Vec<Option<usize>>,
    jumps: Vec<(usize, Label)>,
}

impl Default for Assembler {
    fn default() -> Self {
        Self {
            bundles: Vec::new(),
            ports: Vec::new(),
            floor: 0,
            ready: [0; UNITS],
            read: [0; UNITS],
            written: [0; UNITS],
            loaded: [0; 8],
            stored: [0; 8],
            sync: 0,
            halt: 0,
            memory: 0,
            labels: Vec::new(),
            jumps: Vec::new(),
        }
    }
}

impl Assembler {
    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    /// Starts a block at `label`.
    pub fn bind(&mut self, label: Label) {
        let start = self.drain();
        self.bundles.resize(start, Bundle::default());
        self.floor = start;
        self.labels[label.0] = Some(start);
    }

    /// The first cycle where nothing issued before is still in flight.
    fn drain(&self) -> usize {
        let registers = (0..UNITS).map(|u| {
            let ready = self.ready[u].saturating_sub(1);
            ready.max(self.read[u]).max(self.written[u])
        });
        let memory = self.loaded.iter().chain(&self.stored).max().unwrap();
        let memory = (memory + 1).saturating_sub(MEMORY_STAGE);
        registers
            .chain([self.bundles.len(), memory, self.sync, self.memory])
            .max()
            .unwrap()
    }

    fn ports_free(&self, inst: &Inst, cycle: usize) -> bool {
        inst.ports.iter().all(|&(mask, first, count)| {
            let start = cycle + first as usize;
            let end = start + count as usize;
            (start..end).all(|c| self.ports.get(c).is_none_or(|&taken| taken & mask == 0))
        })
    }

    pub fn emit(&mut self, inst: Inst) {
        let mut cycle = self.floor;
        for &(reg, stage) in inst.uses.iter().flatten() {
            for u in reg.units() {
                cycle = cycle.max(self.ready[u].saturating_sub(stage as usize));
            }
        }
        for &(reg, stage) in inst.defs.iter().flatten() {
            for u in reg.units() {
                let last = self.read[u].max(self.written[u]);
                cycle = cycle.max((last + 1).saturating_sub(stage as usize));
            }
        }
        cycle = match inst.kind {
            Kind::Plain => cycle,
            Kind::Load(ptr) => {
                let after = self.stored[ptr as usize];
                cycle
                    .max(self.memory)
                    .max((after + 1).saturating_sub(MEMORY_STAGE))
            }
            Kind::Store(ptr) => {
                let after = self.stored[ptr as usize].max(self.loaded[ptr as usize]);
                cycle
                    .max(self.memory)
                    .max((after + 1).saturating_sub(MEMORY_STAGE))
            }
            Kind::Lock => cycle.max(self.sync),
            // Everything before must have run.
            Kind::Done => cycle.max(self.halt).max(self.bundles.len()),
            // The delay slots cover the end of the block.
            Kind::Jump(_) => cycle
                .max(self.bundles.len().saturating_sub(1 + DELAY_SLOTS))
                .max(self.drain().saturating_sub(1 + DELAY_SLOTS)),
        };
        while !self.ports_free(&inst, cycle)
            || self
                .bundles
                .get_mut(cycle)
                .is_some_and(|b| b.slot(inst.slot).is_none())
        {
            cycle += 1;
        }

        // Place it.
        if self.bundles.len() <= cycle {
            self.bundles.resize(cycle + 1, Bundle::default());
        }
        *self.bundles[cycle].slot(inst.slot).unwrap() = Some(inst.bits);
        for &(mask, first, count) in inst.ports.iter() {
            let end = cycle + (first + count) as usize;
            if self.ports.len() < end {
                self.ports.resize(end, 0);
            }
            for taken in &mut self.ports[cycle + first as usize..end] {
                *taken |= mask;
            }
        }
        for &(reg, stage) in inst.uses.iter().flatten() {
            for u in reg.units() {
                self.read[u] = self.read[u].max(cycle + stage as usize);
            }
        }
        for &(reg, stage) in inst.defs.iter().flatten() {
            for u in reg.units() {
                self.written[u] = cycle + stage as usize;
                self.ready[u] = cycle + stage as usize + 1;
            }
        }
        match inst.kind {
            Kind::Plain => {}
            Kind::Load(ptr) | Kind::Store(ptr) => {
                let time = cycle + MEMORY_STAGE;
                let last = match inst.kind {
                    Kind::Load(_) => &mut self.loaded[ptr as usize],
                    _ => &mut self.stored[ptr as usize],
                };
                *last = time.max(*last);
                self.sync = self.sync.max(time - 1);
                self.halt = self.halt.max(cycle + MEMORY_TO_DONE);
            }
            Kind::Lock => {
                self.sync = cycle + 1;
                self.memory = self.memory.max(cycle + LOCK_TO_MEMORY);
                self.halt = self.halt.max(cycle + 1);
            }
            Kind::Done => self.floor = cycle + 1,
            Kind::Jump(label) => {
                self.jumps.extend(label.map(|label| (cycle, label)));
                self.bundles
                    .resize(cycle + 1 + DELAY_SLOTS, Bundle::default());
                self.floor = self.bundles.len();
            }
        }
    }

    /// The byte address of a bound label.
    pub fn address(&self, label: Label) -> u32 {
        self.labels[label.0].expect("Unbound label") as u32 * 16
    }

    /// Machine code, for program memory at address 0.
    pub fn finish(mut self) -> Vec<u8> {
        for &(cycle, label) in self.jumps.iter() {
            let target = self.labels[label.0].expect("Unbound label") * 16;
            let lng = self.bundles[cycle].lng.as_mut().unwrap();
            *lng = set_target(*lng, target);
        }
        let size = self.bundles.len();
        assert!(size <= MAX_BUNDLES, "Code is too big: {size} bundles");
        self.bundles.iter().flat_map(Bundle::encode).collect()
    }
}
