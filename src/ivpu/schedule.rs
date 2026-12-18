//! Schedules that run themselves: inferences of the `nnrt` interface that the
//! firmware only starts, and hears of once their last barrier is posted.
//!
//! Two DMA engines each run a list of transfers from DDR and one of transfers
//! from CMX, the memory of the tiles. Each tile has a DPU and a SHAVE core,
//! each of which runs its tasks in order. Tasks wait for barriers and post to
//! them.
//!
//! # Barriers
//!
//! There are 16 physical barriers a tile, which a schedule takes in turn.
//! Each has a queue of the counts of its next uses, which the first transfers
//! of the schedule fill, and others refill on the way. A task that waits for
//! a barrier whose last use is not over would take that for its own, so the
//! order of the tasks must rule it out. It follows from these rules:
//!
//! - The steps of a schedule are a chain, each waiting for the barrier of the
//!   one before: see [`Schedule::link`].
//! - What else there is, the transfers ahead of the chain, waits for a link
//!   no more than [`WINDOW`] barriers back, and is waited for by the chain
//!   no more than that later.
//! - A unit that the chain leaves alone for longer gets tasks that do nothing
//!   between, before it falls far behind.
//!
//! [`Schedule::check`] proves it of each schedule.
//!
//! # Descriptors
//!
//! Those of the tasks of DPUs and SHAVEs go to rings in the CMX of their
//! tile, in batches of half of one: transfers bring a batch, linked, then
//! write the place of its first to the queue of each unit.
//! [`Schedule::check`] proves that tasks do not wait for a batch that waits for
//! them, and that a batch is over before another takes its room.

use super::{
    dma::{self, Shape, Transfer, cmx, in_cmx, linear},
    dpu::{self, Dpu},
    shave,
};

/// Bytes of CMX for data in each tile, past the rings of descriptors.
pub(crate) const DATA: std::ops::Range<u32> = 0x2_0000..0x17_F000;
const DPU_RING: std::ops::Range<u32> = 0x4000..0x1_8000;
const SHAVE_RING: std::ops::Range<u32> = 0x1_8000..0x2_0000;
/// The queues of the DPUs, of the first SHAVE cores and of the barriers.
const DPU_QUEUES: u64 = 0x2F00_0000;
const SHAVE_QUEUES: u64 = 0x2F00_C000;
const BARRIER_QUEUES: u64 = 0x2F01_0000;
const QUEUE_STRIDE: u64 = 0x20;
/// Uses of a barrier that its queue holds, and that one write to it gives.
const QUEUED_USES: usize = 32;
const USES: usize = 4;
/// Barriers that what is not in the chain may be away from it.
const WINDOW: u32 = 35;
/// Windows that a DPU or a SHAVE core may be behind the chain, and the tasks
/// that a batch keeps room for, as many as it then takes to catch up.
const LAG: u32 = 3;
const SPARE: usize = 10;
/// Bytes of the host-parsed inference, at the start of a schedule: what the
/// command that runs it gives as its size.
pub(crate) const HOST_PARSED_BYTES: usize = 384;
const NNRT_VERSION: u32 = 0xb_000d;
const SHAVE_RUNTIME_VERSION: u32 = 0x1_0009;
/// The mode of barriers that the schedule programs by itself.
const SELF_PROGRAMMED: u8 = 3;
const DMA_WORK: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Barrier(u32);

/// A unit of the NPU, which runs its tasks in order: the lists of transfers
/// from DDR and from CMX of each engine, then the DPU and the SHAVE core of
/// each tile.
type Unit = usize;
const ENGINES: usize = 2;
const LISTS: usize = 2 * ENGINES;

fn from_ddr(engine: usize) -> Unit {
    2 * engine
}
fn from_cmx(engine: usize) -> Unit {
    2 * engine + 1
}
fn multiplier(tile: u32) -> Unit {
    LISTS + 2 * tile as usize
}
fn shave_core(tile: u32) -> Unit {
    LISTS + 2 * tile as usize + 1
}
fn tile(unit: Unit) -> u32 {
    (unit - LISTS) as u32 / 2
}

/// How the target of a transfer moves with a position that each run gives:
/// `stride` bytes for each.
#[derive(Clone, Copy)]
pub(crate) struct Moving {
    pub position: usize,
    pub stride: u32,
}

/// A transfer whose target moves: the place of its address in the encoded
/// schedule, and what that is at position 0.
pub(crate) struct Moved {
    pub place: usize,
    pub target: u64,
    pub moving: Moving,
}

#[derive(Clone)]
enum Work {
    Transfer(Transfer, Option<Moving>),
    Dpu(Box<Dpu>),
    Shave(shave::Task),
    /// Brings batch `batch` of the descriptors of a unit to its ring.
    Place {
        unit: Unit,
        batch: usize,
    },
    /// Gives a unit the place of the first task of a batch.
    Enqueue {
        unit: Unit,
        batch: usize,
    },
    /// Gives each barrier its uses from `USES * stage`.
    Program {
        stage: usize,
    },
}

struct Task {
    work: Work,
    wait: Vec<Barrier>,
    post: Vec<Barrier>,
}

/// What units do when there is nothing to do.
#[derive(Clone)]
pub(crate) struct Idle {
    pub dpu: Dpu,
    pub shave: shave::Task,
}

/// A task of the chain, for [`Schedule::step`].
pub(crate) enum Step {
    /// A transfer by one of the engines.
    Transfer(usize, Transfer, Option<Moving>),
    /// A task of the DPU of a tile.
    Dpu(u32, Box<Dpu>),
    /// A task of the SHAVE core of a tile.
    Shave(u32, shave::Task),
}

/// Writes little-endian values into bytes.
pub(crate) struct Writer<'a>(pub &'a mut [u8]);

impl Writer<'_> {
    pub(crate) fn u8(&mut self, offset: usize, value: u8) {
        self.0[offset] = value;
    }
    pub(crate) fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    /// A `VpuTaskReference`: where `count` structures are.
    pub(crate) fn reference(&mut self, offset: usize, address: u64, count: u64) {
        self.u64(offset + 24, address);
        self.u64(offset + 32, count);
    }
}

pub(crate) struct Schedule {
    tiles: u32,
    barriers: u32,
    units: Vec<Vec<Task>>,
    /// The barriers of the chain, in order.
    links: Vec<Barrier>,
    /// The last link that each unit waited for.
    seen: Vec<usize>,
    /// What the chain is to wait for next, once it is that far.
    owed: Vec<(u32, Barrier)>,
    /// Stages of uses of barriers programmed so far.
    stages: usize,
    /// Of each unit, the first task of each batch.
    batches: Vec<Vec<usize>>,
    /// Links at the end of each batch that is over.
    ends: Vec<usize>,
    /// Batches with transfers that bring them.
    placed: usize,
    runtime: u64,
    idle: Idle,
}

impl Schedule {
    /// A schedule on `tiles` tiles, with the runtime of SHAVE cores in the
    /// buffer at `runtime`.
    pub(crate) fn new(tiles: u32, runtime: u64, idle: Idle) -> Self {
        let units = LISTS + 2 * tiles as usize;
        let mut schedule = Self {
            tiles,
            barriers: 0,
            units: (0..units).map(|_| Vec::new()).collect(),
            links: Vec::new(),
            seen: vec![0; units],
            owed: Vec::new(),
            stages: QUEUED_USES / USES,
            batches: vec![vec![0]; units],
            ends: Vec::new(),
            placed: 0,
            runtime,
            idle,
        };
        // Once the first barriers are programmed, the chain starts.
        let start = schedule.barrier();
        schedule.links.push(start);
        for stage in 0..schedule.stages {
            let post = Vec::from_iter((stage + 1 == schedule.stages).then_some(start));
            schedule.add(from_ddr(0), Work::Program { stage }, Vec::new(), post);
        }
        schedule.place();
        schedule.place();
        schedule
    }

    fn physical(&self) -> u32 {
        16 * self.tiles
    }

    fn barrier(&mut self) -> Barrier {
        self.barriers += 1;
        Barrier(self.barriers - 1)
    }

    fn add(&mut self, unit: Unit, work: Work, wait: Vec<Barrier>, post: Vec<Barrier>) {
        self.units[unit].push(Task { work, wait, post });
    }

    /// Where the chain is: what [`Self::fetch`] may wait for.
    pub(crate) fn position(&self) -> usize {
        self.links.len() - 1
    }

    /// The first link that what is ahead of the chain may wait for.
    fn recent(&self) -> usize {
        let first = self.barriers.saturating_sub(WINDOW);
        self.links.partition_point(|link| link.0 < first)
    }

    /// Gives `unit` tasks that do nothing until it has seen a recent link.
    fn tend(&mut self, unit: Unit) {
        loop {
            let seen = self.seen[unit];
            let within = self.links[seen].0 + WINDOW;
            if self.barriers <= within {
                return;
            }
            let next = self.links.partition_point(|link| link.0 <= within) - 1;
            // The next link waits for it too, so it must be there.
            let next = next.min(self.links.len() - 2);
            if next <= seen {
                return;
            }
            let idle = match unit {
                0..LISTS => Work::Transfer(linear(0, 0, 0), None),
                _ if unit.is_multiple_of(2) => Work::Dpu(Box::new(self.idle.dpu.clone())),
                _ => Work::Shave(self.idle.shave),
            };
            let (wait, post) = (self.links[next], self.links[next + 1]);
            self.add(unit, idle, vec![wait], vec![post]);
            self.seen[unit] = next;
        }
    }

    /// Starts a new batch if that of `unit` has no room for a task and those
    /// that [`Self::tend`] may add.
    fn batched(&mut self, unit: Unit) {
        if unit < LISTS {
            return;
        }
        let (bytes, ring) = Self::ring(unit);
        let half = ((ring.end - ring.start) / bytes / 2) as usize;
        if self.units[unit].len() - self.batches[unit].last().unwrap() + SPARE < half {
            return;
        }
        while self.placed < self.ends.len() + 2 {
            self.place();
        }
        // What tasks of the next batch wait for must come after it does.
        (LISTS..self.units.len()).for_each(|unit| self.tend(unit));
        self.ends.push(self.position());
        for (unit, first) in self.batches.iter_mut().enumerate() {
            first.push(self.units[unit].len());
        }
    }

    /// Adds transfers that bring the next batch, once the one whose room it
    /// takes is over.
    fn place(&mut self) {
        let batch = self.placed;
        self.placed += 1;
        let over = batch.checked_sub(2).map_or(0, |b| self.ends[b]);
        self.tend(from_ddr(0));
        let link = over.max(self.recent());
        let units = LISTS..self.units.len();
        let (placed, given) = (self.barrier(), self.barrier());
        for unit in units.clone() {
            let wait = Vec::from_iter((unit == LISTS).then_some(self.links[link]));
            self.add(from_ddr(0), Work::Place { unit, batch }, wait, vec![placed]);
        }
        for unit in units.clone() {
            let wait = Vec::from_iter((unit == LISTS).then_some(placed));
            let post = Vec::from_iter((unit + 1 == units.end).then_some(given));
            self.add(from_ddr(0), Work::Enqueue { unit, batch }, wait, post);
        }
        self.seen[from_ddr(0)] = link;
        self.owed.push((self.barriers + WINDOW / 2, given));
    }

    /// What the next step of the chain waits for, and the barrier it posts.
    fn link(&mut self) -> (Vec<Barrier>, Barrier) {
        let uses = self.physical() as usize * USES;
        // Uses are programmed long before the queues run out.
        if self.barriers as usize + QUEUED_USES / 2 * uses / USES >= self.stages * uses {
            self.tend(from_ddr(0));
            let link = self.recent();
            let given = self.barrier();
            let stage = self.stages;
            self.stages += 1;
            let wait = vec![self.links[link]];
            self.add(from_ddr(0), Work::Program { stage }, wait, vec![given]);
            self.seen[from_ddr(0)] = link;
            self.owed.push((self.barriers, given));
        }
        // The next batch, if the one before the last ended a while ago.
        if self.placed < self.ends.len() + 2
            && self.ends[self.placed - 2] < self.recent().saturating_sub(1)
        {
            self.place();
        }
        // Units that have nothing to do do not fall far behind.
        for unit in LISTS..self.units.len() {
            if self.barriers > self.links[self.seen[unit]].0 + LAG * WINDOW {
                self.batched(unit);
                self.tend(unit);
            }
        }
        let mut wait = vec![*self.links.last().unwrap()];
        if let Some(index) = self.owed.iter().position(|&(due, _)| due <= self.barriers) {
            wait.push(self.owed.remove(index).1);
        }
        let post = self.barrier();
        (wait, post)
    }

    /// Adds a step to the chain: tasks that wait for the last one and for
    /// `loaded`, at most one of each DPU and SHAVE core.
    pub(crate) fn step(&mut self, tasks: Vec<Step>, loaded: &[Barrier]) {
        assert!(!tasks.is_empty());
        let last = self.position();
        let mut works = Vec::with_capacity(tasks.len());
        for task in tasks {
            let (unit, work) = match task {
                Step::Transfer(engine, transfer, moving) => {
                    let unit = match in_cmx(transfer.src) {
                        true => from_cmx(engine),
                        false => from_ddr(engine),
                    };
                    (unit, Work::Transfer(transfer, moving))
                }
                Step::Dpu(tile, task) => (multiplier(tile), Work::Dpu(task)),
                Step::Shave(tile, task) => (shave_core(tile), Work::Shave(task)),
            };
            let twice = unit >= LISTS && works.iter().any(|&(other, _)| other == unit);
            assert!(!twice, "Two tasks of unit {unit} in a step");
            self.tend(unit);
            self.batched(unit);
            works.push((unit, work));
        }
        let (mut wait, post) = self.link();
        wait.extend(loaded);
        for (unit, work) in works {
            self.add(unit, work, wait.clone(), vec![post]);
            self.seen[unit] = last;
        }
        self.links.push(post);
    }

    /// Adds transfers by `engine` from DDR ahead of the chain, once it is
    /// past position `after`, and gives the barrier they post, for a step
    /// soon.
    pub(crate) fn fetch(&mut self, engine: usize, transfers: &[Transfer], after: usize) -> Barrier {
        let unit = from_ddr(engine);
        self.tend(unit);
        let loaded = self.barrier();
        let link = after.max(self.recent());
        for (index, &transfer) in transfers.iter().enumerate() {
            let wait = Vec::from_iter((index == 0).then_some(self.links[link]));
            self.add(unit, Work::Transfer(transfer, None), wait, vec![loaded]);
        }
        self.seen[unit] = self.seen[unit].max(link);
        loaded
    }

    /// Ends the chain, once all that it is owed is done.
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        let nothing = linear(cmx(1, DATA.start), cmx(1, DATA.start), 0);
        while !self.owed.is_empty() {
            self.owed.iter_mut().for_each(|owed| owed.0 = 0);
            self.step(vec![Step::Transfer(0, nothing, None)], &[]);
        }
        self.check()
    }

    /// Bytes of a descriptor of `unit`, and the ring they go to.
    fn ring(unit: Unit) -> (u32, std::ops::Range<u32>) {
        match unit % 2 {
            0 => (dpu::BYTES, DPU_RING),
            _ => (shave::TASK_BYTES, SHAVE_RING),
        }
    }

    /// The batch of a task of `unit`, and its place in CMX: batches take the
    /// halves of the ring in turn.
    fn slot(&self, unit: Unit, index: usize) -> (usize, u32) {
        let (bytes, ring) = Self::ring(unit);
        let half = (ring.end - ring.start) / bytes / 2;
        let batch = self.batches[unit].partition_point(|&first| first <= index) - 1;
        let place = index - self.batches[unit][batch];
        assert!(place < half as usize);
        let place = (batch as u32 % 2) * half + place as u32;
        (batch, ring.start + place * bytes)
    }

    /// Tasks of a batch of `unit`.
    fn batch(&self, unit: Unit, batch: usize) -> std::ops::Range<usize> {
        let firsts = &self.batches[unit];
        let end = |b: usize| firsts.get(b).copied().unwrap_or(self.units[unit].len());
        end(batch)..end(batch + 1)
    }

    /// Whether tasks only wait for and post to barriers whose last use is
    /// over, whatever time each takes, and none waits forever.
    fn check(&self) -> Result<(), String> {
        let physical = self.physical() as usize;
        let count = self.barriers as usize;
        let mut producers = vec![0usize; count];
        let mut consumers: Vec<Vec<(Unit, usize)>> = vec![Vec::new(); count];
        for (unit, tasks) in self.units.iter().enumerate() {
            for (index, task) in tasks.iter().enumerate() {
                task.post.iter().for_each(|b| producers[b.0 as usize] += 1);
                (task.wait.iter()).for_each(|b| consumers[b.0 as usize].push((unit, index)));
            }
        }
        let last = self.links.last().unwrap().0 as usize;
        for b in 0..count {
            if producers[b] == 0 || consumers[b].is_empty() && b != last {
                return Err(format!("barrier {b} is not used"));
            }
        }
        // For each event, how many tasks of each unit have started before it.
        type Clock = Vec<u32>;
        let join = |a: &mut Clock, b: &Clock| {
            a.iter_mut().zip(b).for_each(|(a, &b)| *a = (*a).max(b));
        };
        let zero = vec![0; self.units.len()];
        let mut posted = vec![zero.clone(); count];
        let mut left = producers;
        let mut at = vec![0; self.units.len()];
        let mut clocks = vec![zero; self.units.len()];
        // When each batch of each unit was enqueued.
        let mut enqueued: Vec<Vec<Clock>> = vec![Vec::new(); self.units.len()];
        // Whether the uses of a barrier before `b` are over by `clock`.
        let over = |b: usize, clock: &Clock| {
            b.checked_sub(physical).is_none_or(|before| {
                (consumers[before].iter()).all(|&(unit, index)| clock[unit] > index as u32)
            })
        };
        loop {
            let mut moved = false;
            for unit in 0..self.units.len() {
                while let Some(task) = self.units[unit].get(at[unit]) {
                    if task.wait.iter().any(|b| left[b.0 as usize] > 0) {
                        break;
                    }
                    if unit >= LISTS {
                        let (batch, _) = self.slot(unit, at[unit]);
                        match enqueued[unit].get(batch) {
                            Some(clock) => join(&mut clocks[unit], clock),
                            None => break,
                        }
                    }
                    // For each, when the task could start but for it.
                    for b in &task.wait {
                        let mut clock = clocks[unit].clone();
                        for other in task.wait.iter().filter(|&other| other != b) {
                            join(&mut clock, &posted[other.0 as usize]);
                        }
                        if !over(b.0 as usize, &clock) {
                            return Err(format!(
                                "task {} of unit {unit} may wait for barrier {} too early",
                                at[unit], b.0
                            ));
                        }
                    }
                    for b in &task.wait {
                        let clock = std::mem::take(&mut posted[b.0 as usize]);
                        join(&mut clocks[unit], &clock);
                        posted[b.0 as usize] = clock;
                    }
                    at[unit] += 1;
                    clocks[unit][unit] = at[unit] as u32;
                    match task.work {
                        // The batch that had its room must be over.
                        Work::Place { unit: of, batch } if batch >= 2 => {
                            if clocks[unit][of] < self.batch(of, batch - 2).end as u32 {
                                return Err(format!("batch {batch} of unit {of} comes too early"));
                            }
                        }
                        Work::Enqueue { unit: of, .. } => enqueued[of].push(clocks[unit].clone()),
                        _ => {}
                    }
                    for b in &task.post {
                        if !over(b.0 as usize, &clocks[unit]) {
                            return Err(format!(
                                "task {} of unit {unit} may post to barrier {} too early",
                                at[unit] - 1,
                                b.0
                            ));
                        }
                        join(&mut posted[b.0 as usize], &clocks[unit]);
                        left[b.0 as usize] -= 1;
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        match (0..self.units.len()).find(|&unit| at[unit] < self.units[unit].len()) {
            Some(unit) => Err(format!("task {} of unit {unit} waits forever", at[unit])),
            None => Ok(()),
        }
    }

    /// Encodes the schedule, which the NPU is to see at `base`, and gives the
    /// transfers whose targets move.
    pub(crate) fn encode(&self, base: u64, out: &mut [u8]) -> Vec<Moved> {
        let last = *self.links.last().unwrap();
        let mut moved = Vec::new();
        let tiles = self.tiles as usize;
        let physical = self.physical() as usize;
        let layout = self.layout();
        out[..layout.size].fill(0);
        let mut w = Writer(out);
        let at = |offset: usize| base + offset as u64;
        let mask = |barriers: &[Barrier]| {
            barriers
                .iter()
                .fold(0u128, |m, b| m | 1 << (b.0 % physical as u32))
        };

        // VpuHostParsedInference: what the tiles need, and how long it takes
        // at each frequency, which the firmware asks for.
        w.u32(8, 0x18_0000 - 0x1_8000);
        w.u8(18, tiles as u8);
        w.u32(24, 700);
        w.u32(28, 100);
        w.u32(32, 2000);
        w.u32(36, 100);
        for f in 0..5 {
            for b in 0..5 {
                w.u64(40 + (f * 5 + b) * 8, 10 + 2 * b as u64);
                w.f32(240 + (f * 5 + b) * 4, 0.2 * b as f32);
            }
        }
        w.reference(344, at(layout.mapped), 1);
        let mi = layout.mapped;
        w.u32(mi, NNRT_VERSION);
        w.reference(mi + 1688, at(layout.managed), 1);

        // Barriers: who posts to and waits for each.
        let mut producers = vec![0u32; self.barriers as usize];
        let mut consumers = vec![0u32; self.barriers as usize];
        for task in self.units.iter().flatten() {
            task.wait.iter().for_each(|b| consumers[b.0 as usize] += 1);
            task.post.iter().for_each(|b| producers[b.0 as usize] += 1);
        }
        consumers[last.0 as usize] = 1;

        // VpuManagedMappedInference.
        let mmi = layout.managed;
        w.u32(mmi, NNRT_VERSION);
        w.u32(mmi + 4, last.0);
        let lists = self.lists();
        w.reference(mmi + 8, at(layout.work_items), lists.len() as u64);
        w.reference(mmi + 48, at(layout.configs), self.barriers as u64);
        let uses = layout.uses;
        w.reference(mmi + 248, at(layout.counts), (uses * physical) as u64);
        w.reference(mmi + 288, at(layout.refills), physical as u64);
        w.reference(
            mmi + 328,
            at(layout.initial),
            physical.min(self.barriers as usize) as u64,
        );
        w.reference(mmi + 368, at(layout.config), 1);
        let used = |first: usize| {
            (0..tiles).fold(0u8, |m, t| {
                m | u8::from(!self.units[first + 2 * t].is_empty()) << t
            })
        };
        w.u8(mmi + 408, used(5));
        w.u8(mmi + 409, used(4));
        let engines = |list: usize| {
            (0..2).fold(0, |m, e| {
                m | u8::from(!self.units[2 * e + list].is_empty()) << e
            })
        };
        w.u8(mmi + 411, engines(0));
        w.u8(mmi + 412, engines(1));
        w.u8(mmi + 415, SELF_PROGRAMMED);
        w.u32(mmi + 456, uses as u32);
        w.u32(mmi + 696, lists.len() as u32);
        for (item, &unit) in lists.iter().enumerate() {
            let o = layout.work_items + 64 * item;
            w.u64(o, at(layout.transfers[unit]));
            w.u8(o + 8, DMA_WORK);
            w.u8(o + 9, (unit / 2) as u8);
            w.u8(o + 10, (unit % 2) as u8);
        }
        for b in 0..self.barriers as usize {
            let o = layout.configs + 24 * b;
            let next = b + physical;
            let last_use = next >= self.barriers as usize;
            w.u32(o, if last_use { u32::MAX } else { next as u32 });
            w.u16(o + 4, producers[b] as u16);
            w.u16(o + 6, consumers[b] as u16);
            w.u8(o + 8, (b % physical) as u8);
            // Their counts in the queues, the last with an interrupt.
            assert!(producers[b] < 256 && consumers[b] < 256, "Barrier {b}");
            let ends = u32::from(b == last.0 as usize) << 8;
            let count = producers[b] | ends | consumers[b] << 16;
            let (use_, p) = (b / physical, b % physical);
            w.u32(layout.counts + 4 * (p * uses + use_), count);
            // As the transfers that program them read them.
            let (stage, place) = (use_ / USES, use_ % USES);
            let stage = layout.stages + 4 * USES * physical * stage;
            w.u32(stage + 4 * (p * USES + place), count);
        }
        for p in 0..physical {
            w.u32(layout.refills + 4 * p, uses as u32);
            w.u32(layout.initial + 4 * p, p as u32);
        }

        for (unit, tasks) in self.units.iter().enumerate() {
            for (i, task) in tasks.iter().enumerate() {
                let (wait, post) = (mask(&task.wait), mask(&task.post));
                let next = || {
                    let (batch, _) = self.slot(unit, i);
                    let more = self.batch(unit, batch).contains(&(i + 1));
                    more.then(|| self.slot(unit, i + 1).1)
                };
                let transfer = match task.work {
                    Work::Transfer(transfer, _) => transfer,
                    Work::Dpu(ref task) => {
                        let o = layout.tasks[unit] + dpu::BYTES as usize * i;
                        dpu::encode(&mut w, o, task, self.slot(unit, i).1, next(), wait, post);
                        continue;
                    }
                    Work::Shave(ref task) => {
                        let o = layout.tasks[unit] + shave::TASK_BYTES as usize * i;
                        let words = task.words(self.slot(unit, i).1, next(), wait, post);
                        for (k, word) in words.into_iter().enumerate() {
                            w.u32(o + 4 * k, word);
                        }
                        continue;
                    }
                    Work::Place { unit, batch } => {
                        let (bytes, ring) = Self::ring(unit);
                        let range = self.batch(unit, batch);
                        let slot = match range.is_empty() {
                            true => ring.start,
                            false => self.slot(unit, range.start).1,
                        };
                        linear(
                            at(layout.tasks[unit] + range.start * bytes as usize),
                            cmx(1 << tile(unit), slot),
                            range.len() as u32 * bytes,
                        )
                    }
                    Work::Enqueue { unit, batch } => {
                        let range = self.batch(unit, batch);
                        let word = layout.words + 4 * (batch * self.units.len() + unit);
                        let queue = match unit % 2 {
                            0 => DPU_QUEUES + tile(unit) as u64 * QUEUE_STRIDE,
                            _ => SHAVE_QUEUES + tile(unit) as u64 * 2 * QUEUE_STRIDE,
                        };
                        if !range.is_empty() {
                            let offset = if unit % 2 == 0 { dpu::VARIANT } else { 0 };
                            let slot = self.slot(unit, range.start).1;
                            w.u32(word, (slot + offset) >> 5);
                        }
                        // Nothing for a unit without tasks.
                        linear(at(word), queue, if range.is_empty() { 0 } else { 4 })
                    }
                    Work::Program { stage } => Transfer {
                        src: at(layout.stages + 4 * USES * physical * stage),
                        dst: BARRIER_QUEUES,
                        src_shape: Shape::linear((4 * USES * physical) as u32),
                        dst_shape: Shape::rows(
                            4 * USES as u32,
                            physical as u32,
                            QUEUE_STRIDE as u32,
                        ),
                        to_bf16: false,
                    },
                };
                let o = layout.transfers[unit] + dma::BYTES * i;
                let next = (i + 1 < tasks.len()).then(|| at(o + dma::BYTES));
                dma::encode(&mut w, o, &transfer, next, wait, post);
                if let Work::Transfer(_, Some(moving)) = task.work {
                    moved.push(Moved {
                        place: o + dma::TARGET,
                        target: transfer.dst,
                        moving,
                    });
                }
            }
        }

        for c in [mi + 1584, layout.config] {
            w.u64(c + 8, shave::WINDOW as u64);
            w.u64(c + 16, self.runtime);
            w.u32(c + 84, SHAVE_RUNTIME_VERSION);
            w.u8(c + 88, 1);
        }
        moved
    }

    /// Where the palette of each task of a DPU that takes one is in the
    /// encoded schedule, and whose it is, see [`dpu::Product::palette`].
    pub(crate) fn palettes(&self) -> Vec<(usize, (u64, u32))> {
        let layout = self.layout();
        let tasks = self.units.iter().zip(&layout.tasks);
        let palettes = tasks.flat_map(|(tasks, &first)| {
            tasks.iter().enumerate().filter_map(move |(i, task)| {
                let Work::Dpu(ref task) = task.work else {
                    return None;
                };
                let place = first + dpu::BYTES as usize * i + dpu::PALETTE;
                task.palette.map(|palette| (place, palette))
            })
        });
        palettes.collect()
    }

    /// The lists of transfers that have any.
    fn lists(&self) -> Vec<Unit> {
        let any = |&unit: &Unit| !self.units[unit].is_empty();
        (0..LISTS).filter(any).collect()
    }

    pub(crate) fn size(&self) -> usize {
        self.layout().size
    }

    fn layout(&self) -> Layout {
        let physical = self.physical() as usize;
        let barriers = self.barriers as usize;
        let mut size = HOST_PARSED_BYTES;
        let mut take = |bytes: usize| {
            let offset = size.next_multiple_of(64);
            size = offset + bytes;
            offset
        };
        let uses = barriers.div_ceil(physical);
        let stages = uses.div_ceil(USES).max(self.stages);
        let mapped = take(1728);
        let managed = take(704);
        let config = take(112);
        let work_items = take(64 * LISTS);
        let configs = take(24 * barriers);
        let initial = take(4 * physical);
        let refills = take(4 * physical);
        let counts = take(4 * uses * physical);
        let stages = take(4 * USES * physical * stages);
        let words = take(4 * self.units.len() * self.placed);
        let mut transfers = Vec::new();
        let mut tasks = Vec::new();
        for (unit, list) in self.units.iter().enumerate() {
            let transfer = unit < LISTS;
            transfers.push(take(if transfer { dma::BYTES * list.len() } else { 0 }));
            tasks.push(match transfer {
                true => 0,
                false => take(Self::ring(unit).0 as usize * list.len()),
            });
        }
        Layout {
            mapped,
            managed,
            config,
            work_items,
            configs,
            initial,
            refills,
            counts,
            uses,
            stages,
            words,
            transfers,
            tasks,
            size,
        }
    }
}

/// Places of the parts of an encoded schedule.
struct Layout {
    mapped: usize,
    managed: usize,
    config: usize,
    work_items: usize,
    configs: usize,
    initial: usize,
    refills: usize,
    counts: usize,
    uses: usize,
    stages: usize,
    words: usize,
    transfers: Vec<usize>,
    tasks: Vec<usize>,
    size: usize,
}
