//! Inferences: the schedules the firmware of Intel NPUs runs, in the
//! layouts of its `nnrt` interface, with workloads it manages itself.
//!
//! The DMA engine runs two linked lists of transfers, one of those that read
//! from DDR and one of those that read from CMX, the memory of the tiles. A
//! DPU, one per tile, runs one task at a time, of the registers of an
//! invariant and a variant, which must be in the tile's CMX before the task
//! is enqueued: a transfer of the list from DDR takes them there, to a ring of
//! slots. A SHAVE core of a tile runs tasks of a kernel range, an invocation
//! and its arguments, which go to slots of their own, for the runtime of the
//! [`shave`](super::shave) module. Tasks wait for barriers and post to them;
//! physical barriers are reused by the firmware, which programs each with the
//! next of its virtual barriers once one has been consumed.

use super::shave;

/// Address of CMX as the NPU sees it: tile `t` at bit `21 + t`, with several
/// such bits a broadcast to those tiles.
pub(crate) const CMX: u64 = 0x4000_0000;
/// Bytes of CMX in each tile for data: past the slots of the descriptors, and
/// short of what the firmware keeps.
pub(crate) const WORKSPACE: std::ops::Range<u32> = 0x1_8000..0x18_0000;
/// Where descriptors go in CMX: a ring of slots of an invariant and a variant.
const SLOTS: std::ops::Range<u32> = 0x3C00..0x1_4000;
/// Where descriptors of SHAVE tasks go: a ring of slots of a kernel range,
/// an invocation and its arguments.
const SHAVE_SLOTS: std::ops::Range<u32> = 0x1_4000..0x1_8000;
const SHAVE_SLOT_BYTES: u32 = shave::RANGE_BYTES + shave::INVOCATION_BYTES + shave::ARGUMENTS_BYTES;
const INVARIANT_BYTES: usize = 352;
const VARIANT_BYTES: usize = 224;
/// Bytes of the host-parsed inference, at the start of an inference: what the
/// command that runs it gives as its size.
pub(crate) const HOST_PARSED_BYTES: usize = 384;
const SLOT_BYTES: u32 = (INVARIANT_BYTES + VARIANT_BYTES) as u32;
/// Version of the `nnrt` interface the structures follow.
const NNRT_VERSION: u32 = 0xb_000d;
/// Version of the interface of SHAVE runtimes that [`shave`] follows.
const SHAVE_RUNTIME_VERSION: u32 = 0x1_0009;
/// Type of work items of the SHAVE cores.
const SHAVE_WORK: u8 = 2;
const DMA_BYTES: usize = 224;

/// CMX address of `offset` in each of the tiles of `mask`.
pub(crate) fn cmx(mask: u32, offset: u32) -> u64 {
    CMX | (mask as u64) << 21 | offset as u64
}

fn in_cmx(address: u64) -> bool {
    address >> 32 == 0 && address & CMX != 0
}

/// The low bits of a CMX address, which name a place in any tile.
fn local(address: u64) -> u32 {
    (address & 0x1F_FFFF) as u32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Barrier(u32);

/// Bytes a transfer reads or writes: `width` contiguous, repeated along up to
/// two further dimensions of a count and a stride in bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub width: u32,
    pub dims: [(u32, u32); 2],
}

impl Shape {
    pub(crate) fn linear(width: u32) -> Self {
        Self {
            width,
            dims: [(1, 0); 2],
        }
    }

    pub(crate) fn rows(width: u32, rows: u32, stride: u32) -> Self {
        Self {
            width,
            dims: [(rows, stride), (1, 0)],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Transfer {
    pub src: u64,
    pub dst: u64,
    pub src_shape: Shape,
    pub dst_shape: Shape,
    /// Whether `f32` values read become `bf16` values written.
    pub to_bf16: bool,
}

/// Registers of a task of a DPU, without what depends on where it goes.
#[derive(Clone)]
pub(crate) struct Dpu {
    pub invariant: [u32; 72],
    pub variant: [u32; 48],
}

/// A task of a SHAVE core: its kernel's entry, in the runtime's window, and
/// its arguments.
#[derive(Clone, Copy)]
pub(crate) struct Shave {
    pub entry: u32,
    pub arguments: [u32; 4],
}

/// Whose descriptors a transfer reads instead of its source.
#[derive(Clone, Copy)]
enum Descriptors {
    Dpu(usize),
    Shave(usize),
}

struct DmaTask {
    transfer: Transfer,
    descriptors: Option<Descriptors>,
    /// Virtual barriers.
    wait: Vec<Barrier>,
    post: Vec<Barrier>,
}

struct DpuTask {
    tile: u32,
    slot: u32,
    registers: Dpu,
    wait: Vec<Barrier>,
    post: Vec<Barrier>,
    enqueue: Barrier,
}

struct ShaveTask {
    tile: u32,
    slot: u32,
    shave: Shave,
    wait: Vec<Barrier>,
    post: Vec<Barrier>,
    enqueue: Barrier,
}

/// A schedule being built: tasks in the order each queue runs them.
pub(crate) struct Builder {
    /// The physical barrier of each virtual one.
    barriers: Vec<u32>,
    /// Of each of the two DMA engines, the lists of transfers from DDR and
    /// from CMX.
    dmas: [Vec<DmaTask>; 4],
    dpus: Vec<DpuTask>,
    shaves: Vec<ShaveTask>,
    /// Descriptors placed in each tile so far, of DPUs and of SHAVEs.
    placed: [u32; 6],
    shaves_placed: [u32; 6],
    /// Where the window of the SHAVE runtime starts, if any task needs it.
    runtime: Option<u64>,
    tiles: u32,
}

/// Writes little-endian values into bytes.
struct Writer<'a>(&'a mut [u8]);

impl Writer<'_> {
    fn u8(&mut self, offset: usize, value: u8) {
        self.0[offset] = value;
    }
    fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    /// A `VpuTaskReference`: where `count` structures are.
    fn reference(&mut self, offset: usize, address: u64, count: u64) {
        self.u64(offset + 24, address);
        self.u64(offset + 32, count);
    }
}

/// Places of the parts of an encoded inference.
struct Layout {
    mapped: usize,
    managed: usize,
    config: usize,
    work_items: usize,
    task_configs: usize,
    initial: usize,
    dmas: usize,
    descriptors: usize,
    shaves: usize,
    size: usize,
}

impl Builder {
    /// A schedule on the first `tiles` tiles.
    pub(crate) fn new(tiles: u32) -> Self {
        Self {
            tiles,
            barriers: Vec::new(),
            dmas: Default::default(),
            dpus: Vec::new(),
            shaves: Vec::new(),
            placed: [0; 6],
            shaves_placed: [0; 6],
            runtime: None,
        }
    }

    /// Gives the SHAVE cores the runtime of [`shave::runtime`], at the
    /// start of the buffer at `window`.
    pub(crate) fn shave_runtime(&mut self, window: u64) {
        self.runtime = Some(window);
    }

    /// Physical barriers of a schedule on `tiles` tiles.
    pub(crate) fn physical_barriers(tiles: u32) -> u32 {
        16 * tiles
    }

    /// A virtual barrier, on a physical one, which takes it once those before
    /// on it are consumed: any task that waits for or posts to it must follow
    /// what consumes them.
    pub(crate) fn barrier(&mut self, physical: u32) -> Barrier {
        assert!(physical < Self::physical_barriers(self.tiles));
        self.barriers.push(physical);
        Barrier(self.barriers.len() as u32 - 1)
    }

    /// Appends a transfer to its list of the first engine: from CMX if its
    /// source is there.
    pub(crate) fn transfer(&mut self, transfer: Transfer, wait: &[Barrier], post: &[Barrier]) {
        self.transfer_on(0, transfer, wait, post);
    }

    /// Appends a transfer to its list of `engine`.
    pub(crate) fn transfer_on(
        &mut self,
        engine: usize,
        transfer: Transfer,
        wait: &[Barrier],
        post: &[Barrier],
    ) {
        let list = 2 * engine + usize::from(in_cmx(transfer.src));
        self.dmas[list].push(DmaTask {
            transfer,
            descriptors: None,
            wait: wait.to_vec(),
            post: post.to_vec(),
        });
    }

    /// Appends a task to the DPU of `tile`, enqueued once `placed` is
    /// consumed, which the transfer of its descriptors on `engine` posts.
    pub(crate) fn dpu(
        &mut self,
        engine: usize,
        tile: u32,
        registers: Dpu,
        wait: &[Barrier],
        post: &[Barrier],
        placed: Barrier,
    ) {
        let slots = (SLOTS.end - SLOTS.start) / SLOT_BYTES;
        let slot = SLOTS.start + self.placed[tile as usize] % slots * SLOT_BYTES;
        self.placed[tile as usize] += 1;
        assert!(tile < self.tiles);
        let index = self.dpus.len();
        self.dpus.push(DpuTask {
            tile,
            slot,
            registers,
            wait: wait.to_vec(),
            post: post.to_vec(),
            enqueue: placed,
        });
        let size = SLOT_BYTES;
        self.dmas[2 * engine].push(DmaTask {
            descriptors: Some(Descriptors::Dpu(index)),
            transfer: Transfer {
                src: 0,
                dst: cmx(1 << tile, slot),
                src_shape: Shape::linear(size),
                dst_shape: Shape::linear(size),
                to_bf16: false,
            },
            wait: Vec::new(),
            post: vec![placed],
        });
    }

    /// Appends a task to the first SHAVE core of `tile`, as for
    /// [`dpu`](Self::dpu): a barrier that nothing consumes never enqueues
    /// it.
    pub(crate) fn shave(
        &mut self,
        engine: usize,
        tile: u32,
        shave: Shave,
        wait: &[Barrier],
        post: &[Barrier],
        placed: Barrier,
    ) {
        assert!(tile < self.tiles && self.runtime.is_some());
        let slots = (SHAVE_SLOTS.end - SHAVE_SLOTS.start) / SHAVE_SLOT_BYTES;
        let slot = SHAVE_SLOTS.start + self.shaves_placed[tile as usize] % slots * SHAVE_SLOT_BYTES;
        self.shaves_placed[tile as usize] += 1;
        let index = self.shaves.len();
        self.shaves.push(ShaveTask {
            tile,
            slot,
            shave,
            wait: wait.to_vec(),
            post: post.to_vec(),
            enqueue: placed,
        });
        self.dmas[2 * engine].push(DmaTask {
            descriptors: Some(Descriptors::Shave(index)),
            transfer: Transfer {
                src: 0,
                dst: cmx(1 << tile, slot),
                src_shape: Shape::linear(SHAVE_SLOT_BYTES),
                dst_shape: Shape::linear(SHAVE_SLOT_BYTES),
                to_bf16: false,
            },
            wait: Vec::new(),
            post: vec![placed],
        });
    }

    fn layout(&self) -> Layout {
        let align = |offset: usize| offset.next_multiple_of(64);
        let mapped = HOST_PARSED_BYTES.next_multiple_of(64);
        let managed = align(mapped + 1728);
        let config = align(managed + 704);
        let work_items = align(config + 112);
        let task_configs = align(work_items + 64 * self.work_items());
        let initial = align(task_configs + 24 * self.barriers.len());
        let dmas = align(initial + 4 * Self::physical_barriers(self.tiles) as usize);
        let descriptors = align(dmas + DMA_BYTES * self.dmas.iter().map(Vec::len).sum::<usize>());
        let shaves = descriptors + SLOT_BYTES as usize * self.dpus.len();
        let size = shaves + SHAVE_SLOT_BYTES as usize * self.shaves.len();
        Layout {
            mapped,
            managed,
            config,
            work_items,
            task_configs,
            initial,
            dmas,
            descriptors,
            shaves,
            size,
        }
    }

    fn work_items(&self) -> usize {
        let lists = self.dmas.iter().filter(|list| !list.is_empty()).count();
        lists + self.dpus.len() + self.shaves.len()
    }

    /// Bytes of the inference once encoded.
    pub(crate) fn size(&self) -> usize {
        self.layout().size
    }

    /// Encodes the inference into `out`, which the NPU sees at `base`, to end
    /// once `last` is posted.
    pub(crate) fn encode(&self, base: u64, last: Barrier, out: &mut [u8]) {
        let layout = self.layout();
        out[..layout.size].fill(0);
        let mut w = Writer(out);
        let at = |offset: usize| base + offset as u64;
        let physical = |b: Barrier| self.barriers[b.0 as usize];
        let mask = |barriers: &[Barrier]| barriers.iter().fold(0u128, |m, &b| m | 1 << physical(b));
        let tiles = self.tiles;

        // VpuHostParsedInference: what the tiles need, and how long it takes
        // at each frequency, which the firmware asks for.
        w.u32(8, WORKSPACE.end - WORKSPACE.start);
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

        // VpuMappedInference: all of it managed.
        let mi = layout.mapped;
        w.u32(mi, NNRT_VERSION);
        w.reference(mi + 1688, at(layout.managed), 1);

        // VpuManagedMappedInference.
        let mmi = layout.managed;
        w.u32(mmi, NNRT_VERSION);
        w.u32(mmi + 4, last.0);
        w.reference(mmi + 8, at(layout.work_items), self.work_items() as u64);
        w.reference(
            mmi + 48,
            at(layout.task_configs),
            self.barriers.len() as u64,
        );
        // The first virtual barrier of each physical one, in their order.
        let mut initial: Vec<u32> = Vec::new();
        let mut seen = vec![false; Self::physical_barriers(self.tiles) as usize];
        for (v, &p) in self.barriers.iter().enumerate() {
            if !std::mem::replace(&mut seen[p as usize], true) {
                initial.push(v as u32);
            }
        }
        w.reference(mmi + 328, at(layout.initial), initial.len() as u64);
        w.reference(mmi + 368, at(layout.config), 1);
        // The SHAVE runtime starts on the tiles with tasks for it.
        let shave_tiles = self.shaves.iter().fold(0, |m, t| m | 1 << t.tile);
        w.u8(mmi + 408, shave_tiles);
        w.u8(mmi + 409, ((1u32 << tiles) - 1) as u8);
        let used = |list: usize| {
            (0..2).fold(0, |m, e| {
                m | u8::from(!self.dmas[2 * e + list].is_empty()) << e
            })
        };
        w.u8(mmi + 411, used(0));
        w.u8(mmi + 412, used(1));

        // Barriers: counts of who posts to and waits for each.
        let mut producers = vec![0u16; self.barriers.len()];
        let mut consumers = vec![0u16; self.barriers.len()];
        let dmas = self.dmas.iter().flatten();
        let tasks = dmas
            .map(|d| (&d.wait, &d.post))
            .chain(self.dpus.iter().map(|d| (&d.wait, &d.post)))
            .chain(self.shaves.iter().map(|s| (&s.wait, &s.post)));
        for (wait, post) in tasks {
            wait.iter().for_each(|b| consumers[b.0 as usize] += 1);
            post.iter().for_each(|b| producers[b.0 as usize] += 1);
        }

        // Work items: the heads of the lists of transfers first, then the
        // tasks of the DPUs, by the barrier that enqueues them.
        let mut item = 0;
        let work_item =
            |w: &mut Writer, item: &mut usize, desc: u64, ty: u8, unit: u8, sub_unit: u8| {
                let o = layout.work_items + 64 * *item;
                w.u64(o, desc);
                w.u8(o + 8, ty);
                w.u8(o + 9, unit);
                w.u8(o + 10, sub_unit);
                *item += 1;
            };
        let mut dma_index = 0;
        for (list, tasks) in self.dmas.iter().enumerate() {
            if !tasks.is_empty() {
                let (engine, list) = ((list / 2) as u8, (list % 2) as u8);
                work_item(
                    &mut w,
                    &mut item,
                    at(layout.dmas + DMA_BYTES * dma_index),
                    1,
                    engine,
                    list,
                );
            }
            dma_index += tasks.len();
        }
        let bootstrap = item;
        w.u32(mmi + 696, bootstrap as u32);
        // Tasks of the DPUs and of the SHAVEs: their barrier, descriptor,
        // type, tile and core. SHAVE tasks name the first core of the tile,
        // whose FIFOs the runtime reads.
        let dpus = self.dpus.iter().map(|t| {
            let desc = CMX | (t.slot + INVARIANT_BYTES as u32) as u64;
            (t.enqueue, desc, 0, t.tile, 0)
        });
        let shaves = self.shaves.iter().map(|t| {
            let desc = cmx(1 << t.tile, t.slot + shave::RANGE_BYTES);
            (t.enqueue, desc, SHAVE_WORK, t.tile, 1)
        });
        let mut order: Vec<(Barrier, u64, u8, u32, u8)> = dpus.chain(shaves).collect();
        order.sort_by_key(|&(enqueue, ..)| enqueue);
        let mut enqueued = vec![(0u32, 0u32); self.barriers.len()];
        for &(enqueue, desc, ty, tile, core) in &order {
            let entry = &mut enqueued[enqueue.0 as usize];
            if entry.1 == 0 {
                entry.0 = item as u32;
            }
            entry.1 += 1;
            work_item(&mut w, &mut item, desc, ty, tile as u8, core);
        }
        // Each virtual barrier names the next on its physical one.
        let mut next = vec![u32::MAX; self.barriers.len()];
        let mut last = vec![None; seen.len()];
        for (v, &p) in self.barriers.iter().enumerate() {
            if let Some(previous) = last[p as usize].replace(v) {
                next[previous] = v as u32;
            }
        }
        for (b, &p) in self.barriers.iter().enumerate() {
            let o = layout.task_configs + 24 * b;
            w.u32(o, next[b]);
            w.u16(o + 4, producers[b]);
            w.u16(o + 6, consumers[b]);
            w.u8(o + 8, p as u8);
            w.u32(o + 12, enqueued[b].0);
            w.u32(o + 16, enqueued[b].1);
        }
        for (i, &v) in initial.iter().enumerate() {
            w.u32(layout.initial + 4 * i, v);
        }

        // Transfers, each list linked.
        let mut index = 0;
        for tasks in &self.dmas {
            for (i, task) in tasks.iter().enumerate() {
                let o = layout.dmas + DMA_BYTES * index;
                let next = (i + 1 < tasks.len()).then(|| at(o + DMA_BYTES));
                let mut t = task.transfer;
                match task.descriptors {
                    Some(Descriptors::Dpu(i)) => {
                        t.src = at(layout.descriptors + SLOT_BYTES as usize * i);
                    }
                    Some(Descriptors::Shave(i)) => {
                        t.src = at(layout.shaves + SHAVE_SLOT_BYTES as usize * i);
                    }
                    None => {}
                }
                encode_dma(&mut w, o, &t, next, mask(&task.wait), mask(&task.post));
                index += 1;
            }
        }

        // Descriptors of the DPUs, as they go to their slots.
        for (i, task) in self.dpus.iter().enumerate() {
            let o = layout.descriptors + SLOT_BYTES as usize * i;
            let invariant = cmx(0, task.slot);
            let variant = cmx(0, task.slot + INVARIANT_BYTES as u32);
            for (r, &value) in task.registers.invariant.iter().enumerate() {
                w.u32(o + 4 * r, value);
            }
            let v = o + INVARIANT_BYTES;
            for (r, &value) in task.registers.variant.iter().enumerate() {
                w.u32(v + 4 * r, value);
            }
            let short = |address: u64| local(address) >> 5;
            // The pad value field of tensor_mode holds the invariant's place.
            let tensor_mode = task.registers.invariant[13] & 0xFFFF | short(invariant) << 16;
            w.u32(o + 52, tensor_mode);
            w.u32(o + 220, 1);
            let (wait, post) = (mask(&task.wait), mask(&task.post));
            w.u64(o + 288, (wait >> 64) as u64);
            w.u64(o + 296, wait as u64);
            w.u64(o + 304, (post >> 64) as u64);
            w.u64(o + 312, post as u64);
            w.u16(o + 344, 1);
            // Variant: its invariant, itself, the barriers again.
            w.u32(v, short(invariant) | 1 << 16);
            w.u32(v + 28, task.registers.variant[7] | 1 << 14);
            w.u64(v + 32, wait as u64);
            w.u64(v + 40, (wait >> 64) as u64);
            w.u64(v + 48, post as u64);
            w.u64(v + 56, (post >> 64) as u64);
            let s = short(variant);
            w.u32(
                v + 160,
                task.registers.variant[40] | (s & !1) << 16 | (s & 1) << 14,
            );
            w.u64(v + 192, invariant);
            w.u32(v + 200, 0);
        }

        // Descriptors of the SHAVEs, as they go to their slots: a kernel
        // range, an invocation of it, and its arguments.
        for (i, task) in self.shaves.iter().enumerate() {
            let o = layout.shaves + SHAVE_SLOT_BYTES as usize * i;
            let v = o + shave::RANGE_BYTES as usize;
            let arguments = v + shave::INVOCATION_BYTES as usize;
            let local = |offset: usize| shave::CMX | (task.slot + (offset - o) as u32);
            w.u64(o + 8, task.shave.entry as u64);
            w.u64(v, local(o) as u64);
            w.u64(v + 8, local(arguments) as u64);
            let (wait, post) = (mask(&task.wait), mask(&task.post));
            w.u64(v + 32, (wait >> 64) as u64);
            w.u64(v + 40, wait as u64);
            w.u64(v + 48, (post >> 64) as u64);
            w.u64(v + 56, post as u64);
            w.u32(v + 84, task.tile);
            for (k, &argument) in task.shave.arguments.iter().enumerate() {
                w.u32(arguments + 4 * k, argument);
            }
        }

        // VpuNNShaveRuntimeConfigs, in the mapped inference and in the
        // configuration of the runtime: ours, in the inference.
        if let Some(window) = self.runtime {
            for c in [mi + 1584, layout.config] {
                w.u64(c + 8, shave::WINDOW as u64);
                w.u64(c + 16, window);
                w.u32(c + 84, SHAVE_RUNTIME_VERSION);
                w.u8(c + 88, 1);
            }
        }
    }
}

/// Writes a `DmaDescriptor` of the 40xx layout.
fn encode_dma(w: &mut Writer, o: usize, t: &Transfer, next: Option<u64>, wait: u128, post: u128) {
    let dims = |s: &Shape| 1 + s.dims.iter().filter(|d| d.0 > 1).count() as u64;
    let num_dims = dims(&t.src_shape).max(dims(&t.dst_shape)) - 1;
    let empty = t.src_shape.width == 0;
    let conversion: u64 = if t.to_bf16 { 4 } else { 0 };
    let cfg = num_dims
        | 15 << 12
        | 15 << 16
        | 255 << 20
        | 1 << 28
        | 1 << 29
        | u64::from(empty) << 30
        | 1 << 31
        | conversion << 39;
    w.u64(o, next.unwrap_or(0));
    w.u64(o + 16, cfg);
    w.u32(o + 24, t.src_shape.width);
    w.u32(o + 28, t.dst_shape.width);
    w.u64(o + 40, t.src);
    w.u64(o + 48, t.dst);
    w.u64(o + 64, post as u64);
    w.u64(o + 72, wait as u64);
    w.u64(o + 80, (post >> 64) as u64);
    w.u64(o + 88, (wait >> 64) as u64);
    let [(src1, src_stride1), (src2, src_stride2)] = t.src_shape.dims;
    let [(dst1, dst_stride1), (dst2, dst_stride2)] = t.dst_shape.dims;
    w.u32(o + 96, src1 - 1);
    w.u32(o + 100, dst1 - 1);
    w.u32(o + 104, src_stride1);
    w.u32(o + 108, dst_stride1);
    w.u32(o + 112, src2 - 1);
    w.u32(o + 116, dst2 - 1);
    w.u32(o + 120, src_stride2);
    w.u32(o + 124, dst_stride2);
}
