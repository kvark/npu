//! Matrix products as pipelines of the tiles.
//!
//! A product goes in blocks of rows of `x`, each broadcast to all tiles, and
//! chunks of output channels, dealt to the tiles in turn: the `j`th task of a
//! tile loads its weights and its rows of the weights table into one of two
//! buffers, runs on its DPU into one of two buffers of results, which a
//! transfer takes out to DDR. Each task of a tile has four barriers: its
//! descriptors placed, its inputs loaded, its DPU done and its results out.
//! A tile cycles through 3 sets of them, which it may: the loads of task `j`
//! wait for the DPU of task `j - 2`, and its DPU for the results of task
//! `j - 2` out, so the barriers of task `j - 3` are consumed by then. That
//! takes the transfers of a tile running in order: all go to the lists of one
//! DMA engine, by the tile's parity. After each block, a transfer that does
//! nothing waits on each engine for the results out of its tiles' last two
//! tasks, which no DPU waits for, and the next block of `x` waits for both.
//!
//! Elementwise operations run on the first SHAVE core of each tile, in
//! chunks that are tasks of the tiles like those of their DPUs: their
//! operands go to the buffers of weights, their results to those of results.
//! They follow all before, and all after follow them, as blocks do.

use super::{
    dpu,
    inference::{Barrier, Builder, Shape, Shave, Transfer, WORKSPACE, cmx},
    shave,
};

/// Most bytes of a block of `x`.
const MOST_X: u32 = 640 << 10;
/// Most output channels of a task.
const MOST_CHANNELS: u32 = 512;
const TABLE_BYTES: u32 = MOST_CHANNELS * dpu::TABLE_ROW;
const ENGINES: u32 = 2;

/// Sets of barriers a tile cycles through.
const DEPTH: u32 = 3;
/// Barriers of each task.
const PLACED: u32 = 0;
const LOADED: u32 = 1;
const DONE: u32 = 2;
const OUT: u32 = 3;

/// Bytes of the parts of the CMX of each tile, after a block of `x`: two
/// buffers each of rows of the weights table, of weights and of results.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    x: u32,
    weights: u32,
    results: u32,
}

impl Layout {
    /// One for products of `(m, k)`: rows of `x`, and its columns.
    pub(crate) fn new(products: impl Iterator<Item = (u32, u32)>) -> Self {
        let (mut x, mut ratio) = (16 << 10, 0f64);
        for (m, k) in products {
            let rows = m.min(MOST_X / (2 * k).max(1));
            x = x.max((rows * k * 2).next_multiple_of(4 << 10));
            ratio = ratio.max((4 * rows) as f64 / (2 * k) as f64);
        }
        if ratio == 0.0 {
            // No products: results the size of each operand.
            ratio = 0.5;
        }
        let rest = (WORKSPACE.end - WORKSPACE.start - x - 2 * TABLE_BYTES) / 2;
        let results = ((rest as f64 * ratio / (1.0 + ratio)) as u32).next_multiple_of(1 << 10);
        Self {
            x,
            weights: rest - results,
            results,
        }
    }

    fn table(&self, buffer: u32) -> u32 {
        WORKSPACE.start + self.x + buffer * TABLE_BYTES
    }
    fn weights(&self, buffer: u32) -> u32 {
        self.table(2) + buffer * self.weights
    }
    fn results(&self, buffer: u32) -> u32 {
        self.weights(2) + buffer * self.results
    }

    /// Rows of `x [m, k]` in a block and output channels of `n` in a chunk,
    /// or `None` if the product does not fit.
    pub(crate) fn blocks(&self, m: u32, k: u32, n: u32, tiles: u32) -> Option<(u32, u32)> {
        if !k.is_multiple_of(16) || k == 0 || m == 0 || n == 0 {
            return None;
        }
        let rows = m.min(self.x / (2 * k)).min(1 << 13);
        let fair = n.div_ceil(tiles).next_multiple_of(16);
        let channels = (self.weights / (2 * k))
            .min(self.results / (4 * rows.max(1)))
            .min(MOST_CHANNELS)
            .min(fair)
            / 16
            * 16;
        (rows > 0 && channels > 0).then_some((rows, channels))
    }
}

/// A product of `x [m, k]` by `weights [n, k]` into `output [m, n]`, at
/// places in DDR. `x` is in `bf16` if `in_bf16`, else `f32` rounded on
/// transfer; `output` is written in `bf16` if `out_bf16`, else `f32`.
/// Weights are in `bf16`, of `n` rounded up to 16, and the weights table
/// has rows for them as [`table`] writes.
pub(crate) struct Product {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub x: u64,
    pub in_bf16: bool,
    pub out_bf16: bool,
    pub weights: u64,
    pub table: u64,
    pub output: u64,
}

/// `output = a op b` of `count` `f32` values at places in DDR, by the kernel
/// at `entry` in the window of the SHAVE runtime.
pub(crate) struct Elementwise {
    pub a: u64,
    pub b: u64,
    pub output: u64,
    pub count: u32,
    /// The buffer of the SHAVE runtime and its kernels.
    pub window: u64,
    pub entry: u32,
}

/// The weights table of `n` output channels, rounded up to 16, of `k`
/// weights each, in chunks of `channels`, their results scaled by `scales`.
pub(crate) fn table(k: u32, channels: u32, scales: &[f32], out: &mut Vec<u8>) {
    let n = (scales.len() as u32).next_multiple_of(16);
    for o in 0..n {
        let scale = scales.get(o as usize).copied().unwrap_or(0.0);
        let row = [o % channels * k * 2, 0xFF_FFFF, scale.to_bits(), 0];
        out.extend(row.iter().flat_map(|word| word.to_le_bytes()));
    }
}

/// Barriers of a task.
#[derive(Clone, Copy)]
struct Task {
    barriers: [Barrier; 4],
}

pub(crate) struct Pipeline {
    builder: Builder,
    layout: Layout,
    tiles: u32,
    /// Tasks of each tile so far.
    tasks: Vec<Vec<Task>>,
    /// The transfers after the results out of the last block.
    drain: Option<Barrier>,
    drains: u32,
}

impl Pipeline {
    pub(crate) fn new(tiles: u32, layout: Layout) -> Self {
        Self {
            builder: Builder::new(tiles),
            layout,
            tiles,
            tasks: vec![Vec::new(); tiles as usize],
            drain: None,
            drains: 0,
        }
    }

    fn task(&mut self, tile: u32) -> Task {
        let j = self.tasks[tile as usize].len() as u32;
        let base = tile * 4 * DEPTH + j % DEPTH * 4;
        let barriers = [PLACED, LOADED, DONE, OUT].map(|kind| self.builder.barrier(base + kind));
        let task = Task { barriers };
        self.tasks[tile as usize].push(task);
        task
    }

    /// A barrier of the task `back` before the last of `tile`, if any.
    fn before(&self, tile: u32, back: usize, kind: u32) -> Option<Barrier> {
        let tasks = &self.tasks[tile as usize];
        let index = tasks.len().checked_sub(1 + back)?;
        Some(tasks[index].barriers[kind as usize])
    }

    pub(crate) fn product(&mut self, p: &Product) {
        let layout = self.layout;
        let (rows, channels) =
            (layout.blocks(p.m, p.k, p.n, self.tiles)).expect("Product does not fit");
        let chunks = p.n.div_ceil(channels);
        let x_elem = if p.in_bf16 { 2 } else { 4 };
        let out_elem = if p.out_bf16 { 2 } else { 4 };
        let all = (1 << self.tiles) - 1;
        for m0 in (0..p.m).step_by(rows as usize) {
            let block_rows = rows.min(p.m - m0);
            // The first task of each tile, whose loads include the block.
            let first: Vec<Task> = (0..self.tiles.min(chunks)).map(|t| self.task(t)).collect();
            self.builder.transfer(
                Transfer {
                    src: p.x + (m0 * p.k * x_elem) as u64,
                    dst: cmx(all, WORKSPACE.start),
                    src_shape: Shape::linear(block_rows * p.k * x_elem),
                    dst_shape: Shape::linear(block_rows * p.k * 2),
                    to_bf16: !p.in_bf16,
                },
                &Vec::from_iter(self.drain),
                &Vec::from_iter(first.iter().map(|t| t.barriers[LOADED as usize])),
            );
            for c in 0..chunks {
                let tile = c % self.tiles;
                let engine = (tile % ENGINES) as usize;
                // The first of each tile was made with the block's transfer.
                let task = match c < self.tiles {
                    true => first[tile as usize],
                    false => self.task(tile),
                };
                let j = self.tasks[tile as usize].len() as u32 - 1;
                let [placed, loaded, done, out] = task.barriers;
                let n0 = c * channels;
                let task_channels = channels.min(p.n.next_multiple_of(16) - n0);
                let real = channels.min(p.n - n0);
                let buffer = j % 2;
                let registers = dpu::product(&dpu::Product {
                    m: block_rows,
                    k: p.k,
                    n: task_channels,
                    x: WORKSPACE.start,
                    weights: layout.weights(buffer),
                    table: layout.table(buffer),
                    output: layout.results(buffer),
                });
                let mut wait = vec![loaded];
                wait.extend(self.before(tile, 2, OUT));
                self.builder
                    .dpu(engine, tile, registers, &wait, &[done], placed);
                let mut wait = vec![placed];
                wait.extend(self.before(tile, 2, DONE));
                let to_tile = |offset: u32| cmx(1 << tile, offset);
                let weights = linear(
                    p.weights + (n0 * p.k * 2) as u64,
                    to_tile(layout.weights(buffer)),
                    task_channels * p.k * 2,
                );
                self.builder.transfer_on(engine, weights, &wait, &[loaded]);
                let table = linear(
                    p.table + (n0 * dpu::TABLE_ROW) as u64,
                    to_tile(layout.table(buffer)),
                    task_channels * dpu::TABLE_ROW,
                );
                self.builder.transfer_on(engine, table, &[], &[loaded]);
                let results = Transfer {
                    src: to_tile(layout.results(buffer)),
                    dst: p.output + ((m0 * p.n + n0) * out_elem) as u64,
                    src_shape: Shape::rows(real * 4, block_rows, task_channels * 4),
                    dst_shape: Shape::rows(real * out_elem, block_rows, p.n * out_elem),
                    to_bf16: p.out_bf16,
                };
                self.builder.transfer_on(engine, results, &[done], &[out]);
            }
            self.drain();
        }
    }

    /// Ends what came before with a barrier: each engine's transfer that
    /// does nothing waits for the results out of its tiles that no task
    /// waits for, those of their last two tasks.
    fn drain(&mut self) {
        let drain = self
            .builder
            .barrier(4 * DEPTH * self.tiles + self.drains % 2);
        self.drains += 1;
        for engine in 0..ENGINES.min(self.tiles) {
            let tiles = (engine..self.tiles).step_by(ENGINES as usize);
            let last = tiles.flat_map(|t| [self.before(t, 0, OUT), self.before(t, 1, OUT)]);
            let wait: Vec<Barrier> = last.flatten().collect();
            self.builder
                .transfer_on(engine as usize, nothing(), &wait, &[drain]);
        }
        self.drain = Some(drain);
    }

    /// Runs `e` in chunks over the tiles, after all before.
    pub(crate) fn elementwise(&mut self, e: &Elementwise) {
        self.builder.shave_runtime(e.window);
        let layout = self.layout;
        // Chunks of whole blocks, as even over the tiles as their buffers
        // allow; the kernel may read and write past the values of the last,
        // within its buffers.
        let block = shave::BLOCK_VALUES * 4;
        let bytes = e.count * 4;
        let most = (layout.weights / 2).min(layout.results) / block * block;
        let chunk = (bytes.div_ceil(self.tiles).next_multiple_of(block)).min(most);
        for c in 0..bytes.div_ceil(chunk) {
            let (start, tile) = (c * chunk, c % self.tiles);
            let size = chunk.min(bytes - start);
            let engine = (tile % ENGINES) as usize;
            let task = self.task(tile);
            let [placed, loaded, done, out] = task.barriers;
            let buffer = (self.tasks[tile as usize].len() as u32 - 1) % 2;
            let (a, b, output) = (
                layout.weights(buffer),
                layout.weights(buffer) + chunk,
                layout.results(buffer),
            );
            let local = |offset: u32| shave::CMX | offset;
            let arguments = [local(a), local(b), local(output), size.div_ceil(block)];
            let mut wait = vec![loaded];
            wait.extend(self.before(tile, 2, OUT));
            let kernel = Shave {
                entry: e.entry,
                arguments,
            };
            self.builder
                .shave(engine, tile, kernel, &wait, &[done], placed);
            // The first of each tile waits for all before.
            let mut wait = vec![placed];
            wait.extend(self.before(tile, 2, DONE));
            wait.extend(self.drain.filter(|_| c < self.tiles));
            let to_tile = |offset: u32| cmx(1 << tile, offset);
            let from =
                |address: u64, offset: u32| linear(address + start as u64, to_tile(offset), size);
            self.builder
                .transfer_on(engine, from(e.a, a), &wait, &[loaded]);
            self.builder
                .transfer_on(engine, from(e.b, b), &[], &[loaded]);
            let results = linear(to_tile(output), e.output + start as u64, size);
            self.builder.transfer_on(engine, results, &[done], &[out]);
        }
        self.drain();
    }

    /// The schedule, and the barrier that ends it.
    pub(crate) fn finish(self) -> (Builder, Barrier) {
        (self.builder, self.drain.expect("Nothing to run"))
    }
}

/// A transfer that does nothing, but wait and post.
fn nothing() -> Transfer {
    Transfer {
        src: cmx(1, WORKSPACE.start),
        dst: cmx(1, WORKSPACE.start),
        src_shape: Shape::linear(0),
        dst_shape: Shape::linear(0),
        to_bf16: false,
    }
}

fn linear(src: u64, dst: u64, bytes: u32) -> Transfer {
    Transfer {
        src,
        dst,
        src_shape: Shape::linear(bytes),
        dst_shape: Shape::linear(bytes),
        to_bf16: false,
    }
}
