//! Runs graphs on the Apple Neural Engine (ANE), through the `aned` daemon.
//!
//! A run of consecutive operations the Neural Engine supports is a segment,
//! lowered to one [MIL program](lower) with the parameters it reads as
//! constants. Programs are compiled at the first run, once parameters are
//! bound, and again at the next run if a parameter changes. Parameters that
//! only programs read take no room in the pool: the backend keeps them only
//! until they are compiled, so a change after that needs all of them set
//! again. The daemon keeps compiled programs, by the location of their
//! source: sources go to the temporary directory, named by their content.
//!
//! Values stay in host memory, as for the CPU: a program's inputs are
//! copied to its IOSurfaces at every run, as `fp16`, and its outputs copied
//! back. States that attention reads stay on the Neural Engine's side as
//! well, updated by the host as it writes them.

mod lower;
mod mil;
#[cfg(target_vendor = "apple")]
mod sys;

use std::collections::HashSet;
#[cfg(target_vendor = "apple")]
use std::{
    collections::HashMap,
    fs::File,
    hash::{DefaultHasher, Hash as _, Hasher as _},
    io,
    ops::Range,
    path::{Path, PathBuf},
};

#[cfg(target_vendor = "apple")]
use crate::{Bf16, Device, F16, Fallback, NotSupportedError, session::Line};
use crate::{
    ir::{DType, Graph, NodeId, Op, Unary},
    session::Step,
};
#[cfg(target_vendor = "apple")]
use lower::{MASKED, Program, Source};
use lower::{MAX_WIDTH, Segment, root, split};
#[cfg(target_vendor = "apple")]
pub(crate) use sys::temporary;
#[cfg(target_vendor = "apple")]
use sys::{Layout, Model, Request, Surface};

/// Bytes of `fp16` weights past which a run of operations is cut into
/// several programs: the system compiles a large one slowly, in memory and
/// disk space of a few times its size, which phones lack. A single
/// operation of more weights still makes one program.
const MAX_WEIGHTS: usize = 128 << 20;

/// Values are aligned to cache lines, as in the session's own pool.
#[cfg(target_vendor = "apple")]
const ALIGNMENT: usize = 64;

/// A copy of a state for the Neural Engine to read, keyed by its shared pool
/// `offset` across all entry points.
#[cfg(target_vendor = "apple")]
struct State {
    /// Where the state is in the pool, its element type, and element count.
    offset: usize,
    dtype: DType,
    count: usize,
    surface: Surface,
    layout: Layout,
}

/// A segment's program, ready to run.
#[cfg(target_vendor = "apple")]
struct Compiled {
    model: Model,
    request: Request,
    /// Surfaces filled at each run, with their sources and layouts. Inputs
    /// that are states read their copies instead.
    inputs: Vec<(Source, Surface, Layout)>,
    /// Surfaces of outputs: parts of the last dimension of values.
    outputs: Vec<(NodeId, Range<usize>, Surface, Layout)>,
}

// The pool is its own, and what the Neural Engine gave it is for any one
// thread at a time.
#[cfg(target_vendor = "apple")]
unsafe impl Send for Backend {}

#[cfg(target_vendor = "apple")]
pub(crate) struct Backend {
    /// Owned, written through pointers the session holds.
    pool: *mut [Line],
    segments: Vec<Vec<Segment>>,
    states: Vec<State>,
    /// Parameter names that programs hold as constants.
    constants: HashSet<String>,
    /// Of the constants, those only programs read, without room in the pool.
    held: HashSet<String>,
    /// Copies of held parameters by name, until every entry is compiled.
    weights: HashMap<String, Vec<u8>>,
    /// Programs of each entry's segments, if compiled with the current parameters.
    compiled: Vec<Vec<Compiled>>,
    /// Where programs are kept.
    programs: PathBuf,
}

/// The Neural Engine that sessions run on.
#[cfg(target_vendor = "apple")]
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    let info = sys::info().ok_or(NotSupportedError::NoSupportedDeviceFound)?;
    let name = match info.chip.is_empty() {
        true => "Apple Neural Engine".to_string(),
        false => format!("{} Neural Engine", info.chip),
    };
    Ok(Device {
        name,
        driver: "aned, through AppleNeuralEngine.framework".to_string(),
        details: vec![
            ("architecture".to_string(), info.architecture),
            ("cores".to_string(), info.cores.to_string()),
            ("system build".to_string(), info.build),
        ],
    })
}

/// Whether a tensor of the shape of a node can be an input or output.
fn fits(graph: &Graph, id: NodeId) -> bool {
    let shape = &graph.node(id).ty.shape;
    (1..=3).contains(&shape.len()) && shape[shape.len() - 1] <= MAX_WIDTH
}

/// Whether a node is an activation the Neural Engine can read: from the
/// pool, or computed by the program.
fn activation(graph: &Graph, id: NodeId) -> bool {
    let source = root(graph, id);
    let node = graph.node(source);
    node.ty.dtype.is_float()
        && !matches!(node.op, Op::Parameter { .. })
        && fits(graph, source)
        && fits(graph, id)
        && !split(graph, source)
}

/// Whether the Neural Engine can compute a node, given which writes are
/// taken in by attention.
fn supported(graph: &Graph, id: NodeId, absorbed: &[bool]) -> bool {
    let shape = |id: NodeId| &graph.node(id).ty.shape[..];
    let parameter = |id: NodeId| {
        let node = graph.node(root(graph, id));
        matches!(node.op, Op::Parameter { .. }) && node.ty.dtype != DType::U32
    };
    let value = |id| activation(graph, id);
    let operand = |id| value(id) || parameter(id);
    let node = graph.node(id);
    let i = &node.inputs;
    match node.op {
        Op::Cast => value(i[0]) && node.ty.dtype.is_float(),
        Op::MatMul { .. } => {
            let plain = shape(id).len() == 2;
            plain && value(i[0]) && (parameter(i[1]) || value(i[1]) && fits(graph, id))
        }
        Op::Add | Op::Mul => {
            let broadcast = |a: &[usize], b: &[usize]| {
                a.iter()
                    .rev()
                    .zip(b.iter().rev())
                    .all(|(&x, &y)| x == y || x == 1 || y == 1)
            };
            operand(i[0])
                && operand(i[1])
                && (value(i[0]) || value(i[1]))
                && fits(graph, id)
                && broadcast(shape(i[0]), shape(i[1]))
        }
        Op::Unary(Unary::Silu | Unary::Gelu | Unary::GeluTanh) => value(i[0]),
        Op::RmsNorm { .. } => value(i[0]) && parameter(i[1]),
        Op::LayerNorm { .. } => value(i[0]) && operand(i[1]) && operand(i[2]),
        Op::Rope { .. } => value(i[0]) && shape(id)[2] % 2 == 0,
        Op::Attention { causal, window: 0 } => {
            let fresh = causal && absorbed[i[1] as usize];
            let rows = shape(i[1])[0] + if fresh { shape(i[0])[0] } else { 0 };
            value(i[0])
                && fresh == (causal && absorbed[i[2] as usize])
                && (fresh || value(i[1]) && value(i[2]))
                && rows <= MAX_WIDTH
        }
        _ => false,
    }
}

/// Splits the graph between the CPU and segments for the Neural Engine.
fn plan(graph: &Graph) -> (Vec<Step>, Vec<Segment>) {
    let count = graph.nodes().len();
    let root = |id| root(graph, id) as usize;
    // Operations reading each value, through reshapes.
    let mut users = vec![Vec::new(); count];
    for (id, node) in graph.nodes().iter().enumerate() {
        if node.op.computes() {
            for &input in &node.inputs {
                users[root(input)].push(id as NodeId);
            }
        }
    }
    let outputs: HashSet<usize> = graph.outputs().iter().map(|&id| root(id)).collect();

    // Writes to a state read by nothing else, of rows that only attention
    // at the same position reads, as keys or values.
    let mut absorbed: Vec<bool> = (0..count)
        .map(|id| {
            let node = &graph.nodes()[id];
            if node.op != Op::Write || outputs.contains(&id) || users[id].is_empty() {
                return false;
            }
            let [state, value, pos] = node.inputs[..] else {
                unreachable!()
            };
            matches!(graph.node(state).op, Op::State { .. })
                && users[state as usize] == [id as NodeId]
                && fits(graph, state)
                && activation(graph, value)
                && users[id].iter().all(|&user| {
                    let attention = graph.node(user);
                    let i = &attention.inputs;
                    attention.op
                        == (Op::Attention {
                            causal: true,
                            window: 0,
                        })
                        && i[0] != id as NodeId
                        && (i[1] == id as NodeId || i[2] == id as NodeId)
                        && root(i[3]) == root(pos)
                        && graph.node(value).ty.shape[0] == graph.node(i[0]).ty.shape[0]
                })
        })
        .collect();

    // Writes must be in the segment of the attention that takes them in:
    // fewer writes taken in until they are.
    loop {
        let on_device: Vec<bool> = (0..count)
            .map(|id| absorbed[id] || supported(graph, id as NodeId, &absorbed))
            .collect();
        let mut segment_of = vec![None; count];
        let mut segments = 0;
        let mut open = false;
        // Bytes of the constants of the open segment, and their parameters.
        let (mut weights, mut constants) = (0, HashSet::new());
        for (id, node) in graph.nodes().iter().enumerate() {
            if !node.op.computes() {
                continue;
            }
            if on_device[id] {
                let new: Vec<usize> = (node.inputs.iter())
                    .map(|&input| root(input))
                    .filter(|&p| {
                        let parameter = &graph.nodes()[p];
                        matches!(parameter.op, Op::Parameter { .. })
                            && parameter.ty.dtype != DType::U32
                            && !constants.contains(&p)
                    })
                    .collect();
                let size: usize = (new.iter())
                    .map(|&p| graph.nodes()[p].ty.num_elements() * 2)
                    .sum();
                if open && weights > 0 && weights + size > MAX_WEIGHTS {
                    open = false;
                }
                if !open {
                    segments += 1;
                    open = true;
                    weights = 0;
                    constants.clear();
                }
                weights += size;
                constants.extend(new);
                segment_of[id] = Some(segments - 1);
            } else {
                open = false;
            }
        }
        let mut changed = false;
        for id in 0..count {
            if absorbed[id]
                && users[id]
                    .iter()
                    .any(|&u| segment_of[u as usize] != segment_of[id])
            {
                absorbed[id] = false;
                changed = true;
            }
        }
        if changed {
            continue;
        }

        let mut plan = Vec::new();
        let mut list: Vec<Segment> = (0..segments).map(|_| Segment::default()).collect();
        for (id, node) in graph.nodes().iter().enumerate() {
            if !node.op.computes() {
                continue;
            }
            let Some(index) = segment_of[id] else {
                plan.push(Step::Cpu(id as NodeId));
                continue;
            };
            if !matches!(plan.last(), Some(&Step::Npu(last)) if last == index) {
                plan.push(Step::Npu(index));
            }
            let segment = &mut list[index];
            segment.nodes.push(id as NodeId);
            if absorbed[id] {
                segment.writes.push(id as NodeId);
            }
        }
        for segment in list.iter_mut() {
            let written: HashSet<usize> = (segment.writes.iter())
                .map(|&w| root(graph.node(w).inputs[1]))
                .collect();
            segment.outputs = (segment.nodes.iter().copied())
                .filter(|&id| {
                    let id = id as usize;
                    !absorbed[id]
                        && (outputs.contains(&id)
                            || written.contains(&id)
                            || users[id]
                                .iter()
                                .any(|&u| segment_of[u as usize] != segment_of[id]))
                })
                .collect();
        }
        return (plan, list);
    }
}

/// Copies rows of float values (`f32`, `bf16`, or `f16`) to an `fp16`
/// surface, from row `first`. `f16` rows copy directly without conversion.
#[cfg(target_vendor = "apple")]
fn upload(surface: &Surface, layout: &Layout, data: &[u8], dtype: DType, first: usize) {
    let row_bytes = layout.width * dtype.size();
    surface.access(|bytes| {
        let rows = layout.rows().skip(first);
        for (offset, row) in rows.zip(data.chunks_exact(row_bytes)) {
            let target = &mut bytes[offset..offset + 2 * layout.width];
            match dtype {
                DType::F16 => target.copy_from_slice(row),
                DType::BF16 => {
                    for (t, &s) in target.as_chunks_mut().0.iter_mut().zip(row.as_chunks().0) {
                        let v = Bf16(u16::from_le_bytes(s)).to_f32();
                        *t = mil::f16_bits(v).to_le_bytes();
                    }
                }
                DType::F32 => {
                    for (t, &s) in target.as_chunks_mut().0.iter_mut().zip(row.as_chunks().0) {
                        *t = mil::f16_bits(f32::from_le_bytes(s)).to_le_bytes();
                    }
                }
                other => unreachable!("upload of {other:?}"),
            }
        }
    });
}

/// Copies an `fp16` surface to `columns` of the rows of `data` (`f32`,
/// `bf16`, or `f16`). `f16` columns copy directly without conversion.
#[cfg(target_vendor = "apple")]
fn download(
    surface: &Surface,
    layout: &Layout,
    data: &mut [u8],
    dtype: DType,
    columns: &Range<usize>,
) {
    let elem = dtype.size();
    let width = data.len() / elem / (layout.channels * layout.height);
    surface.access(|bytes| {
        for (offset, row) in layout.rows().zip(data.chunks_exact_mut(width * elem)) {
            let source = &bytes[offset..offset + 2 * layout.width];
            let slice = &mut row[columns.start * elem..columns.end * elem];
            match dtype {
                DType::F16 => slice.copy_from_slice(source),
                DType::BF16 => {
                    for (t, &s) in slice.as_chunks_mut().0.iter_mut().zip(source.as_chunks().0) {
                        let v = mil::f16_to_f32(u16::from_le_bytes(s));
                        *t = Bf16::from_f32(v).0.to_le_bytes();
                    }
                }
                DType::F32 => {
                    for (t, &s) in slice.as_chunks_mut().0.iter_mut().zip(source.as_chunks().0) {
                        *t = mil::f16_to_f32(u16::from_le_bytes(s)).to_le_bytes();
                    }
                }
                other => unreachable!("download of {other:?}"),
            }
        }
    });
}

/// Hashes what is written to it.
#[cfg(target_vendor = "apple")]
struct Hashing(DefaultHasher);

#[cfg(target_vendor = "apple")]
impl io::Write for Hashing {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.write(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A segment to lower, with the values of its parameters.
#[cfg(target_vendor = "apple")]
struct Lowering<'a> {
    graph: &'a Graph,
    segment: &'a Segment,
    parameter: &'a dyn Fn(NodeId, Range<usize>) -> Vec<f32>,
}

/// Lowers a program to name it by its content: the directory of `base`
/// where the daemon reads it. The constants are only hashed, not kept.
#[cfg(target_vendor = "apple")]
fn name(base: &Path, source: &Lowering) -> (PathBuf, Program) {
    let blobs = Hashing(DefaultHasher::new());
    let (program, Hashing(mut hasher)) =
        lower::lower(source.graph, source.segment, source.parameter, blobs, 0);
    program.text.hash(&mut hasher);
    (base.join(format!("{:016x}", hasher.finish())), program)
}

/// Writes the text of a program into its directory, unless it is there.
/// Files are written aside first, so that one is complete once there.
#[cfg(target_vendor = "apple")]
fn write(dir: &Path, program: &Program) {
    let path = dir.join("model.mil");
    if path.exists() {
        return;
    }
    std::fs::create_dir_all(dir).unwrap();
    let partial = path.with_extension(std::process::id().to_string());
    std::fs::write(&partial, &program.text).unwrap();
    std::fs::rename(&partial, &path).unwrap();
}

/// Writes the weights of a program into its directory, unless they are
/// there, lowering it again: they never sit in memory all at once.
#[cfg(target_vendor = "apple")]
fn write_weights(dir: &Path, program: &Program, source: &Lowering) {
    let path = dir.join(mil::WEIGHTS);
    if path.exists() {
        return;
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let partial = path.with_extension(std::process::id().to_string());
    let blobs = io::BufWriter::new(File::create(&partial).unwrap());
    let (written, blobs) = lower::lower(
        source.graph,
        source.segment,
        source.parameter,
        blobs,
        program.tensors,
    );
    assert_eq!(written.text, program.text, "Lowered again, differently");
    blobs.into_inner().unwrap();
    std::fs::rename(&partial, &path).unwrap();
}

/// The parameters that programs of `segments` hold as constants; and of
/// them, the ones that neither the steps of `plan` on the CPU nor the host
/// read, which the host needs no copy of once programs hold them.
fn constants(
    graph: &Graph,
    plan: &[Step],
    segments: &[Segment],
) -> (HashSet<NodeId>, HashSet<NodeId>) {
    let constants: HashSet<NodeId> = (segments.iter())
        .flat_map(|segment| &segment.nodes)
        .flat_map(|&id| &graph.node(id).inputs)
        .map(|&input| root(graph, input))
        .filter(|&id| matches!(graph.node(id).op, Op::Parameter { .. }))
        .collect();
    let read: HashSet<NodeId> = (plan.iter())
        .filter_map(|step| match *step {
            Step::Cpu(id) => Some(id),
            Step::Npu(_) => None,
        })
        .flat_map(|id| &graph.node(id).inputs)
        .chain(graph.outputs())
        .map(|&id| root(graph, id))
        .collect();
    let held = constants.difference(&read).copied().collect();
    (constants, held)
}

/// What [`Backend::prepare`] plans that [`Backend::new`] builds from.
#[cfg(target_vendor = "apple")]
pub(crate) struct Prepared {
    plans: Vec<Vec<Step>>,
    segments: Vec<Vec<Segment>>,
    constants: HashSet<String>,
    held: HashSet<String>,
}

#[cfg(target_vendor = "apple")]
impl Backend {
    /// Parameters that only programs read, which the backend keeps until
    /// it compiles them, rather than the pool.
    pub(crate) fn prepare(
        graphs: &[Graph],
        _desc: &crate::SessionDesc,
    ) -> (Vec<Vec<NodeId>>, Result<Prepared, Fallback>) {
        let none = |why: &str| {
            (
                vec![Vec::new(); graphs.len()],
                Err(Fallback::NoNpu(why.into())),
            )
        };
        if !sys::available() {
            return none("no Neural Engine");
        }
        let mut plans = Vec::with_capacity(graphs.len());
        let mut all_segments = Vec::with_capacity(graphs.len());
        let mut all_unstored = Vec::with_capacity(graphs.len());
        let mut all_constants: HashSet<String> = HashSet::new();
        let mut in_pool: HashSet<String> = HashSet::new();
        for graph in graphs {
            let (plan, segments) = plan(graph);
            let (consts, held) = constants(graph, &plan, &segments);
            for (id, node) in graph.nodes().iter().enumerate() {
                if let Op::Parameter { ref name } = node.op {
                    let id = id as NodeId;
                    if consts.contains(&id) {
                        all_constants.insert(name.clone());
                    }
                    if !held.contains(&id) {
                        in_pool.insert(name.clone());
                    }
                }
            }
            all_unstored.push(held.into_iter().collect());
            plans.push(plan);
            all_segments.push(segments);
        }
        if all_segments.iter().all(Vec::is_empty) {
            return none("the Neural Engine takes none of the operations");
        }
        let held = all_constants.difference(&in_pool).cloned().collect();
        (
            all_unstored,
            Ok(Prepared {
                plans,
                segments: all_segments,
                constants: all_constants,
                held,
            }),
        )
    }

    /// Plans `graphs` whose values are at `all_offsets` in a pool of
    /// `pool_size` bytes, or says why the CPU runs them.
    pub(crate) fn new(
        graphs: &[Graph],
        prepared: Result<Prepared, Fallback>,
        all_offsets: &[Vec<usize>],
        pool_size: usize,
        desc: &crate::SessionDesc,
    ) -> Result<(Self, Vec<Vec<Step>>), Fallback> {
        let Prepared {
            plans,
            segments,
            constants,
            held,
        } = prepared?;
        let mut states: Vec<State> = Vec::new();
        for ((graph, offsets), entry_segments) in graphs.iter().zip(all_offsets).zip(&segments) {
            for segment in entry_segments {
                for &write in &segment.writes {
                    let id = graph.node(write).inputs[0];
                    let offset = offsets[id as usize];
                    if states.iter().any(|s| s.offset == offset) {
                        continue;
                    }
                    let layout = Layout::of(&graph.node(id).ty.shape);
                    let surface = Surface::new(layout.size());
                    states.push(State {
                        offset,
                        dtype: graph.node(id).ty.dtype,
                        count: graph.node(id).ty.num_elements(),
                        surface,
                        layout,
                    });
                }
            }
        }
        let seg_count: usize = segments.iter().map(Vec::len).sum();
        let cpu_count: usize = plans
            .iter()
            .flat_map(|p| p.iter())
            .filter(|s| matches!(s, Step::Cpu(_)))
            .count();
        log::info!(
            "Neural Engine runs {seg_count} segments, {cpu_count} operations stay on the CPU",
        );
        let compiled = (0..segments.len()).map(|_| Vec::new()).collect();
        let backend = Self {
            pool: Box::into_raw(vec![Line::ZERO; pool_size.div_ceil(ALIGNMENT)].into_boxed_slice()),
            segments,
            states,
            constants,
            held,
            weights: HashMap::new(),
            compiled,
            programs: desc.programs.clone(),
        };
        Ok((backend, plans))
    }

    /// Host memory of all values.
    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool as *mut u8
    }

    /// Takes what the host wrote to bytes of the pool: uploads only the
    /// overlapping surface rows of each Neural Engine state copy.
    pub(crate) fn flush(&self, offset: usize, size: usize) {
        let end = offset + size;
        for state in &self.states {
            let bytes = state.count * state.dtype.size();
            let state_end = state.offset + bytes;
            if state.offset < end && offset < state_end {
                let row_bytes = state.layout.width * state.dtype.size();
                let first_row = offset.saturating_sub(state.offset) / row_bytes;
                let end_row = (end.min(state_end) - state.offset).div_ceil(row_bytes);
                let data = unsafe {
                    std::slice::from_raw_parts(
                        self.pool().add(state.offset + first_row * row_bytes),
                        (end_row - first_row) * row_bytes,
                    )
                };
                upload(&state.surface, &state.layout, data, state.dtype, first_row);
            }
        }
    }

    /// Nothing to do: runs leave outputs in the pool.
    pub(crate) fn invalidate(&self, _offset: usize, _size: usize) {}

    /// The Neural Engine counts no cycles.
    pub(crate) fn timing(&self) -> Vec<(String, Vec<u64>)> {
        Vec::new()
    }

    /// Why the CPU runs a node.
    pub(crate) fn refusal(&self, _entry: usize, graph: &Graph, id: NodeId) -> Fallback {
        let why = match graph.node(id).op {
            Op::Cast
            | Op::MatMul { .. }
            | Op::Add
            | Op::Mul
            | Op::Unary(Unary::Silu | Unary::Gelu | Unary::GeluTanh)
            | Op::RmsNorm { .. }
            | Op::LayerNorm { .. }
            | Op::Rope { .. }
            | Op::Attention { window: 0, .. } => "shapes or types the Neural Engine does not take",
            Op::Write => "a write no attention on the Neural Engine takes in",
            _ => "no Neural Engine operation",
        };
        Fallback::Refused(why.into())
    }

    pub(crate) fn set_parameter(&mut self, _entry: usize, graph: &Graph, id: NodeId, data: &[u8]) {
        let Op::Parameter { ref name } = graph.node(id).op else {
            return;
        };
        if self.held.contains(name) {
            self.weights.insert(name.clone(), data.to_vec());
        }
        if self.constants.contains(name) {
            for entry in &mut self.compiled {
                entry.clear();
            }
        }
    }

    fn position(&self, offsets: &[usize], id: NodeId) -> usize {
        unsafe { *(self.pool().add(offsets[id as usize]) as *const u32) as usize }
    }

    fn bytes(&self, offsets: &[usize], id: NodeId, size: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.pool().add(offsets[id as usize]), size) }
    }

    /// The elements of a parameter in `range`, of any type: no more, as
    /// parameters of large models take much memory as `f32`.
    fn parameter(
        &self,
        graph: &Graph,
        offsets: &[usize],
        id: NodeId,
        range: Range<usize>,
    ) -> Vec<f32> {
        let source = root(graph, id);
        let ty = &graph.node(source).ty;
        let count = ty.num_elements();
        assert!(range.end <= count, "Elements {range:?} of {count}");
        let Op::Parameter { ref name } = graph.node(source).op else {
            unreachable!()
        };
        let data: &[u8] = match self.weights.get(name) {
            Some(weights) => weights,
            None if self.held.contains(name) => {
                panic!(
                    "'{name}' is not set: once programs hold their parameters, one changed needs all"
                )
            }
            None => unsafe {
                std::slice::from_raw_parts(self.pool().add(offsets[id as usize]), ty.size())
            },
        };
        let word = |i: usize| f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        match ty.dtype {
            DType::F32 => range.map(word).collect(),
            DType::BF16 => range
                .map(|i| Bf16(u16::from_le_bytes([data[i * 2], data[i * 2 + 1]])).to_f32())
                .collect(),
            DType::F16 => range
                .map(|i| F16(u16::from_le_bytes([data[i * 2], data[i * 2 + 1]])).to_f32())
                .collect(),
            DType::Q8 => {
                // The scales of the rows, then their integers.
                let columns = *ty.shape.last().unwrap();
                let rows = count / columns;
                range
                    .map(|i| data[rows * 4 + i] as i8 as f32 * word(i / columns))
                    .collect()
            }
            DType::Q4 => {
                let columns = *ty.shape.last().unwrap();
                let rows = (range.start / columns)..range.end.div_ceil(columns);
                let mut values = vec![0.0; rows.len() * columns];
                let first = rows.start * columns;
                crate::ir::dequantize_q4(data, columns, rows, &mut values);
                values[range.start - first..range.end - first].to_vec()
            }
            DType::P4 => {
                let columns = *ty.shape.last().unwrap();
                let rows = (range.start / columns)..range.end.div_ceil(columns);
                let mut values = vec![0.0; rows.len() * columns];
                let first = rows.start * columns;
                crate::dequantize_p4(data, columns, rows, &mut values);
                values[range.start - first..range.end - first].to_vec()
            }
            DType::U32 => unreachable!(),
        }
    }

    fn compile(&mut self, entry: usize, graph: &Graph, offsets: &[usize]) -> Result<(), String> {
        let start = std::time::Instant::now();
        let mut compiled = Vec::with_capacity(self.segments[entry].len());
        for (index, segment) in self.segments[entry].iter().enumerate() {
            let parameter = |id, range| self.parameter(graph, offsets, id, range);
            let source = Lowering {
                graph,
                segment,
                parameter: &parameter,
            };
            let (dir, program) = name(&self.programs, &source);
            write(&dir, &program);
            // The weights take room, which phones lack, and only compiling
            // reads them: written where the daemon compiles, gone once it
            // has. Another process compiling the same program waits.
            let lock = File::open(dir.join("model.mil")).unwrap();
            lock.lock().unwrap();
            let identifier = dir.file_name().unwrap().to_str().unwrap();
            let mut fresh = false;
            let model = Model::load(&dir, identifier, || {
                fresh = true;
                write_weights(&dir, &program, &source)
            })
            .map_err(|e| format!("Neural Engine program {}: {e}", dir.display()));
            _ = std::fs::remove_file(dir.join(mil::WEIGHTS));
            drop(lock);
            let model = model?;
            // Inputs in the order of the model: states read their copies.
            let mut inputs = Vec::new();
            let mut states = Vec::new();
            for (name, layout) in &model.inputs {
                let (_, source, shape) = (program.inputs.iter())
                    .find(|input| &input.0 == name)
                    .unwrap_or_else(|| panic!("No input {name}"));
                assert_eq!(layout, &Layout::of(shape), "Layout of {name}");
                states.push(match *source {
                    Source::State(id) => {
                        let offset = offsets[id as usize];
                        self.states.iter().position(|s| s.offset == offset)
                    }
                    _ => {
                        let surface = Surface::new(layout.size());
                        inputs.push((source.clone(), surface, layout.clone()));
                        None
                    }
                });
            }
            let mut own = inputs.iter().map(|input| &input.1);
            let input_surfaces: Vec<&Surface> = (states.iter())
                .map(|state| match *state {
                    Some(index) => &self.states[index].surface,
                    None => own.next().unwrap(),
                })
                .collect();
            let outputs: Vec<_> = (model.outputs.iter())
                .map(|(name, layout)| {
                    let (_, id, columns) = (program.outputs.iter())
                        .find(|output| &output.0 == name)
                        .unwrap_or_else(|| panic!("No output {name}"));
                    let surface = Surface::new(layout.size());
                    (*id, columns.clone(), surface, layout.clone())
                })
                .collect();
            let output_surfaces: Vec<&Surface> = outputs.iter().map(|o| &o.2).collect();
            let request = Request::new(&input_surfaces, &output_surfaces);
            log::debug!(
                "Segment {index}: {} operations, {} inputs, {} outputs, {} KB of weights, {}",
                segment.nodes.len(),
                inputs.len(),
                outputs.len(),
                program.weights >> 10,
                if fresh { "compiled" } else { "cached" },
            );
            compiled.push(Compiled {
                model,
                request,
                inputs,
                outputs,
            });
        }
        self.compiled[entry] = compiled;
        // Free host weight copies once every entry with segments has compiled.
        let all_compiled = self
            .compiled
            .iter()
            .zip(&self.segments)
            .all(|(c, s)| c.len() == s.len());
        let freed: usize = if all_compiled {
            let bytes = self.weights.drain().map(|(_, weights)| weights.len()).sum();
            self.weights.shrink_to_fit();
            bytes
        } else {
            0
        };
        log::info!(
            "Neural Engine programs ready in {:.1?}, holding {} MB of weights the host let go of",
            start.elapsed(),
            freed >> 20
        );
        Ok(())
    }

    /// Runs a segment of the plan whole: the host waits for it.
    pub(crate) fn start_segment(
        &mut self,
        entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        self.run_segment(entry, index, graph, offsets)
    }

    /// Nothing runs past [`Self::start_segment`].
    pub(crate) fn finish_segment(&mut self) -> Result<(), String> {
        Ok(())
    }

    pub(crate) fn segment_done(&self) -> bool {
        true
    }

    /// Runs a segment of the plan, at the positions the pool holds.
    pub(crate) fn run_segment(
        &mut self,
        entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        if self.compiled[entry].is_empty() {
            self.compile(entry, graph, offsets)?;
        }
        let position = |id| self.position(offsets, id);
        let compiled = &self.compiled[entry][index];
        for (source, surface, layout) in &compiled.inputs {
            match *source {
                Source::Value(id) => {
                    let ty = &graph.node(id).ty;
                    let data = self.bytes(offsets, id, ty.size());
                    upload(surface, layout, data, ty.dtype, 0);
                }
                Source::State(_) => unreachable!(),
                Source::Rotation {
                    pos,
                    theta,
                    tokens,
                    dim,
                    sine,
                } => {
                    let start = position(pos);
                    let half = dim / 2;
                    debug_assert_eq!(layout.width, half);
                    surface.access(|bytes| {
                        for (t, offset) in layout.rows().take(tokens).enumerate() {
                            let at = (start + t) as f32;
                            let target = &mut bytes[offset..offset + 2 * half];
                            for (i, dst) in target.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                                let frequency = crate::cpu::frequency(i, theta, dim);
                                let (cos, sin) = crate::cpu::rotation(at, frequency);
                                *dst = mil::f16_bits(if sine { sin } else { cos }).to_le_bytes();
                            }
                        }
                    });
                }
                Source::Mask {
                    pos,
                    tokens,
                    rows,
                    fresh,
                } => {
                    let start = position(pos);
                    assert!(
                        start + tokens <= rows,
                        "attention past the end of the cache"
                    );
                    let length = rows + if fresh { tokens } else { 0 };
                    debug_assert_eq!(layout.width, length);
                    let zero = mil::f16_bits(0.0).to_le_bytes();
                    let masked = mil::f16_bits(MASKED).to_le_bytes();
                    surface.access(|bytes| {
                        for (t, offset) in layout.rows().take(tokens).enumerate() {
                            let target = &mut bytes[offset..offset + 2 * length];
                            for (j, dst) in target.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                                let visible = match fresh {
                                    true if j < rows => j < start,
                                    true => j - rows <= t,
                                    false => j <= start + t,
                                };
                                *dst = if visible { zero } else { masked };
                            }
                        }
                    });
                }
            }
        }

        (compiled.model.evaluate(&compiled.request))
            .map_err(|e| format!("Neural Engine run failed: {e}"))?;

        let pool = self.pool();
        for (id, columns, surface, layout) in &compiled.outputs {
            let ty = &graph.node(*id).ty;
            let data = unsafe {
                std::slice::from_raw_parts_mut(pool.add(offsets[*id as usize]), ty.size())
            };
            download(surface, layout, data, ty.dtype, columns);
        }
        for &write in &self.segments[entry][index].writes {
            let [state, value, pos] = graph.node(write).inputs[..] else {
                unreachable!()
            };
            let start = position(pos);
            let value_ty = &graph.node(value).ty;
            let rows = value_ty.shape[0];
            let row = value_ty.num_elements() / rows;
            let state_ty = &graph.node(state).ty;
            let elem = state_ty.dtype.size();
            assert!(
                start + rows <= state_ty.shape[0],
                "write past the end of the state"
            );
            let value_bytes = value_ty.size();
            let state_offset = offsets[state as usize];
            let dst_offset = state_offset + start * row * elem;
            let written = unsafe {
                std::ptr::copy_nonoverlapping(
                    pool.add(offsets[value as usize]),
                    pool.add(dst_offset),
                    value_bytes,
                );
                std::slice::from_raw_parts(pool.add(dst_offset), value_bytes)
            };
            let copy = self
                .states
                .iter()
                .find(|s| s.offset == state_offset)
                .unwrap();
            // Rows of the surface per row of the state.
            let per_row = row / copy.layout.width;
            upload(
                &copy.surface,
                &copy.layout,
                written,
                copy.dtype,
                start * per_row,
            );
        }
        Ok(())
    }
}

#[cfg(target_vendor = "apple")]
impl Drop for Backend {
    fn drop(&mut self) {
        drop(unsafe { Box::from_raw(self.pool) });
    }
}

#[cfg(test)]
mod tests {
    use super::{lower, plan};
    use crate::{
        ir::{DType, Graph, TensorType},
        session::Step,
    };

    #[test]
    fn plans_and_lowers_whisper_ops() {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[16, 64]));
        let w = g.parameter("ln_w", TensorType::f32(&[64]));
        let b = g.parameter("ln_b", TensorType::f32(&[64]));
        let h = g.layer_norm(x, w, b, 1e-5);
        let wq = g.parameter("wq", TensorType::new(&[64, 64], DType::BF16));
        let bq = g.parameter("bq", TensorType::f32(&[64]));
        let q = g.matmul_bt(h, wq);
        let q = g.add_bias(q, bq);
        let k = g.matmul_bt(h, wq);
        let v = g.matmul_bt(h, wq);
        let v = g.add_bias(v, bq);
        let [qh, kh, vh] = [q, k, v].map(|t| g.reshape(t, &[16, 2, 32]));
        let a = g.full_attention(qh, kh, vh);
        let a = g.reshape(a, &[16, 64]);
        let y = g.add(x, a);
        let y = g.gelu(y);
        g.set_outputs(&[y]);

        let (steps, segments) = plan(&g);
        assert!(steps.iter().all(|s| matches!(s, Step::Npu(_))));
        assert_eq!(segments.len(), 1);

        let zeros = |id: crate::NodeId, range: std::ops::Range<usize>| {
            let _ = id;
            vec![0.0f32; range.len()]
        };
        let (program, _) = lower::lower(&g, &segments[0], &zeros, std::io::sink(), 0);
        assert!(program.text.contains("layer_norm("));
        assert!(program.text.contains("softmax("));
        assert!(program.text.contains("maximum("));
        assert!(program.text.contains("minimum("));
        assert!(program.text.contains("exp("));
        // Full attention needs no mask input, only `x`.
        assert_eq!(program.inputs.len(), 1);
    }
}
