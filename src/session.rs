//! Running a graph.
//!
//! All values live in one pool of memory. With an NPU, its backend provides
//! the pool, and the operations it supports run there; the CPU runs the
//! rest.

use std::{collections::HashMap, path::PathBuf};

use crate::{
    cpu,
    ir::{Element, Graph, NodeId, Op},
};

/// A step of a run.
pub(crate) enum Step {
    Cpu(NodeId),
    /// A segment of operations on the NPU.
    #[cfg_attr(
        not(any(target_os = "linux", target_vendor = "apple", target_os = "android")),
        allow(dead_code)
    )]
    Npu(usize),
}

/// Values are aligned to cache lines, which keeps the CPU and the NPU from
/// sharing one.
const ALIGNMENT: usize = 64;

/// A cache line of the pool, aligned as one.
#[derive(Clone, Copy)]
#[repr(align(64))]
pub(crate) struct Line(#[allow(dead_code)] [u8; ALIGNMENT]);
const _: () = assert!(align_of::<Line>() == ALIGNMENT && size_of::<Line>() == ALIGNMENT);

impl Line {
    pub(crate) const ZERO: Self = Self([0; ALIGNMENT]);
}

enum Pool {
    Host {
        _memory: Box<[Line]>,
    },
    #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
    Npu(Box<crate::device::Backend>),
}

/// How a session runs. Settings come only from here: the library reads no
/// environment, which callers may read to fill this in.
#[derive(Clone, Debug)]
pub struct SessionDesc {
    /// Whether to look for an NPU. The CPU runs what it does not.
    pub npu: bool,
    /// Where programs of the Neural Engine are kept, for its daemon to
    /// compile and to find again: by default, in the user's temporary
    /// directory as the system gives it.
    pub programs: PathBuf,
    /// Whether the NPU's cores count the cycles of each phase of their
    /// work, for [`Session::timing`]. Takes some of their time.
    pub timing: bool,
    /// Whether matrix products of many tokens round their activations to
    /// `bf16`, as their weights are: faster on the NPU, and less precise.
    /// Otherwise they are exact in `f32`. The CPU keeps `f32`.
    pub bf16_activations: bool,
    /// Whether matrix products on the Hexagon DSP may take its matrix unit,
    /// HMX. Otherwise its vector units run them all.
    pub hmx: bool,
    /// What a second of the CPU's counts for against one of the NPU's when
    /// placing operations on one or the other, by estimates of both. Above
    /// 1, the NPU takes them even a little slower: it leaves the CPU free,
    /// and draws less power. Infinite, it takes all that it can.
    pub cpu_weight: f32,
}

impl Default for SessionDesc {
    fn default() -> Self {
        #[cfg(target_vendor = "apple")]
        let programs = crate::ane::temporary().join("npu-ane");
        #[cfg(not(target_vendor = "apple"))]
        let programs = PathBuf::new();
        Self {
            npu: true,
            programs,
            timing: false,
            bf16_activations: false,
            hmx: true,
            cpu_weight: 1.25,
        }
    }
}

/// A graph with storage for all of its values, ready to run.
pub struct Session {
    graph: Graph,
    /// Byte offset of each node's value in the pool.
    offsets: Vec<usize>,
    pool: Pool,
    base: *mut u8,
    plan: Vec<Step>,
    /// Steps before each in the plan that it must follow.
    waits: Vec<Vec<usize>>,
    /// Threads that each step of the CPU takes.
    widths: Vec<usize>,
    /// Inputs, parameters and states by name.
    names: HashMap<String, NodeId>,
    /// Parameters without space in the pool, which only the NPU reads, from
    /// copies of its own.
    unstored: Vec<NodeId>,
    /// Whether other devices reach the pool, so runs leave outputs in memory.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    exported: bool,
}

/// Bytes of the pool: offset and size.
type Range = (usize, usize);

/// Ranges in order, with those that touch merged.
fn merged(mut ranges: Vec<Range>) -> Vec<Range> {
    ranges.retain(|r| r.1 > 0);
    ranges.sort_unstable();
    let mut out: Vec<Range> = Vec::with_capacity(ranges.len());
    for (offset, size) in ranges {
        match out.last_mut() {
            Some(last) if offset <= last.0 + last.1 => last.1 = last.1.max(offset + size - last.0),
            _ => out.push((offset, size)),
        }
    }
    out
}

/// Whether ranges in order share a byte.
fn meet(a: &[Range], b: &[Range]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].0 + a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].0 + b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

/// For each step, those before it that it must follow: that write what it
/// reads or writes, or read what it writes. A segment of the NPU takes the
/// nodes from where it is in the plan to the next step of the CPU; plans
/// where a segment comes back, or a step takes what a later one computes,
/// run in order.
fn waits(graph: &Graph, offsets: &[usize], plan: &[Step]) -> Vec<Vec<usize>> {
    let in_order = || (0..plan.len()).map(|i| (i > 0).then(|| i - 1).into_iter().collect());
    let mut nodes = vec![Vec::new(); plan.len()];
    let mut next = 0;
    for id in (0..graph.nodes().len() as NodeId).filter(|&id| graph.node(id).op.computes()) {
        let starts = match plan.get(next) {
            Some(&Step::Cpu(cpu)) => cpu == id,
            Some(&Step::Npu(_)) => true,
            None => false,
        };
        if starts {
            next += 1;
        }
        match next.checked_sub(1) {
            Some(step) if starts || matches!(plan[step], Step::Npu(_)) => nodes[step].push(id),
            _ => return in_order().collect(),
        }
    }
    let mut segments: Vec<usize> = (plan.iter())
        .filter_map(|step| match *step {
            Step::Npu(index) => Some(index),
            Step::Cpu(_) => None,
        })
        .collect();
    let count = segments.len();
    segments.sort_unstable();
    segments.dedup();
    // Each step takes what it computes or what steps before it did.
    let mut owner = vec![0; graph.nodes().len()];
    for (step, ids) in nodes.iter().enumerate() {
        ids.iter().for_each(|&id| owner[id as usize] = step);
    }
    let follows = nodes.iter().enumerate().all(|(step, ids)| {
        let inputs = ids.iter().flat_map(|&id| &graph.node(id).inputs);
        inputs
            .filter(|&&i| graph.node(i).op.computes())
            .all(|&i| owner[i as usize] <= step)
    });
    if next < plan.len() || segments.len() < count || !follows {
        return in_order().collect();
    }
    // Parameters are only read, and some have no storage.
    let storage = |id: NodeId| (offsets[id as usize], graph.node(id).ty.size());
    let read_only = |id: NodeId| matches!(graph.node(id).op, Op::Parameter { .. });
    let writes: Vec<Vec<Range>> = (nodes.iter())
        .map(|ids| merged(ids.iter().map(|&id| storage(id)).collect()))
        .collect();
    let reads: Vec<Vec<Range>> = (nodes.iter())
        .map(|ids| {
            let inputs = ids.iter().flat_map(|&id| &graph.node(id).inputs);
            merged(
                inputs
                    .filter(|&&i| !read_only(i))
                    .map(|&i| storage(i))
                    .collect(),
            )
        })
        .collect();
    (0..plan.len())
        .map(|j| {
            (0..j)
                .filter(|&i| {
                    meet(&writes[i], &reads[j])
                        || meet(&writes[i], &writes[j])
                        || meet(&reads[i], &writes[j])
                })
                .collect()
        })
        .collect()
}

/// Offsets of the values of `graph` in a pool, and its size, leaving out
/// `unstored` parameters.
fn layout(graph: &Graph, unstored: &[NodeId]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(graph.nodes().len());
    let mut size = 0;
    for (id, node) in graph.nodes().iter().enumerate() {
        let offset = match node.op.alias() {
            Some(input) => offsets[node.inputs[input] as usize],
            None if unstored.contains(&(id as NodeId)) => 0,
            None => {
                let offset = size;
                size += node.ty.size().next_multiple_of(ALIGNMENT);
                offset
            }
        };
        offsets.push(offset);
    }
    (offsets, size)
}

impl Session {
    /// Runs on the NPU if there is one, on the CPU otherwise.
    pub fn new(graph: Graph) -> Self {
        Self::with_desc(graph, &SessionDesc::default())
    }

    /// Runs on the CPU only.
    pub fn new_cpu(graph: Graph) -> Self {
        let desc = SessionDesc {
            npu: false,
            ..SessionDesc::default()
        };
        Self::with_desc(graph, &desc)
    }

    pub fn with_desc(graph: Graph, desc: &SessionDesc) -> Self {
        let mut names = HashMap::new();
        for (id, node) in graph.nodes().iter().enumerate() {
            if let Op::Input { ref name } | Op::Parameter { ref name } | Op::State { ref name } =
                node.op
            {
                let previous = names.insert(name.clone(), id as NodeId);
                assert!(previous.is_none(), "Duplicate name '{name}'");
            }
        }
        let mut session = Self::with_pool(graph, names, desc);
        session.waits = waits(&session.graph, &session.offsets, &session.plan);
        session.widths = (session.plan.iter())
            .map(|step| match *step {
                Step::Cpu(id) => cpu::width(&session.graph, id),
                Step::Npu(_) => 1,
            })
            .collect();
        for id in 0..session.graph.nodes().len() as NodeId {
            if let Op::Constant { ref data } = session.graph.node(id).op {
                let data = data.clone();
                session.write(id, &data);
            }
        }
        session
    }

    fn with_pool(graph: Graph, names: HashMap<String, NodeId>, desc: &SessionDesc) -> Self {
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if desc.npu {
            let (unstored, prepared) = crate::device::Backend::prepare(&graph, desc);
            let (offsets, size) = layout(&graph, &unstored);
            let backend = crate::device::Backend::new(&graph, prepared, &offsets, size, desc);
            if let Some((backend, plan)) = backend {
                let base = backend.pool();
                unsafe { base.write_bytes(0, size) };
                backend.flush(0, size);
                return Self {
                    graph,
                    offsets,
                    pool: Pool::Npu(Box::new(backend)),
                    base,
                    plan,
                    waits: Vec::new(),
                    widths: Vec::new(),
                    names,
                    unstored,
                    exported: false,
                };
            }
        }
        let _ = desc;
        let (offsets, size) = layout(&graph, &[]);
        let mut host = vec![Line::ZERO; size / ALIGNMENT].into_boxed_slice();
        let base = host.as_mut_ptr() as *mut u8;
        let plan: Vec<_> = (0..graph.nodes().len() as NodeId)
            .filter(|&id| graph.node(id).op.computes())
            .map(Step::Cpu)
            .collect();
        Self {
            graph,
            offsets,
            pool: Pool::Host { _memory: host },
            base,
            plan,
            waits: Vec::new(),
            widths: Vec::new(),
            names,
            unstored: Vec::new(),
            exported: false,
        }
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Whether operations run on an NPU.
    pub fn has_npu(&self) -> bool {
        !matches!(self.pool, Pool::Host { .. })
    }

    /// Cycles the NPU's cores counted, if the descriptor asked: for each
    /// phase of their work and of waiting in it, the cycles of each core.
    pub fn timing(&self) -> Vec<(String, Vec<u64>)> {
        match self.pool {
            Pool::Host { .. } => Vec::new(),
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            Pool::Npu(ref backend) => backend.timing(),
        }
    }

    /// How many operations run on the CPU.
    pub fn cpu_nodes(&self) -> usize {
        self.plan
            .iter()
            .filter(|s| matches!(s, Step::Cpu(_)))
            .count()
    }

    /// Operations that run on the CPU, each with why the NPU does not take
    /// it.
    pub fn cpu_operations(&self) -> Vec<(NodeId, String)> {
        let ids = self.plan.iter().filter_map(|step| match *step {
            Step::Cpu(id) => Some(id),
            Step::Npu(_) => None,
        });
        ids.map(|id| {
            let why = match self.pool {
                Pool::Host { .. } => "no NPU".to_string(),
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                Pool::Npu(ref backend) => backend.refusal(&self.graph, id),
            };
            (id, why)
        })
        .collect()
    }

    fn bytes_mut(&mut self, id: NodeId) -> &mut [u8] {
        let size = match self.unstored.contains(&id) {
            true => 0,
            false => self.graph.node(id).ty.size(),
        };
        unsafe { std::slice::from_raw_parts_mut(self.base.add(self.offsets[id as usize]), size) }
    }

    fn named(&self, name: &str) -> NodeId {
        *self
            .names
            .get(name)
            .unwrap_or_else(|| panic!("No input, parameter or state named '{name}'"))
    }

    /// Sets an input, parameter or state from its raw little-endian bytes.
    pub fn set_bytes(&mut self, name: &str, data: &[u8]) {
        let id = self.named(name);
        let size = self.graph.node(id).ty.size();
        assert_eq!(size, data.len(), "Size of '{name}' differs");
        self.write(id, data);
    }

    /// Writes the value of a node the host provides.
    fn write(&mut self, id: NodeId, data: &[u8]) {
        let bytes = self.bytes_mut(id);
        let stored = bytes.len();
        bytes.copy_from_slice(&data[..stored]);
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if let Pool::Npu(ref mut backend) = self.pool {
            backend.set_parameter(&self.graph, id, data);
            // Runs make inputs visible to the NPU.
            if !matches!(self.graph.node(id).op, Op::Input { .. }) && stored > 0 {
                backend.flush(self.offsets[id as usize], data.len());
            }
        }
    }

    /// Sets part of a state or an input, from byte `offset` of its value:
    /// such as rows of a cache.
    pub fn set_bytes_at(&mut self, name: &str, offset: usize, data: &[u8]) {
        let id = self.named(name);
        let op = &self.graph.node(id).op;
        assert!(
            matches!(op, Op::State { .. } | Op::Input { .. }),
            "'{name}' is set in parts, so it must be a state or an input"
        );
        let bytes = self.bytes_mut(id);
        assert!(
            offset + data.len() <= bytes.len(),
            "Past the end of '{name}'"
        );
        bytes[offset..offset + data.len()].copy_from_slice(data);
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if let Pool::Npu(ref backend) = self.pool
            && matches!(self.graph.node(id).op, Op::State { .. })
        {
            backend.flush(self.offsets[id as usize] + offset, data.len());
        }
    }

    pub fn set<T: Element>(&mut self, name: &str, data: &[T]) {
        let id = self.named(name);
        assert_eq!(
            self.graph.node(id).ty.dtype,
            T::DTYPE,
            "Type of '{name}' differs"
        );
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, size_of_val(data)) };
        self.set_bytes(name, bytes);
    }

    /// Zeroes all states.
    pub fn reset(&mut self) {
        for id in 0..self.graph.nodes().len() as NodeId {
            if let Op::State { .. } = self.graph.node(id).op {
                self.bytes_mut(id).fill(0);
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                if let Pool::Npu(ref backend) = self.pool {
                    let size = self.graph.node(id).ty.size();
                    backend.flush(self.offsets[id as usize], size);
                }
            }
        }
    }

    /// The memory of the values as a DMA-BUF, for a GPU to import, or
    /// `None` without an NPU: inputs, parameters and states at
    /// [`Self::offset`], outputs at [`Self::output_offset`]. Runs then end
    /// with the outputs in memory, and what the GPU wrote before a run is
    /// what it reads.
    #[cfg(target_os = "linux")]
    pub fn export(&mut self) -> Option<std::os::fd::OwnedFd> {
        let Pool::Npu(ref backend) = self.pool else {
            return None;
        };
        self.exported = true;
        Some(backend.export())
    }

    /// Byte offset of an input, parameter or state in the session's memory.
    pub fn offset(&self, name: &str) -> usize {
        let id = self.named(name);
        assert!(!self.unstored.contains(&id), "'{name}' has no storage");
        self.offsets[id as usize]
    }

    /// Byte offset of an output in the session's memory.
    pub fn output_offset(&self, index: usize) -> usize {
        self.offsets[self.graph.outputs()[index] as usize]
    }

    pub fn output<T: Element>(&self, index: usize) -> &[T] {
        let id = self.graph.outputs()[index];
        let ty = &self.graph.node(id).ty;
        assert_eq!(ty.dtype, T::DTYPE, "Type of output {index} differs");
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if let Pool::Npu(ref backend) = self.pool {
            backend.invalidate(self.offsets[id as usize], ty.size());
        }
        let data = unsafe { self.base.add(self.offsets[id as usize]) } as *const T;
        unsafe { std::slice::from_raw_parts(data, ty.num_elements()) }
    }

    /// Runs the plan: the CPU takes each of its steps once what it takes is
    /// done, the first in the plan first, while the NPU runs the first
    /// segment that can.
    pub fn run(&mut self) {
        let tensor = |id: NodeId| cpu::Tensor {
            data: unsafe { self.base.add(self.offsets[id as usize]) },
            ty: &self.graph.node(id).ty,
        };
        let (mut done, mut first) = (vec![false; self.plan.len()], 0);
        let mut running: Option<usize> = None;
        let mut inputs = Vec::new();
        loop {
            while done.get(first) == Some(&true) {
                first += 1;
            }
            // A segment done goes, for the next to start.
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Some(i) = running
                && let Pool::Npu(ref mut backend) = self.pool
                && backend.segment_done()
            {
                backend.finish_segment();
                (done[i], running) = (true, None);
            }
            let ready = |i: usize| !done[i] && self.waits[i].iter().all(|&w| done[w]);
            let next = |npu: bool| {
                (first..self.plan.len())
                    .find(|&i| matches!(self.plan[i], Step::Npu(_)) == npu && ready(i))
            };
            let (start, cpu) = (running.map_or_else(|| next(true), |_| None), next(false));
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Some(i) = start
                && let Pool::Npu(ref mut backend) = self.pool
            {
                let Step::Npu(segment) = self.plan[i] else {
                    unreachable!()
                };
                backend.start_segment(segment, &self.graph, &self.offsets);
                running = Some(i);
            }
            let _ = start;
            if let Some(i) = cpu {
                let Step::Cpu(id) = self.plan[i] else {
                    unreachable!()
                };
                let node = self.graph.node(id);
                inputs.clear();
                inputs.extend(node.inputs.iter().map(|&input| tensor(input)));
                // Distinct nodes have distinct storage unless they alias.
                unsafe { cpu::execute(node, &inputs, tensor(id)) };
                done[i] = true;
                continue;
            }
            let Some(i) = running.take() else {
                break;
            };
            // Threads stay awake for the host's work after.
            let width = (first..self.plan.len())
                .find(|&j| !done[j] && j != i)
                .map_or(1, |j| self.widths[j]);
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Pool::Npu(ref mut backend) = self.pool {
                cpu::awake(width, || backend.finish_segment());
            }
            let _ = width;
            done[i] = true;
        }
        assert!(done.iter().all(|&d| d), "Steps wait for each other");
        #[cfg(target_os = "linux")]
        if let Pool::Npu(ref backend) = self.pool
            && self.exported
        {
            for &id in self.graph.outputs() {
                backend.invalidate(self.offsets[id as usize], self.graph.node(id).ty.size());
            }
        }
    }
}
