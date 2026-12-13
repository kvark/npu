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

enum Pool {
    Host {
        _memory: Box<[[u8; ALIGNMENT]]>,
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
    /// Threads kept awake through each step, for the host's work after it.
    awake: Vec<usize>,
    /// Inputs, parameters and states by name.
    names: HashMap<String, NodeId>,
    /// Parameters without space in the pool, which only the NPU reads, from
    /// copies of its own.
    unstored: Vec<NodeId>,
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
        // Through a segment, the threads that the host takes before the next.
        let mut width = 1;
        for (i, step) in session.plan.iter().enumerate().rev() {
            match *step {
                Step::Cpu(id) => width = width.max(cpu::width(&session.graph, id)),
                Step::Npu(_) => session.awake[i] = std::mem::replace(&mut width, 1),
            }
        }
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
            let unstored = crate::device::Backend::unstored(&graph, desc);
            let (offsets, size) = layout(&graph, &unstored);
            if let Some((backend, plan)) = crate::device::Backend::new(&graph, &offsets, size, desc)
            {
                let base = backend.pool();
                unsafe { base.write_bytes(0, size) };
                backend.flush(0, size);
                return Self {
                    graph,
                    offsets,
                    pool: Pool::Npu(Box::new(backend)),
                    base,
                    awake: vec![1; plan.len()],
                    plan,
                    names,
                    unstored,
                };
            }
        }
        let _ = desc;
        let (offsets, size) = layout(&graph, &[]);
        let mut host = vec![[0; ALIGNMENT]; size / ALIGNMENT].into_boxed_slice();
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
            awake: vec![1; plan.len()],
            plan,
            names,
            unstored: Vec::new(),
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

    pub fn run(&mut self) {
        let tensor = |id: NodeId| cpu::Tensor {
            data: unsafe { self.base.add(self.offsets[id as usize]) },
            ty: &self.graph.node(id).ty,
        };
        let mut inputs = Vec::new();
        for (step, &awake) in self.plan.iter().zip(&self.awake) {
            match *step {
                Step::Cpu(id) => {
                    let node = self.graph.node(id);
                    inputs.clear();
                    inputs.extend(node.inputs.iter().map(|&input| tensor(input)));
                    // Distinct nodes have distinct storage unless they alias.
                    unsafe { cpu::execute(node, &inputs, tensor(id)) };
                }
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                Step::Npu(segment) => match self.pool {
                    Pool::Npu(ref mut backend) => cpu::awake(awake, || {
                        backend.run_segment(segment, &self.graph, &self.offsets)
                    }),
                    Pool::Host { .. } => unreachable!(),
                },
                #[cfg(not(any(
                    target_os = "linux",
                    target_vendor = "apple",
                    target_os = "android"
                )))]
                Step::Npu(_) => unreachable!("{awake}"),
            }
        }
    }
}
