//! Running a graph.
//!
//! All values live in one pool of memory. With an NPU, its backend provides
//! the pool, and the operations it supports run there; the CPU runs the
//! rest.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    path::PathBuf,
};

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

/// Why an operation runs on the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// No NPU runs the session: none was asked for or found, it could not
    /// be opened, or it could not set up for the graphs. Says why.
    NoNpu(String),
    /// The NPU takes the operation, but by the estimates of both, the CPU
    /// runs it, or the whole graph, sooner.
    Estimated,
    /// The NPU takes no such operation: why, as of its shapes, types or
    /// neighbors.
    Refused(String),
}

impl fmt::Display for Fallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoNpu(ref why) => write!(f, "no NPU: {why}"),
            Self::Estimated => f.write_str("faster on the CPU, as estimated"),
            Self::Refused(ref why) => f.write_str(why),
        }
    }
}

enum Pool {
    /// Memory of the host, for a session that the CPU runs all of, and why.
    Host {
        _memory: Box<[Line]>,
        fallback: Fallback,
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
            hmx: true,
            cpu_weight: 1.25,
        }
    }
}

/// Planned execution data for one graph entry point of a [`Session`].
struct EntryPlan {
    graph: Graph,
    /// Byte offset of each node's value in the pool.
    offsets: Vec<usize>,
    plan: Vec<Step>,
    /// Steps before each in the plan that it must follow.
    waits: Vec<Vec<usize>>,
    /// Inputs, parameters and states of this graph by name.
    names: HashMap<String, NodeId>,
    /// Shared state `(offset, size)` ranges written on the NPU by this entry.
    npu_written_states: Vec<Range>,
    /// Bounding `(offset, size)` of CPU-written temporaries/outputs (`>= persistent`).
    cpu_temp_range: Option<Range>,
    /// Whether this entry executes any NPU segment.
    has_npu: bool,
}

/// A parameter or state shared across all entry points that declare its name.
struct Shared {
    is_state: bool,
    /// Byte offset in the pool, or `None` for parameters kept only by the NPU.
    offset: Option<usize>,
    /// Size in bytes.
    size: usize,
    /// `(entry, node)` pairs across all graphs declaring this name.
    nodes: Vec<(usize, NodeId)>,
}

/// A graph (or set of graphs sharing parameters and states) with storage for
/// all of its values, ready to run.
pub struct Session {
    entries: Vec<EntryPlan>,
    /// Shared parameters and states by name.
    shared: HashMap<String, Shared>,
    pool: Pool,
    base: Base,
    /// Whether other devices reach the pool, so runs leave outputs in memory.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    exported: bool,
    /// Shared states written by the NPU whose host cache may be stale for
    /// another entry's CPU steps.
    #[cfg_attr(
        not(any(target_os = "linux", target_vendor = "apple", target_os = "android")),
        allow(dead_code)
    )]
    dirty_states: HashSet<Range>,
    /// Whether entry `i` has left unflushed CPU-written temporaries in the
    /// shared temporary region (`>= persistent`).
    #[cfg_attr(
        not(any(target_os = "linux", target_vendor = "apple", target_os = "android")),
        allow(dead_code)
    )]
    dirty_temps: Vec<bool>,
}

/// Handle to one graph entry point of a multi-graph [`Session`].
pub struct Entry<'a> {
    session: &'a mut Session,
    index: usize,
}

/// Where the pool starts: memory that the session owns, or its backend,
/// which any one thread reaches.
struct Base(*mut u8);

unsafe impl Send for Base {}

/// Sessions move between threads, between calls.
const _: fn() = || {
    fn sends<T: Send>() {}
    sends::<Session>();
};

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
    let all = (0..plan.len()).map(|j| {
        (0..j)
            .filter(|&i| {
                meet(&writes[i], &reads[j])
                    || meet(&writes[i], &writes[j])
                    || meet(&reads[i], &writes[j])
            })
            .collect()
    });
    reduced(all)
}

/// Waits of steps in order without those that others imply: a step waits
/// for what the steps that it waits for wait for. Where values share the
/// pool, steps meet many before them, and the run checks the lists often.
fn reduced(waits: impl Iterator<Item = Vec<usize>>) -> Vec<Vec<usize>> {
    // Bits of the steps that each must follow, one row a step.
    let mut before: Vec<Vec<u64>> = Vec::new();
    let mut lists = Vec::new();
    for (j, mut list) in waits.enumerate() {
        let mut row = vec![0u64; j.div_ceil(64)];
        list.sort_unstable_by(|a, b| b.cmp(a));
        list.retain(|&i| {
            let implied = row[i / 64] >> (i % 64) & 1 == 1;
            if !implied {
                row[i / 64] |= 1 << (i % 64);
                row.iter_mut().zip(&before[i]).for_each(|(r, &b)| *r |= b);
            }
            !implied
        });
        list.reverse();
        before.push(row);
        lists.push(list);
    }
    lists
}

/// Offsets of the values of `graph` in a pool starting from `base_offset`,
/// using `preassigned` offsets for persistent nodes (`Input`, `Parameter`,
/// `State`, `Constant`), and returning the resulting high-water mark.
/// Dead temporary buffers are reused only by nodes that transitively depend on
/// every user of the previous occupant, so independent branches keep disjoint
/// storage and can still run in parallel.
fn layout_graph(
    graph: &Graph,
    preassigned: &[Option<usize>],
    base_offset: usize,
) -> (Vec<usize>, usize) {
    let nodes = graph.nodes();
    let count = nodes.len();
    let storage: Vec<NodeId> = (0..count as NodeId).map(|id| graph.storage(id)).collect();
    let mut pinned = vec![false; count];
    for (id, node) in nodes.iter().enumerate() {
        if preassigned[id].is_some() || (!node.op.computes() && node.op.alias().is_none()) {
            pinned[id] = true;
        }
    }
    for &out in graph.outputs() {
        pinned[storage[out as usize] as usize] = true;
    }

    // Computing users of each storage root, through aliases.
    let mut root_users = vec![Vec::new(); count];
    for (id, node) in nodes.iter().enumerate() {
        if node.op.computes() {
            for &input in &node.inputs {
                let root = storage[input as usize] as usize;
                let users = &mut root_users[root];
                if users.last().copied() != Some(id as NodeId) {
                    users.push(id as NodeId);
                }
            }
        }
    }

    // Transitive DAG ancestors as a flat bitset: bit `a` in row `b` means `b`
    // depends on `a`.
    let words = count.div_ceil(64).max(1);
    let mut anc = vec![0u64; count * words];
    for (id, node) in nodes.iter().enumerate() {
        let row = id * words;
        for &input in &node.inputs {
            let input = input as usize;
            anc[row + input / 64] |= 1u64 << (input % 64);
            let src = input * words;
            for w in 0..words {
                anc[row + w] |= anc[src + w];
            }
        }
    }
    let is_anc = |node: usize, target: NodeId| -> bool {
        let t = target as usize;
        (anc[node * words + t / 64] >> (t % 64)) & 1 != 0
    };

    struct Slot {
        offset: usize,
        size: usize,
        barriers: Vec<NodeId>,
    }
    let mut slots: Vec<Slot> = Vec::new();
    let mut offsets = Vec::with_capacity(count);
    let mut size = base_offset;
    for (id, node) in nodes.iter().enumerate() {
        let offset = match node.op.alias() {
            Some(input) => offsets[node.inputs[input] as usize],
            None => match preassigned[id] {
                Some(offset) => offset,
                None if pinned[id] => {
                    let offset = size;
                    size += node.ty.size().next_multiple_of(ALIGNMENT);
                    offset
                }
                None => {
                    let bytes = node.ty.size().next_multiple_of(ALIGNMENT);
                    let barriers = match root_users[id].is_empty() {
                        true => vec![id as NodeId],
                        false => root_users[id].clone(),
                    };
                    let best = slots
                        .iter()
                        .enumerate()
                        .filter(|(_, slot)| {
                            slot.size >= bytes
                                && slot.size <= bytes.saturating_mul(2)
                                && slot.barriers.iter().all(|&u| is_anc(id, u))
                        })
                        .min_by_key(|(_, slot)| (slot.size, slot.offset))
                        .map(|(index, _)| index);
                    match best {
                        Some(index) => {
                            slots[index].barriers = barriers;
                            slots[index].offset
                        }
                        None => {
                            let offset = size;
                            size += bytes;
                            slots.push(Slot {
                                offset,
                                size: bytes,
                                barriers,
                            });
                            offset
                        }
                    }
                }
            },
        };
        offsets.push(offset);
    }
    (offsets, size)
}

/// Validates cross-graph sharing invariants before layout/planning.
fn validate_shared(graphs: &[Graph]) -> Result<(), String> {
    if graphs.is_empty() {
        return Err("Session requires at least one graph".into());
    }
    for (entry, graph) in graphs.iter().enumerate() {
        graph.validate().map_err(|e| match graphs.len() {
            1 => format!("Invalid graph: {e}"),
            _ => format!("Invalid graph {entry}: {e}"),
        })?;
    }
    let mut shared: HashMap<&str, (bool, usize, NodeId)> = HashMap::new();
    for (entry, graph) in graphs.iter().enumerate() {
        for (id, node) in graph.nodes().iter().enumerate() {
            let (name, is_state) = match node.op {
                Op::Parameter { ref name } => (name.as_str(), false),
                Op::State { ref name } => (name.as_str(), true),
                _ => continue,
            };
            match shared.get(name) {
                Some(&(was_state, first_entry, first_id)) => {
                    if was_state != is_state {
                        return Err(format!(
                            "'{name}' is a parameter in one graph and a state in another"
                        ));
                    }
                    let expected = &graphs[first_entry].node(first_id).ty;
                    if *expected != node.ty {
                        return Err(format!(
                            "Type of shared '{name}' differs across graphs: {expected} vs {}",
                            node.ty
                        ));
                    }
                }
                None => {
                    shared.insert(name, (is_state, entry, id as NodeId));
                }
            }
        }
    }
    for graph in graphs {
        for node in graph.nodes() {
            if let Op::Input { ref name } = node.op
                && shared.contains_key(name.as_str())
            {
                return Err(format!(
                    "'{name}' is an input in one graph and a parameter or state in another"
                ));
            }
        }
    }
    Ok(())
}

/// Offsets of the values of `graphs` in a shared pool, its total size, and
/// shared parameter/state metadata. Parameters and states of the same name
/// share one offset across all graphs; per-graph temporaries and outputs
/// overlap past the persistent region.
fn layout_all(
    graphs: &[Graph],
    unstored: &[Vec<NodeId>],
) -> (Vec<Vec<usize>>, usize, usize, HashMap<String, Shared>) {
    let mut shared_order: Vec<String> = Vec::new();
    let mut shared: HashMap<String, Shared> = HashMap::new();
    for (entry, graph) in graphs.iter().enumerate() {
        for (id, node) in graph.nodes().iter().enumerate() {
            let (name, is_state) = match node.op {
                Op::Parameter { ref name } => (name, false),
                Op::State { ref name } => (name, true),
                _ => continue,
            };
            match shared.get_mut(name) {
                Some(existing) => {
                    existing.nodes.push((entry, id as NodeId));
                }
                None => {
                    shared_order.push(name.clone());
                    shared.insert(
                        name.clone(),
                        Shared {
                            is_state,
                            offset: None,
                            size: node.ty.size(),
                            nodes: vec![(entry, id as NodeId)],
                        },
                    );
                }
            }
        }
    }

    // Persistent region: stored shared parameters, states, constants, and inputs.
    let mut persistent = 0usize;
    for name in &shared_order {
        let entry = shared.get_mut(name).unwrap();
        let all_unstored =
            !entry.is_state && entry.nodes.iter().all(|&(g, id)| unstored[g].contains(&id));
        if !all_unstored {
            entry.offset = Some(persistent);
            persistent += entry.size.next_multiple_of(ALIGNMENT);
        }
    }
    let mut preassigned: Vec<Vec<Option<usize>>> =
        graphs.iter().map(|g| vec![None; g.nodes().len()]).collect();
    for (entry, graph) in graphs.iter().enumerate() {
        for (id, node) in graph.nodes().iter().enumerate() {
            match node.op {
                Op::Parameter { ref name } | Op::State { ref name } => {
                    preassigned[entry][id] = Some(shared[name].offset.unwrap_or(0));
                }
                Op::Input { .. } | Op::Constant { .. } => {
                    preassigned[entry][id] = Some(persistent);
                    persistent += node.ty.size().next_multiple_of(ALIGNMENT);
                }
                _ => {}
            }
        }
    }

    // Per-graph temporaries and outputs overlap past `persistent`.
    let mut all_offsets = Vec::with_capacity(graphs.len());
    let mut total = persistent;
    for (entry, graph) in graphs.iter().enumerate() {
        let (offsets, end) = layout_graph(graph, &preassigned[entry], persistent);
        all_offsets.push(offsets);
        total = total.max(end);
    }
    (all_offsets, total, persistent, shared)
}

/// Offsets of the values of a single `graph` in a pool, and its size, leaving
/// out `unstored` parameters.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn layout(graph: &Graph, unstored: &[NodeId]) -> (Vec<usize>, usize) {
    let (mut offsets, size, _, _) = layout_all(std::slice::from_ref(graph), &[unstored.to_vec()]);
    (offsets.pop().unwrap(), size)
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
        Self::try_with_desc(graph, desc).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Like [`Self::with_desc`], returning an error if `graph` is invalid.
    pub fn try_with_desc(graph: Graph, desc: &SessionDesc) -> Result<Self, String> {
        Self::try_with_graphs(vec![graph], desc)
    }

    /// Builds one session holding multiple entry-point `graphs` that share
    /// `Parameter` and `State` buffers by name (for example, prompt prefill
    /// and single-token decode sharing weights and KV caches).
    pub fn with_graphs(graphs: Vec<Graph>, desc: &SessionDesc) -> Self {
        Self::try_with_graphs(graphs, desc).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Like [`Self::with_graphs`], returning an error if `graphs` is empty,
    /// any graph is invalid, or shared parameter/state definitions conflict.
    pub fn try_with_graphs(graphs: Vec<Graph>, desc: &SessionDesc) -> Result<Self, String> {
        validate_shared(&graphs)?;
        let mut all_names = Vec::with_capacity(graphs.len());
        for graph in &graphs {
            let mut names = HashMap::new();
            for (id, node) in graph.nodes().iter().enumerate() {
                if let Op::Input { ref name }
                | Op::Parameter { ref name }
                | Op::State { ref name } = node.op
                {
                    names.insert(name.clone(), id as NodeId);
                }
            }
            all_names.push(names);
        }
        let (mut session, persistent) = Self::with_pool(graphs, all_names, desc);
        for entry in &mut session.entries {
            entry.waits = waits(&entry.graph, &entry.offsets, &entry.plan);
            entry.has_npu = entry.plan.iter().any(|s| matches!(s, Step::Npu(_)));
            let mut min_temp = usize::MAX;
            let mut max_temp = 0usize;
            for step in &entry.plan {
                if let Step::Cpu(id) = *step {
                    let offset = entry.offsets[id as usize];
                    let size = entry.graph.node(id).ty.size();
                    if offset >= persistent && size > 0 {
                        min_temp = min_temp.min(offset);
                        max_temp = max_temp.max(offset + size);
                    }
                }
            }
            if min_temp < max_temp {
                entry.cpu_temp_range = Some((min_temp, max_temp - min_temp));
            }
            let cpu_writes: HashSet<NodeId> = entry
                .plan
                .iter()
                .filter_map(|step| match *step {
                    Step::Cpu(id) if entry.graph.node(id).op == Op::Write => Some(id),
                    _ => None,
                })
                .collect();
            for (id, node) in entry.graph.nodes().iter().enumerate() {
                if node.op == Op::Write && !cpu_writes.contains(&(id as NodeId)) {
                    let state = node.inputs[0];
                    let range = (
                        entry.offsets[state as usize],
                        entry.graph.node(state).ty.size(),
                    );
                    if !entry.npu_written_states.contains(&range) {
                        entry.npu_written_states.push(range);
                    }
                }
            }
        }
        for e in 0..session.entries.len() {
            let count = session.entries[e].graph.nodes().len() as NodeId;
            for id in 0..count {
                if let Op::Constant { ref data } = session.entries[e].graph.node(id).op {
                    let data = data.clone();
                    session.write_node(e, id, &data);
                }
            }
        }
        Ok(session)
    }

    fn with_pool(
        graphs: Vec<Graph>,
        all_names: Vec<HashMap<String, NodeId>>,
        desc: &SessionDesc,
    ) -> (Self, usize) {
        let count = graphs.len();
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        let fallback = if desc.npu {
            let (unstored, prepared) = crate::device::Backend::prepare(&graphs, desc);
            let (all_offsets, size, persistent, shared) = layout_all(&graphs, &unstored);
            match crate::device::Backend::new(&graphs, prepared, &all_offsets, size, desc) {
                Ok((backend, plans)) => {
                    let base = backend.pool();
                    unsafe { base.write_bytes(0, size) };
                    backend.flush(0, size);
                    let entries = graphs
                        .into_iter()
                        .zip(all_offsets)
                        .zip(plans)
                        .zip(all_names)
                        .map(|(((graph, offsets), plan), names)| EntryPlan {
                            graph,
                            offsets,
                            plan,
                            waits: Vec::new(),
                            names,
                            npu_written_states: Vec::new(),
                            cpu_temp_range: None,
                            has_npu: false,
                        })
                        .collect();
                    return (
                        Self {
                            entries,
                            shared,
                            pool: Pool::Npu(Box::new(backend)),
                            base: Base(base),
                            exported: false,
                            dirty_states: HashSet::new(),
                            dirty_temps: vec![false; count],
                        },
                        persistent,
                    );
                }
                Err(fallback) => fallback,
            }
        } else {
            Fallback::NoNpu("none asked for".into())
        };
        #[cfg(not(any(target_os = "linux", target_vendor = "apple", target_os = "android")))]
        let fallback = Fallback::NoNpu(match desc.npu {
            true => "no NPU backend for this system".into(),
            false => "none asked for".into(),
        });
        // Systems without NPU backends take no `log`, nor need it here.
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        log::info!("The CPU runs it all: {fallback}");
        let empty: Vec<Vec<NodeId>> = vec![Vec::new(); count];
        let (all_offsets, size, persistent, shared) = layout_all(&graphs, &empty);
        let mut host = vec![Line::ZERO; size / ALIGNMENT].into_boxed_slice();
        let base = host.as_mut_ptr() as *mut u8;
        let entries = graphs
            .into_iter()
            .zip(all_offsets)
            .zip(all_names)
            .map(|((graph, offsets), names)| {
                let plan: Vec<_> = (0..graph.nodes().len() as NodeId)
                    .filter(|&id| graph.node(id).op.computes())
                    .map(Step::Cpu)
                    .collect();
                EntryPlan {
                    graph,
                    offsets,
                    plan,
                    waits: Vec::new(),
                    names,
                    npu_written_states: Vec::new(),
                    cpu_temp_range: None,
                    has_npu: false,
                }
            })
            .collect();
        (
            Self {
                entries,
                shared,
                pool: Pool::Host {
                    _memory: host,
                    fallback,
                },
                base: Base(base),
                exported: false,
                dirty_states: HashSet::new(),
                dirty_temps: vec![false; count],
            },
            persistent,
        )
    }

    /// Mutable handle to entry point `index` (for setting its inputs, running
    /// it, and reading its outputs).
    pub fn entry(&mut self, index: usize) -> Entry<'_> {
        assert!(index < self.entries.len(), "No entry {index}");
        Entry {
            session: self,
            index,
        }
    }

    /// Number of entry-point graphs in this session.
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn graph(&self) -> &Graph {
        &self.entries[0].graph
    }

    /// The graph of entry point `index`.
    pub fn graph_of(&self, index: usize) -> &Graph {
        &self.entries[index].graph
    }

    /// Whether operations run on an NPU.
    pub fn has_npu(&self) -> bool {
        !matches!(self.pool, Pool::Host { .. })
    }

    /// Why the CPU runs all of the session, if it does.
    pub fn fallback(&self) -> Option<&Fallback> {
        match self.pool {
            Pool::Host { ref fallback, .. } => Some(fallback),
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            Pool::Npu(_) => None,
        }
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

    /// How many operations of entry 0 run on the CPU.
    pub fn cpu_nodes(&self) -> usize {
        self.cpu_nodes_of(0)
    }

    /// How many operations of entry `index` run on the CPU.
    pub fn cpu_nodes_of(&self, index: usize) -> usize {
        self.entries[index]
            .plan
            .iter()
            .filter(|s| matches!(s, Step::Cpu(_)))
            .count()
    }

    /// Operations of entry 0 that run on the CPU, each with why.
    pub fn cpu_operations(&self) -> Vec<(NodeId, Fallback)> {
        self.cpu_operations_of(0)
    }

    /// Operations of entry `index` that run on the CPU, each with why.
    pub fn cpu_operations_of(&self, index: usize) -> Vec<(NodeId, Fallback)> {
        let entry = &self.entries[index];
        let ids = entry.plan.iter().filter_map(|step| match *step {
            Step::Cpu(id) => Some(id),
            Step::Npu(_) => None,
        });
        ids.map(|id| {
            let why = match self.pool {
                Pool::Host { ref fallback, .. } => fallback.clone(),
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                Pool::Npu(ref backend) => backend.refusal(index, &entry.graph, id),
            };
            (id, why)
        })
        .collect()
    }

    fn named_in(&self, entry: usize, name: &str) -> NodeId {
        *self.entries[entry]
            .names
            .get(name)
            .unwrap_or_else(|| panic!("No input, parameter or state named '{name}'"))
    }

    /// Sets a shared parameter or state across all entry points, or an input
    /// of entry 0, from its raw little-endian bytes.
    pub fn set_bytes(&mut self, name: &str, data: &[u8]) {
        self.set_bytes_in(0, name, data);
    }

    /// Like [`Self::set_bytes`], returning an error if nothing has the name,
    /// or what has it is of another size: as with values read from files.
    pub fn try_set_bytes(&mut self, name: &str, data: &[u8]) -> Result<(), String> {
        self.try_set_bytes_in(0, name, data)
    }

    fn try_set_bytes_in(&mut self, entry: usize, name: &str, data: &[u8]) -> Result<(), String> {
        let size = match self.shared.get(name) {
            Some(shared) => shared.size,
            None => {
                let id = (self.entries[entry].names.get(name))
                    .ok_or_else(|| format!("no input, parameter or state named '{name}'"))?;
                self.entries[entry].graph.node(*id).ty.size()
            }
        };
        if size != data.len() {
            return Err(format!("'{name}' takes {size} bytes, not {}", data.len()));
        }
        self.set_bytes_in(entry, name, data);
        Ok(())
    }

    fn set_bytes_in(&mut self, entry: usize, name: &str, data: &[u8]) {
        if let Some(shared) = self.shared.get(name) {
            assert_eq!(shared.size, data.len(), "Size of '{name}' differs");
            let offset = shared.offset;
            let is_state = shared.is_state;
            let nodes = shared.nodes.clone();
            if let Some(offset) = offset {
                if is_state {
                    self.dirty_states.remove(&(offset, data.len()));
                }
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(self.base.0.add(offset), data.len()) };
                bytes.copy_from_slice(data);
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                if let Pool::Npu(ref backend) = self.pool {
                    backend.flush(offset, data.len());
                }
            }
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Pool::Npu(ref mut backend) = self.pool {
                for (e, id) in nodes {
                    backend.set_parameter(e, &self.entries[e].graph, id, data);
                }
            }
            let _ = nodes;
            return;
        }
        let id = self.named_in(entry, name);
        let size = self.entries[entry].graph.node(id).ty.size();
        assert_eq!(size, data.len(), "Size of '{name}' differs");
        self.write_node(entry, id, data);
    }

    /// Writes the value of a non-shared node (input or constant) of `entry`.
    fn write_node(&mut self, entry: usize, id: NodeId, data: &[u8]) {
        let offset = self.entries[entry].offsets[id as usize];
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.base.0.add(offset), data.len()) };
        bytes.copy_from_slice(data);
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if let Pool::Npu(ref backend) = self.pool
            && !matches!(self.entries[entry].graph.node(id).op, Op::Input { .. })
        {
            backend.flush(offset, data.len());
        }
    }

    /// Sets part of a state or an input of entry 0, from byte `offset` of its
    /// value: such as rows of a cache.
    pub fn set_bytes_at(&mut self, name: &str, offset: usize, data: &[u8]) {
        self.set_bytes_at_in(0, name, offset, data);
    }

    fn set_bytes_at_in(&mut self, entry: usize, name: &str, offset: usize, data: &[u8]) {
        if let Some(shared) = self.shared.get(name) {
            assert!(
                shared.is_state,
                "'{name}' is set in parts, so it must be a state or an input"
            );
            let base = shared.offset.unwrap();
            let full_size = shared.size;
            assert!(offset + data.len() <= full_size, "Past the end of '{name}'");
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if self.dirty_states.remove(&(base, full_size))
                && let Pool::Npu(ref backend) = self.pool
            {
                backend.invalidate(base, full_size);
            }
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(self.base.0.add(base + offset), data.len())
            };
            bytes.copy_from_slice(data);
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Pool::Npu(ref backend) = self.pool {
                backend.flush(base + offset, data.len());
            }
            return;
        }
        let id = self.named_in(entry, name);
        let node = self.entries[entry].graph.node(id);
        assert!(
            matches!(node.op, Op::Input { .. }),
            "'{name}' is set in parts, so it must be a state or an input"
        );
        let size = node.ty.size();
        assert!(offset + data.len() <= size, "Past the end of '{name}'");
        let base = self.entries[entry].offsets[id as usize];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.base.0.add(base + offset), data.len()) };
        bytes.copy_from_slice(data);
    }

    pub fn set<T: Element>(&mut self, name: &str, data: &[T]) {
        self.set_in(0, name, data);
    }

    fn set_in<T: Element>(&mut self, entry: usize, name: &str, data: &[T]) {
        let dtype = match self.shared.get(name) {
            Some(shared) => {
                let (e, id) = shared.nodes[0];
                self.entries[e].graph.node(id).ty.dtype
            }
            None => {
                let id = self.named_in(entry, name);
                self.entries[entry].graph.node(id).ty.dtype
            }
        };
        assert_eq!(dtype, T::DTYPE, "Type of '{name}' differs");
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, size_of_val(data)) };
        self.set_bytes_in(entry, name, bytes);
    }

    /// Zeroes all states.
    pub fn reset(&mut self) {
        self.dirty_states.clear();
        for shared in self.shared.values().filter(|s| s.is_state) {
            let offset = shared.offset.unwrap();
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(self.base.0.add(offset), shared.size) };
            bytes.fill(0);
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Pool::Npu(ref backend) = self.pool {
                backend.flush(offset, shared.size);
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

    /// Byte offset of a shared parameter/state or an input of entry 0 in the
    /// session's memory.
    pub fn offset(&self, name: &str) -> usize {
        self.offset_in(0, name)
    }

    fn offset_in(&self, entry: usize, name: &str) -> usize {
        if let Some(shared) = self.shared.get(name) {
            return shared
                .offset
                .unwrap_or_else(|| panic!("'{name}' has no storage"));
        }
        let id = self.named_in(entry, name);
        self.entries[entry].offsets[id as usize]
    }

    /// Byte offset of output `index` of entry 0 in the session's memory.
    pub fn output_offset(&self, index: usize) -> usize {
        self.output_offset_of(0, index)
    }

    /// Byte offset of output `index` of entry `entry` in the session's memory.
    pub fn output_offset_of(&self, entry: usize, index: usize) -> usize {
        let entry = &self.entries[entry];
        entry.offsets[entry.graph.outputs()[index] as usize]
    }

    pub fn output<T: Element>(&self, index: usize) -> &[T] {
        self.output_of(0, index)
    }

    /// Output `index` of entry `entry`.
    pub fn output_of<T: Element>(&self, entry: usize, index: usize) -> &[T] {
        let entry = &self.entries[entry];
        let id = entry.graph.outputs()[index];
        let ty = &entry.graph.node(id).ty;
        assert_eq!(ty.dtype, T::DTYPE, "Type of output {index} differs");
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if let Pool::Npu(ref backend) = self.pool {
            backend.invalidate(entry.offsets[id as usize], ty.size());
        }
        let data = unsafe { self.base.0.add(entry.offsets[id as usize]) } as *const T;
        unsafe { std::slice::from_raw_parts(data, ty.num_elements()) }
    }

    /// Runs entry 0: the CPU takes each of its steps once what it takes is
    /// done, the first in the plan first, while the NPU runs the first
    /// segment that can. Panics if the NPU fails: see [`Self::try_run`].
    pub fn run(&mut self) {
        self.run_entry(0);
    }

    /// Runs entry point `entry`.
    pub fn run_entry(&mut self, entry: usize) {
        self.try_run_entry(entry).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Like [`Self::run`], returning an error if the NPU fails a part of
    /// it: it does not take the work, does not end it in time, or ends it
    /// with an error. Outputs and states are then of no use, until states
    /// are set again and a run succeeds.
    pub fn try_run(&mut self) -> Result<(), String> {
        self.try_run_entry(0)
    }

    /// Like [`Self::try_run`], of entry point `entry`.
    pub fn try_run_entry(&mut self, entry: usize) -> Result<(), String> {
        // Flush any dirty CPU temporaries left by other entries in the
        // overlapping temporary region before this entry runs on the NPU, so
        // late cache evictions cannot clobber NPU-only buffers in DDR.
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if self.entries[entry].has_npu
            && let Pool::Npu(ref backend) = self.pool
        {
            for other in 0..self.entries.len() {
                if other != entry && self.dirty_temps[other] {
                    if let Some((offset, size)) = self.entries[other].cpu_temp_range {
                        backend.flush(offset, size);
                    }
                    self.dirty_temps[other] = false;
                }
            }
        }
        let plan_len = self.entries[entry].plan.len();
        let (mut done, mut first) = (vec![false; plan_len], 0);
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
                running = None;
                backend.finish_segment()?;
                done[i] = true;
            }
            let ready =
                |i: usize| !done[i] && self.entries[entry].waits[i].iter().all(|&w| done[w]);
            let next = |npu: bool| {
                (first..plan_len).find(|&i| {
                    matches!(self.entries[entry].plan[i], Step::Npu(_)) == npu && ready(i)
                })
            };
            let (start, cpu) = (running.map_or_else(|| next(true), |_| None), next(false));
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Some(i) = start
                && let Pool::Npu(ref mut backend) = self.pool
            {
                let Step::Npu(segment) = self.entries[entry].plan[i] else {
                    unreachable!()
                };
                let e = &self.entries[entry];
                backend.start_segment(entry, segment, &e.graph, &e.offsets)?;
                running = Some(i);
            }
            let _ = start;
            if let Some(i) = cpu {
                let Step::Cpu(id) = self.entries[entry].plan[i] else {
                    unreachable!()
                };
                let e = &self.entries[entry];
                let node = e.graph.node(id);
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                if let Pool::Npu(ref backend) = self.pool {
                    for &input in &node.inputs {
                        let st = e.graph.storage(input);
                        if matches!(e.graph.node(st).op, Op::State { .. }) {
                            let range = (e.offsets[st as usize], e.graph.node(st).ty.size());
                            if self.dirty_states.remove(&range) {
                                backend.invalidate(range.0, range.1);
                            }
                        }
                    }
                }
                let tensor = |id: NodeId| cpu::Tensor {
                    data: unsafe { self.base.0.add(e.offsets[id as usize]) },
                    ty: &e.graph.node(id).ty,
                };
                inputs.clear();
                inputs.extend(node.inputs.iter().map(|&input| tensor(input)));
                // Distinct nodes have distinct storage unless they alias.
                unsafe { cpu::execute(node, &inputs, tensor(id)) };
                #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
                if node.op == Op::Write
                    && let Pool::Npu(ref backend) = self.pool
                {
                    let [state, value, pos_id] = node.inputs[..] else {
                        unreachable!()
                    };
                    let pos = unsafe {
                        *(self.base.0.add(e.offsets[pos_id as usize]) as *const u32) as usize
                    };
                    let value_ty = &e.graph.node(value).ty;
                    let row_bytes = value_ty.size() / value_ty.shape[0];
                    let offset = e.offsets[state as usize] + pos * row_bytes;
                    backend.flush(offset, value_ty.size());
                }
                done[i] = true;
                continue;
            }
            let Some(i) = running.take() else {
                break;
            };
            #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
            if let Pool::Npu(ref mut backend) = self.pool {
                backend.finish_segment()?;
            }
            done[i] = true;
        }
        assert!(done.iter().all(|&d| d), "Steps wait for each other");
        #[cfg(any(target_os = "linux", target_vendor = "apple", target_os = "android"))]
        if matches!(self.pool, Pool::Npu(_)) {
            self.dirty_states
                .extend(self.entries[entry].npu_written_states.iter().copied());
            if self.entries[entry].cpu_temp_range.is_some() {
                self.dirty_temps[entry] = true;
            }
        }
        #[cfg(target_os = "linux")]
        if let Pool::Npu(ref backend) = self.pool
            && self.exported
        {
            let e = &self.entries[entry];
            for &id in e.graph.outputs() {
                backend.invalidate(e.offsets[id as usize], e.graph.node(id).ty.size());
            }
        }
        Ok(())
    }
}

impl Entry<'_> {
    pub fn graph(&self) -> &Graph {
        self.session.graph_of(self.index)
    }

    pub fn has_npu(&self) -> bool {
        self.session.has_npu()
    }

    pub fn cpu_nodes(&self) -> usize {
        self.session.cpu_nodes_of(self.index)
    }

    pub fn cpu_operations(&self) -> Vec<(NodeId, Fallback)> {
        self.session.cpu_operations_of(self.index)
    }

    pub fn set<T: Element>(&mut self, name: &str, data: &[T]) {
        self.session.set_in(self.index, name, data);
    }

    pub fn set_bytes(&mut self, name: &str, data: &[u8]) {
        self.session.set_bytes_in(self.index, name, data);
    }

    /// See [`Session::try_set_bytes`].
    pub fn try_set_bytes(&mut self, name: &str, data: &[u8]) -> Result<(), String> {
        self.session.try_set_bytes_in(self.index, name, data)
    }

    pub fn set_bytes_at(&mut self, name: &str, offset: usize, data: &[u8]) {
        self.session.set_bytes_at_in(self.index, name, offset, data);
    }

    pub fn offset(&self, name: &str) -> usize {
        self.session.offset_in(self.index, name)
    }

    pub fn output_offset(&self, index: usize) -> usize {
        self.session.output_offset_of(self.index, index)
    }

    pub fn output<T: Element>(&self, index: usize) -> &[T] {
        self.session.output_of(self.index, index)
    }

    pub fn run(&mut self) {
        self.session.run_entry(self.index);
    }

    /// See [`Session::try_run`].
    pub fn try_run(&mut self) -> Result<(), String> {
        self.session.try_run_entry(self.index)
    }
}

#[cfg(test)]
mod tests {
    use super::{Fallback, Session, SessionDesc, layout, layout_all, reduced};
    use crate::ir::{DType, Graph, TensorType};

    #[test]
    fn cpu_sessions_say_why() {
        let mut g = Graph::new();
        let x = g.input("x", TensorType::f32(&[2, 8]));
        let y = g.add(x, x);
        g.set_outputs(&[y]);
        let session = Session::new_cpu(g);
        let none = Fallback::NoNpu("none asked for".into());
        assert_eq!(session.fallback(), Some(&none));
        assert_eq!(session.cpu_operations(), [(y, none.clone())]);
        assert_eq!(none.to_string(), "no NPU: none asked for");
    }

    #[test]
    fn waits_reduced() {
        // 2 waits for 0 and 1, 1 for 0, 3 for all: 3 needs only 2.
        let all = [vec![], vec![0], vec![0, 1], vec![0, 1, 2]];
        let lists = reduced(all.into_iter());
        assert_eq!(lists, [vec![], vec![0], vec![1], vec![2]]);
        // Apart: 2 waits for 0 alone, 3 for 1 and 2.
        let all = [vec![], vec![], vec![0], vec![0, 1, 2]];
        let lists = reduced(all.into_iter());
        assert_eq!(lists, [vec![], vec![], vec![0], vec![1, 2]]);
    }

    #[test]
    fn reuses_dead_temporaries() {
        // Serial chain reuses temporary buffers instead of growing linearly.
        let mut g = Graph::new();
        let mut x = g.input("x", TensorType::f32(&[64, 64]));
        for _ in 0..10 {
            x = g.silu(x);
        }
        g.set_outputs(&[x]);
        let (offsets, size) = layout(&g, &[]);
        let one = TensorType::f32(&[64, 64]).size();
        assert!(size <= 4 * one, "pool did not reuse temporaries: {size}");
        assert_ne!(offsets[0], offsets[x as usize]);

        // Independent branches keep disjoint offsets so they stay parallel.
        let mut g = Graph::new();
        let a = g.input("a", TensorType::f32(&[64, 64]));
        let b = g.input("b", TensorType::f32(&[64, 64]));
        let a1 = g.silu(a);
        let a2 = g.silu(a1);
        let b1 = g.silu(b);
        let b2 = g.silu(b1);
        let y = g.add(a2, b2);
        g.set_outputs(&[y]);
        let (offsets, _) = layout(&g, &[]);
        for &na in &[a1, a2] {
            for &nb in &[b1, b2] {
                assert_ne!(offsets[na as usize], offsets[nb as usize]);
            }
        }
    }

    #[test]
    fn multi_entry_shares_weights_states_and_temporaries() {
        let build = |tokens: usize| {
            let mut g = Graph::new();
            let x = g.input("x", TensorType::f32(&[tokens, 4]));
            let pos = g.input("pos", TensorType::new(&[1], DType::U32));
            let w = g.parameter("w", TensorType::f32(&[4, 4]));
            let k_cache = g.state("k_cache", TensorType::f32(&[8, 1, 4]));
            let v_cache = g.state("v_cache", TensorType::f32(&[8, 1, 4]));
            let q = g.matmul_bt(x, w);
            let q = g.reshape(q, &[tokens, 1, 4]);
            let k_cache = g.write(k_cache, q, pos);
            let v_cache = g.write(v_cache, q, pos);
            let a = g.attention(q, k_cache, v_cache, pos);
            g.set_outputs(&[a]);
            g
        };
        let g0 = build(3);
        let g1 = build(1);

        // Temporaries past `persistent` overlap between entries.
        let (all_offsets, total, persistent, _) =
            layout_all(&[g0.clone(), g1.clone()], &[vec![], vec![]]);
        let (_, size0) = layout(&g0, &[]);
        let (_, size1) = layout(&g1, &[]);
        assert!(total < size0 + size1);
        assert_eq!(all_offsets[0][2], all_offsets[1][2], "shared parameter");
        assert_eq!(all_offsets[0][3], all_offsets[1][3], "shared state");
        assert!(all_offsets[0][5] >= persistent && all_offsets[1][5] >= persistent);

        let desc = SessionDesc {
            npu: false,
            ..SessionDesc::default()
        };
        let mut multi = Session::with_graphs(vec![g0.clone(), g1.clone()], &desc);
        let mut ref_single = Session::new_cpu(g1);
        let named = multi.try_set_bytes("y", &[]);
        assert_eq!(named.unwrap_err(), "no input, parameter or state named 'y'");
        let sized = multi.try_set_bytes("w", &[0; 4]);
        assert_eq!(sized.unwrap_err(), "'w' takes 64 bytes, not 4");
        // Identity weight matrix.
        let w = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        multi.set("w", &w);
        ref_single.set("w", &w);

        let prompt = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        {
            let mut e0 = multi.entry(0);
            e0.set("x", &prompt);
            e0.set("pos", &[0u32]);
            e0.run();
        }
        // Mirror prompt rows one token at a time into the single-entry reference.
        for t in 0..3 {
            ref_single.set("x", &prompt[t * 4..(t + 1) * 4]);
            ref_single.set("pos", &[t as u32]);
            ref_single.run();
        }
        let next = [0.25f32, 0.5, 0.75, 1.0];
        {
            let mut e1 = multi.entry(1);
            e1.set("x", &next);
            e1.set("pos", &[3u32]);
            e1.run();
        }
        ref_single.set("x", &next);
        ref_single.set("pos", &[3u32]);
        ref_single.run();

        let got = multi.output_of::<f32>(1, 0);
        let want = ref_single.output::<f32>(0);
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // Reset zeroes shared states for both entries.
        multi.reset();
        ref_single.reset();
        {
            let mut e1 = multi.entry(1);
            e1.set("x", &next);
            e1.set("pos", &[0u32]);
            e1.run();
        }
        ref_single.set("x", &next);
        ref_single.set("pos", &[0u32]);
        ref_single.run();
        assert_eq!(multi.output_of::<f32>(1, 0), ref_single.output::<f32>(0));

        // Fallible constructors reject empty lists and conflicting shared definitions.
        assert!(Session::try_with_graphs(vec![], &desc).is_err());
        let mut a = Graph::new();
        let wa = a.parameter("w", TensorType::f32(&[4, 4]));
        a.set_outputs(&[wa]);
        let mut b = Graph::new();
        let wb = b.parameter("w", TensorType::f32(&[8, 4]));
        b.set_outputs(&[wb]);
        assert!(Session::try_with_graphs(vec![a, b], &desc).is_err());
    }
}
