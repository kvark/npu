//! Running a graph.

use std::collections::HashMap;

use crate::{
    cpu,
    ir::{Element, Graph, NodeId, Op},
};

/// A graph with storage for all of its values, ready to run.
pub struct Session {
    graph: Graph,
    /// Allocation holding each node's value.
    storage: Vec<usize>,
    allocations: Vec<Box<[u32]>>,
    /// Inputs, parameters and states by name.
    names: HashMap<String, NodeId>,
}

impl Session {
    pub fn new(graph: Graph) -> Self {
        let mut storage = Vec::with_capacity(graph.nodes().len());
        let mut allocations = Vec::new();
        let mut names = HashMap::new();
        for (id, node) in graph.nodes().iter().enumerate() {
            let index = match node.op.alias() {
                Some(input) => storage[node.inputs[input] as usize],
                None => {
                    let words = node.ty.size().div_ceil(size_of::<u32>());
                    allocations.push(vec![0; words].into_boxed_slice());
                    allocations.len() - 1
                }
            };
            storage.push(index);
            if let Op::Input { ref name } | Op::Parameter { ref name } | Op::State { ref name } =
                node.op
            {
                let previous = names.insert(name.clone(), id as NodeId);
                assert!(previous.is_none(), "Duplicate name '{name}'");
            }
        }
        Self {
            graph,
            storage,
            allocations,
            names,
        }
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    fn bytes_mut(&mut self, name: &str) -> &mut [u8] {
        let id = *self
            .names
            .get(name)
            .unwrap_or_else(|| panic!("No input, parameter or state named '{name}'"));
        let size = self.graph.node(id).ty.size();
        let allocation = &mut self.allocations[self.storage[id as usize]];
        let ptr = allocation.as_mut_ptr() as *mut u8;
        unsafe { std::slice::from_raw_parts_mut(ptr, size) }
    }

    /// Sets an input, parameter or state from its raw little-endian bytes.
    pub fn set_bytes(&mut self, name: &str, data: &[u8]) {
        let bytes = self.bytes_mut(name);
        assert_eq!(bytes.len(), data.len(), "Size of '{name}' differs");
        bytes.copy_from_slice(data);
    }

    pub fn set<T: Element>(&mut self, name: &str, data: &[T]) {
        let id = self.names[name];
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
        for id in 0..self.graph.nodes().len() {
            if let Op::State { .. } = self.graph.nodes()[id].op {
                self.allocations[self.storage[id]].fill(0);
            }
        }
    }

    pub fn output<T: Element>(&self, index: usize) -> &[T] {
        let id = self.graph.outputs()[index];
        let ty = &self.graph.node(id).ty;
        assert_eq!(ty.dtype, T::DTYPE, "Type of output {index} differs");
        let allocation = &self.allocations[self.storage[id as usize]];
        let ptr = allocation.as_ptr() as *const T;
        unsafe { std::slice::from_raw_parts(ptr, ty.num_elements()) }
    }

    pub fn run(&mut self) {
        let pointers: Vec<*mut u8> = (self.allocations.iter_mut())
            .map(|a| a.as_mut_ptr() as *mut u8)
            .collect();
        let tensor = |id: NodeId| cpu::Tensor {
            data: pointers[self.storage[id as usize]],
            ty: &self.graph.node(id).ty,
        };
        let mut inputs = Vec::new();
        for (id, node) in self.graph.nodes().iter().enumerate() {
            inputs.clear();
            inputs.extend(node.inputs.iter().map(|&input| tensor(input)));
            // Distinct nodes have distinct allocations unless they alias.
            unsafe { cpu::execute(node, &inputs, tensor(id as NodeId)) };
        }
    }
}
