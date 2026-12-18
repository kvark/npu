//! The NPU of a Linux machine: an Intel one through `intel_vpu`, or else an
//! AMD one through `amdxdna`.

use crate::{
    Device, Fallback, NotSupportedError, SessionDesc,
    ir::{Graph, NodeId},
    ivpu,
    session::Step,
    xdna,
};

pub(crate) enum Backend {
    Ivpu(Box<ivpu::Backend>),
    Xdna(Box<xdna::Backend>),
}

/// What [`Backend::prepare`] finds that [`Backend::new`] takes, of the NPU
/// it finds.
pub(crate) enum Prepared {
    Ivpu(Result<ivpu::Prepared, Fallback>),
    Xdna(xdna::Prepared),
}

pub(crate) fn device() -> Result<Device, NotSupportedError> {
    match ivpu::device() {
        Err(NotSupportedError::NoSupportedDeviceFound) => xdna::device(),
        found => found,
    }
}

impl Backend {
    pub(crate) fn prepare(graphs: &[Graph], desc: &SessionDesc) -> (Vec<Vec<NodeId>>, Prepared) {
        match ivpu::device() {
            Err(NotSupportedError::NoSupportedDeviceFound) => {
                let (unstored, prepared) = xdna::Backend::prepare(graphs, desc);
                (unstored, Prepared::Xdna(prepared))
            }
            // An Intel NPU, or one that says why it is not for us.
            Ok(_) | Err(_) => {
                let (unstored, prepared) = ivpu::Backend::prepare(graphs, desc);
                (unstored, Prepared::Ivpu(prepared))
            }
        }
    }

    pub(crate) fn new(
        graphs: &[Graph],
        prepared: Prepared,
        offsets: &[Vec<usize>],
        pool_size: usize,
        desc: &SessionDesc,
    ) -> Result<(Self, Vec<Vec<Step>>), Fallback> {
        match prepared {
            Prepared::Ivpu(prepared) => {
                ivpu::Backend::new(graphs, prepared, offsets, pool_size, desc)
                    .map(|(backend, plans)| (Self::Ivpu(Box::new(backend)), plans))
            }
            Prepared::Xdna(prepared) => {
                xdna::Backend::new(graphs, prepared, offsets, pool_size, desc)
                    .map(|(backend, plans)| (Self::Xdna(Box::new(backend)), plans))
            }
        }
    }

    pub(crate) fn pool(&self) -> *mut u8 {
        match *self {
            Self::Ivpu(ref b) => b.pool(),
            Self::Xdna(ref b) => b.pool(),
        }
    }

    pub(crate) fn export(&self) -> std::os::fd::OwnedFd {
        match *self {
            Self::Ivpu(ref b) => b.export(),
            Self::Xdna(ref b) => b.export(),
        }
    }

    pub(crate) fn flush(&self, offset: usize, size: usize) {
        match *self {
            Self::Ivpu(ref b) => b.flush(offset, size),
            Self::Xdna(ref b) => b.flush(offset, size),
        }
    }

    pub(crate) fn invalidate(&self, offset: usize, size: usize) {
        match *self {
            Self::Ivpu(ref b) => b.invalidate(offset, size),
            Self::Xdna(ref b) => b.invalidate(offset, size),
        }
    }

    pub(crate) fn refusal(&self, entry: usize, graph: &Graph, id: NodeId) -> Fallback {
        match *self {
            Self::Ivpu(ref b) => b.refusal(entry, graph, id),
            Self::Xdna(ref b) => b.refusal(entry, graph, id),
        }
    }

    pub(crate) fn set_parameter(&self, entry: usize, graph: &Graph, id: NodeId, data: &[u8]) {
        match *self {
            Self::Ivpu(ref b) => b.set_parameter(entry, graph, id, data),
            Self::Xdna(ref b) => b.set_parameter(entry, graph, id, data),
        }
    }

    pub(crate) fn start_segment(
        &mut self,
        entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        match *self {
            Self::Ivpu(ref mut b) => b.start_segment(entry, index, graph, offsets),
            Self::Xdna(ref mut b) => b.start_segment(entry, index, graph, offsets),
        }
    }

    pub(crate) fn segment_done(&self) -> bool {
        match *self {
            Self::Ivpu(ref b) => b.segment_done(),
            Self::Xdna(ref b) => b.segment_done(),
        }
    }

    pub(crate) fn finish_segment(&mut self) -> Result<(), String> {
        match *self {
            Self::Ivpu(ref mut b) => b.finish_segment(),
            Self::Xdna(ref mut b) => b.finish_segment(),
        }
    }

    pub(crate) fn timing(&self) -> Vec<(String, Vec<u64>)> {
        match *self {
            Self::Ivpu(ref b) => b.timing(),
            Self::Xdna(ref b) => b.timing(),
        }
    }
}
