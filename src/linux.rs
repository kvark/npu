//! The NPU of a Linux machine: an Intel one through `intel_vpu`, or else an
//! AMD one through `amdxdna`.

use crate::{
    Device, NotSupportedError, SessionDesc,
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
    Ivpu(Option<ivpu::Prepared>),
    Xdna(xdna::Prepared),
}

pub(crate) fn device() -> Result<Device, NotSupportedError> {
    match ivpu::device() {
        Err(NotSupportedError::NoSupportedDeviceFound) => xdna::device(),
        found => found,
    }
}

impl Backend {
    pub(crate) fn prepare(graph: &Graph, desc: &SessionDesc) -> (Vec<NodeId>, Prepared) {
        match ivpu::device() {
            Ok(_) => {
                let (unstored, prepared) = ivpu::Backend::prepare(graph, desc);
                (unstored, Prepared::Ivpu(prepared))
            }
            Err(_) => {
                let (unstored, prepared) = xdna::Backend::prepare(graph, desc);
                (unstored, Prepared::Xdna(prepared))
            }
        }
    }

    pub(crate) fn new(
        graph: &Graph,
        prepared: Prepared,
        offsets: &[usize],
        pool_size: usize,
        desc: &SessionDesc,
    ) -> Option<(Self, Vec<Step>)> {
        match prepared {
            Prepared::Ivpu(prepared) => {
                ivpu::Backend::new(graph, prepared, offsets, pool_size, desc)
                    .map(|(backend, plan)| (Self::Ivpu(Box::new(backend)), plan))
            }
            Prepared::Xdna(prepared) => {
                xdna::Backend::new(graph, prepared, offsets, pool_size, desc)
                    .map(|(backend, plan)| (Self::Xdna(Box::new(backend)), plan))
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

    pub(crate) fn refusal(&self, graph: &Graph, id: NodeId) -> String {
        match *self {
            Self::Ivpu(ref b) => b.refusal(graph, id),
            Self::Xdna(ref b) => b.refusal(graph, id),
        }
    }

    pub(crate) fn set_parameter(&self, graph: &Graph, id: NodeId, data: &[u8]) {
        match *self {
            Self::Ivpu(ref b) => b.set_parameter(graph, id, data),
            Self::Xdna(ref b) => b.set_parameter(graph, id, data),
        }
    }

    pub(crate) fn start_segment(&mut self, index: usize, graph: &Graph, offsets: &[usize]) {
        match *self {
            Self::Ivpu(ref mut b) => b.start_segment(index, graph, offsets),
            Self::Xdna(ref mut b) => b.start_segment(index, graph, offsets),
        }
    }

    pub(crate) fn segment_done(&self) -> bool {
        match *self {
            Self::Ivpu(ref b) => b.segment_done(),
            Self::Xdna(ref b) => b.segment_done(),
        }
    }

    pub(crate) fn finish_segment(&mut self) {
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
