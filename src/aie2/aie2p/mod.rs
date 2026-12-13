//! AIE2P cores, of Strix and later NPUs: the array, its DMAs, locks and
//! streams work as on AIE2, but the core encodes instructions apart, with
//! narrower immediates, and its multiplier writes only 2048-bit
//! accumulators. [`isa`] encodes them for the same
//! [`Assembler`](super::Assembler).

pub(super) mod format;
pub mod isa;
