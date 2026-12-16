//! The program the DSP runs: a dispatcher of commands, and the kernels of
//! the operations.
//!
//! A run is a list of commands, each an operation with the offsets and
//! sizes it works on. Workers, one per HVX context, each call the module
//! with the same list and their index: every worker does its part of a
//! command, then waits for the others at a barrier before the next one.
//!
//! Values are in one pool of memory, passed to every run: commands hold
//! offsets in it. See [`kernels`](super::kernels) for what kernels take.

use super::{
    asm::{Asm, D, LR, Label, P, R, SP, V},
    elf,
    hmx::{self, Activation},
    kernels::Kernel,
};

/// The function the host opens the module through.
pub(super) const SYMBOL: &str = "npu_skel_handle_invoke";

/// Words of a command: its operation, then its parameters.
pub(super) const COMMAND_WORDS: usize = 16;
/// Words of the arguments of a run before its commands: the worker, the
/// number of workers, the number of commands, the offset of the worker's
/// scratch memory in the pool, aligned to vectors.
pub(super) const HEADER_WORDS: usize = 4;

/// The method of the module that runs commands, after open (0) and close
/// (1). It takes a buffer, the header then the commands, and for worker 0,
/// the pool. The others find the pool where worker 0 leaves it.
///
/// Only one call passes the pool: FastRPC maps a buffer again for each call
/// at once, and four calls of a pool of 700 MiB would fill the DSP's
/// address space. That call keeps the DSP's caches coherent with the
/// host's for all, which share them.
pub(super) const RUN: u32 = 2;

/// The method that readies the HMX unit, once: it takes the size of VTCM
/// to ask for, and gives [`SETUP_WORDS`] words of results (see [`setup`]).
pub(super) const SETUP: u32 = 3;
pub(super) const SETUP_WORDS: usize = 8;

/// The method that multiplies a tile of activations by one of weights on
/// HMX, for tests: it takes three tiles at [`TILES`], the activations, the
/// weights and a negated identity, and gives two words, what locking and
/// unlocking HMX returned, then at [`TILES`] the product as `f16`, and
/// what the accumulators hold past it, as `f16` too.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const TILE_PRODUCT: u32 = 4;
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const TILES: usize = 128;

/// The method that sets whether runs are off, a word of input: workers then
/// leave at their next barrier, as one whose call failed never comes to it.
/// It also counts none at the barrier, for the next run.
pub(super) const ABORT: u32 = 5;

/// Functions of the DSP's system that the module calls, from the Hexagon
/// SDK's `HAP_compute_res.h` and `HAP_power.h`.
const IMPORTS: [&str; 8] = [
    "compute_resource_attr_init",
    "compute_resource_attr_set_vtcm_param",
    "compute_resource_attr_set_hmx_param",
    "compute_resource_acquire",
    "compute_resource_attr_get_vtcm_ptr",
    "compute_resource_hmx_lock",
    "compute_resource_hmx_unlock",
    "HAP_power_set",
];
const ATTR_INIT: usize = 0;
const SET_VTCM: usize = 1;
const SET_HMX: usize = 2;
const ACQUIRE: usize = 3;
const VTCM_PTR: usize = 4;
pub(super) const HMX_LOCK: usize = 5;
pub(super) const HMX_UNLOCK: usize = 6;
const POWER_SET: usize = 7;
/// The imports that HMX takes, as bits of the first result of [`SETUP`].
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(super) const HMX_IMPORTS: u32 = ((1 << IMPORTS.len()) - 1) & !(1 << POWER_SET);

/// `HAP_power_set_HMX`, a type of power request.
const POWER_HMX: i32 = 13;

/// Bytes of the module's data, at these offsets: the barrier's count and
/// generation; the context of the HMX unit and VTCM, the address of VTCM
/// and its size, once set up; the context of power requests, which is any
/// address that is the module's.
const DATA_SIZE: usize = 128;
pub(super) const DATA_CONTEXT: usize = 8;
pub(super) const DATA_VTCM: usize = 12;
const DATA_VTCM_SIZE: usize = 16;
/// The pool of the run, as worker 0 has it.
const DATA_POOL: usize = 20;
/// Whether the run is off, see [`ABORT`].
const DATA_ABORTED: usize = 24;
const POWER_CONTEXT: usize = 64;

fn r(n: u8) -> R {
    R(n)
}

const P0: P = P(0);

/// The shared object of the program.
pub(super) fn module() -> Vec<u8> {
    let (a, entry) = assemble();
    elf::shared_object("libnpu_skel.so", a, &[(SYMBOL, entry)], &IMPORTS, DATA_SIZE)
}

/// The code of the program, and its entry.
fn assemble() -> (Asm, Label) {
    let mut a = Asm::new();
    let entry = a.label();
    let table = a.label();
    let lanes = a.label();
    let kernels: Vec<Label> = Kernel::ALL.iter().map(|_| a.label()).collect();

    a.bind(entry);
    dispatcher(&mut a, table);

    // The dispatch table: a jump per kernel, called at `table + 4 * kernel`.
    a.bind(table);
    for (i, &kernel) in kernels.iter().enumerate() {
        assert_eq!(Kernel::ALL[i] as usize, i);
        a.jump(kernel).end();
    }
    a.align(128);
    a.bind(lanes);
    a.data(&std::array::from_fn::<u32, 32, _>(|i| i as u32));
    for (&kernel, &label) in Kernel::ALL.iter().zip(&kernels) {
        a.bind(label);
        kernel.emit(&mut a, lanes);
    }
    (a, entry)
}

/// `npu_skel_handle_invoke(handle: r1:0, scalars: r2, args: r3)`.
fn dispatcher(a: &mut Asm, table: Label) {
    let open = a.label();
    let run = a.label();
    let setup_method = a.label();
    let tile_method = a.label();
    let abort = a.label();
    a.lsri(r(4), r(2), 24).end();
    a.andi(r(4), r(4), 0x1f).end();
    a.cmp_eqi(P0, r(4), 0).end();
    a.jump_if(P0, open).end();
    a.cmp_eqi(P0, r(4), RUN as i32).end();
    a.jump_if(P0, run).end();
    a.cmp_eqi(P0, r(4), SETUP as i32).end();
    a.jump_if(P0, setup_method).end();
    a.cmp_eqi(P0, r(4), TILE_PRODUCT as i32).end();
    a.jump_if(P0, tile_method).end();
    a.cmp_eqi(P0, r(4), ABORT as i32).end();
    a.jump_if(P0, abort).end();
    // Close, and methods we do not have.
    a.tfri(r(0), 0).jumpr(LR).end();

    // Open: the handle, a 64-bit output after the two inputs (the length
    // of the URI, then the URI). Its value does not matter.
    a.bind(open);
    a.tfri(r(5), 1).tfri(r(6), 0).end();
    a.memw_st(r(3), 16, r(5)).end();
    a.memw_st(r(3), 20, r(6)).end();
    a.tfri(r(0), 0).jumpr(LR).end();

    a.bind(abort);
    a.memw(r(4), r(3), 0).end();
    a.memw(r(4), r(4), 0).end();
    a.tfri(r(6), 0).end();
    a.adr_data(r(5), 0).end();
    a.memw_st(r(5), 0, r(6)).end();
    a.memw_st(r(5), DATA_ABORTED as i32, r(4)).end();
    a.tfri(r(0), 0).jumpr(LR).end();

    // Run: buffers of 8 bytes each, an address and a size. The first holds
    // the header, then the commands.
    a.bind(run);
    // Saved registers at the bottom of the frame, then the state: the
    // command, the commands left, the worker, the workers, the pool and the
    // scratch memory.
    const STATE: i32 = 48;
    a.allocframe(72).end();
    for (i, pair) in (16..28).step_by(2).enumerate() {
        a.memd_st(SP, 8 * i as i32, D(pair)).end();
    }
    a.memw(r(7), r(3), 8).end();
    a.memw(r(3), r(3), 0).end();
    a.memw(r(4), r(3), 0).end();
    a.memw(r(5), r(3), 4).end();
    a.memw(r(6), r(3), 8).end();
    a.memw(r(8), r(3), 12).end();
    a.addi(r(3), r(3), 4 * HEADER_WORDS as i32).end();
    a.memw_st(SP, STATE, r(3)).end();
    a.memw_st(SP, STATE + 4, r(6)).end();
    a.memw_st(SP, STATE + 8, r(4)).end();
    a.memw_st(SP, STATE + 12, r(5)).end();
    a.memw_st(SP, STATE + 20, r(8)).end();
    // Worker 0 has the pool: the others take it past a barrier.
    let told = a.label();
    a.cmp_eqi(P0, r(4), 0).end();
    a.jump_unless(P0, told).end();
    a.adr_data(r(9), DATA_POOL).end();
    a.memw_st(r(9), 0, r(7)).end();
    a.bind(told);
    a.tfr(r(2), r(5)).end();
    barrier(a, r(2));
    let next = a.label();
    let done = a.label();
    jump_if_aborted(a, done);
    a.adr_data(r(9), DATA_POOL).end();
    a.memw(r(7), r(9), 0).end();
    a.memw_st(SP, STATE + 16, r(7)).end();
    a.memw(r(8), SP, STATE + 20).end();
    a.add(r(8), r(8), r(7)).end();
    a.memw_st(SP, STATE + 20, r(8)).end();

    a.bind(next);
    a.memw(r(6), SP, STATE + 4).end();
    a.cmp_eqi(P0, r(6), 0).end();
    a.jump_if(P0, done).end();
    // Call the kernel at `table + 4 * operation`.
    a.memw(r(0), SP, STATE).end();
    a.memw(r(28), r(0), 0).end();
    a.asli(r(28), r(28), 2).end();
    a.adr(r(3), table).end();
    a.add(r(28), r(3), r(28)).end();
    a.memw(r(1), SP, STATE + 8).end();
    a.memw(r(2), SP, STATE + 12).end();
    a.memw(r(3), SP, STATE + 16).end();
    a.memw(r(4), SP, STATE + 20).end();
    a.callr(r(28)).end();
    a.memw(r(2), SP, STATE + 12).end();
    barrier(a, r(2));
    jump_if_aborted(a, done);
    a.memw(r(3), SP, STATE).end();
    a.memw(r(6), SP, STATE + 4).end();
    a.addi(r(3), r(3), 4 * COMMAND_WORDS as i32).end();
    a.addi(r(6), r(6), -1).end();
    a.memw_st(SP, STATE, r(3)).end();
    a.memw_st(SP, STATE + 4, r(6)).end();
    a.jump(next).end();

    a.bind(done);
    for (i, pair) in (16..28).step_by(2).enumerate() {
        a.memd(D(pair), SP, 8 * i as i32).end();
    }
    a.tfri(r(0), 0).end();
    a.dealloc_return().end();

    a.bind(setup_method);
    setup(a);
    a.bind(tile_method);
    tile_product(a);
}

/// Calls import `i`, if the system has it, with the arguments in `r0` up;
/// if not, `r0` becomes `0xDEAD`. Changes what calls change, and `p0`.
pub(super) fn call_import(a: &mut Asm, i: usize) {
    let missing = a.label();
    let done = a.label();
    a.adr_data(r(28), elf::import_offset(DATA_SIZE, i)).end();
    a.memw(r(28), r(28), 0).end();
    a.cmp_eqi(P0, r(28), 0).end();
    a.jump_if(P0, missing).end();
    a.callr(r(28)).end();
    a.jump(done).end();
    a.bind(missing);
    a.tfrx(r(0), 0xDEAD).end();
    a.bind(done);
}

/// The setup method: it powers the HMX unit, and takes it with VTCM for
/// the process, unless that is done. Its arguments are an input buffer,
/// the size of VTCM to ask for, and an output buffer of results, in words:
///
/// 0. a bit per import that the system has,
/// 1. `compute_resource_attr_init`,
/// 2. `compute_resource_attr_set_vtcm_param(size, single page)`,
/// 3. `compute_resource_attr_set_hmx_param(1)`,
/// 4. `HAP_power_set`, HMX on,
/// 5. the context of `compute_resource_acquire`, or 0,
/// 6. the address of the VTCM it gives,
/// 7. 0x600D, at the end.
///
/// The functions return 0 on success, and 0xDEAD stands for one missing.
/// Once set up, it gives only words 5 to 7.
fn setup(a: &mut Asm) {
    // The frame: the attributes (64 bytes) at 0, the power request (256)
    // at 64, saved registers at 320.
    const ATTR: i32 = 0;
    const REQUEST: i32 = 64;
    const SAVED: i32 = 320;
    a.allocframe(352).end();
    for (i, pair) in (16..20).step_by(2).enumerate() {
        a.memd_st(SP, SAVED + 8 * i as i32, D(pair)).end();
    }
    // r16: the results; r17: the size of VTCM; r18: the context.
    a.memw(r(4), r(3), 0).end();
    a.memw(r(17), r(4), 0).end();
    a.memw(r(16), r(3), 8).end();
    let result = |a: &mut Asm, word: i32| {
        a.memw_st(r(16), 4 * word, r(0)).end();
    };
    let done = a.label();
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(18), r(5), 0).end();
    a.cmp_eqi(P0, r(18), 0).end();
    a.jump_unless(P0, done).end();

    a.tfri(r(6), 0).end();
    a.tfri(r(7), 0).end();
    for offset in (0..SAVED).step_by(8) {
        a.memd_st(SP, offset, D(6)).end();
    }
    // Which imports there are.
    a.tfri(r(5), 0).end();
    for i in 0..IMPORTS.len() {
        a.adr_data(r(28), elf::import_offset(DATA_SIZE, i)).end();
        a.memw(r(28), r(28), 0).end();
        a.cmp_eqi(P0, r(28), 0).end();
        a.tfri(r(4), 1 << i).end();
        a.mux(r(4), P0, r(6), r(4)).end();
        a.or(r(5), r(5), r(4)).end();
    }
    a.memw_st(r(16), 0, r(5)).end();
    let attr = |a: &mut Asm| {
        a.addi(r(0), SP, ATTR).end();
    };
    attr(a);
    call_import(a, ATTR_INIT);
    result(a, 1);
    attr(a);
    a.tfr(r(1), r(17)).end();
    a.tfri(r(2), 1).end();
    call_import(a, SET_VTCM);
    result(a, 2);
    attr(a);
    a.tfri(r(1), 1).end();
    call_import(a, SET_HMX);
    result(a, 3);
    a.tfri(r(4), POWER_HMX).end();
    a.memw_st(SP, REQUEST, r(4)).end();
    a.tfri(r(4), 1).end();
    a.memw_st(SP, REQUEST + 8, r(4)).end();
    a.adr_data(r(0), POWER_CONTEXT).end();
    a.addi(r(1), SP, REQUEST).end();
    call_import(a, POWER_SET);
    result(a, 4);
    attr(a);
    a.tfri(r(1), 10_000).end();
    call_import(a, ACQUIRE);
    a.tfr(r(18), r(0)).end();
    attr(a);
    call_import(a, VTCM_PTR);
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw_st(r(5), 0, r(18)).end();
    a.memw_st(r(5), (DATA_VTCM - DATA_CONTEXT) as i32, r(0))
        .end();
    a.memw_st(r(5), (DATA_VTCM_SIZE - DATA_CONTEXT) as i32, r(17))
        .end();

    a.bind(done);
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(0), r(5), 0).end();
    result(a, 5);
    a.memw(r(0), r(5), (DATA_VTCM - DATA_CONTEXT) as i32).end();
    result(a, 6);
    a.tfri(r(0), 0x600D).end();
    result(a, 7);
    for (i, pair) in (16..20).step_by(2).enumerate() {
        a.memd(D(pair), SP, SAVED + 8 * i as i32).end();
    }
    a.tfri(r(0), 0).end();
    a.dealloc_return().end();
}

/// The tile product method, for tests: the tiles from the input to VTCM,
/// their product on HMX, and the result to the output.
fn tile_product(a: &mut Asm) {
    const VECTORS: i32 = (hmx::TILE / 128) as i32;
    // VTCM: the activation, the weights, the negated identity, the bias,
    // the result and what remains.
    const IDENTITY: i32 = 2 * hmx::TILE as i32;
    const BIAS: i32 = 3 * hmx::TILE as i32;
    const RESULT: i32 = 4 * hmx::TILE as i32;
    let v0 = V(0);
    a.allocframe(16).end();
    a.memd_st(SP, 0, D(16)).end();
    // r16: the output; r17: the VTCM.
    a.memw(r(16), r(3), 8).end();
    a.memw(r(2), r(3), 0).end();
    a.adr_data(r(5), DATA_VTCM).end();
    a.memw(r(17), r(5), 0).end();
    a.addi(r(2), r(2), TILES as i32).end();
    a.tfr(r(3), r(17)).end();
    for _ in 0..3 * VECTORS {
        a.vmemu_pi(v0, r(2), 1).end();
        a.vmem_st_pi(r(3), 1, v0).end();
    }
    a.vxor(v0, v0, v0).end();
    a.addi(r(3), r(17), BIAS).end();
    a.vmem_st(r(3), 0, v0).end();
    a.barrier().end();
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(0), r(5), 0).end();
    call_import(a, HMX_LOCK);
    a.memw_st(r(16), 0, r(0)).end();
    a.addi(r(3), r(17), BIAS).end();
    a.hmx_clear().end();
    a.hmx_bias(r(3)).end();
    a.tfri(r(1), hmx::TILE as i32 - 1).end();
    a.addi(r(2), r(17), hmx::TILE as i32).end();
    a.hmx_activation(r(17), r(1), Activation::Deep);
    a.hmx_weight(r(2), r(1)).end();
    a.addi(r(4), r(17), RESULT).end();
    a.hmx_store_retain(r(4), r(1)).end();
    a.barrier().end();
    a.addi(r(2), r(17), IDENTITY).end();
    a.hmx_activation(r(4), r(1), Activation::Deep);
    a.hmx_weight(r(2), r(1)).end();
    a.addi(r(4), r(4), hmx::TILE as i32).end();
    a.hmx_store(r(4), r(1)).end();
    a.hmx_clear().end();
    a.barrier().end();
    a.adr_data(r(5), DATA_CONTEXT).end();
    a.memw(r(0), r(5), 0).end();
    call_import(a, HMX_UNLOCK);
    a.memw_st(r(16), 4, r(0)).end();
    a.addi(r(4), r(17), RESULT).end();
    a.addi(r(3), r(16), TILES as i32).end();
    for _ in 0..2 * VECTORS {
        a.vmem_pi(v0, r(4), 1).end();
        a.vmemu_st(r(3), 0, v0).end();
        a.addi(r(3), r(3), 128).end();
    }
    a.memd(D(16), SP, 0).end();
    a.tfri(r(0), 0).end();
    a.dealloc_return().end();
}

/// Jumps to `target` if the run is off. Changes `r5` and `p0`.
fn jump_if_aborted(a: &mut Asm, target: Label) {
    a.adr_data(r(5), DATA_ABORTED).end();
    a.memw(r(5), r(5), 0).end();
    a.cmp_eqi(P0, r(5), 0).end();
    a.jump_unless(P0, target).end();
}

/// Waits until `workers` threads have come, or the run is off. Changes `r0`
/// to `r5` and `p0`.
///
/// The count of threads that came is at byte 0 of the data, the number of
/// barriers passed at byte 4. The last thread to come resets the count and
/// passes the barrier for all.
pub(super) fn barrier(a: &mut Asm, workers: R) {
    let out = a.label();
    let retry = a.label();
    let wait = a.label();
    a.cmp_eqi(P0, workers, 1).end();
    a.jump_if(P0, out).end();
    a.adr_data(r(3), 0).end();
    a.memw(r(4), r(3), 4).end();
    a.bind(retry);
    a.memw_locked(r(5), r(3)).end();
    a.addi(r(5), r(5), 1).end();
    a.memw_locked_st(r(3), P0, r(5)).end();
    a.jump_unless(P0, retry).end();
    a.cmp_eq(P0, r(5), workers).end();
    a.jump_unless(P0, wait).end();
    a.tfri(r(5), 0).end();
    a.memw_st(r(3), 0, r(5)).end();
    a.addi(r(4), r(4), 1).end();
    a.memw_st(r(3), 4, r(4)).end();
    a.jump(out).end();
    a.bind(wait);
    a.memw(r(5), r(3), 4).end();
    a.cmp_eq(P0, r(5), r(4)).end();
    a.jump_unless(P0, out).end();
    a.memw(r(5), r(3), DATA_ABORTED as i32).end();
    a.cmp_eqi(P0, r(5), 0).end();
    a.jump_if(P0, wait).end();
    a.bind(out);
}

#[cfg(test)]
mod tests {
    #[test]
    fn llvm_reads_the_program() {
        let (a, _) = super::assemble();
        if let Some(listing) = super::super::check::check(&a.finish(0x100, 0x1000)) {
            println!("{listing}");
        }
    }

    #[test]
    fn module_builds() {
        let module = super::module();
        assert_eq!(&module[..4], b"\x7fELF");
    }
}
