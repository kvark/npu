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
    asm::{Asm, D, LR, Label, P, R, SP},
    elf,
    kernels::Kernel,
};

/// The function the host opens the module through.
pub(super) const SYMBOL: &str = "npu_skel_handle_invoke";

/// Words of a command: its operation, then its parameters.
pub(super) const COMMAND_WORDS: usize = 16;
/// Words of the arguments of a run before its commands: the worker, the
/// number of workers, the number of commands, and the offset of the
/// worker's scratch memory in the pool, aligned to vectors.
pub(super) const HEADER_WORDS: usize = 4;

/// Bytes of the module's data: the barrier's count and generation.
const DATA_SIZE: usize = 128;

/// The method of the module that runs commands, after open (0) and close
/// (1). It takes two buffers: the header and the commands, then the pool.
pub(super) const RUN: u32 = 2;

fn r(n: u8) -> R {
    R(n)
}

const P0: P = P(0);

/// The shared object of the program.
pub(super) fn module() -> Vec<u8> {
    let (a, entry) = assemble();
    elf::shared_object("libnpu_skel.so", a, &[(SYMBOL, entry)], DATA_SIZE)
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
    a.lsri(r(4), r(2), 24).end();
    a.andi(r(4), r(4), 0x1f).end();
    a.cmp_eqi(P0, r(4), 0).end();
    a.jump_if(P0, open).end();
    a.cmp_eqi(P0, r(4), RUN as i32).end();
    a.jump_if(P0, run).end();
    // Close, and methods we do not have.
    a.tfri(r(0), 0).jumpr(LR).end();

    // Open: the handle, a 64-bit output after the two inputs (the length
    // of the URI, then the URI). Its value does not matter.
    a.bind(open);
    a.tfri(r(5), 1).tfri(r(6), 0).end();
    a.memw_st(r(3), 16, r(5)).end();
    a.memw_st(r(3), 20, r(6)).end();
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
    a.memw_st(SP, STATE + 16, r(7)).end();
    a.memw(r(3), r(3), 0).end();
    a.memw(r(4), r(3), 0).end();
    a.memw(r(5), r(3), 4).end();
    a.memw(r(6), r(3), 8).end();
    a.memw(r(8), r(3), 12).end();
    a.add(r(8), r(8), r(7)).end();
    a.memw_st(SP, STATE + 20, r(8)).end();
    a.addi(r(3), r(3), 4 * HEADER_WORDS as i32).end();
    a.memw_st(SP, STATE, r(3)).end();
    a.memw_st(SP, STATE + 4, r(6)).end();
    a.memw_st(SP, STATE + 8, r(4)).end();
    a.memw_st(SP, STATE + 12, r(5)).end();

    let next = a.label();
    let done = a.label();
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
}

/// Waits until `workers` threads have come. Changes `r0` to `r5` and `p0`.
///
/// The count of threads that came is at byte 0 of the data, the number of
/// barriers passed at byte 4. The last thread to come resets the count and
/// passes the barrier for all.
fn barrier(a: &mut Asm, workers: R) {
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
