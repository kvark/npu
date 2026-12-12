//! Shared objects for the DSP's loader: code that exports functions and
//! imports none.
//!
//! The layout is the one the loader of the DSP takes: a segment that is
//! read and executed, with the headers, the dynamic symbols and the code,
//! then a page-aligned segment that is read and written, with the dynamic
//! section and zeroed data. Segments of other kinds, or more of them, fail
//! to load.

use super::asm::{Asm, Label};

const PAGE: usize = 0x1000;
/// `EM_HEXAGON`.
const MACHINE: u16 = 164;
/// Hexagon v68 (`EF_HEXAGON_MACH_V68`).
const FLAGS: u32 = 0x68;

const HEADER: usize = 52;
const PROGRAM_HEADER: usize = 32;
const SYMBOL: usize = 16;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const DT_NULL: u32 = 0;
const DT_HASH: u32 = 4;
const DT_STRTAB: u32 = 5;
const DT_SYMTAB: u32 = 6;
const DT_STRSZ: u32 = 10;
const DT_SYMENT: u32 = 11;
const DT_SONAME: u32 = 14;

fn put(out: &mut Vec<u8>, at: usize, bytes: &[u8]) {
    if out.len() < at + bytes.len() {
        out.resize(at + bytes.len(), 0);
    }
    out[at..at + bytes.len()].copy_from_slice(bytes);
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A shared object named `name` with the code of `asm`, exporting
/// `symbols` at their labels, and `data_size` bytes of zeroed data that the
/// code reaches through [`Asm::adr_data`].
pub(super) fn shared_object(
    name: &str,
    asm: Asm,
    symbols: &[(&str, Label)],
    data_size: usize,
) -> Vec<u8> {
    let count = symbols.len() + 1;
    let hash = HEADER + 3 * PROGRAM_HEADER;
    let symtab = hash + 4 * (2 + 1 + count);
    let strtab = symtab + SYMBOL * count;

    // Strings: empty, the name, then the symbols.
    let mut strings = vec![0u8];
    let soname = strings.len();
    strings.extend_from_slice(name.as_bytes());
    strings.push(0);
    let mut name_offsets = Vec::new();
    for (symbol, _) in symbols {
        name_offsets.push(strings.len());
        strings.extend_from_slice(symbol.as_bytes());
        strings.push(0);
    }

    // Vectors in the code are aligned.
    let code = (strtab + strings.len()).next_multiple_of(128);
    let code_end = code + asm.len();
    let dynamic = code_end.next_multiple_of(PAGE);
    let entries = 7;
    let dynamic_size = entries * 8;
    let data = (dynamic + dynamic_size).next_multiple_of(128);
    let end = data + data_size;
    let offsets: Vec<usize> = symbols.iter().map(|&(_, l)| asm.offset(l)).collect();
    let words_of_code = asm.finish(code, data);

    let mut out = Vec::new();
    // ELF header.
    let mut header = vec![0x7f, b'E', b'L', b'F', 1, 1, 1, 0];
    header.resize(16, 0);
    for half in [3u16, MACHINE] {
        header.extend_from_slice(&half.to_le_bytes()); // ET_DYN, machine
    }
    for word in [1, 0, HEADER as u32, 0, FLAGS] {
        header.extend_from_slice(&word.to_le_bytes()); // version .. flags
    }
    for half in [HEADER, PROGRAM_HEADER, 3, 40, 0, 0] {
        header.extend_from_slice(&(half as u16).to_le_bytes()); // .. shstrndx
    }
    put(&mut out, 0, &header);

    // Program headers: type, offset, vaddr, paddr, filesz, memsz, flags,
    // align.
    let segment = |kind, start: usize, file: usize, memory: usize, flags, align: usize| {
        let at = start as u32;
        words(&[
            kind,
            at,
            at,
            at,
            file as u32,
            memory as u32,
            flags,
            align as u32,
        ])
    };
    let headers = [
        segment(PT_LOAD, 0, code_end, code_end, PF_R | PF_X, PAGE),
        segment(
            PT_LOAD,
            dynamic,
            dynamic_size,
            end - dynamic,
            PF_R | PF_W,
            PAGE,
        ),
        segment(
            PT_DYNAMIC,
            dynamic,
            dynamic_size,
            dynamic_size,
            PF_R | PF_W,
            4,
        ),
    ];
    for (i, h) in headers.iter().enumerate() {
        put(&mut out, HEADER + i * PROGRAM_HEADER, h);
    }

    // Hash table: one bucket, every symbol chained to the one before.
    let mut table = vec![1, count as u32, (count - 1) as u32];
    table.extend((0..count as u32).map(|i| i.saturating_sub(1)));
    put(&mut out, hash, &words(&table));

    // Symbols: name, value, size, info (global function), other, section.
    for (i, offset) in offsets.iter().enumerate() {
        let mut symbol = words(&[name_offsets[i] as u32, (code + offset) as u32, 0]);
        symbol.extend_from_slice(&[0x12, 0]);
        symbol.extend_from_slice(&1u16.to_le_bytes());
        put(&mut out, symtab + SYMBOL * (i + 1), &symbol);
    }
    put(&mut out, strtab, &strings);
    put(&mut out, code, &words(&words_of_code));

    let table: Vec<u32> = [
        (DT_HASH, hash),
        (DT_STRTAB, strtab),
        (DT_SYMTAB, symtab),
        (DT_STRSZ, strings.len()),
        (DT_SYMENT, SYMBOL),
        (DT_SONAME, soname),
        (DT_NULL, 0),
    ]
    .iter()
    .flat_map(|&(tag, value)| [tag, value as u32])
    .collect();
    assert_eq!(table.len() * 4, dynamic_size);
    put(&mut out, dynamic, &words(&table));
    out
}
