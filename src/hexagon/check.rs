//! Checks generated code against LLVM: its disassembler reads our words,
//! its assembler, which rejects packets the hardware does not take,
//! encodes the text again, and the packets must hold the same instructions,
//! in the same order, which decides the slot each runs in. (LLVM pairs some
//! instructions into duplexes, so the words may differ.)
//!
//! Needs the Rust toolchain's LLVM tools (`rustup component add
//! llvm-tools`); without them, checks pass vacuously.

use std::{
    path::{Path, PathBuf},
    process::Command,
};

const CPU: &str = "hexagonv68";
const ATTRS: &str = "+hvxv68,+hvx-length128b,+hvx-qfloat";

fn tools() -> Option<PathBuf> {
    let home = std::env::var_os("RUSTUP_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
            Some(Path::new(&home).join(".rustup"))
        })?;
    let exe = if cfg!(windows) { ".exe" } else { "" };
    for toolchain in std::fs::read_dir(home.join("toolchains")).ok()?.flatten() {
        let Ok(targets) = std::fs::read_dir(toolchain.path().join("lib/rustlib")) else {
            continue;
        };
        for target in targets.flatten() {
            let bin = target.path().join("bin");
            if bin.join(format!("llc{exe}")).exists()
                && bin.join(format!("llvm-objdump{exe}")).exists()
            {
                return Some(bin);
            }
        }
    }
    None
}

/// Assembles module-level assembly into an object, by `llc`.
fn assemble(bin: &Path, dir: &Path, name: &str, lines: &[String]) -> Result<PathBuf, String> {
    let mut ll = String::from("target triple = \"hexagon-unknown-unknown-elf\"\n");
    for line in lines {
        ll += &format!("module asm \"{}\"\n", line.replace('"', "\\22"));
    }
    let source = dir.join(format!("{name}.ll"));
    let object = dir.join(format!("{name}.o"));
    std::fs::write(&source, ll).unwrap();
    let out = Command::new(bin.join("llc"))
        .args(["-mtriple=hexagon", &format!("-mcpu={CPU}")])
        .arg(format!("-mattr={ATTRS}"))
        .args(["-filetype=obj", "-o"])
        .arg(&object)
        .arg(&source)
        .output()
        .unwrap();
    match out.status.success() {
        true => Ok(object),
        false => Err(String::from_utf8_lossy(&out.stderr).into_owned()),
    }
}

/// A packet as LLVM reads it.
#[derive(Clone, Debug, PartialEq)]
struct Packet {
    address: u32,
    words: Vec<u32>,
    /// Its instructions in order, without constant extenders.
    instructions: Vec<String>,
    endloop: bool,
}

/// Packets of an object's disassembly.
fn disassemble(bin: &Path, object: &Path) -> Vec<Packet> {
    let out = Command::new(bin.join("llvm-objdump"))
        .args(["-d", &format!("--mcpu={CPU}"), &format!("--mattr={ATTRS}")])
        .arg(object)
        .output()
        .unwrap();
    // `addr:\tbytes\tword text`, a line per word.
    let mut packets: Vec<Packet> = Vec::new();
    let mut open = false;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let Some((address, rest)) = line.split_once(":\t") else {
            continue;
        };
        let Ok(address) = u32::from_str_radix(address.trim(), 16) else {
            continue;
        };
        let Some((_, rest)) = rest.split_once('\t') else {
            continue;
        };
        let Some(word) = rest.get(..8).and_then(|w| u32::from_str_radix(w, 16).ok()) else {
            continue;
        };
        let mut text = rest[8..].to_string();
        if !open {
            packets.push(Packet {
                address,
                words: Vec::new(),
                instructions: Vec::new(),
                endloop: false,
            });
        }
        let packet = packets.last_mut().unwrap();
        packet.words.push(word);
        packet.endloop |= text.contains(":endloop0");
        open = !text.contains('}');
        text = text.replace(":endloop0", "");
        // Symbolic targets: `0x44 <.text+0x44>`.
        while let (Some(a), Some(b)) = (text.find(" <"), text.find('>')) {
            text.replace_range(a..=b, "");
        }
        for instruction in text.replace(['{', '}'], "").split([';', '\t']) {
            let instruction = instruction.trim();
            if !instruction.is_empty() && !instruction.starts_with("immext") {
                packet.instructions.push(instruction.to_string());
            }
        }
    }
    packets
}

/// A packet's text as the assembler reads it: branch targets as offsets
/// from the packet, and instructions sorted, so that packets of the same
/// instructions read the same.
fn reassemblable(packet: &Packet) -> String {
    let mut instructions: Vec<String> = (packet.instructions.iter())
        .map(|line| {
            let mut line = line.clone();
            for op in ["jump ", "jump:nt ", "jump:t ", "call ", "loop0("] {
                if let Some(at) = line.find(op) {
                    let start = at + op.len();
                    let end = line[start..]
                        .find(|c: char| !c.is_ascii_hexdigit() && c != 'x')
                        .map_or(line.len(), |e| start + e);
                    let digits = line[start..end].trim_start_matches("0x");
                    if let Ok(target) = u32::from_str_radix(digits, 16) {
                        let offset = target.wrapping_sub(packet.address) as i32;
                        line = format!("{}{offset}{}", &line[..start], &line[end..]);
                    }
                }
            }
            line
        })
        .collect();
    instructions.sort();
    let end = if packet.endloop { " }:endloop0" } else { " }" };
    format!("{{ {}{end}", instructions.join("; "))
}

/// Checks that LLVM reads `code` as valid packets, and assembles their
/// text into packets of the same instructions. Returns the disassembly.
pub(super) fn check(code: &[u32]) -> Option<String> {
    let bin = tools()?;
    let dir = std::env::temp_dir().join(format!("npu-hexagon-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // LLVM does not read HMX yet: those words become `nop`s, in packets of
    // their own.
    let nop = |w: u32| 0x7f00_0000 | w & (0x3 << 14);
    let code: Vec<u32> = (code.iter())
        .map(|&w| if super::hmx::is_hmx(w) { nop(w) } else { w })
        .collect();
    let words: Vec<String> = code.iter().map(|w| format!("  .word {w:#010x}")).collect();
    let object = assemble(&bin, &dir, "words", &words).expect("Words do not assemble");
    let packets = disassemble(&bin, &object);
    let listing: String = (packets.iter())
        .map(|p| {
            let end = if p.endloop { " :endloop0" } else { "" };
            format!(
                "{:6x}: {{ {} }}{end}\n",
                p.address,
                p.instructions.join("; ")
            )
        })
        .collect();
    // All packets at once, and one by one if that fails, to find which.
    let lines: Vec<String> = packets.iter().map(reassemblable).collect();
    let batch = assemble(&bin, &dir, "packets", &lines).map(|o| disassemble(&bin, &o));
    let mut failures = Vec::new();
    for (i, (packet, line)) in packets.iter().zip(&lines).enumerate() {
        let again = match batch {
            Ok(ref again) if again.len() == packets.len() => vec![again[i].clone()],
            _ => match assemble(&bin, &dir, "packet", std::slice::from_ref(line)) {
                Ok(object) => disassemble(&bin, &object),
                Err(e) => {
                    let e = e.lines().next().unwrap_or("").to_string();
                    failures.push(format!("{:#x}: {line}: {e}", packet.address));
                    continue;
                }
            },
        };
        let same = again.len() == 1 && reassemblable(&again[0]) == *line;
        // LLVM orders instructions for their slots. It may also make a
        // duplex of two, in fewer words.
        let ordered =
            !same || again[0].words.len() < packet.words.len() || again[0].words == packet.words;
        if !same || !ordered {
            failures.push(format!(
                "{:#x}: {line}: LLVM writes {again:x?}",
                packet.address
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{}\n\n{listing}", failures.join("\n"));
    Some(listing)
}
