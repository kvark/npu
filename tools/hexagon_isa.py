"""Derives encodings of Hexagon instructions from LLVM, for src/hexagon/isa.rs.

Each form is assembled with every operand zero, then with one operand bit
set at a time: the bits of the word that change are where that operand
bit goes. Encodings are checked to be linear that way. Needs the Rust
toolchain's LLVM tools (`rustup component add llvm-tools`):

    python tools/hexagon_isa.py > src/hexagon/isa.rs
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

CPU = "hexagonv68"
ATTRS = "+hvxv68,+hvx-length128b,+hvx-qfloat"

# Operand kinds: (Rust type, bits, scale, signed, how a value is written).
KINDS = {
    "R": ("R", 5, 0, False, lambda v: f"r{v}"),
    # r0 to r7.
    "T": ("R", 3, 0, False, lambda v: f"r{v}"),
    "D": ("D", 4, 1, False, lambda v: f"r{v + 1}:{v}"),
    "P": ("P", 2, 0, False, lambda v: f"p{v}"),
    "V": ("V", 5, 0, False, lambda v: f"v{v}"),
    "W": ("W", 4, 1, False, lambda v: f"v{v + 1}:{v}"),
    "Q": ("Q", 2, 0, False, lambda v: f"q{v}"),
}


def immediate(spec):
    """`s11:2`: signed, 11 bits, in units of 4. `b22:2`: a branch offset."""
    m = re.fullmatch(r"([sub])(\d+)(?::(\d+))?", spec)
    kind, bits, scale = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    signed = kind in "sb"
    return ("Label" if kind == "b" else ("i32" if signed else "u32"), bits, scale, signed,
            lambda v: f"{v}")


# (method, syntax). Operands are `{name:kind}`; a name used twice is one
# operand (an updated register).
FORMS = [
    # Scalar.
    ("nop", "nop"),
    ("tfr", "{d:R} = {s:R}"),
    ("tfri", "{d:R} = #{i:s16}"),
    ("add", "{d:R} = add({s:R}, {t:R})"),
    ("addi", "{d:R} = add({s:R}, #{i:s16})"),
    ("sub", "{d:R} = sub({t:R}, {s:R})"),
    ("mpyi", "{d:R} = mpyi({s:R}, {t:R})"),
    ("mpyii", "{d:R} = mpyi({s:R}, #{i:u8})"),
    ("addpc", "{d:R} = add(pc, #{i:u6})"),
    ("asli", "{d:R} = asl({s:R}, #{i:u5})"),
    ("lsri", "{d:R} = lsr({s:R}, #{i:u5})"),
    ("asri", "{d:R} = asr({s:R}, #{i:u5})"),
    ("andi", "{d:R} = and({s:R}, #{i:s10})"),
    ("and", "{d:R} = and({s:R}, {t:R})"),
    ("or", "{d:R} = or({s:R}, {t:R})"),
    ("xor", "{d:R} = xor({s:R}, {t:R})"),
    ("max", "{d:R} = max({s:R}, {t:R})"),
    ("min", "{d:R} = min({s:R}, {t:R})"),
    ("mux", "{d:R} = mux({p:P}, {s:R}, {t:R})"),
    ("combine", "{d:D} = combine({s:R}, {t:R})"),
    ("memw", "{d:R} = memw({s:R} + #{i:s11:2})"),
    ("memw_st", "memw({s:R} + #{i:s11:2}) = {t:R}"),
    ("memd", "{d:D} = memd({s:R} + #{i:s11:3})"),
    ("memd_st", "memd({s:R} + #{i:s11:3}) = {t:D}"),
    ("l2fetch", "l2fetch({s:R}, {t:D})"),
    ("barrier", "barrier"),
    ("memw_locked", "{d:R} = memw_locked({s:R})"),
    ("memw_locked_st", "memw_locked({s:R}, {p:P}) = {t:R}"),
    ("cmp_eq", "{p:P} = cmp.eq({s:R}, {t:R})"),
    ("cmp_eqi", "{p:P} = cmp.eq({s:R}, #{i:s10})"),
    ("cmp_gt", "{p:P} = cmp.gt({s:R}, {t:R})"),
    ("cmp_gti", "{p:P} = cmp.gt({s:R}, #{i:s10})"),
    ("cmp_gtu", "{p:P} = cmp.gtu({s:R}, {t:R})"),
    ("cmp_gtui", "{p:P} = cmp.gtu({s:R}, #{i:u9})"),
    ("jump", "jump {o:b22:2}"),
    ("jump_if", "if ({p:P}) jump:nt {o:b15:2}"),
    ("jump_unless", "if (!{p:P}) jump:nt {o:b15:2}"),
    ("call", "call {o:b22:2}"),
    ("jumpr", "jumpr {s:R}"),
    ("callr", "callr {s:R}"),
    ("loop0", "loop0({o:b7:2}, {s:R})"),
    ("allocframe", "allocframe(#{i:u11:3})"),
    ("deallocframe", "deallocframe"),
    ("dealloc_return", "dealloc_return"),
    ("sfadd", "{d:R} = sfadd({s:R}, {t:R})"),
    ("sfsub", "{d:R} = sfsub({s:R}, {t:R})"),
    ("sfmpy", "{d:R} = sfmpy({s:R}, {t:R})"),
    ("sffma", "{d:R} += sfmpy({s:R}, {t:R})"),
    ("sffms", "{d:R} -= sfmpy({s:R}, {t:R})"),
    ("sfmax", "{d:R} = sfmax({s:R}, {t:R})"),
    ("sfinvsqrta", "{d:R}, {p:P} = sfinvsqrta({s:R})"),
    ("sfrecipa", "{d:R}, {p:P} = sfrecipa({s:R}, {t:R})"),
    ("sffixupn", "{d:R} = sffixupn({s:R}, {t:R})"),
    ("sffixupd", "{d:R} = sffixupd({s:R}, {t:R})"),
    ("sffixupr", "{d:R} = sffixupr({s:R})"),
    ("sffma_scale", "{d:R} += sfmpy({s:R}, {t:R}, {p:P}):scale"),
    ("sffms_lib", "{d:R} -= sfmpy({s:R}, {t:R}):lib"),
    ("sffma_lib", "{d:R} += sfmpy({s:R}, {t:R}):lib"),
    ("w2sf", "{d:R} = convert_w2sf({s:R})"),
    ("sf2w", "{d:R} = convert_sf2w({s:R})"),
    # Vectors.
    ("vmem", "{d:V} = vmem({s:R} + #{i:s4})"),
    ("vmem_st", "vmem({s:R} + #{i:s4}) = {t:V}"),
    ("vmemu", "{d:V} = vmemu({s:R} + #{i:s4})"),
    ("vmemu_st", "vmemu({s:R} + #{i:s4}) = {t:V}"),
    ("vmem_pi", "{d:V} = vmem({x:R}++#{i:s3})"),
    ("vmem_st_pi", "vmem({x:R}++#{i:s3}) = {t:V}"),
    ("vmemu_pi", "{d:V} = vmemu({x:R}++#{i:s3})"),
    ("vsplat", "{d:V} = vsplat({s:R})"),
    ("vassign", "{d:V} = {u:V}"),
    ("vextract", "{d:R}.w = vextract({u:V}, {s:R})"),
    ("vand", "{d:V} = vand({u:V}, {v:V})"),
    ("vor", "{d:V} = vor({u:V}, {v:V})"),
    ("vxor", "{d:V} = vxor({u:V}, {v:V})"),
    ("vadd_w", "{d:V}.w = vadd({u:V}.w, {v:V}.w)"),
    ("vsub_w", "{d:V}.w = vsub({u:V}.w, {v:V}.w)"),
    ("vadd_h", "{d:V}.h = vadd({u:V}.h, {v:V}.h)"),
    ("vsub_h", "{d:V}.h = vsub({u:V}.h, {v:V}.h)"),
    ("vasl_h", "{d:V}.h = vasl({u:V}.h, {t:R})"),
    ("vasl_hv", "{d:V}.h = vasl({u:V}.h, {v:V}.h)"),
    ("vabs_h", "{d:V}.h = vabs({u:V}.h)"),
    ("vcl0_h", "{d:V}.uh = vcl0({u:V}.uh)"),
    ("vmin_uh", "{d:V}.uh = vmin({u:V}.uh, {v:V}.uh)"),
    ("vasl_w", "{d:V}.w = vasl({u:V}.w, {t:R})"),
    ("vasr_w", "{d:V}.w = vasr({u:V}.w, {t:R})"),
    ("vlsr_w", "{d:V}.uw = vlsr({u:V}.uw, {t:R})"),
    ("vlsr_wv", "{d:V}.w = vlsr({u:V}.w, {v:V}.w)"),
    ("vasl_wv", "{d:V}.w = vasl({u:V}.w, {v:V}.w)"),
    ("vcl0_w", "{d:V}.uw = vcl0({u:V}.uw)"),
    ("vmax_w", "{d:V}.w = vmax({u:V}.w, {v:V}.w)"),
    ("vmin_w", "{d:V}.w = vmin({u:V}.w, {v:V}.w)"),
    ("vunpack_b", "{d:W}.h = vunpack({u:V}.b)"),
    ("vunpack_h", "{d:W}.w = vunpack({u:V}.h)"),
    ("vpacke_w", "{d:V}.h = vpacke({u:V}.w, {v:V}.w)"),
    ("vpacke_h", "{d:V}.b = vpacke({u:V}.h, {v:V}.h)"),
    ("vshuff", "{d:W} = vshuff({u:V}, {v:V}, {t:T})"),
    ("vdeal", "{d:W} = vdeal({u:V}, {v:V}, {t:T})"),
    ("vror", "{d:V} = vror({u:V}, {t:R})"),
    ("valign", "{d:V} = valign({u:V}, {v:V}, {t:T})"),
    ("vrmpy_bb", "{d:V}.w = vrmpy({u:V}.b, {v:V}.b)"),
    ("vrmpy_bb_acc", "{d:V}.w += vrmpy({u:V}.b, {v:V}.b)"),
    ("vcmp_gt_sf", "{q:Q} = vcmp.gt({u:V}.sf, {v:V}.sf)"),
    ("vcmp_gt_w", "{q:Q} = vcmp.gt({u:V}.w, {v:V}.w)"),
    ("vmux", "{d:V} = vmux({q:Q}, {u:V}, {v:V})"),
    ("vadd_sf_sf", "{d:V}.qf32 = vadd({u:V}.sf, {v:V}.sf)"),
    ("vadd_qf_qf", "{d:V}.qf32 = vadd({u:V}.qf32, {v:V}.qf32)"),
    ("vadd_qf_sf", "{d:V}.qf32 = vadd({u:V}.qf32, {v:V}.sf)"),
    ("vsub_sf_sf", "{d:V}.qf32 = vsub({u:V}.sf, {v:V}.sf)"),
    ("vsub_qf_qf", "{d:V}.qf32 = vsub({u:V}.qf32, {v:V}.qf32)"),
    ("vsub_qf_sf", "{d:V}.qf32 = vsub({u:V}.qf32, {v:V}.sf)"),
    ("vmpy_sf_sf", "{d:V}.qf32 = vmpy({u:V}.sf, {v:V}.sf)"),
    ("vmpy_qf_qf", "{d:V}.qf32 = vmpy({u:V}.qf32, {v:V}.qf32)"),
    ("vconv_sf_qf", "{d:V}.sf = {u:V}.qf32"),
    ("vmax_sf", "{d:V}.sf = vmax({u:V}.sf, {v:V}.sf)"),
    ("vmin_sf", "{d:V}.sf = vmin({u:V}.sf, {v:V}.sf)"),
]

# A constant extender, and a form extended by it: its own field holds the
# low 6 bits of the value.
EXTENDED = [
    ("tfrx", "{d:R} = ##{i:u32}", "{d:R} = #{i:u6}"),
    ("addpcx", "{d:R} = add(pc, ##{i:u32})", "{d:R} = add(pc, #{i:u6})"),
]


def operands(syntax):
    found = []
    for name, kind in re.findall(r"\{(\w+):([\w:]+)\}", syntax):
        if name not in [n for n, _ in found]:
            found.append((name, kind))
    return found


def kind_of(kind):
    return KINDS[kind] if kind in KINDS else immediate(kind)


def render(syntax, values):
    def sub(m):
        return kind_of(m.group(2))[4](values[m.group(1)])
    return re.sub(r"\{(\w+):([\w:]+)\}", sub, syntax)


def variants(syntax):
    """The text of each variant: all zero, then one operand bit set."""
    ops = operands(syntax)
    zero = {name: 0 for name, _ in ops}
    out = [render(syntax, zero)]
    for name, kind in ops:
        _, bits, scale, signed, _ = kind_of(kind)
        for i in range(bits):
            value = -(1 << i) if signed and i == bits - 1 else 1 << i
            out.append(render(syntax, {**zero, name: value << scale}))
    return out


def assemble(texts, tools):
    """Words of each one-packet text."""
    with tempfile.TemporaryDirectory() as tmp:
        ll = os.path.join(tmp, "isa.ll")
        obj = os.path.join(tmp, "isa.o")
        with open(ll, "w") as f:
            f.write('target triple = "hexagon-unknown-unknown-elf"\n')
            for text in texts:
                f.write('module asm "  {{ {} }}"\n'.format(text))
        flags = [f"-mcpu={CPU}", f"-mattr={ATTRS}"]
        subprocess.run([tools["llc"], "-mtriple=hexagon", *flags, "-filetype=obj", ll, "-o", obj],
                       check=True)
        dump = subprocess.run([tools["llvm-objdump"], "-d", *[f.replace("-mcpu", "--mcpu").replace("-mattr", "--mattr") for f in flags], obj],
                              check=True, capture_output=True, text=True).stdout
    packets, current = [], []
    for line in dump.splitlines():
        m = re.match(r"\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s){4}\s*([0-9a-f]{8})\s+(.*)", line)
        if not m:
            continue
        current.append(int(m.group(1), 16))
        if "}" in m.group(2):
            packets.append(current)
            current = []
    assert len(packets) == len(texts), (len(packets), len(texts))
    return packets


PARSE = 0x3 << 14


def derive(syntax, words):
    """The base word and, per operand, where each of its bits goes."""
    base = words[0][-1] & ~PARSE
    fields = []
    index = 1
    for name, kind in operands(syntax):
        bits = kind_of(kind)[1]
        positions = []
        for i in range(bits):
            diff = (words[index][-1] & ~PARSE) ^ base
            index += 1
            if bin(diff).count("1") != 1:
                sys.exit(f"{syntax}: bit {i} of {name} changes {diff:#010x}")
            positions.append(diff.bit_length() - 1)
        fields.append((name, kind, positions))
    return base, fields


def doc(syntax):
    """The syntax with operands by name: `Rd = add(Rs, #i)`."""
    def name(m):
        n, k = m.group(1), m.group(2)
        prefix = {"R": "R", "T": "R", "D": "R", "P": "P", "V": "V", "W": "V", "Q": "Q"}.get(k, "")
        return prefix + n + (n if k in "DW" else "")
    return re.sub(r"\{(\w+):([\w:]+)\}", name, syntax)


def find_tools():
    pattern = os.path.expanduser("~/.rustup/toolchains/stable-*/lib/rustlib/*/bin")
    for d in glob.glob(pattern):
        tools = {t: os.path.join(d, t + (".exe" if os.name == "nt" else "")) for t in ("llc", "llvm-objdump")}
        if all(os.path.exists(p) for p in tools.values()):
            return tools
    sys.exit("No LLVM tools: rustup component add llvm-tools")


def main():
    tools = find_tools()
    forms = FORMS + [(name, plain) for name, _, plain in EXTENDED]
    texts = []
    for _, syntax in forms:
        texts += variants(syntax)
    # The extender itself, by its value's bits 6 and up.
    extender = ["r0 = ##0"] + [f"r0 = ##{1 << (i + 6)}" for i in range(26)]
    words = assemble(texts + extender, tools)
    derived = {}
    index = 0
    for name, syntax in forms:
        count = len(variants(syntax))
        derived[name] = (syntax, *derive(syntax, words[index:index + count]))
        index += count
    ext_base = words[index][0] & ~PARSE
    ext_positions = []
    for i in range(26):
        diff = (words[index + 1 + i][0] & ~PARSE) ^ ext_base
        assert bin(diff).count("1") == 1, f"immext bit {i}: {diff:#x}"
        ext_positions.append(diff.bit_length() - 1)

    out = []
    w = out.append
    w("//! Encodings of Hexagon instructions, derived from LLVM by")
    w("//! `tools/hexagon_isa.py`. Do not edit.")
    w("")
    w("use super::asm::{Asm, D, Label, P, Q, R, V, W};")
    w("")
    w(f"/// `immext`: bits 6 to 31 of the value go to these bits of the word.")
    w(f"pub(super) const IMMEXT: (u32, [u8; 26]) = ({ext_base:#010x}, {ext_positions});")
    w("")
    for name, syntax, plain in EXTENDED:
        _, base, fields = derived[name]
        imm = [f for f in fields if f[1] not in KINDS][0]
        w(f"/// `{doc(plain)}`: the word, and where the low 6 bits of `{imm[0]}` go.")
        w("#[allow(dead_code)]")
        w(f"pub(super) const {name.upper()}: (u32, [u8; 6]) = ({base:#010x}, {imm[2]});")
    w("")
    w("#[allow(dead_code)]")
    w("impl Asm {")
    for name, syntax in FORMS:
        _, base, fields = derived[name]
        params = ", ".join(f"{n}: {kind_of(k)[0]}" for n, k, _ in fields)
        w(f"    /// `{doc(syntax)}`")
        w(f"    pub fn {name}(&mut self{', ' if params else ''}{params}) -> &mut Self {{")
        plain_fields = [f for f in fields if kind_of(f[1])[0] != "Label"]
        w(f"        let {'mut ' if plain_fields else ''}word = {base:#010x};")
        label = None
        for n, k, positions in fields:
            rust, bits, scale, signed, _ = kind_of(k)
            if rust == "Label":
                label = (n, positions, scale)
                continue
            value = {"R": f"{n}.0 as u32", "T": f"{n}.0 as u32", "D": f"{n}.0 as u32 >> 1", "P": f"{n}.0 as u32",
                     "V": f"{n}.0 as u32", "W": f"{n}.0 as u32 >> 1", "Q": f"{n}.0 as u32",
                     "i32": f"Self::field({n} as i64, {bits}, {scale}, true)",
                     "u32": f"Self::field({n} as i64, {bits}, {scale}, false)"}[rust]
            w(f"        word |= Self::scatter({value}, &{positions});")
        if label:
            n, positions, scale = label
            w(f"        self.branch(word, {n}, {len(positions)}, {scale}, &{positions})")
        else:
            w("        self.emit(word)")
        w("    }")
    for name, syntax, plain in EXTENDED:
        _, base, fields = derived[name]
        params = ", ".join(f"{n}: {kind_of(k)[0]}" for n, k, _ in fields if k in KINDS)
        imm = [f for f in fields if f[1] not in KINDS][0]
        w(f"    /// `{doc(syntax)}`")
        w(f"    pub fn {name}(&mut self, {params}, {imm[0]}: u32) -> &mut Self {{")
        w(f"        self.extend({imm[0]});")
        w(f"        let mut word = {base:#010x};")
        for n, k, positions in fields:
            if k in KINDS:
                value = f"{n}.0 as u32" if k not in "DW" else f"{n}.0 as u32 >> 1"
            else:
                value = f"{n} & 0x3f"
            w(f"        word |= Self::scatter({value}, &{positions});")
        w("        self.emit(word)")
        w("    }")
    w("}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
