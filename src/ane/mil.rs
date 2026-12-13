//! MIL programs as text, with their constants in a blob file.
//!
//! Every tensor is `fp16`: the Neural Engine computes in it, and its
//! compiler takes no `bf16`.

use std::{fmt::Write as _, io};

/// Bits of the `fp16` nearest to `value`, ties to even. Out of range values
/// saturate to the largest finite one.
pub(super) fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        return match mantissa {
            0 => sign | 0x7BFF,
            _ => 0x7E00,
        };
    }
    // The exponent of the result, and the mantissa with its implicit bit.
    let e = exponent - 127 + 15;
    let m = mantissa | 0x80_0000;
    let shift = if e > 0 { 13 } else { 14 - e };
    if shift > 24 {
        return sign;
    }
    let half = 1 << (shift - 1);
    let rest = m & ((1 << shift) - 1);
    let mut rounded = m >> shift;
    if rest > half || (rest == half && rounded & 1 == 1) {
        rounded += 1;
    }
    // Normal results carry the implicit bit into the exponent field.
    let magnitude = match e > 0 {
        true => ((e as u32) << 10) + rounded - 0x400,
        false => rounded,
    };
    sign | magnitude.min(0x7BFF) as u16
}

pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x3FF) as u32;
    let magnitude = match exponent {
        0 => (mantissa as f32 * 5.9604645e-8).to_bits(),
        0x1F => 0x7F80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// A literal the MIL parser reads back exactly.
fn hex(value: f32) -> String {
    if value == 0.0 {
        return "0x0p+0".to_string();
    }
    assert!(value.is_finite(), "Constant {value}");
    let bits = value.to_bits();
    let sign = if bits >> 31 == 1 { "-" } else { "" };
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    assert!(exponent != 0, "Subnormal constant {value}");
    format!("{sign}0x1.{:06x}p{}", mantissa << 1, exponent - 127)
}

fn dims(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    dims.join(", ")
}

/// Where the blob file of a program is, in its directory.
pub(super) const WEIGHTS: &str = "weights/weight.bin";

/// A function in the making, named `main`, with its constants written out
/// as they come: none stay in memory, which programs of large models would
/// not fit in.
pub(super) struct Builder<W> {
    params: Vec<String>,
    body: String,
    outputs: Vec<String>,
    /// MIL blob storage: a header, then per blob a record pointing at its
    /// data, all 64-byte aligned.
    blobs: W,
    /// Bytes of blob storage so far.
    size: u64,
    /// Blobs so far.
    tensors: u32,
    count: usize,
}

impl<W: io::Write> Builder<W> {
    /// A builder whose blob storage says it holds `tensors` blobs: as many
    /// as are to come.
    pub fn new(blobs: W, tensors: u32) -> Self {
        let mut builder = Self {
            params: Vec::new(),
            body: String::new(),
            outputs: Vec::new(),
            blobs,
            size: 0,
            tensors: 0,
            count: 0,
        };
        let mut header = [0; 64];
        header[0..4].copy_from_slice(&tensors.to_le_bytes());
        header[4..8].copy_from_slice(&2u32.to_le_bytes());
        builder.write(&header);
        builder
    }

    fn write(&mut self, bytes: &[u8]) {
        self.blobs.write_all(bytes).unwrap();
        self.size += bytes.len() as u64;
    }

    /// Bytes of the blob storage.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Blobs in the storage.
    pub fn tensors(&self) -> u32 {
        self.tensors
    }

    fn name(&mut self) -> String {
        self.count += 1;
        format!("v{}", self.count)
    }

    fn statement(&mut self, ty: &str, name: &str, expression: &str) {
        writeln!(
            self.body,
            "        {ty} {name} = {expression}[name = string(\"{name}\")];"
        )
        .unwrap();
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) {
        (self.params).push(format!("tensor<fp16, [{}]> {name}", dims(shape)));
    }

    pub fn output(&mut self, name: &str) {
        self.outputs.push(name.to_string());
    }

    /// An operation with a result of `shape`.
    pub fn op(&mut self, shape: &[usize], expression: &str) -> String {
        let name = self.name();
        let ty = format!("tensor<fp16, [{}]>", dims(shape));
        self.statement(&ty, &name, expression);
        name
    }

    /// A tensor of constants, stored in the blob file.
    pub fn tensor(&mut self, shape: &[usize], values: impl Iterator<Item = f32>) -> String {
        const FLOAT16: u32 = 1;
        let record = self.size;
        let start = record + 64;
        let size = shape.iter().product::<usize>() as u64 * 2;
        let mut header = [0; 64];
        header[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        header[4..8].copy_from_slice(&FLOAT16.to_le_bytes());
        header[8..16].copy_from_slice(&size.to_le_bytes());
        header[16..24].copy_from_slice(&start.to_le_bytes());
        self.write(&header);
        let mut chunk = Vec::with_capacity(1 << 16);
        for value in values {
            chunk.extend(f16_bits(value).to_le_bytes());
            if chunk.len() == chunk.capacity() {
                self.write(&chunk);
                chunk.clear();
            }
        }
        self.write(&chunk);
        assert_eq!(self.size - start, size, "Values of a tensor of {shape:?}");
        let padding = self.size.next_multiple_of(64) - self.size;
        self.write(&vec![0; padding as usize]);
        self.tensors += 1;

        let ty = format!("tensor<fp16, [{}]>", dims(shape));
        let value = format!(
            "{ty}(BLOBFILE(path = string(\"@model_path/{}\"), offset = uint64({record})))",
            WEIGHTS
        );
        self.constant(&ty, value)
    }

    fn constant(&mut self, ty: &str, value: String) -> String {
        let name = self.name();
        // Constants take their value as an attribute, next to the name.
        writeln!(
            self.body,
            "        {ty} {name} = const()[name = string(\"{name}\"), val = {value}];"
        )
        .unwrap();
        name
    }

    pub fn scalar(&mut self, value: f32) -> String {
        self.constant("fp16", format!("fp16({})", hex(value)))
    }

    pub fn int(&mut self, value: i32) -> String {
        self.constant("int32", format!("int32({value})"))
    }

    pub fn ints(&mut self, values: &[i64]) -> String {
        let ty = format!("tensor<int32, [{}]>", values.len());
        let list: Vec<String> = values.iter().map(|v| v.to_string()).collect();
        self.constant(&ty.clone(), format!("{ty}([{}])", list.join(", ")))
    }

    pub fn boolean(&mut self, value: bool) -> String {
        self.constant("bool", format!("bool({value})"))
    }

    /// The program's text, and where its constants went.
    pub fn finish(self) -> (String, W) {
        let mut text = String::new();
        text.push_str("program(1.3)\n");
        text.push_str(
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, \
             {\"coremlc-version\", \"3505.4.1\"}})]\n{\n",
        );
        writeln!(text, "    func main<ios18>({}) {{", self.params.join(", ")).unwrap();
        text.push_str(&self.body);
        writeln!(text, "    }} -> ({});\n}}", self.outputs.join(", ")).unwrap();
        (text, self.blobs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip() {
        for value in [
            0.0,
            -0.0,
            1.0,
            -2.5,
            65504.0,
            6.1035156e-5,
            5.9604645e-8,
            0.1,
        ] {
            let back = f16_to_f32(f16_bits(value));
            assert!(
                (back - value).abs() <= value.abs() * 1e-3,
                "{value} -> {back}"
            );
        }
        assert_eq!(f16_bits(1e6), 0x7BFF);
        assert_eq!(f16_bits(-1e6), 0xFBFF);
        assert_eq!(f16_bits(1e-9), 0);
        assert_eq!(f16_to_f32(0x0001), 5.9604645e-8);
        assert_eq!(f16_to_f32(0x8001), -5.9604645e-8);
        // Ties to even, between 1 and the next fp16.
        assert_eq!(f16_bits(1.0 + 0.5 / 1024.0), 0x3C00);
        assert_eq!(f16_bits(1.0 + 1.5 / 1024.0), 0x3C02);
    }

    #[test]
    fn hex_literals() {
        assert_eq!(hex(0.125), "0x1.000000p-3");
        assert_eq!(hex(-1.5), "-0x1.800000p0");
    }
}
