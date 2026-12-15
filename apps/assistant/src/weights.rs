//! Weights from safetensors files, read a tensor at a time and converted
//! to the types of a graph's parameters.
//!
//! A matrix of `int8` is its integers, `I8` under its name, and the scales
//! of its rows, `F32` under its name with `.scales`.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, Read as _, Seek as _, SeekFrom, Write as _},
    path::Path,
};

use npu::{Bf16, DType, F16, Op, Session, TensorType};
use serde_json::Value;

struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    file: usize,
    start: u64,
    end: u64,
}

/// The tensors of one or more safetensors files.
pub struct Weights {
    files: Vec<File>,
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    /// Every `*.safetensors` file of `dir`.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut paths: Vec<_> = (std::fs::read_dir(dir).map_err(|e| format!("{dir:?}: {e}"))?)
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        let mut weights = Self {
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        for path in paths {
            let mut file = File::open(&path).map_err(|e| format!("{path:?}: {e}"))?;
            let mut size = [0; 8];
            file.read_exact(&mut size).map_err(|e| e.to_string())?;
            let size = u64::from_le_bytes(size);
            let mut header = vec![0; size as usize];
            file.read_exact(&mut header).map_err(|e| e.to_string())?;
            let header: Value = serde_json::from_slice(&header).map_err(|e| e.to_string())?;
            for (name, info) in header.as_object().unwrap() {
                if name == "__metadata__" {
                    continue;
                }
                let range = &info["data_offsets"];
                let tensor = Tensor {
                    dtype: info["dtype"].as_str().unwrap().to_string(),
                    shape: (info["shape"].as_array().unwrap().iter())
                        .map(|d| d.as_u64().unwrap() as usize)
                        .collect(),
                    file: weights.files.len(),
                    start: 8 + size + range[0].as_u64().unwrap(),
                    end: 8 + size + range[1].as_u64().unwrap(),
                };
                weights.tensors.insert(name.clone(), tensor);
            }
            weights.files.push(file);
        }
        Ok(weights)
    }

    /// The values of tensor `name` as `f32`, and its shape.
    pub fn read(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let mut values = Vec::new();
        let shape = self.read_rows(name, |rows| values.extend_from_slice(rows))?;
        Ok((values, shape))
    }

    /// The values of tensor `name` as `f32`, passed to `rows` a block of
    /// whole rows at a time, so that large tensors are never all in memory
    /// as `f32`. Returns the shape.
    fn read_rows(
        &mut self,
        name: &str,
        mut rows: impl FnMut(&[f32]),
    ) -> Result<Vec<usize>, String> {
        // Of a few MB, but whole rows.
        const BLOCK: usize = 1 << 20;
        let integers = self.tensors.get(name).is_some_and(|t| t.dtype == "I8");
        let scales = match integers {
            true => self.read(&format!("{name}.scales"))?.0,
            false => Vec::new(),
        };
        let tensor = (self.tensors.get(name)).ok_or_else(|| format!("no tensor '{name}'"))?;
        let size = match tensor.dtype.as_str() {
            "F32" => 4,
            "BF16" | "F16" => 2,
            "I8" => 1,
            dtype => return Err(format!("{name}: {dtype} weights")),
        };
        let count = (tensor.end - tensor.start) as usize / size;
        let columns = tensor.shape.last().copied().unwrap_or(1).max(1);
        let block = BLOCK.next_multiple_of(columns).min(count.max(1));
        let file = &mut self.files[tensor.file];
        file.seek(SeekFrom::Start(tensor.start))
            .map_err(|e| format!("{name}: {e}"))?;
        let (mut bytes, mut values) = (Vec::new(), Vec::with_capacity(block));
        for start in (0..count).step_by(block) {
            let length = block.min(count - start);
            bytes.resize(length * size, 0);
            file.read_exact(&mut bytes)
                .map_err(|e| format!("{name}: {e}"))?;
            values.clear();
            match tensor.dtype.as_str() {
                "F32" => {
                    values.extend((bytes.as_chunks::<4>().0.iter()).map(|&b| f32::from_le_bytes(b)))
                }
                "BF16" => values.extend(
                    (bytes.as_chunks::<2>().0.iter())
                        .map(|&b| Bf16(u16::from_le_bytes(b)).to_f32()),
                ),
                "I8" => values.extend(
                    (bytes.iter().enumerate())
                        .map(|(i, &b)| b as i8 as f32 * scales[(start + i) / columns]),
                ),
                _ => values
                    .extend((bytes.as_chunks::<2>().0.iter()).map(|&b| f16(u16::from_le_bytes(b)))),
            }
            rows(&values);
        }
        Ok(tensor.shape.clone())
    }

    /// The bytes of tensor `name` as they are stored, into `bytes`.
    fn raw(&mut self, name: &str, bytes: &mut [u8]) -> Result<(), String> {
        let tensor = (self.tensors.get(name)).ok_or_else(|| format!("no tensor '{name}'"))?;
        if (tensor.end - tensor.start) as usize != bytes.len() {
            return Err(format!(
                "{name}: {} bytes, not {}",
                tensor.end - tensor.start,
                bytes.len()
            ));
        }
        let file = &mut self.files[tensor.file];
        file.seek(SeekFrom::Start(tensor.start))
            .and_then(|_| file.read_exact(bytes))
            .map_err(|e| format!("{name}: {e}"))
    }

    /// Binds every parameter of `session` whose name `source` maps to a
    /// tensor, in the parameter's type. Convolution weights `[C', C, K]`
    /// become `[C', K C]`, as [`npu::Op::Im2col`] orders windows.
    pub fn bind(
        &mut self,
        session: &mut Session,
        source: impl Fn(&str) -> Option<String>,
    ) -> Result<(), String> {
        let parameters: Vec<(String, TensorType)> = (session.graph().nodes().iter())
            .filter_map(|node| match node.op {
                Op::Parameter { ref name } => Some((name.clone(), node.ty.clone())),
                _ => None,
            })
            .collect();
        for (name, ty) in parameters {
            let Some(tensor) = source(&name) else {
                continue;
            };
            let shape = (self.tensors.get(&tensor).map(|t| t.shape.clone()))
                .ok_or_else(|| format!("no tensor '{tensor}'"))?;
            if shape.iter().product::<usize>() != ty.num_elements() {
                return Err(format!("{name}: {shape:?} for {ty}"));
            }
            if shape.len() != 3 {
                // Converted a block of rows at a time, into what the
                // session takes.
                match ty.dtype {
                    DType::F32 => {
                        let (values, _) = self.read(&tensor)?;
                        session.set(&name, &values);
                    }
                    DType::BF16 => {
                        let mut values = Vec::with_capacity(ty.num_elements());
                        self.read_rows(&tensor, |rows| {
                            values.extend(rows.iter().map(|&v| Bf16::from_f32(v)))
                        })?;
                        session.set(&name, &values);
                    }
                    DType::F16 => {
                        let mut values = Vec::with_capacity(ty.num_elements());
                        self.read_rows(&tensor, |rows| {
                            values.extend(rows.iter().map(|&v| F16::from_f32(v)))
                        })?;
                        session.set(&name, &values);
                    }
                    DType::Q8 => {
                        // The scales of all rows, then their integers.
                        let columns = *ty.shape.last().unwrap();
                        let rows = ty.num_elements() / columns;
                        let mut bytes = vec![0; rows * 4 + rows * columns];
                        let (scales, integers) = bytes.split_at_mut(rows * 4);
                        if self.tensors[&tensor].dtype == "I8" {
                            self.raw(&format!("{tensor}.scales"), scales)?;
                            self.raw(&tensor, integers)?;
                            session.set_bytes(&name, &bytes);
                            continue;
                        }
                        let mut row = 0;
                        self.read_rows(&tensor, |values| {
                            let quantized = npu::quantize_q8(values, columns);
                            let count = values.len() / columns;
                            scales[row * 4..][..count * 4].copy_from_slice(&quantized[..count * 4]);
                            integers[row * columns..][..count * columns]
                                .copy_from_slice(&quantized[count * 4..]);
                            row += count;
                        })?;
                        session.set_bytes(&name, &bytes);
                    }
                    DType::Q4 => return Err(format!("{name}: 4-bit weights")),
                    DType::U32 => return Err(format!("{name}: integer weights")),
                }
                continue;
            }
            let (mut values, shape) = self.read(&tensor)?;
            if let &[outputs, channels, kernel] = &shape[..] {
                let mut windows = vec![0.0; values.len()];
                for o in 0..outputs {
                    for c in 0..channels {
                        for k in 0..kernel {
                            windows[(o * kernel + k) * channels + c] =
                                values[(o * channels + c) * kernel + k];
                        }
                    }
                }
                values = windows;
            }
            if values.len() != ty.num_elements() {
                return Err(format!("{name}: {shape:?} for {ty}"));
            }
            match ty.dtype {
                DType::F32 => session.set(&name, &values),
                DType::BF16 => {
                    let values: Vec<Bf16> = values.iter().map(|&v| Bf16::from_f32(v)).collect();
                    session.set(&name, &values);
                }
                DType::F16 => {
                    let values: Vec<F16> = values.iter().map(|&v| F16::from_f32(v)).collect();
                    session.set(&name, &values);
                }
                DType::Q8 => {
                    let columns = *ty.shape.last().unwrap();
                    session.set_bytes(&name, &npu::quantize_q8(&values, columns));
                }
                DType::Q4 => return Err(format!("{name}: 4-bit weights")),
                DType::U32 => return Err(format!("{name}: integer weights")),
            }
        }
        Ok(())
    }

    /// Writes the tensors that parameters of `sessions` take into the
    /// safetensors file `path`, each in the type of its parameter, so that
    /// loading converts nothing, and the tensors of `read` as they are.
    fn save(&mut self, sessions: &[&Session], read: &[&str], path: &Path) -> Result<(), String> {
        let mut types = HashMap::new();
        for node in sessions.iter().flat_map(|s| s.graph().nodes()) {
            if let Op::Parameter { ref name } = node.op
                && types
                    .insert(name.clone(), node.ty.dtype)
                    .is_some_and(|d| d != node.ty.dtype)
            {
                return Err(format!("{name}: taken in two types"));
            }
        }
        let mut names: Vec<String> = (self.tensors.keys())
            .filter(|&name| types.contains_key(name) || read.contains(&name.as_str()))
            .cloned()
            .collect();
        names.sort();
        // Per tensor of the file: its name, type, shape and bytes, and the
        // tensor it comes from, with the type it is taken in.
        let mut entries = Vec::new();
        let (mut written, mut scales_of) = (HashSet::new(), HashSet::new());
        for name in names {
            if written.contains(&name) {
                continue;
            }
            let tensor = &self.tensors[&name];
            let (shape, count) = (tensor.shape.clone(), tensor.shape.iter().product::<usize>());
            let rows = count / shape.last().copied().unwrap_or(1).max(1);
            match types.get(&name).copied() {
                Some(DType::Q8) if shape.len() == 2 => {
                    entries.push((name.clone(), "I8".into(), shape, count, Some(DType::Q8)));
                    let scales = format!("{name}.scales");
                    entries.push((scales.clone(), "F32".into(), vec![rows], rows * 4, None));
                    written.insert(scales.clone());
                    scales_of.insert(scales);
                }
                Some(DType::Q8) => return Err(format!("{name}: int8 of {shape:?}")),
                Some(DType::Q4) => return Err(format!("{name}: 4-bit weights")),
                Some(DType::BF16) => entries.push((
                    name.clone(),
                    "BF16".into(),
                    shape,
                    count * 2,
                    Some(DType::BF16),
                )),
                Some(DType::F16) => entries.push((
                    name.clone(),
                    "F16".into(),
                    shape,
                    count * 2,
                    Some(DType::F16),
                )),
                Some(DType::F32) => entries.push((
                    name.clone(),
                    "F32".into(),
                    shape,
                    count * 4,
                    Some(DType::F32),
                )),
                Some(DType::U32) | None => {
                    let bytes = (tensor.end - tensor.start) as usize;
                    entries.push((name.clone(), tensor.dtype.clone(), shape, bytes, None));
                }
            }
            written.insert(name);
        }
        let mut header = serde_json::Map::new();
        let mut offset = 0;
        for &(ref name, ref dtype, ref shape, bytes, _) in &entries {
            let range = [offset, offset + bytes];
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": range}),
            );
            offset += bytes;
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).map_err(|e| e.to_string())?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let error = |e: io::Error| format!("{path:?}: {e}");
        let mut file = io::BufWriter::new(File::create(path).map_err(error)?);
        file.write_all(&(header.len() as u64).to_le_bytes())
            .map_err(error)?;
        file.write_all(&header).map_err(error)?;
        for (name, _, shape, bytes, ty) in entries {
            if scales_of.contains(&name) {
                // Written with their integers.
                continue;
            }
            let columns = shape.last().copied().unwrap_or(1).max(1);
            let mut failed = None;
            let mut write = |data: &[u8]| {
                if let Err(e) = file.write_all(data) {
                    failed.get_or_insert(error(e));
                }
            };
            match ty {
                Some(DType::Q4) => return Err(format!("{name}: 4-bit weights")),
                Some(DType::Q8) => {
                    let mut scales = Vec::new();
                    self.read_rows(&name, |values| {
                        let quantized = npu::quantize_q8(values, columns);
                        let (block, integers) = quantized.split_at(values.len() / columns * 4);
                        scales.extend_from_slice(block);
                        write(integers);
                    })?;
                    write(&scales);
                }
                Some(DType::BF16) => {
                    self.read_rows(&name, |values| {
                        let values: Vec<u8> = (values.iter())
                            .flat_map(|&v| Bf16::from_f32(v).0.to_le_bytes())
                            .collect();
                        write(&values);
                    })?;
                }
                Some(DType::F16) => {
                    self.read_rows(&name, |values| {
                        let values: Vec<u8> = (values.iter())
                            .flat_map(|&v| F16::from_f32(v).0.to_le_bytes())
                            .collect();
                        write(&values);
                    })?;
                }
                Some(DType::F32) => {
                    self.read_rows(&name, |values| {
                        let values: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                        write(&values);
                    })?;
                }
                Some(DType::U32) | None => {
                    let mut data = vec![0; bytes];
                    self.raw(&name, &mut data)?;
                    write(&data);
                }
            }
            if let Some(failed) = failed {
                return Err(failed);
            }
        }
        file.into_inner().map_err(|e| error(e.into_error()))?;
        Ok(())
    }
}

/// Writes the model of `from` into `to`: the weights that parameters of
/// `sessions` take, each in the type of its parameter, so that loading
/// converts nothing; those of `read` as they are; and its other files.
pub fn convert(from: &Path, to: &Path, sessions: &[&Session], read: &[&str]) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| format!("{to:?}: {e}"))?;
    for entry in std::fs::read_dir(from).map_err(|e| format!("{from:?}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_file() && path.extension().is_none_or(|e| e != "safetensors") {
            let target = to.join(path.file_name().unwrap());
            std::fs::copy(&path, &target).map_err(|e| format!("{target:?}: {e}"))?;
        }
    }
    Weights::open(from)?.save(sessions, read, &to.join("model.safetensors"))
}

fn f16(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((h >> 10) & 0x1f) as i32;
    let mantissa = (h & 0x3ff) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}
