//! Weights from safetensors files, read a tensor at a time and converted
//! to the types of a graph's parameters.
//!
//! A matrix of `int8` is its integers, `I8` under its name, and the scales
//! of its rows, `F32` under its name with `.scales`. A matrix of 4 bits is
//! its indices, `U8` under its name with half the columns, the scales
//! likewise, and its palette, `BF16` under its name with `.palette`.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, Read as _, Seek as _, SeekFrom, Write as _},
    path::Path,
};

use npu::{Bf16, DType, F16, Graph, Op, P4_PALETTE, Session, TensorType};
use serde_json::Value;

struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    file: usize,
    start: u64,
    end: u64,
}

impl Tensor {
    /// The tensor that `info` of a header tells of, in a file of data from
    /// byte `data`, if its bytes are those of its shape.
    fn new(info: &Value, file: usize, data: u64) -> Option<Self> {
        let dtype = info["dtype"].as_str()?;
        let shape = (info["shape"].as_array()?.iter())
            .map(|d| Some(d.as_u64()? as usize))
            .collect::<Option<Vec<_>>>()?;
        let range = &info["data_offsets"];
        let [start, end] = [0, 1].map(|i| range[i].as_u64()?.checked_add(data));
        let (start, end) = (start?, end?);
        // Of the types read here: others go as they are.
        let size = match dtype {
            "F32" => 4,
            "BF16" | "F16" => 2,
            "I8" | "U8" => 1,
            _ => 0,
        };
        let bytes = (shape.iter()).try_fold(size, |n: u64, &d| n.checked_mul(d as u64))?;
        let whole = end.checked_sub(start)? == bytes || size == 0;
        whole.then(|| Self {
            dtype: dtype.to_string(),
            shape,
            file,
            start,
            end,
        })
    }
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
            let length = file.metadata().map_err(|e| e.to_string())?.len();
            let data = (size.checked_add(8).filter(|&data| data <= length))
                .ok_or_else(|| format!("{path:?}: a header of {size} bytes, past its end"))?;
            let mut header = vec![0; size as usize];
            file.read_exact(&mut header).map_err(|e| e.to_string())?;
            let header: Value = serde_json::from_slice(&header).map_err(|e| e.to_string())?;
            let header = header
                .as_object()
                .ok_or_else(|| format!("{path:?}: a header of no tensors"))?;
            for (name, info) in header {
                if name == "__metadata__" {
                    continue;
                }
                let tensor = Tensor::new(info, weights.files.len(), data)
                    .filter(|t| t.end <= length)
                    .ok_or_else(|| format!("{path:?}: {name} is malformed: {info}"))?;
                weights.tensors.insert(name.clone(), tensor);
            }
            weights.files.push(file);
        }
        Ok(weights)
    }

    /// Whether tensor `name` is the indices of a matrix rounded to 4 bits.
    pub fn rounded(&self, name: &str) -> bool {
        self.tensors.get(name).is_some_and(|t| t.dtype == "U8")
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
        if integers && scales.len() != count / columns {
            return Err(format!("{name}: {} scales of its rows", scales.len()));
        }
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
                _ => values.extend(
                    (bytes.as_chunks::<2>().0.iter()).map(|&b| F16(u16::from_le_bytes(b)).to_f32()),
                ),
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
        let mut seen = HashSet::new();
        let mut parameters: Vec<(String, TensorType)> = Vec::new();
        for entry in 0..session.entry_count() {
            for node in session.graph_of(entry).nodes() {
                if let Op::Parameter { ref name } = node.op
                    && seen.insert(name.clone())
                {
                    parameters.push((name.clone(), node.ty.clone()));
                }
            }
        }
        for (name, ty) in parameters {
            let Some(tensor) = source(&name) else {
                continue;
            };
            let shape = (self.tensors.get(&tensor).map(|t| t.shape.clone()))
                .ok_or_else(|| format!("no tensor '{tensor}'"))?;
            // Indices of 4 bits come two to a byte.
            let stored = match ty.dtype {
                DType::P4 => ty.num_elements() / 2,
                _ => ty.num_elements(),
            };
            if shape.iter().product::<usize>() != stored {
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
                    // The palette, the scales of all rows, then their indices.
                    DType::P4 => {
                        if self.tensors[&tensor].dtype != "U8" {
                            return Err(format!("{name}: not rounded to 4 bits yet"));
                        }
                        let mut bytes = vec![0; ty.size()];
                        let (palette, rest) = bytes.split_at_mut(2 * P4_PALETTE);
                        let (scales, indices) = rest.split_at_mut(rest.len() - stored);
                        self.raw(&format!("{tensor}.palette"), palette)?;
                        self.raw(&format!("{tensor}.scales"), scales)?;
                        self.raw(&tensor, indices)?;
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
                DType::Q4 | DType::P4 => return Err(format!("{name}: 4-bit weights")),
                DType::U32 => return Err(format!("{name}: integer weights")),
            }
        }
        Ok(())
    }

    /// Writes the tensors that parameters of `graphs` take into the
    /// safetensors file `path`, each in the type of its parameter, so that
    /// loading converts nothing, and the tensors of `read` as they are.
    /// Those of 4 bits are the ones of `rounded`, by name, or stay as they
    /// are.
    fn save(
        &mut self,
        graphs: &[&Graph],
        read: &[&str],
        rounded: &HashMap<String, Vec<u8>>,
        path: &Path,
    ) -> Result<(), String> {
        let mut types = HashMap::new();
        for node in graphs.iter().flat_map(|graph| graph.nodes()) {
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
        let (mut written, mut with_integers) = (HashSet::new(), HashSet::new());
        for name in names {
            if written.contains(&name) {
                continue;
            }
            let tensor = &self.tensors[&name];
            let (shape, count) = (tensor.shape.clone(), tensor.shape.iter().product::<usize>());
            let rows = count / shape.last().copied().unwrap_or(1).max(1);
            let ty = types.get(&name).copied();
            match ty {
                Some(DType::Q8) if shape.len() == 2 => {
                    entries.push((name.clone(), "I8".into(), shape, count, Some(DType::Q8)));
                    let scales = format!("{name}.scales");
                    entries.push((scales.clone(), "F32".into(), vec![rows], rows * 4, None));
                    written.insert(scales.clone());
                    with_integers.insert(scales);
                }
                Some(DType::Q8) => return Err(format!("{name}: int8 of {shape:?}")),
                Some(DType::P4) if shape.len() == 2 => {
                    let parts = [format!("{name}.scales"), format!("{name}.palette")];
                    let raw = |name: &String| {
                        let tensor =
                            (self.tensors.get(name)).ok_or(format!("no tensor '{name}'"))?;
                        let bytes = (tensor.end - tensor.start) as usize;
                        let (dtype, shape) = (tensor.dtype.clone(), tensor.shape.clone());
                        Ok::<_, String>((name.clone(), dtype, shape, bytes, None))
                    };
                    match rounded.contains_key(&name) {
                        true => {
                            let indices = vec![rows, count / rows / 2];
                            let [scales, palette] = parts.clone();
                            let palette_shape = vec![P4_PALETTE];
                            entries.push((name.clone(), "U8".into(), indices, count / 2, ty));
                            entries.push((scales, "F32".into(), vec![rows], rows * 4, None));
                            entries.push((palette, "BF16".into(), palette_shape, 32, None));
                            with_integers.extend(parts.clone());
                        }
                        false if tensor.dtype == "U8" => {
                            entries.push(raw(&name)?);
                            entries.push(raw(&parts[0])?);
                            entries.push(raw(&parts[1])?);
                        }
                        false => return Err(format!("{name}: not rounded to 4 bits yet")),
                    }
                    written.extend(parts);
                }
                Some(DType::Q4 | DType::P4) => return Err(format!("{name}: 4-bit weights")),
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
            if with_integers.contains(&name) {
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
                // As the tensor has them: the palette, the scales, then the
                // indices, which go first.
                Some(DType::P4) => {
                    let (palette, rest) = rounded[&name].split_at(2 * P4_PALETTE);
                    let (scales, indices) = rest.split_at(rest.len() - bytes);
                    write(indices);
                    write(scales);
                    write(palette);
                }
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

/// The graphs of the entries of `session`.
pub fn graphs(session: &Session) -> Vec<&Graph> {
    (0..session.entry_count())
        .map(|entry| session.graph_of(entry))
        .collect()
}

/// Writes the model of `from` into `to`: the weights that parameters of
/// `graphs` take, each in the type of its parameter, so that loading
/// converts nothing; those of `read` as they are; and its other files.
/// Weights of 4 bits are the ones of `rounded`, by name. Not onto itself,
/// whose files it reads as it writes.
pub fn convert(
    from: &Path,
    to: &Path,
    graphs: &[&Graph],
    read: &[&str],
    rounded: &HashMap<String, Vec<u8>>,
) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| format!("{to:?}: {e}"))?;
    let real = |path: &Path| path.canonicalize().map_err(|e| format!("{path:?}: {e}"));
    if real(from)? == real(to)? {
        return Err(format!("{to:?} is the model itself"));
    }
    for entry in std::fs::read_dir(from).map_err(|e| format!("{from:?}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_file() && path.extension().is_none_or(|e| e != "safetensors") {
            let target = to.join(path.file_name().unwrap());
            std::fs::copy(&path, &target).map_err(|e| format!("{target:?}: {e}"))?;
        }
    }
    Weights::open(from)?.save(graphs, read, rounded, &to.join("model.safetensors"))
}
