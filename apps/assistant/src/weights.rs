//! Weights from safetensors files, read a tensor at a time and converted
//! to the types of a graph's parameters.

use std::{
    collections::HashMap,
    fs::File,
    io::{Read as _, Seek as _, SeekFrom},
    path::Path,
};

use npu::{Bf16, DType, Op, Session, TensorType};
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
        let tensor = (self.tensors.get(name)).ok_or_else(|| format!("no tensor '{name}'"))?;
        let file = &mut self.files[tensor.file];
        let mut bytes = vec![0; (tensor.end - tensor.start) as usize];
        file.seek(SeekFrom::Start(tensor.start))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| format!("{name}: {e}"))?;
        let values = match tensor.dtype.as_str() {
            "F32" => (bytes.as_chunks::<4>().0.iter())
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            "BF16" => (bytes.as_chunks::<2>().0.iter())
                .map(|&b| Bf16(u16::from_le_bytes(b)).to_f32())
                .collect(),
            "F16" => (bytes.as_chunks::<2>().0.iter())
                .map(|&b| f16(u16::from_le_bytes(b)))
                .collect(),
            dtype => return Err(format!("{name}: {dtype} weights")),
        };
        Ok((values, tensor.shape.clone()))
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
                DType::Q8 => {
                    let columns = *ty.shape.last().unwrap();
                    session.set_bytes(&name, &npu::quantize_q8(&values, columns));
                }
                DType::U32 => return Err(format!("{name}: integer weights")),
            }
        }
        Ok(())
    }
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
