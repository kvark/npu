//! SmolLM2 text generation, with the model expressed in the npu IR.
//!
//! Usage: smollm2 [--cpu] [--int8] <model-dir> [prompt] [max-tokens]
//!
//! The directory holds `config.json`, `tokenizer.json` and
//! `model.safetensors` of a SmolLM2 model from Hugging Face, such as
//! `HuggingFaceTB/SmolLM2-135M`. With `--int8`, matrices are quantized to
//! `int8` with a scale per row.

mod tokenizer;

use std::{io::Write as _, path::Path, time::Instant};

use npu::{Bf16, DType, Graph, Op, Session, TensorType, Unary};
use serde_json::Value;

/// Longest sequence the KV cache holds.
const CONTEXT: usize = 1024;

struct Config {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    vocab: usize,
    eps: f32,
    rope_theta: f32,
    tied_embeddings: bool,
    eos: u32,
}

impl Config {
    fn load(path: &Path) -> Self {
        let json: Value =
            serde_json::from_slice(&std::fs::read(path).expect("config")).expect("config JSON");
        let int = |key: &str| json[key].as_u64().unwrap_or_else(|| panic!("{key}")) as usize;
        Self {
            hidden: int("hidden_size"),
            intermediate: int("intermediate_size"),
            layers: int("num_hidden_layers"),
            heads: int("num_attention_heads"),
            kv_heads: int("num_key_value_heads"),
            vocab: int("vocab_size"),
            eps: json["rms_norm_eps"].as_f64().unwrap() as f32,
            rope_theta: json["rope_theta"].as_f64().unwrap() as f32,
            tied_embeddings: json["tie_word_embeddings"].as_bool().unwrap_or(false),
            eos: int("eos_token_id") as u32,
        }
    }
}

/// The Llama architecture, for `tokens` new tokens per run, its matrices
/// of `matrices` type.
fn build(c: &Config, tokens: usize, matrices: DType) -> Graph {
    let mut g = Graph::new();
    let head_dim = c.hidden / c.heads;
    let weight = |g: &mut Graph, name: &str, shape: &[usize]| {
        let dtype = [DType::BF16, matrices][(shape.len() == 2) as usize];
        g.parameter(name, TensorType::new(shape, dtype))
    };
    let ids = g.input("tokens", TensorType::new(&[tokens], DType::U32));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let embed = weight(&mut g, "model.embed_tokens.weight", &[c.vocab, c.hidden]);
    let mut x = g.gather(embed, ids);
    for layer in 0..c.layers {
        let p = format!("model.layers.{layer}.");
        let linear = |g: &mut Graph, x, name: &str, outputs: usize, inputs: usize| {
            let w = weight(g, &format!("{p}{name}.weight"), &[outputs, inputs]);
            g.matmul_bt(x, w)
        };
        let kv_dim = c.kv_heads * head_dim;
        let norm_weight = weight(&mut g, &format!("{p}input_layernorm.weight"), &[c.hidden]);
        let h = g.rms_norm(x, norm_weight, c.eps);
        let q = linear(&mut g, h, "self_attn.q_proj", c.hidden, c.hidden);
        let k = linear(&mut g, h, "self_attn.k_proj", kv_dim, c.hidden);
        let v = linear(&mut g, h, "self_attn.v_proj", kv_dim, c.hidden);
        let q = g.reshape(q, &[tokens, c.heads, head_dim]);
        let k = g.reshape(k, &[tokens, c.kv_heads, head_dim]);
        let v = g.reshape(v, &[tokens, c.kv_heads, head_dim]);
        let q = g.rope(q, pos, c.rope_theta);
        let k = g.rope(k, pos, c.rope_theta);
        let cache_ty = TensorType::f32(&[CONTEXT, c.kv_heads, head_dim]);
        let k_cache = g.state(&format!("{p}k_cache"), cache_ty.clone());
        let v_cache = g.state(&format!("{p}v_cache"), cache_ty);
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        let a = g.attention(q, k, v, Some(pos));
        let a = g.reshape(a, &[tokens, c.hidden]);
        let o = linear(&mut g, a, "self_attn.o_proj", c.hidden, c.hidden);
        x = g.add(x, o);

        let norm_weight = weight(
            &mut g,
            &format!("{p}post_attention_layernorm.weight"),
            &[c.hidden],
        );
        let h = g.rms_norm(x, norm_weight, c.eps);
        let gate = linear(&mut g, h, "mlp.gate_proj", c.intermediate, c.hidden);
        let up = linear(&mut g, h, "mlp.up_proj", c.intermediate, c.hidden);
        let gate = g.unary(Unary::Silu, gate);
        let h = g.mul(gate, up);
        let down = linear(&mut g, h, "mlp.down_proj", c.hidden, c.intermediate);
        x = g.add(x, down);
    }
    let norm_weight = weight(&mut g, "model.norm.weight", &[c.hidden]);
    let x = g.rms_norm(x, norm_weight, c.eps);
    let head = if c.tied_embeddings {
        embed
    } else {
        weight(&mut g, "lm_head.weight", &[c.vocab, c.hidden])
    };
    let logits = g.matmul_bt(x, head);
    g.set_outputs(&[logits]);
    g
}

/// Binds every parameter of the session from a safetensors file of `bf16`
/// ones, quantizing those it takes as `int8`.
fn load_weights(session: &mut Session, path: &Path) {
    let data = std::fs::read(path).expect("weights");
    let header_size = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&data[8..8 + header_size]).expect("header");
    let parameters: Vec<(String, TensorType)> = (session.graph().nodes().iter())
        .filter_map(|node| match node.op {
            Op::Parameter { ref name } => Some((name.clone(), node.ty.clone())),
            _ => None,
        })
        .collect();
    for (name, ty) in parameters {
        let info = &header[&name];
        assert_eq!(info["dtype"], "BF16", "{name}");
        let range = &info["data_offsets"];
        let start = 8 + header_size + range[0].as_u64().unwrap() as usize;
        let end = 8 + header_size + range[1].as_u64().unwrap() as usize;
        let bytes = &data[start..end];
        match ty.dtype {
            DType::Q8 => {
                let values: Vec<f32> = (bytes.as_chunks::<2>().0.iter())
                    .map(|&pair| Bf16(u16::from_le_bytes(pair)).to_f32())
                    .collect();
                session.set_bytes(&name, &npu::quantize_q8(&values, ty.shape[1]));
            }
            _ => session.set_bytes(&name, bytes),
        }
    }
}

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| all.iter().any(|a| a == name);
    let (cpu, int8) = (flag("--cpu"), flag("--int8"));
    let mut args = all.iter().filter(|a| !a.starts_with("--")).cloned();
    let Some(dir) = args.next() else {
        eprintln!("Usage: smollm2 [--cpu] [--int8] <model-dir> [prompt] [max-tokens]");
        std::process::exit(2);
    };
    let dir = Path::new(&dir);
    let prompt = args
        .next()
        .unwrap_or("The capital of France is".to_string());
    let max_tokens: usize = args.next().map_or(32, |n| n.parse().expect("max-tokens"));

    let config = Config::load(&dir.join("config.json"));
    let tokenizer = tokenizer::Tokenizer::load(&dir.join("tokenizer.json"));
    let graph = build(&config, 1, if int8 { DType::Q8 } else { DType::BF16 });
    let mut session = match cpu {
        true => Session::new_cpu(graph),
        false => Session::new(graph),
    };
    match session.has_npu() {
        true => {
            // Alike operations on the CPU, counted.
            let mut alike = Vec::<(String, usize)>::new();
            for (id, why) in session.cpu_operations() {
                let node = session.graph().node(id);
                let line = format!("{:?} {:?}: {why}", node.op, node.ty.shape);
                match alike.iter_mut().find(|(l, _)| *l == line) {
                    Some((_, count)) => *count += 1,
                    None => alike.push((line, 1)),
                }
            }
            let count: usize = alike.iter().map(|&(_, count)| count).sum();
            eprintln!("Running on the NPU, {count} operations on the CPU");
            for (line, count) in alike {
                eprintln!("  {count} x {line}");
            }
        }
        false => eprintln!("Running on the CPU"),
    }
    load_weights(&mut session, &dir.join("model.safetensors"));

    let prompt_ids = tokenizer.encode(&prompt);
    print!("{prompt}");
    std::io::stdout().flush().unwrap();
    let start = Instant::now();
    let mut generation_start = start;
    let (mut token, mut generated) = (prompt_ids[0], 0);
    let mut pending = Vec::new(); // bytes of an incomplete character
    for pos in 0..(prompt_ids.len() + max_tokens - 1).min(CONTEXT) {
        session.set("tokens", &[token]);
        session.set("pos", &[pos as u32]);
        session.run();
        if let Some(&next) = prompt_ids.get(pos + 1) {
            token = next;
            continue;
        }
        if generated == 0 {
            generation_start = Instant::now();
        }
        let logits = session.output::<f32>(0);
        token = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32;
        if token == config.eos {
            break;
        }
        generated += 1;
        pending.extend(tokenizer.decode(token));
        let valid = match std::str::from_utf8(&pending) {
            Ok(text) => text.len(),
            Err(e) => e.valid_up_to(),
        };
        print!("{}", std::str::from_utf8(&pending[..valid]).unwrap());
        std::io::stdout().flush().unwrap();
        pending.drain(..valid);
    }
    let elapsed = generation_start.elapsed();
    println!(
        "\n\n{} prompt tokens in {:.2?}, {generated} generated at {:.1} tokens/s",
        prompt_ids.len(),
        generation_start - start,
        generated as f64 / elapsed.as_secs_f64()
    );
}
