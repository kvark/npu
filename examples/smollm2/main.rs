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

use npu::{Bf16, DType, Graph, Op, Session, SessionDesc, TensorType, Unary};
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
/// of `matrices` type. Outputs the logits of the last token, then the
/// caches.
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
    let mut caches = Vec::new();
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
        caches.extend([k, v]);
        let a = g.attention(q, k, v, pos);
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
    let x = g.slice(x, 0, tokens - 1, 1);
    let norm_weight = weight(&mut g, "model.norm.weight", &[c.hidden]);
    let x = g.rms_norm(x, norm_weight, c.eps);
    let head = if c.tied_embeddings {
        embed
    } else {
        weight(&mut g, "lm_head.weight", &[c.vocab, c.hidden])
    };
    let logits = g.matmul_bt(x, head);
    g.set_outputs(&[&[logits][..], &caches].concat());
    g
}

/// A session of `graph` with the model's weights, on the CPU or wherever it
/// runs best.
fn session(graph: Graph, desc: &SessionDesc, weights: &Path) -> Session {
    let mut session = Session::with_desc(graph, desc);
    load_weights(&mut session, weights);
    session
}

/// Cycles of the NPU's cores in each phase since `before`, if they counted
/// them: millions, the mean over cores and the most.
fn report(what: &str, session: &Session, before: &[(String, Vec<u64>)]) {
    let after = session.timing();
    if after.is_empty() {
        return;
    }
    eprintln!("{what}: Mcycles of the NPU's cores, mean and most");
    for ((name, cycles), (_, earlier)) in after.iter().zip(before) {
        let deltas: Vec<f64> = (cycles.iter().zip(earlier))
            .map(|(c, e)| (c - e) as f64 * 1e-6)
            .collect();
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        let most = deltas.iter().cloned().fold(0.0, f64::max);
        if most > 0.0 {
            eprintln!("  {name:20} {mean:8.3} {most:8.3}");
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap() as u32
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
    let desc = SessionDesc {
        npu: !cpu,
        timing: flag("--timing"),
        bf16_activations: flag("--bf16-activations"),
        ..SessionDesc::default()
    };
    let mut args = all.iter().filter(|a| !a.starts_with("--")).cloned();
    let Some(dir) = args.next() else {
        eprintln!("Usage: smollm2 [--cpu] [--int8] [--timing] <model-dir> [prompt] [max-tokens]");
        std::process::exit(2);
    };
    let dir = Path::new(&dir);
    let prompt = args
        .next()
        .unwrap_or("The capital of France is".to_string());
    let max_tokens: usize = args.next().map_or(32, |n| n.parse().expect("max-tokens"));

    let config = Config::load(&dir.join("config.json"));
    let tokenizer = tokenizer::Tokenizer::load(&dir.join("tokenizer.json"));
    let matrices = if int8 { DType::Q8 } else { DType::BF16 };
    let weights = dir.join("model.safetensors");
    let prompt_ids = tokenizer.encode(&prompt);
    let prompt_ids = &prompt_ids[..prompt_ids.len().min(CONTEXT - 1)];

    // The prompt in one run, then a token at a time, with the caches it
    // filled. Sessions take the whole NPU, one at a time.
    let mut prefill = session(build(&config, prompt_ids.len(), matrices), &desc, &weights);
    describe(&prefill);
    let start = Instant::now();
    prefill.set("tokens", prompt_ids);
    prefill.set("pos", &[0u32]);
    let before = prefill.timing();
    prefill.run();
    let prompt_time = start.elapsed();
    report("Prompt", &prefill, &before);
    let mut token = argmax(prefill.output(0));
    let caches: Vec<Vec<f32>> = (1..prefill.graph().outputs().len())
        .map(|i| prefill.output::<f32>(i).to_vec())
        .collect();
    drop(prefill);
    let mut decode = session(build(&config, 1, matrices), &desc, &weights);
    for (i, cache) in caches.iter().enumerate() {
        let name = format!("model.layers.{}.{}_cache", i / 2, ["k", "v"][i % 2]);
        decode.set(&name, cache);
    }

    print!("{prompt}");
    let before = decode.timing();
    let start = Instant::now();
    let (mut runs, mut pending) = (0, Vec::new()); // bytes of an incomplete character
    for pos in prompt_ids.len()..CONTEXT {
        pending.extend(tokenizer.decode(token));
        let valid = match std::str::from_utf8(&pending) {
            Ok(text) => text.len(),
            Err(e) => e.valid_up_to(),
        };
        print!("{}", std::str::from_utf8(&pending[..valid]).unwrap());
        std::io::stdout().flush().unwrap();
        pending.drain(..valid);
        if runs + 1 == max_tokens {
            break;
        }
        decode.set("tokens", &[token]);
        decode.set("pos", &[pos as u32]);
        decode.run();
        runs += 1;
        token = argmax(decode.output(0));
        if token == config.eos {
            break;
        }
    }
    println!(
        "\n\n{} prompt tokens in {prompt_time:.2?}, {} generated at {:.1} tokens/s",
        prompt_ids.len(),
        runs + 1,
        runs as f64 / start.elapsed().as_secs_f64()
    );
    report("Decode", &decode, &before);
}

/// Where a session runs, and alike operations it leaves to the CPU,
/// counted.
fn describe(session: &Session) {
    if !session.has_npu() {
        eprintln!("Running on the CPU");
        return;
    }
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
