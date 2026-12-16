//! SmolLM2 text generation, with the model expressed in the npu IR.
//!
//! Usage: smollm2 [--cpu] [--int8] <model-dir> [prompt] [max-tokens]
//!
//! The directory holds `config.json`, `tokenizer.json` and
//! `model.safetensors` of a SmolLM2 model from Hugging Face, such as
//! `HuggingFaceTB/SmolLM2-135M`. With `--int8`, matrices are quantized to
//! `int8` with a scale per row.

mod tokenizer;

use std::{borrow::Cow, io::Write as _, path::Path, time::Instant};

use npu::{Bf16, DType, Graph, NodeId, Op, Session, SessionDesc, TensorType, Unary};
use serde_json::Value;

/// Longest sequence the KV cache holds.
const CONTEXT: usize = 1024;
/// Most tokens of a prompt in a chunk.
const CHUNK: usize = 256;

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
/// caches. The tokens go in `chunks`, each at its own position (`pos`, then
/// `pos.1` and on), for the NPU to take the products of one while the CPU
/// attends to another.
/// Weights and states of a layer.
struct Layer {
    input_norm: NodeId,
    q: NodeId,
    k: NodeId,
    v: NodeId,
    o: NodeId,
    post_norm: NodeId,
    gate: NodeId,
    up: NodeId,
    down: NodeId,
    k_cache: NodeId,
    v_cache: NodeId,
}

fn build(c: &Config, tokens: usize, chunks: usize, matrices: DType) -> Graph {
    let mut g = Graph::new();
    let head_dim = c.hidden / c.heads;
    let kv_dim = c.kv_heads * head_dim;
    let weight = |g: &mut Graph, name: &str, shape: &[usize]| {
        let dtype = [DType::BF16, matrices][(shape.len() == 2) as usize];
        g.parameter(name, TensorType::new(shape, dtype))
    };
    let ids = g.input("tokens", TensorType::new(&[tokens], DType::U32));
    let embed = weight(&mut g, "model.embed_tokens.weight", &[c.vocab, c.hidden]);
    let x = g.gather(embed, ids);
    let size = tokens.div_ceil(chunks);
    let mut parts: Vec<(_, _, usize)> = (0..tokens)
        .step_by(size)
        .enumerate()
        .map(|(i, first)| {
            let rows = size.min(tokens - first);
            let name = if i == 0 {
                "pos".to_string()
            } else {
                format!("pos.{i}")
            };
            let pos = g.input(&name, TensorType::new(&[1], DType::U32));
            let x = if rows == tokens {
                x
            } else {
                g.slice(x, 0, first, rows)
            };
            (x, pos, rows)
        })
        .collect();
    let layers: Vec<Layer> = (0..c.layers)
        .map(|layer| {
            let p = format!("model.layers.{layer}.");
            let mut w =
                |name: &str, shape: &[usize]| weight(&mut g, &format!("{p}{name}.weight"), shape);
            let cache_ty = TensorType::f32(&[CONTEXT, c.kv_heads, head_dim]);
            Layer {
                input_norm: w("input_layernorm", &[c.hidden]),
                q: w("self_attn.q_proj", &[c.hidden, c.hidden]),
                k: w("self_attn.k_proj", &[kv_dim, c.hidden]),
                v: w("self_attn.v_proj", &[kv_dim, c.hidden]),
                o: w("self_attn.o_proj", &[c.hidden, c.hidden]),
                post_norm: w("post_attention_layernorm", &[c.hidden]),
                gate: w("mlp.gate_proj", &[c.intermediate, c.hidden]),
                up: w("mlp.up_proj", &[c.intermediate, c.hidden]),
                down: w("mlp.down_proj", &[c.hidden, c.intermediate]),
                k_cache: g.state(&format!("{p}k_cache"), cache_ty.clone()),
                v_cache: g.state(&format!("{p}v_cache"), cache_ty),
            }
        })
        .collect();
    let qkv = |g: &mut Graph, layer: &Layer, x: NodeId| {
        let h = g.rms_norm(x, layer.input_norm, c.eps);
        [layer.q, layer.k, layer.v].map(|w| g.matmul_bt(h, w))
    };
    // Each chunk's products for the next layer follow its own, for the NPU
    // to take them while the CPU attends to another chunk.
    let mut heads: Vec<_> = parts
        .iter()
        .map(|&(x, _, _)| qkv(&mut g, &layers[0], x))
        .collect();
    let mut caches = Vec::new();
    for (index, layer) in layers.iter().enumerate() {
        let (mut k_cache, mut v_cache) = (layer.k_cache, layer.v_cache);
        for ((x, pos, rows), head) in parts.iter_mut().zip(&mut heads) {
            let (pos, rows) = (*pos, *rows);
            let [q, k, v] = *head;
            let q = g.reshape(q, &[rows, c.heads, head_dim]);
            let k = g.reshape(k, &[rows, c.kv_heads, head_dim]);
            let v = g.reshape(v, &[rows, c.kv_heads, head_dim]);
            let q = g.rope(q, pos, c.rope_theta);
            let k = g.rope(k, pos, c.rope_theta);
            k_cache = g.write(k_cache, k, pos);
            v_cache = g.write(v_cache, v, pos);
            let a = g.attention(q, k_cache, v_cache, pos);
            let a = g.reshape(a, &[rows, c.hidden]);
            let o = g.matmul_bt(a, layer.o);
            *x = g.add(*x, o);

            let h = g.rms_norm(*x, layer.post_norm, c.eps);
            let gate = g.matmul_bt(h, layer.gate);
            let up = g.matmul_bt(h, layer.up);
            let gate = g.unary(Unary::Silu, gate);
            let h = g.mul(gate, up);
            let down = g.matmul_bt(h, layer.down);
            *x = g.add(*x, down);
            if let Some(next) = layers.get(index + 1) {
                *head = qkv(&mut g, next, *x);
            }
        }
        caches.extend([k_cache, v_cache]);
    }
    let &(x, _, rows) = parts.last().unwrap();
    let x = g.slice(x, 0, rows - 1, 1);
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
fn session(graph: Graph, desc: &SessionDesc, parameters: &[(String, Cow<[u8]>)]) -> Session {
    let mut session = Session::with_desc(graph, desc);
    for (name, bytes) in parameters {
        session.set_bytes(name, bytes);
    }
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

/// Every parameter of a graph from the bytes of a safetensors file of
/// `bf16` ones, by name, quantizing those it takes as `int8`.
fn parameters<'a>(graph: &Graph, data: &'a [u8]) -> Vec<(String, Cow<'a, [u8]>)> {
    let header_size = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&data[8..8 + header_size]).expect("header");
    let parameters = graph.nodes().iter().filter_map(|node| {
        let Op::Parameter { ref name } = node.op else {
            return None;
        };
        let info = &header[name];
        assert_eq!(info["dtype"], "BF16", "{name}");
        let range = &info["data_offsets"];
        let start = 8 + header_size + range[0].as_u64().unwrap() as usize;
        let end = 8 + header_size + range[1].as_u64().unwrap() as usize;
        let bytes = &data[start..end];
        let bytes = match node.ty.dtype {
            DType::Q8 => {
                let values: Vec<f32> = (bytes.as_chunks::<2>().0.iter())
                    .map(|&pair| Bf16(u16::from_le_bytes(pair)).to_f32())
                    .collect();
                Cow::Owned(npu::quantize_q8(&values, node.ty.shape[1]))
            }
            _ => Cow::Borrowed(bytes),
        };
        Some((name.clone(), bytes))
    });
    parameters.collect()
}

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| all.iter().any(|a| a == name);
    let (cpu, int8) = (flag("--cpu"), flag("--int8"));
    let desc = SessionDesc {
        npu: !cpu,
        timing: flag("--timing"),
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
    let weights = std::fs::read(dir.join("model.safetensors")).expect("weights");
    let prompt_ids = tokenizer.encode(&prompt);
    let prompt_ids = &prompt_ids[..prompt_ids.len().min(CONTEXT - 1)];
    if prompt_ids.is_empty() {
        eprintln!("The prompt is empty");
        std::process::exit(2);
    }

    // The prompt in one run, then a token at a time, with the caches it
    // filled. Sessions take the whole NPU, one at a time.
    let tokens = prompt_ids.len();
    let chunks = tokens.div_ceil(CHUNK);
    let graph = build(&config, tokens, chunks, matrices);
    let parameters = parameters(&graph, &weights);
    let mut prefill = session(graph, &desc, &parameters);
    describe("Prompt", &prefill);
    let start = Instant::now();
    prefill.set("tokens", prompt_ids);
    prefill.set("pos", &[0u32]);
    for i in 1..chunks {
        prefill.set(&format!("pos.{i}"), &[(i * tokens.div_ceil(chunks)) as u32]);
    }
    let before = prefill.timing();
    prefill.run();
    let prompt_time = start.elapsed();
    report("Prompt", &prefill, &before);
    let mut token = argmax(prefill.output(0));
    // The rows of the caches that the prompt filled.
    let filled = tokens * config.kv_heads * (config.hidden / config.heads);
    let caches: Vec<Vec<u8>> = (1..prefill.graph().outputs().len())
        .map(|i| (prefill.output::<f32>(i)[..filled].iter()).flat_map(|v| v.to_le_bytes()))
        .map(|bytes| bytes.collect())
        .collect();
    drop(prefill);
    let mut decode = session(build(&config, 1, 1, matrices), &desc, &parameters);
    describe("Tokens", &decode);
    for (i, cache) in caches.iter().enumerate() {
        let name = format!("model.layers.{}.{}_cache", i / 2, ["k", "v"][i % 2]);
        decode.set_bytes_at(&name, 0, cache);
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
fn describe(name: &str, session: &Session) {
    if !session.has_npu() {
        eprintln!("{name}: on the CPU");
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
    eprintln!("{name}: on the NPU, {count} operations on the CPU");
    for (line, count) in alike {
        eprintln!("  {count} x {line}");
    }
}
