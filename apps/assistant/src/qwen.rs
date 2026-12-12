//! Qwen3 (and Llama-like models), in the npu IR: a graph of many tokens
//! that reads the prompt, whose caches a graph of one token then takes
//! over, generating.

use std::path::Path;

use npu::{DType, Graph, NodeId, Session, TensorType};
use serde_json::Value;

use crate::{
    tokenizer::{Tokenizer, Utf8},
    weights::Weights,
};

/// Longest conversation the caches hold.
pub const CONTEXT: usize = 512;
/// Tokens of the prompt per run of the graph that reads it.
const PROMPT: usize = 32;

struct Config {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    rope_theta: f32,
    tied_embeddings: bool,
    /// Normalized queries and keys, per head: Qwen3.
    qk_norm: bool,
}

impl Config {
    fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
        let json: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let int = |key: &str| {
            json[key]
                .as_u64()
                .map(|v| v as usize)
                .ok_or(key.to_string())
        };
        let (hidden, heads) = (int("hidden_size")?, int("num_attention_heads")?);
        Ok(Self {
            hidden,
            intermediate: int("intermediate_size")?,
            layers: int("num_hidden_layers")?,
            heads,
            kv_heads: int("num_key_value_heads")?,
            head_dim: int("head_dim").unwrap_or(hidden / heads),
            vocab: int("vocab_size")?,
            eps: json["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            rope_theta: json["rope_theta"].as_f64().unwrap_or(1e4) as f32,
            tied_embeddings: json["tie_word_embeddings"].as_bool().unwrap_or(false),
            qk_norm: json["model_type"] == "qwen3",
        })
    }
}

/// The model for `tokens` tokens per run, its matrices of `matrices` type:
/// the logits of the last token if `logits`, otherwise the caches of every
/// layer, keys then values.
fn build(c: &Config, tokens: usize, matrices: DType, logits: bool) -> Graph {
    let mut g = Graph::new();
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
        let (q_dim, kv_dim) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let norm = weight(&mut g, &format!("{p}input_layernorm.weight"), &[c.hidden]);
        let h = g.rms_norm(x, norm, c.eps);
        let q = linear(&mut g, h, "self_attn.q_proj", q_dim, c.hidden);
        let k = linear(&mut g, h, "self_attn.k_proj", kv_dim, c.hidden);
        let v = linear(&mut g, h, "self_attn.v_proj", kv_dim, c.hidden);
        let mut q = g.reshape(q, &[tokens, c.heads, c.head_dim]);
        let mut k = g.reshape(k, &[tokens, c.kv_heads, c.head_dim]);
        let v = g.reshape(v, &[tokens, c.kv_heads, c.head_dim]);
        if c.qk_norm {
            let qn = weight(
                &mut g,
                &format!("{p}self_attn.q_norm.weight"),
                &[c.head_dim],
            );
            let kn = weight(
                &mut g,
                &format!("{p}self_attn.k_norm.weight"),
                &[c.head_dim],
            );
            q = g.rms_norm(q, qn, c.eps);
            k = g.rms_norm(k, kn, c.eps);
        }
        let q = g.rope(q, pos, c.rope_theta);
        let k = g.rope(k, pos, c.rope_theta);
        let cache_ty = TensorType::f32(&[CONTEXT, c.kv_heads, c.head_dim]);
        let k_cache = g.state(&format!("{p}k_cache"), cache_ty.clone());
        let v_cache = g.state(&format!("{p}v_cache"), cache_ty);
        let k = g.write(k_cache, k, pos);
        let v = g.write(v_cache, v, pos);
        caches.extend([k, v]);
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, q_dim]);
        let o = linear(&mut g, a, "self_attn.o_proj", c.hidden, q_dim);
        x = g.add(x, o);

        let norm = weight(
            &mut g,
            &format!("{p}post_attention_layernorm.weight"),
            &[c.hidden],
        );
        let h = g.rms_norm(x, norm, c.eps);
        let gate = linear(&mut g, h, "mlp.gate_proj", c.intermediate, c.hidden);
        let up = linear(&mut g, h, "mlp.up_proj", c.intermediate, c.hidden);
        let gate = g.silu(gate);
        let h = g.mul(gate, up);
        let down = linear(&mut g, h, "mlp.down_proj", c.hidden, c.intermediate);
        x = g.add(x, down);
    }
    if !logits {
        // The last layer's output is of no use: its caches are.
        g.set_outputs(&caches);
        return g;
    }
    let norm = weight(&mut g, "model.norm.weight", &[c.hidden]);
    let x = g.rms_norm(x, norm, c.eps);
    let head: NodeId = if c.tied_embeddings {
        embed
    } else {
        weight(&mut g, "lm_head.weight", &[c.vocab, c.hidden])
    };
    let logits = g.matmul_bt(x, head);
    g.set_outputs(&[logits]);
    g
}

/// A model that answers.
pub struct Chat {
    config: Config,
    prompt: Session,
    generate: Session,
    pub tokenizer: Tokenizer,
    stops: Vec<u32>,
}

/// What the assistant is told before every question.
pub const SYSTEM: &str = "You are a helpful voice assistant running on a phone. \
    Answer in one to three short sentences, as plain text.";

impl Chat {
    /// Whether the NPU runs the model.
    pub fn on_npu(&self) -> bool {
        self.prompt.has_npu() && self.generate.has_npu()
    }

    /// The model of `dir`, its matrices `int8` if `int8`. On the NPU unless
    /// `cpu`.
    pub fn load(dir: &Path, int8: bool, cpu: bool) -> Result<Self, String> {
        let config = Config::load(&dir.join("config.json"))?;
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let matrices = if int8 { DType::Q8 } else { DType::BF16 };
        let new = |g: Graph| match cpu {
            true => Session::new_cpu(g),
            false => Session::new(g),
        };
        let mut prompt = new(build(&config, PROMPT, matrices, false));
        let mut generate = new(build(&config, 1, matrices, true));
        let mut weights = Weights::open(dir)?;
        let same = |name: &str| Some(name.to_string());
        weights.bind(&mut prompt, same)?;
        weights.bind(&mut generate, same)?;
        let stops = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tokenizer.id(s))
            .collect();
        Ok(Self {
            config,
            prompt,
            generate,
            tokenizer,
            stops,
        })
    }

    /// The answer to `question`, of at most `max` tokens, each piece of text
    /// passed to `text` as it comes. Returns the tokens of the prompt and of
    /// the answer.
    pub fn answer(
        &mut self,
        question: &str,
        max: usize,
        mut text: impl FnMut(&str),
    ) -> (usize, usize) {
        let template = format!(
            "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let ids = self.tokenizer.encode(&template);
        let ids = &ids[..ids.len().min(CONTEXT - max)];
        // All but the last token in runs of many, whose caches the graph
        // of one token takes; then it continues from the last.
        // Caches need no reset: attention reads only rows written before.
        let read = ids.len() - 1;
        for start in (0..read).step_by(PROMPT) {
            let mut chunk = ids[start..read.min(start + PROMPT)].to_vec();
            chunk.resize(PROMPT, 0);
            self.prompt.set("tokens", &chunk);
            self.prompt.set("pos", &[start as u32]);
            self.prompt.run();
        }
        let row = self.config.kv_heads * self.config.head_dim * 4;
        for (i, name) in (0..self.config.layers)
            .flat_map(|l| ["k", "v"].map(|p| format!("model.layers.{l}.{p}_cache")))
            .enumerate()
        {
            let cache = self.prompt.output::<f32>(i);
            let bytes =
                unsafe { std::slice::from_raw_parts(cache.as_ptr() as *const u8, read * row) };
            self.generate.set_bytes_at(&name, 0, bytes);
        }
        let mut utf8 = Utf8::default();
        let mut token = ids[read];
        let mut generated = 0;
        for pos in read..read + max {
            self.generate.set("tokens", &[token]);
            self.generate.set("pos", &[pos as u32]);
            self.generate.run();
            let logits = self.generate.output::<f32>(0);
            token = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap() as u32;
            if self.stops.contains(&token) {
                break;
            }
            generated += 1;
            text(&utf8.push(&self.tokenizer.decode(token)));
        }
        (ids.len(), generated)
    }
}
