//! Qwen3 (and Llama-like models), in the npu IR: one multi-entry session
//! whose prompt entry reads many tokens at a time and whose decode entry
//! generates one token at a time, sharing weights and KV caches.

use std::path::Path;

use npu::{DType, Graph, NodeId, Session, SessionDesc, TensorType};
use serde_json::Value;

use crate::{
    tokenizer::{Tokenizer, Utf8},
    weights::Weights,
};

/// Longest conversation the caches hold.
pub const CONTEXT: usize = 512;
/// Tokens of the prompt per run of the graph that reads it.
const PROMPT: usize = 16;
/// Longest answer.
const ANSWER: usize = CONTEXT / 2;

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
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .ok_or(format!("{path:?}: no {key}"))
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
/// outputs logits if `logits`, otherwise the last hidden states (updating the
/// shared KV caches in place).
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
        g.set_outputs(&[x]);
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
    /// Multi-entry session sharing weights and KV caches: entry 0 reads the
    /// prompt (`PROMPT` tokens a run), and entry 1 generates one token a run.
    /// On Android's Hexagon HMX, a single `PROMPT`-token entry is kept because
    /// 1-token matmuls leave HMX and would require a second copy of weights in
    /// DSP memory.
    model: Session,
    pub tokenizer: Tokenizer,
    stops: Vec<u32>,
    /// The tokens whose caches the session holds, from the first row: a prompt
    /// that starts with them reads only the rest. Answers write only rows past
    /// their prompt.
    cached: Vec<u32>,
    /// The token after `cached`, where a single-entry session read their last row.
    following: Option<u32>,
}

/// What the assistant is told before every question.
pub const SYSTEM: &str = "You are a helpful voice assistant running on a phone. \
    Answer in one to three short sentences, as plain text, in the language \
    of the question.";

impl Chat {
    /// Whether the NPU runs the model.
    pub fn on_npu(&self) -> bool {
        self.model.has_npu()
    }

    fn has_decode_entry(&self) -> bool {
        self.model.entry_count() > 1
    }

    /// The model of `dir`, its matrices `int8` if `int8`. On the NPU unless
    /// `cpu`.
    pub fn load(dir: &Path, int8: bool, cpu: bool) -> Result<Self, String> {
        let config = Config::load(&dir.join("config.json"))?;
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let matrices = if int8 { DType::Q8 } else { DType::BF16 };
        let desc = SessionDesc {
            npu: !cpu,
            ..SessionDesc::default()
        };
        let mut model = if cfg!(target_os = "android") && !cpu {
            let one = Session::try_with_desc(build(&config, PROMPT, matrices, true), &desc)?;
            if one.has_npu() {
                one
            } else {
                Session::try_with_graphs(
                    vec![
                        build(&config, PROMPT, matrices, false),
                        build(&config, 1, matrices, true),
                    ],
                    &desc,
                )?
            }
        } else {
            Session::try_with_graphs(
                vec![
                    build(&config, PROMPT, matrices, false),
                    build(&config, 1, matrices, true),
                ],
                &desc,
            )?
        };
        let mut weights = Weights::open(dir)?;
        weights.bind(&mut model, |name| Some(name.to_string()))?;
        let stops = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tokenizer.id(s))
            .collect();
        let mut chat = Self {
            config,
            model,
            tokenizer,
            stops,
            cached: Vec::new(),
            following: None,
        };
        // The start of every prompt, the system's, read now: questions read
        // only their own tokens.
        let head = chat.tokenizer.encode(&head());
        chat.cache(&head);
        Ok(chat)
    }

    /// Writes the model of `from` into `to`, its weights in the types its
    /// session takes; see [`crate::weights::convert`].
    pub fn save(&self, from: &Path, to: &Path) -> Result<(), String> {
        crate::weights::convert(from, to, &[&self.model], &[])
    }

    /// The tokens of the prompt of `question`, with room in the caches for
    /// an answer of `max` tokens and the rows past it of a run. A question
    /// too long for them loses its end.
    fn prompt(&self, question: &str, max: usize) -> Vec<u32> {
        let tail = self.tokenizer.encode(TAIL);
        let mut ids = self.tokenizer.encode(&format!("{}{question}", head()));
        ids.truncate(CONTEXT - max - PROMPT - tail.len());
        ids.extend(tail);
        ids
    }

    /// Reads the prompt of `question`, which may be the start of one still
    /// being asked, ahead of its answer: an answer to a question of the same
    /// start reads only the rest.
    pub fn prepare(&mut self, question: &str) {
        let ids = self.prompt(question, ANSWER);
        if self.has_decode_entry() {
            _ = self.cache(&ids[..ids.len() - 1]);
        } else {
            _ = self.cache(&ids);
        }
    }

    /// Reads the last tokens of the caches again, which writes their rows
    /// as they were, for the programs that a question about to be asked
    /// runs: the system lets go of the weights of programs unused for a
    /// while, and reads them again at their next run, in seconds on a
    /// phone, which the question would wait for.
    pub fn warm(&mut self) {
        let start = self.cached.len().saturating_sub(PROMPT);
        let tokens = self.cached[start..].to_vec();
        if !tokens.is_empty() {
            self.read(&tokens, start);
        }
    }

    /// Writes the caches of `ids`, from the first that the caches do not
    /// hold, or from the last. Returns where it started, and for a
    /// single-entry session, the token after the last.
    fn cache(&mut self, ids: &[u32]) -> (usize, Option<u32>) {
        let same = (self.cached.iter().zip(ids))
            .take_while(|(a, b)| a == b)
            .count();
        if same == ids.len() && self.cached.len() == ids.len() && self.following.is_some() {
            return (same, self.following);
        }
        // Rows past the end write caches that later runs write again, and
        // attention reads only rows before; caches need no reset either.
        let from = same.min(ids.len() - 1);
        let mut token = None;
        for start in (from..ids.len()).step_by(PROMPT) {
            let chunk = &ids[start..ids.len().min(start + PROMPT)];
            if self.has_decode_entry() {
                self.read(chunk, start);
            } else {
                token = Some(self.next(chunk, start));
            }
        }
        self.cached.truncate(from);
        self.cached.extend(&ids[from..]);
        self.following = token;
        (from, token)
    }

    /// Runs entry 0 on `tokens` from `pos`.
    fn read(&mut self, tokens: &[u32], pos: usize) {
        let mut chunk = tokens.to_vec();
        chunk.resize(PROMPT, 0);
        let mut prompt = self.model.entry(0);
        prompt.set("tokens", &chunk);
        prompt.set("pos", &[pos as u32]);
        prompt.run();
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
        let max = max.min(ANSWER);
        let ids = &self.prompt(question, max);
        // The prompt in runs of many tokens, from what the caches lack.
        let (from, mut token) = if !self.has_decode_entry() {
            let (from, token) = self.cache(ids);
            (from, token.unwrap())
        } else {
            // All but the last token into the shared KV caches; entry 1 then
            // reads the last token and continues generating.
            let read = ids.len() - 1;
            let (from, _) = self.cache(&ids[..read]);
            (from, self.next(&ids[read..], read))
        };
        let mut utf8 = Utf8::default();
        let mut generated = 0;
        for pos in ids.len()..ids.len() + max {
            if generated > 0 {
                token = self.next(&[token], pos - 1);
            }
            if self.stops.contains(&token) {
                break;
            }
            generated += 1;
            text(&utf8.push(&self.tokenizer.decode(token)));
        }
        (ids.len() - from, generated)
    }

    /// Runs `tokens` from `pos`, and returns the token after the last.
    fn next(&mut self, tokens: &[u32], pos: usize) -> u32 {
        let entry = if self.has_decode_entry() {
            let mut decode = self.model.entry(1);
            decode.set("tokens", tokens);
            decode.set("pos", &[pos as u32]);
            decode.run();
            1
        } else {
            self.read(tokens, pos);
            0
        };
        let (vocab, row) = (self.config.vocab, tokens.len() - 1);
        let logits = &self.model.output_of::<f32>(entry, 0)[row * vocab..(row + 1) * vocab];
        (0..vocab)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    }
}

/// The chat template up to the question, which every prompt starts with.
fn head() -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n")
}

/// The chat template past the question. It starts with a special token,
/// so its tokens are the same whatever comes before.
const TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
