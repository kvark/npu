//! Qwen3 (and Llama-like models), in the npu IR: a graph of many tokens
//! that reads the prompt, whose caches a graph of one token then takes
//! over, generating.

use std::path::Path;

use npu::{Bf16, DType, Graph, NodeId, Session, TensorType};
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

/// The model for `tokens` tokens per run, of their embeddings (see
/// [`Embeddings`]), its matrices of `matrices` type:
/// the logits of the last token if `logits`, otherwise the caches of every
/// layer, keys then values.
fn build(c: &Config, tokens: usize, matrices: DType, logits: bool) -> Graph {
    let mut g = Graph::new();
    let weight = |g: &mut Graph, name: &str, shape: &[usize]| {
        let dtype = [DType::BF16, matrices][(shape.len() == 2) as usize];
        g.parameter(name, TensorType::new(shape, dtype))
    };
    let mut x = g.input("embeddings", TensorType::f32(&[tokens, c.hidden]));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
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
    let head: NodeId = match c.tied_embeddings {
        true => weight(&mut g, "model.embed_tokens.weight", &[c.vocab, c.hidden]),
        false => weight(&mut g, "lm_head.weight", &[c.vocab, c.hidden]),
    };
    let logits = g.matmul_bt(x, head);
    g.set_outputs(&[logits]);
    g
}

/// The table of the tokens' embeddings, which the host keeps: a run takes
/// the rows of its tokens as input. A lookup on the DSP would keep a second
/// copy of the table beside the one the logits read, as tiles: 311 MB more
/// for Qwen3 1.7B, whose pool of 2.25 GB `rpcmem_alloc` then refuses.
enum Embeddings {
    /// As `npu::quantize_q8` gives them: the rows' scales, then the codes.
    Q8 {
        bytes: Vec<u8>,
        rows: usize,
        hidden: usize,
    },
    Bf16 {
        values: Vec<Bf16>,
        hidden: usize,
    },
}

impl Embeddings {
    /// The table of `weights`, in the type of the model's `matrices`.
    fn read(weights: &mut Weights, c: &Config, matrices: DType) -> Result<Self, String> {
        let name = "model.embed_tokens.weight";
        Ok(match matrices {
            DType::Q8 => Self::Q8 {
                bytes: weights.read_q8(name, c.vocab, c.hidden)?,
                rows: c.vocab,
                hidden: c.hidden,
            },
            _ => {
                let mut values = Vec::with_capacity(c.vocab * c.hidden);
                weights.read_rows(name, |rows| {
                    values.extend(rows.iter().map(|&v| Bf16::from_f32(v)))
                })?;
                Self::Bf16 {
                    values,
                    hidden: c.hidden,
                }
            }
        })
    }

    /// The rows of `tokens`, one after another.
    fn rows(&self, tokens: &[u32]) -> Vec<f32> {
        let mut out = Vec::new();
        for &t in tokens {
            let t = t as usize;
            match self {
                Self::Q8 {
                    bytes,
                    rows,
                    hidden,
                } => {
                    let scale = f32::from_le_bytes(bytes[4 * t..4 * t + 4].try_into().unwrap());
                    let codes = &bytes[4 * rows + t * hidden..][..*hidden];
                    out.extend(codes.iter().map(|&c| c as i8 as f32 * scale));
                }
                Self::Bf16 { values, hidden } => {
                    out.extend(values[t * hidden..][..*hidden].iter().map(|v| v.to_f32()));
                }
            }
        }
        out
    }
}

/// A model that answers.
pub struct Chat {
    config: Config,
    /// Reads the prompt, [`PROMPT`] tokens a run. On the NPU it writes the
    /// answer too, a token a run: one session keeps one copy of the
    /// weights, where a second session of one token would take 700 MB more
    /// of the DSP's memory, more than an app may map, and HMX computes 16
    /// rows at about the cost of one (with fewer, the matrix products leave
    /// HMX).
    prompt: Session,
    /// Writes the answer, of one token a run, where the CPU runs the model:
    /// its time grows with the rows.
    answering: Option<Session>,
    embeddings: Embeddings,
    pub tokenizer: Tokenizer,
    stops: Vec<u32>,
    /// The tokens whose caches the session that reads prompts holds, from
    /// the first row: a prompt that starts with them reads only the rest.
    /// Answers write only rows past their prompt.
    cached: Vec<u32>,
    /// The token after `cached`, where the NPU read their last row.
    following: Option<u32>,
}

/// What the assistant is told before every question.
pub const SYSTEM: &str = "You are a helpful voice assistant running on a phone. \
    Answer in one to three short sentences, as plain text, in the language \
    of the question.";

impl Chat {
    /// Whether the NPU runs the model.
    pub fn on_npu(&self) -> bool {
        self.prompt.has_npu()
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
        let mut prompt = new(build(&config, PROMPT, matrices, true));
        let mut answering = None;
        if !prompt.has_npu() {
            // Its caches go to the session that answers.
            prompt = new(build(&config, PROMPT, matrices, false));
            answering = Some(new(build(&config, 1, matrices, true)));
        }
        let mut weights = Weights::open(dir)?;
        let embeddings = Embeddings::read(&mut weights, &config, matrices)?;
        let same = |name: &str| Some(name.to_string());
        weights.bind(&mut prompt, same)?;
        if let Some(answering) = &mut answering {
            weights.bind(answering, same)?;
        }
        let stops = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tokenizer.id(s))
            .collect();
        let mut chat = Self {
            config,
            prompt,
            answering,
            embeddings,
            tokenizer,
            stops,
            cached: Vec::new(),
            following: None,
        };
        // The start of every prompt, the system's, read now: questions read
        // only their own tokens.
        let head = chat.tokenizer.encode(template("").0.as_str());
        chat.cache(&head);
        Ok(chat)
    }

    /// Writes the model of `from` into `to`, its weights in the types its
    /// sessions take; see [`crate::weights::convert`].
    pub fn save(&self, from: &Path, to: &Path) -> Result<(), String> {
        let sessions: Vec<&Session> = [Some(&self.prompt), self.answering.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        // The table of embeddings is no parameter of untied models.
        let embeddings = ["model.embed_tokens.weight"];
        crate::weights::convert(from, to, &sessions, &embeddings)
    }

    /// The tokens of the prompt of `question`, with room in the caches for
    /// an answer of `max` tokens and the rows past it of a run.
    fn prompt(&self, question: &str, max: usize) -> Vec<u32> {
        let (head, tail) = template(question);
        let mut ids = self.tokenizer.encode(&format!("{head}{tail}"));
        ids.truncate(CONTEXT - max - PROMPT);
        ids
    }

    /// Reads the prompt of `question`, which may be the start of one still
    /// being asked, ahead of its answer: an answer to a question of the same
    /// start reads only the rest.
    pub fn prepare(&mut self, question: &str) {
        let ids = self.prompt(question, ANSWER);
        match self.answering {
            None => _ = self.cache(&ids),
            Some(_) => _ = self.cache(&ids[..ids.len() - 1]),
        }
    }

    /// Writes the caches of `ids`, from the first that the caches do not
    /// hold, or from the last. Returns where it started, and on the NPU,
    /// the token after the last.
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
            token = match self.answering {
                None => Some(self.next(chunk, start)),
                Some(_) => {
                    self.read(chunk, start);
                    None
                }
            };
        }
        self.cached.truncate(from);
        self.cached.extend(&ids[from..]);
        self.following = token;
        (from, token)
    }

    /// Runs the session that reads prompts on `tokens` from `pos`.
    fn read(&mut self, tokens: &[u32], pos: usize) {
        let mut chunk = tokens.to_vec();
        chunk.resize(PROMPT, 0);
        self.prompt.set("embeddings", &self.embeddings.rows(&chunk));
        self.prompt.set("pos", &[pos as u32]);
        self.prompt.run();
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
        let (from, mut token) = if self.answering.is_none() {
            let (from, token) = self.cache(ids);
            (from, token.unwrap())
        } else {
            // All but the last token, whose caches the session that
            // answers takes; it continues from the last.
            let read = ids.len() - 1;
            let (from, _) = self.cache(&ids[..read]);
            let answering = self.answering.as_mut().unwrap();
            let row = self.config.kv_heads * self.config.head_dim * 4;
            for (i, name) in (0..self.config.layers)
                .flat_map(|l| ["k", "v"].map(|p| format!("model.layers.{l}.{p}_cache")))
                .enumerate()
            {
                let cache = self.prompt.output::<f32>(i);
                let bytes =
                    unsafe { std::slice::from_raw_parts(cache.as_ptr() as *const u8, read * row) };
                answering.set_bytes_at(&name, 0, bytes);
            }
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
        let session = match &mut self.answering {
            Some(answering) => {
                answering.set("embeddings", &self.embeddings.rows(tokens));
                answering.set("pos", &[pos as u32]);
                answering.run();
                answering
            }
            None => {
                self.read(tokens, pos);
                &mut self.prompt
            }
        };
        let (vocab, row) = (self.config.vocab, tokens.len() - 1);
        let logits = &session.output::<f32>(0)[row * vocab..(row + 1) * vocab];
        (0..vocab)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    }
}

/// The chat template around `question`: the part up to the question, which
/// every prompt starts with, and the rest.
fn template(question: &str) -> (String, String) {
    (
        format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"),
        format!("{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    )
}
