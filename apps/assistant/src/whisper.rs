//! Whisper, in the npu IR: an encoder of the spectrogram, and a decoder
//! of text that attends to it, one token per run.

use std::{collections::HashMap, path::Path};

use npu::{DType, Graph, NodeId, Session, SessionDesc, TensorType};
use serde_json::Value;

use crate::{mel::Mel, tokenizer::Tokenizer, weights::Weights};

struct Config {
    width: usize,
    heads: usize,
    ffn: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    bands: usize,
    vocab: usize,
    /// Rows of text the decoder's positions cover.
    context: usize,
    start: u32,
    forced: Vec<u32>,
    eos: u32,
    suppress: Vec<u32>,
    begin_suppress: Vec<u32>,
}

impl Config {
    fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
        let json: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let int = |key: &str| {
            json[key]
                .as_u64()
                .map(|v| v as usize)
                .ok_or(format!("{path:?}: no {key}"))
        };
        let ids = |key: &str| -> Vec<u32> {
            (json[key].as_array().into_iter().flatten())
                .filter_map(|v| v.as_u64().map(|v| v as u32))
                .collect()
        };
        // Tokens forced after the start: language, task, no timestamps.
        let mut forced: Vec<(u64, u32)> = (json["forced_decoder_ids"].as_array())
            .into_iter()
            .flatten()
            .filter_map(|p| Some((p[0].as_u64()?, p[1].as_u64()? as u32)))
            .collect();
        forced.sort();
        Ok(Self {
            width: int("d_model")?,
            heads: int("encoder_attention_heads")?,
            ffn: int("encoder_ffn_dim")?,
            encoder_layers: int("encoder_layers")?,
            decoder_layers: int("decoder_layers")?,
            bands: int("num_mel_bins")?,
            vocab: int("vocab_size")?,
            context: int("max_target_positions")?,
            start: int("decoder_start_token_id")? as u32,
            forced: forced.into_iter().map(|(_, id)| id).collect(),
            eos: int("eos_token_id")? as u32,
            suppress: ids("suppress_tokens"),
            begin_suppress: ids("begin_suppress_tokens"),
        })
    }
}

const EPS: f32 = 1e-5;

/// Parameters of a graph, by their names in the checkpoint; matrices of
/// `matrices` type.
struct Builder {
    g: Graph,
    matrices: DType,
}

impl Builder {
    fn vector(&mut self, name: &str, n: usize) -> NodeId {
        self.g.parameter(name, TensorType::f32(&[n]))
    }

    fn norm(&mut self, x: NodeId, name: &str, width: usize) -> NodeId {
        let w = self.vector(&format!("{name}.weight"), width);
        let b = self.vector(&format!("{name}.bias"), width);
        self.g.layer_norm(x, w, b, EPS)
    }

    /// `x W^T + b`, of `[outputs, inputs]` weights, with a bias if `bias`.
    fn linear(&mut self, x: NodeId, name: &str, outputs: usize, bias: bool) -> NodeId {
        let inputs = *self.g.node(x).ty.shape.last().unwrap();
        let ty = TensorType::new(&[outputs, inputs], self.matrices);
        let w = self.g.parameter(&format!("{name}.weight"), ty);
        let y = self.g.matmul_bt(x, w);
        match bias {
            true => {
                let b = self.vector(&format!("{name}.bias"), outputs);
                self.g.add_bias(y, b)
            }
            false => y,
        }
    }

    fn heads(&mut self, x: NodeId, heads: usize) -> NodeId {
        let &[t, width] = &self.g.node(x).ty.shape[..] else {
            unreachable!()
        };
        self.g.reshape(x, &[t, heads, width / heads])
    }

    fn rows(&mut self, x: NodeId) -> NodeId {
        let shape = self.g.node(x).ty.shape.clone();
        self.g.reshape(x, &[shape[0], shape[1] * shape[2]])
    }

    fn mlp(&mut self, x: NodeId, p: &str, c: &Config) -> NodeId {
        let h = self.norm(x, &format!("{p}final_layer_norm"), c.width);
        let h = self.linear(h, &format!("{p}fc1"), c.ffn, true);
        let h = self.g.gelu(h);
        let h = self.linear(h, &format!("{p}fc2"), c.width, true);
        self.g.add(x, h)
    }
}

/// The encoder, of `frames` positions (1500 for 30 s): from the
/// spectrogram `[2 frames, bands]` to the keys and values of the
/// decoder's attention to it, two outputs per decoder layer.
fn encoder(c: &Config, frames: usize, matrices: DType) -> Graph {
    let mut b = Builder {
        g: Graph::new(),
        matrices,
    };
    let mel = b.g.input("mel", TensorType::f32(&[2 * frames, c.bands]));
    let x = b.g.im2col(mel, 3, 1);
    let x = b.linear(x, "model.encoder.conv1", c.width, true);
    let x = b.g.gelu(x);
    let x = b.g.im2col(x, 3, 2);
    let x = b.linear(x, "model.encoder.conv2", c.width, true);
    let x = b.g.gelu(x);
    let positions = b.g.input("positions", TensorType::f32(&[frames, c.width]));
    let mut x = b.g.add(x, positions);
    for layer in 0..c.encoder_layers {
        let p = format!("model.encoder.layers.{layer}.");
        let h = b.norm(x, &format!("{p}self_attn_layer_norm"), c.width);
        let q = b.linear(h, &format!("{p}self_attn.q_proj"), c.width, true);
        let k = b.linear(h, &format!("{p}self_attn.k_proj"), c.width, false);
        let v = b.linear(h, &format!("{p}self_attn.v_proj"), c.width, true);
        let (q, k, v) = (
            b.heads(q, c.heads),
            b.heads(k, c.heads),
            b.heads(v, c.heads),
        );
        let a = b.g.full_attention(q, k, v);
        let a = b.rows(a);
        let o = b.linear(a, &format!("{p}self_attn.out_proj"), c.width, true);
        x = b.g.add(x, o);
        x = b.mlp(x, &p, c);
    }
    let x = b.norm(x, "model.encoder.layer_norm", c.width);
    let mut outputs = Vec::new();
    for layer in 0..c.decoder_layers {
        let p = format!("model.decoder.layers.{layer}.encoder_attn.");
        outputs.push(b.linear(x, &format!("{p}k_proj"), c.width, false));
        outputs.push(b.linear(x, &format!("{p}v_proj"), c.width, true));
    }
    b.g.set_outputs(&outputs);
    b.g
}

/// The decoder, a token per run at position `pos`, attending to the
/// encoder's keys and values, `cross.{layer}.k` and `.v`: the logits of
/// the next token.
fn decoder(c: &Config, frames: usize, matrices: DType) -> Graph {
    let mut b = Builder {
        g: Graph::new(),
        matrices,
    };
    let head = c.width / c.heads;
    let token = b.g.input("token", TensorType::new(&[1], DType::U32));
    let pos = b.g.input("pos", TensorType::new(&[1], DType::U32));
    let embed = b.g.parameter(
        "model.decoder.embed_tokens.weight",
        TensorType::new(&[c.vocab, c.width], DType::BF16),
    );
    let positions = b.g.parameter(
        "model.decoder.embed_positions.weight",
        TensorType::f32(&[c.context, c.width]),
    );
    let x = b.g.gather(embed, token);
    let at = b.g.gather(positions, pos);
    let mut x = b.g.add(x, at);
    for layer in 0..c.decoder_layers {
        let p = format!("model.decoder.layers.{layer}.");
        let h = b.norm(x, &format!("{p}self_attn_layer_norm"), c.width);
        let q = b.linear(h, &format!("{p}self_attn.q_proj"), c.width, true);
        let k = b.linear(h, &format!("{p}self_attn.k_proj"), c.width, false);
        let v = b.linear(h, &format!("{p}self_attn.v_proj"), c.width, true);
        let (q, k, v) = (
            b.heads(q, c.heads),
            b.heads(k, c.heads),
            b.heads(v, c.heads),
        );
        let cache = TensorType::f32(&[c.context, c.heads, head]);
        let k_cache = b.g.state(&format!("{p}k_cache"), cache.clone());
        let v_cache = b.g.state(&format!("{p}v_cache"), cache);
        let k = b.g.write(k_cache, k, pos);
        let v = b.g.write(v_cache, v, pos);
        let a = b.g.attention(q, k, v, pos);
        let a = b.rows(a);
        let o = b.linear(a, &format!("{p}self_attn.out_proj"), c.width, true);
        x = b.g.add(x, o);

        let h = b.norm(x, &format!("{p}encoder_attn_layer_norm"), c.width);
        let q = b.linear(h, &format!("{p}encoder_attn.q_proj"), c.width, true);
        let q = b.heads(q, c.heads);
        let cross = TensorType::f32(&[frames, c.heads, head]);
        let k = b.g.input(&format!("cross.{layer}.k"), cross.clone());
        let v = b.g.input(&format!("cross.{layer}.v"), cross);
        let a = b.g.full_attention(q, k, v);
        let a = b.rows(a);
        let o = b.linear(a, &format!("{p}encoder_attn.out_proj"), c.width, true);
        x = b.g.add(x, o);
        x = b.mlp(x, &p, c);
    }
    let x = b.norm(x, "model.decoder.layer_norm", c.width);
    let logits = b.g.matmul_bt(x, embed);
    b.g.set_outputs(&[logits]);
    b.g
}

/// Speech to text.
pub struct Whisper {
    config: Config,
    mel: Mel,
    /// One multi-entry session holding `(encoder, decoder)` entry pairs for
    /// each size in [`Self::sizes`], sharing all weights and decoder caches.
    model: Session,
    /// From the shortest audio to the longest.
    sizes: Vec<Size>,
    pub tokenizer: Tokenizer,
    /// The tokens of [`LANGUAGES`], where the model knows many languages.
    languages: Vec<u32>,
    /// The language of the last audio heard, as its token's text.
    pub language: String,
}

/// The languages the assistant hears, of the multilingual models: Whisper
/// picks the likeliest. Among all it knows, it takes short questions for
/// a neighbour's language, as Russian for Ukrainian or Bulgarian.
pub const LANGUAGES: [&str; 2] = ["<|en|>", "<|ru|>"];

/// The encoder's positions, which the host adds.
const POSITIONS: &str = "model.encoder.embed_positions.weight";

/// Audio length and positional embeddings for one `(encoder, decoder)` pair.
struct Size {
    frames: usize,
    positions: Vec<f32>,
}

/// Frames of the shorter size, for questions of up to 5 s: the encoder's
/// attention costs the square of its frames, and on the DSP, 256 frames take
/// 87 ms where 512 take 640 ms. Sizes of 128 frames run on the DSP whole.
pub const SHORT: usize = 256;

impl Whisper {
    /// The model of `dir`, for audio of up to `frames` 20 ms frames (1500
    /// for the 30 s it was trained on; fewer run faster, a little less
    /// accurately), and of [`SHORT`] frames for shorter audio. On the NPU
    /// unless `cpu`.
    pub fn load(dir: &Path, frames: usize, cpu: bool) -> Result<Self, String> {
        let config = Config::load(&dir.join("config.json"))?;
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let mut weights = Weights::open(dir)?;
        let (positions, _) = weights.read(POSITIONS)?;
        if frames == 0 || frames * config.width > positions.len() {
            let most = positions.len() / config.width.max(1);
            return Err(format!("{frames} frames, not 1 to {most}"));
        }
        let mut sizes = Vec::new();
        let mut graphs = Vec::new();
        for frames in [SHORT.min(frames), frames] {
            if sizes.last().is_some_and(|s: &Size| s.frames == frames) {
                continue;
            }
            graphs.push(self::encoder(&config, frames, DType::BF16));
            graphs.push(self::decoder(&config, frames, DType::BF16));
            sizes.push(Size {
                frames,
                positions: positions[..frames * config.width].to_vec(),
            });
        }
        let desc = SessionDesc {
            npu: !cpu,
            ..SessionDesc::default()
        };
        let mut model = Session::try_with_graphs(graphs, &desc)?;
        weights.bind(&mut model, |name| Some(name.to_string()))?;
        // A model of one language forces no language's token.
        let all: Vec<u32> = LANGUAGES.iter().filter_map(|l| tokenizer.id(l)).collect();
        let languages = match config.forced.iter().any(|t| all.contains(t)) {
            true => all,
            false => Vec::new(),
        };
        Ok(Self {
            mel: Mel::new(config.bands),
            config,
            model,
            sizes,
            tokenizer,
            languages,
            language: String::new(),
        })
    }

    /// Writes the model of `from` into `to`, its weights in the types its
    /// session takes; see [`crate::weights::convert`].
    pub fn save(&self, from: &Path, to: &Path) -> Result<(), String> {
        let graphs = crate::weights::graphs(&self.model);
        crate::weights::convert(from, to, &graphs, &[POSITIONS], &HashMap::new())
    }

    /// Seconds of audio it hears at most.
    pub fn seconds(&self) -> f32 {
        self.sizes.last().unwrap().frames as f32 / 50.0
    }

    /// Whether the NPU runs the model.
    pub fn on_npu(&self) -> bool {
        self.model.has_npu()
    }

    /// The text of `audio`, at 16 kHz.
    pub fn transcribe(&mut self, audio: &[f32]) -> String {
        let longest = self.seconds();
        let c = &self.config;
        let start = std::time::Instant::now();
        // The shortest size the audio fits, or the longest.
        let frames = audio.len().div_ceil(crate::wav::RATE / 50);
        let last = self.sizes.len() - 1;
        let size_index = (self.sizes.iter().position(|s| s.frames >= frames)).unwrap_or(last);
        let (enc, dec) = (2 * size_index, 2 * size_index + 1);
        let size = &self.sizes[size_index];
        let mel = self.mel.compute(audio, 2 * size.frames);
        let mel_time = start.elapsed();
        {
            let mut encoder = self.model.entry(enc);
            encoder.set("mel", &mel);
            encoder.set("positions", &size.positions);
            encoder.run();
        }
        log::debug!(
            "mel {mel_time:?}, encoder of {} frames {:?} ({} of its operations on the CPU, decoder {})",
            size.frames,
            start.elapsed() - mel_time,
            self.model.cpu_nodes_of(enc),
            self.model.cpu_nodes_of(dec),
        );
        let start = std::time::Instant::now();
        for layer in 0..c.decoder_layers {
            for (i, part) in ["k", "v"].iter().enumerate() {
                let values = self.model.output_of::<f32>(enc, 2 * layer + i).to_vec();
                self.model
                    .entry(dec)
                    .set(&format!("cross.{layer}.{part}"), &values);
            }
        }
        self.model.reset();
        let mut decoder = self.model.entry(dec);
        let mut prompt = vec![c.start];
        prompt.extend(&c.forced);
        // The language's place in the prompt, where the model knows many:
        // the likeliest of those the assistant hears, after the start.
        let language = prompt.iter().position(|t| self.languages.contains(t));
        // Speech is rarely past 5 tokens a second in English, and 12 in
        // Russian, whose words take more: more is a loop of the decoder's,
        // as are phrases that repeat.
        let seconds = audio.len() as f32 / crate::wav::RATE as f32;
        let most = |prompt: &[u32]| {
            let english = self.tokenizer.id("<|en|>");
            let rate = match language.is_none_or(|i| Some(prompt[i]) == english) {
                true => 5.0,
                false => 12.0,
            };
            c.context
                .min(prompt.len() + 8 + (seconds.min(longest) * rate) as usize)
        };
        let mut tokens = Vec::new();
        let mut token = prompt[0];
        let mut pos = 0;
        while pos < most(&prompt) {
            decoder.set("token", &[token]);
            decoder.set("pos", &[pos as u32]);
            decoder.run();
            pos += 1;
            if let Some(&next) = prompt.get(pos) {
                token = next;
                if language == Some(pos) {
                    let logits = decoder.output::<f32>(0);
                    let likeliest = (self.languages.iter())
                        .max_by(|&&a, &&b| logits[a as usize].total_cmp(&logits[b as usize]));
                    token = *likeliest.unwrap();
                    prompt[pos] = token;
                }
                continue;
            }
            let mut logits = decoder.output::<f32>(0).to_vec();
            // No timestamps or other special tokens, nor the suppressed.
            logits[c.eos as usize + 1..].fill(f32::NEG_INFINITY);
            for &id in &c.suppress {
                logits[id as usize] = f32::NEG_INFINITY;
            }
            if pos == prompt.len() {
                for &id in &c.begin_suppress {
                    logits[id as usize] = f32::NEG_INFINITY;
                }
            }
            token = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap() as u32;
            if token == c.eos {
                break;
            }
            tokens.push(token);
            if let Some(start) = repeated(&tokens) {
                tokens.truncate(start);
                break;
            }
        }
        self.language = match language {
            Some(i) => String::from_utf8_lossy(&self.tokenizer.decode(prompt[i])).into_owned(),
            None => String::new(),
        };
        log::debug!(
            "decoder ({}): {} tokens in {:?}",
            self.language,
            tokens.len() + prompt.len(),
            start.elapsed()
        );
        let text: Vec<u8> = tokens
            .iter()
            .flat_map(|&t| self.tokenizer.decode(t))
            .collect();
        String::from_utf8_lossy(&text).trim().to_string()
    }
}

/// Where `tokens` began to repeat themselves, if their end is a phrase of
/// 3 tokens or more said just before.
fn repeated(tokens: &[u32]) -> Option<usize> {
    let n = tokens.len();
    (3..=n / 2)
        .find_map(|len| (tokens[n - len..] == tokens[n - 2 * len..n - len]).then_some(n - len))
}

#[cfg(test)]
mod tests {
    #[test]
    fn repeats() {
        assert_eq!(super::repeated(&[1, 2, 3, 4, 2, 3, 4]), Some(4));
        assert_eq!(super::repeated(&[1, 1, 1, 1]), None);
        assert_eq!(super::repeated(&[5, 6, 7, 8]), None);
    }
}
