//! A voice assistant on the NPU: Whisper hears a question, Qwen3 answers.
//!
//! Models live in a directory each, as on Hugging Face: `config.json`,
//! `tokenizer.json` and safetensors files.

pub mod mel;
pub mod qwen;
pub mod tokenizer;
pub mod wav;
pub mod weights;
pub mod whisper;

pub mod worker;

#[cfg(feature = "app")]
pub mod app;

#[cfg(all(target_os = "android", feature = "app"))]
mod android;
#[cfg(all(target_os = "ios", feature = "app"))]
pub mod ios;

use std::{path::Path, time::Instant};

use npu::{Graph, Session, SessionDesc};

/// A session of `graphs` on the NPU, or on the CPU: if `cpu`, or if no NPU
/// takes them, which npu gives no session for. The assistant answers either
/// way, and says where.
pub(crate) fn session(graphs: Vec<Graph>, cpu: bool) -> Result<Session, String> {
    let on = |npu| SessionDesc {
        npu,
        ..SessionDesc::default()
    };
    if !cpu {
        match Session::try_with_graphs(graphs.clone(), &on(true)) {
            Ok(session) => return Ok(session),
            Err(e) => log::warn!("On the CPU: {e}"),
        }
    }
    Session::try_with_graphs(graphs, &on(false))
}

/// The loudness of the loudest 50 ms of speech, below which there is none.
pub const QUIET: f32 = 0.01;

/// Samples at the end of a recording that may change as it goes on.
const EDGE: usize = 16;

/// The root mean square of the loudest 50 ms of `audio`, of samples in
/// [-1, 1].
pub fn loudness(audio: &[f32]) -> f32 {
    audio
        .chunks(wav::RATE / 20)
        .map(|chunk| (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32).sqrt())
        .fold(0.0, f32::max)
}

/// Where the time of an answer went, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub hearing: f32,
    pub prompt_tokens: usize,
    /// Until the first token of the answer.
    pub thinking: f32,
    pub answer_tokens: usize,
    pub answering: f32,
}

pub struct Assistant {
    pub whisper: whisper::Whisper,
    pub chat: qwen::Chat,
    /// The audio of a question still being asked when last heard, and its
    /// text.
    heard: Option<(Vec<f32>, String)>,
}

impl Assistant {
    /// Whisper of `whisper` and the model of `chat`, from their
    /// directories; see [`whisper::Whisper::load`] for `frames`.
    pub fn load(
        whisper: &Path,
        chat: &Path,
        frames: usize,
        int8: bool,
        cpu: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            whisper: whisper::Whisper::load(whisper, frames, cpu)?,
            chat: qwen::Chat::load(chat, int8, cpu)?,
            heard: None,
        })
    }

    /// Writes the models of `whisper` and `chat` into directories of their
    /// names in `dir`, each weight in the type its session takes: a
    /// checkpoint of `int8` matrices takes half the room of `bf16`'s, and
    /// loads converting nothing.
    pub fn save(&self, whisper: &Path, chat: &Path, dir: &Path) -> Result<(), String> {
        let named = |path: &Path| dir.join(path.file_name().unwrap_or_default());
        let (heard, chatted) = (named(whisper), named(chat));
        if heard == chatted {
            return Err(format!("both models would go to {heard:?}"));
        }
        self.whisper.save(whisper, &heard)?;
        self.chat.save(chat, &chatted)
    }

    /// Writes only Whisper of `whisper` into `dir`, as [`Self::save`] does.
    pub fn save_whisper(&self, whisper: &Path, dir: &Path) -> Result<(), String> {
        self.whisper
            .save(whisper, &dir.join(whisper.file_name().unwrap_or_default()))
    }

    /// The text of `audio`, or none where it is too quiet: Whisper hears
    /// words in silence ("you").
    fn hear(&mut self, audio: &[f32]) -> String {
        match loudness(audio) < QUIET {
            true => String::new(),
            false => self.whisper.transcribe(audio),
        }
    }

    /// Hears `audio`, the start of a question still being asked, and reads
    /// its text ahead of the answer. Returns the text.
    pub fn listen(&mut self, audio: &[f32]) -> String {
        let text = self.hear(audio);
        if !text.is_empty() {
            self.chat.prepare(&text);
        }
        self.heard = Some((audio.to_vec(), text.clone()));
        text
    }

    /// Readies the model that answers for a question about to be asked:
    /// see [`qwen::Chat::warm`].
    pub fn warm(&mut self) {
        self.chat.warm();
    }

    /// Whether the NPU runs both models.
    pub fn on_npu(&self) -> bool {
        self.whisper.on_npu() && self.chat.on_npu()
    }

    /// Hears the question in `audio` at 16 kHz, passing its text to
    /// `question`, then answers it, passing the text to `answer` as it
    /// comes. Audio that [`Self::listen`] heard the start of is heard again
    /// only if something loud follows it.
    pub fn ask(
        &mut self,
        audio: &[f32],
        mut question: impl FnMut(&str),
        answer: impl FnMut(&str),
    ) -> Times {
        let start = Instant::now();
        // What it heard while the question was asked stands, if nothing
        // came after but quiet. A recording resampled again may differ in
        // its last samples.
        let text = match self.heard.take() {
            Some((start, text))
                if !text.is_empty()
                    && (start.len().checked_sub(EDGE))
                        .is_some_and(|n| audio.get(..n) == Some(&start[..n]))
                    && loudness(&audio[start.len() - EDGE..]) < QUIET =>
            {
                text
            }
            _ => self.hear(audio),
        };
        let hearing = start.elapsed().as_secs_f32();
        question(&text);
        if text.is_empty() {
            return Times {
                hearing,
                ..Times::default()
            };
        }
        Times {
            hearing,
            ..self.answer(&text, answer)
        }
    }

    /// Answers the question `text`, passing the answer to `answer` as it
    /// comes.
    pub fn answer(&mut self, text: &str, answer: impl FnMut(&str)) -> Times {
        let mut first = None;
        let mut answer = answer;
        let start = Instant::now();
        let (prompt_tokens, answer_tokens) = self.chat.answer(text, 256, |piece| {
            first.get_or_insert_with(|| start.elapsed().as_secs_f32());
            answer(piece)
        });
        let total = start.elapsed().as_secs_f32();
        let thinking = first.unwrap_or(total);
        Times {
            hearing: 0.0,
            prompt_tokens,
            thinking,
            answer_tokens,
            answering: total - thinking,
        }
    }
}

/// Messages of `level` and above, to stderr, where no system log takes them.
pub fn log_to_stderr(level: log::LevelFilter) {
    struct Stderr;
    impl log::Log for Stderr {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, record: &log::Record) {
            eprintln!("{}: {}", record.level(), record.args());
        }
        fn flush(&self) {}
    }
    if log::set_logger(&Stderr).is_ok() {
        log::set_max_level(level);
    }
}
