//! The thread that loads the models and answers, one question at a time,
//! while the UI shows what it is doing.

use crate::Assistant;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    time::Instant,
};

/// Audio the encoder takes: 10 s, in frames of 20 ms. Attention costs its
/// square, and less makes Whisper repeat itself.
pub const FRAMES: usize = 512;

/// The directories of the models, in the directory of models.
/// Whisper's, the first of them there: the multilingual hear English and
/// Russian, base better than tiny.
pub const WHISPERS: [&str; 3] = ["whisper-base", "whisper-tiny", "whisper-tiny.en"];
pub const CHAT: &str = "Qwen3-0.6B";

enum Question {
    /// A question about to be asked.
    Coming,
    /// The start of a question still being asked.
    Start(Vec<f32>),
    Audio(Vec<f32>),
    Text(String),
}

/// What there is to show.
#[derive(Clone, Default)]
pub struct State {
    pub status: String,
    pub question: String,
    pub answer: String,
    /// The models are loaded.
    pub ready: bool,
    /// A question is being answered.
    pub busy: bool,
    /// The start of a question is being heard.
    pub hearing: bool,
    /// Whether it hears questions as they are asked: where the NPU runs
    /// the models. On the CPU, hearing takes longer than speaking, and what
    /// it heard is stale by the end.
    pub live: bool,
}

pub struct Worker {
    state: Arc<Mutex<State>>,
    questions: mpsc::Sender<Question>,
}

impl Worker {
    /// Starts loading the models of directory `models`; `changed` is
    /// called whenever there is something new to show.
    pub fn start(models: PathBuf, changed: impl Fn() + Send + 'static) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let (questions, receiver) = mpsc::channel();
        let shared = state.clone();
        std::thread::spawn(move || {
            // Changes of the status go to the log too, for where the
            // screen is out of sight.
            let update = |f: &mut dyn FnMut(&mut State)| {
                let mut state = shared.lock().unwrap_or_else(|e| e.into_inner());
                let status = state.status.clone();
                f(&mut state);
                if state.status != status {
                    log::info!("{}", state.status);
                }
                drop(state);
                changed();
            };
            let run = catch_unwind(AssertUnwindSafe(|| answer_all(&models, receiver, &update)));
            if let Err(panic) = run {
                let message = (panic.downcast_ref::<String>().cloned())
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                update(&mut |s| {
                    s.status = format!("Failed: {message}");
                    s.ready = false;
                    s.busy = false;
                    s.hearing = false;
                });
            }
        });
        Self { state, questions }
    }

    pub fn state(&self) -> State {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Asks the question in 16 kHz mono audio, unless the models are
    /// loading or busy.
    pub fn ask(&self, audio: Vec<f32>) -> bool {
        self.send(Question::Audio(audio), String::new())
    }

    /// Readies the models for a question about to be asked, where the NPU
    /// runs them, unless they are loading or busy.
    pub fn warm(&self) -> bool {
        {
            let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !s.ready || s.busy || !s.live {
                return false;
            }
        }
        self.questions.send(Question::Coming).is_ok()
    }

    /// Hears `audio`, the start of a question still being asked, showing
    /// its text and reading it ahead of the answer, unless the models are
    /// loading, busy, or hearing the start already.
    pub fn listen(&self, audio: Vec<f32>) -> bool {
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !s.ready || s.busy || s.hearing || !s.live {
                return false;
            }
            s.hearing = true;
        }
        self.questions.send(Question::Start(audio)).is_ok()
    }

    /// Asks a typed question, unless the models are loading or busy.
    pub fn ask_text(&self, text: String) -> bool {
        self.send(Question::Text(text.clone()), text)
    }

    fn send(&self, question: Question, text: String) -> bool {
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !s.ready || s.busy {
                return false;
            }
            s.busy = true;
            s.question = text;
            s.answer.clear();
        }
        self.questions.send(question).is_ok()
    }
}

/// A change to the state, passed to the UI.
type Update<'a> = &'a dyn Fn(&mut dyn FnMut(&mut State));

fn answer_all(models: &std::path::Path, questions: mpsc::Receiver<Question>, update: Update) {
    let whisper = WHISPERS.iter().map(|w| models.join(w)).find(|w| w.is_dir());
    let chat = models.join(CHAT);
    let (Some(whisper), true) = (whisper, chat.is_dir()) else {
        let text = format!(
            "The models go in {}: {} and {CHAT}",
            models.display(),
            WHISPERS.join(" or "),
        );
        update(&mut |s| s.status = text.clone());
        return;
    };
    log::info!("Models: {} and {}", whisper.display(), chat.display());
    update(&mut |s| s.status = "Loading the models…".into());
    let start = Instant::now();
    let mut assistant = match Assistant::load(&whisper, &chat, FRAMES, true, false) {
        Ok(assistant) => assistant,
        Err(e) => {
            update(&mut |s| s.status = format!("Could not load the models: {e}"));
            return;
        }
    };
    let device = match (assistant.on_npu(), npu::device()) {
        (true, Ok(device)) => device.name,
        (false, Err(e)) => format!("the CPU ({e})"),
        _ => "the CPU and the NPU".to_string(),
    };
    let seconds = start.elapsed().as_secs_f32();
    update(&mut |s| {
        s.status = format!("Ready: on {device}, loaded in {seconds:.0} s");
        s.ready = true;
        s.live = assistant.on_npu();
    });
    for question in questions {
        let mut answer = |piece: &str| update(&mut |s| s.answer.push_str(piece));
        let times = match question {
            Question::Coming => {
                assistant.warm();
                continue;
            }
            Question::Start(audio) => {
                let text = assistant.listen(&audio);
                let seconds = audio.len() as f32 / crate::wav::RATE as f32;
                log::debug!("Heard so far, of {seconds:.1} s: {text:?}");
                update(&mut |s| {
                    s.hearing = false;
                    if !text.is_empty() {
                        s.status = "Listening…".into();
                        s.answer.clear();
                        s.question = text.clone();
                    }
                });
                continue;
            }
            Question::Audio(audio) => {
                update(&mut |s| s.status = "Listening…".into());
                let mut heard = |text: &str| {
                    update(&mut |s| {
                        s.question = text.to_string();
                        s.status = "Thinking…".into();
                    })
                };
                assistant.ask(&audio, &mut heard, &mut answer)
            }
            Question::Text(text) => {
                update(&mut |s| s.status = "Thinking…".into());
                assistant.answer(&text, &mut answer)
            }
        };
        let rate = times.answer_tokens as f32 / times.answering.max(1e-3);
        update(&mut |s| {
            log::info!("Q: {}\nA: {}", s.question, s.answer.trim());
            s.busy = false;
            s.status = if times.answer_tokens == 0 && s.question.is_empty() {
                "Heard nothing: hold the button while you speak".into()
            } else if times.hearing > 0.0 {
                format!(
                    "Heard in {:.1} s, first token in {:.1} s, {rate:.1} tokens/s",
                    times.hearing, times.thinking,
                )
            } else {
                format!("First token in {:.1} s, {rate:.1} tokens/s", times.thinking)
            };
        });
    }
}
